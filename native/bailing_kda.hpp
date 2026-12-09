#pragma once

// Kimi Delta Attention (KDA) for Ling-3.2:
// - Full-rank projections (no_kda_lora = true) + causal depthwise conv1d (K=4) + SiLU
// - Per-head L2 norm on q (scaled by 1/sqrt(d)) and k (unit norm)
// - Safe-Gate lower bound -5.0 with C=16 WY chunk recurrence (worst log decay -80 > -87.34)
// - Shared [head_dim] RMSNorm(eps=1e-6) * Sigmoid(g_proj) output gate
// - Zero-snapshot rs_replay multi-step verification and 0-ULP rollback

#include "bailing_quant.hpp"
#include "bailing_state.hpp"
#include "metal_kernel.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace vf::bailing {

inline Array rms_norm_f32(const Array& x, const Array& weight, float eps) {
    Array xf = mx::astype(x, mx::float32);
    Array wf = mx::astype(weight, mx::float32);
    Array inv_rms = mx::rsqrt(mx::mean(mx::square(xf), -1, true) + Array(eps));
    return xf * inv_rms * wf;
}

inline Array rms_norm(const Array& x, const Array& weight, float eps,
                      mx::Dtype out_dtype = mx::bfloat16) {
    Array y = rms_norm_f32(x, weight, eps);
    return y.dtype() == out_dtype ? y : mx::astype(y, out_dtype);
}

struct KdaLayerWeights {
    LinearWeight q_proj;
    LinearWeight k_proj;
    LinearWeight v_proj;
    LinearWeight f_proj;
    LinearWeight g_proj;
    LinearWeight b_proj;  // BF16 spine
    LinearWeight o_proj;  // KDA output projection is named o_proj
    Array q_conv1d;       // [H * d, 1, 4] or [H * d, 4] BF16
    Array k_conv1d;
    Array v_conv1d;
    Array a_log;          // [H] F32
    Array dt_bias;        // [H * d] F32
    Array o_norm;         // [d] BF16 (shared across all heads)

    KdaLayerWeights()
        : q_conv1d(Array(0.0f)),
          k_conv1d(Array(0.0f)),
          v_conv1d(Array(0.0f)),
          a_log(Array(0.0f)),
          dt_bias(Array(0.0f)),
          o_norm(Array(0.0f)) {}

    size_t nbytes() const {
        return q_proj.nbytes() + k_proj.nbytes() + v_proj.nbytes() +
               f_proj.nbytes() + g_proj.nbytes() + b_proj.nbytes() + o_proj.nbytes() +
               q_conv1d.nbytes() + k_conv1d.nbytes() + v_conv1d.nbytes() +
               a_log.nbytes() + dt_bias.nbytes() + o_norm.nbytes();
    }
};

// Causal depthwise 1D convolution with kernel width K_c (default 4) + SiLU.
// raw: [T, P], conv_state: [K_c - 1, P], conv_w: [P, 1, K_c] or [P, K_c].
// Returns {silu_out [T, P] FP32, next_conv_state [K_c - 1, P] BF16}.
inline std::pair<Array, Array> kda_causal_conv1d_silu(const Array& raw,
                                                      const Array& conv_state,
                                                      const Array& conv_w,
                                                      int kernel_size) {
    const int seq_len = raw.shape(0);
    const int channels = raw.shape(1);
    const int hist = kernel_size - 1;

    Array w2d = conv_w.ndim() == 3 ? mx::reshape(conv_w, {channels, kernel_size}) : conv_w;
    Array wf = mx::astype(w2d, mx::float32);  // [P, K_c]

    Array raw_bf16 = raw.dtype() == mx::bfloat16 ? raw : mx::astype(raw, mx::bfloat16);
    Array window = mx::concatenate({conv_state, raw_bf16}, 0);  // [hist + T, P]
    Array win_f = mx::astype(window, mx::float32);

    Array acc = mx::zeros({seq_len, channels}, mx::float32);
    for (int m = 0; m < kernel_size; ++m) {
        Array wm = mx::reshape(mx::slice(wf, {0, m}, {channels, m + 1}), {1, channels});
        Array xm = mx::slice(win_f, {m, 0}, {m + seq_len, channels});
        acc = acc + xm * wm;
    }

    Array silu = acc * mx::sigmoid(acc);
    // Gather the short tail into its own buffer before releasing the prefill window.
    Array next_state = seq_len > 1
        ? mx::take(window, mx::arange(seq_len, seq_len + hist, mx::int32), 0)
        : mx::slice(window, {seq_len, 0}, {seq_len + hist, channels});
    return {silu, next_state};
}

inline bool kda_metal_dim_supported(int head_dim) {
    return mx::default_device() == mx::Device::gpu &&
           head_dim > 0 && (head_dim % 32) == 0 && head_dim <= 256;
}

inline constexpr auto kBailingKdaMetalHeader = R"metal(
inline float vf_bailing_sigmoid_f32(float x) {
    float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    return (x < 0.0f) ? y : (1.0f - y);
}
)metal";

// Reference per-head L2 norm: q scaled by 1 / sqrt(head_dim), k unit norm.
inline Array kda_l2_norm_ref(const Array& x, float scale, float eps) {
    Array xf = mx::astype(x, mx::float32);
    Array inv = mx::rsqrt(mx::sum(mx::square(xf), -1, true) + Array(eps));
    return xf * inv * Array(scale);
}

// Per-head L2 norm matching vf_bailing_kda_prework_metal at 0 ULP on GPU.
inline Array kda_l2_norm(const Array& x, float scale, float eps) {
    const int head_dim = x.shape(-1);
    if (!kda_metal_dim_supported(head_dim)) {
        return kda_l2_norm_ref(x, scale, eps);
    }
    static const auto kernel = vf::metal_kernel(
        "vf_bailing_kda_l2_norm_metal",
        {"x", "dims", "params"},
        {"out"},
        R"metal(
        const uint lane = thread_index_in_simdgroup;
        const uint row = thread_position_in_grid.y;
        const uint rows = uint(dims[0]);
        const uint D = uint(dims[1]);
        if (row >= rows) return;
        const size_t base = size_t(row) * D;
        float vals[E];
        float sumsq = 0.0f;
        for (uint i = 0; i < E; ++i) {
            const uint col = lane + i * 32u;
            const float v = x[base + col];
            vals[i] = v;
            sumsq += v * v;
        }
        const float inv = metal::precise::rsqrt(simd_sum(sumsq) + params[1]);
        const float sc = params[0];
        for (uint i = 0; i < E; ++i) {
            const uint col = lane + i * 32u;
            out[base + col] = (vals[i] * inv) * sc;
        }
        )metal",
        "", true);

    const int rows = static_cast<int>(x.size() / static_cast<size_t>(head_dim));
    const int elems = head_dim / 32;
    const int tg_y = std::min(rows, 4);
    const int grid_y = ((rows + tg_y - 1) / tg_y) * tg_y;
    Array xf = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
    const std::array<int32_t, 2> dims_arr = {rows, head_dim};
    const std::array<float, 2> params_arr = {scale, eps};
    Array dims(dims_arr.data(), {2}, mx::int32);
    Array params(params_arr.data(), {2}, mx::float32);
    return kernel({xf, dims, params}, {x.shape()}, {mx::float32},
                  {32, grid_y, 1}, {32, tg_y, 1},
                  {{"E", elems}}, std::nullopt, false, {})[0];
}

// KDA Safe-Gate channel-wise log-decay:
// g_log[t, h, i] = lower_bound * sigmoid(exp(a_log[h]) * (f[t, h, i] + dt_bias[h, i]))
// Guaranteed in (lower_bound, 0) = (-5.0, 0).
inline Array kda_safe_gate_log_decay(const Array& f_raw, const Array& a_log,
                                     const Array& dt_bias, int num_heads, int head_dim,
                                     float lower_bound) {
    const int seq_len = f_raw.shape(0);
    Array f = mx::reshape(mx::astype(f_raw, mx::float32), {seq_len, num_heads, head_dim});
    Array dt = mx::reshape(mx::astype(dt_bias, mx::float32), {1, num_heads, head_dim});
    Array slope = mx::reshape(mx::exp(mx::astype(a_log, mx::float32)), {1, num_heads, 1});
    return Array(lower_bound) * mx::sigmoid(slope * (f + dt));
}

// Exact scalar step-by-step KDA recurrence reference in FP32.
// q, k, v, g_log: [T, H, d] FP32, beta: [T, H] FP32, state_in: [H, d, d] FP32.
// Returns {outputs [T, H, d] FP32, state_out [H, d, d] FP32}.
inline std::pair<Array, Array> kda_recurrence_scalar_ref(const Array& q, const Array& k,
                                                         const Array& v, const Array& g_log,
                                                         const Array& beta,
                                                         const Array& state_in) {
    const int seq_len = q.shape(0);
    const int num_heads = q.shape(1);
    const int head_dim = q.shape(2);

    Array s = state_in.dtype() == mx::float32 ? state_in : mx::astype(state_in, mx::float32);
    std::vector<Array> outs;
    outs.reserve(static_cast<size_t>(seq_len));

    for (int t = 0; t < seq_len; ++t) {
        Array qt = mx::squeeze(mx::slice(q, {t, 0, 0}, {t + 1, num_heads, head_dim}), 0);
        Array kt = mx::squeeze(mx::slice(k, {t, 0, 0}, {t + 1, num_heads, head_dim}), 0);
        Array vt = mx::squeeze(mx::slice(v, {t, 0, 0}, {t + 1, num_heads, head_dim}), 0);
        Array gt = mx::squeeze(mx::slice(g_log, {t, 0, 0}, {t + 1, num_heads, head_dim}), 0);
        Array bt = mx::reshape(mx::slice(beta, {t, 0}, {t + 1, num_heads}), {num_heads, 1});

        Array alpha = mx::exp(gt);  // [H, d]
        Array s_tilde = s * mx::expand_dims(alpha, 1);  // [H, d_v, d_k]
        Array sk = mx::squeeze(mx::matmul(s_tilde, mx::expand_dims(kt, -1)), -1);  // [H, d_v]
        Array v_err = bt * (vt - sk);  // [H, d_v]
        s = s_tilde + mx::expand_dims(v_err, -1) * mx::expand_dims(kt, 1);  // [H, d_v, d_k]
        Array ot = mx::squeeze(mx::matmul(s, mx::expand_dims(qt, -1)), -1);  // [H, d_v]
        outs.push_back(ot);
    }

    return {mx::stack(outs, 0), s};
}

// C=16 WY chunked KDA recurrence reference in FP32.
// With kda_lower_bound = -5.0 and chunk_size <= 16, worst cumulative log decay is
// -80.0 > ln(FLT_MIN) = -87.34, so exp(G_t - G_s) never underflows in FP32.
inline std::pair<Array, Array> kda_recurrence_chunk_wy_ref(const Array& q, const Array& k,
                                                           const Array& v, const Array& g_log,
                                                           const Array& beta,
                                                           const Array& state_in,
                                                           int chunk_size = kKdaChunkSize) {
    if (chunk_size <= 0 || chunk_size > 16) {
        throw std::invalid_argument("KDA WY chunk size must be in 1..16 to prevent FP32 underflow");
    }
    const int seq_len = q.shape(0);
    const int num_heads = q.shape(1);
    const int head_dim = q.shape(2);

    Array s = state_in.dtype() == mx::float32 ? state_in : mx::astype(state_in, mx::float32);
    std::vector<Array> chunk_outs;

    for (int t0 = 0; t0 < seq_len; t0 += chunk_size) {
        const int len = std::min(chunk_size, seq_len - t0);
        // Transpose to [H, len, d] for batched per-head WY operations.
        Array qc = mx::transpose(
            mx::slice(q, {t0, 0, 0}, {t0 + len, num_heads, head_dim}), {1, 0, 2});
        Array kc = mx::transpose(
            mx::slice(k, {t0, 0, 0}, {t0 + len, num_heads, head_dim}), {1, 0, 2});
        Array vc = mx::transpose(
            mx::slice(v, {t0, 0, 0}, {t0 + len, num_heads, head_dim}), {1, 0, 2});
        Array gc = mx::transpose(
            mx::slice(g_log, {t0, 0, 0}, {t0 + len, num_heads, head_dim}), {1, 0, 2});
        Array bc = mx::transpose(
            mx::slice(beta, {t0, 0}, {t0 + len, num_heads}), {1, 0});  // [H, len]

        // Cumulative log decay G[h, t, d] in [-80, 0).
        Array g_cum = mx::cumsum(gc, 1);  // [H, len, d]
        Array exp_g = mx::exp(g_cum);

        // S_prev * k_dec and S_prev * q_dec: [H, len, d] @ [H, d_k, d_v] -> [H, len, d_v].
        Array s_t = mx::transpose(s, {0, 2, 1});
        Array k_dec = kc * exp_g;
        Array q_dec = qc * exp_g;
        Array sk_prev = mx::matmul(k_dec, s_t);  // [H, len, d_v]
        Array rhs = mx::expand_dims(bc, -1) * (vc - sk_prev);  // [H, len, d_v]

        // Pairwise relative decay E[h, t, s, d] = exp(G[t] - G[s]) for t >= s, 0 otherwise.
        // Clamp exponent to <= 0 before exp to guarantee no overflow for s > t.
        Array idx = mx::arange(len, mx::int32);
        Array mask_ge = mx::greater_equal(mx::expand_dims(idx, 1), mx::expand_dims(idx, 0));
        Array mask_gt = mx::greater(mx::expand_dims(idx, 1), mx::expand_dims(idx, 0));
        Array mask_ge_4d = mx::reshape(mask_ge, {1, len, len, 1});

        Array dg = mx::expand_dims(g_cum, 2) - mx::expand_dims(g_cum, 1);  // [H, len, len, d]
        Array safe_dg = mx::where(mask_ge_4d, dg, Array(-1e9f));
        Array decay_ts = mx::where(mask_ge_4d, mx::exp(safe_dg), Array(0.0f));

        // M_kk[h, t, s] = <k[s] * decay_ts[t, s], k[t]>, A[h, t, s] = beta[t] * M_kk[t, s] (t > s).
        Array ks_decay = mx::expand_dims(kc, 1) * decay_ts;  // [H, len, len, d]
        Array m_kk = mx::sum(ks_decay * mx::expand_dims(kc, 2), -1);  // [H, len, len]
        Array a_mat = mx::where(mx::reshape(mask_gt, {1, len, len}),
                                mx::expand_dims(bc, -1) * m_kk, Array(0.0f));

        // Solve unit lower-triangular system (I + A) U = rhs via len <= 16 forward steps.
        std::vector<Array> u_rows;
        u_rows.reserve(static_cast<size_t>(len));
        for (int t = 0; t < len; ++t) {
            Array ut = mx::squeeze(mx::slice(rhs, {0, t, 0}, {num_heads, t + 1, head_dim}), 1);
            if (t > 0) {
                Array a_row = mx::slice(a_mat, {0, t, 0}, {num_heads, t + 1, t});  // [H, 1, t]
                Array u_prev = mx::stack(u_rows, 1);  // [H, t, d]
                Array corr = mx::squeeze(mx::matmul(a_row, u_prev), 1);  // [H, d]
                ut = ut - corr;
            }
            u_rows.push_back(ut);
        }
        Array u_mat = mx::stack(u_rows, 1);  // [H, len, d]

        // Chunk outputs: o = q_dec @ S^T + M_kq @ U.
        Array m_kq = mx::sum(ks_decay * mx::expand_dims(qc, 2), -1);  // [H, len, len]
        Array oc = mx::matmul(q_dec, s_t) + mx::matmul(m_kq, u_mat);  // [H, len, d]
        chunk_outs.push_back(mx::transpose(oc, {1, 0, 2}));  // [len, H, d]

        // Update recurrent state S to end of chunk.
        Array g_last = mx::slice(g_cum, {0, len - 1, 0}, {num_heads, len, head_dim});  // [H, 1, d]
        Array k_end = kc * mx::exp(g_last - g_cum);  // [H, len, d]
        s = s * mx::exp(g_last) + mx::matmul(mx::transpose(u_mat, {0, 2, 1}), k_end);
    }

    Array out = chunk_outs.size() == 1 ? chunk_outs[0] : mx::concatenate(chunk_outs, 0);
    return {out, s};
}

// Reference shared [head_dim] RMSNorm(eps=1e-6) * Sigmoid(g_proj) output gate.
inline Array kda_output_gate_ref(const Array& o_f32, const Array& g_raw,
                                 const Array& o_norm, int num_heads, int head_dim,
                                 float eps) {
    const int seq_len = o_f32.shape(0);
    Array normed = rms_norm_f32(o_f32, o_norm, eps);
    Array g = mx::reshape(mx::astype(g_raw, mx::float32), {seq_len, num_heads, head_dim});
    Array gated = normed * mx::sigmoid(g);
    return mx::astype(mx::reshape(gated, {seq_len, num_heads * head_dim}), mx::bfloat16);
}

struct KdaPreworkResult {
    Array q_h;
    Array k_h;
    Array v_h;
    Array g_log;
    Array beta;
    Array next_cq;
    Array next_ck;
    Array next_cv;
};

// Single-launch fused prework kernel:
// 3x causal depthwise conv1d (K=4) + SiLU + independent next conv state buffers,
// per-head L2 norm on q (scaled by 1/sqrt(d)) and k (unit norm),
// Safe-Gate log decay, and beta = sigmoid(b).
// Runtime dims buffer holds (T, H, d, write_conv_state) to avoid T-specialized JIT compiles.
inline KdaPreworkResult vf_bailing_kda_prework_metal(
    const Array& q_raw, const Array& k_raw, const Array& v_raw,
    const Array& f_raw, const Array& b_raw,
    const Array& conv_q, const Array& conv_k, const Array& conv_v,
    const Array& w_q, const Array& w_k, const Array& w_v,
    const Array& a_log, const Array& dt_bias,
    int num_heads, int head_dim, float q_scale, float eps, float lower_bound,
    bool write_conv_state = true) {
    static const auto kernel = vf::metal_kernel(
        "vf_bailing_kda_prework_metal",
        {"q_raw", "k_raw", "v_raw", "f_raw", "b_raw",
         "conv_q", "conv_k", "conv_v", "w_q", "w_k", "w_v",
         "a_log", "dt_bias", "dims", "params"},
        {"q_out", "k_out", "v_out", "g_log", "beta", "next_cq", "next_ck", "next_cv"},
        R"metal(
        const uint lane = thread_index_in_simdgroup;
        const uint yh = thread_position_in_grid.y;
        const uint t = thread_position_in_grid.z;
        const uint T_len = uint(dims[0]);
        const uint H = uint(dims[1]);
        const uint D = uint(dims[2]);
        const uint write_conv = uint(dims[3]);
        if (t >= T_len || yh >= 4u * H) return;

        const uint stream = yh / H;
        const uint h = yh - stream * H;
        const uint P = H * D;
        const size_t th_base = (size_t(t) * H + h) * D;

        if (stream < 3u) {
            const device T* raw = (stream == 0u) ? q_raw : ((stream == 1u) ? k_raw : v_raw);
            const device T* cstate = (stream == 0u) ? conv_q : ((stream == 1u) ? conv_k : conv_v);
            const device T* cw = (stream == 0u) ? w_q : ((stream == 1u) ? w_k : w_v);
            device T* nstate = (stream == 0u) ? next_cq : ((stream == 1u) ? next_ck : next_cv);
            device float* dst = (stream == 0u) ? q_out : ((stream == 1u) ? k_out : v_out);

            float act[E];
            float sumsq = 0.0f;
            const bool emit_tail = (write_conv != 0u) && (t + 1u == T_len);
            for (uint i = 0; i < E; ++i) {
                const uint col = lane + i * 32u;
                const uint ch = h * D + col;
                float acc = 0.0f;
                for (uint tap = 0; tap < 4u; ++tap) {
                    const int idx = int(t) + int(tap) - 3;
                    const T xv = (idx < 0)
                        ? cstate[size_t(idx + 3) * P + ch]
                        : raw[size_t(idx) * P + ch];
                    if (emit_tail && tap > 0u) {
                        nstate[size_t(tap - 1u) * P + ch] = xv;
                    }
                    acc += float(xv) * float(cw[size_t(ch) * 4u + tap]);
                }
                const float silu = acc * vf_bailing_sigmoid_f32(acc);
                act[i] = silu;
                if (stream < 2u) {
                    sumsq += silu * silu;
                }
            }
            if (stream < 2u) {
                const float inv = metal::precise::rsqrt(simd_sum(sumsq) + params[1]);
                const float sc = (stream == 0u) ? params[0] : 1.0f;
                for (uint i = 0; i < E; ++i) {
                    const uint col = lane + i * 32u;
                    dst[th_base + col] = (act[i] * inv) * sc;
                }
            } else {
                for (uint i = 0; i < E; ++i) {
                    const uint col = lane + i * 32u;
                    dst[th_base + col] = act[i];
                }
            }
        } else {
            const float slope = metal::precise::exp(a_log[h]);
            const float lb = params[2];
            for (uint i = 0; i < E; ++i) {
                const uint col = lane + i * 32u;
                const uint ch = h * D + col;
                const float shifted = float(f_raw[size_t(t) * P + ch]) + dt_bias[ch];
                g_log[th_base + col] = lb * vf_bailing_sigmoid_f32(slope * shifted);
            }
            if (lane == 0u) {
                beta[size_t(t) * H + h] = vf_bailing_sigmoid_f32(float(b_raw[size_t(t) * H + h]));
            }
        }
        )metal",
        kBailingKdaMetalHeader, true);

    const int seq_len = q_raw.shape(0);
    const int proj_dim = num_heads * head_dim;
    const int elems = head_dim / 32;

    auto to_bf16 = [](const Array& a) {
        return a.dtype() == mx::bfloat16 ? a : mx::astype(a, mx::bfloat16);
    };
    auto to_f32 = [](const Array& a) {
        return a.dtype() == mx::float32 ? a : mx::astype(a, mx::float32);
    };

    const std::array<int32_t, 4> dims_arr = {
        seq_len, num_heads, head_dim, write_conv_state ? 1 : 0};
    const std::array<float, 3> params_arr = {q_scale, eps, lower_bound};
    Array dims(dims_arr.data(), {4}, mx::int32);
    Array params(params_arr.data(), {3}, mx::float32);

    const mx::Shape qkv_shape{seq_len, num_heads, head_dim};
    const mx::Shape beta_shape{seq_len, num_heads};
    const mx::Shape conv_shape = write_conv_state ? mx::Shape{3, proj_dim} : mx::Shape{1};

    auto outs = kernel(
        {to_bf16(q_raw), to_bf16(k_raw), to_bf16(v_raw), to_bf16(f_raw), to_bf16(b_raw),
         to_bf16(conv_q), to_bf16(conv_k), to_bf16(conv_v),
         to_bf16(w_q), to_bf16(w_k), to_bf16(w_v),
         to_f32(a_log), to_f32(dt_bias), dims, params},
        {qkv_shape, qkv_shape, qkv_shape, qkv_shape, beta_shape,
         conv_shape, conv_shape, conv_shape},
        {mx::float32, mx::float32, mx::float32, mx::float32, mx::float32,
         mx::bfloat16, mx::bfloat16, mx::bfloat16},
        {32, 4 * num_heads, seq_len}, {32, 4, 1},
        {{"T", mx::bfloat16}, {"E", elems}}, std::nullopt, false, {});
    return {outs[0], outs[1], outs[2], outs[3], outs[4], outs[5], outs[6], outs[7]};
}

// Single-launch 1R+1W register-resident KDA recurrence kernel in strict IEEE FP32.
// Covers decode (T=1), verify (T=2..8, write_state=0), replay (write_y=0), and prefill (T=16..256+).
// Runtime dims buffer holds (T, H, d, write_state, write_y) for zero T-specialized JIT compiles.
inline std::pair<Array, Array> vf_bailing_kda_recurrence_metal(
    const Array& q, const Array& k, const Array& v,
    const Array& g_log, const Array& beta, const Array& state_in,
    bool write_state = true, bool write_y = true) {
    static const auto kernel = vf::metal_kernel(
        "vf_bailing_kda_recurrence_metal",
        {"q", "k", "v", "g_log", "beta", "state_in", "dims"},
        {"y", "state_out"},
        R"metal(
        const uint lane = thread_index_in_simdgroup;
        const uint r0 = thread_position_in_grid.y * R;
        const uint h = thread_position_in_grid.z;
        const uint T_len = uint(dims[0]);
        const uint H = uint(dims[1]);
        const uint D = uint(dims[2]);
        const uint write_s = uint(dims[3]);
        const uint emit_y = uint(dims[4]);
        if (h >= H || r0 >= D) return;

        const uint col0 = lane * E;
        const size_t s_base = (size_t(h) * D + r0) * D;
        float s[R][E];
        for (uint r = 0; r < R; ++r) {
            const size_t row_off = s_base + size_t(r) * D + col0;
            if (E == 4) {
                const float4 sv = *(const device float4*)(state_in + row_off);
                s[r][0] = sv.x; s[r][1] = sv.y; s[r][2] = sv.z; s[r][3] = sv.w;
            } else {
                for (uint i = 0; i < E; ++i) {
                    s[r][i] = state_in[row_off + i];
                }
            }
        }

        for (uint t = 0; t < T_len; ++t) {
            const size_t th_off = (size_t(t) * H + h) * D;
            const size_t c_off = th_off + col0;
            const float b = beta[size_t(t) * H + h];
            float kv[E];
            float av[E];
            if (E == 4) {
                const float4 k4 = *(const device float4*)(k + c_off);
                const float4 g4 = *(const device float4*)(g_log + c_off);
                kv[0] = k4.x; kv[1] = k4.y; kv[2] = k4.z; kv[3] = k4.w;
                av[0] = metal::precise::exp(g4.x);
                av[1] = metal::precise::exp(g4.y);
                av[2] = metal::precise::exp(g4.z);
                av[3] = metal::precise::exp(g4.w);
            } else {
                for (uint i = 0; i < E; ++i) {
                    kv[i] = k[c_off + i];
                    av[i] = metal::precise::exp(g_log[c_off + i]);
                }
            }
            float pred[R];
            for (uint r = 0; r < R; ++r) {
                float acc = 0.0f;
                for (uint i = 0; i < E; ++i) {
                    s[r][i] = s[r][i] * av[i];
                    acc += s[r][i] * kv[i];
                }
                pred[r] = acc;
            }
            if (emit_y != 0u) {
                float qv[E];
                if (E == 4) {
                    const float4 q4 = *(const device float4*)(q + c_off);
                    qv[0] = q4.x; qv[1] = q4.y; qv[2] = q4.z; qv[3] = q4.w;
                } else {
                    for (uint i = 0; i < E; ++i) {
                        qv[i] = q[c_off + i];
                    }
                }
                float out_acc[R];
                for (uint r = 0; r < R; ++r) {
                    const float sk = simd_sum(pred[r]);
                    const float v_err = b * (v[th_off + r0 + r] - sk);
                    float acc = 0.0f;
                    for (uint i = 0; i < E; ++i) {
                        s[r][i] = s[r][i] + v_err * kv[i];
                        acc += s[r][i] * qv[i];
                    }
                    out_acc[r] = acc;
                }
                for (uint r = 0; r < R; ++r) {
                    const float o = simd_sum(out_acc[r]);
                    if (lane == 0u) {
                        y[th_off + r0 + r] = o;
                    }
                }
            } else {
                for (uint r = 0; r < R; ++r) {
                    const float sk = simd_sum(pred[r]);
                    const float v_err = b * (v[th_off + r0 + r] - sk);
                    for (uint i = 0; i < E; ++i) {
                        s[r][i] = s[r][i] + v_err * kv[i];
                    }
                }
            }
        }

        if (write_s != 0u) {
            for (uint r = 0; r < R; ++r) {
                const size_t row_off = s_base + size_t(r) * D + col0;
                if (E == 4) {
                    *(device float4*)(state_out + row_off) = float4(s[r][0], s[r][1], s[r][2], s[r][3]);
                } else {
                    for (uint i = 0; i < E; ++i) {
                        state_out[row_off + i] = s[r][i];
                    }
                }
            }
        }
        )metal",
        "", true);

    const int seq_len = q.shape(0);
    const int num_heads = q.shape(1);
    const int head_dim = q.shape(2);
    const int elems = head_dim / 32;
    const int rows_per_sg = (elems <= 4) ? 4 : 2;
    const int groups_v = head_dim / rows_per_sg;
    const int tg_y = std::min(groups_v, 4);

    auto to_f32 = [](const Array& a) {
        return a.dtype() == mx::float32 ? a : mx::astype(a, mx::float32);
    };

    const std::array<int32_t, 5> dims_arr = {
        seq_len, num_heads, head_dim, write_state ? 1 : 0, write_y ? 1 : 0};
    Array dims(dims_arr.data(), {5}, mx::int32);

    const mx::Shape y_shape = write_y ? mx::Shape{seq_len, num_heads, head_dim} : mx::Shape{1};
    const mx::Shape s_shape = write_state ? mx::Shape{num_heads, head_dim, head_dim} : mx::Shape{1};

    auto outs = kernel(
        {to_f32(q), to_f32(k), to_f32(v), to_f32(g_log), to_f32(beta), to_f32(state_in), dims},
        {y_shape, s_shape}, {mx::float32, mx::float32},
        {32, groups_v, num_heads}, {32, tg_y, 1},
        {{"E", elems}, {"R", rows_per_sg}}, std::nullopt, false, {});
    return {outs[0], outs[1]};
}

// Single-launch fused output gate: RMSNorm(o_f32, o_norm, eps) * sigmoid(g_raw) -> BF16 [T, H*d].
inline Array vf_bailing_kda_output_gate_metal(const Array& o_f32, const Array& g_raw,
                                              const Array& o_norm, int num_heads,
                                              int head_dim, float eps) {
    static const auto kernel = vf::metal_kernel(
        "vf_bailing_kda_output_gate_metal",
        {"o_f32", "g_raw", "o_norm", "dims", "eps_buf"},
        {"gated"},
        R"metal(
        const uint lane = thread_index_in_simdgroup;
        const uint h = thread_position_in_grid.y;
        const uint t = thread_position_in_grid.z;
        const uint T_len = uint(dims[0]);
        const uint H = uint(dims[1]);
        const uint D = uint(dims[2]);
        if (t >= T_len || h >= H) return;

        const size_t base = (size_t(t) * H + h) * D;
        float vals[E];
        float sumsq = 0.0f;
        for (uint i = 0; i < E; ++i) {
            const uint col = lane + i * 32u;
            const float v = o_f32[base + col];
            vals[i] = v;
            sumsq += v * v;
        }
        const float inv_rms = metal::precise::rsqrt(simd_sum(sumsq) / float(D) + eps_buf[0]);
        for (uint i = 0; i < E; ++i) {
            const uint col = lane + i * 32u;
            const float normed = (vals[i] * inv_rms) * float(o_norm[col]);
            const float g = vf_bailing_sigmoid_f32(float(g_raw[base + col]));
            gated[base + col] = T(normed * g);
        }
        )metal",
        kBailingKdaMetalHeader, true);

    const int seq_len = o_f32.shape(0);
    const int elems = head_dim / 32;
    const int tg_y = std::min(num_heads, 4);
    const int grid_y = ((num_heads + tg_y - 1) / tg_y) * tg_y;

    auto to_bf16 = [](const Array& a) {
        return a.dtype() == mx::bfloat16 ? a : mx::astype(a, mx::bfloat16);
    };
    Array o_in = o_f32.dtype() == mx::float32 ? o_f32 : mx::astype(o_f32, mx::float32);

    const std::array<int32_t, 3> dims_arr = {seq_len, num_heads, head_dim};
    Array dims(dims_arr.data(), {3}, mx::int32);
    Array eps_buf(&eps, {1}, mx::float32);

    return kernel(
        {o_in, to_bf16(g_raw), to_bf16(o_norm), dims, eps_buf},
        {{seq_len, num_heads * head_dim}}, {mx::bfloat16},
        {32, grid_y, seq_len}, {32, tg_y, 1},
        {{"T", mx::bfloat16}, {"E", elems}}, std::nullopt, false, {})[0];
}

// Exact step-by-step KDA recurrence in FP32.
// Routes to the fused 1R+1W Metal kernel on GPU for supported head dimensions.
inline std::pair<Array, Array> kda_recurrence_scalar(const Array& q, const Array& k,
                                                     const Array& v, const Array& g_log,
                                                     const Array& beta,
                                                     const Array& state_in) {
    const int head_dim = q.shape(2);
    if (kda_metal_dim_supported(head_dim)) {
        return vf_bailing_kda_recurrence_metal(q, k, v, g_log, beta, state_in, true, true);
    }
    return kda_recurrence_scalar_ref(q, k, v, g_log, beta, state_in);
}

// Chunked KDA recurrence entrypoint.
// Routes to the fused 1R+1W Metal kernel on GPU while preserving chunk_size validation.
inline std::pair<Array, Array> kda_recurrence_chunk_wy(const Array& q, const Array& k,
                                                       const Array& v, const Array& g_log,
                                                       const Array& beta,
                                                       const Array& state_in,
                                                       int chunk_size = kKdaChunkSize) {
    if (chunk_size <= 0 || chunk_size > 16) {
        throw std::invalid_argument("KDA WY chunk size must be in 1..16 to prevent FP32 underflow");
    }
    const int head_dim = q.shape(2);
    if (kda_metal_dim_supported(head_dim)) {
        return vf_bailing_kda_recurrence_metal(q, k, v, g_log, beta, state_in, true, true);
    }
    return kda_recurrence_chunk_wy_ref(q, k, v, g_log, beta, state_in, chunk_size);
}

// Shared [head_dim] RMSNorm(eps=1e-6) * Sigmoid(g_proj) output gate.
inline Array kda_output_gate(const Array& o_f32, const Array& g_raw,
                             const Array& o_norm, int num_heads, int head_dim,
                             float eps) {
    if (kda_metal_dim_supported(head_dim)) {
        return vf_bailing_kda_output_gate_metal(o_f32, g_raw, o_norm, num_heads, head_dim, eps);
    }
    return kda_output_gate_ref(o_f32, g_raw, o_norm, num_heads, head_dim, eps);
}

// Forward pass for one KDA layer (updates state in place).
// Uses the 3-launch fused Metal pipeline on GPU for supported head dimensions.
inline Array kda_layer_forward(const Array& x, const KdaLayerWeights& weights,
                               KdaLayerState& state, const BailingV3Config& config,
                               bool exact_lanes = true,
                               bool force_scalar = false) {
    const int num_heads = config.num_heads;
    const int head_dim = config.head_dim;
    const int k_conv = config.short_conv_kernel_size;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    Array q_raw = linear_project(x, weights.q_proj, exact_lanes);
    Array k_raw = linear_project(x, weights.k_proj, exact_lanes);
    Array v_raw = linear_project(x, weights.v_proj, exact_lanes);
    Array f_raw = linear_project(x, weights.f_proj, exact_lanes);
    Array g_raw = linear_project(x, weights.g_proj, exact_lanes);
    Array b_raw = linear_project(x, weights.b_proj, exact_lanes);

    if (k_conv == 4 && kda_metal_dim_supported(head_dim)) {
        KdaPreworkResult pre = vf_bailing_kda_prework_metal(
            q_raw, k_raw, v_raw, f_raw, b_raw,
            state.conv_q, state.conv_k, state.conv_v,
            weights.q_conv1d, weights.k_conv1d, weights.v_conv1d,
            weights.a_log, weights.dt_bias,
            num_heads, head_dim, q_scale, config.rms_norm_eps, config.kda_lower_bound, true);
        auto [o_f32, next_rec] = vf_bailing_kda_recurrence_metal(
            pre.q_h, pre.k_h, pre.v_h, pre.g_log, pre.beta, state.recurrent, true, true);
        state.conv_q = pre.next_cq;
        state.conv_k = pre.next_ck;
        state.conv_v = pre.next_cv;
        state.recurrent = next_rec;
        Array gated = vf_bailing_kda_output_gate_metal(
            o_f32, g_raw, weights.o_norm, num_heads, head_dim, config.rms_norm_eps);
        return linear_project(gated, weights.o_proj, exact_lanes);
    }

    auto [q_conv, next_cq] = kda_causal_conv1d_silu(q_raw, state.conv_q, weights.q_conv1d, k_conv);
    auto [k_conv_out, next_ck] = kda_causal_conv1d_silu(k_raw, state.conv_k, weights.k_conv1d, k_conv);
    auto [v_conv, next_cv] = kda_causal_conv1d_silu(v_raw, state.conv_v, weights.v_conv1d, k_conv);

    const int seq_len = x.shape(0);
    Array q_h = kda_l2_norm(mx::reshape(q_conv, {seq_len, num_heads, head_dim}),
                            q_scale, config.rms_norm_eps);
    Array k_h = kda_l2_norm(mx::reshape(k_conv_out, {seq_len, num_heads, head_dim}),
                            1.0f, config.rms_norm_eps);
    Array v_h = mx::reshape(v_conv, {seq_len, num_heads, head_dim});

    Array g_log = kda_safe_gate_log_decay(
        f_raw, weights.a_log, weights.dt_bias, num_heads, head_dim, config.kda_lower_bound);
    Array beta = mx::sigmoid(mx::astype(b_raw, mx::float32));

    auto [o_f32, next_rec] = (seq_len == 1 || force_scalar)
        ? kda_recurrence_scalar(q_h, k_h, v_h, g_log, beta, state.recurrent)
        : kda_recurrence_chunk_wy(q_h, k_h, v_h, g_log, beta, state.recurrent,
                                  config.kda_chunk_size);

    state.conv_q = next_cq;
    state.conv_k = next_ck;
    state.conv_v = next_cv;
    state.recurrent = next_rec;

    Array gated = kda_output_gate(o_f32, g_raw, weights.o_norm,
                                  num_heads, head_dim, config.rms_norm_eps);
    return linear_project(gated, weights.o_proj, exact_lanes);
}

// Non-mutating KDA multi-step verify forward for speculative decoding (T = 2..8).
// Keeps the committed state untouched (zero T-way state snapshots, zero state writes)
// and returns the compact KdaReplayRecord needed for 0-ULP rs_replay commit/rollback.
inline std::pair<Array, KdaReplayRecord> kda_layer_verify_forward(
    const Array& x, const KdaLayerWeights& weights,
    const KdaLayerState& committed_state, const BailingV3Config& config) {
    const int num_heads = config.num_heads;
    const int head_dim = config.head_dim;
    const int k_conv = config.short_conv_kernel_size;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    KdaReplayRecord rec;
    rec.q_raw = linear_project(x, weights.q_proj, true);
    rec.k_raw = linear_project(x, weights.k_proj, true);
    rec.v_raw = linear_project(x, weights.v_proj, true);
    rec.f_raw = linear_project(x, weights.f_proj, true);
    rec.b_raw = linear_project(x, weights.b_proj, true);
    Array g_raw = linear_project(x, weights.g_proj, true);

    if (k_conv == 4 && kda_metal_dim_supported(head_dim)) {
        KdaPreworkResult pre = vf_bailing_kda_prework_metal(
            rec.q_raw, rec.k_raw, rec.v_raw, rec.f_raw, rec.b_raw,
            committed_state.conv_q, committed_state.conv_k, committed_state.conv_v,
            weights.q_conv1d, weights.k_conv1d, weights.v_conv1d,
            weights.a_log, weights.dt_bias,
            num_heads, head_dim, q_scale, config.rms_norm_eps, config.kda_lower_bound, false);
        auto [o_f32, unused_rec] = vf_bailing_kda_recurrence_metal(
            pre.q_h, pre.k_h, pre.v_h, pre.g_log, pre.beta,
            committed_state.recurrent, false, true);
        (void)unused_rec;
        Array gated = vf_bailing_kda_output_gate_metal(
            o_f32, g_raw, weights.o_norm, num_heads, head_dim, config.rms_norm_eps);
        Array out = linear_project(gated, weights.o_proj, true);
        return {out, rec};
    }

    auto [q_conv, unused_cq] = kda_causal_conv1d_silu(
        rec.q_raw, committed_state.conv_q, weights.q_conv1d, k_conv);
    auto [k_conv_out, unused_ck] = kda_causal_conv1d_silu(
        rec.k_raw, committed_state.conv_k, weights.k_conv1d, k_conv);
    auto [v_conv, unused_cv] = kda_causal_conv1d_silu(
        rec.v_raw, committed_state.conv_v, weights.v_conv1d, k_conv);
    (void)unused_cq;
    (void)unused_ck;
    (void)unused_cv;

    const int seq_len = x.shape(0);
    Array q_h = kda_l2_norm(mx::reshape(q_conv, {seq_len, num_heads, head_dim}),
                            q_scale, config.rms_norm_eps);
    Array k_h = kda_l2_norm(mx::reshape(k_conv_out, {seq_len, num_heads, head_dim}),
                            1.0f, config.rms_norm_eps);
    Array v_h = mx::reshape(v_conv, {seq_len, num_heads, head_dim});

    Array g_log = kda_safe_gate_log_decay(
        rec.f_raw, weights.a_log, weights.dt_bias, num_heads, head_dim, config.kda_lower_bound);
    Array beta = mx::sigmoid(mx::astype(rec.b_raw, mx::float32));

    auto [o_f32, unused_rec] = kda_recurrence_scalar(
        q_h, k_h, v_h, g_log, beta, committed_state.recurrent);
    (void)unused_rec;

    Array gated = kda_output_gate(o_f32, g_raw, weights.o_norm,
                                  num_heads, head_dim, config.rms_norm_eps);
    Array out = linear_project(gated, weights.o_proj, true);
    return {out, rec};
}

// Zero-snapshot rs_replay commit: replays only the accepted prefix [0, kept_steps)
// onto the single committed state for exact 0-ULP parity at any accept point.
inline void kda_commit_replay(KdaLayerState& state, const KdaLayerWeights& weights,
                              const BailingV3Config& config,
                              const KdaReplayRecord& rec, int kept_steps) {
    if (kept_steps <= 0) {
        return;
    }
    const int num_heads = config.num_heads;
    const int head_dim = config.head_dim;
    const int proj_dim = num_heads * head_dim;
    const int k_conv = config.short_conv_kernel_size;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    Array q_sub = mx::slice(rec.q_raw, {0, 0}, {kept_steps, proj_dim});
    Array k_sub = mx::slice(rec.k_raw, {0, 0}, {kept_steps, proj_dim});
    Array v_sub = mx::slice(rec.v_raw, {0, 0}, {kept_steps, proj_dim});
    Array f_sub = mx::slice(rec.f_raw, {0, 0}, {kept_steps, proj_dim});
    Array b_sub = mx::slice(rec.b_raw, {0, 0}, {kept_steps, num_heads});

    if (k_conv == 4 && kda_metal_dim_supported(head_dim)) {
        KdaPreworkResult pre = vf_bailing_kda_prework_metal(
            q_sub, k_sub, v_sub, f_sub, b_sub,
            state.conv_q, state.conv_k, state.conv_v,
            weights.q_conv1d, weights.k_conv1d, weights.v_conv1d,
            weights.a_log, weights.dt_bias,
            num_heads, head_dim, q_scale, config.rms_norm_eps, config.kda_lower_bound, true);
        auto [unused_o, next_rec] = vf_bailing_kda_recurrence_metal(
            pre.q_h, pre.k_h, pre.v_h, pre.g_log, pre.beta, state.recurrent, true, false);
        (void)unused_o;
        state.conv_q = pre.next_cq;
        state.conv_k = pre.next_ck;
        state.conv_v = pre.next_cv;
        state.recurrent = next_rec;
        return;
    }

    auto [q_conv, next_cq] = kda_causal_conv1d_silu(q_sub, state.conv_q, weights.q_conv1d, k_conv);
    auto [k_conv_out, next_ck] = kda_causal_conv1d_silu(k_sub, state.conv_k, weights.k_conv1d, k_conv);
    auto [v_conv, next_cv] = kda_causal_conv1d_silu(v_sub, state.conv_v, weights.v_conv1d, k_conv);

    Array q_h = kda_l2_norm(mx::reshape(q_conv, {kept_steps, num_heads, head_dim}),
                            q_scale, config.rms_norm_eps);
    Array k_h = kda_l2_norm(mx::reshape(k_conv_out, {kept_steps, num_heads, head_dim}),
                            1.0f, config.rms_norm_eps);
    Array v_h = mx::reshape(v_conv, {kept_steps, num_heads, head_dim});

    Array g_log = kda_safe_gate_log_decay(
        f_sub, weights.a_log, weights.dt_bias, num_heads, head_dim, config.kda_lower_bound);
    Array beta = mx::sigmoid(mx::astype(b_sub, mx::float32));

    auto [unused_o, next_rec] = kda_recurrence_scalar(
        q_h, k_h, v_h, g_log, beta, state.recurrent);
    (void)unused_o;

    state.conv_q = next_cq;
    state.conv_k = next_ck;
    state.conv_v = next_cv;
    state.recurrent = next_rec;
}

}  // namespace vf::bailing
