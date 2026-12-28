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
#include "row_contiguous.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace vf::bailing {

// Set VESPERFORGE_BAILING_FUSED_OPS=0 to run the unfused reference path for comparison.
inline bool bailing_fused_ops_enabled() {
    const char* env = std::getenv("VESPERFORGE_BAILING_FUSED_OPS");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

inline std::atomic<uint64_t>& bailing_fused_norm_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t bailing_fused_norm_dispatch_count() {
    return bailing_fused_norm_dispatch_counter().load(std::memory_order_relaxed);
}

inline Array rms_norm_f32(const Array& x, const Array& weight, float eps) {
    Array xf = mx::astype(x, mx::float32);
    Array wf = mx::astype(weight, mx::float32);
    Array inv_rms = mx::rsqrt(mx::mean(mx::square(xf), -1, true) + Array(eps));
    return xf * inv_rms * wf;
}

inline bool bailing_rms_norm_metal_dim_supported(int d) {
    return ((d >= 128 && d <= 512) || (d > 1024 && d <= 4096)) && (d % 4) == 0;
}

inline int bailing_rms_norm_metal_tg(int d) {
    return (d <= 512) ? 32 : std::min(vf::max_threadgroup_threads, ((d / 4 + 31) / 32) * 32);
}

inline Array rms_norm_metal_kernel(const Array& x, const Array& weight, float eps) {
    static const auto kernel = vf::metal_kernel(
        "vf_bailing_rms_norm_bf16",
        {"x", "w", "eps_buf"},
        {"out"},
        R"metal(
        #pragma clang fp contract(off)
        const uint row = threadgroup_position_in_grid.x;
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint rows = uint(x_shape[0]);
        const uint D = uint(x_shape[1]);
        const uint TG = threads_per_threadgroup.x;
        if (row >= rows) return;

        const size_t base = size_t(row) * size_t(D);
        float4 vals[4];
        float acc = 0.0f;
        uint it = 0u;
        for (uint col = tid * 4u; col < D; col += TG * 4u, ++it) {
            const float4 v = float4(*(const device packed_bfloat4*)(x + base + col));
            vals[it] = v;
            const float4 sq = v * v;
            acc = (((acc + sq.x) + sq.y) + sq.z) + sq.w;
        }

        acc = simd_sum(acc);
        threadgroup float sg_sums[32];
        if (lane == 0u) {
            sg_sums[sg] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint num_sg = TG / 32u;
        if (sg == 0u) {
            float s = (lane < num_sg) ? sg_sums[lane] : 0.0f;
            s = simd_sum(s);
            if (lane == 0u) {
                sg_sums[0] = metal::precise::rsqrt(s * (1.0f / float(D)) + eps_buf[0]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv = sg_sums[0];
        it = 0u;
        for (uint col = tid * 4u; col < D; col += TG * 4u, ++it) {
            const float4 wv = float4(*(const device packed_bfloat4*)(w + col));
            const float4 o = (vals[it] * inv) * wv;
            *(device packed_bfloat4*)(out + base + col) =
                packed_bfloat4(bfloat16_t(o.x), bfloat16_t(o.y), bfloat16_t(o.z), bfloat16_t(o.w));
        }
        )metal");

    const int rows = x.shape(0);
    const int d = x.shape(1);
    const int tg = bailing_rms_norm_metal_tg(d);
    Array x_c = mx::contiguous(x);
    Array w_c = mx::contiguous(weight);
    Array eps_buf(&eps, {1}, mx::float32);
    return kernel({x_c, w_c, eps_buf}, {{rows, d}}, {mx::bfloat16},
                  {rows * tg, 1, 1}, {tg, 1, 1}, {}, std::nullopt, false, {})[0];
}

inline bool rms_norm_metal_1024_launches() {
    static const bool launched = vf::launches("Bailing RMSNorm 1024-thread", [] {
        auto probe = rms_norm_metal_kernel(
            mx::zeros({1, 4096}, mx::bfloat16), mx::ones({4096}, mx::bfloat16), 1e-6f);
        mx::eval(probe);
    });
    return launched;
}

inline Array rms_norm_metal(const Array& x, const Array& weight, float eps) {
    bailing_fused_norm_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
    return rms_norm_metal_kernel(x, weight, eps);
}

inline Array rms_norm(const Array& x, const Array& weight, float eps,
                      mx::Dtype out_dtype = mx::bfloat16) {
    if (bailing_fused_ops_enabled() &&
        mx::default_device() == mx::Device::gpu &&
        out_dtype == mx::bfloat16 &&
        x.ndim() == 2 && weight.ndim() == 1 &&
        x.dtype() == mx::bfloat16 && weight.dtype() == mx::bfloat16) {
        const int rows = x.shape(0);
        const int d = x.shape(1);
        if (rows > 0 && weight.shape(0) == d && bailing_rms_norm_metal_dim_supported(d)) {
            const int tg = bailing_rms_norm_metal_tg(d);
            if (static_cast<size_t>(rows) * static_cast<size_t>(tg) <=
                    static_cast<size_t>(std::numeric_limits<int>::max()) &&
                (tg <= 512 || rms_norm_metal_1024_launches())) {
                return rms_norm_metal(x, weight, eps);
            }
        }
    }
    Array y = rms_norm_f32(x, weight, eps);
    return y.dtype() == out_dtype ? y : mx::astype(y, out_dtype);
}

inline std::pair<Array, Array> residual_rms_norm_metal_kernel(const Array& a, const Array& b,
                                                              const Array& weight, float eps) {
    static const auto kernel = vf::metal_kernel(
        "vf_bailing_residual_rms_norm_bf16",
        {"a", "b", "w", "eps_buf"},
        {"h_out", "norm_out"},
        R"metal(
        #pragma clang fp contract(off)
        const uint row = threadgroup_position_in_grid.x;
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint rows = uint(a_shape[0]);
        const uint D = uint(a_shape[1]);
        const uint TG = threads_per_threadgroup.x;
        if (row >= rows) return;

        const size_t base = size_t(row) * size_t(D);
        float4 vals[4];
        float acc = 0.0f;
        uint it = 0u;
        for (uint col = tid * 4u; col < D; col += TG * 4u, ++it) {
            const float4 av = float4(*(const device packed_bfloat4*)(a + base + col));
            const float4 bv = float4(*(const device packed_bfloat4*)(b + base + col));
            const float4 s_f32 = av + bv;
            const packed_bfloat4 h_bf = packed_bfloat4(
                bfloat16_t(s_f32.x), bfloat16_t(s_f32.y),
                bfloat16_t(s_f32.z), bfloat16_t(s_f32.w));
            *(device packed_bfloat4*)(h_out + base + col) = h_bf;
            const float4 v = float4(h_bf);
            vals[it] = v;
            const float4 sq = v * v;
            acc = (((acc + sq.x) + sq.y) + sq.z) + sq.w;
        }

        acc = simd_sum(acc);
        threadgroup float sg_sums[32];
        if (lane == 0u) {
            sg_sums[sg] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint num_sg = TG / 32u;
        if (sg == 0u) {
            float s = (lane < num_sg) ? sg_sums[lane] : 0.0f;
            s = simd_sum(s);
            if (lane == 0u) {
                sg_sums[0] = metal::precise::rsqrt(s * (1.0f / float(D)) + eps_buf[0]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv = sg_sums[0];
        it = 0u;
        for (uint col = tid * 4u; col < D; col += TG * 4u, ++it) {
            const float4 wv = float4(*(const device packed_bfloat4*)(w + col));
            const float4 o = (vals[it] * inv) * wv;
            *(device packed_bfloat4*)(norm_out + base + col) =
                packed_bfloat4(bfloat16_t(o.x), bfloat16_t(o.y), bfloat16_t(o.z), bfloat16_t(o.w));
        }
        )metal");

    const int rows = a.shape(0);
    const int d = a.shape(1);
    const int tg = bailing_rms_norm_metal_tg(d);
    Array a_c = mx::contiguous(a);
    Array b_c = mx::contiguous(b);
    Array w_c = mx::contiguous(weight);
    Array eps_buf(&eps, {1}, mx::float32);
    auto outs = kernel({a_c, b_c, w_c, eps_buf}, {{rows, d}, {rows, d}},
                       {mx::bfloat16, mx::bfloat16},
                       {rows * tg, 1, 1}, {tg, 1, 1}, {}, std::nullopt, false, {});
    return {outs[0], outs[1]};
}

inline bool residual_rms_norm_metal_1024_launches() {
    static const bool launched = vf::launches("Bailing residual RMSNorm 1024-thread", [] {
        Array z = mx::zeros({1, 4096}, mx::bfloat16);
        auto [h, n] = residual_rms_norm_metal_kernel(z, z, mx::ones({4096}, mx::bfloat16), 1e-6f);
        mx::eval({h, n});
    });
    return launched;
}

inline std::pair<Array, Array> residual_rms_norm_metal(const Array& a, const Array& b,
                                                       const Array& weight, float eps) {
    bailing_fused_norm_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
    return residual_rms_norm_metal_kernel(a, b, weight, eps);
}

// Fuses BF16 residual addition and RMSNorm into a single pass over memory.
inline std::pair<Array, Array> residual_rms_norm(const Array& a, const Array& b,
                                                 const Array& weight, float eps) {
    if (bailing_fused_ops_enabled() &&
        mx::default_device() == mx::Device::gpu &&
        a.ndim() == 2 && b.ndim() == 2 && weight.ndim() == 1 &&
        a.shape(0) == b.shape(0) && a.shape(1) == b.shape(1) &&
        a.dtype() == mx::bfloat16 && b.dtype() == mx::bfloat16 &&
        weight.dtype() == mx::bfloat16) {
        const int rows = a.shape(0);
        const int d = a.shape(1);
        if (rows > 0 && weight.shape(0) == d && bailing_rms_norm_metal_dim_supported(d)) {
            const int tg = bailing_rms_norm_metal_tg(d);
            if (static_cast<size_t>(rows) * static_cast<size_t>(tg) <=
                    static_cast<size_t>(std::numeric_limits<int>::max()) &&
                (tg <= 512 || residual_rms_norm_metal_1024_launches())) {
                return residual_rms_norm_metal(a, b, weight, eps);
            }
        }
    }
    Array h = mx::astype(mx::astype(a, mx::float32) + mx::astype(b, mx::float32), mx::bfloat16);
    Array y = rms_norm(h, weight, eps);
    return {h, y};
}

struct KdaLayerWeights {
    LinearWeight q_proj;
    LinearWeight k_proj;
    LinearWeight v_proj;
    LinearWeight f_proj;
    LinearWeight g_proj;
    LinearWeight qkvfg_proj;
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
               f_proj.nbytes() + g_proj.nbytes() + qkvfg_proj.nbytes() + b_proj.nbytes() + o_proj.nbytes() +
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
        bailing_sigmoid_source, true);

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
// Covers decode (T=1), verify (T=2..8, write_state=0), replay (write_y=0), and short prefill (T<64).
// Runtime dims buffer holds (T, H, d, write_state, write_y) for zero T-specialized JIT compiles.
inline std::pair<Array, Array> vf_bailing_kda_recurrence_stock_metal(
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

// Percore exact serial KDA recurrence kernel for D_k == D_v == 128 prefill (T >= 64).
// Stages 12-token blocks in threadgroup memory and assigns 8 lanes x 16 keys per value row
// with the exact same FP32 reduction tree as the 32-lane stock kernel for 0-ULP parity.
inline std::pair<Array, Array> vf_bailing_kda_recurrence_percore_metal(
    const Array& q, const Array& k, const Array& v,
    const Array& g_log, const Array& beta, const Array& state_in,
    bool write_state = true, bool write_y = true, int cb_rows = 32) {
    static const auto kernel = vf::metal_kernel(
        "vf_bailing_kda_recurrence_percore_metal",
        {"q", "k", "v", "g_log", "beta", "state_in", "dims"},
        {"y", "state_out"},
        R"metal(
        constexpr uint DK = 128;
        constexpr uint TB = 12;
        constexpr uint NT = CB * 8;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = tid & 7u;
        const uint c = tid >> 3;
        const uint T_len = uint(dims[0]);
        const uint H = uint(dims[1]);
        const uint write_s = uint(dims[3]);
        const uint emit_y = uint(dims[4]);
        const uint tg_x = threadgroup_position_in_grid.x;
        const uint h = tg_x % H;
        const uint tile = tg_x / H;
        const uint row = tile * CB + c;
        const size_t s_base = (size_t(h) * DK + row) * DK;
        const uint chunk = lane * 4u;

        threadgroup float4 q_s[TB][DK / 4];
        threadgroup float4 k_s[TB][DK / 4];
        threadgroup float4 decay_s[TB][DK / 4];
        threadgroup float v_s[TB][CB];
        threadgroup float beta_s[TB];

        float state[4][4];
        for (uint j = 0; j < 4u; ++j) {
            const float4 sv = *(const device float4*)(state_in + s_base + (chunk + j) * 4u);
            state[j][0] = sv.x; state[j][1] = sv.y; state[j][2] = sv.z; state[j][3] = sv.w;
        }

        for (uint start = 0; start < T_len; start += TB) {
            const uint count = min(T_len - start, TB);
            for (uint j = tid; j < count * (DK / 4); j += NT) {
                const uint t = j / (DK / 4);
                const uint d = j % (DK / 4);
                const size_t token_head = size_t(start + t) * H + h;
                const size_t off = token_head * DK + size_t(d) * 4u;
                if (emit_y != 0u) {
                    q_s[t][d] = *(const device float4*)(q + off);
                }
                k_s[t][d] = *(const device float4*)(k + off);
                const float4 g4 = *(const device float4*)(g_log + off);
                decay_s[t][d] = float4(
                    metal::precise::exp(g4.x),
                    metal::precise::exp(g4.y),
                    metal::precise::exp(g4.z),
                    metal::precise::exp(g4.w)
                );
                if (d == 0u) {
                    beta_s[t] = beta[token_head];
                }
            }
            for (uint j = tid; j < count * CB; j += NT) {
                const uint t = j / CB;
                const uint r = j % CB;
                const size_t off = (size_t(start + t) * H + h) * DK + tile * CB;
                v_s[t][r] = v[off + r];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint t = 0; t < count; ++t) {
                const size_t off = (size_t(start + t) * H + h) * DK;
                float prediction[4];
                float4 k4[4];
                for (uint j = 0; j < 4u; ++j) {
                    const uint pos = chunk + j;
                    const float4 gate = decay_s[t][pos];
                    k4[j] = k_s[t][pos];
                    float acc = 0.0f;
                    state[j][0] = state[j][0] * gate.x; acc += state[j][0] * k4[j].x;
                    state[j][1] = state[j][1] * gate.y; acc += state[j][1] * k4[j].y;
                    state[j][2] = state[j][2] * gate.z; acc += state[j][2] * k4[j].z;
                    state[j][3] = state[j][3] * gate.w; acc += state[j][3] * k4[j].w;
                    prediction[j] = acc;
                }
                const float v_err = beta_s[t] * (v_s[t][c] - vf_bailing_percore_sum(prediction));
                if (emit_y != 0u) {
                    float result[4];
                    for (uint j = 0; j < 4u; ++j) {
                        const float4 q4 = q_s[t][chunk + j];
                        float acc = 0.0f;
                        state[j][0] = state[j][0] + v_err * k4[j].x; acc += state[j][0] * q4.x;
                        state[j][1] = state[j][1] + v_err * k4[j].y; acc += state[j][1] * q4.y;
                        state[j][2] = state[j][2] + v_err * k4[j].z; acc += state[j][2] * q4.z;
                        state[j][3] = state[j][3] + v_err * k4[j].w; acc += state[j][3] * q4.w;
                        result[j] = acc;
                    }
                    const float out = vf_bailing_percore_sum(result);
                    if (lane == 0u) {
                        y[off + row] = out;
                    }
                } else {
                    for (uint j = 0; j < 4u; ++j) {
                        state[j][0] = state[j][0] + v_err * k4[j].x;
                        state[j][1] = state[j][1] + v_err * k4[j].y;
                        state[j][2] = state[j][2] + v_err * k4[j].z;
                        state[j][3] = state[j][3] + v_err * k4[j].w;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (write_s != 0u) {
            for (uint j = 0; j < 4u; ++j) {
                *(device float4*)(state_out + s_base + (chunk + j) * 4u) =
                    float4(state[j][0], state[j][1], state[j][2], state[j][3]);
            }
        }
        )metal",
        R"metal(
        inline float vf_bailing_percore_sum(const thread float* partial) {
            float out = (partial[0] + partial[1]) + (partial[2] + partial[3]);
            out += simd_shuffle_xor(out, ushort(1));
            out += simd_shuffle_xor(out, ushort(2));
            out += simd_shuffle_xor(out, ushort(4));
            return out;
        }
        )metal",
        true);

    const int seq_len = q.shape(0);
    const int num_heads = q.shape(1);
    const int head_dim = q.shape(2);
    if (head_dim != 128 || cb_rows <= 0 || (head_dim % cb_rows) != 0) {
        throw std::invalid_argument("bailing KDA percore requires head_dim == 128 and head_dim % cb_rows == 0");
    }

    auto to_f32 = [](const Array& a) {
        return a.dtype() == mx::float32 ? a : mx::astype(a, mx::float32);
    };

    const std::array<int32_t, 5> dims_arr = {
        seq_len, num_heads, head_dim, write_state ? 1 : 0, write_y ? 1 : 0};
    Array dims(dims_arr.data(), {5}, mx::int32);

    const mx::Shape y_shape = write_y ? mx::Shape{seq_len, num_heads, head_dim} : mx::Shape{1};
    const mx::Shape s_shape = write_state ? mx::Shape{num_heads, head_dim, head_dim} : mx::Shape{1};
    const int tiles_per_head = head_dim / cb_rows;
    const int64_t total_tgs_i64 = static_cast<int64_t>(num_heads) * static_cast<int64_t>(tiles_per_head);
    const int threads = cb_rows * 8;
    if (total_tgs_i64 <= 0 ||
        static_cast<int64_t>(threads) * total_tgs_i64 > static_cast<int64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("bailing KDA percore_v grid size overflows int");
    }
    const int total_tgs = static_cast<int>(total_tgs_i64);

    auto outs = kernel(
        {to_f32(q), to_f32(k), to_f32(v), to_f32(g_log), to_f32(beta), to_f32(state_in), dims},
        {y_shape, s_shape}, {mx::float32, mx::float32},
        {threads * total_tgs, 1, 1}, {threads, 1, 1},
        {{"CB", cb_rows}}, std::nullopt, false, {});
    return {outs[0], outs[1]};
}

struct KdaFusedResult {
    Array o_f32;
    Array state_out;
    Array next_cq;
    Array next_ck;
    Array next_cv;
};

struct KdaFusedGatedResult {
    Array gated;
    Array state_out;
    Array next_cq;
    Array next_ck;
    Array next_cv;
};

struct KdaCohortGatedResult {
    Array gated;
    Array next_conv;  // [W * 9, P] BF16 when write_conv_state, else [1]
    std::array<Array, 4> state_out;
    int width = 0;

    KdaCohortGatedResult()
        : gated(Array(0.0f)),
          next_conv(Array(0.0f)),
          state_out{Array(0.0f), Array(0.0f), Array(0.0f), Array(0.0f)} {}
};

struct KdaCohortCommitResult {
    Array next_conv;  // [W * 9, P] BF16
    std::array<Array, 4> state_out;
    int width = 0;

    KdaCohortCommitResult()
        : next_conv(Array(0.0f)),
          state_out{Array(0.0f), Array(0.0f), Array(0.0f), Array(0.0f)} {}
};

// Whole-cohort micro-batch record for zero-slice W=2..4 rs_replay commit.
// Stores the unsplit [total_t, ...] projected tensors once per KDA layer with per-lane offsets.
struct KdaCohortReplayRecord {
    Array q_raw;  // [total_t, H * d] BF16
    Array k_raw;  // [total_t, H * d] BF16
    Array v_raw;  // [total_t, H * d] BF16
    Array f_raw;  // [total_t, H * d] BF16
    Array b_raw;  // [total_t, H] BF16
    int width = 0;
    int t0 = 0;
    std::array<int, 5> lane_offsets = {0, 0, 0, 0, 0};

    KdaCohortReplayRecord()
        : q_raw(Array(0.0f)),
          k_raw(Array(0.0f)),
          v_raw(Array(0.0f)),
          f_raw(Array(0.0f)),
          b_raw(Array(0.0f)) {}

    std::array<int, 5> resolved_offsets() const {
        if (width >= 1 && width <= 4 && lane_offsets[static_cast<size_t>(width)] > 0) {
            return lane_offsets;
        }
        std::array<int, 5> offs = {0, 0, 0, 0, 0};
        if (width >= 1 && width <= 4 && t0 > 0) {
            for (int w = 1; w <= width; ++w) {
                offs[static_cast<size_t>(w)] = w * t0;
            }
        }
        return offs;
    }

    int max_lane_len() const {
        if (width < 1 || width > 4) {
            return 0;
        }
        const auto offs = resolved_offsets();
        int max_len = 0;
        for (int w = 0; w < width; ++w) {
            max_len = std::max(max_len, offs[static_cast<size_t>(w + 1)] - offs[static_cast<size_t>(w)]);
        }
        return max_len;
    }
};

struct KdaPreworkQkdResult {
    Array q_h;
    Array k_h;
    Array decay;
    Array beta;
    Array next_cq;
    Array next_ck;
};

struct KdaPercoreVResult {
    Array o_f32;
    Array state_out;
    Array next_cv;
};

struct KdaPercoreVGatedResult {
    Array gated;
    Array state_out;
    Array next_cv;
};

inline uint64_t& kda_qkd_vfuse_dispatch_counter() {
    thread_local uint64_t count = 0;
    return count;
}

inline uint64_t kda_qkd_vfuse_dispatch_count() {
    return kda_qkd_vfuse_dispatch_counter();
}

inline uint64_t& kda_percore_v_epilogue_dispatch_counter() {
    thread_local uint64_t count = 0;
    return count;
}

inline uint64_t kda_percore_v_epilogue_dispatch_count() {
    return kda_percore_v_epilogue_dispatch_counter();
}

inline uint64_t& kda_cohort_dispatch_counter() {
    thread_local uint64_t count = 0;
    return count;
}

inline uint64_t kda_cohort_dispatch_count() {
    return kda_cohort_dispatch_counter();
}

inline uint64_t& kda_cohort_commit_dispatch_counter() {
    thread_local uint64_t count = 0;
    return count;
}

inline uint64_t kda_cohort_commit_dispatch_count() {
    return kda_cohort_commit_dispatch_counter();
}

inline uint64_t& kda_stock_fused_dispatch_counter() {
    thread_local uint64_t count = 0;
    return count;
}

inline uint64_t kda_stock_fused_dispatch_count() {
    return kda_stock_fused_dispatch_counter();
}

inline std::atomic<uint64_t>& kda_prefill_fused_cohort_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t kda_prefill_fused_cohort_dispatch_count() {
    return kda_prefill_fused_cohort_dispatch_counter().load(std::memory_order_relaxed);
}

// Set VESPERFORGE_BAILING_KDA_FUSED=0 for the stock three-kernel KDA control path.
inline bool kda_fused_env_enabled() {
    const char* setting = std::getenv("VESPERFORGE_BAILING_KDA_FUSED");
    return !(setting && std::string_view(setting) == "0");
}

// Set VESPERFORGE_BAILING_KDA_FUSED_EPILOGUE=0 to disable the in-kernel output gate epilogue.
inline bool kda_fused_epilogue_env_enabled() {
    const char* setting = std::getenv("VESPERFORGE_BAILING_KDA_FUSED_EPILOGUE");
    return !(setting && std::string_view(setting) == "0");
}

// Set VESPERFORGE_BAILING_KDA_COHORT=0 to disable W=2..4 cross-lane KDA batching.
inline bool kda_cohort_env_enabled() {
    const char* setting = std::getenv("VESPERFORGE_BAILING_KDA_COHORT");
    return !(setting && std::string_view(setting) == "0");
}

// Set VESPERFORGE_BAILING_KDA_COHORT_COMMIT=0 to disable W=2..4 batched KDA rs_replay commit.
inline bool kda_cohort_commit_env_enabled() {
    const char* setting = std::getenv("VESPERFORGE_BAILING_KDA_COHORT_COMMIT");
    return !(setting && std::string_view(setting) == "0");
}

// Set VESPERFORGE_BAILING_KDA_PREFILL_FUSED_COHORT=0 to disable single-pass prefill KDA cohort fusion.
inline bool kda_prefill_fused_cohort_env_enabled() {
    const char* setting = std::getenv("VESPERFORGE_BAILING_KDA_PREFILL_FUSED_COHORT");
    return !(setting && std::string_view(setting) == "0");
}

inline void validate_kda_float_dtype(const Array& a, const char* name) {
    if (a.dtype() != mx::bfloat16 && a.dtype() != mx::float16 && a.dtype() != mx::float32) {
        throw std::invalid_argument(std::string("bailing KDA invalid floating dtype: ") + name);
    }
}

inline void validate_kda_conv_weight(const Array& w, int proj_dim, const char* name) {
    validate_kda_float_dtype(w, name);
    const bool ok_2d = (w.ndim() == 2 && w.shape(0) == proj_dim && w.shape(1) == 4);
    const bool ok_3d = (w.ndim() == 3 && w.shape(0) == proj_dim && w.shape(1) == 1 && w.shape(2) == 4);
    if (!ok_2d && !ok_3d) {
        throw std::invalid_argument(std::string("bailing KDA invalid conv weight shape: ") + name);
    }
}

inline void validate_kda_fused_inputs(
    const Array& q_raw, const Array& k_raw, const Array& v_raw,
    const Array& f_raw, const Array& b_raw,
    const Array& conv_q, const Array& conv_k, const Array& conv_v,
    const Array& w_q, const Array& w_k, const Array& w_v,
    const Array& a_log, const Array& dt_bias, const Array& state_in,
    int num_heads, int head_dim) {
    if (num_heads <= 0 || head_dim <= 0) {
        throw std::invalid_argument("bailing KDA requires positive num_heads and head_dim");
    }
    if (static_cast<int64_t>(num_heads) * static_cast<int64_t>(head_dim) >
        static_cast<int64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("bailing KDA num_heads * head_dim overflows int");
    }
    validate_kda_float_dtype(q_raw, "q_raw");
    validate_kda_float_dtype(k_raw, "k_raw");
    validate_kda_float_dtype(v_raw, "v_raw");
    validate_kda_float_dtype(f_raw, "f_raw");
    validate_kda_float_dtype(b_raw, "b_raw");
    validate_kda_float_dtype(conv_q, "conv_q");
    validate_kda_float_dtype(conv_k, "conv_k");
    validate_kda_float_dtype(conv_v, "conv_v");
    validate_kda_float_dtype(a_log, "a_log");
    validate_kda_float_dtype(dt_bias, "dt_bias");
    validate_kda_float_dtype(state_in, "state_in");
    if (q_raw.ndim() != 2 || k_raw.ndim() != 2 || v_raw.ndim() != 2 ||
        f_raw.ndim() != 2 || b_raw.ndim() != 2) {
        throw std::invalid_argument("bailing KDA raw inputs must be rank 2");
    }
    const int seq_len = q_raw.shape(0);
    const int proj_dim = num_heads * head_dim;
    if (seq_len < 0 ||
        q_raw.shape(1) != proj_dim ||
        k_raw.shape(0) != seq_len || k_raw.shape(1) != proj_dim ||
        v_raw.shape(0) != seq_len || v_raw.shape(1) != proj_dim ||
        f_raw.shape(0) != seq_len || f_raw.shape(1) != proj_dim ||
        b_raw.shape(0) != seq_len || b_raw.shape(1) != num_heads) {
        throw std::invalid_argument("bailing KDA raw input shape mismatch");
    }
    if (conv_q.ndim() != 2 || conv_q.shape(0) != 3 || conv_q.shape(1) != proj_dim ||
        conv_k.ndim() != 2 || conv_k.shape(0) != 3 || conv_k.shape(1) != proj_dim ||
        conv_v.ndim() != 2 || conv_v.shape(0) != 3 || conv_v.shape(1) != proj_dim) {
        throw std::invalid_argument("bailing KDA conv state shape mismatch");
    }
    validate_kda_conv_weight(w_q, proj_dim, "w_q");
    validate_kda_conv_weight(w_k, proj_dim, "w_k");
    validate_kda_conv_weight(w_v, proj_dim, "w_v");
    if (a_log.ndim() != 1 || a_log.shape(0) != num_heads ||
        dt_bias.ndim() != 1 || dt_bias.shape(0) != proj_dim) {
        throw std::invalid_argument("bailing KDA decay parameter shape mismatch");
    }
    if (state_in.ndim() != 3 || state_in.shape(0) != num_heads ||
        state_in.shape(1) != head_dim || state_in.shape(2) != head_dim) {
        throw std::invalid_argument("bailing KDA recurrent state shape mismatch");
    }
}

inline Array bailing_kda_prework_qkd_dims(
    int seq_len, int num_heads, int head_dim, bool write_conv_state) {
    std::array<int32_t, 8> dims_arr{};
    dims_arr[0] = seq_len;
    dims_arr[1] = num_heads;
    dims_arr[2] = head_dim;
    dims_arr[3] = write_conv_state ? 1 : 0;
    return Array(dims_arr.data(), {8}, mx::int32);
}

inline Array bailing_kda_prework_qkd_params(
    float q_scale, float eps, float lower_bound) {
    std::array<float, 8> params_arr{};
    params_arr[0] = q_scale;
    params_arr[1] = eps;
    params_arr[2] = lower_bound;
    return Array(params_arr.data(), {8}, mx::float32);
}

// QKD-only prework kernel for prefill (T >= 64, head_dim == 128):
// Computes q_out, k_out, decay_out = exp(g_log) once per element, beta, next_cq, and next_ck.
// Drops v_out materialization so percore recurrence fuses V conv1d + SiLU with zero redundancy.
// Uses 256 threads (8 SIMD groups per threadgroup), 128-bit coalesced vector loads/stores,
// {8} device metadata buffers, and a 4 KiB per-threadgroup scratchpad to preserve 0-ULP reduction order.
inline KdaPreworkQkdResult vf_bailing_kda_prework_qkd_metal(
    const Array& q_raw, const Array& k_raw,
    const Array& f_raw, const Array& b_raw,
    const Array& conv_q, const Array& conv_k,
    const Array& w_q, const Array& w_k,
    const Array& a_log, const Array& dt_bias,
    int num_heads, int head_dim, float q_scale, float eps, float lower_bound,
    bool write_conv_state = true) {
    if (head_dim != 128) {
        throw std::invalid_argument("bailing KDA QKD prework requires head_dim == 128");
    }
    static const auto kernel = vf::metal_kernel(
        "vf_bailing_kda_prework_qkd_metal",
        {"q_raw", "k_raw", "f_raw", "b_raw",
         "conv_q", "conv_k", "w_q", "w_k",
         "a_log", "dt_bias", "dims", "params"},
        {"q_out", "k_out", "decay_out", "beta", "next_cq", "next_ck"},
        R"metal(
        #pragma clang fp contract(off)
        constexpr uint D = 128u;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint yh = threadgroup_position_in_grid.z * 8u + sg;
        const uint t = threadgroup_position_in_grid.y;
        const uint T_len = uint(dims[0]);
        const uint H = uint(dims[1]);
        const uint write_conv = uint(dims[3]);
        if (t >= T_len || yh >= 3u * H) return;

        const uint stream = (yh < H) ? 0u : ((yh < 2u * H) ? 1u : 2u);
        const uint h = yh - stream * H;
        const uint col0 = lane * 4u;
        const size_t P = size_t(H) * size_t(D);
        const size_t ch0 = size_t(h) * size_t(D) + size_t(col0);
        const size_t th_base = (size_t(t) * size_t(H) + size_t(h)) * size_t(D);

        threadgroup float act_buf[8][128];

        if (stream < 2u) {
            const device T* raw = (stream == 0u) ? q_raw : k_raw;
            const device T* cstate = (stream == 0u) ? conv_q : conv_k;
            const device T* cw = (stream == 0u) ? w_q : w_k;
            device T* nstate = (stream == 0u) ? next_cq : next_ck;
            device float* dst = (stream == 0u) ? q_out : k_out;

            const vec<T, 4> w0 = vec<T, 4>(*(const device packed_vec<T, 4>*)(cw + (ch0 + 0u) * size_t(4)));
            const vec<T, 4> w1 = vec<T, 4>(*(const device packed_vec<T, 4>*)(cw + (ch0 + 1u) * size_t(4)));
            const vec<T, 4> w2 = vec<T, 4>(*(const device packed_vec<T, 4>*)(cw + (ch0 + 2u) * size_t(4)));
            const vec<T, 4> w3 = vec<T, 4>(*(const device packed_vec<T, 4>*)(cw + (ch0 + 3u) * size_t(4)));

            float acc0 = 0.0f;
            float acc1 = 0.0f;
            float acc2 = 0.0f;
            float acc3 = 0.0f;
            const bool emit_tail = (write_conv != 0u) && (t + 1u == T_len);
            #pragma clang loop unroll(full)
            for (uint tap = 0u; tap < 4u; ++tap) {
                const int64_t idx = int64_t(t) + int64_t(tap) - 3;
                const vec<T, 4> xv = (idx < 0)
                    ? vec<T, 4>(*(const device packed_vec<T, 4>*)(cstate + size_t(idx + 3) * P + ch0))
                    : vec<T, 4>(*(const device packed_vec<T, 4>*)(raw + size_t(idx) * P + ch0));
                if (emit_tail && tap > 0u) {
                    *(device packed_vec<T, 4>*)(nstate + size_t(tap - 1u) * P + ch0) = packed_vec<T, 4>(xv);
                }
                acc0 = metal::fma(float(xv[0]), float(w0[tap]), acc0);
                acc1 = metal::fma(float(xv[1]), float(w1[tap]), acc1);
                acc2 = metal::fma(float(xv[2]), float(w2[tap]), acc2);
                acc3 = metal::fma(float(xv[3]), float(w3[tap]), acc3);
            }

            const float s0 = acc0 * vf_bailing_sigmoid_f32(acc0);
            const float s1 = acc1 * vf_bailing_sigmoid_f32(acc1);
            const float s2 = acc2 * vf_bailing_sigmoid_f32(acc2);
            const float s3 = acc3 * vf_bailing_sigmoid_f32(acc3);

            act_buf[sg][col0 + 0u] = s0;
            act_buf[sg][col0 + 1u] = s1;
            act_buf[sg][col0 + 2u] = s2;
            act_buf[sg][col0 + 3u] = s3;
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float sumsq = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
                const float a = act_buf[sg][lane + i * 32u];
                sumsq = metal::fma(a, a, sumsq);
            }
            const float inv = metal::precise::rsqrt(simd_sum(sumsq) + params[1]);
            const float sc = (stream == 0u) ? params[0] : 1.0f;
            const float4 out4 = float4(
                (s0 * inv) * sc,
                (s1 * inv) * sc,
                (s2 * inv) * sc,
                (s3 * inv) * sc);
            *(device packed_float4*)(dst + th_base + size_t(col0)) = packed_float4(out4);
        } else {
            const float slope = metal::precise::exp(a_log[h]);
            const float lb = params[2];
            const vec<T, 4> fv = vec<T, 4>(*(const device packed_vec<T, 4>*)(f_raw + size_t(t) * P + ch0));
            const float4 db = float4(*(const device packed_float4*)(dt_bias + ch0));
            const float4 out4 = float4(
                metal::precise::exp(lb * vf_bailing_sigmoid_f32(slope * (float(fv[0]) + db[0]))),
                metal::precise::exp(lb * vf_bailing_sigmoid_f32(slope * (float(fv[1]) + db[1]))),
                metal::precise::exp(lb * vf_bailing_sigmoid_f32(slope * (float(fv[2]) + db[2]))),
                metal::precise::exp(lb * vf_bailing_sigmoid_f32(slope * (float(fv[3]) + db[3]))));
            *(device packed_float4*)(decay_out + th_base + size_t(col0)) = packed_float4(out4);
            if (lane == 0u) {
                beta[size_t(t) * size_t(H) + size_t(h)] =
                    vf_bailing_sigmoid_f32(float(b_raw[size_t(t) * size_t(H) + size_t(h)]));
            }
        }
        )metal",
        bailing_sigmoid_source, false);

    const int seq_len = q_raw.shape(0);
    const int proj_dim = num_heads * head_dim;

    auto ensure_bf16_contig = [](const Array& a) {
        Array b = (a.dtype() == mx::bfloat16) ? a : mx::astype(a, mx::bfloat16);
        return vf::is_known_row_contiguous(b) ? b : mx::contiguous(b);
    };
    auto ensure_f32_contig = [](const Array& a) {
        Array b = (a.dtype() == mx::float32) ? a : mx::astype(a, mx::float32);
        return vf::is_known_row_contiguous(b) ? b : mx::contiguous(b);
    };

    Array dims = bailing_kda_prework_qkd_dims(seq_len, num_heads, head_dim, write_conv_state);
    Array params = bailing_kda_prework_qkd_params(q_scale, eps, lower_bound);

    const mx::Shape qkd_shape{seq_len, num_heads, head_dim};
    const mx::Shape beta_shape{seq_len, num_heads};
    const mx::Shape conv_shape = write_conv_state ? mx::Shape{3, proj_dim} : mx::Shape{1};
    const int gy = (3 * num_heads + 7) / 8;

    auto outs = kernel(
        {ensure_bf16_contig(q_raw), ensure_bf16_contig(k_raw),
         ensure_bf16_contig(f_raw), ensure_bf16_contig(b_raw),
         ensure_bf16_contig(conv_q), ensure_bf16_contig(conv_k),
         ensure_bf16_contig(w_q), ensure_bf16_contig(w_k),
         ensure_f32_contig(a_log), ensure_f32_contig(dt_bias), dims, params},
        {qkd_shape, qkd_shape, qkd_shape, beta_shape, conv_shape, conv_shape},
        {mx::float32, mx::float32, mx::float32, mx::float32, mx::bfloat16, mx::bfloat16},
        {256, seq_len, gy}, {256, 1, 1},
        {{"T", mx::bfloat16}}, std::nullopt, false, {});
    return {outs[0], outs[1], outs[2], outs[3], outs[4], outs[5]};
}

// Percore exact serial KDA recurrence for D_k == D_v == 128 prefill (T >= 64):
// Reads precomputed decay directly and fuses V causal conv1d + SiLU per tile with zero redundancy.
inline KdaPercoreVResult vf_bailing_kda_recurrence_percore_v_metal(
    const Array& q, const Array& k, const Array& decay, const Array& beta,
    const Array& v_raw, const Array& conv_v, const Array& w_v,
    const Array& state_in,
    bool write_conv_state = true, bool write_state = true, bool write_y = true,
    int cb_rows = 32) {
    static const auto kernel = vf::metal_kernel(
        "vf_bailing_kda_recurrence_percore_v_metal",
        {"q", "k", "decay", "beta", "v_raw", "conv_v", "w_v", "state_in", "dims"},
        {"y", "state_out", "next_cv"},
        R"metal(
        #pragma clang fp contract(off)
        constexpr uint DK = 128;
        constexpr uint TB = 12;
        constexpr uint NT = CB * 8;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = tid & 7u;
        const uint c = tid >> 3;
        const uint T_len = uint(dims[0]);
        const uint H = uint(dims[1]);
        const uint write_conv = uint(dims[3]);
        const uint write_s = uint(dims[4]);
        const uint emit_y = uint(dims[5]);
        const uint tg_x = threadgroup_position_in_grid.x;
        const uint h = tg_x % H;
        const uint tile = tg_x / H;
        const uint row = tile * CB + c;
        if (h >= H || row >= DK) return;

        const size_t P = size_t(H) * size_t(DK);
        const size_t s_base = (size_t(h) * size_t(DK) + size_t(row)) * size_t(DK);
        const uint chunk = lane * 4u;

        threadgroup float4 q_s[TB][DK / 4];
        threadgroup float4 k_s[TB][DK / 4];
        threadgroup float4 decay_s[TB][DK / 4];
        threadgroup float v_s[TB][CB];
        threadgroup float beta_s[TB];

        float state[4][4];
        for (uint j = 0; j < 4u; ++j) {
            const float4 sv = *(const device float4*)(state_in + s_base + size_t(chunk + j) * size_t(4));
            state[j][0] = sv.x; state[j][1] = sv.y; state[j][2] = sv.z; state[j][3] = sv.w;
        }

        for (uint start = 0; start < T_len; start += TB) {
            const uint count = min(T_len - start, TB);
            for (uint j = tid; j < count * (DK / 4); j += NT) {
                const uint t = j / (DK / 4);
                const uint d = j % (DK / 4);
                const size_t token_head = size_t(start + t) * size_t(H) + size_t(h);
                const size_t off = token_head * size_t(DK) + size_t(d) * size_t(4);
                if (emit_y != 0u) {
                    q_s[t][d] = *(const device float4*)(q + off);
                }
                k_s[t][d] = *(const device float4*)(k + off);
                decay_s[t][d] = *(const device float4*)(decay + off);
                if (d == 0u) {
                    beta_s[t] = beta[token_head];
                }
            }
            for (uint j = tid; j < count * CB; j += NT) {
                const uint t = j / CB;
                const uint r = j % CB;
                const uint t_abs = start + t;
                const size_t ch = size_t(h) * size_t(DK) + size_t(tile * CB + r);
                const bool emit_tail = (write_conv != 0u) && (t_abs + 1u == T_len);
                float acc = 0.0f;
                for (uint tap = 0; tap < 4u; ++tap) {
                    const int64_t idx = int64_t(t_abs) + int64_t(tap) - 3;
                    const T xv = (idx < 0)
                        ? conv_v[size_t(idx + 3) * P + ch]
                        : v_raw[size_t(idx) * P + ch];
                    if (emit_tail && tap > 0u) {
                        next_cv[size_t(tap - 1u) * P + ch] = xv;
                    }
                    acc = metal::fma(float(xv), float(w_v[ch * size_t(4) + size_t(tap)]), acc);
                }
                v_s[t][r] = acc * vf_bailing_sigmoid_f32(acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint t = 0; t < count; ++t) {
                const size_t off = (size_t(start + t) * size_t(H) + size_t(h)) * size_t(DK);
                float prediction[4];
                float4 k4[4];
                for (uint j = 0; j < 4u; ++j) {
                    const uint pos = chunk + j;
                    const float4 gate = decay_s[t][pos];
                    k4[j] = k_s[t][pos];
                    float acc = 0.0f;
                    state[j][0] = state[j][0] * gate.x; acc = metal::fma(state[j][0], k4[j].x, acc);
                    state[j][1] = state[j][1] * gate.y; acc = metal::fma(state[j][1], k4[j].y, acc);
                    state[j][2] = state[j][2] * gate.z; acc = metal::fma(state[j][2], k4[j].z, acc);
                    state[j][3] = state[j][3] * gate.w; acc = metal::fma(state[j][3], k4[j].w, acc);
                    prediction[j] = acc;
                }
                const float v_err = beta_s[t] * (v_s[t][c] - vf_bailing_percore_sum(prediction));
                if (emit_y != 0u) {
                    float result[4];
                    for (uint j = 0; j < 4u; ++j) {
                        const float4 q4 = q_s[t][chunk + j];
                        float acc = 0.0f;
                        state[j][0] = metal::fma(v_err, k4[j].x, state[j][0]); acc = metal::fma(state[j][0], q4.x, acc);
                        state[j][1] = metal::fma(v_err, k4[j].y, state[j][1]); acc = metal::fma(state[j][1], q4.y, acc);
                        state[j][2] = metal::fma(v_err, k4[j].z, state[j][2]); acc = metal::fma(state[j][2], q4.z, acc);
                        state[j][3] = metal::fma(v_err, k4[j].w, state[j][3]); acc = metal::fma(state[j][3], q4.w, acc);
                        result[j] = acc;
                    }
                    const float out = vf_bailing_percore_sum(result);
                    if (lane == 0u) {
                        y[off + size_t(row)] = out;
                    }
                } else {
                    for (uint j = 0; j < 4u; ++j) {
                        state[j][0] = metal::fma(v_err, k4[j].x, state[j][0]);
                        state[j][1] = metal::fma(v_err, k4[j].y, state[j][1]);
                        state[j][2] = metal::fma(v_err, k4[j].z, state[j][2]);
                        state[j][3] = metal::fma(v_err, k4[j].w, state[j][3]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (write_s != 0u) {
            for (uint j = 0; j < 4u; ++j) {
                *(device float4*)(state_out + s_base + size_t(chunk + j) * size_t(4)) =
                    float4(state[j][0], state[j][1], state[j][2], state[j][3]);
            }
        }
        )metal",
        std::string(bailing_sigmoid_source) + R"metal(
        inline float vf_bailing_percore_sum(const thread float* partial) {
            #pragma clang fp contract(off)
            float out = (partial[0] + partial[1]) + (partial[2] + partial[3]);
            out += simd_shuffle_xor(out, ushort(1));
            out += simd_shuffle_xor(out, ushort(2));
            out += simd_shuffle_xor(out, ushort(4));
            return out;
        }
        )metal",
        true);

    const int seq_len = q.shape(0);
    const int num_heads = q.shape(1);
    const int head_dim = q.shape(2);
    if (head_dim != 128 || cb_rows <= 0 || (head_dim % cb_rows) != 0) {
        throw std::invalid_argument("bailing KDA percore_v requires head_dim == 128 and head_dim % cb_rows == 0");
    }
    const int proj_dim = num_heads * head_dim;

    auto to_bf16 = [](const Array& a) {
        return a.dtype() == mx::bfloat16 ? a : mx::astype(a, mx::bfloat16);
    };
    auto to_f32 = [](const Array& a) {
        return a.dtype() == mx::float32 ? a : mx::astype(a, mx::float32);
    };

    const std::array<int32_t, 6> dims_arr = {
        seq_len, num_heads, head_dim,
        write_conv_state ? 1 : 0, write_state ? 1 : 0, write_y ? 1 : 0};
    Array dims(dims_arr.data(), {6}, mx::int32);

    const mx::Shape y_shape = write_y ? mx::Shape{seq_len, num_heads, head_dim} : mx::Shape{1};
    const mx::Shape s_shape = write_state ? mx::Shape{num_heads, head_dim, head_dim} : mx::Shape{1};
    const mx::Shape conv_shape = write_conv_state ? mx::Shape{3, proj_dim} : mx::Shape{1};

    const int tiles_per_head = head_dim / cb_rows;
    const int64_t total_tgs_i64 = static_cast<int64_t>(num_heads) * static_cast<int64_t>(tiles_per_head);
    const int threads = cb_rows * 8;
    if (total_tgs_i64 <= 0 ||
        static_cast<int64_t>(threads) * total_tgs_i64 > static_cast<int64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("bailing KDA percore_v grid size overflows int");
    }
    const int total_tgs = static_cast<int>(total_tgs_i64);

    ++kda_qkd_vfuse_dispatch_counter();
    auto outs = kernel(
        {to_f32(q), to_f32(k), to_f32(decay), to_f32(beta),
         to_bf16(v_raw), to_bf16(conv_v), to_bf16(w_v),
         to_f32(state_in), dims},
        {y_shape, s_shape, conv_shape},
        {mx::float32, mx::float32, mx::bfloat16},
        {threads * total_tgs, 1, 1}, {threads, 1, 1},
        {{"T", mx::bfloat16}, {"CB", cb_rows}}, std::nullopt, false, {});
    return {outs[0], outs[1], outs[2]};
}

// Percore exact serial KDA recurrence for D_k == D_v == 128 prefill (T >= 64, CB == 128)
// with in-kernel fused output gate epilogue: RMSNorm(o_f32, o_norm, eps) * sigmoid(g_raw) -> BF16.
// Eliminates [T, H, 128] FP32 DRAM round-trip and separate output gate dispatch at 0-ULP parity.
inline KdaPercoreVGatedResult vf_bailing_kda_recurrence_percore_v_gated_metal(
    const Array& q, const Array& k, const Array& decay, const Array& beta,
    const Array& v_raw, const Array& conv_v, const Array& w_v,
    const Array& g_raw, const Array& o_norm,
    const Array& state_in, float eps,
    bool write_conv_state = true, bool write_state = true) {
    static const auto kernel = vf::metal_kernel(
        "vf_bailing_kda_recurrence_percore_v_gated_metal",
        {"q", "k", "decay", "beta", "v_raw", "conv_v", "w_v",
         "g_raw", "o_norm", "state_in", "dims", "eps_buf"},
        {"gated", "state_out", "next_cv"},
        R"metal(
        #pragma clang fp contract(off)
        constexpr uint DK = 128;
        constexpr uint TB = 12;
        constexpr uint NT = 1024;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = tid & 7u;
        const uint row = tid >> 3;
        const uint T_len = uint(dims[0]);
        const uint H = uint(dims[1]);
        const uint write_conv = uint(dims[3]);
        const uint write_s = uint(dims[4]);
        const uint h = threadgroup_position_in_grid.y;
        if (T_len == 0u || h >= H || row >= DK) return;

        const size_t P = size_t(H) * size_t(DK);
        const size_t s_base = (size_t(h) * size_t(DK) + size_t(row)) * size_t(DK);
        const uint chunk = lane * 4u;

        threadgroup float4 q_s[TB][DK / 4];
        threadgroup float4 k_s[TB][DK / 4];
        threadgroup float4 decay_s[TB][DK / 4];
        threadgroup float v_s[TB][DK];
        threadgroup float beta_s[TB];

        const uint sg = tid >> 5;
        const uint sg_lane = tid & 31u;
        const float eps_val = eps_buf[0];

        float state[4][4];
        for (uint j = 0u; j < 4u; ++j) {
            const packed_float4 sv = *(const device packed_float4*)(
                state_in + s_base + size_t(chunk + j) * size_t(4));
            state[j][0] = sv.x; state[j][1] = sv.y; state[j][2] = sv.z; state[j][3] = sv.w;
        }

        for (uint start = 0u; start < T_len; start += TB) {
            const uint count = min(T_len - start, TB);
            for (uint j = tid; j < count * (DK / 4); j += NT) {
                const uint t = j / (DK / 4);
                const uint d = j % (DK / 4);
                const size_t token_head = size_t(start + t) * size_t(H) + size_t(h);
                const size_t off = token_head * size_t(DK) + size_t(d) * size_t(4);
                q_s[t][d] = float4(*(const device packed_float4*)(q + off));
                k_s[t][d] = float4(*(const device packed_float4*)(k + off));
                decay_s[t][d] = float4(*(const device packed_float4*)(decay + off));
                if (d == 0u) {
                    beta_s[t] = beta[token_head];
                }
            }
            for (uint j = tid; j < count * DK; j += NT) {
                const uint t = j / DK;
                const uint r = j % DK;
                const uint t_abs = start + t;
                const size_t ch = size_t(h) * size_t(DK) + size_t(r);
                const bool emit_tail = (write_conv != 0u) && (t_abs + 1u == T_len);
                float acc = 0.0f;
                for (uint tap = 0u; tap < 4u; ++tap) {
                    const int64_t idx = int64_t(t_abs) + int64_t(tap) - 3;
                    const T xv = (idx < 0)
                        ? conv_v[size_t(idx + 3) * P + ch]
                        : v_raw[size_t(idx) * P + ch];
                    if (emit_tail && tap > 0u) {
                        next_cv[size_t(tap - 1u) * P + ch] = xv;
                    }
                    acc = metal::fma(float(xv), float(w_v[ch * size_t(4) + size_t(tap)]), acc);
                }
                v_s[t][r] = acc * vf_bailing_sigmoid_f32(acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint t = 0u; t < count; ++t) {
                float prediction[4];
                for (uint j = 0u; j < 4u; ++j) {
                    const uint pos = chunk + j;
                    const float4 gate = decay_s[t][pos];
                    const float4 kv = k_s[t][pos];
                    float acc = 0.0f;
                    state[j][0] = state[j][0] * gate.x; acc = metal::fma(state[j][0], kv.x, acc);
                    state[j][1] = state[j][1] * gate.y; acc = metal::fma(state[j][1], kv.y, acc);
                    state[j][2] = state[j][2] * gate.z; acc = metal::fma(state[j][2], kv.z, acc);
                    state[j][3] = state[j][3] * gate.w; acc = metal::fma(state[j][3], kv.w, acc);
                    prediction[j] = acc;
                }
                const float v_err = beta_s[t] * (v_s[t][row] - vf_bailing_percore_sum(prediction));
                float result[4];
                for (uint j = 0u; j < 4u; ++j) {
                    const uint pos = chunk + j;
                    const float4 kv = k_s[t][pos];
                    const float4 q4 = q_s[t][pos];
                    float acc = 0.0f;
                    state[j][0] = metal::fma(v_err, kv.x, state[j][0]); acc = metal::fma(state[j][0], q4.x, acc);
                    state[j][1] = metal::fma(v_err, kv.y, state[j][1]); acc = metal::fma(state[j][1], q4.y, acc);
                    state[j][2] = metal::fma(v_err, kv.z, state[j][2]); acc = metal::fma(state[j][2], q4.z, acc);
                    state[j][3] = metal::fma(v_err, kv.w, state[j][3]); acc = metal::fma(state[j][3], q4.w, acc);
                    result[j] = acc;
                }
                const float out = vf_bailing_percore_sum(result);
                if (lane == 0u) {
                    v_s[t][row] = out;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < count) {
                const size_t off = (size_t(start + sg) * size_t(H) + size_t(h)) * size_t(DK);
                float vals[4];
                float sumsq = 0.0f;
                for (uint i = 0u; i < 4u; ++i) {
                    const uint col = sg_lane + i * 32u;
                    const float v = v_s[sg][col];
                    vals[i] = v;
                    sumsq = metal::fma(v, v, sumsq);
                }
                const float inv_rms = metal::precise::rsqrt(simd_sum(sumsq) / 128.0f + eps_val);
                for (uint i = 0u; i < 4u; ++i) {
                    const uint col = sg_lane + i * 32u;
                    const float normed = (vals[i] * inv_rms) * float(o_norm[col]);
                    const float g = vf_bailing_sigmoid_f32(float(g_raw[off + size_t(col)]));
                    gated[off + size_t(col)] = T(normed * g);
                }
            }
            if (start + TB < T_len) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (write_s != 0u) {
            for (uint j = 0u; j < 4u; ++j) {
                *(device packed_float4*)(state_out + s_base + size_t(chunk + j) * size_t(4)) =
                    packed_float4(state[j][0], state[j][1], state[j][2], state[j][3]);
            }
        }
        )metal",
        std::string(bailing_sigmoid_source) + R"metal(
        inline float vf_bailing_percore_sum(const thread float* partial) {
            #pragma clang fp contract(off)
            float out = (partial[0] + partial[1]) + (partial[2] + partial[3]);
            out += simd_shuffle_xor(out, ushort(1));
            out += simd_shuffle_xor(out, ushort(2));
            out += simd_shuffle_xor(out, ushort(4));
            return out;
        }
        )metal",
        true);

    if (q.ndim() != 3 || k.ndim() != 3 || decay.ndim() != 3 || beta.ndim() != 2) {
        throw std::invalid_argument("bailing KDA percore_v_gated expects 3D q/k/decay and 2D beta");
    }
    const int seq_len = q.shape(0);
    const int num_heads = q.shape(1);
    const int head_dim = q.shape(2);
    if (seq_len <= 0 || head_dim != 128 || num_heads <= 0) {
        throw std::invalid_argument("bailing KDA percore_v_gated requires seq_len > 0, head_dim == 128, and num_heads > 0");
    }
    if (static_cast<int64_t>(num_heads) * static_cast<int64_t>(head_dim) >
        static_cast<int64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("bailing KDA percore_v_gated num_heads * head_dim overflows int");
    }
    const int proj_dim = num_heads * head_dim;
    validate_kda_float_dtype(q, "q");
    validate_kda_float_dtype(k, "k");
    validate_kda_float_dtype(decay, "decay");
    validate_kda_float_dtype(beta, "beta");
    validate_kda_float_dtype(v_raw, "v_raw");
    validate_kda_float_dtype(conv_v, "conv_v");
    validate_kda_conv_weight(w_v, proj_dim, "w_v");
    validate_kda_float_dtype(g_raw, "g_raw");
    validate_kda_float_dtype(o_norm, "o_norm");
    validate_kda_float_dtype(state_in, "state_in");
    if (k.shape(0) != seq_len || k.shape(1) != num_heads || k.shape(2) != head_dim ||
        decay.shape(0) != seq_len || decay.shape(1) != num_heads || decay.shape(2) != head_dim ||
        beta.shape(0) != seq_len || beta.shape(1) != num_heads) {
        throw std::invalid_argument("bailing KDA percore_v_gated q/k/decay/beta shape mismatch");
    }
    if (v_raw.ndim() != 2 || v_raw.shape(0) != seq_len || v_raw.shape(1) != proj_dim ||
        conv_v.ndim() != 2 || conv_v.shape(0) != 3 || conv_v.shape(1) != proj_dim ||
        g_raw.ndim() != 2 || g_raw.shape(0) != seq_len || g_raw.shape(1) != proj_dim ||
        o_norm.ndim() != 1 || o_norm.shape(0) != head_dim ||
        state_in.ndim() != 3 || state_in.shape(0) != num_heads ||
        state_in.shape(1) != head_dim || state_in.shape(2) != head_dim) {
        throw std::invalid_argument("bailing KDA percore_v_gated tensor shape mismatch");
    }

    auto to_bf16 = [](const Array& a) {
        return a.dtype() == mx::bfloat16 ? a : mx::astype(a, mx::bfloat16);
    };
    auto to_f32 = [](const Array& a) {
        return a.dtype() == mx::float32 ? a : mx::astype(a, mx::float32);
    };

    const std::array<int32_t, 5> dims_arr = {
        seq_len, num_heads, head_dim,
        write_conv_state ? 1 : 0, write_state ? 1 : 0};
    Array dims(dims_arr.data(), {5}, mx::int32);
    Array eps_buf(&eps, {1}, mx::float32);

    const mx::Shape gated_shape{seq_len, proj_dim};
    const mx::Shape s_shape = write_state ? mx::Shape{num_heads, head_dim, head_dim} : mx::Shape{1};
    const mx::Shape conv_shape = write_conv_state ? mx::Shape{3, proj_dim} : mx::Shape{1};

    ++kda_percore_v_epilogue_dispatch_counter();
    auto outs = kernel(
        {to_f32(q), to_f32(k), to_f32(decay), to_f32(beta),
         to_bf16(v_raw), to_bf16(conv_v), to_bf16(w_v),
         to_bf16(g_raw), to_bf16(o_norm), to_f32(state_in), dims, eps_buf},
        {gated_shape, s_shape, conv_shape},
        {mx::bfloat16, mx::float32, mx::bfloat16},
        {1024, num_heads, 1}, {1024, 1, 1},
        {{"T", mx::bfloat16}}, std::nullopt, false, {});
    return {outs[0], outs[1], outs[2]};
}

// Single-pass W=1..4 prefill KDA kernel for D=128:
// Fuses q/k/decay/beta/v_conv1d prework inline per TB=12 tile into threadgroup SRAM (24,624 B),
// runs exact percore recurrence and fused RMSNorm * sigmoid(g) output gate in one launch,
// eliminating 3x[T, H, 128] FP32 intermediate DRAM traffic and cross-lane slice/concatenate.
inline KdaCohortGatedResult vf_bailing_kda_percore_fused_cohort_metal(
    const Array& q_raw, const Array& k_raw, const Array& v_raw,
    const Array& f_raw, const Array& b_raw, const Array& g_raw,
    const Array& conv_all,
    const Array& w_q, const Array& w_k, const Array& w_v,
    const Array& a_log, const Array& dt_bias, const Array& o_norm,
    const std::array<const Array*, 4>& state_ins,
    int width, const std::array<int, 5>& lane_offsets, int num_heads, int head_dim,
    float q_scale, float eps, float lower_bound,
    bool write_conv_state = true, bool write_state = true) {
    static const auto kernel = vf::metal_kernel(
        "vf_bailing_kda_percore_fused_cohort_metal",
        {"q_raw", "k_raw", "v_raw", "f_raw", "b_raw", "g_raw",
         "conv_all", "w_q", "w_k", "w_v", "a_log", "dt_bias", "o_norm",
         "state_in0", "state_in1", "state_in2", "state_in3", "dims", "params"},
        {"gated", "next_conv", "state_out0", "state_out1", "state_out2", "state_out3"},
        R"metal(
        #pragma clang fp contract(off)
        constexpr uint DK = 128u;
        constexpr uint TB = 12u;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = tid & 7u;
        const uint row = tid >> 3;
        const uint W = uint(dims[0]);
        const uint H = uint(dims[1]);
        const uint write_conv = uint(dims[3]);
        const uint write_s = uint(dims[4]);
        const uint hw = threadgroup_position_in_grid.y;
        const uint w = hw / H;
        const uint h = hw % H;
        if (w >= W || h >= H || row >= DK) return;

        const uint t_base = uint(dims[5u + w]);
        const uint t_end = uint(dims[6u + w]);
        if (t_end <= t_base) return;
        const uint T_len = t_end - t_base;

        const device float* st_in =
            (w == 0u) ? state_in0 : ((w == 1u) ? state_in1 : ((w == 2u) ? state_in2 : state_in3));
        device float* st_out =
            (w == 0u) ? state_out0 : ((w == 1u) ? state_out1 : ((w == 2u) ? state_out2 : state_out3));

        const size_t P = size_t(H) * size_t(DK);
        const size_t s_base = (size_t(h) * size_t(DK) + size_t(row)) * size_t(DK);
        const uint chunk = lane * 4u;

        threadgroup float4 q_s[TB][DK / 4];
        threadgroup float4 k_s[TB][DK / 4];
        threadgroup float4 decay_s[TB][DK / 4];
        threadgroup float v_s[TB][DK];
        threadgroup float beta_s[TB];

        const uint sg = tid >> 5;
        const uint sg_lane = tid & 31u;
        const float q_scale = params[0];
        const float eps_val = params[1];
        const float lb = params[2];
        const float slope = metal::precise::exp(a_log[h]);

        float state[4][4];
        for (uint j = 0u; j < 4u; ++j) {
            const packed_float4 sv = *(const device packed_float4*)(
                st_in + s_base + size_t(chunk + j) * size_t(4));
            state[j][0] = sv.x; state[j][1] = sv.y; state[j][2] = sv.z; state[j][3] = sv.w;
        }

        for (uint start = 0u; start < T_len; start += TB) {
            const uint count = min(T_len - start, TB);
            {
                const uint col0 = sg_lane * 4u;
                const size_t ch0 = size_t(h) * size_t(DK) + size_t(col0);
                const size_t conv_lane_base = size_t(w) * size_t(9);

                if (sg < 12u) {
                    const uint t = sg;
                    if (t < count) {
                        const uint t_abs = start + t;
                        const bool emit_tail = (write_conv != 0u) && (t_abs + 1u == T_len);
                        const vec<T, 4> w0 = vec<T, 4>(*(const device packed_vec<T, 4>*)(w_q + (ch0 + 0u) * size_t(4)));
                        const vec<T, 4> w1 = vec<T, 4>(*(const device packed_vec<T, 4>*)(w_q + (ch0 + 1u) * size_t(4)));
                        const vec<T, 4> w2 = vec<T, 4>(*(const device packed_vec<T, 4>*)(w_q + (ch0 + 2u) * size_t(4)));
                        const vec<T, 4> w3 = vec<T, 4>(*(const device packed_vec<T, 4>*)(w_q + (ch0 + 3u) * size_t(4)));
                        float acc0 = 0.0f;
                        float acc1 = 0.0f;
                        float acc2 = 0.0f;
                        float acc3 = 0.0f;
                        #pragma clang loop unroll(full)
                        for (uint tap = 0u; tap < 4u; ++tap) {
                            const int64_t idx = int64_t(t_abs) + int64_t(tap) - 3;
                            const vec<T, 4> xv = (idx < 0)
                                ? vec<T, 4>(*(const device packed_vec<T, 4>*)(conv_all + (conv_lane_base + size_t(idx + 3)) * P + ch0))
                                : vec<T, 4>(*(const device packed_vec<T, 4>*)(q_raw + size_t(t_base + uint(idx)) * P + ch0));
                            if (emit_tail && tap > 0u) {
                                *(device packed_vec<T, 4>*)(next_conv + (conv_lane_base + size_t(tap - 1u)) * P + ch0) = packed_vec<T, 4>(xv);
                            }
                            acc0 = metal::fma(float(xv[0]), float(w0[tap]), acc0);
                            acc1 = metal::fma(float(xv[1]), float(w1[tap]), acc1);
                            acc2 = metal::fma(float(xv[2]), float(w2[tap]), acc2);
                            acc3 = metal::fma(float(xv[3]), float(w3[tap]), acc3);
                        }
                        const float s0 = acc0 * vf_bailing_sigmoid_f32(acc0);
                        const float s1 = acc1 * vf_bailing_sigmoid_f32(acc1);
                        const float s2 = acc2 * vf_bailing_sigmoid_f32(acc2);
                        const float s3 = acc3 * vf_bailing_sigmoid_f32(acc3);
                        q_s[t][sg_lane] = float4(s0, s1, s2, s3);
                        simdgroup_barrier(mem_flags::mem_threadgroup);

                        const threadgroup float* q_sf = (const threadgroup float*)&q_s[t][0];
                        float sumsq = 0.0f;
                        #pragma clang loop unroll(full)
                        for (uint i = 0u; i < 4u; ++i) {
                            const float a = q_sf[sg_lane + i * 32u];
                            sumsq = metal::fma(a, a, sumsq);
                        }
                        const float inv = metal::precise::rsqrt(simd_sum(sumsq) + eps_val);
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        q_s[t][sg_lane] = float4(
                            (s0 * inv) * q_scale,
                            (s1 * inv) * q_scale,
                            (s2 * inv) * q_scale,
                            (s3 * inv) * q_scale);
                    }
                } else if (sg < 24u) {
                    const uint t = sg - 12u;
                    if (t < count) {
                        const uint t_abs = start + t;
                        const bool emit_tail = (write_conv != 0u) && (t_abs + 1u == T_len);
                        const vec<T, 4> w0 = vec<T, 4>(*(const device packed_vec<T, 4>*)(w_k + (ch0 + 0u) * size_t(4)));
                        const vec<T, 4> w1 = vec<T, 4>(*(const device packed_vec<T, 4>*)(w_k + (ch0 + 1u) * size_t(4)));
                        const vec<T, 4> w2 = vec<T, 4>(*(const device packed_vec<T, 4>*)(w_k + (ch0 + 2u) * size_t(4)));
                        const vec<T, 4> w3 = vec<T, 4>(*(const device packed_vec<T, 4>*)(w_k + (ch0 + 3u) * size_t(4)));
                        float acc0 = 0.0f;
                        float acc1 = 0.0f;
                        float acc2 = 0.0f;
                        float acc3 = 0.0f;
                        #pragma clang loop unroll(full)
                        for (uint tap = 0u; tap < 4u; ++tap) {
                            const int64_t idx = int64_t(t_abs) + int64_t(tap) - 3;
                            const vec<T, 4> xv = (idx < 0)
                                ? vec<T, 4>(*(const device packed_vec<T, 4>*)(conv_all + (conv_lane_base + 3u + size_t(idx + 3)) * P + ch0))
                                : vec<T, 4>(*(const device packed_vec<T, 4>*)(k_raw + size_t(t_base + uint(idx)) * P + ch0));
                            if (emit_tail && tap > 0u) {
                                *(device packed_vec<T, 4>*)(next_conv + (conv_lane_base + 3u + size_t(tap - 1u)) * P + ch0) = packed_vec<T, 4>(xv);
                            }
                            acc0 = metal::fma(float(xv[0]), float(w0[tap]), acc0);
                            acc1 = metal::fma(float(xv[1]), float(w1[tap]), acc1);
                            acc2 = metal::fma(float(xv[2]), float(w2[tap]), acc2);
                            acc3 = metal::fma(float(xv[3]), float(w3[tap]), acc3);
                        }
                        const float s0 = acc0 * vf_bailing_sigmoid_f32(acc0);
                        const float s1 = acc1 * vf_bailing_sigmoid_f32(acc1);
                        const float s2 = acc2 * vf_bailing_sigmoid_f32(acc2);
                        const float s3 = acc3 * vf_bailing_sigmoid_f32(acc3);
                        k_s[t][sg_lane] = float4(s0, s1, s2, s3);
                        simdgroup_barrier(mem_flags::mem_threadgroup);

                        const threadgroup float* k_sf = (const threadgroup float*)&k_s[t][0];
                        float sumsq = 0.0f;
                        #pragma clang loop unroll(full)
                        for (uint i = 0u; i < 4u; ++i) {
                            const float a = k_sf[sg_lane + i * 32u];
                            sumsq = metal::fma(a, a, sumsq);
                        }
                        const float inv = metal::precise::rsqrt(simd_sum(sumsq) + eps_val);
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        k_s[t][sg_lane] = float4(
                            s0 * inv,
                            s1 * inv,
                            s2 * inv,
                            s3 * inv);
                    }
                } else {
                    for (uint t = sg - 24u; t < count; t += 8u) {
                        const uint t_abs = start + t;
                        const bool emit_tail = (write_conv != 0u) && (t_abs + 1u == T_len);
                        const vec<T, 4> fv = vec<T, 4>(*(const device packed_vec<T, 4>*)(f_raw + size_t(t_base + t_abs) * P + ch0));
                        const float4 db = float4(*(const device packed_float4*)(dt_bias + ch0));
                        decay_s[t][sg_lane] = float4(
                            metal::precise::exp(lb * vf_bailing_sigmoid_f32(slope * (float(fv[0]) + db[0]))),
                            metal::precise::exp(lb * vf_bailing_sigmoid_f32(slope * (float(fv[1]) + db[1]))),
                            metal::precise::exp(lb * vf_bailing_sigmoid_f32(slope * (float(fv[2]) + db[2]))),
                            metal::precise::exp(lb * vf_bailing_sigmoid_f32(slope * (float(fv[3]) + db[3]))));
                        if (sg_lane == 0u) {
                            beta_s[t] = vf_bailing_sigmoid_f32(
                                float(b_raw[size_t(t_base + t_abs) * size_t(H) + size_t(h)]));
                        }

                        const vec<T, 4> w0 = vec<T, 4>(*(const device packed_vec<T, 4>*)(w_v + (ch0 + 0u) * size_t(4)));
                        const vec<T, 4> w1 = vec<T, 4>(*(const device packed_vec<T, 4>*)(w_v + (ch0 + 1u) * size_t(4)));
                        const vec<T, 4> w2 = vec<T, 4>(*(const device packed_vec<T, 4>*)(w_v + (ch0 + 2u) * size_t(4)));
                        const vec<T, 4> w3 = vec<T, 4>(*(const device packed_vec<T, 4>*)(w_v + (ch0 + 3u) * size_t(4)));
                        float acc0 = 0.0f;
                        float acc1 = 0.0f;
                        float acc2 = 0.0f;
                        float acc3 = 0.0f;
                        #pragma clang loop unroll(full)
                        for (uint tap = 0u; tap < 4u; ++tap) {
                            const int64_t idx = int64_t(t_abs) + int64_t(tap) - 3;
                            const vec<T, 4> xv = (idx < 0)
                                ? vec<T, 4>(*(const device packed_vec<T, 4>*)(conv_all + (conv_lane_base + 6u + size_t(idx + 3)) * P + ch0))
                                : vec<T, 4>(*(const device packed_vec<T, 4>*)(v_raw + size_t(t_base + uint(idx)) * P + ch0));
                            if (emit_tail && tap > 0u) {
                                *(device packed_vec<T, 4>*)(next_conv + (conv_lane_base + 6u + size_t(tap - 1u)) * P + ch0) = packed_vec<T, 4>(xv);
                            }
                            acc0 = metal::fma(float(xv[0]), float(w0[tap]), acc0);
                            acc1 = metal::fma(float(xv[1]), float(w1[tap]), acc1);
                            acc2 = metal::fma(float(xv[2]), float(w2[tap]), acc2);
                            acc3 = metal::fma(float(xv[3]), float(w3[tap]), acc3);
                        }
                        v_s[t][col0 + 0u] = acc0 * vf_bailing_sigmoid_f32(acc0);
                        v_s[t][col0 + 1u] = acc1 * vf_bailing_sigmoid_f32(acc1);
                        v_s[t][col0 + 2u] = acc2 * vf_bailing_sigmoid_f32(acc2);
                        v_s[t][col0 + 3u] = acc3 * vf_bailing_sigmoid_f32(acc3);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint t = 0u; t < count; ++t) {
                float prediction[4];
                for (uint j = 0u; j < 4u; ++j) {
                    const uint pos = chunk + j;
                    const float4 gate = decay_s[t][pos];
                    const float4 kv = k_s[t][pos];
                    float acc = 0.0f;
                    state[j][0] = state[j][0] * gate.x; acc = metal::fma(state[j][0], kv.x, acc);
                    state[j][1] = state[j][1] * gate.y; acc = metal::fma(state[j][1], kv.y, acc);
                    state[j][2] = state[j][2] * gate.z; acc = metal::fma(state[j][2], kv.z, acc);
                    state[j][3] = state[j][3] * gate.w; acc = metal::fma(state[j][3], kv.w, acc);
                    prediction[j] = acc;
                }
                const float v_err = beta_s[t] * (v_s[t][row] - vf_bailing_percore_sum(prediction));
                float result[4];
                for (uint j = 0u; j < 4u; ++j) {
                    const uint pos = chunk + j;
                    const float4 kv = k_s[t][pos];
                    const float4 q4 = q_s[t][pos];
                    float acc = 0.0f;
                    state[j][0] = metal::fma(v_err, kv.x, state[j][0]); acc = metal::fma(state[j][0], q4.x, acc);
                    state[j][1] = metal::fma(v_err, kv.y, state[j][1]); acc = metal::fma(state[j][1], q4.y, acc);
                    state[j][2] = metal::fma(v_err, kv.z, state[j][2]); acc = metal::fma(state[j][2], q4.z, acc);
                    state[j][3] = metal::fma(v_err, kv.w, state[j][3]); acc = metal::fma(state[j][3], q4.w, acc);
                    result[j] = acc;
                }
                const float out = vf_bailing_percore_sum(result);
                if (lane == 0u) {
                    v_s[t][row] = out;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < count) {
                const size_t off = (size_t(t_base + start + sg) * size_t(H) + size_t(h)) * size_t(DK);
                float vals[4];
                float sumsq = 0.0f;
                for (uint i = 0u; i < 4u; ++i) {
                    const uint col = sg_lane + i * 32u;
                    const float v = v_s[sg][col];
                    vals[i] = v;
                    sumsq = metal::fma(v, v, sumsq);
                }
                const float inv_rms = metal::precise::rsqrt(simd_sum(sumsq) / 128.0f + eps_val);
                for (uint i = 0u; i < 4u; ++i) {
                    const uint col = sg_lane + i * 32u;
                    const float normed = (vals[i] * inv_rms) * float(o_norm[col]);
                    const float g = vf_bailing_sigmoid_f32(float(g_raw[off + size_t(col)]));
                    gated[off + size_t(col)] = T(normed * g);
                }
            }
            if (start + TB < T_len) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (write_s != 0u) {
            for (uint j = 0u; j < 4u; ++j) {
                *(device packed_float4*)(st_out + s_base + size_t(chunk + j) * size_t(4)) =
                    packed_float4(state[j][0], state[j][1], state[j][2], state[j][3]);
            }
        }
        )metal",
        std::string(bailing_sigmoid_source) + R"metal(
        inline float vf_bailing_percore_sum(const thread float* partial) {
            #pragma clang fp contract(off)
            float out = (partial[0] + partial[1]) + (partial[2] + partial[3]);
            out += simd_shuffle_xor(out, ushort(1));
            out += simd_shuffle_xor(out, ushort(2));
            out += simd_shuffle_xor(out, ushort(4));
            return out;
        }
        )metal",
        true);

    if (head_dim != 128 || width < 1 || width > 4 || num_heads <= 0) {
        throw std::invalid_argument(
            "bailing KDA prefill fused cohort kernel requires head_dim == 128, width in 1..4, and num_heads > 0");
    }
    if (lane_offsets[0] != 0) {
        throw std::invalid_argument("bailing KDA prefill fused cohort kernel requires lane_offsets[0] == 0");
    }
    for (int w = 0; w < width; ++w) {
        const int t_w = lane_offsets[static_cast<size_t>(w + 1)] - lane_offsets[static_cast<size_t>(w)];
        if (t_w <= 0) {
            throw std::invalid_argument("bailing KDA prefill fused cohort kernel requires positive per-lane lengths");
        }
    }
    const int total_t = lane_offsets[static_cast<size_t>(width)];
    const int64_t int_max = static_cast<int64_t>(std::numeric_limits<int>::max());
    if (static_cast<int64_t>(num_heads) * static_cast<int64_t>(head_dim) > int_max ||
        static_cast<int64_t>(num_heads) * static_cast<int64_t>(width) > int_max ||
        total_t <= 0) {
        throw std::invalid_argument("bailing KDA prefill fused cohort kernel dimensions overflow int");
    }
    const int proj_dim = num_heads * head_dim;

    validate_kda_float_dtype(q_raw, "q_raw");
    validate_kda_float_dtype(k_raw, "k_raw");
    validate_kda_float_dtype(v_raw, "v_raw");
    validate_kda_float_dtype(f_raw, "f_raw");
    validate_kda_float_dtype(b_raw, "b_raw");
    validate_kda_float_dtype(g_raw, "g_raw");
    validate_kda_float_dtype(conv_all, "conv_all");
    validate_kda_conv_weight(w_q, proj_dim, "w_q");
    validate_kda_conv_weight(w_k, proj_dim, "w_k");
    validate_kda_conv_weight(w_v, proj_dim, "w_v");
    validate_kda_float_dtype(a_log, "a_log");
    validate_kda_float_dtype(dt_bias, "dt_bias");
    validate_kda_float_dtype(o_norm, "o_norm");
    if (q_raw.ndim() != 2 || q_raw.shape(0) != total_t || q_raw.shape(1) != proj_dim ||
        k_raw.ndim() != 2 || k_raw.shape(0) != total_t || k_raw.shape(1) != proj_dim ||
        v_raw.ndim() != 2 || v_raw.shape(0) != total_t || v_raw.shape(1) != proj_dim ||
        f_raw.ndim() != 2 || f_raw.shape(0) != total_t || f_raw.shape(1) != proj_dim ||
        g_raw.ndim() != 2 || g_raw.shape(0) != total_t || g_raw.shape(1) != proj_dim ||
        b_raw.ndim() != 2 || b_raw.shape(0) != total_t || b_raw.shape(1) != num_heads ||
        conv_all.ndim() != 2 || conv_all.shape(0) != width * 9 || conv_all.shape(1) != proj_dim ||
        a_log.ndim() != 1 || a_log.shape(0) != num_heads ||
        dt_bias.ndim() != 1 || dt_bias.shape(0) != proj_dim ||
        o_norm.ndim() != 1 || o_norm.shape(0) != head_dim) {
        throw std::invalid_argument("bailing KDA prefill fused cohort kernel input shape mismatch");
    }
    for (int w = 0; w < width; ++w) {
        const Array* sp = state_ins[static_cast<size_t>(w)];
        if (sp == nullptr) {
            throw std::invalid_argument("bailing KDA prefill fused cohort kernel null state_in pointer");
        }
        validate_kda_float_dtype(*sp, "state_in");
        if (sp->ndim() != 3 || sp->shape(0) != num_heads ||
            sp->shape(1) != head_dim || sp->shape(2) != head_dim) {
            throw std::invalid_argument("bailing KDA prefill fused cohort kernel state_in shape mismatch");
        }
    }

    auto ensure_bf16_contig = [](const Array& a) {
        Array b = (a.dtype() == mx::bfloat16) ? a : mx::astype(a, mx::bfloat16);
        return vf::is_known_row_contiguous(b) ? b : mx::contiguous(b);
    };
    auto ensure_f32_contig = [](const Array& a) {
        Array b = (a.dtype() == mx::float32) ? a : mx::astype(a, mx::float32);
        return vf::is_known_row_contiguous(b) ? b : mx::contiguous(b);
    };

    const std::array<int32_t, 11> dims_arr = {
        width, num_heads, head_dim,
        write_conv_state ? 1 : 0, write_state ? 1 : 0,
        lane_offsets[0], lane_offsets[1], lane_offsets[2], lane_offsets[3], lane_offsets[4],
        total_t};
    const std::array<float, 3> params_arr = {q_scale, eps, lower_bound};
    Array dims(dims_arr.data(), {11}, mx::int32);
    Array params(params_arr.data(), {3}, mx::float32);

    const Array s0 = ensure_f32_contig(*state_ins[0]);
    const Array s1 = (width > 1) ? ensure_f32_contig(*state_ins[1]) : s0;
    const Array s2 = (width > 2) ? ensure_f32_contig(*state_ins[2]) : s0;
    const Array s3 = (width > 3) ? ensure_f32_contig(*state_ins[3]) : s0;

    const mx::Shape gated_shape{total_t, proj_dim};
    const mx::Shape conv_shape = write_conv_state ? mx::Shape{width * 9, proj_dim} : mx::Shape{1};
    const mx::Shape s_full{num_heads, head_dim, head_dim};
    const mx::Shape s_dummy{1};

    kda_prefill_fused_cohort_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
    ++kda_percore_v_epilogue_dispatch_counter();
    auto outs = kernel(
        {ensure_bf16_contig(q_raw), ensure_bf16_contig(k_raw), ensure_bf16_contig(v_raw),
         ensure_bf16_contig(f_raw), ensure_bf16_contig(b_raw), ensure_bf16_contig(g_raw),
         ensure_bf16_contig(conv_all),
         ensure_bf16_contig(w_q), ensure_bf16_contig(w_k), ensure_bf16_contig(w_v),
         ensure_f32_contig(a_log), ensure_f32_contig(dt_bias), ensure_bf16_contig(o_norm),
         s0, s1, s2, s3, dims, params},
        {gated_shape, conv_shape,
         write_state ? s_full : s_dummy,
         (write_state && width > 1) ? s_full : s_dummy,
         (write_state && width > 2) ? s_full : s_dummy,
         (write_state && width > 3) ? s_full : s_dummy},
        {mx::bfloat16, mx::bfloat16, mx::float32, mx::float32, mx::float32, mx::float32},
        {1024, num_heads * width, 1}, {1024, 1, 1},
        {{"T", mx::bfloat16}}, std::nullopt, false, {});

    KdaCohortGatedResult res;
    res.gated = outs[0];
    res.next_conv = outs[1];
    res.state_out = {outs[2], outs[3], outs[4], outs[5]};
    res.width = width;
    return res;
}

// Single-launch W=2..4 cross-lane KDA prework + recurrence + output gate for D=128 (T_lane < 64).
// Supports equal or ragged per-lane lengths via lane_offsets[0..width].
// Binds up to 4 per-lane recurrent states directly with zero state copy and assigns one 1024-thread
// threadgroup per (lane, head) so each head computes prework once and fuses RMSNorm * sigmoid(g).
inline KdaCohortGatedResult vf_bailing_kda_cohort_gated_metal(
    const Array& q_raw, const Array& k_raw, const Array& v_raw,
    const Array& f_raw, const Array& b_raw, const Array& g_raw,
    const Array& conv_all,
    const Array& w_q, const Array& w_k, const Array& w_v,
    const Array& a_log, const Array& dt_bias, const Array& o_norm,
    const std::array<const Array*, 4>& state_ins,
    int width, const std::array<int, 5>& lane_offsets, int num_heads, int head_dim,
    float q_scale, float eps, float lower_bound,
    bool write_conv_state = true, bool write_state = true) {
    static const auto kernel = vf::metal_kernel(
        "vf_bailing_kda_cohort_gated_metal",
        {"q_raw", "k_raw", "v_raw", "f_raw", "b_raw", "g_raw",
         "conv_all", "w_q", "w_k", "w_v", "a_log", "dt_bias", "o_norm",
         "state_in0", "state_in1", "state_in2", "state_in3", "dims", "params"},
        {"gated", "next_conv", "state_out0", "state_out1", "state_out2", "state_out3"},
        R"metal(
        #pragma clang fp contract(off)
        constexpr uint D = 128;
        constexpr uint E = 4;
        constexpr uint R = 4;

        const uint lane = thread_index_in_simdgroup;
        const uint sg = thread_position_in_threadgroup.y;
        const uint hw = threadgroup_position_in_grid.z;

        const uint H = uint(dims[1]);
        const uint W = uint(dims[2]);
        const uint write_conv = uint(dims[3]);
        const uint write_s = uint(dims[4]);
        if (H == 0u || W == 0u || hw >= H * W) return;

        const uint w = hw / H;
        const uint h = hw - w * H;
        const uint lane_s0 = uint(dims[5u + w]);
        const uint lane_s1 = uint(dims[6u + w]);
        const uint T_len = lane_s1 - lane_s0;
        const uint r0 = sg * R;
        if (T_len == 0u || r0 >= D) return;

        const size_t P = size_t(H) * size_t(D);
        const size_t lane_t_off = size_t(lane_s0);
        const device T* q_lane = q_raw + lane_t_off * P;
        const device T* k_lane = k_raw + lane_t_off * P;
        const device T* v_lane = v_raw + lane_t_off * P;
        const device T* f_lane = f_raw + lane_t_off * P;
        const device T* g_lane = g_raw + lane_t_off * P;
        const device T* b_lane = b_raw + lane_t_off * size_t(H);
        device T* gated_lane = gated + lane_t_off * P;

        const device float* s_in = (w == 0u) ? state_in0
            : ((w == 1u) ? state_in1 : ((w == 2u) ? state_in2 : state_in3));
        device float* s_out = (w == 0u) ? state_out0
            : ((w == 1u) ? state_out1 : ((w == 2u) ? state_out2 : state_out3));

        const uint col0 = lane * E;
        const size_t s_base = (size_t(h) * size_t(D) + size_t(r0)) * size_t(D);
        const float q_scale_val = params[0];
        const float eps_val = params[1];
        const float lb = params[2];
        const float slope = metal::precise::exp(a_log[h]);

        threadgroup float4 q_s[D / 4];
        threadgroup float4 k_s[D / 4];
        threadgroup float4 decay_s[D / 4];
        threadgroup float4 v_s[D / 4];
        threadgroup float y_row[D];
        threadgroup float* q_sf = (threadgroup float*)q_s;
        threadgroup float* k_sf = (threadgroup float*)k_s;
        threadgroup float* decay_sf = (threadgroup float*)decay_s;
        threadgroup float* v_sf = (threadgroup float*)v_s;
        threadgroup float beta_s;

        float w_norm[E];
        if (sg == 0u) {
            for (uint i = 0u; i < E; ++i) {
                w_norm[i] = float(o_norm[lane + i * 32u]);
            }
        }

        float s[R][E];
        for (uint r = 0u; r < R; ++r) {
            const size_t row_off = s_base + size_t(r) * size_t(D) + size_t(col0);
            const packed_float4 sv = *(const device packed_float4*)(s_in + row_off);
            s[r][0] = sv.x; s[r][1] = sv.y; s[r][2] = sv.z; s[r][3] = sv.w;
        }

        for (uint t = 0u; t < T_len; ++t) {
            const bool emit_tail = (write_conv != 0u) && (t + 1u == T_len);
            if (sg < 3u) {
                const device T* raw = (sg == 0u) ? q_lane : ((sg == 1u) ? k_lane : v_lane);
                const device T* cstate = conv_all + (size_t(w) * 9u + size_t(sg) * 3u) * P;
                const device T* cw = (sg == 0u) ? w_q : ((sg == 1u) ? w_k : w_v);
                device T* nstate = next_conv + (size_t(w) * 9u + size_t(sg) * 3u) * P;

                float act[E];
                float sumsq = 0.0f;
                for (uint i = 0u; i < E; ++i) {
                    const uint col = lane + i * 32u;
                    const size_t ch = size_t(h) * size_t(D) + size_t(col);
                    float acc = 0.0f;
                    for (uint tap = 0u; tap < 4u; ++tap) {
                        const int64_t idx = int64_t(t) + int64_t(tap) - 3;
                        const T xv = (idx < 0)
                            ? cstate[size_t(idx + 3) * P + ch]
                            : raw[size_t(idx) * P + ch];
                        if (emit_tail && tap > 0u) {
                            nstate[size_t(tap - 1u) * P + ch] = xv;
                        }
                        acc = metal::fma(float(xv), float(cw[ch * size_t(4) + size_t(tap)]), acc);
                    }
                    const float silu = acc * vf_bailing_sigmoid_f32(acc);
                    act[i] = silu;
                    if (sg < 2u) {
                        sumsq = metal::fma(silu, silu, sumsq);
                    }
                }
                if (sg == 0u) {
                    const float inv = metal::precise::rsqrt(simd_sum(sumsq) + eps_val);
                    for (uint i = 0u; i < E; ++i) {
                        q_sf[lane + i * 32u] = (act[i] * inv) * q_scale_val;
                    }
                } else if (sg == 1u) {
                    const float inv = metal::precise::rsqrt(simd_sum(sumsq) + eps_val);
                    for (uint i = 0u; i < E; ++i) {
                        k_sf[lane + i * 32u] = (act[i] * inv) * 1.0f;
                    }
                } else {
                    for (uint i = 0u; i < E; ++i) {
                        v_sf[lane + i * 32u] = act[i];
                    }
                }
            } else if (sg == 3u) {
                for (uint i = 0u; i < E; ++i) {
                    const uint col = lane + i * 32u;
                    const size_t ch = size_t(h) * size_t(D) + size_t(col);
                    const float shifted = float(f_lane[size_t(t) * P + ch]) + dt_bias[ch];
                    const float g_val = lb * vf_bailing_sigmoid_f32(slope * shifted);
                    decay_sf[col] = metal::precise::exp(g_val);
                }
                if (lane == 0u) {
                    beta_s = vf_bailing_sigmoid_f32(float(b_lane[size_t(t) * size_t(H) + size_t(h)]));
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            const size_t th_off = (size_t(t) * size_t(H) + size_t(h)) * size_t(D);
            const float b = beta_s;
            const float4 k4 = k_s[lane];
            const float4 a4 = decay_s[lane];
            float kv[E] = {k4.x, k4.y, k4.z, k4.w};
            float av[E] = {a4.x, a4.y, a4.z, a4.w};

            float pred[R];
            for (uint r = 0u; r < R; ++r) {
                float acc = 0.0f;
                for (uint i = 0u; i < E; ++i) {
                    s[r][i] = s[r][i] * av[i];
                    acc = metal::fma(s[r][i], kv[i], acc);
                }
                pred[r] = acc;
            }
            const float4 q4 = q_s[lane];
            float qv[E] = {q4.x, q4.y, q4.z, q4.w};
            float out_acc[R];
            for (uint r = 0u; r < R; ++r) {
                const float sk = simd_sum(pred[r]);
                const float v_err = b * (v_sf[r0 + r] - sk);
                float acc = 0.0f;
                for (uint i = 0u; i < E; ++i) {
                    s[r][i] = metal::fma(v_err, kv[i], s[r][i]);
                    acc = metal::fma(s[r][i], qv[i], acc);
                }
                out_acc[r] = acc;
            }
            for (uint r = 0u; r < R; ++r) {
                const float o = simd_sum(out_acc[r]);
                if (lane == 0u) {
                    y_row[r0 + r] = o;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float vals[E];
                float sumsq = 0.0f;
                for (uint i = 0u; i < E; ++i) {
                    const uint col = lane + i * 32u;
                    const float v = y_row[col];
                    vals[i] = v;
                    sumsq = metal::fma(v, v, sumsq);
                }
                const float inv_rms = metal::precise::rsqrt(simd_sum(sumsq) / 128.0f + eps_val);
                for (uint i = 0u; i < E; ++i) {
                    const uint col = lane + i * 32u;
                    const float normed = (vals[i] * inv_rms) * w_norm[i];
                    const float g = vf_bailing_sigmoid_f32(float(g_lane[th_off + size_t(col)]));
                    gated_lane[th_off + size_t(col)] = T(normed * g);
                }
            }

            if (t + 1u < T_len) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (write_s != 0u) {
            for (uint r = 0u; r < R; ++r) {
                const size_t row_off = s_base + size_t(r) * size_t(D) + size_t(col0);
                *(device packed_float4*)(s_out + row_off) = packed_float4(s[r][0], s[r][1], s[r][2], s[r][3]);
            }
        }
        )metal",
        bailing_sigmoid_source, true);

    if (head_dim != 128 || width < 2 || width > 4 || num_heads <= 0) {
        throw std::invalid_argument(
            "bailing KDA cohort kernel requires head_dim == 128, width in 2..4, and num_heads > 0");
    }
    if (lane_offsets[0] != 0) {
        throw std::invalid_argument("bailing KDA cohort kernel requires lane_offsets[0] == 0");
    }
    int max_t = 0;
    for (int w = 0; w < width; ++w) {
        const int t_w = lane_offsets[static_cast<size_t>(w + 1)] - lane_offsets[static_cast<size_t>(w)];
        if (t_w <= 0) {
            throw std::invalid_argument("bailing KDA cohort kernel requires positive per-lane lengths");
        }
        max_t = std::max(max_t, t_w);
    }
    const int total_t = lane_offsets[static_cast<size_t>(width)];
    const int64_t int_max = static_cast<int64_t>(std::numeric_limits<int>::max());
    if (static_cast<int64_t>(num_heads) * static_cast<int64_t>(head_dim) > int_max ||
        static_cast<int64_t>(num_heads) * static_cast<int64_t>(width) > int_max ||
        total_t <= 0) {
        throw std::invalid_argument("bailing KDA cohort kernel dimensions overflow int");
    }
    const int proj_dim = num_heads * head_dim;

    validate_kda_float_dtype(q_raw, "q_raw");
    validate_kda_float_dtype(k_raw, "k_raw");
    validate_kda_float_dtype(v_raw, "v_raw");
    validate_kda_float_dtype(f_raw, "f_raw");
    validate_kda_float_dtype(b_raw, "b_raw");
    validate_kda_float_dtype(g_raw, "g_raw");
    validate_kda_float_dtype(conv_all, "conv_all");
    validate_kda_conv_weight(w_q, proj_dim, "w_q");
    validate_kda_conv_weight(w_k, proj_dim, "w_k");
    validate_kda_conv_weight(w_v, proj_dim, "w_v");
    validate_kda_float_dtype(a_log, "a_log");
    validate_kda_float_dtype(dt_bias, "dt_bias");
    validate_kda_float_dtype(o_norm, "o_norm");
    if (q_raw.ndim() != 2 || q_raw.shape(0) != total_t || q_raw.shape(1) != proj_dim ||
        k_raw.ndim() != 2 || k_raw.shape(0) != total_t || k_raw.shape(1) != proj_dim ||
        v_raw.ndim() != 2 || v_raw.shape(0) != total_t || v_raw.shape(1) != proj_dim ||
        f_raw.ndim() != 2 || f_raw.shape(0) != total_t || f_raw.shape(1) != proj_dim ||
        g_raw.ndim() != 2 || g_raw.shape(0) != total_t || g_raw.shape(1) != proj_dim ||
        b_raw.ndim() != 2 || b_raw.shape(0) != total_t || b_raw.shape(1) != num_heads ||
        conv_all.ndim() != 2 || conv_all.shape(0) != width * 9 || conv_all.shape(1) != proj_dim ||
        a_log.ndim() != 1 || a_log.shape(0) != num_heads ||
        dt_bias.ndim() != 1 || dt_bias.shape(0) != proj_dim ||
        o_norm.ndim() != 1 || o_norm.shape(0) != head_dim) {
        throw std::invalid_argument("bailing KDA cohort kernel input shape mismatch");
    }
    for (int w = 0; w < width; ++w) {
        const Array* sp = state_ins[static_cast<size_t>(w)];
        if (sp == nullptr) {
            throw std::invalid_argument("bailing KDA cohort kernel null state_in pointer");
        }
        validate_kda_float_dtype(*sp, "state_in");
        if (sp->ndim() != 3 || sp->shape(0) != num_heads ||
            sp->shape(1) != head_dim || sp->shape(2) != head_dim) {
            throw std::invalid_argument("bailing KDA cohort kernel state_in shape mismatch");
        }
    }

    auto to_bf16 = [](const Array& a) {
        return a.dtype() == mx::bfloat16 ? a : mx::astype(a, mx::bfloat16);
    };
    auto to_f32 = [](const Array& a) {
        return a.dtype() == mx::float32 ? a : mx::astype(a, mx::float32);
    };

    const std::array<int32_t, 10> dims_arr = {
        max_t, num_heads, width,
        write_conv_state ? 1 : 0, write_state ? 1 : 0,
        lane_offsets[0], lane_offsets[1], lane_offsets[2], lane_offsets[3], lane_offsets[4]};
    const std::array<float, 3> params_arr = {q_scale, eps, lower_bound};
    Array dims(dims_arr.data(), {10}, mx::int32);
    Array params(params_arr.data(), {3}, mx::float32);

    const Array s0 = to_f32(*state_ins[0]);
    const Array s1 = to_f32(*state_ins[1]);
    const Array s2 = (width > 2) ? to_f32(*state_ins[2]) : s0;
    const Array s3 = (width > 3) ? to_f32(*state_ins[3]) : s0;

    const mx::Shape gated_shape{total_t, proj_dim};
    const mx::Shape conv_shape = write_conv_state ? mx::Shape{width * 9, proj_dim} : mx::Shape{1};
    const mx::Shape s_full{num_heads, head_dim, head_dim};
    const mx::Shape s_dummy{1};

    ++kda_cohort_dispatch_counter();
    auto outs = kernel(
        {to_bf16(q_raw), to_bf16(k_raw), to_bf16(v_raw), to_bf16(f_raw), to_bf16(b_raw), to_bf16(g_raw),
         to_bf16(conv_all), to_bf16(w_q), to_bf16(w_k), to_bf16(w_v),
         to_f32(a_log), to_f32(dt_bias), to_bf16(o_norm),
         s0, s1, s2, s3, dims, params},
        {gated_shape, conv_shape,
         write_state ? s_full : s_dummy,
         write_state ? s_full : s_dummy,
         (write_state && width > 2) ? s_full : s_dummy,
         (write_state && width > 3) ? s_full : s_dummy},
        {mx::bfloat16, mx::bfloat16, mx::float32, mx::float32, mx::float32, mx::float32},
        {32, 32, num_heads * width}, {32, 32, 1},
        {{"T", mx::bfloat16}}, std::nullopt, false, {});

    KdaCohortGatedResult res;
    res.gated = outs[0];
    res.next_conv = outs[1];
    res.state_out = {outs[2], outs[3], outs[4], outs[5]};
    res.width = width;
    return res;
}

inline KdaCohortGatedResult vf_bailing_kda_cohort_gated_metal(
    const Array& q_raw, const Array& k_raw, const Array& v_raw,
    const Array& f_raw, const Array& b_raw, const Array& g_raw,
    const Array& conv_all,
    const Array& w_q, const Array& w_k, const Array& w_v,
    const Array& a_log, const Array& dt_bias, const Array& o_norm,
    const std::array<const Array*, 4>& state_ins,
    int width, int t_lane, int num_heads, int head_dim,
    float q_scale, float eps, float lower_bound,
    bool write_conv_state = true, bool write_state = true) {
    if (width < 2 || width > 4 || t_lane <= 0) {
        throw std::invalid_argument(
            "bailing KDA cohort kernel requires head_dim == 128, width in 2..4, num_heads > 0, and t_lane > 0");
    }
    if (static_cast<int64_t>(width) * static_cast<int64_t>(t_lane) >
        static_cast<int64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("bailing KDA cohort kernel dimensions overflow int");
    }
    std::array<int, 5> lane_offsets = {0, 0, 0, 0, 0};
    for (int w = 1; w <= width; ++w) {
        lane_offsets[static_cast<size_t>(w)] = w * t_lane;
    }
    return vf_bailing_kda_cohort_gated_metal(
        q_raw, k_raw, v_raw, f_raw, b_raw, g_raw, conv_all,
        w_q, w_k, w_v, a_log, dt_bias, o_norm, state_ins,
        width, lane_offsets, num_heads, head_dim,
        q_scale, eps, lower_bound, write_conv_state, write_state);
}

// Single-launch W=2..4 cross-lane KDA rs_replay state commit kernel for D=128 (T_lane < 64).
// Reads unsplit [total_t, ...] projected inputs with per-lane offsets and kept counts in meta,
// skips Q conv/norm and output gating, and updates conv_all and recurrent states at 0 ULP.
inline KdaCohortCommitResult vf_bailing_kda_cohort_commit_metal(
    const Array& q_raw, const Array& k_raw, const Array& v_raw,
    const Array& f_raw, const Array& b_raw,
    const std::array<const Array*, 4>& conv_qs,
    const std::array<const Array*, 4>& conv_ks,
    const std::array<const Array*, 4>& conv_vs,
    const Array& w_k, const Array& w_v,
    const Array& a_log, const Array& dt_bias,
    const std::array<const Array*, 4>& state_ins,
    const std::array<int, 4>& kept_steps,
    int width, const std::array<int, 5>& lane_offsets, int num_heads, int head_dim,
    float eps, float lower_bound) {
    static const auto kernel = vf::metal_kernel(
        "vf_bailing_kda_cohort_commit_metal",
        {"q_raw", "k_raw", "v_raw", "f_raw", "b_raw",
         "cq0", "cq1", "cq2", "cq3",
         "ck0", "ck1", "ck2", "ck3",
         "cv0", "cv1", "cv2", "cv3",
         "w_k", "w_v", "a_log", "dt_bias",
         "state_in0", "state_in1", "state_in2", "state_in3",
         "meta"},
        {"next_conv", "state_out0", "state_out1", "state_out2", "state_out3"},
        R"metal(
        #pragma clang fp contract(off)
        constexpr uint D = 128;
        constexpr uint E = 4;
        constexpr uint R = 4;

        const uint lane = thread_index_in_simdgroup;
        const uint sg = thread_position_in_threadgroup.y;
        const uint tg_y_idx = threadgroup_position_in_grid.y;
        const uint r0 = thread_position_in_grid.y * R;
        const uint hw = threadgroup_position_in_grid.z;

        const uint H = uint(meta[1]);
        const uint W = uint(meta[2]);
        if (H == 0u || W == 0u || hw >= H * W || r0 >= D) return;

        const uint w = hw / H;
        const uint h = hw - w * H;

        const uint lane_s0 = uint(meta[10u + w]);
        const uint lane_s1 = uint(meta[11u + w]);
        const uint lane_len = lane_s1 - lane_s0;
        if (lane_len == 0u) return;

        const int kept_raw = meta[4u + w];
        const uint kept = (kept_raw <= 0) ? 0u : ((uint(kept_raw) > lane_len) ? lane_len : uint(kept_raw));

        const size_t P = size_t(H) * size_t(D);
        const device float* s_in = (w == 0u) ? state_in0
            : ((w == 1u) ? state_in1 : ((w == 2u) ? state_in2 : state_in3));
        device float* s_out = (w == 0u) ? state_out0
            : ((w == 1u) ? state_out1 : ((w == 2u) ? state_out2 : state_out3));
        const device T* cq_in = (w == 0u) ? cq0 : ((w == 1u) ? cq1 : ((w == 2u) ? cq2 : cq3));
        const device T* ck_in = (w == 0u) ? ck0 : ((w == 1u) ? ck1 : ((w == 2u) ? ck2 : ck3));
        const device T* cv_in = (w == 0u) ? cv0 : ((w == 1u) ? cv1 : ((w == 2u) ? cv2 : cv3));

        const uint col0 = lane * E;
        const size_t s_base = (size_t(h) * size_t(D) + size_t(r0)) * size_t(D);

        float s[R][E];
        for (uint r = 0u; r < R; ++r) {
            const size_t row_off = s_base + size_t(r) * size_t(D) + size_t(col0);
            const packed_float4 sv = *(const device packed_float4*)(s_in + row_off);
            s[r][0] = sv.x; s[r][1] = sv.y; s[r][2] = sv.z; s[r][3] = sv.w;
        }

        if (kept == 0u) {
            if (tg_y_idx == 0u && sg < 3u) {
                const device T* cstate = (sg == 0u) ? cq_in : ((sg == 1u) ? ck_in : cv_in);
                device T* nstate = next_conv + (size_t(w) * 9u + size_t(sg) * 3u) * P;
                for (uint i = 0u; i < E; ++i) {
                    const uint col = lane + i * 32u;
                    const size_t ch = size_t(h) * size_t(D) + size_t(col);
                    for (uint row = 0u; row < 3u; ++row) {
                        nstate[size_t(row) * P + ch] = cstate[size_t(row) * P + ch];
                    }
                }
            }
            for (uint r = 0u; r < R; ++r) {
                const size_t row_off = s_base + size_t(r) * size_t(D) + size_t(col0);
                *(device packed_float4*)(s_out + row_off) = packed_float4(s[r][0], s[r][1], s[r][2], s[r][3]);
            }
            return;
        }

        const size_t lane_t_off = size_t(lane_s0);
        const device T* q_lane = q_raw + lane_t_off * P;
        const device T* k_lane = k_raw + lane_t_off * P;
        const device T* v_lane = v_raw + lane_t_off * P;
        const device T* f_lane = f_raw + lane_t_off * P;
        const device T* b_lane = b_raw + lane_t_off * size_t(H);

        const float eps_val = as_type<float>(meta[8]);
        const float lb = as_type<float>(meta[9]);
        const float slope = metal::precise::exp(a_log[h]);

        threadgroup float4 k_s[D / 4];
        threadgroup float4 decay_s[D / 4];
        threadgroup float4 v_s[D / 4];
        threadgroup float* k_sf = (threadgroup float*)k_s;
        threadgroup float* decay_sf = (threadgroup float*)decay_s;
        threadgroup float* v_sf = (threadgroup float*)v_s;
        threadgroup float beta_s;

        for (uint t = 0u; t < kept; ++t) {
            const bool emit_tail = (tg_y_idx == 0u) && (t + 1u == kept);
            if (sg == 0u) {
                if (emit_tail) {
                    device T* nstate = next_conv + (size_t(w) * 9u) * P;
                    for (uint i = 0u; i < E; ++i) {
                        const uint col = lane + i * 32u;
                        const size_t ch = size_t(h) * size_t(D) + size_t(col);
                        for (uint tap = 1u; tap < 4u; ++tap) {
                            const int64_t idx = int64_t(t) + int64_t(tap) - 3;
                            const T xv = (idx < 0)
                                ? cq_in[size_t(idx + 3) * P + ch]
                                : q_lane[size_t(idx) * P + ch];
                            nstate[size_t(tap - 1u) * P + ch] = xv;
                        }
                    }
                }
            } else if (sg == 1u || sg == 2u) {
                const device T* raw = (sg == 1u) ? k_lane : v_lane;
                const device T* cstate = (sg == 1u) ? ck_in : cv_in;
                const device T* cw = (sg == 1u) ? w_k : w_v;
                device T* nstate = next_conv + (size_t(w) * 9u + size_t(sg) * 3u) * P;

                float act[E];
                float sumsq = 0.0f;
                for (uint i = 0u; i < E; ++i) {
                    const uint col = lane + i * 32u;
                    const size_t ch = size_t(h) * size_t(D) + size_t(col);
                    float acc = 0.0f;
                    for (uint tap = 0u; tap < 4u; ++tap) {
                        const int64_t idx = int64_t(t) + int64_t(tap) - 3;
                        const T xv = (idx < 0)
                            ? cstate[size_t(idx + 3) * P + ch]
                            : raw[size_t(idx) * P + ch];
                        if (emit_tail && tap > 0u) {
                            nstate[size_t(tap - 1u) * P + ch] = xv;
                        }
                        acc = metal::fma(float(xv), float(cw[ch * size_t(4) + size_t(tap)]), acc);
                    }
                    const float silu = acc * vf_bailing_sigmoid_f32(acc);
                    act[i] = silu;
                    if (sg == 1u) {
                        sumsq = metal::fma(silu, silu, sumsq);
                    }
                }
                if (sg == 1u) {
                    const float inv = metal::precise::rsqrt(simd_sum(sumsq) + eps_val);
                    for (uint i = 0u; i < E; ++i) {
                        k_sf[lane + i * 32u] = (act[i] * inv) * 1.0f;
                    }
                } else {
                    for (uint i = 0u; i < E; ++i) {
                        v_sf[lane + i * 32u] = act[i];
                    }
                }
            } else if (sg == 3u) {
                for (uint i = 0u; i < E; ++i) {
                    const uint col = lane + i * 32u;
                    const size_t ch = size_t(h) * size_t(D) + size_t(col);
                    const float shifted = float(f_lane[size_t(t) * P + ch]) + dt_bias[ch];
                    const float g_val = lb * vf_bailing_sigmoid_f32(slope * shifted);
                    decay_sf[col] = metal::precise::exp(g_val);
                }
                if (lane == 0u) {
                    beta_s = vf_bailing_sigmoid_f32(float(b_lane[size_t(t) * size_t(H) + size_t(h)]));
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float b = beta_s;
            const float4 k4 = k_s[lane];
            const float4 a4 = decay_s[lane];
            float kv[E] = {k4.x, k4.y, k4.z, k4.w};
            float av[E] = {a4.x, a4.y, a4.z, a4.w};

            float pred[R];
            for (uint r = 0u; r < R; ++r) {
                float acc = 0.0f;
                for (uint i = 0u; i < E; ++i) {
                    s[r][i] = s[r][i] * av[i];
                    acc = metal::fma(s[r][i], kv[i], acc);
                }
                pred[r] = acc;
            }
            for (uint r = 0u; r < R; ++r) {
                const float sk = simd_sum(pred[r]);
                const float v_err = b * (v_sf[r0 + r] - sk);
                for (uint i = 0u; i < E; ++i) {
                    s[r][i] = metal::fma(v_err, kv[i], s[r][i]);
                }
            }

            if (t + 1u < kept) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        for (uint r = 0u; r < R; ++r) {
            const size_t row_off = s_base + size_t(r) * size_t(D) + size_t(col0);
            *(device packed_float4*)(s_out + row_off) = packed_float4(s[r][0], s[r][1], s[r][2], s[r][3]);
        }
        )metal",
        bailing_sigmoid_source, true);

    if (head_dim != 128 || width < 2 || width > 4 || num_heads <= 0) {
        throw std::invalid_argument(
            "bailing KDA cohort commit kernel requires head_dim == 128, width in 2..4, and num_heads > 0");
    }
    if (lane_offsets[0] != 0) {
        throw std::invalid_argument("bailing KDA cohort commit kernel requires lane_offsets[0] == 0");
    }
    int max_t = 0;
    for (int w = 0; w < width; ++w) {
        const int t_w = lane_offsets[static_cast<size_t>(w + 1)] - lane_offsets[static_cast<size_t>(w)];
        if (t_w <= 0) {
            throw std::invalid_argument("bailing KDA cohort commit kernel requires positive per-lane lengths");
        }
        max_t = std::max(max_t, t_w);
    }
    const int total_t = lane_offsets[static_cast<size_t>(width)];
    const int64_t int_max = static_cast<int64_t>(std::numeric_limits<int>::max());
    if (static_cast<int64_t>(num_heads) * static_cast<int64_t>(head_dim) > int_max ||
        static_cast<int64_t>(num_heads) * static_cast<int64_t>(width) > int_max ||
        total_t <= 0) {
        throw std::invalid_argument("bailing KDA cohort commit kernel dimensions overflow int");
    }
    const int proj_dim = num_heads * head_dim;

    validate_kda_float_dtype(q_raw, "q_raw");
    validate_kda_float_dtype(k_raw, "k_raw");
    validate_kda_float_dtype(v_raw, "v_raw");
    validate_kda_float_dtype(f_raw, "f_raw");
    validate_kda_float_dtype(b_raw, "b_raw");
    validate_kda_conv_weight(w_k, proj_dim, "w_k");
    validate_kda_conv_weight(w_v, proj_dim, "w_v");
    validate_kda_float_dtype(a_log, "a_log");
    validate_kda_float_dtype(dt_bias, "dt_bias");
    if (q_raw.ndim() != 2 || q_raw.shape(0) != total_t || q_raw.shape(1) != proj_dim ||
        k_raw.ndim() != 2 || k_raw.shape(0) != total_t || k_raw.shape(1) != proj_dim ||
        v_raw.ndim() != 2 || v_raw.shape(0) != total_t || v_raw.shape(1) != proj_dim ||
        f_raw.ndim() != 2 || f_raw.shape(0) != total_t || f_raw.shape(1) != proj_dim ||
        b_raw.ndim() != 2 || b_raw.shape(0) != total_t || b_raw.shape(1) != num_heads ||
        a_log.ndim() != 1 || a_log.shape(0) != num_heads ||
        dt_bias.ndim() != 1 || dt_bias.shape(0) != proj_dim) {
        throw std::invalid_argument("bailing KDA cohort commit kernel input shape mismatch");
    }
    for (int w = 0; w < width; ++w) {
        const Array* cqp = conv_qs[static_cast<size_t>(w)];
        const Array* ckp = conv_ks[static_cast<size_t>(w)];
        const Array* cvp = conv_vs[static_cast<size_t>(w)];
        const Array* sp = state_ins[static_cast<size_t>(w)];
        if (cqp == nullptr || ckp == nullptr || cvp == nullptr || sp == nullptr) {
            throw std::invalid_argument("bailing KDA cohort commit kernel null lane pointer");
        }
        validate_kda_float_dtype(*cqp, "conv_q");
        validate_kda_float_dtype(*ckp, "conv_k");
        validate_kda_float_dtype(*cvp, "conv_v");
        validate_kda_float_dtype(*sp, "state_in");
        if (cqp->ndim() != 2 || cqp->shape(0) != 3 || cqp->shape(1) != proj_dim ||
            ckp->ndim() != 2 || ckp->shape(0) != 3 || ckp->shape(1) != proj_dim ||
            cvp->ndim() != 2 || cvp->shape(0) != 3 || cvp->shape(1) != proj_dim ||
            sp->ndim() != 3 || sp->shape(0) != num_heads ||
            sp->shape(1) != head_dim || sp->shape(2) != head_dim) {
            throw std::invalid_argument("bailing KDA cohort commit kernel lane state shape mismatch");
        }
    }

    auto to_bf16 = [](const Array& a) {
        return a.dtype() == mx::bfloat16 ? a : mx::astype(a, mx::bfloat16);
    };
    auto to_f32 = [](const Array& a) {
        return a.dtype() == mx::float32 ? a : mx::astype(a, mx::float32);
    };

    std::array<int32_t, 15> meta_arr = {
        max_t, num_heads, width, 0,
        0, 0, 0, 0,
        0, 0,
        lane_offsets[0], lane_offsets[1], lane_offsets[2], lane_offsets[3], lane_offsets[4]};
    for (int w = 0; w < width; ++w) {
        const int t_w = lane_offsets[static_cast<size_t>(w + 1)] - lane_offsets[static_cast<size_t>(w)];
        meta_arr[static_cast<size_t>(4 + w)] = std::clamp(kept_steps[static_cast<size_t>(w)], 0, t_w);
    }
    std::memcpy(&meta_arr[8], &eps, sizeof(float));
    std::memcpy(&meta_arr[9], &lower_bound, sizeof(float));
    Array meta(meta_arr.data(), {15}, mx::int32);

    const Array cq0 = to_bf16(*conv_qs[0]);
    const Array cq1 = to_bf16(*conv_qs[1]);
    const Array cq2 = (width > 2) ? to_bf16(*conv_qs[2]) : cq0;
    const Array cq3 = (width > 3) ? to_bf16(*conv_qs[3]) : cq0;
    const Array ck0 = to_bf16(*conv_ks[0]);
    const Array ck1 = to_bf16(*conv_ks[1]);
    const Array ck2 = (width > 2) ? to_bf16(*conv_ks[2]) : ck0;
    const Array ck3 = (width > 3) ? to_bf16(*conv_ks[3]) : ck0;
    const Array cv0 = to_bf16(*conv_vs[0]);
    const Array cv1 = to_bf16(*conv_vs[1]);
    const Array cv2 = (width > 2) ? to_bf16(*conv_vs[2]) : cv0;
    const Array cv3 = (width > 3) ? to_bf16(*conv_vs[3]) : cv0;

    const Array s0 = to_f32(*state_ins[0]);
    const Array s1 = to_f32(*state_ins[1]);
    const Array s2 = (width > 2) ? to_f32(*state_ins[2]) : s0;
    const Array s3 = (width > 3) ? to_f32(*state_ins[3]) : s0;

    const mx::Shape conv_shape{width * 9, proj_dim};
    const mx::Shape s_full{num_heads, head_dim, head_dim};
    const mx::Shape s_dummy{1};

    ++kda_cohort_commit_dispatch_counter();
    auto outs = kernel(
        {to_bf16(q_raw), to_bf16(k_raw), to_bf16(v_raw), to_bf16(f_raw), to_bf16(b_raw),
         cq0, cq1, cq2, cq3,
         ck0, ck1, ck2, ck3,
         cv0, cv1, cv2, cv3,
         to_bf16(w_k), to_bf16(w_v),
         to_f32(a_log), to_f32(dt_bias),
         s0, s1, s2, s3, meta},
        {conv_shape,
         s_full,
         s_full,
         (width > 2) ? s_full : s_dummy,
         (width > 3) ? s_full : s_dummy},
        {mx::bfloat16, mx::float32, mx::float32, mx::float32, mx::float32},
        {32, 32, num_heads * width}, {32, 16, 1},
        {{"T", mx::bfloat16}}, std::nullopt, false, {});

    KdaCohortCommitResult res;
    res.next_conv = outs[0];
    res.state_out = {outs[1], outs[2], outs[3], outs[4]};
    res.width = width;
    return res;
}

inline KdaCohortCommitResult vf_bailing_kda_cohort_commit_metal(
    const Array& q_raw, const Array& k_raw, const Array& v_raw,
    const Array& f_raw, const Array& b_raw,
    const std::array<const Array*, 4>& conv_qs,
    const std::array<const Array*, 4>& conv_ks,
    const std::array<const Array*, 4>& conv_vs,
    const Array& w_k, const Array& w_v,
    const Array& a_log, const Array& dt_bias,
    const std::array<const Array*, 4>& state_ins,
    const std::array<int, 4>& kept_steps,
    int width, int t0, int num_heads, int head_dim,
    float eps, float lower_bound) {
    if (width < 2 || width > 4 || t0 <= 0) {
        throw std::invalid_argument(
            "bailing KDA cohort commit kernel requires head_dim == 128, width in 2..4, num_heads > 0, and t0 > 0");
    }
    if (static_cast<int64_t>(width) * static_cast<int64_t>(t0) >
        static_cast<int64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("bailing KDA cohort commit kernel dimensions overflow int");
    }
    std::array<int, 5> lane_offsets = {0, 0, 0, 0, 0};
    for (int w = 1; w <= width; ++w) {
        lane_offsets[static_cast<size_t>(w)] = w * t0;
    }
    return vf_bailing_kda_cohort_commit_metal(
        q_raw, k_raw, v_raw, f_raw, b_raw,
        conv_qs, conv_ks, conv_vs, w_k, w_v, a_log, dt_bias, state_ins, kept_steps,
        width, lane_offsets, num_heads, head_dim, eps, lower_bound);
}

// Single-launch fused prework + stock recurrence for D=128 decode (T=1), verify, replay, and short prefill (T<64).
// Maps the four prework streams onto the four simdgroups per threadgroup and keeps 0-ULP parity with stock.
inline KdaFusedResult vf_bailing_kda_prework_recurrence_stock_metal(
    const Array& q_raw, const Array& k_raw, const Array& v_raw,
    const Array& f_raw, const Array& b_raw,
    const Array& conv_q, const Array& conv_k, const Array& conv_v,
    const Array& w_q, const Array& w_k, const Array& w_v,
    const Array& a_log, const Array& dt_bias,
    const Array& state_in,
    int num_heads, int head_dim, float q_scale, float eps, float lower_bound,
    bool write_conv_state = true, bool write_state = true, bool write_y = true) {
    static const auto kernel = vf::metal_kernel(
        "vf_bailing_kda_prework_recurrence_stock_metal",
        {"q_raw", "k_raw", "v_raw", "f_raw", "b_raw",
         "conv_q", "conv_k", "conv_v", "w_q", "w_k", "w_v",
         "a_log", "dt_bias", "state_in", "dims", "params"},
        {"y", "state_out", "next_cq", "next_ck", "next_cv"},
        R"metal(
        #pragma clang fp contract(off)
        constexpr uint D = 128;
        constexpr uint E = 4;
        constexpr uint R = 4;

        const uint lane = thread_index_in_simdgroup;
        const uint sg = thread_position_in_threadgroup.y;
        const uint tg_y_idx = threadgroup_position_in_grid.y;
        const uint r0 = thread_position_in_grid.y * R;
        const uint h = thread_position_in_grid.z;

        const uint T_len = uint(dims[0]);
        const uint H = uint(dims[1]);
        const uint write_conv = uint(dims[3]);
        const uint write_s = uint(dims[4]);
        const uint emit_y = uint(dims[5]);
        if (h >= H || r0 >= D) return;

        const size_t P = size_t(H) * size_t(D);
        const uint col0 = lane * E;
        const size_t s_base = (size_t(h) * size_t(D) + size_t(r0)) * size_t(D);
        const float q_scale = params[0];
        const float eps = params[1];
        const float lb = params[2];
        const float slope = metal::precise::exp(a_log[h]);

        threadgroup float4 q_s[D / 4];
        threadgroup float4 k_s[D / 4];
        threadgroup float4 decay_s[D / 4];
        threadgroup float4 v_s[D / 4];
        threadgroup float* q_sf = (threadgroup float*)q_s;
        threadgroup float* k_sf = (threadgroup float*)k_s;
        threadgroup float* decay_sf = (threadgroup float*)decay_s;
        threadgroup float* v_sf = (threadgroup float*)v_s;
        threadgroup float beta_s;

        float s[R][E];
        for (uint r = 0; r < R; ++r) {
            const size_t row_off = s_base + size_t(r) * size_t(D) + size_t(col0);
            const float4 sv = *(const device float4*)(state_in + row_off);
            s[r][0] = sv.x; s[r][1] = sv.y; s[r][2] = sv.z; s[r][3] = sv.w;
        }

        for (uint t = 0; t < T_len; ++t) {
            const bool emit_tail = (write_conv != 0u) && (tg_y_idx == 0u) && (t + 1u == T_len);
            if (sg < 3u) {
                const bool need_compute = (sg != 0u) || (emit_y != 0u) || emit_tail;
                if (need_compute) {
                    const device T* raw = (sg == 0u) ? q_raw : ((sg == 1u) ? k_raw : v_raw);
                    const device T* cstate = (sg == 0u) ? conv_q : ((sg == 1u) ? conv_k : conv_v);
                    const device T* cw = (sg == 0u) ? w_q : ((sg == 1u) ? w_k : w_v);
                    device T* nstate = (sg == 0u) ? next_cq : ((sg == 1u) ? next_ck : next_cv);

                    float act[E];
                    float sumsq = 0.0f;
                    for (uint i = 0; i < E; ++i) {
                        const uint col = lane + i * 32u;
                        const size_t ch = size_t(h) * size_t(D) + size_t(col);
                        float acc = 0.0f;
                        for (uint tap = 0; tap < 4u; ++tap) {
                            const int64_t idx = int64_t(t) + int64_t(tap) - 3;
                            const T xv = (idx < 0)
                                ? cstate[size_t(idx + 3) * P + ch]
                                : raw[size_t(idx) * P + ch];
                            if (emit_tail && tap > 0u) {
                                nstate[size_t(tap - 1u) * P + ch] = xv;
                            }
                            acc = metal::fma(float(xv), float(cw[ch * size_t(4) + size_t(tap)]), acc);
                        }
                        const float silu = acc * vf_bailing_sigmoid_f32(acc);
                        act[i] = silu;
                        if (sg < 2u) {
                            sumsq = metal::fma(silu, silu, sumsq);
                        }
                    }
                    if (sg == 0u) {
                        if (emit_y != 0u) {
                            const float inv = metal::precise::rsqrt(simd_sum(sumsq) + eps);
                            for (uint i = 0; i < E; ++i) {
                                q_sf[lane + i * 32u] = (act[i] * inv) * q_scale;
                            }
                        }
                    } else if (sg == 1u) {
                        const float inv = metal::precise::rsqrt(simd_sum(sumsq) + eps);
                        for (uint i = 0; i < E; ++i) {
                            k_sf[lane + i * 32u] = (act[i] * inv) * 1.0f;
                        }
                    } else {
                        for (uint i = 0; i < E; ++i) {
                            v_sf[lane + i * 32u] = act[i];
                        }
                    }
                }
            } else {
                for (uint i = 0; i < E; ++i) {
                    const uint col = lane + i * 32u;
                    const size_t ch = size_t(h) * size_t(D) + size_t(col);
                    const float shifted = float(f_raw[size_t(t) * P + ch]) + dt_bias[ch];
                    const float g_val = lb * vf_bailing_sigmoid_f32(slope * shifted);
                    decay_sf[col] = metal::precise::exp(g_val);
                }
                if (lane == 0u) {
                    beta_s = vf_bailing_sigmoid_f32(float(b_raw[size_t(t) * size_t(H) + size_t(h)]));
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            const size_t th_off = (size_t(t) * size_t(H) + size_t(h)) * size_t(D);
            const float b = beta_s;
            const float4 k4 = k_s[lane];
            const float4 a4 = decay_s[lane];
            float kv[E] = {k4.x, k4.y, k4.z, k4.w};
            float av[E] = {a4.x, a4.y, a4.z, a4.w};

            float pred[R];
            for (uint r = 0; r < R; ++r) {
                float acc = 0.0f;
                for (uint i = 0; i < E; ++i) {
                    s[r][i] = s[r][i] * av[i];
                    acc = metal::fma(s[r][i], kv[i], acc);
                }
                pred[r] = acc;
            }
            if (emit_y != 0u) {
                const float4 q4 = q_s[lane];
                float qv[E] = {q4.x, q4.y, q4.z, q4.w};
                float out_acc[R];
                for (uint r = 0; r < R; ++r) {
                    const float sk = simd_sum(pred[r]);
                    const float v_err = b * (v_sf[r0 + r] - sk);
                    float acc = 0.0f;
                    for (uint i = 0; i < E; ++i) {
                        s[r][i] = metal::fma(v_err, kv[i], s[r][i]);
                        acc = metal::fma(s[r][i], qv[i], acc);
                    }
                    out_acc[r] = acc;
                }
                for (uint r = 0; r < R; ++r) {
                    const float o = simd_sum(out_acc[r]);
                    if (lane == 0u) {
                        y[th_off + size_t(r0 + r)] = o;
                    }
                }
            } else {
                for (uint r = 0; r < R; ++r) {
                    const float sk = simd_sum(pred[r]);
                    const float v_err = b * (v_sf[r0 + r] - sk);
                    for (uint i = 0; i < E; ++i) {
                        s[r][i] = metal::fma(v_err, kv[i], s[r][i]);
                    }
                }
            }

            if (t + 1u < T_len) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (write_s != 0u) {
            for (uint r = 0; r < R; ++r) {
                const size_t row_off = s_base + size_t(r) * size_t(D) + size_t(col0);
                *(device float4*)(state_out + row_off) = float4(s[r][0], s[r][1], s[r][2], s[r][3]);
            }
        }
        )metal",
        bailing_sigmoid_source, true);

    if (head_dim != 128) {
        throw std::invalid_argument("bailing KDA stock fused kernel requires head_dim == 128");
    }
    const int seq_len = q_raw.shape(0);
    const int proj_dim = num_heads * head_dim;

    auto to_bf16 = [](const Array& a) {
        return a.dtype() == mx::bfloat16 ? a : mx::astype(a, mx::bfloat16);
    };
    auto to_f32 = [](const Array& a) {
        return a.dtype() == mx::float32 ? a : mx::astype(a, mx::float32);
    };

    const std::array<int32_t, 6> dims_arr = {
        seq_len, num_heads, head_dim,
        write_conv_state ? 1 : 0, write_state ? 1 : 0, write_y ? 1 : 0};
    const std::array<float, 3> params_arr = {q_scale, eps, lower_bound};
    Array dims(dims_arr.data(), {6}, mx::int32);
    Array params(params_arr.data(), {3}, mx::float32);

    const mx::Shape y_shape = write_y ? mx::Shape{seq_len, num_heads, head_dim} : mx::Shape{1};
    const mx::Shape s_shape = write_state ? mx::Shape{num_heads, head_dim, head_dim} : mx::Shape{1};
    const mx::Shape conv_shape = write_conv_state ? mx::Shape{3, proj_dim} : mx::Shape{1};

    ++kda_stock_fused_dispatch_counter();
    auto outs = kernel(
        {to_bf16(q_raw), to_bf16(k_raw), to_bf16(v_raw), to_bf16(f_raw), to_bf16(b_raw),
         to_bf16(conv_q), to_bf16(conv_k), to_bf16(conv_v),
         to_bf16(w_q), to_bf16(w_k), to_bf16(w_v),
         to_f32(a_log), to_f32(dt_bias), to_f32(state_in), dims, params},
        {y_shape, s_shape, conv_shape, conv_shape, conv_shape},
        {mx::float32, mx::float32, mx::bfloat16, mx::bfloat16, mx::bfloat16},
        {32, 32, num_heads}, {32, 4, 1},
        {{"T", mx::bfloat16}}, std::nullopt, false, {});
    return {outs[0], outs[1], outs[2], outs[3], outs[4]};
}

inline bool kda_percore_env_enabled() {
    const char* setting = std::getenv("VESPERFORGE_BAILING_KDA_PERCORE");
    return !(setting && std::string_view(setting) == "0");
}

inline bool kda_percore_probe_once(int cb_rows) {
    auto run_probe = [](int cb, int heads) -> bool {
        try {
            constexpr int seq_len = 29;
            constexpr int head_dim = 128;
            const size_t thd = static_cast<size_t>(seq_len) * heads * head_dim;
            const size_t th = static_cast<size_t>(seq_len) * heads;
            const size_t hdd = static_cast<size_t>(heads) * head_dim * head_dim;
            std::vector<float> q_buf(thd), k_buf(thd), v_buf(thd), g_buf(thd), b_buf(th), s_buf(hdd);
            uint64_t rng = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(cb);
            auto next_unit = [&]() -> float {
                rng ^= rng >> 12;
                rng ^= rng << 25;
                rng ^= rng >> 27;
                const uint32_t bits = static_cast<uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 40);
                return static_cast<float>(bits) * (1.0f / 16777216.0f);
            };
            for (size_t i = 0; i < thd; ++i) {
                q_buf[i] = (next_unit() - 0.5f) * 0.25f;
                k_buf[i] = (next_unit() - 0.5f) * 0.25f;
                v_buf[i] = (next_unit() - 0.5f) * 2.0f;
                g_buf[i] = -5.0f * next_unit();
            }
            for (size_t i = 0; i < th; ++i) {
                b_buf[i] = 0.05f + 0.9f * next_unit();
            }
            for (size_t i = 0; i < hdd; ++i) {
                s_buf[i] = (next_unit() - 0.5f) * 0.2f;
            }
            Array q(q_buf.data(), {seq_len, heads, head_dim}, mx::float32);
            Array k(k_buf.data(), {seq_len, heads, head_dim}, mx::float32);
            Array v(v_buf.data(), {seq_len, heads, head_dim}, mx::float32);
            Array g_log(g_buf.data(), {seq_len, heads, head_dim}, mx::float32);
            Array beta(b_buf.data(), {seq_len, heads}, mx::float32);
            Array state_in(s_buf.data(), {heads, head_dim, head_dim}, mx::float32);

            auto [yp, sp] = vf_bailing_kda_recurrence_percore_metal(
                q, k, v, g_log, beta, state_in, true, true, cb);
            auto [yr, sr] = vf_bailing_kda_recurrence_stock_metal(
                q, k, v, g_log, beta, state_in, true, true);
            yp = mx::contiguous(yp);
            sp = mx::contiguous(sp);
            yr = mx::contiguous(yr);
            sr = mx::contiguous(sr);
            mx::eval({yp, sp, yr, sr});

            const bool match =
                yp.nbytes() == yr.nbytes() &&
                sp.nbytes() == sr.nbytes() &&
                std::memcmp(yp.data<float>(), yr.data<float>(), yp.nbytes()) == 0 &&
                std::memcmp(sp.data<float>(), sr.data<float>(), sp.nbytes()) == 0;
            if (!match) {
                std::fprintf(stderr,
                             "vesperforge: bailing KDA percore (CB=%d) disabled: parity mismatch, falling back to stock\n",
                             cb);
            }
            return match;
        } catch (const std::exception& e) {
            std::fprintf(stderr,
                         "vesperforge: bailing KDA percore (CB=%d) disabled: %s, falling back to stock\n",
                         cb, e.what());
            return false;
        } catch (...) {
            std::fprintf(stderr,
                         "vesperforge: bailing KDA percore (CB=%d) disabled: unknown error, falling back to stock\n",
                         cb);
            return false;
        }
    };

    if (cb_rows == 32) {
        static std::once_flag flag32;
        static bool ok32 = false;
        std::call_once(flag32, [&] { ok32 = run_probe(32, 32); });
        return ok32;
    }
    if (cb_rows == 128) {
        static std::once_flag flag128;
        static bool ok128 = false;
        std::call_once(flag128, [&] { ok128 = run_probe(128, 64); });
        return ok128;
    }
    return false;
}

inline int kda_percore_cb_rows(int seq_len, int num_heads, int head_dim,
                               const Array& k, const Array& v, const Array& state_in) {
    if (seq_len < 64 || head_dim != 128 ||
        k.ndim() != 3 || v.ndim() != 3 || state_in.ndim() != 3 ||
        k.shape(2) != 128 || v.shape(2) != 128 ||
        state_in.shape(1) != 128 || state_in.shape(2) != 128) {
        return 0;
    }
    const int cb = (num_heads >= 64) ? 128 : 32;
    return (v.shape(2) % cb == 0) ? cb : 0;
}

inline std::pair<Array, Array> vf_bailing_kda_recurrence_metal(
    const Array& q, const Array& k, const Array& v,
    const Array& g_log, const Array& beta, const Array& state_in,
    bool write_state = true, bool write_y = true) {
    const int cb = kda_percore_cb_rows(q.shape(0), q.shape(1), q.shape(2), k, v, state_in);
    if (cb > 0 && kda_percore_env_enabled() && kda_percore_probe_once(cb)) {
        return vf_bailing_kda_recurrence_percore_metal(
            q, k, v, g_log, beta, state_in, write_state, write_y, cb);
    }
    return vf_bailing_kda_recurrence_stock_metal(
        q, k, v, g_log, beta, state_in, write_state, write_y);
}

inline KdaFusedResult vf_bailing_kda_fused_metal(
    const Array& q_raw, const Array& k_raw, const Array& v_raw,
    const Array& f_raw, const Array& b_raw,
    const Array& conv_q, const Array& conv_k, const Array& conv_v,
    const Array& w_q, const Array& w_k, const Array& w_v,
    const Array& a_log, const Array& dt_bias,
    const Array& state_in,
    int num_heads, int head_dim, float q_scale, float eps, float lower_bound,
    bool write_conv_state, bool write_state, bool write_y);

inline Array vf_bailing_kda_output_gate_metal(const Array& o_f32, const Array& g_raw,
                                              const Array& o_norm, int num_heads,
                                              int head_dim, float eps);

// Runtime parity and pipeline launchability probe for QKD prework + V-fused percore recurrence
// against the stock-fused kernel, keeping thread-local dispatch counters untouched.
inline bool kda_qkd_vfuse_probe_once(int cb_rows) {
    auto run_probe = [](int cb, int heads) -> bool {
        const uint64_t saved_qkd = kda_qkd_vfuse_dispatch_counter();
        const uint64_t saved_stock = kda_stock_fused_dispatch_counter();
        struct CounterRestore {
            uint64_t qkd;
            uint64_t stock;
            ~CounterRestore() {
                kda_qkd_vfuse_dispatch_counter() = qkd;
                kda_stock_fused_dispatch_counter() = stock;
            }
        } restore{saved_qkd, saved_stock};

        try {
            constexpr int seq_len = 29;
            constexpr int head_dim = 128;
            const int proj_dim = heads * head_dim;
            const float q_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
            constexpr float eps = 1e-6f;
            constexpr float lb = -5.0f;
            const size_t tp = static_cast<size_t>(seq_len) * static_cast<size_t>(proj_dim);
            const size_t th = static_cast<size_t>(seq_len) * static_cast<size_t>(heads);
            const size_t cp = size_t(3) * static_cast<size_t>(proj_dim);
            const size_t wp = static_cast<size_t>(proj_dim) * size_t(4);
            const size_t hdd = static_cast<size_t>(heads) * head_dim * head_dim;

            std::vector<float> q_b(tp), k_b(tp), v_b(tp), f_b(tp), b_b(th);
            std::vector<float> cq_b(cp), ck_b(cp), cv_b(cp), wq_b(wp), wk_b(wp), wv_b(wp);
            std::vector<float> al_b(static_cast<size_t>(heads)), dt_b(static_cast<size_t>(proj_dim)), s_b(hdd);
            uint64_t rng = 0xD1B54A32D192ED03ULL ^ static_cast<uint64_t>(cb);
            auto next_unit = [&]() -> float {
                rng ^= rng >> 12;
                rng ^= rng << 25;
                rng ^= rng >> 27;
                const uint32_t bits = static_cast<uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 40);
                return static_cast<float>(bits) * (1.0f / 16777216.0f);
            };
            for (size_t i = 0; i < tp; ++i) {
                q_b[i] = (next_unit() - 0.5f) * 0.5f;
                k_b[i] = (next_unit() - 0.5f) * 0.5f;
                v_b[i] = (next_unit() - 0.5f) * 0.5f;
                f_b[i] = (next_unit() - 0.5f) * 1.0f;
            }
            for (size_t i = 0; i < th; ++i) b_b[i] = (next_unit() - 0.5f) * 1.0f;
            for (size_t i = 0; i < cp; ++i) {
                cq_b[i] = (next_unit() - 0.5f) * 0.5f;
                ck_b[i] = (next_unit() - 0.5f) * 0.5f;
                cv_b[i] = (next_unit() - 0.5f) * 0.5f;
            }
            for (size_t i = 0; i < wp; ++i) {
                wq_b[i] = (next_unit() - 0.5f) * 0.5f;
                wk_b[i] = (next_unit() - 0.5f) * 0.5f;
                wv_b[i] = (next_unit() - 0.5f) * 0.5f;
            }
            for (size_t i = 0; i < static_cast<size_t>(heads); ++i) al_b[i] = (next_unit() - 0.5f) * 1.0f;
            for (size_t i = 0; i < static_cast<size_t>(proj_dim); ++i) dt_b[i] = (next_unit() - 0.5f) * 1.0f;
            for (size_t i = 0; i < hdd; ++i) s_b[i] = (next_unit() - 0.5f) * 0.2f;

            Array q_raw = mx::astype(Array(q_b.data(), {seq_len, proj_dim}, mx::float32), mx::bfloat16);
            Array k_raw = mx::astype(Array(k_b.data(), {seq_len, proj_dim}, mx::float32), mx::bfloat16);
            Array v_raw = mx::astype(Array(v_b.data(), {seq_len, proj_dim}, mx::float32), mx::bfloat16);
            Array f_raw = mx::astype(Array(f_b.data(), {seq_len, proj_dim}, mx::float32), mx::bfloat16);
            Array b_raw = mx::astype(Array(b_b.data(), {seq_len, heads}, mx::float32), mx::bfloat16);
            Array conv_q = mx::astype(Array(cq_b.data(), {3, proj_dim}, mx::float32), mx::bfloat16);
            Array conv_k = mx::astype(Array(ck_b.data(), {3, proj_dim}, mx::float32), mx::bfloat16);
            Array conv_v = mx::astype(Array(cv_b.data(), {3, proj_dim}, mx::float32), mx::bfloat16);
            Array w_q = mx::astype(Array(wq_b.data(), {proj_dim, 4}, mx::float32), mx::bfloat16);
            Array w_k = mx::astype(Array(wk_b.data(), {proj_dim, 4}, mx::float32), mx::bfloat16);
            Array w_v = mx::astype(Array(wv_b.data(), {proj_dim, 4}, mx::float32), mx::bfloat16);
            Array a_log(al_b.data(), {heads}, mx::float32);
            Array dt_bias(dt_b.data(), {proj_dim}, mx::float32);
            Array state_in(s_b.data(), {heads, head_dim, head_dim}, mx::float32);

            KdaPreworkQkdResult pqkd = vf_bailing_kda_prework_qkd_metal(
                q_raw, k_raw, f_raw, b_raw, conv_q, conv_k, w_q, w_k,
                a_log, dt_bias, heads, head_dim, q_scale, eps, lb, true);
            KdaPercoreVResult vp = vf_bailing_kda_recurrence_percore_v_metal(
                pqkd.q_h, pqkd.k_h, pqkd.decay, pqkd.beta, v_raw, conv_v, w_v,
                state_in, true, true, true, cb);
            KdaFusedResult sr = vf_bailing_kda_prework_recurrence_stock_metal(
                q_raw, k_raw, v_raw, f_raw, b_raw, conv_q, conv_k, conv_v,
                w_q, w_k, w_v, a_log, dt_bias, state_in,
                heads, head_dim, q_scale, eps, lb, true, true, true);

            Array yp = mx::contiguous(vp.o_f32);
            Array sp = mx::contiguous(vp.state_out);
            Array cqp = mx::contiguous(pqkd.next_cq);
            Array ckp = mx::contiguous(pqkd.next_ck);
            Array cvp = mx::contiguous(vp.next_cv);
            Array yr = mx::contiguous(sr.o_f32);
            Array sref = mx::contiguous(sr.state_out);
            Array cqr = mx::contiguous(sr.next_cq);
            Array ckr = mx::contiguous(sr.next_ck);
            Array cvr = mx::contiguous(sr.next_cv);
            mx::eval({yp, sp, cqp, ckp, cvp, yr, sref, cqr, ckr, cvr});

            const bool match =
                yp.nbytes() == yr.nbytes() &&
                sp.nbytes() == sref.nbytes() &&
                cqp.nbytes() == cqr.nbytes() &&
                ckp.nbytes() == ckr.nbytes() &&
                cvp.nbytes() == cvr.nbytes() &&
                std::memcmp(yp.data<void>(), yr.data<void>(), yp.nbytes()) == 0 &&
                std::memcmp(sp.data<void>(), sref.data<void>(), sp.nbytes()) == 0 &&
                std::memcmp(cqp.data<void>(), cqr.data<void>(), cqp.nbytes()) == 0 &&
                std::memcmp(ckp.data<void>(), ckr.data<void>(), ckp.nbytes()) == 0 &&
                std::memcmp(cvp.data<void>(), cvr.data<void>(), cvp.nbytes()) == 0;
            if (!match) {
                std::fprintf(stderr,
                             "vesperforge: bailing KDA percore_v (CB=%d) disabled: parity mismatch, falling back to stock_fused\n",
                             cb);
            }
            return match;
        } catch (const std::exception& e) {
            std::fprintf(stderr,
                         "vesperforge: bailing KDA percore_v (CB=%d) disabled: %s, falling back to stock_fused\n",
                         cb, e.what());
            return false;
        } catch (...) {
            std::fprintf(stderr,
                         "vesperforge: bailing KDA percore_v (CB=%d) disabled: unknown error, falling back to stock_fused\n",
                         cb);
            return false;
        }
    };

    if (cb_rows == 32) {
        static std::once_flag flag32;
        static bool ok32 = false;
        std::call_once(flag32, [&] { ok32 = run_probe(32, 32); });
        return ok32;
    }
    if (cb_rows == 128) {
        static std::once_flag flag128;
        static bool ok128 = false;
        std::call_once(flag128, [&] { ok128 = run_probe(128, 64); });
        return ok128;
    }
    return false;
}

// Runtime parity and pipeline launchability probe for QKD prework + V-fused percore recurrence
// with in-kernel output gate epilogue (CB == 128) against stock_fused + output_gate.
inline bool kda_qkd_vfuse_epilogue_probe_once() {
    auto run_probe = []() -> bool {
        const uint64_t saved_qkd = kda_qkd_vfuse_dispatch_counter();
        const uint64_t saved_epi = kda_percore_v_epilogue_dispatch_counter();
        const uint64_t saved_stock = kda_stock_fused_dispatch_counter();
        struct CounterRestore {
            uint64_t qkd;
            uint64_t epi;
            uint64_t stock;
            ~CounterRestore() {
                kda_qkd_vfuse_dispatch_counter() = qkd;
                kda_percore_v_epilogue_dispatch_counter() = epi;
                kda_stock_fused_dispatch_counter() = stock;
            }
        } restore{saved_qkd, saved_epi, saved_stock};

        try {
            constexpr int seq_len = 29;
            constexpr int heads = 64;
            constexpr int head_dim = 128;
            const int proj_dim = heads * head_dim;
            const float q_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
            constexpr float eps = 1e-6f;
            constexpr float lb = -5.0f;
            const size_t tp = static_cast<size_t>(seq_len) * static_cast<size_t>(proj_dim);
            const size_t th = static_cast<size_t>(seq_len) * static_cast<size_t>(heads);
            const size_t cp = size_t(3) * static_cast<size_t>(proj_dim);
            const size_t wp = static_cast<size_t>(proj_dim) * size_t(4);
            const size_t hdd = static_cast<size_t>(heads) * head_dim * head_dim;

            std::vector<float> q_b(tp), k_b(tp), v_b(tp), f_b(tp), g_b(tp), b_b(th);
            std::vector<float> cq_b(cp), ck_b(cp), cv_b(cp), wq_b(wp), wk_b(wp), wv_b(wp);
            std::vector<float> al_b(static_cast<size_t>(heads)), dt_b(static_cast<size_t>(proj_dim));
            std::vector<float> on_b(static_cast<size_t>(head_dim)), s_b(hdd);
            uint64_t rng = 0xA24BAED4963EE407ULL;
            auto next_unit = [&]() -> float {
                rng ^= rng >> 12;
                rng ^= rng << 25;
                rng ^= rng >> 27;
                const uint32_t bits = static_cast<uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 40);
                return static_cast<float>(bits) * (1.0f / 16777216.0f);
            };
            for (size_t i = 0; i < tp; ++i) {
                q_b[i] = (next_unit() - 0.5f) * 0.5f;
                k_b[i] = (next_unit() - 0.5f) * 0.5f;
                v_b[i] = (next_unit() - 0.5f) * 0.5f;
                f_b[i] = (next_unit() - 0.5f) * 1.0f;
                g_b[i] = (next_unit() - 0.5f) * 1.0f;
            }
            for (size_t i = 0; i < th; ++i) b_b[i] = (next_unit() - 0.5f) * 1.0f;
            for (size_t i = 0; i < cp; ++i) {
                cq_b[i] = (next_unit() - 0.5f) * 0.5f;
                ck_b[i] = (next_unit() - 0.5f) * 0.5f;
                cv_b[i] = (next_unit() - 0.5f) * 0.5f;
            }
            for (size_t i = 0; i < wp; ++i) {
                wq_b[i] = (next_unit() - 0.5f) * 0.5f;
                wk_b[i] = (next_unit() - 0.5f) * 0.5f;
                wv_b[i] = (next_unit() - 0.5f) * 0.5f;
            }
            for (size_t i = 0; i < static_cast<size_t>(heads); ++i) al_b[i] = (next_unit() - 0.5f) * 1.0f;
            for (size_t i = 0; i < static_cast<size_t>(proj_dim); ++i) dt_b[i] = (next_unit() - 0.5f) * 1.0f;
            for (size_t i = 0; i < static_cast<size_t>(head_dim); ++i) on_b[i] = 0.5f + next_unit();
            for (size_t i = 0; i < hdd; ++i) s_b[i] = (next_unit() - 0.5f) * 0.2f;

            Array q_raw = mx::astype(Array(q_b.data(), {seq_len, proj_dim}, mx::float32), mx::bfloat16);
            Array k_raw = mx::astype(Array(k_b.data(), {seq_len, proj_dim}, mx::float32), mx::bfloat16);
            Array v_raw = mx::astype(Array(v_b.data(), {seq_len, proj_dim}, mx::float32), mx::bfloat16);
            Array f_raw = mx::astype(Array(f_b.data(), {seq_len, proj_dim}, mx::float32), mx::bfloat16);
            Array g_raw = mx::astype(Array(g_b.data(), {seq_len, proj_dim}, mx::float32), mx::bfloat16);
            Array b_raw = mx::astype(Array(b_b.data(), {seq_len, heads}, mx::float32), mx::bfloat16);
            Array conv_q = mx::astype(Array(cq_b.data(), {3, proj_dim}, mx::float32), mx::bfloat16);
            Array conv_k = mx::astype(Array(ck_b.data(), {3, proj_dim}, mx::float32), mx::bfloat16);
            Array conv_v = mx::astype(Array(cv_b.data(), {3, proj_dim}, mx::float32), mx::bfloat16);
            Array w_q = mx::astype(Array(wq_b.data(), {proj_dim, 4}, mx::float32), mx::bfloat16);
            Array w_k = mx::astype(Array(wk_b.data(), {proj_dim, 4}, mx::float32), mx::bfloat16);
            Array w_v = mx::astype(Array(wv_b.data(), {proj_dim, 4}, mx::float32), mx::bfloat16);
            Array a_log(al_b.data(), {heads}, mx::float32);
            Array dt_bias(dt_b.data(), {proj_dim}, mx::float32);
            Array o_norm = mx::astype(Array(on_b.data(), {head_dim}, mx::float32), mx::bfloat16);
            Array state_in(s_b.data(), {heads, head_dim, head_dim}, mx::float32);

            KdaPreworkQkdResult pqkd = vf_bailing_kda_prework_qkd_metal(
                q_raw, k_raw, f_raw, b_raw, conv_q, conv_k, w_q, w_k,
                a_log, dt_bias, heads, head_dim, q_scale, eps, lb, true);
            KdaPercoreVGatedResult vp = vf_bailing_kda_recurrence_percore_v_gated_metal(
                pqkd.q_h, pqkd.k_h, pqkd.decay, pqkd.beta, v_raw, conv_v, w_v,
                g_raw, o_norm, state_in, eps, true, true);
            KdaFusedResult sr = vf_bailing_kda_prework_recurrence_stock_metal(
                q_raw, k_raw, v_raw, f_raw, b_raw, conv_q, conv_k, conv_v,
                w_q, w_k, w_v, a_log, dt_bias, state_in,
                heads, head_dim, q_scale, eps, lb, true, true, true);
            Array gr = vf_bailing_kda_output_gate_metal(
                sr.o_f32, g_raw, o_norm, heads, head_dim, eps);

            Array gp = mx::contiguous(vp.gated);
            Array sp = mx::contiguous(vp.state_out);
            Array cqp = mx::contiguous(pqkd.next_cq);
            Array ckp = mx::contiguous(pqkd.next_ck);
            Array cvp = mx::contiguous(vp.next_cv);
            Array gref = mx::contiguous(gr);
            Array sref = mx::contiguous(sr.state_out);
            Array cqr = mx::contiguous(sr.next_cq);
            Array ckr = mx::contiguous(sr.next_ck);
            Array cvr = mx::contiguous(sr.next_cv);
            mx::eval({gp, sp, cqp, ckp, cvp, gref, sref, cqr, ckr, cvr});

            const bool match =
                gp.nbytes() == gref.nbytes() &&
                sp.nbytes() == sref.nbytes() &&
                cqp.nbytes() == cqr.nbytes() &&
                ckp.nbytes() == ckr.nbytes() &&
                cvp.nbytes() == cvr.nbytes() &&
                std::memcmp(gp.data<void>(), gref.data<void>(), gp.nbytes()) == 0 &&
                std::memcmp(sp.data<void>(), sref.data<void>(), sp.nbytes()) == 0 &&
                std::memcmp(cqp.data<void>(), cqr.data<void>(), cqp.nbytes()) == 0 &&
                std::memcmp(ckp.data<void>(), ckr.data<void>(), ckp.nbytes()) == 0 &&
                std::memcmp(cvp.data<void>(), cvr.data<void>(), cvp.nbytes()) == 0;
            if (!match) {
                std::fprintf(stderr,
                             "vesperforge: bailing KDA percore_v_gated disabled: parity mismatch, falling back to unfused gate\n");
            }
            return match;
        } catch (const std::exception& e) {
            std::fprintf(stderr,
                         "vesperforge: bailing KDA percore_v_gated disabled: %s, falling back to unfused gate\n",
                         e.what());
            return false;
        } catch (...) {
            std::fprintf(stderr,
                         "vesperforge: bailing KDA percore_v_gated disabled: unknown error, falling back to unfused gate\n");
            return false;
        }
    };

    static std::once_flag flag;
    static bool ok = false;
    std::call_once(flag, [&] { ok = run_probe(); });
    return ok;
}

// Runtime parity and pipeline launchability probe for W=2..4 cohort KDA kernel
// against per-lane stock_fused + output_gate, keeping dispatch counters untouched.
inline bool kda_cohort_probe_once() {
    auto run_probe = []() -> bool {
        const uint64_t saved_cohort = kda_cohort_dispatch_counter();
        const uint64_t saved_stock = kda_stock_fused_dispatch_counter();
        struct CounterRestore {
            uint64_t cohort;
            uint64_t stock;
            ~CounterRestore() {
                kda_cohort_dispatch_counter() = cohort;
                kda_stock_fused_dispatch_counter() = stock;
            }
        } restore{saved_cohort, saved_stock};

        try {
            constexpr int width = 3;
            const std::array<int, 5> lane_offsets = {0, 1, 3, 5, 0};
            constexpr int heads = 4;
            constexpr int head_dim = 128;
            const int proj_dim = heads * head_dim;
            const int total_t = lane_offsets[width];
            const float q_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
            constexpr float eps = 1e-6f;
            constexpr float lb = -5.0f;
            const size_t tp = static_cast<size_t>(total_t) * static_cast<size_t>(proj_dim);
            const size_t th = static_cast<size_t>(total_t) * static_cast<size_t>(heads);
            const size_t cp = size_t(3) * static_cast<size_t>(proj_dim);
            const size_t wp = static_cast<size_t>(proj_dim) * size_t(4);
            const size_t hdd = static_cast<size_t>(heads) * head_dim * head_dim;

            std::vector<float> q_b(tp), k_b(tp), v_b(tp), f_b(tp), g_b(tp), b_b(th);
            std::vector<float> wq_b(wp), wk_b(wp), wv_b(wp);
            std::vector<float> al_b(static_cast<size_t>(heads)), dt_b(static_cast<size_t>(proj_dim));
            std::vector<float> on_b(static_cast<size_t>(head_dim));
            uint64_t rng = 0x517CC1B727220A95ULL;
            auto next_unit = [&]() -> float {
                rng ^= rng >> 12;
                rng ^= rng << 25;
                rng ^= rng >> 27;
                const uint32_t bits = static_cast<uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 40);
                return static_cast<float>(bits) * (1.0f / 16777216.0f);
            };
            for (size_t i = 0; i < tp; ++i) {
                q_b[i] = (next_unit() - 0.5f) * 0.5f;
                k_b[i] = (next_unit() - 0.5f) * 0.5f;
                v_b[i] = (next_unit() - 0.5f) * 0.5f;
                f_b[i] = (next_unit() - 0.5f) * 1.0f;
                g_b[i] = (next_unit() - 0.5f) * 1.0f;
            }
            for (size_t i = 0; i < th; ++i) b_b[i] = (next_unit() - 0.5f) * 1.0f;
            for (size_t i = 0; i < wp; ++i) {
                wq_b[i] = (next_unit() - 0.5f) * 0.5f;
                wk_b[i] = (next_unit() - 0.5f) * 0.5f;
                wv_b[i] = (next_unit() - 0.5f) * 0.5f;
            }
            for (size_t i = 0; i < static_cast<size_t>(heads); ++i) al_b[i] = (next_unit() - 0.5f) * 1.0f;
            for (size_t i = 0; i < static_cast<size_t>(proj_dim); ++i) dt_b[i] = (next_unit() - 0.5f) * 1.0f;
            for (size_t i = 0; i < static_cast<size_t>(head_dim); ++i) on_b[i] = 0.5f + next_unit();

            Array q_raw = mx::astype(Array(q_b.data(), {total_t, proj_dim}, mx::float32), mx::bfloat16);
            Array k_raw = mx::astype(Array(k_b.data(), {total_t, proj_dim}, mx::float32), mx::bfloat16);
            Array v_raw = mx::astype(Array(v_b.data(), {total_t, proj_dim}, mx::float32), mx::bfloat16);
            Array f_raw = mx::astype(Array(f_b.data(), {total_t, proj_dim}, mx::float32), mx::bfloat16);
            Array g_raw = mx::astype(Array(g_b.data(), {total_t, proj_dim}, mx::float32), mx::bfloat16);
            Array b_raw = mx::astype(Array(b_b.data(), {total_t, heads}, mx::float32), mx::bfloat16);
            Array w_q = mx::astype(Array(wq_b.data(), {proj_dim, 4}, mx::float32), mx::bfloat16);
            Array w_k = mx::astype(Array(wk_b.data(), {proj_dim, 4}, mx::float32), mx::bfloat16);
            Array w_v = mx::astype(Array(wv_b.data(), {proj_dim, 4}, mx::float32), mx::bfloat16);
            Array a_log(al_b.data(), {heads}, mx::float32);
            Array dt_bias(dt_b.data(), {proj_dim}, mx::float32);
            Array o_norm = mx::astype(Array(on_b.data(), {head_dim}, mx::float32), mx::bfloat16);

            std::vector<Array> cq, ck, cv, st;
            std::vector<Array> conv_parts;
            for (int w = 0; w < width; ++w) {
                std::vector<float> cqb(cp), ckb(cp), cvb(cp), sb(hdd);
                for (size_t i = 0; i < cp; ++i) {
                    cqb[i] = (next_unit() - 0.5f) * 0.5f;
                    ckb[i] = (next_unit() - 0.5f) * 0.5f;
                    cvb[i] = (next_unit() - 0.5f) * 0.5f;
                }
                for (size_t i = 0; i < hdd; ++i) sb[i] = (next_unit() - 0.5f) * 0.2f;
                cq.push_back(mx::astype(Array(cqb.data(), {3, proj_dim}, mx::float32), mx::bfloat16));
                ck.push_back(mx::astype(Array(ckb.data(), {3, proj_dim}, mx::float32), mx::bfloat16));
                cv.push_back(mx::astype(Array(cvb.data(), {3, proj_dim}, mx::float32), mx::bfloat16));
                st.push_back(Array(sb.data(), {heads, head_dim, head_dim}, mx::float32));
                conv_parts.push_back(cq.back());
                conv_parts.push_back(ck.back());
                conv_parts.push_back(cv.back());
            }
            Array conv_all = mx::concatenate(conv_parts, 0);
            std::array<const Array*, 4> st_ptrs = {&st[0], &st[1], &st[2], &st[0]};

            KdaCohortGatedResult coh = vf_bailing_kda_cohort_gated_metal(
                q_raw, k_raw, v_raw, f_raw, b_raw, g_raw, conv_all,
                w_q, w_k, w_v, a_log, dt_bias, o_norm, st_ptrs,
                width, lane_offsets, heads, head_dim, q_scale, eps, lb, true, true);

            std::vector<Array> ref_g;
            std::vector<Array> to_eval = {mx::contiguous(coh.gated), mx::contiguous(coh.next_conv)};
            std::vector<KdaFusedResult> refs;
            for (int w = 0; w < width; ++w) {
                const int s0 = lane_offsets[static_cast<size_t>(w)];
                const int s1 = lane_offsets[static_cast<size_t>(w + 1)];
                KdaFusedResult r = vf_bailing_kda_prework_recurrence_stock_metal(
                    mx::slice(q_raw, {s0, 0}, {s1, proj_dim}),
                    mx::slice(k_raw, {s0, 0}, {s1, proj_dim}),
                    mx::slice(v_raw, {s0, 0}, {s1, proj_dim}),
                    mx::slice(f_raw, {s0, 0}, {s1, proj_dim}),
                    mx::slice(b_raw, {s0, 0}, {s1, heads}),
                    cq[static_cast<size_t>(w)], ck[static_cast<size_t>(w)], cv[static_cast<size_t>(w)],
                    w_q, w_k, w_v, a_log, dt_bias, st[static_cast<size_t>(w)],
                    heads, head_dim, q_scale, eps, lb, true, true, true);
                ref_g.push_back(vf_bailing_kda_output_gate_metal(
                    r.o_f32, mx::slice(g_raw, {s0, 0}, {s1, proj_dim}), o_norm, heads, head_dim, eps));
                refs.push_back(std::move(r));
            }
            Array gref = mx::contiguous(mx::concatenate(ref_g, 0));
            Array gp = to_eval[0];
            Array nc = to_eval[1];
            std::vector<Array> eval_all = {gp, gref, nc};
            for (int w = 0; w < width; ++w) {
                eval_all.push_back(mx::contiguous(coh.state_out[static_cast<size_t>(w)]));
                eval_all.push_back(mx::contiguous(refs[static_cast<size_t>(w)].state_out));
                eval_all.push_back(mx::contiguous(refs[static_cast<size_t>(w)].next_cq));
                eval_all.push_back(mx::contiguous(refs[static_cast<size_t>(w)].next_ck));
                eval_all.push_back(mx::contiguous(refs[static_cast<size_t>(w)].next_cv));
            }
            mx::eval(eval_all);

            bool match = gp.nbytes() == gref.nbytes() &&
                         std::memcmp(gp.data<void>(), gref.data<void>(), gp.nbytes()) == 0;
            for (int w = 0; w < width && match; ++w) {
                const size_t base = 3 + static_cast<size_t>(w) * 5;
                const Array& sp = eval_all[base];
                const Array& sr = eval_all[base + 1];
                const Array& cqr = eval_all[base + 2];
                const Array& ckr = eval_all[base + 3];
                const Array& cvr = eval_all[base + 4];
                const size_t row_bytes = size_t(3) * static_cast<size_t>(proj_dim) * sizeof(uint16_t);
                const auto* nc_bytes = static_cast<const uint8_t*>(nc.data<void>());
                match = sp.nbytes() == sr.nbytes() &&
                        nc.nbytes() == static_cast<size_t>(width) * 3 * row_bytes &&
                        cqr.nbytes() == row_bytes &&
                        ckr.nbytes() == row_bytes &&
                        cvr.nbytes() == row_bytes &&
                        std::memcmp(sp.data<void>(), sr.data<void>(), sp.nbytes()) == 0 &&
                        std::memcmp(nc_bytes + static_cast<size_t>(w * 3) * row_bytes, cqr.data<void>(), row_bytes) == 0 &&
                        std::memcmp(nc_bytes + static_cast<size_t>(w * 3 + 1) * row_bytes, ckr.data<void>(), row_bytes) == 0 &&
                        std::memcmp(nc_bytes + static_cast<size_t>(w * 3 + 2) * row_bytes, cvr.data<void>(), row_bytes) == 0;
            }
            if (!match) {
                std::fprintf(stderr,
                             "vesperforge: bailing KDA cohort disabled: parity mismatch, falling back to per-lane\n");
            }
            return match;
        } catch (const std::exception& e) {
            std::fprintf(stderr,
                         "vesperforge: bailing KDA cohort disabled: %s, falling back to per-lane\n",
                         e.what());
            return false;
        } catch (...) {
            std::fprintf(stderr,
                         "vesperforge: bailing KDA cohort disabled: unknown error, falling back to per-lane\n");
            return false;
        }
    };

    static std::once_flag flag;
    static bool ok = false;
    std::call_once(flag, [&] { ok = run_probe(); });
    return ok;
}

// Runtime parity and pipeline launchability probe for W=2..4 cohort KDA rs_replay commit
// against per-lane stock_fused, keeping dispatch counters untouched.
inline bool kda_cohort_commit_probe_once() {
    auto run_probe = []() -> bool {
        const uint64_t saved_commit = kda_cohort_commit_dispatch_counter();
        const uint64_t saved_stock = kda_stock_fused_dispatch_counter();
        struct CounterRestore {
            uint64_t commit;
            uint64_t stock;
            ~CounterRestore() {
                kda_cohort_commit_dispatch_counter() = commit;
                kda_stock_fused_dispatch_counter() = stock;
            }
        } restore{saved_commit, saved_stock};

        try {
            constexpr int width = 3;
            const std::array<int, 5> lane_offsets = {0, 1, 3, 5, 0};
            constexpr int heads = 4;
            constexpr int head_dim = 128;
            const int proj_dim = heads * head_dim;
            const int total_t = lane_offsets[width];
            const float q_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
            constexpr float eps = 1e-6f;
            constexpr float lb = -5.0f;
            const std::array<int, 4> kept = {1, 2, 0, 0};
            const size_t tp = static_cast<size_t>(total_t) * static_cast<size_t>(proj_dim);
            const size_t th = static_cast<size_t>(total_t) * static_cast<size_t>(heads);
            const size_t cp = size_t(3) * static_cast<size_t>(proj_dim);
            const size_t wp = static_cast<size_t>(proj_dim) * size_t(4);
            const size_t hdd = static_cast<size_t>(heads) * head_dim * head_dim;

            std::vector<float> q_b(tp), k_b(tp), v_b(tp), f_b(tp), b_b(th);
            std::vector<float> wq_b(wp), wk_b(wp), wv_b(wp);
            std::vector<float> al_b(static_cast<size_t>(heads)), dt_b(static_cast<size_t>(proj_dim));
            uint64_t rng = 0x7F4A7C159E3779B9ULL;
            auto next_unit = [&]() -> float {
                rng ^= rng >> 12;
                rng ^= rng << 25;
                rng ^= rng >> 27;
                const uint32_t bits = static_cast<uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 40);
                return static_cast<float>(bits) * (1.0f / 16777216.0f);
            };
            for (size_t i = 0; i < tp; ++i) {
                q_b[i] = (next_unit() - 0.5f) * 0.5f;
                k_b[i] = (next_unit() - 0.5f) * 0.5f;
                v_b[i] = (next_unit() - 0.5f) * 0.5f;
                f_b[i] = (next_unit() - 0.5f) * 1.0f;
            }
            for (size_t i = 0; i < th; ++i) b_b[i] = (next_unit() - 0.5f) * 1.0f;
            for (size_t i = 0; i < wp; ++i) {
                wq_b[i] = (next_unit() - 0.5f) * 0.5f;
                wk_b[i] = (next_unit() - 0.5f) * 0.5f;
                wv_b[i] = (next_unit() - 0.5f) * 0.5f;
            }
            for (size_t i = 0; i < static_cast<size_t>(heads); ++i) al_b[i] = (next_unit() - 0.5f) * 1.0f;
            for (size_t i = 0; i < static_cast<size_t>(proj_dim); ++i) dt_b[i] = (next_unit() - 0.5f) * 1.0f;

            Array q_raw = mx::astype(Array(q_b.data(), {total_t, proj_dim}, mx::float32), mx::bfloat16);
            Array k_raw = mx::astype(Array(k_b.data(), {total_t, proj_dim}, mx::float32), mx::bfloat16);
            Array v_raw = mx::astype(Array(v_b.data(), {total_t, proj_dim}, mx::float32), mx::bfloat16);
            Array f_raw = mx::astype(Array(f_b.data(), {total_t, proj_dim}, mx::float32), mx::bfloat16);
            Array b_raw = mx::astype(Array(b_b.data(), {total_t, heads}, mx::float32), mx::bfloat16);
            Array w_q = mx::astype(Array(wq_b.data(), {proj_dim, 4}, mx::float32), mx::bfloat16);
            Array w_k = mx::astype(Array(wk_b.data(), {proj_dim, 4}, mx::float32), mx::bfloat16);
            Array w_v = mx::astype(Array(wv_b.data(), {proj_dim, 4}, mx::float32), mx::bfloat16);
            Array a_log(al_b.data(), {heads}, mx::float32);
            Array dt_bias(dt_b.data(), {proj_dim}, mx::float32);

            std::vector<Array> cq, ck, cv, st;
            for (int w = 0; w < width; ++w) {
                std::vector<float> cqb(cp), ckb(cp), cvb(cp), sb(hdd);
                for (size_t i = 0; i < cp; ++i) {
                    cqb[i] = (next_unit() - 0.5f) * 0.5f;
                    ckb[i] = (next_unit() - 0.5f) * 0.5f;
                    cvb[i] = (next_unit() - 0.5f) * 0.5f;
                }
                for (size_t i = 0; i < hdd; ++i) sb[i] = (next_unit() - 0.5f) * 0.2f;
                cq.push_back(mx::astype(Array(cqb.data(), {3, proj_dim}, mx::float32), mx::bfloat16));
                ck.push_back(mx::astype(Array(ckb.data(), {3, proj_dim}, mx::float32), mx::bfloat16));
                cv.push_back(mx::astype(Array(cvb.data(), {3, proj_dim}, mx::float32), mx::bfloat16));
                st.push_back(Array(sb.data(), {heads, head_dim, head_dim}, mx::float32));
            }
            std::array<const Array*, 4> cq_ptrs = {&cq[0], &cq[1], &cq[2], &cq[0]};
            std::array<const Array*, 4> ck_ptrs = {&ck[0], &ck[1], &ck[2], &ck[0]};
            std::array<const Array*, 4> cv_ptrs = {&cv[0], &cv[1], &cv[2], &cv[0]};
            std::array<const Array*, 4> st_ptrs = {&st[0], &st[1], &st[2], &st[0]};

            KdaCohortCommitResult coh = vf_bailing_kda_cohort_commit_metal(
                q_raw, k_raw, v_raw, f_raw, b_raw, cq_ptrs, ck_ptrs, cv_ptrs,
                w_k, w_v, a_log, dt_bias, st_ptrs, kept,
                width, lane_offsets, heads, head_dim, eps, lb);

            std::vector<Array> eval_all = {mx::contiguous(coh.next_conv)};
            for (int w = 0; w < width; ++w) {
                const int kw = kept[static_cast<size_t>(w)];
                eval_all.push_back(mx::contiguous(coh.state_out[static_cast<size_t>(w)]));
                if (kw == 0) {
                    eval_all.push_back(mx::contiguous(st[static_cast<size_t>(w)]));
                    eval_all.push_back(mx::contiguous(cq[static_cast<size_t>(w)]));
                    eval_all.push_back(mx::contiguous(ck[static_cast<size_t>(w)]));
                    eval_all.push_back(mx::contiguous(cv[static_cast<size_t>(w)]));
                } else {
                    const int s0 = lane_offsets[static_cast<size_t>(w)];
                    const int s1 = s0 + kw;
                    KdaFusedResult r = vf_bailing_kda_prework_recurrence_stock_metal(
                        mx::slice(q_raw, {s0, 0}, {s1, proj_dim}),
                        mx::slice(k_raw, {s0, 0}, {s1, proj_dim}),
                        mx::slice(v_raw, {s0, 0}, {s1, proj_dim}),
                        mx::slice(f_raw, {s0, 0}, {s1, proj_dim}),
                        mx::slice(b_raw, {s0, 0}, {s1, heads}),
                        cq[static_cast<size_t>(w)], ck[static_cast<size_t>(w)], cv[static_cast<size_t>(w)],
                        w_q, w_k, w_v, a_log, dt_bias, st[static_cast<size_t>(w)],
                        heads, head_dim, q_scale, eps, lb, true, true, false);
                    eval_all.push_back(mx::contiguous(r.state_out));
                    eval_all.push_back(mx::contiguous(r.next_cq));
                    eval_all.push_back(mx::contiguous(r.next_ck));
                    eval_all.push_back(mx::contiguous(r.next_cv));
                }
            }
            mx::eval(eval_all);

            const Array& nc = eval_all[0];
            const size_t row_bytes = size_t(3) * static_cast<size_t>(proj_dim) * sizeof(uint16_t);
            const auto* nc_bytes = static_cast<const uint8_t*>(nc.data<void>());
            bool match = (nc.nbytes() == static_cast<size_t>(width) * 3 * row_bytes);
            for (int w = 0; w < width && match; ++w) {
                const size_t base = 1 + static_cast<size_t>(w) * 5;
                const Array& sp = eval_all[base];
                const Array& sr = eval_all[base + 1];
                const Array& cqr = eval_all[base + 2];
                const Array& ckr = eval_all[base + 3];
                const Array& cvr = eval_all[base + 4];
                match = sp.nbytes() == sr.nbytes() &&
                        cqr.nbytes() == row_bytes &&
                        ckr.nbytes() == row_bytes &&
                        cvr.nbytes() == row_bytes &&
                        std::memcmp(sp.data<void>(), sr.data<void>(), sp.nbytes()) == 0 &&
                        std::memcmp(nc_bytes + static_cast<size_t>(w * 3) * row_bytes, cqr.data<void>(), row_bytes) == 0 &&
                        std::memcmp(nc_bytes + static_cast<size_t>(w * 3 + 1) * row_bytes, ckr.data<void>(), row_bytes) == 0 &&
                        std::memcmp(nc_bytes + static_cast<size_t>(w * 3 + 2) * row_bytes, cvr.data<void>(), row_bytes) == 0;
            }
            if (!match) {
                std::fprintf(stderr,
                             "vesperforge: bailing KDA cohort commit disabled: parity mismatch, falling back to per-lane\n");
            }
            return match;
        } catch (const std::exception& e) {
            std::fprintf(stderr,
                         "vesperforge: bailing KDA cohort commit disabled: %s, falling back to per-lane\n",
                         e.what());
            return false;
        } catch (...) {
            std::fprintf(stderr,
                         "vesperforge: bailing KDA cohort commit disabled: unknown error, falling back to per-lane\n");
            return false;
        }
    };

    static std::once_flag flag;
    static bool ok = false;
    std::call_once(flag, [&] { ok = run_probe(); });
    return ok;
}

// Runtime parity and pipeline launchability probe for single-pass W=1..4 prefill KDA cohort kernel
// against per-lane prework_qkd + percore_v_gated, keeping dispatch counters untouched.
inline bool kda_prefill_fused_cohort_probe_once() {
    auto run_probe = []() -> bool {
        const uint64_t saved_pfc = kda_prefill_fused_cohort_dispatch_counter().load(std::memory_order_relaxed);
        const uint64_t saved_qkd = kda_qkd_vfuse_dispatch_counter();
        const uint64_t saved_epi = kda_percore_v_epilogue_dispatch_counter();
        const uint64_t saved_stock = kda_stock_fused_dispatch_counter();
        struct CounterRestore {
            uint64_t pfc;
            uint64_t qkd;
            uint64_t epi;
            uint64_t stock;
            ~CounterRestore() {
                kda_prefill_fused_cohort_dispatch_counter().store(pfc, std::memory_order_relaxed);
                kda_qkd_vfuse_dispatch_counter() = qkd;
                kda_percore_v_epilogue_dispatch_counter() = epi;
                kda_stock_fused_dispatch_counter() = stock;
            }
        } restore{saved_pfc, saved_qkd, saved_epi, saved_stock};

        try {
            constexpr int width = 2;
            const std::array<int, 5> lane_offsets = {0, 17, 81, 0, 0};
            constexpr int heads = 4;
            constexpr int head_dim = 128;
            const int proj_dim = heads * head_dim;
            const int total_t = lane_offsets[width];
            const float q_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
            constexpr float eps = 1e-6f;
            constexpr float lb = -5.0f;
            const size_t tp = static_cast<size_t>(total_t) * static_cast<size_t>(proj_dim);
            const size_t th = static_cast<size_t>(total_t) * static_cast<size_t>(heads);
            const size_t cp = size_t(3) * static_cast<size_t>(proj_dim);
            const size_t wp = static_cast<size_t>(proj_dim) * size_t(4);
            const size_t hdd = static_cast<size_t>(heads) * head_dim * head_dim;

            std::vector<float> q_b(tp), k_b(tp), v_b(tp), f_b(tp), g_b(tp), b_b(th);
            std::vector<float> wq_b(wp), wk_b(wp), wv_b(wp);
            std::vector<float> al_b(static_cast<size_t>(heads)), dt_b(static_cast<size_t>(proj_dim));
            std::vector<float> on_b(static_cast<size_t>(head_dim));
            uint64_t rng = 0x517CC1B727220A95ULL;
            auto next_unit = [&]() -> float {
                rng ^= rng >> 12;
                rng ^= rng << 25;
                rng ^= rng >> 27;
                const uint32_t bits = static_cast<uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 40);
                return static_cast<float>(bits) * (1.0f / 16777216.0f);
            };
            for (size_t i = 0; i < tp; ++i) {
                q_b[i] = (next_unit() - 0.5f) * 0.5f;
                k_b[i] = (next_unit() - 0.5f) * 0.5f;
                v_b[i] = (next_unit() - 0.5f) * 0.5f;
                f_b[i] = (next_unit() - 0.5f) * 1.0f;
                g_b[i] = (next_unit() - 0.5f) * 1.0f;
            }
            for (size_t i = 0; i < th; ++i) b_b[i] = (next_unit() - 0.5f) * 1.0f;
            for (size_t i = 0; i < wp; ++i) {
                wq_b[i] = (next_unit() - 0.5f) * 0.5f;
                wk_b[i] = (next_unit() - 0.5f) * 0.5f;
                wv_b[i] = (next_unit() - 0.5f) * 0.5f;
            }
            for (size_t i = 0; i < static_cast<size_t>(heads); ++i) al_b[i] = (next_unit() - 0.5f) * 1.0f;
            for (size_t i = 0; i < static_cast<size_t>(proj_dim); ++i) dt_b[i] = (next_unit() - 0.5f) * 1.0f;
            for (size_t i = 0; i < static_cast<size_t>(head_dim); ++i) on_b[i] = 0.5f + next_unit();

            Array q_raw = mx::astype(Array(q_b.data(), {total_t, proj_dim}, mx::float32), mx::bfloat16);
            Array k_raw = mx::astype(Array(k_b.data(), {total_t, proj_dim}, mx::float32), mx::bfloat16);
            Array v_raw = mx::astype(Array(v_b.data(), {total_t, proj_dim}, mx::float32), mx::bfloat16);
            Array f_raw = mx::astype(Array(f_b.data(), {total_t, proj_dim}, mx::float32), mx::bfloat16);
            Array g_raw = mx::astype(Array(g_b.data(), {total_t, proj_dim}, mx::float32), mx::bfloat16);
            Array b_raw = mx::astype(Array(b_b.data(), {total_t, heads}, mx::float32), mx::bfloat16);
            Array w_q = mx::astype(Array(wq_b.data(), {proj_dim, 4}, mx::float32), mx::bfloat16);
            Array w_k = mx::astype(Array(wk_b.data(), {proj_dim, 4}, mx::float32), mx::bfloat16);
            Array w_v = mx::astype(Array(wv_b.data(), {proj_dim, 4}, mx::float32), mx::bfloat16);
            Array a_log(al_b.data(), {heads}, mx::float32);
            Array dt_bias(dt_b.data(), {proj_dim}, mx::float32);
            Array o_norm = mx::astype(Array(on_b.data(), {head_dim}, mx::float32), mx::bfloat16);

            std::vector<Array> cq, ck, cv, st, conv_parts;
            for (int w = 0; w < width; ++w) {
                std::vector<float> cqb(cp), ckb(cp), cvb(cp), sb(hdd);
                for (size_t i = 0; i < cp; ++i) {
                    cqb[i] = (next_unit() - 0.5f) * 0.5f;
                    ckb[i] = (next_unit() - 0.5f) * 0.5f;
                    cvb[i] = (next_unit() - 0.5f) * 0.5f;
                }
                for (size_t i = 0; i < hdd; ++i) sb[i] = (next_unit() - 0.5f) * 0.2f;
                cq.push_back(mx::astype(Array(cqb.data(), {3, proj_dim}, mx::float32), mx::bfloat16));
                ck.push_back(mx::astype(Array(ckb.data(), {3, proj_dim}, mx::float32), mx::bfloat16));
                cv.push_back(mx::astype(Array(cvb.data(), {3, proj_dim}, mx::float32), mx::bfloat16));
                st.push_back(Array(sb.data(), {heads, head_dim, head_dim}, mx::float32));
                conv_parts.push_back(cq.back());
                conv_parts.push_back(ck.back());
                conv_parts.push_back(cv.back());
            }
            Array conv_all = mx::concatenate(conv_parts, 0);
            std::array<const Array*, 4> st_ptrs = {&st[0], &st[1], nullptr, nullptr};

            KdaCohortGatedResult coh = vf_bailing_kda_percore_fused_cohort_metal(
                q_raw, k_raw, v_raw, f_raw, b_raw, g_raw, conv_all,
                w_q, w_k, w_v, a_log, dt_bias, o_norm, st_ptrs,
                width, lane_offsets, heads, head_dim, q_scale, eps, lb, true, true);

            std::vector<Array> ref_g;
            std::vector<KdaPreworkQkdResult> ref_qkd;
            std::vector<KdaPercoreVGatedResult> ref_vr;
            for (int w = 0; w < width; ++w) {
                const int s0 = lane_offsets[static_cast<size_t>(w)];
                const int s1 = lane_offsets[static_cast<size_t>(w + 1)];
                KdaPreworkQkdResult pqkd = vf_bailing_kda_prework_qkd_metal(
                    mx::slice(q_raw, {s0, 0}, {s1, proj_dim}),
                    mx::slice(k_raw, {s0, 0}, {s1, proj_dim}),
                    mx::slice(f_raw, {s0, 0}, {s1, proj_dim}),
                    mx::slice(b_raw, {s0, 0}, {s1, heads}),
                    cq[static_cast<size_t>(w)], ck[static_cast<size_t>(w)],
                    w_q, w_k, a_log, dt_bias, heads, head_dim, q_scale, eps, lb, true);
                KdaPercoreVGatedResult vr = vf_bailing_kda_recurrence_percore_v_gated_metal(
                    pqkd.q_h, pqkd.k_h, pqkd.decay, pqkd.beta,
                    mx::slice(v_raw, {s0, 0}, {s1, proj_dim}),
                    cv[static_cast<size_t>(w)], w_v,
                    mx::slice(g_raw, {s0, 0}, {s1, proj_dim}),
                    o_norm, st[static_cast<size_t>(w)], eps, true, true);
                ref_g.push_back(vr.gated);
                ref_qkd.push_back(std::move(pqkd));
                ref_vr.push_back(std::move(vr));
            }
            Array gp = mx::contiguous(coh.gated);
            Array gref = mx::contiguous(mx::concatenate(ref_g, 0));
            Array nc = mx::contiguous(coh.next_conv);
            std::vector<Array> eval_all = {gp, gref, nc};
            for (int w = 0; w < width; ++w) {
                eval_all.push_back(mx::contiguous(coh.state_out[static_cast<size_t>(w)]));
                eval_all.push_back(mx::contiguous(ref_vr[static_cast<size_t>(w)].state_out));
                eval_all.push_back(mx::contiguous(ref_qkd[static_cast<size_t>(w)].next_cq));
                eval_all.push_back(mx::contiguous(ref_qkd[static_cast<size_t>(w)].next_ck));
                eval_all.push_back(mx::contiguous(ref_vr[static_cast<size_t>(w)].next_cv));
            }
            mx::eval(eval_all);

            bool match = gp.nbytes() == gref.nbytes() &&
                         std::memcmp(gp.data<void>(), gref.data<void>(), gp.nbytes()) == 0;
            const size_t row_bytes = size_t(3) * static_cast<size_t>(proj_dim) * sizeof(uint16_t);
            const auto* nc_bytes = static_cast<const uint8_t*>(nc.data<void>());
            match = match && nc.nbytes() == static_cast<size_t>(width) * 3 * row_bytes;
            for (int w = 0; w < width && match; ++w) {
                const size_t base = 3 + static_cast<size_t>(w) * 5;
                const Array& sp = eval_all[base];
                const Array& sr = eval_all[base + 1];
                const Array& cqr = eval_all[base + 2];
                const Array& ckr = eval_all[base + 3];
                const Array& cvr = eval_all[base + 4];
                match = sp.nbytes() == sr.nbytes() &&
                        cqr.nbytes() == row_bytes &&
                        ckr.nbytes() == row_bytes &&
                        cvr.nbytes() == row_bytes &&
                        std::memcmp(sp.data<void>(), sr.data<void>(), sp.nbytes()) == 0 &&
                        std::memcmp(nc_bytes + static_cast<size_t>(w * 3) * row_bytes, cqr.data<void>(), row_bytes) == 0 &&
                        std::memcmp(nc_bytes + static_cast<size_t>(w * 3 + 1) * row_bytes, ckr.data<void>(), row_bytes) == 0 &&
                        std::memcmp(nc_bytes + static_cast<size_t>(w * 3 + 2) * row_bytes, cvr.data<void>(), row_bytes) == 0;
            }
            if (!match) {
                std::fprintf(stderr,
                             "vesperforge: bailing KDA prefill fused cohort disabled: parity mismatch, falling back to two-kernel path\n");
            }
            return match;
        } catch (const std::exception& e) {
            std::fprintf(stderr,
                         "vesperforge: bailing KDA prefill fused cohort disabled: %s, falling back to two-kernel path\n",
                         e.what());
            return false;
        } catch (...) {
            std::fprintf(stderr,
                         "vesperforge: bailing KDA prefill fused cohort disabled: unknown error, falling back to two-kernel path\n");
            return false;
        }
    };

    static std::once_flag flag;
    static bool ok = false;
    std::call_once(flag, [&] { ok = run_probe(); });
    return ok;
}

// Returns true when single-pass W=1..4 prefill KDA cohort fusion is eligible on GPU.
inline bool kda_prefill_fused_cohort_eligible(int width, int max_len, int num_heads, int head_dim) {
    return width >= 1 && width <= 4 &&
           max_len >= 64 &&
           head_dim == 128 &&
           num_heads * width >= 64 &&
           mx::default_device() == mx::Device::gpu &&
           kda_fused_env_enabled() &&
           kda_percore_env_enabled() &&
           kda_fused_epilogue_env_enabled() &&
           kda_prefill_fused_cohort_env_enabled() &&
           kda_prefill_fused_cohort_probe_once();
}

// Unified GPU KDA prework + recurrence + output gate entrypoint with 0-ULP parity.
// For D=128, H>=64, T>=64 (CB==128), fuses output_gate directly inside percore_v_gated_metal
// to eliminate [T, H, 128] FP32 DRAM materialization and the separate output_gate launch.
inline KdaFusedGatedResult vf_bailing_kda_fused_gated_metal(
    const Array& q_raw, const Array& k_raw, const Array& v_raw,
    const Array& f_raw, const Array& b_raw, const Array& g_raw,
    const Array& conv_q, const Array& conv_k, const Array& conv_v,
    const Array& w_q, const Array& w_k, const Array& w_v,
    const Array& a_log, const Array& dt_bias, const Array& o_norm,
    const Array& state_in,
    int num_heads, int head_dim, float q_scale, float eps, float lower_bound,
    bool write_conv_state = true, bool write_state = true, bool write_y = true) {
    validate_kda_fused_inputs(
        q_raw, k_raw, v_raw, f_raw, b_raw,
        conv_q, conv_k, conv_v, w_q, w_k, w_v,
        a_log, dt_bias, state_in, num_heads, head_dim);
    validate_kda_float_dtype(g_raw, "g_raw");
    validate_kda_float_dtype(o_norm, "o_norm");
    const int seq_len = q_raw.shape(0);
    const int proj_dim = num_heads * head_dim;
    if (g_raw.ndim() != 2 || g_raw.shape(0) != seq_len || g_raw.shape(1) != proj_dim) {
        throw std::invalid_argument("bailing KDA g_raw shape mismatch");
    }
    if (o_norm.ndim() != 1 || o_norm.shape(0) != head_dim) {
        throw std::invalid_argument("bailing KDA o_norm shape mismatch");
    }

    if (seq_len == 0) {
        auto to_bf16 = [](const Array& a) {
            return a.dtype() == mx::bfloat16 ? a : mx::astype(a, mx::bfloat16);
        };
        auto to_f32 = [](const Array& a) {
            return a.dtype() == mx::float32 ? a : mx::astype(a, mx::float32);
        };
        return {
            write_y ? mx::zeros({0, proj_dim}, mx::bfloat16) : Array(0.0f),
            write_state ? to_f32(state_in) : Array(0.0f),
            write_conv_state ? to_bf16(conv_q) : Array(0.0f),
            write_conv_state ? to_bf16(conv_k) : Array(0.0f),
            write_conv_state ? to_bf16(conv_v) : Array(0.0f),
        };
    }

    if (write_y && head_dim == 128 && num_heads >= 64 && seq_len >= 64 &&
        mx::default_device() == mx::Device::gpu &&
        kda_fused_env_enabled() && kda_percore_env_enabled() &&
        kda_fused_epilogue_env_enabled()) {
        if (kda_prefill_fused_cohort_eligible(1, seq_len, num_heads, head_dim)) {
            Array conv_all = mx::concatenate({conv_q, conv_k, conv_v}, 0);
            const std::array<const Array*, 4> st_ptrs = {&state_in, nullptr, nullptr, nullptr};
            const std::array<int, 5> lane_offsets = {0, seq_len, 0, 0, 0};
            KdaCohortGatedResult coh = vf_bailing_kda_percore_fused_cohort_metal(
                q_raw, k_raw, v_raw, f_raw, b_raw, g_raw, conv_all,
                w_q, w_k, w_v, a_log, dt_bias, o_norm, st_ptrs,
                1, lane_offsets, num_heads, head_dim, q_scale, eps, lower_bound,
                write_conv_state, write_state);
            return {
                coh.gated,
                coh.state_out[0],
                write_conv_state ? mx::slice(coh.next_conv, {0, 0}, {3, proj_dim}) : Array(0.0f),
                write_conv_state ? mx::slice(coh.next_conv, {3, 0}, {6, proj_dim}) : Array(0.0f),
                write_conv_state ? mx::slice(coh.next_conv, {6, 0}, {9, proj_dim}) : Array(0.0f),
            };
        }
        if (kda_qkd_vfuse_epilogue_probe_once()) {
            KdaPreworkQkdResult pqkd = vf_bailing_kda_prework_qkd_metal(
                q_raw, k_raw, f_raw, b_raw,
                conv_q, conv_k, w_q, w_k,
                a_log, dt_bias, num_heads, head_dim, q_scale, eps, lower_bound,
                write_conv_state);
            KdaPercoreVGatedResult vr = vf_bailing_kda_recurrence_percore_v_gated_metal(
                pqkd.q_h, pqkd.k_h, pqkd.decay, pqkd.beta,
                v_raw, conv_v, w_v, g_raw, o_norm, state_in, eps,
                write_conv_state, write_state);
            return {vr.gated, vr.state_out, pqkd.next_cq, pqkd.next_ck, vr.next_cv};
        }
    }

    KdaFusedResult fus = vf_bailing_kda_fused_metal(
        q_raw, k_raw, v_raw, f_raw, b_raw,
        conv_q, conv_k, conv_v, w_q, w_k, w_v,
        a_log, dt_bias, state_in,
        num_heads, head_dim, q_scale, eps, lower_bound,
        write_conv_state, write_state, write_y);
    Array gated = write_y
        ? vf_bailing_kda_output_gate_metal(fus.o_f32, g_raw, o_norm, num_heads, head_dim, eps)
        : Array(0.0f);
    return {gated, fus.state_out, fus.next_cq, fus.next_ck, fus.next_cv};
}

// Returns true when W=2..4 equal-length KDA cohort batching is eligible on GPU.
inline bool kda_cohort_eligible(int width, int t_lane, int head_dim) {
    return width >= 2 && width <= 4 &&
           t_lane >= 1 && t_lane < 64 &&
           head_dim == 128 &&
           mx::default_device() == mx::Device::gpu &&
           kda_fused_env_enabled() &&
           kda_cohort_env_enabled() &&
           kda_cohort_probe_once();
}

// Returns true when W=2..4 batched KDA rs_replay commit is eligible on GPU.
inline bool kda_cohort_commit_eligible(int width, int t0, int head_dim) {
    return width >= 2 && width <= 4 &&
           t0 >= 1 && t0 < 64 &&
           head_dim == 128 &&
           mx::default_device() == mx::Device::gpu &&
           kda_fused_env_enabled() &&
           kda_cohort_env_enabled() &&
           kda_cohort_commit_env_enabled() &&
           kda_cohort_commit_probe_once();
}

// Commits an unsplit W=2..4 KdaCohortReplayRecord across lanes in one Metal launch,
// updating per-lane conv and recurrent states in place for each lane's kept_steps[w].
inline void vf_bailing_kda_cohort_commit_lanes(
    const KdaCohortReplayRecord& rec,
    const KdaLayerWeights& weights,
    const std::array<KdaLayerState*, 4>& states,
    const std::array<int, 4>& kept_steps,
    const BailingV3Config& config,
    std::vector<Array>* pending = nullptr) {
    const int width = rec.width;
    const std::array<int, 5> lane_offsets = rec.resolved_offsets();
    if (width < 2 || width > 4 || lane_offsets[0] != 0) {
        throw std::invalid_argument("bailing KDA cohort commit_lanes requires width in 2..4 and valid lane_offsets");
    }
    const int num_heads = config.num_heads;
    const int head_dim = config.head_dim;
    if (num_heads <= 0 || head_dim != 128) {
        throw std::invalid_argument("bailing KDA cohort commit_lanes requires num_heads > 0 and head_dim == 128");
    }
    if (static_cast<int64_t>(num_heads) * static_cast<int64_t>(head_dim) >
        static_cast<int64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("bailing KDA cohort commit_lanes num_heads * head_dim overflows int");
    }
    const int proj_dim = num_heads * head_dim;

    bool any_kept = false;
    std::array<const Array*, 4> cq_ptrs = {nullptr, nullptr, nullptr, nullptr};
    std::array<const Array*, 4> ck_ptrs = {nullptr, nullptr, nullptr, nullptr};
    std::array<const Array*, 4> cv_ptrs = {nullptr, nullptr, nullptr, nullptr};
    std::array<const Array*, 4> st_ptrs = {nullptr, nullptr, nullptr, nullptr};
    for (int w = 0; w < width; ++w) {
        const auto* st = states[static_cast<size_t>(w)];
        if (st == nullptr) {
            throw std::invalid_argument("bailing KDA cohort commit_lanes null lane state pointer");
        }
        const int lane_len = lane_offsets[static_cast<size_t>(w + 1)] - lane_offsets[static_cast<size_t>(w)];
        if (lane_len <= 0) {
            throw std::invalid_argument("bailing KDA cohort commit_lanes requires positive per-lane lengths");
        }
        if (kept_steps[static_cast<size_t>(w)] < 0 || kept_steps[static_cast<size_t>(w)] > lane_len) {
            throw std::invalid_argument("bailing KDA cohort commit_lanes kept_steps out of range");
        }
        if (kept_steps[static_cast<size_t>(w)] > 0) {
            any_kept = true;
        }
        if (st->conv_q.ndim() != 2 || st->conv_q.shape(0) != 3 || st->conv_q.shape(1) != proj_dim ||
            st->conv_k.ndim() != 2 || st->conv_k.shape(0) != 3 || st->conv_k.shape(1) != proj_dim ||
            st->conv_v.ndim() != 2 || st->conv_v.shape(0) != 3 || st->conv_v.shape(1) != proj_dim ||
            st->recurrent.ndim() != 3 || st->recurrent.shape(0) != num_heads ||
            st->recurrent.shape(1) != head_dim || st->recurrent.shape(2) != head_dim) {
            throw std::invalid_argument("bailing KDA cohort commit_lanes lane state shape mismatch");
        }
        cq_ptrs[static_cast<size_t>(w)] = &st->conv_q;
        ck_ptrs[static_cast<size_t>(w)] = &st->conv_k;
        cv_ptrs[static_cast<size_t>(w)] = &st->conv_v;
        st_ptrs[static_cast<size_t>(w)] = &st->recurrent;
    }
    if (!any_kept) {
        return;
    }

    KdaCohortCommitResult coh = vf_bailing_kda_cohort_commit_metal(
        rec.q_raw, rec.k_raw, rec.v_raw, rec.f_raw, rec.b_raw,
        cq_ptrs, ck_ptrs, cv_ptrs,
        weights.k_conv1d, weights.v_conv1d,
        weights.a_log, weights.dt_bias, st_ptrs, kept_steps,
        width, lane_offsets, num_heads, head_dim,
        config.rms_norm_eps, config.kda_lower_bound);

    for (int w = 0; w < width; ++w) {
        auto* st = states[static_cast<size_t>(w)];
        if (kept_steps[static_cast<size_t>(w)] > 0) {
            const int base = w * 9;
            st->conv_q = mx::slice(coh.next_conv, {base, 0}, {base + 3, proj_dim});
            st->conv_k = mx::slice(coh.next_conv, {base + 3, 0}, {base + 6, proj_dim});
            st->conv_v = mx::slice(coh.next_conv, {base + 6, 0}, {base + 9, proj_dim});
            st->recurrent = coh.state_out[static_cast<size_t>(w)];
        }
        if (pending) {
            st->collect_roots(*pending);
        }
    }
}

// Runs the W=2..4 equal or ragged cohort KDA kernel across lanes, updating per-lane states in place
// when write_conv_state/write_state are true, and returns concatenated BF16 gated [total_t, H*D].
inline Array vf_bailing_kda_cohort_apply_lanes(
    const Array& q_raw, const Array& k_raw, const Array& v_raw,
    const Array& f_raw, const Array& b_raw, const Array& g_raw,
    const KdaLayerWeights& weights,
    const std::array<KdaLayerState*, 4>& states,
    int width, const std::array<int, 5>& lane_offsets, const BailingV3Config& config,
    bool write_conv_state, bool write_state,
    std::vector<Array>* pending = nullptr) {
    if (width < 2 || width > 4 || lane_offsets[0] != 0) {
        throw std::invalid_argument("bailing KDA cohort apply_lanes requires width in 2..4 and valid lane_offsets");
    }
    for (int w = 0; w < width; ++w) {
        if (lane_offsets[static_cast<size_t>(w + 1)] - lane_offsets[static_cast<size_t>(w)] <= 0) {
            throw std::invalid_argument("bailing KDA cohort apply_lanes requires positive per-lane lengths");
        }
    }
    const int num_heads = config.num_heads;
    const int head_dim = config.head_dim;
    if (num_heads <= 0 || head_dim != 128) {
        throw std::invalid_argument("bailing KDA cohort apply_lanes requires num_heads > 0 and head_dim == 128");
    }
    if (static_cast<int64_t>(num_heads) * static_cast<int64_t>(head_dim) >
        static_cast<int64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("bailing KDA cohort apply_lanes num_heads * head_dim overflows int");
    }
    const int proj_dim = num_heads * head_dim;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    std::vector<Array> conv_parts;
    conv_parts.reserve(static_cast<size_t>(width) * 3);
    std::array<const Array*, 4> st_ptrs = {nullptr, nullptr, nullptr, nullptr};
    for (int w = 0; w < width; ++w) {
        const auto* st = states[static_cast<size_t>(w)];
        if (st == nullptr) {
            throw std::invalid_argument("bailing KDA cohort apply_lanes null lane state pointer");
        }
        if (st->conv_q.ndim() != 2 || st->conv_q.shape(0) != 3 || st->conv_q.shape(1) != proj_dim ||
            st->conv_k.ndim() != 2 || st->conv_k.shape(0) != 3 || st->conv_k.shape(1) != proj_dim ||
            st->conv_v.ndim() != 2 || st->conv_v.shape(0) != 3 || st->conv_v.shape(1) != proj_dim ||
            st->recurrent.ndim() != 3 || st->recurrent.shape(0) != num_heads ||
            st->recurrent.shape(1) != head_dim || st->recurrent.shape(2) != head_dim) {
            throw std::invalid_argument("bailing KDA cohort apply_lanes lane state shape mismatch");
        }
        conv_parts.push_back(st->conv_q);
        conv_parts.push_back(st->conv_k);
        conv_parts.push_back(st->conv_v);
        st_ptrs[static_cast<size_t>(w)] = &st->recurrent;
    }
    Array conv_all = mx::concatenate(conv_parts, 0);

    KdaCohortGatedResult coh = vf_bailing_kda_cohort_gated_metal(
        q_raw, k_raw, v_raw, f_raw, b_raw, g_raw, conv_all,
        weights.q_conv1d, weights.k_conv1d, weights.v_conv1d,
        weights.a_log, weights.dt_bias, weights.o_norm, st_ptrs,
        width, lane_offsets, num_heads, head_dim, q_scale,
        config.rms_norm_eps, config.kda_lower_bound,
        write_conv_state, write_state);

    if (write_conv_state || write_state) {
        for (int w = 0; w < width; ++w) {
            auto* st = states[static_cast<size_t>(w)];
            if (write_conv_state) {
                const int base = w * 9;
                st->conv_q = mx::slice(coh.next_conv, {base, 0}, {base + 3, proj_dim});
                st->conv_k = mx::slice(coh.next_conv, {base + 3, 0}, {base + 6, proj_dim});
                st->conv_v = mx::slice(coh.next_conv, {base + 6, 0}, {base + 9, proj_dim});
            }
            if (write_state) {
                st->recurrent = coh.state_out[static_cast<size_t>(w)];
            }
            if (pending) {
                st->collect_roots(*pending);
            }
        }
    }
    return coh.gated;
}

inline Array vf_bailing_kda_cohort_apply_lanes(
    const Array& q_raw, const Array& k_raw, const Array& v_raw,
    const Array& f_raw, const Array& b_raw, const Array& g_raw,
    const KdaLayerWeights& weights,
    const std::array<KdaLayerState*, 4>& states,
    int width, int t_lane, const BailingV3Config& config,
    bool write_conv_state, bool write_state,
    std::vector<Array>* pending = nullptr) {
    if (width < 2 || width > 4 || t_lane <= 0) {
        throw std::invalid_argument("bailing KDA cohort apply_lanes requires width in 2..4 and t_lane > 0");
    }
    if (static_cast<int64_t>(width) * static_cast<int64_t>(t_lane) >
        static_cast<int64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("bailing KDA cohort apply_lanes dimensions overflow int");
    }
    std::array<int, 5> lane_offsets = {0, 0, 0, 0, 0};
    for (int w = 1; w <= width; ++w) {
        lane_offsets[static_cast<size_t>(w)] = w * t_lane;
    }
    return vf_bailing_kda_cohort_apply_lanes(
        q_raw, k_raw, v_raw, f_raw, b_raw, g_raw,
        weights, states, width, lane_offsets, config,
        write_conv_state, write_state, pending);
}

// Runs the single-pass W=1..4 prefill KDA cohort kernel across lanes, updating per-lane states
// in place when write_conv_state/write_state are true, and returns concatenated BF16 gated [total_t, H*D].
inline Array vf_bailing_kda_prefill_cohort_apply_lanes(
    const Array& q_raw, const Array& k_raw, const Array& v_raw,
    const Array& f_raw, const Array& b_raw, const Array& g_raw,
    const KdaLayerWeights& weights,
    const std::array<KdaLayerState*, 4>& states,
    int width, const std::array<int, 5>& lane_offsets, const BailingV3Config& config,
    bool write_conv_state, bool write_state,
    std::vector<Array>* pending = nullptr) {
    if (width < 1 || width > 4 || lane_offsets[0] != 0) {
        throw std::invalid_argument("bailing KDA prefill cohort apply_lanes requires width in 1..4 and valid lane_offsets");
    }
    for (int w = 0; w < width; ++w) {
        if (lane_offsets[static_cast<size_t>(w + 1)] - lane_offsets[static_cast<size_t>(w)] <= 0) {
            throw std::invalid_argument("bailing KDA prefill cohort apply_lanes requires positive per-lane lengths");
        }
    }
    const int num_heads = config.num_heads;
    const int head_dim = config.head_dim;
    if (num_heads <= 0 || head_dim != 128) {
        throw std::invalid_argument("bailing KDA prefill cohort apply_lanes requires num_heads > 0 and head_dim == 128");
    }
    if (static_cast<int64_t>(num_heads) * static_cast<int64_t>(head_dim) >
        static_cast<int64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("bailing KDA prefill cohort apply_lanes num_heads * head_dim overflows int");
    }
    const int proj_dim = num_heads * head_dim;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    std::vector<Array> conv_parts;
    conv_parts.reserve(static_cast<size_t>(width) * 3);
    std::array<const Array*, 4> st_ptrs = {nullptr, nullptr, nullptr, nullptr};
    for (int w = 0; w < width; ++w) {
        const auto* st = states[static_cast<size_t>(w)];
        if (st == nullptr) {
            throw std::invalid_argument("bailing KDA prefill cohort apply_lanes null lane state pointer");
        }
        if (st->conv_q.ndim() != 2 || st->conv_q.shape(0) != 3 || st->conv_q.shape(1) != proj_dim ||
            st->conv_k.ndim() != 2 || st->conv_k.shape(0) != 3 || st->conv_k.shape(1) != proj_dim ||
            st->conv_v.ndim() != 2 || st->conv_v.shape(0) != 3 || st->conv_v.shape(1) != proj_dim ||
            st->recurrent.ndim() != 3 || st->recurrent.shape(0) != num_heads ||
            st->recurrent.shape(1) != head_dim || st->recurrent.shape(2) != head_dim) {
            throw std::invalid_argument("bailing KDA prefill cohort apply_lanes lane state shape mismatch");
        }
        conv_parts.push_back(st->conv_q);
        conv_parts.push_back(st->conv_k);
        conv_parts.push_back(st->conv_v);
        st_ptrs[static_cast<size_t>(w)] = &st->recurrent;
    }
    Array conv_all = mx::concatenate(conv_parts, 0);

    KdaCohortGatedResult coh = vf_bailing_kda_percore_fused_cohort_metal(
        q_raw, k_raw, v_raw, f_raw, b_raw, g_raw, conv_all,
        weights.q_conv1d, weights.k_conv1d, weights.v_conv1d,
        weights.a_log, weights.dt_bias, weights.o_norm, st_ptrs,
        width, lane_offsets, num_heads, head_dim, q_scale,
        config.rms_norm_eps, config.kda_lower_bound,
        write_conv_state, write_state);

    if (write_conv_state || write_state) {
        for (int w = 0; w < width; ++w) {
            auto* st = states[static_cast<size_t>(w)];
            if (write_conv_state) {
                const int base = w * 9;
                st->conv_q = mx::slice(coh.next_conv, {base, 0}, {base + 3, proj_dim});
                st->conv_k = mx::slice(coh.next_conv, {base + 3, 0}, {base + 6, proj_dim});
                st->conv_v = mx::slice(coh.next_conv, {base + 6, 0}, {base + 9, proj_dim});
            }
            if (write_state) {
                st->recurrent = coh.state_out[static_cast<size_t>(w)];
            }
            if (pending) {
                st->collect_roots(*pending);
            }
        }
    }
    return coh.gated;
}

// Unified GPU KDA prework + recurrence entrypoint with 0-ULP parity against the stock path.
// Routes D=128 prefill (T >= 64) to QKD prework + V-fused percore recurrence and D=128 decode/short
// sequences (T < 64) to single-launch fused prework + stock recurrence.
inline KdaFusedResult vf_bailing_kda_fused_metal(
    const Array& q_raw, const Array& k_raw, const Array& v_raw,
    const Array& f_raw, const Array& b_raw,
    const Array& conv_q, const Array& conv_k, const Array& conv_v,
    const Array& w_q, const Array& w_k, const Array& w_v,
    const Array& a_log, const Array& dt_bias,
    const Array& state_in,
    int num_heads, int head_dim, float q_scale, float eps, float lower_bound,
    bool write_conv_state = true, bool write_state = true, bool write_y = true) {
    validate_kda_fused_inputs(
        q_raw, k_raw, v_raw, f_raw, b_raw,
        conv_q, conv_k, conv_v, w_q, w_k, w_v,
        a_log, dt_bias, state_in, num_heads, head_dim);

    const int seq_len = q_raw.shape(0);
    if (seq_len == 0) {
        auto to_bf16 = [](const Array& a) {
            return a.dtype() == mx::bfloat16 ? a : mx::astype(a, mx::bfloat16);
        };
        auto to_f32 = [](const Array& a) {
            return a.dtype() == mx::float32 ? a : mx::astype(a, mx::float32);
        };
        return {
            write_y ? mx::zeros({0, num_heads, head_dim}, mx::float32) : Array(0.0f),
            write_state ? to_f32(state_in) : Array(0.0f),
            write_conv_state ? to_bf16(conv_q) : Array(0.0f),
            write_conv_state ? to_bf16(conv_k) : Array(0.0f),
            write_conv_state ? to_bf16(conv_v) : Array(0.0f),
        };
    }

    if (head_dim == 128 && mx::default_device() == mx::Device::gpu && kda_fused_env_enabled()) {
        if (seq_len >= 64 && kda_percore_env_enabled()) {
            const int cb = (num_heads >= 64) ? 128 : 32;
            if (kda_qkd_vfuse_probe_once(cb)) {
                KdaPreworkQkdResult pqkd = vf_bailing_kda_prework_qkd_metal(
                    q_raw, k_raw, f_raw, b_raw,
                    conv_q, conv_k, w_q, w_k,
                    a_log, dt_bias, num_heads, head_dim, q_scale, eps, lower_bound,
                    write_conv_state);
                KdaPercoreVResult vr = vf_bailing_kda_recurrence_percore_v_metal(
                    pqkd.q_h, pqkd.k_h, pqkd.decay, pqkd.beta,
                    v_raw, conv_v, w_v, state_in,
                    write_conv_state, write_state, write_y, cb);
                return {vr.o_f32, vr.state_out, pqkd.next_cq, pqkd.next_ck, vr.next_cv};
            }
        }
        return vf_bailing_kda_prework_recurrence_stock_metal(
            q_raw, k_raw, v_raw, f_raw, b_raw,
            conv_q, conv_k, conv_v, w_q, w_k, w_v,
            a_log, dt_bias, state_in,
            num_heads, head_dim, q_scale, eps, lower_bound,
            write_conv_state, write_state, write_y);
    }

    KdaPreworkResult pre = vf_bailing_kda_prework_metal(
        q_raw, k_raw, v_raw, f_raw, b_raw,
        conv_q, conv_k, conv_v, w_q, w_k, w_v,
        a_log, dt_bias, num_heads, head_dim, q_scale, eps, lower_bound, write_conv_state);
    auto [o_f32, next_rec] = vf_bailing_kda_recurrence_metal(
        pre.q_h, pre.k_h, pre.v_h, pre.g_log, pre.beta, state_in, write_state, write_y);
    return {o_f32, next_rec, pre.next_cq, pre.next_ck, pre.next_cv};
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
        bailing_sigmoid_source, true);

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

inline std::array<Array, 5> kda_project_inputs(const Array& x, const KdaLayerWeights& w,
                                               bool exact_lanes) {
    return project_fp8_parts(x, w.qkvfg_proj,
                             std::array{&w.q_proj, &w.k_proj, &w.v_proj, &w.f_proj, &w.g_proj},
                             exact_lanes);
}

// Forward pass for one KDA layer (updates state in place).
// Uses the fused prework-recurrence and output-gate Metal pipeline on GPU for supported head dimensions.
inline Array kda_layer_forward(const Array& x, const KdaLayerWeights& weights,
                               KdaLayerState& state, const BailingV3Config& config,
                               bool exact_lanes = true,
                               bool force_scalar = false) {
    const int num_heads = config.num_heads;
    const int head_dim = config.head_dim;
    const int k_conv = config.short_conv_kernel_size;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    auto [q_raw, k_raw, v_raw, f_raw, g_raw] = kda_project_inputs(x, weights, exact_lanes);
    Array b_raw = linear_project(x, weights.b_proj, exact_lanes);

    if (k_conv == 4 && kda_metal_dim_supported(head_dim)) {
        KdaFusedGatedResult fus = vf_bailing_kda_fused_gated_metal(
            q_raw, k_raw, v_raw, f_raw, b_raw, g_raw,
            state.conv_q, state.conv_k, state.conv_v,
            weights.q_conv1d, weights.k_conv1d, weights.v_conv1d,
            weights.a_log, weights.dt_bias, weights.o_norm, state.recurrent,
            num_heads, head_dim, q_scale, config.rms_norm_eps, config.kda_lower_bound,
            true, true, true);
        state.conv_q = fus.next_cq;
        state.conv_k = fus.next_ck;
        state.conv_v = fus.next_cv;
        state.recurrent = fus.state_out;
        return linear_project(fus.gated, weights.o_proj, exact_lanes);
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

    auto [q_raw, k_raw, v_raw, f_raw, g_raw] = kda_project_inputs(x, weights, true);
    KdaReplayRecord rec;
    rec.q_raw = std::move(q_raw);
    rec.k_raw = std::move(k_raw);
    rec.v_raw = std::move(v_raw);
    rec.f_raw = std::move(f_raw);
    rec.b_raw = linear_project(x, weights.b_proj, true);

    if (k_conv == 4 && kda_metal_dim_supported(head_dim)) {
        KdaFusedGatedResult fus = vf_bailing_kda_fused_gated_metal(
            rec.q_raw, rec.k_raw, rec.v_raw, rec.f_raw, rec.b_raw, g_raw,
            committed_state.conv_q, committed_state.conv_k, committed_state.conv_v,
            weights.q_conv1d, weights.k_conv1d, weights.v_conv1d,
            weights.a_log, weights.dt_bias, weights.o_norm, committed_state.recurrent,
            num_heads, head_dim, q_scale, config.rms_norm_eps, config.kda_lower_bound,
            false, false, true);
        Array out = linear_project(fus.gated, weights.o_proj, true);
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
        KdaFusedResult fus = vf_bailing_kda_fused_metal(
            q_sub, k_sub, v_sub, f_sub, b_sub,
            state.conv_q, state.conv_k, state.conv_v,
            weights.q_conv1d, weights.k_conv1d, weights.v_conv1d,
            weights.a_log, weights.dt_bias, state.recurrent,
            num_heads, head_dim, q_scale, config.rms_norm_eps, config.kda_lower_bound,
            true, true, false);
        state.conv_q = fus.next_cq;
        state.conv_k = fus.next_ck;
        state.conv_v = fus.next_cv;
        state.recurrent = fus.state_out;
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
