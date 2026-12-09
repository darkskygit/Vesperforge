#pragma once

// Kimi Delta Attention (KDA) for Ling-3.2:
// - Full-rank projections (no_kda_lora = true) + causal depthwise conv1d (K=4) + SiLU
// - Per-head L2 norm on q (scaled by 1/sqrt(d)) and k (unit norm)
// - Safe-Gate lower bound -5.0 with C=16 WY chunk recurrence (worst log decay -80 > -87.34)
// - Shared [head_dim] RMSNorm(eps=1e-6) * Sigmoid(g_proj) output gate
// - Zero-snapshot rs_replay multi-step verification and 0-ULP rollback

#include "bailing_quant.hpp"
#include "bailing_state.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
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

// Per-head L2 norm: q scaled by 1 / sqrt(head_dim), k unit norm.
inline Array kda_l2_norm(const Array& x, float scale, float eps) {
    Array xf = mx::astype(x, mx::float32);
    Array inv = mx::rsqrt(mx::sum(mx::square(xf), -1, true) + Array(eps));
    return xf * inv * Array(scale);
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

// Exact scalar step-by-step KDA recurrence in FP32.
// q, k, v, g_log: [T, H, d] FP32, beta: [T, H] FP32, state_in: [H, d, d] FP32.
// Returns {outputs [T, H, d] FP32, state_out [H, d, d] FP32}.
inline std::pair<Array, Array> kda_recurrence_scalar(const Array& q, const Array& k,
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

// C=16 WY chunked KDA recurrence in FP32.
// With kda_lower_bound = -5.0 and chunk_size <= 16, worst cumulative log decay is
// -80.0 > ln(FLT_MIN) = -87.34, so exp(G_t - G_s) never underflows in FP32.
inline std::pair<Array, Array> kda_recurrence_chunk_wy(const Array& q, const Array& k,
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

// Shared [head_dim] RMSNorm(eps=1e-6) * Sigmoid(g_proj) output gate.
inline Array kda_output_gate(const Array& o_f32, const Array& g_raw,
                             const Array& o_norm, int num_heads, int head_dim,
                             float eps) {
    const int seq_len = o_f32.shape(0);
    Array normed = rms_norm_f32(o_f32, o_norm, eps);
    Array g = mx::reshape(mx::astype(g_raw, mx::float32), {seq_len, num_heads, head_dim});
    Array gated = normed * mx::sigmoid(g);
    return mx::astype(mx::reshape(gated, {seq_len, num_heads * head_dim}), mx::bfloat16);
}

// Forward pass for one KDA layer (updates state in place).
// Uses C=16 WY chunk recurrence when seq_len > 1 and scalar step when seq_len == 1.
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
// Keeps the committed state untouched (zero T-way state snapshots) and returns
// the compact KdaReplayRecord needed for 0-ULP rs_replay commit/rollback.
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
