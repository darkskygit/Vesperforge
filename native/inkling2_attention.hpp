#pragma once

// Inkling-2 attention operators and Metal kernels:
// - Row-exact BF16 linear projection (0-ULP across W=1, W=4, verify, exact prefill)
// - Static SConv (lag = 3 - tap, divisor sqrt(5)) and Dynamic SConv (lag = tap, divisor 3)
// - L2-clip, unweighted value RMSNorm, and global log-scaling tau(p)
// - No-RoPE hidden-state-conditioned rel_logits + per-token sink attention
//   for 1040-slot SWA rings and 4096-row paged global KV pools (remote pages skip rel_logits)

#include "inkling2_attn_decode.hpp"
#include "inkling2_attn_prefill.hpp"
#include "inkling2_load.hpp"
#include "metal_kernel.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vf::inkling2 {

inline constexpr char kQuadHelperHeader[] = R"metal(
inline float4 read_quad(const device bfloat16_t* p) {
    return float4(float(p[0]), float(p[1]), float(p[2]), float(p[3]));
}
inline float4 read_quad(const device float* p) {
    return float4(p[0], p[1], p[2], p[3]);
}
inline float accumulate_quad(float acc, float4 a, float4 b) {
    return acc + dot(a, b);
}
)metal";

// The row loops of the dense projections, unrolled for one row count.
inline constexpr char kDenseRowsHeader[] = R"metal(
template <int ROWS, bool VECTOR, typename T, typename WT, typename OUT_T>
inline void dense_rows(const device T* x, const device WT* w_row, device OUT_T* y,
                       int n_out, int k_in, int row, int lid) {
    float acc[ROWS] = {};
    if constexpr (VECTOR) {
        for (int k = lid * 4; k < k_in; k += 128) {
            const float4 weight = read_quad(w_row + k);
            #pragma unroll
            for (int m = 0; m < ROWS; ++m) {
                acc[m] = accumulate_quad(acc[m], read_quad(x + size_t(m) * k_in + k), weight);
            }
        }
    } else {
        for (int k = lid; k < k_in; k += 32) {
            const float weight = float(w_row[k]);
            #pragma unroll
            for (int m = 0; m < ROWS; ++m) {
                acc[m] += float(x[size_t(m) * k_in + k]) * weight;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < ROWS; ++m) {
        const float total = simd_sum(acc[m]);
        if (lid == 0) {
            y[size_t(m) * n_out + row] = static_cast<OUT_T>(total);
        }
    }
}
)metal";

inline constexpr char kWideQuadHelperHeader[] = R"metal(
inline float4 read_quad_packed(const device bfloat16_t* p) {
    return float4(*(const device packed_bfloat4*)p);
}
inline float4 read_quad_packed(const device float* p) {
    return float4(*(const device packed_float4*)p);
}
inline float accumulate_quad(float acc, float4 a, float4 b) {
    return acc + dot(a, b);
}
)metal";

// One pipeline holds an unrolled body for each count and picks it from `count` at run time, so a
// batch that narrows needs no new pipeline. A loop bound read at run time takes up to three times
// as long as the unrolled bodies.
inline std::string select_unrolled(int first, int last, const std::string& function,
                                   const std::string& template_args, const std::string& args) {
    std::string select = "switch (count) {\n";
    for (int n = first; n <= last; ++n) {
        select += "case " + std::to_string(n) + ": " + function + "<" + std::to_string(n) + template_args +
                  ">(" + args + "); break;\n";
    }
    return select + "}\n";
}

inline thread_local uint64_t dense_linear_wide_calls = 0;

// Wide row-exact BF16/FP32 projection for 9 to 16 rows with two output rows per SIMD group.
// Each row count keeps its own pipeline, because one pipeline for all of them takes about a fifth
// more time at 15 and 16 rows. `prewarm_decode` compiles them at load.
inline Array dense_linear_exact_wide_metal(const Array& xc, const Array& wc,
                                           mx::Dtype out_dtype) {
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_dense_linear_exact_wide", {"x", "w", "dims"}, {"y"},
        R"metal(
        const int n_out = dims[0];
        const int k_in = dims[1];
        const int lid = int(thread_index_in_simdgroup);
        const int sg_id = int(simdgroup_index_in_threadgroup);
        const int row_base = (int(threadgroup_position_in_grid.y) * SG + sg_id) * RPS;
        if (row_base >= n_out) return;

        float acc[RPS][W_LANES];
        #pragma unroll
        for (int r = 0; r < RPS; ++r) {
            #pragma unroll
            for (int m = 0; m < W_LANES; ++m) {
                acc[r][m] = 0.0f;
            }
        }

        for (int k = lid * 4; k < k_in; k += 128) {
            float4 wq[RPS];
            #pragma unroll
            for (int r = 0; r < RPS; ++r) {
                const int row = row_base + r;
                wq[r] = (row < n_out) ? read_quad_packed(w + size_t(row) * k_in + k) : float4(0.0f);
            }
            #pragma unroll
            for (int m = 0; m < W_LANES; ++m) {
                const float4 xv = read_quad_packed(x + size_t(m) * k_in + k);
                #pragma unroll
                for (int r = 0; r < RPS; ++r) {
                    acc[r][m] = accumulate_quad(acc[r][m], xv, wq[r]);
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < RPS; ++r) {
            const int row = row_base + r;
            if (row < n_out) {
                #pragma unroll
                for (int m = 0; m < W_LANES; ++m) {
                    const float total = simd_sum(acc[r][m]);
                    if (lid == 0) {
                        y[size_t(m) * n_out + row] = static_cast<OUT_T>(total);
                    }
                }
            }
        }
        )metal",
        kWideQuadHelperHeader, true);

    const int m_rows = xc.shape(0);
    const int k_in = xc.shape(1);
    const int n_out = wc.shape(0);
    constexpr int sg = 4;
    constexpr int rps = 2;
    const int rows_per_tg = sg * rps;
    const int num_tgs_y = (n_out + rows_per_tg - 1) / rows_per_tg;
    const int32_t dims_buf[] = {n_out, k_in};
    Array dims(dims_buf, {2}, mx::int32);
    ++dense_linear_wide_calls;
    return kernel({xc, wc, dims}, {{m_rows, n_out}}, {out_dtype},
                  {32, num_tgs_y * sg, 1}, {32, sg, 1},
                  {{"T", xc.dtype()}, {"WT", wc.dtype()}, {"OUT_T", out_dtype},
                   {"SG", sg}, {"W_LANES", m_rows}, {"RPS", rps}},
                  std::nullopt, false, {})[0];
}

// Row-exact dense linear projection: x [M, K] @ w^T [K, N] -> [M, N].
// Every row uses the same K-reduction order so W=1, W=4, and verify match at 0 ULP.
inline Array dense_linear_exact_metal(const Array& x, const Array& w,
                                      mx::Dtype out_dtype = mx::bfloat16) {
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_dense_linear_exact", {"x", "w", "dims"}, {"y"},
        R"metal(
        const int n_out = dims[0];
        const int k_in = dims[1];
        const int count = dims[2];
        const int lid = int(thread_index_in_simdgroup);
        const int row = int(threadgroup_position_in_grid.y) * SG +
                        int(simdgroup_index_in_threadgroup);
        if (row >= n_out) return;
        const device WT* w_row = w + size_t(row) * k_in;
        )metal" + select_unrolled(1, 8, "dense_rows", ", VECTOR", "x, w_row, y, n_out, k_in, row, lid"),
        std::string(kQuadHelperHeader) + kDenseRowsHeader, true);

    const Array xc = x.flags().row_contiguous ? x : mx::contiguous(x);
    const Array wc = w.flags().row_contiguous ? w : mx::contiguous(w);
    const int m_rows = xc.shape(0);
    const int k_in = xc.shape(1);
    const int n_out = wc.shape(0);
    if (wc.shape(1) != k_in) {
        throw std::invalid_argument("Inkling2 dense linear K dimension mismatch");
    }
    if (m_rows == 0) {
        return mx::zeros({0, n_out}, out_dtype);
    }
    const bool vector = (xc.dtype() == mx::bfloat16 || xc.dtype() == mx::float32) &&
                        (wc.dtype() == mx::bfloat16 || wc.dtype() == mx::float32) &&
                        (k_in % 4) == 0;
    if (m_rows > 8) {
        if (vector) {
            if (m_rows <= 16) {
                return dense_linear_exact_wide_metal(xc, wc, out_dtype);
            }
            if (m_rows <= 32) {
                const int first = (m_rows + 1) / 2;
                return mx::concatenate(
                    {dense_linear_exact_metal(mx::slice(xc, {0, 0}, {first, k_in}), wc, out_dtype),
                     dense_linear_exact_metal(mx::slice(xc, {first, 0}, {m_rows, k_in}), wc, out_dtype)},
                    0);
            }
            std::vector<Array> parts;
            parts.reserve(static_cast<size_t>((m_rows + 15) / 16));
            for (int off = 0; off < m_rows; off += 16) {
                const int chunk = std::min(16, m_rows - off);
                parts.push_back(dense_linear_exact_metal(
                    mx::slice(xc, {off, 0}, {off + chunk, k_in}), wc, out_dtype));
            }
            return mx::concatenate(std::move(parts), 0);
        }
        std::vector<Array> parts;
        parts.reserve(static_cast<size_t>((m_rows + 7) / 8));
        for (int off = 0; off < m_rows; off += 8) {
            const int chunk = std::min(8, m_rows - off);
            parts.push_back(dense_linear_exact_metal(
                mx::slice(xc, {off, 0}, {off + chunk, k_in}), wc, out_dtype));
        }
        return mx::concatenate(std::move(parts), 0);
    }
    constexpr int sg = 4;
    const int32_t dims_buf[] = {n_out, k_in, m_rows};
    Array dims(dims_buf, {3}, mx::int32);
    return kernel({xc, wc, dims}, {{m_rows, n_out}}, {out_dtype},
                  {32, ((n_out + sg - 1) / sg) * sg, 1}, {32, sg, 1},
                  {{"T", xc.dtype()}, {"WT", wc.dtype()}, {"OUT_T", out_dtype},
                   {"SG", sg}, {"VECTOR", vector}},
                  std::nullopt, false, {})[0];
}

inline Array linear_project(const Array& x, const Array& w, bool exact_lanes,
                            mx::Dtype out_dtype = mx::bfloat16) {
    if ((exact_lanes && x.shape(0) <= 32) || x.shape(0) <= 8) {
        return dense_linear_exact_metal(x, w, out_dtype);
    }
    if (out_dtype == mx::bfloat16 && x.dtype() == mx::bfloat16 && w.dtype() == mx::bfloat16) {
        return mx::matmul(x, mx::transpose(w));
    }
    Array xf = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
    Array wf = w.dtype() == mx::float32 ? w : mx::astype(w, mx::float32);
    Array y = mx::matmul(xf, mx::transpose(wf));
    return y.dtype() == out_dtype ? y : mx::astype(y, out_dtype);
}

// Weighted RMSNorm: FP32 variance, weight * x_norm in FP32, cast to BF16.
inline Array rms_norm(const Array& x, const Array& weight, float eps) {
    Array xf = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
    Array var = mx::mean(xf * xf, -1, true);
    Array inv = mx::rsqrt(var + Array(eps, mx::float32));
    Array wf = weight.dtype() == mx::float32 ? weight : mx::astype(weight, mx::float32);
    return mx::astype(xf * inv * wf, mx::bfloat16);
}

// Inverse RMS scale in FP32 (`[rows, 1]`) matching `unweighted_rms_norm_f32`.
inline Array unweighted_rms_inv_f32(const Array& x, float eps) {
    Array xf = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
    Array var = mx::mean(xf * xf, -1, true);
    return mx::rsqrt(var + Array(eps, mx::float32));
}

// Unweighted RMSNorm in FP32 (used by BlockAttnRes, MessageController, and value norm).
inline Array unweighted_rms_norm_f32(const Array& x, float eps) {
    Array xf = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
    return xf * unweighted_rms_inv_f32(xf, eps);
}

// Update [3, C] BF16 causal conv history given previous state [3, C] and x [T, C].
inline Array next_sconv_state(const Array& state, const Array& x) {
    const int hist = state.shape(0);
    const int t = x.shape(0);
    const int c = x.shape(1);
    Array x_bf16 = x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16);
    if (t >= hist) {
        return mx::contiguous(mx::slice(x_bf16, {t - hist, 0}, {t, c}));
    }
    Array keep = mx::slice(state, {t, 0}, {hist, c});
    return mx::concatenate({keep, x_bf16}, 0);
}

// Static SConv (kernel_size = 4):
//   weight [C, 1, 4] BF16, lag = 3 - tap (tap 3 is current token, tap 0 is lag 3).
//   output = (x + conv) / sqrt(5.0f) in BF16.
inline std::pair<Array, Array> static_sconv_forward(const Array& x, const Array& state,
                                                    const StaticSconvWeights& w) {
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_static_sconv", {"x", "state", "weight", "dims"}, {"y"},
        R"metal(
        const int t_len = dims[0];
        const int c_dim = dims[1];
        const int c = int(thread_position_in_grid.x);
        const int t = int(thread_position_in_grid.y);
        if (c >= c_dim || t >= t_len) return;

        const device bfloat16_t* w_c = weight + size_t(c) * 4;
        float acc = 0.0f;
        #pragma unroll
        for (int tap = 0; tap < 4; ++tap) {
            const int lag = 3 - tap;
            const int src_t = t - lag;
            const float v = (src_t < 0)
                ? float(state[size_t(3 + src_t) * c_dim + c])
                : float(x[size_t(src_t) * c_dim + c]);
            acc += float(w_c[tap]) * v;
        }
        const float x_cur = float(x[size_t(t) * c_dim + c]);
        const float inv_sqrt5 = 0.44721359549995793928f;
        y[size_t(t) * c_dim + c] = bfloat16_t((x_cur + acc) * inv_sqrt5);
        )metal",
        "", true);

    const int t_len = x.shape(0);
    const int c_dim = x.shape(1);
    Array x_bf16 = x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16);
    Array st_bf16 = state.dtype() == mx::bfloat16 ? state : mx::astype(state, mx::bfloat16);
    Array w_flat = mx::reshape(w.weight, {c_dim, 4});
    const int32_t dims_buf[] = {t_len, c_dim};
    Array dims(dims_buf, {2}, mx::int32);
    const int tg_x = std::min(c_dim, 128);
    Array y = kernel({x_bf16, st_bf16, w_flat, dims}, {{t_len, c_dim}}, {mx::bfloat16},
                     {c_dim, t_len, 1}, {tg_x, 1, 1}, {}, std::nullopt, false, {})[0];
    return {y, next_sconv_state(st_bf16, x_bf16)};
}

// Dynamic SConv (global layers L5, L11, L17, L23, kernel_size = 4):
//   static_w [4, kv_dim] BF16 + weight_proj(h_in) -> [T, H_kv, 4] BF16.
//   CRITICAL: lag = tap (tap 0 is current token, tap 3 is lag 3).
//   output = (x + conv) / 3.0f in BF16.
inline std::pair<Array, Array> dynamic_sconv_forward(const Array& x, const Array& h_in,
                                                     const Array& state,
                                                     const DynamicSconvWeights& w,
                                                     int num_kv_heads, int head_dim,
                                                     bool exact_lanes) {
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_dynamic_sconv", {"x", "state", "static_w", "dyn_w", "dims"}, {"y"},
        R"metal(
        const int t_len = dims[0];
        const int kv_dim = dims[1];
        const int num_kv_heads = dims[2];
        const int head_dim = dims[3];
        const int c = int(thread_position_in_grid.x);
        const int t = int(thread_position_in_grid.y);
        if (c >= kv_dim || t >= t_len) return;

        const int h = c / head_dim;
        const device bfloat16_t* dyn_ptr = dyn_w + (size_t(t) * num_kv_heads + h) * 4;
        float acc = 0.0f;
        #pragma unroll
        for (int tap = 0; tap < 4; ++tap) {
            const int src_t = t - tap;
            const float v = (src_t < 0)
                ? float(state[size_t(3 + src_t) * kv_dim + c])
                : float(x[size_t(src_t) * kv_dim + c]);
            const float w_eff = float(static_w[size_t(tap) * kv_dim + c]) + float(dyn_ptr[tap]);
            acc += w_eff * v;
        }
        const float x_cur = float(x[size_t(t) * kv_dim + c]);
        y[size_t(t) * kv_dim + c] = bfloat16_t((x_cur + acc) * (1.0f / 3.0f));
        )metal",
        "", true);

    const int t_len = x.shape(0);
    const int kv_dim = x.shape(1);
    Array x_bf16 = x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16);
    Array st_bf16 = state.dtype() == mx::bfloat16 ? state : mx::astype(state, mx::bfloat16);
    Array dyn_flat = linear_project(h_in, w.weight_proj, exact_lanes, mx::bfloat16);
    Array dyn_w = mx::reshape(dyn_flat, {t_len, num_kv_heads, 4});
    const int32_t dims_buf[] = {t_len, kv_dim, num_kv_heads, head_dim};
    Array dims(dims_buf, {4}, mx::int32);
    const int tg_x = std::min(kv_dim, 128);
    Array y = kernel({x_bf16, st_bf16, w.static_w, dyn_w, dims}, {{t_len, kv_dim}}, {mx::bfloat16},
                     {kv_dim, t_len, 1}, {tg_x, 1, 1}, {}, std::nullopt, false, {})[0];
    return {y, next_sconv_state(st_bf16, x_bf16)};
}

// Per-token log-scaling tau(p) = 1 + alpha * ln(max((p + 1) / n_floor, 1.0)).
inline void append_log_scaling_tau(std::vector<float>& out, int start_pos, int seq_len, int n_floor, float alpha) {
    const float floor_f = static_cast<float>(n_floor);
    for (int i = 0; i < seq_len; ++i) {
        const float ratio = static_cast<float>(start_pos + i + 1) / floor_f;
        out.push_back(1.0f + alpha * std::log(std::max(ratio, 1.0f)));
    }
}

inline Array compute_log_scaling_tau(int start_pos, int seq_len, int n_floor, float alpha) {
    std::vector<float> buf;
    append_log_scaling_tau(buf, start_pos, seq_len, n_floor, alpha);
    return Array(buf.data(), {seq_len, 1, 1}, mx::float32);
}

// L2-clip per head: optional elementwise scale, clip ||v||_2 to threshold, optional tau(p).
inline Array apply_l2_clip(const Array& x, const std::optional<Array>& scale,
                           float threshold, const std::optional<Array>& tau, float eps) {
    Array xf = mx::astype(x, mx::float32);
    if (scale.has_value()) {
        xf = xf * mx::astype(*scale, mx::float32);
    }
    Array norm = mx::sqrt(mx::sum(xf * xf, -1, true));
    Array factor = mx::minimum(Array(1.0f, mx::float32),
                               Array(threshold, mx::float32) / (norm + Array(eps, mx::float32)));
    Array out = xf * factor;
    if (tau.has_value()) {
        out = out * (*tau);
    }
    return mx::astype(out, mx::bfloat16);
}

// SWA-1040 ring attention dispatch:
// - q_len > (exact_lanes ? 16 : 8) and HEAD_DIM = 128: tiled FlashAttention prefill
// - otherwise: 1-SG zero-barrier 3-GQA-head Split-K decode/verify kernel
inline Array inkling2_swa_attention_metal(const Array& q, const Array& r, const Array& sink,
                                          const Array& rel_proj_t, const SwaRingKvCache& ring,
                                          int start_pos, int window_size, int rel_extent,
                                          int head_dim, int d_rel, bool exact_lanes = false) {
    const int t_len = q.shape(0);
    const int flash_threshold = exact_lanes ? 16 : 8;
    if (t_len > flash_threshold && inkling2_prefill_flash_supported(head_dim, d_rel)) {
        return inkling2_swa_attention_prefill(
            q, r, sink, rel_proj_t, ring, start_pos, window_size, rel_extent, d_rel);
    }
    return inkling2_swa_attention_decode(
        q, r, sink, rel_proj_t, ring, start_pos, window_size, rel_extent, head_dim, d_rel);
}

// Linear SWA attention dispatch over contiguous [hist + chunk, num_kv, head_dim] buffers
// starting at lin_base_pos (avoids overwriting ring history when chunk_len > ring_slack).
inline Array inkling2_swa_attention_linear(const Array& q, const Array& r, const Array& sink,
                                           const Array& rel_proj_t,
                                           const Array& k_lin, const Array& v_lin,
                                           int start_pos, int lin_base_pos,
                                           int window_size, int rel_extent,
                                           int head_dim, int d_rel, bool exact_lanes = false) {
    const int t_len = q.shape(0);
    const int flash_threshold = exact_lanes ? 16 : 8;
    if (t_len > flash_threshold && inkling2_prefill_flash_supported(head_dim, d_rel)) {
        return inkling2_swa_attention_linear_prefill(
            q, r, sink, rel_proj_t, k_lin, v_lin,
            start_pos, lin_base_pos, window_size, rel_extent, d_rel);
    }
    return inkling2_swa_attention_linear_decode(
        q, r, sink, rel_proj_t, k_lin, v_lin,
        start_pos, lin_base_pos, window_size, rel_extent, head_dim, d_rel);
}

// Global-4096 paged attention dispatch:
// - q_len > (exact_lanes ? 16 : 8) and HEAD_DIM = 128: tiled FlashAttention prefill
//   (remote pages skip rel_logits, pipelined async_eval/eval when t_len >= 256)
// - otherwise: exact 256-row Split-K decode and verification
inline Array inkling2_global_attention_paged(const Array& q, const Array& r, const Array& sink,
                                             const Array& rel_proj_t, const PagedKvPool& pool,
                                             int start_pos, int total_len, int rel_extent,
                                             int head_dim, int d_rel, bool exact_lanes = false,
                                             bool nax_sdpa = false) {
    const int t_len = q.shape(0);
    const int flash_threshold = exact_lanes ? 16 : 8;
    if (t_len > flash_threshold && inkling2_prefill_flash_supported(head_dim, d_rel)) {
        return inkling2_global_attention_prefill(
            q, r, sink, rel_proj_t, pool, start_pos, total_len, rel_extent, d_rel);
    }
    return inkling2_global_attention_decode(
        q, r, sink, rel_proj_t, pool, start_pos, total_len, rel_extent, head_dim, d_rel, nax_sdpa && t_len <= 8);
}

// Complete Inkling-2 attention layer forward (shared across single-lane prefill and verify).
inline Array inkling2_attention_forward(const Array& h_q, const Array& h_k, const Array& h_v,
                                        const Inkling2AttentionWeights& w,
                                        const StaticSconvWeights& attn_sconv_w,
                                        HybridKvSlot& kv_slot,
                                        SconvLayerState& sconv_st,
                                        int start_pos, bool is_global,
                                        const Inkling2Config& cfg, bool exact_lanes) {
    const int t_len = h_q.shape(0);
    const int num_q = cfg.num_attention_heads;
    const int num_kv = cfg.num_key_value_heads;
    const int hd = cfg.head_dim;

    Array q_flat = linear_project(h_q, w.wq_du, exact_lanes, mx::bfloat16);
    Array k_flat = linear_project(h_k, w.wk_dv, exact_lanes, mx::bfloat16);
    Array v_flat = linear_project(h_v, w.wv_dv, exact_lanes, mx::bfloat16);
    Array r_flat = linear_project(h_q, w.wr_du, exact_lanes, mx::bfloat16);
    Array g_flat = linear_project(h_q, w.gate_attn, exact_lanes, mx::bfloat16);
    Array sink = linear_project(h_q, w.attn_sink_proj, exact_lanes, mx::bfloat16);

    if (is_global) {
        auto [kc, next_k] = dynamic_sconv_forward(
            k_flat, h_k, sconv_st.k_conv, *w.k_sconv_dynamic, num_kv, hd, exact_lanes);
        auto [vc, next_v] = dynamic_sconv_forward(
            v_flat, h_v, sconv_st.v_conv, *w.v_sconv_dynamic, num_kv, hd, exact_lanes);
        k_flat = kc;
        v_flat = vc;
        sconv_st.k_conv = next_k;
        sconv_st.v_conv = next_v;
    } else {
        auto [kc, next_k] = static_sconv_forward(k_flat, sconv_st.k_conv, *w.k_sconv_static);
        auto [vc, next_v] = static_sconv_forward(v_flat, sconv_st.v_conv, *w.v_sconv_static);
        k_flat = kc;
        v_flat = vc;
        sconv_st.k_conv = next_k;
        sconv_st.v_conv = next_v;
    }

    std::optional<Array> tau;
    if (is_global) {
        tau = compute_log_scaling_tau(start_pos, t_len, cfg.log_scaling_n_floor, cfg.log_scaling_alpha);
    }

    Array q = apply_l2_clip(mx::reshape(q_flat, {t_len, num_q, hd}),
                            w.q_l2_clip_scale, cfg.qk_l2_clip_threshold, tau, cfg.rms_norm_eps);
    Array k = apply_l2_clip(mx::reshape(k_flat, {t_len, num_kv, hd}),
                            std::nullopt, cfg.qk_l2_clip_threshold, std::nullopt, cfg.rms_norm_eps);
    Array v = mx::astype(unweighted_rms_norm_f32(mx::reshape(v_flat, {t_len, num_kv, hd}),
                                                 cfg.rms_norm_eps),
                         mx::bfloat16);
    Array r = apply_l2_clip(mx::reshape(r_flat, {t_len, num_q, cfg.d_rel}),
                            w.rel_l2_clip_scale, cfg.rel_l2_clip_threshold, tau, cfg.rms_norm_eps);

    Array attn_out(0.0f);
    if (!is_global && t_len > kv_slot.swa_ring.slack()) {
        Array k_lin = k;
        Array v_lin = v;
        int lin_base_pos = start_pos;
        if (start_pos > 0) {
            auto [hk, hv] = kv_slot.swa_ring.read_window(start_pos);
            lin_base_pos = start_pos - hk.shape(0);
            k_lin = mx::concatenate({hk, k}, 0);
            v_lin = mx::concatenate({hv, v}, 0);
        }
        attn_out = inkling2_swa_attention_linear(
            q, r, sink, w.rel_logits_proj_t, k_lin, v_lin,
            start_pos, lin_base_pos, cfg.sliding_window_size, cfg.rel_extent,
            hd, cfg.d_rel, exact_lanes);
        kv_slot.append(k, v);
    } else {
        kv_slot.append(k, v);
        const int total_len = start_pos + t_len;
        attn_out = is_global
            ? inkling2_global_attention_paged(q, r, sink, w.rel_logits_proj_t, kv_slot.global_pool,
                                              start_pos, total_len, cfg.rel_extent, hd, cfg.d_rel,
                                              exact_lanes)
            : inkling2_swa_attention_metal(q, r, sink, w.rel_logits_proj_t, kv_slot.swa_ring,
                                           start_pos, cfg.sliding_window_size, cfg.rel_extent,
                                           hd, cfg.d_rel, exact_lanes);
    }

    Array o_flat = mx::reshape(attn_out, {t_len, num_q * hd});
    Array gated = mx::astype(
        mx::astype(o_flat, mx::float32) * mx::sigmoid(mx::astype(g_flat, mx::float32)),
        mx::bfloat16);
    Array proj = linear_project(gated, w.wo_ud, exact_lanes, mx::bfloat16);
    auto [y, next_attn] = static_sconv_forward(proj, sconv_st.attn_conv, attn_sconv_w);
    sconv_st.attn_conv = next_attn;
    return y;
}

}  // namespace vf::inkling2
