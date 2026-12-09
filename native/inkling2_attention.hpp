#pragma once

// Inkling-2 attention operators and Metal kernels:
// - Row-exact BF16 linear projection (0-ULP across W=1, W=4, verify, exact prefill)
// - Static SConv (lag = 3 - tap, divisor sqrt(5)) and Dynamic SConv (lag = tap, divisor 3)
// - L2-clip, unweighted value RMSNorm, and global log-scaling tau(p)
// - No-RoPE hidden-state-conditioned rel_logits + per-token sink attention
//   for 1040-slot SWA rings and 4096-row paged global KV pools (remote pages skip rel_logits)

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

// Row-exact dense linear projection: x [M, K] @ w^T [K, N] -> [M, N].
// Every row uses the same K-reduction order so W=1, W=4, and verify match at 0 ULP.
inline Array dense_linear_exact_metal(const Array& x, const Array& w,
                                      mx::Dtype out_dtype = mx::bfloat16) {
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_dense_linear_exact", {"x", "w", "dims"}, {"y"},
        R"metal(
        const int n_out = dims[0];
        const int k_in = dims[1];
        const int lid = int(thread_index_in_simdgroup);
        const int m_idx = int(threadgroup_position_in_grid.x) * W_LANES;
        const int row = int(threadgroup_position_in_grid.y) * SG +
                        int(simdgroup_index_in_threadgroup);
        if (row >= n_out) return;

        const device WT* w_row = w + size_t(row) * k_in;
        float acc[W_LANES] = {};
        if constexpr (VECTOR) {
            for (int k = lid * 4; k < k_in; k += 128) {
                const float4 weight = read_quad(w_row + k);
                #pragma unroll
                for (int m = 0; m < W_LANES; ++m) {
                    acc[m] = accumulate_quad(acc[m], read_quad(x + size_t(m_idx + m) * k_in + k), weight);
                }
            }
        } else {
            for (int k = lid; k < k_in; k += 32) {
                const float weight = float(w_row[k]);
                #pragma unroll
                for (int m = 0; m < W_LANES; ++m) {
                    acc[m] += float(x[size_t(m_idx + m) * k_in + k]) * weight;
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < W_LANES; ++m) {
            const float total = simd_sum(acc[m]);
            if (lid == 0) {
                y[size_t(m_idx + m) * n_out + row] = static_cast<OUT_T>(total);
            }
        }
        )metal",
        kQuadHelperHeader, true);

    const Array xc = x.flags().row_contiguous ? x : mx::contiguous(x);
    const Array wc = w.flags().row_contiguous ? w : mx::contiguous(w);
    const int m_rows = xc.shape(0);
    const int k_in = xc.shape(1);
    const int n_out = wc.shape(0);
    if (wc.shape(1) != k_in) {
        throw std::invalid_argument("Inkling2 dense linear K dimension mismatch");
    }
    constexpr int sg = 4;
    const int lanes = (m_rows >= 1 && m_rows <= 8) ? m_rows : 1;
    const bool vector = (xc.dtype() == mx::bfloat16 || xc.dtype() == mx::float32) &&
                        (wc.dtype() == mx::bfloat16 || wc.dtype() == mx::float32) &&
                        (k_in % 4) == 0;
    const int32_t dims_buf[] = {n_out, k_in};
    Array dims(dims_buf, {2}, mx::int32);
    return kernel({xc, wc, dims}, {{m_rows, n_out}}, {out_dtype},
                  {32 * (m_rows / lanes), ((n_out + sg - 1) / sg) * sg, 1}, {32, sg, 1},
                  {{"T", xc.dtype()}, {"WT", wc.dtype()}, {"OUT_T", out_dtype},
                   {"SG", sg}, {"W_LANES", lanes}, {"VECTOR", vector}},
                  std::nullopt, false, {})[0];
}

inline Array linear_project(const Array& x, const Array& w, bool exact_lanes,
                            mx::Dtype out_dtype = mx::bfloat16) {
    if ((exact_lanes && x.shape(0) <= 16) || x.shape(0) <= 8) {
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

// Unweighted RMSNorm in FP32 (used by BlockAttnRes, MessageController, and value norm).
inline Array unweighted_rms_norm_f32(const Array& x, float eps) {
    Array xf = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
    Array var = mx::mean(xf * xf, -1, true);
    return xf * mx::rsqrt(var + Array(eps, mx::float32));
}

// Update [3, C] BF16 causal conv history given previous state [3, C] and x [T, C].
inline Array next_sconv_state(const Array& state, const Array& x) {
    const int hist = state.shape(0);
    const int t = x.shape(0);
    const int c = x.shape(1);
    Array x_bf16 = x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16);
    if (t >= hist) {
        return mx::slice(x_bf16, {t - hist, 0}, {t, c});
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
inline Array compute_log_scaling_tau(int start_pos, int seq_len, int n_floor, float alpha) {
    std::vector<float> buf(static_cast<size_t>(seq_len));
    const float floor_f = static_cast<float>(n_floor);
    for (int i = 0; i < seq_len; ++i) {
        const float ratio = static_cast<float>(start_pos + i + 1) / floor_f;
        buf[static_cast<size_t>(i)] = 1.0f + alpha * std::log(std::max(ratio, 1.0f));
    }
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

// SWA-1040 ring attention kernel with GQA shared KV loads, inline rel_logits dot product,
// and per-token sink logit initialized directly into online softmax state.
inline Array inkling2_swa_attention_metal(const Array& q, const Array& r, const Array& sink,
                                          const Array& rel_proj_t, const SwaRingKvCache& ring,
                                          int start_pos, int window_size, int rel_extent,
                                          int head_dim, int d_rel) {
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_swa_attn",
        {"q", "r", "sink", "rel_proj_t", "k_ring", "v_ring", "params"},
        {"out"},
        R"metal(
        constexpr int ELEMS = HEAD_DIM / 32;
        const int t_len = params[0];
        const int num_q_heads = params[1];
        const int num_kv_heads = params[2];
        const int start_pos = params[3];
        const int window_size = params[4];
        const int ring_cap = params[5];
        const int rel_extent = params[6];

        const int lid = int(thread_index_in_simdgroup);
        const int sg_id = int(simdgroup_index_in_threadgroup);
        const int kv_h = int(threadgroup_position_in_grid.y);
        const int qi = int(threadgroup_position_in_grid.z);
        if (qi >= t_len || kv_h >= num_kv_heads) return;

        const int h_q = kv_h * GQA_RATIO + sg_id;
        const int p_q = start_pos + qi;
        const int k_begin = max(0, p_q - window_size + 1);
        const int k_end = p_q;

        float q_reg[ELEMS];
        const device bfloat16_t* q_ptr = q + (size_t(qi) * num_q_heads + h_q) * HEAD_DIM;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            q_reg[e] = float(q_ptr[lid + e * 32]);
        }

        float r_reg[D_REL];
        const device bfloat16_t* r_ptr = r + (size_t(qi) * num_q_heads + h_q) * D_REL;
        #pragma unroll
        for (int m = 0; m < D_REL; ++m) {
            r_reg[m] = float(r_ptr[m]);
        }

        const float inv_sqrt_d = rsqrt(float(HEAD_DIM));
        float m_run = float(sink[size_t(qi) * num_q_heads + h_q]);
        float l_run = 1.0f;
        float acc[ELEMS];
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            acc[e] = 0.0f;
        }

        threadgroup float tg_k[HEAD_DIM];
        threadgroup float tg_v[HEAD_DIM];

        for (int p_k = k_begin; p_k <= k_end; ++p_k) {
            const int slot = p_k % ring_cap;
            if (sg_id == 0) {
                const size_t kv_off = (size_t(slot) * num_kv_heads + kv_h) * HEAD_DIM;
                #pragma unroll
                for (int e = 0; e < ELEMS; ++e) {
                    const int d_idx = lid + e * 32;
                    tg_k[d_idx] = float(k_ring[kv_off + d_idx]);
                    tg_v[d_idx] = float(v_ring[kv_off + d_idx]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float qk = 0.0f;
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) {
                qk += q_reg[e] * tg_k[lid + e * 32];
            }
            qk = simd_sum(qk) * inv_sqrt_d;

            const int dist = p_q - p_k;
            if (dist >= 0 && dist < rel_extent) {
                const device bfloat16_t* rp = rel_proj_t + size_t(dist) * D_REL;
                float bias = 0.0f;
                #pragma unroll
                for (int m = 0; m < D_REL; ++m) {
                    bias += r_reg[m] * float(rp[m]);
                }
                qk += bias;
            }

            const float m_new = max(m_run, qk);
            const float alpha = exp(m_run - m_new);
            const float p_w = exp(qk - m_new);
            l_run = l_run * alpha + p_w;
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) {
                acc[e] = acc[e] * alpha + p_w * tg_v[lid + e * 32];
            }
            m_run = m_new;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const float inv_l = 1.0f / l_run;
        device bfloat16_t* out_ptr = out + (size_t(qi) * num_q_heads + h_q) * HEAD_DIM;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            out_ptr[lid + e * 32] = bfloat16_t(acc[e] * inv_l);
        }
        )metal",
        "", true);

    const int t_len = q.shape(0);
    const int num_q_heads = q.shape(1);
    const int num_kv_heads = ring.num_kv_heads();
    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int32_t params_buf[] = {
        t_len, num_q_heads, num_kv_heads, start_pos, window_size, ring.ring_capacity(), rel_extent
    };
    Array params(params_buf, {7}, mx::int32);
    return kernel(
        {q, r, sink, rel_proj_t, ring.raw_k(), ring.raw_v(), params},
        {{t_len, num_q_heads, head_dim}}, {mx::bfloat16},
        {32, gqa_ratio * num_kv_heads, t_len}, {32, gqa_ratio, 1},
        {{"HEAD_DIM", head_dim}, {"D_REL", d_rel}, {"GQA_RATIO", gqa_ratio}},
        std::nullopt, false, {})[0];
}

// Single-page step of global paged attention.
// Remote pages (page_end - 1 <= start_pos - rel_extent) pass HAS_REL_BIAS=false
// and skip reading r / rel_proj_t completely.
// Carrying FP32 (m, l, acc) across pages preserves exact chronological reduction order.
inline std::vector<Array> inkling2_global_page_step_metal(
    const Array& q, const Array& r, const Array& sink, const Array& rel_proj_t,
    const Array& k_page, const Array& v_page,
    const Array& m_in, const Array& l_in, const Array& acc_in,
    int start_pos, int page_start, int valid_rows, int rel_extent,
    int head_dim, int d_rel, bool first_page, bool has_rel_bias, bool finalize) {
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_global_page_step",
        {"q", "r", "sink", "rel_proj_t", "k_page", "v_page", "m_in", "l_in", "acc_in", "params"},
        {"m_out", "l_out", "acc_out", "out_bf16"},
        R"metal(
        constexpr int ELEMS = HEAD_DIM / 32;
        const int t_len = params[0];
        const int num_q_heads = params[1];
        const int num_kv_heads = params[2];
        const int start_pos = params[3];
        const int page_start = params[4];
        const int valid_rows = params[5];
        const int rel_extent = params[6];

        const int lid = int(thread_index_in_simdgroup);
        const int sg_id = int(simdgroup_index_in_threadgroup);
        const int kv_h = int(threadgroup_position_in_grid.y);
        const int qi = int(threadgroup_position_in_grid.z);
        if (qi >= t_len || kv_h >= num_kv_heads) return;

        const int h_q = kv_h * GQA_RATIO + sg_id;
        const int p_q = start_pos + qi;
        const int max_local = min(valid_rows - 1, p_q - page_start);

        float q_reg[ELEMS];
        const device bfloat16_t* q_ptr = q + (size_t(qi) * num_q_heads + h_q) * HEAD_DIM;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            q_reg[e] = float(q_ptr[lid + e * 32]);
        }

        float r_reg[D_REL];
        if constexpr (HAS_REL_BIAS) {
            const device bfloat16_t* r_ptr = r + (size_t(qi) * num_q_heads + h_q) * D_REL;
            #pragma unroll
            for (int m = 0; m < D_REL; ++m) {
                r_reg[m] = float(r_ptr[m]);
            }
        }

        const size_t qh_idx = size_t(qi) * num_q_heads + h_q;
        float m_run;
        float l_run;
        float acc[ELEMS];
        if constexpr (FIRST_PAGE) {
            m_run = float(sink[qh_idx]);
            l_run = 1.0f;
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) {
                acc[e] = 0.0f;
            }
        } else {
            m_run = m_in[qh_idx];
            l_run = l_in[qh_idx];
            const size_t acc_base = qh_idx * HEAD_DIM;
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) {
                acc[e] = acc_in[acc_base + lid + e * 32];
            }
        }

        const float inv_sqrt_d = rsqrt(float(HEAD_DIM));
        threadgroup float tg_k[HEAD_DIM];
        threadgroup float tg_v[HEAD_DIM];

        for (int local_k = 0; local_k <= max_local; ++local_k) {
            if (sg_id == 0) {
                const size_t kv_off = (size_t(local_k) * num_kv_heads + kv_h) * HEAD_DIM;
                #pragma unroll
                for (int e = 0; e < ELEMS; ++e) {
                    const int d_idx = lid + e * 32;
                    tg_k[d_idx] = float(k_page[kv_off + d_idx]);
                    tg_v[d_idx] = float(v_page[kv_off + d_idx]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float qk = 0.0f;
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) {
                qk += q_reg[e] * tg_k[lid + e * 32];
            }
            qk = simd_sum(qk) * inv_sqrt_d;

            if constexpr (HAS_REL_BIAS) {
                const int p_k = page_start + local_k;
                const int dist = p_q - p_k;
                if (dist >= 0 && dist < rel_extent) {
                    const device bfloat16_t* rp = rel_proj_t + size_t(dist) * D_REL;
                    float bias = 0.0f;
                    #pragma unroll
                    for (int m = 0; m < D_REL; ++m) {
                        bias += r_reg[m] * float(rp[m]);
                    }
                    qk += bias;
                }
            }

            const float m_new = max(m_run, qk);
            const float alpha = exp(m_run - m_new);
            const float p_w = exp(qk - m_new);
            l_run = l_run * alpha + p_w;
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) {
                acc[e] = acc[e] * alpha + p_w * tg_v[lid + e * 32];
            }
            m_run = m_new;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if constexpr (FINALIZE) {
            const float inv_l = 1.0f / l_run;
            device bfloat16_t* out_ptr = out_bf16 + qh_idx * HEAD_DIM;
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) {
                out_ptr[lid + e * 32] = bfloat16_t(acc[e] * inv_l);
            }
        } else {
            if (lid == 0) {
                m_out[qh_idx] = m_run;
                l_out[qh_idx] = l_run;
            }
            device float* acc_ptr = acc_out + qh_idx * HEAD_DIM;
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) {
                acc_ptr[lid + e * 32] = acc[e];
            }
        }
        )metal",
        "", true);

    const int t_len = q.shape(0);
    const int num_q_heads = q.shape(1);
    const int num_kv_heads = k_page.shape(1);
    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int32_t params_buf[] = {
        t_len, num_q_heads, num_kv_heads, start_pos, page_start, valid_rows, rel_extent
    };
    Array params(params_buf, {7}, mx::int32);
    const mx::Shape state_ml = finalize ? mx::Shape{1} : mx::Shape{t_len, num_q_heads};
    const mx::Shape state_acc = finalize ? mx::Shape{1} : mx::Shape{t_len, num_q_heads, head_dim};
    const mx::Shape out_shape = finalize ? mx::Shape{t_len, num_q_heads, head_dim} : mx::Shape{1};
    return kernel(
        {q, r, sink, rel_proj_t, k_page, v_page, m_in, l_in, acc_in, params},
        {state_ml, state_ml, state_acc, out_shape},
        {mx::float32, mx::float32, mx::float32, mx::bfloat16},
        {32, gqa_ratio * num_kv_heads, t_len}, {32, gqa_ratio, 1},
        {{"HEAD_DIM", head_dim}, {"D_REL", d_rel}, {"GQA_RATIO", gqa_ratio},
         {"FIRST_PAGE", first_page}, {"HAS_REL_BIAS", has_rel_bias}, {"FINALIZE", finalize}},
        std::nullopt, false, {});
}

// Global-1M paged attention driver with remote/near page split and pipelined async_eval/eval.
inline Array inkling2_global_attention_paged(const Array& q, const Array& r, const Array& sink,
                                             const Array& rel_proj_t, const PagedKvPool& pool,
                                             int start_pos, int total_len, int rel_extent,
                                             int head_dim, int d_rel) {
    const int t_len = q.shape(0);
    const int max_q_pos = start_pos + t_len - 1;
    const int page_rows = pool.page_rows();
    const int active_pages = (std::min(total_len, max_q_pos + 1) + page_rows - 1) / page_rows;

    Array dummy_f32 = mx::zeros({1}, mx::float32);
    Array m_cur = dummy_f32;
    Array l_cur = dummy_f32;
    Array acc_cur = dummy_f32;
    std::vector<Array> prev_eval;

    for (int p = 0; p < active_pages; ++p) {
        const int page_start = p * page_rows;
        const int valid_rows = pool.page_valid_rows(static_cast<size_t>(p), total_len);
        const int page_end = page_start + valid_rows - 1;
        const bool first_page = (p == 0);
        const bool last_page = (p + 1 == active_pages);
        // Remote page: every key in this page is at distance >= rel_extent from every query.
        const bool is_remote = (page_end <= start_pos - rel_extent);
        const auto& raw = pool.raw_page(static_cast<size_t>(p));

        auto outs = inkling2_global_page_step_metal(
            q, r, sink, rel_proj_t, raw.k, raw.v,
            m_cur, l_cur, acc_cur,
            start_pos, page_start, valid_rows, rel_extent,
            head_dim, d_rel, first_page, !is_remote, last_page);

        if (last_page) {
            if (!prev_eval.empty()) {
                mx::eval(prev_eval);
            }
            return outs[3];
        }
        m_cur = outs[0];
        l_cur = outs[1];
        acc_cur = outs[2];
        if (t_len > 1 && active_pages > 1) {
            std::vector<Array> cur_eval = {m_cur, l_cur, acc_cur};
            mx::async_eval(cur_eval);
            if (!prev_eval.empty()) {
                mx::eval(prev_eval);
            }
            prev_eval = std::move(cur_eval);
        }
    }
    return mx::zeros({t_len, q.shape(1), head_dim}, mx::bfloat16);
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

    kv_slot.append(k, v);
    const int total_len = start_pos + t_len;

    Array attn_out = is_global
        ? inkling2_global_attention_paged(q, r, sink, w.rel_logits_proj_t, kv_slot.global_pool,
                                          start_pos, total_len, cfg.rel_extent, hd, cfg.d_rel)
        : inkling2_swa_attention_metal(q, r, sink, w.rel_logits_proj_t, kv_slot.swa_ring,
                                       start_pos, cfg.sliding_window_size, cfg.rel_extent, hd, cfg.d_rel);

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
