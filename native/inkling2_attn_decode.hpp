#pragma once

// Inkling-2 high-throughput decode, verify, and MTP attention kernels:
// - 1-simdgroup zero-barrier 3-GQA-head register-resident kernel using 64-bit
//   vectorized BF16 loads (ushort4) and inline D_REL dot product via simd_sum
// - Fixed BLOCK_K = 256 2-pass Split-K with strict ascending split merge,
//   guaranteeing 0-ULP parity across W=1, W=4, Verify (q_len <= 8), and
//   page_rows boundaries
// - Multi-lane batched single-launch SWA and Global decode (B = 1..4)
// - Unified non-causal Split-K path for DSpark MTP (no FP32 KV copy or GQA broadcast)

#include "inkling2_state.hpp"
#include "metal_kernel.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vf::inkling2 {

inline constexpr int kDecodeSplitBlockK = 256;

namespace attn_decode_detail {

inline constexpr char kDecodeVecHeader[] = R"metal(
inline float4 load_bf16_quad(const device bfloat16_t* p) {
    const ushort4 raw = *reinterpret_cast<const device ushort4*>(p);
    return float4(float(as_type<bfloat>(raw.x)),
                  float(as_type<bfloat>(raw.y)),
                  float(as_type<bfloat>(raw.z)),
                  float(as_type<bfloat>(raw.w)));
}
inline void store_bf16_quad(device bfloat16_t* p, float4 v) {
    ushort4 raw = ushort4(as_type<ushort>(bfloat(v.x)),
                          as_type<ushort>(bfloat(v.y)),
                          as_type<ushort>(bfloat(v.z)),
                          as_type<ushort>(bfloat(v.w)));
    *reinterpret_cast<device ushort4*>(p) = raw;
}
)metal";

// Pass 1: 1-SG zero-barrier GQA Split-K kernel for contiguous KV page or SWA ring.
// Each simdgroup handles one (qi, kv_h, split) and all GQA_RATIO query heads in registers.
// When q_len is 2..8, TG has q_len simdgroups marching lockstep over the same KV block in L1.
inline std::vector<Array> decode_split_pass1_metal(
    const Array& q, const Array& r, const Array& sink, const Array& rel_proj_t,
    const Array& k_buf, const Array& v_buf,
    int start_pos, int base_pos, int split_base, int valid_k_rows, int ring_cap,
    int window_size, int rel_extent, int num_splits,
    int head_dim, int d_rel, int gqa_ratio,
    bool is_ring, bool causal, bool has_rel_bias, bool has_sink, bool finalize) {
    if (head_dim != 32 && head_dim != 128) {
        throw std::invalid_argument("Inkling2 decode attention requires head_dim 32 or 128");
    }
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_decode_split_p1",
        {"q", "r", "sink", "rel_proj_t", "k_buf", "v_buf", "params"},
        {"m_part", "l_part", "acc_part", "out_bf16"},
        R"metal(
        constexpr int ELEMS = HEAD_DIM / 32;
        const int t_len = params[0];
        const int num_q_heads = params[1];
        const int num_kv_heads = params[2];
        const int start_pos = params[3];
        const int base_pos = params[4];
        const int split_base = params[5];
        const int valid_k_rows = params[6];
        const int ring_cap = params[7];
        const int window_size = params[8];
        const int rel_extent = params[9];
        const int num_splits = params[10];

        const int lid = int(thread_index_in_simdgroup);
        const int qi = int(simdgroup_index_in_threadgroup);
        const int split_id = int(threadgroup_position_in_grid.x);
        const int kv_h = int(threadgroup_position_in_grid.y);
        if (qi >= t_len || kv_h >= num_kv_heads || split_id >= num_splits) return;

        const int p_q = start_pos + qi;
        const int split_lo = split_base + split_id * 256;
        const int split_hi_raw = split_lo + 255;
        int k_lo = max(split_lo, base_pos);
        int k_hi = min(split_hi_raw, base_pos + valid_k_rows - 1);
        if constexpr (CAUSAL) {
            k_hi = min(k_hi, p_q);
            if (window_size > 0) {
                k_lo = max(k_lo, max(0, p_q - window_size + 1));
            }
        }

        // Load all GQA_RATIO query heads into registers once (zero TG SRAM).
        float4 q4[GQA_RATIO];
        float q1[GQA_RATIO];
        float r_reg[GQA_RATIO];
        float m_run[GQA_RATIO];
        float l_run[GQA_RATIO];
        float4 acc4[GQA_RATIO];
        float acc1[GQA_RATIO];

        #pragma unroll
        for (int g = 0; g < GQA_RATIO; ++g) {
            const int h_q = kv_h * GQA_RATIO + g;
            const size_t qh_idx = size_t(qi) * num_q_heads + h_q;
            const device bfloat16_t* q_ptr = q + qh_idx * HEAD_DIM;
            if constexpr (ELEMS == 4) {
                q4[g] = load_bf16_quad(q_ptr + lid * 4);
                acc4[g] = float4(0.0f);
            } else {
                q1[g] = float(q_ptr[lid]);
                acc1[g] = 0.0f;
            }
            if constexpr (HAS_REL_BIAS) {
                if (lid < D_REL) {
                    r_reg[g] = float(r[qh_idx * D_REL + lid]);
                } else {
                    r_reg[g] = 0.0f;
                }
            }
            m_run[g] = -INFINITY;
            l_run[g] = 0.0f;
        }

        const float inv_sqrt_d = rsqrt(float(HEAD_DIM));
        const size_t kv_row_stride = size_t(num_kv_heads) * HEAD_DIM;
        const size_t kv_head_off = size_t(kv_h) * HEAD_DIM;

        for (int p_k = k_lo; p_k <= k_hi; ++p_k) {
            const int phys_row = IS_RING ? (p_k % ring_cap) : (p_k - base_pos);
            const size_t kv_off = size_t(phys_row) * kv_row_stride + kv_head_off;

            float4 kv4_k = float4(0.0f);
            float4 kv4_v = float4(0.0f);
            float kv1_k = 0.0f;
            float kv1_v = 0.0f;
            if constexpr (ELEMS == 4) {
                kv4_k = load_bf16_quad(k_buf + kv_off + lid * 4);
                kv4_v = load_bf16_quad(v_buf + kv_off + lid * 4);
            } else {
                kv1_k = float(k_buf[kv_off + lid]);
                kv1_v = float(v_buf[kv_off + lid]);
            }

            float rp_val = 0.0f;
            bool in_rel = false;
            if constexpr (HAS_REL_BIAS) {
                const int dist = p_q - p_k;
                in_rel = (dist >= 0 && dist < rel_extent);
                if (in_rel && lid < D_REL) {
                    rp_val = float(rel_proj_t[size_t(dist) * D_REL + lid]);
                }
            }

            #pragma unroll
            for (int g = 0; g < GQA_RATIO; ++g) {
                float qk;
                if constexpr (ELEMS == 4) {
                    qk = simd_sum(dot(q4[g], kv4_k)) * inv_sqrt_d;
                } else {
                    qk = simd_sum(q1[g] * kv1_k) * inv_sqrt_d;
                }
                if constexpr (HAS_REL_BIAS) {
                    if (in_rel) {
                        qk += simd_sum(r_reg[g] * rp_val);
                    }
                }
                const float m_old = m_run[g];
                const float m_new = max(m_old, qk);
                const float alpha = (l_run[g] > 0.0f) ? exp(m_old - m_new) : 0.0f;
                const float p_w = exp(qk - m_new);
                l_run[g] = l_run[g] * alpha + p_w;
                if constexpr (ELEMS == 4) {
                    acc4[g] = acc4[g] * alpha + p_w * kv4_v;
                } else {
                    acc1[g] = acc1[g] * alpha + p_w * kv1_v;
                }
                m_run[g] = m_new;
            }
        }

        if constexpr (FINALIZE) {
            #pragma unroll
            for (int g = 0; g < GQA_RATIO; ++g) {
                const int h_q = kv_h * GQA_RATIO + g;
                const size_t qh_idx = size_t(qi) * num_q_heads + h_q;
                float l_fin = l_run[g];
                if constexpr (HAS_SINK) {
                    const float ms = m_run[g];
                    const float ls = l_fin;
                    const float m_sink = float(sink[qh_idx]);
                    l_fin = 1.0f;
                    if (ls > 0.0f) {
                        const float m_new = max(m_sink, ms);
                        const float a0 = exp(m_sink - m_new);
                        const float a1 = exp(ms - m_new);
                        l_fin = a0 + ls * a1;
                        if constexpr (ELEMS == 4) {
                            acc4[g] = float4(0.0f) + acc4[g] * a1;
                        } else {
                            acc1[g] = 0.0f + acc1[g] * a1;
                        }
                    }
                }
                const float inv_l = (l_fin > 0.0f) ? (1.0f / l_fin) : 0.0f;
                device bfloat16_t* out_ptr = out_bf16 + qh_idx * HEAD_DIM;
                if constexpr (ELEMS == 4) {
                    store_bf16_quad(out_ptr + lid * 4, acc4[g] * inv_l);
                } else {
                    out_ptr[lid] = bfloat16_t(acc1[g] * inv_l);
                }
            }
        } else {
            #pragma unroll
            for (int g = 0; g < GQA_RATIO; ++g) {
                const int h_q = kv_h * GQA_RATIO + g;
                const size_t idx = (size_t(split_id) * t_len + qi) * num_q_heads + h_q;
                if (lid == 0) {
                    m_part[idx] = m_run[g];
                    l_part[idx] = l_run[g];
                }
                device float* acc_ptr = acc_part + idx * HEAD_DIM;
                if constexpr (ELEMS == 4) {
                    acc_ptr[lid * 4 + 0] = acc4[g].x;
                    acc_ptr[lid * 4 + 1] = acc4[g].y;
                    acc_ptr[lid * 4 + 2] = acc4[g].z;
                    acc_ptr[lid * 4 + 3] = acc4[g].w;
                } else {
                    acc_ptr[lid] = acc1[g];
                }
            }
        }
        )metal",
        kDecodeVecHeader, true);

    const int t_len = q.shape(0);
    const int num_q_heads = q.shape(1);
    const int num_kv_heads = k_buf.shape(1);
    const int32_t params_buf[] = {
        t_len, num_q_heads, num_kv_heads, start_pos, base_pos, split_base,
        valid_k_rows, ring_cap, window_size, rel_extent, num_splits
    };
    Array params(params_buf, {11}, mx::int32);
    const mx::Shape ml_sh = finalize ? mx::Shape{1} : mx::Shape{num_splits, t_len, num_q_heads};
    const mx::Shape acc_sh = finalize ? mx::Shape{1} : mx::Shape{num_splits, t_len, num_q_heads, head_dim};
    const mx::Shape out_sh = finalize ? mx::Shape{t_len, num_q_heads, head_dim} : mx::Shape{1};
    // TG = {32, t_len, 1} for t_len <= 8 so all Verify queries share KV in L1 with 0 barriers.
    const int sg_y = std::min(t_len, 8);
    return kernel(
        {q, r, sink, rel_proj_t, k_buf, v_buf, params},
        {ml_sh, ml_sh, acc_sh, out_sh},
        {mx::float32, mx::float32, mx::float32, mx::bfloat16},
        {32 * num_splits, sg_y * num_kv_heads, 1}, {32, sg_y, 1},
        {{"HEAD_DIM", head_dim}, {"D_REL", d_rel}, {"GQA_RATIO", gqa_ratio},
         {"IS_RING", is_ring}, {"CAUSAL", causal}, {"HAS_REL_BIAS", has_rel_bias},
         {"HAS_SINK", has_sink}, {"FINALIZE", finalize}},
        std::nullopt, false, {});
}

// Pass 2: Strict ascending split merge kernel (0-ULP across W=1, W=4, Verify, and paging).
inline Array decode_split_pass2_metal(
    const Array& m_all, const Array& l_all, const Array& acc_all, const Array& sink,
    int total_splits, int t_len, int num_q_heads, int head_dim, bool has_sink) {
    if (head_dim != 32 && head_dim != 128) {
        throw std::invalid_argument("Inkling2 decode attention requires head_dim 32 or 128");
    }
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_decode_split_p2",
        {"m_all", "l_all", "acc_all", "sink", "params"},
        {"out_bf16"},
        R"metal(
        constexpr int ELEMS = HEAD_DIM / 32;
        const int total_splits = params[0];
        const int t_len = params[1];
        const int num_q_heads = params[2];

        const int lid = int(thread_index_in_simdgroup);
        const int h_q = int(threadgroup_position_in_grid.y);
        const int qi = int(threadgroup_position_in_grid.z);
        if (qi >= t_len || h_q >= num_q_heads) return;

        const size_t qh_idx = size_t(qi) * num_q_heads + h_q;
        float m_run = HAS_SINK ? float(sink[qh_idx]) : -INFINITY;
        float l_run = HAS_SINK ? 1.0f : 0.0f;
        float4 acc4 = float4(0.0f);
        float acc1 = 0.0f;

        const size_t split_stride = size_t(t_len) * num_q_heads;
        for (int s = 0; s < total_splits; ++s) {
            const size_t idx = size_t(s) * split_stride + qh_idx;
            const float ls = l_all[idx];
            if (ls <= 0.0f) continue;
            const float ms = m_all[idx];
            const float m_new = max(m_run, ms);
            const float a0 = (l_run > 0.0f) ? exp(m_run - m_new) : 0.0f;
            const float a1 = exp(ms - m_new);
            l_run = l_run * a0 + ls * a1;
            const device float* ap = acc_all + idx * HEAD_DIM;
            if constexpr (ELEMS == 4) {
                const float4 av = float4(ap[lid * 4 + 0], ap[lid * 4 + 1],
                                         ap[lid * 4 + 2], ap[lid * 4 + 3]);
                acc4 = acc4 * a0 + av * a1;
            } else {
                acc1 = acc1 * a0 + ap[lid] * a1;
            }
            m_run = m_new;
        }

        const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        device bfloat16_t* out_ptr = out_bf16 + qh_idx * HEAD_DIM;
        if constexpr (ELEMS == 4) {
            store_bf16_quad(out_ptr + lid * 4, acc4 * inv_l);
        } else {
            out_ptr[lid] = bfloat16_t(acc1 * inv_l);
        }
        )metal",
        kDecodeVecHeader, true);

    const int32_t params_buf[] = {total_splits, t_len, num_q_heads};
    Array params(params_buf, {3}, mx::int32);
    return kernel(
        {m_all, l_all, acc_all, sink, params},
        {{t_len, num_q_heads, head_dim}}, {mx::bfloat16},
        {32, num_q_heads, t_len}, {32, 1, 1},
        {{"HEAD_DIM", head_dim}, {"HAS_SINK", has_sink}},
        std::nullopt, false, {})[0];
}

// Single-launch multi-lane SWA decode kernel for B = 2..4 lanes (1 token per lane).
// Preserves exact 0-ULP parity with B = 1 by using identical absolute 256-row split boundaries.
inline std::vector<Array> decode_swa_batch_pass1_metal(
    const Array& q_all, const Array& r_all, const Array& sink_all, const Array& rel_proj_t,
    const std::array<Array, 4>& k_rings, const std::array<Array, 4>& v_rings,
    const std::array<int, 4>& start_pos_arr, const std::array<int, 4>& base_pos_arr,
    const std::array<int, 4>& valid_k_arr, int batch_size, int ring_cap,
    int window_size, int rel_extent, int max_splits,
    int head_dim, int d_rel, int gqa_ratio, bool finalize) {
    if (head_dim != 32 && head_dim != 128) {
        throw std::invalid_argument("Inkling2 decode attention requires head_dim 32 or 128");
    }
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_swa_batch_p1",
        {"q", "r", "sink", "rel_proj_t",
         "k0", "v0", "k1", "v1", "k2", "v2", "k3", "v3",
         "lane_meta", "params"},
        {"m_part", "l_part", "acc_part", "out_bf16"},
        R"metal(
        constexpr int ELEMS = HEAD_DIM / 32;
        const int batch_size = params[0];
        const int num_q_heads = params[1];
        const int num_kv_heads = params[2];
        const int ring_cap = params[3];
        const int window_size = params[4];
        const int rel_extent = params[5];
        const int max_splits = params[6];

        const int lid = int(thread_index_in_simdgroup);
        const int split_id = int(threadgroup_position_in_grid.x);
        const int kv_h = int(threadgroup_position_in_grid.y);
        const int lane = int(threadgroup_position_in_grid.z);
        if (lane >= batch_size || kv_h >= num_kv_heads || split_id >= max_splits) return;

        const int p_q = lane_meta[lane * 3 + 0];
        const int base_pos = lane_meta[lane * 3 + 1];
        const int valid_k = lane_meta[lane * 3 + 2];

        const int split_lo = base_pos + split_id * 256;
        const int k_lo = max(split_lo, max(0, p_q - window_size + 1));
        const int k_hi = min(min(split_lo + 255, base_pos + valid_k - 1), p_q);

        const device bfloat16_t* k_buf = (lane == 0) ? k0 : ((lane == 1) ? k1 : ((lane == 2) ? k2 : k3));
        const device bfloat16_t* v_buf = (lane == 0) ? v0 : ((lane == 1) ? v1 : ((lane == 2) ? v2 : v3));

        float4 q4[GQA_RATIO];
        float q1[GQA_RATIO];
        float r_reg[GQA_RATIO];
        float m_run[GQA_RATIO];
        float l_run[GQA_RATIO];
        float4 acc4[GQA_RATIO];
        float acc1[GQA_RATIO];

        #pragma unroll
        for (int g = 0; g < GQA_RATIO; ++g) {
            const int h_q = kv_h * GQA_RATIO + g;
            const size_t qh_idx = size_t(lane) * num_q_heads + h_q;
            const device bfloat16_t* q_ptr = q + qh_idx * HEAD_DIM;
            if constexpr (ELEMS == 4) {
                q4[g] = load_bf16_quad(q_ptr + lid * 4);
                acc4[g] = float4(0.0f);
            } else {
                q1[g] = float(q_ptr[lid]);
                acc1[g] = 0.0f;
            }
            r_reg[g] = (lid < D_REL) ? float(r[qh_idx * D_REL + lid]) : 0.0f;
            m_run[g] = -INFINITY;
            l_run[g] = 0.0f;
        }

        const float inv_sqrt_d = rsqrt(float(HEAD_DIM));
        const size_t kv_row_stride = size_t(num_kv_heads) * HEAD_DIM;
        const size_t kv_head_off = size_t(kv_h) * HEAD_DIM;

        for (int p_k = k_lo; p_k <= k_hi; ++p_k) {
            const int phys_row = p_k % ring_cap;
            const size_t kv_off = size_t(phys_row) * kv_row_stride + kv_head_off;
            float4 kv4_k = float4(0.0f);
            float4 kv4_v = float4(0.0f);
            float kv1_k = 0.0f;
            float kv1_v = 0.0f;
            if constexpr (ELEMS == 4) {
                kv4_k = load_bf16_quad(k_buf + kv_off + lid * 4);
                kv4_v = load_bf16_quad(v_buf + kv_off + lid * 4);
            } else {
                kv1_k = float(k_buf[kv_off + lid]);
                kv1_v = float(v_buf[kv_off + lid]);
            }
            const int dist = p_q - p_k;
            const bool in_rel = (dist >= 0 && dist < rel_extent);
            const float rp_val = (in_rel && lid < D_REL)
                ? float(rel_proj_t[size_t(dist) * D_REL + lid]) : 0.0f;

            #pragma unroll
            for (int g = 0; g < GQA_RATIO; ++g) {
                float qk;
                if constexpr (ELEMS == 4) {
                    qk = simd_sum(dot(q4[g], kv4_k)) * inv_sqrt_d;
                } else {
                    qk = simd_sum(q1[g] * kv1_k) * inv_sqrt_d;
                }
                if (in_rel) {
                    qk += simd_sum(r_reg[g] * rp_val);
                }
                const float m_old = m_run[g];
                const float m_new = max(m_old, qk);
                const float alpha = (l_run[g] > 0.0f) ? exp(m_old - m_new) : 0.0f;
                const float p_w = exp(qk - m_new);
                l_run[g] = l_run[g] * alpha + p_w;
                if constexpr (ELEMS == 4) {
                    acc4[g] = acc4[g] * alpha + p_w * kv4_v;
                } else {
                    acc1[g] = acc1[g] * alpha + p_w * kv1_v;
                }
                m_run[g] = m_new;
            }
        }

        if constexpr (FINALIZE) {
            #pragma unroll
            for (int g = 0; g < GQA_RATIO; ++g) {
                const int h_q = kv_h * GQA_RATIO + g;
                const size_t qh_idx = size_t(lane) * num_q_heads + h_q;
                const float ms = m_run[g];
                const float ls = l_run[g];
                const float m_sink = float(sink[qh_idx]);
                float l_fin = 1.0f;
                if (ls > 0.0f) {
                    const float m_new = max(m_sink, ms);
                    const float a0 = exp(m_sink - m_new);
                    const float a1 = exp(ms - m_new);
                    l_fin = a0 + ls * a1;
                    if constexpr (ELEMS == 4) {
                        acc4[g] = float4(0.0f) + acc4[g] * a1;
                    } else {
                        acc1[g] = 0.0f + acc1[g] * a1;
                    }
                }
                const float inv_l = (l_fin > 0.0f) ? (1.0f / l_fin) : 0.0f;
                device bfloat16_t* out_ptr = out_bf16 + qh_idx * HEAD_DIM;
                if constexpr (ELEMS == 4) {
                    store_bf16_quad(out_ptr + lid * 4, acc4[g] * inv_l);
                } else {
                    out_ptr[lid] = bfloat16_t(acc1[g] * inv_l);
                }
            }
        } else {
            #pragma unroll
            for (int g = 0; g < GQA_RATIO; ++g) {
                const int h_q = kv_h * GQA_RATIO + g;
                const size_t idx = (size_t(split_id) * batch_size + lane) * num_q_heads + h_q;
                if (lid == 0) {
                    m_part[idx] = m_run[g];
                    l_part[idx] = l_run[g];
                }
                device float* acc_ptr = acc_part + idx * HEAD_DIM;
                if constexpr (ELEMS == 4) {
                    acc_ptr[lid * 4 + 0] = acc4[g].x;
                    acc_ptr[lid * 4 + 1] = acc4[g].y;
                    acc_ptr[lid * 4 + 2] = acc4[g].z;
                    acc_ptr[lid * 4 + 3] = acc4[g].w;
                } else {
                    acc_ptr[lid] = acc1[g];
                }
            }
        }
        )metal",
        kDecodeVecHeader, true);

    const int num_q_heads = q_all.shape(1);
    const int num_kv_heads = k_rings[0].shape(1);
    int32_t meta_buf[12];
    for (int i = 0; i < 4; ++i) {
        meta_buf[i * 3 + 0] = start_pos_arr[static_cast<size_t>(i)];
        meta_buf[i * 3 + 1] = base_pos_arr[static_cast<size_t>(i)];
        meta_buf[i * 3 + 2] = valid_k_arr[static_cast<size_t>(i)];
    }
    const int32_t params_buf[] = {
        batch_size, num_q_heads, num_kv_heads, ring_cap, window_size, rel_extent, max_splits
    };
    Array lane_meta(meta_buf, {12}, mx::int32);
    Array params(params_buf, {7}, mx::int32);
    const mx::Shape ml_sh = finalize ? mx::Shape{1} : mx::Shape{max_splits, batch_size, num_q_heads};
    const mx::Shape acc_sh = finalize ? mx::Shape{1} : mx::Shape{max_splits, batch_size, num_q_heads, head_dim};
    const mx::Shape out_sh = finalize ? mx::Shape{batch_size, num_q_heads, head_dim} : mx::Shape{1};
    return kernel(
        {q_all, r_all, sink_all, rel_proj_t,
         k_rings[0], v_rings[0], k_rings[1], v_rings[1],
         k_rings[2], v_rings[2], k_rings[3], v_rings[3],
         lane_meta, params},
        {ml_sh, ml_sh, acc_sh, out_sh},
        {mx::float32, mx::float32, mx::float32, mx::bfloat16},
        {32 * max_splits, num_kv_heads, batch_size}, {32, 1, 1},
        {{"HEAD_DIM", head_dim}, {"D_REL", d_rel}, {"GQA_RATIO", gqa_ratio},
         {"FINALIZE", finalize}},
        std::nullopt, false, {});
}

}  // namespace attn_decode_detail

// SWA-1040 ring decode / verify attention (q_len >= 1, 0-ULP across q_len = 1..8 and W = 1..4).
inline Array inkling2_swa_attention_decode(const Array& q, const Array& r, const Array& sink,
                                           const Array& rel_proj_t, const SwaRingKvCache& ring,
                                           int start_pos, int window_size, int rel_extent,
                                           int head_dim, int d_rel) {
    const int t_len = q.shape(0);
    const int num_q_heads = q.shape(1);
    const int num_kv_heads = ring.num_kv_heads();
    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int min_k = std::max(0, start_pos - window_size + 1);
    const int max_k = start_pos + t_len - 1;
    const int base_block = min_k / kDecodeSplitBlockK;
    const int end_block = max_k / kDecodeSplitBlockK;
    const int base_pos = base_block * kDecodeSplitBlockK;
    const int num_splits = end_block - base_block + 1;
    const int valid_k_rows = max_k - base_pos + 1;

    // For t_len > 8 (e.g. exact-mode synthetic prefill), process in chunks of 8 queries
    // so TG stays <= 256 threads and matches q_len = 1 at 0 ULP.
    if (t_len > 8) {
        std::vector<Array> chunks;
        for (int off = 0; off < t_len; off += 8) {
            const int take = std::min(8, t_len - off);
            chunks.push_back(inkling2_swa_attention_decode(
                mx::slice(q, {off, 0, 0}, {off + take, num_q_heads, head_dim}),
                mx::slice(r, {off, 0, 0}, {off + take, num_q_heads, d_rel}),
                mx::slice(sink, {off, 0}, {off + take, num_q_heads}),
                rel_proj_t, ring, start_pos + off, window_size, rel_extent, head_dim, d_rel));
        }
        return mx::concatenate(chunks, 0);
    }

    if (num_splits == 1) {
        return attn_decode_detail::decode_split_pass1_metal(
            q, r, sink, rel_proj_t, ring.raw_k(), ring.raw_v(),
            start_pos, base_pos, base_pos, valid_k_rows, ring.ring_capacity(),
            window_size, rel_extent, 1, head_dim, d_rel, gqa_ratio,
            true, true, true, true, true)[3];
    }
    auto p1 = attn_decode_detail::decode_split_pass1_metal(
        q, r, sink, rel_proj_t, ring.raw_k(), ring.raw_v(),
        start_pos, base_pos, base_pos, valid_k_rows, ring.ring_capacity(),
        window_size, rel_extent, num_splits, head_dim, d_rel, gqa_ratio,
        true, true, true, true, false);
    return attn_decode_detail::decode_split_pass2_metal(
        p1[0], p1[1], p1[2], sink, num_splits, t_len, num_q_heads, head_dim, true);
}

// Linear SWA decode/exact-prefill over a contiguous [hist + chunk, num_kv, head_dim]
// buffer starting at lin_base_pos (0-ULP identical to single-token ring decode).
inline Array inkling2_swa_attention_linear_decode(const Array& q, const Array& r, const Array& sink,
                                                  const Array& rel_proj_t,
                                                  const Array& k_lin, const Array& v_lin,
                                                  int start_pos, int lin_base_pos,
                                                  int window_size, int rel_extent,
                                                  int head_dim, int d_rel) {
    const int t_len = q.shape(0);
    const int num_q_heads = q.shape(1);
    const int num_kv_heads = k_lin.shape(1);
    const int gqa_ratio = num_q_heads / num_kv_heads;

    if (t_len > 8) {
        std::vector<Array> chunks;
        for (int off = 0; off < t_len; off += 8) {
            const int take = std::min(8, t_len - off);
            chunks.push_back(inkling2_swa_attention_linear_decode(
                mx::slice(q, {off, 0, 0}, {off + take, num_q_heads, head_dim}),
                mx::slice(r, {off, 0, 0}, {off + take, num_q_heads, d_rel}),
                mx::slice(sink, {off, 0}, {off + take, num_q_heads}),
                rel_proj_t, k_lin, v_lin, start_pos + off, lin_base_pos,
                window_size, rel_extent, head_dim, d_rel));
        }
        return mx::concatenate(chunks, 0);
    }

    const int min_k = std::max(lin_base_pos, std::max(0, start_pos - window_size + 1));
    const int max_k = start_pos + t_len - 1;
    const int base_block = min_k / kDecodeSplitBlockK;
    const int end_block = max_k / kDecodeSplitBlockK;
    const int split_base = base_block * kDecodeSplitBlockK;
    const int num_splits = end_block - base_block + 1;
    const int valid_k_rows = k_lin.shape(0);

    if (num_splits == 1) {
        return attn_decode_detail::decode_split_pass1_metal(
            q, r, sink, rel_proj_t, k_lin, v_lin,
            start_pos, lin_base_pos, split_base, valid_k_rows, 0,
            window_size, rel_extent, 1, head_dim, d_rel, gqa_ratio,
            false, true, true, true, true)[3];
    }
    auto p1 = attn_decode_detail::decode_split_pass1_metal(
        q, r, sink, rel_proj_t, k_lin, v_lin,
        start_pos, lin_base_pos, split_base, valid_k_rows, 0,
        window_size, rel_extent, num_splits, head_dim, d_rel, gqa_ratio,
        false, true, true, true, false);
    return attn_decode_detail::decode_split_pass2_metal(
        p1[0], p1[1], p1[2], sink, num_splits, t_len, num_q_heads, head_dim, true);
}

// Global-4096 paged decode / verify attention (2-Pass Split-K across all active pages).
inline Array inkling2_global_attention_decode(const Array& q, const Array& r, const Array& sink,
                                              const Array& rel_proj_t, const PagedKvPool& pool,
                                              int start_pos, int total_len, int rel_extent,
                                              int head_dim, int d_rel) {
    const int t_len = q.shape(0);
    const int num_q_heads = q.shape(1);
    const int num_kv_heads = pool.num_kv_heads();
    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int max_q_pos = start_pos + t_len - 1;
    const int page_rows = pool.page_rows();
    const int active_pages = (std::min(total_len, max_q_pos + 1) + page_rows - 1) / page_rows;

    if (t_len > 8) {
        std::vector<Array> chunks;
        for (int off = 0; off < t_len; off += 8) {
            const int take = std::min(8, t_len - off);
            chunks.push_back(inkling2_global_attention_decode(
                mx::slice(q, {off, 0, 0}, {off + take, num_q_heads, head_dim}),
                mx::slice(r, {off, 0, 0}, {off + take, num_q_heads, d_rel}),
                mx::slice(sink, {off, 0}, {off + take, num_q_heads}),
                rel_proj_t, pool, start_pos + off, total_len, rel_extent, head_dim, d_rel));
        }
        return mx::concatenate(chunks, 0);
    }

    if (active_pages <= 0) {
        return mx::zeros({t_len, num_q_heads, head_dim}, mx::bfloat16);
    }

    // Fast single-split path when total active rows fit in one 256-row block.
    if (active_pages == 1) {
        const int valid_rows = pool.page_valid_rows(0, std::min(total_len, max_q_pos + 1));
        const int splits = (valid_rows + kDecodeSplitBlockK - 1) / kDecodeSplitBlockK;
        const auto& raw = pool.raw_page(0);
        const bool is_remote = (valid_rows - 1 <= start_pos - rel_extent);
        if (splits == 1) {
            return attn_decode_detail::decode_split_pass1_metal(
                q, r, sink, rel_proj_t, raw.k, raw.v,
                start_pos, 0, 0, valid_rows, 0, 0, rel_extent, 1,
                head_dim, d_rel, gqa_ratio,
                false, true, !is_remote, true, true)[3];
        }
        auto p1 = attn_decode_detail::decode_split_pass1_metal(
            q, r, sink, rel_proj_t, raw.k, raw.v,
            start_pos, 0, 0, valid_rows, 0, 0, rel_extent, splits,
            head_dim, d_rel, gqa_ratio,
            false, true, !is_remote, true, false);
        return attn_decode_detail::decode_split_pass2_metal(
            p1[0], p1[1], p1[2], sink, splits, t_len, num_q_heads, head_dim, true);
    }

    std::vector<Array> m_parts;
    std::vector<Array> l_parts;
    std::vector<Array> acc_parts;
    m_parts.reserve(static_cast<size_t>(active_pages));
    l_parts.reserve(static_cast<size_t>(active_pages));
    acc_parts.reserve(static_cast<size_t>(active_pages));
    int total_splits = 0;

    for (int p = 0; p < active_pages; ++p) {
        const int page_start = p * page_rows;
        const int valid_rows = pool.page_valid_rows(static_cast<size_t>(p),
                                                    std::min(total_len, max_q_pos + 1));
        if (valid_rows <= 0) break;
        const int page_end = page_start + valid_rows - 1;
        const bool is_remote = (page_end <= start_pos - rel_extent);
        const int splits = (valid_rows + kDecodeSplitBlockK - 1) / kDecodeSplitBlockK;
        const auto& raw = pool.raw_page(static_cast<size_t>(p));

        auto p1 = attn_decode_detail::decode_split_pass1_metal(
            q, r, sink, rel_proj_t, raw.k, raw.v,
            start_pos, page_start, page_start, valid_rows, 0, 0, rel_extent, splits,
            head_dim, d_rel, gqa_ratio,
            false, true, !is_remote, true, false);
        m_parts.push_back(std::move(p1[0]));
        l_parts.push_back(std::move(p1[1]));
        acc_parts.push_back(std::move(p1[2]));
        total_splits += splits;
    }

    Array m_all = m_parts.size() == 1 ? m_parts[0] : mx::concatenate(m_parts, 0);
    Array l_all = l_parts.size() == 1 ? l_parts[0] : mx::concatenate(l_parts, 0);
    Array acc_all = acc_parts.size() == 1 ? acc_parts[0] : mx::concatenate(acc_parts, 0);
    return attn_decode_detail::decode_split_pass2_metal(
        m_all, l_all, acc_all, sink, total_splits, t_len, num_q_heads, head_dim, true);
}

// Multi-lane batched SWA decode (B = 1..4, 1 token per lane, single kernel launch).
inline Array inkling2_swa_attention_batch(const Array& q_all, const Array& r_all,
                                          const Array& sink_all, const Array& rel_proj_t,
                                          std::span<const SwaRingKvCache* const> rings,
                                          std::span<const int> start_positions,
                                          int window_size, int rel_extent,
                                          int head_dim, int d_rel) {
    const int b = static_cast<int>(rings.size());
    if (b <= 0 || static_cast<int>(start_positions.size()) != b) {
        throw std::invalid_argument("invalid Inkling2 SWA batch arguments");
    }
    if (b == 1) {
        return inkling2_swa_attention_decode(
            q_all, r_all, sink_all, rel_proj_t, *rings[0],
            start_positions[0], window_size, rel_extent, head_dim, d_rel);
    }
    if (b > 4) {
        std::vector<Array> out_lanes;
        out_lanes.reserve(static_cast<size_t>(b));
        const int num_q = q_all.shape(1);
        for (int i = 0; i < b; ++i) {
            out_lanes.push_back(inkling2_swa_attention_decode(
                mx::slice(q_all, {i, 0, 0}, {i + 1, num_q, head_dim}),
                mx::slice(r_all, {i, 0, 0}, {i + 1, num_q, d_rel}),
                mx::slice(sink_all, {i, 0}, {i + 1, num_q}),
                rel_proj_t, *rings[static_cast<size_t>(i)],
                start_positions[static_cast<size_t>(i)], window_size, rel_extent, head_dim, d_rel));
        }
        return mx::concatenate(out_lanes, 0);
    }

    const int num_q_heads = q_all.shape(1);
    const int num_kv_heads = rings[0]->num_kv_heads();
    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int ring_cap = rings[0]->ring_capacity();

    std::array<Array, 4> k_arr = {rings[0]->raw_k(), rings[0]->raw_k(), rings[0]->raw_k(), rings[0]->raw_k()};
    std::array<Array, 4> v_arr = {rings[0]->raw_v(), rings[0]->raw_v(), rings[0]->raw_v(), rings[0]->raw_v()};
    std::array<int, 4> sp_arr = {0, 0, 0, 0};
    std::array<int, 4> bp_arr = {0, 0, 0, 0};
    std::array<int, 4> vk_arr = {0, 0, 0, 0};
    int max_splits = 1;

    for (int i = 0; i < b; ++i) {
        const size_t idx = static_cast<size_t>(i);
        k_arr[idx] = rings[idx]->raw_k();
        v_arr[idx] = rings[idx]->raw_v();
        const int p_q = start_positions[idx];
        const int min_k = std::max(0, p_q - window_size + 1);
        const int base_block = min_k / kDecodeSplitBlockK;
        const int end_block = p_q / kDecodeSplitBlockK;
        sp_arr[idx] = p_q;
        bp_arr[idx] = base_block * kDecodeSplitBlockK;
        vk_arr[idx] = p_q - bp_arr[idx] + 1;
        max_splits = std::max(max_splits, end_block - base_block + 1);
    }

    if (max_splits == 1) {
        return attn_decode_detail::decode_swa_batch_pass1_metal(
            q_all, r_all, sink_all, rel_proj_t, k_arr, v_arr,
            sp_arr, bp_arr, vk_arr, b, ring_cap, window_size, rel_extent, 1,
            head_dim, d_rel, gqa_ratio, true)[3];
    }
    auto p1 = attn_decode_detail::decode_swa_batch_pass1_metal(
        q_all, r_all, sink_all, rel_proj_t, k_arr, v_arr,
        sp_arr, bp_arr, vk_arr, b, ring_cap, window_size, rel_extent, max_splits,
        head_dim, d_rel, gqa_ratio, false);
    return attn_decode_detail::decode_split_pass2_metal(
        p1[0], p1[1], p1[2], sink_all, max_splits, b, num_q_heads, head_dim, true);
}

// Multi-lane batched Global decode (B = 1..4, 1 token per lane, 0-ULP vs B = 1).
inline Array inkling2_global_attention_batch(const Array& q_all, const Array& r_all,
                                             const Array& sink_all, const Array& rel_proj_t,
                                             std::span<const PagedKvPool* const> pools,
                                             std::span<const int> start_positions,
                                             std::span<const int> total_lens,
                                             int rel_extent, int head_dim, int d_rel) {
    const int b = static_cast<int>(pools.size());
    if (b <= 0 || static_cast<int>(start_positions.size()) != b ||
        static_cast<int>(total_lens.size()) != b) {
        throw std::invalid_argument("invalid Inkling2 Global batch arguments");
    }
    if (b == 1) {
        return inkling2_global_attention_decode(
            q_all, r_all, sink_all, rel_proj_t, *pools[0],
            start_positions[0], total_lens[0], rel_extent, head_dim, d_rel);
    }
    const int num_q = q_all.shape(1);
    std::vector<Array> out_lanes;
    out_lanes.reserve(static_cast<size_t>(b));
    for (int i = 0; i < b; ++i) {
        const size_t idx = static_cast<size_t>(i);
        out_lanes.push_back(inkling2_global_attention_decode(
            mx::slice(q_all, {i, 0, 0}, {i + 1, num_q, head_dim}),
            mx::slice(r_all, {i, 0, 0}, {i + 1, num_q, d_rel}),
            mx::slice(sink_all, {i, 0}, {i + 1, num_q}),
            rel_proj_t, *pools[idx], start_positions[idx], total_lens[idx],
            rel_extent, head_dim, d_rel));
    }
    return mx::concatenate(out_lanes, 0);
}

// Unified Split-K BF16 non-causal attention for DSpark MTP (CAUSAL=false, HAS_REL_BIAS=false,
// HAS_SINK=false). Zero FP32 KV conversion and zero GQA broadcast copies.
inline Array inkling2_mtp_attention_splitk(const Array& q,
                                           const std::vector<std::pair<Array, Array>>& kv_chunks,
                                           int num_q_heads, int num_kv_heads, int head_dim) {
    const int b_len = q.shape(0);
    const int gqa_ratio = num_q_heads / num_kv_heads;
    Array dummy_bf16 = mx::zeros({1}, mx::bfloat16);

    std::vector<Array> m_parts;
    std::vector<Array> l_parts;
    std::vector<Array> acc_parts;
    int total_splits = 0;

    for (const auto& [k_chunk, v_chunk] : kv_chunks) {
        const int k_len = k_chunk.shape(0);
        if (k_len <= 0) continue;
        Array kc = k_chunk.flags().row_contiguous ? k_chunk : mx::contiguous(k_chunk);
        Array vc = v_chunk.flags().row_contiguous ? v_chunk : mx::contiguous(v_chunk);
        const int splits = (k_len + kDecodeSplitBlockK - 1) / kDecodeSplitBlockK;

        if (kv_chunks.size() == 1 && splits == 1) {
            return attn_decode_detail::decode_split_pass1_metal(
                q, dummy_bf16, dummy_bf16, dummy_bf16, kc, vc,
                0, 0, 0, k_len, 0, 0, 0, 1,
                head_dim, 1, gqa_ratio,
                false, false, false, false, true)[3];
        }

        auto p1 = attn_decode_detail::decode_split_pass1_metal(
            q, dummy_bf16, dummy_bf16, dummy_bf16, kc, vc,
            0, 0, 0, k_len, 0, 0, 0, splits,
            head_dim, 1, gqa_ratio,
            false, false, false, false, false);
        m_parts.push_back(std::move(p1[0]));
        l_parts.push_back(std::move(p1[1]));
        acc_parts.push_back(std::move(p1[2]));
        total_splits += splits;
    }

    if (total_splits == 0) {
        return mx::zeros({b_len, num_q_heads, head_dim}, mx::bfloat16);
    }

    Array m_all = m_parts.size() == 1 ? m_parts[0] : mx::concatenate(m_parts, 0);
    Array l_all = l_parts.size() == 1 ? l_parts[0] : mx::concatenate(l_parts, 0);
    Array acc_all = acc_parts.size() == 1 ? acc_parts[0] : mx::concatenate(acc_parts, 0);
    return attn_decode_detail::decode_split_pass2_metal(
        m_all, l_all, acc_all, dummy_bf16, total_splits, b_len, num_q_heads, head_dim, false);
}

}  // namespace vf::inkling2
