#pragma once

// Inkling-2 high-throughput decode, verify, and MTP attention kernels:
// - 1-simdgroup zero-barrier 3-GQA-head register-resident kernel using 64-bit
//   vectorized BF16 loads (ushort4) and inline D_REL dot product via simd_sum
// - Fixed BLOCK_K = 256 2-pass Split-K with strict ascending split merge,
//   guaranteeing 0-ULP parity across W=1, W=4, Verify (q_len <= 8), and
//   page_rows boundaries
// - Batched SWA and global decode with direct KV page binding
// - Unified non-causal Split-K path for DSpark MTP (no FP32 KV copy or GQA broadcast)

#include "inkling2_state.hpp"
#include "metal_kernel.hpp"
#include "stream_sync.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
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
inline float4 load_bf16_quad_safe(const device bfloat16_t* p, bool aligned8) {
    if (aligned8) {
        return load_bf16_quad(p);
    }
    return float4(float(p[0]), float(p[1]), float(p[2]), float(p[3]));
}
inline void store_bf16_quad(device bfloat16_t* p, float4 v) {
    ushort4 raw = ushort4(as_type<ushort>(bfloat(v.x)),
                          as_type<ushort>(bfloat(v.y)),
                          as_type<ushort>(bfloat(v.z)),
                          as_type<ushort>(bfloat(v.w)));
    *reinterpret_cast<device ushort4*>(p) = raw;
}
)metal";

inline constexpr char kDecodeSplitPass1Declarations[] = R"metal(
        constexpr int ELEMS = HEAD_DIM / 32;
        const int t_len = params[0];
        const int num_q_heads = params[1];
        const int num_kv_heads = params[2];
        const int start_pos = params[3];
)metal";
inline constexpr char kDecodeSplitPass1Grid[] = R"metal(        const int ring_cap = params[7];
        const int window_size = params[8];
        const int rel_extent = params[9];
        const int num_splits = params[10];

        const int lid = int(thread_index_in_simdgroup);
        const int qi = int(simdgroup_index_in_threadgroup);
        const int split_id = int(threadgroup_position_in_grid.x);
        const int kv_h = int(threadgroup_position_in_grid.y);
        if (qi >= t_len || kv_h >= num_kv_heads || split_id >= num_splits) return;

        const int p_q = start_pos + qi;
)metal";
inline constexpr char kDecodeSplitPass1Loop[] = R"metal(        const int split_hi_raw = split_lo + 255;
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
        )metal";

inline constexpr char kDecodeSplitPass1Store[] = R"metal(        if constexpr (FINALIZE) {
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
        )metal";

inline constexpr char kDecodeSplitPass1PackedStore[] = R"metal(        #pragma unroll
        for (int g = 0; g < GQA_RATIO; ++g) {
            const int h_q = kv_h * GQA_RATIO + g;
            const size_t idx = (size_t(split_id) * t_len + qi) * num_q_heads + h_q;
            device float* dst = partials + idx * (HEAD_DIM + 4);
            if (lid == 0) {
                dst[HEAD_DIM] = m_run[g];
                dst[HEAD_DIM + 1] = l_run[g];
            }
            if constexpr (ELEMS == 4) {
                reinterpret_cast<device float4*>(dst)[lid] = acc4[g];
            } else {
                dst[lid] = acc1[g];
            }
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
        std::string(kDecodeSplitPass1Declarations) + R"metal(        const int base_pos = params[4];
        const int split_base = params[5];
        const int valid_k_rows = params[6];
)metal" + kDecodeSplitPass1Grid + R"metal(        const int split_lo = split_base + split_id * 256;
)metal" + kDecodeSplitPass1Loop + kDecodeSplitPass1Store,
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
template <bool Prefetch = false>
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
        int s = 0;
        if constexpr (PREFETCH) {
            // Issue independent loads together but fold every split in order.
            constexpr int group = 8;
            for (; s + group <= total_splits; s += group) {
                float group_m[group];
                float group_l[group];
                float4 group_acc[group];
                #pragma clang loop unroll(full)
                for (int j = 0; j < group; ++j) {
                    const size_t idx = size_t(s + j) * split_stride + qh_idx;
                    group_m[j] = m_all[idx];
                    group_l[j] = l_all[idx];
                    const device float* ap = acc_all + idx * HEAD_DIM;
                    group_acc[j] = float4(ap[lid * 4 + 0], ap[lid * 4 + 1],
                                          ap[lid * 4 + 2], ap[lid * 4 + 3]);
                }
                #pragma clang loop unroll(full)
                for (int j = 0; j < group; ++j) {
                    const float ls = group_l[j];
                    if (ls <= 0.0f) continue;
                    const float ms = group_m[j];
                    const float m_new = max(m_run, ms);
                    const float a0 = (l_run > 0.0f) ? exp(m_run - m_new) : 0.0f;
                    const float a1 = exp(ms - m_new);
                    l_run = l_run * a0 + ls * a1;
                    acc4 = acc4 * a0 + group_acc[j] * a1;
                    m_run = m_new;
                }
            }
        }
        for (; s < total_splits; ++s) {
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
        {{"HEAD_DIM", head_dim}, {"HAS_SINK", has_sink}, {"PREFETCH", Prefetch && head_dim == 128}},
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

// Single-launch multi-lane variable-length SWA verify kernel (B = 2..4, total_q <= 16).
// Preserves exact 0-ULP parity with single-lane inkling2_swa_attention_decode by using
// identical absolute 256-row split boundaries per query row.
inline std::vector<Array> decode_swa_verify_batch_pass1_metal(
    const Array& q_all, const Array& r_all, const Array& sink_all, const Array& rel_proj_t,
    const std::array<Array, 4>& k_rings, const std::array<Array, 4>& v_rings,
    const Array& row_meta, int total_q, int ring_cap,
    int window_size, int rel_extent, int max_splits,
    int head_dim, int d_rel, int gqa_ratio, bool finalize) {
    if (head_dim != 32 && head_dim != 128) {
        throw std::invalid_argument("Inkling2 decode attention requires head_dim 32 or 128");
    }
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_swa_verify_batch_p1",
        {"q", "r", "sink", "rel_proj_t",
         "k0", "v0", "k1", "v1", "k2", "v2", "k3", "v3",
         "row_meta", "params"},
        {"m_part", "l_part", "acc_part", "out_bf16"},
        R"metal(
        constexpr int ELEMS = HEAD_DIM / 32;
        const int total_q = params[0];
        const int num_q_heads = params[1];
        const int num_kv_heads = params[2];
        const int ring_cap = params[3];
        const int window_size = params[4];
        const int rel_extent = params[5];
        const int max_splits = params[6];

        const int lid = int(thread_index_in_simdgroup);
        const int kv_h = int(threadgroup_position_in_grid.x);
        const int q_row = int(threadgroup_position_in_grid.y);
        const int split_id = int(threadgroup_position_in_grid.z);
        if (q_row >= total_q || kv_h >= num_kv_heads || split_id >= max_splits) return;

        const int lane = row_meta[q_row * 4 + 0];
        const int p_q = row_meta[q_row * 4 + 1];
        const int base_pos = row_meta[q_row * 4 + 2];
        const int valid_k = row_meta[q_row * 4 + 3];

        const int split_lo = base_pos + split_id * 256;
        const int k_lo = max(split_lo, max(0, p_q - window_size + 1));
        const int k_hi = min(min(split_lo + 255, base_pos + valid_k - 1), p_q);

        const device bfloat16_t* k_buf = (lane == 0) ? k0 : ((lane == 1) ? k1 : ((lane == 2) ? k2 : k3));
        const device bfloat16_t* v_buf = (lane == 0) ? v0 : ((lane == 1) ? v1 : ((lane == 2) ? v2 : v3));
        const bool q_aligned8 = (uintptr_t(q) & 7u) == 0u;
        const bool k_aligned8 = (uintptr_t(k_buf) & 7u) == 0u;
        const bool v_aligned8 = (uintptr_t(v_buf) & 7u) == 0u;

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
            const size_t qh_idx = size_t(q_row) * num_q_heads + h_q;
            const device bfloat16_t* q_ptr = q + qh_idx * HEAD_DIM;
            if constexpr (ELEMS == 4) {
                q4[g] = load_bf16_quad_safe(q_ptr + lid * 4, q_aligned8);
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
                kv4_k = load_bf16_quad_safe(k_buf + kv_off + lid * 4, k_aligned8);
                kv4_v = load_bf16_quad_safe(v_buf + kv_off + lid * 4, v_aligned8);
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
                const size_t qh_idx = size_t(q_row) * num_q_heads + h_q;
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
                const size_t idx = (size_t(split_id) * total_q + q_row) * num_q_heads + h_q;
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
    const int32_t params_buf[] = {
        total_q, num_q_heads, num_kv_heads, ring_cap, window_size, rel_extent, max_splits
    };
    Array params(params_buf, {7}, mx::int32);
    const mx::Shape ml_sh = finalize ? mx::Shape{1} : mx::Shape{max_splits, total_q, num_q_heads};
    const mx::Shape acc_sh = finalize ? mx::Shape{1} : mx::Shape{max_splits, total_q, num_q_heads, head_dim};
    const mx::Shape out_sh = finalize ? mx::Shape{total_q, num_q_heads, head_dim} : mx::Shape{1};
    return kernel(
        {q_all, r_all, sink_all, rel_proj_t,
         k_rings[0], v_rings[0], k_rings[1], v_rings[1],
         k_rings[2], v_rings[2], k_rings[3], v_rings[3],
         row_meta, params},
        {ml_sh, ml_sh, acc_sh, out_sh},
        {mx::float32, mx::float32, mx::float32, mx::bfloat16},
        {32 * num_kv_heads, total_q, max_splits}, {32, 1, 1},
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
namespace attn_decode_detail {

inline constexpr int kGlobalBatchPages = 8;

inline int global_block_rows(int active_rows, int kv_heads, int cores) {
    // Single-SIMD groups need enough waves in flight to hide memory latency.
    constexpr int groups_per_core = 64;
    int rows = kDecodeSplitBlockK;
    while (rows < 512 && active_rows / (rows * 2) * kv_heads >= groups_per_core * cores) {
        rows *= 2;
    }
    return rows;
}

inline int global_gpu_cores() {
    static const int count = [] {
        const auto& info = mx::device_info();
        const auto it = info.find("gpu_core_count");
        if (it != info.end()) {
            if (const auto* cores = std::get_if<size_t>(&it->second); cores && *cores > 0) {
                return static_cast<int>(*cores);
            }
        }
        // MLX versions that omit the core count expose it through the Metal driver's registry.
        int cores = 0;
        if (auto* pipe = popen("/usr/sbin/ioreg -r -c AGXAccelerator -d 1", "r")) {
            char line[4096];
            constexpr std::string_view key = "\"gpu-core-count\" = ";
            while (std::fgets(line, sizeof(line), pipe)) {
                const auto pos = std::string_view(line).find(key);
                if (pos != std::string_view::npos) {
                    cores = std::atoi(line + pos + key.size());
                    break;
                }
            }
            pclose(pipe);
        }
        return cores > 0 ? cores : 64;
    }();
    return count;
}

// Select buffers once per threadgroup. Each launch binds at most eight independent K/V pairs.
inline std::string select_page_buffers(std::vector<std::string>& inputs, int pages,
                                       std::string_view key_name, std::string_view value_name) {
    const std::string key(key_name);
    const std::string value(value_name);
    std::string select = "const device bfloat16_t* " + key + " = k0;\n"
                         "const device bfloat16_t* " + value + " = v0;\nswitch (page) {\n";
    for (int i = 0; i < pages; ++i) {
        const auto suffix = std::to_string(i);
        inputs.push_back("k" + suffix);
        inputs.push_back("v" + suffix);
        select += "case " + suffix + ": " + key + " = k" + suffix + "; " + value + " = v" + suffix + "; break;\n";
    }
    select += "}\n";
    return select;
}

inline mx::fast::CustomKernelFunction make_paged_decode_split_pass1() {
    std::vector<std::string> inputs{"q", "r", "rel_proj_t"};
    const auto select = select_page_buffers(inputs, kGlobalBatchPages, "k_buf", "v_buf");
    inputs.push_back("params");
    return vf::metal_kernel(
        "vf_inkling2_paged_decode_split_p1", inputs,
        {"partials"},
        std::string(kDecodeSplitPass1Declarations) + R"metal(        const int page_rows = params[5];
)metal" + kDecodeSplitPass1Grid + R"metal(        const int splits_per_page = page_rows / 256;
        const int page = split_id / splits_per_page;
        const int base_pos = params[4] + page * page_rows;
        const int valid_k_rows = min(page_rows, params[6] - page * page_rows);
        const int split_lo = base_pos + (split_id % splits_per_page) * 256;
        )metal" + select + kDecodeSplitPass1Loop + kDecodeSplitPass1PackedStore,
        kDecodeVecHeader, true);
}

inline Array paged_decode_split_pass1(
    const Array& q, const Array& r, const Array& rel_proj_t,
    const PagedKvPool& pool, int first_page, int pages, int valid_rows,
    int start_pos, int rel_extent, int num_splits, int head_dim, int d_rel, int gqa_ratio,
    bool has_rel_bias) {
    const int t_len = q.shape(0);
    if (head_dim != 32 && head_dim != 128) {
        throw std::invalid_argument("Inkling2 decode attention requires head_dim 32 or 128");
    }
    if (pages < 1 || pages > kGlobalBatchPages || t_len < 1 || t_len > 8) {
        throw std::invalid_argument("Inkling2 paged decode requires 1..8 pages and 1..8 query rows");
    }
    static const auto kernel = make_paged_decode_split_pass1();
    const int num_q_heads = q.shape(1);
    const int num_kv_heads = pool.num_kv_heads();
    const int page_rows = pool.page_rows();
    const int32_t params[] = {
        t_len, num_q_heads, num_kv_heads, start_pos, first_page * page_rows, page_rows,
        valid_rows, 0, 0, rel_extent, num_splits
    };
    std::vector<Array> args{q, r, rel_proj_t};
    args.reserve(4 + 2 * kGlobalBatchPages);
    // Fill every page slot so all page counts share one pipeline. No split selects a spare slot.
    for (int i = 0; i < kGlobalBatchPages; ++i) {
        const auto& page = pool.raw_page(static_cast<size_t>(first_page + (i < pages ? i : 0)));
        args.push_back(page.k);
        args.push_back(page.v);
    }
    args.emplace_back(params, mx::Shape{11}, mx::int32);
    const int sg_y = std::min(t_len, 8);
    return kernel(
        args, {{num_splits, t_len, num_q_heads, head_dim + 4}}, {mx::float32},
        {32 * num_splits, sg_y * num_kv_heads, 1}, {32, sg_y, 1},
        {{"HEAD_DIM", head_dim}, {"D_REL", d_rel}, {"GQA_RATIO", gqa_ratio},
         {"IS_RING", false}, {"CAUSAL", true}, {"HAS_REL_BIAS", has_rel_bias}},
        std::nullopt, false, {})[0];
}

// Global decode uses one query per stream. MTP shares rotated ring tiles across draft queries.
inline mx::fast::CustomKernelFunction make_bound_split_pass1(int pages) {
    std::vector<std::string> inputs{"q", "r", "rel_proj_t", "params", "rope"};
    const auto select = select_page_buffers(inputs, pages, "kp", "vp");
    return vf::metal_kernel(
        "vf_inkling2_global_partial_" + std::to_string(pages), inputs, {"partials"},
        R"metal(
        constexpr int ELEMS = HEAD_DIM / 32;
        constexpr int TILE = 32;
        const int lid = int(thread_index_in_simdgroup);
        const int qi = int(simdgroup_index_in_threadgroup);
        const int block = int(threadgroup_position_in_grid.x);
        const int kv_h = int(threadgroup_position_in_grid.y);
        const int stream = int(threadgroup_position_in_grid.z);
        const int heads = params[0] * GQA_RATIO;
        const int kv_heads = params[0];
        const int t_len = params[1];
        const int total_q = params[2];
        const int page_rows = params[3];
        const int pages_per_stream = params[4];
        const int base_pos = params[5];
        const int block_rows = params[6];
        const int batch_rows = params[7];
        const int rel_extent = params[8];
        const int query_pos = params[9 + stream * 2];
        const int end_pos = params[10 + stream * 2];
        const int ring_cap = RING ? params[11] : 1;
        const int blocks_per_page = (page_rows + block_rows - 1) / block_rows;
        const int page = stream * pages_per_stream + block / blocks_per_page;
        const int page_off = (block % blocks_per_page) * block_rows;
        const int local_start = (block / blocks_per_page) * page_rows + page_off;
        )metal" + select + R"metal(
        const int p_q = query_pos + qi;
        const size_t head0 = size_t(stream * t_len + qi) * heads + kv_h * GQA_RATIO;
        const size_t stride = size_t(kv_heads) * HEAD_DIM;
        const size_t kv_head = size_t(kv_h) * HEAD_DIM;
        const int splits_per_page = (page_rows + 255) / 256;
        const int first_split = (block / blocks_per_page) * splits_per_page + page_off / 256;
        const int splits = (min(block_rows, page_rows - page_off) + 255) / 256;
        const int block_end = min(end_pos, base_pos + batch_rows);
        const float scale = rsqrt(float(HEAD_DIM));
        float4 q4[GQA_RATIO];
        float q1[GQA_RATIO];
        float rq[GQA_RATIO];
        if (qi < t_len) {
            #pragma unroll
            for (int g = 0; g < GQA_RATIO; ++g) {
                const size_t h = head0 + g;
                if constexpr (ELEMS == 4) q4[g] = load_bf16_quad(q + h * HEAD_DIM + lid * 4);
                else q1[g] = float(q[h * HEAD_DIM + lid]);
                if constexpr (RELATIVE) rq[g] = lid < D_REL ? float(r[h * D_REL + lid]) : 0.0f;
            }
        }

        threadgroup ushort tile_k[MTP ? TILE * HEAD_DIM : 1];
        threadgroup ushort tile_v[MTP ? TILE * HEAD_DIM : 1];

        for (int split = 0; split < splits; ++split) {
            const int lo = local_start + 256 * split;
            if (lo >= batch_rows) break;
            const int hi = min(256, min(page_rows - page_off - 256 * split,
                                       block_end - base_pos - lo));
            const int query_hi = MTP ? hi : min(hi, p_q - base_pos - lo + 1);
            float m[GQA_RATIO];
            float l[GQA_RATIO];
            float4 acc4[GQA_RATIO];
            float acc1[GQA_RATIO];
            #pragma unroll
            for (int g = 0; g < GQA_RATIO; ++g) {
                m[g] = -INFINITY;
                l[g] = 0.0f;
                if constexpr (ELEMS == 4) acc4[g] = float4(0.0f);
                else acc1[g] = 0.0f;
            }

            constexpr int STEP = MTP ? TILE : 1;
            for (int tile = 0; tile < hi; tile += STEP) {
                const int n = min(STEP, (MTP ? hi : query_hi) - tile);
                if constexpr (MTP) {
                    // Use vector loads for the physical head within each strided row.
                    const int tid = int(thread_index_in_threadgroup);
                    for (int i = tid; i < n * HEAD_DIM / 4; i += 32 * t_len) {
                        const int row = i / (HEAD_DIM / 4);
                        const int d = (i % (HEAD_DIM / 4)) * 4;
                        const int local = page_off + 256 * split + tile + row;
                        const int phys = RING ? (base_pos + local) % ring_cap : local;
                        const size_t offset = size_t(phys) * stride + kv_head + d;
                        ushort4 key = *reinterpret_cast<const device ushort4*>(kp + offset);
                        if constexpr (RING) {
                            const int half_dim = HEAD_DIM / 2;
                            const size_t k_other = d < half_dim ? offset + half_dim : offset - half_dim;
                            const float4 other = load_bf16_quad(kp + k_other);
                            const float4 own = float4(as_type<bfloat4>(key));
                            const device float* coeff = rope + size_t(local) * HEAD_DIM + d % half_dim;
                            const float4 c = *reinterpret_cast<const device float4*>(coeff);
                            const float4 sn = *reinterpret_cast<const device float4*>(coeff + half_dim);
                            const float4 rotated = d < half_dim ? own * c - other * sn : other * sn + own * c;
                            key = as_type<ushort4>(bfloat4(rotated));
                        }
                        reinterpret_cast<threadgroup ushort4*>(tile_k)[i] = key;
                        reinterpret_cast<threadgroup ushort4*>(tile_v)[i] =
                            *reinterpret_cast<const device ushort4*>(vp + offset);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                for (int row = 0; qi < t_len && row < min(n, query_hi - tile); ++row) {
                    float4 k4, v4;
                    float k1, v1;
                    if constexpr (MTP) {
                        const int d = row * HEAD_DIM + lid * ELEMS;
                        if constexpr (ELEMS == 4) {
                            k4 = float4(as_type<bfloat4>(*reinterpret_cast<threadgroup ushort4*>(tile_k + d)));
                            v4 = float4(as_type<bfloat4>(*reinterpret_cast<threadgroup ushort4*>(tile_v + d)));
                        } else {
                            k1 = float(as_type<bfloat>(tile_k[d]));
                            v1 = float(as_type<bfloat>(tile_v[d]));
                        }
                    } else {
                        const size_t offset = size_t(page_off + 256 * split + tile + row) * stride + kv_head;
                        if constexpr (ELEMS == 4) {
                            k4 = load_bf16_quad(kp + offset + lid * 4);
                            v4 = load_bf16_quad(vp + offset + lid * 4);
                        } else {
                            k1 = float(kp[offset + lid]);
                            v1 = float(vp[offset + lid]);
                        }
                    }

                    const int dist = p_q - (base_pos + lo + tile + row);
                    const bool with_rel = RELATIVE && dist >= 0 && dist < rel_extent;
                    const float rp = with_rel && lid < D_REL ? float(rel_proj_t[size_t(dist) * D_REL + lid]) : 0.0f;
                    #pragma unroll
                    for (int g = 0; g < GQA_RATIO; ++g) {
                        float score;
                        if constexpr (ELEMS == 4) score = simd_sum(dot(q4[g], k4)) * scale;
                        else score = simd_sum(q1[g] * k1) * scale;
                        if (with_rel) score += simd_sum(rq[g] * rp);
                        const float next = max(m[g], score);
                        const float alpha = l[g] > 0.0f ? exp(m[g] - next) : 0.0f;
                        const float weight = exp(score - next);
                        l[g] = l[g] * alpha + weight;
                        if constexpr (ELEMS == 4) acc4[g] = acc4[g] * alpha + weight * v4;
                        else acc1[g] = acc1[g] * alpha + weight * v1;
                        m[g] = next;
                    }
                }
                if constexpr (MTP) threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (qi < t_len) {
                #pragma unroll
                for (int g = 0; g < GQA_RATIO; ++g) {
                    device float* dst = partials + ((size_t(first_split + split) * total_q * heads
                                                  + head0 + g) * (HEAD_DIM + 4));
                    if (lid == 0) {
                        dst[HEAD_DIM] = m[g];
                        dst[HEAD_DIM + 1] = l[g];
                    }
                    if constexpr (ELEMS == 4)
                        reinterpret_cast<device float4*>(dst)[lid] = acc4[g];
                    else dst[lid] = acc1[g];
                }
            }
        }
        )metal", kDecodeVecHeader, true);
}

// Bind partial buffers directly. Carry the exact running state between launches
// so grouping the dispatch never inserts a new level of softmax reduction.
inline constexpr size_t kBoundMergeBuffers = 26;

inline Array merge_bound_partial_group(std::span<const Array> parts, const Array& sink,
                                       const Array& carry, int t_len, int heads, int head_dim,
                                       bool has_sink, bool first, bool last) {
    constexpr size_t buffers_per_merge = kBoundMergeBuffers;
    static const auto kernel = [] {
        std::vector<std::string> inputs{"sink", "carry", "params"};
        std::string select = "const device float* part = part0;\nswitch (i) {\n";
        for (size_t i = 0; i < buffers_per_merge; ++i) {
            const auto name = "part" + std::to_string(i);
            inputs.push_back(name);
            select += "case " + std::to_string(i) + ": part = " + name + "; break;\n";
        }
        select += "}\n";
        return vf::metal_kernel(
            "vf_inkling2_global_merge", inputs, {"state", "out"},
            R"metal(
        const int count = params[0];
        const bool first = params[1] != 0;
        const bool last = params[2] != 0;
        const device int* sizes = params + 3;
        const int lid = int(thread_index_in_simdgroup);
        const int heads = int(threadgroups_per_grid.y);
        const int hq = int(threadgroup_position_in_grid.z) * heads + int(threadgroup_position_in_grid.y);
        const int stride = heads * int(threadgroups_per_grid.z) * (HEAD_DIM + 4);
        const size_t offset = size_t(hq) * (HEAD_DIM + 4);
        float m = first ? (HAS_SINK ? float(sink[hq]) : -INFINITY) : carry[offset + HEAD_DIM];
        float l = first ? (HAS_SINK ? 1.0f : 0.0f) : carry[offset + HEAD_DIM + 1];
        float4 acc4 = float4(0.0f);
        float acc1 = 0.0f;
        if (!first) {
            if constexpr (HEAD_DIM == 128) {
                const size_t at = offset + lid * 4;
                acc4 = float4(carry[at], carry[at + 1], carry[at + 2], carry[at + 3]);
            } else acc1 = carry[offset + lid];
        }
        for (int i = 0; i < count; ++i) {
        )metal" + select + R"metal(
            if constexpr (HEAD_DIM == 128) {
                // Load only the written fields, then fold each split in order.
                constexpr int F = 8;
                const int size = sizes[i];
                int s = 0;
                for (; s <= size - F; s += F) {
                    float group_l[F];
                    float group_m[F];
                    float4 group_acc[F];
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < F; ++j) {
                        const device float* p = part + size_t(s + j) * stride + offset;
                        group_l[j] = p[HEAD_DIM + 1];
                        group_m[j] = p[HEAD_DIM];
                        group_acc[j] = reinterpret_cast<const device float4*>(p)[lid];
                    }
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < F; ++j) {
                        const float ls = group_l[j];
                        if (ls <= 0.0f) continue;
                        const float ms = group_m[j];
                        const float next = max(m, ms);
                        const float a0 = l > 0.0f ? exp(m - next) : 0.0f;
                        const float a1 = exp(ms - next);
                        l = l * a0 + ls * a1;
                        acc4 = acc4 * a0 + group_acc[j] * a1;
                        m = next;
                    }
                }
                for (; s < sizes[i]; ++s) {
                    const device float* p = part + size_t(s) * stride + offset;
                    const float ls = p[HEAD_DIM + 1];
                    if (ls <= 0.0f) continue;
                    const float ms = p[HEAD_DIM];
                    const float next = max(m, ms);
                    const float a0 = l > 0.0f ? exp(m - next) : 0.0f;
                    const float a1 = exp(ms - next);
                    l = l * a0 + ls * a1;
                    if constexpr (HEAD_DIM == 128) acc4 = acc4 * a0 + reinterpret_cast<const device float4*>(p)[lid] * a1;
                    else acc1 = acc1 * a0 + p[lid] * a1;
                    m = next;
                }
            } else {
                for (int s = 0; s < sizes[i]; ++s) {
                    const device float* p = part + size_t(s) * stride + offset;
                    const float ls = p[HEAD_DIM + 1];
                    if (ls <= 0.0f) continue;
                    const float ms = p[HEAD_DIM];
                    const float next = max(m, ms);
                    const float a0 = l > 0.0f ? exp(m - next) : 0.0f;
                    const float a1 = exp(ms - next);
                    l = l * a0 + ls * a1;
                    if constexpr (HEAD_DIM == 128) acc4 = acc4 * a0 + reinterpret_cast<const device float4*>(p)[lid] * a1;
                    else acc1 = acc1 * a0 + p[lid] * a1;
                    m = next;
                }
            }
        }
        if (last) {
            const float inv = l > 0.0f ? 1.0f / l : 0.0f;
            if constexpr (HEAD_DIM == 128) store_bf16_quad(out + size_t(hq) * HEAD_DIM + lid * 4, acc4 * inv);
            else out[size_t(hq) * HEAD_DIM + lid] = bfloat16_t(acc1 * inv);
        } else {
            if (lid == 0) {
                state[offset + HEAD_DIM] = m;
                state[offset + HEAD_DIM + 1] = l;
            }
            if constexpr (HEAD_DIM == 128) reinterpret_cast<device float4*>(state + offset)[lid] = acc4;
            else state[offset + lid] = acc1;
        }
        )metal", kDecodeVecHeader, true);
    }();
    // Alias unused slots to the first partial so every buffer is device-backed.
    const size_t n = parts.size();
    std::array<int32_t, 3 + buffers_per_merge> params{static_cast<int32_t>(n), first, last};
    std::vector<Array> args{sink, carry};
    args.reserve(3 + buffers_per_merge);
    for (size_t j = 0; j < n; ++j) params[3 + j] = parts[j].shape(0);
    args.emplace_back(params.data(), mx::Shape{static_cast<int>(params.size())}, mx::int32);
    for (size_t j = 0; j < buffers_per_merge; ++j) args.push_back(parts[j < n ? j : 0]);
    return kernel(
        args, {last ? mx::Shape{1} : mx::Shape{t_len, heads, head_dim + 4},
               last ? mx::Shape{t_len, heads, head_dim} : mx::Shape{1}},
        {mx::float32, mx::bfloat16}, {32, heads, t_len}, {32, 1, 1},
        {{"HEAD_DIM", head_dim}, {"HAS_SINK", has_sink}},
        std::nullopt, false, {})[last ? 1 : 0];
}

inline Array merge_bound_partials(const std::vector<Array>& partials, const Array& sink,
                                  int t_len, int heads, int head_dim, bool has_sink = true) {
    const std::span<const Array> parts{partials};
    Array carry = parts.front();
    for (size_t i = 0; i < parts.size(); i += kBoundMergeBuffers) {
        const size_t n = std::min(kBoundMergeBuffers, parts.size() - i);
        carry = merge_bound_partial_group(parts.subspan(i, n), sink, carry, t_len, heads,
                                         head_dim, has_sink, i == 0, i + n == parts.size());
    }
    return carry;
}

// Disable chaining for in-process parity and benchmark comparisons.
inline thread_local bool global_decode_pipe_enabled = true;
inline thread_local uint64_t global_decode_pipe_fences = 0;

// Set VESPERFORGE_INKLING2_GLOBAL_DECODE_PIPE=0 to disable decode pipe chaining
// or =1 to force the 48 MiB threshold for A/B runs. Unset uses the working-set default.
inline int global_decode_pipe_mode() {
    const char* setting = std::getenv("VESPERFORGE_INKLING2_GLOBAL_DECODE_PIPE");
    if (!setting || setting[0] == '\0') return -1;
    const std::string_view view(setting);
    if (view == "0") return 0;
    if (view == "1") return 1;
    return -1;
}

inline size_t global_decode_working_set_bytes() {
    return static_cast<size_t>(vf::gpu_working_set_bytes());
}

inline constexpr size_t global_decode_pipe_min_bytes(int mode, size_t working_set_bytes) {
    constexpr size_t kLowBytes = 48ull * 1024 * 1024;
    constexpr size_t kHighBytes = 256ull * 1024 * 1024;
    constexpr size_t kTightWorkingSetBytes = 36ull * 1024 * 1024 * 1024;
    if (mode == 1) return kLowBytes;
    if (mode < 0 && working_set_bytes > 0 && working_set_bytes < kTightWorkingSetBytes) {
        return kLowBytes;
    }
    return kHighBytes;
}

inline size_t bound_global_decode_group_size(
    const Array& q, int head_dim, int splits, size_t batches,
    size_t working_set_bytes = global_decode_working_set_bytes()) {
    const int mode = global_decode_pipe_mode();
    const size_t min_temp_bytes = global_decode_pipe_min_bytes(mode, working_set_bytes);
    const size_t temp_bytes = static_cast<size_t>(splits) * q.shape(0) * q.shape(1) *
                              (head_dim + 4) * sizeof(float);
    if (!global_decode_pipe_enabled || mode == 0 || q.size() == 0 ||
        mx::default_device() != mx::Device::gpu || temp_bytes < min_temp_bytes) {
        return 0;
    }
    return std::clamp((batches + 5) / 6, size_t{4}, kBoundMergeBuffers);
}

class BoundGlobalDecodeMerge {
public:
    BoundGlobalDecodeMerge(const Array& q, const Array& sink, int head_dim,
                           int splits, size_t batches)
        : q_(q), sink_(sink), head_dim_(head_dim),
          group_size_(bound_global_decode_group_size(q, head_dim, splits, batches)),
          query_(q) {
        parts_.reserve(group_size_ ? std::min(batches, group_size_) : batches);
    }

    const Array& query() {
        // Keep the trailing group so only it normalizes and casts.
        if (group_size_ && parts_.size() == group_size_) {
            auto state = fold(false);
            query_ = mx::depends({q_}, {state})[0];
        }
        return query_;
    }

    void push(Array part) { parts_.push_back(std::move(part)); }

    Array finish() {
        if (parts_.empty()) return mx::zeros(q_.shape(), mx::bfloat16);
        if (!previous_) return merge_bound_partials(parts_, sink_, q_.shape(0), q_.shape(1), head_dim_);
        return fold(true);
    }

private:
    Array fold(bool last) {
        auto state = merge_bound_partial_group(parts_, sink_, previous_ ? *previous_ : parts_.front(),
                                               q_.shape(0), q_.shape(1), head_dim_, true, !previous_, last);
        auto wait_state = std::exchange(previous_, state);
        vf::async_eval(state);
        parts_.clear();
        if (wait_state) {
            mx::eval(*wait_state);
            ++global_decode_pipe_fences;
        }
        if (last) {
            mx::eval(state);
            ++global_decode_pipe_fences;
        }
        return state;
    }

    const Array& q_;
    const Array& sink_;
    int head_dim_;
    size_t group_size_;
    Array query_;
    std::optional<Array> previous_;
    std::vector<Array> parts_;
};

inline const auto& global_batch_pass1_kernel() {
    static const auto kernel = make_bound_split_pass1(kGlobalBatchPages);
    return kernel;
}

inline int global_batch_launch_rows(std::span<const PagedKvPool* const> pools) {
    return pools[0]->page_rows() * (kGlobalBatchPages / static_cast<int>(pools.size()));
}

template <class Query, class Consume>
inline void for_each_global_batch_partial(
    const Array& q, const Array& r, const Array& rel_proj_t,
    std::span<const PagedKvPool* const> pools, std::span<const int> start_positions,
    std::span<const int> total_lens, int rel_extent, int head_dim, int d_rel,
    int total, int launch_rows, Query&& query, Consume&& consume) {
    const auto& kernel = global_batch_pass1_kernel();
    const int width = static_cast<int>(pools.size());
    const int page_rows = pools[0]->page_rows();
    const int kv_heads = pools[0]->num_kv_heads();
    const int heads = q.shape(1);
    constexpr int split_rows = kDecodeSplitBlockK;
    const int cores = global_gpu_cores();
    const auto dummy = mx::zeros({1, kv_heads, head_dim}, mx::bfloat16);
    const auto no_rope = mx::zeros({1, 8}, mx::float32);

    for (int base = 0; base < total; base += launch_rows) {
        const int rows = std::min(launch_rows, total - base);
        int active_rows = 0;
        for (int len : total_lens) active_rows += std::clamp(len - base, 0, rows);
        const int block_rows = std::min(page_rows, global_block_rows(active_rows, kv_heads, cores));
        const int pages = (rows + page_rows - 1) / page_rows;
        const int splits = (pages - 1) * ((page_rows + split_rows - 1) / split_rows)
                         + (rows - (pages - 1) * page_rows + split_rows - 1) / split_rows;
        const int blocks = (pages - 1) * ((page_rows + block_rows - 1) / block_rows)
                         + (rows - (pages - 1) * page_rows + block_rows - 1) / block_rows;
        std::vector<int32_t> params{kv_heads, 1, q.shape(0), page_rows, pages, base, block_rows,
                                   rows, rel_extent};
        bool relative = false;
        for (int lane = 0; lane < width; ++lane) {
            params.push_back(start_positions[lane]);
            params.push_back(total_lens[lane]);
            relative |= total_lens[lane] > base && base + rows > start_positions[lane] - rel_extent + 1;
        }
        std::vector<Array> args{query(), r, rel_proj_t,
                                Array(params.data(), {static_cast<int>(params.size())}, mx::int32), no_rope};
        for (int lane = 0; lane < width; ++lane) {
            for (int p = 0; p < pages; ++p) {
                if (base + p * page_rows < total_lens[lane]) {
                    const auto& page = pools[lane]->raw_page(base / page_rows + p);
                    args.push_back(page.k);
                    args.push_back(page.v);
                } else {
                    args.push_back(dummy);
                    args.push_back(dummy);
                }
            }
        }
        // Fill every page slot so all widths and page counts share one pipeline.
        while (args.size() < 5 + 2 * kGlobalBatchPages) args.push_back(dummy);
        consume(kernel(
            args, {{splits, q.shape(0), heads, head_dim + 4}}, {mx::float32},
            {32 * blocks, kv_heads, width}, {32, 1, 1},
            {{"HEAD_DIM", head_dim}, {"D_REL", d_rel}, {"GQA_RATIO", heads / kv_heads},
             {"MTP", false}, {"RELATIVE", relative}, {"RING", false}},
            std::nullopt, false, {})[0]);
    }
}

// Collect the original partials for kernel prewarming.
inline std::vector<Array> global_batch_partials(
    const Array& q, const Array& r, const Array& rel_proj_t,
    std::span<const PagedKvPool* const> pools, std::span<const int> start_positions,
    std::span<const int> total_lens, int rel_extent, int head_dim, int d_rel) {
    std::vector<Array> parts;
    const int total = *std::max_element(total_lens.begin(), total_lens.end());
    for_each_global_batch_partial(
        q, r, rel_proj_t, pools, start_positions, total_lens, rel_extent, head_dim, d_rel,
        total, global_batch_launch_rows(pools), [&]() -> const Array& { return q; },
        [&](Array part) { parts.push_back(std::move(part)); });
    return parts;
}

inline Array global_batch_decode(
    const Array& q, const Array& r, const Array& sink, const Array& rel_proj_t,
    std::span<const PagedKvPool* const> pools, std::span<const int> start_positions,
    std::span<const int> total_lens, int rel_extent, int head_dim, int d_rel) {
    const int total = *std::max_element(total_lens.begin(), total_lens.end());
    const int launch_rows = global_batch_launch_rows(pools);
    BoundGlobalDecodeMerge merge(q, sink, head_dim, (total - 1) / kDecodeSplitBlockK + 1,
                                 (total - 1) / launch_rows + 1);
    for_each_global_batch_partial(
        q, r, rel_proj_t, pools, start_positions, total_lens, rel_extent, head_dim, d_rel,
        total, launch_rows, [&]() -> const Array& { return merge.query(); },
        [&](Array part) { merge.push(std::move(part)); });
    return merge.finish();
}

// Remote-page decode attention on Metal 4 NAX (`C_VERIFY_NAX_SDPA` candidate).
// A remote split sits at least `rel_extent` rows behind every query, so it has no relative
// bias and no causal clip. Four simdgroups split head_dim into 32-wide slices. Each 16-row tile
// of `t_len * GQA_RATIO` query rows runs QK and PV through matmul2d with FP32 partials in the
// same (m, l, acc) layout as the SIMT pass 1. Each simdgroup computes softmax for four rows. PV takes each FP32
// probability as two BF16 terms, w = bfloat(w) + bfloat(w - bfloat(w)), with two runs into the
// same FP32 accumulator: one BF16 probability alone moves the output by up to 2^-9 of each
// weight, the pair by about 2^-17.
//
// Threadgroup memory per launch: partial_scores 4 x 16 x 33 FP32 (8,448 B), prob and prob_lo
// 16 x 32 BF16 each (1,024 B each), alpha_sh 16 FP32 (64 B): 10,560 B of the 32 KiB limit.
inline constexpr char kNaxRemoteHeader[] = R"metal(
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;
)metal";

inline constexpr char kNaxRemoteBody[] = R"metal(
#if __METAL_VERSION__ >= 400
    using namespace mpp::tensor_ops;
    using Extents = metal::dextents<int32_t, 2>;
    using Strides = metal::array<int32_t, 2>;
    using DevBf = metal::tensor<device bfloat, Extents, metal::tensor_inline>;
    using ShBf = metal::tensor<threadgroup bfloat, Extents, metal::tensor_inline>;
    using ShFloat = metal::tensor<threadgroup float, Extents, metal::tensor_inline>;

    constexpr int H = 16;
    constexpr int BK = 32;
    constexpr int PAD_BK = 33;
    constexpr int BD = HEAD_DIM / 4;
    constexpr int SPLIT = 256;
    constexpr auto accumulate = matmul2d_descriptor::mode::multiply_accumulate;
    constexpr auto qk_desc = matmul2d_descriptor(H, BK, BD, false, true, false, accumulate);
    constexpr auto pv_desc = matmul2d_descriptor(H, BD, BK, false, false, false, accumulate);
    matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    matmul2d<pv_desc, metal::execution_simdgroup> pv_op;

    const int t_len = params[0];
    const int num_q_heads = params[1];
    const int num_kv_heads = params[2];
    const int page_rows = params[3];
    const int num_splits = params[4];
    const int active_rows = t_len * GQA_RATIO;

    const int m_tiles = params[5];

    const int split_id = int(threadgroup_position_in_grid.x);
    const int z = int(threadgroup_position_in_grid.z);
    const int kv_head = z / m_tiles;
    const int first_m = z % m_tiles;
    if (kv_head >= num_kv_heads || split_id >= num_splits || first_m * H >= active_rows) return;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const int d_base = sg * BD;
    const int splits_per_page = page_rows / SPLIT;
    const int page = split_id / splits_per_page;
    const int page_row = (split_id % splits_per_page) * SPLIT;
)metal";

inline constexpr char kNaxRemoteTail[] = R"metal(
    const auto part_index = [&](int row) {
        return (size_t(split_id) * t_len + row / GQA_RATIO) * num_q_heads + kv_head * GQA_RATIO + row % GQA_RATIO;
    };

    threadgroup float partial_scores[4][H][PAD_BK];
    alignas(16) threadgroup bfloat prob[H][BK];
    alignas(16) threadgroup bfloat prob_lo[H][BK];
    threadgroup float alpha_sh[H];

    auto q_ct = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    #pragma clang loop unroll(full)
    for (uint16_t e = 0; e < q_ct.get_capacity(); ++e) {
        if (q_ct.is_valid_element(e)) {
            const auto xy = q_ct.get_multidimensional_index(e);
            const int row = first_m * H + int(xy[1]);
            if (row < active_rows) {
                const size_t head = size_t(row / GQA_RATIO) * num_q_heads + kv_head * GQA_RATIO + row % GQA_RATIO;
                q_ct[e] = q[head * HEAD_DIM + d_base + int(xy[0])];
            } else {
                q_ct[e] = bfloat(0.0f);
            }
        }
    }

    const int32_t row_stride = int32_t(num_kv_heads * HEAD_DIM);
    const size_t head_off = size_t(kv_head) * HEAD_DIM + d_base;
    const device bfloat* k_base = (const device bfloat*)k_buf + size_t(page_row) * row_stride + head_off;
    const device bfloat* v_base = (const device bfloat*)v_buf + size_t(page_row) * row_stride + head_off;

    auto s_acc = qk_op.template get_destination_cooperative_tensor<DevBf, DevBf, float>();
    auto o_acc = pv_op.template get_destination_cooperative_tensor<ShBf, DevBf, float>();
    #pragma clang loop unroll(full)
    for (uint16_t e = 0; e < o_acc.get_capacity(); ++e) o_acc[e] = 0.0f;

    const float inv_sqrt_d = rsqrt(float(HEAD_DIM));
    // Each simdgroup owns four rows, with eight lanes sharing each row.
    const int local_row = sg * 4 + int(lane >> 3);
    const int first_col = int(lane & 7u) * 4;
    const int global_row = first_m * H + local_row;
    const bool row_active = global_row < active_rows;

    float m_row = -INFINITY;
    float l_row = 0.0f;
    ShBf p_view(&prob[0][0], Extents(BK, H), Strides{1, BK});
    ShBf p_lo_view(&prob_lo[0][0], Extents(BK, H), Strides{1, BK});
    ShFloat own_scores(&partial_scores[sg][0][0], Extents(BK, H), Strides{1, PAD_BK});

    for (int tile = 0; tile < SPLIT; tile += BK) {
        #pragma clang loop unroll(full)
        for (uint16_t e = 0; e < s_acc.get_capacity(); ++e) s_acc[e] = 0.0f;
        DevBf k_view((device bfloat*)(k_base + size_t(tile) * row_stride), Extents(BD, BK), Strides{1, row_stride});
        qk_op.run(q_ct, k_view, s_acc);
        s_acc.store(own_scores);
        // Publish the scores and finish reading the previous tile's probabilities.
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float logits[4];
        float next = m_row;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int t = first_col + j;
            const float s = (partial_scores[0][local_row][t] + partial_scores[1][local_row][t]) +
                            (partial_scores[2][local_row][t] + partial_scores[3][local_row][t]);
            logits[j] = row_active ? (s * inv_sqrt_d) : -INFINITY;
            next = max(next, logits[j]);
        }
        next = max(next, simd_shuffle_xor(next, ushort(4)));
        next = max(next, simd_shuffle_xor(next, ushort(1)));
        next = max(next, simd_shuffle_xor(next, ushort(2)));

        const float keep = isfinite(next) ? exp(m_row - next) : 1.0f;
        if ((lane & 7u) == 0u) alpha_sh[local_row] = keep;
        m_row = next;

        float weights[4];
        bfloat4 pb_hi, pb_lo;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float w = isfinite(m_row) ? exp(logits[j] - m_row) : 0.0f;
            weights[j] = w;
            const bfloat hi = bfloat(w);
            pb_hi[j] = hi;
            pb_lo[j] = bfloat(w - float(hi));
        }
        *(threadgroup bfloat4*)(&prob[local_row][first_col]) = pb_hi;
        *(threadgroup bfloat4*)(&prob_lo[local_row][first_col]) = pb_lo;

        // Keep the original column order within each mass subtotal. The row writer
        // starts with columns 0 to 3, then 16 to 19, before the pairwise lane sums.
        float mass = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) mass += weights[j];
        #pragma unroll
        for (int j = 0; j < 4; ++j) mass += simd_shuffle_xor(weights[j], ushort(4));
        mass += simd_shuffle_xor(mass, ushort(1));
        l_row = l_row * keep + mass + simd_shuffle_xor(mass, ushort(2));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t e = 0; e < o_acc.get_capacity(); ++e) {
            if (o_acc.is_valid_element(e)) {
                o_acc[e] *= alpha_sh[o_acc.get_multidimensional_index(e)[1]];
            }
        }
        DevBf v_view((device bfloat*)(v_base + size_t(tile) * row_stride), Extents(BD, BK), Strides{1, row_stride});
        pv_op.run(p_view, v_view, o_acc);
        pv_op.run(p_lo_view, v_view, o_acc);
    }

    if ((lane & 7u) == 0u && row_active) {
        m_part[part_index(global_row)] = m_row;
        l_part[part_index(global_row)] = l_row;
    }
    #pragma clang loop unroll(full)
    for (uint16_t e = 0; e < o_acc.get_capacity(); ++e) {
        if (o_acc.is_valid_element(e)) {
            const auto xy = o_acc.get_multidimensional_index(e);
            const int row = first_m * H + int(xy[1]);
            if (row < active_rows) {
                acc_part[part_index(row) * HEAD_DIM + d_base + int(xy[0])] = o_acc[e];
            }
        }
    }
#endif
)metal";

inline mx::fast::CustomKernelFunction make_nax_remote_pass1() {
    std::vector<std::string> inputs{"q"};
    const auto select = select_page_buffers(inputs, kGlobalBatchPages, "k_buf", "v_buf");
    inputs.push_back("params");
    return vf::metal_kernel(
        "vf_inkling2_nax_remote_p1", inputs, {"m_part", "l_part", "acc_part"},
        std::string(kNaxRemoteBody) + select + kNaxRemoteTail, kNaxRemoteHeader, true);
}

// NAX remote launches on this thread, for the per-step width counters.
inline thread_local uint64_t nax_remote_launches = 0;

// Pass 1 over `splits` full 256-row remote splits of up to eight consecutive pages, each
// starting at its page's first row. All page and 16-row tile counts share one pipeline.
inline std::vector<Array> nax_remote_pass1(const Array& q, std::span<const Array> keys,
                                           std::span<const Array> values, int page_rows, int splits,
                                           int head_dim, int gqa_ratio) {
    static const auto kernel = make_nax_remote_pass1();
    const int pages = static_cast<int>(keys.size());
    const int t_len = q.shape(0);
    const int num_q_heads = q.shape(1);
    const int num_kv_heads = keys[0].shape(1);
    if (head_dim != 128 || pages < 1 || pages > kGlobalBatchPages || t_len < 1 || t_len > 8 ||
        page_rows % kDecodeSplitBlockK != 0 || splits < 1 || splits > pages * (page_rows / kDecodeSplitBlockK)) {
        throw std::invalid_argument("invalid Inkling2 NAX remote decode launch");
    }
    const int m_tiles = (t_len * gqa_ratio + 15) / 16;
    const int32_t params[] = {t_len, num_q_heads, num_kv_heads, page_rows, splits, m_tiles};
    std::vector<Array> args{q};
    for (int i = 0; i < kGlobalBatchPages; ++i) {
        const auto page = static_cast<size_t>(i < pages ? i : 0);
        args.push_back(keys[page]);
        args.push_back(values[page]);
    }
    args.emplace_back(params, mx::Shape{6}, mx::int32);
    const mx::Shape ml_sh{splits, t_len, num_q_heads};
    ++nax_remote_launches;
    return kernel(
        args, {ml_sh, ml_sh, {splits, t_len, num_q_heads, head_dim}},
        {mx::float32, mx::float32, mx::float32},
        {128 * splits, 1, num_kv_heads * m_tiles}, {128, 1, 1},
        {{"HEAD_DIM", head_dim}, {"GQA_RATIO", gqa_ratio}},
        std::nullopt, false, {});
}

// The FP32 attention of pass 1 partials [splits, T, H] and the sink, merged as pass 2 merges
// them before it rounds to BF16. Checks compare remote kernels with it.
inline Array merge_partials_fp32(const Array& m, const Array& l, const Array& acc, const Array& sink) {
    const auto s = mx::astype(sink, mx::float32);
    const auto top = mx::maximum(mx::max(m, 0), s);
    const auto scale = mx::exp(m - mx::expand_dims(top, 0));
    const auto den = mx::exp(s - top) + mx::sum(scale * l, 0);
    return mx::sum(mx::expand_dims(scale, -1) * acc, 0) / mx::expand_dims(den, -1);
}

// Online Pass 2 step: fold `num_splits` splits in strict ascending order into a running
// FP32 (m, l, acc) state, optionally initializing from `sink` (`first`) and finalizing to
// BF16 (`last`). One pipeline serves intermediate and final steps, matches single-shot
// `decode_split_pass2_metal<true>` at 0 ULP, and avoids split concatenation.
inline std::vector<Array> decode_split_pass2_step_metal(
    const Array& m_in, const Array& l_in, const Array& acc_in,
    const Array& m_part, const Array& l_part, const Array& acc_part,
    const Array& sink, int num_splits, int t_len, int num_q_heads, int head_dim,
    bool first, bool last) {
    if (head_dim != 128) {
        throw std::invalid_argument("Inkling2 online split merge requires head_dim 128");
    }
    if (num_splits < 0 || t_len <= 0 || num_q_heads <= 0) {
        throw std::invalid_argument("invalid Inkling2 online split merge arguments");
    }
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_decode_split_p2_step",
        {"m_in", "l_in", "acc_in", "m_part", "l_part", "acc_part", "sink", "params"},
        {"m_out", "l_out", "acc_out", "out_bf16"},
        R"metal(
        const int num_splits = params[0];
        const int t_len = params[1];
        const int num_q_heads = params[2];
        const bool first = params[3] != 0;
        const bool last = params[4] != 0;

        const int lid = int(thread_index_in_simdgroup);
        const int h_q = int(threadgroup_position_in_grid.y);
        const int qi = int(threadgroup_position_in_grid.z);
        if (qi >= t_len || h_q >= num_q_heads) return;

        const size_t qh_idx = size_t(qi) * num_q_heads + h_q;
        float m_run = first ? float(sink[qh_idx]) : m_in[qh_idx];
        float l_run = first ? 1.0f : l_in[qh_idx];
        float4 acc4 = float4(0.0f);
        if (!first) {
            const size_t base = qh_idx * HEAD_DIM + lid * 4;
            acc4 = float4(acc_in[base + 0], acc_in[base + 1],
                          acc_in[base + 2], acc_in[base + 3]);
        }

        const size_t split_stride = size_t(t_len) * num_q_heads;
        int s = 0;
        constexpr int group = 8;
        for (; s + group <= num_splits; s += group) {
            float group_m[group];
            float group_l[group];
            float4 group_acc[group];
            #pragma clang loop unroll(full)
            for (int j = 0; j < group; ++j) {
                const size_t idx = size_t(s + j) * split_stride + qh_idx;
                group_m[j] = m_part[idx];
                group_l[j] = l_part[idx];
                const size_t base = idx * HEAD_DIM + lid * 4;
                group_acc[j] = float4(acc_part[base + 0], acc_part[base + 1],
                                      acc_part[base + 2], acc_part[base + 3]);
            }
            #pragma clang loop unroll(full)
            for (int j = 0; j < group; ++j) {
                const float ls = group_l[j];
                if (ls <= 0.0f) continue;
                const float ms = group_m[j];
                const float m_new = max(m_run, ms);
                const float a0 = (l_run > 0.0f) ? exp(m_run - m_new) : 0.0f;
                const float a1 = exp(ms - m_new);
                l_run = l_run * a0 + ls * a1;
                acc4 = acc4 * a0 + group_acc[j] * a1;
                m_run = m_new;
            }
        }
        for (; s < num_splits; ++s) {
            const size_t idx = size_t(s) * split_stride + qh_idx;
            const float ls = l_part[idx];
            if (ls <= 0.0f) continue;
            const float ms = m_part[idx];
            const float m_new = max(m_run, ms);
            const float a0 = (l_run > 0.0f) ? exp(m_run - m_new) : 0.0f;
            const float a1 = exp(ms - m_new);
            l_run = l_run * a0 + ls * a1;
            const size_t base = idx * HEAD_DIM + lid * 4;
            const float4 av = float4(acc_part[base + 0], acc_part[base + 1],
                                     acc_part[base + 2], acc_part[base + 3]);
            acc4 = acc4 * a0 + av * a1;
            m_run = m_new;
        }

        if (last) {
            const float inv_l = !(l_run <= 0.0f) ? (1.0f / l_run) : 0.0f;
            device bfloat16_t* out_ptr = out_bf16 + qh_idx * HEAD_DIM;
            store_bf16_quad(out_ptr + lid * 4, acc4 * inv_l);
        } else {
            if (lid == 0) {
                m_out[qh_idx] = m_run;
                l_out[qh_idx] = l_run;
            }
            device float* dst = acc_out + qh_idx * HEAD_DIM;
            dst[lid * 4 + 0] = acc4.x;
            dst[lid * 4 + 1] = acc4.y;
            dst[lid * 4 + 2] = acc4.z;
            dst[lid * 4 + 3] = acc4.w;
        }
        )metal",
        kDecodeVecHeader, true);

    const int32_t params_buf[] = {num_splits, t_len, num_q_heads, first ? 1 : 0, last ? 1 : 0};
    Array params(params_buf, {5}, mx::int32);
    const mx::Shape ml_sh = last ? mx::Shape{1} : mx::Shape{t_len, num_q_heads};
    const mx::Shape acc_sh = last ? mx::Shape{1} : mx::Shape{t_len, num_q_heads, head_dim};
    const mx::Shape out_sh = last ? mx::Shape{t_len, num_q_heads, head_dim} : mx::Shape{1};
    return kernel(
        {m_in, l_in, acc_in, m_part, l_part, acc_part, sink, params},
        {ml_sh, ml_sh, acc_sh, out_sh},
        {mx::float32, mx::float32, mx::float32, mx::bfloat16},
        {32, num_q_heads, t_len}, {32, 1, 1},
        {{"HEAD_DIM", head_dim}},
        std::nullopt, false, {});
}

// Remote full splits go through NAX in groups of up to eight pages, folded online on each
// flush into a running FP32 (m, l, acc) state without concatenating split buffers. Only
// `t_len >= 4` enters NAX (narrower queries underfill the 16-row matmul tile and stay on the
// SIMT path). The page that crosses `start_pos - rel_extent` sends its leading full remote
// splits through NAX and keeps the rest, with relative bias, causal clip and a partial tail,
// on the SIMT pass 1. Every split keeps its absolute 256-row boundary and its position in the
// pass 2 merge order. Returns nothing when no full remote split exists or when `t_len < 4`, so
// short contexts and narrow decode keep the SIMT path unchanged.
inline std::optional<Array> nax_remote_global_decode(
    const Array& q, const Array& r, const Array& sink, const Array& rel_proj_t, const PagedKvPool& pool,
    int start_pos, int end_pos, int active_pages, int rel_extent, int head_dim, int d_rel, int gqa_ratio) {
    const int t_len = q.shape(0);
    const int page_rows = pool.page_rows();
    const int remote_end = start_pos - rel_extent;
    if (head_dim != 128 || t_len < 4 || t_len > 8 || page_rows % kDecodeSplitBlockK != 0 ||
        remote_end < kDecodeSplitBlockK - 1 || active_pages <= 0 ||
        pool.page_valid_rows(0, end_pos) < kDecodeSplitBlockK) {
        return std::nullopt;
    }
    const int num_q_heads = q.shape(1);
    const int splits_per_page = page_rows / kDecodeSplitBlockK;
    const Array dummy_f32 = mx::zeros({1}, mx::float32);
    Array m_run = dummy_f32;
    Array l_run = dummy_f32;
    Array acc_run = dummy_f32;
    bool has_state = false;
    struct PendingSplits {
        Array m;
        Array l;
        Array acc;
        int splits = 0;
    };
    std::optional<PendingSplits> pending;
    const auto fold_pending = [&](bool last) -> std::optional<Array> {
        if (!pending) return std::nullopt;
        auto step = decode_split_pass2_step_metal(
            m_run, l_run, acc_run, pending->m, pending->l, pending->acc,
            sink, pending->splits, t_len, num_q_heads, head_dim, !has_state, last);
        pending.reset();
        if (last) return std::move(step[3]);
        m_run = std::move(step[0]);
        l_run = std::move(step[1]);
        acc_run = std::move(step[2]);
        has_state = true;
        return std::nullopt;
    };
    const auto push = [&](std::vector<Array> p1, int splits) {
        pending = PendingSplits{std::move(p1[0]), std::move(p1[1]), std::move(p1[2]), splits};
    };
    std::vector<Array> keys;
    std::vector<Array> values;
    const auto flush = [&] {
        if (keys.empty()) return;
        fold_pending(false);
        const int splits = static_cast<int>(keys.size()) * splits_per_page;
        push(nax_remote_pass1(q, keys, values, page_rows, splits, head_dim, gqa_ratio), splits);
        keys.clear();
        values.clear();
    };
    for (int p = 0; p < active_pages; ++p) {
        const int page_start = p * page_rows;
        const int rows = pool.page_valid_rows(static_cast<size_t>(p), end_pos);
        if (rows <= 0) break;
        const auto& raw = pool.raw_page(static_cast<size_t>(p));
        const bool is_remote = page_start + rows - 1 <= remote_end;
        if (is_remote && rows == page_rows && raw.k.shape(0) == page_rows) {
            keys.push_back(raw.k);
            values.push_back(raw.v);
            if (static_cast<int>(keys.size()) == kGlobalBatchPages) flush();
            continue;
        }
        flush();
        const int remote_splits =
            std::clamp((remote_end + 1 - page_start) / kDecodeSplitBlockK, 0, rows / kDecodeSplitBlockK);
        if (remote_splits > 0) {
            fold_pending(false);
            const Array page_k[] = {raw.k};
            const Array page_v[] = {raw.v};
            push(nax_remote_pass1(q, page_k, page_v, page_rows, remote_splits, head_dim, gqa_ratio), remote_splits);
        }
        const int tail_rows = rows - remote_splits * kDecodeSplitBlockK;
        if (tail_rows > 0) {
            fold_pending(false);
            const int splits = (tail_rows + kDecodeSplitBlockK - 1) / kDecodeSplitBlockK;
            push(decode_split_pass1_metal(
                     q, r, sink, rel_proj_t, raw.k, raw.v,
                     start_pos, page_start, page_start + remote_splits * kDecodeSplitBlockK, rows, 0, 0,
                     rel_extent, splits, head_dim, d_rel, gqa_ratio,
                     false, true, !is_remote, true, false),
                 splits);
        }
    }
    flush();
    return fold_pending(true);
}

}  // namespace attn_decode_detail

// Thread-local NAX remote decode steps by total verify rows across lanes (1..32).
inline thread_local std::array<uint64_t, 33> nax_sdpa_calls{};

// One check per process that the NAX remote pass 1 and online pass 2 step stay finite and
// match the SIMT pass 1 on 2560 synthetic rows (10 splits, covering the 8-split unroll and
// 2-step online carry) for T = 4, 5 and 8: the FP32 attention of both within 5e-5 relative L2
// (the BF16 + BF16 probabilities measure about 1e-6 on NAX GPUs), and the BF16 outputs within
// 5e-3. A failure or exception keeps the candidate off for the rest of the process.
inline bool nax_sdpa_self_test() {
    static const bool passed = [] {
        struct LaunchGuard {
            uint64_t saved = attn_decode_detail::nax_remote_launches;
            ~LaunchGuard() { attn_decode_detail::nax_remote_launches = saved; }
        } launch_guard;
        try {
            constexpr int rows = 2560;
            constexpr int kv_heads = 8;
            constexpr int gqa = 3;
            constexpr int heads = kv_heads * gqa;
            constexpr int dim = 128;
            constexpr int d_rel = 16;
            constexpr int splits = rows / kDecodeSplitBlockK;
            const Array k = mx::random::normal({rows, kv_heads, dim}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(1));
            const Array v = mx::random::normal({rows, kv_heads, dim}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(2));
            const Array rel = mx::zeros({1, d_rel}, mx::bfloat16);
            const Array dummy_f32 = mx::zeros({1}, mx::float32);
            for (int t : {4, 5, 8}) {
                const Array q = mx::random::normal({t, heads, dim}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(10 + t));
                const Array r = mx::zeros({t, heads, d_rel}, mx::bfloat16);
                const Array sink = mx::random::normal({t, heads}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(20 + t));
                const Array keys[] = {k};
                const Array values[] = {v};
                const auto nax = attn_decode_detail::nax_remote_pass1(q, keys, values, rows, splits, dim, gqa);
                const auto simt = attn_decode_detail::decode_split_pass1_metal(
                    q, r, sink, rel, k, v, rows + 1024, 0, 0, rows, 0, 0, 1024, splits, dim, d_rel, gqa,
                    false, true, false, true, false);
                Array got = dummy_f32;
                if (t == 8) {
                    constexpr int first_splits = 8;
                    constexpr int tail_splits = splits - first_splits;
                    const auto step0 = attn_decode_detail::decode_split_pass2_step_metal(
                        dummy_f32, dummy_f32, dummy_f32,
                        mx::contiguous(mx::slice(nax[0], {0, 0, 0}, {first_splits, t, heads})),
                        mx::contiguous(mx::slice(nax[1], {0, 0, 0}, {first_splits, t, heads})),
                        mx::contiguous(mx::slice(nax[2], {0, 0, 0, 0}, {first_splits, t, heads, dim})),
                        sink, first_splits, t, heads, dim, true, false);
                    got = attn_decode_detail::decode_split_pass2_step_metal(
                        step0[0], step0[1], step0[2],
                        mx::contiguous(mx::slice(nax[0], {first_splits, 0, 0}, {splits, t, heads})),
                        mx::contiguous(mx::slice(nax[1], {first_splits, 0, 0}, {splits, t, heads})),
                        mx::contiguous(mx::slice(nax[2], {first_splits, 0, 0, 0}, {splits, t, heads, dim})),
                        sink, tail_splits, t, heads, dim, false, true)[3];
                } else {
                    got = attn_decode_detail::decode_split_pass2_step_metal(
                        dummy_f32, dummy_f32, dummy_f32, nax[0], nax[1], nax[2], sink, splits, t, heads, dim,
                        true, true)[3];
                }
                const Array want = attn_decode_detail::decode_split_pass2_metal<true>(
                    simt[0], simt[1], simt[2], sink, splits, t, heads, dim, true);
                const Array finite = mx::all(mx::isfinite(got));
                const Array error = mx::max(mx::abs(mx::astype(got, mx::float32) - mx::astype(want, mx::float32)));
                const Array exact = attn_decode_detail::merge_partials_fp32(simt[0], simt[1], simt[2], sink);
                const Array drift = mx::sqrt(mx::sum(mx::square(
                                        attn_decode_detail::merge_partials_fp32(nax[0], nax[1], nax[2], sink) - exact))) /
                                    mx::sqrt(mx::sum(mx::square(exact)));
                mx::eval({finite, error, drift});
                if (!finite.item<bool>() || !(error.item<float>() < 5e-3f) || !(drift.item<float>() < 5e-5f)) {
                    return false;
                }
            }
            return true;
        } catch (...) {
            return false;
        }
    }();
    return passed;
}

// `VESPERFORGE_INKLING2_NAX_SDPA=0` keeps the SIMT remote decode under `C_VERIFY_NAX_SDPA`.
inline bool nax_sdpa_available() {
    const char* setting = std::getenv("VESPERFORGE_INKLING2_NAX_SDPA");
    return mx::default_device() == mx::Device::gpu && mx::metal::is_nax_available() &&
           !(setting && std::string_view(setting) == "0") && nax_sdpa_self_test();
}

inline Array rot4_global_attention_decode(
    const Array& q, const Array& r, const Array& sink, const Array& rel_proj_t,
    const PagedKvPool& pool, int start_pos, int end_pos, int active_pages,
    int rel_extent, int head_dim, int d_rel, int gqa_ratio, bool rot4_nax) {
    const int t_len = q.shape(0);
    const int num_q_heads = q.shape(1);
    const int num_kv_heads = pool.num_kv_heads();
    const int page_rows = pool.page_rows();

    // Collect bound rot4 chunks active within [0, end_pos).
    std::vector<Array> chunk_blobs;
    std::vector<int> chunk_caps;
    std::vector<int> chunk_valids;
    int rot4_total_rows = 0;
    const auto& chunks = pool.rot4_chunks();
    chunk_blobs.reserve(chunks.size());
    chunk_caps.reserve(chunks.size());
    chunk_valids.reserve(chunks.size());
    for (const auto& ch : chunks) {
        const int ch_start_row = ch.start_page * page_rows;
        if (ch_start_row >= end_pos) {
            continue;
        }
        const int valid = std::min(ch.cap_rows, end_pos - ch_start_row);
        if (valid <= 0) {
            continue;
        }
        chunk_blobs.push_back(ch.blob);
        chunk_caps.push_back(ch.cap_rows);
        chunk_valids.push_back(valid);
        rot4_total_rows += valid;
    }

    // Collect unsealed BF16 pages active within [0, end_pos) (Page 0 plus tail pages).
    std::vector<Array> bf16_k;
    std::vector<Array> bf16_v;
    std::vector<int> bf16_starts;
    std::vector<int> bf16_valids;
    int bf16_total_splits = 0;
    for (int p = 0; p < active_pages; ++p) {
        const int vr = pool.page_valid_rows(static_cast<size_t>(p), end_pos);
        if (vr <= 0) {
            break;
        }
        const auto& raw = pool.raw_page(static_cast<size_t>(p));
        if (raw.is_rot4()) {
            continue;
        }
        bf16_k.push_back(raw.k);
        bf16_v.push_back(raw.v);
        bf16_starts.push_back(p * page_rows);
        bf16_valids.push_back(vr);
        bf16_total_splits += (vr + kRot4DecodeSplitRows - 1) / kRot4DecodeSplitRows;
    }

    const Array dummy_f32 = mx::zeros({1}, mx::float32);
    const int m_rows = t_len * gqa_ratio;
    const bool all_div32 = std::all_of(chunk_valids.begin(), chunk_valids.end(),
                                       [](int v) { return v % 32 == 0; });
    const bool use_nax = rot4_nax && rot4_nax_enabled && (m_rows > 6) && (m_rows <= 32) &&
                         all_div32 && mx::metal::is_nax_available();

    // Dispatch 1: rot4 remote pass 1 (SIMT for M <= 6 or fallback, NAX for M > 6).
    int rot4_splits = 0;
    Array m_rot4 = dummy_f32;
    Array l_rot4 = dummy_f32;
    Array acc_rot4 = dummy_f32;
    if (!chunk_blobs.empty()) {
        rot4_splits = (rot4_total_rows + kRot4DecodeSplitRows - 1) / kRot4DecodeSplitRows;
        auto p1_rot4 = use_nax
            ? rot4_decode_nax_pass1(q, chunk_blobs, chunk_caps, chunk_valids, num_kv_heads, gqa_ratio)
            : rot4_decode_simt_pass1(q, chunk_blobs, chunk_caps, chunk_valids, num_kv_heads, gqa_ratio);
        m_rot4 = std::move(p1_rot4[0]);
        l_rot4 = std::move(p1_rot4[1]);
        acc_rot4 = std::move(p1_rot4[2]);
    }

    // Dispatch 2: BF16 pass 1 over unsealed pages (Page 0 plus tail pages).
    Array m_bf16 = dummy_f32;
    Array l_bf16 = dummy_f32;
    Array acc_bf16 = dummy_f32;
    if (!bf16_k.empty()) {
        if (static_cast<int>(bf16_k.size()) <= kRot4MaxUnsealedPages) {
            auto p1_bf16 = rot4_bf16_unsealed_pass1(
                q, r, rel_proj_t, bf16_k, bf16_v, bf16_starts, bf16_valids,
                start_pos, rel_extent, num_kv_heads, d_rel, gqa_ratio);
            m_bf16 = std::move(p1_bf16[0]);
            l_bf16 = std::move(p1_bf16[1]);
            acc_bf16 = std::move(p1_bf16[2]);
        } else {
            std::vector<Array> ms, ls, accs;
            for (size_t off = 0; off < bf16_k.size(); off += kRot4MaxUnsealedPages) {
                const size_t n = std::min<size_t>(kRot4MaxUnsealedPages, bf16_k.size() - off);
                auto part = rot4_bf16_unsealed_pass1(
                    q, r, rel_proj_t,
                    std::span<const Array>(bf16_k).subspan(off, n),
                    std::span<const Array>(bf16_v).subspan(off, n),
                    std::span<const int>(bf16_starts).subspan(off, n),
                    std::span<const int>(bf16_valids).subspan(off, n),
                    start_pos, rel_extent, num_kv_heads, d_rel, gqa_ratio);
                ms.push_back(std::move(part[0]));
                ls.push_back(std::move(part[1]));
                accs.push_back(std::move(part[2]));
            }
            m_bf16 = mx::concatenate(ms, 0);
            l_bf16 = mx::concatenate(ls, 0);
            acc_bf16 = mx::concatenate(accs, 0);
        }
    }

    // Dispatch 3: Fused pass 2 merge with inline 1-SG inverse H_128.
    (void)head_dim;
    return rot4_decode_merge_pass2(
        m_rot4, l_rot4, acc_rot4, rot4_splits,
        m_bf16, l_bf16, acc_bf16, bf16_total_splits,
        sink, t_len, num_q_heads);
}

inline std::optional<Array> rot4_global_attention_batch_fast(
    const Array& q_all, const Array& r_all, const Array& sink_all, const Array& rel_proj_t,
    std::span<const PagedKvPool* const> pools, std::span<const int> start_positions,
    std::span<const int> end_positions, int rel_extent, int d_rel) {
    const int b = static_cast<int>(pools.size());
    const int num_q_heads = q_all.shape(1);
    const int num_kv_heads = pools[0]->num_kv_heads();
    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int page_rows = pools[0]->page_rows();

    std::vector<Array> chunk_blobs;
    std::vector<int> lane_chunk_begin(static_cast<size_t>(b), 0);
    std::vector<int> lane_chunk_count(static_cast<size_t>(b), 0);
    std::vector<int> chunk_row_start;
    std::vector<int> chunk_caps;
    std::vector<int> chunk_valids;
    int max_rot4_splits = 0;

    std::vector<Array> bf16_k;
    std::vector<Array> bf16_v;
    std::vector<int> lane_page_begin(static_cast<size_t>(b), 0);
    std::vector<int> lane_page_count(static_cast<size_t>(b), 0);
    std::vector<int> page_starts;
    std::vector<int> page_valids;
    std::vector<int> page_split_starts;
    std::vector<int> page_splits;
    int max_bf16_splits = 0;

    for (int lane = 0; lane < b; ++lane) {
        const auto& pool = *pools[static_cast<size_t>(lane)];
        const int end_pos = end_positions[static_cast<size_t>(lane)];
        const int active_pages = (end_pos + page_rows - 1) / page_rows;

        lane_chunk_begin[static_cast<size_t>(lane)] = static_cast<int>(chunk_blobs.size());
        int lane_rot4_rows = 0;
        for (const auto& ch : pool.rot4_chunks()) {
            const int ch_start = ch.start_page * page_rows;
            if (ch_start >= end_pos) continue;
            const int valid = std::min(ch.cap_rows, end_pos - ch_start);
            if (valid <= 0) continue;
            chunk_blobs.push_back(ch.blob);
            chunk_row_start.push_back(lane_rot4_rows);
            chunk_caps.push_back(ch.cap_rows);
            chunk_valids.push_back(valid);
            lane_rot4_rows += valid;
        }
        lane_chunk_count[static_cast<size_t>(lane)] =
            static_cast<int>(chunk_blobs.size()) - lane_chunk_begin[static_cast<size_t>(lane)];
        max_rot4_splits = std::max(
            max_rot4_splits, (lane_rot4_rows + kRot4DecodeSplitRows - 1) / kRot4DecodeSplitRows);

        lane_page_begin[static_cast<size_t>(lane)] = static_cast<int>(bf16_k.size());
        int lane_bf16_splits = 0;
        for (int p = 0; p < active_pages; ++p) {
            const int vr = pool.page_valid_rows(static_cast<size_t>(p), end_pos);
            if (vr <= 0) break;
            const auto& raw = pool.raw_page(static_cast<size_t>(p));
            if (raw.is_rot4()) continue;
            const int sp = (vr + kRot4DecodeSplitRows - 1) / kRot4DecodeSplitRows;
            bf16_k.push_back(raw.k);
            bf16_v.push_back(raw.v);
            page_starts.push_back(p * page_rows);
            page_valids.push_back(vr);
            page_split_starts.push_back(lane_bf16_splits);
            page_splits.push_back(sp);
            lane_bf16_splits += sp;
        }
        lane_page_count[static_cast<size_t>(lane)] =
            static_cast<int>(bf16_k.size()) - lane_page_begin[static_cast<size_t>(lane)];
        max_bf16_splits = std::max(max_bf16_splits, lane_bf16_splits);
    }

    if (chunk_blobs.empty() || static_cast<int>(chunk_blobs.size()) > kRot4MaxBindChunks ||
        bf16_k.empty() || max_rot4_splits <= 0 || max_bf16_splits <= 0) {
        return std::nullopt;
    }
    for (int lane = 0; lane < b; ++lane) {
        if (lane_page_count[static_cast<size_t>(lane)] <= 0 ||
            lane_page_count[static_cast<size_t>(lane)] > kRot4MaxBatchUnsealedPages) {
            return std::nullopt;
        }
    }

    auto p1_rot4 = rot4_decode_batch_simt_pass1(
        q_all, chunk_blobs, lane_chunk_begin, lane_chunk_count,
        chunk_row_start, chunk_caps, chunk_valids,
        b, max_rot4_splits, num_kv_heads, gqa_ratio);

    Array m_bf16 = mx::zeros({1}, mx::float32);
    Array l_bf16 = mx::zeros({1}, mx::float32);
    Array acc_bf16 = mx::zeros({1}, mx::float32);
    if (static_cast<int>(bf16_k.size()) <= kRot4MaxBatchUnsealedPages) {
        auto p1_bf16 = rot4_bf16_unsealed_batch_pass1(
            q_all, r_all, rel_proj_t, bf16_k, bf16_v,
            start_positions, lane_page_begin, lane_page_count,
            page_starts, page_valids, page_split_starts, page_splits,
            b, max_bf16_splits, rel_extent, num_kv_heads, d_rel, gqa_ratio);
        m_bf16 = std::move(p1_bf16[0]);
        l_bf16 = std::move(p1_bf16[1]);
        acc_bf16 = std::move(p1_bf16[2]);
    } else {
        // Partition lanes into subsets whose unsealed BF16 pages fit within the Metal buffer limit.
        std::vector<Array> ms, ls, accs;
        int g_begin = 0;
        while (g_begin < b) {
            int g_end = g_begin;
            int g_pages = 0;
            while (g_end < b &&
                   g_pages + lane_page_count[static_cast<size_t>(g_end)] <= kRot4MaxBatchUnsealedPages) {
                g_pages += lane_page_count[static_cast<size_t>(g_end)];
                ++g_end;
            }
            const int g_b = g_end - g_begin;
            const int p_off = lane_page_begin[static_cast<size_t>(g_begin)];
            std::vector<int> sub_lane_begin(static_cast<size_t>(g_b), 0);
            std::vector<int> sub_lane_count(static_cast<size_t>(g_b), 0);
            std::vector<int> sub_start_pos(static_cast<size_t>(g_b), 0);
            for (int i = 0; i < g_b; ++i) {
                const size_t src = static_cast<size_t>(g_begin + i);
                sub_lane_begin[static_cast<size_t>(i)] = lane_page_begin[src] - p_off;
                sub_lane_count[static_cast<size_t>(i)] = lane_page_count[src];
                sub_start_pos[static_cast<size_t>(i)] = start_positions[src];
            }
            const Array q_sub = mx::slice(q_all, {g_begin, 0, 0}, {g_end, num_q_heads, q_all.shape(2)});
            const Array r_sub = mx::slice(r_all, {g_begin, 0, 0}, {g_end, num_q_heads, r_all.shape(2)});
            auto part = rot4_bf16_unsealed_batch_pass1(
                q_sub, r_sub, rel_proj_t,
                std::span<const Array>(bf16_k).subspan(static_cast<size_t>(p_off), static_cast<size_t>(g_pages)),
                std::span<const Array>(bf16_v).subspan(static_cast<size_t>(p_off), static_cast<size_t>(g_pages)),
                sub_start_pos, sub_lane_begin, sub_lane_count,
                std::span<const int>(page_starts).subspan(static_cast<size_t>(p_off), static_cast<size_t>(g_pages)),
                std::span<const int>(page_valids).subspan(static_cast<size_t>(p_off), static_cast<size_t>(g_pages)),
                std::span<const int>(page_split_starts).subspan(static_cast<size_t>(p_off), static_cast<size_t>(g_pages)),
                std::span<const int>(page_splits).subspan(static_cast<size_t>(p_off), static_cast<size_t>(g_pages)),
                g_b, max_bf16_splits, rel_extent, num_kv_heads, d_rel, gqa_ratio);
            ms.push_back(std::move(part[0]));
            ls.push_back(std::move(part[1]));
            accs.push_back(std::move(part[2]));
            g_begin = g_end;
        }
        m_bf16 = mx::concatenate(ms, 1);
        l_bf16 = mx::concatenate(ls, 1);
        acc_bf16 = mx::concatenate(accs, 1);
    }

    return rot4_decode_merge_pass2(
        p1_rot4[0], p1_rot4[1], p1_rot4[2], max_rot4_splits,
        m_bf16, l_bf16, acc_bf16, max_bf16_splits,
        sink_all, b, num_q_heads);
}

template <bool BindPages = true>
inline Array inkling2_global_attention_decode(const Array& q, const Array& r, const Array& sink,
                                              const Array& rel_proj_t, const PagedKvPool& pool,
                                              int start_pos, int total_len, int rel_extent,
                                              int head_dim, int d_rel, bool nax_sdpa = false,
                                              bool rot4_nax = true) {
    const int t_len = q.shape(0);
    const int num_q_heads = q.shape(1);
    const int num_kv_heads = pool.num_kv_heads();
    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int max_q_pos = start_pos + t_len - 1;
    const int page_rows = pool.page_rows();
    const int end_pos = std::min(total_len, max_q_pos + 1);
    const int active_pages = (end_pos + page_rows - 1) / page_rows;

    if (t_len > 8) {
        std::vector<Array> chunks;
        for (int off = 0; off < t_len; off += 8) {
            const int take = std::min(8, t_len - off);
            chunks.push_back(inkling2_global_attention_decode<BindPages>(
                mx::slice(q, {off, 0, 0}, {off + take, num_q_heads, head_dim}),
                mx::slice(r, {off, 0, 0}, {off + take, num_q_heads, d_rel}),
                mx::slice(sink, {off, 0}, {off + take, num_q_heads}),
                rel_proj_t, pool, start_pos + off, total_len, rel_extent, head_dim, d_rel,
                nax_sdpa, rot4_nax));
        }
        return mx::concatenate(chunks, 0);
    }

    if (active_pages <= 0) {
        return mx::zeros({t_len, num_q_heads, head_dim}, mx::bfloat16);
    }
    if (pool.has_rot4_pages()) {
        return rot4_global_attention_decode(
            q, r, sink, rel_proj_t, pool, start_pos, end_pos, active_pages,
            rel_extent, head_dim, d_rel, gqa_ratio, rot4_nax);
    }
    if (nax_sdpa) {
        if (auto out = attn_decode_detail::nax_remote_global_decode(
                q, r, sink, rel_proj_t, pool, start_pos, end_pos, active_pages, rel_extent, head_dim, d_rel,
                gqa_ratio)) {
            return *std::move(out);
        }
    }

    // Fast single-split path when total active rows fit in one 256-row block.
    if (active_pages == 1) {
        const int valid_rows = pool.page_valid_rows(0, end_pos);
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
        return attn_decode_detail::decode_split_pass2_metal<true>(
            p1[0], p1[1], p1[2], sink, splits, t_len, num_q_heads, head_dim, true);
    }

    const int remote_end = start_pos - rel_extent;
    if constexpr (BindPages) {
        if (active_pages > 2 && page_rows % kDecodeSplitBlockK == 0) {
            attn_decode_detail::BoundGlobalDecodeMerge merge(
                q, sink, head_dim, (end_pos - 1) / kDecodeSplitBlockK + 1,
                (active_pages - 1) / attn_decode_detail::kGlobalBatchPages + 2);
            for (int p = 0; p < active_pages;) {
                const int page_start = p * page_rows;
                int rows = pool.page_valid_rows(static_cast<size_t>(p), end_pos);
                if (rows <= 0) break;
                const bool is_remote = page_start + rows - 1 <= remote_end;
                int pages = 1;
                // Keep one relative-bias specialization per dispatch and preserve page-local split boundaries.
                while (pages < attn_decode_detail::kGlobalBatchPages && pages < active_pages - p &&
                       rows == pages * page_rows) {
                    const int next = p + pages;
                    const int valid = pool.page_valid_rows(static_cast<size_t>(next), end_pos);
                    if (valid <= 0 || (next * page_rows + valid - 1 <= remote_end) != is_remote) break;
                    rows += valid;
                    ++pages;
                }
                const int splits = (rows + kDecodeSplitBlockK - 1) / kDecodeSplitBlockK;
                merge.push(attn_decode_detail::paged_decode_split_pass1(
                    merge.query(), r, rel_proj_t, pool, p, pages, rows, start_pos, rel_extent,
                    splits, head_dim, d_rel, gqa_ratio, !is_remote));
                p += pages;
            }
            return merge.finish();
        }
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
        const int rows = pool.page_valid_rows(static_cast<size_t>(p), end_pos);
        if (rows <= 0) break;
        const bool is_remote = page_start + rows - 1 <= remote_end;
        const int splits = (rows + kDecodeSplitBlockK - 1) / kDecodeSplitBlockK;
        const auto& raw = pool.raw_page(static_cast<size_t>(p));
        auto p1 = attn_decode_detail::decode_split_pass1_metal(
            q, r, sink, rel_proj_t, raw.k, raw.v,
            start_pos, page_start, page_start, rows, 0, 0, rel_extent, splits,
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
    return attn_decode_detail::decode_split_pass2_metal<true>(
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

inline std::atomic<uint64_t>& swa_verify_batch_dispatch_counter() {
    static std::atomic<uint64_t> counter{0};
    return counter;
}

// Set VESPERFORGE_INKLING2_SWA_VERIFY_BATCH=0 to disable batched multi-row SWA verify attention.
inline bool swa_verify_batch_enabled() {
    if (mx::default_device() != mx::Device::gpu) {
        return false;
    }
    const char* setting = std::getenv("VESPERFORGE_INKLING2_SWA_VERIFY_BATCH");
    return !(setting && std::string_view(setting) == "0");
}

// Multi-lane variable-length SWA verify attention (B = 1..4, total_q <= 16).
// Preserves exact 0-ULP parity with per-lane inkling2_swa_attention_decode.
inline Array inkling2_swa_attention_verify_batch(const Array& q_all, const Array& r_all,
                                                 const Array& sink_all, const Array& rel_proj_t,
                                                 std::span<const SwaRingKvCache* const> rings,
                                                 std::span<const int> start_positions,
                                                 std::span<const int> lane_ends,
                                                 int window_size, int rel_extent,
                                                 int head_dim, int d_rel) {
    const int b = static_cast<int>(rings.size());
    if (b <= 0 || b > 4 || static_cast<int>(start_positions.size()) != b ||
        static_cast<int>(lane_ends.size()) != b + 1 || lane_ends[0] != 0) {
        throw std::invalid_argument("invalid Inkling2 SWA verify batch arguments");
    }
    const int total_q = lane_ends[static_cast<size_t>(b)];
    if (total_q <= 0 || total_q > 16 || q_all.shape(0) != total_q ||
        r_all.shape(0) != total_q || sink_all.shape(0) != total_q) {
        throw std::invalid_argument("invalid Inkling2 SWA verify batch query row count");
    }
    if (b == 1) {
        return inkling2_swa_attention_decode(
            q_all, r_all, sink_all, rel_proj_t, *rings[0],
            start_positions[0], window_size, rel_extent, head_dim, d_rel);
    }
    if (mx::default_device() != mx::Device::gpu) {
        throw std::runtime_error("Inkling2 SWA verify batch requires GPU device");
    }

    const int num_q_heads = q_all.shape(1);
    const int num_kv_heads = rings[0]->num_kv_heads();
    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int ring_cap = rings[0]->ring_capacity();

    std::array<Array, 4> k_arr = {rings[0]->raw_k(), rings[0]->raw_k(), rings[0]->raw_k(), rings[0]->raw_k()};
    std::array<Array, 4> v_arr = {rings[0]->raw_v(), rings[0]->raw_v(), rings[0]->raw_v(), rings[0]->raw_v()};
    std::array<int32_t, 16 * 4> meta_buf{};
    int max_splits = 1;

    for (int i = 0; i < b; ++i) {
        const size_t idx = static_cast<size_t>(i);
        if (rings[idx]->ring_capacity() != ring_cap || rings[idx]->num_kv_heads() != num_kv_heads) {
            throw std::invalid_argument("Inkling2 SWA verify batch ring geometry mismatch");
        }
        const int s0 = lane_ends[idx];
        const int s1 = lane_ends[idx + 1];
        if (s1 <= s0) {
            throw std::invalid_argument("Inkling2 SWA verify batch lane length must be positive");
        }
        k_arr[idx] = rings[idx]->raw_k();
        v_arr[idx] = rings[idx]->raw_v();
        const int start_pos = start_positions[idx];
        for (int q_row = s0; q_row < s1; ++q_row) {
            const int p_q = start_pos + (q_row - s0);
            const int min_k = std::max(0, p_q - window_size + 1);
            const int base_block = min_k / kDecodeSplitBlockK;
            const int end_block = p_q / kDecodeSplitBlockK;
            const int base_pos = base_block * kDecodeSplitBlockK;
            const int valid_k = p_q - base_pos + 1;
            const size_t mo = static_cast<size_t>(q_row) * 4;
            meta_buf[mo + 0] = i;
            meta_buf[mo + 1] = p_q;
            meta_buf[mo + 2] = base_pos;
            meta_buf[mo + 3] = valid_k;
            max_splits = std::max(max_splits, end_block - base_block + 1);
        }
    }

    Array row_meta(meta_buf.data(), {total_q * 4}, mx::int32);
    swa_verify_batch_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
    if (max_splits == 1) {
        return attn_decode_detail::decode_swa_verify_batch_pass1_metal(
            q_all, r_all, sink_all, rel_proj_t, k_arr, v_arr,
            row_meta, total_q, ring_cap, window_size, rel_extent, 1,
            head_dim, d_rel, gqa_ratio, true)[3];
    }
    auto p1 = attn_decode_detail::decode_swa_verify_batch_pass1_metal(
        q_all, r_all, sink_all, rel_proj_t, k_arr, v_arr,
        row_meta, total_q, ring_cap, window_size, rel_extent, max_splits,
        head_dim, d_rel, gqa_ratio, false);
    return attn_decode_detail::decode_split_pass2_metal(
        p1[0], p1[1], p1[2], sink_all, max_splits, total_q, num_q_heads, head_dim, true);
}

// Direct-bind Global batch for one token per stream and up to four streams.
inline Array inkling2_global_attention_batch(const Array& q_all, const Array& r_all,
                                             const Array& sink_all, const Array& rel_proj_t,
                                             std::span<const PagedKvPool* const> pools,
                                             std::span<const int> start_positions,
                                             std::span<const int> total_lens,
                                             int rel_extent, int head_dim, int d_rel,
                                             bool nax_sdpa = false, bool rot4_nax = true) {
    const int b = static_cast<int>(pools.size());
    if (b <= 0 || static_cast<int>(start_positions.size()) != b ||
        static_cast<int>(total_lens.size()) != b) {
        throw std::invalid_argument("invalid Inkling2 Global batch arguments");
    }
    if (b == 1) {
        return inkling2_global_attention_decode(
            q_all, r_all, sink_all, rel_proj_t, *pools[0],
            start_positions[0], total_lens[0], rel_extent, head_dim, d_rel, nax_sdpa, rot4_nax);
    }
    const int t_len = q_all.shape(0) / b;
    if (t_len < 1 || t_len * b != q_all.shape(0)) {
        throw std::invalid_argument("invalid Inkling2 Global batch query shape");
    }
    const int page_rows = pools[0]->page_rows();
    const int kv_heads = pools[0]->num_kv_heads();
    const bool matching_pages = std::all_of(pools.begin(), pools.end(), [&](const auto* pool) {
        return pool->page_rows() == page_rows && pool->num_kv_heads() == kv_heads;
    });
    const bool any_rot4 = std::any_of(pools.begin(), pools.end(), [](const auto* pool) {
        return pool->has_rot4_pages();
    });
    if (any_rot4) {
        if (b <= 4 && t_len == 1 && matching_pages && head_dim == kRot4HeadDim &&
            page_rows % kDecodeSplitBlockK == 0) {
            std::vector<int> end;
            end.reserve(static_cast<size_t>(b));
            for (int lane = 0; lane < b; ++lane) {
                end.push_back(std::min({total_lens[static_cast<size_t>(lane)],
                                        start_positions[static_cast<size_t>(lane)] + t_len,
                                        pools[static_cast<size_t>(lane)]->length()}));
            }
            if (auto out = rot4_global_attention_batch_fast(
                    q_all, r_all, sink_all, rel_proj_t, pools, start_positions, end, rel_extent, d_rel)) {
                return *std::move(out);
            }
        }
        const int num_q = q_all.shape(1);
        std::vector<Array> out_lanes;
        out_lanes.reserve(static_cast<size_t>(b));
        for (int i = 0; i < b; ++i) {
            const size_t idx = static_cast<size_t>(i);
            out_lanes.push_back(inkling2_global_attention_decode(
                mx::slice(q_all, {i * t_len, 0, 0}, {(i + 1) * t_len, num_q, head_dim}),
                mx::slice(r_all, {i * t_len, 0, 0}, {(i + 1) * t_len, num_q, d_rel}),
                mx::slice(sink_all, {i * t_len, 0}, {(i + 1) * t_len, num_q}),
                rel_proj_t, *pools[idx], start_positions[idx], total_lens[idx],
                rel_extent, head_dim, d_rel, nax_sdpa, rot4_nax));
        }
        return mx::concatenate(out_lanes, 0);
    }
    // Narrow `t_len == 1` lanes stay on the batched SIMT path (NAX requires `t_len >= 4`).
    if (b <= 4 && t_len == 1 && matching_pages && page_rows % kDecodeSplitBlockK == 0 &&
        (head_dim == 32 || head_dim == 128)) {
        std::vector<int> end;
        for (int lane = 0; lane < b; ++lane) {
            end.push_back(std::min({total_lens[lane], start_positions[lane] + t_len,
                                    pools[lane]->length()}));
        }
        if (std::any_of(end.begin(), end.end(), [](int len) { return len > 0; })) {
            return attn_decode_detail::global_batch_decode(
                q_all, r_all, sink_all, rel_proj_t, pools, start_positions, end, rel_extent, head_dim, d_rel);
        }
        return mx::zeros(q_all.shape(), mx::bfloat16);
    }
    const int num_q = q_all.shape(1);
    std::vector<Array> out_lanes;
    out_lanes.reserve(static_cast<size_t>(b));
    for (int i = 0; i < b; ++i) {
        const size_t idx = static_cast<size_t>(i);
        out_lanes.push_back(inkling2_global_attention_decode(
            mx::slice(q_all, {i * t_len, 0, 0}, {(i + 1) * t_len, num_q, head_dim}),
            mx::slice(r_all, {i * t_len, 0, 0}, {(i + 1) * t_len, num_q, d_rel}),
            mx::slice(sink_all, {i * t_len, 0}, {(i + 1) * t_len, num_q}),
            rel_proj_t, *pools[idx], start_positions[idx], total_lens[idx],
            rel_extent, head_dim, d_rel, nax_sdpa, rot4_nax));
    }
    return mx::concatenate(out_lanes, 0);
}

// Bind both ring buffers directly. The gather rotates each K tile as it loads
// into shared SRAM and reads V from the same physical slots.
inline Array inkling2_mtp_attention_ring(const Array& q, const Array& k_blk, const Array& v_blk,
                                         const SwaRingKvCache& ring, const Array& coefficients,
                                         int context_begin) {
    static const auto kernel = attn_decode_detail::make_bound_split_pass1(1);
    const int t_len = q.shape(0);
    const int heads = q.shape(1);
    const int kv_heads = ring.num_kv_heads();
    const int head_dim = ring.head_dim();
    if (head_dim != 32 && head_dim != 128) {
        throw std::invalid_argument("Inkling2 MTP attention requires head_dim 32 or 128");
    }
    const int rows = coefficients.shape(0);
    const auto dummy = mx::zeros({1, 2}, mx::bfloat16);
    if (rows == 0) {
        return attn_decode_detail::decode_split_pass1_metal(
            q, dummy, dummy, dummy, k_blk, v_blk, 0, 0, 0, t_len, 0,
            0, 0, 1, head_dim, 1, heads / kv_heads, false, false, false, false, true)[3];
    }
    const auto partials = [&](const Array& k, const Array& v, int begin, int count, bool rotate) {
        constexpr int split_rows = kDecodeSplitBlockK;
        const int splits = (count + split_rows - 1) / split_rows;
        const int32_t params[] = {kv_heads, t_len, t_len, count, 1, begin, split_rows,
                                  count, 0, 0, begin + count, ring.ring_capacity()};
        return kernel(
            {q, dummy, dummy, Array(params, {12}, mx::int32), coefficients, k, v},
            {{splits, t_len, heads, head_dim + 4}}, {mx::float32},
            {splits * 32, t_len * kv_heads, 1}, {32, t_len, 1},
            {{"HEAD_DIM", head_dim}, {"D_REL", 1}, {"GQA_RATIO", heads / kv_heads},
             {"MTP", true}, {"RELATIVE", false}, {"RING", rotate}},
            std::nullopt, false, {})[0];
    };
    return attn_decode_detail::merge_bound_partials(
        {partials(ring.raw_k(), ring.raw_v(), context_begin, rows, true),
         partials(k_blk, v_blk, 0, t_len, false)}, dummy, t_len, heads, head_dim, false);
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
