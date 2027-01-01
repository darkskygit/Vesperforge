#pragma once

// GLM-5.3 sparse MLA prefill: gather-free 1-pass FP32 attention and 2D tiled
// BF16 pool scoring on Metal.
//
// Switches:
//   VESPERFORGE_GLM_PREFILL_SPARSE_SDPA=0   stock take + SDPA prefill path (A/B)
//   VESPERFORGE_GLM_PREFILL_FAST_SELECT=0   stock FP32 pool scoring + argpartition (A/B)
//   VESPERFORGE_GLM_VERIFY_PREFILL_SPARSE=1 runtime FP32 reference and 0-ULP check

#include "glm_mla_decode_sdpa.hpp"
#include "glm_prefill_phases.hpp"
#include "metal_kernel.hpp"
#include "row_contiguous.hpp"
#include "stream_sync.hpp"
#include <mlx/config.h>
#include <mlx/mlx.h>
#include <mlx/primitives.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vf::glm_mla_prefill {
namespace mx = mlx::core;
using Array = mx::array;

inline constexpr int heads = 64;
inline constexpr int width = 512;
inline constexpr int index_heads = 32;
inline constexpr int index_dim = 128;
inline constexpr int pool_budget = 512;
inline constexpr float scale = 0.0625f;
inline constexpr float verify_abs = 2e-3f;
inline constexpr float verify_rel = 1.0f / 128.0f;
inline constexpr int max_score_elems = 16 * 1024 * 1024;

struct Counts {
    uint64_t calls = 0;
    uint64_t rows = 0;
    uint64_t tiles = 0;
    uint64_t pool_score_calls = 0;
    uint64_t fast_select_calls = 0;
    uint64_t stock_select_calls = 0;
    uint64_t sdpa_calls = 0;
    uint64_t verified = 0;
    float max_abs_diff = 0.0f;
};
inline thread_local Counts counts;

inline bool sdpa_enabled() {
    return glm_mla_decode_sdpa::env_switch("VESPERFORGE_GLM_PREFILL_SPARSE_SDPA", true);
}

inline bool fast_select_enabled() {
    return glm_mla_decode_sdpa::env_switch("VESPERFORGE_GLM_PREFILL_FAST_SELECT", true);
}

inline bool verify_enabled() {
    return glm_mla_decode_sdpa::env_switch("VESPERFORGE_GLM_VERIFY_PREFILL_SPARSE", false);
}

inline int adaptive_r_tile(int rows, int pools) {
    const int r_cap = std::clamp(max_score_elems / std::max(pools, 1), 16, 1024);
    return std::min(rows, ((r_cap + 31) / 32) * 32);
}

inline constexpr const char* pool_scores_header = R"metal(
#include <metal_simdgroup_matrix>
template <typename Elem> struct PrefillPackTraits;
template <> struct PrefillPackTraits<bfloat16_t> {
    using pack4 = packed_bfloat4;
    using vec4 = bfloat4;
    using pack2 = packed_bfloat2;
    using vec2 = bfloat2;
};
template <> struct PrefillPackTraits<float> {
    using pack4 = packed_float4;
    using vec4 = float4;
    using pack2 = packed_float2;
    using vec2 = float2;
};
)metal";

inline constexpr const char* pool_scores_source = R"metal(
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    constexpr int D = 128;
    constexpr int BR = 32;
    constexpr int BP = 32;
    constexpr int KEY_STRIDE = 132;
    const uint lane = thread_index_in_simdgroup;
    const uint group = simdgroup_index_in_threadgroup;
    const uint tid = thread_position_in_threadgroup.x;
    const int rows = int(query_shape[0]);
    const int pools = int(bank_shape[0]);
    const int row_base = int(threadgroup_position_in_grid.y) * BR;
    const int pool_base = int(threadgroup_position_in_grid.x) * BP;

    threadgroup B keys_sh[BP][KEY_STRIDE];
    threadgroup float w_sh[BR][33];

    using BPack4 = typename PrefillPackTraits<B>::pack4;
    using BVec4 = typename PrefillPackTraits<B>::vec4;
    for (uint i4 = tid; i4 < uint(BP * 32); i4 += 256u) {
        const uint p_idx = i4 >> 5;
        const uint c4 = i4 & 31u;
        const int pool = pool_base + int(p_idx);
        BVec4 v = BVec4(B(0));
        if (pool < pools) {
            v = BVec4(*(const device BPack4*)(bank + size_t(pool) * D + (c4 << 2)));
        }
        threadgroup B* dst = &keys_sh[p_idx][c4 << 2];
        dst[0] = v[0];
        dst[1] = v[1];
        dst[2] = v[2];
        dst[3] = v[3];
    }

    for (uint i = tid; i < uint(BR * 32); i += 256u) {
        const uint r_idx = i >> 5;
        const uint h_idx = i & 31u;
        const int row = row_base + int(r_idx);
        w_sh[r_idx][h_idx] = (row < rows) ? float(weights[size_t(row) * 32ul + h_idx]) : 0.0f;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_r = group >> 1;
    const uint sg_p = group & 1u;
    const uint r_off = sg_r * 8u;
    const uint p_off = sg_p * 16u;
    const uint fragment_row = ((lane >> 2) & 4u) + ((lane >> 1) & 3u);
    const uint fragment_col = (((lane >> 2) & 2u) | (lane & 1u)) * 2u;
    const int row = row_base + int(r_off + fragment_row);
    const bool row_valid = row < rows;

    float2 lvl0[5];
    float2 lvl1[5];
    float2 sum0(0.0f);
    float2 sum1(0.0f);

    for (int head = 0; head < 32; ++head) {
        simdgroup_matrix<float, 8, 8> acc0(0.0f);
        simdgroup_matrix<float, 8, 8> acc1(0.0f);
        const device T* q_row = row_valid
            ? (query + (size_t(row) * 32ul + size_t(head)) * D + fragment_col)
            : nullptr;
        #pragma unroll
        for (int tile = 0; tile < 16; ++tile) {
            float2 qv(0.0f);
            if (row_valid) {
                const auto pair = typename PrefillPackTraits<T>::vec2(
                    *(const device typename PrefillPackTraits<T>::pack2*)(q_row + tile * 8));
                qv = float2(pair);
            }
            simdgroup_matrix<float, 8, 8> qm;
            reinterpret_cast<thread float2&>(qm.thread_elements()) = qv;

            const uint dim_idx = uint(tile * 8) + fragment_row;
            const uint kp0 = p_off + fragment_col;
            const float2 kv0 = float2(float(keys_sh[kp0][dim_idx]), float(keys_sh[kp0 + 1u][dim_idx]));
            simdgroup_matrix<float, 8, 8> km0;
            reinterpret_cast<thread float2&>(km0.thread_elements()) = kv0;
            simdgroup_multiply_accumulate(acc0, qm, km0, acc0);

            const uint kp1 = p_off + 8u + fragment_col;
            const float2 kv1 = float2(float(keys_sh[kp1][dim_idx]), float(keys_sh[kp1 + 1u][dim_idx]));
            simdgroup_matrix<float, 8, 8> km1;
            reinterpret_cast<thread float2&>(km1.thread_elements()) = kv1;
            simdgroup_multiply_accumulate(acc1, qm, km1, acc1);
        }
        const float w = w_sh[r_off + fragment_row][head];
        const float2 d0 = reinterpret_cast<thread float2&>(acc0.thread_elements());
        const float2 d1 = reinterpret_cast<thread float2&>(acc1.thread_elements());
        const float pos00 = isnan(d0.x) ? d0.x : max(d0.x, 0.0f);
        const float pos01 = isnan(d0.y) ? d0.y : max(d0.y, 0.0f);
        const float pos10 = isnan(d1.x) ? d1.x : max(d1.x, 0.0f);
        const float pos11 = isnan(d1.y) ? d1.y : max(d1.y, 0.0f);
        // 5-level pairwise binary tree matches MLX mx::sum(prod, 0) at 0 ULP.
        float2 v0 = float2(pos00 * w, pos01 * w);
        float2 v1 = float2(pos10 * w, pos11 * w);
        if ((head & 1) == 0) {
            lvl0[0] = v0;
            lvl1[0] = v1;
        } else {
            v0 = lvl0[0] + v0;
            v1 = lvl1[0] + v1;
            if ((head & 2) == 0) {
                lvl0[1] = v0;
                lvl1[1] = v1;
            } else {
                v0 = lvl0[1] + v0;
                v1 = lvl1[1] + v1;
                if ((head & 4) == 0) {
                    lvl0[2] = v0;
                    lvl1[2] = v1;
                } else {
                    v0 = lvl0[2] + v0;
                    v1 = lvl1[2] + v1;
                    if ((head & 8) == 0) {
                        lvl0[3] = v0;
                        lvl1[3] = v1;
                    } else {
                        v0 = lvl0[3] + v0;
                        v1 = lvl1[3] + v1;
                        if ((head & 16) == 0) {
                            lvl0[4] = v0;
                            lvl1[4] = v1;
                        } else {
                            sum0 = lvl0[4] + v0;
                            sum1 = lvl1[4] + v1;
                        }
                    }
                }
            }
        }
    }

    if (row_valid) {
        device T* out_row = scores + size_t(row) * size_t(pools);
        const int p0 = pool_base + int(p_off + fragment_col);
        if (p0 < pools) out_row[p0] = T(sum0.x);
        if (p0 + 1 < pools) out_row[p0 + 1] = T(sum0.y);
        const int p1 = pool_base + int(p_off + 8u + fragment_col);
        if (p1 < pools) out_row[p1] = T(sum1.x);
        if (p1 + 1 < pools) out_row[p1 + 1] = T(sum1.y);
    }
)metal";

inline constexpr const char* sdpa_source = R"metal(
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    constexpr int D = 512;
    constexpr int EPT = D / 32;
    constexpr int BK = 16;
    const int lane = int(thread_index_in_simdgroup);
    const int sg = int(thread_position_in_threadgroup.y);
    const int head = int(thread_position_in_grid.y);
    const int row = int(threadgroup_position_in_grid.z);
    const int col = lane * EPT;
    const int rows = HEAD_MAJOR ? int(queries_shape[1]) : int(queries_shape[0]);
    const int keys = int(ids_shape[1]);
    const int total = int(latent_shape[0]);
    const auto* row_ids = ids + size_t(row) * size_t(keys);
    const size_t latent_row_stride = size_t(latent_strides[0]);
    const bool latent_aligned16 =
        ((uintptr_t(latent) & 15ul) == 0ul) && ((latent_row_stride & 7ul) == 0ul);

    const size_t q_off = HEAD_MAJOR
        ? (size_t(head) * size_t(queries_strides[0]) + size_t(row) * size_t(queries_strides[1]))
        : (size_t(row) * size_t(queries_strides[0]) + size_t(head) * size_t(queries_strides[1]));
    const device bfloat16_t* qp = queries + q_off + size_t(col);
    float q[EPT];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const packed_bfloat4 qv = *(const device packed_bfloat4*)(qp + g * 4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            q[g * 4 + i] = 0.0625f * float(qv[i]);
        }
    }

    alignas(16) threadgroup bfloat16_t kv_stage[BK][520];
    threadgroup int id_stage[BK];

    float o[EPT] = {0};
    float max_score = Limits<float>::finite_min;
    float sum_exp = 0.f;

    for (int base = 0; base < keys; base += BK) {
        if (base > 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (sg == 0 && lane < BK) {
            const int slot = base + lane;
            const int id = slot < keys ? row_ids[slot] : -1;
            id_stage[lane] = (id >= 0 && id < total) ? id : -1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int load_id = id_stage[sg];
        if (load_id >= 0) {
            const device bfloat16_t* src =
                latent + size_t(load_id) * latent_row_stride + size_t(col);
            threadgroup bfloat16_t* dst = &kv_stage[sg][col];
            if (latent_aligned16) {
                *(threadgroup uint4*)(dst) = *(const device uint4*)(src);
                *(threadgroup uint4*)(dst + 8) = *(const device uint4*)(src + 8);
            } else {
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const packed_bfloat4 v = *(const device packed_bfloat4*)(src + g * 4);
                    *(threadgroup packed_bfloat4*)(dst + g * 4) = v;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int k = 0; k < BK; k += 2) {
            const bool use0 = id_stage[k] >= 0;
            const bool use1 = id_stage[k + 1] >= 0;
            if (!use0 && !use1) {
                continue;
            }
            uint4 k0a = uint4(0);
            uint4 k0b = uint4(0);
            uint4 k1a = uint4(0);
            uint4 k1b = uint4(0);
            if (use0) {
                const threadgroup bfloat16_t* p0 = &kv_stage[k][col];
                k0a = *(const threadgroup uint4*)(p0);
                k0b = *(const threadgroup uint4*)(p0 + 8);
            }
            if (use1) {
                const threadgroup bfloat16_t* p1 = &kv_stage[k + 1][col];
                k1a = *(const threadgroup uint4*)(p1);
                k1b = *(const threadgroup uint4*)(p1 + 8);
            }
            float s0 = 0.f;
            float s1 = 0.f;
            const bfloat2 a0 = as_type<bfloat2>(k0a.x); const bfloat2 b0 = as_type<bfloat2>(k1a.x);
            s0 += q[0] * float(a0.x); s1 += q[0] * float(b0.x);
            s0 += q[1] * float(a0.y); s1 += q[1] * float(b0.y);
            const bfloat2 a1 = as_type<bfloat2>(k0a.y); const bfloat2 b1 = as_type<bfloat2>(k1a.y);
            s0 += q[2] * float(a1.x); s1 += q[2] * float(b1.x);
            s0 += q[3] * float(a1.y); s1 += q[3] * float(b1.y);
            const bfloat2 a2 = as_type<bfloat2>(k0a.z); const bfloat2 b2 = as_type<bfloat2>(k1a.z);
            s0 += q[4] * float(a2.x); s1 += q[4] * float(b2.x);
            s0 += q[5] * float(a2.y); s1 += q[5] * float(b2.y);
            const bfloat2 a3 = as_type<bfloat2>(k0a.w); const bfloat2 b3 = as_type<bfloat2>(k1a.w);
            s0 += q[6] * float(a3.x); s1 += q[6] * float(b3.x);
            s0 += q[7] * float(a3.y); s1 += q[7] * float(b3.y);
            const bfloat2 a4 = as_type<bfloat2>(k0b.x); const bfloat2 b4 = as_type<bfloat2>(k1b.x);
            s0 += q[8] * float(a4.x); s1 += q[8] * float(b4.x);
            s0 += q[9] * float(a4.y); s1 += q[9] * float(b4.y);
            const bfloat2 a5 = as_type<bfloat2>(k0b.y); const bfloat2 b5 = as_type<bfloat2>(k1b.y);
            s0 += q[10] * float(a5.x); s1 += q[10] * float(b5.x);
            s0 += q[11] * float(a5.y); s1 += q[11] * float(b5.y);
            const bfloat2 a6 = as_type<bfloat2>(k0b.z); const bfloat2 b6 = as_type<bfloat2>(k1b.z);
            s0 += q[12] * float(a6.x); s1 += q[12] * float(b6.x);
            s0 += q[13] * float(a6.y); s1 += q[13] * float(b6.y);
            const bfloat2 a7 = as_type<bfloat2>(k0b.w); const bfloat2 b7 = as_type<bfloat2>(k1b.w);
            s0 += q[14] * float(a7.x); s1 += q[14] * float(b7.x);
            s0 += q[15] * float(a7.y); s1 += q[15] * float(b7.y);

            s0 = simd_sum(s0);
            s1 = simd_sum(s1);
            const float next = max(max_score, max(use0 ? s0 : max_score, use1 ? s1 : max_score));
            const float keep = fast::exp(max_score - next);
            const float a0w = use0 ? fast::exp(s0 - next) : 0.f;
            const float a1w = use1 ? fast::exp(s1 - next) : 0.f;
            max_score = next;
            sum_exp = sum_exp * keep + a0w + a1w;

            o[0] = o[0] * keep + a0w * float(a0.x) + a1w * float(b0.x);
            o[1] = o[1] * keep + a0w * float(a0.y) + a1w * float(b0.y);
            o[2] = o[2] * keep + a0w * float(a1.x) + a1w * float(b1.x);
            o[3] = o[3] * keep + a0w * float(a1.y) + a1w * float(b1.y);
            o[4] = o[4] * keep + a0w * float(a2.x) + a1w * float(b2.x);
            o[5] = o[5] * keep + a0w * float(a2.y) + a1w * float(b2.y);
            o[6] = o[6] * keep + a0w * float(a3.x) + a1w * float(b3.x);
            o[7] = o[7] * keep + a0w * float(a3.y) + a1w * float(b3.y);
            o[8] = o[8] * keep + a0w * float(a4.x) + a1w * float(b4.x);
            o[9] = o[9] * keep + a0w * float(a4.y) + a1w * float(b4.y);
            o[10] = o[10] * keep + a0w * float(a5.x) + a1w * float(b5.x);
            o[11] = o[11] * keep + a0w * float(a5.y) + a1w * float(b5.y);
            o[12] = o[12] * keep + a0w * float(a6.x) + a1w * float(b6.x);
            o[13] = o[13] * keep + a0w * float(a6.y) + a1w * float(b6.y);
            o[14] = o[14] * keep + a0w * float(a7.x) + a1w * float(b7.x);
            o[15] = o[15] * keep + a0w * float(a7.y) + a1w * float(b7.y);
        }
    }

    const size_t out_off = HEAD_MAJOR
        ? ((size_t(head) * size_t(rows) + size_t(row)) * D + size_t(col))
        : ((size_t(row) * 64ul + size_t(head)) * D + size_t(col));
    device bfloat16_t* dst = out + out_off;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const float v0 = (sum_exp == 0.f) ? o[g * 4 + 0] : (o[g * 4 + 0] / sum_exp);
        const float v1 = (sum_exp == 0.f) ? o[g * 4 + 1] : (o[g * 4 + 1] / sum_exp);
        const float v2 = (sum_exp == 0.f) ? o[g * 4 + 2] : (o[g * 4 + 2] / sum_exp);
        const float v3 = (sum_exp == 0.f) ? o[g * 4 + 3] : (o[g * 4 + 3] / sum_exp);
        *(device packed_bfloat4*)(dst + g * 4) =
            packed_bfloat4(bfloat16_t(v0), bfloat16_t(v1), bfloat16_t(v2), bfloat16_t(v3));
    }
)metal";

inline Array pool_scores(const Array& q, const Array& weights, const Array& bank) {
    if (mx::default_device() != mx::Device::gpu || q.dtype() != mx::bfloat16 ||
        weights.dtype() != mx::bfloat16 ||
        (bank.dtype() != mx::bfloat16 && bank.dtype() != mx::float32) ||
        q.ndim() != 3 || q.shape(0) < 1 || q.shape(1) != index_heads || q.shape(2) != index_dim ||
        weights.ndim() != 2 || weights.shape(0) != q.shape(0) || weights.shape(1) != index_heads ||
        bank.ndim() != 2 || bank.shape(0) < 1 || bank.shape(1) != index_dim) {
        throw std::invalid_argument("GLM prefill pool scores need GPU BF16 query/weights and BF16/FP32 bank");
    }
    static const auto kernel = vf::metal_kernel(
        "vf_glm_prefill_pool_scores", {"query", "weights", "bank"}, {"scores"},
        pool_scores_source, pool_scores_header, true);
    const int rows = q.shape(0);
    const int pools = bank.shape(0);
    ++counts.pool_score_calls;
    return kernel({q, weights, bank}, {{rows, pools}}, {mx::bfloat16},
                  {((pools + 31) / 32) * 256, (rows + 31) / 32, 1}, {256, 1, 1},
                  {{"T", q.dtype()}, {"B", bank.dtype()}},
                  std::nullopt, false, {})[0];
}

inline std::vector<int64_t> row_major_strides(const mx::Shape& shape) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (size_t i = shape.size(); i-- > 1;) {
        strides[i - 1] = strides[i] * static_cast<int64_t>(shape[i]);
    }
    return strides;
}

// Derive runtime strides for evaluated or lazy arrays without reading placeholder
// strides from unscheduled MLX nodes. Peels Slice and SliceUpdate chains iteratively
// so deep multi-segment cohort chains stay zero-copy.
inline bool synthesize_strides(const Array& a, std::vector<int64_t>& out_strides, int depth = 0) {
    if (depth > 16 || a.ndim() < 1 || a.size() == 0) {
        return false;
    }
    const size_t ndim = static_cast<size_t>(a.ndim());
    std::vector<int64_t> step_mul(ndim, 1);
    const Array* cur = &a;

    // Peel leading Slice ops iteratively.
    int steps = 0;
    while (cur->status() == mx::array::Status::unscheduled && cur->has_primitive() &&
           std::string_view(cur->primitive().name()) == "Slice") {
        if (++steps > 128 || cur->inputs().size() != 1 ||
            static_cast<size_t>(cur->inputs()[0].ndim()) != ndim) {
            return false;
        }
        const auto [starts, ends, step] =
            static_cast<const mx::Slice&>(cur->primitive()).state();
        (void)starts;
        (void)ends;
        if (step.size() != ndim) {
            return false;
        }
        for (size_t i = 0; i < ndim; ++i) {
            if (step[i] <= 0) {
                return false;
            }
            step_mul[i] *= static_cast<int64_t>(step[i]);
        }
        cur = &cur->inputs()[0];
    }

    // Peel chained SliceUpdate ops iteratively. Only row-contiguous roots qualify.
    if (cur->status() == mx::array::Status::unscheduled && cur->has_primitive() &&
        std::string_view(cur->primitive().name()) == "SliceUpdate") {
        const mx::Shape target_shape = cur->shape();
        int updates = 0;
        while (cur->status() == mx::array::Status::unscheduled && cur->has_primitive() &&
               std::string_view(cur->primitive().name()) == "SliceUpdate") {
            if (++updates > 128 || cur->inputs().empty() ||
                cur->inputs()[0].shape() != target_shape) {
                return false;
            }
            cur = &cur->inputs()[0];
        }
        const bool root_rc = (cur->status() != mx::array::Status::unscheduled)
            ? cur->flags().row_contiguous
            : vf::is_known_row_contiguous(*cur);
        if (!root_rc) {
            return false;
        }
        out_strides = row_major_strides(target_shape);
        for (size_t i = 0; i < ndim; ++i) {
            out_strides[i] *= step_mul[i];
        }
        return true;
    }

    std::vector<int64_t> base;
    if (cur->status() != mx::array::Status::unscheduled) {
        const auto& st = cur->strides();
        if (st.size() != ndim) {
            return false;
        }
        for (int64_t s : st) {
            if (s < 0) {
                return false;
            }
        }
        base.assign(st.begin(), st.end());
    } else if (vf::is_known_row_contiguous(*cur)) {
        base = row_major_strides(cur->shape());
    } else if (cur->has_primitive()) {
        const std::string_view op = cur->primitive().name();
        const auto& ins = cur->inputs();
        if (op == "Transpose" && ins.size() == 1) {
            const auto& axes = static_cast<const mx::Transpose&>(cur->primitive()).state();
            if (axes.size() != ndim) {
                return false;
            }
            std::vector<int64_t> in_strides;
            if (!synthesize_strides(ins[0], in_strides, depth + 1) || in_strides.size() != ndim) {
                return false;
            }
            base.resize(ndim);
            for (size_t i = 0; i < ndim; ++i) {
                if (axes[i] < 0 || static_cast<size_t>(axes[i]) >= ndim) {
                    return false;
                }
                base[i] = in_strides[static_cast<size_t>(axes[i])];
            }
        } else if (op == "Broadcast" && ins.size() == 1) {
            const Array& src = ins[0];
            const size_t src_ndim = static_cast<size_t>(src.ndim());
            if (src_ndim > ndim) {
                return false;
            }
            std::vector<int64_t> in_strides;
            if (src_ndim > 0) {
                if (!synthesize_strides(src, in_strides, depth + 1) ||
                    in_strides.size() != src_ndim) {
                    return false;
                }
            }
            const size_t offset = ndim - src_ndim;
            base.assign(ndim, 0);
            for (size_t i = offset; i < ndim; ++i) {
                const int in_dim = src.shape(static_cast<int>(i - offset));
                const int out_dim = cur->shape(static_cast<int>(i));
                if (in_dim == 1 && out_dim > 1) {
                    base[i] = 0;
                } else if (in_dim == out_dim) {
                    base[i] = in_strides[i - offset];
                } else {
                    return false;
                }
            }
        } else {
            return false;
        }
    } else {
        return false;
    }

    out_strides.resize(ndim);
    for (size_t i = 0; i < ndim; ++i) {
        if (base[i] < 0) {
            return false;
        }
        out_strides[i] = base[i] * step_mul[i];
    }
    return true;
}

inline bool has_valid_sdpa_strides(const Array& a, int expected_ndim) {
    std::vector<int64_t> strides;
    if (!synthesize_strides(a, strides) ||
        strides.size() != static_cast<size_t>(expected_ndim) || strides.empty()) {
        return false;
    }
    for (int64_t st : strides) {
        if (st < 0) {
            return false;
        }
    }
    return strides.back() == 1;
}

inline Array sdpa(const Array& q, const Array& latent, const Array& ids, bool head_major) {
    const int rows = head_major ? (q.ndim() == 3 ? q.shape(1) : 0)
                                : (q.ndim() == 3 ? q.shape(0) : 0);
    const int q_heads = head_major ? (q.ndim() == 3 ? q.shape(0) : 0)
                                   : (q.ndim() == 3 ? q.shape(1) : 0);
    if (mx::default_device() != mx::Device::gpu || q.dtype() != mx::bfloat16 ||
        latent.dtype() != mx::bfloat16 || ids.dtype() != mx::int32 ||
        q.ndim() != 3 || rows < 1 || q_heads != heads || q.shape(2) != width ||
        latent.ndim() != 2 || latent.shape(0) < 1 || latent.shape(1) != width ||
        ids.ndim() != 2 || ids.shape(0) != rows || ids.shape(1) < 1) {
        throw std::invalid_argument("GLM prefill sparse SDPA needs GPU BF16 queries/latent and int32 ids");
    }
    static const auto kernel = vf::metal_kernel(
        "vf_glm_mla_prefill_sdpa", {"queries", "latent", "ids"}, {"out"},
        sdpa_source, "", false);
    const Array q_in = has_valid_sdpa_strides(q, 3) ? q : mx::contiguous(q);
    const Array latent_in = has_valid_sdpa_strides(latent, 2) ? latent : mx::contiguous(latent);
    const Array ids_in = vf::is_known_row_contiguous(ids) ? ids : mx::contiguous(ids);
    const mx::Shape out_shape = head_major ? mx::Shape{heads, rows, width}
                                           : mx::Shape{rows, heads, width};
    ++counts.sdpa_calls;
    return kernel({q_in, latent_in, ids_in}, {out_shape}, {mx::bfloat16},
                  {32, heads, rows}, {32, 16, 1}, {{"HEAD_MAJOR", head_major}},
                  std::nullopt, false, {})[0];
}

inline Array fp32_reference_sdpa(const Array& q, const Array& latent, const Array& ids,
                                 bool head_major) {
    const Array q_rm = head_major ? mx::transpose(q, {1, 0, 2}) : q;
    const int rows = q_rm.shape(0);
    auto valid = (ids >= 0) & (ids < Array(latent.shape(0)));
    auto safe = mx::where(valid, ids, Array(0));
    auto kv = mx::astype(mx::take(latent, safe, 0), mx::float32);
    auto scores = mx::matmul(mx::astype(q_rm, mx::float32) * scale, mx::swapaxes(kv, 1, 2));
    auto any_valid = mx::any(valid, -1, true);
    scores = mx::where(mx::reshape(valid, {rows, 1, ids.shape(1)}), scores,
                       Array(-std::numeric_limits<float>::infinity()));
    auto probs = mx::where(mx::reshape(any_valid, {rows, 1, 1}), mx::softmax(scores, -1, true),
                           Array(0.0f));
    auto out = mx::matmul(probs, kv);
    return head_major ? mx::transpose(out, {1, 0, 2}) : out;
}

inline bool probe() {
    static const bool ok = [] {
        const auto saved = counts;
        bool passed = false;
        try {
            static thread_local const auto stream = vf::new_stream(mx::Device::gpu);
            struct StreamDrain {
                mx::Stream s;
                ~StreamDrain() noexcept {
                    try {
                        mx::synchronize(s);
                    } catch (...) {
                    }
                }
            } drain{stream};
            const mx::StreamContext scope(stream);
            const mx::config::ScopedUpdate fp32_matmul(
                mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});

            // 1. Pool scores 0-ULP check against FP32 stock reduction (BF16 and FP32 bank).
            constexpr int r = 35;
            constexpr int p = 520;
            auto iq = mx::astype(
                mx::random::normal({r, index_heads, index_dim}, mx::float32, 0.f, 1.f,
                                   mx::random::key(0x676d7031u)),
                mx::bfloat16);
            auto iw = mx::astype(
                mx::random::normal({r, index_heads}, mx::float32, 0.f, 0.1f,
                                   mx::random::key(0x676d7032u)),
                mx::bfloat16);
            auto bank_bf16 = mx::astype(
                mx::random::normal({p, index_dim}, mx::float32, 0.f, 1.f,
                                   mx::random::key(0x676d7033u)),
                mx::bfloat16);
            auto bank_fp32 = mx::astype(bank_bf16, mx::float32);
            auto stock_dots = mx::matmul(mx::transpose(mx::astype(iq, mx::float32), {1, 0, 2}),
                                         mx::transpose(bank_fp32));
            auto stock_w = mx::expand_dims(mx::transpose(mx::astype(iw, mx::float32)), -1);
            auto stock_s = mx::astype(mx::sum(mx::maximum(stock_dots, Array(0.0f)) * stock_w, 0),
                                      mx::bfloat16);
            auto got_bf16 = pool_scores(iq, iw, bank_bf16);
            auto got_fp32 = pool_scores(iq, iw, bank_fp32);
            const bool scores_ok =
                mx::array_equal(mx::view(got_bf16, mx::uint16), mx::view(stock_s, mx::uint16))
                    .item<bool>() &&
                mx::array_equal(mx::view(got_fp32, mx::uint16), mx::view(stock_s, mx::uint16))
                    .item<bool>();

            // 2. Gather-free FP32 SDPA check against FP32 reference and head-major parity.
            constexpr int sr = 4;
            constexpr int total = 48;
            constexpr int l_sel = 35;
            auto pq = mx::astype(
                mx::random::normal({sr, heads, width}, mx::float32, 0.f, 0.5f,
                                   mx::random::key(0x676d7034u)),
                mx::bfloat16);
            auto pq_hm = mx::transpose(pq, {1, 0, 2});
            auto plat = mx::astype(
                mx::random::normal({total, width}, mx::float32, 0.f, 0.5f,
                                   mx::random::key(0x676d7035u)),
                mx::bfloat16);
            std::vector<int32_t> id_vec(sr * l_sel);
            for (int row = 0; row < sr; ++row) {
                for (int k = 0; k < l_sel; ++k) {
                    id_vec[static_cast<size_t>(row) * l_sel + k] =
                        (k < 29) ? ((row * 7 + k * 3) % total) : -1;
                }
            }
            Array pids(id_vec.data(), {sr, l_sel}, mx::int32);
            auto out_rm = sdpa(pq, plat, pids, false);
            auto out_hm = sdpa(pq_hm, plat, pids, true);
            auto ref_rm = fp32_reference_sdpa(pq, plat, pids, false);
            auto excess = mx::max(mx::abs(mx::astype(out_rm, mx::float32) - ref_rm) -
                                  (verify_abs + verify_rel * mx::abs(ref_rm)));
            auto hm_ok = mx::array_equal(
                mx::view(out_hm, mx::uint16),
                mx::view(mx::contiguous(mx::transpose(out_rm, {1, 0, 2})), mx::uint16));
            mx::eval(excess, hm_ok);
            const float over = excess.item<float>();
            passed = scores_ok && hm_ok.item<bool>() && std::isfinite(over) && over <= 0.0f;
        } catch (const std::exception& error) {
            std::fprintf(stderr, "vesperforge: GLM prefill sparse MLA probe failed: %s\n",
                         error.what());
            passed = false;
        }
        counts = saved;
        return passed;
    }();
    return ok;
}

inline void prewarm() {
    if (mx::default_device() != mx::Device::gpu || !sdpa_enabled()) {
        return;
    }
    (void)probe();
}

inline bool usable(const Array& q, const Array& latent, const Array& index_q,
                   const Array& index_weights, const Array& bank, bool head_major) {
    if (!sdpa_enabled() || mx::default_device() != mx::Device::gpu) {
        return false;
    }
    const int rows = head_major ? (q.ndim() == 3 ? q.shape(1) : 0)
                                : (q.ndim() == 3 ? q.shape(0) : 0);
    const int q_heads = head_major ? (q.ndim() == 3 ? q.shape(0) : 0)
                                   : (q.ndim() == 3 ? q.shape(1) : 0);
    if (q.dtype() != mx::bfloat16 || latent.dtype() != mx::bfloat16 ||
        index_q.dtype() != mx::bfloat16 || index_weights.dtype() != mx::bfloat16 ||
        (bank.dtype() != mx::bfloat16 && bank.dtype() != mx::float32) ||
        q.ndim() != 3 || rows < 1 || q_heads != heads || q.shape(2) != width ||
        latent.ndim() != 2 || latent.shape(0) < 1 || latent.shape(1) != width ||
        index_q.ndim() != 3 || index_q.shape(0) != rows || index_q.shape(1) != index_heads ||
        index_q.shape(2) != index_dim ||
        index_weights.ndim() != 2 || index_weights.shape(0) != rows ||
        index_weights.shape(1) != index_heads ||
        bank.ndim() != 2 || bank.shape(0) < pool_budget || bank.shape(1) != index_dim) {
        return false;
    }
    return probe();
}

template <class SelectIndices, class StockSelect>
Array attend_sparse(const Array& q, const Array& latent, const Array& index_q,
                    const Array& index_weights, const Array& bank, int past, bool head_major,
                    SelectIndices&& select_indices, StockSelect&& stock_select) {
    const int rows = head_major ? q.shape(1) : q.shape(0);
    const int total = latent.shape(0);
    const int pools = bank.shape(0);
    const bool use_fast_select = fast_select_enabled();
    const bool do_verify = verify_enabled();
    const int r_tile = use_fast_select ? adaptive_r_tile(rows, pools) : std::min(rows, 8);
    const bool multi_tile = rows > r_tile;
    std::vector<Array> id_parts;
    id_parts.reserve(static_cast<size_t>((rows + r_tile - 1) / r_tile));
    std::optional<Array> prev_ids;
    for (int start = 0; start < rows; start += r_tile) {
        const int end = std::min(rows, start + r_tile);
        const int count = end - start;
        auto iq_tile = mx::slice(index_q, {start, 0, 0}, {end, index_heads, index_dim});
        auto iw_tile = mx::slice(index_weights, {start, 0}, {end, index_heads});
        Array ids(0.0f);
        if (use_fast_select) {
            auto scores = pool_scores(iq_tile, iw_tile, bank);
            glm_prefill_phases::charge(glm_prefill_phases::mla_score, scores);
            ids = select_indices(scores, past + start, total);
            glm_prefill_phases::charge(glm_prefill_phases::mla_radix, ids);
            ++counts.fast_select_calls;
            if (do_verify) {
                const Array ref_ids =
                    stock_select(iq_tile, iw_tile, bank, past + start, count, total);
                if (!mx::array_equal(ids, ref_ids).item<bool>()) {
                    throw std::runtime_error("GLM prefill fast pool selection diverged from stock");
                }
            }
        } else {
            ids = stock_select(iq_tile, iw_tile, bank, past + start, count, total);
            ++counts.stock_select_calls;
        }
        if (multi_tile) {
            // Overlap tile submission while releasing the prior tile's <=32 MiB scores buffer.
            vf::async_eval(ids);
            if (prev_ids) {
                mx::eval(*prev_ids);
            }
            prev_ids = ids;
        }
        id_parts.push_back(std::move(ids));
        ++counts.tiles;
    }
    if (prev_ids) {
        mx::eval(*prev_ids);
    }
    Array all_ids =
        id_parts.size() == 1 ? std::move(id_parts.front()) : mx::concatenate(std::move(id_parts), 0);
    auto out = sdpa(q, latent, all_ids, head_major);
    glm_prefill_phases::charge(glm_prefill_phases::mla_sdpa, out);
    if (do_verify) {
        for (int start = 0; start < rows; start += 8) {
            const int end = std::min(rows, start + 8);
            auto q_slice = head_major ? mx::slice(q, {0, start, 0}, {heads, end, width})
                                      : mx::slice(q, {start, 0, 0}, {end, heads, width});
            auto out_slice = head_major ? mx::slice(out, {0, start, 0}, {heads, end, width})
                                        : mx::slice(out, {start, 0, 0}, {end, heads, width});
            auto id_slice = mx::slice(all_ids, {start, 0}, {end, all_ids.shape(1)});
            auto expected = fp32_reference_sdpa(q_slice, latent, id_slice, head_major);
            auto actual = mx::astype(out_slice, mx::float32);
            auto excess = mx::max(mx::abs(actual - expected) -
                                  (verify_abs + verify_rel * mx::abs(expected)));
            auto q_rm = head_major ? mx::transpose(q_slice, {1, 0, 2}) : q_slice;
            auto stock_out = glm_mla_decode_sdpa::stock(q_rm, latent, id_slice);
            if (head_major) {
                stock_out = mx::transpose(stock_out, {1, 0, 2});
            }
            auto stock_diff = mx::max(mx::abs(actual - mx::astype(stock_out, mx::float32)));
            mx::eval(excess, stock_diff);
            const float versus_stock = stock_diff.item<float>();
            counts.max_abs_diff = std::max(counts.max_abs_diff, versus_stock);
            ++counts.verified;
            const float over = excess.item<float>();
            if (!std::isfinite(over) || over > 0.0f) {
                throw std::runtime_error("GLM prefill sparse SDPA exceeds FP32 reference bound by " +
                                         std::to_string(over));
            }
        }
    }
    ++counts.calls;
    counts.rows += static_cast<uint64_t>(rows);
    return out;
}

} // namespace vf::glm_mla_prefill
