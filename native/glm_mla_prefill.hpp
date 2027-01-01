#pragma once

// GLM-5.3 sparse MLA prefill: gather-free 1-pass FP32 attention and 2D tiled
// BF16 pool scoring on Metal.
//
// Switches:
//   VESPERFORGE_GLM_PREFILL_SPARSE_SDPA=0   stock take + SDPA prefill path (A/B)
//   VESPERFORGE_GLM_PREFILL_FAST_SELECT=0   stock FP32 pool scoring + argpartition (A/B)
//   VESPERFORGE_GLM_INDEXER_NAX=0           disable Metal 4 NAX BF16 pool scoring + rescoring (A/B)
//   VESPERFORGE_GLM_VERIFY_PREFILL_SPARSE=1 runtime FP32 reference and 0-ULP check

#include "glm_mla_decode_sdpa.hpp"
#include "glm_prefill_phases.hpp"
#include "metal_kernel.hpp"
#include "row_contiguous.hpp"
#include "stream_sync.hpp"
#include <mlx/config.h>
#include <mlx/mlx.h>
#include <mlx/primitives.h>

#include <array>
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
#include <tuple>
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
    uint64_t nax_select_calls = 0;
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

inline bool nax_indexer_enabled() {
    return mx::default_device() == mx::Device::gpu &&
           mx::metal::is_nax_available() &&
           glm_mla_decode_sdpa::env_switch("VESPERFORGE_GLM_INDEXER_NAX", true);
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

inline constexpr const char* nax_pool_select_header = R"metal(
#include <metal_simdgroup_matrix>
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

inline uint glm_f32_to_desc_key(float score) {
    if (isnan(score)) return 0xFFFFFFFFu;
    if (score == 0.0f) score = 0.0f;
    const uint bits = as_type<uint>(score);
    const uint ord = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return ~ord;
}

inline float glm_desc_key_to_f32(uint key) {
    const uint ord = ~key;
    const uint bits = (ord & 0x80000000u) ? (ord ^ 0x80000000u) : ~ord;
    return as_type<float>(bits);
}

inline uint glm_bf16_desc_key(bfloat16_t value) {
    const ushort bits = as_type<ushort>(value);
    if ((bits & 0x7fffu) == 0u) return 0x7fffu;
    if (isnan(float(value))) return 0xffffu;
    const uint ord = (bits & 0x8000u) ? ((~uint(bits)) & 0xffffu) : (uint(bits) | 0x8000u);
    return (~ord) & 0xffffu;
}

inline bool glm_bf16_norm_unsafe(float x) {
    const float ax = fabs(x);
    return (!isfinite(x)) || (ax > 0.0f && ax < 0x1.0p-62f) || (ax > 0x1.0p60f);
}

constant uint kGlmZeroBin = 1963u;
constant uint kGlmNegInfBin = 2028u;

inline uint glm_hi_bin(uint key) {
    if (key < 0x39000000u) {
        return key >> 23;
    }
    if (key < 0x47000000u) {
        return 114u + ((key - 0x39000000u) >> 17);
    }
    if (key < 0x7FFFFFFFu) {
        return 1906u + ((key - 0x47000000u) >> 24);
    }
    if (key == 0x7FFFFFFFu) {
        return kGlmZeroBin;
    }
    if (key < 0xFF800000u) {
        return 1964u + ((key - 0x80000000u) >> 25);
    }
    if (key == 0xFF800000u) {
        return kGlmNegInfBin;
    }
    return 2029u;
}

inline void glm_hi_bin_range(uint bin, thread uint& lo, thread uint& hi) {
    if (bin < 114u) {
        lo = bin << 23;
        hi = lo | 0x7FFFFFu;
        return;
    }
    if (bin < 1906u) {
        lo = 0x39000000u + ((bin - 114u) << 17);
        hi = lo | 0x1FFFFu;
        return;
    }
    if (bin < kGlmZeroBin) {
        lo = 0x47000000u + ((bin - 1906u) << 24);
        hi = (bin == 1962u) ? 0x7FFFFFFEu : (lo | 0xFFFFFFu);
        return;
    }
    if (bin == kGlmZeroBin) {
        lo = 0x7FFFFFFFu;
        hi = 0x7FFFFFFFu;
        return;
    }
    if (bin < kGlmNegInfBin) {
        lo = 0x80000000u + ((bin - 1964u) << 25);
        hi = (bin == 2027u) ? 0xFF7FFFFFu : (lo | 0x1FFFFFFu);
        return;
    }
    if (bin == kGlmNegInfBin) {
        lo = 0xFF800000u;
        hi = 0xFF800000u;
        return;
    }
    lo = 0xFF800001u;
    hi = 0xFFFFFFFFu;
}

inline ushort4 glm_load_u16x4(const device ushort* p) {
    return ushort4(*(const device packed_ushort4*)p);
}

inline void glm_bitonic_sort_atomic(
    threadgroup atomic_uint* buf, uint n, uint tid, uint threads) {
    for (uint k = 2u; k <= n; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            for (uint i = tid; i < n; i += threads) {
                const uint ixj = i ^ j;
                if (ixj > i) {
                    const uint a = atomic_load_explicit(&buf[i], memory_order_relaxed);
                    const uint b = atomic_load_explicit(&buf[ixj], memory_order_relaxed);
                    const bool asc = (i & k) == 0u;
                    if ((asc && a > b) || (!asc && a < b)) {
                        atomic_store_explicit(&buf[i], b, memory_order_relaxed);
                        atomic_store_explicit(&buf[ixj], a, memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Exact 0-ULP 8-pool scorer matching pool_scores_source using simdgroup_matrix<float, 8, 8>
// and the exact 5-level pairwise binary tree head reduction.
inline void glm_exact_score_8pools_sg(
    const threadgroup bfloat16_t* q_sram,
    const threadgroup float* w_sram,
    const device bfloat16_t* bank,
    const uint p_ids[8],
    uint n_valid,
    uint pools,
    uint lane,
    thread ushort& key0,
    thread ushort& key1) {
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    const uint fragment_row = ((lane >> 2) & 4u) + ((lane >> 1) & 3u);
    const uint fragment_col = (((lane >> 2) & 2u) | (lane & 1u)) * 2u;
    const uint p0 = (fragment_col < n_valid) ? p_ids[fragment_col] : pools;
    const uint p1 = (fragment_col + 1u < n_valid) ? p_ids[fragment_col + 1u] : pools;

    simdgroup_matrix<float, 8, 8> keys[16];
    #pragma unroll
    for (int tile = 0; tile < 16; ++tile) {
        const uint dim = uint(tile * 8) + fragment_row;
        const float k0 = (p0 < pools) ? float(bank[size_t(p0) * 128ul + dim]) : 0.0f;
        const float k1 = (p1 < pools) ? float(bank[size_t(p1) * 128ul + dim]) : 0.0f;
        reinterpret_cast<thread float2&>(keys[tile].thread_elements()) = float2(k0, k1);
    }

    float2 blk_sum[4];
    #pragma unroll
    for (int h_blk = 0; h_blk < 4; ++h_blk) {
        const uint h = uint(h_blk * 8) + fragment_row;
        simdgroup_matrix<float, 8, 8> acc(0.0f);
        const threadgroup bfloat16_t* q_row = q_sram + h * 128u + fragment_col;
        #pragma unroll
        for (int tile = 0; tile < 16; ++tile) {
            const float2 qv = float2(float(q_row[tile * 8]), float(q_row[tile * 8 + 1]));
            simdgroup_matrix<float, 8, 8> qm;
            reinterpret_cast<thread float2&>(qm.thread_elements()) = qv;
            simdgroup_multiply_accumulate(acc, qm, keys[tile], acc);
        }
        const float w = w_sram[h];
        const float2 d = reinterpret_cast<thread float2&>(acc.thread_elements());
        const float pos0 = isnan(d.x) ? d.x : max(d.x, 0.0f);
        const float pos1 = isnan(d.y) ? d.y : max(d.y, 0.0f);
        float2 v = float2(pos0 * w, pos1 * w);
        const float2 p_l0 = simd_shuffle_xor(v, 2u);
        v = ((fragment_row & 1u) == 0u) ? (v + p_l0) : (p_l0 + v);
        const float2 p_l1 = simd_shuffle_xor(v, 4u);
        v = ((fragment_row & 2u) == 0u) ? (v + p_l1) : (p_l1 + v);
        const float2 p_l2 = simd_shuffle_xor(v, 16u);
        v = ((fragment_row & 4u) == 0u) ? (v + p_l2) : (p_l2 + v);
        blk_sum[h_blk] = v;
    }
    const float2 total = (blk_sum[0] + blk_sum[1]) + (blk_sum[2] + blk_sum[3]);
    key0 = ushort(glm_bf16_desc_key(bfloat16_t(total.x)));
    key1 = ushort(glm_bf16_desc_key(bfloat16_t(total.y)));
}
)metal";

inline constexpr const char* nax_pool_scores_source = R"metal(
    constexpr int D = 128;
    constexpr int H = 32;
    constexpr int KPAD = 136;
    const int rows = dims[0];
    const int pools = dims[1];
    const int max_vis = dims[2];
    const int past = dims[3];
    #if __METAL_VERSION__ >= 400
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int sm0 = int(threadgroup_position_in_grid.x) * 64;
    const int sn0 = int(threadgroup_position_in_grid.y) * 64;
    if (sm0 >= rows || sn0 >= max_vis) return;

    const int q_end = min(sm0 + 64, rows);
    const int end_last = past + q_end;
    const int group_max_vis = min(end_last >= 4 ? (end_last / 4) : 0, max_vis);
    if (sn0 >= group_max_vis) return;

    threadgroup bfloat k_shared[64 * KPAD];
    threadgroup float w_sh[64][33];
    threadgroup float sg_k_max[4];
    threadgroup uint sg_k_lossy[4];
    static_assert(
        sizeof(k_shared) + sizeof(w_sh) + sizeof(sg_k_max) + sizeof(sg_k_lossy) <= 32u * 1024u,
        "NAX pool scores exceeds 32 KiB threadgroup memory");

    float local_max_k_l2_sq = 0.0f;
    uint local_lossy = 0u;
    for (uint idx = tid; idx < 64u * 32u; idx += 128u) {
        const uint lp = idx >> 5;
        const uint c4 = idx & 31u;
        const uint kd = c4 * 4u;
        const int gp = sn0 + int(lp);
        vec<bfloat, 4> v = vec<bfloat, 4>(bfloat(0.0f));
        float k_part = 0.0f;
        if (gp >= 0 && gp < group_max_vis && gp < pools) {
            const bfloat4 bv = bfloat4(*(const device packed_bfloat4*)(bank + size_t(gp) * D + kd));
            v = vec<bfloat, 4>(bv.x, bv.y, bv.z, bv.w);
            const float4 fv = float4(bv);
            if (glm_bf16_norm_unsafe(fv.x) || glm_bf16_norm_unsafe(fv.y) ||
                glm_bf16_norm_unsafe(fv.z) || glm_bf16_norm_unsafe(fv.w)) {
                local_lossy = 1u;
            }
            k_part = ((fv.x * fv.x + fv.y * fv.y) + fv.z * fv.z) + fv.w * fv.w;
        }
        *(threadgroup vec<bfloat, 4>*)(&k_shared[lp * KPAD + kd]) = v;
        const float k_l2_sq = simd_sum(k_part);
        if (lane == 0u) {
            if (!isfinite(k_l2_sq)) {
                local_lossy = 1u;
            } else {
                local_max_k_l2_sq = max(local_max_k_l2_sq, k_l2_sq);
            }
        }
    }
    const uint sg_lossy = simd_any(local_lossy != 0u) ? 1u : 0u;
    if (lane == 0u) {
        sg_k_max[sg] = local_max_k_l2_sq;
        sg_k_lossy[sg] = sg_lossy;
    }

    for (uint i = tid; i < 64u * 32u; i += 128u) {
        const uint r_idx = i >> 5;
        const uint h_idx = i & 31u;
        const int r = sm0 + int(r_idx);
        w_sh[r_idx][h_idx] = (r < rows) ? float(weights[size_t(r) * 32ul + h_idx]) : 0.0f;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const float tg_max_k_l2_sq = max(
            max(sg_k_max[0], sg_k_max[1]), max(sg_k_max[2], sg_k_max[3]));
        const uint tg_lossy = sg_k_lossy[0] | sg_k_lossy[1] | sg_k_lossy[2] | sg_k_lossy[3];
        if (tg_max_k_l2_sq > 0.0f) {
            atomic_fetch_max_explicit(
                (device atomic_uint*)(&k_stats[0]), as_type<uint>(tg_max_k_l2_sq), memory_order_relaxed);
        }
        if (tg_lossy != 0u) {
            atomic_fetch_or_explicit(
                (device atomic_uint*)(&k_stats[1]), 1u, memory_order_relaxed);
        }
    }

    const int sm = sm0 + int(sg / 2u) * 32;
    const int sn = sn0 + int(sg % 2u) * 32;
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);

    float acc[2][16] = {{0.0f}, {0.0f}};
    int qrow[2][2];
    int lrow[2][2];
    for (short tm = 0; tm < 2; ++tm) {
        for (short i = 0; i < 2; ++i) {
            const int g = sm + tm * 16 + fm + i * 8;
            qrow[tm][i] = min(g, rows - 1);
            lrow[tm][i] = (g < rows) ? (g - sm0) : (rows - 1 - sm0);
        }
    }

    if (sm < rows && sn < group_max_vis) {
        constexpr auto desc = matmul2d_descriptor(
            16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> op;
        const threadgroup bfloat* kb[2][2];
        const int kl = int(sg % 2u) * 32;
        for (short tn = 0; tn < 2; ++tn) {
            for (short i = 0; i < 2; ++i) {
                kb[tn][i] = &k_shared[(kl + tn * 16 + fm + i * 8) * KPAD + fn];
            }
        }
        const int qs = H * D;
        for (int h = 0; h < H; ++h) {
            auto a0 = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
            auto a1 = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
            auto bt = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
            auto c0 = op.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(a0)>,
                metal::remove_addrspace_t<decltype(bt)>, float>();
            auto c1 = op.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(a0)>,
                metal::remove_addrspace_t<decltype(bt)>, float>();
            for (short e = 0; e < 16; ++e) {
                c0[e] = 0.0f;
                c1[e] = 0.0f;
            }
            const device bfloat* p[4] = {
                query + size_t(qrow[0][0]) * qs + h * D + fn,
                query + size_t(qrow[0][1]) * qs + h * D + fn,
                query + size_t(qrow[1][0]) * qs + h * D + fn,
                query + size_t(qrow[1][1]) * qs + h * D + fn
            };
            for (short kk = 0; kk < D; kk += 16) {
                const bfloat4 v0 = bfloat4(*(const device packed_bfloat4*)(p[0] + kk));
                const bfloat4 v1 = bfloat4(*(const device packed_bfloat4*)(p[1] + kk));
                const bfloat4 v2 = bfloat4(*(const device packed_bfloat4*)(p[2] + kk));
                const bfloat4 v3 = bfloat4(*(const device packed_bfloat4*)(p[3] + kk));
                for (short j = 0; j < 4; ++j) {
                    a0[j] = v0[j];
                    a0[4 + j] = v1[j];
                    a1[j] = v2[j];
                    a1[4 + j] = v3[j];
                }
                for (short tn = 0; tn < 2; ++tn) {
                    for (short i = 0; i < 2; ++i) {
                        const vec<bfloat, 4> vb = *(const threadgroup vec<bfloat, 4>*)(kb[tn][i] + kk);
                        for (short j = 0; j < 4; ++j) {
                            bt[tn * 8 + i * 4 + j] = vb[j];
                        }
                    }
                }
                op.run(a0, bt, c0);
                op.run(a1, bt, c1);
            }
            for (short i = 0; i < 2; ++i) {
                const float w0 = w_sh[lrow[0][i]][h];
                const float w1 = w_sh[lrow[1][i]][h];
                for (short tn = 0; tn < 2; ++tn) {
                    for (short j = 0; j < 4; ++j) {
                        const short e = tn * 8 + i * 4 + j;
                        const float d0 = float(c0[e]);
                        const float d1 = float(c1[e]);
                        acc[0][e] += ((d0 > 0.0f) ? d0 : 0.0f) * w0;
                        acc[1][e] += ((d1 > 0.0f) ? d1 : 0.0f) * w1;
                    }
                }
            }
        }
    }

    for (short tm = 0; tm < 2; ++tm) {
        for (short i = 0; i < 2; ++i) {
            const int s = sm + tm * 16 + fm + i * 8;
            if (s >= rows) continue;
            const int end_s = past + s + 1;
            const int vis_s = min(end_s >= 4 ? (end_s / 4) : 0, max_vis);
            device ushort* row_scores = scores + size_t(s) * size_t(max_vis);
            device atomic_uint* row_hist =
                (device atomic_uint*)(global_hist + size_t(s) * 2048ul);
            uint last_bin = 0xFFFFFFFFu;
            uint run_cnt = 0u;
            for (short tn = 0; tn < 2; ++tn) {
                const int p0 = sn + tn * 16 + fn;
                if (p0 >= vis_s) continue;
                if (p0 + 3 < vis_s) {
                    ushort k16s[4];
                    #pragma unroll
                    for (short j = 0; j < 4; ++j) {
                        const float val = acc[tm][tn * 8 + i * 4 + j];
                        const uint dk = glm_f32_to_desc_key(val);
                        k16s[j] = ushort(dk >> 16);
                        const uint bin = glm_hi_bin(dk);
                        if (bin == last_bin) {
                            ++run_cnt;
                        } else {
                            if (run_cnt > 0u) {
                                atomic_fetch_add_explicit(
                                    &row_hist[last_bin], run_cnt, memory_order_relaxed);
                            }
                            last_bin = bin;
                            run_cnt = 1u;
                        }
                    }
                    *(device packed_ushort4*)(row_scores + p0) =
                        packed_ushort4(k16s[0], k16s[1], k16s[2], k16s[3]);
                } else {
                    for (short j = 0; j < 4; ++j) {
                        const int p = p0 + j;
                        if (p >= vis_s) continue;
                        const float val = acc[tm][tn * 8 + i * 4 + j];
                        const uint dk = glm_f32_to_desc_key(val);
                        row_scores[p] = ushort(dk >> 16);
                        const uint bin = glm_hi_bin(dk);
                        if (bin == last_bin) {
                            ++run_cnt;
                        } else {
                            if (run_cnt > 0u) {
                                atomic_fetch_add_explicit(
                                    &row_hist[last_bin], run_cnt, memory_order_relaxed);
                            }
                            last_bin = bin;
                            run_cnt = 1u;
                        }
                    }
                }
            }
            if (run_cnt > 0u) {
                atomic_fetch_add_explicit(
                    &row_hist[last_bin], run_cnt, memory_order_relaxed);
            }
        }
    }
    #else
    (void)D; (void)H; (void)KPAD; (void)rows; (void)pools; (void)max_vis; (void)past;
    #endif
)metal";

inline constexpr const char* nax_select_exact_source = R"metal(
    const uint r = threadgroup_position_in_grid.x;
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint rows = uint(dims[0]);
    const uint pools = uint(dims[1]);
    const uint max_vis = uint(dims[2]);
    const int past = dims[3];
    const int context = dims[4];
    if (r >= rows) return;

    const int end = past + int(r) + 1;
    const int complete = end >= 4 ? (end / 4) : 0;
    const uint vis = min(uint(complete), max_vis);
    const uint top = min(512u, vis);
    device int* dst = ids + size_t(r) * 2051ul;

    for (uint s = top + tid; s < 512u; s += 256u) {
        dst[s * 4u + 0u] = -1;
        dst[s * 4u + 1u] = -1;
        dst[s * 4u + 2u] = -1;
        dst[s * 4u + 3u] = -1;
    }
    if (tid < 3u) {
        const int tail = complete * 4 + int(tid);
        dst[2048u + tid] = (tail < end && tail < context) ? tail : -1;
    }
    if (top == 0u) return;

    if (vis == top) {
        for (uint p = tid; p < top; p += 256u) {
            for (uint j = 0u; j < 4u; ++j) {
                const int idx = int(p * 4u + j);
                dst[p * 4u + j] = (idx < context) ? idx : -1;
            }
        }
        return;
    }

    const device ushort* row_s = scores + size_t(r) * size_t(max_vis);
    threadgroup bfloat16_t q_sram[32 * 128];
    threadgroup atomic_uint smem[5120];
    threadgroup float w_sram[32];
    threadgroup float sg_norms[32];
    threadgroup uint sg_lossy[32];
    threadgroup uint sg_totals[8];
    threadgroup uint tg_cutoff_bin;
    threadgroup uint tg_strict_tot;
    threadgroup uint tg_bucket_cnt;
    threadgroup uint tg_cut_bin;
    threadgroup uint tg_cut_rem;
    threadgroup uint tg_cut_cnt;
    threadgroup uint tg_scalar;
    threadgroup atomic_uint def_cursor;
    threadgroup atomic_uint band_cursor;
    static_assert(
        sizeof(q_sram) + sizeof(smem) + sizeof(w_sram) + sizeof(sg_norms) +
        sizeof(sg_lossy) + sizeof(sg_totals) + 64u <= 32u * 1024u,
        "NAX exact selector exceeds 32 KiB threadgroup memory");

    // Phase 0: stage query row in SRAM and compute Weyl error bound delta_q.
    for (uint hb = 0u; hb < 4u; ++hb) {
        const uint h = hb * 8u + sg;
        const device bfloat16_t* qp = query + (size_t(r) * 32ul + size_t(h)) * 128ul + lane * 4u;
        const packed_bfloat4 bv = *(const device packed_bfloat4*)qp;
        *(threadgroup packed_bfloat4*)(&q_sram[h * 128u + lane * 4u]) = bv;
        const float4 fv = float4(bv);
        const uint my_lossy = uint(
            glm_bf16_norm_unsafe(fv.x) || glm_bf16_norm_unsafe(fv.y) ||
            glm_bf16_norm_unsafe(fv.z) || glm_bf16_norm_unsafe(fv.w));
        const float q_part = ((fv.x * fv.x + fv.y * fv.y) + fv.z * fv.z) + fv.w * fv.w;
        const float q_l2_sq = simd_sum(q_part);
        uint h_lossy = simd_any(my_lossy != 0u) ? 1u : 0u;
        if (lane == 0u) {
            const float wh = float(weights[size_t(r) * 32ul + h]);
            w_sram[h] = wh;
            if (glm_bf16_norm_unsafe(wh) || !isfinite(q_l2_sq)) {
                h_lossy = 1u;
                sg_norms[h] = 0.0f;
            } else {
                sg_norms[h] = fabs(wh) * sqrt(max(q_l2_sq, 0.0f));
            }
            sg_lossy[h] = h_lossy;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q_w_norm = 0.0f;
    uint lossy_q = 0u;
    #pragma unroll
    for (uint h = 0u; h < 32u; ++h) {
        q_w_norm += sg_norms[h];
        lossy_q |= sg_lossy[h];
    }
    const float k_max_l2_sq = as_type<float>(k_stats[0]);
    const uint lossy_k = k_stats[1];
    const float K_max = sqrt(max(k_max_l2_sq, 0.0f));
    const float max_score_bound = q_w_norm * K_max;
    const float delta_q = (1.0f / 16384.0f) * max_score_bound;
    bool force_fallback =
        (lossy_q != 0u) || (lossy_k != 0u) || !isfinite(k_max_l2_sq) ||
        !isfinite(max_score_bound) || (max_score_bound > 0x1.0p120f) || !isfinite(delta_q);
    const bool inputs_exact_bf16 = !force_fallback;

    uint u16_lo = 0u;
    uint u16_hi = 0xFFFFu;
    if (!force_fallback) {
        if (tid == 0u) {
            tg_cutoff_bin = 2029u;
            tg_strict_tot = 0u;
            tg_bucket_cnt = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const device uint* row_hist = global_hist + size_t(r) * 2048ul;
        uint blk_sum = 0u;
        const uint b0 = tid * 8u;
        uint bin_c[8];
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const uint c = row_hist[b0 + i];
            bin_c[i] = c;
            blk_sum += c;
        }
        const uint sg_sum = simd_sum(blk_sum);
        const uint loc_exc = simd_prefix_exclusive_sum(blk_sum);
        if (lane == 0u) sg_totals[sg] = sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint running = loc_exc;
        for (uint s = 0u; s < sg; ++s) running += sg_totals[s];
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const uint c = bin_c[i];
            if (running < top && top <= running + c) {
                tg_cutoff_bin = b0 + i;
                tg_strict_tot = running;
                tg_bucket_cnt = c;
            }
            running += c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint bin_lo = 0u;
        uint bin_hi = 0u;
        glm_hi_bin_range(tg_cutoff_bin, bin_lo, bin_hi);
        const uint coarse_span = bin_hi - bin_lo;
        const uint vec_end_r = vis & ~3u;
        if (coarse_span > 0u && tg_bucket_cnt > 512u) {
            const uint b16_lo = bin_lo >> 16;
            const uint b16_hi = bin_hi >> 16;
            uint delta_prefix = 0u;
            uint rem = top - tg_strict_tot;
            if (coarse_span <= 0x1FFFFu) {
                uint c0 = 0u;
                for (uint pos = tid * 4u; pos < vec_end_r; pos += 1024u) {
                    const ushort4 v = glm_load_u16x4(row_s + pos);
                    c0 += uint(uint(v.x) == b16_lo);
                    c0 += uint(uint(v.y) == b16_lo);
                    c0 += uint(uint(v.z) == b16_lo);
                    c0 += uint(uint(v.w) == b16_lo);
                }
                if (tid < (vis - vec_end_r)) {
                    c0 += uint(uint(row_s[vec_end_r + tid]) == b16_lo);
                }
                const uint sg_s = simd_sum(c0);
                if (lane == 0u) sg_totals[sg] = sg_s;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    uint tot0 = 0u;
                    for (uint s = 0u; s < 8u; ++s) tot0 += sg_totals[s];
                    tg_scalar = tot0;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (rem > tg_scalar) {
                    delta_prefix = 0x10000u;
                }
            } else {
                atomic_store_explicit(&smem[tid], 0u, memory_order_relaxed);
                atomic_store_explicit(&smem[tid + 256u], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint pos = tid * 4u; pos < vec_end_r; pos += 1024u) {
                    const ushort4 v = glm_load_u16x4(row_s + pos);
                    const uint ks[4] = {uint(v.x), uint(v.y), uint(v.z), uint(v.w)};
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        if (ks[i] >= b16_lo && ks[i] <= b16_hi) {
                            atomic_fetch_add_explicit(&smem[(ks[i] - b16_lo) & 511u], 1u, memory_order_relaxed);
                        }
                    }
                }
                if (tid < (vis - vec_end_r)) {
                    const uint k16 = uint(row_s[vec_end_r + tid]);
                    if (k16 >= b16_lo && k16 <= b16_hi) {
                        atomic_fetch_add_explicit(&smem[(k16 - b16_lo) & 511u], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint c0 = atomic_load_explicit(&smem[tid * 2u], memory_order_relaxed);
                const uint c1 = atomic_load_explicit(&smem[tid * 2u + 1u], memory_order_relaxed);
                const uint ps = c0 + c1;
                const uint sg_s = simd_sum(ps);
                const uint le = simd_prefix_exclusive_sum(ps);
                if (lane == 0u) sg_totals[sg] = sg_s;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint before = le;
                for (uint s = 0u; s < sg; ++s) before += sg_totals[s];
                if (before < rem && rem <= before + c0) {
                    tg_cut_bin = tid * 2u;
                } else if (before + c0 < rem && rem <= before + ps) {
                    tg_cut_bin = tid * 2u + 1u;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                delta_prefix = tg_cut_bin << 16;
            }
            bin_lo = bin_lo + delta_prefix;
            bin_hi = min(bin_hi, bin_lo + 0xFFFFu);
        }

        const float s_hi = glm_desc_key_to_f32(bin_lo);
        const float s_lo = glm_desc_key_to_f32(bin_hi);
        if (!isfinite(s_lo) || !isfinite(s_hi)) {
            force_fallback = true;
        } else {
            const float margin = 2.001f * delta_q + 1e-37f;
            const float B_hi = s_hi + margin;
            const float B_lo = s_lo - margin;
            if (!isfinite(B_hi) || !isfinite(B_lo)) {
                force_fallback = true;
            } else {
                const uint K_lo = glm_f32_to_desc_key(B_hi);
                const uint K_hi = glm_f32_to_desc_key(B_lo);
                const uint raw_lo = K_lo >> 16;
                const uint raw_hi = K_hi >> 16;
                // Expand by 1 BF16 ULP on both sides to cover BF16 rounding ties at the cutoff.
                u16_lo = (raw_lo > 0u) ? (raw_lo - 1u) : 0u;
                u16_hi = (raw_hi < 0xFFFFu) ? (raw_hi + 1u) : 0xFFFFu;
            }
        }
    }

    // Phase 1: single-pass uint16x4 scan partitioning into def_in and cutoff band.
    uint n_def = 0u;
    uint n_band = 0u;
    if (!force_fallback) {
        if (tid == 0u) {
            atomic_store_explicit(&def_cursor, 0u, memory_order_relaxed);
            atomic_store_explicit(&band_cursor, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint vec_end = vis & ~3u;
        for (uint base = sg * 128u; base < vec_end; base += 1024u) {
            const uint pos = base + lane * 4u;
            uint d_pos[4];
            uint d_cnt = 0u;
            uint b_pos[4];
            uint b_cnt = 0u;
            if (pos < vec_end) {
                const ushort4 v = glm_load_u16x4(row_s + pos);
                const ushort vals[4] = {v.x, v.y, v.z, v.w};
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    const uint k16 = uint(vals[i]);
                    if (k16 < u16_lo) {
                        d_pos[d_cnt++] = pos + i;
                    } else if (k16 <= u16_hi) {
                        b_pos[b_cnt++] = pos + i;
                    }
                }
            }
            const uint dw_cnt = simd_sum(d_cnt);
            if (dw_cnt > 0u) {
                const uint d_loc = simd_prefix_exclusive_sum(d_cnt);
                uint d_base = 0u;
                if (lane == 0u) {
                    d_base = atomic_fetch_add_explicit(&def_cursor, dw_cnt, memory_order_relaxed);
                }
                d_base = simd_broadcast_first(d_base);
                for (uint i = 0u; i < d_cnt; ++i) {
                    const uint slot = d_base + d_loc + i;
                    if (slot < 512u) {
                        atomic_store_explicit(&smem[slot], d_pos[i], memory_order_relaxed);
                    }
                }
            }
            const uint bw_cnt = simd_sum(b_cnt);
            if (bw_cnt > 0u) {
                const uint b_loc = simd_prefix_exclusive_sum(b_cnt);
                uint b_base = 0u;
                if (lane == 0u) {
                    b_base = atomic_fetch_add_explicit(&band_cursor, bw_cnt, memory_order_relaxed);
                }
                b_base = simd_broadcast_first(b_base);
                for (uint i = 0u; i < b_cnt; ++i) {
                    const uint slot = b_base + b_loc + i;
                    if (slot < 2048u) {
                        atomic_store_explicit(&smem[512u + slot], b_pos[i], memory_order_relaxed);
                    }
                }
            }
        }
        if (tid < (vis - vec_end)) {
            const uint p = vec_end + tid;
            const uint k16 = uint(row_s[p]);
            if (k16 < u16_lo) {
                const uint slot = atomic_fetch_add_explicit(&def_cursor, 1u, memory_order_relaxed);
                if (slot < 512u) {
                    atomic_store_explicit(&smem[slot], p, memory_order_relaxed);
                }
            } else if (k16 <= u16_hi) {
                const uint slot = atomic_fetch_add_explicit(&band_cursor, 1u, memory_order_relaxed);
                if (slot < 2048u) {
                    atomic_store_explicit(&smem[512u + slot], p, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        n_def = atomic_load_explicit(&def_cursor, memory_order_relaxed);
        n_band = atomic_load_explicit(&band_cursor, memory_order_relaxed);
        if (n_def > top || n_band > 2048u || (n_def + n_band) < top) {
            force_fallback = true;
        }
    }

    if (!force_fallback) {
        const uint need = top - n_def;
        if (need > 0u) {
            // Phase 2: exact FP32 + BF16 rescoring of cutoff band candidates in waves of 64.
            const uint fragment_row = ((lane >> 2) & 4u) + ((lane >> 1) & 3u);
            const uint fragment_col = (((lane >> 2) & 2u) | (lane & 1u)) * 2u;
            for (uint b_base = sg * 8u; b_base < n_band; b_base += 64u) {
                const uint n_valid = min(8u, n_band - b_base);
                uint p_ids[8];
                for (uint i = 0u; i < 8u; ++i) {
                    p_ids[i] = (i < n_valid)
                        ? atomic_load_explicit(&smem[512u + b_base + i], memory_order_relaxed)
                        : pools;
                }
                ushort key0 = 0xFFFFu;
                ushort key1 = 0xFFFFu;
                glm_exact_score_8pools_sg(q_sram, w_sram, bank, p_ids, n_valid, pools, lane, key0, key1);
                if (fragment_row == 0u) {
                    if (fragment_col < n_valid) {
                        atomic_store_explicit(&smem[2560u + b_base + fragment_col], uint(key0), memory_order_relaxed);
                    }
                    if (fragment_col + 1u < n_valid) {
                        atomic_store_explicit(&smem[2560u + b_base + fragment_col + 1u], uint(key1), memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Phase 3: 2-pass 256-bin SRAM radix selection over 16-bit BF16 keys with lower-ID tie-break.
            constexpr uint kHistOff = 4608u;
            uint key_prefix = 0u;
            uint rem = need;
            uint eq_cnt = 0u;
            for (int pass = 0; pass < 2; ++pass) {
                const uint sh = (pass == 0) ? 8u : 0u;
                const uint mask = (pass == 0) ? 0u : 0xFF00u;
                atomic_store_explicit(&smem[kHistOff + tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint idx = tid; idx < n_band; idx += 256u) {
                    const uint k = atomic_load_explicit(&smem[2560u + idx], memory_order_relaxed);
                    if ((k & mask) == key_prefix) {
                        atomic_fetch_add_explicit(&smem[kHistOff + ((k >> sh) & 255u)], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint c_bin = atomic_load_explicit(&smem[kHistOff + tid], memory_order_relaxed);
                const uint sg_s = simd_sum(c_bin);
                const uint le = simd_prefix_exclusive_sum(c_bin);
                if (lane == 0u) sg_totals[sg] = sg_s;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint before = le;
                for (uint s = 0u; s < sg; ++s) before += sg_totals[s];
                if (before < rem && rem <= before + c_bin) {
                    tg_cut_bin = tid;
                    tg_cut_rem = rem - before;
                    tg_cut_cnt = c_bin;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                key_prefix |= (tg_cut_bin << sh);
                rem = tg_cut_rem;
                eq_cnt = tg_cut_cnt;
            }

            const uint cutoff_key = key_prefix;
            const uint take_eq = rem;
            uint max_tie_pos = 0x7FFFFFFFu;
            if (take_eq < eq_cnt) {
                uint pos_prefix = 0u;
                uint pos_rem = take_eq;
                const int start_shift = (vis <= (1u << 18)) ? 9 : ((vis <= (1u << 27)) ? 18 : 27);
                for (int sh = start_shift; sh >= 0; sh -= 9) {
                    const uint pmask = (sh == start_shift) ? 0u : (~0u << uint(sh + 9));
                    atomic_store_explicit(&smem[kHistOff + tid], 0u, memory_order_relaxed);
                    atomic_store_explicit(&smem[kHistOff + tid + 256u], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint idx = tid; idx < n_band; idx += 256u) {
                        if (atomic_load_explicit(&smem[2560u + idx], memory_order_relaxed) == cutoff_key) {
                            const uint p = atomic_load_explicit(&smem[512u + idx], memory_order_relaxed);
                            if ((p & pmask) == pos_prefix) {
                                atomic_fetch_add_explicit(
                                    &smem[kHistOff + ((p >> uint(sh)) & 511u)], 1u, memory_order_relaxed);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const uint c0 = atomic_load_explicit(&smem[kHistOff + tid * 2u], memory_order_relaxed);
                    const uint c1 = atomic_load_explicit(&smem[kHistOff + tid * 2u + 1u], memory_order_relaxed);
                    const uint ps = c0 + c1;
                    const uint sg_s = simd_sum(ps);
                    const uint le = simd_prefix_exclusive_sum(ps);
                    if (lane == 0u) sg_totals[sg] = sg_s;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint before = le;
                    for (uint s = 0u; s < sg; ++s) before += sg_totals[s];
                    if (before < pos_rem && pos_rem <= before + c0) {
                        tg_cut_bin = tid * 2u;
                        tg_cut_rem = pos_rem - before;
                    } else if (before + c0 < pos_rem && pos_rem <= before + ps) {
                        tg_cut_bin = tid * 2u + 1u;
                        tg_cut_rem = pos_rem - (before + c0);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    pos_prefix |= (tg_cut_bin << uint(sh));
                    pos_rem = tg_cut_rem;
                }
                max_tie_pos = pos_prefix;
            }

            uint my_wins[8];
            uint my_cnt = 0u;
            for (uint idx = tid; idx < n_band; idx += 256u) {
                const uint k = atomic_load_explicit(&smem[2560u + idx], memory_order_relaxed);
                const uint p = atomic_load_explicit(&smem[512u + idx], memory_order_relaxed);
                if (k < cutoff_key || (k == cutoff_key && p <= max_tie_pos)) {
                    my_wins[my_cnt++] = p;
                }
            }
            const uint w_sg = simd_sum(my_cnt);
            const uint w_loc = simd_prefix_exclusive_sum(my_cnt);
            if (lane == 0u) sg_totals[sg] = w_sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint w_base = n_def + w_loc;
            for (uint s = 0u; s < sg; ++s) w_base += sg_totals[s];
            for (uint i = 0u; i < my_cnt; ++i) {
                atomic_store_explicit(&smem[w_base + i], my_wins[i], memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        // In-kernel exact fallback: streaming 2-pass 256-bin radix over exact 16-bit BF16 keys
        // using glm_exact_score_8pools_sg, preserving smem[0..n_def) when band_filter applies.
        const bool band_filter =
            inputs_exact_bf16 && (n_def < top) && ((n_def + n_band) >= top) && (u16_lo <= u16_hi);
        const uint out_off = band_filter ? n_def : 0u;
        const uint fb_target = top - out_off;
        const uint fragment_row = ((lane >> 2) & 4u) + ((lane >> 1) & 3u);
        const uint fragment_col = (((lane >> 2) & 2u) | (lane & 1u)) * 2u;
        constexpr uint kFbHist = 512u;
        constexpr uint kFbKeys = 1024u;

        uint key_prefix = 0u;
        uint rem = fb_target;
        for (int pass = 0; pass < 2; ++pass) {
            const uint sh = (pass == 0) ? 8u : 0u;
            const uint mask = (pass == 0) ? 0u : 0xFF00u;
            atomic_store_explicit(&smem[kFbHist + tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint p_base = 0u; p_base < vis; p_base += 64u) {
                const uint sg_p0 = p_base + sg * 8u;
                uint p_ids[8];
                uint n_cands = 0u;
                for (uint i = 0u; i < 8u; ++i) {
                    const uint p = sg_p0 + i;
                    if (p >= vis) break;
                    if (band_filter) {
                        const uint k16 = uint(row_s[p]);
                        if (k16 < u16_lo || k16 > u16_hi) continue;
                    }
                    p_ids[n_cands++] = p;
                }
                if (n_cands > 0u) {
                    ushort key0 = 0xFFFFu;
                    ushort key1 = 0xFFFFu;
                    glm_exact_score_8pools_sg(q_sram, w_sram, bank, p_ids, n_cands, pools, lane, key0, key1);
                    if (fragment_row == 0u) {
                        if (fragment_col < n_cands && ((uint(key0) & mask) == key_prefix)) {
                            atomic_fetch_add_explicit(
                                &smem[kFbHist + ((uint(key0) >> sh) & 255u)], 1u, memory_order_relaxed);
                        }
                        if (fragment_col + 1u < n_cands && ((uint(key1) & mask) == key_prefix)) {
                            atomic_fetch_add_explicit(
                                &smem[kFbHist + ((uint(key1) >> sh) & 255u)], 1u, memory_order_relaxed);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint c_bin = atomic_load_explicit(&smem[kFbHist + tid], memory_order_relaxed);
            const uint sg_s = simd_sum(c_bin);
            const uint le = simd_prefix_exclusive_sum(c_bin);
            if (lane == 0u) sg_totals[sg] = sg_s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint before = le;
            for (uint s = 0u; s < sg; ++s) before += sg_totals[s];
            if (before < rem && rem <= before + c_bin) {
                tg_cut_bin = tid;
                tg_cut_rem = rem - before;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            key_prefix |= (tg_cut_bin << sh);
            rem = tg_cut_rem;
        }

        const uint cutoff_key = key_prefix;
        const uint take_eq = rem;
        uint eq_seen = 0u;
        uint out_cursor = out_off;
        for (uint p_base = 0u; p_base < vis && out_cursor < top; p_base += 64u) {
            const uint chunk_n = min(64u, vis - p_base);
            if (tid < 64u) {
                atomic_store_explicit(&smem[kFbKeys + tid], 0x10000u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint sg_p0 = p_base + sg * 8u;
            uint p_ids[8];
            uint n_cands = 0u;
            for (uint i = 0u; i < 8u; ++i) {
                const uint p = sg_p0 + i;
                if (p >= vis) break;
                if (band_filter) {
                    const uint k16 = uint(row_s[p]);
                    if (k16 < u16_lo || k16 > u16_hi) continue;
                }
                p_ids[n_cands++] = p;
            }
            if (n_cands > 0u) {
                ushort key0 = 0xFFFFu;
                ushort key1 = 0xFFFFu;
                glm_exact_score_8pools_sg(q_sram, w_sram, bank, p_ids, n_cands, pools, lane, key0, key1);
                if (fragment_row == 0u) {
                    if (fragment_col < n_cands) {
                        atomic_store_explicit(
                            &smem[kFbKeys + (p_ids[fragment_col] - p_base)], uint(key0), memory_order_relaxed);
                    }
                    if (fragment_col + 1u < n_cands) {
                        atomic_store_explicit(
                            &smem[kFbKeys + (p_ids[fragment_col + 1u] - p_base)], uint(key1), memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint k = (tid < chunk_n)
                ? atomic_load_explicit(&smem[kFbKeys + tid], memory_order_relaxed)
                : 0x10000u;
            const uint is_eq = uint(k == cutoff_key);
            const uint eq_sg = simd_sum(is_eq);
            const uint eq_loc = simd_prefix_exclusive_sum(is_eq);
            if (lane == 0u && sg < 2u) sg_totals[sg] = eq_sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint eq_rank = eq_seen + eq_loc + ((sg == 1u) ? sg_totals[0] : 0u);
            const uint ch_eq_tot = sg_totals[0] + sg_totals[1];
            const uint is_win = uint((k < cutoff_key) || (is_eq != 0u && eq_rank < take_eq));
            const uint w_sg = simd_sum(is_win);
            const uint w_loc = simd_prefix_exclusive_sum(is_win);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u && sg < 2u) sg_totals[sg] = w_sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint w_rank = out_cursor + w_loc + ((sg == 1u) ? sg_totals[0] : 0u);
            const uint ch_w_tot = sg_totals[0] + sg_totals[1];
            if (is_win != 0u && w_rank < top) {
                atomic_store_explicit(&smem[w_rank], p_base + tid, memory_order_relaxed);
            }
            eq_seen += ch_eq_tot;
            out_cursor += ch_w_tot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    glm_bitonic_sort_atomic(smem, 512u, tid, 256u);

    for (uint s = tid; s < 512u; s += 256u) {
        const uint p = atomic_load_explicit(&smem[s], memory_order_relaxed);
        for (uint j = 0u; j < 4u; ++j) {
            const int idx = int(p * 4u + j);
            dst[s * 4u + j] = (idx < context) ? idx : -1;
        }
    }
)metal";

inline std::tuple<Array, Array, Array> nax_pool_scores_and_hist(
    const Array& q, const Array& weights, const Array& bank, int past) {
    if (mx::default_device() != mx::Device::gpu || !mx::metal::is_nax_available() ||
        q.dtype() != mx::bfloat16 || weights.dtype() != mx::bfloat16 ||
        bank.dtype() != mx::bfloat16 ||
        q.ndim() != 3 || q.shape(0) < 1 || q.shape(1) != index_heads || q.shape(2) != index_dim ||
        weights.ndim() != 2 || weights.shape(0) != q.shape(0) || weights.shape(1) != index_heads ||
        bank.ndim() != 2 || bank.shape(0) < 1 || bank.shape(1) != index_dim) {
        throw std::invalid_argument("GLM NAX pool scores require GPU NAX BF16 query, weights and bank");
    }
    static const auto kernel = vf::metal_kernel(
        "vf_glm_prefill_pool_scores_nax",
        {"query", "weights", "bank", "dims"},
        {"scores", "global_hist", "k_stats"},
        nax_pool_scores_source, nax_pool_select_header, true);
    const int rows = q.shape(0);
    const int pools = bank.shape(0);
    const int end_last = past + rows;
    const int max_vis = std::max(1, std::min(end_last >= 4 ? (end_last / 4) : 0, pools));
    const std::array<int32_t, 4> dims_host = {rows, pools, max_vis, past};
    Array dims(dims_host.data(), {4}, mx::int32);
    auto outs = kernel(
        {q, weights, bank, dims},
        {{rows, max_vis}, {rows, 2048}, {2}},
        {mx::uint16, mx::uint32, mx::uint32},
        {((rows + 63) / 64) * 128, (max_vis + 63) / 64, 1},
        {128, 1, 1},
        {}, 0.0f, false, {});
    return {std::move(outs[0]), std::move(outs[1]), std::move(outs[2])};
}

inline Array nax_select_indices(const Array& q, const Array& weights, const Array& bank,
                                int past, int context) {
    if (mx::default_device() != mx::Device::gpu || !mx::metal::is_nax_available() ||
        q.dtype() != mx::bfloat16 || weights.dtype() != mx::bfloat16 ||
        bank.dtype() != mx::bfloat16 ||
        q.ndim() != 3 || q.shape(0) < 1 || q.shape(1) != index_heads || q.shape(2) != index_dim ||
        weights.ndim() != 2 || weights.shape(0) != q.shape(0) || weights.shape(1) != index_heads ||
        bank.ndim() != 2 || bank.shape(0) < 1 || bank.shape(1) != index_dim) {
        throw std::invalid_argument("GLM NAX pool selection requires GPU NAX BF16 query, weights and bank");
    }
    static const auto select_kernel = vf::metal_kernel(
        "vf_glm_prefill_select_exact_nax",
        {"scores", "global_hist", "query", "weights", "bank", "k_stats", "dims"},
        {"ids"},
        nax_select_exact_source, nax_pool_select_header, true);
    const int rows = q.shape(0);
    const int pools = bank.shape(0);
    const int end_last = past + rows;
    const int max_vis = std::min(end_last >= 4 ? (end_last / 4) : 0, pools);
    Array scores_u16 = mx::zeros({rows, std::max(1, max_vis)}, mx::uint16);
    Array global_hist = mx::zeros({rows, 2048}, mx::uint32);
    Array k_stats = mx::zeros({2}, mx::uint32);
    if (max_vis > pool_budget) {
        auto [sc, gh, ks] = nax_pool_scores_and_hist(q, weights, bank, past);
        scores_u16 = std::move(sc);
        global_hist = std::move(gh);
        k_stats = std::move(ks);
        glm_prefill_phases::charge(glm_prefill_phases::mla_score, scores_u16);
    }
    const std::array<int32_t, 5> dims_host = {rows, pools, std::max(1, max_vis), past, context};
    Array dims(dims_host.data(), {5}, mx::int32);
    ++counts.nax_select_calls;
    return select_kernel(
        {scores_u16, global_hist, q, weights, bank, k_stats, dims},
        {{rows, pool_budget * 4 + 3}},
        {mx::int32},
        {rows * 256, 1, 1},
        {256, 1, 1},
        {}, std::nullopt, false, {})[0];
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
            bool scores_ok =
                mx::array_equal(mx::view(got_bf16, mx::uint16), mx::view(stock_s, mx::uint16))
                    .item<bool>() &&
                mx::array_equal(mx::view(got_fp32, mx::uint16), mx::view(stock_s, mx::uint16))
                    .item<bool>();
            if (scores_ok && mx::metal::is_nax_available()) {
                constexpr int probe_ctx = p * 4;
                constexpr int probe_past = probe_ctx - r;
                auto nax_ids = nax_select_indices(iq, iw, bank_bf16, probe_past, probe_ctx);
                auto end = mx::arange(probe_past + 1, probe_past + r + 1, mx::int32);
                auto complete = mx::floor_divide(end, Array(4));
                auto visible = mx::arange(p, mx::int32) < mx::expand_dims(complete, 1);
                auto masked = mx::where(
                    visible, stock_s,
                    Array(-std::numeric_limits<float>::infinity(), mx::bfloat16));
                auto chosen = mx::slice(
                    mx::argpartition(-masked, pool_budget - 1, -1), {0, 0}, {r, pool_budget});
                auto valid = mx::take_along_axis(visible, chosen, 1);
                chosen = mx::sort(mx::where(valid, mx::astype(chosen, mx::int32), Array(p)), 1);
                auto ref_ids = mx::expand_dims(chosen, -1) * 4 + mx::arange(4, mx::int32);
                ref_ids = mx::where(
                    (ref_ids < probe_ctx) & mx::expand_dims(chosen < p, -1), ref_ids, Array(-1));
                ref_ids = mx::reshape(ref_ids, {r, pool_budget * 4});
                auto tail = mx::expand_dims(complete * 4, 1) + mx::arange(3, mx::int32);
                tail = mx::where(tail < mx::expand_dims(end, 1), tail, Array(-1));
                ref_ids = mx::concatenate({ref_ids, tail}, -1);
                scores_ok = mx::array_equal(nax_ids, ref_ids).item<bool>();
            }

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
    const bool use_nax_select =
        use_fast_select && nax_indexer_enabled() && bank.dtype() == mx::bfloat16;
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
            if (use_nax_select) {
                ids = nax_select_indices(iq_tile, iw_tile, bank, past + start, total);
                glm_prefill_phases::charge(glm_prefill_phases::mla_radix, ids);
            } else {
                auto scores = pool_scores(iq_tile, iw_tile, bank);
                glm_prefill_phases::charge(glm_prefill_phases::mla_score, scores);
                ids = select_indices(scores, past + start, total);
                glm_prefill_phases::charge(glm_prefill_phases::mla_radix, ids);
            }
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
