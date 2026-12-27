#pragma once

// GLM-5.3 sparse MLA decode attention without the gathered K/V copy.
//
// Stock path (glm53.hpp attend_sparse): mx::take(latent, ids) materialises
// [count, L_sel, 512] BF16 (L_sel = 2,051: 2.0 MiB per row and layer), then
// MLX 0.32.5 scaled_dot_product_attention runs D = V = 512, GQA 64 with TK = 4
// prefetch, which spills registers (ml-explore/mlx #4941 moves D = 512 to TK = 2).
//
// This path reads the selected latent rows in place through `ids`. One latent
// row is both key and value, so each lane loads its 16 BF16 values once and
// reuses them for the score and the value update. Two passes, as MLX's
// sdpa_vector_2pass and oMLX's indexed QSA decode:
//   1. partials: one simdgroup per (row, head, block). Keys are strided over
//      BLOCKS blocks (key slot = block + n * BLOCKS), TK = 2 keys per loop
//      iteration sharing one max/rescale step. Each lane holds 16 FP32 query
//      values, 16 FP32 accumulators and 2 x 16 BF16 keys (no spill; 2 or more
//      heads per simdgroup spilled and ran 1.1-12x slower). Writes unnormalised
//      FP32 partials and the block's (sum_exp, max).
//   2. reduce: one 1,024-thread threadgroup per (row, head) merges the BLOCKS
//      online-softmax partials and writes BF16 [count, 64, 512].
//
// Switches:
//   VESPERFORGE_GLM_MLA_DECODE_SDPA=0         stock take + SDPA (A/B ablation);
//                                             1 forces it on, unset/auto: see enabled()
//   VESPERFORGE_GLM_BATCH_MLA_DECODE_SDPA=0   per-lane decode SDPA instead of batched
//                                             multi-lane kernel (A/B ablation)
//   VESPERFORGE_GLM_MLA_DECODE_FAST=0         original 8B direct-load partials and
//                                             1024-thread single reduce (A/B ablation)
//   VESPERFORGE_GLM_VERIFY_MLA_DECODE_SDPA=1  check against an FP32 reference and
//                                             record max |ours - stock| in counts

#include "metal_kernel.hpp"
#include <mlx/mlx.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace vf::glm_mla_decode_sdpa {
namespace mx = mlx::core;
using Array = mx::array;

inline constexpr int heads = 64;
inline constexpr int width = 512;  // D = V = kv_lora_rank
// Multiple of 32 (reduce simdgroups). M5 Max, 2,051 keys, MLX 0.32.5 stock take + SDPA
// 88.5 / 219.0 / 413.7 us at count 1 / 2 / 4: 32 blocks 65.1 / 124.1 / 225.8 us,
// 64 blocks 75.0 / 135.8 / 250.2 us, 128 blocks 97.3 / 171.6 / 330.0 us.
inline constexpr int blocks = 32;
inline constexpr float scale = 0.0625f;  // also baked into partials_source
// Verify bound against the FP32 reference: the brief's 2e-3 absolute term plus one BF16
// rounding step of the reference value (BF16 output ulp exceeds 2e-3 once |x| >= 0.5).
inline constexpr float verify_abs = 2e-3f;
inline constexpr float verify_rel = 1.0f / 128.0f;

struct Counts {
    uint64_t calls = 0;
    uint64_t rows = 0;
    uint64_t stock_calls = 0;
    uint64_t verified = 0;
    float max_abs_diff = 0.0f;  // largest |ours - stock take + SDPA| seen while verifying
    uint64_t batch_calls = 0;
    uint64_t batch_rows = 0;
    uint64_t batch_stock_calls = 0;
};
inline thread_local Counts counts;

inline bool env_switch(const char* name, bool fallback) {
    const auto* value = std::getenv(name);
    if (!value) {
        return fallback;
    }
    const std::string_view setting(value);
    return setting == "1" ? true : setting == "0" ? false : fallback;
}

// VESPERFORGE_GLM_MLA_DECODE_SDPA: "1" every row count, "0" never, unset or "auto"
// from auto_min_rows rows. The batched GLM decode attends one lane at a time, so its
// W = 4 lanes also arrive here with count == 1.
inline constexpr int auto_min_rows = 1;

inline bool enabled(int count) {
    const auto* value = std::getenv("VESPERFORGE_GLM_MLA_DECODE_SDPA");
    const std::string_view setting = value ? value : "auto";
    if (setting == "1") {
        return true;
    }
    if (setting == "0") {
        return false;
    }
    return count >= auto_min_rows;
}
inline bool batch_enabled(int count) {
    return enabled(count) && env_switch("VESPERFORGE_GLM_BATCH_MLA_DECODE_SDPA", true);
}
inline bool fast_enabled() {
    return env_switch("VESPERFORGE_GLM_MLA_DECODE_FAST", true);
}
inline bool verify() { return env_switch("VESPERFORGE_GLM_VERIFY_MLA_DECODE_SDPA", false); }

inline bool supports(const Array& q, const Array& latent, const Array& ids) {
    return mx::default_device() == mx::Device::gpu && q.dtype() == mx::bfloat16 &&
        q.ndim() == 3 && q.shape(0) >= 1 && q.shape(1) == heads && q.shape(2) == width &&
        q.size() >= 8 &&
        latent.dtype() == q.dtype() && latent.ndim() == 2 && latent.shape(0) >= 1 &&
        latent.shape(1) == width && latent.size() >= 8 &&
        ids.dtype() == mx::int32 && ids.ndim() == 2 &&
        ids.shape(0) == q.shape(0) && ids.shape(1) >= 1;
}

inline bool supports_batch(const Array& q, std::span<const Array* const> latents,
                           const Array& ids, int rows_per_lane) {
    const size_t lanes = latents.size();
    if (mx::default_device() != mx::Device::gpu || lanes < 2 || lanes > 4 || rows_per_lane < 1 ||
        q.dtype() != mx::bfloat16 || q.ndim() != 3 ||
        q.shape(0) != static_cast<int>(lanes) * rows_per_lane ||
        q.shape(1) != heads || q.shape(2) != width || q.size() < 8 ||
        ids.dtype() != mx::int32 || ids.ndim() != 2 ||
        ids.shape(0) != q.shape(0) || ids.shape(1) < 1) {
        return false;
    }
    for (size_t l = 0; l < lanes; ++l) {
        const Array* latent = latents[l];
        if (!latent || latent->dtype() != q.dtype() || latent->ndim() != 2 ||
            latent->shape(0) < 1 || latent->shape(1) != width || latent->size() < 8) {
            return false;
        }
    }
    return true;
}

// The original path, kept bit-for-bit as the fallback and the verifier.
inline Array stock(const Array& q, const Array& latent, const Array& ids) {
    const int count = q.shape(0);
    auto valid = ids >= 0;
    auto safe = mx::maximum(ids, Array(0));
    auto kv = mx::expand_dims(mx::take(latent, safe, 0), 1);
    auto mask = mx::reshape(valid, {count, 1, 1, ids.shape(1)});
    auto attn = mx::fast::scaled_dot_product_attention(
        mx::expand_dims(q, 2), kv, kv, scale, -1, "", mask);
    return mx::squeeze(attn, 2);
}

inline constexpr auto packed_traits_header = R"metal(
    template <typename U> struct PackedTraits;
    template <> struct PackedTraits<bfloat16_t> { using v4 = packed_bfloat4; };
    template <> struct PackedTraits<half> { using v4 = packed_half4; };
    template <> struct PackedTraits<float> { using v4 = packed_float4; };
)metal";

inline constexpr auto partials_source = R"metal(
    #pragma clang fp reassociate(off)
    using PT4 = typename PackedTraits<T>::v4;
    constexpr int D = 512;
    constexpr int EPT = D / 32;
    const int row = int(threadgroup_position_in_grid.x);
    const int head = int(thread_position_in_grid.y);
    const int block = int(thread_position_in_grid.z);
    const int col = int(thread_index_in_simdgroup) * EPT;
    const int keys = int(ids_shape[1]);
    const int total = int(latent_shape[0]);
    const auto* row_ids = ids + size_t(row) * size_t(keys);

    float q[EPT];
    const device T* qp = queries + (size_t(row) * 64 + size_t(head)) * D + col;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const PT4 qv = *(const device PT4*)(qp + g * 4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            q[g * 4 + i] = 0.0625f * float(qv[i]);
        }
    }
    float o[EPT] = {0};
    float max_score = Limits<float>::finite_min;
    float sum_exp = 0.f;

    // TK = 2: two keys per iteration (slots s and s + BLOCKS) share one running-max
    // update and one accumulator rescale. Every (row, head) simdgroup reads the same
    // ids, so all branches are uniform across the simdgroup.
    for (int slot = block; slot < keys; slot += 2 * BLOCKS) {
        const int next_slot = slot + BLOCKS;
        const int id0 = row_ids[slot];
        const int id1 = next_slot < keys ? row_ids[next_slot] : -1;
        const bool use0 = id0 >= 0 && id0 < total;
        const bool use1 = id1 >= 0 && id1 < total;
        if (!use0 && !use1) {
            continue;
        }
        const device T* p0 = latent + size_t(use0 ? id0 : 0) * D + col;
        const device T* p1 = latent + size_t(use1 ? id1 : 0) * D + col;
        PT4 k0[4];
        PT4 k1[4];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            k0[g] = *(const device PT4*)(p0 + g * 4);
            k1[g] = *(const device PT4*)(p1 + g * 4);
        }
        float s0 = 0.f;
        float s1 = 0.f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                s0 += q[g * 4 + i] * float(k0[g][i]);
                s1 += q[g * 4 + i] * float(k1[g][i]);
            }
        }
        s0 = simd_sum(s0);
        s1 = simd_sum(s1);
        const float next = max(max_score, max(use0 ? s0 : max_score, use1 ? s1 : max_score));
        const float keep = fast::exp(max_score - next);
        const float a0 = use0 ? fast::exp(s0 - next) : 0.f;
        const float a1 = use1 ? fast::exp(s1 - next) : 0.f;
        max_score = next;
        sum_exp = sum_exp * keep + a0 + a1;
        // The latent row is both key and value, so reuse the loaded registers.
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                o[g * 4 + i] = o[g * 4 + i] * keep + a0 * float(k0[g][i]) + a1 * float(k1[g][i]);
            }
        }
    }

    const size_t partial = (size_t(row) * 64 + size_t(head)) * BLOCKS + size_t(block);
    if (thread_index_in_simdgroup == 0) {
        sums[partial] = sum_exp;
        maxs[partial] = max_score;
    }
    device float* op = partials + partial * D + col;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        *(device packed_float4*)(op + g * 4) =
            packed_float4(o[g * 4 + 0], o[g * 4 + 1], o[g * 4 + 2], o[g * 4 + 3]);
    }
)metal";

inline constexpr auto partials_fast_source = R"metal(
    #pragma clang fp reassociate(off)
    using PT4 = typename PackedTraits<T>::v4;
    constexpr int D = 512;
    constexpr int EPT = D / 32;
    const int row = int(threadgroup_position_in_grid.x);
    const int head = int(thread_position_in_grid.y);
    const int block = int(thread_position_in_grid.z);
    const int col = int(thread_index_in_simdgroup) * EPT;
    const int keys = int(ids_shape[1]);
    const int total = int(latent_shape[0]);
    const auto* row_ids = ids + size_t(row) * size_t(keys);
    const bool aligned16 = (uintptr_t(latent) & 15ul) == 0ul;

    float q[EPT];
    const device T* qp = queries + (size_t(row) * 64 + size_t(head)) * D + col;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const PT4 qv = *(const device PT4*)(qp + g * 4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            q[g * 4 + i] = 0.0625f * float(qv[i]);
        }
    }
    float o[EPT] = {0};
    float max_score = Limits<float>::finite_min;
    float sum_exp = 0.f;

    if (aligned16) {
        for (int slot = block; slot < keys; slot += 2 * BLOCKS) {
            const int next_slot = slot + BLOCKS;
            const int id0 = row_ids[slot];
            const int id1 = next_slot < keys ? row_ids[next_slot] : -1;
            const bool use0 = id0 >= 0 && id0 < total;
            const bool use1 = id1 >= 0 && id1 < total;
            if (!use0 && !use1) {
                continue;
            }
            const device T* p0 = latent + size_t(use0 ? id0 : 0) * D + col;
            const device T* p1 = latent + size_t(use1 ? id1 : 0) * D + col;
            const uint4 k0a = *(const device uint4*)(p0);
            const uint4 k0b = *(const device uint4*)(p0 + 8);
            const uint4 k1a = *(const device uint4*)(p1);
            const uint4 k1b = *(const device uint4*)(p1 + 8);
            float s0 = 0.f;
            float s1 = 0.f;
            {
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
            }
            s0 = simd_sum(s0);
            s1 = simd_sum(s1);
            const float next = max(max_score, max(use0 ? s0 : max_score, use1 ? s1 : max_score));
            const float keep = fast::exp(max_score - next);
            const float a0w = use0 ? fast::exp(s0 - next) : 0.f;
            const float a1w = use1 ? fast::exp(s1 - next) : 0.f;
            max_score = next;
            sum_exp = sum_exp * keep + a0w + a1w;
            {
                const bfloat2 a0 = as_type<bfloat2>(k0a.x); const bfloat2 b0 = as_type<bfloat2>(k1a.x);
                o[0] = o[0] * keep + a0w * float(a0.x) + a1w * float(b0.x);
                o[1] = o[1] * keep + a0w * float(a0.y) + a1w * float(b0.y);
                const bfloat2 a1 = as_type<bfloat2>(k0a.y); const bfloat2 b1 = as_type<bfloat2>(k1a.y);
                o[2] = o[2] * keep + a0w * float(a1.x) + a1w * float(b1.x);
                o[3] = o[3] * keep + a0w * float(a1.y) + a1w * float(b1.y);
                const bfloat2 a2 = as_type<bfloat2>(k0a.z); const bfloat2 b2 = as_type<bfloat2>(k1a.z);
                o[4] = o[4] * keep + a0w * float(a2.x) + a1w * float(b2.x);
                o[5] = o[5] * keep + a0w * float(a2.y) + a1w * float(b2.y);
                const bfloat2 a3 = as_type<bfloat2>(k0a.w); const bfloat2 b3 = as_type<bfloat2>(k1a.w);
                o[6] = o[6] * keep + a0w * float(a3.x) + a1w * float(b3.x);
                o[7] = o[7] * keep + a0w * float(a3.y) + a1w * float(b3.y);
                const bfloat2 a4 = as_type<bfloat2>(k0b.x); const bfloat2 b4 = as_type<bfloat2>(k1b.x);
                o[8] = o[8] * keep + a0w * float(a4.x) + a1w * float(b4.x);
                o[9] = o[9] * keep + a0w * float(a4.y) + a1w * float(b4.y);
                const bfloat2 a5 = as_type<bfloat2>(k0b.y); const bfloat2 b5 = as_type<bfloat2>(k1b.y);
                o[10] = o[10] * keep + a0w * float(a5.x) + a1w * float(b5.x);
                o[11] = o[11] * keep + a0w * float(a5.y) + a1w * float(b5.y);
                const bfloat2 a6 = as_type<bfloat2>(k0b.z); const bfloat2 b6 = as_type<bfloat2>(k1b.z);
                o[12] = o[12] * keep + a0w * float(a6.x) + a1w * float(b6.x);
                o[13] = o[13] * keep + a0w * float(a6.y) + a1w * float(b6.y);
                const bfloat2 a7 = as_type<bfloat2>(k0b.w); const bfloat2 b7 = as_type<bfloat2>(k1b.w);
                o[14] = o[14] * keep + a0w * float(a7.x) + a1w * float(b7.x);
                o[15] = o[15] * keep + a0w * float(a7.y) + a1w * float(b7.y);
            }
        }
    } else {
        for (int slot = block; slot < keys; slot += 2 * BLOCKS) {
            const int next_slot = slot + BLOCKS;
            const int id0 = row_ids[slot];
            const int id1 = next_slot < keys ? row_ids[next_slot] : -1;
            const bool use0 = id0 >= 0 && id0 < total;
            const bool use1 = id1 >= 0 && id1 < total;
            if (!use0 && !use1) {
                continue;
            }
            const device T* p0 = latent + size_t(use0 ? id0 : 0) * D + col;
            const device T* p1 = latent + size_t(use1 ? id1 : 0) * D + col;
            PT4 k0[4];
            PT4 k1[4];
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                k0[g] = *(const device PT4*)(p0 + g * 4);
                k1[g] = *(const device PT4*)(p1 + g * 4);
            }
            float s0 = 0.f;
            float s1 = 0.f;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s0 += q[g * 4 + i] * float(k0[g][i]);
                    s1 += q[g * 4 + i] * float(k1[g][i]);
                }
            }
            s0 = simd_sum(s0);
            s1 = simd_sum(s1);
            const float next = max(max_score, max(use0 ? s0 : max_score, use1 ? s1 : max_score));
            const float keep = fast::exp(max_score - next);
            const float a0 = use0 ? fast::exp(s0 - next) : 0.f;
            const float a1 = use1 ? fast::exp(s1 - next) : 0.f;
            max_score = next;
            sum_exp = sum_exp * keep + a0 + a1;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    o[g * 4 + i] = o[g * 4 + i] * keep + a0 * float(k0[g][i]) + a1 * float(k1[g][i]);
                }
            }
        }
    }

    const size_t partial = (size_t(row) * 64 + size_t(head)) * BLOCKS + size_t(block);
    if (thread_index_in_simdgroup == 0) {
        sums[partial] = sum_exp;
        maxs[partial] = max_score;
    }
    device float* op = partials + partial * D + col;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        *(device packed_float4*)(op + g * 4) =
            packed_float4(o[g * 4 + 0], o[g * 4 + 1], o[g * 4 + 2], o[g * 4 + 3]);
    }
)metal";

inline constexpr auto reduce_source = R"metal(
    #pragma clang fp reassociate(off)
    using PT4 = typename PackedTraits<T>::v4;
    constexpr int D = 512;
    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int EPT = D / BD;

    float o[EPT] = {0};
    threadgroup float outputs[4][BD][BN + 1];

    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const size_t q_offset = threadgroup_position_in_grid.x;
    const device float* pp = partials + q_offset * BLOCKS * D + simd_gid * D + simd_lid * EPT;
    const device float* sp = sums + q_offset * BLOCKS;
    const device float* mp = maxs + q_offset * BLOCKS;

    float max_score = Limits<float>::finite_min;
    for (int b = 0; b < BLOCKS / BN; ++b) {
        max_score = max(max_score, mp[simd_lid + BN * b]);
    }
    max_score = simd_max(max_score);

    float sum_exp = 0.f;
    for (int b = 0; b < BLOCKS / BN; ++b) {
        sum_exp += fast::exp(mp[simd_lid + BN * b] - max_score) * sp[simd_lid + BN * b];
    }
    sum_exp = simd_sum(sum_exp);

    for (int b = 0; b < BLOCKS / BN; ++b) {
        const float factor = fast::exp(mp[simd_gid] - max_score);
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const packed_float4 pv = *(const device packed_float4*)(pp + g * 4);
            o[g * 4 + 0] += factor * pv[0];
            o[g * 4 + 1] += factor * pv[1];
            o[g * 4 + 2] += factor * pv[2];
            o[g * 4 + 3] += factor * pv[3];
        }
        mp += BN;
        pp += BN * D;
    }

    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            outputs[i][simd_lid][simd_gid] = o[g * 4 + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float v = simd_sum(outputs[i][simd_gid][simd_lid]);
            o[g * 4 + i] = sum_exp == 0.f ? v : v / sum_exp;
        }
        if (g < 3) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (simd_lid == 0) {
        device T* dst = out + q_offset * D + simd_gid * EPT;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            *(device PT4*)(dst + g * 4) = PT4(
                static_cast<T>(o[g * 4 + 0]), static_cast<T>(o[g * 4 + 1]),
                static_cast<T>(o[g * 4 + 2]), static_cast<T>(o[g * 4 + 3]));
        }
    }
)metal";

inline constexpr auto partials_batch_source = R"metal(
    #pragma clang fp reassociate(off)
    using PT4 = typename PackedTraits<T>::v4;
    constexpr int D = 512;
    constexpr int EPT = D / 32;
    const int block = int(threadgroup_position_in_grid.x);
    const int head = int(thread_position_in_grid.y);
    const int global_row = int(threadgroup_position_in_grid.z);
    const int col = int(thread_index_in_simdgroup) * EPT;
    const int rows_per_lane = bounds[1];
    const int keys = bounds[2];
    const int batch_lane = global_row / rows_per_lane;
    const int total = bounds[batch_lane * 4 + 0];
    const device T* latent = batch_lane == 0 ? latent0
                           : batch_lane == 1 ? latent1
                           : batch_lane == 2 ? latent2 : latent3;
    const auto* row_ids = ids + size_t(global_row) * size_t(keys);

    float q[EPT];
    const device T* qp = queries + (size_t(global_row) * 64 + size_t(head)) * D + col;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const PT4 qv = *(const device PT4*)(qp + g * 4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            q[g * 4 + i] = 0.0625f * float(qv[i]);
        }
    }
    float o[EPT] = {0};
    float max_score = Limits<float>::finite_min;
    float sum_exp = 0.f;

    for (int slot = block; slot < keys; slot += 2 * BLOCKS) {
        const int next_slot = slot + BLOCKS;
        const int id0 = row_ids[slot];
        const int id1 = next_slot < keys ? row_ids[next_slot] : -1;
        const bool use0 = id0 >= 0 && id0 < total;
        const bool use1 = id1 >= 0 && id1 < total;
        if (!use0 && !use1) {
            continue;
        }
        const device T* p0 = latent + size_t(use0 ? id0 : 0) * D + col;
        const device T* p1 = latent + size_t(use1 ? id1 : 0) * D + col;
        PT4 k0[4];
        PT4 k1[4];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            k0[g] = *(const device PT4*)(p0 + g * 4);
            k1[g] = *(const device PT4*)(p1 + g * 4);
        }
        float s0 = 0.f;
        float s1 = 0.f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                s0 += q[g * 4 + i] * float(k0[g][i]);
                s1 += q[g * 4 + i] * float(k1[g][i]);
            }
        }
        s0 = simd_sum(s0);
        s1 = simd_sum(s1);
        const float next = max(max_score, max(use0 ? s0 : max_score, use1 ? s1 : max_score));
        const float keep = fast::exp(max_score - next);
        const float a0 = use0 ? fast::exp(s0 - next) : 0.f;
        const float a1 = use1 ? fast::exp(s1 - next) : 0.f;
        max_score = next;
        sum_exp = sum_exp * keep + a0 + a1;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                o[g * 4 + i] = o[g * 4 + i] * keep + a0 * float(k0[g][i]) + a1 * float(k1[g][i]);
            }
        }
    }

    const size_t partial = (size_t(global_row) * 64 + size_t(head)) * BLOCKS + size_t(block);
    if (thread_index_in_simdgroup == 0) {
        sums[partial] = sum_exp;
        maxs[partial] = max_score;
    }
    device float* op = partials + partial * D + col;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        *(device packed_float4*)(op + g * 4) =
            packed_float4(o[g * 4 + 0], o[g * 4 + 1], o[g * 4 + 2], o[g * 4 + 3]);
    }
)metal";

inline constexpr auto partials_batch_fast_source = R"metal(
    #pragma clang fp reassociate(off)
    using PT4 = typename PackedTraits<T>::v4;
    constexpr int D = 512;
    constexpr int EPT = D / 32;
    const int block = int(threadgroup_position_in_grid.x);
    const int head = int(thread_position_in_grid.y);
    const int global_row = int(threadgroup_position_in_grid.z);
    const int col = int(thread_index_in_simdgroup) * EPT;
    const int rows_per_lane = bounds[1];
    const int keys = bounds[2];
    const int batch_lane = global_row / rows_per_lane;
    const int total = bounds[batch_lane * 4 + 0];
    const device T* latent = batch_lane == 0 ? latent0
                           : batch_lane == 1 ? latent1
                           : batch_lane == 2 ? latent2 : latent3;
    const auto* row_ids = ids + size_t(global_row) * size_t(keys);
    const bool aligned16 = (uintptr_t(latent) & 15ul) == 0ul;

    float q[EPT];
    const device T* qp = queries + (size_t(global_row) * 64 + size_t(head)) * D + col;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const PT4 qv = *(const device PT4*)(qp + g * 4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            q[g * 4 + i] = 0.0625f * float(qv[i]);
        }
    }
    float o[EPT] = {0};
    float max_score = Limits<float>::finite_min;
    float sum_exp = 0.f;

    if (aligned16) {
        for (int slot = block; slot < keys; slot += 2 * BLOCKS) {
            const int next_slot = slot + BLOCKS;
            const int id0 = row_ids[slot];
            const int id1 = next_slot < keys ? row_ids[next_slot] : -1;
            const bool use0 = id0 >= 0 && id0 < total;
            const bool use1 = id1 >= 0 && id1 < total;
            if (!use0 && !use1) {
                continue;
            }
            const device T* p0 = latent + size_t(use0 ? id0 : 0) * D + col;
            const device T* p1 = latent + size_t(use1 ? id1 : 0) * D + col;
            const uint4 k0a = *(const device uint4*)(p0);
            const uint4 k0b = *(const device uint4*)(p0 + 8);
            const uint4 k1a = *(const device uint4*)(p1);
            const uint4 k1b = *(const device uint4*)(p1 + 8);
            float s0 = 0.f;
            float s1 = 0.f;
            {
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
            }
            s0 = simd_sum(s0);
            s1 = simd_sum(s1);
            const float next = max(max_score, max(use0 ? s0 : max_score, use1 ? s1 : max_score));
            const float keep = fast::exp(max_score - next);
            const float a0w = use0 ? fast::exp(s0 - next) : 0.f;
            const float a1w = use1 ? fast::exp(s1 - next) : 0.f;
            max_score = next;
            sum_exp = sum_exp * keep + a0w + a1w;
            {
                const bfloat2 a0 = as_type<bfloat2>(k0a.x); const bfloat2 b0 = as_type<bfloat2>(k1a.x);
                o[0] = o[0] * keep + a0w * float(a0.x) + a1w * float(b0.x);
                o[1] = o[1] * keep + a0w * float(a0.y) + a1w * float(b0.y);
                const bfloat2 a1 = as_type<bfloat2>(k0a.y); const bfloat2 b1 = as_type<bfloat2>(k1a.y);
                o[2] = o[2] * keep + a0w * float(a1.x) + a1w * float(b1.x);
                o[3] = o[3] * keep + a0w * float(a1.y) + a1w * float(b1.y);
                const bfloat2 a2 = as_type<bfloat2>(k0a.z); const bfloat2 b2 = as_type<bfloat2>(k1a.z);
                o[4] = o[4] * keep + a0w * float(a2.x) + a1w * float(b2.x);
                o[5] = o[5] * keep + a0w * float(a2.y) + a1w * float(b2.y);
                const bfloat2 a3 = as_type<bfloat2>(k0a.w); const bfloat2 b3 = as_type<bfloat2>(k1a.w);
                o[6] = o[6] * keep + a0w * float(a3.x) + a1w * float(b3.x);
                o[7] = o[7] * keep + a0w * float(a3.y) + a1w * float(b3.y);
                const bfloat2 a4 = as_type<bfloat2>(k0b.x); const bfloat2 b4 = as_type<bfloat2>(k1b.x);
                o[8] = o[8] * keep + a0w * float(a4.x) + a1w * float(b4.x);
                o[9] = o[9] * keep + a0w * float(a4.y) + a1w * float(b4.y);
                const bfloat2 a5 = as_type<bfloat2>(k0b.y); const bfloat2 b5 = as_type<bfloat2>(k1b.y);
                o[10] = o[10] * keep + a0w * float(a5.x) + a1w * float(b5.x);
                o[11] = o[11] * keep + a0w * float(a5.y) + a1w * float(b5.y);
                const bfloat2 a6 = as_type<bfloat2>(k0b.z); const bfloat2 b6 = as_type<bfloat2>(k1b.z);
                o[12] = o[12] * keep + a0w * float(a6.x) + a1w * float(b6.x);
                o[13] = o[13] * keep + a0w * float(a6.y) + a1w * float(b6.y);
                const bfloat2 a7 = as_type<bfloat2>(k0b.w); const bfloat2 b7 = as_type<bfloat2>(k1b.w);
                o[14] = o[14] * keep + a0w * float(a7.x) + a1w * float(b7.x);
                o[15] = o[15] * keep + a0w * float(a7.y) + a1w * float(b7.y);
            }
        }
    } else {
        for (int slot = block; slot < keys; slot += 2 * BLOCKS) {
            const int next_slot = slot + BLOCKS;
            const int id0 = row_ids[slot];
            const int id1 = next_slot < keys ? row_ids[next_slot] : -1;
            const bool use0 = id0 >= 0 && id0 < total;
            const bool use1 = id1 >= 0 && id1 < total;
            if (!use0 && !use1) {
                continue;
            }
            const device T* p0 = latent + size_t(use0 ? id0 : 0) * D + col;
            const device T* p1 = latent + size_t(use1 ? id1 : 0) * D + col;
            PT4 k0[4];
            PT4 k1[4];
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                k0[g] = *(const device PT4*)(p0 + g * 4);
                k1[g] = *(const device PT4*)(p1 + g * 4);
            }
            float s0 = 0.f;
            float s1 = 0.f;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s0 += q[g * 4 + i] * float(k0[g][i]);
                    s1 += q[g * 4 + i] * float(k1[g][i]);
                }
            }
            s0 = simd_sum(s0);
            s1 = simd_sum(s1);
            const float next = max(max_score, max(use0 ? s0 : max_score, use1 ? s1 : max_score));
            const float keep = fast::exp(max_score - next);
            const float a0 = use0 ? fast::exp(s0 - next) : 0.f;
            const float a1 = use1 ? fast::exp(s1 - next) : 0.f;
            max_score = next;
            sum_exp = sum_exp * keep + a0 + a1;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    o[g * 4 + i] = o[g * 4 + i] * keep + a0 * float(k0[g][i]) + a1 * float(k1[g][i]);
                }
            }
        }
    }

    const size_t partial = (size_t(global_row) * 64 + size_t(head)) * BLOCKS + size_t(block);
    if (thread_index_in_simdgroup == 0) {
        sums[partial] = sum_exp;
        maxs[partial] = max_score;
    }
    device float* op = partials + partial * D + col;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        *(device packed_float4*)(op + g * 4) =
            packed_float4(o[g * 4 + 0], o[g * 4 + 1], o[g * 4 + 2], o[g * 4 + 3]);
    }
)metal";

// 256-thread split-K reduction across 4 chunks of 128 columns per (row, head).
// Each threadgroup uses 4.2 KiB of threadgroup memory and preserves the exact
// 32-lane simd_max / simd_sum reduction order of reduce_source.
inline constexpr auto reduce_batch_source = R"metal(
    #pragma clang fp reassociate(off)
    using PT4 = typename PackedTraits<T>::v4;
    constexpr int D = 512;
    constexpr int BN = 32;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const size_t q_offset = threadgroup_position_in_grid.y;
    const uint chunk = threadgroup_position_in_grid.x;
    const uint col_base = chunk * 128;

    const device float* sp = sums + q_offset * BLOCKS;
    const device float* mp = maxs + q_offset * BLOCKS;
    float max_score = Limits<float>::finite_min;
    for (int b = 0; b < BLOCKS / BN; ++b) {
        max_score = max(max_score, mp[simd_lid + BN * b]);
    }
    max_score = simd_max(max_score);

    float sum_exp = 0.f;
    for (int b = 0; b < BLOCKS / BN; ++b) {
        sum_exp += fast::exp(mp[simd_lid + BN * b] - max_score) * sp[simd_lid + BN * b];
    }
    sum_exp = simd_sum(sum_exp);

    threadgroup float buf[32][33];
    float vals[4][4];
    const device float* pbase = partials + q_offset * BLOCKS * D + col_base + simd_lid * 4;
    #pragma unroll
    for (uint kb = 0; kb < 4; ++kb) {
        const uint b = simd_gid * 4 + kb;
        const float factor = fast::exp(mp[b] - max_score);
        const packed_float4 pv = *(const device packed_float4*)(pbase + size_t(b) * D);
        vals[kb][0] = 0.f;
        vals[kb][1] = 0.f;
        vals[kb][2] = 0.f;
        vals[kb][3] = 0.f;
        vals[kb][0] += factor * pv[0];
        vals[kb][1] += factor * pv[1];
        vals[kb][2] += factor * pv[2];
        vals[kb][3] += factor * pv[3];
    }

    float res[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        #pragma unroll
        for (uint kb = 0; kb < 4; ++kb) {
            buf[simd_lid][simd_gid * 4 + kb] = vals[kb][i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kc = 0; kc < 4; ++kc) {
            const uint c_idx = simd_gid * 4 + kc;
            const float v = simd_sum(buf[c_idx][simd_lid]);
            if (simd_lid == 0) {
                res[kc][i] = sum_exp == 0.f ? v : v / sum_exp;
            }
        }
        if (i < 3) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (simd_lid == 0) {
        device T* dst = out + q_offset * D + col_base + simd_gid * 16;
        #pragma unroll
        for (uint kc = 0; kc < 4; ++kc) {
            *(device PT4*)(dst + kc * 4) = PT4(
                static_cast<T>(res[kc][0]), static_cast<T>(res[kc][1]),
                static_cast<T>(res[kc][2]), static_cast<T>(res[kc][3]));
        }
    }
)metal";

inline const auto& reduce_kernel() {
    static const auto second = vf::metal_kernel(
        "vf_glm_mla_decode_sdpa_reduce", {"partials", "sums", "maxs"}, {"out"},
        reduce_source, packed_traits_header);
    return second;
}

inline const auto& reduce_batch_kernel() {
    static const auto second = vf::metal_kernel(
        "vf_glm_mla_decode_sdpa_reduce_batch", {"partials", "sums", "maxs"}, {"out"},
        reduce_batch_source, packed_traits_header);
    return second;
}

// q: [count, 64, 512] BF16; latent: [total, 512] BF16 (key and value);
// ids: [count, L_sel] int32, negative or out-of-range entries are masked.
// Returns [count, 64, 512] BF16.
inline Array attention(const Array& q, const Array& latent, const Array& ids) {
    if (!supports(q, latent, ids)) {
        throw std::invalid_argument("GLM MLA decode SDPA needs BF16 [count, 64, 512] queries on GPU");
    }
    static_assert(blocks == 32, "reduce merges 32 blocks per simdgroup pass");
    static const auto first_legacy = vf::metal_kernel(
        "vf_glm_mla_decode_sdpa_partials", {"queries", "latent", "ids"},
        {"partials", "sums", "maxs"}, partials_source, packed_traits_header);
    static const auto first_fast = vf::metal_kernel(
        "vf_glm_mla_decode_sdpa_partials_fast", {"queries", "latent", "ids"},
        {"partials", "sums", "maxs"}, partials_fast_source, packed_traits_header);
    constexpr int heads_per_group = 8;
    const bool use_fast = fast_enabled();
    const int count = q.shape(0);
    const mx::Shape stats{count, heads, blocks};
    // Row-contiguous inputs keep the leading-row latent view and the selector ids
    // in place; only a strided query tile (8 rows at most) is compacted.
    const auto& first = use_fast ? first_fast : first_legacy;
    auto partial = first({q, latent, ids}, {{count, heads, blocks, width}, stats, stats},
                         {mx::float32, mx::float32, mx::float32},
                         {32 * count, heads, blocks}, {32, heads_per_group, 1},
                         {{"T", q.dtype()}, {"BLOCKS", blocks}},
                         std::nullopt, false, {});
    auto out = use_fast
        ? reduce_batch_kernel()(partial, {{count, heads, width}}, {q.dtype()},
                                {256 * 4, count * heads, 1}, {256, 1, 1},
                                {{"T", q.dtype()}, {"BLOCKS", blocks}}, std::nullopt, false, {})[0]
        : reduce_kernel()(partial, {{count, heads, width}}, {q.dtype()},
                          {1024 * count * heads, 1, 1}, {1024, 1, 1},
                          {{"T", q.dtype()}, {"BLOCKS", blocks}}, std::nullopt, false, {})[0];
    ++counts.calls;
    counts.rows += static_cast<uint64_t>(count);
    return out;
}

// Multi-lane decode SDPA over W in {2, 3, 4} independent latent caches in one partials +
// one reduce dispatch (10 Metal buffer slots <= 31). grid.z carries (lane, row_in_lane).
inline Array attention_batch(const Array& q, std::span<const Array* const> latents,
                             const Array& ids, int rows_per_lane) {
    if (!supports_batch(q, latents, ids, rows_per_lane)) {
        throw std::invalid_argument("GLM MLA batch decode SDPA needs 2 to 4 BF16 lanes on GPU");
    }
    static_assert(blocks == 32, "batch reduce merges 32 blocks across 8 simdgroups");
    static const auto first_legacy = vf::metal_kernel(
        "vf_glm_mla_decode_sdpa_partials_batch",
        {"queries", "latent0", "latent1", "latent2", "latent3", "ids", "bounds"},
        {"partials", "sums", "maxs"}, partials_batch_source, packed_traits_header);
    static const auto first_fast = vf::metal_kernel(
        "vf_glm_mla_decode_sdpa_partials_batch_fast",
        {"queries", "latent0", "latent1", "latent2", "latent3", "ids", "bounds"},
        {"partials", "sums", "maxs"}, partials_batch_fast_source, packed_traits_header);
    constexpr int heads_per_group = 8;
    const bool use_fast = fast_enabled();
    const size_t lanes = latents.size();
    const int total_rows = q.shape(0);
    std::array<int32_t, 16> bounds_host{};
    for (size_t l = 0; l < lanes; ++l) {
        bounds_host[l * 4 + 0] = latents[l]->shape(0);
        bounds_host[l * 4 + 1] = rows_per_lane;
        bounds_host[l * 4 + 2] = ids.shape(1);
        bounds_host[l * 4 + 3] = static_cast<int32_t>(lanes);
    }
    const Array bounds(bounds_host.data(), {16}, mx::int32);
    const Array& l0 = *latents[0];
    const Array& l1 = *latents[1];
    const Array& l2 = lanes > 2 ? *latents[2] : l0;
    const Array& l3 = lanes > 3 ? *latents[3] : l0;
    const mx::Shape stats{total_rows, heads, blocks};
    const auto& first = use_fast ? first_fast : first_legacy;
    auto partial = first({q, l0, l1, l2, l3, ids, bounds},
                         {{total_rows, heads, blocks, width}, stats, stats},
                         {mx::float32, mx::float32, mx::float32},
                         {32 * blocks, heads, total_rows}, {32, heads_per_group, 1},
                         {{"T", q.dtype()}, {"BLOCKS", blocks}},
                         std::nullopt, false, {});
    auto out = reduce_batch_kernel()(partial, {{total_rows, heads, width}}, {q.dtype()},
                                     {256 * 4, total_rows * heads, 1}, {256, 1, 1},
                                     {{"T", q.dtype()}, {"BLOCKS", blocks}},
                                     std::nullopt, false, {})[0];
    ++counts.batch_calls;
    counts.batch_rows += static_cast<uint64_t>(total_rows);
    return out;
}

// Both passes launch on this GPU, checked once on zero inputs. Otherwise every call takes
// the stock path.
inline bool launches() {
    static const bool ok = [] {
        const auto saved = counts;
        const bool launched = vf::launches("GLM MLA decode SDPA", [] {
            const auto ids = mx::reshape(mx::arange(8, mx::int32), {1, 8});
            mx::eval(attention(mx::zeros({1, heads, width}, mx::bfloat16), mx::zeros({8, width}, mx::bfloat16), ids));
        });
        counts = saved;
        return launched;
    }();
    return ok;
}

inline bool launches_batch() {
    static const bool ok = [] {
        const auto saved = counts;
        const bool launched = vf::launches("GLM MLA batch decode SDPA", [] {
            const auto latent = mx::zeros({8, width}, mx::bfloat16);
            const std::array<const Array*, 2> latents{&latent, &latent};
            const auto ids = mx::broadcast_to(mx::reshape(mx::arange(8, mx::int32), {1, 8}), {2, 8});
            mx::eval(attention_batch(mx::zeros({2, heads, width}, mx::bfloat16), latents, ids, 1));
        });
        counts = saved;
        return launched;
    }();
    return ok;
}

// Decode entry used by glm53::attend_sparse.
inline Array run(const Array& q, const Array& latent, const Array& ids) {
    if (!enabled(q.ndim() == 3 ? q.shape(0) : 0) || !supports(q, latent, ids) || !launches()) {
        ++counts.stock_calls;
        return stock(q, latent, ids);
    }
    auto out = attention(q, latent, ids);
    if (verify()) {
        // MLX 0.32.5 stock D = 512 SDPA is itself 1e-2..1.3e-1 off an FP32 softmax on
        // peaky scores (measured on M5 Max), so the gate is the FP32 reference built
        // from the same gathered rows; the stock difference is recorded alongside.
        const int count = q.shape(0);
        auto kv = mx::astype(mx::take(latent, mx::maximum(ids, Array(0)), 0), mx::float32);
        auto scores = mx::matmul(mx::astype(q, mx::float32) * scale, mx::swapaxes(kv, 1, 2));
        scores = mx::where(mx::reshape(ids >= 0, {count, 1, ids.shape(1)}), scores,
                           Array(-std::numeric_limits<float>::infinity()));
        const auto expected = mx::matmul(mx::softmax(scores, -1, true), kv);
        const auto actual = mx::astype(out, mx::float32);
        const auto excess = mx::max(mx::abs(actual - expected) -
                                    (verify_abs + verify_rel * mx::abs(expected)));
        const auto stock_diff = mx::max(mx::abs(actual - mx::astype(stock(q, latent, ids), mx::float32)));
        mx::eval(excess, stock_diff);
        const float versus_stock = stock_diff.item<float>();
        counts.max_abs_diff = std::max(counts.max_abs_diff, versus_stock);
        ++counts.verified;
        const float over = excess.item<float>();
        if (!std::isfinite(over) || over > 0.0f) {
            throw std::runtime_error("GLM MLA decode SDPA exceeds the FP32 reference bound by " +
                                     std::to_string(over) + " (max_abs_diff vs stock " +
                                     std::to_string(versus_stock) + ")");
        }
    }
    return out;
}

// Batched multi-lane decode entry used by glm53::attend_sparse_batch.
inline Array run_batch(const Array& q, std::span<const Array* const> latents,
                       const Array& ids, int rows_per_lane) {
    const size_t lanes = latents.size();
    if (lanes == 0 || rows_per_lane == 0) {
        if (q.ndim() == 3 && q.shape(0) == 0 && q.shape(1) == heads && q.shape(2) == width &&
            ids.ndim() == 2 && ids.shape(0) == 0) {
            return mx::zeros({0, heads, width}, q.dtype());
        }
        throw std::invalid_argument("GLM MLA batch decode SDPA received mismatched empty input");
    }
    const int total_rows = q.ndim() == 3 ? q.shape(0) : 0;
    if (!batch_enabled(total_rows) || !supports_batch(q, latents, ids, rows_per_lane) ||
        !launches_batch()) {
        ++counts.batch_stock_calls;
        if (lanes == 1 && latents[0]) {
            return run(q, *latents[0], ids);
        }
        std::vector<Array> parts;
        parts.reserve(lanes);
        for (size_t l = 0; l < lanes; ++l) {
            const int r0 = static_cast<int>(l) * rows_per_lane;
            const int r1 = r0 + rows_per_lane;
            parts.push_back(run(mx::slice(q, {r0, 0, 0}, {r1, heads, width}),
                                *latents[l],
                                mx::slice(ids, {r0, 0}, {r1, ids.shape(1)})));
        }
        return mx::concatenate(std::move(parts), 0);
    }
    auto out = attention_batch(q, latents, ids, rows_per_lane);
    if (verify()) {
        for (size_t l = 0; l < lanes; ++l) {
            const int r0 = static_cast<int>(l) * rows_per_lane;
            const int r1 = r0 + rows_per_lane;
            auto ql = mx::slice(q, {r0, 0, 0}, {r1, heads, width});
            auto idsl = mx::slice(ids, {r0, 0}, {r1, ids.shape(1)});
            auto outl = mx::slice(out, {r0, 0, 0}, {r1, heads, width});
            auto kv = mx::astype(mx::take(*latents[l], mx::maximum(idsl, Array(0)), 0), mx::float32);
            auto scores = mx::matmul(mx::astype(ql, mx::float32) * scale, mx::swapaxes(kv, 1, 2));
            scores = mx::where(mx::reshape(idsl >= 0, {rows_per_lane, 1, idsl.shape(1)}), scores,
                               Array(-std::numeric_limits<float>::infinity()));
            const auto expected = mx::matmul(mx::softmax(scores, -1, true), kv);
            const auto actual = mx::astype(outl, mx::float32);
            const auto excess = mx::max(mx::abs(actual - expected) -
                                        (verify_abs + verify_rel * mx::abs(expected)));
            const auto stock_diff =
                mx::max(mx::abs(actual - mx::astype(stock(ql, *latents[l], idsl), mx::float32)));
            mx::eval(excess, stock_diff);
            const float versus_stock = stock_diff.item<float>();
            counts.max_abs_diff = std::max(counts.max_abs_diff, versus_stock);
            ++counts.verified;
            const float over = excess.item<float>();
            if (!std::isfinite(over) || over > 0.0f) {
                throw std::runtime_error(
                    "GLM MLA batch decode SDPA exceeds the FP32 reference bound by " +
                    std::to_string(over) + " (max_abs_diff vs stock " +
                    std::to_string(versus_stock) + ")");
            }
        }
    }
    return out;
}

} // namespace vf::glm_mla_decode_sdpa
