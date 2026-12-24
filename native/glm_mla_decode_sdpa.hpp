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
//   VESPERFORGE_GLM_VERIFY_MLA_DECODE_SDPA=1  check against an FP32 reference and
//                                             record max |ours - stock| in counts

#include "metal_kernel.hpp"
#include <mlx/mlx.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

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
inline bool verify() { return env_switch("VESPERFORGE_GLM_VERIFY_MLA_DECODE_SDPA", false); }

inline bool supports(const Array& q, const Array& latent, const Array& ids) {
    return mx::default_device() == mx::Device::gpu && q.dtype() == mx::bfloat16 &&
        q.ndim() == 3 && q.shape(0) >= 1 && q.shape(1) == heads && q.shape(2) == width &&
        latent.dtype() == q.dtype() && latent.ndim() == 2 && latent.shape(0) >= 1 &&
        latent.shape(1) == width && ids.dtype() == mx::int32 && ids.ndim() == 2 &&
        ids.shape(0) == q.shape(0) && ids.shape(1) >= 1;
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

// q: [count, 64, 512] BF16; latent: [total, 512] BF16 (key and value);
// ids: [count, L_sel] int32, negative or out-of-range entries are masked.
// Returns [count, 64, 512] BF16.
inline Array attention(const Array& q, const Array& latent, const Array& ids) {
    if (!supports(q, latent, ids)) {
        throw std::invalid_argument("GLM MLA decode SDPA needs BF16 [count, 64, 512] queries on GPU");
    }
    static_assert(blocks % 32 == 0, "reduce merges 32 blocks per simdgroup pass");
    static const auto first = vf::metal_kernel(
        "vf_glm_mla_decode_sdpa_partials", {"queries", "latent", "ids"},
        {"partials", "sums", "maxs"}, partials_source, packed_traits_header);
    static const auto second = vf::metal_kernel(
        "vf_glm_mla_decode_sdpa_reduce", {"partials", "sums", "maxs"}, {"out"},
        reduce_source, packed_traits_header);
    constexpr int heads_per_group = 8;
    const int count = q.shape(0);
    const mx::Shape stats{count, heads, blocks};
    // Row-contiguous inputs keep the leading-row latent view and the selector ids
    // in place; only a strided query tile (8 rows at most) is compacted.
    auto partial = first({q, latent, ids}, {{count, heads, blocks, width}, stats, stats},
                         {mx::float32, mx::float32, mx::float32},
                         {32 * count, heads, blocks}, {32, heads_per_group, 1},
                         {{"T", q.dtype()}, {"BLOCKS", blocks}},
                         std::nullopt, false, {});
    auto out = second(partial, {{count, heads, width}}, {q.dtype()},
                      {1024 * count * heads, 1, 1}, {1024, 1, 1},
                      {{"T", q.dtype()}, {"BLOCKS", blocks}}, std::nullopt, false, {})[0];
    ++counts.calls;
    counts.rows += static_cast<uint64_t>(count);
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

} // namespace vf::glm_mla_decode_sdpa
