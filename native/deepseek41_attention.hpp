#pragma once

// DeepSeek-V4.1 GPU-native CSA2 attention:
//   - Metal kernels for exact FP8/FP4 PackedKV quantize/dequantize (zero CPU loops)
//   - Metal kernel for partial traditional RoPE + YaRN & output inverse RoPE
//   - Quantized-aware FP32 ratio-2 Compressor & pure GPU softmax pair pooling
//   - GPU Metal Indexer scorer + GPU uint64-key deterministic candidate block & Top-K selector
//   - GPU Metal Sparse Attention (SWA + Global + attn_sink FP32 online softmax)
//   - Opt-in Metal 4 NAX sparse prefill with FP32 reference tolerances
//   - Batched quantized grouped wo_a (no 64 MiB BF16 dequant expansion) + wo_b
//
// The default forward path stays lazy. CPU quant::* and select_* helpers
// support standalone unit tests and snapshot verification.

#include "metal_kernel.hpp"
#include "precision.hpp"
#include "row_contiguous.hpp"
#include "stream_sync.hpp"
#include "deepseek41_state.hpp"
#include "deepseek41_linear.hpp"
#include "deepseek41_quant.hpp"

#include <mlx/backend/metal/device.h>
#include <mlx/primitives.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vf::dsv41 {

namespace quant {

// Shared Metal device helpers matching official kernel.py bit-for-bit.
inline constexpr const char* kQuantMetalHeader = R"metal(
#include <metal_simdgroup>

inline uchar dsv41_f32_to_e4m3fn(float x) {
    const uint bits = as_type<uint>(x);
    const uchar sign = uchar((bits >> 24) & 0x80u);
    const uint abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits > 0x7F800000u) return uchar(sign | 0x7Fu);
    const float ax = as_type<float>(abs_bits);
    if (ax >= 448.0f) return uchar(sign | 0x7Eu);
    if (ax == 0.0f) return sign;
    if (ax < 0.015625f) {
        const float scaled = ax * 512.0f;
        const int q = int(rint(scaled));
        if (q >= 8) return uchar(sign | 0x08u);
        return uchar(sign | uchar(q & 7));
    }
    const int f32_exp = int((abs_bits >> 23) & 0xFFu) - 127;
    const uint f32_mant = abs_bits & 0x7FFFFFu;
    int e4_exp = f32_exp + 7;
    uint top = f32_mant >> 20;
    const uint rem = f32_mant & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (top & 1u) != 0u)) {
        ++top;
        if (top == 8u) { top = 0u; ++e4_exp; }
    }
    if (e4_exp > 15 || (e4_exp == 15 && top >= 7u)) return uchar(sign | 0x7Eu);
    return uchar(sign | (uchar(e4_exp) << 3) | uchar(top));
}

inline float dsv41_e4m3fn_to_f32(uchar b) {
    const uint sign_bit = (uint(b) & 0x80u) << 24;
    const uint mag = uint(b) & 0x7Fu;
    if (mag == 0x7Fu) return NAN;
    const uint exp = mag >> 3;
    const uint mant = mag & 0x7u;
    if (exp == 0u) {
        const float sub = float(mant) * 0.001953125f;
        return (sign_bit != 0u) ? -sub : sub;
    }
    return as_type<float>(sign_bit | ((exp + 120u) << 23) | (mant << 20));
}

inline uchar dsv41_f32_ceil_pow2_ue8m0(float x) {
    const uint bits = as_type<uint>(x);
    const int exp_x = int((bits >> 23) & 0xFFu);
    const uint man = bits & 0x7FFFFFu;
    const int e = (exp_x - 127) + (man != 0u ? 1 : 0);
    const int biased = clamp(e + 127, 0, 254);
    return uchar(biased);
}

inline float dsv41_ue8m0_to_f32(uchar b) {
    return (b == 0u) ? as_type<float>(0x00400000u) : as_type<float>(uint(b) << 23);
}

inline uchar dsv41_f32_to_e2m1fn(float x) {
    const uchar sign = signbit(x) ? 0x8u : 0x0u;
    const float ax = fabs(x);
    uchar code = 0u;
    if (ax <= 0.25f) code = 0u;
    else if (ax < 0.75f) code = 1u;
    else if (ax <= 1.25f) code = 2u;
    else if (ax < 1.75f) code = 3u;
    else if (ax <= 2.5f) code = 4u;
    else if (ax < 3.5f) code = 5u;
    else if (ax <= 5.0f) code = 6u;
    else code = 7u;
    return uchar(sign | code);
}

constant float kDsv41E2M1Lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float dsv41_e2m1fn_to_f32(uchar nibble) {
    return kDsv41E2M1Lut[nibble & 0xFu];
}

inline ulong dsv41_score_to_sort_key(float score, uint idx) {
    if (score == 0.0f) score = 0.0f;  // canonicalize -0.0 to +0.0
    const uint bits = as_type<uint>(score);
    const uint ord = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return (ulong(~ord) << 32) | ulong(idx);
}

// The high 16 bits of the sort key. They order BF16 scores and their low half follows from the sign.
inline uint dsv41_score_rank16(float score) {
    return uint(dsv41_score_to_sort_key(score, 0u) >> 48);
}
)metal";

// CPU scalar helpers (for unit test round-trip assertions).
inline uint8_t f32_to_e4m3fn(float x) {
    uint32_t bits = std::bit_cast<uint32_t>(x);
    const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits > 0x7F800000u) return static_cast<uint8_t>(sign | 0x7Fu);
    const float ax = std::bit_cast<float>(abs_bits);
    if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    if (ax == 0.0f) return sign;
    if (ax < 0.015625f) {
        const int q = static_cast<int>(std::nearbyint(ax * 512.0f));
        return q >= 8 ? static_cast<uint8_t>(sign | 0x08u) : static_cast<uint8_t>(sign | (q & 7));
    }
    const int f32_exp = static_cast<int>((abs_bits >> 23) & 0xFFu) - 127;
    const uint32_t f32_mant = abs_bits & 0x7FFFFFu;
    int e4_exp = f32_exp + 7;
    uint32_t top = f32_mant >> 20;
    const uint32_t rem = f32_mant & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (top & 1u) != 0u)) {
        ++top;
        if (top == 8u) { top = 0; ++e4_exp; }
    }
    if (e4_exp > 15 || (e4_exp == 15 && top >= 7u)) return static_cast<uint8_t>(sign | 0x7Eu);
    return static_cast<uint8_t>(sign | (static_cast<uint8_t>(e4_exp) << 3) | static_cast<uint8_t>(top));
}

inline float e4m3fn_to_f32(uint8_t b) {
    const uint32_t sign = (static_cast<uint32_t>(b) >> 7) & 1u;
    const uint32_t exp = (static_cast<uint32_t>(b) >> 3) & 0xFu;
    const uint32_t mant = static_cast<uint32_t>(b) & 0x7u;
    if (exp == 0xFu && mant == 0x7u) return std::numeric_limits<float>::quiet_NaN();
    float val = (exp == 0) ? std::ldexp(static_cast<float>(mant), -9)
                           : std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
    return sign ? -val : val;
}

inline uint8_t f32_to_e2m1fn(float x) {
    const uint8_t sign = std::signbit(x) ? 0x8u : 0x0u;
    const float ax = std::fabs(x);
    uint8_t code = 0;
    if (ax <= 0.25f) code = 0;
    else if (ax < 0.75f) code = 1;
    else if (ax <= 1.25f) code = 2;
    else if (ax < 1.75f) code = 3;
    else if (ax <= 2.5f) code = 4;
    else if (ax < 3.5f) code = 5;
    else if (ax <= 5.0f) code = 6;
    else code = 7;
    return static_cast<uint8_t>(sign | code);
}

inline float e2m1fn_to_f32(uint8_t nibble) {
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float mag = kLut[nibble & 0x7u];
    return (nibble & 0x8u) ? -mag : mag;
}

inline uint8_t f32_ceil_pow2_ue8m0(float x) {
    const uint32_t bits = std::bit_cast<uint32_t>(x);
    const int exp_x = static_cast<int>((bits >> 23) & 0xFFu);
    const uint32_t man = bits & 0x7FFFFFu;
    const int e = (exp_x - 127) + (man != 0u ? 1 : 0);
    return static_cast<uint8_t>(std::clamp(e + 127, 0, 254));
}

inline float ue8m0_to_f32(uint8_t b) {
    return (b == 0u) ? std::bit_cast<float>(0x00400000u)
                     : std::bit_cast<float>(static_cast<uint32_t>(b) << 23);
}

inline void pack_fp4_e4m3_row(const mx::bfloat16_t* src, int dim, int gs, uint8_t* dst) {
    const int groups = dim / gs;
    uint8_t* data_out = dst;
    uint8_t* scale_out = dst + (dim / 2);
    const float kMinAmax = 6.0f * std::ldexp(1.0f, -9);
    for (int g = 0; g < groups; ++g) {
        const int base = g * gs;
        float amax = kMinAmax;
        for (int j = 0; j < gs; ++j) amax = std::max(amax, std::fabs(static_cast<float>(src[base + j])));
        const uint8_t sc_u8 = f32_to_e4m3fn(amax / 6.0f);
        const float sc = e4m3fn_to_f32(sc_u8);
        scale_out[g] = sc_u8;
        for (int j = 0; j < gs; j += 2) {
            const uint8_t n0 = f32_to_e2m1fn(std::clamp(static_cast<float>(src[base + j]) / sc, -6.0f, 6.0f));
            const uint8_t n1 = f32_to_e2m1fn(std::clamp(static_cast<float>(src[base + j + 1]) / sc, -6.0f, 6.0f));
            data_out[(base + j) / 2] = static_cast<uint8_t>((n0 & 0xFu) | ((n1 & 0xFu) << 4));
        }
    }
}

inline void unpack_fp4_e4m3_row(const uint8_t* src, int dim, int gs, mx::bfloat16_t* dst) {
    const int groups = dim / gs;
    const uint8_t* data_in = src;
    const uint8_t* scale_in = src + (dim / 2);
    for (int g = 0; g < groups; ++g) {
        const float sc = e4m3fn_to_f32(scale_in[g]);
        const int base = g * gs;
        for (int j = 0; j < gs; j += 2) {
            const uint8_t packed = data_in[(base + j) / 2];
            dst[base + j] = mx::bfloat16_t(e2m1fn_to_f32(packed & 0xFu) * sc);
            dst[base + j + 1] = mx::bfloat16_t(e2m1fn_to_f32((packed >> 4) & 0xFu) * sc);
        }
    }
}

// GPU Metal kernel: pack [N, D] bf16 -> [N, D + D/gs] uint8 (FP8 E4M3 + UE8M0).
inline Array pack_fp8_ue8m0_gpu(const Array& x, int gs = 32) {
    auto cont = mx::contiguous(x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16));
    const int rows = cont.shape(0);
    const int dim = cont.shape(1);
    const int groups = dim / gs;
    const int stride = dim + groups;
    const int total_g = rows * groups;

    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_pack_fp8_ue8m0",
        {"x", "total_g"},
        {"out"},
        R"metal(
        const uint gid = thread_position_in_grid.x;
        if (gid >= uint(total_g)) return;
        const uint row = gid / GROUPS;
        const uint g = gid % GROUPS;
        const uint src_base = row * DIM + g * GS;
        const uint dst_base = row * STRIDE;
        float amax = 1e-4f;
        for (uint j = 0; j < GS; ++j) {
            amax = max(amax, fabs(float(x[src_base + j])));
        }
        const uchar sc_u8 = dsv41_f32_ceil_pow2_ue8m0(amax * (1.0f / 448.0f));
        const float sc = dsv41_ue8m0_to_f32(sc_u8);
        out[dst_base + DIM + g] = sc_u8;
        for (uint j = 0; j < GS; ++j) {
            const float q = clamp(float(x[src_base + j]) / sc, -448.0f, 448.0f);
            out[dst_base + g * GS + j] = dsv41_f32_to_e4m3fn(q);
        }
        )metal",
        kQuantMetalHeader);

    return kernel({cont, Array(total_g, mx::int32)},
                  {{rows, stride}}, {mx::uint8},
                  {((total_g + 127) / 128) * 128, 1, 1}, {128, 1, 1},
                  {{"DIM", dim}, {"GS", gs}, {"GROUPS", groups}, {"STRIDE", stride}},
                  std::nullopt, false, {})[0];
}

// GPU Metal kernel: pack [N, D] bf16 -> [N, D/2 + D/gs] uint8 (FP4 E2M1 + E4M3).
inline Array pack_fp4_e4m3_gpu(const Array& x, int gs = 16) {
    auto cont = mx::contiguous(x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16));
    const int rows = cont.shape(0);
    const int dim = cont.shape(1);
    const int groups = dim / gs;
    const int stride = dim / 2 + groups;
    const int total_g = rows * groups;

    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_pack_fp4_e4m3",
        {"x", "total_g"},
        {"out"},
        R"metal(
        const uint gid = thread_position_in_grid.x;
        if (gid >= uint(total_g)) return;
        const uint row = gid / GROUPS;
        const uint g = gid % GROUPS;
        const uint src_base = row * DIM + g * GS;
        const uint dst_base = row * STRIDE;
        float amax = 6.0f * ldexp(1.0f, -9);
        for (uint j = 0; j < GS; ++j) {
            amax = max(amax, fabs(float(x[src_base + j])));
        }
        const uchar sc_u8 = dsv41_f32_to_e4m3fn(amax / 6.0f);
        const float sc = dsv41_e4m3fn_to_f32(sc_u8);
        out[dst_base + (DIM / 2) + g] = sc_u8;
        for (uint j = 0; j < GS; j += 2) {
            const uchar n0 = dsv41_f32_to_e2m1fn(clamp(float(x[src_base + j]) / sc, -6.0f, 6.0f));
            const uchar n1 = dsv41_f32_to_e2m1fn(clamp(float(x[src_base + j + 1]) / sc, -6.0f, 6.0f));
            out[dst_base + (g * GS + j) / 2] = uchar((n0 & 0xFu) | ((n1 & 0xFu) << 4));
        }
        )metal",
        kQuantMetalHeader);

    return kernel({cont, Array(total_g, mx::int32)},
                  {{rows, stride}}, {mx::uint8},
                  {((total_g + 127) / 128) * 128, 1, 1}, {128, 1, 1},
                  {{"DIM", dim}, {"GS", gs}, {"GROUPS", groups}, {"STRIDE", stride}},
                  std::nullopt, false, {})[0];
}

// GPU Metal kernel: pack [N, D] bf16 -> [N, D/2 + D/gs] uint8 (FP4 E2M1 + UE8M0).
inline Array pack_fp4_ue8m0_gpu(const Array& x, int gs = 32) {
    auto cont = mx::contiguous(x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16));
    const int rows = cont.shape(0);
    const int dim = cont.shape(1);
    const int groups = dim / gs;
    const int stride = dim / 2 + groups;
    const int total_g = rows * groups;

    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_pack_fp4_ue8m0",
        {"x", "total_g"},
        {"out"},
        R"metal(
        const uint gid = thread_position_in_grid.x;
        if (gid >= uint(total_g)) return;
        const uint row = gid / GROUPS;
        const uint g = gid % GROUPS;
        const uint src_base = row * DIM + g * GS;
        const uint dst_base = row * STRIDE;
        float amax = 6.0f * ldexp(1.0f, -126);
        for (uint j = 0; j < GS; ++j) {
            amax = max(amax, fabs(float(x[src_base + j])));
        }
        const uchar sc_u8 = dsv41_f32_ceil_pow2_ue8m0(amax * (1.0f / 6.0f));
        const float sc = dsv41_ue8m0_to_f32(sc_u8);
        out[dst_base + (DIM / 2) + g] = sc_u8;
        for (uint j = 0; j < GS; j += 2) {
            const uchar n0 = dsv41_f32_to_e2m1fn(clamp(float(x[src_base + j]) / sc, -6.0f, 6.0f));
            const uchar n1 = dsv41_f32_to_e2m1fn(clamp(float(x[src_base + j + 1]) / sc, -6.0f, 6.0f));
            out[dst_base + (g * GS + j) / 2] = uchar((n0 & 0xFu) | ((n1 & 0xFu) << 4));
        }
        )metal",
        kQuantMetalHeader);

    return kernel({cont, Array(total_g, mx::int32)},
                  {{rows, stride}}, {mx::uint8},
                  {((total_g + 127) / 128) * 128, 1, 1}, {128, 1, 1},
                  {{"DIM", dim}, {"GS", gs}, {"GROUPS", groups}, {"STRIDE", stride}},
                  std::nullopt, false, {})[0];
}

// GPU Metal kernel: fused FP8 UE8M0 quant+dequant back to BF16 (act_quant inplace=True).
// Uses vectorized bfloat4 8-lane SIMD shuffle reduction for aligned gs==32 (4 groups/simdgroup)
// and 32-lane simd_max fallback for non-32 or unaligned tail shapes, bit-exact with serial scan.
inline Array act_quant_bf16_gpu(const Array& x, int gs = 32) {
    auto cont = mx::contiguous(x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16));
    const int dim = cont.shape(-1);
    const int rows = dim > 0 ? static_cast<int>(cont.size() / static_cast<size_t>(dim)) : 0;
    if (rows == 0 || dim == 0) return cont;
    const int groups = (dim + gs - 1) / gs;
    const int total_g = rows * groups;
    const bool aligned = (dim % gs) == 0;
    auto flat = mx::reshape(cont, {rows, dim});

    if (aligned && gs == 32) {
        static const auto kernel_gs32 = vf::metal_kernel(
            "vf_dsv41_act_quant_bf16_simd32",
            {"x", "total_g"},
            {"out"},
            R"metal(
            const uint tid = thread_position_in_grid.x;
            const uint gid = tid >> 3;
            if (gid >= uint(total_g)) return;
            const uint sub_lane = tid & 7u;
            const device packed_bfloat4* x4 = reinterpret_cast<const device packed_bfloat4*>(x);
            device bfloat4* out4 = reinterpret_cast<device bfloat4*>(out);
            const uint idx4 = (gid << 3) + sub_lane;
            const bfloat4 v4 = bfloat4(x4[idx4]);
            const float v0 = float(v4.x);
            const float v1 = float(v4.y);
            const float v2 = float(v4.z);
            const float v3 = float(v4.w);
            float amax = 1e-4f;
            amax = max(amax, fabs(v0));
            amax = max(amax, fabs(v1));
            amax = max(amax, fabs(v2));
            amax = max(amax, fabs(v3));
            amax = max(amax, simd_shuffle_xor(amax, 1u));
            amax = max(amax, simd_shuffle_xor(amax, 2u));
            amax = max(amax, simd_shuffle_xor(amax, 4u));
            const uchar sc_u8 = dsv41_f32_ceil_pow2_ue8m0(amax * (1.0f / 448.0f));
            const float sc = dsv41_ue8m0_to_f32(sc_u8);
            const uchar q0 = dsv41_f32_to_e4m3fn(clamp(v0 / sc, -448.0f, 448.0f));
            const uchar q1 = dsv41_f32_to_e4m3fn(clamp(v1 / sc, -448.0f, 448.0f));
            const uchar q2 = dsv41_f32_to_e4m3fn(clamp(v2 / sc, -448.0f, 448.0f));
            const uchar q3 = dsv41_f32_to_e4m3fn(clamp(v3 / sc, -448.0f, 448.0f));
            out4[idx4] = bfloat4(bfloat(dsv41_e4m3fn_to_f32(q0) * sc),
                                 bfloat(dsv41_e4m3fn_to_f32(q1) * sc),
                                 bfloat(dsv41_e4m3fn_to_f32(q2) * sc),
                                 bfloat(dsv41_e4m3fn_to_f32(q3) * sc));
            )metal",
            kQuantMetalHeader);

        const int threads = ((total_g + 31) / 32) * 256;
        auto y = kernel_gs32({flat, Array(total_g, mx::int32)},
                             {{rows, dim}}, {mx::bfloat16},
                             {threads, 1, 1}, {256, 1, 1},
                             {}, std::nullopt, false, {})[0];
        return mx::reshape(std::move(y), cont.shape());
    }

    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_act_quant_bf16_simd",
        {"x", "total_g"},
        {"out"},
        R"metal(
        const uint gid = thread_position_in_grid.x >> 5;
        if (gid >= uint(total_g)) return;
        const uint lane = thread_index_in_simdgroup;
        if (ALIGNED != 0) {
            const uint base = gid * GS;
            float local_max = 1e-4f;
            for (uint j = lane; j < GS; j += 32u) {
                local_max = max(local_max, fabs(float(x[base + j])));
            }
            const float amax = simd_max(local_max);
            const uchar sc_u8 = dsv41_f32_ceil_pow2_ue8m0(amax * (1.0f / 448.0f));
            const float sc = dsv41_ue8m0_to_f32(sc_u8);
            for (uint j = lane; j < GS; j += 32u) {
                const uchar q = dsv41_f32_to_e4m3fn(clamp(float(x[base + j]) / sc, -448.0f, 448.0f));
                out[base + j] = bfloat(dsv41_e4m3fn_to_f32(q) * sc);
            }
        } else {
            const uint row = gid / GROUPS;
            const uint g = gid % GROUPS;
            const uint col_base = g * GS;
            const uint group_len = min(uint(GS), uint(DIM) - col_base);
            const uint base = row * DIM + col_base;
            float local_max = 1e-4f;
            for (uint j = lane; j < group_len; j += 32u) {
                local_max = max(local_max, fabs(float(x[base + j])));
            }
            const float amax = simd_max(local_max);
            const uchar sc_u8 = dsv41_f32_ceil_pow2_ue8m0(amax * (1.0f / 448.0f));
            const float sc = dsv41_ue8m0_to_f32(sc_u8);
            for (uint j = lane; j < group_len; j += 32u) {
                const uchar q = dsv41_f32_to_e4m3fn(clamp(float(x[base + j]) / sc, -448.0f, 448.0f));
                out[base + j] = bfloat(dsv41_e4m3fn_to_f32(q) * sc);
            }
        }
        )metal",
        kQuantMetalHeader);

    const int threads = ((total_g + 3) / 4) * 128;
    auto y = kernel({flat, Array(total_g, mx::int32)},
                    {{rows, dim}}, {mx::bfloat16},
                    {threads, 1, 1}, {128, 1, 1},
                    {{"GS", gs},
                     {"ALIGNED", aligned ? 1 : 0},
                     {"DIM", aligned ? 1 : dim},
                     {"GROUPS", aligned ? 1 : groups}},
                    std::nullopt, false, {})[0];
    return mx::reshape(std::move(y), cont.shape());
}

// GPU Metal kernel: fused FP4 UE8M0 quant+dequant back to BF16 (Indexer Q).
inline Array fp4_ue8m0_bf16_gpu(const Array& x, int gs = 32) {
    auto cont = mx::contiguous(x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16));
    const int dim = cont.shape(-1);
    const int rows = static_cast<int>(cont.size() / static_cast<size_t>(dim));
    const int groups = dim / gs;
    const int total_g = rows * groups;
    auto flat = mx::reshape(cont, {rows, dim});

    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_fp4_ue8m0_bf16",
        {"x", "total_g"},
        {"out"},
        R"metal(
        const uint gid = thread_position_in_grid.x;
        if (gid >= uint(total_g)) return;
        const uint base = gid * GS;
        float amax = 6.0f * ldexp(1.0f, -126);
        for (uint j = 0; j < GS; ++j) {
            amax = max(amax, fabs(float(x[base + j])));
        }
        const uchar sc_u8 = dsv41_f32_ceil_pow2_ue8m0(amax * (1.0f / 6.0f));
        const float sc = dsv41_ue8m0_to_f32(sc_u8);
        for (uint j = 0; j < GS; ++j) {
            const uchar q = dsv41_f32_to_e2m1fn(clamp(float(x[base + j]) / sc, -6.0f, 6.0f));
            out[base + j] = bfloat(dsv41_e2m1fn_to_f32(q) * sc);
        }
        )metal",
        kQuantMetalHeader);

    auto y = kernel({flat, Array(total_g, mx::int32)},
                    {{rows, dim}}, {mx::bfloat16},
                    {((total_g + 127) / 128) * 128, 1, 1}, {128, 1, 1},
                    {{"GS", gs}}, std::nullopt, false, {})[0];
    return mx::reshape(std::move(y), cont.shape());
}

}  // namespace quant

namespace rope {

inline std::vector<float> compute_inv_freqs(int rope_dim, float base, int original_seq_len,
                                            float factor, int beta_fast, int beta_slow) {
    const int half = rope_dim / 2;
    std::vector<float> freqs(static_cast<size_t>(half));
    for (int i = 0; i < half; ++i) {
        const float exponent = static_cast<float>(2 * i) / static_cast<float>(rope_dim);
        freqs[static_cast<size_t>(i)] = 1.0f / std::pow(base, exponent);
    }
    if (original_seq_len > 0) {
        constexpr double kTwoPi = 6.283185307179586476925286766559;
        auto corrected_dim = [&](double rotations) -> double {
            return static_cast<double>(rope_dim) *
                   std::log(static_cast<double>(original_seq_len) / (rotations * kTwoPi)) /
                   (2.0 * std::log(static_cast<double>(base)));
        };
        const int low = std::max(static_cast<int>(std::floor(corrected_dim(beta_fast))), 0);
        const int high = std::min(static_cast<int>(std::ceil(corrected_dim(beta_slow))), rope_dim - 1);
        const float denom = std::max(static_cast<float>(high - low), 1e-3f);
        for (int i = 0; i < half; ++i) {
            const float ramp = std::clamp((static_cast<float>(i) - static_cast<float>(low)) / denom, 0.0f, 1.0f);
            const float smooth = 1.0f - ramp;
            const float f = freqs[static_cast<size_t>(i)];
            freqs[static_cast<size_t>(i)] = (f / factor) * (1.0f - smooth) + f * smooth;
        }
    }
    return freqs;
}

inline Array inv_freqs_array(const std::vector<float>& freqs) {
    auto buf = mx::allocator::malloc(freqs.size() * sizeof(float));
    std::memcpy(buf.buffer().raw_ptr(), freqs.data(), freqs.size() * sizeof(float));
    return Array(std::move(buf), {static_cast<int>(freqs.size())}, mx::float32);
}

inline Array inv_freqs_gpu(const Config& cfg, bool compressed) {
    const auto freqs = compressed
                           ? compute_inv_freqs(cfg.rope_head_dim, cfg.compress_rope_theta,
                                               cfg.original_max_position_embeddings, cfg.rope_factor,
                                               cfg.beta_fast, cfg.beta_slow)
                           : compute_inv_freqs(cfg.rope_head_dim, cfg.rope_theta, 0, 1.0f,
                                               cfg.beta_fast, cfg.beta_slow);
    return inv_freqs_array(freqs);
}

inline Array layer_inv_freqs_gpu(const Config& cfg, int layer) {
    return inv_freqs_gpu(cfg, cfg.compress_ratio(layer) > 0);
}

struct LayerInvFreqs {
    Array regular;
    Array compressed;

    explicit LayerInvFreqs(const Config& cfg)
        : regular(inv_freqs_gpu(cfg, false)), compressed(inv_freqs_gpu(cfg, true)) {}

    const Array& for_ratio(int ratio) const { return ratio > 0 ? compressed : regular; }
};

// GPU Metal kernel: partial traditional RoPE (or conjugate inverse) on last `rope_dim` channels.
// Handles both [N, D] and [N, H, D] bf16 arrays with linear positions `start_pos + t * stride_pos`.
inline Array apply_partial_traditional_gpu(const Array& x,
                                           const Array& inv_freqs,
                                           int start_pos,
                                           int pos_stride,
                                           int rope_dim,
                                           bool inverse = false) {
    auto cont = mx::contiguous(x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16));
    const int ndim = cont.ndim();
    if (ndim != 2 && ndim != 3) {
        throw std::invalid_argument("apply_partial_traditional_gpu expects 2D or 3D array");
    }
    const int n = cont.shape(0);
    const int heads = (ndim == 3) ? cont.shape(1) : 1;
    const int dim = cont.shape(-1);
    const int nope_dim = dim - rope_dim;
    const int total_pairs = n * heads * (dim / 2);
    if (total_pairs == 0) {
        return cont;
    }

    if (mx::default_device() == mx::Device::gpu && mx::metal::is_available() &&
        (dim % 4) == 0 && (nope_dim % 4) == 0 && (rope_dim % 4) == 0) {
        const int total_quads = n * heads * (dim / 4);
        static const auto vec_kernel = vf::metal_kernel(
            "vf_dsv41_partial_rope_vec4",
            {"x", "inv_freqs", "params"},
            {"out"},
            R"metal(
            const uint qid = thread_position_in_grid.x;
            const uint total_quads = uint(params[0]);
            if (qid >= total_quads) return;
            const uint quad_dim = DIM / 4;
            const uint nope_quads = NOPE_DIM / 4;
            const uint quad_in_head = qid % quad_dim;
            const uint tmp = qid / quad_dim;
            const uint t = tmp / HEADS;
            const uint elem = qid * 4;
            if (quad_in_head < nope_quads) {
                *(device packed_bfloat4*)(out + elem) = *(const device packed_bfloat4*)(x + elem);
                return;
            }
            const uint rp0 = (quad_in_head - nope_quads) * 2u;
            const float pos = float(params[1] + int(t) * params[2]);
            const packed_bfloat4 v = *(const device packed_bfloat4*)(x + elem);
            const float a0 = pos * inv_freqs[rp0];
            const float c0 = cos(a0);
            const float s0 = (params[3] != 0) ? -sin(a0) : sin(a0);
            const float a1 = pos * inv_freqs[rp0 + 1u];
            const float c1 = cos(a1);
            const float s1 = (params[3] != 0) ? -sin(a1) : sin(a1);
            const float re0 = float(v.x);
            const float im0 = float(v.y);
            const float re1 = float(v.z);
            const float im1 = float(v.w);
            *(device packed_bfloat4*)(out + elem) = packed_bfloat4(
                bfloat(re0 * c0 - im0 * s0),
                bfloat(re0 * s0 + im0 * c0),
                bfloat(re1 * c1 - im1 * s1),
                bfloat(re1 * s1 + im1 * c1));
            )metal");

        std::array<int32_t, 4> pvals{total_quads, start_pos, pos_stride, inverse ? 1 : 0};
        auto pbuf = mx::allocator::malloc(sizeof(pvals));
        std::memcpy(pbuf.buffer().raw_ptr(), pvals.data(), sizeof(pvals));
        Array params(std::move(pbuf), {4}, mx::int32);

        auto flat = mx::reshape(cont, {n * heads * dim});
        auto out = vec_kernel({flat, inv_freqs, params},
                              {{n * heads * dim}}, {mx::bfloat16},
                              {((total_quads + 127) / 128) * 128, 1, 1}, {128, 1, 1},
                              {{"DIM", dim}, {"NOPE_DIM", nope_dim}, {"HEADS", heads}},
                              std::nullopt, false, {})[0];
        return mx::reshape(std::move(out), cont.shape());
    }

    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_partial_rope",
        {"x", "inv_freqs", "params"},
        {"out"},
        R"metal(
        const uint pid = thread_position_in_grid.x;
        const uint total_pairs = uint(params[0]);
        if (pid >= total_pairs) return;
        const uint half_dim = DIM / 2;
        const uint nope_pairs = NOPE_DIM / 2;
        const uint pair_in_head = pid % half_dim;
        const uint tmp = pid / half_dim;
        const uint t = tmp / HEADS;
        const uint elem = pid * 2;
        if (pair_in_head < nope_pairs) {
            out[elem] = x[elem];
            out[elem + 1] = x[elem + 1];
            return;
        }
        const uint rp = pair_in_head - nope_pairs;
        const float pos = float(params[1] + int(t) * params[2]);
        const float angle = pos * inv_freqs[rp];
        const float c = cos(angle);
        const float s = (params[3] != 0) ? -sin(angle) : sin(angle);
        const float re = float(x[elem]);
        const float im = float(x[elem + 1]);
        out[elem] = bfloat(re * c - im * s);
        out[elem + 1] = bfloat(re * s + im * c);
        )metal");

    std::array<int32_t, 4> pvals{total_pairs, start_pos, pos_stride, inverse ? 1 : 0};
    auto pbuf = mx::allocator::malloc(sizeof(pvals));
    std::memcpy(pbuf.buffer().raw_ptr(), pvals.data(), sizeof(pvals));
    Array params(std::move(pbuf), {4}, mx::int32);

    auto flat = mx::reshape(cont, {n * heads * dim});
    auto out = kernel({flat, inv_freqs, params},
                      {{n * heads * dim}}, {mx::bfloat16},
                      {((total_pairs + 127) / 128) * 128, 1, 1}, {128, 1, 1},
                      {{"DIM", dim}, {"NOPE_DIM", nope_dim}, {"HEADS", heads}},
                      std::nullopt, false, {})[0];
    return mx::reshape(std::move(out), cont.shape());
}

// Use an explicit position for each row of a decode cohort.
inline Array apply_partial_traditional_gpu(const Array& x,
                                           const Array& inv_freqs,
                                           const Array& positions,
                                           int rope_dim,
                                           bool inverse = false) {
    auto cont = mx::contiguous(x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16));
    const int n = cont.shape(0);
    const int heads = (cont.ndim() == 3) ? cont.shape(1) : 1;
    const int dim = cont.shape(-1);
    const int nope_dim = dim - rope_dim;
    const int total_pairs = n * heads * (dim / 2);
    if (total_pairs == 0) {
        return cont;
    }

    if (mx::default_device() == mx::Device::gpu && mx::metal::is_available() &&
        (dim % 4) == 0 && (nope_dim % 4) == 0 && (rope_dim % 4) == 0) {
        const int total_quads = n * heads * (dim / 4);
        static const auto vec_kernel = vf::metal_kernel(
            "vf_dsv41_partial_rope_pos_vec4",
            {"x", "inv_freqs", "positions", "params"},
            {"out"},
            R"metal(
            const uint qid = thread_position_in_grid.x;
            const uint total_quads = uint(params[0]);
            if (qid >= total_quads) return;
            const uint quad_dim = DIM / 4;
            const uint nope_quads = NOPE_DIM / 4;
            const uint quad_in_head = qid % quad_dim;
            const uint tmp = qid / quad_dim;
            const uint t = tmp / HEADS;
            const uint elem = qid * 4;
            if (quad_in_head < nope_quads) {
                *(device packed_bfloat4*)(out + elem) = *(const device packed_bfloat4*)(x + elem);
                return;
            }
            const uint rp0 = (quad_in_head - nope_quads) * 2u;
            const float pos = float(positions[t]);
            const packed_bfloat4 v = *(const device packed_bfloat4*)(x + elem);
            const float a0 = pos * inv_freqs[rp0];
            const float c0 = cos(a0);
            const float s0 = (params[1] != 0) ? -sin(a0) : sin(a0);
            const float a1 = pos * inv_freqs[rp0 + 1u];
            const float c1 = cos(a1);
            const float s1 = (params[1] != 0) ? -sin(a1) : sin(a1);
            const float re0 = float(v.x);
            const float im0 = float(v.y);
            const float re1 = float(v.z);
            const float im1 = float(v.w);
            *(device packed_bfloat4*)(out + elem) = packed_bfloat4(
                bfloat(re0 * c0 - im0 * s0),
                bfloat(re0 * s0 + im0 * c0),
                bfloat(re1 * c1 - im1 * s1),
                bfloat(re1 * s1 + im1 * c1));
            )metal");

        std::array<int32_t, 2> pvals{total_quads, inverse ? 1 : 0};
        auto pbuf = mx::allocator::malloc(sizeof(pvals));
        std::memcpy(pbuf.buffer().raw_ptr(), pvals.data(), sizeof(pvals));
        Array params(std::move(pbuf), {2}, mx::int32);

        auto flat = mx::reshape(cont, {n * heads * dim});
        auto out = vec_kernel({flat, inv_freqs, positions, params},
                              {{n * heads * dim}}, {mx::bfloat16},
                              {((total_quads + 127) / 128) * 128, 1, 1}, {128, 1, 1},
                              {{"DIM", dim}, {"NOPE_DIM", nope_dim}, {"HEADS", heads}},
                              std::nullopt, false, {})[0];
        return mx::reshape(std::move(out), cont.shape());
    }

    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_partial_rope_pos",
        {"x", "inv_freqs", "positions", "params"},
        {"out"},
        R"metal(
        const uint pid = thread_position_in_grid.x;
        const uint total_pairs = uint(params[0]);
        if (pid >= total_pairs) return;
        const uint half_dim = DIM / 2;
        const uint nope_pairs = NOPE_DIM / 2;
        const uint pair_in_head = pid % half_dim;
        const uint tmp = pid / half_dim;
        const uint t = tmp / HEADS;
        const uint elem = pid * 2;
        if (pair_in_head < nope_pairs) {
            out[elem] = x[elem];
            out[elem + 1] = x[elem + 1];
            return;
        }
        const uint rp = pair_in_head - nope_pairs;
        const float pos = float(positions[t]);
        const float angle = pos * inv_freqs[rp];
        const float c = cos(angle);
        const float s = (params[1] != 0) ? -sin(angle) : sin(angle);
        const float re = float(x[elem]);
        const float im = float(x[elem + 1]);
        out[elem] = bfloat(re * c - im * s);
        out[elem + 1] = bfloat(re * s + im * c);
        )metal");

    std::array<int32_t, 2> pvals{total_pairs, inverse ? 1 : 0};
    auto pbuf = mx::allocator::malloc(sizeof(pvals));
    std::memcpy(pbuf.buffer().raw_ptr(), pvals.data(), sizeof(pvals));
    Array params(std::move(pbuf), {2}, mx::int32);

    auto flat = mx::reshape(cont, {n * heads * dim});
    auto out = kernel({flat, inv_freqs, positions, params},
                      {{n * heads * dim}}, {mx::bfloat16},
                      {((total_pairs + 127) / 128) * 128, 1, 1}, {128, 1, 1},
                      {{"DIM", dim}, {"NOPE_DIM", nope_dim}, {"HEADS", heads}},
                      std::nullopt, false, {})[0];
    return mx::reshape(std::move(out), cont.shape());
}

// Forward partial RoPE of query rows that writes only the last `rope_dim` channels of each head
// in place when the input buffer is donatable. Otherwise it copies the NOPE channels first and
// reads strided inputs through their strides. The input is [N, H, D] or the [N, H * D]
// projection itself, which a reshape view would keep from being donated. Each rotated value
// matches `vf_dsv41_partial_rope_pos_vec4` bit for bit.
class QTailRopePrimitive : public mx::Primitive {
public:
    QTailRopePrimitive(mx::Stream stream, int heads, int dim, int nope_dim)
        : Primitive(stream), heads_(heads), dim_(dim), nope_dim_(nope_dim) {}

    void eval_cpu(const std::vector<Array>&, std::vector<Array>&) override {
        throw std::runtime_error("QTailRopePrimitive requires Metal");
    }

    void eval_gpu(const std::vector<Array>& inputs, std::vector<Array>& outputs) override {
        auto& out = outputs[0];
        const auto& q = inputs[0];
        const bool donate = q.flags().row_contiguous && q.is_donatable();
        if (donate) {
            // A flat [N, H * D] input carries 2D strides and flags, so give the 3D output its own.
            const int64_t row = int64_t(heads_) * dim_;
            auto flags = q.flags();
            const int max_dim = std::max({q.shape(0), heads_, dim_});
            flags.col_contiguous = out.size() <= 1 || out.size() == static_cast<size_t>(max_dim);
            out.copy_shared_buffer(q, {row, int64_t(dim_), 1}, flags, q.data_size());
        } else {
            out.set_data(mx::allocator::malloc(out.nbytes()));
        }
        const int rows = q.shape(0);
        const int quads_per_head = (donate ? dim_ - nope_dim_ : dim_) / 4;
        const uint32_t total = static_cast<uint32_t>(rows) * static_cast<uint32_t>(heads_) *
                               static_cast<uint32_t>(quads_per_head);
        if (total == 0u) return;
        const auto& st = q.strides();
        const std::array<int64_t, 3> strides = q.ndim() == 3
            ? std::array<int64_t, 3>{st[0], st[1], st[2]}
            : std::array<int64_t, 3>{st[0], st[1] * dim_, st[1]};
        auto& d = mx::metal::device(stream().device);
        auto& encoder = mx::metal::get_command_encoder(stream());
        auto* lib = library(d, heads_, dim_, nope_dim_);
        if (donate) {
            // The donated buffer binds once as a read-write argument.
            encoder.set_compute_pipeline_state(d.get_kernel("q_tail_rope", lib));
            encoder.set_output_array(out, 0);
            encoder.set_input_array(inputs[1], 1);
            encoder.set_input_array(inputs[2], 2);
            encoder.set_bytes(total, 3);
        } else {
            encoder.set_compute_pipeline_state(d.get_kernel("q_rope_copy", lib));
            encoder.set_input_array(q, 0);
            encoder.set_input_array(inputs[1], 1);
            encoder.set_input_array(inputs[2], 2);
            encoder.set_output_array(out, 3);
            encoder.set_bytes(total, 4);
            encoder.set_bytes(strides.data(), strides.size(), 5);
        }
        encoder.dispatch_threads(MTL::Size(total, 1, 1), MTL::Size(128, 1, 1));
    }

    DEFINE_NAME(Dsv41QTailRope)

    std::vector<mx::Shape> output_shapes(const std::vector<Array>& inputs) override {
        return {{inputs[0].shape(0), heads_, dim_}};
    }

    bool is_equivalent(const Primitive& other) const override {
        const auto& rhs = static_cast<const QTailRopePrimitive&>(other);
        return heads_ == rhs.heads_ && dim_ == rhs.dim_ && nope_dim_ == rhs.nope_dim_;
    }

private:
    static MTL::Library* library(mx::metal::Device& device, int heads, int dim, int nope_dim) {
        const std::string name = "vf_dsv41_q_tail_rope_" + std::to_string(heads) + "_" + std::to_string(dim) +
                                 "_" + std::to_string(nope_dim);
        return device.get_library(name, [&] {
            std::string src = "#include <metal_stdlib>\nusing namespace metal;\n";
            src += "constant constexpr uint DIM = " + std::to_string(dim) + "u;\n";
            src += "constant constexpr uint NOPE_DIM = " + std::to_string(nope_dim) + "u;\n";
            src += "constant constexpr uint HEADS = " + std::to_string(heads) + "u;\n";
            src += R"metal(
inline packed_bfloat4 q_rope_quad(const packed_bfloat4 v, const device float* inv_freqs, float pos,
                                  uint quad_in_head) {
    const uint rp0 = (quad_in_head - NOPE_DIM / 4) * 2u;
    const float a0 = pos * inv_freqs[rp0];
    const float c0 = cos(a0);
    const float s0 = sin(a0);
    const float a1 = pos * inv_freqs[rp0 + 1u];
    const float c1 = cos(a1);
    const float s1 = sin(a1);
    const float re0 = float(v.x);
    const float im0 = float(v.y);
    const float re1 = float(v.z);
    const float im1 = float(v.w);
    return packed_bfloat4(
        bfloat(re0 * c0 - im0 * s0),
        bfloat(re0 * s0 + im0 * c0),
        bfloat(re1 * c1 - im1 * s1),
        bfloat(re1 * s1 + im1 * c1));
}

kernel void q_tail_rope(
    device bfloat* q [[buffer(0)]],
    const device float* inv_freqs [[buffer(1)]],
    const device int* positions [[buffer(2)]],
    const constant uint& total [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= total) return;
    constexpr uint tail_quads = (DIM - NOPE_DIM) / 4;
    const uint quad_in_head = NOPE_DIM / 4 + gid % tail_quads;
    const uint head_row = gid / tail_quads;
    const size_t elem = size_t(head_row) * DIM + quad_in_head * 4;
    *(device packed_bfloat4*)(q + elem) = q_rope_quad(
        *(const device packed_bfloat4*)(q + elem), inv_freqs, float(positions[head_row / HEADS]), quad_in_head);
}

kernel void q_rope_copy(
    const device bfloat* x [[buffer(0)]],
    const device float* inv_freqs [[buffer(1)]],
    const device int* positions [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    const constant uint& total [[buffer(4)]],
    const constant int64_t* strides [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= total) return;
    const uint quad_in_head = gid % (DIM / 4);
    const uint head_row = gid / (DIM / 4);
    const uint t = head_row / HEADS;
    const int64_t src = int64_t(t) * strides[0] + int64_t(head_row % HEADS) * strides[1] +
                        int64_t(quad_in_head * 4) * strides[2];
    const packed_bfloat4 v(x[src], x[src + strides[2]], x[src + 2 * strides[2]], x[src + 3 * strides[2]]);
    *(device packed_bfloat4*)(out + size_t(gid) * 4) =
        quad_in_head < NOPE_DIM / 4 ? v : q_rope_quad(v, inv_freqs, float(positions[t]), quad_in_head);
}
)metal";
            return src;
        });
    }

    int heads_;
    int dim_;
    int nope_dim_;
};

// Forward partial RoPE of query rows [N, H, D], or of their [N, H * D] projection, with one
// position per row. The result is [N, H, D]. A donatable input is rotated in place, so only the
// `rope_dim` tail of each head moves through memory.
inline Array apply_q_tail_rope_gpu(const Array& q, int heads, const Array& inv_freqs, const Array& positions,
                                   int rope_dim) {
    if (heads <= 0) throw std::invalid_argument("apply_q_tail_rope_gpu needs a positive head count");
    const int dim = q.ndim() == 3 ? q.shape(2) : q.ndim() == 2 ? q.shape(1) / heads : 0;
    const int nope_dim = dim - rope_dim;
    const bool shape_ok = (q.ndim() == 3 && q.shape(1) == heads) ||
                          (q.ndim() == 2 && dim * heads == q.shape(1));
    if (mx::default_device() != mx::Device::gpu || !mx::metal::is_available() || !shape_ok ||
        q.dtype() != mx::bfloat16 || (dim % 4) != 0 || nope_dim < 0 || (nope_dim % 4) != 0 ||
        (rope_dim % 4) != 0 || rope_dim <= 0 || positions.ndim() != 1 || positions.shape(0) != q.shape(0) ||
        positions.dtype() != mx::int32 || inv_freqs.ndim() != 1 || inv_freqs.shape(0) < rope_dim / 2 ||
        inv_freqs.dtype() != mx::float32 || q.size() / 4 > std::numeric_limits<uint32_t>::max()) {
        return apply_partial_traditional_gpu(mx::reshape(q, {q.shape(0), heads, dim}), inv_freqs, positions,
                                             rope_dim, false);
    }
    const auto stream = mx::default_stream(mx::Device::gpu);
    return Array({q.shape(0), heads, dim}, mx::bfloat16,
                 std::make_shared<QTailRopePrimitive>(stream, heads, dim, nope_dim),
                 {q, mx::contiguous(inv_freqs), mx::contiguous(positions)});
}

inline Array apply_partial_traditional(const Array& x,
                                       const std::vector<int>& positions,
                                       const std::vector<float>& inv_freqs,
                                       int rope_dim,
                                       bool inverse = false) {
    if (positions.size() != static_cast<size_t>(x.shape(0))) {
        throw std::invalid_argument("RoPE positions must match the number of rows");
    }
    return apply_partial_traditional_gpu(x, inv_freqs_array(inv_freqs),
                                         Array(positions.data(), {x.shape(0)}, mx::int32),
                                         rope_dim, inverse);
}

}  // namespace rope

// Multi-word candidate block mask (keeps single-word fast path when num_blocks <= 64).
struct CandidateMask {
    int num_blocks = 0;
    int block_size = 8;
    int width = 0;
    uint64_t single_word = 0;
    std::vector<uint64_t> words;

    bool uses_multi_word() const { return num_blocks > 64; }

    void set_block(int b) {
        if (!uses_multi_word()) {
            single_word |= (uint64_t(1) << b);
        } else {
            words[static_cast<size_t>(b >> 6)] |= (uint64_t(1) << (b & 63));
        }
    }

    bool test_block(int b) const {
        if (b < 0 || b >= num_blocks) return false;
        if (!uses_multi_word()) return ((single_word >> b) & 1u) != 0u;
        return ((words[static_cast<size_t>(b >> 6)] >> (b & 63)) & 1u) != 0u;
    }

    bool test_position(int pos) const {
        if (pos < 0 || pos >= width) return false;
        return test_block(pos / block_size);
    }
};

// CPU selector helpers (retained for standalone 40-layer topology gate tests).
inline CandidateMask select_candidate_blocks(const float* logits, int width, int compress_len,
                                             int topk_blocks, int block_size) {
    CandidateMask mask;
    mask.width = width;
    mask.block_size = block_size;
    if (width <= 0 || compress_len <= 0 || block_size <= 0 || topk_blocks <= 0) return mask;
    const int num_blocks = (width + block_size - 1) / block_size;
    mask.num_blocks = num_blocks;
    if (num_blocks > 64) mask.words.assign(static_cast<size_t>((num_blocks + 63) / 64), 0ULL);

    const float neg_inf = -std::numeric_limits<float>::infinity();
    const float pos_inf = std::numeric_limits<float>::infinity();
    struct ScoredBlock { float score; int idx; };
    std::vector<ScoredBlock> blocks(static_cast<size_t>(num_blocks));
    for (int b = 0; b < num_blocks; ++b) {
        float mx_v = neg_inf;
        const int p0 = b * block_size;
        const int p1 = std::min(p0 + block_size, width);
        for (int p = p0; p < p1; ++p) {
            if (p < compress_len) mx_v = std::max(mx_v, logits[p]);
        }
        blocks[static_cast<size_t>(b)] = {mx_v, b};
    }
    const int last = (compress_len - 1) / block_size;
    if (last >= 0 && last < num_blocks) blocks[static_cast<size_t>(last)].score = pos_inf;

    const int k = std::min(topk_blocks, num_blocks);
    auto cmp = [](const ScoredBlock& a, const ScoredBlock& b) {
        return a.score != b.score ? a.score > b.score : a.idx < b.idx;
    };
    if (k < num_blocks) std::nth_element(blocks.begin(), blocks.begin() + k, blocks.end(), cmp);
    for (int i = 0; i < k; ++i) {
        if (blocks[static_cast<size_t>(i)].score > neg_inf) mask.set_block(blocks[static_cast<size_t>(i)].idx);
    }
    return mask;
}

inline std::vector<int32_t> select_topk_positions(const float* logits, int compress_len,
                                                  int index_topk, const CandidateMask* candidates) {
    if (compress_len <= 0 || index_topk <= 0) return {};
    const float neg_inf = -std::numeric_limits<float>::infinity();
    struct ScoredPos { float score; int32_t idx; };
    std::vector<ScoredPos> items;
    items.reserve(static_cast<size_t>(compress_len));
    for (int32_t p = 0; p < compress_len; ++p) {
        if (candidates != nullptr && !candidates->test_position(p)) continue;
        if (logits[p] > neg_inf) items.push_back({logits[p], p});
    }
    const int k = std::min(index_topk, static_cast<int>(items.size()));
    auto cmp = [](const ScoredPos& a, const ScoredPos& b) {
        return a.score != b.score ? a.score > b.score : a.idx < b.idx;
    };
    if (k < static_cast<int>(items.size())) std::nth_element(items.begin(), items.begin() + k, items.end(), cmp);
    std::vector<int32_t> out;
    out.reserve(static_cast<size_t>(k));
    for (int i = 0; i < k; ++i) out.push_back(items[static_cast<size_t>(i)].idx);
    std::sort(out.begin(), out.end());
    return out;
}

// GPU shared attention state passed from kv/index source layers to consumer layers.
struct LaneSharedAttn {
    std::optional<Array> topk_idxs;   // [seqlen, topk_k] int32 on GPU (-1 for invalid)
    std::optional<Array> topk_batched;  // [width, topk_k] int32 shared across uniform single-row cohorts
    int topk_batched_row = -1;
    std::optional<Array> cand_blocks; // Ascending global block IDs, for compact index scoring.
    std::optional<Array> cand_mask;   // [seqlen, mask_words] uint32 bitmask on GPU (Layer 20 -> 24/28/32/36)
    std::optional<Array> cand_mask_batched;
    std::optional<Array> cand_blocks_batched;
    int cand_batched_row = -1;
    std::vector<Array> topk_by_row;   // Per-row [1, topk_k] for row-exact multi-row verify
    std::vector<Array> cand_blocks_by_row;
    std::vector<Array> cand_by_row;   // Per-row [1, mask_words] for row-exact multi-row verify
    int swa_valid_start = 0;
};

inline Array rms_norm_stock(const Array& x, const Array& weight, float eps) {
    auto x_f32 = mx::astype(x, mx::float32);
    auto var = mx::mean(mx::square(x_f32), -1, true);
    auto normed = mx::multiply(x_f32, mx::rsqrt(mx::add(var, Array(eps, mx::float32))));
    auto w = weight.dtype() == mx::float32 ? weight : mx::astype(weight, mx::float32);
    return mx::astype(mx::multiply(normed, w), x.dtype());
}

// MLX preserves the layout of dense transposes through the BF16 to FP32 cast.
// Qualify lazy producers whose cast uses the same reduction tree as a packed row.
inline bool rms_norm_row_reduction(const Array& x, int depth = 0) {
    if (depth > 16) {
        return false;
    }
    if (vf::is_known_row_contiguous(x)) {
        return true;
    }
    if (x.status() != Array::unscheduled || !x.has_primitive()) {
        return false;
    }
    const std::string_view op = x.primitive().name();
    if (op == "Reduce") {
        return true;
    }
    if (op == "Slice" || op == "AsType" || op == "Reshape" || op == "Squeeze" || op == "ExpandDims") {
        return x.inputs().size() == 1 && rms_norm_row_reduction(x.inputs()[0], depth + 1);
    }
    return false;
}

// Match the MLX 0.32.5 reduce_row FP32 accumulation and SIMD reduction order.
inline Array rms_norm_gpu(const Array& x, const Array& weight, float eps) {
    if (mx::default_device() != mx::Device::gpu || x.dtype() != mx::bfloat16 ||
        (x.ndim() != 2 && x.ndim() != 3) || x.size() == 0 ||
        weight.ndim() != 1 || weight.shape(0) != x.shape(-1) ||
        (weight.dtype() != mx::bfloat16 && weight.dtype() != mx::float32)) {
        return rms_norm_stock(x, weight, eps);
    }
    const int dim = x.shape(-1);
    if (dim <= 64 || dim % 4 != 0 || x.size() / dim > std::numeric_limits<int>::max() ||
        !rms_norm_row_reduction(x)) {
        return rms_norm_stock(x, weight, eps);
    }
    const int rows = static_cast<int>(x.size() / dim);
    const int vectors = dim / 4;
    const int threads = dim <= 512 ? 32 : dim <= 1024 ? 128 :
        std::min(1024, ((vectors + 31) / 32) * 32);
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_rms_norm", {"x", "weight", "eps"}, {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const size_t base = size_t(threadgroup_position_in_grid.y) * VECTORS;
        const auto input = (const device packed_bfloat4*)x + base;
        auto output = (device bfloat4*)out + base;
        threadgroup float partials[32];
        threadgroup float shared_inv_rms;

        float sum = 0.0f;
        for (uint v = tid; v < VECTORS; v += THREADS) {
            const float4 values = float4(input[v]);
            for (uint i = 0; i < 4; ++i) sum += values[i] * values[i];
        }

        sum = simd_sum(sum);
        float inv_rms;
        if (THREADS == 32) {
            inv_rms = metal::precise::rsqrt(sum * (1.0f / float(VECTORS * 4)) + eps);
        } else {
            if (lane == 0) partials[group] = sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (group == 0) {
                const float row_sum = simd_sum(lane < THREADS / 32 ? partials[lane] : 0.0f);
                if (lane == 0) {
                    shared_inv_rms = metal::precise::rsqrt(row_sum * (1.0f / float(VECTORS * 4)) + eps);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            inv_rms = shared_inv_rms;
        }

        for (uint v = tid; v < VECTORS; v += THREADS) {
            const float4 values = float4(input[v]);
            const float4 scales = float4(weight[v * 4], weight[v * 4 + 1],
                                         weight[v * 4 + 2], weight[v * 4 + 3]);
            output[v] = bfloat4((values * inv_rms) * scales);
        }
        )metal");
    return kernel({x, weight, Array(eps, mx::float32)}, {x.shape()}, {mx::bfloat16},
                  {threads, rows, 1}, {threads, 1, 1},
                  {{"VECTORS", vectors}, {"THREADS", threads}}, std::nullopt, false, {})[0];
}

inline Array rms_norm(const Array& x, const Array& weight, float eps) {
    return rms_norm_gpu(x, weight, eps);
}

// Rows that `vf_dsv41_rms_norm` reduces in one simdgroup. A fused kernel that repeats its
// per-thread loop and `simd_sum` keeps the same bits.
inline bool rms_norm_one_simdgroup(int dim) {
    return dim > 64 && dim <= 512 && (dim % 4) == 0;
}

// Quantized-aware FP32 linear projection for ratio-2 Compressor (wkv / wgate) and Router.
// Never casts packed uint32 weights directly to float32: dequantizes MXFP8/affine first.
// FP32 transposed weight [in, out] of an FP32 linear, dequantized once so every lane of a
// cohort reads the same values.
inline Array linear_f32_weight_t(const Weights& weights, const std::string& prefix) {
    Array w_f32(0.0f);
    if (weights.has(prefix + ".scales")) {
        const auto qparams = weights.quant(prefix);
        const auto qmode = weights.mode(prefix);
        auto deq = mx::dequantize(weights.get(prefix + ".weight"), weights.get(prefix + ".scales"),
                                  weights.biases(prefix), qparams.group_size, qparams.bits,
                                  mode_name(qmode), weights.global_scale(prefix), mx::float32);
        w_f32 = deq.dtype() == mx::float32 ? deq : mx::astype(deq, mx::float32);
    } else {
        const auto& w = weights.get(prefix + ".weight");
        w_f32 = w.dtype() == mx::float32 ? w : mx::astype(w, mx::float32);
    }
    return mx::transpose(w_f32);
}

// FP32 rows [N, in] times `wt` [in, out]. Exact lanes multiply each row on its own.
inline Array linear_f32_rows(const Array& x_f32, const Array& wt, bool exact_lanes) {
    return exact_lanes
               ? mx::squeeze(mx::matmul(mx::expand_dims(x_f32, 1), mx::expand_dims(wt, 0)), 1)
               : mx::matmul(x_f32, wt);
}

inline Array linear_f32_quant_aware(const Array& x, const Weights& weights,
                                    const std::string& prefix, bool exact_lanes) {
    if (const auto* tr = weights.trellis_linear(prefix)) {
        // Trellis projects BF16 rows, so a BF16 input skips the round trip through FP32.
        const bool direct = x.dtype() == mx::bfloat16 || x.dtype() == mx::float32;
        auto y = trellis::project_linear(*tr, direct ? x : mx::astype(x, mx::float32));
        return y.dtype() == mx::float32 ? y : mx::astype(y, mx::float32);
    }
    auto x_f32 = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
    return linear_f32_rows(x_f32, linear_f32_weight_t(weights, prefix), exact_lanes);
}

inline std::pair<Array, Array> compressor_projections(const Array& x, const Weights& weights,
                                                      const std::string& comp, bool exact_lanes) {
    const auto kv = comp + ".wkv";
    const auto gate = comp + ".wgate";
    const auto* kv_tr = weights.trellis_linear(kv);
    const auto* gate_tr = kv_tr != nullptr ? weights.trellis_linear(gate) : nullptr;
    if (kv_tr != nullptr && gate_tr != nullptr) {
        const bool direct = x.dtype() == mx::bfloat16 || x.dtype() == mx::float32;
        const std::array<const TrellisLinearEntry*, 2> sibs{kv_tr, gate_tr};
        auto outs = trellis::project_siblings(sibs, direct ? x : mx::astype(x, mx::float32));
        auto kv_out = outs[0].dtype() == mx::float32 ? std::move(outs[0]) : mx::astype(outs[0], mx::float32);
        auto gate_out = outs[1].dtype() == mx::float32 ? std::move(outs[1]) : mx::astype(outs[1], mx::float32);
        return {std::move(kv_out), std::move(gate_out)};
    }
    if (auto pair = affine_gemv::project_f32_pair(x, weights, kv, gate, exact_lanes)) {
        return std::move(*pair);
    }
    return {linear_f32_quant_aware(x, weights, kv, exact_lanes),
            linear_f32_quant_aware(x, weights, gate, exact_lanes)};
}

template <class... Arrays>
inline void profile_lane_roots(ProfilePhase phase, std::vector<Array>* roots, const Arrays&... arrays) {
    if (roots) {
        (roots->push_back(arrays), ...);
    } else {
        profile_eval(phase, arrays...);
    }
}

inline std::pair<Array, Array> gather_owner_row(const Array& kv, const Array& scores, int row) {
    // A contiguous slice and mx::copy can both share the full projection buffer.
    const Array index({row}, mx::int32);
    return {mx::take(kv, index, 0), mx::take(scores, index, 0)};
}

inline void validate_ratio2_pending(const Ratio2Pending& pend, int start_pos) {
    if ((start_pos % 2) != 0) {
        if (!pend.has_pending || pend.pending_pos != start_pos - 1 ||
            !pend.kv_f32.has_value() || !pend.score_f32.has_value()) {
            throw std::logic_error("ratio-2 compressor missing adjacent even pending token");
        }
    } else if (pend.has_pending) {
        throw std::logic_error("ratio-2 compressor unexpected pending token at even position");
    }
}

// VESPERFORGE_DSV41_BATCH_KV_APPEND=0 selects the per-lane unfused owner append path for an A/B run.
inline bool batch_kv_append_enabled() {
    const auto* value = std::getenv("VESPERFORGE_DSV41_BATCH_KV_APPEND");
    return value == nullptr || std::strcmp(value, "0") != 0;
}

struct OwnerFusedStats {
    std::atomic<uint64_t> ratio2_pool_norm_calls{0};
    std::atomic<uint64_t> owner_rope_pack_calls{0};
    std::atomic<uint64_t> cohort_batched_calls{0};
    std::atomic<uint64_t> cohort_batched_idx_wk_calls{0};
};

inline OwnerFusedStats& owner_fused_stats() {
    static OwnerFusedStats stats;
    return stats;
}

// Ratio-2 pooling of row pairs into the compressor latent. `pairs` [M, 2] holds the rows of
// `kv` and `scores` [S, D] FP32 that form each pair. Each value matches the stock MLX graph
// `rms_norm(astype(sum(kv_pair * softmax(score_pair, 1), 1), bfloat16))` bit for bit.
inline bool norm_weight_fits(const Array& weight, int dim) {
    return weight.ndim() == 1 && weight.shape(0) == dim &&
           (weight.dtype() == mx::bfloat16 || weight.dtype() == mx::float32);
}

inline bool ratio2_pool_norm_fusable(const Array& kv, const Array& scores, const Array& pairs,
                                     const Array& norm_weight) {
    const int dim = kv.ndim() == 2 ? kv.shape(1) : 0;
    return mx::default_device() == mx::Device::gpu && mx::metal::is_available() && rms_norm_one_simdgroup(dim) &&
           kv.dtype() == mx::float32 && scores.dtype() == mx::float32 && scores.shape() == kv.shape() &&
           pairs.ndim() == 2 && pairs.shape(0) > 0 && pairs.shape(1) == 2 && pairs.dtype() == mx::int32 &&
           norm_weight_fits(norm_weight, dim);
}

inline Array ratio2_pool_norm_gpu(const Array& kv, const Array& scores, const Array& pairs,
                                  const Array& norm_weight, float eps) {
    const int dim = kv.shape(1);
    const int rows = pairs.shape(0);
    owner_fused_stats().ratio2_pool_norm_calls.fetch_add(1, std::memory_order_relaxed);
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_ratio2_pool_norm", {"kv", "scores", "pairs", "weight", "eps"}, {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint tid = thread_position_in_threadgroup.x;
        const uint row = threadgroup_position_in_grid.y;
        const size_t a = size_t(pairs[row * 2]) * (VECTORS * 4);
        const size_t b = size_t(pairs[row * 2 + 1]) * (VECTORS * 4);
        bfloat4 pooled[(VECTORS + 31) / 32];
        float sum = 0.0f;
        for (uint k = 0, v = tid; v < VECTORS; ++k, v += 32) {
            float4 acc4;
            for (uint i = 0; i < 4; ++i) {
                const size_t c = v * 4 + i;
                const float s0 = scores[a + c];
                const float s1 = scores[b + c];
                const float m = max(s1, max(s0, -INFINITY));
                const float e0 = metal::precise::exp(s0 - m);
                const float e1 = metal::precise::exp(s1 - m);
                const float den = e1 + (e0 + 0.0f);
                const float p0 = kv[a + c] * (e0 / den);
                const float p1 = kv[b + c] * (e1 / den);
                acc4[i] = p1 + (p0 + 0.0f);
            }
            pooled[k] = bfloat4(acc4);
            const float4 values = float4(pooled[k]);
            for (uint i = 0; i < 4; ++i) sum += values[i] * values[i];
        }
        sum = simd_sum(sum);
        const float inv_rms = metal::precise::rsqrt(sum * (1.0f / float(VECTORS * 4)) + eps);
        auto output = (device bfloat4*)out + size_t(row) * VECTORS;
        for (uint k = 0, v = tid; v < VECTORS; ++k, v += 32) {
            const float4 values = float4(pooled[k]);
            const float4 scales = float4(weight[v * 4], weight[v * 4 + 1],
                                         weight[v * 4 + 2], weight[v * 4 + 3]);
            output[v] = bfloat4((values * inv_rms) * scales);
        }
        )metal");
    return kernel({kv, scores, pairs, norm_weight, Array(eps, mx::float32)}, {{rows, dim}}, {mx::bfloat16},
                  {32, rows, 1}, {32, 1, 1}, {{"VECTORS", dim / 4}}, std::nullopt, false, {})[0];
}

inline Array ratio2_pool_norm_stock(const Array& kv, const Array& scores, const Array& pairs,
                                    const Array& norm_weight, float eps) {
    const auto pick = [&](const Array& src, int col) {
        return mx::take(src, mx::reshape(mx::slice(pairs, {0, col}, {pairs.shape(0), col + 1}), {-1}), 0);
    };
    auto kv_pairs = mx::stack({pick(kv, 0), pick(kv, 1)}, 1);
    auto sc_pairs = mx::stack({pick(scores, 0), pick(scores, 1)}, 1);
    auto pooled = mx::sum(mx::multiply(kv_pairs, mx::softmax(sc_pairs, 1)), 1);
    return rms_norm(mx::astype(pooled, mx::bfloat16), norm_weight, eps);
}

struct OwnerPacked {
    Array main;
    Array index;
};

// Indexer key RMSNorm, then partial RoPE and FP4 packing of the indexer key (UE8M0 scales)
// and of the main latent (E4M3 scales) at one position per row. Each byte matches the stock
// `rms_norm`, `apply_partial_traditional_gpu`, `pack_fp4_ue8m0_gpu` and `pack_fp4_e4m3_gpu` chain.
inline bool owner_rope_pack_fusable(int dim, int idx_dim, int rope_dim, int main_gs, int idx_gs) {
    const auto pack_ok = [](int d, int gs) {
        return gs > 0 && (gs % 2) == 0 && (d % gs) == 0 && d / gs <= 32;
    };
    return mx::default_device() == mx::Device::gpu && mx::metal::is_available() &&
           dim <= 512 && (dim % 4) == 0 && rms_norm_one_simdgroup(idx_dim) && rope_dim > 0 &&
           (rope_dim % 4) == 0 && rope_dim <= dim && rope_dim <= idx_dim &&
           pack_ok(dim, main_gs) && pack_ok(idx_dim, idx_gs);
}

inline OwnerPacked owner_rope_pack_fp4_gpu(const Array& latent, const Array& idx_raw, const Array& k_norm_weight,
                                           float eps, const Array& inv_freqs, const Array& positions,
                                           int rope_dim, int main_gs, int idx_gs) {
    const int rows = latent.shape(0);
    const int dim = latent.shape(1);
    const int idx_dim = idx_raw.shape(1);
    owner_fused_stats().owner_rope_pack_calls.fetch_add(1, std::memory_order_relaxed);
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_owner_rope_pack_fp4",
        {"latent", "idx_raw", "weight", "eps", "inv_freqs", "positions"}, {"main_out", "idx_out"},
        R"metal(
        const uint tid = thread_position_in_threadgroup.x;
        const uint row = threadgroup_position_in_grid.y;
        threadgroup bfloat4 idx_rot[IDX_DIM / 4];
        threadgroup bfloat4 main_rot[DIM / 4];
        {
            #pragma clang fp reassociate(off) contract(off)
            const auto input = (const device packed_bfloat4*)idx_raw + size_t(row) * (IDX_DIM / 4);
            float sum = 0.0f;
            for (uint v = tid; v < IDX_DIM / 4; v += 32) {
                const float4 values = float4(input[v]);
                for (uint i = 0; i < 4; ++i) sum += values[i] * values[i];
            }
            sum = simd_sum(sum);
            const float inv_rms = metal::precise::rsqrt(sum * (1.0f / float(IDX_DIM)) + eps);
            for (uint v = tid; v < IDX_DIM / 4; v += 32) {
                const float4 values = float4(input[v]);
                const float4 scales = float4(weight[v * 4], weight[v * 4 + 1],
                                             weight[v * 4 + 2], weight[v * 4 + 3]);
                idx_rot[v] = bfloat4((values * inv_rms) * scales);
            }
        }
        const auto latent_row = (const device packed_bfloat4*)latent + size_t(row) * (DIM / 4);
        for (uint v = tid; v < DIM / 4; v += 32) main_rot[v] = bfloat4(latent_row[v]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float pos = float(positions[row]);
        for (uint q = tid; q < ROPE / 4; q += 32) {
            const uint rp0 = q * 2u;
            const float a0 = pos * inv_freqs[rp0];
            const float c0 = cos(a0);
            const float s0 = sin(a0);
            const float a1 = pos * inv_freqs[rp0 + 1u];
            const float c1 = cos(a1);
            const float s1 = sin(a1);
            {
                const float4 v = float4(idx_rot[(IDX_DIM - ROPE) / 4 + q]);
                idx_rot[(IDX_DIM - ROPE) / 4 + q] = bfloat4(
                    bfloat(v.x * c0 - v.y * s0), bfloat(v.x * s0 + v.y * c0),
                    bfloat(v.z * c1 - v.w * s1), bfloat(v.z * s1 + v.w * c1));
            }
            {
                const float4 v = float4(main_rot[(DIM - ROPE) / 4 + q]);
                main_rot[(DIM - ROPE) / 4 + q] = bfloat4(
                    bfloat(v.x * c0 - v.y * s0), bfloat(v.x * s0 + v.y * c0),
                    bfloat(v.z * c1 - v.w * s1), bfloat(v.z * s1 + v.w * c1));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const auto idx_vals = (const threadgroup bfloat*)idx_rot;
        if (tid < IDX_DIM / IDX_GS) {
            const uint g = tid;
            device uchar* dst = idx_out + size_t(row) * (IDX_DIM / 2 + IDX_DIM / IDX_GS);
            float amax = 6.0f * ldexp(1.0f, -126);
            for (uint j = 0; j < IDX_GS; ++j) amax = max(amax, fabs(float(idx_vals[g * IDX_GS + j])));
            const uchar sc_u8 = dsv41_f32_ceil_pow2_ue8m0(amax * (1.0f / 6.0f));
            const float sc = dsv41_ue8m0_to_f32(sc_u8);
            dst[IDX_DIM / 2 + g] = sc_u8;
            for (uint j = 0; j < IDX_GS; j += 2) {
                const uchar n0 = dsv41_f32_to_e2m1fn(clamp(float(idx_vals[g * IDX_GS + j]) / sc, -6.0f, 6.0f));
                const uchar n1 = dsv41_f32_to_e2m1fn(clamp(float(idx_vals[g * IDX_GS + j + 1]) / sc, -6.0f, 6.0f));
                dst[(g * IDX_GS + j) / 2] = uchar((n0 & 0xFu) | ((n1 & 0xFu) << 4));
            }
        }
        const auto main_vals = (const threadgroup bfloat*)main_rot;
        if (tid < DIM / MAIN_GS) {
            const uint g = tid;
            device uchar* dst = main_out + size_t(row) * (DIM / 2 + DIM / MAIN_GS);
            float amax = 6.0f * ldexp(1.0f, -9);
            for (uint j = 0; j < MAIN_GS; ++j) amax = max(amax, fabs(float(main_vals[g * MAIN_GS + j])));
            const uchar sc_u8 = dsv41_f32_to_e4m3fn(amax / 6.0f);
            const float sc = dsv41_e4m3fn_to_f32(sc_u8);
            dst[DIM / 2 + g] = sc_u8;
            for (uint j = 0; j < MAIN_GS; j += 2) {
                const uchar n0 = dsv41_f32_to_e2m1fn(clamp(float(main_vals[g * MAIN_GS + j]) / sc, -6.0f, 6.0f));
                const uchar n1 = dsv41_f32_to_e2m1fn(clamp(float(main_vals[g * MAIN_GS + j + 1]) / sc, -6.0f, 6.0f));
                dst[(g * MAIN_GS + j) / 2] = uchar((n0 & 0xFu) | ((n1 & 0xFu) << 4));
            }
        }
        )metal",
        quant::kQuantMetalHeader);
    auto outs = kernel({latent, idx_raw, k_norm_weight, Array(eps, mx::float32), inv_freqs, positions},
                       {{rows, dim / 2 + dim / main_gs}, {rows, idx_dim / 2 + idx_dim / idx_gs}},
                       {mx::uint8, mx::uint8}, {32, rows, 1}, {32, 1, 1},
                       {{"DIM", dim}, {"IDX_DIM", idx_dim}, {"ROPE", rope_dim},
                        {"MAIN_GS", main_gs}, {"IDX_GS", idx_gs}},
                       std::nullopt, false, {});
    return {std::move(outs[0]), std::move(outs[1])};
}

inline OwnerPacked owner_rope_pack_fp4(const Config& cfg, const Array& latent, const Array& idx_raw,
                                       const Array& k_norm_weight, const Array& inv_freqs,
                                       const Array& positions) {
    const int rows = latent.ndim() == 2 ? latent.shape(0) : 0;
    if (rows > 0 && latent.dtype() == mx::bfloat16 && idx_raw.ndim() == 2 && idx_raw.shape(0) == rows &&
        idx_raw.dtype() == mx::bfloat16 && rms_norm_row_reduction(idx_raw) &&
        norm_weight_fits(k_norm_weight, idx_raw.shape(1)) && positions.ndim() == 1 &&
        positions.shape(0) == rows && positions.dtype() == mx::int32 && inv_freqs.ndim() == 1 &&
        inv_freqs.shape(0) >= cfg.rope_head_dim / 2 && inv_freqs.dtype() == mx::float32 &&
        owner_rope_pack_fusable(latent.shape(1), idx_raw.shape(1), cfg.rope_head_dim,
                                cfg.global_kv_group_size, cfg.index_k_group_size)) {
        return owner_rope_pack_fp4_gpu(latent, idx_raw, k_norm_weight, cfg.norm_eps, inv_freqs, positions,
                                       cfg.rope_head_dim, cfg.global_kv_group_size, cfg.index_k_group_size);
    }
    auto idx_k = rope::apply_partial_traditional_gpu(rms_norm(idx_raw, k_norm_weight, cfg.norm_eps), inv_freqs,
                                                     positions, cfg.rope_head_dim, false);
    auto main_kv = rope::apply_partial_traditional_gpu(latent, inv_freqs, positions, cfg.rope_head_dim, false);
    return {quant::pack_fp4_e4m3_gpu(main_kv, cfg.global_kv_group_size),
            quant::pack_fp4_ue8m0_gpu(idx_k, cfg.index_k_group_size)};
}

inline void append_owner_projection(const Array& kv_new,
                                    const Array* scores,
                                    int start_pos,
                                    int layer,
                                    Session& session,
                                    const Weights& weights,
                                    const std::string& attn_prefix,
                                    bool exact_lanes,
                                    const Array& inv_freqs,
                                    std::vector<Array>* profile_roots = nullptr,
                                    bool fused = batch_kv_append_enabled()) {
    const Config& cfg = session.config;
    const int owner_idx = cfg.kv_source_index(layer);
    const int ratio = cfg.compress_ratio(layer);
    const int seqlen = kv_new.shape(0);
    auto& pool = session.global_pools[static_cast<size_t>(owner_idx)];
    auto& pend = session.ratio2_pending[static_cast<size_t>(owner_idx)];
    const std::string comp_p = attn_prefix + ".compressor";
    const std::string idx_p = attn_prefix + ".indexer";

    std::optional<Array> latent;
    int first_group_pos = 0;

    if (ratio == 1) {
        latent = rms_norm(kv_new, weights.get(comp_p + ".norm.weight"), cfg.norm_eps);
        first_group_pos = start_pos;
    } else {
        const Array& sc_new = *scores;

        validate_ratio2_pending(pend, start_pos);
        const bool had_pending = pend.has_pending;
        Array kv_all = had_pending ? mx::concatenate({*pend.kv_f32, kv_new}, 0) : kv_new;
        Array sc_all = had_pending ? mx::concatenate({*pend.score_f32, sc_new}, 0) : sc_new;
        const int total_rows = seqlen + (had_pending ? 1 : 0);
        const int base_even_pos = start_pos - (had_pending ? 1 : 0);
        const int num_pairs = total_rows / 2;
        const int rem = total_rows % 2;

        if (num_pairs > 0) {
            const Array& norm_weight = weights.get(comp_p + ".norm.weight");
            if (fused) {
                std::vector<int32_t> pair_rows(static_cast<size_t>(num_pairs) * 2u);
                for (int g = 0; g < num_pairs; ++g) {
                    pair_rows[static_cast<size_t>(g) * 2u] = g * 2;
                    pair_rows[static_cast<size_t>(g) * 2u + 1u] = g * 2 + 1;
                }
                const Array pairs(pair_rows.data(), {num_pairs, 2}, mx::int32);
                if (ratio2_pool_norm_fusable(kv_all, sc_all, pairs, norm_weight)) {
                    latent = ratio2_pool_norm_gpu(kv_all, sc_all, pairs, norm_weight, cfg.norm_eps);
                }
            }
            if (!latent.has_value()) {
                auto kv_pairs = mx::reshape(mx::slice(kv_all, {0, 0}, {num_pairs * 2, cfg.head_dim}),
                                            {num_pairs, 2, cfg.head_dim});
                auto sc_pairs = mx::reshape(mx::slice(sc_all, {0, 0}, {num_pairs * 2, cfg.head_dim}),
                                            {num_pairs, 2, cfg.head_dim});
                auto weights_sm = mx::softmax(sc_pairs, 1);
                auto pooled_f32 = mx::sum(mx::multiply(kv_pairs, weights_sm), 1);  // [num_pairs, head_dim]
                latent = rms_norm(mx::astype(pooled_f32, mx::bfloat16), norm_weight, cfg.norm_eps);
            }
            first_group_pos = base_even_pos;
        }
        if (rem == 1) {
            pend.has_pending = true;
            pend.pending_pos = start_pos + seqlen - 1;
            if (total_rows == 1) {
                pend.kv_f32 = kv_new;
                pend.score_f32 = sc_new;
            } else {
                std::tie(pend.kv_f32, pend.score_f32) = gather_owner_row(kv_new, sc_new, seqlen - 1);
            }
        } else {
            pend.has_pending = false;
            pend.pending_pos = -1;
            pend.kv_f32.reset();
            pend.score_f32.reset();
        }

        if (session.active_step) {
            for (int i = 0; i < seqlen; ++i) {
                const int abs_pos = start_pos + i;
                if ((abs_pos % 2) != 0) continue;
                if (seqlen == 1) {
                    session.record_ratio2_tape_gpu(owner_idx, abs_pos, kv_new, sc_new);
                } else if (rem == 1 && i == seqlen - 1) {
                    session.record_ratio2_tape_gpu(owner_idx, abs_pos, *pend.kv_f32, *pend.score_f32);
                } else {
                    auto [kv_row, score_row] = gather_owner_row(kv_new, sc_new, i);
                    session.record_ratio2_tape_gpu(owner_idx, abs_pos, kv_row, score_row);
                }
            }
        }
    }

    if (active_profile && pend.has_pending) {
        profile_lane_roots(ProfilePhase::kv_append, profile_roots, *pend.kv_f32, *pend.score_f32);
    }
    if (!latent.has_value()) return;

    if (fused) {
        const int count = latent->shape(0);
        std::vector<int32_t> group_pos_vals(static_cast<size_t>(count));
        for (int g = 0; g < count; ++g) {
            group_pos_vals[static_cast<size_t>(g)] = static_cast<int32_t>(first_group_pos + g * ratio);
        }
        const Array group_positions(group_pos_vals.data(), {count}, mx::int32);
        auto packed = owner_rope_pack_fp4(
            cfg, *latent, decode_linear(weights, *latent, idx_p + ".wk", exact_lanes),
            weights.get(idx_p + ".k_norm.weight"), inv_freqs, group_positions);
        pool.append_gpu(packed.main, packed.index);
    } else {
        // 1. Indexer K from unrotated unquantized BF16 latent -> RoPE at g*ratio -> FP4 (gs=32 UE8M0).
        auto idx_k = rms_norm(decode_linear(weights, *latent, idx_p + ".wk", exact_lanes),
                              weights.get(idx_p + ".k_norm.weight"), cfg.norm_eps);
        idx_k = rope::apply_partial_traditional_gpu(idx_k, inv_freqs, first_group_pos, ratio, cfg.rope_head_dim, false);
        auto idx_packed = quant::pack_fp4_ue8m0_gpu(idx_k, cfg.index_k_group_size);

        // 2. Main global KV -> RoPE at g*ratio -> FP4 (gs=16 E4M3).
        auto main_kv = rope::apply_partial_traditional_gpu(*latent, inv_freqs, first_group_pos, ratio, cfg.rope_head_dim, false);
        auto main_packed = quant::pack_fp4_e4m3_gpu(main_kv, cfg.global_kv_group_size);

        pool.append_gpu(main_packed, idx_packed);
    }
    if (active_profile) {
        const auto* slab = pool.page_ptr(0);
        profile_lane_roots(ProfilePhase::kv_append, profile_roots, slab->main_bytes, slab->index_bytes);
    }
}

struct PrecomputedOwnerProjection {
    Array kv;
    std::optional<Array> scores;
};

// Set VESPERFORGE_DSV41_RAGGED_RATIO0_BATCH=0 to disable batched ragged verify attention on ratio-0 SWA layers.
inline bool ragged_ratio0_batch_enabled() {
    if (mx::default_device() != mx::Device::gpu || !mx::metal::is_available()) {
        return false;
    }
    const char* flag = std::getenv("VESPERFORGE_DSV41_RAGGED_RATIO0_BATCH");
    return !(flag && std::string_view(flag) == "0");
}

inline std::atomic<uint64_t>& ragged_ratio0_batch_calls() noexcept {
    static std::atomic<uint64_t> count{0};
    return count;
}

// Set VESPERFORGE_DSV41_OWNER_RATIO1_SIBLINGS=0 to disable 3-way sibling projection on ratio-1 KV source layers.
inline bool owner_ratio1_siblings_enabled() {
    if (mx::default_device() != mx::Device::gpu || !mx::metal::is_available()) {
        return false;
    }
    const char* flag = std::getenv("VESPERFORGE_DSV41_OWNER_RATIO1_SIBLINGS");
    return !(flag && std::string_view(flag) == "0");
}

inline std::atomic<uint64_t>& owner_ratio1_sibling_calls() noexcept {
    static std::atomic<uint64_t> count{0};
    return count;
}

// Owner KV append for a ragged cohort. Lane `i` owns rows [sum(lengths[0..i)), +lengths[i]) of `x`.
// The batched path projects all rows once, pools every completed ratio-2 pair in one kernel and
// packs every compressed row in one kernel. When `exact_lanes == false` across multiple active
// lanes, `idx.wk` batches Trellis projections when every active lane starts on a 64-row tile
// boundary and holds at least 64 rows, and projects per lane otherwise so outputs match bit for bit.
inline void append_owner_projection_cohort(const Array& x,
                                           const std::vector<int>& starts,
                                           const std::vector<int>& lengths,
                                           int layer,
                                           const std::vector<Session*>& sessions,
                                           const Weights& weights,
                                           const std::string& attn_prefix,
                                           bool exact_lanes,
                                           const Array& inv_freqs,
                                           std::vector<Array>* profile_roots = nullptr,
                                           bool batch_append = batch_kv_append_enabled(),
                                           const PrecomputedOwnerProjection* precomputed_owner = nullptr) {
    const int width = static_cast<int>(sessions.size());
    if (width <= 0) return;
    if (starts.size() != sessions.size() || lengths.size() != sessions.size()) {
        throw std::invalid_argument("owner append starts/lengths/sessions size mismatch");
    }
    const Config& cfg = sessions[0]->config;
    const int owner_idx = cfg.kv_source_index(layer);
    const int ratio = cfg.compress_ratio(layer);
    const std::string comp = attn_prefix + ".compressor";
    const std::string idx_p = attn_prefix + ".indexer";
    std::vector<int> offsets(static_cast<size_t>(width));
    int total_rows = 0;
    for (int i = 0; i < width; ++i) {
        if (lengths[static_cast<size_t>(i)] < 1) throw std::invalid_argument("owner append empty lane");
        offsets[static_cast<size_t>(i)] = total_rows;
        total_rows += lengths[static_cast<size_t>(i)];
    }
    if (x.ndim() != 2 || x.shape(0) != total_rows) {
        throw std::invalid_argument("owner append rows do not match lane lengths");
    }

    if (ratio == 2) {
        for (int i = 0; i < width; ++i) {
            const auto& pend = sessions[static_cast<size_t>(i)]->ratio2_pending[static_cast<size_t>(owner_idx)];
            validate_ratio2_pending(pend, starts[static_cast<size_t>(i)]);
        }
    }

    Array kv(0.0f);
    std::optional<Array> scores;
    if (ratio == 1) {
        if (precomputed_owner != nullptr) {
            kv = precomputed_owner->kv;
        } else if (!exact_lanes || total_rows <= 4 || !weights.has_fast(comp + ".wkv")) {
            // The decode companion is selected for up to four rows on exact lanes.
            kv = decode_linear(weights, x, comp + ".wkv", exact_lanes);
        } else {
            std::vector<Array> rows;
            rows.reserve(static_cast<size_t>(total_rows));
            for (int r = 0; r < total_rows; ++r) {
                rows.push_back(decode_linear(weights, mx::slice(x, {r, 0}, {r + 1, cfg.hidden_size}),
                                             comp + ".wkv", exact_lanes));
            }
            kv = mx::concatenate(rows, 0);
        }
    } else if (ratio == 2) {
        if (precomputed_owner != nullptr && precomputed_owner->scores.has_value()) {
            kv = precomputed_owner->kv;
            scores = *precomputed_owner->scores;
        } else {
            std::tie(kv, scores) = compressor_projections(x, weights, comp, exact_lanes);
        }
    } else {
        throw std::invalid_argument("unsupported compress_ratio");
    }

    if (!batch_append) {
        for (int i = 0; i < width; ++i) {
            const int off = offsets[static_cast<size_t>(i)];
            const int len = lengths[static_cast<size_t>(i)];
            const bool detach_even = scores && len == 1 && (starts[static_cast<size_t>(i)] % 2) == 0;
            auto [kv_lane, score_lane] = [&]() -> std::pair<Array, std::optional<Array>> {
                if (detach_even) return gather_owner_row(kv, *scores, off);
                std::optional<Array> score;
                if (scores) score = mx::slice(*scores, {off, 0}, {off + len, cfg.head_dim});
                return {mx::slice(kv, {off, 0}, {off + len, cfg.head_dim}), std::move(score)};
            }();
            append_owner_projection(kv_lane, score_lane ? &*score_lane : nullptr, starts[static_cast<size_t>(i)],
                                    layer, *sessions[static_cast<size_t>(i)], weights, attn_prefix,
                                    exact_lanes, inv_freqs, profile_roots, false);
        }
        return;
    }
    owner_fused_stats().cohort_batched_calls.fetch_add(1, std::memory_order_relaxed);

    struct LaneUpdate {
        int completed = 0;
        std::optional<std::pair<Array, Array>> pending;
        int pending_pos = -1;
        std::vector<std::pair<int, std::pair<Array, Array>>> tape;
    };
    std::vector<LaneUpdate> updates(static_cast<size_t>(width));
    std::vector<int32_t> group_pos_vals;
    std::optional<Array> latent;
    const Array& norm_weight = weights.get(comp + ".norm.weight");

    if (ratio == 1) {
        group_pos_vals.reserve(static_cast<size_t>(total_rows));
        for (int i = 0; i < width; ++i) {
            updates[static_cast<size_t>(i)].completed = lengths[static_cast<size_t>(i)];
            for (int r = 0; r < lengths[static_cast<size_t>(i)]; ++r) {
                group_pos_vals.push_back(static_cast<int32_t>(starts[static_cast<size_t>(i)] + r));
            }
        }
        latent = rms_norm(kv, norm_weight, cfg.norm_eps);
    } else {
        // Pending rows of odd lanes come first in the pooled source, then the new rows.
        std::vector<Array> pending_kv, pending_sc;
        std::vector<int32_t> pair_rows;
        for (int i = 0; i < width; ++i) {
            const auto& pend = sessions[static_cast<size_t>(i)]->ratio2_pending[static_cast<size_t>(owner_idx)];
            if (pend.has_pending) {
                pending_kv.push_back(*pend.kv_f32);
                pending_sc.push_back(*pend.score_f32);
            }
        }
        const int n_pending = static_cast<int>(pending_kv.size());
        int pending_slot = 0;
        for (int i = 0; i < width; ++i) {
            auto& upd = updates[static_cast<size_t>(i)];
            const int start = starts[static_cast<size_t>(i)];
            const int len = lengths[static_cast<size_t>(i)];
            const int off = offsets[static_cast<size_t>(i)];
            const int had = (start % 2) != 0 ? 1 : 0;
            const int pairs = (len + had) / 2;
            for (int g = 0; g < pairs; ++g) {
                const int first = 2 * g - had;
                pair_rows.push_back(first < 0 ? pending_slot : n_pending + off + first);
                pair_rows.push_back(n_pending + off + first + 1);
                group_pos_vals.push_back(static_cast<int32_t>(start - had + 2 * g));
            }
            pending_slot += had;
            upd.completed = pairs;
            if (((len + had) % 2) != 0) {
                upd.pending = gather_owner_row(kv, *scores, off + len - 1);
                upd.pending_pos = start + len - 1;
            }
            if (sessions[static_cast<size_t>(i)]->active_step) {
                for (int r = 0; r < len; ++r) {
                    if (((start + r) % 2) != 0) continue;
                    if (upd.pending && r == len - 1) {
                        upd.tape.emplace_back(start + r, *upd.pending);
                    } else {
                        upd.tape.emplace_back(start + r, gather_owner_row(kv, *scores, off + r));
                    }
                }
            }
        }
        const int completed = static_cast<int>(group_pos_vals.size());
        if (completed > 0) {
            Array kv_src = kv;
            Array sc_src = *scores;
            if (n_pending > 0) {
                pending_kv.push_back(kv);
                pending_sc.push_back(*scores);
                kv_src = mx::concatenate(pending_kv, 0);
                sc_src = mx::concatenate(pending_sc, 0);
            }
            const Array pairs(pair_rows.data(), {completed, 2}, mx::int32);
            latent = ratio2_pool_norm_fusable(kv_src, sc_src, pairs, norm_weight)
                         ? ratio2_pool_norm_gpu(kv_src, sc_src, pairs, norm_weight, cfg.norm_eps)
                         : ratio2_pool_norm_stock(kv_src, sc_src, pairs, norm_weight, cfg.norm_eps);
        }
    }

    std::optional<OwnerPacked> packed;
    if (latent.has_value()) {
        const Array group_positions(group_pos_vals.data(), {static_cast<int>(group_pos_vals.size())}, mx::int32);
        int active_lanes = 0;
        int last_active = -1;
        for (int i = 0; i < width; ++i) {
            if (updates[static_cast<size_t>(i)].completed > 0) {
                ++active_lanes;
                last_active = i;
            }
        }
        const std::string idx_wk = idx_p + ".wk";
        bool batch_idx_wk = exact_lanes || active_lanes <= 1;
        if (!batch_idx_wk && weights.trellis_linear(idx_wk) != nullptr) {
            batch_idx_wk = true;
            for (int i = 0; i < width; ++i) {
                const int c = updates[static_cast<size_t>(i)].completed;
                if (c <= 0) continue;
                if (c < 64 || (i != last_active && (c % 64) != 0)) {
                    batch_idx_wk = false;
                    break;
                }
            }
        }
        Array idx_raw(0.0f);
        if (batch_idx_wk) {
            owner_fused_stats().cohort_batched_idx_wk_calls.fetch_add(1, std::memory_order_relaxed);
            idx_raw = decode_linear(weights, *latent, idx_wk, exact_lanes);
        } else {
            std::vector<Array> parts;
            parts.reserve(static_cast<size_t>(active_lanes));
            int off = 0;
            for (int i = 0; i < width; ++i) {
                const int c = updates[static_cast<size_t>(i)].completed;
                if (c <= 0) continue;
                parts.push_back(decode_linear(
                    weights, mx::slice(*latent, {off, 0}, {off + c, latent->shape(1)}),
                    idx_wk, exact_lanes));
                off += c;
            }
            idx_raw = mx::concatenate(parts, 0);
        }
        packed = owner_rope_pack_fp4(cfg, *latent, idx_raw,
                                     weights.get(idx_p + ".k_norm.weight"), inv_freqs, group_positions);
    }

    // Publish lane state only after all validation and compute graphs succeed.
    const int completed_total = static_cast<int>(group_pos_vals.size());
    int row = 0;
    for (int i = 0; i < width; ++i) {
        auto& session = *sessions[static_cast<size_t>(i)];
        auto& upd = updates[static_cast<size_t>(i)];
        if (upd.completed > 0) {
            auto& pool = session.global_pools[static_cast<size_t>(owner_idx)];
            if (upd.completed == completed_total) {
                pool.append_gpu(packed->main, packed->index);
            } else {
                pool.append_gpu(mx::slice(packed->main, {row, 0}, {row + upd.completed, packed->main.shape(1)}),
                                mx::slice(packed->index, {row, 0}, {row + upd.completed, packed->index.shape(1)}));
            }
            row += upd.completed;
            if (active_profile) {
                const auto* slab = pool.page_ptr(0);
                profile_lane_roots(ProfilePhase::kv_append, profile_roots, slab->main_bytes, slab->index_bytes);
            }
        }
        if (ratio != 2) continue;
        auto& pend = session.ratio2_pending[static_cast<size_t>(owner_idx)];
        pend.has_pending = upd.pending.has_value();
        pend.pending_pos = upd.pending_pos;
        if (upd.pending) {
            pend.kv_f32 = upd.pending->first;
            pend.score_f32 = upd.pending->second;
        } else {
            pend.kv_f32.reset();
            pend.score_f32.reset();
        }
        if (session.active_step) {
            for (const auto& [pos, rows] : upd.tape) {
                session.record_ratio2_tape_gpu(static_cast<size_t>(owner_idx), pos, rows.first, rows.second);
            }
        }
        if (active_profile && pend.has_pending) {
            profile_lane_roots(ProfilePhase::kv_append, profile_roots, *pend.kv_f32, *pend.score_f32);
        }
    }
}

// Pure GPU Compressor + PackedKV append.
inline void compress_and_append_owner(const Array& x_norm,
                                      int start_pos,
                                      int layer,
                                      Session& session,
                                      const Weights& weights,
                                      const std::string& attn_prefix,
                                      bool exact_lanes,
                                      const Array& inv_freqs,
                                      const PrecomputedOwnerProjection* precomputed_owner = nullptr) {
    if (x_norm.shape(0) <= 0) return;
    const std::string comp_p = attn_prefix + ".compressor";
    const int ratio = session.config.compress_ratio(layer);
    if (ratio == 1) {
        auto kv = (precomputed_owner != nullptr)
                      ? precomputed_owner->kv
                      : decode_linear(weights, x_norm, comp_p + ".wkv", exact_lanes);
        append_owner_projection(kv, nullptr, start_pos, layer, session, weights, attn_prefix, exact_lanes, inv_freqs);
    } else if (ratio == 2) {
        if (precomputed_owner != nullptr && precomputed_owner->scores.has_value()) {
            append_owner_projection(precomputed_owner->kv, &*precomputed_owner->scores, start_pos, layer,
                                    session, weights, attn_prefix, exact_lanes, inv_freqs);
        } else {
            auto [kv, scores] = compressor_projections(x_norm, weights, comp_p, exact_lanes);
            append_owner_projection(kv, &scores, start_pos, layer, session, weights, attn_prefix, exact_lanes, inv_freqs);
        }
    } else {
        throw std::invalid_argument("unsupported compress_ratio");
    }
}

// GPU Metal kernel: unpack FP4 (E2M1FN + UE8M0) packed index_k [rows, idx_stride] -> [rows, hdim] bf16.
inline Array dequant_index_k_bf16_gpu(const Array& index_k_packed, int hdim, int gs,
                                        const Array* row_ids = nullptr) {
    const int packed_rows = index_k_packed.shape(0);
    const int rows = row_ids ? static_cast<int>(row_ids->size()) : packed_rows;
    const int idx_stride = index_k_packed.shape(1);
    const int half_dim = hdim / 2;
    const int total = rows * half_dim;
    if (total == 0) {
        return mx::zeros({rows, hdim}, mx::bfloat16);
    }
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_dequant_index_k",
        {"index_k", "total_pairs", "row_ids", "packed_rows"},
        {"out"},
        R"metal(
        const uint gid = thread_position_in_grid.x;
        if (gid >= uint(total_pairs)) return;
        const uint row = gid / uint(HALF_DIM);
        const uint pair = gid % uint(HALF_DIM);
        const uint d = pair * 2u;
        // Causal selection will discard the padding in a final partial block.
        const uint src = GATHERED ? min(uint(row_ids[row]), uint(packed_rows) - 1u) : row;
        const auto k_row = index_k + size_t(src) * uint(IDX_STRIDE);
        const float sc = dsv41_ue8m0_to_f32(k_row[uint(HALF_DIM) + (d / uint(GS))]);
        const uchar pk = k_row[pair];
        const size_t dst = size_t(row) * uint(HDIM) + d;
        out[dst] = bfloat(dsv41_e2m1fn_to_f32(pk & 0xFu) * sc);
        out[dst + 1u] = bfloat(dsv41_e2m1fn_to_f32((pk >> 4) & 0xFu) * sc);
        )metal",
        quant::kQuantMetalHeader);
    const uint32_t gx = static_cast<uint32_t>(((total + 255) / 256) * 256);
    auto ids = row_ids ? mx::contiguous(*row_ids) : Array({0, 0}, mx::int32);
    profile_materialize(index_k_packed, ids);
    auto result = kernel({index_k_packed, Array(total, mx::int32), std::move(ids), Array(packed_rows, mx::int32)},
                  {{rows, hdim}}, {mx::bfloat16},
                  {gx, 1u, 1u}, {256u, 1u, 1u},
                  {{"HDIM", hdim}, {"HALF_DIM", half_dim}, {"GS", gs}, {"IDX_STRIDE", idx_stride},
                   {"GATHERED", row_ids != nullptr}},
                  std::nullopt, false, {})[0];
    profile_eval(ProfilePhase::indexer_dequant, result);
    return result;
}

// GPU Metal kernel: reduce precomputed BF16 indexer dots [q_len * n_heads, kn] with ReLU * iw,
// apply causal and candidate masks, and emit scores + uint64 sortable keys.
template <bool StoreScores>
inline std::vector<Array> indexer_reduce_dots_gpu(
    const Array& dots,
    const Array& iw,
    const Array& cand_mask,
    int q_len,
    int n_heads,
    int kn,
    int k_offset,
    int q_start_pos,
    int ratio,
    int block_size,
    int mask_words,
    bool uses_cands,
    const Array* row_ids = nullptr) {
    static const auto kernel = vf::metal_kernel(
        StoreScores ? "vf_dsv41_indexer_reduce_dots" : "vf_dsv41_indexer_reduce_keys",
        {"dots", "iw", "cand_mask", "params", "row_ids"},
        StoreScores ? std::vector<std::string>{"scores", "keys"} : std::vector<std::string>{"keys"},
        R"metal(
        const uint g_loc = thread_position_in_grid.x;
        const uint t = thread_position_in_grid.y;
        const uint kn = uint(params[0]);
        const uint q_len = uint(params[1]);
        if (g_loc >= kn || t >= q_len) return;
        const size_t out_idx = size_t(t) * kn + g_loc;
        const uint g = GATHERED ? uint(row_ids[out_idx]) : uint(params[7]) + g_loc;
        const int comp_len = (params[2] + int(t) + 1) / params[3];
        if (int(g) >= comp_len) {
            DSV41_STORE_SCORE(out_idx, -INFINITY);
            keys[out_idx] = dsv41_score_to_sort_key(-INFINITY, g);
            return;
        }
        if (params[4] != 0) {
            const uint b = g / uint(params[5]);
            const size_t w_idx = size_t(t) * uint(params[6]) + (b >> 5);
            if (((cand_mask[w_idx] >> (b & 31u)) & 1u) == 0u) {
                DSV41_STORE_SCORE(out_idx, -INFINITY);
                keys[out_idx] = dsv41_score_to_sort_key(-INFINITY, g);
                return;
            }
        }
        const size_t t_dot_base = size_t(t) * uint(N_HEADS) * kn + g_loc;
        const size_t t_iw_base = size_t(t) * uint(N_HEADS);
        float sum = 0.0f;
        for (uint h = 0u; h < uint(N_HEADS); ++h) {
            const float s_bf16 = float(dots[t_dot_base + size_t(h) * kn]);
            const float relu_s = s_bf16 > 0.0f ? s_bf16 : 0.0f;
            const float wh = float(iw[t_iw_base + h]);
            sum += float(bfloat(relu_s * wh));
        }
        const float final_s = float(bfloat(sum));
        DSV41_STORE_SCORE(out_idx, final_s);
        keys[out_idx] = dsv41_score_to_sort_key(final_s, g);
        )metal",
        std::string(quant::kQuantMetalHeader) + (StoreScores
            ? "\n#define DSV41_STORE_SCORE(i, x) scores[i] = (x)\n"
            : "\n#define DSV41_STORE_SCORE(i, x) ((void)0)\n"));

    std::array<int32_t, 8> pvals{kn, q_len, q_start_pos, ratio,
                                 uses_cands ? 1 : 0, block_size, mask_words, k_offset};
    auto pbuf = mx::allocator::malloc(sizeof(pvals));
    std::memcpy(pbuf.buffer().raw_ptr(), pvals.data(), sizeof(pvals));
    Array params(std::move(pbuf), {8}, mx::int32);

    const uint32_t gx = static_cast<uint32_t>(((kn + 63) / 64) * 64);
    const uint32_t gy = static_cast<uint32_t>(q_len);
    const mx::Shape shape{q_len, kn};
    auto shapes = StoreScores ? std::vector<mx::Shape>{shape, shape} : std::vector<mx::Shape>{shape};
    auto dtypes = StoreScores ? std::vector<mx::Dtype>{mx::float32, mx::uint64}
                              : std::vector<mx::Dtype>{mx::uint64};
    return kernel({mx::contiguous(dots), mx::contiguous(iw), mx::contiguous(cand_mask), params,
                   row_ids ? mx::contiguous(*row_ids) : params},
                  shapes, dtypes, {gx, gy, 1u}, {64u, 1u, 1u},
                  {{"N_HEADS", n_heads}, {"GATHERED", row_ids != nullptr}},
                  std::nullopt, false, {});
}

inline std::pair<Array, Array> indexer_reduce_dots_and_keys_gpu(
    const Array& dots, const Array& iw, const Array& cand_mask, int q_len, int n_heads, int kn,
    int k_offset, int q_start_pos, int ratio, int block_size, int mask_words, bool uses_cands,
    const Array* row_ids = nullptr) {
    auto res = indexer_reduce_dots_gpu<true>(dots, iw, cand_mask, q_len, n_heads, kn, k_offset,
                                           q_start_pos, ratio, block_size, mask_words, uses_cands, row_ids);
    return {std::move(res[0]), std::move(res[1])};
}

// VESPERFORGE_DSV41_INDEXER_NAX=0 selects the stock dequantize, matmul and reduce graph for an A/B run.
// The kernel reads the 68-byte rows of the 32-wide checkpoint group as aligned words.
inline bool indexer_nax_route(mx::Dtype dtype, int n_heads, int hdim, int gs) {
    if (!mx::metal::is_nax_available() || dtype != mx::bfloat16 || n_heads != 32 || hdim != 128 || gs != 32) {
        return false;
    }
    const auto* value = std::getenv("VESPERFORGE_DSV41_INDEXER_NAX");
    return !(value && std::string_view(value) == "0");
}

// MLX runs a matmul of at most 64 rows, or of at most 64 columns, as two FP32 halves of K that
// it adds at the end. Larger shapes accumulate 16-wide K steps in place.
inline bool indexer_nax_split_k(int q_len, int kn) {
    return q_len * 32 <= 64 || kn <= 64;
}

inline constexpr int indexer_nax_rows = 16;
// Split K stages all 32 dots per key instead of reusing the 16-head reduction buffer.
inline constexpr int indexer_nax_split_rows = 8;
inline constexpr int indexer_nax_tiles = 8;
inline constexpr int indexer_nax_prefill_rows = 64;
inline constexpr int indexer_nax_prefill_m32_rows = 8;

inline constexpr int indexer_long_visible = 65536;
// A u32 token key keeps a 16-bit position, so it covers shards of at most this width.
inline constexpr int indexer_u32_key_width = 65536;

// A prefill tile of 64 rows reuses each unpacked key tile for four or eight query rows per simdgroup
// at every prefix length. VESPERFORGE_DSV41_INDEXER_BM64=0 selects the 16-row NAX tile for an A/B run.
inline bool indexer_nax_wide_prefill() {
    const auto* value = std::getenv("VESPERFORGE_DSV41_INDEXER_BM64");
    return !(value && std::string_view(value) == "0");
}

// Wide prefill tiles issue one 32x32x128 MPP matmul with 8 SIMD groups (<16 KB TG memory).
// VESPERFORGE_DSV41_INDEXER_NAX_M32=0 selects the 16x32x16 wide NAX tile for an A/B run.
inline bool indexer_nax_m32_prefill() {
    const auto* value = std::getenv("VESPERFORGE_DSV41_INDEXER_NAX_M32");
    return !(value && std::string_view(value) == "0");
}

// Skip fully masked 32-key tiles per SIMD group when computing non-block scores.
// VESPERFORGE_DSV41_INDEXER_MASK_SKIP=0 disables the skip for an A/B run.
inline bool indexer_mask_skip_enabled() {
    const auto* value = std::getenv("VESPERFORGE_DSV41_INDEXER_MASK_SKIP");
    return !(value && std::string_view(value) == "0");
}


// Bind one cache, block list or mask per lane without materializing a padded input.
inline void add_indexer_cohort_bindings(std::vector<std::string>& inputs, std::string& source,
                                       std::string_view type, const std::string& name) {
    for (int i = 0; i < 4; ++i) inputs.push_back(name + std::to_string(i));
    source += "const device " + std::string(type) + "* " + name + " = cohort_row == 0 ? " +
              name + "0 : cohort_row == 1 ? " + name + "1 : cohort_row == 2 ? " + name + "2 : " + name + "3;\n";
}

inline void append_indexer_cohort_inputs(std::vector<Array>& inputs, std::span<const Array> lanes) {
    assert(!lanes.empty() && lanes.size() <= 4);
    for (size_t i = 0; i < 4; ++i) inputs.push_back(mx::contiguous(lanes[std::min(i, lanes.size() - 1)]));
}

inline bool indexer_cohort_device_arrays(std::span<const Array> lanes) {
    return std::all_of(lanes.begin(), lanes.end(), [](const Array& a) { return a.size() >= 8; });
}

// Score keys [k_offset, k_offset + kn) of the FP4 index cache without a BF16 key copy or a dots
// buffer. Each simdgroup owns one query row and each threadgroup unpacks a 32-key tile once into
// threadgroup memory for all its rows. The dots follow the MLX matmul accumulation order
// (`indexer_nax_split_k`) and the head reduction matches `indexer_reduce_dots_gpu` bit for bit.
// With `key_u32` each token key holds the score rank above its position in the shard
// (`indexer_u32_key_width`) and `indexer_local_shortlist` restores the full key.
template <bool StoreScores, bool StoreBlocks = false, bool StoreRanks = false, bool Cohort = false>
inline std::vector<Array> indexer_score_nax_gpu(
    const Array& iq, const Array& iw, const Array& index_k_packed, const Array& cand_mask,
    int k_offset, int kn, int q_start_pos, int ratio, int block_size, int mask_words,
    bool uses_cands, int gs, bool split_k, bool key_u32,
    std::span<const Array> slabs = {}, std::span<const Array> masks = {}, std::span<const int> starts = {}) {
    static_assert(!StoreScores || (!StoreBlocks && !StoreRanks));
    static_assert(!Cohort || StoreScores);
    assert(!((StoreScores || StoreRanks) && key_u32) && (!key_u32 || kn <= indexer_u32_key_width));
    const int q_len = Cohort ? 1 : iq.shape(0);
    const int idx_stride = index_k_packed.shape(1);
    static const auto kernel = [] {
        std::vector<std::string> inputs{"iq", "iw", "lane_params"};
        std::string source;
        if constexpr (Cohort) {
            source = R"metal(
                const int cohort_row = int(threadgroup_position_in_grid.z);
                const device int* params = lane_params + cohort_row * 8;
                constexpr bool cohort = true;
            )metal";
            add_indexer_cohort_bindings(inputs, source, "uchar", "index_k");
            add_indexer_cohort_bindings(inputs, source, "uint", "cand_mask");
        } else {
            inputs.insert(inputs.end(), {"index_k", "cand_mask"});
            source = R"metal(
                constexpr int cohort_row = 0;
                const auto params = lane_params;
                constexpr bool cohort = false;
            )metal";
        }
        source += R"metal(
        constexpr int tile = 32;
        constexpr int dim = 128;
        constexpr int half_dim = 64;
        constexpr int heads = 32;
        constexpr int bank_stride = dim + 8;
        constexpr int dot_stride = tile + 4;
        const int kn = params[0];
        const int q_len = params[1];
        const int q_start = params[2];
        const int ratio = params[3];
        const int masked = params[4];
        const int block_size = params[5];
        const int mask_words = params[6];
        const int k_offset = params[7];
        const int sg = int(simdgroup_index_in_threadgroup);
        const int lane = int(thread_index_in_simdgroup);
        const int tid = int(thread_index_in_threadgroup);
        const int first_row = int(threadgroup_position_in_grid.y) * ROW_GROUPS * ROWS;
        const int last_row = min(first_row + ROW_GROUPS * ROWS, q_len) - 1;
        const int tg_comp_len = (q_start + last_row + 1) / ratio;
        const int span_first = int(threadgroup_position_in_grid.x) * TILES * tile;

        // The E2M1 table of `dsv41_e2m1fn_to_f32` without a divergent constant memory read.
        const auto e2m1 = [](uint n) {
            const uint m = n & 7u;
            const uint mag = m < 2u ? m * 0x3F000000u : ((126u + (m >> 1)) << 23) | ((m & 1u) << 22);
            return as_type<float>(((n & 8u) << 28) | mag);
        };
        constexpr int head_batch = ROW_GROUPS == 1 ? 16 : 8;
        threadgroup bfloat bank[tile * bank_stride];
        threadgroup bfloat reduced[SPLIT_K ? ROWS : 1][SPLIT_K ? heads : 1][SPLIT_K ? dot_stride : 1];
        threadgroup bfloat terms[SPLIT_K ? 1 : ROWS][head_batch][dot_stride];
        static_assert(sizeof(bank) + sizeof(reduced) + sizeof(terms) < 32 * 1024);
        static_assert(!USE_M32 || sizeof(bank) + sizeof(reduced) + sizeof(terms) < 16 * 1024);

        using Extents = metal::dextents<int32_t, 2>;
        using Strides = metal::array<int32_t, 2>;
        using DeviceTile = metal::tensor<device bfloat, Extents, metal::tensor_inline>;
        using SharedTile = metal::tensor<threadgroup bfloat, Extents, metal::tensor_inline>;
        // 16 x 32 x 16 fragments as in the MLX NAX GEMM. Each lane keeps its query fragments.
        const int qid = lane >> 2;
        const int fm = (qid & 4) | ((lane >> 1) & 3);
        const int fn = ((qid & 2) | (lane & 1)) * 4;
        const int first_query = min(first_row + sg, q_len - 1);
        const auto query_frag = [&](int q, int m, int kk, int i) {
            return bfloat4(*reinterpret_cast<const device packed_bfloat4*>(iq + size_t(cohort_row + q) * heads * dim +
                (m * 16 + fm + i * 8) * dim + kk * 16 + fn));
        };
        bfloat4 aq[2][8][2];
        float cached_weights[2][2];
        if constexpr (!SPLIT_K && ROW_GROUPS == 1) {
            for (int m = 0; m < 2; ++m) {
                for (int i = 0; i < 2; ++i) {
                    cached_weights[m][i] = float(iw[(cohort_row + first_query) * heads + m * 16 + fm + i * 8]);
                }
                for (int kk = 0; kk < 8; ++kk) {
                    for (int i = 0; i < 2; ++i) {
                        aq[m][kk][i] = query_frag(first_query, m, kk, i);
                    }
                }
            }
        }

        for (int t = 0; t < TILES; ++t) {
            const int first = span_first + t * tile;
            if (first >= kn) break;
            const bool tg_live = k_offset + first < tg_comp_len;
            if (tg_live) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int i = tid; i < tile * (dim / 8); i += ROWS * 32) {
                    const int col = i / (dim / 8);
                    const int word = i % (dim / 8);
                    bfloat4 lo = bfloat4(0);
                    bfloat4 hi = bfloat4(0);
                    if (first + col < kn && (!cohort || k_offset + first + col < tg_comp_len)) {
                        const device uchar* k_row = index_k + size_t(k_offset + first + col) * IDX_STRIDE;
                        const uint packed = *reinterpret_cast<const device uint*>(k_row + word * 4);
                        const float sc = dsv41_ue8m0_to_f32(k_row[dim / 2 + (word * 8) / GS]);
                        for (int j = 0; j < 4; ++j) {
                            const uint pk = (packed >> (8 * j)) & 0xFFu;
                            const bfloat even = bfloat(e2m1(pk & 0xFu) * sc);
                            const bfloat odd = bfloat(e2m1(pk >> 4) * sc);
                            if (j < 2) {
                                lo[2 * j] = even;
                                lo[2 * j + 1] = odd;
                            } else {
                                hi[2 * j - 4] = even;
                                hi[2 * j - 3] = odd;
                            }
                        }
                    }
                    auto* dst = reinterpret_cast<threadgroup bfloat4*>(bank + col * bank_stride + word * 8);
                    dst[0] = lo;
                    dst[1] = hi;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            // A wide tile keeps the key bank while each simdgroup streams four or eight query rows
            // through the same head reduction buffer.
            DSV41_UNROLL_RANK_ROWS
            for (int group = 0; group < ROW_GROUPS; ++group) {
                const int row = first_row + group * ROWS + sg;
                const bool row_live = row < q_len;
                const int q_row = min(row, q_len - 1);
                const int comp_len = (q_start + q_row + 1) / ratio;
                const bool live = row_live && k_offset + first < comp_len;
                const int g_loc = first + lane;
                const int g = k_offset + g_loc;
                bool keep = live && g_loc < kn && g < comp_len;
                if (keep && masked != 0) {
                    const int b = g / block_size;
                    keep = ((cand_mask[size_t(row) * mask_words + (b >> 5)] >> (b & 31)) & 1u) != 0u;
                }
                float sum = 0.0f;
                if (live && (!MASK_SKIP || masked == 0 || simd_any(keep))) {
                    if constexpr (SPLIT_K) {
                        DeviceTile query((device bfloat*)iq + size_t(cohort_row + q_row) * heads * dim, Extents(dim, heads), Strides{1, dim});
                        SharedTile key_tile(bank, Extents(dim, tile), Strides{1, bank_stride});
                        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
                            heads, tile, half_dim, false, true, true,
                            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
                        mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
                        auto a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
                        using Left = decltype(query.template slice<half_dim, heads>(0, 0));
                        using Right = decltype(key_tile.template slice<half_dim, tile>(0, 0));
                        auto lo = op.template get_destination_cooperative_tensor<Left, Right, float>();
                        auto hi = op.template get_destination_cooperative_tensor<Left, Right, float>();
                        for (uint16_t i = 0; i < lo.get_capacity(); ++i) {
                            lo[i] = 0.0f;
                            hi[i] = 0.0f;
                        }
                        a.load(query.template slice<half_dim, heads>(0, 0));
                        auto key_lo = key_tile.template slice<half_dim, tile>(0, 0);
                        op.run(a, key_lo, lo);
                        a.load(query.template slice<half_dim, heads>(half_dim, 0));
                        auto key_hi = key_tile.template slice<half_dim, tile>(half_dim, 0);
                        op.run(a, key_hi, hi);
                        auto dots = op.template get_destination_cooperative_tensor<Left, Right, bfloat>();
                        for (uint16_t i = 0; i < lo.get_capacity(); ++i) dots[i] = bfloat(lo[i] + hi[i]);
                        SharedTile target(&reduced[sg][0][0], Extents(tile, heads), Strides{1, dot_stride});
                        dots.store(target);
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        if (keep) {
                            for (int h = 0; h < heads; ++h) {
                                const float dot = float(reduced[sg][h][lane]);
                                const float relu = dot > 0.0f ? dot : 0.0f;
                                sum += float(bfloat(relu * float(iw[(cohort_row + row) * heads + h])));
                            }
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    } else if constexpr (USE_M32) {
                        DeviceTile query((device bfloat*)iq + size_t(cohort_row + q_row) * heads * dim, Extents(dim, heads), Strides{1, dim});
                        SharedTile key_tile(bank, Extents(dim, tile), Strides{1, bank_stride});
                        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
                            heads, tile, dim, false, true, true,
                            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
                        mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
                        auto c = op.template get_destination_cooperative_tensor<
                            decltype(query.template slice<dim, heads>(0, 0)),
                            decltype(key_tile.template slice<dim, tile>(0, 0)), float>();
                        for (uint16_t e = 0; e < c.get_capacity(); ++e) c[e] = 0.0f;
                        auto qa = query.template slice<dim, heads>(0, 0);
                        auto kb = key_tile.template slice<dim, tile>(0, 0);
                        op.run(qa, kb, c);
                        for (int m = 0; m < 2; ++m) {
                            for (int h0 = 0; h0 < 16; h0 += head_batch) {
                                for (int h = h0; h < h0 + head_batch; h += 8) {
                                    const int i = h / 8;
                                    const float weight = float(iw[(cohort_row + q_row) * heads + m * 16 + fm + h]);
                                    for (int tn = 0; tn < 2; ++tn) {
                                        for (int j = 0; j < 4; ++j) {
                                            const int e = (m * 2 + tn) * 8 + i * 4 + j;
                                            const float dot = float(bfloat(c[e]));
                                            const float relu = dot > 0.0f ? dot : 0.0f;
                                            terms[sg][fm + h - h0][tn * 16 + fn + j] = bfloat(relu * weight);
                                        }
                                    }
                                }
                                simdgroup_barrier(mem_flags::mem_threadgroup);
                                if (keep) {
                                    for (int h = 0; h < head_batch; ++h) sum += float(terms[sg][h][lane]);
                                }
                                simdgroup_barrier(mem_flags::mem_threadgroup);
                            }
                        }
                    } else {
                        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
                            16, 32, 16, false, true, true,
                            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
                        mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
                        auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
                        auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
                        auto c0 = op.template get_destination_cooperative_tensor<
                            metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
                        auto c1 = op.template get_destination_cooperative_tensor<
                            metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
                        for (int e = 0; e < 16; ++e) {
                            c0[e] = 0.0f;
                            c1[e] = 0.0f;
                        }
                        for (int kk = 0; kk < 8; ++kk) {
                            for (int tn = 0; tn < 2; ++tn) {
                                for (int i = 0; i < 2; ++i) {
                                    const bfloat4 b = *reinterpret_cast<threadgroup const bfloat4*>(
                                        bank + (tn * 16 + fm + i * 8) * bank_stride + kk * 16 + fn);
                                    for (int j = 0; j < 4; ++j) ct_b[tn * 8 + i * 4 + j] = b[j];
                                }
                            }
                            const bfloat4 q0_lo = ROW_GROUPS == 1 ? aq[0][kk][0] : query_frag(q_row, 0, kk, 0);
                            const bfloat4 q0_hi = ROW_GROUPS == 1 ? aq[0][kk][1] : query_frag(q_row, 0, kk, 1);
                            for (int j = 0; j < 4; ++j) {
                                ct_a[j] = q0_lo[j];
                                ct_a[4 + j] = q0_hi[j];
                            }
                            op.run(ct_a, ct_b, c0);
                            const bfloat4 q1_lo = ROW_GROUPS == 1 ? aq[1][kk][0] : query_frag(q_row, 1, kk, 0);
                            const bfloat4 q1_hi = ROW_GROUPS == 1 ? aq[1][kk][1] : query_frag(q_row, 1, kk, 1);
                            for (int j = 0; j < 4; ++j) {
                                ct_a[j] = q1_lo[j];
                                ct_a[4 + j] = q1_hi[j];
                            }
                            op.run(ct_a, ct_b, c1);
                        }
                        // Round each head term to BF16 and add in head order. Wide
                        // tiles stream eight heads at a time through the shared buffer.
                        for (int m = 0; m < 2; ++m) {
                            for (int h0 = 0; h0 < 16; h0 += head_batch) {
                                for (int h = h0; h < h0 + head_batch; h += 8) {
                                    const int i = h / 8;
                                    const float weight = ROW_GROUPS == 1 ? cached_weights[m][i]
                                        : float(iw[(cohort_row + q_row) * heads + m * 16 + fm + h]);
                                    for (int tn = 0; tn < 2; ++tn) {
                                        for (int j = 0; j < 4; ++j) {
                                            const int e = tn * 8 + i * 4 + j;
                                            const float dot = float(bfloat(m == 0 ? c0[e] : c1[e]));
                                            const float relu = dot > 0.0f ? dot : 0.0f;
                                            terms[sg][fm + h - h0][tn * 16 + fn + j] = bfloat(relu * weight);
                                        }
                                    }
                                }
                                simdgroup_barrier(mem_flags::mem_threadgroup);
                                if (keep) {
                                    for (int h = 0; h < head_batch; ++h) sum += float(terms[sg][h][lane]);
                                }
                                simdgroup_barrier(mem_flags::mem_threadgroup);
                            }
                        }
                    }
                }
                const float score = keep ? float(bfloat(sum)) : -INFINITY;
                DSV41_STORE_BLOCK();
                if (row_live && g_loc < kn) {
                    const size_t out_idx = size_t(cohort_row + row) * kn + g_loc;
                    DSV41_STORE_SCORE(out_idx, score);
                    if constexpr (STORE_RANKS) {
                        keys[out_idx] = ushort(dsv41_score_rank16(score));
                    } else if constexpr (KEY_U32) {
                        keys[out_idx] = (dsv41_score_rank16(score) << 16) | uint(g_loc);
                    } else {
                        keys[out_idx] = cohort && g >= comp_len ? ~0ul : dsv41_score_to_sort_key(score, uint(g));
                    }
                }
            }
        }
        )metal";
        return vf::metal_kernel(
            Cohort ? "vf_dsv41_indexer_nax_cohort_scores" : StoreScores ? "vf_dsv41_indexer_nax_scores" :
                StoreRanks ? (StoreBlocks ? "vf_dsv41_indexer_nax_block_ranks" : "vf_dsv41_indexer_nax_ranks") :
                StoreBlocks ? "vf_dsv41_indexer_nax_blocks" : "vf_dsv41_indexer_nax_keys",
            inputs, StoreScores ? std::vector<std::string>{"scores", "keys"} :
                StoreBlocks ? std::vector<std::string>{"block_keys", "keys"} : std::vector<std::string>{"keys"},
            source,
        std::string("#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n") +
            quant::kQuantMetalHeader +
            (StoreRanks ? "\n#define DSV41_UNROLL_RANK_ROWS _Pragma(\"clang loop unroll(full)\")\n"
                        : "\n#define DSV41_UNROLL_RANK_ROWS\n") +
            (StoreScores ? "\n#define DSV41_STORE_SCORE(i, x) scores[i] = (x)\n"
                         : "\n#define DSV41_STORE_SCORE(i, x) ((void)0)\n") +
            (StoreBlocks ? R"metal(
#define DSV41_STORE_BLOCK() do { \
    constexpr int block_width = 8; \
    const ushort first_lane = ushort(lane & ~(block_width - 1)); \
    float best = max(-INFINITY, score); \
    best = max(best, simd_shuffle_xor(best, 4)); \
    best = max(best, simd_shuffle_xor(best, 2)); \
    best = max(best, simd_shuffle_xor(best, 1)); \
    if (row_live && g_loc < kn && lane == first_lane) { \
        const int block = g / block_width; \
        if (comp_len > 0 && block == (comp_len - 1) / block_width) best = INFINITY; \
        const size_t dst = size_t(row) * ((kn + block_width - 1) / block_width) + g_loc / block_width; \
        if constexpr (STORE_RANKS) block_keys[dst] = ushort(dsv41_score_rank16(best)); \
        else block_keys[dst] = dsv41_score_to_sort_key(best, uint(block)); \
    } \
} while (false)
)metal" : "\n#define DSV41_STORE_BLOCK() ((void)0)\n"));

    }();

    const int width = iq.shape(0);
    std::array<int32_t, Cohort ? 32 : 8> pvals{};
    for (int i = 0; i < (Cohort ? width : 1); ++i) {
        const std::array<int32_t, 8> lane{kn, q_len, Cohort ? starts[i] : q_start_pos, ratio,
                                         uses_cands ? 1 : 0, block_size,
                                         Cohort ? masks[i].shape(1) : mask_words, k_offset};
        std::copy(lane.begin(), lane.end(), pvals.begin() + i * lane.size());
    }
    auto pbuf = mx::allocator::malloc(sizeof(pvals));
    std::memcpy(pbuf.buffer().raw_ptr(), pvals.data(), sizeof(pvals));
    std::vector<Array> inputs{mx::contiguous(iq), mx::contiguous(iw),
                              Array(std::move(pbuf), {int(pvals.size())}, mx::int32)};
    if constexpr (Cohort) {
        append_indexer_cohort_inputs(inputs, slabs);
        append_indexer_cohort_inputs(inputs, masks);
    } else {
        inputs.insert(inputs.end(), {index_k_packed, mx::contiguous(cand_mask)});
    }

    const bool wide_prefill = !split_k && q_len >= indexer_nax_prefill_rows && indexer_nax_wide_prefill();
    const bool use_m32 = wide_prefill && indexer_nax_m32_prefill();
    const int rows = use_m32 ? indexer_nax_prefill_m32_rows
                             : std::min(q_len, split_k ? indexer_nax_split_rows : indexer_nax_rows);
    const int spans = (kn + indexer_nax_tiles * 32 - 1) / (indexer_nax_tiles * 32);
    const int row_groups = wide_prefill ? indexer_nax_prefill_rows / rows : 1;
    const int rows_per_tile = rows * row_groups;
    const int groups = (q_len + rows_per_tile - 1) / rows_per_tile;
    const mx::Shape shape{width, kn};
    auto shapes = StoreScores ? std::vector<mx::Shape>{shape, shape} : std::vector<mx::Shape>{shape};
    if constexpr (StoreBlocks) {
        assert(block_size == 8 && k_offset % 8 == 0);
        shapes.insert(shapes.begin(), {q_len, (kn + 7) / 8});
    }
    auto dtypes = StoreScores ? std::vector<mx::Dtype>{mx::float32, mx::uint64}
                              : std::vector<mx::Dtype>(StoreBlocks ? 2 : 1, mx::uint64);
    if constexpr (StoreRanks) std::fill(dtypes.begin(), dtypes.end(), mx::uint16);
    if (key_u32) dtypes.back() = mx::uint32;
    return kernel(inputs, shapes, dtypes, {spans * rows * 32, groups, Cohort ? width : 1}, {rows * 32, 1, 1},
                  {{"ROWS", rows}, {"ROW_GROUPS", row_groups}, {"TILES", indexer_nax_tiles}, {"GS", gs}, {"IDX_STRIDE", idx_stride},
                   {"SPLIT_K", split_k}, {"KEY_U32", key_u32}, {"STORE_RANKS", StoreRanks}, {"USE_M32", use_m32},
                   {"MASK_SKIP", !StoreBlocks && indexer_mask_skip_enabled()}},
                  std::nullopt, false, {});
}

inline thread_local uint64_t indexer_single_row_cohort_score_calls = 0;

inline std::optional<std::vector<Array>> indexer_score_single_row_cohort_gpu(
    const Array& iq, const Array& iw, std::span<const Array> slabs, std::span<const Array> masks,
    std::span<const int> starts, int ratio, int block_size, bool uses_cands, int gs, int topk) {
    const auto width = slabs.size();
    if (width < 2 || width > 4 || width != masks.size() || width != starts.size() ||
        iq.size() < 8 || iw.size() < 8 || int(width) != iq.shape(0) || int(width) != iw.shape(0) ||
        mx::default_device() != mx::Device::gpu || !indexer_nax_route(iq.dtype(), iq.shape(1), iq.shape(2), gs) ||
        iw.dtype() != mx::bfloat16 || !indexer_cohort_device_arrays(slabs) || !indexer_cohort_device_arrays(masks)) {
        return std::nullopt;
    }
    int max_vis = 0;
    int64_t sum_vis = 0;
    const int first_k = std::min(topk, slabs.front().shape(0));
    for (size_t i = 0; i < width; ++i) {
        const int visible = slabs[i].shape(0);
        if (visible < 256 || std::min(topk, visible) != first_k || (starts[i] + 1) / ratio != visible ||
            slabs[i].shape(1) != slabs.front().shape(1)) return std::nullopt;
        max_vis = std::max(max_vis, visible);
        sum_vis += visible;
    }
    if (max_vis > std::numeric_limits<int>::max() - indexer_nax_tiles * 32 ||
        4 * int64_t(width) * max_vis > 5 * sum_vis) return std::nullopt;

    ++indexer_single_row_cohort_score_calls;
    return indexer_score_nax_gpu<true, false, false, true>(
        iq, iw, slabs.front(), masks.front(), 0, max_vis, 0, ratio, block_size, 0,
        uses_cands, gs, true, false, slabs, masks, starts);
}

inline constexpr int indexer_k_chunk = 16384;

inline constexpr int indexer_shard_width(int queries) {
    return queries > 32 ? indexer_k_chunk / 2 : indexer_k_chunk;
}

struct IndexerScoreShards {
    std::vector<Array> scores;
    std::vector<Array> keys;
};

template <bool StoreScores = true>
inline IndexerScoreShards indexer_score_bf16_shards(
    const Array& iq_flat, const Array& iw, const Array& index_k_packed, const Array& cand_mask,
    int q_len, int n_heads, int hdim, int k_chunk, int q_start_pos, int ratio, int block_size,
    int mask_words, bool uses_cands, int gs, const Array* pre_dequant_k) {
    const int max_vis = index_k_packed.shape(0);
    const int idx_stride = index_k_packed.shape(1);
    IndexerScoreShards parts;
    if (indexer_nax_route(iq_flat.dtype(), n_heads, hdim, gs)) {
        const auto iq = mx::reshape(iq_flat, {q_len, n_heads, hdim});
        for (int k0 = 0; k0 < max_vis; k0 += k_chunk) {
            const int kn = std::min(k_chunk, max_vis - k0);
            auto partials = indexer_score_nax_gpu<StoreScores>(
                iq, iw, index_k_packed, cand_mask, k0, kn, q_start_pos, ratio, block_size, mask_words,
                uses_cands, gs, indexer_nax_split_k(q_len, kn), !StoreScores && k_chunk <= indexer_u32_key_width);
            if constexpr (StoreScores) parts.scores.push_back(std::move(partials[0]));
            parts.keys.push_back(std::move(partials.back()));
        }
        return parts;
    }
    for (int k0 = 0; k0 < max_vis; k0 += k_chunk) {
        const int kn = std::min(k_chunk, max_vis - k0);
        Array k_slice = pre_dequant_k
                            ? mx::slice(*pre_dequant_k, {k0, 0}, {k0 + kn, hdim})
                            : dequant_index_k_bf16_gpu(
                                  mx::slice(index_k_packed, {k0, 0}, {k0 + kn, idx_stride}),
                                  hdim, gs);
        auto dots = mx::matmul(iq_flat, mx::transpose(k_slice));
        auto partials = indexer_reduce_dots_gpu<StoreScores>(
            dots, iw, cand_mask, q_len, n_heads, kn, k0,
            q_start_pos, ratio, block_size, mask_words, uses_cands);
        if constexpr (StoreScores) parts.scores.push_back(std::move(partials[0]));
        parts.keys.push_back(std::move(partials.back()));
    }
    return parts;
}

// GPU Metal kernel: CSA2 Indexer scorer + sortable uint64 key generator.
// Uses tensor-core BF16 matmul + fused reduction for production lengths (max_vis >= 256)
// and the exact scalar kernel for tiny unit-test shapes.
inline std::pair<Array, Array> indexer_score_and_keys_gpu(
    const Array& iq,             // [q_len, H_idx, D_idx] bf16
    const Array& iw,             // [q_len, H_idx] bf16
    const Array& index_k_packed, // [max_vis, idx_stride] uint8
    const Array& cand_mask,      // [q_len, mask_words] uint32 (dummy [1,1] if !uses_cands)
    int q_start_pos,
    int ratio,
    int block_size,
    int mask_words,
    bool uses_cands,
    int gs,
    const Array* pre_dequant_k = nullptr,
    int shard_width = 0) {
    const int q_len = iq.shape(0);
    const int n_heads = iq.shape(1);
    const int hdim = iq.shape(2);
    const int max_vis = index_k_packed.shape(0);
    const int idx_stride = index_k_packed.shape(1);

    if (max_vis >= 256 && iq.dtype() == mx::bfloat16) {
        auto iq_flat = mx::reshape(mx::contiguous(iq), {q_len * n_heads, hdim});
        const int k_chunk = shard_width > 0 ? shard_width : indexer_shard_width(q_len);
        if (max_vis <= k_chunk && indexer_nax_route(iq.dtype(), n_heads, hdim, gs)) {
            auto res = indexer_score_nax_gpu<true>(
                iq, iw, index_k_packed, cand_mask, 0, max_vis, q_start_pos, ratio, block_size, mask_words,
                uses_cands, gs, indexer_nax_split_k(q_len, max_vis), false);
            return {std::move(res[0]), std::move(res[1])};
        }
        if (max_vis <= k_chunk) {
            Array k_bf16 = pre_dequant_k ? *pre_dequant_k
                                         : dequant_index_k_bf16_gpu(index_k_packed, hdim, gs);
            auto dots = mx::matmul(iq_flat, mx::transpose(k_bf16));
            return indexer_reduce_dots_and_keys_gpu(
                dots, iw, cand_mask, q_len, n_heads, max_vis, 0,
                q_start_pos, ratio, block_size, mask_words, uses_cands);
        }
        auto parts = indexer_score_bf16_shards(iq_flat, iw, index_k_packed, cand_mask, q_len, n_heads,
                                              hdim, k_chunk, q_start_pos, ratio, block_size,
                                              mask_words, uses_cands, gs, pre_dequant_k);
        return {mx::concatenate(parts.scores, 1), mx::concatenate(parts.keys, 1)};
    }

    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_indexer_score",
        {"iq", "iw", "index_k", "cand_mask", "params"},
        {"scores", "keys"},
        R"metal(
        const uint g = thread_position_in_grid.x;
        const uint t = thread_position_in_grid.y;
        const uint max_vis = uint(params[0]);
        const uint q_len = uint(params[1]);
        if (g >= max_vis || t >= q_len) return;
        const int comp_len = (params[2] + int(t) + 1) / params[3];
        const uint out_idx = t * max_vis + g;
        if (int(g) >= comp_len) {
            scores[out_idx] = -INFINITY;
            keys[out_idx] = dsv41_score_to_sort_key(-INFINITY, g);
            return;
        }
        if (params[4] != 0) {
            const uint b = g / uint(params[5]);
            const uint w_idx = t * uint(params[6]) + (b >> 5);
            if (((cand_mask[w_idx] >> (b & 31u)) & 1u) == 0u) {
                scores[out_idx] = -INFINITY;
                keys[out_idx] = dsv41_score_to_sort_key(-INFINITY, g);
                return;
            }
        }
        const auto k_row = index_k + size_t(g) * IDX_STRIDE;
        const auto k_scales = k_row + (HDIM / 2);
        // Unpack 128d (or 64d) FP4 index_k once into thread-local registers.
        float k_reg[HDIM];
        for (uint gr = 0; gr < HDIM / GS; ++gr) {
            const float sc = dsv41_ue8m0_to_f32(k_scales[gr]);
            const uint base = gr * GS;
            for (uint j = 0; j < GS; j += 2) {
                const uchar pk = k_row[(base + j) >> 1];
                k_reg[base + j] = float(bfloat(dsv41_e2m1fn_to_f32(pk & 0xFu) * sc));
                k_reg[base + j + 1] = float(bfloat(dsv41_e2m1fn_to_f32((pk >> 4) & 0xFu) * sc));
            }
        }
        float sum = 0.0f;
        for (uint h = 0; h < N_HEADS; ++h) {
            const auto q_row = iq + (size_t(t) * N_HEADS + h) * HDIM;
            float dot = 0.0f;
            for (uint d = 0; d < HDIM; ++d) {
                dot += float(q_row[d]) * k_reg[d];
            }
            const float s_bf16 = float(bfloat(dot));
            const float relu_s = s_bf16 > 0.0f ? s_bf16 : 0.0f;
            const float wh = float(iw[t * N_HEADS + h]);
            sum += float(bfloat(relu_s * wh));
        }
        const float final_s = float(bfloat(sum));
        scores[out_idx] = final_s;
        keys[out_idx] = dsv41_score_to_sort_key(final_s, g);
        )metal",
        quant::kQuantMetalHeader);

    std::array<int32_t, 7> pvals{max_vis, q_len, q_start_pos, ratio,
                                 uses_cands ? 1 : 0, block_size, mask_words};
    auto pbuf = mx::allocator::malloc(sizeof(pvals));
    std::memcpy(pbuf.buffer().raw_ptr(), pvals.data(), sizeof(pvals));
    Array params(std::move(pbuf), {7}, mx::int32);

    const uint32_t gx = static_cast<uint32_t>(((max_vis + 63) / 64) * 64);
    const uint32_t gy = static_cast<uint32_t>(q_len);
    auto res = kernel({mx::contiguous(iq), mx::contiguous(iw), index_k_packed,
                       mx::contiguous(cand_mask), params},
                      {{q_len, max_vis}, {q_len, max_vis}}, {mx::float32, mx::uint64},
                      {gx, gy, 1}, {64, 1, 1},
                      {{"N_HEADS", n_heads}, {"HDIM", hdim}, {"GS", gs}, {"IDX_STRIDE", idx_stride}},
                      std::nullopt, false, {});
    return {res[0], res[1]};
}

// Match the SIMD matmul's FP32 8-wide accumulation and BF16 dot rounding.
inline Array indexer_shared_simd_dots_gpu(const Array& iq, const Array& k) {
    constexpr int tile = 16;
    const int rows = iq.shape(0);
    const int keys = k.shape(0);
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_indexer_shared_simd_dots", {"iq", "k", "width"}, {"dots"},
        R"metal(
        constexpr int dim = 128;
        constexpr int heads = 32;
        constexpr int tile = 16;
        const int row = simdgroup_index_in_threadgroup;
        const int first = threadgroup_position_in_grid.x * tile;
        const int keys = width[0];
        const int lane = thread_index_in_simdgroup;
        const int fr = ((lane / 4) & 4) + ((lane / 2) & 3);
        const int fc = ((lane / 4) & 2) * 2 + (lane & 1) * 2;

        threadgroup bfloat bank[dim][tile + 8];
        for (int i = thread_index_in_threadgroup; i < tile * dim / 4; i += ROWS * 32) {
            const int col = i / (dim / 4);
            const int d = (i % (dim / 4)) * 4;
            const auto v = first + col < keys
                ? *reinterpret_cast<const device bfloat4*>(k + size_t(first + col) * dim + d)
                : bfloat4(0);
            for (int j = 0; j < 4; ++j) bank[d + j][col] = v[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> accum[4][2];
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            accum[h][0] = simdgroup_matrix<float, 8, 8>(0.0f);
            accum[h][1] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (int d = 0; d < dim; d += 8) {
            simdgroup_matrix<float, 8, 8> bk[2];
            #pragma unroll
            for (int col = 0; col < 2; ++col) {
                const auto* b = &bank[d + fr][col * 8 + fc];
                reinterpret_cast<thread float2&>(bk[col].thread_elements()) = float2(b[0], b[1]);
            }
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const auto* q = iq + (row * heads + h * 8 + fr) * dim + d + fc;
                simdgroup_matrix<float, 8, 8> aq;
                reinterpret_cast<thread float2&>(aq.thread_elements()) = float2(q[0], q[1]);
                simdgroup_multiply_accumulate(accum[h][0], aq, bk[0], accum[h][0]);
                simdgroup_multiply_accumulate(accum[h][1], aq, bk[1], accum[h][1]);
            }
        }
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const size_t base = size_t(row * heads + h * 8 + fr) * keys;
            #pragma unroll
            for (int col = 0; col < 2; ++col) {
                const int g = first + col * 8 + fc;
                const auto val = reinterpret_cast<thread float2&>(accum[h][col].thread_elements());
                if (g < keys) dots[base + g] = bfloat(val[0]);
                if (g + 1 < keys) dots[base + g + 1] = bfloat(val[1]);
            }
        }
        )metal", "#include <metal_simdgroup_matrix>\n");
    return kernel({iq, k, Array({keys})}, {{rows * 32, keys}}, {mx::bfloat16},
                  {((keys + tile - 1) / tile) * rows * 32, 1, 1}, {rows * 32, 1, 1},
                  {{"ROWS", rows}}, std::nullopt, false, {})[0];
}

inline std::pair<Array, Array> indexer_shared_simd_scores_gpu(
    const Array& iq, const Array& iw, const Array& pre_k, int start_pos, int ratio) {
    const int rows = iq.shape(0);
    const int vis = pre_k.shape(0);
    const int first_vis = (start_pos + 1) / ratio;
    const Array mask = mx::zeros({1, 1}, mx::uint32);
    const auto queries = mx::contiguous(iq);
    std::vector<Array> scores, keys;
    for (int k0 = 0; k0 < vis; k0 += indexer_k_chunk) {
        const int n = std::min(indexer_k_chunk, vis - k0);
        auto k = mx::slice(pre_k, {k0, 0}, {k0 + n, 128});
        Array dots(0);
        if (first_vis - k0 > 128) {
            dots = indexer_shared_simd_dots_gpu(queries, k);
        } else {
            // MLX can split the FP32 reduction for short tail chunks.
            std::vector<Array> parts;
            for (int r = 0; r < rows; ++r) {
                const int count = std::clamp((start_pos + r + 1) / ratio - k0, 0, n);
                auto q = mx::reshape(mx::slice(iq, {r, 0, 0}, {r + 1, 32, 128}), {32, 128});
                auto dot = count ? mx::matmul(q, mx::transpose(mx::slice(k, {0, 0}, {count, 128})))
                                 : mx::zeros({32, 0}, mx::bfloat16);
                parts.push_back(count == n ? dot : mx::pad(dot, {1}, {0}, {n - count}));
            }
            dots = mx::concatenate(parts, 0);
        }
        auto [sc, sk] = indexer_reduce_dots_and_keys_gpu(
            dots, iw, mask, rows, 32, n, k0, start_pos, ratio, 1, 1, false);
        scores.push_back(std::move(sc));
        keys.push_back(std::move(sk));
    }
    return {mx::concatenate(scores, 1), mx::concatenate(keys, 1)};
}

// Scores a few verify rows at once with the one-row MLX matmul order of each row.
inline std::pair<Array, Array> indexer_shared_nax_scores_gpu(
    const Array& iq, const Array& iw, const Array& packed, int start_pos, int ratio, int gs) {
    auto res = indexer_score_nax_gpu<true>(iq, iw, packed, mx::zeros({1, 1}, mx::uint32), 0, packed.shape(0),
                                           start_pos, ratio, 1, 1, false, gs, true, false);
    return {std::move(res[0]), std::move(res[1])};
}

// GPU Metal kernel: Layer-20 block max + newest-partial-block +inf pin -> uint64 sortable block keys.
inline std::pair<Array, Array> block_scores_and_keys_gpu(const Array& scores,
                                                         int q_start_pos,
                                                         int ratio,
                                                         int block_size) {
    const int q_len = scores.shape(0);
    const int max_vis = scores.shape(1);
    const int num_blocks = (max_vis + block_size - 1) / block_size;

    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_block_max_pin",
        {"scores", "params"},
        {"block_scores", "block_keys"},
        R"metal(
        const uint b = thread_position_in_grid.x;
        const uint t = thread_position_in_grid.y;
        const uint num_blocks = uint(params[0]);
        const uint q_len = uint(params[1]);
        const uint max_vis = uint(params[2]);
        const uint block_size = uint(params[3]);
        if (b >= num_blocks || t >= q_len) return;
        const int comp_len = (params[4] + int(t) + 1) / params[5];
        const uint out_idx = t * num_blocks + b;
        float mx_v = -INFINITY;
        if (comp_len > 0) {
            const int last = (comp_len - 1) / int(block_size);
            if (int(b) == last) {
                mx_v = INFINITY;
            } else {
                const uint p0 = b * block_size;
                const uint p1 = min(p0 + block_size, max_vis);
                for (uint p = p0; p < p1; ++p) {
                    if (int(p) < comp_len) {
                        mx_v = max(mx_v, scores[t * max_vis + p]);
                    }
                }
            }
        }
        block_scores[out_idx] = mx_v;
        block_keys[out_idx] = dsv41_score_to_sort_key(mx_v, b);
        )metal",
        quant::kQuantMetalHeader);

    std::array<int32_t, 6> pvals{num_blocks, q_len, max_vis, block_size, q_start_pos, ratio};
    auto pbuf = mx::allocator::malloc(sizeof(pvals));
    std::memcpy(pbuf.buffer().raw_ptr(), pvals.data(), sizeof(pvals));
    Array params(std::move(pbuf), {6}, mx::int32);

    const uint32_t gx = static_cast<uint32_t>(((num_blocks + 63) / 64) * 64);
    auto res = kernel({scores, params},
                      {{q_len, num_blocks}, {q_len, num_blocks}}, {mx::float32, mx::uint64},
                      {gx, static_cast<uint32_t>(q_len), 1}, {64, 1, 1},
                      {}, std::nullopt, false, {});
    return {res[0], res[1]};
}

// GPU Metal kernel: scatter top-k block indices into zero-initialized [q_len, mask_words] uint32 bitmask.
inline Array pack_candidate_bitmask_gpu(const Array& top_blocks,   // [q_len, k_blk] int32
                                        const Array& block_scores, // [q_len, num_blocks] f32
                                        int num_blocks) {
    const int q_len = top_blocks.shape(0);
    const int k_blk = top_blocks.shape(1);
    const int mask_words = (num_blocks + 31) / 32;
    const uint32_t total = static_cast<uint32_t>(q_len) * static_cast<uint32_t>(k_blk);
    if (total == 0) {
        return mx::zeros({q_len, mask_words}, mx::uint32);
    }

    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_pack_cand_mask",
        {"top_blocks", "block_scores", "params"},
        {"mask"},
        R"metal(
        const uint gid = thread_position_in_grid.x;
        const uint total = uint(params[0]);
        if (gid >= total) return;
        const uint mask_words = uint(params[1]);
        const uint k_blk = uint(params[2]);
        const uint num_blocks = uint(params[3]);
        const uint t = gid / k_blk;
        const int b = top_blocks[gid];
        if (b >= 0 && b < int(num_blocks)) {
            if (block_scores[size_t(t) * num_blocks + uint(b)] > -INFINITY) {
                const size_t w_idx = size_t(t) * mask_words + (uint(b) >> 5);
                atomic_fetch_or_explicit(
                    (device atomic_uint*)&mask[w_idx],
                    1u << (uint(b) & 31u),
                    memory_order_relaxed);
            }
        }
        )metal");

    std::array<int32_t, 4> pvals{static_cast<int32_t>(total), mask_words, k_blk, num_blocks};
    auto pbuf = mx::allocator::malloc(sizeof(pvals));
    std::memcpy(pbuf.buffer().raw_ptr(), pvals.data(), sizeof(pvals));
    Array params(std::move(pbuf), {4}, mx::int32);

    const uint32_t gx = ((total + 127u) / 128u) * 128u;
    return kernel({mx::contiguous(top_blocks), mx::contiguous(block_scores), params},
                  {{q_len, mask_words}}, {mx::uint32},
                  {gx, 1u, 1u}, {128u, 1u, 1u},
                  {}, 0.0f, false, {})[0];
}

struct SelectTopkStats {
    uint64_t calls = 0;
    uint64_t rows = 0;
    uint64_t batched_calls = 0;
    uint64_t batched_rows = 0;
};

inline thread_local SelectTopkStats g_select_topk_stats{};

// VESPERFORGE_DSV41_FAST_SELECT_TOPK=0 selects the stock six-op MLX argpartition chain for an A/B run.
inline bool fast_select_topk_enabled() {
    const auto* value = std::getenv("VESPERFORGE_DSV41_FAST_SELECT_TOPK");
    return !(value && std::string_view(value) == "0");
}

// VESPERFORGE_DSV41_SELECT_TOPK_REFINE_BIN=0 selects the stock 11-bit MSB histogram (>> 53) for an A/B run.
inline bool select_topk_refine_bin_enabled() {
    const auto* value = std::getenv("VESPERFORGE_DSV41_SELECT_TOPK_REFINE_BIN");
    return !(value && std::string_view(value) == "0");
}

// VESPERFORGE_DSV41_SELECT_TOPK_SEG_MODE selects segmented routing for an A/B run:
// 0 = legacy narrow-GPU schedule, 1 = force wide-GPU schedule, unset = auto (device_gpu_cores() > 32).
inline int select_topk_seg_mode() {
    const auto* value = std::getenv("VESPERFORGE_DSV41_SELECT_TOPK_SEG_MODE");
    if (!value) {
        return -1;
    }
    if (std::string_view(value) == "0") {
        return 0;
    }
    if (std::string_view(value) == "1") {
        return 1;
    }
    return -1;
}

inline int select_topk_num_segs(int q_len, int width, int gpu_cores = vf::device_gpu_cores()) {
    if (width <= 65536) {
        return 1;
    }
    const int mode = select_topk_seg_mode();
    const bool wide_gpu = (mode == 1) || (mode < 0 && gpu_cores > 32);
    if (!wide_gpu) {
        return (q_len <= 4) ? ((q_len <= 2) ? 16 : 8) : 1;
    }
    int num_segs = (q_len <= 2) ? (width >= 200000 ? 32 : 16)
                 : (q_len <= 4) ? 16
                 : (q_len <= 8 && width > 131072 ? 8 : 1);
    if (num_segs > 1 && num_segs < 16) {
        const uint32_t span =
            (((static_cast<uint32_t>(width) + static_cast<uint32_t>(num_segs) - 1u) /
              static_cast<uint32_t>(num_segs)) +
             3u) &
            ~3u;
        if (span > 65535u) {
            num_segs = 16;
        }
    }
    return num_segs;
}

inline const std::string& select_topk_metal_header() {
    static const std::string header = R"metal(
inline uint dsv41_topk_hi_bin(uint hi) {
    if (hi < 0x37000000u) return hi >> 23u;                                    // [0..109]     (9-bit prefix)
    if (hi < 0x45000000u) return 110u + ((hi - 0x37000000u) >> 17u);           // [110..1901]  (15-bit prefix, 6-bit mantissa)
    if (hi < 0x80000000u) return 1902u + ((hi - 0x45000000u) >> 24u);          // [1902..1960] (8-bit prefix)
    return 1961u + ((hi - 0x80000000u) >> 25u);                                // [1961..2024] (7-bit prefix)
}

inline void dsv41_topk_bin_to_prefix(uint bin, thread ulong& prefix, thread uint& bits_done) {
    if (bin < 110u) {
        prefix = ulong(bin) << 55u;
        bits_done = 9u;
    } else if (bin < 1902u) {
        prefix = ulong(0x37000000u + ((bin - 110u) << 17u)) << 32u;
        bits_done = 15u;
    } else if (bin < 1961u) {
        prefix = ulong(0x45000000u + ((bin - 1902u) << 24u)) << 32u;
        bits_done = 8u;
    } else {
        prefix = ulong(0x80000000u + ((bin - 1961u) << 25u)) << 32u;
        bits_done = 7u;
    }
}
)metal";
    return header;
}

inline Array select_topk_single_tg_gpu(const Array& scores, const Array& keys, int q_len, int width, int k) {
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_select_topk_single_tg",
        {"keys", "scores", "params"}, {"out"},
        R"metal(
        constexpr uint TG = 512u;
        constexpr uint CAP_TIE = 4096u;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const uint row = threadgroup_position_in_grid.y;
        const uint num_rows = uint(params[0]);
        const uint width = uint(params[1]);
        const uint k = uint(params[2]);
        if (row >= num_rows) return;

        const device ulong* row_keys = keys + size_t(row) * size_t(width);
        const device float* row_scores = scores + size_t(row) * size_t(width);
        device int* row_out = out + size_t(row) * size_t(k);

        threadgroup uint selected[2048];
        threadgroup atomic_uint shared[5120];
        threadgroup uint sg_vals[32];
        threadgroup atomic_uint sel_cnt;
        threadgroup atomic_uint cand_cnt;
        threadgroup uint tg_cutoff_bin;
        threadgroup uint tg_strict;
        threadgroup uint tg_bucket;
        threadgroup uint tg_ties_seen;
        static_assert(sizeof(selected) + sizeof(shared) + sizeof(sg_vals) +
                      sizeof(sel_cnt) + sizeof(cand_cnt) + 4 * sizeof(uint) <= 32 * 1024,
                      "select_topk single_tg exceeds 32 KiB TG SRAM");

        const auto tg_excl_scan = [&](uint v) -> uint {
            const uint p = simd_prefix_exclusive_sum(v);
            if (lane == 31u) sg_vals[group] = p + v;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (group == 0u) {
                constexpr uint N_SG = TG / 32u;
                const uint x = lane < N_SG ? sg_vals[lane] : 0u;
                sg_vals[lane] = simd_prefix_exclusive_sum(x);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint rank = sg_vals[group] + p;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return rank;
        };

        const auto reserve_slots = [&](threadgroup atomic_uint* counter, uint n) -> uint {
            const uint rank = simd_prefix_exclusive_sum(n);
            const uint total = simd_sum(n);
            uint base = 0u;
            if (lane == 0u && total > 0u) {
                base = atomic_fetch_add_explicit(counter, total, memory_order_relaxed);
            }
            return simd_broadcast_first(base) + rank;
        };

        if (tid == 0u) {
            atomic_store_explicit(&sel_cnt, 0u, memory_order_relaxed);
            atomic_store_explicit(&cand_cnt, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 1: Pass 0 uses refined 6-bit mantissa bins (or stock 11-bit MSB), then dynamic radix
        // passes of up to 11 bits until bucket_cnt <= CAP_TIE or bits_done == 64.
        ulong prefix = 0ull;
        uint bits_done = 0u;
        uint need = k;
        uint bucket_cnt = width;
        const uint loop_len = ((width + TG * 4u - 1u) / (TG * 4u)) * (TG * 4u);

        {
            constexpr uint nbins = 2048u;
            const uint shard_off = (group & 1u) * nbins;
            for (uint i = tid; i < 2u * nbins; i += TG) {
                atomic_store_explicit(&shared[i], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint off = tid * 4u; off < loop_len; off += TG * 4u) {
                uint bins[4] = {nbins, nbins, nbins, nbins};
                if (off + 4u <= width) {
                    const ulong k0 = row_keys[off + 0u];
                    const ulong k1 = row_keys[off + 1u];
                    const ulong k2 = row_keys[off + 2u];
                    const ulong k3 = row_keys[off + 3u];
                    bins[0] = REFINE_BIN ? dsv41_topk_hi_bin(uint(k0 >> 32)) : uint(k0 >> 53);
                    bins[1] = REFINE_BIN ? dsv41_topk_hi_bin(uint(k1 >> 32)) : uint(k1 >> 53);
                    bins[2] = REFINE_BIN ? dsv41_topk_hi_bin(uint(k2 >> 32)) : uint(k2 >> 53);
                    bins[3] = REFINE_BIN ? dsv41_topk_hi_bin(uint(k3 >> 32)) : uint(k3 >> 53);
                } else {
                    for (uint j = 0u; j < 4u && off + j < width; ++j) {
                        const ulong kv = row_keys[off + j];
                        bins[j] = REFINE_BIN ? dsv41_topk_hi_bin(uint(kv >> 32)) : uint(kv >> 53);
                    }
                }
                for (uint j = 0u; j < 4u; ++j) {
                    const uint b = bins[j];
                    const uint first = simd_broadcast_first(b);
                    const bool uniform = simd_all(first == b);
                    if (b < nbins && (!uniform || lane == 0u)) {
                        atomic_fetch_add_explicit(&shared[shard_off + b],
                                                  uniform ? 32u : 1u, memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            constexpr uint bpt = nbins / TG;
            uint c[4] = {0u, 0u, 0u, 0u};
            uint tsum = 0u;
            const uint b0 = tid * bpt;
            for (uint j = 0u; j < bpt; ++j) {
                c[j] = atomic_load_explicit(&shared[b0 + j], memory_order_relaxed) +
                       atomic_load_explicit(&shared[nbins + b0 + j], memory_order_relaxed);
                tsum += c[j];
            }
            uint bef = tg_excl_scan(tsum);
            for (uint j = 0u; j < bpt; ++j) {
                if (bef < need && need <= bef + c[j]) {
                    tg_cutoff_bin = b0 + j;
                    tg_strict = bef;
                    tg_bucket = c[j];
                }
                bef += c[j];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (REFINE_BIN) {
                dsv41_topk_bin_to_prefix(tg_cutoff_bin, prefix, bits_done);
            } else {
                prefix = ulong(tg_cutoff_bin) << 53u;
                bits_done = 11u;
            }
            need -= tg_strict;
            bucket_cnt = tg_bucket;
        }

        while (bits_done < 64u && bucket_cnt > CAP_TIE) {
            const uint rem = 64u - bits_done;
            const uint nbits = (rem >= 11u) ? 11u : rem;
            const uint shift = rem - nbits;
            const uint nbins = 1u << nbits;
            const uint bin_mask = nbins - 1u;
            const uint shard_off = (group & 1u) * nbins;

            for (uint i = tid; i < 2u * nbins; i += TG) {
                atomic_store_explicit(&shared[i], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint top_shift = 64u - bits_done;
            for (uint off = tid * 4u; off < loop_len; off += TG * 4u) {
                uint bins[4] = {nbins, nbins, nbins, nbins};
                if (off + 4u <= width) {
                    const ulong k0 = row_keys[off + 0u];
                    const ulong k1 = row_keys[off + 1u];
                    const ulong k2 = row_keys[off + 2u];
                    const ulong k3 = row_keys[off + 3u];
                    if (((k0 ^ prefix) >> top_shift) == 0ull)
                        bins[0] = uint((k0 >> shift) & ulong(bin_mask));
                    if (((k1 ^ prefix) >> top_shift) == 0ull)
                        bins[1] = uint((k1 >> shift) & ulong(bin_mask));
                    if (((k2 ^ prefix) >> top_shift) == 0ull)
                        bins[2] = uint((k2 >> shift) & ulong(bin_mask));
                    if (((k3 ^ prefix) >> top_shift) == 0ull)
                        bins[3] = uint((k3 >> shift) & ulong(bin_mask));
                } else {
                    for (uint j = 0u; j < 4u && off + j < width; ++j) {
                        const ulong kv = row_keys[off + j];
                        if (((kv ^ prefix) >> top_shift) == 0ull) {
                            bins[j] = uint((kv >> shift) & ulong(bin_mask));
                        }
                    }
                }
                for (uint j = 0u; j < 4u; ++j) {
                    const uint b = bins[j];
                    const uint first = simd_broadcast_first(b);
                    const bool uniform = simd_all(first == b);
                    if (b < nbins && (!uniform || lane == 0u)) {
                        atomic_fetch_add_explicit(&shared[shard_off + b],
                                                  uniform ? 32u : 1u, memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (nbins >= TG) {
                const uint bpt = nbins / TG;
                uint c[4] = {0u, 0u, 0u, 0u};
                uint tsum = 0u;
                const uint b0 = tid * bpt;
                for (uint j = 0u; j < bpt; ++j) {
                    c[j] = atomic_load_explicit(&shared[b0 + j], memory_order_relaxed) +
                           atomic_load_explicit(&shared[nbins + b0 + j], memory_order_relaxed);
                    tsum += c[j];
                }
                uint bef = tg_excl_scan(tsum);
                for (uint j = 0u; j < bpt; ++j) {
                    if (bef < need && need <= bef + c[j]) {
                        tg_cutoff_bin = b0 + j;
                        tg_strict = bef;
                        tg_bucket = c[j];
                    }
                    bef += c[j];
                }
            } else {
                uint c = 0u;
                if (tid < nbins) {
                    c = atomic_load_explicit(&shared[tid], memory_order_relaxed) +
                        atomic_load_explicit(&shared[nbins + tid], memory_order_relaxed);
                }
                const uint bef = tg_excl_scan(c);
                if (tid < nbins && bef < need && need <= bef + c) {
                    tg_cutoff_bin = tid;
                    tg_strict = bef;
                    tg_bucket = c;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            prefix |= (ulong(tg_cutoff_bin) << shift);
            need -= tg_strict;
            bucket_cnt = tg_bucket;
            bits_done += nbits;
        }

        if (bucket_cnt <= CAP_TIE) {
            // Phase 2: Capture strict (< prefix) into selected[] and boundary (== prefix) into shared[0..CAP_TIE-1].
            const uint match_shift = 64u - bits_done;
            const bool take_all_eq = (need == bucket_cnt);
            for (uint off = tid * 4u; off < loop_len; off += TG * 4u) {
                uint lt_mask = 0u;
                uint eq_mask = 0u;
                if (off + 4u <= width) {
                    for (uint j = 0u; j < 4u; ++j) {
                        const ulong kv = row_keys[off + j];
                        const bool is_lt = (kv < prefix);
                        const bool is_eq = !is_lt && (((kv ^ prefix) >> match_shift) == 0ull);
                        lt_mask |= uint(is_lt || (take_all_eq && is_eq)) << j;
                        eq_mask |= uint(!take_all_eq && is_eq) << j;
                    }
                } else {
                    for (uint j = 0u; j < 4u && off + j < width; ++j) {
                        const ulong kv = row_keys[off + j];
                        const bool is_lt = (kv < prefix);
                        const bool is_eq = !is_lt && (((kv ^ prefix) >> match_shift) == 0ull);
                        lt_mask |= uint(is_lt || (take_all_eq && is_eq)) << j;
                        eq_mask |= uint(!take_all_eq && is_eq) << j;
                    }
                }
                uint s_slot = reserve_slots(&sel_cnt, popcount(lt_mask));
                for (uint j = 0u; j < 4u; ++j) {
                    if ((lt_mask & (1u << j)) != 0u) selected[s_slot++] = off + j;
                }
                if (!take_all_eq) {
                    uint c_slot = reserve_slots(&cand_cnt, popcount(eq_mask));
                    for (uint j = 0u; j < 4u; ++j) {
                        if ((eq_mask & (1u << j)) != 0u) {
                            atomic_store_explicit(&shared[c_slot++], off + j, memory_order_relaxed);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (!take_all_eq) {
                // Phase 2b: Refine captured boundary candidates in TG SRAM using 256-bin histogram in shared[4096..5119].
                const uint m = bucket_cnt;
                while (bits_done < 64u && need < bucket_cnt) {
                    const uint nbits = min(8u, 64u - bits_done);
                    const uint shift = 64u - bits_done - nbits;
                    const uint nbins = 1u << nbits;
                    const uint bin_mask = nbins - 1u;
                    const uint top_shift = 64u - bits_done;
                    const uint shard_off = 4096u + (group & 3u) * nbins;

                    for (uint i = tid; i < 4u * nbins; i += TG) {
                        atomic_store_explicit(&shared[4096u + i], 0u, memory_order_relaxed);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint j = tid; j < m; j += TG) {
                        const uint col = atomic_load_explicit(&shared[j], memory_order_relaxed);
                        const ulong kv = row_keys[col];
                        if (((kv ^ prefix) >> top_shift) == 0ull) {
                            const uint b = uint((kv >> shift) & ulong(bin_mask));
                            atomic_fetch_add_explicit(&shared[shard_off + b], 1u, memory_order_relaxed);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    uint c = 0u;
                    if (tid < nbins) {
                        c = atomic_load_explicit(&shared[4096u + tid], memory_order_relaxed) +
                            atomic_load_explicit(&shared[4096u + nbins + tid], memory_order_relaxed) +
                            atomic_load_explicit(&shared[4096u + 2u * nbins + tid], memory_order_relaxed) +
                            atomic_load_explicit(&shared[4096u + 3u * nbins + tid], memory_order_relaxed);
                    }
                    const uint bef = tg_excl_scan(c);
                    if (tid < nbins && bef < need && need <= bef + c) {
                        tg_cutoff_bin = tid;
                        tg_strict = bef;
                        tg_bucket = c;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    prefix |= (ulong(tg_cutoff_bin) << shift);
                    need -= tg_strict;
                    bucket_cnt = tg_bucket;
                    bits_done += nbits;
                }

                uint max_tie_col = 0xFFFFFFFFu;
                if (need < bucket_cnt) {
                    // Exact 64-bit key tie: select smallest `need` column indices.
                    uint col_prefix = 0u;
                    uint col_need = need;
                    const uint start_shift = (width > (1u << 24)) ? 24u
                                           : (width > (1u << 16)) ? 16u
                                           : (width > (1u << 8))  ? 8u : 0u;
                    for (int s = int(start_shift); s >= 0; s -= 8) {
                        const uint shift = uint(s);
                        const uint shard_off = 4096u + (group & 3u) * 256u;
                        for (uint i = tid; i < 1024u; i += TG) {
                            atomic_store_explicit(&shared[4096u + i], 0u, memory_order_relaxed);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        for (uint j = tid; j < m; j += TG) {
                            const uint col = atomic_load_explicit(&shared[j], memory_order_relaxed);
                            if (row_keys[col] == prefix &&
                                (shift == 24u || (col >> (shift + 8u)) == (col_prefix >> (shift + 8u)))) {
                                const uint b = (col >> shift) & 255u;
                                atomic_fetch_add_explicit(&shared[shard_off + b], 1u, memory_order_relaxed);
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        uint c = 0u;
                        if (tid < 256u) {
                            c = atomic_load_explicit(&shared[4096u + tid], memory_order_relaxed) +
                                atomic_load_explicit(&shared[4096u + 256u + tid], memory_order_relaxed) +
                                atomic_load_explicit(&shared[4096u + 512u + tid], memory_order_relaxed) +
                                atomic_load_explicit(&shared[4096u + 768u + tid], memory_order_relaxed);
                        }
                        const uint bef = tg_excl_scan(c);
                        if (tid < 256u && bef < col_need && col_need <= bef + c) {
                            tg_cutoff_bin = tid;
                            tg_strict = bef;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        col_prefix |= (tg_cutoff_bin << shift);
                        col_need -= tg_strict;
                    }
                    max_tie_col = col_prefix;
                }

                const uint final_shift = 64u - bits_done;
                const uint m_loop = ((m + TG - 1u) / TG) * TG;
                for (uint base = 0u; base < m_loop; base += TG) {
                    const uint j = base + tid;
                    bool keep = false;
                    uint col = 0u;
                    if (j < m) {
                        col = atomic_load_explicit(&shared[j], memory_order_relaxed);
                        const ulong kv = row_keys[col];
                        const bool is_lt = (kv < prefix);
                        const bool is_eq = !is_lt && (((kv ^ prefix) >> final_shift) == 0ull);
                        keep = is_lt || (is_eq && col <= max_tie_col);
                    }
                    const uint slot = reserve_slots(&sel_cnt, uint(keep));
                    if (keep) selected[slot] = col;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            // Phase 3: Exact 64-bit tie overflow (> CAP_TIE elements share `prefix`): ordered scan by col.
            if (tid == 0u) tg_ties_seen = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint w_loop = ((width + TG - 1u) / TG) * TG;
            for (uint base = 0u; base < w_loop; base += TG) {
                const uint col = base + tid;
                bool is_lt = false;
                bool is_eq = false;
                if (col < width) {
                    const ulong kv = row_keys[col];
                    is_lt = (kv < prefix);
                    is_eq = (kv == prefix);
                }
                const uint tie_rank = tg_excl_scan(uint(is_eq));
                const uint seen = tg_ties_seen;
                const bool keep = is_lt || (is_eq && (seen + tie_rank < need));
                const uint slot = reserve_slots(&sel_cnt, uint(keep));
                if (keep) selected[slot] = col;
                if (tid == TG - 1u) tg_ties_seen = seen + tie_rank + uint(is_eq);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // Phase 4: Bitonic sort selected[0..k-1] ascending and mask invalid (-inf / NaN) scores to -1.
        uint pad_k = 2u;
        while (pad_k < k) pad_k <<= 1u;
        for (uint i = k + tid; i < pad_k; i += TG) selected[i] = 0xFFFFFFFFu;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint half_n = pad_k >> 1u;
        for (uint size = 2u; size <= pad_k; size <<= 1u) {
            for (uint stride = size >> 1u; stride > 0u; stride >>= 1u) {
                for (uint t = tid; t < half_n; t += TG) {
                    const uint left = (t << 1u) - (t & (stride - 1u));
                    const uint right = left + stride;
                    const uint a = selected[left];
                    const uint b = selected[right];
                    const bool asc = (left & size) == 0u;
                    selected[left] = asc ? min(a, b) : max(a, b);
                    selected[right] = asc ? max(a, b) : min(a, b);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        for (uint i = tid; i < k; i += TG) {
            const uint col = selected[i];
            const float s = row_scores[col];
            row_out[i] = (s > -INFINITY) ? int(col) : -1;
        }
        )metal",
        select_topk_metal_header());

    const bool refine_bin = select_topk_refine_bin_enabled();
    const std::array<int32_t, 8> pvals{q_len, width, k, 1, 0, 0, 0, 0};
    Array params(pvals.data(), {8}, mx::int32);
    return kernel({mx::contiguous(keys), mx::contiguous(scores), params},
                  {{q_len, k}}, {mx::int32},
                  {512u, static_cast<uint32_t>(q_len), 1u}, {512u, 1u, 1u},
                  {{"REFINE_BIN", refine_bin}}, std::nullopt, false, {})[0];
}

inline Array select_topk_segmented_gpu(const Array& scores, const Array& keys, int q_len, int width, int k,
                                       int num_segs) {
    static const auto seg_hist_kernel = vf::metal_kernel(
        "vf_dsv41_select_topk_seg_hist",
        {"keys", "params"}, {"part_hist"},
        R"metal(
        constexpr uint TG = 256u;
        constexpr uint HI_BINS = 2048u;
        constexpr uint SHARDS = 2u;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const uint seg = threadgroup_position_in_grid.x;
        const uint row = threadgroup_position_in_grid.y;
        const uint num_rows = uint(params[0]);
        const uint width = uint(params[1]);
        const uint num_segs = uint(params[3]);
        if (row >= num_rows || seg >= num_segs) return;

        const uint seg_span = (((width + num_segs - 1u) / num_segs) + 3u) & ~3u;
        const uint seg_start = min(seg * seg_span, width);
        const uint seg_stop = min(seg_start + seg_span, width);
        const device ulong* row_keys = keys + size_t(row) * size_t(width);
        device H* dst = part_hist + (size_t(row) * size_t(num_segs) + size_t(seg)) * HI_BINS;

        if (seg_start >= seg_stop) {
            for (uint b = tid; b < HI_BINS; b += TG) dst[b] = H(0);
            return;
        }

        threadgroup atomic_uint local_hist[SHARDS * HI_BINS];
        static_assert(sizeof(local_hist) <= 32 * 1024, "seg_hist exceeds 32 KiB TG SRAM");
        for (uint i = tid; i < SHARDS * HI_BINS; i += TG) {
            atomic_store_explicit(&local_hist[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint shard_off = (group & 1u) * HI_BINS;
        const uint seg_len = seg_stop - seg_start;
        const uint loop_len = ((seg_len + TG * 4u - 1u) / (TG * 4u)) * (TG * 4u);
        for (uint off = tid * 4u; off < loop_len; off += TG * 4u) {
            const uint i = seg_start + off;
            uint bins[4] = {HI_BINS, HI_BINS, HI_BINS, HI_BINS};
            if (i + 4u <= seg_stop) {
                const ulong k0 = row_keys[i + 0u];
                const ulong k1 = row_keys[i + 1u];
                const ulong k2 = row_keys[i + 2u];
                const ulong k3 = row_keys[i + 3u];
                bins[0] = REFINE_BIN ? dsv41_topk_hi_bin(uint(k0 >> 32)) : uint(k0 >> 53);
                bins[1] = REFINE_BIN ? dsv41_topk_hi_bin(uint(k1 >> 32)) : uint(k1 >> 53);
                bins[2] = REFINE_BIN ? dsv41_topk_hi_bin(uint(k2 >> 32)) : uint(k2 >> 53);
                bins[3] = REFINE_BIN ? dsv41_topk_hi_bin(uint(k3 >> 32)) : uint(k3 >> 53);
            } else {
                for (uint j = 0u; j < 4u && i + j < seg_stop; ++j) {
                    const ulong kv = row_keys[i + j];
                    bins[j] = REFINE_BIN ? dsv41_topk_hi_bin(uint(kv >> 32)) : uint(kv >> 53);
                }
            }
            for (uint j = 0u; j < 4u; ++j) {
                const uint b = bins[j];
                const uint first = simd_broadcast_first(b);
                const bool uniform = simd_all(first == b);
                if (b < HI_BINS && (!uniform || lane == 0u)) {
                    atomic_fetch_add_explicit(&local_hist[shard_off + b],
                                              uniform ? 32u : 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint b = tid; b < HI_BINS; b += TG) {
            const uint sum = atomic_load_explicit(&local_hist[b], memory_order_relaxed) +
                             atomic_load_explicit(&local_hist[HI_BINS + b], memory_order_relaxed);
            dst[b] = H(sum);
        }
        )metal",
        select_topk_metal_header());

    static const auto seg_capture_kernel = vf::metal_kernel(
        "vf_dsv41_select_topk_seg_capture",
        {"keys", "params", "part_hist"}, {"seg_meta", "seg_cands"},
        R"metal(
        constexpr uint TG = 256u;
        constexpr uint HI_BINS = 2048u;
        constexpr uint MID_BINS = 256u;
        constexpr uint BPT = HI_BINS / TG;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const uint seg = threadgroup_position_in_grid.x;
        const uint row = threadgroup_position_in_grid.y;
        const uint num_rows = uint(params[0]);
        const uint width = uint(params[1]);
        const uint k = uint(params[2]);
        const uint num_segs = uint(params[3]);
        const uint cap_slots = uint(params[4]);
        if (row >= num_rows || seg >= num_segs) return;

        const device H* row_hist = part_hist + size_t(row) * size_t(num_segs) * HI_BINS;

        threadgroup uint sg_vals[32];
        threadgroup atomic_uint mid_hist[2u * MID_BINS];
        threadgroup atomic_uint local_cnt;
        threadgroup atomic_uint tg_and_hi, tg_and_lo, tg_or_hi, tg_or_lo;
        threadgroup uint tg_cutoff_bin;
        threadgroup uint tg_need;
        threadgroup uint tg_bucket_cnt;
        threadgroup uint tg_strict_tot;
        static_assert(sizeof(sg_vals) + sizeof(mid_hist) + 5 * sizeof(uint) + 4 * sizeof(uint) <= 32 * 1024,
                      "seg_capture exceeds 32 KiB TG SRAM");

        const auto tg_excl_scan = [&](uint v) -> uint {
            const uint p = simd_prefix_exclusive_sum(v);
            if (lane == 31u) sg_vals[group] = p + v;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (group == 0u) {
                constexpr uint N_SG = TG / 32u;
                const uint x = lane < N_SG ? sg_vals[lane] : 0u;
                sg_vals[lane] = simd_prefix_exclusive_sum(x);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint rank = sg_vals[group] + p;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return rank;
        };

        const auto tg_sum = [&](uint v) -> uint {
            const uint s = simd_sum(v);
            if (lane == 0u) sg_vals[group] = s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (group == 0u) {
                constexpr uint N_SG = TG / 32u;
                const uint x = lane < N_SG ? sg_vals[lane] : 0u;
                sg_vals[0] = simd_sum(x);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint res = sg_vals[0];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return res;
        };

        uint tot_b[BPT], pre_b[BPT], my_b[BPT];
        for (uint j = 0u; j < BPT; ++j) {
            tot_b[j] = 0u;
            pre_b[j] = 0u;
            my_b[j] = 0u;
        }
        const uint b0 = tid * BPT;
        for (uint s = 0u; s < num_segs; ++s) {
            const device H* sh = row_hist + size_t(s) * HI_BINS + b0;
            for (uint j = 0u; j < BPT; ++j) {
                const uint c = uint(sh[j]);
                tot_b[j] += c;
                if (s < seg) pre_b[j] += c;
                if (s == seg) my_b[j] = c;
            }
        }
        uint thread_tot = 0u;
        for (uint j = 0u; j < BPT; ++j) thread_tot += tot_b[j];
        uint bef = tg_excl_scan(thread_tot);
        for (uint j = 0u; j < BPT; ++j) {
            const uint c = tot_b[j];
            if (bef < k && k <= bef + c) {
                tg_cutoff_bin = b0 + j;
                tg_need = k - bef;
                tg_bucket_cnt = c;
                tg_strict_tot = bef;
            }
            bef += c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint cutoff_bin = tg_cutoff_bin;
        const uint need = tg_need;
        const uint bucket_cnt = tg_bucket_cnt;
        const uint strict_tot = tg_strict_tot;
        const uint total_cands = strict_tot + bucket_cnt;
        const bool overflow = (total_cands > cap_slots);

        if (seg == 0u && tid == 0u) {
            device uint* meta = seg_meta + size_t(row) * 8u;
            meta[0] = overflow ? 1u : 0u;
            meta[1] = cutoff_bin;
            meta[2] = need;
            meta[3] = strict_tot;
            meta[4] = bucket_cnt;
            meta[5] = total_cands;
            meta[6] = width;
            meta[7] = k;
        }

        const uint seg_span = (((width + num_segs - 1u) / num_segs) + 3u) & ~3u;
        const uint seg_start = min(seg * seg_span, width);
        const uint seg_stop = min(seg_start + seg_span, width);
        const device ulong* row_keys = keys + size_t(row) * size_t(width);
        device uint* dst_cands = seg_cands + size_t(row) * size_t(cap_slots);

        if (overflow) {
            // Write per-segment 8-bit next-level histogram into seg_cands[row, seg*256..]
            // and per-segment key AND/OR masks into seg_cands[row, num_segs*256 + seg*4..].
            uint my_cut = 0u;
            for (uint j = 0u; j < BPT; ++j) {
                if (b0 + j == cutoff_bin) my_cut = my_b[j];
            }
            const uint seg_cut_cnt = tg_sum(my_cut);
            device uint* mid_dst = dst_cands + size_t(seg) * MID_BINS;
            device uint* mask_dst = dst_cands + size_t(num_segs) * MID_BINS + size_t(seg) * 4u;
            if (seg_cut_cnt == 0u || seg_start >= seg_stop) {
                for (uint b = tid; b < MID_BINS; b += TG) mid_dst[b] = 0u;
                if (tid == 0u) {
                    mask_dst[0] = ~0u;
                    mask_dst[1] = ~0u;
                    mask_dst[2] = 0u;
                    mask_dst[3] = 0u;
                }
                return;
            }
            for (uint i = tid; i < 2u * MID_BINS; i += TG) {
                atomic_store_explicit(&mid_hist[i], 0u, memory_order_relaxed);
            }
            if (tid == 0u) {
                atomic_store_explicit(&tg_and_hi, ~0u, memory_order_relaxed);
                atomic_store_explicit(&tg_and_lo, ~0u, memory_order_relaxed);
                atomic_store_explicit(&tg_or_hi, 0u, memory_order_relaxed);
                atomic_store_explicit(&tg_or_lo, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            ulong base_prefix = 0ull;
            uint base_bits = 11u;
            if (REFINE_BIN) {
                dsv41_topk_bin_to_prefix(cutoff_bin, base_prefix, base_bits);
            } else {
                base_prefix = ulong(cutoff_bin) << 53u;
            }
            const uint top_shift = 64u - base_bits;
            const uint mid_shift = 56u - base_bits;

            ulong local_and = ~0ull;
            ulong local_or = 0ull;
            bool local_hit = false;
            const uint shard_off = (group & 1u) * MID_BINS;
            const uint seg_len = seg_stop - seg_start;
            const uint loop_len = ((seg_len + TG * 4u - 1u) / (TG * 4u)) * (TG * 4u);
            for (uint off = tid * 4u; off < loop_len; off += TG * 4u) {
                const uint i = seg_start + off;
                uint bins[4] = {MID_BINS, MID_BINS, MID_BINS, MID_BINS};
                if (i + 4u <= seg_stop) {
                    for (uint j = 0u; j < 4u; ++j) {
                        const ulong kv = row_keys[i + j];
                        if (((kv ^ base_prefix) >> top_shift) == 0ull) {
                            bins[j] = uint((kv >> mid_shift) & 255ull);
                            local_and &= kv;
                            local_or |= kv;
                            local_hit = true;
                        }
                    }
                } else {
                    for (uint j = 0u; j < 4u && i + j < seg_stop; ++j) {
                        const ulong kv = row_keys[i + j];
                        if (((kv ^ base_prefix) >> top_shift) == 0ull) {
                            bins[j] = uint((kv >> mid_shift) & 255ull);
                            local_and &= kv;
                            local_or |= kv;
                            local_hit = true;
                        }
                    }
                }
                for (uint j = 0u; j < 4u; ++j) {
                    const uint b = bins[j];
                    const uint first = simd_broadcast_first(b);
                    const bool uniform = simd_all(first == b);
                    if (b < MID_BINS && (!uniform || lane == 0u)) {
                        atomic_fetch_add_explicit(&mid_hist[shard_off + b],
                                                  uniform ? 32u : 1u, memory_order_relaxed);
                    }
                }
            }
            if (local_hit) {
                atomic_fetch_and_explicit(&tg_and_hi, uint(local_and >> 32), memory_order_relaxed);
                atomic_fetch_and_explicit(&tg_and_lo, uint(local_and), memory_order_relaxed);
                atomic_fetch_or_explicit(&tg_or_hi, uint(local_or >> 32), memory_order_relaxed);
                atomic_fetch_or_explicit(&tg_or_lo, uint(local_or), memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint b = tid; b < MID_BINS; b += TG) {
                mid_dst[b] = atomic_load_explicit(&mid_hist[b], memory_order_relaxed) +
                             atomic_load_explicit(&mid_hist[MID_BINS + b], memory_order_relaxed);
            }
            if (tid == 0u) {
                mask_dst[0] = atomic_load_explicit(&tg_and_hi, memory_order_relaxed);
                mask_dst[1] = atomic_load_explicit(&tg_and_lo, memory_order_relaxed);
                mask_dst[2] = atomic_load_explicit(&tg_or_hi, memory_order_relaxed);
                mask_dst[3] = atomic_load_explicit(&tg_or_lo, memory_order_relaxed);
            }
            return;
        }

        uint p_cands = 0u, m_cands = 0u;
        for (uint j = 0u; j < BPT; ++j) {
            if (b0 + j <= cutoff_bin) {
                p_cands += pre_b[j];
                m_cands += my_b[j];
            }
        }
        const uint seg_pre_cands = tg_sum(p_cands);
        const uint seg_my_cands = tg_sum(m_cands);
        if (seg_my_cands == 0u || seg_start >= seg_stop) return;

        if (tid == 0u) atomic_store_explicit(&local_cnt, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const auto reserve_slots = [&](uint n) -> uint {
            const uint rank = simd_prefix_exclusive_sum(n);
            const uint total = simd_sum(n);
            uint base = 0u;
            if (lane == 0u && total > 0u) {
                base = atomic_fetch_add_explicit(&local_cnt, total, memory_order_relaxed);
            }
            return simd_broadcast_first(base) + rank;
        };

        const uint seg_len = seg_stop - seg_start;
        const uint loop_len = ((seg_len + TG * 4u - 1u) / (TG * 4u)) * (TG * 4u);
        for (uint off = tid * 4u; off < loop_len; off += TG * 4u) {
            const uint i = seg_start + off;
            uint cap_mask = 0u;
            if (i + 4u <= seg_stop) {
                const ulong k0 = row_keys[i + 0u];
                const ulong k1 = row_keys[i + 1u];
                const ulong k2 = row_keys[i + 2u];
                const ulong k3 = row_keys[i + 3u];
                const uint b0 = REFINE_BIN ? dsv41_topk_hi_bin(uint(k0 >> 32)) : uint(k0 >> 53);
                const uint b1 = REFINE_BIN ? dsv41_topk_hi_bin(uint(k1 >> 32)) : uint(k1 >> 53);
                const uint b2 = REFINE_BIN ? dsv41_topk_hi_bin(uint(k2 >> 32)) : uint(k2 >> 53);
                const uint b3 = REFINE_BIN ? dsv41_topk_hi_bin(uint(k3 >> 32)) : uint(k3 >> 53);
                cap_mask |= uint(b0 <= cutoff_bin) << 0u;
                cap_mask |= uint(b1 <= cutoff_bin) << 1u;
                cap_mask |= uint(b2 <= cutoff_bin) << 2u;
                cap_mask |= uint(b3 <= cutoff_bin) << 3u;
            } else {
                for (uint j = 0u; j < 4u && i + j < seg_stop; ++j) {
                    const ulong kv = row_keys[i + j];
                    const uint b = REFINE_BIN ? dsv41_topk_hi_bin(uint(kv >> 32)) : uint(kv >> 53);
                    cap_mask |= uint(b <= cutoff_bin) << j;
                }
            }
            uint slot = seg_pre_cands + reserve_slots(popcount(cap_mask));
            for (uint j = 0u; j < 4u; ++j) {
                if ((cap_mask & (1u << j)) != 0u) dst_cands[slot++] = i + j;
            }
        }
        )metal",
        select_topk_metal_header());

    static const auto seg_finish_kernel = vf::metal_kernel(
        "vf_dsv41_select_topk_seg_finish",
        {"keys", "scores", "params", "seg_meta", "seg_cands"}, {"out"},
        R"metal(
        constexpr uint TG = 512u;
        constexpr uint CAP_TIE = 4096u;
        constexpr uint MID_BINS = 256u;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const uint row = threadgroup_position_in_grid.y;
        const uint num_rows = uint(params[0]);
        const uint width = uint(params[1]);
        const uint k = uint(params[2]);
        const uint num_segs = uint(params[3]);
        const uint cap_slots = uint(params[4]);
        if (row >= num_rows) return;

        const device ulong* row_keys = keys + size_t(row) * size_t(width);
        const device float* row_scores = scores + size_t(row) * size_t(width);
        const device uint* meta = seg_meta + size_t(row) * 8u;
        const device uint* src_cands = seg_cands + size_t(row) * size_t(cap_slots);
        device int* row_out = out + size_t(row) * size_t(k);

        threadgroup uint selected[2048];
        threadgroup atomic_uint shared[5120];
        threadgroup uint sg_vals[32];
        threadgroup atomic_uint sel_cnt;
        threadgroup atomic_uint cand_cnt;
        threadgroup uint tg_cutoff_bin;
        threadgroup uint tg_strict;
        threadgroup uint tg_bucket;
        threadgroup uint tg_ties_seen;
        static_assert(sizeof(selected) + sizeof(shared) + sizeof(sg_vals) +
                      sizeof(sel_cnt) + sizeof(cand_cnt) + 4 * sizeof(uint) <= 32 * 1024,
                      "seg_finish exceeds 32 KiB TG SRAM");

        const auto tg_excl_scan = [&](uint v) -> uint {
            const uint p = simd_prefix_exclusive_sum(v);
            if (lane == 31u) sg_vals[group] = p + v;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (group == 0u) {
                constexpr uint N_SG = TG / 32u;
                const uint x = lane < N_SG ? sg_vals[lane] : 0u;
                sg_vals[lane] = simd_prefix_exclusive_sum(x);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint rank = sg_vals[group] + p;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return rank;
        };

        const auto reserve_slots = [&](threadgroup atomic_uint* counter, uint n) -> uint {
            const uint rank = simd_prefix_exclusive_sum(n);
            const uint total = simd_sum(n);
            uint base = 0u;
            if (lane == 0u && total > 0u) {
                base = atomic_fetch_add_explicit(counter, total, memory_order_relaxed);
            }
            return simd_broadcast_first(base) + rank;
        };

        if (tid == 0u) {
            atomic_store_explicit(&sel_cnt, 0u, memory_order_relaxed);
            atomic_store_explicit(&cand_cnt, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint overflow = meta[0];
        const uint cutoff_hi = meta[1];
        uint need = meta[2];
        uint bucket_cnt = meta[4];
        const uint total_cands = meta[5];

        ulong base_prefix = 0ull;
        uint base_bits = 11u;
        if (REFINE_BIN) {
            dsv41_topk_bin_to_prefix(cutoff_hi, base_prefix, base_bits);
        } else {
            base_prefix = ulong(cutoff_hi) << 53u;
        }

        if (overflow == 0u) {
            if (need == bucket_cnt) {
                for (uint i = tid; i < k; i += TG) selected[i] = src_cands[i];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                ulong prefix = base_prefix;
                uint bits_done = base_bits;
                while (bits_done < 64u && need < bucket_cnt) {
                    const uint nbits = min(8u, 64u - bits_done);
                    const uint shift = 64u - bits_done - nbits;
                    const uint nbins = 1u << nbits;
                    const uint bin_mask = nbins - 1u;
                    const uint top_shift = 64u - bits_done;
                    const uint shard_off = (group & 3u) * nbins;

                    for (uint i = tid; i < 4u * nbins; i += TG) {
                        atomic_store_explicit(&shared[i], 0u, memory_order_relaxed);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint j = tid; j < total_cands; j += TG) {
                        const uint col = src_cands[j];
                        const ulong kv = row_keys[col];
                        if (((kv ^ prefix) >> top_shift) == 0ull) {
                            const uint b = uint((kv >> shift) & ulong(bin_mask));
                            atomic_fetch_add_explicit(&shared[shard_off + b], 1u, memory_order_relaxed);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    uint c = 0u;
                    if (tid < nbins) {
                        c = atomic_load_explicit(&shared[tid], memory_order_relaxed) +
                            atomic_load_explicit(&shared[nbins + tid], memory_order_relaxed) +
                            atomic_load_explicit(&shared[2u * nbins + tid], memory_order_relaxed) +
                            atomic_load_explicit(&shared[3u * nbins + tid], memory_order_relaxed);
                    }
                    const uint bef = tg_excl_scan(c);
                    if (tid < nbins && bef < need && need <= bef + c) {
                        tg_cutoff_bin = tid;
                        tg_strict = bef;
                        tg_bucket = c;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    prefix |= (ulong(tg_cutoff_bin) << shift);
                    need -= tg_strict;
                    bucket_cnt = tg_bucket;
                    bits_done += nbits;
                }

                uint max_tie_col = 0xFFFFFFFFu;
                if (need < bucket_cnt) {
                    uint col_prefix = 0u;
                    uint col_need = need;
                    const uint start_shift = (width > (1u << 24)) ? 24u
                                           : (width > (1u << 16)) ? 16u
                                           : (width > (1u << 8))  ? 8u : 0u;
                    for (int s = int(start_shift); s >= 0; s -= 8) {
                        const uint shift = uint(s);
                        const uint shard_off = (group & 3u) * 256u;
                        for (uint i = tid; i < 1024u; i += TG) {
                            atomic_store_explicit(&shared[i], 0u, memory_order_relaxed);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        for (uint j = tid; j < total_cands; j += TG) {
                            const uint col = src_cands[j];
                            if (row_keys[col] == prefix &&
                                (shift == 24u || (col >> (shift + 8u)) == (col_prefix >> (shift + 8u)))) {
                                const uint b = (col >> shift) & 255u;
                                atomic_fetch_add_explicit(&shared[shard_off + b], 1u, memory_order_relaxed);
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        uint c = 0u;
                        if (tid < 256u) {
                            c = atomic_load_explicit(&shared[tid], memory_order_relaxed) +
                                atomic_load_explicit(&shared[256u + tid], memory_order_relaxed) +
                                atomic_load_explicit(&shared[512u + tid], memory_order_relaxed) +
                                atomic_load_explicit(&shared[768u + tid], memory_order_relaxed);
                        }
                        const uint bef = tg_excl_scan(c);
                        if (tid < 256u && bef < col_need && col_need <= bef + c) {
                            tg_cutoff_bin = tid;
                            tg_strict = bef;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        col_prefix |= (tg_cutoff_bin << shift);
                        col_need -= tg_strict;
                    }
                    max_tie_col = col_prefix;
                }

                const uint final_shift = 64u - bits_done;
                const uint c_loop = ((total_cands + TG - 1u) / TG) * TG;
                for (uint base = 0u; base < c_loop; base += TG) {
                    const uint j = base + tid;
                    bool keep = false;
                    uint col = 0u;
                    if (j < total_cands) {
                        col = src_cands[j];
                        const ulong kv = row_keys[col];
                        const bool is_lt = (kv < prefix);
                        const bool is_eq = !is_lt && (((kv ^ prefix) >> final_shift) == 0ull);
                        keep = is_lt || (is_eq && col <= max_tie_col);
                    }
                    const uint slot = reserve_slots(&sel_cnt, uint(keep));
                    if (keep) selected[slot] = col;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            // Overflow path: check common prefix bits across cutoff_bin from per-segment AND/OR masks
            // to skip zero-entropy tie bits (e.g. tied high-32 score bits), otherwise reduce 8-bit mid-hist.
            const device uint* mask_src = src_cands + size_t(num_segs) * MID_BINS;
            uint all_and_hi = ~0u, all_and_lo = ~0u, all_or_hi = 0u, all_or_lo = 0u;
            for (uint s = 0u; s < num_segs; ++s) {
                all_and_hi &= mask_src[size_t(s) * 4u + 0u];
                all_and_lo &= mask_src[size_t(s) * 4u + 1u];
                all_or_hi |= mask_src[size_t(s) * 4u + 2u];
                all_or_lo |= mask_src[size_t(s) * 4u + 3u];
            }
            const ulong all_and = (ulong(all_and_hi) << 32) | ulong(all_and_lo);
            const ulong all_or = (ulong(all_or_hi) << 32) | ulong(all_or_lo);
            const uint common_bits = uint(clz(all_and ^ all_or));
            const uint mid_bits_done = base_bits + 8u;

            ulong prefix = 0ull;
            uint bits_done = 0u;
            if (common_bits > mid_bits_done) {
                prefix = (common_bits == 64u) ? all_and : (all_and & (~0ull << (64u - common_bits)));
                bits_done = common_bits;
            } else {
                uint c = 0u;
                if (tid < MID_BINS) {
                    for (uint s = 0u; s < num_segs; ++s) {
                        c += src_cands[size_t(s) * MID_BINS + tid];
                    }
                }
                const uint bef = tg_excl_scan(c);
                if (tid < MID_BINS && bef < need && need <= bef + c) {
                    tg_cutoff_bin = tid;
                    tg_strict = bef;
                    tg_bucket = c;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                prefix = base_prefix | (ulong(tg_cutoff_bin) << (56u - base_bits));
                need -= tg_strict;
                bucket_cnt = tg_bucket;
                bits_done = mid_bits_done;
            }
            const uint loop_len = ((width + TG * 4u - 1u) / (TG * 4u)) * (TG * 4u);

            // Refine remaining bits (up to 11 bits per pass) while bucket_cnt > CAP_TIE.
            while (bits_done < 64u && bucket_cnt > CAP_TIE) {
                const uint rem = 64u - bits_done;
                const uint nbits = (rem >= 11u) ? 11u : rem;
                const uint shift = rem - nbits;
                const uint nbins = 1u << nbits;
                const uint bin_mask = nbins - 1u;
                const uint shard_off = (group & 1u) * nbins;
                const uint top_shift = 64u - bits_done;

                for (uint i = tid; i < 2u * nbins; i += TG) {
                    atomic_store_explicit(&shared[i], 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint off = tid * 4u; off < loop_len; off += TG * 4u) {
                    uint bins[4] = {nbins, nbins, nbins, nbins};
                    if (off + 4u <= width) {
                        for (uint j = 0u; j < 4u; ++j) {
                            const ulong kv = row_keys[off + j];
                            if (((kv ^ prefix) >> top_shift) == 0ull) {
                                bins[j] = uint((kv >> shift) & ulong(bin_mask));
                            }
                        }
                    } else {
                        for (uint j = 0u; j < 4u && off + j < width; ++j) {
                            const ulong kv = row_keys[off + j];
                            if (((kv ^ prefix) >> top_shift) == 0ull) {
                                bins[j] = uint((kv >> shift) & ulong(bin_mask));
                            }
                        }
                    }
                    for (uint j = 0u; j < 4u; ++j) {
                        const uint b = bins[j];
                        const uint first = simd_broadcast_first(b);
                        const bool uniform = simd_all(first == b);
                        if (b < nbins && (!uniform || lane == 0u)) {
                            atomic_fetch_add_explicit(&shared[shard_off + b],
                                                      uniform ? 32u : 1u, memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (nbins >= TG) {
                    const uint bpt = nbins / TG;
                    uint c[4] = {0u, 0u, 0u, 0u};
                    uint tsum = 0u;
                    const uint bp0 = tid * bpt;
                    for (uint j = 0u; j < bpt; ++j) {
                        c[j] = atomic_load_explicit(&shared[bp0 + j], memory_order_relaxed) +
                               atomic_load_explicit(&shared[nbins + bp0 + j], memory_order_relaxed);
                        tsum += c[j];
                    }
                    uint rbef = tg_excl_scan(tsum);
                    for (uint j = 0u; j < bpt; ++j) {
                        if (rbef < need && need <= rbef + c[j]) {
                            tg_cutoff_bin = bp0 + j;
                            tg_strict = rbef;
                            tg_bucket = c[j];
                        }
                        rbef += c[j];
                    }
                } else {
                    uint c = 0u;
                    if (tid < nbins) {
                        c = atomic_load_explicit(&shared[tid], memory_order_relaxed) +
                            atomic_load_explicit(&shared[nbins + tid], memory_order_relaxed);
                    }
                    const uint rbef = tg_excl_scan(c);
                    if (tid < nbins && rbef < need && need <= rbef + c) {
                        tg_cutoff_bin = tid;
                        tg_strict = rbef;
                        tg_bucket = c;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                prefix |= (ulong(tg_cutoff_bin) << shift);
                need -= tg_strict;
                bucket_cnt = tg_bucket;
                bits_done += nbits;
            }

            if (bucket_cnt <= CAP_TIE) {
                const uint match_shift = 64u - bits_done;
                const bool take_all_eq = (need == bucket_cnt);
                for (uint off = tid * 4u; off < loop_len; off += TG * 4u) {
                    uint lt_mask = 0u;
                    uint eq_mask = 0u;
                    if (off + 4u <= width) {
                        for (uint j = 0u; j < 4u; ++j) {
                            const ulong kv = row_keys[off + j];
                            const bool is_lt = (kv < prefix);
                            const bool is_eq = !is_lt && (((kv ^ prefix) >> match_shift) == 0ull);
                            lt_mask |= uint(is_lt || (take_all_eq && is_eq)) << j;
                            eq_mask |= uint(!take_all_eq && is_eq) << j;
                        }
                    } else {
                        for (uint j = 0u; j < 4u && off + j < width; ++j) {
                            const ulong kv = row_keys[off + j];
                            const bool is_lt = (kv < prefix);
                            const bool is_eq = !is_lt && (((kv ^ prefix) >> match_shift) == 0ull);
                            lt_mask |= uint(is_lt || (take_all_eq && is_eq)) << j;
                            eq_mask |= uint(!take_all_eq && is_eq) << j;
                        }
                    }
                    uint s_slot = reserve_slots(&sel_cnt, popcount(lt_mask));
                    for (uint j = 0u; j < 4u; ++j) {
                        if ((lt_mask & (1u << j)) != 0u) selected[s_slot++] = off + j;
                    }
                    if (!take_all_eq) {
                        uint c_slot = reserve_slots(&cand_cnt, popcount(eq_mask));
                        for (uint j = 0u; j < 4u; ++j) {
                            if ((eq_mask & (1u << j)) != 0u) {
                                atomic_store_explicit(&shared[c_slot++], off + j, memory_order_relaxed);
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (!take_all_eq) {
                    const uint m = bucket_cnt;
                    while (bits_done < 64u && need < bucket_cnt) {
                        const uint nbits = min(8u, 64u - bits_done);
                        const uint shift = 64u - bits_done - nbits;
                        const uint nbins = 1u << nbits;
                        const uint bin_mask = nbins - 1u;
                        const uint top_shift = 64u - bits_done;
                        const uint shard_off = 4096u + (group & 3u) * nbins;

                        for (uint i = tid; i < 4u * nbins; i += TG) {
                            atomic_store_explicit(&shared[4096u + i], 0u, memory_order_relaxed);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        for (uint j = tid; j < m; j += TG) {
                            const uint col = atomic_load_explicit(&shared[j], memory_order_relaxed);
                            const ulong kv = row_keys[col];
                            if (((kv ^ prefix) >> top_shift) == 0ull) {
                                const uint b = uint((kv >> shift) & ulong(bin_mask));
                                atomic_fetch_add_explicit(&shared[shard_off + b], 1u, memory_order_relaxed);
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        uint c = 0u;
                        if (tid < nbins) {
                            c = atomic_load_explicit(&shared[4096u + tid], memory_order_relaxed) +
                                atomic_load_explicit(&shared[4096u + nbins + tid], memory_order_relaxed) +
                                atomic_load_explicit(&shared[4096u + 2u * nbins + tid], memory_order_relaxed) +
                                atomic_load_explicit(&shared[4096u + 3u * nbins + tid], memory_order_relaxed);
                        }
                        const uint rbef = tg_excl_scan(c);
                        if (tid < nbins && rbef < need && need <= rbef + c) {
                            tg_cutoff_bin = tid;
                            tg_strict = rbef;
                            tg_bucket = c;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        prefix |= (ulong(tg_cutoff_bin) << shift);
                        need -= tg_strict;
                        bucket_cnt = tg_bucket;
                        bits_done += nbits;
                    }

                    uint max_tie_col = 0xFFFFFFFFu;
                    if (need < bucket_cnt) {
                        uint col_prefix = 0u;
                        uint col_need = need;
                        const uint start_shift = (width > (1u << 24)) ? 24u
                                               : (width > (1u << 16)) ? 16u
                                               : (width > (1u << 8))  ? 8u : 0u;
                        for (int s = int(start_shift); s >= 0; s -= 8) {
                            const uint shift = uint(s);
                            const uint shard_off = 4096u + (group & 3u) * 256u;
                            for (uint i = tid; i < 1024u; i += TG) {
                                atomic_store_explicit(&shared[4096u + i], 0u, memory_order_relaxed);
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);

                            for (uint j = tid; j < m; j += TG) {
                                const uint col = atomic_load_explicit(&shared[j], memory_order_relaxed);
                                if (row_keys[col] == prefix &&
                                    (shift == 24u || (col >> (shift + 8u)) == (col_prefix >> (shift + 8u)))) {
                                    const uint b = (col >> shift) & 255u;
                                    atomic_fetch_add_explicit(&shared[shard_off + b], 1u, memory_order_relaxed);
                                }
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);

                            uint c = 0u;
                            if (tid < 256u) {
                                c = atomic_load_explicit(&shared[4096u + tid], memory_order_relaxed) +
                                    atomic_load_explicit(&shared[4096u + 256u + tid], memory_order_relaxed) +
                                    atomic_load_explicit(&shared[4096u + 512u + tid], memory_order_relaxed) +
                                    atomic_load_explicit(&shared[4096u + 768u + tid], memory_order_relaxed);
                            }
                            const uint rbef = tg_excl_scan(c);
                            if (tid < 256u && rbef < col_need && col_need <= rbef + c) {
                                tg_cutoff_bin = tid;
                                tg_strict = rbef;
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);

                            col_prefix |= (tg_cutoff_bin << shift);
                            col_need -= tg_strict;
                        }
                        max_tie_col = col_prefix;
                    }

                    const uint final_shift = 64u - bits_done;
                    const uint m_loop = ((m + TG - 1u) / TG) * TG;
                    for (uint base = 0u; base < m_loop; base += TG) {
                        const uint j = base + tid;
                        bool keep = false;
                        uint col = 0u;
                        if (j < m) {
                            col = atomic_load_explicit(&shared[j], memory_order_relaxed);
                            const ulong kv = row_keys[col];
                            const bool is_lt = (kv < prefix);
                            const bool is_eq = !is_lt && (((kv ^ prefix) >> final_shift) == 0ull);
                            keep = is_lt || (is_eq && col <= max_tie_col);
                        }
                        const uint slot = reserve_slots(&sel_cnt, uint(keep));
                        if (keep) selected[slot] = col;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else {
                if (tid == 0u) tg_ties_seen = 0u;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint w_loop = ((width + TG - 1u) / TG) * TG;
                for (uint base = 0u; base < w_loop; base += TG) {
                    const uint col = base + tid;
                    bool is_lt = false;
                    bool is_eq = false;
                    if (col < width) {
                        const ulong kv = row_keys[col];
                        is_lt = (kv < prefix);
                        is_eq = (kv == prefix);
                    }
                    const uint tie_rank = tg_excl_scan(uint(is_eq));
                    const uint seen = tg_ties_seen;
                    const bool keep = is_lt || (is_eq && (seen + tie_rank < need));
                    const uint slot = reserve_slots(&sel_cnt, uint(keep));
                    if (keep) selected[slot] = col;
                    if (tid == TG - 1u) tg_ties_seen = seen + tie_rank + uint(is_eq);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        uint pad_k = 2u;
        while (pad_k < k) pad_k <<= 1u;
        for (uint i = k + tid; i < pad_k; i += TG) selected[i] = 0xFFFFFFFFu;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint half_n = pad_k >> 1u;
        for (uint size = 2u; size <= pad_k; size <<= 1u) {
            for (uint stride = size >> 1u; stride > 0u; stride >>= 1u) {
                for (uint t = tid; t < half_n; t += TG) {
                    const uint left = (t << 1u) - (t & (stride - 1u));
                    const uint right = left + stride;
                    const uint a = selected[left];
                    const uint b = selected[right];
                    const bool asc = (left & size) == 0u;
                    selected[left] = asc ? min(a, b) : max(a, b);
                    selected[right] = asc ? max(a, b) : min(a, b);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        for (uint i = tid; i < k; i += TG) {
            const uint col = selected[i];
            const float s = row_scores[col];
            row_out[i] = (s > -INFINITY) ? int(col) : -1;
        }
        )metal",
        select_topk_metal_header());

    const bool refine_bin = select_topk_refine_bin_enabled();
    const int cap_slots = 16448;
    const int seg_span = (((width + num_segs - 1) / num_segs) + 3) & ~3;
    const mx::Dtype hist_dtype = (seg_span > 65535) ? mx::uint32 : mx::uint16;
    const std::array<int32_t, 8> pvals{q_len, width, k, num_segs, cap_slots, 0, 0, 0};
    Array params(pvals.data(), {8}, mx::int32);
    Array keys_c = mx::contiguous(keys);
    Array scores_c = mx::contiguous(scores);

    Array part_hist = seg_hist_kernel(
        {keys_c, params}, {{q_len, num_segs, 2048}}, {hist_dtype},
        {256u * static_cast<uint32_t>(num_segs), static_cast<uint32_t>(q_len), 1u}, {256u, 1u, 1u},
        {{"H", hist_dtype}, {"REFINE_BIN", refine_bin}}, std::nullopt, false, {})[0];

    auto cap_outs = seg_capture_kernel(
        {keys_c, params, part_hist}, {{q_len, 8}, {q_len, cap_slots}}, {mx::uint32, mx::uint32},
        {256u * static_cast<uint32_t>(num_segs), static_cast<uint32_t>(q_len), 1u}, {256u, 1u, 1u},
        {{"H", hist_dtype}, {"REFINE_BIN", refine_bin}}, std::nullopt, false, {});

    return seg_finish_kernel(
        {keys_c, scores_c, params, cap_outs[0], cap_outs[1]}, {{q_len, k}}, {mx::int32},
        {512u, static_cast<uint32_t>(q_len), 1u}, {512u, 1u, 1u},
        {{"REFINE_BIN", refine_bin}}, std::nullopt, false, {})[0];
}

// GPU deterministic Top-K selection using unique uint64 sortable keys -> radix select -> sort ascending.
// Invalid (-inf / NaN) positions become -1. Zero CPU loops, zero mx::eval().
inline Array select_topk_gpu(const Array& scores, const Array& keys, int k_limit) {
    const int q_len = scores.shape(0);
    const int width = scores.shape(1);
    ++g_select_topk_stats.calls;
    g_select_topk_stats.rows += static_cast<uint64_t>(q_len);
    if (q_len > 1) {
        ++g_select_topk_stats.batched_calls;
        g_select_topk_stats.batched_rows += static_cast<uint64_t>(q_len);
    }
    const int k = std::min(k_limit, width);
    if (k <= 0) {
        return mx::full({q_len, 1}, -1, mx::int32);
    }
    if (fast_select_topk_enabled() &&
        mx::default_device() == mx::Device::gpu &&
        keys.ndim() == 2 && scores.ndim() == 2 &&
        keys.shape(0) == q_len && keys.shape(1) == width &&
        keys.dtype() == mx::uint64 && scores.dtype() == mx::float32 &&
        q_len > 0 && k > 0 && k < width && k <= 2048 &&
        keys.size() >= 8 && scores.size() >= 8) {
        const int num_segs = select_topk_num_segs(q_len, width);
        if (num_segs > 1) {
            return select_topk_segmented_gpu(scores, keys, q_len, width, k, num_segs);
        }
        return select_topk_single_tg_gpu(scores, keys, q_len, width, k);
    }
    Array top_idx(0);
    if (k < width) {
        auto part = mx::argpartition(keys, k, -1);
        top_idx = mx::astype(mx::slice(part, {0, 0}, {q_len, k}), mx::int32);
    } else {
        top_idx = mx::broadcast_to(mx::expand_dims(mx::arange(0, width, mx::int32), 0), {q_len, width});
    }
    top_idx = mx::sort(top_idx, -1);
    auto gathered = mx::take_along_axis(scores, top_idx, -1);
    auto valid = mx::greater(gathered, Array(-std::numeric_limits<float>::infinity(), mx::float32));
    return mx::where(valid, top_idx, Array(-1, mx::int32));
}

// Sharding pays in the long visible range with 16-row query tiles.
inline constexpr int indexer_long_query_tile = 16;
inline constexpr int indexer_shards_per_dispatch = 16;
inline constexpr int indexer_select_threads = 256;

inline bool use_sharded_indexer(int queries, int visible, int topk) {
    return visible > indexer_long_visible && queries <= indexer_long_query_tile &&
           topk > 0 && topk <= indexer_shard_width(queries);
}

// VESPERFORGE_DSV41_STOCK_INDEXER=1 selects the stock selector for an A/B run.
inline bool stock_indexer_control() {
    const auto* value = std::getenv("VESPERFORGE_DSV41_STOCK_INDEXER");
    return value && std::string_view(value) == "1";
}

struct IndexerShardStats {
    std::atomic<uint64_t> calls{0};
    std::atomic<uint64_t> rows{0};
};

// Load-time prewarm sets this on its own thread so the process-wide dispatch counters
// below count only real requests, from any thread.
inline thread_local bool process_counters_paused = false;

inline IndexerShardStats& indexer_shard_stats(bool masked) {
    static std::array<IndexerShardStats, 2> stats;
    return stats[masked ? 1 : 0];
}

// The histogram finds the rank of the last winner. The prefix sums keep ties
// and output slots in source order, including selected slots that later become -1.
inline constexpr auto kIndexerHistogramSelection = R"metal(
    static_assert(TG == bins && TG / simd_width == 8 && bins / simd_width == 8);
    // The stock scorer promotes BF16 to FP32 before encoding the key.
    // Its first 16 bits preserve score order and ties. Source IDs are
    // ascending within each shard, so ties retain the first IDs.
    constexpr uint copies = 4;
    threadgroup atomic_uint histogram[copies][bins];
    threadgroup uint cutoff_byte, remaining;
    uint cutoff = 0, need = topk;
    for (int shift = 8; shift >= 0; shift -= 8) {
        for (uint bank = 0; bank < copies; ++bank) {
            atomic_store_explicit(&histogram[bank][tid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint mask = shift == 8 ? 0u : (~0u << uint(shift + 8));
        for (uint base = 0; base < size; base += TG) {
            const uint pos = base + tid;
            uint bin = bins;
            if (pos < size) {
                const uint key = rank(read(pos));
                if ((key & mask) == cutoff) {
                    bin = (key >> uint(shift)) & 255u;
                }
            }
            const bool uniform = simd_all(simd_broadcast_first(bin) == bin);
            if (bin < bins && (!uniform || lane == 0u)) {
                atomic_fetch_add_explicit(&histogram[sg % copies][bin], uniform ? simd_width : 1u,
                                          memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            uint counts[8];
            uint total = 0;
            for (uint j = 0; j < 8; ++j) {
                uint bin_count = 0;
                for (uint bank = 0; bank < copies; ++bank) {
                    bin_count += atomic_load_explicit(&histogram[bank][lane * 8u + j],
                                                      memory_order_relaxed);
                }
                counts[j] = bin_count;
                total += bin_count;
            }
            uint before = simd_prefix_exclusive_sum(total);
            if (before < need && need <= before + total) {
                for (uint j = 0; j < 8; ++j) {
                    if (need <= before + counts[j]) {
                        cutoff_byte = lane * 8u + j;
                        remaining = need - before;
                        break;
                    }
                    before += counts[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cutoff |= cutoff_byte << uint(shift);
        need = remaining;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup uint by_group[TG / simd_width];
    const auto exclusive = [&](uint value) -> uint {
        const uint local = simd_prefix_exclusive_sum(value);
        if (lane == simd_width - 1u) by_group[sg] = local + value;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint count = lane < TG / simd_width ? by_group[lane] : 0u;
            const uint before = simd_prefix_exclusive_sum(count);
            if (lane < TG / simd_width) by_group[lane] = before;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint result = by_group[sg] + local;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return result;
    };

    if constexpr (COALESCED_OUTPUT) {
        // Each SIMD group scans a contiguous span with one rank per lane.
        const uint span = ((size + TG - 1u) / TG) * simd_width;
        const uint begin = sg * span, end = min(begin + span, size);
        uint better_count = 0, equal_count = 0;
        for (uint base = begin; base < end; base += simd_width) {
            const uint pos = base + lane;
            const uint key = pos < end ? rank(read(pos)) : 0x10000u;
            better_count += uint(key < cutoff);
            equal_count += uint(key == cutoff);
        }
        const uint equal_total = simd_sum(equal_count);
        const uint better_total = simd_sum(better_count);
        const uint equal_before = simd_broadcast_first(exclusive(lane == 0u ? equal_total : 0u));
        const uint better_before = simd_broadcast_first(exclusive(lane == 0u ? better_total : 0u));
        uint remaining_equal = need - min(need, equal_before);
        uint slot = better_before + min(need, equal_before);
        for (uint base = begin; base < end; base += simd_width) {
            const uint pos = base + lane;
            const auto key = pos < end ? read(pos) : decltype(read(pos))(0);
            const uint score = pos < end ? rank(key) : 0x10000u;
            const bool equal = score == cutoff && remaining_equal != 0u;
            const bool better = score < cutoff;
            if (!simd_any(equal || better)) continue;
            bool take = better;
            if (simd_any(equal)) {
                const uint before = simd_prefix_exclusive_sum(uint(equal));
                take = take || (equal && before < remaining_equal);
                remaining_equal -= min(remaining_equal, simd_broadcast(before + uint(equal), 31));
            }
            const uint before = simd_prefix_exclusive_sum(uint(take));
            if (take) emit(pos, key, slot + before);
            slot += simd_broadcast(before + uint(take), 31);
        }
        return;
    }

    const uint span = (size + TG - 1u) / TG;
    const uint begin = tid * span, end = min(begin + span, size);
    uint first_count = 0, equal_count = 0;
    for (uint i = begin; i < end; ++i) {
        const uint key = rank(read(i));
        first_count += uint(key < cutoff);
        equal_count += uint(key == cutoff);
    }
    const uint equal_before = exclusive(equal_count);
    uint take = equal_before < need ? min(need - equal_before, equal_count) : 0u;
    uint slot = exclusive(first_count + take);
    for (uint i = begin; i < end; ++i) {
        const auto key = read(i);
        const uint score = rank(key);
        if (score < cutoff || (score == cutoff && take != 0u)) {
            if (score == cutoff) --take;
            emit(i, key, slot++);
        }
    }
)metal";

// Input keys are u64 sort keys or u32 keys from `indexer_score_nax_gpu`. Shard `i` starts
// at token `first_id` plus the widths of the shards before it, which restores the u64 key of a u32 key
// bit for bit: a BF16 score leaves the low half of its rank all ones when positive and zero
// when negative. `Shortlist::cone` instead emits each compact column shifted left by one with
// a valid bit in bit 0, so sorting the output orders the picks by column.
enum class Shortlist { u64, u32, cone };

// VESPERFORGE_DSV41_SHORTLIST_CAPTURE=0 selects the four-pass scalar shortlist kernel.
inline bool indexer_shortlist_capture_enabled() {
    const auto* value = std::getenv("VESPERFORGE_DSV41_SHORTLIST_CAPTURE");
    return !(value && std::string_view(value) == "0");
}

inline const mx::fast::CustomKernelFunction& indexer_shortlist_kernel(Shortlist mode) {
    static const auto build = [](Shortlist mode) {
        static constexpr auto kPtrHelpers = R"metal(
template <typename T>
inline void dsv41_bind_ptr(const device T* p, const device T* thread& dp, const constant T* thread& cp) {
    dp = p;
    cp = nullptr;
}
template <typename T>
inline void dsv41_bind_ptr(const constant T* p, const device T* thread& dp, const constant T* thread& cp) {
    dp = nullptr;
    cp = p;
}
inline const device packed_uint4* dsv41_as_packed_uint4(const device uint* p) {
    return reinterpret_cast<const device packed_uint4*>(p);
}
inline const constant packed_uint4* dsv41_as_packed_uint4(const constant uint* p) {
    return reinterpret_cast<const constant packed_uint4*>(p);
}
inline const device packed_uint4* dsv41_as_packed_uint4(const device ulong* p) {
    return reinterpret_cast<const device packed_uint4*>(p);
}
inline const constant packed_uint4* dsv41_as_packed_uint4(const constant ulong* p) {
    return reinterpret_cast<const constant packed_uint4*>(p);
}
)metal";
        std::vector<std::string> inputs{"params"};
        std::string body = R"metal(
            constexpr uint bins = 256, simd_width = 32;
            constexpr uint topk = TOPK;
            const uint shard = threadgroup_position_in_grid.x;
            const uint row = threadgroup_position_in_grid.y;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint tid = sg * simd_width + lane;
            const uint size = uint(params[shard]);
            const size_t start_row = size_t(row) * size;
            const auto rank = [](ulong key) -> uint { return KEY_U32 ? uint(key >> 16) : uint(key >> 48); };
            const uint first_id = uint(params[MAX_SHARDS + shard]);
            const auto encode = [&](ulong key) -> ulong {
                if (CONE) {
                    // The stock FP32 test is score > -inf, so NaNs and -inf both fail.
                    const uint ordered = ~rank(key) & 0xffffu;
                    const uint bits = (ordered & 0x8000u) != 0u ? ordered ^ 0x8000u : ~ordered & 0xffffu;
                    const uint valid = uint((bits & 0x7fffu) < 0x7f80u || bits == 0x7f80u);
                    return ((key & 0xffffu) << 1) | valid;
                }
                if (!KEY_U32) return key;
                const ulong fill = (rank(key) & 0x8000u) == 0u ? 0xffffu : 0u;
                return (ulong(rank(key)) << 48) | (fill << 32) | ulong(first_id + uint(key & 0xffffu));
            };
            const auto dst = out + (size_t(row) * uint(params[2 * MAX_SHARDS]) + shard) * topk;
            const auto emit = [&](uint, ulong key, uint slot) { dst[slot] = encode(key); };

            if constexpr (FAST) {
                static_assert(TG == bins && TG / simd_width == 8 && bins / simd_width == 8);
                constexpr uint copies = 4;
                constexpr uint capture_capacity = CAPTURE ? 4096u : 1u;
                static_assert(capture_capacity * sizeof(uint) +
                              copies * bins * sizeof(atomic_uint) +
                              (TG / simd_width + 3u) * sizeof(uint) + sizeof(atomic_uint) <= 32768u);
                threadgroup atomic_uint histogram[copies][bins];
                threadgroup uint captured[capture_capacity];
                threadgroup uint cutoff_byte, remaining, high_count;
                threadgroup atomic_uint captured_count;
                threadgroup uint by_group[TG / simd_width];
        )metal";
        body += mode == Shortlist::u64
            ? "const device ulong* dev_ptr = nullptr; const constant ulong* const_ptr = nullptr;\n"
            : "const device uint* dev_ptr = nullptr; const constant uint* const_ptr = nullptr;\n";
        body += "switch (shard) {\n";
        for (int i = 0; i < indexer_shards_per_dispatch; ++i) {
            const auto id = std::to_string(i);
            inputs.push_back("keys" + id);
            body += "case " + id + "u: dsv41_bind_ptr(keys" + id + " + start_row, dev_ptr, const_ptr); break;\n";
        }
        body += R"metal(
                }
                const auto run_shard = [&](auto shard_ptr) {
                    if (size <= topk) {
                        for (uint i = tid; i < topk; i += TG) {
                            dst[i] = i < size ? encode(ulong(shard_ptr[i])) : ~0ul;
                        }
                        return;
                    }

                    if constexpr (CAPTURE) {
                        if (tid == 0u) {
                            atomic_store_explicit(&captured_count, 0u, memory_order_relaxed);
                        }
                    }
                    const auto reserve = [&](uint count) -> uint {
                        const uint before = simd_prefix_exclusive_sum(count);
                        const uint total = simd_sum(count);
                        uint offset = 0u;
                        if (lane == 0u) {
                            offset = atomic_fetch_add_explicit(&captured_count, total, memory_order_relaxed);
                        }
                        return simd_broadcast_first(offset) + before;
                    };

                    uint cutoff = 0u, need = topk, candidates = 0u;
                    const uint vec_count = size >> 2;
                    const uint vec_end = vec_count << 2;
                    for (int shift = 8; shift >= 0; shift -= 8) {
                        for (uint bank = 0u; bank < copies; ++bank) {
                            atomic_store_explicit(&histogram[bank][tid], 0u, memory_order_relaxed);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        const bool do_capture = CAPTURE && shift == 0 && candidates <= capture_capacity && size <= 65536u;
                        if constexpr (KEY_U32) {
                            const auto ptr4 = dsv41_as_packed_uint4(shard_ptr);
                            for (uint base = 0u; base < vec_count; base += TG) {
                                const uint vidx = base + tid;
                                const bool in_bounds = vidx < vec_count;
                                if (shift == 8) {
                                    const uint4 v = in_bounds ? uint4(ptr4[vidx]) : uint4(0);
                                    const uint b0 = v.x >> 24, b1 = v.y >> 24, b2 = v.z >> 24, b3 = v.w >> 24;
                                    const uint same_bin = (in_bounds && b0 == b1 && b0 == b2 && b0 == b3) ? b0 : bins;
                                    const bool uniform = simd_all(simd_broadcast_first(same_bin) == same_bin) && same_bin < bins;
                                    if (uniform) {
                                        if (lane == 0u) {
                                            atomic_fetch_add_explicit(&histogram[sg % copies][same_bin],
                                                                      4u * simd_width, memory_order_relaxed);
                                        }
                                    } else if (in_bounds) {
                                        if (same_bin < bins) {
                                            atomic_fetch_add_explicit(&histogram[sg % copies][same_bin], 4u, memory_order_relaxed);
                                        } else {
                                            atomic_fetch_add_explicit(&histogram[sg % copies][b0], 1u, memory_order_relaxed);
                                            atomic_fetch_add_explicit(&histogram[sg % copies][b1], 1u, memory_order_relaxed);
                                            atomic_fetch_add_explicit(&histogram[sg % copies][b2], 1u, memory_order_relaxed);
                                            atomic_fetch_add_explicit(&histogram[sg % copies][b3], 1u, memory_order_relaxed);
                                        }
                                    }
                                } else {
                                    const uint4 r = in_bounds ? (uint4(ptr4[vidx]) >> 16) : uint4(0);
                                    if (do_capture) {
                                        const bool4 take = in_bounds ? (r & 0xff00u) <= cutoff : bool4(false);
                                        if (simd_any(any(take))) {
                                            uint slot = reserve(uint(take.x) + uint(take.y) + uint(take.z) + uint(take.w));
                                            const uint col = vidx << 2;
                                            if (take.x) captured[slot++] = (col << 16) | r.x;
                                            if (take.y) captured[slot++] = ((col + 1u) << 16) | r.y;
                                            if (take.z) captured[slot++] = ((col + 2u) << 16) | r.z;
                                            if (take.w) captured[slot] = ((col + 3u) << 16) | r.w;
                                        }
                                    }
                                    if (in_bounds) {
                                        if ((r.x & 0xff00u) == cutoff) atomic_fetch_add_explicit(&histogram[sg % copies][r.x & 255u], 1u, memory_order_relaxed);
                                        if ((r.y & 0xff00u) == cutoff) atomic_fetch_add_explicit(&histogram[sg % copies][r.y & 255u], 1u, memory_order_relaxed);
                                        if ((r.z & 0xff00u) == cutoff) atomic_fetch_add_explicit(&histogram[sg % copies][r.z & 255u], 1u, memory_order_relaxed);
                                        if ((r.w & 0xff00u) == cutoff) atomic_fetch_add_explicit(&histogram[sg % copies][r.w & 255u], 1u, memory_order_relaxed);
                                    }
                                }
                            }
                            const uint pos = vec_end + tid;
                            const bool in_tail = pos < size;
                            const uint r = in_tail ? (shard_ptr[pos] >> 16) : 0u;
                            if (do_capture) {
                                const bool take = in_tail && (r & 0xff00u) <= cutoff;
                                if (simd_any(take)) {
                                    const uint slot = reserve(uint(take));
                                    if (take) captured[slot] = (pos << 16) | r;
                                }
                            }
                            if (in_tail && (shift == 8 || (r & 0xff00u) == cutoff)) {
                                atomic_fetch_add_explicit(&histogram[sg % copies][(r >> uint(shift)) & 255u], 1u,
                                                          memory_order_relaxed);
                            }
                        } else {
                            const auto ptr4 = dsv41_as_packed_uint4(shard_ptr);
                            const uint vec2_count = size >> 1;
                            const uint vec2_end = vec2_count << 1;
                            for (uint base = 0u; base < vec2_count; base += TG) {
                                const uint vidx = base + tid;
                                const bool in_bounds = vidx < vec2_count;
                                if (shift == 8) {
                                    const uint4 v = in_bounds ? uint4(ptr4[vidx]) : uint4(0);
                                    const uint b0 = v.y >> 24, b1 = v.w >> 24;
                                    const uint same_bin = (in_bounds && b0 == b1) ? b0 : bins;
                                    const bool uniform = simd_all(simd_broadcast_first(same_bin) == same_bin) && same_bin < bins;
                                    if (uniform) {
                                        if (lane == 0u) {
                                            atomic_fetch_add_explicit(&histogram[sg % copies][same_bin],
                                                                      2u * simd_width, memory_order_relaxed);
                                        }
                                    } else if (in_bounds) {
                                        if (same_bin < bins) {
                                            atomic_fetch_add_explicit(&histogram[sg % copies][same_bin], 2u, memory_order_relaxed);
                                        } else {
                                            atomic_fetch_add_explicit(&histogram[sg % copies][b0], 1u, memory_order_relaxed);
                                            atomic_fetch_add_explicit(&histogram[sg % copies][b1], 1u, memory_order_relaxed);
                                        }
                                    }
                                } else {
                                    const uint4 v = in_bounds ? uint4(ptr4[vidx]) : uint4(0);
                                    const uint r0 = v.y >> 16, r1 = v.w >> 16;
                                    if (do_capture) {
                                        const bool take0 = in_bounds && (r0 & 0xff00u) <= cutoff;
                                        const bool take1 = in_bounds && (r1 & 0xff00u) <= cutoff;
                                        if (simd_any(take0 || take1)) {
                                            uint slot = reserve(uint(take0) + uint(take1));
                                            const uint col = vidx << 1;
                                            if (take0) captured[slot++] = (col << 16) | r0;
                                            if (take1) captured[slot] = ((col + 1u) << 16) | r1;
                                        }
                                    }
                                    if (in_bounds) {
                                        if ((r0 & 0xff00u) == cutoff) atomic_fetch_add_explicit(&histogram[sg % copies][r0 & 255u], 1u, memory_order_relaxed);
                                        if ((r1 & 0xff00u) == cutoff) atomic_fetch_add_explicit(&histogram[sg % copies][r1 & 255u], 1u, memory_order_relaxed);
                                    }
                                }
                            }
                            if (vec2_end < size) {
                                const uint pos = vec2_end;
                                const bool is_tail = tid == 0u;
                                const uint r = is_tail ? uint(shard_ptr[pos] >> 48) : 0u;
                                if (do_capture) {
                                    const bool take = is_tail && (r & 0xff00u) <= cutoff;
                                    if (simd_any(take)) {
                                        const uint slot = reserve(uint(take));
                                        if (take) captured[slot] = (pos << 16) | r;
                                    }
                                }
                                if (is_tail && (shift == 8 || (r & 0xff00u) == cutoff)) {
                                    atomic_fetch_add_explicit(&histogram[sg % copies][(r >> uint(shift)) & 255u], 1u,
                                                              memory_order_relaxed);
                                }
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (sg == 0u) {
                            uint counts[8];
                            uint total = 0u;
                            for (uint j = 0u; j < 8u; ++j) {
                                uint bin_count = 0u;
                                for (uint bank = 0u; bank < copies; ++bank) {
                                    bin_count += atomic_load_explicit(&histogram[bank][lane * 8u + j],
                                                                      memory_order_relaxed);
                                }
                                counts[j] = bin_count;
                                total += bin_count;
                            }
                            uint before = simd_prefix_exclusive_sum(total);
                            if (before < need && need <= before + total) {
                                for (uint j = 0u; j < 8u; ++j) {
                                    if (need <= before + counts[j]) {
                                        cutoff_byte = lane * 8u + j;
                                        remaining = need - before;
                                        if (shift == 8) high_count = before + counts[j];
                                        break;
                                    }
                                    before += counts[j];
                                }
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        cutoff |= cutoff_byte << uint(shift);
                        need = remaining;
                        if (shift == 8) candidates = high_count;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }

                    const auto exclusive = [&](uint value) -> uint {
                        const uint local = simd_prefix_exclusive_sum(value);
                        if (lane == simd_width - 1u) by_group[sg] = local + value;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (sg == 0u) {
                            const uint count = lane < TG / simd_width ? by_group[lane] : 0u;
                            const uint before = simd_prefix_exclusive_sum(count);
                            if (lane < TG / simd_width) by_group[lane] = before;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        const uint result = by_group[sg] + local;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        return result;
                    };

                    if constexpr (CAPTURE) {
                        if (candidates <= capture_capacity && size <= 65536u) {
                            const uint padded = candidates <= 1u ? 1u : 1u << (32u - clz(candidates - 1u));
                            for (uint i = tid + candidates; i < padded; i += TG) {
                                captured[i] = ~0u;
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            for (uint width = 2u; width <= padded; width <<= 1) {
                                for (uint gap = width >> 1; gap != 0u; gap >>= 1) {
                                    for (uint pair = tid; pair < (padded >> 1); pair += TG) {
                                        const uint left = 2u * pair - (pair & (gap - 1u));
                                        const uint right = left + gap;
                                        const uint a = captured[left], b = captured[right];
                                        if ((a > b) == ((left & width) == 0u)) {
                                            captured[left] = b;
                                            captured[right] = a;
                                        }
                                    }
                                    threadgroup_barrier(mem_flags::mem_threadgroup);
                                }
                            }
                            const uint span = (candidates + TG - 1u) / TG;
                            const uint begin = tid * span, end = min(begin + span, candidates);
                            uint counts = 0u;
                            for (uint i = begin; i < end; ++i) {
                                const uint r = captured[i] & 0xffffu;
                                counts += uint(r < cutoff) + (uint(r == cutoff) << 16);
                            }
                            const uint prefix = exclusive(counts);
                            uint equal = prefix >> 16;
                            uint slot = (prefix & 0xffffu) + min(need, equal);
                            for (uint i = begin; i < end; ++i) {
                                const uint packed = captured[i];
                                const uint r = packed & 0xffffu;
                                if (r < cutoff || (r == cutoff && equal++ < need)) {
                                    const uint pos = packed >> 16;
                                    emit(pos, ulong(shard_ptr[pos]), slot++);
                                }
                            }
                            return;
                        }
                    }

                    constexpr uint num_sg = TG / simd_width;
                    if constexpr (KEY_U32) {
                        const auto ptr4 = dsv41_as_packed_uint4(shard_ptr);
                        const uint vec_span = (vec_count + num_sg - 1u) / num_sg;
                        const uint v_begin = min(sg * vec_span, vec_count);
                        const uint v_end = min(v_begin + vec_span, vec_count);
                        uint better_count = 0u, equal_count = 0u;
                        for (uint base = v_begin; base < v_end; base += simd_width) {
                            const uint vidx = base + lane;
                            if (vidx < v_end) {
                                const uint4 r = uint4(ptr4[vidx]) >> 16;
                                better_count += uint(r.x < cutoff) + uint(r.y < cutoff) +
                                                uint(r.z < cutoff) + uint(r.w < cutoff);
                                equal_count += uint(r.x == cutoff) + uint(r.y == cutoff) +
                                               uint(r.z == cutoff) + uint(r.w == cutoff);
                            }
                        }
                        if (sg == num_sg - 1u) {
                            const uint pos = vec_end + lane;
                            if (pos < size) {
                                const uint r = shard_ptr[pos] >> 16;
                                better_count += uint(r < cutoff);
                                equal_count += uint(r == cutoff);
                            }
                        }
                        const uint equal_total = simd_sum(equal_count);
                        const uint better_total = simd_sum(better_count);
                        const uint equal_before = simd_broadcast_first(exclusive(lane == 0u ? equal_total : 0u));
                        const uint better_before = simd_broadcast_first(exclusive(lane == 0u ? better_total : 0u));
                        uint remaining_equal = need - min(need, equal_before);
                        uint slot = better_before + min(need, equal_before);

                        const uint begin = v_begin << 2;
                        const uint end = (sg == num_sg - 1u) ? size : (v_end << 2);
                        for (uint base = begin; base < end; base += simd_width) {
                            const uint pos = base + lane;
                            const ulong key = pos < end ? ulong(shard_ptr[pos]) : 0ul;
                            const uint score = pos < end ? rank(key) : 0x10000u;
                            const bool equal = score == cutoff && remaining_equal != 0u;
                            const bool better = score < cutoff;
                            if (!simd_any(equal || better)) continue;
                            bool take = better;
                            if (simd_any(equal)) {
                                const uint before = simd_prefix_exclusive_sum(uint(equal));
                                take = take || (equal && before < remaining_equal);
                                remaining_equal -= min(remaining_equal, simd_broadcast(before + uint(equal), 31));
                            }
                            const uint before = simd_prefix_exclusive_sum(uint(take));
                            if (take) emit(pos, key, slot + before);
                            slot += simd_broadcast(before + uint(take), 31);
                        }
                    } else {
                        const auto ptr4 = dsv41_as_packed_uint4(shard_ptr);
                        const uint vec2_count = size >> 1;
                        const uint vec2_end = vec2_count << 1;
                        const uint vec_span = (vec2_count + num_sg - 1u) / num_sg;
                        const uint v_begin = min(sg * vec_span, vec2_count);
                        const uint v_end = min(v_begin + vec_span, vec2_count);
                        uint better_count = 0u, equal_count = 0u;
                        for (uint base = v_begin; base < v_end; base += simd_width) {
                            const uint vidx = base + lane;
                            if (vidx < v_end) {
                                const uint4 v = uint4(ptr4[vidx]);
                                const uint r0 = v.y >> 16, r1 = v.w >> 16;
                                better_count += uint(r0 < cutoff) + uint(r1 < cutoff);
                                equal_count += uint(r0 == cutoff) + uint(r1 == cutoff);
                            }
                        }
                        if (sg == num_sg - 1u && lane == 0u && vec2_end < size) {
                            const uint r = uint(shard_ptr[vec2_end] >> 48);
                            better_count += uint(r < cutoff);
                            equal_count += uint(r == cutoff);
                        }
                        const uint equal_total = simd_sum(equal_count);
                        const uint better_total = simd_sum(better_count);
                        const uint equal_before = simd_broadcast_first(exclusive(lane == 0u ? equal_total : 0u));
                        const uint better_before = simd_broadcast_first(exclusive(lane == 0u ? better_total : 0u));
                        uint remaining_equal = need - min(need, equal_before);
                        uint slot = better_before + min(need, equal_before);

                        const uint begin = v_begin << 1;
                        const uint end = (sg == num_sg - 1u) ? size : (v_end << 1);
                        for (uint base = begin; base < end; base += simd_width) {
                            const uint pos = base + lane;
                            const ulong key = pos < end ? shard_ptr[pos] : 0ul;
                            const uint score = pos < end ? uint(key >> 48) : 0x10000u;
                            const bool equal = score == cutoff && remaining_equal != 0u;
                            const bool better = score < cutoff;
                            if (!simd_any(equal || better)) continue;
                            bool take = better;
                            if (simd_any(equal)) {
                                const uint before = simd_prefix_exclusive_sum(uint(equal));
                                take = take || (equal && before < remaining_equal);
                                remaining_equal -= min(remaining_equal, simd_broadcast(before + uint(equal), 31));
                            }
                            const uint before = simd_prefix_exclusive_sum(uint(take));
                            if (take) emit(pos, key, slot + before);
                            slot += simd_broadcast(before + uint(take), 31);
                        }
                    }
                };
                if (dev_ptr != nullptr) {
                    run_shard(dev_ptr);
                } else {
                    run_shard(const_ptr);
                }
                return;
            }

            const auto read = [&](uint column) -> ulong {
                switch (shard) {
        )metal";
        for (int i = 0; i < indexer_shards_per_dispatch; ++i) {
            const auto id = std::to_string(i);
            body += "case " + id + "u: return keys" + id + "[start_row + column];\n";
        }
        body += R"metal(
                }
                return ~0ul;
            };
            if (size <= topk) {
                for (uint i = tid; i < topk; i += TG) {
                    dst[i] = i < size ? encode(read(i)) : ~0ul;
                }
                return;
            }
        )metal";
        body += kIndexerHistogramSelection;
        const char* name = mode == Shortlist::u64 ? "vf_dsv41_indexer_local_shortlist"
            : mode == Shortlist::u32 ? "vf_dsv41_indexer_local_shortlist_u32" : "vf_dsv41_indexer_cone_shortlist";
        return vf::metal_kernel(name, inputs, {"out"}, body, kPtrHelpers);
    };
    static const auto u64 = build(Shortlist::u64);
    static const auto u32 = build(Shortlist::u32);
    static const auto cone = build(Shortlist::cone);
    return mode == Shortlist::u64 ? u64 : mode == Shortlist::u32 ? u32 : cone;
}

inline Array indexer_local_shortlist(std::span<const Array> keys, int topk, int first_id,
                                     bool cone = false) {
    assert(!keys.empty() && keys.size() <= indexer_shards_per_dispatch);
    const bool key_u32 = keys.front().dtype() == mx::uint32;
    assert(!cone || (key_u32 && keys.size() == 1));
    const int rows = keys.front().shape(0);
    const int shards = static_cast<int>(keys.size());
    std::array<int32_t, 2 * indexer_shards_per_dispatch + 1> params{};
    params.back() = shards;
    int max_width = 0;
    for (int shard = 0, id = first_id; shard < shards; ++shard) {
        assert(keys[shard].dtype() == keys.front().dtype());
        params[shard] = keys[shard].shape(1);
        params[indexer_shards_per_dispatch + shard] = id;
        max_width = std::max(max_width, keys[shard].shape(1));
        id += keys[shard].shape(1);
    }
    const auto mode = cone ? Shortlist::cone : key_u32 ? Shortlist::u32 : Shortlist::u64;
    const bool fast = indexer_shortlist_capture_enabled();
    const bool capture = fast && (key_u32 ? max_width >= 32768 : max_width == 65536);
    std::vector<Array> inputs{Array(params.data(), {static_cast<int>(params.size())}, mx::int32)};
    inputs.insert(inputs.end(), keys.begin(), keys.end());
    inputs.resize(indexer_shards_per_dispatch + 1, keys.front());
    static_assert(indexer_shards_per_dispatch + 2 <= 30);
    return indexer_shortlist_kernel(mode)(
        inputs, {{rows, shards * topk}}, {cone ? mx::uint32 : mx::uint64},
        {shards * indexer_select_threads, rows, 1}, {indexer_select_threads, 1, 1},
        {{"TG", indexer_select_threads}, {"TOPK", topk}, {"MAX_SHARDS", indexer_shards_per_dispatch},
         {"KEY_U32", key_u32}, {"CONE", cone}, {"COALESCED_OUTPUT", false},
         {"FAST", fast}, {"CAPTURE", capture}},
        std::nullopt, false, {})[0];
}

// VESPERFORGE_DSV41_INDEXER_TOPK_VEC4=0 selects the scalar rank histogram for an A/B run.
inline bool indexer_topk_vec4_enabled() {
    const auto* value = std::getenv("VESPERFORGE_DSV41_INDEXER_TOPK_VEC4");
    return !(value && std::string_view(value) == "0");
}

// VESPERFORGE_DSV41_RANK_TOPK_REFINE=0 falls back to 256-bin exponent histograms and >=128K capture.
inline bool indexer_rank_topk_refine_enabled() {
    const auto* value = std::getenv("VESPERFORGE_DSV41_RANK_TOPK_REFINE");
    return !(value && std::string_view(value) == "0");
}

// A full rank tile has implicit token IDs. A short final shard may be a
// separate input to keep its original split-K accumulation order.
inline std::vector<Array> select_indexer_ranks(const Array& ranks, const Array* split_ranks,
                                              int k, bool block_mask) {
    static const auto build = [](bool mask) {
        std::string lut_header = "constant ushort kRank16HiLut[256] = {";
        for (uint32_t hi = 0; hi < 256u; ++hi) {
            uint32_t base = 0u, shift = 8u;
            if (hi < 0x39u) { base = hi; shift = 8u; }
            else if (hi < 0x3Bu) { base = 57u + ((hi - 0x39u) << 4u); shift = 4u; }
            else if (hi < 0x41u) { base = 89u + ((hi - 0x3Bu) << 5u); shift = 3u; }
            else if (hi < 0x43u) { base = 281u + ((hi - 0x41u) << 4u); shift = 4u; }
            else { base = hi + 246u; shift = 8u; }
            if (hi != 0u) lut_header += ",";
            lut_header += std::to_string((shift << 9u) | base) + "u";
        }
        lut_header += "};\n";
        static constexpr const char* kPrefillRank16BinMetalHeader = R"metal(
inline uint dsv41_rank16_hi_bin(uint rk) {
    const uint e = uint(kRank16HiLut[rk >> 8u]);
    return (e & 0x1FFu) + ((rk & 0xFFu) >> (e >> 9u));
}
inline uint4 dsv41_rank16_hi_bin4(uint4 rk) {
    const uint4 h = rk >> 8u;
    const uint4 e = uint4(kRank16HiLut[h.x], kRank16HiLut[h.y], kRank16HiLut[h.z], kRank16HiLut[h.w]);
    return (e & 0x1FFu) + ((rk & 0xFFu) >> (e >> 9u));
}
inline void dsv41_rank16_bin_range(uint bin, thread uint& base, thread uint& rem_mask) {
    if (bin < 57u)       { base = bin << 8u;                           rem_mask = 0xFFu; }
    else if (bin < 89u)  { base = 0x3900u + ((bin - 57u)  << 4u);      rem_mask = 0x0Fu; }
    else if (bin < 281u) { base = 0x3B00u + ((bin - 89u)  << 3u);      rem_mask = 0x07u; }
    else if (bin < 313u) { base = 0x4100u + ((bin - 281u) << 4u);      rem_mask = 0x0Fu; }
    else                 { base = 0x4300u + ((bin - 313u) << 8u);      rem_mask = 0xFFu; }
}
)metal";
        const std::string body = R"metal(
            constexpr uint bins = 256, simd_width = 32;
            const uint row = threadgroup_position_in_grid.y;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint tid = sg * simd_width + lane;
            const uint first = uint(params[0]);
            const uint tail = uint(params[1]);
            const uint topk = uint(params[3]);
            const uint size = first + tail;
            const size_t row_base = size_t(row) * first;
            const size_t tail_base = size_t(row) * tail;
            const auto read = [&](uint column) {
                if constexpr (HAS_TAIL) {
                    if (column >= first) return split_ranks[tail_base + column - first];
                }
                return ranks[row_base + column];
            };
            const auto rank = [](ushort key) -> uint { return uint(key); };
            const auto dst = ids + size_t(row) * topk;
            const auto valid = [](ushort key) {
                // Include +inf and exclude -inf and both signs of NaN.
                return key >= 0x007fu && key < 0xff80u;
            };
            const auto emit = [&](uint column, ushort key, uint slot) {
                DSV41_EMIT_ID();
            };
            const auto emit_packed = [&](uint column, bool is_valid, uint slot) {
                DSV41_EMIT_PACKED(column, is_valid);
            };
            if (size == topk) {
                for (uint column = tid; column < size; column += TG) {
                    emit(column, read(column), column);
                }
                return;
            }
            if constexpr (VEC4) {
                constexpr uint hi_bins = REFINE_BIN ? 512u : 256u;
                static_assert(TG == 256u && TG / simd_width == 8u && (hi_bins % simd_width) == 0u);
                constexpr uint copies = 4u;
                constexpr uint capture_capacity = CAPTURE ? 4096u : 1u;
                constexpr uint max_capture_size = (1u << 22) - 1u;
                // Pass 0 uses [0..copies*hi_bins) (<=2048 uints = 8 KiB) while capture is inactive.
                // Pass 1 uses [0..copies*256) (1024 uints = 4 KiB) for lo-bin histogram and
                // [1024..5120) (16 KiB) for single-u32 captured items: 20.00 KiB total TG SRAM.
                constexpr uint lo_hist_words = copies * 256u;
                constexpr uint scratch_words = CAPTURE ? (lo_hist_words + capture_capacity) : (copies * hi_bins);
                threadgroup uint scratch[scratch_words];
                threadgroup uint cutoff_bin_tg, remaining, high_count;
                threadgroup uint by_group[TG / simd_width];
                threadgroup atomic_uint captured_count;
                static_assert(sizeof(scratch) + sizeof(by_group) +
                              sizeof(captured_count) + 3u * sizeof(uint) <= 32768u);
                threadgroup uint* const captured = CAPTURE ? (scratch + lo_hist_words) : scratch;
                const auto hist_ptr = [&](uint bank, uint bin, uint stride) -> threadgroup atomic_uint* {
                    return reinterpret_cast<threadgroup atomic_uint*>(&scratch[bank * stride + bin]);
                };
                const auto reserve = [&](uint count) {
                    const uint before = simd_prefix_exclusive_sum(count);
                    const uint total = simd_sum(count);
                    uint offset = 0;
                    if (lane == 0u) {
                        offset = atomic_fetch_add_explicit(&captured_count, total, memory_order_relaxed);
                    }
                    return simd_broadcast_first(offset) + before;
                };
                const auto hi_bin = [](uint key) -> uint {
                    if constexpr (REFINE_BIN) {
                        return dsv41_rank16_hi_bin(key);
                    } else {
                        return key >> 8u;
                    }
                };
                uint cutoff_hi = 0u, chi_base = 0u, rem_mask = 0xFFu, chi_end = 0xFFFFu;
                uint lo_bins = 256u, cutoff_lo = 0u, cutoff = 0u, need = topk;
                uint candidates = capture_capacity + 1u;
                const auto pack_cand = [&](uint col, uint key) -> uint {
                    const uint code = key < chi_base ? 0u : (key - chi_base + 1u);
                    return (col << 10) | (code << 1) | uint(valid(ushort(key)));
                };
                const uint vec_count = first >> 2;
                const device packed_ushort4* ranks4 = reinterpret_cast<const device packed_ushort4*>(ranks + row_base);
                for (int pass = 0; pass < 2; ++pass) {
                    const uint active_bins = (pass == 0) ? hi_bins : lo_bins;
                    const uint hist_stride = (pass == 0) ? hi_bins : 256u;
                    for (uint b = tid; b < active_bins; b += TG) {
                        for (uint bank = 0; bank < copies; ++bank) {
                            atomic_store_explicit(hist_ptr(bank, b, hist_stride), 0u, memory_order_relaxed);
                        }
                    }
                    if constexpr (CAPTURE) {
                        if (pass == 0 && tid == 0u) {
                            atomic_store_explicit(&captured_count, 0u, memory_order_relaxed);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const bool do_capture = CAPTURE && (pass == 1) && (candidates <= capture_capacity) &&
                                            (size <= max_capture_size);
                    for (uint base = 0; base < vec_count; base += TG) {
                        const uint vidx = base + tid;
                        const bool in_bounds = vidx < vec_count;
                        const ushort4 v = in_bounds ? ushort4(ranks4[vidx]) : ushort4(0);
                        if (pass == 0) {
                            const uint4 bv = REFINE_BIN ? dsv41_rank16_hi_bin4(uint4(v)) : (uint4(v) >> 8u);
                            const uint b0 = bv.x, b1 = bv.y, b2 = bv.z, b3 = bv.w;
                            const uint same_bin = (in_bounds && b0 == b1 && b0 == b2 && b0 == b3) ? b0 : hi_bins;
                            const bool uniform = simd_all(simd_broadcast_first(same_bin) == same_bin) && same_bin < hi_bins;
                            if (uniform) {
                                if (lane == 0u) {
                                    atomic_fetch_add_explicit(hist_ptr(sg % copies, same_bin, hi_bins),
                                                              4u * simd_width, memory_order_relaxed);
                                }
                            } else if (in_bounds) {
                                if (same_bin < hi_bins) {
                                    atomic_fetch_add_explicit(hist_ptr(sg % copies, same_bin, hi_bins), 4u, memory_order_relaxed);
                                } else {
                                    atomic_fetch_add_explicit(hist_ptr(sg % copies, b0, hi_bins), 1u, memory_order_relaxed);
                                    atomic_fetch_add_explicit(hist_ptr(sg % copies, b1, hi_bins), 1u, memory_order_relaxed);
                                    atomic_fetch_add_explicit(hist_ptr(sg % copies, b2, hi_bins), 1u, memory_order_relaxed);
                                    atomic_fetch_add_explicit(hist_ptr(sg % copies, b3, hi_bins), 1u, memory_order_relaxed);
                                }
                            }
                        } else if (do_capture) {
                            const uint4 kv = uint4(v);
                            const bool4 take = in_bounds ? (kv <= chi_end) : bool4(false);
                            if (!simd_any(any(take))) continue;
                            uint slot = reserve(uint(take.x) + uint(take.y) + uint(take.z) + uint(take.w));
                            const uint col = vidx << 2;
                            if (take.x) captured[slot++] = pack_cand(col, kv.x);
                            if (take.y) captured[slot++] = pack_cand(col + 1u, kv.y);
                            if (take.z) captured[slot++] = pack_cand(col + 2u, kv.z);
                            if (take.w) captured[slot] = pack_cand(col + 3u, kv.w);
                            const uint4 diff = kv - chi_base;
                            if (take.x && diff.x <= rem_mask) atomic_fetch_add_explicit(hist_ptr(sg % copies, diff.x, 256u), 1u, memory_order_relaxed);
                            if (take.y && diff.y <= rem_mask) atomic_fetch_add_explicit(hist_ptr(sg % copies, diff.y, 256u), 1u, memory_order_relaxed);
                            if (take.z && diff.z <= rem_mask) atomic_fetch_add_explicit(hist_ptr(sg % copies, diff.z, 256u), 1u, memory_order_relaxed);
                            if (take.w && diff.w <= rem_mask) atomic_fetch_add_explicit(hist_ptr(sg % copies, diff.w, 256u), 1u, memory_order_relaxed);
                        } else {
                            const uint4 diff = uint4(v) - chi_base;
                            const bool4 in_bin = in_bounds ? (diff <= rem_mask) : bool4(false);
                            if (!simd_any(any(in_bin))) continue;
                            const uint same_lo = (in_bounds && all(in_bin) && diff.x == diff.y &&
                                                  diff.x == diff.z && diff.x == diff.w) ? diff.x : 256u;
                            const bool uniform = simd_all(simd_broadcast_first(same_lo) == same_lo) && same_lo < 256u;
                            if (uniform) {
                                if (lane == 0u) {
                                    atomic_fetch_add_explicit(hist_ptr(sg % copies, same_lo, 256u),
                                                              4u * simd_width, memory_order_relaxed);
                                }
                            } else if (same_lo < 256u) {
                                atomic_fetch_add_explicit(hist_ptr(sg % copies, same_lo, 256u), 4u, memory_order_relaxed);
                            } else {
                                if (in_bin.x) atomic_fetch_add_explicit(hist_ptr(sg % copies, diff.x, 256u), 1u, memory_order_relaxed);
                                if (in_bin.y) atomic_fetch_add_explicit(hist_ptr(sg % copies, diff.y, 256u), 1u, memory_order_relaxed);
                                if (in_bin.z) atomic_fetch_add_explicit(hist_ptr(sg % copies, diff.z, 256u), 1u, memory_order_relaxed);
                                if (in_bin.w) atomic_fetch_add_explicit(hist_ptr(sg % copies, diff.w, 256u), 1u, memory_order_relaxed);
                            }
                        }
                    }
                    if constexpr (HAS_TAIL) {
                        for (uint base = first; base < size; base += TG) {
                            const uint pos = base + tid;
                            const bool in_tail = pos < size;
                            const uint key = in_tail ? rank(split_ranks[tail_base + pos - first]) : 0u;
                            if (pass == 0) {
                                if (in_tail) {
                                    atomic_fetch_add_explicit(hist_ptr(sg % copies, hi_bin(key), hi_bins), 1u,
                                                              memory_order_relaxed);
                                }
                            } else {
                                if (do_capture) {
                                    const bool take = in_tail && key <= chi_end;
                                    if (simd_any(take)) {
                                        const uint slot = reserve(uint(take));
                                        if (take) captured[slot] = pack_cand(pos, key);
                                    }
                                }
                                if (in_tail && (key - chi_base) <= rem_mask) {
                                    atomic_fetch_add_explicit(hist_ptr(sg % copies, key - chi_base, 256u), 1u,
                                                              memory_order_relaxed);
                                }
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0u) {
                        if (pass == 0) {
                            constexpr uint hi_per_lane = hi_bins / simd_width;
                            uint total = 0;
                            for (uint j = 0; j < hi_per_lane; ++j) {
                                for (uint bank = 0; bank < copies; ++bank) {
                                    total += atomic_load_explicit(hist_ptr(bank, lane * hi_per_lane + j, hi_bins),
                                                                  memory_order_relaxed);
                                }
                            }
                            uint before = simd_prefix_exclusive_sum(total);
                            if (before < need && need <= before + total) {
                                for (uint j = 0; j < hi_per_lane; ++j) {
                                    uint bin_count = 0;
                                    for (uint bank = 0; bank < copies; ++bank) {
                                        bin_count += atomic_load_explicit(hist_ptr(bank, lane * hi_per_lane + j, hi_bins),
                                                                          memory_order_relaxed);
                                    }
                                    if (need <= before + bin_count) {
                                        cutoff_bin_tg = lane * hi_per_lane + j;
                                        remaining = need - before;
                                        if constexpr (CAPTURE) {
                                            high_count = before + bin_count;
                                        }
                                        break;
                                    }
                                    before += bin_count;
                                }
                            }
                        } else if (lo_bins <= simd_width) {
                            uint bin_count = 0;
                            if (lane < lo_bins) {
                                for (uint bank = 0; bank < copies; ++bank) {
                                    bin_count += atomic_load_explicit(hist_ptr(bank, lane, 256u), memory_order_relaxed);
                                }
                            }
                            const uint before = simd_prefix_exclusive_sum(bin_count);
                            if (lane < lo_bins && before < need && need <= before + bin_count) {
                                cutoff_bin_tg = lane;
                                remaining = need - before;
                            }
                        } else {
                            constexpr uint lo_per_lane = 256u / simd_width;
                            uint total = 0;
                            for (uint j = 0; j < lo_per_lane; ++j) {
                                for (uint bank = 0; bank < copies; ++bank) {
                                    total += atomic_load_explicit(hist_ptr(bank, lane * lo_per_lane + j, 256u),
                                                                  memory_order_relaxed);
                                }
                            }
                            uint before = simd_prefix_exclusive_sum(total);
                            if (before < need && need <= before + total) {
                                for (uint j = 0; j < lo_per_lane; ++j) {
                                    uint bin_count = 0;
                                    for (uint bank = 0; bank < copies; ++bank) {
                                        bin_count += atomic_load_explicit(hist_ptr(bank, lane * lo_per_lane + j, 256u),
                                                                          memory_order_relaxed);
                                    }
                                    if (need <= before + bin_count) {
                                        cutoff_bin_tg = lane * lo_per_lane + j;
                                        remaining = need - before;
                                        break;
                                    }
                                    before += bin_count;
                                }
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (pass == 0) {
                        cutoff_hi = cutoff_bin_tg;
                        need = remaining;
                        if constexpr (CAPTURE) {
                            candidates = high_count;
                        }
                        if constexpr (REFINE_BIN) {
                            dsv41_rank16_bin_range(cutoff_hi, chi_base, rem_mask);
                        } else {
                            chi_base = cutoff_hi << 8u;
                            rem_mask = 0xFFu;
                        }
                        chi_end = chi_base + rem_mask;
                        lo_bins = rem_mask + 1u;
                    } else {
                        cutoff_lo = cutoff_bin_tg;
                        cutoff = chi_base + cutoff_lo;
                        need = remaining;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                const auto exclusive = [&](uint value) -> uint {
                    const uint local = simd_prefix_exclusive_sum(value);
                    if (lane == simd_width - 1u) by_group[sg] = local + value;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0u) {
                        const uint count = lane < TG / simd_width ? by_group[lane] : 0u;
                        const uint before = simd_prefix_exclusive_sum(count);
                        if (lane < TG / simd_width) by_group[lane] = before;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const uint result = by_group[sg] + local;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    return result;
                };

                if constexpr (CAPTURE) {
                    if (candidates <= capture_capacity && size <= max_capture_size) {
                        // Sort columns once. The column prefix then breaks ties at the cutoff.
                        const uint padded = candidates <= 1u ? 1u : (1u << (32u - clz(candidates - 1u)));
                        for (uint i = tid + candidates; i < padded; i += TG) {
                            captured[i] = ~0u;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        for (uint width = 2; width <= padded; width <<= 1) {
                            for (uint gap = width >> 1; gap != 0; gap >>= 1) {
                                for (uint pair = tid; pair < padded / 2u; pair += TG) {
                                    const uint left = 2u * pair - (pair & (gap - 1u));
                                    const uint right = left + gap;
                                    const uint a = captured[left], b = captured[right];
                                    if ((a > b) == ((left & width) == 0u)) {
                                        captured[left] = b;
                                        captured[right] = a;
                                    }
                                }
                                threadgroup_barrier(mem_flags::mem_threadgroup);
                            }
                        }
                        // Pack both counts in one scan. Each sum fits in 16 bits.
                        const uint span = (candidates + TG - 1u) / TG;
                        const uint begin = min(tid * span, candidates);
                        const uint end = min(begin + span, candidates);
                        uint counts = 0;
                        for (uint i = begin; i < end; ++i) {
                            const uint code = (captured[i] >> 1) & 0x1ffu;
                            counts += uint(code <= cutoff_lo) + (uint(code == cutoff_lo + 1u) << 16);
                        }
                        const uint prefix = exclusive(counts);
                        uint equal = prefix >> 16;
                        uint slot = (prefix & 0xffffu) + min(need, equal);
                        for (uint i = begin; i < end; ++i) {
                            const uint packed = captured[i];
                            const uint code = (packed >> 1) & 0x1ffu;
                            if (code <= cutoff_lo || (code == cutoff_lo + 1u && equal++ < need)) {
                                emit_packed(packed >> 10, (packed & 1u) != 0u, slot++);
                            }
                        }
                        return;
                    }
                }

                constexpr uint num_sg = TG / simd_width;
                const uint vec_span = (vec_count + num_sg - 1u) / num_sg;
                const uint v_begin = min(sg * vec_span, vec_count);
                const uint v_end = min(v_begin + vec_span, vec_count);
                uint better_count = 0, equal_count = 0;
                for (uint base = v_begin; base < v_end; base += simd_width) {
                    const uint vidx = base + lane;
                    if (vidx < v_end) {
                        const ushort4 v = ushort4(ranks4[vidx]);
                        better_count += uint(uint(v.x) < cutoff) + uint(uint(v.y) < cutoff) +
                                        uint(uint(v.z) < cutoff) + uint(uint(v.w) < cutoff);
                        equal_count += uint(uint(v.x) == cutoff) + uint(uint(v.y) == cutoff) +
                                       uint(uint(v.z) == cutoff) + uint(uint(v.w) == cutoff);
                    }
                }
                if constexpr (HAS_TAIL) {
                    if (sg == num_sg - 1u) {
                        for (uint base = first; base < size; base += simd_width) {
                            const uint pos = base + lane;
                            if (pos < size) {
                                const uint key = rank(split_ranks[tail_base + pos - first]);
                                better_count += uint(key < cutoff);
                                equal_count += uint(key == cutoff);
                            }
                        }
                    }
                }
                const uint equal_total = simd_sum(equal_count);
                const uint better_total = simd_sum(better_count);
                const uint equal_before = simd_broadcast_first(exclusive(lane == 0u ? equal_total : 0u));
                const uint better_before = simd_broadcast_first(exclusive(lane == 0u ? better_total : 0u));
                uint remaining_equal = need - min(need, equal_before);
                uint slot = better_before + min(need, equal_before);

                if constexpr (REFINE_BIN) {
                    for (uint base = v_begin; base < v_end; base += simd_width) {
                        const uint vidx = base + lane;
                        const uint4 s = vidx < v_end ? uint4(ushort4(ranks4[vidx])) : uint4(0x10000u);
                        const uint bt_cnt = uint(s.x < cutoff) + uint(s.y < cutoff) +
                                            uint(s.z < cutoff) + uint(s.w < cutoff);
                        const uint eq_cnt = uint(s.x == cutoff) + uint(s.y == cutoff) +
                                            uint(s.z == cutoff) + uint(s.w == cutoff);
                        if (!simd_any(bt_cnt != 0u || (eq_cnt != 0u && remaining_equal != 0u))) continue;
                        uint eq_take = 0u;
                        if (remaining_equal != 0u && simd_any(eq_cnt != 0u)) {
                            const uint eq_before = simd_prefix_exclusive_sum(eq_cnt);
                            eq_take = min(eq_cnt, remaining_equal - min(remaining_equal, eq_before));
                            remaining_equal -= min(remaining_equal, simd_sum(eq_cnt));
                        }
                        const uint my_take = bt_cnt + eq_take;
                        uint my_slot = slot + simd_prefix_exclusive_sum(my_take);
                        slot += simd_sum(my_take);
                        if (my_take != 0u) {
                            const uint col = vidx << 2;
                            if (s.x < cutoff || (s.x == cutoff && eq_take != 0u)) {
                                if (s.x == cutoff) --eq_take;
                                emit(col, ushort(s.x), my_slot++);
                            }
                            if (s.y < cutoff || (s.y == cutoff && eq_take != 0u)) {
                                if (s.y == cutoff) --eq_take;
                                emit(col + 1u, ushort(s.y), my_slot++);
                            }
                            if (s.z < cutoff || (s.z == cutoff && eq_take != 0u)) {
                                if (s.z == cutoff) --eq_take;
                                emit(col + 2u, ushort(s.z), my_slot++);
                            }
                            if (s.w < cutoff || (s.w == cutoff && eq_take != 0u)) {
                                if (s.w == cutoff) --eq_take;
                                emit(col + 3u, ushort(s.w), my_slot++);
                            }
                        }
                    }
                    if constexpr (HAS_TAIL) {
                        if (sg == num_sg - 1u) {
                            for (uint base = first; base < size; base += simd_width) {
                                const uint pos = base + lane;
                                const ushort key = pos < size ? split_ranks[tail_base + pos - first] : ushort(0);
                                const uint score = pos < size ? rank(key) : 0x10000u;
                                const bool equal = score == cutoff && remaining_equal != 0u;
                                const bool better = score < cutoff;
                                if (!simd_any(equal || better)) continue;
                                bool take = better;
                                if (simd_any(equal)) {
                                    const uint before = simd_prefix_exclusive_sum(uint(equal));
                                    take = take || (equal && before < remaining_equal);
                                    remaining_equal -= min(remaining_equal, simd_broadcast(before + uint(equal), 31));
                                }
                                const uint before = simd_prefix_exclusive_sum(uint(take));
                                if (take) emit(pos, key, slot + before);
                                slot += simd_broadcast(before + uint(take), 31);
                            }
                        }
                    }
                } else {
                    const uint begin = v_begin << 2;
                    const uint end = (sg == num_sg - 1u) ? size : (v_end << 2);
                    for (uint base = begin; base < end; base += simd_width) {
                        const uint pos = base + lane;
                        const ushort key = pos < end ? read(pos) : ushort(0);
                        const uint score = pos < end ? rank(key) : 0x10000u;
                        const bool equal = score == cutoff && remaining_equal != 0u;
                        const bool better = score < cutoff;
                        if (!simd_any(equal || better)) continue;
                        bool take = better;
                        if (simd_any(equal)) {
                            const uint before = simd_prefix_exclusive_sum(uint(equal));
                            take = take || (equal && before < remaining_equal);
                            remaining_equal -= min(remaining_equal, simd_broadcast(before + uint(equal), 31));
                        }
                        const uint before = simd_prefix_exclusive_sum(uint(take));
                        if (take) emit(pos, key, slot + before);
                        slot += simd_broadcast(before + uint(take), 31);
                    }
                }
            } else {
        )metal";
        const std::string header = lut_header + std::string(kPrefillRank16BinMetalHeader) + (mask ? R"metal(
#define DSV41_EMIT_ID() do { \
    dst[slot] = int(column); \
    if (valid(key)) { \
        auto word = bits + size_t(row) * uint(params[2]) + (column >> 5); \
        atomic_fetch_or_explicit((device atomic_uint*)word, 1u << (column & 31u), memory_order_relaxed); \
    } \
} while (false)
#define DSV41_EMIT_PACKED(COL, IS_VALID) do { \
    const uint _col = (COL); \
    dst[slot] = int(_col); \
    if (IS_VALID) { \
        auto word = bits + size_t(row) * uint(params[2]) + (_col >> 5); \
        atomic_fetch_or_explicit((device atomic_uint*)word, 1u << (_col & 31u), memory_order_relaxed); \
    } \
} while (false)
)metal" : R"metal(
#define DSV41_EMIT_ID() dst[slot] = valid(key) ? int(column) : -1
#define DSV41_EMIT_PACKED(COL, IS_VALID) dst[slot] = (IS_VALID) ? int(COL) : -1
)metal");
        return vf::metal_kernel(mask ? "vf_dsv41_indexer_block_ranks" : "vf_dsv41_indexer_rank_slots",
            {"ranks", "split_ranks", "params"}, mask ? std::vector<std::string>{"ids", "bits"}
                                                   : std::vector<std::string>{"ids"},
            body + kIndexerHistogramSelection + "\n            }\n", header);
    };
    static const auto tokens = build(false);
    static const auto blocks = build(true);
    const int rows = ranks.shape(0);
    const int tail = split_ranks ? split_ranks->shape(1) : 0;
    const int size = ranks.shape(1) + tail;
    const int words = (size + 31) / 32;
    assert(k <= size);
    if (k <= 0) {
        return block_mask ? std::vector<Array>{mx::full({rows, 1}, -1, mx::int32),
                                               mx::zeros({rows, words}, mx::uint32)}
                          : std::vector<Array>{mx::full({rows, 1}, -1, mx::int32)};
    }
    auto shapes = std::vector<mx::Shape>{{rows, k}};
    auto types = std::vector<mx::Dtype>{mx::int32};
    if (block_mask) {
        shapes.push_back({rows, words});
        types.push_back(mx::uint32);
    }
    const bool vec4 = indexer_topk_vec4_enabled() && (ranks.shape(1) & 3) == 0;
    const bool refine_bin = vec4 && indexer_rank_topk_refine_enabled();
    // VESPERFORGE_DSV41_INDEXER_TOPK_CAPTURE=0 selects the four-pass vector kernel.
    const auto* capture = std::getenv("VESPERFORGE_DSV41_INDEXER_TOPK_CAPTURE");
    const int capture_min_size = refine_bin ? std::max(32 * 1024, 32 * k) : (128 * 1024);
    const bool capture_enabled = vec4 && size >= capture_min_size &&
                                 !(capture && std::string_view(capture) == "0");
    return (block_mask ? blocks : tokens)(
        {ranks, split_ranks ? *split_ranks : ranks, Array({ranks.shape(1), tail, words, k}, {4}, mx::int32)},
        shapes, types,
        {indexer_select_threads, rows, 1}, {indexer_select_threads, 1, 1},
        {{"TG", indexer_select_threads}, {"HAS_TAIL", tail != 0}, {"COALESCED_OUTPUT", true}, {"VEC4", vec4},
         {"CAPTURE", capture_enabled}, {"REFINE_BIN", refine_bin}},
        block_mask ? std::optional<float>{0.0f} : std::nullopt, false, {});
}

inline Array indexer_take_smallest(const Array& keys, int topk) {
    auto partition = mx::argpartition(keys, topk, -1);
    return mx::take_along_axis(keys, mx::slice(partition, {0, 0}, {keys.shape(0), topk}), -1);
}

// The first token ID of each group of shards, for keys that hold shard positions.
inline std::vector<int> indexer_group_first_ids(std::span<const Array> shards) {
    std::vector<int> ids;
    for (size_t first = 0, id = 0; first < shards.size(); ++first) {
        if (first % indexer_shards_per_dispatch == 0) ids.push_back(static_cast<int>(id));
        id += static_cast<size_t>(shards[first].shape(1));
    }
    return ids;
}

// Each histogram pass keeps the winning keys in source order. Merge in
// shard order so equal scores at the cutoff still keep the lowest global IDs.
inline Array select_ordered_indexer_shard_keys(std::span<const Array> shards, int topk) {
    const auto merge = [topk](std::span<const Array> group, int first_id) {
        auto local = indexer_local_shortlist(group, topk, first_id);
        return group.size() == 1 ? local : indexer_local_shortlist(std::span(&local, 1), topk, 0);
    };
    if (shards.size() <= indexer_shards_per_dispatch) return merge(shards, 0);

    const auto first_ids = indexer_group_first_ids(shards);
    std::vector<Array> winners;
    for (size_t first = 0; first < shards.size(); first += indexer_shards_per_dispatch) {
        const auto count = std::min<size_t>(indexer_shards_per_dispatch, shards.size() - first);
        winners.push_back(merge(shards.subspan(first, count), first_ids[first / indexer_shards_per_dispatch]));
    }
    return select_ordered_indexer_shard_keys(winners, topk);
}

// VESPERFORGE_DSV41_ORDERED_SHARD_MERGE=0 selects the argpartition shard merge for an A/B run.
inline bool indexer_ordered_shard_merge_enabled() {
    const auto* value = std::getenv("VESPERFORGE_DSV41_ORDERED_SHARD_MERGE");
    return !(value && std::string_view(value) == "0") && !stock_indexer_control();
}

// VESPERFORGE_DSV41_FUSED_RANKED_IDS=0 selects the three-dispatch ranked token ID path for an A/B run.
inline bool indexer_fused_ranked_ids_enabled() {
    const auto* value = std::getenv("VESPERFORGE_DSV41_FUSED_RANKED_IDS");
    return !(value && std::string_view(value) == "0") && !stock_indexer_control();
}

inline Array select_indexer_shard_keys(const std::vector<Array>& keys, int topk) {
    const auto shards = std::span(keys);
    if (indexer_ordered_shard_merge_enabled()) {
        return select_ordered_indexer_shard_keys(shards, topk);
    }
    Array selected(0);
    if (shards.size() <= indexer_shards_per_dispatch) {
        selected = indexer_take_smallest(indexer_local_shortlist(shards, topk, 0), topk);
    } else {
        // Limit kernel buffers without limiting context. Every group can discard
        // any key with at least topk smaller keys inside that group.
        const auto first_ids = indexer_group_first_ids(shards);
        std::vector<Array> winners;
        for (size_t first = 0; first < shards.size(); first += indexer_shards_per_dispatch) {
            const auto count = std::min<size_t>(indexer_shards_per_dispatch, shards.size() - first);
            auto shortlist = indexer_local_shortlist(shards.subspan(first, count), topk,
                                                     first_ids[first / indexer_shards_per_dispatch]);
            winners.push_back(count == 1 ? std::move(shortlist) : indexer_take_smallest(shortlist, topk));
        }
        selected = indexer_take_smallest(mx::concatenate(winners, 1), topk);
    }

    return selected;
}

inline Array indexer_ranked_token_ids(const Array& selected, int topk) {
    const int rows = selected.shape(0);
    if (rows == 0 || topk <= 0) {
        return mx::zeros({rows, std::max(topk, 0)}, mx::int32);
    }
    if (indexer_fused_ranked_ids_enabled() && topk <= 2048) {
        static constexpr auto kPtrHelpers = R"metal(
template <typename T>
inline void dsv41_bind_ptr(const device T* p, const device T* thread& dp, const constant T* thread& cp) {
    dp = p;
    cp = nullptr;
}
template <typename T>
inline void dsv41_bind_ptr(const constant T* p, const device T* thread& dp, const constant T* thread& cp) {
    dp = nullptr;
    cp = p;
}
)metal";
        static const auto fused = vf::metal_kernel(
            "vf_dsv41_indexer_ranked_token_ids_sram", {"keys", "params"}, {"out"}, R"metal(
            constexpr uint kMaxTopk = 2048u;
            constexpr uint kSimdWidth = 32u;
            static_assert(TG == 256u && TG / kSimdWidth == 8u);
            static_assert(kMaxTopk * sizeof(uint) + (TG / kSimdWidth) * sizeof(uint) <= 32768u);
            const uint row = threadgroup_position_in_grid.y;
            const uint rows = uint(params[0]);
            const uint topk = uint(params[1]);
            const uint pow2_n = uint(params[2]);
            if (row >= rows || topk == 0u) return;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint tid = sg * kSimdWidth + lane;
            threadgroup uint tg_packed[kMaxTopk];
            threadgroup uint sg_unsorted[TG / kSimdWidth];

            const device ulong* dev_ptr = nullptr;
            const constant ulong* const_ptr = nullptr;
            dsv41_bind_ptr(keys, dev_ptr, const_ptr);

            const auto load_row = [&](auto ptr) {
                const auto row_keys = ptr + size_t(row) * topk;
                for (uint i = tid; i < pow2_n; i += TG) {
                    if (i < topk) {
                        const ulong key = row_keys[i];
                        const uint ordered = ~uint(key >> 32);
                        const uint bits = (ordered & 0x80000000u) != 0u ? ordered ^ 0x80000000u : ~ordered;
                        // The stock FP32 test is score > -inf, so NaNs and -inf both fail.
                        const uint valid = uint((bits & 0x7fffffffu) < 0x7f800000u || bits == 0x7f800000u);
                        tg_packed[i] = (uint(key) << 1) | valid;
                    } else {
                        tg_packed[i] = 0xffffffffu;
                    }
                }
            };
            if (dev_ptr != nullptr) {
                load_row(dev_ptr);
            } else {
                load_row(const_ptr);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint local_unsorted = 0u;
            for (uint i = tid; i + 1u < topk; i += TG) {
                if (tg_packed[i] > tg_packed[i + 1u]) {
                    local_unsorted = 1u;
                    break;
                }
            }
            const uint sg_flag = uint(simd_any(local_unsorted != 0u));
            if (lane == 0u) {
                sg_unsorted[sg] = sg_flag;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            bool need_sort = false;
            for (uint s = 0u; s < TG / kSimdWidth; ++s) {
                if (sg_unsorted[s] != 0u) {
                    need_sort = true;
                    break;
                }
            }
            if (need_sort) {
                for (uint width = 2u; width <= pow2_n; width <<= 1) {
                    for (uint gap = width >> 1; gap != 0u; gap >>= 1) {
                        for (uint pair = tid; pair < (pow2_n >> 1); pair += TG) {
                            const uint left = 2u * pair - (pair & (gap - 1u));
                            const uint right = left + gap;
                            const uint a = tg_packed[left];
                            const uint b = tg_packed[right];
                            if ((a > b) == ((left & width) == 0u)) {
                                tg_packed[left] = b;
                                tg_packed[right] = a;
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }

            const auto row_out = out + size_t(row) * topk;
            for (uint i = tid; i < topk; i += TG) {
                const uint combined = tg_packed[i];
                row_out[i] = (combined & 1u) != 0u ? int(combined >> 1) : -1;
            }
        )metal", kPtrHelpers);
        const int pow2_n = static_cast<int>(std::bit_ceil(static_cast<unsigned>(topk)));
        const std::array<int32_t, 8> params{rows, topk, pow2_n, 0, 0, 0, 0, 0};
        auto contiguous_selected = mx::contiguous(selected);
        return fused({contiguous_selected, Array(params.data(), {8}, mx::int32)},
                     {{rows, topk}}, {mx::int32},
                     {indexer_select_threads, rows, 1}, {indexer_select_threads, 1, 1},
                     {{"TG", indexer_select_threads}}, std::nullopt, false, {})[0];
    }
    const int flat = rows * topk;
    const int grid = ((flat + indexer_select_threads - 1) / indexer_select_threads) * indexer_select_threads;
    static const auto pack = vf::metal_kernel("vf_dsv41_indexer_pack_slots", {"keys", "flat"}, {"out"}, R"metal(
        const uint i = thread_position_in_grid.x;
        if (i >= uint(flat)) return;
        const ulong key = keys[i];
        const uint ordered = ~uint(key >> 32);
        const uint bits = (ordered & 0x80000000u) != 0u ? ordered ^ 0x80000000u : ~ordered;
        // The stock FP32 test is score > -inf, so NaNs and -inf both fail.
        const uint valid = uint((bits & 0x7fffffffu) < 0x7f800000u || bits == 0x7f800000u);
        out[i] = (uint(key) << 1) | valid;
    )metal");
    auto sortable = pack({selected, Array(flat, mx::int32)}, {{rows, topk}}, {mx::uint32},
                         {grid, 1, 1}, {indexer_select_threads, 1, 1}, {}, std::nullopt, false, {})[0];
    auto ids_in_order = mx::sort(sortable, -1);
    static const auto finish = vf::metal_kernel("vf_dsv41_indexer_finish_slots", {"packed", "flat"}, {"out"}, R"metal(
        const uint i = thread_position_in_grid.x;
        if (i >= uint(flat)) return;
        const uint combined = packed[i];
        out[i] = (combined & 1u) != 0u ? int(combined >> 1) : -1;
    )metal");
    return finish({ids_in_order, Array(flat, mx::int32)}, {{rows, topk}}, {mx::int32},
                  {grid, 1, 1}, {indexer_select_threads, 1, 1}, {}, std::nullopt, false, {})[0];
}

inline Array select_indexer_shards(const std::vector<Array>& keys, int topk) {
    return indexer_ranked_token_ids(select_indexer_shard_keys(keys, topk), topk);
}

// VESPERFORGE_DSV41_INDEXER_BLOCK_MAX=0 selects the full score array for an A/B run.
inline bool indexer_block_max_enabled() {
    const auto* value = std::getenv("VESPERFORGE_DSV41_INDEXER_BLOCK_MAX");
    return !(value && std::string_view(value) == "0") && !stock_indexer_control();
}

struct IndexerBlockSelection {
    Array topk;
    Array mask;
    std::optional<Array> blocks;
};

inline constexpr int indexer_rank_tile_rows = 512;
inline constexpr size_t indexer_rank_tile_bytes = 100 * 1024 * 1024;
static_assert(std::has_single_bit(unsigned(indexer_rank_tile_rows)) &&
              std::has_single_bit(unsigned(indexer_nax_prefill_rows)) &&
              indexer_rank_tile_rows >= indexer_nax_prefill_rows);

template <bool StoreBlocks>
inline auto select_indexer_rank_tile(
    const Array& iq, const Array& iw, const Array& packed, const Array& mask,
    int start, int ratio, const Config& cfg, bool uses_cands, int shard_width) {
    const int visible = packed.shape(0);
    const int last_shard = visible % shard_width;
    // The legacy scorer splits K only for a short last shard. Treat it as a
    // second span of the same rank row so token IDs and ties keep their order.
    const int tail = last_shard <= 64 ? last_shard : 0;
    const auto score = [&](int offset, int width, bool split_k) {
        return indexer_score_nax_gpu<false, StoreBlocks, true>(
            iq, iw, packed, mask, offset, width, start, ratio, cfg.candidate_block_size,
            mask.shape(1), uses_cands, cfg.index_k_group_size, split_k, false);
    };
    const auto ranks = score(0, visible - tail, false);
    const auto split = tail ? score(visible - tail, tail, true) : std::vector<Array>{};
    auto tokens = select_indexer_ranks(ranks.back(), tail ? &split.back() : nullptr,
                                       std::min(cfg.index_topk, visible), false);
    if constexpr (StoreBlocks) {
        const int count = (visible + 7) / 8;
        auto blocks = select_indexer_ranks(ranks.front(), tail ? &split.front() : nullptr,
                                          std::min(cfg.candidate_topk_blocks, count), true);
        return IndexerBlockSelection{std::move(tokens[0]), std::move(blocks[1]), std::move(blocks[0])};
    } else {
        return std::move(tokens[0]);
    }
}

inline IndexerBlockSelection select_indexer_blocks(const Array& iq, const Array& iw,
                                                    const Array& packed, const Array& mask,
                                                    int start, int ratio, const Config& cfg,
                                                    bool keep_blocks, int shard_width = 0) {
    constexpr int block_size = 8;
    const int rows = iq.shape(0);
    const int visible = packed.shape(0);
    const int num_blocks = (visible + block_size - 1) / block_size;
    const int k_chunk = shard_width > 0 ? shard_width : indexer_shard_width(rows);
    const int k_blk = cfg.candidate_topk_blocks;
    std::vector<Array> block_keys;
    std::vector<Array> keys;
    for (int k0 = 0; k0 < visible; k0 += k_chunk) {
        const int kn = std::min(k_chunk, visible - k0);
        auto parts = indexer_score_nax_gpu<false, true>(
            iq, iw, packed, mask, k0, kn, start, ratio, block_size, 1, false,
            cfg.index_k_group_size, indexer_nax_split_k(rows, kn), k_chunk <= indexer_u32_key_width);
        block_keys.push_back(std::move(parts[0]));
        keys.push_back(std::move(parts[1]));
    }
    auto selected = select_ordered_indexer_shard_keys(block_keys, k_blk);
    const int words = (num_blocks + 31) / 32;
    constexpr int threads = 128;
    const int total = rows * k_blk;
    static const auto pack = vf::metal_kernel("vf_dsv41_indexer_block_mask",
        {"selected", "topk", "mask_words", "count"}, {"mask"}, R"metal(
        const uint i = thread_position_in_grid.x;
        if (i >= uint(count)) return;
        const ulong key = selected[i];
        // Block maxima start at -inf and max ignores NaNs. All keys below
        // the encoded -inf rank are valid, including the pinned +inf block.
        if (uint(key >> 32) < 0xff800000u) {
            const uint block = uint(key);
            const size_t word = size_t(i / uint(topk)) * uint(mask_words) + (block >> 5);
            atomic_fetch_or_explicit((device atomic_uint*)&mask[word],
                                     1u << (block & 31u), memory_order_relaxed);
        }
    )metal");
    auto packed_mask = pack({selected, Array(k_blk), Array(words), Array(total)}, {{rows, words}}, {mx::uint32},
                            {((total + threads - 1) / threads) * threads, 1, 1}, {threads, 1, 1},
                            {}, 0.0f, false, {})[0];
    std::optional<Array> blocks;
    if (keep_blocks) blocks = mx::sort(mx::astype(selected, mx::int32), -1);
    auto topk = indexer_ranked_token_ids(select_ordered_indexer_shard_keys(keys, cfg.index_topk), cfg.index_topk);
    return {std::move(topk), std::move(packed_mask), std::move(blocks)};
}

inline Array select_indexer_tile(const Array& iq, const Array& iw, const Array& packed, const Array& mask,
                                 int start, int ratio, const Config& cfg, bool uses_cands,
                                 const Array* pre_dequant_k, bool shard_prefill, int shard_width = 0) {
    const int rows = iq.shape(0);
    const int k_chunk = shard_width > 0 ? shard_width : indexer_shard_width(rows);
    const int selector_rows = shard_width > 0 ? indexer_long_query_tile : rows;
    if (shard_prefill && iq.dtype() == mx::bfloat16 &&
        use_sharded_indexer(selector_rows, packed.shape(0), cfg.index_topk)) {
        auto iq_flat = mx::reshape(mx::contiguous(iq), {rows * iq.shape(1), iq.shape(2)});
        auto parts = indexer_score_bf16_shards<false>(
            iq_flat, iw, packed, mask, rows, iq.shape(1), iq.shape(2), k_chunk,
            start, ratio, cfg.candidate_block_size, mask.shape(1), uses_cands, cfg.index_k_group_size, pre_dequant_k);
        auto result = select_indexer_shards(parts.keys, cfg.index_topk);
        if (!process_counters_paused) {
            auto& stats = indexer_shard_stats(uses_cands);
            stats.calls.fetch_add(1, std::memory_order_relaxed);
            stats.rows.fetch_add(static_cast<uint64_t>(rows), std::memory_order_relaxed);
        }
        return result;
    }
    auto [scores, keys] = indexer_score_and_keys_gpu(
        iq, iw, packed, mask, start, ratio, cfg.candidate_block_size, mask.shape(1), uses_cands,
        cfg.index_k_group_size, pre_dequant_k, shard_width);
    return select_topk_gpu(scores, keys, cfg.index_topk);
}

inline constexpr int indexer_cone_tiles = 8;
inline constexpr int indexer_cone_split_tiles = 2;

// Use a single 32x32x128 MPP matmul and 3 SIMD groups for multi-row compact cone scoring.
// VESPERFORGE_DSV41_CONE_M32=0 selects the 2-SG 16x32x16 cone kernel for an A/B run.
inline bool cone_m32_enabled() {
    const auto* value = std::getenv("VESPERFORGE_DSV41_CONE_M32");
    return !(value && std::string_view(value) == "0");
}

inline std::atomic<uint64_t> g_cone_m32_calls{0};

inline uint64_t cone_m32_calls() {
    return g_cone_m32_calls.load(std::memory_order_relaxed);
}

// Score the compact columns of each row's candidate blocks straight from the FP4 index cache.
// Column `c` holds token `blocks[row][c / 8] * 8 + c % 8`. Each simdgroup owns one row, its
// own key bank and its own head reduction buffer, so rows never share keys. The dots follow the
// MLX batched matmul order: one row splits K into two halves, more rows use serial K. Each key
// holds the score rank above the column. Dropped columns rank as -inf, and the columns of a
// negative block rank just after them.
template <bool Cohort = false, bool Rank16 = false>
inline Array indexer_cone_score_nax_gpu(const Array& iq, const Array& iw, const Array& index_k_packed,
                                        const Array& blocks, const Array& cand_mask, int start_pos,
                                        int ratio, int gs, std::span<const Array> slabs = {},
                                        std::span<const Array> lane_blocks = {}, std::span<const Array> masks = {},
                                        std::span<const int> starts = {}) {
    const int q_len = iq.shape(0);
    const int block_cols = blocks.shape(1);
    const int cols = block_cols * 8;
    assert(cols <= indexer_u32_key_width);
    if (q_len == 0 || cols == 0) {
        return mx::zeros({q_len, cols}, Rank16 ? mx::uint16 : mx::uint32);
    }
    const bool split_k = Cohort || q_len == 1;
    const bool use_m32 = !split_k && cone_m32_enabled();
    const int sgs = use_m32 ? 3 : 2;
    if (use_m32 && !process_counters_paused) {
        g_cone_m32_calls.fetch_add(1, std::memory_order_relaxed);
    }
    static const auto kernel = [] {
        std::vector<std::string> inputs{"iq", "iw", "params"};
        std::string source = "#pragma clang fp contract(off)\n";
        if constexpr (Cohort) {
            source += "const int cohort_row = int(threadgroup_position_in_grid.z);\n";
            add_indexer_cohort_bindings(inputs, source, "uchar", "index_k");
            add_indexer_cohort_bindings(inputs, source, "int", "blocks");
            add_indexer_cohort_bindings(inputs, source, "uint", "cand_mask");
        } else {
            inputs.insert(inputs.end(), {"index_k", "blocks", "cand_mask"});
            source += "constexpr int cohort_row = 0;\n";
        }
        source += R"metal(
        constexpr int tile = 32;
        constexpr int dim = 128;
        constexpr int half_dim = 64;
        constexpr int heads = 32;
        constexpr int bank_stride = dim + 8;
        constexpr int dot_stride = tile + 4;
        const int p = cohort_row * 6;
        const int q_len = params[p];
        const int q_start = params[p + 1];
        const int ratio = params[p + 2];
        const int packed_rows = params[p + 3];
        const int block_cols = params[p + 4];
        const int mask_words = params[p + 5];
        const int cols = block_cols * 8;
        const int sg = int(simdgroup_index_in_threadgroup);
        const int lane = int(thread_index_in_simdgroup);
        const int row = SPLIT_K ? int(threadgroup_position_in_grid.y)
                                : int(threadgroup_position_in_grid.y) * SGS + sg;
        const int span = SPLIT_K ? int(threadgroup_position_in_grid.x) * SGS + sg
                                 : int(threadgroup_position_in_grid.x);
        if (row >= q_len) return;
        const int query_row = cohort_row + row;
        const int comp_len = (q_start + row + 1) / ratio;

        // The E2M1 table of `dsv41_e2m1fn_to_f32` without a divergent constant memory read.
        const auto e2m1 = [](uint n) {
            const uint m = n & 7u;
            const uint mag = m < 2u ? m * 0x3F000000u : ((126u + (m >> 1)) << 23) | ((m & 1u) << 22);
            return as_type<float>(((n & 8u) << 28) | mag);
        };
        constexpr int reduce_rows = heads;
        threadgroup bfloat banks[SGS][tile * bank_stride];
        threadgroup bfloat head_terms[CONE_M32 ? 1 : SGS][CONE_M32 ? 1 : reduce_rows][CONE_M32 ? 1 : dot_stride];
        static_assert(sizeof(banks) + sizeof(head_terms) <= 32512);
        threadgroup bfloat* bank = banks[sg];

        using Extents = metal::dextents<int32_t, 2>;
        using Strides = metal::array<int32_t, 2>;
        using DeviceTile = metal::tensor<device bfloat, Extents, metal::tensor_inline>;
        using SharedTile = metal::tensor<threadgroup bfloat, Extents, metal::tensor_inline>;
        // 16 x 32 x 16 fragments as in the MLX NAX GEMM. Each lane keeps its query fragments.
        const int qid = lane >> 2;
        const int fm = (qid & 4) | ((lane >> 1) & 3);
        const int fn = ((qid & 2) | (lane & 1)) * 4;
        bfloat4 aq[(!SPLIT_K && !CONE_M32) ? 2 : 1][(!SPLIT_K && !CONE_M32) ? 8 : 1][(!SPLIT_K && !CONE_M32) ? 2 : 1];
        float cached_weights[(!SPLIT_K && !CONE_M32) ? 2 : 1][(!SPLIT_K && !CONE_M32) ? 2 : 1];
        if constexpr (!SPLIT_K && !CONE_M32) {
            for (int m = 0; m < 2; ++m) {
                for (int i = 0; i < 2; ++i) {
                    cached_weights[m][i] = float(iw[query_row * heads + m * 16 + fm + i * 8]);
                }
                for (int kk = 0; kk < 8; ++kk) {
                    for (int i = 0; i < 2; ++i) {
                        aq[m][kk][i] = bfloat4(*reinterpret_cast<const device packed_bfloat4*>(
                            iq + size_t(query_row) * heads * dim + (m * 16 + fm + i * 8) * dim + kk * 16 + fn));
                    }
                }
            }
        }

        for (int t = 0; t < TILES; ++t) {
            const int first = (span * TILES + t) * tile;
            if (first >= cols) break;
            const int col = first + lane;
            const int block = col < cols ? blocks[size_t(row) * block_cols + (col >> 3)] : -1;
            const int g = block >= 0 ? block * 8 + (col & 7) : comp_len;
            bool keep = block >= 0 && g < comp_len && g < packed_rows;
            if (keep) {
                keep = ((cand_mask[size_t(row) * mask_words + (block >> 5)] >> (block & 31)) & 1u) != 0u;
            }
            float sum = 0.0f;
            if (simd_any(keep)) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (int i = lane; i < tile * (dim / 8); i += 32) {
                    const int key = i / (dim / 8);
                    const int word = i % (dim / 8);
                    const int key_g = simd_shuffle(g, ushort(key));
                    const bool key_keep = simd_shuffle(int(keep), ushort(key)) != 0;
                    bfloat4 lo = bfloat4(0);
                    bfloat4 hi = bfloat4(0);
                    if (key_keep) {
                        const device uchar* k_row = index_k + size_t(key_g) * IDX_STRIDE;
                        const uint packed = as_type<uint>(uchar4(
                            *reinterpret_cast<const device packed_uchar4*>(k_row + word * 4)));
                        const float sc = dsv41_ue8m0_to_f32(k_row[dim / 2 + (word * 8) / GS]);
                        for (int j = 0; j < 4; ++j) {
                            const uint pk = (packed >> (8 * j)) & 0xFFu;
                            const bfloat even = bfloat(e2m1(pk & 0xFu) * sc);
                            const bfloat odd = bfloat(e2m1(pk >> 4) * sc);
                            if (j < 2) {
                                lo[2 * j] = even;
                                lo[2 * j + 1] = odd;
                            } else {
                                hi[2 * j - 4] = even;
                                hi[2 * j - 3] = odd;
                            }
                        }
                    }
                    auto* dst = reinterpret_cast<threadgroup bfloat4*>(bank + key * bank_stride + word * 8);
                    dst[0] = lo;
                    dst[1] = hi;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if constexpr (SPLIT_K) {
                    DeviceTile query((device bfloat*)iq + size_t(query_row) * heads * dim, Extents(dim, heads), Strides{1, dim});
                    SharedTile key_tile(bank, Extents(dim, tile), Strides{1, bank_stride});
                    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
                        heads, tile, half_dim, false, true, true,
                        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
                    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
                    auto a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
                    using Left = decltype(query.template slice<half_dim, heads>(0, 0));
                    using Right = decltype(key_tile.template slice<half_dim, tile>(0, 0));
                    auto lo = op.template get_destination_cooperative_tensor<Left, Right, float>();
                    auto hi = op.template get_destination_cooperative_tensor<Left, Right, float>();
                    for (uint16_t i = 0; i < lo.get_capacity(); ++i) {
                        lo[i] = 0.0f;
                        hi[i] = 0.0f;
                    }
                    a.load(query.template slice<half_dim, heads>(0, 0));
                    auto key_lo = key_tile.template slice<half_dim, tile>(0, 0);
                    op.run(a, key_lo, lo);
                    a.load(query.template slice<half_dim, heads>(half_dim, 0));
                    auto key_hi = key_tile.template slice<half_dim, tile>(half_dim, 0);
                    op.run(a, key_hi, hi);
                    auto dots = op.template get_destination_cooperative_tensor<Left, Right, bfloat>();
                    for (uint16_t i = 0; i < lo.get_capacity(); ++i) dots[i] = bfloat(lo[i] + hi[i]);
                    SharedTile target(&head_terms[sg][0][0], Extents(tile, heads), Strides{1, dot_stride});
                    dots.store(target);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    if (keep) {
                        for (int h = 0; h < heads; ++h) {
                            const float dot = float(head_terms[sg][h][lane]);
                            const float relu = dot > 0.0f ? dot : 0.0f;
                            sum += float(bfloat(relu * float(iw[query_row * heads + h])));
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                } else if constexpr (CONE_M32) {
                    DeviceTile query((device bfloat*)iq + size_t(query_row) * heads * dim, Extents(dim, heads), Strides{1, dim});
                    SharedTile key_tile(bank, Extents(dim, tile), Strides{1, bank_stride});
                    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
                        heads, tile, dim, false, true, true,
                        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
                    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
                    auto c = op.template get_destination_cooperative_tensor<
                        decltype(query.template slice<dim, heads>(0, 0)),
                        decltype(key_tile.template slice<dim, tile>(0, 0)), float>();
                    for (uint16_t e = 0; e < c.get_capacity(); ++e) c[e] = 0.0f;
                    auto qa = query.template slice<dim, heads>(0, 0);
                    auto kb = key_tile.template slice<dim, tile>(0, 0);
                    op.run(qa, kb, c);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (int m = 0; m < 2; ++m) {
                        for (int h0 = 0; h0 < 16; h0 += 8) {
                            const int i = h0 / 8;
                            const float weight = float(iw[query_row * heads + m * 16 + fm + h0]);
                            for (int tn = 0; tn < 2; ++tn) {
                                for (int j = 0; j < 4; ++j) {
                                    const int e = (m * 2 + tn) * 8 + i * 4 + j;
                                    const float dot = float(bfloat(c[e]));
                                    const float relu = dot > 0.0f ? dot : 0.0f;
                                    bank[fm * dot_stride + tn * 16 + fn + j] = bfloat(relu * weight);
                                }
                            }
                            simdgroup_barrier(mem_flags::mem_threadgroup);
                            if (keep) {
                                for (int h = 0; h < 8; ++h) sum += float(bank[h * dot_stride + lane]);
                            }
                            simdgroup_barrier(mem_flags::mem_threadgroup);
                        }
                    }
                } else {
                    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
                        16, 32, 16, false, true, true,
                        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
                    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
                    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
                    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
                    auto c0 = op.template get_destination_cooperative_tensor<
                        metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
                    auto c1 = op.template get_destination_cooperative_tensor<
                        metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
                    for (int e = 0; e < 16; ++e) {
                        c0[e] = 0.0f;
                        c1[e] = 0.0f;
                    }
                    for (int kk = 0; kk < 8; ++kk) {
                        for (int tn = 0; tn < 2; ++tn) {
                            for (int i = 0; i < 2; ++i) {
                                const bfloat4 b = *reinterpret_cast<threadgroup const bfloat4*>(
                                    bank + (tn * 16 + fm + i * 8) * bank_stride + kk * 16 + fn);
                                for (int j = 0; j < 4; ++j) ct_b[tn * 8 + i * 4 + j] = b[j];
                            }
                        }
                        for (int j = 0; j < 4; ++j) {
                            ct_a[j] = aq[0][kk][0][j];
                            ct_a[4 + j] = aq[0][kk][1][j];
                        }
                        op.run(ct_a, ct_b, c0);
                        for (int j = 0; j < 4; ++j) {
                            ct_a[j] = aq[1][kk][0][j];
                            ct_a[4 + j] = aq[1][kk][1][j];
                        }
                        op.run(ct_a, ct_b, c1);
                    }
                    // Round each head term to BF16 and add in head order with a single barrier.
                    for (int m = 0; m < 2; ++m) {
                        for (int i = 0; i < 2; ++i) {
                            for (int tn = 0; tn < 2; ++tn) {
                                for (int j = 0; j < 4; ++j) {
                                    const int e = tn * 8 + i * 4 + j;
                                    const float dot = float(bfloat(m == 0 ? c0[e] : c1[e]));
                                    const float relu = dot > 0.0f ? dot : 0.0f;
                                    head_terms[sg][m * 16 + fm + i * 8][tn * 16 + fn + j] =
                                        bfloat(relu * cached_weights[m][i]);
                                }
                            }
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    if (keep) {
                        for (int h = 0; h < heads; ++h) sum += float(head_terms[sg][h][lane]);
                    }
                }
            }
            if (col < cols) {
                const uint rank = keep ? dsv41_score_rank16(float(bfloat(sum)))
                                       : block >= 0 ? dsv41_score_rank16(-INFINITY) : 0xFF81u;
                if constexpr (RANK16) {
                    keys[size_t(query_row) * cols + col] = ushort(rank);
                } else {
                    keys[size_t(query_row) * cols + col] = (rank << 16) | uint(col);
                }
            }
        }
        )metal";
        return vf::metal_kernel(Cohort ? "vf_dsv41_indexer_cone_cohort_keys" : "vf_dsv41_indexer_cone_nax_keys",
            inputs, {"keys"}, source,
            std::string("#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n") +
                quant::kQuantMetalHeader);
    }();

    std::array<int32_t, Cohort ? 24 : 6> pvals{};
    std::vector<Array> inputs{mx::contiguous(iq), mx::contiguous(iw)};
    if constexpr (Cohort) {
        for (int i = 0; i < q_len; ++i) {
            const std::array<int32_t, 6> lane{1, starts[i], ratio, slabs[i].shape(0), block_cols, masks[i].shape(1)};
            std::copy(lane.begin(), lane.end(), pvals.begin() + i * lane.size());
        }
        inputs.emplace_back(pvals.data(), mx::Shape{int(pvals.size())}, mx::int32);
        append_indexer_cohort_inputs(inputs, slabs);
        append_indexer_cohort_inputs(inputs, lane_blocks);
        append_indexer_cohort_inputs(inputs, masks);
    } else {
        pvals = {q_len, start_pos, ratio, index_k_packed.shape(0), block_cols, cand_mask.shape(1)};
        inputs.emplace_back(pvals.data(), mx::Shape{6}, mx::int32);
        inputs.insert(inputs.end(), {index_k_packed, mx::contiguous(blocks), mx::contiguous(cand_mask)});
    }
    const int tiles = split_k ? indexer_cone_split_tiles : indexer_cone_tiles;
    const int spans = (cols + tiles * 32 - 1) / (tiles * 32);
    const uint32_t gx = split_k ? static_cast<uint32_t>((spans + sgs - 1) / sgs) * sgs * 32
                                : static_cast<uint32_t>(spans) * sgs * 32;
    const uint32_t gy = split_k ? static_cast<uint32_t>(q_len) : static_cast<uint32_t>((q_len + sgs - 1) / sgs);
    return kernel(inputs, {{q_len, cols}}, {Rank16 ? mx::uint16 : mx::uint32},
                  {gx, Cohort ? 1u : gy, Cohort ? uint32_t(q_len) : 1u}, {sgs * 32, 1, 1},
                  {{"SGS", sgs}, {"TILES", tiles}, {"GS", gs}, {"IDX_STRIDE", index_k_packed.shape(1)},
                   {"SPLIT_K", split_k}, {"RANK16", Rank16}, {"CONE_M32", use_m32}},
                  std::nullopt, false, {})[0];
}

// VESPERFORGE_DSV41_FUSED_CONE_SELECT=0 selects the stock shortlist, sort and finish path for an A/B run.
inline bool fused_cone_select_enabled() {
    const auto* value = std::getenv("VESPERFORGE_DSV41_FUSED_CONE_SELECT");
    return !(value && std::string_view(value) == "0");
}

// VESPERFORGE_DSV41_CONE_SELECT_RANK16=0 selects the baseline u32 three-pass cone score and select path.
inline bool cone_select_rank16_enabled() {
    const auto* value = std::getenv("VESPERFORGE_DSV41_CONE_SELECT_RANK16");
    return !(value && std::string_view(value) == "0");
}

inline std::atomic<uint64_t> g_fused_cone_select_calls{0};

inline uint64_t fused_cone_select_calls() {
    return g_fused_cone_select_calls.load(std::memory_order_relaxed);
}

// Select the top-k compact cone slots from u16 rank or u32 score keys in ascending column order and map
// each valid column directly to its global index `blocks[row, col >> 3] * 8 + (col & 7)`.
// Invalid scores (-inf, NaN, negative blocks) map to -1 in place.
template <bool Cohort = false>
inline Array select_cone_slots_fused_gpu(const Array& keys, const Array& blocks, int topk,
                                         std::span<const Array> lane_blocks = {}) {
    const int q_len = keys.shape(0);
    const int cols = keys.shape(1);
    const int block_cols = blocks.shape(1);
    const int k = std::min(topk, cols);
    if (q_len == 0 || k <= 0) {
        return mx::zeros({q_len, std::max(0, k)}, mx::int32);
    }
    assert(cols <= indexer_u32_key_width && cols == block_cols * 8);
    assert(keys.dtype() == mx::uint16 || keys.dtype() == mx::uint32);
    const bool device_ok = mx::default_device() == mx::Device::gpu && keys.size() >= 8 &&
                           (Cohort ? indexer_cohort_device_arrays(lane_blocks) : blocks.size() >= 8);
    if (!device_ok) {
        Array keys_u32 = keys;
        if (keys.dtype() == mx::uint16) {
            auto col_idx = mx::reshape(mx::arange(0, cols, mx::uint32), {1, cols});
            keys_u32 = mx::bitwise_or(mx::left_shift(mx::astype(keys, mx::uint32), Array(16u, mx::uint32)), col_idx);
        }
        Array blocks_2d = blocks;
        if constexpr (Cohort) {
            std::vector<Array> rows_b(lane_blocks.begin(), lane_blocks.end());
            blocks_2d = mx::concatenate(rows_b, 0);
        }
        auto sorted_keys = mx::sort(keys_u32, -1);
        auto top_keys = k < cols ? mx::slice(sorted_keys, {0, 0}, {q_len, k}) : sorted_keys;
        auto ranks = mx::right_shift(top_keys, Array(16u, mx::uint32));
        auto ordered = mx::bitwise_and(mx::bitwise_xor(ranks, Array(0xffffu, mx::uint32)), Array(0xffffu, mx::uint32));
        auto sign_set = mx::not_equal(mx::bitwise_and(ordered, Array(0x8000u, mx::uint32)), Array(0u, mx::uint32));
        auto bits = mx::where(
            sign_set,
            mx::bitwise_xor(ordered, Array(0x8000u, mx::uint32)),
            mx::bitwise_and(mx::bitwise_xor(ordered, Array(0xffffu, mx::uint32)), Array(0xffffu, mx::uint32)));
        auto mag = mx::bitwise_and(bits, Array(0x7fffu, mx::uint32));
        auto valid = mx::logical_or(mx::less(mag, Array(0x7f80u, mx::uint32)),
                                    mx::equal(bits, Array(0x7f80u, mx::uint32)));
        auto col_bits = mx::bitwise_and(top_keys, Array(0xffffu, mx::uint32));
        auto combined = mx::bitwise_or(mx::left_shift(col_bits, Array(1u, mx::uint32)),
                                       mx::astype(valid, mx::uint32));
        auto ordered_combined = mx::sort(combined, -1);
        auto col = mx::astype(mx::right_shift(ordered_combined, Array(1u, mx::uint32)), mx::int32);
        auto keep = mx::not_equal(mx::bitwise_and(ordered_combined, Array(1u, mx::uint32)), Array(0u, mx::uint32));
        auto blk_idx = mx::right_shift(col, Array(3, mx::int32));
        auto blk = mx::take_along_axis(blocks_2d, blk_idx, -1);
        auto global = mx::add(mx::multiply(blk, Array(8, mx::int32)), mx::bitwise_and(col, Array(7, mx::int32)));
        return mx::where(keep, global, Array(-1, mx::int32));
    }
    static const auto kernel = [] {
        std::vector<std::string> inputs{"keys", "params"};
        std::string source;
        if constexpr (Cohort) {
            source = "const uint cohort_row = threadgroup_position_in_grid.z;\n";
            add_indexer_cohort_bindings(inputs, source, "int", "blocks");
            source += "const uint row = cohort_row;\n"
                      "const uint q_len = uint(params[3]);\n"
                      "if (row >= q_len) return;\n"
                      "const device int* row_blocks = blocks;\n";
        } else {
            inputs.push_back("blocks");
            source = "const uint row = threadgroup_position_in_grid.z * uint(params[4]) + "
                     "threadgroup_position_in_grid.y;\n"
                     "const uint q_len = uint(params[3]);\n"
                     "if (row >= q_len) return;\n"
                     "const device int* row_blocks = blocks + size_t(row) * uint(params[1]);\n";
        }
        source += R"metal(
        constexpr uint TG = 1024u, bins = 256u, shards = 4u;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const uint cols = uint(params[0]);
        const uint topk = uint(params[2]);
        const auto* row_keys = keys + size_t(row) * cols;
        device int* dst = out + size_t(row) * topk;

        const auto is_valid = [](uint rank) -> bool {
            const uint ordered = ~rank & 0xffffu;
            const uint bits = (ordered & 0x8000u) != 0u ? (ordered ^ 0x8000u) : (~ordered & 0xffffu);
            return (bits & 0x7fffu) < 0x7f80u || bits == 0x7f80u;
        };

        if (cols <= topk) {
            for (uint col = tid; col < topk; col += TG) {
                if (col < cols) {
                    const uint rank = KEY_U32 ? (uint(row_keys[col]) >> 16) : uint(row_keys[col]);
                    dst[col] = is_valid(rank) ? (row_blocks[col >> 3] * 8 + int(col & 7u)) : -1;
                } else {
                    dst[col] = -1;
                }
            }
            return;
        }

        threadgroup atomic_uint histogram[shards * bins];
        threadgroup uint cutoff_tg, remaining_tg;
        threadgroup uint ties_before[32], hits_before[32];
        static_assert(sizeof(histogram) + sizeof(ties_before) + sizeof(hits_before) +
                      2u * sizeof(uint) <= 4360u);

        if constexpr (SINGLE_PASS) {
            // Each SIMD group owns 512 contiguous columns; each lane loads 4x4 ranks once into VGPRs.
            ushort4 r[4];
            bool valid_iter[4];
            const uint group_base = group * 512u;
            #pragma unroll
            for (uint iter = 0u; iter < 4u; ++iter) {
                const uint col0 = group_base + iter * 128u + lane * 4u;
                const bool in_b = col0 < cols;
                valid_iter[iter] = in_b;
                if (in_b) {
                    if constexpr (KEY_U32) {
                        const uint4 v = uint4(*reinterpret_cast<const device packed_uint4*>(row_keys + col0));
                        r[iter] = ushort4(v >> 16);
                    } else {
                        r[iter] = ushort4(*reinterpret_cast<const device packed_ushort4*>(row_keys + col0));
                    }
                } else {
                    r[iter] = ushort4(0xFFFFu);
                }
            }

            const uint shard_off = (group % shards) * bins;
            uint prefix = 0u, need = topk;
            for (int shift = 8; shift >= 0; shift -= 8) {
                atomic_store_explicit(&histogram[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (shift == 8) {
                    uint ff_cnt = 0u;
                    #pragma unroll
                    for (uint iter = 0u; iter < 4u; ++iter) {
                        const bool in_b = valid_iter[iter];
                        const uint4 b = uint4(r[iter]) >> 8;
                        const bool quad_same = in_b && (b.x == b.y) && (b.x == b.z) && (b.x == b.w);
                        if (simd_all(quad_same && (simd_broadcast_first(b.x) == b.x))) {
                            if (lane == 0u) {
                                atomic_fetch_add_explicit(&histogram[shard_off + b.x], 128u, memory_order_relaxed);
                            }
                        } else if (in_b) {
                            if (b.x == 255u) ++ff_cnt; else atomic_fetch_add_explicit(&histogram[shard_off + b.x], 1u, memory_order_relaxed);
                            if (b.y == 255u) ++ff_cnt; else atomic_fetch_add_explicit(&histogram[shard_off + b.y], 1u, memory_order_relaxed);
                            if (b.z == 255u) ++ff_cnt; else atomic_fetch_add_explicit(&histogram[shard_off + b.z], 1u, memory_order_relaxed);
                            if (b.w == 255u) ++ff_cnt; else atomic_fetch_add_explicit(&histogram[shard_off + b.w], 1u, memory_order_relaxed);
                        }
                    }
                    const uint sg_ff = simd_sum(ff_cnt);
                    if (lane == 0u && sg_ff != 0u) {
                        atomic_fetch_add_explicit(&histogram[shard_off + 255u], sg_ff, memory_order_relaxed);
                    }
                } else {
                    const uint cutoff_hi = prefix >> 8;
                    #pragma unroll
                    for (uint iter = 0u; iter < 4u; ++iter) {
                        if (valid_iter[iter]) {
                            const uint4 r4 = uint4(r[iter]);
                            if ((r4.x >> 8) == cutoff_hi) {
                                atomic_fetch_add_explicit(&histogram[shard_off + (r4.x & 255u)], 1u, memory_order_relaxed);
                            }
                            if ((r4.y >> 8) == cutoff_hi) {
                                atomic_fetch_add_explicit(&histogram[shard_off + (r4.y & 255u)], 1u, memory_order_relaxed);
                            }
                            if ((r4.z >> 8) == cutoff_hi) {
                                atomic_fetch_add_explicit(&histogram[shard_off + (r4.z & 255u)], 1u, memory_order_relaxed);
                            }
                            if ((r4.w >> 8) == cutoff_hi) {
                                atomic_fetch_add_explicit(&histogram[shard_off + (r4.w & 255u)], 1u, memory_order_relaxed);
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (group == 0u) {
                    uint values[8];
                    uint total = 0u;
                    for (uint j = 0u; j < 8u; ++j) {
                        const uint bin = lane * 8u + j;
                        uint count = 0u;
                        for (uint s = 0u; s < shards; ++s) {
                            count += atomic_load_explicit(&histogram[s * bins + bin], memory_order_relaxed);
                        }
                        values[j] = count;
                        total += count;
                    }
                    uint before = simd_prefix_exclusive_sum(total);
                    if (before < need && need <= before + total) {
                        for (uint j = 0u; j < 8u; ++j) {
                            if (need <= before + values[j]) {
                                cutoff_tg = prefix | ((lane * 8u + j) << uint(shift));
                                remaining_tg = need - before;
                                break;
                            }
                            before += values[j];
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                prefix = cutoff_tg;
                need = remaining_tg;
            }

            // Column order (group, iter, lane, j) is strictly ascending: break ties and emit from VGPRs.
            uchar hit_m[4], tie_m[4], val_m[4];
            uint lane_ties_total = 0u;
            #pragma unroll
            for (uint iter = 0u; iter < 4u; ++iter) {
                uchar hm = 0u, tm = 0u, vm = 0u;
                if (valid_iter[iter]) {
                    const uint4 r4 = uint4(r[iter]);
                    if (r4.x < prefix) hm |= 1u; else if (r4.x == prefix) tm |= 1u;
                    if (r4.y < prefix) hm |= 2u; else if (r4.y == prefix) tm |= 2u;
                    if (r4.z < prefix) hm |= 4u; else if (r4.z == prefix) tm |= 4u;
                    if (r4.w < prefix) hm |= 8u; else if (r4.w == prefix) tm |= 8u;
                    if (is_valid(r4.x)) vm |= 1u;
                    if (is_valid(r4.y)) vm |= 2u;
                    if (is_valid(r4.z)) vm |= 4u;
                    if (is_valid(r4.w)) vm |= 8u;
                }
                hit_m[iter] = hm;
                tie_m[iter] = tm;
                val_m[iter] = vm;
                lane_ties_total += popcount(uint(tm));
            }
            const uint sg_ties = simd_sum(lane_ties_total);
            if (lane == 0u) ties_before[group] = sg_ties;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (group == 0u) {
                ties_before[lane] = simd_prefix_exclusive_sum(ties_before[lane]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint tie_base = ties_before[group];
            uint lane_hits_total = 0u;
            #pragma unroll
            for (uint iter = 0u; iter < 4u; ++iter) {
                uint tm = uint(tie_m[iter]);
                const uint tc = popcount(tm);
                const uint tie_rank = tie_base + simd_prefix_exclusive_sum(tc);
                tie_base += simd_sum(tc);
                const uint take = min(tc, need - min(need, tie_rank));
                if (take == 0u) {
                    tm = 0u;
                } else {
                    uint drop = tc - take;
                    while (drop != 0u && tm != 0u) {
                        const uint bit = 31u - clz(tm);
                        tm ^= (1u << bit);
                        --drop;
                    }
                }
                const uint hm = uint(hit_m[iter]) | tm;
                hit_m[iter] = uchar(hm);
                lane_hits_total += popcount(hm);
            }
            const uint sg_hits = simd_sum(lane_hits_total);
            if (lane == 0u) hits_before[group] = sg_hits;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (group == 0u) {
                hits_before[lane] = simd_prefix_exclusive_sum(hits_before[lane]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint hit_base = hits_before[group];
            #pragma unroll
            for (uint iter = 0u; iter < 4u; ++iter) {
                uint hm = uint(hit_m[iter]);
                const uint vm = uint(val_m[iter]);
                const uint hc = popcount(hm);
                uint slot = hit_base + simd_prefix_exclusive_sum(hc);
                hit_base += simd_sum(hc);
                const uint col0 = group_base + iter * 128u + lane * 4u;
                while (hm != 0u) {
                    const uint j = ctz(hm);
                    const uint col = col0 + j;
                    dst[slot++] = ((vm >> j) & 1u) != 0u ? (row_blocks[col >> 3] * 8 + int(col & 7u)) : -1;
                    hm &= hm - 1u;
                }
            }
            return;
        }

        uint prefix = 0u, need = topk;
        for (int shift = 8; shift >= 0; shift -= 8) {
            atomic_store_explicit(&histogram[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint base = 0u; base < cols; base += TG) {
                const uint i = base + tid;
                uint bin = bins;
                if (i < cols) {
                    const uint rank = KEY_U32 ? (uint(row_keys[i]) >> 16) : uint(row_keys[i]);
                    if (shift == 8 || (rank >> 8) == (prefix >> 8)) {
                        bin = (rank >> uint(shift)) & 255u;
                    }
                }
                const uint first = simd_broadcast_first(bin);
                const bool uniform = simd_all(first == bin);
                if (bin < bins && (!uniform || lane == 0u)) {
                    const uint shard = group % shards;
                    atomic_fetch_add_explicit(&histogram[shard * bins + bin],
                                              uniform ? 32u : 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (group == 0u) {
                uint values[8];
                uint total = 0u;
                for (uint j = 0u; j < 8u; ++j) {
                    const uint bin = lane * 8u + j;
                    uint count = 0u;
                    for (uint s = 0u; s < shards; ++s) {
                        count += atomic_load_explicit(&histogram[s * bins + bin],
                                                      memory_order_relaxed);
                    }
                    values[j] = count;
                    total += count;
                }
                uint before = simd_prefix_exclusive_sum(total);
                if (before < need && need <= before + total) {
                    for (uint j = 0u; j < 8u; ++j) {
                        if (need <= before + values[j]) {
                            cutoff_tg = prefix | ((lane * 8u + j) << uint(shift));
                            remaining_tg = need - before;
                            break;
                        }
                        before += values[j];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            prefix = cutoff_tg;
            need = remaining_tg;
        }

        // Each thread owns a contiguous column range, so exclusive scans emit strictly ascending columns.
        const uint span = (cols + TG - 1u) / TG;
        const uint start = tid * span;
        const uint stop = min(start + span, cols);
        ulong hits = 0ul;
        ulong ties = 0ul;
        ulong valid_mask = 0ul;
        for (uint i = start; i < stop; ++i) {
            const uint rank = KEY_U32 ? (uint(row_keys[i]) >> 16) : uint(row_keys[i]);
            const ulong bit = 1ul << (i - start);
            if (rank < prefix) {
                hits |= bit;
                if (is_valid(rank)) valid_mask |= bit;
            } else if (rank == prefix) {
                ties |= bit;
                if (is_valid(rank)) valid_mask |= bit;
            }
        }
        const uint tie_count = popcount(uint(ties)) + popcount(uint(ties >> 32));
        uint tie_rank = simd_prefix_exclusive_sum(tie_count);
        if (lane == 31u) ties_before[group] = tie_rank + tie_count;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0u) {
            const uint before = simd_prefix_exclusive_sum(ties_before[lane]);
            ties_before[lane] = before;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tie_rank += ties_before[group];
        const uint take = min(tie_count, need - min(need, tie_rank));
        if (take == 0u) {
            ties = 0ul;
        } else {
            uint drop = tie_count - take;
            while (drop != 0u && ties != 0ul) {
                const uint hi = uint(ties >> 32);
                const uint bit = hi != 0u ? (63u - clz(hi)) : (31u - clz(uint(ties)));
                ties ^= (1ul << bit);
                --drop;
            }
        }
        hits |= ties;
        const uint hit_count = popcount(uint(hits)) + popcount(uint(hits >> 32));
        uint slot = simd_prefix_exclusive_sum(hit_count);
        if (lane == 31u) hits_before[group] = slot + hit_count;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0u) {
            const uint before = simd_prefix_exclusive_sum(hits_before[lane]);
            hits_before[lane] = before;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        slot += hits_before[group];
        while (hits != 0ul) {
            const uint lo = uint(hits);
            const uint bit = lo != 0u ? ctz(lo) : (32u + ctz(uint(hits >> 32)));
            const uint col = start + bit;
            const bool valid = ((valid_mask >> bit) & 1ul) != 0ul;
            dst[slot++] = valid ? (row_blocks[col >> 3] * 8 + int(col & 7u)) : -1;
            hits &= hits - 1ul;
        }
        )metal";
        return vf::metal_kernel(Cohort ? "vf_dsv41_indexer_cone_cohort_select" : "vf_dsv41_indexer_cone_select_fused",
                                inputs, {"out"}, source);
    }();

    if (!process_counters_paused) {
        g_fused_cone_select_calls.fetch_add(1, std::memory_order_relaxed);
    }
    const bool single_pass = cols <= 16384 && cone_select_rank16_enabled();
    const bool key_u32 = keys.dtype() == mx::uint32;
    const uint32_t grid_y = Cohort ? 1u : static_cast<uint32_t>(std::min(q_len, 32768));
    const uint32_t grid_z = Cohort ? static_cast<uint32_t>(q_len)
                                   : static_cast<uint32_t>((q_len + static_cast<int>(grid_y) - 1) /
                                                           static_cast<int>(grid_y));
    const std::array<int32_t, 8> pvals{cols, block_cols, k, q_len, static_cast<int32_t>(grid_y), 0, 0, 0};
    std::vector<Array> inputs{mx::contiguous(keys), Array(pvals.data(), {8}, mx::int32)};
    if constexpr (Cohort) append_indexer_cohort_inputs(inputs, lane_blocks);
    else inputs.push_back(mx::contiguous(blocks));
    return kernel(inputs, {{q_len, k}}, {mx::int32},
                  {1024u, grid_y, grid_z}, {1024u, 1u, 1u},
                  {{"SINGLE_PASS", single_pass}, {"KEY_U32", key_u32}}, std::nullopt, false, {})[0];
}

// The blocks are unique and sorted before expanding them, so the compact
// column order is the same as global row order, including tied scores.
// On a NAX GPU the fused scorer keeps 2 bytes per column (uint16 rank) and a single-pass
// register-resident histogram selects the top columns.
inline Array select_cone_index_gpu(const Array& iq, const Array& iw, const Array& packed,
                                   const Array& blocks, const Array& mask, int start_pos,
                                   int ratio, int gs, int topk) {
    constexpr int block_size = 8;
    const int q_len = iq.shape(0);
    const int heads = iq.shape(1);
    const int dim = iq.shape(2);
    const int rows = blocks.shape(1) * block_size;
    const int k = std::min(topk, rows);
    if (q_len == 0 || k <= 0) {
        return mx::zeros({q_len, std::max(0, k)}, mx::int32);
    }
    if (mx::default_device() == mx::Device::gpu &&
        indexer_nax_route(iq.dtype(), heads, dim, gs) && rows <= indexer_u32_key_width) {
        if (fused_cone_select_enabled()) {
            auto keys = cone_select_rank16_enabled()
                            ? indexer_cone_score_nax_gpu<false, true>(iq, iw, packed, blocks, mask, start_pos, ratio, gs)
                            : indexer_cone_score_nax_gpu<false, false>(iq, iw, packed, blocks, mask, start_pos, ratio, gs);
            return select_cone_slots_fused_gpu(keys, blocks, k);
        }
        auto keys = indexer_cone_score_nax_gpu(iq, iw, packed, blocks, mask, start_pos, ratio, gs);
        auto columns = mx::sort(indexer_local_shortlist(std::span(&keys, 1), k, 0, true), -1);
        const int flat = q_len * k;
        const int grid = ((flat + indexer_select_threads - 1) / indexer_select_threads) * indexer_select_threads;
        static const auto finish = vf::metal_kernel("vf_dsv41_indexer_cone_finish_slots",
            {"packed", "blocks", "params"}, {"out"}, R"metal(
            const uint i = thread_position_in_grid.x;
            if (i >= uint(params[0])) return;
            const uint combined = packed[i];
            const uint col = combined >> 1;
            const uint row = i / uint(params[1]);
            const int block = blocks[size_t(row) * uint(params[2]) + (col >> 3)];
            out[i] = (combined & 1u) != 0u ? block * 8 + int(col & 7u) : -1;
        )metal");
        const std::array<int32_t, 3> pvals{flat, k, blocks.shape(1)};
        return finish({columns, mx::contiguous(blocks), Array(pvals.data(), {3}, mx::int32)}, {{q_len, k}},
                      {mx::int32}, {grid, 1, 1}, {indexer_select_threads, 1, 1}, {}, std::nullopt, false, {})[0];
    }
    auto offsets = mx::arange(0, block_size, mx::int32);
    auto ids = mx::reshape(mx::add(mx::expand_dims(mx::multiply(blocks, Array(block_size)), -1),
                                    offsets), {q_len, rows});
    // Gather and dequantize only the selected 68-byte rows in a single pass.
    auto keys_bf16 = mx::reshape(dequant_index_k_bf16_gpu(packed, dim, gs, &ids), {q_len, rows, dim});
    auto dots = mx::matmul(iq, mx::transpose(keys_bf16, {0, 2, 1}));
    auto [scores, keys] = indexer_reduce_dots_and_keys_gpu(
        dots, iw, mask, q_len, heads, rows, 0, start_pos, ratio, block_size, mask.shape(1), true, &ids);
    auto local = select_topk_gpu(scores, keys, topk);
    auto global = mx::take_along_axis(ids, mx::maximum(local, Array(0)), -1);
    return mx::where(mx::less(local, Array(0)), Array(-1), global);
}

inline std::optional<Array> select_cone_index_cohort_gpu(
    const Array& iq, const Array& iw, std::span<const Array> slabs, std::span<const Array> blocks,
    std::span<const Array> masks, std::span<const int> starts, int ratio, int gs, int topk) {
    const auto width = slabs.size();
    if (width < 2 || width > 4 || width != blocks.size() || width != masks.size() ||
        width != starts.size() || iq.size() < 8 || iw.size() < 8 || int(width) != iq.shape(0) || int(width) != iw.shape(0) ||
        mx::default_device() != mx::Device::gpu || !fused_cone_select_enabled() ||
        !indexer_nax_route(iq.dtype(), iq.shape(1), iq.shape(2), gs) || iw.dtype() != mx::bfloat16 ||
        topk <= 0 || !indexer_cohort_device_arrays(slabs) || !indexer_cohort_device_arrays(blocks) ||
        !indexer_cohort_device_arrays(masks)) {
        return std::nullopt;
    }
    const int cols = blocks.front().shape(1);
    for (size_t i = 0; i < width; ++i) {
        if (cols > indexer_u32_key_width / 8 || blocks[i].shape(1) != cols ||
            slabs[i].shape(1) != slabs.front().shape(1)) return std::nullopt;
    }
    auto keys = cone_select_rank16_enabled()
                    ? indexer_cone_score_nax_gpu<true, true>(iq, iw, slabs.front(), blocks.front(), masks.front(),
                                                             0, ratio, gs, slabs, blocks, masks, starts)
                    : indexer_cone_score_nax_gpu<true, false>(iq, iw, slabs.front(), blocks.front(), masks.front(),
                                                              0, ratio, gs, slabs, blocks, masks, starts);
    return select_cone_slots_fused_gpu<true>(keys, blocks.front(), topk, blocks);
}

inline bool use_compact_cone(const Config& cfg, int max_vis) {
    return cfg.candidate_block_size == 8 && cfg.candidate_topk_blocks == 2048 &&
           cfg.index_head_dim == 128 && cfg.index_topk <= 16384 && max_vis > 16384;
}

// Gathering and dequantizing per row pays off for large prefill chunks with a long prefix.
inline constexpr int compact_cone_prefill_min_rows = 16;

// Eight SIMD groups share per-group dequantized KV tiles through both matrix products
// and run online softmax in parallel across two heads per SIMD group.
// Each SIMD group stores its whole partial score tile, and each lane sums the eight tiles for its own
// head and key in the fixed order: the owner group first, then the others in ascending order.
// SWA rows arrive as BF16 that the host unpacked once per call.
// The shared slices, partial scores, FP32 probabilities and scaling state take 25,664 bytes.
inline constexpr auto kSparseAttnNaxSource = R"metal(
#if __METAL_VERSION__ >= 400
    using namespace mpp::tensor_ops;
    using Extents = metal::dextents<int32_t, 2>;
    using Strides = metal::array<int32_t, 2>;
    using DevBf = metal::tensor<device bfloat, Extents, metal::tensor_inline>;
    using ShBf = metal::tensor<threadgroup bfloat, Extents, metal::tensor_inline>;
    using ShFloat = metal::tensor<threadgroup float, Extents, metal::tensor_inline>;

    constexpr int H = 16, BK = 16, BD = 64, QK_K = 64;
    constexpr int HEAD_DIM = 512;
    constexpr auto mode = matmul2d_descriptor::mode::multiply_accumulate;
    constexpr auto qk_desc = matmul2d_descriptor(H, BK, QK_K, false, true, false, mode);
    constexpr auto pv_desc = matmul2d_descriptor(H, BD, BK, false, false, false, mode);
    matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    matmul2d<pv_desc, metal::execution_simdgroup> pv_op;

    const int t = int(threadgroup_position_in_grid.x);
    const int h0 = int(threadgroup_position_in_grid.y) * H;
    const int sg = int(simdgroup_index_in_threadgroup);
    const int lane = int(thread_index_in_simdgroup);
    const int d_base = sg * BD;
    const int h_base = sg * 2;
    const int start_pos = params[0], window_size = params[1], ring_size = params[2];
    const int swa_valid_start = params[3], swa_base = params[4];
    const bool use_ring = params[5] != 0, has_global = params[6] != 0;
    const int topk_k = params[7];
    const int abs_pos = start_pos + t;
    const int swa_slots = window_size;
    const int swa_origin = abs_pos - window_size + 1;
    const int total_slots = swa_slots + (has_global ? topk_k : 0);
    const auto row_idxs = topk_idxs + size_t(t) * size_t(topk_k);
    const float sm_scale = rsqrt(float(HEAD_DIM));

    alignas(16) threadgroup bfloat kv_slice[8][BK][BD];
    threadgroup float partial_scores[8][H][BK];
    threadgroup float prob[H][BK];
    threadgroup float alpha_sh[H];
    static_assert(sizeof(kv_slice) + sizeof(partial_scores) + sizeof(prob) + sizeof(alpha_sh) < 32 * 1024);

    auto q_ct = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto o_acc = pv_op.template get_destination_cooperative_tensor<ShFloat, ShBf, float>();
    auto score = qk_op.template get_destination_cooperative_tensor<DevBf, ShBf, float>();

    #pragma clang loop unroll(full)
    for (uint16_t e = 0; e < q_ct.get_capacity(); ++e) {
        if (q_ct.is_valid_element(e)) {
            const auto xy = q_ct.get_multidimensional_index(e);
            const int head = h0 + int(xy[1]);
            q_ct[e] = q[(size_t(t) * NUM_HEADS + size_t(head)) * HEAD_DIM + size_t(d_base + int(xy[0]))];
        }
    }
    #pragma clang loop unroll(full)
    for (uint16_t e = 0; e < o_acc.get_capacity(); ++e) {
        o_acc[e] = 0.0f;
    }

    // Two 16-lane halves per SIMD group reduce two heads in parallel over BK=16 keys.
    const int sub_half = lane >> 4;
    const int kl = lane & 15;
    float scores_max = -INFINITY;
    float sum_exp = 0.0f;

    ShBf kv_view(&kv_slice[sg][0][0], Extents(BD, BK), Strides{1, BD});
    ShFloat probabilities(&prob[0][0], Extents(BK, H), Strides{1, BK});
    ShFloat own_scores(&partial_scores[sg][0][0], Extents(BK, H), Strides{1, BK});
    const auto other = [sg](int j) { return j + int(j >= sg); };

    const int r = kl;
    const int c_off = sub_half * 32;
    const int d_off = d_base + c_off;
    auto dst4 = reinterpret_cast<threadgroup bfloat4*>(&kv_slice[sg][r][c_off]);
    for (int blk = 0; blk < total_slots; blk += BK) {
        const int sub_n = min(BK, total_slots - blk);
        if (blk + sub_n <= swa_slots &&
            (swa_origin + blk + sub_n - 1 < swa_valid_start || swa_origin + blk > abs_pos)) {
            continue;
        }
        bool valid = false;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (r < sub_n) {
            const int slot = blk + r;
            if (slot < swa_slots) {
                const int kp = swa_origin + slot;
                if (kp >= swa_valid_start && kp <= abs_pos) {
                    valid = true;
                    const int row_idx = use_ring ? kp % ring_size : kp - swa_base;
                    const auto src4 = reinterpret_cast<const device bfloat4*>(
                        swa_src + size_t(row_idx) * HEAD_DIM + d_off);
                    #pragma unroll
                    for (int v = 0; v < 8; ++v) {
                        dst4[v] = src4[v];
                    }
                }
            } else {
                const int g = row_idxs[slot - swa_slots];
                if (g >= 0) {
                    valid = true;
                    const auto row = global_main + size_t(g) * MAIN_STRIDE;
                    const uchar2 sc2 = uchar2(*reinterpret_cast<const device packed_uchar2*>(row + HEAD_DIM / 2 + (d_off >> 4)));
                    const float sc0 = dsv41_e4m3fn_to_f32(sc2.x);
                    const float sc1 = dsv41_e4m3fn_to_f32(sc2.y);
                    const auto pk_ptr = row + (d_off >> 1);
                    uint words[4];
                    if ((reinterpret_cast<uintptr_t>(pk_ptr) & 15u) == 0u) {
                        const uint4 pk = *reinterpret_cast<const device uint4*>(pk_ptr);
                        words[0] = pk.x; words[1] = pk.y; words[2] = pk.z; words[3] = pk.w;
                    } else {
                        const auto pk4 = reinterpret_cast<const device packed_uchar4*>(pk_ptr);
                        #pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            words[w] = as_type<uint>(uchar4(pk4[w]));
                        }
                    }
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const float sc = w < 2 ? sc0 : sc1;
                        const uint u = words[w];
                        dst4[w * 2] = bfloat4(
                            bfloat(dsv41_e2m1fn_to_f32(u & 0xFu) * sc),
                            bfloat(dsv41_e2m1fn_to_f32((u >> 4) & 0xFu) * sc),
                            bfloat(dsv41_e2m1fn_to_f32((u >> 8) & 0xFu) * sc),
                            bfloat(dsv41_e2m1fn_to_f32((u >> 12) & 0xFu) * sc));
                        dst4[w * 2 + 1] = bfloat4(
                            bfloat(dsv41_e2m1fn_to_f32((u >> 16) & 0xFu) * sc),
                            bfloat(dsv41_e2m1fn_to_f32((u >> 20) & 0xFu) * sc),
                            bfloat(dsv41_e2m1fn_to_f32((u >> 24) & 0xFu) * sc),
                            bfloat(dsv41_e2m1fn_to_f32((u >> 28) & 0xFu) * sc));
                    }
                }
            }
        }
        // valid depends only on (t, blk, r), so simd_any(valid) is uniform across all 8 SIMD groups.
        if (!simd_any(valid)) {
            continue;
        }
        if (!valid) {
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                dst4[v] = bfloat4(bfloat(0.0f));
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t e = 0; e < score.get_capacity(); ++e) {
            score[e] = 0.0f;
        }
        qk_op.run(q_ct, kv_view, score);
        score.store(own_scores);
        // Barrier 1 retires the prior tile's PV reads of prob/alpha_sh and publishes partial_scores.
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int h = h_base + sub_half;
        const float lower = (partial_scores[sg][h][kl] + partial_scores[other(0)][h][kl]) +
                            (partial_scores[other(1)][h][kl] + partial_scores[other(2)][h][kl]);
        const float upper = (partial_scores[other(3)][h][kl] + partial_scores[other(4)][h][kl]) +
                            (partial_scores[other(5)][h][kl] + partial_scores[other(6)][h][kl]);
        const float logit = valid ? (lower + upper) * sm_scale : -INFINITY;
        float m = logit;
        m = max(m, simd_shuffle_xor(m, ushort(1)));
        m = max(m, simd_shuffle_xor(m, ushort(2)));
        m = max(m, simd_shuffle_xor(m, ushort(4)));
        m = max(m, simd_shuffle_xor(m, ushort(8)));
        const float next = max(scores_max, m);
        const bool empty = (next == -INFINITY);
        const float keep = empty ? 1.0f : exp(scores_max - next);
        // A live NaN can leave the max reduction at negative infinity.
        const float p = (!valid || (empty && logit == -INFINITY))
            ? 0.0f : exp(logit - next);
        // Keep the numerator weights as precise as the softmax mass.
        prob[h][kl] = p;
        float mass = p;
        mass += simd_shuffle_xor(mass, ushort(1));
        mass += simd_shuffle_xor(mass, ushort(2));
        mass += simd_shuffle_xor(mass, ushort(4));
        mass += simd_shuffle_xor(mass, ushort(8));
        scores_max = next;
        sum_exp = sum_exp * keep + mass;
        if (kl == 0) {
            alpha_sh[h] = keep;
        }
        // Barrier 2 retires softmax reads of partial_scores and publishes prob/alpha_sh for PV.
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t e = 0; e < o_acc.get_capacity(); ++e) {
            if (o_acc.is_valid_element(e)) {
                o_acc[e] *= alpha_sh[o_acc.get_multidimensional_index(e)[1]];
            }
        }
        pv_op.run(probabilities, kv_view, o_acc);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kl == 0) {
        const int h = h_base + sub_half;
        const float sink = attn_sink[h0 + h];
        // The sink adds softmax mass with a zero value vector.
        float inv_sum = 1.0f;
        if (sum_exp > 0.0f) {
            const float pivot = max(scores_max, sink);
            const float scale = exp(scores_max - pivot);
            inv_sum = scale / (sum_exp * scale + exp(sink - pivot));
        }
        alpha_sh[h] = inv_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint16_t e = 0; e < o_acc.get_capacity(); ++e) {
        if (o_acc.is_valid_element(e)) {
            const auto xy = o_acc.get_multidimensional_index(e);
            const int h = int(xy[1]);
#ifdef VF_GROUPED_WOA
            // PV has finished reading this group's KV tile. Keep the original BF16 rounding.
            kv_slice[sg][h][int(xy[0])] = bfloat(o_acc[e] * alpha_sh[h]);
#else
            const size_t off = (size_t(t) * NUM_HEADS + size_t(h0 + h)) * HEAD_DIM;
            out[off + size_t(d_base + int(xy[0]))] = bfloat(o_acc[e] * alpha_sh[h]);
#endif
        }
    }
#ifdef VF_GROUPED_WOA
    simdgroup_barrier(mem_flags::mem_threadgroup);
    // Each half of the SIMD group reads one head. Eight lanes share one FP8 scale.
    const int ch = d_base + kl * 4;
    const auto rotate_pair = [&](float re, float im, uint c) {
        const float angle = float(abs_pos) * inv_freqs[(c - 448u) / 2u];
        const float cs = cos(angle);
        const float sn = -sin(angle);
        return bfloat2(bfloat(re * cs - im * sn), bfloat(re * sn + im * cs));
    };
    for (int j = 0; j < H; j += 2) {
        const int h = j + sub_half;
        const int head = h0 + h;
        const size_t dst = ((size_t(head / 8) * params[8] + t) * 8 + (head & 7)) * HEAD_DIM + ch;
        bfloat4 v = *reinterpret_cast<threadgroup bfloat4*>(&kv_slice[sg][h][kl * 4]);
        if (sg == 7) {
            const bfloat2 a = rotate_pair(float(v.x), float(v.y), ch);
            const bfloat2 b = rotate_pair(float(v.z), float(v.w), ch + 2u);
            v = bfloat4(a, b);
        }
        float amax = 1e-4f;
        amax = max(amax, fabs(float(v.x)));
        amax = max(amax, fabs(float(v.y)));
        amax = max(amax, fabs(float(v.z)));
        amax = max(amax, fabs(float(v.w)));
        amax = max(amax, simd_shuffle_xor(amax, 1u));
        amax = max(amax, simd_shuffle_xor(amax, 2u));
        amax = max(amax, simd_shuffle_xor(amax, 4u));
        const float scale = dsv41_ue8m0_to_f32(dsv41_f32_ceil_pow2_ue8m0(amax * (1.0f / 448.0f)));
        *reinterpret_cast<device packed_bfloat4*>(out + dst) =
            packed_bfloat4(woa_qdq(float(v.x), scale), woa_qdq(float(v.y), scale),
                           woa_qdq(float(v.z), scale), woa_qdq(float(v.w), scale));
    }
#endif
#endif
)metal";

inline std::atomic<uint64_t>& nax_sparse_prefill_calls() noexcept {
    static std::atomic<uint64_t> calls{0};
    return calls;
}

inline thread_local uint64_t grouped_woa_prefill_calls = 0;
inline thread_local uint64_t woa_input_calls = 0;
inline thread_local uint64_t woa_input_lanes_calls = 0;

// Set VESPERFORGE_DSV41_WOA_LANES=0 to fall back to concatenate + woa_input_gpu.
inline bool woa_lanes_enabled() {
    const char* env = std::getenv("VESPERFORGE_DSV41_WOA_LANES");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

inline constexpr auto kGroupedWoaHeader = R"metal(
#define VF_GROUPED_WOA
inline bfloat woa_qdq(float v, float scale) {
    // For normals keep three fraction bits and round ties to even. E4M3 subnormals
    // have a fixed spacing of 2^-9. Both paths preserve the sign of zero.
    const float z = clamp(v / scale, -448.0f, 448.0f);
    const uint bits = as_type<uint>(z);
    const float normal = as_type<float>((bits + 0x7ffffu + ((bits >> 20) & 1u)) & 0xfff00000u);
    const float sub = rint(z * 512.0f) * 0.001953125f;
    return bfloat((fabs(z) < 0.015625f ? sub : normal) * scale);
}
)metal";

// Unpacks 512-wide FP8 SWA rows with UE8M0 group-32 scales into BF16 rows. The NAX prefill kernel
// reads each row once per query in its window and per head group, so it unpacks the rows once.
inline Array unpack_swa_bf16_gpu(const Array& packed) {
    constexpr int dim = 512, gs = 32;
    const int rows = packed.shape(0);
    if (packed.shape(1) != dim + dim / gs) {
        throw std::invalid_argument("unpack_swa_bf16_gpu requires 512-wide rows with group-32 scales");
    }
    if (rows == 0) return mx::zeros({0, dim}, mx::bfloat16);
    static const auto kernel = vf::metal_kernel("vf_dsv41_unpack_swa_bf16", {"packed"}, {"out"}, R"metal(
        const uint i = thread_position_in_grid.x;
        const uint col = (i & 127u) * 4u;
        const auto row = packed + size_t(i >> 7) * 528u;
        const float scale = dsv41_ue8m0_to_f32(row[512u + (col >> 5)]);
        const uchar4 b = uchar4(*reinterpret_cast<const device packed_uchar4*>(row + col));
        reinterpret_cast<device bfloat4*>(out)[i] = bfloat4(
            bfloat(dsv41_e4m3fn_to_f32(b.x) * scale),
            bfloat(dsv41_e4m3fn_to_f32(b.y) * scale),
            bfloat(dsv41_e4m3fn_to_f32(b.z) * scale),
            bfloat(dsv41_e4m3fn_to_f32(b.w) * scale));
    )metal", quant::kQuantMetalHeader);
    return kernel({packed}, {{rows, dim}}, {mx::bfloat16},
                  {static_cast<uint32_t>(rows) * 128u, 1u, 1u}, {128u, 1u, 1u}, {}, std::nullopt, false, {})[0];
}

// GPU Metal kernel: CSA2 Sparse Attention (SWA FP8 + Global FP4 + attn_sink FP32 online softmax).
// The default MQA and per-head kernels are 0-ULP identical. The opt-in NAX
// prefill kernel uses a separate reduction order and matches the FP32 oracle within tolerance.
inline Array sparse_attn_gpu(const Array& q,            // [seqlen, H, D] bf16
                             const Array& swa_src,      // [swa_rows, swa_stride] uint8
                             const Array& global_main,  // [g_rows, main_stride] uint8
                             const Array& topk_idxs,    // [seqlen, topk_k] int32
                             const Array& attn_sink,    // [H] float32
                             int start_pos,
                             int window_size,
                             int ring_size,
                             int swa_valid_start,
                             int swa_base,
                             bool use_ring,
                             bool has_global,
                             int swa_gs,
                             int global_gs,
                             bool single_row_mqa8 = false,
                             bool nax_prefill = false,
                             const Array* grouped_inv_freqs = nullptr) {
    const int seqlen = q.shape(0);
    const int num_heads = q.shape(1);
    const int head_dim = q.shape(2);
    const int swa_stride = swa_src.shape(1);
    const int main_stride = global_main.shape(1);
    const int topk_k = topk_idxs.shape(1);
    const int d_per_t = head_dim / 64;
    if (head_dim % 64 != 0) {
        throw std::invalid_argument("sparse_attn_gpu requires head_dim divisible by 64");
    }

    std::array<int32_t, 9> pvals{start_pos, window_size, ring_size, swa_valid_start,
                                 swa_base, use_ring ? 1 : 0, has_global ? 1 : 0, topk_k, seqlen};
    auto pbuf = mx::allocator::malloc(sizeof(pvals));
    std::memcpy(pbuf.buffer().raw_ptr(), pvals.data(), sizeof(pvals));
    Array params(std::move(pbuf), {9}, mx::int32);

    const bool use_nax = nax_prefill && seqlen >= 16 && num_heads % 16 == 0 && head_dim == 512 &&
        swa_gs == 32 && global_gs == 16 &&
        mx::default_device() == mx::Device::gpu && mx::metal::is_nax_available();
    if (grouped_inv_freqs && (!use_nax || num_heads != 64 || grouped_inv_freqs->dtype() != mx::float32 ||
                               grouped_inv_freqs->shape() != mx::Shape{32})) {
        throw std::invalid_argument("invalid grouped wo_a prefill geometry");
    }
    if (use_nax) {
        static const auto header = std::string(quant::kQuantMetalHeader) + R"metal(
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
)metal";
        static const auto nax_kernel = vf::metal_kernel(
            "vf_dsv41_sparse_attn_nax",
            {"q", "swa_src", "global_main", "topk_idxs", "attn_sink", "params"}, {"out"},
            kSparseAttnNaxSource, header);
        if (swa_src.shape(0) == 0 && window_size > 0) {
            throw std::invalid_argument("sparse_attn_gpu needs SWA rows for a nonzero window");
        }
        // MLX binds inputs with fewer than eight elements in the constant address space, so an
        // FP4-only call binds one zero row that the kernel never reads.
        auto swa_bf16 = swa_src.shape(0) == 0 ? mx::zeros({1, head_dim}, mx::bfloat16)
                                              : unpack_swa_bf16_gpu(swa_src);
        std::vector<Array> inputs{mx::contiguous(q), swa_bf16, global_main,
                                  mx::contiguous(topk_idxs), mx::contiguous(mx::astype(attn_sink, mx::float32)), params};
        const auto* kernel = &nax_kernel;
        mx::Shape shape{seqlen, num_heads, head_dim};
        if (grouped_inv_freqs) {
            static const auto grouped_kernel = vf::metal_kernel(
                "vf_dsv41_sparse_attn_nax_woa",
                {"q", "swa_src", "global_main", "topk_idxs", "attn_sink", "params", "inv_freqs"}, {"out"},
                kSparseAttnNaxSource, header + kGroupedWoaHeader);
            inputs.push_back(*grouped_inv_freqs);
            kernel = &grouped_kernel;
            shape = {8, seqlen, 4096};
        }
        auto out = (*kernel)(
            inputs, {shape}, {mx::bfloat16},
            {static_cast<uint32_t>(seqlen) * 256u, static_cast<uint32_t>(num_heads / 16), 1u},
            {256u, 1u, 1u}, {{"NUM_HEADS", num_heads}, {"MAIN_STRIDE", main_stride}},
            std::nullopt, false, {})[0];
        if (grouped_inv_freqs && !process_counters_paused) ++grouped_woa_prefill_calls;
        if (!process_counters_paused) nax_sparse_prefill_calls().fetch_add(1, std::memory_order_relaxed);
        return out;
    }

    const int d_coop = head_dim / 32;
    if (seqlen >= 16 && (num_heads % 16) == 0 && head_dim <= 512 &&
        (swa_gs % d_coop) == 0 && (global_gs % d_coop) == 0 && (d_per_t % 4) == 0) {
        static const auto mh16_kernel = vf::metal_kernel(
            "vf_dsv41_sparse_attn_mqa16",
            {"q", "swa_src", "global_main", "topk_idxs", "attn_sink", "params"},
            {"out"},
            R"metal(
            const uint t = threadgroup_position_in_grid.x;
            const uint hg = threadgroup_position_in_grid.y;
            const uint tid = thread_index_in_threadgroup;
            const uint w = tid >> 6;
            const uint h0 = hg * 16u + w * 2u;
            const uint h1 = h0 + 1u;
            const uint d_tid = tid & 63u;
            const uint sg = (d_tid >> 5);
            const uint lane = thread_index_in_simdgroup;

            const int start_pos = params[0];
            const int window_size = params[1];
            const int ring_size = params[2];
            const int swa_valid_start = params[3];
            const int swa_base = params[4];
            const int use_ring = params[5];
            const int has_global = params[6];
            const int topk_k = params[7];
            const int seqlen = params[8];

            const int abs_pos = start_pos + int(t);
            const int swa_slots = (start_pos == 0) ? min(seqlen, window_size) : window_size;
            const int swa_origin = (start_pos == 0) ? max(0, abs_pos - window_size + 1)
                                                    : (abs_pos - window_size + 1);
            const int total_slots = swa_slots + ((has_global != 0) ? topk_k : 0);
            const float sm_scale = rsqrt(float(HEAD_DIM));

            const auto q_ptr0 = q + (size_t(t) * NUM_HEADS + h0) * HEAD_DIM;
            const auto q_ptr1 = q + (size_t(t) * NUM_HEADS + h1) * HEAD_DIM;
            float q_reg0[D_PER_T];
            float q_reg1[D_PER_T];
            float acc0[D_PER_T];
            float acc1[D_PER_T];
            const uint d_base = d_tid * uint(D_PER_T);
            for (uint i = 0u; i < uint(D_PER_T); ++i) {
                q_reg0[i] = float(q_ptr0[d_base + i]);
                q_reg1[i] = float(q_ptr1[d_base + i]);
                acc0[i] = 0.0f;
                acc1[i] = 0.0f;
            }

            const float sink0 = attn_sink[h0];
            const float sink1 = attn_sink[h1];
            float scores_max0 = -1e30f;
            float scores_max1 = -1e30f;
            float sum_exp0 = 0.0f;
            float sum_exp1 = 0.0f;

            threadgroup bfloat kv_tile[16][HEAD_DIM];
            threadgroup uchar row_valid[16];
            threadgroup float sg_dots[16][64][2];
            threadgroup float blk_p_f32[16][64];
            threadgroup bfloat blk_p_bf16[16][64];
            threadgroup float sg_max[16][2];

            const auto row_idxs = topk_idxs + size_t(t) * uint(topk_k);
            const uint coop_r = tid >> 5;
            const uint coop_c = tid & 31u;
            const uint coop_d0 = coop_c * uint(D_COOP);
            const uint w0 = w * 2u;
            const uint w1 = w0 + 1u;

            for (int blk = 0; blk < total_slots; blk += 64) {
                const int blk_n = min(64, total_slots - blk);
                if (blk + blk_n <= swa_slots && (swa_origin + blk + blk_n - 1) < swa_valid_start) {
                    continue;
                }

                // QK pass: 4 cooperative 16-row sub-tiles shared across all 16 heads.
                for (int sub = 0; sub < blk_n; sub += 16) {
                    const int sub_n = min(16, blk_n - sub);
                    if (int(coop_r) < sub_n) {
                        const int slot = blk + sub + int(coop_r);
                        bool ok = false;
                        if (slot < swa_slots) {
                            const int kp = swa_origin + slot;
                            if (kp >= swa_valid_start && kp <= abs_pos) {
                                ok = true;
                                const uint row_idx = (use_ring != 0) ? uint(kp % ring_size) : uint(kp - swa_base);
                                const auto row = swa_src + size_t(row_idx) * SWA_STRIDE;
                                const auto scales = row + HEAD_DIM;
                                const float sc = dsv41_ue8m0_to_f32(scales[coop_d0 / uint(SWA_GS)]);
                                for (uint i = 0u; i < uint(D_COOP); ++i) {
                                    const uint d = coop_d0 + i;
                                    kv_tile[coop_r][d] = bfloat(dsv41_e4m3fn_to_f32(row[d]) * sc);
                                }
                            }
                        } else {
                            const int g = row_idxs[slot - swa_slots];
                            if (g >= 0) {
                                ok = true;
                                const auto row = global_main + size_t(g) * MAIN_STRIDE;
                                const auto scales = row + (HEAD_DIM / 2);
                                const float sc = dsv41_e4m3fn_to_f32(scales[coop_d0 / uint(GLOBAL_GS)]);
                                for (uint i = 0u; i < uint(D_COOP); i += 2u) {
                                    const uint d = coop_d0 + i;
                                    const uchar pk = row[d >> 1];
                                    kv_tile[coop_r][d] = bfloat(dsv41_e2m1fn_to_f32(pk & 0xFu) * sc);
                                    kv_tile[coop_r][d + 1u] = bfloat(dsv41_e2m1fn_to_f32((pk >> 4) & 0xFu) * sc);
                                }
                            }
                        }
                        if (coop_c == 0u) row_valid[coop_r] = ok ? 1u : 0u;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (int r = 0; r < sub_n; ++r) {
                        if (row_valid[r] == 0u) continue;
                        const threadgroup bfloat4* kv4 = (const threadgroup bfloat4*)(&kv_tile[r][d_base]);
                        float p_dot0 = 0.0f;
                        float p_dot1 = 0.0f;
                        for (uint v = 0u; v < uint(D_PER_T) / 4u; ++v) {
                            const float4 kv = float4(kv4[v]);
                            const uint i = v * 4u;
                            p_dot0 += q_reg0[i + 0u] * kv.x; p_dot0 += q_reg0[i + 1u] * kv.y;
                            p_dot0 += q_reg0[i + 2u] * kv.z; p_dot0 += q_reg0[i + 3u] * kv.w;
                            p_dot1 += q_reg1[i + 0u] * kv.x; p_dot1 += q_reg1[i + 1u] * kv.y;
                            p_dot1 += q_reg1[i + 2u] * kv.z; p_dot1 += q_reg1[i + 3u] * kv.w;
                        }
                        const float sg_sum0 = simd_sum(p_dot0);
                        const float sg_sum1 = simd_sum(p_dot1);
                        if (lane == 0u) {
                            sg_dots[w0][sub + r][sg] = sg_sum0;
                            sg_dots[w1][sub + r][sg] = sg_sum1;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                bool valid_tid = false;
                if (int(d_tid) < blk_n) {
                    const int slot_t = blk + int(d_tid);
                    if (slot_t < swa_slots) {
                        const int kp = swa_origin + slot_t;
                        valid_tid = (kp >= swa_valid_start && kp <= abs_pos);
                    } else {
                        valid_tid = (row_idxs[slot_t - swa_slots] >= 0);
                    }
                }
                const float score_j0 = valid_tid
                                           ? ((sg_dots[w0][d_tid][0] + sg_dots[w0][d_tid][1]) * sm_scale)
                                           : -INFINITY;
                const float score_j1 = valid_tid
                                           ? ((sg_dots[w1][d_tid][0] + sg_dots[w1][d_tid][1]) * sm_scale)
                                           : -INFINITY;
                const float local_max0 = simd_max(score_j0);
                const float local_max1 = simd_max(score_j1);
                if (lane == 0u) {
                    sg_max[w0][sg] = local_max0;
                    sg_max[w1][sg] = local_max1;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const float block_max0 = max(sg_max[w0][0], sg_max[w0][1]);
                const float block_max1 = max(sg_max[w1][0], sg_max[w1][1]);
                const float prev0 = scores_max0;
                const float prev1 = scores_max1;
                scores_max0 = max(prev0, block_max0);
                scores_max1 = max(prev1, block_max1);
                const float scale0 = exp(prev0 - scores_max0);
                const float scale1 = exp(prev1 - scores_max1);

                const float pf0 = exp(score_j0 - scores_max0);
                const float pf1 = exp(score_j1 - scores_max1);
                blk_p_f32[w0][d_tid] = pf0;
                blk_p_f32[w1][d_tid] = pf1;
                blk_p_bf16[w0][d_tid] = bfloat(pf0);
                blk_p_bf16[w1][d_tid] = bfloat(pf1);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float blk_sum0 = 0.0f;
                float blk_sum1 = 0.0f;
                for (int j = 0; j < 64; ++j) {
                    blk_sum0 += blk_p_f32[w0][j];
                    blk_sum1 += blk_p_f32[w1][j];
                }
                sum_exp0 = sum_exp0 * scale0 + blk_sum0;
                sum_exp1 = sum_exp1 * scale1 + blk_sum1;

                for (uint i = 0u; i < uint(D_PER_T); ++i) {
                    acc0[i] *= scale0;
                    acc1[i] *= scale1;
                }

                // PV pass: 4 cooperative 16-row sub-tiles shared across all 16 heads.
                for (int sub = 0; sub < blk_n; sub += 16) {
                    const int sub_n = min(16, blk_n - sub);
                    if (int(coop_r) < sub_n) {
                        const int slot = blk + sub + int(coop_r);
                        bool ok = false;
                        if (slot < swa_slots) {
                            const int kp = swa_origin + slot;
                            if (kp >= swa_valid_start && kp <= abs_pos) {
                                ok = true;
                                const uint row_idx = (use_ring != 0) ? uint(kp % ring_size) : uint(kp - swa_base);
                                const auto row = swa_src + size_t(row_idx) * SWA_STRIDE;
                                const auto scales = row + HEAD_DIM;
                                const float sc = dsv41_ue8m0_to_f32(scales[coop_d0 / uint(SWA_GS)]);
                                for (uint i = 0u; i < uint(D_COOP); ++i) {
                                    const uint d = coop_d0 + i;
                                    kv_tile[coop_r][d] = bfloat(dsv41_e4m3fn_to_f32(row[d]) * sc);
                                }
                            }
                        } else {
                            const int g = row_idxs[slot - swa_slots];
                            if (g >= 0) {
                                ok = true;
                                const auto row = global_main + size_t(g) * MAIN_STRIDE;
                                const auto scales = row + (HEAD_DIM / 2);
                                const float sc = dsv41_e4m3fn_to_f32(scales[coop_d0 / uint(GLOBAL_GS)]);
                                for (uint i = 0u; i < uint(D_COOP); i += 2u) {
                                    const uint d = coop_d0 + i;
                                    const uchar pk = row[d >> 1];
                                    kv_tile[coop_r][d] = bfloat(dsv41_e2m1fn_to_f32(pk & 0xFu) * sc);
                                    kv_tile[coop_r][d + 1u] = bfloat(dsv41_e2m1fn_to_f32((pk >> 4) & 0xFu) * sc);
                                }
                            }
                        }
                        if (coop_c == 0u) row_valid[coop_r] = ok ? 1u : 0u;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (int r = 0; r < sub_n; ++r) {
                        if (row_valid[r] == 0u) continue;
                        const float pb0 = float(blk_p_bf16[w0][sub + r]);
                        const float pb1 = float(blk_p_bf16[w1][sub + r]);
                        const threadgroup bfloat4* kv4 = (const threadgroup bfloat4*)(&kv_tile[r][d_base]);
                        for (uint v = 0u; v < uint(D_PER_T) / 4u; ++v) {
                            const float4 kv = float4(kv4[v]);
                            const uint i = v * 4u;
                            acc0[i + 0u] += pb0 * kv.x; acc0[i + 1u] += pb0 * kv.y;
                            acc0[i + 2u] += pb0 * kv.z; acc0[i + 3u] += pb0 * kv.w;
                            acc1[i + 0u] += pb1 * kv.x; acc1[i + 1u] += pb1 * kv.y;
                            acc1[i + 2u] += pb1 * kv.z; acc1[i + 3u] += pb1 * kv.w;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            sum_exp0 += exp(sink0 - scores_max0);
            sum_exp1 += exp(sink1 - scores_max1);
            device bfloat* o_ptr0 = out + (size_t(t) * NUM_HEADS + h0) * HEAD_DIM;
            device bfloat* o_ptr1 = out + (size_t(t) * NUM_HEADS + h1) * HEAD_DIM;
            for (uint i = 0u; i < uint(D_PER_T); ++i) {
                o_ptr0[d_base + i] = bfloat(acc0[i] / sum_exp0);
                o_ptr1[d_base + i] = bfloat(acc1[i] / sum_exp1);
            }
            )metal",
            quant::kQuantMetalHeader);

        return mh16_kernel({mx::contiguous(q), swa_src, global_main,
                            mx::contiguous(topk_idxs), mx::contiguous(mx::astype(attn_sink, mx::float32)), params},
                           {{seqlen, num_heads, head_dim}}, {mx::bfloat16},
                           {static_cast<uint32_t>(seqlen) * 512u, static_cast<uint32_t>(num_heads / 16), 1u},
                           {512u, 1u, 1u},
                           {{"HEAD_DIM", head_dim}, {"NUM_HEADS", num_heads}, {"D_PER_T", d_per_t},
                            {"D_COOP", d_coop}, {"SWA_STRIDE", swa_stride}, {"MAIN_STRIDE", main_stride},
                            {"SWA_GS", swa_gs}, {"GLOBAL_GS", global_gs}},
                           std::nullopt, false, {})[0];
    }

    if ((seqlen >= 4 || (seqlen == 1 && single_row_mqa8)) && (num_heads % 8) == 0 && head_dim <= 512 &&
        (swa_gs % d_coop) == 0 && (global_gs % d_coop) == 0) {
        static const auto mh_kernel = vf::metal_kernel(
            "vf_dsv41_sparse_attn_mqa8",
            {"q", "swa_src", "global_main", "topk_idxs", "attn_sink", "params"},
            {"out"},
            R"metal(
            const uint t = threadgroup_position_in_grid.x;
            const uint hg = threadgroup_position_in_grid.y;
            const uint tid = thread_index_in_threadgroup;
            const uint w = tid >> 6;
            const uint h = hg * 8u + w;
            const uint d_tid = tid & 63u;
            const uint sg = (d_tid >> 5);
            const uint lane = thread_index_in_simdgroup;

            const int start_pos = params[0];
            const int window_size = params[1];
            const int ring_size = params[2];
            const int swa_valid_start = params[3];
            const int swa_base = params[4];
            const int use_ring = params[5];
            const int has_global = params[6];
            const int topk_k = params[7];
            const int seqlen = params[8];

            const int abs_pos = start_pos + int(t);
            const int swa_slots = (start_pos == 0) ? min(seqlen, window_size) : window_size;
            const int swa_origin = (start_pos == 0) ? max(0, abs_pos - window_size + 1)
                                                    : (abs_pos - window_size + 1);
            const int total_slots = swa_slots + ((has_global != 0) ? topk_k : 0);
            const float sm_scale = rsqrt(float(HEAD_DIM));

            const auto q_ptr = q + (size_t(t) * NUM_HEADS + h) * HEAD_DIM;
            float q_reg[D_PER_T];
            float acc[D_PER_T];
            const uint d_base = d_tid * uint(D_PER_T);
            for (uint i = 0u; i < uint(D_PER_T); ++i) {
                q_reg[i] = float(q_ptr[d_base + i]);
                acc[i] = 0.0f;
            }

            const float sink_val = attn_sink[h];
            float scores_max = -1e30f;
            float sum_exp = 0.0f;

            threadgroup bfloat kv_tile[16][HEAD_DIM];
            threadgroup uchar row_valid[16];
            threadgroup float sg_dots[8][64][2];
            threadgroup float blk_p_f32[8][64];
            threadgroup bfloat blk_p_bf16[8][64];
            threadgroup float sg_max[8][2];

            const auto row_idxs = topk_idxs + size_t(t) * uint(topk_k);
            const uint coop_r = tid >> 5;
            const uint coop_c = tid & 31u;
            const uint coop_d0 = coop_c * uint(D_COOP);

            for (int blk = 0; blk < total_slots; blk += 64) {
                const int blk_n = min(64, total_slots - blk);
                if (blk + blk_n <= swa_slots && (swa_origin + blk + blk_n - 1) < swa_valid_start) {
                    continue;
                }

                // QK pass: 4 cooperative 16-row sub-tiles shared across all 8 heads.
                for (int sub = 0; sub < blk_n; sub += 16) {
                    const int sub_n = min(16, blk_n - sub);
                    if (int(coop_r) < sub_n) {
                        const int slot = blk + sub + int(coop_r);
                        bool ok = false;
                        if (slot < swa_slots) {
                            const int kp = swa_origin + slot;
                            if (kp >= swa_valid_start && kp <= abs_pos) {
                                ok = true;
                                const uint row_idx = (use_ring != 0) ? uint(kp % ring_size) : uint(kp - swa_base);
                                const auto row = swa_src + size_t(row_idx) * SWA_STRIDE;
                                const auto scales = row + HEAD_DIM;
                                const float sc = dsv41_ue8m0_to_f32(scales[coop_d0 / uint(SWA_GS)]);
                                for (uint i = 0u; i < uint(D_COOP); ++i) {
                                    const uint d = coop_d0 + i;
                                    kv_tile[coop_r][d] = bfloat(dsv41_e4m3fn_to_f32(row[d]) * sc);
                                }
                            }
                        } else {
                            const int g = row_idxs[slot - swa_slots];
                            if (g >= 0) {
                                ok = true;
                                const auto row = global_main + size_t(g) * MAIN_STRIDE;
                                const auto scales = row + (HEAD_DIM / 2);
                                const float sc = dsv41_e4m3fn_to_f32(scales[coop_d0 / uint(GLOBAL_GS)]);
                                for (uint i = 0u; i < uint(D_COOP); i += 2u) {
                                    const uint d = coop_d0 + i;
                                    const uchar pk = row[d >> 1];
                                    kv_tile[coop_r][d] = bfloat(dsv41_e2m1fn_to_f32(pk & 0xFu) * sc);
                                    kv_tile[coop_r][d + 1u] = bfloat(dsv41_e2m1fn_to_f32((pk >> 4) & 0xFu) * sc);
                                }
                            }
                        }
                        if (coop_c == 0u) row_valid[coop_r] = ok ? 1u : 0u;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (int r = 0; r < sub_n; ++r) {
                        if (row_valid[r] == 0u) continue;
                        const threadgroup bfloat* kv_row = &kv_tile[r][d_base];
                        float p_dot = 0.0f;
                        for (uint i = 0u; i < uint(D_PER_T); ++i) {
                            p_dot += q_reg[i] * float(kv_row[i]);
                        }
                        const float sg_sum = simd_sum(p_dot);
                        if (lane == 0u) sg_dots[w][sub + r][sg] = sg_sum;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                bool valid_tid = false;
                if (int(d_tid) < blk_n) {
                    const int slot_t = blk + int(d_tid);
                    if (slot_t < swa_slots) {
                        const int kp = swa_origin + slot_t;
                        valid_tid = (kp >= swa_valid_start && kp <= abs_pos);
                    } else {
                        valid_tid = (row_idxs[slot_t - swa_slots] >= 0);
                    }
                }
                const float score_j = valid_tid
                                          ? ((sg_dots[w][d_tid][0] + sg_dots[w][d_tid][1]) * sm_scale)
                                          : -INFINITY;
                const float local_max = simd_max(score_j);
                if (lane == 0u) sg_max[w][sg] = local_max;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const float block_max = max(sg_max[w][0], sg_max[w][1]);
                const float scores_max_prev = scores_max;
                scores_max = max(scores_max_prev, block_max);
                const float scores_scale = exp(scores_max_prev - scores_max);

                const float p_f32 = exp(score_j - scores_max);
                blk_p_f32[w][d_tid] = p_f32;
                blk_p_bf16[w][d_tid] = bfloat(p_f32);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float blk_sum_p = 0.0f;
                for (int j = 0; j < 64; ++j) {
                    blk_sum_p += blk_p_f32[w][j];
                }
                sum_exp = sum_exp * scores_scale + blk_sum_p;

                for (uint i = 0u; i < uint(D_PER_T); ++i) {
                    acc[i] *= scores_scale;
                }

                // PV pass: 4 cooperative 16-row sub-tiles shared across all 8 heads.
                for (int sub = 0; sub < blk_n; sub += 16) {
                    const int sub_n = min(16, blk_n - sub);
                    if (int(coop_r) < sub_n) {
                        const int slot = blk + sub + int(coop_r);
                        bool ok = false;
                        if (slot < swa_slots) {
                            const int kp = swa_origin + slot;
                            if (kp >= swa_valid_start && kp <= abs_pos) {
                                ok = true;
                                const uint row_idx = (use_ring != 0) ? uint(kp % ring_size) : uint(kp - swa_base);
                                const auto row = swa_src + size_t(row_idx) * SWA_STRIDE;
                                const auto scales = row + HEAD_DIM;
                                const float sc = dsv41_ue8m0_to_f32(scales[coop_d0 / uint(SWA_GS)]);
                                for (uint i = 0u; i < uint(D_COOP); ++i) {
                                    const uint d = coop_d0 + i;
                                    kv_tile[coop_r][d] = bfloat(dsv41_e4m3fn_to_f32(row[d]) * sc);
                                }
                            }
                        } else {
                            const int g = row_idxs[slot - swa_slots];
                            if (g >= 0) {
                                ok = true;
                                const auto row = global_main + size_t(g) * MAIN_STRIDE;
                                const auto scales = row + (HEAD_DIM / 2);
                                const float sc = dsv41_e4m3fn_to_f32(scales[coop_d0 / uint(GLOBAL_GS)]);
                                for (uint i = 0u; i < uint(D_COOP); i += 2u) {
                                    const uint d = coop_d0 + i;
                                    const uchar pk = row[d >> 1];
                                    kv_tile[coop_r][d] = bfloat(dsv41_e2m1fn_to_f32(pk & 0xFu) * sc);
                                    kv_tile[coop_r][d + 1u] = bfloat(dsv41_e2m1fn_to_f32((pk >> 4) & 0xFu) * sc);
                                }
                            }
                        }
                        if (coop_c == 0u) row_valid[coop_r] = ok ? 1u : 0u;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (int r = 0; r < sub_n; ++r) {
                        if (row_valid[r] == 0u) continue;
                        const float p_b = float(blk_p_bf16[w][sub + r]);
                        const threadgroup bfloat* kv_row = &kv_tile[r][d_base];
                        for (uint i = 0u; i < uint(D_PER_T); ++i) {
                            acc[i] += p_b * float(kv_row[i]);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            sum_exp += exp(sink_val - scores_max);
            device bfloat* o_ptr = out + (size_t(t) * NUM_HEADS + h) * HEAD_DIM;
            for (uint i = 0u; i < uint(D_PER_T); ++i) {
                o_ptr[d_base + i] = bfloat(acc[i] / sum_exp);
            }
            )metal",
            quant::kQuantMetalHeader);

        return mh_kernel({mx::contiguous(q), swa_src, global_main,
                          mx::contiguous(topk_idxs), mx::contiguous(mx::astype(attn_sink, mx::float32)), params},
                         {{seqlen, num_heads, head_dim}}, {mx::bfloat16},
                         {static_cast<uint32_t>(seqlen) * 512u, static_cast<uint32_t>(num_heads / 8), 1u},
                         {512u, 1u, 1u},
                         {{"HEAD_DIM", head_dim}, {"NUM_HEADS", num_heads}, {"D_PER_T", d_per_t},
                          {"D_COOP", d_coop}, {"SWA_STRIDE", swa_stride}, {"MAIN_STRIDE", main_stride},
                          {"SWA_GS", swa_gs}, {"GLOBAL_GS", global_gs}},
                         std::nullopt, false, {})[0];
    }

    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_sparse_attn",
        {"q", "swa_src", "global_main", "topk_idxs", "attn_sink", "params"},
        {"out"},
        R"metal(
        const uint t = threadgroup_position_in_grid.x;
        const uint h = threadgroup_position_in_grid.y;
        const uint tid = thread_index_in_threadgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;

        const int start_pos = params[0];
        const int window_size = params[1];
        const int ring_size = params[2];
        const int swa_valid_start = params[3];
        const int swa_base = params[4];
        const int use_ring = params[5];
        const int has_global = params[6];
        const int topk_k = params[7];
        const int seqlen = params[8];

        const int abs_pos = start_pos + int(t);
        const int swa_slots = (start_pos == 0) ? min(seqlen, window_size) : window_size;
        const int swa_origin = (start_pos == 0) ? max(0, abs_pos - window_size + 1)
                                                : (abs_pos - window_size + 1);
        const int total_slots = swa_slots + ((has_global != 0) ? topk_k : 0);
        const float sm_scale = rsqrt(float(HEAD_DIM));

        const auto q_ptr = q + (size_t(t) * NUM_HEADS + h) * HEAD_DIM;
        float q_reg[D_PER_T];
        float acc[D_PER_T];
        const uint d_base = tid * uint(D_PER_T);
        for (uint i = 0; i < D_PER_T; ++i) {
            q_reg[i] = float(q_ptr[d_base + i]);
            acc[i] = 0.0f;
        }

        const float sink_val = attn_sink[h];
        float scores_max = -1e30f;
        float sum_exp = 0.0f;

        threadgroup float sg_dots[64][2];
        threadgroup float blk_p_f32[64];
        threadgroup bfloat blk_p_bf16[64];
        threadgroup float sg_max[2];

        const auto row_idxs = topk_idxs + size_t(t) * uint(topk_k);

        // Unified 64-slot logical sequence [window_topk_idxs, global_topk_idxs] matching
        // official model.py:418-426, 779 and kernel.py:324-385 while keeping physical KV buffers separate.
        for (int blk = 0; blk < total_slots; blk += 64) {
            const int blk_n = min(64, total_slots - blk);
            // Skip all-masked leading SWA ring slots (exact no-op on finite scores_max).
            if (blk + blk_n <= swa_slots && (swa_origin + blk + blk_n - 1) < swa_valid_start) {
                continue;
            }
            for (int j = 0; j < blk_n; ++j) {
                const int slot = blk + j;
                if (slot < swa_slots) {
                    const int kp = swa_origin + slot;
                    if (kp < swa_valid_start || kp > abs_pos) continue;
                    const uint row_idx = (use_ring != 0) ? uint(kp % ring_size) : uint(kp - swa_base);
                    const auto row = swa_src + size_t(row_idx) * SWA_STRIDE;
                    const auto scales = row + HEAD_DIM;
                    float p_dot = 0.0f;
                    if ((uint(SWA_GS) % uint(D_PER_T)) == 0u) {
                        const float sc = dsv41_ue8m0_to_f32(scales[d_base / uint(SWA_GS)]);
                        for (uint i = 0; i < D_PER_T; ++i) {
                            const float kv = float(bfloat(dsv41_e4m3fn_to_f32(row[d_base + i]) * sc));
                            p_dot += q_reg[i] * kv;
                        }
                    } else {
                        for (uint i = 0; i < D_PER_T; ++i) {
                            const uint d = d_base + i;
                            const float sc = dsv41_ue8m0_to_f32(scales[d / SWA_GS]);
                            const float kv = float(bfloat(dsv41_e4m3fn_to_f32(row[d]) * sc));
                            p_dot += q_reg[i] * kv;
                        }
                    }
                    const float sg_sum = simd_sum(p_dot);
                    if (lane == 0) sg_dots[j][sg] = sg_sum;
                } else {
                    const int g = row_idxs[slot - swa_slots];
                    if (g < 0) continue;
                    const auto row = global_main + size_t(g) * MAIN_STRIDE;
                    const auto scales = row + (HEAD_DIM / 2);
                    float p_dot = 0.0f;
                    if ((uint(GLOBAL_GS) % uint(D_PER_T)) == 0u && (uint(D_PER_T) & 1u) == 0u) {
                        const float sc = dsv41_e4m3fn_to_f32(scales[d_base / uint(GLOBAL_GS)]);
                        for (uint i = 0; i < D_PER_T; i += 2) {
                            const uchar pk = row[(d_base + i) >> 1];
                            p_dot += q_reg[i] * float(bfloat(dsv41_e2m1fn_to_f32(pk & 0xFu) * sc));
                            p_dot += q_reg[i + 1] * float(bfloat(dsv41_e2m1fn_to_f32((pk >> 4) & 0xFu) * sc));
                        }
                    } else {
                        for (uint i = 0; i < D_PER_T; ++i) {
                            const uint d = d_base + i;
                            const float sc = dsv41_e4m3fn_to_f32(scales[d / GLOBAL_GS]);
                            const uchar pk = row[d >> 1];
                            const uchar nib = ((d & 1u) == 0u) ? (pk & 0xFu) : ((pk >> 4) & 0xFu);
                            p_dot += q_reg[i] * float(bfloat(dsv41_e2m1fn_to_f32(nib) * sc));
                        }
                    }
                    const float sg_sum = simd_sum(p_dot);
                    if (lane == 0) sg_dots[j][sg] = sg_sum;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            bool valid_tid = false;
            if (int(tid) < blk_n) {
                const int slot_t = blk + int(tid);
                if (slot_t < swa_slots) {
                    const int kp = swa_origin + slot_t;
                    valid_tid = (kp >= swa_valid_start && kp <= abs_pos);
                } else {
                    valid_tid = (row_idxs[slot_t - swa_slots] >= 0);
                }
            }
            const float score_j = valid_tid
                                      ? ((sg_dots[tid][0] + sg_dots[tid][1]) * sm_scale)
                                      : -INFINITY;
            const float local_max = simd_max(score_j);
            if (lane == 0) sg_max[sg] = local_max;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float block_max = max(sg_max[0], sg_max[1]);
            const float scores_max_prev = scores_max;
            scores_max = max(scores_max_prev, block_max);
            const float scores_scale = exp(scores_max_prev - scores_max);

            const float p_f32 = exp(score_j - scores_max);
            blk_p_f32[tid] = p_f32;
            blk_p_bf16[tid] = bfloat(p_f32);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float blk_sum_p = 0.0f;
            for (int j = 0; j < 64; ++j) {
                blk_sum_p += blk_p_f32[j];
            }
            sum_exp = sum_exp * scores_scale + blk_sum_p;

            for (uint i = 0; i < D_PER_T; ++i) {
                acc[i] *= scores_scale;
            }
            for (int j = 0; j < blk_n; ++j) {
                const int slot = blk + j;
                if (slot < swa_slots) {
                    const int kp = swa_origin + slot;
                    if (kp < swa_valid_start || kp > abs_pos) continue;
                    const float p_b = float(blk_p_bf16[j]);
                    const uint row_idx = (use_ring != 0) ? uint(kp % ring_size) : uint(kp - swa_base);
                    const auto row = swa_src + size_t(row_idx) * SWA_STRIDE;
                    const auto scales = row + HEAD_DIM;
                    if ((uint(SWA_GS) % uint(D_PER_T)) == 0u) {
                        const float sc = dsv41_ue8m0_to_f32(scales[d_base / uint(SWA_GS)]);
                        for (uint i = 0; i < D_PER_T; ++i) {
                            const float kv = float(bfloat(dsv41_e4m3fn_to_f32(row[d_base + i]) * sc));
                            acc[i] += p_b * kv;
                        }
                    } else {
                        for (uint i = 0; i < D_PER_T; ++i) {
                            const uint d = d_base + i;
                            const float sc = dsv41_ue8m0_to_f32(scales[d / SWA_GS]);
                            const float kv = float(bfloat(dsv41_e4m3fn_to_f32(row[d]) * sc));
                            acc[i] += p_b * kv;
                        }
                    }
                } else {
                    const int g = row_idxs[slot - swa_slots];
                    if (g < 0) continue;
                    const float p_b = float(blk_p_bf16[j]);
                    const auto row = global_main + size_t(g) * MAIN_STRIDE;
                    const auto scales = row + (HEAD_DIM / 2);
                    if ((uint(GLOBAL_GS) % uint(D_PER_T)) == 0u && (uint(D_PER_T) & 1u) == 0u) {
                        const float sc = dsv41_e4m3fn_to_f32(scales[d_base / uint(GLOBAL_GS)]);
                        for (uint i = 0; i < D_PER_T; i += 2) {
                            const uchar pk = row[(d_base + i) >> 1];
                            acc[i] += p_b * float(bfloat(dsv41_e2m1fn_to_f32(pk & 0xFu) * sc));
                            acc[i + 1] += p_b * float(bfloat(dsv41_e2m1fn_to_f32((pk >> 4) & 0xFu) * sc));
                        }
                    } else {
                        for (uint i = 0; i < D_PER_T; ++i) {
                            const uint d = d_base + i;
                            const float sc = dsv41_e4m3fn_to_f32(scales[d / GLOBAL_GS]);
                            const uchar pk = row[d >> 1];
                            const uchar nib = ((d & 1u) == 0u) ? (pk & 0xFu) : ((pk >> 4) & 0xFu);
                            acc[i] += p_b * float(bfloat(dsv41_e2m1fn_to_f32(nib) * sc));
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Fold attn_sink and write BF16 output
        sum_exp += exp(sink_val - scores_max);
        device bfloat* o_ptr = out + (size_t(t) * NUM_HEADS + h) * HEAD_DIM;
        for (uint i = 0; i < D_PER_T; ++i) {
            o_ptr[d_base + i] = bfloat(acc[i] / sum_exp);
        }
        )metal",
        quant::kQuantMetalHeader);

    return kernel({mx::contiguous(q), swa_src, global_main,
                   mx::contiguous(topk_idxs), mx::contiguous(mx::astype(attn_sink, mx::float32)), params},
                  {{seqlen, num_heads, head_dim}}, {mx::bfloat16},
                  {static_cast<uint32_t>(seqlen) * 64u, static_cast<uint32_t>(num_heads), 1u},
                  {64u, 1u, 1u},
                  {{"HEAD_DIM", head_dim}, {"NUM_HEADS", num_heads}, {"D_PER_T", d_per_t},
                   {"SWA_STRIDE", swa_stride}, {"MAIN_STRIDE", main_stride},
                   {"SWA_GS", swa_gs}, {"GLOBAL_GS", global_gs}},
                  std::nullopt, false, {})[0];
}

// Decode sparse attention split into two dispatches that keep every rounding step of the
// single-row MQA8 kernel. Pass 1 runs one threadgroup per (lane, slot tile) for all heads. It
// decodes each row once, writes the BF16 row and the single-float QK dot products with the MQA8
// thread layout. Pass 2 runs one threadgroup per (lane, head group, output slice), replays the
// online softmax over the 64-slot blocks in slot order and accumulates PV for its slice only.
// Independent per-block PV partial sums are never merged, because rescaling and adding them
// changes the FP32 rounding order.
struct SparseAttnLane {
    Array q;            // [1, H, D] bf16
    Array swa_src;      // [swa_rows, swa_stride] uint8
    Array global_main;  // [capacity_rows, main_stride] uint8, indexed by causal Top-K IDs
    Array topk_idxs;    // [1, topk_k] int32
    Array inv_freqs;
    int start_pos = 0;
    int window_size = 0;
    int ring_size = 0;
    int swa_valid_start = 0;
    int swa_base = 0;
    bool use_ring = false;
    bool has_global = false;
};

// Metal binds at most 31 buffers per dispatch. Pass 1 packs q and topk_idxs into
// one buffer each and deduplicates shared swa_src and global_main buffers across
// rows of the same session, leaving 26 buffer slots for unique swa_src + global_main
// arrays (covering up to 16 cohort verification rows across <= 13 sessions in one dispatch).
// Wide Pass 2 reads up to 8 Pass 1 chunks in one dispatch (3 * 8 + 3 = 27 buffers).
inline constexpr int kSparseSplitMaxLanes = 16;
inline constexpr int kSparseSplitMaxUniqueKvBuffers = 26;
inline constexpr int kSparseSplitMaxWidePvChunks = 8;

// Buffer slots that a kernel with one binding per session declares for `count` sessions.
// Two to four sessions share the four-slot build and repeat the last buffer in the free
// slots, so a cohort that shrinks keeps its pipeline.
inline constexpr int cohort_bind_slots(int count) {
    return count <= 1 ? 1 : std::max(count, 4);
}
inline constexpr int kSparseSplitLaneParams = 10;

// VESPERFORGE_DSV41_SPARSE_PV_WIDE=0 selects the 8-head per-chunk PV path for an A/B run.
inline bool sparse_split_pv_wide_enabled() {
    const auto* value = std::getenv("VESPERFORGE_DSV41_SPARSE_PV_WIDE");
    return !(value && std::string_view(value) == "0");
}

inline bool sparse_attn_split_supported(int num_heads, int head_dim, int swa_gs, int global_gs) {
    const int d_coop = head_dim / 32;
    return num_heads > 0 && num_heads <= 64 && (num_heads % 8) == 0 && (head_dim % 64) == 0 && head_dim <= 512 &&
           (swa_gs % d_coop) == 0 && (global_gs % d_coop) == 0;
}

inline constexpr const char* kSparseSplitLaneSetup = R"metal(
            const auto lane_params = params + 2u + vf_lane * 10u;
            const int score_stride = params[0];
            const int start_pos = lane_params[0];
            const int window_size = lane_params[1];
            const int ring_size = lane_params[2];
            const int swa_valid_start = lane_params[3];
            const int swa_base = lane_params[4];
            const int use_ring = lane_params[5];
            const int has_global = lane_params[6];
            const int topk_k = lane_params[7];
            const int seqlen = 1;

            const int abs_pos = start_pos;
            const int swa_slots = (start_pos == 0) ? min(seqlen, window_size) : window_size;
            const int swa_origin = (start_pos == 0) ? max(0, abs_pos - window_size + 1)
                                                    : (abs_pos - window_size + 1);
            const int total_slots = swa_slots + ((has_global != 0) ? topk_k : 0);
)metal";

inline constexpr const char* kSparseSplitQkBody = R"metal(
            const uint tile = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;
            const uint w = tid >> 6;
            const uint d_tid = tid & 63u;
            const uint sg = (d_tid >> 5);
            const uint lane = thread_index_in_simdgroup;

            alignas(16) threadgroup bfloat kv_tile[8][HEAD_DIM];
            threadgroup float dots_stage[NUM_HEADS][16];

            const int sub = int(tile) * QK_TILE;
            const int blk = sub & ~63;
            if (blk >= total_slots) return;
            const int blk_n = min(64, total_slots - blk);
            if (blk + blk_n <= swa_slots && (swa_origin + blk + blk_n - 1) < swa_valid_start) return;

            // A short final block still feeds 64 PV steps. Fill a completely
            // padded tile without loading Q or computing any dot products.
            if (sub >= total_slots) {
                for (uint i = tid; i < QK_TILE * HEAD_DIM; i += 512u)
                    kv[(size_t(vf_lane) * score_stride + sub) * HEAD_DIM + i] = bfloat(-0.0f);
                for (uint i = tid; i < QK_TILE * NUM_HEADS; i += 512u)
                    scores[(size_t(vf_lane) * NUM_HEADS + i / QK_TILE) * score_stride + sub + i % QK_TILE] = -INFINITY;
                return;
            }

            // Keep the query in BF16. A 512-channel head takes one vector per thread.
            const uint d_base = d_tid * uint(D_PER_T);
            using Query = metal::conditional_t<D_PER_T == 8, uint4, bfloat[D_PER_T]>;
            Query q_reg[NUM_HEADS / 8];
            #pragma unroll
            for (uint hg = 0u; hg < uint(NUM_HEADS / 8); ++hg) {
                const device bfloat* q_ptr = q + size_t(hg * 8u + w) * HEAD_DIM + d_base;
                if constexpr (D_PER_T == 8) {
                    const auto q4 = (const device packed_bfloat4*)q_ptr;
                    q_reg[hg] = uint4(as_type<uint2>(bfloat4(q4[0])), as_type<uint2>(bfloat4(q4[1])));
                } else {
                    for (uint i = 0u; i < uint(D_PER_T); ++i) {
                        q_reg[hg][i] = q_ptr[i];
                    }
                }
            }

            for (int step = 0; step < QK_TILE; step += 8) {
                const int step_base = sub + step;

                // Each set of 64 threads unpacks one FP8 SWA or FP4 global slot.
                // For odd D_PER_T, halve the thread count to decode whole pairs.
                constexpr uint cols = (D_PER_T % 2 == 0) ? 64u : 32u;
                constexpr uint channels = HEAD_DIM / cols;
                const int slot = step_base + int(w);
                const bool local = slot < swa_slots;
                const int kp = local ? swa_origin + slot : 0;
                const int id = (!local && slot < total_slots) ? topk_idxs[slot - swa_slots] : -1;
                const bool valid = slot < total_slots &&
                    (local ? (kp >= swa_valid_start && kp <= abs_pos) : id >= 0);
                if (d_tid < cols) {
                    const uint d = d_tid * channels;
                    bfloat values[channels];
                    if (!valid) {
                        // Weight +0 times -0 leaves the accumulator unchanged. Initialize
                        // the tail too so every thread can run the full eight dot products.
                        for (uint i = 0; i < channels; ++i) values[i] = bfloat(-0.0f);
                    } else if (local) {
                        const int row_idx = use_ring ? kp % ring_size : kp - swa_base;
                        const auto row = swa_src + size_t(row_idx) * SWA_STRIDE;
                        const float scale = dsv41_ue8m0_to_f32(row[HEAD_DIM + d / SWA_GS]);
                        #pragma unroll
                        for (uint i = 0; i < channels; i += 2) {
                            const uchar2 pair = uchar2(*(const device packed_uchar2*)(row + d + i));
                            values[i] = bfloat(dsv41_e4m3fn_to_f32(pair.x) * scale);
                            values[i + 1] = bfloat(dsv41_e4m3fn_to_f32(pair.y) * scale);
                        }
                    } else {
                        const auto row = global_main + size_t(id) * MAIN_STRIDE;
                        const float scale = dsv41_e4m3fn_to_f32(row[HEAD_DIM / 2 + d / GLOBAL_GS]);
                        #pragma unroll
                        for (uint i = 0; i < channels; i += 2) {
                            const uchar pk = row[(d + i) / 2u];
                            values[i] = bfloat(dsv41_e2m1fn_to_f32(pk & 15u) * scale);
                            values[i + 1] = bfloat(dsv41_e2m1fn_to_f32(pk >> 4) * scale);
                        }
                    }
                    // The score stride rounds each lane up to a whole 64-slot block.
                    auto dst = kv + (size_t(vf_lane) * score_stride + slot) * HEAD_DIM + d;
                    if constexpr (channels == 8) {
                        const bfloat4 lo(values[0], values[1], values[2], values[3]);
                        const bfloat4 hi(values[4], values[5], values[6], values[7]);
                        const uint4 bits(as_type<uint2>(lo), as_type<uint2>(hi));
                        *(threadgroup uint4*)(&kv_tile[w][d]) = bits;
                        *(device uint4*)dst = bits;
                    } else {
                        for (uint i = 0; i < channels; ++i) {
                            kv_tile[w][d + i] = values[i];
                            dst[i] = values[i];
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma unroll 2
                for (int r = 0; r < 8; ++r) {
                    const threadgroup bfloat* kv_row = &kv_tile[r][d_base];
                    float v[NUM_HEADS / 8];
                    if constexpr (D_PER_T == 8) {
                        const uint4 bits = *(const threadgroup uint4*)kv_row;
                        const float4 x = float4(as_type<bfloat4>(bits.xy));
                        const float4 y = float4(as_type<bfloat4>(bits.zw));
                        #pragma unroll
                        for (uint hg = 0; hg < NUM_HEADS / 8; ++hg) {
                            const float4 lo = float4(as_type<bfloat4>(q_reg[hg].xy));
                            const float4 hi = float4(as_type<bfloat4>(q_reg[hg].zw));
                            float dot = 0.0f;
                            for (uint i = 0; i < 4; ++i) dot += lo[i] * x[i];
                            for (uint i = 0; i < 4; ++i) dot += hi[i] * y[i];
                            v[hg] = dot;
                        }
                    } else {
                        for (uint hg = 0; hg < NUM_HEADS / 8; ++hg) {
                            float dot = 0.0f;
                            for (uint i = 0; i < D_PER_T; ++i) dot += float(q_reg[hg][i]) * float(kv_row[i]);
                            v[hg] = dot;
                        }
                    }
                    if constexpr (NUM_HEADS == 64) {
                        // Keep simd_sum's XOR order. The fixed inner bound lets Metal
                        // unroll all three stages and keep the eight dots in registers.
                        #pragma unroll
                        for (uint bit = 1; bit < 8; bit <<= 1) {
                            #pragma unroll
                            for (uint i = 0; i < 4; ++i) {
                                if (i * bit < 4) {
                                    const float a = v[2 * i], b = v[2 * i + 1];
                                    const float keep = (lane & bit) ? b : a;
                                    const float send = (lane & bit) ? a : b;
                                    v[i] = keep + simd_shuffle_xor(send, ushort(bit));
                                }
                            }
                        }
                        float z = v[0];
                        z += simd_shuffle_xor(z, ushort(8));
                        z += simd_shuffle_xor(z, ushort(16));
                        if (lane < 8u) dots_stage[lane * 8u + w][uint(r) * 2u + sg] = z;
                    } else {
                        for (uint hg = 0u; hg < uint(NUM_HEADS / 8); ++hg) {
                            const float sg_sum = simd_sum(v[hg]);
                            if (lane == 0u) dots_stage[hg * 8u + w][uint(r) * 2u + sg] = sg_sum;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (d_tid < uint(NUM_HEADS)) {
                    const auto partial = dots_stage[d_tid] + w * 2u;
                    scores[(size_t(vf_lane) * NUM_HEADS + d_tid) * score_stride + slot] =
                        valid ? partial[0] + partial[1] : -INFINITY;
                }
            }
)metal";

inline constexpr const char* kSparseSplitPvStart = R"metal(
            // Skipped blocks are the fully expired SWA prefix, so the walk starts after them.
            int first = 0;
            while (first < total_slots) {
                const int n = min(64, total_slots - first);
                if (!(first + n <= swa_slots && (swa_origin + first + n - 1) < swa_valid_start)) break;
                first += 64;
            }
)metal";

// Four independent SIMD groups each update four heads across 128 channels. A lane
// owns four adjacent channels. Read V directly and share only the probabilities.
inline constexpr const char* kSparseSplitSimdPvBody = R"metal(
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint h = threadgroup_position_in_grid.y * 16u + sg * 4u;
            const uint d = threadgroup_position_in_grid.x * 128u + lane * 4u;
            const auto dots = scores + (size_t(vf_lane) * NUM_HEADS + h) * score_stride;
            const auto values = kv + size_t(vf_lane) * score_stride * HEAD_DIM + d;
            threadgroup float weights[4][4][64];
            threadgroup bfloat4 rounded[4][64];
            float4 scores_max = float4(-1e30f);
            float denom = 0.0f;
            float4 acc[4] = {float4(0), float4(0), float4(0), float4(0)};

            for (int blk = first; blk < total_slots; blk += 64) {
                float4 lo, hi, next_max;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const auto p = dots + size_t(i) * score_stride + blk;
                    lo[i] = p[lane] * rsqrt(float(HEAD_DIM));
                    hi[i] = p[lane + 32] * rsqrt(float(HEAD_DIM));
                    next_max[i] = max(scores_max[i], simd_max(max(lo[i], hi[i])));
                }
                const float4 scale = exp(scores_max - next_max);
                scores_max = next_max;
                lo = exp(lo - scores_max);
                hi = exp(hi - scores_max);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    weights[sg][i][lane] = lo[i];
                    weights[sg][i][lane + 32] = hi[i];
                    acc[i] *= scale[i];
                }
                rounded[sg][lane] = bfloat4(lo);
                rounded[sg][lane + 32] = bfloat4(hi);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                // Match the single-row kernel's serial FP32 sum and BF16 PV order.
                if (lane < 4) {
                    float sum = 0.0f;
                    for (int i = 0; i < 64; ++i) sum += weights[sg][lane][i];
                    denom = denom * scale[lane] + sum;
                }
                #pragma unroll 16
                for (int i = 0; i < 64; ++i) {
                    const float4 v = float4(*(const device bfloat4*)(values + size_t(blk + i) * HEAD_DIM));
                    const float4 p = float4(rounded[sg][i]);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) acc[j] += p[j] * v;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (lane < 4) denom += exp(attn_sink[h + lane] - scores_max[lane]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                bfloat4 o = bfloat4(acc[i] / simd_shuffle(denom, ushort(i)));
                if (FUSE_INV_ROPE != 0) {
                    for (uint j = 0; j < 4; j += 2) {
                        if (d + j < uint(NOPE_DIM)) continue;
                        const float angle = float(start_pos) * inv_freqs[(d + j - uint(NOPE_DIM)) / 2u];
                        const float c = cos(angle), s = -sin(angle);
                        const float re = float(o[j]), im = float(o[j + 1]);
                        o[j] = bfloat(re * c - im * s);
                        o[j + 1] = bfloat(re * s + im * c);
                    }
                }
                *(device bfloat4*)(out + (size_t(out_lane) * NUM_HEADS + h + i) * HEAD_DIM + d) = o;
            }
)metal";

inline constexpr const char* kSparseSplitPvBody = R"metal(
            const uint ds = threadgroup_position_in_grid.x;
            const uint hg = threadgroup_position_in_grid.y;
            const uint tid = thread_index_in_threadgroup;
            const uint w = tid >> 6;
            const uint h_base = (hg * 8u + w) * uint(H_PER_T);
            const uint j = tid & 63u;
            const uint sg = (j >> 5);
            const uint lane = thread_index_in_simdgroup;
            constexpr uint DPT = uint(PV_SLICE) / 64u;
            constexpr uint V_ROWS = 16u;

            // Reuse the FP32 weight storage for V after summing the denominator.
            alignas(16) threadgroup union {
                float blk_p_f32[8 * H_PER_T][64];
                bfloat v_tile[V_ROWS][PV_SLICE];
            } smem;
            threadgroup float sg_max[8 * H_PER_T][2];
            // The BF16 weights are slot-major, so one row's H_PER_T weights load as one vector.
            alignas(16) threadgroup bfloat blk_p_bf16[8 * H_PER_T * 64];
            threadgroup float denom[8 * H_PER_T];

            const float sm_scale = rsqrt(float(HEAD_DIM));
            const float my_sink = (j < uint(H_PER_T)) ? attn_sink[h_base + j] : 0.0f;
            float scores_max[H_PER_T];
            float sum_exp_local = 0.0f;
            float acc[H_PER_T][DPT];
            for (uint hh = 0u; hh < uint(H_PER_T); ++hh) {
                scores_max[hh] = -1e30f;
                for (uint i = 0u; i < DPT; ++i) acc[hh][i] = 0.0f;
            }

            const size_t head_dot_stride = size_t(score_stride);
            const device float* dots_base = scores + (size_t(vf_lane) * NUM_HEADS + h_base) * head_dot_stride;
            // Each SIMD group loads one row.
            const uint load_r = tid >> 5;
            const uint load_c = lane * (uint(PV_SLICE) / 32u);
            const device bfloat* kv_lane =
                kv + size_t(vf_lane) * size_t(score_stride) * HEAD_DIM + ds * uint(PV_SLICE) + load_c;
            uint4 v_next4 = uint4(0u);
            uint2 v_next2 = uint2(0u, 0u);
            uint v_next1 = 0u;
            float dot_next[H_PER_T];
            for (uint hh = 0u; hh < uint(H_PER_T); ++hh) {
                dot_next[hh] = 0.0f;
            }
            if (first < total_slots) {
                const device bfloat* vsrc = kv_lane + size_t(first + int(load_r)) * HEAD_DIM;
                if (PV_SLICE == 256) {
                    v_next4 = ((const device uint4*)vsrc)[0];
                } else if (PV_SLICE == 128) {
                    v_next2 = ((const device uint2*)vsrc)[0];
                } else {
                    v_next1 = ((const device uint*)vsrc)[0];
                }
                for (uint hh = 0u; hh < uint(H_PER_T); ++hh) {
                    const device float* dots = dots_base + size_t(hh) * head_dot_stride;
                    dot_next[hh] = dots[size_t(first + int(j))];
                }
            }

            for (int blk = first; blk < total_slots; blk += 64) {
                const int blk_n = min(64, total_slots - blk);
                float dot[H_PER_T];
                for (uint hh = 0u; hh < uint(H_PER_T); ++hh) {
                    dot[hh] = dot_next[hh];
                }
                if (blk + 64 < total_slots) {
                    for (uint hh = 0u; hh < uint(H_PER_T); ++hh) {
                        const device float* dots = dots_base + size_t(hh) * head_dot_stride;
                        dot_next[hh] = dots[size_t(blk + 64 + int(j))];
                    }
                }

                float score_j[H_PER_T];
                for (uint hh = 0u; hh < uint(H_PER_T); ++hh) {
                    score_j[hh] = (int(j) < blk_n) ? (dot[hh] * sm_scale) : -INFINITY;
                    const float local_max = simd_max(score_j[hh]);
                    if (lane == 0u) sg_max[w * uint(H_PER_T) + hh][sg] = local_max;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float scores_scale[H_PER_T];
                for (uint hh = 0u; hh < uint(H_PER_T); ++hh) {
                    const uint hw = w * uint(H_PER_T) + hh;
                    const float block_max = max(sg_max[hw][0], sg_max[hw][1]);
                    const float scores_max_prev = scores_max[hh];
                    scores_max[hh] = max(scores_max_prev, block_max);
                    scores_scale[hh] = exp(scores_max_prev - scores_max[hh]);

                    const float p_f32 = exp(score_j[hh] - scores_max[hh]);
                    smem.blk_p_f32[hw][j] = p_f32;
                    blk_p_bf16[j * uint(8 * H_PER_T) + hw] = bfloat(p_f32);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // One thread per head keeps the denominator in the stock 64-slot order.
                if (j < uint(H_PER_T)) {
                    const uint hw = w * uint(H_PER_T) + j;
                    float sc = scores_scale[0];
                    for (uint hh = 1u; hh < uint(H_PER_T); ++hh) {
                        if (j == hh) sc = scores_scale[hh];
                    }
                    float blk_sum_p = 0.0f;
                    for (int k = 0; k < 64; ++k) {
                        blk_sum_p += smem.blk_p_f32[hw][k];
                    }
                    sum_exp_local = sum_exp_local * sc + blk_sum_p;
                }
                for (uint hh = 0u; hh < uint(H_PER_T); ++hh) {
                    for (uint i = 0u; i < DPT; ++i) acc[hh][i] *= scores_scale[hh];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (int sb = 0; sb < blk_n; sb += int(V_ROWS)) {
                    const int sb_n = min(int(V_ROWS), blk_n - sb);
                    threadgroup bfloat* vdst = &smem.v_tile[load_r][load_c];
                    if (PV_SLICE == 256) {
                        ((threadgroup uint4*)vdst)[0] = v_next4;
                    } else if (PV_SLICE == 128) {
                        ((threadgroup uint2*)vdst)[0] = v_next2;
                    } else {
                        ((threadgroup uint*)vdst)[0] = v_next1;
                    }
                    if (sb + int(V_ROWS) < blk_n) {
                        const device bfloat* vsrc = kv_lane + size_t(blk + sb + int(V_ROWS) + int(load_r)) * HEAD_DIM;
                        if (PV_SLICE == 256) {
                            v_next4 = ((const device uint4*)vsrc)[0];
                        } else if (PV_SLICE == 128) {
                            v_next2 = ((const device uint2*)vsrc)[0];
                        } else {
                            v_next1 = ((const device uint*)vsrc)[0];
                        }
                    } else if (blk + 64 < total_slots) {
                        const device bfloat* vsrc = kv_lane + size_t(blk + 64 + int(load_r)) * HEAD_DIM;
                        if (PV_SLICE == 256) {
                            v_next4 = ((const device uint4*)vsrc)[0];
                        } else if (PV_SLICE == 128) {
                            v_next2 = ((const device uint2*)vsrc)[0];
                        } else {
                            v_next1 = ((const device uint*)vsrc)[0];
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (int r = 0; r < sb_n; ++r) {
                        float v_val[DPT];
                        if ((DPT % 4u) == 0u) {
                            const threadgroup bfloat4* vr4 =
                                (const threadgroup bfloat4*)(&smem.v_tile[r][j * DPT]);
                            for (uint v = 0u; v < DPT / 4u; ++v) {
                                const float4 f4 = float4(vr4[v]);
                                v_val[v * 4u + 0u] = f4.x;
                                v_val[v * 4u + 1u] = f4.y;
                                v_val[v * 4u + 2u] = f4.z;
                                v_val[v * 4u + 3u] = f4.w;
                            }
                        } else if (DPT == 2u) {
                            const float2 f2 = float2(*(const threadgroup bfloat2*)(&smem.v_tile[r][j * DPT]));
                            v_val[0] = f2.x;
                            v_val[DPT - 1u] = f2.y;
                        } else {
                            for (uint i = 0u; i < DPT; ++i) {
                                v_val[i] = float(smem.v_tile[r][j * DPT + i]);
                            }
                        }
                        float p_row[H_PER_T];
                        if ((H_PER_T % 4) == 0) {
                            const threadgroup bfloat4* p4 = (const threadgroup bfloat4*)(
                                &blk_p_bf16[uint(sb + r) * uint(8 * H_PER_T) + w * uint(H_PER_T)]);
                            for (uint v = 0u; v < uint(H_PER_T) / 4u; ++v) {
                                const float4 f4 = float4(p4[v]);
                                p_row[v * 4u + 0u] = f4.x;
                                p_row[v * 4u + 1u] = f4.y;
                                p_row[v * 4u + 2u] = f4.z;
                                p_row[v * 4u + 3u] = f4.w;
                            }
                        } else {
                            for (uint hh = 0u; hh < uint(H_PER_T); ++hh) {
                                const uint hw = w * uint(H_PER_T) + hh;
                                p_row[hh] = float(blk_p_bf16[uint(sb + r) * uint(8 * H_PER_T) + hw]);
                            }
                        }
                        for (uint hh = 0u; hh < uint(H_PER_T); ++hh) {
                            const float p_b = p_row[hh];
                            for (uint i = 0u; i < DPT; ++i) {
                                acc[hh][i] += p_b * v_val[i];
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            if (j < uint(H_PER_T)) {
                const uint hw = w * uint(H_PER_T) + j;
                float sm = scores_max[0];
                for (uint hh = 1u; hh < uint(H_PER_T); ++hh) {
                    if (j == hh) sm = scores_max[hh];
                }
                sum_exp_local += exp(my_sink - sm);
                denom[hw] = sum_exp_local;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (FUSE_INV_ROPE != 0 && DPT >= 2u) {
                const uint d_start = ds * uint(PV_SLICE) + j * DPT;
                const uint nope_pairs = uint(NOPE_DIM) / 2u;
                for (uint p = 0u; p < DPT / 2u; ++p) {
                    const uint pair_in_head = (d_start >> 1) + p;
                    if (pair_in_head >= nope_pairs) {
                        const uint rp = pair_in_head - nope_pairs;
                        const float angle = float(start_pos) * inv_freqs[rp];
                        const float c = cos(angle);
                        const float s = -sin(angle);
                        for (uint hh = 0u; hh < uint(H_PER_T); ++hh) {
                            const float total = denom[w * uint(H_PER_T) + hh];
                            device bfloat* o_ptr = out + (size_t(out_lane) * NUM_HEADS + h_base + hh) * HEAD_DIM +
                                                   d_start + p * 2u;
                            const bfloat b0 = bfloat(acc[hh][p * 2u] / total);
                            const bfloat b1 = bfloat(acc[hh][p * 2u + 1u] / total);
                            const float re = float(b0);
                            const float im = float(b1);
                            o_ptr[0] = bfloat(re * c - im * s);
                            o_ptr[1] = bfloat(re * s + im * c);
                        }
                    } else {
                        for (uint hh = 0u; hh < uint(H_PER_T); ++hh) {
                            const float total = denom[w * uint(H_PER_T) + hh];
                            device bfloat* o_ptr = out + (size_t(out_lane) * NUM_HEADS + h_base + hh) * HEAD_DIM +
                                                   d_start + p * 2u;
                            o_ptr[0] = bfloat(acc[hh][p * 2u] / total);
                            o_ptr[1] = bfloat(acc[hh][p * 2u + 1u] / total);
                        }
                    }
                }
            } else if (FUSE_INV_ROPE != 0 && DPT == 1u) {
                const uint d = ds * uint(PV_SLICE) + j;
                const uint pair_in_head = d >> 1;
                const uint nope_pairs = uint(NOPE_DIM) / 2u;
                const bool is_odd = (j & 1u) != 0u;
                const bool do_rope = pair_in_head >= nope_pairs;
                const float angle = do_rope ? (float(start_pos) * inv_freqs[pair_in_head - nope_pairs]) : 0.0f;
                const float c = do_rope ? cos(angle) : 1.0f;
                const float s = do_rope ? -sin(angle) : 0.0f;
                for (uint hh = 0u; hh < uint(H_PER_T); ++hh) {
                    const float total = denom[w * uint(H_PER_T) + hh];
                    device bfloat* o_ptr = out + (size_t(out_lane) * NUM_HEADS + h_base + hh) * HEAD_DIM + d;
                    const bfloat b = bfloat(acc[hh][0] / total);
                    const float val = float(b);
                    const float other = simd_shuffle_xor(val, 1u);
                    if (do_rope) {
                        const float re = is_odd ? other : val;
                        const float im = is_odd ? val : other;
                        o_ptr[0] = is_odd ? bfloat(re * s + im * c) : bfloat(re * c - im * s);
                    } else {
                        o_ptr[0] = b;
                    }
                }
            } else {
                for (uint hh = 0u; hh < uint(H_PER_T); ++hh) {
                    const float total = denom[w * uint(H_PER_T) + hh];
                    device bfloat* o_ptr = out + (size_t(out_lane) * NUM_HEADS + h_base + hh) * HEAD_DIM +
                                           ds * uint(PV_SLICE) + j * DPT;
                    for (uint i = 0u; i < DPT; ++i) {
                        o_ptr[i] = bfloat(acc[hh][i] / total);
                    }
                }
            }
)metal";

inline std::string sparse_split_select(const char* name, const char* idx_var, int count) {
    std::string expr = name + std::to_string(count - 1);
    for (int n = count - 2; n >= 0; --n) {
        expr = "(" + std::string(idx_var) + " == " + std::to_string(n) + "u ? " + name + std::to_string(n) + " : " +
               expr + ")";
    }
    return std::string("            const auto ") + name + " = " + expr + ";\n";
}

inline const mx::fast::CustomKernelFunction& sparse_split_qk_kernel(int n_swa, int n_glob) {
    if (n_swa + n_glob > kSparseSplitMaxUniqueKvBuffers) {
        throw std::invalid_argument("sparse split QK exceeds the Metal buffer limit");
    }
    static std::mutex mu;
    static std::unordered_map<int, mx::fast::CustomKernelFunction> cache;
    const int key = n_swa * 32 + n_glob;
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;

    std::vector<std::string> inputs;
    inputs.reserve(static_cast<size_t>(3 + n_swa + n_glob));
    inputs.push_back("q_all");
    inputs.push_back("topk_all");
    for (int i = 0; i < n_swa; ++i) inputs.push_back("swa_src" + std::to_string(i));
    for (int i = 0; i < n_glob; ++i) inputs.push_back("global_main" + std::to_string(i));
    inputs.push_back("params");

    std::string source =
        "            const uint vf_lane = threadgroup_position_in_grid.z;\n"
        "            const int topk_stride = params[1];\n"
        "            const uint swa_idx = uint(params[2u + vf_lane * 10u + 8u]);\n"
        "            const uint global_idx = uint(params[2u + vf_lane * 10u + 9u]);\n"
        "            const auto q = q_all + size_t(vf_lane) * NUM_HEADS * HEAD_DIM;\n"
        "            const auto topk_idxs = topk_all + size_t(vf_lane) * size_t(topk_stride);\n";
    source += sparse_split_select("swa_src", "swa_idx", n_swa);
    source += sparse_split_select("global_main", "global_idx", n_glob);
    source += kSparseSplitLaneSetup;
    source += kSparseSplitQkBody;
    const std::string name = "vf_dsv41_sparse_split_qk_" + std::to_string(n_swa) + "_" + std::to_string(n_glob);
    auto [inserted, _] = cache.emplace(
        key, vf::metal_kernel(name, inputs, {"scores", "kv"}, source, quant::kQuantMetalHeader));
    return inserted->second;
}

inline const mx::fast::CustomKernelFunction& sparse_split_pv_kernel(bool simd_pv) {
    const auto make = [](bool simd) {
        std::string source =
            "            const uint vf_lane = threadgroup_position_in_grid.z;\n"
            "            const uint out_lane = vf_lane;\n";
        source += kSparseSplitLaneSetup;
        source += kSparseSplitPvStart;
        source += simd ? kSparseSplitSimdPvBody : kSparseSplitPvBody;
        return vf::metal_kernel(simd ? "vf_dsv41_sparse_simd_pv" : "vf_dsv41_sparse_split_pv",
                                {"scores", "kv", "attn_sink", "params", "inv_freqs"},
                                {"out"}, source, quant::kQuantMetalHeader);
    };
    if (simd_pv) {
        static const auto simd = make(true);
        return simd;
    }
    static const auto kernel = make(false);
    return kernel;
}

inline const mx::fast::CustomKernelFunction& sparse_split_wide_pv_kernel(int num_chunks, bool simd_pv) {
    if (num_chunks < 2 || num_chunks > kSparseSplitMaxWidePvChunks) {
        throw std::invalid_argument("sparse split wide PV chunk count out of range");
    }
    static std::mutex mu;
    static std::unordered_map<int, mx::fast::CustomKernelFunction> cache;
    std::lock_guard<std::mutex> lock(mu);
    const int key = simd_pv ? -num_chunks : num_chunks;
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;

    std::vector<std::string> inputs;
    inputs.reserve(static_cast<size_t>(3 * num_chunks + 3));
    for (int c = 0; c < num_chunks; ++c) inputs.push_back("scores" + std::to_string(c));
    for (int c = 0; c < num_chunks; ++c) inputs.push_back("kv" + std::to_string(c));
    for (int c = 0; c < num_chunks; ++c) inputs.push_back("params" + std::to_string(c));
    inputs.push_back("attn_sink");
    inputs.push_back("chunk_map");
    inputs.push_back("inv_freqs");

    std::string source =
        "            const uint out_lane = threadgroup_position_in_grid.z;\n"
        "            const uint chunk_idx = uint(chunk_map[out_lane * 2u]);\n"
        "            const uint vf_lane = uint(chunk_map[out_lane * 2u + 1u]);\n";
    source += sparse_split_select("scores", "chunk_idx", num_chunks);
    source += sparse_split_select("kv", "chunk_idx", num_chunks);
    source += sparse_split_select("params", "chunk_idx", num_chunks);
    source += kSparseSplitLaneSetup;
    source += kSparseSplitPvStart;
    source += simd_pv ? kSparseSplitSimdPvBody : kSparseSplitPvBody;
    const std::string name = (simd_pv ? "vf_dsv41_sparse_simd_wide_pv_" : "vf_dsv41_sparse_split_wide_pv_") +
                             std::to_string(num_chunks);
    auto [inserted, _] = cache.emplace(
        key, vf::metal_kernel(name, inputs, {"out"}, source, quant::kQuantMetalHeader));
    return inserted->second;
}

inline uint64_t& nax_sparse_split_calls() noexcept {
    thread_local uint64_t calls = 0;
    return calls;
}

inline std::string sparse_split_nax_header() {
    return std::string(quant::kQuantMetalHeader) + R"metal(
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
)metal";
}

inline bool sparse_attn_split_nax_supported(int num_heads, int head_dim, int swa_gs, int global_gs) {
    return num_heads == 64 && head_dim == 512 && swa_gs == 32 && global_gs == 16 &&
           sparse_attn_split_supported(num_heads, head_dim, swa_gs, global_gs) &&
           mx::default_device() == mx::Device::gpu && mx::metal::is_nax_available();
}

struct SparseSplitQkChunk {
    Array scores;
    Array kv;
    Array params;
    int lanes = 0;
};

inline Array make_host_filled_int32(int count, int32_t value) {
    auto buf = mx::allocator::malloc(static_cast<size_t>(count) * sizeof(int32_t));
    auto* ptr = static_cast<int32_t*>(buf.buffer().raw_ptr());
    std::fill(ptr, ptr + count, value);
    return Array(std::move(buf), {count}, mx::int32);
}

inline Array make_host_zero_uint8(int rows, int cols) {
    const size_t nbytes = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    auto buf = mx::allocator::malloc(nbytes);
    std::memset(buf.buffer().raw_ptr(), 0, nbytes);
    return Array(std::move(buf), {rows, cols}, mx::uint8);
}

inline std::vector<SparseSplitQkChunk> sparse_attn_split_qk_chunks(std::span<const SparseAttnLane> lanes,
                                                                   int swa_gs,
                                                                   int global_gs,
                                                                   const Array* q_batched = nullptr,
                                                                   const Array* topk_batched = nullptr) {
    if (lanes.empty()) throw std::invalid_argument("sparse_attn_split_gpu requires lanes");
    const int total_lanes = static_cast<int>(lanes.size());
    std::optional<Array> q_batched_cont;
    if (q_batched != nullptr) {
        if (q_batched->ndim() != 3 || q_batched->shape(0) != total_lanes) {
            throw std::invalid_argument("sparse_attn_split_gpu q_batched shape mismatch");
        }
        q_batched_cont = mx::contiguous(q_batched->dtype() == mx::bfloat16
                                            ? *q_batched
                                            : mx::astype(*q_batched, mx::bfloat16));
    }
    std::optional<Array> topk_batched_cont;
    if (topk_batched != nullptr) {
        if (topk_batched->ndim() != 2 || topk_batched->shape(0) != total_lanes) {
            throw std::invalid_argument("sparse_attn_split_gpu topk_batched shape mismatch");
        }
        topk_batched_cont = mx::contiguous(topk_batched->dtype() == mx::int32
                                               ? *topk_batched
                                               : mx::astype(*topk_batched, mx::int32));
    }

    const int num_heads = q_batched_cont ? q_batched_cont->shape(1) : lanes[0].q.shape(1);
    const int head_dim = q_batched_cont ? q_batched_cont->shape(2) : lanes[0].q.shape(2);
    const int swa_stride = lanes[0].swa_src.shape(1);
    const int main_stride = lanes[0].global_main.shape(1);
    if (!sparse_attn_split_supported(num_heads, head_dim, swa_gs, global_gs)) {
        throw std::invalid_argument("sparse_attn_split_gpu does not support this geometry");
    }

    // Stream 8-row sub-tiles over an adaptive QK_TILE so single-lane stays wide
    // while larger cohorts reuse Q across up to 64 slots.
    const int qk_tile = total_lanes <= 1 ? 8 : total_lanes < 4 ? 16 : total_lanes <= 16 ? 32 : 64;

    // Count the minimum number of chunks required by the lane and KV-buffer limits, then balance
    // lanes evenly across chunks (ceil(remaining_lanes / remaining_chunks)).
    int min_chunks = 0;
    {
        size_t p = 0;
        while (p < lanes.size()) {
            std::unordered_map<std::uintptr_t, int32_t> swa_seen;
            std::unordered_map<std::uintptr_t, int32_t> glob_seen;
            size_t e = p;
            while (e < lanes.size() && (e - p) < static_cast<size_t>(kSparseSplitMaxLanes)) {
                const auto sid = lanes[e].swa_src.id();
                const auto gid = lanes[e].global_main.id();
                const int add_s = swa_seen.count(sid) ? 0 : 1;
                const int add_g = glob_seen.count(gid) ? 0 : 1;
                if (static_cast<int>(swa_seen.size() + glob_seen.size()) + add_s + add_g >
                    kSparseSplitMaxUniqueKvBuffers) {
                    break;
                }
                swa_seen.emplace(sid, 0);
                glob_seen.emplace(gid, 0);
                ++e;
            }
            ++min_chunks;
            p = e;
        }
    }

    std::vector<SparseSplitQkChunk> chunks;
    size_t i = 0;
    while (i < lanes.size()) {
        // Deduplicate swa_src and global_main by array identity so cohort verification rows
        // belonging to the same session share one buffer binding each.
        const int rem_chunks = std::max(1, min_chunks - static_cast<int>(chunks.size()));
        const size_t rem_lanes = lanes.size() - i;
        const size_t target_lanes = std::min(
            static_cast<size_t>(kSparseSplitMaxLanes),
            (rem_lanes + static_cast<size_t>(rem_chunks) - 1u) / static_cast<size_t>(rem_chunks));
        std::vector<Array> uniq_swa;
        std::vector<Array> uniq_global;
        std::vector<int32_t> lane_swa_idx;
        std::vector<int32_t> lane_global_idx;
        std::unordered_map<std::uintptr_t, int32_t> swa_map;
        std::unordered_map<std::uintptr_t, int32_t> global_map;
        size_t end = i;
        while (end < lanes.size() && (end - i) < target_lanes) {
            const auto swa_id = lanes[end].swa_src.id();
            const auto glob_id = lanes[end].global_main.id();
            const int add_swa = swa_map.count(swa_id) ? 0 : 1;
            const int add_glob = global_map.count(glob_id) ? 0 : 1;
            if (static_cast<int>(uniq_swa.size() + uniq_global.size()) + add_swa + add_glob >
                kSparseSplitMaxUniqueKvBuffers) {
                break;
            }
            int32_t s_idx = 0;
            if (auto it = swa_map.find(swa_id); it != swa_map.end()) {
                s_idx = it->second;
            } else {
                s_idx = static_cast<int32_t>(uniq_swa.size());
                swa_map.emplace(swa_id, s_idx);
                uniq_swa.push_back(lanes[end].swa_src);
            }
            int32_t g_idx = 0;
            if (auto it = global_map.find(glob_id); it != global_map.end()) {
                g_idx = it->second;
            } else {
                g_idx = static_cast<int32_t>(uniq_global.size());
                global_map.emplace(glob_id, g_idx);
                uniq_global.push_back(lanes[end].global_main);
            }
            lane_swa_idx.push_back(s_idx);
            lane_global_idx.push_back(g_idx);
            ++end;
        }

        const auto sub = lanes.subspan(i, end - i);
        const int n = static_cast<int>(sub.size());
        std::vector<int32_t> pvals(2 + static_cast<size_t>(n) * kSparseSplitLaneParams);
        int max_blocks = 1;
        int topk_stride = 64;
        bool any_has_global = false;
        for (int k = 0; k < n; ++k) {
            const auto& l = sub[static_cast<size_t>(k)];
            if ((!q_batched_cont && (l.q.shape(0) != 1 || l.q.shape(1) != num_heads || l.q.shape(2) != head_dim)) ||
                l.swa_src.shape(1) != swa_stride || l.global_main.shape(1) != main_stride ||
                (!topk_batched_cont && l.topk_idxs.shape(0) != 1)) {
                throw std::invalid_argument("sparse_attn_split_gpu lanes must share one single-row geometry");
            }
            if (l.has_global) any_has_global = true;
            const int topk_k = topk_batched_cont ? topk_batched_cont->shape(1) : l.topk_idxs.shape(1);
            topk_stride = std::max(topk_stride, topk_k);
            const int swa_slots = (l.start_pos == 0) ? std::min(1, l.window_size) : l.window_size;
            const int total_slots = swa_slots + (l.has_global ? topk_k : 0);
            max_blocks = std::max(max_blocks, (total_slots + 63) / 64);
            int32_t* lp = pvals.data() + 2 + static_cast<size_t>(k) * kSparseSplitLaneParams;
            lp[0] = l.start_pos;
            lp[1] = l.window_size;
            lp[2] = l.ring_size;
            lp[3] = l.swa_valid_start;
            lp[4] = l.swa_base;
            lp[5] = l.use_ring ? 1 : 0;
            lp[6] = l.has_global ? 1 : 0;
            lp[7] = topk_k;
            lp[8] = lane_swa_idx[static_cast<size_t>(k)];
            lp[9] = lane_global_idx[static_cast<size_t>(k)];
        }
        const int score_stride = max_blocks * 64;

        // Bind Q directly from q_batched when available (zero-copy slice), otherwise pack per-lane Q.
        Array q_all = q_batched_cont
                          ? mx::contiguous(mx::slice(*q_batched_cont, {static_cast<int>(i), 0, 0},
                                                     {static_cast<int>(end), num_heads, head_dim}))
                          : (n == 1) ? mx::contiguous(sub[0].q)
                                     : [&] {
                                           std::vector<Array> qs;
                                           qs.reserve(static_cast<size_t>(n));
                                           for (int k = 0; k < n; ++k) qs.push_back(sub[static_cast<size_t>(k)].q);
                                           return mx::contiguous(mx::concatenate(qs, 0));
                                       }();

        // When no lane in this chunk uses global slots, share one host-allocated placeholder buffer
        // with zero GPU full/concatenate dispatches.
        Array topk_all = [&] {
            if (!any_has_global) {
                topk_stride = 0;
                return make_host_filled_int32(64, -1);
            }
            if (topk_batched_cont) {
                const int topk_w = topk_batched_cont->shape(1);
                Array sliced = mx::contiguous(
                    mx::slice(*topk_batched_cont, {static_cast<int>(i), 0}, {static_cast<int>(end), topk_w}));
                if (n * topk_w >= 64) {
                    topk_stride = topk_w;
                    return sliced;
                }
                topk_stride = 64;
                return mx::contiguous(
                    mx::concatenate({std::move(sliced), mx::full({n, 64 - topk_w}, -1, mx::int32)}, 1));
            }
            std::vector<Array> topk_inputs;
            topk_inputs.reserve(static_cast<size_t>(n));
            for (int k = 0; k < n; ++k) {
                const Array& topk = sub[static_cast<size_t>(k)].topk_idxs;
                const int topk_k = topk.shape(1);
                topk_inputs.push_back(topk_k == topk_stride
                                          ? mx::contiguous(topk)
                                          : mx::concatenate({topk, mx::full({1, topk_stride - topk_k}, -1, mx::int32)}, 1));
            }
            return (n == 1) ? topk_inputs[0] : mx::contiguous(mx::concatenate(topk_inputs, 0));
        }();

        pvals[0] = score_stride;
        pvals[1] = topk_stride;
        auto pbuf = mx::allocator::malloc(pvals.size() * sizeof(int32_t));
        std::memcpy(pbuf.buffer().raw_ptr(), pvals.data(), pvals.size() * sizeof(int32_t));
        Array params(std::move(pbuf), {static_cast<int>(pvals.size())}, mx::int32);

        const std::vector<std::pair<std::string, mx::fast::TemplateArg>> qk_tmpl{
            {"HEAD_DIM", head_dim}, {"NUM_HEADS", num_heads}, {"D_PER_T", head_dim / 64},
            {"SWA_STRIDE", swa_stride}, {"MAIN_STRIDE", main_stride},
            {"SWA_GS", swa_gs}, {"GLOBAL_GS", global_gs}, {"QK_TILE", qk_tile}};

        std::vector<Array> qk_inputs;
        qk_inputs.push_back(std::move(q_all));
        qk_inputs.push_back(std::move(topk_all));
        const int swa_slots = cohort_bind_slots(static_cast<int>(uniq_swa.size()));
        const int global_slots = cohort_bind_slots(static_cast<int>(uniq_global.size()));
        uniq_swa.resize(static_cast<size_t>(swa_slots), Array(uniq_swa.back()));
        uniq_global.resize(static_cast<size_t>(global_slots), Array(uniq_global.back()));
        // The Metal kernel packs strided inputs at evaluation time. Row-contiguous
        // views can bind their backing buffers directly, including those with slack.
        qk_inputs.insert(qk_inputs.end(), uniq_swa.begin(), uniq_swa.end());
        qk_inputs.insert(qk_inputs.end(), uniq_global.begin(), uniq_global.end());
        qk_inputs.push_back(params);
        auto qk = sparse_split_qk_kernel(swa_slots, global_slots)(
            qk_inputs, {{n, num_heads, score_stride}, {n, score_stride, head_dim}},
            {mx::float32, mx::bfloat16},
            {static_cast<uint32_t>(score_stride / qk_tile) * 512u, 1u, static_cast<uint32_t>(n)},
            {512u, 1u, 1u}, qk_tmpl, std::nullopt, false, {});
        chunks.push_back(SparseSplitQkChunk{std::move(qk[0]), std::move(qk[1]), std::move(params), n});
        i = end;
    }
    return chunks;
}

struct SparseSplitPvLayout {
    bool simd;
    int slice;
    int heads_per_thread;
};

inline SparseSplitPvLayout sparse_split_pv_layout(int rows, int heads, int dim, bool wide) {
    if (wide && heads == 64 && dim == 512 && rows >= 4) return {true, 128, 4};

    // Below four rows, sharing V across all 64 heads saves reads but launches fewer groups.
    // Keep 16-head groups when they fit within 1.6 groups per core.
    // VESPERFORGE_DSV41_SPLIT_PV_ALL_HEADS=0 forces 16 heads and =1 forces all heads here.
    if (wide && rows < 4 && heads == 64 && dim % 256 == 0) {
        const auto* value = std::getenv("VESPERFORGE_DSV41_SPLIT_PV_ALL_HEADS");
        const int groups = rows * (heads / 16) * (dim / 128);
        const int cores = device_gpu_cores();
        bool all = cores <= 0 || 5 * groups > 8 * cores;
        if (value && std::string_view(value) == "0") all = false;
        if (value && std::string_view(value) == "1") all = true;
        if (all) return {false, rows == 1 ? 128 : 256, 8};
    }
    const int slice = wide && rows >= 4 && dim % 256 == 0 ? 256 : dim % 128 == 0 ? 128 : 64;
    return {false, slice, wide && heads % 16 == 0 ? 2 : 1};
}

inline Array sparse_attn_split_pv_chunks(std::span<const SparseSplitQkChunk> chunks,
                                         const Array& attn_sink,
                                         int num_heads,
                                         int head_dim,
                                         bool wide_pv,
                                         const Array* inv_freqs = nullptr,
                                         int rope_dim = 0) {
    if (chunks.empty()) throw std::invalid_argument("sparse_attn_split_pv_chunks requires chunks");
    int total_lanes = 0;
    for (const auto& c : chunks) total_lanes += c.lanes;
    const auto [simd_pv, pv_slice, h_per_t] = sparse_split_pv_layout(total_lanes, num_heads, head_dim, wide_pv);
    const int heads_per_tg = (simd_pv ? 4 : 8) * h_per_t;
    const uint32_t tg_threads = simd_pv ? 128u : 512u;
    const bool fuse_inv_rope = (inv_freqs != nullptr && rope_dim > 0);
    if (fuse_inv_rope && ((rope_dim % 2) != 0 || rope_dim > head_dim)) {
        throw std::invalid_argument("sparse_attn_split_pv_chunks invalid rope_dim");
    }
    const int nope_dim = fuse_inv_rope ? (head_dim - rope_dim) : head_dim;
    const std::vector<std::pair<std::string, mx::fast::TemplateArg>> pv_tmpl{
        {"HEAD_DIM", head_dim}, {"NUM_HEADS", num_heads}, {"PV_SLICE", pv_slice},
        {"H_PER_T", h_per_t}, {"FUSE_INV_ROPE", fuse_inv_rope ? 1 : 0}, {"NOPE_DIM", nope_dim}};
    const Array sink_f32 = mx::contiguous(mx::astype(attn_sink, mx::float32));
    const Array inv_freqs_f32 =
        fuse_inv_rope ? mx::contiguous(mx::astype(*inv_freqs, mx::float32)) : sink_f32;

    auto run_single = [&](const SparseSplitQkChunk& c) {
        const auto& kernel = sparse_split_pv_kernel(simd_pv);
        return kernel(
            {c.scores, c.kv, sink_f32, c.params, inv_freqs_f32},
            {{c.lanes, num_heads, head_dim}}, {mx::bfloat16},
            {static_cast<uint32_t>(head_dim / pv_slice) * tg_threads,
             static_cast<uint32_t>(num_heads / heads_per_tg), static_cast<uint32_t>(c.lanes)},
            {tg_threads, 1u, 1u}, pv_tmpl, std::nullopt, false, {})[0];
    };

    if (chunks.size() == 1) {
        return run_single(chunks[0]);
    }
    if (!wide_pv) {
        std::vector<Array> parts;
        parts.reserve(chunks.size());
        for (const auto& c : chunks) parts.push_back(run_single(c));
        return mx::concatenate(parts, 0);
    }

    std::vector<Array> wide_parts;
    size_t c0 = 0;
    while (c0 < chunks.size()) {
        const size_t c_count = std::min(chunks.size() - c0, static_cast<size_t>(kSparseSplitMaxWidePvChunks));
        if (c_count == 1) {
            wide_parts.push_back(run_single(chunks[c0]));
            ++c0;
            continue;
        }
        int batch_lanes = 0;
        for (size_t c = 0; c < c_count; ++c) batch_lanes += chunks[c0 + c].lanes;
        std::vector<int32_t> cmap;
        cmap.reserve(static_cast<size_t>(batch_lanes) * 2u);
        for (size_t c = 0; c < c_count; ++c) {
            for (int l = 0; l < chunks[c0 + c].lanes; ++l) {
                cmap.push_back(static_cast<int32_t>(c));
                cmap.push_back(l);
            }
        }
        auto mbuf = mx::allocator::malloc(cmap.size() * sizeof(int32_t));
        std::memcpy(mbuf.buffer().raw_ptr(), cmap.data(), cmap.size() * sizeof(int32_t));
        Array chunk_map(std::move(mbuf), {static_cast<int>(cmap.size())}, mx::int32);

        std::vector<Array> inputs;
        inputs.reserve(c_count * 3u + 3u);
        for (size_t c = 0; c < c_count; ++c) inputs.push_back(chunks[c0 + c].scores);
        for (size_t c = 0; c < c_count; ++c) inputs.push_back(chunks[c0 + c].kv);
        for (size_t c = 0; c < c_count; ++c) inputs.push_back(chunks[c0 + c].params);
        inputs.push_back(sink_f32);
        inputs.push_back(std::move(chunk_map));
        inputs.push_back(inv_freqs_f32);
        const auto& wide_kernel = sparse_split_wide_pv_kernel(static_cast<int>(c_count), simd_pv);
        wide_parts.push_back(wide_kernel(
            inputs, {{batch_lanes, num_heads, head_dim}}, {mx::bfloat16},
            {static_cast<uint32_t>(head_dim / pv_slice) * tg_threads,
             static_cast<uint32_t>(num_heads / heads_per_tg), static_cast<uint32_t>(batch_lanes)},
            {tg_threads, 1u, 1u}, pv_tmpl, std::nullopt, false, {})[0]);
        c0 += c_count;
    }
    return wide_parts.size() == 1 ? std::move(wide_parts[0]) : mx::concatenate(wide_parts, 0);
}

// Single-pass online softmax Metal 4 NAX decode sparse attention kernel for H=64, D=512.
// Eight SIMD groups split HEAD_DIM into BD=64 slices, load and dequantize BK=16 KV slots per
// group with byte-aligned safe loads, reduce QK partial scores in parallel (2 heads per SG),
// keep FP32 softmax probabilities through PV, and fuse inverse partial RoPE on the RoPE slice
// by reusing kv_slice[sg] as staging storage (24,672 bytes TG SRAM total, < 32 KiB).
inline constexpr int kSparseDecodeNaxMaxUniqueKvBuffers = 24;

inline constexpr const char* kSparseDecodeNaxBody = R"metal(
#if __METAL_VERSION__ >= 400
            using namespace mpp::tensor_ops;
            using Extents = metal::dextents<int32_t, 2>;
            using Strides = metal::array<int32_t, 2>;
            using DevBf = metal::tensor<device bfloat, Extents, metal::tensor_inline>;
            using ShBf = metal::tensor<threadgroup bfloat, Extents, metal::tensor_inline>;
            using ShFloat = metal::tensor<threadgroup float, Extents, metal::tensor_inline>;

            constexpr int H = 16, BK = 16, BD = 64, QK_K = 64;
            constexpr auto mode = matmul2d_descriptor::mode::multiply_accumulate;
            constexpr auto qk_desc = matmul2d_descriptor(H, BK, QK_K, false, true, false, mode);
            constexpr auto pv_desc = matmul2d_descriptor(H, BD, BK, false, false, false, mode);
            matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
            matmul2d<pv_desc, metal::execution_simdgroup> pv_op;

            const int h0 = int(threadgroup_position_in_grid.y) * H;
            const int sg = int(simdgroup_index_in_threadgroup);
            const int lane = int(thread_index_in_simdgroup);
            const int d_base = sg * BD;
            const int h_base = sg * 2;
            const auto row_idxs = topk_idxs;
            const float sm_scale = rsqrt(float(HEAD_DIM));
            (void)score_stride;

            alignas(16) threadgroup bfloat kv_slice[8][BK][BD];
            threadgroup float partial_scores[7][H][BK];
            threadgroup float prob[H][BK];
            threadgroup float alpha_sh[H];
            threadgroup uint rescale_sg[8];
            static_assert(sizeof(kv_slice) + sizeof(partial_scores) + sizeof(prob) +
                          sizeof(alpha_sh) + sizeof(rescale_sg) < 32 * 1024);

            auto q_ct = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
            auto o_acc = pv_op.template get_destination_cooperative_tensor<ShFloat, ShBf, float>();
            auto score = qk_op.template get_destination_cooperative_tensor<DevBf, ShBf, float>();

            #pragma clang loop unroll(full)
            for (uint16_t e = 0; e < q_ct.get_capacity(); ++e) {
                if (q_ct.is_valid_element(e)) {
                    const auto xy = q_ct.get_multidimensional_index(e);
                    const int head = h0 + int(xy[1]);
                    q_ct[e] = q[size_t(head) * HEAD_DIM + size_t(d_base + int(xy[0]))];
                }
            }
            #pragma clang loop unroll(full)
            for (uint16_t e = 0; e < o_acc.get_capacity(); ++e) {
                o_acc[e] = 0.0f;
            }

            // Two 16-lane halves per SIMD group reduce two heads in parallel over BK=16 keys.
            const int sub_half = lane >> 4;
            const int kl = lane & 15;
            float scores_max = -INFINITY;
            float sum_exp = 0.0f;

            ShBf kv_view(&kv_slice[sg][0][0], Extents(BD, BK), Strides{1, BD});
            ShFloat probabilities(&prob[0][0], Extents(BK, H), Strides{1, BK});

            const int r = kl;
            const int c_off = sub_half * 32;
            const int d_off = d_base + c_off;
            auto dst4 = reinterpret_cast<threadgroup bfloat4*>(&kv_slice[sg][r][c_off]);
            for (int blk = 0; blk < total_slots; blk += BK) {
                const int sub_n = min(BK, total_slots - blk);
                if (blk + sub_n <= swa_slots &&
                    (swa_origin + blk + sub_n - 1 < swa_valid_start || swa_origin + blk > abs_pos)) {
                    continue;
                }
                bool valid = false;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (r < sub_n) {
                    const int slot = blk + r;
                    if (slot < swa_slots) {
                        const int kp = swa_origin + slot;
                        if (kp >= swa_valid_start && kp <= abs_pos) {
                            valid = true;
                            const int row_idx = (use_ring != 0) ? (kp % ring_size) : (kp - swa_base);
                            const auto row = swa_src + size_t(row_idx) * SWA_STRIDE;
                            const float scale = dsv41_ue8m0_to_f32(row[HEAD_DIM + (d_off >> 5)]);
                            const auto src4 = reinterpret_cast<const device packed_uchar4*>(row + d_off);
                            #pragma unroll
                            for (int v = 0; v < 8; ++v) {
                                const uchar4 b = uchar4(src4[v]);
                                dst4[v] = bfloat4(
                                    bfloat(dsv41_e4m3fn_to_f32(b.x) * scale),
                                    bfloat(dsv41_e4m3fn_to_f32(b.y) * scale),
                                    bfloat(dsv41_e4m3fn_to_f32(b.z) * scale),
                                    bfloat(dsv41_e4m3fn_to_f32(b.w) * scale));
                            }
                        }
                    } else {
                        const int g = row_idxs[slot - swa_slots];
                        if (g >= 0) {
                            valid = true;
                            const auto row = global_main + size_t(g) * MAIN_STRIDE;
                            const uchar2 sc2 = uchar2(*reinterpret_cast<const device packed_uchar2*>(
                                row + HEAD_DIM / 2 + (d_off >> 4)));
                            const float sc0 = dsv41_e4m3fn_to_f32(sc2.x);
                            const float sc1 = dsv41_e4m3fn_to_f32(sc2.y);
                            const auto pk_ptr = row + (d_off >> 1);
                            uint words[4];
                            if ((reinterpret_cast<uintptr_t>(pk_ptr) & 15u) == 0u) {
                                const uint4 pk = *reinterpret_cast<const device uint4*>(pk_ptr);
                                words[0] = pk.x; words[1] = pk.y; words[2] = pk.z; words[3] = pk.w;
                            } else {
                                const auto pk4 = reinterpret_cast<const device packed_uchar4*>(pk_ptr);
                                #pragma unroll
                                for (int w = 0; w < 4; ++w) {
                                    words[w] = as_type<uint>(uchar4(pk4[w]));
                                }
                            }
                            #pragma unroll
                            for (int w = 0; w < 4; ++w) {
                                const float sc = w < 2 ? sc0 : sc1;
                                const uint u = words[w];
                                dst4[w * 2] = bfloat4(
                                    bfloat(dsv41_e2m1fn_to_f32(u & 0xFu) * sc),
                                    bfloat(dsv41_e2m1fn_to_f32((u >> 4) & 0xFu) * sc),
                                    bfloat(dsv41_e2m1fn_to_f32((u >> 8) & 0xFu) * sc),
                                    bfloat(dsv41_e2m1fn_to_f32((u >> 12) & 0xFu) * sc));
                                dst4[w * 2 + 1] = bfloat4(
                                    bfloat(dsv41_e2m1fn_to_f32((u >> 16) & 0xFu) * sc),
                                    bfloat(dsv41_e2m1fn_to_f32((u >> 20) & 0xFu) * sc),
                                    bfloat(dsv41_e2m1fn_to_f32((u >> 24) & 0xFu) * sc),
                                    bfloat(dsv41_e2m1fn_to_f32((u >> 28) & 0xFu) * sc));
                            }
                        }
                    }
                }
                // valid depends only on (vf_lane, blk, r), so simd_any(valid) is uniform across all 8 SIMD groups.
                if (!simd_any(valid)) {
                    continue;
                }
                if (!valid) {
                    #pragma unroll
                    for (int v = 0; v < 8; ++v) {
                        dst4[v] = bfloat4(bfloat(0.0f));
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                #pragma clang loop unroll(full)
                for (uint16_t e = 0; e < score.get_capacity(); ++e) {
                    score[e] = 0.0f;
                }
                qk_op.run(q_ct, kv_view, score);
                #pragma clang loop unroll(full)
                for (uint16_t e = 0; e < score.get_capacity(); ++e) {
                    if (score.is_valid_element(e)) {
                        const auto xy = score.get_multidimensional_index(e);
                        const int h = int(xy[1]);
                        const int owner = h >> 1;
                        if (sg != owner) {
                            const int slot = sg < owner ? sg : sg - 1;
                            partial_scores[slot][h][xy[0]] = score[e];
                        }
                    }
                }
                // Barrier 1 retires the prior tile's PV reads of prob/alpha_sh and publishes partial_scores.
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma clang loop unroll(full)
                for (uint16_t e = 0; e < score.get_capacity(); ++e) {
                    if (score.is_valid_element(e)) {
                        const auto xy = score.get_multidimensional_index(e);
                        const int h = int(xy[1]);
                        if ((h >> 1) == sg) {
                            const int k = int(xy[0]);
                            const float lower = (score[e] + partial_scores[0][h][k]) +
                                                (partial_scores[1][h][k] + partial_scores[2][h][k]);
                            const float upper = (partial_scores[3][h][k] + partial_scores[4][h][k]) +
                                                (partial_scores[5][h][k] + partial_scores[6][h][k]);
                            prob[h][k] = lower + upper;
                        }
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                const int h = h_base + sub_half;
                const float logit = valid ? prob[h][kl] * sm_scale : -INFINITY;
                float m = logit;
                m = max(m, simd_shuffle_xor(m, ushort(1)));
                m = max(m, simd_shuffle_xor(m, ushort(2)));
                m = max(m, simd_shuffle_xor(m, ushort(4)));
                m = max(m, simd_shuffle_xor(m, ushort(8)));
                const float next = max(scores_max, m);
                const bool empty = (next == -INFINITY);
                const float keep = empty ? 1.0f : exp(scores_max - next);
                // A live NaN can leave the max reduction at negative infinity.
                const float p = (!valid || (empty && logit == -INFINITY))
                    ? 0.0f : exp(logit - next);
                // Keep the numerator weights as precise as the softmax mass.
                prob[h][kl] = p;
                float mass = p;
                mass += simd_shuffle_xor(mass, ushort(1));
                mass += simd_shuffle_xor(mass, ushort(2));
                mass += simd_shuffle_xor(mass, ushort(4));
                mass += simd_shuffle_xor(mass, ushort(8));
                scores_max = next;
                sum_exp = sum_exp * keep + mass;
                if (kl == 0) {
                    alpha_sh[h] = keep;
                }
                const bool sg_need_rescale = simd_any(keep != 1.0f);
                if (lane == 0) {
                    rescale_sg[sg] = sg_need_rescale ? 1u : 0u;
                }
                // Barrier 2 retires softmax reads of partial_scores and publishes prob/alpha_sh for PV.
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if ((rescale_sg[0] | rescale_sg[1] | rescale_sg[2] | rescale_sg[3] |
                     rescale_sg[4] | rescale_sg[5] | rescale_sg[6] | rescale_sg[7]) != 0u) {
                    #pragma clang loop unroll(full)
                    for (uint16_t e = 0; e < o_acc.get_capacity(); ++e) {
                        if (o_acc.is_valid_element(e)) {
                            o_acc[e] *= alpha_sh[o_acc.get_multidimensional_index(e)[1]];
                        }
                    }
                }
                pv_op.run(probabilities, kv_view, o_acc);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (kl == 0) {
                const int h = h_base + sub_half;
                const float sink = attn_sink[h0 + h];
                // The sink adds softmax mass with a zero value vector.
                float inv_sum = 0.0f;
                if (scores_max > -INFINITY && sum_exp > 0.0f) {
                    const float pivot = max(scores_max, sink);
                    const float scale = exp(scores_max - pivot);
                    inv_sum = scale / (sum_exp * scale + exp(sink - pivot));
                }
                alpha_sh[h] = inv_sum;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (FUSE_INV_ROPE != 0 && (d_base + BD) > NOPE_DIM) {
                // Reuse kv_slice[sg][H][BD] (private to this SIMD group) as BF16 staging storage.
                #pragma clang loop unroll(full)
                for (uint16_t e = 0; e < o_acc.get_capacity(); ++e) {
                    if (o_acc.is_valid_element(e)) {
                        const auto xy = o_acc.get_multidimensional_index(e);
                        const int h = int(xy[1]);
                        kv_slice[sg][h][int(xy[0])] = bfloat(o_acc[e] * alpha_sh[h]);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                const int pair_in_head = (d_base >> 1) + lane;
                const int nope_pairs = NOPE_DIM >> 1;
                const bool do_rope = pair_in_head >= nope_pairs;
                const float angle = do_rope ? (float(start_pos) * inv_freqs[pair_in_head - nope_pairs]) : 0.0f;
                const float c = do_rope ? cos(angle) : 1.0f;
                const float s = do_rope ? -sin(angle) : 0.0f;
                for (int hh = 0; hh < H; ++hh) {
                    device bfloat* o_ptr =
                        out + (size_t(vf_lane) * NUM_HEADS + size_t(h0 + hh)) * HEAD_DIM + size_t(d_base + lane * 2);
                    const bfloat b0 = kv_slice[sg][hh][lane * 2];
                    const bfloat b1 = kv_slice[sg][hh][lane * 2 + 1];
                    if (do_rope) {
                        const float re = float(b0);
                        const float im = float(b1);
                        o_ptr[0] = bfloat(re * c - im * s);
                        o_ptr[1] = bfloat(re * s + im * c);
                    } else {
                        o_ptr[0] = b0;
                        o_ptr[1] = b1;
                    }
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint16_t e = 0; e < o_acc.get_capacity(); ++e) {
                    if (o_acc.is_valid_element(e)) {
                        const auto xy = o_acc.get_multidimensional_index(e);
                        const int h = int(xy[1]);
                        const size_t off = (size_t(vf_lane) * NUM_HEADS + size_t(h0 + h)) * HEAD_DIM;
                        out[off + size_t(d_base + int(xy[0]))] = bfloat(o_acc[e] * alpha_sh[h]);
                    }
                }
            }
#endif
)metal";

inline const mx::fast::CustomKernelFunction& sparse_decode_nax_kernel(int n_swa, int n_glob) {
    if (n_swa + n_glob > kSparseDecodeNaxMaxUniqueKvBuffers) {
        throw std::invalid_argument("sparse decode NAX exceeds the Metal buffer limit");
    }
    static std::mutex mu;
    static std::unordered_map<int, mx::fast::CustomKernelFunction> cache;
    const int key = n_swa * 32 + n_glob;
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;

    std::vector<std::string> inputs;
    inputs.reserve(static_cast<size_t>(5 + n_swa + n_glob));
    inputs.push_back("q_all");
    inputs.push_back("topk_all");
    for (int i = 0; i < n_swa; ++i) inputs.push_back("swa_src" + std::to_string(i));
    for (int i = 0; i < n_glob; ++i) inputs.push_back("global_main" + std::to_string(i));
    inputs.push_back("attn_sink");
    inputs.push_back("inv_freqs");
    inputs.push_back("params");

    std::string source =
        "            const uint vf_lane = threadgroup_position_in_grid.z;\n"
        "            const int topk_stride = params[1];\n"
        "            const uint swa_idx = uint(params[2u + vf_lane * 10u + 8u]);\n"
        "            const uint global_idx = uint(params[2u + vf_lane * 10u + 9u]);\n"
        "            const auto q = q_all + size_t(vf_lane) * NUM_HEADS * HEAD_DIM;\n"
        "            const auto topk_idxs = topk_all + size_t(vf_lane) * size_t(topk_stride);\n";
    source += sparse_split_select("swa_src", "swa_idx", n_swa);
    source += sparse_split_select("global_main", "global_idx", n_glob);
    source += kSparseSplitLaneSetup;
    source += kSparseDecodeNaxBody;
    const std::string name =
        "vf_dsv41_sparse_decode_nax_" + std::to_string(n_swa) + "_" + std::to_string(n_glob);
    auto [inserted, _] = cache.emplace(
        key, vf::metal_kernel(name, inputs, {"out"}, source, sparse_split_nax_header()));
    return inserted->second;
}

inline Array sparse_attn_decode_nax_gpu(std::span<const SparseAttnLane> lanes,
                                        const Array& attn_sink,
                                        int swa_gs,
                                        int global_gs,
                                        const Array* q_batched = nullptr,
                                        const Array* topk_batched = nullptr,
                                        const Array* inv_freqs = nullptr,
                                        int rope_dim = 0) {
    if (lanes.empty()) throw std::invalid_argument("sparse_attn_decode_nax_gpu requires lanes");
    const int total_lanes = static_cast<int>(lanes.size());
    std::optional<Array> q_batched_cont;
    if (q_batched != nullptr) {
        if (q_batched->ndim() != 3 || q_batched->shape(0) != total_lanes) {
            throw std::invalid_argument("sparse_attn_decode_nax_gpu q_batched shape mismatch");
        }
        q_batched_cont = mx::contiguous(q_batched->dtype() == mx::bfloat16
                                            ? *q_batched
                                            : mx::astype(*q_batched, mx::bfloat16));
    }
    std::optional<Array> topk_batched_cont;
    if (topk_batched != nullptr) {
        if (topk_batched->ndim() != 2 || topk_batched->shape(0) != total_lanes) {
            throw std::invalid_argument("sparse_attn_decode_nax_gpu topk_batched shape mismatch");
        }
        topk_batched_cont = mx::contiguous(topk_batched->dtype() == mx::int32
                                               ? *topk_batched
                                               : mx::astype(*topk_batched, mx::int32));
    }

    const int num_heads = q_batched_cont ? q_batched_cont->shape(1) : lanes[0].q.shape(1);
    const int head_dim = q_batched_cont ? q_batched_cont->shape(2) : lanes[0].q.shape(2);
    const int swa_stride = lanes[0].swa_src.shape(1);
    const int main_stride = lanes[0].global_main.shape(1);
    if (!sparse_attn_split_nax_supported(num_heads, head_dim, swa_gs, global_gs)) {
        throw std::invalid_argument("sparse_attn_decode_nax_gpu does not support this geometry");
    }
    const bool fuse_inv_rope = (inv_freqs != nullptr && rope_dim > 0);
    if (fuse_inv_rope && ((rope_dim % 2) != 0 || rope_dim > head_dim)) {
        throw std::invalid_argument("sparse_attn_decode_nax_gpu invalid rope_dim");
    }
    const int nope_dim = fuse_inv_rope ? (head_dim - rope_dim) : head_dim;
    const Array sink_f32 =
        mx::contiguous(attn_sink.dtype() == mx::float32 ? attn_sink : mx::astype(attn_sink, mx::float32));
    const Array inv_freqs_f32 = fuse_inv_rope
                                    ? mx::contiguous(inv_freqs->dtype() == mx::float32
                                                         ? *inv_freqs
                                                         : mx::astype(*inv_freqs, mx::float32))
                                    : sink_f32;

    auto find_or_check = [](const std::uintptr_t* ids, int count, std::uintptr_t id) -> int {
        for (int idx = 0; idx < count; ++idx) {
            if (ids[idx] == id) return idx;
        }
        return -1;
    };

    // Count minimum chunks required by the Metal buffer limit, then balance lanes evenly.
    int min_chunks = 0;
    {
        size_t p = 0;
        while (p < lanes.size()) {
            std::array<std::uintptr_t, kSparseDecodeNaxMaxUniqueKvBuffers> swa_ids{};
            std::array<std::uintptr_t, kSparseDecodeNaxMaxUniqueKvBuffers> glob_ids{};
            int n_swa = 0, n_glob = 0;
            size_t e = p;
            while (e < lanes.size()) {
                const auto sid = lanes[e].swa_src.id();
                const auto gid = lanes[e].global_main.id();
                const int add_s = find_or_check(swa_ids.data(), n_swa, sid) >= 0 ? 0 : 1;
                const int add_g = find_or_check(glob_ids.data(), n_glob, gid) >= 0 ? 0 : 1;
                if (n_swa + n_glob + add_s + add_g > kSparseDecodeNaxMaxUniqueKvBuffers) {
                    break;
                }
                if (add_s) swa_ids[static_cast<size_t>(n_swa++)] = sid;
                if (add_g) glob_ids[static_cast<size_t>(n_glob++)] = gid;
                ++e;
            }
            ++min_chunks;
            p = e;
        }
    }

    const std::vector<std::pair<std::string, mx::fast::TemplateArg>> tmpl{
        {"HEAD_DIM", head_dim},
        {"NUM_HEADS", num_heads},
        {"SWA_STRIDE", swa_stride},
        {"MAIN_STRIDE", main_stride},
        {"FUSE_INV_ROPE", fuse_inv_rope ? 1 : 0},
        {"NOPE_DIM", nope_dim},
    };

    std::vector<Array> parts;
    parts.reserve(static_cast<size_t>(min_chunks));
    size_t i = 0;
    while (i < lanes.size()) {
        const int rem_chunks = std::max(1, min_chunks - static_cast<int>(parts.size()));
        const size_t rem_lanes = lanes.size() - i;
        const size_t target_lanes = (rem_lanes + static_cast<size_t>(rem_chunks) - 1u) /
                                    static_cast<size_t>(rem_chunks);
        std::array<std::uintptr_t, kSparseDecodeNaxMaxUniqueKvBuffers> swa_ids{};
        std::array<std::uintptr_t, kSparseDecodeNaxMaxUniqueKvBuffers> glob_ids{};
        std::vector<Array> uniq_swa;
        std::vector<Array> uniq_global;
        uniq_swa.reserve(kSparseDecodeNaxMaxUniqueKvBuffers);
        uniq_global.reserve(kSparseDecodeNaxMaxUniqueKvBuffers);
        std::vector<int32_t> lane_swa_idx;
        std::vector<int32_t> lane_global_idx;
        lane_swa_idx.reserve(target_lanes);
        lane_global_idx.reserve(target_lanes);
        size_t end = i;
        while (end < lanes.size() && (end - i) < target_lanes) {
            const auto swa_id = lanes[end].swa_src.id();
            const auto glob_id = lanes[end].global_main.id();
            const int n_swa = static_cast<int>(uniq_swa.size());
            const int n_glob = static_cast<int>(uniq_global.size());
            int s_idx = find_or_check(swa_ids.data(), n_swa, swa_id);
            int g_idx = find_or_check(glob_ids.data(), n_glob, glob_id);
            const int add_swa = s_idx >= 0 ? 0 : 1;
            const int add_glob = g_idx >= 0 ? 0 : 1;
            if (n_swa + n_glob + add_swa + add_glob > kSparseDecodeNaxMaxUniqueKvBuffers) {
                break;
            }
            if (add_swa) {
                s_idx = n_swa;
                swa_ids[static_cast<size_t>(s_idx)] = swa_id;
                uniq_swa.push_back(lanes[end].swa_src);
            }
            if (add_glob) {
                g_idx = n_glob;
                glob_ids[static_cast<size_t>(g_idx)] = glob_id;
                uniq_global.push_back(lanes[end].global_main);
            }
            lane_swa_idx.push_back(static_cast<int32_t>(s_idx));
            lane_global_idx.push_back(static_cast<int32_t>(g_idx));
            ++end;
        }

        const auto sub = lanes.subspan(i, end - i);
        const int n = static_cast<int>(sub.size());
        std::vector<int32_t> pvals(2 + static_cast<size_t>(n) * kSparseSplitLaneParams);
        int topk_stride = 1;
        bool any_has_global = false;
        for (int k = 0; k < n; ++k) {
            const auto& l = sub[static_cast<size_t>(k)];
            if ((!q_batched_cont && (l.q.shape(0) != 1 || l.q.shape(1) != num_heads || l.q.shape(2) != head_dim)) ||
                l.swa_src.shape(1) != swa_stride || l.global_main.shape(1) != main_stride ||
                (!topk_batched_cont && l.topk_idxs.shape(0) != 1)) {
                throw std::invalid_argument("sparse_attn_decode_nax_gpu lanes must share one single-row geometry");
            }
            if (l.has_global) any_has_global = true;
            const int topk_k = topk_batched_cont ? topk_batched_cont->shape(1) : l.topk_idxs.shape(1);
            topk_stride = std::max(topk_stride, topk_k);
            int32_t* lp = pvals.data() + 2 + static_cast<size_t>(k) * kSparseSplitLaneParams;
            lp[0] = l.start_pos;
            lp[1] = l.window_size;
            lp[2] = l.ring_size;
            lp[3] = l.swa_valid_start;
            lp[4] = l.swa_base;
            lp[5] = l.use_ring ? 1 : 0;
            lp[6] = l.has_global ? 1 : 0;
            lp[7] = topk_k;
            lp[8] = lane_swa_idx[static_cast<size_t>(k)];
            lp[9] = lane_global_idx[static_cast<size_t>(k)];
        }

        Array q_all = q_batched_cont
                          ? mx::contiguous(mx::slice(*q_batched_cont, {static_cast<int>(i), 0, 0},
                                                     {static_cast<int>(end), num_heads, head_dim}))
                          : (n == 1) ? mx::contiguous(sub[0].q)
                                     : [&] {
                                           std::vector<Array> qs;
                                           qs.reserve(static_cast<size_t>(n));
                                           for (int k = 0; k < n; ++k) qs.push_back(sub[static_cast<size_t>(k)].q);
                                           return mx::contiguous(mx::concatenate(qs, 0));
                                       }();

        Array topk_all = [&] {
            if (!any_has_global) {
                topk_stride = 0;
                return make_host_filled_int32(16, -1);
            }
            if (topk_batched_cont) {
                const int topk_w = topk_batched_cont->shape(1);
                topk_stride = topk_w;
                return mx::contiguous(
                    mx::slice(*topk_batched_cont, {static_cast<int>(i), 0}, {static_cast<int>(end), topk_w}));
            }
            std::vector<Array> topk_inputs;
            topk_inputs.reserve(static_cast<size_t>(n));
            for (int k = 0; k < n; ++k) {
                const Array& topk = sub[static_cast<size_t>(k)].topk_idxs;
                const int topk_k = topk.shape(1);
                topk_inputs.push_back(topk_k == topk_stride
                                          ? mx::contiguous(topk)
                                          : mx::concatenate({topk, mx::full({1, topk_stride - topk_k}, -1, mx::int32)}, 1));
            }
            return (n == 1) ? topk_inputs[0] : mx::contiguous(mx::concatenate(topk_inputs, 0));
        }();

        pvals[0] = 0;
        pvals[1] = topk_stride;
        auto pbuf = mx::allocator::malloc(pvals.size() * sizeof(int32_t));
        std::memcpy(pbuf.buffer().raw_ptr(), pvals.data(), pvals.size() * sizeof(int32_t));
        Array params(std::move(pbuf), {static_cast<int>(pvals.size())}, mx::int32);

        std::vector<Array> inputs;
        inputs.reserve(5 + uniq_swa.size() + uniq_global.size());
        inputs.push_back(std::move(q_all));
        inputs.push_back(std::move(topk_all));
        inputs.insert(inputs.end(), uniq_swa.begin(), uniq_swa.end());
        inputs.insert(inputs.end(), uniq_global.begin(), uniq_global.end());
        inputs.push_back(sink_f32);
        inputs.push_back(inv_freqs_f32);
        inputs.push_back(std::move(params));

        parts.push_back(
            sparse_decode_nax_kernel(static_cast<int>(uniq_swa.size()), static_cast<int>(uniq_global.size()))(
                inputs, {{n, num_heads, head_dim}}, {mx::bfloat16},
                {256u, static_cast<uint32_t>(num_heads / 16), static_cast<uint32_t>(n)},
                {256u, 1u, 1u}, tmpl, std::nullopt, false, {})[0]);
        i = end;
    }
    return parts.size() == 1 ? std::move(parts[0]) : mx::concatenate(parts, 0);
}

enum class SparseDecodeNax : int { disabled = 0, all_rows = 1, wide = kVerifyNaxMinRows };

// Single-row decode attention for every lane. Returns [lanes, H, D] bf16.
inline Array sparse_attn_split_gpu(std::span<const SparseAttnLane> lanes,
                                   const Array& attn_sink,
                                   int swa_gs,
                                   int global_gs,
                                   const Array* q_batched = nullptr,
                                   const Array* topk_batched = nullptr,
                                   const Array* inv_freqs = nullptr,
                                   int rope_dim = 0,
                                   SparseDecodeNax sparse_nax = SparseDecodeNax::disabled) {
    if (lanes.empty()) throw std::invalid_argument("sparse_attn_split_gpu requires lanes");
    if (q_batched != nullptr &&
        (q_batched->ndim() != 3 || q_batched->shape(0) != static_cast<int>(lanes.size()))) {
        throw std::invalid_argument("sparse_attn_split_gpu q_batched shape mismatch");
    }
    const int num_heads = q_batched ? q_batched->shape(1) : lanes[0].q.shape(1);
    const int head_dim = q_batched ? q_batched->shape(2) : lanes[0].q.shape(2);
    const bool nax_active =
        sparse_nax != SparseDecodeNax::disabled &&
        static_cast<int>(lanes.size()) >= static_cast<int>(sparse_nax) &&
        sparse_attn_split_nax_supported(num_heads, head_dim, swa_gs, global_gs);
    if (nax_active) {
        auto out = sparse_attn_decode_nax_gpu(lanes, attn_sink, swa_gs, global_gs, q_batched, topk_batched,
                                              inv_freqs, rope_dim);
        ++nax_sparse_split_calls();
        return out;
    }
    auto chunks = sparse_attn_split_qk_chunks(lanes, swa_gs, global_gs, q_batched, topk_batched);
    return sparse_attn_split_pv_chunks(chunks, attn_sink, num_heads, head_dim,
                                       sparse_split_pv_wide_enabled(), inv_freqs, rope_dim);
}

inline constexpr size_t kIndexerPipeLongInflight = 1;
inline constexpr size_t kIndexerPipeDefaultInflight = 2;
inline constexpr size_t kCompactConeTileBytes = 6u * 1024u * 1024u;

// Set VESPERFORGE_DSV41_COMPACT_CONE_TILE_ROWS=0 or 16 to fall back to the legacy tile height,
// or to a positive integer in [16, 512] to override the compact-cone prefill tile height.
inline int compact_cone_prefill_tile_rows(int cols, bool rank16, int fallback_rows) {
    if (const auto* value = std::getenv("VESPERFORGE_DSV41_COMPACT_CONE_TILE_ROWS"); value && *value != '\0') {
        char* end = nullptr;
        const long parsed = std::strtol(value, &end, 10);
        if (end != value && *end == '\0') {
            if (parsed <= 0 || parsed == indexer_long_query_tile) {
                return fallback_rows;
            }
            return std::clamp(static_cast<int>(parsed), indexer_long_query_tile, 512);
        }
    }
    const size_t row_bytes =
        static_cast<size_t>(std::max(cols, 1)) * (rank16 ? sizeof(uint16_t) : sizeof(uint32_t));
    int rows = static_cast<int>(kCompactConeTileBytes / row_bytes);
    rows = (rows / 3) * 3;
    return std::clamp(rows, std::min(fallback_rows, indexer_long_query_tile), 512);
}

// Set VESPERFORGE_DSV41_INDEXER_PIPE=0 to evaluate all query tiles in one lazy graph.
inline bool indexer_pipe_enabled() {
    if (mx::default_device() != mx::Device::gpu || !mx::metal::is_available()) {
        return false;
    }
    const auto* value = std::getenv("VESPERFORGE_DSV41_INDEXER_PIPE");
    return !(value && std::string_view(value) == "0");
}

inline std::atomic<uint64_t>& indexer_pipe_calls() noexcept {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline std::atomic<uint64_t>& indexer_pipe_fences() noexcept {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline thread_local void (*indexer_pipe_tile_observer)(std::span<const Array>) = nullptr;

inline std::tuple<Array, Array, bool> attention_select_globals(const Array* iq,
                                                               const Array* iw,
                                                               int start_pos,
                                                               int seqlen,
                                                               int layer,
                                                               const Session& session,
                                                               LaneSharedAttn& shared,
                                                               bool shard_prefill,
                                                               std::vector<Array>* profile_roots = nullptr) {
    const Config& cfg = session.config;
    const int ratio = cfg.compress_ratio(layer);
    const int owner_idx = ratio > 0 ? cfg.kv_source_index(layer) : -1;
    const int max_vis_len = (ratio > 0) ? ((start_pos + seqlen) / ratio) : 0;
    if (ratio > 0 && cfg.is_index_source(layer)) {
        shared.topk_batched.reset();
        shared.topk_batched_row = -1;
        if (max_vis_len == 0) {
            shared.topk_idxs = mx::full({seqlen, 1}, -1, mx::int32);
            if (layer == cfg.candidate_source_layer) {
                shared.cand_mask = mx::zeros({seqlen, 1}, mx::uint32);
                shared.cand_blocks.reset();
            }
        } else {
            const auto& pool = session.global_pools[static_cast<size_t>(owner_idx)];

            const bool is_cand_src = (layer == cfg.candidate_source_layer);
            const bool uses_cands = (cfg.candidate_source_layer >= 0 && layer > cfg.candidate_source_layer);
            Array idx_k_view = pool.index_view(max_vis_len);

            const bool compact = use_compact_cone(cfg, max_vis_len) &&
                (seqlen == 1 || (shard_prefill && seqlen >= compact_cone_prefill_min_rows &&
                                 max_vis_len >= indexer_long_visible &&
                                 indexer_nax_route(iq->dtype(), cfg.index_n_heads,
                                                   cfg.index_head_dim, cfg.index_k_group_size)));
            const bool select_compact = uses_cands && compact && shared.cand_blocks && shared.cand_mask;
            if (select_compact && seqlen == 1) {
                shared.topk_idxs = select_cone_index_gpu(
                    *iq, *iw, idx_k_view, *shared.cand_blocks, *shared.cand_mask, start_pos,
                    ratio, cfg.index_k_group_size, cfg.index_topk);
            } else {
                // Pre-dequantize index_k once per layer when <= 64 MiB (<= 262144 rows),
                // so all query tiles share the BF16 key buffer without re-unpacking FP4.
                std::optional<Array> pre_dequant_k;
                if (!select_compact && max_vis_len >= 256 && max_vis_len <= 262144 &&
                    !indexer_nax_route(iq->dtype(), cfg.index_n_heads, cfg.index_head_dim, cfg.index_k_group_size)) {
                    pre_dequant_k = dequant_index_k_bf16_gpu(idx_k_view, cfg.index_head_dim, cfg.index_k_group_size);
                }

                // Tile along queries so intermediate [tile, max_vis_len] score buffers stay bounded
                // even at 1M context (never materializing B x T x T).
                const int full_tile_rows = max_vis_len > indexer_long_visible ? indexer_long_query_tile : 64;
                const bool wide = !select_compact && shard_prefill && indexer_nax_wide_prefill() &&
                    indexer_nax_route(iq->dtype(), cfg.index_n_heads, cfg.index_head_dim, cfg.index_k_group_size);
                const bool rank16 = wide && max_vis_len >= 256 && !stock_indexer_control() &&
                    (!is_cand_src || (cfg.candidate_block_size == 8 && indexer_block_max_enabled()));
                std::vector<Array> topk_tiles;
                std::vector<Array> cand_tiles;
                std::vector<Array> block_tiles;
                const int num_blocks = (max_vis_len + cfg.candidate_block_size - 1) / cfg.candidate_block_size;
                const size_t rank_row_bytes = (size_t(max_vis_len) + (is_cand_src ? num_blocks : 0)) * sizeof(uint16_t);
                const int max_rank_rows = std::clamp(
                    int(std::bit_floor(indexer_rank_tile_bytes / rank_row_bytes)),
                    indexer_nax_prefill_rows, indexer_rank_tile_rows);
                const int cand_words = uses_cands && shared.cand_mask ? shared.cand_mask->shape(1) : 1;
                const int block_cols = select_compact ? shared.cand_blocks->shape(1) : 0;
                const bool compact_short_shard_tail = select_compact && shard_prefill &&
                    iq->dtype() == mx::bfloat16 &&
                    use_sharded_indexer(full_tile_rows, max_vis_len, cfg.index_topk) &&
                    (max_vis_len % indexer_shard_width(full_tile_rows)) > 0 &&
                    (max_vis_len % indexer_shard_width(full_tile_rows)) <= 64;
                const int compact_tile_rows =
                    (select_compact && !compact_short_shard_tail)
                        ? compact_cone_prefill_tile_rows(block_cols * 8, cone_select_rank16_enabled(), full_tile_rows)
                        : full_tile_rows;
                const bool compact_wide =
                    select_compact && !compact_short_shard_tail && compact_tile_rows > full_tile_rows;
                // Keep a trailing 2-row full-selector split-K tile so widened compact tiles stay 0-ULP
                // identical to the full selector on cancelling keys when seqlen % full_tile_rows == 2.
                const int compact_body_rows =
                    (compact_wide && seqlen > 2 && (seqlen % full_tile_rows) == 2) ? (seqlen - 2) : seqlen;
                auto next_compact_tile = [&](int pos) -> int {
                    if (pos < compact_body_rows) {
                        return std::min(compact_tile_rows, compact_body_rows - pos);
                    }
                    return seqlen - pos;
                };

                if (is_cand_src) shared.cand_blocks.reset();
                const bool pipe_requested = indexer_pipe_enabled();
                const size_t pipe_inflight_limit =
                    compact_wide ? kIndexerPipeDefaultInflight
                                 : ((is_cand_src || max_vis_len > indexer_long_visible) ? kIndexerPipeLongInflight
                                                                                        : kIndexerPipeDefaultInflight);
                bool pipe_active = false;
                std::deque<std::vector<Array>> pipe_inflight;
                struct PipeDrainGuard {
                    std::deque<std::vector<Array>>& inflight;
                    ~PipeDrainGuard() noexcept {
                        while (!inflight.empty()) {
                            try {
                                mx::eval(inflight.front());
                            } catch (...) {
                            }
                            inflight.pop_front();
                        }
                    }
                } pipe_drain{pipe_inflight};
                auto finish_tile = [&]() {
                    if (!pipe_active) return;
                    ProfileTimer pipe_timer(
                        active_profile ? &active_profile->totals.phase(ProfilePhase::indexer_score_topk) : nullptr);
                    std::vector<Array> tile_roots{topk_tiles.back()};
                    if (is_cand_src) {
                        tile_roots.push_back(cand_tiles.back());
                        if (!block_tiles.empty()) tile_roots.push_back(block_tiles.back());
                    }
                    pipe_inflight.push_back(std::move(tile_roots));
                    vf::async_eval(pipe_inflight.back());
                    if (!process_counters_paused) {
                        indexer_pipe_calls().fetch_add(1, std::memory_order_relaxed);
                    }
                    if (pipe_inflight.size() > pipe_inflight_limit) {
                        mx::eval(pipe_inflight.front());
                        if (indexer_pipe_tile_observer != nullptr) {
                            indexer_pipe_tile_observer(pipe_inflight.front());
                        }
                        pipe_inflight.pop_front();
                        if (!process_counters_paused) {
                            indexer_pipe_fences().fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                };

                size_t total_tiles = 0;
                for (int t0 = 0, tn = 0; t0 < seqlen; t0 += tn) {
                    if (select_compact) {
                        tn = next_compact_tile(t0);
                    } else {
                        const int rem = seqlen - t0;
                        const bool wt = wide && rem >= indexer_nax_prefill_rows;
                        const bool rt = rank16 && wt;
                        tn = wt ? indexer_nax_prefill_rows : std::min(full_tile_rows, rem);
                        if (rt) {
                            const int wide_rows = rem - rem % indexer_nax_prefill_rows;
                            tn = std::min(max_rank_rows, wide_rows);
                        }
                    }
                    ++total_tiles;
                }
                pipe_active = pipe_requested && total_tiles > pipe_inflight_limit;

                for (int q0 = 0, qn = 0; q0 < seqlen; q0 += qn) {
                    const int remaining_rows = seqlen - q0;
                    const bool wide_tile = wide && remaining_rows >= indexer_nax_prefill_rows;
                    const bool rank_tile = rank16 && wide_tile;
                    if (select_compact) {
                        qn = next_compact_tile(q0);
                    } else {
                        qn = wide_tile ? indexer_nax_prefill_rows : std::min(full_tile_rows, remaining_rows);
                        if (rank_tile) {
                            const int wide_rows = remaining_rows - remaining_rows % indexer_nax_prefill_rows;
                            qn = std::min(max_rank_rows, wide_rows);
                        }
                    }
                    // Keep the old key shard boundaries so short tails still split K at the same positions.
                    const int shard_width = wide_tile ? indexer_shard_width(full_tile_rows) : 0;
                    bool tile_done = false;
                    if (select_compact && qn != 2) {
                        const bool sharded = shard_prefill && iq->dtype() == mx::bfloat16 &&
                            use_sharded_indexer(qn, max_vis_len, cfg.index_topk);
                        const int tail_k = sharded ? max_vis_len % indexer_shard_width(qn) : 0;
                        // Both paths split K for one row. A two-row full tile or short key shard
                        // splits K in the full selector while a multi-row compact batch uses serial K.
                        if (qn == 1 || tail_k == 0 || tail_k > 64) {
                            const int end = q0 + qn;
                            auto iq_sub = mx::slice(*iq, {q0, 0, 0}, {end, cfg.index_n_heads, cfg.index_head_dim});
                            auto iw_sub = mx::slice(*iw, {q0, 0}, {end, cfg.index_n_heads});
                            auto blocks = mx::slice(*shared.cand_blocks, {q0, 0}, {end, block_cols});
                            auto mask = mx::slice(*shared.cand_mask, {q0, 0}, {end, cand_words});
                            topk_tiles.push_back(select_cone_index_gpu(
                                iq_sub, iw_sub, idx_k_view, blocks, mask, start_pos + q0, ratio,
                                cfg.index_k_group_size, cfg.index_topk));
                            tile_done = true;
                        }
                    }

                    if (!tile_done) {
                        auto iq_t = (q0 == 0 && qn == seqlen)
                                        ? *iq
                                        : mx::slice(*iq, {q0, 0, 0}, {q0 + qn, cfg.index_n_heads, cfg.index_head_dim});
                        auto iw_t = (q0 == 0 && qn == seqlen)
                                        ? *iw
                                        : mx::slice(*iw, {q0, 0}, {q0 + qn, cfg.index_n_heads});
                        Array cm_t = uses_cands && shared.cand_mask
                                         ? ((q0 == 0 && qn == seqlen)
                                                ? *shared.cand_mask
                                                : mx::slice(*shared.cand_mask, {q0, 0}, {q0 + qn, cand_words}))
                                         : mx::zeros({1, 1}, mx::uint32);

                        if (rank_tile) {
                            // Limit how many rank buffers the lazy graph can hold when pipelining is disabled.
                            if (!pipe_active && !topk_tiles.empty()) {
                                std::vector<Array> previous{topk_tiles.back()};
                                if (is_cand_src) previous.push_back(cand_tiles.back());
                                if (!block_tiles.empty()) previous.push_back(block_tiles.back());
                                iq_t = mx::depends({iq_t}, previous)[0];
                            }
                            if (is_cand_src) {
                                auto selected = select_indexer_rank_tile<true>(
                                    iq_t, iw_t, idx_k_view, cm_t, start_pos + q0, ratio, cfg, false, shard_width);
                                topk_tiles.push_back(std::move(selected.topk));
                                cand_tiles.push_back(std::move(selected.mask));
                                if (compact) block_tiles.push_back(std::move(*selected.blocks));
                            } else {
                                topk_tiles.push_back(select_indexer_rank_tile<false>(
                                    iq_t, iw_t, idx_k_view, cm_t, start_pos + q0, ratio, cfg, uses_cands, shard_width));
                            }
                        } else if (!is_cand_src) {
                            topk_tiles.push_back(select_indexer_tile(
                                iq_t, iw_t, idx_k_view, cm_t, start_pos + q0, ratio, cfg, uses_cands,
                                pre_dequant_k ? &*pre_dequant_k : nullptr, shard_prefill, shard_width));
                        } else if (shard_prefill && cfg.candidate_block_size == 8 && cfg.candidate_topk_blocks > 0 &&
                                   cfg.candidate_topk_blocks < num_blocks && cfg.index_topk > 0 &&
                                   cfg.index_topk < max_vis_len &&
                                   max_vis_len > (shard_width > 0 ? shard_width : indexer_shard_width(qn)) &&
                                   indexer_block_max_enabled() &&
                                   indexer_nax_route(iq_t.dtype(), cfg.index_n_heads, cfg.index_head_dim,
                                                     cfg.index_k_group_size)) {
                            auto selected = select_indexer_blocks(
                                iq_t, iw_t, idx_k_view, cm_t, start_pos + q0, ratio, cfg, compact, shard_width);
                            topk_tiles.push_back(std::move(selected.topk));
                            cand_tiles.push_back(std::move(selected.mask));
                            if (selected.blocks) block_tiles.push_back(std::move(*selected.blocks));
                        } else {
                            auto [sc_t, keys_t] = indexer_score_and_keys_gpu(
                                iq_t, iw_t, idx_k_view, cm_t, start_pos + q0, ratio,
                                cfg.candidate_block_size, cand_words, uses_cands, cfg.index_k_group_size,
                                pre_dequant_k ? &(*pre_dequant_k) : nullptr, shard_width);

                            auto [b_sc, b_keys] =
                                block_scores_and_keys_gpu(sc_t, start_pos + q0, ratio, cfg.candidate_block_size);
                            const int k_blk = std::min(cfg.candidate_topk_blocks, num_blocks);
                            Array top_b =
                                (k_blk < num_blocks)
                                    ? mx::astype(mx::slice(mx::argpartition(b_keys, k_blk, -1), {0, 0}, {qn, k_blk}),
                                                 mx::int32)
                                    : mx::broadcast_to(mx::expand_dims(mx::arange(0, num_blocks, mx::int32), 0),
                                                       {qn, num_blocks});
                            cand_tiles.push_back(pack_candidate_bitmask_gpu(top_b, b_sc, num_blocks));
                            if (compact) block_tiles.push_back(mx::sort(top_b, -1));
                            topk_tiles.push_back(select_topk_gpu(sc_t, keys_t, cfg.index_topk));
                        }
                    }
                    finish_tile();
                }
                if (!pipe_inflight.empty()) {
                    ProfileTimer pipe_timer(
                        active_profile ? &active_profile->totals.phase(ProfilePhase::indexer_score_topk) : nullptr);
                    while (!pipe_inflight.empty()) {
                        mx::eval(pipe_inflight.front());
                        if (indexer_pipe_tile_observer != nullptr) {
                            indexer_pipe_tile_observer(pipe_inflight.front());
                        }
                        pipe_inflight.pop_front();
                    }
                }
                shared.topk_idxs = (topk_tiles.size() == 1) ? topk_tiles[0] : mx::concatenate(topk_tiles, 0);
                if (is_cand_src) {
                    shared.cand_mask = (cand_tiles.size() == 1) ? cand_tiles[0] : mx::concatenate(cand_tiles, 0);
                    if (!block_tiles.empty()) {
                        shared.cand_blocks = block_tiles.size() == 1
                            ? std::move(block_tiles[0]) : mx::concatenate(block_tiles, 0);
                    }
                }
            }
        }
    }

    const bool has_global = (ratio > 0 && max_vis_len > 0 && shared.topk_idxs.has_value());
    Array global_main = has_global
                            ? session.global_pools[static_cast<size_t>(owner_idx)].main_slab_bytes(max_vis_len)
                            : mx::zeros({1, cfg.packed_global_kv_bytes_per_row()}, mx::uint8);
    Array topk_arg = has_global ? *shared.topk_idxs : mx::full({seqlen, 1}, -1, mx::int32);

    if (active_profile && cfg.is_index_source(layer)) {
        if (layer == cfg.candidate_source_layer && shared.cand_mask) {
            if (shared.cand_blocks) {
                profile_lane_roots(ProfilePhase::indexer_score_topk, profile_roots, topk_arg, *shared.cand_mask, *shared.cand_blocks);
            } else {
                profile_lane_roots(ProfilePhase::indexer_score_topk, profile_roots, topk_arg, *shared.cand_mask);
            }
        } else {
            profile_lane_roots(ProfilePhase::indexer_score_topk, profile_roots, topk_arg);
        }
    }

    return {std::move(global_main), std::move(topk_arg), has_global};
}

inline void update_single_row_candidates(const Array& sc_t,
                                         int start_pos,
                                         int max_vis_len,
                                         int ratio,
                                         const Config& cfg,
                                         LaneSharedAttn& shared) {
    const int num_blocks = (max_vis_len + cfg.candidate_block_size - 1) / cfg.candidate_block_size;
    auto [b_sc, b_keys] = block_scores_and_keys_gpu(sc_t, start_pos, ratio, cfg.candidate_block_size);
    const int k_blk = std::min(cfg.candidate_topk_blocks, num_blocks);
    Array top_b = (k_blk < num_blocks)
                      ? mx::astype(mx::slice(mx::argpartition(b_keys, k_blk, -1), {0, 0}, {1, k_blk}), mx::int32)
                      : mx::broadcast_to(mx::expand_dims(mx::arange(0, num_blocks, mx::int32), 0), {1, num_blocks});
    shared.cand_mask = pack_candidate_bitmask_gpu(top_b, b_sc, num_blocks);
    if (use_compact_cone(cfg, max_vis_len)) {
        shared.cand_blocks = mx::sort(top_b, -1);
    }
}

struct CohortGlobalSelection {
    std::vector<std::tuple<Array, Array, bool>> lanes;
    std::optional<Array> batched_topk;  // [width, topk_w] int32 when every lane shares one contiguous buffer
};

// Batch single-row select_topk_gpu across cohort lanes sharing an identical visible length.
// Special lanes (empty visibility, compact cone, sharded prefill) keep the per-lane path untouched.
inline CohortGlobalSelection attention_select_globals_single_row_cohort(
    const Array* iq_rot,
    const Array* iw,
    const std::vector<int>& starts,
    int layer,
    const std::vector<Session*>& sessions,
    std::vector<LaneSharedAttn>& shared_attns,
    bool shard_prefill,
    std::vector<Array>* profile_roots = nullptr) {
    const int width = static_cast<int>(sessions.size());
    std::vector<std::optional<std::tuple<Array, Array, bool>>> slots(static_cast<size_t>(width));
    const Config& cfg = sessions.front()->config;
    const int ratio = cfg.compress_ratio(layer);
    const bool is_index_src = (ratio > 0 && cfg.is_index_source(layer));
    const bool is_cand_src = (layer == cfg.candidate_source_layer);
    const bool uses_cands = (cfg.candidate_source_layer >= 0 && layer > cfg.candidate_source_layer);
    const int owner_idx = ratio > 0 ? cfg.kv_source_index(layer) : -1;

    // SWA-only layers (ratio == 0) share one host-allocated placeholder pair across all lanes so
    // QK deduplicates global_main to 1 buffer with zero GPU zeros/full dispatches.
    if (ratio == 0) {
        Array dummy_global = make_host_zero_uint8(1, cfg.packed_global_kv_bytes_per_row());
        Array dummy_topk = mx::reshape(make_host_filled_int32(1, -1), {1, 1});
        CohortGlobalSelection out;
        out.lanes.reserve(static_cast<size_t>(width));
        for (int i = 0; i < width; ++i) {
            out.lanes.emplace_back(dummy_global, dummy_topk, false);
        }
        return out;
    }

    if (is_index_src && iq_rot && iw && width >= 2 && width <= 4 &&
        mx::default_device() == mx::Device::gpu &&
        indexer_nax_route(iq_rot->dtype(), cfg.index_n_heads, cfg.index_head_dim, cfg.index_k_group_size)) {
        std::vector<Array> slabs, blocks, masks;
        const std::array<uint32_t, 8> zeros{};
        const Array dummy_mask(zeros.data(), {1, 8}, mx::uint32);
        bool all_dense = true;
        for (int i = 0; i < width; ++i) {
            const int visible = (starts[i] + 1) / ratio;
            if (visible <= 0) break;
            const auto& shared = shared_attns[i];
            const bool compact = uses_cands && shared.cand_blocks && shared.cand_mask && use_compact_cone(cfg, visible);
            const bool sharded = !is_cand_src && shard_prefill && use_sharded_indexer(1, visible, cfg.index_topk);
            all_dense &= !compact && !sharded && (!uses_cands || shared.cand_mask.has_value());
            slabs.push_back(sessions[i]->global_pools[owner_idx].index_view(visible));
            masks.push_back(uses_cands && shared.cand_mask ? *shared.cand_mask : dummy_mask);
            if (compact) blocks.push_back(*shared.cand_blocks);
        }

        std::optional<Array> topk;
        if (int(blocks.size()) == width) {
            topk = select_cone_index_cohort_gpu(
                *iq_rot, *iw, slabs, blocks, masks, starts, ratio, cfg.index_k_group_size, cfg.index_topk);
        } else if (all_dense && int(slabs.size()) == width) {
            auto scored = indexer_score_single_row_cohort_gpu(
                *iq_rot, *iw, slabs, masks, starts, ratio, cfg.candidate_block_size, uses_cands,
                cfg.index_k_group_size, cfg.index_topk);
            if (scored) {
                topk = select_topk_gpu((*scored)[0], (*scored)[1], cfg.index_topk);
                if (is_cand_src) {
                    for (int i = 0; i < width; ++i) {
                        const int visible = slabs[i].shape(0);
                        auto& shared = shared_attns[i];
                        shared.cand_blocks.reset();
                        update_single_row_candidates(
                            mx::slice((*scored)[0], {i, 0}, {i + 1, visible}), starts[i], visible, ratio, cfg, shared);
                    }
                }
            }
        }
        if (topk) {
            CohortGlobalSelection result;
            result.lanes.reserve(width);
            for (int i = 0; i < width; ++i) {
                auto& shared = shared_attns[i];
                shared.topk_idxs = mx::slice(*topk, {i, 0}, {i + 1, topk->shape(1)});
                shared.topk_batched = *topk;
                shared.topk_batched_row = i;
                if (active_profile) {
                    if (is_cand_src && shared.cand_blocks) {
                        profile_lane_roots(ProfilePhase::indexer_score_topk, profile_roots,
                                           *shared.topk_idxs, *shared.cand_mask, *shared.cand_blocks);
                    } else if (is_cand_src && shared.cand_mask) {
                        profile_lane_roots(ProfilePhase::indexer_score_topk, profile_roots,
                                           *shared.topk_idxs, *shared.cand_mask);
                    } else {
                        profile_lane_roots(ProfilePhase::indexer_score_topk, profile_roots, *shared.topk_idxs);
                    }
                }
                result.lanes.emplace_back(
                    sessions[i]->global_pools[owner_idx].main_slab_bytes(slabs[i].shape(0)), *shared.topk_idxs, true);
            }
            result.batched_topk = std::move(topk);
            return result;
        }
    }

    struct PendingTopkGroup {
        int max_vis_len = 0;
        std::vector<int> lanes;
        std::vector<Array> scores;
        std::vector<Array> keys;
    };
    std::vector<PendingTopkGroup> groups;
    std::optional<Array> shared_dummy_global;
    std::optional<Array> shared_dummy_topk;
    auto dummy_global_buf = [&]() -> const Array& {
        if (!shared_dummy_global) {
            shared_dummy_global = make_host_zero_uint8(1, cfg.packed_global_kv_bytes_per_row());
        }
        return *shared_dummy_global;
    };
    auto dummy_topk_buf = [&]() -> const Array& {
        if (!shared_dummy_topk) {
            shared_dummy_topk = mx::reshape(make_host_filled_int32(1, -1), {1, 1});
        }
        return *shared_dummy_topk;
    };

    for (int i = 0; i < width; ++i) {
        const auto& session = *sessions[static_cast<size_t>(i)];
        auto& shared = shared_attns[static_cast<size_t>(i)];
        const int start_pos = starts[static_cast<size_t>(i)];
        const int max_vis_len = (start_pos + 1) / ratio;

        if (!is_index_src) {
            const bool has_global = (max_vis_len > 0 && shared.topk_idxs.has_value());
            Array global_main = has_global
                                    ? session.global_pools[static_cast<size_t>(owner_idx)].main_slab_bytes(max_vis_len)
                                    : dummy_global_buf();
            Array topk_arg = has_global ? *shared.topk_idxs : dummy_topk_buf();
            slots[static_cast<size_t>(i)].emplace(std::move(global_main), std::move(topk_arg), has_global);
            continue;
        }

        std::optional<Array> iq_row, iw_row;
        if (iq_rot && max_vis_len > 0) {
            iq_row = mx::slice(*iq_rot, {i, 0, 0}, {i + 1, cfg.index_n_heads, cfg.index_head_dim});
            iw_row = mx::slice(*iw, {i, 0}, {i + 1, cfg.index_n_heads});
        }

        const bool compact_cone = uses_cands && shared.cand_blocks && shared.cand_mask &&
                                  use_compact_cone(cfg, max_vis_len);
        const bool sharded = !is_cand_src && shard_prefill && iq_row &&
                             iq_row->dtype() == mx::bfloat16 &&
                             use_sharded_indexer(1, max_vis_len, cfg.index_topk);
        const bool eligible = max_vis_len > 0 && iq_row && iw_row && !compact_cone && !sharded;
        if (!eligible) {
            slots[static_cast<size_t>(i)] = attention_select_globals(
                iq_row ? &*iq_row : nullptr, iw_row ? &*iw_row : nullptr, start_pos, 1, layer,
                session, shared, shard_prefill, profile_roots);
            if (!std::get<2>(*slots[static_cast<size_t>(i)])) {
                std::get<0>(*slots[static_cast<size_t>(i)]) = dummy_global_buf();
                std::get<1>(*slots[static_cast<size_t>(i)]) = dummy_topk_buf();
            }
            continue;
        }

        const auto& pool = session.global_pools[static_cast<size_t>(owner_idx)];
        Array idx_k_view = pool.index_view(max_vis_len);
        std::optional<Array> pre_dequant_k;
        if (max_vis_len >= 256 && max_vis_len <= 262144 &&
            !indexer_nax_route(iq_row->dtype(), cfg.index_n_heads, cfg.index_head_dim, cfg.index_k_group_size)) {
            pre_dequant_k = dequant_index_k_bf16_gpu(idx_k_view, cfg.index_head_dim, cfg.index_k_group_size);
        }

        const int cand_words = uses_cands && shared.cand_mask ? shared.cand_mask->shape(1) : 1;
        Array cm_t = uses_cands && shared.cand_mask ? *shared.cand_mask : mx::zeros({1, 1}, mx::uint32);

        if (is_cand_src) shared.cand_blocks.reset();
        auto [sc_t, keys_t] = indexer_score_and_keys_gpu(
            *iq_row, *iw_row, idx_k_view, cm_t, start_pos, ratio,
            cfg.candidate_block_size, cand_words, uses_cands, cfg.index_k_group_size,
            pre_dequant_k ? &*pre_dequant_k : nullptr);
        if (is_cand_src) {
            update_single_row_candidates(sc_t, start_pos, max_vis_len, ratio, cfg, shared);
        }

        auto it = std::find_if(groups.begin(), groups.end(),
                               [max_vis_len](const PendingTopkGroup& g) { return g.max_vis_len == max_vis_len; });
        if (it == groups.end()) {
            groups.push_back(PendingTopkGroup{max_vis_len, {}, {}, {}});
            it = std::prev(groups.end());
        }
        it->lanes.push_back(i);
        it->scores.push_back(std::move(sc_t));
        it->keys.push_back(std::move(keys_t));
    }

    std::optional<Array> batched_topk_out;
    for (auto& group : groups) {
        if (group.lanes.size() == 1) {
            const int lane = group.lanes[0];
            auto& shared = shared_attns[static_cast<size_t>(lane)];
            shared.topk_idxs = select_topk_gpu(group.scores[0], group.keys[0], cfg.index_topk);
            shared.topk_batched.reset();
            shared.topk_batched_row = -1;
        } else {
            Array batched_scores = mx::concatenate(group.scores, 0);
            Array batched_keys = mx::concatenate(group.keys, 0);
            Array batched_topk = select_topk_gpu(batched_scores, batched_keys, cfg.index_topk);
            const int topk_w = batched_topk.shape(1);
            const bool full_ordered = (groups.size() == 1 && static_cast<int>(group.lanes.size()) == width &&
                                       [&] {
                                           for (int pos = 0; pos < width; ++pos) {
                                               if (group.lanes[static_cast<size_t>(pos)] != pos) return false;
                                           }
                                           return true;
                                       }());
            for (int pos = 0; pos < static_cast<int>(group.lanes.size()); ++pos) {
                const int lane = group.lanes[static_cast<size_t>(pos)];
                auto& shared = shared_attns[static_cast<size_t>(lane)];
                shared.topk_idxs = mx::slice(batched_topk, {pos, 0}, {pos + 1, topk_w});
                if (full_ordered) {
                    shared.topk_batched = batched_topk;
                    shared.topk_batched_row = pos;
                } else {
                    shared.topk_batched.reset();
                    shared.topk_batched_row = -1;
                }
            }
            if (full_ordered) batched_topk_out = std::move(batched_topk);
        }

        for (const int lane : group.lanes) {
            const auto& session = *sessions[static_cast<size_t>(lane)];
            auto& shared = shared_attns[static_cast<size_t>(lane)];
            Array global_main = session.global_pools[static_cast<size_t>(owner_idx)].main_slab_bytes(group.max_vis_len);
            Array topk_arg = *shared.topk_idxs;
            if (active_profile) {
                if (is_cand_src && shared.cand_mask) {
                    if (shared.cand_blocks) {
                        profile_lane_roots(ProfilePhase::indexer_score_topk, profile_roots, topk_arg,
                                           *shared.cand_mask, *shared.cand_blocks);
                    } else {
                        profile_lane_roots(ProfilePhase::indexer_score_topk, profile_roots, topk_arg,
                                           *shared.cand_mask);
                    }
                } else {
                    profile_lane_roots(ProfilePhase::indexer_score_topk, profile_roots, topk_arg);
                }
            }
            slots[static_cast<size_t>(lane)].emplace(std::move(global_main), std::move(topk_arg), true);
        }
    }

    if (!is_index_src && width > 0 && shared_attns[0].topk_batched.has_value() &&
        shared_attns[0].topk_batched->shape(0) == width) {
        const auto ref_id = shared_attns[0].topk_batched->id();
        bool all_match = true;
        for (int i = 0; i < width; ++i) {
            const auto& shared = shared_attns[static_cast<size_t>(i)];
            if (!std::get<2>(*slots[static_cast<size_t>(i)]) || !shared.topk_batched.has_value() ||
                shared.topk_batched->id() != ref_id || shared.topk_batched_row != i) {
                all_match = false;
                break;
            }
        }
        if (all_match) batched_topk_out = *shared_attns[0].topk_batched;
    }

    CohortGlobalSelection result;
    result.lanes.reserve(static_cast<size_t>(width));
    for (auto& slot : slots) {
        result.lanes.push_back(std::move(*slot));
    }
    result.batched_topk = std::move(batched_topk_out);
    return result;
}

inline constexpr int kSwaWriteMaxLanesPerChunk = 28;  // 3 fixed buffers + 28 donated ring outputs = 31 Metal buffers.
inline constexpr int kSwaWriteMaxRowsPerChunk = 255;  // 255 * 4 int32 = 4080 B < 4096 B Metal setBytes limit.

inline std::vector<Array> swa_write_cohort_cpu(const Array& wkv,
                                               const Array& inv_freqs,
                                               const std::vector<int>& starts,
                                               const std::vector<int>& lengths,
                                               const std::vector<PagedSwaRing*>& rings,
                                               int rope_dim,
                                               int swa_gs) {
    const int width = static_cast<int>(rings.size());
    std::vector<Array> swa_sources;
    swa_sources.reserve(static_cast<size_t>(width));
    if (width == 0) {
        return swa_sources;
    }
    auto wkv_cont = mx::contiguous(wkv.dtype() == mx::bfloat16 ? wkv : mx::astype(wkv, mx::bfloat16));
    auto inv_cont = mx::contiguous(inv_freqs.dtype() == mx::float32 ? inv_freqs : mx::astype(inv_freqs, mx::float32));
    mx::eval(wkv_cont, inv_cont);

    const int dim = wkv_cont.shape(1);
    const int nope_dim = dim - rope_dim;
    const int groups = dim / swa_gs;
    const int stride = dim + groups;
    const auto* wkv_ptr = wkv_cont.data<mx::bfloat16_t>();
    const auto* inv_ptr = inv_cont.data<float>();

    std::vector<float> vals(static_cast<size_t>(swa_gs));
    std::vector<uint8_t> packed;
    int row_offset = 0;
    for (int i = 0; i < width; ++i) {
        const int len = lengths[static_cast<size_t>(i)];
        packed.resize(static_cast<size_t>(len) * static_cast<size_t>(stride));
        for (int r = 0; r < len; ++r) {
            const float pos = static_cast<float>(starts[static_cast<size_t>(i)] + r);
            const auto* row_ptr = wkv_ptr + static_cast<size_t>(row_offset + r) * static_cast<size_t>(dim);
            uint8_t* dst = packed.data() + static_cast<size_t>(r) * static_cast<size_t>(stride);
            for (int g = 0; g < groups; ++g) {
                const int col_base = g * swa_gs;
                for (int j = 0; j < swa_gs; j += 2) {
                    const int col = col_base + j;
                    const float re = static_cast<float>(row_ptr[col]);
                    const float im = static_cast<float>(row_ptr[col + 1]);
                    if (col < nope_dim) {
                        vals[static_cast<size_t>(j)] = re;
                        vals[static_cast<size_t>(j + 1)] = im;
                    } else {
                        const int rp = (col - nope_dim) / 2;
                        const float angle = pos * inv_ptr[rp];
                        const float c = std::cos(angle);
                        const float s = std::sin(angle);
                        const mx::bfloat16_t r0(re * c - im * s);
                        const mx::bfloat16_t r1(re * s + im * c);
                        vals[static_cast<size_t>(j)] = static_cast<float>(r0);
                        vals[static_cast<size_t>(j + 1)] = static_cast<float>(r1);
                    }
                }
                float amax = 1e-4f;
                for (int j = 0; j < swa_gs; ++j) {
                    amax = std::max(amax, std::fabs(vals[static_cast<size_t>(j)]));
                }
                const uint8_t sc_u8 = quant::f32_ceil_pow2_ue8m0(amax * (1.0f / 448.0f));
                const float sc = quant::ue8m0_to_f32(sc_u8);
                dst[static_cast<size_t>(dim + g)] = sc_u8;
                for (int j = 0; j < swa_gs; ++j) {
                    const float q = std::clamp(vals[static_cast<size_t>(j)] / sc, -448.0f, 448.0f);
                    dst[static_cast<size_t>(col_base + j)] = quant::f32_to_e4m3fn(q);
                }
            }
        }
        auto& ring = *rings[static_cast<size_t>(i)];
        ring.write_host_rows(starts[static_cast<size_t>(i)], packed.data(), len);
        swa_sources.push_back(ring.ring_array());
        row_offset += len;
    }
    return swa_sources;
}

inline std::vector<Array> swa_write_cohort_cpu(const Array& wkv,
                                               const Array& inv_freqs,
                                               const std::vector<int>& starts,
                                               const std::vector<PagedSwaRing*>& rings,
                                               int rope_dim,
                                               int swa_gs) {
    return swa_write_cohort_cpu(wkv, inv_freqs, starts, std::vector<int>(rings.size(), 1), rings, rope_dim, swa_gs);
}

inline std::vector<Array> swa_write_cohort_stock(const Array& wkv,
                                                 const Array& inv_freqs,
                                                 const std::vector<int>& starts,
                                                 const std::vector<int>& lengths,
                                                 const std::vector<PagedSwaRing*>& rings,
                                                 int rope_dim,
                                                 int swa_gs) {
    const int width = static_cast<int>(rings.size());
    if (starts.size() != rings.size() || lengths.size() != rings.size()) {
        throw std::invalid_argument("swa_write_cohort_stock starts/lengths/rings size mismatch");
    }
    std::vector<Array> swa_sources;
    swa_sources.reserve(static_cast<size_t>(width));
    if (width == 0) {
        return swa_sources;
    }
    if (mx::default_device() != mx::Device::gpu || !mx::metal::is_available()) {
        return swa_write_cohort_cpu(wkv, inv_freqs, starts, lengths, rings, rope_dim, swa_gs);
    }
    std::vector<int> pos_vec;
    int total_rows = 0;
    for (int len : lengths) total_rows += len;
    pos_vec.reserve(static_cast<size_t>(total_rows));
    for (int i = 0; i < width; ++i) {
        for (int r = 0; r < lengths[static_cast<size_t>(i)]; ++r) {
            pos_vec.push_back(starts[static_cast<size_t>(i)] + r);
        }
    }
    const Array positions(pos_vec.data(), {total_rows}, mx::int32);
    const Array wkv_rot = rope::apply_partial_traditional_gpu(wkv, inv_freqs, positions, rope_dim, false);
    const Array swa_packed = quant::pack_fp8_ue8m0_gpu(wkv_rot, swa_gs);
    const int swa_stride = swa_packed.shape(1);
    int row_offset = 0;
    for (int i = 0; i < width; ++i) {
        const int len = lengths[static_cast<size_t>(i)];
        auto& ring = *rings[static_cast<size_t>(i)];
        ring.write_rows_gpu(starts[static_cast<size_t>(i)],
                            mx::slice(swa_packed, {row_offset, 0}, {row_offset + len, swa_stride}));
        swa_sources.push_back(ring.ring_array());
        row_offset += len;
    }
    return swa_sources;
}

inline std::vector<Array> swa_write_cohort_stock(const Array& wkv,
                                                 const Array& inv_freqs,
                                                 const std::vector<int>& starts,
                                                 const std::vector<PagedSwaRing*>& rings,
                                                 int rope_dim,
                                                 int swa_gs) {
    return swa_write_cohort_stock(wkv, inv_freqs, starts, std::vector<int>(rings.size(), 1), rings, rope_dim, swa_gs);
}

inline std::string swa_write_select_ptr(const char* prefix, const char* type_decl, int count) {
    std::string expr = std::string(prefix) + std::to_string(count - 1);
    for (int n = count - 2; n >= 0; --n) {
        expr = "(vf_lane == " + std::to_string(n) + "u ? " + std::string(prefix) + std::to_string(n) + " : " +
               expr + ")";
    }
    return std::string("    ") + type_decl + " " + prefix + " = " + expr + ";\n";
}

// RMSNorm weight and epsilon that the SWA write applies to raw `wkv` rows before RoPE.
struct SwaKvNorm {
    Array weight;
    float eps;
};

// Custom MLX primitive that donates each SWA ring buffer in place (zero copy, zero allocation)
// and fuses optional `kv_norm` RMSNorm + partial traditional RoPE + FP8-UE8M0 packing + direct
// slot writes for up to 28 lanes in one Metal compute dispatch. Falls back to an internal byte
// copy per lane when a COW mark prevents buffer donation.
class SwaRingWriteBatchPrimitive : public mx::Primitive {
public:
    SwaRingWriteBatchPrimitive(mx::Stream stream,
                               int dim,
                               int nope_dim,
                               int swa_gs,
                               std::vector<int32_t> params,
                               uint32_t donatable_mask,
                               std::optional<float> norm_eps = std::nullopt)
        : Primitive(stream),
          dim_(dim),
          nope_dim_(nope_dim),
          swa_gs_(swa_gs),
          params_(std::move(params)),
          donatable_mask_(donatable_mask),
          norm_eps_(norm_eps) {}

    void eval_cpu(const std::vector<Array>&, std::vector<Array>&) override {
        throw std::runtime_error("SwaRingWriteBatchPrimitive requires Metal");
    }

    void eval_gpu(const std::vector<Array>& inputs, std::vector<Array>& outputs) override {
        const int n_rings = static_cast<int>(outputs.size());
        const int n_slots = cohort_bind_slots(n_rings);
        const int n_rows = static_cast<int>(params_.size() / 4u);
        const int ring_base = ring_input_base();
        const auto& wkv = inputs[0];
        const auto& inv_freqs = inputs[1];
        auto& d = mx::metal::device(stream().device);
        auto& encoder = mx::metal::get_command_encoder(stream());
        auto* lib = library(d, n_slots, dim_, nope_dim_, swa_gs_, norm_eps_,
                            norm_eps_ ? inputs[2].dtype() : mx::float32);

        bool copied_any = false;
        for (int k = 0; k < n_rings; ++k) {
            const auto& in = inputs[static_cast<size_t>(ring_base + k)];
            auto& out = outputs[static_cast<size_t>(k)];
            const bool can_donate =
                in.flags().row_contiguous &&
                (in.is_donatable() ||
                 (((donatable_mask_ >> k) & 1u) != 0u &&
                  in.data_shared_ptr() && in.data_shared_ptr().use_count() == 1 &&
                  in.data_shared_ptr()->is_owned()));
            if (can_donate) {
                out.copy_shared_buffer(in);
            } else {
                out.set_data(mx::allocator::malloc(out.nbytes()));
                const uint32_t nbytes = static_cast<uint32_t>(out.nbytes());
                if ((nbytes % 16u) == 0u && (in.offset() % 16) == 0) {
                    auto* copy_k = d.get_kernel("swa_copy_u16", lib);
                    const uint32_t nvecs = nbytes / 16u;
                    encoder.set_compute_pipeline_state(copy_k);
                    encoder.set_input_array(in, 0);
                    encoder.set_output_array(out, 1);
                    encoder.set_bytes(nvecs, 2);
                    encoder.dispatch_threads(MTL::Size(nvecs, 1, 1), MTL::Size(256, 1, 1));
                } else {
                    auto* copy_k = d.get_kernel("swa_copy_bytes", lib);
                    encoder.set_compute_pipeline_state(copy_k);
                    encoder.set_input_array(in, 0);
                    encoder.set_output_array(out, 1);
                    encoder.set_bytes(nbytes, 2);
                    encoder.dispatch_threads(MTL::Size(nbytes, 1, 1), MTL::Size(256, 1, 1));
                }
                copied_any = true;
            }
        }
        if (copied_any) {
            encoder.barrier();
        }

        const int ring_slot = norm_eps_ ? 4 : 3;
        auto* write_k = d.get_kernel("swa_write_batch", lib);
        encoder.set_compute_pipeline_state(write_k);
        encoder.set_input_array(wkv, 0);
        encoder.set_input_array(inv_freqs, 1);
        encoder.set_bytes(params_.data(), params_.size(), 2);
        if (norm_eps_) {
            encoder.set_input_array(inputs[2], 3);
        }
        for (int slot = 0; slot < n_slots; ++slot) {
            encoder.set_output_array(outputs[static_cast<size_t>(std::min(slot, n_rings - 1))], ring_slot + slot);
        }
        encoder.dispatch_threadgroups(MTL::Size(1, 1, n_rows),
                                      MTL::Size(threads(dim_, swa_gs_, norm_eps_.has_value()), 1, 1));
    }

    DEFINE_NAME(Dsv41SwaRingWriteBatch)

    std::vector<mx::Shape> output_shapes(const std::vector<Array>& inputs) override {
        std::vector<mx::Shape> shapes;
        const size_t base = static_cast<size_t>(ring_input_base());
        shapes.reserve(inputs.size() - base);
        for (size_t i = base; i < inputs.size(); ++i) {
            shapes.push_back(inputs[i].shape());
        }
        return shapes;
    }

    bool is_equivalent(const Primitive& other) const override {
        const auto& rhs = static_cast<const SwaRingWriteBatchPrimitive&>(other);
        return dim_ == rhs.dim_ && nope_dim_ == rhs.nope_dim_ &&
               swa_gs_ == rhs.swa_gs_ && donatable_mask_ == rhs.donatable_mask_ &&
               params_ == rhs.params_ && norm_eps_ == rhs.norm_eps_;
    }

private:
    int ring_input_base() const { return norm_eps_ ? 3 : 2; }

    // A fused RMSNorm reduces each row in exactly one simdgroup.
    static int threads(int dim, int swa_gs, bool norm) {
        const int groups = dim / swa_gs;
        return norm ? 32 : std::min(128, ((groups + 31) / 32) * 32);
    }

    static MTL::Library* library(mx::metal::Device& device, int n_slots, int dim, int nope_dim, int swa_gs,
                                 std::optional<float> norm_eps, mx::Dtype weight_dtype) {
        const int groups = dim / swa_gs;
        const int stride = dim + groups;
        const bool norm = norm_eps.has_value();
        const bool weight_bf16 = weight_dtype == mx::bfloat16;
        const uint32_t eps_bits = norm ? std::bit_cast<uint32_t>(*norm_eps) : 0u;
        const std::string lib_name = "vf_dsv41_swa_write_batch_" + std::to_string(n_slots) + "_" +
                                     std::to_string(dim) + "_" + std::to_string(nope_dim) + "_" +
                                     std::to_string(swa_gs) +
                                     (norm ? std::string(weight_bf16 ? "_nb" : "_nf") + std::to_string(eps_bits)
                                           : std::string());
        return device.get_library(lib_name, [&] {
            std::string src = "#include <metal_stdlib>\nusing namespace metal;\n";
            src += quant::kQuantMetalHeader;
            src += "\nconstant constexpr uint DIM = " + std::to_string(dim) + "u;\n";
            src += "constant constexpr uint NOPE_DIM = " + std::to_string(nope_dim) + "u;\n";
            src += "constant constexpr uint GS = " + std::to_string(swa_gs) + "u;\n";
            src += "constant constexpr uint GROUPS = " + std::to_string(groups) + "u;\n";
            src += "constant constexpr uint STRIDE = " + std::to_string(stride) + "u;\n";
            src += "constant constexpr uint THREADS = " + std::to_string(threads(dim, swa_gs, norm)) + "u;\n";
            if (norm) {
                src += "constant constexpr uint VECTORS = " + std::to_string(dim / 4) + "u;\n";
                src += "constant constexpr uint EPS_BITS = " + std::to_string(eps_bits) + "u;\n";
                src += "#define SWA_SRC4(o) packed_bfloat4(normed[(o) / 4u])\n";
                src += "#define SWA_SRC(o) ((const threadgroup bfloat*)normed)[(o)]\n";
            } else {
                src += "#define SWA_SRC4(o) (*(const device packed_bfloat4*)(wkv + src_row * DIM + (o)))\n";
                src += "#define SWA_SRC(o) wkv[src_row * DIM + (o)]\n";
            }
            src += R"metal(
kernel void swa_copy_u16(
    const device uint4* src [[buffer(0)]],
    device uint4* dst [[buffer(1)]],
    const constant uint& nvecs [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid < nvecs) {
        dst[gid] = src[gid];
    }
}

kernel void swa_copy_bytes(
    const device uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    const constant uint& nbytes [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid < nbytes) {
        dst[gid] = src[gid];
    }
}

kernel void swa_write_batch(
    const device bfloat* wkv [[buffer(0)]],
    const device float* inv_freqs [[buffer(1)]],
    const constant int* params [[buffer(2)]],
)metal";
            const int ring_slot = norm ? 4 : 3;
            if (norm) {
                src += std::string("    const device ") + (weight_bf16 ? "bfloat" : "float") +
                       "* norm_w [[buffer(3)]],\n";
            }
            for (int k = 0; k < n_slots; ++k) {
                src += "    device uchar* ring_out" + std::to_string(k) + " [[buffer(" +
                       std::to_string(ring_slot + k) + ")]],\n";
            }
            src += R"metal(    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]]) {
    const uint row_idx = tgid.z;
    const uint tid = tid3.x;
    const uint src_row = uint(params[row_idx * 4u]);
    const float pos = float(params[row_idx * 4u + 1u]);
    const uint slot = uint(params[row_idx * 4u + 2u]);
    const uint vf_lane = uint(params[row_idx * 4u + 3u]);
)metal";
            src += swa_write_select_ptr("ring_out", "device uchar*", n_slots);
            if (norm) {
                // Same reduction and rounding order as `vf_dsv41_rms_norm` with THREADS == 32.
                src += R"metal(    threadgroup bfloat4 normed[VECTORS];
    {
        #pragma clang fp reassociate(off) contract(off)
        const auto input = (const device packed_bfloat4*)wkv + size_t(src_row) * VECTORS;
        float sum = 0.0f;
        for (uint v = tid; v < VECTORS; v += THREADS) {
            const float4 values = float4(input[v]);
            for (uint i = 0; i < 4; ++i) sum += values[i] * values[i];
        }
        sum = simd_sum(sum);
        const float inv_rms =
            metal::precise::rsqrt(sum * (1.0f / float(VECTORS * 4)) + as_type<float>(EPS_BITS));
        for (uint v = tid; v < VECTORS; v += THREADS) {
            const float4 values = float4(input[v]);
            const float4 scales = float4(norm_w[v * 4], norm_w[v * 4 + 1],
                                         norm_w[v * 4 + 2], norm_w[v * 4 + 3]);
            normed[v] = bfloat4((values * inv_rms) * scales);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
)metal";
            }
            src += R"metal(    device uchar* dst_row = ring_out + size_t(slot) * size_t(STRIDE);
    for (uint g = tid; g < GROUPS; g += THREADS) {
        float vals[GS];
        const uint col_base = g * GS;
        if (col_base + GS <= NOPE_DIM && (GS % 4u) == 0u) {
            for (uint j = 0u; j < GS; j += 4u) {
                const packed_bfloat4 v = SWA_SRC4(col_base + j);
                vals[j] = float(v.x);
                vals[j + 1u] = float(v.y);
                vals[j + 2u] = float(v.z);
                vals[j + 3u] = float(v.w);
            }
        } else {
            for (uint j = 0u; j < GS; j += 2u) {
                const uint col = col_base + j;
                const float re = float(SWA_SRC(col));
                const float im = float(SWA_SRC(col + 1u));
                if (col < NOPE_DIM) {
                    vals[j] = re;
                    vals[j + 1u] = im;
                } else {
                    const uint rp = (col - NOPE_DIM) >> 1;
                    const float angle = pos * inv_freqs[rp];
                    const float c = cos(angle);
                    const float s = sin(angle);
                    const bfloat r0 = bfloat(re * c - im * s);
                    const bfloat r1 = bfloat(re * s + im * c);
                    vals[j] = float(r0);
                    vals[j + 1u] = float(r1);
                }
            }
        }
        float amax = 1e-4f;
        for (uint j = 0u; j < GS; ++j) {
            amax = max(amax, fabs(vals[j]));
        }
        const uchar sc_u8 = dsv41_f32_ceil_pow2_ue8m0(amax * (1.0f / 448.0f));
        const float sc = dsv41_ue8m0_to_f32(sc_u8);
        dst_row[DIM + g] = sc_u8;
        for (uint j = 0u; j < GS; ++j) {
            const float q = clamp(vals[j] / sc, -448.0f, 448.0f);
            dst_row[col_base + j] = dsv41_f32_to_e4m3fn(q);
        }
    }
}
)metal";
            return src;
        });
    }

    int dim_;
    int nope_dim_;
    int swa_gs_;
    std::vector<int32_t> params_;
    uint32_t donatable_mask_ = 0u;
    std::optional<float> norm_eps_;
};

// Batched 0-ULP partial RoPE + FP8-UE8M0 packing + in-place SWA ring write across ragged cohort lanes.
// Binds up to 28 distinct ring buffers and 256 rows per Metal dispatch and falls back safely on CPU
// or non-standard shapes.
// With `kv_norm`, `wkv` holds raw projection rows and the write applies `kv_norm` first.
inline std::vector<Array> swa_write_cohort_gpu(const Array& wkv,
                                               const Array& inv_freqs,
                                               const std::vector<int>& starts,
                                               const std::vector<int>& lengths,
                                               const std::vector<PagedSwaRing*>& rings,
                                               int rope_dim,
                                               int swa_gs,
                                               const SwaKvNorm* kv_norm = nullptr) {
    const int width = static_cast<int>(rings.size());
    if (starts.size() != rings.size() || lengths.size() != rings.size()) {
        throw std::invalid_argument("swa_write_cohort_gpu starts/lengths/rings size mismatch");
    }
    if (width == 0) {
        if (wkv.ndim() != 2 || wkv.shape(0) != 0) {
            throw std::invalid_argument("swa_write_cohort_gpu non-empty wkv for empty cohort");
        }
        return {};
    }
    if (wkv.ndim() != 2 || wkv.shape(1) <= 0) {
        throw std::invalid_argument("swa_write_cohort_gpu invalid wkv shape");
    }
    const int dim = wkv.shape(1);
    if (swa_gs <= 0 || (swa_gs % 2) != 0 || (dim % swa_gs) != 0) {
        throw std::invalid_argument("swa_write_cohort_gpu invalid swa_gs");
    }
    if (rope_dim < 0 || rope_dim > dim || (rope_dim % 2) != 0) {
        throw std::invalid_argument("swa_write_cohort_gpu invalid rope_dim");
    }
    if (inv_freqs.ndim() != 1 || inv_freqs.shape(0) < rope_dim / 2) {
        throw std::invalid_argument("swa_write_cohort_gpu invalid inv_freqs shape");
    }
    const int nope_dim = dim - rope_dim;
    const int groups = dim / swa_gs;
    const int swa_stride = dim + groups;
    int64_t total_rows = 0;
    for (int i = 0; i < width; ++i) {
        const auto* ring = rings[static_cast<size_t>(i)];
        if (ring == nullptr || ring->page_count() != 1u) {
            throw std::invalid_argument("swa_write_cohort_gpu null or uninitialized ring");
        }
        const int len = lengths[static_cast<size_t>(i)];
        if (len < 1) {
            throw std::invalid_argument("swa_write_cohort_gpu invalid lane length");
        }
        if (ring->ring_size() <= 0 || ring->stride() != swa_stride) {
            throw std::invalid_argument("swa_write_cohort_gpu invalid ring geometry");
        }
        if (len > ring->ring_size()) {
            throw std::invalid_argument("swa_write_cohort_gpu lane length exceeds ring size");
        }
        const int start = starts[static_cast<size_t>(i)];
        if (start < 0 || start > std::numeric_limits<int>::max() - len) {
            throw std::invalid_argument("swa_write_cohort_gpu invalid start position");
        }
        const Array arr = ring->ring_array();
        if (arr.ndim() != 2 || arr.shape(0) != ring->ring_size() ||
            arr.shape(1) != swa_stride || arr.dtype() != mx::uint8) {
            throw std::invalid_argument("swa_write_cohort_gpu invalid ring array layout");
        }
        total_rows += len;
    }
    if (total_rows > std::numeric_limits<int>::max() ||
        static_cast<int64_t>(wkv.shape(0)) != total_rows) {
        throw std::invalid_argument("swa_write_cohort_gpu invalid wkv shape");
    }

    const bool gpu = mx::default_device() == mx::Device::gpu && mx::metal::is_available();
    // The fused RMSNorm repeats the row reduction of `vf_dsv41_rms_norm`, so `wkv` must qualify for it.
    if (kv_norm && (!gpu || swa_gs > 64 || wkv.dtype() != mx::bfloat16 || !rms_norm_one_simdgroup(dim) ||
                    !rms_norm_row_reduction(wkv) || kv_norm->weight.ndim() != 1 || kv_norm->weight.shape(0) != dim ||
                    (kv_norm->weight.dtype() != mx::bfloat16 && kv_norm->weight.dtype() != mx::float32))) {
        return swa_write_cohort_gpu(rms_norm(wkv, kv_norm->weight, kv_norm->eps), inv_freqs, starts, lengths,
                                    rings, rope_dim, swa_gs);
    }
    if (!gpu) {
        return swa_write_cohort_cpu(wkv, inv_freqs, starts, lengths, rings, rope_dim, swa_gs);
    }
    if (swa_gs > 64) {
        return swa_write_cohort_stock(wkv, inv_freqs, starts, lengths, rings, rope_dim, swa_gs);
    }

    auto wkv_cont = mx::contiguous(wkv.dtype() == mx::bfloat16 ? wkv : mx::astype(wkv, mx::bfloat16));
    auto inv_cont = mx::contiguous(inv_freqs.dtype() == mx::float32 ? inv_freqs : mx::astype(inv_freqs, mx::float32));
    const auto stream = mx::default_stream(mx::Device::gpu);
    const std::optional<float> norm_eps = kv_norm ? std::optional<float>(kv_norm->eps) : std::nullopt;
    // The norm weight takes one of the 31 Metal buffer slots.
    const int max_lanes = kSwaWriteMaxLanesPerChunk - (kv_norm ? 1 : 0);
    const auto fixed_inputs = [&] {
        std::vector<Array> inputs{wkv_cont, inv_cont};
        if (kv_norm) inputs.push_back(mx::contiguous(kv_norm->weight));
        return inputs;
    };

    std::vector<Array> swa_sources;
    swa_sources.reserve(static_cast<size_t>(width));

    int base = 0;
    int row_offset = 0;
    while (base < width) {
        if (lengths[static_cast<size_t>(base)] > kSwaWriteMaxRowsPerChunk) {
            auto& ring = *rings[static_cast<size_t>(base)];
            const int ring_size = ring.ring_size();
            const int start = starts[static_cast<size_t>(base)];
            const int len = lengths[static_cast<size_t>(base)];
            int written = 0;
            while (written < len) {
                const int take = std::min(len - written, kSwaWriteMaxRowsPerChunk);
                std::vector<int32_t> pvals(static_cast<size_t>(take) * 4u);
                for (int r = 0; r < take; ++r) {
                    const int pos = start + written + r;
                    pvals[static_cast<size_t>(r) * 4u] = row_offset + written + r;
                    pvals[static_cast<size_t>(r) * 4u + 1u] = pos;
                    pvals[static_cast<size_t>(r) * 4u + 2u] = pos % ring_size;
                    pvals[static_cast<size_t>(r) * 4u + 3u] = 0;
                }
                const uint32_t donatable_mask = ring.is_donatable_exclusive() ? 1u : 0u;
                Array arr = ring.ring_array();
                if (!arr.flags().row_contiguous) {
                    arr = mx::contiguous(arr);
                }
                std::vector<Array> inputs = fixed_inputs();
                inputs.push_back(std::move(arr));
                auto outs = Array::make_arrays(
                    {{ring_size, swa_stride}}, {mx::uint8},
                    std::make_shared<SwaRingWriteBatchPrimitive>(stream, dim, nope_dim, swa_gs,
                                                                 std::move(pvals), donatable_mask, norm_eps),
                    std::move(inputs));
                ring.replace_ring_gpu(std::move(outs[0]), start + written, take);
                written += take;
            }
            swa_sources.push_back(ring.ring_array());
            row_offset += len;
            ++base;
            continue;
        }

        std::vector<const PagedSwaRing*> seen;
        seen.reserve(static_cast<size_t>(max_lanes));
        int end = base;
        int chunk_rows = 0;
        while (end < width && (end - base) < max_lanes) {
            const int len = lengths[static_cast<size_t>(end)];
            if (chunk_rows + len > kSwaWriteMaxRowsPerChunk) {
                break;
            }
            const auto* r = rings[static_cast<size_t>(end)];
            if (std::find(seen.begin(), seen.end(), r) != seen.end()) {
                break;
            }
            seen.push_back(r);
            chunk_rows += len;
            ++end;
        }

        const int chunk_n = end - base;
        std::vector<int32_t> pvals;
        pvals.reserve(static_cast<size_t>(chunk_rows) * 4u);
        std::vector<Array> inputs = fixed_inputs();
        std::vector<mx::Shape> out_shapes;
        std::vector<mx::Dtype> out_dtypes;
        inputs.reserve(inputs.size() + static_cast<size_t>(chunk_n));
        out_shapes.reserve(static_cast<size_t>(chunk_n));
        out_dtypes.reserve(static_cast<size_t>(chunk_n));

        uint32_t donatable_mask = 0u;
        int cur_row = row_offset;
        for (int k = 0; k < chunk_n; ++k) {
            const int idx = base + k;
            const auto* r = rings[static_cast<size_t>(idx)];
            const int ring_size = r->ring_size();
            const int start = starts[static_cast<size_t>(idx)];
            const int len = lengths[static_cast<size_t>(idx)];
            for (int r_idx = 0; r_idx < len; ++r_idx) {
                const int pos = start + r_idx;
                pvals.push_back(cur_row + r_idx);
                pvals.push_back(pos);
                pvals.push_back(pos % ring_size);
                pvals.push_back(k);
            }
            cur_row += len;
            if (r->is_donatable_exclusive()) {
                donatable_mask |= (1u << k);
            }
            Array arr = r->ring_array();
            if (!arr.flags().row_contiguous) {
                arr = mx::contiguous(arr);
            }
            inputs.push_back(std::move(arr));
            out_shapes.push_back({ring_size, swa_stride});
            out_dtypes.push_back(mx::uint8);
        }

        auto outs = Array::make_arrays(
            std::move(out_shapes), std::move(out_dtypes),
            std::make_shared<SwaRingWriteBatchPrimitive>(stream, dim, nope_dim, swa_gs, std::move(pvals),
                                                         donatable_mask, norm_eps),
            std::move(inputs));

        for (int k = 0; k < chunk_n; ++k) {
            auto& ring = *rings[static_cast<size_t>(base + k)];
            ring.replace_ring_gpu(std::move(outs[static_cast<size_t>(k)]),
                                  starts[static_cast<size_t>(base + k)],
                                  lengths[static_cast<size_t>(base + k)]);
            swa_sources.push_back(ring.ring_array());
        }
        row_offset = cur_row;
        base = end;
    }

    return swa_sources;
}

inline std::vector<Array> swa_write_cohort_gpu(const Array& wkv,
                                               const Array& inv_freqs,
                                               const std::vector<int>& starts,
                                               const std::vector<PagedSwaRing*>& rings,
                                               int rope_dim,
                                               int swa_gs,
                                               const SwaKvNorm* kv_norm = nullptr) {
    return swa_write_cohort_gpu(wkv, inv_freqs, starts, std::vector<int>(rings.size(), 1), rings, rope_dim, swa_gs,
                                kv_norm);
}

// Post-SWA-write lane preparation: CSA2 compressor, indexer and global slot selection.
inline SparseAttnLane attention_prepare_lane_after_swa(const Array& x_norm,
                                                       Array q,
                                                       Array swa_src,
                                                       int swa_base,
                                                       bool can_use_ring,
                                                       const std::optional<Array>& iq_in,
                                                       const std::optional<Array>& iw_in,
                                                       int start_pos,
                                                       int layer,
                                                       Session& session,
                                                       LaneSharedAttn& shared,
                                                       const Weights& weights,
                                                       const std::string& layer_prefix,
                                                       const Array& inv_freqs,
                                                       bool exact_lanes,
                                                       bool skip_owner_compress = false,
                                                       int swa_valid_start = 0,
                                                       bool shard_prefill = false,
                                                       const PrecomputedOwnerProjection* precomputed_owner = nullptr) {
    const Config& cfg = session.config;
    const int seqlen = x_norm.shape(0);
    swa_valid_start = std::max(swa_valid_start, shared.swa_valid_start);
    const std::string p = layer_prefix + ".attn";
    auto& ring = session.swa_rings[static_cast<size_t>(layer)];

    // CSA2 compressed KV and Indexer on GPU.
    const int ratio = cfg.compress_ratio(layer);
    if (ratio > 0 && cfg.is_kv_source(layer) && !skip_owner_compress) {
        compress_and_append_owner(x_norm, start_pos, layer, session, weights, p, exact_lanes, inv_freqs,
                                  precomputed_owner);
    }

    std::optional<Array> iq;
    if (ratio > 0 && cfg.is_index_source(layer) && (start_pos + seqlen) / ratio > 0) {
        iq = rope::apply_partial_traditional_gpu(*iq_in, inv_freqs, start_pos, 1, cfg.rope_head_dim, false);
        iq = quant::fp4_ue8m0_bf16_gpu(*iq, cfg.index_k_group_size);
        profile_eval(ProfilePhase::indexer_query, *iq, *iw_in);
    }
    auto [global_main, topk_arg, has_global] = attention_select_globals(
        iq ? &*iq : nullptr, iw_in ? &*iw_in : nullptr, start_pos, seqlen, layer, session, shared, shard_prefill);

    return SparseAttnLane{std::move(q), std::move(swa_src), std::move(global_main), std::move(topk_arg),
                          inv_freqs, start_pos, cfg.window_size, ring.ring_size(), swa_valid_start,
                          swa_base, can_use_ring, has_global};
}

inline std::atomic<uint64_t> swa_rope_pack_fp8_hits{0};

// Set VESPERFORGE_DSV41_SWA_ROPE_PACK_FP8=0 to disable fused SWA KV RoPE + FP8 packing.
inline bool swa_rope_pack_fp8_enabled() {
    const char* flag = std::getenv("VESPERFORGE_DSV41_SWA_ROPE_PACK_FP8");
    return !(flag && flag[0] == '0' && flag[1] == '\0');
}

inline bool swa_rope_pack_fp8_dims_fit_int32(int64_t rows, int64_t dim, int64_t rope_dim, int64_t gs) noexcept {
    constexpr int64_t kMaxI32 = static_cast<int64_t>(std::numeric_limits<int>::max());
    if (rows <= 0 || dim <= 0 || gs <= 0 || (dim % gs) != 0 || rope_dim < 0 || rope_dim > dim || (rope_dim % 2) != 0) {
        return false;
    }
    const int64_t groups = dim / gs;
    if (dim > kMaxI32 - groups) {
        return false;
    }
    const int64_t stride = dim + groups;
    if (rows > kMaxI32 / stride || rows > kMaxI32 / dim) {
        return false;
    }
    const int64_t half_rope = rope_dim / 2;
    if (half_rope > 0 && rows > kMaxI32 / half_rope) {
        return false;
    }
    return true;
}

inline void validate_swa_rope_pack_fp8_dims(int64_t rows, int64_t dim, int64_t rope_dim, int64_t gs) {
    if (!swa_rope_pack_fp8_dims_fit_int32(rows, dim, rope_dim, gs)) {
        throw std::overflow_error("swa_rope_pack_fp8_gpu dimensions exceed int32 indexing bounds");
    }
}

// Single-pass partial traditional RoPE + FP8-UE8M0 packing (gs=32, 8 lanes per group).
inline Array swa_rope_pack_fp8_gpu(const Array& x,
                                   const Array& inv_freqs,
                                   int start_pos,
                                   int stride_pos,
                                   int rope_dim,
                                   int gs = 32) {
    const bool shape_ok = mx::default_device() == mx::Device::gpu && mx::metal::is_available() &&
                          x.ndim() == 2 && x.shape(0) > 0 && x.shape(1) >= 32 &&
                          (x.shape(1) % 32 == 0) &&
                          x.shape(1) <= std::numeric_limits<int>::max() - (x.shape(1) / 32) &&
                          gs == 32 &&
                          rope_dim > 0 && (rope_dim % 4 == 0) && rope_dim <= x.shape(1) &&
                          x.dtype() == mx::bfloat16 &&
                          inv_freqs.ndim() == 1 && inv_freqs.shape(0) >= rope_dim / 2 &&
                          inv_freqs.dtype() == mx::float32 &&
                          is_known_row_contiguous(x) && is_known_row_contiguous(inv_freqs) &&
                          static_cast<int64_t>(x.shape(0)) * static_cast<int64_t>(x.shape(1) / 32) <=
                              static_cast<int64_t>((std::numeric_limits<int>::max() / 256) * 32);
    if (shape_ok && swa_rope_pack_fp8_enabled()) {
        swa_rope_pack_fp8_hits.fetch_add(1, std::memory_order_relaxed);
        const int rows = x.shape(0);
        const int dim = x.shape(1);
        const int groups = dim / 32;
        const int stride = dim + groups;
        const int total_g = rows * groups;
        const int threads = ((total_g + 31) / 32) * 256;
        static const auto kernel = vf::metal_kernel(
            "vf_dsv41_swa_rope_pack_fp8",
            {"x", "inv_freqs", "params"},
            {"out"},
            R"metal(
            const uint tid = thread_position_in_grid.x;
            const uint total_g = uint(params[3]);
            const uint gid = tid >> 3;
            if (gid >= total_g) return;
            const uint sub_lane = tid & 7u;
            const uint row = gid / uint(GROUPS);
            const uint g = gid % uint(GROUPS);
            const uint col = g * 32u + sub_lane * 4u;
            const uint rope_start = uint(DIM - ROPE);

            const size_t src_idx4 = size_t(row) * size_t(DIM >> 2) + size_t(col >> 2);
            const packed_bfloat4 pv = ((const device packed_bfloat4*)x)[src_idx4];
            float4 fv = float4(pv);
            if (col >= rope_start) {
                const float pos = float(params[1] + int(row) * params[2]);
                const uint rp = (col - rope_start) >> 1;
                const float a0 = pos * inv_freqs[rp];
                const float c0 = cos(a0);
                const float s0 = sin(a0);
                const float a1 = pos * inv_freqs[rp + 1u];
                const float c1 = cos(a1);
                const float s1 = sin(a1);
                fv = float4(bfloat4(
                    bfloat(fv.x * c0 - fv.y * s0), bfloat(fv.x * s0 + fv.y * c0),
                    bfloat(fv.z * c1 - fv.w * s1), bfloat(fv.z * s1 + fv.w * c1)));
            }
            float amax = 1e-4f;
            amax = max(amax, fabs(fv.x));
            amax = max(amax, fabs(fv.y));
            amax = max(amax, fabs(fv.z));
            amax = max(amax, fabs(fv.w));
            amax = max(amax, simd_shuffle_xor(amax, 1u));
            amax = max(amax, simd_shuffle_xor(amax, 2u));
            amax = max(amax, simd_shuffle_xor(amax, 4u));
            const uchar sc_u8 = dsv41_f32_ceil_pow2_ue8m0(amax * (1.0f / 448.0f));
            const float sc = dsv41_ue8m0_to_f32(sc_u8);
            const size_t dst_base = size_t(row) * size_t(STRIDE);
            if (sub_lane == 0u) {
                out[dst_base + size_t(DIM) + size_t(g)] = sc_u8;
            }
            const size_t dst_q = dst_base + size_t(col);
            out[dst_q + 0ul] = dsv41_f32_to_e4m3fn(clamp(fv.x / sc, -448.0f, 448.0f));
            out[dst_q + 1ul] = dsv41_f32_to_e4m3fn(clamp(fv.y / sc, -448.0f, 448.0f));
            out[dst_q + 2ul] = dsv41_f32_to_e4m3fn(clamp(fv.z / sc, -448.0f, 448.0f));
            out[dst_q + 3ul] = dsv41_f32_to_e4m3fn(clamp(fv.w / sc, -448.0f, 448.0f));
            )metal",
            quant::kQuantMetalHeader,
            true);
        const int32_t pvals[4] = {rows, start_pos, stride_pos, total_g};
        return kernel(
            {x, inv_freqs, Array(pvals, {4}, mx::int32)},
            {{rows, stride}},
            {mx::uint8},
            {threads, 1, 1},
            {256, 1, 1},
            {{"DIM", dim}, {"ROPE", rope_dim}, {"GROUPS", groups}, {"STRIDE", stride}},
            std::nullopt,
            false,
            {})[0];
    }
    if (x.ndim() == 2) {
        validate_swa_rope_pack_fp8_dims(x.shape(0), x.shape(1), rope_dim, gs);
    }
    auto wkv = rope::apply_partial_traditional_gpu(x, inv_freqs, start_pos, stride_pos, rope_dim, false);
    return quant::pack_fp8_ue8m0_gpu(wkv, gs);
}

inline std::atomic<uint64_t> swa_rope_pack_fp8_stitch_hits{0};

// Set VESPERFORGE_DSV41_FUSED_SWA_STITCH=0 to disable fused SWA ring-prefix stitch + RoPE + FP8 packing.
inline bool swa_rope_pack_fp8_stitch_enabled() {
    const char* flag = std::getenv("VESPERFORGE_DSV41_FUSED_SWA_STITCH");
    return !(flag && flag[0] == '0' && flag[1] == '\0');
}

// Single-pass ring-prefix copy + partial traditional RoPE + FP8-UE8M0 packing (gs=32).
// Produces contiguous [old_valid + seqlen, dim + dim / 32] uint8 without intermediate
// swa_packed or ring-wraparound old_prefix allocations.
inline Array swa_rope_pack_fp8_stitch_gpu(const Array& wkv_in,
                                          const Array& old_ring,
                                          const Array& inv_freqs,
                                          int start_pos,
                                          int stride_pos,
                                          int rope_dim,
                                          int old_valid,
                                          int s0,
                                          int ring_size,
                                          int gs = 32) {
    const int seqlen = (wkv_in.ndim() == 2) ? wkv_in.shape(0) : 0;
    const int dim = (wkv_in.ndim() == 2) ? wkv_in.shape(1) : 0;
    const int groups = (dim > 0 && gs > 0) ? (dim / gs) : 0;
    const int stride = (dim > 0 && dim <= std::numeric_limits<int>::max() - groups) ? (dim + groups) : 0;
    const int64_t total_rows_i64 = static_cast<int64_t>(old_valid) + static_cast<int64_t>(seqlen);
    const bool shape_ok = mx::default_device() == mx::Device::gpu && mx::metal::is_available() &&
                          wkv_in.ndim() == 2 && seqlen > 0 && dim >= 32 && (dim % 32 == 0) &&
                          stride > 0 && gs == 32 &&
                          rope_dim > 0 && (rope_dim % 4 == 0) && rope_dim <= dim &&
                          wkv_in.dtype() == mx::bfloat16 &&
                          inv_freqs.ndim() == 1 && inv_freqs.shape(0) >= rope_dim / 2 &&
                          inv_freqs.dtype() == mx::float32 &&
                          old_valid > 0 && ring_size > 0 && old_valid <= ring_size &&
                          s0 >= 0 && s0 < ring_size &&
                          old_ring.ndim() == 2 && old_ring.shape(0) == ring_size &&
                          old_ring.shape(1) == stride && old_ring.dtype() == mx::uint8 &&
                          is_known_row_contiguous(wkv_in) && is_known_row_contiguous(old_ring) &&
                          is_known_row_contiguous(inv_freqs) &&
                          wkv_in.size() >= 8 && old_ring.size() >= 8 && inv_freqs.size() >= 8 &&
                          total_rows_i64 <= std::numeric_limits<int>::max() &&
                          swa_rope_pack_fp8_dims_fit_int32(total_rows_i64, dim, rope_dim, gs);
    if (shape_ok && swa_rope_pack_fp8_stitch_enabled() && swa_rope_pack_fp8_enabled()) {
        swa_rope_pack_fp8_stitch_hits.fetch_add(1, std::memory_order_relaxed);
        const int total_rows = static_cast<int>(total_rows_i64);
        const int row_lanes = groups * 8;
        const int rows_per_tg =
            (row_lanes >= 32 && row_lanes <= 128 && (256 % row_lanes) == 0) ? (256 / row_lanes) : 1;
        constexpr int tg_x = 256;
        const int num_tgs = (total_rows + rows_per_tg - 1) / rows_per_tg;
        static const auto kernel = vf::metal_kernel(
            "vf_dsv41_swa_rope_pack_fp8_stitch",
            {"wkv_in", "old_ring", "inv_freqs", "meta"},
            {"swa_src"},
            R"metal(
            const uint tg_tid = thread_position_in_threadgroup.x;
            const uint local_r = (ROWS_PER_TG > 1) ? (tg_tid / uint(ROW_LANES)) : 0u;
            const uint tid = (ROWS_PER_TG > 1) ? (tg_tid % uint(ROW_LANES)) : tg_tid;
            const uint row = threadgroup_position_in_grid.x * uint(ROWS_PER_TG) + local_r;
            const uint old_valid = uint(meta[0]);
            const uint seqlen = uint(meta[1]);
            if (row >= old_valid + seqlen) return;

            const size_t dst_base = size_t(row) * size_t(STRIDE);
            if (row < old_valid) {
                const uint s0_u = uint(meta[4]);
                const uint ring_size_u = uint(meta[5]);
                uint src_row = s0_u + row;
                if (src_row >= ring_size_u) src_row -= ring_size_u;
                const size_t src_base = size_t(src_row) * size_t(STRIDE);
                const uint vec_bytes = uint(STRIDE) & ~3u;
                const uint step_bytes = uint((ROWS_PER_TG > 1) ? ROW_LANES : TG_X) * 4u;
                for (uint b = tid * 4u; b < vec_bytes; b += step_bytes) {
                    const packed_uchar4 v = *(const device packed_uchar4*)(old_ring + src_base + size_t(b));
                    *(device packed_uchar4*)(swa_src + dst_base + size_t(b)) = v;
                }
                const uint tail = uint(STRIDE) & 3u;
                if (tid < tail) {
                    const size_t tb = size_t(vec_bytes + tid);
                    swa_src[dst_base + tb] = old_ring[src_base + tb];
                }
                return;
            }

            const uint new_row = row - old_valid;
            const uint rope_start = uint(DIM - ROPE);
            const uint step_lanes = uint((ROWS_PER_TG > 1) ? ROW_LANES : TG_X);
            const float pos = float(meta[2] + int(new_row) * meta[3]);
            for (uint lane = tid; lane < uint(ROW_LANES); lane += step_lanes) {
                const uint g = lane >> 3;
                const uint sub_lane = lane & 7u;
                const uint col = g * 32u + sub_lane * 4u;
                const size_t src_idx4 = size_t(new_row) * size_t(DIM >> 2) + size_t(col >> 2);
                const packed_bfloat4 pv = ((const device packed_bfloat4*)wkv_in)[src_idx4];
                float4 fv = float4(pv);
                if (col >= rope_start) {
                    const uint rp = (col - rope_start) >> 1;
                    const float a0 = pos * inv_freqs[rp];
                    const float c0 = cos(a0);
                    const float s0_r = sin(a0);
                    const float a1 = pos * inv_freqs[rp + 1u];
                    const float c1 = cos(a1);
                    const float s1_r = sin(a1);
                    fv = float4(bfloat4(
                        bfloat(fv.x * c0 - fv.y * s0_r), bfloat(fv.x * s0_r + fv.y * c0),
                        bfloat(fv.z * c1 - fv.w * s1_r), bfloat(fv.z * s1_r + fv.w * c1)));
                }
                float amax = 1e-4f;
                amax = max(amax, fabs(fv.x));
                amax = max(amax, fabs(fv.y));
                amax = max(amax, fabs(fv.z));
                amax = max(amax, fabs(fv.w));
                amax = max(amax, simd_shuffle_xor(amax, 1u));
                amax = max(amax, simd_shuffle_xor(amax, 2u));
                amax = max(amax, simd_shuffle_xor(amax, 4u));
                const uchar sc_u8 = dsv41_f32_ceil_pow2_ue8m0(amax * (1.0f / 448.0f));
                const float sc = dsv41_ue8m0_to_f32(sc_u8);
                if (sub_lane == 0u) {
                    swa_src[dst_base + size_t(DIM) + size_t(g)] = sc_u8;
                }
                const size_t dst_q = dst_base + size_t(col);
                *(device packed_uchar4*)(swa_src + dst_q) = packed_uchar4(
                    dsv41_f32_to_e4m3fn(clamp(fv.x / sc, -448.0f, 448.0f)),
                    dsv41_f32_to_e4m3fn(clamp(fv.y / sc, -448.0f, 448.0f)),
                    dsv41_f32_to_e4m3fn(clamp(fv.z / sc, -448.0f, 448.0f)),
                    dsv41_f32_to_e4m3fn(clamp(fv.w / sc, -448.0f, 448.0f)));
            }
            )metal",
            quant::kQuantMetalHeader,
            true);
        const int32_t mvals[8] = {old_valid, seqlen, start_pos, stride_pos, s0, ring_size, 0, 0};
        return kernel(
            {wkv_in, old_ring, inv_freqs, Array(mvals, {8}, mx::int32)},
            {{total_rows, stride}},
            {mx::uint8},
            {num_tgs * tg_x, 1, 1},
            {tg_x, 1, 1},
            {{"DIM", dim}, {"ROPE", rope_dim}, {"GROUPS", groups}, {"STRIDE", stride},
             {"ROW_LANES", row_lanes}, {"ROWS_PER_TG", rows_per_tg}, {"TG_X", tg_x}},
            std::nullopt,
            false,
            {})[0];
    }

    auto swa_packed = swa_rope_pack_fp8_gpu(wkv_in, inv_freqs, start_pos, stride_pos, rope_dim, gs);
    const int swa_stride = swa_packed.shape(1);
    Array old_prefix = (s0 + old_valid <= ring_size)
                           ? mx::slice(old_ring, {s0, 0}, {s0 + old_valid, swa_stride})
                           : mx::concatenate(
                                 {mx::slice(old_ring, {s0, 0}, {ring_size, swa_stride}),
                                  mx::slice(old_ring, {0, 0}, {s0 + old_valid - ring_size, swa_stride})},
                                 0);
    return mx::concatenate({old_prefix, swa_packed}, 0);
}

// Execute per-lane SWA KV RoPE, SWA ring write, compressor and indexer on pre-rotated queries, and
// return the sparse attention inputs. Shared input projections (wq_a, wq_b, wkv, indexer.wq_b,
// indexer.weights_proj), query RoPE and output projections (wo_a, wo_b) are hoisted across all
// cohort lanes in run_layer_cohort.
inline SparseAttnLane attention_prepare_lane(const Array& x_norm,
                                             const Array& q,
                                             const Array& wkv_in,
                                             const std::optional<Array>& iq_in,
                                             const std::optional<Array>& iw_in,
                                             int start_pos,
                                             int layer,
                                             Session& session,
                                             LaneSharedAttn& shared,
                                             const Weights& weights,
                                             const std::string& layer_prefix,
                                             const Array& inv_freqs,
                                             bool exact_lanes,
                                             bool skip_owner_compress = false,
                                             int swa_valid_start = 0,
                                             bool shard_prefill = false,
                                             const PrecomputedOwnerProjection* precomputed_owner = nullptr) {
    const Config& cfg = session.config;
    const int seqlen = x_norm.shape(0);
    swa_valid_start = std::max(swa_valid_start, shared.swa_valid_start);

    // Partial traditional RoPE on SWA KV. run_layer_cohort rotates the queries.
    auto& ring = session.swa_rings[static_cast<size_t>(layer)];
    const int swa_stride = cfg.packed_swa_bytes_per_row();
    const bool can_use_ring = (seqlen <= ring.ring_size() - cfg.window_size);
    Array swa_src(0);
    int swa_base = 0;

    if (can_use_ring) {
        auto swa_packed = swa_rope_pack_fp8_gpu(
            wkv_in, inv_freqs, start_pos, 1, cfg.rope_head_dim, cfg.swa_main_group_size);
        ring.write_rows_gpu(start_pos, swa_packed);
        swa_src = ring.ring_array();
    } else {
        // Prefill chunk larger than ring slack: assemble contiguous [old_prefix | swa_packed] on GPU
        // so early queries in the chunk never see slots overwritten by later queries.
        const int old_valid = std::min(std::max(0, start_pos - swa_valid_start), cfg.window_size - 1);
        swa_base = start_pos - old_valid;
        if (old_valid > 0) {
            Array old_ring = ring.ring_array();
            const int s0 = swa_base % ring.ring_size();
            swa_src = swa_rope_pack_fp8_stitch_gpu(
                wkv_in, old_ring, inv_freqs, start_pos, 1, cfg.rope_head_dim,
                old_valid, s0, ring.ring_size(), cfg.swa_main_group_size);
            ring.write_rows_gpu(start_pos, mx::slice(swa_src, {old_valid, 0}, {old_valid + seqlen, swa_stride}));
        } else {
            auto swa_packed = swa_rope_pack_fp8_gpu(
                wkv_in, inv_freqs, start_pos, 1, cfg.rope_head_dim, cfg.swa_main_group_size);
            swa_src = swa_packed;
            ring.write_rows_gpu(start_pos, swa_packed);
        }
    }

    if (active_profile) profile_eval(ProfilePhase::swa_write, q, swa_src, ring.ring_array());

    return attention_prepare_lane_after_swa(x_norm, q, std::move(swa_src), swa_base, can_use_ring,
                                            iq_in, iw_in, start_pos, layer, session, shared, weights, layer_prefix,
                                            inv_freqs, exact_lanes, skip_owner_compress, swa_valid_start,
                                            shard_prefill, precomputed_owner);
}

// Output inverse RoPE (-angle) on o[..., -rope_head_dim:] before cohort wo_a.
inline Array attention_finish_lane(const Array& o, const SparseAttnLane& lane, const Config& cfg) {
    return rope::apply_partial_traditional_gpu(o, lane.inv_freqs, lane.start_pos, 1, cfg.rope_head_dim, true);
}

enum class PrefillOutput { inverse_rope, raw, grouped_woa };

inline PrefillOutput prefill_output(const Config& cfg, size_t width, int min_lane_rows, bool fused_woa_input,
                                    bool nax_prefill, bool trellis) {
    if (!fused_woa_input) return PrefillOutput::inverse_rope;
    if (nax_prefill && width >= 1 && trellis && min_lane_rows >= 16 && cfg.num_heads == 64 &&
        cfg.head_dim == 512 && cfg.o_groups == 8 && cfg.rope_head_dim == 64 &&
        cfg.swa_main_group_size == 32 && cfg.global_kv_group_size == 16 &&
        mx::default_device() == mx::Device::gpu && mx::metal::is_nax_available()) {
        return PrefillOutput::grouped_woa;
    }
    return PrefillOutput::raw;
}

inline PrefillOutput prefill_cohort_output(const Config& cfg, std::span<const int> lane_lengths,
                                           bool fused_woa_input, bool nax_prefill, bool trellis) {
    size_t active_lanes = 0;
    int min_lane_rows = std::numeric_limits<int>::max();
    for (int len : lane_lengths) {
        if (len > 0) {
            ++active_lanes;
            min_lane_rows = std::min(min_lane_rows, len);
        }
    }
    if (active_lanes == 0) min_lane_rows = 0;
    return prefill_output(cfg, active_lanes, min_lane_rows, fused_woa_input, nax_prefill, trellis);
}

inline Array attention_run_lane(const SparseAttnLane& lane,
                                const Config& cfg,
                                const Array& attn_sink,
                                bool single_row_mqa8 = false,
                                bool nax_prefill = false,
                                PrefillOutput output = PrefillOutput::inverse_rope) {
    Array o = sparse_attn_gpu(lane.q, lane.swa_src, lane.global_main, lane.topk_idxs,
                              attn_sink, lane.start_pos, lane.window_size,
                              lane.ring_size, lane.swa_valid_start, lane.swa_base, lane.use_ring,
                              lane.has_global, cfg.swa_main_group_size, cfg.global_kv_group_size,
                              single_row_mqa8, nax_prefill,
                              output == PrefillOutput::grouped_woa ? &lane.inv_freqs : nullptr);
    return output == PrefillOutput::inverse_rope ? attention_finish_lane(o, lane, cfg) : o;
}

inline Array attention_forward_lane(const Array& x_norm,
                                    const Array& q,
                                    const Array& wkv_in,
                                    const std::optional<Array>& iq_in,
                                    const std::optional<Array>& iw_in,
                                    int start_pos,
                                    int layer,
                                    Session& session,
                                    LaneSharedAttn& shared,
                                    const Weights& weights,
                                    const std::string& layer_prefix,
                                    const Array& inv_freqs,
                                    bool exact_lanes,
                                    bool skip_owner_compress = false,
                                    int swa_valid_start = 0,
                                    bool single_row_mqa8 = false,
                                    bool nax_prefill = false,
                                    bool shard_prefill = false,
                                    PrefillOutput output = PrefillOutput::inverse_rope,
                                    const PrecomputedOwnerProjection* precomputed_owner = nullptr) {
    const auto lane = attention_prepare_lane(x_norm, q, wkv_in, iq_in, iw_in, start_pos, layer, session,
                                             shared, weights, layer_prefix, inv_freqs, exact_lanes, skip_owner_compress,
                                             swa_valid_start, shard_prefill, precomputed_owner);
    return attention_run_lane(lane, session.config, weights.get(layer_prefix + ".attn.attn_sink"),
                              single_row_mqa8, nax_prefill, output);
}

// Post-SWA-write causal exact-row preparation with shared index-key dequantization.
inline std::vector<SparseAttnLane> attention_prepare_exact_rows_after_swa(
    const Array& x_norm, const Array& q, const Array& swa_src,
    const std::optional<Array>& iq_in, const std::optional<Array>& iw_in,
    int start_pos, int layer, Session& session, LaneSharedAttn& shared,
    const Weights& weights, const std::string& layer_prefix, const Array& inv_freqs,
    const PrecomputedOwnerProjection* precomputed_owner = nullptr) {
    const Config& cfg = session.config;
    const int seqlen = x_norm.shape(0);
    const int swa_valid_start = shared.swa_valid_start;
    const std::string p = layer_prefix + ".attn";
    auto& ring = session.swa_rings[static_cast<size_t>(layer)];

    const int ratio = cfg.compress_ratio(layer);
    const int owner_idx = (ratio > 0) ? cfg.kv_source_index(layer) : -1;
    if (ratio > 0 && cfg.is_kv_source(layer)) {
        compress_and_append_owner(x_norm, start_pos, layer, session, weights, p, true, inv_freqs,
                                  precomputed_owner);
    }

    const int max_vis_len = (ratio > 0) ? ((start_pos + seqlen) / ratio) : 0;
    if (ratio > 0 && cfg.is_index_source(layer)) {
        const bool is_cand_src = (layer == cfg.candidate_source_layer);
        const bool uses_cands = (cfg.candidate_source_layer >= 0 && layer > cfg.candidate_source_layer);
        shared.topk_by_row.clear();
        shared.topk_by_row.reserve(static_cast<size_t>(seqlen));
        if (is_cand_src) {
            shared.cand_blocks_by_row.clear();
            shared.cand_blocks_by_row.reserve(static_cast<size_t>(seqlen));
            shared.cand_by_row.clear();
            shared.cand_by_row.reserve(static_cast<size_t>(seqlen));
        }
        if (max_vis_len == 0) {
            for (int r = 0; r < seqlen; ++r) {
                shared.topk_by_row.push_back(mx::full({1, 1}, -1, mx::int32));
                if (is_cand_src) {
                    shared.cand_by_row.push_back(mx::zeros({1, 1}, mx::uint32));
                    shared.cand_blocks_by_row.push_back(mx::zeros({1, 1}, mx::int32));
                }
            }
        } else {
            const auto& pool = session.global_pools[static_cast<size_t>(owner_idx)];
            auto iq = rope::apply_partial_traditional_gpu(*iq_in, inv_freqs, start_pos, 1, cfg.rope_head_dim, false);
            iq = quant::fp4_ue8m0_bf16_gpu(iq, cfg.index_k_group_size);
            const Array& iw = *iw_in;
            profile_eval(ProfilePhase::indexer_query, iq, iw);
            Array idx_k_full = pool.index_view(max_vis_len);

            std::optional<Array> pre_dequant_k;
            const bool all_compact = uses_cands &&
                shared.cand_blocks_by_row.size() == static_cast<size_t>(seqlen) &&
                use_compact_cone(cfg, (start_pos + 1) / ratio);
            if (all_compact) {
                const int words = shared.cand_by_row.back().shape(1);
                auto masks = shared.cand_by_row;
                for (auto& row : masks) {
                    if (row.shape(1) < words) {
                        row = mx::concatenate({row, mx::zeros({1, words - row.shape(1)}, mx::uint32)}, 1);
                    }
                }
                auto picks = select_cone_index_gpu(
                    iq, iw, idx_k_full, mx::concatenate(shared.cand_blocks_by_row, 0),
                    mx::concatenate(masks, 0), start_pos, ratio, cfg.index_k_group_size, cfg.index_topk);
                for (int r = 0; r < seqlen; ++r) {
                    shared.topk_by_row.push_back(mx::slice(picks, {r, 0}, {r + 1, picks.shape(1)}));
                }
            } else {
                const bool nax_indexer = indexer_nax_route(
                    iq.dtype(), iq.shape(1), iq.shape(2), cfg.index_k_group_size);
                if (!nax_indexer && max_vis_len >= 256 && max_vis_len <= 262144) {
                    pre_dequant_k = dequant_index_k_bf16_gpu(idx_k_full, cfg.index_head_dim, cfg.index_k_group_size);
                }

                std::optional<std::pair<Array, Array>> shared_scores;
                if (!uses_cands && seqlen > 1 && seqlen <= 16 &&
                    iq.shape(1) == 32 && iq.shape(2) == 128 && iq.dtype() == mx::bfloat16 &&
                    (start_pos + 1) / ratio >= 256) {
                    if (nax_indexer) {
                        shared_scores = indexer_shared_nax_scores_gpu(
                            iq, iw, idx_k_full, start_pos, ratio, cfg.index_k_group_size);
                    } else if (seqlen <= 6 && pre_dequant_k && !mx::metal::is_nax_available()) {
                        shared_scores = indexer_shared_simd_scores_gpu(iq, iw, *pre_dequant_k, start_pos, ratio);
                    }
                }

                for (int r = 0; r < seqlen; ++r) {
                    const int vis_r = (start_pos + r + 1) / ratio;
                    if (vis_r == 0) {
                        shared.topk_by_row.push_back(mx::full({1, 1}, -1, mx::int32));
                        if (is_cand_src) {
                            shared.cand_by_row.push_back(mx::zeros({1, 1}, mx::uint32));
                            shared.cand_blocks_by_row.push_back(mx::zeros({1, 1}, mx::int32));
                        }
                        continue;
                    }
                    auto iq_r = mx::slice(iq, {r, 0, 0}, {r + 1, cfg.index_n_heads, cfg.index_head_dim});
                    auto iw_r = mx::slice(iw, {r, 0}, {r + 1, cfg.index_n_heads});
                    Array idx_k_r = (vis_r == max_vis_len) ? idx_k_full : pool.index_view(vis_r);
                    const bool has_cm = uses_cands && r < static_cast<int>(shared.cand_by_row.size());
                    if (has_cm && r < static_cast<int>(shared.cand_blocks_by_row.size()) &&
                        use_compact_cone(cfg, vis_r)) {
                        shared.topk_by_row.push_back(select_cone_index_gpu(
                            iq_r, iw_r, idx_k_r, shared.cand_blocks_by_row[r], shared.cand_by_row[r],
                            start_pos + r, ratio, cfg.index_k_group_size, cfg.index_topk));
                        continue;
                    }
                    std::optional<Array> pre_k_r;
                    if (vis_r >= 256 && pre_dequant_k.has_value()) {
                        pre_k_r = (vis_r == max_vis_len)
                                      ? *pre_dequant_k
                                      : mx::slice(*pre_dequant_k, {0, 0}, {vis_r, cfg.index_head_dim});
                    }
                    const Array cm_r = has_cm ? shared.cand_by_row[static_cast<size_t>(r)]
                                              : mx::zeros({1, 1}, mx::uint32);
                    const int cand_words_r = has_cm ? cm_r.shape(1) : 1;

                    auto [sc_r, keys_r] = shared_scores
                        ? std::pair{mx::slice(shared_scores->first, {r, 0}, {r + 1, vis_r}),
                                    mx::slice(shared_scores->second, {r, 0}, {r + 1, vis_r})}
                        : indexer_score_and_keys_gpu(
                              iq_r, iw_r, idx_k_r, cm_r, start_pos + r, ratio,
                              cfg.candidate_block_size, cand_words_r, uses_cands, cfg.index_k_group_size,
                              pre_k_r ? &(*pre_k_r) : nullptr);

                    if (is_cand_src) {
                        const int num_blocks_r = (vis_r + cfg.candidate_block_size - 1) / cfg.candidate_block_size;
                        auto [b_sc, b_keys] = block_scores_and_keys_gpu(sc_r, start_pos + r, ratio,
                                                                        cfg.candidate_block_size);
                        const int k_blk = std::min(cfg.candidate_topk_blocks, num_blocks_r);
                        Array top_b = (k_blk < num_blocks_r)
                                          ? mx::astype(mx::slice(mx::argpartition(b_keys, k_blk, -1), {0, 0}, {1, k_blk}),
                                                       mx::int32)
                                          : mx::broadcast_to(mx::expand_dims(mx::arange(0, num_blocks_r, mx::int32), 0),
                                                             {1, num_blocks_r});
                        shared.cand_by_row.push_back(pack_candidate_bitmask_gpu(top_b, b_sc, num_blocks_r));
                        shared.cand_blocks_by_row.push_back(use_compact_cone(cfg, vis_r)
                            ? mx::sort(top_b, -1) : mx::zeros({1, 1}, mx::int32));
                    }
                    shared.topk_by_row.push_back(select_topk_gpu(sc_r, keys_r, cfg.index_topk));
                }
            }
        }
    }

    if (active_profile && cfg.is_index_source(layer)) {
        std::vector<Array> roots = shared.topk_by_row;
        roots.insert(roots.end(), shared.cand_by_row.begin(), shared.cand_by_row.end());
        roots.insert(roots.end(), shared.cand_blocks_by_row.begin(), shared.cand_blocks_by_row.end());
        profile_eval(ProfilePhase::indexer_score_topk, roots);
    }

    const int max_vis = (ratio > 0 && seqlen > 0) ? ((start_pos + seqlen) / ratio) : 0;
    const Array shared_global_main = (max_vis > 0)
                                         ? session.global_pools[static_cast<size_t>(owner_idx)].main_slab_bytes(max_vis)
                                         : mx::zeros({1, cfg.packed_global_kv_bytes_per_row()}, mx::uint8);
    std::vector<SparseAttnLane> row_lanes;
    row_lanes.reserve(static_cast<size_t>(seqlen));
    for (int r = 0; r < seqlen; ++r) {
        const int vis_r = (ratio > 0) ? ((start_pos + r + 1) / ratio) : 0;
        const bool has_global_r = (ratio > 0 && vis_r > 0 && r < static_cast<int>(shared.topk_by_row.size()));
        Array topk_r = has_global_r ? shared.topk_by_row[static_cast<size_t>(r)]
                                    : mx::full({1, 1}, -1, mx::int32);
        auto q_r = mx::slice(q, {r, 0, 0}, {r + 1, cfg.num_heads, cfg.head_dim});
        row_lanes.push_back(SparseAttnLane{std::move(q_r), swa_src, shared_global_main,
                                           std::move(topk_r), inv_freqs, start_pos + r,
                                           cfg.window_size, ring.ring_size(), swa_valid_start,
                                           0, true, has_global_r});
    }

    return row_lanes;
}

// Prepare causal rows with one SWA ring write and shared index-key dequantization.
inline std::vector<SparseAttnLane> attention_prepare_exact_rows(
    const Array& x_norm, const Array& q, const Array& wkv_in,
    const std::optional<Array>& iq_in, const std::optional<Array>& iw_in,
    int start_pos, int layer, Session& session, LaneSharedAttn& shared,
    const Weights& weights, const std::string& layer_prefix, const Array& inv_freqs,
    const PrecomputedOwnerProjection* precomputed_owner = nullptr) {
    const Config& cfg = session.config;
    const int seqlen = x_norm.shape(0);

    auto swa_packed = swa_rope_pack_fp8_gpu(
        wkv_in, inv_freqs, start_pos, 1, cfg.rope_head_dim, cfg.swa_main_group_size);

    auto& ring = session.swa_rings[static_cast<size_t>(layer)];
    if (seqlen > ring.ring_size() - cfg.window_size) {
        throw std::length_error("verify rows exceed SWA ring rollback slack");
    }
    ring.write_rows_gpu(start_pos, swa_packed);
    Array swa_src = ring.ring_array();
    profile_eval(ProfilePhase::swa_write, q, swa_src);

    return attention_prepare_exact_rows_after_swa(x_norm, q, swa_src, iq_in, iw_in, start_pos, layer,
                                                  session, shared, weights, layer_prefix, inv_freqs,
                                                  precomputed_owner);
}

inline Array attention_run_exact_rows(const std::vector<SparseAttnLane>& row_lanes,
                                      int start_pos,
                                      const Config& cfg,
                                      const Array& attn_sink,
                                      bool single_row_mqa8,
                                      bool split_attn,
                                      SparseDecodeNax sparse_nax = SparseDecodeNax::disabled) {
    if (split_attn && sparse_attn_split_supported(cfg.num_heads, cfg.head_dim,
                                                  cfg.swa_main_group_size, cfg.global_kv_group_size)) {
        return sparse_attn_split_gpu(row_lanes, attn_sink, cfg.swa_main_group_size, cfg.global_kv_group_size,
                                     nullptr, nullptr, &row_lanes.front().inv_freqs, cfg.rope_head_dim,
                                     sparse_nax);
    }
    std::vector<Array> parts;
    parts.reserve(row_lanes.size());
    for (const auto& lane : row_lanes) {
        parts.push_back(sparse_attn_gpu(lane.q, lane.swa_src, lane.global_main, lane.topk_idxs,
                                        attn_sink, lane.start_pos, lane.window_size, lane.ring_size,
                                        lane.swa_valid_start, lane.swa_base, lane.use_ring,
                                        lane.has_global, cfg.swa_main_group_size,
                                        cfg.global_kv_group_size, single_row_mqa8));
    }
    Array o = (parts.size() == 1) ? std::move(parts[0]) : mx::concatenate(parts, 0);
    return rope::apply_partial_traditional_gpu(o, row_lanes.front().inv_freqs, start_pos,
                                             1, cfg.rope_head_dim, true);
}

inline Array attention_forward_exact_rows(const Array& x_norm,
                                          const Array& q,
                                          const Array& wkv_in,
                                          const std::optional<Array>& iq_in,
                                          const std::optional<Array>& iw_in,
                                          int start_pos,
                                          int layer,
                                          Session& session,
                                          LaneSharedAttn& shared,
                                          const Weights& weights,
                                          const std::string& layer_prefix,
                                          const Array& inv_freqs,
                                          bool single_row_mqa8,
                                          bool split_attn,
                                          SparseDecodeNax sparse_nax = SparseDecodeNax::disabled,
                                          const PrecomputedOwnerProjection* precomputed_owner = nullptr) {
    const auto row_lanes = attention_prepare_exact_rows(x_norm, q, wkv_in, iq_in, iw_in,
                                                        start_pos, layer, session, shared, weights,
                                                        layer_prefix, inv_freqs, precomputed_owner);
    return attention_run_exact_rows(row_lanes, start_pos, session.config,
                                    weights.get(layer_prefix + ".attn.attn_sink"),
                                    single_row_mqa8, split_attn, sparse_nax);
}

// Prepare contiguous [G, N, K] activations for grouped matrix multiplication.
inline Array woa_input_gpu(const Array& x, const Array& inv_freqs, const Array& positions,
                          int o_groups, int rope_dim, int gs) {
    const int rows = x.shape(0);
    const int heads = x.shape(1);
    const int head_dim = x.shape(2);
    const int dim = (heads / o_groups) * head_dim;
    if (rows == 0) return mx::reshape(x, {o_groups, rows, dim});
    const int blocks = (dim + gs - 1) / gs;
    const int total_blocks = rows * o_groups * blocks;
    const bool vectorized = gs == 32 && dim % 32 == 0 && head_dim % 4 == 0 && rope_dim % 4 == 0;

    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_woa_input",
        {"x", "inv_freqs", "positions", "rows"},
        {"out"},
        R"metal(
        const uint tid = thread_position_in_grid.x;
        const uint block = tid / (VEC ? 8u : 32u);
        const uint row_group = block / BLOCKS;
        const uint row = row_group / GROUPS;
        if (row >= uint(rows)) return;
        const uint group = row_group % GROUPS;
        const uint col = (block % BLOCKS) * GS;
        const uint src = row_group * DIM;
        const uint dst = (group * uint(rows) + row) * DIM;

        const auto qdq = [](float v, float scale) {
            const uchar q = dsv41_f32_to_e4m3fn(clamp(v / scale, -448.0f, 448.0f));
            return bfloat(dsv41_e4m3fn_to_f32(q) * scale);
        };

        // Keep the BF16 rounding of the standalone RoPE before finding the FP8 scale.
        const auto rotate_pair = [&](float re, float im, uint ch) {
            const float angle = float(positions[row]) * inv_freqs[(ch - NOPE) / 2u];
            const float c = cos(angle);
            const float s = -sin(angle);
            return bfloat2(bfloat(re * c - im * s), bfloat(re * s + im * c));
        };

        if (VEC) {
            const uint offset = col + (tid & 7u) * 4u;
            const uint ch = offset % HEAD_DIM;
            bfloat4 v = bfloat4(*reinterpret_cast<const device packed_bfloat4*>(x + src + offset));
            if (ch >= NOPE) {
                const bfloat2 a = rotate_pair(float(v.x), float(v.y), ch);
                const bfloat2 b = rotate_pair(float(v.z), float(v.w), ch + 2u);
                v = bfloat4(a, b);
            }
            float amax = 1e-4f;
            amax = max(amax, fabs(float(v.x)));
            amax = max(amax, fabs(float(v.y)));
            amax = max(amax, fabs(float(v.z)));
            amax = max(amax, fabs(float(v.w)));
            amax = max(amax, simd_shuffle_xor(amax, 1u));
            amax = max(amax, simd_shuffle_xor(amax, 2u));
            amax = max(amax, simd_shuffle_xor(amax, 4u));
            const float scale = dsv41_ue8m0_to_f32(dsv41_f32_ceil_pow2_ue8m0(amax * (1.0f / 448.0f)));
            *reinterpret_cast<device packed_bfloat4*>(out + dst + offset) =
                packed_bfloat4(qdq(float(v.x), scale), qdq(float(v.y), scale),
                               qdq(float(v.z), scale), qdq(float(v.w), scale));
        } else {
            const uint lane = thread_index_in_simdgroup;
            const uint len = min(uint(GS), uint(DIM) - col);
            float values[(GS + 31u) / 32u];
            float amax = 1e-4f;
            for (uint j = lane; j < len; j += 32u) {
                const uint offset = col + j;
                const uint ch = offset % HEAD_DIM;
                float v;
                if (ch < NOPE) {
                    v = float(x[src + offset]);
                } else {
                    const uint pair = offset & ~1u;
                    const auto rotated = rotate_pair(float(x[src + pair]), float(x[src + pair + 1]),
                                                     ch & ~1u);
                    v = float(rotated[ch & 1u]);
                }
                values[j / 32u] = v;
                amax = max(amax, fabs(v));
            }
            amax = simd_max(amax);
            const float scale = dsv41_ue8m0_to_f32(dsv41_f32_ceil_pow2_ue8m0(amax * (1.0f / 448.0f)));
            for (uint j = lane; j < len; j += 32u) {
                out[dst + col + j] = qdq(values[j / 32u], scale);
            }
        }
        )metal",
        quant::kQuantMetalHeader);

    const int threads = total_blocks * (vectorized ? 8 : 32);
    if (!process_counters_paused) ++woa_input_calls;
    return kernel({mx::contiguous(mx::astype(x, mx::bfloat16)), inv_freqs, positions, Array(rows, mx::int32)},
                  {{o_groups, rows, dim}}, {mx::bfloat16},
                  {((threads + 127) / 128) * 128, 1, 1}, {128, 1, 1},
                  {{"VEC", vectorized}, {"HEAD_DIM", head_dim}, {"NOPE", head_dim - rope_dim},
                   {"GROUPS", o_groups}, {"DIM", dim}, {"GS", gs}, {"BLOCKS", blocks}},
                  std::nullopt, false, {})[0];
}

// Prepare contiguous [G, N, K] activations directly from 2..4 per-lane [lane_rows, H, D]
// tensors without concatenating an intermediate [total_rows, H, D] buffer.
inline Array woa_input_lanes_gpu(std::span<const Array> o_parts,
                                 const Array& inv_freqs,
                                 std::span<const int> lane_lengths,
                                 std::span<const int> start_positions,
                                 int o_groups, int rope_dim, int gs) {
    const size_t lanes = o_parts.size();
    if (lanes < 2 || lanes > 4 || lane_lengths.size() != lanes || start_positions.size() != lanes) {
        throw std::invalid_argument("woa_input_lanes_gpu expects 2 to 4 active lanes with matching metadata");
    }
    if (o_groups <= 0 || gs <= 0 || rope_dim < 0 || (rope_dim % 2) != 0) {
        throw std::invalid_argument("woa_input_lanes_gpu received invalid geometry");
    }
    const int heads = o_parts[0].ndim() == 3 ? o_parts[0].shape(1) : 0;
    const int head_dim = o_parts[0].ndim() == 3 ? o_parts[0].shape(2) : 0;
    if (heads <= 0 || head_dim <= 0 || (heads % o_groups) != 0 || rope_dim > head_dim) {
        throw std::invalid_argument("woa_input_lanes_gpu received invalid lane tensor shape");
    }
    const int dim = (heads / o_groups) * head_dim;
    std::array<int32_t, 12> meta{};
    int total_rows = 0;
    for (size_t i = 0; i < lanes; ++i) {
        const Array& part = o_parts[i];
        const int len = lane_lengths[i];
        if (len <= 0 || part.ndim() != 3 || part.shape(0) != len ||
            part.shape(1) != heads || part.shape(2) != head_dim) {
            throw std::invalid_argument("woa_input_lanes_gpu lane shape mismatch");
        }
        total_rows += len;
        meta[i] = total_rows;
        meta[4 + i] = start_positions[i];
    }
    for (size_t i = lanes; i < 4; ++i) {
        meta[i] = total_rows;
        meta[4 + i] = 0;
    }
    meta[8] = total_rows;
    meta[9] = static_cast<int32_t>(lanes);

    if (mx::default_device() != mx::Device::gpu || !mx::metal::is_available()) {
        std::vector<Array> cpu_parts;
        cpu_parts.reserve(lanes);
        for (size_t i = 0; i < lanes; ++i) {
            cpu_parts.push_back(mx::contiguous(o_parts[i].dtype() == mx::bfloat16
                                                   ? o_parts[i]
                                                   : mx::astype(o_parts[i], mx::bfloat16)));
        }
        Array inv_f = mx::contiguous(inv_freqs.dtype() == mx::float32
                                         ? inv_freqs
                                         : mx::astype(inv_freqs, mx::float32));
        for (auto& p : cpu_parts) mx::eval(p);
        mx::eval(inv_f);
        const float* inv_ptr = inv_f.data<float>();
        const int nope = head_dim - rope_dim;
        const int blocks = (dim + gs - 1) / gs;
        std::vector<mx::bfloat16_t> out_vals(static_cast<size_t>(o_groups) * total_rows * dim);
        const auto qdq_cpu = [](float v, float scale) -> mx::bfloat16_t {
            const float clamped = std::clamp(v / scale, -448.0f, 448.0f);
            const uint8_t q = quant::f32_to_e4m3fn(clamped);
            return static_cast<mx::bfloat16_t>(quant::e4m3fn_to_f32(q) * scale);
        };
        const auto ceil_pow2_scale = [](float x) -> float {
            const uint32_t bits = std::bit_cast<uint32_t>(x);
            const int exp_x = static_cast<int>((bits >> 23) & 0xFFu);
            const uint32_t man = bits & 0x7FFFFFu;
            const int e = (exp_x - 127) + (man != 0u ? 1 : 0);
            const int biased = std::clamp(e + 127, 0, 254);
            return std::bit_cast<float>(static_cast<uint32_t>(biased) << 23);
        };
        std::vector<float> block_vals(static_cast<size_t>(gs));
        int row = 0;
        for (size_t l = 0; l < lanes; ++l) {
            const auto* src_ptr = cpu_parts[l].data<mx::bfloat16_t>();
            const int len = lane_lengths[l];
            for (int local_row = 0; local_row < len; ++local_row, ++row) {
                const int pos = start_positions[l] + local_row;
                for (int g = 0; g < o_groups; ++g) {
                    const size_t src_base = (static_cast<size_t>(local_row) * o_groups + g) * dim;
                    const size_t dst_base = (static_cast<size_t>(g) * total_rows + row) * dim;
                    for (int b = 0; b < blocks; ++b) {
                        const int col = b * gs;
                        const int blen = std::min(gs, dim - col);
                        float amax = 1e-4f;
                        for (int j = 0; j < blen; ++j) {
                            const int off = col + j;
                            const int ch = off % head_dim;
                            float v = 0.0f;
                            if (ch < nope) {
                                v = static_cast<float>(src_ptr[src_base + off]);
                            } else {
                                const int pair = off & ~1;
                                const float re = static_cast<float>(src_ptr[src_base + pair]);
                                const float im = static_cast<float>(src_ptr[src_base + pair + 1]);
                                const float angle = static_cast<float>(pos) * inv_ptr[(ch - nope) / 2];
                                const float c = std::cos(angle);
                                const float s = -std::sin(angle);
                                const float r0 = static_cast<float>(static_cast<mx::bfloat16_t>(re * c - im * s));
                                const float r1 = static_cast<float>(static_cast<mx::bfloat16_t>(re * s + im * c));
                                v = (ch & 1) == 0 ? r0 : r1;
                            }
                            block_vals[static_cast<size_t>(j)] = v;
                            amax = std::max(amax, std::fabs(v));
                        }
                        const float scale = ceil_pow2_scale(amax * (1.0f / 448.0f));
                        for (int j = 0; j < blen; ++j) {
                            out_vals[dst_base + col + j] = qdq_cpu(block_vals[static_cast<size_t>(j)], scale);
                        }
                    }
                }
            }
        }
        return Array(out_vals.data(), {o_groups, total_rows, dim}, mx::bfloat16);
    }

    const int blocks = (dim + gs - 1) / gs;
    const int total_blocks = total_rows * o_groups * blocks;
    const bool vectorized = gs == 32 && dim % 32 == 0 && head_dim % 4 == 0 && rope_dim % 4 == 0;

    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_woa_input_lanes",
        {"o0", "o1", "o2", "o3", "inv_freqs", "lane_meta"},
        {"out"},
        R"metal(
        const uint tid = thread_position_in_grid.x;
        const uint block = tid / (VEC ? 8u : 32u);
        const uint row_group = block / BLOCKS;
        const uint total_rows = uint(lane_meta[8]);
        const uint row = row_group / GROUPS;
        if (row >= total_rows) return;
        const uint group = row_group % GROUPS;
        const uint col = (block % BLOCKS) * GS;

        uint lane = 0u;
        uint lane_begin = 0u;
        if (row >= uint(lane_meta[0])) {
            lane = 1u;
            lane_begin = uint(lane_meta[0]);
            if (row >= uint(lane_meta[1])) {
                lane = 2u;
                lane_begin = uint(lane_meta[1]);
                if (row >= uint(lane_meta[2])) {
                    lane = 3u;
                    lane_begin = uint(lane_meta[2]);
                }
            }
        }
        const uint local_row = row - lane_begin;
        const int pos = lane_meta[4u + lane] + int(local_row);
        const device bfloat* lane_x = (lane == 0u) ? o0 : ((lane == 1u) ? o1 : ((lane == 2u) ? o2 : o3));
        const size_t src = (size_t(local_row) * size_t(GROUPS) + size_t(group)) * size_t(DIM);
        const size_t dst = (size_t(group) * size_t(total_rows) + size_t(row)) * size_t(DIM);

        const auto qdq = [](float v, float scale) {
            const uchar q = dsv41_f32_to_e4m3fn(clamp(v / scale, -448.0f, 448.0f));
            return bfloat(dsv41_e4m3fn_to_f32(q) * scale);
        };

        // Keep the BF16 rounding of the standalone RoPE before finding the FP8 scale.
        const auto rotate_pair = [&](float re, float im, uint ch) {
            const float angle = float(pos) * inv_freqs[(ch - NOPE) / 2u];
            const float c = cos(angle);
            const float s = -sin(angle);
            return bfloat2(bfloat(re * c - im * s), bfloat(re * s + im * c));
        };

        if (VEC) {
            const uint offset = col + (tid & 7u) * 4u;
            const uint ch = offset % HEAD_DIM;
            bfloat4 v = bfloat4(*reinterpret_cast<const device packed_bfloat4*>(lane_x + src + size_t(offset)));
            if (ch >= NOPE) {
                const bfloat2 a = rotate_pair(float(v.x), float(v.y), ch);
                const bfloat2 b = rotate_pair(float(v.z), float(v.w), ch + 2u);
                v = bfloat4(a, b);
            }
            float amax = 1e-4f;
            amax = max(amax, fabs(float(v.x)));
            amax = max(amax, fabs(float(v.y)));
            amax = max(amax, fabs(float(v.z)));
            amax = max(amax, fabs(float(v.w)));
            amax = max(amax, simd_shuffle_xor(amax, 1u));
            amax = max(amax, simd_shuffle_xor(amax, 2u));
            amax = max(amax, simd_shuffle_xor(amax, 4u));
            const float scale = dsv41_ue8m0_to_f32(dsv41_f32_ceil_pow2_ue8m0(amax * (1.0f / 448.0f)));
            *reinterpret_cast<device packed_bfloat4*>(out + dst + size_t(offset)) =
                packed_bfloat4(qdq(float(v.x), scale), qdq(float(v.y), scale),
                               qdq(float(v.z), scale), qdq(float(v.w), scale));
        } else {
            const uint lane_id = thread_index_in_simdgroup;
            const uint len = min(uint(GS), uint(DIM) - col);
            float values[(GS + 31u) / 32u];
            float amax = 1e-4f;
            for (uint j = lane_id; j < len; j += 32u) {
                const uint offset = col + j;
                const uint ch = offset % HEAD_DIM;
                float v;
                if (ch < NOPE) {
                    v = float(lane_x[src + size_t(offset)]);
                } else {
                    const uint pair = offset & ~1u;
                    const auto rotated = rotate_pair(float(lane_x[src + size_t(pair)]),
                                                     float(lane_x[src + size_t(pair + 1u)]),
                                                     ch & ~1u);
                    v = float(rotated[ch & 1u]);
                }
                values[j / 32u] = v;
                amax = max(amax, fabs(v));
            }
            amax = simd_max(amax);
            const float scale = dsv41_ue8m0_to_f32(dsv41_f32_ceil_pow2_ue8m0(amax * (1.0f / 448.0f)));
            for (uint j = lane_id; j < len; j += 32u) {
                out[dst + size_t(col + j)] = qdq(values[j / 32u], scale);
            }
        }
        )metal",
        quant::kQuantMetalHeader, true);

    auto as_bf16 = [](const Array& a) {
        return a.dtype() == mx::bfloat16 ? a : mx::astype(a, mx::bfloat16);
    };
    const Array o0 = as_bf16(o_parts[0]);
    const Array o1 = as_bf16(o_parts[1]);
    const Array o2 = lanes >= 3 ? as_bf16(o_parts[2]) : o0;
    const Array o3 = lanes >= 4 ? as_bf16(o_parts[3]) : o0;
    const Array lane_meta(meta.data(), {12}, mx::int32);
    const int threads = total_blocks * (vectorized ? 8 : 32);
    if (!process_counters_paused) {
        ++woa_input_calls;
        ++woa_input_lanes_calls;
    }
    return kernel({o0, o1, o2, o3, inv_freqs, lane_meta},
                  {{o_groups, total_rows, dim}}, {mx::bfloat16},
                  {((threads + 127) / 128) * 128, 1, 1}, {128, 1, 1},
                  {{"VEC", vectorized}, {"HEAD_DIM", head_dim}, {"NOPE", head_dim - rope_dim},
                   {"GROUPS", o_groups}, {"DIM", dim}, {"GS", gs}, {"BLOCKS", blocks}},
                  std::nullopt, false, {})[0];
}

inline Array assemble_prefill_cohort_woa_input(const std::vector<Array>& o_parts,
                                               PrefillOutput output,
                                               const Config& cfg,
                                               std::span<const int> lane_lengths,
                                               std::span<const int> start_positions,
                                               const Array& inv_freqs,
                                               int total_rows) {
    if (output == PrefillOutput::raw && o_parts.size() >= 2 && o_parts.size() <= 4 &&
        total_rows > 0 && woa_lanes_enabled()) {
        std::vector<int> active_lengths;
        std::vector<int> active_starts;
        active_lengths.reserve(o_parts.size());
        active_starts.reserve(o_parts.size());
        for (size_t i = 0; i < lane_lengths.size(); ++i) {
            if (lane_lengths[i] <= 0) continue;
            active_lengths.push_back(lane_lengths[i]);
            active_starts.push_back(start_positions[i]);
        }
        if (active_lengths.size() == o_parts.size()) {
            bool match = true;
            for (size_t i = 0; i < o_parts.size(); ++i) {
                if (o_parts[i].ndim() != 3 || o_parts[i].shape(0) != active_lengths[i]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                return woa_input_lanes_gpu(o_parts, inv_freqs, active_lengths, active_starts,
                                           cfg.o_groups, cfg.rope_head_dim, cfg.swa_main_group_size);
            }
        }
    }
    const int concat_axis = (output == PrefillOutput::grouped_woa) ? 1 : 0;
    const Array o_all = (o_parts.size() == 1) ? o_parts[0] : mx::concatenate(o_parts, concat_axis);
    if (output != PrefillOutput::raw) return o_all;
    std::vector<int32_t> positions;
    positions.reserve(static_cast<size_t>(total_rows));
    for (size_t i = 0; i < lane_lengths.size(); ++i) {
        for (int row = 0; row < lane_lengths[i]; ++row) {
            positions.push_back(start_positions[i] + row);
        }
    }
    return woa_input_gpu(o_all, inv_freqs, Array(positions.data(), {total_rows}, mx::int32),
                         cfg.o_groups, cfg.rope_head_dim, cfg.swa_main_group_size);
}

// Cohort output projection: act_quant + grouped wo_a + wo_b across all lanes once per layer.
inline Array attention_output_proj_cohort(const Array& o_all,
                                          const Weights& weights,
                                          const std::string& attn_prefix,
                                          const Config& cfg,
                                          bool exact_lanes,
                                          std::optional<Woa8Policy> woa8_policy = std::nullopt,
                                          bool verify_nax = false,
                                          bool grouped_input = false,
                                          int original_rows = 0) {
    const int total_n = o_all.shape(grouped_input ? 1 : 0);
    const bool use_verify_nax = verify_nax && total_n >= kVerifyNaxMinRows &&
        mx::default_device() == mx::Device::gpu && mx::metal::is_nax_available();
    const bool exact_woa_lanes = exact_lanes && !use_verify_nax;
    const auto project_wo_b = [&](const Array& in) {
        return decode_linear(weights, in, attn_prefix + ".wo_b", exact_lanes, verify_nax, original_rows);
    };
    const int heads_per_group = cfg.num_heads / cfg.o_groups;
    const int group_in_dim = heads_per_group * cfg.head_dim;
    const auto o = grouped_input ? o_all : quant::act_quant_bf16_gpu(
        mx::reshape(o_all, {total_n, cfg.o_groups, group_in_dim}), cfg.swa_main_group_size);
    const auto group_major = [&] { return grouped_input ? o : mx::transpose(o, {1, 0, 2}); };

    Array o_proj(0.0f);
    if (weights.has(attn_prefix + ".wo_a.scales")) {
        const auto qparams = weights.quant(attn_prefix + ".wo_a");
        const auto qmode = weights.mode(attn_prefix + ".wo_a");
        const auto& w_raw = weights.get(attn_prefix + ".wo_a.weight");
        const auto& s_raw = weights.get(attn_prefix + ".wo_a.scales");
        if (qmode == QuantMode::mxfp8 && qparams.group_size == 32 && qparams.bits == 8 &&
            !weights.biases(attn_prefix + ".wo_a").has_value()) {
            if (woa8_policy.has_value()) {
                auto out = project_replay_rows(o, grouped_input ? 1 : 0, original_rows, [&](const Array& in) {
                    return woa8_dispatch(in, w_raw, s_raw, cfg.o_groups, cfg.o_lora_rank,
                                         group_in_dim, exact_lanes, *woa8_policy, nullptr, {},
                                         use_verify_nax, grouped_input);
                }, 0);
                return project_wo_b(out);
            }
        }
        const auto b_raw = weights.biases(attn_prefix + ".wo_a");
        if (exact_woa_lanes && qmode == QuantMode::affine && b_raw) {
            if (auto shared = affine_gemv::project_grouped_wgn(
                    o, w_raw, s_raw, *b_raw, qparams, cfg.o_groups, cfg.o_lora_rank,
                    grouped_input)) {
                return project_wo_b(*shared);
            }
        }
        const auto o_g = group_major();
        const auto* mname = mode_name(qmode);
        auto w_g = mx::reshape(w_raw, {cfg.o_groups, cfg.o_lora_rank, w_raw.shape(-1)});
        auto s_g = mx::reshape(s_raw, {cfg.o_groups, cfg.o_lora_rank, s_raw.shape(-1)});
        std::optional<Array> b_g;
        if (b_raw) {
            b_g = mx::reshape(*b_raw, {cfg.o_groups, cfg.o_lora_rank, b_raw->shape(-1)});
        }
        if (exact_woa_lanes) {
            std::optional<Array> b_exp;
            if (b_g) b_exp = mx::expand_dims(*b_g, 1);
            o_proj = mx::squeeze(
                mx::quantized_matmul(mx::expand_dims(o_g, 2), mx::expand_dims(w_g, 1),
                                     mx::expand_dims(s_g, 1), b_exp, true,
                                     qparams.group_size, qparams.bits, mname),
                2);
        } else {
            o_proj = project_replay_rows(o_g, 1, original_rows, [&](const Array& in) {
                return mx::quantized_matmul(in, w_g, s_g, b_g, true,
                                            qparams.group_size, qparams.bits, mname);
            });
        }
    } else {
        const auto& w_raw = weights.get(attn_prefix + ".wo_a.weight");
        if (exact_woa_lanes && !grouped_input) {
            if (auto shared = bf16_gemv::project_grouped_wgn(o, w_raw)) {
                return project_wo_b(*shared);
            }
        }
        const auto o_g = group_major();
        auto woa = mx::reshape(w_raw, {cfg.o_groups, cfg.o_lora_rank, group_in_dim});
        o_proj = exact_woa_lanes
                     ? mx::squeeze(mx::matmul(mx::expand_dims(o_g, 2),
                                              mx::expand_dims(mx::transpose(woa, {0, 2, 1}), 1)), 2)
                     : project_replay_rows(o_g, 1, original_rows, [&](const Array& in) {
                           return mx::matmul(in, mx::transpose(woa, {0, 2, 1}));
                       });
    }
    o_proj = mx::reshape(mx::transpose(o_proj, {1, 0, 2}), {total_n, cfg.o_groups * cfg.o_lora_rank});
    return project_wo_b(o_proj);
}

}  // namespace vf::dsv41
