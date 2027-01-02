#include "stream_sync.hpp"
#include "image_projection.hpp"
#include "metal41_nax.hpp"
#include "metal_kernel.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace vf::image_proj {

namespace {

// Set VESPERFORGE_W8A8_REF=1 to select the stock MLX float32 reference path
// in linear_w8a8 for A/B numerical parity checks.
bool w8a8_ref_enabled() {
    const char* v = std::getenv("VESPERFORGE_W8A8_REF");
    return v && v[0] == '1' && v[1] == '\0';
}

// Set VESPERFORGE_FP8_REF=1 to select the exact dequantized float32 reference path
// in linear_fp8 for A/B numerical parity checks.
bool fp8_ref_enabled() {
    const char* v = std::getenv("VESPERFORGE_FP8_REF");
    return v && v[0] == '1' && v[1] == '\0';
}

// Set VESPERFORGE_FP4_REF=1 to select the exact decoded float32 reference path
// in MXFP4 and NVFP4 linear projections for A/B numerical parity checks.
bool fp4_ref_enabled() {
    const char* v = std::getenv("VESPERFORGE_FP4_REF");
    return v && v[0] == '1' && v[1] == '\0';
}

// Set VESPERFORGE_W8A8_TILE_MODE=stock to select the 128x64 schedule as an A/B
// control on small Apple11 GPUs, or 64x128 to exercise the 64x128 schedule.
bool w8a8_use_small_apple11_tile(mx::Device device) noexcept {
    if (const char* v = std::getenv("VESPERFORGE_W8A8_TILE_MODE")) {
        const std::string_view sv(v);
        if (sv == "stock") {
            return false;
        }
        if (sv == "64x128") {
            return true;
        }
    }
    return vf::is_small_apple11_gpu(device);
}

inline constexpr auto metal3_header = R"metal(
#include <metal_stdlib>
using namespace metal;
)metal";

inline constexpr auto fp8_e4m3_metal_header = R"metal(
#include <metal_stdlib>
using namespace metal;

inline uchar vf_f32_to_e4m3fn(float x) {
    const uint bits = as_type<uint>(x);
    const uchar sign = uchar((bits >> 24) & 0x80u);
    const uint abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits > 0x7F800000u) return uchar(sign | 0x7Fu);
    const float ax = as_type<float>(abs_bits);
    if (ax >= 448.0f) return uchar(sign | 0x7Eu);
    if (ax == 0.0f) return sign;
    if (ax < 0.015625f) {
        const float scaled = ax * 512.0f;
        const float fl = floor(scaled);
        const float frac = scaled - fl;
        int q = int(fl);
        if (frac > 0.5f || (frac == 0.5f && (q & 1) != 0)) {
            ++q;
        }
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

inline float vf_e4m3fn_to_f32(uchar b) {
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
)metal";

// Single-TG 256-thread per-row dynamic OCP FP8 E4M3FN quantization (absmax / 448.0f, RNE).
inline constexpr auto quantize_fp8_per_row_source = R"metal(
    #pragma clang fp contract(off)
    const int K = params[0];
    const int row = int(threadgroup_position_in_grid.x);
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int64_t row_base = int64_t(row) * int64_t(K);

    threadgroup float tg_max[8];
    float local_amax = 0.0f;
    bool local_nonfinite = false;

    for (int col = int(tid); col < K; col += 256) {
        const float v = float(x[row_base + col]);
        if (!isfinite(v)) {
            local_nonfinite = true;
        } else {
            local_amax = fmax(local_amax, fabs(v));
        }
    }

    const float sg_max = simd_max(local_amax);
    const bool sg_nf = simd_any(local_nonfinite);
    if (lane == 0u) {
        tg_max[sg] = sg_nf ? INFINITY : sg_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float amax = 0.0f;
    #pragma clang loop unroll(full)
    for (int s = 0; s < 8; ++s) {
        amax = fmax(amax, tg_max[s]);
    }
    const bool row_nonfinite = !isfinite(amax);
    const float scale = row_nonfinite ? NAN : fmax(amax / 448.0f, 1e-12f);
    const float inv_scale = row_nonfinite ? 0.0f : (1.0f / scale);

    for (int col = int(tid); col < K; col += 256) {
        const float v = float(x[row_base + col]);
        out_q[row_base + col] = row_nonfinite ? uchar(0) : vf_f32_to_e4m3fn(v * inv_scale);
    }
    if (tid == 0u) {
        out_scale[row] = scale;
    }
)metal";

// Zero-TG-SRAM single-simdgroup (32 threads x 4 elements = 128) dynamic OCP FP8 E4M3FN
// quantization per (row, 128-element K block).
inline constexpr auto quantize_fp8_block128_source = R"metal(
    #pragma clang fp contract(off)
    const int K = params[0];
    const int k_blocks = params[1];
    const int kb = int(threadgroup_position_in_grid.x);
    const int row = int(threadgroup_position_in_grid.y);
    const uint lane = thread_index_in_simdgroup;
    const int64_t row_base = int64_t(row) * int64_t(K);
    const int col_base = kb * 128 + int(lane) * 4;

    float vals[4];
    float local_amax = 0.0f;
    bool local_nonfinite = false;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
        const int col = col_base + j;
        if (col < K) {
            const float v = float(x[row_base + col]);
            vals[j] = v;
            if (!isfinite(v)) {
                local_nonfinite = true;
            } else {
                local_amax = fmax(local_amax, fabs(v));
            }
        } else {
            vals[j] = 0.0f;
        }
    }

    const float amax = simd_max(local_amax);
    const bool blk_nonfinite = simd_any(local_nonfinite);
    const float scale = blk_nonfinite ? NAN : fmax(amax / 448.0f, 1e-12f);
    const float inv_scale = blk_nonfinite ? 0.0f : (1.0f / scale);

    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
        const int col = col_base + j;
        if (col < K) {
            out_q[row_base + col] = blk_nonfinite ? uchar(0) : vf_f32_to_e4m3fn(vals[j] * inv_scale);
        }
    }
    if (lane == 0u) {
        out_scale[int64_t(row) * k_blocks + kb] = scale;
    }
)metal";

inline constexpr auto decode_fp8_e4m3fn_source = R"metal(
    const uint64_t total = uint64_t(uint32_t(params[0])) | (uint64_t(uint32_t(params[1])) << 32);
    const uint64_t idx = uint64_t(thread_position_in_grid.x);
    if (idx < total) {
        out[idx] = vf_e4m3fn_to_f32(x[idx]);
    }
)metal";

inline constexpr auto fp4_e2m1_metal_header = R"metal(
#include <metal_stdlib>
using namespace metal;

inline uchar vf_f32_to_e2m1fn(float x) {
    const uint bits = as_type<uint>(x);
    const uchar sign = uchar((bits >> 28) & 0x08u);
    const uint abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits > 0x7F800000u) return uchar(0u);
    const float ax = as_type<float>(abs_bits);
    uchar mag = 0u;
    if (!(ax > 0.25f)) {
        mag = 0u;
    } else if (ax < 0.75f) {
        mag = 1u;
    } else if (ax <= 1.25f) {
        mag = 2u;
    } else if (ax < 1.75f) {
        mag = 3u;
    } else if (ax <= 2.5f) {
        mag = 4u;
    } else if (ax < 3.5f) {
        mag = 5u;
    } else if (ax <= 5.0f) {
        mag = 6u;
    } else {
        mag = 7u;
    }
    return uchar(sign | mag);
}

inline float vf_e2m1fn_to_f32(uint nib) {
    constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float mag = kLut[nib & 0x07u];
    return (nib & 0x08u) ? -mag : mag;
}

inline float vf_e8m0_to_f32(uint e) {
    if (e == 0xFFu) return NAN;
    return as_type<float>(e == 0u ? 0x00400000u : (e << 23));
}

inline uchar vf_encode_e8m0_from_amax(float amax) {
    if (!isfinite(amax)) return uchar(0xFFu);
    if (!(amax > 0.0f)) return uchar(0u);
    const bool small = amax < 1.0f;
    const float req = (small ? (amax * 16.0f) : amax) / 6.0f;
    const uint bits = as_type<uint>(req);
    const uint be = (bits >> 23) & 0xFFu;
    const uint mant = bits & 0x7FFFFFu;
    if (be == 0u) {
        return uchar(0u);
    }
    int exp = int(be) + (mant != 0u ? 1 : 0) - (small ? 4 : 0);
    if (exp < 0) exp = 0;
    if (exp > 254) exp = 254;
    return uchar(exp);
}

inline float vf_scale_by_inv_e8m0(float v, uint exp_u8) {
    if (exp_u8 == 254u) {
        return (v * 0.5f) * as_type<float>(1u << 23);
    }
    return v * as_type<float>((254u - exp_u8) << 23);
}
)metal";

// Zero-TG-SRAM single-simdgroup (32 threads = 32 elements) dynamic OCP MXFP4 (G=32)
// quantization per (row, 32-element K block). Low nibble holds even k, high nibble odd k+1.
inline constexpr auto quantize_mxfp4_block32_source = R"metal(
    #pragma clang fp contract(off)
    const int K = params[0];
    const int k_blocks = params[1];
    const int kb = int(threadgroup_position_in_grid.x);
    const int row = int(threadgroup_position_in_grid.y);
    const uint lane = thread_index_in_simdgroup;
    const int64_t row_base = int64_t(row) * int64_t(K);
    const int col = kb * 32 + int(lane);

    const float v = float(x[row_base + col]);
    const bool nf = !isfinite(v);
    const float amax = simd_max(nf ? 0.0f : fabs(v));
    const bool blk_nf = simd_any(nf);

    const uchar exp_u8 = blk_nf ? uchar(0xFFu) : vf_encode_e8m0_from_amax(amax);
    const uint nib = blk_nf ? 0u : uint(vf_f32_to_e2m1fn(vf_scale_by_inv_e8m0(v, uint(exp_u8))));
    const uint hi_nib = simd_shuffle_down(nib, ushort(1u));

    if ((lane & 1u) == 0u) {
        const int64_t dst = int64_t(row) * int64_t(K >> 1) + int64_t(kb) * 16 + int64_t(lane >> 1);
        out_q[dst] = uchar((nib & 0x0Fu) | ((hi_nib & 0x0Fu) << 4));
    }
    if (lane == 0u) {
        out_scale[int64_t(row) * int64_t(k_blocks) + kb] = exp_u8;
    }
)metal";

inline constexpr auto decode_fp4_e2m1fn_source = R"metal(
    const uint64_t total_bytes = uint64_t(uint32_t(params[0])) | (uint64_t(uint32_t(params[1])) << 32);
    const uint64_t idx = uint64_t(thread_position_in_grid.x);
    if (idx < total_bytes) {
        const uint b = uint(x[idx]);
        out[idx * 2u] = vf_e2m1fn_to_f32(b & 0x0Fu);
        out[idx * 2u + 1u] = vf_e2m1fn_to_f32((b >> 4) & 0x0Fu);
    }
)metal";

inline constexpr auto decode_e8m0_source = R"metal(
    const uint64_t total = uint64_t(uint32_t(params[0])) | (uint64_t(uint32_t(params[1])) << 32);
    const uint64_t idx = uint64_t(thread_position_in_grid.x);
    if (idx < total) {
        out[idx] = vf_e8m0_to_f32(uint(x[idx]));
    }
)metal";

inline constexpr auto swap_nvfp4_nibbles_source = R"metal(
    const uint64_t total = uint64_t(uint32_t(params[0])) | (uint64_t(uint32_t(params[1])) << 32);
    const uint64_t idx = uint64_t(thread_position_in_grid.x);
    if (idx < total) {
        const uchar b = x[idx];
        out[idx] = uchar(((b & 0x0Fu) << 4) | (b >> 4));
    }
)metal";

inline constexpr auto metal4_nax_header = R"metal(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
)metal";

// Single-TG 256-thread 4-pass Radix-4 Conference-4 H_256 = (1/16) H_4^{\otimes 4}.
// H_4 = 1_{4x4} - 2 J_4 gives y_k = (x_0 + x_1 + x_2 + x_3) - 2 x_{3 - k}.
// Passes 0 (stride 1) and 1 (stride 4) run in registers via simd_shuffle_xor,
// followed by a bank-conflict-free padded 16x17 threadgroup transpose and
// register passes 2 (stride 16) and 3 (stride 64), scaled by 1/16.
inline constexpr auto conference_h256_source = R"metal(
    #pragma clang fp contract(off)
    const int groups = params[0];
    const int g = int(threadgroup_position_in_grid.x);
    const int row = int(threadgroup_position_in_grid.y);
    const uint tid = thread_position_in_threadgroup.x;
    const int64_t base = (int64_t(row) * groups + g) * 256;

    float v = float(x[base + tid]);

    // Pass 0 (stride 1)
    {
        const float s01 = v + simd_shuffle_xor(v, ushort(1u));
        const float sum4 = s01 + simd_shuffle_xor(s01, ushort(2u));
        const float opp = simd_shuffle_xor(v, ushort(3u));
        v = sum4 - 2.0f * opp;
    }
    // Pass 1 (stride 4)
    {
        const float s01 = v + simd_shuffle_xor(v, ushort(4u));
        const float sum4 = s01 + simd_shuffle_xor(s01, ushort(8u));
        const float opp = simd_shuffle_xor(v, ushort(12u));
        v = sum4 - 2.0f * opp;
    }

    threadgroup float buf[272];
    const uint hi = tid >> 4;
    const uint lo = tid & 15u;
    buf[hi * 17u + lo] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float u = buf[lo * 17u + hi];

    // Pass 2 (original stride 16, now stride 1 in transposed layout)
    {
        const float s01 = u + simd_shuffle_xor(u, ushort(1u));
        const float sum4 = s01 + simd_shuffle_xor(s01, ushort(2u));
        const float opp = simd_shuffle_xor(u, ushort(3u));
        u = sum4 - 2.0f * opp;
    }
    // Pass 3 (original stride 64, now stride 4 in transposed layout)
    {
        const float s01 = u + simd_shuffle_xor(u, ushort(4u));
        const float sum4 = s01 + simd_shuffle_xor(s01, ushort(8u));
        const float opp = simd_shuffle_xor(u, ushort(12u));
        u = (sum4 - 2.0f * opp) * 0.0625f;
    }

    buf[lo * 17u + hi] = u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    out[base + tid] = buf[hi * 17u + lo];
)metal";

// Each SIMD group rotates a 256-element block with eight registers per lane.
inline constexpr auto rotate_quantize_h256_sg_nr8_header = R"metal(
#include <metal_stdlib>
using namespace metal;

inline void vf_image_h4_reg(thread float& a0, thread float& a1, thread float& a2, thread float& a3) {
    #pragma clang fp reassociate(off) contract(off)
    const float s01 = a0 + a1;
    const float s23 = a2 + a3;
    const float sum4 = s01 + s23;
    const float r0 = sum4 - 2.0f * a3;
    const float r1 = sum4 - 2.0f * a2;
    const float r2 = sum4 - 2.0f * a1;
    const float r3 = sum4 - 2.0f * a0;
    a0 = r0;
    a1 = r1;
    a2 = r2;
    a3 = r3;
}

inline void vf_image_h256_sg_nr8(thread float h[8], thread bool& local_nonfinite, thread float& local_amax) {
    #pragma clang fp reassociate(off) contract(off)
    #pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i) {
        if (!isfinite(h[i])) {
            local_nonfinite = true;
        }
    }
    // Pass 0 (stride 1): within each 4-element register group.
    vf_image_h4_reg(h[0], h[1], h[2], h[3]);
    vf_image_h4_reg(h[4], h[5], h[6], h[7]);

    // Pass 1 (stride 4): pair h[k], h[k+4] with lane^1.
    #pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) {
        const float s01 = h[k] + h[k + 4];
        const float sum4 = s01 + simd_shuffle_xor(s01, ushort(1u));
        const float mate_lo = simd_shuffle_xor(h[k], ushort(1u));
        const float mate_hi = simd_shuffle_xor(h[k + 4], ushort(1u));
        h[k] = sum4 - 2.0f * mate_hi;
        h[k + 4] = sum4 - 2.0f * mate_lo;
    }

    // Pass 2 (stride 16 = lane xor 2, 4, 6) and Pass 3 (stride 64 = lane xor 8, 16, 24).
    #pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i) {
        float v = h[i];
        {
            const float s01 = v + simd_shuffle_xor(v, ushort(2u));
            const float sum4 = s01 + simd_shuffle_xor(s01, ushort(4u));
            const float opp = simd_shuffle_xor(v, ushort(6u));
            v = sum4 - 2.0f * opp;
        }
        {
            const float s01 = v + simd_shuffle_xor(v, ushort(8u));
            const float sum4 = s01 + simd_shuffle_xor(s01, ushort(16u));
            const float opp = simd_shuffle_xor(v, ushort(24u));
            v = (sum4 - 2.0f * opp) * 0.0625f;
        }
        h[i] = v;
        if (!isfinite(v)) {
            local_nonfinite = true;
        } else {
            local_amax = fmax(local_amax, fabs(v));
        }
    }
}
)metal";

inline constexpr auto rotate_quantize_h256_sg_nr8_source = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    const device int* dimensions = params;
    const int groups = dimensions[0];
    const size_t row = size_t(threadgroup_position_in_grid.y);
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const size_t row_base = row * size_t(groups) * 256ul;

#ifdef VF_ADALN
    const size_t width = size_t(groups) * 256ul;
    // Preserve the RMS reduction order of 32 logical SIMD groups.
    threadgroup float sums[32];
    for (uint logical_sg = sg; logical_sg < 32u; logical_sg += SG_COUNT) {
        float squares = 0.0f;
        for (size_t col = (logical_sg * 32u + lane) * 4u; col < width; col += 4096ul) {
            const auto v = *reinterpret_cast<const device packed_vec<IN_T, 4>*>(x + row_base + col);
            for (uint j = 0; j < 4u; ++j) {
                const float value = float(v[j]);
                squares = metal::fma(value, value, squares);
            }
        }
        const float total = simd_sum(squares);
        if (lane == 0u) {
            sums[logical_sg] = total;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sum = simd_sum(sums[lane]);
    const float inverse_rms = metal::precise::rsqrt(sum / float(width) + eps[0]);
#endif

    // Scratch and synchronization are only for the row-wide maximum.
    threadgroup float tg_max[SG_COUNT];
    float saved[ITERS][8];
    float local_amax = 0.0f;
    bool local_nonfinite = false;

    #pragma clang loop unroll(full)
    for (int it = 0; it < ITERS; ++it) {
        const int g = int(sg) + it * SG_COUNT;
        if (g < groups) {
            const size_t off0 = row_base + size_t(g) * 256ul + size_t(lane) * 8ul;
#if defined(VF_SWIGLU) || defined(VF_SIG_GATE) || defined(VF_MUL_GATE) || defined(VF_ADALN)
            float h[8];
            #pragma clang loop unroll(full)
            for (uint part = 0; part < 2u; ++part) {
                const size_t off = off0 + part * 4u;
#if defined(VF_SWIGLU)
                const auto lhs = *reinterpret_cast<const device packed_vec<IN_T, 4>*>(gate + off);
                const auto rhs = *reinterpret_cast<const device packed_vec<IN_T, 4>*>(up + off);
#elif defined(VF_SIG_GATE)
                const auto lhs = *reinterpret_cast<const device packed_vec<IN_T, 4>*>(gate_raw + off);
                const auto rhs = *reinterpret_cast<const device packed_vec<IN_T, 4>*>(attn + off);
#elif defined(VF_MUL_GATE)
                const auto lhs = *reinterpret_cast<const device packed_vec<IN_T, 4>*>(sig_gate + off);
                const auto rhs = *reinterpret_cast<const device packed_vec<IN_T, 4>*>(attn + off);
#else
                const auto values = *reinterpret_cast<const device packed_vec<IN_T, 4>*>(x + off);
                const size_t col = off - row_base;
                const auto w = *reinterpret_cast<const device packed_float4*>(weight + col);
                const auto g = *reinterpret_cast<const device packed_float4*>(gain + col);
                const auto b = *reinterpret_cast<const device packed_float4*>(shift + col);
#endif
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4u; ++j) {
#if defined(VF_ADALN)
                    const float normed = (float(values[j]) * inverse_rms) * w[j];
                    h[part * 4u + j] = float(OUT_T(g[j] * normed + b[j]));
#elif defined(VF_MUL_GATE)
                    h[part * 4u + j] = float(OUT_T(IN_T(float(rhs[j]) * float(lhs[j]))));
#else
                    const IN_T v = lhs[j];
                    const auto sy = 1 / (1 + metal::precise::exp(metal::abs(v)));
                    const IN_T sig = v < IN_T(0) ? sy : (IN_T(1) - sy);
#ifdef VF_SWIGLU
                    const IN_T silu = v * sig;
                    const IN_T product = silu * rhs[j];
#else
                    const IN_T product = IN_T(float(rhs[j]) * float(sig));
#endif
                    h[part * 4u + j] = float(OUT_T(product));
#endif
                }
            }
#else
            const auto x0 = *reinterpret_cast<const device packed_vec<T, 4>*>(x + off0);
            const auto x1 = *reinterpret_cast<const device packed_vec<T, 4>*>(x + off0 + 4ul);
            float h[8] = {
                float(x0.x), float(x0.y), float(x0.z), float(x0.w),
                float(x1.x), float(x1.y), float(x1.z), float(x1.w)
            };
#endif
            vf_image_h256_sg_nr8(h, local_nonfinite, local_amax);
            #pragma clang loop unroll(full)
            for (int i = 0; i < 8; ++i) {
                saved[it][i] = h[i];
            }
        }
    }

    const float sg_max = simd_max(local_amax);
    const bool sg_nf = simd_any(local_nonfinite);
    if (lane == 0u) {
        tg_max[sg] = sg_nf ? INFINITY : sg_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float amax = 0.0f;
    #pragma clang loop unroll(full)
    for (int s = 0; s < SG_COUNT; ++s) {
        amax = fmax(amax, tg_max[s]);
    }
    const bool row_nonfinite = !isfinite(amax);
    const float scale = row_nonfinite ? NAN : fmax(amax / 127.0f, 1e-12f);
    const float inv_scale = row_nonfinite ? 0.0f : (1.0f / scale);

    auto q_byte = [&](float v) -> int8_t {
        const float qf = row_nonfinite ? 0.0f : clamp(rint(v * inv_scale), -127.0f, 127.0f);
        return int8_t(int(qf));
    };

    #pragma clang loop unroll(full)
    for (int it = 0; it < ITERS; ++it) {
        const int g = int(sg) + it * SG_COUNT;
        if (g < groups) {
            const size_t off0 = row_base + size_t(g) * 256ul + size_t(lane) * 8ul;
            *reinterpret_cast<device packed_char4*>(out_q + off0) = packed_char4(
                q_byte(saved[it][0]), q_byte(saved[it][1]),
                q_byte(saved[it][2]), q_byte(saved[it][3]));
            *reinterpret_cast<device packed_char4*>(out_q + off0 + 4ul) = packed_char4(
                q_byte(saved[it][4]), q_byte(saved[it][5]),
                q_byte(saved[it][6]), q_byte(saved[it][7]));
        }
    }
    if (tid == 0u) {
        out_scale[row] = scale;
    }
)metal";

// Two-pass 512-thread per-row Conference-4 H_256 rotation + symmetric int8
// quantization for wide rows (groups > 32, K > 8192 such as 9728 / 16384).
// Avoids thread-local register/stack arrays while keeping each 16-32 KiB row
// resident in L1/L2 cache across the two passes.
inline constexpr auto rotate_quantize_h256_twopass_source = R"metal(
    #pragma clang fp contract(off)
    const int groups = params[0];
    const size_t row = size_t(threadgroup_position_in_grid.y);
    const uint tid = thread_position_in_threadgroup.x;
    const uint wing = tid >> 8;
    const uint ltid = tid & 255u;
    const uint hi = ltid >> 4;
    const uint lo = ltid & 15u;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const size_t row_base = row * size_t(groups) * 256ul;
    const int iters = (groups + 1) >> 1;

    threadgroup float buf[2][272];
    threadgroup float tg_max[16];
    float local_amax = 0.0f;
    bool local_nonfinite = false;

    // Pass 1: find exact row absmax across all H_256 blocks
    for (int it = 0; it < iters; ++it) {
        const int g = int(wing) + (it << 1);
        const bool valid = (g < groups);
        const size_t idx = row_base + size_t(g) * 256ul + ltid;
#if defined(VF_SWIGLU)
        float v = 0.0f;
        if (valid) {
            const IN_T g = gate[idx];
            const auto sy = 1 / (1 + metal::precise::exp(metal::abs(g)));
            const IN_T sig = (g < IN_T(0)) ? sy : (IN_T(1) - sy);
            const IN_T silu_g = g * sig;
            const IN_T prod = silu_g * up[idx];
            v = float(OUT_T(prod));
        }
#elif defined(VF_SIG_GATE)
        float v = 0.0f;
        if (valid) {
            const IN_T gv = gate_raw[idx];
            const auto sy = 1 / (1 + metal::precise::exp(metal::abs(gv)));
            const IN_T sig = (gv < IN_T(0)) ? sy : (IN_T(1) - sy);
            const IN_T prod = IN_T(float(attn[idx]) * float(sig));
            v = float(OUT_T(prod));
        }
#elif defined(VF_MUL_GATE)
        float v = 0.0f;
        if (valid) {
            const IN_T prod = IN_T(float(attn[idx]) * float(sig_gate[idx]));
            v = float(OUT_T(prod));
        }
#else
        float v = valid ? float(x[idx]) : 0.0f;
#endif
        if (valid && !isfinite(v)) {
            local_nonfinite = true;
        }
        {
            const float s01 = v + simd_shuffle_xor(v, ushort(1u));
            const float sum4 = s01 + simd_shuffle_xor(s01, ushort(2u));
            const float opp = simd_shuffle_xor(v, ushort(3u));
            v = sum4 - 2.0f * opp;
        }
        {
            const float s01 = v + simd_shuffle_xor(v, ushort(4u));
            const float sum4 = s01 + simd_shuffle_xor(s01, ushort(8u));
            const float opp = simd_shuffle_xor(v, ushort(12u));
            v = sum4 - 2.0f * opp;
        }
        buf[wing][hi * 17u + lo] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float u = buf[wing][lo * 17u + hi];
        {
            const float s01 = u + simd_shuffle_xor(u, ushort(1u));
            const float sum4 = s01 + simd_shuffle_xor(s01, ushort(2u));
            const float opp = simd_shuffle_xor(u, ushort(3u));
            u = sum4 - 2.0f * opp;
        }
        {
            const float s01 = u + simd_shuffle_xor(u, ushort(4u));
            const float sum4 = s01 + simd_shuffle_xor(s01, ushort(8u));
            const float opp = simd_shuffle_xor(u, ushort(12u));
            u = (sum4 - 2.0f * opp) * 0.0625f;
        }
        if (valid) {
            if (!isfinite(u)) {
                local_nonfinite = true;
            } else {
                local_amax = fmax(local_amax, fabs(u));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float sg_max = simd_max(local_amax);
    const bool sg_nf = simd_any(local_nonfinite);
    if (lane == 0u) {
        tg_max[sg] = sg_nf ? INFINITY : sg_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float amax = 0.0f;
    #pragma clang loop unroll(full)
    for (int s = 0; s < 16; ++s) {
        amax = fmax(amax, tg_max[s]);
    }
    const bool row_nonfinite = !isfinite(amax);
    const float scale = row_nonfinite ? NAN : fmax(amax / 127.0f, 1e-12f);
    const float inv_scale = row_nonfinite ? 0.0f : (1.0f / scale);

    // Pass 2: rotate from warm cache, un-transpose, quantize, coalesced store
    for (int it = 0; it < iters; ++it) {
        const int g = int(wing) + (it << 1);
        const bool valid = (g < groups);
        const size_t idx = row_base + size_t(g) * 256ul + ltid;
#if defined(VF_SWIGLU)
        float v = 0.0f;
        if (valid && !row_nonfinite) {
            const IN_T g = gate[idx];
            const auto sy = 1 / (1 + metal::precise::exp(metal::abs(g)));
            const IN_T sig = (g < IN_T(0)) ? sy : (IN_T(1) - sy);
            const IN_T silu_g = g * sig;
            const IN_T prod = silu_g * up[idx];
            v = float(OUT_T(prod));
        }
#elif defined(VF_SIG_GATE)
        float v = 0.0f;
        if (valid && !row_nonfinite) {
            const IN_T gv = gate_raw[idx];
            const auto sy = 1 / (1 + metal::precise::exp(metal::abs(gv)));
            const IN_T sig = (gv < IN_T(0)) ? sy : (IN_T(1) - sy);
            const IN_T prod = IN_T(float(attn[idx]) * float(sig));
            v = float(OUT_T(prod));
        }
#elif defined(VF_MUL_GATE)
        float v = 0.0f;
        if (valid && !row_nonfinite) {
            const IN_T prod = IN_T(float(attn[idx]) * float(sig_gate[idx]));
            v = float(OUT_T(prod));
        }
#else
        float v = (valid && !row_nonfinite) ? float(x[idx]) : 0.0f;
#endif
        {
            const float s01 = v + simd_shuffle_xor(v, ushort(1u));
            const float sum4 = s01 + simd_shuffle_xor(s01, ushort(2u));
            const float opp = simd_shuffle_xor(v, ushort(3u));
            v = sum4 - 2.0f * opp;
        }
        {
            const float s01 = v + simd_shuffle_xor(v, ushort(4u));
            const float sum4 = s01 + simd_shuffle_xor(s01, ushort(8u));
            const float opp = simd_shuffle_xor(v, ushort(12u));
            v = sum4 - 2.0f * opp;
        }
        buf[wing][hi * 17u + lo] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float u = buf[wing][lo * 17u + hi];
        {
            const float s01 = u + simd_shuffle_xor(u, ushort(1u));
            const float sum4 = s01 + simd_shuffle_xor(s01, ushort(2u));
            const float opp = simd_shuffle_xor(u, ushort(3u));
            u = sum4 - 2.0f * opp;
        }
        {
            const float s01 = u + simd_shuffle_xor(u, ushort(4u));
            const float sum4 = s01 + simd_shuffle_xor(s01, ushort(8u));
            const float opp = simd_shuffle_xor(u, ushort(12u));
            u = (sum4 - 2.0f * opp) * 0.0625f;
        }
        buf[wing][lo * 17u + hi] = u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid) {
            const float out_v = buf[wing][hi * 17u + lo];
            const float qf = row_nonfinite ? 0.0f : clamp(rint(out_v * inv_scale), -127.0f, 127.0f);
            out_q[row_base + int64_t(g) * 256 + ltid] = int8_t(int(qf));
        }
    }
    if (tid == 0u) {
        out_scale[row] = scale;
    }
)metal";

// Metal 3 deterministic SIMD W8A8 projection kernel for M < 32, N < 32,
// and Apple GPUs without NAX.
// Accumulates exact int32 dot products across the full row K (safe up to
// K = 130,816 even for arbitrary signed int8 inputs) and scales once by
// x_scale[m] * w_scale[n] in the epilogue.
inline constexpr auto w8a8_simd_source = R"metal(
    #pragma clang fp contract(off)
    const int M = params[0];
    const int N = params[1];
    const int G = params[2];
    const int K4 = G << 6;

    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int m0 = int(threadgroup_position_in_grid.y) * BM_SG;
    const int n0 = (int(threadgroup_position_in_grid.x) * 4 + int(sg)) * BN_SG;
    if (m0 >= M || n0 >= N) {
        return;
    }

    const bool a_aligned4 = (uintptr_t(a) & 3u) == 0u;
    const bool b_aligned4 = (uintptr_t(b) & 3u) == 0u;
    auto load_i8x4 = [](const device int8_t* ptr, int64_t off4, bool aligned4) -> vec<int8_t, 4> {
        if (aligned4) {
            return reinterpret_cast<const device vec<int8_t, 4>*>(ptr)[off4];
        }
        const int64_t base = off4 * 4;
        return vec<int8_t, 4>(ptr[base], ptr[base + 1], ptr[base + 2], ptr[base + 3]);
    };

    int32_t acc[BM_SG][BN_SG];
    #pragma clang loop unroll(full)
    for (int rm = 0; rm < BM_SG; ++rm) {
        #pragma clang loop unroll(full)
        for (int cn = 0; cn < BN_SG; ++cn) {
            acc[rm][cn] = 0;
        }
    }

    for (int g = 0; g < G; ++g) {
        const int col4 = (g << 6) + int(lane) * 2;
        vec<int8_t, 4> xv0[BM_SG];
        vec<int8_t, 4> xv1[BM_SG];
        #pragma clang loop unroll(full)
        for (int rm = 0; rm < BM_SG; ++rm) {
            const int gm = m0 + rm;
            if (gm < M) {
                const int64_t a_off = int64_t(gm) * K4 + col4;
                xv0[rm] = load_i8x4(a, a_off, a_aligned4);
                xv1[rm] = load_i8x4(a, a_off + 1, a_aligned4);
            } else {
                xv0[rm] = vec<int8_t, 4>(0);
                xv1[rm] = vec<int8_t, 4>(0);
            }
        }

        #pragma clang loop unroll(full)
        for (int cn = 0; cn < BN_SG; ++cn) {
            const int gn = n0 + cn;
            if (gn >= N) {
                continue;
            }
            const int64_t b_off = int64_t(gn) * K4 + col4;
            const vec<int8_t, 4> wv0 = load_i8x4(b, b_off, b_aligned4);
            const vec<int8_t, 4> wv1 = load_i8x4(b, b_off + 1, b_aligned4);

            #pragma clang loop unroll(full)
            for (int rm = 0; rm < BM_SG; ++rm) {
                if (m0 + rm < M) {
                    acc[rm][cn] +=
                        int32_t(xv0[rm].x) * int32_t(wv0.x) +
                        int32_t(xv0[rm].y) * int32_t(wv0.y) +
                        int32_t(xv0[rm].z) * int32_t(wv0.z) +
                        int32_t(xv0[rm].w) * int32_t(wv0.w) +
                        int32_t(xv1[rm].x) * int32_t(wv1.x) +
                        int32_t(xv1[rm].y) * int32_t(wv1.y) +
                        int32_t(xv1[rm].z) * int32_t(wv1.z) +
                        int32_t(xv1[rm].w) * int32_t(wv1.w);
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (int rm = 0; rm < BM_SG; ++rm) {
        const int gm = m0 + rm;
        const float xs = (gm < M) ? x_scale[gm] : 0.0f;
        #pragma clang loop unroll(full)
        for (int cn = 0; cn < BN_SG; ++cn) {
            const int32_t dot = simd_sum(acc[rm][cn]);
            const int gn = n0 + cn;
            if (lane == 0u && gm < M && gn < N) {
                float v = (float(dot) * xs) * w_scale[gn];
                if constexpr (HAS_BIAS) {
                    v += float(bias[gn]);
                }
                out[int64_t(gm) * N + gn] = OUT_T(v);
            }
        }
    }
)metal";

// Metal 4 NAX int8 x int8 -> int32 execution_simdgroups<4> per-row projection
// kernel for M >= BM and N >= BN (e.g. 128x64x128/256 and 64x64x128).
// Uses a single int32 cooperative accumulator across full K (true 32-bit
// hardware accumulator on Apple M5 NAX, exact up to K = 130,816 for arbitrary
// signed int8 inputs), zero intra-loop drain/barriers, overlap-clamped edge
// tiles, and cooperative store on interior tiles.
inline constexpr auto w8a8_nax_sg4_source = R"metal(
    #pragma clang fp contract(off)
    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    using i8_tensor_t = metal::tensor<device int8_t, extents_t, metal::tensor_inline>;
    using out_tensor_t = metal::tensor<device OUT_T, extents_t, metal::tensor_inline>;

    const int M = params[0];
    const int N = params[1];
    const int K = params[2];
    const int tiles_m = params[3];
    const int tiles_n = params[4];
    const int swizzle_log = params[5];

    const int gx = int(threadgroup_position_in_grid.x);
    const int gy = int(threadgroup_position_in_grid.y);
    int tile_m;
    int tile_n;
    if constexpr (COMPACT_SWIZZLE) {
        const int span = 1 << swizzle_log;
        const int slab_size = tiles_n * span;
        const int linear = gy * tiles_n + gx;
        const int row_start = (linear / slab_size) << swizzle_log;
        const int local = linear % slab_size;
        const int rows = min(span, tiles_m - row_start);
        const int local_n = rows == span ? local >> swizzle_log : local / rows;
        tile_m = row_start + local - local_n * rows;
        tile_n = local_n;
    } else {
        tile_m = (gy << swizzle_log) + (gx & ((1 << swizzle_log) - 1));
        tile_n = gx >> swizzle_log;
        if (tile_m >= tiles_m || tile_n >= tiles_n) {
            return;
        }
    }

    const int orig_m0 = tile_m * BM;
    const int orig_n0 = tile_n * BN;
    const int m0 = (orig_m0 + BM <= M) ? orig_m0 : (M - BM);
    const int n0 = (orig_n0 + BN <= N) ? orig_n0 : (N - BN);
    const bool interior = (m0 == orig_m0) && (n0 == orig_n0);

    i8_tensor_t tA((device int8_t*)a, extents_t(K, M), strides_t{1, K});
    i8_tensor_t tB((device int8_t*)b, extents_t(K, N), strides_t{1, K});

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;

    auto a_slice = [&](int k0) { return tA.template slice<BK, BM>(k0, m0); };
    auto b_slice = [&](int k0) { return tB.template slice<BK, BN>(k0, n0); };
    using a_t = decltype(a_slice(0));
    using b_t = decltype(b_slice(0));

    auto cT = op.template get_destination_cooperative_tensor<a_t, b_t, int32_t>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        cT[i] = 0;
    }

    for (int k0 = 0; k0 < K; k0 += BK) {
        auto a_tile = a_slice(k0);
        auto b_tile = b_slice(k0);
        op.run(a_tile, b_tile, cT);
    }

    if (interior) {
        auto dT = op.template get_destination_cooperative_tensor<a_t, b_t, OUT_T>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                const auto idx = cT.get_multidimensional_index(i);
                const int gm = m0 + int(idx[1]);
                const int gn = n0 + int(idx[0]);
                float v = (float(cT[i]) * x_scale[gm]) * w_scale[gn];
                if constexpr (HAS_BIAS) {
                    v += float(bias[gn]);
                }
                dT[i] = OUT_T(v);
            }
        }
        out_tensor_t tD((device OUT_T*)out, extents_t(N, M), strides_t{1, N});
        auto d_tile = tD.template slice<BN, BM>(n0, m0);
        dT.store(d_tile);
    } else {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                const auto idx = cT.get_multidimensional_index(i);
                const int gm = m0 + int(idx[1]);
                const int gn = n0 + int(idx[0]);
                if (gm >= orig_m0 && gn >= orig_n0 && gm < M && gn < N) {
                    float v = (float(cT[i]) * x_scale[gm]) * w_scale[gn];
                    if constexpr (HAS_BIAS) {
                        v += float(bias[gn]);
                    }
                    out[int64_t(gm) * N + gn] = OUT_T(v);
                }
            }
        }
    }
)metal";

// Metal 4 NAX int8 x int8 -> int32 execution_simdgroup per-row projection
// kernel for small-M or small-N regimes (M >= 32 && N >= 32, where M < 64 or
// N < 64, e.g. prompt text encoders with M = 39..63). 1x4 simdgroups compute
// a 32x128 tile (32x32 per simdgroup) with overlap-clamped in-bounds slices.
inline constexpr auto w8a8_nax_sg1_source = R"metal(
    #pragma clang fp contract(off)
    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    using i8_tensor_t = metal::tensor<device int8_t, extents_t, metal::tensor_inline>;

    constexpr int TSM = 32;
    constexpr int TSN = 32;
    constexpr int BK = 64;

    const int M = params[0];
    const int N = params[1];
    const int K = params[2];
    const int tiles_m = params[3];
    const int tiles_n = params[4];

    const int tile_m = int(threadgroup_position_in_grid.y);
    const int tile_n = int(threadgroup_position_in_grid.x);
    if (tile_m >= tiles_m || tile_n >= tiles_n) {
        return;
    }

    const int sg = int(simdgroup_index_in_threadgroup);
    const int orig_m0 = tile_m * TSM;
    const int orig_n0 = (tile_n * 4 + sg) * TSN;
    if (orig_m0 >= M || orig_n0 >= N) {
        return;
    }
    const int m0 = (orig_m0 + TSM <= M) ? orig_m0 : (M - TSM);
    const int n0 = (orig_n0 + TSN <= N) ? orig_n0 : (N - TSN);

    i8_tensor_t tA((device int8_t*)a, extents_t(K, M), strides_t{1, K});
    i8_tensor_t tB((device int8_t*)b, extents_t(K, N), strides_t{1, K});

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        TSM, TSN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;

    auto a_slice = [&](int k0) { return tA.template slice<BK, TSM>(k0, m0); };
    auto b_slice = [&](int k0) { return tB.template slice<BK, TSN>(k0, n0); };
    using a_t = decltype(a_slice(0));
    using b_t = decltype(b_slice(0));

    auto cT = op.template get_destination_cooperative_tensor<a_t, b_t, int32_t>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        cT[i] = 0;
    }

    for (int k0 = 0; k0 < K; k0 += BK) {
        auto a_tile = a_slice(k0);
        auto b_tile = b_slice(k0);
        op.run(a_tile, b_tile, cT);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            const auto idx = cT.get_multidimensional_index(i);
            const int gm = m0 + int(idx[1]);
            const int gn = n0 + int(idx[0]);
            if (gm >= orig_m0 && gn >= orig_n0 && gm < M && gn < N) {
                float v = (float(cT[i]) * x_scale[gm]) * w_scale[gn];
                if constexpr (HAS_BIAS) {
                    v += float(bias[gn]);
                }
                out[int64_t(gm) * N + gn] = OUT_T(v);
            }
        }
    }
)metal";

void skip_ws(std::string_view s, size_t& pos) {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) {
        ++pos;
    }
}

bool parse_json_string(std::string_view s, size_t& pos, std::string& out) {
    skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '"') {
        return false;
    }
    ++pos;
    out.clear();
    while (pos < s.size()) {
        const char c = s[pos++];
        if (c == '"') {
            return true;
        }
        if (c == '\\') {
            if (pos >= s.size()) {
                return false;
            }
            out.push_back(s[pos++]);
        } else {
            out.push_back(c);
        }
    }
    return false;
}

bool parse_json_bool(std::string_view s, size_t& pos, bool& out) {
    skip_ws(s, pos);
    if (s.substr(pos, 4) == "true") {
        pos += 4;
        out = true;
        return true;
    }
    if (s.substr(pos, 5) == "false") {
        pos += 5;
        out = false;
        return true;
    }
    return false;
}

bool parse_json_int(std::string_view s, size_t& pos, int& out) {
    skip_ws(s, pos);
    if (pos >= s.size()) {
        return false;
    }
    bool neg = false;
    if (s[pos] == '-') {
        neg = true;
        ++pos;
    }
    if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') {
        return false;
    }
    int64_t val = 0;
    while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
        val = val * 10 + (s[pos] - '0');
        if (val > 1000000000LL) {
            return false;
        }
        ++pos;
    }
    out = static_cast<int>(neg ? -val : val);
    return true;
}

Array h4_half_matrix() {
    static const float data[16] = {
         0.5f,  0.5f,  0.5f, -0.5f,
         0.5f,  0.5f, -0.5f,  0.5f,
         0.5f, -0.5f,  0.5f,  0.5f,
        -0.5f,  0.5f,  0.5f,  0.5f,
    };
    return Array(data, {4, 4}, mx::float32);
}

Array apply_conference_h256_stock(const Array& x_f32) {
    const int k = x_f32.shape(-1);
    const Array xf = x_f32.dtype() == mx::float32 ? x_f32 : mx::astype(x_f32, mx::float32);
    const int groups = k / 256;
    const int rows = static_cast<int>(xf.size() / static_cast<size_t>(k));
    const Array h4 = h4_half_matrix();

    Array y = mx::reshape(xf, {rows * groups, 4, 4, 4, 4});
    for (int pass = 0; pass < 4; ++pass) {
        y = mx::matmul(y, h4);
        y = mx::transpose(y, {0, 4, 1, 2, 3});
    }
    return mx::reshape(y, x_f32.shape());
}

Array run_w8a8_nax(const Array& a_i8, const Array& x_scale_1d, const Array& b_i8,
                   const Array& w_scale_1d, const std::optional<Array>& bias,
                   mx::Dtype out_dtype, mx::StreamOrDevice stream = {}) {
    const int M = a_i8.shape(0);
    const int K = a_i8.shape(1);
    const int N = b_i8.shape(0);
    const bool has_bias = bias.has_value();
    const Array dummy_bias({0.0f}, {1}, mx::float32);
    const Array& bias_arg = has_bias ? *bias : dummy_bias;

    if (M >= 64 && N >= 64) {
        const bool small_apple11 = w8a8_use_small_apple11_tile(mx::to_stream(stream).device);
        const int bm = (!small_apple11 && M >= 128) ? 128 : 64;
        const int bn = (small_apple11 && N >= 128) ? 128 : 64;
        const int bk = (!small_apple11 && M >= 128 && K >= 8192) ? 256 : 128;
        constexpr int threads = 128;
        const int tiles_m = (M + bm - 1) / bm;
        const int tiles_n = (N + bn - 1) / bn;
        bool compact_swizzle;
        int swizzle_log;
        if (small_apple11) {
            compact_swizzle = false;
            swizzle_log = (K >= 16384 && tiles_n >= 12) ? 0 : (tiles_m >= 2 ? 1 : 0);
        } else {
            // Group eight row tiles for weight reuse without padding the last group.
            compact_swizzle = M >= 4096 && M <= 4608;
            swizzle_log = compact_swizzle ? 3 : (tiles_m >= 4 ? 2 : 0);
        }
        const int grid_y = compact_swizzle ? tiles_m : (tiles_m + (1 << swizzle_log) - 1) >> swizzle_log;
        const int grid_x = (compact_swizzle ? tiles_n : tiles_n << swizzle_log) * threads;

        static const auto k_nax_sg4 = vf::metal_kernel(
            "vf_w8a8_nax_sg4",
            {"a", "x_scale", "b", "w_scale", "bias", "params"},
            {"out"},
            w8a8_nax_sg4_source,
            metal4_nax_header,
            true);

        const Array params({M, N, K, tiles_m, tiles_n, swizzle_log}, mx::int32);
        return k_nax_sg4(
            {a_i8, x_scale_1d, b_i8, w_scale_1d, bias_arg, params},
            {{M, N}},
            {out_dtype},
            {grid_x, grid_y, 1},
            {threads, 1, 1},
            {{"OUT_T", out_dtype}, {"HAS_BIAS", has_bias}, {"COMPACT_SWIZZLE", compact_swizzle}, {"BM", bm}, {"BN", bn}, {"BK", bk}},
            std::nullopt,
            false,
            stream)[0];
    }

    // Small-M or small-N NAX path (M >= 32 && N >= 32, M < 64 or N < 64)
    constexpr int threads = 128;
    const int tiles_m = (M + 31) / 32;
    const int tiles_n = (N + 127) / 128;
    static const auto k_nax_sg1 = vf::metal_kernel(
        "vf_w8a8_nax_sg1",
        {"a", "x_scale", "b", "w_scale", "bias", "params"},
        {"out"},
        w8a8_nax_sg1_source,
        metal4_nax_header,
        true);

    const Array params({M, N, K, tiles_m, tiles_n}, mx::int32);
    return k_nax_sg1(
        {a_i8, x_scale_1d, b_i8, w_scale_1d, bias_arg, params},
        {{M, N}},
        {out_dtype},
        {tiles_n * threads, tiles_m, 1},
        {threads, 1, 1},
        {{"OUT_T", out_dtype}, {"HAS_BIAS", has_bias}},
        std::nullopt,
        false,
        stream)[0];
}

Array run_w8a8_simd(const Array& a_i8, const Array& x_scale_1d, const Array& b_i8,
                    const Array& w_scale_1d, const std::optional<Array>& bias,
                    mx::Dtype out_dtype, mx::StreamOrDevice stream = {}) {
    const int M = a_i8.shape(0);
    const int K = a_i8.shape(1);
    const int N = b_i8.shape(0);
    const int G = K / 256;

    Array a_aligned = mx::contiguous(a_i8, false, stream);
    if ((a_aligned.offset() % 4) != 0) {
        a_aligned = mx::copy(a_aligned, stream);
    }
    Array b_aligned = mx::contiguous(b_i8, false, stream);
    if ((b_aligned.offset() % 4) != 0) {
        b_aligned = mx::copy(b_aligned, stream);
    }

    const int bm_sg = M < 4 ? 1 : 4;
    const int bn_sg = M < 4 ? 4 : 2;
    const int tile_n = 4 * bn_sg;
    const int grid_x = ((N + tile_n - 1) / tile_n) * 128;
    const int grid_y = (M + bm_sg - 1) / bm_sg;

    static const auto k_simd = vf::metal_kernel(
        "vf_w8a8_simd_row",
        {"a", "x_scale", "b", "w_scale", "bias", "params"},
        {"out"},
        w8a8_simd_source,
        metal3_header,
        true);

    const bool has_bias = bias.has_value();
    const Array dummy_bias({0.0f}, {1}, mx::float32);
    const Array& bias_arg = has_bias ? *bias : dummy_bias;
    const Array params({M, N, G}, mx::int32);

    return k_simd(
        {a_aligned, x_scale_1d, b_aligned, w_scale_1d, bias_arg, params},
        {{M, N}},
        {out_dtype},
        {grid_x, grid_y, 1},
        {128, 1, 1},
        {{"OUT_T", out_dtype}, {"HAS_BIAS", has_bias}, {"BM_SG", bm_sg}, {"BN_SG", bn_sg}},
        std::nullopt,
        false,
        stream)[0];
}

bool probe_w8a8_nax(mx::Device device) {
    try {
        const auto stream = vf::new_stream(device);
        struct StreamDrainGuard {
            mx::Stream stream;
            ~StreamDrainGuard() noexcept {
                try {
                    mx::synchronize(stream);
                } catch (...) {
                }
            }
        } drain_guard{stream};
        // Probe sg1 (M=35, N=33), sg4 boundary (M=129, N=65), sg4 16-bit BF16/FP16
        // interior cooperative store (M=128, N=64), K=16384 full-scale int32
        // non-overflow (+127 x +127 x 16384 = 264,241,152), and BN=128 boundary
        // tiles when the small-Apple11 schedule is active.
        struct ProbeCase { int M; int N; int K; mx::Dtype dt; };
        std::vector<ProbeCase> cases{
            {35, 33, 512, mx::float32},
            {129, 65, 512, mx::float32},
            {128, 64, 512, mx::bfloat16},
            {128, 64, 512, mx::float16},
            {128, 128, 16384, mx::float32},
        };
        if (w8a8_use_small_apple11_tile(device)) {
            cases.push_back({64, 127, 512, mx::float32});
            cases.push_back({64, 128, 512, mx::bfloat16});
            cases.push_back({65, 129, 512, mx::float16});
            cases.push_back({129, 255, 512, mx::float32});
        }
        for (const auto tc : cases) {
            const int8_t av = (tc.K == 16384) ? int8_t(127) : int8_t(2);
            const int8_t bv = (tc.K == 16384) ? int8_t(127) : int8_t(3);
            const Array a = mx::full({tc.M, tc.K}, av, mx::int8, stream);
            const Array b = mx::full({tc.N, tc.K}, bv, mx::int8, stream);
            const float xs_val = (tc.K == 16384) ? 0.0625f : 0.25f;
            const float ws_val = (tc.K == 16384) ? 0.0625f : 0.5f;
            const Array xs = mx::full({tc.M}, xs_val, mx::float32, stream);
            const Array ws = mx::full({tc.N}, ws_val, mx::float32, stream);
            const Array out = run_w8a8_nax(a, xs, b, ws, std::nullopt, tc.dt, stream);
            mx::eval(out);
            if (out.dtype() != tc.dt || out.shape() != mx::Shape{tc.M, tc.N}) {
                return false;
            }
            const float expected = (float(int32_t(tc.K) * int32_t(av) * int32_t(bv)) * xs_val) * ws_val;
            const Array out_f32 = tc.dt == mx::float32 ? out : mx::astype(out, mx::float32, stream);
            const Array err = mx::max(mx::abs(out_f32 - Array(expected, mx::float32)), stream);
            mx::eval(err);
            const float tol = (tc.dt == mx::bfloat16 || tc.dt == mx::float16)
                ? std::max(1.0f, std::fabs(expected) * 1e-2f)
                : std::max(1e-3f, std::fabs(expected) * 1e-6f);
            if (!(err.item<float>() <= tol)) {
                return false;
            }
        }
        return true;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "vesperforge: W8A8 NAX probe failed, using SIMD path: %s\n",
                     error.what());
        return false;
    }
}

Array apply_lora_bypasses(const Array& base_out, const Array& x_orig,
                          std::span<const LoraBypass> loras, mx::Dtype out_dtype) {
    if (loras.empty()) {
        return base_out.dtype() == out_dtype ? base_out : mx::astype(base_out, out_dtype);
    }
    Array acc = base_out.dtype() == mx::float32 ? base_out : mx::astype(base_out, mx::float32);
    const Array x32 = x_orig.dtype() == mx::float32 ? x_orig : mx::astype(x_orig, mx::float32);
    for (const auto& l : loras) {
        const Array down32 = l.down.dtype() == mx::float32 ? l.down : mx::astype(l.down, mx::float32);
        const Array up32 = l.up.dtype() == mx::float32 ? l.up : mx::astype(l.up, mx::float32);
        const Array mid = mx::matmul(x32, mx::transpose(down32));
        acc = acc + Array(l.coeff, mx::float32) * mx::matmul(mid, mx::transpose(up32));
    }
    return acc.dtype() == out_dtype ? acc : mx::astype(acc, out_dtype);
}

std::string find_fp8_scale_key(const Weights& w, const std::string& prefix) {
    const std::string sk = prefix + ".weight_scale";
    const std::string sik = prefix + ".weight_scale_inv";
    const bool has_s = w.has(sk);
    const bool has_si = w.has(sik);
    if (has_s && has_si) {
        throw std::runtime_error("Ambiguous FP8 scale tensors (.weight_scale and .weight_scale_inv) for " + prefix);
    }
    if (has_s) return sk;
    if (has_si) return sik;
    return {};
}

void validate_fp8_comfy_quant_if_present(const Weights& w, const std::string& prefix) {
    const std::string cq_key = prefix + ".comfy_quant";
    if (!w.has(cq_key)) {
        return;
    }
    const auto& cq = w.get(cq_key);
    if (cq.dtype() != mx::uint8 || cq.ndim() != 1 || cq.size() == 0) {
        throw std::runtime_error("Invalid FP8 .comfy_quant tensor dtype/shape for " + prefix);
    }
    Array host_owner(0);
    std::string_view sv;
    if (cq.flags().row_contiguous && cq.is_available()) {
        sv = std::string_view(reinterpret_cast<const char*>(cq.data<uint8_t>()), cq.size());
    } else {
        host_owner = mx::contiguous(cq);
        mx::eval(host_owner);
        sv = std::string_view(reinterpret_cast<const char*>(host_owner.data<uint8_t>()), host_owner.size());
    }

    size_t pos = 0;
    skip_ws(sv, pos);
    if (pos >= sv.size() || sv[pos] != '{') {
        throw std::runtime_error("Malformed FP8 .comfy_quant JSON for " + prefix + ": " + std::string(sv));
    }
    ++pos;
    skip_ws(sv, pos);

    bool seen_format = false;
    bool seen_convrot = false;
    bool seen_per_row = false;
    bool seen_groupsize = false;
    std::string format_val;
    bool convrot_val = false;
    bool per_row_val = false;
    int groupsize_val = 0;

    bool first = true;
    while (pos < sv.size()) {
        skip_ws(sv, pos);
        if (pos < sv.size() && sv[pos] == '}') {
            ++pos;
            break;
        }
        if (!first) {
            if (pos >= sv.size() || sv[pos] != ',') {
                throw std::runtime_error("Malformed FP8 .comfy_quant JSON for " + prefix + ": " + std::string(sv));
            }
            ++pos;
        }
        first = false;

        std::string key;
        if (!parse_json_string(sv, pos, key)) {
            throw std::runtime_error("Malformed FP8 .comfy_quant key for " + prefix + ": " + std::string(sv));
        }
        skip_ws(sv, pos);
        if (pos >= sv.size() || sv[pos] != ':') {
            throw std::runtime_error("Malformed FP8 .comfy_quant colon for " + prefix + ": " + std::string(sv));
        }
        ++pos;

        if (key == "format") {
            if (seen_format || !parse_json_string(sv, pos, format_val)) {
                throw std::runtime_error("Invalid FP8 .comfy_quant format for " + prefix);
            }
            seen_format = true;
        } else if (key == "convrot") {
            if (seen_convrot || !parse_json_bool(sv, pos, convrot_val)) {
                throw std::runtime_error("Invalid FP8 .comfy_quant convrot for " + prefix);
            }
            seen_convrot = true;
        } else if (key == "per_row") {
            if (seen_per_row || !parse_json_bool(sv, pos, per_row_val)) {
                throw std::runtime_error("Invalid FP8 .comfy_quant per_row for " + prefix);
            }
            seen_per_row = true;
        } else if (key == "group_size") {
            if (seen_groupsize || !parse_json_int(sv, pos, groupsize_val)) {
                throw std::runtime_error("Invalid FP8 .comfy_quant group_size for " + prefix);
            }
            seen_groupsize = true;
        } else {
            throw std::runtime_error("Unsupported FP8 .comfy_quant key '" + key + "' for " + prefix);
        }
    }

    skip_ws(sv, pos);
    if (pos != sv.size()) {
        throw std::runtime_error("Trailing content in FP8 .comfy_quant JSON for " + prefix);
    }
    (void)per_row_val;
    if (!seen_format || (format_val != "float8_e4m3fn" && format_val != "fp8_e4m3fn") ||
        (seen_convrot && convrot_val) || (seen_groupsize && groupsize_val != 128)) {
        throw std::runtime_error("Unsupported FP8 .comfy_quant spec for " + prefix + ": " + std::string(sv));
    }
}

Array normalize_fp8_block128_scale(const Array& raw_scale, int out_features, int in_features,
                                   const std::string& key_ctx) {
    const int n_blocks = (out_features + 127) / 128;
    const int k_blocks = (in_features + 127) / 128;
    const auto dt = raw_scale.dtype();
    if (dt != mx::float32 && dt != mx::float16 && dt != mx::bfloat16) {
        throw std::runtime_error("Unsupported FP8 block-128 scale dtype for " + key_ctx);
    }
    if (raw_scale.ndim() != 2 || raw_scale.shape(0) != n_blocks || raw_scale.shape(1) != k_blocks) {
        throw std::runtime_error("Unsupported FP8 block-128 scale shape for " + key_ctx);
    }
    return dt == mx::float32 ? raw_scale : mx::astype(raw_scale, mx::float32);
}

void ensure_fp8_scale_positive_finite(const Array& scale_f32, const std::string& key_ctx) {
    const Array ok = mx::all(mx::logical_and(mx::isfinite(scale_f32), mx::greater(scale_f32, Array(0.0f, mx::float32))));
    mx::eval(ok);
    if (!ok.item<bool>()) {
        throw std::runtime_error("FP8 weight scale must be finite and strictly positive for " + key_ctx);
    }
}

void ensure_fp8_comfy_quant_valid(const Weights& w, const std::string& prefix) {
    const std::string cq_key = prefix + ".comfy_quant";
    if (!w.has(cq_key)) {
        return;
    }
    const auto& cq = w.get(cq_key);
    const auto it = w.validated_fp8_prefixes.find(prefix);
    if (it != w.validated_fp8_prefixes.end() && it->second == cq.id()) {
        return;
    }
    validate_fp8_comfy_quant_if_present(w, prefix);
}

void validate_fp4_comfy_quant_if_present(const Weights& w, const std::string& prefix, StorageKind kind) {
    const std::string cq_key = prefix + ".comfy_quant";
    if (!w.has(cq_key)) {
        return;
    }
    const auto& cq = w.get(cq_key);
    if (cq.dtype() != mx::uint8 || cq.ndim() != 1 || cq.size() == 0) {
        throw std::runtime_error("Invalid FP4 .comfy_quant tensor dtype/shape for " + prefix);
    }
    Array host_owner(0);
    std::string_view sv;
    if (cq.flags().row_contiguous && cq.is_available()) {
        sv = std::string_view(reinterpret_cast<const char*>(cq.data<uint8_t>()), cq.size());
    } else {
        host_owner = mx::contiguous(cq);
        mx::eval(host_owner);
        sv = std::string_view(reinterpret_cast<const char*>(host_owner.data<uint8_t>()), host_owner.size());
    }

    size_t pos = 0;
    skip_ws(sv, pos);
    if (pos >= sv.size() || sv[pos] != '{') {
        throw std::runtime_error("Malformed FP4 .comfy_quant JSON for " + prefix + ": " + std::string(sv));
    }
    ++pos;
    skip_ws(sv, pos);

    bool seen_format = false;
    bool seen_groupsize = false;
    bool seen_full_prec = false;
    std::string format_val;
    int groupsize_val = 0;
    bool full_prec_val = false;

    bool first = true;
    while (pos < sv.size()) {
        skip_ws(sv, pos);
        if (pos < sv.size() && sv[pos] == '}') {
            ++pos;
            break;
        }
        if (!first) {
            if (pos >= sv.size() || sv[pos] != ',') {
                throw std::runtime_error("Malformed FP4 .comfy_quant JSON for " + prefix + ": " + std::string(sv));
            }
            ++pos;
        }
        first = false;

        std::string key;
        if (!parse_json_string(sv, pos, key)) {
            throw std::runtime_error("Malformed FP4 .comfy_quant key for " + prefix + ": " + std::string(sv));
        }
        skip_ws(sv, pos);
        if (pos >= sv.size() || sv[pos] != ':') {
            throw std::runtime_error("Malformed FP4 .comfy_quant colon for " + prefix + ": " + std::string(sv));
        }
        ++pos;

        if (key == "format") {
            if (seen_format || !parse_json_string(sv, pos, format_val)) {
                throw std::runtime_error("Invalid FP4 .comfy_quant format for " + prefix);
            }
            seen_format = true;
        } else if (key == "group_size") {
            if (seen_groupsize || !parse_json_int(sv, pos, groupsize_val)) {
                throw std::runtime_error("Invalid FP4 .comfy_quant group_size for " + prefix);
            }
            seen_groupsize = true;
        } else if (key == "full_precision_matrix_mult") {
            if (seen_full_prec || !parse_json_bool(sv, pos, full_prec_val)) {
                throw std::runtime_error("Invalid FP4 .comfy_quant full_precision_matrix_mult for " + prefix);
            }
            seen_full_prec = true;
        } else {
            throw std::runtime_error("Unsupported FP4 .comfy_quant key '" + key + "' for " + prefix);
        }
    }

    skip_ws(sv, pos);
    if (pos != sv.size()) {
        throw std::runtime_error("Trailing content in FP4 .comfy_quant JSON for " + prefix);
    }
    if (kind == StorageKind::Mxfp4) {
        if (!seen_format || format_val != "mxfp4" || (seen_groupsize && groupsize_val != 32) || seen_full_prec) {
            throw std::runtime_error("Unsupported MXFP4 .comfy_quant spec for " + prefix + ": " + std::string(sv));
        }
    } else if (kind == StorageKind::Nvfp4) {
        if (!seen_format || format_val != "nvfp4" || (seen_groupsize && groupsize_val != 16)) {
            throw std::runtime_error("Unsupported NVFP4 .comfy_quant spec for " + prefix + ": " + std::string(sv));
        }
    } else {
        throw std::runtime_error("Unexpected FP4 storage kind for " + prefix);
    }
}

void ensure_fp4_comfy_quant_valid(const Weights& w, const std::string& prefix, StorageKind kind) {
    if (kind == StorageKind::Mxfp4 && w.has(prefix + ".pre_quant_scale")) {
        throw std::runtime_error("Unsupported pre_quant_scale on MXFP4 layer " + prefix);
    }
    const std::string cq_key = prefix + ".comfy_quant";
    if (!w.has(cq_key)) {
        return;
    }
    const auto& cq = w.get(cq_key);
    const auto it = w.validated_fp4_prefixes.find(prefix);
    if (it != w.validated_fp4_prefixes.end() && it->second == cq.id()) {
        return;
    }
    validate_fp4_comfy_quant_if_present(w, prefix, kind);
}

float scale_by_inv_e8m0_host(float v, uint8_t exp_u8) noexcept {
    if (exp_u8 == 254u) {
        const uint32_t min_norm_bits = 1u << 23;
        float min_norm = 0.0f;
        std::memcpy(&min_norm, &min_norm_bits, sizeof(min_norm));
        return (v * 0.5f) * min_norm;
    }
    const uint32_t inv_bits = static_cast<uint32_t>(254u - exp_u8) << 23;
    float inv_scale = 0.0f;
    std::memcpy(&inv_scale, &inv_bits, sizeof(inv_scale));
    return v * inv_scale;
}

void ensure_mxfp4_scale_valid(const Array& w_scale_u8, const std::string& key_ctx) {
    const Array ok = mx::all(mx::not_equal(w_scale_u8, Array(uint8_t(0xFFu), mx::uint8)));
    mx::eval(ok);
    if (!ok.item<bool>()) {
        throw std::runtime_error("MXFP4 E8M0 weight_scale must be finite and positive (not 0xFF) for " + key_ctx);
    }
}

void ensure_nvfp4_scale_valid(const Array& w_scale_u8, const std::string& key_ctx) {
    const Array ok = mx::all(mx::less_equal(w_scale_u8, Array(uint8_t(0x7Eu), mx::uint8)));
    mx::eval(ok);
    if (!ok.item<bool>()) {
        throw std::runtime_error("NVFP4 E4M3 weight_scale must be in 0x00..0x7E (non-negative finite) for " + key_ctx);
    }
}

float parse_nvfp4_scale2(const Array& s2, const std::string& key_ctx) {
    if (s2.dtype() != mx::float32 || (s2.ndim() != 0 && !(s2.ndim() == 1 && s2.shape(0) == 1))) {
        throw std::runtime_error("NVFP4 weight_scale_2 must be a float32 scalar for " + key_ctx);
    }
    Array eval_s2 = s2;
    if (!eval_s2.is_available()) {
        mx::eval(eval_s2);
    }
    const float val = eval_s2.item<float>();
    if (!std::isfinite(val) || !(val > 0.0f)) {
        throw std::runtime_error("NVFP4 weight_scale_2 must be finite and strictly positive for " + key_ctx);
    }
    return val;
}

void ensure_nvfp4_pre_quant_scale_valid(const Array& pqs, int k, const std::string& key_ctx) {
    const auto dt = pqs.dtype();
    if (dt != mx::bfloat16 && dt != mx::float16 && dt != mx::float32) {
        throw std::runtime_error("NVFP4 pre_quant_scale must be bfloat16, float16, or float32 for " + key_ctx);
    }
    if (pqs.ndim() != 1 || pqs.shape(0) != k) {
        throw std::runtime_error("NVFP4 pre_quant_scale must have 1D shape [K] for " + key_ctx);
    }
    const Array ok = mx::all(mx::isfinite(pqs));
    mx::eval(ok);
    if (!ok.item<bool>()) {
        throw std::runtime_error("NVFP4 pre_quant_scale must be finite for " + key_ctx);
    }
}

bool is_embed_tokens_prefix(std::string_view prefix) {
    return prefix == "embed_tokens" || prefix.ends_with(".embed_tokens");
}

// Parses an int8 .comfy_quant UTF-8 uint8 tensor. Returns true when convrot
// (H_256) is enabled, or false for plain non-rotated int8_tensorwise when
// allow_plain_tensorwise is true. Throws std::runtime_error otherwise.
bool parse_int8_comfy_quant_kind_impl(const Array& comfy_quant_u8, const std::string& key_ctx,
                                      bool allow_plain_tensorwise) {
    if (comfy_quant_u8.dtype() != mx::uint8 || comfy_quant_u8.ndim() != 1 ||
        comfy_quant_u8.size() == 0) {
        throw std::runtime_error("Invalid .comfy_quant tensor dtype/shape for " + key_ctx);
    }
    Array host_owner(0);
    std::string_view sv;
    if (comfy_quant_u8.flags().row_contiguous && comfy_quant_u8.is_available()) {
        sv = std::string_view(
            reinterpret_cast<const char*>(comfy_quant_u8.data<uint8_t>()),
            comfy_quant_u8.size());
    } else {
        host_owner = mx::contiguous(comfy_quant_u8);
        mx::eval(host_owner);
        sv = std::string_view(
            reinterpret_cast<const char*>(host_owner.data<uint8_t>()),
            host_owner.size());
    }

    size_t pos = 0;
    skip_ws(sv, pos);
    if (pos >= sv.size() || sv[pos] != '{') {
        throw std::runtime_error("Malformed .comfy_quant JSON for " + key_ctx + ": " + std::string(sv));
    }
    ++pos;
    skip_ws(sv, pos);

    bool seen_format = false;
    bool seen_convrot = false;
    bool seen_groupsize = false;
    bool seen_per_row = false;
    std::string format_val;
    bool convrot_val = false;
    int groupsize_val = 0;
    bool per_row_val = true;

    bool closed = false;
    bool first = true;
    while (pos < sv.size()) {
        skip_ws(sv, pos);
        if (pos < sv.size() && sv[pos] == '}') {
            ++pos;
            closed = true;
            break;
        }
        if (!first) {
            if (pos >= sv.size() || sv[pos] != ',') {
                throw std::runtime_error("Malformed .comfy_quant JSON for " + key_ctx + ": " + std::string(sv));
            }
            ++pos;
        }
        first = false;

        std::string key;
        if (!parse_json_string(sv, pos, key)) {
            throw std::runtime_error("Malformed .comfy_quant key for " + key_ctx + ": " + std::string(sv));
        }
        skip_ws(sv, pos);
        if (pos >= sv.size() || sv[pos] != ':') {
            throw std::runtime_error("Malformed .comfy_quant colon for " + key_ctx + ": " + std::string(sv));
        }
        ++pos;

        if (key == "format") {
            if (seen_format || !parse_json_string(sv, pos, format_val)) {
                throw std::runtime_error("Invalid .comfy_quant format for " + key_ctx + ": " + std::string(sv));
            }
            seen_format = true;
        } else if (key == "convrot") {
            if (seen_convrot || !parse_json_bool(sv, pos, convrot_val)) {
                throw std::runtime_error("Invalid .comfy_quant convrot for " + key_ctx + ": " + std::string(sv));
            }
            seen_convrot = true;
        } else if (key == "convrot_groupsize") {
            if (seen_groupsize || !parse_json_int(sv, pos, groupsize_val)) {
                throw std::runtime_error("Invalid .comfy_quant convrot_groupsize for " + key_ctx + ": " + std::string(sv));
            }
            seen_groupsize = true;
        } else if (key == "per_row") {
            if (seen_per_row || !parse_json_bool(sv, pos, per_row_val)) {
                throw std::runtime_error("Invalid .comfy_quant per_row for " + key_ctx + ": " + std::string(sv));
            }
            seen_per_row = true;
        } else {
            throw std::runtime_error("Unsupported .comfy_quant key '" + key + "' for " + key_ctx);
        }
    }

    if (!closed) {
        throw std::runtime_error("Unterminated .comfy_quant JSON for " + key_ctx + ": " + std::string(sv));
    }

    skip_ws(sv, pos);
    if (pos != sv.size()) {
        throw std::runtime_error("Trailing content in .comfy_quant JSON for " + key_ctx + ": " + std::string(sv));
    }
    if (!seen_format || format_val != "int8_tensorwise") {
        throw std::runtime_error("Unsupported .comfy_quant spec for " + key_ctx + ": " + std::string(sv));
    }
    if (seen_convrot && convrot_val) {
        if (!seen_groupsize || groupsize_val != 256 || (seen_per_row && !per_row_val)) {
            throw std::runtime_error("Unsupported .comfy_quant spec for " + key_ctx + ": " + std::string(sv));
        }
        return true;
    }
    if (!allow_plain_tensorwise || seen_groupsize) {
        throw std::runtime_error("Unsupported .comfy_quant spec for " + key_ctx + ": " + std::string(sv));
    }
    return false;
}

Array linear_nvfp4_high_prec(const Array& x, const Weights& w,
                             const std::string& prefix,
                             std::span<const LoraBypass> loras) {
    ensure_fp4_comfy_quant_valid(w, prefix, StorageKind::Nvfp4);
    const auto& w_u8 = w.get(prefix + ".weight");
    const int n = w_u8.shape(0);
    const int k_bytes = w_u8.shape(1);
    if (n <= 0 || k_bytes <= 0 || (k_bytes % 8) != 0) {
        throw std::runtime_error("linear_nvfp4 invalid weight shape for " + prefix);
    }
    const int k = k_bytes * 2;
    const int k_blocks = k / 16;
    if (x.ndim() < 1 || x.shape(-1) != k) {
        throw std::runtime_error("linear_nvfp4 input shape mismatch for " + prefix);
    }
    Array x_in = x;
    const std::string pqs_key = prefix + ".pre_quant_scale";
    if (w.has(pqs_key)) {
        const auto& pqs = w.get(pqs_key);
        const auto pqs_it = w.validated_nvfp4_pre_quant_scales.find(prefix);
        const bool pqs_valid =
            (pqs_it != w.validated_nvfp4_pre_quant_scales.end() && pqs_it->second == pqs.id());
        if (!pqs_valid) {
            ensure_nvfp4_pre_quant_scale_valid(pqs, k, prefix);
        }
        x_in = x_in * (pqs.dtype() == x_in.dtype() ? pqs : mx::astype(pqs, x_in.dtype()));
    }
    const size_t rows_sz = x.size() / static_cast<size_t>(k);
    if (rows_sz > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
        static_cast<int64_t>(rows_sz) * k > std::numeric_limits<int32_t>::max() ||
        static_cast<int64_t>(n) * k > std::numeric_limits<int32_t>::max() ||
        static_cast<int64_t>(rows_sz) * n > std::numeric_limits<int32_t>::max()) {
        throw std::runtime_error("linear_nvfp4 matrix element count exceeds INT32_MAX for " + prefix);
    }
    const int rows = static_cast<int>(rows_sz);
    mx::Shape out_shape = x.shape();
    out_shape.back() = n;
    if (rows == 0) {
        return mx::zeros(out_shape, x.dtype());
    }

    const auto& raw_ws = w.get(prefix + ".weight_scale");
    const auto uit = w.unswizzled_nvfp4_scales.find(prefix);
    const bool already_unswizzled =
        (uit != w.unswizzled_nvfp4_scales.end() && uit->second == raw_ws.id());
    const Array ws_u8 = already_unswizzled ? raw_ws : from_blocked_nvfp4_scale(raw_ws, n, k_blocks);

    const auto sit = w.validated_fp4_scales.find(prefix);
    const bool scale_already_valid =
        already_unswizzled && (sit != w.validated_fp4_scales.end() && sit->second == ws_u8.id());
    if (!scale_already_valid) {
        ensure_nvfp4_scale_valid(ws_u8, prefix);
    }

    const auto& raw_s2 = w.get(prefix + ".weight_scale_2");
    float s2_val = 0.0f;
    const auto s2it = w.validated_nvfp4_scale2.find(prefix);
    if (s2it != w.validated_nvfp4_scale2.end() && s2it->second.first == raw_s2.id()) {
        s2_val = s2it->second.second;
    } else {
        s2_val = parse_nvfp4_scale2(raw_s2, prefix);
    }

    const auto swit = w.swapped_nvfp4_weights.find(prefix);
    const bool already_swapped =
        (swit != w.swapped_nvfp4_weights.end() && swit->second == w_u8.id());
    const Array w_lo = already_swapped ? w_u8 : swap_nvfp4_nibbles(w_u8);

    std::optional<Array> bias;
    if (w.has(prefix + ".bias")) {
        const auto& b = w.get(prefix + ".bias");
        if (b.ndim() != 1 || b.shape(0) != n) {
            throw std::runtime_error("linear_nvfp4 bias shape mismatch for " + prefix);
        }
        bias = b;
    }

    Array y(0.0f);
    if (mx::default_device() == mx::Device::gpu && !fp4_ref_enabled() && (k % 32) == 0) {
        Array x_2d = mx::reshape(x_in, {rows, k});
        if (x_2d.dtype() == mx::float16) {
            x_2d = mx::astype(x_2d, mx::bfloat16);
        }
        const Array w_c = w_lo.flags().row_contiguous ? w_lo : mx::contiguous(w_lo);
        const Array ws_c = ws_u8.flags().row_contiguous ? ws_u8 : mx::contiguous(ws_u8);
        const Array w_u32 = mx::view(w_c, mx::uint32);
        y = mx::quantized_matmul(x_2d, w_u32, ws_c, std::nullopt, true, 16, 4, "nvfp4");
        y = (y.dtype() == mx::float32 ? y : mx::astype(y, mx::float32)) * Array(s2_val, mx::float32);
    } else {
        const Array x_2d = mx::reshape(x_in.dtype() == mx::float32 ? x_in : mx::astype(x_in, mx::float32), {rows, k});
        const Array w_f32 = decode_fp4_e2m1fn_array(w_lo);
        const Array ws_f32 = decode_fp8_e4m3fn_array(ws_u8);
        const Array w_deq = mx::reshape(
            mx::reshape(w_f32, {n, k_blocks, 16}) * mx::expand_dims(ws_f32, -1), {n, k}) *
            Array(s2_val, mx::float32);
        y = mx::matmul(x_2d, mx::transpose(w_deq));
    }
    if (bias.has_value()) {
        const Array b32 = bias->dtype() == mx::float32 ? *bias : mx::astype(*bias, mx::float32);
        y = (y.dtype() == mx::float32 ? y : mx::astype(y, mx::float32)) + b32;
    }
    y = mx::reshape(y, out_shape);
    y = apply_lora_bypasses(y, x, loras, x.dtype());
    return y.dtype() == x.dtype() ? y : mx::astype(y, x.dtype());
}

Array linear_mxfp4_high_prec(const Array& x, const Weights& w,
                             const std::string& prefix,
                             std::span<const LoraBypass> loras) {
    ensure_fp4_comfy_quant_valid(w, prefix, StorageKind::Mxfp4);
    const auto& w_u8 = w.get(prefix + ".weight");
    const int n = w_u8.shape(0);
    const int k_bytes = w_u8.shape(1);
    const int k = k_bytes * 2;
    if (x.ndim() < 1 || x.shape(-1) != k) {
        throw std::runtime_error("linear_mxfp4 input shape mismatch for " + prefix);
    }
    const size_t rows_sz = x.size() / static_cast<size_t>(k);
    if (rows_sz > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
        static_cast<int64_t>(rows_sz) * k > std::numeric_limits<int32_t>::max() ||
        static_cast<int64_t>(n) * k > std::numeric_limits<int32_t>::max() ||
        static_cast<int64_t>(rows_sz) * n > std::numeric_limits<int32_t>::max()) {
        throw std::runtime_error("linear_mxfp4 matrix element count exceeds INT32_MAX for " + prefix);
    }
    const int rows = static_cast<int>(rows_sz);
    mx::Shape out_shape = x.shape();
    out_shape.back() = n;
    if (rows == 0) {
        return mx::zeros(out_shape, x.dtype());
    }

    const auto& ws_u8 = w.get(prefix + ".weight_scale");
    const auto sit = w.validated_fp4_scales.find(prefix);
    const bool scale_already_valid =
        (sit != w.validated_fp4_scales.end() && sit->second == ws_u8.id());
    if (!scale_already_valid) {
        ensure_mxfp4_scale_valid(ws_u8, prefix);
    }

    std::optional<Array> bias;
    if (w.has(prefix + ".bias")) {
        const auto& b = w.get(prefix + ".bias");
        if (b.ndim() != 1 || b.shape(0) != n) {
            throw std::runtime_error("linear_mxfp4 bias shape mismatch for " + prefix);
        }
        bias = b;
    }

    Array y(0.0f);
    if (mx::default_device() == mx::Device::gpu && !fp4_ref_enabled()) {
        Array x_2d = mx::reshape(x, {rows, k});
        if (x_2d.dtype() == mx::float16) {
            x_2d = mx::astype(x_2d, mx::bfloat16);
        }
        const Array w_c = w_u8.flags().row_contiguous ? w_u8 : mx::contiguous(w_u8);
        const Array ws_c = ws_u8.flags().row_contiguous ? ws_u8 : mx::contiguous(ws_u8);
        const Array w_u32 = mx::view(w_c, mx::uint32);
        y = mx::quantized_matmul(x_2d, w_u32, ws_c, std::nullopt, true, 32, 4, "mxfp4");
        if (bias.has_value() || !loras.empty()) {
            if (y.dtype() != mx::float32) {
                y = mx::astype(y, mx::float32);
            }
        }
    } else {
        const Array x_2d = mx::reshape(x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32), {rows, k});
        const Array w_f32 = decode_fp4_e2m1fn_array(w_u8);
        const Array ws_f32 = decode_e8m0_array(ws_u8);
        const Array w_deq = mx::reshape(
            mx::reshape(w_f32, {n, k / 32, 32}) * mx::expand_dims(ws_f32, -1), {n, k});
        y = mx::matmul(x_2d, mx::transpose(w_deq));
    }
    if (bias.has_value()) {
        const Array b32 = bias->dtype() == mx::float32 ? *bias : mx::astype(*bias, mx::float32);
        y = (y.dtype() == mx::float32 ? y : mx::astype(y, mx::float32)) + b32;
    }
    y = mx::reshape(y, out_shape);
    y = apply_lora_bypasses(y, x, loras, x.dtype());
    return y.dtype() == x.dtype() ? y : mx::astype(y, x.dtype());
}

Array linear_fp8_dequant_act_high_prec(const Array& x, const Weights& w,
                                       const std::string& prefix, StorageKind kind,
                                       std::span<const LoraBypass> loras) {
    ensure_fp8_comfy_quant_valid(w, prefix);
    const auto& w_u8 = w.get(prefix + ".weight");
    const int n = w_u8.shape(0);
    const int k = w_u8.shape(1);
    if (x.ndim() < 1 || x.shape(-1) != k) {
        throw std::runtime_error("linear_fp8 input shape mismatch for " + prefix);
    }
    const size_t rows_sz = x.size() / static_cast<size_t>(k);
    if (rows_sz > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
        static_cast<int64_t>(rows_sz) * k > std::numeric_limits<int32_t>::max() ||
        static_cast<int64_t>(n) * k > std::numeric_limits<int32_t>::max() ||
        static_cast<int64_t>(rows_sz) * n > std::numeric_limits<int32_t>::max()) {
        throw std::runtime_error("linear_fp8 matrix element count exceeds INT32_MAX for " + prefix);
    }
    const int rows = static_cast<int>(rows_sz);
    mx::Shape out_shape = x.shape();
    out_shape.back() = n;
    if (rows == 0) {
        return mx::zeros(out_shape, x.dtype());
    }

    const std::string skey = find_fp8_scale_key(w, prefix);
    const auto& raw_w_scale = w.get(skey);
    const auto sit = w.validated_fp8_scales.find(prefix);
    const bool scale_already_valid = (sit != w.validated_fp8_scales.end() && sit->second.first == raw_w_scale.id());

    std::optional<Array> bias;
    if (w.has(prefix + ".bias")) {
        const auto& b = w.get(prefix + ".bias");
        if (b.ndim() != 1 || b.shape(0) != n) {
            throw std::runtime_error("linear_fp8 bias shape mismatch for " + prefix);
        }
        bias = b;
    }

    const Array x_2d = mx::reshape(x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32), {rows, k});
    Array y(0.0f);
    if (kind == StorageKind::Fp8Block128) {
        const int n_blocks = (n + 127) / 128;
        const int k_blocks = (k + 127) / 128;
        const Array ws_2d = (raw_w_scale.dtype() == mx::float32 && raw_w_scale.ndim() == 2 &&
                             raw_w_scale.shape(0) == n_blocks && raw_w_scale.shape(1) == k_blocks)
                                ? raw_w_scale
                                : normalize_fp8_block128_scale(raw_w_scale, n, k, prefix);
        if (!scale_already_valid) {
            ensure_fp8_scale_positive_finite(ws_2d, prefix);
        }
        const Array row_idx = mx::floor_divide(mx::arange(0, n, mx::int32), Array(128, mx::int32));
        const Array ws_rows = mx::take(ws_2d, row_idx, 0);
        Array acc = mx::zeros({rows, n}, mx::float32);
        for (int kb = 0; kb < k_blocks; ++kb) {
            const int k0 = kb * 128;
            const int k1 = std::min(k0 + 128, k);
            const Array x_blk = mx::slice(x_2d, {0, k0}, {rows, k1});
            const Array w_blk = decode_fp8_e4m3fn_array(mx::slice(w_u8, {0, k0}, {n, k1}));
            const Array dot_blk = mx::matmul(x_blk, mx::transpose(w_blk));
            const Array ws_row = mx::transpose(mx::slice(ws_rows, {0, kb}, {n, kb + 1}));
            acc = acc + dot_blk * ws_row;
        }
        y = acc;
    } else {
        const Array ws_1d = (raw_w_scale.dtype() == mx::float32 && raw_w_scale.ndim() == 1 &&
                             raw_w_scale.shape(0) == n)
                                ? raw_w_scale
                                : normalize_weight_scale(raw_w_scale, n, prefix);
        if (!scale_already_valid) {
            ensure_fp8_scale_positive_finite(ws_1d, prefix);
        }
        const Array w_f32 = decode_fp8_e4m3fn_array(w_u8);
        y = mx::matmul(x_2d, mx::transpose(w_f32)) * ws_1d;
    }

    if (bias.has_value()) {
        const Array b32 = bias->dtype() == mx::float32 ? *bias : mx::astype(*bias, mx::float32);
        y = y + b32;
    }
    y = mx::reshape(y, out_shape);
    y = apply_lora_bypasses(y, x, loras, x.dtype());
    return y.dtype() == x.dtype() ? y : mx::astype(y, x.dtype());
}

} // namespace

bool w8a8_nax_available(mx::Device device) {
    if (device != mx::Device::gpu || !mx::metal::is_nax_available()) {
        return false;
    }
    static std::mutex mutex;
    static std::map<mx::Device, bool> cache;
    std::lock_guard lock(mutex);
    auto [it, inserted] = cache.try_emplace(device, false);
    if (inserted) {
        it->second = probe_w8a8_nax(device);
    }
    return it->second;
}

bool parse_int8_comfy_quant_kind(const Array& comfy_quant_u8, const std::string& key_ctx,
                                 bool allow_plain_tensorwise) {
    return parse_int8_comfy_quant_kind_impl(comfy_quant_u8, key_ctx, allow_plain_tensorwise);
}

ConvRotSpec parse_comfy_quant(const Array& comfy_quant_u8, const std::string& key_ctx) {
    (void)parse_int8_comfy_quant_kind(comfy_quant_u8, key_ctx, false);
    return ConvRotSpec{256};
}

Array normalize_weight_scale(const Array& raw_scale, int out_features, const std::string& key_ctx) {
    if (out_features <= 0) {
        throw std::runtime_error("Invalid out_features for .weight_scale in " + key_ctx);
    }
    const auto dt = raw_scale.dtype();
    if (dt != mx::float32 && dt != mx::float16 && dt != mx::bfloat16) {
        throw std::runtime_error("Unsupported .weight_scale dtype for " + key_ctx);
    }
    const Array f32 = dt == mx::float32 ? raw_scale : mx::astype(raw_scale, mx::float32);
    if (f32.ndim() == 0) {
        return mx::broadcast_to(mx::reshape(f32, {1}), {out_features});
    }
    if (f32.ndim() == 1 && f32.shape(0) == 1) {
        return mx::broadcast_to(f32, {out_features});
    }
    if (f32.ndim() == 1 && f32.shape(0) == out_features) {
        return f32;
    }
    if (f32.ndim() == 2 && f32.shape(0) == out_features && f32.shape(1) == 1) {
        return mx::reshape(f32, {out_features});
    }
    throw std::runtime_error("Unsupported .weight_scale shape for " + key_ctx);
}

bool is_int8_convrot_layer(const Weights& w, const std::string& prefix) {
    const std::string wkey = prefix + ".weight";
    const std::string cq_key = prefix + ".comfy_quant";
    if (!w.has(wkey) || w.get(wkey).dtype() != mx::int8 || !w.has(cq_key)) {
        return false;
    }
    if (is_embed_tokens_prefix(prefix)) {
        const auto& cq = w.get(cq_key);
        if (auto it = w.validated_convrot_prefixes.find(prefix);
            it != w.validated_convrot_prefixes.end() && it->second == cq.id()) {
            return true;
        }
        if (auto it = w.validated_int8_tensorwise_embeds.find(prefix);
            it != w.validated_int8_tensorwise_embeds.end() && it->second == cq.id()) {
            return false;
        }
        return parse_int8_comfy_quant_kind(cq, prefix, true);
    }
    return true;
}

bool is_int8_tensorwise_embed(const Weights& w, const std::string& prefix) {
    if (!is_embed_tokens_prefix(prefix)) {
        return false;
    }
    const std::string wkey = prefix + ".weight";
    const std::string cq_key = prefix + ".comfy_quant";
    if (!w.has(wkey) || w.get(wkey).dtype() != mx::int8 || !w.has(cq_key)) {
        return false;
    }
    const auto& cq = w.get(cq_key);
    if (auto it = w.validated_int8_tensorwise_embeds.find(prefix);
        it != w.validated_int8_tensorwise_embeds.end() && it->second == cq.id()) {
        return true;
    }
    if (auto it = w.validated_convrot_prefixes.find(prefix);
        it != w.validated_convrot_prefixes.end() && it->second == cq.id()) {
        return false;
    }
    return !parse_int8_comfy_quant_kind(cq, prefix, true);
}

StorageKind classify_layer(const Weights& w, const std::string& prefix) {
    if (is_int8_convrot_layer(w, prefix)) {
        return StorageKind::Int8ConvRot;
    }
    const std::string wkey = prefix + ".weight";
    if (!w.has(wkey)) {
        return StorageKind::Dense;
    }
    const auto& wt = w.get(wkey);
    if (wt.dtype() != mx::uint8) {
        return StorageKind::Dense;
    }
    if (wt.ndim() != 2 || wt.shape(0) <= 0 || wt.shape(1) <= 0) {
        throw std::runtime_error("Invalid uint8 quantized weight shape for " + prefix);
    }
    const int n = wt.shape(0);
    const int cols = wt.shape(1);

    const std::string s2key = prefix + ".weight_scale_2";
    const std::string skey = find_fp8_scale_key(w, prefix);
    if (w.has(s2key)) {
        if (skey != prefix + ".weight_scale") {
            throw std::runtime_error("NVFP4 layer requires .weight_scale (not .weight_scale_inv) for " + prefix);
        }
        const auto& sc = w.get(skey);
        const auto& s2 = w.get(s2key);
        if (sc.dtype() != mx::uint8 || sc.ndim() != 2) {
            throw std::runtime_error("Unsupported NVFP4 .weight_scale dtype/rank for " + prefix);
        }
        if (s2.dtype() != mx::float32 || (s2.ndim() != 0 && !(s2.ndim() == 1 && s2.shape(0) == 1))) {
            throw std::runtime_error("Unsupported NVFP4 .weight_scale_2 dtype/shape for " + prefix);
        }
        if ((cols % 8) != 0) {
            throw std::runtime_error("NVFP4 packed weight columns must be divisible by 8 (K % 16 == 0) for " + prefix);
        }
        const int k_blocks = cols / 8;
        const auto uit = w.unswizzled_nvfp4_scales.find(prefix);
        if (uit != w.unswizzled_nvfp4_scales.end() && uit->second == sc.id()) {
            if (sc.shape(0) == n && sc.shape(1) == k_blocks) {
                return StorageKind::Nvfp4;
            }
            throw std::runtime_error("Unswizzled NVFP4 .weight_scale shape mismatch for " + prefix);
        }
        const int64_t n_pad = ((static_cast<int64_t>(n) + 127) / 128) * 128;
        const int64_t k_pad = ((static_cast<int64_t>(k_blocks) + 3) / 4) * 4;
        if (n_pad > std::numeric_limits<int>::max() || k_pad > std::numeric_limits<int>::max()) {
            throw std::runtime_error("NVFP4 .weight_scale padded dimensions overflow int for " + prefix);
        }
        if (sc.shape(0) == static_cast<int>(n_pad) && sc.shape(1) == static_cast<int>(k_pad)) {
            return StorageKind::Nvfp4;
        }
        throw std::runtime_error("Unsupported NVFP4 .weight_scale shape for " + prefix);
    }
    if (skey.empty()) {
        throw std::runtime_error("Missing .weight_scale or .weight_scale_inv for quantized uint8 layer " + prefix);
    }
    const auto& sc = w.get(skey);

    if (sc.dtype() == mx::uint8) {
        if (skey != prefix + ".weight_scale") {
            throw std::runtime_error("Unsupported uint8 .weight_scale_inv for " + prefix);
        }
        const auto fit = w.validated_fp4_scales.find(prefix);
        if (fit != w.validated_fp4_scales.end() && fit->second == sc.id()) {
            return StorageKind::Mxfp4;
        }
        if (sc.ndim() == 2 && sc.shape(0) == n && (cols % 16) == 0 && sc.shape(1) == (cols / 16)) {
            return StorageKind::Mxfp4;
        }
        if (sc.ndim() == 2 && sc.shape(0) == n && (cols % 8) == 0 && sc.shape(1) == (cols / 8)) {
            throw std::runtime_error("NVFP4 layer missing .weight_scale_2 for " + prefix);
        }
        if (sc.ndim() == 2 && sc.shape(0) == n && (cols % 32) == 0 && sc.shape(1) == (cols / 32)) {
            throw std::runtime_error("Unsupported MXFP8 layer " + prefix);
        }
        throw std::runtime_error("Unsupported uint8 scale shape for " + prefix);
    }

    const auto sit = w.validated_fp8_scales.find(prefix);
    if (sit != w.validated_fp8_scales.end() && sit->second.first == sc.id()) {
        return static_cast<StorageKind>(sit->second.second);
    }
    const auto sdt = sc.dtype();
    if (sdt != mx::float32 && sdt != mx::bfloat16 && sdt != mx::float16) {
        throw std::runtime_error("Unsupported FP8 scale dtype (expected float32/bfloat16/float16) for " + prefix);
    }
    const int n_blocks = (n + 127) / 128;
    const int k_blocks = (cols + 127) / 128;
    if (sc.ndim() == 0 || (sc.ndim() == 1 && sc.shape(0) == 1)) {
        return StorageKind::Fp8Scaled;
    }
    if (skey == prefix + ".weight_scale_inv" &&
        sc.ndim() == 2 && sc.shape(0) == n_blocks && sc.shape(1) == k_blocks) {
        return StorageKind::Fp8Block128;
    }
    if ((sc.ndim() == 1 && sc.shape(0) == n) || (sc.ndim() == 2 && sc.shape(0) == n && sc.shape(1) == 1)) {
        return StorageKind::Fp8PerRow;
    }
    if (sc.ndim() == 2 && sc.shape(0) == n_blocks && sc.shape(1) == k_blocks) {
        return StorageKind::Fp8Block128;
    }
    throw std::runtime_error("Unsupported FP8 scale shape for " + prefix);
}

bool is_fp8_layer(const Weights& w, const std::string& prefix) {
    const std::string wkey = prefix + ".weight";
    if (!w.has(wkey) || w.get(wkey).dtype() != mx::uint8) {
        return false;
    }
    const StorageKind kind = classify_layer(w, prefix);
    return kind == StorageKind::Fp8Scaled || kind == StorageKind::Fp8PerRow || kind == StorageKind::Fp8Block128;
}

bool is_fp4_layer(const Weights& w, const std::string& prefix) {
    const std::string wkey = prefix + ".weight";
    if (!w.has(wkey) || w.get(wkey).dtype() != mx::uint8) {
        return false;
    }
    const StorageKind kind = classify_layer(w, prefix);
    return kind == StorageKind::Mxfp4 || kind == StorageKind::Nvfp4;
}

int logical_in_features(const Weights& w, const std::string& prefix) {
    const auto& wt = w.get(prefix + ".weight");
    if (wt.ndim() != 2) {
        throw std::runtime_error("Expected 2D weight for " + prefix);
    }
    return is_fp4_layer(w, prefix) ? (wt.shape(1) * 2) : wt.shape(1);
}

int prepare_convrot_weights(Weights& w) {
    w.validated_convrot_prefixes.clear();
    w.validated_int8_tensorwise_embeds.clear();
    std::vector<std::string> prefixes;
    std::vector<Array> cq_batch;
    for (const auto& [key, tensor] : w.tensors) {
        if (key.size() > 12 && key.compare(key.size() - 12, 12, ".comfy_quant") == 0) {
            const std::string prefix = key.substr(0, key.size() - 12);
            if (w.has(prefix + ".weight") && w.get(prefix + ".weight").dtype() == mx::uint8) {
                continue;
            }
            if (!w.has(prefix + ".weight") || w.get(prefix + ".weight").dtype() != mx::int8) {
                throw std::runtime_error("Orphan or non-int8 .comfy_quant tensor for " + prefix);
            }
            const auto& wt = w.get(prefix + ".weight");
            if (wt.ndim() != 2 || wt.shape(0) <= 0 || wt.shape(1) <= 0) {
                throw std::runtime_error("Invalid int8 weight shape for " + prefix);
            }
            if (!w.has(prefix + ".weight_scale")) {
                throw std::runtime_error("Missing .weight_scale for int8 layer " + prefix);
            }
            prefixes.push_back(prefix);
            if (!tensor.flags().row_contiguous || !tensor.is_available()) {
                Array contig = mx::contiguous(tensor);
                cq_batch.push_back(contig);
                w.tensors.insert_or_assign(key, std::move(contig));
            }
        } else if (key.size() > 7 && key.compare(key.size() - 7, 7, ".weight") == 0 &&
                   tensor.dtype() == mx::int8) {
            const std::string prefix = key.substr(0, key.size() - 7);
            if (!w.has(prefix + ".comfy_quant") || !w.has(prefix + ".weight_scale")) {
                throw std::runtime_error("Missing .comfy_quant or .weight_scale for int8 layer " + prefix);
            }
        }
    }
    if (!cq_batch.empty()) {
        mx::eval(cq_batch);
    }
    std::vector<Array> scale_batch;
    scale_batch.reserve(prefixes.size());
    std::vector<std::pair<std::string, Array>> plain_embed_scale_checks;
    for (const auto& prefix : prefixes) {
        const auto& cq = w.get(prefix + ".comfy_quant");
        const bool allow_plain = is_embed_tokens_prefix(prefix);
        const bool is_convrot = parse_int8_comfy_quant_kind(cq, prefix, allow_plain);
        const auto& wt = w.get(prefix + ".weight");
        if (is_convrot) {
            if ((wt.shape(1) % 256) != 0) {
                throw std::runtime_error("Invalid int8_convrot weight shape for " + prefix);
            }
            w.validated_convrot_prefixes.insert_or_assign(prefix, cq.id());
        } else {
            w.validated_int8_tensorwise_embeds.insert_or_assign(prefix, cq.id());
        }
        const int n = wt.shape(0);
        const auto& raw_scale = w.get(prefix + ".weight_scale");
        Array norm(0.0f);
        if (raw_scale.dtype() == mx::float32 && raw_scale.ndim() == 1 && raw_scale.shape(0) == n &&
            raw_scale.flags().row_contiguous && raw_scale.is_available()) {
            norm = raw_scale;
        } else {
            norm = mx::contiguous(normalize_weight_scale(raw_scale, n, prefix));
            scale_batch.push_back(norm);
            w.tensors.insert_or_assign(prefix + ".weight_scale", norm);
        }
        if (!is_convrot) {
            Array valid = mx::all(mx::logical_and(
                mx::isfinite(norm), mx::greater_equal(norm, Array(0.0f, mx::float32))));
            scale_batch.push_back(valid);
            plain_embed_scale_checks.emplace_back(prefix, std::move(valid));
        }
    }
    if (!scale_batch.empty()) {
        mx::eval(scale_batch);
    }
    for (const auto& [prefix, valid] : plain_embed_scale_checks) {
        if (!valid.item<bool>()) {
            w.validated_int8_tensorwise_embeds.erase(prefix);
            throw std::runtime_error("int8_tensorwise embed weight_scale must be finite and non-negative for " + prefix);
        }
    }
    return static_cast<int>(prefixes.size());
}

int prepare_fp8_weights(Weights& w) {
    w.validated_fp8_prefixes.clear();
    w.validated_fp8_scales.clear();
    std::vector<std::pair<std::string, StorageKind>> layers;
    std::vector<Array> cq_batch;
    for (const auto& [key, tensor] : w.tensors) {
        if (key.size() > 7 && key.compare(key.size() - 7, 7, ".weight") == 0 &&
            tensor.dtype() == mx::uint8) {
            const std::string prefix = key.substr(0, key.size() - 7);
            const StorageKind kind = classify_layer(w, prefix);
            if (kind == StorageKind::Mxfp4 || kind == StorageKind::Nvfp4) {
                continue;
            }
            layers.emplace_back(prefix, kind);
            const std::string cq_key = prefix + ".comfy_quant";
            if (w.has(cq_key)) {
                const auto& cq = w.get(cq_key);
                if (!cq.flags().row_contiguous || !cq.is_available()) {
                    Array contig = mx::contiguous(cq);
                    cq_batch.push_back(contig);
                    w.tensors.insert_or_assign(cq_key, std::move(contig));
                }
            }
        }
    }
    if (!cq_batch.empty()) {
        mx::eval(cq_batch);
    }
    std::vector<Array> eval_batch;
    std::vector<std::pair<std::string, Array>> scale_checks;
    scale_checks.reserve(layers.size());
    for (const auto& [prefix, kind] : layers) {
        const std::string cq_key = prefix + ".comfy_quant";
        if (w.has(cq_key)) {
            validate_fp8_comfy_quant_if_present(w, prefix);
            w.validated_fp8_prefixes.insert_or_assign(prefix, w.get(cq_key).id());
        }
        const auto& wt = w.get(prefix + ".weight");
        const int n = wt.shape(0);
        const int k = wt.shape(1);
        const std::string skey = find_fp8_scale_key(w, prefix);
        const auto& raw_scale = w.get(skey);
        Array norm(0.0f);
        if (kind == StorageKind::Fp8Block128) {
            const int nb = (n + 127) / 128;
            const int kb = (k + 127) / 128;
            if (raw_scale.dtype() == mx::float32 && raw_scale.ndim() == 2 &&
                raw_scale.shape(0) == nb && raw_scale.shape(1) == kb &&
                raw_scale.flags().row_contiguous && raw_scale.is_available()) {
                norm = raw_scale;
            } else {
                norm = mx::contiguous(normalize_fp8_block128_scale(raw_scale, n, k, prefix));
                eval_batch.push_back(norm);
                w.tensors.insert_or_assign(skey, norm);
            }
        } else {
            if (raw_scale.dtype() == mx::float32 && raw_scale.ndim() == 1 && raw_scale.shape(0) == n &&
                raw_scale.flags().row_contiguous && raw_scale.is_available()) {
                norm = raw_scale;
            } else {
                norm = mx::contiguous(normalize_weight_scale(raw_scale, n, prefix));
                eval_batch.push_back(norm);
                w.tensors.insert_or_assign(skey, norm);
            }
        }
        Array valid = mx::all(mx::logical_and(mx::isfinite(norm), mx::greater(norm, Array(0.0f, mx::float32))));
        eval_batch.push_back(valid);
        scale_checks.emplace_back(prefix, std::move(valid));
        w.validated_fp8_scales.insert_or_assign(prefix, std::make_pair(norm.id(), static_cast<int>(kind)));
    }
    if (!eval_batch.empty()) {
        mx::eval(eval_batch);
    }
    for (const auto& [prefix, valid] : scale_checks) {
        if (!valid.item<bool>()) {
            w.validated_fp8_scales.erase(prefix);
            throw std::runtime_error("FP8 weight scale must be finite and strictly positive for " + prefix);
        }
    }
    return static_cast<int>(layers.size());
}

int prepare_fp4_weights(Weights& w) {
    w.validated_fp4_prefixes.clear();
    w.validated_fp4_scales.clear();
    w.validated_nvfp4_scale2.clear();
    w.validated_nvfp4_pre_quant_scales.clear();
    std::vector<std::pair<std::string, StorageKind>> layers;
    std::vector<Array> cq_batch;
    for (const auto& [key, tensor] : w.tensors) {
        if (key.size() > 7 && key.compare(key.size() - 7, 7, ".weight") == 0 &&
            tensor.dtype() == mx::uint8) {
            const std::string prefix = key.substr(0, key.size() - 7);
            const StorageKind kind = classify_layer(w, prefix);
            if (kind != StorageKind::Mxfp4 && kind != StorageKind::Nvfp4) {
                continue;
            }
            layers.emplace_back(prefix, kind);
            const std::string cq_key = prefix + ".comfy_quant";
            if (w.has(cq_key)) {
                const auto& cq = w.get(cq_key);
                if (!cq.flags().row_contiguous || !cq.is_available()) {
                    Array contig = mx::contiguous(cq);
                    cq_batch.push_back(contig);
                    w.tensors.insert_or_assign(cq_key, std::move(contig));
                }
            }
        }
    }
    if (!cq_batch.empty()) {
        mx::eval(cq_batch);
    }

    std::vector<Array> eval_batch;
    std::vector<std::tuple<std::string, StorageKind, uintptr_t, Array>> scale_checks;
    std::vector<std::pair<std::string, Array>> scale2_checks;
    std::vector<std::tuple<std::string, uintptr_t, Array>> pqs_checks;
    scale_checks.reserve(layers.size());

    for (const auto& [prefix, kind] : layers) {
        const std::string cq_key = prefix + ".comfy_quant";
        if (w.has(cq_key)) {
            validate_fp4_comfy_quant_if_present(w, prefix, kind);
            w.validated_fp4_prefixes.insert_or_assign(prefix, w.get(cq_key).id());
        }
        const std::string skey = prefix + ".weight_scale";
        const auto& raw_s1 = w.get(skey);
        Array s1 = raw_s1;
        if (kind == StorageKind::Mxfp4) {
            if (w.has(prefix + ".pre_quant_scale")) {
                throw std::runtime_error("Unsupported pre_quant_scale on MXFP4 layer " + prefix);
            }
            if (!s1.flags().row_contiguous || !s1.is_available()) {
                s1 = mx::contiguous(s1);
                eval_batch.push_back(s1);
                w.tensors.insert_or_assign(skey, s1);
            }
            Array ok = mx::all(mx::not_equal(s1, Array(uint8_t(0xFFu), mx::uint8)));
            eval_batch.push_back(ok);
            scale_checks.emplace_back(prefix, kind, s1.id(), std::move(ok));
        } else {
            const auto& wt = w.get(prefix + ".weight");
            const int n = wt.shape(0);
            const int k = wt.shape(1) * 2;
            const int k_blocks = wt.shape(1) / 8;
            const auto uit = w.unswizzled_nvfp4_scales.find(prefix);
            const bool already_unswizzled =
                (uit != w.unswizzled_nvfp4_scales.end() && uit->second == raw_s1.id());
            if (!already_unswizzled) {
                s1 = from_blocked_nvfp4_scale(raw_s1, n, k_blocks);
                eval_batch.push_back(s1);
                w.tensors.insert_or_assign(skey, s1);
                w.unswizzled_nvfp4_scales.insert_or_assign(prefix, s1.id());
            } else if (!s1.flags().row_contiguous || !s1.is_available()) {
                s1 = mx::contiguous(s1);
                eval_batch.push_back(s1);
                w.tensors.insert_or_assign(skey, s1);
                w.unswizzled_nvfp4_scales.insert_or_assign(prefix, s1.id());
            }
            Array ok = mx::all(mx::less_equal(s1, Array(uint8_t(0x7Eu), mx::uint8)));
            eval_batch.push_back(ok);
            scale_checks.emplace_back(prefix, kind, s1.id(), std::move(ok));

            const std::string s2key = prefix + ".weight_scale_2";
            const auto& raw_s2 = w.get(s2key);
            if (raw_s2.dtype() != mx::float32 ||
                (raw_s2.ndim() != 0 && !(raw_s2.ndim() == 1 && raw_s2.shape(0) == 1))) {
                throw std::runtime_error("NVFP4 weight_scale_2 must be a float32 scalar for " + prefix);
            }
            Array s2 = raw_s2;
            if (!s2.is_available()) {
                eval_batch.push_back(s2);
            }
            scale2_checks.emplace_back(prefix, std::move(s2));

            const std::string pqs_key = prefix + ".pre_quant_scale";
            if (w.has(pqs_key)) {
                Array pqs = w.get(pqs_key);
                const auto pdt = pqs.dtype();
                if (pdt != mx::bfloat16 && pdt != mx::float16 && pdt != mx::float32) {
                    throw std::runtime_error("NVFP4 pre_quant_scale must be bfloat16, float16, or float32 for " + prefix);
                }
                if (pqs.ndim() != 1 || pqs.shape(0) != k) {
                    throw std::runtime_error("NVFP4 pre_quant_scale must have 1D shape [K] for " + prefix);
                }
                if (!pqs.flags().row_contiguous || !pqs.is_available()) {
                    pqs = mx::contiguous(pqs);
                    eval_batch.push_back(pqs);
                    w.tensors.insert_or_assign(pqs_key, pqs);
                }
                Array pqs_ok = mx::all(mx::isfinite(pqs));
                eval_batch.push_back(pqs_ok);
                pqs_checks.emplace_back(prefix, pqs.id(), std::move(pqs_ok));
            }
        }
    }

    if (!eval_batch.empty()) {
        mx::eval(eval_batch);
    }
    for (const auto& [prefix, kind, s1_id, ok] : scale_checks) {
        (void)s1_id;
        if (!ok.item<bool>()) {
            if (kind == StorageKind::Mxfp4) {
                throw std::runtime_error("MXFP4 E8M0 weight_scale must be finite and positive (not 0xFF) for " + prefix);
            }
            throw std::runtime_error("NVFP4 E4M3 weight_scale must be in 0x00..0x7E (non-negative finite) for " + prefix);
        }
    }
    std::vector<std::tuple<std::string, uintptr_t, float>> pending_s2;
    pending_s2.reserve(scale2_checks.size());
    for (const auto& [prefix, s2] : scale2_checks) {
        const float val = s2.item<float>();
        if (!std::isfinite(val) || !(val > 0.0f)) {
            throw std::runtime_error("NVFP4 weight_scale_2 must be finite and strictly positive for " + prefix);
        }
        pending_s2.emplace_back(prefix, s2.id(), val);
    }
    for (const auto& [prefix, pqs_id, ok] : pqs_checks) {
        (void)pqs_id;
        if (!ok.item<bool>()) {
            throw std::runtime_error("NVFP4 pre_quant_scale must be finite for " + prefix);
        }
    }
    for (const auto& [prefix, kind, s1_id, ok] : scale_checks) {
        (void)kind;
        (void)ok;
        w.validated_fp4_scales.insert_or_assign(prefix, s1_id);
    }
    for (const auto& [prefix, s2_id, val] : pending_s2) {
        w.validated_nvfp4_scale2.insert_or_assign(prefix, std::make_pair(s2_id, val));
    }
    for (const auto& [prefix, pqs_id, ok] : pqs_checks) {
        (void)ok;
        w.validated_nvfp4_pre_quant_scales.insert_or_assign(prefix, pqs_id);
    }
    return static_cast<int>(layers.size());
}

Array swap_nvfp4_nibbles(const Array& packed_u8) {
    if (packed_u8.dtype() != mx::uint8) {
        throw std::runtime_error("swap_nvfp4_nibbles requires uint8 input");
    }
    const size_t total = packed_u8.size();
    if (total == 0) {
        return mx::zeros(packed_u8.shape(), mx::uint8);
    }
    if (total > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::runtime_error("swap_nvfp4_nibbles element count exceeds INT32_MAX");
    }
    const Array xc = packed_u8.flags().row_contiguous ? packed_u8 : mx::contiguous(packed_u8);
    if (mx::default_device() != mx::Device::gpu) {
        mx::eval(xc);
        const uint8_t* src = xc.data<uint8_t>();
        std::vector<uint8_t> dst(total);
        for (size_t i = 0; i < total; ++i) {
            const uint8_t b = src[i];
            dst[i] = static_cast<uint8_t>(((b & 0x0Fu) << 4) | (b >> 4));
        }
        return Array(dst.data(), packed_u8.shape(), mx::uint8);
    }
    static const auto k_swap = vf::metal_kernel(
        "vf_swap_nvfp4_nibbles",
        {"x", "params"},
        {"out"},
        swap_nvfp4_nibbles_source,
        metal3_header,
        true);
    const int32_t lo = static_cast<int32_t>(total & 0xFFFFFFFFu);
    const int32_t hi = static_cast<int32_t>((total >> 32) & 0xFFFFFFFFu);
    const Array params({lo, hi}, mx::int32);
    const int tg = total < 256 ? static_cast<int>(total) : 256;
    const int grid = static_cast<int>(((total + static_cast<size_t>(tg) - 1) / static_cast<size_t>(tg)) *
                                      static_cast<size_t>(tg));
    const Array flat = mx::reshape(xc, {static_cast<int>(total)});
    const Array out_flat = k_swap(
        {flat, params},
        {{static_cast<int>(total)}},
        {mx::uint8},
        {grid, 1, 1},
        {tg, 1, 1},
        {},
        std::nullopt,
        false,
        {})[0];
    return mx::reshape(out_flat, packed_u8.shape());
}

Array from_blocked_nvfp4_scale(const Array& blocked_u8, int out_features, int k_blocks) {
    if (out_features <= 0 || k_blocks <= 0) {
        throw std::runtime_error("from_blocked_nvfp4_scale requires positive logical dimensions");
    }
    const int64_t n_pad64 = ((static_cast<int64_t>(out_features) + 127) / 128) * 128;
    const int64_t k_pad64 = ((static_cast<int64_t>(k_blocks) + 3) / 4) * 4;
    if (n_pad64 > std::numeric_limits<int>::max() || k_pad64 > std::numeric_limits<int>::max()) {
        throw std::runtime_error("from_blocked_nvfp4_scale padded dimensions overflow int");
    }
    const int n_pad = static_cast<int>(n_pad64);
    const int k_pad = static_cast<int>(k_pad64);
    if (blocked_u8.dtype() != mx::uint8 || blocked_u8.ndim() != 2 ||
        blocked_u8.shape(0) != n_pad || blocked_u8.shape(1) != k_pad) {
        throw std::runtime_error("from_blocked_nvfp4_scale expects uint8 [roundup(N,128), roundup(K/16,4)]");
    }
    const int n_row_blocks = n_pad / 128;
    const int n_col_blocks = k_pad / 4;
    const Array bc = blocked_u8.flags().row_contiguous ? blocked_u8 : mx::contiguous(blocked_u8);
    Array unblocked = mx::reshape(
        mx::transpose(mx::reshape(bc, {n_row_blocks, n_col_blocks, 32, 4, 4}), {0, 3, 2, 1, 4}),
        {n_pad, k_pad});
    if (n_pad != out_features || k_pad != k_blocks) {
        unblocked = mx::slice(unblocked, {0, 0}, {out_features, k_blocks});
    }
    return mx::contiguous(unblocked);
}

int finalize_nvfp4_weights_for_prefix(Weights& w, const std::string& prefix) {
    std::vector<std::string> prefixes;
    for (const auto& [key, tensor] : w.tensors) {
        if (!prefix.empty() && !key.starts_with(prefix)) {
            continue;
        }
        if (key.size() > 7 && key.compare(key.size() - 7, 7, ".weight") == 0 &&
            tensor.dtype() == mx::uint8) {
            const std::string stem = key.substr(0, key.size() - 7);
            if (classify_layer(w, stem) == StorageKind::Nvfp4) {
                prefixes.push_back(stem);
            }
        }
    }
    int finalized = 0;
    for (const auto& stem : prefixes) {
        const std::string wkey = stem + ".weight";
        auto it = w.tensors.find(wkey);
        if (it == w.tensors.end()) {
            continue;
        }
        const auto swit = w.swapped_nvfp4_weights.find(stem);
        if (swit != w.swapped_nvfp4_weights.end() && swit->second == it->second.id()) {
            continue;
        }
        Array swapped = swap_nvfp4_nibbles(it->second);
        mx::eval(swapped);
        const uintptr_t new_id = swapped.id();
        it->second = std::move(swapped);
        w.swapped_nvfp4_weights.insert_or_assign(stem, new_id);
        ++finalized;
    }
    return finalized;
}

int finalize_nvfp4_weights(Weights& w) {
    return finalize_nvfp4_weights_for_prefix(w, "");
}

mx::Dtype infer_activation_dtype(const Array& weight) {
    const auto dt = weight.dtype();
    if (dt == mx::int8 || dt == mx::uint8) {
        return mx::bfloat16;
    }
    return dt;
}

Array apply_conference_h256(const Array& x_f32) {
    if (x_f32.ndim() < 1) {
        throw std::runtime_error("apply_conference_h256 requires rank >= 1");
    }
    const int k = x_f32.shape(-1);
    if (k <= 0 || (k % 256) != 0) {
        throw std::runtime_error("apply_conference_h256 requires last dim divisible by 256");
    }
    const int groups = k / 256;
    const int rows = static_cast<int>(x_f32.size() / static_cast<size_t>(k));
    if (rows == 0) {
        return mx::zeros(x_f32.shape(), mx::float32);
    }
    if (mx::default_device() != mx::Device::gpu) {
        return apply_conference_h256_stock(x_f32);
    }

    static const auto k_h256 = vf::metal_kernel(
        "vf_conference_h256",
        {"x", "params"},
        {"out"},
        conference_h256_source,
        metal3_header,
        true);

    const Array x_2d = mx::reshape(x_f32, {rows, k});
    const Array params({groups}, mx::int32);
    const Array out_2d = k_h256(
        {x_2d, params},
        {{rows, k}},
        {mx::float32},
        {groups * 256, rows, 1},
        {256, 1, 1},
        {},
        std::nullopt,
        false,
        {})[0];
    return mx::reshape(out_2d, x_f32.shape());
}

RotatedQuantActivation rotate_quantize_h256(const Array& x) {
    if (x.ndim() < 1) {
        throw std::runtime_error("rotate_quantize_h256 requires rank >= 1");
    }
    const int k = x.shape(-1);
    if (k <= 0 || (k % 256) != 0) {
        throw std::runtime_error("rotate_quantize_h256 requires last dim divisible by 256");
    }
    const int groups = k / 256;
    const int rows = static_cast<int>(x.size() / static_cast<size_t>(k));
    mx::Shape sshape = x.shape();
    sshape.back() = 1;

    if (rows == 0) {
        RotatedQuantActivation out;
        out.x_q = mx::zeros(x.shape(), mx::int8);
        out.x_scale = mx::zeros(sshape, mx::float32);
        out.x_orig = x;
        return out;
    }

    if (mx::default_device() != mx::Device::gpu) {
        const Array x_rot = apply_conference_h256_stock(x);
        const Array amax = mx::max(mx::abs(x_rot), -1, true);
        const Array scale = mx::maximum(amax / Array(127.0f, mx::float32), Array(1e-12f, mx::float32));
        const Array q = mx::clip(mx::round(x_rot / scale), Array(-127.0f, mx::float32), Array(127.0f, mx::float32));
        RotatedQuantActivation out;
        out.x_q = mx::astype(q, mx::int8);
        out.x_scale = mx::reshape(scale, sshape);
        out.x_orig = x;
        return out;
    }

    const Array x_2d = mx::reshape(x, {rows, k});
    // MLX binds inputs with fewer than eight elements as constant buffers.
    const Array params({groups, 0, 0, 0, 0, 0, 0, 0}, mx::int32);
    // Set VESPERFORGE_ROTATE_QUANT_H256_SG_NR8=0 to select the original schedule.
    const char* control = std::getenv("VESPERFORGE_ROTATE_QUANT_H256_SG_NR8");
    const bool use_sg_nr8 = !(control && std::string_view(control) == "0");
    std::vector<Array> outs;

    if (use_sg_nr8 && groups <= 64 &&
        (x.dtype() == mx::bfloat16 || x.dtype() == mx::float16 || x.dtype() == mx::float32)) {
        static const auto k_rot_sg_nr8 = vf::metal_kernel(
            "vf_rotate_quantize_h256_sg_nr8",
            {"x", "params"},
            {"out_q", "out_scale"},
            rotate_quantize_h256_sg_nr8_source,
            rotate_quantize_h256_sg_nr8_header,
            true);
        const int sg_count = std::min(groups, 16);
        const int threads = sg_count * 32;
        const int iters = (groups + sg_count - 1) / sg_count;
        outs = k_rot_sg_nr8(
            {x_2d, params},
            {{rows, k}, {rows}},
            {mx::int8, mx::float32},
            {threads, rows, 1},
            {threads, 1, 1},
            {{"T", x.dtype()}, {"SG_COUNT", sg_count}, {"ITERS", iters}},
            std::nullopt,
            false,
            {});
    } else {
        static const auto k_rot_twopass = vf::metal_kernel(
            "vf_rotate_quantize_h256_row_2p",
            {"x", "params"},
            {"out_q", "out_scale"},
            rotate_quantize_h256_twopass_source,
            metal3_header,
            true);
        outs = k_rot_twopass(
            {x_2d, params},
            {{rows, k}, {rows}},
            {mx::int8, mx::float32},
            {512, rows, 1},
            {512, 1, 1},
            {},
            std::nullopt,
            false,
            {});
    }

    RotatedQuantActivation out;
    out.x_q = mx::reshape(outs[0], x.shape());
    out.x_scale = mx::reshape(outs[1], sshape);
    out.x_orig = x;
    return out;
}

namespace {

bool h256_packed_dtype(mx::Dtype dtype) {
    return dtype == mx::float32 || dtype == mx::bfloat16 || dtype == mx::float16;
}

} // namespace

RotatedQuantActivation rms_modulate_rotate_quantize_h256(
    const Array& x, const Array& weight, const Array& gain, const Array& shift, float eps,
    const Array& modulated) {
    if (mx::default_device() != mx::Device::gpu || x.ndim() != 2 ||
        x.shape() != modulated.shape() || x.size() == 0 || x.shape(1) % 256 != 0 ||
        x.shape(1) > 16384 || weight.shape() != mx::Shape{x.shape(1)} ||
        gain.size() != static_cast<size_t>(x.shape(1)) || shift.shape() != gain.shape() ||
        !h256_packed_dtype(x.dtype()) || !h256_packed_dtype(modulated.dtype()) ||
        weight.dtype() != mx::float32 || gain.dtype() != mx::float32 || shift.dtype() != mx::float32) {
        return rotate_quantize_h256(modulated);
    }
    const int rows = x.shape(0);
    const int width = x.shape(1);
    const int groups = width / 256;
    constexpr int threads = 256;
    static const auto kernel = vf::metal_kernel(
        "vf_rms_modulate_rotate_quantize_h256_sg_nr8",
        {"x", "params", "weight", "gain", "shift", "eps"},
        {"out_q", "out_scale"},
        rotate_quantize_h256_sg_nr8_source,
        std::string(rotate_quantize_h256_sg_nr8_header) + "\n#define VF_ADALN 1\n",
        true);
    auto out = kernel(
        {x, Array({groups, 0, 0, 0, 0, 0, 0, 0}, mx::int32),
         weight, gain, shift, Array({eps, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f})},
        {{rows, width}, {rows, 1}},
        {mx::int8, mx::float32},
        {threads, rows, 1},
        {threads, 1, 1},
        {{"ITERS", (groups + 7) / 8}, {"SG_COUNT", 8},
         {"IN_T", x.dtype()}, {"OUT_T", modulated.dtype()}},
        std::nullopt,
        false,
        {});
    RotatedQuantActivation result;
    result.x_q = std::move(out[0]);
    result.x_scale = std::move(out[1]);
    result.x_orig = modulated;
    return result;
}

RotatedQuantActivation swiglu_rotate_quantize_h256(
    const Array& gate, const Array& up, mx::Dtype out_dtype) {
    if (gate.ndim() < 1 || gate.shape() != up.shape()) {
        throw std::runtime_error("swiglu_rotate_quantize_h256 requires matching rank >= 1 shapes");
    }
    const int k = gate.shape(-1);
    if (k <= 0 || (k % 256) != 0) {
        throw std::runtime_error("swiglu_rotate_quantize_h256 requires last dim divisible by 256");
    }
    const int groups = k / 256;
    const int rows = static_cast<int>(gate.size() / static_cast<size_t>(k));
    mx::Shape sshape = gate.shape();
    sshape.back() = 1;

    if (rows == 0) {
        RotatedQuantActivation out;
        out.x_q = mx::zeros(gate.shape(), mx::int8);
        out.x_scale = mx::zeros(sshape, mx::float32);
        return out;
    }

    const bool supported_dtype =
        gate.dtype() == up.dtype() &&
        (gate.dtype() == mx::float32 || gate.dtype() == mx::bfloat16 || gate.dtype() == mx::float16) &&
        (out_dtype == mx::float32 || out_dtype == mx::bfloat16 || out_dtype == mx::float16);
    if (mx::default_device() != mx::Device::gpu || !supported_dtype) {
        Array act = (gate * mx::sigmoid(gate)) * up;
        if (act.dtype() != out_dtype) {
            act = mx::astype(act, out_dtype);
        }
        return rotate_quantize_h256(act);
    }

    const Array gate_2d = mx::reshape(gate, {rows, k});
    const Array up_2d = mx::reshape(up, {rows, k});
    const Array params({groups, 0, 0, 0, 0, 0, 0, 0}, mx::int32);
    std::vector<Array> outs;

    if (groups <= 64) {
        static const auto k_swiglu_sg_nr8 = vf::metal_kernel(
            "vf_swiglu_rotate_quantize_h256_sg_nr8",
            {"gate", "up", "params"},
            {"out_q", "out_scale"},
            rotate_quantize_h256_sg_nr8_source,
            std::string(rotate_quantize_h256_sg_nr8_header) + "\n#define VF_SWIGLU 1\n",
            true);
        const int iters = (groups + 7) / 8;
        outs = k_swiglu_sg_nr8(
            {gate_2d, up_2d, params},
            {{rows, k}, {rows}},
            {mx::int8, mx::float32},
            {256, rows, 1},
            {256, 1, 1},
            {{"ITERS", iters}, {"SG_COUNT", 8}, {"IN_T", gate.dtype()}, {"OUT_T", out_dtype}},
            std::nullopt,
            false,
            {});
    } else {
        static const auto k_swiglu_twopass = vf::metal_kernel(
            "vf_swiglu_rotate_quantize_h256_row_2p",
            {"gate", "up", "params"},
            {"out_q", "out_scale"},
            rotate_quantize_h256_twopass_source,
            std::string(metal3_header) + "\n#define VF_SWIGLU 1\n",
            true);
        outs = k_swiglu_twopass(
            {gate_2d, up_2d, params},
            {{rows, k}, {rows}},
            {mx::int8, mx::float32},
            {512, rows, 1},
            {512, 1, 1},
            {{"IN_T", gate.dtype()}, {"OUT_T", out_dtype}},
            std::nullopt,
            false,
            {});
    }

    RotatedQuantActivation out;
    out.x_q = mx::reshape(outs[0], gate.shape());
    out.x_scale = mx::reshape(outs[1], sshape);
    return out;
}

RotatedQuantActivation mul_gate_rotate_quantize_h256(
    const Array& attn, const Array& sig_gate, mx::Dtype out_dtype) {
    if (attn.ndim() < 1 || attn.shape() != sig_gate.shape()) {
        throw std::runtime_error("mul_gate_rotate_quantize_h256 requires matching rank >= 1 shapes");
    }
    const int k = attn.shape(-1);
    if (k <= 0 || (k % 256) != 0) {
        throw std::runtime_error("mul_gate_rotate_quantize_h256 requires last dim divisible by 256");
    }
    const int groups = k / 256;
    const int rows = static_cast<int>(attn.size() / static_cast<size_t>(k));
    mx::Shape sshape = attn.shape();
    sshape.back() = 1;

    if (rows == 0) {
        RotatedQuantActivation out;
        out.x_q = mx::zeros(attn.shape(), mx::int8);
        out.x_scale = mx::zeros(sshape, mx::float32);
        return out;
    }

    const bool supported_dtype =
        attn.dtype() == sig_gate.dtype() &&
        (attn.dtype() == mx::float32 || attn.dtype() == mx::bfloat16 || attn.dtype() == mx::float16) &&
        (out_dtype == mx::float32 || out_dtype == mx::bfloat16 || out_dtype == mx::float16);
    if (mx::default_device() != mx::Device::gpu || !supported_dtype) {
        Array act = attn * sig_gate;
        if (act.dtype() != out_dtype) {
            act = mx::astype(act, out_dtype);
        }
        return rotate_quantize_h256(act);
    }

    const Array attn_2d = mx::reshape(attn, {rows, k});
    const Array sig_2d = mx::reshape(sig_gate, {rows, k});
    const Array params({groups, 0, 0, 0, 0, 0, 0, 0}, mx::int32);
    std::vector<Array> outs;

    if (groups <= 64) {
        static const auto k_mul_sg_nr8 = vf::metal_kernel(
            "vf_mul_gate_rotate_quantize_h256_sg_nr8",
            {"attn", "sig_gate", "params"},
            {"out_q", "out_scale"},
            rotate_quantize_h256_sg_nr8_source,
            std::string(rotate_quantize_h256_sg_nr8_header) + "\n#define VF_MUL_GATE 1\n",
            true);
        const int iters = (groups + 7) / 8;
        outs = k_mul_sg_nr8(
            {attn_2d, sig_2d, params},
            {{rows, k}, {rows}},
            {mx::int8, mx::float32},
            {256, rows, 1},
            {256, 1, 1},
            {{"ITERS", iters}, {"SG_COUNT", 8}, {"IN_T", attn.dtype()}, {"OUT_T", out_dtype}},
            std::nullopt,
            false,
            {});
    } else {
        static const auto k_mul_twopass = vf::metal_kernel(
            "vf_mul_gate_rotate_quantize_h256_row_2p",
            {"attn", "sig_gate", "params"},
            {"out_q", "out_scale"},
            rotate_quantize_h256_twopass_source,
            std::string(metal3_header) + "\n#define VF_MUL_GATE 1\n",
            true);
        outs = k_mul_twopass(
            {attn_2d, sig_2d, params},
            {{rows, k}, {rows}},
            {mx::int8, mx::float32},
            {512, rows, 1},
            {512, 1, 1},
            {{"IN_T", attn.dtype()}, {"OUT_T", out_dtype}},
            std::nullopt,
            false,
            {});
    }

    RotatedQuantActivation out;
    out.x_q = mx::reshape(outs[0], attn.shape());
    out.x_scale = mx::reshape(outs[1], sshape);
    return out;
}

namespace {

std::atomic<uint64_t> g_sig_gate_rotate_quantize_h256_dispatches{0};

// Set VESPERFORGE_KREA2_FUSED_SIG_ROT_QUANT=0 to disable the fused sigmoid +
// multiply + Conference-4 H_256 rotation + int8 quantization kernel for A/B runs.
bool sig_gate_rotate_quantize_enabled() {
    const char* v = std::getenv("VESPERFORGE_KREA2_FUSED_SIG_ROT_QUANT");
    return !(v && v[0] == '0' && v[1] == '\0');
}

} // namespace

uint64_t sig_gate_rotate_quantize_h256_dispatch_count() noexcept {
    return g_sig_gate_rotate_quantize_h256_dispatches.load(std::memory_order_relaxed);
}

RotatedQuantActivation sig_gate_rotate_quantize_h256(
    const Array& attn, const Array& gate_raw, mx::Dtype out_dtype) {
    if (attn.ndim() < 1 || attn.shape() != gate_raw.shape()) {
        throw std::runtime_error("sig_gate_rotate_quantize_h256 requires matching rank >= 1 shapes");
    }
    const int k = attn.shape(-1);
    if (k <= 0 || (k % 256) != 0) {
        throw std::runtime_error("sig_gate_rotate_quantize_h256 requires last dim divisible by 256");
    }
    const int groups = k / 256;
    const int rows = static_cast<int>(attn.size() / static_cast<size_t>(k));
    mx::Shape sshape = attn.shape();
    sshape.back() = 1;

    if (rows == 0) {
        RotatedQuantActivation out;
        out.x_q = mx::zeros(attn.shape(), mx::int8);
        out.x_scale = mx::zeros(sshape, mx::float32);
        return out;
    }

    const bool supported_dtype =
        attn.dtype() == gate_raw.dtype() &&
        (attn.dtype() == mx::float32 || attn.dtype() == mx::bfloat16 || attn.dtype() == mx::float16) &&
        (out_dtype == mx::float32 || out_dtype == mx::bfloat16 || out_dtype == mx::float16);
    if (mx::default_device() != mx::Device::gpu || !supported_dtype ||
        !sig_gate_rotate_quantize_enabled()) {
        return mul_gate_rotate_quantize_h256(attn, mx::sigmoid(gate_raw), out_dtype);
    }

    const Array attn_2d = attn.ndim() == 2 ? attn : mx::reshape(attn, {rows, k});
    const Array gate_2d = gate_raw.ndim() == 2 ? gate_raw : mx::reshape(gate_raw, {rows, k});
    const int32_t params_data[8] = {groups, rows, k, 0, 0, 0, 0, 0};
    const Array params(params_data, {8}, mx::int32);
    std::vector<Array> outs;

    if (groups <= 64) {
        static const auto k_sig_sg_nr8 = vf::metal_kernel(
            "vf_sig_gate_rotate_quantize_h256_sg_nr8",
            {"attn", "gate_raw", "params"},
            {"out_q", "out_scale"},
            rotate_quantize_h256_sg_nr8_source,
            std::string(rotate_quantize_h256_sg_nr8_header) + "\n#define VF_SIG_GATE 1\n",
            false);
        const int iters = (groups + 7) / 8;
        // Contiguous checks the evaluated layout, so packed SDPA outputs share their buffer.
        outs = k_sig_sg_nr8(
            {mx::contiguous(attn_2d), mx::contiguous(gate_2d), params},
            {{rows, k}, {rows}},
            {mx::int8, mx::float32},
            {256, rows, 1},
            {256, 1, 1},
            {{"ITERS", iters}, {"SG_COUNT", 8}, {"IN_T", attn.dtype()}, {"OUT_T", out_dtype}},
            std::nullopt,
            false,
            {});
    } else {
        static const auto k_sig_twopass = vf::metal_kernel(
            "vf_sig_gate_rotate_quantize_h256_row_2p",
            {"attn", "gate_raw", "params"},
            {"out_q", "out_scale"},
            rotate_quantize_h256_twopass_source,
            std::string(metal3_header) + "\n#define VF_SIG_GATE 1\n",
            true);
        outs = k_sig_twopass(
            {attn_2d, gate_2d, params},
            {{rows, k}, {rows}},
            {mx::int8, mx::float32},
            {512, rows, 1},
            {512, 1, 1},
            {{"IN_T", attn.dtype()}, {"OUT_T", out_dtype}},
            std::nullopt,
            false,
            {});
    }
    g_sig_gate_rotate_quantize_h256_dispatches.fetch_add(1, std::memory_order_relaxed);

    RotatedQuantActivation out;
    out.x_q = attn.ndim() == 2 ? outs[0] : mx::reshape(outs[0], attn.shape());
    out.x_scale = mx::reshape(outs[1], sshape);
    return out;
}

Array take_dequant_embed_h256(const Weights& w, const std::string& prefix,
                              const Array& token_ids, mx::Dtype out_dtype) {
    const auto& wt = w.get(prefix + ".weight");
    if (wt.dtype() != mx::int8 || wt.ndim() != 2 || wt.shape(1) <= 0 || (wt.shape(1) % 256) != 0) {
        throw std::runtime_error("Expected 2D int8 embedding table with width % 256 == 0 at " + prefix);
    }
    const auto& cq = w.get(prefix + ".comfy_quant");
    auto it = w.validated_convrot_prefixes.find(prefix);
    if (it == w.validated_convrot_prefixes.end() || it->second != cq.id()) {
        parse_comfy_quant(cq, prefix);
    }
    const int n = wt.shape(0);
    const auto& sc = w.get(prefix + ".weight_scale");
    const Array norm_sc =
        (sc.dtype() == mx::float32 && sc.ndim() == 1 && sc.shape(0) == n)
            ? sc
            : normalize_weight_scale(sc, n, prefix);
    const Array rows_i8 = mx::take(wt, token_ids, 0);
    const Array rows_sc = mx::take(norm_sc, token_ids, 0);
    const Array deq = mx::astype(rows_i8, mx::float32) * mx::expand_dims(rows_sc, -1);
    const Array unrot = apply_conference_h256(deq);
    return unrot.dtype() == out_dtype ? unrot : mx::astype(unrot, out_dtype);
}

Array take_dequant_embed_i8(const Weights& w, const std::string& prefix,
                            const Array& token_ids, mx::Dtype out_dtype) {
    if (!is_embed_tokens_prefix(prefix)) {
        throw std::runtime_error("take_dequant_embed_i8 only supports embed_tokens, got " + prefix);
    }
    const auto& wt = w.get(prefix + ".weight");
    if (wt.dtype() != mx::int8 || wt.ndim() != 2 || wt.shape(0) <= 0 || wt.shape(1) <= 0) {
        throw std::runtime_error("Expected 2D int8 embedding table at " + prefix);
    }
    const auto& cq = w.get(prefix + ".comfy_quant");
    auto it = w.validated_int8_tensorwise_embeds.find(prefix);
    if (it == w.validated_int8_tensorwise_embeds.end() || it->second != cq.id()) {
        if (parse_int8_comfy_quant_kind(cq, prefix, true)) {
            throw std::runtime_error("Expected plain int8_tensorwise (non-convrot) embedding at " + prefix);
        }
    }
    const int n = wt.shape(0);
    const auto& sc = w.get(prefix + ".weight_scale");
    const Array norm_sc =
        (sc.dtype() == mx::float32 && sc.ndim() == 1 && sc.shape(0) == n)
            ? sc
            : normalize_weight_scale(sc, n, prefix);
    const Array rows_i8 = mx::take(wt, token_ids, 0);
    const Array rows_sc = mx::take(norm_sc, token_ids, 0);
    const Array deq = mx::astype(rows_i8, mx::float32) * mx::expand_dims(rows_sc, -1);
    return deq.dtype() == out_dtype ? deq : mx::astype(deq, out_dtype);
}

Array linear_w8a8(const RotatedQuantActivation& qx, const Weights& w,
                  const std::string& prefix, mx::Dtype out_dtype,
                  std::span<const LoraBypass> loras) {
    const auto& w_i8 = w.get(prefix + ".weight");
    if (w_i8.dtype() != mx::int8 || w_i8.ndim() != 2) {
        throw std::runtime_error("Expected 2D int8 weight at " + prefix + ".weight");
    }
    const auto& cq = w.get(prefix + ".comfy_quant");
    auto it = w.validated_convrot_prefixes.find(prefix);
    if (it == w.validated_convrot_prefixes.end() || it->second != cq.id()) {
        parse_comfy_quant(cq, prefix);
    }
    const int n = w_i8.shape(0);
    const int k = w_i8.shape(1);
    if (n <= 0 || k <= 0 || (k % 256) != 0) {
        throw std::runtime_error("linear_w8a8 requires positive N and K divisible by 256 for " + prefix);
    }
    if (k > 130816) {
        throw std::runtime_error("linear_w8a8 K exceeds int32 accumulator safety ceiling (130816) for " + prefix);
    }
    const int groups = k / 256;
    if (qx.x_q.dtype() != mx::int8 || qx.x_q.ndim() < 1 || qx.x_q.shape(-1) != k) {
        throw std::runtime_error("linear_w8a8 x_q dtype/shape mismatch for " + prefix);
    }
    const int rows = static_cast<int>(qx.x_q.size() / static_cast<size_t>(k));
    if (qx.x_scale.dtype() != mx::float32 || qx.x_scale.ndim() < 1 ||
        qx.x_scale.size() != static_cast<size_t>(rows) ||
        (qx.x_scale.ndim() == qx.x_q.ndim() && qx.x_scale.shape(-1) != 1)) {
        throw std::runtime_error("linear_w8a8 x_scale dtype/shape mismatch for " + prefix);
    }
    if (!loras.empty() && qx.x_orig.shape() != qx.x_q.shape()) {
        throw std::runtime_error(
            "linear_w8a8 requires populated x_orig matching x_q shape when LoRA bypasses are present for " +
            prefix);
    }

    const auto& raw_w_scale = w.get(prefix + ".weight_scale");
    const Array w_scale =
        (raw_w_scale.dtype() == mx::float32 && raw_w_scale.ndim() == 1 && raw_w_scale.shape(0) == n)
            ? raw_w_scale
            : normalize_weight_scale(raw_w_scale, n, prefix);
    std::optional<Array> bias;
    if (w.has(prefix + ".bias")) {
        const auto& b = w.get(prefix + ".bias");
        if (b.ndim() != 1 || b.shape(0) != n) {
            throw std::runtime_error("linear_w8a8 bias shape mismatch for " + prefix);
        }
        bias = b;
    }

    mx::Shape out_shape = qx.x_q.shape();
    out_shape.back() = n;
    if (rows == 0) {
        return mx::zeros(out_shape, out_dtype);
    }

    const Array a_2d = mx::reshape(qx.x_q, {rows, k});
    const Array xs_1d = mx::reshape(qx.x_scale, {rows});
    const mx::Dtype kernel_dtype = loras.empty() ? out_dtype : mx::float32;

    Array y(0.0f);
    if (mx::default_device() != mx::Device::gpu || w8a8_ref_enabled()) {
        // Compute exact 256-element integer chunk dot products (<= 4,128,768 < 2^24
        // exact in FP32 even with TF32 enabled) and accumulate in int32 for 0-ULP
        // parity with both Metal 4 NAX and Metal 3 SIMD paths up to K = 131,072.
        Array acc_i32 = mx::zeros({rows, n}, mx::int32);
        for (int g = 0; g < groups; ++g) {
            const int k0 = g * 256;
            const Array a_g = mx::astype(mx::slice(a_2d, {0, k0}, {rows, k0 + 256}), mx::float32);
            const Array w_g = mx::astype(mx::slice(w_i8, {0, k0}, {n, k0 + 256}), mx::float32);
            const Array dot_g = mx::matmul(a_g, mx::transpose(w_g));
            acc_i32 = acc_i32 + mx::astype(dot_g, mx::int32);
        }
        const Array xs_col = mx::reshape(xs_1d, {rows, 1});
        y = (mx::astype(acc_i32, mx::float32) * xs_col) * w_scale;
        if (bias.has_value()) {
            const Array b32 = bias->dtype() == mx::float32 ? *bias : mx::astype(*bias, mx::float32);
            y = y + b32;
        }
    } else if (rows >= 32 && n >= 32 && w8a8_nax_available(mx::default_device())) {
        y = run_w8a8_nax(a_2d, xs_1d, w_i8, w_scale, bias, kernel_dtype);
    } else {
        y = run_w8a8_simd(a_2d, xs_1d, w_i8, w_scale, bias, kernel_dtype);
    }

    y = mx::reshape(y, out_shape);
    y = apply_lora_bypasses(y, qx.x_orig, loras, out_dtype);
    return y.dtype() == out_dtype ? y : mx::astype(y, out_dtype);
}

Array decode_fp8_e4m3fn_array(const Array& x_u8) {
    if (x_u8.dtype() != mx::uint8) {
        throw std::runtime_error("decode_fp8_e4m3fn_array requires uint8 input");
    }
    const size_t total = x_u8.size();
    if (total == 0) {
        return mx::zeros(x_u8.shape(), mx::float32);
    }
    if (total > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::runtime_error("decode_fp8_e4m3fn_array element count exceeds INT32_MAX");
    }
    const Array xc = mx::contiguous(x_u8);
    if (mx::default_device() != mx::Device::gpu) {
        mx::eval(xc);
        const uint8_t* src = xc.data<uint8_t>();
        std::vector<float> dst(total);
        for (size_t i = 0; i < total; ++i) {
            dst[i] = vf::metal41::decode_fp8_e4m3fn(src[i]);
        }
        return Array(dst.data(), x_u8.shape(), mx::float32);
    }
    static const auto k_dec = vf::metal_kernel(
        "vf_decode_fp8_e4m3fn",
        {"x", "params"},
        {"out"},
        decode_fp8_e4m3fn_source,
        fp8_e4m3_metal_header,
        true);
    const int32_t lo = static_cast<int32_t>(total & 0xFFFFFFFFu);
    const int32_t hi = static_cast<int32_t>((total >> 32) & 0xFFFFFFFFu);
    const Array params({lo, hi}, mx::int32);
    const int tg = total < 256 ? static_cast<int>(total) : 256;
    const int grid = static_cast<int>(((total + static_cast<size_t>(tg) - 1) / static_cast<size_t>(tg)) *
                                      static_cast<size_t>(tg));
    const Array flat = mx::reshape(xc, {static_cast<int>(total)});
    const Array out_flat = k_dec(
        {flat, params},
        {{static_cast<int>(total)}},
        {mx::float32},
        {grid, 1, 1},
        {tg, 1, 1},
        {},
        std::nullopt,
        false,
        {})[0];
    return mx::reshape(out_flat, x_u8.shape());
}

Fp8QuantActivation quantize_fp8_per_row(const Array& x) {
    if (x.ndim() < 1) {
        throw std::runtime_error("quantize_fp8_per_row requires rank >= 1");
    }
    const int k = x.shape(-1);
    if (k <= 0) {
        throw std::runtime_error("quantize_fp8_per_row requires positive last dimension");
    }
    const size_t rows_sz = x.size() / static_cast<size_t>(k);
    if (rows_sz > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
        static_cast<int64_t>(rows_sz) * k > std::numeric_limits<int32_t>::max()) {
        throw std::runtime_error("quantize_fp8_per_row element count exceeds INT32_MAX");
    }
    const int rows = static_cast<int>(rows_sz);
    mx::Shape sshape = x.shape();
    sshape.back() = 1;

    if (rows == 0) {
        Fp8QuantActivation out;
        out.x_q = mx::zeros(x.shape(), mx::uint8);
        out.x_scale = mx::zeros(sshape, mx::float32);
        out.x_orig = x;
        out.block128 = false;
        return out;
    }

    if (mx::default_device() != mx::Device::gpu) {
        const Array xf = mx::contiguous(x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32));
        mx::eval(xf);
        const float* src = xf.data<float>();
        std::vector<uint8_t> qv(static_cast<size_t>(rows) * static_cast<size_t>(k), 0);
        std::vector<float> sv(static_cast<size_t>(rows), 0.0f);
        for (int r = 0; r < rows; ++r) {
            const size_t base = static_cast<size_t>(r) * static_cast<size_t>(k);
            float amax = 0.0f;
            bool nf = false;
            for (int c = 0; c < k; ++c) {
                const float v = src[base + static_cast<size_t>(c)];
                if (!std::isfinite(v)) {
                    nf = true;
                } else {
                    amax = std::fmax(amax, std::fabs(v));
                }
            }
            const float scale = nf ? std::numeric_limits<float>::quiet_NaN() : std::fmax(amax / 448.0f, 1e-12f);
            sv[static_cast<size_t>(r)] = scale;
            if (!nf) {
                const float inv_scale = 1.0f / scale;
                for (int c = 0; c < k; ++c) {
                    qv[base + static_cast<size_t>(c)] =
                        vf::metal41::encode_fp8_e4m3fn(src[base + static_cast<size_t>(c)] * inv_scale);
                }
            }
        }
        Fp8QuantActivation out;
        out.x_q = Array(qv.data(), x.shape(), mx::uint8);
        out.x_scale = Array(sv.data(), sshape, mx::float32);
        out.x_orig = x;
        out.block128 = false;
        return out;
    }

    const Array x_2d = mx::contiguous(mx::reshape(x, {rows, k}));
    const Array params({k}, mx::int32);
    static const auto k_qrow = vf::metal_kernel(
        "vf_quant_fp8_per_row",
        {"x", "params"},
        {"out_q", "out_scale"},
        quantize_fp8_per_row_source,
        fp8_e4m3_metal_header,
        true);
    auto outs = k_qrow(
        {x_2d, params},
        {{rows, k}, {rows}},
        {mx::uint8, mx::float32},
        {rows * 256, 1, 1},
        {256, 1, 1},
        {},
        std::nullopt,
        false,
        {});

    Fp8QuantActivation out;
    out.x_q = mx::reshape(outs[0], x.shape());
    out.x_scale = mx::reshape(outs[1], sshape);
    out.x_orig = x;
    out.block128 = false;
    return out;
}

Fp8QuantActivation quantize_fp8_block128(const Array& x) {
    if (x.ndim() < 1) {
        throw std::runtime_error("quantize_fp8_block128 requires rank >= 1");
    }
    const int k = x.shape(-1);
    if (k <= 0) {
        throw std::runtime_error("quantize_fp8_block128 requires positive last dimension");
    }
    const int k_blocks = (k + 127) / 128;
    const size_t rows_sz = x.size() / static_cast<size_t>(k);
    if (rows_sz > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
        static_cast<int64_t>(rows_sz) * k > std::numeric_limits<int32_t>::max()) {
        throw std::runtime_error("quantize_fp8_block128 element count exceeds INT32_MAX");
    }
    const int rows = static_cast<int>(rows_sz);
    mx::Shape sshape = x.shape();
    sshape.back() = k_blocks;

    if (rows == 0) {
        Fp8QuantActivation out;
        out.x_q = mx::zeros(x.shape(), mx::uint8);
        out.x_scale = mx::zeros(sshape, mx::float32);
        out.x_orig = x;
        out.block128 = true;
        return out;
    }

    if (mx::default_device() != mx::Device::gpu) {
        const Array xf = mx::contiguous(x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32));
        mx::eval(xf);
        const float* src = xf.data<float>();
        std::vector<uint8_t> qv(static_cast<size_t>(rows) * static_cast<size_t>(k), 0);
        std::vector<float> sv(static_cast<size_t>(rows) * static_cast<size_t>(k_blocks), 0.0f);
        for (int r = 0; r < rows; ++r) {
            const size_t rbase = static_cast<size_t>(r) * static_cast<size_t>(k);
            for (int kb = 0; kb < k_blocks; ++kb) {
                const int c0 = kb * 128;
                const int c1 = std::min(c0 + 128, k);
                float amax = 0.0f;
                bool nf = false;
                for (int c = c0; c < c1; ++c) {
                    const float v = src[rbase + static_cast<size_t>(c)];
                    if (!std::isfinite(v)) {
                        nf = true;
                    } else {
                        amax = std::fmax(amax, std::fabs(v));
                    }
                }
                const float scale = nf ? std::numeric_limits<float>::quiet_NaN() : std::fmax(amax / 448.0f, 1e-12f);
                sv[static_cast<size_t>(r) * static_cast<size_t>(k_blocks) + static_cast<size_t>(kb)] = scale;
                if (!nf) {
                    const float inv_scale = 1.0f / scale;
                    for (int c = c0; c < c1; ++c) {
                        qv[rbase + static_cast<size_t>(c)] =
                            vf::metal41::encode_fp8_e4m3fn(src[rbase + static_cast<size_t>(c)] * inv_scale);
                    }
                }
            }
        }
        Fp8QuantActivation out;
        out.x_q = Array(qv.data(), x.shape(), mx::uint8);
        out.x_scale = Array(sv.data(), sshape, mx::float32);
        out.x_orig = x;
        out.block128 = true;
        return out;
    }

    const Array x_2d = mx::contiguous(mx::reshape(x, {rows, k}));
    const Array params({k, k_blocks}, mx::int32);
    static const auto k_qblk = vf::metal_kernel(
        "vf_quant_fp8_block128",
        {"x", "params"},
        {"out_q", "out_scale"},
        quantize_fp8_block128_source,
        fp8_e4m3_metal_header,
        true);
    auto outs = k_qblk(
        {x_2d, params},
        {{rows, k}, {rows, k_blocks}},
        {mx::uint8, mx::float32},
        {k_blocks * 32, rows, 1},
        {32, 1, 1},
        {},
        std::nullopt,
        false,
        {});

    Fp8QuantActivation out;
    out.x_q = mx::reshape(outs[0], x.shape());
    out.x_scale = mx::reshape(outs[1], sshape);
    out.x_orig = x;
    out.block128 = true;
    return out;
}

Array linear_fp8(const Fp8QuantActivation& qx, const Weights& w,
                 const std::string& prefix, mx::Dtype out_dtype,
                 std::span<const LoraBypass> loras) {
    const StorageKind kind = classify_layer(w, prefix);
    if (kind != StorageKind::Fp8Scaled && kind != StorageKind::Fp8PerRow && kind != StorageKind::Fp8Block128) {
        throw std::runtime_error("Expected FP8 layer at " + prefix);
    }
    ensure_fp8_comfy_quant_valid(w, prefix);
    const auto& w_u8 = w.get(prefix + ".weight");
    const int n = w_u8.shape(0);
    const int k = w_u8.shape(1);
    if (qx.x_q.dtype() != mx::uint8 || qx.x_q.ndim() < 1 || qx.x_q.shape(-1) != k) {
        throw std::runtime_error("linear_fp8 x_q dtype/shape mismatch for " + prefix);
    }
    const bool is_block = (kind == StorageKind::Fp8Block128);
    if (qx.block128 != is_block) {
        throw std::runtime_error("linear_fp8 activation quantization granularity mismatch for " + prefix);
    }
    const size_t rows_sz = qx.x_q.size() / static_cast<size_t>(k);
    if (rows_sz > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
        static_cast<int64_t>(rows_sz) * k > std::numeric_limits<int32_t>::max() ||
        static_cast<int64_t>(n) * k > std::numeric_limits<int32_t>::max() ||
        static_cast<int64_t>(rows_sz) * n > std::numeric_limits<int32_t>::max()) {
        throw std::runtime_error("linear_fp8 matrix element count exceeds INT32_MAX for " + prefix);
    }
    const int rows = static_cast<int>(rows_sz);
    const int k_blocks = (k + 127) / 128;
    const size_t expected_scale_elems = static_cast<size_t>(rows) * static_cast<size_t>(is_block ? k_blocks : 1);
    if (qx.x_scale.dtype() != mx::float32 || qx.x_scale.ndim() < 1 ||
        qx.x_scale.size() != expected_scale_elems ||
        (qx.x_scale.ndim() == qx.x_q.ndim() && qx.x_scale.shape(-1) != (is_block ? k_blocks : 1))) {
        throw std::runtime_error("linear_fp8 x_scale dtype/shape mismatch for " + prefix);
    }
    if (!loras.empty() && qx.x_orig.shape() != qx.x_q.shape()) {
        throw std::runtime_error(
            "linear_fp8 requires populated x_orig matching x_q shape when LoRA bypasses are present for " + prefix);
    }

    const std::string skey = find_fp8_scale_key(w, prefix);
    const auto& raw_w_scale = w.get(skey);
    const auto sit = w.validated_fp8_scales.find(prefix);
    const bool scale_already_valid = (sit != w.validated_fp8_scales.end() && sit->second.first == raw_w_scale.id());
    std::optional<Array> bias;
    if (w.has(prefix + ".bias")) {
        const auto& b = w.get(prefix + ".bias");
        if (b.ndim() != 1 || b.shape(0) != n) {
            throw std::runtime_error("linear_fp8 bias shape mismatch for " + prefix);
        }
        bias = b;
    }

    mx::Shape out_shape = qx.x_q.shape();
    out_shape.back() = n;
    if (rows == 0) {
        return mx::zeros(out_shape, out_dtype);
    }

    const Array a_2d = mx::reshape(qx.x_q, {rows, k});
    const mx::Dtype kernel_dtype = loras.empty() ? out_dtype : mx::float32;
    const bool use_apple11 = (mx::default_device() == mx::Device::gpu) && !fp8_ref_enabled() &&
                             vf::apple11_nax_available() && rows >= 64 && n >= 64 && (k % 128) == 0;

    Array y(0.0f);
    if (is_block) {
        const Array xs_2d = mx::reshape(qx.x_scale, {rows, k_blocks});
        const int n_blocks = (n + 127) / 128;
        const Array ws_2d = (raw_w_scale.dtype() == mx::float32 && raw_w_scale.ndim() == 2 &&
                             raw_w_scale.shape(0) == n_blocks && raw_w_scale.shape(1) == k_blocks)
                                ? raw_w_scale
                                : normalize_fp8_block128_scale(raw_w_scale, n, k, prefix);
        if (!scale_already_valid) {
            ensure_fp8_scale_positive_finite(ws_2d, prefix);
        }
        if (use_apple11) {
            y = vf::metal41::matmul_fp8_block128(a_2d, xs_2d, w_u8, ws_2d, bias, kernel_dtype);
        } else {
            const Array row_idx = mx::floor_divide(mx::arange(0, n, mx::int32), Array(128, mx::int32));
            const Array ws_rows = mx::take(ws_2d, row_idx, 0);
            Array acc = mx::zeros({rows, n}, mx::float32);
            for (int kb = 0; kb < k_blocks; ++kb) {
                const int k0 = kb * 128;
                const int k1 = std::min(k0 + 128, k);
                const Array a_blk = decode_fp8_e4m3fn_array(mx::slice(a_2d, {0, k0}, {rows, k1}));
                const Array w_blk = decode_fp8_e4m3fn_array(mx::slice(w_u8, {0, k0}, {n, k1}));
                const Array dot_blk = mx::matmul(a_blk, mx::transpose(w_blk));
                const Array xs_col = mx::slice(xs_2d, {0, kb}, {rows, kb + 1});
                const Array ws_row = mx::transpose(mx::slice(ws_rows, {0, kb}, {n, kb + 1}));
                acc = acc + dot_blk * (xs_col * ws_row);
            }
            if (bias.has_value()) {
                const Array b32 = bias->dtype() == mx::float32 ? *bias : mx::astype(*bias, mx::float32);
                acc = acc + b32;
            }
            y = acc;
        }
    } else {
        const Array xs_1d = mx::reshape(qx.x_scale, {rows});
        const Array ws_1d = (raw_w_scale.dtype() == mx::float32 && raw_w_scale.ndim() == 1 &&
                             raw_w_scale.shape(0) == n)
                                ? raw_w_scale
                                : normalize_weight_scale(raw_w_scale, n, prefix);
        if (!scale_already_valid) {
            ensure_fp8_scale_positive_finite(ws_1d, prefix);
        }
        if (use_apple11) {
            y = vf::metal41::matmul_fp8_scaled(a_2d, xs_1d, w_u8, ws_1d, bias, kernel_dtype);
        } else {
            const Array a_f32 = decode_fp8_e4m3fn_array(a_2d);
            const Array w_f32 = decode_fp8_e4m3fn_array(w_u8);
            const Array xs_col = mx::reshape(xs_1d, {rows, 1});
            y = (mx::matmul(a_f32, mx::transpose(w_f32)) * xs_col) * ws_1d;
            if (bias.has_value()) {
                const Array b32 = bias->dtype() == mx::float32 ? *bias : mx::astype(*bias, mx::float32);
                y = y + b32;
            }
        }
    }

    y = mx::reshape(y, out_shape);
    y = apply_lora_bypasses(y, qx.x_orig, loras, out_dtype);
    return y.dtype() == out_dtype ? y : mx::astype(y, out_dtype);
}

Array decode_fp4_e2m1fn_array(const Array& x_u8) {
    if (x_u8.dtype() != mx::uint8 || x_u8.ndim() < 1) {
        throw std::runtime_error("decode_fp4_e2m1fn_array requires uint8 input with rank >= 1");
    }
    mx::Shape out_shape = x_u8.shape();
    if (out_shape.back() > std::numeric_limits<int>::max() / 2) {
        throw std::runtime_error("decode_fp4_e2m1fn_array unpacked last dimension overflows int");
    }
    out_shape.back() *= 2;
    const size_t total_bytes = x_u8.size();
    if (total_bytes == 0) {
        return mx::zeros(out_shape, mx::float32);
    }
    if (total_bytes > static_cast<size_t>(std::numeric_limits<int32_t>::max()) / 2) {
        throw std::runtime_error("decode_fp4_e2m1fn_array element count exceeds INT32_MAX");
    }
    const Array xc = mx::contiguous(x_u8);
    if (mx::default_device() != mx::Device::gpu) {
        mx::eval(xc);
        const uint8_t* src = xc.data<uint8_t>();
        std::vector<float> dst(total_bytes * 2);
        for (size_t i = 0; i < total_bytes; ++i) {
            const uint8_t b = src[i];
            dst[i * 2] = vf::metal41::decode_fp4_e2m1fn(static_cast<uint8_t>(b & 0x0Fu));
            dst[i * 2 + 1] = vf::metal41::decode_fp4_e2m1fn(static_cast<uint8_t>((b >> 4) & 0x0Fu));
        }
        return Array(dst.data(), out_shape, mx::float32);
    }
    static const auto k_dec = vf::metal_kernel(
        "vf_decode_fp4_e2m1fn",
        {"x", "params"},
        {"out"},
        decode_fp4_e2m1fn_source,
        fp4_e2m1_metal_header,
        true);
    const int32_t lo = static_cast<int32_t>(total_bytes & 0xFFFFFFFFu);
    const int32_t hi = static_cast<int32_t>((total_bytes >> 32) & 0xFFFFFFFFu);
    const Array params({lo, hi}, mx::int32);
    const int tg = total_bytes < 256 ? static_cast<int>(total_bytes) : 256;
    const int grid = static_cast<int>(((total_bytes + static_cast<size_t>(tg) - 1) / static_cast<size_t>(tg)) *
                                      static_cast<size_t>(tg));
    const Array flat = mx::reshape(xc, {static_cast<int>(total_bytes)});
    const Array out_flat = k_dec(
        {flat, params},
        {{static_cast<int>(total_bytes * 2)}},
        {mx::float32},
        {grid, 1, 1},
        {tg, 1, 1},
        {},
        std::nullopt,
        false,
        {})[0];
    return mx::reshape(out_flat, out_shape);
}

Array decode_e8m0_array(const Array& e_u8) {
    if (e_u8.dtype() != mx::uint8) {
        throw std::runtime_error("decode_e8m0_array requires uint8 input");
    }
    const size_t total = e_u8.size();
    if (total == 0) {
        return mx::zeros(e_u8.shape(), mx::float32);
    }
    if (total > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::runtime_error("decode_e8m0_array element count exceeds INT32_MAX");
    }
    const Array ec = mx::contiguous(e_u8);
    if (mx::default_device() != mx::Device::gpu) {
        mx::eval(ec);
        const uint8_t* src = ec.data<uint8_t>();
        std::vector<float> dst(total);
        for (size_t i = 0; i < total; ++i) {
            dst[i] = vf::metal41::decode_e8m0(src[i]);
        }
        return Array(dst.data(), e_u8.shape(), mx::float32);
    }
    static const auto k_dec = vf::metal_kernel(
        "vf_decode_e8m0",
        {"x", "params"},
        {"out"},
        decode_e8m0_source,
        fp4_e2m1_metal_header,
        true);
    const int32_t lo = static_cast<int32_t>(total & 0xFFFFFFFFu);
    const int32_t hi = static_cast<int32_t>((total >> 32) & 0xFFFFFFFFu);
    const Array params({lo, hi}, mx::int32);
    const int tg = total < 256 ? static_cast<int>(total) : 256;
    const int grid = static_cast<int>(((total + static_cast<size_t>(tg) - 1) / static_cast<size_t>(tg)) *
                                      static_cast<size_t>(tg));
    const Array flat = mx::reshape(ec, {static_cast<int>(total)});
    const Array out_flat = k_dec(
        {flat, params},
        {{static_cast<int>(total)}},
        {mx::float32},
        {grid, 1, 1},
        {tg, 1, 1},
        {},
        std::nullopt,
        false,
        {})[0];
    return mx::reshape(out_flat, e_u8.shape());
}

Mxfp4QuantActivation quantize_mxfp4_block32(const Array& x) {
    if (x.ndim() < 1) {
        throw std::runtime_error("quantize_mxfp4_block32 requires rank >= 1");
    }
    const int k = x.shape(-1);
    if (k <= 0 || (k % 32) != 0) {
        throw std::runtime_error("quantize_mxfp4_block32 requires positive last dimension divisible by 32");
    }
    const int k_blocks = k / 32;
    const size_t rows_sz = x.size() / static_cast<size_t>(k);
    if (rows_sz > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
        static_cast<int64_t>(rows_sz) * k > std::numeric_limits<int32_t>::max()) {
        throw std::runtime_error("quantize_mxfp4_block32 element count exceeds INT32_MAX");
    }
    const int rows = static_cast<int>(rows_sz);
    mx::Shape qshape = x.shape();
    qshape.back() = k / 2;
    mx::Shape sshape = x.shape();
    sshape.back() = k_blocks;

    if (rows == 0) {
        Mxfp4QuantActivation out;
        out.x_q = mx::zeros(qshape, mx::uint8);
        out.x_scale = mx::zeros(sshape, mx::uint8);
        out.x_orig = x;
        return out;
    }

    if (mx::default_device() != mx::Device::gpu) {
        const Array xf = mx::contiguous(x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32));
        mx::eval(xf);
        const float* src = xf.data<float>();
        std::vector<uint8_t> qv(static_cast<size_t>(rows) * static_cast<size_t>(k / 2), 0);
        std::vector<uint8_t> sv(static_cast<size_t>(rows) * static_cast<size_t>(k_blocks), 0);
        for (int r = 0; r < rows; ++r) {
            const size_t rbase = static_cast<size_t>(r) * static_cast<size_t>(k);
            const size_t qbase = static_cast<size_t>(r) * static_cast<size_t>(k / 2);
            for (int kb = 0; kb < k_blocks; ++kb) {
                const int c0 = kb * 32;
                float amax = 0.0f;
                bool nf = false;
                for (int j = 0; j < 32; ++j) {
                    const float v = src[rbase + static_cast<size_t>(c0 + j)];
                    if (!std::isfinite(v)) {
                        nf = true;
                    } else {
                        amax = std::fmax(amax, std::fabs(v));
                    }
                }
                const uint8_t exp_u8 = nf ? uint8_t(0xFFu) : vf::metal41::encode_e8m0_from_amax(amax);
                sv[static_cast<size_t>(r) * static_cast<size_t>(k_blocks) + static_cast<size_t>(kb)] = exp_u8;
                if (!nf) {
                    for (int j = 0; j < 32; j += 2) {
                        const uint8_t lo = vf::metal41::encode_fp4_e2m1fn(
                            scale_by_inv_e8m0_host(src[rbase + static_cast<size_t>(c0 + j)], exp_u8));
                        const uint8_t hi = vf::metal41::encode_fp4_e2m1fn(
                            scale_by_inv_e8m0_host(src[rbase + static_cast<size_t>(c0 + j + 1)], exp_u8));
                        qv[qbase + static_cast<size_t>(kb * 16 + j / 2)] =
                            static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
                    }
                }
            }
        }
        Mxfp4QuantActivation out;
        out.x_q = Array(qv.data(), qshape, mx::uint8);
        out.x_scale = Array(sv.data(), sshape, mx::uint8);
        out.x_orig = x;
        return out;
    }

    const Array x_2d = mx::contiguous(mx::reshape(x, {rows, k}));
    const Array params({k, k_blocks}, mx::int32);
    static const auto k_qmx4 = vf::metal_kernel(
        "vf_quant_mxfp4_block32",
        {"x", "params"},
        {"out_q", "out_scale"},
        quantize_mxfp4_block32_source,
        fp4_e2m1_metal_header,
        true);
    auto outs = k_qmx4(
        {x_2d, params},
        {{rows, k / 2}, {rows, k_blocks}},
        {mx::uint8, mx::uint8},
        {k_blocks * 32, rows, 1},
        {32, 1, 1},
        {},
        std::nullopt,
        false,
        {});

    Mxfp4QuantActivation out;
    out.x_q = mx::reshape(outs[0], qshape);
    out.x_scale = mx::reshape(outs[1], sshape);
    out.x_orig = x;
    return out;
}

Array linear_mxfp4(const Mxfp4QuantActivation& qx, const Weights& w,
                   const std::string& prefix, mx::Dtype out_dtype,
                   std::span<const LoraBypass> loras) {
    const StorageKind kind = classify_layer(w, prefix);
    if (kind != StorageKind::Mxfp4) {
        throw std::runtime_error("Expected MXFP4 layer at " + prefix);
    }
    ensure_fp4_comfy_quant_valid(w, prefix, StorageKind::Mxfp4);
    const auto& w_u8 = w.get(prefix + ".weight");
    const int n = w_u8.shape(0);
    const int k_bytes = w_u8.shape(1);
    const int k = k_bytes * 2;
    if (qx.x_q.dtype() != mx::uint8 || qx.x_q.ndim() < 1 || qx.x_q.shape(-1) != k_bytes) {
        throw std::runtime_error("linear_mxfp4 x_q dtype/shape mismatch for " + prefix);
    }
    const size_t rows_sz = qx.x_q.size() / static_cast<size_t>(k_bytes);
    if (rows_sz > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
        static_cast<int64_t>(rows_sz) * k > std::numeric_limits<int32_t>::max() ||
        static_cast<int64_t>(n) * k > std::numeric_limits<int32_t>::max() ||
        static_cast<int64_t>(rows_sz) * n > std::numeric_limits<int32_t>::max()) {
        throw std::runtime_error("linear_mxfp4 matrix element count exceeds INT32_MAX for " + prefix);
    }
    const int rows = static_cast<int>(rows_sz);
    const int k_blocks = k / 32;
    if (qx.x_scale.dtype() != mx::uint8 || qx.x_scale.ndim() < 1 ||
        qx.x_scale.size() != static_cast<size_t>(rows) * static_cast<size_t>(k_blocks) ||
        (qx.x_scale.ndim() == qx.x_q.ndim() && qx.x_scale.shape(-1) != k_blocks)) {
        throw std::runtime_error("linear_mxfp4 x_scale dtype/shape mismatch for " + prefix);
    }
    if (!loras.empty()) {
        mx::Shape expected_orig = qx.x_q.shape();
        expected_orig.back() = k;
        if (qx.x_orig.shape() != expected_orig) {
            throw std::runtime_error(
                "linear_mxfp4 requires populated x_orig matching unpacked shape when LoRA bypasses are present for " +
                prefix);
        }
    }

    const auto& ws_u8 = w.get(prefix + ".weight_scale");
    const auto sit = w.validated_fp4_scales.find(prefix);
    const bool scale_already_valid =
        (sit != w.validated_fp4_scales.end() && sit->second == ws_u8.id());
    if (!scale_already_valid) {
        ensure_mxfp4_scale_valid(ws_u8, prefix);
    }

    std::optional<Array> bias;
    if (w.has(prefix + ".bias")) {
        const auto& b = w.get(prefix + ".bias");
        if (b.ndim() != 1 || b.shape(0) != n) {
            throw std::runtime_error("linear_mxfp4 bias shape mismatch for " + prefix);
        }
        bias = b;
    }

    mx::Shape out_shape = qx.x_q.shape();
    out_shape.back() = n;
    if (rows == 0) {
        return mx::zeros(out_shape, out_dtype);
    }

    const Array a_2d = mx::reshape(qx.x_q, {rows, k_bytes});
    const Array xs_2d = mx::reshape(qx.x_scale, {rows, k_blocks});
    const mx::Dtype kernel_dtype = loras.empty() ? out_dtype : mx::float32;
    const bool use_apple11 = (mx::default_device() == mx::Device::gpu) && !fp4_ref_enabled() &&
                             vf::apple11_nax_available() && rows >= 64 && n >= 64 && (k % 256) == 0;

    Array y(0.0f);
    if (use_apple11) {
        y = vf::metal41::matmul_mxfp4_block32(a_2d, xs_2d, w_u8, ws_u8, bias, kernel_dtype);
    } else {
        const Array a_f32 = decode_fp4_e2m1fn_array(a_2d);
        const Array w_f32 = decode_fp4_e2m1fn_array(w_u8);
        const Array xs_f32 = decode_e8m0_array(xs_2d);
        const Array ws_f32 = decode_e8m0_array(ws_u8);
        const Array a_deq = mx::reshape(
            mx::reshape(a_f32, {rows, k_blocks, 32}) * mx::expand_dims(xs_f32, -1), {rows, k});
        const Array w_deq = mx::reshape(
            mx::reshape(w_f32, {n, k_blocks, 32}) * mx::expand_dims(ws_f32, -1), {n, k});
        y = mx::matmul(a_deq, mx::transpose(w_deq));
        if (bias.has_value()) {
            const Array b32 = bias->dtype() == mx::float32 ? *bias : mx::astype(*bias, mx::float32);
            y = y + b32;
        }
    }

    y = mx::reshape(y, out_shape);
    y = apply_lora_bypasses(y, qx.x_orig, loras, out_dtype);
    return y.dtype() == out_dtype ? y : mx::astype(y, out_dtype);
}

Array linear_auto(const Array& x, const Weights& w, const std::string& prefix,
                  std::span<const LoraBypass> loras) {
    return linear_auto_shared(x, nullptr, w, prefix, loras);
}

Array linear_auto_shared(const Array& x, const RotatedQuantActivation* shared_qx,
                         const Weights& w, const std::string& prefix,
                         std::span<const LoraBypass> loras) {
    const StorageKind kind = classify_layer(w, prefix);
    if (kind == StorageKind::Int8ConvRot) {
        if (shared_qx != nullptr) {
            return linear_w8a8(*shared_qx, w, prefix, x.dtype(), loras);
        }
        const auto qx = rotate_quantize_h256(x);
        return linear_w8a8(qx, w, prefix, x.dtype(), loras);
    }
    if (kind == StorageKind::Fp8Scaled || kind == StorageKind::Fp8PerRow || kind == StorageKind::Fp8Block128) {
        const auto& wt = w.get(prefix + ".weight");
        const int n = wt.shape(0);
        const int k = wt.shape(1);
        const size_t rows = (k > 0) ? (x.size() / static_cast<size_t>(k)) : 0;
        const bool use_quantized_act =
            fp8_ref_enabled() ||
            (mx::default_device() == mx::Device::gpu && vf::apple11_nax_available() &&
             rows >= 64 && n >= 64 && (k % 128) == 0);
        if (!use_quantized_act) {
            return linear_fp8_dequant_act_high_prec(x, w, prefix, kind, loras);
        }
        const auto qx = (kind == StorageKind::Fp8Block128) ? quantize_fp8_block128(x) : quantize_fp8_per_row(x);
        return linear_fp8(qx, w, prefix, x.dtype(), loras);
    }
    if (kind == StorageKind::Mxfp4) {
        const auto& wt = w.get(prefix + ".weight");
        const int n = wt.shape(0);
        const int k = wt.shape(1) * 2;
        const size_t rows = (k > 0) ? (x.size() / static_cast<size_t>(k)) : 0;
        const bool use_quantized_act =
            fp4_ref_enabled() ||
            (mx::default_device() == mx::Device::gpu && vf::apple11_nax_available() &&
             rows >= 64 && n >= 64 && (k % 256) == 0);
        if (!use_quantized_act) {
            return linear_mxfp4_high_prec(x, w, prefix, loras);
        }
        const auto qx = quantize_mxfp4_block32(x);
        return linear_mxfp4(qx, w, prefix, x.dtype(), loras);
    }
    if (kind == StorageKind::Nvfp4) {
        return linear_nvfp4_high_prec(x, w, prefix, loras);
    }
    Array dense = w.linear(x, prefix);
    if (w.has(prefix + ".bias")) {
        const auto& b = w.get(prefix + ".bias");
        dense = dense + (b.dtype() == dense.dtype() ? b : mx::astype(b, dense.dtype()));
    }
    return apply_lora_bypasses(dense, x, loras, dense.dtype());
}

} // namespace vf::image_proj
