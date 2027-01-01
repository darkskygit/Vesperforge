#pragma once

// Sparse NoPE MQA attention, UE8M0 FP8 KV cache (528 B/tok/layer), and
// ReLU FP8 Lightning Indexer (LayerNorm, no RoPE, 132 B/tok/layer, topk=2048).
// Reuses UE8M0/E4M3 quantization helpers from deepseek41_attention.hpp,
// capacity growth from kv_capacity.hpp, and MXFP8 GEMV from dsv41_mxfp8_gemv.hpp.

#include "deepseek41_attention.hpp"
#include "dsv41_mxfp8_gemv.hpp"
#include "kv_capacity.hpp"
#include "metal_kernel.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vf::nemochonk::dsa {

namespace mx = mlx::core;
using Array = mx::array;

inline constexpr int kHeadDim = 256;
inline constexpr int kKvGroupSize = 32;
inline constexpr int kKvScaleBytes = kHeadDim / kKvGroupSize;        // 8
inline constexpr int kKvPlaneBytes = kHeadDim + kKvScaleBytes;       // 264
inline constexpr int kKvTotalBytesPerToken = 2 * kKvPlaneBytes;      // 528
inline constexpr int kIndexerHeadDim = 128;
inline constexpr int kIndexerScaleBytes = kIndexerHeadDim / kKvGroupSize; // 4
inline constexpr int kIndexerKeyBytes = kIndexerHeadDim + kIndexerScaleBytes; // 132
inline constexpr int kDefaultTopK = 2048;
inline constexpr float kDefaultAttnScale = 0.0625f; // 1 / sqrt(256)
inline constexpr float kDefaultLayerNormEps = 1e-6f;

struct DsaAttnConfig {
    int num_heads = 16;            // 16 (Nano) or 32 (Flash)
    int num_kv_heads = 1;
    int head_dim = kHeadDim;
    float scale = kDefaultAttnScale;
    int split_k = 1;               // 1 for exact single-split, or 8/16 for Flash-Decoding
};

// VESPERFORGE_NEMOCHONK_DSA_PREFILL_NAX=0 disables Metal 4 NAX prefill indexer.
inline bool dsa_prefill_nax_enabled() {
    const char* env = std::getenv("VESPERFORGE_NEMOCHONK_DSA_PREFILL_NAX");
    return !(env != nullptr && env[0] == '0' && env[1] == '\0');
}

// VESPERFORGE_NEMOCHONK_DSA_BATCH_DECODE=0 selects serial per-lane DSA decode for A/B runs.
inline bool dsa_batch_decode_enabled() {
    const char* env = std::getenv("VESPERFORGE_NEMOCHONK_DSA_BATCH_DECODE");
    return !(env != nullptr && env[0] == '0' && env[1] == '\0');
}

inline std::atomic<uint64_t> dsa_batch_decode_calls{0};

inline Array dsa_slab_grow_prefix(const Array& old, int copy_len, int next_cap, int dim) {
    const mx::Shape shape{next_cap, dim};
    if (copy_len <= 0) {
        return mx::zeros(shape, mx::uint8);
    }
    if (mx::default_device() == mx::Device::gpu &&
        old.dtype() == mx::uint8 && old.ndim() == 2 &&
        old.shape(0) >= copy_len && old.shape(1) == dim &&
        copy_len <= next_cap) {
        static const auto kernel = vf::metal_kernel(
            "vf_nemochonk_dsa_slab_grow", {"old_bytes", "params"}, {"out"}, R"(
            const uint2 p = thread_position_in_grid.xy;
            const uint col = p.x * VecBytes;
            const uint row = p.y;
            const uint copy_len = uint(params[0]);
            const uint capacity = uint(params[1]);
            const uint dim = uint(params[2]);
            if (row >= capacity || col >= dim) return;
            const size_t dst_off = size_t(row) * size_t(dim) + size_t(col);
            device uchar* dst = out + dst_off;
            if constexpr (VecBytes == 4) {
                uint bits = 0u;
                if (row < copy_len) {
                    const long stride = old_bytes_strides[1];
                    const device uchar* src =
                        old_bytes + long(row) * old_bytes_strides[0] + long(col) * stride;
                    if (stride == 1 && (reinterpret_cast<uintptr_t>(src) & 3u) == 0u) {
                        bits = *reinterpret_cast<const device uint*>(src);
                    } else {
                        bits = uint(src[0]) |
                               (uint(src[stride]) << 8) |
                               (uint(src[2 * stride]) << 16) |
                               (uint(src[3 * stride]) << 24);
                    }
                }
                *reinterpret_cast<device uint*>(dst) = bits;
            } else {
                uchar bit = uchar(0);
                if (row < copy_len) {
                    const long i = long(row) * old_bytes_strides[0] + long(col) * old_bytes_strides[1];
                    bit = old_bytes[i];
                }
                *dst = bit;
            }
        )", "", false);
        const int vec_bytes = (dim % 4 == 0) ? 4 : 1;
        const int columns = dim / vec_bytes;
        const int tg_x = std::min(columns, 128);
        const int tg_y = std::min(next_cap, std::max(1, 256 / tg_x));
        const std::array<int32_t, 4> meta{copy_len, next_cap, dim, 0};
        const Array params(meta.data(), {4}, mx::int32);
        return kernel({old, params}, {shape}, {mx::uint8},
                      {columns, next_cap, 1}, {tg_x, tg_y, 1},
                      {{"VecBytes", vec_bytes}}, std::nullopt, false, {})[0];
    }
    Array next = mx::zeros(shape, mx::uint8);
    return mx::slice_update(next, mx::slice(old, {0, 0}, {copy_len, dim}), {0, 0}, {copy_len, dim});
}

// Dynamically grown UE8M0 FP8 KV and Indexer K cache with no fixed context cap.
struct DsaKvCache {
    Array k_cache;     // [capacity, 264] uint8
    Array v_cache;     // [capacity, 264] uint8
    Array idx_k_cache; // [capacity, 132] uint8
    int capacity = 0;
    int length = 0;

    DsaKvCache()
        : k_cache(mx::zeros({0, kKvPlaneBytes}, mx::uint8)),
          v_cache(mx::zeros({0, kKvPlaneBytes}, mx::uint8)),
          idx_k_cache(mx::zeros({0, kIndexerKeyBytes}, mx::uint8)) {}

    void ensure_capacity(int needed, int limit = 0) {
        if (needed <= capacity) return;
        const int next_cap = vf::kv_capacity(needed, limit);
        const int copy_len = std::min(length, capacity);

        Array new_k = dsa_slab_grow_prefix(k_cache, copy_len, next_cap, kKvPlaneBytes);
        Array new_v = dsa_slab_grow_prefix(v_cache, copy_len, next_cap, kKvPlaneBytes);
        Array new_ik = dsa_slab_grow_prefix(idx_k_cache, copy_len, next_cap, kIndexerKeyBytes);

        // Materialize the new slabs, drop the old ones, and flush the buffer cache immediately.
        mx::eval({new_k, new_v, new_ik});
        k_cache = std::move(new_k);
        v_cache = std::move(new_v);
        idx_k_cache = std::move(new_ik);
        capacity = next_cap;
        mx::synchronize();
        mx::clear_cache();
    }
};

inline constexpr const char* kDsaMetalHeader = R"metal(
inline uchar nc_dsa_ue8m0_from_amax(float amax) {
    #pragma clang fp reassociate(off) contract(off)
    if (!(amax > 0.0f)) return uchar(0u);
    if (amax < 0x1.0p-100f) {
        const int shifted = int(dsv41_f32_ceil_pow2_ue8m0(ldexp(amax, 16) * (1.0f / 448.0f))) - 16;
        return uchar(clamp(shifted, 0, 254));
    }
    return dsv41_f32_ceil_pow2_ue8m0(amax * (1.0f / 448.0f));
}

inline float nc_dsa_ue8m0_to_f32(uchar b) {
    if (b == 0u) return as_type<float>(0x00400000u);
    if (b == 0xFFu) return as_type<float>(0x7FC00000u);
    return as_type<float>(uint(b) << 23);
}

inline float nc_dsa_dequant_e4m3_ue8m0(uchar e4m3_b, uchar sc_u8) {
    #pragma clang fp reassociate(off) contract(off)
    if (sc_u8 == 0xFFu) return NAN;
    const float v = dsv41_e4m3fn_to_f32(e4m3_b);
    return (sc_u8 == 0u) ? ldexp(v, -127) : (v * as_type<float>(uint(sc_u8) << 23));
}

inline uint nc_dsa_f32_to_desc_key(float score) {
    if (score == 0.0f) score = 0.0f;
    const uint bits = as_type<uint>(score);
    const uint ord = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return ~ord;
}

inline float nc_dsa_desc_key_to_f32(uint key) {
    const uint ord = ~key;
    const uint bits = (ord & 0x80000000u) ? (ord ^ 0x80000000u) : ~ord;
    return as_type<float>(bits);
}

inline bool nc_dsa_key16_is_finite(ushort k16) {
    return k16 >= 0x0080u && k16 <= 0xFF7Fu;
}

inline bool nc_dsa_bf16_norm_unsafe(float x, bfloat bx) {
    const float ax = fabs(x);
    return (float(bx) != x) || (ax > 0.0f && ax < 0x1.0p-62f) || (ax > 0x1.0p60f);
}

inline float nc_dsa_key_delta_bound(
    const device uchar* k_cache,
    uint p,
    uint cap,
    float coeff,
    float delta_q) {
    if (p >= cap) return 0.0f;
    const uint sc4 = *(const device uint*)(k_cache + size_t(p) * 132u + 128u);
    const uint b0 = sc4 & 0xFFu;
    const uint b1 = (sc4 >> 8) & 0xFFu;
    const uint b2 = (sc4 >> 16) & 0xFFu;
    const uint b3 = sc4 >> 24;
    if (b0 > 190u || b1 > 190u || b2 > 190u || b3 > 190u) return delta_q;
    const float s0 = as_type<float>(max(b0, 64u) << 23);
    const float s1 = as_type<float>(max(b1, 64u) << 23);
    const float s2 = as_type<float>(max(b2, 64u) << 23);
    const float s3 = as_type<float>(max(b3, 64u) << 23);
    const float sum_sq = ((s0 * s0 + s1 * s1) + s2 * s2) + s3 * s3;
    if (!isfinite(sum_sq)) return delta_q;
    const float dp = coeff * (2535.0f * sqrt(sum_sq));
    return isfinite(dp) ? min(delta_q, dp) : delta_q;
}

constant uint kDsaHiBins = 2048u;
constant uint kDsaZeroBin = 1963u;
constant uint kDsaNegInfBin = 2028u;

inline uint nc_dsa_hi_bin(uint key) {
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
        return kDsaZeroBin;
    }
    if (key < 0xFF800000u) {
        return 1964u + ((key - 0x80000000u) >> 25);
    }
    if (key == 0xFF800000u) {
        return kDsaNegInfBin;
    }
    return 2029u;
}

inline void nc_dsa_hi_bin_range(uint bin, thread uint& lo, thread uint& hi) {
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
    if (bin < kDsaZeroBin) {
        lo = 0x47000000u + ((bin - 1906u) << 24);
        hi = (bin == 1962u) ? 0x7FFFFFFEu : (lo | 0xFFFFFFu);
        return;
    }
    if (bin == kDsaZeroBin) {
        lo = 0x7FFFFFFFu;
        hi = 0x7FFFFFFFu;
        return;
    }
    if (bin < kDsaNegInfBin) {
        lo = 0x80000000u + ((bin - 1964u) << 25);
        hi = (bin == 2027u) ? 0xFF7FFFFFu : (lo | 0x1FFFFFFu);
        return;
    }
    if (bin == kDsaNegInfBin) {
        lo = 0xFF800000u;
        hi = 0xFF800000u;
        return;
    }
    lo = 0xFF800001u;
    hi = 0xFFFFFFFFu;
}

inline float4 nc_dsa_load_f4(const device float* p) {
    return float4(*(const device packed_float4*)p);
}

inline float4 nc_dsa_load_f4(const constant float* p) {
    return float4(*(const constant packed_float4*)p);
}

inline ushort4 nc_dsa_load_u16x4(const device ushort* p) {
    return ushort4(*(const device packed_ushort4*)p);
}

inline uint nc_dsa_load_u32(const device uchar* p) {
    return *(const device uint*)p;
}

inline uint nc_dsa_load_u32(const constant uchar* p) {
    return *(const constant uint*)p;
}

inline float4 nc_dsa_dequant_lut4(uint pk, uchar sc_u8, const threadgroup float* lut) {
    #pragma clang fp reassociate(off) contract(off)
    if (uchar(sc_u8 - 1u) < 254u) {
        const float sc = as_type<float>(uint(sc_u8) << 23);
        return float4(
            lut[pk & 0xFFu] * sc,
            lut[(pk >> 8) & 0xFFu] * sc,
            lut[(pk >> 16) & 0xFFu] * sc,
            lut[pk >> 24] * sc);
    }
    if (sc_u8 == 0xFFu) {
        return float4(NAN);
    }
    return float4(
        ldexp(lut[pk & 0xFFu], -127),
        ldexp(lut[(pk >> 8) & 0xFFu], -127),
        ldexp(lut[(pk >> 16) & 0xFFu], -127),
        ldexp(lut[pk >> 24], -127));
}

inline float4 nc_dsa_dequant_clut4(uint pk, uchar sc_u8, constant float* lut) {
    #pragma clang fp reassociate(off) contract(off)
    if (uchar(sc_u8 - 1u) < 254u) {
        const float sc = as_type<float>(uint(sc_u8) << 23);
        return float4(
            lut[pk & 0xFFu] * sc,
            lut[(pk >> 8) & 0xFFu] * sc,
            lut[(pk >> 16) & 0xFFu] * sc,
            lut[pk >> 24] * sc);
    }
    if (sc_u8 == 0xFFu) {
        return float4(NAN);
    }
    return float4(
        ldexp(lut[pk & 0xFFu], -127),
        ldexp(lut[(pk >> 8) & 0xFFu], -127),
        ldexp(lut[(pk >> 16) & 0xFFu], -127),
        ldexp(lut[pk >> 24], -127));
}

inline void nc_dsa_bitonic_sort_u32(
    threadgroup uint* arr, uint sort_n, uint tid, uint tg_size) {
    const uint half_n = sort_n >> 1;
    for (uint k = 2u; k <= sort_n; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            const uint low_mask = j - 1u;
            for (uint p = tid; p < half_n; p += tg_size) {
                const uint i = ((p & ~low_mask) << 1) | (p & low_mask);
                const uint ixj = i | j;
                const uint a = arr[i];
                const uint b = arr[ixj];
                const uint ka = a & 0x7FFFFFFFu;
                const uint kb = b & 0x7FFFFFFFu;
                const bool ascending = ((i & k) == 0u);
                if (ascending ? (ka > kb) : (ka < kb)) {
                    arr[i] = b;
                    arr[ixj] = a;
                }
            }
            if (j <= 32u && (j > 1u || k <= 32u)) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void nc_dsa_bitonic_sort_atomic(
    threadgroup atomic_uint* arr, uint sort_n, uint tid, uint tg_size) {
    const uint half_n = sort_n >> 1;
    for (uint k = 2u; k <= sort_n; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            const uint low_mask = j - 1u;
            for (uint p = tid; p < half_n; p += tg_size) {
                const uint i = ((p & ~low_mask) << 1) | (p & low_mask);
                const uint ixj = i | j;
                const uint a = atomic_load_explicit(&arr[i], memory_order_relaxed);
                const uint b = atomic_load_explicit(&arr[ixj], memory_order_relaxed);
                const uint ka = a & 0x7FFFFFFFu;
                const uint kb = b & 0x7FFFFFFFu;
                const bool ascending = ((i & k) == 0u);
                if (ascending ? (ka > kb) : (ka < kb)) {
                    atomic_store_explicit(&arr[i], b, memory_order_relaxed);
                    atomic_store_explicit(&arr[ixj], a, memory_order_relaxed);
                }
            }
            if (j <= 32u && (j > 1u || k <= 32u)) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint H_IDX>
inline float nc_dsa_exact_score_key_sg(
    const threadgroup float* q_sram,
    const threadgroup float* w_sram,
    const device uchar* k_cache,
    constant float* lut,
    uint p,
    int pq,
    int vis_score,
    float score_scale,
    uint lane) {
    #pragma clang fp reassociate(off) contract(off)
    if (int(p) >= vis_score || int(p) > pq) {
        return -INFINITY;
    }
    const auto kp = k_cache + size_t(p) * 132u;
    const uint d = lane * 4u;
    const float4 kv = nc_dsa_dequant_clut4(
        nc_dsa_load_u32(kp + d), kp[128u + (lane >> 3)], lut);
    float total = 0.0f;
    #pragma unroll
    for (uint h = 0u; h < H_IDX; ++h) {
        const float4 qv = *(const threadgroup float4*)(&q_sram[h * 128u + d]);
        float dot = ((qv.x * kv.x + qv.y * kv.y) + qv.z * kv.z) + qv.w * kv.w;
        dot = dot + simd_shuffle_xor(dot, 1u);
        dot = dot + simd_shuffle_xor(dot, 2u);
        dot = dot + simd_shuffle_xor(dot, 4u);
        dot = dot + simd_shuffle_xor(dot, 8u);
        dot = dot + simd_shuffle_xor(dot, 16u);
        total = total + w_sram[h] * ((dot > 0.0f) ? dot : 0.0f);
    }
    return total * score_scale;
}

inline float nc_dsa_exact_score_key_h4_reg(
    const thread float4 q_reg[4][4],
    const threadgroup float* w_sram,
    const device uchar* k_cache,
    constant float* lut,
    uint p,
    int pq,
    int vis_score,
    float score_scale,
    uint c_base,
    uint g_idx) {
    #pragma clang fp reassociate(off) contract(off)
    if (int(p) >= vis_score || int(p) > pq) return -INFINITY;
    const auto kp = k_cache + size_t(p) * 132u;
    const uchar sc_k = kp[128u + g_idx];
    const float4 kv0 = nc_dsa_dequant_clut4(nc_dsa_load_u32(kp + c_base + 0u), sc_k, lut);
    const float4 kv1 = nc_dsa_dequant_clut4(nc_dsa_load_u32(kp + c_base + 4u), sc_k, lut);
    const float4 kv2 = nc_dsa_dequant_clut4(nc_dsa_load_u32(kp + c_base + 8u), sc_k, lut);
    const float4 kv3 = nc_dsa_dequant_clut4(nc_dsa_load_u32(kp + c_base + 12u), sc_k, lut);
    float total = 0.0f;
    #pragma unroll
    for (uint h = 0u; h < 4u; ++h) {
        const float l0 = ((q_reg[h][0].x * kv0.x + q_reg[h][0].y * kv0.y) + q_reg[h][0].z * kv0.z) + q_reg[h][0].w * kv0.w;
        const float l1 = ((q_reg[h][1].x * kv1.x + q_reg[h][1].y * kv1.y) + q_reg[h][1].z * kv1.z) + q_reg[h][1].w * kv1.w;
        const float l2 = ((q_reg[h][2].x * kv2.x + q_reg[h][2].y * kv2.y) + q_reg[h][2].z * kv2.z) + q_reg[h][2].w * kv2.w;
        const float l3 = ((q_reg[h][3].x * kv3.x + q_reg[h][3].y * kv3.y) + q_reg[h][3].z * kv3.z) + q_reg[h][3].w * kv3.w;
        float dot = (l0 + l1) + (l2 + l3);
        dot = dot + simd_shuffle_xor(dot, 1u);
        dot = dot + simd_shuffle_xor(dot, 2u);
        dot = dot + simd_shuffle_xor(dot, 4u);
        total = total + w_sram[h] * ((dot > 0.0f) ? dot : 0.0f);
    }
    return total * score_scale;
}

inline float nc_dsa_exact_score_key_h8_reg(
    const thread float4 q_reg[8][2],
    const threadgroup float* w_sram,
    const device uchar* k_cache,
    constant float* lut,
    uint p,
    int pq,
    int vis_score,
    float score_scale,
    uint c_base,
    uint g_idx) {
    #pragma clang fp reassociate(off) contract(off)
    if (int(p) >= vis_score || int(p) > pq) return -INFINITY;
    const auto kp = k_cache + size_t(p) * 132u;
    const uchar sc_k = kp[128u + g_idx];
    const float4 kv0 = nc_dsa_dequant_clut4(nc_dsa_load_u32(kp + c_base + 0u), sc_k, lut);
    const float4 kv1 = nc_dsa_dequant_clut4(nc_dsa_load_u32(kp + c_base + 4u), sc_k, lut);
    float total = 0.0f;
    #pragma unroll
    for (uint h = 0u; h < 8u; ++h) {
        const float l0 = ((q_reg[h][0].x * kv0.x + q_reg[h][0].y * kv0.y) + q_reg[h][0].z * kv0.z) + q_reg[h][0].w * kv0.w;
        const float l1 = ((q_reg[h][1].x * kv1.x + q_reg[h][1].y * kv1.y) + q_reg[h][1].z * kv1.z) + q_reg[h][1].w * kv1.w;
        float dot = l0 + l1;
        dot = dot + simd_shuffle_xor(dot, 1u);
        dot = dot + simd_shuffle_xor(dot, 2u);
        dot = dot + simd_shuffle_xor(dot, 4u);
        dot = dot + simd_shuffle_xor(dot, 8u);
        total = total + w_sram[h] * ((dot > 0.0f) ? dot : 0.0f);
    }
    return total * score_scale;
}
)metal";

inline std::string dsa_metal_header() {
    static const std::string cached = []() {
        std::string h = std::string(vf::dsv41::quant::kQuantMetalHeader) + kDsaMetalHeader;
        h += "\nconstant float kDsaE4m3Lut[256] = {\n";
        for (int i = 0; i < 256; ++i) {
            const float v = vf::dsv41::quant::e4m3fn_to_f32(static_cast<uint8_t>(i));
            if (std::isnan(v)) {
                h += "NAN";
            } else {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%.9a", v);
                h += buf;
                h += "f";
            }
            if (i != 255) h += ", ";
            if ((i & 7) == 7) h += "\n";
        }
        h += "};\n";
        return h;
    }();
    return cached;
}

inline std::string dsa_nax_metal_header() {
    static const std::string cached = []() {
        std::string h = dsa_metal_header();
        h += "\n#if __METAL_VERSION__ >= 400\n"
             "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
             "using namespace mpp::tensor_ops;\n"
             "#endif\n";
        return h;
    }();
    return cached;
}

inline uint8_t host_ue8m0_from_amax(float amax) {
    if (!(amax > 0.0f)) return 0u;
    if (amax < 0x1.0p-100f) {
        const int shifted = static_cast<int>(
            vf::dsv41::quant::f32_ceil_pow2_ue8m0(std::ldexp(amax, 16) * (1.0f / 448.0f))) - 16;
        return static_cast<uint8_t>(std::clamp(shifted, 0, 254));
    }
    return vf::dsv41::quant::f32_ceil_pow2_ue8m0(amax * (1.0f / 448.0f));
}

inline float host_ue8m0_to_f32(uint8_t b) {
    if (b == 0u) return std::bit_cast<float>(0x00400000u);
    if (b == 0xFFu) return std::bit_cast<float>(0x7FC00000u);
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 23);
}

// Fused KV quantize kernel: packs BF16 K [N, 256] and V [N, 256] into
// two [N, 264] uint8 planes (528 B/tok/layer total) with 0 threadgroup barriers.
inline std::pair<Array, Array> vf_nemochonk_dsa_write_kv_ue8m0(const Array& k_in, const Array& v_in) {
    if (k_in.ndim() != 2 || v_in.ndim() != 2 ||
        k_in.shape(0) != v_in.shape(0) ||
        k_in.shape(1) != kHeadDim || v_in.shape(1) != kHeadDim) {
        throw std::invalid_argument("vf_nemochonk_dsa_write_kv_ue8m0 expects [N, 256] K and V");
    }
    const int n = k_in.shape(0);
    if (n == 0) {
        return {mx::zeros({0, kKvPlaneBytes}, mx::uint8), mx::zeros({0, kKvPlaneBytes}, mx::uint8)};
    }

    static const auto kernel = vf::metal_kernel(
        "vf_nemochonk_dsa_write_kv_ue8m0",
        {"k_in", "v_in"},
        {"k_out", "v_out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint plane = threadgroup_position_in_grid.x;
        const uint tok = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        const uint N = uint(k_in_shape[0]);
        if (tok >= N || plane >= 2u) return;

        const auto src = ((plane == 0u) ? k_in : v_in) + size_t(tok) * 256u;
        device uchar* dst = ((plane == 0u) ? k_out : v_out) + size_t(tok) * 264u;

        // 32 lanes cover 256 dims (8 dims per lane, 4 lanes per 32-dim UE8M0 group).
        const uint g = lane >> 2;
        const uint sub = lane & 3u;
        const uint col = g * 32u + sub * 8u;

        float vals[8];
        float amax = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const float v = float(src[col + i]);
            vals[i] = v;
            amax = max(amax, fabs(v));
        }
        amax = max(amax, simd_shuffle_xor(amax, 1u));
        amax = max(amax, simd_shuffle_xor(amax, 2u));

        const uchar sc_u8 = nc_dsa_ue8m0_from_amax(amax);
        const int exp_shift = 127 - int(sc_u8);

        ulong packed8 = 0ul;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const float q = clamp(ldexp(vals[i], exp_shift), -448.0f, 448.0f);
            const uchar b = dsv41_f32_to_e4m3fn(q);
            packed8 |= (ulong(b) << (i * 8u));
        }
        *(device ulong*)(dst + col) = packed8;
        if (sub == 0u) {
            dst[256u + g] = sc_u8;
        }
        )metal",
        dsa_metal_header());

    Array kc = mx::contiguous(k_in.dtype() == mx::bfloat16 ? k_in : mx::astype(k_in, mx::bfloat16));
    Array vc = mx::contiguous(v_in.dtype() == mx::bfloat16 ? v_in : mx::astype(v_in, mx::bfloat16));
    auto outs = kernel({kc, vc},
                       {{n, kKvPlaneBytes}, {n, kKvPlaneBytes}},
                       {mx::uint8, mx::uint8},
                       {64, n, 1}, {32, 1, 1}, {}, std::nullopt, false, {});
    return {outs[0], outs[1]};
}

// Pack [R, 128] BF16/FP32 into [R, 132] uint8 (128 FP8 E4M3 + 4 UE8M0 scales) with 0 barriers.
inline Array vf_nemochonk_dsa_pack_128_ue8m0(const Array& x) {
    if (x.ndim() < 2 || x.shape(-1) != kIndexerHeadDim) {
        throw std::invalid_argument("vf_nemochonk_dsa_pack_128_ue8m0 expects last dim == 128");
    }
    const int rows = static_cast<int>(x.size() / static_cast<size_t>(kIndexerHeadDim));
    mx::Shape out_shape = x.shape();
    out_shape.back() = kIndexerKeyBytes;
    if (rows == 0) {
        return mx::zeros(out_shape, mx::uint8);
    }

    static const auto kernel = vf::metal_kernel(
        "vf_nemochonk_dsa_pack_128_ue8m0",
        {"x"},
        {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint row = threadgroup_position_in_grid.x;
        const uint lane = thread_index_in_simdgroup;
        const auto src = x + size_t(row) * 128u;
        device uchar* dst = out + size_t(row) * 132u;

        // 32 lanes cover 128 dims (4 dims per lane, 8 lanes per 32-dim UE8M0 group).
        const uint g = lane >> 3;
        const uint sub = lane & 7u;
        const uint col = g * 32u + sub * 4u;

        float vals[4];
        float amax = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const float v = float(src[col + i]);
            vals[i] = v;
            amax = max(amax, fabs(v));
        }
        amax = max(amax, simd_shuffle_xor(amax, 1u));
        amax = max(amax, simd_shuffle_xor(amax, 2u));
        amax = max(amax, simd_shuffle_xor(amax, 4u));

        const uchar sc_u8 = nc_dsa_ue8m0_from_amax(amax);
        const int exp_shift = 127 - int(sc_u8);

        uint packed4 = 0u;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const float q = clamp(ldexp(vals[i], exp_shift), -448.0f, 448.0f);
            const uchar b = dsv41_f32_to_e4m3fn(q);
            packed4 |= (uint(b) << (i * 8u));
        }
        *(device uint*)(dst + col) = packed4;
        if (sub == 0u) {
            dst[128u + g] = sc_u8;
        }
        )metal",
        dsa_metal_header());

    Array xc = mx::contiguous(mx::reshape(x, {rows, kIndexerHeadDim}));
    Array packed = kernel({xc}, {{rows, kIndexerKeyBytes}}, {mx::uint8},
                          {rows * 32, 1, 1}, {32, 1, 1},
                          {{"X", xc.dtype()}}, std::nullopt, false, {})[0];
    return mx::reshape(packed, out_shape);
}

// Reference CPU UE8M0 FP8 packer for D in {128, 256}.
inline Array dsa_pack_ue8m0_ref(const Array& x) {
    Array xf = mx::contiguous(mx::astype(x, mx::float32));
    mx::eval(xf);
    const int dim = xf.shape(-1);
    const int groups = dim / kKvGroupSize;
    const int stride = dim + groups;
    const int rows = static_cast<int>(xf.size() / static_cast<size_t>(dim));
    const float* src = xf.data<float>();
    std::vector<uint8_t> out(static_cast<size_t>(rows) * static_cast<size_t>(stride));

    for (int r = 0; r < rows; ++r) {
        const float* row_src = src + static_cast<size_t>(r) * dim;
        uint8_t* row_dst = out.data() + static_cast<size_t>(r) * stride;
        for (int g = 0; g < groups; ++g) {
            float amax = 0.0f;
            for (int j = 0; j < kKvGroupSize; ++j) {
                amax = std::max(amax, std::fabs(row_src[g * kKvGroupSize + j]));
            }
            const uint8_t sc_u8 = host_ue8m0_from_amax(amax);
            const int exp_shift = 127 - static_cast<int>(sc_u8);
            row_dst[dim + g] = sc_u8;
            for (int j = 0; j < kKvGroupSize; ++j) {
                const float q = std::clamp(std::ldexp(row_src[g * kKvGroupSize + j], exp_shift),
                                           -448.0f, 448.0f);
                row_dst[g * kKvGroupSize + j] = vf::dsv41::quant::f32_to_e4m3fn(q);
            }
        }
    }
    mx::Shape out_shape = x.shape();
    out_shape.back() = stride;
    return Array(out.data(), out_shape, mx::uint8);
}

// Reference CPU UE8M0 FP8 unpacker to FP32.
inline Array dsa_unpack_ue8m0_ref(const Array& packed, int dim) {
    Array pc = mx::contiguous(packed);
    mx::eval(pc);
    const int groups = dim / kKvGroupSize;
    const int stride = dim + groups;
    const int rows = static_cast<int>(pc.size() / static_cast<size_t>(stride));
    const uint8_t* src = pc.data<uint8_t>();
    std::vector<float> out(static_cast<size_t>(rows) * static_cast<size_t>(dim));
    for (int r = 0; r < rows; ++r) {
        const uint8_t* row_src = src + static_cast<size_t>(r) * stride;
        float* row_dst = out.data() + static_cast<size_t>(r) * dim;
        for (int g = 0; g < groups; ++g) {
            const float sc = host_ue8m0_to_f32(row_src[dim + g]);
            for (int j = 0; j < kKvGroupSize; ++j) {
                row_dst[g * kKvGroupSize + j] =
                    vf::dsv41::quant::e4m3fn_to_f32(row_src[g * kKvGroupSize + j]) * sc;
            }
        }
    }
    mx::Shape out_shape = packed.shape();
    out_shape.back() = dim;
    return Array(out.data(), out_shape, mx::float32);
}

// Reference LayerNorm in FP32.
inline Array dsa_layernorm_ref(
    const Array& x,
    const Array& weight,
    const Array& bias,
    float eps = kDefaultLayerNormEps) {
    Array xf = mx::astype(x, mx::float32);
    Array wf = mx::astype(weight, mx::float32);
    Array bf = mx::astype(bias, mx::float32);
    Array mean = mx::mean(xf, -1, true);
    Array diff = xf - mean;
    Array var = mx::mean(mx::square(diff), -1, true);
    Array out = diff * mx::rsqrt(var + Array(eps)) * wf + bf;
    return mx::astype(out, mx::bfloat16);
}

// Fused LayerNorm with mean subtraction, variance, weight, and bias (eps = 1e-6).
inline Array vf_nemochonk_layernorm_bf16(
    const Array& x,
    const Array& weight,
    const Array& bias,
    float eps = kDefaultLayerNormEps) {
    if (x.ndim() != 2 || weight.ndim() != 1 || bias.ndim() != 1 ||
        x.shape(1) <= 0 || weight.shape(0) != x.shape(1) || bias.shape(0) != x.shape(1)) {
        throw std::invalid_argument("vf_nemochonk_layernorm_bf16 invalid shapes");
    }
    const int rows = x.shape(0);
    const int dim = x.shape(1);
    if (rows == 0) {
        return mx::zeros({0, dim}, mx::bfloat16);
    }
    if (mx::default_device() != mx::Device::gpu || dim < 16 || (dim % 4) != 0) {
        return dsa_layernorm_ref(x, weight, bias, eps);
    }

    static const auto kernel = vf::metal_kernel(
        "vf_nemochonk_layernorm_bf16",
        {"x", "w", "b", "eps_buf"},
        {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint row = threadgroup_position_in_grid.x;
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint rows = uint(x_shape[0]);
        const uint D = uint(x_shape[1]);
        const uint TG = threads_per_threadgroup.x;
        if (row >= rows) return;

        const size_t base = size_t(row) * size_t(D);
        float sum = 0.0f;
        for (uint col = tid * 4u; col < D; col += TG * 4u) {
            const float4 v = float4(*(const device packed_bfloat4*)(x + base + col));
            sum = (((sum + v.x) + v.y) + v.z) + v.w;
        }
        sum = simd_sum(sum);
        // Broadcast through scratch[8] so variance write to scratch[sg] has no WAR race.
        threadgroup float scratch[9];
        if (lane == 0u) scratch[sg] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint num_sg = TG / 32u;
        if (sg == 0u) {
            float s = (lane < num_sg) ? scratch[lane] : 0.0f;
            s = simd_sum(s);
            if (lane == 0u) scratch[8] = s * (1.0f / float(D));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float mean = scratch[8];

        float var_sum = 0.0f;
        for (uint col = tid * 4u; col < D; col += TG * 4u) {
            const float4 v = float4(*(const device packed_bfloat4*)(x + base + col)) - mean;
            const float4 sq = v * v;
            var_sum = (((var_sum + sq.x) + sq.y) + sq.z) + sq.w;
        }
        var_sum = simd_sum(var_sum);
        if (lane == 0u) scratch[sg] = var_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float s = (lane < num_sg) ? scratch[lane] : 0.0f;
            s = simd_sum(s);
            if (lane == 0u) scratch[8] = metal::precise::rsqrt(s * (1.0f / float(D)) + eps_buf[0]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = scratch[8];

        for (uint col = tid * 4u; col < D; col += TG * 4u) {
            const float4 v = float4(*(const device packed_bfloat4*)(x + base + col));
            const float4 wv = float4(*(const device packed_bfloat4*)(w + col));
            const float4 bv = float4(*(const device packed_bfloat4*)(b + col));
            const float4 o = ((v - mean) * inv) * wv + bv;
            *(device packed_bfloat4*)(out + base + col) =
                packed_bfloat4(bfloat16_t(o.x), bfloat16_t(o.y), bfloat16_t(o.z), bfloat16_t(o.w));
        }
        )metal");

    const int tg = (dim <= 256) ? 32 : 256;
    auto as_bf16 = [](const Array& a) {
        return mx::contiguous(a.dtype() == mx::bfloat16 ? a : mx::astype(a, mx::bfloat16));
    };
    Array eps_buf(&eps, {1}, mx::float32);
    return kernel({as_bf16(x), as_bf16(weight), as_bf16(bias), eps_buf},
                  {{rows, dim}}, {mx::bfloat16},
                  {rows * tg, 1, 1}, {tg, 1, 1}, {}, std::nullopt, false, {})[0];
}

inline constexpr int kDsaTopkCapSlots = 16384;
inline constexpr int kDsaTopkMultiTgMinVis = 8192;

inline int dsa_topk_num_segments(int q_len, int max_vis) {
    int s = (q_len == 1) ? (max_vis >= 65536 ? 64 : 32)
                         : (q_len == 2 ? 32 : 16);
    if (max_vis > s * 8192) {
        s = std::min(128, (max_vis + 8191) / 8192);
    }
    return std::max(1, s);
}

inline int dsa_topk_seg_span(int max_vis, int num_segs) {
    const int raw = (max_vis + num_segs - 1) / num_segs;
    return ((raw + 3) / 4) * 4;
}

// ReLU FP8 Lightning Indexer scorer.
// Uses register direct dequantization with an E4M3 LUT for small query batches and
// 32-row query tiling with shared key SRAM for larger prefill tiles.
inline Array vf_nemochonk_dsa_indexer_score_metal(
    const Array& q_idx_fp8,    // [Q, H_idx, 132] uint8
    const Array& w_idx,        // [Q, H_idx] FP32 or BF16
    const Array& idx_k_cache,  // [capacity, 132] uint8
    const Array& pos_q,        // [Q] int32 (causal position, visible = pos_q + 1)
    int max_vis,
    bool force_single_row = false) {
    if (q_idx_fp8.ndim() != 3 || q_idx_fp8.shape(2) != kIndexerKeyBytes ||
        w_idx.ndim() != 2 || idx_k_cache.ndim() != 2 ||
        idx_k_cache.shape(1) != kIndexerKeyBytes || pos_q.ndim() != 1) {
        throw std::invalid_argument("vf_nemochonk_dsa_indexer_score_metal invalid ranks or byte strides");
    }
    const int q_len = q_idx_fp8.shape(0);
    const int h_idx = q_idx_fp8.shape(1);
    if (q_len <= 0 || max_vis <= 0 || idx_k_cache.shape(0) <= 0 || (h_idx != 4 && h_idx != 8) ||
        w_idx.shape(0) != q_len || w_idx.shape(1) != h_idx || pos_q.shape(0) != q_len) {
        throw std::invalid_argument("vf_nemochonk_dsa_indexer_score_metal invalid shapes");
    }

    static const auto single_kernel_h4 = vf::metal_kernel(
        "vf_nemochonk_dsa_indexer_score_h4_metal",
        {"q_fp8", "w_idx", "k_cache", "pos_q", "dims", "scale_buf"},
        {"scores"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint tile = threadgroup_position_in_grid.x;
        const uint q = threadgroup_position_in_grid.y;
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;

        const uint Q = uint(dims[0]);
        const uint MAX_VIS = uint(dims[1]);
        const uint CAP = uint(dims[2]);
        if (q >= Q) return;

        threadgroup float e4m3_lut[256];
        e4m3_lut[tid] = dsv41_e4m3fn_to_f32(uchar(tid));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int pq = pos_q[q];
        const int vis = min(pq + 1, int(CAP));
        const uint tile_base = tile * 128u;
        const float score_scale = scale_buf[0];

        const uint sub = lane & 7u;
        const uint key_in_tg = sg * 4u + (lane >> 3);
        const uint c_base = sub * 16u;
        const uint g_idx = sub >> 1;

        float4 q_reg[4][4];
        float w_reg[4];
        #pragma unroll
        for (uint h = 0u; h < 4u; ++h) {
            const auto qp = q_fp8 + (size_t(q) * 4u + h) * 132u;
            const uchar sc_q = qp[128u + g_idx];
            q_reg[h][0] = nc_dsa_dequant_lut4(nc_dsa_load_u32(qp + c_base + 0u), sc_q, e4m3_lut);
            q_reg[h][1] = nc_dsa_dequant_lut4(nc_dsa_load_u32(qp + c_base + 4u), sc_q, e4m3_lut);
            q_reg[h][2] = nc_dsa_dequant_lut4(nc_dsa_load_u32(qp + c_base + 8u), sc_q, e4m3_lut);
            q_reg[h][3] = nc_dsa_dequant_lut4(nc_dsa_load_u32(qp + c_base + 12u), sc_q, e4m3_lut);
            w_reg[h] = w_idx[size_t(q) * 4u + h];
        }

        device float* row_scores = scores + size_t(q) * MAX_VIS;
        for (uint kt = key_in_tg; kt < 128u; kt += 32u) {
            const uint s = tile_base + kt;
            if (s >= MAX_VIS) break;
            const bool valid = (int(s) < vis) && (int(s) <= pq);
            if (!valid) {
                if (sub == 0u) row_scores[s] = -INFINITY;
                continue;
            }
            const auto kp = k_cache + size_t(s) * 132u;
            const uchar sc_k = kp[128u + g_idx];
            const float4 kv0 = nc_dsa_dequant_lut4(nc_dsa_load_u32(kp + c_base + 0u), sc_k, e4m3_lut);
            const float4 kv1 = nc_dsa_dequant_lut4(nc_dsa_load_u32(kp + c_base + 4u), sc_k, e4m3_lut);
            const float4 kv2 = nc_dsa_dequant_lut4(nc_dsa_load_u32(kp + c_base + 8u), sc_k, e4m3_lut);
            const float4 kv3 = nc_dsa_dequant_lut4(nc_dsa_load_u32(kp + c_base + 12u), sc_k, e4m3_lut);
            float total = 0.0f;
            #pragma unroll
            for (uint h = 0u; h < 4u; ++h) {
                const float l0 = ((q_reg[h][0].x * kv0.x + q_reg[h][0].y * kv0.y) + q_reg[h][0].z * kv0.z) + q_reg[h][0].w * kv0.w;
                const float l1 = ((q_reg[h][1].x * kv1.x + q_reg[h][1].y * kv1.y) + q_reg[h][1].z * kv1.z) + q_reg[h][1].w * kv1.w;
                const float l2 = ((q_reg[h][2].x * kv2.x + q_reg[h][2].y * kv2.y) + q_reg[h][2].z * kv2.z) + q_reg[h][2].w * kv2.w;
                const float l3 = ((q_reg[h][3].x * kv3.x + q_reg[h][3].y * kv3.y) + q_reg[h][3].z * kv3.z) + q_reg[h][3].w * kv3.w;
                float dot = (l0 + l1) + (l2 + l3);
                dot = dot + simd_shuffle_xor(dot, 1u);
                dot = dot + simd_shuffle_xor(dot, 2u);
                dot = dot + simd_shuffle_xor(dot, 4u);
                total = total + w_reg[h] * ((dot > 0.0f) ? dot : 0.0f);
            }
            if (sub == 0u) row_scores[s] = total * score_scale;
        }
        )metal",
        dsa_metal_header());

    static const auto single_kernel_h8 = vf::metal_kernel(
        "vf_nemochonk_dsa_indexer_score_h8_metal",
        {"q_fp8", "w_idx", "k_cache", "pos_q", "dims", "scale_buf"},
        {"scores"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint tile = threadgroup_position_in_grid.x;
        const uint q = threadgroup_position_in_grid.y;
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;

        const uint Q = uint(dims[0]);
        const uint MAX_VIS = uint(dims[1]);
        const uint CAP = uint(dims[2]);
        if (q >= Q) return;

        threadgroup float e4m3_lut[256];
        e4m3_lut[tid] = dsv41_e4m3fn_to_f32(uchar(tid));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int pq = pos_q[q];
        const int vis = min(pq + 1, int(CAP));
        const uint tile_base = tile * 128u;
        const float score_scale = scale_buf[0];

        const uint sub = lane & 15u;
        const uint key_in_tg = sg * 2u + (lane >> 4);
        const uint c_base = sub * 8u;
        const uint g_idx = sub >> 2;

        float4 q_reg[8][2];
        float w_reg[8];
        #pragma unroll
        for (uint h = 0u; h < 8u; ++h) {
            const auto qp = q_fp8 + (size_t(q) * 8u + h) * 132u;
            const uchar sc_q = qp[128u + g_idx];
            q_reg[h][0] = nc_dsa_dequant_lut4(nc_dsa_load_u32(qp + c_base + 0u), sc_q, e4m3_lut);
            q_reg[h][1] = nc_dsa_dequant_lut4(nc_dsa_load_u32(qp + c_base + 4u), sc_q, e4m3_lut);
            w_reg[h] = w_idx[size_t(q) * 8u + h];
        }

        device float* row_scores = scores + size_t(q) * MAX_VIS;
        for (uint kt = key_in_tg; kt < 128u; kt += 16u) {
            const uint s = tile_base + kt;
            if (s >= MAX_VIS) break;
            const bool valid = (int(s) < vis) && (int(s) <= pq);
            if (!valid) {
                if (sub == 0u) row_scores[s] = -INFINITY;
                continue;
            }
            const auto kp = k_cache + size_t(s) * 132u;
            const uchar sc_k = kp[128u + g_idx];
            const float4 kv0 = nc_dsa_dequant_lut4(nc_dsa_load_u32(kp + c_base + 0u), sc_k, e4m3_lut);
            const float4 kv1 = nc_dsa_dequant_lut4(nc_dsa_load_u32(kp + c_base + 4u), sc_k, e4m3_lut);
            float total = 0.0f;
            #pragma unroll
            for (uint h = 0u; h < 8u; ++h) {
                const float l0 = ((q_reg[h][0].x * kv0.x + q_reg[h][0].y * kv0.y) + q_reg[h][0].z * kv0.z) + q_reg[h][0].w * kv0.w;
                const float l1 = ((q_reg[h][1].x * kv1.x + q_reg[h][1].y * kv1.y) + q_reg[h][1].z * kv1.z) + q_reg[h][1].w * kv1.w;
                float dot = l0 + l1;
                dot = dot + simd_shuffle_xor(dot, 1u);
                dot = dot + simd_shuffle_xor(dot, 2u);
                dot = dot + simd_shuffle_xor(dot, 4u);
                dot = dot + simd_shuffle_xor(dot, 8u);
                total = total + w_reg[h] * ((dot > 0.0f) ? dot : 0.0f);
            }
            if (sub == 0u) row_scores[s] = total * score_scale;
        }
        )metal",
        dsa_metal_header());

    // Q-tiled kernels sharing one 32-key k_sram load across up to 32 query rows.
    static const auto qtile_kernel_h4 = vf::metal_kernel(
        "vf_nemochonk_dsa_indexer_score_qtile32_h4_metal",
        {"q_fp8", "w_idx", "k_cache", "pos_q", "dims", "scale_buf"},
        {"scores"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        constexpr uint BQ = 32u;
        const uint tile = threadgroup_position_in_grid.x;
        const uint q_group = threadgroup_position_in_grid.y;
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;

        const uint Q = uint(dims[0]);
        const uint MAX_VIS = uint(dims[1]);
        const uint CAP = uint(dims[2]);
        const uint q_base = q_group * BQ;
        if (q_base >= Q) return;
        const uint q_end = min(q_base + BQ, Q);
        const uint tile_base = tile * 32u;
        const uint k_cnt = (tile_base < MAX_VIS) ? min(32u, MAX_VIS - tile_base) : 0u;
        if (k_cnt == 0u) return;
        const float score_scale = scale_buf[0];

        int group_max_vis = 0;
        for (uint qr = q_base; qr < q_end; ++qr) {
            const int pq_r = pos_q[qr];
            const int vis_r = min(pq_r + 1, int(CAP));
            group_max_vis = max(group_max_vis, vis_r);
        }

        if (int(tile_base) >= group_max_vis) {
            const uint rows = q_end - q_base;
            const uint total_cells = rows * k_cnt;
            for (uint idx = tid; idx < total_cells; idx += 256u) {
                const uint r = idx / k_cnt;
                const uint kt = idx - r * k_cnt;
                scores[size_t(q_base + r) * MAX_VIS + tile_base + kt] = -INFINITY;
            }
            return;
        }

        threadgroup float k_sram[32][128];
        for (uint u = tid; u < 32u * 32u; u += 256u) {
            const uint t = u >> 5;
            const uint c4 = u & 31u;
            const uint d = c4 * 4u;
            const int slot = int(tile_base + t);
            float4 kv = float4(0.0f);
            if (slot >= 0 && slot < group_max_vis && slot < int(MAX_VIS)) {
                const auto kp = k_cache + size_t(slot) * 132u;
                kv = nc_dsa_dequant_clut4(
                    nc_dsa_load_u32(kp + d), kp[128u + (c4 >> 3)], kDsaE4m3Lut);
            }
            *(threadgroup float4*)(&k_sram[t][d]) = kv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint sub = lane & 7u;
        const uint k_sub = lane >> 3;
        const uint c_base = sub * 16u;
        const uint g_idx = sub >> 1;

        for (uint q_row = q_base + sg; q_row < q_end; q_row += 8u) {
            const int pq = pos_q[q_row];
            const int vis = min(pq + 1, int(CAP));
            float4 q_reg[4][4];
            float w_reg[4];
            #pragma unroll
            for (uint h = 0u; h < 4u; ++h) {
                const auto qp = q_fp8 + (size_t(q_row) * 4u + h) * 132u;
                const uchar sc_q = qp[128u + g_idx];
                q_reg[h][0] = nc_dsa_dequant_clut4(nc_dsa_load_u32(qp + c_base + 0u), sc_q, kDsaE4m3Lut);
                q_reg[h][1] = nc_dsa_dequant_clut4(nc_dsa_load_u32(qp + c_base + 4u), sc_q, kDsaE4m3Lut);
                q_reg[h][2] = nc_dsa_dequant_clut4(nc_dsa_load_u32(qp + c_base + 8u), sc_q, kDsaE4m3Lut);
                q_reg[h][3] = nc_dsa_dequant_clut4(nc_dsa_load_u32(qp + c_base + 12u), sc_q, kDsaE4m3Lut);
                w_reg[h] = w_idx[size_t(q_row) * 4u + h];
            }
            device float* row_out = scores + size_t(q_row) * MAX_VIS + tile_base;
            for (uint kt_base = 0u; kt_base < k_cnt; kt_base += 4u) {
                const uint kt = kt_base + k_sub;
                if (kt >= k_cnt) continue;
                const int s = int(tile_base + kt);
                if (s >= vis || s > pq) {
                    if (sub == 0u) row_out[kt] = -INFINITY;
                    continue;
                }
                const float4 kv0 = *(const threadgroup float4*)(&k_sram[kt][c_base + 0u]);
                const float4 kv1 = *(const threadgroup float4*)(&k_sram[kt][c_base + 4u]);
                const float4 kv2 = *(const threadgroup float4*)(&k_sram[kt][c_base + 8u]);
                const float4 kv3 = *(const threadgroup float4*)(&k_sram[kt][c_base + 12u]);
                float total = 0.0f;
                #pragma unroll
                for (uint h = 0u; h < 4u; ++h) {
                    const float l0 = ((q_reg[h][0].x * kv0.x + q_reg[h][0].y * kv0.y) + q_reg[h][0].z * kv0.z) + q_reg[h][0].w * kv0.w;
                    const float l1 = ((q_reg[h][1].x * kv1.x + q_reg[h][1].y * kv1.y) + q_reg[h][1].z * kv1.z) + q_reg[h][1].w * kv1.w;
                    const float l2 = ((q_reg[h][2].x * kv2.x + q_reg[h][2].y * kv2.y) + q_reg[h][2].z * kv2.z) + q_reg[h][2].w * kv2.w;
                    const float l3 = ((q_reg[h][3].x * kv3.x + q_reg[h][3].y * kv3.y) + q_reg[h][3].z * kv3.z) + q_reg[h][3].w * kv3.w;
                    float dot = (l0 + l1) + (l2 + l3);
                    dot = dot + simd_shuffle_xor(dot, 1u);
                    dot = dot + simd_shuffle_xor(dot, 2u);
                    dot = dot + simd_shuffle_xor(dot, 4u);
                    total = total + w_reg[h] * ((dot > 0.0f) ? dot : 0.0f);
                }
                if (sub == 0u) row_out[kt] = total * score_scale;
            }
        }
        )metal",
        dsa_metal_header());

    static const auto qtile_kernel_h8 = vf::metal_kernel(
        "vf_nemochonk_dsa_indexer_score_qtile32_h8_metal",
        {"q_fp8", "w_idx", "k_cache", "pos_q", "dims", "scale_buf"},
        {"scores"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        constexpr uint BQ = 32u;
        const uint tile = threadgroup_position_in_grid.x;
        const uint q_group = threadgroup_position_in_grid.y;
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;

        const uint Q = uint(dims[0]);
        const uint MAX_VIS = uint(dims[1]);
        const uint CAP = uint(dims[2]);
        const uint q_base = q_group * BQ;
        if (q_base >= Q) return;
        const uint q_end = min(q_base + BQ, Q);
        const uint tile_base = tile * 32u;
        const uint k_cnt = (tile_base < MAX_VIS) ? min(32u, MAX_VIS - tile_base) : 0u;
        if (k_cnt == 0u) return;
        const float score_scale = scale_buf[0];

        int group_max_vis = 0;
        for (uint qr = q_base; qr < q_end; ++qr) {
            const int pq_r = pos_q[qr];
            const int vis_r = min(pq_r + 1, int(CAP));
            group_max_vis = max(group_max_vis, vis_r);
        }

        if (int(tile_base) >= group_max_vis) {
            const uint rows = q_end - q_base;
            const uint total_cells = rows * k_cnt;
            for (uint idx = tid; idx < total_cells; idx += 256u) {
                const uint r = idx / k_cnt;
                const uint kt = idx - r * k_cnt;
                scores[size_t(q_base + r) * MAX_VIS + tile_base + kt] = -INFINITY;
            }
            return;
        }

        threadgroup float k_sram[32][128];
        for (uint u = tid; u < 32u * 32u; u += 256u) {
            const uint t = u >> 5;
            const uint c4 = u & 31u;
            const uint d = c4 * 4u;
            const int slot = int(tile_base + t);
            float4 kv = float4(0.0f);
            if (slot >= 0 && slot < group_max_vis && slot < int(MAX_VIS)) {
                const auto kp = k_cache + size_t(slot) * 132u;
                kv = nc_dsa_dequant_clut4(
                    nc_dsa_load_u32(kp + d), kp[128u + (c4 >> 3)], kDsaE4m3Lut);
            }
            *(threadgroup float4*)(&k_sram[t][d]) = kv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint sub = lane & 15u;
        const uint k_sub = lane >> 4;
        const uint c_base = sub * 8u;
        const uint g_idx = sub >> 2;

        for (uint q_row = q_base + sg; q_row < q_end; q_row += 8u) {
            const int pq = pos_q[q_row];
            const int vis = min(pq + 1, int(CAP));
            float4 q_reg[8][2];
            float w_reg[8];
            #pragma unroll
            for (uint h = 0u; h < 8u; ++h) {
                const auto qp = q_fp8 + (size_t(q_row) * 8u + h) * 132u;
                const uchar sc_q = qp[128u + g_idx];
                q_reg[h][0] = nc_dsa_dequant_clut4(nc_dsa_load_u32(qp + c_base + 0u), sc_q, kDsaE4m3Lut);
                q_reg[h][1] = nc_dsa_dequant_clut4(nc_dsa_load_u32(qp + c_base + 4u), sc_q, kDsaE4m3Lut);
                w_reg[h] = w_idx[size_t(q_row) * 8u + h];
            }
            device float* row_out = scores + size_t(q_row) * MAX_VIS + tile_base;
            for (uint kt_base = 0u; kt_base < k_cnt; kt_base += 2u) {
                const uint kt = kt_base + k_sub;
                if (kt >= k_cnt) continue;
                const int s = int(tile_base + kt);
                if (s >= vis || s > pq) {
                    if (sub == 0u) row_out[kt] = -INFINITY;
                    continue;
                }
                const float4 kv0 = *(const threadgroup float4*)(&k_sram[kt][c_base + 0u]);
                const float4 kv1 = *(const threadgroup float4*)(&k_sram[kt][c_base + 4u]);
                float total = 0.0f;
                #pragma unroll
                for (uint h = 0u; h < 8u; ++h) {
                    const float l0 = ((q_reg[h][0].x * kv0.x + q_reg[h][0].y * kv0.y) + q_reg[h][0].z * kv0.z) + q_reg[h][0].w * kv0.w;
                    const float l1 = ((q_reg[h][1].x * kv1.x + q_reg[h][1].y * kv1.y) + q_reg[h][1].z * kv1.z) + q_reg[h][1].w * kv1.w;
                    float dot = l0 + l1;
                    dot = dot + simd_shuffle_xor(dot, 1u);
                    dot = dot + simd_shuffle_xor(dot, 2u);
                    dot = dot + simd_shuffle_xor(dot, 4u);
                    dot = dot + simd_shuffle_xor(dot, 8u);
                    total = total + w_reg[h] * ((dot > 0.0f) ? dot : 0.0f);
                }
                if (sub == 0u) row_out[kt] = total * score_scale;
            }
        }
        )metal",
        dsa_metal_header());

    const std::array<int32_t, 3> dims_host = {q_len, max_vis, idx_k_cache.shape(0)};
    const float score_scale = 1.0f / std::sqrt(static_cast<float>(kIndexerHeadDim * h_idx));
    Array dims(dims_host.data(), {3}, mx::int32);
    Array scale_buf(&score_scale, {1}, mx::float32);
    Array q_in = mx::contiguous(q_idx_fp8);
    Array w_in = mx::contiguous(w_idx.dtype() == mx::float32 ? w_idx : mx::astype(w_idx, mx::float32));
    Array k_in = mx::contiguous(idx_k_cache);
    Array p_in = mx::contiguous(pos_q.dtype() == mx::int32 ? pos_q : mx::astype(pos_q, mx::int32));

    if (!force_single_row && q_len >= 4) {
        const int tiles = (max_vis + 31) / 32;
        const int q_groups = (q_len + 31) / 32;
        const auto& qk = (h_idx == 4) ? qtile_kernel_h4 : qtile_kernel_h8;
        return qk(
            {q_in, w_in, k_in, p_in, dims, scale_buf},
            {{q_len, max_vis}},
            {mx::float32},
            {tiles * 256, q_groups, 1}, {256, 1, 1},
            {}, std::nullopt, false, {})[0];
    }

    const int tiles = (max_vis + 127) / 128;
    const auto& sk = (h_idx == 4) ? single_kernel_h4 : single_kernel_h8;
    return sk(
        {q_in, w_in, k_in, p_in, dims, scale_buf},
        {{q_len, max_vis}},
        {mx::float32},
        {tiles * 256, q_len, 1}, {256, 1, 1},
        {}, std::nullopt, false, {})[0];
}

// Fused decode scorer and segmented coarse histogram producer.
// Emits scores [Q, max_vis] and per-segment 2048-bin histograms [Q, S, 2048].
inline std::pair<Array, Array> vf_nemochonk_dsa_indexer_score_and_hist_metal(
    const Array& q_idx_fp8,    // [Q, H_idx, 132] uint8
    const Array& w_idx,        // [Q, H_idx] FP32 or BF16
    const Array& idx_k_cache,  // [capacity, 132] uint8
    const Array& pos_q,        // [Q] int32
    const Array& vis_lens,     // [Q] int32
    int max_vis,
    int num_segs,
    int seg_span) {
    const int q_len = q_idx_fp8.shape(0);
    const int h_idx = q_idx_fp8.shape(1);

    static const auto kernel_h4 = vf::metal_kernel(
        "vf_nemochonk_dsa_indexer_score_and_hist_h4_metal",
        {"q_fp8", "w_idx", "k_cache", "pos_q", "vis_lens", "dims", "scale_buf"},
        {"scores", "part_hist"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint q = threadgroup_position_in_grid.x;
        const uint seg = threadgroup_position_in_grid.y;
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;

        const uint Q = uint(dims[0]);
        const uint MAX_VIS = uint(dims[1]);
        const uint CAP = uint(dims[2]);
        const uint S = uint(dims[3]);
        const uint SEG_SPAN = uint(dims[4]);
        if (q >= Q || seg >= S) return;

        threadgroup float e4m3_lut[256];
        threadgroup atomic_uint local_hist[2048];
        e4m3_lut[tid] = dsv41_e4m3fn_to_f32(uchar(tid));
        for (uint b = tid; b < 2048u; b += 256u) {
            atomic_store_explicit(&local_hist[b], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int pq = pos_q[q];
        const int vis_score = min(pq + 1, int(CAP));
        const uint vis_topk = min(uint(max(vis_lens[q], 0)), MAX_VIS);
        const float score_scale = scale_buf[0];

        const uint sub = lane & 7u;
        const uint key_in_tg = sg * 4u + (lane >> 3);
        const uint c_base = sub * 16u;
        const uint g_idx = sub >> 1;

        float4 q_reg[4][4];
        float w_reg[4];
        #pragma unroll
        for (uint h = 0u; h < 4u; ++h) {
            const auto qp = q_fp8 + (size_t(q) * 4u + h) * 132u;
            const uchar sc_q = qp[128u + g_idx];
            q_reg[h][0] = nc_dsa_dequant_lut4(nc_dsa_load_u32(qp + c_base + 0u), sc_q, e4m3_lut);
            q_reg[h][1] = nc_dsa_dequant_lut4(nc_dsa_load_u32(qp + c_base + 4u), sc_q, e4m3_lut);
            q_reg[h][2] = nc_dsa_dequant_lut4(nc_dsa_load_u32(qp + c_base + 8u), sc_q, e4m3_lut);
            q_reg[h][3] = nc_dsa_dequant_lut4(nc_dsa_load_u32(qp + c_base + 12u), sc_q, e4m3_lut);
            w_reg[h] = w_idx[size_t(q) * 4u + h];
        }

        const uint seg_start = min(seg * SEG_SPAN, MAX_VIS);
        const uint seg_stop = min(seg_start + SEG_SPAN, MAX_VIS);
        const uint valid_end = (pq < 0) ? 0u : min(seg_stop, uint(min(vis_score, pq + 1)));
        device float* row_scores = scores + size_t(q) * MAX_VIS;

        for (uint s = seg_start + key_in_tg; s < seg_stop; s += 32u) {
            float sc_val = -INFINITY;
            if (s < valid_end) {
                const auto kp = k_cache + size_t(s) * 132u;
                const uchar sc_k = kp[128u + g_idx];
                const float4 kv0 = nc_dsa_dequant_lut4(nc_dsa_load_u32(kp + c_base + 0u), sc_k, e4m3_lut);
                const float4 kv1 = nc_dsa_dequant_lut4(nc_dsa_load_u32(kp + c_base + 4u), sc_k, e4m3_lut);
                const float4 kv2 = nc_dsa_dequant_lut4(nc_dsa_load_u32(kp + c_base + 8u), sc_k, e4m3_lut);
                const float4 kv3 = nc_dsa_dequant_lut4(nc_dsa_load_u32(kp + c_base + 12u), sc_k, e4m3_lut);
                float total = 0.0f;
                #pragma unroll
                for (uint h = 0u; h < 4u; ++h) {
                    const float l0 = ((q_reg[h][0].x * kv0.x + q_reg[h][0].y * kv0.y) + q_reg[h][0].z * kv0.z) + q_reg[h][0].w * kv0.w;
                    const float l1 = ((q_reg[h][1].x * kv1.x + q_reg[h][1].y * kv1.y) + q_reg[h][1].z * kv1.z) + q_reg[h][1].w * kv1.w;
                    const float l2 = ((q_reg[h][2].x * kv2.x + q_reg[h][2].y * kv2.y) + q_reg[h][2].z * kv2.z) + q_reg[h][2].w * kv2.w;
                    const float l3 = ((q_reg[h][3].x * kv3.x + q_reg[h][3].y * kv3.y) + q_reg[h][3].z * kv3.z) + q_reg[h][3].w * kv3.w;
                    float dot = (l0 + l1) + (l2 + l3);
                    dot = dot + simd_shuffle_xor(dot, 1u);
                    dot = dot + simd_shuffle_xor(dot, 2u);
                    dot = dot + simd_shuffle_xor(dot, 4u);
                    total = total + w_reg[h] * ((dot > 0.0f) ? dot : 0.0f);
                }
                sc_val = total * score_scale;
            }
            if (sub == 0u) {
                row_scores[s] = sc_val;
                if (s < vis_topk) {
                    atomic_fetch_add_explicit(
                        &local_hist[nc_dsa_hi_bin(nc_dsa_f32_to_desc_key(sc_val))], 1u, memory_order_relaxed);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        device uint* dst_hist = part_hist + (size_t(q) * size_t(S) + size_t(seg)) * 2048u;
        for (uint b = tid; b < 2048u; b += 256u) {
            dst_hist[b] = atomic_load_explicit(&local_hist[b], memory_order_relaxed);
        }
        )metal",
        dsa_metal_header());

    static const auto kernel_h8 = vf::metal_kernel(
        "vf_nemochonk_dsa_indexer_score_and_hist_h8_metal",
        {"q_fp8", "w_idx", "k_cache", "pos_q", "vis_lens", "dims", "scale_buf"},
        {"scores", "part_hist"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint q = threadgroup_position_in_grid.x;
        const uint seg = threadgroup_position_in_grid.y;
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;

        const uint Q = uint(dims[0]);
        const uint MAX_VIS = uint(dims[1]);
        const uint CAP = uint(dims[2]);
        const uint S = uint(dims[3]);
        const uint SEG_SPAN = uint(dims[4]);
        if (q >= Q || seg >= S) return;

        threadgroup float e4m3_lut[256];
        threadgroup atomic_uint local_hist[2048];
        e4m3_lut[tid] = dsv41_e4m3fn_to_f32(uchar(tid));
        for (uint b = tid; b < 2048u; b += 256u) {
            atomic_store_explicit(&local_hist[b], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int pq = pos_q[q];
        const int vis_score = min(pq + 1, int(CAP));
        const uint vis_topk = min(uint(max(vis_lens[q], 0)), MAX_VIS);
        const float score_scale = scale_buf[0];

        const uint sub = lane & 15u;
        const uint key_in_tg = sg * 2u + (lane >> 4);
        const uint c_base = sub * 8u;
        const uint g_idx = sub >> 2;

        float4 q_reg[8][2];
        float w_reg[8];
        #pragma unroll
        for (uint h = 0u; h < 8u; ++h) {
            const auto qp = q_fp8 + (size_t(q) * 8u + h) * 132u;
            const uchar sc_q = qp[128u + g_idx];
            q_reg[h][0] = nc_dsa_dequant_lut4(nc_dsa_load_u32(qp + c_base + 0u), sc_q, e4m3_lut);
            q_reg[h][1] = nc_dsa_dequant_lut4(nc_dsa_load_u32(qp + c_base + 4u), sc_q, e4m3_lut);
            w_reg[h] = w_idx[size_t(q) * 8u + h];
        }

        const uint seg_start = min(seg * SEG_SPAN, MAX_VIS);
        const uint seg_stop = min(seg_start + SEG_SPAN, MAX_VIS);
        const uint valid_end = (pq < 0) ? 0u : min(seg_stop, uint(min(vis_score, pq + 1)));
        device float* row_scores = scores + size_t(q) * MAX_VIS;

        for (uint s = seg_start + key_in_tg; s < seg_stop; s += 16u) {
            float sc_val = -INFINITY;
            if (s < valid_end) {
                const auto kp = k_cache + size_t(s) * 132u;
                const uchar sc_k = kp[128u + g_idx];
                const float4 kv0 = nc_dsa_dequant_lut4(nc_dsa_load_u32(kp + c_base + 0u), sc_k, e4m3_lut);
                const float4 kv1 = nc_dsa_dequant_lut4(nc_dsa_load_u32(kp + c_base + 4u), sc_k, e4m3_lut);
                float total = 0.0f;
                #pragma unroll
                for (uint h = 0u; h < 8u; ++h) {
                    const float l0 = ((q_reg[h][0].x * kv0.x + q_reg[h][0].y * kv0.y) + q_reg[h][0].z * kv0.z) + q_reg[h][0].w * kv0.w;
                    const float l1 = ((q_reg[h][1].x * kv1.x + q_reg[h][1].y * kv1.y) + q_reg[h][1].z * kv1.z) + q_reg[h][1].w * kv1.w;
                    float dot = l0 + l1;
                    dot = dot + simd_shuffle_xor(dot, 1u);
                    dot = dot + simd_shuffle_xor(dot, 2u);
                    dot = dot + simd_shuffle_xor(dot, 4u);
                    dot = dot + simd_shuffle_xor(dot, 8u);
                    total = total + w_reg[h] * ((dot > 0.0f) ? dot : 0.0f);
                }
                sc_val = total * score_scale;
            }
            if (sub == 0u) {
                row_scores[s] = sc_val;
                if (s < vis_topk) {
                    atomic_fetch_add_explicit(
                        &local_hist[nc_dsa_hi_bin(nc_dsa_f32_to_desc_key(sc_val))], 1u, memory_order_relaxed);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        device uint* dst_hist = part_hist + (size_t(q) * size_t(S) + size_t(seg)) * 2048u;
        for (uint b = tid; b < 2048u; b += 256u) {
            dst_hist[b] = atomic_load_explicit(&local_hist[b], memory_order_relaxed);
        }
        )metal",
        dsa_metal_header());

    const std::array<int32_t, 5> dims_host = {
        q_len, max_vis, idx_k_cache.shape(0), num_segs, seg_span};
    const float score_scale = 1.0f / std::sqrt(static_cast<float>(kIndexerHeadDim * h_idx));
    Array dims(dims_host.data(), {5}, mx::int32);
    Array scale_buf(&score_scale, {1}, mx::float32);
    Array q_in = mx::contiguous(q_idx_fp8);
    Array w_in = mx::contiguous(w_idx.dtype() == mx::float32 ? w_idx : mx::astype(w_idx, mx::float32));
    Array k_in = mx::contiguous(idx_k_cache);
    Array p_in = mx::contiguous(pos_q.dtype() == mx::int32 ? pos_q : mx::astype(pos_q, mx::int32));
    Array v_in = mx::contiguous(vis_lens.dtype() == mx::int32 ? vis_lens : mx::astype(vis_lens, mx::int32));

    const auto& k = (h_idx == 4) ? kernel_h4 : kernel_h8;
    auto outs = k(
        {q_in, w_in, k_in, p_in, v_in, dims, scale_buf},
        {{q_len, max_vis}, {q_len, num_segs, 2048}},
        {mx::float32, mx::uint32},
        {q_len * 256, num_segs, 1}, {256, 1, 1},
        {}, std::nullopt, false, {});
    return {outs[0], outs[1]};
}

// Multi-TG segmented exact radix Top-K from precomputed per-segment histograms.
inline Array vf_nemochonk_dsa_topk_from_part_hist_metal(
    const Array& scores,
    const Array& vis_lens,
    const Array& part_hist,
    int top_k,
    int num_segs,
    int seg_span) {
    const int q_len = scores.shape(0);
    const int max_vis = scores.shape(1);
    const int cap_slots = kDsaTopkCapSlots;

    static const auto reduce_kernel = vf::metal_kernel(
        "vf_nemochonk_dsa_topk_seg_reduce",
        {"vis_lens", "part_hist", "dims"},
        {"meta", "seg_plan"},
        R"metal(
        const uint q = threadgroup_position_in_grid.y;
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;

        const uint Q = uint(dims[0]);
        const uint MAX_VIS = uint(dims[1]);
        const uint TOPK = uint(dims[2]);
        const uint S = uint(dims[3]);
        const uint CAP_SLOTS = uint(dims[4]);
        if (q >= Q) return;

        device uint* row_meta = meta + size_t(q) * 8u;
        device uint* row_plan = seg_plan + size_t(q) * size_t(S) * 2u;

        const uint vis = min(uint(max(vis_lens[q], 0)), MAX_VIS);
        if (vis <= TOPK) {
            if (tid < 8u) row_meta[tid] = 0u;
            for (uint s = tid; s < S; s += 256u) {
                row_plan[s * 2u + 0u] = 0u;
                row_plan[s * 2u + 1u] = 0u;
            }
            return;
        }

        const auto q_hist = part_hist + size_t(q) * size_t(S) * 2048u;
        threadgroup uint tot_hist[2048];
        uint tot_reg[8];
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) tot_reg[k] = 0u;
        for (uint s = 0u; s < S; ++s) {
            const auto sh = q_hist + size_t(s) * 2048u;
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                tot_reg[k] += sh[tid + k * 256u];
            }
        }
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            tot_hist[tid + k * 256u] = tot_reg[k];
        }
        threadgroup uint sg_totals[8];
        threadgroup uint tg_cutoff_bin;
        threadgroup uint tg_strict_tot;
        threadgroup uint tg_bucket_cnt;
        if (tid == 0u) {
            tg_cutoff_bin = 2029u;
            tg_strict_tot = 0u;
            tg_bucket_cnt = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint blk_sum = 0u;
        const uint b0 = tid * 8u;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            blk_sum += tot_hist[b0 + i];
        }
        const uint sg_sum = simd_sum(blk_sum);
        const uint loc_exc = simd_prefix_exclusive_sum(blk_sum);
        if (lane == 0u) sg_totals[sg] = sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint running = loc_exc;
        for (uint s = 0u; s < sg; ++s) running += sg_totals[s];
        for (uint i = 0u; i < 8u; ++i) {
            const uint b = b0 + i;
            const uint c = tot_hist[b];
            if (running < TOPK && TOPK <= running + c) {
                tg_cutoff_bin = b;
                tg_strict_tot = running;
                tg_bucket_cnt = c;
            }
            running += c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint cutoff_bin = tg_cutoff_bin;
        const uint strict_tot = tg_strict_tot;
        const uint bucket_cnt = tg_bucket_cnt;
        const uint need = TOPK - strict_tot;
        const bool is_singleton = (cutoff_bin == kDsaZeroBin) || (cutoff_bin == kDsaNegInfBin);

        // Compute per-segment strict count (< cutoff_bin) and cutoff_bin count in parallel across 8 simdgroups.
        threadgroup uint seg_lt[128];
        threadgroup uint seg_eq[128];
        for (uint s = sg; s < S; s += 8u) {
            const auto sh = q_hist + size_t(s) * 2048u;
            uint lt_s = 0u;
            for (uint b = lane; b < cutoff_bin; b += 32u) {
                lt_s += sh[b];
            }
            lt_s = simd_sum(lt_s);
            if (lane == 0u) {
                seg_lt[s] = lt_s;
                seg_eq[s] = sh[cutoff_bin];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint run_lt = 0u;
            uint run_eq = 0u;
            uint run_cap_eq = 0u;
            for (uint s = 0u; s < S; ++s) {
                const uint my_lt = seg_lt[s];
                const uint my_eq = seg_eq[s];
                const bool take_eq = !is_singleton || (run_eq < need);
                const uint write_base = run_lt + run_cap_eq;
                const uint my_writes = my_lt + (take_eq ? my_eq : 0u);
                row_plan[s * 2u + 0u] = write_base;
                row_plan[s * 2u + 1u] = my_writes | (take_eq ? 0x80000000u : 0u);
                run_lt += my_lt;
                run_eq += my_eq;
                if (take_eq) run_cap_eq += my_eq;
            }
            const uint captured_total = strict_tot + run_cap_eq;
            const bool overflow = (captured_total > CAP_SLOTS);
            row_meta[0] = overflow ? 1u : 0u;
            row_meta[1] = cutoff_bin;
            row_meta[2] = strict_tot;
            row_meta[3] = need;
            row_meta[4] = captured_total;
            row_meta[5] = bucket_cnt;
            row_meta[6] = 0u;
            row_meta[7] = 0u;
        }
        )metal",
        dsa_metal_header());

    static const auto capture_kernel = vf::metal_kernel(
        "vf_nemochonk_dsa_topk_seg_capture",
        {"scores", "vis_lens", "meta", "seg_plan", "dims"},
        {"cand_key", "cand_pos"},
        R"metal(
        const uint seg = threadgroup_position_in_grid.x;
        const uint q = threadgroup_position_in_grid.y;
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;

        const uint Q = uint(dims[0]);
        const uint MAX_VIS = uint(dims[1]);
        const uint TOPK = uint(dims[2]);
        const uint S = uint(dims[3]);
        const uint SEG_SPAN = uint(dims[4]);
        const uint CAP_SLOTS = uint(dims[5]);
        if (q >= Q || seg >= S) return;

        const uint vis = min(uint(max(vis_lens[q], 0)), MAX_VIS);
        if (vis <= TOPK) return;

        const auto row_meta = meta + size_t(q) * 8u;
        if (row_meta[0] != 0u) return;
        const uint cutoff_bin = row_meta[1];

        const auto row_plan = seg_plan + (size_t(q) * size_t(S) + size_t(seg)) * 2u;
        const uint seg_write_base = row_plan[0];
        const uint flags_and_writes = row_plan[1];
        const uint my_writes = flags_and_writes & 0x7FFFFFFFu;
        const bool capture_eq = ((flags_and_writes & 0x80000000u) != 0u);
        if (my_writes == 0u) return;

        threadgroup atomic_uint seg_cursor;
        if (tid == 0u) {
            atomic_store_explicit(&seg_cursor, seg_write_base, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint seg_start = min(seg * SEG_SPAN, vis);
        const uint seg_stop = min(seg_start + SEG_SPAN, vis);
        const uint vec_end = seg_start + ((seg_stop - seg_start) & ~3u);
        const auto row_s = scores + size_t(q) * MAX_VIS;
        device uint* row_ck = cand_key + size_t(q) * CAP_SLOTS;
        device uint* row_cp = cand_pos + size_t(q) * CAP_SLOTS;

        for (uint base = seg_start + sg * 128u; base < vec_end; base += 1024u) {
            const uint pos = base + lane * 4u;
            uint keys[4];
            uint ppos[4];
            uint cnt = 0u;
            if (pos < vec_end) {
                const float4 v = nc_dsa_load_f4(row_s + pos);
                const float vals[4] = {v.x, v.y, v.z, v.w};
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    const uint k = nc_dsa_f32_to_desc_key(vals[i]);
                    const uint b = nc_dsa_hi_bin(k);
                    if (b < cutoff_bin || (capture_eq && b == cutoff_bin)) {
                        keys[cnt] = k;
                        ppos[cnt] = isfinite(vals[i]) ? (pos + i) : ((pos + i) | 0x80000000u);
                        ++cnt;
                    }
                }
            }
            const uint warp_cnt = simd_sum(cnt);
            if (warp_cnt > 0u) {
                const uint loc = simd_prefix_exclusive_sum(cnt);
                uint warp_base = 0u;
                if (lane == 0u) {
                    warp_base = atomic_fetch_add_explicit(&seg_cursor, warp_cnt, memory_order_relaxed);
                }
                warp_base = simd_broadcast_first(warp_base);
                const uint out_off = warp_base + loc;
                for (uint i = 0u; i < cnt; ++i) {
                    row_ck[out_off + i] = keys[i];
                    row_cp[out_off + i] = ppos[i];
                }
            }
        }

        if (tid < (seg_stop - vec_end)) {
            const uint pos = vec_end + tid;
            const float s_val = row_s[pos];
            const uint k = nc_dsa_f32_to_desc_key(s_val);
            const uint b = nc_dsa_hi_bin(k);
            if (b < cutoff_bin || (capture_eq && b == cutoff_bin)) {
                const uint slot = atomic_fetch_add_explicit(&seg_cursor, 1u, memory_order_relaxed);
                row_ck[slot] = k;
                row_cp[slot] = isfinite(s_val) ? pos : (pos | 0x80000000u);
            }
        }
        )metal",
        dsa_metal_header());

    static const auto finish_kernel = vf::metal_kernel(
        "vf_nemochonk_dsa_topk_seg_finish",
        {"scores", "vis_lens", "cand_key", "cand_pos", "meta", "dims"},
        {"out"},
        R"metal(
        const uint q = threadgroup_position_in_grid.y;
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;

        const uint Q = uint(dims[0]);
        const uint MAX_VIS = uint(dims[1]);
        const uint TOPK = uint(dims[2]);
        const uint CAP_SLOTS = uint(dims[3]);
        if (q >= Q) return;

        const uint vis = min(uint(max(vis_lens[q], 0)), MAX_VIS);
        const auto row_s = scores + size_t(q) * MAX_VIS;
        device int* dst = out + size_t(q) * TOPK;

        if (vis <= TOPK) {
            for (uint i = tid; i < TOPK; i += 1024u) {
                dst[i] = (i < vis && isfinite(row_s[i])) ? int(i) : -1;
            }
            return;
        }

        const auto row_meta = meta + size_t(q) * 8u;
        const uint overflow = row_meta[0];
        const uint cutoff_bin = row_meta[1];
        const uint strict_tot = row_meta[2];
        const uint need = row_meta[3];
        const uint captured_total = row_meta[4];
        const uint bucket_cnt = row_meta[5];

        uint bin_lo = 0u;
        uint bin_hi = 0u;
        nc_dsa_hi_bin_range(cutoff_bin, bin_lo, bin_hi);
        const uint span = bin_hi - bin_lo;

        threadgroup atomic_uint hist[512];
        threadgroup uint selected[2048];
        threadgroup uint sg_totals[32];
        threadgroup uint tg_cut_bin;
        threadgroup uint tg_cut_rem;
        threadgroup uint tg_cut_cnt;
        threadgroup uint tg_scalar;
        threadgroup atomic_uint sel_cursor;

        uint cutoff_key = bin_lo;
        uint take_eq = need;
        uint eq_cnt = (overflow == 0u) ? (captured_total - strict_tot) : bucket_cnt;

        if (overflow == 0u) {
            const auto row_ck = cand_key + size_t(q) * CAP_SLOTS;
            const auto row_cp = cand_pos + size_t(q) * CAP_SLOTS;

            if (span > 0u) {
                uint delta_prefix = 0u;
                uint rem = need;

                if (span <= 0x1FFFFu) {
                    uint c0 = 0u;
                    for (uint idx = tid; idx < captured_total; idx += 1024u) {
                        const uint k = row_ck[idx];
                        if (k >= bin_lo && k <= bin_hi && ((k - bin_lo) < 0x10000u)) {
                            ++c0;
                        }
                    }
                    const uint sg_sum = simd_sum(c0);
                    if (lane == 0u) sg_totals[sg] = sg_sum;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0u) {
                        const uint tot0 = simd_sum(sg_totals[lane]);
                        if (lane == 0u) tg_scalar = tot0;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const uint tot0 = tg_scalar;
                    if (rem > tot0) {
                        delta_prefix = 0x10000u;
                        rem -= tot0;
                    }
                } else {
                    if (tid < 512u) {
                        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint idx = tid; idx < captured_total; idx += 1024u) {
                        const uint k = row_ck[idx];
                        if (k >= bin_lo && k <= bin_hi) {
                            const uint d = k - bin_lo;
                            atomic_fetch_add_explicit(&hist[(d >> 16) & 511u], 1u, memory_order_relaxed);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint c_bin = 0u;
                    uint loc_exc = 0u;
                    if (tid < 512u) {
                        c_bin = atomic_load_explicit(&hist[tid], memory_order_relaxed);
                        const uint sg_sum = simd_sum(c_bin);
                        loc_exc = simd_prefix_exclusive_sum(c_bin);
                        if (lane == 0u) sg_totals[sg] = sg_sum;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid < 512u) {
                        uint before = loc_exc;
                        for (uint s = 0u; s < sg; ++s) before += sg_totals[s];
                        if (before < rem && rem <= before + c_bin) {
                            tg_cut_bin = tid;
                            tg_cut_rem = rem - before;
                            tg_cut_cnt = c_bin;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    delta_prefix = tg_cut_bin << 16;
                    rem = tg_cut_rem;
                }

                for (int pass = 0; pass < 2; ++pass) {
                    const uint sh = (pass == 0) ? 8u : 0u;
                    const uint mask = (pass == 0) ? 0xFFFF0000u : 0xFFFFFF00u;
                    if (tid < 256u) {
                        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint idx = tid; idx < captured_total; idx += 1024u) {
                        const uint k = row_ck[idx];
                        if (k >= bin_lo && k <= bin_hi) {
                            const uint d = k - bin_lo;
                            if ((d & mask) == delta_prefix) {
                                atomic_fetch_add_explicit(&hist[(d >> sh) & 255u], 1u, memory_order_relaxed);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint c_bin = 0u;
                    uint loc_exc = 0u;
                    if (tid < 256u) {
                        c_bin = atomic_load_explicit(&hist[tid], memory_order_relaxed);
                        const uint sg_sum = simd_sum(c_bin);
                        loc_exc = simd_prefix_exclusive_sum(c_bin);
                        if (lane == 0u) sg_totals[sg] = sg_sum;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid < 256u) {
                        uint before = loc_exc;
                        for (uint s = 0u; s < sg; ++s) before += sg_totals[s];
                        if (before < rem && rem <= before + c_bin) {
                            tg_cut_bin = tid;
                            tg_cut_rem = rem - before;
                            tg_cut_cnt = c_bin;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    delta_prefix |= (tg_cut_bin << sh);
                    rem = tg_cut_rem;
                }

                cutoff_key = bin_lo + delta_prefix;
                take_eq = rem;
                eq_cnt = tg_cut_cnt;
            }

            uint max_tie_pos = 0x7FFFFFFFu;
            if (take_eq < eq_cnt) {
                uint pos_prefix = 0u;
                uint pos_rem = take_eq;
                const int start_shift = (vis <= (1u << 18)) ? 9 : ((vis <= (1u << 27)) ? 18 : 27);
                for (int sh = start_shift; sh >= 0; sh -= 9) {
                    const uint pmask = (sh == start_shift) ? 0u : (~0u << uint(sh + 9));
                    if (tid < 512u) {
                        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint idx = tid; idx < captured_total; idx += 1024u) {
                        if (row_ck[idx] == cutoff_key) {
                            const uint p = row_cp[idx] & 0x7FFFFFFFu;
                            if ((p & pmask) == pos_prefix) {
                                atomic_fetch_add_explicit(&hist[(p >> uint(sh)) & 511u], 1u, memory_order_relaxed);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint c_bin = 0u;
                    uint loc_exc = 0u;
                    if (tid < 512u) {
                        c_bin = atomic_load_explicit(&hist[tid], memory_order_relaxed);
                        const uint sg_sum = simd_sum(c_bin);
                        loc_exc = simd_prefix_exclusive_sum(c_bin);
                        if (lane == 0u) sg_totals[sg] = sg_sum;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid < 512u) {
                        uint before = loc_exc;
                        for (uint s = 0u; s < sg; ++s) before += sg_totals[s];
                        if (before < pos_rem && pos_rem <= before + c_bin) {
                            tg_cut_bin = tid;
                            tg_cut_rem = pos_rem - before;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    pos_prefix |= (tg_cut_bin << uint(sh));
                    pos_rem = tg_cut_rem;
                }
                max_tie_pos = pos_prefix;
            }

            if (tid == 0u) {
                atomic_store_explicit(&sel_cursor, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint base = sg * 32u; base < captured_total; base += 1024u) {
                const uint idx = base + lane;
                bool win = false;
                uint ppos = 0xFFFFFFFFu;
                if (idx < captured_total) {
                    const uint k = row_ck[idx];
                    ppos = row_cp[idx];
                    win = (k < cutoff_key) || (k == cutoff_key && ((ppos & 0x7FFFFFFFu) <= max_tie_pos));
                }
                const uint w_cnt = simd_sum(uint(win));
                if (w_cnt > 0u) {
                    const uint loc = simd_prefix_exclusive_sum(uint(win));
                    uint w_base = 0u;
                    if (lane == 0u) {
                        w_base = atomic_fetch_add_explicit(&sel_cursor, w_cnt, memory_order_relaxed);
                    }
                    w_base = simd_broadcast_first(w_base);
                    if (win) {
                        selected[w_base + loc] = ppos;
                    }
                }
            }
        } else {
            // Overflow fallback using coalesced packed_float4 scans over row_s.
            const uint vec_end = vis & ~3u;

            if (span > 0u) {
                uint delta_prefix = 0u;
                uint rem = need;

                if (span <= 0x1FFFFu) {
                    uint c0 = 0u;
                    for (uint pos = tid * 4u; pos < vec_end; pos += 1024u * 4u) {
                        const float4 v = nc_dsa_load_f4(row_s + pos);
                        const uint k0 = nc_dsa_f32_to_desc_key(v.x);
                        const uint k1 = nc_dsa_f32_to_desc_key(v.y);
                        const uint k2 = nc_dsa_f32_to_desc_key(v.z);
                        const uint k3 = nc_dsa_f32_to_desc_key(v.w);
                        c0 += uint(k0 >= bin_lo && k0 <= bin_hi && ((k0 - bin_lo) < 0x10000u));
                        c0 += uint(k1 >= bin_lo && k1 <= bin_hi && ((k1 - bin_lo) < 0x10000u));
                        c0 += uint(k2 >= bin_lo && k2 <= bin_hi && ((k2 - bin_lo) < 0x10000u));
                        c0 += uint(k3 >= bin_lo && k3 <= bin_hi && ((k3 - bin_lo) < 0x10000u));
                    }
                    if (tid < (vis - vec_end)) {
                        const uint k = nc_dsa_f32_to_desc_key(row_s[vec_end + tid]);
                        c0 += uint(k >= bin_lo && k <= bin_hi && ((k - bin_lo) < 0x10000u));
                    }
                    const uint sg_sum = simd_sum(c0);
                    if (lane == 0u) sg_totals[sg] = sg_sum;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0u) {
                        const uint tot0 = simd_sum(sg_totals[lane]);
                        if (lane == 0u) tg_scalar = tot0;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const uint tot0 = tg_scalar;
                    if (rem > tot0) {
                        delta_prefix = 0x10000u;
                        rem -= tot0;
                    }
                } else {
                    if (tid < 512u) {
                        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint pos = tid * 4u; pos < vec_end; pos += 1024u * 4u) {
                        const float4 v = nc_dsa_load_f4(row_s + pos);
                        const uint ks[4] = {
                            nc_dsa_f32_to_desc_key(v.x), nc_dsa_f32_to_desc_key(v.y),
                            nc_dsa_f32_to_desc_key(v.z), nc_dsa_f32_to_desc_key(v.w)
                        };
                        #pragma unroll
                        for (uint i = 0u; i < 4u; ++i) {
                            if (ks[i] >= bin_lo && ks[i] <= bin_hi) {
                                const uint d = ks[i] - bin_lo;
                                atomic_fetch_add_explicit(&hist[(d >> 16) & 511u], 1u, memory_order_relaxed);
                            }
                        }
                    }
                    if (tid < (vis - vec_end)) {
                        const uint k = nc_dsa_f32_to_desc_key(row_s[vec_end + tid]);
                        if (k >= bin_lo && k <= bin_hi) {
                            const uint d = k - bin_lo;
                            atomic_fetch_add_explicit(&hist[(d >> 16) & 511u], 1u, memory_order_relaxed);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint c_bin = 0u;
                    uint loc_exc = 0u;
                    if (tid < 512u) {
                        c_bin = atomic_load_explicit(&hist[tid], memory_order_relaxed);
                        const uint sg_sum = simd_sum(c_bin);
                        loc_exc = simd_prefix_exclusive_sum(c_bin);
                        if (lane == 0u) sg_totals[sg] = sg_sum;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid < 512u) {
                        uint before = loc_exc;
                        for (uint s = 0u; s < sg; ++s) before += sg_totals[s];
                        if (before < rem && rem <= before + c_bin) {
                            tg_cut_bin = tid;
                            tg_cut_rem = rem - before;
                            tg_cut_cnt = c_bin;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    delta_prefix = tg_cut_bin << 16;
                    rem = tg_cut_rem;
                }

                for (int pass = 0; pass < 2; ++pass) {
                    const uint sh = (pass == 0) ? 8u : 0u;
                    const uint mask = (pass == 0) ? 0xFFFF0000u : 0xFFFFFF00u;
                    if (tid < 256u) {
                        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint pos = tid * 4u; pos < vec_end; pos += 1024u * 4u) {
                        const float4 v = nc_dsa_load_f4(row_s + pos);
                        const uint ks[4] = {
                            nc_dsa_f32_to_desc_key(v.x), nc_dsa_f32_to_desc_key(v.y),
                            nc_dsa_f32_to_desc_key(v.z), nc_dsa_f32_to_desc_key(v.w)
                        };
                        #pragma unroll
                        for (uint i = 0u; i < 4u; ++i) {
                            if (ks[i] >= bin_lo && ks[i] <= bin_hi) {
                                const uint d = ks[i] - bin_lo;
                                if ((d & mask) == delta_prefix) {
                                    atomic_fetch_add_explicit(&hist[(d >> sh) & 255u], 1u, memory_order_relaxed);
                                }
                            }
                        }
                    }
                    if (tid < (vis - vec_end)) {
                        const uint k = nc_dsa_f32_to_desc_key(row_s[vec_end + tid]);
                        if (k >= bin_lo && k <= bin_hi) {
                            const uint d = k - bin_lo;
                            if ((d & mask) == delta_prefix) {
                                atomic_fetch_add_explicit(&hist[(d >> sh) & 255u], 1u, memory_order_relaxed);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint c_bin = 0u;
                    uint loc_exc = 0u;
                    if (tid < 256u) {
                        c_bin = atomic_load_explicit(&hist[tid], memory_order_relaxed);
                        const uint sg_sum = simd_sum(c_bin);
                        loc_exc = simd_prefix_exclusive_sum(c_bin);
                        if (lane == 0u) sg_totals[sg] = sg_sum;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid < 256u) {
                        uint before = loc_exc;
                        for (uint s = 0u; s < sg; ++s) before += sg_totals[s];
                        if (before < rem && rem <= before + c_bin) {
                            tg_cut_bin = tid;
                            tg_cut_rem = rem - before;
                            tg_cut_cnt = c_bin;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    delta_prefix |= (tg_cut_bin << sh);
                    rem = tg_cut_rem;
                }

                cutoff_key = bin_lo + delta_prefix;
                take_eq = rem;
                eq_cnt = tg_cut_cnt;
            }

            uint max_tie_pos = 0x7FFFFFFFu;
            if (take_eq < eq_cnt) {
                uint pos_prefix = 0u;
                uint pos_rem = take_eq;
                const int start_shift = (vis <= (1u << 18)) ? 9 : ((vis <= (1u << 27)) ? 18 : 27);
                for (int sh = start_shift; sh >= 0; sh -= 9) {
                    const uint pmask = (sh == start_shift) ? 0u : (~0u << uint(sh + 9));
                    if (tid < 512u) {
                        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint pos = tid * 4u; pos < vec_end; pos += 1024u * 4u) {
                        if ((pos & pmask) != pos_prefix && ((pos + 3u) & pmask) != pos_prefix) {
                            continue;
                        }
                        const float4 v = nc_dsa_load_f4(row_s + pos);
                        const float vals[4] = {v.x, v.y, v.z, v.w};
                        #pragma unroll
                        for (uint i = 0u; i < 4u; ++i) {
                            const uint p = pos + i;
                            if ((p & pmask) == pos_prefix && nc_dsa_f32_to_desc_key(vals[i]) == cutoff_key) {
                                atomic_fetch_add_explicit(&hist[(p >> uint(sh)) & 511u], 1u, memory_order_relaxed);
                            }
                        }
                    }
                    if (tid < (vis - vec_end)) {
                        const uint p = vec_end + tid;
                        if ((p & pmask) == pos_prefix && nc_dsa_f32_to_desc_key(row_s[p]) == cutoff_key) {
                            atomic_fetch_add_explicit(&hist[(p >> uint(sh)) & 511u], 1u, memory_order_relaxed);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint c_bin = 0u;
                    uint loc_exc = 0u;
                    if (tid < 512u) {
                        c_bin = atomic_load_explicit(&hist[tid], memory_order_relaxed);
                        const uint sg_sum = simd_sum(c_bin);
                        loc_exc = simd_prefix_exclusive_sum(c_bin);
                        if (lane == 0u) sg_totals[sg] = sg_sum;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid < 512u) {
                        uint before = loc_exc;
                        for (uint s = 0u; s < sg; ++s) before += sg_totals[s];
                        if (before < pos_rem && pos_rem <= before + c_bin) {
                            tg_cut_bin = tid;
                            tg_cut_rem = pos_rem - before;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    pos_prefix |= (tg_cut_bin << uint(sh));
                    pos_rem = tg_cut_rem;
                }
                max_tie_pos = pos_prefix;
            }

            if (tid == 0u) {
                atomic_store_explicit(&sel_cursor, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint base = sg * 128u; base < vec_end; base += 1024u * 4u) {
                const uint pos = base + lane * 4u;
                uint ppos[4];
                uint cnt = 0u;
                if (pos < vec_end) {
                    const float4 v = nc_dsa_load_f4(row_s + pos);
                    const float vals[4] = {v.x, v.y, v.z, v.w};
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        const uint p = pos + i;
                        const uint k = nc_dsa_f32_to_desc_key(vals[i]);
                        if (k < cutoff_key || (k == cutoff_key && p <= max_tie_pos)) {
                            ppos[cnt++] = isfinite(vals[i]) ? p : (p | 0x80000000u);
                        }
                    }
                }
                const uint w_cnt = simd_sum(cnt);
                if (w_cnt > 0u) {
                    const uint loc = simd_prefix_exclusive_sum(cnt);
                    uint w_base = 0u;
                    if (lane == 0u) {
                        w_base = atomic_fetch_add_explicit(&sel_cursor, w_cnt, memory_order_relaxed);
                    }
                    w_base = simd_broadcast_first(w_base);
                    for (uint i = 0u; i < cnt; ++i) {
                        selected[w_base + loc + i] = ppos[i];
                    }
                }
            }
            if (tid < (vis - vec_end)) {
                const uint p = vec_end + tid;
                const float s_val = row_s[p];
                const uint k = nc_dsa_f32_to_desc_key(s_val);
                if (k < cutoff_key || (k == cutoff_key && p <= max_tie_pos)) {
                    const uint slot = atomic_fetch_add_explicit(&sel_cursor, 1u, memory_order_relaxed);
                    selected[slot] = isfinite(s_val) ? p : (p | 0x80000000u);
                }
            }
        }

        uint sort_n = 1u;
        while (sort_n < TOPK) sort_n <<= 1;
        for (uint i = TOPK + tid; i < sort_n; i += 1024u) {
            selected[i] = 0xFFFFFFFFu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sort_n > 1u) {
            nc_dsa_bitonic_sort_u32(selected, sort_n, tid, 1024u);
        }

        for (uint i = tid; i < TOPK; i += 1024u) {
            const uint v = selected[i];
            dst[i] = ((v & 0x80000000u) != 0u) ? -1 : int(v);
        }
        )metal",
        dsa_metal_header());

    const std::array<int32_t, 5> red_dims_host = {q_len, max_vis, top_k, num_segs, cap_slots};
    Array red_dims(red_dims_host.data(), {5}, mx::int32);
    auto red_outs = reduce_kernel(
        {vis_lens, part_hist, red_dims},
        {{q_len, 8}, {q_len, num_segs, 2}},
        {mx::uint32, mx::uint32},
        {256, q_len, 1}, {256, 1, 1}, {}, std::nullopt, false, {});

    const std::array<int32_t, 6> cap_dims_host = {
        q_len, max_vis, top_k, num_segs, seg_span, cap_slots};
    Array cap_dims(cap_dims_host.data(), {6}, mx::int32);
    auto cap_outs = capture_kernel(
        {scores, vis_lens, red_outs[0], red_outs[1], cap_dims},
        {{q_len, cap_slots}, {q_len, cap_slots}},
        {mx::uint32, mx::uint32},
        {num_segs * 256, q_len, 1}, {256, 1, 1}, {}, std::nullopt, false, {});

    const std::array<int32_t, 4> fin_dims_host = {q_len, max_vis, top_k, cap_slots};
    Array fin_dims(fin_dims_host.data(), {4}, mx::int32);
    return finish_kernel(
        {scores, vis_lens, cap_outs[0], cap_outs[1], red_outs[0], fin_dims},
        {{q_len, top_k}}, {mx::int32},
        {1024, q_len, 1}, {1024, 1, 1}, {}, std::nullopt, false, {})[0];
}

// Exact FP32 Top-K selector.
// Small query batches with large visibility use a multi-TG segmented radix path.
// Larger prefill batches and smaller contexts use a 2-pass coalesced single-TG path.
// Ties break deterministically by smallest token slot index and outputs are sorted ascending.
inline Array vf_nemochonk_dsa_indexer_topk_metal(
    const Array& scores,   // [Q, max_vis] FP32
    const Array& vis_lens, // [Q] int32
    int top_k = kDefaultTopK) {
    if (scores.ndim() != 2 || vis_lens.ndim() != 1) {
        throw std::invalid_argument("vf_nemochonk_dsa_indexer_topk_metal invalid ranks");
    }
    const int q_len = scores.shape(0);
    const int max_vis = scores.shape(1);
    if (q_len <= 0 || max_vis <= 0 || top_k <= 0 || vis_lens.shape(0) != q_len) {
        throw std::invalid_argument("vf_nemochonk_dsa_indexer_topk_metal invalid shapes");
    }

    Array sc = mx::contiguous(scores);
    Array vl = mx::contiguous(vis_lens.dtype() == mx::int32 ? vis_lens : mx::astype(vis_lens, mx::int32));

    if (q_len <= 4 && max_vis > top_k && max_vis >= kDsaTopkMultiTgMinVis && top_k <= kDefaultTopK) {
        static const auto seg_hist_kernel = vf::metal_kernel(
            "vf_nemochonk_dsa_topk_seg_hist",
            {"scores", "vis_lens", "dims"},
            {"part_hist"},
            R"metal(
            const uint seg = threadgroup_position_in_grid.x;
            const uint q = threadgroup_position_in_grid.y;
            const uint tid = thread_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;

            const uint Q = uint(dims[0]);
            const uint MAX_VIS = uint(dims[1]);
            const uint S = uint(dims[2]);
            const uint SEG_SPAN = uint(dims[3]);
            if (q >= Q || seg >= S) return;

            threadgroup atomic_uint local_hist[2][2048];
            for (uint b = tid; b < 2048u; b += 256u) {
                atomic_store_explicit(&local_hist[0][b], 0u, memory_order_relaxed);
                atomic_store_explicit(&local_hist[1][b], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint vis = min(uint(max(vis_lens[q], 0)), MAX_VIS);
            const uint seg_start = min(seg * SEG_SPAN, vis);
            const uint seg_stop = min(seg_start + SEG_SPAN, vis);
            const uint vec_end = seg_start + ((seg_stop - seg_start) & ~3u);
            const auto row_s = scores + size_t(q) * MAX_VIS;
            const uint shard = sg & 1u;

            for (uint base = seg_start + sg * 128u; base < vec_end; base += 1024u) {
                const uint pos = base + lane * 4u;
                const bool full_sg = (base + 128u <= vec_end);
                if (pos < vec_end) {
                    const float4 v = nc_dsa_load_f4(row_s + pos);
                    const uint b0 = nc_dsa_hi_bin(nc_dsa_f32_to_desc_key(v.x));
                    const uint b1 = nc_dsa_hi_bin(nc_dsa_f32_to_desc_key(v.y));
                    const uint b2 = nc_dsa_hi_bin(nc_dsa_f32_to_desc_key(v.z));
                    const uint b3 = nc_dsa_hi_bin(nc_dsa_f32_to_desc_key(v.w));
                    const bool same4 = (b0 == b1) && (b0 == b2) && (b0 == b3);
                    if (full_sg) {
                        const uint first_b = simd_broadcast_first(b0);
                        if (simd_all(same4 && (b0 == first_b))) {
                            if (lane == 0u) {
                                atomic_fetch_add_explicit(
                                    &local_hist[shard][first_b], 128u, memory_order_relaxed);
                            }
                            continue;
                        }
                    }
                    if (same4) {
                        atomic_fetch_add_explicit(&local_hist[shard][b0], 4u, memory_order_relaxed);
                    } else {
                        atomic_fetch_add_explicit(&local_hist[shard][b0], 1u, memory_order_relaxed);
                        atomic_fetch_add_explicit(&local_hist[shard][b1], 1u, memory_order_relaxed);
                        atomic_fetch_add_explicit(&local_hist[shard][b2], 1u, memory_order_relaxed);
                        atomic_fetch_add_explicit(&local_hist[shard][b3], 1u, memory_order_relaxed);
                    }
                }
            }
            if (tid < (seg_stop - vec_end)) {
                const uint b = nc_dsa_hi_bin(nc_dsa_f32_to_desc_key(row_s[vec_end + tid]));
                atomic_fetch_add_explicit(&local_hist[0][b], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            device uint* dst_hist = part_hist + (size_t(q) * size_t(S) + size_t(seg)) * 2048u;
            for (uint b = tid; b < 2048u; b += 256u) {
                const uint c0 = atomic_load_explicit(&local_hist[0][b], memory_order_relaxed);
                const uint c1 = atomic_load_explicit(&local_hist[1][b], memory_order_relaxed);
                dst_hist[b] = c0 + c1;
            }
            )metal",
            dsa_metal_header());

        const int num_segs = dsa_topk_num_segments(q_len, max_vis);
        const int seg_span = dsa_topk_seg_span(max_vis, num_segs);
        const std::array<int32_t, 4> hdims_host = {q_len, max_vis, num_segs, seg_span};
        Array hdims(hdims_host.data(), {4}, mx::int32);
        Array part_hist = seg_hist_kernel(
            {sc, vl, hdims},
            {{q_len, num_segs, 2048}}, {mx::uint32},
            {num_segs * 256, q_len, 1}, {256, 1, 1}, {}, std::nullopt, false, {})[0];
        return vf_nemochonk_dsa_topk_from_part_hist_metal(
            sc, vl, part_hist, top_k, num_segs, seg_span);
    }

    if (top_k <= kDefaultTopK) {
        static const auto single_tg_kernel = vf::metal_kernel(
            "vf_nemochonk_dsa_indexer_topk_single_tg_metal",
            {"scores", "vis_lens", "dims"},
            {"out"},
            R"metal(
            const uint q = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint Q = uint(dims[0]);
            const uint MAX_VIS = uint(dims[1]);
            const uint TOPK = uint(dims[2]);
            if (q >= Q) return;

            const uint vis = min(uint(max(vis_lens[q], 0)), MAX_VIS);
            const auto row_s = scores + size_t(q) * MAX_VIS;
            device int* dst = out + size_t(q) * TOPK;

            if (vis <= TOPK) {
                for (uint i = tid; i < TOPK; i += 256u) {
                    dst[i] = (i < vis && isfinite(row_s[i])) ? int(i) : -1;
                }
                return;
            }

            // Shared 30 KiB buffer reused across Pass 1 histogram, Pass 2 candidates, and Bitonic Sort.
            threadgroup atomic_uint smem[7680];
            threadgroup uint sg_totals[8];
            threadgroup uint tg_cutoff_bin;
            threadgroup uint tg_strict_tot;
            threadgroup uint tg_bucket_cnt;
            threadgroup uint tg_cut_bin;
            threadgroup uint tg_cut_rem;
            threadgroup uint tg_cut_cnt;
            threadgroup uint tg_scalar;
            threadgroup atomic_uint cursor;

            // Pass 1: 2-shard 2048-bin coalesced packed_float4 histogram.
            for (uint i = tid; i < 4096u; i += 256u) {
                atomic_store_explicit(&smem[i], 0u, memory_order_relaxed);
            }
            if (tid == 0u) {
                tg_cutoff_bin = 2029u;
                tg_strict_tot = 0u;
                tg_bucket_cnt = 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint vec_end = vis & ~3u;
            const uint shard_off = (sg & 1u) * 2048u;
            for (uint base = sg * 128u; base < vec_end; base += 1024u) {
                const uint pos = base + lane * 4u;
                const bool full_sg = (base + 128u <= vec_end);
                if (pos < vec_end) {
                    const float4 v = nc_dsa_load_f4(row_s + pos);
                    const uint b0 = nc_dsa_hi_bin(nc_dsa_f32_to_desc_key(v.x));
                    const uint b1 = nc_dsa_hi_bin(nc_dsa_f32_to_desc_key(v.y));
                    const uint b2 = nc_dsa_hi_bin(nc_dsa_f32_to_desc_key(v.z));
                    const uint b3 = nc_dsa_hi_bin(nc_dsa_f32_to_desc_key(v.w));
                    const bool same4 = (b0 == b1) && (b0 == b2) && (b0 == b3);
                    if (full_sg) {
                        const uint first_b = simd_broadcast_first(b0);
                        if (simd_all(same4 && (b0 == first_b))) {
                            if (lane == 0u) {
                                atomic_fetch_add_explicit(
                                    &smem[shard_off + first_b], 128u, memory_order_relaxed);
                            }
                            continue;
                        }
                    }
                    if (same4) {
                        atomic_fetch_add_explicit(&smem[shard_off + b0], 4u, memory_order_relaxed);
                    } else {
                        atomic_fetch_add_explicit(&smem[shard_off + b0], 1u, memory_order_relaxed);
                        atomic_fetch_add_explicit(&smem[shard_off + b1], 1u, memory_order_relaxed);
                        atomic_fetch_add_explicit(&smem[shard_off + b2], 1u, memory_order_relaxed);
                        atomic_fetch_add_explicit(&smem[shard_off + b3], 1u, memory_order_relaxed);
                    }
                }
            }
            if (tid < (vis - vec_end)) {
                const uint b = nc_dsa_hi_bin(nc_dsa_f32_to_desc_key(row_s[vec_end + tid]));
                atomic_fetch_add_explicit(&smem[b], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint blk_sum = 0u;
            const uint b0 = tid * 8u;
            uint bin_c[8];
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const uint c = atomic_load_explicit(&smem[b0 + i], memory_order_relaxed) +
                               atomic_load_explicit(&smem[2048u + b0 + i], memory_order_relaxed);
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
                if (running < TOPK && TOPK <= running + c) {
                    tg_cutoff_bin = b0 + i;
                    tg_strict_tot = running;
                    tg_bucket_cnt = c;
                }
                running += c;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint cutoff_bin = tg_cutoff_bin;
            const uint strict_tot = tg_strict_tot;
            const uint bucket_cnt = tg_bucket_cnt;
            const uint need = TOPK - strict_tot;
            uint bin_lo = 0u;
            uint bin_hi = 0u;
            nc_dsa_hi_bin_range(cutoff_bin, bin_lo, bin_hi);
            const uint span = bin_hi - bin_lo;
            const uint total_cands = strict_tot + bucket_cnt;

            if (span == 0u) {
                // Singleton cutoff bin: capture winners directly in one coalesced pass.
                const uint cutoff_key = bin_lo;
                if (tid == 0u) {
                    atomic_store_explicit(&cursor, 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint num_chunks = (vis + 1023u) / 1024u;
                uint eq_seen = 0u;
                for (uint ch = 0u; ch < num_chunks; ++ch) {
                    const uint base = ch * 1024u + tid * 4u;
                    float vals[4];
                    uint keys[4];
                    uint valid_n = 0u;
                    if (base + 4u <= vis) {
                        const float4 v = nc_dsa_load_f4(row_s + base);
                        vals[0] = v.x; vals[1] = v.y; vals[2] = v.z; vals[3] = v.w;
                        valid_n = 4u;
                    } else if (base < vis) {
                        valid_n = vis - base;
                        for (uint i = 0u; i < valid_n; ++i) vals[i] = row_s[base + i];
                    }
                    uint eq_c = 0u;
                    for (uint i = 0u; i < valid_n; ++i) {
                        keys[i] = nc_dsa_f32_to_desc_key(vals[i]);
                        eq_c += uint(keys[i] == cutoff_key);
                    }
                    uint eq_before = need;
                    if (eq_seen < need) {
                        const uint eq_sg = simd_sum(eq_c);
                        const uint eq_loc = simd_prefix_exclusive_sum(eq_c);
                        if (lane == 0u) sg_totals[sg] = eq_sg;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        eq_before = eq_loc;
                        uint ch_eq_tot = 0u;
                        for (uint s = 0u; s < 8u; ++s) {
                            if (s < sg) eq_before += sg_totals[s];
                            ch_eq_tot += sg_totals[s];
                        }
                        eq_before += eq_seen;
                        eq_seen += ch_eq_tot;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    uint win_ppos[4];
                    uint win_n = 0u;
                    uint eq_r = eq_before;
                    for (uint i = 0u; i < valid_n; ++i) {
                        if (keys[i] < cutoff_key) {
                            win_ppos[win_n++] = isfinite(vals[i]) ? (base + i) : ((base + i) | 0x80000000u);
                        } else if (keys[i] == cutoff_key && eq_r < need) {
                            ++eq_r;
                            win_ppos[win_n++] = isfinite(vals[i]) ? (base + i) : ((base + i) | 0x80000000u);
                        }
                    }
                    const uint w_cnt = simd_sum(win_n);
                    if (w_cnt > 0u) {
                        const uint w_loc = simd_prefix_exclusive_sum(win_n);
                        uint w_base = 0u;
                        if (lane == 0u) {
                            w_base = atomic_fetch_add_explicit(&cursor, w_cnt, memory_order_relaxed);
                        }
                        w_base = simd_broadcast_first(w_base);
                        for (uint i = 0u; i < win_n; ++i) {
                            atomic_store_explicit(&smem[w_base + w_loc + i], win_ppos[i], memory_order_relaxed);
                        }
                    }
                }
            } else if (total_cands <= 3584u) {
                // Fast path: capture all candidates into SRAM in one coalesced pass, then refine in SRAM.
                if (tid == 0u) {
                    atomic_store_explicit(&cursor, 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint base = sg * 128u; base < vec_end; base += 1024u) {
                    const uint pos = base + lane * 4u;
                    uint keys[4];
                    uint ppos[4];
                    uint cnt = 0u;
                    if (pos < vec_end) {
                        const float4 v = nc_dsa_load_f4(row_s + pos);
                        const float vals[4] = {v.x, v.y, v.z, v.w};
                        #pragma unroll
                        for (uint i = 0u; i < 4u; ++i) {
                            const uint k = nc_dsa_f32_to_desc_key(vals[i]);
                            if (k <= bin_hi) {
                                keys[cnt] = k;
                                ppos[cnt] = isfinite(vals[i]) ? (pos + i) : ((pos + i) | 0x80000000u);
                                ++cnt;
                            }
                        }
                    }
                    const uint w_cnt = simd_sum(cnt);
                    if (w_cnt > 0u) {
                        const uint loc = simd_prefix_exclusive_sum(cnt);
                        uint w_base = 0u;
                        if (lane == 0u) {
                            w_base = atomic_fetch_add_explicit(&cursor, w_cnt, memory_order_relaxed);
                        }
                        w_base = simd_broadcast_first(w_base);
                        for (uint i = 0u; i < cnt; ++i) {
                            atomic_store_explicit(&smem[w_base + loc + i], keys[i], memory_order_relaxed);
                            atomic_store_explicit(&smem[3584u + w_base + loc + i], ppos[i], memory_order_relaxed);
                        }
                    }
                }
                if (tid < (vis - vec_end)) {
                    const uint p = vec_end + tid;
                    const float s_val = row_s[p];
                    const uint k = nc_dsa_f32_to_desc_key(s_val);
                    if (k <= bin_hi) {
                        const uint slot = atomic_fetch_add_explicit(&cursor, 1u, memory_order_relaxed);
                        atomic_store_explicit(&smem[slot], k, memory_order_relaxed);
                        atomic_store_explicit(
                            &smem[3584u + slot],
                            isfinite(s_val) ? p : (p | 0x80000000u),
                            memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                constexpr uint kHistOff = 7168u;
                uint delta_prefix = 0u;
                uint rem = need;

                if (span <= 0x1FFFFu) {
                    uint c0 = 0u;
                    for (uint idx = tid; idx < total_cands; idx += 256u) {
                        const uint k = atomic_load_explicit(&smem[idx], memory_order_relaxed);
                        if (k >= bin_lo && k <= bin_hi && ((k - bin_lo) < 0x10000u)) {
                            ++c0;
                        }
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
                        rem -= tg_scalar;
                    }
                } else {
                    atomic_store_explicit(&smem[kHistOff + tid], 0u, memory_order_relaxed);
                    atomic_store_explicit(&smem[kHistOff + tid + 256u], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint idx = tid; idx < total_cands; idx += 256u) {
                        const uint k = atomic_load_explicit(&smem[idx], memory_order_relaxed);
                        if (k >= bin_lo && k <= bin_hi) {
                            const uint d = k - bin_lo;
                            atomic_fetch_add_explicit(&smem[kHistOff + ((d >> 16) & 511u)], 1u, memory_order_relaxed);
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
                    if (before < rem && rem <= before + c0) {
                        tg_cut_bin = tid * 2u;
                        tg_cut_rem = rem - before;
                        tg_cut_cnt = c0;
                    } else if (before + c0 < rem && rem <= before + ps) {
                        tg_cut_bin = tid * 2u + 1u;
                        tg_cut_rem = rem - (before + c0);
                        tg_cut_cnt = c1;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    delta_prefix = tg_cut_bin << 16;
                    rem = tg_cut_rem;
                }

                for (int pass = 0; pass < 2; ++pass) {
                    const uint sh = (pass == 0) ? 8u : 0u;
                    const uint mask = (pass == 0) ? 0xFFFF0000u : 0xFFFFFF00u;
                    atomic_store_explicit(&smem[kHistOff + tid], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint idx = tid; idx < total_cands; idx += 256u) {
                        const uint k = atomic_load_explicit(&smem[idx], memory_order_relaxed);
                        if (k >= bin_lo && k <= bin_hi) {
                            const uint d = k - bin_lo;
                            if ((d & mask) == delta_prefix) {
                                atomic_fetch_add_explicit(&smem[kHistOff + ((d >> sh) & 255u)], 1u, memory_order_relaxed);
                            }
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
                    delta_prefix |= (tg_cut_bin << sh);
                    rem = tg_cut_rem;
                }

                const uint cutoff_key = bin_lo + delta_prefix;
                const uint take_eq = rem;
                const uint eq_cnt = tg_cut_cnt;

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
                        for (uint idx = tid; idx < total_cands; idx += 256u) {
                            if (atomic_load_explicit(&smem[idx], memory_order_relaxed) == cutoff_key) {
                                const uint p = atomic_load_explicit(&smem[3584u + idx], memory_order_relaxed) & 0x7FFFFFFFu;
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

                // Stage per-thread winners in registers before compacting into smem[0..TOPK).
                uint my_wins[14];
                uint my_cnt = 0u;
                for (uint idx = tid; idx < total_cands; idx += 256u) {
                    const uint k = atomic_load_explicit(&smem[idx], memory_order_relaxed);
                    const uint ppos = atomic_load_explicit(&smem[3584u + idx], memory_order_relaxed);
                    if (k < cutoff_key || (k == cutoff_key && ((ppos & 0x7FFFFFFFu) <= max_tie_pos))) {
                        my_wins[my_cnt++] = ppos;
                    }
                }
                const uint w_sg = simd_sum(my_cnt);
                const uint w_loc = simd_prefix_exclusive_sum(my_cnt);
                if (lane == 0u) sg_totals[sg] = w_sg;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint w_base = w_loc;
                for (uint s = 0u; s < sg; ++s) w_base += sg_totals[s];
                for (uint i = 0u; i < my_cnt; ++i) {
                    atomic_store_explicit(&smem[w_base + i], my_wins[i], memory_order_relaxed);
                }
            } else {
                // Coalesced packed_float4 overflow refinement fallback.
                uint delta_prefix = 0u;
                uint rem = need;

                if (span <= 0x1FFFFu) {
                    uint c0 = 0u;
                    for (uint pos = tid * 4u; pos < vec_end; pos += 1024u) {
                        const float4 v = nc_dsa_load_f4(row_s + pos);
                        const uint k0 = nc_dsa_f32_to_desc_key(v.x);
                        const uint k1 = nc_dsa_f32_to_desc_key(v.y);
                        const uint k2 = nc_dsa_f32_to_desc_key(v.z);
                        const uint k3 = nc_dsa_f32_to_desc_key(v.w);
                        c0 += uint(k0 >= bin_lo && k0 <= bin_hi && ((k0 - bin_lo) < 0x10000u));
                        c0 += uint(k1 >= bin_lo && k1 <= bin_hi && ((k1 - bin_lo) < 0x10000u));
                        c0 += uint(k2 >= bin_lo && k2 <= bin_hi && ((k2 - bin_lo) < 0x10000u));
                        c0 += uint(k3 >= bin_lo && k3 <= bin_hi && ((k3 - bin_lo) < 0x10000u));
                    }
                    if (tid < (vis - vec_end)) {
                        const uint k = nc_dsa_f32_to_desc_key(row_s[vec_end + tid]);
                        c0 += uint(k >= bin_lo && k <= bin_hi && ((k - bin_lo) < 0x10000u));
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
                        rem -= tg_scalar;
                    }
                } else {
                    atomic_store_explicit(&smem[tid], 0u, memory_order_relaxed);
                    atomic_store_explicit(&smem[tid + 256u], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint pos = tid * 4u; pos < vec_end; pos += 1024u) {
                        const float4 v = nc_dsa_load_f4(row_s + pos);
                        const uint ks[4] = {
                            nc_dsa_f32_to_desc_key(v.x), nc_dsa_f32_to_desc_key(v.y),
                            nc_dsa_f32_to_desc_key(v.z), nc_dsa_f32_to_desc_key(v.w)
                        };
                        #pragma unroll
                        for (uint i = 0u; i < 4u; ++i) {
                            if (ks[i] >= bin_lo && ks[i] <= bin_hi) {
                                const uint d = ks[i] - bin_lo;
                                atomic_fetch_add_explicit(&smem[(d >> 16) & 511u], 1u, memory_order_relaxed);
                            }
                        }
                    }
                    if (tid < (vis - vec_end)) {
                        const uint k = nc_dsa_f32_to_desc_key(row_s[vec_end + tid]);
                        if (k >= bin_lo && k <= bin_hi) {
                            const uint d = k - bin_lo;
                            atomic_fetch_add_explicit(&smem[(d >> 16) & 511u], 1u, memory_order_relaxed);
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
                        tg_cut_rem = rem - before;
                        tg_cut_cnt = c0;
                    } else if (before + c0 < rem && rem <= before + ps) {
                        tg_cut_bin = tid * 2u + 1u;
                        tg_cut_rem = rem - (before + c0);
                        tg_cut_cnt = c1;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    delta_prefix = tg_cut_bin << 16;
                    rem = tg_cut_rem;
                }

                for (int pass = 0; pass < 2; ++pass) {
                    const uint sh = (pass == 0) ? 8u : 0u;
                    const uint mask = (pass == 0) ? 0xFFFF0000u : 0xFFFFFF00u;
                    atomic_store_explicit(&smem[tid], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint pos = tid * 4u; pos < vec_end; pos += 1024u) {
                        const float4 v = nc_dsa_load_f4(row_s + pos);
                        const uint ks[4] = {
                            nc_dsa_f32_to_desc_key(v.x), nc_dsa_f32_to_desc_key(v.y),
                            nc_dsa_f32_to_desc_key(v.z), nc_dsa_f32_to_desc_key(v.w)
                        };
                        #pragma unroll
                        for (uint i = 0u; i < 4u; ++i) {
                            if (ks[i] >= bin_lo && ks[i] <= bin_hi) {
                                const uint d = ks[i] - bin_lo;
                                if ((d & mask) == delta_prefix) {
                                    atomic_fetch_add_explicit(&smem[(d >> sh) & 255u], 1u, memory_order_relaxed);
                                }
                            }
                        }
                    }
                    if (tid < (vis - vec_end)) {
                        const uint k = nc_dsa_f32_to_desc_key(row_s[vec_end + tid]);
                        if (k >= bin_lo && k <= bin_hi) {
                            const uint d = k - bin_lo;
                            if ((d & mask) == delta_prefix) {
                                atomic_fetch_add_explicit(&smem[(d >> sh) & 255u], 1u, memory_order_relaxed);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const uint c_bin = atomic_load_explicit(&smem[tid], memory_order_relaxed);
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
                    delta_prefix |= (tg_cut_bin << sh);
                    rem = tg_cut_rem;
                }

                const uint cutoff_key = bin_lo + delta_prefix;
                const uint take_eq = rem;
                const uint eq_cnt = tg_cut_cnt;

                uint max_tie_pos = 0x7FFFFFFFu;
                if (take_eq < eq_cnt) {
                    uint pos_prefix = 0u;
                    uint pos_rem = take_eq;
                    const int start_shift = (vis <= (1u << 18)) ? 9 : ((vis <= (1u << 27)) ? 18 : 27);
                    for (int sh = start_shift; sh >= 0; sh -= 9) {
                        const uint pmask = (sh == start_shift) ? 0u : (~0u << uint(sh + 9));
                        atomic_store_explicit(&smem[tid], 0u, memory_order_relaxed);
                        atomic_store_explicit(&smem[tid + 256u], 0u, memory_order_relaxed);
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        for (uint pos = tid * 4u; pos < vec_end; pos += 1024u) {
                            if ((pos & pmask) != pos_prefix && ((pos + 3u) & pmask) != pos_prefix) {
                                continue;
                            }
                            const float4 v = nc_dsa_load_f4(row_s + pos);
                            const float vals[4] = {v.x, v.y, v.z, v.w};
                            #pragma unroll
                            for (uint i = 0u; i < 4u; ++i) {
                                const uint p = pos + i;
                                if ((p & pmask) == pos_prefix && nc_dsa_f32_to_desc_key(vals[i]) == cutoff_key) {
                                    atomic_fetch_add_explicit(&smem[(p >> uint(sh)) & 511u], 1u, memory_order_relaxed);
                                }
                            }
                        }
                        if (tid < (vis - vec_end)) {
                            const uint p = vec_end + tid;
                            if ((p & pmask) == pos_prefix && nc_dsa_f32_to_desc_key(row_s[p]) == cutoff_key) {
                                atomic_fetch_add_explicit(&smem[(p >> uint(sh)) & 511u], 1u, memory_order_relaxed);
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

                if (tid == 0u) {
                    atomic_store_explicit(&cursor, 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint base = sg * 128u; base < vec_end; base += 1024u) {
                    const uint pos = base + lane * 4u;
                    uint ppos[4];
                    uint cnt = 0u;
                    if (pos < vec_end) {
                        const float4 v = nc_dsa_load_f4(row_s + pos);
                        const float vals[4] = {v.x, v.y, v.z, v.w};
                        #pragma unroll
                        for (uint i = 0u; i < 4u; ++i) {
                            const uint p = pos + i;
                            const uint k = nc_dsa_f32_to_desc_key(vals[i]);
                            if (k < cutoff_key || (k == cutoff_key && p <= max_tie_pos)) {
                                ppos[cnt++] = isfinite(vals[i]) ? p : (p | 0x80000000u);
                            }
                        }
                    }
                    const uint w_cnt = simd_sum(cnt);
                    if (w_cnt > 0u) {
                        const uint loc = simd_prefix_exclusive_sum(cnt);
                        uint w_base = 0u;
                        if (lane == 0u) {
                            w_base = atomic_fetch_add_explicit(&cursor, w_cnt, memory_order_relaxed);
                        }
                        w_base = simd_broadcast_first(w_base);
                        for (uint i = 0u; i < cnt; ++i) {
                            atomic_store_explicit(&smem[w_base + loc + i], ppos[i], memory_order_relaxed);
                        }
                    }
                }
                if (tid < (vis - vec_end)) {
                    const uint p = vec_end + tid;
                    const float s_val = row_s[p];
                    const uint k = nc_dsa_f32_to_desc_key(s_val);
                    if (k < cutoff_key || (k == cutoff_key && p <= max_tie_pos)) {
                        const uint slot = atomic_fetch_add_explicit(&cursor, 1u, memory_order_relaxed);
                        atomic_store_explicit(
                            &smem[slot],
                            isfinite(s_val) ? p : (p | 0x80000000u),
                            memory_order_relaxed);
                    }
                }
            }

            uint sort_n = 1u;
            while (sort_n < TOPK) sort_n <<= 1;
            for (uint i = TOPK + tid; i < sort_n; i += 256u) {
                atomic_store_explicit(&smem[i], 0xFFFFFFFFu, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sort_n > 1u) {
                nc_dsa_bitonic_sort_atomic(smem, sort_n, tid, 256u);
            }

            for (uint i = tid; i < TOPK; i += 256u) {
                const uint v = atomic_load_explicit(&smem[i], memory_order_relaxed);
                dst[i] = ((v & 0x80000000u) != 0u) ? -1 : int(v);
            }
            )metal",
            dsa_metal_header());

        const std::array<int32_t, 3> dims_host = {q_len, max_vis, top_k};
        Array dims(dims_host.data(), {3}, mx::int32);
        return single_tg_kernel(
            {sc, vl, dims},
            {{q_len, top_k}}, {mx::int32},
            {q_len * 256, 1, 1}, {256, 1, 1}, {}, std::nullopt, false, {})[0];
    }

    // General coalesced fallback for top_k > 2048.
    static const auto largek_kernel = vf::metal_kernel(
        "vf_nemochonk_dsa_indexer_topk_largek_metal",
        {"scores", "vis_lens", "dims"},
        {"out"},
        R"metal(
        const uint q = threadgroup_position_in_grid.x;
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint Q = uint(dims[0]);
        const uint MAX_VIS = uint(dims[1]);
        const uint TOPK = uint(dims[2]);
        if (q >= Q) return;

        const uint vis = min(uint(max(vis_lens[q], 0)), MAX_VIS);
        const auto row_s = scores + size_t(q) * MAX_VIS;
        device int* dst = out + size_t(q) * TOPK;

        if (vis <= TOPK) {
            for (uint i = tid; i < TOPK; i += 256u) {
                dst[i] = (i < vis && isfinite(row_s[i])) ? int(i) : -1;
            }
            return;
        }

        threadgroup atomic_uint hist[256];
        threadgroup uint sg_totals[8];
        threadgroup uint tg_cutoff_byte;
        threadgroup uint tg_remaining;
        uint prefix_val = 0u;
        uint need = TOPK;
        const uint vec_end = vis & ~3u;

        for (int pass = 0; pass < 4; ++pass) {
            const uint shift = uint(24 - pass * 8);
            const uint prefix_mask = (pass == 0) ? 0u : (~0u << (shift + 8u));
            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint pos = tid * 4u; pos < vec_end; pos += 1024u) {
                const float4 v = nc_dsa_load_f4(row_s + pos);
                const uint ks[4] = {
                    nc_dsa_f32_to_desc_key(v.x), nc_dsa_f32_to_desc_key(v.y),
                    nc_dsa_f32_to_desc_key(v.z), nc_dsa_f32_to_desc_key(v.w)
                };
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    if ((ks[i] & prefix_mask) == prefix_val) {
                        atomic_fetch_add_explicit(&hist[(ks[i] >> shift) & 255u], 1u, memory_order_relaxed);
                    }
                }
            }
            if (tid < (vis - vec_end)) {
                const uint key = nc_dsa_f32_to_desc_key(row_s[vec_end + tid]);
                if ((key & prefix_mask) == prefix_val) {
                    atomic_fetch_add_explicit(&hist[(key >> shift) & 255u], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint c = atomic_load_explicit(&hist[tid], memory_order_relaxed);
            const uint sg_sum = simd_sum(c);
            const uint local_exc = simd_prefix_exclusive_sum(c);
            if (lane == 0u) sg_totals[sg] = sg_sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint before = local_exc;
            for (uint s = 0u; s < sg; ++s) before += sg_totals[s];
            if (before < need && need <= before + c) {
                tg_cutoff_byte = tid;
                tg_remaining = need - before;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            prefix_val |= (tg_cutoff_byte << shift);
            need = tg_remaining;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint cutoff_key = prefix_val;
        const uint take_eq = need;
        const uint num_chunks = (vis + 1023u) / 1024u;
        uint out_seen = 0u;
        uint eq_seen = 0u;
        threadgroup uint sg_lt[8];
        threadgroup uint sg_eq[8];

        for (uint ch = 0u; ch < num_chunks; ++ch) {
            const uint base = ch * 1024u + tid * 4u;
            float vals[4];
            uint keys[4];
            uint valid_n = 0u;
            if (base + 4u <= vis) {
                const float4 v = nc_dsa_load_f4(row_s + base);
                vals[0] = v.x; vals[1] = v.y; vals[2] = v.z; vals[3] = v.w;
                valid_n = 4u;
            } else if (base < vis) {
                valid_n = vis - base;
                for (uint i = 0u; i < valid_n; ++i) vals[i] = row_s[base + i];
            }
            uint lt_c = 0u;
            uint eq_c = 0u;
            for (uint i = 0u; i < valid_n; ++i) {
                keys[i] = nc_dsa_f32_to_desc_key(vals[i]);
                lt_c += uint(keys[i] < cutoff_key);
                eq_c += uint(keys[i] == cutoff_key);
            }
            const uint lt_loc = simd_prefix_exclusive_sum(lt_c);
            const uint eq_loc = simd_prefix_exclusive_sum(eq_c);
            const uint lt_sg = simd_sum(lt_c);
            const uint eq_sg = simd_sum(eq_c);
            if (lane == 0u) {
                sg_lt[sg] = lt_sg;
                sg_eq[sg] = eq_sg;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint lt_before = lt_loc;
            uint eq_before = eq_loc;
            uint ch_lt_tot = 0u;
            uint ch_eq_tot = 0u;
            for (uint s = 0u; s < 8u; ++s) {
                if (s < sg) {
                    lt_before += sg_lt[s];
                    eq_before += sg_eq[s];
                }
                ch_lt_tot += sg_lt[s];
                ch_eq_tot += sg_eq[s];
            }

            const uint eq_rem_before = (eq_seen < take_eq) ? (take_eq - eq_seen) : 0u;
            const uint eq_taken_before_tid = min(eq_rem_before, eq_before);
            uint slot = out_seen + lt_before + eq_taken_before_tid;
            uint eq_rank = eq_seen + eq_before;
            for (uint i = 0u; i < valid_n; ++i) {
                if (keys[i] < cutoff_key) {
                    dst[slot++] = isfinite(vals[i]) ? int(base + i) : -1;
                } else if (keys[i] == cutoff_key && eq_rank < take_eq) {
                    ++eq_rank;
                    dst[slot++] = isfinite(vals[i]) ? int(base + i) : -1;
                }
            }
            const uint ch_eq_taken = min(eq_rem_before, ch_eq_tot);
            out_seen += ch_lt_tot + ch_eq_taken;
            eq_seen += ch_eq_tot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        )metal",
        dsa_metal_header());

    const std::array<int32_t, 3> dims_host = {q_len, max_vis, top_k};
    Array dims(dims_host.data(), {3}, mx::int32);
    return largek_kernel(
        {sc, vl, dims},
        {{q_len, top_k}}, {mx::int32},
        {q_len * 256, 1, 1}, {256, 1, 1}, {}, std::nullopt, false, {})[0];
}

// Forward declarations for CPU fallback paths.
inline std::pair<Array, Array> dsa_indexer_score_and_topk_ref(
    const Array& q_idx_fp8,
    const Array& w_idx,
    const Array& idx_k_cache,
    const Array& pos_q,
    int max_vis,
    int top_k);

inline Array dsa_sparse_mqa_ref(
    const Array& q,
    const Array& k_cache,
    const Array& v_cache,
    const Array& sel,
    const Array& vis_lens,
    const DsaAttnConfig& cfg);

// Pre-dequantize [Q, H_idx, 132] UE8M0 FP8 indexer queries into [Q, H_idx, 128] BF16 once per tile.
inline Array vf_nemochonk_dsa_unpack_q_bf16(const Array& q_idx_fp8) {
    if (q_idx_fp8.ndim() != 3 || q_idx_fp8.shape(0) <= 0 ||
        (q_idx_fp8.shape(1) != 4 && q_idx_fp8.shape(1) != 8) ||
        q_idx_fp8.shape(2) != kIndexerKeyBytes) {
        throw std::invalid_argument("vf_nemochonk_dsa_unpack_q_bf16 invalid shape");
    }
    const int q_len = q_idx_fp8.shape(0);
    const int h_idx = q_idx_fp8.shape(1);
    const int rows = q_len * h_idx;

    static const auto unpack_kernel = vf::metal_kernel(
        "vf_nemochonk_dsa_unpack_q_bf16",
        {"q_fp8", "dims"},
        {"q_bf16"},
        R"metal(
        const uint row = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        const uint ROWS = uint(dims[0]);
        if (row >= ROWS) return;

        const auto qp = q_fp8 + size_t(row) * 132u;
        const uint d = lane * 4u;
        const float4 fv = nc_dsa_dequant_clut4(
            nc_dsa_load_u32(qp + d), qp[128u + (lane >> 3)], kDsaE4m3Lut);
        *(device vec<bfloat, 4>*)(q_bf16 + size_t(row) * 128u + d) =
            vec<bfloat, 4>(bfloat(fv.x), bfloat(fv.y), bfloat(fv.z), bfloat(fv.w));
        )metal",
        dsa_metal_header());

    Array q_in = mx::contiguous(q_idx_fp8);
    Array dims(&rows, {1}, mx::int32);
    return unpack_kernel(
        {q_in, dims},
        {{q_len, h_idx, kIndexerHeadDim}}, {mx::bfloat16},
        {32, rows, 1}, {32, 1, 1}, {}, std::nullopt, false, {})[0];
}

// Metal 4 NAX prefill indexer scorer with fused L2 global 2048-bin histogram and key norm stats.
// Uses matmul2d(16, 32, 16) with explicit zero-fill of invalid key slots in threadgroup memory.
inline std::tuple<Array, Array, Array> vf_nemochonk_dsa_indexer_score_and_hist_nax_metal(
    const Array& q_bf16,       // [Q, H_idx, 128] bfloat16
    const Array& w_idx,        // [Q, H_idx] FP32 or BF16
    const Array& idx_k_cache,  // [capacity, 132] uint8
    const Array& pos_q,        // [Q] int32
    const Array& vis_lens,     // [Q] int32
    int max_vis) {
    if (q_bf16.ndim() != 3 || q_bf16.shape(2) != kIndexerHeadDim ||
        w_idx.ndim() != 2 || idx_k_cache.ndim() != 2 ||
        idx_k_cache.shape(1) != kIndexerKeyBytes ||
        pos_q.ndim() != 1 || vis_lens.ndim() != 1) {
        throw std::invalid_argument("vf_nemochonk_dsa_indexer_score_and_hist_nax_metal invalid ranks or strides");
    }
    const int q_len = q_bf16.shape(0);
    const int h_idx = q_bf16.shape(1);
    if (q_len <= 0 || max_vis <= 0 || idx_k_cache.shape(0) <= 0 || (h_idx != 4 && h_idx != 8) ||
        w_idx.shape(0) != q_len || w_idx.shape(1) != h_idx ||
        pos_q.shape(0) != q_len || vis_lens.shape(0) != q_len) {
        throw std::invalid_argument("vf_nemochonk_dsa_indexer_score_and_hist_nax_metal invalid shapes");
    }

    static const auto nax_kernel = vf::metal_kernel(
        "vf_nemochonk_dsa_indexer_score_and_hist_nax_metal",
        {"q_bf16", "w_idx", "k_cache", "pos_q", "vis_lens", "dims", "scale_buf"},
        {"scores", "global_hist", "k_stats"},
        R"metal(
        constexpr int D = 128;
        constexpr int KPAD = 136;
        const int Q = dims[0];
        const int MAX_VIS = dims[1];
        const int CAP = dims[2];
        #if __METAL_VERSION__ >= 400
        const uint tid = thread_index_in_threadgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const int sm0 = int(threadgroup_position_in_grid.x) * 64;
        const int sn0 = int(threadgroup_position_in_grid.y) * 64;
        if (sm0 >= Q || sn0 >= MAX_VIS) return;

        const int q_end = min(sm0 + 64, Q);
        int group_max_vis = 0;
        for (int qr = sm0; qr < q_end; ++qr) {
            const int vis_s = min(pos_q[qr] + 1, CAP);
            const int vis_t = min(max(vis_lens[qr], 0), MAX_VIS);
            group_max_vis = max(group_max_vis, max(vis_s, vis_t));
        }
        if (sn0 >= group_max_vis) return;

        threadgroup bfloat k_shared[64 * KPAD];
        threadgroup float sg_k_max[4];
        threadgroup uint sg_k_lossy[4];
        static_assert(sizeof(k_shared) + sizeof(sg_k_max) + sizeof(sg_k_lossy) <= 32 * 1024);

        float local_max_k_l2_sq = 0.0f;
        uint local_lossy = 0u;
        for (uint idx = tid; idx < 64u * 32u; idx += 128u) {
            const uint lp = idx >> 5;
            const uint c4 = idx & 31u;
            const uint kd = c4 * 4u;
            const int gp = sn0 + int(lp);
            vec<bfloat, 4> v = vec<bfloat, 4>(bfloat(0.0f));
            float k_part = 0.0f;
            if (gp >= 0 && gp < group_max_vis && gp < MAX_VIS && gp < CAP) {
                const auto kp = k_cache + size_t(gp) * 132u;
                const float4 fv = nc_dsa_dequant_clut4(
                    nc_dsa_load_u32(kp + kd), kp[128u + (c4 >> 3)], kDsaE4m3Lut);
                const bfloat bx = bfloat(fv.x);
                const bfloat by = bfloat(fv.y);
                const bfloat bz = bfloat(fv.z);
                const bfloat bw = bfloat(fv.w);
                v = vec<bfloat, 4>(bx, by, bz, bw);
                if (nc_dsa_bf16_norm_unsafe(fv.x, bx) || nc_dsa_bf16_norm_unsafe(fv.y, by) ||
                    nc_dsa_bf16_norm_unsafe(fv.z, bz) || nc_dsa_bf16_norm_unsafe(fv.w, bw)) {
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
        const float score_scale = scale_buf[0];

        float acc[2][16] = {{0.0f}, {0.0f}};
        int qrow[2][2];
        for (short tm = 0; tm < 2; ++tm) {
            for (short i = 0; i < 2; ++i) {
                qrow[tm][i] = min(sm + tm * 16 + fm + i * 8, Q - 1);
            }
        }

        if (sm < Q && sn < MAX_VIS && sn < group_max_vis) {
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
            const int qs = H_IDX * D;
            for (int h = 0; h < H_IDX; ++h) {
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
                    q_bf16 + size_t(qrow[0][0]) * qs + h * D + fn,
                    q_bf16 + size_t(qrow[0][1]) * qs + h * D + fn,
                    q_bf16 + size_t(qrow[1][0]) * qs + h * D + fn,
                    q_bf16 + size_t(qrow[1][1]) * qs + h * D + fn
                };
                for (short kk = 0; kk < D; kk += 16) {
                    const vec<bfloat, 4> v0 = *(const device vec<bfloat, 4>*)(p[0] + kk);
                    const vec<bfloat, 4> v1 = *(const device vec<bfloat, 4>*)(p[1] + kk);
                    const vec<bfloat, 4> v2 = *(const device vec<bfloat, 4>*)(p[2] + kk);
                    const vec<bfloat, 4> v3 = *(const device vec<bfloat, 4>*)(p[3] + kk);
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
                    const float w0 = w_idx[size_t(qrow[0][i]) * H_IDX + h];
                    const float w1 = w_idx[size_t(qrow[1][i]) * H_IDX + h];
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
                if (s >= Q) continue;
                const int pq = pos_q[s];
                const int vis_score = min(pq + 1, CAP);
                const int vis_topk = min(max(vis_lens[s], 0), MAX_VIS);
                device ushort* row_scores = scores + size_t(s) * MAX_VIS;
                device atomic_uint* row_hist =
                    (device atomic_uint*)(global_hist + size_t(s) * 2048u);
                uint last_bin = 0xFFFFFFFFu;
                uint run_cnt = 0u;
                for (short tn = 0; tn < 2; ++tn) {
                    const int p0 = sn + tn * 16 + fn;
                    if (p0 >= vis_topk) continue;
                    if (p0 + 3 < vis_topk) {
                        ushort k16s[4];
                        #pragma unroll
                        for (short j = 0; j < 4; ++j) {
                            const int p = p0 + j;
                            const float val = (p < vis_score && p <= pq)
                                ? (acc[tm][tn * 8 + i * 4 + j] * score_scale)
                                : -INFINITY;
                            const uint dk = nc_dsa_f32_to_desc_key(val);
                            k16s[j] = ushort(dk >> 16);
                            const uint bin = nc_dsa_hi_bin(dk);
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
                            if (p >= vis_topk) continue;
                            const float val = (p < vis_score && p <= pq)
                                ? (acc[tm][tn * 8 + i * 4 + j] * score_scale)
                                : -INFINITY;
                            const uint dk = nc_dsa_f32_to_desc_key(val);
                            row_scores[p] = ushort(dk >> 16);
                            const uint bin = nc_dsa_hi_bin(dk);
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
        (void)D; (void)KPAD; (void)Q; (void)MAX_VIS; (void)CAP;
        #endif
        )metal",
        dsa_nax_metal_header());

    const std::array<int32_t, 3> dims_host = {q_len, max_vis, idx_k_cache.shape(0)};
    const float score_scale = 1.0f / std::sqrt(static_cast<float>(kIndexerHeadDim * h_idx));
    Array dims(dims_host.data(), {3}, mx::int32);
    Array scale_buf(&score_scale, {1}, mx::float32);
    Array q_in = mx::contiguous(q_bf16);
    Array w_in = mx::contiguous(w_idx.dtype() == mx::float32 ? w_idx : mx::astype(w_idx, mx::float32));
    Array k_in = mx::contiguous(idx_k_cache);
    Array p_in = mx::contiguous(pos_q.dtype() == mx::int32 ? pos_q : mx::astype(pos_q, mx::int32));
    Array v_in = mx::contiguous(vis_lens.dtype() == mx::int32 ? vis_lens : mx::astype(vis_lens, mx::int32));

    auto outs = nax_kernel(
        {q_in, w_in, k_in, p_in, v_in, dims, scale_buf},
        {{q_len, max_vis}, {q_len, 2048}, {2}}, {mx::uint16, mx::uint32, mx::uint32},
        {((q_len + 63) / 64) * 128, (max_vis + 63) / 64, 1}, {128, 1, 1},
        {{"H_IDX", h_idx}}, 0.0f, false, {});
    return {std::move(outs[0]), std::move(outs[1]), std::move(outs[2])};
}

// Bit-exact 0-ULP Top-K selector over NAX scores and L2 global histogram.
// Uses a norm-driven Weyl order-statistic cutoff band with exact FP32 rescoring
// and an in-kernel streaming exact fallback on lossy inputs or band overflow.
inline Array vf_nemochonk_dsa_topk_from_global_hist_exact_metal(
    const Array& scores,      // [Q, max_vis] uint16 (desc_key >> 16)
    const Array& vis_lens,    // [Q] int32
    const Array& global_hist, // [Q, 2048] uint32
    const Array& q_idx_fp8,   // [Q, H_idx, 132] uint8
    const Array& w_idx,       // [Q, H_idx] FP32 or BF16
    const Array& idx_k_cache, // [capacity, 132] uint8
    const Array& pos_q,       // [Q] int32
    const Array& k_stats,     // [2] uint32
    int top_k = kDefaultTopK) {
    if (scores.ndim() != 2 || vis_lens.ndim() != 1 || global_hist.ndim() != 2 ||
        q_idx_fp8.ndim() != 3 || w_idx.ndim() != 2 || idx_k_cache.ndim() != 2 ||
        pos_q.ndim() != 1 || k_stats.ndim() != 1) {
        throw std::invalid_argument("vf_nemochonk_dsa_topk_from_global_hist_exact_metal invalid ranks");
    }
    const int q_len = scores.shape(0);
    const int max_vis = scores.shape(1);
    const int h_idx = q_idx_fp8.shape(1);
    const int cap = idx_k_cache.shape(0);
    if (q_len <= 0 || max_vis <= 0 || cap <= 0 || top_k <= 0 ||
        scores.dtype() != mx::uint16 ||
        (h_idx != 4 && h_idx != 8) ||
        q_idx_fp8.shape(0) != q_len || q_idx_fp8.shape(2) != kIndexerKeyBytes ||
        w_idx.shape(0) != q_len || w_idx.shape(1) != h_idx ||
        idx_k_cache.shape(1) != kIndexerKeyBytes ||
        pos_q.shape(0) != q_len || vis_lens.shape(0) != q_len ||
        global_hist.shape(0) != q_len || global_hist.shape(1) != 2048 ||
        global_hist.dtype() != mx::uint32 ||
        k_stats.shape(0) != 2 || k_stats.dtype() != mx::uint32) {
        throw std::invalid_argument("vf_nemochonk_dsa_topk_from_global_hist_exact_metal invalid args");
    }
    if (top_k > kDefaultTopK) {
        Array exact_scores = vf_nemochonk_dsa_indexer_score_metal(
            q_idx_fp8, w_idx, idx_k_cache, pos_q, max_vis, false);
        return vf_nemochonk_dsa_indexer_topk_metal(exact_scores, vis_lens, top_k);
    }

    static const auto exact_capture_kernel = vf::metal_kernel(
        "vf_nemochonk_dsa_topk_from_global_hist_exact_metal",
        {"scores", "vis_lens", "global_hist", "q_fp8", "w_idx", "k_cache", "pos_q", "k_stats", "dims", "scale_buf"},
        {"out"},
        R"metal(
        const uint q = threadgroup_position_in_grid.x;
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint Q = uint(dims[0]);
        const uint MAX_VIS = uint(dims[1]);
        const uint TOPK = uint(dims[2]);
        const uint CAP = uint(dims[3]);
        if (q >= Q) return;

        const uint vis = min(uint(max(vis_lens[q], 0)), MAX_VIS);
        const int pq = pos_q[q];
        const int vis_score = min(pq + 1, int(CAP));
        const float score_scale = scale_buf[0];
        const auto row_s = scores + size_t(q) * MAX_VIS;
        device int* dst = out + size_t(q) * TOPK;

        threadgroup atomic_uint smem[7680];
        threadgroup uint sg_totals[8];
        threadgroup float w_sram[8];
        threadgroup float sg_norms[8];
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
            sizeof(smem) + sizeof(sg_totals) + sizeof(w_sram) + sizeof(sg_norms) + 64u <= 32u * 1024u);

        threadgroup float* q_sram = (threadgroup float*)(&smem[6144]);

        // Phase 0: unpack query row into SRAM and compute Weyl error bound delta_q.
        if (tid < 8u) {
            sg_totals[tid] = 0u;
            sg_norms[tid] = 0.0f;
            w_sram[tid] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < uint(H_IDX) * 32u) {
            const uint h = tid >> 5;
            const uint c4 = tid & 31u;
            const auto qp = q_fp8 + (size_t(q) * uint(H_IDX) + h) * 132u;
            const float4 fv = nc_dsa_dequant_clut4(
                nc_dsa_load_u32(qp + c4 * 4u), qp[128u + (c4 >> 3)], kDsaE4m3Lut);
            *(threadgroup float4*)(&q_sram[h * 128u + c4 * 4u]) = fv;
            const bfloat bx = bfloat(fv.x);
            const bfloat by = bfloat(fv.y);
            const bfloat bz = bfloat(fv.z);
            const bfloat bw = bfloat(fv.w);
            const uint my_lossy = uint(
                nc_dsa_bf16_norm_unsafe(fv.x, bx) || nc_dsa_bf16_norm_unsafe(fv.y, by) ||
                nc_dsa_bf16_norm_unsafe(fv.z, bz) || nc_dsa_bf16_norm_unsafe(fv.w, bw));
            const float q_part = ((fv.x * fv.x + fv.y * fv.y) + fv.z * fv.z) + fv.w * fv.w;
            const float q_l2_sq = simd_sum(q_part);
            uint sg_l = simd_any(my_lossy != 0u) ? 1u : 0u;
            if (lane == 0u) {
                const float wh = w_idx[size_t(q) * uint(H_IDX) + h];
                w_sram[h] = wh;
                if (!isfinite(wh) || !isfinite(q_l2_sq)) {
                    sg_l = 1u;
                } else {
                    sg_norms[h] = fabs(wh) * sqrt(max(q_l2_sq, 0.0f));
                }
                sg_totals[h] = sg_l;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float q_w_norm = 0.0f;
        uint lossy_q = 0u;
        bool all_w_nonpos = true;
        #pragma unroll
        for (uint h = 0u; h < uint(H_IDX); ++h) {
            q_w_norm += sg_norms[h];
            lossy_q |= sg_totals[h];
            if (!(w_sram[h] <= 0.0f)) all_w_nonpos = false;
        }
        const float k_max_l2_sq = as_type<float>(k_stats[0]);
        const uint lossy_k = k_stats[1];
        const float K_max = sqrt(max(k_max_l2_sq, 0.0f));
        const float max_unscaled_score = q_w_norm * K_max;
        const float delta_q = (1.0f / 16384.0f) * score_scale * max_unscaled_score;
        bool force_fallback =
            (lossy_q != 0u) || (lossy_k != 0u) || !isfinite(k_max_l2_sq) ||
            !isfinite(max_unscaled_score) || (max_unscaled_score > 0x1.0p126f) || !isfinite(delta_q);
        const bool inputs_exact_bf16 = !force_fallback;

        if (vis <= TOPK) {
            if (!force_fallback) {
                for (uint i = tid; i < TOPK; i += 256u) {
                    dst[i] = (i < vis && nc_dsa_key16_is_finite(row_s[i])) ? int(i) : -1;
                }
            } else {
                for (uint p = sg; p < vis; p += 8u) {
                    const float sc = nc_dsa_exact_score_key_sg<uint(H_IDX)>(
                        q_sram, w_sram, k_cache, kDsaE4m3Lut, p, pq, vis_score, score_scale, lane);
                    if (lane == 0u) {
                        dst[p] = isfinite(sc) ? int(p) : -1;
                    }
                }
                for (uint i = vis + tid; i < TOPK; i += 256u) {
                    dst[i] = -1;
                }
            }
            return;
        }

        uint K_lo = 0u;
        uint K_hi = 0xFFFFFFFFu;
        uint u16_lo = 0u;
        uint u16_hi = 0xFFFFu;
        uint u16_mid_hi = 0xFFFFu;
        if (!force_fallback) {
            if (tid == 0u) {
                tg_cutoff_bin = 2029u;
                tg_strict_tot = 0u;
                tg_bucket_cnt = 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const auto row_hist = global_hist + size_t(q) * 2048u;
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
                if (running < TOPK && TOPK <= running + c) {
                    tg_cutoff_bin = b0 + i;
                    tg_strict_tot = running;
                    tg_bucket_cnt = c;
                }
                running += c;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint bin_lo = 0u;
            uint bin_hi = 0u;
            nc_dsa_hi_bin_range(tg_cutoff_bin, bin_lo, bin_hi);
            const uint coarse_span = bin_hi - bin_lo;
            const uint vec_end_r = vis & ~3u;
            if (coarse_span > 0u && tg_bucket_cnt > 512u) {
                const uint b16_lo = bin_lo >> 16;
                const uint b16_hi = bin_hi >> 16;
                uint delta_prefix = 0u;
                uint rem = TOPK - tg_strict_tot;
                if (coarse_span <= 0x1FFFFu) {
                    uint c0 = 0u;
                    for (uint pos = tid * 4u; pos < vec_end_r; pos += 1024u) {
                        const ushort4 v = nc_dsa_load_u16x4(row_s + pos);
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
                        const ushort4 v = nc_dsa_load_u16x4(row_s + pos);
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

            const float s_hi = nc_dsa_desc_key_to_f32(bin_lo);
            const float s_lo = nc_dsa_desc_key_to_f32(bin_hi);
            if (!isfinite(s_lo) || !isfinite(s_hi)) {
                force_fallback = true;
            } else {
                const float margin = 2.001f * delta_q + 1e-37f;
                const float B_hi = s_hi + margin;
                const float B_lo = s_lo - margin;
                if (!isfinite(B_hi) || !isfinite(B_lo)) {
                    force_fallback = true;
                } else {
                    K_lo = nc_dsa_f32_to_desc_key(B_hi);
                    K_hi = nc_dsa_f32_to_desc_key(B_lo);
                    u16_lo = K_lo >> 16;
                    u16_hi = K_hi >> 16;
                    u16_mid_hi = bin_hi >> 16;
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
                uint d_ppos[4];
                uint d_cnt = 0u;
                uint b_pos[4];
                uint b_cnt = 0u;
                if (pos < vec_end) {
                    const ushort4 v = nc_dsa_load_u16x4(row_s + pos);
                    const ushort vals[4] = {v.x, v.y, v.z, v.w};
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        const uint k16 = uint(vals[i]);
                        if (k16 < u16_lo) {
                            d_ppos[d_cnt++] = nc_dsa_key16_is_finite(vals[i]) ? (pos + i) : ((pos + i) | 0x80000000u);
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
                        if (slot < 2048u) {
                            atomic_store_explicit(&smem[slot], d_ppos[i], memory_order_relaxed);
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
                            atomic_store_explicit(&smem[2048u + slot], b_pos[i], memory_order_relaxed);
                        }
                    }
                }
            }
            if (tid < (vis - vec_end)) {
                const uint p = vec_end + tid;
                const ushort k16_u = row_s[p];
                const uint k16 = uint(k16_u);
                if (k16 < u16_lo) {
                    const uint slot = atomic_fetch_add_explicit(&def_cursor, 1u, memory_order_relaxed);
                    if (slot < 2048u) {
                        atomic_store_explicit(
                            &smem[slot], nc_dsa_key16_is_finite(k16_u) ? p : (p | 0x80000000u), memory_order_relaxed);
                    }
                } else if (k16 <= u16_hi) {
                    const uint slot = atomic_fetch_add_explicit(&band_cursor, 1u, memory_order_relaxed);
                    if (slot < 2048u) {
                        atomic_store_explicit(&smem[2048u + slot], p, memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            n_def = atomic_load_explicit(&def_cursor, memory_order_relaxed);
            n_band = atomic_load_explicit(&band_cursor, memory_order_relaxed);
            if (n_def > TOPK || n_band > 2048u || (n_def + n_band) < TOPK) {
                force_fallback = true;
            }
        }

        if (!force_fallback) {
            const uint need = TOPK - n_def;
            if (need > 0u) {
                // Phase 2: exact FP32 rescoring of cutoff band candidates in parallel.
                for (uint b_idx = sg; b_idx < n_band; b_idx += 8u) {
                    const uint p = atomic_load_explicit(&smem[2048u + b_idx], memory_order_relaxed);
                    const float sc = nc_dsa_exact_score_key_sg<uint(H_IDX)>(
                        q_sram, w_sram, k_cache, kDsaE4m3Lut, p, pq, vis_score, score_scale, lane);
                    if (lane == 0u) {
                        atomic_store_explicit(
                            &smem[4096u + b_idx], nc_dsa_f32_to_desc_key(sc), memory_order_relaxed);
                        if (!isfinite(sc)) {
                            atomic_store_explicit(&smem[2048u + b_idx], p | 0x80000000u, memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // Phase 3: 4-pass 256-bin SRAM radix selection over band_key with position tie-break.
                constexpr uint kHistOff = 6144u;
                uint key_prefix = 0u;
                uint rem = need;
                uint eq_cnt = 0u;
                for (int pass = 0; pass < 4; ++pass) {
                    const uint sh = uint((3 - pass) * 8);
                    const uint mask = (pass == 0) ? 0u : (~0u << (sh + 8u));
                    atomic_store_explicit(&smem[kHistOff + tid], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint idx = tid; idx < n_band; idx += 256u) {
                        const uint k = atomic_load_explicit(&smem[4096u + idx], memory_order_relaxed);
                        if ((k & mask) == key_prefix) {
                            atomic_fetch_add_explicit(
                                &smem[kHistOff + ((k >> sh) & 255u)], 1u, memory_order_relaxed);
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
                            if (atomic_load_explicit(&smem[4096u + idx], memory_order_relaxed) == cutoff_key) {
                                const uint p = atomic_load_explicit(
                                    &smem[2048u + idx], memory_order_relaxed) & 0x7FFFFFFFu;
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
                    const uint k = atomic_load_explicit(&smem[4096u + idx], memory_order_relaxed);
                    const uint ppos = atomic_load_explicit(&smem[2048u + idx], memory_order_relaxed);
                    if (k < cutoff_key || (k == cutoff_key && ((ppos & 0x7FFFFFFFu) <= max_tie_pos))) {
                        my_wins[my_cnt++] = ppos;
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
            // Fast early-exit when all weights are non-positive and no inputs are lossy:
            // every finite exact score is <= 0.0f, so the first TOPK positions with exact score 0.0f
            // are guaranteed to be the exact Top-K.
            bool early_done = false;
            if (inputs_exact_bf16 && all_w_nonpos && n_def == 0u) {
                const float delta_coeff = (1.0f / 16384.0f) * score_scale * q_w_norm;
                const float zero_margin = 1.001f * delta_q + 1e-37f;
                const uint K_zero_hi = isfinite(-zero_margin)
                    ? nc_dsa_f32_to_desc_key(-zero_margin)
                    : 0xFFFFFFFFu;
                const uint u16_zero_hi = K_zero_hi >> 16;
                if (tid == 0u) {
                    atomic_store_explicit(&def_cursor, 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint collected = 0u;
                for (uint p_base = 0u; p_base < vis && collected < TOPK; p_base += 256u) {
                    const uint chunk_n = min(256u, vis - p_base);
                    if (tid == 0u) {
                        atomic_store_explicit(&band_cursor, 0u, memory_order_relaxed);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    bool cand = false;
                    if (tid < chunk_n) {
                        const uint k16 = uint(row_s[p_base + tid]);
                        if (k16 <= u16_zero_hi) {
                            const float sv_hi = nc_dsa_desc_key_to_f32(k16 << 16);
                            const float dp = nc_dsa_key_delta_bound(k_cache, p_base + tid, CAP, delta_coeff, delta_q);
                            cand = !isfinite(sv_hi) || (sv_hi >= -(1.001f * dp + 1e-37f));
                        }
                    }
                    const uint c_cnt = simd_sum(uint(cand));
                    if (c_cnt > 0u) {
                        const uint c_loc = simd_prefix_exclusive_sum(uint(cand));
                        uint c_base = 0u;
                        if (lane == 0u) {
                            c_base = atomic_fetch_add_explicit(&band_cursor, c_cnt, memory_order_relaxed);
                        }
                        c_base = simd_broadcast_first(c_base);
                        if (cand) {
                            atomic_store_explicit(&smem[2048u + c_base + c_loc], p_base + tid, memory_order_relaxed);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const uint n_c = atomic_load_explicit(&band_cursor, memory_order_relaxed);
                    for (uint ci = sg; ci < n_c; ci += 8u) {
                        const uint p = atomic_load_explicit(&smem[2048u + ci], memory_order_relaxed);
                        const float sc = nc_dsa_exact_score_key_sg<uint(H_IDX)>(
                            q_sram, w_sram, k_cache, kDsaE4m3Lut, p, pq, vis_score, score_scale, lane);
                        if (lane == 0u) {
                            atomic_store_explicit(
                                &smem[2304u + ci], (sc == 0.0f) ? p : 0xFFFFFFFFu, memory_order_relaxed);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    // Collect exact zeros in ascending position order via smem[2304..2304+n_c).
                    // Note: band_cursor compaction across simdgroups is not globally sorted across
                    // simdgroups, so sort the tiny <=256 chunk or mark in bitmask by chunk offset.
                    if (tid < chunk_n) {
                        atomic_store_explicit(&smem[2560u + tid], 0u, memory_order_relaxed);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid < n_c) {
                        const uint zp = atomic_load_explicit(&smem[2304u + tid], memory_order_relaxed);
                        if (zp != 0xFFFFFFFFu) {
                            atomic_store_explicit(&smem[2560u + (zp - p_base)], 1u, memory_order_relaxed);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const uint is_z = (tid < chunk_n)
                        ? atomic_load_explicit(&smem[2560u + tid], memory_order_relaxed)
                        : 0u;
                    const uint z_sg = simd_sum(is_z);
                    const uint z_loc = simd_prefix_exclusive_sum(is_z);
                    if (lane == 0u) sg_totals[sg] = z_sg;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint z_rank = z_loc;
                    uint ch_z_tot = 0u;
                    for (uint s = 0u; s < 8u; ++s) {
                        if (s < sg) z_rank += sg_totals[s];
                        ch_z_tot += sg_totals[s];
                    }
                    if (is_z != 0u && (collected + z_rank) < TOPK) {
                        atomic_store_explicit(&smem[collected + z_rank], p_base + tid, memory_order_relaxed);
                    }
                    collected += ch_z_tot;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (collected >= TOPK) {
                    early_done = true;
                }
            }

            if (!early_done) {
            // In-kernel safe fallback: streaming exact FP32 2048-bin radix Top-K with zero host sync.
            // Uses 8 threads per key (32 keys per iteration) for H_IDX=4 and 16 threads per key
            // (16 keys per iteration) for H_IDX=8, matching qtile_kernel_h4/h8 bit-for-bit.
            const bool band_filter = inputs_exact_bf16 && (n_def < TOPK) && ((n_def + n_band) >= TOPK) && (u16_lo <= u16_hi);
            constexpr uint kSubMask = (H_IDX == 4) ? 7u : 15u;
            constexpr uint kSubShift = (H_IDX == 4) ? 3u : 4u;
            constexpr uint kKeysPerSg = (H_IDX == 4) ? 4u : 2u;
            constexpr uint kKeysPerIter = 8u * kKeysPerSg;
            constexpr uint kVecsPerSub = (H_IDX == 4) ? 4u : 2u;
            const uint fb_sub = lane & kSubMask;
            const uint fb_ksub = lane >> kSubShift;
            const uint fb_key_off = sg * kKeysPerSg + fb_ksub;
            const uint fb_cbase = fb_sub * (kVecsPerSub * 4u);
            const uint fb_gidx = fb_cbase >> 5;
            float4 fb_q4[4][4];
            float4 fb_q8[8][2];
            if (H_IDX == 4) {
                #pragma unroll
                for (uint h = 0u; h < 4u; ++h) {
                    #pragma unroll
                    for (uint v = 0u; v < 4u; ++v) {
                        fb_q4[h][v] = *(const threadgroup float4*)(&q_sram[h * 128u + fb_cbase + v * 4u]);
                    }
                }
            } else {
                #pragma unroll
                for (uint h = 0u; h < 8u; ++h) {
                    #pragma unroll
                    for (uint v = 0u; v < 2u; ++v) {
                        fb_q8[h][v] = *(const threadgroup float4*)(&q_sram[h * 128u + fb_cbase + v * 4u]);
                    }
                }
            }
            #define FB_SCORE_KEY(P_) ((H_IDX == 4) \
                ? nc_dsa_exact_score_key_h4_reg(fb_q4, w_sram, k_cache, kDsaE4m3Lut, (P_), pq, vis_score, score_scale, fb_cbase, fb_gidx) \
                : nc_dsa_exact_score_key_h8_reg(fb_q8, w_sram, k_cache, kDsaE4m3Lut, (P_), pq, vis_score, score_scale, fb_cbase, fb_gidx))

            for (uint b = tid; b < 2048u; b += 256u) {
                atomic_store_explicit(&smem[b], 0u, memory_order_relaxed);
            }
            if (tid == 0u) {
                tg_cutoff_bin = 2029u;
                tg_strict_tot = 0u;
                tg_bucket_cnt = 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint fb_target = band_filter ? (TOPK - n_def) : TOPK;
            const float fb_delta_coeff = (1.0f / 16384.0f) * score_scale * q_w_norm;
            bool use_t_floor = false;
            float t_floor = -INFINITY;

            if (band_filter && u16_mid_hi >= u16_lo && u16_mid_hi < u16_hi) {
                // Pass 1a: score upper sub-band [u16_lo, u16_mid_hi] to establish a rigorous lower
                // bound t_floor <= t_exact, then prune lower sub-band keys with sv_hi + m_p < t_floor.
                for (uint p = fb_key_off; p < vis; p += kKeysPerIter) {
                    const uint k16 = uint(row_s[p]);
                    if (k16 < u16_lo || k16 > u16_mid_hi) continue;
                    const float sc = FB_SCORE_KEY(p);
                    if (fb_sub == 0u) {
                        atomic_fetch_add_explicit(
                            &smem[nc_dsa_hi_bin(nc_dsa_f32_to_desc_key(sc))], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint u_sum = 0u;
                const uint ub0 = tid * 8u;
                uint u_c[8];
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    u_c[i] = atomic_load_explicit(&smem[ub0 + i], memory_order_relaxed);
                    u_sum += u_c[i];
                }
                const uint u_sg = simd_sum(u_sum);
                const uint u_le = simd_prefix_exclusive_sum(u_sum);
                if (lane == 0u) sg_totals[sg] = u_sg;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint u_run = u_le;
                for (uint s = 0u; s < sg; ++s) u_run += sg_totals[s];
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    if (u_run < fb_target && fb_target <= u_run + u_c[i]) {
                        tg_cutoff_bin = ub0 + i;
                    }
                    u_run += u_c[i];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint fl_lo = 0u, fl_hi = 0u;
                nc_dsa_hi_bin_range(tg_cutoff_bin, fl_lo, fl_hi);
                const float cand_floor = nc_dsa_desc_key_to_f32(fl_hi);
                if (isfinite(cand_floor)) {
                    use_t_floor = true;
                    t_floor = cand_floor;
                }
                if (tid == 0u) {
                    tg_cutoff_bin = 2029u;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // Pass 1b: score only lower sub-band keys (u16_mid_hi, u16_hi] that can reach t_floor.
                for (uint p = fb_key_off; p < vis; p += kKeysPerIter) {
                    const uint k16 = uint(row_s[p]);
                    if (k16 <= u16_mid_hi || k16 > u16_hi) continue;
                    if (use_t_floor) {
                        const float sv_hi = nc_dsa_desc_key_to_f32(k16 << 16);
                        const float dp = nc_dsa_key_delta_bound(k_cache, p, CAP, fb_delta_coeff, delta_q);
                        if (isfinite(sv_hi) && sv_hi + (1.001f * dp + 1e-37f) < t_floor) continue;
                    }
                    const float sc = FB_SCORE_KEY(p);
                    if (fb_sub == 0u) {
                        atomic_fetch_add_explicit(
                            &smem[nc_dsa_hi_bin(nc_dsa_f32_to_desc_key(sc))], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                for (uint p = fb_key_off; p < vis; p += kKeysPerIter) {
                    if (band_filter) {
                        const uint k16 = uint(row_s[p]);
                        if (k16 < u16_lo || k16 > u16_hi) continue;
                    }
                    const float sc = FB_SCORE_KEY(p);
                    if (fb_sub == 0u) {
                        atomic_fetch_add_explicit(
                            &smem[nc_dsa_hi_bin(nc_dsa_f32_to_desc_key(sc))], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            uint blk_sum = 0u;
            const uint b0 = tid * 8u;
            uint bin_c[8];
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const uint c = atomic_load_explicit(&smem[b0 + i], memory_order_relaxed);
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
                if (running < fb_target && fb_target <= running + c) {
                    tg_cutoff_bin = b0 + i;
                    tg_strict_tot = running;
                    tg_bucket_cnt = c;
                }
                running += c;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint cutoff_bin = tg_cutoff_bin;
            const uint strict_tot = tg_strict_tot;
            const uint bucket_cnt = tg_bucket_cnt;
            const uint fb_need = fb_target - strict_tot;
            uint bin_lo = 0u;
            uint bin_hi = 0u;
            nc_dsa_hi_bin_range(cutoff_bin, bin_lo, bin_hi);
            const uint span = bin_hi - bin_lo;
            const uint total_cands = strict_tot + bucket_cnt;
            const uint out_off = band_filter ? n_def : 0u;

            if (span == 0u) {
                const uint cutoff_key = bin_lo;
                if (tid == 0u) {
                    atomic_store_explicit(&def_cursor, out_off, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint eq_seen = 0u;
                for (uint p_base = 0u; p_base < vis; p_base += 256u) {
                    const uint chunk_n = min(256u, vis - p_base);
                    for (uint c = sg; c < chunk_n; c += 8u) {
                        const uint p = p_base + c;
                        if (band_filter) {
                            const uint k16 = uint(row_s[p]);
                            if (k16 < u16_lo || k16 > u16_hi) {
                                if (lane == 0u) {
                                    atomic_store_explicit(&smem[2048u + c], 0xFFFFFFFFu, memory_order_relaxed);
                                    atomic_store_explicit(&smem[2304u + c], 0xFFFFFFFFu, memory_order_relaxed);
                                }
                                continue;
                            }
                        }
                        const float sc = nc_dsa_exact_score_key_sg<uint(H_IDX)>(
                            q_sram, w_sram, k_cache, kDsaE4m3Lut, p, pq, vis_score, score_scale, lane);
                        if (lane == 0u) {
                            atomic_store_explicit(
                                &smem[2048u + c], nc_dsa_f32_to_desc_key(sc), memory_order_relaxed);
                            atomic_store_explicit(
                                &smem[2304u + c], isfinite(sc) ? p : (p | 0x80000000u), memory_order_relaxed);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const bool valid_t = (tid < chunk_n);
                    const uint k = valid_t ? atomic_load_explicit(&smem[2048u + tid], memory_order_relaxed) : 0xFFFFFFFFu;
                    const uint ppos = valid_t ? atomic_load_explicit(&smem[2304u + tid], memory_order_relaxed) : 0xFFFFFFFFu;
                    const uint is_eq = uint(valid_t && (ppos != 0xFFFFFFFFu) && (k == cutoff_key));
                    uint eq_rank = fb_need;
                    if (eq_seen < fb_need) {
                        const uint eq_sg = simd_sum(is_eq);
                        const uint eq_loc = simd_prefix_exclusive_sum(is_eq);
                        if (lane == 0u) sg_totals[sg] = eq_sg;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        eq_rank = eq_loc;
                        uint ch_eq_tot = 0u;
                        for (uint s = 0u; s < 8u; ++s) {
                            if (s < sg) eq_rank += sg_totals[s];
                            ch_eq_tot += sg_totals[s];
                        }
                        eq_rank += eq_seen;
                        eq_seen += ch_eq_tot;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    const bool win = valid_t && (ppos != 0xFFFFFFFFu) &&
                        (k < cutoff_key || (k == cutoff_key && eq_rank < fb_need));
                    const uint w_cnt = simd_sum(uint(win));
                    if (w_cnt > 0u) {
                        const uint w_loc = simd_prefix_exclusive_sum(uint(win));
                        uint w_base = 0u;
                        if (lane == 0u) {
                            w_base = atomic_fetch_add_explicit(&def_cursor, w_cnt, memory_order_relaxed);
                        }
                        w_base = simd_broadcast_first(w_base);
                        if (win) {
                            atomic_store_explicit(&smem[w_base + w_loc], ppos, memory_order_relaxed);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else if (total_cands <= 3072u) {
                if (tid == 0u) {
                    atomic_store_explicit(&def_cursor, 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint p = fb_key_off; p < vis; p += kKeysPerIter) {
                    if (band_filter) {
                        const uint k16 = uint(row_s[p]);
                        if (k16 < u16_lo || k16 > u16_hi) continue;
                        if (use_t_floor && k16 > u16_mid_hi) {
                            const float sv_hi = nc_dsa_desc_key_to_f32(k16 << 16);
                            const float dp = nc_dsa_key_delta_bound(k_cache, p, CAP, fb_delta_coeff, delta_q);
                            if (isfinite(sv_hi) && sv_hi + (1.001f * dp + 1e-37f) < t_floor) continue;
                        }
                    }
                    const float sc = FB_SCORE_KEY(p);
                    if (fb_sub == 0u) {
                        const uint k = nc_dsa_f32_to_desc_key(sc);
                        if (k <= bin_hi) {
                            const uint slot = atomic_fetch_add_explicit(&def_cursor, 1u, memory_order_relaxed);
                            atomic_store_explicit(&smem[slot], k, memory_order_relaxed);
                            atomic_store_explicit(
                                &smem[3072u + slot],
                                isfinite(sc) ? p : (p | 0x80000000u),
                                memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                constexpr uint kHistOff = 6144u;
                uint delta_prefix = 0u;
                uint rem = fb_need;
                if (span <= 0x1FFFFu) {
                    uint c0 = 0u;
                    for (uint idx = tid; idx < total_cands; idx += 256u) {
                        const uint k = atomic_load_explicit(&smem[idx], memory_order_relaxed);
                        if (k >= bin_lo && k <= bin_hi && ((k - bin_lo) < 0x10000u)) ++c0;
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
                        rem -= tg_scalar;
                    }
                } else {
                    atomic_store_explicit(&smem[kHistOff + tid], 0u, memory_order_relaxed);
                    atomic_store_explicit(&smem[kHistOff + tid + 256u], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint idx = tid; idx < total_cands; idx += 256u) {
                        const uint k = atomic_load_explicit(&smem[idx], memory_order_relaxed);
                        if (k >= bin_lo && k <= bin_hi) {
                            const uint d = k - bin_lo;
                            atomic_fetch_add_explicit(&smem[kHistOff + ((d >> 16) & 511u)], 1u, memory_order_relaxed);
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
                    if (before < rem && rem <= before + c0) {
                        tg_cut_bin = tid * 2u;
                        tg_cut_rem = rem - before;
                        tg_cut_cnt = c0;
                    } else if (before + c0 < rem && rem <= before + ps) {
                        tg_cut_bin = tid * 2u + 1u;
                        tg_cut_rem = rem - (before + c0);
                        tg_cut_cnt = c1;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    delta_prefix = tg_cut_bin << 16;
                    rem = tg_cut_rem;
                }

                for (int pass = 0; pass < 2; ++pass) {
                    const uint sh = (pass == 0) ? 8u : 0u;
                    const uint mask = (pass == 0) ? 0xFFFF0000u : 0xFFFFFF00u;
                    atomic_store_explicit(&smem[kHistOff + tid], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint idx = tid; idx < total_cands; idx += 256u) {
                        const uint k = atomic_load_explicit(&smem[idx], memory_order_relaxed);
                        if (k >= bin_lo && k <= bin_hi) {
                            const uint d = k - bin_lo;
                            if ((d & mask) == delta_prefix) {
                                atomic_fetch_add_explicit(&smem[kHistOff + ((d >> sh) & 255u)], 1u, memory_order_relaxed);
                            }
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
                    delta_prefix |= (tg_cut_bin << sh);
                    rem = tg_cut_rem;
                }

                const uint cutoff_key = bin_lo + delta_prefix;
                const uint take_eq = rem;
                const uint eq_cnt = tg_cut_cnt;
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
                        for (uint idx = tid; idx < total_cands; idx += 256u) {
                            if (atomic_load_explicit(&smem[idx], memory_order_relaxed) == cutoff_key) {
                                const uint p = atomic_load_explicit(&smem[3072u + idx], memory_order_relaxed) & 0x7FFFFFFFu;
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

                uint my_wins[12];
                uint my_cnt = 0u;
                for (uint idx = tid; idx < total_cands; idx += 256u) {
                    const uint k = atomic_load_explicit(&smem[idx], memory_order_relaxed);
                    const uint ppos = atomic_load_explicit(&smem[3072u + idx], memory_order_relaxed);
                    if (k < cutoff_key || (k == cutoff_key && ((ppos & 0x7FFFFFFFu) <= max_tie_pos))) {
                        my_wins[my_cnt++] = ppos;
                    }
                }
                const uint w_sg = simd_sum(my_cnt);
                const uint w_loc = simd_prefix_exclusive_sum(my_cnt);
                if (lane == 0u) sg_totals[sg] = w_sg;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint w_base = out_off + w_loc;
                for (uint s = 0u; s < sg; ++s) w_base += sg_totals[s];
                for (uint i = 0u; i < my_cnt; ++i) {
                    atomic_store_explicit(&smem[w_base + i], my_wins[i], memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                uint fb_u16_lo = u16_lo;
                uint fb_u16_hi = u16_hi;
                if (band_filter) {
                    const float fs_hi = nc_dsa_desc_key_to_f32(bin_lo);
                    const float fs_lo = nc_dsa_desc_key_to_f32(bin_hi);
                    const float fm = 1.001f * delta_q + 1e-37f;
                    if (isfinite(fs_hi) && isfinite(fs_lo) && isfinite(fs_hi + fm) && isfinite(fs_lo - fm)) {
                        fb_u16_lo = max(u16_lo, nc_dsa_f32_to_desc_key(fs_hi + fm) >> 16);
                        fb_u16_hi = min(u16_hi, nc_dsa_f32_to_desc_key(fs_lo - fm) >> 16);
                    }
                }
                uint delta_prefix = 0u;
                uint rem = fb_need;
                if (span <= 0x1FFFFu) {
                    uint c0 = 0u;
                    for (uint p = fb_key_off; p < vis; p += kKeysPerIter) {
                        if (band_filter) {
                            const uint k16 = uint(row_s[p]);
                            if (k16 < fb_u16_lo || k16 > fb_u16_hi) continue;
                        }
                        const float sc = FB_SCORE_KEY(p);
                        if (fb_sub == 0u) {
                            const uint k = nc_dsa_f32_to_desc_key(sc);
                            c0 += uint(k >= bin_lo && k <= bin_hi && ((k - bin_lo) < 0x10000u));
                        }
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
                        rem -= tg_scalar;
                    }
                } else {
                    atomic_store_explicit(&smem[tid], 0u, memory_order_relaxed);
                    atomic_store_explicit(&smem[tid + 256u], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint p = fb_key_off; p < vis; p += kKeysPerIter) {
                        if (band_filter) {
                            const uint k16 = uint(row_s[p]);
                            if (k16 < fb_u16_lo || k16 > fb_u16_hi) continue;
                        }
                        const float sc = FB_SCORE_KEY(p);
                        if (fb_sub == 0u) {
                            const uint k = nc_dsa_f32_to_desc_key(sc);
                            if (k >= bin_lo && k <= bin_hi) {
                                const uint d = k - bin_lo;
                                atomic_fetch_add_explicit(&smem[(d >> 16) & 511u], 1u, memory_order_relaxed);
                            }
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
                        tg_cut_rem = rem - before;
                        tg_cut_cnt = c0;
                    } else if (before + c0 < rem && rem <= before + ps) {
                        tg_cut_bin = tid * 2u + 1u;
                        tg_cut_rem = rem - (before + c0);
                        tg_cut_cnt = c1;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    delta_prefix = tg_cut_bin << 16;
                    rem = tg_cut_rem;
                }

                for (int pass = 0; pass < 2; ++pass) {
                    const uint sh = (pass == 0) ? 8u : 0u;
                    const uint mask = (pass == 0) ? 0xFFFF0000u : 0xFFFFFF00u;
                    atomic_store_explicit(&smem[tid], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint p = fb_key_off; p < vis; p += kKeysPerIter) {
                        if (band_filter) {
                            const uint k16 = uint(row_s[p]);
                            if (k16 < fb_u16_lo || k16 > fb_u16_hi) continue;
                        }
                        const float sc = FB_SCORE_KEY(p);
                        if (fb_sub == 0u) {
                            const uint k = nc_dsa_f32_to_desc_key(sc);
                            if (k >= bin_lo && k <= bin_hi) {
                                const uint d = k - bin_lo;
                                if ((d & mask) == delta_prefix) {
                                    atomic_fetch_add_explicit(&smem[(d >> sh) & 255u], 1u, memory_order_relaxed);
                                }
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const uint c_bin = atomic_load_explicit(&smem[tid], memory_order_relaxed);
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
                    delta_prefix |= (tg_cut_bin << sh);
                    rem = tg_cut_rem;
                }

                const uint cutoff_key = bin_lo + delta_prefix;
                const uint take_eq = rem;
                const uint eq_cnt = tg_cut_cnt;
                uint max_tie_pos = 0x7FFFFFFFu;
                if (take_eq < eq_cnt) {
                    uint pos_prefix = 0u;
                    uint pos_rem = take_eq;
                    const int start_shift = (vis <= (1u << 18)) ? 9 : ((vis <= (1u << 27)) ? 18 : 27);
                    for (int sh = start_shift; sh >= 0; sh -= 9) {
                        const uint pmask = (sh == start_shift) ? 0u : (~0u << uint(sh + 9));
                        atomic_store_explicit(&smem[tid], 0u, memory_order_relaxed);
                        atomic_store_explicit(&smem[tid + 256u], 0u, memory_order_relaxed);
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        for (uint p = fb_key_off; p < vis; p += kKeysPerIter) {
                            if ((p & pmask) != pos_prefix) continue;
                            if (band_filter) {
                                const uint k16 = uint(row_s[p]);
                                if (k16 < fb_u16_lo || k16 > fb_u16_hi) continue;
                            }
                            const float sc = FB_SCORE_KEY(p);
                            if (fb_sub == 0u && nc_dsa_f32_to_desc_key(sc) == cutoff_key) {
                                atomic_fetch_add_explicit(&smem[(p >> uint(sh)) & 511u], 1u, memory_order_relaxed);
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

                if (tid == 0u) {
                    atomic_store_explicit(&def_cursor, out_off, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint p = fb_key_off; p < vis; p += kKeysPerIter) {
                    if (band_filter) {
                        const ushort k16_u = row_s[p];
                        const uint k16 = uint(k16_u);
                        if (k16 < u16_lo || k16 > u16_hi) continue;
                        if (k16 < fb_u16_lo) {
                            if (fb_sub == 0u) {
                                const uint slot = atomic_fetch_add_explicit(&def_cursor, 1u, memory_order_relaxed);
                                atomic_store_explicit(
                                    &smem[slot], nc_dsa_key16_is_finite(k16_u) ? p : (p | 0x80000000u), memory_order_relaxed);
                            }
                            continue;
                        }
                        if (k16 > fb_u16_hi) continue;
                    }
                    const float sc = FB_SCORE_KEY(p);
                    if (fb_sub == 0u) {
                        const uint k = nc_dsa_f32_to_desc_key(sc);
                        if (k < cutoff_key || (k == cutoff_key && p <= max_tie_pos)) {
                            const uint slot = atomic_fetch_add_explicit(&def_cursor, 1u, memory_order_relaxed);
                            atomic_store_explicit(
                                &smem[slot],
                                isfinite(sc) ? p : (p | 0x80000000u),
                                memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (band_filter && n_def > 0u) {
                if (tid == 0u) {
                    atomic_store_explicit(&def_cursor, 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint vec_end_d = vis & ~3u;
                for (uint base = sg * 128u; base < vec_end_d; base += 1024u) {
                    const uint pos = base + lane * 4u;
                    uint d_ppos[4];
                    uint d_cnt = 0u;
                    if (pos < vec_end_d) {
                        const ushort4 v = nc_dsa_load_u16x4(row_s + pos);
                        const ushort vals[4] = {v.x, v.y, v.z, v.w};
                        #pragma unroll
                        for (uint i = 0u; i < 4u; ++i) {
                            if (uint(vals[i]) < u16_lo) {
                                d_ppos[d_cnt++] = nc_dsa_key16_is_finite(vals[i]) ? (pos + i) : ((pos + i) | 0x80000000u);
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
                            atomic_store_explicit(&smem[d_base + d_loc + i], d_ppos[i], memory_order_relaxed);
                        }
                    }
                }
                if (tid < (vis - vec_end_d)) {
                    const uint p = vec_end_d + tid;
                    const ushort k16_u = row_s[p];
                    if (uint(k16_u) < u16_lo) {
                        const uint slot = atomic_fetch_add_explicit(&def_cursor, 1u, memory_order_relaxed);
                        atomic_store_explicit(
                            &smem[slot], nc_dsa_key16_is_finite(k16_u) ? p : (p | 0x80000000u), memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            #undef FB_SCORE_KEY
            }
        }

        uint sort_n = 1u;
        while (sort_n < TOPK) sort_n <<= 1;
        for (uint i = TOPK + tid; i < sort_n; i += 256u) {
            atomic_store_explicit(&smem[i], 0xFFFFFFFFu, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sort_n > 1u) {
            nc_dsa_bitonic_sort_atomic(smem, sort_n, tid, 256u);
        }

        for (uint i = tid; i < TOPK; i += 256u) {
            const uint v = atomic_load_explicit(&smem[i], memory_order_relaxed);
            dst[i] = ((v & 0x80000000u) != 0u) ? -1 : int(v);
        }
        )metal",
        dsa_metal_header());

    const std::array<int32_t, 4> dims_host = {q_len, max_vis, top_k, cap};
    const float score_scale = 1.0f / std::sqrt(static_cast<float>(kIndexerHeadDim * h_idx));
    Array dims(dims_host.data(), {4}, mx::int32);
    Array scale_buf(&score_scale, {1}, mx::float32);
    Array sc = mx::contiguous(scores);
    Array vl = mx::contiguous(vis_lens.dtype() == mx::int32 ? vis_lens : mx::astype(vis_lens, mx::int32));
    Array gh = mx::contiguous(global_hist);
    Array q_in = mx::contiguous(q_idx_fp8);
    Array w_in = mx::contiguous(w_idx.dtype() == mx::float32 ? w_idx : mx::astype(w_idx, mx::float32));
    Array k_in = mx::contiguous(idx_k_cache);
    Array p_in = mx::contiguous(pos_q.dtype() == mx::int32 ? pos_q : mx::astype(pos_q, mx::int32));
    Array ks_in = mx::contiguous(k_stats);
    return exact_capture_kernel(
        {sc, vl, gh, q_in, w_in, k_in, p_in, ks_in, dims, scale_buf},
        {{q_len, top_k}}, {mx::int32},
        {q_len * 256, 1, 1}, {256, 1, 1}, {{"H_IDX", h_idx}}, std::nullopt, false, {})[0];
}

// Tile prefill indexer scoring and exact radix Top-K by query_tile rows so transient
// scores stay bounded. Small query batches with large visibility fuse scoring with the
// Stage 1 segmented histogram.
inline Array vf_nemochonk_dsa_indexer_score_and_topk_tiled(
    const Array& q_idx_fp8,   // [Q, H_idx, 132] uint8
    const Array& w_idx,       // [Q, H_idx] FP32 or BF16
    const Array& idx_k_cache, // [capacity, 132] uint8
    const Array& pos_q,       // [Q] int32
    const Array& vis_lens,    // [Q] int32
    int pos0,
    int top_k = kDefaultTopK,
    int query_tile = 128,
    bool force_single_row = false,
    bool allow_nax = false) {
    if (q_idx_fp8.ndim() != 3 || w_idx.ndim() != 2 || pos_q.ndim() != 1 || vis_lens.ndim() != 1) {
        throw std::invalid_argument("vf_nemochonk_dsa_indexer_score_and_topk_tiled invalid ranks");
    }
    const int q_len = q_idx_fp8.shape(0);
    const int h_idx = q_idx_fp8.shape(1);
    if (q_len <= 0 || pos0 < 0 || top_k <= 0 || query_tile <= 0 ||
        pos_q.shape(0) != q_len || vis_lens.shape(0) != q_len) {
        throw std::invalid_argument("vf_nemochonk_dsa_indexer_score_and_topk_tiled invalid args");
    }
    const int max_vis = pos0 + q_len;
    const int top_k_eff = std::min(max_vis, top_k);

    if (mx::default_device() != mx::Device::gpu) {
        Array vl_c = mx::contiguous(vis_lens.dtype() == mx::int32 ? vis_lens : mx::astype(vis_lens, mx::int32));
        Array pq_c = mx::contiguous(pos_q.dtype() == mx::int32 ? pos_q : mx::astype(pos_q, mx::int32));
        mx::eval({vl_c, pq_c});
        const int32_t* vlp = vl_c.data<int32_t>();
        const int32_t* pqp = pq_c.data<int32_t>();
        std::vector<int32_t> eff_pq(static_cast<size_t>(q_len));
        for (int r = 0; r < q_len; ++r) {
            const int vis_lim = std::clamp(vlp[r], 0, max_vis);
            eff_pq[static_cast<size_t>(r)] = std::min(pqp[r], vis_lim - 1);
        }
        Array eff_pos_q(eff_pq.data(), {q_len}, mx::int32);
        auto [scores_ref, sel_ref] = dsa_indexer_score_and_topk_ref(
            q_idx_fp8, w_idx, idx_k_cache, eff_pos_q, max_vis, top_k_eff);
        (void)scores_ref;
        mx::eval(sel_ref);
        std::vector<int32_t> sorted(
            sel_ref.data<int32_t>(),
            sel_ref.data<int32_t>() + static_cast<size_t>(q_len) * static_cast<size_t>(top_k_eff));
        for (int r = 0; r < q_len; ++r) {
            int32_t* row = sorted.data() + static_cast<size_t>(r) * static_cast<size_t>(top_k_eff);
            std::sort(row, row + top_k_eff, [](int32_t a, int32_t b) {
                if (a < 0) return false;
                if (b < 0) return true;
                return a < b;
            });
        }
        return Array(sorted.data(), {q_len, top_k_eff}, mx::int32);
    }

    if (!force_single_row && q_len <= 4 && max_vis > top_k_eff &&
        max_vis >= kDsaTopkMultiTgMinVis && top_k_eff <= kDefaultTopK) {
        const int num_segs = dsa_topk_num_segments(q_len, max_vis);
        const int seg_span = dsa_topk_seg_span(max_vis, num_segs);
        auto [scores, part_hist] = vf_nemochonk_dsa_indexer_score_and_hist_metal(
            q_idx_fp8, w_idx, idx_k_cache, pos_q, vis_lens, max_vis, num_segs, seg_span);
        Array vl = mx::contiguous(
            vis_lens.dtype() == mx::int32 ? vis_lens : mx::astype(vis_lens, mx::int32));
        return vf_nemochonk_dsa_topk_from_part_hist_metal(
            scores, vl, part_hist, top_k_eff, num_segs, seg_span);
    }

    const bool use_nax = allow_nax && !force_single_row &&
        (q_len >= 16) && (top_k_eff <= kDefaultTopK) &&
        (mx::default_device() == mx::Device::gpu) &&
        mx::metal::is_nax_available() &&
        dsa_prefill_nax_enabled();
    const int eff_query_tile = (use_nax || force_single_row) ? query_tile : std::min(query_tile, 64);

    if (q_len <= eff_query_tile) {
        if (use_nax) {
            Array q_bf16 = vf_nemochonk_dsa_unpack_q_bf16(q_idx_fp8);
            auto [scores, global_hist, k_stats] = vf_nemochonk_dsa_indexer_score_and_hist_nax_metal(
                q_bf16, w_idx, idx_k_cache, pos_q, vis_lens, max_vis);
            return vf_nemochonk_dsa_topk_from_global_hist_exact_metal(
                scores, vis_lens, global_hist, q_idx_fp8, w_idx, idx_k_cache, pos_q, k_stats, top_k_eff);
        }
        Array scores = vf_nemochonk_dsa_indexer_score_metal(
            q_idx_fp8, w_idx, idx_k_cache, pos_q, max_vis, force_single_row);
        return vf_nemochonk_dsa_indexer_topk_metal(scores, vis_lens, top_k_eff);
    }

    std::vector<Array> sel_tiles;
    std::vector<Array> pending_sel;
    sel_tiles.reserve(static_cast<size_t>((q_len + eff_query_tile - 1) / eff_query_tile));
    size_t pending_bytes = 0;
    constexpr size_t kMaxPendingScoreBytes = 256ull << 20;
    for (int q0 = 0; q0 < q_len; q0 += eff_query_tile) {
        const int q1 = std::min(q0 + eff_query_tile, q_len);
        const int tile_q = q1 - q0;
        const int tile_max_vis = pos0 + q1;
        const int tile_scores_cols = (tile_q == eff_query_tile) ? max_vis : tile_max_vis;
        const bool tile_use_nax = use_nax && (tile_q >= 16);
        const size_t tile_bytes =
            static_cast<size_t>(tile_q) * static_cast<size_t>(tile_scores_cols) *
                (tile_use_nax ? sizeof(uint16_t) : sizeof(float)) +
            (tile_use_nax ? static_cast<size_t>(tile_q) * 2048u * sizeof(uint32_t) : 0u);
        if (!tile_use_nax && !pending_sel.empty()) {
            mx::eval(pending_sel);
            mx::synchronize();
            pending_sel.clear();
            pending_bytes = 0;
        }
        if (tile_use_nax && !pending_sel.empty() && pending_bytes + tile_bytes > kMaxPendingScoreBytes) {
            mx::eval(pending_sel);
            mx::synchronize();
            pending_sel.clear();
            pending_bytes = 0;
        }
        Array q_tile = mx::slice(q_idx_fp8, {q0, 0, 0}, {q1, h_idx, kIndexerKeyBytes});
        Array w_tile = mx::slice(w_idx, {q0, 0}, {q1, h_idx});
        Array pos_tile = mx::slice(pos_q, {q0}, {q1});
        Array vis_tile = mx::slice(vis_lens, {q0}, {q1});
        Array sel_tile(0);
        if (tile_use_nax) {
            Array q_bf16 = vf_nemochonk_dsa_unpack_q_bf16(q_tile);
            auto [scores_tile, global_hist, k_stats] = vf_nemochonk_dsa_indexer_score_and_hist_nax_metal(
                q_bf16, w_tile, idx_k_cache, pos_tile, vis_tile, tile_scores_cols);
            sel_tile = vf_nemochonk_dsa_topk_from_global_hist_exact_metal(
                scores_tile, vis_tile, global_hist, q_tile, w_tile, idx_k_cache, pos_tile, k_stats, top_k_eff);
            pending_sel.push_back(sel_tile);
            pending_bytes += tile_bytes;
        } else {
            {
                Array scores_tile = vf_nemochonk_dsa_indexer_score_metal(
                    q_tile, w_tile, idx_k_cache, pos_tile, tile_scores_cols, force_single_row);
                sel_tile = vf_nemochonk_dsa_indexer_topk_metal(scores_tile, vis_tile, top_k_eff);
            }
            mx::eval(sel_tile);
            mx::synchronize();
        }
        sel_tiles.push_back(std::move(sel_tile));
    }
    if (!pending_sel.empty()) {
        mx::eval(pending_sel);
        mx::synchronize();
    }
    return mx::concatenate(std::move(sel_tiles), 0);
}

// Shared-KV SRAM Sparse NoPE MQA kernel (16:1 or 32:1, head_dim = 256, optional Split-K).
// Enforces explicit zero-fill of K_sram and V_sram on any invalid, negative, or masked slot.
inline Array vf_nemochonk_dsa_sparse_mqa_metal(
    const Array& q,        // [Q, H_q, 256] BF16
    const Array& k_cache,  // [cap, 264] uint8
    const Array& v_cache,  // [cap, 264] uint8
    const Array& sel,      // [Q, K_sel] int32 (-1 padded)
    const Array& vis_lens, // [Q] int32 (visible tokens = pos_q + 1)
    const DsaAttnConfig& cfg) {
    if (q.ndim() != 3 || k_cache.ndim() != 2 || v_cache.ndim() != 2 ||
        sel.ndim() != 2 || vis_lens.ndim() != 1) {
        throw std::invalid_argument("vf_nemochonk_dsa_sparse_mqa_metal invalid ranks");
    }
    const int q_len = q.shape(0);
    const int h_q = cfg.num_heads;
    const int k_sel = sel.shape(1);
    const int cap = k_cache.shape(0);
    if (q_len <= 0 || k_sel <= 0 || cap <= 0 || (h_q != 16 && h_q != 32) ||
        q.shape(1) != h_q || q.shape(2) != kHeadDim ||
        k_cache.shape(1) != kKvPlaneBytes || v_cache.shape() != k_cache.shape() ||
        sel.shape(0) != q_len || vis_lens.shape(0) != q_len) {
        throw std::invalid_argument("vf_nemochonk_dsa_sparse_mqa_metal invalid shapes");
    }
    if (mx::default_device() != mx::Device::gpu) {
        return dsa_sparse_mqa_ref(q, k_cache, v_cache, sel, vis_lens, cfg);
    }
    const int splits = std::max(1, cfg.split_k);

    static const auto mqa_single = vf::metal_kernel(
        "vf_nemochonk_dsa_sparse_mqa_single",
        {"q", "k_cache", "v_cache", "sel", "vis_lens", "dims", "scale_buf"},
        {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint q_row = threadgroup_position_in_grid.y;
        const uint tid = thread_index_in_threadgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;

        const uint Q = uint(dims[0]);
        const uint K_SEL = uint(dims[1]);
        const uint CAP = uint(dims[2]);
        if (q_row >= Q) return;

        const int vis = min(vis_lens[q_row], int(CAP));
        const float scale = scale_buf[0];

        constexpr uint H_PER_SG = 4u;
        constexpr uint NUM_TG_THREADS = (uint(H_Q) / H_PER_SG) * 32u;
        constexpr uint K_STRIDE = NUM_TG_THREADS >> 6;
        constexpr uint K_ITERS = 16u / K_STRIDE;
        const uint d_base = lane * 8u;

        // Load Q for this simdgroup's heads once into registers.
        float q_reg[H_PER_SG][8];
        float o_reg[H_PER_SG][8];
        float m_reg[H_PER_SG];
        float l_reg[H_PER_SG];
        #pragma unroll
        for (uint hh = 0u; hh < H_PER_SG; ++hh) {
            const uint h = sg * H_PER_SG + hh;
            const auto qp = q + (size_t(q_row) * uint(H_Q) + h) * 256u + d_base;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                q_reg[hh][i] = float(qp[i]);
                o_reg[hh][i] = 0.0f;
            }
            m_reg[hh] = -INFINITY;
            l_reg[hh] = 0.0f;
        }

        // Shared KV tile SRAM (16 KiB) and per-head softmax probabilities.
        threadgroup float kv_sram[16][256];
        threadgroup float p_sh[H_Q][16];

        const auto row_sel = sel + size_t(q_row) * K_SEL;
        const uint t0 = tid >> 6;
        const uint c4 = tid & 63u;
        const uint d_load = c4 * 4u;
        const uint sc_off = 256u + (c4 >> 3);

        for (uint base = 0u; base < K_SEL; base += 16u) {
            int my_idx = -1;
            bool my_ok = false;
            if (lane < 16u) {
                const uint k_slot = base + lane;
                const int idx = (k_slot < K_SEL) ? row_sel[k_slot] : -1;
                my_ok = (idx >= 0) && (idx < vis);
                my_idx = my_ok ? idx : -1;
            }
            const uint valid_mask = uint(simd_vote::vote_t(simd_ballot(my_ok))) & 0xFFFFu;
            if (valid_mask == 0u) {
                continue;
            }

            // 1. Load and dequantize K tile into kv_sram, zero-filling invalid lanes explicitly.
            #pragma unroll
            for (uint k = 0u; k < K_ITERS; ++k) {
                const uint t = t0 + k * K_STRIDE;
                const int idx = simd_shuffle(my_idx, t);
                float4 val = float4(0.0f);
                if (idx >= 0) {
                    const auto kp = k_cache + size_t(idx) * 264u;
                    val = nc_dsa_dequant_clut4(
                        nc_dsa_load_u32(kp + d_load), kp[sc_off], kDsaE4m3Lut);
                }
                *(threadgroup float4*)(&kv_sram[t][d_load]) = val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 2. Interleaved QK^T across H_PER_SG heads reading kv_sram once per key.
            float my_s[H_PER_SG];
            #pragma unroll
            for (uint hh = 0u; hh < H_PER_SG; ++hh) {
                my_s[hh] = -INFINITY;
            }
            #pragma unroll
            for (uint t = 0u; t < 16u; ++t) {
                const float4 k0 = *(const threadgroup float4*)(&kv_sram[t][d_base]);
                const float4 k1 = *(const threadgroup float4*)(&kv_sram[t][d_base + 4u]);
                const bool t_ok = ((valid_mask >> t) & 1u) != 0u;
                float acc[H_PER_SG];
                #pragma unroll
                for (uint hh = 0u; hh < H_PER_SG; ++hh) acc[hh] = 0.0f;
                #pragma unroll
                for (uint hh = 0u; hh < H_PER_SG; ++hh) acc[hh] = acc[hh] + q_reg[hh][0] * k0.x;
                #pragma unroll
                for (uint hh = 0u; hh < H_PER_SG; ++hh) acc[hh] = acc[hh] + q_reg[hh][1] * k0.y;
                #pragma unroll
                for (uint hh = 0u; hh < H_PER_SG; ++hh) acc[hh] = acc[hh] + q_reg[hh][2] * k0.z;
                #pragma unroll
                for (uint hh = 0u; hh < H_PER_SG; ++hh) acc[hh] = acc[hh] + q_reg[hh][3] * k0.w;
                #pragma unroll
                for (uint hh = 0u; hh < H_PER_SG; ++hh) acc[hh] = acc[hh] + q_reg[hh][4] * k1.x;
                #pragma unroll
                for (uint hh = 0u; hh < H_PER_SG; ++hh) acc[hh] = acc[hh] + q_reg[hh][5] * k1.y;
                #pragma unroll
                for (uint hh = 0u; hh < H_PER_SG; ++hh) acc[hh] = acc[hh] + q_reg[hh][6] * k1.z;
                #pragma unroll
                for (uint hh = 0u; hh < H_PER_SG; ++hh) acc[hh] = acc[hh] + q_reg[hh][7] * k1.w;
                #pragma unroll
                for (uint hh = 0u; hh < H_PER_SG; ++hh) {
                    const float dot = simd_sum(acc[hh]);
                    if (lane == t) {
                        my_s[hh] = t_ok ? (dot * scale) : -INFINITY;
                    }
                }
            }

            // Online softmax with one SFU exp wave per head (lanes 0..15 for p, lane 16 for alpha).
            float alpha_tile[H_PER_SG];
            #pragma unroll
            for (uint hh = 0u; hh < H_PER_SG; ++hh) {
                const float m_block = simd_max(lane < 16u ? my_s[hh] : -INFINITY);
                const float m_old = m_reg[hh];
                const float m_new = max(m_old, m_block);
                const bool is_p = (lane < 16u);
                const bool do_exp = is_p
                    ? (my_ok && m_new > -INFINITY)
                    : ((lane == 16u) && (m_old != -INFINITY));
                const float exp_arg = is_p ? (my_s[hh] - m_new) : (m_old - m_new);
                const float exp_val = do_exp ? metal::precise::exp(exp_arg) : 0.0f;
                if (is_p) {
                    p_sh[sg * H_PER_SG + hh][lane] = exp_val;
                }
                const float alpha = simd_broadcast(exp_val, 16u);
                float l_add = 0.0f;
                #pragma unroll
                for (uint t = 0u; t < 16u; ++t) {
                    l_add = l_add + simd_shuffle(exp_val, t);
                }
                m_reg[hh] = m_new;
                l_reg[hh] = l_reg[hh] * alpha + l_add;
                alpha_tile[hh] = alpha;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 3. Load and dequantize V tile into kv_sram, zero-filling invalid lanes explicitly.
            #pragma unroll
            for (uint k = 0u; k < K_ITERS; ++k) {
                const uint t = t0 + k * K_STRIDE;
                const int idx = simd_shuffle(my_idx, t);
                float4 val = float4(0.0f);
                if (idx >= 0) {
                    const auto vp = v_cache + size_t(idx) * 264u;
                    val = nc_dsa_dequant_clut4(
                        nc_dsa_load_u32(vp + d_load), vp[sc_off], kDsaE4m3Lut);
                }
                *(threadgroup float4*)(&kv_sram[t][d_load]) = val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 4. Accumulate PV across all H_PER_SG heads reading kv_sram once per key.
            #pragma unroll
            for (uint hh = 0u; hh < H_PER_SG; ++hh) {
                const float alpha = alpha_tile[hh];
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    o_reg[hh][i] = o_reg[hh][i] * alpha;
                }
            }
            #pragma unroll
            for (uint t = 0u; t < 16u; ++t) {
                const float4 v0 = *(const threadgroup float4*)(&kv_sram[t][d_base]);
                const float4 v1 = *(const threadgroup float4*)(&kv_sram[t][d_base + 4u]);
                float p_h[H_PER_SG];
                #pragma unroll
                for (uint hh = 0u; hh < H_PER_SG; ++hh) {
                    p_h[hh] = p_sh[sg * H_PER_SG + hh][t];
                }
                #pragma unroll
                for (uint hh = 0u; hh < H_PER_SG; ++hh) o_reg[hh][0] = o_reg[hh][0] + p_h[hh] * v0.x;
                #pragma unroll
                for (uint hh = 0u; hh < H_PER_SG; ++hh) o_reg[hh][1] = o_reg[hh][1] + p_h[hh] * v0.y;
                #pragma unroll
                for (uint hh = 0u; hh < H_PER_SG; ++hh) o_reg[hh][2] = o_reg[hh][2] + p_h[hh] * v0.z;
                #pragma unroll
                for (uint hh = 0u; hh < H_PER_SG; ++hh) o_reg[hh][3] = o_reg[hh][3] + p_h[hh] * v0.w;
                #pragma unroll
                for (uint hh = 0u; hh < H_PER_SG; ++hh) o_reg[hh][4] = o_reg[hh][4] + p_h[hh] * v1.x;
                #pragma unroll
                for (uint hh = 0u; hh < H_PER_SG; ++hh) o_reg[hh][5] = o_reg[hh][5] + p_h[hh] * v1.y;
                #pragma unroll
                for (uint hh = 0u; hh < H_PER_SG; ++hh) o_reg[hh][6] = o_reg[hh][6] + p_h[hh] * v1.z;
                #pragma unroll
                for (uint hh = 0u; hh < H_PER_SG; ++hh) o_reg[hh][7] = o_reg[hh][7] + p_h[hh] * v1.w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Normalize and write BF16 [Q, H_Q, 256].
        #pragma unroll
        for (uint hh = 0u; hh < H_PER_SG; ++hh) {
            const uint h = sg * H_PER_SG + hh;
            const float inv_l = (l_reg[hh] > 0.0f) ? (1.0f / l_reg[hh]) : 0.0f;
            device bfloat16_t* op = out + (size_t(q_row) * uint(H_Q) + h) * 256u + d_base;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                op[i] = bfloat16_t(o_reg[hh][i] * inv_l);
            }
        }
        )metal",
        dsa_metal_header());

    Array qc = mx::contiguous(q.dtype() == mx::bfloat16 ? q : mx::astype(q, mx::bfloat16));
    Array kc = mx::contiguous(k_cache);
    Array vc = mx::contiguous(v_cache);
    Array sc = mx::contiguous(sel.dtype() == mx::int32 ? sel : mx::astype(sel, mx::int32));
    Array vlc = mx::contiguous(vis_lens.dtype() == mx::int32 ? vis_lens : mx::astype(vis_lens, mx::int32));
    Array scale_buf(&cfg.scale, {1}, mx::float32);

    if (splits == 1) {
        const int tg_threads = (h_q / 4) * 32;
        const std::array<int32_t, 3> dims_host = {q_len, k_sel, cap};
        Array dims(dims_host.data(), {3}, mx::int32);
        return mqa_single({qc, kc, vc, sc, vlc, dims, scale_buf},
                          {{q_len, h_q, kHeadDim}}, {mx::bfloat16},
                          {tg_threads, q_len, 1}, {tg_threads, 1, 1},
                          {{"H_Q", h_q}}, std::nullopt, false, {})[0];
    }

    // Split-K Flash-Decoding partial kernel + FP32 log-sum-exp combine.
    static const auto mqa_split = vf::metal_kernel(
        "vf_nemochonk_dsa_sparse_mqa_split",
        {"q", "k_cache", "v_cache", "sel", "vis_lens", "dims", "scale_buf"},
        {"part_m", "part_l", "part_o"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint sp = threadgroup_position_in_grid.x;
        const uint q_row = threadgroup_position_in_grid.y;
        const uint tid = thread_index_in_threadgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;

        const uint Q = uint(dims[0]);
        const uint K_SEL = uint(dims[1]);
        const uint CAP = uint(dims[2]);
        const uint SPLITS = uint(dims[3]);
        if (q_row >= Q || sp >= SPLITS) return;

        const int vis = min(vis_lens[q_row], int(CAP));
        const float scale = scale_buf[0];

        const uint tiles_total = (K_SEL + 15u) / 16u;
        const uint tile_lo = (sp * tiles_total) / SPLITS;
        const uint tile_hi = ((sp + 1u) * tiles_total) / SPLITS;
        const uint k_lo = tile_lo * 16u;
        const uint k_hi = min(tile_hi * 16u, K_SEL);

        constexpr uint H_PER_SG = uint(H_Q) / 8u;
        const uint d_base = lane * 8u;

        float q_reg[H_PER_SG][8];
        float o_reg[H_PER_SG][8];
        float m_reg[H_PER_SG];
        float l_reg[H_PER_SG];
        #pragma unroll
        for (uint hh = 0u; hh < H_PER_SG; ++hh) {
            const uint h = sg * H_PER_SG + hh;
            const auto qp = q + (size_t(q_row) * uint(H_Q) + h) * 256u + d_base;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                q_reg[hh][i] = float(qp[i]);
                o_reg[hh][i] = 0.0f;
            }
            m_reg[hh] = -INFINITY;
            l_reg[hh] = 0.0f;
        }

        threadgroup float kv_sram[16][256];
        threadgroup int tg_idx[16];
        threadgroup uchar tg_valid[16];

        const auto row_sel = sel + size_t(q_row) * K_SEL;

        for (uint base = k_lo; base < k_hi; base += 16u) {
            if (tid < 16u) {
                const uint k_slot = base + tid;
                const int idx = (k_slot < k_hi) ? row_sel[k_slot] : -1;
                const bool ok = (idx >= 0) && (idx < vis);
                tg_idx[tid] = ok ? idx : -1;
                tg_valid[tid] = ok ? uchar(1u) : uchar(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            bool any_valid = false;
            #pragma unroll
            for (uint t = 0u; t < 16u; ++t) {
                any_valid = any_valid || (tg_valid[t] != 0u);
            }
            if (!any_valid) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                continue;
            }

            for (uint u = tid; u < 16u * 64u; u += 256u) {
                const uint t = u >> 6;
                const uint c4 = u & 63u;
                const uint d = c4 * 4u;
                float4 val = float4(0.0f);
                if (tg_valid[t] != 0u) {
                    const auto kp = k_cache + size_t(tg_idx[t]) * 264u;
                    val = nc_dsa_dequant_clut4(
                        nc_dsa_load_u32(kp + d), kp[256u + (c4 >> 3)], kDsaE4m3Lut);
                }
                *(threadgroup float4*)(&kv_sram[t][d]) = val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float p_tile[H_PER_SG][16];
            float alpha_tile[H_PER_SG];
            #pragma unroll
            for (uint hh = 0u; hh < H_PER_SG; ++hh) {
                float s_tile[16];
                float m_block = -INFINITY;
                #pragma unroll
                for (uint t = 0u; t < 16u; ++t) {
                    float acc = 0.0f;
                    #pragma unroll
                    for (uint i = 0u; i < 8u; ++i) {
                        acc = acc + q_reg[hh][i] * kv_sram[t][d_base + i];
                    }
                    const float dot = simd_sum(acc);
                    const float sc_val = (tg_valid[t] != 0u) ? (dot * scale) : -INFINITY;
                    s_tile[t] = sc_val;
                    m_block = max(m_block, sc_val);
                }
                const float m_old = m_reg[hh];
                const float m_new = max(m_old, m_block);
                const float alpha = (m_old == -INFINITY) ? 0.0f : metal::precise::exp(m_old - m_new);
                float l_add = 0.0f;
                #pragma unroll
                for (uint t = 0u; t < 16u; ++t) {
                    const float p = (tg_valid[t] != 0u && m_new > -INFINITY)
                        ? metal::precise::exp(s_tile[t] - m_new)
                        : 0.0f;
                    p_tile[hh][t] = p;
                    l_add = l_add + p;
                }
                m_reg[hh] = m_new;
                l_reg[hh] = l_reg[hh] * alpha + l_add;
                alpha_tile[hh] = alpha;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint u = tid; u < 16u * 64u; u += 256u) {
                const uint t = u >> 6;
                const uint c4 = u & 63u;
                const uint d = c4 * 4u;
                float4 val = float4(0.0f);
                if (tg_valid[t] != 0u) {
                    const auto vp = v_cache + size_t(tg_idx[t]) * 264u;
                    val = nc_dsa_dequant_clut4(
                        nc_dsa_load_u32(vp + d), vp[256u + (c4 >> 3)], kDsaE4m3Lut);
                }
                *(threadgroup float4*)(&kv_sram[t][d]) = val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint hh = 0u; hh < H_PER_SG; ++hh) {
                const float alpha = alpha_tile[hh];
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    o_reg[hh][i] = o_reg[hh][i] * alpha;
                }
                #pragma unroll
                for (uint t = 0u; t < 16u; ++t) {
                    const float p = p_tile[hh][t];
                    #pragma unroll
                    for (uint i = 0u; i < 8u; ++i) {
                        o_reg[hh][i] = o_reg[hh][i] + p * kv_sram[t][d_base + i];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma unroll
        for (uint hh = 0u; hh < H_PER_SG; ++hh) {
            const uint h = sg * H_PER_SG + hh;
            const size_t ml_off = (size_t(q_row) * SPLITS + sp) * uint(H_Q) + h;
            if (lane == 0u) {
                part_m[ml_off] = m_reg[hh];
                part_l[ml_off] = l_reg[hh];
            }
            device float* op = part_o + ml_off * 256u + d_base;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                op[i] = o_reg[hh][i];
            }
        }
        )metal",
        dsa_metal_header());

    static const auto mqa_combine = vf::metal_kernel(
        "vf_nemochonk_dsa_sparse_mqa_combine",
        {"part_m", "part_l", "part_o", "dims"},
        {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint h = threadgroup_position_in_grid.x;
        const uint q_row = threadgroup_position_in_grid.y;
        const uint tid = thread_index_in_threadgroup;
        const uint Q = uint(dims[0]);
        const uint H_Q = uint(dims[1]);
        const uint SPLITS = uint(dims[2]);
        if (q_row >= Q || h >= H_Q || tid >= 256u) return;

        float m_global = -INFINITY;
        for (uint sp = 0u; sp < SPLITS; ++sp) {
            const size_t ml_off = (size_t(q_row) * SPLITS + sp) * H_Q + h;
            m_global = max(m_global, part_m[ml_off]);
        }

        float l_total = 0.0f;
        float o_total = 0.0f;
        for (uint sp = 0u; sp < SPLITS; ++sp) {
            const size_t ml_off = (size_t(q_row) * SPLITS + sp) * H_Q + h;
            const float ms = part_m[ml_off];
            const float ls = part_l[ml_off];
            if (ls > 0.0f && m_global > -INFINITY) {
                const float w = metal::precise::exp(ms - m_global);
                l_total = l_total + ls * w;
                o_total = o_total + part_o[ml_off * 256u + tid] * w;
            }
        }
        const float inv_l = (l_total > 0.0f) ? (1.0f / l_total) : 0.0f;
        out[(size_t(q_row) * H_Q + h) * 256u + tid] = bfloat16_t(o_total * inv_l);
        )metal");

    const std::array<int32_t, 4> dims_host = {q_len, k_sel, cap, splits};
    Array dims(dims_host.data(), {4}, mx::int32);
    auto parts = mqa_split({qc, kc, vc, sc, vlc, dims, scale_buf},
                           {{q_len, splits, h_q}, {q_len, splits, h_q}, {q_len, splits, h_q, kHeadDim}},
                           {mx::float32, mx::float32, mx::float32},
                           {splits * 256, q_len, 1}, {256, 1, 1},
                           {{"H_Q", h_q}}, std::nullopt, false, {});
    const std::array<int32_t, 3> cdims_host = {q_len, h_q, splits};
    Array cdims(cdims_host.data(), {3}, mx::int32);
    return mqa_combine({parts[0], parts[1], parts[2], cdims},
                       {{q_len, h_q, kHeadDim}}, {mx::bfloat16},
                       {h_q * 256, q_len, 1}, {256, 1, 1}, {}, std::nullopt, false, {})[0];
}

// Reference CPU FP32 Lightning Indexer scorer and exact Top-K selector.
inline std::pair<Array, Array> dsa_indexer_score_and_topk_ref(
    const Array& q_idx_fp8,
    const Array& w_idx,
    const Array& idx_k_cache,
    const Array& pos_q,
    int max_vis,
    int top_k = kDefaultTopK) {
    Array q_f32 = dsa_unpack_ue8m0_ref(q_idx_fp8, kIndexerHeadDim);
    Array w_f32 = mx::contiguous(mx::astype(w_idx, mx::float32));
    Array k_c = mx::contiguous(idx_k_cache);
    Array pq_c = mx::contiguous(mx::astype(pos_q, mx::int32));
    mx::eval({q_f32, w_f32, k_c, pq_c});

    const int q_len = q_f32.shape(0);
    const int h_idx = q_f32.shape(1);
    const int cap = k_c.shape(0);
    const float* qp = q_f32.data<float>();
    const float* wp = w_f32.data<float>();
    const uint8_t* kp = k_c.data<uint8_t>();
    const int32_t* pqp = pq_c.data<int32_t>();

    auto tree_sum_32 = [](const float vals[32]) -> float {
        float tmp[32];
        for (int i = 0; i < 32; ++i) tmp[i] = vals[i];
        for (int step = 1; step < 32; step <<= 1) {
            for (int i = 0; i < 32; i += step * 2) tmp[i] = tmp[i] + tmp[i + step];
        }
        return tmp[0];
    };

    const float score_scale = 1.0f / std::sqrt(static_cast<float>(kIndexerHeadDim * h_idx));
    std::vector<float> scores(static_cast<size_t>(q_len) * max_vis, -std::numeric_limits<float>::infinity());
    std::vector<int32_t> sel(static_cast<size_t>(q_len) * top_k, -1);
    std::vector<float> k_row(kIndexerHeadDim);

    for (int q = 0; q < q_len; ++q) {
        const int vis = std::min({pqp[q] + 1, cap, max_vis});
        for (int s = 0; s < vis; ++s) {
            const uint8_t* ksrc = kp + static_cast<size_t>(s) * kIndexerKeyBytes;
            for (int g = 0; g < 4; ++g) {
                const float sc = host_ue8m0_to_f32(ksrc[128 + g]);
                for (int j = 0; j < 32; ++j) {
                    k_row[static_cast<size_t>(g * 32 + j)] =
                        vf::dsv41::quant::e4m3fn_to_f32(ksrc[g * 32 + j]) * sc;
                }
            }
            float total = 0.0f;
            for (int h = 0; h < h_idx; ++h) {
                const float* qh = qp + (static_cast<size_t>(q) * h_idx + h) * kIndexerHeadDim;
                float lanes[32];
                for (int lane = 0; lane < 32; ++lane) {
                    const int c = lane * 4;
                    lanes[lane] = ((qh[c + 0] * k_row[c + 0] + qh[c + 1] * k_row[c + 1]) +
                                   qh[c + 2] * k_row[c + 2]) +
                                  qh[c + 3] * k_row[c + 3];
                }
                const float dot = tree_sum_32(lanes);
                const float relu = dot > 0.0f ? dot : 0.0f;
                total = total + wp[static_cast<size_t>(q) * h_idx + h] * relu;
            }
            scores[static_cast<size_t>(q) * max_vis + s] = total * score_scale;
        }

        if (vis <= top_k) {
            for (int i = 0; i < vis; ++i) {
                sel[static_cast<size_t>(q) * top_k + i] =
                    std::isfinite(scores[static_cast<size_t>(q) * max_vis + i]) ? i : -1;
            }
        } else {
            std::vector<int32_t> idx(static_cast<size_t>(vis));
            std::iota(idx.begin(), idx.end(), 0);
            const float* rs = scores.data() + static_cast<size_t>(q) * max_vis;
            auto cmp = [rs](int32_t a, int32_t b) {
                const float sa = rs[a];
                const float sb = rs[b];
                if (sa != sb) return sa > sb;
                return a < b;
            };
            std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(), cmp);
            for (int i = 0; i < top_k; ++i) {
                sel[static_cast<size_t>(q) * top_k + i] = std::isfinite(rs[idx[i]]) ? idx[i] : -1;
            }
        }
    }

    return {
        Array(scores.data(), {q_len, max_vis}, mx::float32),
        Array(sel.data(), {q_len, top_k}, mx::int32),
    };
}

// Unfused per-head GPU decode reference (no shared-KV SRAM tiling, no Split-K)
// for 0-ULP parity verification against vf_nemochonk_dsa_sparse_mqa_metal.
inline Array dsa_sparse_mqa_gpu_ref(
    const Array& q,
    const Array& k_cache,
    const Array& v_cache,
    const Array& sel,
    const Array& vis_lens,
    const DsaAttnConfig& cfg) {
    const int q_len = q.shape(0);
    const int h_q = cfg.num_heads;
    const int k_sel = sel.shape(1);
    const int cap = k_cache.shape(0);

    static const auto ref_kernel = vf::metal_kernel(
        "vf_nemochonk_dsa_sparse_mqa_gpu_ref",
        {"q", "k_cache", "v_cache", "sel", "vis_lens", "dims", "scale_buf"},
        {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint h = threadgroup_position_in_grid.x;
        const uint q_row = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        const uint Q = uint(dims[0]);
        const uint H_Q = uint(dims[1]);
        const uint K_SEL = uint(dims[2]);
        const uint CAP = uint(dims[3]);
        if (q_row >= Q || h >= H_Q) return;

        const int vis = min(vis_lens[q_row], int(CAP));
        const float scale = scale_buf[0];
        const uint d_base = lane * 8u;
        const auto qp = q + (size_t(q_row) * H_Q + h) * 256u + d_base;
        const auto row_sel = sel + size_t(q_row) * K_SEL;

        float q_reg[8];
        float o_reg[8];
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            q_reg[i] = float(qp[i]);
            o_reg[i] = 0.0f;
        }
        float m_reg = -INFINITY;
        float l_reg = 0.0f;

        for (uint base = 0u; base < K_SEL; base += 16u) {
            bool valid[16];
            int idxs[16];
            bool any_valid = false;
            #pragma unroll
            for (uint t = 0u; t < 16u; ++t) {
                const uint k_slot = base + t;
                const int idx = (k_slot < K_SEL) ? row_sel[k_slot] : -1;
                const bool ok = (idx >= 0) && (idx < vis);
                valid[t] = ok;
                idxs[t] = ok ? idx : -1;
                any_valid = any_valid || ok;
            }
            if (!any_valid) continue;

            float s_tile[16];
            float m_block = -INFINITY;
            #pragma unroll
            for (uint t = 0u; t < 16u; ++t) {
                float acc = 0.0f;
                if (valid[t]) {
                    const auto kp = k_cache + size_t(idxs[t]) * 264u;
                    const uchar sc_u8 = kp[256u + (d_base >> 5)];
                    #pragma unroll
                    for (uint i = 0u; i < 8u; ++i) {
                        const float kv = nc_dsa_dequant_e4m3_ue8m0(kp[d_base + i], sc_u8);
                        acc = acc + q_reg[i] * kv;
                    }
                }
                const float dot = simd_sum(acc);
                const float sc_val = valid[t] ? (dot * scale) : -INFINITY;
                s_tile[t] = sc_val;
                m_block = max(m_block, sc_val);
            }
            const float m_old = m_reg;
            const float m_new = max(m_old, m_block);
            const float alpha = (m_old == -INFINITY) ? 0.0f : metal::precise::exp(m_old - m_new);
            float l_add = 0.0f;
            float p_tile[16];
            #pragma unroll
            for (uint t = 0u; t < 16u; ++t) {
                const float p = (valid[t] && m_new > -INFINITY)
                    ? metal::precise::exp(s_tile[t] - m_new)
                    : 0.0f;
                p_tile[t] = p;
                l_add = l_add + p;
            }
            m_reg = m_new;
            l_reg = l_reg * alpha + l_add;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                o_reg[i] = o_reg[i] * alpha;
            }
            #pragma unroll
            for (uint t = 0u; t < 16u; ++t) {
                const float p = p_tile[t];
                if (valid[t]) {
                    const auto vp = v_cache + size_t(idxs[t]) * 264u;
                    const uchar sc_u8 = vp[256u + (d_base >> 5)];
                    #pragma unroll
                    for (uint i = 0u; i < 8u; ++i) {
                        const float vv = nc_dsa_dequant_e4m3_ue8m0(vp[d_base + i], sc_u8);
                        o_reg[i] = o_reg[i] + p * vv;
                    }
                }
            }
        }

        const float inv_l = (l_reg > 0.0f) ? (1.0f / l_reg) : 0.0f;
        device bfloat16_t* op = out + (size_t(q_row) * H_Q + h) * 256u + d_base;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            op[i] = bfloat16_t(o_reg[i] * inv_l);
        }
        )metal",
        dsa_metal_header());

    const std::array<int32_t, 4> dims_host = {q_len, h_q, k_sel, cap};
    Array dims(dims_host.data(), {4}, mx::int32);
    Array scale_buf(&cfg.scale, {1}, mx::float32);
    return ref_kernel(
        {mx::contiguous(q.dtype() == mx::bfloat16 ? q : mx::astype(q, mx::bfloat16)),
         mx::contiguous(k_cache), mx::contiguous(v_cache),
         mx::contiguous(sel.dtype() == mx::int32 ? sel : mx::astype(sel, mx::int32)),
         mx::contiguous(vis_lens.dtype() == mx::int32 ? vis_lens : mx::astype(vis_lens, mx::int32)),
         dims, scale_buf},
        {{q_len, h_q, kHeadDim}}, {mx::bfloat16},
        {h_q * 32, q_len, 1}, {32, 1, 1}, {}, std::nullopt, false, {})[0];
}

// Reference CPU FP32 Sparse NoPE MQA matching exact online softmax and 0*NaN guards.
inline Array dsa_sparse_mqa_ref(
    const Array& q,
    const Array& k_cache,
    const Array& v_cache,
    const Array& sel,
    const Array& vis_lens,
    const DsaAttnConfig& cfg) {
    Array qc = mx::contiguous(mx::astype(q, mx::bfloat16));
    Array kc = mx::contiguous(k_cache);
    Array vc = mx::contiguous(v_cache);
    Array sc = mx::contiguous(mx::astype(sel, mx::int32));
    Array vlc = mx::contiguous(mx::astype(vis_lens, mx::int32));
    mx::eval({qc, kc, vc, sc, vlc});

    const int q_len = qc.shape(0);
    const int h_q = cfg.num_heads;
    const int k_sel = sc.shape(1);
    const int cap = kc.shape(0);
    const auto* qp = qc.data<mx::bfloat16_t>();
    const uint8_t* kp = kc.data<uint8_t>();
    const uint8_t* vp = vc.data<uint8_t>();
    const int32_t* sp = sc.data<int32_t>();
    const int32_t* vlp = vlc.data<int32_t>();

    auto tree_sum_32 = [](const float vals[32]) -> float {
        float tmp[32];
        for (int i = 0; i < 32; ++i) tmp[i] = vals[i];
        for (int step = 1; step < 32; step <<= 1) {
            for (int i = 0; i < 32; i += step * 2) tmp[i] = tmp[i] + tmp[i + step];
        }
        return tmp[0];
    };

    std::vector<mx::bfloat16_t> out(static_cast<size_t>(q_len) * h_q * kHeadDim);
    std::vector<float> k_tile(16u * kHeadDim);
    std::vector<float> v_tile(16u * kHeadDim);

    for (int qr = 0; qr < q_len; ++qr) {
        const int vis = std::min(vlp[qr], cap);
        const int32_t* row_sel = sp + static_cast<size_t>(qr) * k_sel;
        std::vector<float> o_acc(static_cast<size_t>(h_q) * kHeadDim, 0.0f);
        std::vector<float> m_acc(static_cast<size_t>(h_q), -std::numeric_limits<float>::infinity());
        std::vector<float> l_acc(static_cast<size_t>(h_q), 0.0f);

        for (int base = 0; base < k_sel; base += 16) {
            bool valid[16];
            bool any_valid = false;
            std::fill(k_tile.begin(), k_tile.end(), 0.0f);
            std::fill(v_tile.begin(), v_tile.end(), 0.0f);

            for (int t = 0; t < 16; ++t) {
                const int slot = base + t;
                const int idx = (slot < k_sel) ? row_sel[slot] : -1;
                valid[t] = (idx >= 0 && idx < vis);
                if (valid[t]) {
                    any_valid = true;
                    const uint8_t* ksrc = kp + static_cast<size_t>(idx) * kKvPlaneBytes;
                    const uint8_t* vsrc = vp + static_cast<size_t>(idx) * kKvPlaneBytes;
                    for (int g = 0; g < 8; ++g) {
                        const float ksc = host_ue8m0_to_f32(ksrc[256 + g]);
                        const float vsc = host_ue8m0_to_f32(vsrc[256 + g]);
                        for (int j = 0; j < 32; ++j) {
                            const int d = g * 32 + j;
                            k_tile[static_cast<size_t>(t) * kHeadDim + d] =
                                vf::dsv41::quant::e4m3fn_to_f32(ksrc[d]) * ksc;
                            v_tile[static_cast<size_t>(t) * kHeadDim + d] =
                                vf::dsv41::quant::e4m3fn_to_f32(vsrc[d]) * vsc;
                        }
                    }
                }
            }
            if (!any_valid) continue;

            for (int h = 0; h < h_q; ++h) {
                const mx::bfloat16_t* qh = qp + (static_cast<size_t>(qr) * h_q + h) * kHeadDim;
                float s_tile[16];
                float m_block = -std::numeric_limits<float>::infinity();
                for (int t = 0; t < 16; ++t) {
                    float lanes[32];
                    for (int lane = 0; lane < 32; ++lane) {
                        float acc = 0.0f;
                        const int d0 = lane * 8;
                        for (int i = 0; i < 8; ++i) {
                            acc = acc + static_cast<float>(qh[d0 + i]) *
                                            k_tile[static_cast<size_t>(t) * kHeadDim + d0 + i];
                        }
                        lanes[lane] = acc;
                    }
                    const float dot = tree_sum_32(lanes);
                    s_tile[t] = valid[t] ? (dot * cfg.scale) : -std::numeric_limits<float>::infinity();
                    m_block = std::max(m_block, s_tile[t]);
                }
                const float m_old = m_acc[h];
                const float m_new = std::max(m_old, m_block);
                const float alpha = std::isinf(m_old) ? 0.0f : std::exp(m_old - m_new);
                float p_tile[16];
                float l_add = 0.0f;
                for (int t = 0; t < 16; ++t) {
                    p_tile[t] = (valid[t] && m_new > -std::numeric_limits<float>::infinity())
                        ? std::exp(s_tile[t] - m_new)
                        : 0.0f;
                    l_add = l_add + p_tile[t];
                }
                m_acc[h] = m_new;
                l_acc[h] = l_acc[h] * alpha + l_add;
                float* oh = o_acc.data() + static_cast<size_t>(h) * kHeadDim;
                for (int d = 0; d < kHeadDim; ++d) oh[d] = oh[d] * alpha;
                for (int t = 0; t < 16; ++t) {
                    const float p = p_tile[t];
                    for (int d = 0; d < kHeadDim; ++d) {
                        oh[d] = oh[d] + p * v_tile[static_cast<size_t>(t) * kHeadDim + d];
                    }
                }
            }
        }

        for (int h = 0; h < h_q; ++h) {
            const float inv_l = (l_acc[h] > 0.0f) ? (1.0f / l_acc[h]) : 0.0f;
            const float* oh = o_acc.data() + static_cast<size_t>(h) * kHeadDim;
            mx::bfloat16_t* dst = out.data() + (static_cast<size_t>(qr) * h_q + h) * kHeadDim;
            for (int d = 0; d < kHeadDim; ++d) {
                dst[d] = mx::bfloat16_t(oh[d] * inv_l);
            }
        }
    }

    return Array(out.data(), {q_len, h_q, kHeadDim}, mx::bfloat16);
}

struct DsaBatchLaneMeta {
    uint32_t pos = 0;
    uint32_t vis = 0;
    uint32_t cap = 0;
    uint32_t top_k_eff = 0;
    uint32_t num_segs = 0;
    uint32_t seg_span = 0;
    uint32_t score_off = 0;
    uint32_t hist_off = 0;
    uint32_t plan_off = 0;
    uint32_t cand_slot = 0xFFFFFFFFu;
    uint32_t split_k = 1;
    uint32_t split_off = 0;

    bool operator==(const DsaBatchLaneMeta&) const = default;
};

struct DsaBatchGlobalMeta {
    uint32_t w = 0;
    uint32_t max_top_k_eff = 0;
    uint32_t cap_slots = kDsaTopkCapSlots;
    uint32_t pad0 = 0;
    float score_scale = 0.0f;
    float attn_scale = 0.0f;
    uint32_t pad1 = 0;
    uint32_t pad2 = 0;
};

class NemoChonkDsaBatchDecodePrimitive : public mx::Primitive {
public:
    static constexpr int kMaxChunkW = 8;

    NemoChonkDsaBatchDecodePrimitive(
        mx::Stream stream,
        int h_q,
        int h_idx,
        int w,
        int max_top_k_eff,
        int max_segs,
        int max_topk_segs,
        int max_splits,
        uint32_t total_scores,
        uint32_t total_hists,
        uint32_t num_need_topk,
        uint32_t total_splits,
        uint32_t donatable_mask,
        float attn_scale,
        std::vector<DsaBatchLaneMeta> lanes)
        : Primitive(stream),
          h_q_(h_q),
          h_idx_(h_idx),
          w_(w),
          max_top_k_eff_(max_top_k_eff),
          max_segs_(max_segs),
          max_topk_segs_(max_topk_segs),
          max_splits_(max_splits),
          total_scores_(total_scores),
          total_hists_(total_hists),
          num_need_topk_(num_need_topk),
          total_splits_(total_splits),
          donatable_mask_(donatable_mask),
          attn_scale_(attn_scale),
          lanes_(std::move(lanes)) {}

    void eval_cpu(const std::vector<Array>&, std::vector<Array>&) override {
        throw std::runtime_error("NemoChonkDsaBatchDecode requires Metal");
    }

    void eval_gpu(const std::vector<Array>& inputs, std::vector<Array>& outputs) override {
        auto& d = mx::metal::device(stream().device);
        auto& encoder = mx::metal::get_command_encoder(stream());
        auto* lib = build_library(d, h_q_, h_idx_);

        auto check_pso = [](MTL::ComputePipelineState* pso, size_t req_threads, const char* label) {
            if (pso->maxTotalThreadsPerThreadgroup() < req_threads) {
                throw std::runtime_error(
                    std::string(label) + ": pipeline maxTotalThreadsPerThreadgroup is too small");
            }
        };

        auto alloc_temp = [&](mx::Shape shape, mx::Dtype dtype) {
            Array arr(std::move(shape), dtype, nullptr, {});
            arr.set_data(mx::allocator::malloc(arr.nbytes()));
            encoder.add_temporary(arr);
            return arr;
        };

        // Output 0 is [W, H_q, 256] BF16 attention output.
        outputs[0].set_data(mx::allocator::malloc(outputs[0].nbytes()));

        // Outputs 1..3*W are per-lane updated (k_cache, v_cache, idx_k_cache).
        // Donate in place when the cache buffer has a single owner.
        const int n_caches = 3 * w_;
        bool copied_any = false;
        for (int c = 0; c < n_caches; ++c) {
            const auto& in = inputs[static_cast<size_t>(6 + c)];
            auto& out = outputs[static_cast<size_t>(1 + c)];
            const bool can_donate =
                in.flags().row_contiguous &&
                (in.is_donatable() ||
                 (((donatable_mask_ >> c) & 1u) != 0u &&
                  in.data_shared_ptr() && in.data_shared_ptr().use_count() == 1 &&
                  in.data_shared_ptr()->is_owned()));
            if (can_donate) {
                out.copy_shared_buffer(in);
            } else {
                out.set_data(mx::allocator::malloc(out.nbytes()));
                const uint32_t nbytes = static_cast<uint32_t>(out.nbytes());
                if ((nbytes % 16u) == 0u && (in.offset() % 16) == 0) {
                    auto* copy_k = d.get_kernel("nc_dsa_batch_copy_u16", lib);
                    check_pso(copy_k, 256, "nc_dsa_batch_copy_u16");
                    const uint32_t nvecs = nbytes / 16u;
                    encoder.set_compute_pipeline_state(copy_k);
                    encoder.set_input_array(in, 0);
                    encoder.set_output_array(out, 1);
                    encoder.set_bytes(nvecs, 2);
                    encoder.dispatch_threads(MTL::Size(nvecs, 1, 1), MTL::Size(256, 1, 1));
                } else {
                    auto* copy_k = d.get_kernel("nc_dsa_batch_copy_bytes", lib);
                    check_pso(copy_k, 256, "nc_dsa_batch_copy_bytes");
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

        DsaBatchGlobalMeta gmeta{};
        gmeta.w = static_cast<uint32_t>(w_);
        gmeta.max_top_k_eff = static_cast<uint32_t>(max_top_k_eff_);
        gmeta.cap_slots = static_cast<uint32_t>(kDsaTopkCapSlots);
        gmeta.score_scale = 1.0f / std::sqrt(static_cast<float>(kIndexerHeadDim * h_idx_));
        gmeta.attn_scale = attn_scale_;

        // Stage 1: append new K, V, and indexer K rows for all lanes in one dispatch.
        {
            auto* pso = d.get_kernel("nc_dsa_batch_kv_append", lib);
            check_pso(pso, 256, "nc_dsa_batch_kv_append");
            encoder.set_compute_pipeline_state(pso);
            int idx = 0;
            encoder.set_input_array(inputs[1], idx++);
            encoder.set_input_array(inputs[2], idx++);
            encoder.set_input_array(inputs[5], idx++);
            encoder.set_bytes(lanes_.data(), lanes_.size(), idx++);
            for (int s = 0; s < kMaxChunkW; ++s) {
                const int b = std::min(s, w_ - 1);
                encoder.set_output_array(outputs[static_cast<size_t>(1 + 3 * b + 0)], idx++);
            }
            for (int s = 0; s < kMaxChunkW; ++s) {
                const int b = std::min(s, w_ - 1);
                encoder.set_output_array(outputs[static_cast<size_t>(1 + 3 * b + 1)], idx++);
            }
            for (int s = 0; s < kMaxChunkW; ++s) {
                const int b = std::min(s, w_ - 1);
                encoder.set_output_array(outputs[static_cast<size_t>(1 + 3 * b + 2)], idx++);
            }
            encoder.dispatch_threadgroups(
                MTL::Size(1, static_cast<size_t>(w_), 1),
                MTL::Size(256, 1, 1));
        }

        // Allocate compact per-chunk temporaries owned by the command encoder.
        Array scores = alloc_temp({static_cast<int>(std::max<uint32_t>(total_scores_, 1u))}, mx::float32);
        Array part_hist = alloc_temp(
            {static_cast<int>(std::max<uint32_t>(total_hists_, 1u)), 2048}, mx::uint32);
        Array sel = alloc_temp({w_, max_top_k_eff_}, mx::int32);

        // Stage 2: fused indexer score and segmented coarse histogram across all lanes.
        {
            auto* pso = d.get_kernel("nc_dsa_batch_score_and_hist", lib);
            check_pso(pso, 256, "nc_dsa_batch_score_and_hist");
            encoder.set_compute_pipeline_state(pso);
            int idx = 0;
            encoder.set_input_array(inputs[3], idx++);
            encoder.set_input_array(inputs[4], idx++);
            encoder.set_bytes(lanes_.data(), lanes_.size(), idx++);
            encoder.set_bytes(gmeta, idx++);
            encoder.set_output_array(scores, idx++);
            encoder.set_output_array(part_hist, idx++);
            for (int s = 0; s < kMaxChunkW; ++s) {
                const int b = std::min(s, w_ - 1);
                encoder.set_input_array(outputs[static_cast<size_t>(1 + 3 * b + 2)], idx++);
            }
            encoder.dispatch_threadgroups(
                MTL::Size(static_cast<size_t>(max_segs_), static_cast<size_t>(w_), 1),
                MTL::Size(256, 1, 1));
        }

        Array topk_meta = alloc_temp({w_, 8}, mx::uint32);
        Array cand_key = alloc_temp(
            {static_cast<int>(std::max<uint32_t>(num_need_topk_, 1u)), kDsaTopkCapSlots}, mx::uint32);
        Array cand_pos = alloc_temp(
            {static_cast<int>(std::max<uint32_t>(num_need_topk_, 1u)), kDsaTopkCapSlots}, mx::uint32);

        if (num_need_topk_ > 0u) {
            Array seg_plan = alloc_temp(
                {static_cast<int>(std::max<uint32_t>(total_hists_, 1u)), 2}, mx::uint32);

            // Stage 3: per-lane histogram reduction and cutoff bin selection.
            {
                auto* pso = d.get_kernel("nc_dsa_batch_topk_reduce", lib);
                check_pso(pso, 256, "nc_dsa_batch_topk_reduce");
                encoder.set_compute_pipeline_state(pso);
                int idx = 0;
                encoder.set_bytes(lanes_.data(), lanes_.size(), idx++);
                encoder.set_bytes(gmeta, idx++);
                encoder.set_input_array(part_hist, idx++);
                encoder.set_output_array(topk_meta, idx++);
                encoder.set_output_array(seg_plan, idx++);
                encoder.dispatch_threadgroups(
                    MTL::Size(1, static_cast<size_t>(w_), 1),
                    MTL::Size(256, 1, 1));
            }

            // Stage 4: segmented candidate capture.
            {
                auto* pso = d.get_kernel("nc_dsa_batch_topk_capture", lib);
                check_pso(pso, 256, "nc_dsa_batch_topk_capture");
                encoder.set_compute_pipeline_state(pso);
                int idx = 0;
                encoder.set_bytes(lanes_.data(), lanes_.size(), idx++);
                encoder.set_bytes(gmeta, idx++);
                encoder.set_input_array(scores, idx++);
                encoder.set_input_array(topk_meta, idx++);
                encoder.set_input_array(seg_plan, idx++);
                encoder.set_output_array(cand_key, idx++);
                encoder.set_output_array(cand_pos, idx++);
                encoder.dispatch_threadgroups(
                    MTL::Size(static_cast<size_t>(max_topk_segs_), static_cast<size_t>(w_), 1),
                    MTL::Size(256, 1, 1));
            }
        }

        // Stage 5: exact radix refinement, tie-break, bitonic sort, or short-context passthrough.
        {
            auto* pso = d.get_kernel("nc_dsa_batch_topk_finish", lib);
            check_pso(pso, 1024, "nc_dsa_batch_topk_finish");
            encoder.set_compute_pipeline_state(pso);
            int idx = 0;
            encoder.set_bytes(lanes_.data(), lanes_.size(), idx++);
            encoder.set_bytes(gmeta, idx++);
            encoder.set_input_array(scores, idx++);
            encoder.set_input_array(cand_key, idx++);
            encoder.set_input_array(cand_pos, idx++);
            encoder.set_input_array(topk_meta, idx++);
            encoder.set_output_array(sel, idx++);
            encoder.dispatch_threadgroups(
                MTL::Size(1, static_cast<size_t>(w_), 1),
                MTL::Size(1024, 1, 1));
        }

        bool any_single = false;
        for (const auto& lm : lanes_) {
            if (lm.split_k == 1u) {
                any_single = true;
                break;
            }
        }

        // Stage 6a: single-split sparse MQA for lanes with split_k == 1.
        if (any_single) {
            const size_t tg_threads = static_cast<size_t>((h_q_ / 4) * 32);
            auto* pso = d.get_kernel("nc_dsa_batch_mqa_single", lib);
            check_pso(pso, tg_threads, "nc_dsa_batch_mqa_single");
            encoder.set_compute_pipeline_state(pso);
            int idx = 0;
            encoder.set_input_array(inputs[0], idx++);
            encoder.set_input_array(sel, idx++);
            encoder.set_bytes(lanes_.data(), lanes_.size(), idx++);
            encoder.set_bytes(gmeta, idx++);
            encoder.set_output_array(outputs[0], idx++);
            for (int s = 0; s < kMaxChunkW; ++s) {
                const int b = std::min(s, w_ - 1);
                encoder.set_input_array(outputs[static_cast<size_t>(1 + 3 * b + 0)], idx++);
            }
            for (int s = 0; s < kMaxChunkW; ++s) {
                const int b = std::min(s, w_ - 1);
                encoder.set_input_array(outputs[static_cast<size_t>(1 + 3 * b + 1)], idx++);
            }
            encoder.dispatch_threadgroups(
                MTL::Size(1, static_cast<size_t>(w_), 1),
                MTL::Size(tg_threads, 1, 1));
        }

        // Stage 6b and 7: Split-K sparse MQA and log-sum-exp combine for lanes with split_k > 1.
        if (total_splits_ > 0u) {
            Array part_m = alloc_temp({static_cast<int>(total_splits_), h_q_}, mx::float32);
            Array part_l = alloc_temp({static_cast<int>(total_splits_), h_q_}, mx::float32);
            Array part_o = alloc_temp({static_cast<int>(total_splits_), h_q_, kHeadDim}, mx::float32);

            {
                auto* pso = d.get_kernel("nc_dsa_batch_mqa_split", lib);
                check_pso(pso, 256, "nc_dsa_batch_mqa_split");
                encoder.set_compute_pipeline_state(pso);
                int idx = 0;
                encoder.set_input_array(inputs[0], idx++);
                encoder.set_input_array(sel, idx++);
                encoder.set_bytes(lanes_.data(), lanes_.size(), idx++);
                encoder.set_bytes(gmeta, idx++);
                encoder.set_output_array(part_m, idx++);
                encoder.set_output_array(part_l, idx++);
                encoder.set_output_array(part_o, idx++);
                for (int s = 0; s < kMaxChunkW; ++s) {
                    const int b = std::min(s, w_ - 1);
                    encoder.set_input_array(outputs[static_cast<size_t>(1 + 3 * b + 0)], idx++);
                }
                for (int s = 0; s < kMaxChunkW; ++s) {
                    const int b = std::min(s, w_ - 1);
                    encoder.set_input_array(outputs[static_cast<size_t>(1 + 3 * b + 1)], idx++);
                }
                encoder.dispatch_threadgroups(
                    MTL::Size(static_cast<size_t>(max_splits_), static_cast<size_t>(w_), 1),
                    MTL::Size(256, 1, 1));
            }

            {
                auto* pso = d.get_kernel("nc_dsa_batch_mqa_combine", lib);
                check_pso(pso, 256, "nc_dsa_batch_mqa_combine");
                encoder.set_compute_pipeline_state(pso);
                int idx = 0;
                encoder.set_bytes(lanes_.data(), lanes_.size(), idx++);
                encoder.set_bytes(gmeta, idx++);
                encoder.set_input_array(part_m, idx++);
                encoder.set_input_array(part_l, idx++);
                encoder.set_input_array(part_o, idx++);
                encoder.set_output_array(outputs[0], idx++);
                encoder.dispatch_threadgroups(
                    MTL::Size(static_cast<size_t>(h_q_), static_cast<size_t>(w_), 1),
                    MTL::Size(256, 1, 1));
            }
        }
    }

    DEFINE_NAME(NemoChonkDsaBatchDecode)

    std::vector<mx::Shape> output_shapes(const std::vector<Array>& inputs) override {
        std::vector<mx::Shape> shapes;
        shapes.reserve(static_cast<size_t>(1 + 3 * w_));
        shapes.push_back({w_, h_q_, kHeadDim});
        for (int c = 0; c < 3 * w_; ++c) {
            shapes.push_back(inputs[static_cast<size_t>(6 + c)].shape());
        }
        return shapes;
    }

    bool is_equivalent(const Primitive& other) const override {
        const auto& rhs = static_cast<const NemoChonkDsaBatchDecodePrimitive&>(other);
        return h_q_ == rhs.h_q_ &&
               h_idx_ == rhs.h_idx_ &&
               w_ == rhs.w_ &&
               max_top_k_eff_ == rhs.max_top_k_eff_ &&
               max_segs_ == rhs.max_segs_ &&
               max_topk_segs_ == rhs.max_topk_segs_ &&
               max_splits_ == rhs.max_splits_ &&
               total_scores_ == rhs.total_scores_ &&
               total_hists_ == rhs.total_hists_ &&
               num_need_topk_ == rhs.num_need_topk_ &&
               total_splits_ == rhs.total_splits_ &&
               donatable_mask_ == rhs.donatable_mask_ &&
               std::bit_cast<uint32_t>(attn_scale_) == std::bit_cast<uint32_t>(rhs.attn_scale_) &&
               lanes_ == rhs.lanes_;
    }

private:
    static MTL::Library* build_library(mx::metal::Device& device, int h_q, int h_idx) {
        const std::string lib_name =
            "vf_nc_dsa_batch_decode_hq" + std::to_string(h_q) + "_hi" + std::to_string(h_idx);
        return device.get_library(lib_name, [&] {
            std::string src = "#include <metal_stdlib>\nusing namespace metal;\n";
            src += dsa_metal_header();
            src += "\nconstant constexpr uint H_Q = " + std::to_string(h_q) + "u;\n";
            src += "constant constexpr uint H_IDX = " + std::to_string(h_idx) + "u;\n";
            src += R"metal(
struct DsaBatchLaneMeta {
    uint pos;
    uint vis;
    uint cap;
    uint top_k_eff;
    uint num_segs;
    uint seg_span;
    uint score_off;
    uint hist_off;
    uint plan_off;
    uint cand_slot;
    uint split_k;
    uint split_off;
};

struct DsaBatchGlobalMeta {
    uint w;
    uint max_top_k_eff;
    uint cap_slots;
    uint pad0;
    float score_scale;
    float attn_scale;
    uint pad1;
    uint pad2;
};

inline device uchar* nc_dsa_pick8_rw(
    uint b,
    device uchar* p0, device uchar* p1, device uchar* p2, device uchar* p3,
    device uchar* p4, device uchar* p5, device uchar* p6, device uchar* p7) {
    switch (b) {
    case 0u: return p0;
    case 1u: return p1;
    case 2u: return p2;
    case 3u: return p3;
    case 4u: return p4;
    case 5u: return p5;
    case 6u: return p6;
    default: return p7;
    }
}

inline const device uchar* nc_dsa_pick8_ro(
    uint b,
    const device uchar* p0, const device uchar* p1, const device uchar* p2, const device uchar* p3,
    const device uchar* p4, const device uchar* p5, const device uchar* p6, const device uchar* p7) {
    switch (b) {
    case 0u: return p0;
    case 1u: return p1;
    case 2u: return p2;
    case 3u: return p3;
    case 4u: return p4;
    case 5u: return p5;
    case 6u: return p6;
    default: return p7;
    }
}

kernel void nc_dsa_batch_copy_u16(
    const device uint4* src [[buffer(0)]],
    device uint4* dst [[buffer(1)]],
    constant uint& nvecs [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    #pragma clang fp reassociate(off) contract(off)
    if (gid < nvecs) {
        dst[gid] = src[gid];
    }
}

kernel void nc_dsa_batch_copy_bytes(
    const device uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant uint& nbytes [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    #pragma clang fp reassociate(off) contract(off)
    if (gid < nbytes) {
        dst[gid] = src[gid];
    }
}

kernel void nc_dsa_batch_kv_append(
    const device uchar* k_plane [[buffer(0)]],
    const device uchar* v_plane [[buffer(1)]],
    const device uchar* k_idx_fp8 [[buffer(2)]],
    const constant DsaBatchLaneMeta* lanes [[buffer(3)]],
    device uchar* kc0 [[buffer(4)]], device uchar* kc1 [[buffer(5)]],
    device uchar* kc2 [[buffer(6)]], device uchar* kc3 [[buffer(7)]],
    device uchar* kc4 [[buffer(8)]], device uchar* kc5 [[buffer(9)]],
    device uchar* kc6 [[buffer(10)]], device uchar* kc7 [[buffer(11)]],
    device uchar* vc0 [[buffer(12)]], device uchar* vc1 [[buffer(13)]],
    device uchar* vc2 [[buffer(14)]], device uchar* vc3 [[buffer(15)]],
    device uchar* vc4 [[buffer(16)]], device uchar* vc5 [[buffer(17)]],
    device uchar* vc6 [[buffer(18)]], device uchar* vc7 [[buffer(19)]],
    device uchar* ik0 [[buffer(20)]], device uchar* ik1 [[buffer(21)]],
    device uchar* ik2 [[buffer(22)]], device uchar* ik3 [[buffer(23)]],
    device uchar* ik4 [[buffer(24)]], device uchar* ik5 [[buffer(25)]],
    device uchar* ik6 [[buffer(26)]], device uchar* ik7 [[buffer(27)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    #pragma clang fp reassociate(off) contract(off)
    const uint b = tg_pos.y;
    const uint pos = lanes[b].pos;
    if (tid < 66u) {
        device uchar* dst = nc_dsa_pick8_rw(b, kc0, kc1, kc2, kc3, kc4, kc5, kc6, kc7);
        const device uint* src4 = (const device uint*)(k_plane + size_t(b) * 264u);
        device uint* dst4 = (device uint*)(dst + size_t(pos) * 264u);
        dst4[tid] = src4[tid];
    } else if (tid < 132u) {
        const uint u = tid - 66u;
        device uchar* dst = nc_dsa_pick8_rw(b, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7);
        const device uint* src4 = (const device uint*)(v_plane + size_t(b) * 264u);
        device uint* dst4 = (device uint*)(dst + size_t(pos) * 264u);
        dst4[u] = src4[u];
    } else if (tid < 165u) {
        const uint u = tid - 132u;
        device uchar* dst = nc_dsa_pick8_rw(b, ik0, ik1, ik2, ik3, ik4, ik5, ik6, ik7);
        const device uint* src4 = (const device uint*)(k_idx_fp8 + size_t(b) * 132u);
        device uint* dst4 = (device uint*)(dst + size_t(pos) * 132u);
        dst4[u] = src4[u];
    }
}

kernel void nc_dsa_batch_score_and_hist(
    const device uchar* q_fp8 [[buffer(0)]],
    const device float* w_idx [[buffer(1)]],
    const constant DsaBatchLaneMeta* lanes [[buffer(2)]],
    constant DsaBatchGlobalMeta& gmeta [[buffer(3)]],
    device float* scores [[buffer(4)]],
    device uint* part_hist [[buffer(5)]],
    const device uchar* ik0 [[buffer(6)]], const device uchar* ik1 [[buffer(7)]],
    const device uchar* ik2 [[buffer(8)]], const device uchar* ik3 [[buffer(9)]],
    const device uchar* ik4 [[buffer(10)]], const device uchar* ik5 [[buffer(11)]],
    const device uchar* ik6 [[buffer(12)]], const device uchar* ik7 [[buffer(13)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp reassociate(off) contract(off)
    const uint seg = tg_pos.x;
    const uint b = tg_pos.y;
    if (b >= gmeta.w) return;
    const DsaBatchLaneMeta lm = lanes[b];
    if (seg >= lm.num_segs) return;

    const bool need_hist = (lm.cand_slot != 0xFFFFFFFFu);
    threadgroup float e4m3_lut[256];
    threadgroup atomic_uint local_hist[2048];
    e4m3_lut[tid] = dsv41_e4m3fn_to_f32(uchar(tid));
    if (need_hist) {
        for (uint bin = tid; bin < 2048u; bin += 256u) {
            atomic_store_explicit(&local_hist[bin], 0u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device uchar* k_cache = nc_dsa_pick8_ro(b, ik0, ik1, ik2, ik3, ik4, ik5, ik6, ik7);
    const uint vis_len = lm.vis;
    const uint valid_cap = min(vis_len, lm.cap);
    const float score_scale = gmeta.score_scale;
    const uint seg_start = min(seg * lm.seg_span, vis_len);
    const uint seg_stop = min(seg_start + lm.seg_span, vis_len);
    const uint valid_end = min(seg_stop, valid_cap);
    device float* row_scores = scores + size_t(lm.score_off);

    if constexpr (H_IDX == 4u) {
        const uint sub = lane & 7u;
        const uint key_in_tg = sg * 4u + (lane >> 3);
        const uint c_base = sub * 16u;
        const uint g_idx = sub >> 1;

        float4 q_reg[4][4];
        float w_reg[4];
        #pragma unroll
        for (uint h = 0u; h < 4u; ++h) {
            const auto qp = q_fp8 + (size_t(b) * 4u + h) * 132u;
            const uchar sc_q = qp[128u + g_idx];
            q_reg[h][0] = nc_dsa_dequant_lut4(nc_dsa_load_u32(qp + c_base + 0u), sc_q, e4m3_lut);
            q_reg[h][1] = nc_dsa_dequant_lut4(nc_dsa_load_u32(qp + c_base + 4u), sc_q, e4m3_lut);
            q_reg[h][2] = nc_dsa_dequant_lut4(nc_dsa_load_u32(qp + c_base + 8u), sc_q, e4m3_lut);
            q_reg[h][3] = nc_dsa_dequant_lut4(nc_dsa_load_u32(qp + c_base + 12u), sc_q, e4m3_lut);
            w_reg[h] = w_idx[size_t(b) * 4u + h];
        }

        for (uint s = seg_start + key_in_tg; s < seg_stop; s += 32u) {
            float sc_val = -INFINITY;
            if (s < valid_end) {
                const auto kp = k_cache + size_t(s) * 132u;
                const uchar sc_k = kp[128u + g_idx];
                const float4 kv0 = nc_dsa_dequant_lut4(nc_dsa_load_u32(kp + c_base + 0u), sc_k, e4m3_lut);
                const float4 kv1 = nc_dsa_dequant_lut4(nc_dsa_load_u32(kp + c_base + 4u), sc_k, e4m3_lut);
                const float4 kv2 = nc_dsa_dequant_lut4(nc_dsa_load_u32(kp + c_base + 8u), sc_k, e4m3_lut);
                const float4 kv3 = nc_dsa_dequant_lut4(nc_dsa_load_u32(kp + c_base + 12u), sc_k, e4m3_lut);
                float total = 0.0f;
                #pragma unroll
                for (uint h = 0u; h < 4u; ++h) {
                    const float l0 = ((q_reg[h][0].x * kv0.x + q_reg[h][0].y * kv0.y) + q_reg[h][0].z * kv0.z) + q_reg[h][0].w * kv0.w;
                    const float l1 = ((q_reg[h][1].x * kv1.x + q_reg[h][1].y * kv1.y) + q_reg[h][1].z * kv1.z) + q_reg[h][1].w * kv1.w;
                    const float l2 = ((q_reg[h][2].x * kv2.x + q_reg[h][2].y * kv2.y) + q_reg[h][2].z * kv2.z) + q_reg[h][2].w * kv2.w;
                    const float l3 = ((q_reg[h][3].x * kv3.x + q_reg[h][3].y * kv3.y) + q_reg[h][3].z * kv3.z) + q_reg[h][3].w * kv3.w;
                    float dot = (l0 + l1) + (l2 + l3);
                    dot = dot + simd_shuffle_xor(dot, 1u);
                    dot = dot + simd_shuffle_xor(dot, 2u);
                    dot = dot + simd_shuffle_xor(dot, 4u);
                    total = total + w_reg[h] * ((dot > 0.0f) ? dot : 0.0f);
                }
                sc_val = total * score_scale;
            }
            if (sub == 0u) {
                row_scores[s] = sc_val;
                if (need_hist) {
                    atomic_fetch_add_explicit(
                        &local_hist[nc_dsa_hi_bin(nc_dsa_f32_to_desc_key(sc_val))], 1u, memory_order_relaxed);
                }
            }
        }
    } else {
        const uint sub = lane & 15u;
        const uint key_in_tg = sg * 2u + (lane >> 4);
        const uint c_base = sub * 8u;
        const uint g_idx = sub >> 2;

        float4 q_reg[8][2];
        float w_reg[8];
        #pragma unroll
        for (uint h = 0u; h < 8u; ++h) {
            const auto qp = q_fp8 + (size_t(b) * 8u + h) * 132u;
            const uchar sc_q = qp[128u + g_idx];
            q_reg[h][0] = nc_dsa_dequant_lut4(nc_dsa_load_u32(qp + c_base + 0u), sc_q, e4m3_lut);
            q_reg[h][1] = nc_dsa_dequant_lut4(nc_dsa_load_u32(qp + c_base + 4u), sc_q, e4m3_lut);
            w_reg[h] = w_idx[size_t(b) * 8u + h];
        }

        for (uint s = seg_start + key_in_tg; s < seg_stop; s += 16u) {
            float sc_val = -INFINITY;
            if (s < valid_end) {
                const auto kp = k_cache + size_t(s) * 132u;
                const uchar sc_k = kp[128u + g_idx];
                const float4 kv0 = nc_dsa_dequant_lut4(nc_dsa_load_u32(kp + c_base + 0u), sc_k, e4m3_lut);
                const float4 kv1 = nc_dsa_dequant_lut4(nc_dsa_load_u32(kp + c_base + 4u), sc_k, e4m3_lut);
                float total = 0.0f;
                #pragma unroll
                for (uint h = 0u; h < 8u; ++h) {
                    const float l0 = ((q_reg[h][0].x * kv0.x + q_reg[h][0].y * kv0.y) + q_reg[h][0].z * kv0.z) + q_reg[h][0].w * kv0.w;
                    const float l1 = ((q_reg[h][1].x * kv1.x + q_reg[h][1].y * kv1.y) + q_reg[h][1].z * kv1.z) + q_reg[h][1].w * kv1.w;
                    float dot = l0 + l1;
                    dot = dot + simd_shuffle_xor(dot, 1u);
                    dot = dot + simd_shuffle_xor(dot, 2u);
                    dot = dot + simd_shuffle_xor(dot, 4u);
                    dot = dot + simd_shuffle_xor(dot, 8u);
                    total = total + w_reg[h] * ((dot > 0.0f) ? dot : 0.0f);
                }
                sc_val = total * score_scale;
            }
            if (sub == 0u) {
                row_scores[s] = sc_val;
                if (need_hist) {
                    atomic_fetch_add_explicit(
                        &local_hist[nc_dsa_hi_bin(nc_dsa_f32_to_desc_key(sc_val))], 1u, memory_order_relaxed);
                }
            }
        }
    }

    if (need_hist) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device uint* dst_hist = part_hist + size_t(lm.hist_off + seg) * 2048u;
        for (uint bin = tid; bin < 2048u; bin += 256u) {
            dst_hist[bin] = atomic_load_explicit(&local_hist[bin], memory_order_relaxed);
        }
    }
}

kernel void nc_dsa_batch_topk_reduce(
    const constant DsaBatchLaneMeta* lanes [[buffer(0)]],
    constant DsaBatchGlobalMeta& gmeta [[buffer(1)]],
    const device uint* part_hist [[buffer(2)]],
    device uint* meta [[buffer(3)]],
    device uint* seg_plan [[buffer(4)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp reassociate(off) contract(off)
    const uint b = tg_pos.y;
    if (b >= gmeta.w) return;
    const DsaBatchLaneMeta lm = lanes[b];
    if (lm.cand_slot == 0xFFFFFFFFu) return;

    const uint TOPK = lm.top_k_eff;
    const uint S = lm.num_segs;
    const uint CAP_SLOTS = gmeta.cap_slots;
    device uint* row_meta = meta + size_t(b) * 8u;
    device uint* row_plan = seg_plan + size_t(lm.plan_off) * 2u;

    const device uint* q_hist = part_hist + size_t(lm.hist_off) * 2048u;
    threadgroup uint tot_hist[2048];
    uint tot_reg[8];
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) tot_reg[k] = 0u;
    for (uint s = 0u; s < S; ++s) {
        const auto sh = q_hist + size_t(s) * 2048u;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            tot_reg[k] += sh[tid + k * 256u];
        }
    }
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        tot_hist[tid + k * 256u] = tot_reg[k];
    }
    threadgroup uint sg_totals[8];
    threadgroup uint tg_cutoff_bin;
    threadgroup uint tg_strict_tot;
    threadgroup uint tg_bucket_cnt;
    if (tid == 0u) {
        tg_cutoff_bin = 2029u;
        tg_strict_tot = 0u;
        tg_bucket_cnt = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint blk_sum = 0u;
    const uint b0 = tid * 8u;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        blk_sum += tot_hist[b0 + i];
    }
    const uint sg_sum = simd_sum(blk_sum);
    const uint loc_exc = simd_prefix_exclusive_sum(blk_sum);
    if (lane == 0u) sg_totals[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint running = loc_exc;
    for (uint s = 0u; s < sg; ++s) running += sg_totals[s];
    for (uint i = 0u; i < 8u; ++i) {
        const uint bin = b0 + i;
        const uint c = tot_hist[bin];
        if (running < TOPK && TOPK <= running + c) {
            tg_cutoff_bin = bin;
            tg_strict_tot = running;
            tg_bucket_cnt = c;
        }
        running += c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint cutoff_bin = tg_cutoff_bin;
    const uint strict_tot = tg_strict_tot;
    const uint bucket_cnt = tg_bucket_cnt;
    const uint need = TOPK - strict_tot;
    const bool is_singleton = (cutoff_bin == kDsaZeroBin) || (cutoff_bin == kDsaNegInfBin);

    threadgroup uint seg_lt[128];
    threadgroup uint seg_eq[128];
    for (uint s = sg; s < S; s += 8u) {
        const auto sh = q_hist + size_t(s) * 2048u;
        uint lt_s = 0u;
        for (uint bin = lane; bin < cutoff_bin; bin += 32u) {
            lt_s += sh[bin];
        }
        lt_s = simd_sum(lt_s);
        if (lane == 0u) {
            seg_lt[s] = lt_s;
            seg_eq[s] = sh[cutoff_bin];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint run_lt = 0u;
        uint run_eq = 0u;
        uint run_cap_eq = 0u;
        for (uint s = 0u; s < S; ++s) {
            const uint my_lt = seg_lt[s];
            const uint my_eq = seg_eq[s];
            const bool take_eq = !is_singleton || (run_eq < need);
            const uint write_base = run_lt + run_cap_eq;
            const uint my_writes = my_lt + (take_eq ? my_eq : 0u);
            row_plan[s * 2u + 0u] = write_base;
            row_plan[s * 2u + 1u] = my_writes | (take_eq ? 0x80000000u : 0u);
            run_lt += my_lt;
            run_eq += my_eq;
            if (take_eq) run_cap_eq += my_eq;
        }
        const uint captured_total = strict_tot + run_cap_eq;
        const bool overflow = (captured_total > CAP_SLOTS);
        row_meta[0] = overflow ? 1u : 0u;
        row_meta[1] = cutoff_bin;
        row_meta[2] = strict_tot;
        row_meta[3] = need;
        row_meta[4] = captured_total;
        row_meta[5] = bucket_cnt;
        row_meta[6] = 0u;
        row_meta[7] = 0u;
    }
}

kernel void nc_dsa_batch_topk_capture(
    const constant DsaBatchLaneMeta* lanes [[buffer(0)]],
    constant DsaBatchGlobalMeta& gmeta [[buffer(1)]],
    const device float* scores [[buffer(2)]],
    const device uint* meta [[buffer(3)]],
    const device uint* seg_plan [[buffer(4)]],
    device uint* cand_key [[buffer(5)]],
    device uint* cand_pos [[buffer(6)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp reassociate(off) contract(off)
    const uint seg = tg_pos.x;
    const uint b = tg_pos.y;
    if (b >= gmeta.w) return;
    const DsaBatchLaneMeta lm = lanes[b];
    if (lm.cand_slot == 0xFFFFFFFFu || seg >= lm.num_segs) return;

    const auto row_meta = meta + size_t(b) * 8u;
    if (row_meta[0] != 0u) return;
    const uint cutoff_bin = row_meta[1];

    const auto row_plan = seg_plan + size_t(lm.plan_off + seg) * 2u;
    const uint seg_write_base = row_plan[0];
    const uint flags_and_writes = row_plan[1];
    const uint my_writes = flags_and_writes & 0x7FFFFFFFu;
    const bool capture_eq = ((flags_and_writes & 0x80000000u) != 0u);
    if (my_writes == 0u) return;

    threadgroup atomic_uint seg_cursor;
    if (tid == 0u) {
        atomic_store_explicit(&seg_cursor, seg_write_base, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint vis = lm.vis;
    const uint seg_start = min(seg * lm.seg_span, vis);
    const uint seg_stop = min(seg_start + lm.seg_span, vis);
    const uint vec_end = seg_start + ((seg_stop - seg_start) & ~3u);
    const auto row_s = scores + size_t(lm.score_off);
    const uint CAP_SLOTS = gmeta.cap_slots;
    device uint* row_ck = cand_key + size_t(lm.cand_slot) * CAP_SLOTS;
    device uint* row_cp = cand_pos + size_t(lm.cand_slot) * CAP_SLOTS;

    for (uint base = seg_start + sg * 128u; base < vec_end; base += 1024u) {
        const uint pos = base + lane * 4u;
        uint keys[4];
        uint ppos[4];
        uint cnt = 0u;
        if (pos < vec_end) {
            const float4 v = nc_dsa_load_f4(row_s + pos);
            const float vals[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint k = nc_dsa_f32_to_desc_key(vals[i]);
                const uint bin = nc_dsa_hi_bin(k);
                if (bin < cutoff_bin || (capture_eq && bin == cutoff_bin)) {
                    keys[cnt] = k;
                    ppos[cnt] = isfinite(vals[i]) ? (pos + i) : ((pos + i) | 0x80000000u);
                    ++cnt;
                }
            }
        }
        const uint warp_cnt = simd_sum(cnt);
        if (warp_cnt > 0u) {
            const uint loc = simd_prefix_exclusive_sum(cnt);
            uint warp_base = 0u;
            if (lane == 0u) {
                warp_base = atomic_fetch_add_explicit(&seg_cursor, warp_cnt, memory_order_relaxed);
            }
            warp_base = simd_broadcast_first(warp_base);
            const uint out_off = warp_base + loc;
            for (uint i = 0u; i < cnt; ++i) {
                row_ck[out_off + i] = keys[i];
                row_cp[out_off + i] = ppos[i];
            }
        }
    }

    if (tid < (seg_stop - vec_end)) {
        const uint pos = vec_end + tid;
        const float s_val = row_s[pos];
        const uint k = nc_dsa_f32_to_desc_key(s_val);
        const uint bin = nc_dsa_hi_bin(k);
        if (bin < cutoff_bin || (capture_eq && bin == cutoff_bin)) {
            const uint slot = atomic_fetch_add_explicit(&seg_cursor, 1u, memory_order_relaxed);
            row_ck[slot] = k;
            row_cp[slot] = isfinite(s_val) ? pos : (pos | 0x80000000u);
        }
    }
}

kernel void nc_dsa_batch_topk_finish(
    const constant DsaBatchLaneMeta* lanes [[buffer(0)]],
    constant DsaBatchGlobalMeta& gmeta [[buffer(1)]],
    const device float* scores [[buffer(2)]],
    const device uint* cand_key [[buffer(3)]],
    const device uint* cand_pos [[buffer(4)]],
    const device uint* meta [[buffer(5)]],
    device int* sel [[buffer(6)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp reassociate(off) contract(off)
    const uint b = tg_pos.y;
    if (b >= gmeta.w) return;
    const DsaBatchLaneMeta lm = lanes[b];
    const uint vis = lm.vis;
    const uint TOPK = lm.top_k_eff;
    const uint CAP_SLOTS = gmeta.cap_slots;
    const auto row_s = scores + size_t(lm.score_off);
    device int* dst = sel + size_t(b) * gmeta.max_top_k_eff;

    if (lm.cand_slot == 0xFFFFFFFFu || vis <= TOPK) {
        for (uint i = tid; i < TOPK; i += 1024u) {
            dst[i] = (i < vis && isfinite(row_s[i])) ? int(i) : -1;
        }
        return;
    }

    const auto row_meta = meta + size_t(b) * 8u;
    const uint overflow = row_meta[0];
    const uint cutoff_bin = row_meta[1];
    const uint strict_tot = row_meta[2];
    const uint need = row_meta[3];
    const uint captured_total = row_meta[4];
    const uint bucket_cnt = row_meta[5];

    uint bin_lo = 0u;
    uint bin_hi = 0u;
    nc_dsa_hi_bin_range(cutoff_bin, bin_lo, bin_hi);
    const uint span = bin_hi - bin_lo;

    threadgroup atomic_uint hist[512];
    threadgroup uint selected[2048];
    threadgroup uint sg_totals[32];
    threadgroup uint tg_cut_bin;
    threadgroup uint tg_cut_rem;
    threadgroup uint tg_cut_cnt;
    threadgroup uint tg_scalar;
    threadgroup atomic_uint sel_cursor;

    uint cutoff_key = bin_lo;
    uint take_eq = need;
    uint eq_cnt = (overflow == 0u) ? (captured_total - strict_tot) : bucket_cnt;

    if (overflow == 0u) {
        const auto row_ck = cand_key + size_t(lm.cand_slot) * CAP_SLOTS;
        const auto row_cp = cand_pos + size_t(lm.cand_slot) * CAP_SLOTS;

        if (span > 0u) {
            uint delta_prefix = 0u;
            uint rem = need;

            if (span <= 0x1FFFFu) {
                uint c0 = 0u;
                for (uint idx = tid; idx < captured_total; idx += 1024u) {
                    const uint k = row_ck[idx];
                    if (k >= bin_lo && k <= bin_hi && ((k - bin_lo) < 0x10000u)) {
                        ++c0;
                    }
                }
                const uint sg_sum = simd_sum(c0);
                if (lane == 0u) sg_totals[sg] = sg_sum;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    const uint tot0 = simd_sum(sg_totals[lane]);
                    if (lane == 0u) tg_scalar = tot0;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint tot0 = tg_scalar;
                if (rem > tot0) {
                    delta_prefix = 0x10000u;
                    rem -= tot0;
                }
            } else {
                if (tid < 512u) {
                    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint idx = tid; idx < captured_total; idx += 1024u) {
                    const uint k = row_ck[idx];
                    if (k >= bin_lo && k <= bin_hi) {
                        const uint d = k - bin_lo;
                        atomic_fetch_add_explicit(&hist[(d >> 16) & 511u], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint c_bin = 0u;
                uint loc_exc = 0u;
                if (tid < 512u) {
                    c_bin = atomic_load_explicit(&hist[tid], memory_order_relaxed);
                    const uint sg_sum = simd_sum(c_bin);
                    loc_exc = simd_prefix_exclusive_sum(c_bin);
                    if (lane == 0u) sg_totals[sg] = sg_sum;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 512u) {
                    uint before = loc_exc;
                    for (uint s = 0u; s < sg; ++s) before += sg_totals[s];
                    if (before < rem && rem <= before + c_bin) {
                        tg_cut_bin = tid;
                        tg_cut_rem = rem - before;
                        tg_cut_cnt = c_bin;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                delta_prefix = tg_cut_bin << 16;
                rem = tg_cut_rem;
            }

            for (int pass = 0; pass < 2; ++pass) {
                const uint sh = (pass == 0) ? 8u : 0u;
                const uint mask = (pass == 0) ? 0xFFFF0000u : 0xFFFFFF00u;
                if (tid < 256u) {
                    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint idx = tid; idx < captured_total; idx += 1024u) {
                    const uint k = row_ck[idx];
                    if (k >= bin_lo && k <= bin_hi) {
                        const uint d = k - bin_lo;
                        if ((d & mask) == delta_prefix) {
                            atomic_fetch_add_explicit(&hist[(d >> sh) & 255u], 1u, memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint c_bin = 0u;
                uint loc_exc = 0u;
                if (tid < 256u) {
                    c_bin = atomic_load_explicit(&hist[tid], memory_order_relaxed);
                    const uint sg_sum = simd_sum(c_bin);
                    loc_exc = simd_prefix_exclusive_sum(c_bin);
                    if (lane == 0u) sg_totals[sg] = sg_sum;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 256u) {
                    uint before = loc_exc;
                    for (uint s = 0u; s < sg; ++s) before += sg_totals[s];
                    if (before < rem && rem <= before + c_bin) {
                        tg_cut_bin = tid;
                        tg_cut_rem = rem - before;
                        tg_cut_cnt = c_bin;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                delta_prefix |= (tg_cut_bin << sh);
                rem = tg_cut_rem;
            }

            cutoff_key = bin_lo + delta_prefix;
            take_eq = rem;
            eq_cnt = tg_cut_cnt;
        }

        uint max_tie_pos = 0x7FFFFFFFu;
        if (take_eq < eq_cnt) {
            uint pos_prefix = 0u;
            uint pos_rem = take_eq;
            const int start_shift = (vis <= (1u << 18)) ? 9 : ((vis <= (1u << 27)) ? 18 : 27);
            for (int sh = start_shift; sh >= 0; sh -= 9) {
                const uint pmask = (sh == start_shift) ? 0u : (~0u << uint(sh + 9));
                if (tid < 512u) {
                    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint idx = tid; idx < captured_total; idx += 1024u) {
                    if (row_ck[idx] == cutoff_key) {
                        const uint p = row_cp[idx] & 0x7FFFFFFFu;
                        if ((p & pmask) == pos_prefix) {
                            atomic_fetch_add_explicit(&hist[(p >> uint(sh)) & 511u], 1u, memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint c_bin = 0u;
                uint loc_exc = 0u;
                if (tid < 512u) {
                    c_bin = atomic_load_explicit(&hist[tid], memory_order_relaxed);
                    const uint sg_sum = simd_sum(c_bin);
                    loc_exc = simd_prefix_exclusive_sum(c_bin);
                    if (lane == 0u) sg_totals[sg] = sg_sum;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 512u) {
                    uint before = loc_exc;
                    for (uint s = 0u; s < sg; ++s) before += sg_totals[s];
                    if (before < pos_rem && pos_rem <= before + c_bin) {
                        tg_cut_bin = tid;
                        tg_cut_rem = pos_rem - before;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                pos_prefix |= (tg_cut_bin << uint(sh));
                pos_rem = tg_cut_rem;
            }
            max_tie_pos = pos_prefix;
        }

        if (tid == 0u) {
            atomic_store_explicit(&sel_cursor, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint base = sg * 32u; base < captured_total; base += 1024u) {
            const uint idx = base + lane;
            bool win = false;
            uint ppos = 0xFFFFFFFFu;
            if (idx < captured_total) {
                const uint k = row_ck[idx];
                ppos = row_cp[idx];
                win = (k < cutoff_key) || (k == cutoff_key && ((ppos & 0x7FFFFFFFu) <= max_tie_pos));
            }
            const uint w_cnt = simd_sum(uint(win));
            if (w_cnt > 0u) {
                const uint loc = simd_prefix_exclusive_sum(uint(win));
                uint w_base = 0u;
                if (lane == 0u) {
                    w_base = atomic_fetch_add_explicit(&sel_cursor, w_cnt, memory_order_relaxed);
                }
                w_base = simd_broadcast_first(w_base);
                if (win) {
                    selected[w_base + loc] = ppos;
                }
            }
        }
    } else {
        const uint vec_end = vis & ~3u;

        if (span > 0u) {
            uint delta_prefix = 0u;
            uint rem = need;

            if (span <= 0x1FFFFu) {
                uint c0 = 0u;
                for (uint pos = tid * 4u; pos < vec_end; pos += 1024u * 4u) {
                    const float4 v = nc_dsa_load_f4(row_s + pos);
                    const uint k0 = nc_dsa_f32_to_desc_key(v.x);
                    const uint k1 = nc_dsa_f32_to_desc_key(v.y);
                    const uint k2 = nc_dsa_f32_to_desc_key(v.z);
                    const uint k3 = nc_dsa_f32_to_desc_key(v.w);
                    c0 += uint(k0 >= bin_lo && k0 <= bin_hi && ((k0 - bin_lo) < 0x10000u));
                    c0 += uint(k1 >= bin_lo && k1 <= bin_hi && ((k1 - bin_lo) < 0x10000u));
                    c0 += uint(k2 >= bin_lo && k2 <= bin_hi && ((k2 - bin_lo) < 0x10000u));
                    c0 += uint(k3 >= bin_lo && k3 <= bin_hi && ((k3 - bin_lo) < 0x10000u));
                }
                if (tid < (vis - vec_end)) {
                    const uint k = nc_dsa_f32_to_desc_key(row_s[vec_end + tid]);
                    c0 += uint(k >= bin_lo && k <= bin_hi && ((k - bin_lo) < 0x10000u));
                }
                const uint sg_sum = simd_sum(c0);
                if (lane == 0u) sg_totals[sg] = sg_sum;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    const uint tot0 = simd_sum(sg_totals[lane]);
                    if (lane == 0u) tg_scalar = tot0;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint tot0 = tg_scalar;
                if (rem > tot0) {
                    delta_prefix = 0x10000u;
                    rem -= tot0;
                }
            } else {
                if (tid < 512u) {
                    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint pos = tid * 4u; pos < vec_end; pos += 1024u * 4u) {
                    const float4 v = nc_dsa_load_f4(row_s + pos);
                    const uint ks[4] = {
                        nc_dsa_f32_to_desc_key(v.x), nc_dsa_f32_to_desc_key(v.y),
                        nc_dsa_f32_to_desc_key(v.z), nc_dsa_f32_to_desc_key(v.w)
                    };
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        if (ks[i] >= bin_lo && ks[i] <= bin_hi) {
                            const uint d = ks[i] - bin_lo;
                            atomic_fetch_add_explicit(&hist[(d >> 16) & 511u], 1u, memory_order_relaxed);
                        }
                    }
                }
                if (tid < (vis - vec_end)) {
                    const uint k = nc_dsa_f32_to_desc_key(row_s[vec_end + tid]);
                    if (k >= bin_lo && k <= bin_hi) {
                        const uint d = k - bin_lo;
                        atomic_fetch_add_explicit(&hist[(d >> 16) & 511u], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint c_bin = 0u;
                uint loc_exc = 0u;
                if (tid < 512u) {
                    c_bin = atomic_load_explicit(&hist[tid], memory_order_relaxed);
                    const uint sg_sum = simd_sum(c_bin);
                    loc_exc = simd_prefix_exclusive_sum(c_bin);
                    if (lane == 0u) sg_totals[sg] = sg_sum;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 512u) {
                    uint before = loc_exc;
                    for (uint s = 0u; s < sg; ++s) before += sg_totals[s];
                    if (before < rem && rem <= before + c_bin) {
                        tg_cut_bin = tid;
                        tg_cut_rem = rem - before;
                        tg_cut_cnt = c_bin;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                delta_prefix = tg_cut_bin << 16;
                rem = tg_cut_rem;
            }

            for (int pass = 0; pass < 2; ++pass) {
                const uint sh = (pass == 0) ? 8u : 0u;
                const uint mask = (pass == 0) ? 0xFFFF0000u : 0xFFFFFF00u;
                if (tid < 256u) {
                    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint pos = tid * 4u; pos < vec_end; pos += 1024u * 4u) {
                    const float4 v = nc_dsa_load_f4(row_s + pos);
                    const uint ks[4] = {
                        nc_dsa_f32_to_desc_key(v.x), nc_dsa_f32_to_desc_key(v.y),
                        nc_dsa_f32_to_desc_key(v.z), nc_dsa_f32_to_desc_key(v.w)
                    };
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        if (ks[i] >= bin_lo && ks[i] <= bin_hi) {
                            const uint d = ks[i] - bin_lo;
                            if ((d & mask) == delta_prefix) {
                                atomic_fetch_add_explicit(&hist[(d >> sh) & 255u], 1u, memory_order_relaxed);
                            }
                        }
                    }
                }
                if (tid < (vis - vec_end)) {
                    const uint k = nc_dsa_f32_to_desc_key(row_s[vec_end + tid]);
                    if (k >= bin_lo && k <= bin_hi) {
                        const uint d = k - bin_lo;
                        if ((d & mask) == delta_prefix) {
                            atomic_fetch_add_explicit(&hist[(d >> sh) & 255u], 1u, memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint c_bin = 0u;
                uint loc_exc = 0u;
                if (tid < 256u) {
                    c_bin = atomic_load_explicit(&hist[tid], memory_order_relaxed);
                    const uint sg_sum = simd_sum(c_bin);
                    loc_exc = simd_prefix_exclusive_sum(c_bin);
                    if (lane == 0u) sg_totals[sg] = sg_sum;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 256u) {
                    uint before = loc_exc;
                    for (uint s = 0u; s < sg; ++s) before += sg_totals[s];
                    if (before < rem && rem <= before + c_bin) {
                        tg_cut_bin = tid;
                        tg_cut_rem = rem - before;
                        tg_cut_cnt = c_bin;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                delta_prefix |= (tg_cut_bin << sh);
                rem = tg_cut_rem;
            }

            cutoff_key = bin_lo + delta_prefix;
            take_eq = rem;
            eq_cnt = tg_cut_cnt;
        }

        uint max_tie_pos = 0x7FFFFFFFu;
        if (take_eq < eq_cnt) {
            uint pos_prefix = 0u;
            uint pos_rem = take_eq;
            const int start_shift = (vis <= (1u << 18)) ? 9 : ((vis <= (1u << 27)) ? 18 : 27);
            for (int sh = start_shift; sh >= 0; sh -= 9) {
                const uint pmask = (sh == start_shift) ? 0u : (~0u << uint(sh + 9));
                if (tid < 512u) {
                    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint pos = tid * 4u; pos < vec_end; pos += 1024u * 4u) {
                    if ((pos & pmask) != pos_prefix && ((pos + 3u) & pmask) != pos_prefix) {
                        continue;
                    }
                    const float4 v = nc_dsa_load_f4(row_s + pos);
                    const float vals[4] = {v.x, v.y, v.z, v.w};
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        const uint p = pos + i;
                        if ((p & pmask) == pos_prefix && nc_dsa_f32_to_desc_key(vals[i]) == cutoff_key) {
                            atomic_fetch_add_explicit(&hist[(p >> uint(sh)) & 511u], 1u, memory_order_relaxed);
                        }
                    }
                }
                if (tid < (vis - vec_end)) {
                    const uint p = vec_end + tid;
                    if ((p & pmask) == pos_prefix && nc_dsa_f32_to_desc_key(row_s[p]) == cutoff_key) {
                        atomic_fetch_add_explicit(&hist[(p >> uint(sh)) & 511u], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint c_bin = 0u;
                uint loc_exc = 0u;
                if (tid < 512u) {
                    c_bin = atomic_load_explicit(&hist[tid], memory_order_relaxed);
                    const uint sg_sum = simd_sum(c_bin);
                    loc_exc = simd_prefix_exclusive_sum(c_bin);
                    if (lane == 0u) sg_totals[sg] = sg_sum;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 512u) {
                    uint before = loc_exc;
                    for (uint s = 0u; s < sg; ++s) before += sg_totals[s];
                    if (before < pos_rem && pos_rem <= before + c_bin) {
                        tg_cut_bin = tid;
                        tg_cut_rem = pos_rem - before;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                pos_prefix |= (tg_cut_bin << uint(sh));
                pos_rem = tg_cut_rem;
            }
            max_tie_pos = pos_prefix;
        }

        if (tid == 0u) {
            atomic_store_explicit(&sel_cursor, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint base = sg * 128u; base < vec_end; base += 1024u * 4u) {
            const uint pos = base + lane * 4u;
            uint ppos[4];
            uint cnt = 0u;
            if (pos < vec_end) {
                const float4 v = nc_dsa_load_f4(row_s + pos);
                const float vals[4] = {v.x, v.y, v.z, v.w};
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    const uint p = pos + i;
                    const uint k = nc_dsa_f32_to_desc_key(vals[i]);
                    if (k < cutoff_key || (k == cutoff_key && p <= max_tie_pos)) {
                        ppos[cnt++] = isfinite(vals[i]) ? p : (p | 0x80000000u);
                    }
                }
            }
            const uint w_cnt = simd_sum(cnt);
            if (w_cnt > 0u) {
                const uint loc = simd_prefix_exclusive_sum(cnt);
                uint w_base = 0u;
                if (lane == 0u) {
                    w_base = atomic_fetch_add_explicit(&sel_cursor, w_cnt, memory_order_relaxed);
                }
                w_base = simd_broadcast_first(w_base);
                for (uint i = 0u; i < cnt; ++i) {
                    selected[w_base + loc + i] = ppos[i];
                }
            }
        }
        if (tid < (vis - vec_end)) {
            const uint p = vec_end + tid;
            const float s_val = row_s[p];
            const uint k = nc_dsa_f32_to_desc_key(s_val);
            if (k < cutoff_key || (k == cutoff_key && p <= max_tie_pos)) {
                const uint slot = atomic_fetch_add_explicit(&sel_cursor, 1u, memory_order_relaxed);
                selected[slot] = isfinite(s_val) ? p : (p | 0x80000000u);
            }
        }
    }

    uint sort_n = 1u;
    while (sort_n < TOPK) sort_n <<= 1;
    for (uint i = TOPK + tid; i < sort_n; i += 1024u) {
        selected[i] = 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sort_n > 1u) {
        nc_dsa_bitonic_sort_u32(selected, sort_n, tid, 1024u);
    }

    for (uint i = tid; i < TOPK; i += 1024u) {
        const uint v = selected[i];
        dst[i] = ((v & 0x80000000u) != 0u) ? -1 : int(v);
    }
}

kernel void nc_dsa_batch_mqa_single(
    const device bfloat* q [[buffer(0)]],
    const device int* sel [[buffer(1)]],
    const constant DsaBatchLaneMeta* lanes [[buffer(2)]],
    constant DsaBatchGlobalMeta& gmeta [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    const device uchar* kc0 [[buffer(5)]], const device uchar* kc1 [[buffer(6)]],
    const device uchar* kc2 [[buffer(7)]], const device uchar* kc3 [[buffer(8)]],
    const device uchar* kc4 [[buffer(9)]], const device uchar* kc5 [[buffer(10)]],
    const device uchar* kc6 [[buffer(11)]], const device uchar* kc7 [[buffer(12)]],
    const device uchar* vc0 [[buffer(13)]], const device uchar* vc1 [[buffer(14)]],
    const device uchar* vc2 [[buffer(15)]], const device uchar* vc3 [[buffer(16)]],
    const device uchar* vc4 [[buffer(17)]], const device uchar* vc5 [[buffer(18)]],
    const device uchar* vc6 [[buffer(19)]], const device uchar* vc7 [[buffer(20)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    #pragma clang fp reassociate(off) contract(off)
    const uint b = tg_pos.y;
    if (b >= gmeta.w) return;
    const DsaBatchLaneMeta lm = lanes[b];
    if (lm.split_k != 1u) return;

    const device uchar* k_cache = nc_dsa_pick8_ro(b, kc0, kc1, kc2, kc3, kc4, kc5, kc6, kc7);
    const device uchar* v_cache = nc_dsa_pick8_ro(b, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7);
    const uint K_SEL = lm.top_k_eff;
    const int vis = min(int(lm.vis), int(lm.cap));
    const float scale = gmeta.attn_scale;

    constexpr uint H_PER_SG = 4u;
    constexpr uint NUM_TG_THREADS = (H_Q / H_PER_SG) * 32u;
    constexpr uint K_STRIDE = NUM_TG_THREADS >> 6;
    constexpr uint K_ITERS = 16u / K_STRIDE;
    const uint d_base = lane * 8u;

    float q_reg[H_PER_SG][8];
    float o_reg[H_PER_SG][8];
    float m_reg[H_PER_SG];
    float l_reg[H_PER_SG];
    #pragma unroll
    for (uint hh = 0u; hh < H_PER_SG; ++hh) {
        const uint h = sg * H_PER_SG + hh;
        const auto qp = q + (size_t(b) * H_Q + h) * 256u + d_base;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            q_reg[hh][i] = float(qp[i]);
            o_reg[hh][i] = 0.0f;
        }
        m_reg[hh] = -INFINITY;
        l_reg[hh] = 0.0f;
    }

    threadgroup float kv_sram[16][256];
    threadgroup float p_sh[H_Q][16];

    const auto row_sel = sel + size_t(b) * gmeta.max_top_k_eff;
    const uint t0 = tid >> 6;
    const uint c4 = tid & 63u;
    const uint d_load = c4 * 4u;
    const uint sc_off = 256u + (c4 >> 3);

    for (uint base = 0u; base < K_SEL; base += 16u) {
        int my_idx = -1;
        bool my_ok = false;
        if (lane < 16u) {
            const uint k_slot = base + lane;
            const int idx = (k_slot < K_SEL) ? row_sel[k_slot] : -1;
            my_ok = (idx >= 0) && (idx < vis);
            my_idx = my_ok ? idx : -1;
        }
        const uint valid_mask = uint(simd_vote::vote_t(simd_ballot(my_ok))) & 0xFFFFu;
        if (valid_mask == 0u) {
            continue;
        }

        #pragma unroll
        for (uint k = 0u; k < K_ITERS; ++k) {
            const uint t = t0 + k * K_STRIDE;
            const int idx = simd_shuffle(my_idx, t);
            float4 val = float4(0.0f);
            if (idx >= 0) {
                const auto kp = k_cache + size_t(idx) * 264u;
                val = nc_dsa_dequant_clut4(
                    nc_dsa_load_u32(kp + d_load), kp[sc_off], kDsaE4m3Lut);
            }
            *(threadgroup float4*)(&kv_sram[t][d_load]) = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float my_s[H_PER_SG];
        #pragma unroll
        for (uint hh = 0u; hh < H_PER_SG; ++hh) {
            my_s[hh] = -INFINITY;
        }
        #pragma unroll
        for (uint t = 0u; t < 16u; ++t) {
            const float4 k0 = *(const threadgroup float4*)(&kv_sram[t][d_base]);
            const float4 k1 = *(const threadgroup float4*)(&kv_sram[t][d_base + 4u]);
            const bool t_ok = ((valid_mask >> t) & 1u) != 0u;
            float acc[H_PER_SG];
            #pragma unroll
            for (uint hh = 0u; hh < H_PER_SG; ++hh) acc[hh] = 0.0f;
            #pragma unroll
            for (uint hh = 0u; hh < H_PER_SG; ++hh) acc[hh] = acc[hh] + q_reg[hh][0] * k0.x;
            #pragma unroll
            for (uint hh = 0u; hh < H_PER_SG; ++hh) acc[hh] = acc[hh] + q_reg[hh][1] * k0.y;
            #pragma unroll
            for (uint hh = 0u; hh < H_PER_SG; ++hh) acc[hh] = acc[hh] + q_reg[hh][2] * k0.z;
            #pragma unroll
            for (uint hh = 0u; hh < H_PER_SG; ++hh) acc[hh] = acc[hh] + q_reg[hh][3] * k0.w;
            #pragma unroll
            for (uint hh = 0u; hh < H_PER_SG; ++hh) acc[hh] = acc[hh] + q_reg[hh][4] * k1.x;
            #pragma unroll
            for (uint hh = 0u; hh < H_PER_SG; ++hh) acc[hh] = acc[hh] + q_reg[hh][5] * k1.y;
            #pragma unroll
            for (uint hh = 0u; hh < H_PER_SG; ++hh) acc[hh] = acc[hh] + q_reg[hh][6] * k1.z;
            #pragma unroll
            for (uint hh = 0u; hh < H_PER_SG; ++hh) acc[hh] = acc[hh] + q_reg[hh][7] * k1.w;
            #pragma unroll
            for (uint hh = 0u; hh < H_PER_SG; ++hh) {
                const float dot = simd_sum(acc[hh]);
                if (lane == t) {
                    my_s[hh] = t_ok ? (dot * scale) : -INFINITY;
                }
            }
        }

        float alpha_tile[H_PER_SG];
        #pragma unroll
        for (uint hh = 0u; hh < H_PER_SG; ++hh) {
            const float m_block = simd_max(lane < 16u ? my_s[hh] : -INFINITY);
            const float m_old = m_reg[hh];
            const float m_new = max(m_old, m_block);
            const bool is_p = (lane < 16u);
            const bool do_exp = is_p
                ? (my_ok && m_new > -INFINITY)
                : ((lane == 16u) && (m_old != -INFINITY));
            const float exp_arg = is_p ? (my_s[hh] - m_new) : (m_old - m_new);
            const float exp_val = do_exp ? metal::precise::exp(exp_arg) : 0.0f;
            if (is_p) {
                p_sh[sg * H_PER_SG + hh][lane] = exp_val;
            }
            const float alpha = simd_broadcast(exp_val, 16u);
            float l_add = 0.0f;
            #pragma unroll
            for (uint t = 0u; t < 16u; ++t) {
                l_add = l_add + simd_shuffle(exp_val, t);
            }
            m_reg[hh] = m_new;
            l_reg[hh] = l_reg[hh] * alpha + l_add;
            alpha_tile[hh] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint k = 0u; k < K_ITERS; ++k) {
            const uint t = t0 + k * K_STRIDE;
            const int idx = simd_shuffle(my_idx, t);
            float4 val = float4(0.0f);
            if (idx >= 0) {
                const auto vp = v_cache + size_t(idx) * 264u;
                val = nc_dsa_dequant_clut4(
                    nc_dsa_load_u32(vp + d_load), vp[sc_off], kDsaE4m3Lut);
            }
            *(threadgroup float4*)(&kv_sram[t][d_load]) = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint hh = 0u; hh < H_PER_SG; ++hh) {
            const float alpha = alpha_tile[hh];
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                o_reg[hh][i] = o_reg[hh][i] * alpha;
            }
        }
        #pragma unroll
        for (uint t = 0u; t < 16u; ++t) {
            const float4 v0 = *(const threadgroup float4*)(&kv_sram[t][d_base]);
            const float4 v1 = *(const threadgroup float4*)(&kv_sram[t][d_base + 4u]);
            float p_h[H_PER_SG];
            #pragma unroll
            for (uint hh = 0u; hh < H_PER_SG; ++hh) {
                p_h[hh] = p_sh[sg * H_PER_SG + hh][t];
            }
            #pragma unroll
            for (uint hh = 0u; hh < H_PER_SG; ++hh) o_reg[hh][0] = o_reg[hh][0] + p_h[hh] * v0.x;
            #pragma unroll
            for (uint hh = 0u; hh < H_PER_SG; ++hh) o_reg[hh][1] = o_reg[hh][1] + p_h[hh] * v0.y;
            #pragma unroll
            for (uint hh = 0u; hh < H_PER_SG; ++hh) o_reg[hh][2] = o_reg[hh][2] + p_h[hh] * v0.z;
            #pragma unroll
            for (uint hh = 0u; hh < H_PER_SG; ++hh) o_reg[hh][3] = o_reg[hh][3] + p_h[hh] * v0.w;
            #pragma unroll
            for (uint hh = 0u; hh < H_PER_SG; ++hh) o_reg[hh][4] = o_reg[hh][4] + p_h[hh] * v1.x;
            #pragma unroll
            for (uint hh = 0u; hh < H_PER_SG; ++hh) o_reg[hh][5] = o_reg[hh][5] + p_h[hh] * v1.y;
            #pragma unroll
            for (uint hh = 0u; hh < H_PER_SG; ++hh) o_reg[hh][6] = o_reg[hh][6] + p_h[hh] * v1.z;
            #pragma unroll
            for (uint hh = 0u; hh < H_PER_SG; ++hh) o_reg[hh][7] = o_reg[hh][7] + p_h[hh] * v1.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint hh = 0u; hh < H_PER_SG; ++hh) {
        const uint h = sg * H_PER_SG + hh;
        const float inv_l = (l_reg[hh] > 0.0f) ? (1.0f / l_reg[hh]) : 0.0f;
        device bfloat* op = out + (size_t(b) * H_Q + h) * 256u + d_base;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            op[i] = bfloat(o_reg[hh][i] * inv_l);
        }
    }
}

kernel void nc_dsa_batch_mqa_split(
    const device bfloat* q [[buffer(0)]],
    const device int* sel [[buffer(1)]],
    const constant DsaBatchLaneMeta* lanes [[buffer(2)]],
    constant DsaBatchGlobalMeta& gmeta [[buffer(3)]],
    device float* part_m [[buffer(4)]],
    device float* part_l [[buffer(5)]],
    device float* part_o [[buffer(6)]],
    const device uchar* kc0 [[buffer(7)]], const device uchar* kc1 [[buffer(8)]],
    const device uchar* kc2 [[buffer(9)]], const device uchar* kc3 [[buffer(10)]],
    const device uchar* kc4 [[buffer(11)]], const device uchar* kc5 [[buffer(12)]],
    const device uchar* kc6 [[buffer(13)]], const device uchar* kc7 [[buffer(14)]],
    const device uchar* vc0 [[buffer(15)]], const device uchar* vc1 [[buffer(16)]],
    const device uchar* vc2 [[buffer(17)]], const device uchar* vc3 [[buffer(18)]],
    const device uchar* vc4 [[buffer(19)]], const device uchar* vc5 [[buffer(20)]],
    const device uchar* vc6 [[buffer(21)]], const device uchar* vc7 [[buffer(22)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    #pragma clang fp reassociate(off) contract(off)
    const uint sp = tg_pos.x;
    const uint b = tg_pos.y;
    if (b >= gmeta.w) return;
    const DsaBatchLaneMeta lm = lanes[b];
    const uint SPLITS = lm.split_k;
    if (SPLITS <= 1u || sp >= SPLITS) return;

    const device uchar* k_cache = nc_dsa_pick8_ro(b, kc0, kc1, kc2, kc3, kc4, kc5, kc6, kc7);
    const device uchar* v_cache = nc_dsa_pick8_ro(b, vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7);
    const uint K_SEL = lm.top_k_eff;
    const int vis = min(int(lm.vis), int(lm.cap));
    const float scale = gmeta.attn_scale;

    const uint tiles_total = (K_SEL + 15u) / 16u;
    const uint tile_lo = (sp * tiles_total) / SPLITS;
    const uint tile_hi = ((sp + 1u) * tiles_total) / SPLITS;
    const uint k_lo = tile_lo * 16u;
    const uint k_hi = min(tile_hi * 16u, K_SEL);

    constexpr uint H_PER_SG = H_Q / 8u;
    const uint d_base = lane * 8u;

    float q_reg[H_PER_SG][8];
    float o_reg[H_PER_SG][8];
    float m_reg[H_PER_SG];
    float l_reg[H_PER_SG];
    #pragma unroll
    for (uint hh = 0u; hh < H_PER_SG; ++hh) {
        const uint h = sg * H_PER_SG + hh;
        const auto qp = q + (size_t(b) * H_Q + h) * 256u + d_base;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            q_reg[hh][i] = float(qp[i]);
            o_reg[hh][i] = 0.0f;
        }
        m_reg[hh] = -INFINITY;
        l_reg[hh] = 0.0f;
    }

    threadgroup float kv_sram[16][256];
    threadgroup int tg_idx[16];
    threadgroup uchar tg_valid[16];

    const auto row_sel = sel + size_t(b) * gmeta.max_top_k_eff;

    for (uint base = k_lo; base < k_hi; base += 16u) {
        if (tid < 16u) {
            const uint k_slot = base + tid;
            const int idx = (k_slot < k_hi) ? row_sel[k_slot] : -1;
            const bool ok = (idx >= 0) && (idx < vis);
            tg_idx[tid] = ok ? idx : -1;
            tg_valid[tid] = ok ? uchar(1u) : uchar(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool any_valid = false;
        #pragma unroll
        for (uint t = 0u; t < 16u; ++t) {
            any_valid = any_valid || (tg_valid[t] != 0u);
        }
        if (!any_valid) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        for (uint u = tid; u < 16u * 64u; u += 256u) {
            const uint t = u >> 6;
            const uint c4 = u & 63u;
            const uint d = c4 * 4u;
            float4 val = float4(0.0f);
            if (tg_valid[t] != 0u) {
                const auto kp = k_cache + size_t(tg_idx[t]) * 264u;
                val = nc_dsa_dequant_clut4(
                    nc_dsa_load_u32(kp + d), kp[256u + (c4 >> 3)], kDsaE4m3Lut);
            }
            *(threadgroup float4*)(&kv_sram[t][d]) = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float p_tile[H_PER_SG][16];
        float alpha_tile[H_PER_SG];
        #pragma unroll
        for (uint hh = 0u; hh < H_PER_SG; ++hh) {
            float s_tile[16];
            float m_block = -INFINITY;
            #pragma unroll
            for (uint t = 0u; t < 16u; ++t) {
                float acc = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    acc = acc + q_reg[hh][i] * kv_sram[t][d_base + i];
                }
                const float dot = simd_sum(acc);
                const float sc_val = (tg_valid[t] != 0u) ? (dot * scale) : -INFINITY;
                s_tile[t] = sc_val;
                m_block = max(m_block, sc_val);
            }
            const float m_old = m_reg[hh];
            const float m_new = max(m_old, m_block);
            const float alpha = (m_old == -INFINITY) ? 0.0f : metal::precise::exp(m_old - m_new);
            float l_add = 0.0f;
            #pragma unroll
            for (uint t = 0u; t < 16u; ++t) {
                const float p = (tg_valid[t] != 0u && m_new > -INFINITY)
                    ? metal::precise::exp(s_tile[t] - m_new)
                    : 0.0f;
                p_tile[hh][t] = p;
                l_add = l_add + p;
            }
            m_reg[hh] = m_new;
            l_reg[hh] = l_reg[hh] * alpha + l_add;
            alpha_tile[hh] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint u = tid; u < 16u * 64u; u += 256u) {
            const uint t = u >> 6;
            const uint c4 = u & 63u;
            const uint d = c4 * 4u;
            float4 val = float4(0.0f);
            if (tg_valid[t] != 0u) {
                const auto vp = v_cache + size_t(tg_idx[t]) * 264u;
                val = nc_dsa_dequant_clut4(
                    nc_dsa_load_u32(vp + d), vp[256u + (c4 >> 3)], kDsaE4m3Lut);
            }
            *(threadgroup float4*)(&kv_sram[t][d]) = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint hh = 0u; hh < H_PER_SG; ++hh) {
            const float alpha = alpha_tile[hh];
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                o_reg[hh][i] = o_reg[hh][i] * alpha;
            }
            #pragma unroll
            for (uint t = 0u; t < 16u; ++t) {
                const float p = p_tile[hh][t];
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    o_reg[hh][i] = o_reg[hh][i] + p * kv_sram[t][d_base + i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint hh = 0u; hh < H_PER_SG; ++hh) {
        const uint h = sg * H_PER_SG + hh;
        const size_t ml_off = (size_t(lm.split_off) + sp) * H_Q + h;
        if (lane == 0u) {
            part_m[ml_off] = m_reg[hh];
            part_l[ml_off] = l_reg[hh];
        }
        device float* op = part_o + ml_off * 256u + d_base;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            op[i] = o_reg[hh][i];
        }
    }
}

kernel void nc_dsa_batch_mqa_combine(
    const constant DsaBatchLaneMeta* lanes [[buffer(0)]],
    constant DsaBatchGlobalMeta& gmeta [[buffer(1)]],
    const device float* part_m [[buffer(2)]],
    const device float* part_l [[buffer(3)]],
    const device float* part_o [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    #pragma clang fp reassociate(off) contract(off)
    const uint h = tg_pos.x;
    const uint b = tg_pos.y;
    if (b >= gmeta.w || h >= H_Q || tid >= 256u) return;
    const DsaBatchLaneMeta lm = lanes[b];
    const uint SPLITS = lm.split_k;
    if (SPLITS <= 1u) return;

    float m_global = -INFINITY;
    for (uint sp = 0u; sp < SPLITS; ++sp) {
        const size_t ml_off = (size_t(lm.split_off) + sp) * H_Q + h;
        m_global = max(m_global, part_m[ml_off]);
    }

    float l_total = 0.0f;
    float o_total = 0.0f;
    for (uint sp = 0u; sp < SPLITS; ++sp) {
        const size_t ml_off = (size_t(lm.split_off) + sp) * H_Q + h;
        const float ms = part_m[ml_off];
        const float ls = part_l[ml_off];
        if (ls > 0.0f && m_global > -INFINITY) {
            const float w = metal::precise::exp(ms - m_global);
            l_total = l_total + ls * w;
            o_total = o_total + part_o[ml_off * 256u + tid] * w;
        }
    }
    const float inv_l = (l_total > 0.0f) ? (1.0f / l_total) : 0.0f;
    out[(size_t(b) * H_Q + h) * 256u + tid] = bfloat(o_total * inv_l);
}
)metal";
            return src;
        });
    }

    int h_q_;
    int h_idx_;
    int w_;
    int max_top_k_eff_;
    int max_segs_;
    int max_topk_segs_;
    int max_splits_;
    uint32_t total_scores_;
    uint32_t total_hists_;
    uint32_t num_need_topk_;
    uint32_t total_splits_;
    uint32_t donatable_mask_;
    float attn_scale_;
    std::vector<DsaBatchLaneMeta> lanes_;
};

// Single-encoder batched DSA decode for W in 2..16 with heterogeneous cache lengths.
// Updates each DsaKvCache in place when unaliased and keeps transient scratch under 8 MiB.
inline Array vf_nemochonk_dsa_batch_decode_metal(
    const Array& q,
    const Array& k_plane,
    const Array& v_plane,
    const Array& q_idx_fp8,
    const Array& w_idx,
    const Array& k_idx_fp8,
    std::span<DsaKvCache* const> caches,
    std::span<const int> positions,
    std::span<const int> max_contexts,
    std::span<const int> split_ks,
    int top_k = kDefaultTopK,
    float attn_scale = kDefaultAttnScale) {
    const int W = static_cast<int>(caches.size());
    if (W < 2 || W > 16 ||
        static_cast<int>(positions.size()) != W ||
        static_cast<int>(max_contexts.size()) != W ||
        static_cast<int>(split_ks.size()) != W) {
        throw std::invalid_argument("vf_nemochonk_dsa_batch_decode_metal invalid batch arguments");
    }
    if (q.ndim() != 3 || k_plane.ndim() != 2 || v_plane.ndim() != 2 ||
        q_idx_fp8.ndim() != 3 || w_idx.ndim() != 2 || k_idx_fp8.ndim() != 2) {
        throw std::invalid_argument("vf_nemochonk_dsa_batch_decode_metal invalid input ranks");
    }
    const int h_q = q.shape(1);
    const int h_idx = q_idx_fp8.shape(1);
    if ((h_q != 16 && h_q != 32) || (h_idx != 4 && h_idx != 8) ||
        q.shape(0) != W || q.shape(2) != kHeadDim ||
        k_plane.shape(0) != W || k_plane.shape(1) != kKvPlaneBytes ||
        v_plane.shape(0) != W || v_plane.shape(1) != kKvPlaneBytes ||
        q_idx_fp8.shape(0) != W || q_idx_fp8.shape(2) != kIndexerKeyBytes ||
        w_idx.shape(0) != W || w_idx.shape(1) != h_idx ||
        k_idx_fp8.shape(0) != W || k_idx_fp8.shape(1) != kIndexerKeyBytes ||
        top_k <= 0 || top_k > kDefaultTopK) {
        throw std::invalid_argument("vf_nemochonk_dsa_batch_decode_metal invalid shapes");
    }

    Array qc = mx::contiguous(q.dtype() == mx::bfloat16 ? q : mx::astype(q, mx::bfloat16));
    Array kpc = mx::contiguous(k_plane);
    Array vpc = mx::contiguous(v_plane);
    Array qic = mx::contiguous(q_idx_fp8);
    Array wic = mx::contiguous(w_idx.dtype() == mx::float32 ? w_idx : mx::astype(w_idx, mx::float32));
    Array kic = mx::contiguous(k_idx_fp8);

    auto pick_segs = [](int chunk_w_hint, int vis, bool need_topk) -> int {
        if (!need_topk) {
            return std::clamp((vis + 127) / 128, 1, 16);
        }
        int s = 16;
        if (chunk_w_hint >= 4) {
            s = (vis <= 32768) ? 16 : (vis <= 65536 ? 24 : 32);
        } else {
            s = (vis < 8192) ? 16 : (vis < 65536 ? 32 : 64);
        }
        if (vis > s * 8192) {
            s = std::min(128, (vis + 8191) / 8192);
        }
        return std::max(1, s);
    };

    auto est_lane_temp_bytes = [&](int vis, int sp, int n_segs, bool need_topk) -> size_t {
        size_t bytes = static_cast<size_t>(vis) * sizeof(float);
        if (need_topk) {
            bytes += static_cast<size_t>(n_segs) * 2048u * sizeof(uint32_t);
            bytes += static_cast<size_t>(kDsaTopkCapSlots) * 2u * sizeof(uint32_t);
        }
        if (sp > 1) {
            bytes += static_cast<size_t>(sp) * static_cast<size_t>(h_q) * (2u + kHeadDim) * sizeof(float);
        }
        return bytes;
    };

    constexpr size_t kMaxChunkTempBytes = 7500u * 1024u;
    dsa_batch_decode_calls.fetch_add(1u, std::memory_order_relaxed);
    std::vector<Array> out_chunks;
    const auto stream = mx::default_stream(mx::Device::gpu);

    for (int base = 0; base < W;) {
        int end = base;
        size_t chunk_bytes = 0;
        while (end < W && (end - base) < NemoChonkDsaBatchDecodePrimitive::kMaxChunkW) {
            const int vis = positions[static_cast<size_t>(end)] + 1;
            const bool need_topk = (vis > top_k);
            const int sp = std::max(1, split_ks[static_cast<size_t>(end)]);
            const int n_segs = pick_segs(std::min(W - base, 8), vis, need_topk);
            const size_t lb = est_lane_temp_bytes(vis, sp, n_segs, need_topk);
            if (end > base && chunk_bytes + lb > kMaxChunkTempBytes) {
                break;
            }
            chunk_bytes += lb;
            ++end;
        }

        const int cw = end - base;
        std::vector<DsaBatchLaneMeta> lanes(static_cast<size_t>(cw));
        std::vector<Array> inputs;
        inputs.reserve(static_cast<size_t>(6 + 3 * cw));
        if (cw == W) {
            inputs.push_back(qc);
            inputs.push_back(kpc);
            inputs.push_back(vpc);
            inputs.push_back(qic);
            inputs.push_back(wic);
            inputs.push_back(kic);
        } else {
            inputs.push_back(mx::contiguous(mx::slice(qc, {base, 0, 0}, {end, h_q, kHeadDim})));
            inputs.push_back(mx::contiguous(mx::slice(kpc, {base, 0}, {end, kKvPlaneBytes})));
            inputs.push_back(mx::contiguous(mx::slice(vpc, {base, 0}, {end, kKvPlaneBytes})));
            inputs.push_back(mx::contiguous(mx::slice(qic, {base, 0, 0}, {end, h_idx, kIndexerKeyBytes})));
            inputs.push_back(mx::contiguous(mx::slice(wic, {base, 0}, {end, h_idx})));
            inputs.push_back(mx::contiguous(mx::slice(kic, {base, 0}, {end, kIndexerKeyBytes})));
        }

        int max_top_k_eff = 1;
        int max_segs = 1;
        int max_topk_segs = 1;
        int max_splits = 1;
        uint32_t total_scores = 0u;
        uint32_t total_hists = 0u;
        uint32_t num_need_topk = 0u;
        uint32_t total_splits = 0u;
        uint32_t donatable_mask = 0u;

        std::vector<mx::Shape> out_shapes;
        std::vector<mx::Dtype> out_dtypes;
        out_shapes.reserve(static_cast<size_t>(1 + 3 * cw));
        out_dtypes.reserve(static_cast<size_t>(1 + 3 * cw));
        out_shapes.push_back({cw, h_q, kHeadDim});
        out_dtypes.push_back(mx::bfloat16);

        for (int b = 0; b < cw; ++b) {
            auto* cache_ptr = caches[static_cast<size_t>(base + b)];
            if (!cache_ptr) {
                throw std::invalid_argument("vf_nemochonk_dsa_batch_decode_metal null cache pointer");
            }
            const int pos = positions[static_cast<size_t>(base + b)];
            if (pos < 0) {
                throw std::invalid_argument("vf_nemochonk_dsa_batch_decode_metal negative position");
            }
            const int vis = pos + 1;
            const int top_k_eff = std::min(vis, top_k);
            const bool need_topk = (vis > top_k_eff);
            const int sp = std::max(1, split_ks[static_cast<size_t>(base + b)]);
            const int n_segs = pick_segs(cw, vis, need_topk);
            const int seg_span = dsa_topk_seg_span(vis, n_segs);

            cache_ptr->ensure_capacity(vis, max_contexts[static_cast<size_t>(base + b)]);

            bool aliased = false;
            for (int j = 0; j < cw; ++j) {
                if (j != b && caches[static_cast<size_t>(base + j)] == cache_ptr) {
                    aliased = true;
                    break;
                }
            }

            auto& lm = lanes[static_cast<size_t>(b)];
            lm.pos = static_cast<uint32_t>(pos);
            lm.vis = static_cast<uint32_t>(vis);
            lm.cap = static_cast<uint32_t>(cache_ptr->capacity);
            lm.top_k_eff = static_cast<uint32_t>(top_k_eff);
            lm.num_segs = static_cast<uint32_t>(n_segs);
            lm.seg_span = static_cast<uint32_t>(seg_span);
            lm.score_off = total_scores;
            total_scores += static_cast<uint32_t>(vis);
            if (need_topk) {
                lm.hist_off = total_hists;
                lm.plan_off = total_hists;
                lm.cand_slot = num_need_topk;
                total_hists += static_cast<uint32_t>(n_segs);
                ++num_need_topk;
                max_topk_segs = std::max(max_topk_segs, n_segs);
            } else {
                lm.hist_off = 0u;
                lm.plan_off = 0u;
                lm.cand_slot = 0xFFFFFFFFu;
            }
            lm.split_k = static_cast<uint32_t>(sp);
            if (sp > 1) {
                lm.split_off = total_splits;
                total_splits += static_cast<uint32_t>(sp);
                max_splits = std::max(max_splits, sp);
            } else {
                lm.split_off = 0u;
            }
            max_top_k_eff = std::max(max_top_k_eff, top_k_eff);
            max_segs = std::max(max_segs, n_segs);

            auto push_cache = [&](Array& arr, int slot_idx) {
                if (!arr.flags().row_contiguous) {
                    arr = mx::contiguous(arr);
                }
                if (!aliased) {
                    donatable_mask |= (1u << slot_idx);
                }
                out_shapes.push_back(arr.shape());
                out_dtypes.push_back(mx::uint8);
                inputs.push_back(std::move(arr));
            };
            push_cache(cache_ptr->k_cache, 3 * b + 0);
            push_cache(cache_ptr->v_cache, 3 * b + 1);
            push_cache(cache_ptr->idx_k_cache, 3 * b + 2);
        }

        auto outs = Array::make_arrays(
            std::move(out_shapes),
            std::move(out_dtypes),
            std::make_shared<NemoChonkDsaBatchDecodePrimitive>(
                stream, h_q, h_idx, cw, max_top_k_eff, max_segs, max_topk_segs, max_splits,
                total_scores, total_hists, num_need_topk, total_splits,
                donatable_mask, attn_scale, std::move(lanes)),
            std::move(inputs));

        for (int b = 0; b < cw; ++b) {
            auto* cache_ptr = caches[static_cast<size_t>(base + b)];
            cache_ptr->k_cache = std::move(outs[static_cast<size_t>(1 + 3 * b + 0)]);
            cache_ptr->v_cache = std::move(outs[static_cast<size_t>(1 + 3 * b + 1)]);
            cache_ptr->idx_k_cache = std::move(outs[static_cast<size_t>(1 + 3 * b + 2)]);
            cache_ptr->length = positions[static_cast<size_t>(base + b)] + 1;
        }
        out_chunks.push_back(std::move(outs[0]));
        base = end;
    }

    if (out_chunks.size() == 1) {
        return std::move(out_chunks[0]);
    }
    return mx::concatenate(std::move(out_chunks), 0);
}

}  // namespace vf::nemochonk::dsa
