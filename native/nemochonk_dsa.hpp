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

struct DsaIndexerConfig {
    int num_heads = 4;             // 4 (Nano) or 8 (Flash)
    int head_dim = kIndexerHeadDim;
    int top_k = kDefaultTopK;
    float layernorm_eps = kDefaultLayerNormEps;
    bool fp8_indexer = true;
    bool weights_use_input_norm = false;
};

struct DsaAttnConfig {
    int num_heads = 16;            // 16 (Nano) or 32 (Flash)
    int num_kv_heads = 1;
    int head_dim = kHeadDim;
    float scale = kDefaultAttnScale;
    int split_k = 1;               // 1 for exact single-split, or 8/16 for Flash-Decoding
};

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
        Array new_k = mx::zeros({next_cap, kKvPlaneBytes}, mx::uint8);
        Array new_v = mx::zeros({next_cap, kKvPlaneBytes}, mx::uint8);
        Array new_ik = mx::zeros({next_cap, kIndexerKeyBytes}, mx::uint8);
        if (length > 0) {
            new_k = mx::slice_update(new_k, mx::slice(k_cache, {0, 0}, {length, kKvPlaneBytes}),
                                     {0, 0}, {length, kKvPlaneBytes});
            new_v = mx::slice_update(new_v, mx::slice(v_cache, {0, 0}, {length, kKvPlaneBytes}),
                                     {0, 0}, {length, kKvPlaneBytes});
            new_ik = mx::slice_update(new_ik, mx::slice(idx_k_cache, {0, 0}, {length, kIndexerKeyBytes}),
                                      {0, 0}, {length, kIndexerKeyBytes});
        }
        k_cache = std::move(new_k);
        v_cache = std::move(new_v);
        idx_k_cache = std::move(new_ik);
        capacity = next_cap;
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
)metal";

inline std::string dsa_metal_header() {
    return std::string(vf::dsv41::quant::kQuantMetalHeader) + kDsaMetalHeader;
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

// Optional MXFP8 / BF16 linear projection reusing dsv41::mxfp8_gemv when applicable.
inline Array dsa_linear_bf16_or_mxfp8(
    const Array& x,
    const Array& weight,
    const Array* scales = nullptr) {
    if (scales != nullptr) {
        if (auto fast = vf::dsv41::mxfp8_gemv::project(
                x, weight, *scales, vf::Quant{8, 32}, vf::QuantMode::mxfp8, false)) {
            return *fast;
        }
        return mx::quantized_matmul(x, weight, *scales, std::nullopt, true, 32, 8, "mxfp8");
    }
    Array xc = x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16);
    Array wc = weight.dtype() == mx::bfloat16 ? weight : mx::astype(weight, mx::bfloat16);
    return mx::matmul(xc, mx::transpose(wc));
}

// Lightning Indexer query and key projections (q_input_norm BEFORE wq_b, k_norm, no RoPE).
struct DsaIndexerPrepared {
    Array q_idx_fp8;   // [Q, H_idx, 132] uint8
    Array w_idx;       // [Q, H_idx] FP32
    Array k_idx_fp8;   // [Q, 132] uint8
};

inline DsaIndexerPrepared dsa_indexer_prepare(
    const Array& x,
    const Array& q_input_norm_w,
    const Array& q_input_norm_b,
    const Array& wq_b,
    const Array& wk,
    const Array& k_norm_w,
    const Array& k_norm_b,
    const Array& weights_proj,
    const DsaIndexerConfig& cfg,
    const Array* wq_b_scales = nullptr,
    const Array* wk_scales = nullptr,
    const Array* weights_proj_scales = nullptr) {
    const int q_len = x.shape(0);
    Array x_ln = vf_nemochonk_layernorm_bf16(x, q_input_norm_w, q_input_norm_b, cfg.layernorm_eps);
    Array q_proj = dsa_linear_bf16_or_mxfp8(x_ln, wq_b, wq_b_scales);
    Array q_reshaped = mx::reshape(q_proj, {q_len, cfg.num_heads, cfg.head_dim});
    Array q_fp8 = vf_nemochonk_dsa_pack_128_ue8m0(q_reshaped);

    const Array& w_src = cfg.weights_use_input_norm ? x_ln : x;
    Array w_idx = mx::astype(dsa_linear_bf16_or_mxfp8(w_src, weights_proj, weights_proj_scales), mx::float32);

    Array k_raw = dsa_linear_bf16_or_mxfp8(x, wk, wk_scales);
    Array k_ln = vf_nemochonk_layernorm_bf16(k_raw, k_norm_w, k_norm_b, cfg.layernorm_eps);
    Array k_fp8 = vf_nemochonk_dsa_pack_128_ue8m0(k_ln);
    return {std::move(q_fp8), std::move(w_idx), std::move(k_fp8)};
}

// ReLU FP8 Lightning Indexer tile scorer (32 keys per tile, explicit zero-fill on OOB/masked slots).
// Returns scores [Q, max_vis] FP32.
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

    static const auto single_kernel = vf::metal_kernel(
        "vf_nemochonk_dsa_indexer_score_metal",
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

        const int pq = pos_q[q];
        const int vis = min(pq + 1, int(CAP));
        const uint tile_base = tile * 32u;
        const float score_scale = scale_buf[0];

        // Cooperatively dequantize 32 candidate keys into k_sram[32][128] (16 KiB).
        // Out-of-bounds or masked slots never touch k_cache and explicitly zero-fill k_sram.
        threadgroup float k_sram[32][128];
        for (uint elem = tid; elem < 32u * 128u; elem += 256u) {
            const uint t = elem >> 7;
            const uint d = elem & 127u;
            const int slot = int(tile_base + t);
            float val = 0.0f;
            if (slot >= 0 && slot < vis && slot <= pq && slot < int(MAX_VIS)) {
                const auto kp = k_cache + size_t(slot) * 132u;
                val = nc_dsa_dequant_e4m3_ue8m0(kp[d], kp[128u + (d >> 5)]);
            }
            k_sram[t][d] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load dequantized query heads for this row into registers (4 dims per lane).
        float q_reg[H_IDX][4];
        float w_reg[H_IDX];
        const uint c_base = lane * 4u;
        #pragma unroll
        for (uint h = 0u; h < uint(H_IDX); ++h) {
            const auto qp = q_fp8 + (size_t(q) * uint(H_IDX) + h) * 132u;
            const uchar sc_u8 = qp[128u + (c_base >> 5)];
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                q_reg[h][i] = nc_dsa_dequant_e4m3_ue8m0(qp[c_base + i], sc_u8);
            }
            w_reg[h] = w_idx[size_t(q) * uint(H_IDX) + h];
        }

        // 8 simdgroups score 32 keys in the tile (4 keys per simdgroup).
        for (uint kt = sg; kt < 32u; kt += 8u) {
            const uint s = tile_base + kt;
            if (s >= MAX_VIS) continue;
            const bool valid = (int(s) < vis) && (int(s) <= pq);
            if (!valid) {
                if (lane == 0u) {
                    scores[size_t(q) * MAX_VIS + s] = -INFINITY;
                }
                continue;
            }
            float total = 0.0f;
            #pragma unroll
            for (uint h = 0u; h < uint(H_IDX); ++h) {
                const float p0 = q_reg[h][0] * k_sram[kt][c_base + 0u];
                const float p1 = q_reg[h][1] * k_sram[kt][c_base + 1u];
                const float p2 = q_reg[h][2] * k_sram[kt][c_base + 2u];
                const float p3 = q_reg[h][3] * k_sram[kt][c_base + 3u];
                const float dot = simd_sum(((p0 + p1) + p2) + p3);
                const float relu = (dot > 0.0f) ? dot : 0.0f;
                total = total + w_reg[h] * relu;
            }
            if (lane == 0u) {
                scores[size_t(q) * MAX_VIS + s] = total * score_scale;
            }
        }
        )metal",
        dsa_metal_header());

    // Q-tiled kernel sharing one 32-key k_sram load across up to 16 query rows (2 rows per simdgroup).
    static const auto qtile_kernel = vf::metal_kernel(
        "vf_nemochonk_dsa_indexer_score_qtile16_metal",
        {"q_fp8", "w_idx", "k_cache", "pos_q", "dims", "scale_buf"},
        {"scores"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        constexpr uint BQ = 16u;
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
        const float score_scale = scale_buf[0];

        int group_max_vis = 0;
        for (uint qr = q_base; qr < q_end; ++qr) {
            const int pq_r = pos_q[qr];
            const int vis_r = min(pq_r + 1, int(CAP));
            group_max_vis = max(group_max_vis, vis_r);
        }

        // Cooperatively dequantize 32 candidate keys once for up to 16 query rows.
        // Slots at or past group_max_vis never touch k_cache to preserve NaN tail isolation.
        threadgroup float k_sram[32][128];
        for (uint elem = tid; elem < 32u * 128u; elem += 256u) {
            const uint t = elem >> 7;
            const uint d = elem & 127u;
            const int slot = int(tile_base + t);
            float val = 0.0f;
            if (slot >= 0 && slot < group_max_vis && slot < int(MAX_VIS)) {
                const auto kp = k_cache + size_t(slot) * 132u;
                val = nc_dsa_dequant_e4m3_ue8m0(kp[d], kp[128u + (d >> 5)]);
            }
            k_sram[t][d] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint c_base = lane * 4u;
        const uint k_cnt = (tile_base < MAX_VIS) ? min(32u, MAX_VIS - tile_base) : 0u;
        if (k_cnt == 0u) return;

        // Each of the 8 simdgroups processes up to 2 query rows (q_base + sg and q_base + sg + 8).
        for (uint q_row = q_base + sg; q_row < q_end; q_row += 8u) {
            const int pq = pos_q[q_row];
            const int vis = min(pq + 1, int(CAP));

            float q_reg[H_IDX][4];
            float w_reg[H_IDX];
            #pragma unroll
            for (uint h = 0u; h < uint(H_IDX); ++h) {
                const auto qp = q_fp8 + (size_t(q_row) * uint(H_IDX) + h) * 132u;
                const uchar sc_u8 = qp[128u + (c_base >> 5)];
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    q_reg[h][i] = nc_dsa_dequant_e4m3_ue8m0(qp[c_base + i], sc_u8);
                }
                w_reg[h] = w_idx[size_t(q_row) * uint(H_IDX) + h];
            }

            device float* row_out = scores + size_t(q_row) * MAX_VIS + tile_base;
            for (uint kt = 0u; kt < k_cnt; ++kt) {
                const int s = int(tile_base + kt);
                const bool valid = (s < vis) && (s <= pq);
                if (!valid) {
                    if (lane == 0u) {
                        row_out[kt] = -INFINITY;
                    }
                    continue;
                }
                float total = 0.0f;
                #pragma unroll
                for (uint h = 0u; h < uint(H_IDX); ++h) {
                    const float p0 = q_reg[h][0] * k_sram[kt][c_base + 0u];
                    const float p1 = q_reg[h][1] * k_sram[kt][c_base + 1u];
                    const float p2 = q_reg[h][2] * k_sram[kt][c_base + 2u];
                    const float p3 = q_reg[h][3] * k_sram[kt][c_base + 3u];
                    const float dot = simd_sum(((p0 + p1) + p2) + p3);
                    const float relu = (dot > 0.0f) ? dot : 0.0f;
                    total = total + w_reg[h] * relu;
                }
                if (lane == 0u) {
                    row_out[kt] = total * score_scale;
                }
            }
        }
        )metal",
        dsa_metal_header());

    const int tiles = (max_vis + 31) / 32;
    const std::array<int32_t, 3> dims_host = {q_len, max_vis, idx_k_cache.shape(0)};
    const float score_scale = 1.0f / std::sqrt(static_cast<float>(kIndexerHeadDim * h_idx));
    Array dims(dims_host.data(), {3}, mx::int32);
    Array scale_buf(&score_scale, {1}, mx::float32);
    Array q_in = mx::contiguous(q_idx_fp8);
    Array w_in = mx::contiguous(w_idx.dtype() == mx::float32 ? w_idx : mx::astype(w_idx, mx::float32));
    Array k_in = mx::contiguous(idx_k_cache);
    Array p_in = mx::contiguous(pos_q.dtype() == mx::int32 ? pos_q : mx::astype(pos_q, mx::int32));

    if (!force_single_row && q_len >= 4) {
        const int q_groups = (q_len + 15) / 16;
        return qtile_kernel(
            {q_in, w_in, k_in, p_in, dims, scale_buf},
            {{q_len, max_vis}},
            {mx::float32},
            {tiles * 256, q_groups, 1}, {256, 1, 1},
            {{"H_IDX", h_idx}}, std::nullopt, false, {})[0];
    }

    return single_kernel(
        {q_in, w_in, k_in, p_in, dims, scale_buf},
        {{q_len, max_vis}},
        {mx::float32},
        {tiles * 256, q_len, 1}, {256, 1, 1},
        {{"H_IDX", h_idx}}, std::nullopt, false, {})[0];
}

// Exact FP32 Top-K selector via 4-pass 256-bin radix histogram on order-preserving uint32 keys.
// Ties break deterministically by smallest token slot index. When visible <= top_k, emits
// identity indices 0..visible-1 padded with -1 for [visible..top_k).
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

    static const auto kernel = vf::metal_kernel(
        "vf_nemochonk_dsa_indexer_topk_metal",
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

        // 4-pass 256-bin radix histogram over exact 32-bit descending FP32 order key.
        threadgroup atomic_uint hist[256];
        threadgroup uint sg_totals[8];
        threadgroup uint tg_cutoff_byte;
        threadgroup uint tg_remaining;
        uint prefix_val = 0u;
        uint need = TOPK;

        for (int pass = 0; pass < 4; ++pass) {
            const uint shift = uint(24 - pass * 8);
            const uint prefix_mask = (pass == 0) ? 0u : (~0u << (shift + 8u));
            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint pos = tid; pos < vis; pos += 256u) {
                const uint key = nc_dsa_f32_to_desc_key(row_s[pos]);
                if ((key & prefix_mask) == prefix_val) {
                    const uint bin = (key >> shift) & 255u;
                    atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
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

        // Deterministic scatter in ascending index order using contiguous per-thread spans.
        const uint span = (vis + 255u) / 256u;
        const uint begin = min(tid * span, vis);
        const uint end = min(begin + span, vis);
        uint lt_cnt = 0u;
        uint eq_cnt = 0u;
        for (uint pos = begin; pos < end; ++pos) {
            const uint key = nc_dsa_f32_to_desc_key(row_s[pos]);
            lt_cnt += uint(key < cutoff_key);
            eq_cnt += uint(key == cutoff_key);
        }

        const uint lt_loc = simd_prefix_exclusive_sum(lt_cnt);
        const uint eq_loc = simd_prefix_exclusive_sum(eq_cnt);
        const uint lt_sg = simd_sum(lt_cnt);
        const uint eq_sg = simd_sum(eq_cnt);
        threadgroup uint sg_lt[8];
        threadgroup uint sg_eq[8];
        if (lane == 0u) {
            sg_lt[sg] = lt_sg;
            sg_eq[sg] = eq_sg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint lt_before = lt_loc;
        uint eq_before = eq_loc;
        for (uint s = 0u; s < sg; ++s) {
            lt_before += sg_lt[s];
            eq_before += sg_eq[s];
        }

        uint eq_rank = eq_before;
        uint slot = lt_before + min(take_eq, eq_before);
        for (uint pos = begin; pos < end; ++pos) {
            const float s_val = row_s[pos];
            const uint key = nc_dsa_f32_to_desc_key(s_val);
            if (key < cutoff_key) {
                dst[slot++] = isfinite(s_val) ? int(pos) : -1;
            } else if (key == cutoff_key && eq_rank < take_eq) {
                ++eq_rank;
                dst[slot++] = isfinite(s_val) ? int(pos) : -1;
            }
        }
        )metal",
        dsa_metal_header());

    const std::array<int32_t, 3> dims_host = {q_len, max_vis, top_k};
    Array dims(dims_host.data(), {3}, mx::int32);
    return kernel(
        {mx::contiguous(scores), mx::contiguous(vis_lens), dims},
        {{q_len, top_k}}, {mx::int32},
        {q_len * 256, 1, 1}, {256, 1, 1}, {}, std::nullopt, false, {})[0];
}

// Tile prefill indexer scoring and exact radix Top-K by query_tile rows so transient FP32
// scores never exceed [query_tile, tile_max_vis] (at most 256 MiB at 1M context for tile 64).
// Scoping scores_tile before mx::eval(sel_tile) drops its host reference so MLX recycles
// the transient score buffer immediately after each tile.
inline Array vf_nemochonk_dsa_indexer_score_and_topk_tiled(
    const Array& q_idx_fp8,   // [Q, H_idx, 132] uint8
    const Array& w_idx,       // [Q, H_idx] FP32 or BF16
    const Array& idx_k_cache, // [capacity, 132] uint8
    const Array& pos_q,       // [Q] int32
    const Array& vis_lens,    // [Q] int32
    int pos0,
    int top_k = kDefaultTopK,
    int query_tile = 64,
    bool force_single_row = false) {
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

    if (q_len <= query_tile) {
        Array scores = vf_nemochonk_dsa_indexer_score_metal(
            q_idx_fp8, w_idx, idx_k_cache, pos_q, max_vis, force_single_row);
        return vf_nemochonk_dsa_indexer_topk_metal(scores, vis_lens, top_k_eff);
    }

    std::vector<Array> sel_tiles;
    sel_tiles.reserve(static_cast<size_t>((q_len + query_tile - 1) / query_tile));
    for (int q0 = 0; q0 < q_len; q0 += query_tile) {
        const int q1 = std::min(q0 + query_tile, q_len);
        const int tile_max_vis = pos0 + q1;
        Array q_tile = mx::slice(q_idx_fp8, {q0, 0, 0}, {q1, h_idx, kIndexerKeyBytes});
        Array w_tile = mx::slice(w_idx, {q0, 0}, {q1, h_idx});
        Array pos_tile = mx::slice(pos_q, {q0}, {q1});
        Array vis_tile = mx::slice(vis_lens, {q0}, {q1});
        Array sel_tile(0);
        {
            Array scores_tile = vf_nemochonk_dsa_indexer_score_metal(
                q_tile, w_tile, idx_k_cache, pos_tile, tile_max_vis, force_single_row);
            sel_tile = vf_nemochonk_dsa_indexer_topk_metal(scores_tile, vis_tile, top_k_eff);
        }
        mx::eval(sel_tile);
        sel_tiles.push_back(std::move(sel_tile));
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

        constexpr uint H_PER_SG = uint(H_Q) / 8u;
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

        // Shared KV tile SRAM: 16 keys x 256 dims FP32 = 16 KiB, reused across all H_Q heads.
        threadgroup float kv_sram[16][256];
        threadgroup int tg_idx[16];
        threadgroup uchar tg_valid[16];

        const auto row_sel = sel + size_t(q_row) * K_SEL;

        for (uint base = 0u; base < K_SEL; base += 16u) {
            if (tid < 16u) {
                const uint k_slot = base + tid;
                const int idx = (k_slot < K_SEL) ? row_sel[k_slot] : -1;
                const bool ok = (idx >= 0) && (idx < vis);
                tg_idx[tid] = ok ? idx : -1;
                tg_valid[tid] = ok ? uchar(1u) : uchar(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Early skip if the entire 16-key tile is invalid/padded.
            bool any_valid = false;
            #pragma unroll
            for (uint t = 0u; t < 16u; ++t) {
                any_valid = any_valid || (tg_valid[t] != 0u);
            }
            if (!any_valid) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                continue;
            }

            // 1. Load and dequantize K tile into kv_sram, zero-filling invalid lanes explicitly.
            for (uint elem = tid; elem < 16u * 256u; elem += 256u) {
                const uint t = elem >> 8;
                const uint d = elem & 255u;
                float val = 0.0f;
                if (tg_valid[t] != 0u) {
                    const auto kp = k_cache + size_t(tg_idx[t]) * 264u;
                    val = nc_dsa_dequant_e4m3_ue8m0(kp[d], kp[256u + (d >> 5)]);
                }
                kv_sram[t][d] = val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 2. Compute QK^T and online softmax for all H_PER_SG heads in this simdgroup.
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

            // 3. Load and dequantize V tile into kv_sram, zero-filling invalid lanes explicitly.
            for (uint elem = tid; elem < 16u * 256u; elem += 256u) {
                const uint t = elem >> 8;
                const uint d = elem & 255u;
                float val = 0.0f;
                if (tg_valid[t] != 0u) {
                    const auto vp = v_cache + size_t(tg_idx[t]) * 264u;
                    val = nc_dsa_dequant_e4m3_ue8m0(vp[d], vp[256u + (d >> 5)]);
                }
                kv_sram[t][d] = val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 4. Accumulate PV across all H_PER_SG heads reading kv_sram once.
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
        const std::array<int32_t, 3> dims_host = {q_len, k_sel, cap};
        Array dims(dims_host.data(), {3}, mx::int32);
        return mqa_single({qc, kc, vc, sc, vlc, dims, scale_buf},
                          {{q_len, h_q, kHeadDim}}, {mx::bfloat16},
                          {256, q_len, 1}, {256, 1, 1},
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

            for (uint elem = tid; elem < 16u * 256u; elem += 256u) {
                const uint t = elem >> 8;
                const uint d = elem & 255u;
                float val = 0.0f;
                if (tg_valid[t] != 0u) {
                    const auto kp = k_cache + size_t(tg_idx[t]) * 264u;
                    val = nc_dsa_dequant_e4m3_ue8m0(kp[d], kp[256u + (d >> 5)]);
                }
                kv_sram[t][d] = val;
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

            for (uint elem = tid; elem < 16u * 256u; elem += 256u) {
                const uint t = elem >> 8;
                const uint d = elem & 255u;
                float val = 0.0f;
                if (tg_valid[t] != 0u) {
                    const auto vp = v_cache + size_t(tg_idx[t]) * 264u;
                    val = nc_dsa_dequant_e4m3_ue8m0(vp[d], vp[256u + (d >> 5)]);
                }
                kv_sram[t][d] = val;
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

}  // namespace vf::nemochonk::dsa
