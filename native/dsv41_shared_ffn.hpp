#pragma once

// Bit-exact fused shared-expert gate+up+SwiGLU projection for DeepSeek-V4.1.
//
// Fuse quantized w1, w3 and clamped BF16 SwiGLU in one Metal dispatch.
// Reuse packed weights across TILE_R rows while preserving the stock reduction.

#include "metal_kernel.hpp"
#include "precision.hpp"
#include "text_weights.hpp"
#include "vendor/omlx_row_exact_qmv/source.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <string>

namespace vf::dsv41::shared_ffn {

namespace mx = mlx::core;
using Array = mx::array;

inline thread_local uint64_t calls = 0;

// Set VESPERFORGE_DSV41_SHARED_FFN_FUSED=0 to select the unfused w1 + w3 + SwiGLU control.
inline bool enabled() {
    const char* env = std::getenv("VESPERFORGE_DSV41_SHARED_FFN_FUSED");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

inline bool supported(const Array& x,
                      const Array& w1,
                      const Array& s1,
                      const Array& b1,
                      const Array& w3,
                      const Array& s3,
                      const Array& b3,
                      int group,
                      int bits) {
    if (mx::default_device() != mx::Device::gpu ||
        x.ndim() != 2 || x.shape(0) < 2 || x.dtype() != mx::bfloat16 ||
        (group != 32 && group != 64 && group != 128) ||
        (bits != 4 && bits != 8)) {
        return false;
    }
    if (w1.ndim() != 2 || w1.dtype() != mx::uint32 || w1.shape(0) <= 0 ||
        w3.shape() != w1.shape() || w3.dtype() != mx::uint32 ||
        s1.dtype() != mx::bfloat16 || b1.dtype() != mx::bfloat16 ||
        s3.dtype() != mx::bfloat16 || b3.dtype() != mx::bfloat16 ||
        !w1.flags().row_contiguous || !s1.flags().row_contiguous || !b1.flags().row_contiguous ||
        !w3.flags().row_contiguous || !s3.flags().row_contiguous || !b3.flags().row_contiguous) {
        return false;
    }
    const int k = x.shape(1);
    const int values_per_thread = (bits == 4) ? 16 : 8;
    const int block_size = 32 * values_per_thread;
    const mx::Shape affine{w1.shape(0), k / group};
    return k > 0 && k % block_size == 0 && k % group == 0 && group % values_per_thread == 0 &&
           w1.shape(1) == static_cast<int64_t>(k) * bits / 32 &&
           s1.shape() == affine && b1.shape() == affine &&
           s3.shape() == affine && b3.shape() == affine;
}

namespace detail {

inline constexpr const char* kSharedFfnHeader = R"metal(
using namespace metal;

inline float dsv41_sf_chunk4_b4(uint16_t s, float x0, float x1, float x2, float x3) {
    return (x0 * float(s & 0x000fu) + x1 * float(s & 0x00f0u) +
            x2 * float(s & 0x0f00u) + x3 * float(s & 0xf000u));
}

inline void dsv41_sf_pair_b4(const device bfloat* x,
                             uint32_t w1_0, uint32_t w1_1,
                             uint32_t w3_0, uint32_t w3_1,
                             thread float& out_sum,
                             thread float& out_dot1,
                             thread float& out_dot3) {
    float sum = 0.0f;
    float d1 = 0.0f;
    float d3 = 0.0f;
    {
        const packed_bfloat4 v = *(const device packed_bfloat4*)(x);
        const float x0 = float(v[0]);
        const float x1 = float(v[1]);
        const float x2 = float(v[2]);
        const float x3 = float(v[3]);
        sum += x0 + x1 + x2 + x3;
        const float s1 = x1 * (1.0f / 16.0f);
        const float s2 = x2 * (1.0f / 256.0f);
        const float s3 = x3 * (1.0f / 4096.0f);
        d1 += dsv41_sf_chunk4_b4(uint16_t(w1_0 & 0xffffu), x0, s1, s2, s3);
        d3 += dsv41_sf_chunk4_b4(uint16_t(w3_0 & 0xffffu), x0, s1, s2, s3);
    }
    {
        const packed_bfloat4 v = *(const device packed_bfloat4*)(x + 4);
        const float x0 = float(v[0]);
        const float x1 = float(v[1]);
        const float x2 = float(v[2]);
        const float x3 = float(v[3]);
        sum += x0 + x1 + x2 + x3;
        const float s1 = x1 * (1.0f / 16.0f);
        const float s2 = x2 * (1.0f / 256.0f);
        const float s3 = x3 * (1.0f / 4096.0f);
        d1 += dsv41_sf_chunk4_b4(uint16_t(w1_0 >> 16), x0, s1, s2, s3);
        d3 += dsv41_sf_chunk4_b4(uint16_t(w3_0 >> 16), x0, s1, s2, s3);
    }
    {
        const packed_bfloat4 v = *(const device packed_bfloat4*)(x + 8);
        const float x0 = float(v[0]);
        const float x1 = float(v[1]);
        const float x2 = float(v[2]);
        const float x3 = float(v[3]);
        sum += x0 + x1 + x2 + x3;
        const float s1 = x1 * (1.0f / 16.0f);
        const float s2 = x2 * (1.0f / 256.0f);
        const float s3 = x3 * (1.0f / 4096.0f);
        d1 += dsv41_sf_chunk4_b4(uint16_t(w1_1 & 0xffffu), x0, s1, s2, s3);
        d3 += dsv41_sf_chunk4_b4(uint16_t(w3_1 & 0xffffu), x0, s1, s2, s3);
    }
    {
        const packed_bfloat4 v = *(const device packed_bfloat4*)(x + 12);
        const float x0 = float(v[0]);
        const float x1 = float(v[1]);
        const float x2 = float(v[2]);
        const float x3 = float(v[3]);
        sum += x0 + x1 + x2 + x3;
        const float s1 = x1 * (1.0f / 16.0f);
        const float s2 = x2 * (1.0f / 256.0f);
        const float s3 = x3 * (1.0f / 4096.0f);
        d1 += dsv41_sf_chunk4_b4(uint16_t(w1_1 >> 16), x0, s1, s2, s3);
        d3 += dsv41_sf_chunk4_b4(uint16_t(w3_1 >> 16), x0, s1, s2, s3);
    }
    out_sum = sum;
    out_dot1 = d1;
    out_dot3 = d3;
}

inline void dsv41_sf_pair_b8(const device bfloat* x,
                             uint32_t w1_0, uint32_t w1_1,
                             uint32_t w3_0, uint32_t w3_1,
                             thread float& out_sum,
                             thread float& out_dot1,
                             thread float& out_dot3) {
    float sum = 0.0f;
    float d1 = 0.0f;
    float d3 = 0.0f;
    {
        const packed_bfloat4 v = *(const device packed_bfloat4*)(x);
        const float x0 = float(v[0]);
        const float x1 = float(v[1]);
        const float x2 = float(v[2]);
        const float x3 = float(v[3]);
        sum += x0;
        sum += x1;
        sum += x2;
        sum += x3;
        d1 += x0 * float(w1_0 & 0xffu);
        d1 += x1 * float((w1_0 >> 8) & 0xffu);
        d1 += x2 * float((w1_0 >> 16) & 0xffu);
        d1 += x3 * float(w1_0 >> 24);
        d3 += x0 * float(w3_0 & 0xffu);
        d3 += x1 * float((w3_0 >> 8) & 0xffu);
        d3 += x2 * float((w3_0 >> 16) & 0xffu);
        d3 += x3 * float(w3_0 >> 24);
    }
    {
        const packed_bfloat4 v = *(const device packed_bfloat4*)(x + 4);
        const float x0 = float(v[0]);
        const float x1 = float(v[1]);
        const float x2 = float(v[2]);
        const float x3 = float(v[3]);
        sum += x0;
        sum += x1;
        sum += x2;
        sum += x3;
        d1 += x0 * float(w1_1 & 0xffu);
        d1 += x1 * float((w1_1 >> 8) & 0xffu);
        d1 += x2 * float((w1_1 >> 16) & 0xffu);
        d1 += x3 * float(w1_1 >> 24);
        d3 += x0 * float(w3_1 & 0xffu);
        d3 += x1 * float((w3_1 >> 8) & 0xffu);
        d3 += x2 * float((w3_1 >> 16) & 0xffu);
        d3 += x3 * float(w3_1 >> 24);
    }
    out_sum = sum;
    out_dot1 = d1;
    out_dot3 = d3;
}

inline bfloat dsv41_sf_swiglu_clamped_bf16(float g_sum, float u_sum, float limit) {
    #pragma clang fp reassociate(off) contract(off)
    float a = float(bfloat(g_sum));
    float b = float(bfloat(u_sum));
    if (limit > 0.0f) {
        if (!metal::isnan(a)) a = a < limit ? a : limit;
        if (!metal::isnan(b)) {
            b = b > -limit ? b : -limit;
            b = b < limit ? b : limit;
        }
    }
    const float y = 1.0f / (1.0f + metal::precise::exp(fabs(a)));
    const float sig = a < 0.0f ? y : 1.0f - y;
    return bfloat((a * sig) * b);
}
)metal";

inline constexpr const char* kSharedFfnBody = R"metal(
    #pragma clang fp contract(off)
    const int lid = int(thread_index_in_simdgroup);
    const int n = int(thread_position_in_grid.y);
    if (n >= N_SIZE) return;
    const int first = int(threadgroup_position_in_grid.z) * TILE_R;
    const int active = min(TILE_R, ROWS - first);

    constexpr int VPT = (BITS == 4) ? 16 : 8;
    constexpr int BLOCK_SIZE = 32 * VPT;
    constexpr int ROW_WORDS = (K_SIZE * BITS) / 32;
    constexpr int ROW_GROUPS = K_SIZE / GS;
    constexpr int SCALE_STEP = GS / VPT;

    const device uint32_t* w1p = w1 + size_t(n) * ROW_WORDS + lid * 2;
    const device uint32_t* w3p = w3 + size_t(n) * ROW_WORDS + lid * 2;
    auto s1p = s1 + size_t(n) * ROW_GROUPS + lid / SCALE_STEP;
    auto b1p = b1 + size_t(n) * ROW_GROUPS + lid / SCALE_STEP;
    auto s3p = s3 + size_t(n) * ROW_GROUPS + lid / SCALE_STEP;
    auto b3p = b3 + size_t(n) * ROW_GROUPS + lid / SCALE_STEP;
    const device bfloat* xp = x + size_t(first) * K_SIZE + lid * VPT;

    float acc1[TILE_R];
    float acc3[TILE_R];
    #pragma unroll
    for (int r = 0; r < TILE_R; ++r) {
        acc1[r] = 0.0f;
        acc3[r] = 0.0f;
    }

    for (int k = 0; k < K_SIZE; k += BLOCK_SIZE) {
        const uint32_t w1_0 = w1p[0];
        const uint32_t w1_1 = w1p[1];
        const uint32_t w3_0 = w3p[0];
        const uint32_t w3_1 = w3p[1];
        const float sc1 = float(*s1p);
        const float bs1 = float(*b1p);
        const float sc3 = float(*s3p);
        const float bs3 = float(*b3p);

        #pragma unroll
        for (int r = 0; r < TILE_R; ++r) {
            if (r < active) {
                float sum, d1, d3;
                const device bfloat* xr = xp + size_t(r) * K_SIZE + k;
                if (BITS == 4) {
                    dsv41_sf_pair_b4(xr, w1_0, w1_1, w3_0, w3_1, sum, d1, d3);
                } else {
                    dsv41_sf_pair_b8(xr, w1_0, w1_1, w3_0, w3_1, sum, d1, d3);
                }
                acc1[r] += fma(sc1, d1, sum * bs1);
                acc3[r] += fma(sc3, d3, sum * bs3);
            }
        }
        w1p += 64;
        w3p += 64;
        s1p += BLOCK_SIZE / GS;
        b1p += BLOCK_SIZE / GS;
        s3p += BLOCK_SIZE / GS;
        b3p += BLOCK_SIZE / GS;
    }

    const float lim = limit_arr;
    #pragma unroll
    for (int r = 0; r < TILE_R; ++r) {
        if (r < active) {
            const float g_sum = simd_sum(acc1[r]);
            const float u_sum = simd_sum(acc3[r]);
            if (lid == 0) {
                out[size_t(first + r) * N_SIZE + n] = dsv41_sf_swiglu_clamped_bf16(g_sum, u_sum, lim);
            }
        }
    }
)metal";

inline Array launch(const Array& x,
                    const Array& w1,
                    const Array& s1,
                    const Array& b1,
                    const Array& w3,
                    const Array& s3,
                    const Array& b3,
                    int group,
                    int bits,
                    float swiglu_limit,
                    int max_tile_r) {
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_shared_ffn",
        {"x", "w1", "s1", "b1", "w3", "s3", "b3", "limit_arr"},
        {"out"},
        kSharedFfnBody,
        kSharedFfnHeader,
        true);
    const int rows = x.shape(0);
    const int n = w1.shape(0);
    const int k = x.shape(1);
    const int tile_r = std::min(max_tile_r, rows);
    const int sg = (n >= 4) ? 4 : ((n >= 2) ? 2 : 1);
    const int grid_y = ((n + sg - 1) / sg) * sg;
    const int grid_z = (rows + tile_r - 1) / tile_r;
    return kernel({x, w1, s1, b1, w3, s3, b3, Array(swiglu_limit, mx::float32)},
                  {{rows, n}},
                  {mx::bfloat16},
                  {32, grid_y, grid_z},
                  {32, sg, 1},
                  {{"BITS", bits}, {"GS", group}, {"K_SIZE", k}, {"N_SIZE", n},
                   {"TILE_R", tile_r}, {"ROWS", rows}},
                  std::nullopt, false, {})[0];
}

inline constexpr auto kPackedBody = R"metal(
    #pragma clang fp contract(off)
    const int lane = int(thread_index_in_simdgroup);
    const int n = int(thread_position_in_grid.y);
    const int first = int(threadgroup_position_in_grid.z) * TILE_R;
    constexpr int STRIDE = K_SIZE * BITS / 8;
    auto g = (const device uint8_t*)w1 + n * STRIDE + lane * PACK_BYTES;
    auto u = (const device uint8_t*)w3 + n * STRIDE + lane * PACK_BYTES;
    auto gs = s1 + n * (K_SIZE / GS) + lane / (GS / VPT);
    auto us = s3 + n * (K_SIZE / GS) + lane / (GS / VPT);
#ifndef SHARED_MXFP4
    auto gb = b1 + n * (K_SIZE / GS) + lane / (GS / VPT);
    auto ub = b3 + n * (K_SIZE / GS) + lane / (GS / VPT);
#endif
    float gate[TILE_R] = {};
    float up[TILE_R] = {};
    for (int k = 0; k < K_SIZE; k += 32 * VPT) {
#ifdef SHARED_MXFP4
        float wg[VPT], wu[VPT];
        const auto gw = *(const device packed_uint2*)g;
        const auto uw = *(const device packed_uint2*)u;
        #pragma unroll
        for (int i = 0; i < VPT; ++i) {
            wg[i] = shared_decode_e2m1(gw[i / 8] >> (4 * (i % 8)));
            wu[i] = shared_decode_e2m1(uw[i / 8] >> (4 * (i % 8)));
        }
        const float sg = shared_decode_e8m0(*gs), su = shared_decode_e8m0(*us);
#else
        float wg[W_TERMS], wu[W_TERMS];
        decode_w(g, wg);
        decode_w(u, wu);
        const float sg = *gs, su = *us, bg = *gb, bu = *ub;
#endif
        #pragma unroll
        for (int r = 0; r < TILE_R; ++r) {
            if (first + r < ROWS) {
                auto xr = x + (first + r) * K_SIZE + lane * VPT + k;
#ifdef SHARED_MXFP4
                float dg = 0.0f, du = 0.0f;
                #pragma unroll
                for (int i = 0; i < VPT; i += 4) {
                    const float4 v = float4(*(const device packed_bfloat4*)(xr + i));
                    dg += shared_dot4(v, wg + i);
                    du += shared_dot4(v, wu + i);
                }
                gate[r] += sg * dg;
                up[r] += su * du;
#else
                float values[VPT];
                const float sum = load_vector(xr, values);
                gate[r] += fma(sg, wdot(wg, values), sum * bg);
                up[r] += fma(su, wdot(wu, values), sum * bu);
#endif
            }
        }
        g += 32 * PACK_BYTES;
        u += 32 * PACK_BYTES;
        gs += 32 * VPT / GS;
        us += 32 * VPT / GS;
#ifndef SHARED_MXFP4
        gb += 32 * VPT / GS;
        ub += 32 * VPT / GS;
#endif
    }

    #pragma unroll
    for (int r = 0; r < TILE_R; ++r) {
        if (first + r < ROWS) {
            const float g_sum = simd_sum(gate[r]);
            const float u_sum = simd_sum(up[r]);
            if (lane == 0) {
                out[(first + r) * N_SIZE + n] = dsv41_sf_swiglu_clamped_bf16(g_sum, u_sum, limit_arr[0]);
            }
        }
    }
)metal";

inline constexpr auto kMxfp4Header = R"metal(
#define SHARED_MXFP4
constant constexpr int BITS = 4, GS = 32, VPT = 16, PACK_BYTES = 8;

inline float shared_decode_e2m1(uint bits) {
    const half magnitude = as_type<half>(ushort((bits & 7u) << 9)) * 16384.0h;
    return float((bits & 8u) ? -magnitude : magnitude);
}

inline float shared_decode_e8m0(uint bits) {
    return as_type<float>(bits == 0u ? 0x400000u : bits == 255u ? 0x7fc00000u : bits << 23);
}

inline float shared_dot4(float4 x, const thread float* w) {
    #pragma clang fp contract(off)
    return x[0] * w[0] + x[1] * w[1] + x[2] * w[2] + x[3] * w[3];
}
)metal";

template<int Bits>
inline Array launch_packed(const Array& x, const Array& w1, const Array& s1,
                           const std::optional<Array>& b1, const Array& w3, const Array& s3,
                           const std::optional<Array>& b3, float limit) {
    static const auto kernel = [] {
        std::string header = kSharedFfnHeader;
        if constexpr (Bits == 4) {
            header += kMxfp4Header;
            return vf::metal_kernel("vf_dsv41_shared_ffn_mxfp4",
                {"x", "w1", "s1", "w3", "s3", "limit_arr"}, {"out"}, kPackedBody, header, true);
        } else {
            header += std::string("#define ROW_EXACT_UNROLL\n") + omlx_row_exact_qmv::header;
            header += "constant constexpr int VPT = VALUES_PER_THREAD;\n"
                      "constant constexpr int PACK_BYTES = PACKS_PER_THREAD * BYTES_PER_PACK;\n";
            header.replace(header.find("__BITS__"), 8, std::to_string(Bits));
            header.replace(header.find("__GS__"), 6, "64");
            header.replace(header.find("__FAST__"), 8, "1");
            return vf::metal_kernel("vf_dsv41_shared_ffn_b" + std::to_string(Bits),
                {"x", "w1", "s1", "b1", "w3", "s3", "b3", "limit_arr"}, {"out"},
                kPackedBody, header, true);
        }
    }();
    std::vector<Array> in{x, w1, s1};
    if constexpr (Bits != 4) in.push_back(*b1);
    in.push_back(w3);
    in.push_back(s3);
    if constexpr (Bits != 4) in.push_back(*b3);
    // Keep every input in a device buffer, including the runtime clamp limit.
    in.push_back(Array({limit, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}));
    const int n = w1.shape(0), rows = x.shape(0);
    const int tile = std::min(4, rows);
    return kernel(in, {{rows, n}}, {mx::bfloat16}, {32, n, (rows + tile - 1) / tile}, {32, 4, 1},
                  {{"K_SIZE", x.shape(1)}, {"N_SIZE", n}, {"TILE_R", tile}, {"ROWS", rows}},
                  std::nullopt, false, {})[0];
}

inline constexpr auto kPackedProjection = R"metal(
template<int Active, int K_SIZE, typename Scale>
inline void shared_packed_project(const device bfloat* x,
    const device uint* w1, const device Scale* s1,
#ifndef SHARED_MXFP4
    const device bfloat* b1,
#endif
    const device uint* w3, const device Scale* s3,
#ifndef SHARED_MXFP4
    const device bfloat* b3,
#endif
    device bfloat* out, int first, int n, int n_size, int lane, float limit) {
    #pragma clang fp contract(off)
    constexpr int STRIDE = K_SIZE * BITS / 8;
    auto g = (const device uint8_t*)w1 + n * STRIDE + lane * PACK_BYTES;
    auto u = (const device uint8_t*)w3 + n * STRIDE + lane * PACK_BYTES;
    auto gs = s1 + n * (K_SIZE / GS) + lane / (GS / VPT);
    auto us = s3 + n * (K_SIZE / GS) + lane / (GS / VPT);
#ifndef SHARED_MXFP4
    auto gb = b1 + n * (K_SIZE / GS) + lane / (GS / VPT);
    auto ub = b3 + n * (K_SIZE / GS) + lane / (GS / VPT);
#endif
    float gate[Active] = {};
    float up[Active] = {};
    for (int k = 0; k < K_SIZE; k += 32 * VPT) {
#ifdef SHARED_MXFP4
        float wg[VPT], wu[VPT];
        const auto gw = *(const device packed_uint2*)g;
        const auto uw = *(const device packed_uint2*)u;
        #pragma unroll
        for (int i = 0; i < VPT; ++i) {
            wg[i] = shared_decode_e2m1(gw[i / 8] >> (4 * (i % 8)));
            wu[i] = shared_decode_e2m1(uw[i / 8] >> (4 * (i % 8)));
        }
        const float sg = shared_decode_e8m0(*gs), su = shared_decode_e8m0(*us);
#else
        float wg[W_TERMS], wu[W_TERMS];
        decode_w(g, wg);
        decode_w(u, wu);
        const float sg = *gs, su = *us, bg = *gb, bu = *ub;
#endif
        #pragma unroll
        for (int r = 0; r < Active; ++r) {
            auto xr = x + (first + r) * K_SIZE + lane * VPT + k;
#ifdef SHARED_MXFP4
            float dg = 0.0f, du = 0.0f;
            #pragma unroll
            for (int i = 0; i < VPT; i += 4) {
                const float4 v = float4(*(const device packed_bfloat4*)(xr + i));
                dg += shared_dot4(v, wg + i);
                du += shared_dot4(v, wu + i);
            }
            gate[r] += sg * dg;
            up[r] += su * du;
#else
            float values[VPT];
            const float sum = load_vector(xr, values);
            gate[r] += fma(sg, wdot(wg, values), sum * bg);
            up[r] += fma(su, wdot(wu, values), sum * bu);
#endif
        }
        g += 32 * PACK_BYTES;
        u += 32 * PACK_BYTES;
        gs += 32 * VPT / GS;
        us += 32 * VPT / GS;
#ifndef SHARED_MXFP4
        gb += 32 * VPT / GS;
        ub += 32 * VPT / GS;
#endif
    }

    #pragma unroll
    for (int r = 0; r < Active; ++r) {
        const float g_sum = simd_sum(gate[r]);
        const float u_sum = simd_sum(up[r]);
        if (lane == 0) {
            out[(first + r) * n_size + n] = dsv41_sf_swiglu_clamped_bf16(g_sum, u_sum, limit);
        }
    }
}
)metal";

inline constexpr auto kPackedWideBody = R"metal(
    const int lane = int(thread_index_in_simdgroup);
    const int n = int(thread_position_in_grid.y);
    const int first = int(threadgroup_position_in_grid.z) * TILE_R;
#ifdef SHARED_MXFP4
#define PROJECT(R) shared_packed_project<R, K_SIZE>(x, w1, s1, w3, s3, out, first, n, N_SIZE, lane, limit_arr[0])
#else
#define PROJECT(R) shared_packed_project<R, K_SIZE>(x, w1, s1, b1, w3, s3, b3, out, first, n, N_SIZE, lane, limit_arr[0])
#endif
    if constexpr (TILE_R < 4) {
        PROJECT(TILE_R);
    } else {
        const int valid = min(4, int(limit_arr[1]) - first);
        if (valid == 4) {
            PROJECT(4);
        } else if (valid == 3) {
            PROJECT(3);
        } else if (valid == 2) {
            PROJECT(2);
        } else {
            PROJECT(1);
        }
    }
#undef PROJECT
)metal";

template<int Bits, int Group = (Bits == 4 ? 32 : 64)>
inline Array launch_packed_wide(const Array& x, const Array& w1, const Array& s1,
                           const std::optional<Array>& b1, const Array& w3, const Array& s3,
                           const std::optional<Array>& b3, float limit) {
    static const auto kernel = [] {
        std::string header = kSharedFfnHeader;
        if constexpr (Bits == 4) {
            header += kMxfp4Header;
            header += kPackedProjection;
            return vf::metal_kernel("vf_dsv41_shared_ffn_mxfp4_wide",
                {"x", "w1", "s1", "w3", "s3", "limit_arr"}, {"out"}, kPackedWideBody, header, true);
        } else {
            header += std::string("#define ROW_EXACT_UNROLL\n") + omlx_row_exact_qmv::header;
            header += "constant constexpr int VPT = VALUES_PER_THREAD;\n"
                      "constant constexpr int PACK_BYTES = PACKS_PER_THREAD * BYTES_PER_PACK;\n";
            header.replace(header.find("__BITS__"), 8, std::to_string(Bits));
            header.replace(header.find("__GS__"), 6, std::to_string(Group));
            header.replace(header.find("__FAST__"), 8, "1");
            header += kPackedProjection;
            return vf::metal_kernel("vf_dsv41_shared_ffn_b" + std::to_string(Bits) + "_g" + std::to_string(Group) + "_wide",
                {"x", "w1", "s1", "b1", "w3", "s3", "b3", "limit_arr"}, {"out"},
                kPackedWideBody, header, true);
        }
    }();
    std::vector<Array> in{x, w1, s1};
    if constexpr (Bits != 4) in.push_back(*b1);
    in.push_back(w3);
    in.push_back(s3);
    if constexpr (Bits != 4) in.push_back(*b3);
    // Keep every input in a device buffer, including the runtime clamp limit.
    const int n = w1.shape(0), rows = x.shape(0);
    in.push_back(Array({limit, static_cast<float>(rows), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}));
    constexpr int tile = 4;
    return kernel(in, {{rows, n}}, {mx::bfloat16}, {32, n, (rows + tile - 1) / tile}, {32, 4, 1},
                  {{"K_SIZE", x.shape(1)}, {"N_SIZE", n}, {"TILE_R", tile}},
                  std::nullopt, false, {})[0];
}

constexpr uint64_t row_mask(std::initializer_list<int> widths) {
    uint64_t mask = 0;
    for (int width : widths) {
        mask |= uint64_t{1} << (width - 1);
    }
    return mask;
}

constexpr uint64_t row_range(int first, int last) {
    return (~uint64_t{0} << (first - 1)) & (~uint64_t{0} >> (64 - last));
}

inline bool packed_width_supported(bool mxfp4, int group, int bits, int rows) {
    // Large batches reuse the dynamic tile for formats measured against stock.
    if (rows > 64) {
        if (rows > 256) return false;
        if (bits == 5 && group == 32) return true;
        if (bits == 5 && group == 64) return true;
        if (bits == 5 && group == 128) return true;
        if (bits == 3 && group == 32 && rows >= 129) return true;
        if (bits == 3 && group == 64) return true;
        if (bits == 3 && group == 128) return true;
        if (bits == 6 && group == 32 && rows <= 128) return true;
        if (bits == 6 && group == 32 && rows >= 129) return true;
        if (bits == 6 && group == 64) return true;
        if (bits == 6 && group == 128) return true;
        return mxfp4 || (bits == 2 && (group == 32 || group == 64 || group == 128)) ||
            (bits == 3 && group == 32 && rows <= 128);
    }
    if (rows < 1) {
        return false;
    }
    const auto width = uint64_t{1} << (rows - 1);
    if (mxfp4) {
        constexpr uint64_t widths = row_mask({2, 3}) | row_range(4, 64);
        return width & widths;
    }
    if (bits < 2 || bits > 6) {
        return false;
    }
    constexpr uint64_t grouped_widths[][5] = {
        {
            row_range(4, 64) & ~row_mask({37, 38, 40, 43, 44, 47, 58, 63}),
            row_range(4, 64) & ~row_mask({34, 37}),
            0,
            row_range(4, 64) & ~row_mask({47, 48, 49, 59}),
            row_range(4, 64) & ~row_mask({33, 54}),
        },
        {
            row_mask({3}) | (row_range(4, 64) & ~row_mask({44, 46, 57, 58, 63})),
            row_mask({1, 2, 3}) | (row_range(4, 64) & ~row_mask({45, 63})),
            0,
            row_mask({2, 3}) | (row_range(4, 64) & ~row_mask({34})),
            row_mask({2, 3}) | row_range(4, 64),
        },
        {
            row_range(4, 63) & ~row_mask({38, 39, 40, 46, 50, 53, 54, 58, 61}),
            row_range(4, 64) & ~row_mask({52, 56, 59, 62, 63}),
            0,
            row_range(4, 64) & ~row_mask({27, 44, 49, 62}),
            row_range(5, 64),
        },
    };
    switch (group) {
        case 32: return width & grouped_widths[0][bits - 2];
        case 64: return width & grouped_widths[1][bits - 2];
        case 128: return width & grouped_widths[2][bits - 2];
    }
    return false;
}

}  // namespace detail

inline std::optional<Array> project_w13_swiglu(const Array& x,
                                               const Array& w1,
                                               const Array& s1,
                                               const Array& b1,
                                               const Array& w3,
                                               const Array& s3,
                                               const Array& b3,
                                               int group,
                                               int bits,
                                               float swiglu_limit) {
    if (!enabled() || !supported(x, w1, s1, b1, w3, s3, b3, group, bits)) {
        return std::nullopt;
    }
    const Array x_c = x.flags().row_contiguous ? x : mx::contiguous(x);
    ++calls;
    const int max_tile_r = (bits == 8) ? 8 : 4;
    return detail::launch(x_c, w1, s1, b1, w3, s3, b3, group, bits, swiglu_limit, max_tile_r);
}

inline std::optional<Array> project_shared_w13_swiglu(const Weights& weights,
                                                      const Array& x,
                                                      const std::string& sp,
                                                      float swiglu_limit,
                                                      bool exact_lanes,
                                                      bool use_verify_nax) {
    // Affine dispatch starts at W >= 2 for 4-bit and W == 2 or W >= 4 for 8-bit,
    // bypassing W == 1 (stock M=1 qmv_fast wins) and 8-bit W == 3 (unfused affine_gemv wins).
    if (!enabled() || !exact_lanes || use_verify_nax || x.ndim() != 2 || x.shape(0) < 1) {
        return std::nullopt;
    }
    const std::string k1 = sp + ".w1";
    const std::string k3 = sp + ".w3";
    const bool fast_w1 = x.shape(0) <= 4 && weights.has_fast(k1);
    const bool fast_w3 = x.shape(0) <= 4 && weights.has_fast(k3);
    if (fast_w1 || fast_w3 || weights.is_iq4_nl(k1) || weights.is_iq4_nl(k3) ||
        !weights.has(k1 + ".scales") || !weights.has(k3 + ".scales")) {
        return std::nullopt;
    }
    const auto q1 = weights.quant(k1);
    const auto q3 = weights.quant(k3);
    if (q1.group_size != q3.group_size || q1.bits != q3.bits) {
        return std::nullopt;
    }
    const auto mode = weights.mode(k1);
    if (mode != weights.mode(k3)) {
        return std::nullopt;
    }
    const auto& ctx = precision::current();
    if (ctx.phase == precision::Phase::decode &&
        ctx.has(precision::c_verify_nax_qmv) && nax_verify_qmv::supported_group(q1.group_size)) {
        return std::nullopt;
    }
    const int rows = x.shape(0);
    if (mode == QuantMode::affine && (q1.bits == 4 || q1.bits == 8)) {
        if (rows < 2 || (q1.bits == 8 && rows == 3)) {
            return std::nullopt;
        }
        return project_w13_swiglu(x,
                                  weights.get(k1 + ".weight"), weights.get(k1 + ".scales"), weights.get(k1 + ".biases"),
                                  weights.get(k3 + ".weight"), weights.get(k3 + ".scales"), weights.get(k3 + ".biases"),
                                  q1.group_size, q1.bits, swiglu_limit);
    }

    // MXFP4 uses fp_qmv_fast's 16 values per lane when K is a multiple of 512.
    const bool mxfp4 = mode == QuantMode::mxfp4 && q1.bits == 4 && q1.group_size == 32;
    if ((!mxfp4 && mode != QuantMode::affine) ||
        mx::default_device() != mx::Device::gpu || x.dtype() != mx::bfloat16 ||
        x.shape(1) != 5120 || x.shape(1) % 512 != 0 ||
        weights.trellis_linear(k1) || weights.trellis_linear(k3) ||
        weights.global_scale(k1) || weights.global_scale(k3)) {
        return std::nullopt;
    }

    if (!detail::packed_width_supported(mxfp4, q1.group_size, q1.bits, rows)) {
        return std::nullopt;
    }

    constexpr int n = 2304;
    const mx::Shape weight_shape{n, x.shape(1) * q1.bits / 32};
    const mx::Shape scale_shape{n, x.shape(1) / q1.group_size};
    const auto layout = [&](const std::string& key) {
        if (!weights.has(key + ".weight") || (!mxfp4 && !weights.has(key + ".biases"))) {
            return false;
        }
        const auto matches = [](const Array& input, const mx::Shape& shape, mx::Dtype dtype) {
            return input.shape() == shape && input.dtype() == dtype && input.flags().row_contiguous;
        };
        return matches(weights.get(key + ".weight"), weight_shape, mx::uint32) &&
            matches(weights.get(key + ".scales"), scale_shape, mxfp4 ? mx::uint8 : mx::bfloat16) &&
            (mxfp4 || matches(weights.get(key + ".biases"), scale_shape, mx::bfloat16));
    };
    if (!layout(k1) || !layout(k3)) {
        return std::nullopt;
    }
    const auto& w1 = weights.get(k1 + ".weight");
    const auto& s1 = weights.get(k1 + ".scales");
    const auto& w3 = weights.get(k3 + ".weight");
    const auto& s3 = weights.get(k3 + ".scales");
    const auto b1 = weights.biases(k1);
    const auto b3 = weights.biases(k3);
    ++calls;
    if (mxfp4) {
        if (rows < 4) {
            return detail::launch_packed<4>(x, w1, s1, b1, w3, s3, b3, swiglu_limit);
        }
        return detail::launch_packed_wide<4, 32>(x, w1, s1, b1, w3, s3, b3, swiglu_limit);
    }
    const auto launch = [&]<int Bits>() -> Array {
        if (rows < 4) {
            return detail::launch_packed<Bits>(x, w1, s1, b1, w3, s3, b3, swiglu_limit);
        }
        if (q1.group_size == 32) {
            return detail::launch_packed_wide<Bits, 32>(x, w1, s1, b1, w3, s3, b3, swiglu_limit);
        }
        if (q1.group_size == 128) {
            return detail::launch_packed_wide<Bits, 128>(x, w1, s1, b1, w3, s3, b3, swiglu_limit);
        }
        return detail::launch_packed_wide<Bits, 64>(x, w1, s1, b1, w3, s3, b3, swiglu_limit);
    };
    switch (q1.bits) {
        case 2: return launch.template operator()<2>();
        case 3: return launch.template operator()<3>();
        case 5: return launch.template operator()<5>();
        case 6: return launch.template operator()<6>();
    }
    return std::nullopt;
}

}  // namespace vf::dsv41::shared_ffn
