#pragma once

// Bit-exact fused shared-expert gate+up+SwiGLU projection for DeepSeek-V4.1.
//
// Fuses affine quantized w1, w3 and clamped BF16 SwiGLU into one Metal dispatch
// for multi-row exact-lane batches (W >= 2). Streams 4-element BF16 chunks into
// both projections while reusing packed w1/w3 words across TILE_R rows, matching
// MLX qmv_fast + swiglu_clamped_bf16 at 0 ULP.

#include "metal_kernel.hpp"
#include "precision.hpp"
#include "text_weights.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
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
    // Production dispatch starts at W >= 2 for 4-bit and W == 2 or W >= 4 for 8-bit,
    // bypassing W == 1 (stock M=1 qmv_fast wins) and 8-bit W == 3 (unfused affine_gemv wins).
    if (!enabled() || !exact_lanes || use_verify_nax || x.ndim() != 2 || x.shape(0) < 2) {
        return std::nullopt;
    }
    const std::string k1 = sp + ".w1";
    const std::string k3 = sp + ".w3";
    const bool fast_w1 = x.shape(0) <= 4 && weights.has_fast(k1);
    const bool fast_w3 = x.shape(0) <= 4 && weights.has_fast(k3);
    if (fast_w1 || fast_w3 || weights.is_iq4_nl(k1) || weights.is_iq4_nl(k3) ||
        !weights.has(k1 + ".scales") || !weights.has(k3 + ".scales") ||
        !weights.affine(k1) || !weights.affine(k3)) {
        return std::nullopt;
    }
    const auto q1 = weights.quant(k1);
    const auto q3 = weights.quant(k3);
    if (q1.group_size != q3.group_size || q1.bits != q3.bits) {
        return std::nullopt;
    }
    if (q1.bits == 8 && x.shape(0) == 3) {
        return std::nullopt;
    }
    const auto& ctx = precision::current();
    if (ctx.phase == precision::Phase::decode &&
        ctx.has(precision::nax_verify_qmv_bit(q1.group_size))) {
        return std::nullopt;
    }
    return project_w13_swiglu(x,
                              weights.get(k1 + ".weight"), weights.get(k1 + ".scales"), weights.get(k1 + ".biases"),
                              weights.get(k3 + ".weight"), weights.get(k3 + ".scales"), weights.get(k3 + ".biases"),
                              q1.group_size, q1.bits, swiglu_limit);
}

}  // namespace vf::dsv41::shared_ffn
