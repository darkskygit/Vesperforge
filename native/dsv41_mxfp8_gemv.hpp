#pragma once

// Row-exact MXFP8 (8-bit E4M3 weights, 32-element E8M0 block scales) GEMV for
// DeepSeek-V4.1 decode.
//
// Preserves the exact M=1 stock reduction order of 8 E4M3 values per SIMD lane
// per 256-element K step: FP32 8-element local dot product, multiply by the
// group-32 E8M0 scale, accumulate across K, simd_sum, and round to BF16.
// Loads each weight row once across W active lanes (1 <= W <= 16) and tiles
// 17 <= W <= 128 in 16-lane blocks with cooperative shared activation loads,
// vectorized 64-bit weight loads, and 4-wide FP16 E4M3 unpacking.

#include "metal_kernel.hpp"
#include "text_weights.hpp"

#include <mlx/mlx.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>

namespace vf::dsv41::mxfp8_gemv {

namespace mx = mlx::core;
using Array = mx::array;

inline thread_local uint64_t calls = 0;

// Set VESPERFORGE_DSV41_MXFP8_GEMV=0 to fall back to stock MLX quantized_matmul.
inline bool enabled() {
    const char* env = std::getenv("VESPERFORGE_DSV41_MXFP8_GEMV");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

// Keep the stock single-row route and only extend the narrow indexer projections
// at measured widths.
inline bool shape_qualified(int lanes, int k, int n) {
    if (lanes < 2 || n < 32 || (k % 256) != 0) return false;
    if (n >= 512) return lanes <= 128 && k >= 1024;
    if (k < 512) return false;
    if (lanes <= 8) return true;
    if (k == 512 && n == 128) {
        return lanes == 10 || (lanes >= 21 && lanes <= 24) || lanes == 35 || lanes == 37 ||
               lanes == 42 || lanes == 44 || lanes == 45 || lanes == 49 || (lanes >= 51 && lanes <= 55);
    }
    return k == 5120 && n == 32 && lanes == 10;
}

inline bool supports(const Array& x, const Array& w, const Array& scales,
                     Quant params, QuantMode mode, bool check_shape_gate = true) {
    if (!enabled() || mx::default_device() != mx::Device::gpu) {
        return false;
    }
    if (mode != QuantMode::mxfp8 || params.bits != 8 || params.group_size != 32) {
        return false;
    }
    if (x.ndim() != 2 || w.ndim() != 2 || scales.ndim() != 2 ||
        x.dtype() != mx::bfloat16 || w.dtype() != mx::uint32 || scales.dtype() != mx::uint8 ||
        !w.flags().row_contiguous || !scales.flags().row_contiguous) {
        return false;
    }
    const int lanes = x.shape(0);
    const int k = x.shape(1);
    const int n = w.shape(0);
    if (lanes < 1 || lanes > 128 || n <= 0 || k <= 0 || (k % 256) != 0) {
        return false;
    }
    if (w.shape(1) != k / 4 || scales.shape(0) != n || scales.shape(1) != k / 32) {
        return false;
    }
    return !check_shape_gate || shape_qualified(lanes, k, n);
}

inline Array launch(const Array& x, const Array& w, const Array& scales, int sg, int rps) {
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_mxfp8_gemv",
        {"x", "w", "sc"},
        {"y"},
        R"metal(
        const int sg = int(simdgroup_index_in_threadgroup);
        const int lid = int(thread_index_in_simdgroup);
        const int base_row = int(threadgroup_position_in_grid.y) * (SG * RPS) + sg * RPS;
        threadgroup bfloat4 x_tg[(RPS == 1 && W_LANES > 4 && SG >= 2) ? SG : 1]
                                [(RPS == 1 && W_LANES > 4 && SG >= 2) ? 64 : 1];

        const int k_u2 = K_IN / 8;
        const int k_g = K_IN / 32;
        const int k4 = K_IN / 4;
        const device packed_bfloat4* x4 = (const device packed_bfloat4*)x + lid * 2;

        float res[RPS][W_LANES];
        #pragma unroll
        for (int r = 0; r < RPS; ++r) {
            #pragma unroll
            for (int l = 0; l < W_LANES; ++l) {
                res[r][l] = 0.0f;
            }
        }

        const int valid_rows = max(0, min(RPS, N_OUT - base_row));
        if (RPS == 1 && W_LANES > 4 && SG >= 2) {
            const int safe_row = min(base_row, N_OUT - 1);
            const device packed_uint2* w2 = (const device packed_uint2*)w + size_t(safe_row) * k_u2 + lid;
            const device uint8_t* scs = sc + size_t(safe_row) * k_g + (lid >> 2);
            for (int k = 0; k < K_IN; k += 256) {
                const uint2 words = uint2(w2[0]);
                const float s = decode_e8m0_f(scs[0]);
                const float4 wa = decode_e4m3x4_f(words.x);
                const float4 wb = decode_e4m3x4_f(words.y);
                #pragma unroll
                for (int lb = 0; lb < W_LANES; lb += SG) {
                    const int load_l = lb + sg;
                    if (load_l < W_LANES) {
                        const device packed_bfloat4* xl = x4 + size_t(load_l) * k4;
                        x_tg[sg][lid * 2] = bfloat4(xl[0]);
                        x_tg[sg][lid * 2 + 1] = bfloat4(xl[1]);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma unroll
                    for (int dl = 0; dl < SG; ++dl) {
                        if (lb + dl < W_LANES) {
                            const float4 xa = float4(x_tg[dl][lid * 2]);
                            const float4 xb = float4(x_tg[dl][lid * 2 + 1]);
                            float acc = 0.0f;
                            acc += xa.x * wa.x;
                            acc += xa.y * wa.y;
                            acc += xa.z * wa.z;
                            acc += xa.w * wa.w;
                            acc += xb.x * wb.x;
                            acc += xb.y * wb.y;
                            acc += xb.z * wb.z;
                            acc += xb.w * wb.w;
                            res[0][lb + dl] += s * acc;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                w2 += 32;
                scs += 8;
                x4 += 64;
            }
        } else if (base_row >= N_OUT) {
            return;
        } else if (valid_rows == RPS) {
            const device packed_uint2* w2 = (const device packed_uint2*)w + size_t(base_row) * k_u2 + lid;
            const device uint8_t* scs = sc + size_t(base_row) * k_g + (lid >> 2);
            for (int k = 0; k < K_IN; k += 256) {
                float4 xa[W_LANES];
                float4 xb[W_LANES];
                #pragma unroll
                for (int l = 0; l < W_LANES; ++l) {
                    const device packed_bfloat4* xl = x4 + size_t(l) * k4;
                    xa[l] = float4(xl[0]);
                    xb[l] = float4(xl[1]);
                }
                #pragma unroll
                for (int r = 0; r < RPS; ++r) {
                    const uint2 words = uint2(w2[size_t(r) * k_u2]);
                    const float s = decode_e8m0_f(scs[size_t(r) * k_g]);
                    const float4 wa = decode_e4m3x4_f(words.x);
                    const float4 wb = decode_e4m3x4_f(words.y);
                    #pragma unroll
                    for (int l = 0; l < W_LANES; ++l) {
                        float acc = 0.0f;
                        acc += xa[l].x * wa.x;
                        acc += xa[l].y * wa.y;
                        acc += xa[l].z * wa.z;
                        acc += xa[l].w * wa.w;
                        acc += xb[l].x * wb.x;
                        acc += xb[l].y * wb.y;
                        acc += xb[l].z * wb.z;
                        acc += xb[l].w * wb.w;
                        res[r][l] += s * acc;
                    }
                }
                w2 += 32;
                scs += 8;
                x4 += 64;
            }
        } else {
            const device packed_uint2* w2 = (const device packed_uint2*)w + size_t(base_row) * k_u2 + lid;
            const device uint8_t* scs = sc + size_t(base_row) * k_g + (lid >> 2);
            for (int k = 0; k < K_IN; k += 256) {
                float4 xa[W_LANES];
                float4 xb[W_LANES];
                #pragma unroll
                for (int l = 0; l < W_LANES; ++l) {
                    const device packed_bfloat4* xl = x4 + size_t(l) * k4;
                    xa[l] = float4(xl[0]);
                    xb[l] = float4(xl[1]);
                }
                for (int r = 0; r < valid_rows; ++r) {
                    const uint2 words = uint2(w2[size_t(r) * k_u2]);
                    const float s = decode_e8m0_f(scs[size_t(r) * k_g]);
                    const float4 wa = decode_e4m3x4_f(words.x);
                    const float4 wb = decode_e4m3x4_f(words.y);
                    #pragma unroll
                    for (int l = 0; l < W_LANES; ++l) {
                        float acc = 0.0f;
                        acc += xa[l].x * wa.x;
                        acc += xa[l].y * wa.y;
                        acc += xa[l].z * wa.z;
                        acc += xa[l].w * wa.w;
                        acc += xb[l].x * wb.x;
                        acc += xb[l].y * wb.y;
                        acc += xb[l].z * wb.z;
                        acc += xb[l].w * wb.w;
                        res[r][l] += s * acc;
                    }
                }
                w2 += 32;
                scs += 8;
                x4 += 64;
            }
        }

        #pragma unroll
        for (int r = 0; r < RPS; ++r) {
            #pragma unroll
            for (int l = 0; l < W_LANES; ++l) {
                const float v = simd_sum(res[r][l]);
                if (lid == 0 && r < valid_rows) {
                    y[size_t(l) * N_OUT + (base_row + r)] = static_cast<bfloat16_t>(v);
                }
            }
        }
        )metal",
        R"metal(
        inline float4 decode_e4m3x4_f(uint32_t word) {
            const uchar4 b = as_type<uchar4>(word);
            const ushort4 v = ushort4(b & uchar4(0x7Fu));
            const ushort4 sign_bit = ushort4(b & uchar4(0x80u)) << 8;
            const ushort4 u = (v << 7) | (((v + ushort4(1)) >> 7) << 14) | sign_bit;
            return float4(as_type<half4>(u) * half4(256.0h));
        }
        inline float decode_e8m0_f(uint8_t bits) {
            const uint32_t out = (bits == 0)
                ? 0x400000u
                : (bits == 0xFFu ? 0x7FC00000u : (uint32_t(bits) << 23));
            return as_type<float>(out);
        }
        )metal",
        true);

    const Array x_contig = x.flags().row_contiguous ? x : mx::contiguous(x);
    const int lanes = x_contig.shape(0);
    const int k = x_contig.shape(1);
    const int n = w.shape(0);
    const int rows_per_tg = sg * rps;
    const int tg_y = (n + rows_per_tg - 1) / rows_per_tg;
    ++calls;
    return kernel(
        {x_contig, w, scales},
        {{lanes, n}},
        {mx::bfloat16},
        {32u, static_cast<uint32_t>(tg_y * sg), 1u},
        {32u, static_cast<uint32_t>(sg), 1u},
        {{"SG", sg}, {"RPS", rps}, {"W_LANES", lanes}, {"K_IN", k}, {"N_OUT", n}},
        std::nullopt,
        false,
        {})[0];
}

inline Array launch_tiled(const Array& x, const Array& w, const Array& scales, int sg) {
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_mxfp8_gemv_tiled",
        {"x", "w", "sc"},
        {"y"},
        R"metal(
        const int sg = int(simdgroup_index_in_threadgroup);
        const int lid = int(thread_index_in_simdgroup);
        const int base_row = int(threadgroup_position_in_grid.y) * SG + sg;
        const int tile_idx = int(threadgroup_position_in_grid.z);
        const int first_l = tile_idx * TILE_R;
        const int active_l = min(TILE_R, W_LANES - first_l);
        threadgroup bfloat4 x_tg[SG][64];

        const int k_u2 = K_IN / 8;
        const int k_g = K_IN / 32;
        const int k4 = K_IN / 4;
        const device packed_bfloat4* x4 = (const device packed_bfloat4*)x + size_t(first_l) * k4 + lid * 2;
        const int safe_row = min(base_row, N_OUT - 1);
        const device packed_uint2* w2 = (const device packed_uint2*)w + size_t(safe_row) * k_u2 + lid;
        const device uint8_t* scs = sc + size_t(safe_row) * k_g + (lid >> 2);

        float res[TILE_R];
        #pragma unroll
        for (int l = 0; l < TILE_R; ++l) {
            res[l] = 0.0f;
        }

        if (active_l == TILE_R) {
            for (int k = 0; k < K_IN; k += 256) {
                const uint2 words = uint2(w2[0]);
                const float s = decode_e8m0_f(scs[0]);
                const float4 wa = decode_e4m3x4_f(words.x);
                const float4 wb = decode_e4m3x4_f(words.y);
                #pragma unroll
                for (int lb = 0; lb < TILE_R; lb += SG) {
                    const device packed_bfloat4* xl = x4 + size_t(lb + sg) * k4;
                    x_tg[sg][lid * 2] = bfloat4(xl[0]);
                    x_tg[sg][lid * 2 + 1] = bfloat4(xl[1]);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma unroll
                    for (int dl = 0; dl < SG; ++dl) {
                        const float4 xa = float4(x_tg[dl][lid * 2]);
                        const float4 xb = float4(x_tg[dl][lid * 2 + 1]);
                        float acc = 0.0f;
                        acc += xa.x * wa.x;
                        acc += xa.y * wa.y;
                        acc += xa.z * wa.z;
                        acc += xa.w * wa.w;
                        acc += xb.x * wb.x;
                        acc += xb.y * wb.y;
                        acc += xb.z * wb.z;
                        acc += xb.w * wb.w;
                        res[lb + dl] += s * acc;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                w2 += 32;
                scs += 8;
                x4 += 64;
            }
        } else {
            for (int k = 0; k < K_IN; k += 256) {
                const uint2 words = uint2(w2[0]);
                const float s = decode_e8m0_f(scs[0]);
                const float4 wa = decode_e4m3x4_f(words.x);
                const float4 wb = decode_e4m3x4_f(words.y);
                #pragma unroll
                for (int lb = 0; lb < TILE_R; lb += SG) {
                    const int load_l = lb + sg;
                    if (load_l < active_l) {
                        const device packed_bfloat4* xl = x4 + size_t(load_l) * k4;
                        x_tg[sg][lid * 2] = bfloat4(xl[0]);
                        x_tg[sg][lid * 2 + 1] = bfloat4(xl[1]);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma unroll
                    for (int dl = 0; dl < SG; ++dl) {
                        if (lb + dl < active_l) {
                            const float4 xa = float4(x_tg[dl][lid * 2]);
                            const float4 xb = float4(x_tg[dl][lid * 2 + 1]);
                            float acc = 0.0f;
                            acc += xa.x * wa.x;
                            acc += xa.y * wa.y;
                            acc += xa.z * wa.z;
                            acc += xa.w * wa.w;
                            acc += xb.x * wb.x;
                            acc += xb.y * wb.y;
                            acc += xb.z * wb.z;
                            acc += xb.w * wb.w;
                            res[lb + dl] += s * acc;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                w2 += 32;
                scs += 8;
                x4 += 64;
            }
        }

        const bool valid_row = base_row < N_OUT;
        #pragma unroll
        for (int l = 0; l < TILE_R; ++l) {
            const float v = simd_sum(res[l]);
            if (lid == 0 && valid_row && l < active_l) {
                y[size_t(first_l + l) * N_OUT + base_row] = static_cast<bfloat16_t>(v);
            }
        }
        )metal",
        R"metal(
        inline float4 decode_e4m3x4_f(uint32_t word) {
            const uchar4 b = as_type<uchar4>(word);
            const ushort4 v = ushort4(b & uchar4(0x7Fu));
            const ushort4 sign_bit = ushort4(b & uchar4(0x80u)) << 8;
            const ushort4 u = (v << 7) | (((v + ushort4(1)) >> 7) << 14) | sign_bit;
            return float4(as_type<half4>(u) * half4(256.0h));
        }
        inline float decode_e8m0_f(uint8_t bits) {
            const uint32_t out = (bits == 0)
                ? 0x400000u
                : (bits == 0xFFu ? 0x7FC00000u : (uint32_t(bits) << 23));
            return as_type<float>(out);
        }
        )metal",
        true);

    const Array x_contig = x.flags().row_contiguous ? x : mx::contiguous(x);
    const int lanes = x_contig.shape(0);
    const int k = x_contig.shape(1);
    const int n = w.shape(0);
    constexpr int tile_r = 16;
    const int tg_y = (n + sg - 1) / sg;
    const int n_tiles = (lanes + tile_r - 1) / tile_r;
    ++calls;
    return kernel(
        {x_contig, w, scales},
        {{lanes, n}},
        {mx::bfloat16},
        {32u, static_cast<uint32_t>(tg_y * sg), static_cast<uint32_t>(n_tiles)},
        {32u, static_cast<uint32_t>(sg), 1u},
        {{"SG", sg}, {"TILE_R", tile_r}, {"W_LANES", lanes}, {"K_IN", k}, {"N_OUT", n}},
        std::nullopt,
        false,
        {})[0];
}

inline std::optional<Array> project(const Array& x, const Array& w, const Array& scales,
                                    Quant params, QuantMode mode,
                                    bool check_shape_gate = true) {
    if (!supports(x, w, scales, params, mode, check_shape_gate)) {
        return std::nullopt;
    }
    const int lanes = x.shape(0);
    const int n = w.shape(0);
    const int sg = n < 128 ? 1 : (n >= 2048 ? 8 : 4);
    if (lanes > 16) {
        return launch_tiled(x, w, scales, sg);
    }
    const int rps = ((lanes == 4 && n >= 5120) || ((lanes == 5 || lanes == 6) && n >= 512)) ? 2 : 1;
    const int launch_sg = (lanes >= 5 || (lanes == 4 && n >= 5120)) ? sg : 1;
    return launch(x, w, scales, launch_sg, rps);
}

}  // namespace vf::dsv41::mxfp8_gemv
