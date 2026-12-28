#pragma once

// Row-exact shared-weight BF16 GEMV for DeepSeek-V4.1 batched decode.
//
// Reads each BF16 weight row once across W active lanes (2 <= W <= 16) and
// tiles 17 <= W <= 128 in 16-lane blocks while preserving the exact M=1 stock
// reduction order for N >= 1024 and K % 128 == 0: 32 lanes per row, 4 BF16
// elements per lane per 128-element K step, sequential FP32 multiply-add within
// each 4-element vector, halving simd_shuffle_down (16, 8, 4, 2, 1), and final
// round-to-BF16.

#include "metal_kernel.hpp"
#include <mlx/mlx.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>

namespace vf::dsv41::bf16_gemv {

namespace mx = mlx::core;
using Array = mx::array;

inline thread_local uint64_t calls = 0;
inline thread_local uint64_t wide_head_calls = 0;
inline thread_local uint64_t woa8_calls = 0;

// Set VESPERFORGE_DSV41_BF16_GEMV=0 to fall back to stock MLX matmul.
inline bool enabled() {
    const char* env = std::getenv("VESPERFORGE_DSV41_BF16_GEMV");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

// Set VESPERFORGE_DSV41_WOA_STAGED_WIDE=0 to fall back to the unstaged
// 16-lane tiled grouped WOA8 and BF16 GEMV path.
inline bool woa_staged_wide_enabled() {
    const char* env = std::getenv("VESPERFORGE_DSV41_WOA_STAGED_WIDE");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

inline constexpr const char* kGroupedBf16Header = R"metal(
inline bfloat4 woa_load_bf16x4(const device bfloat* base, size_t idx4) {
    if ((uintptr_t(base) & 7u) == 0u) {
        return ((const device bfloat4*)base)[idx4];
    }
    const size_t i = idx4 * 4;
    return bfloat4(base[i], base[i + 1], base[i + 2], base[i + 3]);
}
)metal";

inline bool supports_2d(const Array& x, const Array& w) {
    if (!enabled() || mx::default_device() != mx::Device::gpu) {
        return false;
    }
    if (x.ndim() != 2 || w.ndim() != 2 ||
        x.dtype() != mx::bfloat16 || w.dtype() != mx::bfloat16 ||
        !w.flags().row_contiguous) {
        return false;
    }
    const int lanes = x.shape(0);
    const int k = x.shape(1);
    const int n = w.shape(0);
    if (lanes < 2 || lanes > 128 || w.shape(1) != k) {
        return false;
    }
    // Admit only measured widths for the small KV projections.
    if (k == 5120 && n == 512) {
        return lanes == 4 || (lanes >= 6 && lanes <= 21) ||
               lanes == 32 || lanes == 40 || lanes == 48 || lanes == 64 ||
               lanes == 80 || lanes == 96 || lanes == 112 || lanes == 128;
    }
    return n >= 1024 && k >= 1024 && (k % 128) == 0;
}

inline bool supports_grouped_wgn(const Array& x_wgn, const Array& w) {
    if (!enabled() || mx::default_device() != mx::Device::gpu) {
        return false;
    }
    if (x_wgn.ndim() != 3 ||
        x_wgn.dtype() != mx::bfloat16 || w.dtype() != mx::bfloat16 ||
        !w.flags().row_contiguous) {
        return false;
    }
    const int lanes = x_wgn.shape(0);
    const int groups = x_wgn.shape(1);
    const int k = x_wgn.shape(2);
    if (lanes < 2 || lanes > 128 || groups < 1 || k < 1024 || (k % 128) != 0) {
        return false;
    }
    if (w.ndim() == 2) {
        return w.shape(1) == k && (w.shape(0) % groups) == 0 && (w.shape(0) / groups) >= 1024;
    }
    if (w.ndim() == 3) {
        return w.shape(0) == groups && w.shape(1) >= 1024 && w.shape(2) == k;
    }
    return false;
}

inline constexpr int wide_head_min_lanes = 10;

inline bool wide_head_weight(const Array& w) {
    return w.dtype() == mx::bfloat16 && w.flags().row_contiguous &&
           w.shape() == mx::Shape{129280, 5120};
}

inline std::optional<Array> project(const Array& x, const Array& w) {
    if (!supports_2d(x, w)) {
        return std::nullopt;
    }
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_bf16_gemv_2d",
        {"x", "w"},
        {"y"},
        R"metal(
        const int sg = int(simdgroup_index_in_threadgroup);
        const int lid = int(thread_index_in_simdgroup);
        const int base_row = int(threadgroup_position_in_grid.x) * (SG * RPS) + sg * RPS;
        if (base_row >= N_OUT) return;

        const int k4 = K_IN / 4;
        const device bfloat4* x_base = (const device bfloat4*)x;
        const device bfloat4* w_base = (const device bfloat4*)(w + size_t(base_row) * K_IN);

        float acc[RPS][W_LANES];
        #pragma unroll
        for (int r = 0; r < RPS; ++r) {
            #pragma unroll
            for (int l = 0; l < W_LANES; ++l) {
                acc[r][l] = 0.0f;
            }
        }

        const int valid_rows = min(RPS, N_OUT - base_row);
        if (RPS == 1 && W_LANES > 4) {
            for (int k = lid; k < k4; k += 32) {
                const bfloat4 wv = w_base[k];
                #pragma unroll
                for (int l = 0; l < W_LANES; ++l) {
                    const float4 xv = float4(x_base[size_t(l) * k4 + k]);
                    acc[0][l] += wv.x * xv.x;
                    acc[0][l] += wv.y * xv.y;
                    acc[0][l] += wv.z * xv.z;
                    acc[0][l] += wv.w * xv.w;
                }
            }
        } else if (valid_rows == RPS) {
            for (int k = lid; k < k4; k += 32) {
                float4 xv[W_LANES];
                #pragma unroll
                for (int l = 0; l < W_LANES; ++l) {
                    xv[l] = float4(x_base[size_t(l) * k4 + k]);
                }
                #pragma unroll
                for (int r = 0; r < RPS; ++r) {
                    const bfloat4 wv = w_base[size_t(r) * k4 + k];
                    #pragma unroll
                    for (int l = 0; l < W_LANES; ++l) {
                        acc[r][l] += wv.x * xv[l].x;
                        acc[r][l] += wv.y * xv[l].y;
                        acc[r][l] += wv.z * xv[l].z;
                        acc[r][l] += wv.w * xv[l].w;
                    }
                }
            }
        } else {
            for (int k = lid; k < k4; k += 32) {
                float4 xv[W_LANES];
                #pragma unroll
                for (int l = 0; l < W_LANES; ++l) {
                    xv[l] = float4(x_base[size_t(l) * k4 + k]);
                }
                for (int r = 0; r < valid_rows; ++r) {
                    const bfloat4 wv = w_base[size_t(r) * k4 + k];
                    #pragma unroll
                    for (int l = 0; l < W_LANES; ++l) {
                        acc[r][l] += wv.x * xv[l].x;
                        acc[r][l] += wv.y * xv[l].y;
                        acc[r][l] += wv.z * xv[l].z;
                        acc[r][l] += wv.w * xv[l].w;
                    }
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < RPS; ++r) {
            #pragma unroll
            for (int l = 0; l < W_LANES; ++l) {
                #pragma unroll
                for (ushort sn = 16; sn >= 1; sn >>= 1) {
                    acc[r][l] += simd_shuffle_down(acc[r][l], sn);
                }
            }
        }

        if (lid == 0) {
            for (int r = 0; r < valid_rows; ++r) {
                #pragma unroll
                for (int l = 0; l < W_LANES; ++l) {
                    y[size_t(l) * N_OUT + (base_row + r)] = static_cast<bfloat16_t>(acc[r][l]);
                }
            }
        }
        )metal",
        "",
        true);

    const Array x_contig = x.flags().row_contiguous ? x : mx::contiguous(x);
    const int lanes = x_contig.shape(0);
    const int k = x_contig.shape(1);
    const int n = w.shape(0);
    if (lanes > 16) {
        static const auto tiled_kernel = vf::metal_kernel(
            "vf_dsv41_bf16_gemv_2d_tiled",
            {"x", "w"},
            {"y"},
            R"metal(
            const int tile_idx = int(threadgroup_position_in_grid.z);
            const int first_l = tile_idx * TILE_R;
            const int active_l = min(TILE_R, W_LANES - first_l);
            const int sg = int(simdgroup_index_in_threadgroup);
            const int lid = int(thread_index_in_simdgroup);
            const int base_row = int(threadgroup_position_in_grid.x) * SG + sg;
            if (base_row >= N_OUT) return;

            const int k4 = K_IN / 4;
            const device bfloat4* x_tile = (const device bfloat4*)x + size_t(first_l) * k4;
            const device bfloat4* w_base = (const device bfloat4*)(w + size_t(base_row) * K_IN);

            float acc[TILE_R];
            #pragma unroll
            for (int l = 0; l < TILE_R; ++l) {
                acc[l] = 0.0f;
            }

            if (active_l == TILE_R) {
                for (int k = lid; k < k4; k += 32) {
                    const bfloat4 wv = w_base[k];
                    #pragma unroll
                    for (int l = 0; l < TILE_R; ++l) {
                        const float4 xv = float4(x_tile[size_t(l) * k4 + k]);
                        acc[l] += wv.x * xv.x;
                        acc[l] += wv.y * xv.y;
                        acc[l] += wv.z * xv.z;
                        acc[l] += wv.w * xv.w;
                    }
                }
            } else {
                for (int k = lid; k < k4; k += 32) {
                    const bfloat4 wv = w_base[k];
                    for (int l = 0; l < active_l; ++l) {
                        const float4 xv = float4(x_tile[size_t(l) * k4 + k]);
                        acc[l] += wv.x * xv.x;
                        acc[l] += wv.y * xv.y;
                        acc[l] += wv.z * xv.z;
                        acc[l] += wv.w * xv.w;
                    }
                }
            }

            #pragma unroll
            for (int l = 0; l < TILE_R; ++l) {
                #pragma unroll
                for (ushort sn = 16; sn >= 1; sn >>= 1) {
                    acc[l] += simd_shuffle_down(acc[l], sn);
                }
            }

            if (lid == 0) {
                for (int l = 0; l < active_l; ++l) {
                    y[size_t(first_l + l) * N_OUT + base_row] = static_cast<bfloat16_t>(acc[l]);
                }
            }
            )metal",
            "",
            true);

        constexpr int sg = 2;
        constexpr int tile_r = 16;
        const int tg_x = (n + sg - 1) / sg;
        const int n_tiles = (lanes + tile_r - 1) / tile_r;
        ++calls;
        return tiled_kernel(
            {x_contig, w},
            {{lanes, n}},
            {mx::bfloat16},
            {static_cast<uint32_t>(tg_x * 32 * sg), 1u, static_cast<uint32_t>(n_tiles)},
            {static_cast<uint32_t>(32 * sg), 1u, 1u},
            {{"SG", sg}, {"TILE_R", tile_r}, {"W_LANES", lanes}, {"K_IN", k}, {"N_OUT", n}},
            std::nullopt,
            false,
            {})[0];
    }
    // Reuse each input chunk across two vocabulary rows while preserving each dot product.
    const bool wide_head = lanes >= wide_head_min_lanes && wide_head_weight(w);
    const int sg = wide_head ? 4 : 2;
    const int rps = (wide_head || lanes <= 6) ? 2 : 1;
    const int rows_per_tg = sg * rps;
    const int tg_x = (n + rows_per_tg - 1) / rows_per_tg;
    ++calls;
    wide_head_calls += wide_head;
    return kernel(
        {x_contig, w},
        {{lanes, n}},
        {mx::bfloat16},
        {static_cast<uint32_t>(tg_x * 32 * sg), 1u, 1u},
        {static_cast<uint32_t>(32 * sg), 1u, 1u},
        {{"SG", sg}, {"RPS", rps}, {"W_LANES", lanes}, {"K_IN", k}, {"N_OUT", n}},
        std::nullopt,
        false,
        {})[0];
}

// Grouped BF16 GEMV reading x in [W, G, K] and w in [G * N, K] or [G, N, K],
// writing y directly in [W, G * N].
inline std::optional<Array> project_grouped_wgn(const Array& x_wgn, const Array& w) {
    if (!supports_grouped_wgn(x_wgn, w)) {
        return std::nullopt;
    }
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_bf16_gemv_grouped_wgn",
        {"x", "w"},
        {"y"},
        R"metal(
        const int g = int(threadgroup_position_in_grid.z);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int lid = int(thread_index_in_simdgroup);
        const int base_row = int(threadgroup_position_in_grid.x) * (SG * RPS) + sg * RPS;
        if (base_row >= N_OUT) return;

        const int k4 = K_IN / 4;
        const size_t x_lane_stride4 = size_t(GROUPS) * k4;
        const device bfloat* x_g = x + size_t(g) * size_t(K_IN);
        const device bfloat* w_base = w + (size_t(g) * N_OUT + size_t(base_row)) * size_t(K_IN);

        float acc[RPS][W_LANES];
        #pragma unroll
        for (int r = 0; r < RPS; ++r) {
            #pragma unroll
            for (int l = 0; l < W_LANES; ++l) {
                acc[r][l] = 0.0f;
            }
        }

        const int valid_rows = min(RPS, N_OUT - base_row);
        if (RPS == 1 && W_LANES > 4) {
            for (int k = lid; k < k4; k += 32) {
                const bfloat4 wv = woa_load_bf16x4(w_base, size_t(k));
                #pragma unroll
                for (int l = 0; l < W_LANES; ++l) {
                    #pragma clang fp contract(off) reassociate(off)
                    const float4 xv = float4(woa_load_bf16x4(x_g, size_t(l) * x_lane_stride4 + size_t(k)));
                    acc[0][l] += float(wv.x) * xv.x;
                    acc[0][l] += float(wv.y) * xv.y;
                    acc[0][l] += float(wv.z) * xv.z;
                    acc[0][l] += float(wv.w) * xv.w;
                }
            }
        } else if (valid_rows == RPS) {
            for (int k = lid; k < k4; k += 32) {
                float4 xv[W_LANES];
                #pragma unroll
                for (int l = 0; l < W_LANES; ++l) {
                    xv[l] = float4(woa_load_bf16x4(x_g, size_t(l) * x_lane_stride4 + size_t(k)));
                }
                #pragma unroll
                for (int r = 0; r < RPS; ++r) {
                    const bfloat4 wv = woa_load_bf16x4(w_base, size_t(r) * size_t(k4) + size_t(k));
                    #pragma unroll
                    for (int l = 0; l < W_LANES; ++l) {
                        #pragma clang fp contract(off) reassociate(off)
                        acc[r][l] += float(wv.x) * xv[l].x;
                        acc[r][l] += float(wv.y) * xv[l].y;
                        acc[r][l] += float(wv.z) * xv[l].z;
                        acc[r][l] += float(wv.w) * xv[l].w;
                    }
                }
            }
        } else {
            for (int k = lid; k < k4; k += 32) {
                float4 xv[W_LANES];
                #pragma unroll
                for (int l = 0; l < W_LANES; ++l) {
                    xv[l] = float4(woa_load_bf16x4(x_g, size_t(l) * x_lane_stride4 + size_t(k)));
                }
                for (int r = 0; r < valid_rows; ++r) {
                    const bfloat4 wv = woa_load_bf16x4(w_base, size_t(r) * size_t(k4) + size_t(k));
                    #pragma unroll
                    for (int l = 0; l < W_LANES; ++l) {
                        #pragma clang fp contract(off) reassociate(off)
                        acc[r][l] += float(wv.x) * xv[l].x;
                        acc[r][l] += float(wv.y) * xv[l].y;
                        acc[r][l] += float(wv.z) * xv[l].z;
                        acc[r][l] += float(wv.w) * xv[l].w;
                    }
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < RPS; ++r) {
            #pragma unroll
            for (int l = 0; l < W_LANES; ++l) {
                #pragma unroll
                for (ushort sn = 16; sn >= 1; sn >>= 1) {
                    acc[r][l] += simd_shuffle_down(acc[r][l], sn);
                }
            }
        }

        if (lid == 0) {
            const size_t y_lane_stride = size_t(GROUPS) * N_OUT;
            const size_t g_col = size_t(g) * N_OUT + size_t(base_row);
            for (int r = 0; r < valid_rows; ++r) {
                #pragma unroll
                for (int l = 0; l < W_LANES; ++l) {
                    y[size_t(l) * y_lane_stride + g_col + size_t(r)] = static_cast<bfloat16_t>(acc[r][l]);
                }
            }
        }
        )metal",
        kGroupedBf16Header,
        true);

    static const auto staged_kernel = vf::metal_kernel(
        "vf_dsv41_bf16_gemv_grouped_wgn_staged",
        {"x", "w"},
        {"y"},
        R"metal(
        constexpr int BK4 = (W_LANES <= 24) ? 64 : 32;
        threadgroup bfloat4 x_stage[W_LANES][BK4 + 2];

        const int g = int(threadgroup_position_in_grid.z);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int lid = int(thread_index_in_simdgroup);
        const int tid = int(thread_index_in_threadgroup);
        const int nthreads = SG * 32;
        const int base_row = int(threadgroup_position_in_grid.x) * (SG * RPS) + sg * RPS;
        const int valid_rows = max(0, min(RPS, N_OUT - base_row));

        const int k4 = K_IN / 4;
        const size_t x_lane_stride4 = size_t(GROUPS) * size_t(k4);
        const device bfloat* x_g = x + size_t(g) * size_t(K_IN);
        const device bfloat* w_base = w + (size_t(g) * size_t(N_OUT) + size_t(min(base_row, N_OUT))) * size_t(K_IN);

        float acc[RPS][W_LANES];
        #pragma unroll
        for (int r = 0; r < RPS; ++r) {
            #pragma unroll
            for (int l = 0; l < W_LANES; ++l) {
                acc[r][l] = 0.0f;
            }
        }

        for (int k_tile = 0; k_tile < k4; k_tile += BK4) {
            const int tile_k4 = min(BK4, k4 - k_tile);
            const int total_stage = W_LANES * tile_k4;
            const int shift = (tile_k4 == 64) ? 6 : 5;
            const int mask = tile_k4 - 1;
            for (int idx = tid; idx < total_stage; idx += nthreads) {
                const int l = idx >> shift;
                const int col = idx & mask;
                x_stage[l][col] = woa_load_bf16x4(x_g, size_t(l) * x_lane_stride4 + size_t(k_tile + col));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (valid_rows == RPS) {
                for (int step = 0; step < (tile_k4 >> 5); ++step) {
                    const int col = step * 32 + lid;
                    const int k = k_tile + col;
                    bfloat4 wv[RPS];
                    #pragma unroll
                    for (int r = 0; r < RPS; ++r) {
                        wv[r] = woa_load_bf16x4(w_base, size_t(r) * size_t(k4) + size_t(k));
                    }
                    #pragma unroll
                    for (int l = 0; l < W_LANES; ++l) {
                        const float4 xv = float4(x_stage[l][col]);
                        #pragma unroll
                        for (int r = 0; r < RPS; ++r) {
                            #pragma clang fp contract(off) reassociate(off)
                            acc[r][l] += float(wv[r].x) * xv.x;
                            acc[r][l] += float(wv[r].y) * xv.y;
                            acc[r][l] += float(wv[r].z) * xv.z;
                            acc[r][l] += float(wv[r].w) * xv.w;
                        }
                    }
                }
            } else if (valid_rows > 0) {
                for (int step = 0; step < (tile_k4 >> 5); ++step) {
                    const int col = step * 32 + lid;
                    const int k = k_tile + col;
                    bfloat4 wv[RPS];
                    #pragma unroll
                    for (int r = 0; r < RPS; ++r) {
                        if (r < valid_rows) {
                            wv[r] = woa_load_bf16x4(w_base, size_t(r) * size_t(k4) + size_t(k));
                        }
                    }
                    #pragma unroll
                    for (int l = 0; l < W_LANES; ++l) {
                        const float4 xv = float4(x_stage[l][col]);
                        #pragma unroll
                        for (int r = 0; r < RPS; ++r) {
                            #pragma clang fp contract(off) reassociate(off)
                            if (r < valid_rows) {
                                acc[r][l] += float(wv[r].x) * xv.x;
                                acc[r][l] += float(wv[r].y) * xv.y;
                                acc[r][l] += float(wv[r].z) * xv.z;
                                acc[r][l] += float(wv[r].w) * xv.w;
                            }
                        }
                    }
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (valid_rows <= 0) return;

        #pragma unroll
        for (int r = 0; r < RPS; ++r) {
            #pragma unroll
            for (int l = 0; l < W_LANES; ++l) {
                #pragma unroll
                for (ushort sn = 16; sn >= 1; sn >>= 1) {
                    acc[r][l] += simd_shuffle_down(acc[r][l], sn);
                }
            }
        }

        if (lid == 0) {
            const size_t y_lane_stride = size_t(GROUPS) * size_t(N_OUT);
            const size_t g_col = size_t(g) * size_t(N_OUT) + size_t(base_row);
            for (int r = 0; r < valid_rows; ++r) {
                #pragma unroll
                for (int l = 0; l < W_LANES; ++l) {
                    y[size_t(l) * y_lane_stride + g_col + size_t(r)] = static_cast<bfloat16_t>(acc[r][l]);
                }
            }
        }
        )metal",
        kGroupedBf16Header,
        true);

    const Array x_contig = x_wgn.flags().row_contiguous ? x_wgn : mx::contiguous(x_wgn);
    const int lanes = x_contig.shape(0);
    const int groups = x_contig.shape(1);
    const int k = x_contig.shape(2);
    const int n = (w.ndim() == 2) ? (w.shape(0) / groups) : w.shape(1);
    const bool staged_wide = woa_staged_wide_enabled();
    const int single_pass_max = staged_wide ? 32 : 16;
    if (lanes > single_pass_max) {
        static const auto tiled_kernel = vf::metal_kernel(
            "vf_dsv41_bf16_gemv_grouped_wgn_tiled",
            {"x", "w"},
            {"y"},
            R"metal(
            const int gz = int(threadgroup_position_in_grid.z);
            const int g = gz / N_TILES;
            const int tile_idx = gz - g * N_TILES;
            const int first_l = tile_idx * TILE_R;
            const int active_l = min(TILE_R, W_LANES - first_l);
            const int sg = int(simdgroup_index_in_threadgroup);
            const int lid = int(thread_index_in_simdgroup);
            const int base_row = int(threadgroup_position_in_grid.x) * SG + sg;
            if (base_row >= N_OUT) return;

            const int k4 = K_IN / 4;
            const size_t x_lane_stride4 = size_t(GROUPS) * k4;
            const device bfloat* x_tile =
                x + (size_t(first_l) * size_t(GROUPS) + size_t(g)) * size_t(K_IN);
            const device bfloat* w_base =
                w + (size_t(g) * N_OUT + size_t(base_row)) * size_t(K_IN);

            float acc[TILE_R];
            #pragma unroll
            for (int l = 0; l < TILE_R; ++l) {
                acc[l] = 0.0f;
            }

            if (active_l == TILE_R) {
                for (int k = lid; k < k4; k += 32) {
                    const bfloat4 wv = woa_load_bf16x4(w_base, size_t(k));
                    #pragma unroll
                    for (int l = 0; l < TILE_R; ++l) {
                        #pragma clang fp contract(off) reassociate(off)
                        const float4 xv = float4(woa_load_bf16x4(x_tile, size_t(l) * x_lane_stride4 + size_t(k)));
                        acc[l] += float(wv.x) * xv.x;
                        acc[l] += float(wv.y) * xv.y;
                        acc[l] += float(wv.z) * xv.z;
                        acc[l] += float(wv.w) * xv.w;
                    }
                }
            } else {
                for (int k = lid; k < k4; k += 32) {
                    const bfloat4 wv = woa_load_bf16x4(w_base, size_t(k));
                    for (int l = 0; l < active_l; ++l) {
                        #pragma clang fp contract(off) reassociate(off)
                        const float4 xv = float4(woa_load_bf16x4(x_tile, size_t(l) * x_lane_stride4 + size_t(k)));
                        acc[l] += float(wv.x) * xv.x;
                        acc[l] += float(wv.y) * xv.y;
                        acc[l] += float(wv.z) * xv.z;
                        acc[l] += float(wv.w) * xv.w;
                    }
                }
            }

            #pragma unroll
            for (int l = 0; l < TILE_R; ++l) {
                #pragma unroll
                for (ushort sn = 16; sn >= 1; sn >>= 1) {
                    acc[l] += simd_shuffle_down(acc[l], sn);
                }
            }

            if (lid == 0) {
                const size_t y_lane_stride = size_t(GROUPS) * N_OUT;
                const size_t g_col = size_t(g) * N_OUT + size_t(base_row);
                for (int l = 0; l < active_l; ++l) {
                    y[size_t(first_l + l) * y_lane_stride + g_col] = static_cast<bfloat16_t>(acc[l]);
                }
            }
            )metal",
            kGroupedBf16Header,
            true);

        static const auto tiled_staged_kernel = vf::metal_kernel(
            "vf_dsv41_bf16_gemv_grouped_wgn_tiled_staged",
            {"x", "w"},
            {"y"},
            R"metal(
            constexpr int BK4 = (TILE_R <= 24) ? 64 : 32;
            threadgroup bfloat4 x_stage[TILE_R][BK4 + 2];

            const int gz = int(threadgroup_position_in_grid.z);
            const int g = gz / N_TILES;
            const int tile_idx = gz - g * N_TILES;
            const int first_l = tile_idx * TILE_R;
            const int active_l = min(TILE_R, W_LANES - first_l);
            const int sg = int(simdgroup_index_in_threadgroup);
            const int lid = int(thread_index_in_simdgroup);
            const int tid = int(thread_index_in_threadgroup);
            const int nthreads = SG * 32;
            const int base_row = int(threadgroup_position_in_grid.x) * SG + sg;
            const bool valid_row = base_row < N_OUT;

            const int k4 = K_IN / 4;
            const size_t x_lane_stride4 = size_t(GROUPS) * size_t(k4);
            const device bfloat* x_tile =
                x + (size_t(first_l) * size_t(GROUPS) + size_t(g)) * size_t(K_IN);
            const device bfloat* w_base =
                w + (size_t(g) * size_t(N_OUT) + size_t(min(base_row, N_OUT))) * size_t(K_IN);

            float acc[TILE_R];
            #pragma unroll
            for (int l = 0; l < TILE_R; ++l) {
                acc[l] = 0.0f;
            }

            for (int k_tile = 0; k_tile < k4; k_tile += BK4) {
                const int tile_k4 = min(BK4, k4 - k_tile);
                const int total_stage = active_l * tile_k4;
                const int shift = (tile_k4 == 64) ? 6 : 5;
                const int mask = tile_k4 - 1;
                for (int idx = tid; idx < total_stage; idx += nthreads) {
                    const int l = idx >> shift;
                    const int col = idx & mask;
                    x_stage[l][col] = woa_load_bf16x4(x_tile, size_t(l) * x_lane_stride4 + size_t(k_tile + col));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (valid_row) {
                    if (active_l == TILE_R) {
                        for (int step = 0; step < (tile_k4 >> 5); ++step) {
                            const int col = step * 32 + lid;
                            const int k = k_tile + col;
                            const bfloat4 wv = woa_load_bf16x4(w_base, size_t(k));
                            #pragma unroll
                            for (int l = 0; l < TILE_R; ++l) {
                                #pragma clang fp contract(off) reassociate(off)
                                const float4 xv = float4(x_stage[l][col]);
                                acc[l] += float(wv.x) * xv.x;
                                acc[l] += float(wv.y) * xv.y;
                                acc[l] += float(wv.z) * xv.z;
                                acc[l] += float(wv.w) * xv.w;
                            }
                        }
                    } else {
                        for (int step = 0; step < (tile_k4 >> 5); ++step) {
                            const int col = step * 32 + lid;
                            const int k = k_tile + col;
                            const bfloat4 wv = woa_load_bf16x4(w_base, size_t(k));
                            for (int l = 0; l < active_l; ++l) {
                                #pragma clang fp contract(off) reassociate(off)
                                const float4 xv = float4(x_stage[l][col]);
                                acc[l] += float(wv.x) * xv.x;
                                acc[l] += float(wv.y) * xv.y;
                                acc[l] += float(wv.z) * xv.z;
                                acc[l] += float(wv.w) * xv.w;
                            }
                        }
                    }
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (!valid_row) return;

            #pragma unroll
            for (int l = 0; l < TILE_R; ++l) {
                #pragma unroll
                for (ushort sn = 16; sn >= 1; sn >>= 1) {
                    acc[l] += simd_shuffle_down(acc[l], sn);
                }
            }

            if (lid == 0) {
                const size_t y_lane_stride = size_t(GROUPS) * size_t(N_OUT);
                const size_t g_col = size_t(g) * size_t(N_OUT) + size_t(base_row);
                for (int l = 0; l < active_l; ++l) {
                    y[size_t(first_l + l) * y_lane_stride + g_col] = static_cast<bfloat16_t>(acc[l]);
                }
            }
            )metal",
            kGroupedBf16Header,
            true);

        const int sg = staged_wide ? 8 : 2;
        const int tile_r = staged_wide ? 32 : 16;
        const int tg_x = (n + sg - 1) / sg;
        const int n_tiles = (lanes + tile_r - 1) / tile_r;
        ++calls;
        const auto& active_tiled = staged_wide ? tiled_staged_kernel : tiled_kernel;
        return active_tiled(
            {x_contig, w},
            {{lanes, groups * n}},
            {mx::bfloat16},
            {static_cast<uint32_t>(tg_x * 32 * sg), 1u, static_cast<uint32_t>(groups * n_tiles)},
            {static_cast<uint32_t>(32 * sg), 1u, 1u},
            {{"SG", sg}, {"TILE_R", tile_r}, {"N_TILES", n_tiles}, {"W_LANES", lanes},
             {"GROUPS", groups}, {"K_IN", k}, {"N_OUT", n}},
            std::nullopt,
            false,
            {})[0];
    }
    if (staged_wide && lanes >= 5) {
        constexpr int sg = 8;
        const int rps = (lanes <= 24) ? 2 : 1;
        const int rows_per_tg = sg * rps;
        const int tg_x = (n + rows_per_tg - 1) / rows_per_tg;
        ++calls;
        return staged_kernel(
            {x_contig, w},
            {{lanes, groups * n}},
            {mx::bfloat16},
            {static_cast<uint32_t>(tg_x * 32 * sg), 1u, static_cast<uint32_t>(groups)},
            {static_cast<uint32_t>(32 * sg), 1u, 1u},
            {{"SG", sg}, {"RPS", rps}, {"W_LANES", lanes}, {"GROUPS", groups}, {"K_IN", k}, {"N_OUT", n}},
            std::nullopt,
            false,
            {})[0];
    }
    constexpr int sg = 2;
    const int rps = (lanes == 4) ? 2 : 1;
    const int rows_per_tg = sg * rps;
    const int tg_x = (n + rows_per_tg - 1) / rows_per_tg;
    ++calls;
    return kernel(
        {x_contig, w},
        {{lanes, groups * n}},
        {mx::bfloat16},
        {static_cast<uint32_t>(tg_x * 32 * sg), 1u, static_cast<uint32_t>(groups)},
        {static_cast<uint32_t>(32 * sg), 1u, 1u},
        {{"SG", sg}, {"RPS", rps}, {"W_LANES", lanes}, {"GROUPS", groups}, {"K_IN", k}, {"N_OUT", n}},
        std::nullopt,
        false,
        {})[0];
}

// Metal 3.1 and 3.2 portable E4M3 and E8M0 register dequantization helpers.
inline constexpr const char* kWoa8GemvHeader = R"metal(
inline bfloat4 woa_load_bf16x4(const device bfloat* base, size_t idx4) {
    if ((uintptr_t(base) & 7u) == 0u) {
        return ((const device bfloat4*)base)[idx4];
    }
    const size_t i = idx4 * 4;
    return bfloat4(base[i], base[i + 1], base[i + 2], base[i + 3]);
}

inline float4 woa_decode_e4m3x4_f(uint32_t word) {
    const uchar4 b = as_type<uchar4>(word);
    const ushort4 v = ushort4(b & uchar4(0x7Fu));
    const ushort4 sign_bit = ushort4(b & uchar4(0x80u)) << 8;
    const ushort4 u = (v << 7) | (((v + ushort4(1)) >> 7) << 14) | sign_bit;
    return float4(as_type<half4>(u) * half4(256.0h));
}

inline float woa_decode_e8m0_f(uint8_t bits) {
    const uint32_t out = (bits == 0)
        ? 0x00400000u
        : (bits == 0xFFu ? 0x7FC00000u : (uint32_t(bits) << 23));
    return as_type<float>(out);
}
)metal";

inline constexpr const char* kWoa8GemvBody = R"metal(
const int g = int(threadgroup_position_in_grid.z);
const int sg_id = int(simdgroup_index_in_threadgroup);
const int lid = int(thread_index_in_simdgroup);
const int base_row = int(threadgroup_position_in_grid.x) * (SG * RPS) + sg_id * RPS;
if (base_row >= N_OUT) return;

const int k4 = K_IN / 4;
const int k32 = K_IN / 32;
const size_t x_lane_stride4 = size_t(GROUPS) * size_t(k4);
const device bfloat* x_g = x + size_t(g) * size_t(K_IN);
const size_t row0 = size_t(g) * size_t(N_OUT) + size_t(base_row);
const device uint32_t* w_base = (const device uint32_t*)w + row0 * size_t(k4);
const device uint8_t* sc_base = (const device uint8_t*)sc + row0 * size_t(k32);

float acc[RPS][W_LANES];
#pragma unroll
for (int r = 0; r < RPS; ++r) {
    #pragma unroll
    for (int l = 0; l < W_LANES; ++l) {
        acc[r][l] = 0.0f;
    }
}

const int valid_rows = min(RPS, N_OUT - base_row);
if (valid_rows == RPS) {
    for (int k = lid; k < k4; k += 32) {
        const int gcol = k >> 3;
        bfloat4 wv[RPS];
        #pragma unroll
        for (int r = 0; r < RPS; ++r) {
            const uint32_t word = w_base[size_t(r) * size_t(k4) + size_t(k)];
            const float s = woa_decode_e8m0_f(sc_base[size_t(r) * size_t(k32) + size_t(gcol)]);
            wv[r] = bfloat4(woa_decode_e4m3x4_f(word) * s);
        }
        #pragma unroll
        for (int l = 0; l < W_LANES; ++l) {
            const float4 xv = float4(woa_load_bf16x4(x_g, size_t(l) * x_lane_stride4 + size_t(k)));
            #pragma unroll
            for (int r = 0; r < RPS; ++r) {
                #pragma clang fp contract(off) reassociate(off)
                acc[r][l] += float(wv[r].x) * xv.x;
                acc[r][l] += float(wv[r].y) * xv.y;
                acc[r][l] += float(wv[r].z) * xv.z;
                acc[r][l] += float(wv[r].w) * xv.w;
            }
        }
    }
} else {
    for (int k = lid; k < k4; k += 32) {
        const int gcol = k >> 3;
        bfloat4 wv[RPS];
        #pragma unroll
        for (int r = 0; r < RPS; ++r) {
            if (r < valid_rows) {
                const uint32_t word = w_base[size_t(r) * size_t(k4) + size_t(k)];
                const float s = woa_decode_e8m0_f(sc_base[size_t(r) * size_t(k32) + size_t(gcol)]);
                wv[r] = bfloat4(woa_decode_e4m3x4_f(word) * s);
            }
        }
        #pragma unroll
        for (int l = 0; l < W_LANES; ++l) {
            const float4 xv = float4(woa_load_bf16x4(x_g, size_t(l) * x_lane_stride4 + size_t(k)));
            #pragma unroll
            for (int r = 0; r < RPS; ++r) {
                #pragma clang fp contract(off) reassociate(off)
                if (r < valid_rows) {
                    acc[r][l] += float(wv[r].x) * xv.x;
                    acc[r][l] += float(wv[r].y) * xv.y;
                    acc[r][l] += float(wv[r].z) * xv.z;
                    acc[r][l] += float(wv[r].w) * xv.w;
                }
            }
        }
    }
}

#pragma unroll
for (int r = 0; r < RPS; ++r) {
    #pragma unroll
    for (int l = 0; l < W_LANES; ++l) {
        #pragma unroll
        for (ushort sn = 16; sn >= 1; sn >>= 1) {
            acc[r][l] += simd_shuffle_down(acc[r][l], sn);
        }
    }
}

if (lid == 0) {
    const size_t y_lane_stride = size_t(GROUPS) * size_t(N_OUT);
    const size_t g_col = size_t(g) * size_t(N_OUT) + size_t(base_row);
    #pragma unroll
    for (int r = 0; r < RPS; ++r) {
        if (r < valid_rows) {
            #pragma unroll
            for (int l = 0; l < W_LANES; ++l) {
                y[size_t(l) * y_lane_stride + g_col + size_t(r)] = bfloat(acc[r][l]);
            }
        }
    }
}
)metal";

inline constexpr const char* kWoa8GemvStagedBody = R"metal(
constexpr int BK4 = (W_LANES <= 24) ? 64 : 32;
threadgroup bfloat4 x_stage[W_LANES][BK4 + 2];

const int g = int(threadgroup_position_in_grid.z);
const int sg_id = int(simdgroup_index_in_threadgroup);
const int lid = int(thread_index_in_simdgroup);
const int tid = int(thread_index_in_threadgroup);
const int nthreads = SG * 32;
const int base_row = int(threadgroup_position_in_grid.x) * (SG * RPS) + sg_id * RPS;
const int valid_rows = max(0, min(RPS, N_OUT - base_row));

const int k4 = K_IN / 4;
const int k32 = K_IN / 32;
const size_t x_lane_stride4 = size_t(GROUPS) * size_t(k4);
const device bfloat* x_g = x + size_t(g) * size_t(K_IN);
const size_t row0 = size_t(g) * size_t(N_OUT) + size_t(min(base_row, N_OUT));
const device uint32_t* w_base = (const device uint32_t*)w + row0 * size_t(k4);
const device uint8_t* sc_base = (const device uint8_t*)sc + row0 * size_t(k32);

float acc[RPS][W_LANES];
#pragma unroll
for (int r = 0; r < RPS; ++r) {
    #pragma unroll
    for (int l = 0; l < W_LANES; ++l) {
        acc[r][l] = 0.0f;
    }
}

for (int k_tile = 0; k_tile < k4; k_tile += BK4) {
    const int tile_k4 = min(BK4, k4 - k_tile);
    const int total_stage = W_LANES * tile_k4;
    const int shift = (tile_k4 == 64) ? 6 : 5;
    const int mask = tile_k4 - 1;
    for (int idx = tid; idx < total_stage; idx += nthreads) {
        const int l = idx >> shift;
        const int col = idx & mask;
        x_stage[l][col] = woa_load_bf16x4(x_g, size_t(l) * x_lane_stride4 + size_t(k_tile + col));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_rows == RPS) {
        for (int step = 0; step < (tile_k4 >> 5); ++step) {
            const int col = step * 32 + lid;
            const int k = k_tile + col;
            const int gcol = k >> 3;
            bfloat4 wv[RPS];
            #pragma unroll
            for (int r = 0; r < RPS; ++r) {
                const uint32_t word = w_base[size_t(r) * size_t(k4) + size_t(k)];
                const float s = woa_decode_e8m0_f(sc_base[size_t(r) * size_t(k32) + size_t(gcol)]);
                wv[r] = bfloat4(woa_decode_e4m3x4_f(word) * s);
            }
            #pragma unroll
            for (int l = 0; l < W_LANES; ++l) {
                const float4 xv = float4(x_stage[l][col]);
                #pragma unroll
                for (int r = 0; r < RPS; ++r) {
                    #pragma clang fp contract(off) reassociate(off)
                    acc[r][l] += float(wv[r].x) * xv.x;
                    acc[r][l] += float(wv[r].y) * xv.y;
                    acc[r][l] += float(wv[r].z) * xv.z;
                    acc[r][l] += float(wv[r].w) * xv.w;
                }
            }
        }
    } else if (valid_rows > 0) {
        for (int step = 0; step < (tile_k4 >> 5); ++step) {
            const int col = step * 32 + lid;
            const int k = k_tile + col;
            const int gcol = k >> 3;
            bfloat4 wv[RPS];
            #pragma unroll
            for (int r = 0; r < RPS; ++r) {
                if (r < valid_rows) {
                    const uint32_t word = w_base[size_t(r) * size_t(k4) + size_t(k)];
                    const float s = woa_decode_e8m0_f(sc_base[size_t(r) * size_t(k32) + size_t(gcol)]);
                    wv[r] = bfloat4(woa_decode_e4m3x4_f(word) * s);
                }
            }
            #pragma unroll
            for (int l = 0; l < W_LANES; ++l) {
                const float4 xv = float4(x_stage[l][col]);
                #pragma unroll
                for (int r = 0; r < RPS; ++r) {
                    #pragma clang fp contract(off) reassociate(off)
                    if (r < valid_rows) {
                        acc[r][l] += float(wv[r].x) * xv.x;
                        acc[r][l] += float(wv[r].y) * xv.y;
                        acc[r][l] += float(wv[r].z) * xv.z;
                        acc[r][l] += float(wv[r].w) * xv.w;
                    }
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
}

if (valid_rows <= 0) return;

#pragma unroll
for (int r = 0; r < RPS; ++r) {
    #pragma unroll
    for (int l = 0; l < W_LANES; ++l) {
        #pragma unroll
        for (ushort sn = 16; sn >= 1; sn >>= 1) {
            acc[r][l] += simd_shuffle_down(acc[r][l], sn);
        }
    }
}

if (lid == 0) {
    const size_t y_lane_stride = size_t(GROUPS) * size_t(N_OUT);
    const size_t g_col = size_t(g) * size_t(N_OUT) + size_t(base_row);
    #pragma unroll
    for (int r = 0; r < RPS; ++r) {
        if (r < valid_rows) {
            #pragma unroll
            for (int l = 0; l < W_LANES; ++l) {
                y[size_t(l) * y_lane_stride + g_col + size_t(r)] = bfloat(acc[r][l]);
            }
        }
    }
}
)metal";

inline constexpr const char* kWoa8GemvTiledBody = R"metal(
const int gz = int(threadgroup_position_in_grid.z);
const int g = gz / N_TILES;
const int tile_idx = gz - g * N_TILES;
const int first_l = tile_idx * TILE_R;
const int active_l = min(TILE_R, W_LANES - first_l);
const int sg_id = int(simdgroup_index_in_threadgroup);
const int lid = int(thread_index_in_simdgroup);
const int base_row = int(threadgroup_position_in_grid.x) * SG + sg_id;
if (base_row >= N_OUT) return;

const int k4 = K_IN / 4;
const int k32 = K_IN / 32;
const size_t x_lane_stride4 = size_t(GROUPS) * size_t(k4);
const device bfloat* x_tile =
    x + (size_t(first_l) * size_t(GROUPS) + size_t(g)) * size_t(K_IN);
const size_t row0 = size_t(g) * size_t(N_OUT) + size_t(base_row);
const device uint32_t* w_base = (const device uint32_t*)w + row0 * size_t(k4);
const device uint8_t* sc_base = (const device uint8_t*)sc + row0 * size_t(k32);

float acc[TILE_R];
#pragma unroll
for (int l = 0; l < TILE_R; ++l) {
    acc[l] = 0.0f;
}

if (active_l == TILE_R) {
    for (int k = lid; k < k4; k += 32) {
        const int gcol = k >> 3;
        const uint32_t word = w_base[size_t(k)];
        const float s = woa_decode_e8m0_f(sc_base[size_t(gcol)]);
        const bfloat4 wv = bfloat4(woa_decode_e4m3x4_f(word) * s);
        #pragma unroll
        for (int l = 0; l < TILE_R; ++l) {
            #pragma clang fp contract(off) reassociate(off)
            const float4 xv = float4(woa_load_bf16x4(x_tile, size_t(l) * x_lane_stride4 + size_t(k)));
            acc[l] += float(wv.x) * xv.x;
            acc[l] += float(wv.y) * xv.y;
            acc[l] += float(wv.z) * xv.z;
            acc[l] += float(wv.w) * xv.w;
        }
    }
} else {
    for (int k = lid; k < k4; k += 32) {
        const int gcol = k >> 3;
        const uint32_t word = w_base[size_t(k)];
        const float s = woa_decode_e8m0_f(sc_base[size_t(gcol)]);
        const bfloat4 wv = bfloat4(woa_decode_e4m3x4_f(word) * s);
        for (int l = 0; l < active_l; ++l) {
            #pragma clang fp contract(off) reassociate(off)
            const float4 xv = float4(woa_load_bf16x4(x_tile, size_t(l) * x_lane_stride4 + size_t(k)));
            acc[l] += float(wv.x) * xv.x;
            acc[l] += float(wv.y) * xv.y;
            acc[l] += float(wv.z) * xv.z;
            acc[l] += float(wv.w) * xv.w;
        }
    }
}

#pragma unroll
for (int l = 0; l < TILE_R; ++l) {
    #pragma unroll
    for (ushort sn = 16; sn >= 1; sn >>= 1) {
        acc[l] += simd_shuffle_down(acc[l], sn);
    }
}

if (lid == 0) {
    const size_t y_lane_stride = size_t(GROUPS) * size_t(N_OUT);
    const size_t g_col = size_t(g) * size_t(N_OUT) + size_t(base_row);
    for (int l = 0; l < active_l; ++l) {
        y[size_t(first_l + l) * y_lane_stride + g_col] = bfloat(acc[l]);
    }
}
)metal";

inline constexpr const char* kWoa8GemvTiledStagedBody = R"metal(
constexpr int BK4 = (TILE_R <= 24) ? 64 : 32;
threadgroup bfloat4 x_stage[TILE_R][BK4 + 2];

const int gz = int(threadgroup_position_in_grid.z);
const int g = gz / N_TILES;
const int tile_idx = gz - g * N_TILES;
const int first_l = tile_idx * TILE_R;
const int active_l = min(TILE_R, W_LANES - first_l);
const int sg_id = int(simdgroup_index_in_threadgroup);
const int lid = int(thread_index_in_simdgroup);
const int tid = int(thread_index_in_threadgroup);
const int nthreads = SG * 32;
const int base_row = int(threadgroup_position_in_grid.x) * SG + sg_id;
const bool valid_row = base_row < N_OUT;

const int k4 = K_IN / 4;
const int k32 = K_IN / 32;
const size_t x_lane_stride4 = size_t(GROUPS) * size_t(k4);
const device bfloat* x_tile =
    x + (size_t(first_l) * size_t(GROUPS) + size_t(g)) * size_t(K_IN);
const size_t row0 = size_t(g) * size_t(N_OUT) + size_t(min(base_row, N_OUT));
const device uint32_t* w_base = (const device uint32_t*)w + row0 * size_t(k4);
const device uint8_t* sc_base = (const device uint8_t*)sc + row0 * size_t(k32);

float acc[TILE_R];
#pragma unroll
for (int l = 0; l < TILE_R; ++l) {
    acc[l] = 0.0f;
}

for (int k_tile = 0; k_tile < k4; k_tile += BK4) {
    const int tile_k4 = min(BK4, k4 - k_tile);
    const int total_stage = active_l * tile_k4;
    const int shift = (tile_k4 == 64) ? 6 : 5;
    const int mask = tile_k4 - 1;
    for (int idx = tid; idx < total_stage; idx += nthreads) {
        const int l = idx >> shift;
        const int col = idx & mask;
        x_stage[l][col] = woa_load_bf16x4(x_tile, size_t(l) * x_lane_stride4 + size_t(k_tile + col));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_row) {
        if (active_l == TILE_R) {
            for (int step = 0; step < (tile_k4 >> 5); ++step) {
                const int col = step * 32 + lid;
                const int k = k_tile + col;
                const int gcol = k >> 3;
                const uint32_t word = w_base[size_t(k)];
                const float s = woa_decode_e8m0_f(sc_base[size_t(gcol)]);
                const bfloat4 wv = bfloat4(woa_decode_e4m3x4_f(word) * s);
                #pragma unroll
                for (int l = 0; l < TILE_R; ++l) {
                    #pragma clang fp contract(off) reassociate(off)
                    const float4 xv = float4(x_stage[l][col]);
                    acc[l] += float(wv.x) * xv.x;
                    acc[l] += float(wv.y) * xv.y;
                    acc[l] += float(wv.z) * xv.z;
                    acc[l] += float(wv.w) * xv.w;
                }
            }
        } else {
            for (int step = 0; step < (tile_k4 >> 5); ++step) {
                const int col = step * 32 + lid;
                const int k = k_tile + col;
                const int gcol = k >> 3;
                const uint32_t word = w_base[size_t(k)];
                const float s = woa_decode_e8m0_f(sc_base[size_t(gcol)]);
                const bfloat4 wv = bfloat4(woa_decode_e4m3x4_f(word) * s);
                for (int l = 0; l < active_l; ++l) {
                    #pragma clang fp contract(off) reassociate(off)
                    const float4 xv = float4(x_stage[l][col]);
                    acc[l] += float(wv.x) * xv.x;
                    acc[l] += float(wv.y) * xv.y;
                    acc[l] += float(wv.z) * xv.z;
                    acc[l] += float(wv.w) * xv.w;
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
}

if (!valid_row) return;

#pragma unroll
for (int l = 0; l < TILE_R; ++l) {
    #pragma unroll
    for (ushort sn = 16; sn >= 1; sn >>= 1) {
        acc[l] += simd_shuffle_down(acc[l], sn);
    }
}

if (lid == 0) {
    const size_t y_lane_stride = size_t(GROUPS) * size_t(N_OUT);
    const size_t g_col = size_t(g) * size_t(N_OUT) + size_t(base_row);
    for (int l = 0; l < active_l; ++l) {
        y[size_t(first_l + l) * y_lane_stride + g_col] = bfloat(acc[l]);
    }
}
)metal";

inline bool supports_grouped_woa8_wgn(const Array& x_wgn, const Array& w_u32, const Array& sc_u8) {
    if (mx::default_device() != mx::Device::gpu) {
        return false;
    }
    if (x_wgn.ndim() != 3 || x_wgn.dtype() != mx::bfloat16 ||
        w_u32.dtype() != mx::uint32 || sc_u8.dtype() != mx::uint8 ||
        !w_u32.flags().row_contiguous || !sc_u8.flags().row_contiguous) {
        return false;
    }
    const int lanes = x_wgn.shape(0);
    const int groups = x_wgn.shape(1);
    const int k = x_wgn.shape(2);
    if (lanes < 1 || lanes > 128 || groups < 1 || k < 1024 || (k % 128) != 0) {
        return false;
    }
    if (w_u32.ndim() == 2 && sc_u8.ndim() == 2) {
        return w_u32.shape(0) == sc_u8.shape(0) &&
               (w_u32.shape(0) % groups) == 0 &&
               (w_u32.shape(0) / groups) >= 1024 &&
               w_u32.shape(1) == k / 4 &&
               sc_u8.shape(1) == k / 32;
    }
    if (w_u32.ndim() == 3 && sc_u8.ndim() == 3) {
        return w_u32.shape(0) == groups && sc_u8.shape(0) == groups &&
               w_u32.shape(1) == sc_u8.shape(1) && w_u32.shape(1) >= 1024 &&
               w_u32.shape(2) == k / 4 && sc_u8.shape(2) == k / 32;
    }
    return false;
}

// Grouped register-reconstructed WOA8 -> BF16 GEMV for W = 1..128.
// Reconstructs exact bfloat4 weights in registers from packed E4M3 codes and
// 1x32 E8M0 scales and follows the exact BF16 mv reduction tree.
inline std::optional<Array> project_grouped_woa8_wgn(const Array& x_wgn,
                                                     const Array& w_u32,
                                                     const Array& sc_u8) {
    if (!supports_grouped_woa8_wgn(x_wgn, w_u32, sc_u8)) {
        return std::nullopt;
    }
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_woa_q8_to_bf16_gemv",
        {"x", "w", "sc"},
        {"y"},
        kWoa8GemvBody,
        kWoa8GemvHeader,
        true);

    static const auto staged_kernel = vf::metal_kernel(
        "vf_dsv41_woa_q8_to_bf16_gemv_staged",
        {"x", "w", "sc"},
        {"y"},
        kWoa8GemvStagedBody,
        kWoa8GemvHeader,
        true);

    const Array x_contig = x_wgn.flags().row_contiguous ? x_wgn : mx::contiguous(x_wgn);
    const int lanes = x_contig.shape(0);
    const int groups = x_contig.shape(1);
    const int k = x_contig.shape(2);
    const int n = (w_u32.ndim() == 2) ? (w_u32.shape(0) / groups) : w_u32.shape(1);
    const bool staged_wide = woa_staged_wide_enabled();
    const int single_pass_max = staged_wide ? 32 : 16;
    if (lanes > single_pass_max) {
        static const auto tiled_kernel = vf::metal_kernel(
            "vf_dsv41_woa_q8_to_bf16_gemv_tiled",
            {"x", "w", "sc"},
            {"y"},
            kWoa8GemvTiledBody,
            kWoa8GemvHeader,
            true);

        static const auto tiled_staged_kernel = vf::metal_kernel(
            "vf_dsv41_woa_q8_to_bf16_gemv_tiled_staged",
            {"x", "w", "sc"},
            {"y"},
            kWoa8GemvTiledStagedBody,
            kWoa8GemvHeader,
            true);

        const int sg = staged_wide ? 8 : 2;
        const int tile_r = staged_wide ? 32 : 16;
        const int tg_x = (n + sg - 1) / sg;
        const int n_tiles = (lanes + tile_r - 1) / tile_r;
        ++woa8_calls;
        const auto& active_tiled = staged_wide ? tiled_staged_kernel : tiled_kernel;
        return active_tiled(
            {x_contig, w_u32, sc_u8},
            {{lanes, groups * n}},
            {mx::bfloat16},
            {static_cast<uint32_t>(tg_x * 32 * sg), 1u, static_cast<uint32_t>(groups * n_tiles)},
            {static_cast<uint32_t>(32 * sg), 1u, 1u},
            {{"SG", sg}, {"TILE_R", tile_r}, {"N_TILES", n_tiles}, {"W_LANES", lanes},
             {"GROUPS", groups}, {"K_IN", k}, {"N_OUT", n}},
            std::nullopt,
            false,
            {})[0];
    }
    if (staged_wide && lanes >= 17) {
        constexpr int sg = 8;
        const int rps = (lanes <= 24) ? 2 : 1;
        const int rows_per_tg = sg * rps;
        const int tg_x = (n + rows_per_tg - 1) / rows_per_tg;
        ++woa8_calls;
        return staged_kernel(
            {x_contig, w_u32, sc_u8},
            {{lanes, groups * n}},
            {mx::bfloat16},
            {static_cast<uint32_t>(tg_x * 32 * sg), 1u, static_cast<uint32_t>(groups)},
            {static_cast<uint32_t>(32 * sg), 1u, 1u},
            {{"SG", sg}, {"RPS", rps}, {"W_LANES", lanes}, {"GROUPS", groups}, {"K_IN", k}, {"N_OUT", n}},
            std::nullopt,
            false,
            {})[0];
    }
    const int sg = (lanes <= 2) ? 2 : ((lanes <= 8) ? 8 : 16);
    const int rps = (lanes >= 5 && lanes <= 8) ? 4 : 2;
    const int rows_per_tg = sg * rps;
    const int tg_x = (n + rows_per_tg - 1) / rows_per_tg;
    ++woa8_calls;
    return kernel(
        {x_contig, w_u32, sc_u8},
        {{lanes, groups * n}},
        {mx::bfloat16},
        {static_cast<uint32_t>(tg_x * 32 * sg), 1u, static_cast<uint32_t>(groups)},
        {static_cast<uint32_t>(32 * sg), 1u, 1u},
        {{"SG", sg}, {"RPS", rps}, {"W_LANES", lanes}, {"GROUPS", groups}, {"K_IN", k}, {"N_OUT", n}},
        std::nullopt,
        false,
        {})[0];
}

}  // namespace vf::dsv41::bf16_gemv
