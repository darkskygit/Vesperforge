#pragma once

// Row-exact shared-weight BF16 GEMV for DeepSeek-V4.1 batched decode.
//
// Reads each BF16 weight row once across W active lanes (2 <= W <= 4) while
// preserving the exact M=1 stock reduction order for N >= 1024 and K % 128 == 0:
// 32 lanes per row, 4 BF16 elements per lane per 128-element K step, sequential
// FP32 multiply-add within each 4-element vector, halving simd_shuffle_down
// (16, 8, 4, 2, 1), and final round-to-BF16.

#include <mlx/mlx.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>

namespace vf::dsv41::bf16_gemv {

namespace mx = mlx::core;
using Array = mx::array;

inline thread_local uint64_t calls = 0;

// Set VESPERFORGE_DSV41_BF16_GEMV=0 to fall back to stock MLX matmul.
inline bool enabled() {
    const char* env = std::getenv("VESPERFORGE_DSV41_BF16_GEMV");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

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
    return lanes >= 2 && lanes <= 4 &&
           w.shape(1) == k &&
           n >= 1024 && k >= 1024 && (k % 128) == 0;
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
    if (lanes < 2 || lanes > 4 || groups < 1 || k < 1024 || (k % 128) != 0) {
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

inline std::optional<Array> project(const Array& x, const Array& w) {
    if (!supports_2d(x, w)) {
        return std::nullopt;
    }
    static const auto kernel = mx::fast::metal_kernel(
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
        if (valid_rows == RPS) {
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
    constexpr int sg = 2;
    constexpr int rps = 2;
    const int rows_per_tg = sg * rps;
    const int tg_x = (n + rows_per_tg - 1) / rows_per_tg;
    ++calls;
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
    static const auto kernel = mx::fast::metal_kernel(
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
        const device bfloat4* x_g = (const device bfloat4*)x + size_t(g) * k4;
        const device bfloat4* w_base = (const device bfloat4*)(w + (size_t(g) * N_OUT + size_t(base_row)) * K_IN);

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
                float4 xv[W_LANES];
                #pragma unroll
                for (int l = 0; l < W_LANES; ++l) {
                    xv[l] = float4(x_g[size_t(l) * x_lane_stride4 + k]);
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
                    xv[l] = float4(x_g[size_t(l) * x_lane_stride4 + k]);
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
        "",
        true);

    const Array x_contig = x_wgn.flags().row_contiguous ? x_wgn : mx::contiguous(x_wgn);
    const int lanes = x_contig.shape(0);
    const int groups = x_contig.shape(1);
    const int k = x_contig.shape(2);
    const int n = (w.ndim() == 2) ? (w.shape(0) / groups) : w.shape(1);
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

}  // namespace vf::dsv41::bf16_gemv
