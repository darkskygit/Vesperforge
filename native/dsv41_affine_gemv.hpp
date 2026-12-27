#pragma once

// Row-exact multi-row affine quantized GEMV (4-bit and 8-bit, g32/g64/g128) for
// DeepSeek-V4.1 batched decode. Wide batches also share 5-bit and 6-bit weights
// on qualified dense projections.
//
// Preserves the exact M=1 stock MLX qmv_fast / qmv reduction order per row so
// multi-row decode matches single-row quantized_matmul at 0 ULP:
//   - 4-bit FAST=1 (K % 512 == 0): 16 values/lane, BLOCK_SIZE=512
//   - 4-bit FAST=0 (K % 256 == 0):  8 values/lane, BLOCK_SIZE=256
//   - 8-bit FAST=1 (K % 256 == 0):  8 values/lane, BLOCK_SIZE=256
//   - 8-bit FAST=0 (K % 128 == 0):  4 values/lane, BLOCK_SIZE=128
//
// Uses 2-byte-aligned packed_bfloat4 activation loads, hoisted weight decoding
// per K-block, and zero-barrier 2D/streaming row tiling.

#include "metal_kernel.hpp"
#include "text_weights.hpp"
#include "vendor/omlx_row_exact_qmv/source.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>

namespace vf::dsv41::affine_gemv {

namespace mx = mlx::core;
using Array = mx::array;

inline thread_local uint64_t calls = 0;
inline thread_local uint64_t grouped_calls = 0;

// Set VESPERFORGE_DSV41_AFFINE_GEMV=0 to fall back to Weights::linear.
inline bool enabled() {
    const char* env = std::getenv("VESPERFORGE_DSV41_AFFINE_GEMV");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

inline int fast_flag_for(int k, int bits) {
    if (bits == 4) {
        return (k % 512 == 0) ? 1 : 0;
    }
    return (k % 256 == 0) ? 1 : 0;
}

inline bool supports_layout(const Array& x, const Array& w, const Array& scales,
                            const Array& biases, Quant params, int lanes, int k,
                            bool grouped = false, bool wide_dense = false) {
    if (!enabled() || mx::default_device() != mx::Device::gpu) {
        return false;
    }
    if ((params.bits != 4 && params.bits != 8 &&
         !(grouped && (params.bits == 3 || params.bits == 6)) &&
         !(wide_dense && (params.bits == 5 || params.bits == 6))) ||
        (params.group_size != 32 && params.group_size != 64 && params.group_size != 128)) {
        return false;
    }
    if (w.ndim() != 2 || scales.ndim() != 2 || biases.ndim() != 2 ||
        x.dtype() != mx::bfloat16 || w.dtype() != mx::uint32 ||
        scales.dtype() != mx::bfloat16 || biases.dtype() != mx::bfloat16 ||
        !w.flags().row_contiguous || !scales.flags().row_contiguous ||
        !biases.flags().row_contiguous) {
        return false;
    }
    const int n = w.shape(0);
    const int min_k_block = params.bits == 4 ? 256 : 128;
    if (lanes < 2 || lanes > 64 || n <= 0 || k < 512 || (k % min_k_block) != 0 ||
        (k % params.group_size) != 0) {
        return false;
    }
    if (w.shape(1) != (k / 32) * params.bits ||
        scales.shape(0) != n || scales.shape(1) != k / params.group_size ||
        biases.shape(0) != n || biases.shape(1) != k / params.group_size) {
        return false;
    }
    return true;
}

inline bool supports(const Array& x, const Array& w, const Array& scales, const Array& biases,
                     Quant params) {
    return x.ndim() == 2 && supports_layout(x, w, scales, biases, params, x.shape(0), x.shape(1));
}

inline constexpr const char* kHelpers = R"metal(
inline float4 prescale_q4(bfloat4 xb, thread float& sum) {
    #pragma clang fp reassociate(off)
    const float x0 = float(xb.x);
    const float x1 = float(xb.y);
    const float x2 = float(xb.z);
    const float x3 = float(xb.w);
    sum += x0 + x1 + x2 + x3;
    return float4(x0, x1 / 16.0f, x2 / 256.0f, x3 / 4096.0f);
}

inline float4 prescale_q8(bfloat4 xb, thread float& sum) {
    #pragma clang fp reassociate(off)
    const float4 f = float4(xb);
    sum += f.x;
    sum += f.y;
    sum += f.z;
    sum += f.w;
    return f;
}

inline void decode_q4_word(uint32_t word, thread float4& w_lo, thread float4& w_hi) {
    const uint16_t lo = uint16_t(word & 0xffffu);
    const uint16_t hi = uint16_t(word >> 16);
    w_lo = float4(float(lo & 0x000fu), float(lo & 0x00f0u),
                  float(lo & 0x0f00u), float(lo & 0xf000u));
    w_hi = float4(float(hi & 0x000fu), float(hi & 0x00f0u),
                  float(hi & 0x0f00u), float(hi & 0xf000u));
}

inline float4 decode_q8_word(uint32_t word) {
    const uchar4 wb = as_type<uchar4>(word);
    return float4(float(wb.x), float(wb.y), float(wb.z), float(wb.w));
}

inline float dot4_q4(float4 x, float4 w) {
    return (x.x * w.x + x.y * w.y + x.z * w.z + x.w * w.w);
}

inline void accum4_q8(float4 x, float4 w, thread float& acc) {
    acc += x.x * w.x;
    acc += x.y * w.y;
    acc += x.z * w.z;
    acc += x.w * w.w;
}
)metal";

// Zero-barrier streaming multi-row affine GEMV (RPS=1, TILE_R rows per tile).
inline Array launch_stream(const Array& x, const Array& w, const Array& scales,
                           const Array& biases, int bits, int gs, int fast, int sg, int tile_r) {
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_affine_gemv_stream",
        {"x", "w", "scales", "biases"},
        {"y"},
        R"metal(
        const int sg = int(simdgroup_index_in_threadgroup);
        const int lid = int(thread_index_in_simdgroup);
        const int base_row = int(threadgroup_position_in_grid.y) * SG + sg;
        if (base_row >= N_OUT) return;

        const int tile_idx = int(threadgroup_position_in_grid.z);
        const int first_l = tile_idx * TILE_R;
        const int active_l = min(TILE_R, W_LANES - first_l);

        constexpr int PACK_FACTOR = 32 / BITS;
        constexpr int PACKS_PER_THREAD = FAST ? 2 : 1;
        constexpr int VALUES_PER_THREAD = PACK_FACTOR * PACKS_PER_THREAD;
        constexpr int BLOCK_SIZE = VALUES_PER_THREAD * 32;
        constexpr int SCALE_STEP = GS / VALUES_PER_THREAD;
        constexpr int V4 = VALUES_PER_THREAD / 4;

        const int k_w = K_IN / PACK_FACTOR;
        const int k_g = K_IN / GS;
        const int k4 = K_IN / 4;

        const device packed_bfloat4* x4 = (const device packed_bfloat4*)x + size_t(first_l) * k4 + lid * V4;
        const device uint32_t* w_ptr = w + size_t(base_row) * k_w + lid * PACKS_PER_THREAD;
        auto s_ptr = scales + size_t(base_row) * k_g + (lid / SCALE_STEP);
        auto b_ptr = biases + size_t(base_row) * k_g + (lid / SCALE_STEP);

        float res[TILE_R];
        #pragma unroll
        for (int l = 0; l < TILE_R; ++l) {
            res[l] = 0.0f;
        }

        if (active_l == TILE_R) {
            for (int k = 0; k < K_IN; k += BLOCK_SIZE) {
                float4 wq[V4];
                if (BITS == 4) {
                    decode_q4_word(w_ptr[0], wq[0], wq[1]);
                    if (FAST) {
                        decode_q4_word(w_ptr[1], wq[2], wq[3]);
                    }
                } else {
                    wq[0] = decode_q8_word(w_ptr[0]);
                    if (FAST) {
                        wq[1] = decode_q8_word(w_ptr[1]);
                    }
                }
                const float s = float(s_ptr[0]);
                const float b = float(b_ptr[0]);
                #pragma unroll
                for (int l = 0; l < TILE_R; ++l) {
                    const device packed_bfloat4* xl = x4 + size_t(l) * k4;
                    float sum = 0.0f;
                    float acc = 0.0f;
                    if (BITS == 4) {
                        #pragma unroll
                        for (int v = 0; v < V4; ++v) {
                            const float4 xv = prescale_q4(bfloat4(xl[v]), sum);
                            acc += dot4_q4(xv, wq[v]);
                        }
                    } else {
                        #pragma unroll
                        for (int v = 0; v < V4; ++v) {
                            const float4 xv = prescale_q8(bfloat4(xl[v]), sum);
                            accum4_q8(xv, wq[v], acc);
                        }
                    }
                    {
                        #pragma clang fp reassociate(off)
                        #pragma clang fp contract(off)
                        res[l] += metal::fma(s, acc, sum * b);
                    }
                }
                w_ptr += 32 * PACKS_PER_THREAD;
                s_ptr += BLOCK_SIZE / GS;
                b_ptr += BLOCK_SIZE / GS;
                x4 += 32 * V4;
            }
        } else {
            for (int k = 0; k < K_IN; k += BLOCK_SIZE) {
                float4 wq[V4];
                if (BITS == 4) {
                    decode_q4_word(w_ptr[0], wq[0], wq[1]);
                    if (FAST) {
                        decode_q4_word(w_ptr[1], wq[2], wq[3]);
                    }
                } else {
                    wq[0] = decode_q8_word(w_ptr[0]);
                    if (FAST) {
                        wq[1] = decode_q8_word(w_ptr[1]);
                    }
                }
                const float s = float(s_ptr[0]);
                const float b = float(b_ptr[0]);
                #pragma unroll
                for (int l = 0; l < TILE_R; ++l) {
                    if (l >= active_l) continue;
                    const device packed_bfloat4* xl = x4 + size_t(l) * k4;
                    float sum = 0.0f;
                    float acc = 0.0f;
                    if (BITS == 4) {
                        #pragma unroll
                        for (int v = 0; v < V4; ++v) {
                            const float4 xv = prescale_q4(bfloat4(xl[v]), sum);
                            acc += dot4_q4(xv, wq[v]);
                        }
                    } else {
                        #pragma unroll
                        for (int v = 0; v < V4; ++v) {
                            const float4 xv = prescale_q8(bfloat4(xl[v]), sum);
                            accum4_q8(xv, wq[v], acc);
                        }
                    }
                    {
                        #pragma clang fp reassociate(off)
                        #pragma clang fp contract(off)
                        res[l] += metal::fma(s, acc, sum * b);
                    }
                }
                w_ptr += 32 * PACKS_PER_THREAD;
                s_ptr += BLOCK_SIZE / GS;
                b_ptr += BLOCK_SIZE / GS;
                x4 += 32 * V4;
            }
        }

        #pragma unroll
        for (int l = 0; l < TILE_R; ++l) {
            if (l < active_l) {
                const float v = simd_sum(res[l]);
                if (lid == 0) {
                    y[size_t(first_l + l) * N_OUT + base_row] = static_cast<bfloat16_t>(v);
                }
            }
        }
        )metal",
        kHelpers,
        true);

    const Array x_contig = x.flags().row_contiguous ? x : mx::contiguous(x);
    const int lanes = x_contig.shape(0);
    const int k = x_contig.shape(1);
    const int n = w.shape(0);
    const int tg_y = (n + sg - 1) / sg;
    const int n_tiles = (lanes + tile_r - 1) / tile_r;
    ++calls;
    return kernel(
        {x_contig, w, scales, biases},
        {{lanes, n}},
        {mx::bfloat16},
        {32u, static_cast<uint32_t>(tg_y * sg), static_cast<uint32_t>(n_tiles)},
        {32u, static_cast<uint32_t>(sg), 1u},
        {{"BITS", bits}, {"GS", gs}, {"FAST", fast}, {"SG", sg}, {"TILE_R", tile_r},
         {"W_LANES", lanes}, {"K_IN", k}, {"N_OUT", n}},
        std::nullopt,
        false,
        {})[0];
}

// 2D-blocked zero-barrier tiled kernel: amortizes x prescaling across RPS
// output rows AND weight decode/loads across TILE_R input rows.
inline Array launch_tiled_2d(const Array& x, const Array& w, const Array& scales,
                             const Array& biases, int bits, int gs, int fast,
                             int sg, int rps, int tile_r, int groups = 1,
                             bool grouped_input = false) {
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_affine_gemv_tiled2d",
        {"x", "w", "scales", "biases"},
        {"y"},
        R"metal(
        const int sg = int(simdgroup_index_in_threadgroup);
        const int lid = int(thread_index_in_simdgroup);
        const int base_row = int(threadgroup_position_in_grid.y) * (SG * RPS) + sg * RPS;
        if (base_row >= N_OUT) return;

        const int n_tiles = (W_LANES + TILE_R - 1) / TILE_R;
        const int grid_z = int(threadgroup_position_in_grid.z);
        const int group = GROUPS == 1 ? 0 : grid_z / n_tiles;
        const int tile_idx = GROUPS == 1 ? grid_z : grid_z % n_tiles;
        const int first_l = tile_idx * TILE_R;
        const int active_l = min(TILE_R, W_LANES - first_l);

        constexpr int PACK_FACTOR = 32 / BITS;
        constexpr int PACKS_PER_THREAD = FAST ? 2 : 1;
        constexpr int VALUES_PER_THREAD = PACK_FACTOR * PACKS_PER_THREAD;
        constexpr int BLOCK_SIZE = VALUES_PER_THREAD * 32;
        constexpr int SCALE_STEP = GS / VALUES_PER_THREAD;
        constexpr int V4 = VALUES_PER_THREAD / 4;

        const int k_w = K_IN / PACK_FACTOR;
        const int k_g = K_IN / GS;
        const int k4 = K_IN / 4;

        const size_t x_lane_stride = size_t(GROUPED_INPUT ? 1 : GROUPS) * k4;
        const size_t x_group_stride = size_t(GROUPED_INPUT ? W_LANES : 1) * k4;
        const size_t weight_row = size_t(group) * N_OUT + base_row;
        const device packed_bfloat4* x4 = (const device packed_bfloat4*)x +
            group * x_group_stride + first_l * x_lane_stride + lid * V4;
        const device uint32_t* w_ptr = w + weight_row * k_w + lid * PACKS_PER_THREAD;
        auto s_ptr = scales + weight_row * k_g + (lid / SCALE_STEP);
        auto b_ptr = biases + weight_row * k_g + (lid / SCALE_STEP);

        float res[RPS][TILE_R];
        #pragma unroll
        for (int r = 0; r < RPS; ++r) {
            #pragma unroll
            for (int l = 0; l < TILE_R; ++l) {
                res[r][l] = 0.0f;
            }
        }

        const int valid_rows = min(RPS, N_OUT - base_row);
        if (valid_rows == RPS && active_l == TILE_R) {
            for (int k = 0; k < K_IN; k += BLOCK_SIZE) {
                float4 xv[TILE_R][V4];
                float xsum[TILE_R];
                #pragma unroll
                for (int l = 0; l < TILE_R; ++l) {
                    const device packed_bfloat4* xl = x4 + l * x_lane_stride;
                    float sum = 0.0f;
                    #pragma unroll
                    for (int v = 0; v < V4; ++v) {
                        xv[l][v] = (BITS == 4) ? prescale_q4(bfloat4(xl[v]), sum)
                                               : prescale_q8(bfloat4(xl[v]), sum);
                    }
                    xsum[l] = sum;
                }
                #pragma unroll
                for (int r = 0; r < RPS; ++r) {
                    const device uint32_t* wr = w_ptr + size_t(r) * k_w;
                    float4 wq[V4];
                    if (BITS == 4) {
                        decode_q4_word(wr[0], wq[0], wq[1]);
                        if (FAST) {
                            decode_q4_word(wr[1], wq[2], wq[3]);
                        }
                    } else {
                        wq[0] = decode_q8_word(wr[0]);
                        if (FAST) {
                            wq[1] = decode_q8_word(wr[1]);
                        }
                    }
                    const float s = float(s_ptr[size_t(r) * k_g]);
                    const float b = float(b_ptr[size_t(r) * k_g]);
                    #pragma unroll
                    for (int l = 0; l < TILE_R; ++l) {
                        float acc = 0.0f;
                        if (BITS == 4) {
                            #pragma unroll
                            for (int v = 0; v < V4; ++v) {
                                acc += dot4_q4(xv[l][v], wq[v]);
                            }
                        } else {
                            #pragma unroll
                            for (int v = 0; v < V4; ++v) {
                                accum4_q8(xv[l][v], wq[v], acc);
                            }
                        }
                        {
                            #pragma clang fp reassociate(off)
                            #pragma clang fp contract(off)
                            res[r][l] += metal::fma(s, acc, xsum[l] * b);
                        }
                    }
                }
                w_ptr += 32 * PACKS_PER_THREAD;
                s_ptr += BLOCK_SIZE / GS;
                b_ptr += BLOCK_SIZE / GS;
                x4 += 32 * V4;
            }
        } else {
            for (int k = 0; k < K_IN; k += BLOCK_SIZE) {
                float4 xv[TILE_R][V4];
                float xsum[TILE_R];
                for (int l = 0; l < active_l; ++l) {
                    const device packed_bfloat4* xl = x4 + l * x_lane_stride;
                    float sum = 0.0f;
                    #pragma unroll
                    for (int v = 0; v < V4; ++v) {
                        xv[l][v] = (BITS == 4) ? prescale_q4(bfloat4(xl[v]), sum)
                                               : prescale_q8(bfloat4(xl[v]), sum);
                    }
                    xsum[l] = sum;
                }
                for (int r = 0; r < valid_rows; ++r) {
                    const device uint32_t* wr = w_ptr + size_t(r) * k_w;
                    float4 wq[V4];
                    if (BITS == 4) {
                        decode_q4_word(wr[0], wq[0], wq[1]);
                        if (FAST) {
                            decode_q4_word(wr[1], wq[2], wq[3]);
                        }
                    } else {
                        wq[0] = decode_q8_word(wr[0]);
                        if (FAST) {
                            wq[1] = decode_q8_word(wr[1]);
                        }
                    }
                    const float s = float(s_ptr[size_t(r) * k_g]);
                    const float b = float(b_ptr[size_t(r) * k_g]);
                    for (int l = 0; l < active_l; ++l) {
                        float acc = 0.0f;
                        if (BITS == 4) {
                            #pragma unroll
                            for (int v = 0; v < V4; ++v) {
                                acc += dot4_q4(xv[l][v], wq[v]);
                            }
                        } else {
                            #pragma unroll
                            for (int v = 0; v < V4; ++v) {
                                accum4_q8(xv[l][v], wq[v], acc);
                            }
                        }
                        {
                            #pragma clang fp reassociate(off)
                            #pragma clang fp contract(off)
                            res[r][l] += metal::fma(s, acc, xsum[l] * b);
                        }
                    }
                }
                w_ptr += 32 * PACKS_PER_THREAD;
                s_ptr += BLOCK_SIZE / GS;
                b_ptr += BLOCK_SIZE / GS;
                x4 += 32 * V4;
            }
        }

        #pragma unroll
        for (int r = 0; r < RPS; ++r) {
            #pragma unroll
            for (int l = 0; l < TILE_R; ++l) {
                if (r < valid_rows && l < active_l) {
                    const float v = simd_sum(res[r][l]);
                    if (lid == 0) {
                        y[size_t(first_l + l) * GROUPS * N_OUT + weight_row + r] = static_cast<bfloat16_t>(v);
                    }
                }
            }
        }
        )metal",
        kHelpers,
        true);

    const Array x_contig = x.flags().row_contiguous ? x : mx::contiguous(x);
    const int lanes = x_contig.shape(grouped_input ? 1 : 0);
    const int k = x_contig.shape(-1);
    const int n = w.shape(0) / groups;
    const int rows_per_tg = sg * rps;
    const int tg_y = (n + rows_per_tg - 1) / rows_per_tg;
    const int n_tiles = (lanes + tile_r - 1) / tile_r;
    if (x.ndim() == 3) {
        ++grouped_calls;
    } else {
        ++calls;
    }
    return kernel(
        {x_contig, w, scales, biases},
        {{lanes, w.shape(0)}},
        {mx::bfloat16},
        {32u, static_cast<uint32_t>(tg_y * sg), static_cast<uint32_t>(n_tiles * groups)},
        {32u, static_cast<uint32_t>(sg), 1u},
        {{"BITS", bits}, {"GS", gs}, {"FAST", fast}, {"SG", sg}, {"RPS", rps},
         {"TILE_R", tile_r}, {"W_LANES", lanes}, {"K_IN", k}, {"N_OUT", n}, {"GROUPS", groups},
         {"GROUPED_INPUT", grouped_input ? 1 : 0}},
        std::nullopt,
        false,
        {})[0];
}

inline int pick_stream_tile(int lanes) {
    if (lanes <= 8) return lanes;
    if (lanes % 8 == 0) return 8;
    if (lanes % 6 == 0) return 6;
    if (lanes % 4 == 0) return 4;
    return 8;
}

// Keep the stock M=1 reduction while sharing a decoded weight tile across lanes.
template<int Bits, int Group>
inline Array launch_grouped_dynamic(const Array& x, const Array& w, const Array& scales,
                                    const Array& biases, int groups, bool grouped_input, bool dense = false) {
    static const auto kernel = [] {
        std::string header = std::string("#define ROW_EXACT_UNROLL\n") + omlx_row_exact_qmv::header;
        const auto set = [&header](std::string_view key, int value) {
            header.replace(header.find(key), key.size(), std::to_string(value));
        };
        set("__BITS__", Bits);
        set("__GS__", Group);
        set("__FAST__", 1);
        return vf::metal_kernel("vf_dsv41_affine_grouped_dynamic_b" +
            std::to_string(Bits) + "_g" + std::to_string(Group),
            {"x", "w", "scales", "biases", "layout"}, {"y"}, R"metal(
            #pragma clang fp reassociate(off) contract(off)
            constexpr int TILE = 4;
            constexpr int RPS = 2;
            constexpr int K_BYTES = K * BITS / 8;
            constexpr int K_GROUPS = K / GS;
            constexpr int THREAD_BYTES = PACKS_PER_THREAD * BYTES_PER_PACK;
            const uint lanes = layout[0];
            const uint tiles = (lanes + TILE - 1) / TILE;
            const uint z = threadgroup_position_in_grid.z;
            const uint group = z / tiles;
            const uint first = (z % tiles) * TILE;
            const uint active = min(uint(TILE), lanes - first);
            const uint lid = thread_index_in_simdgroup;
            const uint row = threadgroup_position_in_grid.y * 4 + simdgroup_index_in_threadgroup * RPS;
            if (row >= N) return;
            const uint valid = min(uint(RPS), N - row);
            const size_t row0 = size_t(group) * N + row;
            const size_t lane_stride = size_t(GROUP_MAJOR ? 1 : GROUPS) * K;
            const size_t first_x = (GROUP_MAJOR ? size_t(group) * lanes + first :
                                    size_t(first) * GROUPS + group) * K;
            const device bfloat* xp = x + first_x + lid * VALUES_PER_THREAD;
            const device uint8_t* wp = (const device uint8_t*)w + row0 * K_BYTES + lid * THREAD_BYTES;
            const size_t scale0 = row0 * K_GROUPS + lid / SCALE_STEP_PER_THREAD;
            float acc[RPS][TILE] = {};
            for (int k = 0; k < K; k += BLOCK_SIZE) {
                float xs[TILE][VALUES_PER_THREAD];
                float sums[TILE];
                #pragma unroll
                for (uint l = 0; l < TILE; ++l) {
                    if (l < active) sums[l] = load_vector(xp + l * lane_stride, xs[l]);
                }
                #pragma unroll
                for (uint r = 0; r < RPS; ++r) {
                    if (r >= valid) break;
                    float decoded[W_TERMS];
                    decode_w(wp + r * K_BYTES, decoded);
                    const float s = scales[scale0 + r * K_GROUPS + k / GS];
                    const float b = biases[scale0 + r * K_GROUPS + k / GS];
                    #pragma unroll
                    for (uint l = 0; l < TILE; ++l) {
                        if (l < active) acc[r][l] += fma(s, wdot(decoded, xs[l]), sums[l] * b);
                    }
                }
                xp += BLOCK_SIZE;
                wp += SIMD_SIZE * THREAD_BYTES;
            }
            #pragma unroll
            for (uint r = 0; r < RPS; ++r) {
                #pragma unroll
                for (uint l = 0; l < TILE; ++l) {
                    if (r < valid && l < active) {
                        const float value = simd_sum(acc[r][l]);
                        if (lid == 0) y[size_t(first + l) * GROUPS * N + row0 + r] = bfloat(value);
                    }
                }
            }
            )metal", header, true);
    }();
    const int lanes = x.shape(grouped_input ? 1 : 0);
    const int n = w.shape(0) / groups;
    const Array layout({lanes, 0, 0, 0, 0, 0, 0, 0}, mx::uint32);
    if (dense) {
        ++calls;
    } else {
        ++grouped_calls;
    }
    return kernel({x, w, scales, biases, layout}, {{lanes, w.shape(0)}}, {mx::bfloat16},
                  {32, static_cast<uint32_t>(2 * ((n + 3) / 4)),
                   static_cast<uint32_t>(groups * ((lanes + 3) / 4))}, {32, 2, 1},
                  {{"K", x.shape(2)}, {"N", n}, {"GROUPS", groups},
                   {"GROUP_MAJOR", grouped_input ? 1 : 0}},
                  std::nullopt, false, {})[0];
}

template<int Group>
inline Array dispatch_grouped_dynamic(const Array& x, const Array& w, const Array& scales,
                                      const Array& biases, int bits, int groups, bool grouped_input,
                                      bool dense = false) {
    switch (bits) {
        case 5: return launch_grouped_dynamic<5, Group>(x, w, scales, biases, groups, grouped_input, dense);
        case 6: return launch_grouped_dynamic<6, Group>(x, w, scales, biases, groups, grouped_input, dense);
        default: return launch_grouped_dynamic<8, Group>(x, w, scales, biases, groups, grouped_input);
    }
}

inline bool measured_grouped_width(Quant params, int lanes) {
    switch (params.bits) {
        case 3: return params.group_size == 128 && lanes == 2;
        case 6: return lanes >= 3 && lanes != 5;
        case 8: return lanes != 5;
        default: return false;
    }
}

// Set VESPERFORGE_DSV41_WOA_GROUPED_AFFINE=0 to use stock grouped quantized matmul.
inline std::optional<Array> project_grouped_wgn(
    const Array& x, const Array& w, const Array& scales, const Array& biases,
    Quant params, int o_groups, int o_lora_rank, bool grouped_input = false) {
    const char* env = std::getenv("VESPERFORGE_DSV41_WOA_GROUPED_AFFINE");
    if ((env && std::strcmp(env, "0") == 0) || x.ndim() != 3 ||
        o_groups <= 0 || o_lora_rank <= 0 || x.shape(grouped_input ? 0 : 1) != o_groups ||
        !x.flags().row_contiguous || x.size() < 8 || w.size() < 8 ||
        scales.size() < 8 || biases.size() < 8 ||
        x.offset() % 4 || w.offset() % 4 || scales.offset() % 4 || biases.offset() % 4) {
        return std::nullopt;
    }
    const int lanes = x.shape(grouped_input ? 1 : 0);
    // Only share weights at widths that improve this projection.
    const bool legacy_width = (params.bits == 4 && lanes == 2) ||
        (params.bits == 8 &&
         ((lanes >= 2 && lanes <= 4) || lanes == 6 || lanes == 8 || lanes == 12 || lanes == 15));
    const int k = x.shape(2);
    if (!supports_layout(x, w, scales, biases, params, lanes, k, true) ||
        w.shape(0) != int64_t(o_groups) * o_lora_rank) {
        return std::nullopt;
    }
    if (!legacy_width) {
        if (o_groups != 8 || o_lora_rank != 512 || k != 2048 ||
            !measured_grouped_width(params, lanes)) {
            return std::nullopt;
        }
        switch (params.group_size) {
            case 32: return dispatch_grouped_dynamic<32>(
                x, w, scales, biases, params.bits, o_groups, grouped_input);
            case 64: return dispatch_grouped_dynamic<64>(
                x, w, scales, biases, params.bits, o_groups, grouped_input);
            default:
                if (params.bits == 3) {
                    return launch_grouped_dynamic<3, 128>(
                        x, w, scales, biases, o_groups, grouped_input);
                }
                return dispatch_grouped_dynamic<128>(
                    x, w, scales, biases, params.bits, o_groups, grouped_input);
        }
    }
    const int fast = fast_flag_for(k, params.bits);
    const int rps = params.bits == 4 ? 4 : 2;
    const int tile_r = lanes == 15 ? 5 : lanes == 6 ? 3 : std::min(lanes, 4);
    return launch_tiled_2d(x, w, scales, biases, params.bits, params.group_size, fast,
                           2, rps, tile_r, o_groups, grouped_input);
}

// Keep the stock path at widths and geometries where sharing weights did not win.
inline bool qualified_wide_grouped_2d(Quant params, int n, int k, int lanes) {
    if (lanes < 33 || lanes > 64) return false;
    if (n == 129280 && k == 5120) return params.bits == 5 || params.bits == 6;
    if (params.bits != 6) return false;
    if (n == 5120 && k == 4096) return true;
    if (n == 1536 && k == 5120) return params.group_size != 128 || lanes >= 36;
    // Only the measured widths qualify for the remaining dense projections.
    const bool measured = lanes == 33 || lanes == 36 || lanes == 40 ||
                          lanes == 48 || lanes == 56 || lanes == 64;
    if (measured) {
        if ((n == 5120 && k == 8192) || (n == 32768 && k == 1280) ||
            (n == 2304 && k == 5120)) return true;
        if (n == 5120 && k == 2304) return params.group_size != 32 || lanes != 33;
        if (n == 1280 && k == 5120) {
            return !(params.group_size == 64 && lanes == 56) &&
                   !(params.group_size == 128 && lanes == 33);
        }
        if (n == 512 && k == 5120) return params.group_size == 64 || lanes != 33;
    }
    return n == 4096 && k == 512 && lanes >= 36;
}

inline bool qualified_additional_6bit_dense(Quant params, int n, int k, int lanes) {
    if (params.bits != 6 || lanes < 33 || lanes > 64) return false;
    // Each mask adds measured widths. Bit zero represents 33 lanes.
    static constexpr struct {
        int n, k;
        uint32_t widths[3];
    } additional[] = {
        {512, 5120, {0x7e7f7f74u, 0x7f7f5c32u, 0x7c7f7766u}},
        {1280, 5120, {0x7f377a72u, 0x71393876u, 0x3f5f7f76u}},
        {1536, 5120, {0x00000000u, 0x00000000u, 0x00000006u}},
        {2304, 5120, {0x7f5f5f76u, 0x7f7f3f56u, 0x7f7f3f76u}},
        {4096, 512, {0x00000005u, 0x00000007u, 0x00000007u}},
        {5120, 2304, {0x6f577f76u, 0x7f7b6f66u, 0x7f7f7f76u}},
        {5120, 8192, {0x7f7f7f76u, 0x7f7f6f76u, 0x7f7f7f76u}},
        {32768, 1280, {0x7f7f7f76u, 0x7f7f7f76u, 0x5f7f5f52u}},
    };
    const int group = params.group_size == 32 ? 0 : params.group_size == 64 ? 1 :
                      params.group_size == 128 ? 2 : -1;
    if (group < 0) return false;
    for (const auto& spec : additional) {
        if (n == spec.n && k == spec.k) {
            return (spec.widths[group] & (uint32_t{1} << (lanes - 33))) != 0;
        }
    }
    return false;
}

inline std::optional<Array> project(const Array& x, const Array& w, const Array& scales,
                                    const Array& biases, Quant params) {
    if (params.bits == 5 || params.bits == 6) {
        if (x.ndim() != 2 || w.ndim() != 2) return std::nullopt;
        const int lanes = x.shape(0), k = x.shape(1), n = w.shape(0);
        if ((!qualified_wide_grouped_2d(params, n, k, lanes) &&
             !qualified_additional_6bit_dense(params, n, k, lanes)) ||
            !supports_layout(x, w, scales, biases, params, lanes, k, false, true) ||
            k % (params.bits == 5 ? 512 : 256) || n % 8 ||
            w.size() < 8 || scales.size() < 8 || biases.size() < 8 || w.offset() % 4) {
            return std::nullopt;
        }
        const Array x_contig = x.flags().row_contiguous ? x : mx::contiguous(x);
        if (x_contig.size() < 8) return std::nullopt;
        const auto grouped = mx::reshape(x_contig, {lanes, 1, k});
        switch (params.group_size) {
            case 32: return dispatch_grouped_dynamic<32>(grouped, w, scales, biases, params.bits, 1, false, true);
            case 64: return dispatch_grouped_dynamic<64>(grouped, w, scales, biases, params.bits, 1, false, true);
            default: return dispatch_grouped_dynamic<128>(grouped, w, scales, biases, params.bits, 1, false, true);
        }
    }
    if (!supports(x, w, scales, biases, params)) {
        return std::nullopt;
    }
    const int lanes = x.shape(0);
    const int k = x.shape(1);
    const int n = w.shape(0);
    const int fast = fast_flag_for(k, params.bits);
    // For wide g64 Q8 decode, share activation prescaling across two output rows.
    if (params.bits == 8 && params.group_size == 64 && fast == 1 && n >= 1024) {
        const bool wide = lanes == 32 || (lanes == 16 && n <= 5120);
        if (wide) {
            return launch_tiled_2d(x, w, scales, biases, params.bits, params.group_size, fast,
                                   8, 2, std::min(lanes, 4));
        }
    }
    if (params.bits == 4 && fast == 1) {
        if (lanes == 5 && n >= 2048) {
            return launch_stream(x, w, scales, biases, params.bits, params.group_size, fast, 4, 5);
        }
        // 4-bit FAST=1 (V4=4) is FP32 ALU-bound at high R: amortize x prescaling
        // across RPS=4 output rows and weight decode across TILE_R=2 input rows.
        const int rps = (n >= 256) ? 4 : 2;
        const int sg = (n >= 256) ? 2 : 1;
        return launch_tiled_2d(x, w, scales, biases, params.bits, params.group_size, fast,
                               sg, rps, 2);
    }
    if (lanes <= 4) {
        const int rps = (n >= 128) ? 2 : 1;
        const int sg = (lanes >= 3 && n >= 8192) ? 4 : ((n >= 128) ? 2 : 1);
        return launch_tiled_2d(x, w, scales, biases, params.bits, params.group_size, fast,
                               sg, rps, lanes);
    }
    // Share prescaling across two output rows for the Q8 head and three-tap projection.
    const bool q8_g64 = params.bits == 8 && params.group_size == 64;
    const bool head = q8_g64 && k == 5120 && n == 129280;
    const bool tap_proj = q8_g64 && k == 15360 && n == 5120;
    const bool q4_tiled = params.bits == 4 && fast == 0 && n >= 1024;
    if (lanes == 5 &&
        (head || tap_proj || q4_tiled ||
         (params.bits == 8 && fast == 1 && k <= 4096 && (n >= 5120 || n == 128)))) {
        return launch_tiled_2d(x, w, scales, biases, params.bits, params.group_size, fast,
                               4, 2, 5);
    }
    if (lanes == 6 && (head || q4_tiled)) {
        return launch_tiled_2d(x, w, scales, biases, params.bits, params.group_size, fast,
                               2, 2, 3);
    }
    if (lanes == 8 && q4_tiled && n <= 8192) {
        return launch_tiled_2d(x, w, scales, biases, params.bits, params.group_size, fast,
                               4, 2, 4);
    }
    const int sg = (n >= 256) ? 4 : 2;
    const int tile_r = pick_stream_tile(lanes);
    return launch_stream(x, w, scales, biases, params.bits, params.group_size, fast, sg, tile_r);
}

inline thread_local uint64_t q8_compressor_calls = 0;
inline thread_local uint64_t f32_pair_gen_calls = 0;

// The 5120 -> 512 compressor uses the same 32-lane GEMV reduction for each
// exact row. Dequantize in BF16 before the FP32 dot, just as MLX does.
inline std::optional<std::pair<Array, Array>> project_f32_pair(
    const Array& x, const Weights& weights, const std::string& kv, const std::string& gate, bool exact_lanes) {
    constexpr int k = 5120;
    constexpr int n = 512;
    const auto supported = [&](const std::string& key) {
        if (!weights.has(key + ".weight") || !weights.has(key + ".scales") ||
            !weights.has(key + ".biases") || !weights.affine(key) ||
            weights.trellis_linear(key) || weights.global_scale(key)) {
            return false;
        }
        const auto q = weights.quant(key);
        if ((q.bits < 2 || q.bits == 7 || q.bits > 8) ||
            (q.group_size != 32 && q.group_size != 64 && q.group_size != 128) ||
            (k * q.bits) % 32 != 0 || (k % q.group_size) != 0) {
            return false;
        }
        const auto& w = weights.get(key + ".weight");
        const auto& sc = weights.get(key + ".scales");
        const auto& bi = weights.get(key + ".biases");
        return w.dtype() == mx::uint32 && w.shape() == mx::Shape{n, (k * q.bits) / 32} &&
               sc.dtype() == mx::bfloat16 && sc.shape() == mx::Shape{n, k / q.group_size} &&
               bi.dtype() == mx::bfloat16 && bi.shape() == sc.shape() &&
               w.flags().row_contiguous && sc.flags().row_contiguous && bi.flags().row_contiguous;
    };
    if (x.ndim() != 2 || x.dtype() != mx::bfloat16 || x.shape(1) != k ||
        x.shape(0) < 1 || x.shape(0) > 16 || (!exact_lanes && x.shape(0) != 1) ||
        !enabled() || mx::default_device() != mx::Device::gpu || !supported(kv) || !supported(gate)) {
        return std::nullopt;
    }
    const auto qk = weights.quant(kv);
    const auto qg = weights.quant(gate);
    if (qk.bits != qg.bits || qk.group_size != qg.group_size) {
        return std::nullopt;
    }
    const int rows = x.shape(0);
    if (qk.bits == 8 && qk.group_size == 64) {
        static const auto kernel = vf::metal_kernel(
            "vf_dsv41_affine_q8_f32_gemv_pair",
            {"x", "wk", "sk", "bk", "wg", "sg", "bg"}, {"kv", "scores"},
            R"metal(
            const bool gate = threadgroup_position_in_grid.z != 0;
            const device uint* w = gate ? wg : wk;
            const device bfloat* scales = gate ? sg : sk;
            const device bfloat* biases = gate ? bg : bk;
            device float* out = gate ? scores : kv;
            const int lid = thread_index_in_simdgroup;
            const int row = threadgroup_position_in_grid.x * 8 + simdgroup_index_in_threadgroup * 2;
            float acc[2][ROWS] = {};
            for (int k4 = lid; k4 < K / 4; k4 += 32) {
                float4 xv[ROWS];
                #pragma unroll
                for (int l = 0; l < ROWS; ++l) {
                    xv[l] = float4(((const device packed_bfloat4*)x)[l * (K / 4) + k4]);
                }
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int i = (row + r) * (K / 4) + k4;
                    const uchar4 q = as_type<uchar4>(w[i]);
                    const bfloat sc = scales[i / 16];
                    const bfloat bi = biases[i / 16];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const bfloat wb = sc * static_cast<bfloat>(q[j]) + bi;
                        #pragma unroll
                        for (int l = 0; l < ROWS; ++l) {
                            acc[r][l] += float(wb) * xv[l][j];
                        }
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                #pragma unroll
                for (int l = 0; l < ROWS; ++l) {
                    #pragma unroll
                    for (ushort d = 16; d >= 1; d >>= 1) {
                        acc[r][l] += simd_shuffle_down(acc[r][l], d);
                    }
                    if (lid == 0) out[l * N + row + r] = acc[r][l];
                }
            }
            )metal", "", true);
        ++q8_compressor_calls;
        auto out = kernel(
            {x, weights.get(kv + ".weight"), weights.get(kv + ".scales"), weights.get(kv + ".biases"),
             weights.get(gate + ".weight"), weights.get(gate + ".scales"), weights.get(gate + ".biases")},
            {{rows, n}, {rows, n}}, {mx::float32, mx::float32},
            {n / 8 * 128, 1, 2}, {128, 1, 1}, {{"K", k}, {"N", n}, {"ROWS", rows}},
            std::nullopt, false, {});
        return std::pair{std::move(out[0]), std::move(out[1])};
    }

    static const auto gen_kernel = vf::metal_kernel(
        "vf_dsv41_affine_f32_gemv_pair_gen",
        {"x", "wk", "sk", "bk", "wg", "sg", "bg"}, {"kv", "scores"},
        R"metal(
        const bool is_gate = threadgroup_position_in_grid.z != 0;
        const device uint* w = is_gate ? wg : wk;
        const device bfloat* scales = is_gate ? sg : sk;
        const device bfloat* biases = is_gate ? bg : bk;
        device float* out = is_gate ? scores : kv;
        const int lid = int(thread_index_in_simdgroup);
        const int row = int(threadgroup_position_in_grid.y) * 8 + int(simdgroup_index_in_threadgroup) * 2;
        if (row >= N) return;
        const device uint8_t* wb_all = (const device uint8_t*)w;
        constexpr size_t K4 = size_t(K / 4);
        constexpr size_t ROW_BYTES = (size_t(K) * size_t(BITS)) / 8;
        constexpr size_t ROW_GROUPS = size_t(K / GS);
        float acc[2][ROWS] = {};
        for (int k4 = lid; k4 < K / 4; k4 += 32) {
            float4 xv[ROWS];
            #pragma unroll
            for (int l = 0; l < ROWS; ++l) {
                xv[l] = float4(((const device packed_bfloat4*)x)[size_t(l) * K4 + size_t(k4)]);
            }
            const size_t g_col = size_t((k4 * 4) / GS);
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const size_t rr = size_t(row + r);
                const bfloat sc = scales[rr * ROW_GROUPS + g_col];
                const bfloat bi = biases[rr * ROW_GROUPS + g_col];
                uint q[4];
                if (BITS == 8) {
                    const uchar4 u = as_type<uchar4>(w[rr * K4 + size_t(k4)]);
                    q[0] = u[0]; q[1] = u[1]; q[2] = u[2]; q[3] = u[3];
                } else if (BITS == 4) {
                    const uint16_t u = ((const device uint16_t*)w)[rr * K4 + size_t(k4)];
                    q[0] = u & 0xfu;
                    q[1] = (u >> 4) & 0xfu;
                    q[2] = (u >> 8) & 0xfu;
                    q[3] = (u >> 12) & 0xfu;
                } else if (BITS == 2) {
                    const uint u = wb_all[rr * ROW_BYTES + size_t(k4)];
                    q[0] = u & 3u;
                    q[1] = (u >> 2) & 3u;
                    q[2] = (u >> 4) & 3u;
                    q[3] = (u >> 6) & 3u;
                } else if (BITS == 3) {
                    const device uint8_t* p = wb_all + rr * ROW_BYTES + size_t(k4 >> 1) * 3;
                    const uint packed = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16);
                    const uint u = packed >> ((k4 & 1) * 12);
                    q[0] = u & 7u;
                    q[1] = (u >> 3) & 7u;
                    q[2] = (u >> 6) & 7u;
                    q[3] = (u >> 9) & 7u;
                } else if (BITS == 6) {
                    const device uint8_t* p = wb_all + rr * ROW_BYTES + size_t(k4) * 3;
                    const uint v = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16);
                    q[0] = v & 0x3fu;
                    q[1] = (v >> 6) & 0x3fu;
                    q[2] = (v >> 12) & 0x3fu;
                    q[3] = (v >> 18) & 0x3fu;
                } else {
                    const device uint8_t* p = wb_all + rr * ROW_BYTES + size_t(k4 >> 1) * 5;
                    if ((k4 & 1) == 0) {
                        const uint v = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16);
                        q[0] = v & 0x1fu;
                        q[1] = (v >> 5) & 0x1fu;
                        q[2] = (v >> 10) & 0x1fu;
                        q[3] = (v >> 15) & 0x1fu;
                    } else {
                        const uint v = uint(p[2]) | (uint(p[3]) << 8) | (uint(p[4]) << 16);
                        q[0] = (v >> 4) & 0x1fu;
                        q[1] = (v >> 9) & 0x1fu;
                        q[2] = (v >> 14) & 0x1fu;
                        q[3] = (v >> 19) & 0x1fu;
                    }
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const bfloat wbf = sc * static_cast<bfloat>(q[j]) + bi;
                    #pragma unroll
                    for (int l = 0; l < ROWS; ++l) {
                        acc[r][l] += float(wbf) * xv[l][j];
                    }
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            #pragma unroll
            for (int l = 0; l < ROWS; ++l) {
                #pragma unroll
                for (ushort d = 16; d >= 1; d >>= 1) {
                    acc[r][l] += simd_shuffle_down(acc[r][l], d);
                }
                if (lid == 0) out[size_t(l) * size_t(N) + size_t(row + r)] = acc[r][l];
            }
        }
        )metal", "", true);
    ++f32_pair_gen_calls;
    auto out = gen_kernel(
        {x, weights.get(kv + ".weight"), weights.get(kv + ".scales"), weights.get(kv + ".biases"),
         weights.get(gate + ".weight"), weights.get(gate + ".scales"), weights.get(gate + ".biases")},
        {{rows, n}, {rows, n}}, {mx::float32, mx::float32},
        {128, n / 8, 2}, {128, 1, 1},
        {{"K", k}, {"N", n}, {"ROWS", rows}, {"BITS", qk.bits}, {"GS", qk.group_size}},
        std::nullopt, false, {});
    return std::pair{std::move(out[0]), std::move(out[1])};
}

}  // namespace vf::dsv41::affine_gemv
