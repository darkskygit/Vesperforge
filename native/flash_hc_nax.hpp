#pragma once

#include "metal_kernel.hpp"
#include "flash_prefill_moe.hpp"

namespace vf::flash_hc_nax {

inline std::string up_mix_source(const char* before, const char* load_right) {
    return std::string("\n") + before + R"metal(        using namespace mlx::steel;
        constexpr int tile = 32;
        constexpr int groups = 4;
        const int rows = size[0];
        const int row = threadgroup_position_in_grid.y * tile;
        const int col = threadgroup_position_in_grid.x * tile;
        const uint group = simdgroup_index_in_threadgroup;
        const int weight_col = col + group * H;
        const short2 coord = BaseNAXFrag::get_coord();

        NAXTile<float, 2, 2> sum;
        sum.clear();
        for (int k = 0; k < K; k += tile) {
            NAXTile<T, 2, 2> left;
            if (row + tile <= rows) {
                left.load(input + size_t(row) * size_t(K) + size_t(k), K);
            } else {
                left.load_safe(input + size_t(row) * size_t(K) + size_t(k), K, short2(tile, rows - row));
            }
)metal" + load_right + R"metal(            tile_matmad_nax(sum, left, metal::bool_constant<false>{},
                            right, metal::bool_constant<true>{});
        }

        threadgroup T products[groups * tile * tile];
        for (short m = 0; m < 2; ++m) {
            for (short n = 0; n < 2; ++n) {
                for (short h = 0; h < 2; ++h) {
                    const int r = m * 16 + h * 8 + coord.y;
                    const int c = n * 16 + coord.x;
                    if (row + r < rows) {
                        for (short j = 0; j < 4; ++j) {
                            const T projected = T(sum.frag_at(m, n)[h * 4 + j]);
                            const T tail = T(1) / (T(1) + metal::precise::exp(metal::abs(projected)));
                            const T gate = projected < T(0) ? tail : T(1) - tail;
                            products[group * tile * tile + r * tile + c + j] =
                                gate * normed[size_t(row + r) * size_t(groups * H) + size_t(weight_col + c + j)];
                        }
                    }
                }
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        for (int e = thread_index_in_threadgroup; e < tile * tile; e += groups * 32) {
            const int r = row + e / tile;
            if (r < rows) {
                const T a = products[e];
                const T b = products[tile * tile + e];
                const T c = products[2 * tile * tile + e];
                const T d = products[3 * tile * tile + e];
                const float total = (((0.0f + float(a)) + float(b)) + float(c)) + float(d);
                T result;
                if (MODE == 1) {
                    result = T((((T(0) + a) + b) + c) + d) * T(0.25f);
                } else if (MODE == 2) {
                    result = T(total) * T(0.25f);
                } else {
                    result = T(total * 0.25f);
                }
                out[size_t(r) * size_t(H) + size_t(col + e % tile)] = result;
            }
        }
        )metal";
}

inline Array up_mix(const Array& input, const Array& normed, const Array& weight,
                    const Array& scale, const Array& bias, int group_size, int mode,
                    mx::StreamOrDevice stream = {}, int bits = 8) {
    static const auto kernel = vf::metal_kernel(
        "vf_flash_hc_up_mix_nax", {"input", "normed", "weight", "scale", "bias", "size"}, {"out"},
        up_mix_source("", R"metal(            NAXTile<T, 2, 2> right;
            for (short n = 0; n < 2; ++n) {
                for (short kk = 0; kk < 2; ++kk) {
                    for (short h = 0; h < 2; ++h) {
                        const int c = weight_col + n * 16 + h * 8 + coord.y;
                        const int v = k + kk * 16 + coord.x;
                        const size_t affine = size_t(c) * size_t(K / G) + size_t(k / G);
                        const float s = float(scale[affine]);
                        const float b = float(bias[affine]);
                        if constexpr (BITS == 8) {
                            const auto packed = reinterpret_cast<const device uchar4*>(weight);
                            const uchar4 q = packed[(size_t(c) * size_t(K) + size_t(v)) / 4];
                            for (short j = 0; j < 4; ++j) {
                                right.frag_at(n, kk)[h * 4 + j] = T(s * float(q[j]) + b);
                            }
                        } else if constexpr (BITS == 4) {
                            const auto packed = reinterpret_cast<const device ushort*>(weight);
                            const ushort q = packed[(size_t(c) * size_t(K) + size_t(v)) / 4];
                            for (short j = 0; j < 4; ++j) {
                                const uint nib = (q >> (j * 4)) & 0xFu;
                                right.frag_at(n, kk)[h * 4 + j] = T(s * float(nib) + b);
                            }
                        } else {
                            const auto packed = reinterpret_cast<const device uint*>(weight);
                            const size_t row_words = (size_t(K) * size_t(BITS)) / 32;
                            const device uint* row_ptr = packed + size_t(c) * row_words;
                            const uint base_bit = uint(v) * uint(BITS);
                            const uint word = base_bit >> 5;
                            const uint shift = base_bit & 31u;
                            const uint64_t lo = uint64_t(row_ptr[word]);
                            const uint64_t hi = (shift + 4u * uint(BITS) > 32u)
                                ? uint64_t(row_ptr[word + 1]) : 0ull;
                            uint64_t bits64 = (lo >> shift) | (hi << (32u - shift));
                            constexpr uint mask = (1u << BITS) - 1u;
                            for (short j = 0; j < 4; ++j) {
                                const uint q = uint(bits64) & mask;
                                bits64 >>= BITS;
                                right.frag_at(n, kk)[h * 4 + j] = T(s * float(q) + b);
                            }
                        }
                    }
                }
            }
)metal"), flash_prefill_moe::metal_header());
    const int rows = input.shape(0);
    const int hidden = normed.shape(1) / 4;
    return kernel({input, normed, weight, scale, bias, Array({rows})},
                  {{rows, hidden}}, {normed.dtype()}, {128 * (hidden / 32), (rows + 31) / 32, 1},
                  {128, 1, 1}, {{"T", normed.dtype()}, {"K", input.shape(1)}, {"H", hidden},
                                   {"G", group_size}, {"BITS", bits}, {"MODE", mode}},
                  std::nullopt, false, stream)[0];
}

inline Array up_mix_dense(const Array& input, const Array& normed, const Array& weight, int mode,
                          mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        "vf_flash_hc_up_mix_dense_nax", {"input", "normed", "weight", "size"}, {"out"},
        up_mix_source("        #pragma clang fp reassociate(off) contract(off)\n", R"metal(            NAXTile<T, 2, 2> right;
            right.load(weight + weight_col * K + k, K);
)metal"), flash_prefill_moe::metal_header());
    const int rows = input.shape(0);
    const int hidden = normed.shape(1) / 4;
    // Keep size in a device buffer so the shader can read size[0].
    return kernel({input, normed, weight, Array({rows, 0}, mx::int32)},
                  {{rows, hidden}}, {normed.dtype()}, {128 * (hidden / 32), (rows + 31) / 32, 1},
                  {128, 1, 1}, {{"T", normed.dtype()}, {"K", input.shape(1)}, {"H", hidden},
                                   {"MODE", mode}},
                  std::nullopt, false, stream)[0];
}

} // namespace vf::flash_hc_nax
