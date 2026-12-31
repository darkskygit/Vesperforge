#pragma once

#include "metal_kernel.hpp"
#include "pinned_fd_reader.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <vector>

namespace vf::dsv41::packed_head {

namespace mx = mlx::core;
using Array = mx::array;

// Pack eligible BF16 heads by default. Set VESPERFORGE_DSV41_PACKED_HEAD=0 before loading to use the stock head.
inline bool enabled() {
    const char* env = std::getenv("VESPERFORGE_DSV41_PACKED_HEAD");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

// Use direct narrow loads, multi-tile staging, and 256-thread groups up to 16 lanes in SIMT by default.
// Keep 512-thread single-row groups above 16 lanes. Set VESPERFORGE_PACKED_HEAD_SIMT_FAST=0 for stock SIMT.
inline bool simt_fast_enabled() {
    const char* env = std::getenv("VESPERFORGE_PACKED_HEAD_SIMT_FAST");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

struct PackedHead {
    Array blocks;
    Array rare_at;
    Array rare_col;
    Array rare_bits;
    Array params;
    int n;
    int k;
    uint16_t base;

    size_t nbytes() const {
        return blocks.nbytes() + rare_at.nbytes() + rare_col.nbytes() +
            rare_bits.nbytes() + params.nbytes();
    }
};

inline size_t block_for(int row, int col, int k) {
    return (size_t(row / 32) * (k / 128) + col / 128) * 6144;
}

inline bool eligible_geometry(int n, int k) {
    return n >= 32 && n % 32 == 0 && k >= 128 && k % 128 == 0 &&
        k <= UINT16_MAX && size_t(n) * k <= UINT32_MAX;
}

// VESPERFORGE_PACKED_HEAD=0 keeps the ERNIE and Bailing heads in their original format.
inline bool vocabulary_packing_enabled() {
    const char* env = std::getenv("VESPERFORGE_PACKED_HEAD");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

inline bool scan_max_exponent(const uint16_t* bits, size_t count, int& max_exp) {
    for (size_t i = 0; i < count; ++i) {
        const int exp = (bits[i] >> 7) & 255;
        if (exp == 255) return false;
        max_exp = std::max(max_exp, exp);
    }
    return true;
}

struct PackStorage {
    int n;
    int k;
    uint16_t base;
    Array blocks;
    std::vector<uint32_t> at;
    std::vector<uint16_t> columns;
    std::vector<uint16_t> rare;

    PackStorage(int n, int k, int max_exp)
        : n(n), k(k), base(static_cast<uint16_t>(std::max(max_exp - 15, 0) << 7)),
          blocks(mx::allocator::malloc(size_t(n) * k * 3 / 2),
                 {n / 32, k / 128, 6144}, mx::uint8) {
        at.reserve(size_t(n) + 1);
    }

    bool pack_rows_into(const uint16_t* bits, int start, int rows) {
        const size_t rare_limit = size_t(n) * k / 1000;
        auto* packed = blocks.data<uint8_t>();
        for (int row = start; row < start + rows; ++row) {
            at.push_back(static_cast<uint32_t>(rare.size()));
            const auto* source = bits + size_t(row - start) * k;
            for (int first = 0; first < k; first += 128) {
                auto* block = packed + block_for(row, first, k);
                auto* high = block + (row % 32) * 128;
                auto* low = block + 4096 + (row % 32) * 64;
                for (int col = 0; col < 128; col += 2) {
                    uint8_t pair = 0;
                    for (int j = 0; j < 2; ++j) {
                        const uint16_t original = source[first + col + j];
                        const int magnitude = (original & 0x7fff) - base;
                        int code = magnitude | ((original & 0x8000) >> 4);
                        if (magnitude < 0 || code == 0) {
                            if (rare.size() == rare_limit) return false;
                            columns.push_back(static_cast<uint16_t>(first + col + j));
                            rare.push_back(original);
                            code = 0;
                        }
                        high[col + j] = static_cast<uint8_t>(code >> 4);
                        pair |= static_cast<uint8_t>((code & 15) << (j * 4));
                    }
                    low[col / 2] = pair;
                }
            }
        }
        return true;
    }

    PackedHead finish();
};

inline PackedHead PackStorage::finish() {
    at.push_back(static_cast<uint32_t>(rare.size()));
    columns.resize(std::max<size_t>(columns.size(), 8));
    rare.resize(std::max<size_t>(rare.size(), 8));
    auto make = [](const auto& values, mx::Dtype dtype) {
        return Array(values.data(), {static_cast<int>(values.size())}, dtype);
    };
    const std::array<uint32_t, 8> params{uint32_t(n), uint32_t(k), base};
    PackedHead result{blocks, make(at, mx::uint32), make(columns, mx::uint16),
                      make(rare, mx::uint16), make(params, mx::uint32), n, k, base};
    mx::eval(result.blocks, result.rare_at, result.rare_col, result.rare_bits, result.params);
    return result;
}

inline std::optional<PackedHead> pack(const Array& weight) {
    if (!enabled() || mx::default_device() != mx::Device::gpu ||
        weight.ndim() != 2 || weight.dtype() != mx::bfloat16 ||
        !weight.flags().row_contiguous || !eligible_geometry(weight.shape(0), weight.shape(1))) {
        return std::nullopt;
    }
    mx::eval(weight);
    const auto* bits = weight.data<uint16_t>();
    int max_exp = 0;
    if (!scan_max_exponent(bits, weight.size(), max_exp) || max_exp == 0) return std::nullopt;
    PackStorage packed(weight.shape(0), weight.shape(1), max_exp);
    if (!packed.pack_rows_into(bits, 0, packed.n)) return std::nullopt;
    return packed.finish();
}

inline constexpr int kPackTileRows = 4096;
using IgnorePackTile = decltype([](int, int, const uint16_t*) {});

template <class Pass1 = IgnorePackTile, class Pass2 = IgnorePackTile>
std::optional<PackedHead> pack_from_reader(mx::io::Reader& reader, size_t byte_offset, int n, int k,
                                          Pass1 on_pass1 = {}, Pass2 on_pass2 = {}) {
    if (!enabled() || mx::default_device() != mx::Device::gpu || !eligible_geometry(n, k)) {
        return std::nullopt;
    }
    if (byte_offset > SIZE_MAX - size_t(n) * k * sizeof(uint16_t)) {
        throw std::invalid_argument("packed head offset overflow");
    }
    std::vector<uint16_t> tile(size_t(std::min(kPackTileRows, n)) * k);
    const auto read = [&](int start) {
        const int rows = std::min(kPackTileRows, n - start);
        reader.read(reinterpret_cast<char*>(tile.data()), size_t(rows) * k * sizeof(uint16_t),
                    byte_offset + size_t(start) * k * sizeof(uint16_t));
        return rows;
    };
    int max_exp = 0;
    for (int start = 0; start < n; start += kPackTileRows) {
        const int rows = read(start);
        if (!scan_max_exponent(tile.data(), size_t(rows) * k, max_exp)) return std::nullopt;
        on_pass1(start, rows, tile.data());
    }
    if (max_exp == 0) return std::nullopt;
    PackStorage packed(n, k, max_exp);
    for (int start = 0; start < n; start += kPackTileRows) {
        const int rows = read(start);
        if (!packed.pack_rows_into(tile.data(), start, rows)) return std::nullopt;
        on_pass2(start, rows, tile.data());
    }
    return packed.finish();
}

template <class Pass1 = IgnorePackTile, class Pass2 = IgnorePackTile>
std::optional<PackedHead> pack_from_fd(int fd, uint64_t byte_offset, int n, int k, std::string label,
                                      Pass1 on_pass1 = {}, Pass2 on_pass2 = {}) {
    if (!enabled() || mx::default_device() != mx::Device::gpu || !eligible_geometry(n, k)) {
        return std::nullopt;
    }
    PinnedFdReader reader(fd, std::move(label), /*force_nocache=*/true);
    return pack_from_reader(reader, byte_offset, n, k, std::move(on_pass1), std::move(on_pass2));
}

inline Array unpack_rows(const PackedHead& packed, int row_begin, int row_end) {
    assert(0 <= row_begin && row_begin <= row_end && row_end <= packed.n);
    const int rows = row_end - row_begin;
    Array result(mx::allocator::malloc(size_t(rows) * packed.k * 2),
                 {rows, packed.k}, mx::bfloat16);
    const auto* blocks = packed.blocks.data<uint8_t>();
    const auto* at = packed.rare_at.data<uint32_t>();
    const auto* cols = packed.rare_col.data<uint16_t>();
    const auto* rare = packed.rare_bits.data<uint16_t>();
    auto* dst = result.data<uint16_t>();
    for (int row = row_begin; row < row_end; ++row) {
        auto* out = dst + size_t(row - row_begin) * packed.k;
        for (int col = 0; col < packed.k; col += 128) {
            const auto* block = blocks + block_for(row, col, packed.k);
            const auto* high = block + (row % 32) * 128;
            const auto* low = block + 4096 + (row % 32) * 64;
            for (int j = 0; j < 128; ++j) {
                const uint16_t code = (uint16_t(high[j]) << 4) | ((low[j / 2] >> (4 * (j % 2))) & 15);
                out[col + j] = ((code & 0x800) << 4) | (packed.base + (code & 0x7ff));
            }
        }
        for (uint32_t j = at[row]; j < at[row + 1]; ++j) out[cols[j]] = rare[j];
    }
    return result;
}

inline Array unpack(const PackedHead& packed) {
    return unpack_rows(packed, 0, packed.n);
}

inline constexpr auto decode_header = R"metal(
inline ushort4 packed_head_codes(const device uchar* tile, uint row, uint col) {
    const uchar4 high = *(const device uchar4*)(tile + row * 128 + col);
    const ushort low = *(const device ushort*)(tile + 4096 + row * 64 + col / 2);
    return (ushort4(high) << 4) |
        ushort4(low & 15u, (low >> 4) & 15u, (low >> 8) & 15u, low >> 12);
}

inline ushort4 packed_head_bits(ushort4 code, ushort base) {
    return ((code & 0x800u) << 4) | (base + (code & 0x7ffu));
}

inline ushort4 packed_head_restore(ushort4 bits, ushort4 code, uint col, uint begin, uint end,
                                   const device ushort* cols, const device ushort* rare) {
    if (begin < end && any(code == 0)) {
        for (uint p = begin; p < end; ++p) {
            const uint slot = uint(cols[p]) - col;
            const ushort value = rare[p];
            bits.x = slot == 0 && code.x == 0 ? value : bits.x;
            bits.y = slot == 1 && code.y == 0 ? value : bits.y;
            bits.z = slot == 2 && code.z == 0 ? value : bits.z;
            bits.w = slot == 3 && code.w == 0 ? value : bits.w;
        }
    }
    return bits;
}

inline bfloat4 packed_head_exact(const device uchar* tile, uint row, uint col,
                                 ushort base, uint begin, uint end,
                                 const device ushort* cols, const device ushort* rare) {
    const ushort4 code = packed_head_codes(tile, row % 32, col % 128);
    return as_type<bfloat4>(packed_head_restore(packed_head_bits(code, base), code, col,
                                               begin, end, cols, rare));
}
)metal";

inline Array unpack_gpu(const PackedHead& packed) {
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_unpack_head", {"blocks", "at", "cols", "rare", "params"}, {"out"},
        R"metal(
        const uint k = params[1];
        const uint row = thread_position_in_grid.y;
        const uint col = 4 * thread_position_in_grid.x;
        const size_t tile = (size_t(row / 32) * (k / 128) + col / 128) * 6144;
        const bfloat4 value = packed_head_exact(blocks + tile, row, col, ushort(params[2]),
                                                at[row], at[row + 1], cols, rare);
        *(device packed_bfloat4*)(out + size_t(row) * k + col) = packed_bfloat4(value);
        )metal", decode_header, true);
    return kernel({packed.blocks, packed.rare_at, packed.rare_col, packed.rare_bits, packed.params},
                  {{packed.n, packed.k}}, {mx::bfloat16},
                  {uint32_t(packed.k / 4), uint32_t(packed.n), 1u}, {32u, 1u, 1u},
                  {}, std::nullopt, false, {})[0];
}

inline Array simt(const PackedHead& packed, const Array& x, mx::Dtype out_dtype = mx::bfloat16) {
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_packed_head_simt", {"x", "blocks", "at", "cols", "rare", "params"}, {"out"},
        R"metal(
        const uint n = params[0];
        const uint k = params[1];
        const ushort base = ushort(params[2]);
        constexpr uint tile_rows = SG * RPS;
        const uint group = threadgroup_position_in_grid.x;
        const uint row = group * tile_rows + simdgroup_index_in_threadgroup * RPS;
        const uint lane = thread_index_in_simdgroup;
        const uint first = TILED ? threadgroup_position_in_grid.z * W_LANES : 0u;
        const uint active = TILED ? min(uint(W_LANES), uint(x_shape[0]) - first) : W_LANES;
        const uint k4 = k / 4;
        const device packed_bfloat4* x_tile = (const device packed_bfloat4*)x + size_t(first) * k4;
        uint rare_mask = 0;
        #pragma unroll
        for (uint r = 0; r < RPS; ++r) {
            rare_mask |= uint(at[row + r] != at[row + r + 1]) << r;
        }
        float acc[RPS][W_LANES] = {};
        const uint local_row = row % 32;
        const device uchar* tile = blocks + size_t(row / 32) * (k / 128) * 6144;
        if constexpr (STAGE_TILES == 0) {
            for (uint kb = 0; kb < k; kb += 128, tile += 6144) {
                bfloat4 wv[RPS];
                if (rare_mask == 0) {
                    #pragma unroll
                    for (uint r = 0; r < RPS; ++r) {
                        wv[r] = as_type<bfloat4>(packed_head_bits(packed_head_codes(tile, local_row + r, 4 * lane), base));
                    }
                } else {
                    #pragma unroll
                    for (uint r = 0; r < RPS; ++r) {
                        const ushort4 code = packed_head_codes(tile, local_row + r, 4 * lane);
                        ushort4 bits = packed_head_bits(code, base);
                        if ((rare_mask & (1u << r)) && any(code == 0)) {
                            bits = packed_head_restore(bits, code, kb + 4 * lane, at[row + r],
                                                       at[row + r + 1], cols, rare);
                        }
                        wv[r] = as_type<bfloat4>(bits);
                    }
                }
                // A contiguous BF16 view may start at any two-byte offset.
                #pragma unroll
                for (uint m = 0; m < W_LANES; ++m) {
                    const float4 xv = (!TILED || m < active)
                        ? float4(bfloat4(x_tile[size_t(m) * k4 + kb / 4 + lane]))
                        : float4(0.0f);
                    #pragma unroll
                    for (uint r = 0; r < RPS; ++r) {
                        if constexpr (FP32) {
                            const float4 w = float4(wv[r]);
                            acc[r][m] += xv.x * w.x;
                            acc[r][m] += xv.y * w.y;
                            acc[r][m] += xv.z * w.z;
                            acc[r][m] += xv.w * w.w;
                        } else {
                            acc[r][m] += wv[r].x * xv.x;
                            acc[r][m] += wv[r].y * xv.y;
                            acc[r][m] += wv[r].z * xv.z;
                            acc[r][m] += wv[r].w * xv.w;
                        }
                    }
                }
            }
        } else {
            constexpr uint stage_vec4 = STAGE_TILES * 32;
            threadgroup bfloat4 x_smem[W_LANES * stage_vec4];
            for (uint kb0 = 0; kb0 < k; kb0 += STAGE_TILES * 128) {
                const uint valid_vec4 = min(stage_vec4, k4 - kb0 / 4);
                // A contiguous BF16 view may start at any two-byte offset.
                #pragma unroll
                for (uint i = thread_position_in_threadgroup.x; i < W_LANES * stage_vec4; i += SG * 32) {
                    const uint m = i / stage_vec4;
                    const uint c4 = i % stage_vec4;
                    x_smem[i] = ((!TILED || m < active) && c4 < valid_vec4)
                        ? bfloat4(x_tile[size_t(m) * k4 + kb0 / 4 + c4])
                        : bfloat4(0);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint s = 0; s < STAGE_TILES && kb0 + s * 128 < k; ++s, tile += 6144) {
                    const uint kb = kb0 + s * 128;
                    bfloat4 wv[RPS];
                    if (rare_mask == 0) {
                        #pragma unroll
                        for (uint r = 0; r < RPS; ++r) {
                            wv[r] = as_type<bfloat4>(packed_head_bits(packed_head_codes(tile, local_row + r, 4 * lane), base));
                        }
                    } else {
                        #pragma unroll
                        for (uint r = 0; r < RPS; ++r) {
                            const ushort4 code = packed_head_codes(tile, local_row + r, 4 * lane);
                            ushort4 bits = packed_head_bits(code, base);
                            if ((rare_mask & (1u << r)) && any(code == 0)) {
                                bits = packed_head_restore(bits, code, kb + 4 * lane, at[row + r],
                                                           at[row + r + 1], cols, rare);
                            }
                            wv[r] = as_type<bfloat4>(bits);
                        }
                    }
                    #pragma unroll
                    for (uint m = 0; m < W_LANES; ++m) {
                        const float4 xv = float4(x_smem[m * stage_vec4 + s * 32 + lane]);
                        #pragma unroll
                        for (uint r = 0; r < RPS; ++r) {
                            if constexpr (FP32) {
                                const float4 w = float4(wv[r]);
                                acc[r][m] += xv.x * w.x;
                                acc[r][m] += xv.y * w.y;
                                acc[r][m] += xv.z * w.z;
                                acc[r][m] += xv.w * w.w;
                            } else {
                                acc[r][m] += wv[r].x * xv.x;
                                acc[r][m] += wv[r].y * xv.y;
                                acc[r][m] += wv[r].z * xv.z;
                                acc[r][m] += wv[r].w * xv.w;
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        #pragma unroll
        for (uint r = 0; r < RPS; ++r) {
            #pragma unroll
            for (uint m = 0; m < W_LANES; ++m) {
                // Match Bailing's FP32 dense rows and DeepSeek's BF16 GEMV reduction trees.
                if constexpr (FP32) {
                    acc[r][m] = simd_sum(acc[r][m]);
                } else {
                    #pragma unroll
                    for (ushort delta = 16; delta >= 1; delta >>= 1) {
                        acc[r][m] += simd_shuffle_down(acc[r][m], delta);
                    }
                }
                if (lane == 0 && (!TILED || m < active)) {
                    out[size_t(first + m) * n + row + r] = static_cast<Out>(acc[r][m]);
                }
            }
        }
        )metal", decode_header, true);
    const int rows = x.shape(0);
    const int lanes = std::min(rows, 32);
    const bool fp32 = out_dtype == mx::float32;
    const bool fast = simt_fast_enabled();
    const int sg = fast ? (lanes <= 16 ? 8 : 16) : (lanes <= 8 ? 8 : 16);
    const int rps = fast
        ? (lanes <= 8 ? 4 : (lanes <= 16 ? 2 : 1))
        : (lanes <= 8 ? 4 : (lanes <= (fp32 ? 15 : 16) ? 2 : 1));
    const int stage_tiles = !fast ? 1 : (lanes <= 4 ? 0 : (lanes <= 12 ? 4 : (lanes <= 24 ? 2 : 1)));
    return kernel({x, packed.blocks, packed.rare_at, packed.rare_col, packed.rare_bits,
                   packed.params}, {{rows, packed.n}}, {out_dtype},
                  {uint32_t(packed.n / (sg * rps) * sg * 32), 1u,
                   uint32_t((rows + lanes - 1) / lanes)}, {uint32_t(sg * 32), 1u, 1u},
                  {{"SG", sg}, {"RPS", rps}, {"W_LANES", lanes}, {"TILED", rows > lanes},
                   {"FP32", fp32}, {"STAGE_TILES", stage_tiles}, {"Out", out_dtype}},
                  std::nullopt, false, {})[0];
}

inline Array nax(const PackedHead& packed, const Array& x, mx::Dtype out_dtype = mx::float32) {
    static const std::string header = std::string(R"metal(
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
)metal") + decode_header;
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_packed_head_nax", {"x", "blocks", "at", "cols", "rare", "params"}, {"out"},
        R"metal(
        const uint n = params[0];
        const uint k = params[1];
        const ushort base = ushort(params[2]);
        const uint rows = uint(x_shape[0]);
        const uint group = threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup;
        const uint first_n = 32 * group;
        if (first_n >= n) return;
        const uint lane = thread_index_in_simdgroup;
        const uint fm = ((lane >> 2) & 4u) | ((lane >> 1) & 3u);
        const uint q = ((lane >> 2) & 2u) | (lane & 1u);
        const uint m0 = threadgroup_position_in_grid.z * BM + fm;
        const uint m1 = m0 + 8;
        const device packed_bfloat4* input = (const device packed_bfloat4*)x;
        const bool valid0 = m0 < rows;
        const bool valid1 = m1 < rows;
        const device packed_bfloat4* x0_ptr = input + size_t(valid0 ? m0 : 0) * (k / 4);
        const device packed_bfloat4* x1_ptr = input + size_t(valid1 ? m1 : 0) * (k / 4);
        const uint m2 = m0 + 16;
        const uint m3 = m0 + 24;
        const bool valid2 = m2 < rows;
        const bool valid3 = m3 < rows;
        const device packed_bfloat4* x2_ptr = input + size_t(valid2 ? m2 : 0) * (k / 4);
        const device packed_bfloat4* x3_ptr = input + size_t(valid3 ? m3 : 0) * (k / 4);
        namespace to = mpp::tensor_ops;
        constexpr auto desc = to::matmul2d_descriptor(
            BM, 32, 16, false, true, true,
            to::matmul2d_descriptor::mode::multiply_accumulate);
        to::matmul2d<desc, metal::execution_simdgroup> mma;
        auto a = mma.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        auto b = mma.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
        using Left = metal::remove_addrspace_t<decltype(a)>;
        using Right = metal::remove_addrspace_t<decltype(b)>;
        auto acc = mma.template get_destination_cooperative_tensor<Left, Right, float>();
        #pragma unroll
        for (uint i = 0; i < BM; ++i) acc[i] = 0;
        if constexpr (HALF_M) {
            #pragma unroll
            for (uint i = 4; i < 8; ++i) a[i] = bfloat(0);
        }
        const device uchar* tile = blocks + size_t(group) * (k / 128) * 6144;
        for (uint kb = 0; kb < k; kb += 128, tile += 6144) {
            #pragma unroll(2)
            for (uint step = 0; step < 8; ++step) {
                const uint local = 16 * step + 4 * q;
                const uint col4 = (kb + local) / 4;
                const bfloat4 x0 = valid0 ? bfloat4(x0_ptr[col4]) : bfloat4(0);
                a[0] = x0.x; a[1] = x0.z; a[2] = x0.y; a[3] = x0.w;
                if constexpr (!HALF_M) {
                    const bfloat4 x1 = valid1 ? bfloat4(x1_ptr[col4]) : bfloat4(0);
                    a[4] = x1.x; a[5] = x1.z; a[6] = x1.y; a[7] = x1.w;
                }
                if constexpr (BM == 32) {
                    const bfloat4 x2 = valid2 ? bfloat4(x2_ptr[col4]) : bfloat4(0);
                    const bfloat4 x3 = valid3 ? bfloat4(x3_ptr[col4]) : bfloat4(0);
                    a[8] = x2.x; a[9] = x2.z; a[10] = x2.y; a[11] = x2.w;
                    a[12] = x3.x; a[13] = x3.z; a[14] = x3.y; a[15] = x3.w;
                }
                #pragma unroll
                for (uint r = 0; r < 4; ++r) {
                    const ushort4 code = packed_head_codes(tile, fm + 8 * r, local);
                    const bfloat4 v = as_type<bfloat4>(select(packed_head_bits(code, base),
                                                              ushort4(0), code == 0));
                    b[4 * r] = v.x; b[4 * r + 1] = v.z;
                    b[4 * r + 2] = v.y; b[4 * r + 3] = v.w;
                }
                mma.run(a, b, acc);
            }
        }
        #pragma unroll
        for (uint h = 0; h < (HALF_M ? 1 : BM / 8); ++h) {
            const uint m = m0 + 8 * h;
            if (m >= rows) continue;
            const device bfloat* xr = x + size_t(m) * k;
            #pragma unroll
            for (uint f = 0; f < 2; ++f) {
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    const uint row = first_n + 16 * f + 4 * q + j;
                    // Each 16-row fragment stores both 16-column groups.
                    float value = acc[16 * (h / 2) + 8 * f + 4 * (h % 2) + j];
                    for (uint p = at[row]; p < at[row + 1]; ++p) {
                        value = fma(float(xr[cols[p]]), float(as_type<bfloat>(rare[p])), value);
                    }
                    out[size_t(m) * n + row] = Out(value);
                }
            }
        }
        )metal", header, true);
    const int rows = x.shape(0);
    const int bm = rows <= 16 ? 16 : 32;
    return kernel({x, packed.blocks, packed.rare_at, packed.rare_col, packed.rare_bits,
                   packed.params}, {{rows, packed.n}}, {out_dtype},
                  {uint32_t((packed.n + 63) / 64 * 64), 1u, uint32_t((rows + bm - 1) / bm)},
                  {64u, 1u, 1u}, {{"BM", bm}, {"HALF_M", rows <= 8}, {"Out", out_dtype}},
                  std::nullopt, false, {})[0];
}

inline void prewarm(const PackedHead& packed) {
    const auto x = mx::zeros({1, packed.k}, mx::bfloat16);
    mx::eval(simt(packed, x));
    if (mx::metal::is_nax_available()) {
        for (const int rows : {1, 9, 17}) {
            const auto input = rows == 1 ? x : mx::zeros({rows, packed.k}, mx::bfloat16);
            mx::eval(nax(packed, input), nax(packed, input, mx::bfloat16));
        }
    }
}

inline bool supports_gpu(const PackedHead& packed, const Array& x) {
    return mx::default_device() == mx::Device::gpu && x.ndim() == 2 &&
        x.dtype() == mx::bfloat16 && x.shape(0) > 0 && x.shape(1) == packed.k;
}

inline Array project(const PackedHead& packed, const Array& x, bool exact_lanes) {
    if (supports_gpu(packed, x) && (exact_lanes || x.shape(0) == 1)) {
        return simt(packed, x);
    }
    const auto weight = mx::transpose(
        mx::default_device() == mx::Device::gpu ? unpack_gpu(packed) : unpack(packed));
    return exact_lanes
        ? mx::squeeze(mx::matmul(mx::expand_dims(x, 1), mx::expand_dims(weight, 0)), 1)
        : mx::matmul(x, weight);
}

}  // namespace vf::dsv41::packed_head
