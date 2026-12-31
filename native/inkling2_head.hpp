#pragma once

#include "dsv41_packed_head.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <optional>
#include <utility>
#include <vector>

namespace vf::inkling2 {

namespace packed_head = dsv41::packed_head;

struct PackedUnembed {
    packed_head::PackedHead weights;
    // The checkpoint vocabulary ends partway through a 32-row packed tile.
    std::optional<packed_head::Array> tail;
    std::vector<uint8_t> snapshot_sample;

    int rows() const { return weights.n + (tail ? tail->shape(0) : 0); }
    size_t dense_nbytes() const { return size_t(rows()) * weights.k * sizeof(uint16_t); }
    size_t nbytes() const {
        return weights.nbytes() + (tail ? tail->nbytes() : 0) + snapshot_sample.size();
    }
};

inline size_t unembed_sample_size(int n, int k) {
    return std::min<size_t>({size_t(n) * k * sizeof(uint16_t), size_t(4) * k * sizeof(uint16_t), 4096});
}

inline size_t unembed_fd_nbytes(uint64_t byte_offset, int n, int k) {
    if (n <= 0 || k <= 0) throw std::invalid_argument("invalid Inkling2 unembed shape");
    const size_t bytes = size_t(n) * k * sizeof(uint16_t);
    if (byte_offset > SIZE_MAX - bytes) throw std::invalid_argument("Inkling2 unembed offset overflow");
    return bytes;
}

inline std::optional<PackedUnembed> pack_unembed(const packed_head::Array& dense) {
    // VESPERFORGE_PACKED_HEAD=0 keeps the original Inkling-2 head for A/B.
    if (!packed_head::vocabulary_packing_enabled() || dense.ndim() != 2 ||
        dense.dtype() != packed_head::mx::bfloat16 || !dense.flags().row_contiguous ||
        dense.shape(0) < 32) {
        return std::nullopt;
    }
    namespace mx = packed_head::mx;
    const int n = dense.shape(0);
    const int k = dense.shape(1);
    const int aligned = n - n % 32;
    auto weights = packed_head::pack(aligned == n ? dense : mx::slice(dense, {0, 0}, {aligned, k}));
    if (!weights) return std::nullopt;

    // Copy the tail and prefix sample so neither keeps the dense allocation alive.
    const auto* data = reinterpret_cast<const uint8_t*>(dense.data<void>());
    const auto sample_size = unembed_sample_size(n, k);
    std::vector<uint8_t> sample(data, data + sample_size);
    std::optional<packed_head::Array> tail;
    if (aligned != n) {
        const auto* tail_data = reinterpret_cast<const mx::bfloat16_t*>(data) + size_t(aligned) * k;
        tail.emplace(tail_data, mx::Shape{n - aligned, k}, mx::bfloat16);
    }
    PackedUnembed head{std::move(*weights), std::move(tail), std::move(sample)};
    if (head.nbytes() >= dense.nbytes()) return std::nullopt;
    return head;
}

inline std::optional<PackedUnembed> pack_unembed_from_fd(
    int fd, uint64_t byte_offset, int n, int k, std::string label) {
    namespace mx = packed_head::mx;
    const int aligned = n - n % 32;
    if (!packed_head::vocabulary_packing_enabled() || !packed_head::enabled() ||
        mx::default_device() != mx::Device::gpu || !packed_head::eligible_geometry(aligned, k)) {
        return std::nullopt;
    }

    const size_t dense_bytes = unembed_fd_nbytes(byte_offset, n, k);
    const size_t row_bytes = size_t(k) * sizeof(uint16_t);
    PinnedFdReader reader(fd, std::move(label), /*force_nocache=*/true);
    std::vector<uint8_t> sample;
    auto weights = packed_head::pack_from_reader(reader, byte_offset, aligned, k,
        [&](int start, int, const uint16_t* bits) {
            if (start == 0) {
                const auto* data = reinterpret_cast<const uint8_t*>(bits);
                sample.assign(data, data + unembed_sample_size(n, k));
            }
        });
    if (!weights) return std::nullopt;

    std::optional<packed_head::Array> tail;
    if (aligned != n) {
        const size_t tail_bytes = size_t(n - aligned) * row_bytes;
        tail.emplace(mx::allocator::malloc(tail_bytes), mx::Shape{n - aligned, k}, mx::bfloat16);
        reader.read(tail->data<char>(), tail_bytes, byte_offset + size_t(aligned) * row_bytes);
    }
    PackedUnembed head{std::move(*weights), std::move(tail), std::move(sample)};
    if (head.nbytes() >= dense_bytes) return std::nullopt;
    return head;
}

// The dense Inkling-2 projection accumulates one dot product per group of four.
// Match that grouping before simd_sum to keep the FP32 logits bit-exact.
inline packed_head::Array packed_unembed_exact(const PackedUnembed& head, const packed_head::Array& x) {
    namespace mx = packed_head::mx;
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_packed_unembed_exact", {"x", "blocks", "at", "cols", "rare", "params", "tail"}, {"out"},
        R"metal(
        const uint n = params[0];
        const uint k = params[1];
        const ushort base = ushort(params[2]);
        constexpr uint tile_rows = SG * RPS;
        const uint row = threadgroup_position_in_grid.x * tile_rows + simdgroup_index_in_threadgroup * RPS;
        const uint lane = thread_index_in_simdgroup;
        const uint k4 = k / 4;
        const device packed_bfloat4* inputs = (const device packed_bfloat4*)x;
        threadgroup bfloat4 input_tile[ROWS * 32];
        float acc[RPS][ROWS] = {};
        uint rare_mask = 0;
        const bool has_packed_row = row < n;
        if (has_packed_row) {
            #pragma unroll
            for (uint r = 0; r < RPS; ++r) {
                rare_mask |= uint(at[row + r] != at[row + r + 1]) << r;
            }
        }
        const uint vocab = n + TAIL;
        const uint local_row = row % 32;
        const device uchar* tile = blocks + size_t(min(row, n - 32) / 32) * (k / 128) * 6144;
        for (uint kb = 0; kb < k; kb += 128, tile += 6144) {
            #pragma unroll
            for (uint i = thread_position_in_threadgroup.x; i < ROWS * 32; i += SG * 32) {
                input_tile[i] = bfloat4(inputs[size_t(i / 32) * k4 + kb / 4 + i % 32]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint r = 0; r < RPS; ++r) {
                bfloat4 w;
                if (has_packed_row) {
                    const ushort4 code = packed_head_codes(tile, local_row + r, 4 * lane);
                    ushort4 bits = packed_head_bits(code, base);
                    if ((rare_mask & (1u << r)) && any(code == 0)) {
                        bits = packed_head_restore(bits, code, kb + 4 * lane, at[row + r],
                                                   at[row + r + 1], cols, rare);
                    }
                    w = as_type<bfloat4>(bits);
                } else if (row + r < vocab) {
                    const device packed_bfloat4* tail_quads = (const device packed_bfloat4*)tail;
                    w = bfloat4(tail_quads[size_t(row + r - n) * k4 + kb / 4 + lane]);
                } else {
                    w = bfloat4(0);
                }
                #pragma unroll
                for (uint m = 0; m < ROWS; ++m) {
                    acc[r][m] += dot(float4(input_tile[m * 32 + lane]), float4(w));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma unroll
        for (uint r = 0; r < RPS; ++r) {
            #pragma unroll
            for (uint m = 0; m < ROWS; ++m) {
                const float sum = simd_sum(acc[r][m]);
                if (lane == 0 && row + r < vocab) {
                    out[size_t(m) * vocab + row + r] = sum;
                }
            }
        }
        )metal", packed_head::decode_header, true);
    const auto& packed = head.weights;
    const int rows = x.shape(0);
    const int vocab = head.rows();
    const int sg = rows <= 8 ? 8 : 16;
    const int rps = rows <= 8 ? 4 : rows <= 15 ? 2 : 1;
    const int tile_rows = sg * rps;
    // A fully packed vocabulary never reads the last input.
    const auto& tail = head.tail ? *head.tail : x;
    return kernel({x, packed.blocks, packed.rare_at, packed.rare_col, packed.rare_bits, packed.params, tail},
                  {{rows, vocab}}, {mx::float32},
                  {uint32_t((vocab + tile_rows - 1) / tile_rows * sg * 32), 1, 1}, {uint32_t(sg * 32), 1, 1},
                  {{"SG", sg}, {"RPS", rps}, {"ROWS", rows}, {"TAIL", vocab - packed.n}}, std::nullopt, false, {})[0];
}

inline void prewarm_packed_unembed(const PackedUnembed& head) {
    namespace mx = packed_head::mx;
    const char* env = std::getenv("VESPERFORGE_SKIP_DECODE_PREWARM");
    // VESPERFORGE_SKIP_DECODE_PREWARM=1 skips load-time compilation.
    if (env && std::strcmp(env, "1") == 0) return;

    try {
        for (int rows : {1, 2, 3, 4, 5, 8, 12, 16, 24, 28, 32}) {
            mx::eval(packed_unembed_exact(head, mx::zeros({rows, head.weights.k}, mx::bfloat16)));
        }
        if (mx::metal::is_nax_available()) {
            for (int rows : {16, 32}) {
                mx::eval(packed_head::nax(head.weights, mx::zeros({rows, head.weights.k}, mx::bfloat16)));
            }
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "vesperforge: Inkling2 packed unembed prewarm failed: %s\n", error.what());
    }
}

}  // namespace vf::inkling2
