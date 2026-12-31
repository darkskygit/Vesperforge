#pragma once

#include "metal_kernel.hpp"
#include "pinned_fd_reader.hpp"
#include "stream_sync.hpp"
#include "text_weights.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <span>
#include <sstream>
#include <system_error>
#include <unistd.h>
#include <utility>
#include <vector>

namespace vf::gguf {
namespace mx = mlx::core;
using Array = mx::array;

enum class Encoding : uint32_t {
    f32 = 0, f16 = 1, q4_0 = 2, q4_1 = 3, q5_0 = 6, q5_1 = 7, q8_0 = 8,
    q4_k = 12, q5_k = 13, q6_k = 14, iq4_nl = 20, i32 = 26, bf16 = 30, mxfp4 = 39,
};

struct Layout {
    int columns;
    int bytes;
    int bits;
};

inline Layout layout(Encoding encoding) {
    switch (encoding) {
    case Encoding::f32: case Encoding::i32: return {1, 4, 0};
    case Encoding::f16: case Encoding::bf16: return {1, 2, 0};
    case Encoding::q4_0: return {32, 18, 4};
    case Encoding::q4_1: return {32, 20, 4};
    case Encoding::q5_0: return {32, 22, 5};
    case Encoding::q5_1: return {32, 24, 5};
    case Encoding::q8_0: return {32, 34, 8};
    case Encoding::q4_k: return {256, 144, 4};
    case Encoding::q5_k: return {256, 176, 5};
    case Encoding::q6_k: return {256, 210, 6};
    case Encoding::iq4_nl: return {32, 18, 0};
    case Encoding::mxfp4: return {32, 17, 4};
    }
    throw std::invalid_argument("unsupported GGUF encoding");
}

inline constexpr auto read_half = R"metal(
    inline float gguf_half(uchar low, uchar high) {
        return float(as_type<half>(ushort(uint(low) | (uint(high) << 8))));
    }
)metal";

inline std::vector<Array> affine(const Array& raw, int groups, Encoding encoding, Layout format) {
    static const auto kernel = vf::metal_kernel(
        "vf_gguf_affine", {"raw", "groups"}, {"weight", "scales", "biases"}, R"metal(
        const uint group = thread_position_in_grid.x;
        if (group >= uint(groups)) return;
        constexpr uint per_block = BlockColumns / 32;
        const uint sub = group % per_block;
        const auto block = raw + (group / per_block) * BlockBytes;
        const float d = gguf_half(block[0], block[1]);
        float s = d, b = 0.0f;
        if constexpr (per_block == 8) {
            const auto table = block + 4;
            const uint multiplier = sub < 4 ? table[sub] & 63
                : (table[sub + 4] & 15) | ((table[sub - 4] >> 6) << 4);
            const uint minimum = sub < 4 ? table[sub + 4] & 63
                : (table[sub + 4] >> 4) | ((table[sub] >> 6) << 4);
            s *= float(multiplier);
            b = -gguf_half(block[2], block[3]) * float(minimum);
        } else if constexpr (Type == 3 || Type == 7) {
            b = gguf_half(block[2], block[3]);
        } else {
            b = -d * float(1u << (Bits - 1));
        }
        scales[group] = bfloat(s);
        biases[group] = bfloat(b);

        uint packed[Bits] = {};
        for (uint lane = 0; lane < 32; ++lane) {
            uint q;
            if constexpr (per_block == 8) {
                const auto low = block + (Bits == 5 ? 48 : 16);
                q = (low[(sub / 2) * 32 + lane] >> ((sub % 2) * 4)) & 15;
                if constexpr (Bits == 5) q |= ((block[16 + lane] >> sub) & 1) << 4;
            } else if constexpr (Bits == 8) {
                q = block[2 + lane] ^ 128;
            } else {
                constexpr uint header = Type == 3 || Type == 7 ? 4 : 2;
                const auto low = block + header + (Bits == 5 ? 4 : 0);
                q = (low[lane % 16] >> ((lane / 16) * 4)) & 15;
                if constexpr (Bits == 5) {
                    q |= ((block[header + lane / 8] >> (lane % 8)) & 1) << 4;
                }
            }
            const uint bit = lane * Bits;
            const uint shift = bit % 32;
            packed[bit / 32] |= q << shift;
            if (shift + Bits > 32) packed[bit / 32 + 1] |= q >> (32 - shift);
        }
        for (uint word = 0; word < Bits; ++word) weight[group * Bits + word] = packed[word];
        )metal", read_half);
    return kernel({raw, Array(groups)}, {{groups, format.bits}, {groups}, {groups}},
                  {mx::uint32, mx::bfloat16, mx::bfloat16}, {groups, 1, 1}, {256, 1, 1},
                  {{"BlockColumns", format.columns}, {"BlockBytes", format.bytes},
                   {"Bits", format.bits}, {"Type", int(encoding)}}, std::nullopt, false, {});
}

inline Array dense(const Array& raw, int rows, int columns, Encoding encoding, bool centered,
                   mx::Dtype dtype) {
    if (encoding == Encoding::bf16 && !centered && dtype == mx::bfloat16) {
        return mx::reshape(mx::view(raw, dtype), {rows, columns});
    }
    static const auto kernel = vf::metal_kernel(
        "vf_gguf_dense", {"raw", "elements"}, {"out"}, R"metal(
        const uint i = thread_position_in_grid.x;
        if (i >= uint(elements)) return;
        if constexpr (Type == 26) {
            const auto p = raw + i * 4;
            const uint bits = uint(p[0]) | (uint(p[1]) << 8) |
                (uint(p[2]) << 16) | (uint(p[3]) << 24);
            out[i] = as_type<int>(bits);
            return;
        }
        float value;
        if constexpr (Type == 14) {
            const auto p = raw + (i / 256) * 210;
            const uint within = i % 128, plane = within / 32, lane = within % 32, half_block = (i % 256) / 128;
            const uint low = (p[half_block * 64 + (plane % 2) * 32 + lane] >> ((plane / 2) * 4)) & 15;
            const uint high = (p[128 + half_block * 32 + lane] >> (plane * 2)) & 3;
            const int q = int(low | (high << 4)) - 32;
            const int scale = int(as_type<char>(p[192 + (i % 256) / 16]));
            value = gguf_half(p[208], p[209]) * float(scale) * float(q);
        } else if constexpr (Type == 0) {
            const auto p = raw + i * 4;
            value = as_type<float>(uint(p[0]) | (uint(p[1]) << 8) |
                                    (uint(p[2]) << 16) | (uint(p[3]) << 24));
        } else if constexpr (Type == 30) {
            value = as_type<float>((uint(raw[i * 2]) << 16) | (uint(raw[i * 2 + 1]) << 24));
        } else {
            value = gguf_half(raw[i * 2], raw[i * 2 + 1]);
        }
        if constexpr (Centered) value -= 1.0f;
        out[i] = T(value);
        )metal", read_half);
    return kernel({raw, Array(rows * columns)}, {{rows, columns}}, {dtype},
                  {rows * columns, 1, 1}, {256, 1, 1},
                  {{"T", dtype}, {"Type", int(encoding)}, {"Centered", centered}}, std::nullopt, false, {})[0];
}

inline Array resident(const mx::Shape& shape, mx::Dtype dtype) {
    size_t elements = 1;
    for (int dim : shape) {
        if (dim <= 0 || elements > std::numeric_limits<size_t>::max() / size_t(dim)) {
            throw std::invalid_argument("invalid GGUF array shape");
        }
        elements *= dim;
    }
    if (elements > std::numeric_limits<size_t>::max() / dtype.size()) {
        throw std::invalid_argument("GGUF array size overflows");
    }
    return Array(mx::allocator::malloc(elements * dtype.size()), shape, dtype);
}

struct AlignedReadScratch {
    static constexpr size_t kPage = vf::PinnedFdReader::kPage;
    static constexpr size_t kBounce = 4u << 20;
    std::unique_ptr<uint8_t, decltype(&std::free)> buffer{nullptr, &std::free};

    uint8_t* data() {
        if (!buffer) {
            void* raw = nullptr;
            if (::posix_memalign(&raw, kPage, kBounce) != 0) throw std::bad_alloc();
            buffer.reset(static_cast<uint8_t*>(raw));
        }
        return buffer.get();
    }
};

inline std::optional<uint64_t> regular_file_size(int fd) {
    struct stat st {};
    int rc;
    do { rc = ::fstat(fd, &st); } while (rc < 0 && errno == EINTR);
    if (rc == 0 && S_ISREG(st.st_mode)) return uint64_t(st.st_size);
    return std::nullopt;
}

template <typename Pread>
size_t read_some(Pread& pread, uint8_t* dst, size_t len, uint64_t offset,
                 const char* label = "GGUF tensor") {
    ssize_t got;
    do { got = pread(dst, len, offset); } while (got < 0 && errno == EINTR);
    if (got < 0) throw std::system_error(errno, std::generic_category(), std::string("read ") + label);
    if (got == 0) throw std::runtime_error(std::string("truncated ") + label);
    return size_t(got);
}

// Return the requested bytes available after the leading bytes of the aligned read.
template <typename Pread, typename FileSize>
std::span<const uint8_t> read_aligned_block(uint64_t offset, uint64_t total, uint64_t file_size,
                                           AlignedReadScratch& scratch, Pread& pread,
                                           FileSize& current_size, const char* label) {
    constexpr auto mask = AlignedReadScratch::kPage - 1;
    const auto aligned = offset & ~uint64_t(mask);
    const size_t lead = offset - aligned;
    auto* buffer = scratch.data();
    for (size_t limit : {AlignedReadScratch::kBounce, AlignedReadScratch::kPage}) {
        const size_t take = std::min<uint64_t>(total, limit - lead);
        const size_t len = std::min<uint64_t>((lead + take + mask) & ~mask, file_size - aligned);
        const auto got = read_some(pread, buffer, len, aligned, label);
        if (got > lead) return {buffer + lead, std::min(take, got - lead)};
        if (current_size().value_or(file_size) < offset + total) {
            throw std::runtime_error(std::string("truncated ") + label);
        }
    }
    throw std::system_error(EIO, std::generic_category(), std::string("read ") + label);
}

template <typename Pread, typename FileSize>
void read_bounce_aligned_loop(uint64_t offset, uint8_t* dst, size_t total, uint64_t file_size,
                              AlignedReadScratch& scratch, Pread pread, FileSize current_size) {
    if (offset > file_size || total > file_size - offset) {
        throw std::runtime_error("truncated GGUF tensor");
    }
    while (total) {
        const auto block = read_aligned_block(offset, total, file_size, scratch, pread, current_size,
                                              "GGUF tensor");
        std::memcpy(dst, block.data(), block.size());
        dst += block.size();
        offset += block.size();
        total -= block.size();
    }
}

inline void read_at(int fd, uint64_t offset, uint8_t* dst, size_t total,
                    [[maybe_unused]] AlignedReadScratch* scratch = nullptr,
                    [[maybe_unused]] std::optional<uint64_t> file_size = std::nullopt) {
    const auto pread = [fd](uint8_t* buf, size_t len, uint64_t at) {
        return ::pread(fd, buf, len, off_t(at));
    };
#ifdef __APPLE__
    if (total && !file_size && !scratch) file_size = regular_file_size(fd);
#endif
    for (; total;) {
        const size_t chunk = std::min(total, vf::PinnedFdReader::kMaxDirectPread);
#ifdef __APPLE__
        if (file_size && !vf::PinnedFdReader::is_aligned_direct_io(
                reinterpret_cast<uintptr_t>(dst), chunk, offset, *file_size)) {
            AlignedReadScratch local;
            read_bounce_aligned_loop(offset, dst, total, *file_size, scratch ? *scratch : local,
                                     pread, [fd] { return regular_file_size(fd); });
            return;
        }
#endif
        const auto got = read_some(pread, dst, chunk, offset);
        dst += got;
        offset += got;
        total -= got;
    }
}

inline void read_at(int fd, uint64_t offset, std::vector<uint8_t>& slab) {
    read_at(fd, offset, slab.data(), slab.size());
}

struct Transform {
    uint32_t flags = 0;
    int first_row = 0;
    int first_column = 0;
    int rotary = 0;
    int head_stride = 0;
    int gdn_keys = 0;
    int gdn_values_per_key = 0;
    int gdn_head_width = 0;
    int gdn_skip = 0;

    size_t value_head(size_t tiled) const {
        return tiled % gdn_keys * gdn_values_per_key + tiled / gdn_keys;
    }
};

inline void copy_rows(Array& dst, const Array& src, size_t first, int rows,
                      size_t src_stride, size_t dst_stride, size_t column_offset,
                      Transform transform) {
    auto* output = dst.data<uint8_t>();
    const auto* input = src.data<uint8_t>();
    const bool swap_columns = transform.flags & 16;
    const bool swap_rows = transform.gdn_keys && !swap_columns;
    if (!transform.rotary && !swap_rows && !swap_columns &&
        src_stride == dst_stride && column_offset == 0) {
        std::memcpy(output + first * dst_stride, input, size_t(rows) * dst_stride);
        return;
    }
    for (int i = 0; i < rows; ++i) {
        const size_t row = first + i;
        size_t target = row;
        if (transform.rotary) {
            const size_t channel = row % transform.head_stride;
            const size_t half = transform.rotary / 2;
            if (channel < size_t(transform.rotary)) {
                target = row - channel + channel / 2 + (channel % 2) * half;
            }
        } else if (swap_rows && row >= size_t(transform.gdn_skip)) {
            const size_t v = row - transform.gdn_skip;
            target = transform.gdn_skip + transform.value_head(v / transform.gdn_head_width)
                * transform.gdn_head_width + v % transform.gdn_head_width;
        }
        const auto* from = input + size_t(i) * src_stride + column_offset;
        auto* to = output + target * dst_stride;
        if (swap_columns) {
            const size_t heads = size_t(transform.gdn_keys) * transform.gdn_values_per_key;
            const auto step = dst_stride / heads;
            for (size_t h = 0; h < heads; ++h) {
                std::memcpy(to + transform.value_head(h) * step, from + h * step, step);
            }
        } else {
            std::memcpy(to, from, dst_stride);
        }
    }
}

inline size_t num_rows(const mx::Shape& shape) {
    size_t rows = 1;
    for (size_t i = 0; i + 1 < shape.size(); ++i) {
        const auto dim = shape[i];
        if (dim <= 0 || rows > std::numeric_limits<size_t>::max() / size_t(dim)) {
            throw std::invalid_argument("invalid GGUF array shape");
        }
        rows *= dim;
    }
    return rows;
}

struct Packed {
    Array weight;
    std::optional<Array> scales;
    std::optional<Array> biases;
    int group = 0;
    int bits = 0;
    bool iq4_nl = false;
    QuantMode mode = QuantMode::affine;
};

inline void split_mxfp4(const std::vector<uint8_t>& blocks, Array& weight, Array& scales) {
    auto* packed = weight.data<uint8_t>();
    auto* exponents = scales.data<uint8_t>();
    for (size_t i = 0; i < scales.size(); ++i) {
        const auto* block = blocks.data() + i * 17;
        if (block[0] == 0xff) {
            throw std::invalid_argument("reserved GGUF MXFP4 scale 255");
        }
        // GGUF stores element j in the low nibble and j + 16 in the high nibble.
        // MLX packs consecutive elements. Both use the same E8M0 scale byte.
        exponents[i] = block[0];
        for (size_t j = 0; j < 8; ++j) {
            const auto a = block[1 + 2 * j], b = block[2 + 2 * j];
            packed[i * 16 + j] = (a & 15) | ((b & 15) << 4);
            packed[i * 16 + 8 + j] = (a >> 4) | (b & 0xf0);
        }
    }
}

inline Packed repack(int fd, uint64_t offset, const mx::Shape& input, mx::Shape output,
                     Encoding encoding, bool output_head, Transform transform = {}) {
    AlignedReadScratch scratch;
    const auto file_size = regular_file_size(fd);
    const auto format = layout(encoding);
    const int columns = input.back();
    const bool mxfp4 = encoding == Encoding::mxfp4;
    const bool vector = input.size() == 1 && !(mxfp4 && output.size() == 2 && output[0] == 1);
    const bool is_iq4_nl = encoding == Encoding::iq4_nl;
    const bool quantized = format.bits != 0;
    if (columns <= 0 || columns % format.columns != 0 || (vector && (quantized || is_iq4_nl))) {
        throw std::invalid_argument("invalid GGUF row width");
    }
    const size_t row_bytes = size_t(columns / format.columns) * format.bytes;
    if (is_iq4_nl) {
        if (output_head || input.size() != 2 || output.size() != 2 ||
            transform.flags != 0 || transform.first_column != 0 || output.back() != columns ||
            transform.rotary != 0 || transform.gdn_keys != 0) {
            throw std::invalid_argument("invalid GGUF IQ4_NL tensor layout");
        }
        const size_t source_rows = num_rows(input);
        const size_t rows = num_rows(output);
        if (transform.first_row < 0 || size_t(transform.first_row) > source_rows ||
            rows > source_rows - size_t(transform.first_row)) {
            throw std::invalid_argument("invalid GGUF IQ4_NL tensor slice");
        }
        constexpr size_t max_bytes = 64u << 20;
        if (row_bytes > max_bytes || row_bytes > size_t(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("GGUF IQ4_NL row exceeds staging buffer");
        }
        Packed packed{resident({output[0], int(row_bytes)}, mx::uint8), {}, {}, 0, 0, true};
        const size_t chunk_rows = max_bytes / row_bytes;
        auto* dst = packed.weight.data<uint8_t>();
        for (size_t first = 0; first < rows;) {
            const size_t count = std::min(chunk_rows, rows - first);
            read_at(fd, offset + (first + size_t(transform.first_row)) * row_bytes,
                    dst + first * row_bytes, count * row_bytes, &scratch, file_size);
            first += count;
        }
        return packed;
    }
    if (mxfp4 && (transform.flags & 15)) {
        throw std::invalid_argument("GGUF MXFP4 cannot apply a dense tensor transform");
    }
    const bool q6 = encoding == Encoding::q6_k;
    const int bits = q6 ? (output_head ? 6 : 8) : format.bits;
    const int group = quantized ? (q6 && !output_head ? 64 : 32) : 0;
    const auto dtype = encoding == Encoding::i32 ? mx::int32
        : transform.flags & 2 ? mx::float32 : mx::bfloat16;
    const size_t source_rows = num_rows(input);
    const bool experts = input.size() == 3 && output.size() == 3;
    const bool expert_slice = experts && input[1] != output[1];
    const bool convolution = (transform.flags & 8) != 0;
    const size_t rows = convolution ? source_rows : num_rows(output);
    const int out_columns = convolution ? columns : output.back();
    if (transform.first_row < 0 || size_t(transform.first_row) > source_rows ||
        rows > source_rows - size_t(transform.first_row) ||
        (expert_slice && size_t(output[1]) + transform.first_row > size_t(input[1])) || out_columns <= 0 ||
        transform.first_column < 0 || transform.first_column > columns ||
        out_columns > columns - transform.first_column ||
        (quantized && (out_columns % group || transform.first_column % group))) {
        throw std::invalid_argument("invalid GGUF tensor slice");
    }
    const auto reordered_elements = vector ? size_t(out_columns) : rows;
    if (transform.rotary && (transform.head_stride <= 0 || transform.rotary > transform.head_stride ||
        transform.rotary % 2 || reordered_elements % transform.head_stride)) {
        throw std::invalid_argument("invalid GGUF rotary transform");
    }
    if (transform.gdn_keys) {
        const auto v = size_t(transform.gdn_keys) * transform.gdn_values_per_key * transform.gdn_head_width;
        if (transform.gdn_head_width <= 0 || transform.gdn_values_per_key <= 0 ||
            (transform.flags & 16 ? v != size_t(out_columns) || (quantized && transform.gdn_head_width % group)
                                  : v + transform.gdn_skip != reordered_elements)) {
            throw std::invalid_argument("invalid GGUF recurrent head transform");
        }
    }
    constexpr size_t max_bytes = 64u << 20;
    if (row_bytes > max_bytes || size_t(columns) * 2 > max_bytes) {
        throw std::invalid_argument("GGUF row exceeds the staging buffer");
    }
    auto packed_shape = output;
    if (quantized) packed_shape.back() = int64_t(out_columns) * bits / 32;
    Packed packed{resident(packed_shape, quantized ? mx::uint32 : dtype), {}, {}, group, bits};
    if (quantized) {
        output.back() = out_columns / group;
        packed.scales = resident(output, mxfp4 ? mx::uint8 : mx::bfloat16);
        if (mxfp4) {
            packed.mode = QuantMode::mxfp4;
        } else {
            packed.biases = resident(output, mx::bfloat16);
        }
    }

    const size_t chunk_rows = max_bytes / std::max(row_bytes, size_t(columns) * 2);
    std::vector<uint8_t> slab;
    for (size_t first = 0; first < rows;) {
        const size_t row_in_expert = experts ? first % output[1] : 0;
        size_t remaining = rows - first;
        if (experts) {
            const auto experts_per_read = expert_slice ? 1 : 32;
            remaining = std::min(remaining, size_t(output[1]) * experts_per_read - row_in_expert);
        }
        const int count = int(std::min(chunk_rows, remaining));
        const size_t source = expert_slice ? first / output[1] * input[1] + row_in_expert : first;
        slab.resize(count * row_bytes);
        read_at(fd, offset + (source + transform.first_row) * row_bytes,
                slab.data(), slab.size(), &scratch, file_size);
        if (mxfp4) {
            auto weight = resident({count, columns / 8}, mx::uint32);
            auto scales = resident({count, columns / 32}, mx::uint8);
            split_mxfp4(slab, weight, scales);
            copy_rows(packed.weight, weight, first, count, columns / 2, out_columns / 2,
                      transform.first_column / 2, transform);
            copy_rows(*packed.scales, scales, first, count, columns / 32, out_columns / 32,
                      transform.first_column / 32, transform);
            first += count;
            continue;
        }
        const auto raw = Array(slab.data(), {int(slab.size())}, mx::uint8);
        if (quantized) {
            const auto values = q6 ? mx::quantize(dense(raw, count, columns, encoding, false, dtype),
                                                 group, bits)
                                   : affine(raw, count * (columns / 32), encoding, format);
            mx::eval(values);
            copy_rows(packed.weight, values[0], first, count, size_t(columns) * bits / 8,
                      size_t(out_columns) * bits / 8, size_t(transform.first_column) * bits / 8, transform);
            for (size_t plane = 1; plane <= 2; ++plane) {
                auto& output = plane == 1 ? *packed.scales : *packed.biases;
                copy_rows(output, values[plane], first, count, size_t(columns / group) * 2,
                          size_t(out_columns / group) * 2, size_t(transform.first_column / group) * 2, transform);
            }
        } else {
            auto values = dense(raw, count, columns, encoding, transform.flags & 1, dtype);
            if (transform.flags & 4) values = mx::log(mx::negative(values));
            mx::eval(values);
            const auto element = dtype.size();
            if (vector) {
                copy_rows(packed.weight, values, 0, out_columns, element, element, 0, transform);
            } else {
                copy_rows(packed.weight, values, first, count, size_t(columns) * element,
                          size_t(out_columns) * element, size_t(transform.first_column) * element, transform);
            }
        }
        first += count;
    }
    return packed;
}

inline void insert(Weights& weights, std::string name, Packed packed) {
    const auto base = name.ends_with(".weight") ? name.substr(0, name.size() - 7) : name;
    if (!weights.tensors.emplace(name, std::move(packed.weight)).second) {
        throw std::runtime_error("duplicate GGUF tensor " + name);
    }
    if (packed.iq4_nl) {
        weights.iq4_nl.insert(base);
    }
    if (packed.scales) {
        weights.tensors.emplace(base + ".scales", std::move(*packed.scales));
        weights.overrides.emplace(base, Quant{packed.group, packed.bits});
        if (packed.biases) weights.tensors.emplace(base + ".biases", std::move(*packed.biases));
        if (packed.mode != QuantMode::affine) weights.modes.emplace(base, packed.mode);
    }
}

inline Array decode_embedding_rows(const Array& raw_rows, int rows, int width,
                                   uint32_t encoding_code) {
    const auto encoding = static_cast<Encoding>(encoding_code);
    if (encoding == Encoding::bf16) {
        return mx::reshape(mx::view(raw_rows, mx::bfloat16), {rows, width});
    }
    if (encoding == Encoding::iq4_nl) {
        return vf::iq4_nl::dequantize_rows(raw_rows);
    }
    const auto raw = mx::flatten(raw_rows);
    if (encoding == Encoding::f16 || encoding == Encoding::q6_k) {
        auto d = dense(raw, rows, width, encoding, false, mx::bfloat16);
        if (encoding == Encoding::f16) return d;
        const auto q = mx::quantize(d, 64, 8);
        return mx::dequantize(q[0], q[1], q[2], 64, 8);
    }
    const auto format = layout(encoding);
    const int groups = width / 32;
    const auto q = affine(raw, rows * groups, encoding, format);
    return mx::dequantize(mx::reshape(q[0], {rows, groups * format.bits}),
                          mx::reshape(q[1], {rows, groups}),
                          mx::reshape(q[2], {rows, groups}), 32, format.bits);
}

inline Array as_dense(const Weights& weights, const std::string& base) {
    if (weights.is_iq4_nl(base)) {
        throw std::runtime_error("cannot densify IQ4_NL tensor " + base);
    }
    const auto& weight = weights.get(base + ".weight");
    if (!weights.has(base + ".scales")) return weight;
    const auto params = weights.quant(base);
    return mx::dequantize(weight, weights.get(base + ".scales"), weights.get(base + ".biases"),
                          params.group_size, params.bits);
}

inline void combine(Weights& weights, const std::string& target,
                    const std::string& first, const std::string& second, bool mla) {
    if (!weights.has(first + ".weight") && !weights.has(second + ".weight")) return;
    const auto q1 = weights.quant(first), q2 = weights.quant(second);
    const auto mode = weights.mode(first);
    const bool same_packed = !mla && q1.group_size == q2.group_size && q1.bits == q2.bits &&
        mode == weights.mode(second) && weights.has(first + ".scales") && weights.has(second + ".scales");
    Packed packed{Array(0), {}, {}, 0, 0};
    if (same_packed) {
        auto join = [&](const char* leaf) {
            return mx::concatenate({weights.get(first + leaf), weights.get(second + leaf)}, 0);
        };
        packed = {join(".weight"), join(".scales"), {}, q1.group_size, q1.bits, false, mode};
        if (mode == QuantMode::affine) {
            packed.biases = join(".biases");
            mx::eval(packed.weight, *packed.scales, *packed.biases);
        } else {
            mx::eval(packed.weight, *packed.scales);
        }
    } else {
        if (!weights.affine(first) || !weights.affine(second)) {
            throw std::runtime_error("GGUF MXFP4 cannot join projections with different layouts: " + target);
        }
        auto a = as_dense(weights, first);
        auto b = as_dense(weights, second);
        if (mla) {
            a = mx::swapaxes(a, -1, -2);
            if (a.ndim() != 3 || a.shape() != b.shape()) {
                throw std::runtime_error("invalid GGUF MLA projection shapes");
            }
            auto dense = mx::reshape(mx::concatenate({a, b}, 1), {-1, a.shape(-1)});
            auto arrays = mx::quantize(dense, 64, 8);
            mx::eval(arrays);
            packed = {arrays[0], arrays[1], arrays[2], 64, 8};
        } else {
            packed.weight = mx::concatenate({a, b}, 0);
            mx::eval(packed.weight);
        }
    }
    insert(weights, target + ".weight", std::move(packed));
    for (const auto* base : {&first, &second}) {
        for (const auto* leaf : {".weight", ".scales", ".biases"}) weights.tensors.erase(*base + leaf);
        weights.overrides.erase(*base);
        weights.modes.erase(*base);
    }
}

inline void tie_output(Weights& weights, const std::string& head, const std::string& embedding) {
    if (weights.has(head + ".weight")) return;
    if (weights.is_iq4_nl(embedding)) {
        throw std::runtime_error("GGUF tied output head with IQ4_NL embedding is not supported");
    }
    Packed packed{weights.get(embedding + ".weight"), {}, {}, 0, 0};
    if (weights.has(embedding + ".scales")) {
        packed.scales = weights.get(embedding + ".scales");
        packed.biases = weights.biases(embedding);
        packed.mode = weights.mode(embedding);
        const auto quant = weights.quant(embedding);
        packed.group = quant.group_size;
        packed.bits = quant.bits;
    }
    insert(weights, head + ".weight", std::move(packed));
}

// Aggregate the header and tensor writes so macOS can bypass the page cache.
class UncachedFileWriter final : public mx::io::Writer {
public:
    using CancelFn = bool (*)(const void*);
    enum class Sync { normal, full, full_or_normal };
    enum class Publish { direct, atomic };

private:
    static constexpr size_t capacity = 4u << 20;
    static constexpr size_t page = vf::PinnedFdReader::kPage;
    std::string path_;
    std::string destination_;
    std::unique_ptr<void, decltype(&std::free)> buffer_{nullptr, &std::free};
    int fd_ = -1;
    size_t written_ = 0, buffered_ = 0;
    CancelFn cancel_ = nullptr;
    const void* cancel_ctx_ = nullptr;

    void check_cancelled() const {
        if (cancel_ && cancel_(cancel_ctx_)) {
            throw std::system_error(ECANCELED, std::generic_category(), "cache save cancelled");
        }
    }

    void flush() {
        check_cancelled();
        const auto* data = static_cast<const char*>(buffer_.get());
        size_t done = 0, furthest = 0;
        while (done < buffered_) {
            check_cancelled();
            const auto n = ::write(fd_, data + done, buffered_ - done);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) fail("write ", n < 0 ? errno : EIO);
            done += static_cast<size_t>(n);
            // Replay a partial page at its aligned offset after a short sequential write.
            if (const size_t tail = done % page; tail && done < buffered_ && written_ % page == 0) {
                if (done <= furthest) fail("write ", EIO);
                furthest = done;
                off_t pos;
                do { pos = ::lseek(fd_, -static_cast<off_t>(tail), SEEK_CUR); }
                while (pos < 0 && errno == EINTR);
                if (pos < 0) fail("seek ", errno);
                done -= tail;
            }
        }
        written_ += buffered_;
        buffered_ = 0;
    }
    [[noreturn]] void fail(const char* action, int error) const {
        throw std::system_error(error, std::generic_category(), action + path_);
    }
public:
    explicit UncachedFileWriter(const char* path, CancelFn cancel = nullptr,
                                const void* cancel_ctx = nullptr)
        : UncachedFileWriter(path, Publish::direct, cancel, cancel_ctx) {}

    UncachedFileWriter(const char* path, Publish publish, CancelFn cancel = nullptr,
                       const void* cancel_ctx = nullptr)
        : cancel_(cancel), cancel_ctx_(cancel_ctx) {
        if (publish == Publish::atomic && (!path || *path == '\0')) {
            throw std::invalid_argument("empty atomic output path");
        }
        path_ = path;
        if (publish == Publish::atomic) {
            destination_ = path_;
            path_ += ".part";
        }
        void* buffer = nullptr;
        if (::posix_memalign(&buffer, page, capacity) != 0) throw std::bad_alloc();
        buffer_.reset(buffer);
        fd_ = ::open(path_.c_str(), O_CREAT | O_WRONLY | O_TRUNC | O_CLOEXEC, 0644);
        if (fd_ < 0) fail("open ", errno);
#ifdef __APPLE__
        if (::fcntl(fd_, F_NOCACHE, 1) < 0) {
            const int error = errno;
            ::close(fd_);
            if (!destination_.empty()) ::unlink(path_.c_str());
            fail("disable cache for ", error);
        }
#endif
    }
    ~UncachedFileWriter() override {
        if (is_open()) ::close(fd_);
        if (!destination_.empty()) ::unlink(path_.c_str());
    }
    bool is_open() const override { return fd_ >= 0; }
    bool good() const override { return is_open(); }
    size_t tell() override { return written_ + buffered_; }
    std::string label() const override { return path_; }
    void seek(int64_t off, std::ios_base::seekdir way = std::ios_base::beg) override {
        flush();
        check_cancelled();
        const int origin = way == std::ios_base::beg ? SEEK_SET :
                           way == std::ios_base::cur ? SEEK_CUR : SEEK_END;
        const auto pos = ::lseek(fd_, off, origin);
        if (pos < 0) fail("seek ", errno);
        written_ = static_cast<size_t>(pos);
    }
    void write(const char* data, size_t n) override {
        if (!is_open()) throw std::runtime_error("write to closed file " + path_);
        check_cancelled();
        while (n > 0) {
            const size_t count = std::min(n, capacity - buffered_);
            std::memcpy(static_cast<char*>(buffer_.get()) + buffered_, data, count);
            data += count;
            n -= count;
            buffered_ += count;
            if (buffered_ == capacity) flush();
        }
    }
    void finish(Sync sync = Sync::normal) {
        flush();
        check_cancelled();
        int status = -1;
#ifdef __APPLE__
        if (sync != Sync::normal) {
            do { status = ::fcntl(fd_, F_FULLFSYNC); } while (status < 0 && errno == EINTR);
            if (status < 0 && sync == Sync::full) fail("sync ", errno);
        }
#else
        (void)sync;
#endif
        if (status < 0) {
            do { status = ::fsync(fd_); } while (status < 0 && errno == EINTR);
            if (status < 0) fail("sync ", errno);
        }
        if (::close(std::exchange(fd_, -1)) != 0) fail("close ", errno);
        if (!destination_.empty()) {
            if (::rename(path_.c_str(), destination_.c_str()) != 0) fail("rename ", errno);
            destination_.clear();
        }
    }
};

inline std::unordered_map<std::string, std::string> cache_metadata(const Weights& weights) {
    std::ostringstream specs, mxfp4;
    for (const auto& [key, q] : weights.overrides) {
        if (weights.mode(key) == QuantMode::mxfp4) {
            mxfp4 << key << '\n';
        } else {
            specs << q.group_size << ' ' << q.bits << ' ' << key << '\n';
        }
    }
    std::unordered_map<std::string, std::string> meta{{"vesperforge_affine", specs.str()}};
    if (!weights.modes.empty()) meta.emplace("vesperforge_mxfp4", mxfp4.str());
    if (!weights.iq4_nl.empty()) {
        std::ostringstream iq4;
        for (const auto& key : weights.iq4_nl) {
            iq4 << key << '\n';
        }
        meta.emplace("vesperforge_iq4_nl", iq4.str());
    }
    return meta;
}

inline const char* safetensors_dtype(mx::Dtype dtype) {
    switch (dtype) {
    case mx::bool_: return "BOOL";
    case mx::uint8: return "U8";
    case mx::uint16: return "U16";
    case mx::uint32: return "U32";
    case mx::uint64: return "U64";
    case mx::int8: return "I8";
    case mx::int16: return "I16";
    case mx::int32: return "I32";
    case mx::int64: return "I64";
    case mx::float16: return "F16";
    case mx::bfloat16: return "BF16";
    case mx::float32: return "F32";
    case mx::float64: return "F64";
    default: break;
    }
    throw std::runtime_error("unsupported SafeTensors dtype");
}

inline void append_json_string(std::string& out, std::string_view value) {
    static constexpr char hex[] = "0123456789abcdef";
    out.push_back('"');
    for (unsigned char ch : value) {
        switch (ch) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (ch < 0x20) {
                out += "\\u00";
                out.push_back(hex[(ch >> 4) & 0xf]);
                out.push_back(hex[ch & 0xf]);
            } else {
                out.push_back(static_cast<char>(ch));
            }
            break;
        }
    }
    out.push_back('"');
}

// Hold a refcounted snapshot of evaluated contiguous weights so background serialization
// writes pure CPU SafeTensors through UncachedFileWriter with zero MLX calls on worker threads.
class CacheSave {
    std::unordered_map<std::string, Array> tensors;
    std::unordered_map<std::string, std::string> meta;

public:
    explicit CacheSave(const Weights& weights)
        : tensors(weights.tensors), meta(cache_metadata(weights)) {
        std::vector<Array> pending;
        for (auto& [_, tensor] : tensors) {
            if (!tensor.flags().row_contiguous) {
                tensor = mx::contiguous(tensor);
            }
            if (!tensor.is_available() || tensor.has_primitive()) {
                pending.push_back(tensor);
            }
        }
        if (!pending.empty()) {
            mx::eval(pending);
        }
        vf::sync_current_thread_streams();
    }

    void write(const char* path, UncachedFileWriter::CancelFn cancel = nullptr,
               const void* cancel_ctx = nullptr) const {
        if (cancel && cancel(cancel_ctx)) {
            throw std::system_error(ECANCELED, std::generic_category(), "cache save cancelled");
        }
        std::vector<std::pair<std::string_view, const Array*>> ordered;
        ordered.reserve(tensors.size());
        for (const auto& [name, tensor] : tensors) {
            ordered.emplace_back(name, &tensor);
        }
        std::sort(ordered.begin(), ordered.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });

        std::string header;
        header.reserve(4096);
        header.push_back('{');
        bool first = true;
        if (!meta.empty()) {
            std::vector<std::pair<std::string_view, std::string_view>> ordered_meta;
            ordered_meta.reserve(meta.size());
            for (const auto& [k, v] : meta) {
                ordered_meta.emplace_back(k, v);
            }
            std::sort(ordered_meta.begin(), ordered_meta.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            append_json_string(header, "__metadata__");
            header += ":{";
            for (size_t i = 0; i < ordered_meta.size(); ++i) {
                if (i > 0) header.push_back(',');
                append_json_string(header, ordered_meta[i].first);
                header.push_back(':');
                append_json_string(header, ordered_meta[i].second);
            }
            header.push_back('}');
            first = false;
        }

        uint64_t offset = 0;
        for (const auto& [name, tensor] : ordered) {
            if (!first) header.push_back(',');
            first = false;
            const char* dtype = safetensors_dtype(tensor->dtype());
            const uint64_t bytes = static_cast<uint64_t>(tensor->nbytes());
            if (bytes > std::numeric_limits<uint64_t>::max() - offset) {
                throw std::overflow_error("SafeTensors payload offset overflow");
            }
            const uint64_t end = offset + bytes;
            append_json_string(header, name);
            header += ":{\"dtype\":\"";
            header += dtype;
            header += "\",\"shape\":[";
            for (size_t dim = 0; dim < tensor->ndim(); ++dim) {
                if (dim > 0) header.push_back(',');
                header += std::to_string(tensor->shape(static_cast<int>(dim)));
            }
            header += "],\"data_offsets\":[";
            header += std::to_string(offset);
            header.push_back(',');
            header += std::to_string(end);
            header += "]}";
            offset = end;
        }
        header.push_back('}');
        while ((header.size() & 7u) != 0) {
            header.push_back(' ');
        }

        const uint64_t header_len = static_cast<uint64_t>(header.size());
        char len_bytes[8];
        for (int i = 0; i < 8; ++i) {
            len_bytes[i] = static_cast<char>((header_len >> (8 * i)) & 0xffu);
        }

        UncachedFileWriter writer(path, cancel, cancel_ctx);
        writer.write(len_bytes, sizeof(len_bytes));
        writer.write(header.data(), header.size());
        for (const auto& [_, tensor] : ordered) {
            const size_t nbytes = tensor->nbytes();
            if (nbytes > 0) {
                writer.write(tensor->data<const char>(), nbytes);
            }
        }
        writer.finish();
    }
};

inline void save_cache_weights(const Weights& weights, const char* path) {
    CacheSave(weights).write(path);
}

struct CacheCorruptError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

inline bool is_corrupt_cache_exception(const std::exception& e) noexcept {
    if (dynamic_cast<const CacheCorruptError*>(&e) != nullptr) {
        return true;
    }
    if (dynamic_cast<const std::bad_alloc*>(&e) != nullptr ||
        dynamic_cast<const std::system_error*>(&e) != nullptr) {
        return false;
    }
    const std::string_view msg(e.what());
    for (std::string_view non_corrupt : {
             "failed to open GGUF weight cache",
             "failed to duplicate shard descriptor",
             "failed to stat shard descriptor",
             "failed to disable cache",
             "failed to read shard descriptor",
             "Failed to open",
             "out of memory",
             "std::bad_alloc",
             "allocate",
         }) {
        if (msg.find(non_corrupt) != std::string_view::npos) {
            return false;
        }
    }
    for (std::string_view corrupt : {
             "unexpected EOF",
             "invalid GGUF",
             "[load_safetensors]",
             "[safetensor]",
             "JSON",
             "json",
             "header",
             "dtype",
             "shape",
             "offset",
             "truncated",
             "corrupt",
             "parse",
         }) {
        if (msg.find(corrupt) != std::string_view::npos) {
            return true;
        }
    }
    return false;
}

// Keep the cache separate from the destination until every tensor has loaded.
class CacheLoad {
    std::unordered_map<std::string, Array> tensors;
    std::unordered_map<std::string, Quant> overrides;
    std::unordered_map<std::string, QuantMode> modes;
    std::unordered_set<std::string> iq4_nl;
    decltype(tensors)::const_iterator next;

    static std::shared_ptr<vf::PinnedFdReader> open_reader(int fd, const char* path) {
        if (fd >= 0) return std::make_shared<vf::PinnedFdReader>(fd, path);
        const int cache_fd = ::open(path, O_RDONLY);
        if (cache_fd < 0) {
            const int err = errno;
            throw std::system_error(err, std::generic_category(),
                                    std::string("failed to open GGUF weight cache: ") + path);
        }
        try {
            auto reader = std::make_shared<vf::PinnedFdReader>(cache_fd, path);
            ::close(cache_fd);
            return reader;
        } catch (...) {
            ::close(cache_fd);
            throw;
        }
    }

public:
    bool skipped_head = false;

    explicit CacheLoad(const char* path, bool skip_ple = false, bool skip_embed = false)
        : CacheLoad(-1, path, skip_ple, skip_embed) {}

    explicit CacheLoad(int fd, const char* path, bool skip_ple = false, bool skip_embed = false,
                       const char* skip_head_key = nullptr) {
        auto reader = open_reader(fd, path);
        auto [source, metadata] = mx::load_safetensors(std::move(reader), mx::Device::cpu);
        tensors = std::move(source);
        const auto specs = metadata.find("vesperforge_affine");
        if (specs == metadata.end()) throw CacheCorruptError("invalid GGUF weight cache");
        std::istringstream entries(specs->second);
        std::string key;
        Quant q{};
        while (entries >> q.group_size >> q.bits >> key) {
            if ((q.group_size != 32 && q.group_size != 64) ||
                (q.bits != 4 && q.bits != 5 && q.bits != 6 && q.bits != 8) ||
                !tensors.contains(key + ".weight") || !tensors.contains(key + ".scales") ||
                !tensors.contains(key + ".biases") || !overrides.emplace(key, q).second) {
                throw CacheCorruptError("invalid GGUF cache affine tensor");
            }
        }
        if (!entries.eof()) throw CacheCorruptError("invalid GGUF cache quantization table");
        if (const auto meta = metadata.find("vesperforge_mxfp4"); meta != metadata.end()) {
            std::istringstream entries(meta->second);
            while (entries >> key) {
                const auto w = tensors.find(key + ".weight");
                const auto s = tensors.find(key + ".scales");
                if (w == tensors.end() || s == tensors.end() || tensors.contains(key + ".biases") ||
                    w->second.dtype() != mx::uint32 || s->second.dtype() != mx::uint8 ||
                    w->second.ndim() < 2 || w->second.ndim() != s->second.ndim() ||
                    w->second.shape(-1) != 4 * int64_t(s->second.shape(-1)) ||
                    !std::equal(w->second.shape().begin(), w->second.shape().end() - 1,
                                s->second.shape().begin()) ||
                    !overrides.emplace(key, Quant{32, 4}).second) {
                    throw CacheCorruptError("invalid GGUF cache MXFP4 tensor");
                }
                modes.emplace(key, QuantMode::mxfp4);
            }
        }
        if (const auto iq4_meta = metadata.find("vesperforge_iq4_nl"); iq4_meta != metadata.end()) {
            std::istringstream iq4_entries(iq4_meta->second);
            std::string iq4_key;
            while (iq4_entries >> iq4_key) {
                auto it = tensors.find(iq4_key + ".weight");
                if (it == tensors.end() || overrides.contains(iq4_key) ||
                    it->second.ndim() != 2 || it->second.dtype() != mx::uint8 ||
                    it->second.shape(1) <= 0 || it->second.shape(1) % iq4_nl::block_bytes != 0 ||
                    !iq4_nl.insert(iq4_key).second) {
                    throw CacheCorruptError("invalid GGUF cache IQ4_NL tensor");
                }
            }
            if (!iq4_entries.eof()) throw CacheCorruptError("invalid GGUF cache IQ4_NL table");
        }
        if (skip_ple) {
            const auto is_ple_shard = [](const std::string& name) {
                return name.find(".ple.ple_embedding.ngram_embedding.shards.") != std::string::npos;
            };
            const auto is_ple_entry = [&](const auto& entry) { return is_ple_shard(entry.first); };
            std::erase_if(tensors, is_ple_entry);
            std::erase_if(overrides, is_ple_entry);
            std::erase_if(modes, is_ple_entry);
            std::erase_if(iq4_nl, is_ple_shard);
        }
        if (skip_embed) {
            for (const std::string base : {"language_model.model.embed_tokens",
                                           "model.language_model.embed_tokens"}) {
                for (const char* suffix : {".weight", ".scales", ".biases"}) {
                    tensors.erase(base + suffix);
                }
                overrides.erase(base);
                modes.erase(base);
                iq4_nl.erase(base);
            }
        }
        if (skip_head_key) {
            const std::string base(skip_head_key);
            auto weight = tensors.find(base + ".weight");
            if (weight != tensors.end() && weight->second.ndim() == 2 &&
                weight->second.dtype() == mx::bfloat16 && !overrides.contains(base) &&
                !modes.contains(base) && !iq4_nl.contains(base) &&
                !tensors.contains(base + ".scales") && !tensors.contains(base + ".biases")) {
                tensors.erase(weight);
                skipped_head = true;
            }
        }
        next = tensors.cbegin();
    }

    bool step(Weights& weights, uint64_t& bytes) {
        constexpr size_t batch_size = 64;
        std::vector<Array> batch;
        batch.reserve(batch_size);
        bytes = 0;
        for (size_t i = 0; i < batch_size && next != tensors.cend(); ++i, ++next) {
            const auto& tensor = next->second;
            bytes += tensor.nbytes();
            if (!tensor.is_available() || tensor.has_primitive()) {
                batch.push_back(tensor);
            }
        }
        if (!batch.empty()) mx::eval(batch);
        if (next != tensors.cend()) return false;

        weights.tensors.swap(tensors);
        weights.overrides.swap(overrides);
        weights.modes.swap(modes);
        weights.iq4_nl.swap(iq4_nl);
        return true;
    }
};

inline void cache_weights(Weights& weights, const char* path, bool load) {
    if (!load) {
        save_cache_weights(weights, path);
        return;
    }
    CacheLoad cache(path);
    uint64_t bytes;
    while (!cache.step(weights, bytes)) {}
}
}  // namespace vf::gguf
