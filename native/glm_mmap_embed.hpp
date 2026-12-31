#pragma once

#include <mlx/mlx.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

extern "C" {
typedef bool (*VfGlmStreamLookup)(const void* tables, const uint32_t* tokens, size_t count,
                                  uint8_t* weight, uint8_t* scales, uint8_t* biases);
}

namespace vf::glm_mmap_embed {

namespace mx = mlx::core;
using Array = mx::array;
using StreamLookup = VfGlmStreamLookup;
using RawDecodeFn = Array (*)(const Array&, int rows, int width, uint32_t gguf_encoding);

struct Source {
    const uint8_t* weight = nullptr;
    const uint8_t* scales = nullptr;
    const uint8_t* biases = nullptr;
    const void* stream_tables = nullptr;
    StreamLookup stream_lookup = nullptr;
    std::string prefix;
    int vocab_size = 0;
    int hidden_size = 4096;
    int bits = 8;
    int group_size = 64;
    bool f16_data = false;
    uint32_t gguf_encoding = UINT32_MAX;
    int raw_row_bytes = 0;
    RawDecodeFn raw_decode = nullptr;

    explicit operator bool() const {
        return (weight && scales && biases) || (stream_tables && stream_lookup);
    }
};

inline Array lookup(const Source& source, std::span<const uint32_t> tokens, int vocabulary) {
    const int vocab = source.vocab_size > 0 ? source.vocab_size : vocabulary;
    const int width = source.hidden_size;
    if (tokens.empty()) {
        return mx::zeros({0, width}, mx::bfloat16);
    }
    const auto pack = [&](std::span<const uint32_t> ids) {
        const auto rows = static_cast<int>(ids.size());
        for (const auto id : ids) {
            if (id >= static_cast<uint32_t>(vocab)) {
                throw std::out_of_range("token ID exceeds mapped embedding vocabulary");
            }
        }
        if (source.stream_lookup) {
            if (source.gguf_encoding != UINT32_MAX) {
                const auto bytes = ids.size() * source.raw_row_bytes;
                Array raw(mx::allocator::malloc(bytes), {rows, source.raw_row_bytes}, mx::uint8);
                if (!source.stream_lookup(source.stream_tables, ids.data(), ids.size(),
                                          raw.data<uint8_t>(), nullptr, nullptr)) {
                    throw std::runtime_error("could not stream embedding rows");
                }
                return source.raw_decode(raw, rows, width, source.gguf_encoding);
            }
            if (source.bits == 0) {
                const auto dtype = source.f16_data ? mx::float16 : mx::bfloat16;
                const size_t w_bytes = static_cast<size_t>(width) * dtype.size();
                Array weights(mx::allocator::malloc(ids.size() * w_bytes), {rows, width}, dtype);
                if (!source.stream_lookup(source.stream_tables, ids.data(), ids.size(),
                                          weights.data<uint8_t>(), nullptr, nullptr)) {
                    throw std::runtime_error("could not stream embedding rows");
                }
                return source.f16_data ? mx::astype(weights, mx::bfloat16) : weights;
            }
            const int packed_width = width * source.bits / 32;
            const int groups = width / source.group_size;
            const auto scale_dtype = source.f16_data ? mx::float16 : mx::bfloat16;
            const size_t w_bytes = static_cast<size_t>(packed_width) * mx::uint32.size();
            const size_t g_bytes = static_cast<size_t>(groups) * scale_dtype.size();
            Array weights(mx::allocator::malloc(ids.size() * w_bytes), {rows, packed_width}, mx::uint32);
            Array scales(mx::allocator::malloc(ids.size() * g_bytes), {rows, groups}, scale_dtype);
            Array biases(mx::allocator::malloc(ids.size() * g_bytes), {rows, groups}, scale_dtype);
            if (!source.stream_lookup(source.stream_tables, ids.data(), ids.size(),
                                      weights.data<uint8_t>(), scales.data<uint8_t>(),
                                      biases.data<uint8_t>())) {
                throw std::runtime_error("could not stream embedding rows");
            }
            if (source.f16_data) {
                scales = mx::astype(scales, mx::bfloat16);
                biases = mx::astype(biases, mx::bfloat16);
            }
            return mx::dequantize(weights, scales, biases, source.group_size, source.bits);
        }
        const int packed_width = width * source.bits / 32;
        const int groups = width / source.group_size;
        const auto stage = [&](const uint8_t* base, int columns, mx::Dtype dtype) {
            const size_t bytes = columns * dtype.size();
            Array array(mx::allocator::malloc(ids.size() * bytes), {rows, columns}, dtype);
            auto* dst = array.data<uint8_t>();
            for (const auto id : ids) {
                std::memcpy(dst, base + id * bytes, bytes);
                dst += bytes;
            }
            return array;
        };
        auto weights = stage(source.weight, packed_width, mx::uint32);
        auto scales = stage(source.scales, groups, mx::bfloat16);
        auto biases = stage(source.biases, groups, mx::bfloat16);
        // Use the same MLX dequantization, device and dtype as a resident lookup.
        return mx::dequantize(weights, scales, biases, source.group_size, source.bits);
    };

    if (tokens.size() <= 1) {
        return pack(tokens);
    }
    std::unordered_map<uint32_t, int> slots;
    std::vector<uint32_t> unique;
    std::vector<int> order;
    const auto reserve = std::min(tokens.size(), static_cast<size_t>(vocab));
    slots.reserve(reserve);
    unique.reserve(reserve);
    order.reserve(tokens.size());
    for (auto id : tokens) {
        auto [slot, inserted] = slots.try_emplace(id, static_cast<int>(unique.size()));
        if (inserted) {
            unique.push_back(id);
        }
        order.push_back(slot->second);
    }
    auto embedded = pack(unique);
    if (unique.size() == tokens.size()) {
        return embedded;
    }
    return mx::take(embedded, Array(order.begin(), {static_cast<int>(order.size())}, mx::int32), 0);
}

}  // namespace vf::glm_mmap_embed
