#pragma once

#include "text_weights.hpp"

#include <algorithm>
#include <cstring>
#include <span>
#include <unordered_map>
#include <vector>

extern "C" {
typedef bool (*VfGlmStreamLookup)(const void* tables, const uint32_t* tokens, size_t count,
                                  uint8_t* weight, uint8_t* scales, uint8_t* biases);
}

namespace vf::glm_mmap_embed {

using StreamLookup = VfGlmStreamLookup;

struct Source {
    const uint8_t* weight = nullptr;
    const uint8_t* scales = nullptr;
    const uint8_t* biases = nullptr;
    const void* stream_tables = nullptr;
    StreamLookup stream_lookup = nullptr;

    explicit operator bool() const {
        return (weight && scales && biases) || (stream_tables && stream_lookup);
    }
};

inline Array lookup(const Source& source, std::span<const uint32_t> tokens, int vocabulary) {
    constexpr int width = 4096;
    constexpr int bits = 8;
    constexpr int group_size = 64;
    constexpr int packed_width = width * bits / 32;
    constexpr int groups = width / group_size;
    const auto pack = [&](std::span<const uint32_t> ids) {
        const auto rows = static_cast<int>(ids.size());
        for (const auto id : ids) {
            if (id >= static_cast<uint32_t>(vocabulary)) {
                throw std::out_of_range("token ID exceeds mapped GLM vocabulary");
            }
        }
        if (source.stream_lookup) {
            const size_t w_bytes = static_cast<size_t>(packed_width) * mx::uint32.size();
            const size_t g_bytes = static_cast<size_t>(groups) * mx::bfloat16.size();
            Array weights(mx::allocator::malloc(ids.size() * w_bytes), {rows, packed_width}, mx::uint32);
            Array scales(mx::allocator::malloc(ids.size() * g_bytes), {rows, groups}, mx::bfloat16);
            Array biases(mx::allocator::malloc(ids.size() * g_bytes), {rows, groups}, mx::bfloat16);
            if (!source.stream_lookup(source.stream_tables, ids.data(), ids.size(),
                                      weights.data<uint8_t>(), scales.data<uint8_t>(),
                                      biases.data<uint8_t>())) {
                throw std::runtime_error("could not stream GLM embedding rows");
            }
            return mx::dequantize(weights, scales, biases, group_size, bits);
        }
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
        return mx::dequantize(weights, scales, biases, group_size, bits);
    };

    if (tokens.size() <= 1) {
        return pack(tokens);
    }
    std::unordered_map<uint32_t, int> slots;
    std::vector<uint32_t> unique;
    std::vector<int> order;
    const auto reserve = std::min(tokens.size(), static_cast<size_t>(vocabulary));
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
