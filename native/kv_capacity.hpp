#pragma once

#include <algorithm>
#include <bit>
#include <limits>
#include <stdexcept>

namespace vf {

inline constexpr int kv_capacity(int end, int limit) {
    if (limit && end > limit) {
        throw std::length_error("KV append exceeds session context");
    }
    const auto growth = std::bit_ceil(static_cast<unsigned>(std::max(end, 256)));
    // Use the final bounded allocation one step early so decoding just
    // beyond a power of two does not have to copy the full prompt.
    if (limit && growth >= static_cast<unsigned>(limit - limit / 2)) {
        return limit;
    }
    if (growth > static_cast<unsigned>(std::numeric_limits<int>::max())) {
        throw std::length_error("KV capacity is too large");
    }
    return static_cast<int>(growth);
}

}  // namespace vf
