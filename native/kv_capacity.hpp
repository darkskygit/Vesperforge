#pragma once

#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace vf {

inline constexpr int kv_capacity(int end, int limit) {
    if (limit < 0 || (limit > 0 && end > limit)) {
        throw std::length_error("KV append exceeds session context");
    }
    const uint64_t safe_end = static_cast<uint64_t>(std::max(end, 0));
    // Jump directly to limit when the remaining headroom is at most one growth step.
    if (limit > 0 && static_cast<uint64_t>(limit) <= 2ull * safe_end) {
        return limit;
    }
    // Grow by powers of two up to 64K rows, then step in fixed 64K pages capped at limit.
    constexpr uint64_t pow2_cap = 65536;
    constexpr uint64_t page_step = 65536;
    const uint64_t growth = safe_end <= pow2_cap
        ? static_cast<uint64_t>(std::bit_ceil(static_cast<unsigned>(std::max(end, 256))))
        : ((safe_end + page_step - 1) / page_step) * page_step;
    if (limit > 0 && growth >= static_cast<uint64_t>(limit)) {
        return limit;
    }
    if (growth > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        throw std::length_error("KV capacity is too large");
    }
    return static_cast<int>(growth);
}

}  // namespace vf
