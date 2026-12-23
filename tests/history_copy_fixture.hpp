#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

// A repeated span of 24 tokens that ends the committed history and also occurs earlier, where
// `continuation` follows it.
inline std::vector<uint32_t> repeated_history(std::span<const int32_t> continuation) {
    std::vector<uint32_t> span(24);
    for (size_t i = 0; i < span.size(); ++i) span[i] = 1000 + static_cast<uint32_t>(i);
    auto history = span;
    history.insert(history.end(), continuation.begin(), continuation.end());
    history.push_back(2000);
    history.insert(history.end(), span.begin(), span.end());
    return history;
}
