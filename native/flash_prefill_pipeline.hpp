#pragma once

#include "stream_sync.hpp"
#include "text_weights.hpp"

#include <charconv>
#include <cstdlib>
#include <sys/sysctl.h>
#include <string_view>
#include <vector>

namespace vf::flash_prefill_pipeline {

inline size_t layers_per_group() {
    static const size_t group = []() -> size_t {
        if (const auto* value = std::getenv("VESPERFORGE_FLASH_PREFILL_GROUP")) {
            const std::string_view text(value);
            size_t parsed = 0;
            const auto* end = text.data() + text.size();
            const auto [ptr, ec] = std::from_chars(text.data(), end, parsed);
            if (ec == std::errc{} && ptr == end && parsed > 0 && parsed <= 48) {
                return parsed;
            }
        }
        uint64_t memory = 0;
        size_t size = sizeof(memory);
        return sysctlbyname("hw.memsize", &memory, &size, nullptr, 0) == 0 &&
               size == sizeof(memory) && memory >= (uint64_t{128} << 30) ? 24 : 8;
    }();
    return group;
}
inline constexpr int max_chunk_rows = 8192;

struct Counts {
    uint64_t submissions = 0;
    uint64_t fences = 0;
    uint64_t roots = 0;
};

inline thread_local Counts counts;

inline bool enabled() {
    static const bool requested = [] {
        const auto* value = std::getenv("VESPERFORGE_FLASH_PREFILL_GROUP8");
        if (value) {
            return std::string_view(value) == "1";
        }
        return std::getenv("VESPERFORGE_FLASH_PREFILL_PAIR") == nullptr;
    }();
    return requested && mx::default_device() == mx::Device::gpu;
}

class Pipeline {
public:
    Pipeline() {
        ready_.reserve(layers_per_group() * 8 + 1);
        in_flight_.reserve(layers_per_group() * 8 + 1);
    }

    void keep(const std::optional<Array>& root) {
        if (root) {
            ready_.push_back(*root);
        }
    }

    bool fence() {
        if (in_flight_.empty()) {
            return false;
        }
        mx::eval(in_flight_);
        in_flight_.clear();
        ++counts.fences;
        return true;
    }

    bool submit(const Array& hidden) {
        // Submit the current group first so Metal overlaps it with the predecessor fence.
        counts.roots += ready_.size();
        ready_.push_back(hidden);
        vf::async_eval(ready_);
        const bool fenced = fence();
        in_flight_.swap(ready_);
        ++counts.submissions;
        return fenced;
    }

private:
    std::vector<Array> ready_;
    std::vector<Array> in_flight_;
};

} // namespace vf::flash_prefill_pipeline
