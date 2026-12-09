#pragma once

#include "text_weights.hpp"

#include <charconv>
#include <cstdlib>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace vf::flash_decode_eval {

inline bool is_ultra_gpu() noexcept {
    static const bool ultra = []() noexcept -> bool {
        try {
            const auto& info = mx::device_info(mx::Device::gpu);
            const auto arch_it = info.find("architecture");
            const auto* arch =
                arch_it == info.end() ? nullptr : std::get_if<std::string>(&arch_it->second);
            if (arch && !arch->empty() && arch->back() == 'd') {
                return true;
            }
            const auto name_it = info.find("device_name");
            const auto* name =
                name_it == info.end() ? nullptr : std::get_if<std::string>(&name_it->second);
            if (name && name->find("Ultra") != std::string::npos) {
                return true;
            }
            if (arch && !arch->empty()) {
                const char tail = arch->back();
                if (tail == 'g' || tail == 'p' || tail == 's') {
                    return false;
                }
            }
        } catch (...) {
        }
        return false;
    }();
    return ultra;
}

inline int group_size(std::string_view setting, int layers) {
    if (setting.empty()) {
        return 1;
    }
    if (setting == "all") {
        return layers;
    }
    int size = 0;
    const auto end = setting.data() + setting.size();
    const auto [next, error] = std::from_chars(setting.data(), end, size);
    return error == std::errc{} && next == end && size > 0 && size <= layers ? size : 1;
}

inline bool boundary(int completed, int layers, int group) {
    return completed < layers && completed % group == 0;
}

// Set VESPERFORGE_FLASH_DECODE_ASYNC_STRIDE=3 or =12 to override the schedule.
// Default: 12 on non-Ultra GPUs for rows <= 2 (keep L=0, 1 early, then submit every 12 layers:
// L=6, 18, 30, ...), and 3 for rows > 2 or on Ultra GPUs (keep L<6, then submit every 3 layers).
inline int eager_stride_from_env(int rows = 1, bool ultra_gpu = is_ultra_gpu()) {
    const char* raw = std::getenv("VESPERFORGE_FLASH_DECODE_ASYNC_STRIDE");
    const int fallback = (rows > 2 || ultra_gpu) ? 3 : 12;
    if (!raw || !*raw) {
        return fallback;
    }
    int val = 0;
    const std::string_view sv(raw);
    const auto [next, err] = std::from_chars(sv.data(), sv.data() + sv.size(), val);
    return (err == std::errc{} && next == sv.data() + sv.size() && val > 0) ? val : fallback;
}

inline bool eager_boundary(int layer, int layers, int stride = 0) {
    if (layer + 1 >= layers) {
        return false;
    }
    const int s = stride > 0 ? stride : eager_stride_from_env();
    if (s == 3) {
        return layer < 6 || layer % 3 == 0;
    }
    return layer < 2 || (layer >= 6 && (layer - 6) % s == 0);
}

struct Counts {
    uint64_t steps = 0;
    uint64_t layer_barriers = 0;
    uint64_t readout_barriers = 0;
    uint64_t verified_cache_arrays = 0;
};

inline thread_local Counts counts;

class Pending {
public:
    Pending(int group, bool verify) : verify_(verify) {
        arrays_.reserve(group * 8 + 2);
    }

    void keep(const std::optional<Array>& array) {
        if (array) {
            arrays_.push_back(*array);
        }
    }

    template<class... Outputs>
    std::pair<std::vector<Array>, size_t> take(const Outputs&... outputs) {
        const auto cache_arrays = arrays_.size();
        (arrays_.push_back(outputs), ...);
        return {std::exchange(arrays_, {}), cache_arrays};
    }

    void finish(std::vector<Array>& arrays, size_t cache_arrays) const {
        if (arrays.empty()) {
            return;
        }
        if (!verify_) {
            mx::eval(std::move(arrays));
            return;
        }
        mx::eval(arrays);
        for (const auto& array : arrays) {
            if (!array.is_available() || array.has_primitive()) {
                throw std::runtime_error("Flash decode did not materialize its outputs");
            }
        }
        counts.verified_cache_arrays += cache_arrays;
        arrays.clear();
    }

    template<class... Outputs>
    void eval(const Outputs&... outputs) {
        const auto cache_arrays = arrays_.size();
        (arrays_.push_back(outputs), ...);
        if (!verify_) {
            mx::eval(std::exchange(arrays_, {}));
            return;
        }
        mx::eval(arrays_);
        for (const auto& array : arrays_) {
            if (!array.is_available() || array.has_primitive()) {
                throw std::runtime_error("Flash decode did not materialize its outputs");
            }
        }
        counts.verified_cache_arrays += cache_arrays;
        arrays_.clear();
    }

private:
    bool verify_;
    std::vector<Array> arrays_;
};

} // namespace vf::flash_decode_eval
