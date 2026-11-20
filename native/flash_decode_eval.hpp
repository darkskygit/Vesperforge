#pragma once

#include "text_weights.hpp"

#include <charconv>
#include <cstdlib>
#include <cstdint>
#include <string_view>
#include <utility>
#include <vector>

namespace vf::flash_decode_eval {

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

// Match the installed Qwen4 decode policy. Submit the early layers, then every third.
inline bool eager_boundary(int layer, int layers) {
    return layer + 1 < layers && (layer < 6 || layer % 3 == 0);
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
