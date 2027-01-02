#pragma once

#include "stream_sync.hpp"
#include "qwen35.hpp"

#include <charconv>
#include <string_view>

namespace vf::qwen35 {

inline int decode_eval_group(std::string_view setting, size_t layers) {
    if (setting.empty()) {
        return 0;
    }
    int group = 0;
    const auto end = setting.data() + setting.size();
    const auto [next, error] = std::from_chars(setting.data(), end, group);
    return error == std::errc{} && next == end && group >= 2 &&
           static_cast<size_t>(group) < layers ? group : 0;
}

class DecodeEvaluation {
public:
    DecodeEvaluation(int group, size_t layers, size_t lanes = 1, bool fence_previous = false)
        : group_(group), layers_(layers), fence_previous_(fence_previous) {
        roots_.reserve(layers * lanes * 2 + 2);
        if (fence_previous_) {
            in_flight_.reserve(static_cast<size_t>(group) * lanes * 2 + 1);
        }
    }

    void keep(const Cache& cache) {
        // Retain the updated buffers, including state that the hidden output may not use.
        for (const auto* root : {&cache.delta.conv_tail, &cache.delta.recurrent,
                                 &cache.keys, &cache.values}) {
            if (*root) {
                roots_.push_back(**root);
            }
        }
        if (cache.rot4) {
            for (const auto* root : {&cache.rot4->sink_keys, &cache.rot4->sink_values,
                                     &cache.rot4->k_packed, &cache.rot4->k_scale,
                                     &cache.rot4->v_packed, &cache.rot4->v_scale}) {
                if (*root) {
                    roots_.push_back(**root);
                }
            }
        }
    }

    void keep(const Array& root) {
        roots_.push_back(root);
    }

    bool fence() {
        if (in_flight_.empty()) {
            return false;
        }
        mx::eval(in_flight_);
        in_flight_.clear();
        return true;
    }

    bool submit(size_t completed, const Array& hidden) {
        if (completed == layers_ || completed % group_ != 0) {
            return false;
        }

        std::vector<Array> ready(roots_.begin() + submitted_, roots_.end());
        ready.push_back(hidden);
        if (fence_previous_) {
            // Queue this group before waiting on the previous one, so the GPU never
            // idles while the host encodes: two groups are in flight at most.
            vf::async_eval(ready);
            fence();
            in_flight_ = std::move(ready);
            roots_.clear();
            submitted_ = 0;
            return true;
        }
        vf::async_eval(std::move(ready));
        submitted_ = roots_.size();
        return true;
    }

    template<class... Outputs>
    void finish(const Outputs&... outputs) {
        // Wait for every cache root before the next token can reuse this session.
        fence();
        (roots_.push_back(outputs), ...);
        mx::eval(std::move(roots_));
        roots_.clear();
        submitted_ = 0;
    }

private:
    int group_;
    size_t layers_;
    bool fence_previous_;
    size_t submitted_ = 0;
    std::vector<Array> roots_;
    std::vector<Array> in_flight_;
};

} // namespace vf::qwen35
