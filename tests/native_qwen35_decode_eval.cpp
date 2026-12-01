#include "qwen35_decode_eval.hpp"
#include "text_readout.hpp"

#include <array>
#include <cassert>
#include <iostream>

int main() {
    namespace mx = mlx::core;
    using namespace vf::qwen35;
    mx::set_default_device(mx::Device::cpu);

    for (const auto setting : {"", "0", "1", "5", "6", "-2", "2x"}) {
        assert(decode_eval_group(setting, 5) == 0);
    }
    assert(decode_eval_group("2", 5) == 2);

    constexpr size_t layers = 5;
    std::array<Cache, layers> caches;
    auto hidden = mx::array(1);
    DecodeEvaluation evaluation(2, layers);
    for (size_t i = 0; i < layers; ++i) {
        const auto seed = mx::array(static_cast<int>(i) + 1);
        auto& cache = caches[i];
        if (i % 2 == 0) {
            cache.delta.conv_tail = seed * 3;
            cache.delta.recurrent = seed * 5;
        } else {
            cache.keys = seed * 7;
            cache.values = seed * 11;
        }

        // The cache output roots are independent of the hidden graph.
        hidden = hidden * 2 + seed;
        evaluation.keep(cache);
        const bool submitted = evaluation.submit(i + 1, hidden);
        assert(submitted == (i == 1 || i == 3));
    }

    const auto scores = mx::stack({hidden, hidden + 1});
    assert(vf::read_text_scores(scores, {}, [&](const auto&... outputs) {
        evaluation.finish(outputs...);
    }) == 1);
    for (size_t i = 0; i < layers; ++i) {
        const auto check = [&](const std::optional<mx::array>& value, int weight) {
            assert(value && value->is_available() && !value->has_primitive());
            assert(value->item<int>() == (static_cast<int>(i) + 1) * weight);
        };
        const auto& cache = caches[i];
        if (i % 2 == 0) {
            check(cache.delta.conv_tail, 3);
            check(cache.delta.recurrent, 5);
        } else {
            check(cache.keys, 7);
            check(cache.values, 11);
        }
    }
    std::cout << "Qwen 27B grouped readout and cache roots passed on CPU\n";
}
