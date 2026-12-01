#include "qwen35.hpp"

#include <iostream>
#include <string>

namespace {
using namespace vf;

bool check_layer(const Weights& weights, int layer, bool linear, const std::vector<int>& ends) {
    const auto index = std::to_string(layer);
    const auto& x = weights.get("x_" + index);
    const auto& positions = weights.get("positions_" + index);
    const auto prefix = "language_model.model.layers." + index;
    qwen35::Cache cache;
    attention_detail::RotaryEmbedding rotary;
    bool passed = true;
    int start = 0;

    for (const int end : ends) {
        auto output = qwen35::block(
            weights, prefix, linear,
            mx::slice(x, {start, 0}, {end, qwen35::hidden_size}),
            mx::slice(positions, {start, 0}, {end, 3}), cache, rotary);
        const auto& expected = weights.get("y_" + index + "_" + std::to_string(end));
        if (output.shape() != expected.shape() || output.dtype() != expected.dtype()) {
            return false;
        }
        auto ref = mx::astype(expected, mx::float32);
        auto error = mx::astype(output, mx::float32) - ref;
        const float relative = mx::sqrt(mx::mean(mx::square(error)) /
                                        mx::mean(mx::square(ref))).item<float>();
        const float worst = mx::max(mx::abs(error)).item<float>();
        std::cout << "layer=" << layer << " tokens=" << end << " max_abs=" << worst
                  << " relative_rms=" << relative << '\n';
        passed &= relative <= 0.01f;
        start = end;
    }
    return passed;
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: native_qwen35 FIXTURE.safetensors\n";
        return 2;
    }
    try {
        auto [tensors, metadata] = mx::load_safetensors(argv[1]);
        Weights weights;
        weights.tensors = std::move(tensors);
        for (const auto& [name, spec] : metadata) {
            const auto comma = spec.find(',');
            weights.overrides.emplace(name, Quant{
                std::stoi(spec.substr(0, comma)), std::stoi(spec.substr(comma + 1))});
        }
        bool pass = check_layer(weights, 0, true, {9, 11, 12});
        pass &= check_layer(weights, 3, false, {254, 260, 261});
        return pass ? 0 : 1;
    } catch (const std::exception& failure) {
        std::cerr << failure.what() << '\n';
        return 1;
    }
}
