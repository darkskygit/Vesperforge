#include "../native/glm_router.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string_view>
#include <vector>

namespace {
namespace mx = mlx::core;
namespace router = vf::glm_router;
using vf::Array;

Array input(const mx::Shape& shape, uint32_t seed, float scale) {
    size_t size = 1;
    for (int extent : shape) {
        size *= extent;
    }
    std::vector<float> raw(size);
    for (auto& value : raw) {
        seed = 1664525u * seed + 1013904223u;
        value = static_cast<float>(static_cast<int>(seed >> 16) - 32768) * scale;
    }
    return mx::astype(Array(raw.data(), shape, mx::float32), mx::bfloat16);
}

bool check(int width, std::string_view kind, const Array& weight, const Array& varied_bias) {
    auto x = input({width, router::hidden}, 973, 0.000034f);
    auto bias = varied_bias;
    if (kind == "reverse") {
        x = mx::take(x, mx::arange(width - 1, -1, -1, mx::int32), 0);
    } else if (kind == "ties") {
        x = mx::zeros(x.shape(), x.dtype());
        bias = mx::zeros(bias.shape(), bias.dtype());
    } else if (kind == "saturated") {
        x = x * Array(99.0f, x.dtype());
        bias = mx::zeros(bias.shape(), bias.dtype());
    }
    if (!router::supports(x, weight, bias)) {
        throw std::runtime_error("The router rejected the qualified tensor shape");
    }
    const auto scores = router::score(x, weight, bias, true);
    const auto selected = router::select(scores[0], scores[1]);
    const auto production = router::score(x, weight, bias, false);
    const auto expected = router::compare(x, weight, bias, scores, selected);
    const auto sig_match = router::differences(production[0], scores[0]).item<int>();
    const auto bias_match = router::differences(production[1], scores[1]).item<int>();
    std::cout << "{\"width\":" << width << ",\"case\":\"" << kind
              << "\",\"raw_bit_diff\":" << expected[0]
              << ",\"sigmoid_bit_diff\":" << expected[1]
              << ",\"biased_bit_diff\":" << expected[2]
              << ",\"ordered_ids_diff\":" << expected[3]
              << ",\"weight_bit_diff\":" << expected[4]
              << ",\"production_sigmoid_diff\":" << sig_match
              << ",\"production_biased_diff\":" << bias_match << "}\n";
    return std::all_of(expected.begin(), expected.end(), [](uint64_t n) { return n == 0; }) &&
        sig_match == 0 && bias_match == 0;
}
}  // namespace

int main() {
    mx::set_default_device(mx::Device::gpu);
    const auto weight = input({router::experts, router::hidden}, 683, 0.000008f);
    const auto bias = input({router::experts}, 913, 0.0000025f);
    if (router::supports(mx::zeros({3, router::hidden}, mx::bfloat16), weight, bias) ||
        router::supports(mx::zeros({1, router::hidden}, mx::float32), weight, bias)) {
        return 2;
    }
    bool exact = true;
    for (int width : {1, 2, 4}) {
        for (std::string_view kind : {"regular", "reverse", "ties", "saturated"}) {
            exact = check(width, kind, weight, bias) && exact;
        }
    }
    return exact ? 0 : 1;
}
