#include "../native/glm_decode_moe.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {
namespace mx = mlx::core;
namespace moe = vf::glm_decode_moe;
using vf::Array;

moe::Projection projection(int inputs, int outputs, int experts, int bits, uint32_t seed) {
    const int pack = inputs * bits / 32;
    const int groups = inputs / 64;
    const int rows = outputs * experts;
    auto base = mx::arange(0, rows * pack, mx::uint32);
    auto packed = (base + Array(seed)) * Array(1664525u) + Array(1013904223u);
    auto sample = mx::arange(0, rows * groups, mx::int32);
    auto values = mx::astype(mx::remainder(sample + Array(static_cast<int>(seed)), Array(29)), mx::float32);
    auto scales = mx::astype((values + 1.0f) * 0.0003f, mx::bfloat16);
    auto biases = mx::astype((values - 15.0f) * 0.0007f, mx::bfloat16);
    return {mx::reshape(packed, {experts, outputs, pack}),
        mx::reshape(scales, {experts, outputs, groups}),
        mx::reshape(biases, {experts, outputs, groups})};
}

bool compare(const moe::Plan& plan, int width, bool reverse, bool repeated) {
    auto base = mx::reshape(mx::arange(0, width * moe::width, mx::int32), {width, moe::width});
    auto input = mx::astype((mx::astype(mx::remainder(base, Array(91)), mx::float32) - 32.0f)
        * 0.003f, mx::bfloat16);
    std::vector<uint32_t> id_data(width * moe::top_k);
    std::vector<float> weight_data(width * moe::top_k);
    for (int lane = 0; lane < width; ++lane) {
        for (int slot = 0; slot < moe::top_k; ++slot) {
            const int index = lane * moe::top_k + slot;
            id_data[index] = (slot * 3 + (repeated ? 0 : lane)) % moe::top_k;
            weight_data[index] = static_cast<float>((slot + 2) * (lane + 1)) / 256.0f;
        }
    }
    auto ids = Array(id_data.data(), {width, moe::top_k}, mx::uint32);
    auto weights = Array(weight_data.data(), {width, moe::top_k}, mx::float32);
    if (reverse) {
        auto order = mx::arange(width - 1, -1, -1, mx::int32);
        input = mx::take(input, order, 0);
        ids = mx::take(ids, order, 0);
        weights = mx::take(weights, order, 0);
    }
    const auto wide_act = moe::activate(plan, input, ids, false);
    const auto wide = moe::combine(plan, wide_act, ids, weights, false);
    auto rows = mx::split(input, width, 0);
    auto picks = mx::split(ids, width, 0);
    auto scores = mx::split(weights, width, 0);
    std::vector<Array> acts, outputs;
    for (int lane = 0; lane < width; ++lane) {
        auto act = moe::activate(plan, rows[lane], picks[lane], false);
        acts.push_back(mx::reshape(act, {1, moe::top_k, moe::intermediate}));
        outputs.push_back(moe::combine(plan, act, picks[lane], scores[lane], false));
    }
    auto same = [](const Array& a, const Array& b) {
        return mx::array_equal(mx::view(a, mx::uint16), mx::view(b, mx::uint16)).item<bool>();
    };
    bool activations_exact = same(wide_act, mx::concatenate(acts, 0));
    bool outputs_exact = same(wide, mx::concatenate(outputs, 0));
    std::cout << "{\"width\":" << width << ",\"reverse\":" << reverse << ",\"repeated_experts\":"
              << repeated << ",\"activations_exact\":" << activations_exact
              << ",\"outputs_exact\":" << outputs_exact << "}\n";
    return activations_exact && outputs_exact;
}
}

int main() {
    mx::set_default_device(mx::Device::gpu);
    constexpr int n = moe::intermediate, m = moe::width, e = moe::top_k;
    const moe::Plan plan{projection(m,n,e,4,23), projection(m,n,e,4,97),
        projection(n,m,e,4,67), projection(m,n,1,8,77),
        projection(m,n,1,8,113), projection(n,m,1,8,37)};
    bool exact = true;
    for (int width : {2, 4}) {
        for (bool reverse : {false, true}) {
            for (bool repeated : {false, true}) {
                exact = compare(plan, width, reverse, repeated) && exact;
            }
        }
    }
    return exact ? 0 : 1;
}
