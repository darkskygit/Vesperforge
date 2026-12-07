#include "flash_decode_moe.hpp"

#include <cassert>
#include <iostream>
#include <random>
#include <string_view>

namespace mx = mlx::core;
namespace moe = vf::flash_decode_moe;
using vf::Array;
using vf::Weights;

void check_alias() {
    auto packed = mx::reshape(mx::arange(192), {3, 8, 8});
    auto offset = mx::slice(packed, {1, 0, 0}, {3, 8, 8});
    mx::eval(offset);
    auto view = moe::binding(offset, true);
    assert(view.shape() == mx::Shape({1, 8, 8}));
    assert(view.data_size() == 64);
    assert(view.data_shared_ptr() == offset.data_shared_ptr());
    assert(view.offset() == offset.offset());
    assert(view.data<int>()[0] == 64);
    assert(moe::binding(offset, false).shape() == offset.shape());
    assert(!moe::make_plan(Weights{}, "mlp", true));
}

moe::Projection make_projection(std::mt19937& rng, int k, int n, int bits, int group,
                                int experts) {
    auto packed_shape = mx::Shape{n, k * bits / 32};
    auto meta_shape = mx::Shape{n, k / group};
    if (experts > 0) {
        packed_shape.insert(packed_shape.begin(), experts);
        meta_shape.insert(meta_shape.begin(), experts);
    }
    std::vector<uint32_t> packed((experts > 0 ? experts : 1) * n * k * bits / 32);
    std::vector<float> scales((experts > 0 ? experts : 1) * n * k / group);
    std::vector<float> biases(scales.size());
    for (auto& value : packed) {
        value = rng();
    }
    for (size_t i = 0; i < scales.size(); ++i) {
        scales[i] = float(32 + rng() % 161) / (bits == 4 ? 8192.0F : 131072.0F);
        biases[i] = -scales[i] * float((bits == 4 ? 4 : 100) + rng() % 8);
    }
    auto s = mx::astype(Array(scales.data(), meta_shape), mx::bfloat16);
    auto b = mx::astype(Array(biases.data(), meta_shape), mx::bfloat16);
    mx::eval(s, b);
    return {Array(packed.data(), packed_shape), s, b};
}

moe::Projection alias(const moe::Projection& p) {
    return {moe::binding(p.packed, true), moe::binding(p.scales, true), moe::binding(p.biases, true)};
}

Array linear(const moe::Projection& p, const Array& x, int group, int bits) {
    return mx::quantized_matmul(x, p.packed, p.scales, p.biases, true, group, bits);
}

Array gather(const moe::Projection& p, const Array& x, const Array& ids) {
    return mx::gather_qmm(x, p.packed, p.scales, p.biases, std::nullopt, ids, true, 64, 4);
}

Array swiglu(const Array& gate, const Array& up) {
    return gate * mx::sigmoid(gate) * up;
}

int comparison(const Array& actual, const Array& expected) {
    if (actual.shape() != expected.shape() || actual.dtype() != expected.dtype()) {
        return -1;
    }
    return mx::sum(mx::astype(mx::not_equal(mx::view(actual, mx::uint16),
                                           mx::view(expected, mx::uint16)), mx::int32)).item<int>();
}

int gpu_checks() {
    using moe::width, moe::intermediate, moe::top_k;
    constexpr int experts = 16;
    std::mt19937 rng(1234);
    const moe::Plan full{
        make_projection(rng, width, intermediate, 4, 64, experts),
        make_projection(rng, width, intermediate, 4, 64, experts),
        make_projection(rng, intermediate, width, 4, 64, experts),
        make_projection(rng, width, intermediate, 8, 128, 0),
        make_projection(rng, width, intermediate, 8, 128, 0),
        make_projection(rng, intermediate, width, 8, 128, 0),
        make_projection(rng, width, 1, 8, 64, 0),
        false,
    };
    const moe::Plan view{alias(full.gate), alias(full.up), alias(full.down),
                         full.shared_gate, full.shared_up, full.shared_down, full.shared_selector, true};
    int activation_mismatches = 0;
    int output_mismatches = 0;
    constexpr int cases = 12;
    for (int trial = 0; trial < cases; ++trial) {
        std::vector<float> values(width);
        for (auto& value : values) {
            value = float(int(rng() % 513) - 256) / 512.0F;
        }
        std::array<uint32_t, top_k> selected{};
        std::array<float, top_k> weights{};
        for (int rank = 0; rank < top_k; ++rank) {
            selected[rank] = (trial + rank * 7) % experts;
            weights[rank] = float((trial + rank * 7) % 29 + 1) / 256.0F;
        }
        auto x = mx::astype(Array(values.data(), {1, width}), mx::bfloat16);
        const Array ids(selected.data(), {1, top_k});
        auto scores = mx::astype(Array(weights.data(), {1, top_k}), mx::bfloat16);
        auto in = mx::reshape(x, {1, 1, 1, width});
        auto act = swiglu(gather(full.gate, in, ids), gather(full.up, in, ids));
        auto shared_act = swiglu(linear(*full.shared_gate, x, 128, 8),
                                 linear(*full.shared_up, x, 128, 8));
        auto gate = linear(*full.shared_selector, x, 64, 8);
        auto expected_activation = mx::expand_dims(mx::concatenate({
            mx::reshape(act, {-1}), mx::reshape(shared_act, {-1}), mx::reshape(gate, {-1})}, 0), 0);
        auto down = mx::reshape(gather(full.down, act, ids), {1, top_k, width});
        auto expected = mx::sum(down * mx::expand_dims(scores, -1), -2) +
                        mx::sigmoid(gate) * linear(*full.shared_down, shared_act, 128, 8);
        for (const auto* plan : {&full, &view}) {
            auto out = moe::activate(*plan, x, ids);
            activation_mismatches += comparison(out, expected_activation);
            output_mismatches += comparison(moe::combine(*plan, out, ids, scores), expected);
        }
    }
    std::cout << "{\"cases\":" << cases * 2
              << ",\"activation_mismatches\":" << activation_mismatches
              << ",\"output_mismatches\":" << output_mismatches << "}\n";
    return activation_mismatches != 0 || output_mismatches != 0;
}

int main(int argc, char** argv) {
    mx::set_default_device(mx::Device::cpu);
    check_alias();
    if (argc == 2 && std::string_view(argv[1]) == "--gpu") {
        mx::set_default_device(mx::Device::gpu);
        return gpu_checks();
    }
    return 0;
}
