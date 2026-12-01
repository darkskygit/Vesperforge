#include "qwen35.hpp"

#include <array>
#include <cassert>
#include <iostream>

namespace {
using namespace vf;
using namespace vf::qwen35;

constexpr int width = 64;
constexpr int lanes = 4;
constexpr int delta_width = gdn::value_heads * gdn::dim;

void projection(Weights& weights, const std::string& name, int input, int output) {
    auto w = mx::random::uniform(-0.04f, 0.04f, {output, input}, mx::bfloat16);
    auto tensors = mx::quantize(w, 32, 4);
    weights.tensors.emplace(name + ".weight", tensors[0]);
    weights.tensors.emplace(name + ".scales", tensors[1]);
    weights.tensors.emplace(name + ".biases", tensors[2]);
}

void check_optional(const std::optional<Array>& actual, const std::optional<Array>& expected) {
    assert(actual.has_value() == expected.has_value());
    if (actual) {
        assert(mx::array_equal(*actual, *expected).item<bool>());
    }
}

void check(const Weights& weights, const Array& input, bool linear) {
    std::array<Cache, lanes> serial, grouped;
    const attention_detail::RotaryEmbedding rotary;
    for (int i = 0; i < lanes; ++i) {
        auto rows = mx::slice(input, {i, 0}, {i + 1, width});
        const int32_t position[] = {i * 3, i * 3, i * 3};
        for (auto* caches : {&serial, &grouped}) {
            for (int step = 0; step <= i; ++step) {
                auto value = attention_block(weights, "layer", linear, rows,
                    Array(position, {1, 3}, mx::int32), (*caches)[i], rotary);
                mx::eval(value);
            }
        }
    }

    std::vector<Array> expected;
    std::array<AttentionLane, lanes> view{};
    for (int i = 0; i < lanes; ++i) {
        auto row = mx::slice(input, {i, 0}, {i + 1, width});
        const int32_t offset = 9 + i * 7;
        const int32_t position[] = {offset, offset, offset};
        expected.push_back(attention_block(weights, "layer", linear, row,
            Array(position, {1, 3}, mx::int32), serial[i], rotary));
        view[i] = {&grouped[i], offset};
    }

    auto actual = batch_attention(weights, "layer", linear, input, view, rotary, true);
    assert(mx::array_equal(actual, mx::concatenate(std::move(expected), 0)).item<bool>());
    for (int i = 0; i < lanes; ++i) {
        assert(grouped[i].length == serial[i].length);
        check_optional(grouped[i].keys, serial[i].keys);
        check_optional(grouped[i].values, serial[i].values);
        check_optional(grouped[i].delta.conv_tail, serial[i].delta.conv_tail);
        check_optional(grouped[i].delta.recurrent, serial[i].delta.recurrent);
    }
}
}

int main() {
    mx::set_default_device(mx::Device::cpu);
    mx::random::seed(186);
    Weights w;
    w.defaults = {32, 4};
    for (const auto& [name, input, output] : std::array<std::tuple<const char*, int, int>, 9>{{
        {"self_attn.q_proj", width, 2 * query_width},
        {"self_attn.k_proj", width, kv_heads * head_dim},
        {"self_attn.v_proj", width, kv_heads * head_dim},
        {"self_attn.o_proj", query_width, width},
        {"linear_attn.in_proj_qkv", width, gdn::channels},
        {"linear_attn.in_proj_z", width, delta_width},
        {"linear_attn.in_proj_a", width, gdn::value_heads},
        {"linear_attn.in_proj_b", width, gdn::value_heads},
        {"linear_attn.out_proj", delta_width, width},
    }}) {
        projection(w, std::string("layer.") + name, input, output);
    }
    w.tensors.emplace("layer.self_attn.q_norm.weight", mx::ones({head_dim}, mx::bfloat16));
    w.tensors.emplace("layer.self_attn.k_norm.weight", mx::ones({head_dim}, mx::bfloat16));
    w.tensors.emplace("layer.linear_attn.conv1d.weight",
        mx::random::uniform(-0.12f, 0.12f, {gdn::channels, gdn::conv_width, 1}, mx::bfloat16));
    w.tensors.emplace("layer.linear_attn.A_log", mx::zeros({gdn::value_heads}));
    w.tensors.emplace("layer.linear_attn.dt_bias", mx::ones({gdn::value_heads}, mx::bfloat16));
    w.tensors.emplace("layer.linear_attn.norm.weight", mx::ones({gdn::dim}, mx::bfloat16));

    auto input = mx::random::uniform(-0.35f, 0.35f, {lanes, width}, mx::bfloat16);
    check(w, input, false);
    check(w, input, true);
    assert((shared_attention_layers == std::array<uint64_t, 2>{1, 1}));
    std::cout << "Four-lane DenseQwen attention and all cache roots matched serial BF16 on CPU\n";
}
