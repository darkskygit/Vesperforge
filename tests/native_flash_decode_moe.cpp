#include "text.cpp"
#include "flash_fixture.hpp"
#include "metal_pipeline_counter.hpp"

#include <cassert>
#include <iostream>
#include <random>
#include <string_view>

namespace mx = mlx::core;
namespace moe = vf::flash_decode_moe;
using vf::Array;
using vf::Weights;

const Array& vf_vision_embedding_array(const void*) {
    throw std::logic_error("vision embedding is unavailable in this test");
}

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

Array gather(const moe::Projection& p, const Array& x, const Array& ids, int group = 64) {
    return mx::gather_qmm(x, p.packed, p.scales, p.biases, std::nullopt, ids, true, group, 4);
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

int check_dense_shared_selector() {
    constexpr int h = 2048, inner = 512, experts = 256, k = 8;
    assert(moe::dense_selector_qualified(moe::width));
    std::mt19937 rng(9275);
    const auto sample = [](const mx::Shape& shape, int seed, float scale) {
        return mx::astype(mx::random::normal(shape, mx::float32, 0.f, scale,
                                            mx::random::key(seed)), mx::bfloat16);
    };
    Weights weights;
    const auto put = [&](const std::string& name, const moe::Projection& proj, int group, int bits) {
        weights.tensors.insert_or_assign(name + ".weight", proj.packed);
        weights.tensors.insert_or_assign(name + ".scales", proj.scales);
        weights.tensors.insert_or_assign(name + ".biases", proj.biases);
        weights.overrides.insert_or_assign(name, vf::Quant{group, bits});
    };
    // Only the first few experts are read. Pad their bank to the checkpoint geometry.
    const auto bank = make_projection(rng, h, inner, 4, 64, k);
    const auto resize = [&](const Array& value, int rows) {
        return mx::reshape(mx::pad(mx::flatten(value), {{0, int(value.size()) * (experts / k - 1)}}),
                           {experts, rows, int(value.size()) / k / rows});
    };
    const auto routed = [&](int rows) {
        return moe::Projection{resize(bank.packed, rows), resize(bank.scales, rows), resize(bank.biases, rows)};
    };
    auto gate = routed(inner);
    auto down = routed(h);
    mx::eval(gate.packed, gate.scales, gate.biases, down.packed, down.scales, down.biases);
    put("mlp.switch_mlp.gate_proj", gate, 64, 4);
    put("mlp.switch_mlp.up_proj", gate, 64, 4);
    put("mlp.switch_mlp.down_proj", down, 64, 4);

    const std::string selector = "mlp.shared_expert_gate";
    auto weight = sample({1, h}, 4319, 0.05f);
    mx::eval(weight);
    weights.tensors.emplace(selector + ".weight", weight);
    int selector_mismatches = 0;
    int activation_mismatches = 0;
    int output_mismatches = 0;
    constexpr int trials = 8;
    const auto before = moe::counts.shared_layers;
    for (int group : {32, 64}) {
        const auto sg = make_projection(rng, h, inner, 8, group, 0);
        const auto su = make_projection(rng, h, inner, 8, group, 0);
        const auto sd = make_projection(rng, inner, h, 8, group, 0);
        put("mlp.shared_expert.gate_proj", sg, group, 8);
        put("mlp.shared_expert.up_proj", su, group, 8);
        put("mlp.shared_expert.down_proj", sd, group, 8);
        const auto plan = moe::make_plan(weights, "mlp", true);
        assert(plan && plan->fuse_shared() && plan->dense_selector && !plan->shared_selector);
        assert(plan->selector_group == group);
        for (int trial = 0; trial < trials; ++trial) {
            const int rows = trial + 1;
            const auto x = sample({rows, h}, 3121 + trial, 0.5f);
            const auto ids = mx::tile(mx::expand_dims(mx::arange(k, mx::uint32), 0), {rows, 1});
            const auto scores = mx::abs(sample({rows, k}, 13 + trial, 0.1f));
            const auto lane_qmv = [&](const moe::Projection& p, const Array& value) {
                return mx::squeeze(mx::quantized_matmul(mx::expand_dims(value, 1), mx::expand_dims(p.packed, 0),
                    mx::expand_dims(p.scales, 0), mx::expand_dims(p.biases, 0), true, group, 8), 1);
            };
            const auto expected_selector = weights.linear(x, selector, rows > 1);
            const auto act = moe::activate(*plan, x, ids);
            const auto shared_act = swiglu(lane_qmv(sg, x), lane_qmv(su, x));
            selector_mismatches += comparison(mx::slice(act, {0, (k + 1) * inner},
                                                          {rows, (k + 1) * inner + 1}), expected_selector);
            activation_mismatches += comparison(mx::slice(act, {0, k * inner},
                                                            {rows, (k + 1) * inner}), shared_act);
            const auto routed_act = moe::activate(*plan, x, ids, false);
            const auto expected = moe::combine(*plan, routed_act, ids, scores, false) +
                mx::sigmoid(expected_selector) * lane_qmv(sd, shared_act);
            output_mismatches += comparison(moe::combine(*plan, act, ids, scores), expected);
        }
    }
    weights.tensors.emplace(selector + ".fast.weight", Array(0));
    const auto plan = moe::make_plan(weights, "mlp", true);
    assert(plan && !plan->fuse_shared() && !plan->dense_selector);
    const auto launches = moe::counts.shared_layers - before;
    std::cout << "{\"bf16_selector_cases\":" << trials * 2
              << ",\"fused_shared_launches\":" << launches
              << ",\"selector_mismatches\":" << selector_mismatches
              << ",\"activation_mismatches\":" << activation_mismatches
              << ",\"output_mismatches\":" << output_mismatches << "}\n";
    return launches != trials * 2 || selector_mismatches != 0 ||
        activation_mismatches != 0 || output_mismatches != 0;
}

int check_shared_quantization_and_geometry(int hidden, int inner, int group) {
    constexpr int experts = 16;
    std::mt19937 rng(9182);
    Weights weights;
    const auto put = [&](const std::string& name, const moe::Projection& p, int bits) {
        weights.tensors.insert_or_assign(name + ".weight", p.packed);
        weights.tensors.insert_or_assign(name + ".scales", p.scales);
        weights.tensors.insert_or_assign(name + ".biases", p.biases);
        weights.overrides.insert_or_assign(name, vf::Quant{group, bits});
    };
    const auto gate = make_projection(rng, hidden, inner, 4, group, experts);
    const auto up = make_projection(rng, hidden, inner, 4, group, experts);
    const auto down = make_projection(rng, inner, hidden, 4, group, experts);
    put("mlp.switch_mlp.gate_proj", gate, 4);
    put("mlp.switch_mlp.up_proj", up, 4);
    put("mlp.switch_mlp.down_proj", down, 4);
    const auto x = mx::astype(mx::random::normal({1, hidden}, mx::float32, 0.0f, 0.4f,
                                                 mx::random::key(19)), mx::bfloat16);
    int failures = 0;
    int cases = 0;
    for (int bits : {2, 3, 4, 5, 6, 8}) {
        const auto sg = make_projection(rng, hidden, inner, bits, group, 0);
        const auto su = make_projection(rng, hidden, inner, bits, group, 0);
        const auto sd = make_projection(rng, inner, hidden, bits, group, 0);
        const auto sel = make_projection(rng, hidden, 1, bits, group, 0);
        put("mlp.shared_expert.gate_proj", sg, bits);
        put("mlp.shared_expert.up_proj", su, bits);
        put("mlp.shared_expert.down_proj", sd, bits);
        put("mlp.shared_expert_gate", sel, bits);
        const auto plan = moe::make_plan(weights, "mlp", true);
        assert(plan && plan->fuse_shared() && plan->shared_bits == bits && plan->selector_bits == bits);
        const auto shared_act = swiglu(linear(sg, x, group, bits), linear(su, x, group, bits));
        const auto selector = linear(sel, x, group, bits);
        const auto shared = mx::sigmoid(selector) * linear(sd, shared_act, group, bits);
        for (int k = 1; k <= 15; ++k) {
            assert(moe::supported_top_k(k, experts));
            const auto ids = mx::reshape(mx::arange(k, mx::uint32), {1, k});
            const auto scores = mx::astype(mx::random::uniform(0.f, 1.f, {1, k}, mx::float32,
                                                              mx::random::key(k)), mx::bfloat16);
            const auto input = mx::reshape(x, {1, 1, 1, hidden});
            const auto act = swiglu(gather(gate, input, ids, group), gather(up, input, ids, group));
            const auto projected = mx::reshape(gather(down, act, ids, group), {1, k, hidden});
            const auto ref = mx::sum(projected * mx::expand_dims(scores, -1), -2) + shared;
            const auto fused = moe::activate(*plan, x, ids);
            const auto shared_rows = mx::slice(fused, {0, k * inner}, {1, (k + 1) * inner});
            const auto selector_cell = mx::slice(fused, {0, (k + 1) * inner}, {1, (k + 1) * inner + 1});
            const int mismatch = comparison(shared_rows, shared_act) + comparison(selector_cell, selector) +
                comparison(moe::combine(*plan, fused, ids, scores), ref);
            if (mismatch) std::cerr << "bits=" << bits << " k=" << k << " mismatches=" << mismatch << '\n';
            failures += mismatch != 0;
            ++cases;
        }
    }
    assert(!moe::supported_top_k(0, experts) && !moe::supported_top_k(16, experts) &&
           !moe::supported_top_k(2, 1) && !moe::supported_qmv(4, 64, 63));
    std::cout << "shared affine geometry " << hidden << 'x' << inner << " cases: " << cases
              << ", failed: " << failures << '\n';
    return failures != 0;
}

int check_low_bit_decode() {
    namespace fixture = vf::flash_test;
    const auto geo = fixture::geometry("80b");
    constexpr int experts = 16;
    constexpr int group = 64;
    constexpr uint8_t layers[]{1};
    void* handle = nullptr;
    fixture::ok(vf_text_model_new(layers, 1, fixture::eos_token, geo.top_k, true, group, 4,
                                 0, false, false, &handle, fixture::error_buffer,
                                 sizeof(fixture::error_buffer)), "model");
    const std::unique_ptr<void, decltype(&vf_text_model_free)> owner(handle, vf_text_model_free);
    vf_text_flash_batch_defaults(handle);
    auto& model = *static_cast<vf::Model*>(handle);
    auto& w = model.weights;
    const auto prefix = model.layers.front().prefix;
    const auto mlp = prefix + ".mlp";
    fixture::affine(w, vf::embedding_name, {32, geo.hidden}, group, 8, 11);
    fixture::affine(w, vf::head_name, {32, geo.hidden}, group, 8, 12);
    fixture::hyper_connection(w, vf::mixer_name, geo, false, 20);
    fixture::hyper_connection(w, prefix + ".attn_hyper_connection", geo, true, 21);
    fixture::hyper_connection(w, prefix + ".mlp_hyper_connection", geo, true, 22);
    fixture::gdn_layer(w, prefix, geo, 23);
    fixture::dense(w, mlp + ".gate.weight", fixture::normal({experts, geo.hidden}, 24, 0.03f));

    const auto decode = [&](const Array& input) {
        moe::State state;
        return vf::moe(model, mlp, input,
                       moe::flag("VESPERFORGE_FLASH_DECODE_MOE", true) ? &state : nullptr,
                       input.shape(0) > 1);
    };
    const auto finite = fixture::normal({2, geo.hidden}, 801, 0.4f);
    const auto raw = mx::concatenate({mx::zeros({2}, mx::bfloat16), mx::flatten(finite)}, 0);
    mx::eval(raw);
    const auto sliced = mx::reshape(mx::slice(raw, {2}, {2 + 2 * geo.hidden}), {2, geo.hidden});
    mx::eval(sliced);
    CHECK(reinterpret_cast<uintptr_t>(sliced.data<void>()) % 16 == 4, "input must be a 4-byte-offset view");
    std::vector<float> special(geo.hidden, 0.0f);
    special[0] = std::numeric_limits<float>::quiet_NaN();
    special[1] = std::numeric_limits<float>::infinity();
    special[2] = -std::numeric_limits<float>::infinity();
    special[3] = -0.0f;
    const auto poisoned = mx::concatenate({
        mx::astype(Array(special.data(), {1, geo.hidden}), mx::bfloat16),
        mx::slice(sliced, {1, 0}, {2, geo.hidden})}, 0);
    const auto second = [&](const Array& value) {
        return mx::slice(value, {1, 0}, {2, geo.hidden});
    };

    const char* flag = "VESPERFORGE_FLASH_DECODE_MOE";
    const char* previous = std::getenv(flag);
    const std::optional<std::string> saved = previous ? std::optional<std::string>(previous) : std::nullopt;
    std::set<int> warmed_gate_bits, warmed_down_bits;
    for (const auto& [gate_bits, down_bits] : {std::pair{2, 2}, {3, 3}, {2, 4}, {3, 4}, {3, 6}}) {
        const auto expert = mlp + ".switch_mlp";
        const auto shared = mlp + ".shared_expert";
        fixture::affine(w, expert + ".gate_proj", {experts, geo.inner, geo.hidden}, group, gate_bits, 31);
        fixture::affine(w, expert + ".up_proj", {experts, geo.inner, geo.hidden}, group, gate_bits, 32);
        fixture::affine(w, expert + ".down_proj", {experts, geo.hidden, geo.inner}, group, down_bits, 33);
        fixture::affine(w, shared + ".gate_proj", {geo.inner, geo.hidden}, group, gate_bits, 34);
        fixture::affine(w, shared + ".up_proj", {geo.inner, geo.hidden}, group, gate_bits, 35);
        fixture::affine(w, shared + ".down_proj", {geo.hidden, geo.inner}, group, down_bits, 36);
        fixture::affine(w, mlp + ".shared_expert_gate", {1, geo.hidden}, group, gate_bits, 37);
        setenv(flag, "1", 1);
        pipeline_counter::take();
        auto roots = vf::flash_decode_warmup(model, 2, 1);
        mx::eval(roots);
        mx::synchronize();
        const auto pipelines = pipeline_counter::take();
        const auto saw = [&](std::string_view name) {
            return std::any_of(pipelines.begin(), pipelines.end(),
                               [&](const std::string& kernel) { return kernel.find(name) != std::string::npos; });
        };
        if (warmed_gate_bits.insert(gate_bits).second) {
            CHECK(saw("vf_flash_decode_expert_gate_up"),
                  "warmup must build the %d-bit gate/up kernel", gate_bits);
        }
        if (warmed_down_bits.insert(down_bits).second) {
            CHECK(saw("vf_flash_decode_expert_down_reduce"),
                  "warmup must build the %d-bit down kernel", down_bits);
        }

        const auto before = moe::counts.layers;
        const auto fused = decode(sliced);
        mx::eval(fused);
        mx::synchronize();
        CHECK(moe::counts.layers == before + 1, "GPU must use fused %d+%d", gate_bits, down_bits);
        for (const auto& kernel : pipeline_counter::take()) {
            CHECK(kernel.find("vf_flash_decode_expert_") == std::string::npos,
                  "request rebuilt a warmed decode kernel");
        }
        const auto poisoned_output = decode(poisoned);
        CHECK(mx::any(mx::isnan(mx::slice(poisoned_output, {0, 0}, {1, geo.hidden}))).item<bool>(),
              "poisoned row must still contain a NaN for %d+%d", gate_bits, down_bits);
        CHECK(comparison(second(poisoned_output), second(fused)) == 0,
              "NaN row must leave the adjacent finite row unchanged for %d+%d", gate_bits, down_bits);

        setenv(flag, "0", 1);
        const auto stock_count = moe::counts.layers;
        CHECK(comparison(fused, decode(sliced)) == 0, "4-byte-offset %d+%d GPU output must match stock",
              gate_bits, down_bits);
        CHECK(moe::counts.layers == stock_count, "environment opt-out must avoid fusion");

        mx::set_default_device(mx::Device::cpu);
        setenv(flag, "1", 1);
        const auto cpu = decode(sliced);
        setenv(flag, "0", 1);
        CHECK(comparison(cpu, decode(sliced)) == 0, "CPU must keep the stock %d+%d path",
              gate_bits, down_bits);
        CHECK(moe::counts.layers == stock_count, "CPU must avoid fusion");
        mx::set_default_device(mx::Device::gpu);
    }
    if (saved) setenv(flag, saved->c_str(), 1);
    else unsetenv(flag);
    std::cout << "low-bit decode, warmup, offset slice, NaN isolation, and fallback failures: "
              << fixture::failures << '\n';
    return fixture::failures != 0;
}

int main(int argc, char** argv) {
    mx::set_default_device(mx::Device::cpu);
    check_alias();
    if (argc == 2 && std::string_view(argv[1]) == "--gpu") {
        pipeline_counter::install();
        mx::set_default_device(mx::Device::gpu);
        const int q8 = gpu_checks();
        const int variable = check_shared_quantization_and_geometry(384, 192, 64);
        const int minimum = check_shared_quantization_and_geometry(32, 32, 32);
        const int low_bit = check_low_bit_decode();
        return check_dense_shared_selector() || q8 || variable || minimum || low_bit;
    }
    return 0;
}
