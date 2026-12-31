#include "text.cpp"
#include "flash_fixture.hpp"
#include "metal_pipeline_counter.hpp"

#include <cassert>
#include <iostream>
#include <map>
#include <random>
#include <set>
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
    std::vector<uint32_t> packed(size_t(experts > 0 ? experts : 1) * n * k * bits / 32);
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

namespace fixture = vf::flash_test;

constexpr size_t original_union_routes = 293;

constexpr size_t preserved_union_routes = 407;

constexpr uint64_t union_route_fingerprint(size_t count) {
    uint64_t hash = 14695981039346656037ull;
    for (size_t i = 0; i < count; ++i) {
        const auto& route = moe::union_routes[i];
        for (const int field : {route.hidden, route.group, route.gate_bits, route.down_bits,
                                int(route.decode), route.first_row, route.last_row}) {
            hash = (hash ^ uint64_t(field)) * 1099511628211ull;
        }
    }
    return hash;
}

static_assert(std::size(moe::union_routes) >= original_union_routes);
static_assert(union_route_fingerprint(original_union_routes) == 0xd7a35f8b2c2fd6c3ull);
static_assert(std::size(moe::union_routes) > preserved_union_routes);
static_assert(union_route_fingerprint(preserved_union_routes) == 0xef33a55b43a92a9aull);
static_assert(std::size(moe::union_routes) > 413);
static_assert(union_route_fingerprint(413) == 0x3c26ea364822acbdull);
static_assert(std::size(moe::union_routes) > 421);
static_assert(union_route_fingerprint(421) == 0xeaa872b519f0d72dull);
static_assert(std::size(moe::union_routes) > 422);
static_assert(union_route_fingerprint(422) == 0x232e01f7e6e63f68ull);
constexpr size_t preserved_decode_union_routes = 424;
static_assert(std::size(moe::union_routes) > preserved_decode_union_routes);
static_assert(union_route_fingerprint(preserved_decode_union_routes) == 0xa05dc47f8eb2b48cull);
constexpr size_t preserved_wide_decode_union_routes = 426;
constexpr size_t wide_decode_union_routes = 444;
static_assert(std::size(moe::union_routes) >= wide_decode_union_routes);
static_assert(union_route_fingerprint(preserved_wide_decode_union_routes) == 0x6c2b212992b3fe8full);

void check_union_route_table() {
    // The first 44 routes predate separation at the small-kernel cutoff.
    constexpr size_t legacy_routes = 44;
    for (size_t i = 0; i < std::size(moe::union_routes); ++i) {
        const auto& route = moe::union_routes[i];
        CHECK(route.first_row >= 2 && route.first_row <= route.last_row,
              "invalid union route at index %zu", i);
        if (i >= legacy_routes) {
            CHECK(route.last_row <= moe::ds::kSmallMaxRows || route.first_row > moe::ds::kSmallMaxRows,
                  "union route at index %zu crosses the small-kernel cutoff", i);
        }
        if (i >= preserved_wide_decode_union_routes && i < wide_decode_union_routes) {
            CHECK(route.decode && route.first_row > moe::ds::kSmallMaxRows && route.last_row <= 64,
                  "added union route at index %zu must stay within the wide decode band", i);
        }
        for (size_t j = 0; j < i; ++j) {
            const auto& earlier = moe::union_routes[j];
            if (std::tie(route.hidden, route.group, route.gate_bits, route.down_bits, route.decode) ==
                std::tie(earlier.hidden, earlier.group, earlier.gate_bits, earlier.down_bits, earlier.decode)) {
                CHECK(route.last_row < earlier.first_row || earlier.last_row < route.first_row,
                      "union routes at indices %zu and %zu overlap", j, i);
            }
        }
    }
}

int check_union_moe() {
    struct Format {
        int hidden;
        int bits;
        int down_bits;
        int group;
        std::set<int> widths;
        bool check_rotated;
    };
    std::vector<Format> formats;
    for (const auto& [bits, down_bits, group] : {
             std::tuple{2, 2, 64}, {3, 3, 64}, {4, 4, 64}, {4, 6, 32}, {8, 8, 64}}) {
        formats.push_back({2048, bits, down_bits, group, {3, 12, 18, 36, 97}, true});
    }

    // Sample the endpoints and midpoint of every qualified band.
    std::map<std::tuple<int, int, int, int>, std::set<int>> bands;
    for (const auto& route : moe::union_routes) {
        auto& rows = bands[{route.hidden, route.gate_bits, route.down_bits, route.group}];
        rows.insert({route.first_row, (route.first_row + route.last_row) / 2, route.last_row});
    }
    for (auto& [key, rows] : bands) {
        const auto [hidden, bits, down_bits, group] = key;
        formats.push_back({hidden, bits, down_bits, group, std::move(rows), false});
    }

    constexpr int experts = 16;
    std::mt19937 rng(1492);
    for (const auto& [hidden, bits, down_bits, group, widths, check_rotated] : formats) {
        const int inner = hidden / 4;
        const int topk = hidden == 2560 ? 10 : 8;
        const moe::Plan plan{
            .gate = make_projection(rng, hidden, inner, bits, group, experts),
            .up = make_projection(rng, hidden, inner, bits, group, experts),
            .down = make_projection(rng, inner, hidden, down_bits, group, experts),
            .shared_gate = std::nullopt,
            .shared_up = std::nullopt,
            .shared_down = std::nullopt,
            .shared_selector = std::nullopt,
            .hidden = hidden,
            .intermediate = inner,
            .experts = experts,
            .gu_bits = bits,
            .gu_group = group,
            .down_bits = down_bits,
            .down_group = group,
        };
        std::vector<uint32_t> signs(hidden / 32, 0x531dce0fu);
        vf::oqh::Topology masks;
        masks.add("model.mlp.switch_mlp.gate_proj", 64, hidden, signs.data(), signs.size());
        masks.add("model.mlp.switch_mlp.down_proj", 64, inner, signs.data(), inner / 32);
        signs[0] ^= 0x01340004u;
        masks.add("model.mlp.switch_mlp.up_proj", 64, hidden, signs.data(), signs.size());
        const auto* rotation = masks.find("model.mlp.switch_mlp");
        for (const int rows : widths) {
            const auto finite = fixture::normal({rows, hidden}, rows + 1100, 0.4f);
            const auto backing = mx::concatenate({mx::zeros({2}, mx::bfloat16), mx::flatten(finite)}, 0);
            mx::eval(backing);
            const auto input = mx::reshape(mx::slice(backing, {2}, {2 + rows * hidden}), {rows, hidden});
            mx::eval(input);
            CHECK(reinterpret_cast<uintptr_t>(input.data<void>()) % 16 == 4,
                  "union input must be a 4-byte-offset view");
            std::vector<uint32_t> route_ids(rows * topk);
            for (int row = 0; row < rows; ++row) {
                for (int slot = 0; slot < topk; ++slot) {
                    route_ids[row * topk + slot] = (row + (check_rotated ? 3 : 7) * slot) % (experts - 1);
                }
            }
            const Array ids(route_ids.data(), {rows, topk}, mx::uint32);
            const auto scores = mx::full({rows, topk}, 0.125f, mx::bfloat16);
            const auto reference = [&](const Array& g, const Array& u, const vf::oqh::Mask* dn) {
                const auto project = [&](const moe::Projection& p, const Array& x, int b) {
                    return mx::gather_qmm(x, p.packed, p.scales, p.biases, std::nullopt, ids,
                                          true, group, b);
                };
                auto gate = project(plan.gate, mx::expand_dims(g, std::vector<int>{1, 2}), bits);
                auto up = project(plan.up, mx::expand_dims(u, std::vector<int>{1, 2}), bits);
                auto act = swiglu(gate, up);
                if (dn) act = vf::oqh::fwht(act, *dn);
                auto down = project(plan.down, act, down_bits);
                return mx::sum(mx::squeeze(down, -2) * mx::expand_dims(scores, -1), -2);
            };
            for (const auto* rot : {static_cast<const vf::oqh::Bank*>(nullptr), rotation}) {
                if (rot && !check_rotated) continue;
                const auto run = [&](const Array& x) {
                    auto g = rot ? vf::oqh::fwht(x, *rot->gate) : x;
                    const auto up = rot ? vf::oqh::fwht(x, *rot->up) : x;
                    const auto down = moe::affine_union_down(plan, g, rot ? up : g, ids,
                                                            rot ? rot->down.get() : nullptr);
                    return moe::combine_unsorted(down, scores);
                };
                const auto g = rot ? vf::oqh::fwht(input, *rot->gate) : input;
                const auto u = rot ? vf::oqh::fwht(input, *rot->up) : input;
                const auto actual = run(input);
                CHECK(comparison(actual, reference(g, u, rot ? rot->down.get() : nullptr)) == 0,
                      "union H=%d %d+%d g%d rows=%d rotated=%d must match stock bitwise",
                      hidden, bits, down_bits, group, rows, rot != nullptr);
                const float values[] = {std::numeric_limits<float>::quiet_NaN(),
                    std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
                const auto poison = mx::concatenate({
                    mx::astype(Array(values, {1, 3}), mx::bfloat16),
                    mx::slice(input, {0, 3}, {1, hidden})}, 1);
                const auto poisoned = run(mx::concatenate({poison, mx::slice(input, {1, 0}, {rows, hidden})}));
                CHECK(mx::any(mx::isnan(mx::slice(poisoned, {0, 0}, {1, hidden}))).item<bool>(),
                      "union must retain the poisoned row");
                CHECK(comparison(mx::slice(poisoned, {1, 0}, {rows, hidden}),
                                 mx::slice(actual, {1, 0}, {rows, hidden})) == 0,
                      "union poison must stay within its row");
            }
        }
    }
    std::cout << "union offset, formats, rotation, odd rows and poison failures: " << fixture::failures << '\n';
    return fixture::failures != 0;
}

Array four_byte_view(const Array& value) {
    const auto flat = mx::concatenate({mx::zeros({2}, mx::bfloat16), mx::flatten(value)});
    mx::eval(flat);
    const auto tail = mx::slice(flat, {2}, {static_cast<int>(flat.size())});
    const auto view = mx::reshape(tail, value.shape());
    mx::eval(view);
    CHECK(view.offset() == 4 && reinterpret_cast<uintptr_t>(view.data<void>()) % 16 == 4,
          "input must be a 4-byte-offset device view");
    return view;
}

int check_unsorted_combine() {
    constexpr int rows = 13;
    for (const auto& [hidden, k] : {std::pair{2048, 8}, std::pair{2560, 10}}) {
        const auto down = four_byte_view(fixture::normal({rows, k, hidden}, 460, 0.8f));
        const auto scores = four_byte_view(mx::abs(fixture::normal({rows, k}, 461, 0.6f)) +
                                   mx::full({rows, k}, 0.125f, mx::bfloat16));
        const auto shared = four_byte_view(fixture::normal({rows, hidden}, 462, 0.5f));
        const auto selector = four_byte_view(fixture::normal({rows, 1}, 463, 3.0f));
        const auto expected = mx::sum(down * mx::expand_dims(scores, -1), -2);
        const auto expected_shared = expected + mx::sigmoid(selector) * shared;
        CHECK(comparison(moe::combine_unsorted(down, scores), expected) == 0,
              "unsorted combine H=%d must match the stock reduction bitwise", hidden);
        CHECK(comparison(moe::combine_unsorted_add_shared(down, scores, shared, selector),
                         expected_shared) == 0,
              "unsorted shared combine H=%d must match the stock graph bitwise", hidden);

        const float values[] = {std::numeric_limits<float>::quiet_NaN(),
                                std::numeric_limits<float>::infinity(),
                                -std::numeric_limits<float>::infinity()};
        auto poisoned = down;
        for (int row = 0; row < 3; ++row) {
            poisoned = mx::slice_update(poisoned, mx::full({1, 1, hidden}, values[row], mx::bfloat16),
                                        {row, 0, 0}, {row + 1, 1, hidden});
        }
        poisoned = four_byte_view(poisoned);
        for (bool add_shared : {false, true}) {
            const auto actual = add_shared ? moe::combine_unsorted_add_shared(poisoned, scores, shared, selector)
                                           : moe::combine_unsorted(poisoned, scores);
            const auto& finite = add_shared ? expected_shared : expected;
            CHECK(mx::all(mx::isnan(mx::slice(actual, {0, 0}, {1, hidden}))).item<bool>(),
                  "combine must retain the NaN row");
            for (int row = 1; row < 3; ++row) {
                const auto expected_inf = mx::full({1, hidden}, values[row], mx::bfloat16);
                CHECK(comparison(mx::slice(actual, {row, 0}, {row + 1, hidden}), expected_inf) == 0,
                      "combine must retain the signed infinity row");
            }
            CHECK(comparison(mx::slice(actual, {3, 0}, {rows, hidden}),
                             mx::slice(finite, {3, 0}, {rows, hidden})) == 0,
                  "combine poison must stay within its row");
        }
    }
    return fixture::failures != 0;
}

void fill_union_model(vf::Model& model, const std::string& prefix, int hidden,
                      int gate_bits, int down_bits, int group) {
    const int inner = hidden / 4;
    const int experts = hidden == 2560 ? 512 : 256;
    model.top_k = hidden == 2560 ? 10 : 8;
    model.normalize_top_k = true;
    auto& weights = model.weights;
    std::mt19937 rng(8237);
    const auto fill = [&](const std::string& name, int in, int out, int bits,
                          int group_size, int count) {
        auto p = make_projection(rng, in, out, bits, group_size, count);
        weights.overrides.insert_or_assign(name, vf::Quant{group_size, bits});
        weights.tensors.insert_or_assign(name + ".weight", p.packed);
        weights.tensors.insert_or_assign(name + ".scales", p.scales);
        weights.tensors.insert_or_assign(name + ".biases", p.biases);
    };
    for (const std::string name : {"gate_proj", "up_proj", "down_proj"}) {
        const bool down = name == "down_proj";
        const int in = down ? inner : hidden;
        const int out = down ? hidden : inner;
        fill(prefix + ".switch_mlp." + name, in, out, down ? down_bits : gate_bits, group, experts);
    }
    for (const std::string name : {"gate_proj", "up_proj", "down_proj"}) {
        const bool down = name == "down_proj";
        fill(prefix + ".shared_expert." + name, down ? inner : hidden, down ? hidden : inner, 4, 64, 0);
    }
    fixture::dense(weights, prefix + ".shared_expert_gate.weight", fixture::normal({1, hidden}, 211, 0.03f));
    fixture::dense(weights, prefix + ".gate.weight", fixture::normal({experts, hidden}, 212, 0.03f));
}

void check_added_union_dispatch(bool gpu) {
    const std::string prefix = "model.layers.0.mlp";
    const char* flag = "VESPERFORGE_FLASH_UNION_MOE";
    const char* previous = std::getenv(flag);
    const auto saved = previous ? std::optional<std::string>(previous) : std::nullopt;
    std::map<std::tuple<int, int, int, int>, std::vector<size_t>> formats;
    for (size_t i = original_union_routes; i < std::size(moe::union_routes); ++i) {
        const auto& route = moe::union_routes[i];
        formats[{route.hidden, route.group, route.gate_bits, route.down_bits}].push_back(i);
    }
    const auto union_calls = [] { return moe::ds::w2_union_calls + moe::ds::w2_compact_calls; };
    for (const auto& [key, routes] : formats) {
        const auto [hidden, group, gate_bits, down_bits] = key;
        vf::Model model(false, false);
        model.prefill_gate_up = gpu && vf::flash_prefill_moe::available(hidden, hidden / 4);
        fill_union_model(model, prefix, hidden, gate_bits, down_bits, group);
        for (const size_t index : routes) {
            const auto& route = moe::union_routes[index];
            const bool added = index >= preserved_union_routes;
            vf::precision::Context context;
            context.phase = route.decode ? vf::precision::Phase::decode : vf::precision::Phase::prefill;
            const vf::precision::Scope scope(context);
            moe::State decode;
            const int mid = (route.first_row + route.last_row) / 2;
            auto samples = gpu ? std::set{route.first_row, mid, route.last_row} : std::set{mid};
            if (gpu && added) {
                for (int rows = route.first_row; rows <= route.last_row; ++rows) samples.insert(rows);
            }
            for (const int rows : samples) {
                const auto input = fixture::normal({rows, hidden}, 213 + rows, 0.4f);
                const auto x = gpu && added ? four_byte_view(input) : input;
                const auto before = union_calls();
                if (index >= preserved_decode_union_routes) unsetenv(flag);
                else setenv(flag, "1", 1);
                const auto actual = vf::moe(model, prefix, x, route.decode ? &decode : nullptr, route.decode);
                mx::eval(actual);
                CHECK(union_calls() == before + gpu, "qualified route must use union only on GPU");
                setenv(flag, "0", 1);
                const auto expected = vf::moe(model, prefix, x, route.decode ? &decode : nullptr, route.decode);
                CHECK(actual.nbytes() == expected.nbytes(),
                      "union H=%d %d+%d g%d decode=%d rows=%d must match stock output size",
                      hidden, gate_bits, down_bits, group, route.decode, rows);
                CHECK(comparison(actual, expected) == 0,
                      "union H=%d %d+%d g%d decode=%d rows=%d must match stock bitwise",
                      hidden, gate_bits, down_bits, group, route.decode, rows);
                CHECK(union_calls() == before + gpu, "union opt-out must use stock");
                if (gpu && added && rows == std::max(4, route.first_row)) {
                    const float poison[] = {std::numeric_limits<float>::quiet_NaN(),
                                            std::numeric_limits<float>::infinity(),
                                            -std::numeric_limits<float>::infinity()};
                    auto poisoned = input;
                    for (int row = 0; row < 3; ++row) {
                        poisoned = mx::slice_update(poisoned,
                            mx::full({1, hidden}, poison[row], mx::bfloat16),
                            {row, 0}, {row + 1, hidden});
                    }
                    setenv(flag, "1", 1);
                    const auto isolated = vf::moe(model, prefix, four_byte_view(poisoned),
                                                  route.decode ? &decode : nullptr, route.decode);
                    CHECK(comparison(mx::slice(isolated, {3, 0}, {rows, hidden}),
                                     mx::slice(actual, {3, 0}, {rows, hidden})) == 0,
                          "nonfinite input rows must preserve the other union rows bitwise");
                    CHECK(union_calls() == before + 2, "poisoned sample must use union");
                }
            }
        }
    }
    if (saved) setenv(flag, saved->c_str(), 1);
    else unsetenv(flag);
}

int check_union_dispatch() {
    constexpr int hidden = 2048;
    const std::string prefix = "model.layers.0.mlp";
    const char* flag = "VESPERFORGE_FLASH_UNION_MOE";
    const char* previous = std::getenv(flag);
    const std::optional<std::string> saved = previous ? std::optional<std::string>(previous) : std::nullopt;
    vf::Model model(false, false);
    model.layers.push_back({"model.layers.0", false, false});
    model.layers.push_back({"model.layers.0", false, false});
    fill_union_model(model, prefix, hidden, 4, 4, 64);
    const auto union_calls = [] { return moe::ds::w2_union_calls + moe::ds::w2_compact_calls; };
    const auto calls_before = union_calls();
    setenv(flag, "1", 1);
    pipeline_counter::take();
    vf::prewarm_flash_union_moe(model);
    mx::synchronize();
    CHECK(union_calls() == calls_before, "union warmup must restore projection counters");
    pipeline_counter::take();
    vf::precision::Context context;
    context.phase = vf::precision::Phase::prefill;
    const vf::precision::Scope route(context);
    const auto x = fixture::normal({32, hidden}, 213, 0.4f);
    const auto gpu = vf::moe(model, prefix, x, nullptr);
    mx::eval(gpu);
    mx::synchronize();
    CHECK(union_calls() == calls_before + 1, "qualified GPU prefill must run union MoE");
    for (const auto& kernel : pipeline_counter::take()) {
        CHECK(kernel.find("vf_flash_union_gate_up") == std::string::npos,
              "prefill must reuse a warmed union MoE pipeline");
    }
    setenv(flag, "0", 1);
    CHECK(comparison(gpu, vf::moe(model, prefix, x, nullptr)) == 0,
          "union opt-out must match GPU stock bitwise");
    CHECK(union_calls() == calls_before + 1, "union opt-out must use stock");
    mx::set_default_device(mx::Device::cpu);
    setenv(flag, "1", 1);
    const auto cpu = vf::moe(model, prefix, x, nullptr);
    mx::eval(cpu);
    setenv(flag, "0", 1);
    CHECK(comparison(cpu, vf::moe(model, prefix, x, nullptr)) == 0, "CPU fallback must match CPU stock");
    CHECK(union_calls() == calls_before + 1, "CPU must use stock");
    mx::set_default_device(mx::Device::gpu);
    {
        auto decode_context = context;
        decode_context.phase = vf::precision::Phase::decode;
        const vf::precision::Scope decode_route(decode_context);
        moe::State decode;
        const auto verify = fixture::normal({48, hidden}, 214, 0.4f);
        setenv(flag, "1", 1);
        const auto fused = vf::moe(model, prefix, verify, &decode, true);
        mx::eval(fused);
        CHECK(union_calls() == calls_before + 2, "qualified wide verification must run union MoE");
        setenv(flag, "0", 1);
        CHECK(comparison(fused, vf::moe(model, prefix, verify, &decode, true)) == 0,
              "wide verification must match the stock graph bitwise");
        setenv(flag, "1", 1);
        const auto legacy_before = moe::counts.layers;
        const auto short_verify = mx::slice(verify, {0, 0}, {2, hidden});
        mx::eval(vf::moe(model, prefix, short_verify, &decode, true));
        CHECK(union_calls() == calls_before + 2 && moe::counts.layers == legacy_before + 1,
              "short verification must keep the existing decode fusion");
    }
    if (saved) setenv(flag, saved->c_str(), 1);
    else unsetenv(flag);
    return fixture::failures != 0;
}

int check_heavy_expert_first_and_m8_gate() {
    const char* heavy_flag = "VESPERFORGE_MOE_HEAVY_FIRST";
    const char* prev_heavy = std::getenv(heavy_flag);
    const auto saved_heavy = prev_heavy ? std::optional<std::string>(prev_heavy) : std::nullopt;

    // 1. Small expert_union: mix light (count=1,2) before heavy (count=3,4,6) in first-occurrence order.
    {
        std::vector<uint32_t> route_ids = {
            10, 11, 12, 13, 14, 15, 16, 17,
            10, 14, 20, 21, 14, 15, 15, 22,
            14, 15, 16, 16, 20, 20, 20, 23,
        };
        const Array ids(route_ids.data(), {static_cast<int>(route_ids.size())}, mx::uint32);
        unsetenv(heavy_flag);
        CHECK(moe::ds::heavy_first_enabled(), "HEAVY_FIRST must default to enabled");
        auto table_on = moe::ds::expert_union(ids);
        mx::eval(table_on);
        const auto* t = table_on.data<uint32_t>();
        bool seen_light = false;
        int heavy_slots = 0, light_slots = 0;
        std::vector<uint32_t> seen_routes(route_ids.size(), 0);
        for (size_t slot = 0; slot < route_ids.size(); ++slot) {
            const uint32_t count = t[slot * moe::ds::kMaxTableStride];
            if (count == 0) {
                for (size_t tail = slot + 1; tail < route_ids.size(); ++tail) {
                    CHECK(t[tail * moe::ds::kMaxTableStride] == 0, "expert_union trailing slot must be zero");
                }
                break;
            }
            const uint32_t expert = t[slot * moe::ds::kMaxTableStride + 1];
            if (count >= 3) {
                CHECK(!seen_light, "expert_union heavy slot %zu appeared after a light slot", slot);
                ++heavy_slots;
            } else {
                seen_light = true;
                ++light_slots;
            }
            const size_t max_slot_hits = std::min<size_t>(route_ids.size(), moe::ds::kMaxTableStride - 2);
            const bool count_ok = count <= max_slot_hits;
            CHECK(count_ok, "expert_union slot count out of range");
            if (!count_ok) continue;
            for (uint32_t h = 0; h < count; ++h) {
                const uint32_t rid = t[slot * moe::ds::kMaxTableStride + 2 + h];
                const bool valid = rid < route_ids.size();
                CHECK(valid, "expert_union route_id out of range");
                if (valid) {
                    CHECK(route_ids[rid] == expert, "expert_union route_id mismatch");
                    seen_routes[rid] += 1;
                }
            }
        }
        CHECK(heavy_slots == 4 && light_slots == 8,
              "expert_union expected 4 heavy and 8 light slots, got %d and %d", heavy_slots, light_slots);
        for (uint32_t c : seen_routes) CHECK(c == 1, "expert_union must cover every route exactly once");
    }

    // 2. Compact expert_union_compact across multiple 256-expert chunks (experts=512).
    {
        constexpr int experts = 512;
        std::vector<uint32_t> route_ids;
        // Light experts at low IDs (1..20), heavy experts at both low (5, 19) and high IDs (300, 450, 511).
        for (uint32_t e = 1; e <= 20; ++e) route_ids.push_back(e);
        for (int i = 0; i < 2; ++i) route_ids.push_back(5);   // count=3
        for (int i = 0; i < 4; ++i) route_ids.push_back(19);  // count=5
        for (int i = 0; i < 3; ++i) route_ids.push_back(300); // count=3
        for (int i = 0; i < 6; ++i) route_ids.push_back(450); // count=6
        for (int i = 0; i < 3; ++i) route_ids.push_back(511); // count=3
        route_ids.push_back(260);                             // count=1
        route_ids.push_back(400); route_ids.push_back(400);   // count=2
        const Array ids(route_ids.data(), {static_cast<int>(route_ids.size())}, mx::uint32);
        setenv(heavy_flag, "1", 1);
        auto compact = moe::ds::expert_union_compact(ids, experts);
        mx::eval(compact.meta, compact.hits);
        const auto* m = compact.meta.data<uint32_t>();
        const auto* h = compact.hits.data<uint32_t>();
        const size_t hits_size = compact.hits.size();
        const int max_active = compact.meta.shape(0);
        bool seen_light = false;
        int heavy_slots = 0, light_slots = 0;
        std::vector<uint32_t> seen_routes(route_ids.size(), 0);
        for (int slot = 0; slot < max_active; ++slot) {
            const uint32_t count = m[slot * 3 + 0];
            if (count == 0) {
                for (int tail = slot + 1; tail < max_active; ++tail) {
                    CHECK(m[tail * 3 + 0] == 0, "expert_union_compact trailing slot must be zero");
                }
                break;
            }
            const uint32_t expert = m[slot * 3 + 1];
            const uint32_t off = m[slot * 3 + 2];
            if (count >= 3) {
                CHECK(!seen_light, "expert_union_compact heavy slot %d appeared after light slot", slot);
                ++heavy_slots;
            } else {
                seen_light = true;
                ++light_slots;
            }
            const bool range_ok = off <= hits_size && count <= hits_size - off;
            CHECK(range_ok, "expert_union_compact hit slice out of range");
            if (!range_ok) continue;
            for (uint32_t j = 0; j < count; ++j) {
                const uint32_t rid = h[off + j];
                const bool valid = rid < route_ids.size();
                CHECK(valid, "expert_union_compact route_id out of range");
                if (valid) {
                    CHECK(route_ids[rid] == expert, "expert_union_compact route_id mismatch");
                    seen_routes[rid] += 1;
                }
            }
        }
        CHECK(heavy_slots == 5 && light_slots == 20,
              "expert_union_compact expected 5 heavy and 20 light slots, got %d and %d",
              heavy_slots, light_slots);
        for (uint32_t c : seen_routes) CHECK(c == 1, "expert_union_compact must cover every route once");
    }

    // 3. Bit-exact parity between HEAVY_FIRST=1, HEAVY_FIRST=0, and stock MLX on Qwen4 decode rows=8,16,32,
    //    plus VESPERFORGE_FLASH_UNION_M8=1 vs default=0 dispatch gate check.
    {
        constexpr int hidden = 2048;
        const std::string prefix = "model.layers.0.mlp";
        vf::Model model(false, false);
        fill_union_model(model, prefix, hidden, 4, 4, 64);
        const auto union_calls = [] { return moe::ds::w2_union_calls + moe::ds::w2_compact_calls; };
        const char* m8_flag = "VESPERFORGE_FLASH_UNION_M8";
        const char* prev_m8 = std::getenv(m8_flag);
        const auto saved_m8 = prev_m8 ? std::optional<std::string>(prev_m8) : std::nullopt;
        const char* union_flag = "VESPERFORGE_FLASH_UNION_MOE";
        const char* prev_union = std::getenv(union_flag);
        const auto saved_union = prev_union ? std::optional<std::string>(prev_union) : std::nullopt;

        vf::precision::Context context;
        context.phase = vf::precision::Phase::decode;
        const vf::precision::Scope scope(context);
        moe::State decode;

        for (const int rows : {8, 16, 32}) {
            const auto x = fixture::normal({rows, hidden}, 900 + rows, 0.4f);
            if (rows == 8) {
                unsetenv(m8_flag);
                setenv(union_flag, "1", 1);
                const auto u0 = union_calls();
                const auto f0 = moe::counts.layers;
                const auto default_m8 = vf::moe(model, prefix, x, &decode, true);
                mx::eval(default_m8);
                CHECK(union_calls() == u0 && moe::counts.layers == f0 + 1,
                      "default rows=8 decode must keep flash_decode_moe");
                setenv(m8_flag, "1", 1);
                setenv(heavy_flag, "1", 1);
                const auto u1 = union_calls();
                const auto f1 = moe::counts.layers;
                const auto union_on = vf::moe(model, prefix, x, &decode, true);
                mx::eval(union_on);
                CHECK(union_calls() == u1 + 1 && moe::counts.layers == f1,
                      "VESPERFORGE_FLASH_UNION_M8=1 must route rows=8 through union MoE");
                setenv(heavy_flag, "0", 1);
                const auto union_off = vf::moe(model, prefix, x, &decode, true);
                mx::eval(union_off);
                CHECK(comparison(union_on, default_m8) == 0,
                      "rows=8 union HEAVY_FIRST=1 must match default decode bitwise");
                CHECK(comparison(union_on, union_off) == 0,
                      "rows=8 union HEAVY_FIRST=1 must match HEAVY_FIRST=0 bitwise");
                // Negative case (b): qualified Qwen4 with M8=1 and UNION_MOE=0 must keep flash_decode_moe.
                setenv(m8_flag, "1", 1);
                setenv(union_flag, "0", 1);
                const auto u2 = union_calls();
                const auto f2 = moe::counts.layers;
                const auto m8_union_off = vf::moe(model, prefix, x, &decode, true);
                mx::eval(m8_union_off);
                CHECK(moe::counts.layers == f2 + 1 && union_calls() == u2,
                      "M8=1 with UNION_MOE=0 must keep flash_decode_moe");
                CHECK(comparison(m8_union_off, default_m8) == 0,
                      "M8=1 with UNION_MOE=0 must match default decode bitwise");
                unsetenv(m8_flag);
            } else {
                setenv(union_flag, "1", 1);
                setenv(heavy_flag, "1", 1);
                const auto u1 = union_calls();
                const auto out_on = vf::moe(model, prefix, x, &decode, true);
                mx::eval(out_on);
                CHECK(union_calls() == u1 + 1, "Qwen4 decode rows=%d must route through union MoE", rows);
                setenv(heavy_flag, "0", 1);
                const auto out_off = vf::moe(model, prefix, x, &decode, true);
                mx::eval(out_off);
                setenv(union_flag, "0", 1);
                const auto stock = vf::moe(model, prefix, x, &decode, true);
                mx::eval(stock);
                CHECK(comparison(out_on, out_off) == 0,
                      "Qwen4 decode rows=%d HEAVY_FIRST=1 must match HEAVY_FIRST=0 bitwise", rows);
                CHECK(comparison(out_on, stock) == 0,
                      "Qwen4 decode rows=%d HEAVY_FIRST=1 must match stock bitwise", rows);
            }
        }
        // Negative case (a): Flash (H=2560, E=512, K=10, Q4/Q4, G64) rows=8 with M8=1 must keep flash_decode_moe.
        {
            vf::Model flash_model(false, false);
            fill_union_model(flash_model, prefix, 2560, 4, 4, 64);
            moe::State flash_decode;
            const auto fx = fixture::normal({8, 2560}, 955, 0.4f);
            setenv(m8_flag, "1", 1);
            setenv(union_flag, "1", 1);
            const auto u0 = union_calls();
            const auto f0 = moe::counts.layers;
            const auto out = vf::moe(flash_model, prefix, fx, &flash_decode, true);
            mx::eval(out);
            CHECK(moe::counts.layers == f0 + 1 && union_calls() == u0,
                  "Flash rows=8 with M8=1 must keep flash_decode_moe");
            unsetenv(m8_flag);
        }
        if (saved_m8) setenv(m8_flag, saved_m8->c_str(), 1);
        else unsetenv(m8_flag);
        if (saved_union) setenv(union_flag, saved_union->c_str(), 1);
        else unsetenv(union_flag);
    }

    if (saved_heavy) setenv(heavy_flag, saved_heavy->c_str(), 1);
    else unsetenv(heavy_flag);
    std::cout << "heavy-expert-first and Qwen4 M=8/16/32 union gate failures: "
              << fixture::failures << '\n';
    return fixture::failures != 0;
}

int check_router_logits_wide_rows() {
    for (const auto [hidden, experts] : std::array<std::pair<int, int>, 2>{{{2048, 256}, {2560, 512}}}) {
        const auto w = fixture::normal({experts, hidden}, 7100 + hidden, 0.25f);
        const auto wt = mx::transpose(w);
        for (const int rows : {16, 32}) {
            const auto x = fixture::normal({rows, hidden}, 7200 + hidden + rows, 0.25f);
            const auto calls_before = moe::router_gemv_calls;
            const auto got = moe::router_logits(x, w);
            const auto expected = mx::squeeze(
                mx::matmul(mx::expand_dims(x, 1), mx::expand_dims(wt, 0)), 1);
            mx::eval(got, expected);
            CHECK(moe::router_gemv_calls == calls_before,
                  "router_logits(rows=%d) must not modify 0..8 router_gemv_calls", rows);
            CHECK(comparison(got, expected) == 0,
                  "router_logits(hidden=%d, experts=%d, rows=%d) must match matmul bitwise",
                  hidden, experts, rows);
        }
    }
    std::cout << "router_logits wide rows (16/32) failures: " << fixture::failures << '\n';
    return fixture::failures != 0;
}

int main(int argc, char** argv) {
    mx::set_default_device(mx::Device::cpu);
    check_alias();
    check_union_route_table();
    if (argc == 2 && std::string_view(argv[1]) == "--gpu") {
        pipeline_counter::install();
        mx::set_default_device(mx::Device::gpu);
        const int q8 = gpu_checks();
        const int variable = check_shared_quantization_and_geometry(384, 192, 64);
        const int minimum = check_shared_quantization_and_geometry(32, 32, 32);
        const int low_bit = check_low_bit_decode();
        const int union_moe = check_union_moe();
        const int union_dispatch = check_union_dispatch();
        check_added_union_dispatch(true);
        const int unsorted_combine = check_unsorted_combine();
        const int heavy_first = check_heavy_expert_first_and_m8_gate();
        const int wide_router = check_router_logits_wide_rows();
        return check_dense_shared_selector() || q8 || variable || minimum || low_bit ||
               union_moe || union_dispatch || unsorted_combine || heavy_first || wide_router ||
               fixture::failures;
    }
    check_added_union_dispatch(false);
    return fixture::failures != 0;
}
