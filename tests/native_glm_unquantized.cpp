// GLM load-time weight preparation for unquantized and packed checkpoints (GPU).
//
//   U1  stack_experts on BF16 experts stacks only `.weight` in expert order
//   U2  stack_experts on affine experts still stacks `.weight`, `.scales` and `.biases`
//   U3  prepare_mla_weights reads a BF16 kv_b_proj directly and splits it like the
//       dequantized affine one
//
// c++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" \
//   -isystem "$MLX_ROOT/include/metal_cpp" tests/native_glm_unquantized.cpp \
//   -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o target/native_glm_unquantized
// target/native_glm_unquantized
#include "glm53.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {
using namespace vf;
using namespace vf::glm53;

bool same(const Array& a, const Array& b) {
    return a.shape() == b.shape() && a.dtype() == b.dtype() &&
        mx::array_equal(mx::view(a, mx::uint8), mx::view(b, mx::uint8)).item<bool>();
}

Array expert_value(int expert, int rows, int cols) {
    return mx::astype(mx::add(mx::reshape(mx::arange(rows * cols, mx::float32), {rows, cols}),
                              Array(float(expert) * 0.5f)), mx::bfloat16);
}

bool unquantized_experts() {
    Weights w;
    const int layer = 3;
    const auto prefix = layer_name(layer) + ".mlp.";
    std::vector<Array> expected;
    for (int e = 0; e < routed; ++e) {
        expected.push_back(expert_value(e, 2, 4));
        for (const auto* projection : {"gate_proj", "up_proj", "down_proj"}) {
            w.tensors.emplace(prefix + "experts." + std::to_string(e) + "." + projection + ".weight",
                              expert_value(e, 2, 4));
        }
    }
    stack_experts(w, layer);
    const auto stacked = mx::stack(expected, 0);
    bool ok = true;
    for (const auto* projection : {"gate_proj", "up_proj", "down_proj"}) {
        const auto bank = prefix + "switch_mlp." + projection;
        ok = ok && same(w.get(bank + ".weight"), stacked) && !w.has(bank + ".scales") &&
            !w.has(prefix + "experts.0." + projection + ".weight");
    }
    return ok;
}

bool affine_experts() {
    Weights w;
    const int layer = 4;
    const auto prefix = layer_name(layer) + ".mlp.";
    std::vector<Array> weights, scales;
    for (int e = 0; e < routed; ++e) {
        auto packed = mx::quantize(expert_value(e, 8, 64), 64, 4);
        weights.push_back(packed[0]);
        scales.push_back(packed[1]);
        for (const auto* projection : {"gate_proj", "up_proj", "down_proj"}) {
            const auto name = prefix + "experts." + std::to_string(e) + "." + projection;
            w.tensors.emplace(name + ".weight", packed[0]);
            w.tensors.emplace(name + ".scales", packed[1]);
            w.tensors.emplace(name + ".biases", packed[2]);
        }
    }
    stack_experts(w, layer);
    const auto bank = prefix + "switch_mlp.up_proj";
    return same(w.get(bank + ".weight"), mx::stack(weights, 0)) &&
        same(w.get(bank + ".scales"), mx::stack(scales, 0)) && w.has(bank + ".biases");
}

bool mla_weights() {
    const std::string p = layer_name(3) + ".self_attn.";
    const int rows = heads * 2 * q_dim;
    auto dense = mx::astype(mx::sin(mx::multiply(
        mx::reshape(mx::arange(rows * rank, mx::float32), {rows, rank}), Array(0.0137f))), mx::bfloat16);
    Weights plain;
    plain.tensors.emplace(p + "kv_b_proj.weight", dense);
    std::optional<Array> key, value;
    prepare_mla_weights(plain, key, value, p);

    auto packed = mx::quantize(dense, 64, 8);
    Weights affine;
    affine.defaults = {64, 8};
    affine.tensors.emplace(p + "kv_b_proj.weight", packed[0]);
    affine.tensors.emplace(p + "kv_b_proj.scales", packed[1]);
    affine.tensors.emplace(p + "kv_b_proj.biases", packed[2]);
    std::optional<Array> affine_key, affine_value;
    prepare_mla_weights(affine, affine_key, affine_value, p);

    const auto split = mx::reshape(dense, {heads, 2 * q_dim, rank});
    const auto restored = mx::reshape(mx::dequantize(packed[0], packed[1], packed[2], 64, 8),
                                      {heads, 2 * q_dim, rank});
    return same(*key, mx::slice(split, {0, 0, 0}, {heads, q_dim, rank})) &&
        same(*value, mx::slice(split, {0, q_dim, 0}, {heads, 2 * q_dim, rank})) &&
        same(*affine_key, mx::slice(restored, {0, 0, 0}, {heads, q_dim, rank})) &&
        same(*affine_value, mx::slice(restored, {0, q_dim, 0}, {heads, 2 * q_dim, rank}));
}

bool stack_experts_clears_cache_zero_ulp() {
    mx::synchronize();
    mx::clear_cache();
    Weights w;
    const int layer = 5;
    const auto prefix = layer_name(layer) + ".mlp.";
    std::vector<Array> expected;
    expected.reserve(routed);
    for (int e = 0; e < routed; ++e) {
        auto ref = expert_value(e, 16, 64);
        mx::eval(ref);
        expected.push_back(ref);
        for (const auto* projection : {"gate_proj", "up_proj", "down_proj"}) {
            auto t = expert_value(e, 16, 64);
            mx::eval(t);
            w.tensors.emplace(prefix + "experts." + std::to_string(e) + "." + projection + ".weight",
                              std::move(t));
        }
    }
    auto stacked = mx::stack(expected, 0);
    mx::eval(stacked);
    expected.clear();
    mx::synchronize();
    mx::clear_cache();

    stack_experts(w, layer);
    const size_t cached_after = mx::get_cache_memory();
    bool ok = cached_after == 0;
    for (const auto* projection : {"gate_proj", "up_proj", "down_proj"}) {
        const auto bank = prefix + "switch_mlp." + projection;
        ok = ok && same(w.get(bank + ".weight"), stacked) &&
            !w.has(prefix + "experts.0." + projection + ".weight");
    }
    return ok;
}

int failures = 0;

void report(const char* name, bool passed) {
    std::printf("%-62s %s\n", name, passed ? "0 ULP" : "FAIL");
    failures += !passed;
}
} // namespace

int main() {
    try {
        mx::set_default_device(mx::Device::gpu);
        report("U1 unquantized experts stack only .weight", unquantized_experts());
        report("U2 affine experts stack weight, scales and biases", affine_experts());
        report("U3 kv_b_proj BF16 and affine MLA weight preparation", mla_weights());
        report("U4 stack_experts clears cache with 0-ULP parity", stack_experts_clears_cache_zero_ulp());
    } catch (const std::exception& error) {
        std::fprintf(stderr, "native_glm_unquantized: %s\n", error.what());
        return 2;
    }
    return failures == 0 ? 0 : 1;
}
