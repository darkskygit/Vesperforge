#include "glm53.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace {
namespace mx = mlx::core;
namespace prefill_moe = vf::glm_prefill_moe;
using vf::Array;
using vf::Weights;

void add_q4_expert_proj(Weights& w, std::mt19937& rng, const std::string& prefix,
                        int experts, int out_dim, int in_dim) {
    const int pack = in_dim / 8;
    const int groups = in_dim / 64;
    const size_t total_words = static_cast<size_t>(experts) * out_dim * pack;
    const size_t total_groups = static_cast<size_t>(experts) * out_dim * groups;
    std::vector<uint32_t> packed(total_words);
    std::vector<float> scales(total_groups);
    std::vector<float> biases(total_groups);
    for (auto& word : packed) {
        word = rng();
    }
    for (size_t i = 0; i < total_groups; ++i) {
        const float s = static_cast<float>(32 + (rng() % 161)) / 8192.0f;
        scales[i] = s;
        biases[i] = -7.5f * s;
    }
    w.tensors.emplace(prefix + ".weight",
                      Array(packed.data(), {experts, out_dim, pack}, mx::uint32));
    w.tensors.emplace(prefix + ".scales",
                      mx::astype(Array(scales.data(), {experts, out_dim, groups}), mx::bfloat16));
    w.tensors.emplace(prefix + ".biases",
                      mx::astype(Array(biases.data(), {experts, out_dim, groups}), mx::bfloat16));
}

int bit_mismatches(const Array& a, const Array& b) {
    if (a.shape() != b.shape() || a.dtype() != b.dtype()) {
        return -1;
    }
    return mx::sum(mx::astype(mx::not_equal(mx::view(a, mx::uint16),
                                            mx::view(b, mx::uint16)),
                              mx::int32)).item<int>();
}

float max_abs_diff(const Array& a, const Array& b) {
    return mx::max(mx::abs(mx::astype(a, mx::float32) - mx::astype(b, mx::float32)),
                   false).item<float>();
}

void set_flag(const char* name, const char* value) {
    setenv(name, value, 1);
}

int run_verify(int rows, int experts) {
    mx::set_default_device(mx::Device::gpu);
    if (!mx::metal::is_nax_available()) {
        std::cerr << "NAX GPU unavailable on this host\n";
        return 1;
    }
    if (!prefill_moe::exact_probe(mx::new_stream(mx::Device::gpu))) {
        std::cerr << "GLM prefill MoE exact_probe failed\n";
        return 1;
    }

    std::mt19937 rng(20261203u);
    Weights weights;
    weights.defaults = {64, 4};
    const std::string layer = "model.language_model.layers.3.mlp";
    const std::string switch_prefix = layer + ".switch_mlp.";
    add_q4_expert_proj(weights, rng, switch_prefix + "gate_proj",
                       experts, prefill_moe::intermediate, prefill_moe::hidden);
    add_q4_expert_proj(weights, rng, switch_prefix + "up_proj",
                       experts, prefill_moe::intermediate, prefill_moe::hidden);
    add_q4_expert_proj(weights, rng, switch_prefix + "down_proj",
                       experts, prefill_moe::hidden, prefill_moe::intermediate);

    std::vector<float> x_vals(static_cast<size_t>(rows) * prefill_moe::hidden);
    for (auto& v : x_vals) {
        v = static_cast<float>(static_cast<int>(rng() % 1025) - 512) / 128.0f;
    }
    auto x = mx::astype(Array(x_vals.data(), {rows, prefill_moe::hidden}), mx::bfloat16);

    std::vector<uint32_t> id_vals(static_cast<size_t>(rows) * prefill_moe::active_experts);
    std::vector<float> weight_vals(static_cast<size_t>(rows) * prefill_moe::active_experts);
    for (int t = 0; t < rows; ++t) {
        float sum = 0.0f;
        for (int k = 0; k < prefill_moe::active_experts; ++k) {
            const size_t idx = static_cast<size_t>(t) * prefill_moe::active_experts + k;
            id_vals[idx] = static_cast<uint32_t>((t * 17 + k * 29 + (rng() % 7)) % experts);
            const float w = static_cast<float>((rng() % 64) + 1);
            weight_vals[idx] = w;
            sum += w;
        }
        for (int k = 0; k < prefill_moe::active_experts; ++k) {
            const size_t idx = static_cast<size_t>(t) * prefill_moe::active_experts + k;
            weight_vals[idx] = (weight_vals[idx] / sum) * 2.5f;
        }
    }
    const Array ids(id_vals.data(), {rows, prefill_moe::active_experts}, mx::uint32);
    const Array route_weights(weight_vals.data(), {rows, prefill_moe::active_experts}, mx::float32);

    // 1. Direct operator parity: compiled clamped SwiGLU and mapped_gate_up vs baseline mx::take.
    auto flat = mx::reshape(ids, {-1});
    auto order = mx::argsort(flat);
    auto sorted_ids = mx::take(flat, order, 0);
    auto row_map = mx::floor_divide(order, Array(prefill_moe::active_experts, mx::uint32));
    const prefill_moe::Packed gate_packed{
        weights.get(switch_prefix + "gate_proj.weight"),
        weights.get(switch_prefix + "gate_proj.scales"),
        weights.get(switch_prefix + "gate_proj.biases"),
    };
    const prefill_moe::Packed up_packed{
        weights.get(switch_prefix + "up_proj.weight"),
        weights.get(switch_prefix + "up_proj.scales"),
        weights.get(switch_prefix + "up_proj.biases"),
    };
    auto ref_act = prefill_moe::reference_gate_up(x, gate_packed, up_packed, sorted_ids, row_map);
    auto nax_act = prefill_moe::mapped_gate_up(x, gate_packed, up_packed, sorted_ids, row_map);
    const int gate_up_bit_diff = bit_mismatches(nax_act, ref_act);

    auto sorted_x = mx::expand_dims(mx::take(x, row_map, 0), 1);
    auto stock_gate = weights.expert(sorted_x, sorted_ids, switch_prefix + "gate_proj", true);
    auto stock_up = weights.expert(sorted_x, sorted_ids, switch_prefix + "up_proj", true);
    auto compiled_act = prefill_moe::clamped_swiglu_compiled(stock_gate, stock_up);
    const int compiled_bit_diff = bit_mismatches(compiled_act, ref_act);

    // 2. End-to-end vf::glm53::moe comparison across ablation flags.
    vf::glm_decode_moe::State state;
    auto run_moe = [&](const char* lhs, const char* gate_up, const char* compiled, const char* ws) {
        set_flag("VESPERFORGE_GLM_MOE_LHS_INDICES", lhs);
        set_flag("VESPERFORGE_GLM_PREFILL_GATE_UP", gate_up);
        set_flag("VESPERFORGE_GLM_COMPILED_MOE_ACT", compiled);
        set_flag("VESPERFORGE_GLM_MOE_WEIGHTED_SUM", ws);
        vf::glm_router::Selection selection{ids, route_weights};
        auto out = vf::glm53::moe(weights, layer, x, 3, true, state, nullptr, true, selection);
        mx::eval(out);
        return out;
    };

    const auto baseline = run_moe("0", "0", "0", "0");
    const auto lhs_compiled = run_moe("1", "0", "1", "0");
    const auto nax_fused = run_moe("1", "1", "1", "0");
    const auto full_fused = run_moe("1", "1", "1", "1");

    const int lhs_bit_diff = bit_mismatches(lhs_compiled, baseline);
    const float lhs_max_diff = max_abs_diff(lhs_compiled, baseline);
    const int nax_bit_diff = bit_mismatches(nax_fused, baseline);
    const float full_max_diff = max_abs_diff(full_fused, baseline);

    std::cout << "{\"rows\":" << rows
              << ",\"experts\":" << experts
              << ",\"gate_up_bit_diff\":" << gate_up_bit_diff
              << ",\"compiled_bit_diff\":" << compiled_bit_diff
              << ",\"lhs_indices_bit_diff\":" << lhs_bit_diff
              << ",\"lhs_indices_max_abs_diff\":" << lhs_max_diff
              << ",\"nax_fused_bit_diff\":" << nax_bit_diff
              << ",\"full_fused_max_abs_diff\":" << full_max_diff
              << "}\n";

    const bool ok = gate_up_bit_diff == 0 && compiled_bit_diff == 0 &&
                    lhs_bit_diff == 0 && nax_bit_diff == 0 && full_max_diff <= 1e-2f;
    return ok ? 0 : 1;
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--check-headers") {
            mx::set_default_device(mx::Device::cpu);
            const auto source = vf::flash_prefill_moe::metal_header();
            const std::string_view epilogue(vf::omlx_moe::clamped_gate_up_source);
            const bool ready = source.find("struct BaseNAXFrag") != std::string::npos &&
                               source.find("void gather_db") != std::string::npos &&
                               source.find("Minimum") != std::string::npos &&
                               source.find("Sigmoid") != std::string::npos &&
                               source.find("#include \"mlx/") == std::string::npos &&
                               epilogue.find("gather_db<T, Q, G, 2, true, true>") != std::string::npos;
            std::cout << "{\"header_ready\":" << (ready ? "true" : "false") << "}\n";
            return ready ? 0 : 1;
        }
        int rows = 128;
        int experts = 32;
        if (argc == 2 && std::string_view(argv[1]) == "--glm-full") {
            rows = 1024;
            experts = vf::glm53::routed;
        }
        return run_verify(rows, experts);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
