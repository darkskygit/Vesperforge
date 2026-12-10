#include "glm53.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <string_view>
#include <sys/sysctl.h>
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
    Array packed(mx::allocator::malloc(total_words * sizeof(uint32_t)),
                 {experts, out_dim, pack}, mx::uint32);
    Array scales(mx::allocator::malloc(total_groups * sizeof(mx::bfloat16_t)),
                 {experts, out_dim, groups}, mx::bfloat16);
    Array biases(mx::allocator::malloc(total_groups * sizeof(mx::bfloat16_t)),
                 {experts, out_dim, groups}, mx::bfloat16);
    auto* words = packed.data<uint32_t>();
    auto* scale_data = scales.data<mx::bfloat16_t>();
    auto* bias_data = biases.data<mx::bfloat16_t>();
    for (size_t i = 0; i < total_words; ++i) {
        words[i] = rng();
    }
    for (size_t i = 0; i < total_groups; ++i) {
        const float scale = static_cast<float>(32 + (rng() % 161)) / 8192.0f;
        scale_data[i] = mx::bfloat16_t(scale);
        bias_data[i] = mx::bfloat16_t(-7.5f * scale);
    }
    w.tensors.emplace(prefix + ".weight", std::move(packed));
    w.tensors.emplace(prefix + ".scales", std::move(scales));
    w.tensors.emplace(prefix + ".biases", std::move(biases));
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

    mx::synchronize();
    mx::clear_cache();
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
    const auto [gate_up_bit_diff, compiled_bit_diff] = [&] {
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
        return std::pair{gate_up_bit_diff, compiled_bit_diff};
    }();
    mx::synchronize();
    mx::clear_cache();

    // 2. End-to-end vf::glm53::moe comparison across ablation flags.
    vf::glm_decode_moe::State state;
    auto run_moe = [&](const char* gate_up, const char* compiled, const char* ws) {
        set_flag("VESPERFORGE_GLM_PREFILL_GATE_UP", gate_up);
        set_flag("VESPERFORGE_GLM_COMPILED_MOE_ACT", compiled);
        set_flag("VESPERFORGE_GLM_MOE_WEIGHTED_SUM", ws);
        vf::glm_router::Selection selection{ids, route_weights};
        auto out = vf::glm53::moe(weights, layer, x, 3, true, state, nullptr, true, selection);
        mx::eval(out);
        return out;
    };

    const auto baseline = run_moe("0", "0", "0");
    const int compiled_moe_diff = bit_mismatches(run_moe("0", "1", "0"), baseline);
    const int nax_bit_diff = bit_mismatches(run_moe("1", "1", "0"), baseline);
    const float full_max_diff = max_abs_diff(run_moe("1", "1", "1"), baseline);

    std::cout << "{\"rows\":" << rows
              << ",\"experts\":" << experts
              << ",\"gate_up_bit_diff\":" << gate_up_bit_diff
              << ",\"compiled_bit_diff\":" << compiled_bit_diff
              << ",\"compiled_moe_bit_diff\":" << compiled_moe_diff
              << ",\"nax_fused_bit_diff\":" << nax_bit_diff
              << ",\"full_fused_max_abs_diff\":" << full_max_diff
              << "}\n";

    const bool ok = gate_up_bit_diff == 0 && compiled_bit_diff == 0 &&
                    compiled_moe_diff == 0 && nax_bit_diff == 0 && full_max_diff <= 1e-2f;
    return ok ? 0 : 1;
}
}  // namespace

int main(int argc, char** argv) {
    try {
        std::string_view mode, coverage;
        for (int i = 1; i < argc; ++i) {
            const std::string_view arg(argv[i]);
            auto& slot = arg == "--compact" || arg == "--full" ? coverage : mode;
            if (!slot.empty()) {
                return 2;
            }
            slot = arg;
        }
        if (mode == "--check-headers") {
            mx::set_default_device(mx::Device::cpu);
            const auto source = vf::flash_prefill_moe::metal_header();
            const std::string_view epilogue(vf::omlx_moe::clamped_gate_up_source);
            static_assert(prefill_moe::cap_tile_rows(prefill_moe::seg128, 16) == prefill_moe::seg64);
            static_assert(prefill_moe::cap_tile_rows(prefill_moe::seg96, 40) == prefill_moe::seg64);
            static_assert(prefill_moe::cap_tile_rows(prefill_moe::seg128, 59) == prefill_moe::seg64);
            for (int cores : {0, 60, 64, 80}) {
                if (prefill_moe::cap_tile_rows(prefill_moe::seg128, cores) != prefill_moe::seg128 ||
                    prefill_moe::cap_tile_rows(prefill_moe::seg96, cores) != prefill_moe::seg96) {
                    return 1;
                }
            }
            const bool ready = source.find("struct BaseNAXFrag") != std::string::npos &&
                               source.find("void gather_db") != std::string::npos &&
                               source.find("Minimum") != std::string::npos &&
                               source.find("Sigmoid") != std::string::npos &&
                               source.find("#include \"mlx/") == std::string::npos &&
                               epilogue.find("gather_db<T, Q, G, 2, true, true>") != std::string::npos;
            std::cout << "{\"header_ready\":" << (ready ? "true" : "false") << "}\n";
            return ready ? 0 : 1;
        }
        if (mode == "--glm-full") {
            return run_verify(1024, vf::glm53::routed);
        }
        if (!mode.empty()) {
            return 2;
        }
        uint64_t memory = 0;
        size_t size = sizeof(memory);
        const bool large_host = sysctlbyname("hw.memsize", &memory, &size, nullptr, 0) == 0 &&
                                memory >= (uint64_t{48} << 30);
        const bool full = coverage == "--full" || (coverage != "--compact" && large_host);
        mx::set_default_device(mx::Device::gpu);
        mx::set_cache_limit(0);
        const auto plan = prefill_moe::gate_up_plan_for(
            128 * 8, 8, prefill_moe::hidden, 2 * prefill_moe::intermediate);
        const int cores = prefill_moe::gpu_cores();
        const int expected_bm = cores > 0 && cores < 60 ? 64 : 128;
        const bool exact = plan.bm == expected_bm &&
                           prefill_moe::seg_available(plan, 32) &&
                           prefill_moe::seg_available(plan, 64);
        std::cout << "{\"cores\":" << cores << ",\"tile_rows\":" << plan.bm
                  << ",\"seg_exact\":" << (exact ? "true" : "false") << "}\n";
        if (!exact) {
            return 1;
        }
        if (full) {
            const int status = run_verify(128, 32);
            if (status != 0) {
                return status;
            }
            mx::synchronize();
            mx::clear_cache();
        }
        const auto calls_before = prefill_moe::usage.seg_calls;
        const int status = run_verify(128, 8);
        const auto calls = prefill_moe::usage.seg_calls - calls_before;
        std::cout << "{\"active_seg_calls\":" << calls << "}\n";
        return status == 0 && calls > 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
