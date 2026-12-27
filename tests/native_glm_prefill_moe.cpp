#include "glm53.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <random>
#include <string>
#include <string_view>
#include <sys/sysctl.h>
#include <unordered_set>
#include <vector>

namespace {
namespace mx = mlx::core;
namespace prefill_moe = vf::glm_prefill_moe;
using vf::Array;
using vf::Weights;

void add_expert_proj(Weights& w, std::mt19937& rng, const std::string& prefix,
                     int experts, int out_dim, int in_dim, int group = 64, int bits = 4) {
    const int pack = in_dim * bits / 32;
    const int groups = in_dim / group;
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
    const float denom = 512.0f * static_cast<float>(1u << bits);
    const float half = -0.5f * static_cast<float>((1u << bits) - 1u);
    for (size_t i = 0; i < total_groups; ++i) {
        const float scale = static_cast<float>(32 + (rng() % 161)) / denom;
        scale_data[i] = mx::bfloat16_t(scale);
        bias_data[i] = mx::bfloat16_t(half * scale);
    }
    w.tensors.emplace(prefix + ".weight", std::move(packed));
    w.tensors.emplace(prefix + ".scales", std::move(scales));
    w.tensors.emplace(prefix + ".biases", std::move(biases));
    w.overrides.emplace(prefix, vf::Quant{group, bits});
}

void add_q4_expert_proj(Weights& w, std::mt19937& rng, const std::string& prefix,
                        int experts, int out_dim, int in_dim) {
    add_expert_proj(w, rng, prefix, experts, out_dim, in_dim, 64, 4);
}

bool memcmp_equal(const Array& a, const Array& b) {
    if (a.shape() != b.shape() || a.dtype() != b.dtype()) {
        return false;
    }
    auto ac = mx::contiguous(a, false);
    auto bc = mx::contiguous(b, false);
    mx::eval(ac, bc);
    mx::synchronize();
    return std::memcmp(ac.data<uint8_t>(), bc.data<uint8_t>(), ac.nbytes()) == 0;
}

bool same_or_both_nan(const Array& a, const Array& b) {
    if (a.shape() != b.shape() || a.dtype() != b.dtype()) {
        return false;
    }
    auto ac = mx::contiguous(a, false);
    auto bc = mx::contiguous(b, false);
    mx::eval(ac, bc);
    mx::synchronize();
    const auto* pa = ac.data<uint16_t>();
    const auto* pb = bc.data<uint16_t>();
    const size_t n = ac.size();
    for (size_t i = 0; i < n; ++i) {
        if (pa[i] == pb[i]) {
            continue;
        }
        const bool na = (pa[i] & 0x7fffu) > 0x7f80u;
        const bool nb = (pb[i] & 0x7fffu) > 0x7f80u;
        if (!(na && nb)) {
            return false;
        }
    }
    return true;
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

int run_measured_tile_routing() {
    constexpr int experts = 128;
    constexpr int group = 64;
    constexpr int top_k = prefill_moe::active_experts;
    constexpr int hidden = prefill_moe::hidden;
    constexpr int intermediate = prefill_moe::intermediate;
    using namespace vf::glm_prefill_moe;
    static_assert(!dense_enough(4 * experts - 1, experts));
    static_assert(dense_enough(4 * experts, experts));
    static_assert(measured_tile(15, 3) == sb64);
    static_assert(measured_tile(16, 3) == db32);
    static_assert(measured_tile(31, 3) == db32);
    static_assert(measured_tile(32, 3) == sb64);
    static_assert(!measured_tile(3, 2));
    static_assert(measured_tile(4, 2) == sb64);
    static_assert(measured_tile(63, 2) == sb64);
    static_assert(!measured_tile(64, 2));
    static_assert(!measured_tile(3, 4));
    static_assert(measured_tile(4, 4) == sb64);
    static_assert(!measured_tile(5, 4));
    static_assert(!measured_tile(15, 4));
    static_assert(measured_tile(16, 4) == sb64);
    static_assert(measured_tile(32, 4) == sb64);
    static_assert(!measured_tile(33, 4));
    static_assert(!measured_tile(3, 8));
    static_assert(measured_tile(4, 8) == sb64);
    static_assert(measured_tile(32, 8) == sb64);
    static_assert(!measured_tile(33, 8));

    if (gpu_cores() != 20) {
        return 0;
    }
    constexpr int block = 256;
    std::vector<uint32_t> signs(intermediate / 32, 0xf321c789);
    const vf::oqh::Mask mask{Array(signs.data(), {intermediate / 32}, mx::uint32),
                             block, intermediate, signs};
    for (const auto& [bits, rows] : {std::pair{2, 64}, std::pair{3, 256}, std::pair{4, 64}, std::pair{8, 64}}) {
        std::mt19937 rng(523u + static_cast<uint32_t>(bits));
        const std::string prefix = "switch_mlp.";
        Weights weights;
        add_expert_proj(weights, rng, prefix + "gate_proj", experts, intermediate, hidden, group, bits);
        add_expert_proj(weights, rng, prefix + "up_proj", experts, intermediate, hidden, group, bits);
        add_expert_proj(weights, rng, prefix + "down_proj", experts, hidden, intermediate, group, bits);
        std::vector<float> values(static_cast<size_t>(rows) * hidden);
        for (auto& value : values) {
            value = static_cast<float>(static_cast<int>(rng() % 1025) - 512) / 512.0f;
        }
        auto x = mx::astype(Array(values.data(), {rows, hidden}), mx::bfloat16);
        std::vector<uint32_t> raw_ids(rows * top_k);
        for (unsigned i = 0; i < raw_ids.size(); ++i) {
            raw_ids[i] = (i * 17u) % experts;
        }
        const auto maps = route_maps(Array(raw_ids.data(), {rows, top_k}, mx::uint32), experts);
        if (!maps) {
            return 1;
        }
        mx::eval(x, maps->sorted_ids, maps->row_map);
        const auto plan = *measured_tile(rows * top_k / experts, bits);
        const auto before = usage;
        const auto fwht_before = vf::oqh::counts.sg_hits.load();
        const auto stock_fwht_before = vf::oqh::counts.stock_hits.load();
        if (!seg_available(plan, group, bits) || !seg_available(plan, group, bits) ||
            usage.seg_probe_passed != 1 || usage.seg_calls != before.seg_calls ||
            usage.gate_up_calls != before.gate_up_calls || usage.routed_rows != before.routed_rows ||
            usage.seg_fallbacks != before.seg_fallbacks ||
            vf::oqh::counts.sg_hits.load() != fwht_before ||
            vf::oqh::counts.stock_hits.load() != stock_fwht_before) {
            std::cerr << "segmented prewarm count mismatch for bits=" << bits << '\n';
            return 1;
        }
        const auto fused = routed(weights, prefix, x, maps->sorted_ids, maps->row_map);
        auto sorted = mx::expand_dims(mx::take(x, maps->row_map, 0), 1);
        auto gate = weights.expert(sorted, maps->sorted_ids, prefix + "gate_proj", true);
        auto up = weights.expert(sorted, maps->sorted_ids, prefix + "up_proj", true);
        auto activated = clamped_swiglu(gate, up);
        auto stock = weights.expert(activated, maps->sorted_ids, prefix + "down_proj", true);
        if (!fused || !memcmp_equal(*fused, stock) || usage.seg_calls != before.seg_calls + 1 ||
            usage.gate_up_calls != before.gate_up_calls + 1 ||
            usage.routed_rows != before.routed_rows + static_cast<uint64_t>(rows * top_k)) {
            std::cerr << "segmented routed parity or count mismatch for bits=" << bits << '\n';
            return 1;
        }
        const auto rotated = routed(weights, prefix, x, maps->sorted_ids, maps->row_map, &mask);
        auto rotated_stock = weights.expert(vf::oqh::fwht(activated, mask), maps->sorted_ids,
                                            prefix + "down_proj", true);
        if (!rotated || !memcmp_equal(*rotated, rotated_stock) || usage.seg_calls != before.seg_calls + 2) {
            std::cerr << "rotated segmented parity or count mismatch for bits=" << bits << '\n';
            return 1;
        }
        const auto after = usage;
        auto sparse_ids = mx::slice(maps->sorted_ids, {0}, {4 * experts - 1});
        auto sparse_rows = mx::slice(maps->row_map, {0}, {4 * experts - 1});
        const auto fallback = [&] { return !routed(weights, prefix, x, maps->sorted_ids, maps->row_map, &mask); };
        const bool sparse_fallback = !routed(weights, prefix, x, sparse_ids, sparse_rows);
        set_flag("VESPERFORGE_GLM_PREFILL_MOE_SEG", "0");
        const bool env_fallback = fallback();
        unsetenv("VESPERFORGE_GLM_PREFILL_MOE_SEG");
        const auto device = mx::default_device();
        mx::set_default_device(mx::Device::cpu);
        const bool cpu_fallback = fallback();
        mx::set_default_device(device);
        if (!sparse_fallback || !env_fallback || !cpu_fallback || usage.seg_calls != after.seg_calls ||
            usage.gate_up_calls != after.gate_up_calls || usage.routed_rows != after.routed_rows) {
            std::cerr << "segmented fallback count mismatch for bits=" << bits << '\n';
            return 1;
        }
        mx::synchronize();
    }
    return 0;
}

Array with_nonfinite_rows(const Array& x) {
    const int width = x.shape(1);
    std::vector<uint16_t> special;
    for (const uint16_t value : {0x7fc0, 0x7f80, 0xff80}) {
        special.insert(special.end(), width, value);
    }
    const auto poison = mx::view(Array(special.data(), {3, width}, mx::uint16), mx::bfloat16);
    return mx::concatenate({poison, mx::slice(x, {3, 0}, {x.shape(0), width})}, 0);
}

bool unchanged_finite_rows(const Array& row_map, const Array& baseline, const Array& poisoned) {
    const auto rows = mx::contiguous(row_map);
    const auto clean = mx::contiguous(baseline);
    const auto dirty = mx::contiguous(poisoned);
    mx::eval(rows, clean, dirty);
    const auto* mapped_rows = rows.data<uint32_t>();
    const auto* clean_data = clean.data<uint16_t>();
    const auto* dirty_data = dirty.data<uint16_t>();
    const size_t width = baseline.shape(-1);
    for (size_t route = 0; route < rows.size(); ++route) {
        const size_t offset = route * width;
        if (mapped_rows[route] >= 3 &&
            std::memcmp(clean_data + offset, dirty_data + offset, width * sizeof(uint16_t)) != 0) {
            return false;
        }
    }
    return true;
}

int run_dense_tile_routing() {
    using namespace vf::glm_prefill_moe;
    static_assert(measured_pair(6144 * active_experts, 288, 2) == seg64);
    static_assert(measured_pair(8192 * active_experts, 288, 2) == seg64);
    static_assert(measured_pair(8192 * active_experts, 288, 3) == seg64);
    static_assert(measured_pair(8192 * active_experts, 256, 3) == sb64);
    static_assert(measured_pair(6144 * active_experts, 256, 3) == seg64);
    static_assert(measured_pair(8191 * active_experts, 256, 3) == seg64);
    static_assert(measured_pair(8192 * active_experts, 256, 2) == seg64);
    static_assert(measured_pair(6144 * active_experts, 256, 2) == seg64);
    static_assert(measured_pair(6144 * active_experts, 288, 3) == seg64);
    static_assert(measured_pair(8191 * active_experts, 288, 3) == seg64);
    static_assert(!measured_pair(4096 * active_experts, 288, 2));
    static_assert(!measured_pair(4097 * active_experts + 1, 288, 2));
    static_assert(!measured_pair(8193 * active_experts, 288, 2));
    static_assert(measured_pair(4097 * active_experts, 288, 2) == seg64);
    static_assert(measured_pair(8191 * active_experts, 288, 2) == seg64);
    static_assert(!measured_pair(4097 * active_experts, 288, 2, true));
    if (gpu_cores() != 20) {
        return 0;
    }
    const std::string prefix = "switch_mlp.";
    const std::vector<uint32_t> signs(intermediate / 32, 0xf321c789);
    const vf::oqh::Mask mask{Array(signs.data(), {intermediate / 32}, mx::uint32),
                             256, intermediate, signs};
    for (const int bits : {2, 3, 4, 8}) {
        for (const int experts : {288, 256}) {
            std::mt19937 rng(4180u + bits);
            Weights weights;
            add_expert_proj(weights, rng, prefix + "gate_proj", experts, intermediate, hidden, 64, bits);
            add_expert_proj(weights, rng, prefix + "up_proj", experts, intermediate, hidden, 64, bits);
            add_expert_proj(weights, rng, prefix + "down_proj", experts, hidden, intermediate, 64, bits);
            for (const auto& [rows, rotated] : {std::pair{256, true}, std::pair{4097, false},
                                                std::pair{6144, false}, std::pair{8192, false},
                                                std::pair{6144, true}, std::pair{8192, true}}) {
                if ((rows == 4097 && bits >= 4) || (bits == 8 && rotated) ||
                    (bits == 4 && rows != 256 && !rotated)) {
                    continue;
                }
                if (rows == 256 && (bits != 4 || experts != 288)) {
                    continue;
                }
                const int routes = rows * active_experts;
                std::vector<uint32_t> raw_ids(routes);
                for (int i = 0; i < routes; ++i) {
                    raw_ids[i] = (i * 17u) % experts;
                }
                const auto maps = route_maps(Array(raw_ids.data(), {rows, active_experts}, mx::uint32), experts);
                if (!maps) {
                    return 1;
                }
                const auto x = mx::random::uniform(Array(-1.f), Array(1.f), {rows, hidden},
                                                    mx::bfloat16, mx::random::key(523));
                mx::eval(x, maps->sorted_ids, maps->row_map);
                const auto* down_mask = rotated ? &mask : nullptr;
                const auto run = [&](const Array& input) {
                    return routed(weights, prefix, input, maps->sorted_ids, maps->row_map, down_mask);
                };
                const auto plan = measured_pair(routes, experts, bits, down_mask != nullptr);
                const auto same_usage = [](const Usage& before) {
                    return usage.gate_up_calls == before.gate_up_calls &&
                           usage.seg_calls == before.seg_calls && usage.routed_rows == before.routed_rows &&
                           usage.seg_fallbacks == before.seg_fallbacks &&
                           usage.seg_probe_passed == before.seg_probe_passed;
                };
                if (plan) {
                    usage.seg_probe_passed = 1;
                    const auto before = usage;
                    const auto stock_fwht = vf::oqh::counts.stock_hits.load();
                    const auto sg_fwht = vf::oqh::counts.sg_hits.load();
                    if (!seg_available(*plan, 64, bits) || !same_usage(before) ||
                        !seg_available(*plan, 64, bits) || !same_usage(before) ||
                        vf::oqh::counts.stock_hits.load() != stock_fwht ||
                        vf::oqh::counts.sg_hits.load() != sg_fwht) {
                        std::cerr << "dense plan prewarm changed usage\n";
                        return 1;
                    }
                    usage.seg_probe_passed = 0;
                }
                const auto before = usage;
                const auto fused = run(x);
                const bool expected = rows != 256 && (bits >= 4 || plan.has_value());
                if (fused.has_value() != expected ||
                    (!expected && !same_usage(before)) ||
                    (plan && (usage.seg_calls != before.seg_calls + 1 ||
                              usage.seg_probe_passed != before.seg_probe_passed))) {
                    std::cerr << "dense plan dispatch mismatch, experts=" << experts
                              << " rows=" << rows << " bits=" << bits << '\n';
                    return 1;
                }
                const auto reference = [&](const Array& input) {
                    const auto sorted = mx::expand_dims(mx::take(input, maps->row_map, 0), 1);
                    const auto g = weights.expert(sorted, maps->sorted_ids, prefix + "gate_proj", true);
                    const auto u = weights.expert(sorted, maps->sorted_ids, prefix + "up_proj", true);
                    auto activated = clamped_swiglu(g, u);
                    if (down_mask) {
                        activated = vf::oqh::fwht(activated, *down_mask);
                    }
                    return weights.expert(activated, maps->sorted_ids, prefix + "down_proj", true);
                };
                if (fused && !memcmp_equal(*fused, reference(x))) {
                    std::cerr << "dense plan differs from stock, experts=" << experts
                              << " rows=" << rows << " bits=" << bits << '\n';
                    return 1;
                }
                if (plan && (rows == 4097 || (rows == 6144 && rotated && experts == 288 && bits == 2))) {
                    const auto mixed = with_nonfinite_rows(x);
                    const auto poisoned = run(mixed);
                    if (!poisoned || !same_or_both_nan(*poisoned, reference(mixed)) ||
                        !unchanged_finite_rows(maps->row_map, *fused, *poisoned)) {
                        std::cerr << "dense plan failed non-finite row isolation\n";
                        return 1;
                    }
                }
                if (plan) {
                    const auto after = usage;
                    set_flag("VESPERFORGE_GLM_PREFILL_MOE_SEG", "0");
                    const bool seg_fallback = !run(x);
                    unsetenv("VESPERFORGE_GLM_PREFILL_MOE_SEG");
                    set_flag("VESPERFORGE_GLM_PREFILL_GATE_UP", "0");
                    const bool gate_fallback = !run(x);
                    unsetenv("VESPERFORGE_GLM_PREFILL_GATE_UP");
                    mx::set_default_device(mx::Device::cpu);
                    const bool cpu_fallback = !run(x);
                    mx::set_default_device(mx::Device::gpu);
                    if (!seg_fallback || !gate_fallback || !cpu_fallback || !same_usage(after)) {
                        std::cerr << "dense plan disable changed usage\n";
                        return 1;
                    }
                }
            }
        }
    }
    return 0;
}


constexpr uint64_t baseline_native_mixed_fingerprint() {
    using namespace vf::glm_prefill_moe;
    uint64_t hash = 14695981039346656037ull;
    for (size_t i = 0; i < 12; ++i) {
        const auto& band = native_mixed_bands[i];
        for (const int field : {band.first_row, band.last_row, band.experts, band.gate_bits,
                                band.down_bits, static_cast<int>(band.rotated)}) {
            hash = (hash ^ static_cast<uint64_t>(field)) * 1099511628211ull;
        }
    }
    return hash;
}

static_assert(baseline_native_mixed_fingerprint() == 0xece4ce53275661baull);

struct NativeMixedCase {
    int rows;
    bool rotated;
    bool expected = true;
};

int run_native_mixed_bank(int experts, int gate_bits, int down_bits,
                          std::initializer_list<NativeMixedCase> cases) {
    using namespace vf::glm_prefill_moe;
    const std::string prefix = "switch_mlp.";
    std::mt19937 rng(4182u);
    Weights weights;
    add_expert_proj(weights, rng, prefix + "gate_proj", experts, intermediate, hidden, 64, gate_bits);
    add_expert_proj(weights, rng, prefix + "up_proj", experts, intermediate, hidden, 64, gate_bits);
    add_expert_proj(weights, rng, prefix + "down_proj", experts, hidden, intermediate, 64, down_bits);

    usage.seg_probe_passed = 0;
    const auto before = usage;
    const auto stock_hits = vf::oqh::counts.stock_hits.load();
    const auto sg_hits = vf::oqh::counts.sg_hits.load();
    const auto warm = [&] {
        return prewarm_native_mixed(weights, prefix) &&
               usage.probe_passed == before.probe_passed &&
               usage.compiled_act_calls == before.compiled_act_calls &&
               usage.weighted_sum_calls == before.weighted_sum_calls &&
               usage.weighted_sum_add_calls == before.weighted_sum_add_calls &&
               usage.gate_up_calls == before.gate_up_calls &&
               usage.seg_calls == before.seg_calls &&
               usage.routed_rows == before.routed_rows &&
               usage.route_sort_calls == before.route_sort_calls &&
               usage.seg_fallbacks == before.seg_fallbacks &&
               usage.seg_probe_passed == before.seg_probe_passed &&
               vf::oqh::counts.stock_hits.load() == stock_hits &&
               vf::oqh::counts.sg_hits.load() == sg_hits;
    };
    if (!warm()) {
        std::cerr << "native mixed prewarm changed usage\n";
        return 1;
    }
    mx::reset_peak_memory();
    const auto peak_before = mx::get_peak_memory();
    if (!warm() || mx::get_peak_memory() != peak_before) {
        std::cerr << "native mixed prewarm ran twice\n";
        return 1;
    }
    mx::set_default_device(mx::Device::cpu);
    const bool cpu_warmed = prewarm_native_mixed(weights, prefix);
    mx::set_default_device(mx::Device::gpu);
    if (cpu_warmed) {
        std::cerr << "native mixed prewarm ran on CPU\n";
        return 1;
    }

    const std::vector<uint32_t> signs(intermediate / 32, 0xf321c789);
    const vf::oqh::Mask mask{Array(signs.data(), {intermediate / 32}, mx::uint32),
                             256, intermediate, signs};
    for (const auto& [rows, rotated, expected] : cases) {
        std::vector<uint32_t> raw_ids(rows * active_experts);
        for (int r = 0; r < rows; ++r) {
            for (int j = 0; j < active_experts; ++j) {
                raw_ids[r * active_experts + j] = (r * 53 + j * 37) % experts;
            }
        }
        const auto maps = route_maps(Array(raw_ids.data(), {rows, active_experts}, mx::uint32), experts);
        if (!maps) {
            return 1;
        }
        const auto x = mx::random::uniform(Array(-1.f), Array(1.f), {rows, hidden},
                                            mx::bfloat16, mx::random::key(523));
        const auto* down_mask = rotated ? &mask : nullptr;
        const auto run = [&](const Array& input) {
            return routed(weights, prefix, input, maps->sorted_ids, maps->row_map, down_mask);
        };
        const auto before_route = usage;
        const auto fused = run(x);
        if (fused.has_value() != expected ||
            usage.seg_calls != before_route.seg_calls + expected ||
            usage.seg_fallbacks != before_route.seg_fallbacks ||
            usage.seg_probe_passed != before_route.seg_probe_passed) {
            std::cerr << "native mixed dispatch mismatch at " << rows << " rows, experts=" << experts
                      << " gate_bits=" << gate_bits << " down_bits=" << down_bits << " rotated=" << rotated << '\n';
            return 1;
        }
        if (!fused) {
            continue;
        }
        const auto reference = [&](const Array& input) {
            const auto sorted = mx::expand_dims(mx::take(input, maps->row_map, 0), 1);
            auto activated = clamped_swiglu_compiled(
                weights.expert(sorted, maps->sorted_ids, prefix + "gate_proj", true),
                weights.expert(sorted, maps->sorted_ids, prefix + "up_proj", true));
            if (down_mask) {
                activated = vf::oqh::fwht(activated, *down_mask);
            }
            return weights.expert(activated, maps->sorted_ids, prefix + "down_proj", true);
        };
        if (!memcmp_equal(*fused, reference(x))) {
            std::cerr << "native mixed parity mismatch at " << rows << " rows, experts=" << experts
                      << " gate_bits=" << gate_bits << " down_bits=" << down_bits << " rotated=" << rotated << '\n';
            return 1;
        }
        if (experts == 288 && gate_bits == 2 && down_bits == 3 && rows == 256) {
            const auto mixed = with_nonfinite_rows(x);
            const auto poisoned = run(mixed);
            if (!poisoned || !same_or_both_nan(*poisoned, reference(mixed)) ||
                !unchanged_finite_rows(maps->row_map, *fused, *poisoned)) {
                std::cerr << "native mixed plan failed non-finite row isolation, rotated=" << rotated << '\n';
                return 1;
            }
        }
    }
    return 0;
}

int run_native_mixed_five_bit_routing() {
    using namespace vf::glm_prefill_moe;
    static_assert(measured_native_mixed(256, 288, {64, 5}, {64, 6}, false) == sb64);
    static_assert(measured_native_mixed(640, 288, {64, 5}, {64, 6}, false) == sb64);
    static_assert(measured_native_mixed(1024, 288, {64, 5}, {64, 6}, false) == sb64);
    static_assert(!measured_native_mixed(255, 288, {64, 5}, {64, 6}, false));
    static_assert(!measured_native_mixed(1025, 288, {64, 5}, {64, 6}, false));
    static_assert(measured_native_mixed(256, 288, {64, 5}, {64, 6}, true) == sb64);
    static_assert(measured_native_mixed(640, 288, {64, 5}, {64, 6}, true) == sb64);
    static_assert(measured_native_mixed(1024, 288, {64, 5}, {64, 6}, true) == sb64);
    static_assert(!measured_native_mixed(255, 288, {64, 5}, {64, 6}, true));
    static_assert(!measured_native_mixed(1025, 288, {64, 5}, {64, 6}, true));
    if (gpu_cores() != 20) {
        return 0;
    }
    const std::initializer_list<NativeMixedCase> cases_288{
        {256, false}, {640, false}, {1024, false}, {256, true}, {640, true},
        {1024, true},
    };
    if (const int status = run_native_mixed_bank(288, 5, 6, cases_288); status != 0) {
        return status;
    }
    for (const auto& cell : cases_288) {
        std::cout << "native mixed 0-ULP PASS: experts=288 gate_bits=5 down_bits=6 rows="
                  << cell.rows << " rotated=" << cell.rotated << '\n';
    }
    return 0;
}

int run_native_mixed_rotated_five_bit_routing() {
    using namespace vf::glm_prefill_moe;
    static_assert(!measured_native_mixed(255, 256, {64, 5}, {64, 6}, true));
    static_assert(measured_native_mixed(256, 256, {64, 5}, {64, 6}, true) == sb64);
    static_assert(measured_native_mixed(640, 256, {64, 5}, {64, 6}, true) == sb64);
    static_assert(measured_native_mixed(1024, 256, {64, 5}, {64, 6}, true) == sb64);
    static_assert(!measured_native_mixed(1025, 256, {64, 5}, {64, 6}, true));
    static_assert(!measured_native_mixed(4096, 256, {64, 5}, {64, 6}, true));
    static_assert(!measured_native_mixed(8192, 256, {64, 5}, {64, 6}, true));
    static_assert(!measured_native_mixed(640, 256, {64, 5}, {64, 6}, false));
    if (gpu_cores() != 20) {
        std::cout << "native mixed rotated five-bit GPU witnesses skipped: requires 20 GPU cores\n";
        return 0;
    }
    const std::initializer_list<NativeMixedCase> cases{{256, true}, {640, true}, {1024, true}};
    if (const int status = run_native_mixed_bank(256, 5, 6, cases); status != 0) {
        return status;
    }
    for (const auto& cell : cases) {
        std::cout << "native mixed 0-ULP PASS: experts=256 gate_bits=5 down_bits=6 rows="
                  << cell.rows << " rotated=" << cell.rotated << '\n';
    }
    return 0;
}

int run_native_mixed_routing() {
    using namespace vf::glm_prefill_moe;
    constexpr vf::Quant gate{64, 2};
    constexpr vf::Quant down{64, 3};
    static_assert(!measured_native_mixed(255, 288, gate, down, false));
    static_assert(measured_native_mixed(256, 288, gate, down, true) == sb64);
    static_assert(!measured_native_mixed(256, 288, {32, 2}, down, false));
    static_assert(!measured_native_mixed(256, 288, gate, {64, 8}, false));
    static_assert(!measured_native_mixed(8193, 288, gate, down, false));
    static_assert(!measured_native_mixed(257, 288, {64, 2}, {64, 3}, true));
    static_assert(!measured_native_mixed(1023, 288, {64, 2}, {64, 3}, true));
    static_assert(measured_native_mixed(1024, 288, {64, 2}, {64, 3}, true) == sb64);
    static_assert(measured_native_mixed(4096, 288, {64, 2}, {64, 3}, true) == sb64);
    static_assert(measured_native_mixed(8192, 288, {64, 2}, {64, 3}, true) == sb64);
    static_assert(!measured_native_mixed(8193, 288, {64, 2}, {64, 3}, true));
    static_assert(!measured_native_mixed(255, 256, {64, 2}, {64, 3}, false));
    static_assert(measured_native_mixed(256, 256, {64, 2}, {64, 3}, false) == sb64);
    static_assert(measured_native_mixed(1024, 256, {64, 2}, {64, 3}, false) == sb64);
    static_assert(!measured_native_mixed(1025, 256, {64, 2}, {64, 3}, false));
    static_assert(!measured_native_mixed(255, 256, {64, 2}, {64, 3}, true));
    static_assert(measured_native_mixed(256, 256, {64, 2}, {64, 3}, true) == sb64);
    static_assert(measured_native_mixed(1024, 256, {64, 2}, {64, 3}, true) == sb64);
    static_assert(measured_native_mixed(4096, 256, {64, 2}, {64, 3}, true) == sb64);
    static_assert(measured_native_mixed(8192, 256, {64, 2}, {64, 3}, true) == sb64);
    static_assert(!measured_native_mixed(8193, 256, {64, 2}, {64, 3}, true));
    static_assert(!measured_native_mixed(255, 288, {64, 2}, {64, 4}, false));
    static_assert(measured_native_mixed(256, 288, {64, 2}, {64, 4}, false) == sb64);
    static_assert(measured_native_mixed(1024, 288, {64, 2}, {64, 4}, false) == sb64);
    static_assert(measured_native_mixed(4096, 288, {64, 2}, {64, 4}, false) == sb64);
    static_assert(measured_native_mixed(8192, 288, {64, 2}, {64, 4}, false) == sb64);
    static_assert(!measured_native_mixed(8193, 288, {64, 2}, {64, 4}, false));
    static_assert(!measured_native_mixed(255, 288, {64, 2}, {64, 4}, true));
    static_assert(measured_native_mixed(256, 288, {64, 2}, {64, 4}, true) == sb64);
    static_assert(measured_native_mixed(1024, 288, {64, 2}, {64, 4}, true) == sb64);
    static_assert(measured_native_mixed(4096, 288, {64, 2}, {64, 4}, true) == sb64);
    static_assert(measured_native_mixed(8192, 288, {64, 2}, {64, 4}, true) == sb64);
    static_assert(!measured_native_mixed(8193, 288, {64, 2}, {64, 4}, true));
    static_assert(!measured_native_mixed(255, 256, {64, 2}, {64, 4}, false));
    static_assert(measured_native_mixed(256, 256, {64, 2}, {64, 4}, false) == sb64);
    static_assert(measured_native_mixed(1024, 256, {64, 2}, {64, 4}, false) == sb64);
    static_assert(measured_native_mixed(4096, 256, {64, 2}, {64, 4}, false) == sb64);
    static_assert(measured_native_mixed(8192, 256, {64, 2}, {64, 4}, false) == sb64);
    static_assert(!measured_native_mixed(8193, 256, {64, 2}, {64, 4}, false));
    static_assert(!measured_native_mixed(255, 256, {64, 2}, {64, 4}, true));
    static_assert(measured_native_mixed(256, 256, {64, 2}, {64, 4}, true) == sb64);
    static_assert(measured_native_mixed(1024, 256, {64, 2}, {64, 4}, true) == sb64);
    static_assert(!measured_native_mixed(1025, 256, {64, 2}, {64, 4}, true));
    static_assert(!measured_native_mixed(255, 288, {64, 3}, {64, 4}, false));
    static_assert(measured_native_mixed(256, 288, {64, 3}, {64, 4}, false) == sb64);
    static_assert(measured_native_mixed(640, 288, {64, 3}, {64, 4}, false) == sb64);
    static_assert(measured_native_mixed(1024, 288, {64, 3}, {64, 4}, false) == sb64);
    static_assert(!measured_native_mixed(1025, 288, {64, 3}, {64, 4}, false));
    static_assert(!measured_native_mixed(4095, 288, {64, 3}, {64, 4}, false));
    static_assert(measured_native_mixed(4096, 288, {64, 3}, {64, 4}, false) == sb64);
    static_assert(measured_native_mixed(6144, 288, {64, 3}, {64, 4}, false) == sb64);
    static_assert(measured_native_mixed(8192, 288, {64, 3}, {64, 4}, false) == sb64);
    static_assert(!measured_native_mixed(8193, 288, {64, 3}, {64, 4}, false));
    static_assert(measured_native_mixed(256, 288, {64, 3}, {64, 4}, true) == sb64);
    static_assert(measured_native_mixed(640, 288, {64, 3}, {64, 4}, true) == sb64);
    static_assert(measured_native_mixed(1024, 288, {64, 3}, {64, 4}, true) == sb64);
    static_assert(measured_native_mixed(2048, 288, {64, 3}, {64, 4}, true) == sb64);
    static_assert(measured_native_mixed(4096, 288, {64, 3}, {64, 4}, true) == sb64);
    static_assert(measured_native_mixed(6144, 288, {64, 3}, {64, 4}, true) == sb64);
    static_assert(measured_native_mixed(8192, 288, {64, 3}, {64, 4}, true) == sb64);
    static_assert(measured_native_mixed(256, 256, {64, 3}, {64, 4}, false) == sb64);
    static_assert(measured_native_mixed(640, 256, {64, 3}, {64, 4}, false) == sb64);
    static_assert(measured_native_mixed(1024, 256, {64, 3}, {64, 4}, false) == sb64);
    static_assert(measured_native_mixed(256, 256, {64, 3}, {64, 4}, true) == sb64);
    static_assert(measured_native_mixed(640, 256, {64, 3}, {64, 4}, true) == sb64);
    static_assert(measured_native_mixed(1024, 256, {64, 3}, {64, 4}, true) == sb64);
    static_assert(measured_native_mixed(256, 288, {64, 3}, {64, 6}, false) == sb64);
    static_assert(measured_native_mixed(640, 288, {64, 3}, {64, 6}, false) == sb64);
    static_assert(measured_native_mixed(1024, 288, {64, 3}, {64, 6}, false) == sb64);
    static_assert(measured_native_mixed(2048, 288, {64, 3}, {64, 6}, false) == sb64);
    static_assert(measured_native_mixed(4096, 288, {64, 3}, {64, 6}, false) == sb64);
    static_assert(measured_native_mixed(6144, 288, {64, 3}, {64, 6}, false) == sb64);
    static_assert(measured_native_mixed(8192, 288, {64, 3}, {64, 6}, false) == sb64);
    static_assert(measured_native_mixed(256, 288, {64, 3}, {64, 6}, true) == sb64);
    static_assert(measured_native_mixed(640, 288, {64, 3}, {64, 6}, true) == sb64);
    static_assert(measured_native_mixed(1024, 288, {64, 3}, {64, 6}, true) == sb64);
    static_assert(measured_native_mixed(2048, 288, {64, 3}, {64, 6}, true) == sb64);
    static_assert(measured_native_mixed(4096, 288, {64, 3}, {64, 6}, true) == sb64);
    static_assert(measured_native_mixed(6144, 288, {64, 3}, {64, 6}, true) == sb64);
    static_assert(measured_native_mixed(8192, 288, {64, 3}, {64, 6}, true) == sb64);
    static_assert(measured_native_mixed(256, 256, {64, 3}, {64, 6}, false) == sb64);
    static_assert(measured_native_mixed(640, 256, {64, 3}, {64, 6}, false) == sb64);
    static_assert(measured_native_mixed(1024, 256, {64, 3}, {64, 6}, false) == sb64);
    static_assert(measured_native_mixed(2048, 256, {64, 3}, {64, 6}, false) == sb64);
    static_assert(measured_native_mixed(4096, 256, {64, 3}, {64, 6}, false) == sb64);
    static_assert(measured_native_mixed(256, 256, {64, 3}, {64, 6}, true) == sb64);
    static_assert(measured_native_mixed(640, 256, {64, 3}, {64, 6}, true) == sb64);
    static_assert(measured_native_mixed(1024, 256, {64, 3}, {64, 6}, true) == sb64);
    static_assert(measured_native_mixed(256, 288, {64, 4}, {64, 6}, false) == sb64);
    static_assert(measured_native_mixed(640, 288, {64, 4}, {64, 6}, false) == sb64);
    static_assert(measured_native_mixed(1024, 288, {64, 4}, {64, 6}, false) == sb64);
    static_assert(measured_native_mixed(256, 288, {64, 4}, {64, 6}, true) == sb64);
    static_assert(measured_native_mixed(640, 288, {64, 4}, {64, 6}, true) == sb64);
    static_assert(measured_native_mixed(1024, 288, {64, 4}, {64, 6}, true) == sb64);
    static_assert(measured_native_mixed(256, 256, {64, 4}, {64, 6}, false) == sb64);
    static_assert(measured_native_mixed(640, 256, {64, 4}, {64, 6}, false) == sb64);
    static_assert(measured_native_mixed(1024, 256, {64, 4}, {64, 6}, false) == sb64);
    static_assert(measured_native_mixed(256, 256, {64, 4}, {64, 6}, true) == sb64);
    static_assert(measured_native_mixed(640, 256, {64, 4}, {64, 6}, true) == sb64);
    static_assert(measured_native_mixed(1024, 256, {64, 4}, {64, 6}, true) == sb64);
    if (gpu_cores() != 20) {
        return 0;
    }
    if (const int status = run_native_mixed_bank(288, 2, 3, {
            {256, true}, {257, true, false}, {1024, true},
            {2048, true}, {4096, true}, {6144, true},
            {8192, true}, {256, false}, {640, false},
            {1024, false}, {2560, false}, {4096, false},
            {6144, false}, {8192, false}
        }); status != 0) {
        return status;
    }
    if (const int status = run_native_mixed_bank(256, 2, 3, {
            {256, true}, {640, true}, {1024, true},
            {2048, true}, {4096, true}, {6144, true},
            {8192, true}, {256, false}, {640, false},
            {1024, false}
        }); status != 0) {
        return status;
    }
    if (const int status = run_native_mixed_bank(288, 2, 4, {
            {256, true}, {640, true}, {1024, true},
            {2048, true}, {4096, true}, {6144, true},
            {8192, true}, {256, false}, {640, false},
            {1024, false}, {2048, false}, {4096, false},
            {6144, false}, {8192, false}
        }); status != 0) {
        return status;
    }
    if (const int status = run_native_mixed_bank(256, 2, 4, {
            {256, true}, {640, true}, {1024, true},
            {256, false}, {640, false}, {1024, false},
            {2048, false}, {4096, false}, {6144, false},
            {8192, false}
        }); status != 0) {
        return status;
    }
    if (const int status = run_native_mixed_bank(288, 3, 4, {
            {256, false}, {640, false}, {1024, false}, {2048, false, false},
            {4096, false}, {6144, false}, {8192, false}, {256, true}, {640, true},
            {1024, true}, {2048, true}, {4096, true}, {6144, true},
            {8192, true}
        }); status != 0) {
        return status;
    }
    if (const int status = run_native_mixed_bank(256, 3, 4, {
            {256, false}, {640, false}, {1024, false}, {256, true},
            {640, true}, {1024, true}
        }); status != 0) {
        return status;
    }
    if (const int status = run_native_mixed_bank(288, 3, 6, {
            {256, false}, {640, false}, {1024, false}, {2048, false},
            {4096, false}, {6144, false}, {8192, false}, {256, true},
            {640, true}, {1024, true}, {2048, true}, {4096, true},
            {6144, true}, {8192, true}
        }); status != 0) {
        return status;
    }
    if (const int status = run_native_mixed_bank(256, 3, 6, {
            {256, false}, {640, false}, {1024, false}, {2048, false},
            {4096, false}, {256, true}, {640, true}, {1024, true}
        }); status != 0) {
        return status;
    }
    if (const int status = run_native_mixed_bank(288, 4, 6, {
            {256, false}, {640, false}, {1024, false},
            {256, true}, {640, true}, {1024, true}
        }); status != 0) {
        return status;
    }
    if (const int status = run_native_mixed_bank(256, 4, 6, {
            {256, false}, {640, false}, {1024, false}, {256, true},
            {640, true}, {1024, true}
        }); status != 0) {
        return status;
    }
    if (const int status = run_native_mixed_five_bit_routing(); status != 0) {
        return status;
    }
    return run_native_mixed_rotated_five_bit_routing();
}

constexpr uint64_t measured_tile_fingerprint() {
    using namespace vf::glm_prefill_moe;
    uint64_t hash = 14695981039346656037ull;
    const auto append = [&](int value) {
        hash = (hash ^ static_cast<uint64_t>(value)) * 1099511628211ull;
    };
    for (int density = -1; density <= 65; ++density) {
        for (const int bits : {2, 3, 4, 5, 6, 8}) {
            const auto tile = measured_tile(density, bits);
            append(tile ? tile->sched : -1);
            if (tile) {
                for (const int field : {tile->bm, tile->bk, tile->gx, tile->pad}) {
                    append(field);
                }
            }
        }
    }
    return hash;
}

static_assert(measured_tile_fingerprint() == 0x533a25d006653464ull);

constexpr size_t baseline_gguf_tiles = 99;

constexpr uint64_t gguf_tile_fingerprint(size_t count) {
    using namespace vf::glm_prefill_moe;
    uint64_t hash = 14695981039346656037ull;
    const auto append = [&](int value) {
        hash = (hash ^ static_cast<uint64_t>(value)) * 1099511628211ull;
    };
    for (size_t i = 0; i < count; ++i) {
        const auto& cell = measured_gguf_tile_table[i];
        for (const int field : {cell.rows, cell.last_row, cell.experts, cell.group,
                                cell.gate_bits, cell.down_bits}) {
            append(field);
        }
        for (const auto plan : {cell.tiles.gate, cell.tiles.down}) {
            for (const int field : {plan.sched, plan.bm, plan.bk, plan.gx, plan.pad}) {
                append(field);
            }
        }
    }
    return hash;
}

constexpr bool gguf_tile_ranges_disjoint() {
    using namespace vf::glm_prefill_moe;
    for (size_t i = 0; i < measured_gguf_tile_table.size(); ++i) {
        const auto& a = measured_gguf_tile_table[i];
        if (a.rows > a.last_row) {
            return false;
        }
        for (size_t j = 0; j < i; ++j) {
            const auto& b = measured_gguf_tile_table[j];
            if (a.experts == b.experts && a.group == b.group && a.gate_bits == b.gate_bits &&
                a.down_bits == b.down_bits && a.rows <= b.last_row && b.rows <= a.last_row) {
                return false;
            }
        }
    }
    return true;
}

static_assert(prefill_moe::measured_gguf_tile_table.size() == 138);
static_assert(gguf_tile_fingerprint(baseline_gguf_tiles) == 0xba2fda3056f098c2ull);
static_assert(gguf_tile_fingerprint(138) == 0xd42d7dc017ba8c5full);
static_assert(gguf_tile_ranges_disjoint());

int run_gguf_tile_routing() {
    using namespace vf::glm_prefill_moe;
    constexpr auto uses_plans = [](int rows, int experts, int group, int gate_bits, int down_bits,
                                   Plan gate, Plan down) {
        const auto tile = measured_gguf_tiles(rows, experts, {group, gate_bits}, {group, down_bits});
        return tile && tile->gate == gate && tile->down == down;
    };
    // Keep the measured power-of-two plans when adding continuous ranges.
    static_assert(uses_plans(256, 256, 32, 3, 4, sb64, sb64));
    static_assert(uses_plans(512, 256, 32, 3, 4, sb64, sb64));
    static_assert(uses_plans(1024, 256, 32, 3, 4, sb64, sb64));
    static_assert(uses_plans(2048, 256, 32, 3, 4, sb64, sb64));
    static_assert(uses_plans(256, 256, 32, 3, 6, sb64, sb64));
    static_assert(uses_plans(512, 256, 32, 3, 6, sb64, sb64));
    static_assert(uses_plans(1024, 256, 32, 3, 6, sb64, sb64));
    static_assert(uses_plans(2048, 256, 32, 3, 6, sb64, db32));
    static_assert(uses_plans(4096, 256, 32, 3, 6, sb64, sb64));
    static_assert(uses_plans(256, 256, 32, 4, 6, sb64, sb64));
    static_assert(uses_plans(512, 256, 32, 4, 6, sb64, sb64));
    static_assert(uses_plans(1024, 256, 32, 4, 6, sb64, sb64));
    static_assert(uses_plans(256, 288, 32, 3, 6, db32, db32));
    static_assert(uses_plans(512, 288, 32, 3, 6, sb64, sb64));
    static_assert(uses_plans(1024, 288, 32, 3, 6, sb64, db32));
    static_assert(uses_plans(2048, 288, 32, 3, 6, sb64, sb64));
    static_assert(uses_plans(512, 288, 32, 4, 6, sb64, sb64));
    static_assert(uses_plans(1024, 288, 32, 4, 6, sb64, sb64));

    static_assert(uses_plans(257, 256, 32, 3, 4, sb64, sb64));
    static_assert(uses_plans(384, 256, 32, 3, 4, sb64, sb64));
    static_assert(uses_plans(511, 256, 32, 3, 4, sb64, sb64));
    static_assert(uses_plans(513, 256, 32, 3, 4, sb64, sb64));
    static_assert(uses_plans(768, 256, 32, 3, 4, sb64, sb64));
    static_assert(uses_plans(1023, 256, 32, 3, 4, sb64, sb64));
    static_assert(uses_plans(257, 256, 32, 3, 6, sb64, db32));
    static_assert(uses_plans(384, 256, 32, 3, 6, sb64, db32));
    static_assert(uses_plans(511, 256, 32, 3, 6, sb64, db32));
    static_assert(uses_plans(513, 256, 32, 3, 6, sb64, sb64));
    static_assert(uses_plans(768, 256, 32, 3, 6, sb64, sb64));
    static_assert(uses_plans(1023, 256, 32, 3, 6, sb64, sb64));
    static_assert(uses_plans(1025, 256, 32, 3, 6, sb64, db32));
    static_assert(uses_plans(1536, 256, 32, 3, 6, sb64, db32));
    static_assert(uses_plans(2047, 256, 32, 3, 6, sb64, db32));
    static_assert(uses_plans(513, 256, 32, 4, 6, sb64, sb64));
    static_assert(uses_plans(768, 256, 32, 4, 6, sb64, sb64));
    static_assert(uses_plans(1023, 256, 32, 4, 6, sb64, sb64));

    static_assert(uses_plans(257, 288, 32, 3, 6, sb64, sb64));
    static_assert(uses_plans(384, 288, 32, 3, 6, sb64, sb64));
    static_assert(uses_plans(511, 288, 32, 3, 6, sb64, sb64));
    static_assert(uses_plans(513, 288, 32, 3, 6, sb64, sb64));
    static_assert(uses_plans(768, 288, 32, 3, 6, sb64, sb64));
    static_assert(uses_plans(1023, 288, 32, 3, 6, sb64, sb64));
    static_assert(uses_plans(1025, 288, 32, 3, 6, sb64, sb64));
    static_assert(uses_plans(1536, 288, 32, 3, 6, sb64, sb64));
    static_assert(uses_plans(2047, 288, 32, 3, 6, sb64, sb64));
    static_assert(uses_plans(2049, 288, 32, 3, 6, db32, db32));
    static_assert(uses_plans(3072, 288, 32, 3, 6, db32, db32));
    static_assert(uses_plans(4095, 288, 32, 3, 6, db32, db32));
    static_assert(uses_plans(257, 288, 32, 4, 6, sb64, sb64));
    static_assert(uses_plans(384, 288, 32, 4, 6, sb64, sb64));
    static_assert(uses_plans(511, 288, 32, 4, 6, sb64, sb64));
    static_assert(uses_plans(513, 288, 32, 4, 6, sb64, sb64));
    static_assert(uses_plans(768, 288, 32, 4, 6, sb64, sb64));
    static_assert(uses_plans(1023, 288, 32, 4, 6, sb64, sb64));
    static_assert(uses_plans(257, 288, 32, 3, 4, sb64, sb64));
    static_assert(uses_plans(384, 288, 32, 3, 4, sb64, sb64));
    static_assert(uses_plans(511, 288, 32, 3, 4, sb64, sb64));
    static_assert(uses_plans(513, 288, 32, 3, 4, sb64, sb64));
    static_assert(uses_plans(768, 288, 32, 3, 4, sb64, sb64));
    static_assert(uses_plans(1023, 288, 32, 3, 4, sb64, sb64));
    static_assert(uses_plans(1025, 288, 32, 3, 4, sb64, sb64));
    static_assert(uses_plans(1536, 288, 32, 3, 4, sb64, sb64));
    static_assert(uses_plans(2047, 288, 32, 3, 4, sb64, sb64));
    static_assert(uses_plans(2049, 288, 32, 3, 4, db32, db32));
    static_assert(uses_plans(3072, 288, 32, 3, 4, db32, db32));
    static_assert(uses_plans(4095, 288, 32, 3, 4, db32, db32));
    static_assert(uses_plans(256, 288, 32, 3, 4, sb64, sb64));
    static_assert(uses_plans(512, 288, 32, 3, 4, db32, db32));
    static_assert(uses_plans(1024, 288, 32, 3, 4, sb64, sb64));
    static_assert(uses_plans(2048, 288, 32, 3, 4, db32, db32));
    static_assert(uses_plans(4096, 288, 32, 3, 4, sb64, sb64));
    static_assert(uses_plans(257, 256, 32, 2, 4, sb64, db32));
    static_assert(uses_plans(384, 256, 32, 2, 4, sb64, db32));
    static_assert(uses_plans(511, 256, 32, 2, 4, sb64, db32));
    static_assert(uses_plans(513, 256, 32, 2, 4, sb64, db32));
    static_assert(uses_plans(768, 256, 32, 2, 4, sb64, db32));
    static_assert(uses_plans(1023, 256, 32, 2, 4, sb64, db32));
    static_assert(uses_plans(1025, 256, 32, 2, 4, sb64, db32));
    static_assert(uses_plans(1536, 256, 32, 2, 4, sb64, db32));
    static_assert(uses_plans(2047, 256, 32, 2, 4, sb64, db32));
    static_assert(uses_plans(2049, 256, 32, 2, 4, sb64, db32));
    static_assert(uses_plans(3072, 256, 32, 2, 4, sb64, db32));
    static_assert(uses_plans(4095, 256, 32, 2, 4, sb64, db32));
    static_assert(uses_plans(256, 256, 32, 2, 4, db32, db32));
    static_assert(uses_plans(512, 256, 32, 2, 4, sb64, sb64));
    static_assert(uses_plans(1024, 256, 32, 2, 4, sb64, db32));
    static_assert(uses_plans(2048, 256, 32, 2, 4, sb64, sb64));
    static_assert(uses_plans(4096, 256, 32, 2, 4, sb64, db32));
    static_assert(uses_plans(257, 288, 32, 2, 4, sb64, sb64));
    static_assert(uses_plans(384, 288, 32, 2, 4, sb64, sb64));
    static_assert(uses_plans(511, 288, 32, 2, 4, sb64, sb64));
    static_assert(uses_plans(513, 288, 32, 2, 4, sb64, sb64));
    static_assert(uses_plans(768, 288, 32, 2, 4, sb64, sb64));
    static_assert(uses_plans(1023, 288, 32, 2, 4, sb64, sb64));
    static_assert(uses_plans(1025, 288, 32, 2, 4, db32, db32));
    static_assert(uses_plans(1536, 288, 32, 2, 4, db32, db32));
    static_assert(uses_plans(2047, 288, 32, 2, 4, db32, db32));
    static_assert(uses_plans(2049, 288, 32, 2, 4, sb64, db32));
    static_assert(uses_plans(3072, 288, 32, 2, 4, sb64, db32));
    static_assert(uses_plans(4095, 288, 32, 2, 4, sb64, db32));
    static_assert(uses_plans(256, 288, 32, 2, 4, sb64, sb64));
    static_assert(uses_plans(512, 288, 32, 2, 4, sb64, sb64));
    static_assert(uses_plans(1024, 288, 32, 2, 4, sb64, db32));
    static_assert(uses_plans(2048, 288, 32, 2, 4, sb64, db32));
    static_assert(uses_plans(4096, 288, 32, 2, 4, sb64, sb64));
    static_assert(uses_plans(513, 256, 32, 4, 4, sb64, sb64));
    static_assert(uses_plans(768, 256, 32, 4, 4, sb64, sb64));
    static_assert(uses_plans(1023, 256, 32, 4, 4, sb64, sb64));
    static_assert(uses_plans(1024, 256, 32, 4, 4, sb64, sb64));

    static_assert(uses_plans(257, 288, 64, 3, 4, sb64, sb64));
    static_assert(uses_plans(384, 288, 64, 3, 4, sb64, sb64));
    static_assert(uses_plans(511, 288, 64, 3, 4, sb64, sb64));
    static_assert(uses_plans(512, 288, 64, 3, 4, sb64, sb64));
    static_assert(uses_plans(513, 288, 64, 3, 4, sb64, sb64));
    static_assert(uses_plans(768, 288, 64, 3, 4, sb64, sb64));
    static_assert(uses_plans(1023, 288, 64, 3, 4, sb64, sb64));
    static_assert(uses_plans(1024, 288, 64, 3, 4, sb64, db32));
    static_assert(uses_plans(257, 288, 64, 3, 6, sb64, sb64));
    static_assert(uses_plans(384, 288, 64, 3, 6, sb64, sb64));
    static_assert(uses_plans(511, 288, 64, 3, 6, sb64, sb64));
    static_assert(uses_plans(512, 288, 64, 3, 6, sb64, db32));
    static_assert(uses_plans(513, 288, 64, 3, 6, sb64, db32));
    static_assert(uses_plans(768, 288, 64, 3, 6, sb64, db32));
    static_assert(uses_plans(1023, 288, 64, 3, 6, sb64, db32));
    static_assert(uses_plans(1024, 288, 64, 3, 6, sb64, sb64));
    static_assert(uses_plans(257, 288, 64, 4, 6, sb64, sb64));
    static_assert(uses_plans(384, 288, 64, 4, 6, sb64, sb64));
    static_assert(uses_plans(511, 288, 64, 4, 6, sb64, sb64));
    static_assert(uses_plans(512, 288, 64, 4, 6, sb64, sb64));
    static_assert(uses_plans(513, 288, 64, 4, 6, sb64, sb64));
    static_assert(uses_plans(768, 288, 64, 4, 6, sb64, sb64));
    static_assert(uses_plans(1023, 288, 64, 4, 6, sb64, sb64));
    static_assert(uses_plans(1024, 288, 64, 4, 6, sb64, sb64));
    static_assert(uses_plans(257, 256, 64, 3, 4, sb64, db32));
    static_assert(uses_plans(384, 256, 64, 3, 4, sb64, db32));
    static_assert(uses_plans(511, 256, 64, 3, 4, sb64, db32));
    static_assert(uses_plans(512, 256, 64, 3, 4, sb64, db32));
    static_assert(uses_plans(513, 256, 64, 3, 4, sb64, sb64));
    static_assert(uses_plans(768, 256, 64, 3, 4, sb64, sb64));
    static_assert(uses_plans(1023, 256, 64, 3, 4, sb64, sb64));
    static_assert(uses_plans(1024, 256, 64, 3, 4, db32, db32));
    static_assert(uses_plans(257, 256, 64, 3, 6, sb64, sb64));
    static_assert(uses_plans(384, 256, 64, 3, 6, sb64, sb64));
    static_assert(uses_plans(511, 256, 64, 3, 6, sb64, sb64));
    static_assert(uses_plans(512, 256, 64, 3, 6, sb64, sb64));
    static_assert(uses_plans(513, 256, 64, 3, 6, sb64, sb64));
    static_assert(uses_plans(768, 256, 64, 3, 6, sb64, sb64));
    static_assert(uses_plans(1023, 256, 64, 3, 6, sb64, sb64));
    static_assert(uses_plans(1024, 256, 64, 3, 6, db32, db32));
    static_assert(uses_plans(257, 256, 64, 4, 6, sb64, sb64));
    static_assert(uses_plans(384, 256, 64, 4, 6, sb64, sb64));
    static_assert(uses_plans(511, 256, 64, 4, 6, sb64, sb64));
    static_assert(uses_plans(512, 256, 64, 4, 6, sb64, sb64));
    static_assert(uses_plans(513, 256, 64, 4, 6, sb64, sb64));
    static_assert(uses_plans(768, 256, 64, 4, 6, sb64, sb64));
    static_assert(uses_plans(1023, 256, 64, 4, 6, sb64, sb64));
    static_assert(uses_plans(1024, 256, 64, 4, 6, sb64, sb64));
    static_assert(uses_plans(257, 288, 32, 4, 4, sb64, sb64));
    static_assert(uses_plans(384, 288, 32, 4, 4, sb64, sb64));
    static_assert(uses_plans(511, 288, 32, 4, 4, sb64, sb64));
    static_assert(uses_plans(512, 288, 32, 4, 4, sb64, sb64));
    static_assert(uses_plans(513, 288, 32, 4, 4, sb64, sb64));
    static_assert(uses_plans(768, 288, 32, 4, 4, sb64, sb64));
    static_assert(uses_plans(1023, 288, 32, 4, 4, sb64, sb64));
    static_assert(uses_plans(1024, 288, 32, 4, 4, sb64, sb64));
    static_assert(uses_plans(257, 288, 32, 5, 5, sb64, sb64));
    static_assert(uses_plans(384, 288, 32, 5, 5, sb64, sb64));
    static_assert(uses_plans(511, 288, 32, 5, 5, sb64, sb64));
    static_assert(uses_plans(512, 288, 32, 5, 5, sb64, sb64));
    static_assert(uses_plans(513, 288, 32, 5, 5, sb64, sb64));
    static_assert(uses_plans(768, 288, 32, 5, 5, sb64, sb64));
    static_assert(uses_plans(1023, 288, 32, 5, 5, sb64, sb64));
    static_assert(uses_plans(1024, 288, 32, 5, 5, sb64, sb64));
    static_assert(uses_plans(257, 288, 32, 6, 6, sb64, sb64));
    static_assert(uses_plans(384, 288, 32, 6, 6, sb64, sb64));
    static_assert(uses_plans(511, 288, 32, 6, 6, sb64, sb64));
    static_assert(uses_plans(512, 288, 32, 6, 6, sb64, sb64));
    static_assert(uses_plans(513, 288, 32, 6, 6, sb64, sb64));
    static_assert(uses_plans(768, 288, 32, 6, 6, sb64, sb64));
    static_assert(uses_plans(1023, 288, 32, 6, 6, sb64, sb64));
    static_assert(uses_plans(1024, 288, 32, 6, 6, sb64, sb64));
    static_assert(uses_plans(513, 288, 32, 8, 8, sb64, sb64));
    static_assert(uses_plans(768, 288, 32, 8, 8, sb64, sb64));
    static_assert(uses_plans(1023, 288, 32, 8, 8, sb64, sb64));
    static_assert(uses_plans(513, 256, 32, 5, 5, sb64, sb64));
    static_assert(uses_plans(768, 256, 32, 5, 5, sb64, sb64));
    static_assert(uses_plans(1023, 256, 32, 5, 5, sb64, sb64));
    static_assert(uses_plans(513, 256, 32, 6, 6, sb64, sb64));
    static_assert(uses_plans(768, 256, 32, 6, 6, sb64, sb64));
    static_assert(uses_plans(1023, 256, 32, 6, 6, sb64, sb64));
    static_assert(uses_plans(513, 256, 32, 8, 8, sb64, sb64));
    static_assert(uses_plans(768, 256, 32, 8, 8, sb64, sb64));
    static_assert(uses_plans(1023, 256, 32, 8, 8, sb64, sb64));

    for (const int bits : {2, 3, 4, 5, 6, 8}) {
        if (measured_gguf_tiles(768, 256, {64, bits}, {64, bits}) ||
            measured_gguf_tiles(768, 288, {64, bits}, {64, bits})) {
            std::cerr << "GGUF tile selected for equal-width group-64 bank\n";
            return 1;
        }
    }
    static_assert(!measured_gguf_tiles(384, 256, {32, 4}, {32, 6}));
    static_assert(!measured_gguf_tiles(1536, 256, {32, 3}, {32, 4}));
    static_assert(!measured_gguf_tiles(3072, 256, {32, 3}, {32, 6}));
    static_assert(!measured_gguf_tiles(256, 128, {32, 4}, {32, 6}));
    static_assert(!measured_gguf_tiles(8192, 288, {64, 3}, {64, 3}));
    static_assert(!measured_gguf_tiles(8192, 288, {32, 4}, {32, 6}));
    static_assert(!measured_gguf_tiles(256, 256, {32, 4}, {64, 6}));
    if (gpu_cores() != 20) {
        return 0;
    }
    const std::string prefix = "switch_mlp.";
    struct Case {
        int experts, group, gate_bits, down_bits;
        std::vector<int> rows;
    };
    std::vector<Case> cases{
        {256, 32, 3, 4, {256, 384, 512, 768, 1024, 2048}},
        {256, 32, 3, 6, {256, 384, 512, 768, 1024, 1536, 2048, 4096}},
        {256, 32, 4, 6, {256, 512, 768, 1024}},
        {288, 32, 3, 6, {256, 384, 512, 768, 1024, 1536, 2048, 3072}},
        {288, 32, 4, 6, {384, 512, 768, 1024}},
        {288, 32, 3, 4, {256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096}},
        {256, 32, 2, 4, {256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096}},
        {288, 32, 2, 4, {256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096}},
        {256, 32, 4, 4, {768, 1024}},
        {288, 64, 3, 4, {384, 512, 768, 1024}},
        {288, 64, 3, 6, {384, 512, 768, 1024}},
        {288, 64, 4, 6, {384, 512, 768, 1024}},
        {256, 64, 3, 4, {384, 512, 768, 1024}},
        {256, 64, 3, 6, {384, 512, 768, 1024}},
        {256, 64, 4, 6, {384, 512, 768, 1024}},
        {288, 32, 4, 4, {384, 512, 768, 1024}},
        {288, 32, 5, 5, {384, 512, 768, 1024}},
        {288, 32, 6, 6, {384, 512, 768, 1024}},
        {288, 32, 8, 8, {768}},
        {256, 32, 5, 5, {768}},
        {256, 32, 6, 6, {768}},
        {256, 32, 8, 8, {768}},
    };
    for (size_t i = baseline_gguf_tiles; i < measured_gguf_tile_table.size(); ++i) {
        const auto& cell = measured_gguf_tile_table[i];
        auto bank = std::find_if(cases.begin(), cases.end(), [&](const Case& candidate) {
            return cell.experts == candidate.experts && cell.group == candidate.group &&
                   cell.gate_bits == candidate.gate_bits && cell.down_bits == candidate.down_bits;
        });
        if (bank == cases.end()) {
            cases.push_back({cell.experts, cell.group, cell.gate_bits, cell.down_bits, {}});
            bank = std::prev(cases.end());
        }
        const int middle = cell.rows + (cell.last_row - cell.rows) / 2;
        for (const int count : {cell.rows, middle, cell.last_row}) {
            if (std::find(bank->rows.begin(), bank->rows.end(), count) == bank->rows.end()) {
                bank->rows.push_back(count);
            }
        }
    }
    for (const auto& [experts, group, gate_bits, down_bits, rows] : cases) {
        const vf::Quant gate{group, gate_bits};
        const vf::Quant down{group, down_bits};
        std::mt19937 rng(4180u + gate_bits);
        Weights weights;
        add_expert_proj(weights, rng, prefix + "gate_proj", experts, gguf_intermediate, hidden, group, gate_bits);
        add_expert_proj(weights, rng, prefix + "up_proj", experts, gguf_intermediate, hidden, group, gate_bits);
        add_expert_proj(weights, rng, prefix + "down_proj", experts, hidden, gguf_intermediate, group, down_bits);
        for (const int count : rows) {
            const auto tile = measured_gguf_tiles(count, experts, gate, down);
            const auto before_prewarm = usage;
            const auto prewarm = [&] {
                return tile && seg_available(tile->gate, group, gate_bits) &&
                       ((tile->gate == tile->down && gate_bits == down_bits) ||
                        seg_available(tile->down, group, down_bits));
            };
            const auto prewarm_preserved_counts = [&] {
                return usage.seg_probe_passed == 1 &&
                       usage.seg_calls == before_prewarm.seg_calls &&
                       usage.gate_up_calls == before_prewarm.gate_up_calls &&
                       usage.routed_rows == before_prewarm.routed_rows &&
                       usage.seg_fallbacks == before_prewarm.seg_fallbacks;
            };
            if (!prewarm() || !prewarm_preserved_counts() ||
                !prewarm() || !prewarm_preserved_counts()) {
                std::cerr << "GGUF tile prewarm failed for " << experts << ' ' << group << ' '
                          << gate_bits << '+' << down_bits << " at " << count << " rows\n";
                return 1;
            }
            std::vector<uint32_t> raw_ids(count * active_experts);
            for (int r = 0; r < count; ++r) {
                for (int k = 0; k < active_experts; ++k) {
                    raw_ids[r * active_experts + k] = (r * 53 + k * 37) % experts;
                }
            }
            const auto maps = route_maps(Array(raw_ids.data(), {count, active_experts}, mx::uint32), experts);
            if (!maps) {
                return 1;
            }
            const auto x = mx::random::uniform(Array(-1.f), Array(1.f), {count, hidden},
                                                mx::bfloat16, mx::random::key(523));
            const auto sorted = mx::expand_dims(mx::take(x, maps->row_map, 0), 1);
            const auto g = weights.expert(sorted, maps->sorted_ids, prefix + "gate_proj", true);
            const auto u = weights.expert(sorted, maps->sorted_ids, prefix + "up_proj", true);
            const auto stock = weights.expert(clamped_swiglu_compiled(g, u),
                                              maps->sorted_ids, prefix + "down_proj", true);
            const auto before = usage.seg_calls;
            const auto fused = routed(weights, prefix, x, maps->sorted_ids, maps->row_map);
            if (!fused || usage.seg_calls != before + 1 || !memcmp_equal(*fused, stock)) {
                std::cerr << "GGUF tile differs from stock for " << experts << ' ' << group << ' '
                          << gate_bits << '+' << down_bits << " at " << count << " rows\n";
                return 1;
            }
        }
        mx::synchronize();
    }
    return 0;
}

int run_quant_matrix() {
    constexpr int rows = 128;
    constexpr int experts = 8;
    struct Cfg {
        const char* name;
        int gb, gg, db, dg;
    };
    const std::vector<Cfg> cfgs{
        {"g4g32_d6g32",   4, 32, 6, 32},
        {"g5g64_d5g32",   5, 64, 5, 32},
        {"g6g32_d4g64",   6, 32, 4, 64},
        {"g8g32_d8g32",   8, 32, 8, 32},
        {"g8g64_d8g64",   8, 64, 8, 64},
        {"g4g128_d4g128", 4, 128, 4, 128},
    };

    // Verify down_plan_for removes the group_size==64 && bits==4 ceiling across quant formats.
    const auto expected_down = prefill_moe::cap_tile_rows(prefill_moe::seg96, prefill_moe::gpu_cores());
    for (const auto& c : cfgs) {
        const auto plan = prefill_moe::down_plan_for(
            84 * 288, 288, prefill_moe::intermediate, prefill_moe::hidden, vf::Quant{c.dg, c.db});
        if (plan != expected_down) {
            std::cerr << "down_plan_for mismatch on " << c.name << "\n";
            return 1;
        }
    }

    std::mt19937 rng(20261224u);
    std::vector<uint32_t> id_vals(static_cast<size_t>(rows) * prefill_moe::active_experts);
    for (int t = 0; t < rows; ++t) {
        for (int k = 0; k < prefill_moe::active_experts; ++k) {
            id_vals[static_cast<size_t>(t) * prefill_moe::active_experts + k] =
                static_cast<uint32_t>((t * 13 + k * 7) % experts);
        }
    }
    const Array raw_ids(id_vals.data(), {rows, prefill_moe::active_experts}, mx::uint32);
    const auto maps = prefill_moe::route_maps(raw_ids, experts);
    if (!maps) {
        std::cerr << "route_maps unavailable\n";
        return 1;
    }
    mx::eval(maps->sorted_ids, maps->row_map);
    auto row_map_u32 = mx::contiguous(maps->row_map);
    mx::eval(row_map_u32);
    const uint32_t* rmap_ptr = row_map_u32.data<uint32_t>();

    // Exact +-10 clamp boundary witness with single-column input and deterministic affine weights
    {
        constexpr std::array<float, 6> targets{9.9375f, 10.0f, 10.0625f, -9.9375f, -10.0f, -10.0625f};
        Weights ww;
        const std::string pfx = "model.language_model.layers.5.mlp.switch_mlp.";
        auto add_witness = [&](const std::string& key, int out_dim, int in_dim, bool put_targets) {
            const int pack = in_dim * 4 / 32;
            const int groups = in_dim / 64;
            auto wt = mx::zeros({experts, out_dim, pack}, mx::uint32);
            auto sc = mx::ones({experts, out_dim, groups}, mx::bfloat16);
            std::vector<float> bhost(static_cast<size_t>(experts) * out_dim * groups,
                                     put_targets ? 0.0f : 0.125f);
            if (put_targets) {
                for (int e = 0; e < experts; ++e) {
                    for (int t = 0; t < static_cast<int>(targets.size()); ++t) {
                        const size_t idx = (static_cast<size_t>(e) * out_dim + t) * groups;
                        bhost[idx] = targets[t];
                    }
                }
            }
            auto bi = mx::astype(Array(bhost.data(), {experts, out_dim, groups}, mx::float32), mx::bfloat16);
            mx::eval(wt, sc, bi);
            ww.tensors.emplace(key + ".weight", std::move(wt));
            ww.tensors.emplace(key + ".scales", std::move(sc));
            ww.tensors.emplace(key + ".biases", std::move(bi));
            ww.overrides.emplace(key, vf::Quant{64, 4});
        };
        add_witness(pfx + "gate_proj", prefill_moe::intermediate, prefill_moe::hidden, true);
        add_witness(pfx + "up_proj", prefill_moe::intermediate, prefill_moe::hidden, true);
        add_witness(pfx + "down_proj", prefill_moe::hidden, prefill_moe::intermediate, false);

        std::vector<float> xhost(static_cast<size_t>(rows) * prefill_moe::hidden, 0.0f);
        for (int r = 0; r < rows; ++r) {
            xhost[static_cast<size_t>(r) * prefill_moe::hidden] = 1.0f;
        }
        auto xw = mx::astype(Array(xhost.data(), {rows, prefill_moe::hidden}, mx::float32), mx::bfloat16);
        mx::eval(xw);
        auto x_sorted = mx::expand_dims(mx::take(xw, maps->row_map, 0), 1);
        auto pre_gate = mx::astype(ww.expert(x_sorted, maps->sorted_ids, pfx + "gate_proj", true), mx::float32);
        mx::eval(pre_gate);
        const float* pg = pre_gate.data<float>();
        for (size_t t = 0; t < targets.size(); ++t) {
            if (pg[t] != targets[t]) {
                std::cerr << "prefill pre-clamp witness did not hit exact boundary " << targets[t] << "\n";
                return 1;
            }
        }
        auto stock_act = prefill_moe::clamped_swiglu(
            ww.expert(x_sorted, maps->sorted_ids, pfx + "gate_proj", true),
            ww.expert(x_sorted, maps->sorted_ids, pfx + "up_proj", true));
        auto stock_out = ww.expert(stock_act, maps->sorted_ids, pfx + "down_proj", true);

        const auto act_before = prefill_moe::usage.gate_up_calls;
        auto fused_act = prefill_moe::activate(ww, pfx, xw, maps->sorted_ids, maps->row_map);
        if (!fused_act || prefill_moe::usage.gate_up_calls != act_before + 1 ||
            !memcmp_equal(*fused_act, stock_act)) {
            std::cerr << "prefill activate() exact +-10 clamp witness mismatch\n";
            return 1;
        }
        const auto seg_before = prefill_moe::usage.seg_calls;
        auto fused_out = prefill_moe::routed(ww, pfx, xw, maps->sorted_ids, maps->row_map);
        if (!fused_out || prefill_moe::usage.seg_calls != seg_before + 1 ||
            !memcmp_equal(*fused_out, stock_out)) {
            std::cerr << "prefill routed() exact +-10 clamp witness mismatch\n";
            return 1;
        }
    }

    for (size_t ci = 0; ci < cfgs.size(); ++ci) {
        const auto& c = cfgs[ci];
        mx::synchronize();
        mx::clear_cache();
        Weights weights;
        const std::string switch_prefix = "model.language_model.layers.5.mlp.switch_mlp.";
        add_expert_proj(weights, rng, switch_prefix + "gate_proj",
                        experts, prefill_moe::intermediate, prefill_moe::hidden, c.gg, c.gb);
        add_expert_proj(weights, rng, switch_prefix + "up_proj",
                        experts, prefill_moe::intermediate, prefill_moe::hidden, c.gg, c.gb);
        add_expert_proj(weights, rng, switch_prefix + "down_proj",
                        experts, prefill_moe::hidden, prefill_moe::intermediate, c.dg, c.db);

        auto stock_activate = [&](const Array& tok) {
            auto x_sorted = mx::expand_dims(mx::take(tok, maps->row_map, 0), 1);
            auto gate = weights.expert(x_sorted, maps->sorted_ids, switch_prefix + "gate_proj", true);
            auto up = weights.expert(x_sorted, maps->sorted_ids, switch_prefix + "up_proj", true);
            return prefill_moe::clamped_swiglu(gate, up);
        };
        auto stock_routed = [&](const Array& tok) {
            auto act = stock_activate(tok);
            return weights.expert(act, maps->sorted_ids, switch_prefix + "down_proj", true);
        };

        // 1. Standard routed() and activate() hit assertions + memcmp==0 0-ULP parity
        std::vector<float> x_vals(static_cast<size_t>(rows) * prefill_moe::hidden);
        for (auto& v : x_vals) {
            v = static_cast<float>(static_cast<int>(rng() % 1025) - 512) / 128.0f;
        }
        auto x = mx::astype(Array(x_vals.data(), {rows, prefill_moe::hidden}), mx::bfloat16);
        mx::eval(x);
        const auto seg_before = prefill_moe::usage.seg_calls;
        auto fused = prefill_moe::routed(weights, switch_prefix, x, maps->sorted_ids, maps->row_map);
        if (!fused || prefill_moe::usage.seg_calls != seg_before + 1) {
            std::cerr << "routed() fell back on " << c.name << "\n";
            return 1;
        }
        auto ref = stock_routed(x);
        if (!memcmp_equal(*fused, ref)) {
            std::cerr << "routed() memcmp mismatch on " << c.name << "\n";
            return 1;
        }

        if (c.gb == 4 && c.db == 6) {
            constexpr int width = prefill_moe::intermediate;
            std::vector<uint32_t> signs(width / 32, 0xf321c789);
            const vf::oqh::Mask mask{Array(signs.data(), {width / 32}, mx::uint32), 256, width, signs};
            // Decline the down plan while letting the gate/up probe run normally.
            constexpr auto unavailable = [](prefill_moe::Plan, int, int) { return false; };
            const auto before = prefill_moe::usage;
            const auto fallback = prefill_moe::routed<unavailable>(
                weights, switch_prefix, x, maps->sorted_ids, maps->row_map, &mask);
            auto stock = weights.expert(vf::oqh::fwht(stock_activate(x), mask), maps->sorted_ids,
                                        switch_prefix + "down_proj", true);
            if (!fallback || !memcmp_equal(*fallback, stock) ||
                prefill_moe::usage.seg_fallbacks != before.seg_fallbacks + 1 ||
                prefill_moe::usage.seg_calls != before.seg_calls ||
                prefill_moe::usage.gate_up_calls != before.gate_up_calls + 1) {
                std::cerr << "rotated segmented down fallback mismatch\n";
                return 1;
            }
        }

        const auto act_before = prefill_moe::usage.gate_up_calls;
        auto act_fused = prefill_moe::activate(weights, switch_prefix, x, maps->sorted_ids, maps->row_map);
        if (!act_fused || prefill_moe::usage.gate_up_calls != act_before + 1) {
            std::cerr << "activate() fell back on " << c.name << "\n";
            return 1;
        }
        auto act_ref = stock_activate(x);
        if (!memcmp_equal(*act_fused, act_ref)) {
            std::cerr << "activate() memcmp mismatch on " << c.name << "\n";
            return 1;
        }

        // 2a. Finite extremes (+0.0, -0.0, sparse single-col 0x7f7f, exact +-10 clamp witness) with strict memcmp==0
        {
            std::vector<uint16_t> raw(static_cast<size_t>(rows) * prefill_moe::hidden, 0x3c00u);
            std::fill_n(raw.data() + 0 * prefill_moe::hidden, prefill_moe::hidden, uint16_t{0x0000u});
            std::fill_n(raw.data() + 1 * prefill_moe::hidden, prefill_moe::hidden, uint16_t{0x8000u});
            std::fill_n(raw.data() + 2 * prefill_moe::hidden, prefill_moe::hidden, uint16_t{0x0000u});
            raw[2 * prefill_moe::hidden + 17] = 0x7f7fu;
            for (int col = 0; col < prefill_moe::hidden; ++col) {
                raw[3 * prefill_moe::hidden + col] = (col % 2 == 0) ? 0x4180u : 0xc180u;
            }
            auto x_fin = mx::view(Array(raw.data(), {rows, prefill_moe::hidden}, mx::uint16), mx::bfloat16);
            mx::eval(x_fin);
            const auto seg_fin = prefill_moe::usage.seg_calls;
            auto fused_fin = prefill_moe::routed(weights, switch_prefix, x_fin, maps->sorted_ids, maps->row_map);
            if (!fused_fin || prefill_moe::usage.seg_calls != seg_fin + 1) {
                std::cerr << "routed() fell back on finite extremes " << c.name << "\n";
                return 1;
            }
            auto ref_fin = stock_routed(x_fin);
            if (!memcmp_equal(*fused_fin, ref_fin)) {
                std::cerr << "routed() finite extreme memcmp mismatch on " << c.name << "\n";
                return 1;
            }
        }

        // 2b. Non-finite extremes (full 0x7f7f, +inf, -inf, qNaN) isolated from normal rows >= 4
        {
            std::vector<uint16_t> raw(static_cast<size_t>(rows) * prefill_moe::hidden, 0x3c00u);
            const std::array<uint16_t, 4> specials{0x7f7fu, 0x7f80u, 0xff80u, 0x7fc0u};
            for (size_t r = 0; r < specials.size(); ++r) {
                std::fill_n(raw.data() + r * prefill_moe::hidden, prefill_moe::hidden, specials[r]);
            }
            auto x_ext = mx::view(Array(raw.data(), {rows, prefill_moe::hidden}, mx::uint16), mx::bfloat16);
            mx::eval(x_ext);
            const auto seg_ext = prefill_moe::usage.seg_calls;
            auto fused_ext = prefill_moe::routed(weights, switch_prefix, x_ext, maps->sorted_ids, maps->row_map);
            if (!fused_ext || prefill_moe::usage.seg_calls != seg_ext + 1) {
                std::cerr << "routed() fell back on non-finite extremes " << c.name << "\n";
                return 1;
            }
            auto ref_ext = stock_routed(x_ext);
            if (!same_or_both_nan(*fused_ext, ref_ext)) {
                std::cerr << "routed() non-finite extreme mismatch on " << c.name << "\n";
                return 1;
            }
            auto fu16 = mx::contiguous(mx::view(*fused_ext, mx::uint16));
            auto ru16 = mx::contiguous(mx::view(ref_ext, mx::uint16));
            mx::eval(fu16, ru16);
            const uint16_t* fp = fu16.data<uint16_t>();
            const uint16_t* rp = ru16.data<uint16_t>();
            const int routes = maps->sorted_ids.shape(0);
            for (int r = 0; r < routes; ++r) {
                if (rmap_ptr[r] < 4) {
                    continue;
                }
                const size_t off = static_cast<size_t>(r) * prefill_moe::hidden;
                if (std::memcmp(fp + off, rp + off, static_cast<size_t>(prefill_moe::hidden) * 2) != 0) {
                    std::cerr << "routed() normal row polluted by non-finite row on " << c.name << "\n";
                    return 1;
                }
            }
        }

        // 3. Non-contiguous column-strided unevaluated lazy mx::slice with independent stock copy
        {
            auto make_lazy = [&]() {
                auto wide = mx::add(mx::astype(mx::random::normal({rows + 16, prefill_moe::hidden * 2},
                                                                  mx::float32, 0.f, 0.5f,
                                                                  mx::random::key(900 + ci)),
                                               mx::bfloat16),
                                    Array(0.01f, mx::bfloat16));
                return mx::slice(wide, {7, 0}, {7 + rows, prefill_moe::hidden * 2}, {1, 2});
            };
            auto lazy_fused = make_lazy();
            auto lazy_ref = make_lazy();
            if (lazy_fused.is_available()) {
                std::cerr << "lazy slice was already evaluated on " << c.name << "\n";
                return 1;
            }
            const auto seg_sl = prefill_moe::usage.seg_calls;
            auto fused_s = prefill_moe::routed(weights, switch_prefix, lazy_fused, maps->sorted_ids, maps->row_map);
            if (!fused_s || prefill_moe::usage.seg_calls != seg_sl + 1) {
                std::cerr << "routed() fell back on strided lazy slice on " << c.name << "\n";
                return 1;
            }
            mx::eval(*fused_s);
            if (lazy_fused.flags().row_contiguous || lazy_fused.strides(1) != 2) {
                std::cerr << "strided lazy slice was unexpectedly row-contiguous on " << c.name << "\n";
                return 1;
            }
            if (lazy_ref.is_available()) {
                std::cerr << "independent stock lazy slice was unexpectedly materialized on " << c.name << "\n";
                return 1;
            }
            auto ref_s = stock_routed(lazy_ref);
            mx::eval(ref_s);
            if (lazy_ref.flags().row_contiguous || lazy_ref.strides(1) != 2) {
                std::cerr << "stock strided slice was unexpectedly row-contiguous on " << c.name << "\n";
                return 1;
            }
            if (!memcmp_equal(*fused_s, ref_s)) {
                std::cerr << "routed() strided lazy slice memcmp mismatch on " << c.name << "\n";
                return 1;
            }
        }

        // 4. Real physical qNaN buffer pool poisoning with hard pointer-reuse assertion
        if (ci == 0 || ci == 1) {
            const int routes = maps->sorted_ids.shape(0);
            const size_t prev_limit = mx::set_cache_limit(uint64_t{256} << 20);
            mx::synchronize();
            mx::clear_cache();
            std::unordered_set<const void*> poisoned;
            {
                std::vector<uint16_t> host_mid(
                    static_cast<size_t>(routes) * prefill_moe::intermediate, uint16_t{0x7fc0u});
                std::vector<uint16_t> host_out(
                    static_cast<size_t>(routes) * prefill_moe::hidden, uint16_t{0x7fc0u});
                Array p_mid(host_mid.data(), {routes, 1, prefill_moe::intermediate}, mx::uint16);
                Array p_out(host_out.data(), {routes, 1, prefill_moe::hidden}, mx::uint16);
                mx::eval(p_mid, p_out);
                mx::synchronize();
                poisoned.insert(p_mid.data<void>());
                poisoned.insert(p_out.data<void>());
            }
            const auto seg_p = prefill_moe::usage.seg_calls;
            auto fused_p = prefill_moe::routed(weights, switch_prefix, x, maps->sorted_ids, maps->row_map);
            if (!fused_p || prefill_moe::usage.seg_calls != seg_p + 1) {
                std::cerr << "routed() declined qNaN pool test on " << c.name << "\n";
                mx::set_cache_limit(prev_limit);
                return 1;
            }
            mx::eval(*fused_p);
            mx::synchronize();
            const bool reused = poisoned.contains(fused_p->data<void>());
            std::cout << "{\"quant_matrix\":\"" << c.name << "\",\"qnan_pool_reused\":"
                      << (reused ? "true" : "false") << "}\n";
            if (!reused) {
                std::cerr << "routed() qNaN pool physical pointer was not reused on " << c.name << "\n";
                mx::set_cache_limit(prev_limit);
                return 1;
            }
            if (!memcmp_equal(*fused_p, ref)) {
                std::cerr << "routed() qNaN pool poison mismatch on " << c.name << "\n";
                mx::set_cache_limit(prev_limit);
                return 1;
            }
            mx::synchronize();
            mx::clear_cache();
            mx::set_cache_limit(prev_limit);
        }
    }

    // Packed banks may match even when their geometry keeps them on the stock route.
    if (!prefill_moe::valid_bits(2) || !prefill_moe::valid_bits(3)) {
        std::cerr << "valid_bits() rejected 2-bit or 3-bit\n";
        return 1;
    }
    for (int bits : {2, 3}) {
        constexpr int experts = 8;
        constexpr int hidden = 512;
        constexpr int inter = 256;
        constexpr int group = 64;
        const auto make_bank = [&](int n, int k, uint64_t seed) {
            auto raw = mx::astype(mx::random::normal({experts, n, k}, mx::float32, 0.0f, 0.08f, mx::random::key(seed)),
                                  mx::bfloat16);
            auto q = mx::quantize(raw, group, bits, "affine");
            mx::eval(q);
            return q;
        };
        const auto gate_q = make_bank(inter, hidden, 91001u + static_cast<uint64_t>(bits));
        const auto up_q = make_bank(inter, hidden, 91011u + static_cast<uint64_t>(bits));
        const auto down_q = make_bank(hidden, inter, 91021u + static_cast<uint64_t>(bits));
        const prefill_moe::Packed gate{gate_q[0], gate_q[1], gate_q[2]};
        const prefill_moe::Packed up{up_q[0], up_q[1], up_q[2]};
        const prefill_moe::Packed down{down_q[0], down_q[1], down_q[2]};
        if (!prefill_moe::matches(gate, experts, inter, hidden, mx::bfloat16, group, bits) ||
            !prefill_moe::matches(down, experts, hidden, inter, mx::bfloat16, group, bits)) {
            std::cerr << "matches() rejected " << bits << "-bit bank\n";
            return 1;
        }
        auto w7 = mx::zeros({experts, inter, hidden * 7 / 32}, mx::uint32);
        mx::eval(w7);
        const prefill_moe::Packed bad7{w7, gate_q[1], gate_q[2]};
        if (prefill_moe::matches(bad7, experts, inter, hidden, mx::bfloat16, group, 7)) {
            std::cerr << "matches() accepted unsupported 7-bit bank\n";
            return 1;
        }
        vf::Weights weights;
        const std::string pfx = "layer.switch_mlp.";
        auto put = [&](const std::string& name, const prefill_moe::Packed& p) {
            weights.tensors.emplace(name + ".weight", p.weight);
            weights.tensors.emplace(name + ".scales", p.scales);
            weights.tensors.emplace(name + ".biases", p.biases);
            weights.overrides.emplace(name, vf::Quant{group, bits});
            weights.modes.emplace(name, vf::QuantMode::affine);
        };
        put(pfx + "gate_proj", gate);
        put(pfx + "up_proj", up);
        put(pfx + "down_proj", down);
        auto x = mx::astype(mx::random::normal({128, hidden}, mx::float32, 0.0f, 0.25f, mx::random::key(91031u)),
                            mx::bfloat16);
        auto ids = mx::remainder(mx::arange(128 * 4, mx::uint32), Array(static_cast<uint32_t>(experts), mx::uint32));
        auto row_map = mx::floor_divide(mx::arange(128 * 4, mx::uint32), Array(4u, mx::uint32));
        mx::eval(x, ids, row_map);
        if (prefill_moe::routed(weights, pfx, x, ids, row_map).has_value() ||
            prefill_moe::activate(weights, pfx, x, ids, row_map).has_value()) {
            std::cerr << "routed() or activate() accepted an unqualified " << bits << "-bit shape\n";
            return 1;
        }
    }
    return 0;
}
int run_weighted_sum_add_tests() {
    struct ScopedEnv {
        const char* key;
        std::optional<std::string> prev;
        ScopedEnv(const char* k, const char* v) : key(k) {
            if (const char* cur = std::getenv(k)) {
                prev = std::string(cur);
            }
            ::setenv(k, v, 1);
        }
        ~ScopedEnv() {
            if (prev) {
                ::setenv(key, prev->c_str(), 1);
            } else {
                ::unsetenv(key);
            }
        }
    };
    auto make_edge_bf16 = [](const mx::Shape& shape, uint32_t seed) {
        size_t n = 1;
        for (int d : shape) n *= static_cast<size_t>(d);
        std::vector<float> vals(n);
        uint32_t s = seed;
        for (size_t i = 0; i < n; ++i) {
            s = s * 1664525u + 1013904223u;
            if (i % 31 == 0) {
                vals[i] = -0.0f;
            } else if (i % 47 == 0) {
                vals[i] = std::numeric_limits<float>::quiet_NaN();
            } else {
                vals[i] = (static_cast<float>(s & 0xFFFFu) / 32768.0f - 1.0f) * 2.0f;
            }
        }
        Array a = mx::astype(Array(vals.data(), shape, mx::float32), mx::bfloat16);
        mx::eval(a);
        return a;
    };
    auto stock_gpu = [](const Array& down, const Array& inv, const Array& weights, const Array& shared) {
        return mx::add(prefill_moe::weighted_sum(down, inv, weights), shared);
    };
    auto stock_cpu = [](const Array& down, const Array& inv, const Array& weights, const Array& shared) {
        const int rows = weights.shape(0);
        const int top_k = weights.shape(1);
        const int width = down.shape(-1);
        auto unsorted = mx::reshape(mx::take(down, inv, 0), {rows, top_k, width});
        auto ws = mx::astype(
            mx::sum(mx::multiply(mx::astype(unsorted, mx::float32),
                                 mx::expand_dims(mx::astype(weights, mx::float32), -1)),
                    1, false),
            down.dtype());
        return mx::add(ws, shared);
    };

    // 1. Bytewise 0-ULP parity (including -0.0, qNaN, and odd row counts) + env=1 / env=0 hits.
    {
        constexpr int rows = 7;
        constexpr int top_k = 8;
        constexpr int width = 24;
        Array down = make_edge_bf16({rows * top_k, 1, width}, 7101);
        Array shared = make_edge_bf16({rows, width}, 7102);
        std::vector<uint32_t> inv_v(static_cast<size_t>(rows * top_k));
        std::vector<float> w_v(static_cast<size_t>(rows * top_k));
        for (int i = 0; i < rows * top_k; ++i) {
            inv_v[static_cast<size_t>(i)] = static_cast<uint32_t>((i * 11 + 3) % (rows * top_k));
            w_v[static_cast<size_t>(i)] = 0.05f + static_cast<float>((i * 7 + 1) % 19) * 0.02f;
        }
        Array inv(inv_v.data(), {rows * top_k}, mx::uint32);
        Array weights(w_v.data(), {rows, top_k}, mx::float32);
        mx::eval(inv, weights);

        Array ref = stock_gpu(down, inv, weights, shared);
        {
            ScopedEnv en("VESPERFORGE_GLM_MOE_WEIGHTED_SUM_ADD", "1");
            const uint64_t h0 = prefill_moe::usage.weighted_sum_add_calls;
            Array got = prefill_moe::weighted_sum_add(down, inv, weights, shared);
            if (prefill_moe::usage.weighted_sum_add_calls - h0 != 1ULL) {
                std::cerr << "weighted_sum_add env=1 did not increment hit counter by 1\n";
                return 1;
            }
            if (!memcmp_equal(got, ref)) {
                std::cerr << "weighted_sum_add env=1 memcmp mismatch\n";
                return 1;
            }
        }
        {
            ScopedEnv dis("VESPERFORGE_GLM_MOE_WEIGHTED_SUM_ADD", "0");
            const uint64_t h0 = prefill_moe::usage.weighted_sum_add_calls;
            Array got = prefill_moe::weighted_sum_add(down, inv, weights, shared);
            if (prefill_moe::usage.weighted_sum_add_calls - h0 != 0ULL) {
                std::cerr << "weighted_sum_add env=0 must not hit fused kernel\n";
                return 1;
            }
            if (!memcmp_equal(got, ref)) {
                std::cerr << "weighted_sum_add env=0 memcmp mismatch\n";
                return 1;
            }
        }
    }

    // 1b. Float16 contiguous positive parity + env=1 hit verification.
    {
        constexpr int rows = 5;
        constexpr int top_k = 8;
        constexpr int width = 24;
        auto make_edge_f16 = [](const mx::Shape& shape, uint32_t seed) {
            size_t n = 1;
            for (int d : shape) n *= static_cast<size_t>(d);
            std::vector<float> vals(n);
            uint32_t s = seed;
            for (size_t i = 0; i < n; ++i) {
                s = s * 1664525u + 1013904223u;
                if (i % 29 == 0) {
                    vals[i] = -0.0f;
                } else if (i % 43 == 0) {
                    vals[i] = std::numeric_limits<float>::quiet_NaN();
                } else {
                    vals[i] = (static_cast<float>(s & 0xFFFFu) / 32768.0f - 1.0f) * 2.0f;
                }
            }
            Array a = mx::astype(Array(vals.data(), shape, mx::float32), mx::float16);
            mx::eval(a);
            return a;
        };
        Array down = make_edge_f16({rows * top_k, 1, width}, 7151);
        Array shared = make_edge_f16({rows, width}, 7152);
        std::vector<uint32_t> inv_v(static_cast<size_t>(rows * top_k));
        std::vector<float> w_v(static_cast<size_t>(rows * top_k));
        for (int i = 0; i < rows * top_k; ++i) {
            inv_v[static_cast<size_t>(i)] = static_cast<uint32_t>((i * 11 + 3) % (rows * top_k));
            w_v[static_cast<size_t>(i)] = 0.05f + static_cast<float>((i * 7 + 1) % 19) * 0.02f;
        }
        Array inv(inv_v.data(), {rows * top_k}, mx::uint32);
        Array weights(w_v.data(), {rows, top_k}, mx::float32);
        mx::eval(inv, weights);

        ScopedEnv en("VESPERFORGE_GLM_MOE_WEIGHTED_SUM_ADD", "1");
        const uint64_t h0 = prefill_moe::usage.weighted_sum_add_calls;
        Array got = prefill_moe::weighted_sum_add(down, inv, weights, shared);
        if (prefill_moe::usage.weighted_sum_add_calls - h0 != 1ULL ||
            !memcmp_equal(got, stock_gpu(down, inv, weights, shared))) {
            std::cerr << "weighted_sum_add float16 positive test failed\n";
            return 1;
        }
    }

    // 2. Non-contiguous lazy transpose input: ensure_row_contiguous = true must materialize
    // safely with hit == 1 and bytewise 0-ULP parity.
    {
        constexpr int rows = 5;
        constexpr int top_k = 8;
        constexpr int width = 16;
        Array down = make_edge_bf16({rows * top_k, 1, width}, 7201);
        Array shared_base = make_edge_bf16({width, rows}, 7202);
        Array shared_contig = make_edge_bf16({rows, width}, 7203);
        std::vector<uint32_t> inv_v(static_cast<size_t>(rows * top_k));
        std::vector<float> w_v(static_cast<size_t>(rows * top_k));
        for (int i = 0; i < rows * top_k; ++i) {
            inv_v[static_cast<size_t>(i)] = static_cast<uint32_t>((i * 13 + 5) % (rows * top_k));
            w_v[static_cast<size_t>(i)] = 0.1f + static_cast<float>((i * 5 + 2) % 17) * 0.01f;
        }
        Array inv(inv_v.data(), {rows * top_k}, mx::uint32);
        Array weights(w_v.data(), {rows, top_k}, mx::float32);
        mx::eval(inv, weights);

        ScopedEnv en("VESPERFORGE_GLM_MOE_WEIGHTED_SUM_ADD", "1");
        const uint64_t h0 = prefill_moe::usage.weighted_sum_add_calls;
        Array pos = prefill_moe::weighted_sum_add(down, inv, weights, shared_contig);
        if (prefill_moe::usage.weighted_sum_add_calls - h0 != 1ULL ||
            !memcmp_equal(pos, stock_gpu(down, inv, weights, shared_contig))) {
            std::cerr << "weighted_sum_add contiguous positive witness failed\n";
            return 1;
        }

        Array lazy_shared_t = mx::transpose(shared_base, {1, 0});
        const uint64_t h1 = prefill_moe::usage.weighted_sum_add_calls;
        Array got_t = prefill_moe::weighted_sum_add(down, inv, weights, lazy_shared_t);
        if (prefill_moe::usage.weighted_sum_add_calls - h1 != 1ULL ||
            !memcmp_equal(got_t, stock_gpu(down, inv, weights, lazy_shared_t))) {
            std::cerr << "weighted_sum_add lazy transpose ensure_row_contiguous test failed\n";
            return 1;
        }
    }

    // 3. Real GLM moe graph with rows >= 64, default router (not routed_only), and shared_out.
    {
        constexpr int rows = 64;
        constexpr int experts = 8;
        constexpr int hidden = vf::glm53::hidden;
        constexpr int inter = 256;
        constexpr int shared_inter = 128;
        std::mt19937 rng(7251u);
        Weights weights;
        weights.defaults = {64, 4};
        const std::string layer = "model.language_model.layers.3.mlp";
        const std::string switch_prefix = layer + ".switch_mlp.";
        const std::string shared_prefix = layer + ".shared_experts.";
        add_q4_expert_proj(weights, rng, switch_prefix + "gate_proj", experts, inter, hidden);
        add_q4_expert_proj(weights, rng, switch_prefix + "up_proj", experts, inter, hidden);
        add_q4_expert_proj(weights, rng, switch_prefix + "down_proj", experts, hidden, inter);
        auto make_bf16_w = [](const mx::Shape& shape, uint64_t seed) {
            Array a = mx::astype(mx::random::normal(shape, mx::float32, 0.0f, 0.05f, mx::random::key(seed)),
                                 mx::bfloat16);
            mx::eval(a);
            return a;
        };
        weights.tensors.emplace(layer + ".gate.weight", make_bf16_w({experts, hidden}, 7261u));
        Array bias = mx::random::normal({experts}, mx::float32, 0.0f, 0.05f, mx::random::key(7262u));
        mx::eval(bias);
        weights.tensors.emplace(layer + ".gate.e_score_correction_bias", bias);
        weights.tensors.emplace(shared_prefix + "gate_proj.weight", make_bf16_w({shared_inter, hidden}, 7263u));
        weights.tensors.emplace(shared_prefix + "up_proj.weight", make_bf16_w({shared_inter, hidden}, 7264u));
        weights.tensors.emplace(shared_prefix + "down_proj.weight", make_bf16_w({hidden, shared_inter}, 7265u));

        Array x = make_bf16_w({rows, hidden}, 7266u);
        vf::glm_decode_moe::State decode_state;

        Array out_fused(0.0f);
        {
            ScopedEnv en("VESPERFORGE_GLM_MOE_WEIGHTED_SUM_ADD", "1");
            const uint64_t add0 = prefill_moe::usage.weighted_sum_add_calls;
            const uint64_t ws0 = prefill_moe::usage.weighted_sum_calls;
            out_fused = vf::glm53::moe(weights, layer, x, 3, true, decode_state, nullptr, false);
            mx::eval(out_fused);
            if (prefill_moe::usage.weighted_sum_add_calls - add0 != 1ULL ||
                prefill_moe::usage.weighted_sum_calls - ws0 != 0ULL) {
                std::cerr << "real GLM moe env=1 did not route through weighted_sum_add\n";
                return 1;
            }
        }
        Array out_stock(0.0f);
        {
            ScopedEnv dis("VESPERFORGE_GLM_MOE_WEIGHTED_SUM_ADD", "0");
            const uint64_t add0 = prefill_moe::usage.weighted_sum_add_calls;
            const uint64_t ws0 = prefill_moe::usage.weighted_sum_calls;
            out_stock = vf::glm53::moe(weights, layer, x, 3, true, decode_state, nullptr, false);
            mx::eval(out_stock);
            if (prefill_moe::usage.weighted_sum_add_calls - add0 != 0ULL ||
                prefill_moe::usage.weighted_sum_calls - ws0 != 1ULL) {
                std::cerr << "real GLM moe env=0 did not fall back to weighted_sum\n";
                return 1;
            }
        }
        if (!memcmp_equal(out_fused, out_stock)) {
            std::cerr << "real GLM moe weighted_sum_add memcmp mismatch\n";
            return 1;
        }
    }

    // 4. Direct CPU negative test under env=1.
    {
        constexpr int rows = 4;
        constexpr int top_k = 8;
        constexpr int width = 16;
        const auto prev_dev = mx::default_device();
        mx::set_default_device(mx::Device::cpu);
        ScopedEnv en("VESPERFORGE_GLM_MOE_WEIGHTED_SUM_ADD", "1");
        Array down = make_edge_bf16({rows * top_k, 1, width}, 7301);
        Array shared = make_edge_bf16({rows, width}, 7302);
        std::vector<uint32_t> inv_v(static_cast<size_t>(rows * top_k));
        std::vector<float> w_v(static_cast<size_t>(rows * top_k));
        for (int i = 0; i < rows * top_k; ++i) {
            inv_v[static_cast<size_t>(i)] = static_cast<uint32_t>((i * 7 + 1) % (rows * top_k));
            w_v[static_cast<size_t>(i)] = 0.08f + static_cast<float>(i % 9) * 0.01f;
        }
        Array inv(inv_v.data(), {rows * top_k}, mx::uint32);
        Array weights(w_v.data(), {rows, top_k}, mx::float32);
        mx::eval(inv, weights);

        const uint64_t h0 = prefill_moe::usage.weighted_sum_add_calls;
        Array got = prefill_moe::weighted_sum_add(down, inv, weights, shared);
        const uint64_t dh = prefill_moe::usage.weighted_sum_add_calls - h0;
        Array ref = stock_cpu(down, inv, weights, shared);
        const bool eq = memcmp_equal(got, ref);
        mx::set_default_device(prev_dev);
        if (dh != 0ULL || !eq) {
            std::cerr << "weighted_sum_add CPU negative test failed (dh=" << dh << ")\n";
            return 1;
        }
    }
    return 0;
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
        if (mode == "--native-mixed-rotated-five-bit") {
            mx::set_default_device(mx::Device::gpu);
            mx::set_cache_limit(0);
            return run_native_mixed_rotated_five_bit_routing();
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
        if (status != 0 || calls == 0) {
            return 1;
        }
        if (run_weighted_sum_add_tests() != 0) {
            return 1;
        }
        if (full && (run_dense_tile_routing() != 0 || run_native_mixed_routing() != 0)) {
            return 1;
        }
        if (run_measured_tile_routing() != 0 || run_gguf_tile_routing() != 0) {
            return 1;
        }
        return run_quant_matrix();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
