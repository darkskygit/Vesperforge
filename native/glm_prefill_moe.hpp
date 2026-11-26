#pragma once

#include "flash_prefill_moe.hpp"

#include <mlx/compile.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

namespace vf::glm_prefill_moe {

inline constexpr int hidden = 4096;
inline constexpr int intermediate = 2048;
inline constexpr int active_experts = 8;
inline constexpr int tile_rows = 64;
inline constexpr float clamped_limit = 10.0f;

struct Packed {
    const Array& weight;
    const Array& scales;
    const Array& biases;
};

struct Usage {
    uint64_t probe_passed = 0;
    uint64_t gate_up_calls = 0;
    uint64_t lhs_indices_calls = 0;
    uint64_t compiled_act_calls = 0;
    uint64_t weighted_sum_calls = 0;
    uint64_t routed_rows = 0;
};

inline thread_local Usage usage;

inline bool env_flag(const char* name, bool default_value) {
    const auto* setting = std::getenv(name);
    if (!setting) {
        return default_value;
    }
    const std::string_view value(setting);
    if (value == "1") {
        return true;
    }
    if (value == "0") {
        return false;
    }
    return default_value;
}

inline bool lhs_indices_enabled() {
    return env_flag("VESPERFORGE_GLM_MOE_LHS_INDICES", true);
}

inline bool gate_up_requested() {
    return env_flag("VESPERFORGE_GLM_PREFILL_GATE_UP", true) &&
           mx::default_device() == mx::Device::gpu && mx::metal::is_nax_available();
}

inline bool compiled_act_enabled() {
    return env_flag("VESPERFORGE_GLM_COMPILED_MOE_ACT", true);
}

inline bool weighted_sum_enabled() {
    return env_flag("VESPERFORGE_GLM_MOE_WEIGHTED_SUM", true) &&
           mx::default_device() == mx::Device::gpu;
}

inline bool matches(const Packed& packed, int experts, int n, int k, mx::Dtype dtype) {
    if (experts <= 0 || n <= 0 || n % 32 != 0 || k <= 0 || k % 64 != 0) {
        return false;
    }
    if (dtype != mx::bfloat16 && dtype != mx::float16) {
        return false;
    }
    const mx::Shape affine_shape{experts, n, k / 64};
    return packed.weight.dtype() == mx::uint32 &&
           packed.weight.shape() == mx::Shape{experts, n, k / 8} &&
           packed.scales.dtype() == dtype && packed.scales.shape() == affine_shape &&
           packed.biases.dtype() == dtype && packed.biases.shape() == affine_shape;
}

inline Array clamped_swiglu(const Array& gate, const Array& up,
                            float limit = clamped_limit, mx::StreamOrDevice stream = {}) {
    auto g = mx::minimum(gate, Array(limit, gate.dtype()), stream);
    auto u = mx::clip(up, Array(-limit, up.dtype()), Array(limit, up.dtype()), stream);
    return mx::multiply(mx::multiply(g, mx::sigmoid(g, stream), stream), u, stream);
}

inline Array clamped_swiglu_compiled(const Array& gate, const Array& up) {
    static const auto fn = mx::compile([](const std::vector<Array>& inputs) -> std::vector<Array> {
        return {clamped_swiglu(inputs[0], inputs[1])};
    });
    return fn({gate, up})[0];
}

inline std::pair<Array, Array> invert_order_and_row_map(const Array& order, int top_k,
                                                        mx::StreamOrDevice stream = {}) {
    const int routes = order.shape(0);
    if (mx::default_device() != mx::Device::gpu || routes <= 0 || top_k <= 0) {
        return {
            mx::floor_divide(order, Array(top_k, mx::uint32), stream),
            mx::argsort(order, stream),
        };
    }
    static const auto kernel = mx::fast::metal_kernel(
        "vf_glm_prefill_moe_route_maps", {"order"}, {"row_map", "inv"},
        R"metal(
        const uint i = thread_position_in_grid.x;
        if (i < uint(N)) {
            const uint o = order[i];
            row_map[i] = o / uint(K);
            inv[o] = i;
        }
        )metal");
    auto sorted_order = mx::contiguous(
        order.dtype() == mx::uint32 ? order : mx::astype(order, mx::uint32, stream),
        false, stream);
    const int tg = std::min(routes, 256);
    const int grid_x = ((routes + tg - 1) / tg) * tg;
    auto out = kernel(
        {sorted_order}, {{routes}, {routes}}, {mx::uint32, mx::uint32},
        {grid_x, 1, 1}, {tg, 1, 1}, {{"N", routes}, {"K", top_k}},
        std::nullopt, false, stream);
    return {std::move(out[0]), std::move(out[1])};
}

inline Array mapped_gate_up(const Array& tokens, const Packed& gate, const Packed& up,
                            const Array& ids, const Array& row_map,
                            float limit = clamped_limit, mx::StreamOrDevice stream = {}) {
    static const auto scan = mx::fast::metal_kernel(
        "vf_glm_prefill_moe_tiles", {"idx", "params"}, {"tiles", "tile_count"},
        omlx_moe::scan_source, omlx_moe::scan_header);
    static const auto project = mx::fast::metal_kernel(
        "vf_glm_prefill_moe_gate_up",
        {"x", "gate", "gate_scales", "gate_biases", "up", "up_scales", "up_biases",
         "tiles", "tile_count", "params", "row_map", "lim"},
        {"y"},
        omlx_moe::clamped_gate_up_source, flash_prefill_moe::metal_header());

    auto x = mx::contiguous(tokens, false, stream);
    auto sorted_ids = mx::contiguous(
        ids.dtype() == mx::uint32 ? ids : mx::astype(ids, mx::uint32, stream),
        false, stream);
    auto mapped_rows = mx::contiguous(
        row_map.dtype() == mx::uint32 ? row_map : mx::astype(row_map, mx::uint32, stream),
        false, stream);
    const int routes = sorted_ids.shape(0);
    const int experts = gate.weight.shape(0);
    const int n = gate.weight.shape(1);
    const int k = x.shape(-1);
    const int max_tiles = (routes + tile_rows - 1) / tile_rows + std::min(experts, routes);
    auto tiles = scan(
        {sorted_ids, Array({routes, experts, max_tiles})},
        {{max_tiles * 4}, {1}}, {mx::uint32, mx::uint32}, {1024, 1, 1}, {1024, 1, 1},
        {{"BM", tile_rows}, {"MAXE", experts}}, std::nullopt, false, stream);

    return project(
        {x, gate.weight, gate.scales, gate.biases, up.weight, up.scales, up.biases,
         tiles[0], tiles[1], Array({n * 2, k}), mapped_rows, mx::reshape(Array(limit, x.dtype()), {1}, stream)},
        {{routes, 1, n}}, {x.dtype()},
        {n * 2 / 64 * 32, max_tiles * 2, 2}, {32, 2, 2},
        {{"T", x.dtype()}}, std::nullopt, false, stream)[0];
}

inline Array weighted_sum(const Array& down, const Array& inverse, const Array& weights,
                          mx::StreamOrDevice stream = {}) {
    static const auto kernel = mx::fast::metal_kernel(
        "vf_glm_prefill_moe_weighted_sum", {"down", "inv", "weights"}, {"out"},
        R"metal(
        const uint vec_col = thread_position_in_grid.x;
        const uint token = thread_position_in_grid.y;
        const uint lid = thread_position_in_threadgroup.x;
        const uint tpg = threads_per_threadgroup.x;
        const uint col = vec_col * 8;
        threadgroup uint s_idx[K];
        threadgroup float s_w[K];
        for (uint k = lid; k < uint(K); k += tpg) {
            const size_t base = size_t(token) * uint(K) + k;
            s_idx[k] = inv[base];
            s_w[k] = weights[base];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (col < uint(H)) {
            #pragma clang fp contract(off)
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (int k = 0; k < K; ++k) {
                const vec<T, 8> v = *(const device vec<T, 8>*)(
                    down + size_t(s_idx[k]) * uint(H) + col);
                const float w = s_w[k];
                for (int j = 0; j < 8; ++j) {
                    const float prod = float(v[j]) * w + 0.0f;
                    acc[j] = prod + acc[j];
                }
            }
            vec<T, 8> res;
            for (int j = 0; j < 8; ++j) {
                res[j] = static_cast<T>(acc[j]);
            }
            *(device vec<T, 8>*)(out + size_t(token) * uint(H) + col) = res;
        }
        )metal");
    const int rows = weights.shape(0);
    const int top_k = weights.shape(1);
    const int width = down.shape(-1);
    auto d = mx::contiguous(down, false, stream);
    auto inv = mx::contiguous(
        inverse.dtype() == mx::uint32 ? inverse : mx::astype(inverse, mx::uint32, stream),
        false, stream);
    auto w = mx::contiguous(
        weights.dtype() == mx::float32 ? weights : mx::astype(weights, mx::float32, stream),
        false, stream);
    const int vec_cols = width / 8;
    const int tg = std::min(vec_cols, 128);
    const int grid_x = ((vec_cols + tg - 1) / tg) * tg;
    return kernel(
        {d, inv, w}, {{rows, width}}, {d.dtype()},
        {grid_x, rows, 1}, {tg, 1, 1}, {{"T", d.dtype()}, {"H", width}, {"K", top_k}},
        std::nullopt, false, stream)[0];
}

inline Array reference_gate_up(const Array& tokens, const Packed& gate, const Packed& up,
                               const Array& ids, const Array& row_map,
                               float limit = clamped_limit, mx::StreamOrDevice stream = {}) {
    auto sorted = mx::expand_dims(mx::take(tokens, row_map, 0, stream), 1, stream);
    auto qmm = [&](const Packed& packed) {
        return mx::gather_qmm(sorted, packed.weight, packed.scales, packed.biases, std::nullopt,
                              ids, true, 64, 4, "affine", std::nullopt, true, stream);
    };
    return clamped_swiglu(qmm(gate), qmm(up), limit, stream);
}

inline bool exact_probe(mx::Stream stream) {
    constexpr int experts = 8;
    constexpr int token_rows = 97;
    constexpr int probe_k = 256;
    constexpr int probe_n = 128;
    auto pack = [&](uint32_t basis) {
        auto words = mx::arange(experts * probe_n * (probe_k / 8), mx::uint32, stream);
        words = mx::multiply(words, Array(1664525u), stream);
        words = mx::add(words, Array(basis), stream);
        auto groups = mx::arange(experts * probe_n * (probe_k / 64), mx::int32, stream);
        groups = mx::astype(mx::remainder(groups, Array(31), stream), mx::float32, stream);
        auto scale = mx::multiply(mx::add(groups, Array(1.0f), stream), Array(0.008f), stream);
        auto bias = mx::multiply(scale, Array(-7.5f), stream);
        return std::array{
            mx::reshape(words, {experts, probe_n, probe_k / 8}, stream),
            mx::reshape(mx::astype(scale, mx::bfloat16, stream),
                        {experts, probe_n, probe_k / 64}, stream),
            mx::reshape(mx::astype(bias, mx::bfloat16, stream),
                        {experts, probe_n, probe_k / 64}, stream)
        };
    };
    const auto gate = pack(33253u);
    const auto up = pack(1013904223u);
    auto sequence = mx::arange(token_rows * probe_k, mx::float32, stream);
    auto x = mx::astype(
        mx::multiply(mx::sin(mx::multiply(sequence, Array(0.103f), stream), stream),
                     Array(2.5f), stream),
        mx::bfloat16, stream);
    x = mx::reshape(x, {token_rows, probe_k}, stream);

    // Cover an empty expert, a split tile and repeated, non-contiguous token routes.
    constexpr std::array counts{0, 65, 31, 67, 1, 13, 120, 4};
    std::vector<uint32_t> route;
    std::vector<uint32_t> rows;
    for (uint32_t expert = 0; expert < counts.size(); ++expert) {
        for (int n = 0; n < counts[expert]; ++n) {
            route.push_back(expert);
            rows.push_back((route.size() * 37 + 9) % token_rows);
        }
    }
    const mx::Shape shape{static_cast<int>(route.size())};
    const Array ids(route.data(), shape, mx::uint32);
    const Array row_map(rows.data(), shape, mx::uint32);
    const Packed packed_gate{gate[0], gate[1], gate[2]};
    const Packed packed_up{up[0], up[1], up[2]};
    auto actual = mapped_gate_up(x, packed_gate, packed_up, ids, row_map, clamped_limit, stream);
    auto expected = reference_gate_up(x, packed_gate, packed_up, ids, row_map, clamped_limit, stream);
    auto equal = mx::equal(mx::view(actual, mx::uint16, stream),
                           mx::view(expected, mx::uint16, stream), stream);
    if (!mx::all(equal, false, stream).item<bool>()) {
        return false;
    }

    // Verify route inverse map and fused weighted sum against stock MLX reduction.
    std::vector<uint32_t> raw_ids(token_rows * active_experts);
    std::vector<float> raw_weights(token_rows * active_experts);
    for (int t = 0; t < token_rows; ++t) {
        for (int s = 0; s < active_experts; ++s) {
            const int idx = t * active_experts + s;
            raw_ids[idx] = static_cast<uint32_t>((t * 5 + s * 3) % experts);
            raw_weights[idx] = static_cast<float>((s + 1) * ((t % 7) + 1)) / 36.0f;
        }
    }
    const Array pick_ids(raw_ids.data(), {token_rows * active_experts}, mx::uint32);
    const Array weights(raw_weights.data(), {token_rows, active_experts}, mx::float32);
    auto order = mx::argsort(pick_ids, stream);
    auto [rmap, inv] = invert_order_and_row_map(order, active_experts, stream);
    auto ref_rmap = mx::floor_divide(order, Array(active_experts, mx::uint32), stream);
    auto ref_inv = mx::argsort(order, stream);
    if (!mx::all(mx::equal(rmap, ref_rmap, stream), false, stream).item<bool>() ||
        !mx::all(mx::equal(inv, ref_inv, stream), false, stream).item<bool>()) {
        return false;
    }
    auto down_seq = mx::arange(token_rows * active_experts * probe_k, mx::float32, stream);
    auto down = mx::reshape(
        mx::astype(mx::sin(mx::multiply(down_seq, Array(0.071f), stream), stream),
                   mx::bfloat16, stream),
        {token_rows * active_experts, 1, probe_k});
    auto ws_actual = weighted_sum(down, inv, weights, stream);
    auto unsorted = mx::reshape(mx::take(down, ref_inv, 0, stream),
                                {token_rows, active_experts, probe_k});
    auto ws_ref = mx::astype(
        mx::sum(mx::multiply(mx::astype(unsorted, mx::float32, stream),
                             mx::expand_dims(weights, -1, stream), stream),
                1, false, stream),
        mx::bfloat16, stream);
    return mx::allclose(mx::astype(ws_actual, mx::float32, stream),
                        mx::astype(ws_ref, mx::float32, stream),
                        1e-2, 1e-2, false, stream).item<bool>();
}

inline bool available() {
    if (!gate_up_requested()) {
        return false;
    }
    static const bool passed = [] {
        try {
            return exact_probe(mx::new_stream(mx::default_device()));
        } catch (const std::exception&) {
            return false;
        }
    }();
    usage.probe_passed = passed;
    return passed;
}

inline std::optional<Array> activate(const Weights& weights, const std::string& prefix,
                                     const Array& tokens, const Array& ids, const Array& row_map) {
    if (tokens.ndim() != 2 || tokens.shape(0) <= 0) {
        return std::nullopt;
    }
    const auto gate = prefix + "gate_proj";
    const auto up = prefix + "up_proj";
    const auto gate_quant = weights.quant(gate);
    const auto up_quant = weights.quant(up);
    if (gate_quant.bits != 4 || gate_quant.group_size != 64 || up_quant.bits != 4 ||
        up_quant.group_size != 64 || !weights.has(gate + ".scales") || !weights.has(up + ".scales")) {
        return std::nullopt;
    }
    const Packed g{weights.get(gate + ".weight"), weights.get(gate + ".scales"),
                   weights.get(gate + ".biases")};
    const Packed u{weights.get(up + ".weight"), weights.get(up + ".scales"),
                   weights.get(up + ".biases")};
    const int experts = g.weight.shape(0);
    const int n = g.weight.shape(1);
    const int k = tokens.shape(1);
    if (u.weight.shape(0) != experts || u.weight.shape(1) != n ||
        static_cast<uint64_t>(tokens.shape(0)) * k >= (uint64_t{1} << 32) ||
        !matches(g, experts, n, k, tokens.dtype()) || !matches(u, experts, n, k, tokens.dtype())) {
        return std::nullopt;
    }
    auto result = mapped_gate_up(tokens, g, u, ids, row_map);
    ++usage.gate_up_calls;
    usage.routed_rows += ids.shape(0);
    return result;
}

}  // namespace vf::glm_prefill_moe
