#pragma once

// Routed experts of the Flash-Next / Qwen4-35B-A3B sorted prefill MoE on the NAX shared-tile
// schedules (`vendor/omlx_moe/seg_nax.hpp`, the GLM route's kernels): gate/up with the plain
// SwiGLU epilogue (EPI 1: silu(gate) * up, every intermediate rounded like the stock ops)
// and the down projection on 64/96/128-row double-buffered or segmented tiles.
// The result equals the stock
// sorted `gather_qmm` gate/up, `silu(gate) * up` and sorted `gather_qmm` down bit for bit;
// a per-plan probe on synthetic experts checks that on the running device before first use
// and keeps the stock route when it fails.

#include "metal_kernel.hpp"
#include "glm_prefill_moe.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

namespace vf::flash_prefill_seg {
namespace gp = glm_prefill_moe;
using gp::Packed;
using gp::Plan;

struct Usage {
    uint64_t calls = 0;
    uint64_t routed_rows = 0;
    uint64_t probe_failures = 0;
    uint64_t gate_up_bm[3]{};  // tiles of 64, 96 and 128 rows
    uint64_t down_bm[3]{};
};

inline thread_local Usage usage;

inline bool requested() {
    const auto* setting = std::getenv("VESPERFORGE_FLASH_PREFILL_SEG");
    return (!setting || std::string_view(setting) == "1") && mx::default_device() == mx::Device::gpu &&
           mx::metal::is_nax_available();
}

inline void count(uint64_t (&bins)[3], const Plan& plan) {
    ++bins[plan.bm == 64 ? 0 : plan.bm == 96 ? 1 : 2];
}

inline Array gate_up(const Array& tokens, const Packed& gate, const Packed& up, const Array& row_map,
                     const gp::Tiles& tiles, int routes, mx::StreamOrDevice stream = {}, int group = 64) {
    static const auto project = vf::metal_kernel(
        "vf_flash_prefill_seg_gate_up",
        {"x", "w", "scales", "biases", "wu", "su", "bu", "tiles", "tile_count", "params",
         "lim", "rmap"},
        {"y"}, omlx_moe::seg::split_act_source, gp::seg_header());
    const auto& plan = tiles.plan;
    const int half_n = gate.weight.shape(1);
    const int n = half_n * 2;
    const int k = tokens.shape(-1);
    const auto [gx, gy, gz] = gp::seg_grid(tiles, n);
    return project(
        {tokens, gate.weight, gate.scales, gate.biases, up.weight, up.scales, up.biases,
         tiles.tiles, tiles.count, Array({n, k}), mx::reshape(Array(0.0f, tokens.dtype()), {1}, stream),
         row_map},
        {{routes, 1, half_n}}, {tokens.dtype()}, {gx, gy, gz}, {32, 2, plan.bm / 32},
        {{"T", tokens.dtype()}, {"GS", group}, {"BITS", 4}, {"SCHED", plan.sched},
         {"EPI", 1}, {"ALIGN_K", k % plan.bk == 0}, {"BM", plan.bm}, {"BK", plan.bk},
         {"GX", plan.gx}, {"PAD", plan.pad}},
        std::nullopt, false, stream)[0];
}

// Stock reference of the sorted gate/up activation (the unfused Flash route).
inline Array reference_gate_up(const Array& tokens, const Packed& gate, const Packed& up,
                               const Array& ids, const Array& row_map, mx::StreamOrDevice stream = {}, int group = 64) {
    auto sorted = mx::expand_dims(mx::take(tokens, row_map, 0, stream), 1, stream);
    auto qmm = [&](const Packed& packed) {
        return mx::gather_qmm(sorted, packed.weight, packed.scales, packed.biases, std::nullopt,
                              ids, true, group, 4, "affine", std::nullopt, true, stream);
    };
    const auto up_rows = qmm(up);
    const auto gate_rows = qmm(gate);
    return mx::multiply(mx::multiply(gate_rows, mx::sigmoid(gate_rows, stream), stream), up_rows, stream);
}

// The short K of Flash's down projection still amortizes a weight load across
// a full expert tile. Select an aligned K step for both supported geometries.
inline Plan down_plan_for(int routes, int experts, int inner, int hidden) {
    if (inner >= 512 && inner % 64 == 0 && hidden % 64 == 0 && routes >= 64 * experts) {
        const int bm = routes >= 112 * experts ? 128 : 96;
        return {0, bm, inner % 128 == 0 ? 128 : 64, gp::seg_gx, 0};
    }
    return gp::plan_for(routes, experts, inner, hidden);
}

inline gp::Tiles down_tiles_for(const Array& ids, int experts, const gp::Tiles& gate,
                                Plan plan, mx::StreamOrDevice stream = {}) {
    if (plan.bm == gate.plan.bm) {
        return {gate.tiles, gate.count, gate.max_tiles, plan};
    }
    return gp::scan_tiles(ids, experts, plan, stream);
}

// Bitwise probe of one (gate/up, down) plan pair at the model's (hidden, intermediate) on
// runs that cover an empty expert, runs longer than a 128-row tile, partial tiles and
// scrambled token rows.
inline bool probe(Plan gate_plan, Plan down_plan, int hidden, int inner, mx::Stream stream, int group = 64, int down_group = 64) {
    constexpr int token_rows = 211;
    constexpr std::array counts{70, 0, 5, 33, 64, 17, 140, 11, 129, 3};
    constexpr int experts = counts.size();
    auto pack = [&](int n, int k, uint32_t basis, int gs) {
        auto words = mx::arange(experts * n * (k / 8), mx::uint32, stream);
        words = mx::add(mx::multiply(words, Array(1664525u), stream), Array(basis), stream);
        auto groups = mx::arange(experts * n * (k / gs), mx::int32, stream);
        groups = mx::astype(mx::remainder(groups, Array(29), stream), mx::float32, stream);
        auto scale = mx::multiply(mx::add(groups, Array(1.0f), stream), Array(0.002f), stream);
        auto bias = mx::multiply(scale, Array(-7.25f), stream);
        return std::array{
            mx::reshape(words, {experts, n, k / 8}, stream),
            mx::reshape(mx::astype(scale, mx::bfloat16, stream), {experts, n, k / gs}, stream),
            mx::reshape(mx::astype(bias, mx::bfloat16, stream), {experts, n, k / gs}, stream)};
    };
    const auto gate = pack(inner, hidden, 33253u, group);
    const auto up = pack(inner, hidden, 1013904223u, group);
    const auto down = pack(hidden, inner, 2654435761u, down_group);
    auto sequence = mx::arange(token_rows * hidden, mx::float32, stream);
    auto x = mx::reshape(
        mx::astype(mx::multiply(mx::sin(mx::multiply(sequence, Array(0.0731f), stream), stream),
                                Array(2.5f), stream),
                   mx::bfloat16, stream),
        {token_rows, hidden}, stream);
    std::vector<uint32_t> route, rows;
    for (uint32_t expert = 0; expert < counts.size(); ++expert) {
        for (int n = 0; n < counts[expert]; ++n) {
            route.push_back(expert);
            rows.push_back((route.size() * 53 + 11) % token_rows);
        }
    }
    const mx::Shape shape{static_cast<int>(route.size())};
    const Array ids(route.data(), shape, mx::uint32);
    const Array row_map(rows.data(), shape, mx::uint32);
    const Packed g{gate[0], gate[1], gate[2]};
    const Packed u{up[0], up[1], up[2]};
    const Packed d{down[0], down[1], down[2]};
    const auto gate_tiles = gp::scan_tiles(ids, experts, gate_plan, stream);
    auto activated = gate_up(x, g, u, row_map, gate_tiles,
                             shape[0], stream, group);
    auto expected = reference_gate_up(x, g, u, ids, row_map, stream, group);
    auto projected = gp::seg_down(expected, d, down_tiles_for(ids, experts, gate_tiles, down_plan, stream), down_group, 4,
                                  stream);
    auto stock = mx::gather_qmm(expected, d.weight, d.scales, d.biases, std::nullopt, ids, true,
                                down_group, 4, "affine", std::nullopt, true, stream);
    auto same = [&](const Array& a, const Array& b) {
        return a.shape() == b.shape() &&
            mx::array_equal(mx::view(a, mx::uint16, stream), mx::view(b, mx::uint16, stream),
                            false, stream).item<bool>();
    };
    return same(activated, expected) && same(projected, stock);
}

inline bool qualified(Plan gate_plan, Plan down_plan, int hidden, int inner, int group = 64, int down_group = 64) {
    struct Verdict {
        Plan gate, down;
        int hidden, inner, group, down_group;
        bool passed;
    };
    static thread_local std::vector<Verdict> verdicts;
    for (const auto& v : verdicts) {
        if (v.gate == gate_plan && v.down == down_plan && v.hidden == hidden && v.inner == inner &&
            v.group == group && v.down_group == down_group) {
            return v.passed;
        }
    }
    bool passed = false;
    try {
        passed = probe(gate_plan, down_plan, hidden, inner, mx::new_stream(mx::default_device()), group, down_group);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "vesperforge: Flash prefill MoE seg probe failed: %s\n", error.what());
    }
    usage.probe_failures += !passed;
    verdicts.push_back({gate_plan, down_plan, hidden, inner, group, down_group, passed});
    return passed;
}

// Sorted down rows [routes, 1, hidden] of the routed experts, or nullopt for the stock route.
// `ids` are the sorted expert ids and `row_map` the token row of each sorted route.
inline std::optional<Array> routed(const Weights& weights, const std::string& prefix,
                                   const Array& tokens, const Array& ids, const Array& row_map) {
    if (!requested() || tokens.ndim() != 2 || tokens.dtype() != mx::bfloat16) {
        return std::nullopt;
    }
    const auto gate = prefix + ".gate_proj";
    const auto up = prefix + ".up_proj";
    const auto down = prefix + ".down_proj";
    const int group = weights.quant(gate).group_size;
    const int down_group = weights.quant(down).group_size;
    for (const auto* name : {&gate, &up, &down}) {
        if (!weights.has(*name + ".scales") || !weights.has(*name + ".biases")) {
            return std::nullopt;
        }
        const auto q = weights.quant(*name);
        if (q.bits != 4 || (q.group_size != 32 && q.group_size != 64) ||
            (name == &up && q.group_size != group)) {
            return std::nullopt;
        }
    }
    const Packed g{weights.get(gate + ".weight"), weights.get(gate + ".scales"),
                   weights.get(gate + ".biases")};
    const Packed u{weights.get(up + ".weight"), weights.get(up + ".scales"),
                   weights.get(up + ".biases")};
    const Packed d{weights.get(down + ".weight"), weights.get(down + ".scales"),
                   weights.get(down + ".biases")};
    if (g.weight.ndim() != 3 || d.weight.ndim() != 3) {
        return std::nullopt;
    }
    const int experts = g.weight.shape(0);
    const int inner = g.weight.shape(1);
    const int hidden = tokens.shape(1);
    const int routes = ids.shape(0);
    if (!flash_prefill_moe::supported_geometry(hidden, inner) || routes < 8 ||
        !gp::matches(g, experts, inner, hidden, tokens.dtype(), group) ||
        !gp::matches(u, experts, inner, hidden, tokens.dtype(), group) ||
        !gp::matches(d, experts, hidden, inner, tokens.dtype(), down_group)) {
        return std::nullopt;
    }
    const auto gate_plan = gp::plan_for(routes, experts, hidden, inner * 2);
    auto down_plan = down_plan_for(routes, experts, inner, hidden);
    if (!qualified(gate_plan, down_plan, hidden, inner, group, down_group)) {
        const auto fallback = gp::plan_for(routes, experts, inner, hidden);
        if (fallback == down_plan || !qualified(gate_plan, fallback, hidden, inner, group, down_group)) {
            return std::nullopt;
        }
        down_plan = fallback;
    }
    auto sorted_ids = mx::contiguous(ids.dtype() == mx::uint32 ? ids : mx::astype(ids, mx::uint32), false);
    auto mapped_rows = mx::contiguous(
        row_map.dtype() == mx::uint32 ? row_map : mx::astype(row_map, mx::uint32), false);
    const auto gate_tiles = gp::scan_tiles(sorted_ids, experts, gate_plan);
    auto activated = gate_up(mx::contiguous(tokens, false), g, u, mapped_rows, gate_tiles, routes, {}, group);
    const auto down_tiles = flash_prefill_seg::down_tiles_for(sorted_ids, experts, gate_tiles, down_plan);
    ++usage.calls;
    usage.routed_rows += routes;
    count(usage.gate_up_bm, gate_plan);
    count(usage.down_bm, down_plan);
    return gp::seg_down(activated, d, down_tiles, down_group, 4);
}

} // namespace vf::flash_prefill_seg
