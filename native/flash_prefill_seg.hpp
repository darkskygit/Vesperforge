#pragma once

// Routed experts of the Flash-Next / Qwen4-35B-A3B sorted prefill MoE on the NAX shared-tile
// schedules (`vendor/omlx_moe/seg_nax.hpp`, the GLM route's kernels): gate/up with the plain
// SwiGLU epilogue (EPI 1: silu(gate) * up, every intermediate rounded like the stock ops)
// and the down projection on 64/96/128-row double-buffered or segmented tiles.
// The result equals the stock
// sorted `gather_qmm` gate/up, `silu(gate) * up` and sorted `gather_qmm` down bit for bit;
// a probe on synthetic experts checks each reachable plan pair on the running device at load,
// and a request only takes a pair that passed, so it never probes or compiles a kernel.

#include "stream_sync.hpp"
#include "device_verdicts.hpp"
#include "metal_kernel.hpp"
#include "glm_prefill_moe.hpp"
#include "oqh_fwht.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <set>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace vf::flash_prefill_seg {
namespace gp = glm_prefill_moe;
using gp::Packed;
using gp::Plan;

struct Usage {
    uint64_t calls = 0;
    uint64_t probes = 0;  // probes run on this thread (load only)
};

inline thread_local Usage usage;

inline bool requested() {
    const auto* setting = std::getenv("VESPERFORGE_FLASH_PREFILL_SEG");
    return (!setting || std::string_view(setting) == "1") && mx::default_device() == mx::Device::gpu &&
           mx::metal::is_nax_available();
}

inline Array gate_up(const Array& tokens, const Packed& gate, const Packed& up, const Array& row_map,
                     const gp::Tiles& tiles, int routes, mx::StreamOrDevice stream = {}, int group = 64,
                     int bits = 4) {
    static const auto project = vf::metal_kernel(
        "vf_flash_prefill_seg_gate_up",
        {"x", "w", "scales", "biases", "wu", "su", "bu", "tiles", "tile_count", "params",
         "lim", "rmap"},
        {"y"}, omlx_moe::seg::split_act_source(), gp::seg_header());
    const auto& plan = tiles.plan;
    const int half_n = gate.weight.shape(1);
    const int n = half_n * 2;
    const int k = tokens.shape(-1);
    const auto [gx, gy, gz] = gp::seg_grid(tiles, n);
    return project(
        {tokens, gate.weight, gate.scales, gate.biases, up.weight, up.scales, up.biases,
         tiles.tiles, tiles.count, Array({n, k}), mx::reshape(Array(0.0f, tokens.dtype()), {1}, stream),
         row_map},
        {{routes, 1, half_n}}, {tokens.dtype()}, {gx, gy, gz}, {32, 2, gp::seg_wm(plan.bm, plan.sched)},
        {{"T", tokens.dtype()}, {"GS", group}, {"BITS", bits}, {"SCHED", plan.sched},
         {"EPI", 1}, {"ALIGN_K", k % plan.bk == 0}, {"BM", plan.bm}, {"BK", plan.bk},
         {"GX", plan.gx}, {"PAD", plan.pad}},
        std::nullopt, false, stream)[0];
}

// Stock reference of the sorted gate/up activation (the unfused Flash route).
inline Array reference_gate_up(const Array& tokens, const Packed& gate, const Packed& up,
                               const Array& ids, const Array& row_map, mx::StreamOrDevice stream = {},
                               int group = 64, int bits = 4) {
    auto sorted = mx::expand_dims(mx::take(tokens, row_map, 0, stream), 1, stream);
    auto qmm = [&](const Packed& packed) {
        return mx::gather_qmm(sorted, packed.weight, packed.scales, packed.biases, std::nullopt,
                              ids, true, group, bits, "affine", std::nullopt, true, stream);
    };
    const auto up_rows = qmm(up);
    const auto gate_rows = qmm(gate);
    return mx::multiply(mx::multiply(gate_rows, mx::sigmoid(gate_rows, stream), stream), up_rows, stream);
}

// The short K of Flash's down projection still amortizes a weight load across
// a full expert tile. Select an aligned K step for both supported geometries. The tile
// height switches to 128 rows where the gate/up plan does (96 routes per expert), so both
// projections share one route table at every row count.
inline Plan down_plan_for(int routes, int experts, int inner, int hidden) {
    if (inner >= 512 && inner % 64 == 0 && hidden % 64 == 0 && routes >= 64 * experts) {
        const int bm = routes >= 96 * experts ? 128 : 96;
        return gp::cap_tile_rows({0, bm, inner % 128 == 0 ? 128 : 64, gp::seg_gx, 0},
                                 gp::gpu_cores());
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
inline bool probe(Plan gate_plan, Plan down_plan, int hidden, int inner, mx::Stream stream,
                  int group = 64, int down_group = 64, int gu_bits = 4, int down_bits = 4) {
    constexpr int token_rows = 211;
    constexpr std::array counts{70, 0, 5, 33, 64, 17, 140, 11, 129, 3};
    constexpr int experts = counts.size();
    auto pack = [&](int n, int k, uint32_t basis, int gs, int bits) {
        const int packed_k = k * bits / 32;
        auto words = mx::arange(experts * n * packed_k, mx::uint32, stream);
        words = mx::add(mx::multiply(words, Array(1664525u), stream), Array(basis), stream);
        auto groups = mx::arange(experts * n * (k / gs), mx::int32, stream);
        groups = mx::astype(mx::remainder(groups, Array(29), stream), mx::float32, stream);
        auto scale = mx::multiply(mx::add(groups, Array(1.0f), stream), Array(0.002f), stream);
        auto bias = mx::multiply(scale, Array(-7.25f), stream);
        return std::array{
            mx::reshape(words, {experts, n, packed_k}, stream),
            mx::reshape(mx::astype(scale, mx::bfloat16, stream), {experts, n, k / gs}, stream),
            mx::reshape(mx::astype(bias, mx::bfloat16, stream), {experts, n, k / gs}, stream)};
    };
    const auto gate = pack(inner, hidden, 33253u, group, gu_bits);
    const auto up = pack(inner, hidden, 1013904223u, group, gu_bits);
    const auto down = pack(hidden, inner, 2654435761u, down_group, down_bits);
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
                             shape[0], stream, group, gu_bits);
    auto expected = reference_gate_up(x, g, u, ids, row_map, stream, group, gu_bits);
    auto projected = gp::seg_down(expected, d, down_tiles_for(ids, experts, gate_tiles, down_plan, stream),
                                  down_group, down_bits, stream);
    auto stock = mx::gather_qmm(expected, d.weight, d.scales, d.biases, std::nullopt, ids, true,
                                down_group, down_bits, "affine", std::nullopt, true, stream);
    auto same = [&](const Array& a, const Array& b) {
        return a.shape() == b.shape() &&
            mx::array_equal(mx::view(a, mx::uint16, stream), mx::view(b, mx::uint16, stream),
                            false, stream).item<bool>();
    };
    return same(activated, expected) && same(projected, stock);
}

// Everything a probe verdict depends on: the device, both plans, the geometry, and the
// quantization of gate/up and down. Down-input rotation runs in a separate oqh::fwht kernel
// qualified at load by check_oqh, so rotated and unrotated layers share one seg verdict.
struct Pair {
    Plan gate, down;
    int hidden, inner, group, down_group, gu_bits, down_bits;
    auto key(mx::Device device = mx::default_device()) const {
        return std::tuple{device, gate.sched, gate.bm, gate.bk, gate.gx, gate.pad, down.sched, down.bm,
                          down.bk, down.gx, down.pad, hidden, inner, group, down_group, gu_bits, down_bits};
    }
};

inline DeviceVerdicts<decltype(std::declval<Pair>().key()), bool>& verdicts() {
    static DeviceVerdicts<decltype(std::declval<Pair>().key()), bool> table;
    return table;
}

// Probe a plan pair once per process. Only the load calls this.
inline bool qualify(const Pair& pair) {
    return verdicts().get(pair.key(), [&] {
        bool passed = false;
        ++usage.probes;
        try {
            passed = probe(pair.gate, pair.down, pair.hidden, pair.inner, vf::new_stream(mx::default_device()),
                           pair.group, pair.down_group, pair.gu_bits, pair.down_bits);
        } catch (const std::exception& error) {
            std::fprintf(stderr, "vesperforge: Flash prefill MoE seg probe failed: %s\n", error.what());
        }
        return passed;
    });
}

struct TilesForPair {
    Plan gate, down;
};

// Keep the power-of-two mixed plans and select the shared 64-row tile between them.
inline std::optional<TilesForPair> measured_tiles(int rows, int routes, int experts, const Pair& pair) {
    if (rows < 128 || rows > 8192 || !gp::dense_enough(routes, experts) || gp::gpu_cores() != 20) {
        return std::nullopt;
    }
    const bool qwen = pair.hidden == 2048 && pair.inner == 512 && experts == 256 && routes == rows * 8;
    const bool flash = pair.hidden == 2560 && pair.inner == 640 && experts == 512 && routes == rows * 10;
    if (!qwen && !flash) {
        return std::nullopt;
    }
    constexpr auto ss = TilesForPair{gp::sb64, gp::sb64};
    constexpr auto dd = TilesForPair{gp::db32, gp::db32};
    constexpr auto sd = TilesForPair{gp::sb64, gp::db32};
    const int bits = pair.gu_bits;
    const int down_bits = pair.down_bits;
    if (bits == 5 && down_bits == 6 && rows <= (qwen ? 1024 : 1536) && pair.group == pair.down_group &&
        (pair.group == 32 || pair.group == 64 || pair.group == 128)) {
        return ss;
    }
    const bool measured_rows = std::has_single_bit(static_cast<unsigned>(rows));
    const bool low_mixed = (bits == 2 && (down_bits == 3 || down_bits == 4)) ||
                           (bits == 3 && (down_bits == 4 || down_bits == 6));
    if (pair.group == 32 && pair.down_group == 32) {
        if (low_mixed) {
            return ss;
        }
        if (bits == 4 && down_bits == 6 && rows <= (qwen ? 1024 : 2048)) {
            return ss;
        }
        if (bits == down_bits) {
            if (bits == 2 || bits == 3) {
                return ss;
            }
            if (qwen && rows <= 1024) {
                if ((bits == 4 || bits == 6) && (measured_rows || rows >= 768)) {
                    return ss;
                }
                if (bits == 5 && (measured_rows || rows <= 768)) {
                    return ss;
                }
                if (bits == 8 && rows >= 512 && (measured_rows || rows >= 768)) {
                    return ss;
                }
            }
            if (flash && ((bits == 4 && rows <= 1792) ||
                          (bits == 5 && rows <= 1536) ||
                          ((bits == 6 || (bits == 8 && rows >= 768)) && rows <= 2048))) {
                return ss;
            }
        }
        return std::nullopt;
    }
    if (pair.group == 128 && pair.down_group == 128) {
        const bool measured_46 = qwen ? rows <= 1024 : rows <= 511 || (rows >= 1025 && rows <= 2048);
        if (bits == 4 && down_bits == 6 && measured_46) {
            return ss;
        }
        if (low_mixed) {
            return ss;
        }
        if (bits == down_bits) {
            const int mid_limit = qwen ? 1536 : 1792;
            if (bits == 2 || bits == 3 || ((bits == 4 || bits == 5) && rows <= mid_limit) ||
                ((bits == 6 || bits == 8) && rows <= (qwen ? 1536 : 2048))) {
                return ss;
            }
        }
    }
    if (pair.group != 64 || pair.down_group != 64) {
        return std::nullopt;
    }
    if (bits != down_bits) {
        if (bits == 2 && down_bits == 3) {
            return ss;
        }
        if (down_bits == 6 && (bits == 3 || (bits == 4 && rows <= (qwen ? 1408 : 2048)))) {
            return ss;
        }
        if ((bits != 2 && bits != 3) || down_bits != 4) {
            return std::nullopt;
        }
        if (!measured_rows) {
            return ss;
        }
        // The two tile heights can differ for mixed precision. Equal heights share
        // a single route scan, including all of the original density table entries.
        using MixedRow = std::array<std::optional<TilesForPair>, 7>;
        constexpr auto none = std::nullopt;
        constexpr std::array mixed_qwen{
            MixedRow{ss, dd, dd, sd, ss, ss, ss},
            MixedRow{ss, ss, ss, ss, ss, ss, ss},
        };
        constexpr std::array mixed_flash{
            MixedRow{none, sd, sd, sd, ss, ss, ss},
            MixedRow{none, ss, ss, ss, ss, dd, ss},
        };
        const auto column = std::countr_zero(static_cast<unsigned>(rows)) - 7;
        return (qwen ? mixed_qwen : mixed_flash)[bits - 2][column];
    }
    const bool wide_five = qwen ? rows <= 1024 && (rows <= 256 || rows >= 384) : rows <= 2048;
    const bool wide_six = rows <= (qwen ? 1024 : 1536);
    if ((bits == 5 && wide_five) || (bits == 6 && wide_six)) {
        return ss;
    }
    if (rows > 4096 && (bits == 2 || bits == 3)) {
        return ss;
    }
    if (rows > 4096 || (bits != 2 && bits != 3 && bits != 4 && bits != 8)) {
        return std::nullopt;
    }
    using Row = std::array<std::optional<Plan>, 6>;
    constexpr auto none = std::nullopt;
    constexpr auto sb = gp::sb64;
    constexpr auto db = gp::db32;
    constexpr std::array qwen_tiles{
        Row{db,   db,   sb, sb,   db,   sb},
        Row{db,   sb,   sb, sb,   sb,   db},
        Row{none, none, db, sb,   none, none},
        Row{db,   sb,   sb, none, none, none},
    };
    constexpr std::array flash_tiles{
        Row{sb,   sb,   db, sb,   sb,   db},
        Row{sb,   sb,   sb, db,   sb,   sb},
        Row{none, none, sb, db,   none, none},
        Row{none, sb,   sb, none, none, none},
    };
    constexpr std::array qwen_density{8, 16, 32, 64, 128};
    constexpr std::array flash_density{5, 10, 20, 40, 80};
    const auto& thresholds = qwen ? qwen_density : flash_density;
    const int density = routes / experts;
    // A 64-row tile avoids the extra route-table entries of db32 in these Q4 bands.
    if (bits == 4 && (qwen ? density >= 24 && density < 32 : density >= 30 && density < 40)) {
        return ss;
    }
    if (qwen && ((bits == 2 && density >= 12 && density < 16) ||
                 (bits == 8 && density >= 6 && density < 8))) {
        return ss;
    }
    const auto bucket = std::upper_bound(thresholds.begin(), thresholds.end(), density) - thresholds.begin();
    const auto tile = (qwen ? qwen_tiles : flash_tiles)[bits == 8 ? 3 : bits - 2][bucket];
    if (tile) {
        return TilesForPair{*tile, *tile};
    }
    return std::nullopt;
}

inline bool needs_measured_tiles(const Pair& pair) {
    return pair.gu_bits < 4 || pair.down_bits < 4;
}

// Prefer the measured pair if its probe passed. Never probe on the request path.
inline std::optional<Pair> passed(int routes, int experts, Pair pair, int rows = 0) {
    if (const auto tile = measured_tiles(rows, routes, experts, pair)) {
        pair.gate = tile->gate;
        pair.down = tile->down;
        if (verdicts().find(pair.key()).value_or(false)) {
            return pair;
        }
    }
    if (needs_measured_tiles(pair)) {
        return std::nullopt;
    }
    pair.gate = gp::plan_for(routes, experts, pair.hidden, pair.inner * 2);
    pair.down = down_plan_for(routes, experts, pair.inner, pair.hidden);
    if (verdicts().find(pair.key()).value_or(false)) {
        return pair;
    }
    pair.down = gp::plan_for(routes, experts, pair.inner, pair.hidden);
    if (verdicts().find(pair.key()).value_or(false)) {
        return pair;
    }
    return std::nullopt;
}

// Below four sorted routes per expert MLX selects gather_qmv, which rounds differently.
inline constexpr bool supports_rows(int rows, int64_t routes, int experts) {
    return rows >= 128 && experts > 0 && routes >= int64_t{4} * experts;
}

// Probe the measured and generic pairs for eligible chunks up to 8,192 rows.
// A set deduplicates pairs shared across row counts, including the stock down fallback.
inline void prewarm(int experts, int top_k, Pair pair) {
    constexpr int max_rows = 8192;
    std::set<decltype(pair.key())> tried;
    for (int rows = 128; rows <= max_rows; ++rows) {
        const int routes = rows * top_k;
        if (!supports_rows(rows, routes, experts)) {
            continue;
        }
        if (const auto tile = measured_tiles(rows, routes, experts, pair)) {
            pair.gate = tile->gate;
            pair.down = tile->down;
            if (tried.insert(pair.key()).second) {
                (void)qualify(pair);
            }
        }
        if (needs_measured_tiles(pair)) {
            continue;
        }
        pair.gate = gp::plan_for(routes, experts, pair.hidden, pair.inner * 2);
        pair.down = down_plan_for(routes, experts, pair.inner, pair.hidden);
        if (!tried.insert(pair.key()).second) {
            continue;
        }
        if (!qualify(pair)) {
            pair.down = gp::plan_for(routes, experts, pair.inner, pair.hidden);
            if (tried.insert(pair.key()).second) {
                (void)qualify(pair);
            }
        }
    }
}

// The packed banks of a routed expert prefix, or nullopt when the seg route does not apply.
struct Banks {
    Packed gate, up, down;
    Pair pair;
    int experts;
};

inline std::optional<Banks> banks(const Weights& weights, const std::string& prefix, int hidden) {
    const auto gate = prefix + ".gate_proj";
    const auto up = prefix + ".up_proj";
    const auto down = prefix + ".down_proj";
    for (const auto* name : {&gate, &up, &down}) {
        if (!weights.has(*name + ".weight") || !weights.has(*name + ".scales") ||
            !weights.has(*name + ".biases")) {
            return std::nullopt;
        }
    }
    const auto gq = weights.quant(gate);
    const auto uq = weights.quant(up);
    const auto dq = weights.quant(down);
    const auto valid_group = [](int g) { return g == 32 || g == 64 || g == 128; };
    if (!gp::valid_bits(gq.bits) || uq.bits != gq.bits || uq.group_size != gq.group_size ||
        !valid_group(gq.group_size) || !gp::valid_bits(dq.bits) || !valid_group(dq.group_size)) {
        return std::nullopt;
    }
    Banks out{{weights.get(gate + ".weight"), weights.get(gate + ".scales"), weights.get(gate + ".biases")},
              {weights.get(up + ".weight"), weights.get(up + ".scales"), weights.get(up + ".biases")},
              {weights.get(down + ".weight"), weights.get(down + ".scales"), weights.get(down + ".biases")},
              {}, 0};
    if (out.gate.weight.ndim() != 3 || out.down.weight.ndim() != 3) {
        return std::nullopt;
    }
    out.experts = out.gate.weight.shape(0);
    const int inner = out.gate.weight.shape(1);
    if (!flash_prefill_moe::supported_geometry(hidden, inner) ||
        !gp::matches(out.gate, out.experts, inner, hidden, mx::bfloat16, gq.group_size, gq.bits) ||
        !gp::matches(out.up, out.experts, inner, hidden, mx::bfloat16, gq.group_size, gq.bits) ||
        !gp::matches(out.down, out.experts, hidden, inner, mx::bfloat16, dq.group_size, dq.bits)) {
        return std::nullopt;
    }
    out.pair = {{}, {}, hidden, inner, gq.group_size, dq.group_size, gq.bits, dq.bits};
    return out;
}

// Probe the plan pairs of one routed expert bank at load.
inline void prewarm(const Weights& weights, const std::string& prefix, int hidden, int top_k) {
    if (!requested()) {
        return;
    }
    if (const auto found = banks(weights, prefix, hidden)) {
        prewarm(found->experts, top_k, found->pair);
    }
}

// Sorted down rows [routes, 1, hidden] of the routed experts, or nullopt for the stock route.
// `ids` are the sorted expert ids and `row_map` the token row of each sorted route.
inline std::optional<Array> routed(const Weights& weights, const std::string& prefix,
                                   const Array& tokens, const Array& ids, const Array& row_map,
                                   const oqh::Mask* down_oqh = nullptr) {
    if (!requested() || tokens.ndim() != 2 || tokens.dtype() != mx::bfloat16) {
        return std::nullopt;
    }
    const auto found = banks(weights, prefix, tokens.shape(1));
    const int routes = ids.shape(0);
    if (!found || !supports_rows(tokens.shape(0), routes, found->experts)) {
        return std::nullopt;
    }
    const auto pair = passed(routes, found->experts, found->pair, tokens.shape(0));
    if (!pair) {
        return std::nullopt;
    }
    const int experts = found->experts;
    auto sorted_ids = mx::contiguous(ids.dtype() == mx::uint32 ? ids : mx::astype(ids, mx::uint32), false);
    auto mapped_rows = mx::contiguous(
        row_map.dtype() == mx::uint32 ? row_map : mx::astype(row_map, mx::uint32), false);
    const auto gate_tiles = gp::scan_tiles(sorted_ids, experts, pair->gate);
    auto activated = gate_up(mx::contiguous(tokens, false), found->gate, found->up, mapped_rows, gate_tiles, routes,
                             {}, pair->group, pair->gu_bits);
    if (down_oqh) {
        activated = oqh::fwht(activated, *down_oqh);
    }
    const auto down_tiles = flash_prefill_seg::down_tiles_for(sorted_ids, experts, gate_tiles, pair->down);
    ++usage.calls;
    return gp::seg_down(activated, found->down, down_tiles, pair->down_group, pair->down_bits);
}

} // namespace vf::flash_prefill_seg
