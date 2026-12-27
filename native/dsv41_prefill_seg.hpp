#pragma once

// Sorted DeepSeek-V4.1 routed experts on NAX. Gate/up reads token rows through
// the route map and down reuses the same tile list when qualified.

#include "stream_sync.hpp"
#include "deepseek41_profile.hpp"
#include "device_verdicts.hpp"
#include "glm_prefill_moe.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace vf::dsv41_prefill_seg {
namespace gp = glm_prefill_moe;
using gp::Packed;
using gp::Plan;

inline constexpr int group = 64;

// Set VESPERFORGE_DSV41_PREFILL_SEG=0 to select the stock sorted graph.
inline bool requested() {
    const auto* setting = std::getenv("VESPERFORGE_DSV41_PREFILL_SEG");
    return (!setting || std::string_view(setting) != "0") && mx::default_device() == mx::Device::gpu &&
           mx::metal::is_nax_available();
}

// The stock sorted graph materializes gate and up as BF16 before this step.
inline Array stock_activation(const Array& gate, const Array& up, const Array& route_w, float limit,
                              mx::StreamOrDevice stream = {}) {
    const int routes = gate.shape(0);
    const int inner = gate.shape(2);
    const uint32_t elems = static_cast<uint32_t>(size_t(routes) * inner);
    const uint32_t grid = ((elems - 1) / 256 + 1) * 256;
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_swiglu_weighted_bf16",
        {"gate", "up", "route_w", "limit_arr", "total_arr"},
        {"out"},
        R"metal(
        const uint gid = thread_position_in_grid.x;
        if (gid >= total_arr) return;
        const uint r = gid / uint(INTER);
        float g = float(gate[gid]);
        float u = float(up[gid]);
        const float lim = limit_arr;
        if (lim > 0.0f) {
            u = clamp(u, -lim, lim);
            g = min(g, lim);
        }
        const float y = 1.0f / (1.0f + metal::precise::exp(fabs(g)));
        const float sig = (g < 0.0f) ? y : (1.0f - y);
        const float act = (g * sig) * u;
        out[gid] = bfloat(act * route_w[r]);
        )metal");
    return kernel({mx::contiguous(gate, false, stream), mx::contiguous(up, false, stream),
                   mx::contiguous(route_w, false, stream), Array(limit, mx::float32),
                   Array(elems, mx::uint32)}, {{routes, 1, inner}}, {mx::bfloat16},
                  {grid, 1u, 1u}, {256u, 1u, 1u}, {{"INTER", inner}}, std::nullopt, false, stream)[0];
}

struct Shape {
    int hidden, inner, experts, bits;
    float limit;
    int group_size = group;
};

struct DownShape {
    int hidden, inner, experts, bits;
    int group_size = group;
};

inline auto key(Plan plan, const Shape& shape) {
    return std::tuple{mx::default_device(), plan.sched, plan.bm, plan.bk, plan.gx, plan.pad,
                      shape.hidden, shape.inner, shape.experts, shape.bits, shape.group_size,
                      std::bit_cast<uint32_t>(shape.limit)};
}

inline auto down_key(Plan plan, const DownShape& shape) {
    return std::tuple{mx::default_device(), plan.sched, plan.bm, plan.bk, plan.gx, plan.pad,
                      shape.hidden, shape.inner, shape.experts, shape.bits, shape.group_size};
}

inline thread_local uint64_t down_calls = 0;

// Mirror GatherQMM::eval_gpu for one input row per sorted route. Below
// this threshold MLX selects gather_qmv, with a different reduction.
inline bool stock_uses_sorted_qmm(int routes, int experts) {
    return experts > 0 && routes >= 16 && routes / experts >= 4;
}

inline constexpr Plan plan_for() {
    return {1, 32, 64, 4, 0};
}

inline constexpr Plan plan_for_prefill() {
    return {2, 64, 128, 4, 0};
}

inline constexpr Plan plan_for_wide() {
    return {3, 64, 128, 4, 0};
}

inline constexpr Plan plan_for(int routes, int experts) {
    if (experts <= 0 || routes < 16 * experts) {
        return plan_for();
    }
    return routes > 32 * experts ? plan_for_wide() : plan_for_prefill();
}

// These paired gate/up and down tiles are measured for the production
// geometry on a 20-core GPU. Power-of-two columns double from 256 through
// 8192 tokens. Other row counts use measured routes-per-expert bands.
inline constexpr std::optional<Plan> measured_tile(int rows, int topk, const Shape& shape, int cores) {
    if (shape.group_size != group || cores != 20 || shape.hidden != 5120 || shape.inner != 2304 ||
        shape.experts != 384 || topk != 6 || rows < 256 || rows > 8192) {
        return std::nullopt;
    }
    if (!std::has_single_bit(static_cast<unsigned>(rows))) {
        const int routes = rows * topk;
        const int experts = shape.experts;
        const bool q2_band = shape.bits == 2 && routes >= 6 * experts && routes < 8 * experts;
        const bool q4_band = shape.bits == 4 && routes >= 8 * experts && routes <= 12 * experts;
        const bool q8_band = shape.bits == 8 && routes < 8 * experts;
        if (q2_band || q4_band || q8_band) {
            return gp::sb64;
        }
        return std::nullopt;
    }
    using Row = std::array<std::optional<Plan>, 6>;
    constexpr auto none = std::nullopt;
    constexpr auto sb = gp::sb64;
    constexpr Plan db64{1, 64, 64, gp::seg_gx, 0};
    constexpr auto wide = plan_for_wide();
    constexpr std::array tiles{
        Row{sb,   db64, none, gp::seg64, none, none},
        Row{wide, none, none, none,      none, wide},
        Row{sb,   none, none, none,      none, none},
        Row{sb,   sb,   none, none,      db64, none},
    };
    if (shape.bits != 2 && shape.bits != 3 && shape.bits != 4 && shape.bits != 8) {
        return std::nullopt;
    }
    return tiles[shape.bits == 8 ? 3 : shape.bits - 2]
        [std::countr_zero(static_cast<unsigned>(rows)) - 8];
}

inline constexpr std::array measured_rows{256, 384, 512, 768, 1024, 1536, 2048, 4096, 8192};

inline constexpr std::optional<Plan> measured_tile(int rows, int topk, const Shape& shape, int cores,
                                                   Quant down, bool rotated) {
    if (shape.group_size == group && down.group_size == group && shape.bits == down.bits &&
        (shape.bits == 2 || shape.bits == 3 || shape.bits == 4 || shape.bits == 8)) {
        return measured_tile(rows, topk, shape, cores);
    }
    if (cores != 20 || shape.hidden != 5120 || shape.inner != 2304 || shape.experts != 384 ||
        topk != 6 || shape.group_size != down.group_size) {
        return std::nullopt;
    }
    struct RowRange {
        int first, last;
    };
    struct Pair {
        int group_size, gate_bits, down_bits;
        std::array<int, measured_rows.size()> plain_rows;
        int rotated_row;
        std::array<int, measured_rows.size() - 1> extra_rotated_rows{};
        std::array<RowRange, measured_rows.size() - 2> plain_ranges{};
        std::array<RowRange, measured_rows.size() - 2> rotated_ranges{};
    };
    // Each entry lists the row counts that passed the paired measurements.
    constexpr std::array pairs{
        Pair{ 32, 2, 2, {}, 0, {},
             {{{256, 1024}}},
             {{{256, 1024}, {1025, 2048}, {2049, 4096}}}},
        Pair{ 32, 2, 3, {}, 0, {},
             {{{256, 1024}}},
             {{{256, 1024}, {1025, 2048}, {2049, 4096}, {4097, 8192}}}},
        Pair{ 32, 2, 4, {}, 0, {},
             {{{256, 1024}, {1025, 2048}}},
             {{{256, 1024}, {1025, 2048}, {2049, 4096}, {4097, 8192}}}},
        Pair{ 32, 3, 3, {}, 0, {},
             {{{256, 1024}}},
             {{{256, 1024}, {1025, 2048}, {2049, 4096}, {4097, 8192}}}},
        Pair{ 32, 3, 4, {256, 384, 768, 1536}, 512, {384, 768, 1024, 1536, 2048, 4096}, {},
             {{{256, 1024}, {1025, 2048}, {2049, 4096}, {4097, 8192}}}},
        Pair{ 32, 3, 6, {}, 0, {},
             {{{256, 1024}}},
             {{{256, 1024}, {1025, 2048}, {2049, 4096}, {4097, 8192}}}},
        Pair{ 32, 4, 4, {256, 384, 512, 768, 1024, 1536, 2048, 4096, 8192}, 512,
             {384, 1024, 1536, 4096, 8192},
             {{{257, 383}, {513, 767}, {769, 1023}, {1025, 1535}, {1537, 2047}, {2049, 4095}}},
             {{{256, 1024}, {1025, 2048}, {2049, 4096}, {4097, 8192}}}},
        Pair{ 32, 4, 6, {256, 384, 512, 768, 1024, 1536, 2048, 4096, 8192}, 512,
             {384, 768, 1024, 1536, 2048, 4096, 8192},
             {{{257, 383}, {385, 511}, {513, 767}, {769, 1023}, {1025, 1535}, {1537, 2047}, {2049, 4095}}},
             {{{256, 1024}, {1025, 2048}, {2049, 4096}, {4097, 8192}}}},
        Pair{ 32, 5, 5, {256, 384, 512, 768, 1024, 1536, 2048, 8192}, 512, {}, {},
             {{{256, 1024}, {1025, 2048}, {2049, 4096}, {4097, 8192}}}},
        Pair{ 32, 5, 6, {}, 0, {}, {},
             {{{256, 1024}, {1025, 2048}, {2049, 4096}, {4097, 8192}}}},
        Pair{ 32, 6, 6, {256, 384, 512, 768, 1024, 4096}, 0, {}, {},
             {{{256, 1024}, {1025, 2048}, {2049, 4096}, {4097, 8192}}}},
        Pair{ 32, 8, 8, {}, 0, {}, {},
             {{{256, 1024}, {1025, 2048}, {2049, 4096}, {4097, 8192}}}},
        Pair{ 64, 2, 4, {768, 1024, 1536, 2048}, 0, {256, 384, 768}, {},
             {{{256, 4096}, {4097, 8192}}}},
        Pair{ 64, 3, 4, {256, 512, 768, 1536, 2048, 8192}, 512, {768}, {{{513, 767}}},
             {{{256, 2048}, {4097, 8192}, {2049, 4096}}}},
        Pair{ 64, 3, 6, {256, 1024, 2048}, 512, {256, 384, 768, 1024, 1536}, {},
             {{{256, 4096}, {4097, 8192}}}},
        Pair{ 64, 4, 6, {256, 384, 512, 768, 1024, 1536, 2048, 4096, 8192}, 512, {256, 384, 4096}, {{{385, 511}}},
             {{{2049, 4096}, {256, 1024}, {1025, 2048}, {4097, 8192}}}},
        Pair{ 64, 5, 5, {512, 768, 1024, 2048}, 512, {256, 384, 768, 1024, 1536, 2048, 8192}, {},
             {{{256, 1024}, {1025, 2048}, {2049, 4096}, {4097, 8192}}}},
        Pair{ 64, 5, 6, {256, 384, 512, 768, 1024, 1536, 2048, 4096, 8192}, 512,
             {256, 384, 768, 1536, 2048, 8192},
             {{{257, 383}, {385, 511}, {513, 767}, {769, 1023}, {1025, 1535}, {1537, 2047}, {2049, 4095}}},
             {{{256, 1024}, {1025, 2048}, {2049, 4096}, {4097, 8192}}}},
        Pair{ 64, 6, 6, {384, 768, 1024, 1536, 2048, 4096, 8192}, 512, {256, 384, 768, 1024, 2048, 4096, 8192}, {},
             {{{256, 1024}, {1025, 2048}, {2049, 4096}, {4097, 8192}}}},
        Pair{128, 2, 2, {}, 0, {}, {},
             {{{256, 1024}, {1025, 2048}, {2049, 4096}, {4097, 8192}}}},
        Pair{128, 2, 3, {}, 0, {}, {},
             {{{256, 1024}, {1025, 2048}, {2049, 4096}, {4097, 8192}}}},
        Pair{128, 2, 4, {}, 0, {}, {},
             {{{256, 1024}, {1025, 2048}, {2049, 4096}, {4097, 8192}}}},
        Pair{128, 3, 3, {}, 0, {}, {},
             {{{256, 1024}, {1025, 2048}, {2049, 4096}, {4097, 8192}}}},
        Pair{128, 3, 4, {}, 0, {}, {},
             {{{256, 1024}, {1025, 2048}, {2049, 4096}, {4097, 8192}}}},
        Pair{128, 3, 6, {}, 0, {}, {},
             {{{256, 1024}, {1025, 2048}, {2049, 4096}, {4097, 8192}}}},
        Pair{128, 4, 4, {256, 1024, 2048, 8192}, 0, {}, {},
             {{{256, 1024}, {1025, 2048}, {2049, 4096}, {4097, 8192}}}},
        Pair{128, 4, 6, {}, 0, {}, {},
             {{{256, 1024}, {1025, 2048}, {2049, 4096}, {4097, 8192}}}},
        Pair{128, 5, 5, {}, 0, {}, {},
             {{{1025, 2048}, {2049, 4096}, {4097, 8192}}}},
        Pair{128, 5, 6, {}, 0, {}, {},
             {{{256, 1024}, {1025, 2048}, {2049, 4096}, {4097, 8192}}}},
        Pair{128, 6, 6, {}, 0, {}, {},
             {{{256, 1024}, {1025, 2048}, {2049, 4096}}}},
    };
    if (rows < measured_rows.front() || rows > measured_rows.back()) {
        return std::nullopt;
    }
    for (const auto& pair : pairs) {
        if (pair.group_size == shape.group_size && pair.gate_bits == shape.bits &&
            pair.down_bits == down.bits) {
            const auto& ranges = rotated ? pair.rotated_ranges : pair.plain_ranges;
            const bool anchor = rotated
                ? rows == pair.rotated_row ||
                      std::find(pair.extra_rotated_rows.begin(), pair.extra_rotated_rows.end(), rows) !=
                          pair.extra_rotated_rows.end()
                : std::find(pair.plain_rows.begin(), pair.plain_rows.end(), rows) != pair.plain_rows.end();
            if (!anchor && !std::any_of(ranges.begin(), ranges.end(),
                                       [rows](auto range) { return rows >= range.first && rows <= range.last; })) {
                return std::nullopt;
            }
            if (rows <= 1024) return gp::sb64;
            return rows <= 2048 ? plan_for_prefill() : plan_for_wide();
        }
    }
    return std::nullopt;
}

inline Array gate_up(const Array& tokens, const Packed& gate, const Packed& up, const Array& row_map,
                     const Array& row_w, const gp::Tiles& tiles, int bits, float limit,
                     mx::StreamOrDevice stream = {}, int group_size = group) {
    static const auto project = vf::metal_kernel(
        "vf_dsv41_prefill_seg_gate_up",
        {"x", "w", "scales", "biases", "wu", "su", "bu", "tiles", "tile_count", "params", "lim", "rmap", "row_w"},
        {"y"}, omlx_moe::seg::split_weighted_act_source(), gp::seg_header());
    const auto& plan = tiles.plan;
    const int routes = row_map.shape(0);
    const int inner = gate.weight.shape(1);
    const int k = tokens.shape(-1);
    const auto grid = gp::seg_grid(tiles, inner * 2);
    return project(
        {mx::contiguous(tokens, false, stream), gate.weight, gate.scales, gate.biases,
         up.weight, up.scales, up.biases, tiles.tiles, tiles.count, Array({inner * 2, k}),
         mx::reshape(Array(limit, mx::float32), {1}, stream), row_map,
         mx::contiguous(row_w, false, stream)},
        {{routes, 1, inner}}, {tokens.dtype()}, grid, {32, 2, gp::seg_wm(plan.bm, plan.sched)},
        {{"T", tokens.dtype()}, {"GS", group_size}, {"BITS", bits}, {"SCHED", plan.sched},
         {"EPI", 4}, {"ALIGN_K", k % plan.bk == 0}, {"BM", plan.bm}, {"BK", plan.bk},
         {"GX", plan.gx}, {"PAD", plan.pad}}, std::nullopt, false, stream)[0];
}

struct Banks {
    Packed gate, up;
    Shape shape;
};

inline constexpr bool supported_quant(Quant quant, bool allow_wide_bits) {
    if (allow_wide_bits) {
        return gp::valid_group(quant.group_size) && gp::valid_bits(quant.bits);
    }
    return quant.group_size == group && (quant.bits == 2 || quant.bits == 3);
}

inline constexpr bool legacy_quant(Quant quant) {
    return quant.group_size == group &&
           (quant.bits == 2 || quant.bits == 3 || quant.bits == 4 || quant.bits == 8);
}

inline std::optional<Banks> banks(const Weights& weights, const std::string& prefix, int hidden, float limit,
                                  bool allow_wide_bits = true) {
    const auto gate = prefix + ".w1";
    const auto up = prefix + ".w3";
    for (const auto* name : {&gate, &up}) {
        const auto quant = weights.quant(*name);
        if (!weights.affine(*name) || !supported_quant(quant, allow_wide_bits) ||
            !weights.has(*name + ".weight") || !weights.has(*name + ".scales") ||
            !weights.has(*name + ".biases")) {
            return std::nullopt;
        }
    }
    const auto [gs, bits] = weights.quant(gate);
    const auto up_quant = weights.quant(up);
    if (up_quant.bits != bits || up_quant.group_size != gs) {
        return std::nullopt;
    }
    const auto packed = [&](const std::string& name) -> Packed {
        return {weights.get(name + ".weight"), weights.get(name + ".scales"), weights.get(name + ".biases")};
    };
    Banks result{packed(gate), packed(up), {}};
    if (result.gate.weight.ndim() != 3) {
        return std::nullopt;
    }
    const int experts = result.gate.weight.shape(0);
    const int inner = result.gate.weight.shape(1);
    if (experts > 1024 || inner < 256 || inner % 64 || hidden % 64 ||
        !gp::matches(result.gate, experts, inner, hidden, mx::bfloat16, gs, bits) ||
        !gp::matches(result.up, experts, inner, hidden, mx::bfloat16, gs, bits)) {
        return std::nullopt;
    }
    result.shape = {hidden, inner, experts, bits, limit, gs};
    return result;
}

inline std::optional<std::pair<Packed, int>> down_bank(const Weights& weights, const std::string& prefix,
                                                       int hidden, int experts, int inner,
                                                       bool allow_wide_bits = false) {
    const auto down = prefix + ".w2";
    const auto quant = weights.quant(down);
    if (experts <= 0 || experts > 1024 || hidden % 64 != 0 || inner % 64 != 0 ||
        !weights.affine(down) || !supported_quant(quant, allow_wide_bits) || !weights.has(down + ".weight") ||
        !weights.has(down + ".scales") || !weights.has(down + ".biases")) {
        return std::nullopt;
    }
    Packed packed{weights.get(down + ".weight"), weights.get(down + ".scales"), weights.get(down + ".biases")};
    if (packed.weight.ndim() != 3 ||
        !gp::matches(packed, experts, hidden, inner, mx::bfloat16, quant.group_size, quant.bits)) {
        return std::nullopt;
    }
    return std::pair{std::move(packed), quant.bits};
}

inline std::pair<Array, gp::Tiles> project_with_tiles(const Array& tokens, const Array& ids,
                                                      const Array& row_map, const Array& row_w,
                                                      const Banks& b, Plan plan) {
    const auto sorted_ids = mx::contiguous(mx::astype(ids, mx::uint32), false);
    const auto mapped_rows = mx::contiguous(mx::astype(row_map, mx::uint32), false);
    auto gate_tiles = gp::scan_tiles(sorted_ids, b.shape.experts, plan);
    dsv41::profile_eval(dsv41::ProfilePhase::moe_take, gate_tiles.tiles, gate_tiles.count, mapped_rows);
    auto act = gate_up(tokens, b.gate, b.up, mapped_rows, row_w, gate_tiles, b.shape.bits,
                       b.shape.limit, {}, b.shape.group_size);
    return {std::move(act), std::move(gate_tiles)};
}

inline Array project(const Array& tokens, const Array& ids, const Array& row_map, const Array& row_w,
                     const Banks& b, Plan plan) {
    return project_with_tiles(tokens, ids, row_map, row_w, b, plan).first;
}

// Gather down rows and sum them in the original token and top-k order.
inline Array indexed_sum(const Array& down, const Array& inv, const Array& shared_out,
                         mx::StreamOrDevice stream = {}) {
    const int n = shared_out.shape(0);
    const int dim = shared_out.shape(1);
    const int topk = inv.shape(0) / n;
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_moe_sum_indexed", {"down", "inv", "shared_out", "params"}, {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint d = thread_position_in_grid.x;
        const uint t = thread_position_in_grid.y;
        const uint dim = params[0];
        const uint topk = params[1];
        if (d >= dim) return;
        float acc = 0.0f;
        for (uint k = 0; k < topk; ++k) {
            const uint r = inv[size_t(t) * topk + k];
            acc += float(down[size_t(r) * dim + d]);
        }
        const size_t pos = size_t(t) * dim + d;
        acc += float(shared_out[pos]);
        out[pos] = bfloat(acc);
        )metal");
    const int gx = ((dim + 255) / 256) * 256;
    return kernel({mx::contiguous(down, false, stream), mx::contiguous(inv, false, stream),
                   mx::contiguous(shared_out, false, stream),
                   Array({static_cast<uint32_t>(dim), static_cast<uint32_t>(topk)})},
                  {{n, dim}}, {mx::bfloat16}, {gx, n, 1}, {256, 1, 1}, {}, std::nullopt, false, stream)[0];
}

inline constexpr int hc_post_dim = 5120;
inline constexpr int hc_post_streams = 4;

inline bool hc_post_vector_input(const Array& a) {
    return a.dtype() == mx::bfloat16 && a.flags().row_contiguous;
}

inline bool hc_post_vector_shape(int n, const Array& residual, const Array& post, const Array& comb) {
    return mx::default_device() == mx::Device::gpu && n > 0 &&
           residual.shape() == mx::Shape{n, hc_post_streams, hc_post_dim} &&
           post.shape() == mx::Shape{n, hc_post_streams} &&
           comb.shape() == mx::Shape{n, hc_post_streams, hc_post_streams} &&
           hc_post_vector_input(residual) && post.dtype() == mx::float32 && comb.dtype() == mx::float32 &&
           post.flags().row_contiguous && comb.flags().row_contiguous;
}

inline constexpr char hc_post_vector_metal[] = R"metal(
// MLX binds small mix arrays in constant space and larger ones in device space.
template <typename Post, typename Comb>
inline void hc_post_store(float4 x, const device bfloat* residual, Post post, Comb comb,
                          device bfloat* out, uint t, uint d) {
    #pragma clang fp reassociate(off) contract(off)
    const size_t row = size_t(t) * 4u * 1280u + d;
    // A lazy slice can start at any BF16 element.
    const auto r = (const device packed_bfloat4*)residual + row;
    auto dest = (device bfloat4*)out + row;
    const float4 r0 = float4(r[0]);
    const float4 r1 = float4(r[1280]);
    const float4 r2 = float4(r[2560]);
    const float4 r3 = float4(r[3840]);
    for (uint k = 0; k < 4u; ++k) {
        const size_t c = size_t(t) * 16u + k;
        float4 acc = 0.0f;
        acc += comb[c] * r0;
        acc += comb[c + 4u] * r1;
        acc += comb[c + 8u] * r2;
        acc += comb[c + 12u] * r3;
        dest[k * 1280u] = bfloat4(post[size_t(t) * 4u + k] * x + acc);
    }
}
)metal";

// Fuse the final indexed sum and its BF16 rounding into the residual write.
inline std::optional<Array> indexed_sum_hc_post(const Array& down, const Array& inv,
                                                const Array& shared, const Array& residual,
                                                const Array& post, const Array& comb) {
    constexpr int topk = 6;
    if (residual.ndim() != 3) return std::nullopt;
    const int n = residual.shape(0);
    if (!hc_post_vector_shape(n, residual, post, comb) ||
        inv.dtype() != mx::uint32 || inv.shape() != mx::Shape{n * topk} || !inv.flags().row_contiguous ||
        down.shape() != mx::Shape{n * topk, 1, hc_post_dim} ||
        shared.shape() != mx::Shape{n, hc_post_dim} ||
        !hc_post_vector_input(down) || !hc_post_vector_input(shared)) {
        return std::nullopt;
    }

    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_indexed_sum_hc_post", {"down", "inv", "shared", "residual", "post", "comb"}, {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint d = thread_position_in_grid.x;
        const uint t = thread_position_in_grid.y;
        const auto down4 = (const device packed_bfloat4*)down;
        const auto shared4 = (const device packed_bfloat4*)shared;
        float4 acc = 0.0f;
        for (uint k = 0; k < 6u; ++k) {
            const uint r = inv[size_t(t) * 6u + k];
            acc += float4(down4[size_t(r) * 1280u + d]);
        }
        acc += float4(shared4[size_t(t) * 1280u + d]);
        hc_post_store(float4(bfloat4(acc)), residual, post, comb, out, t, d);
        )metal", hc_post_vector_metal);
    return kernel({down, inv, shared, residual, post, comb},
                  {{n, hc_post_streams, hc_post_dim}}, {mx::bfloat16},
                  {hc_post_dim / 4, n, 1}, {128, 1, 1}, {}, std::nullopt, false, {})[0];
}

inline bool same_bf16(const Array& a, const Array& b, mx::Stream stream) {
    return mx::array_equal(mx::view(a, mx::uint16, stream),
                           mx::view(b, mx::uint16, stream), false, stream).item<bool>();
}

inline bool probe_indexed_sum(mx::Stream stream) {
    constexpr int n = 2, topk = 6, dim = 64;
    const auto seq = mx::arange(n * topk * dim, mx::float32, stream);
    const auto down = mx::reshape(mx::astype(mx::sin(seq, stream), mx::bfloat16, stream),
                                  {n * topk, 1, dim}, stream);
    const auto inv = mx::arange(n * topk - 1, -1, -1, mx::uint32, stream);
    const auto shared_out = mx::ones({n, dim}, mx::bfloat16, stream);
    const auto sorted = mx::reshape(mx::take(down, inv, 0, stream), {n, topk, dim}, stream);
    auto acc = mx::zeros({n, dim}, mx::float32, stream);
    for (int k = 0; k < topk; ++k) {
        const auto routed = mx::squeeze(mx::slice(sorted, {0, k, 0}, {n, k + 1, dim}, stream), 1, stream);
        acc = mx::add(acc, mx::astype(routed, mx::float32, stream), stream);
    }
    const auto expected = mx::astype(mx::add(acc, mx::astype(shared_out, mx::float32, stream), stream),
                                     mx::bfloat16, stream);
    return same_bf16(indexed_sum(down, inv, shared_out, stream), expected, stream);
}

// Probe every Metal specialization at the model's widths and scan expert count.
// The synthetic banks only need weights for the experts exercised by the probe.
inline bool probe(Plan plan, const Shape& shape, mx::Stream stream) {
    constexpr std::array counts{70, 0, 5, 33, 64, 17, 140, 11, 129, 3};
    constexpr int token_rows = 211;
    const int experts = std::min(shape.experts, static_cast<int>(counts.size()));
    const auto pack = [&](int n, int k, uint32_t seed, int bits) {
        const mx::Shape weights{experts, n, k * bits / 32};
        const mx::Shape params{experts, n, k / shape.group_size};
        auto words = mx::arange(experts * n * weights[2], mx::uint32, stream);
        words = mx::add(mx::multiply(words, Array(1664525u), stream), Array(seed), stream);
        auto groups = mx::arange(experts * n * params[2], mx::int32, stream);
        auto scale = mx::astype(mx::remainder(groups, Array(29), stream), mx::float32, stream);
        scale = mx::multiply(mx::add(scale, Array(1.0f), stream), Array(0.002f), stream);
        auto bias = mx::multiply(scale, Array(-float(1 << (bits - 1)) + 0.25f), stream);
        return std::array{mx::reshape(words, weights, stream),
                mx::reshape(mx::astype(scale, mx::bfloat16, stream), params, stream),
                mx::reshape(mx::astype(bias, mx::bfloat16, stream), params, stream)};
    };
    const auto [gw, gs, gb] = pack(shape.inner, shape.hidden, 33253u, shape.bits);
    const auto [uw, us, ub] = pack(shape.inner, shape.hidden, 1013904223u, shape.bits);
    const Packed gate{gw, gs, gb}, up{uw, us, ub};
    auto seq = mx::arange(token_rows * shape.hidden, mx::float32, stream);
    auto x = mx::reshape(
        mx::astype(mx::multiply(mx::sin(mx::multiply(seq, Array(0.0731f), stream), stream),
                                Array(2.5f), stream), mx::bfloat16, stream),
        {token_rows, shape.hidden}, stream);
    std::vector<uint32_t> route, rows;
    std::vector<float> weights;
    for (int expert = 0; expert < experts; ++expert) {
        for (int n = 0; n < counts[expert]; ++n) {
            const auto r = route.size();
            route.push_back(expert);
            rows.push_back((r * 53 + 11) % token_rows);
            weights.push_back(float((r * 71 + 13) % 997) / 997.0f);
        }
    }
    const mx::Shape route_shape{static_cast<int>(route.size())};
    const Array ids(route.data(), route_shape, mx::uint32);
    const Array row_map(rows.data(), route_shape, mx::uint32);
    const Array row_w(weights.data(), route_shape, mx::float32);
    const auto sorted = mx::expand_dims(mx::take(x, row_map, 0, stream), 1, stream);
    const auto stock = [&](const Array& input, const Packed& w, int bits) {
        return mx::gather_qmm(input, w.weight, w.scales, w.biases, std::nullopt, ids, true,
                              shape.group_size, bits, "affine", std::nullopt, true, stream);
    };
    const auto expected = stock_activation(stock(sorted, gate, shape.bits), stock(sorted, up, shape.bits),
                                           row_w, shape.limit, stream);
    const auto tiles = gp::scan_tiles(ids, shape.experts, plan, stream);
    const auto activated = gate_up(x, gate, up, row_map, row_w, tiles, shape.bits, shape.limit, stream, shape.group_size);
    return same_bf16(activated, expected, stream) && probe_indexed_sum(stream);
}

inline bool probe_down(Plan plan, const DownShape& shape, mx::Stream stream) {
    constexpr std::array counts{70, 0, 5, 33, 64, 17, 140, 11, 129, 3};
    const int experts = std::min(shape.experts, static_cast<int>(counts.size()));
    const mx::Shape weights{experts, shape.hidden, shape.inner * shape.bits / 32};
    const mx::Shape params{experts, shape.hidden, shape.inner / shape.group_size};
    auto words = mx::arange(experts * shape.hidden * weights[2], mx::uint32, stream);
    words = mx::add(mx::multiply(words, Array(1664525u), stream), Array(539389u), stream);
    auto groups = mx::arange(experts * shape.hidden * params[2], mx::int32, stream);
    auto scale = mx::astype(mx::remainder(groups, Array(29), stream), mx::float32, stream);
    scale = mx::multiply(mx::add(scale, Array(1.0f), stream), Array(0.002f), stream);
    auto bias = mx::multiply(scale, Array(-float(1 << (shape.bits - 1)) + 0.25f), stream);
    const auto dw = mx::reshape(words, weights, stream);
    const auto ds = mx::reshape(mx::astype(scale, mx::bfloat16, stream), params, stream);
    const auto db = mx::reshape(mx::astype(bias, mx::bfloat16, stream), params, stream);
    const Packed down{dw, ds, db};

    std::vector<uint32_t> route;
    for (int expert = 0; expert < experts; ++expert) {
        for (int n = 0; n < counts[expert]; ++n) {
            route.push_back(expert);
        }
    }
    const int routes = static_cast<int>(route.size());
    const Array ids(route.data(), {routes}, mx::uint32);
    auto seq = mx::arange(routes * shape.inner, mx::float32, stream);
    auto act = mx::reshape(
        mx::astype(mx::multiply(mx::sin(mx::multiply(seq, Array(0.0731f), stream), stream),
                                Array(2.5f), stream), mx::bfloat16, stream),
        {routes, 1, shape.inner}, stream);
    const auto expected = mx::gather_qmm(act, down.weight, down.scales, down.biases, std::nullopt, ids, true,
                                         shape.group_size, shape.bits, "affine", std::nullopt, true, stream);
    const auto tiles = gp::scan_tiles(ids, shape.experts, plan, stream);
    const auto projected = gp::seg_down(act, down, tiles, shape.group_size, shape.bits, stream);
    return same_bf16(projected, expected, stream);
}

inline auto& verdicts() {
    static DeviceVerdicts<decltype(key(std::declval<Plan>(), std::declval<Shape>())), bool> table;
    return table;
}

inline auto& down_verdicts() {
    static DeviceVerdicts<decltype(down_key(std::declval<Plan>(), std::declval<DownShape>())), bool> table;
    return table;
}

inline bool qualify(Plan plan, const Shape& shape) {
    return verdicts().get(key(plan, shape), [&] {
        try {
            return probe(plan, shape, vf::new_stream(mx::default_device()));
        } catch (const std::exception& error) {
            std::fprintf(stderr, "vesperforge: DeepSeek prefill MoE seg probe failed: %s\n", error.what());
            return false;
        }
    });
}

inline bool qualify_down(Plan plan, const DownShape& shape) {
    return down_verdicts().get(down_key(plan, shape), [&] {
        try {
            return probe_down(plan, shape, vf::new_stream(mx::default_device()));
        } catch (const std::exception& error) {
            std::fprintf(stderr, "vesperforge: DeepSeek prefill MoE seg down probe failed: %s\n", error.what());
            return false;
        }
    });
}

inline auto measured_prefill_plans(const Shape& shape, int cores, Quant down, bool rotated) {
    std::array<std::optional<Plan>, 2 * measured_rows.size() - 2> plans{};
    auto next = plans.begin();
    const auto add = [&](int rows) {
        const auto tile = measured_tile(rows, 6, shape, cores, down, rotated);
        if (tile && std::find(plans.begin(), next, tile) == next) {
            *next++ = tile;
        }
    };
    for (const int rows : measured_rows) {
        add(rows);
    }
    // The first interior row uses the plan of its whole measured interval.
    for (size_t i = 0; i + 1 < measured_rows.size(); ++i) {
        add(measured_rows[i] + 1);
    }
    return plans;
}

inline void prewarm(const Weights& weights, const std::string& prefix, int hidden, float limit) {
    if (!requested()) {
        return;
    }
    const auto down_name = prefix + ".w2";
    const auto down_quant = weights.quant(down_name);
    constexpr std::array default_plans{plan_for(), plan_for_prefill(), plan_for_wide()};
    int experts = 0;
    if (const auto b = banks(weights, prefix, hidden, limit)) {
        experts = b->shape.experts;
        const auto d = down_bank(weights, prefix, hidden, experts, b->shape.inner, true);
        const DownShape dshape{hidden, b->shape.inner, experts, down_quant.bits, down_quant.group_size};
        for (const auto plan : default_plans) {
            if (legacy_quant({b->shape.group_size, b->shape.bits})) {
                (void)qualify(plan, b->shape);
            }
            if (d && legacy_quant(down_quant)) {
                (void)qualify_down(plan, dshape);
            }
        }
        if (d) {
            const int cores = gp::gpu_cores();
            const bool rotated = weights.rotation(prefix) != nullptr;
            for (const auto& tile : measured_prefill_plans(b->shape, cores, down_quant, rotated)) {
                if (tile) {
                    (void)qualify(*tile, b->shape);
                    (void)qualify_down(*tile, dshape);
                }
            }
        }
    } else if (legacy_quant(down_quant) && weights.has(down_name + ".weight") &&
               weights.has(down_name + ".scales")) {
        const auto& w = weights.get(down_name + ".weight");
        const auto& scales = weights.get(down_name + ".scales");
        if (w.ndim() == 3 && scales.ndim() == 3) {
            experts = w.shape(0);
            const int inner = scales.shape(2) * group;
            if (down_bank(weights, prefix, hidden, experts, inner, true)) {
                for (const auto plan : default_plans) {
                    (void)qualify_down(plan, {hidden, inner, experts, down_quant.bits});
                }
            }
        }
    }
    if (experts > 0 && gp::route_sort_requested()) {
        (void)gp::route_sort_qualified(experts);
    }
}

} // namespace vf::dsv41_prefill_seg
