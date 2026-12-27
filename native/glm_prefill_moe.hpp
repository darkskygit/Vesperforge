#pragma once

#include "stream_sync.hpp"
#include "metal_kernel.hpp"
#include "flash_prefill_moe.hpp"
#include "glm_kda_prefill.hpp"
#include "glm_prefill_phases.hpp"
#include "oqh_fwht.hpp"
#include "vendor/omlx_moe/seg_nax.hpp"

#include <mlx/compile.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <string_view>
#include <tuple>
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
    uint64_t compiled_act_calls = 0;
    uint64_t weighted_sum_calls = 0;
    uint64_t weighted_sum_add_calls = 0;
    uint64_t routed_rows = 0;
    uint64_t seg_probe_passed = 0;
    uint64_t seg_calls = 0;     // gate/up + down on segmented tiles
    uint64_t seg_fallbacks = 0; // eligible calls left on the 64-row path
    uint64_t route_sort_calls = 0;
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

// VESPERFORGE_GLM_MOE_WEIGHTED_SUM_ADD=0 disables fusing the shared-expert
// residual addition into the prefill MoE weighted_sum Metal kernel.
inline bool weighted_sum_add_enabled() {
    return weighted_sum_enabled() &&
           env_flag("VESPERFORGE_GLM_MOE_WEIGHTED_SUM_ADD", true);
}

inline constexpr bool valid_group(int group) {
    return group == 32 || group == 64 || group == 128;
}

inline constexpr bool valid_bits(int bits) {
    return bits == 2 || bits == 3 || bits == 4 || bits == 5 || bits == 6 || bits == 8;
}

inline bool matches(const Packed& packed, int experts, int n, int k, mx::Dtype dtype,
                    int group = 64, int bits = 4) {
    if (experts <= 0 || n <= 0 || n % 32 != 0 || k <= 0 || k % 64 != 0 ||
        !valid_group(group) || !valid_bits(bits) ||
        k % group != 0 || (k * bits) % 32 != 0) {
        return false;
    }
    if (dtype != mx::bfloat16 && dtype != mx::float16) {
        return false;
    }
    const mx::Shape affine_shape{experts, n, k / group};
    return packed.weight.dtype() == mx::uint32 &&
           packed.weight.shape() == mx::Shape{experts, n, k * bits / 32} &&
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
    static const auto kernel = vf::metal_kernel(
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

// Counting sort of the flat top-k routes by expert: the stable argsort the
// sorted MoE takes (equal experts keep route order), as sorted ids, the
// sorted row -> token map and the route -> sorted row inverse, from three
// small kernels (per-block expert histograms, bucket bases, in-block ranks)
// instead of a 32,768-key merge sort, a gather and an inversion pass.
struct RouteMaps {
    Array sorted_ids;
    Array row_map;
    Array inverse;
};

struct WeightedRouteMaps {
    Array sorted_ids;
    Array row_map;
    Array inverse;
    Array w_sorted;
};

inline bool route_sort_requested() {
    return env_flag("VESPERFORGE_GLM_MOE_ROUTE_SORT", true) &&
           mx::default_device() == mx::Device::gpu;
}

inline constexpr int route_block = 256;

inline std::pair<Array, Array> counting_route_bases(const Array& flat, int routes, int experts,
                                                    mx::StreamOrDevice stream = {}) {
    static const auto histogram = vf::metal_kernel(
        "vf_glm_prefill_moe_route_hist", {"idx", "n_routes"}, {"counts"},
        R"metal(
        const uint lid = thread_position_in_threadgroup.x;
        const uint block = threadgroup_position_in_grid.x;
        const uint i = block * uint(B) + lid;
        threadgroup atomic_uint hist[E];
        for (uint e = lid; e < uint(E); e += uint(B)) {
            atomic_store_explicit(&hist[e], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (i < uint(n_routes)) {
            atomic_fetch_add_explicit(&hist[uint(idx[i])], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = lid; e < uint(E); e += uint(B)) {
            counts[block * uint(E) + e] = atomic_load_explicit(&hist[e], memory_order_relaxed);
        }
        )metal");
    static const auto bases = vf::metal_kernel(
        "vf_glm_prefill_moe_route_bases", {"counts", "n_blocks"}, {"base"},
        R"metal(
        const uint e = thread_position_in_threadgroup.x;
        const uint blocks = uint(n_blocks);
        threadgroup uint totals[E];
        threadgroup uint starts[E];
        if (e < uint(E)) {
            uint total = 0;
            for (uint b = 0; b < blocks; ++b) total += counts[b * uint(E) + e];
            totals[e] = total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (e == 0) {
            uint running = 0;
            for (uint k = 0; k < uint(E); ++k) {
                starts[k] = running;
                running += totals[k];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (e < uint(E)) {
            uint running = starts[e];
            for (uint b = 0; b < blocks; ++b) {
                base[b * uint(E) + e] = running;
                running += counts[b * uint(E) + e];
            }
        }
        )metal");
    const int blocks = (routes + route_block - 1) / route_block;
    auto counts = histogram({flat, Array(routes)}, {{blocks, experts}}, {mx::uint32},
                            {route_block * blocks, 1, 1}, {route_block, 1, 1},
                            {{"E", experts}, {"B", route_block}}, std::nullopt, false, stream)[0];
    auto base = bases({counts, Array(blocks)}, {{blocks, experts}}, {mx::uint32},
                      {1024, 1, 1}, {1024, 1, 1}, {{"E", experts}}, std::nullopt, false, stream)[0];
    return {std::move(base), Array(blocks)};
}

inline std::optional<RouteMaps> counting_route_maps(const Array& ids, int experts,
                                                    mx::StreamOrDevice stream = {}) {
    if (ids.ndim() != 2 || ids.shape(0) <= 0 || ids.shape(1) <= 0 || experts <= 0 || experts > 1024 ||
        (ids.dtype() != mx::uint32 && ids.dtype() != mx::int32)) {
        return std::nullopt;
    }
    static const auto place = vf::metal_kernel(
        "vf_glm_prefill_moe_route_place", {"idx", "base", "n_routes"},
        {"sorted_ids", "row_map", "inv"},
        R"metal(
        const uint lid = thread_position_in_threadgroup.x;
        const uint block = threadgroup_position_in_grid.x;
        const uint i = block * uint(B) + lid;
        const uint n = uint(n_routes);
        threadgroup uint keys[B];
        keys[lid] = i < n ? uint(idx[i]) : 0xffffffffu;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (i < n) {
            const uint e = keys[lid];
            uint rank = 0;
            for (uint j = 0; j < lid; ++j) rank += keys[j] == e;
            const uint pos = base[block * uint(E) + e] + rank;
            sorted_ids[pos] = e;
            row_map[pos] = i / uint(K);
            inv[i] = pos;
        }
        )metal");
    const int top_k = ids.shape(1);
    const int routes = ids.shape(0) * top_k;
    const int blocks = (routes + route_block - 1) / route_block;
    auto flat = mx::reshape(mx::contiguous(ids, false, stream), {routes}, stream);
    auto [base, _] = counting_route_bases(flat, routes, experts, stream);
    auto out = place({flat, base, Array(routes)}, {{routes}, {routes}, {routes}},
                     {mx::uint32, mx::uint32, mx::uint32}, {route_block * blocks, 1, 1},
                     {route_block, 1, 1}, {{"E", experts}, {"K", top_k}, {"B", route_block}}, std::nullopt, false,
                     stream);
    return RouteMaps{std::move(out[0]), std::move(out[1]), std::move(out[2])};
}

inline std::optional<WeightedRouteMaps> counting_route_maps_weighted(const Array& ids, const Array& weights,
                                                                     int experts,
                                                                     mx::StreamOrDevice stream = {}) {
    if (ids.ndim() != 2 || ids.shape(0) <= 0 || ids.shape(1) <= 0 || experts <= 0 || experts > 1024 ||
        (ids.dtype() != mx::uint32 && ids.dtype() != mx::int32) ||
        weights.shape() != ids.shape() || weights.dtype() != mx::float32) {
        return std::nullopt;
    }
    static const auto place = vf::metal_kernel(
        "vf_glm_prefill_moe_route_place_w", {"idx", "w_bits", "base", "n_routes"},
        {"sorted_ids", "row_map", "inv", "w_sorted_bits"},
        R"metal(
        const uint lid = thread_position_in_threadgroup.x;
        const uint block = threadgroup_position_in_grid.x;
        const uint i = block * uint(B) + lid;
        const uint n = uint(n_routes);
        threadgroup uint keys[B];
        keys[lid] = i < n ? uint(idx[i]) : 0xffffffffu;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (i < n) {
            const uint e = keys[lid];
            uint rank = 0;
            for (uint j = 0; j < lid; ++j) rank += keys[j] == e;
            const uint pos = base[block * uint(E) + e] + rank;
            sorted_ids[pos] = e;
            row_map[pos] = i / uint(K);
            inv[i] = pos;
            w_sorted_bits[pos] = w_bits[i];
        }
        )metal");
    const int top_k = ids.shape(1);
    const int routes = ids.shape(0) * top_k;
    const int blocks = (routes + route_block - 1) / route_block;
    auto flat = mx::reshape(mx::contiguous(ids, false, stream), {routes}, stream);
    auto flat_w = mx::view(mx::reshape(mx::contiguous(weights, false, stream), {routes}, stream),
                           mx::uint32, stream);
    auto [base, _] = counting_route_bases(flat, routes, experts, stream);
    auto out = place({flat, flat_w, base, Array(routes)}, {{routes}, {routes}, {routes}, {routes}},
                     {mx::uint32, mx::uint32, mx::uint32, mx::uint32}, {route_block * blocks, 1, 1},
                     {route_block, 1, 1}, {{"E", experts}, {"K", top_k}, {"B", route_block}}, std::nullopt, false,
                     stream);
    return WeightedRouteMaps{std::move(out[0]), std::move(out[1]), std::move(out[2]),
                             mx::view(out[3], mx::float32, stream)};
}

// The stock maps (argsort, gather, inversion) the counting sort must equal.
inline RouteMaps stock_route_maps(const Array& ids, mx::StreamOrDevice stream = {}) {
    const int top_k = ids.shape(1);
    auto flat = mx::reshape(ids, {-1}, stream);
    auto order = mx::argsort(flat, stream);
    return {mx::take(flat, order, 0, stream),
            mx::floor_divide(order, Array(top_k, mx::uint32), stream),
            mx::argsort(order, stream)};
}

inline bool route_sort_probe(mx::Stream stream, int experts = 37, int rows = 389,
                             int top_k = active_experts) {
    // Repeated experts within and across blocks, an unused expert and a partial final block.
    std::vector<uint32_t> raw(rows * top_k);
    std::vector<float> raw_w(rows * top_k);
    for (int i = 0; i < rows * top_k; ++i) {
        raw[i] = static_cast<uint32_t>((i * 7 + (i / 13) * 5) % (experts - 1));
        raw_w[i] = (i == 0) ? -0.0f : static_cast<float>((i * 31 + 13) % 997) / 997.0f;
    }
    const Array ids(raw.data(), {rows, top_k}, mx::uint32);
    const Array weights(raw_w.data(), {rows, top_k}, mx::float32);
    auto fast = counting_route_maps(ids, experts, stream);
    auto fast_w = counting_route_maps_weighted(ids, weights, experts, stream);
    auto flat = mx::reshape(ids, {-1}, stream);
    auto order = mx::argsort(flat, stream);
    auto ref_ids = mx::take(flat, order, 0, stream);
    auto ref_rmap = mx::floor_divide(order, Array(top_k, mx::uint32), stream);
    auto ref_inv = mx::argsort(order, stream);
    auto ref_w = mx::take(mx::reshape(weights, {-1}, stream), order, 0, stream);
    auto same = [&](const Array& a, const Array& b) {
        return mx::array_equal(mx::astype(a, mx::uint32, stream), mx::astype(b, mx::uint32, stream),
                               false, stream).item<bool>();
    };
    auto same_f32 = [&](const Array& a, const Array& b) {
        return mx::array_equal(mx::view(mx::contiguous(a, false, stream), mx::uint32, stream),
                               mx::view(mx::contiguous(b, false, stream), mx::uint32, stream),
                               false, stream).item<bool>();
    };
    return fast && fast_w &&
        same(fast->sorted_ids, ref_ids) && same(fast->row_map, ref_rmap) && same(fast->inverse, ref_inv) &&
        same(fast_w->sorted_ids, ref_ids) && same(fast_w->row_map, ref_rmap) &&
        same(fast_w->inverse, ref_inv) && same_f32(fast_w->w_sorted, ref_w);
}

inline bool route_sort_qualified(int experts) {
    const auto qualify = [](int experts, int rows, int top_k) {
        try {
            glm_prefill_phases::ScopedPause pause;
            return route_sort_probe(vf::new_stream(mx::default_device()), experts, rows, top_k);
        } catch (const std::exception& error) {
            std::fprintf(stderr, "vesperforge: GLM prefill route sort probe failed: %s\n",
                         error.what());
            return false;
        }
    };
    switch (experts) {
        case 256: {
            static const bool ok = qualify(256, 4097, 8);
            return ok;
        }
        case 288: {
            static const bool ok = qualify(288, 4097, active_experts);
            return ok;
        }
        case 384: {
            static const bool ok = qualify(384, 4097, 6);
            return ok;
        }
        case 512: {
            static const bool ok = qualify(512, 8193, 10);
            return ok;
        }
        default: {
            static const bool ok = qualify(37, 389, active_experts);
            return ok;
        }
    }
}

inline std::optional<RouteMaps> route_maps(const Array& ids, int experts) {
    if (!route_sort_requested() || !route_sort_qualified(experts)) {
        return std::nullopt;
    }
    ++usage.route_sort_calls;
    return counting_route_maps(ids, experts);
}

inline std::optional<WeightedRouteMaps> route_maps_weighted(const Array& ids, const Array& weights,
                                                            int experts) {
    if (!route_sort_requested() || !route_sort_qualified(experts)) {
        return std::nullopt;
    }
    auto result = counting_route_maps_weighted(ids, weights, experts);
    if (result) {
        ++usage.route_sort_calls;
    }
    return result;
}

inline Array mapped_gate_up(const Array& tokens, const Packed& gate, const Packed& up,
                            const Array& ids, const Array& row_map,
                            float limit = clamped_limit, mx::StreamOrDevice stream = {}, int group = 64) {
    static const auto scan = vf::metal_kernel(
        "vf_glm_prefill_moe_tiles", {"idx", "params"}, {"tiles", "tile_count"},
        omlx_moe::scan_source, omlx_moe::scan_header);
    static const auto project = vf::metal_kernel(
        "vf_glm_prefill_moe_gate_up",
        {"x", "gate", "gate_scales", "gate_biases", "up", "up_scales", "up_biases",
         "tiles", "tile_count", "params", "row_map", "lim"},
        {"y"},
        flash_prefill_moe::grouped_source(omlx_moe::clamped_gate_up_source), flash_prefill_moe::metal_header());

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
        {{"T", x.dtype()}, {"GS", group}}, std::nullopt, false, stream)[0];
}

// Sorted NAX gather schedules (oMLX m5_gather_qmm_nax): mean rows per expert
// and K pick the schedule, tile height, K step, grid layout and threadgroup
// padding. GLM-5.3 at 4,096 cohort rows routes 32,768 rows over 288 experts
// (113.8 per expert), which takes 128-row segmented tiles with 128-deep K steps.
struct Plan {
    int sched; // 0: segmented (seg), 1: double-buffered 64-deep (db), 2/3: single-buffered pipelined 16-row SG (sb)
    int bm;
    int bk;
    int gx;
    int pad;
    bool operator==(const Plan&) const = default;
};

inline constexpr int seg_gx = 32;
inline constexpr Plan seg128{0, 128, 128, seg_gx, 8192};
inline constexpr Plan seg96{0, 96, 128, seg_gx, 0};
inline constexpr Plan seg64{0, 64, 128, seg_gx, 0};
inline constexpr Plan db32{1, 32, 64, 4, 0};
inline constexpr Plan sb64{2, 64, 128, 4, 0};

inline constexpr bool dense_enough(int routes, int experts) {
    // Below four routes per expert, stock MLX can select a different reduction.
    return experts > 0 && routes / 4 >= experts;
}

// Both projections use the same measured tile so they can share the scan.
inline constexpr std::optional<Plan> measured_tile(int density, int bits) {
    if (density < 4) {
        return std::nullopt;
    }
    if ((bits == 4 && (density == 4 || (density >= 16 && density <= 32))) ||
        (bits == 8 && density <= 32)) {
        return sb64;
    }
    if (bits == 3 && density >= 16 && density < 32) {
        return db32;
    }
    if (bits < 4 && density < 64) {
        return sb64;
    }
    return std::nullopt;
}

// The paired plans below match stock MLX at the full routed geometry.
inline constexpr std::optional<Plan> measured_pair(int routes, int experts, int bits,
                                                   bool rotated = false) {
    if (experts == 288 && bits == 2 &&
        (routes == 6144 * active_experts || routes == 8192 * active_experts)) {
        return seg64;
    }
    if (bits == 3 && routes == 8192 * active_experts) {
        if (experts == 288) {
            return seg64;
        }
        if (experts == 256) {
            return sb64;
        }
    }
    if (!rotated && (experts == 256 || experts == 288) && (bits == 2 || bits == 3) &&
        routes % active_experts == 0 &&
        routes >= 4097 * active_experts && routes <= 8192 * active_experts) {
        return seg64;
    }
    return std::nullopt;
}

struct NativeMixedBand {
    int first_row;
    int last_row;
    int experts;
    int gate_bits;
    int down_bits;
    bool rotated;

    constexpr bool matches_bank(int count, Quant gate, Quant down) const {
        return count == experts && gate.group_size == 64 && down.group_size == 64 &&
               gate.bits == gate_bits && down.bits == down_bits;
    }
};

// These inclusive ranges use the same sb64 plan for both projections.
inline constexpr std::array native_mixed_bands{
    NativeMixedBand{1024, 8192, 288, 2, 3, true},
    NativeMixedBand{256, 1024, 256, 2, 3, false},
    NativeMixedBand{256, 8192, 256, 2, 3, true},
    NativeMixedBand{256, 8192, 288, 2, 4, false},
    NativeMixedBand{256, 8192, 288, 2, 4, true},
    NativeMixedBand{256, 8192, 256, 2, 4, false},
    NativeMixedBand{256, 1024, 256, 2, 4, true},
    NativeMixedBand{256, 1024, 288, 3, 4, false},
    NativeMixedBand{4096, 8192, 288, 3, 4, false},
    NativeMixedBand{256, 1024, 288, 3, 4, true},
    NativeMixedBand{1024, 4096, 288, 3, 4, true},
    NativeMixedBand{4096, 8192, 288, 3, 4, true},
    NativeMixedBand{256, 1024, 256, 3, 4, false},
    NativeMixedBand{256, 1024, 256, 3, 4, true},
    NativeMixedBand{256, 1024, 288, 3, 6, false},
    NativeMixedBand{1024, 4096, 288, 3, 6, false},
    NativeMixedBand{4096, 8192, 288, 3, 6, false},
    NativeMixedBand{256, 1024, 288, 3, 6, true},
    NativeMixedBand{1024, 4096, 288, 3, 6, true},
    NativeMixedBand{4096, 8192, 288, 3, 6, true},
    NativeMixedBand{256, 1024, 256, 3, 6, false},
    NativeMixedBand{1024, 4096, 256, 3, 6, false},
    NativeMixedBand{256, 1024, 256, 3, 6, true},
    NativeMixedBand{256, 1024, 288, 4, 6, false},
    NativeMixedBand{256, 1024, 288, 4, 6, true},
    NativeMixedBand{256, 1024, 256, 4, 6, false},
    NativeMixedBand{256, 1024, 256, 4, 6, true},
    NativeMixedBand{256, 1024, 288, 5, 6, false},
    NativeMixedBand{256, 1024, 288, 5, 6, true},
    NativeMixedBand{256, 1024, 256, 5, 6, true},
};

inline constexpr std::optional<Plan> measured_native_mixed(int rows, int experts,
                                                           Quant gate, Quant down, bool rotated) {
    if (experts == 288 && gate.group_size == 64 && down.group_size == 64 &&
        gate.bits == 2 && down.bits == 3 && rows >= 256 && rows <= (rotated ? 256 : 8192)) {
        return sb64;
    }
    for (const auto& band : native_mixed_bands) {
        if (band.matches_bank(experts, gate, down) && band.rotated == rotated &&
            rows >= band.first_row && rows <= band.last_row) {
            return sb64;
        }
    }
    return std::nullopt;
}

struct TilesForPair {
    Plan gate;
    Plan down;
};

inline constexpr int gguf_intermediate = 1536;

struct MeasuredGgufTile {
    int rows;
    int experts;
    int group;
    int gate_bits;
    int down_bits;
    TilesForPair tiles;
    int last_row = rows;
};

// These entries cover measured BF16 GGUF banks on a 20-core GPU.
// Row ranges include both endpoints.
inline constexpr std::array measured_gguf_tile_table{
    MeasuredGgufTile{256, 256, 32, 3, 4, {sb64, sb64}},
    MeasuredGgufTile{512, 256, 32, 3, 4, {sb64, sb64}},
    MeasuredGgufTile{1024, 256, 32, 3, 4, {sb64, sb64}},
    MeasuredGgufTile{2048, 256, 32, 3, 4, {sb64, sb64}},
    MeasuredGgufTile{256, 256, 32, 3, 6, {sb64, sb64}},
    MeasuredGgufTile{512, 256, 32, 3, 6, {sb64, sb64}},
    MeasuredGgufTile{1024, 256, 32, 3, 6, {sb64, sb64}},
    MeasuredGgufTile{2048, 256, 32, 3, 6, {sb64, db32}},
    MeasuredGgufTile{4096, 256, 32, 3, 6, {sb64, sb64}},
    MeasuredGgufTile{256, 256, 32, 4, 6, {sb64, sb64}},
    MeasuredGgufTile{512, 256, 32, 4, 6, {sb64, sb64}},
    MeasuredGgufTile{1024, 256, 32, 4, 6, {sb64, sb64}},
    MeasuredGgufTile{256, 288, 32, 3, 6, {db32, db32}},
    MeasuredGgufTile{512, 288, 32, 3, 6, {sb64, sb64}},
    MeasuredGgufTile{1024, 288, 32, 3, 6, {sb64, db32}},
    MeasuredGgufTile{2048, 288, 32, 3, 6, {sb64, sb64}},
    MeasuredGgufTile{512, 288, 32, 4, 6, {sb64, sb64}},
    MeasuredGgufTile{1024, 288, 32, 4, 6, {sb64, sb64}},

    MeasuredGgufTile{257, 256, 32, 3, 4, {sb64, sb64}, 511},
    MeasuredGgufTile{513, 256, 32, 3, 4, {sb64, sb64}, 1023},
    MeasuredGgufTile{257, 256, 32, 3, 6, {sb64, db32}, 511},
    MeasuredGgufTile{513, 256, 32, 3, 6, {sb64, sb64}, 1023},
    MeasuredGgufTile{1025, 256, 32, 3, 6, {sb64, db32}, 2047},
    MeasuredGgufTile{513, 256, 32, 4, 6, {sb64, sb64}, 1023},

    MeasuredGgufTile{257, 288, 32, 3, 6, {sb64, sb64}, 511},
    MeasuredGgufTile{513, 288, 32, 3, 6, {sb64, sb64}, 1023},
    MeasuredGgufTile{1025, 288, 32, 3, 6, {sb64, sb64}, 2047},
    MeasuredGgufTile{2049, 288, 32, 3, 6, {db32, db32}, 4095},
    MeasuredGgufTile{257, 288, 32, 4, 6, {sb64, sb64}, 511},
    MeasuredGgufTile{513, 288, 32, 4, 6, {sb64, sb64}, 1023},
    MeasuredGgufTile{257, 288, 32, 3, 4, {sb64, sb64}, 511},
    MeasuredGgufTile{513, 288, 32, 3, 4, {sb64, sb64}, 1023},
    MeasuredGgufTile{1025, 288, 32, 3, 4, {sb64, sb64}, 2047},
    MeasuredGgufTile{2049, 288, 32, 3, 4, {db32, db32}, 4095},
    MeasuredGgufTile{256, 288, 32, 3, 4, {sb64, sb64}},
    MeasuredGgufTile{512, 288, 32, 3, 4, {db32, db32}},
    MeasuredGgufTile{1024, 288, 32, 3, 4, {sb64, sb64}},
    MeasuredGgufTile{2048, 288, 32, 3, 4, {db32, db32}},
    MeasuredGgufTile{4096, 288, 32, 3, 4, {sb64, sb64}},
    MeasuredGgufTile{257, 256, 32, 2, 4, {sb64, db32}, 511},
    MeasuredGgufTile{513, 256, 32, 2, 4, {sb64, db32}, 1023},
    MeasuredGgufTile{1025, 256, 32, 2, 4, {sb64, db32}, 2047},
    MeasuredGgufTile{2049, 256, 32, 2, 4, {sb64, db32}, 4095},
    MeasuredGgufTile{256, 256, 32, 2, 4, {db32, db32}},
    MeasuredGgufTile{512, 256, 32, 2, 4, {sb64, sb64}},
    MeasuredGgufTile{1024, 256, 32, 2, 4, {sb64, db32}},
    MeasuredGgufTile{2048, 256, 32, 2, 4, {sb64, sb64}},
    MeasuredGgufTile{4096, 256, 32, 2, 4, {sb64, db32}},
    MeasuredGgufTile{257, 288, 32, 2, 4, {sb64, sb64}, 511},
    MeasuredGgufTile{513, 288, 32, 2, 4, {sb64, sb64}, 1023},
    MeasuredGgufTile{1025, 288, 32, 2, 4, {db32, db32}, 2047},
    MeasuredGgufTile{2049, 288, 32, 2, 4, {sb64, db32}, 4095},
    MeasuredGgufTile{256, 288, 32, 2, 4, {sb64, sb64}},
    MeasuredGgufTile{512, 288, 32, 2, 4, {sb64, sb64}},
    MeasuredGgufTile{1024, 288, 32, 2, 4, {sb64, db32}},
    MeasuredGgufTile{2048, 288, 32, 2, 4, {sb64, db32}},
    MeasuredGgufTile{4096, 288, 32, 2, 4, {sb64, sb64}},
    MeasuredGgufTile{513, 256, 32, 4, 4, {sb64, sb64}, 1023},
    MeasuredGgufTile{1024, 256, 32, 4, 4, {sb64, sb64}},
    MeasuredGgufTile{257, 288, 64, 3, 4, {sb64, sb64}, 511},
    MeasuredGgufTile{512, 288, 64, 3, 4, {sb64, sb64}},
    MeasuredGgufTile{513, 288, 64, 3, 4, {sb64, sb64}, 1023},
    MeasuredGgufTile{1024, 288, 64, 3, 4, {sb64, db32}},
    MeasuredGgufTile{257, 288, 64, 3, 6, {sb64, sb64}, 511},
    MeasuredGgufTile{512, 288, 64, 3, 6, {sb64, db32}},
    MeasuredGgufTile{513, 288, 64, 3, 6, {sb64, db32}, 1023},
    MeasuredGgufTile{1024, 288, 64, 3, 6, {sb64, sb64}},
    MeasuredGgufTile{257, 288, 64, 4, 6, {sb64, sb64}, 511},
    MeasuredGgufTile{512, 288, 64, 4, 6, {sb64, sb64}},
    MeasuredGgufTile{513, 288, 64, 4, 6, {sb64, sb64}, 1023},
    MeasuredGgufTile{1024, 288, 64, 4, 6, {sb64, sb64}},
    MeasuredGgufTile{257, 256, 64, 3, 4, {sb64, db32}, 511},
    MeasuredGgufTile{512, 256, 64, 3, 4, {sb64, db32}},
    MeasuredGgufTile{513, 256, 64, 3, 4, {sb64, sb64}, 1023},
    MeasuredGgufTile{1024, 256, 64, 3, 4, {db32, db32}},
    MeasuredGgufTile{257, 256, 64, 3, 6, {sb64, sb64}, 511},
    MeasuredGgufTile{512, 256, 64, 3, 6, {sb64, sb64}},
    MeasuredGgufTile{513, 256, 64, 3, 6, {sb64, sb64}, 1023},
    MeasuredGgufTile{1024, 256, 64, 3, 6, {db32, db32}},
    MeasuredGgufTile{257, 256, 64, 4, 6, {sb64, sb64}, 511},
    MeasuredGgufTile{512, 256, 64, 4, 6, {sb64, sb64}},
    MeasuredGgufTile{513, 256, 64, 4, 6, {sb64, sb64}, 1023},
    MeasuredGgufTile{1024, 256, 64, 4, 6, {sb64, sb64}},
    MeasuredGgufTile{257, 288, 32, 4, 4, {sb64, sb64}, 511},
    MeasuredGgufTile{512, 288, 32, 4, 4, {sb64, sb64}},
    MeasuredGgufTile{513, 288, 32, 4, 4, {sb64, sb64}, 1023},
    MeasuredGgufTile{1024, 288, 32, 4, 4, {sb64, sb64}},
    MeasuredGgufTile{257, 288, 32, 5, 5, {sb64, sb64}, 511},
    MeasuredGgufTile{512, 288, 32, 5, 5, {sb64, sb64}},
    MeasuredGgufTile{513, 288, 32, 5, 5, {sb64, sb64}, 1023},
    MeasuredGgufTile{1024, 288, 32, 5, 5, {sb64, sb64}},
    MeasuredGgufTile{257, 288, 32, 6, 6, {sb64, sb64}, 511},
    MeasuredGgufTile{512, 288, 32, 6, 6, {sb64, sb64}},
    MeasuredGgufTile{513, 288, 32, 6, 6, {sb64, sb64}, 1023},
    MeasuredGgufTile{1024, 288, 32, 6, 6, {sb64, sb64}},
    MeasuredGgufTile{513, 288, 32, 8, 8, {sb64, sb64}, 1023},
    MeasuredGgufTile{513, 256, 32, 5, 5, {sb64, sb64}, 1023},
    MeasuredGgufTile{513, 256, 32, 6, 6, {sb64, sb64}, 1023},
    MeasuredGgufTile{513, 256, 32, 8, 8, {sb64, sb64}, 1023},

    MeasuredGgufTile{256, 256, 32, 2, 2, {sb64, sb64}},
    MeasuredGgufTile{257, 256, 32, 2, 2, {sb64, sb64}, 512},
    MeasuredGgufTile{513, 256, 32, 2, 2, {sb64, sb64}, 1023},
    MeasuredGgufTile{1024, 256, 32, 2, 2, {sb64, sb64}},
    MeasuredGgufTile{1025, 256, 32, 2, 2, {sb64, sb64}, 2047},
    MeasuredGgufTile{256, 288, 32, 2, 2, {sb64, sb64}},
    MeasuredGgufTile{257, 288, 32, 2, 2, {sb64, sb64}, 512},
    MeasuredGgufTile{513, 288, 32, 2, 2, {sb64, sb64}, 1023},
    MeasuredGgufTile{1024, 288, 32, 2, 2, {sb64, sb64}},
    MeasuredGgufTile{1025, 288, 32, 2, 2, {sb64, sb64}, 2047},
    MeasuredGgufTile{2048, 288, 32, 2, 2, {sb64, sb64}},
    MeasuredGgufTile{257, 256, 32, 3, 3, {sb64, sb64}, 512},
    MeasuredGgufTile{513, 256, 32, 3, 3, {sb64, sb64}, 1023},
    MeasuredGgufTile{1024, 256, 32, 3, 3, {sb64, sb64}},
    MeasuredGgufTile{1025, 256, 32, 3, 3, {sb64, sb64}, 2047},
    MeasuredGgufTile{256, 288, 32, 3, 3, {sb64, sb64}},
    MeasuredGgufTile{257, 288, 32, 3, 3, {sb64, sb64}, 512},
    MeasuredGgufTile{513, 288, 32, 3, 3, {sb64, sb64}, 1023},
    MeasuredGgufTile{1024, 288, 32, 3, 3, {sb64, sb64}},
    MeasuredGgufTile{1025, 288, 32, 3, 3, {sb64, sb64}, 2047},
    MeasuredGgufTile{2048, 288, 32, 3, 3, {sb64, sb64}},
    MeasuredGgufTile{2049, 288, 32, 3, 3, {sb64, sb64}, 4095},
    MeasuredGgufTile{4096, 288, 32, 3, 3, {sb64, sb64}},
    MeasuredGgufTile{256, 256, 32, 2, 3, {sb64, sb64}},
    MeasuredGgufTile{257, 256, 32, 2, 3, {sb64, sb64}, 512},
    MeasuredGgufTile{513, 256, 32, 2, 3, {sb64, sb64}, 1023},
    MeasuredGgufTile{1024, 256, 32, 2, 3, {sb64, sb64}},
    MeasuredGgufTile{1025, 256, 32, 2, 3, {sb64, sb64}, 2047},
    MeasuredGgufTile{257, 288, 32, 2, 3, {sb64, sb64}, 512},
    MeasuredGgufTile{513, 288, 32, 2, 3, {sb64, sb64}, 1023},
    MeasuredGgufTile{1024, 288, 32, 2, 3, {sb64, sb64}},
    MeasuredGgufTile{1025, 288, 32, 2, 3, {sb64, sb64}, 2047},
    MeasuredGgufTile{2048, 288, 32, 2, 3, {sb64, sb64}},
    MeasuredGgufTile{2049, 288, 32, 2, 3, {sb64, sb64}, 4095},
    MeasuredGgufTile{4096, 288, 32, 2, 3, {sb64, sb64}},
    MeasuredGgufTile{256, 256, 32, 5, 6, {sb64, sb64}},
    MeasuredGgufTile{257, 256, 32, 5, 6, {sb64, sb64}, 512},
    MeasuredGgufTile{513, 256, 32, 5, 6, {sb64, sb64}, 1023},
    MeasuredGgufTile{1024, 256, 32, 5, 6, {sb64, sb64}},
};

inline constexpr std::optional<TilesForPair> measured_gguf_tiles(
    int rows, int experts, Quant gate, Quant down) {
    if (gate.group_size != down.group_size || (gate.group_size == 64 && gate.bits == down.bits)) {
        return std::nullopt;
    }
    for (const auto& cell : measured_gguf_tile_table) {
        if (rows >= cell.rows && rows <= cell.last_row &&
            cell.experts == experts && cell.group == gate.group_size &&
            cell.gate_bits == gate.bits && cell.down_bits == down.bits) {
            return cell.tiles;
        }
    }
    return std::nullopt;
}

inline int gpu_cores() {
    return mx::is_available(mx::Device::gpu) ? glm_kda_prefill::gpu_core_count() : 0;
}

inline constexpr Plan cap_tile_rows(Plan plan, int cores) {
    if (cores > 0 && cores < 60 && plan.bm > 64) {
        plan.bm = 64;
        plan.pad = 0;
    }
    return plan;
}

inline Plan uncapped_plan_for(int routes, int experts, int k, int n) {
    if (k % 64 || n % 64) {
        return {0, 64, 64, 0, 0};
    }
    const double per_expert = static_cast<double>(routes) / std::max(1, experts);
    if (per_expert < 36 || (k < 1024 && per_expert < 120)) {
        return {1, 64, 64, 0, 0};
    }
    if (k < 1024) {
        return {0, 96, 128, seg_gx, 0};
    }
    if (per_expert < 48) {
        return {1, 64, 64, seg_gx, 0};
    }
    if (per_expert < 96) {
        return {1, 96, 64, seg_gx, 0};
    }
    return seg128;
}

inline Plan plan_for(int routes, int experts, int k, int n) {
    return cap_tile_rows(uncapped_plan_for(routes, experts, k, n), gpu_cores());
}

inline Plan gate_up_plan_for(int routes, int experts, int k, int n) {
    const auto stock = uncapped_plan_for(routes, experts, k, n);
    if (stock != seg128 && k == hidden && n == 2 * intermediate &&
        routes >= 80 * experts) {
        return cap_tile_rows(seg96, gpu_cores());
    }
    return cap_tile_rows(stock, gpu_cores());
}

inline Plan down_plan_for(int routes, int experts, int k, int n, Quant quant) {
    const auto stock = uncapped_plan_for(routes, experts, k, n);
    if (stock != seg128 && k == intermediate && n == hidden &&
        valid_group(quant.group_size) && quant.bits >= 4 && valid_bits(quant.bits) &&
        routes >= 80 * experts) {
        return cap_tile_rows(seg96, gpu_cores());
    }
    return cap_tile_rows(stock, gpu_cores());
}

inline bool seg_requested() {
    return env_flag("VESPERFORGE_GLM_PREFILL_MOE_SEG", true);
}

inline const std::string& seg_header() {
    static const std::string header = [] {
        Dl_info info{};
        if (!dladdr(reinterpret_cast<const void*>(&mx::default_device), &info)) {
            throw std::runtime_error("Cannot locate linked MLX Metal headers");
        }
        const auto include =
            std::filesystem::path(info.dli_fname).parent_path().parent_path() / "include";
        std::unordered_set<std::string> seen{
            "mlx/backend/metal/kernels/utils.h", "mlx/backend/metal/kernels/bf16.h",
            "mlx/backend/metal/kernels/bf16_math.h", "mlx/backend/metal/kernels/complex.h",
            "mlx/backend/metal/kernels/defines.h", "mlx/backend/metal/kernels/logging.h",
        };
        std::string source;
        for (const auto* name : {"mlx/backend/metal/kernels/steel/gemm/nax.h",
                                 "mlx/backend/metal/kernels/unary_ops.h",
                                 "mlx/backend/metal/kernels/binary_ops.h"}) {
            flash_prefill_moe::append_mlx_header(source, include, name, seen);
        }
        return source + omlx_moe::seg::header;
    }();
    return header;
}

// Expert-major (row_start, expert, rows, 0) tiles of at most plan.bm sorted
// rows of one expert. Projections with the same row tile share a list.
struct Tiles {
    Array tiles;
    Array count;
    int max_tiles;
    Plan plan;
};

inline Tiles scan_tiles(const Array& sorted_ids, int experts, Plan plan,
                        mx::StreamOrDevice stream = {}) {
    static const auto scan = vf::metal_kernel(
        "vf_glm_prefill_moe_tiles", {"idx", "params"}, {"tiles", "tile_count"},
        omlx_moe::scan_source, omlx_moe::scan_header);
    const int routes = sorted_ids.shape(0);
    const int max_tiles = (routes + plan.bm - 1) / plan.bm + std::min(experts, routes);
    auto out = scan(
        {sorted_ids, Array({routes, experts, max_tiles})},
        {{max_tiles * 4}, {1}}, {mx::uint32, mx::uint32}, {1024, 1, 1}, {1024, 1, 1},
        {{"BM", plan.bm}, {"MAXE", experts}}, std::nullopt, false, stream);
    return {std::move(out[0]), std::move(out[1]), max_tiles, plan};
}

inline Tiles down_tiles_for(const Array& sorted_ids, int experts, const Tiles& gate_tiles,
                            Plan down_plan) {
    if (down_plan.bm == gate_tiles.plan.bm) {
        return {gate_tiles.tiles, gate_tiles.count, gate_tiles.max_tiles, down_plan};
    }
    return scan_tiles(sorted_ids, experts, down_plan);
}

inline constexpr int seg_wm(int bm, int sched = 0) {
    return bm / ((bm <= 32 || sched == 2 || sched == 3) ? 16 : 32);
}

inline std::tuple<int, int, int> seg_grid(const Tiles& tiles, int n) {
    const int n_cols = (n + 63) / 64;
    const auto& plan = tiles.plan;
    const int wm = seg_wm(plan.bm, plan.sched);
    if (plan.gx) {
        const int groups = (tiles.max_tiles + plan.gx - 1) / plan.gx;
        return {plan.gx * 32, groups * n_cols * 2, wm};
    }
    return {n_cols * 32, tiles.max_tiles * 2, wm};
}

// Clamped SwiGLU of the split gate/up projections, sorted rows read through
// row_map, on tiles.plan's schedule.
inline Array seg_gate_up(const Array& tokens, const Packed& gate, const Packed& up,
                         const Array& row_map, const Tiles& tiles, int routes, int group_size,
                         int bits, float limit = clamped_limit, mx::StreamOrDevice stream = {}) {
    static const auto project = vf::metal_kernel(
        "vf_glm_prefill_moe_seg_gate_up",
        {"x", "w", "scales", "biases", "wu", "su", "bu", "tiles", "tile_count", "params",
         "lim", "rmap"},
        {"y"}, omlx_moe::seg::split_act_source(), seg_header());
    const auto& plan = tiles.plan;
    const int half_n = gate.weight.shape(1);
    const int n = half_n * 2;
    const int k = tokens.shape(-1);
    const auto [gx, gy, gz] = seg_grid(tiles, n);
    return project(
        {tokens, gate.weight, gate.scales, gate.biases, up.weight, up.scales, up.biases,
         tiles.tiles, tiles.count, Array({n, k}), mx::reshape(Array(limit, tokens.dtype()), {1}, stream),
         row_map},
        {{routes, 1, half_n}}, {tokens.dtype()}, {gx, gy, gz}, {32, 2, seg_wm(plan.bm, plan.sched)},
        {{"T", tokens.dtype()}, {"GS", group_size}, {"BITS", bits}, {"SCHED", plan.sched},
         {"EPI", 2}, {"ALIGN_K", k % plan.bk == 0}, {"BM", plan.bm}, {"BK", plan.bk},
         {"GX", plan.gx}, {"PAD", plan.pad}},
        std::nullopt, false, stream)[0];
}

// Sorted down projection [routes, 1, K] x expert [N, K]^T on tiles.plan's schedule.
inline Array seg_down(const Array& activated, const Packed& down, const Tiles& tiles,
                      int group_size, int bits, mx::StreamOrDevice stream = {}) {
    static const auto project = vf::metal_kernel(
        "vf_glm_prefill_moe_seg_down",
        {"x", "w", "scales", "biases", "tiles", "tile_count", "params"},
        {"y"}, omlx_moe::seg::plain_source, seg_header());
    const auto& plan = tiles.plan;
    const int routes = activated.shape(0);
    const int n = down.weight.shape(1);
    const int k = activated.shape(-1);
    const auto [gx, gy, gz] = seg_grid(tiles, n);
    return project(
        {mx::contiguous(activated, false, stream), down.weight, down.scales, down.biases,
         tiles.tiles, tiles.count, Array({n, k})},
        {{routes, 1, n}}, {activated.dtype()}, {gx, gy, gz}, {32, 2, seg_wm(plan.bm, plan.sched)},
        {{"T", activated.dtype()}, {"GS", group_size}, {"BITS", bits}, {"SCHED", plan.sched},
         {"ALIGN_N", n % 64 == 0}, {"ALIGN_K", k % plan.bk == 0}, {"BM", plan.bm},
         {"BK", plan.bk}, {"GX", plan.gx}, {"PAD", plan.pad}},
        std::nullopt, false, stream)[0];
}

inline Array weighted_sum(const Array& down, const Array& inverse, const Array& weights,
                          mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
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

inline bool can_use_weighted_sum_add(const Array& down, const Array& inverse,
                                     const Array& weights, const Array& shared_out) {
    if (!weighted_sum_add_enabled() || mx::default_device() != mx::Device::gpu) {
        return false;
    }
    if ((down.dtype() != mx::bfloat16 && down.dtype() != mx::float16) ||
        shared_out.dtype() != down.dtype() ||
        weights.ndim() != 2 || shared_out.ndim() != 2 || down.ndim() < 2) {
        return false;
    }
    const int rows = weights.shape(0);
    const int top_k = weights.shape(1);
    const int width = down.shape(-1);
    if (rows <= 0 || top_k <= 0 || width <= 0 || (width % 8) != 0 ||
        shared_out.shape(0) != rows || shared_out.shape(1) != width) {
        return false;
    }
    const size_t routes = static_cast<size_t>(rows) * static_cast<size_t>(top_k);
    if (inverse.size() != routes || down.size() != routes * static_cast<size_t>(width) ||
        down.size() < 8 || inverse.size() < 8 || weights.size() < 8 || shared_out.size() < 8) {
        return false;
    }
    const int64_t vec_cols = static_cast<int64_t>(width) / 8LL;
    const int64_t tg = std::min<int64_t>(vec_cols, 128LL);
    const int64_t grid_x = tg > 0 ? ((vec_cols + tg - 1LL) / tg) * tg : 0;
    return grid_x > 0 && grid_x <= std::numeric_limits<int>::max();
}

inline Array weighted_sum_add(const Array& down, const Array& inverse, const Array& weights,
                              const Array& shared_out, mx::StreamOrDevice stream = {}) {
    const int rows = weights.shape(0);
    const int top_k = weights.shape(1);
    const int width = down.shape(-1);
    if (!can_use_weighted_sum_add(down, inverse, weights, shared_out)) {
        if (mx::default_device() == mx::Device::gpu && weighted_sum_enabled() &&
            (down.dtype() == mx::bfloat16 || down.dtype() == mx::float16) &&
            width > 0 && (width % 8) == 0) {
            return mx::add(weighted_sum(down, inverse, weights, stream), shared_out, stream);
        }
        auto unsorted = mx::reshape(mx::take(down, inverse, 0, stream), {rows, top_k, width}, stream);
        auto ws = mx::astype(
            mx::sum(mx::multiply(mx::astype(unsorted, mx::float32, stream),
                                 mx::expand_dims(mx::astype(weights, mx::float32, stream), -1, stream),
                                 stream),
                    1, false, stream),
            down.dtype(), stream);
        return mx::add(ws, shared_out, stream);
    }
    static const auto kernel = vf::metal_kernel(
        "vf_glm_prefill_moe_weighted_sum_add", {"down", "inv", "weights", "shared"}, {"out"},
        R"metal(
        const uint vec_col = thread_position_in_grid.x;
        const uint token = thread_position_in_grid.y;
        const uint lid = thread_position_in_threadgroup.x;
        const uint tpg = threads_per_threadgroup.x;
        const uint col = vec_col * 8u;
        threadgroup uint s_idx[K];
        threadgroup float s_w[K];
        for (uint k = lid; k < uint(K); k += tpg) {
            const size_t base = size_t(token) * size_t(K) + size_t(k);
            s_idx[k] = inv[base];
            s_w[k] = weights[base];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (col < uint(H)) {
            #pragma clang fp contract(off)
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (int k = 0; k < K; ++k) {
                const vec<T, 8> v = *(const device vec<T, 8>*)(
                    down + size_t(s_idx[k]) * size_t(H) + size_t(col));
                const float w = s_w[k];
                for (int j = 0; j < 8; ++j) {
                    const float prod = float(v[j]) * w + 0.0f;
                    acc[j] = prod + acc[j];
                }
            }
            const vec<T, 8> s = *(const device vec<T, 8>*)(
                shared + size_t(token) * size_t(H) + size_t(col));
            vec<T, 8> res;
            for (int j = 0; j < 8; ++j) {
                res[j] = static_cast<T>(acc[j]) + s[j];
            }
            *(device vec<T, 8>*)(out + size_t(token) * size_t(H) + size_t(col)) = res;
        }
        )metal",
        "", true, false);
    auto inv = inverse.dtype() == mx::uint32 ? inverse : mx::astype(inverse, mx::uint32, stream);
    auto w = weights.dtype() == mx::float32 ? weights : mx::astype(weights, mx::float32, stream);
    const int vec_cols = width / 8;
    const int tg = std::min(vec_cols, 128);
    const int grid_x = ((vec_cols + tg - 1) / tg) * tg;
    ++usage.weighted_sum_add_calls;
    return kernel(
        {down, inv, w, shared_out}, {{rows, width}}, {down.dtype()},
        {grid_x, rows, 1}, {tg, 1, 1}, {{"T", down.dtype()}, {"H", width}, {"K", top_k}},
        std::nullopt, false, stream)[0];
}

inline Array reference_gate_up(const Array& tokens, const Packed& gate, const Packed& up,
                               const Array& ids, const Array& row_map,
                               float limit = clamped_limit, mx::StreamOrDevice stream = {},
                               int group = 64, int bits = 4) {
    auto sorted = mx::expand_dims(mx::take(tokens, row_map, 0, stream), 1, stream);
    auto qmm = [&](const Packed& packed) {
        return mx::gather_qmm(sorted, packed.weight, packed.scales, packed.biases, std::nullopt,
                              ids, true, group, bits, "affine", std::nullopt, true, stream);
    };
    return clamped_swiglu(qmm(gate), qmm(up), limit, stream);
}

inline bool exact_probe(mx::Stream stream, int group = 64) {
    constexpr int experts = 8;
    constexpr int token_rows = 97;
    constexpr int probe_k = 256;
    constexpr int probe_n = 128;
    auto pack = [&](uint32_t basis) {
        auto words = mx::arange(experts * probe_n * (probe_k / 8), mx::uint32, stream);
        words = mx::multiply(words, Array(1664525u), stream);
        words = mx::add(words, Array(basis), stream);
        auto groups = mx::arange(experts * probe_n * (probe_k / group), mx::int32, stream);
        groups = mx::astype(mx::remainder(groups, Array(31), stream), mx::float32, stream);
        auto scale = mx::multiply(mx::add(groups, Array(1.0f), stream), Array(0.008f), stream);
        auto bias = mx::multiply(scale, Array(-7.5f), stream);
        return std::array{
            mx::reshape(words, {experts, probe_n, probe_k / 8}, stream),
            mx::reshape(mx::astype(scale, mx::bfloat16, stream),
                        {experts, probe_n, probe_k / group}, stream),
            mx::reshape(mx::astype(bias, mx::bfloat16, stream),
                        {experts, probe_n, probe_k / group}, stream)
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
    auto actual = mapped_gate_up(x, packed_gate, packed_up, ids, row_map, clamped_limit, stream, group);
    auto expected = reference_gate_up(x, packed_gate, packed_up, ids, row_map, clamped_limit, stream, group);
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

inline bool available(int group = 64) {
    if (!gate_up_requested() || !valid_group(group)) {
        return false;
    }
    const auto probe = [](int gs) {
        try {
            glm_prefill_phases::ScopedPause pause;
            return exact_probe(vf::new_stream(mx::default_device()), gs);
        } catch (const std::exception&) {
            return false;
        }
    };
    bool passed;
    if (group == 32) {
        static const bool ready32 = probe(32);
        passed = ready32;
    } else if (group == 128) {
        static const bool ready128 = probe(128);
        passed = ready128;
    } else {
        static const bool ready64 = probe(64);
        passed = ready64;
    }
    usage.probe_passed = passed;
    return passed;
}

// Bitwise probe of the shared-tile schedule against the stock operators: the
// split clamped SwiGLU against reference_gate_up and the down projection
// against stock sorted gather_qmm, on expert runs that cover an empty expert,
// runs longer than one 128-row tile, partial tiles and scrambled token rows.
inline bool seg_probe(Plan plan, mx::Stream stream, int group = 64, int bits = 4) {
    constexpr int probe_k = 512;
    constexpr int probe_n = 128;
    constexpr int token_rows = 211;
    constexpr std::array counts{70, 0, 5, 33, 64, 17, 140, 11, 129, 3};
    constexpr int experts = counts.size();
    auto pack = [&](int n, int k, uint32_t basis) {
        const int packed_cols = k * bits / 32;
        auto words = mx::arange(experts * n * packed_cols, mx::uint32, stream);
        words = mx::add(mx::multiply(words, Array(1664525u), stream), Array(basis), stream);
        auto groups = mx::arange(experts * n * (k / group), mx::int32, stream);
        groups = mx::astype(mx::remainder(groups, Array(29), stream), mx::float32, stream);
        const float step = 0.096f / static_cast<float>(1u << bits);
        auto scale = mx::multiply(mx::add(groups, Array(1.0f), stream), Array(step), stream);
        auto bias = mx::multiply(scale, Array(-0.5f * static_cast<float>((1u << bits) - 1u)), stream);
        return std::array{
            mx::reshape(words, {experts, n, packed_cols}, stream),
            mx::reshape(mx::astype(scale, mx::bfloat16, stream), {experts, n, k / group}, stream),
            mx::reshape(mx::astype(bias, mx::bfloat16, stream), {experts, n, k / group}, stream)};
    };
    const auto gate = pack(probe_n, probe_k, 33253u);
    const auto up = pack(probe_n, probe_k, 1013904223u);
    const auto down = pack(probe_n * 2, probe_n, 2654435761u);
    auto sequence = mx::arange(token_rows * probe_k, mx::float32, stream);
    auto x = mx::reshape(
        mx::astype(mx::multiply(mx::sin(mx::multiply(sequence, Array(0.0731f), stream), stream),
                                Array(2.5f), stream),
                   mx::bfloat16, stream),
        {token_rows, probe_k}, stream);
    std::vector<uint32_t> route;
    std::vector<uint32_t> rows;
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
    const auto tiles = scan_tiles(ids, experts, plan, stream);
    auto activated = seg_gate_up(x, g, u, row_map, tiles, shape[0], group, bits, clamped_limit, stream);
    auto expected = reference_gate_up(x, g, u, ids, row_map, clamped_limit, stream, group, bits);
    auto projected = seg_down(expected, d, tiles, group, bits, stream);
    auto stock = mx::gather_qmm(expected, d.weight, d.scales, d.biases, std::nullopt, ids, true,
                                group, bits, "affine", std::nullopt, true, stream);
    auto same = [&](const Array& a, const Array& b) {
        return a.shape() == b.shape() &&
            mx::array_equal(mx::view(a, mx::uint16, stream), mx::view(b, mx::uint16, stream),
                            false, stream).item<bool>();
    };
    return same(activated, expected) && same(projected, stock);
}

inline bool seg_supported_plan(Plan plan) {
    return plan == seg64 || plan == seg96 || plan == seg128 || plan == db32 || plan == sb64 ||
           (plan.sched == 1 && (plan.bm == 64 || plan.bm == 96) && plan.bk == 64 &&
            (plan.gx == 0 || plan.gx == seg_gx) && plan.pad == 0);
}

inline bool seg_available(Plan plan, int group = 64, int bits = 4) {
    if (!seg_supported_plan(plan) || !gate_up_requested() || !seg_requested() ||
        !valid_group(group) || !valid_bits(bits)) {
        return false;
    }
    using Key = std::tuple<int, int, int, int, int, int, int>;
    static std::mutex cache_mutex;
    static std::map<Key, bool> cache;
    const Key key{plan.sched, plan.bm, plan.bk, plan.gx, plan.pad, group, bits};
    {
        std::lock_guard lock(cache_mutex);
        if (const auto it = cache.find(key); it != cache.end()) {
            usage.seg_probe_passed = it->second;
            return it->second;
        }
    }
    bool passed = false;
    try {
        glm_prefill_phases::ScopedPause pause;
        passed = seg_probe(plan, vf::new_stream(mx::default_device()), group, bits);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "vesperforge: GLM prefill MoE seg probe failed: %s\n", error.what());
        passed = false;
    }
    bool result = passed;
    {
        std::lock_guard lock(cache_mutex);
        result = cache.emplace(key, passed).first->second;
    }
    usage.seg_probe_passed = result;
    return result;
}

inline std::string plan_name(Plan plan) {
    const char* prefix = plan.sched == 0 ? "seg" : (plan.sched == 1 ? "db" : "sb");
    return std::string(prefix) + std::to_string(plan.bm);
}

// Routed experts of the sorted prefill MoE. The gate/up and down projections
// use independently selected plans and share the scan when their row heights match.
template <auto down_available = seg_available>
inline std::optional<Array> routed(const Weights& weights, const std::string& prefix,
                                   const Array& tokens, const Array& ids, const Array& row_map,
                                   const oqh::Mask* down_oqh = nullptr) {
    if (tokens.ndim() != 2 || tokens.shape(0) <= 0 || !seg_requested()) {
        return std::nullopt;
    }
    const auto gate = prefix + "gate_proj";
    const auto up = prefix + "up_proj";
    const auto down = prefix + "down_proj";
    for (const auto* name : {&gate, &up, &down}) {
        if (!weights.affine(*name) || !weights.has(*name + ".weight") ||
            !weights.has(*name + ".scales") || !weights.has(*name + ".biases")) {
            return std::nullopt;
        }
    }
    const auto gq = weights.quant(gate);
    const auto uq = weights.quant(up);
    const auto dq = weights.quant(down);
    const int group = gq.group_size;
    if (!valid_bits(gq.bits) || !valid_group(group) || uq.bits != gq.bits || uq.group_size != group ||
        !valid_bits(dq.bits) || !valid_group(dq.group_size)) {
        return std::nullopt;
    }
    const Packed g{weights.get(gate + ".weight"), weights.get(gate + ".scales"),
                   weights.get(gate + ".biases")};
    const Packed u{weights.get(up + ".weight"), weights.get(up + ".scales"),
                   weights.get(up + ".biases")};
    const Packed d{weights.get(down + ".weight"), weights.get(down + ".scales"),
                   weights.get(down + ".biases")};
    const int experts = g.weight.shape(0);
    const int n = g.weight.shape(1);
    const int k = tokens.shape(1);
    const int routes = ids.shape(0);
    if (u.weight.shape(0) != experts || u.weight.shape(1) != n || routes < 8 ||
        !dense_enough(routes, experts) ||
        static_cast<uint64_t>(tokens.shape(0)) * k >= (uint64_t{1} << 32) ||
        !matches(g, experts, n, k, tokens.dtype(), group, gq.bits) ||
        !matches(u, experts, n, k, tokens.dtype(), group, uq.bits) ||
        d.weight.ndim() != 3 || d.weight.shape(0) != experts || d.weight.shape(1) % 64 != 0 ||
        !matches(d, experts, d.weight.shape(1), n, tokens.dtype(), dq.group_size, dq.bits)) {
        return std::nullopt;
    }
    auto gate_plan = gate_up_plan_for(routes, experts, k, n * 2);
    auto down_plan = down_plan_for(routes, experts, n, d.weight.shape(1), dq);
    // These choices were measured with BF16 activations and group-64 weights on a 20-core GPU.
    const bool native_geometry = group == 64 && dq.group_size == group &&
        k == hidden && n == intermediate && d.weight.shape(1) == hidden &&
        tokens.dtype() == mx::bfloat16 && experts >= 128 &&
        static_cast<int64_t>(tokens.shape(0)) * active_experts == routes && gpu_cores() == 20;
    const bool measured_geometry = native_geometry && gq.bits == dq.bits;
    // The 256-row rotated Q4 bank is faster with the stock down projection.
    if (down_oqh && measured_geometry && experts == 288 && gq.bits == 4 && tokens.shape(0) == 256) {
        return std::nullopt;
    }
    std::optional<Plan> tuned;
    if (measured_geometry) {
        tuned = measured_pair(routes, experts, gq.bits, down_oqh != nullptr);
    } else if (native_geometry && (!down_oqh || (down_oqh->block == 256 && down_oqh->cols == n))) {
        tuned = measured_native_mixed(tokens.shape(0), experts, gq, dq, down_oqh != nullptr);
    }
    const bool legacy_measured_geometry = measured_geometry && tokens.shape(0) <= 4096;
    std::optional<TilesForPair> gguf_tiles;
    // Rotated down projections use the existing dispatch.
    if (!down_oqh && n == gguf_intermediate && k == hidden && d.weight.shape(1) == hidden &&
        tokens.dtype() == mx::bfloat16 && routes == tokens.shape(0) * active_experts &&
        gpu_cores() == 20) {
        if (const auto candidate = measured_gguf_tiles(tokens.shape(0), experts, gq, dq);
            candidate && seg_available(candidate->gate, group, gq.bits) &&
            ((candidate->gate == candidate->down && gq.bits == dq.bits) ||
             down_available(candidate->down, dq.group_size, dq.bits))) {
            gguf_tiles = candidate;
        }
    }
    if ((gq.bits < 4 || dq.bits < 4) && !legacy_measured_geometry && !tuned && !gguf_tiles) {
        return std::nullopt;
    }
    if (gguf_tiles) {
        gate_plan = gguf_tiles->gate;
        down_plan = gguf_tiles->down;
    } else if (tuned) {
        if (!gate_up_requested()) {
            return std::nullopt;
        }
        gate_plan = down_plan = *tuned;
    } else if (legacy_measured_geometry) {
        if (const auto tile = measured_tile(routes / experts, gq.bits)) {
            gate_plan = down_plan = *tile;
        }
    }
    // The measured pair needs no request-time parity probe.
    if (!gguf_tiles && !tuned && !seg_available(gate_plan, group, gq.bits)) {
        ++usage.seg_fallbacks;
        return std::nullopt;
    }
    auto sorted_ids = mx::contiguous(
        ids.dtype() == mx::uint32 ? ids : mx::astype(ids, mx::uint32), false);
    auto mapped_rows = mx::contiguous(
        row_map.dtype() == mx::uint32 ? row_map : mx::astype(row_map, mx::uint32), false);
    const auto gate_tiles = scan_tiles(sorted_ids, experts, gate_plan);
    if (glm_prefill_phases::enabled()) {
        glm_prefill_phases::charge(glm_prefill_phases::moe_sort, gate_tiles.tiles, gate_tiles.count);
        glm_prefill_phases::record_moe_tiles(gate_tiles.tiles, gate_tiles.count, gate_tiles.max_tiles,
                                             gate_plan.bm, experts, plan_name(gate_plan), true);
    }
    auto activated = seg_gate_up(mx::contiguous(tokens, false), g, u, mapped_rows, gate_tiles,
                                 routes, group, gq.bits);
    glm_prefill_phases::charge(glm_prefill_phases::moe_gate_up, activated);
    ++usage.gate_up_calls;
    usage.routed_rows += routes;
    if (down_oqh) {
        activated = oqh::fwht(activated, *down_oqh);
    }
    if (!gguf_tiles && !tuned && (down_plan != gate_plan || dq.group_size != group || dq.bits != gq.bits) &&
        !down_available(down_plan, dq.group_size, dq.bits)) {
        ++usage.seg_fallbacks;
        auto down_out = weights.expert(activated, sorted_ids, down, true);
        glm_prefill_phases::charge(glm_prefill_phases::moe_down, down_out);
        return down_out;
    }
    const auto down_tiles = down_tiles_for(sorted_ids, experts, gate_tiles, down_plan);
    if (glm_prefill_phases::enabled()) {
        if (down_tiles.tiles.id() != gate_tiles.tiles.id()) {
            glm_prefill_phases::charge(glm_prefill_phases::moe_sort, down_tiles.tiles, down_tiles.count);
        }
        glm_prefill_phases::record_moe_tiles(down_tiles.tiles, down_tiles.count, down_tiles.max_tiles,
                                             down_plan.bm, experts, plan_name(down_plan), false);
    }
    ++usage.seg_calls;
    auto down_out = seg_down(activated, d, down_tiles, dq.group_size, dq.bits);
    glm_prefill_phases::charge(glm_prefill_phases::moe_down, down_out);
    return down_out;
}

// Plain and rotated banks share the segmented gate/up and down pipelines.
inline bool prewarm_native_mixed(const Weights& weights, const std::string& prefix) {
    if (!seg_requested() || !gate_up_requested() || gpu_cores() != 20) {
        return false;
    }
    const auto gate = prefix + "gate_proj";
    const auto up = prefix + "up_proj";
    const auto down = prefix + "down_proj";
    for (const auto* name : {&gate, &up, &down}) {
        if (!weights.affine(*name) || !weights.has(*name + ".weight") ||
            !weights.has(*name + ".scales") || !weights.has(*name + ".biases")) {
            return false;
        }
    }
    const auto packed = [&](const std::string& name) -> Packed {
        return {weights.get(name + ".weight"), weights.get(name + ".scales"),
                weights.get(name + ".biases")};
    };
    const auto g = packed(gate);
    if (g.weight.ndim() != 3) {
        return false;
    }
    const int experts = g.weight.shape(0);
    const auto gq = weights.quant(gate);
    const auto uq = weights.quant(up);
    const auto dq = weights.quant(down);
    constexpr int group = 64;
    int rows = 256;
    auto plan = measured_native_mixed(rows, experts, gq, dq, false);
    if (!plan) {
        for (const auto& band : native_mixed_bands) {
            if (band.matches_bank(experts, gq, dq)) {
                rows = band.first_row;
                plan = measured_native_mixed(rows, experts, gq, dq, band.rotated);
                break;
            }
        }
    }
    const auto u = packed(up);
    const auto d = packed(down);
    if (!plan || uq.group_size != group || uq.bits != gq.bits ||
        !matches(g, experts, intermediate, hidden, mx::bfloat16, group, gq.bits) ||
        !matches(u, experts, intermediate, hidden, mx::bfloat16, group, gq.bits) ||
        !matches(d, experts, hidden, intermediate, mx::bfloat16, group, dq.bits)) {
        return false;
    }

    static std::mutex mutex;
    static std::array<std::array<bool, 9>, 9> warmed{};
    std::lock_guard lock(mutex);
    auto& ready = warmed[gq.bits][dq.bits];
    if (ready) {
        return true;
    }
    struct RestoreUsage {
        const Usage saved = usage;
        ~RestoreUsage() { usage = saved; }
    } restore;
    glm_prefill_phases::ScopedPause pause;
    const auto x = mx::contiguous(mx::zeros({rows, hidden}, mx::bfloat16), false);
    const auto ids = mx::reshape(mx::remainder(mx::arange(rows * active_experts, mx::uint32),
                                               Array(experts, mx::uint32)), {rows, active_experts});
    const auto maps = counting_route_maps(ids, experts);
    if (!maps) {
        return false;
    }
    const auto tiles = scan_tiles(maps->sorted_ids, experts, *plan);
    const auto activated = seg_gate_up(x, g, u, maps->row_map, tiles, rows * active_experts,
                                       group, gq.bits);
    auto out = seg_down(activated, d, tiles, group, dq.bits);
    mx::eval(out);
    mx::synchronize();
    ready = true;
    return true;
}

inline std::optional<Array> activate(const Weights& weights, const std::string& prefix,
                                     const Array& tokens, const Array& ids, const Array& row_map) {
    if (tokens.ndim() != 2 || tokens.shape(0) <= 0) {
        return std::nullopt;
    }
    const auto gate = prefix + "gate_proj";
    const auto up = prefix + "up_proj";
    for (const auto* name : {&gate, &up}) {
        if (!weights.affine(*name) || !weights.has(*name + ".weight") ||
            !weights.has(*name + ".scales") || !weights.has(*name + ".biases")) {
            return std::nullopt;
        }
    }
    const auto gate_quant = weights.quant(gate);
    const auto up_quant = weights.quant(up);
    const int bits = gate_quant.bits;
    const int group = gate_quant.group_size;
    if (bits < 4 || !valid_bits(bits) || !valid_group(group) || up_quant.bits != bits ||
        up_quant.group_size != group) {
        return std::nullopt;
    }
    const Packed g{weights.get(gate + ".weight"), weights.get(gate + ".scales"),
                   weights.get(gate + ".biases")};
    const Packed u{weights.get(up + ".weight"), weights.get(up + ".scales"),
                   weights.get(up + ".biases")};
    const int experts = g.weight.shape(0);
    const int n = g.weight.shape(1);
    const int k = tokens.shape(1);
    const int routes = ids.shape(0);
    if (u.weight.shape(0) != experts || u.weight.shape(1) != n ||
        !dense_enough(routes, experts) ||
        static_cast<uint64_t>(tokens.shape(0)) * k >= (uint64_t{1} << 32) ||
        !matches(g, experts, n, k, tokens.dtype(), group, bits) ||
        !matches(u, experts, n, k, tokens.dtype(), group, bits)) {
        return std::nullopt;
    }
    if (routes >= 8 && seg_requested()) {
        const auto gate_plan = gate_up_plan_for(routes, experts, k, n * 2);
        if (seg_available(gate_plan, group, bits)) {
            auto sorted_ids = mx::contiguous(
                ids.dtype() == mx::uint32 ? ids : mx::astype(ids, mx::uint32), false);
            auto mapped_rows = mx::contiguous(
                row_map.dtype() == mx::uint32 ? row_map : mx::astype(row_map, mx::uint32), false);
            const auto gate_tiles = scan_tiles(sorted_ids, experts, gate_plan);
            auto result = seg_gate_up(mx::contiguous(tokens, false), g, u, mapped_rows, gate_tiles,
                                      routes, group, bits);
            ++usage.gate_up_calls;
            usage.routed_rows += routes;
            return result;
        }
    }
    if (bits != 4 || !available(group)) {
        return std::nullopt;
    }
    auto result = mapped_gate_up(tokens, g, u, ids, row_map, clamped_limit, {}, group);
    ++usage.gate_up_calls;
    usage.routed_rows += routes;
    return result;
}

}  // namespace vf::glm_prefill_moe
