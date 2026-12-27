// DeepSeek-V4.1 sorted routed MoE NAX parity and cold DRAM microbenchmark.
// Build and run with tools/run_native_tests.py --suite native_dsv41_prefill_seg.
// Run the resulting binary with --bench for paired production-geometry timings.

#include "deepseek41_block.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace mx = mlx::core;
namespace dsv = vf::dsv41;
namespace seg = vf::dsv41_prefill_seg;
using vf::Array;

constexpr int hidden = 5120;
constexpr int inner = 2304;
constexpr int topk = 6;
constexpr int production_experts = 384;
constexpr auto ffn = "layers.0.ffn";
constexpr auto experts_prefix = "layers.0.ffn.experts";
constexpr auto env = "VESPERFORGE_DSV41_PREFILL_SEG";
constexpr auto route_maps_env = "VESPERFORGE_DSV41_SEG_ROUTE_MAPS";
constexpr auto route_sort_env = "VESPERFORGE_GLM_MOE_ROUTE_SORT";

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

bool same(const Array& a, const Array& b) {
    return a.shape() == b.shape() && a.dtype() == b.dtype() &&
           mx::array_equal(mx::view(a, mx::uint16), mx::view(b, mx::uint16)).item<bool>();
}

Array hashed_words(const mx::Shape& shape, int size, uint32_t seed) {
    // Fill the packed bank directly so large fixtures need no temporary hash buffers.
    Array packed(mx::allocator::malloc(static_cast<size_t>(size) * sizeof(uint32_t)), shape, mx::uint32);
    auto* words = packed.data<uint32_t>();
    for (int i = 0; i < size; ++i) {
        uint32_t word = static_cast<uint32_t>(i) + seed;
        word = (word ^ (word >> 16)) * 0x7feb352du;
        word = (word ^ (word >> 15)) * 0x846ca68bu;
        words[i] = word ^ (word >> 16);
    }
    return packed;
}

vf::Weights make_weights(int experts, int width, int expansion, int gu_bits, int down_bits, int gs = 64) {
    vf::Weights weights;
    const auto add = [&](const std::string& name, int n, int k, int bits, uint32_t seed) {
        auto words = hashed_words({experts, n, k * bits / 32}, experts * n * (k * bits / 32), seed);
        auto scales = mx::astype(mx::remainder(mx::arange(experts * n * (k / gs)), Array(31)), mx::float32);
        scales = mx::reshape((scales + Array(1.0f)) * Array(0.002f), {experts, n, k / gs});
        auto biases = mx::astype(scales * Array(-float(1 << (bits - 1)) + 0.25f), mx::bfloat16);
        scales = mx::astype(scales, mx::bfloat16);
        mx::eval(words, scales, biases);
        weights.tensors.emplace(name + ".weight", std::move(words));
        weights.tensors.emplace(name + ".scales", std::move(scales));
        weights.tensors.emplace(name + ".biases", std::move(biases));
        weights.overrides.emplace(name, vf::Quant{gs, bits});
    };
    const std::string ep = experts_prefix;
    add(ep + ".w1", expansion, width, gu_bits, 7789u);
    add(ep + ".w3", expansion, width, gu_bits, 97609u);
    add(ep + ".w2", width, expansion, down_bits, 539389u);
    const std::string sp = std::string(ffn) + ".shared_experts";
    // Use the same shared-expert work in both arms.
    const auto dense = [](int n, int k, float freq) {
        return mx::reshape(mx::astype(mx::sin(mx::arange(n * k, mx::float32) * Array(freq)) *
                                       Array(0.01f), mx::bfloat16), {n, k});
    };
    weights.tensors.emplace(sp + ".w1.weight", dense(expansion, width, 0.011f));
    weights.tensors.emplace(sp + ".w3.weight", dense(expansion, width, 0.023f));
    weights.tensors.emplace(sp + ".w2.weight", dense(width, expansion, 0.037f));
    for (auto& [name, value] : weights.tensors) {
        if (name.starts_with(sp)) {
            mx::eval(value);
        }
    }
    return weights;
}

Array tokens(int rows, int width) {
    const auto seq = mx::arange(rows * width, mx::float32);
    return mx::reshape(mx::astype(mx::sin(seq * Array(0.031f)) * Array(2.5f), mx::bfloat16), {rows, width});
}

dsv::GateSelection routing(int rows, int experts, bool skew, int hot_experts) {
    std::vector<uint32_t> indices;
    std::vector<float> weights;
    for (int r = 0; r < rows; ++r) {
        const int permuted = (r * 53 + 11) % rows;
        const int spread = skew && r % 2 == 0 ? hot_experts : experts;
        for (int k = 0; k < topk; ++k) {
            indices.push_back(((permuted * topk + k) * 7) % spread);
            weights.push_back(float((r * 31 + k * 71 + 13) % 997) / 997.0f);
        }
    }
    const mx::Shape shape{rows, topk};
    return {Array(indices.data(), shape, mx::uint32), Array(weights.data(), shape, mx::float32)};
}

void check_exact_cohort_gate() {
    constexpr int rows = 32;
    const std::string gate = std::string(ffn) + ".gate";
    dsv::Config cfg;
    cfg.moe_experts = production_experts;
    cfg.moe_topk = topk;
    cfg.gate_temp = 1.25f;
    cfg.route_scale = 2.5f;
    cfg.norm_topk_prob = true;
    vf::Weights weights;
    const auto seq = mx::arange(production_experts * hidden, mx::float32);
    weights.tensors.emplace(gate + ".weight", mx::reshape(
        mx::sin(seq * Array(0.079f)) * Array(0.01f), {production_experts, hidden}));
    const auto expert_ids = mx::arange(production_experts);
    weights.tensors.emplace(gate + ".bias",
                            mx::where(expert_ids < Array(topk), Array(10.0f), Array(0.0f)));
    weights.tensors.emplace(gate + ".bias_vl",
                            mx::where(expert_ids >= Array(production_experts - topk), Array(10.0f), Array(0.0f)));
    const auto x = tokens(rows, hidden);
    const auto x_f32 = mx::astype(x, mx::float32);
    const auto wt = dsv::linear_f32_weight_t(weights, gate);
    const std::vector<int> lengths(rows, 1);
    std::vector<Array> parts;
    for (int r = 0; r < rows; ++r) {
        parts.push_back(dsv::linear_f32_rows(mx::slice(x_f32, {r, 0}, {r + 1, hidden}), wt, true));
    }
    const auto stock_logits = mx::concatenate(parts, 0);
    require(same(dsv::moe_gate_cohort_logits(x, lengths, weights, gate, true), stock_logits),
            "batched cohort gate logits changed bits");

    const std::vector<uint8_t> image{dsv::kRouteRowImage};
    const std::vector<uint8_t> trailing_image{dsv::kRouteRowDefault, dsv::kRouteRowImage};
    const std::vector<uint8_t> empty;
    std::vector<const std::vector<uint8_t>*> masks(rows, nullptr);
    for (const bool masked : {false, true}) {
        std::vector<uint8_t> image_rows;
        if (masked) {
            masks.front() = masks[16] = masks.back() = &image;
            masks[15] = &trailing_image;
            masks[17] = &empty;
            image_rows.resize(rows, dsv::kRouteRowDefault);
            image_rows.front() = image_rows[16] = image_rows.back() = dsv::kRouteRowImage;
        }
        const auto stock = dsv::moe_route(stock_logits, image_rows, weights, gate, cfg);
        const auto batched = dsv::moe_gate_cohort(x, lengths, masks, weights, gate, cfg, true);
        require(same(batched.indices, stock.indices), "batched cohort gate changed expert IDs");
        require(same(batched.weights, stock.weights), "batched cohort gate changed routing weight bits");
        if (masked) {
            require(mx::all(mx::slice(batched.indices, {0, 0}, {1, topk}) >=
                            Array(uint32_t(production_experts - topk))).item<bool>() &&
                    mx::all(mx::slice(batched.indices, {15, 0}, {16, topk}) < Array(uint32_t(topk))).item<bool>(),
                    "cohort gate fixture did not distinguish image and text routing");
        }
    }
    std::puts("cohort gate W=32 logits, expert IDs and weights: 0 ULP with and without image masks");
}

void check_gate_rejects_expert_count_mismatch() {
    constexpr int rows = 32;
    constexpr int width = 64;
    constexpr int malformed_experts = production_experts + 1;
    const std::string gate = std::string(ffn) + ".gate";
    dsv::Config cfg;
    cfg.moe_experts = production_experts;
    cfg.moe_topk = topk;
    vf::Weights weights;
    weights.tensors.emplace(gate + ".weight", mx::zeros({malformed_experts, width}, mx::float32));
    weights.tensors.emplace(gate + ".bias", mx::arange(malformed_experts, mx::float32));
    const auto x = tokens(rows, width);
    const std::vector<int> lengths(rows, 1);
    const std::vector<const std::vector<uint8_t>*> masks(rows, nullptr);
    const auto logits = dsv::moe_gate_cohort_logits(x, lengths, weights, gate, true);
    const auto rejects = [](const auto& route) {
        try {
            route();
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    require(rejects([&] { dsv::moe_route(logits, {}, weights, gate, cfg); }),
            "moe_route accepted a gate with an extra expert");
    require(rejects([&] { dsv::moe_gate_cohort(x, lengths, masks, weights, gate, cfg, true); }),
            "moe_gate_cohort accepted a gate with an extra expert");
    std::puts("moe_route and moe_gate_cohort reject mismatched expert counts");
}

dsv::GateSelection metadata_routing(int rows, int experts, bool skew) {
    std::vector<uint32_t> indices;
    std::vector<float> weights;
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < topk; ++k) {
            const int rank = (r + k * 5) % topk;
            const int expert = skew && rank < 3 ? experts - 1 - rank :
                (skew ? (r * 3 + rank - 3) % (experts - 3) : experts - 1 - (r * topk + rank) % experts);
            indices.push_back(uint32_t(expert));
            weights.push_back(k == 0 ? -0.0f : float(r * topk + k) / 197.0f);
        }
    }
    const mx::Shape shape{rows, topk};
    return {Array(indices.data(), shape, mx::uint32), Array(weights.data(), shape, mx::float32)};
}

void check_single_tg_route_maps() {
    // A hot expert occupies every row. The sparse case covers up to 192 tiles
    // and the large banks exercise expert IDs in the last scan group.
    for (const int rows : {16, 32}) {
        for (const int experts : {topk, production_experts, 1024}) {
            for (const bool skew : {false, true}) {
                const auto sel = metadata_routing(rows, experts, skew);
                const auto stock = dsv::seg_route_maps_stock(sel, experts);
                const auto before = dsv::seg_route_maps_single_tg_calls;
                const auto fused = dsv::seg_route_maps_single_tg(sel, experts);
                require(dsv::seg_route_maps_single_tg_calls == before + 1, "single-group route maps did not run");
                require(same(fused.row_map, stock.row_map), "single-group row_map differs from argsort");
                require(same(fused.inv, stock.inv), "single-group inv differs from expert-ranked argsort");
                require(same(fused.w_sorted, stock.w_sorted), "single-group w_sorted changed bits");
                require(same(fused.tiles.count, stock.tiles.count), "single-group tile count differs from scan");
                const int used = 4 * static_cast<int>(stock.tiles.count.item<uint32_t>());
                require(same(mx::slice(fused.tiles.tiles, {0}, {used}), mx::slice(stock.tiles.tiles, {0}, {used})),
                        "single-group tile records differ from scan");
                std::printf("single-group route maps W=%d experts=%d skew=%d: 0 ULP\n", rows, experts, skew);
            }
        }
    }
}

Array routed(const Array& x, const dsv::GateSelection& sel, const vf::Weights& weights,
             float limit, bool fused, dsv::HessianTap* tap = nullptr) {
    setenv(env, fused ? "1" : "0", 1);
    dsv::Config cfg;
    cfg.swiglu_limit = limit;
    return dsv::moe_forward_routed(x, sel, weights, ffn, cfg, false, -1, tap);
}

void rotate_down(vf::Weights& weights, int cols, int block) {
    std::vector<uint32_t> words(cols / 32, 0xa361076au);
    weights.oqh = std::make_unique<vf::oqh::Topology>();
    weights.oqh->add(std::string(experts_prefix) + ".w2", block, cols, words.data(), words.size());
}

void check_counting_route_maps_384() {
    namespace gp = vf::glm_prefill_moe;
    unsetenv(route_sort_env);
    for (const int k : {6, 8}) {
        for (const int rows : {64, 256, 1024, 2048}) {
            for (const bool skew : {false, true}) {
                std::vector<uint32_t> raw_ids;
                std::vector<float> raw_w;
                raw_ids.reserve(size_t(rows) * k);
                raw_w.reserve(size_t(rows) * k);
                for (int r = 0; r < rows; ++r) {
                    const int spread = (skew && (r % 2 == 0)) ? 24 : production_experts;
                    for (int s = 0; s < k; ++s) {
                        raw_ids.push_back(uint32_t(((r * k + s) * 7 + s * 13) % spread));
                        raw_w.push_back((r == 0 && s == 0) ? -0.0f : float((r * 31 + s * 71 + 13) % 997) / 997.0f);
                    }
                }
                const Array ids(raw_ids.data(), {rows, k}, mx::uint32);
                const Array weights(raw_w.data(), {rows, k}, mx::float32);
                const auto [sorted_idx, sorted_w] = dsv::sort_moe_routes({ids, weights});
                const auto flat = mx::reshape(sorted_idx, {-1});
                const auto order = mx::argsort(flat);
                const auto ref_ids = mx::take(flat, order, 0);
                const auto [ref_rmap, ref_inv] = dsv::moe_route_maps_gpu(order, k);
                const auto ref_w = mx::take(mx::reshape(sorted_w, {-1}), order, 0);

                const auto before = gp::usage.route_sort_calls;
                const auto got = gp::route_maps_weighted(sorted_idx, sorted_w, production_experts);
                require(got.has_value() && gp::usage.route_sort_calls == before + 1,
                        "counting route_maps_weighted did not fire for 384 experts");
                require(same(got->sorted_ids, ref_ids) && same(got->row_map, ref_rmap) &&
                        same(got->inverse, ref_inv) && same(got->w_sorted, ref_w),
                        "counting route_maps_weighted differs from stock argsort");

                const auto plain = gp::route_maps(sorted_idx, production_experts);
                require(plain.has_value() && gp::usage.route_sort_calls == before + 2,
                        "counting route_maps did not fire for 384 experts");
                require(same(plain->sorted_ids, ref_ids) && same(plain->row_map, ref_rmap) &&
                        same(plain->inverse, ref_inv),
                        "counting route_maps differs from stock argsort");
            }
        }
    }
    setenv(route_sort_env, "0", 1);
    const auto disabled = gp::route_maps(mx::zeros({64, topk}, mx::uint32), production_experts);
    unsetenv(route_sort_env);
    require(!disabled.has_value(), "VESPERFORGE_GLM_MOE_ROUTE_SORT=0 did not disable counting route sort");
    std::puts("counting route maps E=384 (topk=6/8, rows=64/256/1024/2048): 0 ULP");
}

void check_production_widths() {
    namespace gp = vf::glm_prefill_moe;
    constexpr int test_experts = 11;
    for (const int gu_bits : {2, 3}) {
        for (const int down_bits : {2, 3, 4, 8}) {
            auto weights = make_weights(test_experts, hidden, inner, gu_bits, down_bits);
            for (const float limit : {7.0f, 10.0f, 0.0f}) {
                if (limit == 10.0f) {
                    rotate_down(weights, inner, 256);
                } else {
                    weights.oqh.reset();
                }
                setenv(env, "1", 1);
                seg::prewarm(weights, experts_prefix, hidden, limit);
                const auto b = seg::banks(weights, experts_prefix, hidden, limit);
                require(b.has_value(), "the supported bank was rejected");
                for (const auto plan : {seg::plan_for(), seg::plan_for_prefill(), seg::plan_for_wide()}) {
                    require(seg::verdicts().find(seg::key(plan, b->shape)).value_or(false), "load did not qualify the gate plan");
                    require(seg::down_verdicts().find(
                                seg::down_key(plan, {hidden, inner, test_experts, down_bits})).value_or(false),
                            "load did not qualify the down plan");
                }
                for (const int rows : {64, 128, 1024, 4096}) {
                    const auto x = tokens(rows, hidden);
                    // Skipped experts, repeated token rows, and runs above 128
                    // sorted rows exercise row weights across tiles and simdgroups.
                    const auto sel = routing(rows, test_experts - 1, true, topk);
                    const auto before_down = seg::down_calls;
                    const auto before_sort = gp::usage.route_sort_calls;
                    const auto fused = routed(x, sel, weights, limit, true);
                    const auto row_plan = seg::plan_for(rows * topk, test_experts);
                    const bool expect_down = (rows * topk) <= row_plan.bm * test_experts;
                    require(seg::down_calls == before_down + (expect_down ? 1 : 0),
                            "prefill routed MoE seg_down dispatch mismatched density gate");
                    require(gp::usage.route_sort_calls == before_sort + 1,
                            "prefill routed MoE did not use counting route sort");
                    const auto stock = routed(x, sel, weights, limit, false);
                    require(seg::down_calls == before_down + (expect_down ? 1 : 0) &&
                            gp::usage.route_sort_calls == before_sort + 1,
                            "stock control unexpectedly hit seg_down or counting route sort");
                    std::printf("parity rows=%d w13=%d w2=%d limit=%.1f rotation=%d\n",
                                rows, gu_bits, down_bits, limit, weights.oqh != nullptr);
                    require(same(fused, stock), "sorted routed MoE differs from stock");
                    mx::synchronize();
                }
                mx::clear_cache();
            }
        }
    }
}

void check_measured_prefill() {
    namespace gp = vf::glm_prefill_moe;
    using Row = std::array<std::optional<seg::Plan>, 6>;
    constexpr auto none = std::nullopt;
    constexpr auto sb = gp::sb64;
    constexpr seg::Plan db64{1, 64, 64, gp::seg_gx, 0};
    constexpr auto wide = seg::plan_for_wide();
    constexpr std::array anchors{
        Row{sb,   db64, none, gp::seg64, none, none},
        Row{wide, none, none, none,      none, wide},
        Row{sb,   none, none, none,      none, none},
        Row{sb,   sb,   none, none,      db64, none},
    };
    constexpr std::array widths{2, 3, 4, 8};
    for (size_t w = 0; w < widths.size(); ++w) {
        const seg::Shape shape{hidden, inner, production_experts, widths[w], 7.0f};
        for (size_t a = 0; a < anchors[w].size(); ++a) {
            require(seg::measured_tile(256 << a, topk, shape, 20) == anchors[w][a] &&
                    seg::measured_tile(256 << a, topk, shape, 20, {64, widths[w]}, false) == anchors[w][a] &&
                    seg::measured_tile(256 << a, topk, shape, 20, {64, widths[w]}, true) == anchors[w][a],
                    "legacy measured tile changed");
        }
        for (int rows = 257; rows < 8192; ++rows) {
            if (std::has_single_bit(static_cast<unsigned>(rows))) continue;
            const bool q2_band = widths[w] == 2 && rows >= 384 && rows <= 511;
            const bool q4_band = widths[w] == 4 && rows >= 513 && rows <= 768;
            const bool q8_band = widths[w] == 8 && rows >= 257 && rows <= 511;
            const std::optional<seg::Plan> expected = q2_band || q4_band || q8_band
                ? std::optional{sb} : none;
            require(seg::measured_tile(rows, topk, shape, 20) == expected &&
                    seg::measured_tile(rows, topk, shape, 20, {64, widths[w]}, false) == expected &&
                    seg::measured_tile(rows, topk, shape, 20, {64, widths[w]}, true) == expected,
                    "continuous measured tile does not match its qualified density band");
        }
        require(!seg::measured_tile(384, topk, shape, 19) &&
                !seg::measured_tile(255, topk, shape, 20) &&
                !seg::measured_tile(8193, topk, shape, 20) &&
                !seg::measured_tile(384, topk - 1, shape, 20),
                "unmeasured GPU or route geometry selected a measured plan");
    }

    constexpr int rows = 8192;
    constexpr int bits = 3;
    constexpr float limit = 7.0f;
    const auto weights = make_weights(production_experts, hidden, inner, bits, bits);
    const auto before_down = seg::down_calls;
    const auto before_sort = gp::usage.route_sort_calls;
    setenv(env, "1", 1);
    mx::set_default_device(mx::Device::cpu);
    const bool cpu_requested = seg::requested();
    seg::prewarm(weights, experts_prefix, hidden, limit);
    mx::set_default_device(mx::Device::gpu);
    require(!cpu_requested, "CPU selected segmented MoE");
    seg::prewarm(weights, experts_prefix, hidden, limit);
    require(seg::down_calls == before_down && gp::usage.route_sort_calls == before_sort,
            "prewarm changed request dispatch counters");

    const auto x = tokens(rows, hidden);
    const auto sel = routing(rows, production_experts, false, 24);
    const auto fused = routed(x, sel, weights, limit, true);
    const uint64_t expected_hits = gp::gpu_cores() == 20 ? 1 : 0;
    require(seg::down_calls == before_down + expected_hits, "long prefill selected the wrong down route");
    const auto stock = routed(x, sel, weights, limit, false);
    require(seg::down_calls == before_down + expected_hits && same(fused, stock),
            "long prefill differs from the stock control");
    mx::synchronize();
    mx::clear_cache();
    std::puts("8192-token 3-bit prefill and measured tile fallback: 0 ULP");
}

void check_production_prefill_dispatch() {
    namespace gp = vf::glm_prefill_moe;
    constexpr float limit = 12.0f;
    const int cores = gp::gpu_cores();
    for (const int bits : {2, 3, 4, 8}) {
        const auto weights = make_weights(production_experts, hidden, inner, bits, bits);
        const seg::Shape shape{hidden, inner, production_experts, bits, limit};
        const seg::DownShape down{hidden, inner, production_experts, bits};
        const auto cold_gate = seg::key(seg::plan_for(), shape);
        const auto cold_down = seg::down_key(seg::plan_for(), down);
        const auto before_down = seg::down_calls;
        const auto before_sort = gp::usage.route_sort_calls;
        setenv(env, "0", 1);
        seg::prewarm(weights, experts_prefix, hidden, limit);
        require(!seg::requested() && !seg::verdicts().find(cold_gate) && !seg::down_verdicts().find(cold_down),
                "disabled prewarm populated a verdict");
        setenv(env, "1", 1);
        mx::set_default_device(mx::Device::cpu);
        seg::prewarm(weights, experts_prefix, hidden, limit);
        const bool cpu_untouched = !seg::requested() &&
            !seg::verdicts().find(seg::key(seg::plan_for(), shape)) &&
            !seg::down_verdicts().find(seg::down_key(seg::plan_for(), down));
        mx::set_default_device(mx::Device::gpu);
        require(cpu_untouched && !seg::verdicts().find(cold_gate) && !seg::down_verdicts().find(cold_down),
                "CPU prewarm populated a verdict");
        seg::prewarm(weights, experts_prefix, hidden, limit);
        require(seg::verdicts().find(cold_gate).has_value() && seg::down_verdicts().find(cold_down).has_value() &&
                seg::down_calls == before_down && gp::usage.route_sort_calls == before_sort,
                "prewarm missed the default route or changed request counters");

        for (const int rows : {255, 256, 257, 384, 511, 512, 513, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192}) {
            const auto measured = seg::measured_tile(rows, topk, shape, cores);
            if (measured) {
                require(seg::verdicts().find(seg::key(*measured, shape)).value_or(false) &&
                        seg::down_verdicts().find(seg::down_key(*measured, down)).value_or(false),
                        "prewarm missed a continuous tile");
            }
            const auto x = tokens(rows, hidden);
            const auto route = routing(rows, production_experts, true, 24);
            const auto hits = seg::down_calls;
            const auto sorts = gp::usage.route_sort_calls;
            const auto candidate = routed(x, route, weights, limit, true);
            const auto plan = measured.value_or(seg::plan_for(rows * topk, production_experts));
            const bool sorted = seg::stock_uses_sorted_qmm(rows * topk, production_experts);
            const bool expect_down = sorted && (measured || rows * topk <= plan.bm * production_experts) &&
                seg::down_verdicts().find(seg::down_key(plan, down)).value_or(false);
            require(seg::down_calls == hits + expect_down, "production prefill selected the wrong down route");
            if (!sorted) {
                require(gp::usage.route_sort_calls == sorts, "sparse prefill selected the route sort");
            }
            const auto after_sort = gp::usage.route_sort_calls;
            const auto stock = routed(x, route, weights, limit, false);
            require(seg::down_calls == hits + expect_down && gp::usage.route_sort_calls == after_sort &&
                    same(candidate, stock), "production prefill differs from the stock control");
            std::printf("production prefill rows=%d bits=%d measured=%d: 0 ULP\n", rows, bits, bool(measured));
        }
        mx::synchronize();
        mx::clear_cache();
    }
}

void check_seg_down_guards_and_standalone() {
    namespace gp = vf::glm_prefill_moe;
    const auto plan = seg::plan_for();

    // Verify hidden % 64 == 32 is rejected by down_bank for both verify and prefill.
    {
        auto unaligned = make_weights(16, 512 + 32, 256, 2, 3);
        require(!seg::down_bank(unaligned, experts_prefix, 512 + 32, 16, 256, false).has_value() &&
                !seg::down_bank(unaligned, experts_prefix, 512 + 32, 16, 256, true).has_value(),
                "down_bank accepted hidden % 64 != 0");
    }

    // Verify allow_wide_bits=false (verify path) rejects 4/8-bit down banks while prefill accepts them.
    for (const int down_bits : {4, 8}) {
        auto wide = make_weights(16, 512, 256, 2, down_bits);
        require(!seg::down_bank(wide, experts_prefix, 512, 16, 256, false).has_value(),
                "verify down_bank accepted wide bits");
        require(seg::down_bank(wide, experts_prefix, 512, 16, 256, true).has_value(),
                "prefill down_bank rejected wide bits");
    }

    // Density gate (BM=32 for < 16 routes/expert, sched=2 BM=64 BK=128 for 16..32 routes/expert,
    // sched=3 BM=64 BK=128 for 33..64 routes/expert, > 64 routes/expert falls back to stock)
    // and standalone seg_down when gu_bits=4.
    require(seg::plan_for(16 * production_experts - 1, production_experts) == seg::plan_for() &&
            seg::plan_for(16 * production_experts, production_experts) == seg::plan_for_prefill() &&
            seg::plan_for(32 * production_experts, production_experts) == seg::plan_for_prefill() &&
            seg::plan_for(32 * production_experts + 1, production_experts) == seg::plan_for_wide(),
            "plan_for density threshold mismatch");
    constexpr int experts = 32;
    for (const int gu_bits : {4, 2}) {
        for (const int down_bits : {2, 3, 4, 8}) {
            auto weights = make_weights(experts, 512, 256, gu_bits, down_bits);
            setenv(env, "1", 1);
            seg::prewarm(weights, experts_prefix, 512, 7.0f);
            for (const auto p : {plan, seg::plan_for_prefill(), seg::plan_for_wide()}) {
                require(seg::down_verdicts().find(
                            seg::down_key(p, {512, 256, experts, down_bits})).value_or(false),
                        "prewarm did not qualify down bank");
            }
            for (const int rows : {64, 128, 256, 512}) {
                const auto x = tokens(rows, 512);
                const auto sel = routing(rows, experts, true, topk);
                const auto before_down = seg::down_calls;
                const auto before_sort = gp::usage.route_sort_calls;
                const auto fused = routed(x, sel, weights, 7.0f, true);
                const auto row_plan = seg::plan_for(rows * topk, experts);
                const bool expect_down = (rows * topk) <= row_plan.bm * experts;
                require(seg::down_calls == before_down + (expect_down ? 1 : 0),
                        "seg_down density gate mismatch");
                require(gp::usage.route_sort_calls == before_sort + 1,
                        "counting route sort did not run");
                const auto stock = routed(x, sel, weights, 7.0f, false);
                require(seg::down_calls == before_down + (expect_down ? 1 : 0) &&
                        gp::usage.route_sort_calls == before_sort + 1,
                        "SEG=0 control unexpectedly hit seg_down or counting route sort");
                require(same(fused, stock), "seg_down standalone/density output differs from stock");
            }
            mx::synchronize();
            mx::clear_cache();
        }
    }

    // Exact equality boundaries: E=24, topk=6 => 16*E=384 (N=64), 32*E=768 (N=128), 64*E=1536 (N=256).
    {
        struct BoundaryCase {
            int rows;
            int sched;
            int bm;
            uint64_t down_delta;
        };
        constexpr int boundary_experts = 24;
        const auto below_prefill = seg::plan_for(63 * topk, boundary_experts);
        require(below_prefill.sched == 1 && below_prefill.bm == 32,
                "below-16*E plan_for sched/BM mismatch");
        constexpr std::array<BoundaryCase, 5> boundary_cases{{
            {64, 2, 64, 1u},
            {128, 2, 64, 1u},
            {129, 3, 64, 1u},
            {256, 3, 64, 1u},
            {257, 3, 64, 0u},
        }};
        auto weights = make_weights(boundary_experts, 512, 256, 2, 3);
        setenv(env, "1", 1);
        seg::prewarm(weights, experts_prefix, 512, 7.0f);
        for (const auto& c : boundary_cases) {
            const auto bp = seg::plan_for(c.rows * topk, boundary_experts);
            require(bp.sched == c.sched && bp.bm == c.bm,
                    "exact boundary plan_for sched/BM mismatch");
            const auto x = tokens(c.rows, 512);
            const auto sel = routing(c.rows, boundary_experts, true, topk);
            const auto before_down = seg::down_calls;
            const auto fused = routed(x, sel, weights, 7.0f, true);
            require(seg::down_calls == before_down + c.down_delta,
                    "exact boundary seg_down dispatch mismatch");
            const auto stock = routed(x, sel, weights, 7.0f, false);
            require(same(fused, stock), "exact boundary output differs from stock");
        }
        mx::synchronize();
        mx::clear_cache();
    }
    std::puts("seg_down guards (hidden%64, wide bits, gu_bits=4 standalone, BM=32/64 exact boundaries): 0 ULP");
}

void check_tail_and_fallback() {
    namespace gp = vf::glm_prefill_moe;
    require(!seg::stock_uses_sorted_qmm(16 - 1, 1) && seg::stock_uses_sorted_qmm(16, 1) &&
            !seg::stock_uses_sorted_qmm(production_experts * 4 - 1, production_experts) &&
             seg::stock_uses_sorted_qmm(production_experts * 4, production_experts),
            "the fused route must follow the stock matrix reduction boundary");
    constexpr int tail = 2368;
    constexpr int rows = 128;
    constexpr int tail_experts = 32;
    auto weights = make_weights(tail_experts, hidden + 64, tail, 2, 3);
    const auto x = tokens(rows, hidden + 64);
    const auto sel = routing(rows, tail_experts - 1, true, topk);
    const auto b = seg::banks(weights, experts_prefix, x.shape(1), 7.0f);
    require(b.has_value(), "the K-tail bank was rejected");
    const auto plan = seg::plan_for(rows * topk, tail_experts);
    require(plan == seg::plan_for_prefill(), "K-tail fixture expected sched=2 prefill plan");
    const auto key = seg::key(plan, b->shape);
    const auto dkey = seg::down_key(plan, {x.shape(1), tail, tail_experts, 3});
    const auto stock = routed(x, sel, weights, 7.0f, false);
    const auto before_unseen = seg::down_calls;
    require(same(routed(x, sel, weights, 7.0f, true), stock) &&
            !seg::verdicts().find(key).has_value() &&
            !seg::down_verdicts().find(dkey).has_value() &&
            seg::down_calls == before_unseen, "a request qualified an unseen specialization");
    seg::prewarm(weights, experts_prefix, x.shape(1), 7.0f);
    for (const auto p : {seg::plan_for_prefill(), seg::plan_for_wide()}) {
        require(seg::verdicts().find(seg::key(p, b->shape)).value_or(false),
                "load failed to qualify K-tail gate_up for sched=2/3");
        require(seg::down_verdicts().find(seg::down_key(p, {x.shape(1), tail, tail_experts, 3})).value_or(false),
                "load failed to qualify K-tail down for sched=2/3");
    }
    // Directly exercise sched=2 and sched=3 K-tail outputs (5184 % 128 == 64, 2368 % 128 == 64).
    {
        const auto [sorted_idx, sorted_w] = dsv::sort_moe_routes(sel);
        const auto counted = gp::counting_route_maps_weighted(sorted_idx, sorted_w, tail_experts);
        const auto d = seg::down_bank(weights, experts_prefix, x.shape(1), tail_experts, tail, true);
        require(counted.has_value() && d.has_value(), "K-tail direct setup failed");
        const auto sorted_x = mx::expand_dims(mx::take(x, counted->row_map, 0), 1);
        const auto ref_g = mx::gather_qmm(sorted_x, b->gate.weight, b->gate.scales, b->gate.biases,
                                          std::nullopt, counted->sorted_ids, true, seg::group, 2,
                                          "affine", std::nullopt, true);
        const auto ref_u = mx::gather_qmm(sorted_x, b->up.weight, b->up.scales, b->up.biases,
                                          std::nullopt, counted->sorted_ids, true, seg::group, 2,
                                          "affine", std::nullopt, true);
        const auto ref_act = seg::stock_activation(ref_g, ref_u, counted->w_sorted, 7.0f);
        const auto ref_down = mx::gather_qmm(ref_act, d->first.weight, d->first.scales, d->first.biases,
                                             std::nullopt, counted->sorted_ids, true, seg::group, 3,
                                             "affine", std::nullopt, true);
        for (const auto p : {seg::plan_for_prefill(), seg::plan_for_wide()}) {
            const auto tiles = gp::scan_tiles(counted->sorted_ids, tail_experts, p);
            require(same(seg::gate_up(x, b->gate, b->up, counted->row_map, counted->w_sorted, tiles, 2, 7.0f),
                         ref_act),
                    "direct K-tail gate_up differs from stock");
            require(same(gp::seg_down(ref_act, d->first, tiles, seg::group, 3), ref_down),
                    "direct K-tail seg_down differs from stock");
        }
    }
    // Exercise K=64 tail-only (K_it == 0, k_remain == 64) and unaligned N=96, K=192 (!ALIGN_N && !ALIGN_K).
    {
        constexpr int te = 8;
        const auto sel_t = routing(64, te, true, topk);
        const auto [s_idx, s_w] = dsv::sort_moe_routes(sel_t);
        const auto counted = gp::counting_route_maps_weighted(s_idx, s_w, te);
        require(counted.has_value(), "tail-only route sort failed");
        auto w_k64 = make_weights(te, 64, 256, 2, 3);
        const auto bk64 = seg::banks(w_k64, experts_prefix, 64, 7.0f);
        require(bk64.has_value(), "K=64 bank rejected");
        const auto x64 = tokens(64, 64);
        const auto sx64 = mx::expand_dims(mx::take(x64, counted->row_map, 0), 1);
        const auto ref_g64 = mx::gather_qmm(sx64, bk64->gate.weight, bk64->gate.scales, bk64->gate.biases,
                                            std::nullopt, counted->sorted_ids, true, seg::group, 2,
                                            "affine", std::nullopt, true);
        const auto ref_u64 = mx::gather_qmm(sx64, bk64->up.weight, bk64->up.scales, bk64->up.biases,
                                            std::nullopt, counted->sorted_ids, true, seg::group, 2,
                                            "affine", std::nullopt, true);
        const auto ref_act64 = seg::stock_activation(ref_g64, ref_u64, counted->w_sorted, 7.0f);
        auto dw64 = make_weights(te, 256, 64, 2, 3);
        const auto dk64 = seg::down_bank(dw64, experts_prefix, 256, te, 64, true);
        require(dk64.has_value(), "K=64 down bank rejected");
        const auto act64 = mx::reshape(tokens(64 * topk, 64), {64 * topk, 1, 64});
        const auto ref_d64 = mx::gather_qmm(act64, dk64->first.weight, dk64->first.scales, dk64->first.biases,
                                            std::nullopt, counted->sorted_ids, true, seg::group, 3,
                                            "affine", std::nullopt, true);
        // Unaligned N=96, K=192 (!ALIGN_N && !ALIGN_K) direct seg_down check.
        auto dw_unaligned = make_weights(te, 96, 192, 2, 3);
        const std::string ep_str(experts_prefix);
        const gp::Packed p_unaligned{
            dw_unaligned.get(ep_str + ".w2.weight"),
            dw_unaligned.get(ep_str + ".w2.scales"),
            dw_unaligned.get(ep_str + ".w2.biases"),
        };
        const auto act192 = mx::reshape(tokens(64 * topk, 192), {64 * topk, 1, 192});
        const auto ref_du = mx::gather_qmm(act192, p_unaligned.weight, p_unaligned.scales, p_unaligned.biases,
                                           std::nullopt, counted->sorted_ids, true, seg::group, 3,
                                           "affine", std::nullopt, true);
        for (const auto p : {seg::plan_for_prefill(), seg::plan_for_wide()}) {
            const auto tiles = gp::scan_tiles(counted->sorted_ids, te, p);
            require(same(seg::gate_up(x64, bk64->gate, bk64->up, counted->row_map, counted->w_sorted, tiles, 2, 7.0f),
                         ref_act64),
                    "K=64 tail-only gate_up differs from stock");
            require(same(gp::seg_down(act64, dk64->first, tiles, seg::group, 3), ref_d64),
                    "K=64 tail-only seg_down differs from stock");
            require(same(gp::seg_down(act192, p_unaligned, tiles, seg::group, 3), ref_du),
                    "unaligned N=96 K=192 seg_down differs from stock");
        }
        mx::synchronize();
        mx::clear_cache();
    }
    const auto before_tail = seg::down_calls;
    const auto before_tail_sort = gp::usage.route_sort_calls;
    require(same(routed(x, sel, weights, 7.0f, true), stock), "the K-tail fixture differs from stock");
    require(seg::down_calls == before_tail + 1, "K-tail fixture did not hit seg_down");
    require(gp::usage.route_sort_calls == before_tail_sort + 1, "K-tail fixture did not hit counting route sort");
    dsv::HessianTap tap;
    dsv::HessianTap stock_tap;
    const auto tap_out = routed(x, sel, weights, 7.0f, true, &tap);
    require(seg::down_calls == before_tail + 1 &&
            gp::usage.route_sort_calls == before_tail_sort + 1,
            "Hessian tap unexpectedly hit seg_down or counting route sort");
    const auto stock_tap_out = routed(x, sel, weights, 7.0f, false, &stock_tap);
    require(same(tap_out, stock) && same(tap_out, stock_tap_out) &&
            tap.weighted_act.has_value() && tap.expert_ids.has_value() &&
            same(*tap.weighted_act, *stock_tap.weighted_act) &&
            same(*tap.expert_ids, *stock_tap.expert_ids),
            "Hessian tap lost the stock activation or changed bits");
    // Boundary row width below sorted-QMM threshold (64 * 6 = 384 < 100 * 4 = 400) must stay stock.
    {
        auto sparse_w = make_weights(100, 512, 256, 2, 3);
        setenv(env, "1", 1);
        seg::prewarm(sparse_w, experts_prefix, 512, 7.0f);
        const auto sx = tokens(64, 512);
        const auto ssel = routing(64, 100, false, topk);
        const auto sstock = routed(sx, ssel, sparse_w, 7.0f, false);
        const auto before_sparse = seg::down_calls;
        require(same(routed(sx, ssel, sparse_w, 7.0f, true), sstock) &&
                seg::down_calls == before_sparse,
                "boundary routes/experts < 4 unexpectedly hit seg_down");
    }
    const auto before_off_down = seg::down_calls;
    const auto before_off_sort = gp::usage.route_sort_calls;
    routed(x, sel, weights, 7.0f, false);
    require(!seg::requested() &&
            seg::down_calls == before_off_down &&
            gp::usage.route_sort_calls == before_off_sort,
            "the environment switch did not select stock");
}

std::pair<float, float> diff_stats(const Array& actual, const Array& expected) {
    auto a = mx::contiguous(mx::astype(actual, mx::float32));
    auto b = mx::contiguous(mx::astype(expected, mx::float32));
    mx::eval(a, b);
    const auto* ap = a.data<float>();
    const auto* bp = b.data<float>();
    const size_t n = a.size();
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        require(std::isfinite(ap[i]) && std::isfinite(bp[i]), "non-finite verify NAX MoE output");
        const float d = std::fabs(ap[i] - bp[i]);
        max_abs = std::max(max_abs, d);
        diff_sq += static_cast<double>(d) * static_cast<double>(d);
        ref_sq += static_cast<double>(bp[i]) * static_cast<double>(bp[i]);
    }
    const float rel_l2 = ref_sq > 0.0 ? static_cast<float>(std::sqrt(diff_sq / ref_sq)) : max_abs;
    return {rel_l2, max_abs};
}

void check_verify_nax_routed() {
    constexpr int test_experts = 16;
    constexpr int w_hidden = 512;
    constexpr int w_inner = 256;
    dsv::Config cfg;
    cfg.swiglu_limit = 7.0f;
    for (const int gu_bits : {2, 3}) {
        for (const int down_bits : {2, 3}) {
            auto weights = make_weights(test_experts, w_hidden, w_inner, gu_bits, down_bits);
            for (const bool rotated : {false, true}) {
                if (rotated) {
                    rotate_down(weights, w_inner, 256);
                } else {
                    weights.oqh.reset();
                }
                // R < 16 must stay 0-ULP identical to exact.
                {
                    const auto x15 = tokens(15, w_hidden);
                    const auto sel15 = routing(15, test_experts, true, topk);
                    const auto exact = dsv::moe_forward_routed(x15, sel15, weights, ffn, cfg, true, 1, nullptr, false);
                    const auto before_seg = dsv::verify_nax_seg_calls;
                    const auto cand = dsv::moe_forward_routed(x15, sel15, weights, ffn, cfg, true, 1, nullptr, true);
                    require(dsv::verify_nax_seg_calls == before_seg,
                            "C_DS41_VERIFY_NAX seg_nax fired below 16 rows");
                    require(same(cand, exact), "C_DS41_VERIFY_NAX changed output below 16 rows");
                }
                for (const int rows : {16, 32, 64, 128}) {
                    const auto x = tokens(rows, w_hidden);
                    const auto sel = routing(rows, test_experts, true, topk);
                    const auto exact = dsv::moe_forward_routed(x, sel, weights, ffn, cfg, true, 1, nullptr, false);
                    const auto before_fused = vf::dsv41::moe_fused::calls;
                    const auto before_seg = dsv::verify_nax_seg_calls;
                    const auto before_maps = dsv::seg_route_maps_single_tg_calls;
                    const auto cand = dsv::moe_forward_routed(x, sel, weights, ffn, cfg, true, 1, nullptr, true);
                    const auto after_fused = vf::dsv41::moe_fused::calls;
                    require(after_fused == before_fused, "C_DS41_VERIFY_NAX did not route through seg_nax");
                    require(dsv::verify_nax_seg_calls == before_seg + 1,
                            "C_DS41_VERIFY_NAX did not record a seg_nax hit");
                    require(dsv::seg_route_maps_single_tg_calls == before_maps + (rows <= dsv::kSegRouteMaxRows ? 1 : 0),
                            "C_DS41_VERIFY_NAX selected the wrong route map path");
                    if (rows == 32 || rows == 64) {
                        setenv(route_maps_env, "0", 1);
                        const auto stock_maps = dsv::moe_forward_routed(x, sel, weights, ffn, cfg, true, 1, nullptr, true);
                        unsetenv(route_maps_env);
                        require(dsv::verify_nax_seg_calls == before_seg + 2 &&
                                dsv::seg_route_maps_single_tg_calls == before_maps + 1,
                                "route map control did not keep seg_nax with the argsort path");
                        require(same(cand, stock_maps), "single-group metadata changed routed MoE output bits");
                        std::printf("single-group routed MoE W=%d w13=%d w2=%d oqh=%d: 0 ULP\n",
                                    rows, gu_bits, down_bits, rotated);
                    }
                    const auto [rel_l2, max_abs] = diff_stats(cand, exact);
                    std::printf("verify_nax_moe rows=%d w13=%d w2=%d oqh=%d rel_L2=%.6f max_abs=%.6f\n",
                                rows, gu_bits, down_bits, rotated ? 1 : 0, rel_l2, max_abs);
                    require(rel_l2 < 0.02f && max_abs <= 1.5f,
                            "C_DS41_VERIFY_NAX MoE exceeded tolerance against exact");
                    mx::synchronize();
                }
                mx::clear_cache();
            }
        }
    }
}

double evict_and_time(const Array& eviction, const auto& fn) {
    auto evicted = mx::add(eviction, Array(1u));
    mx::eval(evicted);
    mx::synchronize();
    const auto start = std::chrono::steady_clock::now();
    const auto output = fn();
    mx::eval(output);
    mx::synchronize();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

void bench(int gu_bits, int pairs, bool primary) {
    auto weights = make_weights(production_experts, hidden, inner, gu_bits, 3);
    setenv(env, "1", 1);
    seg::prewarm(weights, experts_prefix, hidden, 10.0f);
    const auto b = seg::banks(weights, experts_prefix, hidden, 10.0f);
    require(b.has_value(), "the benchmark bank was rejected");
    const auto eviction = mx::arange(1 << 26, mx::uint32);
    mx::eval(eviction);
    for (const int rows : {1024, 2048, 4096, 128, 255, 256, 512}) {
        if (primary && rows < 1024) {
            continue;
        }
        const auto plan = seg::plan_for(rows * topk, production_experts);
        const bool eligible = seg::stock_uses_sorted_qmm(rows * topk, production_experts);
        require(!eligible || seg::verdicts().find(seg::key(plan, b->shape)).value_or(false),
                "benchmark would use the stock route twice");
        for (const bool skew : {false, true}) {
            const auto x = tokens(rows, hidden);
            const auto sel = routing(rows, production_experts, skew, 24);
            mx::eval(x, sel.indices, sel.weights);
            const auto stock = [&] { return routed(x, sel, weights, 10.0f, false); };
            const auto fused = [&] { return routed(x, sel, weights, 10.0f, true); };
            require(same(fused(), stock()), "production benchmark input differs from stock");
            for (int pair = 0; pair < pairs; ++pair) {
                double a, b_ms;
                if (pair % 2 == 0) {
                    a = evict_and_time(eviction, stock);
                    b_ms = evict_and_time(eviction, fused);
                } else {
                    b_ms = evict_and_time(eviction, fused);
                    a = evict_and_time(eviction, stock);
                }
                std::printf("%d,%d,3,%s,%d,%s,%.6f,%.6f,%s,%d,%d,%d,%d\n", rows, gu_bits,
                            skew ? "skewed" : "uniform", pair, pair % 2 == 0 ? "AB" : "BA", a, b_ms,
                            eligible ? "nax" : "stock",
                            plan.sched, plan.bm, plan.bk, plan.gx);
                std::fflush(stdout);
            }
        }
    }
}

void check_k64_cancellation_parity() {
    namespace gp = vf::glm_prefill_moe;
    const char* prev_env = std::getenv(env);
    const std::optional<std::string> saved_env = prev_env ? std::optional<std::string>(prev_env) : std::nullopt;
    const auto restore_env = [&] {
        if (saved_env) {
            setenv(env, saved_env->c_str(), 1);
        } else {
            unsetenv(env);
        }
    };
    constexpr int experts = 8;
    constexpr int k_dim = 256;
    constexpr int n_dim = 256;
    constexpr int rows = 96;
    // Construct adversarial K=64 exponent cancellation across K blocks (large opposite-sign
    // blocks with small residual terms) so any reduction-order drift causes >0 ULP mismatch.
    std::vector<float> x_vals(static_cast<size_t>(rows) * k_dim);
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < k_dim; ++k) {
            const int blk = k / 64;
            const float sign = (blk % 2 == 0) ? 1.0f : -1.0f;
            const float mag = (k % 16 == 0) ? (sign * 1024.0f) : (0.015625f * float((r + k) % 7 - 3));
            x_vals[static_cast<size_t>(r) * k_dim + k] = mag;
        }
    }
    const auto x = mx::astype(mx::array(x_vals.data(), {rows, k_dim}, mx::float32), mx::bfloat16);
    const auto sel = routing(rows, experts, true, topk);
    for (const int bits : {2, 3}) {
        auto weights = make_weights(experts, k_dim, n_dim, bits, bits);
        setenv(env, "1", 1);
        seg::prewarm(weights, experts_prefix, k_dim, 7.0f);
        const auto fused_routed = routed(x, sel, weights, 7.0f, true);
        const auto stock = routed(x, sel, weights, 7.0f, false);
        require(same(fused_routed, stock), "K=64 cancellation routed() differs from stock");
        const auto [sorted_idx, sorted_w] = dsv::sort_moe_routes(sel);
        const auto counted = gp::counting_route_maps_weighted(sorted_idx, sorted_w, experts);
        require(counted.has_value(), "counting route sort failed for cancellation check");
        const auto b = seg::banks(weights, experts_prefix, k_dim, 7.0f);
        const auto d = seg::down_bank(weights, experts_prefix, k_dim, experts, n_dim, true);
        require(b.has_value() && d.has_value(), "banks failed for cancellation check");
        const auto sorted_x = mx::expand_dims(mx::take(x, counted->row_map, 0), 1);
        const auto ref_g = mx::gather_qmm(sorted_x, b->gate.weight, b->gate.scales, b->gate.biases,
                                          std::nullopt, counted->sorted_ids, true, seg::group, bits,
                                          "affine", std::nullopt, true);
        const auto ref_u = mx::gather_qmm(sorted_x, b->up.weight, b->up.scales, b->up.biases,
                                          std::nullopt, counted->sorted_ids, true, seg::group, bits,
                                          "affine", std::nullopt, true);
        const auto ref_act = seg::stock_activation(ref_g, ref_u, counted->w_sorted, 7.0f);
        const auto ref_down = mx::gather_qmm(ref_act, d->first.weight, d->first.scales, d->first.biases,
                                             std::nullopt, counted->sorted_ids, true, seg::group, bits,
                                             "affine", std::nullopt, true);
        for (const auto plan : {seg::plan_for_prefill(), seg::plan_for_wide()}) {
            const auto tiles = gp::scan_tiles(counted->sorted_ids, experts, plan);
            const auto act = seg::gate_up(x, b->gate, b->up, counted->row_map, counted->w_sorted,
                                          tiles, bits, 7.0f);
            const auto down = gp::seg_down(ref_act, d->first, tiles, seg::group, bits);
            require(same(act, ref_act), "K=64 cancellation gate_up differs from stock");
            require(same(down, ref_down), "K=64 cancellation seg_down differs from stock");
        }
        mx::synchronize();
        mx::clear_cache();
    }

    // Unclamped unit-weight seg_down cancellation: each 64-column group carries
    // [2^26, 0, -2^26, 1] in slots (0, 1, 2, 32) so stock, db and sb all sum to exact 1.0 per group.
    {
        constexpr int ce = 8;
        constexpr int ck = 256;
        constexpr int cn = 128;
        constexpr int crows = 64;
        const auto sel_c = routing(crows, ce, true, topk);
        const auto [s_idx, s_w] = dsv::sort_moe_routes(sel_c);
        const auto counted = gp::counting_route_maps_weighted(s_idx, s_w, ce);
        require(counted.has_value(), "unit-weight cancellation route sort failed");
        const int croutes = crows * topk;
        std::vector<float> act_vals(static_cast<size_t>(croutes) * ck, 0.0f);
        for (int r = 0; r < croutes; ++r) {
            for (int g = 0; g < ck; g += 64) {
                act_vals[static_cast<size_t>(r) * ck + g + 0] = 67108864.0f;
                act_vals[static_cast<size_t>(r) * ck + g + 1] = 0.0f;
                act_vals[static_cast<size_t>(r) * ck + g + 2] = -67108864.0f;
                act_vals[static_cast<size_t>(r) * ck + g + 32] = 1.0f;
            }
        }
        const auto act = mx::reshape(
            mx::astype(mx::array(act_vals.data(), {croutes, ck}, mx::float32), mx::bfloat16),
            {croutes, 1, ck});
        // Unit dequantized weights: q = 0, scale = 1, bias = 1 => w = 1.0 everywhere.
        for (const int bits : {2, 3}) {
            const auto w_zero = mx::zeros({ce, cn, ck * bits / 32}, mx::uint32);
            const auto s_one = mx::ones({ce, cn, ck / seg::group}, mx::bfloat16);
            const auto b_one = mx::ones({ce, cn, ck / seg::group}, mx::bfloat16);
            const gp::Packed unit_down{w_zero, s_one, b_one};
            const auto ref = mx::gather_qmm(act, unit_down.weight, unit_down.scales, unit_down.biases,
                                            std::nullopt, counted->sorted_ids, true, seg::group, bits,
                                            "affine", std::nullopt, true);
            const auto exact_one = mx::full({croutes, 1, cn}, 1.0f, mx::bfloat16);
            require(same(ref, exact_one), "unit-weight cancellation stock did not cancel to exact 1.0");
            for (const auto plan : {seg::plan_for(), seg::plan_for_prefill(), seg::plan_for_wide()}) {
                const auto tiles = gp::scan_tiles(counted->sorted_ids, ce, plan);
                const auto out = gp::seg_down(act, unit_down, tiles, seg::group, bits);
                require(same(out, ref), "unit-weight cancellation seg_down differs from stock");
            }
        }
        mx::synchronize();
        mx::clear_cache();
    }

    // +4B offset sliced weights verify packed_uint2 (2-bit gate_up) and packed_uint4 (4-bit down).
    {
        constexpr int se = 8;
        constexpr int sk = 256;
        constexpr int sn = 256;
        constexpr int srows = 64;
        const auto sel_s = routing(srows, se, true, topk);
        const auto [s_idx, s_w] = dsv::sort_moe_routes(sel_s);
        const auto counted = gp::counting_route_maps_weighted(s_idx, s_w, se);
        require(counted.has_value(), "sliced-weight route sort failed");
        auto weights = make_weights(se, sk, sn, 2, 4);
        const auto b = seg::banks(weights, experts_prefix, sk, 7.0f);
        const auto d = seg::down_bank(weights, experts_prefix, sk, se, sn, true);
        require(b.has_value() && d.has_value(), "sliced-weight banks failed");
        const auto slice_plus4 = [](const mx::array& aligned) {
            const auto flat = mx::reshape(mx::contiguous(aligned), {-1});
            const auto padded = mx::concatenate({mx::zeros({1}, mx::uint32), flat}, 0);
            mx::eval(padded);
            const auto sliced = mx::slice(padded, {1}, {static_cast<int>(padded.size())});
            return mx::reshape(sliced, aligned.shape());
        };
        const gp::Packed gate_s{slice_plus4(b->gate.weight), b->gate.scales, b->gate.biases};
        const gp::Packed up_s{slice_plus4(b->up.weight), b->up.scales, b->up.biases};
        const gp::Packed down_s{slice_plus4(d->first.weight), d->first.scales, d->first.biases};
        const auto xs = tokens(srows, sk);
        const auto act_s = mx::reshape(tokens(srows * topk, sn), {srows * topk, 1, sn});
        for (const auto plan : {seg::plan_for_prefill(), seg::plan_for_wide()}) {
            const auto tiles = gp::scan_tiles(counted->sorted_ids, se, plan);
            const auto g_aligned = seg::gate_up(xs, b->gate, b->up, counted->row_map, counted->w_sorted,
                                                tiles, 2, 7.0f);
            const auto g_sliced = seg::gate_up(xs, gate_s, up_s, counted->row_map, counted->w_sorted,
                                               tiles, 2, 7.0f);
            require(same(g_sliced, g_aligned), "+4B sliced 2-bit gate_up differs from aligned copy");
            const auto d_aligned = gp::seg_down(act_s, d->first, tiles, seg::group, 4);
            const auto d_sliced = gp::seg_down(act_s, down_s, tiles, seg::group, 4);
            require(same(d_sliced, d_aligned), "+4B sliced 4-bit seg_down differs from aligned copy");
        }
        mx::synchronize();
        mx::clear_cache();
    }

    restore_env();
    std::puts("K=64 cancellation (routed + unit-weight) and +4B sliced packed_uint2/4 parity: 0 ULP");
}

void check_grouped_packed_views() {
    namespace gp = vf::glm_prefill_moe;
    constexpr int e = 8, k = 256, n = 256, rows = 64;
    const auto slice_plus4 = [](const Array& aligned) {
        const auto flat = mx::reshape(aligned, {-1});
        const auto pad = mx::concatenate({mx::zeros({1}, mx::uint32), flat}, 0);
        const auto view = mx::reshape(mx::slice(pad, {1}, {static_cast<int>(pad.size())}), aligned.shape());
        mx::eval(pad, view);
        require(view.data<uint32_t>() == pad.data<uint32_t>() + 1, "packed view lacks a true four-byte offset");
        require(view.nbytes() == aligned.nbytes(), "packed view changed the logical weight size");
        return view;
    };
    constexpr std::array formats{std::array{32, 5, 6}, std::array{64, 6, 5}, std::array{128, 4, 6}};
    const auto sel = routing(rows, e, true, topk);
    const auto [sorted_idx, sorted_w] = dsv::sort_moe_routes(sel);
    const auto maps = gp::counting_route_maps_weighted(sorted_idx, sorted_w, e);
    require(maps.has_value(), "grouped packed view route sort failed");
    const auto tiles = gp::scan_tiles(maps->sorted_ids, e, gp::sb64);
    const auto x = tokens(rows, k);
    const auto sorted_x = mx::expand_dims(mx::take(x, maps->row_map, 0), 1);
    const auto finite = mx::reshape(mx::less(maps->row_map, Array(uint32_t(rows - 3))), {-1, 1, 1});
    const auto poison_values = Array({std::numeric_limits<float>::quiet_NaN(),
                                      std::numeric_limits<float>::infinity(),
                                      -std::numeric_limits<float>::infinity()});
    const auto poison_index = mx::clip(mx::astype(maps->row_map, mx::int32) - Array(rows - 3),
                                      Array(0), Array(2));
    const auto poison_route_w = mx::where(mx::reshape(finite, {-1}), maps->w_sorted,
                                          mx::take(poison_values, poison_index, 0));
    const auto nonfinite = [](const Array& value) {
        const Array exponent(uint16_t{0x7f80});
        return mx::equal(mx::bitwise_and(mx::view(value, mx::uint16), exponent), exponent);
    };
    for (const auto [gs, gate_bits, down_bits] : formats) {
        auto weights = make_weights(e, k, n, gate_bits, down_bits, gs);
        const auto b = seg::banks(weights, experts_prefix, k, 7.0f);
        const auto d = seg::down_bank(weights, experts_prefix, k, e, n, true);
        require(b && d && b->shape.group_size == gs && d->second == down_bits, "grouped banks were rejected");
        require(!seg::banks(weights, experts_prefix, k, 7.0f, false) &&
                !seg::down_bank(weights, experts_prefix, k, e, n, false), "decode accepted a prefill-only format");
        const gp::Packed gate{slice_plus4(b->gate.weight), b->gate.scales, b->gate.biases};
        const gp::Packed up{slice_plus4(b->up.weight), b->up.scales, b->up.biases};
        const gp::Packed down{slice_plus4(d->first.weight), d->first.scales, d->first.biases};
        const auto gather = [&](const Array& input, const gp::Packed& bank, int bits) {
            return mx::gather_qmm(input, bank.weight, bank.scales, bank.biases, std::nullopt, maps->sorted_ids, true,
                                  gs, bits, "affine", std::nullopt, true);
        };
        const auto stock_gate = gather(sorted_x, b->gate, gate_bits);
        const auto stock_up = gather(sorted_x, b->up, gate_bits);
        const auto stock_act = seg::stock_activation(stock_gate, stock_up, maps->w_sorted, 7.0f);
        const auto project = [&](const Array& route_w) {
            return seg::gate_up(x, gate, up, maps->row_map, route_w, tiles, gate_bits, 7.0f, {}, gs);
        };
        const auto act = project(maps->w_sorted);
        const auto output = gp::seg_down(act, down, tiles, gs, down_bits);
        require(same(act, stock_act) && same(output, gather(stock_act, d->first, down_bits)),
                "grouped mixed-bit four-byte view differs from stock");

        const auto stock_poison_act = seg::stock_activation(stock_gate, stock_up, poison_route_w, 7.0f);
        const auto stock_poison = gather(stock_poison_act, d->first, down_bits);
        const auto poison_act = project(poison_route_w);
        const auto poisoned = gp::seg_down(poison_act, down, tiles, gs, down_bits);
        for (const auto& value : {stock_poison, poisoned}) {
            const auto bad = nonfinite(value);
            const auto bad_row = mx::any(bad, -1, true);
            require(mx::all(mx::where(finite, mx::logical_not(bad_row), bad_row)).item<bool>(),
                    "poisoned grouped output must be nonfinite only on poisoned rows");
            require(same(mx::where(finite, value, output), output),
                    "NaN or infinity from one token changed a different token");
        }
    }
    std::puts("grouped packed views and nonfinite isolation: 0 ULP");
}

struct MeasuredBand {
    int first, mid, last;
};

struct AddedPrefill {
    int group, gate, down;
    bool rotated;
    std::array<MeasuredBand, 4> bands;
    bool check_nonfinite_at_all_rows = false;
};

constexpr std::array added_prefill{
    AddedPrefill{64, 2, 4, true, {{{256, 640, 1024}, {1025, 1536, 2048}, {2049, 3072, 4096}}}},
    AddedPrefill{64, 3, 4, true, {{{256, 640, 1024}, {1025, 1536, 2048}, {4097, 6144, 8192}}}},
    AddedPrefill{64, 3, 6, true, {{{256, 640, 1024}, {1025, 1536, 2048}, {2049, 3072, 4096}}}},
    AddedPrefill{64, 4, 6, true, {{{2049, 3072, 4096}}}},
    AddedPrefill{32, 2, 2, false, {{{256, 640, 1024}}}},
    AddedPrefill{32, 2, 2, true, {{{256, 640, 1024}}}},
    AddedPrefill{32, 2, 3, false, {{{256, 640, 1024}}}},
    AddedPrefill{32, 2, 3, true, {{{256, 640, 1024}}}},
    AddedPrefill{32, 2, 4, false, {{{256, 640, 1024}, {1025, 1536, 2048}}}},
    AddedPrefill{32, 2, 4, true, {{{256, 640, 1024}, {1025, 1536, 2048}}}},
    AddedPrefill{32, 3, 3, false, {{{256, 640, 1024}}}},
    AddedPrefill{32, 3, 3, true, {{{256, 640, 1024}}}},
    AddedPrefill{32, 3, 4, true, {{{256, 640, 1024}, {1025, 1536, 2048}}}},
    AddedPrefill{32, 3, 6, false, {{{256, 640, 1024}}}},
    AddedPrefill{32, 3, 6, true, {{{256, 640, 1024}}}},
    AddedPrefill{32, 4, 4, true, {{{256, 640, 1024}, {1025, 1536, 2048}}}},
    AddedPrefill{32, 4, 6, true, {{{256, 640, 1024}}}},
    AddedPrefill{32, 5, 5, true, {{{256, 640, 1024}}}},
    AddedPrefill{32, 5, 6, true, {{{256, 640, 1024}}}},
    AddedPrefill{32, 6, 6, true, {{{256, 640, 1024}}}},
    AddedPrefill{64, 5, 5, true, {{{256, 640, 1024}, {1025, 1536, 2048}, {2049, 3072, 4096}, {4097, 6144, 8192}}}, true},
    AddedPrefill{64, 5, 6, true, {{{256, 640, 1024}, {1025, 1536, 2048}, {2049, 3072, 4096}, {4097, 6144, 8192}}}, true},
    AddedPrefill{64, 6, 6, true, {{{256, 640, 1024}, {1025, 1536, 2048}, {2049, 3072, 4096}, {4097, 6144, 8192}}}, true},
    AddedPrefill{64, 4, 6, true, {{{256, 640, 1024}, {1025, 1536, 2048}, {4097, 6144, 8192}}}, true},
    AddedPrefill{64, 3, 6, true, {{{4097, 6144, 8192}}}, true},
    AddedPrefill{64, 2, 4, true, {{{4097, 6144, 8192}}}, true},
    AddedPrefill{32, 4, 6, true, {{{1025, 1536, 2048}}}, true},
    AddedPrefill{32, 2, 2, true, {{{1025, 1536, 2048}}}, true},
    AddedPrefill{32, 2, 3, true, {{{1025, 1536, 2048}}}, true},
    AddedPrefill{32, 3, 3, true, {{{1025, 1536, 2048}}}, true},
    AddedPrefill{32, 3, 6, true, {{{1025, 1536, 2048}}}, true},
    AddedPrefill{32, 5, 5, true, {{{1025, 1536, 2048}, {4097, 6144, 8192}}}, true},
    AddedPrefill{32, 5, 6, true, {{{1025, 1536, 2048}, {2049, 3072, 4096}, {4097, 6144, 8192}}}, true},
    AddedPrefill{64, 3, 4, true, {{{2049, 3072, 4096}}}, true},
    AddedPrefill{32, 6, 6, true, {{{1025, 1536, 2048}, {2049, 3072, 4096}, {4097, 6144, 8192}}}, true},
    AddedPrefill{32, 2, 2, true, {{{2049, 3072, 4096}}}, true},
    AddedPrefill{32, 2, 3, true, {{{2049, 3072, 4096}, {4097, 6144, 8192}}}, true},
    AddedPrefill{32, 2, 4, true, {{{2049, 3072, 4096}, {4097, 6144, 8192}}}, true},
    AddedPrefill{32, 3, 3, true, {{{2049, 3072, 4096}}}, true},
    AddedPrefill{32, 3, 3, true, {{{4097, 6144, 8192}}}, true},
    AddedPrefill{32, 3, 4, true, {{{2049, 3072, 4096}, {4097, 6144, 8192}}}, true},
    AddedPrefill{32, 3, 6, true, {{{2049, 3072, 4096}, {4097, 6144, 8192}}}, true},
    AddedPrefill{32, 4, 4, true, {{{2049, 3072, 4096}, {4097, 6144, 8192}}}, true},
    AddedPrefill{32, 4, 6, true, {{{2049, 3072, 4096}}}, true},
    AddedPrefill{32, 4, 6, true, {{{4097, 6144, 8192}}}, true},
    AddedPrefill{32, 5, 5, true, {{{2049, 3072, 4096}}}, true},
    AddedPrefill{32, 8, 8, true, {{{256, 640, 1024}, {1025, 1536, 2048}, {2049, 3072, 4096}, {4097, 6144, 8192}}}, true},
    AddedPrefill{128, 2, 2, true, {{{256, 640, 1024}, {1025, 1536, 2048}, {2049, 3072, 4096}, {4097, 6144, 8192}}}, true},
    AddedPrefill{128, 2, 3, true, {{{256, 640, 1024}, {1025, 1536, 2048}, {2049, 3072, 4096}, {4097, 6144, 8192}}}, true},
    AddedPrefill{128, 2, 4, true, {{{256, 640, 1024}, {1025, 1536, 2048}, {2049, 3072, 4096}, {4097, 6144, 8192}}}, true},
    AddedPrefill{128, 3, 3, true, {{{256, 640, 1024}, {1025, 1536, 2048}, {2049, 3072, 4096}, {4097, 6144, 8192}}}, true},
    AddedPrefill{128, 3, 4, true, {{{256, 640, 1024}, {1025, 1536, 2048}, {2049, 3072, 4096}, {4097, 6144, 8192}}}, true},
    AddedPrefill{128, 3, 6, true, {{{256, 640, 1024}, {1025, 1536, 2048}, {2049, 3072, 4096}, {4097, 6144, 8192}}}, true},
    AddedPrefill{128, 4, 4, true, {{{256, 640, 1024}, {1025, 1536, 2048}, {2049, 3072, 4096}, {4097, 6144, 8192}}}, true},
    AddedPrefill{128, 4, 6, true, {{{256, 640, 1024}, {1025, 1536, 2048}, {2049, 3072, 4096}, {4097, 6144, 8192}}}, true},
    AddedPrefill{128, 5, 5, true, {{{1025, 1536, 2048}, {2049, 3072, 4096}, {4097, 6144, 8192}}}, true},
    AddedPrefill{128, 5, 6, true, {{{256, 640, 1024}, {1025, 1536, 2048}, {2049, 3072, 4096}, {4097, 6144, 8192}}}, true},
    AddedPrefill{128, 6, 6, true, {{{256, 640, 1024}, {1025, 1536, 2048}, {2049, 3072, 4096}}}, true},
};

static_assert([] {
    for (const auto& cell : added_prefill) {
        for (const auto& [first, mid, last] : cell.bands) {
            if (first == 0) continue;
            if (first < 256 || last > 8192 || first > last || mid != (first + last) / 2 ||
                (first <= 1024) != (last <= 1024) || (first <= 2048) != (last <= 2048) ||
                (first <= 4096) != (last <= 4096)) {
                return false;
            }
            const seg::Shape shape{hidden, inner, production_experts, cell.gate, 10.0f, cell.group};
            const vf::Quant down{cell.group, cell.down};
            for (const int rows : {first, mid, last}) {
                const auto expected = rows <= 1024 ? seg::gp::sb64 :
                    (rows <= 2048 ? seg::plan_for_prefill() : seg::plan_for_wide());
                if (seg::measured_tile(rows, topk, shape, 20, down, cell.rotated) != expected) return false;
            }
            if (seg::measured_tile(255, topk, shape, 20, down, cell.rotated) ||
                seg::measured_tile(8193, topk, shape, 20, down, cell.rotated) ||
                seg::measured_tile(mid, topk - 1, shape, 20, down, cell.rotated)) return false;
        }
    }
    return true;
}());

void check_grouped_dispatch_table() {
    struct Cell {
        int group, gate, down;
        std::array<int, 9> plain_anchors;
        bool rotated_512;
        std::array<int, 8> rotated_rows{};
        std::array<std::pair<int, int>, 7> plain_ranges{};
    };
    constexpr std::array cells{
        Cell{32, 2, 2, {}, false},
        Cell{32, 2, 3, {}, false},
        Cell{32, 2, 4, {}, false},
        Cell{32, 3, 3, {}, false},
        Cell{32, 3, 6, {}, false},
        Cell{32, 5, 6, {}, false},
        Cell{32, 3, 4, {256, 384, 768, 1536}, true, {384, 768, 1024, 1536, 2048, 4096}},
        Cell{32, 4, 4, {256, 384, 512, 768, 1024, 1536, 2048, 4096, 8192}, true,
             {384, 1024, 1536, 4096, 8192},
             {{{257, 383}, {513, 767}, {769, 1023}, {1025, 1535}, {1537, 2047}, {2049, 4095}}}},
        Cell{32, 4, 6, {256, 384, 512, 768, 1024, 1536, 2048, 4096, 8192}, true,
             {384, 768, 1024, 1536, 2048, 4096, 8192},
             {{{257, 383}, {385, 511}, {513, 767}, {769, 1023}, {1025, 1535}, {1537, 2047}, {2049, 4095}}}},
        Cell{32, 5, 5, {256, 384, 512, 768, 1024, 1536, 2048, 8192}, true},
        Cell{32, 6, 6, {256, 384, 512, 768, 1024, 4096}, false},
        Cell{32, 8, 8, {}, false},
        Cell{64, 2, 3, {}, false},
        Cell{64, 2, 4, {768, 1024, 1536, 2048}, false, {256, 384, 768}},
        Cell{64, 3, 4, {256, 512, 768, 1536, 2048, 8192}, true, {768}, {{{513, 767}}}},
        Cell{64, 3, 6, {256, 1024, 2048}, true, {256, 384, 768, 1024, 1536}},
        Cell{64, 4, 6, {256, 384, 512, 768, 1024, 1536, 2048, 4096, 8192}, true, {256, 384, 4096}, {{{385, 511}}}},
        Cell{64, 5, 5, {512, 768, 1024, 2048}, true, {256, 384, 768, 1024, 1536, 2048, 8192}},
        Cell{64, 5, 6, {256, 384, 512, 768, 1024, 1536, 2048, 4096, 8192}, true,
             {256, 384, 768, 1536, 2048, 8192},
             {{{257, 383}, {385, 511}, {513, 767}, {769, 1023}, {1025, 1535}, {1537, 2047}, {2049, 4095}}}},
        Cell{64, 6, 6, {384, 768, 1024, 1536, 2048, 4096, 8192}, true, {256, 384, 768, 1024, 2048, 4096, 8192}},
        Cell{128, 2, 2, {}, false},
        Cell{128, 2, 3, {}, false},
        Cell{128, 2, 4, {}, false},
        Cell{128, 3, 3, {}, false},
        Cell{128, 3, 4, {}, false},
        Cell{128, 3, 6, {}, false},
        Cell{128, 4, 4, {256, 1024, 2048, 8192}, false},
        Cell{128, 4, 6, {}, false},
        Cell{128, 5, 6, {}, false},
        Cell{128, 6, 6, {}, false},
        Cell{128, 5, 5, {}, false},
    };
    static_assert([](const auto& baseline) {
        for (const auto& cell : baseline) {
            const seg::Shape shape{hidden, inner, production_experts, cell.gate, 10.0f, cell.group};
            const vf::Quant down{cell.group, cell.down};
            const auto retains = [&](int rows, bool rotated) {
                if (rows == 0) return true;
                const auto expected = rows <= 1024 ? seg::gp::sb64 :
                    (rows <= 2048 ? seg::plan_for_prefill() : seg::plan_for_wide());
                return seg::measured_tile(rows, topk, shape, 20, down, rotated) == expected;
            };
            if (cell.rotated_512 && !retains(512, true)) return false;
            for (const int rows : cell.rotated_rows) {
                if (!retains(rows, true)) return false;
            }
            for (const int rows : cell.plain_anchors) {
                if (!retains(rows, false)) return false;
            }
            for (const auto& [first, last] : cell.plain_ranges) {
                if (!retains(first, false) || !retains(last, false)) return false;
            }
        }
        return true;
    }(cells));
    for (const auto& cell : cells) {
        const seg::Shape shape{hidden, inner, production_experts, cell.gate, 10.0f, cell.group};
        for (const bool rotated : {false, true}) {
            std::vector<seg::Plan> expected_plans;
            for (int rows = 255; rows <= 8193; ++rows) {
                const bool previous = rotated
                    ? (rows == 512 && cell.rotated_512) ||
                          std::find(cell.rotated_rows.begin(), cell.rotated_rows.end(), rows) != cell.rotated_rows.end()
                    : std::find(cell.plain_anchors.begin(), cell.plain_anchors.end(), rows) != cell.plain_anchors.end()
                        || std::any_of(cell.plain_ranges.begin(), cell.plain_ranges.end(), [rows](auto range) {
                               return rows >= range.first && rows <= range.second;
                           });
                const bool added = std::any_of(added_prefill.begin(), added_prefill.end(), [&](const auto& add) {
                    return add.group == cell.group && add.gate == cell.gate && add.down == cell.down &&
                           add.rotated == rotated &&
                           std::any_of(add.bands.begin(), add.bands.end(), [rows](auto band) {
                               return rows >= band.first && rows <= band.last;
                           });
                });
                const bool expected = previous || added;
                const auto tile = seg::measured_tile(rows, topk, shape, 20, {cell.group, cell.down}, rotated);
                require(tile.has_value() == expected, "grouped dispatch changed at an anchor or interval boundary");
                if (!tile) continue;
                const auto plan = rows <= 1024 ? seg::gp::sb64 :
                    (rows <= 2048 ? seg::plan_for_prefill() : seg::plan_for_wide());
                require(*tile == plan, "grouped dispatch selected a different plan");
                if (std::find(expected_plans.begin(), expected_plans.end(), plan) == expected_plans.end()) {
                    expected_plans.push_back(plan);
                }
            }
            const auto warm = seg::measured_prefill_plans(shape, 20, {cell.group, cell.down}, rotated);
            require(static_cast<size_t>(std::count_if(warm.begin(), warm.end(), [](const auto& plan) {
                        return plan.has_value();
                    })) == expected_plans.size(),
                    "prewarm plan count did not deduplicate row counts");
            for (const auto plan : expected_plans) {
                require(std::count(warm.begin(), warm.end(), std::optional{plan}) == 1,
                        "prewarm missed or repeated a measured plan");
            }
        }
    }
    std::puts("grouped anchors, measured ranges, and unique prewarm plans");
}

void check_new_measured_prefill() {
    namespace gp = vf::glm_prefill_moe;
    struct Cell {
        int gs, gate_bits, down_bits, rows;
        bool rotated;
        float limit = 11.0f;
        int unmeasured_rows = 4097;
    };
    constexpr std::array cases{
        Cell{64, 2, 4, 768, false},
        Cell{64, 5, 6, 512, false},
        Cell{32, 4, 6, 256, false},
        Cell{128, 4, 4, 256, false},
        Cell{64, 3, 4, 512, true},
        Cell{64, 2, 4, 256, true, 10.0f, 8193},
        Cell{64, 2, 4, 768, true, 10.0f, 8193},
        Cell{64, 5, 5, 8192, true, 10.0f, 8193},
        Cell{64, 4, 6, 448, false, 10.0f},
    };
    for (const auto [gs, gate_bits, down_bits, rows, rotated, limit, unmeasured_rows] : cases) {
        const int cores = gp::gpu_cores();
        const seg::Shape shape{hidden, inner, production_experts, gate_bits, limit, gs};
        const seg::DownShape dshape{hidden, inner, production_experts, down_bits, gs};
        require(!seg::measured_tile(8193, topk, shape, 20, {gs, down_bits}, rotated) &&
                !seg::measured_tile(rows, topk - 1, shape, 20, {gs, down_bits}, rotated),
                "unmeasured grouped geometry selected a plan");
        const auto plan = seg::measured_tile(rows, topk, shape, cores, {gs, down_bits}, rotated);
        require(plan.has_value() == (cores == 20), "grouped measured dispatch changed");
        if (!plan) continue;

        auto weights = make_weights(production_experts, hidden, inner, gate_bits, down_bits, gs);
        if (rotated) rotate_down(weights, inner, 256);
        const auto gate_key = seg::key(*plan, shape);
        auto other_group = shape;
        other_group.group_size = gs == 32 ? 128 : 32;
        require(seg::key(*plan, other_group) != gate_key, "gate qualification key aliases group sizes");
        const auto down_key = seg::down_key(*plan, dshape);
        auto other_down_group = dshape;
        other_down_group.group_size = other_group.group_size;
        require(seg::down_key(*plan, other_down_group) != down_key, "down qualification key aliases group sizes");
        const auto before_down = seg::down_calls;
        const auto before_sort = gp::usage.route_sort_calls;
        const auto gate_before = seg::verdicts().find(gate_key);
        setenv(env, "0", 1);
        seg::prewarm(weights, experts_prefix, hidden, limit);
        require(seg::verdicts().find(gate_key) == gate_before, "disabled prewarm changed a gate verdict");
        setenv(env, "1", 1);
        seg::prewarm(weights, experts_prefix, hidden, limit);
        seg::prewarm(weights, experts_prefix, hidden, limit);
        require(seg::verdicts().find(gate_key).value_or(false) &&
                seg::down_verdicts().find(down_key).value_or(false), "grouped prewarm missed the measured pair");
        require(seg::down_calls == before_down && gp::usage.route_sort_calls == before_sort,
                "repeated grouped prewarm changed request counters");

        const auto x = tokens(rows, hidden);
        const auto sel = routing(rows, production_experts, true, 24);
        const auto fused = routed(x, sel, weights, limit, true);
        require(seg::down_calls == before_down + 1, "measured grouped down did not dispatch");
        const auto stock = routed(x, sel, weights, limit, false);
        require(seg::down_calls == before_down + 1 && same(fused, stock),
                "grouped measured route or ENV=0 differs from stock");
        if (!seg::legacy_quant({gs, gate_bits}) && !seg::legacy_quant({gs, down_bits})) {
            const auto fallback_x = tokens(unmeasured_rows, hidden);
            const auto fallback_sel = routing(unmeasured_rows, production_experts, false, 24);
            const auto fallback = routed(fallback_x, fallback_sel, weights, limit, true);
            require(seg::down_calls == before_down + 1 &&
                    same(fallback, routed(fallback_x, fallback_sel, weights, limit, false)),
                    "unmeasured grouped route did not use the stock fallback");
        }
        std::printf("measured grouped prefill group=%d gate=%d down=%d rows=%d rotated=%d: 0 ULP\n",
                    gs, gate_bits, down_bits, rows, rotated);
    }
    mx::clear_cache();
}

void check_added_measured_prefill() {
    const int cores = seg::gp::gpu_cores();
    if (cores != 20) return;
    constexpr float limit = 10.0f;
    for (const auto& cell : added_prefill) {
        auto weights = make_weights(production_experts, hidden, inner, cell.gate, cell.down, cell.group);
        if (cell.rotated) rotate_down(weights, inner, 256);
        setenv(env, "1", 1);
        seg::prewarm(weights, experts_prefix, hidden, limit);
        const seg::Shape shape{hidden, inner, production_experts, cell.gate, limit, cell.group};
        const seg::DownShape down{hidden, inner, production_experts, cell.down, cell.group};
        for (const auto& band : cell.bands) {
            if (band.first == 0) continue;
            for (const int rows : {band.first, band.mid, band.last}) {
                const auto plan = seg::measured_tile(rows, topk, shape, cores, {cell.group, cell.down}, cell.rotated);
                require(plan && seg::verdicts().find(seg::key(*plan, shape)).value_or(false) &&
                        seg::down_verdicts().find(seg::down_key(*plan, down)).value_or(false),
                        "prewarm missed an added prefill band");
                const auto x = tokens(rows, hidden);
                for (const bool skew : {false, true}) {
                    auto sel = routing(rows, production_experts, skew, 24);
                    const auto before = seg::down_calls;
                    const auto fused = routed(x, sel, weights, limit, true);
                    const auto stock = routed(x, sel, weights, limit, false);
                    require(seg::down_calls == before + 1 && same(fused, stock),
                            "added prefill band did not dispatch at 0 ULP");
                    if (rows == band.mid || cell.check_nonfinite_at_all_rows) {
                        constexpr auto infinity = std::numeric_limits<float>::infinity();
                        const auto ids = mx::reshape(mx::arange(rows), {rows, 1});
                        const auto finite = ids >= Array(3);
                        const auto poisons = mx::where(ids == Array(0), Array(std::numeric_limits<float>::quiet_NaN()),
                                                       mx::where(ids == Array(1), Array(infinity), Array(-infinity)));
                        sel.weights = mx::where(finite, sel.weights, poisons);
                        const auto poisoned = routed(x, sel, weights, limit, true);
                        const auto bad = mx::any(mx::logical_not(mx::isfinite(poisoned)), -1, true);
                        require(seg::down_calls == before + 2 &&
                                mx::all(mx::equal(bad, mx::logical_not(finite))).item<bool>() &&
                                same(mx::where(finite, poisoned, fused), fused),
                                "NaN or infinity from one prefill token changed another token");
                    }
                    std::printf("added prefill group=%d gate=%d down=%d rows=%d rotated=%d skew=%d: 0 ULP\n",
                                cell.group, cell.gate, cell.down, rows, cell.rotated, skew);
                }
                mx::synchronize();
            }
        }
        mx::clear_cache();
    }
}

void check_wide_bits_and_tail_lane() {
    namespace gp = vf::glm_prefill_moe;
    require(!seg::stock_uses_sorted_qmm(64, 0), "stock_uses_sorted_qmm must reject zero experts");

    constexpr int experts = 16;
    constexpr int w_hidden = 512;
    constexpr int w_inner = 256;
    dsv::Config cfg;
    cfg.swiglu_limit = 7.0f;

    for (const int bits : {4, 8}) {
        auto weights = make_weights(experts, w_hidden, w_inner, bits, bits);
        require(!seg::banks(weights, experts_prefix, w_hidden, 7.0f, false).has_value(),
                "verify banks() unexpectedly accepted wide bits");
        const auto b = seg::banks(weights, experts_prefix, w_hidden, 7.0f, true);
        require(b.has_value() && b->shape.bits == bits, "prefill banks() rejected wide bits");

        setenv(env, "1", 1);
        seg::prewarm(weights, experts_prefix, w_hidden, 7.0f);
        for (const auto plan : {seg::plan_for(), seg::plan_for_prefill(), seg::plan_for_wide()}) {
            require(seg::verdicts().find(seg::key(plan, b->shape)).value_or(false),
                    "prewarm did not qualify wide-bit gate_up plan");
            require(seg::down_verdicts().find(
                        seg::down_key(plan, {w_hidden, w_inner, experts, bits})).value_or(false),
                    "prewarm did not qualify wide-bit down plan");
        }

        // Heterogeneous tail-lane cohort (min_lane_len=1 < 64, total routes/E = 64*6/16 = 24 >= 4).
        // Under exact precision (nax_prefill=false, verify_nax=false), tail-lane cohorts must stay
        // on the unsorted path to preserve W>1 == W=1 width invariance.
        const int rows = 64;
        const auto x = tokens(rows, w_hidden);
        const auto sel = routing(rows, experts, true, topk);
        const auto before_exact_down = seg::down_calls;
        const auto before_exact_sort = gp::usage.route_sort_calls;
        setenv(env, "1", 1);
        const auto exact_tail = dsv::moe_forward_routed(
            x, sel, weights, ffn, cfg, false, 1, nullptr, false, nullptr, 0, false);
        mx::eval(exact_tail);
        require(seg::down_calls == before_exact_down && gp::usage.route_sort_calls == before_exact_sort,
                "exact tail-lane cohort unexpectedly entered sorted NAX MoE");

        // Under C_DS41_PREFILL (verify_nax=false, nax_prefill=true), heterogeneous tail-lane
        // cohorts must enter sorted NAX MoE and match stock sorted QMM at 0 ULP.
        const auto before_down = seg::down_calls;
        const auto before_sort = gp::usage.route_sort_calls;
        setenv(env, "1", 1);
        const auto tail_fused = dsv::moe_forward_routed(
            x, sel, weights, ffn, cfg, false, 1, nullptr, false, nullptr, 0, true);
        require(seg::down_calls == before_down + 1 && gp::usage.route_sort_calls == before_sort + 1,
                "heterogeneous tail-lane cohort did not enter sorted NAX MoE under nax_prefill");
        setenv(env, "0", 1);
        const auto tail_stock = dsv::moe_forward_routed(
            x, sel, weights, ffn, cfg, false, 1, nullptr, false, nullptr, 0, true);
        require(same(tail_fused, tail_stock), "wide-bit tail-lane NAX MoE differs from stock");

        // Hessian tap still requires eff_min_lane >= 64 even when nax_prefill is enabled.
        dsv::HessianTap tap;
        bool threw = false;
        try {
            (void)dsv::moe_forward_routed(
                x, sel, weights, ffn, cfg, false, 1, &tap, false, nullptr, 0, true);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, "Hessian tap with min_lane_len=1 did not reject");
        mx::synchronize();
        mx::clear_cache();
    }

    // Production 384-expert geometry with L=64 (64*6 = 384 < 1536 <= 256*6):
    // exact precision must keep W=4 bit-identical to W=1 (unsorted), while
    // nax_prefill=true must allow W=4 to enter sorted NAX MoE.
    {
        auto weights = make_weights(production_experts, w_hidden, w_inner, 4, 4);
        setenv(env, "1", 1);
        seg::prewarm(weights, experts_prefix, w_hidden, 7.0f);
        constexpr int lane_len = 64;
        constexpr int width = 4;
        const int total_rows = lane_len * width;
        const auto x4 = tokens(total_rows, w_hidden);
        const auto sel4 = routing(total_rows, production_experts, true, 24);

        const auto before_exact_down = seg::down_calls;
        const auto before_exact_sort = gp::usage.route_sort_calls;
        const auto exact_w4 = dsv::moe_forward_routed(
            x4, sel4, weights, ffn, cfg, false, lane_len, nullptr, false, nullptr, 0, false);
        require(seg::down_calls == before_exact_down && gp::usage.route_sort_calls == before_exact_sort,
                "exact E=384 L=64 W=4 unexpectedly entered sorted NAX MoE");
        std::vector<Array> w1_parts;
        w1_parts.reserve(width);
        for (int i = 0; i < width; ++i) {
            const int start = i * lane_len;
            const auto xi = mx::slice(x4, {start, 0}, {start + lane_len, w_hidden});
            const dsv::GateSelection sel_i{
                mx::slice(sel4.indices, {start, 0}, {start + lane_len, topk}),
                mx::slice(sel4.weights, {start, 0}, {start + lane_len, topk}),
            };
            w1_parts.push_back(dsv::moe_forward_routed(
                xi, sel_i, weights, ffn, cfg, false, lane_len, nullptr, false, nullptr, 0, false));
        }
        const auto exact_w1 = mx::concatenate(w1_parts, 0);
        require(same(exact_w4, exact_w1), "exact E=384 L=64 W=4 differs from W=1");

        const auto before_nax_down = seg::down_calls;
        const auto before_nax_sort = gp::usage.route_sort_calls;
        const auto nax_w4 = dsv::moe_forward_routed(
            x4, sel4, weights, ffn, cfg, false, lane_len, nullptr, false, nullptr, 0, true);
        require(seg::down_calls == before_nax_down + 1 && gp::usage.route_sort_calls == before_nax_sort + 1,
                "nax_prefill E=384 L=64 W=4 did not enter sorted NAX MoE");
        setenv(env, "0", 1);
        const auto nax_stock = dsv::moe_forward_routed(
            x4, sel4, weights, ffn, cfg, false, lane_len, nullptr, false, nullptr, 0, true);
        require(same(nax_w4, nax_stock), "nax_prefill E=384 L=64 W=4 differs from stock");
        mx::synchronize();
        mx::clear_cache();
    }

    unsetenv(env);
    std::puts("wide-bit oQ4e/oQ8e banks and heterogeneous tail-lane sorted NAX MoE: 0 ULP");
}

} // namespace

int main(int argc, char** argv) {
    try {
        require(mx::metal::is_nax_available() || argc == 1, "benchmark requires a NAX GPU");
        if (!mx::metal::is_nax_available()) {
            std::puts("SKIP: requires a NAX GPU");
            return 0;
        }
        mx::set_default_device(mx::Device::gpu);
        if (argc >= 2 && std::string_view(argv[1]) == "--bench") {
            require(argc == 5, "usage: --bench <w13_bits> <pairs> <primary|all>");
            const int bits = std::stoi(argv[2]);
            const int pairs = std::stoi(argv[3]);
            require((bits == 2 || bits == 3) && pairs > 0, "invalid benchmark bits or pair count");
            const std::string_view window = argv[4];
            require(window == "primary" || window == "all", "invalid benchmark row selection");
            std::puts("rows,w13_bits,w2_bits,distribution,pair,order,stock_ms,seg_ms,"
                      "default_route,gate_sched,gate_bm,gate_bk,gate_gx");
            bench(bits, pairs, window == "primary");
        } else {
            require(argc == 1, "unknown option");
            unsetenv(route_maps_env);
            unsetenv(route_sort_env);
            check_exact_cohort_gate();
            check_single_tg_route_maps();
            check_counting_route_maps_384();
            check_seg_down_guards_and_standalone();
            check_tail_and_fallback();
            check_verify_nax_routed();
            check_production_widths();
            check_wide_bits_and_tail_lane();
            check_production_prefill_dispatch();
            check_measured_prefill();
            check_grouped_packed_views();
            check_grouped_dispatch_table();
            check_new_measured_prefill();
            check_added_measured_prefill();
            check_k64_cancellation_parity();
            check_gate_rejects_expert_count_mismatch();
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
    return 0;
}
