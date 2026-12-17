// DeepSeek-V4.1 sorted routed MoE NAX parity and cold DRAM microbenchmark.
// Build and run with tools/run_native_tests.py --suite native_dsv41_prefill_seg.
// Run the resulting binary with --bench for paired production-geometry timings.

#include "deepseek41_block.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
    auto words = mx::arange(size, mx::uint32) + Array(seed);
    words = mx::bitwise_xor(words, mx::right_shift(words, Array(16u))) * Array(0x7feb352du);
    words = mx::bitwise_xor(words, mx::right_shift(words, Array(15u))) * Array(0x846ca68bu);
    return mx::reshape(mx::bitwise_xor(words, mx::right_shift(words, Array(16u))), shape);
}

vf::Weights make_weights(int experts, int width, int expansion, int gu_bits, int down_bits) {
    vf::Weights weights;
    const auto add = [&](const std::string& name, int n, int k, int bits, uint32_t seed) {
        auto words = hashed_words({experts, n, k * bits / 32}, experts * n * (k * bits / 32), seed);
        auto scales = mx::astype(mx::remainder(mx::arange(experts * n * (k / 64)), Array(31)), mx::float32);
        scales = mx::reshape((scales + Array(1.0f)) * Array(0.002f), {experts, n, k / 64});
        auto biases = mx::astype(scales * Array(-float(1 << (bits - 1)) + 0.25f), mx::bfloat16);
        scales = mx::astype(scales, mx::bfloat16);
        mx::eval(words, scales, biases);
        weights.tensors.emplace(name + ".weight", std::move(words));
        weights.tensors.emplace(name + ".scales", std::move(scales));
        weights.tensors.emplace(name + ".biases", std::move(biases));
        weights.overrides.emplace(name, vf::Quant{64, bits});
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

    const std::vector<uint8_t> image{255};
    const std::vector<uint8_t> trailing_image{0, 1};
    const std::vector<uint8_t> empty;
    std::vector<const std::vector<uint8_t>*> masks(rows, nullptr);
    for (const bool masked : {false, true}) {
        std::vector<uint8_t> image_rows;
        if (masked) {
            masks.front() = masks[16] = masks.back() = &image;
            masks[15] = &trailing_image;
            masks[17] = &empty;
            image_rows.resize(rows, 0);
            image_rows.front() = image_rows[16] = image_rows.back() = 1;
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
                for (const auto plan : {seg::plan_for(), seg::plan_for_wide()}) {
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

    // Density gate (BM=32 for <= 32 routes/expert, BM=64 for <= 64 routes/expert,
    // > 64 routes/expert falls back to stock) and standalone seg_down when gu_bits=4.
    require(seg::plan_for(32 * production_experts, production_experts).bm == 32 &&
            seg::plan_for(32 * production_experts + 1, production_experts).bm == 64,
            "plan_for density threshold mismatch");
    constexpr int experts = 32;
    for (const int gu_bits : {4, 2}) {
        for (const int down_bits : {2, 3, 4, 8}) {
            auto weights = make_weights(experts, 512, 256, gu_bits, down_bits);
            setenv(env, "1", 1);
            seg::prewarm(weights, experts_prefix, 512, 7.0f);
            for (const auto p : {plan, seg::plan_for_wide()}) {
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

    // Exact equality boundaries: E=24, topk=6 => 32*E=768 (N=128), 64*E=1536 (N=256).
    {
        struct BoundaryCase {
            int rows;
            int bm;
            uint64_t down_delta;
        };
        constexpr int boundary_experts = 24;
        constexpr std::array<BoundaryCase, 4> boundary_cases{{
            {128, 32, 1u},
            {129, 64, 1u},
            {256, 64, 1u},
            {257, 64, 0u},
        }};
        auto weights = make_weights(boundary_experts, 512, 256, 2, 3);
        setenv(env, "1", 1);
        seg::prewarm(weights, experts_prefix, 512, 7.0f);
        for (const auto& c : boundary_cases) {
            require(seg::plan_for(c.rows * topk, boundary_experts).bm == c.bm,
                    "exact boundary plan_for BM mismatch");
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
    const auto plan = seg::plan_for();
    const auto key = seg::key(plan, b->shape);
    const auto dkey = seg::down_key(plan, {x.shape(1), tail, tail_experts, 3});
    const auto stock = routed(x, sel, weights, 7.0f, false);
    const auto before_unseen = seg::down_calls;
    require(same(routed(x, sel, weights, 7.0f, true), stock) &&
            !seg::verdicts().find(key).has_value() &&
            !seg::down_verdicts().find(dkey).has_value() &&
            seg::down_calls == before_unseen, "a request qualified an unseen specialization");
    seg::prewarm(weights, experts_prefix, x.shape(1), 7.0f);
    const vf::glm_prefill_moe::Plan tail_plan{0, 64, 128, vf::glm_prefill_moe::seg_gx, 0};
    require(seg::qualify(tail_plan, b->shape), "a partial K step differs from stock");
    require(seg::verdicts().find(key).value_or(false), "load failed to qualify K-tail fixture");
    require(seg::down_verdicts().find(dkey).value_or(false), "load failed to qualify K-tail down fixture");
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
            check_gate_rejects_expert_count_mismatch();
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
    return 0;
}
