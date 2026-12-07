// GLM-5.3 cohort prefill parity and phase timing.
//
//   c++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" tests/native_glm_cohort_prefill.cpp \
//     -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc \
//     -framework Foundation -framework Metal -o target/native_glm_cohort_prefill
//   target/native_glm_cohort_prefill [moe|hc|router|mla ...]
//
// Every check is bitwise (0 ULP) against the stock path at the real 4,096-row
// cohort shape: C1 sorted MoE on one shared 128-row tile list (NAX hosts only),
// C2 chained hyper connections, C3 fused router + counting-sort route maps,
// C4 merged W=1 MLA segments.

#include "glm_cohort_prefill.hpp"
#include "mlx/config.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace vf;
using Clock = std::chrono::steady_clock;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class Run>
double median_ms(Run run, int samples = 9) {
    std::vector<double> times;
    for (int i = -2; i < samples; ++i) {
        const auto start = Clock::now();
        run();
        const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (i >= 0) times.push_back(elapsed);
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

Array random_array(const mx::Shape& shape, int seed, mx::Dtype dtype = mx::bfloat16,
                   float scale = 1.f) {
    return mx::astype(mx::random::normal(shape, mx::float32, 0.f, scale, mx::random::key(seed)),
                      dtype);
}

int count_differences(const Array& a, const Array& b) {
    if (a.shape() != b.shape() || a.dtype() != b.dtype()) return -1;
    const auto bits = a.itemsize() == 2 ? mx::uint16 : mx::uint32;
    return mx::sum(mx::astype(mx::view(a, bits) != mx::view(b, bits), mx::int32)).item<int>();
}

// ---------------------------------------------------------------- C1 MoE

void add_q4_experts(Weights& w, const std::string& prefix, int experts, int out_dim, int in_dim,
                    int seed) {
    auto dense = random_array({experts, out_dim, in_dim}, seed, mx::bfloat16, 0.02f);
    auto q = mx::quantize(dense, 64, 4);
    mx::eval(q);
    w.tensors.emplace(prefix + ".weight", q[0]);
    w.tensors.emplace(prefix + ".scales", q[1]);
    w.tensors.emplace(prefix + ".biases", q[2]);
}

void test_moe() {
    namespace pm = glm_prefill_moe;
    if (!mx::metal::is_nax_available()) {
        std::cout << "C1 skipped: no NAX on this GPU" << std::endl;
        return;
    }
    check(pm::seg_available(pm::seg128), "C1 128-row schedule probe failed");
    constexpr int rows = 4096;
    constexpr int experts = glm53::routed;
    Weights w;
    w.defaults = {64, 4};
    const std::string layer = "model.language_model.layers.3.mlp";
    const std::string sw = layer + ".switch_mlp.";
    add_q4_experts(w, sw + "gate_proj", experts, pm::intermediate, pm::hidden, 101);
    add_q4_experts(w, sw + "up_proj", experts, pm::intermediate, pm::hidden, 102);
    add_q4_experts(w, sw + "down_proj", experts, pm::hidden, pm::intermediate, 103);
    auto x = random_array({rows, pm::hidden}, 104);
    // Skewed top-8 routing: distinct experts per token, popularity ~ Zipf-like.
    std::mt19937 rng(20261205u);
    std::vector<uint32_t> raw(rows * pm::active_experts);
    std::vector<float> raw_w(rows * pm::active_experts);
    std::vector<double> popularity(experts);
    for (int e = 0; e < experts; ++e) popularity[e] = 1.0 / (1.0 + 0.02 * ((e * 97) % experts));
    std::discrete_distribution<int> pick(popularity.begin(), popularity.end());
    for (int t = 0; t < rows; ++t) {
        std::set<int> chosen;
        while (chosen.size() < pm::active_experts) chosen.insert(pick(rng));
        int s = 0;
        for (int e : chosen) {
            raw[t * pm::active_experts + s] = e;
            raw_w[t * pm::active_experts + s] = float(1 + rng() % 64) / 160.f;
            ++s;
        }
    }
    const Array ids(raw.data(), {rows, pm::active_experts}, mx::uint32);
    const Array weights(raw_w.data(), {rows, pm::active_experts}, mx::float32);
    mx::eval(x, ids, weights);

    auto flat = mx::reshape(ids, {-1});
    auto order = mx::argsort(flat);
    auto sorted = mx::take(flat, order, 0);
    auto [row_map, inverse] = pm::invert_order_and_row_map(order, pm::active_experts);
    mx::eval(sorted, row_map, inverse);
    auto packed = [&](const std::string& name) {
        return pm::Packed{w.get(sw + name + ".weight"), w.get(sw + name + ".scales"),
                          w.get(sw + name + ".biases")};
    };
    const auto gate = packed("gate_proj");
    const auto up = packed("up_proj");
    const auto down = packed("down_proj");
    const int routes = rows * pm::active_experts;
    check(pm::plan_for(routes, experts, pm::hidden, 2 * pm::intermediate) == pm::seg128,
          "C1 plan is not the 128-row schedule");

    auto tiles = pm::scan_tiles(sorted, experts, pm::seg128);
    auto ref_act = pm::reference_gate_up(x, gate, up, sorted, row_map);
    auto old_act = pm::mapped_gate_up(x, gate, up, sorted, row_map);
    auto seg_act = pm::seg_gate_up(x, gate, up, row_map, tiles, routes, 64, 4);
    auto stock_down = [&](const Array& a) {
        return mx::gather_qmm(a, down.weight, down.scales, down.biases, std::nullopt, sorted, true,
                              64, 4, "affine", std::nullopt, true);
    };
    auto ref_down = stock_down(ref_act);
    auto seg_down = pm::seg_down(ref_act, down, tiles, 64, 4);
    const int act_old = count_differences(old_act, ref_act);
    const int act_seg = count_differences(seg_act, ref_act);
    const int down_seg = count_differences(seg_down, ref_down);
    const double old_act_ms = median_ms([&] { mx::eval(pm::mapped_gate_up(x, gate, up, sorted, row_map)); });
    const double seg_act_ms = median_ms([&] {
        auto t = pm::scan_tiles(sorted, experts, pm::seg128);
        mx::eval(pm::seg_gate_up(x, gate, up, row_map, t, routes, 64, 4));
    });
    const double stock_down_ms = median_ms([&] { mx::eval(stock_down(ref_act)); });
    const double seg_down_ms = median_ms([&] { mx::eval(pm::seg_down(ref_act, down, tiles, 64, 4)); });
    std::cout << "C1 gate_up routes=" << routes << " old_diff=" << act_old << " seg_diff=" << act_seg
              << " old_ms=" << old_act_ms << " seg_ms=" << seg_act_ms << std::endl;
    std::cout << "C1 down seg_diff=" << down_seg << " stock_ms=" << stock_down_ms
              << " seg_ms=" << seg_down_ms << std::endl;
    check(act_old == 0 && act_seg == 0 && down_seg == 0, "C1 routed products changed");

    // The whole sorted MoE through glm53::moe, shared tiles on and off.
    glm_decode_moe::State state;
    auto run = [&](const char* seg) {
        setenv("VESPERFORGE_GLM_PREFILL_MOE_SEG", seg, 1);
        return glm53::moe(w, layer, x, 3, true, state, nullptr, true,
                          glm_router::Selection{ids, weights});
    };
    auto before = run("0");
    pm::usage = {};
    auto after = run("1");
    mx::eval(before, after);
    check(pm::usage.seg_calls == 1, "C1 moe did not take the shared-tile path");
    const int moe_diff = count_differences(after, before);
    const double before_ms = median_ms([&] { mx::eval(run("0")); });
    const double after_ms = median_ms([&] { mx::eval(run("1")); });
    unsetenv("VESPERFORGE_GLM_PREFILL_MOE_SEG");
    std::cout << "C1 moe rows=" << rows << " differences=" << moe_diff << " before_ms=" << before_ms
              << " after_ms=" << after_ms << " saved_x42_ms=" << (before_ms - after_ms) * 42
              << std::endl;
    check(moe_diff == 0, "C1 MoE output changed");
}

// ---------------------------------------------------------------- C2 HC chain

struct HcFixture {
    Weights w;
    Array norm;
};

HcFixture hc_fixture(int sites) {
    using namespace glm_hc_prefill;
    HcFixture f{{}, random_array({hidden}, 63, mx::bfloat16, 0.1f) + Array(1.f, mx::bfloat16)};
    for (int s = 0; s < sites; ++s) {
        const auto p = "hc" + std::to_string(s) + "_";
        f.w.tensors.emplace(p + "fn", random_array({mixes, width}, 70 + s, mx::float32, 0.03f));
        f.w.tensors.emplace(p + "scale", mx::ones({3}, mx::float32));
        f.w.tensors.emplace(p + "base", random_array({mixes}, 90 + s, mx::float32, 0.03f));
        mx::eval(f.w.get(p + "fn"), f.w.get(p + "base"), f.w.get(p + "scale"));
    }
    mx::eval(f.norm);
    return f;
}

void test_hc() {
    using namespace glm_hc_prefill;
    constexpr int sites = 4;
    auto f = hc_fixture(sites);
    // A branch that depends on its input (BF16 [rows, 4096] -> same shape).
    const auto mix = random_array({hidden, hidden}, 99, mx::bfloat16, 0.02f);
    mx::eval(mix);
    auto branch = [&](const Array& h) { return mx::matmul(h, mix); };
    for (int rows : {2048, 4096}) {
        auto residual = random_array({rows, streams, hidden}, 62);
        mx::eval(residual);
        // Probe (first eligible call) and the per-kernel identity.
        auto first = glm53::hyper_prefill_status(f.w, "hc0_", residual, f.norm);
        check(first && first->chain, "C2 chain probe failed");
        const auto mode = chain_scores(rows);
        check(mode.has_value(), "C2 chain route unavailable");
        const auto& on = status_slot();
        auto input = glm53::hyper_prefill_input(f.w, "hc0_", residual, f.norm, *first);
        auto out = branch(input.branch);
        mx::eval(out, input.post, input.comb);
        const auto& fn = f.w.get("hc1_fn");
        const auto scale = f.w.get("hc1_scale");
        const auto base = f.w.get("hc1_base");
        auto separate = [&] {
            auto y = expand(residual, out, input.post, input.comb, on.expand_mode);
            auto s = invariant_scores(y, fn, glm53::eps);
            auto pre = collapse(s, y, scale, base, f.norm, glm53::eps, on.collapse_order);
            return std::pair{y, pre};
        };
        auto fused = [&] {
            return chain(residual, out, input.post, input.comb, fn, scale, base, f.norm,
                         glm53::eps, mode->partitions, mode->stock_tree, on.expand_mode,
                         on.collapse_order);
        };
        auto [y, pre] = separate();
        auto c = fused();
        const int differences = count_differences(c.residual, y) +
            count_differences(c.pre.branch, pre.branch) + count_differences(c.pre.pre, pre.pre) +
            count_differences(c.pre.post, pre.post) + count_differences(c.pre.comb, pre.comb);
        const double separate_ms = median_ms([&] {
            auto r = separate();
            mx::eval(r.first, r.second.branch, r.second.post, r.second.comb);
        });
        const double chain_ms = median_ms([&] {
            auto r = fused();
            mx::eval(r.residual, r.pre.branch, r.pre.post, r.pre.comb);
        });
        glm_hc_prefill::chain_threads = 512;
        auto c512 = fused();
        const int differences512 = count_differences(c512.residual, y) +
            count_differences(c512.pre.branch, pre.branch) + count_differences(c512.pre.post, pre.post) +
            count_differences(c512.pre.comb, pre.comb) + count_differences(c512.pre.pre, pre.pre);
        const double chain512_ms = median_ms([&] {
            auto r = fused();
            mx::eval(r.residual, r.pre.branch, r.pre.post, r.pre.comb);
        });
        glm_hc_prefill::chain_threads = 256;
        check(differences512 == 0, "C2 512-thread chain changed");
        glm_hc_prefill::chain_tile_rows = 8;
        auto c8 = fused();
        const int differences8 = count_differences(c8.residual, y) +
            count_differences(c8.pre.branch, pre.branch) + count_differences(c8.pre.post, pre.post) +
            count_differences(c8.pre.comb, pre.comb) + count_differences(c8.pre.pre, pre.pre);
        const double chain8_ms = median_ms([&] {
            auto r = fused();
            mx::eval(r.residual, r.pre.branch, r.pre.post, r.pre.comb);
        });
        glm_hc_prefill::chain_tile_rows = 16;
        check(differences8 == 0, "C2 8-row chain changed");
        std::cout << "C2 rows=" << rows << " partitions=" << mode->partitions
                  << " differences=" << differences << " separate_ms=" << separate_ms
                  << " chain_ms=" << chain_ms << " chain512_ms=" << chain512_ms << " chain_rows8_ms=" << chain8_ms << " saved_x89_ms=" << (separate_ms - chain_ms) * 89
                  << std::endl;
        check(differences == 0, "C2 chained site changed");

        // Four sites end to end: hyper() per site vs the carried chain.
        auto stock_run = [&] {
            Array x = residual;
            for (int s = 0; s < sites; ++s) {
                x = glm53::hyper(f.w, "hc" + std::to_string(s) + "_", x, f.norm, nullptr, branch);
            }
            return x;
        };
        auto chain_run = [&] {
            glm53::PrefillHidden carry{residual};
            for (int s = 0; s < sites; ++s) {
                glm53::hyper_prefill_carry(f.w, "hc" + std::to_string(s) + "_", carry, f.norm, branch);
            }
            return carry.value();
        };
        counts = {};
        auto expected = stock_run();
        auto actual = chain_run();
        const int e2e = count_differences(actual, expected);
        std::cout << "C2 rows=" << rows << " sites=" << sites << " chained=" << counts.chain
                  << " end_to_end_differences=" << e2e << std::endl;
        check(counts.chain == sites - 1 && e2e == 0, "C2 carried chain changed the hidden state");
    }
}

// ---------------------------------------------------------------- C3 router + route maps

void test_router() {
    constexpr int rows = 4096;
    Weights w;
    const std::string name = "mlp";
    w.tensors.emplace(name + ".gate.weight",
                      random_array({glm_router::experts, glm_router::hidden}, 201, mx::bfloat16, 0.02f));
    w.tensors.emplace(name + ".gate.e_score_correction_bias",
                      random_array({glm_router::experts}, 202, mx::bfloat16, 0.05f));
    auto x = random_array({rows, glm_router::hidden}, 203);
    mx::eval(x, w.get(name + ".gate.weight"), w.get(name + ".gate.e_score_correction_bias"));
    for (int segments : {1, 4}) {
        std::vector<glm53::cohort::Span> spans;
        for (int s = 0; s < segments; ++s) spans.push_back({s * rows / segments, rows / segments});
        auto run = [&](const char* on) {
            setenv("VESPERFORGE_GLM_PREFILL_ROUTER_SELECT", on, 1);
            return glm53::cohort::route(w, name, x, spans);
        };
        auto stock = run("0");
        auto fused = run("1");
        check(glm53::cohort::fused_select_available(), "C3 router select probe failed");
        const int diff = count_differences(mx::astype(fused.ids, mx::uint32), mx::astype(stock.ids, mx::uint32)) +
            count_differences(fused.weights, stock.weights);
        const double stock_ms = median_ms([&] { auto r = run("0"); mx::eval(r.ids, r.weights); });
        const double fused_ms = median_ms([&] { auto r = run("1"); mx::eval(r.ids, r.weights); });
        std::cout << "C3 router segments=" << segments << " differences=" << diff
                  << " stock_ms=" << stock_ms << " fused_ms=" << fused_ms << std::endl;
        check(diff == 0, "C3 router selection changed");

        namespace pm = glm_prefill_moe;
        auto ref = pm::stock_route_maps(stock.ids);
        auto got = pm::counting_route_maps(stock.ids, glm_router::experts);
        check(got.has_value(), "C3 counting sort rejected the routes");
        const int maps_diff = count_differences(mx::astype(got->sorted_ids, mx::uint32),
                                                mx::astype(ref.sorted_ids, mx::uint32)) +
            count_differences(mx::astype(got->row_map, mx::uint32), mx::astype(ref.row_map, mx::uint32)) +
            count_differences(mx::astype(got->inverse, mx::uint32), mx::astype(ref.inverse, mx::uint32));
        const double sort_ms = median_ms([&] {
            auto flat = mx::reshape(stock.ids, {-1});
            auto order = mx::argsort(flat);
            auto maps = pm::invert_order_and_row_map(order, pm::active_experts);
            mx::eval(mx::take(flat, order, 0), maps.first, maps.second);
        });
        const double count_ms = median_ms([&] {
            auto m = pm::counting_route_maps(stock.ids, glm_router::experts);
            mx::eval(m->sorted_ids, m->row_map, m->inverse);
        });
        std::cout << "C3 route maps differences=" << maps_diff << " argsort_ms=" << sort_ms
                  << " counting_ms=" << count_ms << std::endl;
        check(maps_diff == 0, "C3 route maps changed");
    }
    check(glm_prefill_moe::route_sort_probe(mx::new_stream(mx::Device::gpu)), "C3 route sort probe failed");
    unsetenv("VESPERFORGE_GLM_PREFILL_ROUTER_SELECT");
}

// ---------------------------------------------------------------- C4 merged W=1 MLA

Weights mla_weights(int width) {
    using namespace glm53;
    Weights w;
    w.defaults = {64, 4};
    int seed = 300;
    const auto dense = [&](const std::string& name, mx::Shape shape, float scale = 0.02f) {
        w.tensors.insert_or_assign(name, random_array(shape, ++seed, mx::bfloat16, scale));
    };
    const auto ones = [&](const std::string& name, int size) {
        w.tensors.insert_or_assign(name, mx::ones({size}, mx::bfloat16));
    };
    constexpr int q_rank = 256;
    const auto mla = layer_name(3) + ".self_attn.";
    dense(mla + "q_a_proj.weight", {q_rank, width});
    ones(mla + "q_a_layernorm.weight", q_rank);
    dense(mla + "q_b_proj.weight", {heads * q_dim, q_rank});
    dense(mla + "kv_a_proj_with_mqa.weight", {rank, width});
    ones(mla + "kv_a_layernorm.weight", rank);
    auto packed = mx::quantize(random_array({heads * 2 * q_dim, rank}, ++seed, mx::bfloat16, 0.02f), 64, 4);
    w.tensors.insert_or_assign(mla + "kv_b_proj.weight", packed[0]);
    w.tensors.insert_or_assign(mla + "kv_b_proj.scales", packed[1]);
    w.tensors.insert_or_assign(mla + "kv_b_proj.biases", packed[2]);
    dense(mla + "o_proj.weight", {width, heads * q_dim});
    const auto index = mla + "indexer.";
    dense(index + "wk.weight", {index_dim, width});
    ones(index + "k_norm.weight", index_dim);
    w.tensors.insert_or_assign(index + "k_norm.bias", mx::zeros({index_dim}, mx::bfloat16));
    dense(index + "index_kpool_compress_gate", {index_dim, width});
    dense(index + "index_kpool_compress_ape", {pool_width, index_dim});
    dense(index + "wq_b.weight", {index_heads * index_dim, q_rank});
    dense(index + "weights_proj.weight", {index_heads, width});
    std::vector<Array> all;
    for (const auto& [name, tensor] : w.tensors) all.push_back(tensor);
    mx::eval(all);
    return w;
}

void test_mla() {
    using namespace glm53;
    if (!mx::metal::is_nax_available()) {
        std::cout << "C4 skipped: no NAX on this GPU" << std::endl;
        return;
    }
    constexpr int width = 512, segment = 1024, warm = 9 * segment, run = 4;
    auto w = mla_weights(width);
    Parameters params;
    params.indexed_prefill = true;
    params.long_indexed_prefill = true;
    auto x = random_array({warm + run * segment, width}, 399, mx::bfloat16, 1.f);
    mx::eval(x);
    std::vector<Cache> session(layers);
    auto call = [&](std::vector<Cache>& states, int begin, int segments) {
        std::vector<GlmSegmentView> views;
        std::vector<cohort::Span> spans;
        for (int s = 0; s < segments; ++s) {
            views.push_back({std::span<Cache>(states), segment, false});
            spans.push_back({s * segment, segment});
        }
        auto rows = cohort::leading_rows(cohort::leading_rows(x, 0, begin + segments * segment), begin,
                                         begin + segments * segment);
        return cohort::mla(w, params, 3, rows, views, spans);
    };
    setenv("VESPERFORGE_GLM_PREFILL_MLA_MERGE", "0", 1);
    for (int b = 0; b < warm; b += segment) {
        auto out = call(session, b, 1);
        std::vector<Array> roots{out};
        retain_cache(session[3], roots, nullptr);
        mx::eval(roots);
    }
    auto stock_states = session;
    auto merged_states = session;
    auto stock = call(stock_states, warm, run);
    setenv("VESPERFORGE_GLM_PREFILL_MLA_MERGE", "1", 1);
    cohort::mla_counts = {};
    auto merged = call(merged_states, warm, run);
    mx::eval(stock, merged);
    check(cohort::mla_counts.merged_runs == 1, "C4 merged MLA path not taken");
    auto& a = stock_states[3];
    auto& b = merged_states[3];
    const int differences = count_differences(merged, stock) +
        count_differences(b.latent.active(), a.latent.active()) +
        count_differences(b.pools.active(), a.pools.active()) +
        (a.keys_tail.has_value() != b.keys_tail.has_value());
    auto timed = [&](const char* on) {
        setenv("VESPERFORGE_GLM_PREFILL_MLA_MERGE", on, 1);
        return median_ms([&] {
            auto states = session;
            auto out = call(states, warm, run);
            std::vector<Array> roots{out};
            retain_cache(states[3], roots, nullptr);
            mx::eval(roots);
        }, 5);
    };
    const double stock_ms = timed("0");
    const double merged_ms = timed("1");
    unsetenv("VESPERFORGE_GLM_PREFILL_MLA_MERGE");
    std::cout << "C4 mla past=" << warm << " segments=" << run << " differences=" << differences
              << " per_segment_ms=" << stock_ms << " merged_ms=" << merged_ms << std::endl;
    check(differences == 0, "C4 merged MLA changed the output or the caches");
}

// ---------------------------------------------------------------- C5 dense probe

// The 128-row segmented schedule on a dense projection (one expert, every row
// routed to it) against stock quantized_matmul: bitwise and wall clock.
void test_dense() {
    namespace pm = glm_prefill_moe;
    if (!mx::metal::is_nax_available()) {
        std::cout << "C5 skipped: no NAX on this GPU" << std::endl;
        return;
    }
    constexpr int rows = 4096;
    for (const auto& [k, n] : {std::pair{4096, 10240}, std::pair{4096, 4096}, std::pair{4096, 2048},
                               std::pair{2048, 4096}, std::pair{10240, 4096}}) {
        for (int bits : {4, 8}) {
            auto x = random_array({rows, k}, 501);
            auto q = mx::quantize(random_array({n, k}, 502, mx::bfloat16, 0.02f), 64, bits);
            auto ids = mx::zeros({rows}, mx::uint32);
            const auto w3 = mx::expand_dims(q[0], 0);
            const auto s3 = mx::expand_dims(q[1], 0);
            const auto b3 = mx::expand_dims(q[2], 0);
            mx::eval({x, ids, w3, s3, b3});
            const pm::Packed packed{w3, s3, b3};
            auto stock = [&] { return mx::quantized_matmul(x, q[0], q[1], q[2], true, 64, bits); };
            auto seg = [&](pm::Plan plan) {
                auto tiles = pm::scan_tiles(ids, 1, plan);
                return mx::reshape(pm::seg_down(mx::expand_dims(x, 1), packed, tiles, 64, bits),
                                   {rows, n});
            };
            const int diff = count_differences(seg(pm::seg128), stock());
            const double stock_ms = median_ms([&] { mx::eval(stock()); });
            const double seg_ms = median_ms([&] { mx::eval(seg(pm::seg128)); });
            const pm::Plan plain{0, 128, 128, 0, 8192};
            const double plain_ms = median_ms([&] { mx::eval(seg(plain)); });
            std::cout << "C5 dense M=" << rows << " K=" << k << " N=" << n << " bits=" << bits
                      << " differences=" << diff << " stock_ms=" << stock_ms
                      << " seg_gx32_ms=" << seg_ms << " seg_plain_ms=" << plain_ms << std::endl;
        }
    }
}


// ------------------------------------------------- C6 short-context select

void test_select() {
    using namespace vf::glm53;
    struct Case { int rows, past; };

    // Transition-band indexed_prefill vectorization (VESPERFORGE_GLM_SHORT_TILED_BATCH)
    // vs the stock 8-row selector loop, including tie-break pools and full attention output.
    for (const auto c : {Case{1024, 1500}, Case{1024, 3072}, Case{1024, 4096},
                         Case{4096, 4096}, Case{1024, 7168}, Case{16, 8191}}) {
        const int context = c.past + c.rows;
        const int pools = context / pool_width;
        auto embedded = random_array({heads, c.rows, rank}, 21 + c.past);
        auto latent = random_array({context, rank}, 22 + c.past);
        auto q = random_array({c.rows, index_heads, index_dim}, 23 + c.past);
        auto weights = random_array({c.rows, index_heads}, 24 + c.past, mx::bfloat16, 0.1f);
        auto bank = random_array({pools, index_dim}, 25 + c.past, mx::bfloat16, 1.f);
        bank = mx::where(mx::expand_dims(mx::arange(pools) % 5 == 2, 1),
                         Array(0.f, mx::bfloat16), bank);
        mx::eval(embedded, latent, q, weights, bank);

        auto run_indexed = [&](const char* batch, const char* fast_sel) {
            setenv("VESPERFORGE_GLM_SHORT_TILED_BATCH", batch, 1);
            setenv("VESPERFORGE_GLM_PREFILL_FAST_SELECT", fast_sel, 1);
            indexed_prefill_counts = {};
            return indexed_prefill(embedded, latent, q, weights, bank, c.past, false);
        };
        auto stock = run_indexed("0", "1");
        const auto stock_tiles = indexed_prefill_counts.selector_tiles;
        auto batched_radix = run_indexed("1", "1");
        const auto radix_tiles = indexed_prefill_counts.selector_tiles;
        auto batched_argp = run_indexed("1", "0");
        const auto argp_tiles = indexed_prefill_counts.selector_tiles;
        mx::eval(stock, batched_radix, batched_argp);
        const int radix_diff = count_differences(batched_radix, stock);
        const int argp_diff = count_differences(batched_argp, stock);
        check(stock_tiles == static_cast<uint64_t>((c.rows + 7) / 8) &&
              radix_tiles == 1 && argp_tiles == 1,
              "C6 transition-band tile count mismatch");
        check(radix_diff == 0 && argp_diff == 0,
              "C6 transition-band indexed_prefill output changed");
        const double stock_ms = median_ms([&] { mx::eval(run_indexed("0", "1")); }, 3);
        const double radix_ms = median_ms([&] { mx::eval(run_indexed("1", "1")); }, 5);
        const double argp_ms = median_ms([&] { mx::eval(run_indexed("1", "0")); }, 5);
        std::cout << "C6 transition rows=" << c.rows << " past=" << c.past << " pools=" << pools
                  << " radix_diff=" << radix_diff << " argp_diff=" << argp_diff
                  << " stock_8row_ms=" << stock_ms << " batch_radix_ms=" << radix_ms
                  << " batch_argp_ms=" << argp_ms << std::endl;
    }
    unsetenv("VESPERFORGE_GLM_SHORT_TILED_BATCH");
    unsetenv("VESPERFORGE_GLM_PREFILL_FAST_SELECT");

    // The batched selector is opt-in; this test exercises it.
    setenv("VESPERFORGE_GLM_PREFILL_SHORT_SELECT", "1", 0);
    for (const auto c : {Case{1024, 1500}, Case{1024, 3072}, Case{1024, 7168}, Case{142, 7000},
                         Case{8, 2041}}) {
        const int context = c.past + c.rows;
        const int pools = context / pool_width;
        auto q = random_array({c.rows, index_heads, index_dim}, 11 + c.past);
        auto weights = random_array({c.rows, index_heads}, 12 + c.past, mx::bfloat16, 0.1f);
        auto bank = mx::astype(random_array({pools, index_dim}, 13 + c.past), mx::float32);
        // A block of tied scores straddling the cutoff of half the rows.
        bank = mx::where(mx::expand_dims(mx::arange(pools) % 7 == 3, 1), Array(0.f), bank);
        mx::eval(q, weights, bank);
        auto tiled = [&] {
            std::vector<Array> parts;
            for (int start = 0; start < c.rows; start += 8) {
                const int end = std::min(c.rows, start + 8);
                parts.push_back(select(mx::slice(q, {start, 0, 0}, {end, index_heads, index_dim}),
                                       row_slice(weights, start, end), bank, c.past + start,
                                       end - start, context));
            }
            return mx::concatenate(parts, 0);
        };
        const auto before = short_select_counts;
        auto fast = short_select(q, weights, bank, c.past, context, tiled);
        auto stock = tiled();
        mx::eval(fast, stock);
        const int differences = count_differences(fast, stock);
        check(short_select_counts.mismatches == before.mismatches, "C6 short select mismatch");
        check(differences == 0, "C6 short select changed indices");
        const double tiled_ms = median_ms([&] { mx::eval(tiled()); }, 5);
        const double fast_ms = median_ms([&] {
            auto r = short_select(q, weights, bank, c.past, context, tiled);
            mx::eval(r);
        }, 5);
        auto negative = prefill_negative_pool_scores(q, weights, bank);
        mx::eval(negative);
        const double score_ms = median_ms([&] { mx::eval(prefill_negative_pool_scores(q, weights, bank)); }, 5);
        const double radix_ms = median_ms([&] { mx::eval(glm_prefill_select::radix(negative, c.past, context)); }, 5);
        std::cout << "C6 select rows=" << c.rows << " score_ms=" << score_ms << " radix_ms=" << radix_ms << " past=" << c.past << " pools=" << pools
                  << " differences=" << differences << " tiled_ms=" << tiled_ms
                  << " fast_ms=" << fast_ms << " calls=" << short_select_counts.calls << std::endl;
    }
    // Long-context radix selector past 65,536 pools (1, 2 and 4 words), 0-ULP
    // against stock argpartition on scores with ties at the cutoff.
    check(glm_prefill_select::probe(), "C6 radix probe failed");
    for (const int pools : {60000, 65536, 65537, 100000, 262144}) {
        constexpr int rows = 64;
        const int past = pools * pool_width - rows;
        const int context = past + rows;
        auto raw = mx::astype(mx::round(mx::multiply(
            mx::random::normal({rows, pools}, mx::float32, 0.f, 1.f, mx::random::key(pools)),
            Array(3.f))), mx::bfloat16);
        auto end = mx::arange(past + 1, past + rows + 1, mx::int32);
        auto visible = mx::arange(pools, mx::int32) <
            mx::expand_dims(mx::floor_divide(end, Array(pool_width)), 1);
        auto scores = mx::where(visible, raw,
            Array(std::numeric_limits<float>::infinity(), mx::bfloat16));
        auto fast = glm_prefill_select::radix(scores, past, context);
        auto stock = glm_prefill_select::stock(scores, past, context);
        mx::eval(fast, stock);
        const int differences = count_differences(fast, stock);
        const double radix_ms = median_ms([&] { mx::eval(glm_prefill_select::radix(scores, past, context)); }, 5);
        const double stock_ms = median_ms([&] { mx::eval(glm_prefill_select::stock(scores, past, context)); }, 3);
        std::cout << "C6 radix pools=" << pools << " words=" << glm_prefill_select::words_for(pools)
                  << " differences=" << differences << " radix_ms=" << radix_ms
                  << " stock_ms=" << stock_ms << std::endl;
        check(differences == 0, "C6 radix changed indices");
    }
}

void test_phases() {
    namespace pm = glm_prefill_moe;
    namespace ph = glm_prefill_phases;
    // Expert 0: 130 rows (1 full 128-row tile, 1 tail tile of 2 rows, waste 126).
    // Expert 1: 0 rows (empty). Expert 2: 128 rows (1 full tile). Expert 3: 5 rows (1 tail tile, waste 123).
    std::vector<uint32_t> sorted_vec;
    sorted_vec.insert(sorted_vec.end(), 130, 0u);
    sorted_vec.insert(sorted_vec.end(), 128, 2u);
    sorted_vec.insert(sorted_vec.end(), 5, 3u);
    const Array sorted(sorted_vec.data(), {static_cast<int>(sorted_vec.size())}, mx::uint32);
    const auto tiles = pm::scan_tiles(sorted, 4, pm::seg128);
    mx::eval(tiles.tiles, tiles.count);
    ph::MoeStats stats{};
    ph::accumulate_moe_tiles(tiles.tiles, tiles.count, tiles.max_tiles, pm::seg128.bm, 4,
                             pm::plan_name(pm::seg128), true, stats);
    ph::accumulate_moe_tiles(tiles.tiles, tiles.count, tiles.max_tiles, pm::seg128.bm, 4,
                             pm::plan_name(pm::seg128), false, stats);
    check(stats.layers == 1 && stats.gate_plan == "seg128" && stats.down_plan == "seg128",
          "phases moe plan mismatch");
    check(stats.gate_active_tiles == 4 && stats.empty_experts == 1 && stats.total_experts == 4,
          "phases empty expert stats mismatch");
    check(stats.gate_tail_tiles == 2 && stats.gate_tail_waste == 249 &&
          stats.down_tail_tiles == 2 && stats.down_tail_waste == 249,
          "phases tail tile stats mismatch");
    std::cout << "C7 phases stats active=" << stats.gate_active_tiles << "/" << stats.gate_max_tiles
              << " empty=" << stats.empty_experts << "/" << stats.total_experts
              << " tail=" << stats.gate_tail_tiles << "(" << stats.gate_tail_waste << ")"
              << std::endl;
}

} // namespace

int main(int argc, char** argv) {
    mx::set_default_device(mx::Device::gpu);
    mx::config::ScopedUpdate precision(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    std::cout << std::fixed << std::setprecision(3) << "MLX version=" << mx::version()
              << " nax=" << mx::metal::is_nax_available() << std::endl;
    std::vector<std::pair<std::string, void (*)()>> tests{
        {"moe", &test_moe}, {"hc", &test_hc}, {"router", &test_router},
        {"mla", &test_mla}, {"dense", &test_dense}, {"select", &test_select},
        {"phases", &test_phases}};
    std::set<std::string> selected(argv + 1, argv + argc);
    try {
        for (const auto& [name, test] : tests) {
            if (!selected.empty() && !selected.count(name)) continue;
            mx::reset_peak_memory();
            test();
            mx::synchronize();
            std::cout << name << " peak_active_bytes=" << mx::get_peak_memory() << std::endl;
        }
        if (glm_prefill_phases::enabled()) {
            std::cout << "phases_summary";
            for (int k = 0; k < glm_prefill_phases::count; ++k) {
                std::cout << " " << glm_prefill_phases::names[k] << "="
                          << glm_prefill_phases::ms[k];
            }
            const auto& m = glm_prefill_phases::moe_stats;
            if (m.layers > 0) {
                std::cout << " moe_plan=" << m.gate_plan << "/" << m.down_plan
                          << " moe_tiles=" << m.gate_active_tiles << "/" << m.gate_max_tiles
                          << "," << m.down_active_tiles << "/" << m.down_max_tiles
                          << " moe_empty=" << m.empty_experts << "/" << m.total_experts
                          << " moe_tail=" << m.gate_tail_tiles << "(" << m.gate_tail_waste << "),"
                          << m.down_tail_tiles << "(" << m.down_tail_waste << ")";
            }
            std::cout << std::endl;
        }
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << std::endl;
        return 1;
    }
    std::cout << "ALL PASSED" << std::endl;
    return 0;
}
