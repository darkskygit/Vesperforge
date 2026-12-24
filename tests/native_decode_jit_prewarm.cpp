// Decode cold-JIT elimination & GLM dual-row sparse prewarm gate.
// Build on macOS (Apple Silicon) with MLX:
//   c++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" native/deepseek41.cpp tests/native_decode_jit_prewarm.cpp \
//     -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc \
//     -framework Metal -framework Foundation -framework Accelerate \
//     -o target/native_decode_jit_prewarm
//   target/native_decode_jit_prewarm [--timing-gate]
// Reuse the synthetic checkpoint and the native model loader from the batch test.
#define main flash_batch_test_main
#include "native_flash_batch_mtp.cpp"
#undef main
#include "metal_pipeline_counter.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace vf;

double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
}

void check(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

// Wall-clock JIT limits fail the run only with --timing-gate on an idle host.
// A shared GPU makes single-call times noisy, so the default run prints a miss.
bool timing_gate = false;

void check_timing(bool cond, const std::string& msg) {
    if (timing_gate) {
        check(cond, msg);
    } else if (!cond) {
        std::printf("TIMING (not gated) %s\n", msg.c_str());
    }
}

Array make_values(int rows, int cols, mx::Dtype dtype, int seed) {
    auto x = mx::reshape(mx::arange(rows * cols, mx::float32), {rows, cols});
    auto gain = mx::exp(mx::remainder((x + Array(seed)), Array(9.0f)) - 4.0f);
    return mx::astype(gain * mx::sin((x + Array(seed)) * 0.1937f), dtype);
}

bool same_bits(const Array& a, const Array& b) {
    if (a.dtype() != b.dtype() || a.shape() != b.shape()) {
        return false;
    }
    return mx::array_equal(mx::view(a, mx::uint16), mx::view(b, mx::uint16)).item<bool>();
}

Array qmv_reference(const Array& x, const Array& w, const Array& scales, const Array& biases,
                    int group, int bits) {
    const int rows = x.shape(0);
    const int k = x.shape(1);
    std::vector<Array> individual;
    individual.reserve(rows);
    for (int r = 0; r < rows; ++r) {
        individual.push_back(mx::quantized_matmul(
            mx::slice(x, {r, 0}, {r + 1, k}), w, scales, biases, true, group, bits));
    }
    return mx::concatenate(std::move(individual), 0);
}

void check_router_host_fp32_bf16(const Array& x, const Array& w, const Array& y) {
    const int rows = x.shape(0);
    const int hidden = w.shape(1);
    const int experts = w.shape(0);
    auto xc = mx::contiguous(x);
    auto wc = mx::contiguous(w);
    auto yc = mx::contiguous(mx::view(y, mx::uint16));
    mx::eval(xc, wc, yc);
    const auto* xp = xc.data<mx::bfloat16_t>();
    const auto* wp = wc.data<mx::bfloat16_t>();
    const auto* yp = yc.data<uint16_t>();
    for (int r = 0; r < rows; ++r) {
        for (int e = 0; e < experts; ++e) {
            float lane_sum[32]{};
            for (int i = 0; i < hidden / 128; ++i) {
                for (int lane = 0; lane < 32; ++lane) {
                    const int bn = lane * 4 + i * 128;
                    for (int tn = 0; tn < 4; ++tn) {
                        lane_sum[lane] += float(wp[e * hidden + bn + tn]) *
                                          float(xp[r * hidden + bn + tn]);
                    }
                }
            }
            for (int sn = 16; sn >= 1; sn >>= 1) {
                for (int lane = 0; lane < sn; ++lane) {
                    lane_sum[lane] += lane_sum[lane + sn];
                }
            }
            const mx::bfloat16_t bf(lane_sum[0]);
            uint16_t expected_bits = 0;
            std::memcpy(&expected_bits, &bf, sizeof(expected_bits));
            if (yp[r * experts + e] != expected_bits) {
                throw std::runtime_error("router_logits 0-ULP mismatch vs exact FP32/BF16 reference");
            }
        }
    }
}

template <class Run>
double median_ms(Run run) {
    mx::eval(run());
    std::vector<double> samples;
    for (int i = 0; i < 9; ++i) {
        const auto start = Clock::now();
        mx::eval(run());
        samples.push_back(elapsed_ms(start));
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void test_prefill_kernels() {
    namespace seg = flash_prefill_seg;
    namespace router = flash_decode_moe;
    namespace gp = glm_prefill_moe;
    const auto stream = mx::new_stream(mx::default_device());
    check(router::prefill_swiglu_qualified(), "prefill SwiGLU differs from MLX");
    for (const auto& [experts, k, rows, hidden, inner] : {
         std::array{256, 8, 4096, 2048, 512}, std::array{512, 10, 4096, 2560, 640},
         std::array{512, 10, 8192, 2560, 640}}) {
        check(gp::route_sort_probe(stream, experts, rows + 1, k), "prefill route sort differs");
        for (const bool normalize : {false, true}) {
            check(router::prefill_router_probe(experts, k, normalize, stream),
                  "prefill router differs (experts=" + std::to_string(experts) +
                  ", normalize=" + std::to_string(normalize) + ")");
        }
        const int routes = rows * k;
        const auto gate = gp::plan_for(routes, experts, hidden, inner * 2);
        const auto down = seg::down_plan_for(routes, experts, inner, hidden);
        check(down.bm == gate.bm && down.gx == gp::seg_gx && inner % down.bk == 0,
              "Flash prefill tiles cannot share their route table");
        check(seg::probe(gate, down, hidden, inner, stream), "Flash prefill segment differs");
    }
    for (int bits : {4, 8}) {
        for (const auto& [k, n] : {std::array{2048, 1}, std::array{2560, 1},
                                  std::array{8192, 4}, std::array{10240, 4},
                                  std::array{192, 3}}) {
            for (auto dtype : {mx::bfloat16, mx::float16}) {
                check(narrow_row_qmv::probe(k, n, bits, dtype, stream),
                      "prefill narrow QMV differs (bits=" + std::to_string(bits) +
                      ", K=" + std::to_string(k) + ", N=" + std::to_string(n) + ")");
            }
        }
    }
    std::printf("PASS prefill kernels (0-ULP)\n");
}

void bench_prefill_kernels() {
    namespace seg = flash_prefill_seg;
    namespace router = flash_decode_moe;
    namespace gp = glm_prefill_moe;
    for (const auto& [experts, k, rows, hidden, inner] : {
         std::array{256, 8, 4096, 2048, 512}, std::array{512, 10, 4096, 2560, 640},
         std::array{512, 10, 8192, 2560, 640}}) {
        auto tokens = normal({rows, hidden}, 72, 0.5f);
        auto logits = normal({rows, experts}, 91, 2.0f);
        const auto stock_select = [&] {
            const auto probs = mx::softmax(logits, -1, true);
            const auto order = mx::argpartition(probs, experts - k, -1);
            const auto ids = mx::slice(order, {0, experts - k}, {rows, experts});
            const auto scores = mx::take_along_axis(probs, ids, -1);
            return std::vector<Array>{ids, scores / mx::sum(scores, -1, true)};
        };
        const auto fast_select = [&] {
            const auto [ids, scores] = router::select_top_k(logits, k, true, true);
            return std::vector<Array>{ids, scores};
        };
        const auto expected = stock_select();
        const auto actual = fast_select();
        CHECK(mismatches(expected[0], actual[0]) == 0 && same_bits(expected[1], actual[1]),
              "full-shape router differs from stock MLX (%d experts, %d rows, ids=%llu scores=%llu)",
              experts, rows, static_cast<unsigned long long>(mismatches(expected[0], actual[0])),
              static_cast<unsigned long long>(mismatches(expected[1], actual[1])));
        const auto stock_map = [&] {
            const auto flat = mx::reshape(expected[0], {-1});
            const auto order = mx::argsort(flat);
            const auto [row_map, inverse] = flash_moe_epilogue::invert_order(order, k);
            return std::vector<Array>{mx::take(flat, order, 0), row_map, inverse};
        };
        const auto fast_map = [&] {
            const auto maps = gp::counting_route_maps(expected[0], experts).value();
            return std::vector<Array>{maps.sorted_ids, maps.row_map, maps.inverse};
        };
        const auto selectors = [&] {
            Weights fixture;
            affine(fixture, "selector", {1, hidden}, 64, 8, 23);
            return fixture;
        }();
        const auto& packed = selectors.get("selector.weight");
        const auto& scales = selectors.get("selector.scales");
        const auto& biases = selectors.get("selector.biases");
        const auto stock_qmv = [&] { return narrow_row_qmv::stock(tokens, packed, scales, biases, {64, 8}); };
        const auto fast_qmv = [&] { return narrow_row_qmv::project(tokens, packed, scales, biases, 8); };
        CHECK(same_bits(stock_qmv(), fast_qmv()), "full-shape selector differs from stock MLX");
        std::printf("prefill experts=%d rows=%d ms stock/fast: select %.3f/%.3f route %.3f/%.3f selector %.3f/%.3f\n",
                    experts, rows, median_ms(stock_select), median_ms(fast_select),
                    median_ms(stock_map), median_ms(fast_map), median_ms(stock_qmv), median_ms(fast_qmv));

        auto gate_values = normal({rows, inner}, 73, 0.5f);
        auto up_values = normal({rows, inner}, 75, 0.5f);
        const auto stock_swiglu = [&] { return silu(gate_values) * up_values; };
        const auto fast_swiglu = [&] { return router::fused_swiglu(gate_values, up_values); };
        check(same_bits(stock_swiglu(), fast_swiglu()), "full-shape shared SwiGLU differs");
        auto hc = normal({rows, 4 * hidden}, 77, 0.5f);
        Weights injection;
        affine(injection, "inject", {4, 4 * hidden}, 64, 8, 79);
        const auto& inject_weight = injection.get("inject.weight");
        const auto& inject_scales = injection.get("inject.scales");
        const auto& inject_biases = injection.get("inject.biases");
        const auto stock_inject = [&] {
            return narrow_row_qmv::stock(hc, inject_weight, inject_scales, inject_biases, {64, 8});
        };
        const auto fast_inject = [&] {
            return narrow_row_qmv::project(hc, inject_weight, inject_scales, inject_biases, 8);
        };
        check(same_bits(stock_inject(), fast_inject()), "full-shape HC injection differs");
        std::printf("prefill experts=%d rows=%d ms stock/fast: SwiGLU %.3f/%.3f injection %.3f/%.3f\n",
                    experts, rows, median_ms(stock_swiglu), median_ms(fast_swiglu),
                    median_ms(stock_inject), median_ms(fast_inject));

        Weights weights;
        affine(weights, "gate", {experts, inner, hidden}, 64, 4, 82);
        affine(weights, "up", {experts, inner, hidden}, 64, 4, 84);
        affine(weights, "down", {experts, hidden, inner}, 64, 4, 86);
        const auto get = [&](const std::string& name) {
            return gp::Packed{weights.get(name + ".weight"), weights.get(name + ".scales"),
                              weights.get(name + ".biases")};
        };
        const auto g = get("gate"), u = get("up"), d = get("down");
        const auto routes = rows * k;
        const auto gate_plan = gp::plan_for(routes, experts, hidden, inner * 2);
        const auto old_down = gp::plan_for(routes, experts, inner, hidden);
        const auto down_plan = seg::down_plan_for(routes, experts, inner, hidden);
        const auto maps = gp::counting_route_maps(expected[0], experts).value();
        const auto gather = [&](const gp::Packed& weight, const Array& x) {
            return mx::gather_qmm(x, weight.weight, weight.scales, weight.biases, std::nullopt,
                                  maps.sorted_ids, true, 64, 4, "affine", std::nullopt, true);
        };
        const auto seg_activation = [&](const gp::Tiles& tiles) {
            return seg::gate_up(tokens, g, u, maps.row_map, tiles, routes);
        };
        const auto stock_activation = [&] {
            const auto sorted = mx::expand_dims(mx::take(tokens, maps.row_map, 0), 1);
            return router::fused_swiglu(gather(g, sorted), gather(u, sorted));
        };
        const auto baseline = [&] {
            const auto tiles = gp::scan_tiles(maps.sorted_ids, experts, gate_plan);
            const auto down = old_down == gate_plan ? tiles : gp::scan_tiles(maps.sorted_ids, experts, old_down);
            return gp::seg_down(seg_activation(tiles), d, down, 64, 4);
        };
        const auto all_seg = [&] {
            const auto tiles = gp::scan_tiles(maps.sorted_ids, experts, gate_plan);
            const auto down = seg::down_tiles_for(maps.sorted_ids, experts, tiles, down_plan);
            return gp::seg_down(seg_activation(tiles), d, down, 64, 4);
        };
        const auto hybrid = [&] {
            const auto tiles = gp::scan_tiles(maps.sorted_ids, experts, down_plan);
            return gp::seg_down(stock_activation(), d, tiles, 64, 4);
        };
        const auto ref = baseline();
        CHECK(same_bits(ref, all_seg()) && same_bits(ref, hybrid()), "full-shape MoE paths differ");
        const double old_ms = median_ms(baseline);
        const double seg_ms = median_ms(all_seg);
        const double hybrid_ms = median_ms(hybrid);
        std::printf("prefill experts=%d rows=%d MoE ms old/new segmented/hybrid: %.3f/%.3f/%.3f (0-ULP)\n",
                    experts, rows, old_ms, seg_ms, hybrid_ms);
    }
}

void test_router_logits_jit_and_parity() {
    // 1. Cold-JIT elimination test FIRST: warm ONLY rows=2, then time first-ever calls to
    // rows=3, 6, 8, 1 on the exact same (hidden, experts) geometry.
    struct RouterGeom {
        int hidden;
        int experts;
    };
    const std::vector<RouterGeom> geoms{{2560, 512}, {2048, 256}};
    for (const auto& g : geoms) {
        auto w = make_values(g.experts, g.hidden, mx::bfloat16, 200 + g.experts);
        auto x2 = make_values(2, g.hidden, mx::bfloat16, 51);
        mx::eval(w, x2);

        for (int i = 0; i < 2; ++i) {
            auto y2 = flash_decode_moe::router_logits(x2, w);
            mx::eval(y2);
        }

        for (int rows : {3, 6, 8, 1}) {
            auto x = make_values(rows, g.hidden, mx::bfloat16, 60 + rows);
            mx::eval(x);
            const auto t0 = std::chrono::steady_clock::now();
            auto y = flash_decode_moe::router_logits(x, w);
            mx::eval(y);
            const double first_ms = elapsed_ms(t0);

            std::vector<double> warm_times;
            for (int i = 0; i < 5; ++i) {
                const auto tw = std::chrono::steady_clock::now();
                auto yw = flash_decode_moe::router_logits(x, w);
                mx::eval(yw);
                warm_times.push_back(elapsed_ms(tw));
            }
            std::sort(warm_times.begin(), warm_times.end());
            const double warm_ms = warm_times[warm_times.size() / 2];
            const double spike_ms = first_ms - warm_ms;

            auto ref_row1 = [&] {
                std::vector<Array> parts;
                for (int r = 0; r < rows; ++r) {
                    parts.push_back(flash_decode_moe::router_logits(mx::slice(x, {r, 0}, {r + 1, g.hidden}), w));
                }
                return mx::concatenate(std::move(parts), 0);
            }();
            check(same_bits(y, ref_row1),
                  "router_logits first rows=" + std::to_string(rows) + " vs 1-row 0-ULP mismatch");
            check_router_host_fp32_bf16(x, w, y);

            std::printf("PASS router_logits first rows=%d (H=%d, E=%d) after rows=2 warm: first=%.3f ms, warm=%.3f ms, delta=%.3f ms (0-ULP)\n",
                        rows, g.hidden, g.experts, first_ms, warm_ms, spike_ms);
            check_timing(spike_ms < 5.0 && first_ms < 5.0,
                  "router_logits first rows=" + std::to_string(rows) + " JIT spike detected: first=" +
                      std::to_string(first_ms) + " ms, warm=" + std::to_string(warm_ms) + " ms");
        }
    }

    // 2. Full parity sweep across rows = 1, 2, 3, 4, 6, 8 (including non-contiguous slices)
    // against 1-row reference AND exact FP32/BF16 reference.
    int checked = 0;
    for (const auto& g : geoms) {
        auto w = make_values(g.experts, g.hidden, mx::bfloat16, 300 + g.experts);
        mx::eval(w);
        for (int rows : {1, 2, 3, 4, 6, 8}) {
            auto x = mx::slice(make_values(rows, g.hidden + 8, mx::bfloat16, 80 + rows),
                               {0, 4}, {rows, g.hidden + 4});
            mx::eval(x);
            auto y = flash_decode_moe::router_logits(x, w);
            std::vector<Array> row_refs;
            for (int r = 0; r < rows; ++r) {
                row_refs.push_back(flash_decode_moe::router_logits(
                    mx::slice(x, {r, 0}, {r + 1, g.hidden}), w));
            }
            auto expected_row1 = mx::concatenate(std::move(row_refs), 0);
            check(same_bits(y, expected_row1),
                  "router_logits rows=" + std::to_string(rows) + " 0-ULP mismatch vs row-by-row");
            check_router_host_fp32_bf16(x, w, y);
            ++checked;
        }
    }
    std::printf("PASS router_logits parity matrix: %d checks (rows=1,2,3,4,6,8 x 256/512 experts, 0-ULP)\n",
                checked);
}

void test_row_exact_qmv_jit_and_parity() {
    // 1. Cold-JIT elimination test FIRST (before parity sweep compiles other shapes).
    // Prewarm ONLY rows=2 on realistic Flash-Next / Qwen4 shapes, then time first rows=6.
    struct ShapeSpec {
        int n;
        int k;
        int group;
        int bits;
    };
    const std::vector<ShapeSpec> jit_specs{
        {2560, 2560, 64, 4},
        {2048, 2048, 64, 6},
        {2560, 2560, 128, 8},
    };
    for (const auto& spec : jit_specs) {
        auto pack = mx::quantize(make_values(spec.n, spec.k, mx::bfloat16, 71 + spec.bits),
                                 spec.group, spec.bits);
        auto x2 = make_values(2, spec.k, mx::bfloat16, 19);
        auto x6 = make_values(6, spec.k, mx::bfloat16, 23);
        mx::eval(pack[0], pack[1], pack[2], x2, x6);

        // Warm rows=2 pipeline (2 iterations to settle Metal command buffer).
        for (int i = 0; i < 2; ++i) {
            auto y2 = row_exact_qmv::project(x2, pack[0], pack[1], pack[2], spec.group, spec.bits, true);
            check(y2.has_value(), "row_exact_qmv rows=2 missing");
            mx::eval(*y2);
        }

        // First-ever rows=6 call on this (bits, group, K, N) must reuse ROWS=2 with zero JIT spike.
        const auto t0 = std::chrono::steady_clock::now();
        auto y6 = row_exact_qmv::project(x6, pack[0], pack[1], pack[2], spec.group, spec.bits, true);
        check(y6.has_value(), "row_exact_qmv rows=6 missing");
        mx::eval(*y6);
        const double first_ms = elapsed_ms(t0);

        std::vector<double> warm_times;
        for (int i = 0; i < 5; ++i) {
            const auto tw = std::chrono::steady_clock::now();
            auto yw = row_exact_qmv::project(x6, pack[0], pack[1], pack[2], spec.group, spec.bits, true);
            mx::eval(*yw);
            warm_times.push_back(elapsed_ms(tw));
        }
        std::sort(warm_times.begin(), warm_times.end());
        const double warm_ms = warm_times[warm_times.size() / 2];

        auto ref6 = qmv_reference(x6, pack[0], pack[1], pack[2], spec.group, spec.bits);
        check(same_bits(*y6, ref6),
              "row_exact_qmv first rows=6 0-ULP mismatch bits=" + std::to_string(spec.bits) +
                  " group=" + std::to_string(spec.group));
        std::printf("PASS row_exact_qmv first rows=6 after rows=2 warm: n=%d k=%d b=%d g=%d -> first=%.3f ms, warm=%.3f ms (0-ULP)\n",
                    spec.n, spec.k, spec.bits, spec.group, first_ms, warm_ms);
        check_timing(first_ms < 5.0,
              "row_exact_qmv first rows=6 exceeded 5.0 ms JIT threshold: " + std::to_string(first_ms) + " ms");
    }

    // 2. Full 0-ULP parity sweep across rows={1, 2, 4, 6, 8}, bits={4, 6, 8}, group={32, 64, 128}.
    int checked = 0;
    for (int bits : {4, 6, 8}) {
        for (int group : {32, 64, 128}) {
            auto pack = mx::quantize(make_values(640, 2048, mx::bfloat16, 100 + bits + group),
                                     group, bits);
            mx::eval(pack[0], pack[1], pack[2]);

            // rows=1 must return nullopt from row_exact_qmv::project (handled by stock M=1 QMV).
            auto x1 = make_values(1, 2048, mx::bfloat16, 11);
            mx::eval(x1);
            check(!row_exact_qmv::project(x1, pack[0], pack[1], pack[2], group, bits, true).has_value(),
                  "row_exact_qmv rows=1 should stay on stock QMV");
            ++checked;

            for (int rows : {2, 4, 6, 8}) {
                auto x = mx::slice(make_values(rows, 2048 + 8, mx::bfloat16, 30 + rows),
                                   {0, 4}, {rows, 2048 + 4});
                mx::eval(x);
                auto actual = row_exact_qmv::project(x, pack[0], pack[1], pack[2], group, bits, true);
                check(actual.has_value(), "row_exact_qmv returned nullopt for rows=" + std::to_string(rows));
                auto expected = qmv_reference(x, pack[0], pack[1], pack[2], group, bits);
                check(same_bits(*actual, expected),
                      "row_exact_qmv 0-ULP mismatch at rows=" + std::to_string(rows) +
                          " bits=" + std::to_string(bits) + " group=" + std::to_string(group));
                ++checked;
            }
        }
    }
    std::printf("PASS row_exact_qmv parity matrix: %d checks (rows=1,2,4,6,8 x bits=4,6,8 x group=32,64,128)\n",
                checked);
}

void test_glm_mtp_dual_row_sparse_prewarm() {
    // Save all relevant global counters before calling glm_mtp::prewarm_pair.
    const auto saved_schedule = glm_schedule::counts;
    const auto saved_hc = glm_hc_decode::counts;
    const auto saved_mix = glm_hc_mix::calls;
    const auto saved_hc_widths = glm_hc_mix::dispatches_by_width;
    const auto saved_batch = glm53::batch_counts;
    const auto saved_rows = row_exact_qmv::calls;
    const auto saved_select = glm53::fast_select_counts;
    const auto saved_prefill_select = glm_prefill_select::calls;
    const auto saved_sdpa = glm_mla_decode_sdpa::counts;
    const auto saved_proj = glm_proj::counts;
    const auto saved_dense = dense_stock_m4_projection_calls;
    const auto saved_kda = glm_kda_decode::counts;
    const auto saved_hoisted = glm53::mla_hoisted_layers;

    Weights empty_weights;
    glm_mtp::prewarm_pair(empty_weights);

    check(glm_schedule::counts.decode_steps == saved_schedule.decode_steps &&
              glm_schedule::counts.sparse_sync == saved_schedule.sparse_sync &&
              glm_schedule::counts.sparse_deferred == saved_schedule.sparse_deferred,
          "glm_schedule::counts mutated by prewarm_pair");
    check(glm_hc_decode::counts.probes == saved_hc.probes &&
              glm_hc_decode::counts.sites == saved_hc.sites,
          "glm_hc_decode::counts mutated by prewarm_pair");
    check(glm_hc_mix::calls == saved_mix &&
              glm_hc_mix::dispatches_by_width == saved_hc_widths,
          "glm_hc_mix counters mutated by prewarm_pair");
    check(glm53::batch_counts.kda_lanes == saved_batch.kda_lanes &&
              glm53::batch_counts.mla_lanes == saved_batch.mla_lanes,
          "glm53::batch_counts mutated by prewarm_pair");
    check(row_exact_qmv::calls == saved_rows, "row_exact_qmv::calls mutated by prewarm_pair");
    check(glm53::fast_select_counts.probes == saved_select.probes &&
              glm53::fast_select_counts.disabled == saved_select.disabled &&
              glm53::fast_select_counts.calls == saved_select.calls,
          "glm53::fast_select_counts mutated by prewarm_pair");
    check(glm_prefill_select::calls == saved_prefill_select,
          "glm_prefill_select::calls mutated by prewarm_pair");
    check(glm_mla_decode_sdpa::counts.calls == saved_sdpa.calls &&
              glm_mla_decode_sdpa::counts.rows == saved_sdpa.rows &&
              glm_mla_decode_sdpa::counts.stock_calls == saved_sdpa.stock_calls &&
              glm_mla_decode_sdpa::counts.verified == saved_sdpa.verified,
          "glm_mla_decode_sdpa::counts mutated by prewarm_pair");
    check(glm_proj::counts.probes == saved_proj.probes &&
              glm_proj::counts.probe_failures == saved_proj.probe_failures,
          "glm_proj::counts mutated by prewarm_pair");
    check(dense_stock_m4_projection_calls == saved_dense,
          "dense_stock_m4_projection_calls mutated by prewarm_pair");
    check(glm_kda_decode::counts.probes == saved_kda.probes &&
              glm_kda_decode::counts.layers == saved_kda.layers &&
              glm_kda_decode::counts.temporal_pairs == saved_kda.temporal_pairs,
          "glm_kda_decode::counts mutated by prewarm_pair");
    check(glm53::mla_hoisted_layers == saved_hoisted,
          "mla_hoisted_layers mutated by prewarm_pair");

    // Verify first-ever rows=2 sparse select_decode + glm_mla_decode_sdpa::run after prewarm_pair
    // triggers zero new qualification probes, zero JIT spike, and 0-ULP parity under exact FP32.
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    constexpr int pools = 50000;
    constexpr int past = pools * glm53::pool_width - 4;
    constexpr int context = pools * glm53::pool_width;
    const auto q = glm_proj::random_rows({2, glm53::index_heads, glm53::index_dim}, 0x77140001u);
    const auto weights = glm_proj::random_rows({2, glm53::index_heads}, 0x77140002u);
    const auto bank32 = mx::random::normal({pools, glm53::index_dim}, mx::float32, 0.f, 1.f,
                                           mx::random::key(0x77140003u));
    const auto bank16 = mx::astype(bank32, mx::bfloat16);
    const auto query = glm_proj::random_rows({2, glm53::heads, glm53::rank}, 0x77140004u);
    const auto latent = glm_proj::random_rows({context, glm53::rank}, 0x77140005u);
    mx::eval(q, weights, bank32, bank16, query, latent);

    const auto probes_before = glm53::fast_select_counts.probes;
    const auto calls_before = glm53::fast_select_counts.calls;
    const auto sdpa_before = glm_mla_decode_sdpa::counts.calls;

    const auto t0 = std::chrono::steady_clock::now();
    auto ids16 = glm53::select_decode(q, weights, bank16, past, 2, context);
    auto out16 = glm_mla_decode_sdpa::run(query, latent, ids16);
    mx::eval(ids16, out16);
    const double first_ms = elapsed_ms(t0);

    check(glm53::fast_select_counts.probes == probes_before,
          "first rows=2 select_decode after prewarm_pair triggered a probe");
    check(glm53::fast_select_counts.calls == calls_before + 1,
          "first rows=2 select_decode did not take fast path");
    check(glm_mla_decode_sdpa::counts.calls == sdpa_before + 1,
          "first rows=2 glm_mla_decode_sdpa::run did not run");

    std::vector<double> warm_times;
    for (int i = 0; i < 7; ++i) {
        const auto tw = std::chrono::steady_clock::now();
        auto ids_w = glm53::select_decode(q, weights, bank16, past, 2, context);
        auto out_w = glm_mla_decode_sdpa::run(query, latent, ids_w);
        mx::eval(ids_w, out_w);
        warm_times.push_back(elapsed_ms(tw));
    }
    std::sort(warm_times.begin(), warm_times.end());
    const double warm_median = warm_times[warm_times.size() / 2];

    // Check FP32 bank path as well (zero new probe).
    const auto probes_fp32 = glm53::fast_select_counts.probes;
    auto ids32 = glm53::select_decode(q, weights, bank32, past, 2, context);
    mx::eval(ids32);
    check(glm53::fast_select_counts.probes == probes_fp32,
          "first rows=2 FP32 select_decode after prewarm_pair triggered a probe");

    // Check 0-ULP parity: select_decode vs stock select, and rows=2 SDPA vs 1-row SDPA.
    auto ref_ids16 = glm53::select(q, weights, glm53::fp32(bank16), past, 2, context);
    auto ref_ids32 = glm53::select(q, weights, bank32, past, 2, context);
    check(mx::array_equal(ids16, ref_ids16).item<bool>(),
          "rows=2 BF16 select_decode 0-ULP mismatch vs stock select");
    check(mx::array_equal(ids32, ref_ids32).item<bool>(),
          "rows=2 FP32 select_decode 0-ULP mismatch vs stock select");

    auto out_r0 = glm_mla_decode_sdpa::run(mx::slice(query, {0, 0, 0}, {1, glm53::heads, glm53::rank}),
                                           latent, mx::slice(ids16, {0, 0}, {1, ids16.shape(1)}));
    auto out_r1 = glm_mla_decode_sdpa::run(mx::slice(query, {1, 0, 0}, {2, glm53::heads, glm53::rank}),
                                           latent, mx::slice(ids16, {1, 0}, {2, ids16.shape(1)}));
    auto out_rows1 = mx::concatenate({out_r0, out_r1}, 0);
    check(same_bits(out16, out_rows1),
          "rows=2 glm_mla_decode_sdpa::run 0-ULP mismatch vs row-by-row run");

    std::printf("PASS glm_mtp dual-row sparse prewarm (200K pools=%d): first=%.3f ms, warm_median=%.3f ms, probes=0, 0-ULP\n",
                pools, first_ms, warm_median);
    check_timing(first_ms < 3.0 * warm_median + 2.0,
          "first rows=2 sparse select+SDPA had JIT/probe spike: first=" +
              std::to_string(first_ms) + " ms vs warm_median=" + std::to_string(warm_median) + " ms");
}

void check_grouped_flash_fold(const Model& model) {
    if (!flash_prefill_pipeline::enabled()) {
        return;
    }
    Session grouped(model, 512), stock(model, 512);
    grouped.flash_mtp.emplace(512);
    stock.flash_mtp.emplace(512);
    for (int chunk = 0; chunk < 2; ++chunk) {
        constexpr int rows = 129;
        const auto ids = prompt(rows, 42 + chunk);
        const auto pos = positions(chunk * rows, rows);
        uint32_t grouped_seed = 0, stock_seed = 0;
        std::vector<float> grouped_logits(vocabulary), stock_logits(vocabulary);
        const auto submissions = flash_prefill_pipeline::counts.submissions;
        forward(grouped, ids, pos.data(), {}, grouped_logits, vocabulary,
                &grouped_seed, false, true);
        forward(stock, ids, pos.data(), {}, stock_logits, vocabulary,
                &stock_seed, false, false);
        check(flash_prefill_pipeline::counts.submissions > submissions,
              "grouped Flash prefill did not submit a group");
        check(grouped_seed == stock_seed &&
              std::memcmp(grouped_logits.data(), stock_logits.data(),
                          grouped_logits.size() * sizeof(float)) == 0,
              "grouped Flash readout differs from the stock prefill");
        const auto& a = *grouped.flash_mtp;
        const auto& b = *stock.flash_mtp;
        check(a.pending_position == b.pending_position && a.offset() == (chunk + 1) * rows - 1 &&
              a.offset() == b.offset() && a.consumed == b.consumed, "Flash MTP folded the wrong rows");
        std::vector<Array> actual, expected;
        flash_mtp::retain(actual, a);
        flash_mtp::retain(expected, b);
        check(actual.size() == expected.size() && !actual.empty(), "Flash MTP cache layouts differ");
        for (size_t i = 0; i < actual.size(); ++i) {
            check(mismatches(actual[i], expected[i]) == 0, "early Flash MTP fold differs from late fold");
        }
    }
    std::printf("PASS grouped Flash prefill logits and MTP cache roots (0-ULP)\n");
}

// The attention kernels read lane and row counts at run time, so the widths a shrinking batch
// passes through share the pipelines of the full width.
void test_qwen27_attention_width_pipelines() {
    const auto kv = make_values(4 * 64, 256, mx::bfloat16, 3);
    const auto cache = mx::contiguous(mx::reshape(kv, {4, 64, 256}));
    const auto norm = mx::ones({256}, mx::bfloat16);
    const attention_detail::RotaryEmbedding rotary(false);
    mx::eval(cache, norm);
    const std::array<const Array*, 4> caches{&cache, &cache, &cache, &cache};
    const std::array<int, 4> pasts{20, 24, 31, 40};
    const auto attend = [&](bool nax, int lanes, int rows, int blocks = 32) {
        const int total = lanes * rows;
        const auto qg = make_values(total, 2 * qwen35::query_width, mx::bfloat16, 5);
        const auto q = mx::reshape(make_values(total, qwen35::query_width, mx::bfloat16, 7), {total, 24, 256});
        const auto ks = std::span(caches).first(lanes);
        const auto lengths = std::span(pasts).first(lanes);
        return nax ? qwen27_pair_sdpa::launch_gated_nax(q, qg, ks, ks, lengths, rows)
                   : qwen27_pair_sdpa::launch_gated_rows(q, qg, ks, ks, lengths, rows, blocks);
    };
    // Building the inputs can take MLX copy pipelines, so look only at the attention kernels.
    const auto built_attention = [] {
        for (const auto& name : pipeline_counter::take()) {
            if (name.find("_qwen27_") != std::string::npos || name.find("_qk_norm_rope") != std::string::npos) {
                return name;
            }
        }
        return std::string{};
    };
    const auto rope = [&](int rows) {
        const auto [q, k] = qwen35::qk_norm_rope_fused(
            make_values(rows, 2 * qwen35::query_width, mx::bfloat16, 11),
            make_values(rows, 1024, mx::bfloat16, 13), norm, norm,
            mx::zeros({rows, 3}, mx::int32), rotary, false);
        return std::vector<Array>{q, k};
    };
    std::vector<bool> routes{false};
    if (qwen27_pair_sdpa::nax_available()) {
        routes.push_back(true);
    }
    for (const bool nax : routes) {
        const auto full = attend(nax, 4, 2);
        mx::eval(full);
        check(!built_attention().empty(), "the pipeline counter missed the full attention width");
        for (const int lanes : {3, 2, 1}) {
            const auto narrow = attend(nax, lanes, 2);
            mx::eval(narrow);
        }
        if (nax) {
            for (const int lanes : {4, 3, 2, 1}) {
                mx::eval(attend(nax, lanes, 1));
            }
        }
        const auto built = built_attention();
        check(built.empty(), "a narrower attention width built " + built);
    }
    mx::eval(attend(false, 4, 2, 64));
    check(!built_attention().empty(), "the pipeline counter missed the two-pass attention");
    for (const int lanes : {3, 2, 1}) {
        mx::eval(attend(false, lanes, 2, 64));
    }
    const auto built = built_attention();
    check(built.empty(), "a narrower two-pass attention width built " + built);
    mx::eval(rope(8));
    check(!built_attention().empty(), "the pipeline counter missed the first Q/K norm");
    for (const int rows : {6, 4, 3, 17}) {
        mx::eval(rope(rows));
    }
    check(built_attention().empty(), "Q/K norm and RoPE built a pipeline for a new row count");
    std::printf("PASS Qwen27 attention widths share their pipelines (NAX=%d)\n", int(routes.size() > 1));
}

void test_flash_decode_prewarm() {
    trunk_layers = 2;
    layer_pattern = "GQ";
    ple_index = 0;
    const auto g = geometry("a3b");
    Model model(true, false);
    model.flash_geom = FlashGeometry::qwen4_a3b();
    model.eos = eos_token;
    model.top_k = g.top_k;
    model.normalize_top_k = true;
    model.scoped_batch_defaults = true;
    model.mtp_requested = true;
    model.flash_mtp_experts = g.experts;
    model.layers = {{"language_model.model.layers.0", true, true},
                    {"language_model.model.layers.1", false, false}};
    build_model(model, g);
    check_flash_mtp(model);
    qsa_singleton::prewarm(true);
    qsa_indexed_decode::prewarm(g.q_heads);
    flash_batch_qsa::prewarm(true);

    const auto qmv_before = row_exact_qmv::calls;
    const auto moe_before = flash_decode_moe::counts.layers;
    const auto hc_before = flash_hc_v2::calls;
    const auto gdn_before = gdn::decode_calls;
    const auto mtp_before = flash_mtp::totals.drafts;
    const auto active_before = mx::get_active_memory();
    const auto start = Clock::now();
    prewarm_flash_mtp(model);
    std::printf("Flash model decode prewarm %.3f ms\n", elapsed_ms(start));
    check(row_exact_qmv::calls == qmv_before && flash_decode_moe::counts.layers == moe_before &&
              flash_hc_v2::calls == hc_before && gdn::decode_calls == gdn_before &&
              flash_mtp::totals.drafts == mtp_before, "Flash prewarm changed request statistics");
    // The scratch caches and graphs of the prewarm are gone once it returns. Synchronize before
    // sampling active memory so Metal completion handlers finish releasing temporaries. The first
    // run also builds the lasting process state (probe verdicts and their arrays), so a second
    // run measures what one prewarm keeps.
    mx::synchronize();
    const auto active_first = mx::get_active_memory();
    prewarm_flash_mtp(model);
    mx::synchronize();
    const auto active_second = mx::get_active_memory();
    std::printf("Flash prewarm active memory %zu -> %zu -> %zu bytes\n", active_before, active_first,
                active_second);
    check(active_second <= active_first, "Flash prewarm kept its scratch caches");

    // Every shape the request path decodes or verifies: W decode lanes, W verify pairs and
    // the copy rows of one session (4, 6 or 8 rows in one cache).
    const std::array<std::pair<int, int>, 11> shapes{{
        {1, 1}, {2, 1}, {3, 1}, {4, 1}, {1, 2}, {2, 2}, {3, 2}, {4, 2}, {1, 4}, {1, 6}, {1, 8}}};
    for (const auto& [lanes, lane_rows] : shapes) {
        const auto dense_before = qsa_native::counts.dense_rows;
        const auto sparse_before = qsa_singleton::selected_rows + qsa_native::counts.portable_sparse_rows;
        const auto first_start = Clock::now();
        auto first = flash_decode_warmup(model, lanes, lane_rows);
        mx::eval(first);
        const double first_ms = elapsed_ms(first_start);
        check(qsa_native::counts.dense_rows == dense_before,
              "Flash warmup took the dense route (lanes=" + std::to_string(lanes) + ")");
        check(qsa_singleton::selected_rows + qsa_native::counts.portable_sparse_rows > sparse_before,
              "Flash warmup did not reach the sparse route (lanes=" + std::to_string(lanes) + ")");
        std::vector<double> times;
        std::vector<Array> warm;
        for (int repeat = 0; repeat < 7; ++repeat) {
            const auto warm_start = Clock::now();
            warm = flash_decode_warmup(model, lanes, lane_rows);
            mx::eval(warm);
            times.push_back(elapsed_ms(warm_start));
        }
        std::sort(times.begin(), times.end());
        const double median = times[times.size() / 2];
        check(first.size() == warm.size() && !first.empty(), "Flash decode graph missing");
        for (size_t i = 0; i < first.size(); ++i) {
            const auto a = mx::contiguous(first[i]);
            const auto b = mx::contiguous(warm[i]);
            mx::eval(a, b);
            check(a.shape() == b.shape() && a.dtype() == b.dtype() &&
                      std::memcmp(a.data<uint8_t>(), b.data<uint8_t>(), a.nbytes()) == 0,
                  "Flash prewarmed graph differs from the repeated graph");
        }
        std::printf("Flash decode lanes=%d rows=%d: first %.3f ms, warm %.3f ms, delta %.3f ms (0-ULP)\n",
                    lanes, lane_rows, first_ms, median, first_ms - median);
        check_timing(first_ms - median < 5.0, "Flash first decode graph exceeded the 5 ms JIT threshold");
    }
    check_grouped_flash_fold(model);
}

} // namespace

int main(int argc, char** argv) {
    try {
        mx::set_default_device(mx::Device::gpu);
        timing_gate = argc == 2 && std::string_view(argv[1]) == "--timing-gate";
        if (argc == 2 && std::string_view(argv[1]) == "--bench-prefill") {
            bench_prefill_kernels();
            return failures ? 1 : 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--prefill-only") {
            test_prefill_kernels();
            return 0;
        }
        pipeline_counter::install();
        test_qwen27_attention_width_pipelines();
        test_flash_decode_prewarm();
        test_row_exact_qmv_jit_and_parity();
        test_router_logits_jit_and_parity();
        test_glm_mtp_dual_row_sparse_prewarm();
        test_prefill_kernels();
        std::printf("ALL PREFILL, DECODE JIT AND SPARSE PREWARM CHECKS PASSED (100%% 0-ULP)\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
