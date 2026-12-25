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
#include <spawn.h>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

extern char** environ;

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

vf::inkling2::NativeConfig make_inkling2_test_config(bool with_mtp) {
    auto c = vf::inkling2::Inkling2Config::mini_synthetic();
    c.has_mtp = with_mtp;
    vf::inkling2::NativeConfig nc{};
    nc.vocab_size = c.vocab_size;
    nc.unpadded_vocab_size = c.unpadded_vocab_size;
    nc.hidden_size = c.hidden_size;
    nc.num_hidden_layers = c.num_hidden_layers;
    nc.max_position_embeddings = c.max_position_embeddings;
    nc.num_attention_heads = c.num_attention_heads;
    nc.num_key_value_heads = c.num_key_value_heads;
    nc.head_dim = c.head_dim;
    nc.sliding_window_size = c.sliding_window_size;
    nc.swa_ring_slack = c.swa_ring_slack;
    nc.sconv_kernel_size = c.sconv_kernel_size;
    nc.d_rel = c.d_rel;
    nc.rel_extent = c.rel_extent;
    nc.log_scaling_n_floor = c.log_scaling_n_floor;
    nc.n_layers_per_attn_res_block = c.n_layers_per_attn_res_block;
    nc.core_start = c.core_start;
    nc.core_end = c.core_end;
    nc.num_passes = c.num_passes;
    nc.gate_rank = c.gate_rank;
    nc.n_routed_experts = c.n_routed_experts;
    nc.num_experts_per_tok = c.num_experts_per_tok;
    nc.intermediate_size = c.intermediate_size;
    nc.nvfp4_layer_count = c.nvfp4_layer_count;
    nc.kv_page_rows = c.kv_page_rows;
    nc.has_mtp = with_mtp ? 1 : 0;
    nc.mtp_num_layers = with_mtp ? c.mtp_num_layers : 0;
    nc.mtp_intermediate_size = with_mtp ? c.mtp_intermediate_size : 0;
    nc.mtp_block_size = with_mtp ? c.mtp_block_size : 0;
    nc.mtp_markov_rank = with_mtp ? c.mtp_markov_rank : 0;
    for (int i = 0; i < 4; ++i) {
        nc.mtp_target_layer_ids[i] = with_mtp ? c.mtp_target_layer_ids[i] : 0;
    }
    nc.rms_norm_eps = c.rms_norm_eps;
    nc.final_logit_softcapping = c.final_logit_softcapping;
    nc.qk_l2_clip_threshold = c.qk_l2_clip_threshold;
    nc.rel_l2_clip_threshold = c.rel_l2_clip_threshold;
    nc.log_scaling_alpha = c.log_scaling_alpha;
    nc.route_scale = c.route_scale;
    nc.mlp_gate_softcap = c.mlp_gate_softcap;
    nc.mlp_up_softcap = c.mlp_up_softcap;
    nc.mtp_rope_theta = with_mtp ? c.mtp_rope_theta : 0.0f;
    return nc;
}

void load_synthetic_inkling2_weights(void* handle, const vf::inkling2::Inkling2Config& c,
                                     char* err, size_t err_cap) {
    auto send_bf16 = [&](const std::string& name, std::initializer_list<int32_t> dims,
                         uint32_t seed, bool mtp = false) {
        std::vector<int32_t> shape(dims);
        size_t count = 1;
        for (int32_t dim : shape) count *= static_cast<size_t>(dim);
        std::vector<uint16_t> buf(count);
        for (size_t i = 0; i < count; ++i) {
            const float v =
                0.02f * static_cast<float>((static_cast<uint32_t>(i * 131 + seed) % 17) - 8) / 8.0f;
            uint32_t bits = 0;
            std::memcpy(&bits, &v, sizeof(bits));
            buf[i] = static_cast<uint16_t>(bits >> 16);
        }
        vf::inkling2::TensorView tv{buf.data(), buf.size() * 2, shape.data(), shape.size(), 0};
        const int rc = mtp ? vf_inkling2_text_load_mtp_tensor(handle, name.c_str(), &tv, err, err_cap)
                           : vf_inkling2_text_load_tensor(handle, name.c_str(), &tv, err, err_cap);
        check(rc == 0, name + ": " + err);
    };
    auto send_f32 = [&](const std::string& name, std::initializer_list<int32_t> dims, uint32_t seed) {
        std::vector<int32_t> shape(dims);
        size_t count = 1;
        for (int32_t dim : shape) count *= static_cast<size_t>(dim);
        std::vector<float> buf(count);
        for (size_t i = 0; i < count; ++i) {
            buf[i] =
                0.05f * static_cast<float>((static_cast<uint32_t>(i * 97 + seed) % 19) - 9) / 9.0f;
        }
        vf::inkling2::TensorView tv{buf.data(), buf.size() * 4, shape.data(), shape.size(), 1};
        check(vf_inkling2_text_load_tensor(handle, name.c_str(), &tv, err, err_cap) == 0,
              name + ": " + err);
    };

    const int d = c.hidden_size;
    send_bf16("model.llm.embed.weight", {c.vocab_size, d}, 1);
    send_bf16("model.llm.embed_norm.weight", {d}, 2);
    send_bf16("model.llm.norm.weight", {d}, 3);
    send_bf16("model.llm.unembed.weight", {c.unpadded_vocab_size, d}, 4);
    send_f32("model.llm.attn_res.output_query", {d}, 5);
    send_f32("model.llm.middle_cycle_cross_pass_queries", {2 * c.core_len(), d}, 6);
    send_f32("model.llm.middle_cycle_cross_pass_kv_queries", {2 * c.core_len(), d}, 7);
    for (int l = 0; l < c.num_hidden_layers; ++l) {
        const bool global = c.is_global_physical_layer(l);
        if (l > 0) {
            if (global) {
                send_f32("model.llm.attn_res.attn_queries." + std::to_string(l - 1), {3, d}, 10 + l);
            } else {
                send_f32("model.llm.attn_res.attn_queries." + std::to_string(l - 1), {d}, 10 + l);
            }
        }
        send_f32("model.llm.attn_res.mlp_queries." + std::to_string(l), {d}, 40 + l);
        const std::string p = "model.llm.layers." + std::to_string(l) + ".";
        if (global) {
            send_bf16(p + "q_input_norm.weight", {d}, 100 + l);
            send_bf16(p + "k_input_norm.weight", {d}, 110 + l);
            send_bf16(p + "v_input_norm.weight", {d}, 120 + l);
            send_bf16(p + "attn.k_sconv.static_w", {c.sconv_kernel_size, c.kv_dim()}, 130 + l);
            send_bf16(p + "attn.k_sconv.weight_proj", {c.num_key_value_heads * c.sconv_kernel_size, d}, 140 + l);
            send_bf16(p + "attn.v_sconv.static_w", {c.sconv_kernel_size, c.kv_dim()}, 150 + l);
            send_bf16(p + "attn.v_sconv.weight_proj", {c.num_key_value_heads * c.sconv_kernel_size, d}, 160 + l);
        } else {
            send_bf16(p + "attn_norm.weight", {d}, 170 + l);
            send_bf16(p + "attn.k_sconv.weight", {c.kv_dim(), 1, c.sconv_kernel_size}, 180 + l);
            send_bf16(p + "attn.v_sconv.weight", {c.kv_dim(), 1, c.sconv_kernel_size}, 190 + l);
        }
        send_bf16(p + "mlp_norm.weight", {d}, 200 + l);
        send_bf16(p + "attn_sconv.weight", {d, 1, c.sconv_kernel_size}, 210 + l);
        send_bf16(p + "mlp_sconv.weight", {d, 1, c.sconv_kernel_size}, 220 + l);
        send_bf16(p + "attn.wq_du.weight", {c.q_dim(), d}, 230 + l);
        send_bf16(p + "attn.wk_dv.weight", {c.kv_dim(), d}, 240 + l);
        send_bf16(p + "attn.wv_dv.weight", {c.kv_dim(), d}, 250 + l);
        send_bf16(p + "attn.wr_du.weight", {c.rel_proj_in_dim(), d}, 260 + l);
        send_bf16(p + "attn.gate_attn.weight", {c.q_dim(), d}, 270 + l);
        send_bf16(p + "attn.attn_sink_proj.weight", {c.num_attention_heads, d}, 280 + l);
        send_bf16(p + "attn.wo_ud.weight", {d, c.q_dim()}, 290 + l);
        send_bf16(p + "attn.q_l2_clip.scale", {c.num_attention_heads, c.head_dim}, 300 + l);
        send_bf16(p + "attn.rel_l2_clip.scale", {c.num_attention_heads, c.d_rel}, 310 + l);
        send_bf16(p + "attn.rel_logits_proj.proj", {c.d_rel, c.rel_extent}, 320 + l);
        send_bf16(p + "mlp.gate.weight", {c.n_routed_experts, d}, 330 + l);
        send_f32(p + "mlp.gate.bias", {c.n_routed_experts}, 340 + l);
        if (c.is_core_physical_layer(l)) {
            for (const char* b : {"attn", "k", "v", "mlp"}) {
                const std::string cp = p + "controllers." + b + ".";
                send_bf16(cp + "down_weight", {c.gate_rank, 2 * d}, 350 + l);
                send_bf16(cp + "gain_weight", {d, c.gate_rank}, 360 + l);
                send_bf16(cp + "forget_weight", {d, c.gate_rank}, 370 + l);
            }
        }
        for (int proj = 0; proj < 2; ++proj) {
            const int out_dim = proj == 0 ? 2 * c.intermediate_size : d;
            const int in_dim = proj == 0 ? d : c.intermediate_size;
            if (c.is_nvfp4_layer(l)) {
                std::vector<uint8_t> w(static_cast<size_t>(c.n_routed_experts) * out_dim * (in_dim / 2), 0x11);
                std::vector<uint8_t> s(static_cast<size_t>(c.n_routed_experts) * out_dim * (in_dim / 16), 0x38);
                std::vector<float> a(static_cast<size_t>(c.n_routed_experts), 1.0f);
                int32_t wd[3] = {c.n_routed_experts, out_dim, in_dim / 2};
                int32_t sd[3] = {c.n_routed_experts, out_dim, in_dim / 16};
                int32_t ad[1] = {c.n_routed_experts};
                vf::inkling2::TensorView wv{w.data(), w.size(), wd, 3, 2};
                vf::inkling2::TensorView sv{s.data(), s.size(), sd, 3, 2};
                vf::inkling2::TensorView av{a.data(), a.size() * 4, ad, 1, 1};
                check(vf_inkling2_text_load_expert_nvfp4(handle, l, proj, &wv, &sv, &av, 448.0f, err, err_cap) == 0,
                      std::string("nvfp4: ") + err);
            } else {
                std::vector<uint8_t> w(static_cast<size_t>(c.n_routed_experts) * out_dim * in_dim, 0x10);
                std::vector<uint8_t> s(static_cast<size_t>(c.n_routed_experts) * out_dim * (in_dim / 32), 0x7f);
                int32_t wd[3] = {c.n_routed_experts, out_dim, in_dim};
                int32_t sd[3] = {c.n_routed_experts, out_dim, in_dim / 32};
                vf::inkling2::TensorView wv{w.data(), w.size(), wd, 3, 2};
                vf::inkling2::TensorView sv{s.data(), s.size(), sd, 3, 2};
                check(vf_inkling2_text_load_expert_mxfp8(handle, l, proj, &wv, &sv, err, err_cap) == 0,
                      std::string("mxfp8: ") + err);
            }
        }
    }
    if (!c.has_mtp) {
        return;
    }
    send_bf16("fuse_weight", {4, 4}, 500, true);
    send_bf16("mask_embed", {d}, 501, true);
    send_bf16("norm.weight", {d}, 502, true);
    send_bf16("markov_head.dflare_norm.weight", {d}, 503, true);
    send_bf16("markov_head.markov_w1.weight", {c.unpadded_vocab_size, c.mtp_markov_rank}, 504, true);
    send_bf16("markov_head.rnn_proj.weight", {3 * c.mtp_markov_rank, 2 * c.mtp_markov_rank + 2 * d}, 505, true);
    send_bf16("markov_head.rnn_proj.bias", {3 * c.mtp_markov_rank}, 506, true);
    send_bf16("markov_head.hidden_out.weight", {d, c.mtp_markov_rank}, 507, true);
    send_bf16("markov_head.hidden_out.bias", {d}, 508, true);
    for (int l = 0; l < c.mtp_num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        send_bf16(p + "dflare_norm.weight", {d}, 600 + l, true);
        send_bf16(p + "input_layernorm.weight", {d}, 610 + l, true);
        send_bf16(p + "post_attention_layernorm.weight", {d}, 620 + l, true);
        send_bf16(p + "self_attn.q_proj.weight", {c.q_dim(), d}, 630 + l, true);
        send_bf16(p + "self_attn.k_proj.weight", {c.kv_dim(), d}, 640 + l, true);
        send_bf16(p + "self_attn.v_proj.weight", {c.kv_dim(), d}, 650 + l, true);
        send_bf16(p + "self_attn.k_proj_ctx.weight", {c.kv_dim(), d}, 660 + l, true);
        send_bf16(p + "self_attn.v_proj_ctx.weight", {c.kv_dim(), d}, 670 + l, true);
        send_bf16(p + "self_attn.o_proj.weight", {d, c.q_dim()}, 680 + l, true);
        send_bf16(p + "self_attn.q_norm.weight", {c.head_dim}, 690 + l, true);
        send_bf16(p + "self_attn.k_norm.weight", {c.head_dim}, 700 + l, true);
        send_bf16(p + "self_attn.k_norm_ctx.weight", {c.head_dim}, 710 + l, true);
        send_bf16(p + "mlp.gate_proj.weight", {c.mtp_intermediate_size, d}, 720 + l, true);
        send_bf16(p + "mlp.up_proj.weight", {c.mtp_intermediate_size, d}, 730 + l, true);
        send_bf16(p + "mlp.down_proj.weight", {d, c.mtp_intermediate_size}, 740 + l, true);
    }
}

bool is_inkling2_prewarm_kernel(std::string_view name) {
    return name.find("vf_inkling2_decode_split_p1") != std::string_view::npos ||
           name.find("vf_inkling2_decode_split_p2") != std::string_view::npos ||
           name.find("vf_inkling2_swa_batch_p1") != std::string_view::npos ||
           name.find("vf_inkling2_paged_decode_split_p1") != std::string_view::npos ||
           name.find("vf_inkling2_global_partial_") != std::string_view::npos ||
           name.find("vf_inkling2_global_merge") != std::string_view::npos ||
           name.find("vf_inkling2_dense_linear_exact") != std::string_view::npos ||
           name.find("vf_inkling2_markov_argmax_p") != std::string_view::npos;
}

void write_logits_file(const std::string& path, const std::vector<float>& logits) {
    std::FILE* out = std::fopen(path.c_str(), "wb");
    check(out != nullptr, "could not open logits output " + path);
    const size_t wrote = std::fwrite(logits.data(), sizeof(float), logits.size(), out);
    std::fclose(out);
    check(wrote == logits.size(), "short write to logits output " + path);
}

std::vector<float> read_logits_file(const std::string& path) {
    std::FILE* in = std::fopen(path.c_str(), "rb");
    check(in != nullptr, "could not open logits file " + path);
    check(std::fseek(in, 0, SEEK_END) == 0, "fseek failed");
    const long bytes = std::ftell(in);
    check(bytes > 0 && (bytes % static_cast<long>(sizeof(float))) == 0, "invalid logits file size");
    std::rewind(in);
    std::vector<float> logits(static_cast<size_t>(bytes) / sizeof(float));
    const size_t read = std::fread(logits.data(), sizeof(float), logits.size(), in);
    std::fclose(in);
    check(read == logits.size(), "short read from logits file " + path);
    return logits;
}

void run_inkling2_overlap_child(const std::string& mode, const std::string& logits_out) {
    pipeline_counter::install();
    char err[512]{};

    if (mode == "early") {
        setenv("VESPERFORGE_LOAD_PREWARM_OVERLAP", "1", 1);
        unsetenv("VESPERFORGE_SKIP_DECODE_PREWARM");
        const auto nc = make_inkling2_test_config(true);
        void* handle = nullptr;
        check(vf_inkling2_model_new(&nc, &handle, err, sizeof(err)) == 0 && handle != nullptr,
              std::string("early vf_inkling2_model_new failed: ") + err);
        check(static_cast<const vf::Model*>(handle)->load_prewarm.launched,
              "early case did not launch load_prewarm");
        vf_text_model_free(handle);
        return;
    }
    if (mode == "failed") {
        setenv("VESPERFORGE_LOAD_PREWARM_OVERLAP", "1", 1);
        unsetenv("VESPERFORGE_SKIP_DECODE_PREWARM");
        const auto nc = make_inkling2_test_config(true);
        void* handle = nullptr;
        check(vf_inkling2_model_new(&nc, &handle, err, sizeof(err)) == 0 && handle != nullptr,
              std::string("failed vf_inkling2_model_new failed: ") + err);
        check(static_cast<const vf::Model*>(handle)->load_prewarm.launched,
              "failed case did not launch load_prewarm");
        check(vf_inkling2_finish(handle, err, sizeof(err)) != 0,
              "incomplete Inkling 2 finish must fail");
        check(!static_cast<const vf::Model*>(handle)->load_prewarm.worker.joinable(),
              "failed Inkling 2 finish left load_prewarm worker joinable");
        vf_text_model_free(handle);
        return;
    }

    const bool with_mtp = (mode != "no_mtp" && mode != "no_mtp_serial");
    const bool is_skip = (mode == "skip");
    const bool is_overlap = (mode == "overlap" || mode == "no_mtp");
    if (is_skip) {
        setenv("VESPERFORGE_SKIP_DECODE_PREWARM", "1", 1);
        setenv("VESPERFORGE_LOAD_PREWARM_OVERLAP", "1", 1);
    } else {
        unsetenv("VESPERFORGE_SKIP_DECODE_PREWARM");
        setenv("VESPERFORGE_LOAD_PREWARM_OVERLAP", is_overlap ? "1" : "0", 1);
    }

    const auto nc = make_inkling2_test_config(with_mtp);
    const auto c = nc.config();
    const uint64_t wide_before = vf::inkling2::dense_linear_wide_calls;
    const uint64_t nax_before = vf::inkling2::attn_decode_detail::nax_remote_launches;
    (void)pipeline_counter::take();

    void* handle = nullptr;
    check(vf_inkling2_model_new(&nc, &handle, err, sizeof(err)) == 0 && handle != nullptr,
          std::string("vf_inkling2_model_new failed: ") + err);
    const auto& model = *static_cast<const vf::Model*>(handle);
    check(model.load_prewarm.launched == is_overlap,
          "unexpected load_prewarm.launched state for mode=" + mode);

    load_synthetic_inkling2_weights(handle, c, err, sizeof(err));
    check(vf_inkling2_finish(handle, err, sizeof(err)) == 0,
          std::string("vf_inkling2_finish failed: ") + err);
    check(vf::inkling2::dense_linear_wide_calls == wide_before &&
              vf::inkling2::attn_decode_detail::nax_remote_launches == nax_before,
          "Inkling 2 load prewarm perturbed thread-local counters in mode=" + mode);

    const auto load_pipelines = pipeline_counter::take();
    const bool built_prewarm_at_load = std::any_of(
        load_pipelines.begin(), load_pipelines.end(),
        [](const std::string& name) { return is_inkling2_prewarm_kernel(name); });
    if (is_skip) {
        check(!built_prewarm_at_load,
              "VESPERFORGE_SKIP_DECODE_PREWARM=1 compiled decode prewarm kernels during load");
    } else {
        if (is_overlap) {
            check(model.load_prewarm.completed.load(std::memory_order_acquire),
                  "overlap load_prewarm did not complete before finish returned");
        }
        check(built_prewarm_at_load,
              "load prewarm built no decode prewarm pipelines in mode=" + mode);
        vf::inkling2::prewarm_decode(*model.inkling2);
        check(pipeline_counter::take().empty(),
              "repeated prewarm_decode built pipelines after finish in mode=" + mode);
    }

    void* session = nullptr;
    check(vf_text_session_new(handle, &session, err, sizeof(err)) == 0 && session != nullptr,
          std::string("vf_text_session_new failed: ") + err);
    std::vector<float> all_logits;
    std::vector<float> step_logits(static_cast<size_t>(c.unpadded_vocab_size), 0.0f);
    uint32_t cur = 1;
    for (int s = 0; s < 4; ++s) {
        const int32_t pos[3] = {s, s, s};
        uint32_t next = 0;
        (void)pipeline_counter::take();
        check(vf_text_decode_p(session, &cur, pos, 1, nullptr, 0, step_logits.data(),
                               step_logits.size(), &next, 0, nullptr, err, sizeof(err)) == 0,
              std::string("vf_text_decode_p failed: ") + err);
        const auto step_built = pipeline_counter::take();
        if (s == 0) {
            const bool built_prewarm_at_decode = std::any_of(
                step_built.begin(), step_built.end(),
                [](const std::string& name) { return is_inkling2_prewarm_kernel(name); });
            if (is_skip) {
                check(built_prewarm_at_decode,
                      "first decode after VESPERFORGE_SKIP_DECODE_PREWARM=1 did not compile decode kernels");
            } else {
                for (const auto& name : step_built) {
                    check(!is_inkling2_prewarm_kernel(name),
                          "first decode built prewarmed kernel " + name + " in mode=" + mode);
                }
            }
        } else {
            check(step_built.empty(),
                  "steady decode step " + std::to_string(s) + " built pipelines in mode=" + mode);
        }
        all_logits.insert(all_logits.end(), step_logits.begin(), step_logits.end());
        cur = next;
    }
    vf_text_session_free(session);
    vf_text_model_free(handle);
    if (!logits_out.empty()) {
        write_logits_file(logits_out, all_logits);
    }
}

void spawn_inkling2_case(const char* argv0, const std::string& mode, const std::string& logits_out = {}) {
    const std::string arg1 = "--inkling2-overlap-case=" + mode;
    const std::string arg2 = logits_out.empty() ? std::string() : ("--logits-out=" + logits_out);
    std::vector<char*> argv;
    argv.push_back(const_cast<char*>(argv0));
    argv.push_back(const_cast<char*>(arg1.c_str()));
    if (!arg2.empty()) {
        argv.push_back(const_cast<char*>(arg2.c_str()));
    }
    argv.push_back(nullptr);
    pid_t pid = 0;
    const int rc = posix_spawnp(&pid, argv0, nullptr, nullptr, argv.data(), environ);
    check(rc == 0, "posix_spawnp failed for mode=" + mode);
    int status = 0;
    check(waitpid(pid, &status, 0) == pid, "waitpid failed for mode=" + mode);
    check(WIFEXITED(status) && WEXITSTATUS(status) == 0,
          "cold subprocess failed for mode=" + mode + " status=" + std::to_string(status));
}

void test_inkling2_load_prewarm_overlap(const char* argv0) {
    char tmpl[] = "/tmp/vf-inkling2-prewarm-XXXXXX";
    char* dir = mkdtemp(tmpl);
    check(dir != nullptr, "mkdtemp failed");
    const std::string base(dir);
    const std::string overlap_path = base + "/overlap.bin";
    const std::string serial_path = base + "/serial.bin";
    const std::string skip_path = base + "/skip.bin";
    const std::string no_mtp_path = base + "/no_mtp.bin";
    const std::string no_mtp_serial_path = base + "/no_mtp_serial.bin";
    struct Cleanup {
        std::string dir;
        std::vector<std::string> files;
        ~Cleanup() {
            for (const auto& f : files) std::remove(f.c_str());
            rmdir(dir.c_str());
        }
    } const cleanup{base, {overlap_path, serial_path, skip_path, no_mtp_path, no_mtp_serial_path}};

    spawn_inkling2_case(argv0, "early");
    spawn_inkling2_case(argv0, "failed");
    spawn_inkling2_case(argv0, "skip", skip_path);
    spawn_inkling2_case(argv0, "overlap", overlap_path);
    spawn_inkling2_case(argv0, "serial", serial_path);
    spawn_inkling2_case(argv0, "no_mtp", no_mtp_path);
    spawn_inkling2_case(argv0, "no_mtp_serial", no_mtp_serial_path);

    const auto overlap_logits = read_logits_file(overlap_path);
    const auto serial_logits = read_logits_file(serial_path);
    const auto skipped_logits = read_logits_file(skip_path);
    check(overlap_logits.size() == serial_logits.size() &&
              std::memcmp(overlap_logits.data(), serial_logits.data(),
                          overlap_logits.size() * sizeof(float)) == 0,
          "cold overlap load prewarm diverged from serial load prewarm");
    check(overlap_logits.size() == skipped_logits.size() &&
              std::memcmp(overlap_logits.data(), skipped_logits.data(),
                          overlap_logits.size() * sizeof(float)) == 0,
          "cold VESPERFORGE_SKIP_DECODE_PREWARM=1 diverged from prewarmed decode");

    const auto no_mtp_logits = read_logits_file(no_mtp_path);
    const auto no_mtp_serial_logits = read_logits_file(no_mtp_serial_path);
    check(no_mtp_logits.size() == no_mtp_serial_logits.size() &&
              std::memcmp(no_mtp_logits.data(), no_mtp_serial_logits.data(),
                          no_mtp_logits.size() * sizeof(float)) == 0,
          "cold no_mtp overlap load prewarm diverged from serial");
    std::printf("PASS inkling2 load-time overlap prewarm cold-subprocess (early, failed, skip, overlap, serial, no_mtp, 0-ULP)\n");
}

struct BailingTestConfig {
    vf::bailing::BailingV3Config cfg;
    vf::bailing::NativeConfig nc{};

    explicit BailingTestConfig(vf::bailing::BailingV3Config c) : cfg(std::move(c)) {
        nc.vocab_size = cfg.vocab_size;
        nc.hidden_size = cfg.hidden_size;
        nc.num_hidden_layers = cfg.num_hidden_layers;
        nc.num_nextn_layers = cfg.num_nextn_layers;
        nc.layer_group_size = cfg.layer_group_size;
        nc.first_k_dense_replace = cfg.first_k_dense_replace;
        nc.num_heads = cfg.num_heads;
        nc.head_dim = cfg.head_dim;
        nc.dense_inter_size = cfg.dense_inter_size;
        nc.moe_inter_size = cfg.moe_inter_size;
        nc.shared_inter_size = cfg.moe_inter_size * cfg.num_shared_experts;
        nc.num_experts = cfg.num_experts;
        nc.top_k = cfg.top_k;
        nc.n_group = cfg.n_group;
        nc.topk_group = cfg.topk_group;
        nc.num_shared_experts = cfg.num_shared_experts;
        nc.q_lora_rank = cfg.q_lora_rank.value_or(0);
        nc.kv_lora_rank = cfg.kv_lora_rank;
        nc.qk_nope_dim = cfg.qk_nope_dim;
        nc.qk_rope_dim = cfg.qk_rope_dim;
        nc.v_head_dim = cfg.v_head_dim;
        nc.short_conv_kernel_size = cfg.short_conv_kernel_size;
        nc.max_position_embeddings = cfg.max_position_embeddings;
        nc.original_max_position_embeddings = cfg.original_max_position_embeddings;
        nc.routed_scaling_factor = cfg.routed_scaling_factor;
        nc.kda_lower_bound = cfg.kda_lower_bound;
        nc.rms_norm_eps = cfg.rms_norm_eps;
        nc.rope_theta = cfg.rope_theta;
        nc.yarn_factor = cfg.yarn_factor;
        nc.yarn_mscale = cfg.yarn_mscale;
        nc.yarn_mscale_all_dim = cfg.yarn_mscale_all_dim;
        nc.routed_limits = cfg.routed_swiglu_limits.empty() ? nullptr : cfg.routed_swiglu_limits.data();
        nc.routed_count = cfg.routed_swiglu_limits.size();
        nc.shared_limits = cfg.shared_swiglu_limits.empty() ? nullptr : cfg.shared_swiglu_limits.data();
        nc.shared_count = cfg.shared_swiglu_limits.size();
        nc.q3_draft_head = 0;
        nc.mrope_section[0] = cfg.mrope_section[0];
        nc.mrope_section[1] = cfg.mrope_section[1];
        nc.mrope_section[2] = cfg.mrope_section[2];
    }
};

BailingTestConfig make_bailing_test_config() {
    auto c = vf::bailing::BailingV3Config::mini_air();
    // Use kv_lora_rank >= 128 so mla_kv_prep_fused compiles vf_bailing_mla_kv_prep_bf16.
    c.kv_lora_rank = 128;
    // Cover both a full KV page and a trailing partial page during load prewarm.
    c.max_position_embeddings = c.kv_page_rows + 16;
    return BailingTestConfig(std::move(c));
}

void load_synthetic_bailing_weights(void* handle, const vf::bailing::BailingV3Config& c,
                                    int shared_size, char* err, size_t err_cap) {
    auto send_bf16 = [&](int32_t layer, const char* name, std::initializer_list<int32_t> dims,
                         uint32_t seed) {
        std::vector<int32_t> shape(dims);
        size_t count = 1;
        for (int32_t dim : shape) count *= static_cast<size_t>(dim);
        std::vector<uint16_t> buf(count);
        for (size_t i = 0; i < count; ++i) {
            const float v =
                0.02f * static_cast<float>(static_cast<int>(static_cast<uint32_t>(i * 131 + seed) % 17) - 8) / 8.0f;
            uint32_t bits = 0;
            std::memcpy(&bits, &v, sizeof(bits));
            buf[i] = static_cast<uint16_t>(bits >> 16);
        }
        vf::bailing::TensorView tv{buf.data(), buf.size() * 2, shape.data(), shape.size(), 0};
        check(vf_bailing_load_tensor(handle, layer, name, &tv, nullptr, err, err_cap) == 0,
              std::string(name) + ": " + err);
    };
    auto send_f32 = [&](int32_t layer, const char* name, std::initializer_list<int32_t> dims,
                        uint32_t seed) {
        std::vector<int32_t> shape(dims);
        size_t count = 1;
        for (int32_t dim : shape) count *= static_cast<size_t>(dim);
        std::vector<float> buf(count);
        for (size_t i = 0; i < count; ++i) {
            buf[i] =
                0.05f * static_cast<float>(static_cast<int>(static_cast<uint32_t>(i * 97 + seed) % 19) - 9) / 9.0f;
        }
        vf::bailing::TensorView tv{buf.data(), buf.size() * 4, shape.data(), shape.size(), 1};
        check(vf_bailing_load_tensor(handle, layer, name, &tv, nullptr, err, err_cap) == 0,
              std::string(name) + ": " + err);
    };
    auto send_mla = [&](int32_t layer, uint32_t base_seed) {
        const int d = c.hidden_size;
        const int q = c.num_heads * c.qk_head_dim();
        if (c.q_lora_rank) {
            send_bf16(layer, "attention.q_a_proj.weight", {*c.q_lora_rank, d}, base_seed + 1);
            send_bf16(layer, "attention.q_a_layernorm.weight", {*c.q_lora_rank}, base_seed + 2);
            send_bf16(layer, "attention.q_b_proj.weight", {q, *c.q_lora_rank}, base_seed + 3);
        } else {
            send_bf16(layer, "attention.q_proj.weight", {q, d}, base_seed + 1);
        }
        send_bf16(layer, "attention.kv_a_proj_with_mqa.weight", {c.latent_dim(), d}, base_seed + 4);
        send_bf16(layer, "attention.kv_a_layernorm.weight", {c.kv_lora_rank}, base_seed + 5);
        send_bf16(layer, "attention.kv_b_proj.weight",
                  {c.num_heads * (c.qk_nope_dim + c.v_head_dim), c.kv_lora_rank}, base_seed + 6);
        send_bf16(layer, "attention.g_proj.weight", {c.num_heads, d}, base_seed + 7);
        send_bf16(layer, "attention.dense.weight", {d, c.num_heads * c.v_head_dim}, base_seed + 8);
    };
    auto send_moe = [&](int32_t layer, uint32_t base_seed) {
        const int d = c.hidden_size;
        send_bf16(layer, "mlp.gate.weight", {c.num_experts, d}, base_seed + 1);
        send_f32(layer, "mlp.gate.expert_bias", {c.num_experts}, base_seed + 2);
        send_bf16(layer, "mlp.shared_experts.gate_proj.weight", {shared_size, d}, base_seed + 3);
        send_bf16(layer, "mlp.shared_experts.up_proj.weight", {shared_size, d}, base_seed + 4);
        send_bf16(layer, "mlp.shared_experts.down_proj.weight", {d, shared_size}, base_seed + 5);
        for (int proj = 0; proj < 3; ++proj) {
            const int rows = proj == 2 ? d : c.moe_inter_size;
            const int cols = proj == 2 ? c.moe_inter_size : d;
            std::vector<uint8_t> w(static_cast<size_t>(c.num_experts) * rows * cols, 0x10);
            std::vector<float> s(
                static_cast<size_t>(c.num_experts) * ((rows + 127) / 128) * ((cols + 127) / 128),
                0.01f);
            int32_t wd[3] = {c.num_experts, rows, cols};
            int32_t sd[3] = {c.num_experts, (rows + 127) / 128, (cols + 127) / 128};
            vf::bailing::TensorView wv{w.data(), w.size(), wd, 3, 2};
            vf::bailing::TensorView sv{s.data(), s.size() * 4, sd, 3, 1};
            check(vf_bailing_load_expert_bank(handle, layer, proj, 0, &wv, &sv, nullptr, err, err_cap) == 0,
                  std::string("bailing expert bank: ") + err);
        }
    };

    const int d = c.hidden_size;
    send_bf16(-1, "word_embeddings.weight", {c.vocab_size, d}, 1);
    send_bf16(-1, "norm.weight", {d}, 2);
    send_bf16(-1, "lm_head.weight", {c.vocab_size, d}, 3);
    for (int l = 0; l < c.num_hidden_layers; ++l) {
        const uint32_t base = static_cast<uint32_t>(100 + l * 50);
        send_bf16(l, "input_layernorm.weight", {d}, base);
        send_bf16(l, "post_attention_layernorm.weight", {d}, base + 1);
        if (c.is_mla_layer(l)) {
            send_mla(l, base + 10);
        } else {
            const int p = c.kda_proj_dim();
            send_bf16(l, "attention.q_proj.weight", {p, d}, base + 10);
            send_bf16(l, "attention.k_proj.weight", {p, d}, base + 11);
            send_bf16(l, "attention.v_proj.weight", {p, d}, base + 12);
            send_bf16(l, "attention.f_proj.weight", {p, d}, base + 13);
            send_bf16(l, "attention.g_proj.weight", {p, d}, base + 14);
            send_bf16(l, "attention.b_proj.weight", {c.num_heads, d}, base + 15);
            send_bf16(l, "attention.o_proj.weight", {d, p}, base + 16);
            send_bf16(l, "attention.q_conv1d.weight", {p, 1, c.short_conv_kernel_size}, base + 17);
            send_bf16(l, "attention.k_conv1d.weight", {p, 1, c.short_conv_kernel_size}, base + 18);
            send_bf16(l, "attention.v_conv1d.weight", {p, 1, c.short_conv_kernel_size}, base + 19);
            send_f32(l, "attention.A_log", {c.num_heads}, base + 20);
            send_f32(l, "attention.dt_bias", {p}, base + 21);
            send_bf16(l, "attention.o_norm.weight", {c.head_dim}, base + 22);
        }
        if (c.is_moe_layer(l)) {
            send_moe(l, base + 30);
        } else {
            send_bf16(l, "mlp.gate_proj.weight", {c.dense_inter_size, d}, base + 30);
            send_bf16(l, "mlp.up_proj.weight", {c.dense_inter_size, d}, base + 31);
            send_bf16(l, "mlp.down_proj.weight", {d, c.dense_inter_size}, base + 32);
        }
    }
    if (c.num_nextn_layers > 0) {
        const int l = c.num_hidden_layers;
        send_bf16(l, "enorm.weight", {d}, 500);
        send_bf16(l, "hnorm.weight", {d}, 501);
        send_bf16(l, "eh_proj.weight", {d, 2 * d}, 502);
        send_bf16(l, "final_layernorm.weight", {d}, 503);
        send_bf16(l, "input_layernorm.weight", {d}, 504);
        send_bf16(l, "post_attention_layernorm.weight", {d}, 505);
        send_mla(l, 510);
        send_moe(l, 530);
    }
}

bool is_bailing_prewarm_kernel(std::string_view name) {
    return name.find("vf_bailing_mla_kv_prep_bf16") != std::string_view::npos;
}

void run_bailing_overlap_child(const std::string& mode, const std::string& logits_out) {
    pipeline_counter::install();
    char err[512]{};

    if (mode == "early") {
        setenv("VESPERFORGE_LOAD_PREWARM_OVERLAP", "1", 1);
        unsetenv("VESPERFORGE_SKIP_DECODE_PREWARM");
        const auto tc = make_bailing_test_config();
        void* handle = nullptr;
        check(vf_bailing_model_new(&tc.nc, 0, &handle, err, sizeof(err)) == 0 && handle != nullptr,
              std::string("early vf_bailing_model_new failed: ") + err);
        check(static_cast<const vf::Model*>(handle)->load_prewarm.launched,
              "early Bailing case did not launch load_prewarm");
        vf_text_model_free(handle);
        return;
    }
    if (mode == "failed") {
        setenv("VESPERFORGE_LOAD_PREWARM_OVERLAP", "1", 1);
        unsetenv("VESPERFORGE_SKIP_DECODE_PREWARM");
        const auto tc = make_bailing_test_config();
        void* handle = nullptr;
        check(vf_bailing_model_new(&tc.nc, 0, &handle, err, sizeof(err)) == 0 && handle != nullptr,
              std::string("failed vf_bailing_model_new failed: ") + err);
        check(static_cast<const vf::Model*>(handle)->load_prewarm.launched,
              "failed Bailing case did not launch load_prewarm");
        check(vf_bailing_finish(handle, err, sizeof(err)) != 0,
              "incomplete Bailing finish must fail");
        check(!static_cast<const vf::Model*>(handle)->load_prewarm.worker.joinable(),
              "failed Bailing finish left load_prewarm worker joinable");
        vf_text_model_free(handle);
        return;
    }

    const bool is_skip = (mode == "skip");
    const bool is_overlap = (mode == "overlap");
    if (is_skip) {
        setenv("VESPERFORGE_SKIP_DECODE_PREWARM", "1", 1);
        setenv("VESPERFORGE_LOAD_PREWARM_OVERLAP", "1", 1);
    } else {
        unsetenv("VESPERFORGE_SKIP_DECODE_PREWARM");
        setenv("VESPERFORGE_LOAD_PREWARM_OVERLAP", is_overlap ? "1" : "0", 1);
    }

    const auto tc = make_bailing_test_config();
    const uint64_t kv_prep_before = vf::bailing::bailing_mla_kv_prep_dispatch_count();
    (void)pipeline_counter::take();

    void* handle = nullptr;
    check(vf_bailing_model_new(&tc.nc, 0, &handle, err, sizeof(err)) == 0 && handle != nullptr,
          std::string("vf_bailing_model_new failed: ") + err);
    const auto& model = *static_cast<const vf::Model*>(handle);
    check(model.load_prewarm.launched == is_overlap,
          "unexpected Bailing load_prewarm.launched state for mode=" + mode);

    load_synthetic_bailing_weights(handle, tc.cfg, tc.nc.shared_inter_size, err, sizeof(err));
    check(vf_bailing_finish(handle, err, sizeof(err)) == 0,
          std::string("vf_bailing_finish failed: ") + err);
    // Repeated finish must be idempotent.
    check(vf_bailing_finish(handle, err, sizeof(err)) == 0,
          std::string("repeated vf_bailing_finish failed: ") + err);
    check(vf::bailing::bailing_mla_kv_prep_dispatch_count() == kv_prep_before,
          "Bailing load prewarm perturbed bailing_mla_kv_prep_dispatch_count in mode=" + mode);

    const auto load_pipelines = pipeline_counter::take();
    const bool built_prewarm_at_load = std::any_of(
        load_pipelines.begin(), load_pipelines.end(),
        [](const std::string& name) { return is_bailing_prewarm_kernel(name); });
    if (is_skip) {
        check(!built_prewarm_at_load,
              "VESPERFORGE_SKIP_DECODE_PREWARM=1 compiled Bailing decode prewarm kernels during load");
    } else {
        if (is_overlap) {
            check(model.load_prewarm.completed.load(std::memory_order_acquire),
                  "Bailing overlap load_prewarm did not complete before finish returned");
        }
        check(built_prewarm_at_load,
              "Bailing load prewarm built no vf_bailing_mla_kv_prep_bf16 pipeline in mode=" + mode);
        vf::bailing::prewarm_decode(*model.bailing);
        check(pipeline_counter::take().empty(),
              "repeated Bailing prewarm_decode built pipelines after finish in mode=" + mode);
        check(vf::bailing::bailing_mla_kv_prep_dispatch_count() == kv_prep_before,
              "repeated Bailing prewarm_decode perturbed bailing_mla_kv_prep_dispatch_count in mode=" + mode);
    }

    void* session = nullptr;
    check(vf_text_session_new(handle, &session, err, sizeof(err)) == 0 && session != nullptr,
          std::string("vf_text_session_new failed: ") + err);
    std::vector<float> all_logits;
    std::vector<float> step_logits(static_cast<size_t>(tc.cfg.vocab_size), 0.0f);
    uint32_t cur = 1;
    for (int s = 0; s < 4; ++s) {
        const int32_t pos[3] = {s, s, s};
        uint32_t next = 0;
        (void)pipeline_counter::take();
        check(vf_text_decode_p(session, &cur, pos, 1, nullptr, 0, step_logits.data(),
                               step_logits.size(), &next, 0, nullptr, err, sizeof(err)) == 0,
              std::string("Bailing vf_text_decode_p failed: ") + err);
        const auto step_built = pipeline_counter::take();
        if (s == 0) {
            const bool built_prewarm_at_decode = std::any_of(
                step_built.begin(), step_built.end(),
                [](const std::string& name) { return is_bailing_prewarm_kernel(name); });
            if (is_skip) {
                check(built_prewarm_at_decode,
                      "first Bailing decode after VESPERFORGE_SKIP_DECODE_PREWARM=1 did not compile vf_bailing_mla_kv_prep_bf16");
            } else {
                for (const auto& name : step_built) {
                    check(!is_bailing_prewarm_kernel(name),
                          "first Bailing decode built prewarmed kernel " + name + " in mode=" + mode);
                }
            }
        } else {
            for (const auto& name : step_built) {
                check(!is_bailing_prewarm_kernel(name),
                      "Bailing decode step " + std::to_string(s) + " built prewarmed kernel " + name +
                          " in mode=" + mode);
            }
            if (s >= 2 && !step_built.empty()) {
                check(false,
                      "steady Bailing decode step " + std::to_string(s) + " built pipelines (" +
                          step_built.front() + ") in mode=" + mode);
            }
        }
        all_logits.insert(all_logits.end(), step_logits.begin(), step_logits.end());
        cur = next;
    }
    check(vf::bailing::bailing_mla_kv_prep_dispatch_count() > kv_prep_before,
          "Bailing decode did not increment bailing_mla_kv_prep_dispatch_count in mode=" + mode);
    vf_text_session_free(session);
    vf_text_model_free(handle);
    if (!logits_out.empty()) {
        write_logits_file(logits_out, all_logits);
    }
}

void spawn_bailing_case(const char* argv0, const std::string& mode, const std::string& logits_out = {}) {
    const std::string arg1 = "--bailing-overlap-case=" + mode;
    const std::string arg2 = logits_out.empty() ? std::string() : ("--logits-out=" + logits_out);
    std::vector<char*> argv;
    argv.push_back(const_cast<char*>(argv0));
    argv.push_back(const_cast<char*>(arg1.c_str()));
    if (!arg2.empty()) {
        argv.push_back(const_cast<char*>(arg2.c_str()));
    }
    argv.push_back(nullptr);
    pid_t pid = 0;
    const int rc = posix_spawnp(&pid, argv0, nullptr, nullptr, argv.data(), environ);
    check(rc == 0, "posix_spawnp failed for Bailing mode=" + mode);
    int status = 0;
    check(waitpid(pid, &status, 0) == pid, "waitpid failed for Bailing mode=" + mode);
    check(WIFEXITED(status) && WEXITSTATUS(status) == 0,
          "cold Bailing subprocess failed for mode=" + mode + " status=" + std::to_string(status));
}

void test_bailing_load_prewarm_overlap(const char* argv0) {
    char tmpl[] = "/tmp/vf-bailing-prewarm-XXXXXX";
    char* dir = mkdtemp(tmpl);
    check(dir != nullptr, "mkdtemp failed");
    const std::string base(dir);
    const std::string overlap_path = base + "/overlap.bin";
    const std::string serial_path = base + "/serial.bin";
    const std::string skip_path = base + "/skip.bin";
    struct Cleanup {
        std::string dir;
        std::vector<std::string> files;
        ~Cleanup() {
            for (const auto& f : files) std::remove(f.c_str());
            rmdir(dir.c_str());
        }
    } const cleanup{base, {overlap_path, serial_path, skip_path}};

    spawn_bailing_case(argv0, "early");
    spawn_bailing_case(argv0, "failed");
    spawn_bailing_case(argv0, "skip", skip_path);
    spawn_bailing_case(argv0, "overlap", overlap_path);
    spawn_bailing_case(argv0, "serial", serial_path);

    const auto overlap_logits = read_logits_file(overlap_path);
    const auto serial_logits = read_logits_file(serial_path);
    const auto skipped_logits = read_logits_file(skip_path);
    check(overlap_logits.size() == serial_logits.size() &&
              std::memcmp(overlap_logits.data(), serial_logits.data(),
                          overlap_logits.size() * sizeof(float)) == 0,
          "cold Bailing overlap load prewarm diverged from serial load prewarm");
    check(overlap_logits.size() == skipped_logits.size() &&
              std::memcmp(overlap_logits.data(), skipped_logits.data(),
                          overlap_logits.size() * sizeof(float)) == 0,
          "cold Bailing VESPERFORGE_SKIP_DECODE_PREWARM=1 diverged from prewarmed decode");
    std::printf("PASS bailing load-time overlap prewarm cold-subprocess (early, failed, skip, overlap, serial, 0-ULP)\n");
}

} // namespace

int main(int argc, char** argv) {
    try {
        mx::set_default_device(mx::Device::gpu);
        if (argc >= 2 && std::string_view(argv[1]).starts_with("--inkling2-overlap-case=")) {
            const std::string mode = std::string(std::string_view(argv[1]).substr(24));
            std::string logits_out;
            if (argc >= 3 && std::string_view(argv[2]).starts_with("--logits-out=")) {
                logits_out = std::string(std::string_view(argv[2]).substr(13));
            }
            run_inkling2_overlap_child(mode, logits_out);
            return 0;
        }
        if (argc >= 2 && std::string_view(argv[1]).starts_with("--bailing-overlap-case=")) {
            const std::string mode = std::string(std::string_view(argv[1]).substr(23));
            std::string logits_out;
            if (argc >= 3 && std::string_view(argv[2]).starts_with("--logits-out=")) {
                logits_out = std::string(std::string_view(argv[2]).substr(13));
            }
            run_bailing_overlap_child(mode, logits_out);
            return 0;
        }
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
        test_inkling2_load_prewarm_overlap(argv[0]);
        test_bailing_load_prewarm_overlap(argv[0]);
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
