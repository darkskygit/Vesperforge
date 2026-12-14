// GLM decode MoE zero-barrier down kernel and front-loaded decode
// submission.
//
//   A1  combine_zero_barrier (two simdgroups of R rows, no threadgroup barrier) against
//       the baseline slot kernel combine_rows(..., 2), and activate_rows R=4 against R=2
//   A2  glm_schedule::Decode front-loaded submission points and their final group
//   router  glm_router::score and select with BF16 or FP32 gate weights and bias against
//       glm_router::stock at widths 1, 2, 3, 4, 6 and 8
//
// Every MoE comparison is bitwise (raw BF16 bits) at widths 1, 2, 3 and 4, with and
// without the shared expert, on synthetic Q4/Q8 weights, including tied and NaN router
// scores and NaN activations. With --bench the test times the down kernels and the
// gate/up rows on a 288-expert plan whose routes visit every expert once per 36 layers
// (no cache reuse) and reports ms per launch and effective GB/s.
//
// c++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" \
//   -isystem "$MLX_ROOT/include/metal_cpp" tests/native_glm_moe_schedule.cpp \
//   -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o target/native_glm_moe_schedule
// target/native_glm_moe_schedule [--bench]

#include "glm_batch.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace {
namespace mx = mlx::core;
namespace moe = vf::glm_decode_moe;
using vf::Array;

int failures = 0;
bool bench = false;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    failures += !ok;
}

uint64_t mismatches(const Array& a, const Array& b) {
    if (a.shape() != b.shape() || a.dtype() != b.dtype()) {
        return ~uint64_t{0};
    }
    const auto bits = a.itemsize() == 2 ? mx::uint16 : mx::uint32;
    return mx::sum(mx::astype(mx::not_equal(mx::view(a, bits), mx::view(b, bits)), mx::int32))
        .item<int>();
}

bool same(const Array& a, const Array& b) { return mismatches(a, b) == 0; }

Array normal(mx::Shape shape, uint64_t seed, float scale = 1.f, mx::Dtype dtype = mx::bfloat16) {
    return mx::astype(mx::random::normal(shape, mx::float32, 0.f, scale, mx::random::key(seed)), dtype);
}

// Affine packed weights with random codes and small positive scales.
moe::Projection packed(mx::Shape out, int k, int bits, uint64_t seed) {
    auto wshape = out;
    wshape.push_back(k * bits / 32);
    auto gshape = out;
    gshape.push_back(k / 64);
    auto words = mx::random::bits(wshape, 4, mx::random::key(seed));
    auto scales = mx::astype(mx::random::uniform(Array(0.5f / (1 << bits)), Array(2.f / (1 << bits)),
                                                 gshape, mx::float32, mx::random::key(seed + 1)),
                             mx::bfloat16);
    auto biases = mx::astype(mx::astype(scales, mx::float32) * (-0.5f * ((1 << bits) - 1)),
                             mx::bfloat16);
    mx::eval(words, scales, biases);
    return {words, scales, biases};
}

moe::Plan make_plan(int experts, uint64_t seed) {
    return {
        packed({experts, moe::intermediate}, moe::width, 4, seed),
        packed({experts, moe::intermediate}, moe::width, 4, seed + 2),
        packed({experts, moe::width}, moe::intermediate, 4, seed + 4),
        packed({moe::intermediate}, moe::width, 8, seed + 6),
        packed({moe::intermediate}, moe::width, 8, seed + 8),
        packed({moe::width}, moe::intermediate, 8, seed + 10),
    };
}

// Positive route weights normalized like the router (sum 2.5).
Array route_weights(int lanes, uint64_t seed) {
    auto w = mx::random::uniform(Array(0.05f), Array(1.f), {lanes, moe::top_k}, mx::float32,
                                 mx::random::key(seed));
    return (w / mx::sum(w, -1, true)) * 2.5f;
}

// Synthetic router scores on [lanes, 288]: experts below `live` get +4, so every pick
// stays on the synthetic plan. Experts 0 and 1 are NaN and 2..5 tie (on lane 0 only,
// the other lanes keep their random scores).
std::pair<Array, Array> router_scores(int lanes, int live, uint64_t seed) {
    auto sigmoid = mx::random::uniform(Array(0.f), Array(1.f), {lanes, 288}, mx::float32,
                                       mx::random::key(seed));
    mx::eval(sigmoid);
    std::vector<float> host(sigmoid.data<float>(), sigmoid.data<float>() + lanes * 288);
    std::vector<float> biased(host);
    for (int r = 0; r < lanes; ++r) {
        for (int e = 0; e < 288; ++e) {
            biased[r * 288 + e] += e < live ? 4.f : 0.f;
        }
        biased[r * 288 + 0] = NAN;
        biased[r * 288 + 1] = NAN;
        if (r == 0) {
            for (int e = 2; e < 6; ++e) {
                biased[e] = 4.75f;
                host[e] = 0.75f;
            }
        }
    }
    Array s(host.begin(), {lanes, 288}, mx::float32);
    Array b(biased.begin(), {lanes, 288}, mx::float32);
    mx::eval(s, b);
    return {s, b};
}

// ---------------------------------------------------------------- A1 exactness
void moe_exact() {
    constexpr int experts = 16;
    const auto plan = make_plan(experts, 61);
    for (int lanes : {1, 2, 3, 4}) {
        const auto [sigmoid, biased] = router_scores(lanes, experts, 300 + lanes);
        const auto selected = vf::glm_router::select(sigmoid, biased);
        const auto& ids = selected.ids;
        const auto& weights = selected.weights;
        mx::eval(ids, weights);
        {
            // Router contract: NaN never picked while numbers remain, ties keep lower ids.
            const auto host = mx::astype(ids, mx::int32);
            mx::eval(host);
            bool ok = true;
            for (int r = 0; r < lanes; ++r) {
                int last_tie = -1;
                for (int k = 0; k < 8; ++k) {
                    const int e = host.data<int>()[r * 8 + k];
                    ok = ok && e >= 2 && e < experts;
                    if (r == 0 && e >= 2 && e < 6) {
                        ok = ok && e > last_tie;
                        last_tie = e;
                    }
                }
            }
            check(ok, "A1 router NaN/tie routes lanes=" + std::to_string(lanes));
        }
        const auto x = normal({lanes, moe::width}, 400 + lanes);
        for (bool shared : {false, true}) {
            const auto tag = " lanes=" + std::to_string(lanes) + (shared ? " +shared" : "");
            const auto ref_act = moe::activate_rows(plan, x, &ids, shared, 2).out;
            const auto ref = moe::combine_rows(plan, ref_act, ids, weights, shared, 2);
            mx::eval(ref_act, ref);
            check(same(moe::activate_rows(plan, x, &ids, shared, 4).out, ref_act),
                  "A1 gate/up R=4 bitwise vs R=2" + tag);
            if (lanes == 1 || lanes == 2 || lanes == 4) {
                // In-kernel routes on the NaN/tie scores.
                for (int rows : {2, 4}) {
                    auto fused = moe::activate_rows(plan, x, nullptr, shared, rows, &sigmoid, &biased);
                    check(same(fused.out, ref_act) && same(*fused.ids, ids) &&
                              same(*fused.weights, weights),
                          "A1 in-kernel NaN/tie routes R=" + std::to_string(rows) + tag);
                }
            }
            for (int rows : {2, 4}) {
                const auto got = moe::combine_rows(plan, ref_act, ids, weights, shared,
                                                   moe::zero_barrier | rows);
                const auto bad = mismatches(got, ref);
                check(bad == 0, "A1 down zero-barrier NSG=2 RPS=" + std::to_string(rows) +
                                    " bitwise vs slot kernel" + tag + " (" +
                                    std::to_string(bad) + " diff)");
            }
            {
                // NaN activations and a non-finite route weight propagate the same bits.
                auto act = ref_act;
                const int slots = moe::top_k + shared;
                auto flat = mx::reshape(act, {lanes * slots * moe::intermediate});
                auto index = Array({7, moe::intermediate + 3, moe::intermediate * (slots - 1) + 11},
                                   {3}, mx::int32);
                flat = mx::scatter(flat, index,
                                   mx::astype(mx::full({3, 1}, NAN), mx::bfloat16), 0);
                act = mx::reshape(flat, ref_act.shape());
                // Lane 0 route 0 weight +inf.
                auto wflat = mx::reshape(weights, {lanes * 8});
                wflat = mx::scatter(wflat, Array({0}, {1}, mx::int32), mx::full({1, 1}, INFINITY), 0);
                const auto w_inf = mx::reshape(wflat, {lanes, 8});
                const auto r1 = moe::combine_rows(plan, act, ids, w_inf, shared, 2);
                const auto r2 = moe::combine_rows(plan, act, ids, w_inf, shared,
                                                  moe::zero_barrier | moe::zero_barrier_rows);
                check(same(r1, r2), "A1 down zero-barrier NaN/inf propagation bitwise" + tag);
            }
        }
    }
}

void moe_probe() {
    constexpr int experts = 16;
    const auto plan = make_plan(experts, 81);
    auto gate = normal({288, 4096}, 72, 0.02f);
    auto bias = mx::astype(mx::concatenate({mx::full({experts}, 4.f), mx::zeros({288 - experts})}, 0),
                           mx::bfloat16);
    mx::eval(gate, bias);
    const auto score = [&](const Array& x) {
        auto s = vf::glm_router::score(x, gate, bias, false);
        return std::pair{s[0], s[1]};
    };
    const auto select = [&](const Array& s, const Array& b) {
        auto r = vf::glm_router::select(s, b);
        return std::pair{r.ids, r.weights};
    };
    const auto& on = moe::v2_status(plan, score, select);
    check(on.down_zero_barrier_exact, "A1 v2 probe: zero-barrier down bitwise at lanes 1,2,4 " + on.failure);
    check(on.gate_rows4_exact, "A1 v2 probe: gate/up R=4 bitwise");
    check(on.select_exact, "A1 v2 probe: in-kernel routes bitwise");
    std::printf("INFO A1 active gate_rows=%d down=%s rows=%d select=%d\n", on.gate_rows,
                (on.down_rows & moe::zero_barrier) ? "nsg2" : "slots",
                on.down_rows & ~moe::zero_barrier, on.select);
}

// Router kernel with BF16 or FP32 gate weights and bias against the stock FP32 graph.
void router_dtypes() {
    for (auto weight_dtype : {mx::bfloat16, mx::float32}) {
        for (auto bias_dtype : {mx::bfloat16, mx::float32}) {
            const auto gate = normal({288, 4096}, 91, 0.02f, weight_dtype);
            const auto bias = normal({288}, 92, 0.05f, bias_dtype);
            mx::eval(gate, bias);
            const auto tag = std::string(" weight=") + (weight_dtype == mx::float32 ? "f32" : "bf16") +
                             " bias=" + (bias_dtype == mx::float32 ? "f32" : "bf16");
            for (int rows : {1, 2, 3, 4, 6, 8}) {
                const auto x = normal({rows, 4096}, 900 + rows);
                if (rows == 1 || rows == 2 || rows == 4) {
                    check(vf::glm_router::supports(x, gate, bias),
                          "router supports rows=" + std::to_string(rows) + tag);
                }
                const auto scores = vf::glm_router::score(x, gate, bias, true);
                const auto selected = vf::glm_router::select(scores[0], scores[1]);
                const auto diffs = vf::glm_router::compare(x, gate, bias, scores, selected);
                uint64_t total = 0;
                for (auto d : diffs) {
                    total += d;
                }
                check(total == 0, "router raw/sigmoid/biased/ids/weights bitwise vs stock rows=" +
                                      std::to_string(rows) + tag + " (" + std::to_string(total) +
                                      " diff)");
            }
        }
    }
    const auto x = normal({1, 4096}, 910);
    check(!vf::glm_router::supports(x, normal({288, 4096}, 93, 0.02f, mx::float16),
                                    normal({288}, 94, 0.05f)),
          "router rejects f16 weight");
}

// ---------------------------------------------------------------- A2 schedule
std::vector<int> points(const vf::glm_schedule::Decode& d, int layers) {
    std::vector<int> out;
    for (int done = 1; done <= layers; ++done) {
        if (d.should_submit(done, layers)) {
            out.push_back(done);
        }
    }
    return out;
}

void schedule() {
    using vf::glm_schedule::Decode;
    constexpr uint32_t early = Decode::early_eval_flag;
    const Decode uniform(2, 8), front(2 | early, 8), short_interval(2 | early, 2);
    check(points(uniform, 45) == std::vector<int>{8, 16, 24, 32, 40}, "A2 uniform interval 8 points");
    check(points(front, 45) == std::vector<int>{1, 2, 4, 6, 14, 22, 30, 38},
          "A2 front-loaded points 1,2,4,6,14,22,30,38");
    check(points(front, 45).size() <= 8, "A2 front-loaded submits at most 8 times per step");
    check(points(short_interval, 45) == points(Decode(2, 2), 45),
          "A2 interval below 4 keeps the uniform schedule");
    check(uniform.last_submit(45) == 40 && front.last_submit(45) == 38 &&
              front.last_submit(46) == 38 && front.last_submit(7) == 6 &&
              front.last_submit(3) == 2 && front.last_submit(1) == 0 &&
              uniform.last_submit(8) == 0 && uniform.last_submit(9) == 8,
          "A2 final group starts after the last submission");
    check(points(front, 3) == std::vector<int>{1, 2} && points(front, 1).empty(),
          "A2 no submission at or past the last layer");
    // Live: count async submissions of a 45-layer grouped step.
    for (bool on : {false, true}) {
        Decode d(2 | (on ? early : 0), 8);
        const auto before = vf::glm_schedule::counts.layer_async;
        Array h = mx::zeros({1, 16}, mx::float32);
        for (int layer = 0; layer < 45; ++layer) {
            h = h + 1.f;
            d.start_layer(layer, 45);
            d.submit(layer + 1, 45, h);
        }
        d.readout(h);
        const auto submitted = vf::glm_schedule::counts.layer_async - before;
        check(submitted == (on ? 8u : 5u) && mx::all(mx::equal(h, Array(45.f))).item<bool>(),
              std::string("A2 live grouped step submits ") + (on ? "8 (front-loaded)" : "5 (uniform)") +
                  " times, value unchanged");
    }
}

// ---------------------------------------------------------------- bench
double time_ms(const std::function<std::vector<Array>()>& run, int iterations) {
    for (int i = 0; i < 2; ++i) {
        mx::eval(run());
    }
    std::vector<double> samples;
    for (int i = 0; i < iterations; ++i) {
        const auto start = std::chrono::steady_clock::now();
        mx::eval(run());
        samples.push_back(std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count());
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

// Interleaved rounds so host drift hits every arm alike; median of round medians.
std::vector<double> interleaved(const std::vector<std::function<std::vector<Array>()>>& arms,
                                int rounds = 7, int iterations = 9) {
    std::vector<std::vector<double>> t(arms.size());
    for (int r = 0; r < rounds; ++r) {
        for (size_t a = 0; a < arms.size(); ++a) {
            t[a].push_back(time_ms(arms[a], iterations));
        }
    }
    std::vector<double> out;
    for (auto& v : t) {
        std::sort(v.begin(), v.end());
        out.push_back(v[v.size() / 2]);
    }
    return out;
}

void moe_bench() {
    constexpr int experts = 288;
    constexpr int layers = 36;  // 36 * 8 routes visit all 288 experts once
    std::printf("INFO bench: building the 288-expert plan (~4.1 GB)\n");
    const auto plan = make_plan(experts, 101);
    const double down_row = moe::intermediate / 2 + moe::intermediate / 64 * 4;   // 1152 B
    const double shared_down_row = moe::intermediate + moe::intermediate / 64 * 4;  // 2176 B
    const double gate_row = moe::width / 2 + moe::width / 64 * 4;                 // 2304 B
    const double shared_gate_row = moe::width + moe::width / 64 * 4;              // 4352 B
    std::printf("TABLE kernel | W | variant | ms/launch | GB/s | vs base\n");
    for (int lanes : {1, 2, 4}) {
        std::vector<Array> ids, weights, acts;
        for (int l = 0; l < layers; ++l) {
            std::vector<uint32_t> host(lanes * 8);
            for (int t = 0; t < lanes; ++t) {
                for (int j = 0; j < 8; ++j) {
                    // Distinct experts within a layer; layers rotate through all 288.
                    host[t * 8 + j] = (l * 8 + t * 37 * 8 + j * 1) % experts;
                }
            }
            ids.emplace_back(host.begin(), mx::Shape{lanes, 8}, mx::uint32);
            weights.push_back(route_weights(lanes, 2000 + l * 8 + lanes));
            acts.push_back(normal({lanes, moe::top_k + 1, moe::intermediate}, 3000 + l * 8 + lanes, 0.1f));
        }
        const auto x = normal({lanes, moe::width}, 4000 + lanes);
        {
            std::vector<Array> all{x};
            for (const auto* v : {&ids, &weights, &acts}) {
                all.insert(all.end(), v->begin(), v->end());
            }
            mx::eval(all);
        }
        // Unique weight bytes per launch.
        double down_bytes = 0, gate_bytes = 0;
        {
            const auto& h = ids[0];
            std::vector<int> seen(experts, 0);
            int distinct = 0;
            for (int i = 0; i < lanes * 8; ++i) {
                distinct += !seen[h.data<uint32_t>()[i]]++;
            }
            down_bytes = distinct * moe::width * down_row + moe::width * shared_down_row;
            gate_bytes = distinct * 2.0 * moe::intermediate * gate_row +
                         2.0 * moe::intermediate * shared_gate_row;
        }
        // Exactness on the full-size plan before timing.
        for (int l : {0, 17}) {
            const auto ref = moe::combine_rows(plan, acts[l], ids[l], weights[l], true, 2);
            bool ok = true;
            for (int rows : {2, 4}) {
                ok = ok && same(moe::combine_rows(plan, acts[l], ids[l], weights[l], true,
                                                  moe::zero_barrier | rows), ref);
            }
            ok = ok && same(moe::activate_rows(plan, x, &ids[l], true, 4).out,
                            moe::activate_rows(plan, x, &ids[l], true, 2).out);
            check(ok, "BENCH 288-expert bitwise lanes=" + std::to_string(lanes) +
                          " layer=" + std::to_string(l));
        }
        const auto down = [&](int rows) {
            return [&, rows] {
                std::vector<Array> out;
                for (int l = 0; l < layers; ++l) {
                    out.push_back(moe::combine_rows(plan, acts[l], ids[l], weights[l], true, rows));
                }
                return out;
            };
        };
        const std::vector<std::pair<std::string, int>> downs{
            {"slots R=2 (default)", 2}, {"slots R=4", 4},
            {"nsg2 R=2", moe::zero_barrier | 2}, {"nsg2 R=4", moe::zero_barrier | 4}};
        std::vector<std::function<std::vector<Array>()>> arms;
        for (const auto& d : downs) {
            arms.push_back(down(d.second));
        }
        const auto td = interleaved(arms);
        for (size_t i = 0; i < downs.size(); ++i) {
            const double ms = td[i] / layers;
            std::printf("TABLE down | %d | %s | %.4f | %.1f | %+.1f%%\n", lanes, downs[i].first.c_str(),
                        ms, down_bytes / (ms * 1e6), 100.0 * (td[i] - td[0]) / td[0]);
        }
        const auto gate = [&](int rows) {
            return [&, rows] {
                std::vector<Array> out;
                for (int l = 0; l < layers; ++l) {
                    out.push_back(moe::activate_rows(plan, x, &ids[l], true, rows).out);
                }
                return out;
            };
        };
        const auto tg = interleaved({gate(2), gate(4)});
        for (int i = 0; i < 2; ++i) {
            const double ms = tg[i] / layers;
            std::printf("TABLE gate_up | %d | R=%d | %.4f | %.1f | %+.1f%%\n", lanes, 2 + 2 * i, ms,
                        gate_bytes / (ms * 1e6), 100.0 * (tg[i] - tg[0]) / tg[0]);
        }
        // Chained routed MoE: activate -> combine -> next layer input.
        const auto chain = [&](int gate_rows, int down_rows) {
            return [&, gate_rows, down_rows] {
                Array h = x;
                for (int l = 0; l < layers; ++l) {
                    auto a = moe::activate_rows(plan, h, &ids[l], true, gate_rows).out;
                    h = moe::combine_rows(plan, a, ids[l], weights[l], true, down_rows);
                }
                return std::vector<Array>{h};
            };
        };
        const std::vector<std::pair<std::string, std::pair<int, int>>> chains{
            {"gate R=2 + slots R=2 (default)", {2, 2}},
            {"gate R=2 + slots R=4", {2, 4}},
            {"gate R=2 + nsg2 R=4", {2, moe::zero_barrier | 4}},
            {"gate R=4 + nsg2 R=4", {4, moe::zero_barrier | 4}},
            {"gate R=2 + nsg2 R=2", {2, moe::zero_barrier | 2}}};
        std::vector<std::function<std::vector<Array>()>> carms;
        for (const auto& c : chains) {
            carms.push_back(chain(c.second.first, c.second.second));
        }
        const auto tc = interleaved(carms);
        for (size_t i = 0; i < chains.size(); ++i) {
            const double ms = tc[i] / layers;
            std::printf("TABLE chain | %d | %s | %.4f | %.1f | %+.1f%%\n", lanes, chains[i].first.c_str(),
                        ms, (down_bytes + gate_bytes) / (ms * 1e6), 100.0 * (tc[i] - tc[0]) / tc[0]);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        bench = bench || std::string_view(argv[i]) == "--bench";
    }
    if (mx::default_device() != mx::Device::gpu) {
        std::printf("SKIP needs a Metal GPU\n");
        return 0;
    }
    try {
        schedule();
        router_dtypes();
        moe_exact();
        moe_probe();
        if (bench) {
            moe_bench();
        }
    } catch (const std::exception& error) {
        std::printf("FAIL exception: %s\n", error.what());
        return 1;
    }
    std::printf("%s (%d failures)\n", failures ? "FAILED" : "OK", failures);
    return failures ? 1 : 0;
}
