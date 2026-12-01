// GLM decode chain-depth kernels against the stock decode operators.
//
//   A1  hyper connections (glm_hc_decode): pending writes folded into the next mix
//   A2  KDA (glm_kda_decode): one six-weight input dispatch, f_b / g_b in the kernel
//   A3  routed experts (glm_decode_moe v2): 4 rows per simdgroup, in-kernel routes,
//       and the width-four shared-expert co-launch
//   A4  batch MLA: lane-independent work hoisted out of the lane loop, and the
//       experimental native kv_b_proj contraction
//
// Every comparison is bitwise at rows 1, 2 and 4 (and 3 where the path supports it)
// on synthetic tensors (under 512 MiB in total). With --bench the test also times
// stock against chains (fixed GPU work, wall clock per evaluated chain).
//
// c++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" \
//   -isystem "$MLX_ROOT/include/metal_cpp" tests/native_glm_decode.cpp \
//   -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o target/native_glm_decode
// target/native_glm_decode [--bench]

#include "glm_batch.hpp"

#include <chrono>
#include <cstdio>
#include <functional>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {
namespace mx = mlx::core;
namespace glm = vf::glm53;
namespace precision = vf::precision;
using vf::Array;
using vf::Weights;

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
std::vector<Array> packed(mx::Shape out, int k, int bits, uint64_t seed) {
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

void insert(Weights& w, const std::string& name, int n, int k, int bits, uint64_t seed) {
    auto p = packed({n}, k, bits, seed);
    w.tensors.insert_or_assign(name + ".weight", p[0]);
    w.tensors.insert_or_assign(name + ".scales", p[1]);
    w.tensors.insert_or_assign(name + ".biases", p[2]);
    w.overrides.insert_or_assign(name, vf::Quant{64, bits});
}

precision::Context routes(bool v2) {
    precision::Context context;
    const auto value = v2 ? precision::Override::automatic : precision::Override::disabled;
    context.routing.glm_decode_hc_v2 = value;
    context.routing.glm_decode_kda_v2 = value;
    context.routing.glm_decode_moe_v2 = value;
    return context;
}

double time_ms(const std::function<std::vector<Array>()>& run, int iterations = 20) {
    for (int i = 0; i < 3; ++i) {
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

// Interleaved A/B: alternating rounds so host load drifts hit both arms alike.
std::pair<double, double> ab_ms(const std::function<std::vector<Array>()>& a,
                                 const std::function<std::vector<Array>()>& b, int rounds = 7,
                                 int iterations = 9) {
    std::vector<double> ta, tb;
    for (int r = 0; r < rounds; ++r) {
        ta.push_back(time_ms(a, iterations));
        tb.push_back(time_ms(b, iterations));
    }
    std::sort(ta.begin(), ta.end());
    std::sort(tb.begin(), tb.end());
    return {ta[ta.size() / 2], tb[tb.size() / 2]};
}

void report(const char* name, int width, double stock, double v2) {
    std::printf("BENCH %-30s W=%d stock %.3f ms  fused %.3f ms  delta %+.3f ms (%+.1f%%)\n", name,
                width, stock, v2, v2 - stock, 100.0 * (v2 - stock) / stock);
}

void report(const char* name, int width, std::pair<double, double> t) {
    report(name, width, t.first, t.second);
}

// ---------------------------------------------------------------- A1 hyper connections
// Diagnostic: which arithmetic does the stock comb^T . residual product use?
void hc_carried_diagnostic() {
    static const auto kernel = mx::fast::metal_kernel(
        "fused_diag_carried", {"x", "comb"}, {"y"},
        R"metal(
        const uint i = thread_position_in_grid.x;
        const uint row = thread_position_in_grid.y;
        const uint s = i / 4096, d = i % 4096;
        const device float* c = comb + row * 16;
        const device float* xr = x + size_t(row) * 16384;
        float p[4];
        for (uint t = 0; t < 4; ++t) p[t] = c[t * 4 + s] * xr[t * 4096 + d];
        float v;
        if (MODE == 0) {
            #pragma clang fp contract(off)
            v = 0.0f; for (uint t = 0; t < 4; ++t) v = v + p[t];
        } else if (MODE == 1) {
            v = c[s] * xr[d];
            for (uint t = 1; t < 4; ++t) v = fma(c[t * 4 + s], xr[t * 4096 + d], v);
        } else if (MODE == 2) {
            #pragma clang fp contract(off)
            v = (p[0] + p[1]) + (p[2] + p[3]);
        } else if (MODE == 3) {
            v = c[12 + s] * xr[3 * 4096 + d];
            for (int t = 2; t >= 0; --t) v = fma(c[t * 4 + s], xr[t * 4096 + d], v);
        } else if (MODE == 4) {
            v = fma(c[s], xr[d], c[4 + s] * xr[4096 + d]) + fma(c[8 + s], xr[8192 + d], c[12 + s] * xr[12288 + d]);
        } else {
            #pragma clang fp contract(off)
            v = ((p[3] + p[2]) + p[1]) + p[0];
        }
        y[size_t(row) * 16384 + i] = v;
        )metal");
    for (int rows : {1, 4, 67}) {
        const auto x = mx::astype(normal({rows, 4, 4096}, 5000 + rows), mx::float32);
        const auto comb = mx::abs(normal({rows, 4, 4}, 5100 + rows, 0.4f, mx::float32));
        const auto stock = mx::matmul(mx::swapaxes(comb, -1, -2), x);
        std::string line = "INFO A1 carried rows=" + std::to_string(rows);
        for (int mode = 0; mode < 6; ++mode) {
            auto out = kernel({x, comb}, {{rows, 4, 4096}}, {mx::float32}, {16384, rows, 1},
                              {256, 1, 1}, {{"MODE", mode}}, std::nullopt, false, {})[0];
            line += " mode" + std::to_string(mode) + "=" + std::to_string(mismatches(out, stock));
        }
        std::printf("%s\n", line.c_str());
    }
}

void hc(mx::Dtype fn_dtype) {
    Weights w;
    const std::string prefix = glm::layer_name(0) + ".hc_attn_";
    w.tensors.emplace(prefix + "fn", normal({24, 16384}, 11, 0.02f, fn_dtype));
    w.tensors.emplace(prefix + "scale", mx::astype(Array({0.6f, 0.8f, 1.1f}), fn_dtype));
    w.tensors.emplace(prefix + "base", normal({24}, 12, 0.5f, fn_dtype));
    const auto norm = mx::astype(mx::add(normal({4096}, 13, 0.1f, mx::float32), Array(1.f)), mx::bfloat16);
    mx::eval(w.tensors.at(prefix + "fn"), w.tensors.at(prefix + "base"), norm);
    const auto branch = [](const Array& h) {
        return mx::astype(mx::add(mx::multiply(mx::astype(h, mx::float32), Array(0.75f)), Array(0.01f)),
                          mx::bfloat16);
    };
    const std::string tag = fn_dtype == mx::float32 ? "fp32 fn" : "bf16 fn";
    const auto chain = [&](bool v2, const Array& x0, int sites) {
        const precision::Scope scope(routes(v2));
        vf::glm_schedule::Decode decode(32, 8);
        glm::Hidden state{x0};
        const int rows = x0.shape(0);
        for (int s = 0; s < sites; ++s) {
            if (glm::hc_decode_v2(w, prefix, state, norm, &decode)) {
                glm::hyper_decode(w, prefix, state, norm, &decode, branch);
            } else if (rows == 1) {
                state.x = glm::hyper(w, prefix, state.value(), norm, &decode, branch);
            } else {
                state.x = glm::batch_hyper(w, prefix, state.value(), norm, decode, branch);
            }
        }
        return state.value();
    };
    for (int rows : {1, 2, 3, 4}) {
        const auto x0 = normal({rows, 4, 4096}, 100 + rows);
        const auto stock = chain(false, x0, 6);
        const auto before = vf::glm_hc_decode::counts.sites;
        const auto fused = chain(true, x0, 6);
        mx::eval(stock, fused);
        check(vf::glm_hc_decode::status_slot().enabled,
              "A1 HC probe enabled (" + tag + ") " + vf::glm_hc_decode::status_slot().failure);
        check(vf::glm_hc_decode::counts.sites == before + 6, "A1 HC rows=" + std::to_string(rows) +
              " ran 6 fused sites (" + tag + ")");
        check(same(stock, fused), "A1 HC rows=" + std::to_string(rows) + " 6-site chain bitwise (" +
              tag + "), mismatches " + std::to_string(mismatches(stock, fused)));
    }
    std::printf("INFO A1 HC collapse_order=%d expand_mode=%d expand_fused=%d\n",
                vf::glm_hc_decode::status_slot().collapse_order,
                vf::glm_hc_decode::status_slot().expand_mode,
                vf::glm_hc_decode::status_slot().expand_fused);
    if (bench && fn_dtype == mx::float32) {
        for (int rows : {1, 2, 4}) {
            const auto x0 = normal({rows, 4, 4096}, 200 + rows);
            mx::eval(x0);
            report("A1 HC 90 sites", rows,
                   ab_ms([&] { return std::vector<Array>{chain(false, x0, 90)}; },
                         [&] { return std::vector<Array>{chain(true, x0, 90)}; }));
        }
        // Mix threadgroup width ablation (columns per threadgroup) for the fold kernel.
        for (int columns : {1, 2, 4}) {
            const auto x0 = normal({1, 4, 4096}, 300);
            const auto y = normal({1, 4096}, 301);
            const auto post = mx::astype(normal({1, 4}, 302, 0.5f, mx::float32), mx::float32);
            const auto comb = mx::abs(normal({1, 4, 4}, 303, 0.3f, mx::float32));
            mx::eval(x0, y, post, comb);
            const auto& fn = w.get(prefix + "fn");
            const auto t = time_ms([&] {
                std::vector<Array> out;
                vf::glm_hc_decode::Pending pending{y, x0, post, comb};
                for (int s = 0; s < 90; ++s) {
                    Array next = x0;
                    auto mixes = vf::glm_hc_decode::fold_mix(pending, fn, 1e-5f, 0, 0, columns, &next);
                    pending = {y, next, post, comb};
                    out.push_back(mixes);
                }
                return out;
            });
            std::printf("BENCH A1 fold_mix x90 columns=%d %.3f ms\n", columns, t);
            std::fflush(stdout);
        }
    }
}

// ---------------------------------------------------------------- A2 KDA
struct KdaFixture {
    Weights w;
    glm::Parameters params;
    std::string prefix = glm::layer_name(0) + ".self_attn.";
    explicit KdaFixture(int bits) {
        insert(w, prefix + "q_proj", 8192, 4096, bits, 21);
        insert(w, prefix + "k_proj", 8192, 4096, bits, 23);
        insert(w, prefix + "v_proj", 8192, 4096, bits, 25);
        insert(w, prefix + "f_a_proj", 128, 4096, bits, 27);
        insert(w, prefix + "g_a_proj", 128, 4096, bits, 29);
        insert(w, prefix + "b_proj", 64, 4096, bits, 31);
        insert(w, prefix + "f_b_proj", 8192, 128, 8, 33);
        insert(w, prefix + "g_b_proj", 8192, 128, 8, 35);
        insert(w, prefix + "o_proj", 4096, 8192, bits, 37);
        for (const auto* conv : {"q_conv1d", "k_conv1d", "v_conv1d"}) {
            auto weight = normal({8192, 1, 4}, 40 + conv[0], 0.5f);
            mx::eval(weight);
            w.tensors.emplace(prefix + conv + ".weight", weight);
        }
        w.tensors.emplace(prefix + "A_log", normal({64}, 50, 0.5f, mx::float32));
        w.tensors.emplace(prefix + "dt_bias", normal({8192}, 51, 0.5f, mx::float32));
        w.tensors.emplace(prefix + "o_norm.weight",
                          mx::astype(mx::add(normal({128}, 52, 0.1f, mx::float32), Array(1.f)), mx::bfloat16));
        for (const auto& [name, value] : w.tensors) {
            mx::eval(value);
        }
    }
};

void kda(int bits) {
    KdaFixture f(bits);
    const auto tag = " (Q" + std::to_string(bits) + " inputs)";
    const auto run = [&](bool v2, const Array& x, std::vector<std::vector<glm::Cache>>& lanes) {
        const precision::Scope scope(routes(v2));
        vf::glm_schedule::Decode decode(8 | 32 | 64, 8);
        const int rows = x.shape(0);
        if (rows == 1) {
            return glm::kda(f.w, f.params, 0, x, lanes[0][0], &decode);
        }
        std::vector<std::span<glm::Cache>> spans;
        for (auto& lane : lanes) {
            spans.emplace_back(lane);
        }
        return glm::batch_kda(f.w, f.params, 0, x, {spans.data(), spans.size()}, decode);
    };
    const auto fresh = [&](int rows, uint64_t seed) {
        std::vector<std::vector<glm::Cache>> lanes(rows, std::vector<glm::Cache>(1));
        for (int r = 0; r < rows; ++r) {
            lanes[r][0].conv = normal({3, 24576}, seed + 2 * r);
            lanes[r][0].recurrent = normal({64, 128, 128}, seed + 2 * r + 1, 0.05f, mx::float32);
            mx::eval(*lanes[r][0].conv, *lanes[r][0].recurrent);
        }
        return lanes;
    };
    for (int rows : {1, 2, 3, 4}) {
        auto stock_lanes = fresh(rows, 500 + 16 * rows);
        auto fused_lanes = stock_lanes;
        const auto before = vf::glm_kda_decode::counts.layers;
        bool ok = true;
        for (int step = 0; step < 3; ++step) {
            const auto x = normal({rows, 4096}, 600 + 8 * rows + step);
            auto a = run(false, x, stock_lanes);
            auto b = run(true, x, fused_lanes);
            mx::eval(a, b);
            ok = ok && same(a, b);
            for (int r = 0; r < rows; ++r) {
                ok = ok && same(*stock_lanes[r][0].conv, *fused_lanes[r][0].conv) &&
                    same(*stock_lanes[r][0].recurrent, *fused_lanes[r][0].recurrent);
            }
        }
        const auto& on = vf::glm_kda_decode::status_slot();
        check(on.enabled, "A2 KDA probe enabled" + tag + on.failure);
        check(vf::glm_kda_decode::counts.layers == before + 3,
              "A2 KDA rows=" + std::to_string(rows) + " ran the fused kernels" + tag);
        check(ok, "A2 KDA rows=" + std::to_string(rows) +
              " 3 steps bitwise (o_proj output, conv tail, FP32 state)" + tag);
    }
    std::printf("INFO A2 KDA fb_mode=%d\n", vf::glm_kda_decode::status_slot().fb_mode);
    if (bench && bits == 8) {
        for (int rows : {1, 2, 4}) {
            auto lanes = fresh(rows, 700);
            const auto x = normal({rows, 4096}, 701);
            mx::eval(x);
            const auto chain = [&](bool v2) {
                auto copy = lanes;
                std::vector<Array> out;
                Array h = x;
                for (int layer = 0; layer < 34; ++layer) {
                    h = run(v2, h, copy);
                }
                out.push_back(h);
                for (auto& lane : copy) {
                    out.push_back(*lane[0].recurrent);
                }
                return out;
            };
            report("A2 KDA 34 layers", rows,
                   ab_ms([&] { return chain(false); }, [&] { return chain(true); }, 5, 5));
        }
    }
}

// ---------------------------------------------------------------- A3 routed experts
void moe() {
    namespace moe = vf::glm_decode_moe;
    constexpr int experts = 16; // enough for the routes below; the kernels index by id
    const auto proj = [](std::vector<Array> p) { return moe::Projection{p[0], p[1], p[2]}; };
    const moe::Plan plan{
        proj(packed({experts, 2048}, 4096, 4, 61)), proj(packed({experts, 2048}, 4096, 4, 63)),
        proj(packed({experts, 4096}, 2048, 4, 65)), proj(packed({2048}, 4096, 8, 67)),
        proj(packed({2048}, 4096, 8, 69)), proj(packed({4096}, 2048, 8, 71)),
    };
    Weights w;
    const std::string name = glm::layer_name(3) + ".mlp";
    // Rows 0..3 of the router repeat so their scores tie; the correction keeps
    // every route on the 16 synthetic experts.
    auto gate = normal({288, 4096}, 72, 0.02f);
    gate = mx::concatenate({mx::broadcast_to(mx::slice(gate, {0, 0}, {1, 4096}), {4, 4096}),
                            mx::slice(gate, {4, 0}, {288, 4096})}, 0);
    auto bias = mx::astype(mx::concatenate({mx::full({experts}, 4.f), mx::zeros({288 - experts})}, 0),
                           mx::bfloat16);
    mx::eval(gate, bias);
    w.tensors.emplace(name + ".gate.weight", gate);
    w.tensors.emplace(name + ".gate.e_score_correction_bias", bias);
    for (const auto& [suffix, p] : std::vector<std::pair<std::string, const moe::Projection*>>{
             {"gate_proj", &plan.shared_gate}, {"up_proj", &plan.shared_up},
             {"down_proj", &plan.shared_down}}) {
        const auto base = name + ".shared_experts." + suffix;
        w.tensors.emplace(base + ".weight", p->packed);
        w.tensors.emplace(base + ".scales", p->scales);
        w.tensors.emplace(base + ".biases", p->biases);
        w.overrides.emplace(base, vf::Quant{64, 8});
    }
    const auto score = [&](const Array& x) {
        auto s = vf::glm_router::score(x, gate, bias, false);
        return std::pair{s[0], s[1]};
    };
    const auto select = [&](const Array& s, const Array& b) {
        auto r = vf::glm_router::select(s, b);
        return std::pair{r.ids, r.weights};
    };
    const auto& on = moe::v2_status(plan, score, select);
    check(on.gate_rows4_exact, "A3 MoE gate/up 4 rows per simdgroup probe");
    check(on.down_rows4_exact, "A3 MoE down 4 rows per simdgroup probe");
    check(on.select_exact, "A3 MoE in-kernel route selection probe " + on.failure);
    std::printf("INFO A3 MoE active gate_rows=%d down_rows=%d select=%d\n", on.gate_rows,
                on.down_rows, on.select);
    for (int lanes : {1, 2, 4}) {
        const auto x = normal({lanes, 4096}, 800 + lanes);
        auto [sig, biased] = score(x);
        auto [ids, weights] = select(sig, biased);
        for (bool shared : {false, true}) {
            const auto ref = moe::combine_rows(plan, moe::activate_rows(plan, x, &ids, shared, 2).out,
                                               ids, weights, shared, 2);
            auto fused = moe::activate_rows(plan, x, nullptr, shared, 4, &sig, &biased);
            const auto out = moe::combine_rows(plan, fused.out, *fused.ids, *fused.weights, shared, 4);
            const auto tag = " lanes=" + std::to_string(lanes) + (shared ? " +shared" : "");
            check(same(*fused.ids, ids) && same(*fused.weights, weights),
                  "A3 MoE in-kernel ids and weights bitwise" + tag);
            check(same(out, ref), "A3 MoE routed output bitwise" + tag);
        }
        // Ties: identical router rows 0..3 must keep the lower expert first.
        const auto ids_host = mx::astype(ids, mx::int32);
        mx::eval(ids_host);
        bool ordered = true;
        for (int r = 0; r < lanes; ++r) {
            int last = -1;
            for (int k = 0; k < 8; ++k) {
                const int e = ids_host.data<int>()[r * 8 + k];
                if (e < 4) {
                    ordered = ordered && e > last;
                    last = e;
                }
            }
        }
        check(ordered, "A3 router tie order keeps lower expert ids first lanes=" + std::to_string(lanes));
    }
    {
        // Width-four shared-expert co-launch against the separate row-exact shared expert.
        const auto x = normal({4, 4096}, 900);
        auto [sig, biased] = score(x);
        auto [ids, weights] = select(sig, biased);
        const auto colaunch = moe::combine(plan, moe::activate(plan, x, ids, true), ids, weights, true);
        const auto routed = moe::combine(plan, moe::activate(plan, x, ids, false), ids, weights, false);
        const auto separate = routed + glm::batch_shared_expert(w, name, x);
        check(same(colaunch, separate), "A3 width-4 shared-expert co-launch bitwise vs separate");
        check(!vf::glm_decode_profile::allows(vf::glm_decode_profile::shared_moe_widths(), 4),
              "A3 shared co-launch stays off at width 4 by default (opt-in via env)");
    }
    if (bench) {
        for (int lanes : {1, 2, 4}) {
            const auto x = normal({lanes, 4096}, 950 + lanes);
            mx::eval(x);
            const auto chain = [&](bool v2) {
                Array h = x;
                for (int layer = 0; layer < 42; ++layer) {
                    auto [sig, biased] = score(h);
                    if (v2) {
                        auto a = moe::activate_rows(plan, h, nullptr, true, on.gate_rows, &sig, &biased);
                        h = moe::combine_rows(plan, a.out, *a.ids, *a.weights, true, on.down_rows);
                    } else {
                        auto [ids, weights] = select(sig, biased);
                        h = moe::combine_rows(plan, moe::activate_rows(plan, h, &ids, true, 2).out,
                                              ids, weights, true, 2);
                    }
                }
                return std::vector<Array>{h};
            };
            report("A3 MoE 42 layers (probe pick)", lanes,
                   ab_ms([&] { return chain(false); }, [&] { return chain(true); }));
            const auto variant = [&](int gate_rows, int down_rows, bool in_kernel) {
                Array h = x;
                for (int layer = 0; layer < 42; ++layer) {
                    auto [sig, biased] = score(h);
                    if (in_kernel) {
                        auto a = moe::activate_rows(plan, h, nullptr, true, gate_rows, &sig, &biased);
                        h = moe::combine_rows(plan, a.out, *a.ids, *a.weights, true, down_rows);
                    } else {
                        auto [ids, weights] = select(sig, biased);
                        h = moe::combine_rows(plan, moe::activate_rows(plan, h, &ids, true, gate_rows).out,
                                              ids, weights, true, down_rows);
                    }
                }
                return std::vector<Array>{h};
            };
            const auto base = [&] { return variant(2, 2, false); };
            report("A3 MoE gate rows 4", lanes, ab_ms(base, [&] { return variant(4, 2, false); }));
            report("A3 MoE down rows 4", lanes, ab_ms(base, [&] { return variant(2, 4, false); }));
            report("A3 MoE in-kernel routes", lanes, ab_ms(base, [&] { return variant(2, 2, true); }));
        }
    }
}

// ---------------------------------------------------------------- A4 batch MLA
void mla() {
    using namespace glm;
    Weights w;
    w.defaults = {64, 4};
    const auto prefix = layer_name(3) + ".self_attn.";
    constexpr int q_rank = 2048;
    insert(w, prefix + "q_a_proj", q_rank, hidden, 8, 1001);
    insert(w, prefix + "q_b_proj", heads * q_dim, q_rank, 8, 1003);
    insert(w, prefix + "kv_a_proj_with_mqa", rank, hidden, 8, 1005);
    insert(w, prefix + "kv_b_proj", heads * 2 * q_dim, rank, 8, 1007);
    insert(w, prefix + "o_proj", hidden, heads * q_dim, 8, 1009);
    insert(w, prefix + "indexer.wk", index_dim, hidden, 8, 1011);
    insert(w, prefix + "indexer.wq_b", index_heads * index_dim, q_rank, 8, 1013);
    insert(w, prefix + "indexer.weights_proj", index_heads, hidden, 8, 1015);
    w.tensors.emplace(prefix + "q_a_layernorm.weight", normal({q_rank}, 1020, 0.1f));
    w.tensors.emplace(prefix + "kv_a_layernorm.weight", normal({rank}, 1021, 0.1f));
    w.tensors.emplace(prefix + "indexer.k_norm.weight", normal({index_dim}, 1022, 0.1f));
    w.tensors.emplace(prefix + "indexer.k_norm.bias", normal({index_dim}, 1023, 0.1f));
    w.tensors.emplace(prefix + "indexer.index_kpool_compress_gate", normal({index_dim, hidden}, 1024, 0.02f));
    w.tensors.emplace(prefix + "indexer.index_kpool_compress_ape", normal({pool_width, index_dim}, 1025, 0.1f));
    for (const auto& [name, value] : w.tensors) {
        mx::eval(value);
    }
    for (int width : {2, 4}) {
        Parameters batch_params, lane_params;
        std::vector<std::vector<Cache>> batch_caches(width, std::vector<Cache>(4));
        std::vector<std::vector<Cache>> lane_caches(width, std::vector<Cache>(4));
        bool ok = true;
        const auto before = mla_hoisted_layers[width];
        for (int step = 0; step < 6; ++step) {
            const auto x = normal({width, hidden}, 1100 + 16 * width + step);
            vf::glm_schedule::Decode decode(1 | 8 | 32 | 64, 8);
            std::vector<std::span<Cache>> spans;
            for (auto& lane : batch_caches) {
                spans.emplace_back(lane);
            }
            const auto batched = batch_mla(w, batch_params, 3, x, {spans.data(), spans.size()}, decode);
            std::vector<Array> rows;
            for (int r = 0; r < width; ++r) {
                rows.push_back(glm::mla(w, lane_params, 3, row_slice(x, r, r + 1), lane_caches[r][3],
                                        true, 1, false, true));
            }
            const auto lanes = mx::concatenate(rows, 0);
            mx::eval(batched, lanes);
            ok = ok && same(batched, lanes);
        }
        check(mla_hoisted_layers[width] == before + 6, "A4 MLA width=" + std::to_string(width) +
              " ran the hoisted lane-independent projections");
        check(ok, "A4 MLA width=" + std::to_string(width) +
              " hoisted batch bitwise vs singleton lanes over 6 steps");
    }
    {
        // C_GLM_NATIVE_KVB: off by default; on, the packed checkpoint weights replace
        // the BF16 absorb copies (close to them, not bitwise).
        check(!precision::current().glm_native_kvb(), "A4 native kv_b_proj is off by default");
        const auto run = [&](bool native) {
            precision::Context context;
            context.plan = native ? precision::c_glm_native_kvb : precision::exact;
            const precision::Scope scope(context);
            Parameters params;
            Cache cache(4);
            const auto x = normal({1, hidden}, 1200);
            return glm::mla(w, params, 3, x, cache, true, 1, false, true);
        };
        const auto before = native_kvb_calls;
        const auto exact = run(false);
        const auto packed_out = run(true);
        mx::eval(exact, packed_out);
        const float diff = mx::max(mx::abs(mx::astype(exact, mx::float32) - mx::astype(packed_out, mx::float32)))
                               .item<float>();
        const float scale = mx::max(mx::abs(mx::astype(exact, mx::float32))).item<float>();
        check(native_kvb_calls == before + 1, "A4 native kv_b_proj ran under C_GLM_NATIVE_KVB");
        check(std::isfinite(diff) && diff <= 0.05f * std::max(scale, 1e-3f),
              "A4 native kv_b_proj within 5% of the dequantized absorb (max |diff| " +
              std::to_string(diff) + ", max |out| " + std::to_string(scale) + ")");
    }
}

} // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        bench = bench || std::string_view(argv[i]) == "--bench";
    }
    try {
        mx::set_default_device(mx::Device::gpu);
        // GLM keeps FP32 matrix products (text.cpp glm_tf32_scope) under the exact plan.
        const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
        hc_carried_diagnostic();
        hc(mx::float32);
        // The probe is per process; the BF16 fn chain reuses the FP32 probe's variants.
        hc(mx::bfloat16);
        kda(8);
        // The probe is per process: the Q4 fixture checks the same kernels with
        // four-bit input projections (f_b / g_b stay Q8).
        kda(4);
        moe();
        mla();
    } catch (const std::exception& error) {
        std::printf("FAIL exception: %s\n", error.what());
        return 2;
    }
    std::printf("%s: %d failure(s)\n", failures ? "FAILED" : "OK", failures);
    return failures ? 1 : 0;
}
