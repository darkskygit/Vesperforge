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
#include "glm_batch_mtp.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <set>
#include <string>
#include <string_view>
#include <sys/sysctl.h>
#include <unordered_set>
#include <vector>

namespace {
namespace mx = mlx::core;
namespace glm = vf::glm53;
namespace precision = vf::precision;
using vf::Array;
using vf::Weights;

int failures = 0;
bool bench = false;
bool bench_sparse_mla_only = false;
bool bench_w3_only = false;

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
std::vector<Array> packed(mx::Shape out, int k, int bits, uint64_t seed, int group = 64) {
    auto wshape = out;
    wshape.push_back(k * bits / 32);
    auto gshape = out;
    gshape.push_back(k / group);
    auto words = mx::random::bits(wshape, 4, mx::random::key(seed));
    auto scales = mx::astype(mx::random::uniform(Array(0.5f / (1 << bits)), Array(2.f / (1 << bits)),
                                                 gshape, mx::float32, mx::random::key(seed + 1)),
                             mx::bfloat16);
    auto biases = mx::astype(mx::astype(scales, mx::float32) * (-0.5f * ((1 << bits) - 1)),
                             mx::bfloat16);
    mx::eval(words, scales, biases);
    return {words, scales, biases};
}

bool memcmp_equal(const Array& a, const Array& b) {
    if (a.shape() != b.shape() || a.dtype() != b.dtype()) {
        return false;
    }
    auto ac = mx::contiguous(a, false);
    auto bc = mx::contiguous(b, false);
    mx::eval(ac, bc);
    mx::synchronize();
    return std::memcmp(ac.data<uint8_t>(), bc.data<uint8_t>(), ac.nbytes()) == 0;
}

bool same_or_both_nan(const Array& a, const Array& b) {
    if (a.shape() != b.shape() || a.dtype() != b.dtype()) {
        return false;
    }
    auto ac = mx::contiguous(a, false);
    auto bc = mx::contiguous(b, false);
    mx::eval(ac, bc);
    mx::synchronize();
    const auto* pa = ac.data<uint16_t>();
    const auto* pb = bc.data<uint16_t>();
    const size_t n = ac.size();
    for (size_t i = 0; i < n; ++i) {
        if (pa[i] == pb[i]) {
            continue;
        }
        const bool na = (pa[i] & 0x7fffu) > 0x7f80u;
        const bool nb = (pb[i] & 0x7fffu) > 0x7f80u;
        if (!(na && nb)) {
            return false;
        }
    }
    return true;
}

void insert(Weights& w, const std::string& name, int n, int k, int bits, uint64_t seed,
            int group = 64) {
    auto p = packed({n}, k, bits, seed, group);
    w.tensors.insert_or_assign(name + ".weight", p[0]);
    w.tensors.insert_or_assign(name + ".scales", p[1]);
    w.tensors.insert_or_assign(name + ".biases", p[2]);
    w.overrides.insert_or_assign(name, vf::Quant{group, bits});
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
    explicit KdaFixture(int bits, int group = 64, int gate_bits = 8) {
        insert(w, prefix + "q_proj", 8192, 4096, bits, 21, group);
        insert(w, prefix + "k_proj", 8192, 4096, bits, 23, group);
        insert(w, prefix + "v_proj", 8192, 4096, bits, 25, group);
        insert(w, prefix + "f_a_proj", 128, 4096, bits, 27, group);
        insert(w, prefix + "g_a_proj", 128, 4096, bits, 29, group);
        insert(w, prefix + "b_proj", 64, 4096, bits, 31, group);
        insert(w, prefix + "f_b_proj", 8192, 128, gate_bits, 33, group);
        insert(w, prefix + "g_b_proj", 8192, 128, gate_bits, 35, group);
        insert(w, prefix + "o_proj", 4096, 8192, bits, 37, group);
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

void kda(int bits, int group = 64, int gate_bits = 8) {
    KdaFixture f(bits, group, gate_bits);
    const auto tag = " (Q" + std::to_string(bits) + "g" + std::to_string(group) +
        " gateQ" + std::to_string(gate_bits) + ")";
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
    const int fb_mode = vf::glm_kda_decode::status_slot().fb_mode;
    const bool mode_ok = (gate_bits == 5 || gate_bits == 6)
        ? (fb_mode == 1) : (fb_mode == 0 || fb_mode == 1);
    check(mode_ok, "A2 KDA fb_mode matches expected" + tag);
    std::printf("INFO A2 KDA fb_mode=%d%s\n", fb_mode, tag.c_str());
    if (bench && bits == 8 && group == 64) {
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

void kda_guard_and_edge_cases() {
    // Supported 5-bit and g128 edge cases: extreme row isolation, qNaN pool reuse, and strided lazy slice.
    KdaFixture f(5, 128, 5);
    const auto run_kda = [&](bool v2, const Array& x, std::vector<std::vector<glm::Cache>>& lanes) {
        const precision::Scope scope(routes(v2));
        vf::glm_schedule::Decode decode(8 | 32 | 64, 8);
        std::vector<std::span<glm::Cache>> spans;
        for (auto& lane : lanes) spans.emplace_back(lane);
        return x.shape(0) == 1
            ? glm::kda(f.w, f.params, 0, x, lanes[0][0], &decode)
            : glm::batch_kda(f.w, f.params, 0, x, {spans.data(), spans.size()}, decode);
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

    // Single-row extreme values (0x7f7f, 0x8000, 0x0001) isolated beside a finite neighbor row.
    {
        std::vector<uint16_t> raw(2 * 4096, 0x3c00u);
        for (int c = 0; c < 4096; ++c) {
            raw[c] = (c == 0) ? 0x7f7fu : (c == 1) ? 0x0001u : 0x8000u;
        }
        Array x_ext = mx::view(Array(raw.data(), {2, 4096}, mx::uint16), mx::bfloat16);
        mx::eval(x_ext);
        mx::synchronize();
        const auto* xp = x_ext.data<uint16_t>();
        check(xp[0] == 0x7f7fu && xp[1] == 0x0001u && xp[2] == 0x8000u,
              "A2 KDA Q5g128 extreme input preserves 0x7f7f 0x0001 0x8000");
        auto s_lanes = fresh(2, 7100);
        auto f_lanes = s_lanes;
        const auto before = vf::glm_kda_decode::counts.layers;
        auto ref = run_kda(false, x_ext, s_lanes);
        auto got = run_kda(true, x_ext, f_lanes);
        mx::eval(ref, got);
        auto row1 = mx::astype(mx::slice(got, {1, 0}, {2, 4096}), mx::float32);
        mx::eval(row1);
        const bool neighbor_finite = mx::all(mx::isfinite(row1)).item<bool>();
        check(vf::glm_kda_decode::counts.layers == before + 1 && neighbor_finite &&
                  memcmp_equal(got, ref),
              "A2 KDA Q5g128 extreme row isolated and memcmp 0 ULP");
    }

    // Physical qNaN allocator pool reuse without clearing cache after release.
    {
        mx::synchronize();
        mx::clear_cache();
        std::unordered_set<uintptr_t> poisoned;
        {
            std::vector<Array> junk;
            for (int i = 0; i < 8; ++i) {
                Array qnan = mx::view(mx::full({1, 24576}, uint16_t(0x7fc0), mx::uint16), mx::bfloat16);
                mx::eval(qnan);
                poisoned.insert(reinterpret_cast<uintptr_t>(qnan.data<void>()));
                junk.push_back(std::move(qnan));
            }
            mx::synchronize();
        }
        auto x1 = normal({1, 4096}, 7201);
        mx::eval(x1);
        const auto p = f.prefix;
        std::array<vf::glm_kda_decode::Projection, 6> in_proj{
            vf::glm_kda_decode::Projection{f.w.get(p + "q_proj.weight"), f.w.get(p + "q_proj.scales"), f.w.get(p + "q_proj.biases"), f.w.quant(p + "q_proj")},
            vf::glm_kda_decode::Projection{f.w.get(p + "k_proj.weight"), f.w.get(p + "k_proj.scales"), f.w.get(p + "k_proj.biases"), f.w.quant(p + "k_proj")},
            vf::glm_kda_decode::Projection{f.w.get(p + "v_proj.weight"), f.w.get(p + "v_proj.scales"), f.w.get(p + "v_proj.biases"), f.w.quant(p + "v_proj")},
            vf::glm_kda_decode::Projection{f.w.get(p + "f_a_proj.weight"), f.w.get(p + "f_a_proj.scales"), f.w.get(p + "f_a_proj.biases"), f.w.quant(p + "f_a_proj")},
            vf::glm_kda_decode::Projection{f.w.get(p + "g_a_proj.weight"), f.w.get(p + "g_a_proj.scales"), f.w.get(p + "g_a_proj.biases"), f.w.quant(p + "g_a_proj")},
            vf::glm_kda_decode::Projection{f.w.get(p + "b_proj.weight"), f.w.get(p + "b_proj.scales"), f.w.get(p + "b_proj.biases"), f.w.quant(p + "b_proj")},
        };
        auto out = vf::glm_kda_decode::project(x1, in_proj);
        mx::eval(out.combined, out.fa, out.ga, out.beta);
        mx::synchronize();
        const bool reused = poisoned.contains(reinterpret_cast<uintptr_t>(out.combined.data<void>()));
        auto ref_q = mx::quantized_matmul(x1, in_proj[0].weight, in_proj[0].scales, in_proj[0].biases, true, 128, 5);
        auto ref_k = mx::quantized_matmul(x1, in_proj[1].weight, in_proj[1].scales, in_proj[1].biases, true, 128, 5);
        auto ref_v = mx::quantized_matmul(x1, in_proj[2].weight, in_proj[2].scales, in_proj[2].biases, true, 128, 5);
        check(reused && memcmp_equal(out.combined, mx::concatenate({ref_q, ref_k, ref_v}, -1)),
              "A2 KDA Q5g128 project reuses physical qNaN pool and matches 0 ULP");
    }

    // Column-strided lazy slice (stride {1, 2}) with independent unevaluated reference copy.
    {
        auto base = normal({2, 8192}, 7301);
        mx::eval(base);
        Array lazy_fused = mx::slice(base, {0, 0}, {2, 8192}, {1, 2});
        Array lazy_ref = mx::slice(base, {0, 0}, {2, 8192}, {1, 2});
        check(!lazy_fused.is_available() && !lazy_ref.is_available(),
              "A2 KDA Q5g128 column-strided slice starts unevaluated");
        auto s_lanes = fresh(2, 7310);
        auto f_lanes = s_lanes;
        const auto before = vf::glm_kda_decode::counts.layers;
        auto got = run_kda(true, lazy_fused, f_lanes);
        auto ref = run_kda(false, lazy_ref, s_lanes);
        mx::eval(got, ref, lazy_fused);
        check(lazy_fused.strides()[1] == 2 && vf::glm_kda_decode::counts.layers == before + 1 &&
                  memcmp_equal(got, ref),
              "A2 KDA Q5g128 column-strided lazy slice memcmp 0 ULP");
    }

    // Direct step_pairs two-token path on Q5g128 against sequential single-token reference.
    {
        const auto p = f.prefix;
        const std::array<vf::glm_kda_decode::Projection, 6> in_proj{
            vf::glm_kda_decode::Projection{f.w.get(p + "q_proj.weight"), f.w.get(p + "q_proj.scales"), f.w.get(p + "q_proj.biases"), f.w.quant(p + "q_proj")},
            vf::glm_kda_decode::Projection{f.w.get(p + "k_proj.weight"), f.w.get(p + "k_proj.scales"), f.w.get(p + "k_proj.biases"), f.w.quant(p + "k_proj")},
            vf::glm_kda_decode::Projection{f.w.get(p + "v_proj.weight"), f.w.get(p + "v_proj.scales"), f.w.get(p + "v_proj.biases"), f.w.quant(p + "v_proj")},
            vf::glm_kda_decode::Projection{f.w.get(p + "f_a_proj.weight"), f.w.get(p + "f_a_proj.scales"), f.w.get(p + "f_a_proj.biases"), f.w.quant(p + "f_a_proj")},
            vf::glm_kda_decode::Projection{f.w.get(p + "g_a_proj.weight"), f.w.get(p + "g_a_proj.scales"), f.w.get(p + "g_a_proj.biases"), f.w.quant(p + "g_a_proj")},
            vf::glm_kda_decode::Projection{f.w.get(p + "b_proj.weight"), f.w.get(p + "b_proj.scales"), f.w.get(p + "b_proj.biases"), f.w.quant(p + "b_proj")},
        };
        auto conv_w = mx::squeeze(mx::concatenate(
            {f.w.get(p + "q_conv1d.weight"), f.w.get(p + "k_conv1d.weight"), f.w.get(p + "v_conv1d.weight")}, 0), 1);
        mx::eval(conv_w);
        const vf::glm_kda_decode::Layer layer{
            conv_w, f.w.get(p + "A_log"), f.w.get(p + "dt_bias"), f.w.get(p + "o_norm.weight"),
            vf::glm_kda_decode::Projection{f.w.get(p + "f_b_proj.weight"), f.w.get(p + "f_b_proj.scales"), f.w.get(p + "f_b_proj.biases"), f.w.quant(p + "f_b_proj")},
            vf::glm_kda_decode::Projection{f.w.get(p + "g_b_proj.weight"), f.w.get(p + "g_b_proj.scales"), f.w.get(p + "g_b_proj.biases"), f.w.quant(p + "g_b_proj")},
        };
        const auto constants = vf::glm_kda_decode::pair_constants(layer);
        auto x4 = normal({4, 4096}, 7351);
        mx::eval(x4);
        const auto proj_in = vf::glm_kda_decode::project(x4, in_proj);
        auto init_lanes = fresh(2, 7360);
        const std::array<vf::glm_kda_decode::Lane, 2> pair_lanes{
            vf::glm_kda_decode::Lane{*init_lanes[0][0].conv, *init_lanes[0][0].recurrent},
            vf::glm_kda_decode::Lane{*init_lanes[1][0].conv, *init_lanes[1][0].recurrent},
        };
        const auto layers_before = vf::glm_kda_decode::counts.layers;
        const auto pairs_before = vf::glm_kda_decode::counts.temporal_pairs;
        const auto pair_out = vf::glm_kda_decode::step_pairs(proj_in, pair_lanes, layer, constants, 1);
        const bool pair_hit = vf::glm_kda_decode::counts.layers == layers_before + 1 &&
            vf::glm_kda_decode::counts.temporal_pairs == pairs_before + 2;
        bool pair_ok = pair_hit;
        for (int lane = 0; lane < 2; ++lane) {
            const auto slice2 = [lane](const Array& a) {
                return mx::slice(a, {2 * lane, 0}, {2 * lane + 2, a.shape(1)});
            };
            const auto expected = vf::glm_kda_decode::step_sequential(
                {slice2(proj_in.combined), slice2(proj_in.fa), slice2(proj_in.ga), slice2(proj_in.beta)},
                pair_lanes[lane], layer, 1);
            const auto* record = vf::glm_kda_decode::deferred_record(pair_out.second[lane].state);
            pair_ok = pair_ok && record != nullptr &&
                memcmp_equal(slice2(pair_out.mixed), expected.mixed) &&
                memcmp_equal(pair_out.first[lane].conv, expected.conv[0]) &&
                memcmp_equal(pair_out.second[lane].conv, expected.conv[1]) &&
                memcmp_equal(pair_out.first[lane].state, expected.state[0]) &&
                memcmp_equal(vf::glm_kda_decode::second_state(*record), expected.state[1]);
        }
        check(pair_ok, "A2 KDA Q5g128 step_pairs hits fused path and matches sequential reference 0 ULP");
    }

    // Unsupported quant configs (bits=3, shape-valid Q4g256) and CPU fallback record zero fused hits.
    {
        KdaFixture bad_bits(3, 64, 3);
        const auto p = bad_bits.prefix;
        std::array<vf::glm_kda_decode::Projection, 6> bad_in{
            vf::glm_kda_decode::Projection{bad_bits.w.get(p + "q_proj.weight"), bad_bits.w.get(p + "q_proj.scales"), bad_bits.w.get(p + "q_proj.biases"), bad_bits.w.quant(p + "q_proj")},
            vf::glm_kda_decode::Projection{bad_bits.w.get(p + "k_proj.weight"), bad_bits.w.get(p + "k_proj.scales"), bad_bits.w.get(p + "k_proj.biases"), bad_bits.w.quant(p + "k_proj")},
            vf::glm_kda_decode::Projection{bad_bits.w.get(p + "v_proj.weight"), bad_bits.w.get(p + "v_proj.scales"), bad_bits.w.get(p + "v_proj.biases"), bad_bits.w.quant(p + "v_proj")},
            vf::glm_kda_decode::Projection{bad_bits.w.get(p + "f_a_proj.weight"), bad_bits.w.get(p + "f_a_proj.scales"), bad_bits.w.get(p + "f_a_proj.biases"), bad_bits.w.quant(p + "f_a_proj")},
            vf::glm_kda_decode::Projection{bad_bits.w.get(p + "g_a_proj.weight"), bad_bits.w.get(p + "g_a_proj.scales"), bad_bits.w.get(p + "g_a_proj.biases"), bad_bits.w.quant(p + "g_a_proj")},
            vf::glm_kda_decode::Projection{bad_bits.w.get(p + "b_proj.weight"), bad_bits.w.get(p + "b_proj.scales"), bad_bits.w.get(p + "b_proj.biases"), bad_bits.w.quant(p + "b_proj")},
        };
        auto q4g256 = packed({8192}, 4096, 4, 7405, 256);
        vf::glm_kda_decode::Projection bad_g{q4g256[0], q4g256[1], q4g256[2], vf::Quant{256, 4}};
        check(q4g256[0].shape() == mx::Shape{8192, 512} && q4g256[1].shape() == mx::Shape{8192, 16} &&
                  !vf::glm_kda_decode::inputs_supported(bad_in) &&
                  !vf::glm_kda_decode::projection_supported(bad_g, 8192, 4096),
              "A2 KDA rejects unsupported bits=3 and shape-valid Q4g256");

        auto x1 = normal({1, 4096}, 7401);
        mx::eval(x1);
        auto lanes_bad = fresh(1, 7410);
        const auto before_bad = vf::glm_kda_decode::counts.layers;
        {
            const precision::Scope scope(routes(true));
            vf::glm_schedule::Decode decode(8 | 32 | 64, 8);
            auto y = glm::kda(bad_bits.w, bad_bits.params, 0, x1, lanes_bad[0][0], &decode);
            mx::eval(y);
        }
        check(vf::glm_kda_decode::counts.layers == before_bad,
              "A2 KDA unsupported bits=3 falls back with zero fused hits");

        auto lanes_off = fresh(1, 7420);
        const auto before_off = vf::glm_kda_decode::counts.layers;
        {
            auto y = run_kda(false, x1, lanes_off);
            mx::eval(y);
        }
        check(vf::glm_kda_decode::counts.layers == before_off,
              "A2 KDA disabled switch falls back with zero fused hits");

        // CPU device rejects valid Q5g128 fused route with empty optional and zero hits.
        auto lanes_cpu = fresh(1, 7430);
        const auto before_cpu = vf::glm_kda_decode::counts.layers;
        std::optional<Array> cpu_out;
        {
            struct RestoreGpu {
                ~RestoreGpu() { mx::set_default_device(mx::Device::gpu); }
            } restore_gpu;
            mx::set_default_device(mx::Device::cpu);
            const precision::Scope scope(routes(true));
            vf::glm_schedule::Decode decode(8 | 32 | 64, 8);
            glm::Cache* cache_ptr = &lanes_cpu[0][0];
            cpu_out = glm::kda_decode_v2(f.w, f.params, 0, f.prefix, x1, {&cache_ptr, 1}, &decode);
        }
        check(!cpu_out.has_value() && vf::glm_kda_decode::counts.layers == before_cpu,
              "A2 KDA Q5g128 CPU device returns nullopt with zero fused hits");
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
    check(on.down_rows4_exact, "A3 MoE down 4 rows per simdgroup probe");
    check(on.select_exact, "A3 MoE in-kernel route selection probe " + on.failure);
    std::printf("INFO A3 MoE active down_rows=%d select=%d\n", on.down_rows, on.select);
    // Verify width-3 fused router is enabled by default and matches stock 0-ULP.
    {
        const auto x3 = normal({3, 4096}, 803);
        const auto before3 = vf::glm_router::counters[3][vf::glm_router::calls];
        check(vf::glm_router::enabled(3), "A3 router enabled at width 3 by default");
        auto cand = vf::glm_router::candidate(x3, gate, bias, 3);
        check(cand.has_value() &&
                  vf::glm_router::counters[3][vf::glm_router::calls] == before3 + 1,
              "A3 router candidate hits fused path at width 3");
        if (cand) {
            for (int r = 0; r < 3; ++r) {
                auto ref = vf::glm_router::stock(mx::slice(x3, {r, 0}, {r + 1, 4096}), gate, bias).selected;
                check(same(mx::slice(cand->ids, {r, 0}, {r + 1, 8}), ref.ids) &&
                          same(mx::slice(cand->weights, {r, 0}, {r + 1, 8}), ref.weights),
                      "A3 router width 3 bitwise vs stock row=" + std::to_string(r));
            }
        }
    }
    for (int lanes : {1, 2, 3, 4}) {
        const auto x = normal({lanes, 4096}, 800 + lanes);
        auto [sig, biased] = score(x);
        auto [ids, weights] = select(sig, biased);
        for (bool shared : {false, true}) {
            const auto ref = moe::combine_rows(plan, moe::activate_rows(plan, x, &ids, shared).out,
                                               ids, weights, shared, 2);
            auto fused = moe::activate_rows(plan, x, nullptr, shared, &sig, &biased);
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
                        auto a = moe::activate_rows(plan, h, nullptr, true, &sig, &biased);
                        h = moe::combine_rows(plan, a.out, *a.ids, *a.weights, true, on.down_rows);
                    } else {
                        auto [ids, weights] = select(sig, biased);
                        h = moe::combine_rows(plan, moe::activate_rows(plan, h, &ids, true).out,
                                              ids, weights, true, 2);
                    }
                }
                return std::vector<Array>{h};
            };
            report("A3 MoE 42 layers (probe pick)", lanes,
                   ab_ms([&] { return chain(false); }, [&] { return chain(true); }));
            const auto variant = [&](int down_rows, bool in_kernel) {
                Array h = x;
                for (int layer = 0; layer < 42; ++layer) {
                    auto [sig, biased] = score(h);
                    if (in_kernel) {
                        auto a = moe::activate_rows(plan, h, nullptr, true, &sig, &biased);
                        h = moe::combine_rows(plan, a.out, *a.ids, *a.weights, true, down_rows);
                    } else {
                        auto [ids, weights] = select(sig, biased);
                        h = moe::combine_rows(plan, moe::activate_rows(plan, h, &ids, true).out,
                                              ids, weights, true, down_rows);
                    }
                }
                return std::vector<Array>{h};
            };
            const auto base = [&] { return variant(2, false); };
            report("A3 MoE down rows 4", lanes, ab_ms(base, [&] { return variant(4, false); }));
            report("A3 MoE in-kernel routes", lanes, ab_ms(base, [&] { return variant(2, true); }));
        }
    }
}

// Quant matrix, isolated extremes, lazy slice, and qNaN pool reuse
void union_moe() {
    namespace moe = vf::glm_decode_moe;
    namespace ds = vf::dsv41::moe_fused;
    constexpr const char* toggle = "VESPERFORGE_GLM_UNION_MOE";
    struct RestoreEnvironment {
        const char* name;
        std::optional<std::string> value;
        ~RestoreEnvironment() {
            if (value) setenv(name, value->c_str(), 1);
            else unsetenv(name);
        }
    } restore{toggle, std::getenv(toggle) ? std::optional<std::string>(std::getenv(toggle))
                                         : std::nullopt};
    unsetenv(toggle);
    const auto offset4 = [](const Array& x) {
        const int n = static_cast<int>(x.size());
        const int pad = 4 / x.itemsize();
        auto storage = mx::concatenate({mx::zeros({pad}, x.dtype()), mx::reshape(x, {n})});
        mx::eval(storage);
        auto view = mx::reshape(mx::slice(storage, {pad}, {n + pad}), x.shape());
        mx::eval(view);
        return view;
    };
    const auto real_offset = [](const Array& a) {
        return a.flags().row_contiguous && a.offset() == 4 &&
               reinterpret_cast<uintptr_t>(a.data<void>()) % 16 == 4;
    };
    const auto bank_bytes = [](const Weights& w) {
        size_t bytes = 0;
        for (const auto& tensor : w.tensors) bytes += tensor.second.nbytes();
        return bytes;
    };
    static constexpr moe::UnionProfile anchors[] = {
        {{288, 2, 2, 64, false}, {2, 4, 8, 16, 32, 64, 128, 143}, {}},
        {{288, 2, 2, 64, true}, {1, 2, 4, 8, 16, 32, 64, 128, 143}, {}},
        {{288, 3, 3, 64, false}, {16, 32, 64}, {}},
        {{288, 3, 3, 64, true}, {32, 64}, {}},
        {{288, 4, 4, 64, false}, {8, 16, 32, 64, 128, 143}, {}},
        {{288, 4, 4, 64, true}, {4, 32, 64, 128, 143}, {}},
        {{288, 4, 6, 32, false}, {4, 16, 32, 64, 128, 143}, {}},
        {{288, 8, 8, 64, false}, {4, 8, 16, 32, 64, 128, 143}, {}},
        {{256, 2, 2, 64, false}, {2, 4, 8, 16, 32, 64, 127}, {4, 6, 8}},
        {{256, 2, 2, 64, true}, {8, 16, 32, 64, 127}, {4, 6, 8}},
        {{256, 3, 3, 64, false}, {4, 8, 16, 32}, {4, 6, 8}},
        {{256, 3, 3, 64, true}, {8, 16, 32}, {4, 6, 8}},
        {{256, 4, 4, 64, false}, {4, 8, 16, 32, 64, 127}, {4, 6, 8}},
        {{256, 4, 4, 64, true}, {4, 8, 16, 32, 64, 127}, {4, 6, 8}},
        {{256, 4, 6, 32, false}, {8, 16, 32, 64, 127}, {4, 6, 8}},
        {{256, 8, 8, 64, false}, {2, 8, 16, 32, 64, 127}, {4, 6, 8}},
    };
    size_t anchor_count = 0;
    static_assert(std::size(anchors) == std::size(moe::union_profiles));
    for (size_t i = 0; i < std::size(anchors); ++i) {
        const auto& old = anchors[i];
        const auto& profile = moe::union_profiles[i];
        check(profile.key == old.key &&
                  std::ranges::equal(profile.prefill, old.prefill) &&
                  std::ranges::equal(profile.batch, old.batch) && profile.prefill_bands.size() == 0,
              "GLM union preserves the original profile widths");
        anchor_count += old.prefill.size() + old.batch.size();
    }
    check(anchor_count == 112 && std::size(anchors) == std::size(moe::union_profiles),
          "GLM union preserves all 112 original dispatch cells");
    static constexpr moe::UnionProfile compact_anchors[] = {
        {{256, 2, 2, 64, false}, {6, 12}, {3, 5, 7}, {{17, 63}, {65, 126}}},
        {{256, 2, 2, 64, true}, {2, 6, 12}, {2, 3, 5}, {{17, 63}, {65, 126}}},
        {{256, 3, 3, 64, false}, {6}, {}, {{17, 63}}},
        {{256, 4, 4, 64, false}, {}, {2, 3, 5, 7}, {{3, 12}, {17, 63}, {65, 126}}},
        {{256, 4, 4, 64, true}, {12}, {3, 5}, {{17, 63}, {65, 126}}},
        {{256, 5, 5, 64, false}, {2, 6, 12}, {2, 3, 5, 7}, {{17, 63}, {65, 127}}},
        {{256, 5, 5, 64, true}, {}, {2, 3, 7}, {{3, 12}, {17, 63}, {65, 127}}},
        {{256, 5, 6, 64, false}, {12}, {2, 3, 5, 7}, {{17, 63}, {65, 127}}},
        {{256, 5, 6, 64, true}, {3, 12}, {3, 5, 7}, {{17, 63}, {65, 127}}},
        {{256, 6, 6, 64, false}, {6}, {3, 5, 7}, {{17, 63}, {65, 127}}},
        {{256, 6, 6, 64, true}, {}, {2, 3, 5, 7}, {{2, 12}, {17, 63}, {65, 127}}},
        {{288, 2, 2, 64, false}, {6, 12}, {}, {{17, 63}, {65, 142}}},
        {{288, 2, 2, 64, true}, {6, 12, 142}, {}, {{17, 63}, {65, 126}}},
        {{288, 4, 4, 64, false}, {}, {}, {{17, 63}, {65, 142}}},
        {{288, 4, 4, 64, true}, {}, {}, {{3, 12}, {17, 63}, {65, 142}}},
        {{288, 5, 5, 64, false}, {}, {}, {{2, 12}, {17, 63}, {65, 143}}},
        {{288, 5, 5, 64, true}, {6, 12}, {}, {{17, 63}, {65, 143}}},
        {{288, 5, 6, 64, false}, {3, 6}, {}, {{17, 63}, {65, 143}}},
        {{288, 5, 6, 64, true}, {12}, {}, {{17, 63}, {65, 143}}},
        {{288, 6, 6, 64, false}, {6, 12}, {}, {{17, 63}, {65, 143}}},
        {{288, 6, 6, 64, true}, {6, 12}, {}, {{17, 63}, {65, 143}}},
        {{256, 8, 8, 64, false}, {}, {2, 3, 5, 7}, {{3, 7}, {9, 15}, {17, 31}, {33, 63}, {65, 126}}},
        {{288, 8, 8, 64, false}, {}, {}, {{2, 3}, {5, 7}, {9, 15}, {17, 31}, {33, 63}, {65, 127}, {129, 142}}},
        {{256, 2, 4, 64, false}, {}, {2, 3, 5, 7}, {{2, 16}, {17, 126}}},
        {{288, 2, 4, 64, false}, {}, {}, {{2, 16}, {17, 143}}},
        {{256, 2, 4, 64, true}, {}, {5, 7}, {{2, 16}, {17, 126}}},
        {{288, 2, 4, 64, true}, {2, 16}, {}, {{17, 143}}},
        {{256, 3, 4, 64, false}, {16, 17}, {2, 3, 5, 7}},
        {{288, 3, 4, 64, false}, {17}, {}, {{2, 16}}},
        {{256, 3, 4, 64, true}, {16, 17}, {2, 3, 5, 7}},
        {{288, 3, 4, 64, true}, {17}, {}, {{2, 16}}},
        {{256, 3, 6, 64, false}, {17}, {2, 3, 5, 7}, {{2, 16}}},
        {{288, 3, 6, 64, false}, {17, 80}, {}, {{2, 16}}},
        {{256, 3, 6, 64, true}, {17}, {2, 3, 5, 7}, {{2, 16}}},
        {{288, 3, 6, 64, true}, {17, 80}, {}, {{2, 16}}},
        {{256, 4, 6, 64, false}, {9, 16, 17, 71}, {3, 7}},
        {{288, 4, 6, 64, false}, {9, 16, 17}, {}},
        {{256, 4, 6, 64, true}, {17}, {2, 3, 7}, {{2, 16}}},
        {{288, 4, 6, 64, true}, {17}, {}, {{2, 16}}},
        {{256, 2, 3, 64, false}, {9, 16, 17}, {3, 5, 7}},
        {{288, 2, 3, 64, false}, {9, 16, 17}, {}},
        {{256, 2, 3, 64, true}, {9, 16, 17}, {2, 3}},
        {{288, 2, 3, 64, true}, {16, 17}, {}},
        {{256, 4, 6, 32, false}, {}, {2, 3, 5, 7}, {{2, 7}, {9, 15}, {17, 31}, {33, 63}}},
        {{288, 4, 6, 32, false}, {65, 96, 142}, {}, {{2, 3}, {5, 15}, {17, 31}, {33, 63}}},
        {{256, 3, 6, 32, false}, {2, 16, 17}, {5, 7}},
        {{288, 3, 6, 32, false}, {2, 16, 17}, {}},
        {{256, 3, 4, 32, false}, {9, 16, 17}, {2, 7}, {}},
        {{288, 3, 4, 32, false}, {17}, {}, {{2, 16}}},
        {{256, 2, 4, 32, false}, {}, {2, 3, 5, 7}, {{2, 16}, {17, 126}}},
        {{288, 2, 4, 32, false}, {}, {}, {{2, 16}, {17, 143}}},
        {{256, 4, 4, 32, false}, {9, 16}, {2, 3, 5, 7}, {{17, 126}}},
        {{288, 4, 4, 32, false}, {}, {}, {{2, 16}, {17, 143}}},
        {{256, 8, 8, 32, false}, {}, {2, 3, 5, 7}, {{2, 16}, {17, 126}}},
        {{288, 8, 8, 32, false}, {}, {}, {{2, 16}, {17, 143}}},
        {{256, 2, 2, 32, false}, {}, {2, 3, 7}, {{2, 16}, {17, 126}}},
        {{288, 2, 2, 32, false}, {9, 16}, {}, {{17, 143}}},
        {{256, 3, 3, 32, false}, {16, 17}, {2, 3, 5, 7}, {}},
        {{288, 3, 3, 32, false}, {9, 16, 17}, {}, {}},
        {{256, 5, 5, 32, false}, {17, 71}, {2, 5, 7}, {{2, 16}}},
        {{288, 5, 5, 32, false}, {17, 80}, {}, {{2, 16}}},
        {{256, 6, 6, 32, false}, {}, {2, 3, 5, 7}, {{2, 16}, {17, 126}}},
        {{288, 6, 6, 32, false}, {}, {}, {{2, 16}, {17, 143}}},
        {{256, 2, 2, 32, true}, {9}, {2, 5, 7}, {{17, 63}, {64, 126}}},
        {{256, 2, 4, 32, true}, {16, 95}, {2, 3, 7}, {{17, 63}}},
        {{256, 3, 3, 32, true}, {40, 63}, {2, 3, 7}, {}},
        {{256, 3, 4, 32, true}, {}, {2, 3, 5, 7}, {{2, 16}, {17, 63}}},
        {{256, 3, 6, 32, true}, {9, 16}, {2, 3}, {{17, 63}}},
        {{256, 4, 4, 32, true}, {9, 16}, {2}, {{17, 63}, {64, 126}}},
        {{256, 4, 6, 32, true}, {}, {2, 3, 5, 7}, {{2, 16}, {17, 63}, {64, 126}}},
        {{256, 5, 5, 32, true}, {2, 16}, {2, 3, 7}, {{17, 63}, {64, 126}}},
        {{256, 6, 6, 32, true}, {}, {2, 3, 5, 7}, {{2, 16}, {17, 63}, {64, 126}}},
        {{288, 2, 2, 32, true}, {}, {}, {{2, 16}, {17, 63}, {64, 143}}},
        {{288, 2, 4, 32, true}, {9, 16, 64}, {}, {{17, 63}}},
        {{288, 3, 3, 32, true}, {16}, {}, {{17, 63}}},
        {{288, 3, 4, 32, true}, {}, {}, {{2, 16}, {17, 63}}},
        {{288, 3, 6, 32, true}, {}, {}, {{2, 16}, {17, 63}}},
        {{288, 4, 4, 32, true}, {9, 16, 64}, {}, {{17, 63}}},
        {{288, 4, 6, 32, true}, {64}, {}, {{2, 16}, {17, 63}}},
        {{288, 5, 5, 32, true}, {}, {}, {{2, 16}, {17, 63}, {64, 143}}},
        {{288, 6, 6, 32, true}, {}, {}, {{2, 16}, {17, 63}, {64, 143}}},
        {{256, 8, 8, 32, true}, {}, {3, 5, 7}, {{2, 16}, {17, 63}, {64, 126}}},
        {{288, 8, 8, 32, true}, {}, {}, {{2, 16}, {17, 63}, {64, 143}}},
        {{256, 2, 3, 32, true}, {9, 17}, {}},
        {{288, 2, 3, 32, true}, {2, 9, 63}, {}},
        {{256, 5, 6, 32, true}, {}, {2, 3, 5, 7}, {{2, 16}, {17, 63}, {64, 126}}},
        {{288, 5, 6, 32, true}, {103, 143}, {}, {{2, 16}, {17, 63}}},
        {{256, 2, 3, 32, false}, {2, 9}, {}, {{17, 63}}},
        {{288, 2, 3, 32, false}, {40, 63}, {}, {{2, 16}}},
        {{256, 5, 6, 32, false}, {95, 126}, {2, 5, 7}, {{2, 16}, {17, 63}}},
        {{288, 5, 6, 32, false}, {2, 9, 103, 143}, {}, {{17, 63}}},
        {{256, 4, 6, 128, true}, {}, {3, 5, 7}, {{2, 16}, {17, 63}, {64, 126}}},
        {{288, 4, 6, 128, true}, {9, 16}, {}, {{17, 63}, {64, 143}}},
        {{256, 3, 4, 128, true}, {9, 40, 63}, {2, 3, 5}},
        {{288, 3, 4, 128, true}, {9, 40, 63}, {}},
        {{256, 2, 4, 128, true}, {}, {2, 5}, {{2, 16}, {17, 63}, {64, 126}}},
        {{288, 2, 4, 128, true}, {}, {}, {{2, 16}, {17, 63}, {64, 143}}},
        {{256, 3, 6, 128, true}, {}, {2, 3, 5, 7}, {{2, 16}, {17, 63}}},
        {{288, 3, 6, 128, true}, {9, 16}, {}, {{17, 63}}},
        {{256, 2, 2, 128, true}, {40, 63}, {3, 5}, {{2, 16}, {64, 126}}},
        {{288, 2, 2, 128, true}, {}, {}, {{2, 16}, {17, 63}, {64, 143}}},
        {{256, 3, 3, 128, true}, {9, 63}, {2, 7}},
        {{288, 3, 3, 128, true}, {63}, {}},
        {{256, 4, 4, 128, true}, {}, {2, 7}, {{2, 16}, {17, 63}}},
        {{288, 4, 4, 128, true}, {2}, {}, {{17, 63}}},
        {{256, 2, 3, 128, true}, {16}, {2, 3, 5, 7}, {{17, 63}}},
        {{288, 2, 3, 128, true}, {103, 143}, {}, {{2, 16}, {17, 63}}},
        {{256, 5, 5, 128, true}, {}, {2, 3, 5, 7}, {{2, 16}, {17, 63}, {64, 126}}},
        {{288, 5, 5, 128, true}, {}, {}, {{2, 16}, {17, 63}, {64, 143}}},
        {{256, 5, 6, 128, true}, {2, 9, 95, 126}, {2}, {{17, 63}}},
        {{288, 5, 6, 128, true}, {2, 64, 143}, {}, {{17, 63}}},
        {{256, 6, 6, 128, true}, {2, 16, 40, 63}, {2, 5}, {{64, 126}}},
        {{288, 6, 6, 128, true}, {16}, {}, {{17, 63}, {64, 143}}},
        {{256, 8, 8, 128, true}, {}, {7}, {{2, 16}, {17, 63}, {64, 126}}},
        {{288, 8, 8, 128, true}, {}, {}, {{2, 16}, {17, 63}, {64, 143}}},
        {{256, 8, 8, 64, true}, {}, {2, 3, 5, 7}, {{2, 16}, {17, 63}, {64, 126}}},
    };
    const std::span<const moe::UnionProfile> compact_profiles = moe::compact_union_profiles;
    constexpr auto original_count = std::size(compact_anchors);
    static_assert(original_count == 116);
    check(compact_profiles.size() >= original_count, "GLM union keeps all original compact profiles");
    for (size_t i = 0; i < std::min(original_count, compact_profiles.size()); ++i) {
        const auto& old = compact_anchors[i];
        const auto& current = compact_profiles[i];
        check(current.key == old.key && std::ranges::equal(current.prefill, old.prefill) &&
                  std::ranges::equal(current.batch, old.batch) &&
                  std::ranges::equal(current.prefill_bands, old.prefill_bands),
              "GLM union preserves original compact profile " + std::to_string(i));
    }
    constexpr size_t first_extended_profile = 21;
    for (size_t i = 0; i < compact_profiles.size(); ++i) {
        const auto& profile = compact_profiles[i];
        const auto end = compact_profiles.begin() + i;
        check(std::ranges::find(compact_profiles.begin(), end, profile.key, &moe::UnionProfile::key) == end,
              "GLM union compact profile key is unique");
        const auto legacy = std::ranges::find(moe::union_profiles, profile.key, &moe::UnionProfile::key);
        if (i >= original_count) {
            check(legacy == std::end(moe::union_profiles),
                  "GLM union added profile key is disjoint from legacy profiles");
        }
        if (legacy != std::end(moe::union_profiles)) {
            const auto disjoint = [](const auto& widths, const auto& legacy_widths) {
                return std::ranges::none_of(widths, [&](int rows) {
                    return std::ranges::find(legacy_widths, rows) != legacy_widths.end();
                });
            };
            check(disjoint(profile.prefill, legacy->prefill) && disjoint(profile.batch, legacy->batch),
                  "GLM union compact points avoid legacy widths");
        }
        for (const auto& [first, last] : profile.prefill_bands) {
            check(first <= last && (last <= ds::kSmallMaxRows || first > ds::kSmallMaxRows),
                  "GLM union compact band stays within one launch layout");
            if (i >= first_extended_profile && legacy != std::end(moe::union_profiles)) {
                check(std::ranges::none_of(legacy->prefill, [&](int row) {
                          return first <= row && row <= last;
                      }), "GLM union compact band avoids legacy prefill widths");
            }
        }
    }
    const auto extended_profiles = compact_profiles.subspan(
        std::min(first_extended_profile, compact_profiles.size()));
    static constexpr struct {
        moe::UnionKey key;
        bool batch;
        int rows;
    } excluded_widths[] = {
        {{256, 2, 3, 64, false}, false, 2},
        {{256, 2, 3, 64, true}, false, 2},
        {{256, 2, 3, 64, true}, true, 5},
        {{256, 2, 3, 64, true}, true, 7},
        {{256, 2, 4, 64, true}, true, 2},
        {{256, 2, 4, 64, true}, true, 3},
        {{256, 3, 4, 64, false}, false, 9},
        {{256, 3, 4, 64, true}, false, 9},
        {{256, 3, 6, 32, false}, true, 2},
        {{256, 4, 6, 64, false}, true, 2},
        {{256, 4, 6, 64, false}, true, 5},
        {{256, 4, 6, 64, true}, true, 5},
        {{288, 4, 6, 32, false}, false, 135},
        {{288, 4, 6, 64, false}, false, 143},
    };
    static constexpr moe::UnionProfile measured_fallbacks[] = {
        {{256, 2, 2, 32, true}, {2, 16}, {3}},
        {{256, 2, 4, 32, true}, {2, 9, 64, 126}, {5}},
        {{256, 3, 3, 32, true}, {2, 9, 16, 17, 64, 95, 126}, {5}},
        {{256, 3, 4, 32, true}, {64, 95, 126}, {}},
        {{256, 3, 6, 32, true}, {2, 64, 95, 126}, {5, 7}},
        {{256, 4, 4, 32, true}, {2}, {3, 5, 7}},
        {{256, 5, 5, 32, true}, {9}, {5}},
        {{288, 2, 4, 32, true}, {2, 103, 143}, {}},
        {{288, 3, 3, 32, true}, {2, 9, 64, 103, 143}, {}},
        {{288, 3, 4, 32, true}, {64, 103, 143}, {}},
        {{288, 3, 6, 32, true}, {64, 103, 143}, {}},
        {{288, 4, 4, 32, true}, {2, 103, 143}, {}},
        {{288, 4, 6, 32, true}, {103, 143}, {}},
        {{256, 8, 8, 32, true}, {}, {2}},
        {{256, 2, 3, 32, true}, {2, 16, 40, 63, 64, 95, 126}, {2, 3, 5, 7}},
        {{288, 2, 3, 32, true}, {16, 17, 40, 64, 103, 104, 143}, {}},
        {{288, 5, 6, 32, true}, {64, 104}, {}},
        {{256, 2, 3, 32, false}, {16, 64, 95, 126}, {2, 3, 5, 7}},
        {{288, 2, 3, 32, false}, {17, 64, 103, 104, 143}, {}},
        {{256, 5, 6, 32, false}, {64}, {3}},
        {{288, 5, 6, 32, false}, {16, 64, 104}, {}},
        {{256, 4, 6, 128, true}, {}, {2}},
        {{288, 4, 6, 128, true}, {2}, {}},
        {{256, 3, 4, 128, true}, {2, 16, 17, 64, 95, 126}, {7}},
        {{288, 3, 4, 128, true}, {2, 16, 17, 64, 103, 143}, {}},
        {{256, 2, 4, 128, true}, {}, {3, 7}},
        {{256, 3, 6, 128, true}, {64, 95, 126}, {}},
        {{288, 3, 6, 128, true}, {2, 64, 103, 143}, {}},
        {{256, 2, 2, 128, true}, {17}, {2, 7}},
        {{256, 3, 3, 128, true}, {2, 16, 17, 40, 64, 95, 126}, {3, 5}},
        {{288, 3, 3, 128, true}, {2, 9, 16, 17, 40, 64, 103, 143}, {}},
        {{256, 4, 4, 128, true}, {64, 95, 126}, {3, 5}},
        {{288, 4, 4, 128, true}, {9, 16, 64, 103, 143}, {}},
        {{256, 2, 3, 128, true}, {2, 9, 64, 95, 126}, {}},
        {{288, 2, 3, 128, true}, {64}, {}},
        {{256, 5, 6, 128, true}, {16, 64}, {3, 5, 7}},
        {{288, 5, 6, 128, true}, {9, 16, 103}, {}},
        {{256, 6, 6, 128, true}, {9, 17}, {3, 7}},
        {{288, 6, 6, 128, true}, {2, 9}, {}},
        {{256, 8, 8, 128, true}, {}, {2, 3, 5}},
        {{256, 2, 2, 128, false}, {9, 17, 95, 126}, {3, 5, 7}},
        {{288, 2, 2, 128, false}, {2}, {}},
        {{256, 2, 3, 128, false}, {2, 9, 16, 17, 63, 64, 126}, {2, 5, 7}},
        {{288, 2, 3, 128, false}, {2, 143}, {}},
        {{256, 2, 4, 128, false}, {2, 9, 17, 126}, {2, 3, 5}},
        {{288, 2, 4, 128, false}, {2}, {}},
        {{256, 3, 3, 128, false}, {2, 9, 16, 17, 40, 64, 95, 126}, {3}},
        {{288, 3, 3, 128, false}, {64, 103, 143}, {}},
        {{256, 3, 4, 128, false}, {16, 17, 64, 95, 126}, {}},
        {{288, 3, 4, 128, false}, {2, 64, 103, 143}, {}},
        {{256, 3, 6, 128, false}, {2, 64, 95, 126}, {}},
        {{288, 3, 6, 128, false}, {64, 103, 143}, {}},
        {{256, 4, 4, 128, false}, {64, 95, 126}, {}},
        {{288, 4, 4, 128, false}, {64, 103, 143}, {}},
        {{256, 5, 5, 128, false}, {126}, {}},
        {{288, 5, 5, 128, false}, {2, 9}, {}},
        {{256, 5, 6, 128, false}, {}, {3}},
        {{288, 5, 6, 128, false}, {2}, {}},
        {{256, 6, 6, 128, false}, {2, 40}, {2, 3}},
        {{288, 6, 6, 128, false}, {2}, {}},
        {{256, 8, 8, 128, false}, {}, {2, 3, 5, 7}},
    };
    for (const auto& fallback : measured_fallbacks) {
        const auto [experts, gate_bits, down_bits, group, rotate] = fallback.key;
        const auto placeholder = mx::zeros({experts, 1, 1}, mx::uint32);
        const moe::Projection projection{placeholder, placeholder, placeholder};
        const auto rotation = rotate ?
            std::make_shared<const vf::oqh::Mask>(vf::oqh::Mask{placeholder, 256, moe::width, {}}) : nullptr;
        const moe::UnionPlan plan{projection, projection, projection, {group, gate_bits},
                                  {group, down_bits}, rotation, nullptr};
        const auto tag = " E=" + std::to_string(experts) + " Q" + std::to_string(gate_bits) +
            "/Q" + std::to_string(down_bits) + " g" + std::to_string(group) + (rotate ? " rot" : "");
        for (const auto rows : fallback.prefill) {
            check(!plan.launch(rows, false),
                  "GLM union rejects measured fallback prefill width " + std::to_string(rows) + tag);
        }
        for (const auto rows : fallback.batch) {
            check(!plan.launch(rows, true),
                  "GLM union rejects measured fallback NextN width " + std::to_string(rows) + tag);
        }
    }
    struct Case { int bits, down, group; bool rotate; };
    std::vector<Case> cases = {{2, 2, 64, false}, {2, 2, 64, true}, {3, 3, 64, false}, {3, 3, 64, true},
                          {4, 4, 64, false}, {4, 4, 64, true}, {8, 8, 64, false}, {4, 6, 32, false}};
    const std::string name = glm::layer_name(3) + ".mlp";
    for (const int experts : {288, 256}) {
        auto formats = cases;
        for (const auto& profile : moe::compact_union_profiles) {
            const auto [e, g, d, gs, rotated] = profile.key;
            if (e == experts && std::ranges::none_of(formats, [&](const Case& c) {
                    return std::tuple{c.bits, c.down, c.group, c.rotate} == std::tuple{g, d, gs, rotated};
                })) {
                formats.push_back({g, d, gs, rotated});
            }
        }
        for (const auto [bits, down, group, rotate] : formats) {
            // Release cached allocations from the previous full expert bank.
            mx::synchronize();
            mx::clear_cache();
            Weights w;
            const auto log = " E=" + std::to_string(experts) + " Q" + std::to_string(bits) +
                "/Q" + std::to_string(down) + " g" + std::to_string(group) + (rotate ? " rot" : "");
            const moe::UnionKey key{experts, bits, down, group, rotate};
            const bool added = std::ranges::find(extended_profiles, key, &moe::UnionProfile::key) !=
                extended_profiles.end();
            for (const std::string proj : {"gate_proj", "up_proj", "down_proj"}) {
                const bool d = proj == "down_proj";
                auto parts = packed({experts, d ? moe::width : moe::intermediate},
                                    d ? moe::intermediate : moe::width, d ? down : bits,
                                    d ? 402 : (proj == "gate_proj" ? 400 : 401), group);
                // Keep the full expert axis and exercise the last expert and a true offset.
                if (added || ((bits == 2 || (bits == 5 && down == 6 && group == 64)) && !rotate)) {
                    parts[0] = offset4(parts[0]);
                    check(real_offset(parts[0]), "GLM union packed projection +4B " + proj + log);
                }
                const auto base = name + ".switch_mlp." + proj;
                w.tensors.emplace(base + ".weight", parts[0]);
                w.tensors.emplace(base + ".scales", parts[1]);
                w.tensors.emplace(base + ".biases", parts[2]);
                w.overrides.emplace(base, vf::Quant{group, d ? down : bits});
                insert(w, name + ".shared_experts." + proj, d ? moe::width : moe::intermediate,
                       d ? moe::intermediate : moe::width, 4, 57 + d);
            }
            w.tensors.emplace(name + ".gate.weight", normal({288, moe::width}, 72, 0.02f));
            w.tensors.emplace(name + ".gate.e_score_correction_bias", mx::astype(
                mx::concatenate({mx::ones({experts}), mx::zeros({288 - experts})}), mx::bfloat16));
            if (rotate) {
                w.oqh = std::make_unique<vf::oqh::Topology>();
                const std::vector<uint32_t> words(moe::width / 32, 0x1837f64bu);
                for (const std::string proj : {"gate", "up", "down"}) {
                    const int cols = proj == "down" ? moe::intermediate : moe::width;
                    w.oqh->add(name + ".switch_mlp." + proj + "_proj", 256, cols, words.data(),
                               cols / 32);
                }
            }
            const auto before = bank_bytes(w);
            const auto plan = moe::make_union_plan(w, name);
            check(plan && plan->gate.packed.shape(0) == experts, "GLM union binds full bank" + log);
            if (!plan) continue;
            for (const auto& excluded : excluded_widths) {
                if (excluded.key != key) continue;
                check(!plan->launch(excluded.rows, excluded.batch),
                      "GLM union keeps unqualified widths on the fallback path" + log +
                          (excluded.batch ? " NextN rows=" : " prefill rows=") + std::to_string(excluded.rows));
            }
            if (const auto* legacy = plan->profile()) {
                for (int rows : legacy->prefill) {
                    check(plan->launch(rows, false) == moe::UnionLaunch::legacy,
                          "GLM prefill anchor keeps its launch" + log + " rows=" + std::to_string(rows));
                }
                for (int rows : legacy->batch) {
                    check(plan->launch(rows, true) == moe::UnionLaunch::legacy,
                          "GLM NextN anchor keeps its launch" + log + " rows=" + std::to_string(rows));
                }
            }
            const auto* compact_profile = plan->profile(moe::compact_union_profiles);
            std::set<int> compact_rows;
            if (compact_profile) {
                compact_rows.insert(compact_profile->prefill.begin(), compact_profile->prefill.end());
                for (const auto& [first, last] : compact_profile->prefill_bands) {
                    compact_rows.insert({first, (first + last) / 2, last});
                }
            }
            auto rows_to_test = compact_rows;
            if (!added || plan->profile()) {
                rows_to_test.insert({1, 2, 6, 8, 17, 64, experts == 256 ? 127 : 128});
                if (experts == 288) rows_to_test.insert(143);
            }
            constexpr size_t first_nonfinite_profile = 63;
            const auto is_new = compact_profile &&
                compact_profile >= compact_profiles.data() + first_nonfinite_profile;
            bool checked_new_nonfinite = false;
            const auto check_new_nonfinite = [&](const Array& x, const Array& clean,
                                                  const auto& stock, const auto& candidate,
                                                  const std::string& tag) {
                const int rows = x.shape(0);
                const auto retained = mx::slice(clean, {1, 0}, {rows, moe::width});
                for (const float value : {std::numeric_limits<float>::quiet_NaN(),
                                          std::numeric_limits<float>::infinity(),
                                          -std::numeric_limits<float>::infinity()}) {
                    const auto poisoned = mx::concatenate({
                        mx::full({1, moe::width}, value, mx::bfloat16),
                        mx::slice(x, {1, 0}, {rows, moe::width})}, 0);
                    const auto ref = stock(poisoned);
                    const auto out = candidate(poisoned);
                    check(same_or_both_nan(ref, out) &&
                              memcmp_equal(retained, mx::slice(out, {1, 0}, {rows, moe::width})),
                          "GLM union nonfinite row preserves neighboring rows" + tag);
                }
                checked_new_nonfinite = true;
            };
            bool checked_compact_nonfinite = false;
            for (const int rows : rows_to_test) {
                const auto launch = plan->launch(rows, false);
                if (added && compact_rows.contains(rows)) {
                    check(launch == (rows <= ds::kSmallMaxRows ? moe::UnionLaunch::compact :
                                                                  moe::UnionLaunch::compact_direct),
                          "GLM union selects the measured compact prefill layout" + log +
                              " rows=" + std::to_string(rows));
                }
                const auto layout = launch.value_or(moe::UnionLaunch::legacy);
                auto x = offset4(normal({rows, moe::width}, 940 + rows));
                std::vector<uint32_t> ids_host(rows * moe::top_k);
                for (int r = 0; r < rows; ++r) {
                    for (int slot = 0; slot < moe::top_k; ++slot) {
                        ids_host[r * moe::top_k + slot] = experts - 1 - (r % 4 * 3 + slot);
                    }
                }
                auto ids = offset4(Array(ids_host.data(), {rows, moe::top_k}, mx::uint32));
                auto scores = offset4(normal({rows, moe::top_k}, 360 + rows, 0.3f, mx::float32));
                const auto tag = log + " rows=" + std::to_string(rows);
                check(real_offset(x) && real_offset(ids) && real_offset(scores), "GLM union input +4B" + tag);
                const auto stock = [&](const Array& input) {
                    setenv(toggle, "0", 1);
                    moe::State state;
                    auto out = glm::moe(w, name, input, 3, true, state, nullptr, true,
                                        vf::glm_router::Selection{ids, scores});
                    unsetenv(toggle);
                    return out;
                };
                const auto ref = stock(x);
                const auto actual = moe::union_routed_moe(*plan, x, ids, scores, layout);
                check(memcmp_equal(ref, actual) && ref.nbytes() == actual.nbytes(),
                      "GLM union stock parity and output bytes" + tag);
                {
                    const auto small = ds::w2_union_calls;
                    const auto compact = ds::w2_compact_calls;
                    const bool uses_small = layout == moe::UnionLaunch::legacy && rows <= ds::kSmallMaxRows;
                    moe::State state;
                    const auto out = glm::moe(w, name, x, 3, true, state, nullptr, true,
                                              vf::glm_router::Selection{ids, scores});
                    check(memcmp_equal(ref, out) &&
                              ds::w2_union_calls == small + (launch.has_value() && uses_small) &&
                              ds::w2_compact_calls == compact + (launch.has_value() && !uses_small),
                          "GLM union prefill dispatch and parity" + tag);
                }
                if (is_new && launch && !checked_new_nonfinite) {
                    check_new_nonfinite(x, actual, stock, [&](const Array& input) {
                        return moe::union_routed_moe(*plan, input, ids, scores, *launch);
                    }, tag);
                }
                if (!is_new && (rows == 8 || (rows >= 4 && layout != moe::UnionLaunch::legacy &&
                                             !checked_compact_nonfinite))) {
                    checked_compact_nonfinite |= layout != moe::UnionLaunch::legacy;
                    const float qnan = std::numeric_limits<float>::quiet_NaN();
                    const float inf = std::numeric_limits<float>::infinity();
                    const auto poisoned = mx::concatenate({
                        mx::full({1, moe::width}, qnan, mx::bfloat16),
                        mx::full({1, moe::width}, inf, mx::bfloat16),
                        mx::full({1, moe::width}, -inf, mx::bfloat16),
                        mx::slice(x, {3, 0}, {rows, moe::width})}, 0);
                    const auto expected = stock(poisoned);
                    const auto computed = moe::union_routed_moe(*plan, poisoned, ids, scores, layout);
                    check(same_or_both_nan(expected, computed) && memcmp_equal(
                              mx::slice(actual, {3, 0}, {rows, moe::width}),
                              mx::slice(computed, {3, 0}, {rows, moe::width})),
                          "GLM union nonfinite rows preserve other rows" + tag);
                }
            }
            for (int rows : {2, 3, 4, 5, 6, 7, 8}) {
                auto x = normal({rows, moe::width}, 2359 + rows);
                if (added && (group == 32 || is_new)) {
                    x = offset4(x);
                    check(real_offset(x), "GLM union NextN input +4B" + log + " rows=" + std::to_string(rows));
                }
                vf::glm_schedule::Decode decode(8 | 32, 8);
                moe::State state;
                const auto run = [&](const Array& input) {
                    return vf::glm_mtp::detail::batch_moe_rows(w, name, input, state, {}, 3, decode);
                };
                const auto small = ds::w2_union_calls;
                const auto compact = ds::w2_compact_calls;
                setenv(toggle, "0", 1);
                const auto ref = run(x);
                check(ds::w2_union_calls == small && ds::w2_compact_calls == compact &&
                          !moe::make_union_plan(w, name),
                      "GLM union toggle uses the stock NextN path" + log);
                unsetenv(toggle);
                const auto out = run(x);
                const auto launch = plan->launch(rows, true);
                if (added && compact_profile &&
                    std::ranges::find(compact_profile->batch, rows) != compact_profile->batch.end()) {
                    check(launch == moe::UnionLaunch::compact,
                          "GLM union selects the measured compact NextN layout" + log +
                              " rows=" + std::to_string(rows));
                }
                check(ds::w2_union_calls == small + (launch == moe::UnionLaunch::legacy) &&
                          ds::w2_compact_calls == compact + (launch == moe::UnionLaunch::compact) &&
                          memcmp_equal(ref, out),
                          "GLM union NextN dispatch and parity" + log + " rows=" + std::to_string(rows));
                if (is_new && launch && !checked_new_nonfinite) {
                    check_new_nonfinite(x, out, [&](const Array& input) {
                        setenv(toggle, "0", 1);
                        auto result = run(input);
                        unsetenv(toggle);
                        return result;
                    }, run, log + " NextN rows=" + std::to_string(rows));
                }
            }
            if (is_new) check(checked_new_nonfinite, "GLM union exercises nonfinite isolation" + log);
            if (!rotate && ((bits == 2 && down == 2) || compact_profile)) {
                const auto small = ds::w2_union_calls;
                const auto compact = ds::w2_compact_calls;
                std::set<int> expected_warmups;
                for (const bool batch : {false, true}) {
                    const int max_rows = batch ? 8 : 143;
                    for (int rows = 1; rows <= max_rows; ++rows) {
                        const auto launch = plan->launch(rows, batch);
                        if (!launch) continue;
                        const bool small_table = launch == moe::UnionLaunch::legacy && rows <= ds::kSmallMaxRows;
                        const bool direct_sum = launch == moe::UnionLaunch::compact_direct ||
                            rows >= moe::union_direct_sum_min_rows;
                        expected_warmups.insert(small_table ? rows : (direct_sum ? -2 : -1));
                    }
                }
                const auto warmed = glm::prewarm_union_moe(w, true);
                check(warmed == expected_warmups.size(),
                      "GLM union compact prewarm shares kernels across row counts" + log);
                Weights repeated;
                const auto other = glm::layer_name(4) + ".mlp";
                for (const auto& [key, tensor] : w.tensors) {
                    repeated.tensors.emplace(key, tensor);
                    repeated.tensors.emplace(other + key.substr(name.size()), tensor);
                }
                for (const auto& [key, quant] : w.overrides) {
                    repeated.overrides.emplace(key, quant);
                    repeated.overrides.emplace(other + key.substr(name.size()), quant);
                }
                check(warmed > 0 && glm::prewarm_union_moe(repeated, true) == warmed &&
                          ds::w2_union_calls == small && ds::w2_compact_calls == compact,
                      "GLM union prewarm deduplicates banks and restores routing counters" + log);
                if (bits == 2 && down == 2) {
                    struct RestoreGpu {
                        ~RestoreGpu() { mx::set_default_device(mx::Device::gpu); }
                    } gpu;
                    mx::set_default_device(mx::Device::cpu);
                    const auto x = mx::ones({2, moe::width}, mx::bfloat16);
                    const auto ids = mx::reshape(mx::arange(2 * moe::top_k, mx::uint32), {2, moe::top_k});
                    const auto scores = mx::ones({2, moe::top_k}, mx::float32);
                    const auto run = [&] {
                        moe::State state;
                        return glm::moe(w, name, x, 3, true, state, nullptr, true,
                                        vf::glm_router::Selection{ids, scores});
                    };
                    const auto fallback = run();
                    setenv(toggle, "0", 1);
                    const auto ref = run();
                    unsetenv(toggle);
                    check(!moe::make_union_plan(w, name) && memcmp_equal(ref, fallback) &&
                              ds::w2_union_calls == small && ds::w2_compact_calls == compact,
                          "GLM union CPU selects stock" + log);
                }
            }
            check(bank_bytes(w) == before, "GLM union keeps checkpoint bytes" + log);
        }
    }
}

void moe_quant_matrix() {
    namespace moe = vf::glm_decode_moe;
    constexpr int kExperts = 16;
    const auto proj = [](const std::vector<Array>& p) { return moe::Projection{p[0], p[1], p[2]}; };

    auto stock_ref = [](const moe::Plan& p, const Array& x, const Array& ids, const Array& scores) {
        const int W = x.shape(0);
        std::vector<Array> routed_rows, shared_rows;
        for (int r = 0; r < W; ++r) {
            auto xr = mx::slice(x, {r, 0}, {r + 1, x.shape(1)});
            auto ir = mx::slice(ids, {r, 0}, {r + 1, ids.shape(1)});
            auto sr = mx::slice(scores, {r, 0}, {r + 1, scores.shape(1)});
            auto xe = mx::expand_dims(xr, {1, 2});
            auto g = mx::gather_qmm(xe, p.gate.packed, p.gate.scales, p.gate.biases, std::nullopt,
                                    ir, true, p.routed_group, p.routed_bits, "affine", std::nullopt, false);
            auto u = mx::gather_qmm(xe, p.up.packed, p.up.scales, p.up.biases, std::nullopt,
                                    ir, true, p.routed_group, p.routed_bits, "affine", std::nullopt, false);
            auto act = vf::glm_prefill_moe::clamped_swiglu(g, u);
            auto d = mx::gather_qmm(act, p.down.packed, p.down.scales, p.down.biases, std::nullopt,
                                    ir, true, p.down_group, p.down_bits, "affine", std::nullopt, false);
            d = mx::squeeze(d, 2);
            auto weighted = mx::multiply(mx::astype(d, mx::float32), mx::expand_dims(sr, -1));
            routed_rows.push_back(mx::astype(mx::sum(weighted, 1), mx::bfloat16));

            auto sg = mx::quantized_matmul(xr, p.shared_gate.packed, p.shared_gate.scales, p.shared_gate.biases,
                                           true, p.shared_group, p.shared_bits);
            auto su = mx::quantized_matmul(xr, p.shared_up.packed, p.shared_up.scales, p.shared_up.biases,
                                           true, p.shared_group, p.shared_bits);
            auto sa = vf::glm_prefill_moe::clamped_swiglu(sg, su);
            auto sd = mx::quantized_matmul(sa, p.shared_down.packed, p.shared_down.scales, p.shared_down.biases,
                                           true, p.shared_down_group, p.shared_down_bits);
            shared_rows.push_back(sd);
        }
        auto routed = W == 1 ? routed_rows[0] : mx::concatenate(routed_rows, 0);
        auto shared = W == 1 ? shared_rows[0] : mx::concatenate(shared_rows, 0);
        return mx::add(routed, shared);
    };

    auto row_all_finite = [](const Array& a, int row) {
        auto r = mx::astype(mx::slice(a, {row, 0}, {row + 1, a.shape(1)}), mx::float32);
        mx::eval(r);
        const float* p = r.data<float>();
        for (int i = 0; i < r.shape(1); ++i) {
            if (!std::isfinite(p[i])) {
                return false;
            }
        }
        return true;
    };

    struct QuantCfg {
        const char* label;
        int rb, rg, db, dg, sb, sg, sdb, sdg;
        bool probe_v2;
    };
    const std::vector<QuantCfg> cfgs{
        {"r4g64_d4g64_s4g64",          4, 64, 4, 64, 4, 64, 4, 64, false},
        {"r5g64_d5g32_s5g64_sd5g32",   5, 64, 5, 32, 5, 64, 5, 32, true},
        {"r6g32_d4g64_s6g32_sd8g64",   6, 32, 4, 64, 6, 32, 8, 64, true},
        {"r4g32_d6g32_s4g32",          4, 32, 6, 32, 4, 32, 4, 32, true},
        {"r8g32_d8g32_s8g32",          8, 32, 8, 32, 8, 32, 8, 32, false},
        {"r4g128_d4g128_s4g128",       4, 128, 4, 128, 4, 128, 4, 128, false},
    };

    // Unconditional production quant guard checks (positives and single-condition negatives)
    {
        for (int b : {2, 3, 4, 5, 6, 8}) {
            check(vf::glm_prefill_moe::valid_bits(b), "A3b valid_bits accepts " + std::to_string(b));
        }
        for (int b : {2, 3, 4, 5, 6, 8}) {
            for (int g : {32, 64, 128}) {
                check(vf::glm_prefill_moe::valid_group(g), "A3b valid_group accepts " + std::to_string(g));
                check(vf::flash_decode_moe::supported_qmv(b, g, moe::width) &&
                      vf::flash_decode_moe::supported_qmv(b, g, moe::intermediate),
                      "A3b supported_qmv accepts b=" + std::to_string(b) + " g=" + std::to_string(g));
            }
        }
        for (int bad_b : {1, 7, 16}) {
            check(!vf::glm_prefill_moe::valid_bits(bad_b),
                  "A3b valid_bits rejects " + std::to_string(bad_b));
        }
        for (int bad_b : {1, 7, 16}) {
            check(!vf::flash_decode_moe::supported_qmv(bad_b, 64, moe::width),
                  "A3b supported_qmv rejects bits=" + std::to_string(bad_b));
        }
        for (int bad_g : {16, 48, 256}) {
            check(!vf::glm_prefill_moe::valid_group(bad_g),
                  "A3b valid_group rejects " + std::to_string(bad_g));
            check(!vf::flash_decode_moe::supported_qmv(4, bad_g, moe::width),
                  "A3b supported_qmv rejects group=" + std::to_string(bad_g));
        }
        check(!vf::flash_decode_moe::supported_qmv(4, 64, 96),
              "A3b supported_qmv rejects k not divisible by group");
        Weights empty_w;
        check(!moe::make_plan(empty_w, glm::layer_name(4) + ".mlp").has_value(),
              "A3b make_plan rejects missing projections");
    }

    // Exact +-10 clamp boundary witness with single-column input and deterministic affine weights
    {
        constexpr std::array<float, 6> targets{9.9375f, 10.0f, 10.0625f, -9.9375f, -10.0f, -10.0625f};
        auto make_witness_proj = [&](mx::Shape out, int k, bool put_targets) {
            auto wshape = out;
            wshape.push_back(k * 4 / 32);
            auto gshape = out;
            gshape.push_back(k / 64);
            auto wt = mx::zeros(wshape, mx::uint32);
            auto sc = mx::ones(gshape, mx::bfloat16);
            size_t g_elems = 1;
            for (int d : gshape) {
                g_elems *= static_cast<size_t>(d);
            }
            std::vector<float> bhost(g_elems, put_targets ? 0.0f : 0.125f);
            if (put_targets) {
                const int groups = k / 64;
                const int rows_out = gshape[gshape.size() - 2];
                const int banks = gshape.size() == 3 ? gshape[0] : 1;
                for (int e = 0; e < banks; ++e) {
                    for (int t = 0; t < static_cast<int>(targets.size()); ++t) {
                        const size_t idx = (static_cast<size_t>(e) * rows_out + t) * groups;
                        bhost[idx] = targets[t];
                    }
                }
            }
            auto bi = mx::astype(Array(bhost.data(), gshape, mx::float32), mx::bfloat16);
            mx::eval(wt, sc, bi);
            return moe::Projection{wt, sc, bi};
        };
        auto gw = make_witness_proj({kExperts, moe::intermediate}, moe::width, true);
        auto uw = make_witness_proj({kExperts, moe::intermediate}, moe::width, true);
        auto dw = make_witness_proj({kExperts, moe::width}, moe::intermediate, false);
        auto sgw = make_witness_proj({moe::intermediate}, moe::width, true);
        auto suw = make_witness_proj({moe::intermediate}, moe::width, true);
        auto sdw = make_witness_proj({moe::width}, moe::intermediate, false);
        const moe::Plan wplan{gw, uw, dw, sgw, suw, sdw, 64, 64, nullptr, nullptr, 4, 4, 64, 4, 4, 64};

        std::vector<float> xhost(static_cast<size_t>(2) * moe::width, 0.0f);
        xhost[0] = 1.0f;
        xhost[moe::width] = 1.0f;
        auto x = mx::astype(Array(xhost.data(), {2, moe::width}, mx::float32), mx::bfloat16);
        Array ids(std::vector<uint32_t>{0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7}.data(),
                  {2, moe::top_k}, mx::uint32);
        Array scores(std::vector<float>(2 * moe::top_k, 0.25f).data(), {2, moe::top_k}, mx::float32);
        mx::eval(x, ids, scores);

        // Hard-assert pre-clamp projections hit exact +10, -10 and neighboring BF16 boundaries
        auto pre_gate = mx::astype(
            mx::gather_qmm(mx::expand_dims(x, {1, 2}), wplan.gate.packed, wplan.gate.scales,
                           wplan.gate.biases, std::nullopt, ids, true, 64, 4, "affine",
                           std::nullopt, false),
            mx::float32);
        auto pre_sg = mx::astype(
            mx::quantized_matmul(x, wplan.shared_gate.packed, wplan.shared_gate.scales,
                                 wplan.shared_gate.biases, true, 64, 4),
            mx::float32);
        mx::eval(pre_gate, pre_sg);
        const float* pg = pre_gate.data<float>();
        const float* psg = pre_sg.data<float>();
        bool hits_exact = true;
        for (size_t t = 0; t < targets.size(); ++t) {
            hits_exact = hits_exact && (pg[t] == targets[t]) && (psg[t] == targets[t]);
        }
        check(hits_exact, "A3b decode MoE pre-clamp projection hits exact +-10 and BF16 neighbors");

        auto act_fused = moe::activate(wplan, x, ids, true);
        auto xe = mx::expand_dims(x, {1, 2});
        auto rg_w = mx::gather_qmm(xe, wplan.gate.packed, wplan.gate.scales, wplan.gate.biases,
                                   std::nullopt, ids, true, 64, 4, "affine", std::nullopt, false);
        auto ru_w = mx::gather_qmm(xe, wplan.up.packed, wplan.up.scales, wplan.up.biases,
                                   std::nullopt, ids, true, 64, 4, "affine", std::nullopt, false);
        auto ra_w = mx::squeeze(vf::glm_prefill_moe::clamped_swiglu(rg_w, ru_w), 2);
        auto sg_w = mx::quantized_matmul(x, wplan.shared_gate.packed, wplan.shared_gate.scales,
                                         wplan.shared_gate.biases, true, 64, 4);
        auto su_w = mx::quantized_matmul(x, wplan.shared_up.packed, wplan.shared_up.scales,
                                         wplan.shared_up.biases, true, 64, 4);
        auto sa_w = mx::expand_dims(vf::glm_prefill_moe::clamped_swiglu(sg_w, su_w), 1);
        auto act_ref = mx::concatenate({ra_w, sa_w}, 1);
        check(memcmp_equal(mx::reshape(act_fused, {2, moe::top_k + 1, moe::intermediate}), act_ref),
              "A3b decode MoE exact +-10 clamp witness act_fused strict memcmp==0");

        auto out_fused = moe::combine(wplan, act_fused, ids, scores, true);
        auto out_ref = stock_ref(wplan, x, ids, scores);
        check(memcmp_equal(out_fused, out_ref),
              "A3b decode MoE exact +-10 clamp witness strict memcmp==0");
    }

    uint64_t mem_bytes = 0;
    size_t mem_size = sizeof(mem_bytes);
    const bool large_host = sysctlbyname("hw.memsize", &mem_bytes, &mem_size, nullptr, 0) == 0 &&
                            mem_bytes >= (uint64_t{48} << 30);

    for (size_t ci = 0; ci < cfgs.size(); ++ci) {
        const auto& c = cfgs[ci];
        mx::synchronize();
        mx::clear_cache();
        const uint64_t base_seed = 7000 + ci * 100;
        auto gw = packed({kExperts, moe::intermediate}, moe::width, c.rb, base_seed + 1, c.rg);
        auto uw = packed({kExperts, moe::intermediate}, moe::width, c.rb, base_seed + 3, c.rg);
        auto dw = packed({kExperts, moe::width}, moe::intermediate, c.db, base_seed + 5, c.dg);
        auto sgw = packed({moe::intermediate}, moe::width, c.sb, base_seed + 7, c.sg);
        auto suw = packed({moe::intermediate}, moe::width, c.sb, base_seed + 9, c.sg);
        auto sdw = packed({moe::width}, moe::intermediate, c.sdb, base_seed + 11, c.sdg);
        const moe::Plan plan{
            proj(gw), proj(uw), proj(dw), proj(sgw), proj(suw), proj(sdw),
            c.rg, c.sg, nullptr, nullptr, c.rb, c.db, c.dg, c.sb, c.sdb, c.sdg,
        };

        // 1. Bitwise parity against stock at widths 1 through 4.
        for (int W : {1, 2, 3, 4}) {
            auto x = normal({W, moe::width}, base_seed + 20 + W, 0.5f);
            std::vector<uint32_t> idv(W * moe::top_k);
            std::vector<float> scv(W * moe::top_k);
            for (int r = 0; r < W; ++r) {
                for (int k = 0; k < moe::top_k; ++k) {
                    idv[r * moe::top_k + k] = (r * 3 + k * 2) % kExperts;
                    scv[r * moe::top_k + k] = 0.25f + 0.03f * float(k);
                }
            }
            Array ids(idv.data(), {W, moe::top_k}, mx::uint32);
            Array scores(scv.data(), {W, moe::top_k}, mx::float32);
            mx::eval(x, ids, scores);
            auto ref = stock_ref(plan, x, ids, scores);
            auto act = moe::activate(plan, x, ids, true);
            auto fused = moe::combine(plan, act, ids, scores, true);
            check(memcmp_equal(fused, ref),
                  std::string("A3b decode MoE 0-ULP memcmp ") + c.label + " W=" + std::to_string(W));
        }

        // 1b. v2_status probe on 5-bit mixed-group, 6-bit gate/up, and Q4_K_M configs
        if (c.probe_v2) {
            auto score_in_range = [&](const Array& x) {
                const int lanes = x.shape(0);
                std::vector<float> sig(static_cast<size_t>(lanes) * moe::experts, 0.01f);
                std::vector<float> biased(static_cast<size_t>(lanes) * moe::experts, -10.0f);
                for (int l = 0; l < lanes; ++l) {
                    for (int e = 0; e < kExperts; ++e) {
                        const float v = 0.45f + 0.02f * float((l * 5 + e) % kExperts);
                        sig[static_cast<size_t>(l) * moe::experts + e] = v;
                        biased[static_cast<size_t>(l) * moe::experts + e] = v + 1.0f;
                    }
                }
                Array s(sig.data(), {lanes, moe::experts}, mx::float32);
                Array b(biased.data(), {lanes, moe::experts}, mx::float32);
                return std::pair{s, b};
            };
            auto select_fn = [&](const Array& s, const Array& b) {
                auto r = vf::glm_router::select(s, b);
                return std::pair{r.ids, r.weights};
            };
            const auto& st = moe::v2_status(plan, score_in_range, select_fn);
            check(st.probed && st.down_rows4_exact && st.select_exact,
                  std::string("A3b decode MoE v2_status exact ") + c.label + " " + st.failure);
        }

        // 2. W=4 cross-row isolated extremes (+-10 clamp, -0.0, +0.0, sparse 0x7f7f, full 0x7f7f, +-inf, qNaN)
        {
            std::vector<uint32_t> idv(4 * moe::top_k);
            std::vector<float> scv(4 * moe::top_k);
            for (int r = 0; r < 4; ++r) {
                for (int k = 0; k < moe::top_k; ++k) {
                    idv[r * moe::top_k + k] = (r * 3 + k * 2) % kExperts;
                    scv[r * moe::top_k + k] = 0.25f + 0.02f * float(k);
                }
            }
            Array ids(idv.data(), {4, moe::top_k}, mx::uint32);
            Array scores(scv.data(), {4, moe::top_k}, mx::float32);
            auto base_x = normal({4, moe::width}, base_seed + 35, 0.4f);
            mx::eval(ids, scores, base_x);
            auto base_u16 = mx::contiguous(mx::view(base_x, mx::uint16));
            mx::eval(base_u16);
            const uint16_t* base_ptr = base_u16.data<uint16_t>();

            auto run_w4_case = [&](const char* tag, const std::vector<uint16_t>& row1_vals,
                                   bool strict_all_rows) {
                std::vector<uint16_t> raw(base_ptr, base_ptr + 4 * moe::width);
                std::copy(row1_vals.begin(), row1_vals.end(), raw.begin() + moe::width);
                auto x = mx::view(Array(raw.data(), {4, moe::width}, mx::uint16), mx::bfloat16);
                mx::eval(x);
                auto ref = stock_ref(plan, x, ids, scores);
                auto fused = moe::combine(plan, moe::activate(plan, x, ids, true), ids, scores, true);
                mx::eval(fused, ref);
                bool ok = true;
                for (int r : {0, 2, 3}) {
                    auto f_r = mx::slice(fused, {r, 0}, {r + 1, moe::width});
                    auto r_r = mx::slice(ref, {r, 0}, {r + 1, moe::width});
                    ok = ok && row_all_finite(fused, r) && memcmp_equal(f_r, r_r);
                }
                if (strict_all_rows) {
                    ok = ok && memcmp_equal(fused, ref);
                } else {
                    auto f_1 = mx::slice(fused, {1, 0}, {2, moe::width});
                    auto r_1 = mx::slice(ref, {1, 0}, {2, moe::width});
                    ok = ok && same_or_both_nan(f_1, r_1);
                }
                if (!ok) {
                    std::printf("  W=4 extreme mismatch %s %s\n", c.label, tag);
                }
                return ok;
            };

            bool ext_ok = true;
            ext_ok = ext_ok && run_w4_case("pos0", std::vector<uint16_t>(moe::width, 0x0000u), true);
            ext_ok = ext_ok && run_w4_case("neg0", std::vector<uint16_t>(moe::width, 0x8000u), true);
            // Sparse single-column BF16 max (0x7f7f) with strict memcmp==0
            {
                std::vector<uint16_t> sparse(moe::width, 0x0000u);
                sparse[17] = 0x7f7fu;
                ext_ok = ext_ok && run_w4_case("sparse_7f7f", sparse, true);
            }
            // Exact +-10 clamp witness row with strict memcmp==0
            {
                std::vector<uint16_t> clamp_row(moe::width, 0x4180u);
                for (int i = 0; i < moe::width; i += 2) {
                    clamp_row[i] = 0xc180u;
                }
                ext_ok = ext_ok && run_w4_case("clamp_pm10", clamp_row, true);
            }
            ext_ok = ext_ok && run_w4_case("full_7f7f", std::vector<uint16_t>(moe::width, 0x7f7fu), false);
            ext_ok = ext_ok && run_w4_case("pinf", std::vector<uint16_t>(moe::width, 0x7f80u), false);
            ext_ok = ext_ok && run_w4_case("ninf", std::vector<uint16_t>(moe::width, 0xff80u), false);
            ext_ok = ext_ok && run_w4_case("qnan", std::vector<uint16_t>(moe::width, 0x7fc0u), false);
            check(ext_ok, std::string("A3b decode MoE W=4 isolated extremes ") + c.label);
        }

        // 3. Non-contiguous column-strided unevaluated lazy mx::slice input with independent stock copy
        {
            auto make_lazy = [&]() {
                auto wide = mx::add(normal({4, moe::width * 2}, base_seed + 40, 0.4f),
                                    Array(0.01f, mx::bfloat16));
                return mx::slice(wide, {1, 0}, {3, moe::width * 2}, {1, 2});
            };
            auto lazy_fused = make_lazy();
            auto lazy_ref = make_lazy();
            check(!lazy_fused.is_available(),
                  std::string("A3b decode MoE strided lazy slice starts unevaluated ") + c.label);
            Array ids(std::vector<uint32_t>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}.data(),
                      {2, moe::top_k}, mx::uint32);
            Array scores(std::vector<float>(2 * moe::top_k, 0.3125f).data(), {2, moe::top_k}, mx::float32);
            mx::eval(ids, scores);
            auto fused = moe::combine(plan, moe::activate(plan, lazy_fused, ids, true), ids, scores, true);
            mx::eval(fused);
            check(!lazy_fused.flags().row_contiguous && lazy_fused.strides(1) == 2,
                  std::string("A3b decode MoE strided lazy slice stays non-contiguous ") + c.label);
            check(!lazy_ref.is_available(),
                  std::string("A3b decode MoE independent stock slice still unevaluated ") + c.label);
            auto ref = stock_ref(plan, lazy_ref, ids, scores);
            mx::eval(ref);
            check(!lazy_ref.flags().row_contiguous && lazy_ref.strides(1) == 2,
                  std::string("A3b decode MoE stock slice stays non-contiguous ") + c.label);
            check(memcmp_equal(fused, ref),
                  std::string("A3b decode MoE strided lazy slice 0-ULP memcmp ") + c.label);
        }

        // 4. Real physical qNaN buffer pool poisoning with hard pointer-reuse assertion
        if (ci == 0 || ci == 1) {
            auto x = normal({2, moe::width}, base_seed + 60, 0.5f);
            Array ids(std::vector<uint32_t>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}.data(),
                      {2, moe::top_k}, mx::uint32);
            Array scores(std::vector<float>(2 * moe::top_k, 0.3125f).data(), {2, moe::top_k}, mx::float32);
            mx::eval(x, ids, scores);
            auto ref = stock_ref(plan, x, ids, scores);
            mx::eval(ref);
            const size_t prev_limit = mx::set_cache_limit(uint64_t{256} << 20);
            mx::synchronize();
            mx::clear_cache();

            std::unordered_set<const void*> poisoned;
            {
                std::vector<uint16_t> host_act(
                    static_cast<size_t>(2) * (moe::top_k + 1) * moe::intermediate, uint16_t{0x7fc0u});
                std::vector<uint16_t> host_out(static_cast<size_t>(2) * moe::width, uint16_t{0x7fc0u});
                Array p_act(host_act.data(), {2, moe::top_k + 1, moe::intermediate}, mx::uint16);
                Array p_out(host_out.data(), {2, moe::width}, mx::uint16);
                mx::eval(p_act, p_out);
                mx::synchronize();
                poisoned.insert(p_act.data<void>());
                poisoned.insert(p_out.data<void>());
            }
            auto act = moe::activate(plan, x, ids, true);
            auto fused = moe::combine(plan, act, ids, scores, true);
            mx::eval(act, fused);
            mx::synchronize();
            const bool reused = poisoned.contains(fused.data<void>());
            std::printf("INFO A3b qNaN pool %s out_reused=%d act_reused=%d\n", c.label,
                        int(reused), int(poisoned.contains(act.data<void>())));
            check(reused, std::string("A3b decode MoE qNaN pool physical pointer reused ") + c.label);
            check(memcmp_equal(fused, ref),
                  std::string("A3b decode MoE qNaN pool poison 0-ULP ") + c.label);
            mx::synchronize();
            mx::clear_cache();
            mx::set_cache_limit(prev_limit);
        }
    }

    // 5. Direct make_plan() acceptance and single-condition rejection on full 288-expert shape
    if (large_host) {
        const std::string layer = glm::layer_name(4) + ".mlp";
        for (size_t ci = 0; ci < cfgs.size(); ++ci) {
            const auto& c = cfgs[ci];
            mx::synchronize();
            mx::clear_cache();
            Weights w;
            const auto set_proj = [&](const std::string& key, mx::Shape out, int k, int bits, int group) {
                auto wshape = out;
                wshape.push_back(k * bits / 32);
                auto gshape = out;
                gshape.push_back(k / group);
                auto wt = mx::zeros(wshape, mx::uint32);
                auto sc = mx::ones(gshape, mx::bfloat16);
                auto bi = mx::zeros(gshape, mx::bfloat16);
                mx::eval(wt, sc, bi);
                w.tensors.insert_or_assign(key + ".weight", std::move(wt));
                w.tensors.insert_or_assign(key + ".scales", std::move(sc));
                w.tensors.insert_or_assign(key + ".biases", std::move(bi));
                w.overrides.insert_or_assign(key, vf::Quant{group, bits});
            };
            set_proj(layer + ".switch_mlp.gate_proj", {moe::experts, moe::intermediate}, moe::width, c.rb, c.rg);
            set_proj(layer + ".switch_mlp.up_proj", {moe::experts, moe::intermediate}, moe::width, c.rb, c.rg);
            set_proj(layer + ".switch_mlp.down_proj", {moe::experts, moe::width}, moe::intermediate, c.db, c.dg);
            set_proj(layer + ".shared_experts.gate_proj", {moe::intermediate}, moe::width, c.sb, c.sg);
            set_proj(layer + ".shared_experts.up_proj", {moe::intermediate}, moe::width, c.sb, c.sg);
            set_proj(layer + ".shared_experts.down_proj", {moe::width}, moe::intermediate, c.sdb, c.sdg);
            auto plan = moe::make_plan(w, layer);
            check(plan.has_value() && plan->routed_bits == c.rb && plan->routed_group == c.rg &&
                  plan->down_bits == c.db && plan->down_group == c.dg &&
                  plan->shared_bits == c.sb && plan->shared_group == c.sg &&
                  plan->shared_down_bits == c.sdb && plan->shared_down_group == c.sdg,
                  std::string("A3b make_plan accepts ") + c.label);

            // Single-condition negative mutations on the valid 288-expert weight set
            if (ci == 0) {
                set_proj(layer + ".switch_mlp.up_proj", {moe::experts, moe::intermediate}, moe::width, 6, 64);
                check(!moe::make_plan(w, layer).has_value(),
                      "A3b make_plan rejects mismatched up_proj bits with valid shapes");
                set_proj(layer + ".switch_mlp.up_proj", {moe::experts, moe::intermediate}, moe::width, c.rb, c.rg);

                set_proj(layer + ".switch_mlp.gate_proj", {moe::experts, moe::intermediate}, moe::width, 3, 64);
                set_proj(layer + ".switch_mlp.up_proj", {moe::experts, moe::intermediate}, moe::width, 3, 64);
                {
                    const auto mixed = moe::make_plan(w, layer);
                    check(mixed && mixed->routed_bits == 3 && mixed->down_bits == c.db,
                          "A3b make_plan accepts 3-bit gate/up with 4-bit down");
                }
                set_proj(layer + ".switch_mlp.gate_proj", {moe::experts, moe::intermediate}, moe::width, c.rb, c.rg);
                set_proj(layer + ".switch_mlp.up_proj", {moe::experts, moe::intermediate}, moe::width, c.rb, c.rg);

                set_proj(layer + ".switch_mlp.down_proj", {moe::experts, moe::width}, moe::intermediate, 4, 16);
                check(!moe::make_plan(w, layer).has_value(),
                      "A3b make_plan rejects unsupported group 16 with valid shapes");
                set_proj(layer + ".switch_mlp.down_proj", {moe::experts, moe::width}, moe::intermediate, c.db, c.dg);

                auto saved_wt = w.tensors.at(layer + ".shared_experts.down_proj.weight");
                w.tensors.erase(layer + ".shared_experts.down_proj.weight");
                check(!moe::make_plan(w, layer).has_value(),
                      "A3b make_plan rejects missing .weight with valid shapes");
                w.tensors.emplace(layer + ".shared_experts.down_proj.weight", std::move(saved_wt));
                check(moe::make_plan(w, layer).has_value(),
                      "A3b make_plan accepts restored 288-expert weights");
            }
        }
        mx::synchronize();
        mx::clear_cache();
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
                                        true, 1, true));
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
}

// ---------------------------------------------------------------- A5 batched sparse MLA
void mla_sparse_batch() {
    using namespace glm;
    namespace sdpa = vf::glm_mla_decode_sdpa;

    // 1. Standard !packed weights: W in {2, 3, 4} x rows_per_lane=1 (batch_mla) x heterogeneous
    //    long past {2049, 4096, 16385, 32768}, plus mixed short+long {512, 4096, 8192, 2048}.
    {
        Weights w;
        w.defaults = {64, 4};
        const auto prefix = layer_name(3) + ".self_attn.";
        constexpr int q_rank = 1536;
        insert(w, prefix + "q_a_proj", q_rank, hidden, 4, 2001);
        insert(w, prefix + "q_b_proj", heads * q_dim, q_rank, 4, 2003);
        insert(w, prefix + "kv_a_proj_with_mqa", rank, hidden, 4, 2005);
        insert(w, prefix + "kv_b_proj", heads * 2 * q_dim, rank, 4, 2007);
        insert(w, prefix + "o_proj", hidden, heads * q_dim, 4, 2009);
        insert(w, prefix + "indexer.wk", index_dim, hidden, 8, 2011);
        insert(w, prefix + "indexer.wq_b", index_heads * index_dim, q_rank, 4, 2013);
        insert(w, prefix + "indexer.weights_proj", index_heads, hidden, 8, 2015);
        w.tensors.emplace(prefix + "q_a_layernorm.weight", normal({q_rank}, 2020, 0.1f));
        w.tensors.emplace(prefix + "kv_a_layernorm.weight", normal({rank}, 2021, 0.1f));
        w.tensors.emplace(prefix + "indexer.k_norm.weight", normal({index_dim}, 2022, 0.1f));
        w.tensors.emplace(prefix + "indexer.k_norm.bias", normal({index_dim}, 2023, 0.1f));
        w.tensors.emplace(prefix + "indexer.index_kpool_compress_gate",
                          normal({index_dim, hidden}, 2024, 0.02f));
        w.tensors.emplace(prefix + "indexer.index_kpool_compress_ape",
                          normal({pool_width, index_dim}, 2025, 0.1f));
        for (const auto& [name, value] : w.tensors) {
            mx::eval(value);
        }

        auto seed_mla = [](int pos, uint64_t seed) {
            Cache c(pos + 16);
            c.latent.append(normal({pos, rank}, seed, 0.2f));
            const int pools = pos / pool_width;
            if (pools > 0) {
                c.pools.append(normal({pools, index_dim}, seed + 1, 0.2f));
            }
            if (const int tail = pos % pool_width) {
                c.keys_tail = normal({tail, index_dim}, seed + 2, 0.2f);
                c.gate_tail = normal({tail, index_dim}, seed + 3, 0.2f);
            }
            std::vector<Array> roots;
            retain_cache(c, roots, nullptr);
            mx::eval(std::move(roots));
            return c;
        };

        const std::array<int, 4> het_pasts{2049, 4096, 16385, 32768};
        for (int width : {2, 3, 4}) {
            Parameters batch_params, lane_params;
            std::vector<std::vector<Cache>> batch_caches(width), lane_caches(width);
            for (int r = 0; r < width; ++r) {
                for (int l = 0; l < 4; ++l) {
                    batch_caches[r].emplace_back(het_pasts[r] + 16);
                    lane_caches[r].emplace_back(het_pasts[r] + 16);
                }
                batch_caches[r][3] = seed_mla(het_pasts[r], 2100 + 32 * width + 8 * r);
                lane_caches[r][3] = seed_mla(het_pasts[r], 2100 + 32 * width + 8 * r);
            }
            const auto x = normal({width, hidden}, 2200 + width, 0.5f);
            mx::eval(x);
            vf::glm_schedule::Decode decode(1 | 8 | 32 | 64, 8);
            std::vector<std::span<Cache>> spans;
            for (auto& lane : batch_caches) {
                spans.emplace_back(lane);
            }
            const auto sel_before = fast_select_counts.batch_calls;
            const auto sdpa_before = sdpa::counts.batch_calls;
            const auto batched = batch_mla(w, batch_params, 3, x, {spans.data(), spans.size()}, decode);
            std::vector<Array> rows;
            for (int r = 0; r < width; ++r) {
                rows.push_back(glm::mla(w, lane_params, 3, row_slice(x, r, r + 1), lane_caches[r][3],
                                        true, 1, true));
            }
            const auto serial = mx::concatenate(rows, 0);
            mx::eval(batched, serial);
            check(fast_select_counts.batch_calls == sel_before + 1 &&
                      sdpa::counts.batch_calls == sdpa_before + 1,
                  "A5 batch_mla W=" + std::to_string(width) +
                      " heterogeneous long past hit select+sdpa batch kernels (+1)");
            check(memcmp_equal(batched, serial),
                  "A5 batch_mla W=" + std::to_string(width) +
                      " heterogeneous long past {2049,4096,16385,32768} 0-ULP");
        }

        // Mixed short+long: contiguous {512, 4096, 8192, 2048} and non-contiguous {4096, 512, 8192, 1024}.
        for (const std::array<int, 4>& mixed_pasts : {
                 std::array<int, 4>{512, 4096, 8192, 2048},
                 std::array<int, 4>{4096, 512, 8192, 1024},
             }) {
            Parameters batch_params, lane_params;
            std::vector<std::vector<Cache>> batch_caches(4), lane_caches(4);
            for (int r = 0; r < 4; ++r) {
                for (int l = 0; l < 4; ++l) {
                    batch_caches[r].emplace_back(mixed_pasts[r] + 16);
                    lane_caches[r].emplace_back(mixed_pasts[r] + 16);
                }
                batch_caches[r][3] = seed_mla(mixed_pasts[r], 2300 + 8 * r + mixed_pasts[0]);
                lane_caches[r][3] = seed_mla(mixed_pasts[r], 2300 + 8 * r + mixed_pasts[0]);
            }
            const auto x = normal({4, hidden}, 2350 + mixed_pasts[0], 0.5f);
            mx::eval(x);
            vf::glm_schedule::Decode decode(1 | 8 | 32 | 64, 8);
            std::vector<std::span<Cache>> spans;
            for (auto& lane : batch_caches) {
                spans.emplace_back(lane);
            }
            const auto sel_before = fast_select_counts.batch_calls;
            const auto sdpa_before = sdpa::counts.batch_calls;
            const auto mixed_before = mla_mixed_sparse_batch_calls;
            const auto pool_before = append_pools_batch_hits.load();
            const auto batched = batch_mla(w, batch_params, 3, x, {spans.data(), spans.size()}, decode);
            std::vector<Array> rows;
            for (int r = 0; r < 4; ++r) {
                rows.push_back(glm::mla(w, lane_params, 3, row_slice(x, r, r + 1), lane_caches[r][3],
                                        true, 1, true));
            }
            const auto serial = mx::concatenate(rows, 0);
            mx::eval(batched, serial);
            check(fast_select_counts.batch_calls == sel_before + 1 &&
                      sdpa::counts.batch_calls == sdpa_before + 1 &&
                      mla_mixed_sparse_batch_calls == mixed_before + 1 &&
                      append_pools_batch_hits.load() == pool_before + 1,
                  "A5 batch_mla mixed short+long batches sparse subset + append_pools_lanes (+1)");
            check(memcmp_equal(batched, serial),
                  "A5 batch_mla mixed short+long 0-ULP");
            for (int r = 0; r < 4; ++r) {
                check(memcmp_equal(batch_caches[r][3].pools.active(),
                                   lane_caches[r][3].pools.active()),
                      "A5 batch_mla mixed short+long pools 0-ULP lane=" + std::to_string(r));
            }
        }
    }

    // 2. Direct select_decode_batch + sdpa::run_batch across W={2,3,4} x rows_per_lane={1,2}
    //    x heterogeneous past={2049,4096,16385,32768} (BF16 and FP32 banks).
    {
        const std::array<int, 4> het_pasts{2049, 4096, 16385, 32768};
        for (int width : {2, 3, 4}) {
            for (int rpl : {1, 2}) {
                for (bool fp32_bank : {false, true}) {
                    const int total_rows = width * rpl;
                    const auto iq = normal({total_rows, index_heads, index_dim},
                                           2400 + 100 * width + 10 * rpl + fp32_bank, 0.5f);
                    const auto iw = normal({total_rows, index_heads},
                                           2450 + 100 * width + 10 * rpl + fp32_bank, 0.5f);
                    const auto q = normal({total_rows, heads, rank},
                                          2500 + 100 * width + 10 * rpl + fp32_bank, 0.5f);
                    std::vector<Array> bank_vec, latent_vec;
                    std::vector<const Array*> bank_ptrs, latent_ptrs;
                    std::vector<int> pasts, contexts;
                    for (int l = 0; l < width; ++l) {
                        const int past = het_pasts[l];
                        const int ctx = past + rpl;
                        const int pools = ctx / pool_width;
                        pasts.push_back(past);
                        contexts.push_back(ctx);
                        bank_vec.push_back(normal({pools, index_dim}, 2600 + 17 * l + width, 0.5f,
                                                  fp32_bank ? mx::float32 : mx::bfloat16));
                        latent_vec.push_back(normal({ctx, rank}, 2700 + 17 * l + width, 0.25f));
                    }
                    for (int l = 0; l < width; ++l) {
                        mx::eval(bank_vec[l], latent_vec[l]);
                        bank_ptrs.push_back(&bank_vec[l]);
                        latent_ptrs.push_back(&latent_vec[l]);
                    }
                    mx::eval(iq, iw, q);
                    const auto sel_before = fast_select_counts.batch_calls;
                    const auto sdpa_before = sdpa::counts.batch_calls;
                    auto batch_ids = select_decode_batch(iq, iw, bank_ptrs, pasts, contexts, rpl);
                    check(batch_ids.has_value() && fast_select_counts.batch_calls == sel_before + 1,
                          "A5 select_decode_batch W=" + std::to_string(width) + " rpl=" +
                              std::to_string(rpl) + (fp32_bank ? " fp32" : " bf16") + " hit (+1)");
                    auto batch_out = sdpa::run_batch(q, latent_ptrs, *batch_ids, rpl);
                    check(sdpa::counts.batch_calls == sdpa_before + 1,
                          "A5 sdpa::run_batch W=" + std::to_string(width) + " rpl=" +
                              std::to_string(rpl) + (fp32_bank ? " fp32" : " bf16") + " hit (+1)");

                    std::vector<Array> ref_ids_parts, ref_out_parts;
                    for (int l = 0; l < width; ++l) {
                        const int r0 = l * rpl;
                        const int r1 = r0 + rpl;
                        auto ids_l = select_decode(
                            mx::slice(iq, {r0, 0, 0}, {r1, index_heads, index_dim}),
                            row_slice(iw, r0, r1), bank_vec[l], pasts[l], rpl, contexts[l]);
                        ref_out_parts.push_back(sdpa::run(
                            mx::slice(q, {r0, 0, 0}, {r1, heads, rank}), latent_vec[l], ids_l));
                        ref_ids_parts.push_back(std::move(ids_l));
                    }
                    auto ref_ids = mx::concatenate(std::move(ref_ids_parts), 0);
                    auto ref_out = mx::concatenate(std::move(ref_out_parts), 0);
                    mx::eval(*batch_ids, batch_out, ref_ids, ref_out);
                    check(memcmp_equal(*batch_ids, ref_ids) && memcmp_equal(batch_out, ref_out),
                          "A5 direct batch W=" + std::to_string(width) + " rpl=" +
                              std::to_string(rpl) + (fp32_bank ? " fp32" : " bf16") + " 0-ULP");
                }
            }
        }
    }

    // 3. 1D flat slice offset()==4u && row_contiguous && uintptr_t%16u==4u + batch counter +1
    //    + ENV=0 stock 0-ULP parity.
    {
        auto make_offset4_bf16 = [](const mx::Shape& shape, uint64_t seed) {
            int total = 1;
            for (int d : shape) total *= d;
            auto flat = normal({total + 4}, seed, 0.4f, mx::bfloat16);
            mx::eval(flat);
            auto view = mx::reshape(mx::slice(flat, {2}, {2 + total}), shape);
            mx::eval(view);
            mx::synchronize();
            const uintptr_t addr = reinterpret_cast<uintptr_t>(view.data<void>());
            check(view.flags().row_contiguous && view.offset() == 4u && (addr % 16u) == 4u,
                  "A5 1D slice offset()==4u && row_contiguous && uintptr_t%16==4");
            return view;
        };

        constexpr int width = 4;
        constexpr int rpl = 2;
        const std::array<int, width> pasts{2049, 2100, 2200, 2300};
        std::array<int, width> contexts{};
        auto iq = make_offset4_bf16({width * rpl, index_heads, index_dim}, 2801);
        auto iw = make_offset4_bf16({width * rpl, index_heads}, 2802);
        auto q = make_offset4_bf16({width * rpl, heads, rank}, 2803);
        std::vector<Array> bank_vec, latent_vec;
        std::array<const Array*, width> bank_ptrs{}, latent_ptrs{};
        for (int l = 0; l < width; ++l) {
            contexts[l] = pasts[l] + rpl;
            const int pools = contexts[l] / pool_width;
            bank_vec.push_back(make_offset4_bf16({pools, index_dim}, 2810 + l));
            latent_vec.push_back(make_offset4_bf16({contexts[l], rank}, 2820 + l));
        }
        for (int l = 0; l < width; ++l) {
            bank_ptrs[l] = &bank_vec[l];
            latent_ptrs[l] = &latent_vec[l];
        }

        const auto sel_before = fast_select_counts.batch_calls;
        const auto sdpa_before = sdpa::counts.batch_calls;
        auto batch_ids = select_decode_batch(iq, iw, bank_ptrs, pasts, contexts, rpl);
        check(batch_ids.has_value() && fast_select_counts.batch_calls == sel_before + 1,
              "A5 offset()==4u select_decode_batch hit (+1)");
        auto batch_out = sdpa::run_batch(q, latent_ptrs, *batch_ids, rpl);
        check(sdpa::counts.batch_calls == sdpa_before + 1,
              "A5 offset()==4u sdpa::run_batch hit (+1)");
        mx::eval(*batch_ids, batch_out);

        // ENV=0 batch ablation vs per-lane fast path: strict 0-ULP and batch_calls +0.
        struct EnvGuard {
            ~EnvGuard() {
                unsetenv("VESPERFORGE_GLM_BATCH_SPARSE_SELECT");
                unsetenv("VESPERFORGE_GLM_BATCH_MLA_DECODE_SDPA");
                unsetenv("VESPERFORGE_GLM_FAST_SELECT");
                unsetenv("VESPERFORGE_GLM_MLA_DECODE_SDPA");
            }
        } env_guard;

        setenv("VESPERFORGE_GLM_BATCH_SPARSE_SELECT", "0", 1);
        setenv("VESPERFORGE_GLM_BATCH_MLA_DECODE_SDPA", "0", 1);
        const auto sel_off = fast_select_counts.batch_calls;
        const auto sdpa_off = sdpa::counts.batch_calls;
        check(!select_decode_batch(iq, iw, bank_ptrs, pasts, contexts, rpl).has_value() &&
                  fast_select_counts.batch_calls == sel_off,
              "A5 VESPERFORGE_GLM_BATCH_SPARSE_SELECT=0 disables batch select");
        auto per_lane_out = sdpa::run_batch(q, latent_ptrs, *batch_ids, rpl);
        mx::eval(per_lane_out);
        check(sdpa::counts.batch_calls == sdpa_off && memcmp_equal(batch_out, per_lane_out),
              "A5 offset()==4u VESPERFORGE_GLM_BATCH_MLA_DECODE_SDPA=0 matches 0-ULP");

        // Stock ENV=0 (VESPERFORGE_GLM_FAST_SELECT=0 and VESPERFORGE_GLM_MLA_DECODE_SDPA=0).
        unsetenv("VESPERFORGE_GLM_BATCH_SPARSE_SELECT");
        unsetenv("VESPERFORGE_GLM_BATCH_MLA_DECODE_SDPA");
        setenv("VESPERFORGE_GLM_FAST_SELECT", "0", 1);
        setenv("VESPERFORGE_GLM_MLA_DECODE_SDPA", "0", 1);
        const auto sel_stock_cnt = fast_select_counts.batch_calls;
        const auto sdpa_stock_cnt = sdpa::counts.batch_calls;
        check(!select_decode_batch(iq, iw, bank_ptrs, pasts, contexts, rpl).has_value() &&
                  fast_select_counts.batch_calls == sel_stock_cnt,
              "A5 VESPERFORGE_GLM_FAST_SELECT=0 returns nullopt with batch_calls +0");
        std::vector<Array> stock_ids_parts, stock_sdpa_parts;
        for (int l = 0; l < width; ++l) {
            const int r0 = l * rpl;
            const int r1 = r0 + rpl;
            auto s_ids = select(mx::slice(iq, {r0, 0, 0}, {r1, index_heads, index_dim}),
                                row_slice(iw, r0, r1), fp32(bank_vec[l]), pasts[l], rpl, contexts[l]);
            stock_sdpa_parts.push_back(sdpa::stock(
                mx::slice(q, {r0, 0, 0}, {r1, heads, rank}), latent_vec[l],
                mx::slice(*batch_ids, {r0, 0}, {r1, batch_ids->shape(1)})));
            stock_ids_parts.push_back(std::move(s_ids));
        }
        auto stock_ids = mx::concatenate(std::move(stock_ids_parts), 0);
        auto env0_sdpa_out = sdpa::run_batch(q, latent_ptrs, *batch_ids, rpl);
        auto stock_sdpa_ref = mx::concatenate(std::move(stock_sdpa_parts), 0);
        mx::eval(stock_ids, env0_sdpa_out, stock_sdpa_ref);
        check(memcmp_equal(*batch_ids, stock_ids),
              "A5 offset()==4u select_decode_batch matches stock select 0-ULP");
        check(sdpa::counts.batch_calls == sdpa_stock_cnt &&
                  memcmp_equal(env0_sdpa_out, stock_sdpa_ref),
              "A5 offset()==4u VESPERFORGE_GLM_MLA_DECODE_SDPA=0 matches stock SDPA 0-ULP");
    }

    // 4. qNaN / +-Inf row isolation, empty inputs, W=1 untouched, and CPU negative fallback.
    {
        constexpr int width = 4;
        constexpr int rpl = 1;
        const std::array<int, width> pasts{2052, 2060, 2068, 2076};
        const std::array<int, width> contexts{2053, 2061, 2069, 2077};
        auto iq_base = normal({width, index_heads, index_dim}, 2901, 0.5f);
        auto iw_base = normal({width, index_heads}, 2902, 0.5f);
        auto q_base = normal({width, heads, rank}, 2903, 0.5f);
        // Inject qNaN in lane 1 and +Inf/-Inf in lane 2; keep lanes 0 and 3 healthy finite.
        auto iq_poison = mx::slice_update(
            iq_base, mx::full({1, index_heads, index_dim}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16),
            {1, 0, 0}, {2, index_heads, index_dim});
        iq_poison = mx::slice_update(
            iq_poison, mx::full({1, index_heads, index_dim}, std::numeric_limits<float>::infinity(), mx::bfloat16),
            {2, 0, 0}, {3, index_heads, index_dim});
        auto iw_poison = mx::slice_update(
            iw_base, mx::full({1, index_heads}, -std::numeric_limits<float>::infinity(), mx::bfloat16),
            {2, 0}, {3, index_heads});
        auto q_poison = mx::slice_update(
            q_base, mx::full({1, heads, rank}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16),
            {1, 0, 0}, {2, heads, rank});
        q_poison = mx::slice_update(
            q_poison, mx::full({1, heads, rank}, std::numeric_limits<float>::infinity(), mx::bfloat16),
            {2, 0, 0}, {3, heads, rank});
        std::vector<Array> bank_vec, latent_vec;
        std::array<const Array*, width> bank_ptrs{}, latent_ptrs{};
        for (int l = 0; l < width; ++l) {
            bank_vec.push_back(normal({contexts[l] / pool_width, index_dim}, 2910 + l, 0.5f));
            latent_vec.push_back(normal({contexts[l], rank}, 2920 + l, 0.25f));
            mx::eval(bank_vec[l], latent_vec[l]);
        }
        for (int l = 0; l < width; ++l) {
            bank_ptrs[l] = &bank_vec[l];
            latent_ptrs[l] = &latent_vec[l];
        }
        mx::eval(iq_poison, iw_poison, q_poison);
        auto b_ids = select_decode_batch(iq_poison, iw_poison, bank_ptrs, pasts, contexts, rpl);
        check(b_ids.has_value(), "A5 qNaN/+-Inf select_decode_batch succeeded");
        auto b_out = sdpa::run_batch(q_poison, latent_ptrs, *b_ids, rpl);
        mx::eval(*b_ids, b_out);
        bool isolated_ok = true;
        for (int l = 0; l < width; ++l) {
            auto r_ids = select_decode(
                mx::slice(iq_poison, {l, 0, 0}, {l + 1, index_heads, index_dim}),
                row_slice(iw_poison, l, l + 1), bank_vec[l], pasts[l], 1, contexts[l]);
            auto r_out = sdpa::run(
                mx::slice(q_poison, {l, 0, 0}, {l + 1, heads, rank}), latent_vec[l], r_ids);
            mx::eval(r_ids, r_out);
            auto b_ids_l = mx::slice(*b_ids, {l, 0}, {l + 1, b_ids->shape(1)});
            auto b_out_l = mx::slice(b_out, {l, 0, 0}, {l + 1, heads, rank});
            isolated_ok = isolated_ok && memcmp_equal(b_ids_l, r_ids);
            if (l == 0 || l == 3) {
                auto bf = mx::astype(b_out_l, mx::float32);
                mx::eval(bf);
                isolated_ok = isolated_ok && mx::all(mx::isfinite(bf)).item<bool>() &&
                    memcmp_equal(b_out_l, r_out);
            } else {
                isolated_ok = isolated_ok && same_or_both_nan(b_out_l, r_out);
            }
        }
        check(isolated_ok, "A5 qNaN/+-Inf row isolation healthy lanes finite and 0-ULP");

        // Empty input negative cases & W=1 untouched.
        const auto sel_neg = fast_select_counts.batch_calls;
        const auto sdpa_neg = sdpa::counts.batch_calls;
        auto empty_iq = mx::zeros({0, index_heads, index_dim}, mx::bfloat16);
        auto empty_iw = mx::zeros({0, index_heads}, mx::bfloat16);
        auto empty_q = mx::zeros({0, heads, rank}, mx::bfloat16);
        auto empty_ids = mx::zeros({0, pool_budget * pool_width + 3}, mx::int32);
        std::span<const Array* const> empty_ptrs;
        std::span<const int> empty_ints;
        check(!select_decode_batch(empty_iq, empty_iw, empty_ptrs, empty_ints, empty_ints, 0).has_value(),
              "A5 empty select_decode_batch returns nullopt");
        auto empty_out = sdpa::run_batch(empty_q, empty_ptrs, empty_ids, 0);
        mx::eval(empty_out);
        check(empty_out.shape() == mx::Shape{0, heads, rank}, "A5 empty sdpa::run_batch returns {0,64,512}");
        const std::array<const Array*, 1> single_bank{&bank_vec[0]};
        const std::array<const Array*, 1> single_lat{&latent_vec[0]};
        const std::array<int, 1> single_past{pasts[0]};
        const std::array<int, 1> single_ctx{contexts[0]};
        auto iq1 = mx::slice(iq_base, {0, 0, 0}, {1, index_heads, index_dim});
        auto iw1 = row_slice(iw_base, 0, 1);
        auto q1 = mx::slice(q_base, {0, 0, 0}, {1, heads, rank});
        check(!select_decode_batch(iq1, iw1, single_bank, single_past, single_ctx, 1).has_value(),
              "A5 W=1 select_decode_batch returns nullopt (W=1 untouched)");
        auto w1_out = sdpa::run_batch(q1, single_lat, mx::slice(*b_ids, {0, 0}, {1, b_ids->shape(1)}), 1);
        mx::eval(w1_out);
        check(fast_select_counts.batch_calls == sel_neg && sdpa::counts.batch_calls == sdpa_neg,
              "A5 empty and W=1 negative cases record zero batch_calls");

        // CPU device negative fallback.
        {
            struct DeviceGuard {
                mx::Device saved = mx::default_device();
                ~DeviceGuard() { mx::set_default_device(saved); }
            } dg;
            mx::set_default_device(mx::Device::cpu);
            const auto sel_cpu = fast_select_counts.batch_calls;
            const auto sdpa_cpu = sdpa::counts.batch_calls;
            auto cpu_sel = select_decode_batch(
                mx::slice(iq_base, {0, 0, 0}, {2, index_heads, index_dim}),
                row_slice(iw_base, 0, 2),
                std::span<const Array* const>(bank_ptrs.data(), 2),
                std::span<const int>(pasts.data(), 2),
                std::span<const int>(contexts.data(), 2), 1);
            auto cpu_out = sdpa::run_batch(
                mx::slice(q_base, {0, 0, 0}, {2, heads, rank}),
                std::span<const Array* const>(latent_ptrs.data(), 2),
                mx::slice(*b_ids, {0, 0}, {2, b_ids->shape(1)}), 1);
            mx::eval(cpu_out);
            auto cpu_f = mx::astype(cpu_out, mx::float32);
            mx::eval(cpu_f);
            check(!cpu_sel.has_value() && fast_select_counts.batch_calls == sel_cpu &&
                      sdpa::counts.batch_calls == sdpa_cpu &&
                      cpu_out.shape() == mx::Shape{2, heads, rank} &&
                      mx::all(mx::isfinite(cpu_f)).item<bool>(),
                  "A5 CPU device negative fallback returns nullopt/stock with zero batch_calls");
        }
    }
}

void bench_sparse_mla_batch() {
    using namespace glm;
    namespace sdpa = vf::glm_mla_decode_sdpa;
    constexpr int width = 4;
    constexpr int sparse_layers = 12;

    struct Case {
        const char* label;
        std::array<int, width> pasts;
        int rpl;
    };
    const std::array cases{
        Case{"12L past=32768..65536 W=4 rpl=1", {32768, 40960, 49152, 65536}, 1},
        Case{"12L past=32768..65536 W=4 rpl=2", {32768, 40960, 49152, 65536}, 2},
        Case{"12L past=65536 W=4 rpl=1", {65536, 65536, 65536, 65536}, 1},
    };

    for (const auto& c : cases) {
        mx::synchronize();
        mx::clear_cache();
        const int total_rows = width * c.rpl;
        std::array<int, width> contexts{};
        for (int l = 0; l < width; ++l) {
            contexts[l] = c.pasts[l] + c.rpl;
        }
        std::vector<std::vector<Array>> bank_vecs(sparse_layers), latent_vecs(sparse_layers);
        std::vector<std::array<const Array*, width>> bank_ptrs(sparse_layers), latent_ptrs(sparse_layers);
        std::vector<Array> iqs, iws, qs;
        for (int layer = 0; layer < sparse_layers; ++layer) {
            for (int l = 0; l < width; ++l) {
                bank_vecs[layer].push_back(
                    normal({contexts[l] / pool_width, index_dim}, 9100 + 16 * layer + l, 0.3f));
                latent_vecs[layer].push_back(
                    normal({contexts[l], rank}, 9200 + 16 * layer + l, 0.2f));
                mx::eval(bank_vecs[layer].back(), latent_vecs[layer].back());
            }
            for (int l = 0; l < width; ++l) {
                bank_ptrs[layer][l] = &bank_vecs[layer][l];
                latent_ptrs[layer][l] = &latent_vecs[layer][l];
            }
            iqs.push_back(normal({total_rows, index_heads, index_dim}, 9300 + layer, 0.3f));
            iws.push_back(normal({total_rows, index_heads}, 9400 + layer, 0.3f));
            qs.push_back(normal({total_rows, heads, rank}, 9500 + layer, 0.3f));
            mx::eval(iqs.back(), iws.back(), qs.back());
        }

        auto run_per_lane = [&] {
            std::vector<Array> outs;
            outs.reserve(sparse_layers);
            for (int layer = 0; layer < sparse_layers; ++layer) {
                std::vector<Array> lane_outs;
                lane_outs.reserve(width);
                for (int l = 0; l < width; ++l) {
                    const int r0 = l * c.rpl;
                    const int r1 = r0 + c.rpl;
                    auto ids = select_decode(
                        mx::slice(iqs[layer], {r0, 0, 0}, {r1, index_heads, index_dim}),
                        row_slice(iws[layer], r0, r1), bank_vecs[layer][l], c.pasts[l], c.rpl,
                        contexts[l]);
                    lane_outs.push_back(sdpa::run(
                        mx::slice(qs[layer], {r0, 0, 0}, {r1, heads, rank}),
                        latent_vecs[layer][l], ids));
                }
                outs.push_back(mx::concatenate(std::move(lane_outs), 0));
            }
            return outs;
        };

        auto run_batched = [&] {
            std::vector<Array> outs;
            outs.reserve(sparse_layers);
            for (int layer = 0; layer < sparse_layers; ++layer) {
                auto ids = select_decode_batch(iqs[layer], iws[layer], bank_ptrs[layer],
                                               c.pasts, contexts, c.rpl);
                if (!ids) {
                    throw std::runtime_error("select_decode_batch unexpectedly returned nullopt in bench");
                }
                outs.push_back(sdpa::run_batch(qs[layer], latent_ptrs[layer], *ids, c.rpl));
            }
            return outs;
        };

        // Warmup + verify 0-ULP before timing.
        {
            auto ref = run_per_lane();
            auto got = run_batched();
            mx::eval(ref);
            mx::eval(got);
            for (int layer = 0; layer < sparse_layers; ++layer) {
                if (!memcmp_equal(got[layer], ref[layer])) {
                    throw std::runtime_error(std::string("ABBA bench 0-ULP mismatch: ") + c.label);
                }
            }
            for (int w = 0; w < 3; ++w) {
                mx::eval(run_per_lane());
                mx::eval(run_batched());
            }
            mx::synchronize();
        }

        // Measure steady-state active VRAM before and after batched run.
        mx::synchronize();
        const size_t active_before = mx::get_active_memory();
        {
            auto tmp = run_batched();
            mx::eval(tmp);
            mx::synchronize();
        }
        const size_t active_after = mx::get_active_memory();

        // 8-round ABBA interleaved timing (16 A + 16 B samples).
        auto measure = [](const auto& fn) {
            const auto t0 = std::chrono::steady_clock::now();
            mx::eval(fn());
            mx::synchronize();
            return std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
        };
        std::vector<double> ta, tb;
        for (int round = 0; round < 8; ++round) {
            ta.push_back(measure(run_per_lane));
            tb.push_back(measure(run_batched));
            tb.push_back(measure(run_batched));
            ta.push_back(measure(run_per_lane));
        }
        std::sort(ta.begin(), ta.end());
        std::sort(tb.begin(), tb.end());
        const double med_a = 0.5 * (ta[ta.size() / 2 - 1] + ta[ta.size() / 2]);
        const double med_b = 0.5 * (tb[tb.size() / 2 - 1] + tb[tb.size() / 2]);
        const double speedup_pct = 100.0 * (med_a - med_b) / med_b;
        const double time_delta_pct = 100.0 * (med_b - med_a) / med_a;
        const int64_t vram_delta =
            static_cast<int64_t>(active_after) - static_cast<int64_t>(active_before);
        std::printf("ABBA %-34s per-lane %.3f ms  batched %.3f ms  time %+.1f%%  throughput %+.1f%%  dVRAM %+lld B\n",
                    c.label, med_a, med_b, time_delta_pct, speedup_pct,
                    static_cast<long long>(vram_delta));
        std::fflush(stdout);
    }
}

void w3_batch_routed_and_hc_mix() {
    namespace moe = vf::glm_decode_moe;
    namespace prof = vf::glm_decode_profile;

    // 1. Profile masks: W=3 enabled by default for routed MoE and hc_mix_batch, disabled via override;
    // shared_moe stays off at W=3 so shared experts use row_exact_qmv single-read.
    {
        precision::Context def_ctx;
        const precision::Scope def_scope(def_ctx);
        check(prof::allows(prof::routed_widths(), 3),
              "W3 profile routed_widths enables width 3 by default");
        check(prof::allows(prof::hc_mix_batch_widths(), 3),
              "W3 profile hc_mix_batch_widths enables width 3 by default");
        check(!prof::allows(prof::shared_moe_widths(), 3),
              "W3 profile shared_moe_widths keeps width 3 off by default");

        precision::Context off_ctx;
        off_ctx.routing.glm_batch_routed_moe = precision::Override::disabled;
        off_ctx.routing.glm_hc_mix_batch = precision::Override::disabled;
        const precision::Scope off_scope(off_ctx);
        check(!prof::allows(prof::routed_widths(), 3),
              "W3 profile routed_widths disables width 3 when overridden off");
        check(!prof::allows(prof::hc_mix_batch_widths(), 3),
              "W3 profile hc_mix_batch_widths disables width 3 when overridden off");
    }

    // Build synthetic W=3 weights for both batch_moe and batch_hyper.
    constexpr int kExperts = 16;
    Weights w;
    const std::string moe_name = glm::layer_name(3) + ".mlp";
    auto make_bank = [&](const std::string& base, mx::Shape out, int k, int bits, uint64_t seed) {
        auto p = packed(out, k, bits, seed, 64);
        w.tensors.emplace(base + ".weight", p[0]);
        w.tensors.emplace(base + ".scales", p[1]);
        w.tensors.emplace(base + ".biases", p[2]);
        w.overrides.emplace(base, vf::Quant{64, bits});
        return moe::Projection{p[0], p[1], p[2]};
    };
    const moe::Plan plan{
        make_bank(moe_name + ".switch_mlp.gate_proj", {kExperts, moe::intermediate}, moe::width, 4, 9101),
        make_bank(moe_name + ".switch_mlp.up_proj", {kExperts, moe::intermediate}, moe::width, 4, 9103),
        make_bank(moe_name + ".switch_mlp.down_proj", {kExperts, moe::width}, moe::intermediate, 4, 9105),
        make_bank(moe_name + ".shared_experts.gate_proj", {moe::intermediate}, moe::width, 8, 9107),
        make_bank(moe_name + ".shared_experts.up_proj", {moe::intermediate}, moe::width, 8, 9109),
        make_bank(moe_name + ".shared_experts.down_proj", {moe::width}, moe::intermediate, 8, 9111),
    };
    auto gate = normal({288, moe::width}, 9113, 0.02f);
    auto bias = mx::astype(
        mx::concatenate({mx::full({kExperts}, 4.f), mx::zeros({288 - kExperts})}, 0), mx::bfloat16);
    mx::eval(gate, bias);
    w.tensors.emplace(moe_name + ".gate.weight", gate);
    w.tensors.emplace(moe_name + ".gate.e_score_correction_bias", bias);

    const std::string hc_prefix = glm::layer_name(0) + ".hc_attn_";
    w.tensors.emplace(hc_prefix + "fn", normal({24, 16384}, 9121, 0.02f, mx::float32));
    w.tensors.emplace(hc_prefix + "scale", mx::astype(Array({0.6f, 0.8f, 1.1f}), mx::float32));
    w.tensors.emplace(hc_prefix + "base", normal({24}, 9122, 0.5f, mx::float32));
    const auto hc_norm =
        mx::astype(mx::add(normal({4096}, 9123, 0.1f, mx::float32), Array(1.f)), mx::bfloat16);
    mx::eval(w.tensors.at(hc_prefix + "fn"), w.tensors.at(hc_prefix + "scale"),
             w.tensors.at(hc_prefix + "base"), hc_norm);
    const auto hc_branch = [](const Array& h) {
        return mx::astype(mx::add(mx::multiply(mx::astype(h, mx::float32), Array(0.75f)), Array(0.01f)),
                          mx::bfloat16);
    };

    auto run_w3_moe = [&](const Array& x, bool enable_batched) {
        precision::Context ctx;
        ctx.routing.glm_batch_routed_moe =
            enable_batched ? precision::Override::automatic : precision::Override::disabled;
        const precision::Scope scope(ctx);
        std::vector<std::vector<glm::Cache>> lane_caches(3, std::vector<glm::Cache>(4));
        for (int r = 0; r < 3; ++r) {
            (void)lane_caches[r][3].decode_moe.plans.get(
                precision::current().effective(), [&] { return std::optional<moe::Plan>{plan}; });
        }
        std::array<std::span<glm::Cache>, 3> spans{lane_caches[0], lane_caches[1], lane_caches[2]};
        vf::glm_schedule::Decode decode(8 | 32, 8);
        return glm::batch_moe(w, moe_name, x, spans, 3, decode);
    };
    auto run_w3_hc = [&](const Array& residual, bool enable_batch_mix) {
        precision::Context ctx;
        ctx.routing.glm_decode_hc_v2 = precision::Override::disabled;
        ctx.routing.glm_hc_mix_batch =
            enable_batch_mix ? precision::Override::automatic : precision::Override::disabled;
        const precision::Scope scope(ctx);
        vf::glm_schedule::Decode decode(8 | 32, 8);
        return glm::batch_hyper(w, hc_prefix, residual, hc_norm, decode, hc_branch);
    };

    // 2. Default W=3 batch_moe and batch_hyper dispatch counters + 0-ULP vs disabled fallback.
    {
        const auto x3 = normal({3, moe::width}, 9130, 0.5f);
        mx::eval(x3);
        const auto bat_before = moe::counts.batched_layers[3];
        const auto sh_before = moe::counts.shared_layers[3];
        const auto v2_before = moe::v2_counts.layers[3];
        const auto sing_before = glm::batch_counts.routed_singleton_layers[3];
        const auto got = run_w3_moe(x3, true);
        mx::eval(got);
        check(moe::counts.batched_layers[3] == bat_before + 1 &&
                  moe::v2_counts.layers[3] == v2_before + 1 &&
                  moe::counts.shared_layers[3] == sh_before &&
                  glm::batch_counts.routed_singleton_layers[3] == sing_before,
              "W3 batch_moe default hits batched v2 routed path with separate shared expert");

        const auto bat_off_before = moe::counts.batched_layers[3];
        const auto sing_off_before = glm::batch_counts.routed_singleton_layers[3];
        const auto ref = run_w3_moe(x3, false);
        mx::eval(ref);
        check(moe::counts.batched_layers[3] == bat_off_before &&
                  glm::batch_counts.routed_singleton_layers[3] == sing_off_before + 3,
              "W3 batch_moe ENV=0 falls back to singleton with zero batched hits");
        check(memcmp_equal(got, ref), "W3 batch_moe default vs singleton strict 0-ULP");

        const auto res3 = normal({3, 4, 4096}, 9131, 0.5f);
        mx::eval(res3);
        const auto hc3_before = vf::glm_hc_mix::dispatches_by_width[3];
        const auto hc_got = run_w3_hc(res3, true);
        mx::eval(hc_got);
        check(vf::glm_hc_mix::dispatches_by_width[3] == hc3_before + 1,
              "W3 batch_hyper default hits tiled hc_mix_batch at width 3");

        const auto hc3_off_before = vf::glm_hc_mix::dispatches_by_width[3];
        const auto hc_ref = run_w3_hc(res3, false);
        mx::eval(hc_ref);
        check(vf::glm_hc_mix::dispatches_by_width[3] == hc3_off_before,
              "W3 batch_hyper ENV=0 falls back to per-lane with zero width-3 batch hits");
        check(memcmp_equal(hc_got, hc_ref), "W3 batch_hyper default vs per-lane strict 0-ULP");
    }

    // 2b. Wide batch decode (W=5 and W=8) routed MoE and hyper connection 0-ULP parity.
    for (const int wide : {5, 8}) {
        const auto xw = normal({wide, moe::width}, 9140u + static_cast<uint64_t>(wide), 0.5f);
        const auto resw = normal({wide, 4, 4096}, 9150u + static_cast<uint64_t>(wide), 0.5f);
        mx::eval(xw, resw);
        auto run_wide_moe = [&](bool enable_batched) {
            precision::Context ctx;
            ctx.routing.glm_batch_routed_moe =
                enable_batched ? precision::Override::automatic : precision::Override::disabled;
            const precision::Scope scope(ctx);
            std::vector<std::vector<glm::Cache>> lane_caches(
                static_cast<size_t>(wide), std::vector<glm::Cache>(4));
            std::vector<std::span<glm::Cache>> spans;
            spans.reserve(static_cast<size_t>(wide));
            for (int r = 0; r < wide; ++r) {
                (void)lane_caches[static_cast<size_t>(r)][3].decode_moe.plans.get(
                    precision::current().effective(),
                    [&] { return std::optional<moe::Plan>{plan}; });
                spans.emplace_back(lane_caches[static_cast<size_t>(r)]);
            }
            vf::glm_schedule::Decode decode(8 | 32, 8);
            return glm::batch_moe(w, moe_name, xw, spans, 3, decode);
        };
        const auto moe_got = run_wide_moe(true);
        const auto moe_ref = run_wide_moe(false);
        mx::eval(moe_got, moe_ref);
        check(memcmp_equal(moe_got, moe_ref),
              "W" + std::to_string(wide) + " batch_moe default vs singleton strict 0-ULP");

        auto run_wide_hc = [&](bool enable_batch_mix) {
            precision::Context ctx;
            ctx.routing.glm_decode_hc_v2 = precision::Override::disabled;
            ctx.routing.glm_hc_mix_batch =
                enable_batch_mix ? precision::Override::automatic : precision::Override::disabled;
            const precision::Scope scope(ctx);
            vf::glm_schedule::Decode decode(8 | 32, 8);
            return glm::batch_hyper(w, hc_prefix, resw, hc_norm, decode, hc_branch);
        };
        const auto hc_got = run_wide_hc(true);
        const auto hc_ref = run_wide_hc(false);
        mx::eval(hc_got, hc_ref);
        check(memcmp_equal(hc_got, hc_ref),
              "W" + std::to_string(wide) + " batch_hyper default vs per-lane strict 0-ULP");
    }

    // 3. True 4B 1D slice (offset == 4u && uintptr_t % 16u == 4u) for both W=3 paths.
    {
        auto flat_moe = normal({2 + 3 * moe::width}, 9140, 0.5f);
        mx::eval(flat_moe);
        auto slice1d_moe = mx::slice(flat_moe, {2}, {2 + 3 * moe::width});
        mx::eval(slice1d_moe);
        mx::synchronize();
        const auto ptr_moe = reinterpret_cast<uintptr_t>(slice1d_moe.data<uint16_t>());
        check(slice1d_moe.offset() == 4u && (ptr_moe % 16u) == 4u,
              "W3 batch_moe 1D slice has offset==4u and uintptr_t%16u==4u");
        auto x_unaligned = mx::reshape(slice1d_moe, {3, moe::width});
        mx::eval(x_unaligned);
        mx::synchronize();
        const auto ptr_moe_2d = reinterpret_cast<uintptr_t>(x_unaligned.data<uint16_t>());
        check(x_unaligned.offset() == 4u && (ptr_moe_2d % 16u) == 4u,
              "W3 batch_moe reshaped 2D slice preserves offset==4u and uintptr_t%16u==4u");
        check(memcmp_equal(run_w3_moe(x_unaligned, true), run_w3_moe(x_unaligned, false)),
              "W3 batch_moe 4B-offset 1D slice strict 0-ULP");

        auto flat_hc = normal({2 + 3 * 4 * 4096}, 9141, 0.5f);
        mx::eval(flat_hc);
        auto slice1d_hc = mx::slice(flat_hc, {2}, {2 + 3 * 4 * 4096});
        mx::eval(slice1d_hc);
        mx::synchronize();
        const auto ptr_hc = reinterpret_cast<uintptr_t>(slice1d_hc.data<uint16_t>());
        check(slice1d_hc.offset() == 4u && (ptr_hc % 16u) == 4u,
              "W3 batch_hyper 1D slice has offset==4u and uintptr_t%16u==4u");
        auto res_unaligned = mx::reshape(slice1d_hc, {3, 4, 4096});
        mx::eval(res_unaligned);
        mx::synchronize();
        const auto ptr_hc_3d = reinterpret_cast<uintptr_t>(res_unaligned.data<uint16_t>());
        check(res_unaligned.offset() == 4u && (ptr_hc_3d % 16u) == 4u,
              "W3 batch_hyper reshaped 3D slice preserves offset==4u and uintptr_t%16u==4u");
        check(memcmp_equal(run_w3_hc(res_unaligned, true), run_w3_hc(res_unaligned, false)),
              "W3 batch_hyper 4B-offset 1D slice strict 0-ULP");
    }

    // 4. Row isolation with qNaN (0x7fc0u) in row 1 of W=3 input for both paths.
    {
        auto base_x = normal({3, moe::width}, 9150, 0.4f);
        auto base_u16 = mx::contiguous(mx::view(base_x, mx::uint16));
        mx::eval(base_u16);
        mx::synchronize();
        std::vector<uint16_t> raw(base_u16.data<uint16_t>(), base_u16.data<uint16_t>() + 3 * moe::width);
        std::fill(raw.begin() + moe::width, raw.begin() + 2 * moe::width, uint16_t{0x7fc0u});
        auto x_nan = mx::view(Array(raw.data(), {3, moe::width}, mx::uint16), mx::bfloat16);
        mx::eval(x_nan);
        auto got = run_w3_moe(x_nan, true);
        auto ref = run_w3_moe(x_nan, false);
        mx::eval(got, ref);
        bool moe_iso_ok = true;
        for (int r : {0, 2}) {
            auto gr = mx::slice(got, {r, 0}, {r + 1, moe::width});
            auto rr = mx::slice(ref, {r, 0}, {r + 1, moe::width});
            auto gf = mx::astype(gr, mx::float32);
            mx::eval(gf);
            moe_iso_ok = moe_iso_ok && mx::all(mx::isfinite(gf)).item<bool>() && memcmp_equal(gr, rr);
        }
        moe_iso_ok = moe_iso_ok &&
            same_or_both_nan(mx::slice(got, {1, 0}, {2, moe::width}),
                             mx::slice(ref, {1, 0}, {2, moe::width}));
        check(moe_iso_ok, "W3 batch_moe qNaN row-1 isolation keeps rows 0 and 2 finite and 0-ULP");

        auto base_r = normal({3, 4, 4096}, 9151, 0.4f);
        auto base_r16 = mx::contiguous(mx::view(base_r, mx::uint16));
        mx::eval(base_r16);
        mx::synchronize();
        std::vector<uint16_t> rraw(base_r16.data<uint16_t>(), base_r16.data<uint16_t>() + 3 * 4 * 4096);
        std::fill(rraw.begin() + 4 * 4096, rraw.begin() + 2 * 4 * 4096, uint16_t{0x7fc0u});
        auto r_nan = mx::view(Array(rraw.data(), {3, 4, 4096}, mx::uint16), mx::bfloat16);
        mx::eval(r_nan);
        auto hc_got = run_w3_hc(r_nan, true);
        auto hc_ref = run_w3_hc(r_nan, false);
        mx::eval(hc_got, hc_ref);
        bool hc_iso_ok = true;
        for (int r : {0, 2}) {
            auto gr = mx::slice(hc_got, {r, 0, 0}, {r + 1, 4, 4096});
            auto rr = mx::slice(hc_ref, {r, 0, 0}, {r + 1, 4, 4096});
            auto gf = mx::astype(gr, mx::float32);
            mx::eval(gf);
            hc_iso_ok = hc_iso_ok && mx::all(mx::isfinite(gf)).item<bool>() && memcmp_equal(gr, rr);
        }
        hc_iso_ok = hc_iso_ok &&
            same_or_both_nan(mx::slice(hc_got, {1, 0, 0}, {2, 4, 4096}),
                             mx::slice(hc_ref, {1, 0, 0}, {2, 4, 4096}));
        check(hc_iso_ok, "W3 batch_hyper qNaN row-1 isolation keeps rows 0 and 2 finite and 0-ULP");
    }

    // 5. CPU fallback rejects GPU-only W=3 paths cleanly with zero fused hits.
    {
        const auto res3 = normal({3, 4, 4096}, 9160, 0.5f);
        mx::eval(res3);
        const auto hc3_cpu_before = vf::glm_hc_mix::dispatches_by_width[3];
        struct RestoreGpu {
            ~RestoreGpu() { mx::set_default_device(mx::Device::gpu); }
        } restore_gpu;
        mx::set_default_device(mx::Device::cpu);
        check(!vf::glm_hc_mix::supports_residual(res3),
              "W3 CPU device rejects glm_hc_mix::supports_residual");
        auto hc_cpu = run_w3_hc(res3, true);
        mx::eval(hc_cpu);
        check(vf::glm_hc_mix::dispatches_by_width[3] == hc3_cpu_before,
              "W3 batch_hyper on CPU falls back with zero GPU hc_mix_batch hits");
    }
}

void bench_w3_batch() {
    namespace moe = vf::glm_decode_moe;
    constexpr int kExperts = 16;
    Weights w;
    const std::string moe_name = glm::layer_name(3) + ".mlp";
    auto make_bank = [&](const std::string& base, mx::Shape out, int k, int bits, uint64_t seed) {
        auto p = packed(out, k, bits, seed, 64);
        w.tensors.emplace(base + ".weight", p[0]);
        w.tensors.emplace(base + ".scales", p[1]);
        w.tensors.emplace(base + ".biases", p[2]);
        w.overrides.emplace(base, vf::Quant{64, bits});
        return moe::Projection{p[0], p[1], p[2]};
    };
    const moe::Plan plan{
        make_bank(moe_name + ".switch_mlp.gate_proj", {kExperts, moe::intermediate}, moe::width, 4, 9201),
        make_bank(moe_name + ".switch_mlp.up_proj", {kExperts, moe::intermediate}, moe::width, 4, 9203),
        make_bank(moe_name + ".switch_mlp.down_proj", {kExperts, moe::width}, moe::intermediate, 4, 9205),
        make_bank(moe_name + ".shared_experts.gate_proj", {moe::intermediate}, moe::width, 8, 9207),
        make_bank(moe_name + ".shared_experts.up_proj", {moe::intermediate}, moe::width, 8, 9209),
        make_bank(moe_name + ".shared_experts.down_proj", {moe::width}, moe::intermediate, 8, 9211),
    };
    auto gate = normal({288, moe::width}, 9213, 0.02f);
    auto bias = mx::astype(
        mx::concatenate({mx::full({kExperts}, 4.f), mx::zeros({288 - kExperts})}, 0), mx::bfloat16);
    mx::eval(gate, bias);
    w.tensors.emplace(moe_name + ".gate.weight", gate);
    w.tensors.emplace(moe_name + ".gate.e_score_correction_bias", bias);

    const std::string hc_prefix = glm::layer_name(0) + ".hc_attn_";
    w.tensors.emplace(hc_prefix + "fn", normal({24, 16384}, 9221, 0.02f, mx::float32));
    w.tensors.emplace(hc_prefix + "scale", mx::astype(Array({0.6f, 0.8f, 1.1f}), mx::float32));
    w.tensors.emplace(hc_prefix + "base", normal({24}, 9222, 0.5f, mx::float32));
    const auto hc_norm =
        mx::astype(mx::add(normal({4096}, 9223, 0.1f, mx::float32), Array(1.f)), mx::bfloat16);
    mx::eval(w.tensors.at(hc_prefix + "fn"), w.tensors.at(hc_prefix + "scale"),
             w.tensors.at(hc_prefix + "base"), hc_norm);
    const auto hc_branch = [](const Array& h) { return h; };

    const auto x3 = normal({3, moe::width}, 9230, 0.5f);
    const auto res3 = normal({3, 4, 4096}, 9231, 0.5f);
    mx::eval(x3, res3);
    std::vector<std::vector<glm::Cache>> lane_caches(3, std::vector<glm::Cache>(4));
    for (int r = 0; r < 3; ++r) {
        (void)lane_caches[r][3].decode_moe.plans.get(
            precision::current().effective(), [&] { return std::optional<moe::Plan>{plan}; });
    }
    std::array<std::span<glm::Cache>, 3> spans{lane_caches[0], lane_caches[1], lane_caches[2]};

    auto run_abba = [](const char* label, const std::function<std::vector<Array>()>& run_a,
                       const std::function<std::vector<Array>()>& run_b) {
        // Warmup + strict 0-ULP check.
        {
            auto ref = run_a();
            auto got = run_b();
            mx::eval(ref);
            mx::eval(got);
            if (ref.size() != got.size()) {
                throw std::runtime_error(std::string("W3 ABBA output count mismatch: ") + label);
            }
            for (size_t i = 0; i < ref.size(); ++i) {
                if (!memcmp_equal(got[i], ref[i])) {
                    throw std::runtime_error(std::string("W3 ABBA 0-ULP mismatch: ") + label);
                }
            }
            for (int w = 0; w < 3; ++w) {
                mx::eval(run_a());
                mx::eval(run_b());
            }
            mx::synchronize();
        }
        // Peak memory delta (steady state after warmup).
        mx::synchronize();
        mx::clear_cache();
        mx::reset_peak_memory();
        {
            auto tmp = run_a();
            mx::eval(tmp);
            mx::synchronize();
        }
        const size_t peak_a = mx::get_peak_memory();
        mx::clear_cache();
        mx::reset_peak_memory();
        {
            auto tmp = run_b();
            mx::eval(tmp);
            mx::synchronize();
        }
        const size_t peak_b = mx::get_peak_memory();
        const int64_t dpeak = static_cast<int64_t>(peak_b) - static_cast<int64_t>(peak_a);

        // 8-round ABBA (16 A + 16 B samples).
        auto measure = [](const auto& fn) {
            const auto t0 = std::chrono::steady_clock::now();
            mx::eval(fn());
            mx::synchronize();
            return std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
        };
        std::vector<double> ta, tb;
        for (int round = 0; round < 8; ++round) {
            ta.push_back(measure(run_a));
            tb.push_back(measure(run_b));
            tb.push_back(measure(run_b));
            ta.push_back(measure(run_a));
        }
        std::sort(ta.begin(), ta.end());
        std::sort(tb.begin(), tb.end());
        const double med_a = 0.5 * (ta[ta.size() / 2 - 1] + ta[ta.size() / 2]);
        const double med_b = 0.5 * (tb[tb.size() / 2 - 1] + tb[tb.size() / 2]);
        const double time_delta_pct = 100.0 * (med_b - med_a) / med_a;
        const double speedup_pct = 100.0 * (med_a - med_b) / med_b;
        std::printf("ABBA %-34s base %.3f ms  batched %.3f ms  time %+.1f%%  throughput %+.1f%%  "
                    "peakA %.2f MiB  peakB %.2f MiB  dPeak %+lld B\n",
                    label, med_a, med_b, time_delta_pct, speedup_pct,
                    peak_a / (1024.0 * 1024.0), peak_b / (1024.0 * 1024.0),
                    static_cast<long long>(dpeak));
        std::fflush(stdout);
    };

    auto run_moe_42 = [&](bool enable_batched) {
        precision::Context ctx;
        ctx.routing.glm_batch_routed_moe =
            enable_batched ? precision::Override::automatic : precision::Override::disabled;
        const precision::Scope scope(ctx);
        vf::glm_schedule::Decode decode(8 | 32, 8);
        Array h = x3;
        for (int layer = 0; layer < 42; ++layer) {
            h = glm::batch_moe(w, moe_name, h, spans, 3, decode);
            if ((layer + 1) % 8 == 0) {
                mx::eval(h);
            }
        }
        return std::vector<Array>{h};
    };
    auto run_hc_90 = [&](bool enable_batch_mix) {
        precision::Context ctx;
        ctx.routing.glm_decode_hc_v2 = precision::Override::disabled;
        ctx.routing.glm_hc_mix_batch =
            enable_batch_mix ? precision::Override::automatic : precision::Override::disabled;
        const precision::Scope scope(ctx);
        vf::glm_schedule::Decode decode(8 | 32, 8);
        Array s = res3;
        for (int site = 0; site < 90; ++site) {
            s = glm::batch_hyper(w, hc_prefix, s, hc_norm, decode, hc_branch);
            if ((site + 1) % 16 == 0) {
                mx::eval(s);
            }
        }
        return std::vector<Array>{s};
    };
    auto run_combined = [&](bool enable_batched) {
        precision::Context ctx;
        ctx.routing.glm_decode_hc_v2 = precision::Override::disabled;
        ctx.routing.glm_batch_routed_moe =
            enable_batched ? precision::Override::automatic : precision::Override::disabled;
        ctx.routing.glm_hc_mix_batch =
            enable_batched ? precision::Override::automatic : precision::Override::disabled;
        const precision::Scope scope(ctx);
        vf::glm_schedule::Decode decode(8 | 32, 8);
        Array h = x3;
        for (int layer = 0; layer < 42; ++layer) {
            h = glm::batch_moe(w, moe_name, h, spans, 3, decode);
            if ((layer + 1) % 8 == 0) {
                mx::eval(h);
            }
        }
        Array s = res3;
        for (int site = 0; site < 90; ++site) {
            s = glm::batch_hyper(w, hc_prefix, s, hc_norm, decode, hc_branch);
            if ((site + 1) % 16 == 0) {
                mx::eval(s);
            }
        }
        return std::vector<Array>{h, s};
    };

    {
        const auto bat_before = moe::counts.batched_layers[3];
        const auto sing_before = glm::batch_counts.routed_singleton_layers[3];
        const auto hc3_before = vf::glm_hc_mix::dispatches_by_width[3];
        mx::eval(run_combined(false));
        if (moe::counts.batched_layers[3] != bat_before ||
            glm::batch_counts.routed_singleton_layers[3] != sing_before + 42 * 3 ||
            vf::glm_hc_mix::dispatches_by_width[3] != hc3_before) {
            throw std::runtime_error("W3 ABBA base arm did not hit singleton + per-lane fallback");
        }
        const auto bat_b_before = moe::counts.batched_layers[3];
        const auto sing_b_before = glm::batch_counts.routed_singleton_layers[3];
        const auto hc3_b_before = vf::glm_hc_mix::dispatches_by_width[3];
        mx::eval(run_combined(true));
        if (moe::counts.batched_layers[3] != bat_b_before + 42 ||
            glm::batch_counts.routed_singleton_layers[3] != sing_b_before ||
            vf::glm_hc_mix::dispatches_by_width[3] != hc3_b_before + 90) {
            throw std::runtime_error("W3 ABBA batched arm did not hit 42L batched MoE + 90x hc_mix_batch");
        }
    }
    run_abba("W3 42L batch_moe", [&] { return run_moe_42(false); }, [&] { return run_moe_42(true); });
    run_abba("W3 90x batch_hyper hc_mix_batch", [&] { return run_hc_90(false); }, [&] { return run_hc_90(true); });
    run_abba("W3 42L MoE + 90x hc_mix_batch", [&] { return run_combined(false); }, [&] { return run_combined(true); });
}

} // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        bench = bench || std::string_view(argv[i]) == "--bench";
        bench_sparse_mla_only =
            bench_sparse_mla_only || std::string_view(argv[i]) == "--bench-sparse-mla";
        bench_w3_only = bench_w3_only || std::string_view(argv[i]) == "--bench-w3";
    }
    try {
        mx::set_default_device(mx::Device::gpu);
        // GLM keeps FP32 matrix products (text.cpp glm_exact_fp32_scope) under the exact plan.
        const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
        if (bench_sparse_mla_only) {
            bench_sparse_mla_batch();
            return 0;
        }
        if (bench_w3_only) {
            bench_w3_batch();
            return 0;
        }
        hc_carried_diagnostic();
        hc(mx::float32);
        // The probe is per process; the BF16 fn chain reuses the FP32 probe's variants.
        hc(mx::bfloat16);
        kda(8);
        // The probe is per process: the Q4 fixture checks the same kernels with
        // four-bit input projections (f_b / g_b stay Q8).
        kda(4);
        kda(5, 32, 5);
        kda(5, 64, 5);
        kda(4, 128, 4);
        kda(5, 128, 5);
        kda(6, 128, 6);
        kda(8, 128, 8);
        kda_guard_and_edge_cases();
        moe();
        moe_quant_matrix();
        union_moe();
        w3_batch_routed_and_hc_mix();
        mla();
        mla_sparse_batch();
        if (bench) {
            bench_sparse_mla_batch();
            bench_w3_batch();
        }
    } catch (const std::exception& error) {
        std::printf("FAIL exception: %s\n", error.what());
        return 2;
    }
    std::printf("%s: %d failure(s)\n", failures ? "FAILED" : "OK", failures);
    return failures ? 1 : 0;
}
