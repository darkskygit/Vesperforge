// GLM decode projections against the stock decode operators.
//
//   C1  dense MLP gate_proj + up_proj + clamped SwiGLU in one dispatch (glm_proj::gate_up)
//   C2  MLA multi-QMV: q_a | kv_a | indexer.wk | indexer.weights_proj on x, and
//       q_b | indexer.wq_b on q_resid (glm_proj::multi_qmv)
//   C3  packed kv_b_proj head contractions for W_HOT_HI* overlays (unembed_out, embed_q)
//   C4  cached FP32 hyper-connection weights and the decode prewarm
//
// Every comparison is bitwise at rows 1..4 (C2: rows 1..8) on synthetic checkpoint-shaped tensors: rows 1
// against the singleton stock QMV (mx::quantized_matmul), rows 2..4 against both the
// singleton-path stock (quantized_matmul over the rows) and row_exact_qmv. With --bench the
// test times stock against fused chains over 11 MLA / 3 dense layers of distinct weights
// (interleaved A/B rounds, median wall clock per evaluated chain).
//
// c++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" \
//   -isystem "$MLX_ROOT/include/metal_cpp" tests/native_glm_mla_dense.cpp \
//   -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o target/native_glm_mla_dense
// target/native_glm_mla_dense [--bench]

#include "glm53.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace {
namespace mx = mlx::core;
namespace glm = vf::glm53;
namespace proj = vf::glm_proj;
using vf::Array;
using vf::Weights;

int failures = 0;
bool bench = false;
// GLM-5.3-Flash dense MLP width (layers 0..2) and shared expert width.
int dense_intermediate = 10240;
constexpr int shared_intermediate = 2048;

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

Array normal(mx::Shape shape, uint64_t seed, float scale = 1.f) {
    return mx::astype(mx::random::normal(shape, mx::float32, 0.f, scale, mx::random::key(seed)),
                      mx::bfloat16);
}

// Affine packed weights with random codes and small positive scales.
proj::Projection packed(int n, int k, int bits, uint64_t seed, int group = 64) {
    auto words = mx::random::bits({n, k * bits / 32}, 4, mx::random::key(seed));
    auto scales = mx::astype(mx::random::uniform(Array(0.5f / (1 << bits)), Array(2.f / (1 << bits)),
                                                 {n, k / group}, mx::float32, mx::random::key(seed + 1)),
                             mx::bfloat16);
    auto biases = mx::astype(mx::astype(scales, mx::float32) * (-0.5f * ((1 << bits) - 1)),
                             mx::bfloat16);
    mx::eval(words, scales, biases);
    return {words, scales, biases, vf::Quant{group, bits}};
}

void insert(Weights& w, const std::string& name, const proj::Projection& p) {
    w.tensors.insert_or_assign(name + ".weight", p.weight);
    w.tensors.insert_or_assign(name + ".scales", p.scales);
    w.tensors.insert_or_assign(name + ".biases", p.biases);
    w.overrides.insert_or_assign(name, p.quant);
}

Array stock(const Array& x, const proj::Projection& p) {
    return mx::quantized_matmul(x, p.weight, p.scales, p.biases, true, p.quant.group_size,
                                p.quant.bits);
}

std::optional<Array> row_exact(const Array& x, const proj::Projection& p) {
    return vf::row_exact_qmv::project(x, p.weight, p.scales, p.biases, p.quant.group_size,
                                      p.quant.bits);
}

// The singleton stock QMV of each row, the reference at every row count.
Array stock_per_row(const Array& x, const proj::Projection& p) {
    std::vector<Array> parts;
    for (int r = 0; r < x.shape(0); ++r) {
        parts.push_back(stock(mx::slice(x, {r, 0}, {r + 1, x.shape(1)}), p));
    }
    return mx::concatenate(parts, 0);
}

std::string at(int rows) { return " rows=" + std::to_string(rows); }

// Stock MLX takes another kernel for 2..4 rows (not the singleton qmv_fast order), so
// multi-row results are checked against row_exact_qmv; this records the stock relation.
void info_stock(const Array& fused, const Array& stock_rows, const std::string& label) {
    std::printf("INFO %s vs multi-row quantized_matmul: %llu differing elements%s\n",
                label.c_str(), (unsigned long long)mismatches(fused, stock_rows),
                same(fused, stock_rows) ? "" : " (glm53 probe keeps stock at this width)");
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// Interleaved A/B: alternating rounds so host load drifts hit both arms alike.
std::pair<double, double> ab_ms(const std::function<std::vector<Array>()>& a,
                                 const std::function<std::vector<Array>()>& b, int rounds = 9,
                                 int iterations = 11) {
    for (int i = 0; i < 3; ++i) {
        mx::eval(a());
        mx::eval(b());
    }
    std::vector<double> sa, sb;
    for (int round = 0; round < rounds; ++round) {
        for (int arm = 0; arm < 2; ++arm) {
            const bool first = (round + arm) % 2 == 0;
            const auto& run = first ? a : b;
            auto& samples = first ? sa : sb;
            for (int i = 0; i < iterations; ++i) {
                const auto start = std::chrono::steady_clock::now();
                mx::eval(run());
                samples.push_back(std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - start).count());
            }
        }
    }
    return {median(sa), median(sb)};
}

struct BenchRow {
    std::string what;
    double stock_ms;
    double fused_ms;
};
std::vector<BenchRow> table;

void record(const std::string& what, std::pair<double, double> ms) {
    table.push_back({what, ms.first, ms.second});
    std::printf("BENCH %-44s stock %8.3f ms  fused %8.3f ms  speedup %.3fx\n", what.c_str(),
                ms.first, ms.second, ms.first / ms.second);
}

// ---------------------------------------------------------------------------------
// C1

void dense() {
    for (int intermediate : {dense_intermediate, shared_intermediate}) {
        const auto gate = packed(intermediate, glm::hidden, 8, 0x77311000u + intermediate);
        const auto up = packed(intermediate, glm::hidden, 8, 0x77312000u + intermediate);
        Weights w;
        const auto name = glm::layer_name(0) + ".mlp" + std::to_string(intermediate);
        insert(w, name + ".gate_proj", gate);
        insert(w, name + ".up_proj", up);
        const auto down = packed(glm::hidden, intermediate, 8, 0x77313000u + intermediate);
        insert(w, name + ".down_proj", down);
        for (int rows = 1; rows <= 4; ++rows) {
            // Scale 6 pushes many gate/up values past the +-10 clamp.
            const auto x = normal({rows, glm::hidden}, 0x77314000u + rows, 6.f);
            mx::eval(x);
            const auto fused = proj::gate_up(x, gate, up);
            const auto reference = glm::swiglu(stock(x, gate), stock(x, up));
            const auto label = "C1 gate_up I=" + std::to_string(intermediate) + at(rows);
            if (rows == 1) {
                check(same(fused, reference), label + " vs quantized_matmul + clamped_swiglu");
            } else {
                auto g = row_exact(x, gate), u = row_exact(x, up);
                check(g && u && same(fused, glm::swiglu(*g, *u)),
                      label + " vs row_exact_qmv + clamped_swiglu");
                info_stock(fused, reference, label);
            }
            // glm53::mlp: fused at one row, stock above it; the result equals stock.
            const auto before = proj::counts.gate_up[rows];
            const auto out = glm::mlp(w, name, x);
            const auto expected = stock(reference, down);
            const bool taken = proj::counts.gate_up[rows] == before + 1;
            check(same(out, expected) && taken == (rows == 1 && proj::gate_up_enabled()),
                  label + " glm53::mlp end to end (" + (taken ? "fused" : "stock") + " route)");
        }
        // Clamp boundaries: values exactly at +-10 and NaN-free extremes.
        const auto x = normal({1, glm::hidden}, 0x77315000u, 40.f);
        check(same(proj::gate_up(x, gate, up), glm::swiglu(stock(x, gate), stock(x, up))),
              "C1 gate_up I=" + std::to_string(intermediate) + " saturated inputs");
    }
}

void bench_dense() {
    const int layers = 3;
    std::vector<proj::Projection> gates, ups;
    for (int l = 0; l < layers; ++l) {
        gates.push_back(packed(dense_intermediate, glm::hidden, 8, 0x77316000u + l));
        ups.push_back(packed(dense_intermediate, glm::hidden, 8, 0x77317000u + l));
    }
    for (int rows : {1, 4}) {
        const auto x = normal({rows, glm::hidden}, 0x77318000u + rows);
        mx::eval(x);
        record("C1 dense gate_up x3 layers" + at(rows), ab_ms(
            [&] {
                std::vector<Array> out;
                for (int l = 0; l < layers; ++l) {
                    out.push_back(glm::swiglu(stock(x, gates[l]), stock(x, ups[l])));
                }
                return out;
            },
            [&] {
                std::vector<Array> out;
                for (int l = 0; l < layers; ++l) {
                    out.push_back(proj::gate_up(x, gates[l], ups[l]));
                }
                return out;
            }));
    }
}

// ---------------------------------------------------------------------------------
// C2

struct MlaWeights {
    std::array<proj::Projection, 4> in;    // q_a, kv_a, wk, weights_proj  (K = 4096)
    std::array<proj::Projection, 2> resid; // q_b, wq_b                    (K = 1536)
};

MlaWeights mla_weights(uint64_t seed) {
    return {{packed(1536, glm::hidden, 8, seed), packed(glm::rank, glm::hidden, 8, seed + 2),
             packed(glm::index_dim, glm::hidden, 8, seed + 4),
             packed(glm::index_heads, glm::hidden, 8, seed + 6)},
            {packed(glm::heads * glm::q_dim, 1536, 8, seed + 8),
             packed(glm::index_heads * glm::index_dim, 1536, 8, seed + 10)}};
}

void mla() {
    const auto m = mla_weights(0x77320000u);
    Weights w;
    const auto p = glm::layer_name(3) + ".self_attn.";
    const std::vector<std::string> in_names{p + "q_a_proj", p + "kv_a_proj_with_mqa",
                                            p + "indexer.wk", p + "indexer.weights_proj"};
    const std::vector<std::string> resid_names{p + "q_b_proj", p + "indexer.wq_b"};
    for (int i = 0; i < 4; ++i) insert(w, in_names[i], m.in[i]);
    for (int i = 0; i < 2; ++i) insert(w, resid_names[i], m.resid[i]);
    for (int rows = 1; rows <= proj::max_rows; ++rows) {
        const auto x = normal({rows, glm::hidden}, 0x77321000u + rows);
        const auto r = normal({rows, 1536}, 0x77322000u + rows);
        mx::eval(x, r);
        for (int active : {3, 4}) {
            const auto out = proj::multi_qmv(x, m.in, active);
            bool ok = true, exact_ok = true;
            uint64_t stock_diffs = 0;
            for (int i = 0; i < active; ++i) {
                ok = ok && same(out[i], stock(x, m.in[i]));
                stock_diffs += mismatches(out[i], stock(x, m.in[i]));
                exact_ok = exact_ok && same(out[i], stock_per_row(x, m.in[i]));
            }
            const auto label = "C2 multi_qmv 4x(K=4096) active=" + std::to_string(active) + at(rows);
            if (rows == 1) {
                check(ok, label + " vs quantized_matmul");
            } else {
                check(exact_ok, label + " vs singleton quantized_matmul per row");
                std::printf("INFO %s vs multi-row quantized_matmul: %llu differing elements\n",
                            label.c_str(), (unsigned long long)stock_diffs);
            }
        }
        for (int active : {1, 2}) {
            const auto out = proj::multi_qmv(r, m.resid, active);
            bool ok = true, exact_ok = true;
            uint64_t stock_diffs = 0;
            for (int i = 0; i < active; ++i) {
                ok = ok && same(out[i], stock(r, m.resid[i]));
                stock_diffs += mismatches(out[i], stock(r, m.resid[i]));
                exact_ok = exact_ok && same(out[i], stock_per_row(r, m.resid[i]));
            }
            const auto label = "C2 multi_qmv 2x(K=1536) active=" + std::to_string(active) + at(rows);
            if (rows == 1) {
                check(ok, label + " vs quantized_matmul");
            } else {
                check(exact_ok, label + " vs singleton quantized_matmul per row");
                std::printf("INFO %s vs multi-row quantized_matmul: %llu differing elements\n",
                            label.c_str(), (unsigned long long)stock_diffs);
            }
        }
        // glm53 route: probe + bind on the Weights names.
        // glm53 route: fused at one row, stock above it.
        auto fused = glm::mla_projections_fused(w, x, in_names, 4, true);
        bool ok = true;
        for (int i = 0; fused && i < 4; ++i) ok = ok && same((*fused)[i], w.linear(x, in_names[i]));
        auto fused_r = glm::mla_projections_fused(w, r, resid_names, 2, false);
        for (int i = 0; fused_r && i < 2; ++i) ok = ok && same((*fused_r)[i], w.linear(r, resid_names[i]));
        check(ok && fused.has_value() == (rows == 1 && proj::multi_enabled(true)) &&
                  fused_r.has_value() == (rows == 1 && proj::multi_enabled(false)),
              "C2 glm53::mla_projections_fused" + at(rows) + " (in: " + (fused ? "fused" : "stock") +
                  ", resid: " + (fused_r ? "fused" : "stock") + ")");
    }
}

void bench_mla() {
    const int layers = 11;
    std::vector<MlaWeights> m;
    for (int l = 0; l < layers; ++l) {
        m.push_back(mla_weights(0x77330000u + 16 * l));
    }
    // Above one row batch_linear runs row_exact_qmv, so that is the arm to beat.
    const auto separate = [](const Array& x, const proj::Projection& p) {
        return x.shape(0) == 1 ? stock(x, p) : *row_exact(x, p);
    };
    for (int rows : {1, 4, 6, 8}) {
        const auto x = normal({rows, glm::hidden}, 0x77331000u + rows);
        const auto r = normal({rows, 1536}, 0x77332000u + rows);
        mx::eval(x, r);
        for (int active : {3, 4}) {
            record("C2 x-proj " + std::to_string(active) + "-in-1 x11 layers" + at(rows), ab_ms(
                [&] {
                    std::vector<Array> out;
                    for (int l = 0; l < layers; ++l)
                        for (int i = 0; i < active; ++i) out.push_back(separate(x, m[l].in[i]));
                    return out;
                },
                [&] {
                    std::vector<Array> out;
                    for (int l = 0; l < layers; ++l) {
                        auto y = proj::multi_qmv(x, m[l].in, active);
                        out.insert(out.end(), y.begin(), y.begin() + active);
                    }
                    return out;
                }));
        }
        record("C2 q_resid 2-in-1 x11 layers" + at(rows), ab_ms(
            [&] {
                std::vector<Array> out;
                for (int l = 0; l < layers; ++l)
                    for (int i = 0; i < 2; ++i) out.push_back(separate(r, m[l].resid[i]));
                return out;
            },
            [&] {
                std::vector<Array> out;
                for (int l = 0; l < layers; ++l) {
                    auto y = proj::multi_qmv(r, m[l].resid, 2);
                    out.insert(out.end(), y.begin(), y.end());
                }
                return out;
            }));
    }
}

// ---------------------------------------------------------------------------------
// C3

Array head_stock(const proj::Projection& kv, const Array& input, bool value) {
    const auto slice_half = [value](const Array& array) {
        const int columns = array.shape(-1);
        return mx::slice(mx::reshape(array, {glm::heads, 2 * glm::q_dim, columns}),
                         {0, value ? glm::q_dim : 0, 0},
                         {glm::heads, value ? 2 * glm::q_dim : glm::q_dim, columns});
    };
    return mx::quantized_matmul(input, slice_half(kv.weight), slice_half(kv.scales),
                                slice_half(kv.biases), value, kv.quant.group_size, kv.quant.bits);
}

proj::Projection kv_b(uint64_t seed) {
    return packed(glm::heads * 2 * glm::q_dim, glm::rank, 4, seed);
}

void heads() {
    const auto kv = kv_b(0x77340000u);
    for (int rows = 1; rows <= 4; ++rows) {
        const auto out = normal({glm::heads, rows, glm::rank}, 0x77341000u + rows);
        const auto q = normal({glm::heads, rows, glm::q_dim}, 0x77342000u + rows);
        mx::eval(out, q);
        // Rows > 1: the reference is the singleton contraction of each row.
        const auto per_row = [&](const Array& input, bool value) {
            std::vector<Array> parts;
            for (int i = 0; i < rows; ++i) {
                parts.push_back(head_stock(kv, mx::slice(input, {0, i, 0},
                                                         {glm::heads, i + 1, input.shape(2)}), value));
            }
            return mx::concatenate(parts, 1);
        };
        const auto u = proj::unembed(out, kv, glm::q_dim);
        const auto ref_u = per_row(out, true);
        check(same(u, ref_u), "C3 unembed_out Q4 [64," + std::to_string(rows) +
                                  ",512] vs quantized_matmul(transpose=true) per row" +
                                  " (" + std::to_string(mismatches(u, ref_u)) + " diffs)");
        const auto e = proj::embed(q, kv, glm::rank);
        const auto ref_e = per_row(q, false);
        check(same(e, ref_e), "C3 embed_q Q4 [64," + std::to_string(rows) +
                                  ",256] vs quantized_matmul(transpose=false) per row" +
                                  " (" + std::to_string(mismatches(e, ref_e)) + " diffs)");
        if (rows > 1) {
            std::printf("INFO C3 rows=%d vs multi-row stock: unembed %llu, embed %llu differing "
                        "elements (glm53 keeps stock above one row)\n", rows,
                        (unsigned long long)mismatches(u, head_stock(kv, out, true)),
                        (unsigned long long)mismatches(e, head_stock(kv, q, false)));
        }
        // The attention output arrives transposed from [rows, 64, 512].
        const auto strided = mx::transpose(normal({rows, glm::heads, glm::rank}, 0x77343000u + rows),
                                           {1, 0, 2});
        check(same(proj::unembed(strided, kv, glm::q_dim), per_row(strided, true)),
              "C3 unembed_out transposed attention input" + at(rows));
        // glm53::mla_head_projection with the packed weights (default directions).
        const vf::AffineProjection affine{kv.weight, kv.scales, kv.biases, kv.quant};
        const std::optional<vf::AffineProjection> bound{affine};
        const std::optional<Array> none;
        check(same(glm::mla_head_projection(bound, none, none, out, true), head_stock(kv, out, true)) &&
                  same(glm::mla_head_projection(bound, none, none, q, false), head_stock(kv, q, false)) &&
                  same(glm::mla_head_projection(bound, none, none, strided, true),
                       head_stock(kv, strided, true)),
              "C3 glm53::mla_head_projection equals stock (both directions, strided input)" + at(rows));
    }
}

void bench_heads() {
    const int layers = 11;
    std::vector<proj::Projection> kv;
    for (int l = 0; l < layers; ++l) kv.push_back(kv_b(0x77350000u + 4 * l));
    for (int rows : {1, 4}) {
        const auto out = normal({glm::heads, rows, glm::rank}, 0x77351000u + rows);
        const auto q = normal({glm::heads, rows, glm::q_dim}, 0x77352000u + rows);
        mx::eval(out, q);
        record("C3 unembed_out x11 layers" + at(rows), ab_ms(
            [&] { std::vector<Array> o; for (auto& p : kv) o.push_back(head_stock(p, out, true)); return o; },
            [&] { std::vector<Array> o; for (auto& p : kv) o.push_back(proj::unembed(out, p, glm::q_dim)); return o; }));
        record("C3 embed_q x11 layers" + at(rows), ab_ms(
            [&] { std::vector<Array> o; for (auto& p : kv) o.push_back(head_stock(p, q, false)); return o; },
            [&] { std::vector<Array> o; for (auto& p : kv) o.push_back(proj::embed(q, p, glm::rank)); return o; }));
    }
}

// ---------------------------------------------------------------------------------
// C4

void c4() {
    // Cached FP32 weights: same values, one conversion per tensor.
    const auto scale = normal({3}, 0x77360000u);
    const auto base = normal({24}, 0x77360001u);
    mx::eval(scale, base);
    const auto& a = glm::fp32_weight(scale);
    const auto cached_id = a.id();
    const auto& b = glm::fp32_weight(scale);
    check(same(a, glm::fp32(scale)) && b.id() == cached_id, "C4 fp32_weight caches one FP32 copy");
    const auto f = glm::fp32(base);
    mx::eval(f);
    check(glm::fp32_weight(f).id() == f.id(), "C4 fp32_weight passes FP32 weights through");

    // Prewarm on synthetic layer-0 dense and layer-3 MLA weights.
    Weights w;
    const auto m = mla_weights(0x77370000u);
    const auto p = glm::layer_name(3) + ".self_attn.";
    const std::array in_names{"q_a_proj", "kv_a_proj_with_mqa", "indexer.wk", "indexer.weights_proj"};
    for (int i = 0; i < 4; ++i) insert(w, p + in_names[i], m.in[i]);
    insert(w, p + "q_b_proj", m.resid[0]);
    insert(w, p + "indexer.wq_b", m.resid[1]);
    insert(w, glm::layer_name(0) + ".mlp.gate_proj", packed(dense_intermediate, glm::hidden, 8, 0x77371000u));
    insert(w, glm::layer_name(0) + ".mlp.up_proj", packed(dense_intermediate, glm::hidden, 8, 0x77372000u));
    const auto calls_before = glm::fast_select_counts.calls;
    glm::prewarm_decode(w);
    std::printf("INFO prewarm %.1f ms (runs %llu, failures %llu), fast-select probes %llu disabled %llu\n",
                glm::prewarm_counts.ms, (unsigned long long)glm::prewarm_counts.runs,
                (unsigned long long)glm::prewarm_counts.failures,
                (unsigned long long)glm::fast_select_counts.probes,
                (unsigned long long)glm::fast_select_counts.disabled);
    const bool prewarm = proj::env_flag("VESPERFORGE_GLM_DECODE_PREWARM");
    if (prewarm) {
        check(glm::prewarm_counts.runs == 1 && glm::prewarm_counts.failures == 0 &&
                  glm::fast_select_counts.calls == calls_before,
              "C4 prewarm ran once and restored the route counters");
    }

    // A sparse decode step after prewarm: no new probe, warm pipelines.
    const int pools = 50000;
    const auto bank = mx::random::normal({pools, glm::index_dim}, mx::float32, 0.f, 1.f,
                                         mx::random::key(0x77373000u));
    const auto q = normal({1, glm::index_heads, glm::index_dim}, 0x77374000u);
    const auto weights = normal({1, glm::index_heads}, 0x77375000u);
    const auto latent = normal({pools * 4, glm::rank}, 0x77376000u);
    const auto query = normal({1, glm::heads, glm::rank}, 0x77377000u);
    mx::eval(bank, q, weights, latent, query);
    const auto probes = glm::fast_select_counts.probes;
    const int past = pools * 4 - 1;
    const auto step = [&] {
        auto ids = glm::select_decode(q, weights, bank, past, 1, past + 1);
        return vf::glm_mla_decode_sdpa::run(query, latent, ids);
    };
    const auto start = std::chrono::steady_clock::now();
    mx::eval(step());
    const double first = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
    std::vector<double> warm;
    for (int i = 0; i < 9; ++i) {
        const auto t = std::chrono::steady_clock::now();
        mx::eval(step());
        warm.push_back(std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t).count());
    }
    std::printf("INFO 200K-depth sparse select+attention: first step %.3f ms, warm median %.3f ms\n",
                first, median(warm));
    if (prewarm) {
        check(glm::fast_select_counts.probes == probes, "C4 first sparse step after prewarm runs no probe");
        check(first < 3.0 * median(warm) + 2.0, "C4 first sparse step after prewarm has no compile stall");
    } else {
        std::printf("INFO prewarm disabled: the first sparse step above includes compilation and probes\n");
    }
}

// ---------------------------------------------------------------------------------
// Dependent chain at one row: every projection waits for the previous layer, as in a
// decode step (3 dense layers, then 11 MLA layers: x-projections, q_resid projections,
// embed_q and unembed_out). Both arms carry the same dependency ops.

Array depend(const Array& x, const Array& y) {
    const auto first = mx::slice(mx::reshape(y, {-1}), {0}, {1});
    return mx::add(x, mx::astype(mx::multiply(first, Array(0.0f)), x.dtype()));
}

void bench_chain() {
    std::vector<proj::Projection> gates, ups;
    for (int l = 0; l < 3; ++l) {
        gates.push_back(packed(dense_intermediate, glm::hidden, 8, 0x77380000u + l));
        ups.push_back(packed(dense_intermediate, glm::hidden, 8, 0x77381000u + l));
    }
    std::vector<MlaWeights> m;
    std::vector<proj::Projection> kv;
    for (int l = 0; l < 11; ++l) {
        m.push_back(mla_weights(0x77382000u + 16 * l));
        kv.push_back(kv_b(0x77383000u + 4 * l));
    }
    const auto x0 = normal({1, glm::hidden}, 0x77384000u);
    const auto r0 = normal({1, 1536}, 0x77385000u);
    const auto q0 = normal({glm::heads, 1, glm::q_dim}, 0x77386000u);
    const auto o0 = normal({glm::heads, 1, glm::rank}, 0x77387000u);
    mx::eval(x0, r0, q0, o0);
    const auto chain = [&](bool fused, bool dense, bool in, bool resid, bool head) {
        return [&, fused, dense, in, resid, head] {
            Array x = x0, r = r0, q = q0, o = o0;
            if (dense) {
                for (int l = 0; l < 3; ++l) {
                    auto y = fused ? proj::gate_up(x, gates[l], ups[l])
                                   : glm::swiglu(stock(x, gates[l]), stock(x, ups[l]));
                    x = depend(x, y);
                }
            }
            for (int l = 0; l < 11; ++l) {
                if (in) {
                    std::vector<Array> y;
                    if (fused) {
                        y = proj::multi_qmv(x, m[l].in, 4);
                    } else {
                        for (int i = 0; i < 4; ++i) y.push_back(stock(x, m[l].in[i]));
                    }
                    r = depend(r, y[3]);
                    x = depend(x, y[0]);
                }
                if (resid) {
                    std::vector<Array> y;
                    if (fused) {
                        y = proj::multi_qmv(r, m[l].resid, 2);
                    } else {
                        for (int i = 0; i < 2; ++i) y.push_back(stock(r, m[l].resid[i]));
                    }
                    q = depend(q, y[1]);
                    r = depend(r, y[0]);
                }
                if (head) {
                    auto e = fused ? proj::embed(q, kv[l], glm::rank) : head_stock(kv[l], q, false);
                    o = depend(o, e);
                    auto u = fused ? proj::unembed(o, kv[l], glm::q_dim) : head_stock(kv[l], o, true);
                    q = depend(q, u);
                }
            }
            return std::vector<Array>{x, r, q, o};
        };
    };
    record("chain C1 dense gate_up 3 layers rows=1", ab_ms(chain(false, true, false, false, false),
                                                           chain(true, true, false, false, false)));
    record("chain C2 x-proj 4-in-1 11 layers rows=1", ab_ms(chain(false, false, true, false, false),
                                                            chain(true, false, true, false, false)));
    record("chain C2 q_resid 2-in-1 11 layers rows=1", ab_ms(chain(false, false, false, true, false),
                                                             chain(true, false, false, true, false)));
    record("chain C3 embed+unembed 11 layers rows=1", ab_ms(chain(false, false, false, false, true),
                                                            chain(true, false, false, false, true)));
    record("chain C1+C2+C3 per token rows=1", ab_ms(chain(false, true, true, true, true),
                                                    chain(true, true, true, true, true)));
    // The default profile: x projections stay stock (multi_default).
    const auto profile = [&] {
        Array x = x0, r = r0, q = q0, o = o0;
        for (int l = 0; l < 3; ++l) x = depend(x, proj::gate_up(x, gates[l], ups[l]));
        for (int l = 0; l < 11; ++l) {
            std::vector<Array> y;
            for (int i = 0; i < 4; ++i) y.push_back(stock(x, m[l].in[i]));
            r = depend(r, y[3]);
            x = depend(x, y[0]);
            auto z = proj::multi_qmv(r, m[l].resid, 2);
            q = depend(q, z[1]);
            r = depend(r, z[0]);
            o = depend(o, proj::embed(q, kv[l], glm::rank));
            q = depend(q, proj::unembed(o, kv[l], glm::q_dim));
        }
        return std::vector<Array>{x, r, q, o};
    };
    record("chain default profile per token rows=1", ab_ms(chain(false, true, true, true, true), profile));
}

void quant_guard_and_edge_cases() {
    // 6-bit is admitted across g32, g64, and g128 for both gate_up and multi_qmv.
    const auto x1 = normal({1, glm::hidden}, 0x77400001u, 3.f);
    const auto r1 = normal({1, 1536}, 0x77400002u, 1.f);
    mx::eval(x1, r1);
    for (int group : {32, 64, 128}) {
        const auto gate = packed(shared_intermediate, glm::hidden, 6, 0x77410000u + group, group);
        const auto up = packed(shared_intermediate, glm::hidden, 6, 0x77411000u + group, group);
        const auto down = packed(glm::hidden, shared_intermediate, 6, 0x77412000u + group, group);
        Weights w;
        const auto name = glm::layer_name(0) + ".mlp_q6g" + std::to_string(group);
        insert(w, name + ".gate_proj", gate);
        insert(w, name + ".up_proj", up);
        insert(w, name + ".down_proj", down);
        const auto before_gu = proj::counts.gate_up[1];
        const auto out = glm::mlp(w, name, x1);
        const auto expected = stock(glm::swiglu(stock(x1, gate), stock(x1, up)), down);
        const uint64_t expected_gu = proj::gate_up_enabled() ? 1u : 0u;
        check(memcmp_equal(out, expected) && (proj::counts.gate_up[1] - before_gu) == expected_gu,
              "C1 Q6g" + std::to_string(group) + " glm53::mlp memcmp 0 ULP and hit count");

        const auto qb = packed(2048, 1536, 6, 0x77420000u + group, group);
        const auto wqb = packed(1024, 1536, 6, 0x77421000u + group, group);
        const auto p = glm::layer_name(3) + ".self_attn_q6g" + std::to_string(group) + ".";
        insert(w, p + "q_b_proj", qb);
        insert(w, p + "indexer.wq_b", wqb);
        const std::vector<std::string> resid_names{p + "q_b_proj", p + "indexer.wq_b"};
        const auto before_mq = proj::counts.multi[1];
        const auto fused = glm::mla_projections_fused(w, r1, resid_names, 2, false);
        const uint64_t expected_mq = proj::multi_enabled(false) ? 1u : 0u;
        bool ok_mq = fused.has_value() == proj::multi_enabled(false) &&
            (proj::counts.multi[1] - before_mq) == expected_mq;
        if (fused) {
            ok_mq = ok_mq && memcmp_equal((*fused)[0], stock(r1, qb)) &&
                memcmp_equal((*fused)[1], stock(r1, wqb));
        }
        check(ok_mq, "C2 Q6g" + std::to_string(group) + " multi_qmv memcmp 0 ULP and hit count");
    }

    // 5-bit and 3-bit are explicitly rejected by glm_proj::bind with zero fused hits.
    for (int bad_bits : {5, 3}) {
        for (int group : {32, 64, 128}) {
            const auto gate = packed(shared_intermediate, glm::hidden, bad_bits, 0x77430000u + bad_bits * 256 + group, group);
            const auto up = packed(shared_intermediate, glm::hidden, bad_bits, 0x77431000u + bad_bits * 256 + group, group);
            const auto down = packed(glm::hidden, shared_intermediate, bad_bits, 0x77432000u + bad_bits * 256 + group, group);
            Weights w;
            const auto name = glm::layer_name(0) + ".mlp_bad";
            insert(w, name + ".gate_proj", gate);
            insert(w, name + ".up_proj", up);
            insert(w, name + ".down_proj", down);
            const auto before_gu = proj::counts.gate_up[1];
            const auto out = glm::mlp(w, name, x1);
            const auto expected = stock(glm::swiglu(stock(x1, gate), stock(x1, up)), down);
            check(!proj::bind(w, name + ".gate_proj", glm::hidden).has_value() &&
                      proj::counts.gate_up[1] == before_gu && memcmp_equal(out, expected),
                  "C1 Q" + std::to_string(bad_bits) + "g" + std::to_string(group) + " rejected with zero hits");
        }
    }

    // Extreme single-row isolation (0x7f7f, 0x8000, 0x0001) with finite neighbor row on Q6g64.
    {
        const auto gate = packed(shared_intermediate, glm::hidden, 6, 0x77440001u, 64);
        const auto up = packed(shared_intermediate, glm::hidden, 6, 0x77440002u, 64);
        std::vector<uint16_t> raw(2 * glm::hidden, 0x3f80u);
        for (int c = 0; c < glm::hidden; ++c) {
            raw[c] = (c == 0) ? 0x7f7fu : (c == 1) ? 0x0001u : 0x8000u;
        }
        Array x_ext = mx::view(Array(raw.data(), {2, glm::hidden}, mx::uint16), mx::bfloat16);
        mx::eval(x_ext);
        mx::synchronize();
        const auto* xp = x_ext.data<uint16_t>();
        check(xp[0] == 0x7f7fu && xp[1] == 0x0001u && xp[2] == 0x8000u,
              "C1 Q6g64 extreme input preserves 0x7f7f 0x0001 0x8000");
        auto got = proj::gate_up(x_ext, gate, up);
        auto ref_row0 = glm::swiglu(stock(mx::slice(x_ext, {0, 0}, {1, glm::hidden}), gate),
                                    stock(mx::slice(x_ext, {0, 0}, {1, glm::hidden}), up));
        auto ref_row1 = glm::swiglu(stock(mx::slice(x_ext, {1, 0}, {2, glm::hidden}), gate),
                                    stock(mx::slice(x_ext, {1, 0}, {2, glm::hidden}), up));
        auto ref = mx::concatenate({ref_row0, ref_row1}, 0);
        auto got_r1 = mx::astype(mx::slice(got, {1, 0}, {2, shared_intermediate}), mx::float32);
        mx::eval(got, ref, got_r1);
        check(mx::all(mx::isfinite(got_r1)).item<bool>() && memcmp_equal(got, ref),
              "C1 Q6g64 extreme row isolated and memcmp 0 ULP");
    }

    // Physical qNaN pool reuse without clearing cache after release.
    {
        const auto gate = packed(shared_intermediate, glm::hidden, 6, 0x77450001u, 64);
        const auto up = packed(shared_intermediate, glm::hidden, 6, 0x77450002u, 64);
        mx::synchronize();
        mx::clear_cache();
        std::unordered_set<uintptr_t> poisoned;
        {
            std::vector<Array> junk;
            for (int i = 0; i < 8; ++i) {
                Array qnan = mx::view(mx::full({1, shared_intermediate}, uint16_t(0x7fc0), mx::uint16), mx::bfloat16);
                mx::eval(qnan);
                poisoned.insert(reinterpret_cast<uintptr_t>(qnan.data<void>()));
                junk.push_back(std::move(qnan));
            }
            mx::synchronize();
        }
        auto got = proj::gate_up(x1, gate, up);
        mx::eval(got);
        mx::synchronize();
        const bool reused = poisoned.contains(reinterpret_cast<uintptr_t>(got.data<void>()));
        auto ref = glm::swiglu(stock(x1, gate), stock(x1, up));
        check(reused && memcmp_equal(got, ref),
              "C1 Q6g64 gate_up reuses physical qNaN pool and matches 0 ULP");
    }

    // Column-strided lazy slice (stride {1, 2}) with independent unevaluated reference copy.
    {
        const auto gate = packed(shared_intermediate, glm::hidden, 6, 0x77460001u, 64);
        const auto up = packed(shared_intermediate, glm::hidden, 6, 0x77460002u, 64);
        const auto down = packed(glm::hidden, shared_intermediate, 6, 0x77460003u, 64);
        Weights w;
        const auto name = glm::layer_name(0) + ".mlp_strided";
        insert(w, name + ".gate_proj", gate);
        insert(w, name + ".up_proj", up);
        insert(w, name + ".down_proj", down);
        auto base = normal({1, glm::hidden * 2}, 0x77460004u, 2.f);
        mx::eval(base);
        Array lazy_fused = mx::slice(base, {0, 0}, {1, glm::hidden * 2}, {1, 2});
        Array lazy_ref = mx::slice(base, {0, 0}, {1, glm::hidden * 2}, {1, 2});
        check(!lazy_fused.is_available() && !lazy_ref.is_available(),
              "C1 Q6g64 column-strided slice starts unevaluated");
        const auto before_gu = proj::counts.gate_up[1];
        auto got = glm::mlp(w, name, lazy_fused);
        auto ref = stock(glm::swiglu(stock(lazy_ref, gate), stock(lazy_ref, up)), down);
        mx::eval(got, ref, lazy_fused);
        const uint64_t expected_gu = proj::gate_up_enabled() ? 1u : 0u;
        check(lazy_fused.strides()[1] == 2 &&
                  (proj::counts.gate_up[1] - before_gu) == expected_gu &&
                  memcmp_equal(got, ref),
              "C1 Q6g64 column-strided lazy slice memcmp 0 ULP");
    }

    // CPU device rejects fused route with zero hits.
    {
        const auto gate = packed(shared_intermediate, glm::hidden, 6, 0x77470001u, 64);
        const auto up = packed(shared_intermediate, glm::hidden, 6, 0x77470002u, 64);
        const auto down = packed(glm::hidden, shared_intermediate, 6, 0x77470003u, 64);
        Weights w;
        const auto name = glm::layer_name(0) + ".mlp_cpu";
        insert(w, name + ".gate_proj", gate);
        insert(w, name + ".up_proj", up);
        insert(w, name + ".down_proj", down);
        mx::set_default_device(mx::Device::cpu);
        const auto before_gu = proj::counts.gate_up[1];
        auto out = glm::mlp(w, name, x1);
        mx::eval(out);
        mx::set_default_device(mx::Device::gpu);
        check(proj::counts.gate_up[1] == before_gu,
              "C1 Q6g64 CPU device falls back with zero fused hits");
    }
}

} // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        bench = bench || arg == "--bench";
        if (arg.starts_with("--dense-intermediate=")) {
            dense_intermediate = std::stoi(std::string(arg.substr(21)));
        }
    }
    try {
        mx::set_default_device(mx::Device::gpu);
        const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
        // C4 first: the prewarm must be the process's first use of the sparse kernels.
        c4();
        dense();
        mla();
        heads();
        quant_guard_and_edge_cases();
        std::printf("INFO projection probes %llu, rejected %llu\n",
                    (unsigned long long)proj::counts.probes,
                    (unsigned long long)proj::counts.probe_failures);
        bool singletons = true;
        for (const auto& [key, ok] : proj::statuses()) {
            std::printf("INFO probe %-48s %s\n", key.c_str(), ok ? "fused" : "stock");
            if (key.find("r1b") != std::string::npos) {
                singletons = singletons && ok;
            }
        }
        check(singletons, "every one-row projection route qualified bitwise against stock MLX");
        if (bench) {
            bench_dense();
            bench_mla();
            bench_heads();
            bench_chain();
            std::printf("\n| Route | Stock (ms) | Fused (ms) | Speedup |\n|---|---:|---:|---:|\n");
            for (const auto& row : table) {
                std::printf("| %s | %.3f | %.3f | %.3fx |\n", row.what.c_str(), row.stock_ms,
                            row.fused_ms, row.stock_ms / row.fused_ms);
            }
        }
    } catch (const std::exception& error) {
        std::printf("FAIL exception: %s\n", error.what());
        return 2;
    }
    std::printf("%s: %d failure(s)\n", failures ? "FAILED" : "OK", failures);
    return failures ? 1 : 0;
}
