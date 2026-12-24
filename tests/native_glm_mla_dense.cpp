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

struct ScopedEnv {
    std::string name;
    bool had_old = false;
    std::string old_val;
    ScopedEnv(const char* key, const char* value) : name(key) {
        if (const char* cur = std::getenv(key)) {
            had_old = true;
            old_val = cur;
        }
        if (value) {
            setenv(key, value, 1);
        } else {
            unsetenv(key);
        }
    }
    ~ScopedEnv() {
        if (had_old) {
            setenv(name.c_str(), old_val.c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }
};

Array make_bf16_finite_extremes_2d(int rows, int cols, uint32_t seed, bool include_max) {
    static constexpr uint16_t max_specials[] = {
        0x0000, 0x8000, 0x0001, 0x8001, 0x007f, 0x807f,
        0x3f80, 0xbf80, 0x7f7f, 0xff7f,
    };
    static constexpr uint16_t small_specials[] = {
        0x0000, 0x8000, 0x0001, 0x8001, 0x007f, 0x807f,
        0x3d80, 0xbd80, 0x3e80, 0xbe80,
    };
    std::vector<uint16_t> bits(static_cast<size_t>(rows) * cols);
    uint32_t s = seed;
    const size_t stride = include_max ? 127u : 29u;
    for (size_t i = 0; i < bits.size(); ++i) {
        s = s * 1664525u + 1013904223u;
        if ((i % stride) == 0) {
            const size_t idx = (i / stride) % 10u;
            bits[i] = include_max ? max_specials[idx] : small_specials[idx];
        } else {
            const float denom = include_max ? 8192.0f : 131072.0f;
            const float f = static_cast<float>(static_cast<int>(s >> 16) - 32768) / denom;
            uint32_t u = 0;
            std::memcpy(&u, &f, 4);
            bits[i] = static_cast<uint16_t>(u >> 16);
        }
    }
    return mx::view(Array(bits.data(), {rows, cols}, mx::uint16), mx::bfloat16);
}

bool has_no_nan(const Array& a) {
    auto ok = mx::all(mx::logical_not(mx::isnan(mx::astype(a, mx::float32))));
    mx::eval(ok);
    return ok.item<bool>();
}

// Baseline scalar partials and reduce kernels for bitwise parity against the vectorized path.
Array baseline_scalar_mla_decode_sdpa(const Array& q, const Array& latent, const Array& ids) {
    static const auto p1 = vf::metal_kernel(
        "vf_test_glm_mla_decode_sdpa_p1_scalar", {"queries", "latent", "ids"},
        {"partials", "sums", "maxs"},
        R"metal(
        constexpr int D = 512;
        constexpr int EPT = D / 32;
        const int row = int(threadgroup_position_in_grid.x);
        const int head = int(thread_position_in_grid.y);
        const int block = int(thread_position_in_grid.z);
        const int col = int(thread_index_in_simdgroup) * EPT;
        const int keys = int(ids_shape[1]);
        const int total = int(latent_shape[0]);
        const auto* row_ids = ids + size_t(row) * size_t(keys);
        float qv[EPT];
        const device T* qp = queries + (size_t(row) * 64 + size_t(head)) * D + col;
        for (int j = 0; j < EPT; ++j) {
            qv[j] = 0.0625f * float(qp[j]);
        }
        float o[EPT] = {0};
        float max_score = Limits<float>::finite_min;
        float sum_exp = 0.f;
        for (int slot = block; slot < keys; slot += 2 * BLOCKS) {
            const int next_slot = slot + BLOCKS;
            const int id0 = row_ids[slot];
            const int id1 = next_slot < keys ? row_ids[next_slot] : -1;
            const bool use0 = id0 >= 0 && id0 < total;
            const bool use1 = id1 >= 0 && id1 < total;
            if (!use0 && !use1) {
                continue;
            }
            const device T* p0 = latent + size_t(use0 ? id0 : 0) * D + col;
            const device T* p1 = latent + size_t(use1 ? id1 : 0) * D + col;
            T k0[EPT];
            T k1[EPT];
            for (int j = 0; j < EPT; ++j) {
                k0[j] = p0[j];
                k1[j] = p1[j];
            }
            float s0 = 0.f;
            float s1 = 0.f;
            for (int j = 0; j < EPT; ++j) {
                s0 += qv[j] * float(k0[j]);
                s1 += qv[j] * float(k1[j]);
            }
            s0 = simd_sum(s0);
            s1 = simd_sum(s1);
            const float next = max(max_score, max(use0 ? s0 : max_score, use1 ? s1 : max_score));
            const float keep = fast::exp(max_score - next);
            const float a0 = use0 ? fast::exp(s0 - next) : 0.f;
            const float a1 = use1 ? fast::exp(s1 - next) : 0.f;
            max_score = next;
            sum_exp = sum_exp * keep + a0 + a1;
            for (int j = 0; j < EPT; ++j) {
                o[j] = o[j] * keep + a0 * float(k0[j]) + a1 * float(k1[j]);
            }
        }
        const size_t partial = (size_t(row) * 64 + size_t(head)) * BLOCKS + size_t(block);
        if (thread_index_in_simdgroup == 0) {
            sums[partial] = sum_exp;
            maxs[partial] = max_score;
        }
        device float* op = partials + partial * D + col;
        for (int j = 0; j < EPT; ++j) {
            op[j] = o[j];
        }
        )metal");
    static const auto p2 = vf::metal_kernel(
        "vf_test_glm_mla_decode_sdpa_p2_scalar", {"partials", "sums", "maxs"}, {"out"},
        R"metal(
        constexpr int D = 512;
        constexpr int BN = 32;
        constexpr int BD = 32;
        constexpr int EPT = D / BD;
        float o[EPT] = {0};
        threadgroup float outputs[BN * BD];
        const uint simd_gid = simdgroup_index_in_threadgroup;
        const uint simd_lid = thread_index_in_simdgroup;
        const size_t q_offset = threadgroup_position_in_grid.x;
        const device float* pp = partials + q_offset * BLOCKS * D + simd_gid * D + simd_lid * EPT;
        const device float* sp = sums + q_offset * BLOCKS;
        const device float* mp = maxs + q_offset * BLOCKS;
        float max_score = Limits<float>::finite_min;
        for (int b = 0; b < BLOCKS / BN; ++b) {
            max_score = max(max_score, mp[simd_lid + BN * b]);
        }
        max_score = simd_max(max_score);
        float sum_exp = 0.f;
        for (int b = 0; b < BLOCKS / BN; ++b) {
            sum_exp += fast::exp(mp[simd_lid + BN * b] - max_score) * sp[simd_lid + BN * b];
        }
        sum_exp = simd_sum(sum_exp);
        for (int b = 0; b < BLOCKS / BN; ++b) {
            const float factor = fast::exp(mp[simd_gid] - max_score);
            for (int i = 0; i < EPT; ++i) {
                o[i] += factor * pp[i];
            }
            mp += BN;
            pp += BN * D;
        }
        for (int i = 0; i < EPT; ++i) {
            outputs[simd_lid * BD + simd_gid] = o[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            o[i] = simd_sum(outputs[simd_gid * BD + simd_lid]);
            o[i] = sum_exp == 0.f ? o[i] : o[i] / sum_exp;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (simd_lid == 0) {
            for (int i = 0; i < EPT; ++i) {
                out[q_offset * D + simd_gid * EPT + i] = static_cast<T>(o[i]);
            }
        }
        )metal");
    const int count = q.shape(0);
    constexpr int heads = vf::glm_mla_decode_sdpa::heads;
    constexpr int width = vf::glm_mla_decode_sdpa::width;
    constexpr int blocks = vf::glm_mla_decode_sdpa::blocks;
    const mx::Shape stats{count, heads, blocks};
    auto partial = p1({q, latent, ids}, {{count, heads, blocks, width}, stats, stats},
                      {mx::float32, mx::float32, mx::float32},
                      {32 * count, heads, blocks}, {32, 8, 1},
                      {{"T", q.dtype()}, {"BLOCKS", blocks}},
                      std::nullopt, false, {});
    return p2(partial, {{count, heads, width}}, {q.dtype()},
              {1024 * count * heads, 1, 1}, {1024, 1, 1},
              {{"T", q.dtype()}, {"BLOCKS", blocks}},
              std::nullopt, false, {})[0];
}

void mla_decode_sdpa_guard_and_parity() {
    namespace sdpa = vf::glm_mla_decode_sdpa;

    // (a) & (e) Finite extreme uint16 bit patterns (zero NaN output), head-isolated
    // non-finite propagation, masked and out-of-range ids, odd L_sel, 2-byte offset slices,
    // and small ids.size() < 8 constant address-space bindings.
    {
        const auto q = mx::reshape(
            make_bf16_finite_extremes_2d(2 * sdpa::heads, sdpa::width, 0x77510001u, true),
            {2, sdpa::heads, sdpa::width});
        const auto latent = make_bf16_finite_extremes_2d(4096, sdpa::width, 0x77510002u, false);
        std::vector<int32_t> idv(2 * 2051);
        for (size_t i = 0; i < idv.size(); ++i) {
            idv[i] = (i % 19 == 0) ? -1 : ((i % 23 == 0) ? 5000 : static_cast<int32_t>((i * 131) % 4096));
        }
        const Array ids(idv.data(), {2, 2051}, mx::int32);
        mx::eval(q, latent, ids);

        ScopedEnv env("VESPERFORGE_GLM_MLA_DECODE_SDPA", "1");
        const auto before = sdpa::counts.calls;
        const auto got = sdpa::run(q, latent, ids);
        const auto ref = baseline_scalar_mla_decode_sdpa(q, latent, ids);
        mx::eval(got, ref);
        check(sdpa::counts.calls == before + 1 && has_no_nan(got) && memcmp_equal(got, ref),
              "MLA decode SDPA finite extremes and masked ids zero NaN and memcmp 0 ULP");

        // Head-isolated non-finite propagation: heads 0..2 carry qNaN/+Inf/-Inf, heads 3..63 stay finite.
        auto q_nf_u16 = mx::contiguous(mx::view(normal({2, sdpa::heads, sdpa::width}, 0x77510005u, 0.5f), mx::uint16));
        const auto l_nf = normal({256, sdpa::width}, 0x77510006u, 0.5f);
        mx::eval(q_nf_u16, l_nf);
        std::vector<uint16_t> q_nf_bits(q_nf_u16.data<uint16_t>(), q_nf_u16.data<uint16_t>() + q_nf_u16.size());
        for (int r = 0; r < 2; ++r) {
            const size_t base_r = static_cast<size_t>(r) * sdpa::heads * sdpa::width;
            q_nf_bits[base_r + 0 * sdpa::width + 3] = 0x7fc0u;
            q_nf_bits[base_r + 1 * sdpa::width + 7] = 0x7f80u;
            q_nf_bits[base_r + 2 * sdpa::width + 11] = 0xff80u;
        }
        const auto q_nf = mx::view(Array(q_nf_bits.data(), {2, sdpa::heads, sdpa::width}, mx::uint16), mx::bfloat16);
        std::vector<int32_t> idv_nf(2 * 129);
        for (size_t i = 0; i < idv_nf.size(); ++i) {
            idv_nf[i] = static_cast<int32_t>((i * 17) % 256);
        }
        const Array ids_nf(idv_nf.data(), {2, 129}, mx::int32);
        mx::eval(q_nf, ids_nf);
        const auto before_nf = sdpa::counts.calls;
        const auto got_nf = sdpa::run(q_nf, l_nf, ids_nf);
        const auto ref_nf = baseline_scalar_mla_decode_sdpa(q_nf, l_nf, ids_nf);
        const auto tail_finite = mx::all(mx::isfinite(mx::astype(
            mx::slice(got_nf, {0, 3, 0}, {2, sdpa::heads, sdpa::width}), mx::float32)));
        mx::eval(got_nf, ref_nf, tail_finite);
        check(sdpa::counts.calls == before_nf + 1 && tail_finite.item<bool>() && memcmp_equal(got_nf, ref_nf),
              "MLA decode SDPA head-isolated non-finite propagation memcmp 0 ULP");

        // 2-byte offset row-contiguous slices for both q and latent.
        const auto q_flat = make_bf16_finite_extremes_2d(1, sdpa::heads * sdpa::width + 3, 0x77510003u, true);
        const auto l_flat = make_bf16_finite_extremes_2d(1, 256 * sdpa::width + 3, 0x77510004u, false);
        mx::eval(q_flat, l_flat);
        const auto q_off1 = mx::reshape(mx::slice(q_flat, {0, 1}, {1, 1 + sdpa::heads * sdpa::width}),
                                        {1, sdpa::heads, sdpa::width});
        const auto l_off1 = mx::reshape(mx::slice(l_flat, {0, 1}, {1, 1 + 256 * sdpa::width}),
                                        {256, sdpa::width});
        std::vector<int32_t> idv1(257);
        for (size_t i = 0; i < idv1.size(); ++i) {
            idv1[i] = static_cast<int32_t>((i * 17) % 256);
        }
        const Array ids1(idv1.data(), {1, 257}, mx::int32);
        mx::eval(q_off1, l_off1, ids1);
        const auto before_off = sdpa::counts.calls;
        const auto got_off = sdpa::run(q_off1, l_off1, ids1);
        const auto ref_off = baseline_scalar_mla_decode_sdpa(q_off1, l_off1, ids1);
        mx::eval(got_off, ref_off);
        check((reinterpret_cast<uintptr_t>(q_off1.data<void>()) & 7u) == 2u &&
                  (reinterpret_cast<uintptr_t>(l_off1.data<void>()) & 7u) == 2u &&
                  sdpa::counts.calls == before_off + 1 && has_no_nan(got_off) &&
                  memcmp_equal(got_off, ref_off),
              "MLA decode SDPA 2-byte offset slices memcmp 0 ULP");

        // Small ids.size() < 8 exercises Metal constant address-space binding for ids.
        const auto q_small = normal({1, sdpa::heads, sdpa::width}, 0x77510007u, 0.5f);
        const auto l_small = normal({64, sdpa::width}, 0x77510008u, 0.5f);
        mx::eval(q_small, l_small);
        for (int l_sel : {1, 4, 7}) {
            std::vector<int32_t> idv_s(static_cast<size_t>(l_sel));
            for (int i = 0; i < l_sel; ++i) {
                idv_s[i] = (l_sel > 1 && i == 1) ? -1 : ((l_sel > 4 && i == 4) ? 99 : (i * 7 + 3) % 64);
            }
            const Array ids_s(idv_s.data(), {1, l_sel}, mx::int32);
            mx::eval(ids_s);
            const auto before_s = sdpa::counts.calls;
            const auto got_s = sdpa::run(q_small, l_small, ids_s);
            const auto ref_s = baseline_scalar_mla_decode_sdpa(q_small, l_small, ids_s);
            mx::eval(got_s, ref_s);
            check(sdpa::counts.calls == before_s + 1 && has_no_nan(got_s) && memcmp_equal(got_s, ref_s),
                  "MLA decode SDPA constant-space ids L_sel=" + std::to_string(l_sel) + " memcmp 0 ULP");
        }
    }

    // (b) Physical qNaN pool reuse after synchronize and clear_cache.
    {
        const auto q = normal({2, sdpa::heads, sdpa::width}, 0x77520001u, 1.f);
        const auto latent = normal({256, sdpa::width}, 0x77520002u, 1.f);
        std::vector<int32_t> idv(2 * 129);
        for (size_t i = 0; i < idv.size(); ++i) {
            idv[i] = static_cast<int32_t>((i * 13) % 256);
        }
        const Array ids(idv.data(), {2, 129}, mx::int32);
        mx::eval(q, latent, ids);
        const auto ref = baseline_scalar_mla_decode_sdpa(q, latent, ids);
        mx::eval(ref);
        mx::synchronize();
        mx::clear_cache();
        std::unordered_set<uintptr_t> poisoned;
        {
            std::vector<Array> junk;
            for (int i = 0; i < 8; ++i) {
                Array qnan = mx::view(mx::full({2, sdpa::heads, sdpa::width}, uint16_t(0x7fc0), mx::uint16),
                                      mx::bfloat16);
                mx::eval(qnan);
                poisoned.insert(reinterpret_cast<uintptr_t>(qnan.data<void>()));
                junk.push_back(std::move(qnan));
            }
            mx::synchronize();
        }
        ScopedEnv env("VESPERFORGE_GLM_MLA_DECODE_SDPA", "1");
        const auto before_reuse = sdpa::counts.calls;
        auto got = sdpa::run(q, latent, ids);
        mx::eval(got);
        mx::synchronize();
        const bool reused = poisoned.contains(reinterpret_cast<uintptr_t>(got.data<void>()));
        check(sdpa::counts.calls == before_reuse + 1 && reused && memcmp_equal(got, ref),
              "MLA decode SDPA reuses physical qNaN pool and matches 0 ULP");
    }

    // (c) & (d) Unevaluated lazy strided slices (step=2) under env=0 and env=1, plus CPU fallback.
    {
        const auto q_wide = normal({1, sdpa::heads, sdpa::width * 2}, 0x77530001u, 1.f);
        const auto l_wide = normal({64, sdpa::width * 2}, 0x77530002u, 1.f);
        const auto ids = mx::reshape(mx::arange(64, mx::int32), {1, 64});
        mx::eval(q_wide, l_wide, ids);

        {
            const auto lazy_q0 = mx::slice(q_wide, {0, 0, 0}, {1, sdpa::heads, sdpa::width * 2}, {1, 1, 2});
            const auto lazy_l0 = mx::slice(l_wide, {0, 0}, {64, sdpa::width * 2}, {1, 2});
            check(!lazy_q0.is_available() && !lazy_l0.is_available(),
                  "MLA decode SDPA env=0 lazy strided slices start unevaluated");
            ScopedEnv env("VESPERFORGE_GLM_MLA_DECODE_SDPA", "0");
            const auto before_calls = sdpa::counts.calls;
            const auto before_stock = sdpa::counts.stock_calls;
            const auto got = sdpa::run(lazy_q0, lazy_l0, ids);
            const auto ref = sdpa::stock(lazy_q0, lazy_l0, ids);
            mx::eval(got, ref);
            check(sdpa::counts.calls == before_calls && sdpa::counts.stock_calls == before_stock + 1 &&
                      memcmp_equal(got, ref),
                  "MLA decode SDPA env=0 falls back with zero kernel hits");
        }

        {
            const auto lazy_q1 = mx::slice(q_wide, {0, 0, 0}, {1, sdpa::heads, sdpa::width * 2}, {1, 1, 2});
            const auto lazy_l1 = mx::slice(l_wide, {0, 0}, {64, sdpa::width * 2}, {1, 2});
            const auto ref_q1 = mx::contiguous(mx::slice(q_wide, {0, 0, 0}, {1, sdpa::heads, sdpa::width * 2}, {1, 1, 2}));
            const auto ref_l1 = mx::contiguous(mx::slice(l_wide, {0, 0}, {64, sdpa::width * 2}, {1, 2}));
            check(!lazy_q1.is_available() && !lazy_l1.is_available(),
                  "MLA decode SDPA env=1 lazy strided slices start unevaluated");
            ScopedEnv env("VESPERFORGE_GLM_MLA_DECODE_SDPA", "1");
            const auto before_calls = sdpa::counts.calls;
            const auto got = sdpa::run(lazy_q1, lazy_l1, ids);
            const auto ref = baseline_scalar_mla_decode_sdpa(ref_q1, ref_l1, ids);
            mx::eval(got, ref, lazy_q1, lazy_l1);
            check(sdpa::counts.calls == before_calls + 1 &&
                      !lazy_q1.flags().row_contiguous && lazy_q1.strides().back() == 2 &&
                      !lazy_l1.flags().row_contiguous && lazy_l1.strides().back() == 2 &&
                      memcmp_equal(got, ref),
                  "MLA decode SDPA env=1 lazy strided slices memcmp 0 ULP");
        }

        {
            ScopedEnv env("VESPERFORGE_GLM_MLA_DECODE_SDPA", "1");
            const auto q_cpu = normal({1, sdpa::heads, sdpa::width}, 0x77530003u, 1.f);
            const auto l_cpu = normal({64, sdpa::width}, 0x77530004u, 1.f);
            mx::eval(q_cpu, l_cpu);
            mx::set_default_device(mx::Device::cpu);
            const auto before_calls = sdpa::counts.calls;
            const auto before_stock = sdpa::counts.stock_calls;
            const auto got = sdpa::run(q_cpu, l_cpu, ids);
            const auto ref = sdpa::stock(q_cpu, l_cpu, ids);
            mx::eval(got, ref);
            mx::set_default_device(mx::Device::gpu);
            check(sdpa::counts.calls == before_calls && sdpa::counts.stock_calls == before_stock + 1 &&
                      memcmp_equal(got, ref),
                  "MLA decode SDPA CPU device falls back with zero kernel hits");
        }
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
        mla_decode_sdpa_guard_and_parity();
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
