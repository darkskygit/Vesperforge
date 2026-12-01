// GLM-5.3 long-context sparse MLA decode: pool scoring, top-512 pool selection,
// sparse latent attention and the latent append, at depths up to L = 200,000.
//
// Checks (always, bitwise):
//   * row-tiled scores of a BF16 pool bank == those of its FP32 promotion (raw bits)
//   * head-tiled scores (staged and direct keys, 8..64 pools per threadgroup, BF16 and
//     FP32 banks) == row-tiled scores (raw bits)
//   * top-512 indices from either scoring kernel == stock argpartition select, at rows
//     1..4, on random, heavily tied, all-zero and NaN-carrying banks
//   * select_decode through its probe on BF16 and FP32 banks
//
// With --bench it times each operator for 11 MLA layers (distinct banks and latents, so
// nothing stays in the system cache between layers) at L = 65,536, 131,072 and 200,000,
// reporting microseconds per layer and effective GB/s, then the full decode selector
// chain before and after.
//
// c++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" \
//   -isystem "$MLX_ROOT/include/metal_cpp" tests/native_glm_longctx.cpp \
//   -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o target/native_glm_longctx
// target/native_glm_longctx [--bench]

#include "glm_batch.hpp"
#include "glm_mmap_embed.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace {
namespace mx = mlx::core;
namespace glm = vf::glm53;
using vf::Array;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    failures += !ok;
}

bool same_bits(const Array& a, const Array& b) {
    if (a.shape() != b.shape() || a.dtype() != b.dtype()) {
        return false;
    }
    const auto bits = a.itemsize() == 2 ? mx::uint16 : mx::uint32;
    return mx::array_equal(mx::view(a, bits), mx::view(b, bits)).item<bool>();
}

Array normal(mx::Shape shape, uint64_t seed, float scale = 1.f) {
    return mx::random::normal(shape, mx::float32, 0.f, scale, mx::random::key(seed));
}

Array bf16(const Array& x) { return mx::astype(x, mx::bfloat16); }

struct Inputs {
    Array q, weights, bank;
};

// Index queries [rows, 32, 128] and head weights [rows, 32] as the decode layer makes
// them (BF16), with a BF16 pool bank [pools, 128].
Inputs inputs(int rows, int pools, uint64_t seed) {
    auto q = bf16(normal({rows, glm::index_heads, glm::index_dim}, seed));
    auto weights = bf16(normal({rows, glm::index_heads}, seed + 1, 0.1f));
    auto bank = bf16(normal({pools, glm::index_dim}, seed + 2));
    mx::eval(q, weights, bank);
    return {q, weights, bank};
}

void check_selection(const std::string& name, const Inputs& in, int rows) {
    const int pools = in.bank.shape(0);
    const int context = pools * glm::pool_width;
    const int past = context - rows;
    const auto f32 = mx::astype(in.bank, mx::float32);
    const auto scores16 = glm::decode_pool_scores(in.q, in.weights, in.bank);
    const auto scores32 = glm::decode_pool_scores(in.q, in.weights, f32);
    check(same_bits(scores16, scores32), name + " BF16 bank scores == FP32 bank scores");
    for (bool f32_bank : {false, true}) {
        const auto& bank = f32_bank ? f32 : in.bank;
        check(same_bits(glm::decode_pool_scores_heads(in.q, in.weights, bank), scores32),
              name + " head-tiled scores (" + (f32_bank ? "FP32" : "BF16") +
                  " bank) == row-tiled scores");
        for (int stage : {0, 1}) {
            for (int per_group : {8, 64}) {
                check(same_bits(glm::decode_pool_scores_heads(in.q, in.weights, bank,
                                                              stage, per_group), scores32),
                      name + " head-tiled stage=" + std::to_string(stage) + " P=" +
                          std::to_string(per_group) + (f32_bank ? " FP32" : " BF16") +
                          " bank == row-tiled scores");
            }
        }
    }
    const auto stock = glm::select(in.q, in.weights, f32, past, rows, context);
    const auto old_ids = glm::decode_pool_indices(scores32, past, context);
    const auto plain = glm::fast_decode_select(in.q, in.weights, in.bank, past, context, false);
    const auto heads = glm::fast_decode_select(in.q, in.weights, in.bank, past, context, true);
    check(mx::array_equal(old_ids, stock).item<bool>(), name + " FP32-bank indices == stock");
    check(mx::array_equal(plain, stock).item<bool>(), name + " BF16-bank indices == stock");
    check(mx::array_equal(heads, stock).item<bool>(), name + " head-tiled indices == stock");
}

void run_checks() {
    for (int rows = 1; rows <= 4; ++rows) {
        for (int pools : {513, 4099, 50'000, 65'536}) {
            const auto tag = "rows=" + std::to_string(rows) + " pools=" + std::to_string(pools);
            auto in = inputs(rows, pools, 0x4c6f6e67u + rows * 131 + pools);
            check_selection("random " + tag, in, rows);
            // Few distinct bank rows: many exact score ties around the cutoff.
            auto tied = mx::take(in.bank, mx::remainder(mx::arange(pools, mx::int32), Array(97)), 0);
            mx::eval(tied);
            check_selection("tied " + tag, {in.q, in.weights, tied}, rows);
            if (pools == 50'000) {
                auto zeros = mx::zeros({pools, glm::index_dim}, mx::bfloat16);
                check_selection("zero " + tag, {in.q, in.weights, zeros}, rows);
                auto nan_rows = mx::expand_dims(mx::remainder(mx::arange(pools, mx::int32),
                                                              Array(1013)) == 0, 1);
                auto nans = mx::where(nan_rows, Array(std::numeric_limits<float>::quiet_NaN(),
                                                      mx::bfloat16), in.bank);
                mx::eval(nans);
                check_selection("NaN " + tag, {in.q, in.weights, nans}, rows);
            }
        }
    }
    for (bool bf16_bank : {true, false}) {
        for (int rows = 1; rows <= 4; ++rows) {
            auto in = inputs(rows, 50'000, 0x73656c65u + rows);
            auto bank = bf16_bank ? in.bank : mx::astype(in.bank, mx::float32);
            const int context = 200'000, past = context - rows;
            const auto before = glm::fast_select_counts;
            auto ids = glm::select_decode(in.q, in.weights, bank, past, rows, context);
            auto stock = glm::select(in.q, in.weights, mx::astype(bank, mx::float32), past, rows,
                                     context);
            const bool fast = glm::fast_select_counts.calls == before.calls + 1;
            check(fast && mx::array_equal(ids, stock).item<bool>(),
                  std::string("select_decode ") + (bf16_bank ? "BF16" : "FP32") +
                      " bank rows=" + std::to_string(rows) + " takes the fast route and matches");
        }
    }
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// Microseconds per call: `build` returns the outputs of `calls` operator calls, all
// evaluated together, median over iterations.
double time_us(const std::function<std::vector<Array>()>& build, int calls, int iters = 25) {
    for (int i = 0; i < 3; ++i) {
        mx::eval(build());
    }
    std::vector<double> samples;
    for (int i = 0; i < iters; ++i) {
        auto outputs = build();
        const auto start = std::chrono::steady_clock::now();
        mx::eval(outputs);
        const auto stop = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::micro>(stop - start).count() / calls);
    }
    return median(samples);
}

void bench_depth(int context) {
    constexpr int mla_layers = 11;
    const int pools = context / glm::pool_width;
    const int past = context - 1;
    std::vector<Array> q, weights, banks16, banks32, latents, queries;
    for (int layer = 0; layer < mla_layers; ++layer) {
        auto in = inputs(1, pools, 0x62656e63u + layer * 7 + context);
        q.push_back(in.q);
        weights.push_back(in.weights);
        banks16.push_back(in.bank);
        banks32.push_back(mx::astype(in.bank, mx::float32));
        latents.push_back(bf16(normal({context, glm::rank}, 0x6c6174u + layer, 0.5f)));
        queries.push_back(bf16(normal({1, glm::heads, glm::rank}, 0x717279u + layer, 0.5f)));
    }
    mx::eval(banks32);
    mx::eval(latents);
    mx::eval(queries);
    std::vector<Array> scores32, ids;
    for (int l = 0; l < mla_layers; ++l) {
        scores32.push_back(glm::decode_pool_scores(q[l], weights[l], banks32[l]));
        ids.push_back(glm::decode_pool_indices(scores32.back(), past, context));
    }
    mx::eval(scores32);
    mx::eval(ids);

    const auto per_layer = [&](auto&& op) {
        return [&, op] {
            std::vector<Array> out;
            for (int l = 0; l < mla_layers; ++l) out.push_back(op(l));
            return out;
        };
    };
    const double mb32 = pools * 128.0 * 4 / 1e6, mb16 = mb32 / 2;
    // Interleaved rounds against the shared machine's background load: median per variant.
    enum { score_rows32, score_rows16, score_heads32, score_heads16, idx_decode,
           stock_select, sdpa, chain_old, chain_new, variants };
    std::vector<std::function<std::vector<Array>()>> builds(variants);
    builds[score_rows32] = per_layer([&](int l) {
        return glm::decode_pool_scores(q[l], weights[l], banks32[l]); });
    builds[score_rows16] = per_layer([&](int l) {
        return glm::decode_pool_scores(q[l], weights[l], banks16[l]); });
    builds[score_heads32] = per_layer([&](int l) {
        return glm::decode_pool_scores_heads(q[l], weights[l], banks32[l]); });
    builds[score_heads16] = per_layer([&](int l) {
        return glm::decode_pool_scores_heads(q[l], weights[l], banks16[l]); });
    builds[idx_decode] = per_layer([&](int l) {
        return glm::decode_pool_indices(scores32[l], past, context); });
    builds[stock_select] = per_layer([&](int l) {
        return glm::select(q[l], weights[l], banks32[l], past, 1, context); });
    builds[sdpa] = per_layer([&](int l) {
        return vf::glm_mla_decode_sdpa::run(queries[l], latents[l], ids[l]); });
    builds[chain_old] = per_layer([&](int l) {
        auto s = glm::decode_pool_scores(q[l], weights[l], banks32[l]);
        auto i = glm::decode_pool_indices(s, past, context);
        return vf::glm_mla_decode_sdpa::run(queries[l], latents[l], i); });
    builds[chain_new] = per_layer([&](int l) {
        auto i = glm::fast_decode_select(q[l], weights[l], banks16[l], past, context, true);
        return vf::glm_mla_decode_sdpa::run(queries[l], latents[l], i); });
    std::vector<std::vector<double>> rounds(variants);
    for (int round = 0; round < 5; ++round) {
        for (int v = 0; v < variants; ++v) {
            rounds[v].push_back(time_us(builds[v], mla_layers, v == stock_select ? 5 : 15));
        }
    }
    std::vector<double> t(variants);
    for (int v = 0; v < variants; ++v) t[v] = median(rounds[v]);
    const auto t_score32 = t[score_rows32], t_score16 = t[score_rows16];
    const auto t_heads32 = t[score_heads32], t_heads16 = t[score_heads16];
    const auto t_idx = t[idx_decode], t_stock = t[stock_select];
    const auto t_sdpa = t[sdpa], t_old = t[chain_old], t_new = t[chain_new];

    // Latent append: one decode row into a [context + 64, 512] buffer per layer.
    std::vector<glm::Rows> rows;
    for (int l = 0; l < mla_layers; ++l) {
        rows.emplace_back(context + 4096);
        rows.back().append(latents[l]);
        mx::eval(*rows.back().storage());
    }
    const auto row = bf16(normal({1, glm::rank}, 0x726f77u));
    mx::eval(row);
    std::vector<double> samples;
    for (int iter = 0; iter < 40; ++iter) {
        std::vector<Array> roots;
        for (auto& r : rows) {
            r.append(row);
            roots.push_back(r.active());
        }
        const auto start = std::chrono::steady_clock::now();
        mx::eval(roots);
        const auto stop = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::micro>(stop - start).count() /
                          mla_layers);
    }
    const auto t_append = median(samples);

    std::printf("\nL=%d pools=%d (per MLA layer, median; x11 for one decode token)\n",
                context, pools);
    std::printf("  pool scores FP32 bank   %8.1f us  %6.1f GB/s (%.1f MB)\n",
                t_score32, mb32 / t_score32 * 1e3, mb32);
    std::printf("  pool scores BF16 bank   %8.1f us  %6.1f GB/s (%.1f MB)  %+.1f%%\n",
                t_score16, mb16 / t_score16 * 1e3, mb16, (t_score32 / t_score16 - 1) * 100);
    std::printf("  head-tiled FP32 bank    %8.1f us  %6.1f GB/s  %+.1f%%\n",
                t_heads32, mb32 / t_heads32 * 1e3, (t_score32 / t_heads32 - 1) * 100);
    std::printf("  head-tiled BF16 bank    %8.1f us  %6.1f GB/s  %+.1f%%\n",
                t_heads16, mb16 / t_heads16 * 1e3, (t_score32 / t_heads16 - 1) * 100);
    std::printf("  top-512 decode kernel   %8.1f us\n", t_idx);
    std::printf("  stock argpartition sel. %8.1f us\n", t_stock);
    std::printf("  sparse MLA attention    %8.1f us\n", t_sdpa);
    std::printf("  latent append (1 row)   %8.1f us\n", t_append);
    std::printf("  chain before            %8.1f us  (x11 = %.3f ms/token)\n", t_old,
                t_old * 11 / 1e3);
    std::printf("  chain after             %8.1f us  (x11 = %.3f ms/token)  %+.1f%%\n", t_new,
                t_new * 11 / 1e3, (t_old / t_new - 1) * 100);
}

// Head-tiled scoring layouts at one decode row: staged or direct keys, pools per group.
void sweep_head_tiles(int context) {
    constexpr int mla_layers = 11;
    const int pools = context / glm::pool_width;
    std::vector<Array> q, weights, banks;
    for (int layer = 0; layer < mla_layers; ++layer) {
        auto in = inputs(1, pools, 0x73777000u + layer);
        q.push_back(in.q);
        weights.push_back(in.weights);
        banks.push_back(in.bank);
    }
    std::printf("\nhead-tiled scoring sweep, L=%d, BF16 bank, one row (us per layer)\n", context);
    for (int round = 0; round < 3; ++round) {
        std::printf("  round %d:", round);
        const auto rows_tiled = time_us([&] {
            std::vector<Array> out;
            for (int l = 0; l < mla_layers; ++l)
                out.push_back(glm::decode_pool_scores(q[l], weights[l], banks[l]));
            return out; }, mla_layers, 15);
        std::printf(" rows-tiled %.1f |", rows_tiled);
        for (int stage : {0, 1}) {
            for (int per_group : {8, 16, 32, 64}) {
                if (stage && per_group > 32) continue;
                const auto t = time_us([&] {
                    std::vector<Array> out;
                    for (int l = 0; l < mla_layers; ++l)
                        out.push_back(glm::decode_pool_scores_heads(q[l], weights[l], banks[l],
                                                                    stage, per_group));
                    return out; }, mla_layers, 15);
                std::printf(" s%d/P%d %.1f", stage, per_group, t);
            }
        }
        std::printf("\n");
    }
}

// One decode token's embedding: the mapped host table (host copy of 4,352 bytes, upload,
// dequantize) against the resident table (take + dequantize on the device). Each sample
// evaluates the embedding alone, so it includes one GPU round trip either way.
void bench_embed() {
    constexpr int vocabulary = glm::vocabulary, packed = 1024, groups = 64;
    std::vector<uint32_t> weight(size_t(vocabulary) * packed);
    std::vector<uint16_t> scales(size_t(vocabulary) * groups), biases(scales.size());
    std::mt19937 rng(7);
    for (auto& v : weight) v = rng();
    for (size_t i = 0; i < scales.size(); ++i) {
        scales[i] = 0x3c00u + (rng() & 0xffu);  // small positive BF16
        biases[i] = 0xbc00u + (rng() & 0xffu);
    }
    vf::glm_mmap_embed::Source source{reinterpret_cast<const uint8_t*>(weight.data()),
                                      reinterpret_cast<const uint8_t*>(scales.data()),
                                      reinterpret_cast<const uint8_t*>(biases.data())};
    const Array w(weight.begin(), {vocabulary, packed}, mx::uint32);
    const auto s = mx::view(Array(scales.begin(), {vocabulary, groups}, mx::uint16), mx::bfloat16);
    const auto b = mx::view(Array(biases.begin(), {vocabulary, groups}, mx::uint16), mx::bfloat16);
    mx::eval(w);
    mx::eval(s);
    mx::eval(b);
    const auto resident = [&](uint32_t id) {
        const Array ids(&id, {1}, mx::uint32);
        return mx::dequantize(mx::take(w, ids, 0), mx::take(s, ids, 0), mx::take(b, ids, 0), 64, 8);
    };
    bool equal = true;
    std::vector<double> mapped_us, resident_us, mapped_build_us, resident_build_us;
    for (int i = 0; i < 400; ++i) {
        const uint32_t id = rng() % vocabulary;
        for (int arm = 0; arm < 2; ++arm) {
            const auto start = std::chrono::steady_clock::now();
            auto x = arm ? resident(id)
                         : vf::glm_mmap_embed::lookup(source, std::span<const uint32_t>(&id, 1),
                                                      vocabulary);
            const auto built = std::chrono::steady_clock::now();
            mx::eval(x);
            const auto stop = std::chrono::steady_clock::now();
            (arm ? resident_build_us : mapped_build_us)
                .push_back(std::chrono::duration<double, std::micro>(built - start).count());
            (arm ? resident_us : mapped_us)
                .push_back(std::chrono::duration<double, std::micro>(stop - start).count());
            if (i < 16 && arm) {
                equal = equal && same_bits(x, vf::glm_mmap_embed::lookup(
                    source, std::span<const uint32_t>(&id, 1), vocabulary));
            }
        }
    }
    check(equal, "resident embedding == mapped embedding");
    std::printf("\ndecode token embedding (median of 400, us): mapped build %.1f total %.1f | "
                "resident build %.1f total %.1f\n",
                median(mapped_build_us), median(mapped_us), median(resident_build_us),
                median(resident_us));
}

// One 1,024-row prefill chunk at depth `context`: the long indexer (BF16 scores after
// FP32 accumulation), top-512 radix selection and indexed NAX attention for one MLA
// layer (the --glm-sparse-nax route).
void bench_prefill(int context) {
    constexpr int rows = 1024;
    const int pools = context / glm::pool_width;
    const int past = context - rows;
    auto in = inputs(rows, pools, 0x70726566u + context);
    auto latent = bf16(normal({context, glm::rank}, 0x6c6174u, 0.5f));
    auto embedded = bf16(normal({glm::heads, rows, glm::rank}, 0x656d62u, 0.5f));
    mx::eval(latent);
    mx::eval(embedded);
    if (!vf::glm_sparse_nax::supported(embedded, latent) ||
        !vf::glm_sparse_nax::supports_long_selector(in.q, in.weights, in.bank)) {
        std::printf("\nprefill L=%d: NAX long route unavailable here\n", context);
        return;
    }
    auto scores = vf::glm_sparse_nax::long_negative_scores(in.q, in.weights, in.bank, past,
                                                           glm::pool_width);
    mx::eval(scores);
    auto ids = vf::glm_prefill_select::radix(scores, past, context);
    mx::eval(ids);
    const auto t_score = time_us([&] {
        return std::vector<Array>{vf::glm_sparse_nax::long_negative_scores(
            in.q, in.weights, in.bank, past, glm::pool_width)}; }, 1, 9);
    const auto t_select = time_us([&] {
        return std::vector<Array>{vf::glm_prefill_select::radix(scores, past, context)}; }, 1, 9);
    const auto t_attn = time_us([&] {
        return std::vector<Array>{vf::glm_sparse_nax::attention(embedded, latent, ids, past,
                                                                0.0625f)}; }, 1, 9);
    const double tflop = 2.0 * rows * pools * glm::index_heads * glm::index_dim / 1e12;
    std::printf("\nprefill chunk Q=%d at L=%d (per MLA layer; x11 per chunk)\n", rows, context);
    std::printf("  indexer scores [%d x %d]  %9.1f us  %5.2f TFLOP/s\n", rows, pools, t_score,
                tflop / t_score * 1e6);
    std::printf("  top-512 radix select       %9.1f us\n", t_select);
    std::printf("  indexed NAX attention      %9.1f us\n", t_attn);
    std::printf("  total x11                  %9.3f ms\n", (t_score + t_select + t_attn) * 11 / 1e3);
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::string_view(argv[1]) == "--bench";
    if (mx::default_device() != mx::Device::gpu) {
        std::printf("SKIP needs a Metal GPU\n");
        return 0;
    }
    run_checks();
    if (argc > 1 && std::string_view(argv[1]) == "--sweep") {
        sweep_head_tiles(200'000);
        sweep_head_tiles(65'536);
    }
    if (bench) {
        for (int context : {65'536, 131'072, 200'000}) {
            bench_depth(context);
        }
        for (int context : {65'536, 131'072, 200'000}) {
            bench_prefill(context);
        }
        bench_embed();
    }
    std::printf("%s (%d failures)\n", failures ? "FAILED" : "OK", failures);
    return failures ? 1 : 0;
}
