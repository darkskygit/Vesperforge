#include "glm_cohort_prefill.hpp"
#include "mlx/config.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace vf;
using Clock = std::chrono::steady_clock;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class Run>
double median_ms(Run run) {
    std::vector<double> times;
    for (int i = -2; i < 9; ++i) {
        const auto start = Clock::now();
        run();
        const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (i >= 0) times.push_back(elapsed);
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

Array selector_test_scores(int rows, int pools, int past, bool ties) {
    namespace sel = glm_prefill_select;
    auto end = mx::arange(past + 1, past + rows + 1, mx::int32);
    auto pool = mx::arange(pools, mx::int32);
    auto visible = pool < mx::expand_dims(mx::floor_divide(end, Array(sel::width)), 1);
    auto data = ties ? mx::zeros({rows, pools}, mx::bfloat16) :
        mx::astype(mx::random::uniform(-20.f, 3.f, {rows, pools}, mx::float32,
                                      mx::random::key(19)), mx::bfloat16);
    return mx::where(visible, data, Array(std::numeric_limits<float>::infinity(), mx::bfloat16));
}

void test_selector() {
    namespace sel = glm_prefill_select;
    check(sel::probe(), "B1 selector live probe disagrees with stock");
    for (const auto& shape : {std::array{8, 512, 0}, std::array{8, 512, 2043},
                              std::array{8, 40000, 159990}, std::array{8, 40003, 159997},
                              std::array{8, 65536, 262136}, std::array{2048, 512, 0},
                              std::array{1024, 50000, 198976}, std::array{1024, 50003, 198988}}) {
        const auto [rows, pools, past] = shape;
        for (bool ties : {false, true}) {
            auto data = selector_test_scores(rows, pools, past, ties);
            mx::eval(data);
            const int context = past + rows;
            auto candidate = sel::try_select(data, past, rows, pools, sel::width, sel::budget, context);
            check(candidate.has_value(), "B1 selector rejected a supported shape");
            auto ref = sel::stock(data, past, context);
            auto differences = mx::sum(mx::astype(*candidate != ref, mx::int32)).item<int>();
            std::cout << "B1 rows=" << rows << " pools=" << pools << " ties=" << ties
                      << " differences=" << differences;
            if (pools == 50000) {
                const double stock_ms = median_ms([&] { mx::eval(sel::stock(data, past, context)); });
                const double fast_ms = median_ms([&] { mx::eval(sel::radix(data, past, context)); });
                std::cout << " stock_ms=" << stock_ms << " radix_ms=" << fast_ms;
            }
            std::cout << std::endl;
            check(differences == 0, "B1 selected token indices differ");
        }
    }
    setenv("VESPERFORGE_GLM_PREFILL_FAST_SELECT", "0", 1);
    auto data = selector_test_scores(8, 512, 2048, false);
    check(!sel::try_select(data, 2048, 8, 512, 4, 512, 2056), "B1 opt-out ignored");
    unsetenv("VESPERFORGE_GLM_PREFILL_FAST_SELECT");
}
void check_selector_bits(const std::vector<uint16_t>& scores, int rows, int pools,
                         int past, int offset) {
    namespace sel = glm_prefill_select;
    const int count = rows * pools;
    std::vector<uint16_t> storage(offset, 0x7fc0);
    storage.insert(storage.end(), scores.begin(), scores.end());
    auto raw = Array(storage.begin(), {count + offset}, mx::uint16);
    auto data = mx::reshape(mx::view(mx::slice(raw, {offset}, {count + offset}), mx::bfloat16),
                            {rows, pools});
    mx::eval(data);
    check(data.offset() == offset * static_cast<int>(sizeof(uint16_t)),
          "Selector fixture lost its byte offset");

    const int context = past + rows;
    auto output = sel::try_select(data, past, rows, pools, sel::width, sel::budget, context);
    check(output.has_value(), "Selector rejected raw BF16 fixture");
    mx::eval(*output);
    const auto* actual = output->data<int32_t>();
    for (int row = 0; row < rows; ++row) {
        const int end = past + row + 1;
        const int visible = std::min(end / sel::width, pools);
        const int top = std::min(visible, sel::budget);
        const auto score = [&](int pool) {
            return std::bit_cast<float>(uint32_t{scores[row * pools + pool]} << 16);
        };
        std::vector<int> ids(visible);
        std::iota(ids.begin(), ids.end(), 0);
        std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) {
            const float left = score(a), right = score(b);
            return !std::isnan(left) && (std::isnan(right) || left < right);
        });
        ids.resize(top);
        std::sort(ids.begin(), ids.end());
        for (int slot = 0; slot < sel::budget * sel::width; ++slot) {
            const int rank = slot / sel::width;
            const int expected = rank < top ? ids[rank] * sel::width + slot % sel::width : -1;
            check(actual[row * sel::output_width + slot] == expected,
                  "Selector pool differs from stable BF16 order");
        }
        for (int tail = 0; tail < sel::width - 1; ++tail) {
            const int token = end / sel::width * sel::width + tail;
            check(actual[(row + 1) * sel::output_width - (sel::width - 1) + tail] ==
                      (token < end ? token : -1),
                  "Selector partial pool differs at the visibility boundary");
        }
    }
}

void test_selector_boundaries() {
    constexpr int pools = 4099, rows = 3;
    constexpr int past = 4 * (pools - 1) - 1;
    std::vector<uint16_t> scores(rows * pools, 0x3f80);
    // The cutoff bucket contains exactly 3072 then 3073 signed zeros.
    // Strict negative infinity near the end cannot be lost to tie truncation.
    for (int row = 0; row < 2; ++row) {
        for (int id = 0; id < 3072 + row; ++id) {
            scores[row * pools + id] = id % 2 == 0 ? 0x0000 : 0x8000;
        }
        scores[row * pools + pools - 2] = 0xff80;
        scores[row * pools + pools - 1] = 0xff80;
    }
    // The cutoff is NaN in the next row. Distinct NaN payloads must tie.
    constexpr std::array<uint16_t, 8> special{
        0x7fc0, 0xffc1, 0x0000, 0x8000, 0x7f80, 0xff80, 0x0001, 0x8001,
    };
    for (int id = 0; id < pools; ++id) {
        scores[2 * pools + id] = id < 48 ? special[id % special.size()]
                                       : special[id % 2];
    }
    for (int offset : {1, 2}) check_selector_bits(scores, rows, pools, past, offset);

    constexpr int edge_rows = 12, edge_pools = 517;
    std::vector<uint16_t> edge(edge_rows * edge_pools);
    for (int row = 0; row < edge_rows; ++row) {
        for (int id = 0; id < edge_pools; ++id) {
            edge[row * edge_pools + id] = special[(id + row) % special.size()];
        }
    }
    // Four rows at each complete-pool count, with every partial tail length.
    check_selector_bits(edge, edge_rows, edge_pools, 4 * 511 - 1, 1);
}

Array random_array(const mx::Shape& shape, int seed, mx::Dtype dtype = mx::bfloat16,
                   float scale = 1.f) {
    return mx::astype(mx::random::normal(shape, mx::float32, 0.f, scale, mx::random::key(seed)),
                      dtype);
}

int count_differences(const Array& a, const Array& b) {
    const auto bits = a.itemsize() == 2 ? mx::uint16 : mx::uint32;
    return mx::sum(mx::astype(mx::view(a, bits) != mx::view(b, bits), mx::int32)).item<int>();
}

void test_selector_entry() {
    using namespace glm53;
    constexpr int rows = 1024, pools = 50000;
    constexpr int context = pools * pool_width, past = context - rows;
    auto query = random_array({rows, index_heads, index_dim}, 1);
    auto weights = random_array({rows, index_heads}, 2);
    auto bank = random_array({pools, index_dim}, 3);
    mx::eval(query, weights, bank);
    const auto run = [&] { return select_long_nax(query, weights, bank, past, context); };
    setenv("VESPERFORGE_GLM_PREFILL_FAST_SELECT", "0", 1);
    auto expected = run();
    mx::eval(expected);
    const double stock_ms = median_ms([&] { mx::eval(run()); });
    unsetenv("VESPERFORGE_GLM_PREFILL_FAST_SELECT");
    auto actual = run();
    const int differences = count_differences(actual, expected);
    const double fast_ms = median_ms([&] { mx::eval(run()); });
    std::cout << "B1 select_long_nax rows=" << rows << " pools=" << pools
              << " differences=" << differences << " stock_ms=" << stock_ms
              << " radix_ms=" << fast_ms << std::endl;
    check(differences == 0, "B1 select_long_nax entry changed");

    for (const int test_pools : {16384, 50000, 50003}) {
        const int test_ctx = test_pools * pool_width;
        const int test_past = test_ctx - rows;
        auto tq = random_array({rows, index_heads, index_dim}, 10 + test_pools);
        auto tw = random_array({rows, index_heads}, 20 + test_pools);
        auto tb = random_array({test_pools, index_dim}, 30 + test_pools);
        mx::eval(tq, tw, tb);
        setenv("VESPERFORGE_GLM_INDEXER_STAGED_K", "0", 1);
        auto ref_scores = glm_sparse_nax::long_negative_scores(tq, tw, tb, test_past, pool_width, 0);
        unsetenv("VESPERFORGE_GLM_INDEXER_STAGED_K");
        auto staged_scores = glm_sparse_nax::long_negative_scores(tq, tw, tb, test_past, pool_width, 0);
        const int score_diff = count_differences(staged_scores, ref_scores);
        std::cout << "B1 indexer_staged_k pools=" << test_pools << " differences=" << score_diff;
        if (test_pools == 50000 || test_pools == 16384) {
            setenv("VESPERFORGE_GLM_INDEXER_STAGED_K", "0", 1);
            const double unstaged_ms = median_ms([&] {
                mx::eval(glm_sparse_nax::long_negative_scores(tq, tw, tb, test_past, pool_width, 0));
            });
            unsetenv("VESPERFORGE_GLM_INDEXER_STAGED_K");
            const double staged_ms = median_ms([&] {
                mx::eval(glm_sparse_nax::long_negative_scores(tq, tw, tb, test_past, pool_width, 0));
            });
            std::cout << " unstaged_ms=" << unstaged_ms << " staged_ms=" << staged_ms;
        }
        std::cout << std::endl;
        check(score_diff == 0, "B1 staged K indexer differs from stock");
    }
}

void test_long_selector_tiles() {
    using namespace glm53;
    constexpr int pools = 4096, capacity_pools = 524288;
    constexpr int past = 11000, max_rows = 200;
    constexpr int poison_start = 3072;
    auto offset_by_four_bytes = [](const Array& input) {
        const int count = static_cast<int>(input.size());
        auto padded = mx::concatenate({mx::zeros({2}, input.dtype()), mx::reshape(input, {count})});
        auto result = mx::reshape(mx::slice(padded, {2}, {count + 2}), input.shape());
        mx::eval(result);
        check(result.offset() == 4, "Long selector fixture lost its four-byte offset");
        return result;
    };
    const auto query = offset_by_four_bytes(random_array({max_rows, index_heads, index_dim}, 31));
    const auto weights = offset_by_four_bytes(random_array({max_rows, index_heads}, 32));
    const auto clean_bank = random_array({pools, index_dim}, 33);
    const auto bank = offset_by_four_bytes(mx::concatenate({
        mx::slice(clean_bank, {0, 0}, {poison_start, index_dim}),
        mx::full({512, index_dim}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16),
        mx::full({512, index_dim}, std::numeric_limits<float>::infinity(), mx::bfloat16),
    }, 0));

    // With this bucket the score buffer reaches exactly 128 MiB at 128 rows.
    for (const auto [rows, launches] : {std::pair{127, 1}, std::pair{128, 1},
                                       std::pair{129, 3}, std::pair{130, 3},
                                       std::pair{192, 3}, std::pair{200, 4}}) {
        const auto q = mx::slice(query, {0, 0, 0}, {rows, index_heads, index_dim});
        const auto w = mx::slice(weights, {0, 0}, {rows, index_heads});
        const int context = past + rows;
        auto calls = glm_prefill_select::calls;
        setenv("VESPERFORGE_GLM_LONG_SELECT_TILE", "0", 1);
        const auto baseline = select_long_nax(q, w, bank, past, context, capacity_pools);
        unsetenv("VESPERFORGE_GLM_LONG_SELECT_TILE");
        check(glm_prefill_select::calls - calls == 1, "Long selector opt-out did not use one launch");
        mx::eval(baseline);
        calls = glm_prefill_select::calls;
        const auto tiled = select_long_nax(q, w, bank, past, context, capacity_pools);
        check(glm_prefill_select::calls - calls == static_cast<uint64_t>(launches),
              "Long selector chose the wrong number of tiles");
        check(count_differences(tiled, baseline) == 0, "Long selector tiling changed token IDs");
        if (rows == max_rows) {
            const auto clean = select_long_nax(q, w, clean_bank, past, context, capacity_pools);
            check(count_differences(tiled, clean) == 0, "Long selector read a masked NaN or infinity");
            const auto limits = mx::expand_dims(mx::arange(past, context, mx::int32), 1);
            check(mx::all(tiled <= limits).item<bool>(), "Long selector emitted a future token");
        }
    }

    const auto empty = select_long_nax(mx::zeros({0, index_heads, index_dim}, mx::bfloat16),
                                       mx::zeros({0, index_heads}, mx::bfloat16),
                                       bank, past, past, capacity_pools);
    mx::eval(empty);
    check(empty.shape() == mx::Shape{0, glm_prefill_select::output_width} && empty.dtype() == mx::int32,
          "Long selector returned the wrong empty shape or dtype");
}

void test_pipeline() {
    constexpr int layers = 45;
    auto seed = random_array({512, 512}, 20);
    auto weight = random_array({512, 512}, 21, mx::bfloat16, 0.03f);
    mx::eval(seed, weight);
    const auto run = [&](bool rolling) {
        glm53::cohort::LayerPipeline pipeline(true, rolling, 2);
        auto x = seed;
        std::vector<Array> caches;
        caches.reserve(layers + 1);
        for (int i = 0; i < layers; ++i) {
            x = mx::tanh(mx::matmul(x, weight) + seed);
            auto cache = mx::sum(mx::astype(x, mx::float32), 1);
            caches.push_back(cache);
            pipeline.roots().push_back(cache);
            pipeline.roots().push_back(x);
            pipeline.submit(i, i + 1 == layers);
        }
        pipeline.finish();
        caches.push_back(x);
        return caches;
    };
    glm_schedule::counts = {};
    auto expected = run(false);
    const auto paired = glm_schedule::counts;
    glm_schedule::counts = {};
    auto actual = run(true);
    const auto rolling = glm_schedule::counts;
    check(paired.layer_async == 22 && paired.layer_sync == 23 &&
          rolling.layer_async == 45 && rolling.layer_sync == 45, "B2 wrong submission/drain count");
    int differences = 0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        differences += count_differences(actual[i], expected[i]);
    }
    const double stock_ms = median_ms([&] { run(false); });
    const double fast_ms = median_ms([&] { run(true); });
    std::cout << "B2 synthetic 45 layers differences=" << differences
              << " paired_ms=" << stock_ms << " rolling_ms=" << fast_ms << std::endl;
    check(differences == 0, "B2 output or cache root changed");
}

void test_kda() {
    using namespace glm_kda_prefill;
    constexpr int rows = 1024;
    const std::array<Array, 3> qkv{
        random_array({rows, width}, 31), random_array({rows, width}, 32),
        random_array({rows, width}, 33),
    };
    const auto forget = random_array({rows, width}, 34);
    const auto beta = random_array({rows, heads}, 35);
    const auto gate = random_array({rows, width}, 36);
    const auto weight = random_array({channels, 4, 1}, 37);
    const auto a_log = random_array({heads}, 38);
    const auto dt_bias = random_array({width}, 39);
    const auto norm = random_array({dim}, 40);
    const auto history = random_array({3, channels}, 41);
    const auto recurrent = random_array({heads, dim, dim}, 42, mx::float32, 0.01f);
    mx::eval(qkv[0], qkv[1], qkv[2], forget, beta, gate, weight, a_log, dt_bias, norm, history, recurrent);
    glm53::Parameters params;
    params.kda_prefill_prework = true;
    auto live = [&](const Array& combined, const Array& forget_rows, const Array& beta_rows,
                    const Array& gate_rows, const Array& state,
                    const std::optional<Array>& initial) {
        return glm53::kda_stock(params, {combined, forget_rows, beta_rows, gate_rows}, state,
                                weight, a_log, dt_bias, norm, initial, mx::bfloat16, nullptr);
    };
    const auto& execution = plan(weight, a_log, dt_bias, norm, live);
    check(execution.enabled && execution.split_prework, "B3 live KDA probe failed");
    for (const auto& lanes : {std::vector<Lane>{{history, recurrent, 0, rows}},
                             std::vector<Lane>{{history, recurrent, 0, 260}, {{}, {}, 260, 251},
                                               {{}, recurrent, 511, 257}, {history, {}, 768, 256}}}) {
        auto stock = [&] {
            auto packed = mx::concatenate({qkv[0], qkv[1], qkv[2]}, 1);
            return advance(packed, forget, beta, gate, weight, a_log, dt_bias, norm, lanes, execution);
        };
        auto split = [&] {
            return run_cohort_qkv(qkv, forget, beta, gate, weight, a_log, dt_bias, norm, lanes, execution);
        };
        auto evaluate = [](const Advanced& a) {
            std::vector<Array> roots{a.mixed};
            roots.insert(roots.end(), a.conv.begin(), a.conv.end());
            roots.insert(roots.end(), a.recurrent.begin(), a.recurrent.end());
            mx::eval(roots);
        };
        auto expected = stock();
        auto actual = split();
        int differences = count_differences(actual.mixed, expected.mixed);
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            differences += count_differences(actual.conv[i], expected.conv[i]);
            differences += count_differences(actual.recurrent[i], expected.recurrent[i]);
        }
        const double stock_ms = median_ms([&] { evaluate(stock()); });
        const double fast_ms = median_ms([&] { evaluate(split()); });
        std::cout << "B3 rows=" << rows << " lanes=" << lanes.size() << " differences=" << differences
                  << " packed_ms=" << stock_ms << " split_ms=" << fast_ms << std::endl;
        check(differences == 0, "B3 output, convolution tail or recurrent cache changed");
    }
}

void test_hc() {
    using namespace glm_hc_prefill;
    Weights weights;
    const std::string prefix = "hc_";
    const auto fn = random_array({mixes, width}, 61, mx::float32, 0.03f);
    const auto norm = random_array({hidden}, 63, mx::bfloat16, 0.1f) + Array(1.f, mx::bfloat16);
    weights.tensors.emplace(prefix + "fn", fn);
    weights.tensors.emplace(prefix + "scale", mx::ones({3}, mx::float32));
    weights.tensors.emplace(prefix + "base", random_array({mixes}, 64, mx::float32, 0.03f));
    mx::eval(fn, norm, weights.get(prefix + "scale"), weights.get(prefix + "base"));
    for (int rows : {67, 1024, 2048, 4096}) {
        auto residual = random_array({rows, streams, hidden}, 62);
        mx::eval(residual);
        const auto baseline = [&] {
            auto x = mx::reshape(mx::astype(residual, mx::float32), {rows, width});
            return mx::matmul(mx::fast::rms_norm(x, std::nullopt, glm53::eps), mx::transpose(fn));
        };
        const auto stock = [&] { return mx::matmul(normalize(residual, glm53::eps), mx::transpose(fn)); };
        const auto tree = [&] { return stock_tree_scores(residual, fn, glm53::eps); };
        auto expected = baseline();
        mx::eval(expected);
        const int tree_diff = count_differences(tree(), expected);
        const double stock_ms = median_ms([&] { mx::eval(stock()); });
        const double tree_ms = median_ms([&] { mx::eval(tree()); });
        std::cout << "B4 rows=" << rows << " partitions=" << stock_tree_partitions(rows)
                  << " tree_differences=" << tree_diff
                  << " stock_ms=" << stock_ms << " tree_ms=" << tree_ms << std::endl;
        check(tree_diff == 0, "B4 exact FP32 mix scores changed");
        // Check the normal HC entry, including collapse and expansion.
        if (rows == 67) {
            auto before = glm53::prepare_hyper(weights, prefix, residual, norm, nullptr);
            auto expected_output = glm53::finish_hyper(before, before.branch, norm, nullptr);
            const auto output = glm53::hyper(weights, prefix, residual, norm, nullptr,
                                              [](const Array& x) { return x; });
            const int differences = count_differences(output, expected_output);
            std::cout << "B4 hyper entry tree_calls=" << counts.stock_tree
                      << " output_differences=" << differences << std::endl;
            check(counts.stock_tree > 0 && differences == 0, "B4 Auto HC route failed");
        }
    }
}

// Ragged cohort runs past 2,048 cached rows. A segment that the indexed NAX route takes
// (nine to 2,048 rows) may join a merged run, and its compact selector must accept the
// segment's shapes. A tail of one to eight rows keeps the whole run on the per-segment
// route, which never asks the NAX kernels for it.
void test_merged_rows() {
    using namespace glm53;
    using cohort::Span;
    constexpr int past = 4 * 1024;
    static_assert(past >= cohort::merged_mla_min_past);
    for (const int tail : {1, 7, 8, 9, 1024}) {
        const std::array<Span, 2> run{Span{0, 1024}, Span{1024, tail}};
        const bool nax_rows = tail >= glm_sparse_nax::min_queries;
        for (const bool long_route : {false, true}) {
            const bool merged = cohort::merged_mla_rows(past, run, long_route);
            const int pools = (past + 1024 + tail) / pool_width;
            const bool expected = nax_rows && (long_route || pools <= glm_sparse_nax::max_pools);
            std::cout << "B5 tail_rows=" << tail << " pools=" << pools << " long_route=" << long_route
                      << " merged=" << merged << std::endl;
            check(merged == expected, "B5 merged run admits a segment the NAX route refuses");
            // The compact selector also needs a NAX GPU, as merged_mla_supported does.
            if (merged && pools > glm_sparse_nax::max_pools && mx::metal::is_nax_available()) {
                auto query = random_array({tail, index_heads, index_dim}, 40 + tail);
                auto weights = random_array({tail, index_heads}, 50 + tail);
                auto bank = random_array({pools, index_dim}, 60 + tail);
                check(glm_sparse_nax::supports_long_selector(query, weights, bank),
                      "B5 merged segment refused by the compact selector");
            }
        }
        // One segment of the run starting past 2,048 rows with a short tail alone.
        const std::array<Span, 1> single{Span{0, tail}};
        check(cohort::merged_mla_rows(2048, single, true) == nax_rows,
              "B5 single segment route differs from the NAX row bound");
    }
}

void test_sparse_nax_plan_gate() {
    using namespace glm53;
    Parameters enabled;
    enabled.indexed_prefill = true;
    enabled.long_indexed_prefill = true;

    // Without a precision scope, direct native callers keep the parameter switches.
    check(sparse_nax_plan_allowed(), "sparse_nax_plan_allowed must default true without a scope");
    check(sparse_nax_prefill_enabled(enabled), "sparse_nax_prefill_enabled must honor params without a scope");
    check(long_sparse_nax_prefill_enabled(enabled), "long_sparse_nax_prefill_enabled must honor params without a scope");

    // Decode phase never enables the prefill-only sparse NAX bit.
    {
        precision::Context decode_ctx;
        decode_ctx.plan = precision::c_glm_sparse_nax;
        decode_ctx.phase = precision::Phase::decode;
        precision::Scope scope(decode_ctx);
        check(!sparse_nax_plan_allowed(), "decode phase must block sparse NAX prefill");
        check(!sparse_nax_prefill_enabled(enabled), "decode phase must disable sparse_nax_prefill_enabled");
        check(!long_sparse_nax_prefill_enabled(enabled), "decode phase must disable long_sparse_nax_prefill_enabled");
    }

    // Same-model per-session isolation for both short bank (pools <= 512) and long bank (pools > 512).
    const std::string p = layer_name(3) + ".self_attn.";
    const std::string idx = p + "indexer";
    Weights w;
    w.tensors.emplace(idx + ".k_norm.weight", mx::ones({index_dim}, mx::bfloat16));
    w.tensors.emplace(idx + ".k_norm.bias", mx::zeros({index_dim}, mx::bfloat16));
    w.tensors.emplace(idx + ".index_kpool_compress_ape", random_array({pool_width, index_dim}, 701, mx::bfloat16, 0.05f));
    mx::eval(w.get(idx + ".k_norm.weight"), w.get(idx + ".k_norm.bias"), w.get(idx + ".index_kpool_compress_ape"));

    struct BankCase {
        int past;
        int rows;
        bool expect_long;
    };
    for (const BankCase c : {BankCase{2035, 16, false}, BankCase{2048, 64, true}}) {
        auto warm_latent = random_array({c.past, rank}, 710 + c.past, mx::bfloat16, 0.25f);
        auto warm_keys = random_array({c.past, index_dim}, 720 + c.past, mx::bfloat16, 0.25f);
        auto warm_gate = random_array({c.past, index_dim}, 730 + c.past, mx::bfloat16, 0.25f);
        auto embedded = random_array({heads, c.rows, rank}, 740 + c.past, mx::bfloat16, 0.25f);
        auto latent_rows = random_array({c.rows, rank}, 750 + c.past, mx::bfloat16, 0.25f);
        auto pool_keys = random_array({c.rows, index_dim}, 760 + c.past, mx::bfloat16, 0.25f);
        auto pool_gate = random_array({c.rows, index_dim}, 770 + c.past, mx::bfloat16, 0.25f);
        auto index_q = random_array({c.rows, index_heads, index_dim}, 780 + c.past, mx::bfloat16, 0.25f);
        auto index_w = random_array({c.rows, index_heads}, 790 + c.past, mx::bfloat16, 0.1f);
        mx::eval(warm_latent, warm_keys, warm_gate, embedded, latent_rows, pool_keys, pool_gate, index_q, index_w);

        Cache base_cache;
        base_cache.latent.append(warm_latent);
        append_pools(w, idx, warm_keys, warm_gate, base_cache);
        std::vector<Array> warm_roots;
        retain_cache(base_cache, warm_roots, nullptr);
        mx::eval(warm_roots);

        auto indices = [&] { return std::pair{index_q, index_w}; };

        // Baseline with indexed_prefill=false.
        Cache ref_cache = base_cache;
        indexed_prefill_counts = {};
        long_indexed_prefill_counts = {};
        auto ref_out = mla_attention(w, false, p, embedded, latent_rows, pool_keys, pool_gate,
                                     ref_cache, false, 1, false, false, indices);
        mx::eval(ref_out);
        check(indexed_prefill_counts.layers == 0 && long_indexed_prefill_counts.layers == 0,
              "non-indexed baseline unexpectedly hit indexed_prefill");

        // Scope(exact, prefill) must stay 0-bit identical to baseline even when model params enable NAX.
        {
            precision::Context exact_ctx;
            exact_ctx.plan = precision::exact;
            exact_ctx.phase = precision::Phase::prefill;
            precision::Scope scope(exact_ctx);

            Cache exact_cache = base_cache;
            indexed_prefill_counts = {};
            long_indexed_prefill_counts = {};
            auto exact_out = mla_attention(w, long_sparse_nax_prefill_enabled(enabled), p, embedded,
                                           latent_rows, pool_keys, pool_gate, exact_cache, false, 1,
                                           sparse_nax_prefill_enabled(enabled), false, indices);
            mx::eval(exact_out);
            check(indexed_prefill_counts.layers == 0 && long_indexed_prefill_counts.layers == 0,
                  "exact prefill scope must not hit sparse NAX");
            check(count_differences(exact_out, ref_out) == 0,
                  "exact prefill scope diverged from non-indexed baseline");

            // Defense-in-depth inside mla_attention even if caller passes indexed=true directly.
            Cache depth_cache = base_cache;
            indexed_prefill_counts = {};
            long_indexed_prefill_counts = {};
            auto depth_out = mla_attention(w, true, p, embedded, latent_rows, pool_keys, pool_gate,
                                           depth_cache, false, 1, true, false, indices);
            mx::eval(depth_out);
            check(indexed_prefill_counts.layers == 0 && long_indexed_prefill_counts.layers == 0,
                  "mla_attention defense-in-depth must block sparse NAX under exact scope");
            check(count_differences(depth_out, ref_out) == 0,
                  "mla_attention defense-in-depth diverged from baseline");
        }

        // Scope(c_glm_sparse_nax, prefill) must hit sparse NAX on NAX GPUs.
        {
            precision::Context nax_ctx;
            nax_ctx.plan = precision::c_glm_sparse_nax;
            nax_ctx.phase = precision::Phase::prefill;
            precision::Scope scope(nax_ctx);

            Cache nax_cache = base_cache;
            indexed_prefill_counts = {};
            long_indexed_prefill_counts = {};
            auto nax_out = mla_attention(w, long_sparse_nax_prefill_enabled(enabled), p, embedded,
                                         latent_rows, pool_keys, pool_gate, nax_cache, false, 1,
                                         sparse_nax_prefill_enabled(enabled), false, indices);
            mx::eval(nax_out);
            if (mx::metal::is_nax_available()) {
                check(indexed_prefill_counts.layers == 1,
                      "c_glm_sparse_nax prefill scope did not hit indexed_prefill");
                check(long_indexed_prefill_counts.layers == (c.expect_long ? 1u : 0u),
                      "c_glm_sparse_nax prefill scope long_indexed_prefill count mismatch");
            }
        }
    }
    std::cout << "sparse_nax_plan short/long isolation, decode phase and no-scope OK" << std::endl;
}

void test_linked_mlx_version() {
    check(std::string_view(mx::version()) == "0.32.5",
          "MLX version changed. Revalidate the GLM hyperconnection NAX path.");
}

} // namespace

int main() {
    test_linked_mlx_version();
    mx::set_default_device(mx::Device::gpu);
    mx::config::ScopedUpdate precision(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    std::cout << std::fixed << std::setprecision(3)
              << "MLX version=" << mx::version() << " stock_nax=" << mx::metal::is_nax_available()
              << std::endl;
    for (const auto& [name, test] : {std::pair{"B1 scores", &test_selector},
                                    std::pair{"B1 boundaries", &test_selector_boundaries},
                                    std::pair{"B1 NAX entry", &test_selector_entry},
                                    std::pair{"B1 NAX tiling", &test_long_selector_tiles},
                                    std::pair{"B2", &test_pipeline}, std::pair{"B3", &test_kda},
                                    std::pair{"B4", &test_hc},
                                    std::pair{"B5", &test_merged_rows},
                                    std::pair{"sparse_nax_plan", &test_sparse_nax_plan_gate}}) {
        mx::reset_peak_memory();
        test();
        mx::synchronize();
        std::cout << name << " peak_active_bytes=" << mx::get_peak_memory() << std::endl;
    }
}
