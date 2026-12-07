// Checks on synthetic tensors (GPU):
//   C1  singleton selector up to 65,536 blocks (PER = 64): ties, NaN, tails, both register budgets
//   C2  two-row verify selection: one shared score product and one selector dispatch
//   C4  device verify readout (finite + lowest-index argmax) against the host scan
//   C5  Qwen grouped evaluation with the previous group fenced after the next is queued
// plus micro-benchmarks of each against the path it replaces.
//
// c++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" -isystem "$MLX_ROOT/include/metal_cpp" \
//   tests/native_flash_qwen.cpp -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc \
//   -o target/native_flash_qwen

#include "qsa_singleton.hpp"
#include "qwen35_decode_eval.hpp"
#include "text_readout.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace mx = mlx::core;
using mx::array;
using Clock = std::chrono::steady_clock;

static int failures = 0;
#define CHECK(cond, ...)                                                   \
    do {                                                                   \
        if (!(cond)) {                                                     \
            ++failures;                                                    \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);               \
            std::printf(__VA_ARGS__);                                      \
            std::printf("\n");                                             \
        }                                                                  \
    } while (0)

static std::vector<int32_t> ints(const array& a) {
    auto c = mx::contiguous(a);
    mx::eval(c);
    return {c.data<int32_t>(), c.data<int32_t>() + c.size()};
}

// Host reference of the selector: block score = (((0 + m0) + m1) + m2) + m3) / sqrt(128) with
// m = max(v, 0) keeping NaN; order key as in the kernel; top 512 with ties keeping the higher
// block; ascending blocks widened to 4 tokens, then the tail tokens.
static std::vector<int32_t> reference_tokens(const std::vector<float>& scores, int stride, int blocks,
                                             int tail) {
    const float divisor = std::sqrt(128.0f);
    std::vector<uint32_t> keys(blocks);
    for (int e = 0; e < blocks; ++e) {
        float total = 0.0f;
        for (int h = 0; h < 4; ++h) {
            const float v = scores[size_t(h) * stride + e];
            total = (std::isnan(v) ? v : (v > 0.0f ? v : 0.0f)) + total;
        }
        const float s = total / divisor;
        uint32_t bits;
        std::memcpy(&bits, &s, 4);
        keys[e] = std::isnan(s) ? 0xFFFFFFFFu : bits;
    }
    std::vector<int> order(blocks);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return keys[a] != keys[b] ? keys[a] > keys[b] : a > b;
    });
    order.resize(512);
    std::sort(order.begin(), order.end());
    std::vector<int32_t> out;
    for (int b : order) {
        for (int r = 0; r < 4; ++r) out.push_back(b * 4 + r);
    }
    for (int t = 0; t < tail; ++t) out.push_back(blocks * 4 + t);
    return out;
}

// Few distinct values (heavy ties at the cut), some negatives (clamped to +0), -0, NaN.
static std::vector<float> tie_scores(int heads, int blocks, uint32_t seed, bool nan) {
    std::mt19937 rng(seed);
    std::vector<float> v(size_t(heads) * blocks);
    for (auto& x : v) {
        const int bucket = int(rng() % 9) - 3;
        x = bucket == 0 ? -0.0f : 0.25f * float(bucket);
    }
    if (nan) {
        for (int i = 0; i < 5; ++i) v[rng() % v.size()] = std::numeric_limits<float>::quiet_NaN();
    }
    return v;
}

static std::vector<float> normal_scores(int heads, int blocks, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> d(0.0f, 1.0f);
    std::vector<float> v(size_t(heads) * blocks);
    for (auto& x : v) x = d(rng);
    return v;
}

template<class F>
static double time_ms(F&& f, int iters = 50) {
    for (int i = 0; i < 5; ++i) f();
    const auto start = Clock::now();
    for (int i = 0; i < iters; ++i) f();
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count() / iters;
}

static void c1_singleton() {
    std::printf("== C1 singleton selector\n");
    struct Case { int blocks; int tail; bool ties; bool nan; };
    const Case cases[] = {
        {20000, 1, true, false},  {32768, 0, true, false},  {32769, 3, true, false},
        {50098, 2, true, true},   {50098, 0, false, false}, {50098, 3, true, false},
        {65536, 1, true, false},  {65536, 0, false, true},
    };
    for (const auto& c : cases) {
        const auto host = c.ties ? tie_scores(4, c.blocks, c.blocks + c.tail, c.nan)
                                 : normal_scores(4, c.blocks, c.blocks * 7 + c.tail);
        array scores(host.data(), {4, 1, c.blocks}, mx::float32);
        auto got = vf::qsa_singleton::tokens(scores, 4 * c.blocks + c.tail);
        CHECK(got.has_value(), "blocks %d tail %d: selector declined", c.blocks, c.tail);
        if (!got) continue;
        const auto expected = reference_tokens(host, c.blocks, c.blocks, c.tail);
        const auto ids = ints(*got);
        CHECK(ids == expected, "blocks %d tail %d ties %d nan %d: tokens differ", c.blocks, c.tail,
              c.ties, c.nan);
        // Same ids as the stock argpartition path (no NaN there: stock NaN order is its own).
        if (!c.nan) {
            auto score = mx::sum(mx::maximum(scores, array(0.0f)), 0) / std::sqrt(128.0f);
            score = mx::reshape(score, {1, c.blocks});
            auto picks = ints(vf::qsa_singleton::portable_picks(score, 512));
            std::vector<int32_t> stock;
            for (int b : picks) for (int r = 0; r < 4; ++r) stock.push_back(b * 4 + r);
            for (int t = 0; t < c.tail; ++t) stock.push_back(c.blocks * 4 + t);
            CHECK(ids == stock, "blocks %d tail %d: differs from argpartition", c.blocks, c.tail);
        }
        const int per = vf::qsa_singleton::blocks_per_thread(c.blocks);
        if (per == 64) {
            // Both register budgets give the same ids; both launch 1,024 threads.
            for (const int keep : {0, 32}) {
                try {
                    auto direct = ints(vf::qsa_singleton::select(scores, per, keep, c.tail));
                    CHECK(direct == expected, "blocks %d keep %d: tokens differ", c.blocks, keep);
                } catch (const std::exception& e) {
                    std::printf("  PER=64 KEEP=%d cannot launch: %s\n", keep, e.what());
                }
            }
        }
    }
    for (const int tail : {0, 1, 2, 3}) {
        std::printf("  qualified register budget PER=64 tail %d: KEEP=%d; PER=32: KEEP=%d\n", tail,
                    vf::qsa_singleton::qualified_keep(64, tail), vf::qsa_singleton::qualified_keep(32, tail));
    }
    // Over the limit the selector declines (524,289 blocks).
    CHECK(!vf::qsa_singleton::tokens(mx::zeros({4, 1, 524289}, mx::float32), 4 * 524289),
          "selector accepted 524,289 blocks");
}

// Twelve QSA layers per evaluation, as in one Flash decode step: per-layer GPU cost
// without the per-eval synchronization in the figure.
constexpr int bench_layers = 12;

static void c1_bench() {
    std::printf("== C1 bench at 50,098 blocks (200K), %d layers per eval\n", bench_layers);
    const int blocks = 50098;
    std::vector<array> scores;
    for (int l = 0; l < bench_layers; ++l) {
        const auto host = normal_scores(4, blocks, 11 + l);
        scores.emplace_back(host.data(), mx::Shape{4, 1, blocks}, mx::float32);
    }
    mx::eval(scores);
    for (const int keep : {0, 32}) {
        try {
            const double ms = time_ms([&] {
                std::vector<array> out;
                for (const auto& s : scores) out.push_back(vf::qsa_singleton::select(s, 64, keep, 2));
                mx::eval(out);
            }, 30) / bench_layers;
            std::printf("  singleton PER=64 KEEP=%-2d     %.4f ms/layer\n", keep, ms);
        } catch (const std::exception& e) {
            std::printf("  singleton PER=64 KEEP=%d: %s\n", keep, e.what());
        }
    }
    // The path it replaces above 131K: block score, radix top-k + sort, token widening.
    const double stock = time_ms([&] {
        std::vector<array> out;
        for (const auto& s : scores) {
            auto score = mx::reshape(mx::sum(mx::maximum(s, array(0.0f)), 0) / std::sqrt(128.0f), {1, blocks});
            auto picks = vf::qsa_singleton::top_blocks(score);
            if (!picks) picks = vf::qsa_singleton::portable_picks(score, 512);
            auto tokens = mx::reshape(mx::expand_dims(*picks, -1) * 4 + mx::arange(4), {1, 2048});
            out.push_back(mx::concatenate({tokens, mx::reshape(mx::arange(blocks * 4, blocks * 4 + 2), {1, 2})}, 1));
        }
        mx::eval(out);
    }, 30) / bench_layers;
    std::printf("  stock top_blocks route       %.4f ms/layer\n", stock);
}

static void c2_pair() {
    std::printf("== C2 two-row verify selection\n");
    std::printf("  pair score product qualified: %d\n", int(vf::qsa_singleton::pair_scores_qualified()));
    struct Case { int past; };
    // past = K/V length before the pair; row r ends at past + r + 1.
    const Case cases[] = {{80000}, {80003}, {131070}, {131071}, {200389}, {200390}, {200391}, {200392},
                          {262140}};
    for (const auto& c : cases) {
        const int end0 = c.past + 1, end1 = c.past + 2;
        const int blocks0 = end0 / 4, blocks1 = end1 / 4;
        std::mt19937 rng(c.past);
        std::normal_distribution<float> d(0.0f, 1.0f);
        std::vector<float> qh(2 * 4 * 128), kh(size_t(blocks1 + 7) * 128);
        for (auto& x : qh) x = d(rng);
        for (auto& x : kh) x = std::round(d(rng) * 4.0f) / 4.0f;  // coarse values tie often
        auto queries = mx::astype(array(qh.data(), {2, 4, 128}, mx::float32), mx::bfloat16);
        // A padded FP32 mirror: rows past blocks1 are never read.
        auto bank = array(kh.data(), {blocks1 + 7, 128}, mx::float32);
        auto keys = mx::slice(bank, {0, 0}, {blocks1, 128});
        mx::eval(queries, keys);
        auto pair = vf::qsa_singleton::pair_tokens(queries, keys, {blocks0, blocks1}, {end0, end1});
        CHECK(pair.has_value(), "past %d: pair declined", c.past);
        if (!pair) continue;
        for (int r = 0; r < 2; ++r) {
            const int blocks = r == 0 ? blocks0 : blocks1;
            auto row_q = mx::slice(queries, {r, 0, 0}, {r + 1, 4, 128});
            auto row_scores = vf::qsa_singleton::row_head_scores(row_q, mx::slice(keys, {0, 0}, {blocks, 128}));
            auto single = vf::qsa_singleton::tokens(row_scores, r == 0 ? end0 : end1);
            CHECK(single.has_value(), "past %d row %d: single declined", c.past, r);
            if (!single) continue;
            CHECK(ints((*pair)[r]) == ints(*single), "past %d row %d: pair tokens differ from one-row",
                  c.past, r);
        }
    }

    const int past = 200390, blocks0 = (past + 1) / 4, blocks1 = (past + 2) / 4;
    std::vector<array> queries, keys;
    for (int l = 0; l < bench_layers; ++l) {
        std::mt19937 rng(5 + l);
        std::normal_distribution<float> d(0.0f, 1.0f);
        std::vector<float> qh(2 * 4 * 128), kh(size_t(blocks1) * 128);
        for (auto& x : qh) x = d(rng);
        for (auto& x : kh) x = d(rng);
        queries.push_back(mx::astype(array(qh.data(), {2, 4, 128}, mx::float32), mx::bfloat16));
        keys.emplace_back(kh.data(), mx::Shape{blocks1, 128}, mx::float32);
    }
    mx::eval(queries);
    mx::eval(keys);
    const double pair_ms = time_ms([&] {
        std::vector<array> out;
        for (int l = 0; l < bench_layers; ++l) {
            auto p = vf::qsa_singleton::pair_tokens(queries[l], keys[l], {blocks0, blocks1}, {past + 1, past + 2});
            out.push_back((*p)[0]);
            out.push_back((*p)[1]);
        }
        mx::eval(out);
    }, 30) / bench_layers;
    const auto rows = [&](bool singleton) {
        return time_ms([&] {
            std::vector<array> out;
            for (int l = 0; l < bench_layers; ++l) {
                for (int r = 0; r < 2; ++r) {
                    const int blocks = r == 0 ? blocks0 : blocks1;
                    auto q = mx::slice(queries[l], {r, 0, 0}, {r + 1, 4, 128});
                    auto k = mx::slice(keys[l], {0, 0}, {blocks, 128});
                    auto s = vf::qsa_singleton::row_head_scores(q, k);
                    if (singleton) {
                        out.push_back(*vf::qsa_singleton::tokens(s, past + r + 1));
                    } else {
                        // Stock route above 131K: block score, radix top-k + sort, widening.
                        auto score = mx::reshape(mx::sum(mx::maximum(s, array(0.0f)), 0) / std::sqrt(128.0f),
                                                 {1, blocks});
                        auto picks = vf::qsa_singleton::top_blocks(score);
                        if (!picks) picks = vf::qsa_singleton::portable_picks(score, 512);
                        out.push_back(mx::reshape(mx::expand_dims(*picks, -1) * 4 + mx::arange(4), {1, 2048}));
                    }
                }
            }
            mx::eval(out);
        }, 30) / bench_layers;
    };
    const double single_ms = rows(true);
    const double stock_ms = rows(false);
    std::printf("  bench 200K per QSA layer (2 rows, scores + selection): stock %.4f ms, "
                "two singleton rows %.4f ms, pair %.4f ms\n", stock_ms, single_ms, pair_ms);
}

static void c4_readout() {
    std::printf("== C4 device verify readout\n");
    const int vocab = 248320;
    auto host_check = [&](const std::vector<float>& v, uint32_t& a0, uint32_t& a1) {
        const bool finite = std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); });
        a0 = uint32_t(std::max_element(v.begin(), v.begin() + vocab) - v.begin());
        a1 = uint32_t(std::max_element(v.begin() + vocab, v.end()) - (v.begin() + vocab));
        return finite;
    };
    std::mt19937 rng(9);
    std::normal_distribution<float> d(0.0f, 3.0f);
    for (int variant = 0; variant < 10; ++variant) {
        std::vector<float> v(2 * size_t(vocab));
        for (auto& x : v) x = d(rng);
        if (variant == 1 || variant == 2) {
            // Ties at the top: equal maxima in different chunks and inside one chunk.
            const float top = 100.0f;
            for (int i : {77777, 3, 200000, 248319, 4}) v[i] = top;
            for (int i : {248319, 1000, 1001}) v[vocab + i] = top;
        }
        if (variant == 3) {
            for (auto& x : v) x = 0.0f;
            v[12345] = -0.0f;  // all zero: index 0 on both rows
        }
        if (variant == 4) v[555] = std::numeric_limits<float>::quiet_NaN();
        if (variant == 5) v[vocab + 9] = std::numeric_limits<float>::infinity();
        if (variant == 6) v[vocab - 1] = -std::numeric_limits<float>::infinity();
        if (variant == 7) {
            for (auto& x : v) x = -1e30f;
            v[vocab + 248000] = -1e29f;
        }
        for (const auto dtype : {mx::float32, mx::bfloat16}) {
            auto scores = mx::astype(array(v.data(), {2, vocab}, mx::float32), dtype);
            auto as_f32 = mx::astype(scores, mx::float32);
            mx::eval(as_f32);
            std::vector<float> host(as_f32.data<float>(), as_f32.data<float>() + as_f32.size());
            uint32_t a0, a1;
            const bool finite = host_check(host, a0, a1);
            auto out = vf::verify_readout(scores);
            mx::eval(out);
            const auto* w = out.data<uint32_t>();
            const bool device_finite = w[0] && w[2];
            CHECK(device_finite == finite, "variant %d dtype %d: finite %d vs host %d", variant,
                  int(dtype == mx::bfloat16), device_finite, finite);
            if (finite) {
                CHECK(w[1] == a0 && w[3] == a1, "variant %d dtype %d: argmax %u/%u vs host %u/%u", variant,
                      int(dtype == mx::bfloat16), w[1], w[3], a0, a1);
            }
            // The lane flags are per row.
            if (variant == 4) CHECK(!w[0] && w[2], "NaN flag lanes");
            if (variant == 5) CHECK(w[0] && !w[2], "Inf flag lanes");
        }
    }

    std::vector<float> v(2 * size_t(vocab));
    for (auto& x : v) x = d(rng);
    auto logits = mx::astype(array(v.data(), {2, vocab}, mx::float32), mx::bfloat16);
    mx::eval(logits);
    // Each arm includes a tiny dependent op so both measure dispatch plus readout.
    const double device = time_ms([&] {
        auto s = logits + array(0.0f, mx::bfloat16);
        auto out = vf::verify_readout(s);
        mx::eval(out);
        volatile uint32_t sink = out.data<uint32_t>()[1];
        (void)sink;
    }, 200);
    const double host = time_ms([&] {
        auto s = mx::astype(logits + array(0.0f, mx::bfloat16), mx::float32);
        mx::eval(s);
        const float* p = s.data<float>();
        if (!std::all_of(p, p + 2 * vocab, [](float x) { return std::isfinite(x); })) std::abort();
        volatile uint32_t sink = uint32_t(std::max_element(p, p + vocab) - p) +
                                 uint32_t(std::max_element(p + vocab, p + 2 * vocab) - p);
        (void)sink;
    }, 200);
    std::printf("  bench [2, 248320] BF16: device readout %.3f ms vs FP32 copy + host scan %.3f ms\n",
                device, host);
}

// One grouped pass: `layers` matmul layers, group submits, then finish, with the old or
// new submit order (old = fence the previous group, then queue this one).
static double c5_pass(bool new_order, int layers, int group, const array& w, array x, array* out) {
    std::vector<array> in_flight;
    std::vector<array> roots;
    const auto start = Clock::now();
    for (int i = 0; i < layers; ++i) {
        x = mx::tanh(mx::matmul(x, w)) * array(1.0f, mx::bfloat16);
        roots.push_back(x);
        if ((i + 1) % group == 0 && i + 1 != layers) {
            if (new_order) {
                mx::async_eval(roots);
                if (!in_flight.empty()) mx::eval(in_flight);
            } else {
                if (!in_flight.empty()) mx::eval(in_flight);
                mx::async_eval(roots);
            }
            in_flight = std::move(roots);
            roots.clear();
        }
    }
    if (!in_flight.empty()) mx::eval(in_flight);
    mx::eval(x);
    *out = x;
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

static void c5_decode_eval() {
    std::printf("== C5 Qwen grouped evaluation\n");
    // Functional: cache roots and hidden through DecodeEvaluation with fence_previous.
    constexpr size_t layers = 24;
    std::vector<vf::qwen35::Cache> caches(layers);
    auto w = mx::astype(mx::random::normal({512, 512}, mx::float32, 0.0f, 0.04f, mx::random::key(3)),
                        mx::bfloat16);
    auto x0 = mx::astype(mx::random::normal({64, 512}, mx::float32, 0.0f, 1.0f, mx::random::key(4)),
                         mx::bfloat16);
    mx::eval(w, x0);
    std::vector<array> expected;
    {
        auto x = x0;
        for (size_t i = 0; i < layers; ++i) {
            x = mx::tanh(mx::matmul(x, w));
            expected.push_back(x * array(2.0f, mx::bfloat16));
        }
        mx::eval(expected);
    }
    vf::qwen35::DecodeEvaluation evaluation(4, layers, 1, true);
    auto x = x0;
    int submits = 0;
    for (size_t i = 0; i < layers; ++i) {
        x = mx::tanh(mx::matmul(x, w));
        caches[i].keys = x * array(2.0f, mx::bfloat16);
        evaluation.keep(caches[i]);
        submits += evaluation.submit(i + 1, x);
    }
    evaluation.finish(x);
    CHECK(submits == 5, "submits %d", submits);
    for (size_t i = 0; i < layers; ++i) {
        CHECK(caches[i].keys->is_available() && mx::array_equal(*caches[i].keys, expected[i]).item<bool>(),
              "layer %zu cache root differs", i);
    }

    // Bench: 64 layers of a [1024, 4096] x [4096, 4096] BF16 product, group 8.
    auto wb = mx::astype(mx::random::normal({4096, 4096}, mx::float32, 0.0f, 0.02f, mx::random::key(5)),
                         mx::bfloat16);
    auto xb = mx::astype(mx::random::normal({1024, 4096}, mx::float32, 0.0f, 1.0f, mx::random::key(6)),
                         mx::bfloat16);
    mx::eval(wb, xb);
    array out_old(0.0f), out_new(0.0f);
    c5_pass(false, 64, 8, wb, xb, &out_old);
    c5_pass(true, 64, 8, wb, xb, &out_new);
    CHECK(mx::array_equal(out_old, out_new).item<bool>(), "old/new submit order outputs differ");
    double t_old = 0, t_new = 0;
    for (int rep = 0; rep < 6; ++rep) {
        t_old += c5_pass(false, 64, 8, wb, xb, &out_old);
        t_new += c5_pass(true, 64, 8, wb, xb, &out_new);
    }
    std::printf("  bench 64 layers group 8: fence-then-queue %.2f ms vs queue-then-fence %.2f ms\n",
                t_old / 6, t_new / 6);
}

int main() {
    if (!mx::metal::is_available()) {
        std::printf("Metal GPU required\n");
        return 1;
    }
    mx::set_default_device(mx::Device::gpu);
    c1_singleton();
    c2_pair();
    c4_readout();
    c5_decode_eval();
    c1_bench();
    std::printf("selected pair rows: %llu\n", (unsigned long long)vf::qsa_singleton::pair_rows);
    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("All checks passed\n");
    return 0;
}
