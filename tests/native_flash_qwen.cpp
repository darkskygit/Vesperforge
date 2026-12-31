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

#include "attention.hpp"
#include "qsa_singleton.hpp"
#include "qwen35_decode_eval.hpp"
#include "text_readout.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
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

static bool equal_bits_cpu(const array& a, const array& b) {
    if (a.shape() != b.shape() || a.dtype() != b.dtype()) {
        return false;
    }
    if (a.size() == 0) {
        return true;
    }
    auto ca = mx::contiguous(a);
    auto cb = mx::contiguous(b);
    mx::eval(ca, cb);
    return std::memcmp(ca.data<uint8_t>(), cb.data<uint8_t>(), ca.nbytes()) == 0;
}

static bool equal_bits_nan_aware(const array& a, const array& b) {
    if (a.shape() != b.shape() || a.dtype() != b.dtype()) {
        return false;
    }
    if (a.size() == 0) {
        return true;
    }
    auto ca = mx::contiguous(a);
    auto cb = mx::contiguous(b);
    mx::eval(ca, cb);
    if (ca.dtype() == mx::bfloat16) {
        const auto* pa = ca.data<uint16_t>();
        const auto* pb = cb.data<uint16_t>();
        for (size_t i = 0; i < ca.size(); ++i) {
            const bool na = (pa[i] & 0x7fffu) > 0x7f80u;
            const bool nb = (pb[i] & 0x7fffu) > 0x7f80u;
            if (na != nb) return false;
            if (!na && pa[i] != pb[i]) return false;
        }
        return true;
    }
    return std::memcmp(ca.data<uint8_t>(), cb.data<uint8_t>(), ca.nbytes()) == 0;
}

static void add_affine_weight(vf::Weights& w, const std::string& prefix, int n, int k,
                              int group_size, int bits, uint32_t seed) {
    auto wf = mx::astype(
        mx::random::normal({n, k}, mx::float32, 0.0f, 0.04f, mx::random::key(seed)),
        mx::bfloat16);
    auto q = mx::quantize(wf, group_size, bits);
    mx::eval(q[0], q[1], q[2]);
    w.tensors.emplace(prefix + ".weight", std::move(q[0]));
    w.tensors.emplace(prefix + ".scales", std::move(q[1]));
    w.tensors.emplace(prefix + ".biases", std::move(q[2]));
    w.overrides.emplace(prefix, vf::Quant{group_size, bits});
}

static void add_bf16_weight(vf::Weights& w, const std::string& prefix, int n, int k,
                            uint32_t seed) {
    auto wf = mx::astype(
        mx::random::normal({n, k}, mx::float32, 0.0f, 0.04f, mx::random::key(seed)),
        mx::bfloat16);
    mx::eval(wf);
    w.tensors.emplace(prefix + ".weight", std::move(wf));
}

struct EnvGuard {
    std::string name;
    std::optional<std::string> prev;
    EnvGuard(std::string n, const char* val) : name(std::move(n)) {
        if (const char* p = std::getenv(name.c_str())) {
            prev = p;
        }
        if (val) {
            setenv(name.c_str(), val, 1);
        } else {
            unsetenv(name.c_str());
        }
    }
    ~EnvGuard() {
        if (prev) {
            setenv(name.c_str(), prev->c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }
};

static void test_attn_multi_qmv() {
    std::printf("== attention multi_qmv (GDN delta_inputs + QSA full_inputs)\n");
    using namespace vf::attention_detail;
    const int fail_start = failures;

    // Poison GPU scratch pool with qNaN before running.
    {
        std::vector<float> nans(1024 * 1024, std::numeric_limits<float>::quiet_NaN());
        auto poison = mx::astype(array(nans.data(), {1024, 1024}, mx::float32), mx::bfloat16);
        mx::eval(poison);
        mx::synchronize();
    }

    // 1. Matrix of (bits, group_size) x rows x exact_lanes for delta_inputs & full_inputs.
    const std::array<std::pair<int, int>, 6> formats = {{
        {4, 64}, {4, 32}, {4, 128}, {5, 64}, {6, 64}, {8, 64}
    }};
    for (const auto& [bits, gs] : formats) {
        vf::Weights w;
        const int k = 1024;
        add_affine_weight(w, "gdn.in_proj_qkv", 256, k, gs, bits, 100u + bits * 10u + gs);
        add_affine_weight(w, "gdn.in_proj_z", 128, k, gs, bits, 200u + bits * 10u + gs);
        add_affine_weight(w, "gdn.in_proj_a", 32, k, gs, bits, 300u + bits * 10u + gs);
        add_affine_weight(w, "gdn.in_proj_b", 32, k, gs, bits, 400u + bits * 10u + gs);
        add_affine_weight(w, "qsa.q_proj", 512, k, gs, bits, 500u + bits * 10u + gs);
        add_affine_weight(w, "qsa.k_proj", 128, k, gs, bits, 600u + bits * 10u + gs);
        add_affine_weight(w, "qsa.v_proj", 128, k, gs, bits, 700u + bits * 10u + gs);
        add_affine_weight(w, "qsa.indexer.index_qk_proj", 160, k, gs, bits, 800u + bits * 10u + gs);

        for (int rows : {1, 2, 4, 5, 8}) {
            auto x = mx::astype(
                mx::random::normal({rows, k}, mx::float32, 0.0f, 1.0f,
                                   mx::random::key(900u + rows * 31u + bits)),
                mx::bfloat16);
            mx::eval(x);
            const bool exact = rows > 1;
            const uint64_t expected_calls = rows == 1 ? 0 : 2;
            uint64_t before = multi_qmv::counts.calls[rows];
            auto d_fused = delta_inputs(w, "gdn", x, exact);
            auto f_fused = full_inputs(w, "qsa", x, exact);
            uint64_t after = multi_qmv::counts.calls[rows];
            CHECK(after - before == expected_calls,
                  "b=%d g=%d rows=%d expected %llu multi_qmv calls, got %llu",
                  bits, gs, rows, (unsigned long long)expected_calls,
                  (unsigned long long)(after - before));

            EnvGuard off("VESPERFORGE_ATTN_MULTI_QMV", "0");
            uint64_t stock_before = multi_qmv::counts.calls[rows];
            auto d_stock = delta_inputs(w, "gdn", x, exact);
            auto f_stock = full_inputs(w, "qsa", x, exact);
            CHECK(multi_qmv::counts.calls[rows] == stock_before,
                  "ENV=0 should not dispatch multi_qmv");
            CHECK(equal_bits_cpu(d_fused.qkv, d_stock.qkv) &&
                  equal_bits_cpu(d_fused.z, d_stock.z) &&
                  equal_bits_cpu(d_fused.a, d_stock.a) &&
                  equal_bits_cpu(d_fused.b, d_stock.b),
                  "delta_inputs 0-ULP mismatch b=%d g=%d rows=%d", bits, gs, rows);
            CHECK(equal_bits_cpu(f_fused.q, f_stock.q) &&
                  equal_bits_cpu(f_fused.k, f_stock.k) &&
                  equal_bits_cpu(f_fused.v, f_stock.v) &&
                  equal_bits_cpu(f_fused.index, f_stock.index),
                  "full_inputs 0-ULP mismatch b=%d g=%d rows=%d", bits, gs, rows);
        }
    }
    if (failures == fail_start) {
        std::printf("PASS attn_multi_qmv_0ulp_matrix\n");
    }
    const int fail_bf16 = failures;

    // 2. BF16 unquantized {in_proj_a, in_proj_b} probe & 0-ULP check (Qwen4 K=2048 & Qwen27 K=5120).
    for (auto [k, n] : std::array<std::pair<int, int>, 2>{{{2048, 32}, {5120, 48}}}) {
        vf::Weights w;
        add_affine_weight(w, "gdn.in_proj_qkv", 256, k, 64, 4, 1101u + k);
        add_affine_weight(w, "gdn.in_proj_z", 128, k, 64, 4, 1102u + k);
        add_bf16_weight(w, "gdn.in_proj_a", n, k, 1103u + k);
        add_bf16_weight(w, "gdn.in_proj_b", n, k, 1104u + k);
        for (int rows : {1, 2, 4, 5, 7, 8}) {
            auto x = mx::astype(
                mx::random::normal({rows, k}, mx::float32, 0.0f, 1.0f, mx::random::key(1110u + rows)),
                mx::bfloat16);
            mx::eval(x);
            const uint64_t before = multi_qmv::counts.bf16_pair_calls[rows];
            auto d_fused = delta_inputs(w, "gdn", x, rows > 1);
            const uint64_t after = multi_qmv::counts.bf16_pair_calls[rows];
            CHECK(after - before == 1, "BF16 a/b K=%d N=%d rows=%d did not activate", k, n, rows);
            EnvGuard off("VESPERFORGE_ATTN_MULTI_QMV", "0");
            const uint64_t stock_before = multi_qmv::counts.bf16_pair_calls[rows];
            auto d_stock = delta_inputs(w, "gdn", x, rows > 1);
            CHECK(multi_qmv::counts.bf16_pair_calls[rows] == stock_before,
                  "BF16 ENV=0 should not dispatch bf16_pair_gemv");
            CHECK(equal_bits_cpu(d_fused.a, d_stock.a) && equal_bits_cpu(d_fused.b, d_stock.b),
                  "BF16 a/b 0-ULP mismatch K=%d rows=%d", k, rows);
        }
    }
    if (failures == fail_bf16) {
        std::printf("PASS attn_multi_qmv_bf16_pair\n");
    }
    const int fail_special = failures;

    // 3. Row-isolated special values (normal / qNaN / +-Inf / subnormal+signed-zero) across
    //    affine 2-way GDN, affine 3-way QSA, BF16 pair, and offset()==4 contiguous view.
    {
        vf::Weights w;
        const int k = 1024;
        add_affine_weight(w, "gdn.in_proj_qkv", 256, k, 64, 4, 2101u);
        add_affine_weight(w, "gdn.in_proj_z", 128, k, 64, 4, 2102u);
        add_affine_weight(w, "gdn.in_proj_a", 32, k, 64, 4, 2103u);
        add_affine_weight(w, "gdn.in_proj_b", 32, k, 64, 4, 2104u);
        add_affine_weight(w, "qsa.q_proj", 512, k, 64, 4, 2111u);
        add_affine_weight(w, "qsa.k_proj", 128, k, 64, 4, 2112u);
        add_affine_weight(w, "qsa.v_proj", 128, k, 64, 4, 2113u);
        add_affine_weight(w, "qsa.indexer.index_qk_proj", 160, k, 64, 4, 2114u);
        add_affine_weight(w, "gdnb.in_proj_qkv", 256, k, 64, 4, 2121u);
        add_affine_weight(w, "gdnb.in_proj_z", 128, k, 64, 4, 2122u);
        add_bf16_weight(w, "gdnb.in_proj_a", 32, k, 2123u);
        add_bf16_weight(w, "gdnb.in_proj_b", 32, k, 2124u);

        std::vector<float> host(4 * k, 0.0f);
        std::mt19937 rng(2105u);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        for (int c = 0; c < k; ++c) host[0 * k + c] = dist(rng);
        for (int c = 0; c < k; ++c) host[1 * k + c] = dist(rng);
        host[1 * k + 17] = std::numeric_limits<float>::quiet_NaN();
        for (int c = 0; c < k; ++c) {
            host[2 * k + c] = (c % 2 == 0) ? std::numeric_limits<float>::infinity()
                                           : -std::numeric_limits<float>::infinity();
        }
        for (int c = 0; c < k; ++c) {
            host[3 * k + c] = (c % 3 == 0) ? -0.0f : (c % 3 == 1 ? 0.0f : 1e-40f);
        }
        auto x = mx::astype(array(host.data(), {4, k}, mx::float32), mx::bfloat16);
        mx::eval(x);

        const uint64_t aff_before = multi_qmv::counts.calls[4];
        const uint64_t bf16_before = multi_qmv::counts.bf16_pair_calls[4];
        auto d_fused = delta_inputs(w, "gdn", x, true);
        auto f_fused = full_inputs(w, "qsa", x, true);
        auto db_fused = delta_inputs(w, "gdnb", x, true);
        CHECK(multi_qmv::counts.calls[4] - aff_before == 2,
              "special values expected 2 affine multi_qmv calls");
        CHECK(multi_qmv::counts.bf16_pair_calls[4] - bf16_before == 1,
              "special values expected 1 bf16_pair call");

        EnvGuard off("VESPERFORGE_ATTN_MULTI_QMV", "0");
        auto d_stock = delta_inputs(w, "gdn", x, true);
        auto f_stock = full_inputs(w, "qsa", x, true);
        auto db_stock = delta_inputs(w, "gdnb", x, true);
        CHECK(equal_bits_nan_aware(d_fused.a, d_stock.a) &&
              equal_bits_nan_aware(d_fused.b, d_stock.b) &&
              equal_bits_nan_aware(f_fused.k, f_stock.k) &&
              equal_bits_nan_aware(f_fused.v, f_stock.v) &&
              equal_bits_nan_aware(f_fused.index, f_stock.index) &&
              equal_bits_nan_aware(db_fused.a, db_stock.a) &&
              equal_bits_nan_aware(db_fused.b, db_stock.b),
              "row-isolated special values mismatch");
        // Verify finite rows (row 0 normal, row 3 subnormal/+-0) stay finite with zero NaN bleed.
        auto check_finite_rows = [&](const array& fa, const array& sa, int n, const char* tag) {
            auto r0_f = mx::slice(fa, {0, 0}, {1, n});
            auto r0_s = mx::slice(sa, {0, 0}, {1, n});
            auto r3_f = mx::slice(fa, {3, 0}, {4, n});
            auto r3_s = mx::slice(sa, {3, 0}, {4, n});
            CHECK(mx::all(mx::isfinite(r0_f)).item<bool>() &&
                  mx::all(mx::isfinite(r3_f)).item<bool>() &&
                  equal_bits_cpu(r0_f, r0_s) && equal_bits_cpu(r3_f, r3_s),
                  "qNaN row bled into finite rows (%s)", tag);
        };
        check_finite_rows(d_fused.a, d_stock.a, 32, "gdn.a");
        check_finite_rows(f_fused.k, f_stock.k, 128, "qsa.k");
        check_finite_rows(db_fused.a, db_stock.a, 32, "gdnb.a");

        // Contiguous view with non-16B-aligned byte offset (offset() == 4 bytes = 2 bf16 elems).
        auto flat = mx::astype(
            mx::random::normal({4 * k + 2}, mx::float32, 0.0f, 1.0f, mx::random::key(2199u)),
            mx::bfloat16);
        mx::eval(flat);
        auto x_off = mx::reshape(mx::slice(flat, {2}, {4 * k + 2}), {4, k});
        mx::eval(x_off);
        CHECK(x_off.flags().row_contiguous && x_off.offset() == 4,
              "expected contiguous offset()==4 view, got rc=%d offset=%lld",
              int(x_off.flags().row_contiguous), static_cast<long long>(x_off.offset()));
        {
            EnvGuard on("VESPERFORGE_ATTN_MULTI_QMV", "1");
            const uint64_t oa = multi_qmv::counts.calls[4];
            const uint64_t ob = multi_qmv::counts.bf16_pair_calls[4];
            auto do_f = delta_inputs(w, "gdn", x_off, true);
            auto dbo_f = delta_inputs(w, "gdnb", x_off, true);
            CHECK(multi_qmv::counts.calls[4] - oa == 1 &&
                  multi_qmv::counts.bf16_pair_calls[4] - ob == 1,
                  "offset()==4 view did not dispatch fused kernels");
            EnvGuard off2("VESPERFORGE_ATTN_MULTI_QMV", "0");
            auto do_s = delta_inputs(w, "gdn", x_off, true);
            auto dbo_s = delta_inputs(w, "gdnb", x_off, true);
            CHECK(equal_bits_cpu(do_f.a, do_s.a) && equal_bits_cpu(do_f.b, do_s.b) &&
                  equal_bits_cpu(dbo_f.a, dbo_s.a) && equal_bits_cpu(dbo_f.b, dbo_s.b),
                  "offset()==4 view 0-ULP mismatch");
        }
    }
    if (failures == fail_special) {
        std::printf("PASS attn_multi_qmv_special_values\n");
    }
    const int fail_vram = failures;

    // 4. NAX Verify QMV non-interference + zero-copy data_shared_ptr + DeltaVRAM == 0 B.
    {
        vf::Weights w;
        const int k = 2048;
        add_affine_weight(w, "gdn.in_proj_qkv", 256, k, 64, 4, 3101u);
        add_affine_weight(w, "gdn.in_proj_z", 256, k, 64, 4, 3102u);
        add_affine_weight(w, "gdn.in_proj_a", 32, k, 64, 4, 3103u);
        add_affine_weight(w, "gdn.in_proj_b", 32, k, 64, 4, 3104u);
        add_affine_weight(w, "qsa.q_proj", 512, k, 64, 4, 3105u);
        add_affine_weight(w, "qsa.k_proj", 128, k, 64, 4, 3106u);
        add_affine_weight(w, "qsa.v_proj", 128, k, 64, 4, 3107u);
        add_affine_weight(w, "qsa.indexer.index_qk_proj", 256, k, 64, 4, 3108u);

        const auto ptr_a_before = w.get("gdn.in_proj_a.weight").data_shared_ptr();
        const auto ptr_k_before = w.get("qsa.k_proj.weight").data_shared_ptr();
        auto x = mx::astype(
            mx::random::normal({4, k}, mx::float32, 0.0f, 1.0f, mx::random::key(3110u)),
            mx::bfloat16);
        mx::eval(x);
        // Warm up probes first so memory measurement reflects steady-state residency.
        {
            auto d = delta_inputs(w, "gdn", x, true);
            auto f = full_inputs(w, "qsa", x, true);
            mx::eval(d.qkv, d.z, d.a, d.b, f.q, f.k, f.v, f.index);
        }
        mx::synchronize();
        mx::clear_cache();
        const size_t active_before = mx::get_active_memory();
        {
            auto d = delta_inputs(w, "gdn", x, true);
            auto f = full_inputs(w, "qsa", x, true);
            mx::eval(d.qkv, d.z, d.a, d.b, f.q, f.k, f.v, f.index);
        }
        mx::synchronize();
        mx::clear_cache();
        const size_t active_after = mx::get_active_memory();
        CHECK(active_after == active_before,
              "VRAM delta non-zero: before=%zu after=%zu", active_before, active_after);
        CHECK(w.get("gdn.in_proj_a.weight").data_shared_ptr() == ptr_a_before &&
              w.get("qsa.k_proj.weight").data_shared_ptr() == ptr_k_before,
              "weight data_shared_ptr changed (not zero-copy)");

        if (vf::nax_verify_qmv::available()) {
            vf::precision::Context nax_ctx;
            nax_ctx.plan = vf::precision::c_verify_nax_qmv;
            nax_ctx.phase = vf::precision::Phase::decode;
            vf::precision::Scope nax_scope{nax_ctx};
            const uint64_t nax_before = vf::nax_verify_qmv::calls[4];
            const uint64_t mq_before = multi_qmv::counts.calls[4];
            auto d = delta_inputs(w, "gdn", x, true);
            auto f = full_inputs(w, "qsa", x, true);
            mx::eval(d.qkv, d.z, d.a, d.b, f.q, f.k, f.v, f.index);
            const uint64_t nax_delta = vf::nax_verify_qmv::calls[4] - nax_before;
            const uint64_t mq_delta = multi_qmv::counts.calls[4] - mq_before;
            CHECK(nax_delta == 3,
                  "expected 3 NAX calls (qkv,z,q), got %llu",
                  (unsigned long long)nax_delta);
            CHECK(mq_delta == 2,
                  "expected 2 multi_qmv calls ({a,b} and narrow {k,v,idx}) under NAX, got %llu",
                  (unsigned long long)mq_delta);

            // Narrow N=512 group stays on multi_qmv at rows=8 with 0 NAX calls, while N>=1024 yields.
            vf::Weights wn;
            add_affine_weight(wn, "narrow.k_proj", 512, k, 64, 4, 3121u);
            add_affine_weight(wn, "narrow.v_proj", 512, k, 64, 4, 3122u);
            add_affine_weight(wn, "narrow.indexer.index_qk_proj", 512, k, 64, 4, 3123u);
            add_affine_weight(wn, "wide.a", 1024, k, 64, 4, 3124u);
            add_affine_weight(wn, "wide.b", 512, k, 64, 4, 3125u);
            auto x8 = mx::astype(
                mx::random::normal({8, k}, mx::float32, 0.0f, 1.0f, mx::random::key(3126u)),
                mx::bfloat16);
            mx::eval(x8);
            const std::array<std::string, 3> narrow_p{
                "narrow.k_proj", "narrow.v_proj", "narrow.indexer.index_qk_proj"};
            const std::array<std::string, 2> wide_p{"wide.a", "wide.b"};
            const uint64_t nax8_before = vf::nax_verify_qmv::calls[8];
            const uint64_t mq8_before = multi_qmv::counts.calls[8];
            auto fused_narrow = multi_qmv::try_affine(wn, x8, true, narrow_p);
            CHECK(fused_narrow.has_value() && fused_narrow->size() == 3,
                  "narrow N=512 group must stay on multi_qmv at rows=8 under NAX");
            mx::eval((*fused_narrow)[0], (*fused_narrow)[1], (*fused_narrow)[2]);
            CHECK(multi_qmv::counts.calls[8] - mq8_before == 1,
                  "narrow N=512 group expected 1 multi_qmv call at rows=8");
            CHECK(vf::nax_verify_qmv::calls[8] == nax8_before,
                  "narrow N=512 group must not dispatch nax_verify_qmv at rows=8");
            const uint64_t mq8_wide_before = multi_qmv::counts.calls[8];
            auto fused_wide = multi_qmv::try_affine(wn, x8, true, wide_p);
            CHECK(!fused_wide.has_value() && multi_qmv::counts.calls[8] == mq8_wide_before,
                  "wide N=1024 group must yield to nax_verify_qmv at rows=8");
            auto wy0 = wn.linear(x8, wide_p[0], true);
            auto wy1 = wn.linear(x8, wide_p[1], true);
            mx::eval(wy0, wy1);
            CHECK(vf::nax_verify_qmv::calls[8] - nax8_before == 2,
                  "wide N=1024 fallback expected 2 NAX calls at rows=8");
            {
                vf::precision::Context exact_ctx;
                exact_ctx.plan = vf::precision::exact;
                exact_ctx.phase = vf::precision::Phase::decode;
                vf::precision::Scope exact_scope{exact_ctx};
                for (size_t i = 0; i < narrow_p.size(); ++i) {
                    CHECK(equal_bits_cpu((*fused_narrow)[i], wn.linear(x8, narrow_p[i], true)),
                          "narrow N=512 multi_qmv output %zu mismatch vs Plan::EXACT", i);
                }
            }
        }
    }
    if (failures == fail_vram) {
        std::printf("PASS attn_multi_qmv_vram_zerocopy_nax\n");
    }
    const int fail_fallback = failures;

    // 5. Fallback negative tests: rows==0, rows==9, float16, strided x, exact_lanes=false (rows=4), CPU.
    {
        vf::Weights w;
        const int k = 1024;
        add_affine_weight(w, "gdn.in_proj_qkv", 256, k, 64, 4, 4101u);
        add_affine_weight(w, "gdn.in_proj_z", 128, k, 64, 4, 4102u);
        add_affine_weight(w, "gdn.in_proj_a", 32, k, 64, 4, 4103u);
        add_affine_weight(w, "gdn.in_proj_b", 32, k, 64, 4, 4104u);

        auto total_calls = [] {
            uint64_t s = 0;
            for (auto c : multi_qmv::counts.calls) s += c;
            for (auto c : multi_qmv::counts.bf16_pair_calls) s += c;
            return s;
        };

        // rows == 0
        {
            const uint64_t b = total_calls();
            auto x0 = mx::zeros({0, k}, mx::bfloat16);
            auto d = delta_inputs(w, "gdn", x0, true);
            mx::eval(d.qkv, d.z, d.a, d.b);
            CHECK(total_calls() == b && d.a.shape(0) == 0, "rows==0 fallback failed");
        }
        // rows == 9 (> max_rows)
        {
            const uint64_t b = total_calls();
            auto x9 = mx::zeros({9, k}, mx::bfloat16);
            auto d = delta_inputs(w, "gdn", x9, true);
            mx::eval(d.qkv, d.z, d.a, d.b);
            CHECK(total_calls() == b, "rows==9 fallback failed");
        }
        // exact_lanes == false with rows == 4
        {
            const uint64_t b = total_calls();
            auto x4 = mx::zeros({4, k}, mx::bfloat16);
            auto d = delta_inputs(w, "gdn", x4, false);
            mx::eval(d.qkv, d.z, d.a, d.b);
            CHECK(total_calls() == b, "rows==4 exact_lanes=false fallback failed");
        }
        // strided x (step-2 column slice of [4, 2*k])
        {
            const uint64_t b = total_calls();
            auto base = mx::astype(
                mx::random::normal({4, 2 * k}, mx::float32, 0.0f, 1.0f, mx::random::key(4199u)),
                mx::bfloat16);
            mx::eval(base);
            auto xt = mx::slice(base, {0, 0}, {4, 2 * k}, {1, 2});
            mx::eval(xt);
            CHECK(!xt.flags().row_contiguous, "expected non-contiguous strided x");
            auto d = delta_inputs(w, "gdn", xt, true);
            mx::eval(d.qkv, d.z, d.a, d.b);
            CHECK(total_calls() == b, "strided x fallback failed");
        }
        // non-default dtype float16 with otherwise-qualifying rows==4, exact_lanes==true
        {
            vf::Weights wf16;
            auto make_f16 = [&](const std::string& p, int n, uint32_t seed) {
                auto mat = mx::astype(
                    mx::random::normal({n, k}, mx::float32, 0.0f, 0.04f, mx::random::key(seed)),
                    mx::float16);
                auto q = mx::quantize(mat, 64, 4);
                mx::eval(q[0], q[1], q[2]);
                wf16.tensors.emplace(p + ".weight", std::move(q[0]));
                wf16.tensors.emplace(p + ".scales", std::move(q[1]));
                wf16.tensors.emplace(p + ".biases", std::move(q[2]));
                wf16.overrides.emplace(p, vf::Quant{64, 4});
            };
            make_f16("gdn.in_proj_qkv", 256, 4201u);
            make_f16("gdn.in_proj_z", 128, 4202u);
            make_f16("gdn.in_proj_a", 32, 4203u);
            make_f16("gdn.in_proj_b", 32, 4204u);
            const uint64_t b = total_calls();
            auto xf16 = mx::zeros({4, k}, mx::float16);
            auto d = delta_inputs(wf16, "gdn", xf16, true);
            mx::eval(d.qkv, d.z, d.a, d.b);
            CHECK(total_calls() == b, "float16 fallback failed");
        }
        // Routing::row_exact_qmv == Override::disabled fallback
        {
            vf::precision::Context dis_ctx;
            dis_ctx.routing.row_exact_qmv = vf::precision::Override::disabled;
            vf::precision::Scope dis_scope{dis_ctx};
            const uint64_t b = total_calls();
            auto x4 = mx::zeros({4, k}, mx::bfloat16);
            auto d = delta_inputs(w, "gdn", x4, true);
            mx::eval(d.qkv, d.z, d.a, d.b);
            CHECK(total_calls() == b, "Override::disabled fallback failed");
        }
        // CPU default device fallback (RAII ScopedDefaultDevice) with qualifying rows==4, exact_lanes==true
        {
            struct ScopedDefaultDevice {
                mx::Device prev;
                explicit ScopedDefaultDevice(mx::Device next) : prev(mx::default_device()) {
                    mx::set_default_device(next);
                }
                ~ScopedDefaultDevice() { mx::set_default_device(prev); }
            };
            const uint64_t b = total_calls();
            {
                ScopedDefaultDevice cpu_scope(mx::Device::cpu);
                auto xcpu = mx::zeros({4, k}, mx::bfloat16);
                auto d = delta_inputs(w, "gdn", xcpu, true);
                mx::eval(d.qkv, d.z, d.a, d.b);
            }
            CHECK(total_calls() == b, "CPU fallback failed");
        }
    }
    if (failures == fail_fallback) {
        std::printf("PASS attn_multi_qmv_fallbacks\n");
    }
}

static bool exact_bf16_equal(const array& a, const array& b) {
    auto ac = mx::contiguous(a);
    auto bc = mx::contiguous(b);
    mx::eval(ac, bc);
    if (ac.shape() != bc.shape() || ac.dtype() != bc.dtype()) return false;
    return std::memcmp(ac.data<uint16_t>(), bc.data<uint16_t>(), ac.nbytes()) == 0;
}

static bool exact_bf16_equal_allow_nan(const array& a, const array& b) {
    auto ac = mx::contiguous(a);
    auto bc = mx::contiguous(b);
    mx::eval(ac, bc);
    if (ac.shape() != bc.shape() || ac.dtype() != bc.dtype()) return false;
    const auto* ap = ac.data<uint16_t>();
    const auto* bp = bc.data<uint16_t>();
    const size_t n = ac.size();
    for (size_t i = 0; i < n; ++i) {
        const bool a_nan = ((ap[i] & 0x7F80u) == 0x7F80u) && ((ap[i] & 0x007Fu) != 0u);
        const bool b_nan = ((bp[i] & 0x7F80u) == 0x7F80u) && ((bp[i] & 0x007Fu) != 0u);
        if (a_nan && b_nan) continue;
        if (ap[i] != bp[i]) return false;
    }
    return true;
}

struct ScopedEnvVar {
    std::string key;
    std::optional<std::string> prev;
    ScopedEnvVar(const char* k, const char* v) : key(k) {
        if (const char* old = std::getenv(k)) prev = old;
        setenv(k, v, 1);
    }
    ~ScopedEnvVar() {
        if (prev) setenv(key.c_str(), prev->c_str(), 1);
        else unsetenv(key.c_str());
    }
};

struct ScopedDefaultDevice {
    mx::Device prev;
    explicit ScopedDefaultDevice(mx::Device next) : prev(mx::default_device()) {
        mx::set_default_device(next);
    }
    ~ScopedDefaultDevice() { mx::set_default_device(prev); }
};

static void test_index_key_lanes() {
    using namespace vf::attention_detail;
    for (const bool yarn : {false, true}) {
        const RotaryEmbedding rotary(yarn);
        for (const auto dtype : {mx::bfloat16, mx::float32}) {
            CHECK(index_keys_lanes_qualified(dtype, yarn),
                  "QSA lane probe rejected the 4-byte weight view");
            vf::Weights weights;
            const int offset = dtype == mx::float32 ? 1 : 2;
            auto backing = mx::astype(mx::random::normal({128 + offset}, mx::float32, 0.f,
                                          0.25f, mx::random::key(947u)), dtype);
            auto weight = mx::slice(backing, {offset}, {offset + 128});
            mx::eval(weight);
            CHECK(weight.ndim() == 1 && weight.offset() == 4u && weight.flags().row_contiguous,
                  "QSA lane test weight is not a contiguous 1D view at byte 4");
            weights.tensors.emplace("idx.k_layernorm.weight", weight);
            for (const int width : {2, 3, 4}) {
                for (const int rpl : {1, 2}) {
                    for (const bool nonfinite : {false, true}) {
                        std::array<vf::AttentionCache, 4> reference, packed, frontier;
                        std::array<vf::AttentionCache*, 4> refs;
                        std::array<IndexFirstTail, 4> first;
                        std::vector<int32_t> positions, all_tails;
                        const float specials[] = {std::numeric_limits<float>::quiet_NaN(),
                                                  std::numeric_limits<float>::infinity(),
                                                  -std::numeric_limits<float>::infinity()};
                        auto data = mx::random::normal({width * rpl, 128}, mx::float32, 0.f,
                                                       1.f, mx::random::key(457u));
                        if (nonfinite) {
                            const array poison(specials, {1, 3}, mx::float32);
                            for (int r = 0; r < width * rpl; ++r) {
                                data = mx::slice_update(data, poison, {r, 0}, {r + 1, 3});
                            }
                        }
                        constexpr int key_start = index_heads * index_head_dim;
                        const auto projection = mx::concatenate(
                            {mx::zeros({width * rpl, key_start}, mx::bfloat16),
                             mx::astype(data, mx::bfloat16)}, 1);
                        const auto raw = mx::slice(projection, {0, key_start},
                                                  {width * rpl, key_start + index_head_dim});
                        for (int n = 0; n < width; ++n) {
                            const int count = n == 0 ? 3 : n - 1;
                            const int end = 1048400 + count;
                            for (int r = 0; r < rpl; ++r) {
                                positions.insert(positions.end(), {end+r, end+r+9, end+r-9});
                            }
                            if (count) {
                                all_tails.clear();
                                for (int r = end - count; r < end; ++r) {
                                    all_tails.insert(all_tails.end(), {r, r+9, r-9});
                                }
                                reference[n].index_tail = mx::astype(
                                    mx::random::normal({count, 128}, mx::float32, 0.f, 1.f,
                                                       mx::random::key(751u + n)), mx::bfloat16);
                                mx::eval(*reference[n].index_tail);
                                reference[n].index_tail_positions = array(all_tails.data(), {count, 3}, mx::int32);
                            }
                            refs[n] = &packed[n];
                        }
                        const array pos(positions.data(), {width * rpl, 3}, mx::int32);
                        packed = frontier = reference;
                        for (int n = 0; n < width; ++n) {
                            const int start = n * rpl;
                            append_index_keys(weights, "idx", mx::slice(raw, {start, 0}, {start+rpl, 128}),
                                              mx::slice(pos, {start, 0}, {start+rpl, 3}), reference[n], rotary);
                            if (rpl == 2) {
                                append_index_keys(weights, "idx", mx::slice(raw, {start, 0}, {start+1, 128}),
                                                  mx::slice(pos, {start, 0}, {start+1, 3}), frontier[n], rotary);
                            }
                        }
                        auto caches = std::span(refs).first(width);
                        auto snaps = rpl == 2 ? std::span(first).first(width) : std::span<IndexFirstTail>{};
                        {
                            ScopedEnvVar off("VESPERFORGE_QSA_INDEX_KEYS_LANES", "0");
                            CHECK(!append_index_keys_lanes(weights, "idx", raw, pos, caches, rpl,
                                                           rotary, false, snaps), "QSA lane ENV=0 did not decline");
                        }
                        {
                            ScopedDefaultDevice cpu(mx::Device::cpu);
                            CHECK(!append_index_keys_lanes(weights, "idx", raw, pos, caches, rpl,
                                                           rotary, false, snaps), "QSA lane CPU did not decline");
                        }
                        CHECK(append_index_keys_lanes(weights, "idx", raw, pos, caches, rpl,
                                                      rotary, false, snaps), "QSA lane kernel declined W=%d", width);
                        const auto equal_keys = [&](const auto& a, const auto& b) {
                            return bool(a) == bool(b) && (!a || (nonfinite
                                ? exact_bf16_equal_allow_nan(*a, *b) : exact_bf16_equal(*a, *b)));
                        };
                        const auto equal_pos = [](const std::optional<array>& a, const std::optional<array>& b) {
                            if (bool(a) != bool(b)) return false;
                            if (!a) return true;
                            auto lhs = mx::contiguous(*a), rhs = mx::contiguous(*b);
                            mx::eval(lhs, rhs);
                            return lhs.shape() == rhs.shape() &&
                                std::memcmp(lhs.data<int32_t>(), rhs.data<int32_t>(), lhs.nbytes()) == 0;
                        };
                        for (int n = 0; n < width; ++n) {
                            CHECK(equal_keys(reference[n].index_keys, packed[n].index_keys) &&
                                  equal_keys(reference[n].index_tail, packed[n].index_tail) &&
                                  equal_pos(reference[n].index_tail_positions, packed[n].index_tail_positions),
                                  "QSA lane cache differs W=%d rpl=%d lane=%d", width, rpl, n);
                            if (rpl == 2) {
                                CHECK(equal_keys(frontier[n].index_tail, first[n].keys) &&
                                      equal_pos(frontier[n].index_tail_positions, first[n].positions),
                                      "QSA lane first frontier differs W=%d lane=%d", width, n);
                            }
                        }
                    }
                }
            }
        }
    }
}

static void test_flash_cohort_zero_concat() {
    using namespace vf::attention_detail;
    std::printf("== Flash/Qwen cohort zero-concat\n");
    const int fail_start = failures;

    // 1. W=2, 3, 4 heterogeneous lengths for GDN run_lanes(silu=false) & QSA out_gate_lanes
    const std::vector<std::vector<int>> len_cases = {
        {13, 7},
        {19, 1, 11},
        {1024, 513, 1, 257},
    };
    for (const auto& lens : len_cases) {
        const int total_rows = std::accumulate(lens.begin(), lens.end(), 0);
        // GDN out_norm lanes (Hv=48, 32; norm BF16 and F32)
        for (int hv : {48, 32}) {
            for (mx::Dtype w_dtype : {mx::bfloat16, mx::float32}) {
                std::vector<array> y_lanes;
                for (size_t i = 0; i < lens.size(); ++i) {
                    y_lanes.push_back(mx::astype(
                        mx::random::normal({1, lens[i], hv, 128}, mx::float32, 0.f, 1.f,
                                           mx::random::key(7001u + i + hv)),
                        mx::bfloat16));
                }
                auto z_all = mx::astype(
                    mx::random::normal({total_rows, hv * 128}, mx::float32, 0.f, 4.f,
                                       mx::random::key(7101u + hv)),
                    mx::bfloat16);
                auto norm_w = mx::astype(
                    mx::random::normal({128}, mx::float32, 0.f, 1.f,
                                       mx::random::key(7201u + hv)),
                    w_dtype);
                const uint64_t before = vf::gdn_out_norm::lanes_calls.load(std::memory_order_relaxed);
                auto got = vf::gdn_out_norm::run_lanes(y_lanes, z_all, norm_w, eps, false);
                CHECK(vf::gdn_out_norm::lanes_calls.load(std::memory_order_relaxed) == before + 1,
                      "gdn_out_norm::run_lanes did not dispatch fused kernel");
                std::vector<array> ref_parts;
                int off = 0;
                for (size_t i = 0; i < lens.size(); ++i) {
                    auto z_seg = mx::reshape(
                        mx::slice(z_all, {off, 0}, {off + lens[i], hv * 128}),
                        {1, lens[i], hv, 128});
                    ref_parts.push_back(mx::reshape(
                        vf::gdn_out_norm::run(y_lanes[i], z_seg, norm_w, eps, false),
                        {lens[i], hv * 128}));
                    off += lens[i];
                }
                auto ref = mx::concatenate(std::move(ref_parts), 0);
                CHECK(exact_bf16_equal(got, ref),
                      "gdn_out_norm::run_lanes(silu=false) 0-ULP mismatch W=%zu Hv=%d",
                      lens.size(), hv);
            }
        }
        // QSA out_gate_lanes (Hq=16, 24; BLHD row-contiguous)
        for (int hq : {16, 24}) {
            std::vector<array> out_lanes;
            for (size_t i = 0; i < lens.size(); ++i) {
                out_lanes.push_back(mx::astype(
                    mx::random::normal({lens[i], hq, full_head_dim}, mx::float32, 0.f, 1.f,
                                       mx::random::key(7301u + i * 31u + hq)),
                    mx::bfloat16));
            }
            auto q_proj_all = mx::astype(
                mx::random::normal({total_rows, hq * 2 * full_head_dim}, mx::float32, 0.f, 4.f,
                                   mx::random::key(7401u + hq)),
                mx::bfloat16);
            const uint64_t before = qsa_out_gate_lanes_calls.load(std::memory_order_relaxed);
            auto got = qsa_out_gate_lanes(out_lanes, q_proj_all, hq);
            CHECK(qsa_out_gate_lanes_calls.load(std::memory_order_relaxed) == before + 1,
                  "qsa_out_gate_lanes did not dispatch fused kernel");
            std::vector<array> ref_parts;
            int off = 0;
            for (size_t i = 0; i < lens.size(); ++i) {
                auto q_seg = mx::reshape(
                    mx::slice(q_proj_all, {off, 0}, {off + lens[i], hq * 2 * full_head_dim}),
                    {lens[i], hq, 2 * full_head_dim});
                auto gate_i = mx::slice(q_seg, {0, 0, full_head_dim},
                                        {lens[i], hq, 2 * full_head_dim});
                ref_parts.push_back(qsa_out_gate_stock(out_lanes[i], gate_i, lens[i], hq));
                off += lens[i];
            }
            auto ref = mx::concatenate(std::move(ref_parts), 0);
            CHECK(exact_bf16_equal(got, ref),
                  "qsa_out_gate_lanes 0-ULP mismatch W=%zu Hq=%d",
                  lens.size(), hq);
        }
    }

    // 2. End-to-end GDN delta_state_scan + run_lanes and QSA hoisted Q RoPE + full_attention_core + qsa_out_gate_lanes
    {
        const std::vector<int> lens{17, 1, 9, 5};
        const int total_rows = 32;
        constexpr int hidden = 64;
        constexpr int q_heads = 16;
        constexpr int hv = 32;
        constexpr int conv_ch = 2 * gdn_key_heads * gdn_head_dim + hv * gdn_head_dim;
        vf::Weights w;
        auto add_bf16 = [&](const std::string& name, const mx::Shape& shape, uint64_t seed, float sd = 0.2f) {
            w.tensors.emplace(name, mx::astype(
                mx::random::normal(shape, mx::float32, 0.f, sd, mx::random::key(seed)),
                mx::bfloat16));
        };
        // GDN weights
        add_bf16("gdn.in_proj_qkv.weight", {conv_ch, hidden}, 8001u, 0.1f);
        add_bf16("gdn.in_proj_z.weight", {hv * gdn_head_dim, hidden}, 8002u, 0.1f);
        add_bf16("gdn.in_proj_a.weight", {hv, hidden}, 8003u, 0.1f);
        add_bf16("gdn.in_proj_b.weight", {hv, hidden}, 8004u, 0.1f);
        add_bf16("gdn.conv1d.weight", {conv_ch, conv_width, 1}, 8005u, 0.2f);
        add_bf16("gdn.A_log", {hv}, 8006u, 0.2f);
        add_bf16("gdn.dt_bias", {hv}, 8007u, 0.2f);
        add_bf16("gdn.norm.weight", {gdn_head_dim}, 8008u, 0.5f);
        // QSA weights
        add_bf16("qsa.q_proj.weight", {2 * q_heads * full_head_dim, hidden}, 8011u, 0.1f);
        add_bf16("qsa.k_proj.weight", {kv_heads * full_head_dim, hidden}, 8012u, 0.1f);
        add_bf16("qsa.v_proj.weight", {kv_heads * full_head_dim, hidden}, 8013u, 0.1f);
        add_bf16("qsa.indexer.index_qk_proj.weight", {(index_heads + 1) * index_head_dim, hidden}, 8014u, 0.1f);
        add_bf16("qsa.q_norm.weight", {full_head_dim}, 8015u, 0.2f);
        add_bf16("qsa.k_norm.weight", {full_head_dim}, 8016u, 0.2f);
        add_bf16("qsa.indexer.q_layernorm.weight", {index_head_dim}, 8017u, 0.2f);
        add_bf16("qsa.indexer.k_layernorm.weight", {index_head_dim}, 8018u, 0.2f);
        auto x = mx::astype(
            mx::random::normal({total_rows, hidden}, mx::float32, 0.f, 0.5f, mx::random::key(8020u)),
            mx::bfloat16);

        // GDN end-to-end (cold then warm, so rows==1 hits both cold and warm recurrent cache)
        std::vector<vf::AttentionCache> caches_fused(lens.size()), caches_ref(lens.size());
        for (int pass = 0; pass < 2; ++pass) {
            const auto proj = delta_inputs(w, "gdn", x);
            const auto& norm_w = w.get("gdn.norm.weight");
            const auto& dt_bias = w.get("gdn.dt_bias");
            const auto& rate_log = w.get("gdn.A_log");
            auto db_all = gdn_decay_beta_fused(proj.a, proj.b, dt_bias, rate_log);
            std::vector<array> y_lanes, ref_states;
            int off = 0;
            for (size_t i = 0; i < lens.size(); ++i) {
                const std::pair<array, array> lane_db{
                    mx::slice(db_all[0], {0, off, 0}, {1, off + lens[i], hv}),
                    mx::slice(db_all[1], {0, off, 0}, {1, off + lens[i], hv})};
                auto scan = delta_state_scan(w, "gdn", proj.segment(off, lens[i]),
                                             caches_fused[i], DeltaVariant::FlashNext, &lane_db);
                y_lanes.push_back(std::move(scan.y));
                ref_states.push_back(delta_state(w, "gdn", proj.segment(off, lens[i]),
                                                 caches_ref[i], DeltaVariant::FlashNext, true));
                off += lens[i];
            }
            auto got = vf::gdn_out_norm::run_lanes(y_lanes, proj.z, norm_w, eps, false);
            auto ref = mx::concatenate(std::move(ref_states), 0);
            CHECK(exact_bf16_equal(got, ref),
                  "GDN cohort delta_state_scan + run_lanes 0-ULP mismatch pass=%d", pass);
        }

        // QSA end-to-end with hoisted Q norm+RoPE + full_attention_core + qsa_out_gate_lanes
        for (bool yarn : {false, true}) {
            const RotaryEmbedding rotary(yarn);
            std::vector<vf::AttentionCache> q_caches_fused(lens.size()), q_caches_ref(lens.size());
            const auto proj = full_inputs(w, "qsa", x);
            std::vector<array> pos_lanes;
            for (size_t i = 0; i < lens.size(); ++i) {
                pos_lanes.push_back(mx::reshape(
                    mx::arange(static_cast<int>(i) * 100, static_cast<int>(i) * 100 + lens[i] * 3, mx::int32),
                    {lens[i], 3}));
            }
            auto all_pos = mx::concatenate(pos_lanes, 0);
            auto all_trig = rope_cos_sin(all_pos, rotary, mx::bfloat16);
            auto q_all = mx::slice(mx::reshape(proj.q, {total_rows, q_heads, 2 * full_head_dim}),
                                   {0, 0, 0}, {total_rows, q_heads, full_head_dim});
            auto q_all_rot = centered_norm_rope_fused(
                q_all, w.get("qsa.q_norm.weight"), all_trig.first, all_trig.second, false);
            std::vector<array> out_lanes, ref_states;
            int off = 0;
            for (size_t i = 0; i < lens.size(); ++i) {
                auto q_lane = mx::slice(q_all_rot, {off, 0, 0}, {off + lens[i], q_heads, full_head_dim});
                const std::pair<array, array> trig_lane{
                    mx::slice(all_trig.first, {off, 0}, {off + lens[i], RotaryEmbedding::half}),
                    mx::slice(all_trig.second, {off, 0}, {off + lens[i], RotaryEmbedding::half})};
                auto lane_out = full_attention_core(
                    w, "qsa", proj.segment(off, lens[i]), pos_lanes[i], q_caches_fused[i],
                    rotary, true, false, false, 0, nullptr, &q_lane, &trig_lane);
                out_lanes.push_back(std::move(lane_out));
                ref_states.push_back(full_attention_state(
                    w, "qsa", proj.segment(off, lens[i]), pos_lanes[i], q_caches_ref[i],
                    rotary, true));
                off += lens[i];
            }
            auto got = qsa_out_gate_lanes(out_lanes, proj.q, q_heads);
            auto ref = mx::concatenate(std::move(ref_states), 0);
            CHECK(exact_bf16_equal(got, ref),
                  "QSA cohort hoisted Q RoPE + out_gate_lanes 0-ULP mismatch yarn=%d", int(yarn));
        }
    }

    // 3. 1D real 4B slice (offset == 4u && % 16 == 4) alignment safety
    {
        constexpr int hq = 16;
        constexpr std::array<int, 2> lens{3, 5};
        constexpr int total_rows = 8;
        auto make_4b_sliced = [](const mx::Shape& shape, uint64_t seed) {
            size_t elems = 1;
            for (int d : shape) elems *= static_cast<size_t>(d);
            auto flat = mx::astype(
                mx::random::normal({static_cast<int>(elems + 4)}, mx::float32, 0.f, 2.f,
                                   mx::random::key(seed)),
                mx::bfloat16);
            mx::eval(flat);
            auto sliced = mx::reshape(mx::slice(flat, {2}, {static_cast<int>(2 + elems)}), shape);
            mx::eval(sliced);
            const size_t byte_off = sliced.offset();
            const uintptr_t addr = reinterpret_cast<uintptr_t>(sliced.data<uint16_t>());
            CHECK(byte_off == 4u && (byte_off % 16u) == 4u,
                  "4B slice byte offset expected 4 (%%16==4), got %zu", byte_off);
            CHECK((addr % 16u) == 4u,
                  "4B slice pointer expected %%16==4, got %zu", size_t(addr % 16u));
            return sliced;
        };
        auto o0 = make_4b_sliced({lens[0], hq, full_head_dim}, 8501u);
        auto o1 = make_4b_sliced({lens[1], hq, full_head_dim}, 8502u);
        auto qp = make_4b_sliced({total_rows, hq * 2 * full_head_dim}, 8503u);
        std::vector<array> ol{o0, o1};
        auto got = qsa_out_gate_lanes(ol, qp, hq);
        auto ref0 = qsa_out_gate_stock(
            o0, mx::slice(mx::reshape(mx::slice(qp, {0, 0}, {lens[0], hq * 2 * full_head_dim}),
                                      {lens[0], hq, 2 * full_head_dim}),
                          {0, 0, full_head_dim}, {lens[0], hq, 2 * full_head_dim}),
            lens[0], hq);
        auto ref1 = qsa_out_gate_stock(
            o1,
            mx::slice(mx::reshape(mx::slice(qp, {lens[0], 0}, {total_rows, hq * 2 * full_head_dim}),
                                  {lens[1], hq, 2 * full_head_dim}),
                      {0, 0, full_head_dim}, {lens[1], hq, 2 * full_head_dim}),
            lens[1], hq);
        auto ref = mx::concatenate({ref0, ref1}, 0);
        CHECK(exact_bf16_equal(got, ref), "qsa_out_gate_lanes 1D 4B slice 0-ULP mismatch");

        // Also verify gdn_out_norm::run_lanes(silu=false) on 4B slices
        constexpr int hv = 32;
        auto y0 = make_4b_sliced({1, lens[0], hv, 128}, 8511u);
        auto y1 = make_4b_sliced({1, lens[1], hv, 128}, 8512u);
        auto za = make_4b_sliced({total_rows, hv * 128}, 8513u);
        auto nw = make_4b_sliced({128}, 8514u);
        std::vector<array> yl{y0, y1};
        auto got_g = vf::gdn_out_norm::run_lanes(yl, za, nw, eps, false);
        auto r0 = mx::reshape(vf::gdn_out_norm::run(
            y0, mx::reshape(mx::slice(za, {0, 0}, {lens[0], hv * 128}), {1, lens[0], hv, 128}),
            nw, eps, false), {lens[0], hv * 128});
        auto r1 = mx::reshape(vf::gdn_out_norm::run(
            y1, mx::reshape(mx::slice(za, {lens[0], 0}, {total_rows, hv * 128}), {1, lens[1], hv, 128}),
            nw, eps, false), {lens[1], hv * 128});
        CHECK(exact_bf16_equal(got_g, mx::concatenate({r0, r1}, 0)),
              "gdn_out_norm::run_lanes 1D 4B slice 0-ULP mismatch");
    }

    // 4. Single-lane qNaN / +-Inf / -0.0 / subnormal cross-lane isolation
    {
        constexpr int hq = 16;
        constexpr std::array<int, 4> lens{4, 4, 4, 4};
        constexpr int total_rows = 16;
        std::vector<array> clean_lanes;
        for (size_t i = 0; i < 4; ++i) {
            clean_lanes.push_back(mx::astype(
                mx::random::normal({lens[i], hq, full_head_dim}, mx::float32, 0.f, 1.f,
                                   mx::random::key(8601u + i)),
                mx::bfloat16));
        }
        auto clean_qp = mx::astype(
            mx::random::normal({total_rows, hq * 2 * full_head_dim}, mx::float32, 0.f, 2.f,
                               mx::random::key(8610u)),
            mx::bfloat16);
        auto clean_out = qsa_out_gate_lanes(clean_lanes, clean_qp, hq);

        // Poison lane 1 with qNaN (0x7FC0), +Inf (0x7F80), -Inf (0xFF80), -0.0 (0x8000), +subnormal (0x0001), -subnormal (0x8001)
        const std::array<uint16_t, 6> specials{0x7FC0u, 0x7F80u, 0xFF80u, 0x8000u, 0x0001u, 0x8001u};
        std::vector<uint16_t> poisoned_l1(static_cast<size_t>(lens[1] * hq * full_head_dim), 0x3F80u);
        for (size_t k = 0; k < poisoned_l1.size(); ++k) {
            poisoned_l1[k] = specials[k % specials.size()];
        }
        auto poisoned_out_arr = mx::view(
            array(poisoned_l1.data(), {lens[1], hq, full_head_dim}, mx::uint16), mx::bfloat16);
        std::vector<array> poisoned_lanes = clean_lanes;
        poisoned_lanes[1] = poisoned_out_arr;

        auto qp_copy = mx::contiguous(clean_qp);
        mx::eval(qp_copy);
        std::vector<uint16_t> qp_bits(qp_copy.data<uint16_t>(), qp_copy.data<uint16_t>() + qp_copy.size());
        const size_t row_stride = static_cast<size_t>(hq * 2 * full_head_dim);
        for (int r = lens[0]; r < lens[0] + lens[1]; ++r) {
            for (size_t c = 0; c < row_stride; ++c) {
                qp_bits[static_cast<size_t>(r) * row_stride + c] = specials[(r + c) % specials.size()];
            }
        }
        auto poisoned_qp = mx::view(
            array(qp_bits.data(), {total_rows, hq * 2 * full_head_dim}, mx::uint16), mx::bfloat16);

        auto got_poisoned = qsa_out_gate_lanes(poisoned_lanes, poisoned_qp, hq);
        // Clean lanes 0, 2, 3 must be bit-identical to clean_out
        CHECK(exact_bf16_equal(mx::slice(got_poisoned, {0, 0}, {4, hq * full_head_dim}),
                               mx::slice(clean_out, {0, 0}, {4, hq * full_head_dim})),
              "Lane 0 contaminated by lane 1 specials");
        CHECK(exact_bf16_equal(mx::slice(got_poisoned, {8, 0}, {16, hq * full_head_dim}),
                               mx::slice(clean_out, {8, 0}, {16, hq * full_head_dim})),
              "Lanes 2..3 contaminated by lane 1 specials");
        // Lane 1 itself must match stock (allowing canonical NaN payload differences)
        auto q_seg1 = mx::reshape(
            mx::slice(poisoned_qp, {4, 0}, {8, hq * 2 * full_head_dim}),
            {4, hq, 2 * full_head_dim});
        auto gate1 = mx::slice(q_seg1, {0, 0, full_head_dim}, {4, hq, 2 * full_head_dim});
        auto ref_l1 = qsa_out_gate_stock(poisoned_out_arr, gate1, 4, hq);
        CHECK(exact_bf16_equal_allow_nan(mx::slice(got_poisoned, {4, 0}, {8, hq * full_head_dim}), ref_l1),
              "Lane 1 specials mismatch stock");
    }

    // 5. ENV=0 and CPU fallback checks
    {
        constexpr int hq = 16;
        constexpr int hv = 32;
        std::vector<array> ol{
            mx::astype(mx::random::normal({4, hq, full_head_dim}, mx::float32, 0.f, 1.f, mx::random::key(8701u)), mx::bfloat16),
            mx::astype(mx::random::normal({6, hq, full_head_dim}, mx::float32, 0.f, 1.f, mx::random::key(8702u)), mx::bfloat16),
        };
        auto qp = mx::astype(mx::random::normal({10, hq * 2 * full_head_dim}, mx::float32, 0.f, 2.f, mx::random::key(8703u)), mx::bfloat16);
        auto ref_qsa = qsa_out_gate_lanes(ol, qp, hq);
        {
            ScopedEnvVar env("VESPERFORGE_QSA_OUT_GATE", "0");
            const uint64_t b = qsa_out_gate_lanes_calls.load(std::memory_order_relaxed);
            auto got = qsa_out_gate_lanes(ol, qp, hq);
            CHECK(qsa_out_gate_lanes_calls.load(std::memory_order_relaxed) == b,
                  "VESPERFORGE_QSA_OUT_GATE=0 still incremented fused counter");
            CHECK(exact_bf16_equal(got, ref_qsa), "VESPERFORGE_QSA_OUT_GATE=0 fallback mismatch");
        }
        {
            const uint64_t b = qsa_out_gate_lanes_calls.load(std::memory_order_relaxed);
            array got = mx::zeros({0}, mx::bfloat16);
            array ref_cpu = mx::zeros({0}, mx::bfloat16);
            {
                ScopedDefaultDevice cpu(mx::Device::cpu);
                got = qsa_out_gate_lanes(ol, qp, hq);
                auto q0 = mx::slice(mx::reshape(mx::slice(qp, {0, 0}, {4, hq * 2 * full_head_dim}),
                                                {4, hq, 2 * full_head_dim}),
                                    {0, 0, full_head_dim}, {4, hq, 2 * full_head_dim});
                auto q1 = mx::slice(mx::reshape(mx::slice(qp, {4, 0}, {10, hq * 2 * full_head_dim}),
                                                {6, hq, 2 * full_head_dim}),
                                    {0, 0, full_head_dim}, {6, hq, 2 * full_head_dim});
                ref_cpu = mx::concatenate({qsa_out_gate_stock(ol[0], q0, 4, hq),
                                           qsa_out_gate_stock(ol[1], q1, 6, hq)}, 0);
                mx::eval(got, ref_cpu);
            }
            CHECK(qsa_out_gate_lanes_calls.load(std::memory_order_relaxed) == b,
                  "QSA CPU fallback incremented fused counter");
            CHECK(exact_bf16_equal(got, ref_cpu), "QSA CPU fallback mismatch");
        }

        std::vector<array> yl{
            mx::astype(mx::random::normal({1, 4, hv, 128}, mx::float32, 0.f, 1.f, mx::random::key(8711u)), mx::bfloat16),
            mx::astype(mx::random::normal({1, 6, hv, 128}, mx::float32, 0.f, 1.f, mx::random::key(8712u)), mx::bfloat16),
        };
        auto za = mx::astype(mx::random::normal({10, hv * 128}, mx::float32, 0.f, 2.f, mx::random::key(8713u)), mx::bfloat16);
        auto nw = mx::astype(mx::random::normal({128}, mx::float32, 0.f, 1.f, mx::random::key(8714u)), mx::bfloat16);
        auto ref_gdn = vf::gdn_out_norm::run_lanes(yl, za, nw, eps, false);
        {
            ScopedEnvVar env("VESPERFORGE_GDN_OUT_NORM_LANES", "0");
            const uint64_t b = vf::gdn_out_norm::lanes_calls.load(std::memory_order_relaxed);
            auto got = vf::gdn_out_norm::run_lanes(yl, za, nw, eps, false);
            CHECK(vf::gdn_out_norm::lanes_calls.load(std::memory_order_relaxed) == b,
                  "VESPERFORGE_GDN_OUT_NORM_LANES=0 still incremented fused counter");
            CHECK(exact_bf16_equal(got, ref_gdn), "VESPERFORGE_GDN_OUT_NORM_LANES=0 fallback mismatch");
        }
        {
            const uint64_t b = vf::gdn_out_norm::lanes_calls.load(std::memory_order_relaxed);
            array got = mx::zeros({0}, mx::bfloat16);
            {
                ScopedDefaultDevice cpu(mx::Device::cpu);
                got = vf::gdn_out_norm::run_lanes(yl, za, nw, eps, false);
                mx::eval(got);
            }
            CHECK(vf::gdn_out_norm::lanes_calls.load(std::memory_order_relaxed) == b,
                  "GDN CPU fallback incremented fused counter");
            CHECK(exact_bf16_equal(got, ref_gdn), "GDN CPU fallback mismatch");
        }
    }

    // 6. Real SDPA BLHD zero-copy regression & peak memory gate: peak_on + 28 MiB <= peak_off
    {
        auto measure_peak_bytes = [](auto&& fn) -> size_t {
            mx::synchronize();
            mx::clear_cache();
            mx::reset_peak_memory();
            const size_t base = mx::get_active_memory();
            {
                auto r = fn();
                mx::eval(r);
                mx::synchronize();
            }
            const size_t peak = mx::get_peak_memory();
            mx::clear_cache();
            return peak > base ? (peak - base) : 0u;
        };
        constexpr size_t kMinSaving = 28u * 1024u * 1024u;
        for (int hq : {16, 24}) {
            std::vector<array> ol;
            ol.reserve(4);
            for (int i = 0; i < 4; ++i) {
                auto q_sdpa = mx::astype(
                    mx::random::normal({1, hq, 1024, full_head_dim}, mx::float32, 0.f, 0.5f,
                                       mx::random::key(8801u + i * 3 + hq)),
                    mx::bfloat16);
                auto k_sdpa = mx::astype(
                    mx::random::normal({1, kv_heads, 1024, full_head_dim}, mx::float32, 0.f, 0.5f,
                                       mx::random::key(8802u + i * 3 + hq)),
                    mx::bfloat16);
                auto v_sdpa = mx::astype(
                    mx::random::normal({1, kv_heads, 1024, full_head_dim}, mx::float32, 0.f, 0.5f,
                                       mx::random::key(8803u + i * 3 + hq)),
                    mx::bfloat16);
                mx::eval(q_sdpa, k_sdpa, v_sdpa);
                auto sdpa_out = mx::fast::scaled_dot_product_attention(
                    q_sdpa, k_sdpa, v_sdpa, 1.0f / 16.0f, -1, "causal");
                auto blhd = mx::transpose(mx::squeeze(sdpa_out, 0), {1, 0, 2});
                CHECK(is_qsa_blhd_row_contiguous(blhd),
                      "Lazy real SDPA transpose(squeeze(sdpa,0),{1,0,2}) must be BLHD row-contiguous");
                ol.push_back(std::move(blhd));
            }
            auto qp = mx::astype(
                mx::random::normal({4096, hq * 2 * full_head_dim}, mx::float32, 0.f, 2.f,
                                   mx::random::key(8850u + hq)),
                mx::bfloat16);
            // Verify lazy SDPA -> qsa_out_gate_lanes 0-ULP parity before materializing ol
            {
                auto got_lazy = qsa_out_gate_lanes(ol, qp, hq);
                ScopedEnvVar env("VESPERFORGE_QSA_OUT_GATE", "0");
                auto ref_lazy = qsa_out_gate_lanes(ol, qp, hq);
                CHECK(exact_bf16_equal(got_lazy, ref_lazy),
                      "Real lazy SDPA BLHD qsa_out_gate_lanes 0-ULP mismatch Hq=%d", hq);
            }
            mx::eval(ol);
            mx::eval(qp);
            for (const auto& lane_arr : ol) {
                CHECK(lane_arr.flags().row_contiguous,
                      "Materialized real SDPA BLHD view must be physically row_contiguous");
            }
            const size_t peak_on = measure_peak_bytes([&] {
                return qsa_out_gate_lanes(ol, qp, hq);
            });
            size_t peak_off = 0;
            {
                ScopedEnvVar env("VESPERFORGE_QSA_OUT_GATE", "0");
                peak_off = measure_peak_bytes([&] {
                    return qsa_out_gate_lanes(ol, qp, hq);
                });
            }
            CHECK(peak_on + kMinSaving <= peak_off,
                  "QSA Hq=%d real SDPA peak gate failed: on=%.2f MiB off=%.2f MiB",
                  hq, peak_on / 1048576.0, peak_off / 1048576.0);
        }

        // Small-L sdpa_vector (2 <= L <= 8 outputs BHLD physically) and medium-L (L=17) regression:
        // ensure lazy is_qsa_blhd_row_contiguous rejects 2 <= L <= 8 and all cases remain exact 0-ULP.
        auto check_lazy_sdpa_case = [&](int hq, int L, int past, uint64_t seed) {
            const int kv_len = past + L;
            auto make_lane = [&](uint64_t s) {
                auto q_sdpa = mx::astype(
                    mx::random::normal({1, hq, L, full_head_dim}, mx::float32, 0.f, 0.5f,
                                       mx::random::key(s)),
                    mx::bfloat16);
                auto k_sdpa = mx::astype(
                    mx::random::normal({1, kv_heads, kv_len, full_head_dim}, mx::float32, 0.f, 0.5f,
                                       mx::random::key(s + 1)),
                    mx::bfloat16);
                auto v_sdpa = mx::astype(
                    mx::random::normal({1, kv_heads, kv_len, full_head_dim}, mx::float32, 0.f, 0.5f,
                                       mx::random::key(s + 2)),
                    mx::bfloat16);
                mx::eval(q_sdpa, k_sdpa, v_sdpa);
                auto sdpa_out = mx::fast::scaled_dot_product_attention(
                    q_sdpa, k_sdpa, v_sdpa, 1.0f / 16.0f, -1, L == 1 ? "" : "causal");
                return mx::transpose(mx::squeeze(sdpa_out, 0), {1, 0, 2});
            };
            auto l0 = make_lane(seed);
            auto l1 = make_lane(seed + 10);
            if (L >= 2 && L <= 8) {
                CHECK(!is_qsa_blhd_row_contiguous(l0),
                      "Lazy SDPA 2<=L<=8 (Hq=%d L=%d past=%d) must not bypass contiguous",
                      hq, L, past);
            }
            auto qp = mx::astype(
                mx::random::normal({2 * L, hq * 2 * full_head_dim}, mx::float32, 0.f, 2.f,
                                   mx::random::key(seed + 20)),
                mx::bfloat16);
            mx::eval(qp);
            std::vector<array> ol{l0, l1};
            auto got = qsa_out_gate_lanes(ol, qp, hq);
            array ref = mx::zeros({0}, mx::bfloat16);
            {
                ScopedEnvVar env("VESPERFORGE_QSA_OUT_GATE", "0");
                ref = qsa_out_gate_lanes(ol, qp, hq);
            }
            CHECK(exact_bf16_equal(got, ref),
                  "Lazy real SDPA 0-ULP mismatch Hq=%d L=%d past=%d", hq, L, past);
        };
        uint64_t sdpa_seed = 9500u;
        for (int past : {0, 1024}) {
            for (int L : {1, 2, 3, 4}) {
                check_lazy_sdpa_case(16, L, past, sdpa_seed);
                sdpa_seed += 30u;
            }
            for (int L : {1, 2}) {
                check_lazy_sdpa_case(24, L, past, sdpa_seed);
                sdpa_seed += 30u;
            }
        }
        for (int hq : {16, 24}) {
            for (int L : {5, 6, 7, 8, 17}) {
                check_lazy_sdpa_case(hq, L, 128, sdpa_seed);
                sdpa_seed += 30u;
            }
        }
        for (int hv : {32, 48}) {
            std::vector<array> yl;
            for (int i = 0; i < 4; ++i) {
                yl.push_back(mx::astype(
                    mx::random::normal({1, 1024, hv, 128}, mx::float32, 0.f, 1.f,
                                       mx::random::key(8901u + i + hv)),
                    mx::bfloat16));
            }
            auto za = mx::astype(
                mx::random::normal({4096, hv * 128}, mx::float32, 0.f, 2.f,
                                   mx::random::key(8910u + hv)),
                mx::bfloat16);
            auto nw = mx::astype(
                mx::random::normal({128}, mx::float32, 0.f, 1.f, mx::random::key(8920u + hv)),
                mx::bfloat16);
            mx::eval(yl);
            mx::eval(za, nw);
            const size_t peak_on = measure_peak_bytes([&] {
                return vf::gdn_out_norm::run_lanes(yl, za, nw, eps, false);
            });
            size_t peak_off = 0;
            {
                ScopedEnvVar env("VESPERFORGE_GDN_OUT_NORM_LANES", "0");
                peak_off = measure_peak_bytes([&] {
                    return vf::gdn_out_norm::run_lanes(yl, za, nw, eps, false);
                });
            }
            CHECK(peak_on + kMinSaving <= peak_off,
                  "GDN Hv=%d peak gate failed: on=%.2f MiB off=%.2f MiB",
                  hv, peak_on / 1048576.0, peak_off / 1048576.0);
        }
    }

    if (failures == fail_start) {
        std::printf("PASS flash_cohort_zero_concat\n");
    }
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
    test_attn_multi_qmv();
    test_flash_cohort_zero_concat();
    test_index_key_lanes();
    c1_bench();
    std::printf("selected pair rows: %llu\n", (unsigned long long)vf::qsa_singleton::pair_rows);
    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("All checks passed\n");
    return 0;
}
