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
            CHECK(nax_delta == 6,
                  "expected 6 NAX calls (qkv,z,q,k,v,idx), got %llu",
                  (unsigned long long)nax_delta);
            CHECK(mq_delta == 1,
                  "expected 1 multi_qmv call ({a,b}) under NAX, got %llu",
                  (unsigned long long)mq_delta);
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
    c1_bench();
    std::printf("selected pair rows: %llu\n", (unsigned long long)vf::qsa_singleton::pair_rows);
    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("All checks passed\n");
    return 0;
}
