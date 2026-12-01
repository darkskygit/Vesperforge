#include "qsa_indexed_decode.hpp"

#include <chrono>
#include <cstdio>
#include <string_view>
#include <vector>

namespace {
namespace mx = mlx::core;
using mx::array;
using vf::qsa_indexed_decode::attention;
using vf::qsa_indexed_decode::calls;
using vf::qsa_indexed_decode::supports;

array query() {
    return mx::random::normal({1, 24, 256}, mx::bfloat16);
}

array bank(int length, bool padded) {
    auto input = mx::random::normal({2, length + (padded ? 31 : 0), 256}, mx::bfloat16);
    return mx::slice(input, {0, 0, 0}, {2, length, 256});
}

array selected(int context, int tail) {
    std::vector<int32_t> ids;
    const int full = context - tail;
    for (int block = 0; block < 512; ++block) {
        const int row = 4 * (block * (full / 4) / 512);
        for (int column = 0; column < 4; ++column) {
            ids.push_back(row + column);
        }
    }
    for (int row = full; row < context; ++row) {
        ids.push_back(row);
    }
    return array(ids.data(), {1, static_cast<int>(ids.size())}, mx::int32);
}

array control(const array& q, const array& k, const array& v, const array& ids) {
    const auto gather = [&](const array& x) {
        return mx::transpose(mx::take(x, ids, 1), {1, 0, 2, 3});
    };
    return mx::squeeze(mx::fast::scaled_dot_product_attention(
        mx::expand_dims(q, 2), gather(k), gather(v), 1.0f / 16.0f), 2);
}

template <class Fn>
double mean_us(Fn fn) {
    using clock = std::chrono::steady_clock;
    constexpr int repeats = 48;
    const auto start = clock::now();
    for (int i = 0; i < repeats; ++i) {
        mx::eval(fn());
    }
    return std::chrono::duration<double, std::micro>(clock::now() - start).count() / repeats;
}

int cpu_check() {
    mx::set_default_device(mx::Device::cpu);
    const auto q = mx::zeros({1, 24, 256}, mx::bfloat16);
    const auto k = mx::zeros({2, 7544, 256}, mx::bfloat16);
    const auto ids = selected(7544, 0);
    const bool passed = supports(q, k, k, ids) && !attention(q, k, k, ids) &&
        !supports(mx::zeros({2, 24, 256}, mx::bfloat16), k, k, ids) &&
        !supports(q, k, k, mx::astype(ids, mx::uint32)) &&
        !supports(q, k, k, mx::zeros({1, 2047}, mx::int32)) && calls == 0;
    std::printf("{\"mode\":\"cpu\",\"passed\":%s}\n", passed ? "true" : "false");
    return passed ? 0 : 1;
}

int gpu_check() {
    mx::set_default_device(mx::Device::gpu);
    mx::random::seed(42);
    if (!vf::qsa_indexed_decode::matches_stock_plan()) {
        std::printf("{\"mode\":\"gpu\",\"matched_stock_plan\":false}\n");
        return 2;
    }
    int total_different = 0;
    int cases = 0;
    for (int full : {7544, 16096}) {
        for (bool padded : {false, true}) {
            for (int tail = 0; tail < 4; ++tail) {
                const int context = full + tail;
                const auto q = query();
                const auto k = bank(context, padded);
                const auto v = bank(context, padded);
                const auto ids = selected(context, tail);
                mx::eval(q, k, v, ids);

                const auto a = [&] { return control(q, k, v, ids); };
                const auto b = [&] { return attention(q, k, v, ids).value(); };
                const auto expected = a();
                const auto actual = b();
                const auto diff = mx::not_equal(mx::view(expected, mx::uint16), mx::view(actual, mx::uint16));
                const int different = mx::sum(mx::astype(diff, mx::int32)).item<int>();
                const auto max_abs = mx::max(mx::abs(mx::astype(expected, mx::float32) -
                                                      mx::astype(actual, mx::float32))).item<float>();
                const auto old_first = mean_us(a);
                const auto new_first = mean_us(b);
                const auto new_second = mean_us(b);
                const auto old_second = mean_us(a);
                std::printf("{\"keys\":%d,\"tail\":%d,\"padded\":%s,\"dtype\":\"bf16\","
                            "\"different\":%d,\"max_abs\":%.9g,\"launches\":%llu,"
                            "\"stock_us\":[%.6f,%.6f],\"indexed_us\":[%.6f,%.6f]}\n",
                            context, tail, padded ? "true" : "false",
                            different, max_abs, static_cast<unsigned long long>(calls),
                            old_first, old_second, new_first, new_second);
                std::fflush(stdout);
                total_different += different;
                ++cases;
            }
        }
    }
    const bool passed = total_different == 0 && calls == static_cast<uint64_t>(cases) * 97;
    std::printf("{\"mode\":\"gpu\",\"cases\":%d,\"different\":%d,\"passed\":%s}\n",
                cases, total_different, passed ? "true" : "false");
    // All aggregate results are on disk before the lease worker applies gates.
    return passed ? 0 : 1;
}
}

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--cpu") {
            return cpu_check();
        }
        if (argc == 2 && std::string_view(argv[1]) == "--gpu") {
            return gpu_check();
        }
        return 2;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
