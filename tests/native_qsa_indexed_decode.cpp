#include "flash_batch_qsa.hpp"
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
namespace indexed = vf::qsa_indexed_decode;
namespace batch = vf::flash_batch_qsa;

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
    const auto transposed = mx::transpose(mx::zeros({2, 256, 7544}, mx::bfloat16), {0, 2, 1});
    mx::eval(transposed);
    const bool passed = transposed.strides(2) != 1 && !supports(q, transposed, k, ids) &&
        supports(q, k, k, ids) && !attention(q, k, k, ids) &&
        !supports(mx::zeros({2, 24, 256}, mx::bfloat16), k, k, ids) &&
        !supports(q, k, k, mx::astype(ids, mx::uint32)) &&
        !supports(q, k, k, mx::zeros({1, 2047}, mx::int32)) && calls == 0;
    std::printf("{\"mode\":\"cpu\",\"passed\":%s}\n", passed ? "true" : "false");
    return passed ? 0 : 1;
}

bool batch_check(int heads) {
    if (!indexed::launches(heads) || !batch::launches(heads)) {
        return false;
    }
    int cases = 0;
    for (const auto& [width, rows_per_lane] : {std::pair{1, 4}, {1, 6}, {1, 8}, {2, 1}, {3, 2}, {4, 2}}) {
        std::vector<array> q, k, v, ids, padded;
        constexpr int context = 4096;
        for (int lane = 0; lane < width; ++lane) {
            k.push_back(bank(context + 3, true));
            v.push_back(bank(context + 3, true));
            for (int r = 0; r < rows_per_lane; ++r) {
                const int tail = (lane * rows_per_lane + r) % 4;
                q.push_back(mx::random::normal({1, heads, 256}, mx::bfloat16));
                ids.push_back(selected(context + tail, tail));
                padded.push_back(mx::pad(ids.back(), {{0, 0}, {0, 3 - tail}}, array(0)));
            }
        }
        auto packed = mx::concatenate(padded, 0);
        const auto transposed = mx::contiguous(mx::transpose(packed));
        const auto lazy_view = mx::transpose(transposed);
        const auto evaluated_view = mx::transpose(transposed);
        mx::eval(evaluated_view);
        if (evaluated_view.flags().row_contiguous || evaluated_view.strides(1) == 1) {
            return false;
        }
        for (const array* tokens : std::array<const array*, 4>{nullptr, &packed, &lazy_view, &evaluated_view}) {
            const auto actual = batch::attention(q, k, v, ids, rows_per_lane, tokens);
            if (!actual) {
                return false;
            }
            for (size_t r = 0; r < q.size(); ++r) {
                const size_t lane = r / rows_per_lane;
                const auto expected = indexed::stock_attention(q[r], k[lane], v[lane], ids[r]);
                const auto solo = indexed::attention(q[r], k[lane], v[lane], ids[r]);
                if (!solo || !indexed::same_bits(*solo, expected) ||
                    !indexed::same_bits((*actual)[r], expected)) {
                    return false;
                }
            }
            ++cases;
        }
    }
    std::printf("{\"heads\":%d,\"singleton_launches\":true,\"batch_launches\":true,"
                "\"batch_cases\":%d,\"batch_calls\":[%llu,%llu,%llu,%llu],\"different\":0}\n",
                heads, cases, static_cast<unsigned long long>(batch::attention_calls[1]),
                static_cast<unsigned long long>(batch::attention_calls[2]),
                static_cast<unsigned long long>(batch::attention_calls[3]),
                static_cast<unsigned long long>(batch::attention_calls[4]));
    return true;
}

int gpu_check() {
    mx::set_default_device(mx::Device::gpu);
    mx::set_cache_limit(0);
    mx::random::seed(42);
    namespace keys = vf::qsa_block_keys;
    static_assert(keys::default_prefill_slc_band_rows(20, 0) == 256);
    static_assert(keys::default_prefill_slc_band_rows(21, 0) == 512);
    static_assert(keys::default_prefill_slc_band_rows(0, 0) == 512);
    static_assert(keys::default_prefill_slc_band_rows(80, uint64_t{192} << 30) == 1024);
    const int cores = vf::glm_kda_prefill::gpu_core_count();
    const int band = keys::effective_prefill_slc_band_rows();
    std::printf("{\"gpu_cores\":%d,\"slc_band_rows\":%d}\n", cores, band);
    if (cores > 0 && cores <= 20 && !std::getenv("VESPERFORGE_QSA_SLC_BAND_ROWS") && band != 256) {
        return 1;
    }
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

                const auto a = [&] { return indexed::stock_attention(q, k, v, ids); };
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
    const bool passed = total_different == 0 && calls == static_cast<uint64_t>(cases) * 97 &&
                        batch_check(16) && batch_check(24);
    std::printf("{\"mode\":\"gpu\",\"cases\":%d,\"different\":%d,\"singleton_calls\":%llu,\"passed\":%s}\n",
                cases, total_different, static_cast<unsigned long long>(calls), passed ? "true" : "false");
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
