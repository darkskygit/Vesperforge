// The decode PLE gate island (native/flash_compile_island.hpp) against the eager PLE
// layer, on synthetic tensors at the Qwen4-35B-A3B (H 2048) and Flash-Next 80B (H 2560)
// widths (GPU).
//
//   P1  one decode row through ple_detail::apply with the island on and off: the layer
//       output (the gated values) and the new convolution tail (the normed rows) are
//       bitwise equal, for BF16 and FP32 norm weights, random, large, tiny and zero rows
//   P2  a row sequence that carries the convolution tail from row to row stays equal
//   P3  the island traces once per signature: repeated rows, both widths and a weight
//       reload (new arrays with the same shapes) add no trace
//
// P1 prints the time of the first island row of each signature (trace and kernel build).
// With --bench the test times 1, 2 and 8 dependent decode rows of the PLE layer, eager
// against the island (interleaved, wall clock and process CPU per block).
//
// c++ -std=c++20 -O2 -Wall -Wextra -Werror -Inative -isystem "$MLX_ROOT/include" \
//   -isystem "$MLX_ROOT/include/metal_cpp" tests/native_flash_compile.cpp \
//   -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc \
//   -framework Foundation -framework Metal -o target/native_flash_compile
// target/native_flash_compile [--bench]

#include "ple.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <string_view>
#include <vector>

namespace {
namespace mx = mlx::core;
namespace island = vf::flash_compile_island;
namespace ple_detail = vf::ple_detail;
using vf::Array;
using vf::PleCache;
using vf::Weights;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL: %s\n", what.c_str());
    }
}

uint64_t mismatches(const Array& actual, const Array& expected) {
    if (actual.shape() != expected.shape() || actual.dtype() != expected.dtype()) {
        return ~uint64_t{0};
    }
    auto a = mx::contiguous(actual);
    auto b = mx::contiguous(expected);
    mx::eval(a, b);
    const auto item = a.itemsize();
    const auto* ap = a.data<uint8_t>();
    const auto* bp = b.data<uint8_t>();
    uint64_t count = 0;
    for (size_t offset = 0; offset < a.nbytes(); offset += item) {
        count += std::memcmp(ap + offset, bp + offset, item) != 0;
    }
    return count;
}

Array normal(const mx::Shape& shape, uint64_t seed, float scale, mx::Dtype dtype) {
    auto x = mx::astype(mx::random::normal(shape, mx::float32, 0.0f, scale, mx::random::key(seed)), dtype);
    mx::eval(x);
    return x;
}

constexpr const char* prefix = "layer.ple.";

void load_weights(Weights& w, int width, mx::Dtype norm_dtype, uint64_t seed) {
    for (const auto* leaf : {"norm_key.weight", "norm_query.weight", "norm_conv.weight"}) {
        w.tensors.insert_or_assign(std::string(prefix) + leaf, normal({width}, seed++, 0.2f, norm_dtype));
    }
    w.tensors.insert_or_assign(std::string(prefix) + "conv1d.weight", normal({width, 4, 1}, seed, 0.3f, mx::bfloat16));
}

struct Row {
    Array hidden;
    Array key;
    Array values;
};

// kind 0: unit scale, 1: large (|x| ~ 3e3), 2: tiny (|x| ~ 1e-3), 3: zero values and key
Row make_row(int width, int kind, uint64_t seed) {
    const float scale = kind == 1 ? 3e3f : kind == 2 ? 1e-3f : 1.0f;
    Row r{normal({1, width}, seed, scale, mx::bfloat16), normal({1, width}, seed + 1, scale, mx::bfloat16),
          normal({1, width / 4}, seed + 2, scale, mx::bfloat16)};
    if (kind == 3) {
        r.key = mx::zeros({1, width}, mx::bfloat16);
        r.values = mx::zeros({1, width / 4}, mx::bfloat16);
    }
    return r;
}

struct ScopedEnv {
    std::string name;
    bool had_value = false;
    std::string previous;

    ScopedEnv(const char* env_name, const char* value) : name(env_name) {
        if (const char* cur = std::getenv(env_name)) {
            had_value = true;
            previous = cur;
        }
        setenv(env_name, value, 1);
    }

    ~ScopedEnv() {
        if (had_value) {
            setenv(name.c_str(), previous.c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }

    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;
};

struct Step {
    Array out;
    Array tail;
};

Step apply(const Weights& w, const Row& row, PleCache& cache, bool use_island) {
    const ScopedEnv disable_prefill_fuse("VESPERFORGE_PLE_PREFILL_FUSE", "0");
    const ScopedEnv island_env("VESPERFORGE_FLASH_COMPILE_ISLAND", use_island ? "1" : "0");
    auto out = ple_detail::apply(w, prefix, row.hidden, row.key, row.values, cache, {7, 9});
    mx::eval(out, *cache.conv_tail);
    return {out, *cache.conv_tail};
}

PleCache fresh_cache(int width, uint64_t seed) {
    PleCache cache;
    cache.conv_tail = normal({ple_detail::conv_history, width}, seed, 1.0f, mx::bfloat16);
    return cache;
}

void run_parity() {
    for (const int width : {8192, 10240}) {
        for (const auto norm_dtype : {mx::bfloat16, mx::float32}) {
            Weights w;
            load_weights(w, width, norm_dtype, 100 + width);
            uint64_t out_diff = 0, tail_diff = 0;
            int cases = 0;
            for (int kind = 0; kind < 4; ++kind) {
                for (uint64_t seed = 0; seed < 8; ++seed) {
                    const auto row = make_row(width, kind, 1000 * kind + 10 * seed + width);
                    auto stock_cache = fresh_cache(width, seed + 77);
                    auto island_cache = fresh_cache(width, seed + 77);
                    const auto calls = island::counts.calls.load();
                    const auto stock = apply(w, row, stock_cache, false);
                    check(island::counts.calls.load() == calls, "the eager control entered the island");
                    const auto traces = island::counts.traces.load();
                    const auto t0 = std::chrono::steady_clock::now();
                    const auto fused = apply(w, row, island_cache, true);
                    if (island::counts.traces.load() != traces) {
                        std::printf("   P1 width %d, %s norm weights: first island row (trace and kernel build) %.3f ms\n",
                                    width, norm_dtype == mx::bfloat16 ? "BF16" : "FP32",
                                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                    }
                    check(island::counts.calls.load() == calls + 1, "the island did not run");
                    out_diff += mismatches(fused.out, stock.out);
                    tail_diff += mismatches(fused.tail, stock.tail);
                    ++cases;
                }
            }
            std::printf("   P1 width %d, %s norm weights: %d rows, output %llu, tail %llu mismatched elements\n",
                        width, norm_dtype == mx::bfloat16 ? "BF16" : "FP32", cases,
                        static_cast<unsigned long long>(out_diff), static_cast<unsigned long long>(tail_diff));
            check(out_diff == 0 && tail_diff == 0, "P1 island differs from the eager PLE gate at width " +
                  std::to_string(width));
        }
    }
}

void run_sequence() {
    constexpr int width = 8192;
    Weights w;
    load_weights(w, width, mx::bfloat16, 9000);
    auto stock_cache = fresh_cache(width, 9100);
    auto island_cache = fresh_cache(width, 9100);
    uint64_t diff = 0;
    for (int step = 0; step < 16; ++step) {
        const auto row = make_row(width, step % 3, 9200 + 10 * step);
        const auto stock = apply(w, row, stock_cache, false);
        const auto fused = apply(w, row, island_cache, true);
        diff += mismatches(fused.out, stock.out) + mismatches(fused.tail, stock.tail);
    }
    std::printf("   P2 16 carried rows: %llu mismatched elements\n", static_cast<unsigned long long>(diff));
    check(diff == 0, "P2 carried rows differ");
}

void run_traces() {
    // P1 traced each (width, norm dtype) signature once on this stream.
    const auto traces = island::counts.traces.load();
    check(traces == 4, "P3 expected 4 traces after P1 and P2, got " + std::to_string(traces));
    for (const int width : {8192, 10240}) {
        Weights w;
        load_weights(w, width, mx::bfloat16, 7000 + width);  // a reload: new arrays, same signature
        auto cache = fresh_cache(width, 7100);
        for (int step = 0; step < 32; ++step) {
            apply(w, make_row(width, 0, 7200 + step), cache, true);
        }
    }
    std::printf("   P3 traces %llu after %llu island rows\n",
                static_cast<unsigned long long>(island::counts.traces.load()),
                static_cast<unsigned long long>(island::counts.calls.load()));
    check(island::counts.traces.load() == traces, "P3 a reload or repeated row traced again");
}

double cpu_ms() {
    return 1000.0 * static_cast<double>(std::clock()) / CLOCKS_PER_SEC;
}

// Each timed block chains `rows` dependent decode rows (as one PLE layer of `rows`
// verification rows does) and evaluates once.
void run_bench() {
    using Clock = std::chrono::steady_clock;
    const ScopedEnv disable_prefill_fuse("VESPERFORGE_PLE_PREFILL_FUSE", "0");
    for (const int width : {8192, 10240}) {
        Weights w;
        load_weights(w, width, mx::bfloat16, 5000 + width);
        const auto row = make_row(width, 0, 5100);
        for (const int rows : {1, 2, 8}) {
            double wall[2] = {0, 0}, cpu[2] = {0, 0};
            constexpr int reps = 400;
            for (int rep = 0; rep < reps + 20; ++rep) {
                for (int arm = 0; arm < 2; ++arm) {
                    const int use = (rep + arm) % 2;
                    const ScopedEnv island_env("VESPERFORGE_FLASH_COMPILE_ISLAND", use ? "1" : "0");
                    auto cache = fresh_cache(width, 5300);
                    auto x = row.hidden;
                    const auto t0 = Clock::now();
                    const double c0 = cpu_ms();
                    for (int r = 0; r < rows; ++r) {
                        x = ple_detail::apply(w, prefix, x, row.key, row.values, cache, {7, 9});
                    }
                    mx::eval(x, *cache.conv_tail);
                    if (rep >= 20) {
                        wall[use] += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                        cpu[use] += cpu_ms() - c0;
                    }
                }
            }
            std::printf("   width %d, %d dependent rows: eager %.1f us (cpu %.1f), island %.1f us (cpu %.1f), "
                        "%.1f us saved per row\n", width, rows, 1000 * wall[0] / reps, 1000 * cpu[0] / reps,
                        1000 * wall[1] / reps, 1000 * cpu[1] / reps, 1000 * (wall[0] - wall[1]) / reps / rows);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const bool bench = argc > 1 && std::string_view(argv[1]) == "--bench";
    try {
        mx::set_default_device(mx::Device::gpu);
        std::printf("PLE gate compile island\n");
        run_parity();
        run_sequence();
        run_traces();
        if (bench) {
            run_bench();
        }
    } catch (const std::exception& e) {
        std::printf("FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("%s: %d failure(s)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
