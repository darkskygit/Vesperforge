// DeepSeek-V4.1 row-exact multi-row affine GEMV parity tests and cold-DRAM microbenchmark.
//
// Standalone build and run command (macOS Apple silicon, MLX_ROOT set):
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native \
//     -isystem "$MLX_ROOT/include" -isystem "$MLX_ROOT/include/metal_cpp" \
//     tests/native_dsv41_affine_gemv.cpp \
//     -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -framework Metal -framework Foundation \
//     -o /tmp/native_dsv41_affine_gemv
//   /tmp/native_dsv41_affine_gemv
//   /tmp/native_dsv41_affine_gemv --bench

#include "deepseek41_linear.hpp"
#include "dsv41_affine_gemv.hpp"
#include "precision.hpp"
#include "row_exact_qmv.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

namespace mx = mlx::core;
using mx::array;
using vf::Quant;
using vf::Weights;

int failures = 0;

#define CHECK(cond, ...)                                       \
    do {                                                       \
        if (!(cond)) {                                         \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                 \
            std::fprintf(stderr, "\n");                        \
            ++failures;                                        \
        }                                                      \
    } while (0)

// Wide dynamic range per-lane inputs to stress FP32 reduction order and ULP exactness.
array make_values(int rows, int cols, mx::Dtype dtype, int seed) {
    auto x = mx::reshape(mx::arange(rows * cols, mx::float32), {rows, cols});
    auto gain = mx::exp(mx::remainder(x + array(static_cast<float>(seed)), array(9.0f)) - 4.0f);
    return mx::contiguous(mx::astype(gain * mx::sin((x + array(static_cast<float>(seed))) * 0.1937f), dtype));
}

// 2-byte-aligned row-contiguous slice to verify packed_bfloat4 alignment safety.
array make_2b_offset_slice(int rows, int cols, int seed) {
    auto flat = make_values(1, rows * cols + 3, mx::bfloat16, seed);
    auto sliced = mx::slice(flat, {0, 1}, {1, 1 + rows * cols});
    return mx::reshape(sliced, {rows, cols});
}

bool bitwise_equal_bf16(const array& a, const array& b) {
    if (a.shape() != b.shape() || a.dtype() != mx::bfloat16 || b.dtype() != mx::bfloat16) {
        return false;
    }
    auto ac = a.flags().row_contiguous ? a : mx::contiguous(a);
    auto bc = b.flags().row_contiguous ? b : mx::contiguous(b);
    return mx::array_equal(mx::view(ac, mx::uint16), mx::view(bc, mx::uint16)).item<bool>();
}

array stock_m1_reference(const array& x, const array& w, const array& scales,
                         const array& biases, int group_size, int bits) {
    auto lanes = mx::quantized_matmul(mx::expand_dims(x, 1), mx::expand_dims(w, 0),
                                      mx::expand_dims(scales, 0), mx::expand_dims(biases, 0),
                                      true, group_size, bits);
    return mx::squeeze(lanes, 1);
}

void test_grouped_affine_parity_and_guards() {
    namespace affine = vf::dsv41::affine_gemv;
    constexpr int groups = 2;
    constexpr int rank = 16;
    constexpr int k = 512;
    constexpr int gs = 64;
    constexpr int bits = 8;
    constexpr int lanes = 4;
    constexpr const char* flag = "VESPERFORGE_DSV41_WOA_GROUPED_AFFINE";
    auto q = mx::quantize(make_values(groups * rank, k, mx::bfloat16, 165), gs, bits);
    auto flat = mx::reshape(make_values(1, lanes * groups * k + 2, mx::bfloat16, 406), {-1});
    auto slice = mx::slice(flat, {2}, {lanes * groups * k + 2});
    auto x = mx::reshape(slice, {lanes, groups, k});
    mx::eval(x, q[0], q[1], q[2]);
    CHECK(x.flags().row_contiguous && x.offset() == 4u, "expected 4-byte offset");

    const auto project = [&](const array& input, bool grouped = false) {
        return affine::project_grouped_wgn(input, q[0], q[1], q[2], {gs, bits},
                                           groups, rank, grouped);
    };
    const auto stock = [&](const array& grouped_input) {
        auto y = mx::quantized_matmul(mx::expand_dims(grouped_input, 2),
            mx::reshape(q[0], {groups, 1, rank, k / 4}),
            mx::reshape(q[1], {groups, 1, rank, k / gs}),
            mx::reshape(q[2], {groups, 1, rank, k / gs}), true, gs, bits);
        return mx::reshape(mx::transpose(mx::squeeze(y, 2), {1, 0, 2}), {grouped_input.shape(1), groups * rank});
    };
    const auto before = affine::grouped_calls;
    auto grouped = mx::contiguous(mx::transpose(x, {1, 0, 2}));
    auto want = stock(grouped);
    auto got = project(x);
    CHECK(got && affine::grouped_calls == before + 1, "offset slice must dispatch exactly once");
    CHECK(got && bitwise_equal_bf16(*got, want), "offset grouped output must match stock at 0 ULP");
    setenv(flag, "0", 1);
    CHECK(!project(x) && affine::grouped_calls == before + 1, "ENV=0 must bypass grouped kernel");
    unsetenv(flag);

    constexpr uint16_t special[] = {0x7fc0, 0x7f80, 0xff80, 0x0001, 0x8000, 0x0000};
    for (bool group_major : {false, true}) {
        const auto clean = group_major ? grouped : x;
        mx::eval(clean);
        std::vector<uint16_t> data(clean.size());
        std::memcpy(data.data(), clean.data<void>(), clean.nbytes());
        for (uint16_t pattern : special) {
            data[k + 11] = pattern;
            auto poisoned = mx::view(array(data.data(), clean.shape(), mx::uint16), mx::bfloat16);
            auto poison_grouped = group_major ? poisoned : mx::transpose(poisoned, {1, 0, 2});
            auto result = project(poisoned, group_major);
            CHECK(result && bitwise_equal_bf16(*result, stock(poison_grouped)),
                  "grouped special-value parity pattern=0x%04x grouped=%d",
                  static_cast<unsigned>(pattern), group_major);
        }
    }
    for (int width : {6, 15}) {
        auto group_major = mx::reshape(make_values(groups * width, k, mx::bfloat16, width),
                                      {groups, width, k});
        auto result = project(group_major, true);
        CHECK(result && bitwise_equal_bf16(*result, stock(group_major)),
              "grouped tiled width %d must match stock at 0 ULP", width);
    }
    const auto before_fallbacks = affine::grouped_calls;
    for (int width : {0, 1, 5, 7, 65}) {
        CHECK(!project(mx::zeros({width, groups, k}, mx::bfloat16)),
              "width %d must fall back", width);
    }
    CHECK(!affine::project_grouped_wgn(x, q[0], q[1], q[2], {gs, 7}, groups, rank),
          "unsupported bit width must fall back");
    for (int slot = 0; slot < 4; ++slot) {
        for (int size : {0, 7}) {
            std::vector<array> slots{x, q[0], q[1], q[2]};
            slots[slot] = mx::zeros(slot == 0 ? mx::Shape{1, 1, size} : mx::Shape{1, size},
                                    slots[slot].dtype());
            CHECK(!affine::project_grouped_wgn(slots[0], slots[1], slots[2], slots[3],
                                             {gs, bits}, groups, rank),
                  "slot %d with fewer than 8 elements must bypass", slot);
        }
    }
    const auto device = mx::default_device();
    mx::set_default_device(mx::Device::cpu);
    CHECK(!project(x), "CPU must bypass grouped Metal");
    mx::set_default_device(device);
    CHECK(affine::grouped_calls == before_fallbacks, "fallbacks must not count as dispatches");
}

void test_wide_grouped_dense_projections() {
    namespace affine = vf::dsv41::affine_gemv;
    struct Projection {
        int bits, group, n, k, first, last;
        uint32_t extra_widths = 0;
    };
    constexpr Projection cases[] = {
        {5, 32, 129280, 5120, 33, 64},
        {5, 64, 129280, 5120, 33, 64},
        {5, 128, 129280, 5120, 33, 64},
        {6, 32, 129280, 5120, 33, 64},
        {6, 64, 129280, 5120, 33, 64},
        {6, 128, 129280, 5120, 33, 64},
        {6, 32, 5120, 4096, 33, 64},
        {6, 64, 5120, 4096, 33, 64},
        {6, 128, 5120, 4096, 33, 64},
        {6, 32, 1536, 5120, 33, 64},
        {6, 64, 1536, 5120, 33, 64},
        {6, 128, 1536, 5120, 36, 64, 0x00000006u},
        {6, 32, 4096, 512, 36, 64, 0x00000005u},
        {6, 64, 4096, 512, 36, 64, 0x00000007u},
        {6, 128, 4096, 512, 36, 64, 0x00000007u},
    };
    const auto grouped_before = affine::grouped_calls;
    int hits = 0;
    for (const auto& spec : cases) {
        const auto [bits, gs, n, k, first, last, extra_widths] = spec;
        auto q = mx::quantize(make_values(16, k, mx::bfloat16, n + bits), gs, bits);
        for (auto& a : q) a = mx::tile(a, {n / 16, 1});
        if (n == 4096) {
            auto flat_weight = mx::concatenate({mx::zeros({1}, mx::uint32), mx::reshape(q[0], {-1})});
            q[0] = mx::reshape(mx::slice(flat_weight, {1}, {1 + n * k * bits / 32}), q[0].shape());
        }
        mx::eval(q);
        CHECK(n != 4096 || q[0].offset() == 4u, "expected 4-byte packed weight offset");
        const auto project = [&](const array& x) {
            return affine::project(x, q[0], q[1], q[2], {gs, bits});
        };
        const auto stock = [&](const array& x) {
            return stock_m1_reference(x, q[0], q[1], q[2], gs, bits);
        };
        for (int lanes = 32; lanes <= 65; ++lanes) {
            const int prefix = lanes % 2 + 1;
            auto flat = mx::reshape(make_values(1, lanes * k + prefix, mx::bfloat16, lanes), {-1});
            auto x = mx::reshape(mx::slice(flat, {prefix}, {prefix + lanes * k}), {lanes, k});
            mx::eval(x);
            CHECK(x.flags().row_contiguous && x.offset() == 2 * prefix,
                  "dense input must retain its %d-byte offset", 2 * prefix);
            const bool extra = lanes >= 33 && lanes <= 64 &&
                               (extra_widths & (uint32_t{1} << (lanes - 33)));
            const bool qualified = (lanes >= first && lanes <= last) || extra;
            const auto before = affine::calls;
            auto got = project(x);
            CHECK(got.has_value() == qualified && affine::calls == before + qualified,
                  "dense routing b=%d g=%d n=%d k=%d lanes=%d", bits, gs, n, k, lanes);
            if (got) {
                ++hits;
                auto ref = stock(x);
                CHECK(got->nbytes() == ref.nbytes() && bitwise_equal_bf16(*got, ref),
                      "dense parity b=%d g=%d n=%d k=%d lanes=%d", bits, gs, n, k, lanes);
            }
        }

        if (gs != 64 || (bits == 6 && n != 4096)) continue;
        constexpr int lanes = 40;
        auto x = mx::transpose(make_values(k, lanes, mx::bfloat16, 716));
        mx::eval(x);
        CHECK(!x.flags().row_contiguous, "expected a strided activation");
        auto got = project(x);
        CHECK(got && bitwise_equal_bf16(*got, stock(x)), "strided dense parity b=%d", bits);
        const auto clean = mx::contiguous(x);
        mx::eval(clean);
        const auto clean_output = stock(clean);
        std::vector<uint16_t> data(clean.size());
        std::memcpy(data.data(), clean.data<void>(), clean.nbytes());
        for (uint16_t pattern : {0x7fc0, 0x7f80, 0xff80, 0x8000}) {
            data[k + 11] = pattern;
            auto mixed = mx::view(array(data.data(), clean.shape(), mx::uint16), mx::bfloat16);
            auto result = project(mixed);
            CHECK(result && bitwise_equal_bf16(mx::slice(*result, {0, 0}, {1, n}),
                                                mx::slice(clean_output, {0, 0}, {1, n})) &&
                            bitwise_equal_bf16(mx::slice(*result, {2, 0}, {lanes, n}),
                                                mx::slice(clean_output, {2, 0}, {lanes, n})),
                  "dense row isolation b=%d pattern=0x%04x", bits, static_cast<unsigned>(pattern));
            if (result && pattern == 0x8000) {
                CHECK(bitwise_equal_bf16(*result, stock(mixed)), "negative-zero dense parity b=%d", bits);
            }
        }

        const auto before = affine::calls;
        setenv("VESPERFORGE_DSV41_AFFINE_GEMV", "0", 1);
        CHECK(!project(clean), "ENV=0 must bypass wide dense b=%d", bits);
        unsetenv("VESPERFORGE_DSV41_AFFINE_GEMV");
        mx::set_default_device(mx::Device::cpu);
        CHECK(!project(clean), "CPU must bypass wide dense b=%d", bits);
        mx::set_default_device(mx::Device::gpu);

        for (int slot = 0; slot < 4; ++slot) {
            std::vector<array> inputs{clean, q[0], q[1], q[2]};
            inputs[slot] = mx::zeros({1, 7}, inputs[slot].dtype());
            CHECK(!affine::project(inputs[0], inputs[1], inputs[2], inputs[3], {gs, bits}),
                  "dense b=%d slot %d with fewer than 8 elements must bypass", bits, slot);
        }
        CHECK(affine::calls == before, "dense fallback must not count as a launch");
    }

    const auto before = affine::calls;
    const auto rejects = [](int bits, int gs, int n, int k) {
        const auto x = mx::zeros({40, k}, mx::bfloat16);
        const auto w = mx::zeros({n, k * bits / 32}, mx::uint32);
        const auto s = mx::zeros({n, k / gs}, mx::bfloat16);
        return !affine::project(x, w, s, s, {gs, bits});
    };
    CHECK(rejects(2, 64, 129280, 5120) && rejects(3, 64, 129280, 5120),
          "unqualified low-bit head must fall back");
    CHECK(rejects(5, 64, 1536, 5120) && rejects(6, 64, 8192, 1536),
          "unqualified dense geometries must fall back");
    CHECK(rejects(5, 64, 129280, 5248) && rejects(6, 64, 4096, 640),
          "K outside the FAST block alignment must fall back");
    CHECK(rejects(6, 64, 4095, 512) && rejects(6, 16, 4096, 512),
          "unsupported output geometry and group size must fall back");
    CHECK(affine::calls == before && affine::grouped_calls == grouped_before,
          "only dense launches may increment the dense counter");
    CHECK(hits == 478, "expected 478 qualified dense widths, got %d", hits);
    std::printf("test_wide_grouped_dense_projections: %d qualified widths checked\n", hits);
}

void test_additional_wide_dense_projections() {
    namespace affine = vf::dsv41::affine_gemv;
    constexpr int bits = 6;
    constexpr int widths[] = {33, 36, 40, 48, 56, 64};
    constexpr const char* flag = "VESPERFORGE_DSV41_AFFINE_GEMV";
    struct Projection {
        int n, k, group;
        int rejected;
        uint32_t extra_widths;
        bool starts_at_36 = false;
    };
    constexpr Projection cases[] = {
        {5120, 8192, 32, 0, 0x7f7f7f76u},
        {5120, 8192, 64, 0, 0x7f7f6f76u},
        {5120, 8192, 128, 0, 0x7f7f7f76u},
        {32768, 1280, 32, 0, 0x7f7f7f76u},
        {32768, 1280, 64, 0, 0x7f7f7f76u},
        {32768, 1280, 128, 0, 0x5f7f5f52u},
        {5120, 2304, 32, 33, 0x6f577f76u},
        {5120, 2304, 64, 0, 0x7f7b6f66u},
        {5120, 2304, 128, 0, 0x7f7f7f76u},
        {2304, 5120, 32, 0, 0x7f5f5f76u},
        {2304, 5120, 64, 0, 0x7f7f3f56u},
        {2304, 5120, 128, 0, 0x7f7f3f76u},
        {1280, 5120, 32, 0, 0x7f377a72u},
        {1280, 5120, 64, 56, 0x71393876u},
        {1280, 5120, 128, 33, 0x3f5f7f76u},
        {512, 5120, 32, 33, 0x7e7f7f74u},
        {512, 5120, 64, 0, 0x7f7f5c32u},
        {512, 5120, 128, 33, 0x7c7f7766u},
        {1536, 5120, 128, 0, 0x00000006u, true},
        {4096, 512, 32, 0, 0x00000005u, true},
        {4096, 512, 64, 0, 0x00000007u, true},
        {4096, 512, 128, 0, 0x00000007u, true},
    };
    const auto grouped_before = affine::grouped_calls;
    int hits = 0;
    for (const auto& [n, k, gs, rejected, extra_widths, starts_at_36] : cases) {
        auto q = mx::quantize(make_values(16, k, mx::bfloat16, n + gs), gs, bits);
        for (auto& a : q) a = mx::tile(a, {n / 16, 1});
        auto flat_weight = mx::concatenate({mx::zeros({1}, mx::uint32), mx::reshape(q[0], {-1})});
        q[0] = mx::reshape(mx::slice(flat_weight, {1}, {1 + n * k * bits / 32}), q[0].shape());
        mx::eval(q);
        CHECK(q[0].offset() == 4u, "packed weight must retain its 4-byte offset");
        const auto project = [&](const array& x) {
            return affine::project(x, q[0], q[1], q[2], {gs, bits});
        };

        for (int lanes = 32; lanes <= 65; ++lanes) {
            const bool old_width = starts_at_36 ? lanes >= 36 && lanes <= 64 :
                lanes != rejected &&
                std::find(std::begin(widths), std::end(widths), lanes) != std::end(widths);
            const bool extra_width = lanes >= 33 && lanes <= 64 &&
                (extra_widths & (uint32_t{1} << (lanes - 33)));
            const bool qualified = old_width || extra_width;
            // The wide projection suite already exercises the established continuous range.
            if (starts_at_36 && old_width) continue;
            const auto before = affine::calls;
            if (!qualified) {
                CHECK(!project(mx::zeros({lanes, k}, mx::bfloat16)) && affine::calls == before,
                      "dense rejection g=%d n=%d k=%d lanes=%d", gs, n, k, lanes);
                continue;
            }

            if (extra_width) {
                const auto input = mx::zeros({lanes, k}, mx::bfloat16);
                setenv(flag, "0", 1);
                CHECK(!project(input), "ENV=0 must bypass dense g=%d n=%d k=%d lanes=%d",
                      gs, n, k, lanes);
                unsetenv(flag);
                mx::set_default_device(mx::Device::cpu);
                CHECK(!project(input), "CPU must bypass dense g=%d n=%d k=%d lanes=%d",
                      gs, n, k, lanes);
                mx::set_default_device(mx::Device::gpu);
                CHECK(affine::calls == before, "fallbacks must not count as dense launches");
            }

            auto flat = mx::reshape(make_values(1, lanes * k + 2, mx::bfloat16, lanes), {-1});
            for (int prefix : {1, 2}) {
                auto x = mx::reshape(mx::slice(flat, {prefix}, {lanes * k + prefix}), {lanes, k});
                mx::eval(x);
                CHECK(x.flags().row_contiguous && x.offset() == 2 * prefix,
                      "activation must retain its %d-byte offset", 2 * prefix);
                const auto calls = affine::calls;
                auto got = project(x);
                auto stock = stock_m1_reference(x, q[0], q[1], q[2], gs, bits);
                CHECK(got && affine::calls == calls + 1 && got->nbytes() == stock.nbytes() &&
                          bitwise_equal_bf16(*got, stock),
                      "dense parity g=%d n=%d k=%d lanes=%d offset=%d", gs, n, k, lanes, 2 * prefix);

                if (prefix != 1) continue;
                std::vector<uint16_t> data(x.size());
                std::memcpy(data.data(), x.data<void>(), x.nbytes());
                auto first = mx::slice(stock, {0, 0}, {1, n});
                auto rest = mx::slice(stock, {2, 0}, {lanes, n});
                for (uint16_t pattern : {0x7fc0, 0x7f80, 0xff80}) {
                    data[k + 11] = pattern;
                    auto poisoned = mx::view(array(data.data(), x.shape(), mx::uint16), mx::bfloat16);
                    const auto poison_calls = affine::calls;
                    auto mixed = project(poisoned);
                    CHECK(mixed && affine::calls == poison_calls + 1 &&
                              bitwise_equal_bf16(mx::slice(*mixed, {0, 0}, {1, n}), first) &&
                              bitwise_equal_bf16(mx::slice(*mixed, {2, 0}, {lanes, n}), rest),
                          "dense row isolation g=%d n=%d k=%d lanes=%d pattern=0x%04x",
                          gs, n, k, lanes, static_cast<unsigned>(pattern));
                }
            }
            ++hits;
        }

        const auto x = mx::zeros({36, k}, mx::bfloat16);
        const auto before = affine::calls;
        setenv(flag, "0", 1);
        CHECK(!project(x), "ENV=0 must bypass dense g=%d n=%d k=%d", gs, n, k);
        unsetenv(flag);
        mx::set_default_device(mx::Device::cpu);
        CHECK(!project(x), "CPU must bypass dense g=%d n=%d k=%d", gs, n, k);
        mx::set_default_device(mx::Device::gpu);
        CHECK(affine::calls == before, "fallbacks must not count as dense launches");

        const auto w5 = mx::zeros({n, k * 5 / 32}, mx::uint32);
        CHECK(!affine::project(x, w5, q[1], q[2], {gs, 5}) && affine::calls == before,
              "unqualified 5-bit dense geometry must fall back g=%d n=%d k=%d", gs, n, k);
    }
    CHECK(hits == 537 && affine::grouped_calls == grouped_before,
          "expected 537 additional dense widths and no grouped calls, got %d widths", hits);
    std::printf("test_additional_wide_dense_projections: %d qualified widths checked\n", hits);
}

void test_matrix_0ulp() {
    int cases = 0;
    const std::vector<int> widths = {2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 20, 32, 64};
    const std::vector<int> groups = {32, 64, 128};
    const std::vector<int> bits_list = {4, 8};

    // Standard shapes (FAST=1), small-N constant address space (< 8 elements and 8-element boundary),
    // K=2304 (4-bit FAST=0, 8-bit FAST=1), and odd N tail guards.
    struct CaseShape {
        int n;
        int k;
    };
    const std::vector<CaseShape> shapes = {
        {1, 512},       // N=1, GS=128 -> 4 elements (constant address space)
        {2, 512},       // N=2, GS=128 -> 8 elements boundary
        {64, 512},
        {37, 512},      // odd N tail guard
        {513, 1024},    // odd N > 512
        {128, 2304},    // K % 512 != 0 -> 4-bit FAST=0, 8-bit FAST=1
    };

    for (const auto& sp : shapes) {
        for (int bits : bits_list) {
            for (int gs : groups) {
                auto wf = make_values(sp.n, sp.k, mx::bfloat16, sp.n * 7 + bits * 13 + gs);
                auto q = mx::quantize(wf, gs, bits);
                mx::eval(q);
                for (int r : widths) {
                    // Alternate between contiguous, 2B-offset delayed slice, and non-contiguous column slice.
                    array x = (r == 3 || r == 12 || r == 32)
                        ? make_2b_offset_slice(r, sp.k, r * 19 + sp.k)
                        : ((r == 7)
                               ? mx::slice(make_values(r, sp.k + 8, mx::bfloat16, r * 23 + gs),
                                           {0, 3}, {r, sp.k + 3})
                               : make_values(r, sp.k, mx::bfloat16, r * 29 + bits));
                    auto got = vf::dsv41::affine_gemv::project(x, q[0], q[1], q[2], Quant{gs, bits});
                    CHECK(got.has_value(), "expected affine_gemv::project hit for n=%d k=%d b=%d g=%d r=%d",
                          sp.n, sp.k, bits, gs, r);
                    if (got) {
                        auto ref = stock_m1_reference(x, q[0], q[1], q[2], gs, bits);
                        CHECK(bitwise_equal_bf16(*got, ref),
                              "0-ULP mismatch for n=%d k=%d b=%d g=%d r=%d", sp.n, sp.k, bits, gs, r);
                        if (r == 9 && sp.n % 2 == 0 && (sp.k % (bits == 4 ? 512 : 256)) == 0) {
                            auto rq = vf::row_exact_qmv::project(x, q[0], q[1], q[2], gs, bits, false);
                            CHECK(rq.has_value() && bitwise_equal_bf16(*got, *rq),
                                  "R=9 row_exact_qmv::launch_rows parity mismatch for n=%d k=%d b=%d g=%d",
                                  sp.n, sp.k, bits, gs);
                        }
                    }
                    ++cases;
                }
            }
        }
    }

    // Odd N + 8-bit FAST=0 (K=640: 640 % 256 != 0, 640 % 128 == 0), and verify 4-bit K=640 falls back.
    for (int gs : groups) {
        auto wf8 = make_values(37, 640, mx::bfloat16, 3700 + gs);
        auto q8 = mx::quantize(wf8, gs, 8);
        auto q4 = mx::quantize(wf8, gs, 4);
        mx::eval(q8);
        mx::eval(q4);
        for (int r : {2, 4, 9, 12, 20}) {
            auto x = (r == 9) ? make_2b_offset_slice(r, 640, 6400 + r + gs)
                              : make_values(r, 640, mx::bfloat16, 6400 + r + gs);
            auto got8 = vf::dsv41::affine_gemv::project(x, q8[0], q8[1], q8[2], Quant{gs, 8});
            CHECK(got8.has_value(), "expected 8-bit FAST=0 hit for n=37 k=640 g=%d r=%d", gs, r);
            if (got8) {
                auto ref8 = stock_m1_reference(x, q8[0], q8[1], q8[2], gs, 8);
                CHECK(bitwise_equal_bf16(*got8, ref8),
                      "0-ULP mismatch for n=37 k=640 b=8 g=%d r=%d", gs, r);
            }
            CHECK(!vf::dsv41::affine_gemv::supports(x, q4[0], q4[1], q4[2], Quant{gs, 4}),
                  "4-bit K=640 should fall back");
            ++cases;
        }
    }

    // Production projection shapes and additional output sizes and K alignment.
    const std::vector<CaseShape> prod_shapes = {
        {128, 512},     // indexer.wk
        {512, 5120},    // wkv / comp.wkv
        {1280, 5120},   // wq_a
        {32768, 1280},  // wq_b (4-bit FAST=0)
        {1024, 4096},   // wo_a per-group
        {5120, 8192},   // wo_b
        {5120, 2048},
        {3072, 1536},
        {5120, 2304},   // shared_w2 (4-bit FAST=0)
    };
    for (const auto& sp : prod_shapes) {
        for (int bits : {4, 8}) {
            auto wf = make_values(sp.n, sp.k, mx::bfloat16, sp.n + sp.k + bits);
            auto q = mx::quantize(wf, 64, bits);
            mx::eval(q);
            for (int r : {2, 3, 4, 5, 6, 8, 12, 16, 32}) {
                auto x = (r == 4) ? make_2b_offset_slice(r, sp.k, r + sp.n)
                                  : make_values(r, sp.k, mx::bfloat16, r * 17 + sp.n);
                auto got = vf::dsv41::affine_gemv::project(x, q[0], q[1], q[2], Quant{64, bits});
                CHECK(got.has_value(), "expected hit for prod shape n=%d k=%d b=%d r=%d", sp.n, sp.k, bits, r);
                if (got) {
                    auto ref = stock_m1_reference(x, q[0], q[1], q[2], 64, bits);
                    CHECK(bitwise_equal_bf16(*got, ref),
                          "0-ULP mismatch for prod shape n=%d k=%d b=%d r=%d", sp.n, sp.k, bits, r);
                }
                ++cases;
            }
        }
    }

    // Tile packed rows to cover the full Q8 head without a dense vocabulary-sized temporary.
    for (const auto& sp : std::vector<CaseShape>{{129280, 5120}, {5120, 15360}}) {
        auto q = mx::quantize(make_values(256, sp.k, mx::bfloat16, sp.n), 64, 8);
        for (auto& t : q) t = mx::contiguous(mx::tile(t, {sp.n / 256, 1}));
        mx::eval(q);
        for (int r : {5, 6}) {
            auto x = make_2b_offset_slice(r, sp.k, sp.n + r);
            auto got = vf::dsv41::affine_gemv::project(x, q[0], q[1], q[2], Quant{64, 8});
            auto ref = stock_m1_reference(x, q[0], q[1], q[2], 64, 8);
            CHECK(got && bitwise_equal_bf16(*got, ref),
                  "Q8 projection mismatch for n=%d k=%d r=%d", sp.n, sp.k, r);
            ++cases;
        }
    }

    // Odd-N tail guards for 4-bit 5-lane stream (FAST=1, N>=2048) and 6-lane tiled-2D (FAST=0, N>=1024).
    struct OddTailCase {
        int r;
        int n;
        int k;
    };
    for (const auto& tc : std::vector<OddTailCase>{{5, 2049, 1024}, {6, 1025, 1280}}) {
        auto wf = make_values(tc.n, tc.k, mx::bfloat16, tc.n * 3 + tc.k + tc.r);
        auto q = mx::quantize(wf, 64, 4);
        mx::eval(q);
        auto x = make_2b_offset_slice(tc.r, tc.k, tc.n + tc.r * 13);
        auto got = vf::dsv41::affine_gemv::project(x, q[0], q[1], q[2], Quant{64, 4});
        CHECK(got.has_value(), "expected hit for odd-tail q4 n=%d k=%d r=%d", tc.n, tc.k, tc.r);
        if (got) {
            auto ref = stock_m1_reference(x, q[0], q[1], q[2], 64, 4);
            CHECK(bitwise_equal_bf16(*got, ref),
                  "0-ULP mismatch for odd-tail q4 n=%d k=%d r=%d", tc.n, tc.k, tc.r);
        }
        ++cases;
    }

    std::printf("test_matrix_0ulp: %d cases checked\n", cases);
}

void test_bypass_and_fallbacks() {
    auto wf = make_values(64, 512, mx::bfloat16, 11);
    auto q = mx::quantize(wf, 64, 4);
    mx::eval(q);

    // R = 1 must bypass affine_gemv.
    auto x1 = make_values(1, 512, mx::bfloat16, 1);
    CHECK(!vf::dsv41::affine_gemv::supports(x1, q[0], q[1], q[2], Quant{64, 4}),
          "R=1 should bypass affine_gemv");

    // R = 65 > 64 must fall back.
    auto x65 = make_values(65, 512, mx::bfloat16, 2);
    CHECK(!vf::dsv41::affine_gemv::supports(x65, q[0], q[1], q[2], Quant{64, 4}),
          "R=65 should fall back");

    // Unsupported bits / group_size / dtype / shapes.
    auto x4 = make_values(4, 512, mx::bfloat16, 3);
    CHECK(!vf::dsv41::affine_gemv::supports(x4, q[0], q[1], q[2], Quant{64, 3}),
          "3-bit should fall back");
    CHECK(!vf::dsv41::affine_gemv::supports(x4, q[0], q[1], q[2], Quant{16, 4}),
          "g16 should fall back");

    auto x_fp16 = make_values(4, 512, mx::float16, 4);
    auto q_fp16 = mx::quantize(make_values(64, 512, mx::float16, 5), 64, 4);
    CHECK(!vf::dsv41::affine_gemv::supports(x_fp16, q_fp16[0], q_fp16[1], q_fp16[2], Quant{64, 4}),
          "float16 should fall back");

    auto x_badk = make_values(4, 256, mx::bfloat16, 6);
    auto q_badk = mx::quantize(make_values(64, 256, mx::bfloat16, 7), 64, 4);
    CHECK(!vf::dsv41::affine_gemv::supports(x_badk, q_badk[0], q_badk[1], q_badk[2], Quant{64, 4}),
          "K<512 should fall back");

    auto x_3d = mx::reshape(x4, {2, 2, 512});
    CHECK(!vf::dsv41::affine_gemv::supports(x_3d, q[0], q[1], q[2], Quant{64, 4}),
          "3D input should fall back");

    // Mismatched scales shape.
    auto bad_s = mx::slice(q[1], {0, 0}, {63, q[1].shape(1)});
    CHECK(!vf::dsv41::affine_gemv::supports(x4, q[0], bad_s, q[2], Quant{64, 4}),
          "mismatched scales shape should fall back");

    // Non-contiguous weight must fall back cleanly.
    auto w_noncontig = mx::transpose(mx::zeros({q[0].shape(1), 64}, mx::uint32));
    mx::eval(w_noncontig);
    CHECK(!w_noncontig.flags().row_contiguous, "expected non-contiguous weight view");
    CHECK(!vf::dsv41::affine_gemv::supports(x4, w_noncontig, q[1], q[2], Quant{64, 4}),
          "non-contiguous weight should fall back");

    // CPU device fallback.
    mx::set_default_device(mx::Device::cpu);
    CHECK(!vf::dsv41::affine_gemv::supports(x4, q[0], q[1], q[2], Quant{64, 4}),
          "CPU device should fall back");
    mx::set_default_device(mx::Device::gpu);

    std::printf("test_bypass_and_fallbacks: ok\n");
}

void test_decode_linear_wiring() {
    auto wf = make_values(128, 1024, mx::bfloat16, 41);
    auto q = mx::quantize(wf, 64, 4);
    mx::eval(q);

    std::unordered_map<std::string, array> tensors;
    tensors.emplace("proj.weight", q[0]);
    tensors.emplace("proj.scales", q[1]);
    tensors.emplace("proj.biases", q[2]);
    Weights weights{};
    weights.tensors = std::move(tensors);
    weights.defaults = Quant{64, 4};

    // R=1: bypasses affine_gemv, matches Weights::linear.
    {
        auto x1 = make_values(1, 1024, mx::bfloat16, 51);
        const uint64_t before = vf::dsv41::affine_gemv::calls;
        auto got = vf::dsv41::decode_linear(weights, x1, "proj", true);
        auto ref = weights.linear(x1, "proj", true);
        CHECK(vf::dsv41::affine_gemv::calls == before, "R=1 decode_linear must bypass affine_gemv");
        CHECK(bitwise_equal_bf16(got, ref), "R=1 decode_linear mismatch");
    }

    // R=4 with exact_lanes=true: hits affine_gemv and matches stock M=1 at 0 ULP.
    {
        auto x4 = make_2b_offset_slice(4, 1024, 52);
        const uint64_t before = vf::dsv41::affine_gemv::calls;
        auto got = vf::dsv41::decode_linear(weights, x4, "proj", true);
        auto ref = stock_m1_reference(x4, q[0], q[1], q[2], 64, 4);
        CHECK(vf::dsv41::affine_gemv::calls == before + 1, "R=4 exact decode_linear must hit affine_gemv");
        CHECK(bitwise_equal_bf16(got, ref), "R=4 exact decode_linear 0-ULP mismatch");
    }

    // R=4 with exact_lanes=false: bypasses affine_gemv (prefill/QMM path).
    {
        auto x4 = make_values(4, 1024, mx::bfloat16, 53);
        const uint64_t before = vf::dsv41::affine_gemv::calls;
        auto got = vf::dsv41::decode_linear(weights, x4, "proj", false);
        auto ref = weights.linear(x4, "proj", false);
        CHECK(vf::dsv41::affine_gemv::calls == before, "exact_lanes=false must bypass affine_gemv");
        CHECK(bitwise_equal_bf16(got, ref), "exact_lanes=false decode_linear mismatch");
    }

    // Env kill-switch VESPERFORGE_DSV41_AFFINE_GEMV=0 falls back cleanly.
    {
        setenv("VESPERFORGE_DSV41_AFFINE_GEMV", "0", 1);
        auto x4 = make_values(4, 1024, mx::bfloat16, 54);
        const uint64_t before = vf::dsv41::affine_gemv::calls;
        auto got = vf::dsv41::decode_linear(weights, x4, "proj", true);
        auto ref = weights.linear(x4, "proj", true);
        unsetenv("VESPERFORGE_DSV41_AFFINE_GEMV");
        CHECK(vf::dsv41::affine_gemv::calls == before, "env=0 must bypass affine_gemv");
        CHECK(bitwise_equal_bf16(got, ref), "env=0 fallback mismatch");
    }

    // Explicit C_VERIFY_NAX_QMV / C_VERIFY_NAX_QMV_G32 candidate plans keep priority over affine_gemv.
    {
        auto x4 = make_values(4, 1024, mx::bfloat16, 55);
        vf::precision::Context ctx{};
        ctx.phase = vf::precision::Phase::decode;
        ctx.plan = vf::precision::c_verify_nax_qmv;
        vf::precision::Scope scope(ctx);
        const uint64_t before = vf::dsv41::affine_gemv::calls;
        auto got = vf::dsv41::decode_linear(weights, x4, "proj", true);
        auto ref = weights.linear(x4, "proj", true);
        CHECK(vf::dsv41::affine_gemv::calls == before,
              "c_verify_nax_qmv decode must defer to Weights::linear");
        CHECK(bitwise_equal_bf16(got, ref), "c_verify_nax_qmv routing mismatch");
    }
    {
        auto q32 = mx::quantize(wf, 32, 4);
        mx::eval(q32);
        std::unordered_map<std::string, array> t32;
        t32.emplace("proj32.weight", q32[0]);
        t32.emplace("proj32.scales", q32[1]);
        t32.emplace("proj32.biases", q32[2]);
        Weights w32{};
        w32.tensors = std::move(t32);
        w32.defaults = Quant{32, 4};

        auto x4 = make_values(4, 1024, mx::bfloat16, 56);
        vf::precision::Context ctx{};
        ctx.phase = vf::precision::Phase::decode;
        ctx.plan = vf::precision::c_verify_nax_qmv_g32;
        vf::precision::Scope scope(ctx);
        const uint64_t before = vf::dsv41::affine_gemv::calls;
        auto got = vf::dsv41::decode_linear(w32, x4, "proj32", true);
        auto ref = w32.linear(x4, "proj32", true);
        CHECK(vf::dsv41::affine_gemv::calls == before,
              "c_verify_nax_qmv_g32 decode must defer to Weights::linear");
        CHECK(bitwise_equal_bf16(got, ref), "c_verify_nax_qmv_g32 routing mismatch");
    }

    std::printf("test_decode_linear_wiring: ok\n");
}

bool memcmp_equal_f32(const array& a, const array& b) {
    if (a.shape() != b.shape() || a.dtype() != mx::float32 || b.dtype() != mx::float32) {
        return false;
    }
    auto ac = mx::contiguous(a);
    auto bc = mx::contiguous(b);
    mx::eval(ac, bc);
    mx::synchronize();
    return std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
}

array stock_f32_quant_aware(const array& x, const Weights& weights, const std::string& prefix,
                            bool exact_lanes) {
    const auto q = weights.quant(prefix);
    auto deq = mx::dequantize(weights.get(prefix + ".weight"), weights.get(prefix + ".scales"),
                              weights.get(prefix + ".biases"), q.group_size, q.bits, "affine",
                              std::nullopt, mx::float32);
    auto wt = mx::transpose(deq.dtype() == mx::float32 ? deq : mx::astype(deq, mx::float32));
    auto x_f32 = mx::astype(x, mx::float32);
    return exact_lanes
               ? mx::squeeze(mx::matmul(mx::expand_dims(x_f32, 1), mx::expand_dims(wt, 0)), 1)
               : mx::matmul(x_f32, wt);
}

Weights make_compressor_weights(int group_kv, int bits_kv, int group_gate, int bits_gate, int seed) {
    constexpr int k = 5120;
    constexpr int n = 512;
    auto wk_f = make_values(n, k, mx::bfloat16, seed);
    auto wg_f = make_values(n, k, mx::bfloat16, seed + 17);
    auto qk = mx::quantize(wk_f, group_kv, bits_kv);
    auto qg = mx::quantize(wg_f, group_gate, bits_gate);
    mx::eval(qk);
    mx::eval(qg);
    Weights weights{};
    weights.defaults = Quant{group_kv, bits_kv};
    weights.overrides.emplace("comp.wkv", Quant{group_kv, bits_kv});
    weights.overrides.emplace("comp.wgate", Quant{group_gate, bits_gate});
    weights.tensors.emplace("comp.wkv.weight", mx::contiguous(qk[0]));
    weights.tensors.emplace("comp.wkv.scales", mx::contiguous(qk[1]));
    weights.tensors.emplace("comp.wkv.biases", mx::contiguous(qk[2]));
    weights.tensors.emplace("comp.wgate.weight", mx::contiguous(qg[0]));
    weights.tensors.emplace("comp.wgate.scales", mx::contiguous(qg[1]));
    weights.tensors.emplace("comp.wgate.biases", mx::contiguous(qg[2]));
    return weights;
}

void test_project_f32_pair() {
    constexpr int k = 5120;
    constexpr int n = 512;

    // 1. Matrix 0-ULP parity across {4,5,6,8}-bit x {32,64,128} x W={1,4,8}
    // and explicit dispatch checks keeping (8,64) on the original kernel.
    for (int bits : {4, 5, 6, 8}) {
        for (int gs : {32, 64, 128}) {
            auto weights = make_compressor_weights(gs, bits, gs, bits, 7000 + bits * 100 + gs);
            for (int w : {1, 4, 8}) {
                auto x = make_values(w, k, mx::bfloat16, 7500 + bits * 10 + gs + w);
                mx::eval(x);
                const uint64_t q8_before = vf::dsv41::affine_gemv::q8_compressor_calls;
                const uint64_t gen_before = vf::dsv41::affine_gemv::f32_pair_gen_calls;
                auto got = vf::dsv41::affine_gemv::project_f32_pair(
                    x, weights, "comp.wkv", "comp.wgate", w > 1);
                CHECK(got.has_value(), "project_f32_pair must hit for b=%d g=%d w=%d", bits, gs, w);
                if (bits == 8 && gs == 64) {
                    CHECK(vf::dsv41::affine_gemv::q8_compressor_calls == q8_before + 1 &&
                              vf::dsv41::affine_gemv::f32_pair_gen_calls == gen_before,
                          "(8,64) must stay on original q8_compressor kernel");
                } else {
                    CHECK(vf::dsv41::affine_gemv::f32_pair_gen_calls == gen_before + 1 &&
                              vf::dsv41::affine_gemv::q8_compressor_calls == q8_before,
                          "(%d,%d) must dispatch generalized f32_pair_gen kernel", bits, gs);
                }
                if (got) {
                    auto ref_kv = stock_f32_quant_aware(x, weights, "comp.wkv", w > 1);
                    auto ref_gate = stock_f32_quant_aware(x, weights, "comp.wgate", w > 1);
                    CHECK(memcmp_equal_f32(got->first, ref_kv),
                          "project_f32_pair kv 0-ULP mismatch b=%d g=%d w=%d", bits, gs, w);
                    CHECK(memcmp_equal_f32(got->second, ref_gate),
                          "project_f32_pair gate 0-ULP mismatch b=%d g=%d w=%d", bits, gs, w);
                }
            }
        }
    }

    // 2. W=4 extreme cross-row isolation (sparse 0x7f7f, -0.0, true BF16 subnormal 0x0001).
    {
        auto x_base = make_values(4, k, mx::bfloat16, 8099);
        mx::eval(x_base);
        mx::synchronize();
        std::vector<uint16_t> host_bits(static_cast<size_t>(4) * k, 0u);
        std::memcpy(host_bits.data(), x_base.data<void>(), host_bits.size() * sizeof(uint16_t));
        std::fill(host_bits.begin() + static_cast<size_t>(2) * k,
                  host_bits.begin() + static_cast<size_t>(3) * k, 0u);
        host_bits[static_cast<size_t>(1) * k + 17] = 0x7f7fu;
        host_bits[static_cast<size_t>(2) * k + 0] = 0x8000u;
        host_bits[static_cast<size_t>(2) * k + 19] = 0x0001u;
        auto x_ext = mx::contiguous(mx::view(array(host_bits.data(), {4, k}, mx::uint16), mx::bfloat16));
        mx::eval(x_ext);
        mx::synchronize();
        const auto* x_bits = reinterpret_cast<const uint16_t*>(x_ext.data<mx::bfloat16_t>());
        CHECK(x_bits[static_cast<size_t>(1) * k + 17] == 0x7f7fu &&
                  x_bits[static_cast<size_t>(2) * k + 0] == 0x8000u &&
                  x_bits[static_cast<size_t>(2) * k + 19] == 0x0001u,
              "extreme input BF16 bit patterns must stay exact");

        for (const auto [bits, gs] : std::vector<std::pair<int, int>>{{4, 32}, {5, 32}, {6, 32}, {8, 32}, {8, 64}}) {
            auto weights = make_compressor_weights(gs, bits, gs, bits, 8100 + bits * 10 + gs);
            auto got = vf::dsv41::affine_gemv::project_f32_pair(
                x_ext, weights, "comp.wkv", "comp.wgate", true);
            CHECK(got.has_value(), "extreme isolation must hit for b=%d g=%d", bits, gs);
            if (got) {
                auto ref_kv = stock_f32_quant_aware(x_ext, weights, "comp.wkv", true);
                auto ref_gate = stock_f32_quant_aware(x_ext, weights, "comp.wgate", true);
                CHECK(memcmp_equal_f32(got->first, ref_kv),
                      "extreme isolation kv 0-ULP mismatch b=%d g=%d", bits, gs);
                CHECK(memcmp_equal_f32(got->second, ref_gate),
                      "extreme isolation gate 0-ULP mismatch b=%d g=%d", bits, gs);
                auto kv_c = mx::contiguous(got->first);
                auto gate_c = mx::contiguous(got->second);
                mx::eval(kv_c, gate_c);
                mx::synchronize();
                const float* kv_p = kv_c.data<float>();
                const float* gate_p = gate_c.data<float>();
                bool adj_finite = true;
                for (int c = 0; c < n; ++c) {
                    if (!std::isfinite(kv_p[c]) || !std::isfinite(kv_p[3 * n + c]) ||
                        !std::isfinite(gate_p[c]) || !std::isfinite(gate_p[3 * n + c])) {
                        adj_finite = false;
                        break;
                    }
                }
                CHECK(adj_finite, "adjacent normal rows must remain finite for b=%d g=%d", bits, gs);
            }
        }
    }

    // 3. Physical qNaN poison pool reuse verification on both outputs.
    {
        auto weights = make_compressor_weights(32, 5, 32, 5, 8600);
        auto x = make_values(4, k, mx::bfloat16, 8601);
        mx::eval(x);
        auto ref_kv = stock_f32_quant_aware(x, weights, "comp.wkv", true);
        auto ref_gate = stock_f32_quant_aware(x, weights, "comp.wgate", true);
        mx::eval(ref_kv, ref_gate);
        mx::synchronize();
        mx::clear_cache();
        mx::synchronize();

        constexpr size_t elems = static_cast<size_t>(4) * n;
        std::vector<uint32_t> qnan_bits(elems, 0x7fc00000u);
        std::unordered_set<const void*> poisoned;
        {
            std::vector<array> hold;
            hold.reserve(8);
            for (int i = 0; i < 8; ++i) {
                auto raw = array(qnan_bits.data(), {4, n}, mx::uint32);
                auto buf = mx::contiguous(mx::view(raw, mx::float32));
                mx::eval(buf);
                poisoned.insert(buf.data<void>());
                hold.push_back(std::move(buf));
            }
            mx::synchronize();
        }
        mx::synchronize();

        auto got = vf::dsv41::affine_gemv::project_f32_pair(
            x, weights, "comp.wkv", "comp.wgate", true);
        CHECK(got.has_value(), "poison pool probe must hit");
        if (got) {
            mx::eval(got->first, got->second);
            mx::synchronize();
            CHECK(poisoned.contains(got->first.data<void>()),
                  "project_f32_pair kv output must reuse poisoned MLX cache buffer");
            CHECK(poisoned.contains(got->second.data<void>()),
                  "project_f32_pair gate output must reuse poisoned MLX cache buffer");
            CHECK(memcmp_equal_f32(got->first, ref_kv), "poison pool kv 0-ULP mismatch");
            CHECK(memcmp_equal_f32(got->second, ref_gate), "poison pool gate 0-ULP mismatch");
        }
    }

    // 4. Column-strided non-contiguous lazy mx::slice (stride 2) vs contiguous reference copy.
    {
        auto weights = make_compressor_weights(32, 6, 32, 6, 8900);
        auto src = make_values(4, 2 * k + 16, mx::bfloat16, 8901);
        mx::eval(src);
        auto x_cand = mx::slice(src, {0, 5}, {4, 5 + 2 * k}, {1, 2});
        auto x_ref = mx::contiguous(mx::slice(src, {0, 5}, {4, 5 + 2 * k}, {1, 2}));
        mx::eval(x_ref);
        CHECK(!x_cand.is_available(), "lazy slice input must be unevaluated before dispatch");

        auto got = vf::dsv41::affine_gemv::project_f32_pair(
            x_cand, weights, "comp.wkv", "comp.wgate", true);
        CHECK(got.has_value(), "lazy non-contiguous slice must hit project_f32_pair");
        auto ref_kv = stock_f32_quant_aware(x_ref, weights, "comp.wkv", true);
        auto ref_gate = stock_f32_quant_aware(x_ref, weights, "comp.wgate", true);
        mx::eval(x_cand);
        CHECK(!x_cand.flags().row_contiguous && x_cand.strides()[1] == 2,
              "evaluated column slice must remain non-contiguous with stride 2");
        if (got) {
            CHECK(memcmp_equal_f32(got->first, ref_kv), "lazy slice kv 0-ULP mismatch");
            CHECK(memcmp_equal_f32(got->second, ref_gate), "lazy slice gate 0-ULP mismatch");
        }
    }

    // 5. Illegal configs, kill-switch, and CPU fallback must return nullopt with zero hits.
    {
        auto x4 = make_values(4, k, mx::bfloat16, 9100);
        auto x17 = make_values(17, k, mx::bfloat16, 9101);
        mx::eval(x4, x17);
        const uint64_t q8_before = vf::dsv41::affine_gemv::q8_compressor_calls;
        const uint64_t gen_before = vf::dsv41::affine_gemv::f32_pair_gen_calls;

        // Mismatched bit widths and mismatched group sizes.
        auto w_mismatch_b = make_compressor_weights(32, 4, 32, 8, 9200);
        CHECK(!vf::dsv41::affine_gemv::project_f32_pair(
                  x4, w_mismatch_b, "comp.wkv", "comp.wgate", true).has_value(),
              "mismatched kv/gate bits must fall back");
        auto w_mismatch_g = make_compressor_weights(32, 4, 64, 4, 9201);
        CHECK(!vf::dsv41::affine_gemv::project_f32_pair(
                  x4, w_mismatch_g, "comp.wkv", "comp.wgate", true).has_value(),
              "mismatched kv/gate group_size must fall back");

        // Unsupported bit width (7-bit).
        auto w_b7 = make_compressor_weights(64, 4, 64, 4, 9202);
        w_b7.overrides.at("comp.wkv").bits = 7;
        w_b7.overrides.at("comp.wgate").bits = 7;
        CHECK(!vf::dsv41::affine_gemv::project_f32_pair(
                  x4, w_b7, "comp.wkv", "comp.wgate", true).has_value(),
              "7-bit compressor must fall back");

        // Rows > 16 and exact_lanes=false with W > 1.
        auto w_ok = make_compressor_weights(32, 4, 32, 4, 9203);
        CHECK(!vf::dsv41::affine_gemv::project_f32_pair(
                  x17, w_ok, "comp.wkv", "comp.wgate", true).has_value(),
              "W=17 must fall back");
        CHECK(!vf::dsv41::affine_gemv::project_f32_pair(
                  x4, w_ok, "comp.wkv", "comp.wgate", false).has_value(),
              "exact_lanes=false with W=4 must fall back");

        // Kill-switch VESPERFORGE_DSV41_AFFINE_GEMV=0.
        setenv("VESPERFORGE_DSV41_AFFINE_GEMV", "0", 1);
        CHECK(!vf::dsv41::affine_gemv::project_f32_pair(
                  x4, w_ok, "comp.wkv", "comp.wgate", true).has_value(),
              "env=0 must bypass project_f32_pair");
        unsetenv("VESPERFORGE_DSV41_AFFINE_GEMV");

        // CPU device fallback.
        {
            struct RestoreGpu {
                ~RestoreGpu() { mx::set_default_device(mx::Device::gpu); }
            } restore_gpu;
            mx::set_default_device(mx::Device::cpu);
            CHECK(!vf::dsv41::affine_gemv::project_f32_pair(
                      x4, w_ok, "comp.wkv", "comp.wgate", true).has_value(),
                  "CPU device must bypass project_f32_pair");
        }

        CHECK(vf::dsv41::affine_gemv::q8_compressor_calls == q8_before &&
                  vf::dsv41::affine_gemv::f32_pair_gen_calls == gen_before,
              "bypassed project_f32_pair calls must record zero hits");
    }

    std::printf("test_project_f32_pair: ok\n");
}

void test_measured_grouped_widths() {
    namespace affine = vf::dsv41::affine_gemv;
    constexpr int groups = 8, rank = 512, k = 2048;
    int hits = 0;
    for (int bits : {2, 3, 4, 5, 6, 8}) {
        for (int gs : {32, 64, 128}) {
            auto q = mx::quantize(make_values(groups * rank, k, mx::bfloat16, 97 + bits + gs), gs, bits);
            mx::eval(q);
            bool tested_special = false;
            for (int width = 2; width <= 64; ++width) {
                const int count = width * groups * k;
                auto flat = mx::reshape(make_values(1, count + 2, mx::bfloat16, 405 + width), {-1});
                auto x = mx::reshape(mx::slice(flat, {2}, {count + 2}), {width, groups, k});
                mx::eval(x);
                const auto project = [&](const array& input, bool group_major) {
                    return affine::project_grouped_wgn(input, q[0], q[1], q[2], {gs, bits},
                                                       groups, rank, group_major);
                };
                auto got = project(x, false);
                if (!got) continue;
                ++hits;
                CHECK(x.offset() == 4u, "grouped activation must retain its 4-byte offset");
                auto grouped = mx::transpose(x, {1, 0, 2});
                auto ref = mx::quantized_matmul(mx::expand_dims(grouped, 2),
                    mx::reshape(q[0], {groups, 1, rank, k * bits / 32}),
                    mx::reshape(q[1], {groups, 1, rank, k / gs}),
                    mx::reshape(q[2], {groups, 1, rank, k / gs}), true, gs, bits);
                ref = mx::reshape(mx::transpose(mx::squeeze(ref, 2), {1, 0, 2}), {width, groups * rank});
                CHECK(bitwise_equal_bf16(*got, ref),
                      "grouped parity b=%d gs=%d width=%d", bits, gs, width);
                if (tested_special || bits == 4 || (bits == 8 && width != 7)) continue;
                tested_special = true;
                auto major = mx::contiguous(grouped);
                mx::eval(major);
                std::vector<uint16_t> data(major.size());
                std::memcpy(data.data(), major.data<void>(), major.nbytes());
                auto clean_rows = mx::slice(ref, {0, 0}, {1, groups * rank});
                for (uint16_t special : {0x7fc0, 0x7f80, 0xff80}) {
                    data[k + 11] = special;
                    auto poisoned = mx::view(array(data.data(), major.shape(), mx::uint16), mx::bfloat16);
                    auto result = project(poisoned, true);
                    CHECK(result && bitwise_equal_bf16(
                              mx::slice(*result, {0, 0}, {1, groups * rank}), clean_rows),
                          "grouped row isolation b=%d gs=%d width=%d special=0x%04x",
                          bits, gs, width, static_cast<unsigned>(special));
                }
            }
        }
    }
    CHECK(hits == 373, "expected measured grouped dispatches, got %d", hits);
}

void test_low_bit_pair_widths() {
    constexpr int k = 5120, n = 512;
    for (int bits : {2, 3}) {
        for (int gs : {32, 64, 128}) {
            auto weights = make_compressor_weights(gs, bits, gs, bits, 432 + gs + bits);
            const auto project = [&](const array& x) {
                return vf::dsv41::affine_gemv::project_f32_pair(
                    x, weights, "comp.wkv", "comp.wgate", x.shape(0) > 1);
            };
            for (int width = 1; width <= 16; ++width) {
                auto flat = make_values(1, width * k + 2, mx::bfloat16, 427 + width);
                auto x = mx::reshape(mx::slice(flat, {0, 2}, {1, width * k + 2}), {width, k});
                mx::eval(x);
                CHECK(x.offset() == 4u, "pair activation must retain its 4-byte offset");
                auto got = project(x);
                CHECK(got && memcmp_equal_f32(
                          got->first, stock_f32_quant_aware(x, weights, "comp.wkv", width > 1)) &&
                          memcmp_equal_f32(
                          got->second, stock_f32_quant_aware(x, weights, "comp.wgate", width > 1)),
                      "pair parity b=%d gs=%d width=%d", bits, gs, width);
                if (width != 4 || !got) continue;
                std::vector<uint16_t> data(x.size());
                std::memcpy(data.data(), x.data<void>(), x.nbytes());
                auto clean_kv = mx::slice(got->first, {2, 0}, {4, n});
                auto clean_gate = mx::slice(got->second, {2, 0}, {4, n});
                for (uint16_t special : {0x7fc0, 0x7f80, 0xff80}) {
                    data[k + 11] = special;
                    auto poisoned = mx::view(array(data.data(), x.shape(), mx::uint16), mx::bfloat16);
                    auto result = project(poisoned);
                    CHECK(result && memcmp_equal_f32(mx::slice(result->first, {2, 0}, {4, n}), clean_kv) &&
                              memcmp_equal_f32(mx::slice(result->second, {2, 0}, {4, n}), clean_gate),
                          "pair row isolation b=%d gs=%d special=0x%04x",
                          bits, gs, static_cast<unsigned>(special));
                }
            }
        }
    }
}

struct LayerW {
    array w;
    array s;
    array b;
};

double bench_40layers_wall_ms(const std::function<array(int)>& fn, int layers, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) {
        std::vector<array> outs;
        outs.reserve(static_cast<size_t>(layers));
        for (int l = 0; l < layers; ++l) {
            outs.push_back(fn(l));
        }
        mx::eval(outs);
        mx::synchronize();
    }
    std::vector<double> times_ms;
    times_ms.reserve(static_cast<size_t>(iters));
    for (int it = 0; it < iters; ++it) {
        std::vector<array> outs;
        outs.reserve(static_cast<size_t>(layers));
        const auto t0 = std::chrono::steady_clock::now();
        for (int l = 0; l < layers; ++l) {
            outs.push_back(fn(l));
        }
        mx::eval(outs);
        mx::synchronize();
        const auto t1 = std::chrono::steady_clock::now();
        times_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(times_ms.begin(), times_ms.end());
    return times_ms[times_ms.size() / 2];
}

void run_bench() {
    constexpr int kLayers = 40;
    constexpr int kGroup = 64;

    vf::precision::Context ctx{};
    ctx.default_row_exact_qmv = true;
    vf::precision::Scope scope(ctx);

    struct ShapeSpec {
        const char* name;
        int n;
        int k;
    };
    const std::vector<ShapeSpec> shapes = {
        {"wq_a", 1536, 5120},
        {"wq_b", 3072, 1536},
        {"wo_b", 5120, 2048},
        {"w2",   5120, 2304},
    };
    const std::vector<int> widths = {2, 4, 12, 16, 32};

    std::printf("%-6s %-4s %-3s | %-9s %-7s | %-9s %-7s | %-9s %-7s | %-8s %-8s | %s\n",
                "shape", "bits", "R",
                "prod_ms", "p_GB/s",
                "new_ms", "n_GB/s",
                "stk_ms", "s_GB/s",
                "vs_prod", "vs_stk", "prod_hits");
    std::printf("------------------------------------------------------------------------------------------------------------\n");

    for (const auto& sp : shapes) {
        for (int bits : {4, 8}) {
            std::vector<LayerW> layers;
            layers.reserve(kLayers);
            for (int l = 0; l < kLayers; ++l) {
                auto key = mx::random::key(static_cast<uint64_t>(l * 101 + bits * 17 + sp.n));
                auto wf = mx::astype(mx::random::normal({sp.n, sp.k}, mx::float32, 0.0f, 0.05f, key), mx::bfloat16);
                auto q = mx::quantize(wf, kGroup, bits);
                mx::eval(q);
                layers.push_back({q[0], q[1], q[2]});
            }
            mx::synchronize();

            const double w_bytes =
                static_cast<double>(sp.n) * sp.k * bits / 8.0 +
                static_cast<double>(sp.n) * (sp.k / kGroup) * 4.0;

            for (int r : widths) {
                auto x = mx::contiguous(mx::astype(
                    mx::random::normal({r, sp.k}, mx::float32, 0.0f, 1.0f, mx::random::key(r * 31 + sp.k)),
                    mx::bfloat16));
                mx::eval(x);
                mx::synchronize();

                const double act_bytes = (static_cast<double>(r) * sp.k + static_cast<double>(r) * sp.n) * 2.0;
                const double total_gb = ((w_bytes + act_bytes) * kLayers) / 1e9;

                vf::row_exact_qmv::calls.fill(0);

                auto run_prod = [&](int l) -> array {
                    const auto& lw = layers[static_cast<size_t>(l)];
                    if (vf::row_exact_qmv::enabled()) {
                        if (auto out = vf::row_exact_qmv::project(x, lw.w, lw.s, lw.b, kGroup, bits, false)) {
                            return *out;
                        }
                    }
                    return stock_m1_reference(x, lw.w, lw.s, lw.b, kGroup, bits);
                };

                auto run_new = [&](int l) -> array {
                    const auto& lw = layers[static_cast<size_t>(l)];
                    auto out = vf::dsv41::affine_gemv::project(x, lw.w, lw.s, lw.b, Quant{kGroup, bits});
                    if (!out) {
                        throw std::runtime_error("affine_gemv::project unexpectedly returned nullopt in bench");
                    }
                    return *out;
                };

                auto run_stock = [&](int l) -> array {
                    const auto& lw = layers[static_cast<size_t>(l)];
                    return stock_m1_reference(x, lw.w, lw.s, lw.b, kGroup, bits);
                };

                // AB/BA interleaved for prod vs new, plus stock reference.
                const double prod_a = bench_40layers_wall_ms(run_prod, kLayers, 2, 5);
                const uint64_t prod_hits = (r <= 32) ? vf::row_exact_qmv::calls[static_cast<size_t>(r)] : 0;
                const double new_b = bench_40layers_wall_ms(run_new, kLayers, 2, 5);
                const double stk_ms = bench_40layers_wall_ms(run_stock, kLayers, 2, 5);
                const double new_b2 = bench_40layers_wall_ms(run_new, kLayers, 1, 5);
                const double prod_a2 = bench_40layers_wall_ms(run_prod, kLayers, 1, 5);

                const double prod_ms = 0.5 * (prod_a + prod_a2);
                const double new_ms = 0.5 * (new_b + new_b2);

                const double p_gbs = total_gb / (prod_ms * 1e-3);
                const double n_gbs = total_gb / (new_ms * 1e-3);
                const double s_gbs = total_gb / (stk_ms * 1e-3);
                const double vs_prod_pct = (new_ms - prod_ms) / prod_ms * 100.0;
                const double vs_stk_pct = (new_ms - stk_ms) / stk_ms * 100.0;

                std::printf("%-6s %-4d %-3d | %7.3fms %6.1f | %7.3fms %6.1f | %7.3fms %6.1f | %+7.1f%% %+7.1f%% | %llu\n",
                            sp.name, bits, r,
                            prod_ms, p_gbs,
                            new_ms, n_gbs,
                            stk_ms, s_gbs,
                            vs_prod_pct, vs_stk_pct,
                            static_cast<unsigned long long>(prod_hits));
                std::fflush(stdout);
            }
            mx::synchronize();
            mx::clear_cache();
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        mx::set_default_device(mx::Device::gpu);
        bool bench = false;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--bench") == 0) {
                bench = true;
            }
        }
        if (bench) {
            run_bench();
            return 0;
        }
        test_grouped_affine_parity_and_guards();
        test_wide_grouped_dense_projections();
        test_additional_wide_dense_projections();
        test_matrix_0ulp();
        test_bypass_and_fallbacks();
        test_decode_linear_wiring();
        test_project_f32_pair();
        test_measured_grouped_widths();
        test_low_bit_pair_widths();
        if (failures > 0) {
            std::fprintf(stderr, "native_dsv41_affine_gemv: %d failure(s)\n", failures);
            return 1;
        }
        std::printf("native_dsv41_affine_gemv: PASS\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "native_dsv41_affine_gemv exception: %s\n", error.what());
        return 1;
    }
}
