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
        test_matrix_0ulp();
        test_bypass_and_fallbacks();
        test_decode_linear_wiring();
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
