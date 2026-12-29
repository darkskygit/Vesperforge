// DeepSeek-V4.1 native model graph, paged COW state, DS_CONE, selector topology,
// and standalone mini DSpark contract parity suite.
//
// Standalone build and run command (macOS Apple silicon, MLX_ROOT set):
//   clang++ -std=c++20 -O2 -I native -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" \
//     native/deepseek41.cpp tests/native_deepseek41.cpp \
//     -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o /tmp/native_deepseek41
//   /tmp/native_deepseek41

#include "deepseek41.hpp"
#include "deepseek41_reference.hpp"
#include "deepseek41_fixture.hpp"
#include "flash_mtp.hpp"
#include "sampling_readout.hpp"
#include "session_snapshot.hpp"
#include "session_transaction.hpp"
#include "text_readout.hpp"
#include "weights_fixture.hpp"

#include <mlx/fast_primitives.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <string_view>
#include <tuple>
#include <unordered_set>
#include <vector>

namespace {

using namespace vf;
using namespace vf::dsv41;
using vf::test::build_mini_model;
using vf::test::synth_array;

struct BitDiff {
    bool equal = true;
    int first_row = -1;
    int first_col = -1;
    uint32_t a_bits = 0;
    uint32_t b_bits = 0;
    int max_ulp = 0;
};

BitDiff compare_exact_f32(const Array& a_in, const Array& b_in, const std::string& label) {
    auto a = mx::contiguous(mx::astype(a_in, mx::float32));
    auto b = mx::contiguous(mx::astype(b_in, mx::float32));
    mx::eval(a);
    mx::eval(b);
    BitDiff diff;
    if (a.shape() != b.shape()) {
        diff.equal = false;
        std::fprintf(stderr, "FAIL [%s]: shape mismatch\n", label.c_str());
        return diff;
    }
    const size_t n = a.size();
    const int cols = a.ndim() > 1 ? a.shape(-1) : static_cast<int>(n);
    const float* pa = a.data<float>();
    const float* pb = b.data<float>();
    for (size_t i = 0; i < n; ++i) {
        const uint32_t ba = std::bit_cast<uint32_t>(pa[i]);
        const uint32_t bb = std::bit_cast<uint32_t>(pb[i]);
        if (ba != bb) {
            const int ulp = static_cast<int>(ba > bb ? (ba - bb) : (bb - ba));
            if (diff.equal) {
                diff.equal = false;
                diff.first_row = static_cast<int>(i / static_cast<size_t>(std::max(cols, 1)));
                diff.first_col = static_cast<int>(i % static_cast<size_t>(std::max(cols, 1)));
                diff.a_bits = ba;
                diff.b_bits = bb;
            }
            diff.max_ulp = std::max(diff.max_ulp, ulp);
        }
    }
    if (!diff.equal) {
        std::fprintf(stderr,
                     "FAIL [%s]: first diff row=%d col=%d a=0x%08x b=0x%08x max_ulp=%d\n",
                     label.c_str(), diff.first_row, diff.first_col,
                     diff.a_bits, diff.b_bits, diff.max_ulp);
    }
    return diff;
}

BitDiff compare_exact_bf16(const Array& a_in, const Array& b_in, const std::string& label) {
    auto a = mx::contiguous(mx::astype(a_in, mx::bfloat16));
    auto b = mx::contiguous(mx::astype(b_in, mx::bfloat16));
    mx::eval(a);
    mx::eval(b);
    BitDiff diff;
    if (a.shape() != b.shape()) {
        diff.equal = false;
        std::fprintf(stderr, "FAIL [%s]: shape mismatch\n", label.c_str());
        return diff;
    }
    const size_t n = a.size();
    const int cols = a.ndim() > 1 ? a.shape(-1) : static_cast<int>(n);
    const auto* pa = reinterpret_cast<const uint16_t*>(a.data<mx::bfloat16_t>());
    const auto* pb = reinterpret_cast<const uint16_t*>(b.data<mx::bfloat16_t>());
    for (size_t i = 0; i < n; ++i) {
        if (pa[i] != pb[i]) {
            const int ulp = static_cast<int>(pa[i] > pb[i] ? (pa[i] - pb[i]) : (pb[i] - pa[i]));
            if (diff.equal) {
                diff.equal = false;
                diff.first_row = static_cast<int>(i / static_cast<size_t>(std::max(cols, 1)));
                diff.first_col = static_cast<int>(i % static_cast<size_t>(std::max(cols, 1)));
                diff.a_bits = pa[i];
                diff.b_bits = pb[i];
            }
            diff.max_ulp = std::max(diff.max_ulp, ulp);
        }
    }
    if (!diff.equal) {
        std::fprintf(stderr,
                     "FAIL [%s]: first diff row=%d col=%d a=0x%04x b=0x%04x max_ulp=%d\n",
                     label.c_str(), diff.first_row, diff.first_col,
                     diff.a_bits, diff.b_bits, diff.max_ulp);
    }
    return diff;
}

void require_true(bool cond, const std::string& msg) {
    if (!cond) {
        std::fprintf(stderr, "ASSERTION FAILED: %s\n", msg.c_str());
        throw std::runtime_error(msg);
    }
}

void test_hc_post_vector_zero_ulp() {
    namespace seg = vf::dsv41_prefill_seg;
    constexpr int hc = 4, dim = 5120, topk = 6;
    const auto check_post = [](const Array& a, const Array& b, const std::string& label) {
        require_true(compare_exact_bf16(a, b, label).equal, label);
    };
    for (int n : {0, 1, 2, 4, 15, 16, 31, 32, 64}) {
        const std::string label = "mHC post R=" + std::to_string(n);
        auto h = n ? synth_array({n, hc, dim}, mx::bfloat16, 484u, 0.75f)
                   : mx::zeros({0, hc, dim}, mx::bfloat16);
        auto x = n ? synth_array({n, dim}, mx::bfloat16, 485u, 0.5f)
                   : mx::zeros({0, dim}, mx::bfloat16);
        auto post = n ? synth_array({n, hc}, mx::float32, 486u, 1.0f) : mx::zeros({0, hc});
        auto comb = n ? synth_array({n, hc, hc}, mx::float32, 487u, 1.0f) : mx::zeros({0, hc, hc});
        mx::eval({h, x, post, comb});
        check_post(hc_post(x, h, post, comb), hc_post_stock(x, h, post, comb), label);

        if (n == 0) continue;
        // Read the expert rows in inverse permutation order.
        auto down = synth_array({n * topk, 1, dim}, mx::bfloat16, 488u, 1.0f);
        auto inv = mx::arange(n * topk - 1, -1, -1, mx::uint32);
        mx::eval({down, inv});
        auto fused = seg::indexed_sum_hc_post(down, inv, x, h, post, comb);
        require_true(fused.has_value(), label + " indexed fusion unavailable");
        check_post(*fused, hc_post_stock(seg::indexed_sum(down, inv, x), h, post, comb),
                   label + " indexed post");
    }

    const auto check_views = [&](const Array& x, const Array& h, const Array& down,
                                 const Array& inv, const Array& post, const Array& comb,
                                 const std::string& label, bool expect_fusion) {
        auto direct = hc_post(x, h, post, comb);
        auto fused = seg::indexed_sum_hc_post(down, inv, x, h, post, comb);
        if (expect_fusion) require_true(fused.has_value(), label + " indexed fusion unavailable");
        auto sum = seg::indexed_sum(down, inv, x);
        auto indexed = fused ? *fused : hc_post(sum, h, post, comb);
        check_post(direct, hc_post_stock(x, h, post, comb), label + " post");
        check_post(indexed, hc_post_stock(sum, h, post, comb), label + " indexed post");
    };
    const auto post1 = mx::ones({1, hc}, mx::float32);
    const auto comb1 = synth_array({1, hc, hc}, mx::float32, 490u, 1.0f);
    const auto inv1 = mx::arange(topk - 1, -1, -1, mx::uint32);
    const auto offset_view = [](const mx::Shape& shape, int size, int offset, uint32_t seed) {
        auto buffer = synth_array({size + 3}, mx::bfloat16, seed, 0.5f);
        mx::eval(buffer);
        return mx::reshape(mx::slice(buffer, {offset}, {offset + size}), shape);
    };
    for (int offset : {1, 2, 3}) {
        for (bool eager : {false, true}) {
            auto x1 = offset_view({1, dim}, dim, offset, 501u);
            auto h1 = offset_view({1, hc, dim}, hc * dim, offset, 502u);
            auto down1 = offset_view({topk, 1, dim}, topk * dim, offset, 503u);
            const std::string label = "mHC " + std::to_string(2 * offset) +
                                      "B slice " + (eager ? "eager" : "lazy");
            if (eager) {
                mx::eval({x1, h1, down1});
                require_true(x1.offset() == 2 * offset && h1.offset() == 2 * offset &&
                             down1.offset() == 2 * offset, label + " fixture lost its byte offset");
            }
            check_views(x1, h1, down1, inv1, post1, comb1, label, true);
        }
    }
    const auto lazy_x = mx::transpose(synth_array({dim, 2}, mx::bfloat16, 504u, 0.5f));
    const auto lazy_h = mx::transpose(synth_array({2, dim, hc}, mx::bfloat16, 505u, 0.5f), {0, 2, 1});
    const auto lazy_down = mx::transpose(
        synth_array({dim, 1, 2 * topk}, mx::bfloat16, 506u, 0.5f), {2, 1, 0});
    const auto inv2 = mx::arange(2 * topk - 1, -1, -1, mx::uint32);
    check_views(lazy_x, lazy_h, lazy_down, inv2, mx::ones({2, hc}),
                synth_array({2, hc, hc}, mx::float32, 507u, 1.0f), "mHC lazy transpose", false);

    // The inverse map reads 2^24, 1, -2^24, then three zeros. The middle one
    // rounds away before cancellation, but survives if the large terms are paired.
    const auto ordered_down = mx::broadcast_to(
        mx::reshape(Array({0.0f, 0.0f, 0.0f, -0x1p24f, 1.0f, 0x1p24f}), {topk, 1, 1}),
        {topk, 1, dim});
    const auto down_bf = mx::contiguous(mx::astype(ordered_down, mx::bfloat16));
    const auto shared0 = mx::zeros({1, dim}, mx::bfloat16);
    const auto residual0 = mx::zeros({1, hc, dim}, mx::bfloat16);
    const auto mix0 = mx::zeros({1, hc, hc});
    mx::eval({down_bf, shared0, residual0});
    const auto ordered = seg::indexed_sum_hc_post(down_bf, inv1, shared0, residual0, post1, mix0);
    require_true(ordered.has_value(), "mHC ordered indexed fusion unavailable");
    check_post(*ordered, residual0, "mHC indexed accumulation order");
    check_post(*ordered, hc_post_stock(seg::indexed_sum(down_bf, inv1, shared0), residual0, post1, mix0),
               "mHC indexed accumulation order against stock");

    auto strided = mx::transpose(synth_array({2, dim, hc}, mx::bfloat16, 491u, 0.75f), {0, 2, 1});
    mx::eval(strided);
    require_true(!strided.flags().row_contiguous, "mHC fixture must be strided");

    // 1 + 2^-8 lands on the BF16 midpoint. The indexed path must round there
    // before the post multiply and residual add.
    auto x = mx::full({2, dim}, 0x1p-8f, mx::bfloat16);
    auto post = mx::full({2, hc}, 1.5f, mx::float32);
    auto comb = mx::full({2, hc, hc}, 0x1p-10f, mx::float32);
    auto h = mx::ones({2, hc, dim}, mx::bfloat16);
    auto down = mx::zeros({2 * topk, 1, dim}, mx::bfloat16);
    down = mx::slice_update(down, mx::ones({1, 1, dim}, mx::bfloat16), {0, 0, 0}, {1, 1, dim});
    auto inv = mx::arange(2 * topk, mx::uint32);
    mx::eval({x, post, comb, h, down, inv});
    auto fused = seg::indexed_sum_hc_post(down, inv, x, h, post, comb);
    require_true(fused.has_value(), "mHC midpoint fusion unavailable");
    const auto sum = seg::indexed_sum(down, inv, x);
    check_post(*fused, hc_post_stock(sum, h, post, comb), "mHC indexed midpoint");
    check_post(hc_post(sum, h, post, comb), hc_post_stock(sum, h, post, comb), "mHC post midpoint");
    check_post(hc_post(x, strided, post, comb), hc_post_stock(x, strided, post, comb),
               "mHC strided post");
    require_true(!seg::indexed_sum_hc_post(down, inv, x, strided, post, comb),
                 "mHC strided residual must fall back");

    mx::set_default_device(mx::Device::cpu);
    try {
        check_post(hc_post(x, h, post, comb), hc_post_stock(x, h, post, comb), "mHC CPU post");
        require_true(!seg::indexed_sum_hc_post(down, inv, x, h, post, comb),
                     "mHC CPU indexed sum must fall back");
    } catch (...) {
        mx::set_default_device(mx::Device::gpu);
        throw;
    }
    mx::set_default_device(mx::Device::gpu);
    std::puts("mHC post and indexed post: all output bits match");
}

void test_hc_pre_norm_zero_ulp() {
    constexpr int dim = 5120;
    const float production_eps = Config::production_40().norm_eps;
    auto check_bits = [](const Array& actual, const Array& expected, const std::string& label) {
        require_true(actual.dtype() == expected.dtype() && actual.shape() == expected.shape(),
                     "hc_pre_norm dtype or shape mismatch: " + label);
        if (actual.size() == 0) {
            mx::eval({actual, expected});
            return;
        }
        require_true(compare_exact_bf16(actual, expected, label).equal, "hc_pre_norm bit mismatch: " + label);
    };
    auto check = [&](const Array& h, const Array& pre, const Array& weight, float eps, const std::string& label) {
        const auto fused = hc_pre_norm(h, pre, weight, eps);
        check_bits(fused, rms_norm_stock(hc_pre(h, pre), weight, eps), label + " old path");
        check_bits(fused, rms_norm_stock(hc_pre_stock(h, pre), weight, eps), label + " stock");
    };
    const auto gpu = mx::default_device();
    for (const int rows : {1, 2, 4, 7, 15, 16, 31, 32, 64}) {
        auto random_h = synth_array({rows, 4, dim}, mx::bfloat16, 715u, 2.0f);
        auto random_pre = synth_array({rows, 4}, mx::float32, 716u, 1.0f);
        auto random_weight = synth_array({dim}, mx::float32, 717u, 2.0f);

        // A unit term and a half-BF16-ULP term, plus large opposite terms.
        // Adjacent columns straddle the midpoint in the pre-mix.
        std::vector<float> stress_h(static_cast<size_t>(rows) * 4 * dim);
        for (int row = 0; row < rows; ++row) {
            const size_t base = static_cast<size_t>(row) * 4 * dim;
            for (int col = 0; col < dim; ++col) {
                const float sign = (row + col) % 2 ? -1.0f : 1.0f;
                stress_h[base + col] = (col % 7 == 0) ? 0x1p20f * sign : 0.0f;
                stress_h[base + dim + col] = -stress_h[base + col];
                stress_h[base + 2 * dim + col] = sign;
                stress_h[base + 3 * dim + col] = (1.0f + (col % 3 - 1) * 0x1p-7f) * sign;
            }
        }
        auto stress = Array(stress_h.data(), {rows, 4, dim}, mx::bfloat16);
        auto midpoint_pre = mx::broadcast_to(Array({1.0f, 1.0f, 1.0f, 0x1p-8f}), {rows, 4});
        auto zeros = mx::zeros({rows, 4, dim}, mx::bfloat16);
        auto extremes = synth_array({rows, 4, dim}, mx::bfloat16, 718u, 0x1p63f);
        auto tiny = synth_array({rows, 4, dim}, mx::bfloat16, 719u, 0x1p-70f);
        // The three unit-scale mix coefficients put the mean square near 1e-20.
        auto near_eps = synth_array({rows, 4, dim}, mx::bfloat16, 724u, 1e-10f);
        for (const auto pre_type : {mx::bfloat16, mx::float32}) {
            for (const auto weight_type : {mx::bfloat16, mx::float32}) {
                auto pre = mx::astype(random_pre, pre_type);
                auto weight = mx::astype(random_weight, weight_type);
                auto midpoint = mx::astype(midpoint_pre, pre_type);
                const std::string label = "R=" + std::to_string(rows) +
                    (pre_type == mx::bfloat16 ? " BF16 pre" : " FP32 pre") +
                    (weight_type == mx::bfloat16 ? " BF16 weight" : " FP32 weight");
                for (const auto& [eps, variant] : {std::pair{1e-6f, " eps=1e-6"},
                                                    std::pair{production_eps, " production eps"}}) {
                    const auto case_label = label + variant;
                    check(random_h, pre, weight, eps, case_label + " random");
                    check(stress, midpoint, weight, eps, case_label + " midpoint and cancellation");
                    check(zeros, pre, weight, eps, case_label + " zero");
                    check(extremes, pre, weight, eps, case_label + " large");
                    check(tiny, pre, weight, eps, case_label + " tiny");
                }
                check(near_eps, midpoint, weight, production_eps, label + " mean square near production eps");
            }
        }
    }
    check(synth_array({2, 4, 32}, mx::bfloat16, 720u, 1.0f),
          synth_array({2, 4}, mx::float32, 721u, 1.0f),
          mx::ones({32}, mx::bfloat16), production_eps, "hidden size fallback");
    const auto weight = synth_array({dim}, mx::bfloat16, 725u, 1.0f);
    check(mx::zeros({0, 4, dim}, mx::bfloat16), mx::zeros({0, 4}, mx::float32),
          weight, production_eps, "empty rows fallback");
    check(synth_array({2, 3, dim}, mx::bfloat16, 726u, 1.0f),
          synth_array({2, 3}, mx::float32, 727u, 1.0f), weight, production_eps, "three streams fallback");
    check(mx::slice(synth_array({8, 4, 2 * dim}, mx::bfloat16, 728u, 1.0f),
                    {1, 0, 1}, {8, 4, 2 * dim}, {2, 1, 2}),
          mx::slice(synth_array({8, 4}, mx::float32, 729u, 1.0f), {1, 0}, {8, 4}, {2, 1}),
          mx::slice(synth_array({2 * dim}, mx::bfloat16, 730u, 1.0f), mx::Shape{1}, {2 * dim}, {2}),
          production_eps, "strided views");
    check(mx::transpose(synth_array({4, dim, 4}, mx::bfloat16, 731u, 1.0f), {0, 2, 1}),
          mx::transpose(synth_array({4, 4}, mx::bfloat16, 732u, 1.0f), {1, 0}),
          weight, production_eps, "transposed views");

    const auto offset_bf = [](const mx::Shape& shape, int size, int offset, uint32_t seed) {
        auto buffer = synth_array({size + 3}, mx::bfloat16, seed, 1.0f);
        mx::eval(buffer);
        return mx::reshape(mx::slice(buffer, {offset}, {offset + size}), shape);
    };
    const auto pre_off = synth_array({3, 4}, mx::float32, 733u, 0.75f);
    for (int offset : {1, 2, 3}) {
        for (bool eager : {false, true}) {
            auto h_off = offset_bf({3, 4, dim}, 3 * 4 * dim, offset, 734u + offset);
            auto w_off = offset_bf({dim}, dim, offset, 740u + offset);
            const std::string label = "hc_pre_norm " + std::to_string(2 * offset) +
                                      "B slice " + (eager ? "eager" : "lazy");
            if (eager) {
                mx::eval({h_off, w_off});
                require_true(h_off.offset() == 2 * offset && w_off.offset() == 2 * offset,
                             label + " fixture lost byte offset");
            }
            check(h_off, pre_off, w_off, production_eps, label);
        }
    }

    mx::set_default_device(mx::Device::cpu);
    const auto cpu_h = synth_array({2, 4, dim}, mx::bfloat16, 722u, 1.0f);
    const auto cpu_pre = synth_array({2, 4}, mx::float32, 723u, 1.0f);
    const auto cpu_weight = mx::ones({dim}, mx::bfloat16);
    const auto cpu_stock = hc_pre_stock(cpu_h, cpu_pre);
    check_bits(hc_pre(cpu_h, cpu_pre), cpu_stock, "CPU pre-mix fallback");
    check_bits(hc_pre_norm(cpu_h, cpu_pre, cpu_weight, production_eps),
               rms_norm_stock(cpu_stock, cpu_weight, production_eps), "CPU pre-mix and RMSNorm fallback");
    mx::set_default_device(gpu);
    std::puts("hc_pre_norm: all BF16 output bits match");
}

void test_hc_mixes_zero_ulp() {
    const Config cfg = Config::production_40();
    const int hc = cfg.hc_mult;
    const int dim = cfg.hidden_size;
    const int mixes = (2 + hc) * hc;
    const auto fn = synth_array({mixes, hc * dim}, mx::float32, 1101u, 0.1f);
    const auto sc = synth_array({3}, mx::float32, 1102u, 0.4f);
    const auto bs = synth_array({mixes}, mx::float32, 1103u, 0.2f);
    const auto h = synth_array({128, hc, dim}, mx::bfloat16, 1104u, 0.5f);
    const auto projections = synth_array({128, 2 * mixes}, mx::float32, 1107u, 24.0f);
    const auto inv_norms = synth_array({128}, mx::float32, 1108u, 3.0f);
    const auto strided_sc = mx::slice(synth_array({6}, mx::float32, 1109u, 0.4f), {1}, {6}, {2});
    const auto strided_bs = mx::slice(synth_array({2 * mixes}, mx::float32, 1110u, 8.0f),
                                      {1}, {2 * mixes}, {2});
    auto check = [](const HcMixes& actual, const HcMixes& expected, const std::string& label) {
        require_true(compare_exact_f32(actual.pre, expected.pre, label + " pre").equal &&
                     compare_exact_f32(actual.post, expected.post, label + " post").equal &&
                     compare_exact_f32(actual.comb, expected.comb, label + " comb").equal,
                     "hc_mixes bit mismatch: " + label);
    };
    const auto check_sinkhorn = [&](const Array& proj, const Array& inv_norm,
                                    const Array& scale, const Array& base, const Config& config,
                                    const std::string& label) {
        const int rows = proj.shape(0);
        check(hc_split_sinkhorn(proj, inv_norm, scale, base, rows, config),
              hc_split_sinkhorn_scalar(proj, inv_norm, scale, base, rows, config), label);
    };
    for (int rows : {0, 1, 2, 4, 7, 8, 15, 16, 31, 32, 64}) {
        const auto x = mx::slice(h, {0, 0, 0}, {rows, hc, dim});
        const auto label = "R=" + std::to_string(rows);
        check_sinkhorn(mx::contiguous(mx::slice(projections, {0, 0}, {rows, mixes})),
                       mx::slice(inv_norms, {0}, {rows}), sc, bs, cfg, label + " Sinkhorn contiguous");
        check_sinkhorn(mx::slice(projections, {0, 1}, {2 * rows, 2 * mixes}, {2, 2}),
                       mx::slice(inv_norms, {0}, {2 * rows}, {2}), strided_sc, strided_bs, cfg,
                       label + " Sinkhorn strided");
        const auto actual = hc_mixes(x, fn, sc, bs, cfg, true);
        require_true(actual.pre.shape() == mx::Shape{rows, hc} &&
                     actual.post.shape() == mx::Shape{rows, hc} &&
                     actual.comb.shape() == mx::Shape{rows, hc, hc}, "hc_mixes output shape: " + label);
        check(actual, hc_mixes_stock(x, fn, sc, bs, cfg), label);
        if (rows == 0) continue;
        const auto strided = mx::slice(h, {0, 0, 0}, {2 * rows, hc, dim}, {2, 1, 1});
        check(hc_mixes(strided, fn, sc, bs, cfg, true),
              hc_mixes_stock(mx::contiguous(strided), fn, sc, bs, cfg), label + " strided");
    }

    // A 96 KiB projection also exercises MLX's device input address space.
    constexpr int wide_rows = 1024;
    check_sinkhorn(synth_array({wide_rows, mixes}, mx::float32, 1111u, 24.0f),
                   synth_array({wide_rows}, mx::float32, 1112u, 3.0f), sc, bs, cfg, "R=1024 Sinkhorn");

    Config three_streams = cfg;
    three_streams.hc_mult = 3;
    const int three_mixes = (2 + three_streams.hc_mult) * three_streams.hc_mult;
    check_sinkhorn(mx::slice(projections, {0, 0}, {4, three_mixes}),
                   mx::slice(inv_norms, {0}, {4}), sc, mx::slice(bs, {0}, {three_mixes}),
                   three_streams, "three-stream Sinkhorn fallback");

    // Combined hc_mixes_and_pre_norm parity across widths, dtypes, and byte-offset slices.
    const auto pre_in_all = synth_array({64, hc}, mx::float32, 1120u, 0.5f);
    const auto nw_bf16 = synth_array({dim}, mx::bfloat16, 1121u, 1.0f);
    const auto nw_f32 = synth_array({dim}, mx::float32, 1122u, 1.0f);
    for (int rows : {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 32, 64}) {
        const auto x = mx::slice(h, {0, 0, 0}, {rows, hc, dim});
        const auto pre_r = mx::slice(pre_in_all, {0, 0}, {rows, hc});
        const auto exp_mix = hc_mixes_stock(x, fn, sc, bs, cfg);
        for (const bool use_bf16_w : {true, false}) {
            const auto& nw = use_bf16_w ? nw_bf16 : nw_f32;
            const auto pre_in = use_bf16_w ? pre_r : mx::astype(pre_r, mx::bfloat16);
            const auto label = "hc_mixes_and_pre_norm R=" + std::to_string(rows) +
                               (use_bf16_w ? " BF16w" : " FP32w");
            const auto combined = hc_mixes_and_pre_norm(x, fn, sc, bs, pre_in, nw, cfg, true);
            if (rows >= 1) {
                const size_t expected_siblings = (rows <= 16) ? 1u : 3u;
                require_true(combined.x_norm.has_primitive() &&
                                 std::string_view(combined.x_norm.primitive().name()) == "CustomKernel" &&
                                 combined.x_norm.siblings().size() == expected_siblings,
                             label + " must dispatch fused CustomKernel");
            }
            check(combined.mix, exp_mix, label);
            if (rows == 0) {
                require_true(combined.x_norm.shape() == mx::Shape{0, dim}, label + " empty shape");
                mx::eval(combined.x_norm);
            } else {
                const auto exp_pn = rms_norm_stock(hc_pre_stock(x, pre_in), nw, cfg.norm_eps);
                require_true(compare_exact_bf16(combined.x_norm, exp_pn, label + " x_norm").equal,
                             label + " x_norm mismatch");
            }
        }
    }

    // packed_bfloat4 / packed_float4 alignment safety on 2B/4B/6B offset slices.
    const auto offset_slice = [](const mx::Shape& shape, mx::Dtype dtype, int size, int offset, uint32_t seed) {
        auto buffer = synth_array({size + 3}, dtype, seed, 0.5f);
        mx::eval(buffer);
        return mx::reshape(mx::slice(buffer, {offset}, {offset + size}), shape);
    };
    for (int rows : {1, 3, 7}) {
        const auto pre_r = synth_array({rows, hc}, mx::float32, 1130u + rows, 0.5f);
        for (int offset : {1, 2, 3}) {
            for (bool eager : {false, true}) {
                auto x_off = offset_slice({rows, hc, dim}, mx::bfloat16, rows * hc * dim, offset, 1140u + offset);
                auto fn_off = offset_slice({mixes, hc * dim}, mx::float32, mixes * hc * dim, offset, 1150u + offset);
                auto nw_off = offset_slice({dim}, mx::bfloat16, dim, offset, 1160u + offset);
                const std::string label = "hc_mixes R=" + std::to_string(rows) + " off=" +
                                          std::to_string(offset) + (eager ? " eager" : " lazy");
                if (eager) {
                    mx::eval({x_off, fn_off, nw_off});
                    require_true(x_off.offset() == 2 * offset && fn_off.offset() == 4 * offset &&
                                 nw_off.offset() == 2 * offset, label + " fixture lost byte offset");
                }
                const auto mix_res = hc_mixes(x_off, fn_off, sc, bs, cfg, true);
                const auto combined = hc_mixes_and_pre_norm(x_off, fn_off, sc, bs, pre_r, nw_off, cfg, true);
                const auto exp_mix = hc_mixes_stock(x_off, fn_off, sc, bs, cfg);
                const auto exp_pn = rms_norm_stock(hc_pre_stock(x_off, pre_r), nw_off, cfg.norm_eps);
                check(mix_res, exp_mix, label);
                check(combined.mix, exp_mix, label + " combined");
                require_true(compare_exact_bf16(combined.x_norm, exp_pn, label + " combined x_norm").equal,
                             label + " combined x_norm mismatch");
            }
        }
    }

    // Invalid input shapes must throw std::invalid_argument, and FP32 x must fall back to stock at 0 ULP.
    const auto expect_invalid = [](auto&& fn_call, const std::string& label) {
        bool threw = false;
        try {
            (void)fn_call();
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require_true(threw, label + " must throw std::invalid_argument");
    };
    const auto x2 = mx::slice(h, {0, 0, 0}, {2, hc, dim});
    const auto pre2 = mx::slice(pre_in_all, {0, 0}, {2, hc});
    const auto fn_short = mx::slice(fn, {0, 0}, {mixes - 1, hc * dim});
    const auto fn_transposed = mx::transpose(fn);
    const auto sc_short = mx::slice(sc, {0}, {2});
    const auto bs_short = mx::slice(bs, {0}, {mixes - 1});
    const auto x_rank2 = mx::reshape(x2, {2, hc * dim});
    expect_invalid([&]() { return hc_mixes(x2, fn_short, sc, bs, cfg, true); }, "hc_mixes short hc_fn");
    expect_invalid([&]() { return hc_mixes(x2, fn_transposed, sc, bs, cfg, true); }, "hc_mixes transposed hc_fn");
    expect_invalid([&]() { return hc_mixes(x2, fn, sc_short, bs, cfg, true); }, "hc_mixes short hc_scale");
    expect_invalid([&]() { return hc_mixes(x2, fn, sc, bs_short, cfg, true); }, "hc_mixes short hc_base");
    expect_invalid([&]() { return hc_mixes(x_rank2, fn, sc, bs, cfg, true); }, "hc_mixes rank-2 x");
    expect_invalid([&]() { return hc_mixes_and_pre_norm(x2, fn_short, sc, bs, pre2, nw_bf16, cfg, true); },
                   "hc_mixes_and_pre_norm short hc_fn");
    expect_invalid([&]() { return hc_mixes_and_pre_norm(x2, fn_transposed, sc, bs, pre2, nw_bf16, cfg, true); },
                   "hc_mixes_and_pre_norm transposed hc_fn");
    expect_invalid([&]() { return hc_mixes_and_pre_norm(x2, fn, sc_short, bs, pre2, nw_bf16, cfg, true); },
                   "hc_mixes_and_pre_norm short hc_scale");
    expect_invalid([&]() { return hc_mixes_and_pre_norm(x2, fn, sc, bs_short, pre2, nw_bf16, cfg, true); },
                   "hc_mixes_and_pre_norm short hc_base");
    expect_invalid([&]() { return hc_mixes_and_pre_norm(x_rank2, fn, sc, bs, pre2, nw_bf16, cfg, true); },
                   "hc_mixes_and_pre_norm rank-2 x");

    const auto x_f32 = synth_array({2, hc, dim}, mx::float32, 1170u, 0.5f);
    const auto exp_f32_mix = hc_mixes_stock(x_f32, fn, sc, bs, cfg);
    check(hc_mixes(x_f32, fn, sc, bs, cfg, true), exp_f32_mix, "hc_mixes FP32 x fallback");
    const auto comb_f32 = hc_mixes_and_pre_norm(x_f32, fn, sc, bs, pre2, nw_bf16, cfg, true);
    check(comb_f32.mix, exp_f32_mix, "hc_mixes_and_pre_norm FP32 x fallback");

    const auto gpu = mx::default_device();
    mx::set_default_device(mx::Device::cpu);
    try {
        const auto cpu_h = synth_array({4, hc, dim}, mx::bfloat16, 1105u, 0.5f);
        const auto cpu_x = mx::slice(cpu_h, {0, 0, 0}, {4, hc, dim}, {2, 1, 1});
        const auto cpu_pre = synth_array({2, hc}, mx::float32, 1125u, 0.5f);
        auto cpu = hc_mixes(cpu_x, fn, sc, bs, cfg, true);
        check(cpu, hc_mixes_stock(mx::contiguous(cpu_x), fn, sc, bs, cfg), "production CPU and strided");
        auto cpu_comb = hc_mixes_and_pre_norm(cpu_x, fn, sc, bs, cpu_pre, nw_bf16, cfg, true);
        check(cpu_comb.mix, cpu, "production CPU combined mix");
        require_true(compare_exact_bf16(cpu_comb.x_norm,
                                        rms_norm_stock(hc_pre_stock(cpu_x, cpu_pre), nw_bf16, cfg.norm_eps),
                                        "production CPU combined x_norm").equal,
                     "production CPU combined x_norm mismatch");
        mx::eval({cpu.pre, cpu.post, cpu.comb, cpu_comb.x_norm});

        mx::set_default_device(gpu);
        const auto metal = hc_mixes(cpu_x, fn, sc, bs, cfg, true);
        require_true(mx::allclose(cpu.pre, metal.pre, 1e-5f, 1e-6f).item<bool>(), "CPU/GPU pre mix tolerance");
        require_true(mx::allclose(cpu.post, metal.post, 1e-5f, 1e-6f).item<bool>(), "CPU/GPU post mix tolerance");
        require_true(mx::allclose(cpu.comb, metal.comb, 1e-5f, 1e-6f).item<bool>(), "CPU/GPU comb mix tolerance");
    } catch (...) {
        mx::set_default_device(gpu);
        throw;
    }
    std::puts("hc_mixes: scalar bit parity and CPU/GPU tolerance passed");
}

void bench_hc_pre_norm() {
    constexpr int calls = 81;
    constexpr int dim = 5120;
    constexpr float eps = 1e-6f;
    constexpr int pairs = 10;
    for (const int rows : {1, 4, 16, 32}) {
        std::vector<Array> inputs, mixes, weights;
        for (int i = 0; i < calls; ++i) {
            inputs.push_back(synth_array({rows, 4, dim}, mx::bfloat16, 724u + i, 1.0f));
            mixes.push_back(synth_array({rows, 4}, mx::float32, 805u + i, 0.5f));
            weights.push_back(synth_array({dim}, mx::bfloat16, 886u + i, 1.0f));
        }
        mx::eval(inputs);
        mx::eval(mixes);
        mx::eval(weights);

        auto measure = [&](bool fused) {
            std::vector<Array> outputs;
            outputs.reserve(calls);
            mx::synchronize();
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < calls; ++i) {
                outputs.push_back(fused ? hc_pre_norm(inputs[i], mixes[i], weights[i], eps)
                                        : rms_norm_stock(hc_pre(inputs[i], mixes[i]), weights[i], eps));
            }
            mx::eval(outputs);
            mx::synchronize();
            return std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
        };
        for (int i = 0; i < 3; ++i) {
            measure(false);
            measure(true);
        }
        std::array<double, pairs> stock_ms, fused_ms;
        for (int i = 0; i < pairs; ++i) {
            if (i % 2 == 0) {
                stock_ms[i] = measure(false);
                fused_ms[i] = measure(true);
            } else {
                fused_ms[i] = measure(true);
                stock_ms[i] = measure(false);
            }
            std::printf("R=%d %s sample=%d stock=%.4f fused=%.4f ms/81 calls\n",
                        rows, i % 2 == 0 ? "AB" : "BA", i + 1, stock_ms[i], fused_ms[i]);
        }
        std::sort(stock_ms.begin(), stock_ms.end());
        std::sort(fused_ms.begin(), fused_ms.end());
        const double stock = (stock_ms[pairs / 2 - 1] + stock_ms[pairs / 2]) * 0.5;
        const double fused = (fused_ms[pairs / 2 - 1] + fused_ms[pairs / 2]) * 0.5;
        std::printf("R=%d median stock=%.4f fused=%.4f ms/81 calls\n", rows, stock, fused);
    }
}

void check_decode_fusion(const Array& actual, const Array& stock, bool fused, const std::string& label) {
    require_true(actual.dtype() == stock.dtype() && actual.shape() == stock.shape(), label + " metadata");
    const bool is_kernel = actual.has_primitive() &&
        std::string_view(actual.primitive().name()) == "CustomKernel";
    require_true(is_kernel == fused, label + " dispatch");
    if (actual.size() != 0) {
        const auto diff = actual.dtype() == mx::bfloat16
            ? compare_exact_bf16(actual, stock, label) : compare_exact_f32(actual, stock, label);
        require_true(diff.equal, label);
    }
}

Array offset_bf16(const mx::Shape& shape, int offset, uint32_t seed, float scale, bool evaluate) {
    const int size = std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<int>{});
    auto padded = synth_array({size + offset}, mx::bfloat16, seed, scale);
    auto view = mx::reshape(mx::slice(padded, mx::Shape{offset}, {size + offset}), shape);
    if (evaluate) {
        mx::eval(view);
        require_true(view.offset() == offset * static_cast<int>(sizeof(mx::bfloat16_t)),
                     "BF16 view byte offset");
    }
    return view;
}

void test_rms_norm_zero_ulp() {
    const auto check = [](const Array& x, const Array& weight, float eps, bool fused, const std::string& label) {
        check_decode_fusion(rms_norm(x, weight, eps), rms_norm_stock(x, weight, eps), fused, label);
    };
    for (const int dim : {128, 512, 1280, 1536, 5120}) {
        for (const int rows : {0, 1, 4, 16, 32}) {
            for (const auto& shape : {mx::Shape{rows, dim}, mx::Shape{rows, 3, dim}}) {
                for (const float eps : {1e-20f, 1e-6f}) {
                    const std::string label = "RMSNorm D=" + std::to_string(dim) +
                        " N=" + std::to_string(rows) + " rank=" + std::to_string(shape.size()) +
                        (eps == 1e-20f ? " eps=1e-20" : " eps=1e-6");
                    for (const auto dtype : {mx::bfloat16, mx::float32}) {
                        const auto x = synth_array(shape, mx::bfloat16, 711u, std::sqrt(eps));
                        const auto w = synth_array({dim}, dtype, 712u, 2.0f);
                        check(x, w, eps, rows != 0, label);
                    }
                }
            }
        }
        for (const int offset : {1, 2, 3}) {
            for (const bool evaluate : {false, true}) {
                const auto x = offset_bf16({4, 3, dim}, offset, 713u, 3.0f, evaluate);
                const auto w = offset_bf16({dim}, offset, 714u, 2.0f, evaluate);
                check(x, w, 1e-20f, true, "RMSNorm BF16 offset " + std::to_string(offset * 2));
            }
        }
        for (const bool evaluate : {false, true}) {
            auto x = mx::transpose(synth_array({dim, 4}, mx::bfloat16, 715u, 3.0f));
            if (evaluate) mx::eval(x);
            check(x, synth_array({dim}, mx::float32, 716u, 2.0f), 1e-6f, false, "RMSNorm transpose");
        }
    }
    check(synth_array({2, 129}, mx::bfloat16, 717u, 1.0f),
          mx::ones({129}, mx::bfloat16), 1e-20f, false, "RMSNorm width fallback");
    check(synth_array({2, 128}, mx::float32, 718u, 1.0f),
          mx::ones({1, 128}, mx::bfloat16), 1e-20f, false, "RMSNorm dtype and weight rank fallback");
    const auto gpu = mx::default_device();
    mx::set_default_device(mx::Device::cpu);
    check(synth_array({2, 128}, mx::bfloat16, 719u, 1.0f),
          mx::ones({128}, mx::bfloat16), 1e-20f, false, "RMSNorm CPU fallback");
    mx::set_default_device(gpu);
    std::puts("RMSNorm: all output bits match");
}

void test_swiglu_clamped_zero_ulp() {
    const auto check = [](const Array& gate, const Array& up, float limit, mx::Dtype dtype, bool fused) {
        check_decode_fusion(swiglu_clamped_bf16(gate, up, limit, dtype),
                            mx::astype(swiglu_clamped(gate, up, limit), dtype), fused, "clamped SwiGLU");
    };
    // The values immediately on either side of +/-10 in BF16 exercise both clamp edges.
    constexpr std::array values{-0x1.fep127f, -128.0f, -10.0625f, -10.0f, -9.9375f, -1.0f, -0.0f, 0.0f,
                                0x1p-126f, 1.0f, 9.9375f, 10.0f, 10.0625f, 128.0f, 0x1.fep127f, 0.5f};
    constexpr int dim = static_cast<int>(values.size());
    std::array<float, dim * dim> gate_data, up_data;
    for (int i = 0; i < dim; ++i) {
        for (int j = 0; j < dim; ++j) {
            gate_data[i * dim + j] = values[i];
            up_data[i * dim + j] = values[j];
        }
    }
    const Array gate(gate_data.data(), {dim, dim}, mx::bfloat16);
    const Array up(up_data.data(), {dim, dim}, mx::bfloat16);
    for (const auto limit : {0.0f, 2.125f, 10.0f}) check(gate, up, limit, mx::bfloat16, true);
    for (const int offset : {1, 2, 3}) {
        for (const bool evaluate : {false, true}) {
            check(offset_bf16({4, 2304}, offset, 720u, 16.0f, evaluate),
                  offset_bf16({4, 2304}, 4 - offset, 721u, 16.0f, evaluate), 10.0f, mx::bfloat16, true);
        }
    }
    check(mx::transpose(gate), up, 10.0f, mx::bfloat16, true);
    check(mx::zeros({0, dim}, mx::bfloat16), mx::zeros({0, dim}, mx::bfloat16), 10.0f, mx::bfloat16, false);
    check(mx::astype(gate, mx::float32), up, 10.0f, mx::bfloat16, false);
    check(gate, up, 10.0f, mx::float32, false);
    const auto gpu = mx::default_device();
    mx::set_default_device(mx::Device::cpu);
    check(gate, up, 10.0f, mx::bfloat16, false);
    mx::set_default_device(gpu);
    std::puts("clamped SwiGLU: all output bits match");
}

void test_layer_rope_constants_zero_ulp() {
    const auto cfg = Config::production_40();
    const rope::LayerInvFreqs freqs(cfg);
    const std::vector<int> starts{0, 127, 65536, cfg.max_position_embeddings - 1};
    const Array positions(starts.data(), {4}, mx::int32);
    const auto x = synth_array({4, 3, cfg.head_dim}, mx::bfloat16, 722u, 1.0f);
    for (const int layer : {0, 2, 20, 39}) {
        const auto baseline = rope::layer_inv_freqs_gpu(cfg, layer);
        const auto& shared = freqs.for_ratio(cfg.compress_ratio(layer));
        require_true(compare_exact_f32(baseline, shared, "RoPE frequencies").equal, "RoPE frequencies");
        for (const bool inverse : {false, true}) {
            const auto actual = rope::apply_partial_traditional_gpu(x, shared, positions, cfg.rope_head_dim, inverse);
            const auto stock = rope::apply_partial_traditional_gpu(
                x, baseline, Array(starts.data(), {4}, mx::int32), cfg.rope_head_dim, inverse);
            require_true(compare_exact_bf16(actual, stock, "RoPE positions").equal, "RoPE positions");
        }
    }
}

void test_woa_input_zero_ulp() {
    const auto cfg = Config::production_40();
    const rope::LayerInvFreqs freqs(cfg);
    const auto& inv_freqs = freqs.for_ratio(2);
    const auto check = [&](int rows, int heads, int dim, int groups, int rope_dim, int gs, bool edge) {
        auto x = synth_array({rows, heads, dim}, mx::bfloat16, 917u, 4.0f);
        if (edge) {
            const std::vector<uint16_t> bits{
                0x0000, 0x8000, 0x0001, 0x807f, 0x0080, 0x3f80, 0x3f90, 0x437f,
                0x7f7f, 0xff7f, 0x7f80, 0xff80, 0x7fc1, 0xffc1, 0x7f81, 0x3a03};
            const auto edges = mx::view(Array(bits.data(), {static_cast<int>(bits.size())}, mx::uint16),
                                        mx::bfloat16);
            const auto start = mx::full({rows, heads}, dim - rope_dim - 8, mx::int32);
            const auto cols = mx::add(mx::expand_dims(start, -1), mx::arange(16, mx::int32));
            x = mx::put_along_axis(x, cols, mx::broadcast_to(edges, {rows, heads, 16}), -1);
        }
        std::vector<int32_t> positions;
        positions.reserve(static_cast<size_t>(rows));
        for (int row = 0; row < rows; ++row) {
            positions.push_back(row % 2 == 0 ? row / 2 : cfg.max_position_embeddings - 1 - row / 2);
        }
        const Array pos(positions.data(), {rows}, mx::int32);
        const int width = heads / groups * dim;
        const auto rotated = rope::apply_partial_traditional_gpu(x, inv_freqs, pos, rope_dim, true);
        const auto expected = mx::transpose(
            quant::act_quant_bf16_gpu(mx::reshape(rotated, {rows, groups, width}), gs), {1, 0, 2});
        const auto actual = woa_input_gpu(x, inv_freqs, pos, groups, rope_dim, gs);
        const auto label = "wo_a input N=" + std::to_string(rows) + " heads=" + std::to_string(heads)
            + " D=" + std::to_string(dim) + " G=" + std::to_string(groups) + " GS=" + std::to_string(gs);
        require_true(compare_exact_bf16(actual, expected, label).equal, label);
        std::printf("%s: 0 ULP\n", label.c_str());
    };
    for (const int rows : {1, 7, 16, 64, 512, 1024, 2048, 2049}) {
        check(rows, cfg.num_heads, cfg.head_dim, cfg.o_groups, cfg.rope_head_dim, 32, false);
    }
    for (const int gs : {1, 7, 16, 32, 64, 96, 128}) {
        check(7, 8, 64, 2, 32, gs, true);
        check(13, 6, 42, 3, 10, gs, true);
    }
}

void test_woa_input_lanes_zero_ulp() {
    struct ScopedEnvVar {
        const char* key;
        std::optional<std::string> prev;
        ScopedEnvVar(const char* k, const char* v) : key(k) {
            if (const char* cur = std::getenv(k)) prev = std::string(cur);
            setenv(k, v, 1);
        }
        ~ScopedEnvVar() {
            if (prev) setenv(key, prev->c_str(), 1);
            else unsetenv(key);
        }
    };

    auto assert_memcmp_equal = [](const Array& a_in, const Array& b_in, const std::string& label) {
        Array a = mx::contiguous(a_in);
        Array b = mx::contiguous(b_in);
        mx::eval(a, b);
        mx::synchronize();
        require_true(a.shape() == b.shape() && a.dtype() == b.dtype() && a.nbytes() == b.nbytes(),
                     label + " shape or dtype mismatch");
        require_true(std::memcmp(a.data<uint8_t>(), b.data<uint8_t>(), a.nbytes()) == 0,
                     label + " memcmp mismatch");
    };

    const auto cfg = Config::production_40();
    const rope::LayerInvFreqs freqs(cfg);
    const auto& inv_freqs = freqs.for_ratio(2);

    // 1. W=2, 3, 4 equal, ragged, and inactive zero-length lane cohorts via assemble_prefill_cohort_woa_input.
    struct Case {
        std::string label;
        std::vector<int> lane_lengths;
        std::vector<int> start_positions;
        int heads;
        int head_dim;
        int o_groups;
        int rope_dim;
        int gs;
    };
    const std::vector<Case> cases{
        {"woa_lanes W=2 equal vec", {16, 16}, {0, 1024}, cfg.num_heads, cfg.head_dim, cfg.o_groups, cfg.rope_head_dim, 32},
        {"woa_lanes W=3 ragged vec", {13, 29, 7}, {512, 4096, 131072}, cfg.num_heads, cfg.head_dim, cfg.o_groups, cfg.rope_head_dim, 32},
        {"woa_lanes W=4 ragged vec", {17, 33, 5, 19}, {100, 2000, 9000, 50000}, cfg.num_heads, cfg.head_dim, cfg.o_groups, cfg.rope_head_dim, 32},
        {"woa_lanes W=3 with inactive zero lane", {11, 0, 17, 9}, {300, 0, 700, 1500}, cfg.num_heads, cfg.head_dim, cfg.o_groups, cfg.rope_head_dim, 32},
        {"woa_lanes W=4 scalar gs=16", {5, 9, 3, 7}, {10, 200, 3000, 40000}, 8, 64, 2, 32, 16},
        {"woa_lanes W=3 scalar non-div32", {7, 4, 11}, {1, 99, 1234}, 6, 42, 3, 10, 16},
    };
    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const auto& c = cases[ci];
        Config local_cfg = cfg;
        local_cfg.num_heads = c.heads;
        local_cfg.head_dim = c.head_dim;
        local_cfg.o_groups = c.o_groups;
        local_cfg.rope_head_dim = c.rope_dim;
        local_cfg.swa_main_group_size = c.gs;
        std::vector<Array> parts;
        int total_rows = 0;
        for (size_t i = 0; i < c.lane_lengths.size(); ++i) {
            if (c.lane_lengths[i] <= 0) continue;
            total_rows += c.lane_lengths[i];
            parts.push_back(synth_array({c.lane_lengths[i], c.heads, c.head_dim}, mx::bfloat16,
                                        1700u + static_cast<uint32_t>(ci * 10u + i), 3.0f));
        }
        mx::eval(parts);

        Array expected(0.0f);
        {
            ScopedEnvVar off("VESPERFORGE_DSV41_WOA_LANES", "0");
            const uint64_t lanes_before = woa_input_lanes_calls;
            expected = assemble_prefill_cohort_woa_input(
                parts, PrefillOutput::raw, local_cfg, c.lane_lengths, c.start_positions, inv_freqs, total_rows);
            mx::eval(expected);
            mx::synchronize();
            require_true(woa_input_lanes_calls == lanes_before, c.label + " ENV=0 must not dispatch woa_input_lanes");
        }
        {
            ScopedEnvVar on("VESPERFORGE_DSV41_WOA_LANES", "1");
            const uint64_t lanes_before = woa_input_lanes_calls;
            const uint64_t total_before = woa_input_calls;
            Array actual = assemble_prefill_cohort_woa_input(
                parts, PrefillOutput::raw, local_cfg, c.lane_lengths, c.start_positions, inv_freqs, total_rows);
            mx::eval(actual);
            mx::synchronize();
            require_true(woa_input_lanes_calls == lanes_before + 1, c.label + " must dispatch woa_input_lanes");
            require_true(woa_input_calls == total_before + 1, c.label + " must increment woa_input_calls");
            assert_memcmp_equal(actual, expected, c.label);
        }
    }

    // 2. True 4B 1D flat slice alignment regression: offset() == 4u && uintptr_t % 16 == 4u.
    {
        const std::vector<int> lens{9, 13, 7, 11};
        const std::vector<int> starts{100, 500, 900, 1300};
        const int total_rows = 40;
        std::vector<Array> parts_off4;
        std::vector<Array> parts_aligned;
        for (size_t i = 0; i < lens.size(); ++i) {
            const int elems = lens[i] * cfg.num_heads * cfg.head_dim;
            Array flat = synth_array({elems + 2}, mx::bfloat16, 1800u + static_cast<uint32_t>(i), 2.5f);
            mx::eval(flat);
            Array off4 = mx::reshape(mx::slice(flat, {2}, {2 + elems}), {lens[i], cfg.num_heads, cfg.head_dim});
            mx::eval(off4);
            require_true(off4.flags().row_contiguous && off4.offset() == 4u &&
                             (reinterpret_cast<uintptr_t>(off4.data<mx::bfloat16_t>()) % 16u) == 4u,
                         "woa_lanes 4B 1D flat slice must satisfy row_contiguous && offset()==4u && ptr%16==4u");
            Array aligned = mx::contiguous(off4);
            mx::eval(aligned);
            parts_off4.push_back(std::move(off4));
            parts_aligned.push_back(std::move(aligned));
        }
        Array expected(0.0f);
        {
            ScopedEnvVar off("VESPERFORGE_DSV41_WOA_LANES", "0");
            expected = assemble_prefill_cohort_woa_input(
                parts_aligned, PrefillOutput::raw, cfg, lens, starts, inv_freqs, total_rows);
            mx::eval(expected);
            mx::synchronize();
        }
        {
            ScopedEnvVar on("VESPERFORGE_DSV41_WOA_LANES", "1");
            const uint64_t before = woa_input_lanes_calls;
            Array actual = assemble_prefill_cohort_woa_input(
                parts_off4, PrefillOutput::raw, cfg, lens, starts, inv_freqs, total_rows);
            mx::eval(actual);
            mx::synchronize();
            require_true(woa_input_lanes_calls == before + 1, "woa_lanes 4B slice must hit woa_input_lanes_gpu");
            assert_memcmp_equal(actual, expected, "woa_lanes 4B 1D slice 0-ULP");
        }
    }

    // 3. Cross-lane qNaN / +/-Inf / -0.0 / subnormal isolation: poison Lane 1, verify Lanes 0, 2, 3 are 0-ULP.
    {
        const std::vector<int> lens{6, 8, 5, 7};
        const std::vector<int> starts{256, 1024, 2048, 4096};
        const int total_rows = 26;
        std::vector<Array> clean_parts;
        for (size_t i = 0; i < lens.size(); ++i) {
            clean_parts.push_back(synth_array({lens[i], cfg.num_heads, cfg.head_dim}, mx::bfloat16,
                                              1850u + static_cast<uint32_t>(i), 2.0f));
        }
        mx::eval(clean_parts);

        std::vector<Array> poisoned_parts = clean_parts;
        const size_t lane1_elems = static_cast<size_t>(lens[1]) * cfg.num_heads * cfg.head_dim;
        std::vector<uint16_t> poison_bits(lane1_elems);
        const std::array<uint16_t, 5> specials{0x7fc1u, 0x7f80u, 0xff80u, 0x8000u, 0x0001u};
        for (size_t k = 0; k < lane1_elems; ++k) poison_bits[k] = specials[k % specials.size()];
        poisoned_parts[1] = Array(reinterpret_cast<const mx::bfloat16_t*>(poison_bits.data()),
                                  {lens[1], cfg.num_heads, cfg.head_dim}, mx::bfloat16);
        mx::eval(poisoned_parts[1]);
        mx::synchronize();
        const uint16_t* rd = poisoned_parts[1].data<uint16_t>();
        require_true(rd[0] == 0x7fc1u && rd[1] == 0x7f80u && rd[2] == 0xff80u &&
                         rd[3] == 0x8000u && rd[4] == 0x0001u,
                     "woa_lanes Lane 1 poison bit readback failed");

        ScopedEnvVar on("VESPERFORGE_DSV41_WOA_LANES", "1");
        Array clean_out = assemble_prefill_cohort_woa_input(
            clean_parts, PrefillOutput::raw, cfg, lens, starts, inv_freqs, total_rows);
        Array poisoned_out = assemble_prefill_cohort_woa_input(
            poisoned_parts, PrefillOutput::raw, cfg, lens, starts, inv_freqs, total_rows);
        mx::eval(clean_out, poisoned_out);
        mx::synchronize();

        const int dim = (cfg.num_heads / cfg.o_groups) * cfg.head_dim;
        const auto check_clean_slice = [&](int row_begin, int row_end, const std::string& tag) {
            Array a = mx::slice(clean_out, {0, row_begin, 0}, {cfg.o_groups, row_end, dim});
            Array b = mx::slice(poisoned_out, {0, row_begin, 0}, {cfg.o_groups, row_end, dim});
            assert_memcmp_equal(a, b, tag);
        };
        check_clean_slice(0, lens[0], "woa_lanes Lane 0 isolated from Lane 1 poison");
        check_clean_slice(lens[0] + lens[1], total_rows, "woa_lanes Lanes 2..3 isolated from Lane 1 poison");
    }

    // 4. CPU ScopedDevice fallback (0-ULP vs GPU reference, +0 GPU counters) and negative guards.
    {
        const std::vector<int> lens{5, 7, 4};
        const std::vector<int> starts{11, 222, 3333};
        std::vector<Array> parts;
        for (size_t i = 0; i < lens.size(); ++i) {
            parts.push_back(synth_array({lens[i], 8, 64}, mx::bfloat16, 1900u + static_cast<uint32_t>(i), 2.0f));
        }
        mx::eval(parts);
        Array gpu_ref = woa_input_lanes_gpu(parts, inv_freqs, lens, starts, 2, 32, 32);
        mx::eval(gpu_ref);
        mx::synchronize();

        const uint64_t lanes_before = woa_input_lanes_calls;
        const uint64_t total_before = woa_input_calls;
        Array cpu_out(0.0f);
        {
            struct ScopedDeviceGuard {
                mx::Device prev = mx::default_device();
                explicit ScopedDeviceGuard(mx::Device d) { mx::set_default_device(d); }
                ~ScopedDeviceGuard() { mx::set_default_device(prev); }
            } cpu_dev(mx::Device::cpu);
            cpu_out = woa_input_lanes_gpu(parts, inv_freqs, lens, starts, 2, 32, 32);
            mx::eval(cpu_out);
        }
        require_true(woa_input_lanes_calls == lanes_before && woa_input_calls == total_before,
                     "woa_input_lanes_gpu CPU path must not increment GPU counters");
        assert_memcmp_equal(cpu_out, gpu_ref, "woa_input_lanes_gpu CPU vs GPU 0-ULP");

        bool threw_too_few = false;
        try {
            const std::array<Array, 1> one{parts[0]};
            const std::array<int, 1> one_len{lens[0]};
            const std::array<int, 1> one_start{starts[0]};
            (void)woa_input_lanes_gpu(one, inv_freqs, one_len, one_start, 2, 32, 32);
        } catch (const std::invalid_argument&) {
            threw_too_few = true;
        }
        require_true(threw_too_few, "woa_input_lanes_gpu must reject W < 2");

        bool threw_mismatch = false;
        try {
            const std::vector<int> bad_lens{lens[0] + 1, lens[1], lens[2]};
            (void)woa_input_lanes_gpu(parts, inv_freqs, bad_lens, starts, 2, 32, 32);
        } catch (const std::invalid_argument&) {
            threw_mismatch = true;
        }
        require_true(threw_mismatch, "woa_input_lanes_gpu must reject mismatched lane_lengths");
    }
    std::puts("[woa_input_lanes] W=2..4, 4B 1D slice, Lane 1 qNaN isolation, ENV=0, CPU fallback: 0 ULP");
}

void test_grouped_woa_prefill() {
    if (!mx::metal::is_nax_available()) return;
    // Sweep every BF16 pattern, including halfway values and signed zero, at
    // each scale reachable with the 1e-4 floor in the group maximum.
    static const auto roundtrip = vf::metal_kernel(
        "vf_test_grouped_woa_roundtrip", {}, {"expected", "actual"}, R"metal(
        const uint i = thread_position_in_grid.x;
        const float v = as_type<float>((i & 65535u) << 16);
        const float scale = as_type<float>(((i >> 16) + 105u) << 23);
        const uchar q = dsv41_f32_to_e4m3fn(clamp(v / scale, -448.0f, 448.0f));
        expected[i] = bfloat(dsv41_e4m3fn_to_f32(q) * scale);
        actual[i] = woa_qdq(v, scale);
        )metal", std::string(quant::kQuantMetalHeader) + kGroupedWoaHeader);
    constexpr int count = 150 * 65536;
    auto pair = roundtrip({}, {{count}, {count}}, {mx::bfloat16, mx::bfloat16},
                          {count, 1, 1}, {128, 1, 1}, {}, std::nullopt, false, {});
    require_true(compare_exact_bf16(pair[0], pair[1], "wo_a FP8 rounding").equal, "wo_a FP8 rounding");

    const auto cfg = Config::production_40();
    const rope::LayerInvFreqs freqs(cfg);
    const auto& inv = freqs.for_ratio(2);
    constexpr int bank = 1024;
    auto global = quant::pack_fp4_e4m3_gpu(synth_array({bank, 512}, mx::bfloat16, 431u, 0.5f), 16);
    auto sink = synth_array({64}, mx::float32, 432u, 1.5f);
    for (int top : {0, 7, 512}) {
        const int rows = top == 512 ? 33 : 16;
        const int start = top == 0 ? 0 : 131073;
        const int base = std::max(0, start - cfg.window_size);
        const int columns = std::max(top, 1);
        auto q = synth_array({rows, 64, 512}, mx::bfloat16, 433u, 0.8f);
        auto swa = quant::pack_fp8_ue8m0_gpu(
            synth_array({start - base + rows, 512}, mx::bfloat16, 434u, 0.6f), 32);
        std::vector<int32_t> ids(rows * columns);
        for (int i = 0; i < rows * columns; ++i) ids[i] = i % 23 == 0 ? -1 : (7919 * i) % bank;
        const Array indices(ids.data(), {rows, columns}, mx::int32);
        const SparseAttnLane lane{q, swa, global, indices, inv, start, cfg.window_size, cfg.swa_ring_size,
                                  base, base, false, top > 0};
        const auto before = grouped_woa_prefill_calls;
        const auto raw = attention_run_lane(lane, cfg, sink, false, true, PrefillOutput::raw);
        const auto expected = woa_input_gpu(raw, inv, mx::arange(start, start + rows, mx::int32), 8, 64, 32);
        mx::eval(expected);
        mx::synchronize();
        mx::clear_cache();
        std::set<const void*> poisoned;
        {
            std::vector<Array> pool;
            for (int i = 0; i < 3; ++i) {
                auto buffer = mx::allocator::malloc(expected.nbytes());
                auto* ptr = static_cast<uint16_t*>(buffer.buffer().raw_ptr());
                std::fill_n(ptr, expected.size(), uint16_t{0x7fc0});
                poisoned.insert(ptr);
                pool.emplace_back(std::move(buffer), expected.shape(), mx::bfloat16);
            }
        }
        const auto mode = prefill_output(cfg, 1, rows, true, true, true);
        const auto actual = attention_run_lane(lane, cfg, sink, false, true, mode);
        mx::eval(actual);
        const std::string label = "grouped wo_a top=" + std::to_string(top);
        require_true(grouped_woa_prefill_calls == before + 1, label + " dispatch count");
        require_true(actual.shape() == mx::Shape{8, rows, 4096} && actual.dtype() == mx::bfloat16,
                     label + " layout");
        require_true(poisoned.contains(actual.data<mx::bfloat16_t>()), label + " missed poisoned pool");
        require_true(mx::all(mx::isfinite(actual)).item<bool>(), label + " nonfinite output");
        require_true(compare_exact_bf16(actual, expected, label).equal, label);

        auto other = cfg;
        other.o_groups = 4;
        for (const auto control : {prefill_output(cfg, 1, rows, true, true, false),
                                   prefill_output(cfg, 4, rows, true, true, false),
                                   prefill_output(other, 1, rows, true, true, true),
                                   prefill_output(other, 4, rows, true, true, true)}) {
            const auto result = attention_run_lane(lane, cfg, sink, false, true, control);
            require_true(compare_exact_bf16(result, raw, label + " row layout").equal, label);
        }
        require_true(grouped_woa_prefill_calls == before + 1, label + " unexpected grouped dispatch");
        std::printf("%s: 0 ULP, poisoned output reused\n", label.c_str());
    }
    require_true(prefill_output(cfg, 1, 15, true, true, true) == PrefillOutput::raw &&
                 prefill_output(cfg, 4, 15, true, true, true) == PrefillOutput::raw &&
                 prefill_output(cfg, 0, 16, true, true, true) == PrefillOutput::raw &&
                 prefill_output(cfg, 2, 16, true, true, true) == PrefillOutput::grouped_woa &&
                 prefill_output(cfg, 4, 16, true, true, true) == PrefillOutput::grouped_woa &&
                 prefill_output(cfg, 4, 16, true, true, false) == PrefillOutput::raw &&
                 prefill_output(cfg, 1, 16, true, false, true) == PrefillOutput::raw &&
                 prefill_output(cfg, 4, 16, false, true, true) == PrefillOutput::inverse_rope,
                 "grouped wo_a requires NAX prefill, trellis weights and at least 16 rows per lane");
    const std::vector<int> empty_lens{};
    const std::vector<int> mixed_zero_lens{24, 0, 16};
    require_true(prefill_cohort_output(cfg, empty_lens, true, true, true) == PrefillOutput::raw &&
                 prefill_cohort_output(cfg, mixed_zero_lens, true, true, true) == PrefillOutput::grouped_woa,
                 "prefill_cohort_output must reject empty cohorts and ignore inactive zero-length lanes");

    auto assert_memcmp_equal = [](const Array& a_in, const Array& b_in, const std::string& label) {
        Array a = mx::contiguous(a_in);
        Array b = mx::contiguous(b_in);
        mx::eval(a, b);
        mx::synchronize();
        require_true(a.shape() == b.shape() && a.dtype() == b.dtype() && a.nbytes() == b.nbytes(),
                     label + " shape or dtype mismatch");
        require_true(std::memcmp(a.data<uint8_t>(), b.data<uint8_t>(), a.nbytes()) == 0,
                     label + " memcmp mismatch");
    };

    auto run_cohort_case = [&](const std::string& label, const std::vector<int>& lens,
                               bool trellis, bool inject_extremes, bool non_contiguous_q,
                               PrefillOutput expected_mode) {
        const size_t width = lens.size();
        const auto mode = prefill_cohort_output(cfg, lens, true, true, trellis);
        require_true(mode == expected_mode, label + " prefill_cohort_output mode mismatch");

        std::vector<SparseAttnLane> lanes;
        lanes.reserve(width);
        std::vector<int> start_positions;
        start_positions.reserve(width);
        std::vector<int32_t> pos_vals;
        for (size_t i = 0; i < width; ++i) {
            const int rows = lens[i];
            const int start = 4096 + static_cast<int>(i) * 4096;
            start_positions.push_back(start);
            const int base = std::max(0, start - cfg.window_size);
            Array q(0.0f);
            if (inject_extremes) {
                const size_t elems = static_cast<size_t>(rows) * 64u * 512u;
                std::vector<uint16_t> host(elems);
                auto base_q = mx::contiguous(synth_array({rows, 64, 512}, mx::bfloat16, 510u + static_cast<uint32_t>(i), 0.7f));
                mx::eval(base_q);
                std::memcpy(host.data(), base_q.data<uint16_t>(), elems * sizeof(uint16_t));
                const size_t row_stride = 64u * 512u;
                // Write raw BF16 extremes into isolated rows and verify readback before dispatch.
                const uint16_t pattern = (i % 3u == 0u) ? 0x7f7fu : ((i % 3u == 1u) ? 0x8000u : 0x0001u);
                for (size_t c = 0; c < row_stride; ++c) {
                    host[c] = (c % 4u == 0u) ? pattern : 0x3f80u;
                    host[row_stride + c] = 0x8000u;
                    host[2u * row_stride + c] = 0x0001u;
                }
                q = Array(reinterpret_cast<const mx::bfloat16_t*>(host.data()), {rows, 64, 512}, mx::bfloat16);
                mx::eval(q);
                mx::synchronize();
                const uint16_t* rd = q.data<uint16_t>();
                require_true(rd[0] == pattern && rd[row_stride] == 0x8000u && rd[2u * row_stride] == 0x0001u,
                             label + " extreme uint16 bit pattern readback failed");
            } else if (non_contiguous_q) {
                auto transposed = synth_array({64, rows, 512}, mx::bfloat16, 520u + static_cast<uint32_t>(i), 0.7f);
                q = mx::transpose(transposed, {1, 0, 2});
                mx::eval(q);
                require_true(!q.flags().row_contiguous, label + " expected non-contiguous q");
            } else {
                q = synth_array({rows, 64, 512}, mx::bfloat16, 500u + static_cast<uint32_t>(i), 0.8f);
            }
            auto swa = quant::pack_fp8_ue8m0_gpu(
                synth_array({start - base + rows, 512}, mx::bfloat16, 540u + static_cast<uint32_t>(i), 0.6f), 32);
            constexpr int top = 64;
            std::vector<int32_t> ids(static_cast<size_t>(rows) * top);
            for (int r = 0; r < rows; ++r) {
                for (int j = 0; j < top; ++j) {
                    ids[static_cast<size_t>(r) * top + j] = ((r + j + static_cast<int>(i)) * 13) % bank;
                }
                pos_vals.push_back(start + r);
            }
            const Array indices(ids.data(), {rows, top}, mx::int32);
            lanes.push_back({std::move(q), std::move(swa), global, indices, inv, start,
                             cfg.window_size, cfg.swa_ring_size, base, base, false, true});
        }
        const Array positions(pos_vals.data(), {static_cast<int>(pos_vals.size())}, mx::int32);

        // Stock reference: raw per-lane output, axis 0 concatenate, then woa_input_gpu.
        std::vector<Array> ref_parts;
        ref_parts.reserve(width);
        for (const auto& lane : lanes) {
            ref_parts.push_back(attention_run_lane(lane, cfg, sink, false, true, PrefillOutput::raw));
        }
        const Array ref_raw = ref_parts.size() == 1 ? ref_parts[0] : mx::concatenate(ref_parts, 0);
        const Array expected = woa_input_gpu(ref_raw, inv, positions, cfg.o_groups, cfg.rope_head_dim,
                                             cfg.swa_main_group_size);
        mx::eval(expected);
        mx::synchronize();

        // Candidate cohort route calling the shared production assembly helper.
        const auto grouped_before = grouped_woa_prefill_calls;
        const auto woa_before = woa_input_calls;
        std::vector<Array> act_parts;
        act_parts.reserve(width);
        for (const auto& lane : lanes) {
            act_parts.push_back(attention_run_lane(lane, cfg, sink, false, true, mode));
        }
        const Array actual = assemble_prefill_cohort_woa_input(
            act_parts, mode, cfg, lens, start_positions, inv, static_cast<int>(pos_vals.size()));
        mx::eval(actual);
        mx::synchronize();

        if (expected_mode == PrefillOutput::grouped_woa) {
            require_true(grouped_woa_prefill_calls == grouped_before + width,
                         label + " expected grouped_woa dispatch on every lane");
            require_true(woa_input_calls == woa_before, label + " expected woa_input_gpu to be skipped");
        } else {
            require_true(grouped_woa_prefill_calls == grouped_before,
                         label + " expected zero grouped_woa dispatches on fallback");
            require_true(woa_input_calls == woa_before + 1, label + " expected woa_input_gpu fallback");
        }
        assert_memcmp_equal(actual, expected, label);
    };

    // 1. Positive multi-width equal and ragged cohorts.
    run_cohort_case("grouped wo_a W=2 equal", {16, 16}, true, false, false, PrefillOutput::grouped_woa);
    run_cohort_case("grouped wo_a W=2 ragged", {16, 25}, true, false, false, PrefillOutput::grouped_woa);
    run_cohort_case("grouped wo_a W=4 equal", {16, 16, 16, 16}, true, false, false, PrefillOutput::grouped_woa);
    run_cohort_case("grouped wo_a W=4 ragged", {16, 21, 33, 19}, true, false, false, PrefillOutput::grouped_woa);
    // 2. Raw uint16 extreme bit pattern readback and 0-ULP check.
    run_cohort_case("grouped wo_a W=4 extremes", {16, 18, 20, 17}, true, true, false, PrefillOutput::grouped_woa);
    // 3. Single-factor negative fallback (one lane < 16) and non-trellis (oQ?e) zero regression.
    run_cohort_case("grouped wo_a W=4 short lane fallback", {24, 15, 32, 16}, true, false, false, PrefillOutput::raw);
    run_cohort_case("grouped wo_a W=4 non-trellis fallback", {24, 32, 16, 20}, false, false, false, PrefillOutput::raw);
    // 4. Non-contiguous input slice on multi-lane cohort.
    run_cohort_case("grouped wo_a W=2 non-contiguous", {17, 23}, true, false, true, PrefillOutput::grouped_woa);
}

void bench_decode_fusions() {
    const auto cfg = Config::production_40();
    for (const auto kind : {std::string_view("rms_norm"), std::string_view("swiglu")}) {
        const bool norm = kind == "rms_norm";
        const int calls = norm ? 80 : 40;
        for (const int rows : {1, 4, 16, 32}) {
            std::vector<Array> inputs, weights_or_up;
            for (int i = 0; i < calls; ++i) {
                const int dim = norm ? (i % 2 == 0 ? cfg.q_lora_rank : cfg.head_dim) : cfg.moe_inter_dim;
                inputs.push_back(synth_array({rows, dim}, mx::bfloat16, 730u + i, 2.0f));
                weights_or_up.push_back(synth_array(norm ? mx::Shape{dim} : mx::Shape{rows, dim},
                                                    mx::bfloat16, 830u + i, 2.0f));
            }
            mx::eval(inputs);
            mx::eval(weights_or_up);
            const auto measure = [&](bool fused) {
                std::vector<Array> outputs;
                outputs.reserve(calls);
                mx::synchronize();
                const auto start = std::chrono::steady_clock::now();
                for (int i = 0; i < calls; ++i) {
                    const auto& x = inputs[i];
                    const auto& w = weights_or_up[i];
                    if (norm) {
                        outputs.push_back(fused ? rms_norm(x, w, cfg.norm_eps) : rms_norm_stock(x, w, cfg.norm_eps));
                    } else {
                        outputs.push_back(fused ? swiglu_clamped_bf16(x, w, cfg.swiglu_limit, mx::bfloat16)
                                                : mx::astype(swiglu_clamped(x, w, cfg.swiglu_limit), mx::bfloat16));
                    }
                }
                mx::eval(outputs);
                mx::synchronize();
                return std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - start).count();
            };
            for (int warmup = 0; warmup < 3; ++warmup) {
                measure(false);
                measure(true);
            }
            constexpr int pairs = 10;
            std::array<double, pairs> stock_ms, fused_ms;
            for (int i = 0; i < pairs; ++i) {
                const bool ab = i % 2 == 0;
                if (ab) {
                    stock_ms[i] = measure(false);
                    fused_ms[i] = measure(true);
                } else {
                    fused_ms[i] = measure(true);
                    stock_ms[i] = measure(false);
                }
                std::printf("%s R=%d %s sample=%d stock=%.4f fused=%.4f ms/%d calls\n",
                            kind.data(), rows, ab ? "AB" : "BA", i + 1, stock_ms[i], fused_ms[i], calls);
            }
            std::sort(stock_ms.begin(), stock_ms.end());
            std::sort(fused_ms.begin(), fused_ms.end());
            const double stock = (stock_ms[4] + stock_ms[5]) * 0.5;
            const double fused = (fused_ms[4] + fused_ms[5]) * 0.5;
            std::printf("%s R=%d median stock=%.4f fused=%.4f delta=%.4f (%.2f%%) ms/%d calls\n",
                        kind.data(), rows, stock, fused, stock - fused, (stock - fused) / stock * 100.0, calls);
        }
    }
}

Model make_mini_model_variant(const Model& source) {
    Model variant(source.config, vf::test::make_weights_variant(source.weights), source.prefix);
    variant.woa8_policies = source.woa8_policies;
    return variant;
}

// ============================================================================
// Gate (a): Official small-tensor oracle golden verification
// ============================================================================
void test_gate_a_official_oracle() {
    std::printf("[Gate A] Official small-tensor oracle parity...\n");
    Config cfg = Config::mini_4();

    // 1. mHC Sinkhorn-20 + hc_pre BF16 rounding + hc_post comb[j, k] orientation
    {
        const int hc = cfg.hc_mult;
        const int dim = cfg.hidden_size;
        const int mix_hc = (2 + hc) * hc;
        auto x = synth_array({1, hc, dim}, mx::bfloat16, 11u, 0.5f);
        auto fn = synth_array({mix_hc, hc * dim}, mx::float32, 22u, 0.1f);
        auto sc = synth_array({3}, mx::float32, 33u, 0.4f);
        auto bs = synth_array({mix_hc}, mx::float32, 44u, 0.2f);
        auto mixes = hc_mixes(x, fn, sc, bs, cfg, true);

        auto x_f32 = mx::contiguous(mx::astype(x, mx::float32));
        auto fn_c = mx::contiguous(fn);
        auto sc_c = mx::contiguous(sc);
        auto bs_c = mx::contiguous(bs);
        mx::eval(x_f32);
        mx::eval(fn_c);
        mx::eval(sc_c);
        mx::eval(bs_c);
        std::vector<float> xv(x_f32.data<float>(), x_f32.data<float>() + hc * dim);
        std::vector<float> fnv(fn_c.data<float>(), fn_c.data<float>() + mix_hc * hc * dim);
        std::vector<float> scv(sc_c.data<float>(), sc_c.data<float>() + 3);
        std::vector<float> bsv(bs_c.data<float>(), bs_c.data<float>() + mix_hc);

        auto ref_m = ref::hc_mixes_ref(xv, fnv, scv, bsv, hc, dim,
                                       cfg.hc_sinkhorn_iters, cfg.norm_eps, cfg.hc_eps);
        auto pre_c = mx::contiguous(mixes.pre);
        auto post_c = mx::contiguous(mixes.post);
        auto comb_c = mx::contiguous(mixes.comb);
        mx::eval(pre_c);
        mx::eval(post_c);
        mx::eval(comb_c);

        for (int j = 0; j < hc; ++j) {
            require_true(std::fabs(pre_c.data<float>()[j] - ref_m.pre[j]) <= 1e-6f, "mHC pre mismatch");
            require_true(std::fabs(post_c.data<float>()[j] - ref_m.post[j]) <= 1e-6f, "mHC post mismatch");
        }
        for (int j = 0; j < hc * hc; ++j) {
            require_true(std::fabs(comb_c.data<float>()[j] - ref_m.comb[j]) <= 1e-6f, "mHC Sinkhorn comb mismatch");
        }
        // Verify doubly-stochastic row/col sums near 1.0
        for (int j = 0; j < hc; ++j) {
            float rs = 0.0f, cs = 0.0f;
            for (int k = 0; k < hc; ++k) {
                rs += comb_c.data<float>()[j * hc + k];
                cs += comb_c.data<float>()[k * hc + j];
            }
            require_true(std::fabs(rs - 1.0f) < 1e-4f && std::fabs(cs - 1.0f) < 1e-4f,
                         "mHC Sinkhorn not doubly stochastic");
        }

        // hc_pre and hc_post parity
        auto pre_out = hc_pre(x, mixes.pre);
        auto pre_ref_v = ref::hc_pre_ref(xv, ref_m.pre, hc, dim);
        auto pre_out_c = mx::contiguous(mx::astype(pre_out, mx::float32));
        mx::eval(pre_out_c);
        for (int d = 0; d < dim; ++d) {
            require_true(std::fabs(pre_out_c.data<float>()[d] - pre_ref_v[d]) <= 1e-2f, "hc_pre mismatch");
        }
        auto sub = synth_array({1, dim}, mx::bfloat16, 55u, 0.3f);
        auto post_out = hc_post(sub, x, mixes.post, mixes.comb);
        auto sub_f32 = mx::contiguous(mx::astype(sub, mx::float32));
        mx::eval(sub_f32);
        std::vector<float> subv(sub_f32.data<float>(), sub_f32.data<float>() + dim);
        auto post_ref_v = ref::hc_post_ref(subv, xv, ref_m.post, ref_m.comb, hc, dim);
        auto post_out_c = mx::contiguous(mx::astype(post_out, mx::float32));
        mx::eval(post_out_c);
        for (int i = 0; i < hc * dim; ++i) {
            require_true(std::fabs(post_out_c.data<float>()[i] - post_ref_v[i]) <= 1e-2f, "hc_post mismatch");
        }
    }

    // 1b. Production and mini geometry fused hc_mixes, hc_pre, hc_post, moe_sum vs canonical stock MLX 0-ULP
    {
        auto bits_eq_f32 = [](const Array& a, const Array& b, const char* msg) {
            auto ac = mx::contiguous(a);
            auto bc = mx::contiguous(b);
            mx::eval({ac, bc});
            require_true(ac.size() == bc.size(), msg);
            const auto* pa = reinterpret_cast<const uint32_t*>(ac.data<float>());
            const auto* pb = reinterpret_cast<const uint32_t*>(bc.data<float>());
            for (size_t i = 0; i < ac.size(); ++i) {
                require_true(pa[i] == pb[i], msg);
            }
        };
        auto bits_eq_bf16 = [](const Array& a, const Array& b, const char* msg) {
            auto ac = mx::contiguous(a);
            auto bc = mx::contiguous(b);
            mx::eval({ac, bc});
            require_true(ac.size() == bc.size(), msg);
            const auto* pa = reinterpret_cast<const uint16_t*>(ac.data<mx::bfloat16_t>());
            const auto* pb = reinterpret_cast<const uint16_t*>(bc.data<mx::bfloat16_t>());
            for (size_t i = 0; i < ac.size(); ++i) {
                require_true(pa[i] == pb[i], msg);
            }
        };

        for (const Config& tcfg : std::vector<Config>{Config::mini_4(), Config::production_40()}) {
            const int hc = tcfg.hc_mult;
            const int dim = tcfg.hidden_size;
            const int topk = tcfg.moe_topk;
            const int mix_hc = (2 + hc) * hc;
            auto fn = synth_array({mix_hc, hc * dim}, mx::float32, 701u, 0.1f);
            auto sc = synth_array({3}, mx::float32, 702u, 0.4f);
            auto bs = synth_array({mix_hc}, mx::float32, 703u, 0.2f);
            auto x_big = synth_array({128, hc, dim}, mx::bfloat16, 704u, 0.5f);
            auto sub_big = synth_array({128, dim}, mx::bfloat16, 705u, 0.3f);
            auto dn_big = synth_array({128, topk, dim}, mx::bfloat16, 706u, 0.4f);
            mx::eval({fn, sc, bs, x_big, sub_big, dn_big});

            HcMixes ref_full = hc_mixes_stock(x_big, fn, sc, bs, tcfg);
            Array ref_pre_full = hc_pre_stock(x_big, ref_full.pre);
            Array ref_post_full = hc_post_stock(sub_big, x_big, ref_full.post, ref_full.comb);
            Array ref_moe_full = moe_sum_routed_shared_stock(dn_big, sub_big);
            mx::eval({ref_full.pre, ref_full.post, ref_full.comb,
                      ref_pre_full, ref_post_full, ref_moe_full});

            for (std::pair<int, int> span : std::vector<std::pair<int, int>>{
                     {0, 1}, {0, 3}, {0, 4}, {0, 17}, {0, 128}, {37, 45}}) {
                const int s0 = span.first;
                const int s1 = span.second;
                auto xs = mx::slice(x_big, {s0, 0, 0}, {s1, hc, dim});
                auto subs = mx::slice(sub_big, {s0, 0}, {s1, dim});
                auto dns = mx::slice(dn_big, {s0, 0, 0}, {s1, topk, dim});
                auto fused = hc_mixes(xs, fn, sc, bs, tcfg, true);
                auto stock = hc_mixes_stock(xs, fn, sc, bs, tcfg);
                auto f_pre = hc_pre(xs, fused.pre);
                auto s_pre = hc_pre_stock(xs, stock.pre);
                auto f_post = hc_post(subs, xs, fused.post, fused.comb);
                auto s_post = hc_post_stock(subs, xs, stock.post, stock.comb);
                auto f_moe = moe_sum_routed_shared(dns, subs);
                auto s_moe = moe_sum_routed_shared_stock(dns, subs);

                // Bit-exact vs stock on same span
                bits_eq_f32(fused.pre, stock.pre, "fused hc_mixes pre must match stock MLX at 0-ULP");
                bits_eq_f32(fused.post, stock.post, "fused hc_mixes post must match stock MLX at 0-ULP");
                bits_eq_f32(fused.comb, stock.comb, "fused hc_mixes comb must match stock MLX at 0-ULP");
                bits_eq_bf16(f_pre, s_pre, "fused hc_pre BF16 must match stock MLX at 0-ULP");
                bits_eq_bf16(f_post, s_post, "fused hc_post BF16 must match stock MLX at 0-ULP");
                bits_eq_bf16(f_moe, s_moe, "fused moe_sum BF16 must match stock MLX at 0-ULP");

                // Cross-width bit-exact vs M=128 canonical stock grid
                bits_eq_f32(fused.pre, mx::slice(ref_full.pre, {s0, 0}, {s1, hc}),
                            "fused hc_mixes pre cross-width 0-ULP mismatch");
                bits_eq_f32(fused.post, mx::slice(ref_full.post, {s0, 0}, {s1, hc}),
                            "fused hc_mixes post cross-width 0-ULP mismatch");
                bits_eq_f32(fused.comb, mx::slice(ref_full.comb, {s0, 0, 0}, {s1, hc, hc}),
                            "fused hc_mixes comb cross-width 0-ULP mismatch");
                bits_eq_bf16(f_pre, mx::slice(ref_pre_full, {s0, 0}, {s1, dim}),
                             "fused hc_pre cross-width 0-ULP mismatch");
                bits_eq_bf16(f_post, mx::slice(ref_post_full, {s0, 0, 0}, {s1, hc, dim}),
                             "fused hc_post cross-width 0-ULP mismatch");
                bits_eq_bf16(f_moe, mx::slice(ref_moe_full, {s0, 0}, {s1, dim}),
                             "fused moe_sum cross-width 0-ULP mismatch");
            }
        }

        // Verify fused hc_post eliminates the 2560 MiB [N, 4, 4, 5120] FP32 broadcast at M=8192
        // (4 lanes x 2048 rows) and fused moe_sum eliminates the [N, 6, 5120] FP32 cast.
        {
            const Config pcfg = Config::production_40();
            const int m8 = 8192;
            auto h8 = mx::zeros({m8, pcfg.hc_mult, pcfg.hidden_size}, mx::bfloat16);
            auto sub8 = mx::zeros({m8, pcfg.hidden_size}, mx::bfloat16);
            auto post8 = mx::ones({m8, pcfg.hc_mult}, mx::float32);
            auto comb8 = mx::ones({m8, pcfg.hc_mult, pcfg.hc_mult}, mx::float32);
            auto dn8 = mx::zeros({m8, pcfg.moe_topk, pcfg.hidden_size}, mx::bfloat16);
            mx::eval({h8, sub8, post8, comb8, dn8});
            mx::clear_cache();
            const size_t base_post = mx::get_active_memory();
            mx::reset_peak_memory();
            auto out_post = hc_post(sub8, h8, post8, comb8);
            mx::eval(out_post);
            const size_t peak_post = mx::get_peak_memory();
            const size_t delta_post = peak_post > base_post ? (peak_post - base_post) : 0;
            // Output [8192, 4, 5120] BF16 is 320 MiB, while stock broadcast exceeded 4960 MiB.
            require_true(delta_post <= (512ULL << 20), "fused hc_post must not materialize FP32 broadcast");

            out_post = Array(0.0f);
            mx::clear_cache();
            const size_t base_moe = mx::get_active_memory();
            mx::reset_peak_memory();
            auto out_moe = moe_sum_routed_shared(dn8, sub8);
            mx::eval(out_moe);
            const size_t peak_moe = mx::get_peak_memory();
            const size_t delta_moe = peak_moe > base_moe ? (peak_moe - base_moe) : 0;
            // Output [8192, 5120] BF16 is 80 MiB, while stock FP32 sum exceeded 1144 MiB.
            require_true(delta_moe <= (192ULL << 20), "fused moe_sum must not materialize FP32 routed sum");
        }
    }

    // 2. Final readout uses learned last-FFN pre_mix (NOT hardcoded [1, 0, 0, 0])
    {
        Model m = build_mini_model(cfg, 77u);
        Session s1(cfg);
        std::vector<Session*> sv{&s1};
        std::vector<PrefillSegment> segs{{{1, 2, 3, 4}, {}, true, false}};
        std::vector<Array> lg;
        forward_prefill_cohort(m, sv, segs, nullptr, vf::precision::exact, false, lg);
        // Perturb last layer's hc_ffn_base (which ONLY affects final pre_mix at last layer exit!)
        // and verify logits actually change, proving final readout uses learned pre_mix.
        Model m2 = build_mini_model(cfg, 77u);
        const std::string last_base = m2.layer_key(cfg.num_layers - 1) + ".hc_ffn_base";
        m2.weights.tensors.at(last_base) = mx::add(m2.weights.tensors.at(last_base), Array(3.0f, mx::float32));
        Session s2(cfg);
        std::vector<Session*> sv2{&s2};
        std::vector<Array> lg2;
        forward_prefill_cohort(m2, sv2, segs, nullptr, vf::precision::exact, false, lg2);
        auto d = mx::max(mx::abs(mx::subtract(lg[0], lg2[0]))).item<float>();
        require_true(d > 1e-3f, "final readout must depend on last layer learned pre_mix");
    }

    // 3. Partial traditional RoPE + YaRN + output inverse RoPE round-trip
    {
        auto inv_freqs = rope::compute_inv_freqs(64, 160000.0f, 65536, 16.0f, 32, 1);
        require_true(inv_freqs.size() == 32, "YaRN inv_freqs size");
        auto x = synth_array({3, 4, 128}, mx::bfloat16, 88u, 1.0f);
        std::vector<int> pos{0, 65535, 1048575};
        auto rot = rope::apply_partial_traditional(x, pos, inv_freqs, 64, false);
        // Untouched first 64 dims must be 0-ULP bit-identical.
        require_true(compare_exact_bf16(mx::slice(x, {0, 0, 0}, {3, 4, 64}),
                                        mx::slice(rot, {0, 0, 0}, {3, 4, 64}),
                                        "RoPE nope prefix").equal,
                     "RoPE modified nope channels");
        auto inv = rope::apply_partial_traditional(rot, pos, inv_freqs, 64, true);
        auto err = mx::max(mx::abs(mx::subtract(mx::astype(x, mx::float32),
                                                mx::astype(inv, mx::float32)))).item<float>();
        require_true(err < 0.05f, "RoPE inverse round-trip error too large");
        for (const auto bad_count : {2u, 4u}) {
            bool rejected = false;
            try {
                (void)rope::apply_partial_traditional(x, std::vector<int>(bad_count), inv_freqs, 64);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            require_true(rejected, "RoPE accepted a position count different from its row count");
        }
    }

    // 4. Asymmetric SwiGLU clamp (gate clamped only from above at +10, up clamped [-10, +10])
    {
        std::vector<float> g_vals{-25.0f, -15.0f, -1.0f, 0.0f, 5.0f, 15.0f, 30.0f};
        std::vector<float> u_vals{-25.0f, -10.0f, -3.0f, 0.0f, 4.0f, 10.0f, 25.0f};
        auto g_buf = mx::allocator::malloc(g_vals.size() * sizeof(float));
        auto u_buf = mx::allocator::malloc(u_vals.size() * sizeof(float));
        std::memcpy(g_buf.buffer().raw_ptr(), g_vals.data(), g_vals.size() * sizeof(float));
        std::memcpy(u_buf.buffer().raw_ptr(), u_vals.data(), u_vals.size() * sizeof(float));
        Array ga(std::move(g_buf), {7}, mx::float32);
        Array ua(std::move(u_buf), {7}, mx::float32);
        auto out = mx::contiguous(swiglu_clamped(ga, ua, 10.0f));
        mx::eval(out);
        for (size_t i = 0; i < g_vals.size(); ++i) {
            const float expected = ref::swiglu_scalar_ref(g_vals[i], u_vals[i], 10.0f);
            require_true(std::fabs(out.data<float>()[i] - expected) <= 1e-6f, "SwiGLU clamp mismatch");
        }
        // Negative gate -25 must NOT be clamped to -10 (silu(-25) != silu(-10)).
        require_true(std::fabs(out.data<float>()[0]) < 1e-7f, "negative gate was wrongly clamped");
    }

    // 4b. FP32 Router sqrt(softplus(logit)) + bias/bias_vl + unbiased * 1.5 normalization (GPU)
    {
        Model m = build_mini_model(cfg, 105u);
        auto x = synth_array({2, cfg.hidden_size}, mx::bfloat16, 106u, 0.5f);
        std::vector<uint8_t> img_mask{0, 1};
        auto sel = moe_gate_cohort(x, {x.shape(0)}, {&img_mask}, m.weights,
                                        m.layer_key(0) + ".ffn.gate", cfg, true);
        auto idx1 = mx::contiguous(sel.indices);
        auto w1 = mx::contiguous(sel.weights);
        mx::eval({idx1, w1});
        require_true(idx1.shape(0) == 2 && idx1.shape(1) == cfg.moe_topk, "router indices shape");
        for (int t = 0; t < 2; ++t) {
            float wsum = 0.0f;
            for (int k = 0; k < cfg.moe_topk; ++k) {
                wsum += w1.data<float>()[t * cfg.moe_topk + k];
            }
            require_true(std::fabs(wsum - cfg.route_scale) < 1e-5f,
                         "router normalized top-k weights must sum to route_scale");
        }
        // Changing bias_vl must affect image token (t=1) without changing text token (t=0).
        const std::string bvl_key = m.layer_key(0) + ".ffn.gate.bias_vl";
        m.weights.tensors.at(bvl_key) = mx::add(m.weights.tensors.at(bvl_key), Array(10.0f, mx::float32));
        auto sel2 = moe_gate_cohort(x, {x.shape(0)}, {&img_mask}, m.weights,
                                         m.layer_key(0) + ".ffn.gate", cfg, true);
        auto idx2 = mx::contiguous(sel2.indices);
        auto w2 = mx::contiguous(sel2.weights);
        mx::eval({idx2, w2});
        for (int k = 0; k < cfg.moe_topk; ++k) {
            require_true(idx1.data<uint32_t>()[k] == idx2.data<uint32_t>()[k] &&
                             std::bit_cast<uint32_t>(w1.data<float>()[k]) ==
                                 std::bit_cast<uint32_t>(w2.data<float>()[k]),
                         "bias_vl must not affect non-image text token");
        }
    }

    // 4c. MoE routing weight before w2 and ascending expert id accumulation (0-ULP vs reference)
    {
        Config mcfg = Config::mini_4();
        mcfg.hidden_size = 64;
        mcfg.moe_inter_dim = 64;
        mcfg.moe_experts = 16;
        mcfg.moe_topk = 1;
        mcfg.swiglu_limit = 10.0f;

        // Scalar golden: activation ~1.1, routing weight 0.6, w2 = 1.296875 -> exact BF16 0.85546875 (0x3f5b).
        Weights gw;
        std::vector<float> x_v(64, 0.0f);
        x_v[0] = 1.0f;
        std::vector<float> w1_v(64 * 64, 0.0f);
        w1_v[0] = 10.0f;
        std::vector<float> w3_v(64 * 64, 0.0f);
        w3_v[0] = ref::bf16_round(0.11f);
        std::vector<float> w2_v(64 * 64, 0.0f);
        w2_v[0] = 1.296875f;
        auto make_bf16 = [](const std::vector<float>& vals, const mx::Shape& sh) {
            auto buf = mx::allocator::malloc(vals.size() * sizeof(float));
            std::memcpy(buf.buffer().raw_ptr(), vals.data(), vals.size() * sizeof(float));
            return mx::astype(Array(std::move(buf), sh, mx::float32), mx::bfloat16);
        };
        insert_tensor(gw, "ffn.experts.w1.weight", make_bf16(w1_v, {1, 64, 64}));
        insert_tensor(gw, "ffn.experts.w3.weight", make_bf16(w3_v, {1, 64, 64}));
        insert_tensor(gw, "ffn.experts.w2.weight", make_bf16(w2_v, {1, 64, 64}));
        insert_tensor(gw, "ffn.shared_experts.w1.weight", mx::zeros({64, 64}, mx::bfloat16));
        insert_tensor(gw, "ffn.shared_experts.w3.weight", mx::zeros({64, 64}, mx::bfloat16));
        insert_tensor(gw, "ffn.shared_experts.w2.weight", mx::zeros({64, 64}, mx::bfloat16));

        auto x_arr = make_bf16(x_v, {1, 64});
        uint32_t idx0 = 0;
        float w0 = 0.6f;
        auto ibuf = mx::allocator::malloc(sizeof(uint32_t));
        auto wbuf = mx::allocator::malloc(sizeof(float));
        std::memcpy(ibuf.buffer().raw_ptr(), &idx0, sizeof(uint32_t));
        std::memcpy(wbuf.buffer().raw_ptr(), &w0, sizeof(float));
        GateSelection gsel{Array(std::move(ibuf), {1, 1}, mx::uint32),
                           Array(std::move(wbuf), {1, 1}, mx::float32)};
        auto out_g = mx::contiguous(moe_forward_routed(x_arr, gsel, gw, "ffn", mcfg, true));
        mx::eval(out_g);
        const uint16_t got_bits = reinterpret_cast<const uint16_t*>(out_g.data<mx::bfloat16_t>())[0];
        const uint16_t expect_bits = ref::bf16_bits(0.85546875f);
        require_true(got_bits == expect_bits, "MoE routing weight before w2 scalar golden must equal 0.85546875");

        std::vector<float> z64(64 * 64, 0.0f);
        auto ref_g = ref::moe_forward_routed_ref(
            x_v, {0u}, {0.6f}, w1_v, w3_v, w2_v, z64, z64, z64, 64, 64, mcfg.swiglu_limit);
        require_true(ref::bf16_bits(ref_g[0]) == expect_bits, "MoE scalar reference must equal 0.85546875");

        // Nontrivial topk=6 multi-expert weights with two different index orderings: 0-ULP vs reference.
        mcfg.moe_topk = 6;
        Weights mw;
        auto ew1 = synth_array({16, 64, 64}, mx::bfloat16, 211u, 0.12f);
        auto ew3 = synth_array({16, 64, 64}, mx::bfloat16, 212u, 0.12f);
        auto ew2 = synth_array({16, 64, 64}, mx::bfloat16, 213u, 0.12f);
        auto sw1 = synth_array({64, 64}, mx::bfloat16, 214u, 0.12f);
        auto sw3 = synth_array({64, 64}, mx::bfloat16, 215u, 0.12f);
        auto sw2 = synth_array({64, 64}, mx::bfloat16, 216u, 0.12f);
        auto xm = synth_array({1, 64}, mx::bfloat16, 217u, 0.5f);
        insert_tensor(mw, "ffn.experts.w1.weight", ew1);
        insert_tensor(mw, "ffn.experts.w3.weight", ew3);
        insert_tensor(mw, "ffn.experts.w2.weight", ew2);
        insert_tensor(mw, "ffn.shared_experts.w1.weight", sw1);
        insert_tensor(mw, "ffn.shared_experts.w3.weight", sw3);
        insert_tensor(mw, "ffn.shared_experts.w2.weight", sw2);

        std::vector<uint32_t> ids_a{13u, 2u, 11u, 0u, 7u, 5u};
        std::vector<float> wts_a{0.31f, 0.19f, 0.27f, 0.14f, 0.36f, 0.23f};
        std::vector<uint32_t> ids_b{5u, 7u, 0u, 11u, 2u, 13u};
        std::vector<float> wts_b{0.23f, 0.36f, 0.14f, 0.27f, 0.19f, 0.31f};
        auto make_sel = [](const std::vector<uint32_t>& ids, const std::vector<float>& wts) {
            auto ib = mx::allocator::malloc(ids.size() * sizeof(uint32_t));
            auto wb = mx::allocator::malloc(wts.size() * sizeof(float));
            std::memcpy(ib.buffer().raw_ptr(), ids.data(), ids.size() * sizeof(uint32_t));
            std::memcpy(wb.buffer().raw_ptr(), wts.data(), wts.size() * sizeof(float));
            return GateSelection{Array(std::move(ib), {1, static_cast<int>(ids.size())}, mx::uint32),
                                 Array(std::move(wb), {1, static_cast<int>(wts.size())}, mx::float32)};
        };
        auto out_a = moe_forward_routed(xm, make_sel(ids_a, wts_a), mw, "ffn", mcfg, true);
        auto out_b = moe_forward_routed(xm, make_sel(ids_b, wts_b), mw, "ffn", mcfg, true);
        require_true(compare_exact_bf16(out_a, out_b, "MoE topk=6 permutation invariance").equal,
                     "MoE output must be invariant to routed index order");

        auto to_f32_vec = [](const Array& arr) {
            auto c = mx::contiguous(mx::astype(arr, mx::float32));
            mx::eval(c);
            return std::vector<float>(c.data<float>(), c.data<float>() + c.size());
        };
        auto ref_m = ref::moe_forward_routed_ref(
            to_f32_vec(xm), ids_a, wts_a,
            to_f32_vec(ew1), to_f32_vec(ew3), to_f32_vec(ew2),
            to_f32_vec(sw1), to_f32_vec(sw3), to_f32_vec(sw2),
            64, 64, mcfg.swiglu_limit);
        auto out_a_c = mx::contiguous(out_a);
        mx::eval(out_a_c);
        const auto* got_a = reinterpret_cast<const uint16_t*>(out_a_c.data<mx::bfloat16_t>());
        for (int d = 0; d < 64; ++d) {
            require_true(got_a[d] == ref::bf16_bits(ref_m[static_cast<size_t>(d)]),
                         "MoE topk=6 GPU output must match scalar reference at 0-ULP");
        }
    }

    // 4d. Sparse attention 64-position blocking and BF16 P rounding before P x V
    {
        // Fixed 64-dim two-position golden: q=[1,0,...], kv0=[0,...], kv1=[-7,1,0,...], sink=0 -> 0.171875 (0x3e30).
        std::vector<float> q_v(64, 0.0f);
        q_v[0] = 1.0f;
        std::vector<float> kv_v(2 * 64, 0.0f);
        kv_v[64 + 0] = -7.0f;
        kv_v[64 + 1] = 1.0f;
        auto make_bf16 = [](const std::vector<float>& vals, const mx::Shape& sh) {
            auto buf = mx::allocator::malloc(vals.size() * sizeof(float));
            std::memcpy(buf.buffer().raw_ptr(), vals.data(), vals.size() * sizeof(float));
            return mx::astype(Array(std::move(buf), sh, mx::float32), mx::bfloat16);
        };
        auto q_arr = make_bf16(q_v, {1, 1, 64});
        auto kv_arr = make_bf16(kv_v, {2, 64});
        auto swa_packed = quant::pack_fp8_ue8m0_gpu(kv_arr, 32);
        auto dummy_global = mx::zeros({1, 36}, mx::uint8);
        auto dummy_topk = mx::full({1, 1}, -1, mx::int32);
        auto sink_arr = mx::zeros({1}, mx::float32);
        auto out_gold = mx::contiguous(sparse_attn_gpu(
            q_arr, swa_packed, dummy_global, dummy_topk, sink_arr,
            1, 64, 64, 0, 0, false, false, 32, 16));
        mx::eval(out_gold);
        const uint16_t got_dim1 = reinterpret_cast<const uint16_t*>(out_gold.data<mx::bfloat16_t>())[1];
        require_true(got_dim1 == 0x3e30u, "sparse_attn_gpu golden dim 1 must equal 0.171875 (0x3e30)");

        std::vector<std::vector<float>> swa_ref_rows(2, std::vector<float>(64, 0.0f));
        swa_ref_rows[1][0] = -7.0f;
        swa_ref_rows[1][1] = 1.0f;
        std::vector<int32_t> swa_slots_2(64, -1);
        swa_slots_2[62] = 0;
        swa_slots_2[63] = 1;
        auto ref_gold = ref::sparse_attn_blocked64_ref(q_v, swa_ref_rows, swa_slots_2, {}, {}, 0.0f);
        const auto* got_gold = reinterpret_cast<const uint16_t*>(out_gold.data<mx::bfloat16_t>());
        for (int d = 0; d < 64; ++d) {
            require_true(got_gold[d] == ref::bf16_bits(ref_gold[static_cast<size_t>(d)]),
                         "sparse_attn_gpu two-position golden must match reference at 0-ULP");
        }

        // Unified SWA+Global single-block golden (start_pos=0, seqlen=1, ratio=1, head_dim=64):
        // q=(1,0,...), SWA=(0,3,0,...), Global=(4,0,6,...), sink=0.5 -> dim 1 = 0.6953125 (0x3f32).
        {
            std::vector<float> swa1_v(64, 0.0f);
            swa1_v[1] = 3.0f;
            std::vector<float> glob1_v(64, 0.0f);
            glob1_v[0] = 4.0f;
            glob1_v[2] = 6.0f;
            auto swa1_pk = quant::pack_fp8_ue8m0_gpu(make_bf16(swa1_v, {1, 64}), 32);
            auto glob1_pk = quant::pack_fp4_e4m3_gpu(make_bf16(glob1_v, {1, 64}), 16);
            int32_t g0 = 0;
            auto tk1_buf = mx::allocator::malloc(sizeof(int32_t));
            std::memcpy(tk1_buf.buffer().raw_ptr(), &g0, sizeof(int32_t));
            Array tk1_arr(std::move(tk1_buf), {1, 1}, mx::int32);
            float s05 = 0.5f;
            auto sbuf = mx::allocator::malloc(sizeof(float));
            std::memcpy(sbuf.buffer().raw_ptr(), &s05, sizeof(float));
            Array sink05(std::move(sbuf), {1}, mx::float32);

            auto out_u = mx::contiguous(sparse_attn_gpu(
                q_arr, swa1_pk, glob1_pk, tk1_arr, sink05,
                0, 128, 136, 0, 0, false, true, 32, 16));
            mx::eval(out_u);
            const auto* got_u = reinterpret_cast<const uint16_t*>(out_u.data<mx::bfloat16_t>());
            const uint16_t expect_dim1 = ref::bf16_bits(0.6953125f);
            require_true(got_u[1] == expect_dim1,
                         "sparse_attn_gpu unified SWA+Global golden dim 1 must equal 0.6953125 (0x3f32)");

            auto ref_u = ref::sparse_attn_blocked64_ref(
                q_v, {swa1_v}, {0}, {glob1_v}, {0}, 0.5f);
            require_true(ref::bf16_bits(ref_u[1]) == expect_dim1,
                         "sparse_attn_blocked64_ref unified golden dim 1 must equal 0.6953125");
            for (int d = 0; d < 64; ++d) {
                require_true(got_u[d] == ref::bf16_bits(ref_u[static_cast<size_t>(d)]),
                             "sparse_attn_gpu unified golden must match reference at 0-ULP");
            }
        }

        // Mixed SWA+Global across 63/64/65 SWA-slot boundaries (start_pos=0 prefill with -1 padding)
        // plus decode-style start_pos=74 with leading -1 ring placeholders: 0-ULP vs reference.
        auto deq_swa = [](const Array& swa_pk, int rows) {
            const int stride = swa_pk.shape(1);
            std::vector<std::vector<float>> out(static_cast<size_t>(rows), std::vector<float>(64, 0.0f));
            for (int r = 0; r < rows; ++r) {
                const uint8_t* row = swa_pk.data<uint8_t>() + static_cast<size_t>(r) * stride;
                const uint8_t* sc = row + 64;
                for (int d = 0; d < 64; ++d) {
                    const float s = std::ldexp(1.0f, static_cast<int>(sc[d / 32]) - 127);
                    out[static_cast<size_t>(r)][static_cast<size_t>(d)] =
                        ref::bf16_round(quant::e4m3fn_to_f32(row[d]) * s);
                }
            }
            return out;
        };
        auto deq_glob = [](const Array& glob_pk, int rows) {
            const int stride = glob_pk.shape(1);
            std::vector<std::vector<float>> out(static_cast<size_t>(rows), std::vector<float>(64, 0.0f));
            std::vector<mx::bfloat16_t> tmp(64);
            for (int r = 0; r < rows; ++r) {
                quant::unpack_fp4_e4m3_row(glob_pk.data<uint8_t>() + static_cast<size_t>(r) * stride,
                                           64, 16, tmp.data());
                for (int d = 0; d < 64; ++d) {
                    out[static_cast<size_t>(r)][static_cast<size_t>(d)] = static_cast<float>(tmp[static_cast<size_t>(d)]);
                }
            }
            return out;
        };

        const int glob_n = 80;
        const int topk_k = 70;
        auto glob_raw = synth_array({glob_n, 64}, mx::bfloat16, 303u, 0.6f);
        auto glob_pk = mx::contiguous(quant::pack_fp4_e4m3_gpu(glob_raw, 16));
        auto sink_mix = synth_array({2}, mx::float32, 304u, 0.4f);
        mx::eval({glob_pk, sink_mix});
        auto glob_deq = deq_glob(glob_pk, glob_n);

        // 63 / 64 / 65 SWA-slot boundary prefill (start_pos = 0, seqlen = swa_s, window = 128).
        for (int swa_s : {63, 64, 65}) {
            auto q_b = synth_array({swa_s, 2, 64}, mx::bfloat16, static_cast<uint32_t>(310 + swa_s), 0.6f);
            auto swa_raw_b = synth_array({swa_s, 64}, mx::bfloat16, static_cast<uint32_t>(410 + swa_s), 0.6f);
            auto swa_pk_b = mx::contiguous(quant::pack_fp8_ue8m0_gpu(swa_raw_b, 32));
            std::vector<int32_t> tk_all(static_cast<size_t>(swa_s * topk_k), -1);
            for (int t = 0; t < swa_s; ++t) {
                for (int i = 0; i < topk_k; ++i) {
                    if (((t + i) % 7) != 3) {
                        tk_all[static_cast<size_t>(t * topk_k + i)] = (i * 11 + t * 3 + 5) % glob_n;
                    }
                }
            }
            auto tk_buf = mx::allocator::malloc(tk_all.size() * sizeof(int32_t));
            std::memcpy(tk_buf.buffer().raw_ptr(), tk_all.data(), tk_all.size() * sizeof(int32_t));
            Array tk_arr(std::move(tk_buf), {swa_s, topk_k}, mx::int32);

            auto out_b = mx::contiguous(sparse_attn_gpu(
                q_b, swa_pk_b, glob_pk, tk_arr, sink_mix,
                0, 128, 136, 0, 0, false, true, 32, 16));
            auto q_bf = mx::contiguous(mx::astype(q_b, mx::float32));
            mx::eval({out_b, swa_pk_b, q_bf});
            auto swa_deq_b = deq_swa(swa_pk_b, swa_s);

            const auto* got_b = reinterpret_cast<const uint16_t*>(out_b.data<mx::bfloat16_t>());
            for (int t : {0, 1, swa_s / 2, swa_s - 1}) {
                std::vector<int32_t> swa_slots(static_cast<size_t>(swa_s), -1);
                for (int s = 0; s <= t; ++s) swa_slots[static_cast<size_t>(s)] = s;
                std::vector<int32_t> tk_row(tk_all.begin() + t * topk_k, tk_all.begin() + (t + 1) * topk_k);
                for (int hd = 0; hd < 2; ++hd) {
                    const float* qp = q_bf.data<float>() + (t * 2 + hd) * 64;
                    std::vector<float> qh(qp, qp + 64);
                    auto ref_h = ref::sparse_attn_blocked64_ref(
                        qh, swa_deq_b, swa_slots, glob_deq, tk_row, sink_mix.data<float>()[hd]);
                    const uint16_t* gp = got_b + (t * 2 + hd) * 64;
                    for (int d = 0; d < 64; ++d) {
                        require_true(gp[d] == ref::bf16_bits(ref_h[static_cast<size_t>(d)]),
                                     "sparse_attn_gpu 63/64/65 boundary must match unified reference at 0-ULP");
                    }
                }
            }
        }

        // Decode-style start_pos=74 with window=128 (53 leading -1 ring slots + 75 SWA + 70 Global).
        const int swa_n = 75;
        auto q_mix = synth_array({1, 2, 64}, mx::bfloat16, 301u, 0.6f);
        auto swa_raw = synth_array({swa_n, 64}, mx::bfloat16, 302u, 0.6f);
        auto swa_pk = mx::contiguous(quant::pack_fp8_ue8m0_gpu(swa_raw, 32));
        std::vector<int32_t> tk_vec(static_cast<size_t>(topk_k), -1);
        for (int i = 0; i < topk_k; ++i) {
            if ((i % 7) != 3) {
                tk_vec[static_cast<size_t>(i)] = (i * 11 + 5) % glob_n;
            }
        }
        auto tk_buf = mx::allocator::malloc(tk_vec.size() * sizeof(int32_t));
        std::memcpy(tk_buf.buffer().raw_ptr(), tk_vec.data(), tk_vec.size() * sizeof(int32_t));
        Array tk_arr(std::move(tk_buf), {1, topk_k}, mx::int32);

        auto out_mix = mx::contiguous(sparse_attn_gpu(
            q_mix, swa_pk, glob_pk, tk_arr, sink_mix,
            swa_n - 1, 128, 136, 0, 0, false, true, 32, 16));
        auto q_mix_f = mx::contiguous(mx::astype(q_mix, mx::float32));
        mx::eval({out_mix, swa_pk, q_mix_f});
        auto swa_deq = deq_swa(swa_pk, swa_n);
        std::vector<int32_t> swa_slots_dec(128, -1);
        for (int r = 0; r < swa_n; ++r) {
            swa_slots_dec[static_cast<size_t>(128 - swa_n + r)] = r;
        }
        const auto* got_mix = reinterpret_cast<const uint16_t*>(out_mix.data<mx::bfloat16_t>());
        for (int hd = 0; hd < 2; ++hd) {
            std::vector<float> qh(q_mix_f.data<float>() + hd * 64, q_mix_f.data<float>() + (hd + 1) * 64);
            auto ref_h = ref::sparse_attn_blocked64_ref(
                qh, swa_deq, swa_slots_dec, glob_deq, tk_vec, sink_mix.data<float>()[hd]);
            for (int d = 0; d < 64; ++d) {
                require_true(got_mix[hd * 64 + d] == ref::bf16_bits(ref_h[static_cast<size_t>(d)]),
                             "sparse_attn_gpu mixed SWA+Global cross-64-block output must match reference at 0-ULP");
            }
        }
    }

    // 5. FP4 PackedKV byte widths (288 B main + 68 B index = 356 B -> 890 B/tok) & GPU vs CPU 0-ULP
    {
        Config prod = Config::production_40();
        require_true(prod.packed_global_kv_bytes_per_row() == 288, "prod main KV stride must be 288 B");
        require_true(prod.packed_index_k_bytes_per_row() == 68, "prod index K stride must be 68 B");
        require_true(prod.packed_swa_bytes_per_row() == 528, "prod SWA stride must be 528 B");
        require_true(3 * (288 + 68) / 2 + (288 + 68) == 890, "prod bytes/tok must be 890");

        std::vector<mx::bfloat16_t> row(512);
        for (int i = 0; i < 512; ++i) row[i] = mx::bfloat16_t(std::sin(i * 0.13f) * 3.0f);
        std::vector<uint8_t> packed_cpu(288);
        std::vector<mx::bfloat16_t> unpacked(512);
        quant::pack_fp4_e4m3_row(row.data(), 512, 16, packed_cpu.data());
        quant::unpack_fp4_e4m3_row(packed_cpu.data(), 512, 16, unpacked.data());
        std::vector<uint8_t> packed2(288);
        quant::pack_fp4_e4m3_row(unpacked.data(), 512, 16, packed2.data());
        require_true(packed_cpu == packed2, "FP4 E4M3 pack/unpack not idempotent");

        // GPU Metal kernel pack_fp4_e4m3_gpu must match CPU reference 0-ULP byte-for-byte!
        auto rbuf = mx::allocator::malloc(512 * sizeof(mx::bfloat16_t));
        std::memcpy(rbuf.buffer().raw_ptr(), row.data(), 512 * sizeof(mx::bfloat16_t));
        auto packed_gpu = mx::contiguous(quant::pack_fp4_e4m3_gpu(Array(std::move(rbuf), {1, 512}, mx::bfloat16), 16));
        mx::eval(packed_gpu);
        require_true(std::memcmp(packed_gpu.data<uint8_t>(), packed_cpu.data(), 288) == 0,
                     "GPU pack_fp4_e4m3_gpu diverged from CPU reference");
    }

    // 6. Engram exact IEEE copysign (+0.0 vs -0.0), eps=1e-20 per-stream RMSNorm, and token_mask == false
    {
        // Verify exact IEEE copysign on +0.0f and -0.0f
        std::array<float, 2> zeros{+0.0f, -0.0f};
        auto zbuf = mx::allocator::malloc(2 * sizeof(float));
        std::memcpy(zbuf.buffer().raw_ptr(), zeros.data(), 2 * sizeof(float));
        Array za(std::move(zbuf), {2}, mx::float32);
        auto mag = mx::sqrt(mx::maximum(mx::abs(za), Array(1e-6f, mx::float32)));
        auto cs = mx::contiguous(mx::sigmoid(detail::ieee_copysign_f32(mag, za)));
        mx::eval(cs);
        require_true(cs.data<float>()[0] > 0.5f && cs.data<float>()[1] < 0.5f,
                     "Engram IEEE copysign failed on +0.0 vs -0.0");

        // Verify token_mask == false forces g_c = 0.0 (pass-through 0-ULP)
        Model m = build_mini_model(cfg, 99u);
        auto h = synth_array({2, cfg.hc_mult, cfg.hidden_size}, mx::bfloat16, 123u, 0.5f);
        auto emb = synth_array({2, cfg.engram_n_cols * cfg.engram_head_dim}, mx::bfloat16, 456u, 0.5f);
        auto mbuf = mx::allocator::malloc(2);
        static_cast<bool*>(mbuf.buffer().raw_ptr())[0] = true;
        static_cast<bool*>(mbuf.buffer().raw_ptr())[1] = false;
        EngramLayerInput ein;
        ein.embeddings_bf16 = emb;
        ein.token_mask = Array(std::move(mbuf), {2}, mx::bool_);
        auto out = apply_engram(h, ein, m.weights, m.layer_key(1), cfg, true);
        // Row 1 (token_mask == false) must equal input h row 1 bit-for-bit!
        require_true(compare_exact_bf16(mx::slice(h, {1, 0, 0}, {2, cfg.hc_mult, cfg.hidden_size}),
                                        mx::slice(out, {1, 0, 0}, {2, cfg.hc_mult, cfg.hidden_size}),
                                        "Engram token_mask=false passthrough").equal,
                     "Engram token_mask=false modified hidden state");
        // Row 0 (token_mask == true) must match scalar reference.
        auto kv = m.weights.linear(mx::slice(emb, {0, 0}, {1, cfg.engram_n_cols * cfg.engram_head_dim}),
                                   m.layer_key(1) + ".engram.wkv", true);
        auto kv_f = mx::contiguous(mx::astype(kv, mx::float32));
        auto h0_f = mx::contiguous(mx::astype(mx::slice(h, {0, 0, 0}, {1, cfg.hc_mult, cfg.hidden_size}), mx::float32));
        auto qw_f = mx::contiguous(mx::astype(m.weights.get(m.layer_key(1) + ".engram.q_weight"), mx::float32));
        auto kw_f = mx::contiguous(mx::astype(m.weights.get(m.layer_key(1) + ".engram.k_weight"), mx::float32));
        auto out0_f = mx::contiguous(mx::astype(mx::slice(out, {0, 0, 0}, {1, cfg.hc_mult, cfg.hidden_size}), mx::float32));
        mx::eval(kv_f); mx::eval(h0_f); mx::eval(qw_f); mx::eval(kw_f); mx::eval(out0_f);
        const int hcd = cfg.hc_mult * cfg.hidden_size;
        auto ref_e = ref::engram_ref(
            std::vector<float>(h0_f.data<float>(), h0_f.data<float>() + hcd),
            std::vector<float>(kv_f.data<float>(), kv_f.data<float>() + hcd),
            std::vector<float>(kv_f.data<float>() + hcd, kv_f.data<float>() + hcd + cfg.hidden_size),
            std::vector<float>(qw_f.data<float>(), qw_f.data<float>() + hcd),
            std::vector<float>(kw_f.data<float>(), kw_f.data<float>() + hcd),
            cfg.hc_mult, cfg.hidden_size, cfg.norm_eps, true);
        for (int i = 0; i < hcd; ++i) {
            require_true(std::fabs(out0_f.data<float>()[i] - ref_e[i]) <= 1e-2f, "Engram row 0 ref mismatch");
        }
    }
    // Affine rows and their image mask follow a ragged cohort's lane order.
    {
        constexpr int layer = 1;
        constexpr int group_size = 32;
        constexpr int bits = 4;
        const auto model = build_mini_model(cfg, 210u);
        const int width = cfg.engram_n_cols * cfg.engram_head_dim;
        const auto dense = synth_array({3, width}, mx::bfloat16, 211u, 0.5f);
        const auto packed = mx::quantize(dense, group_size, bits, "affine");
        const std::array<uint8_t, 3> mask{1, 0, 1};
        EngramBatchInput batch;
        batch.by_layer.emplace(layer, EngramLayerInput{
            .token_mask = Array(mask.data(), {3}, mx::bool_),
            .affine_weights = packed[0],
            .affine_scales = packed[1],
            .affine_biases = packed[2],
            .affine_bits = bits,
            .affine_group_size = group_size,
        });
        const std::array<size_t, 2> caller_by_lane{1, 0};
        const std::array<int, 2> lane_lengths{1, 2};
        const auto affine = batch.resolve(layer, 0, caller_by_lane, lane_lengths);
        require_true(affine.has_value(), "missing affine Engram layer");

        const auto dequantized = mx::dequantize(packed[0], packed[1], packed[2],
                                               group_size, bits, "affine", std::nullopt, mx::bfloat16);
        const std::array<int, 3> row_order{2, 0, 1};
        const std::array<uint8_t, 3> reordered_mask{1, 1, 0};
        const EngramLayerInput reference{
            .embeddings_bf16 = mx::take(dequantized, Array(row_order.data(), {3}, mx::int32), 0),
            .token_mask = Array(reordered_mask.data(), {3}, mx::bool_),
        };
        const auto h = synth_array({3, cfg.hc_mult, cfg.hidden_size}, mx::bfloat16, 212u, 0.5f);
        const auto out = apply_engram(h, *affine, model.weights, model.layer_key(layer), cfg, true);
        const auto expected = apply_engram(h, reference, model.weights, model.layer_key(layer), cfg, true);
        require_true(compare_exact_bf16(out, expected, "affine Engram reordered cohort").equal,
                     "affine Engram must match reordered BF16 embeddings at 0 ULP");
        const mx::Shape start{2, 0, 0}, end{3, cfg.hc_mult, cfg.hidden_size};
        require_true(compare_exact_bf16(mx::slice(out, start, end), mx::slice(h, start, end),
                                        "affine Engram image row").equal,
                     "affine Engram must preserve the masked image row at 0 ULP");
    }
    std::printf("[Gate A] PASS\n");
}

void test_cone_chunk_grid() {
    // Keep the unused buffers from one parity case from accumulating across the matrix.
    const auto cache_limit = mx::set_cache_limit(size_t{128} << 20);
    // Preserve all 40 layers, the owner topology and the production cone radius.
    // Narrow synthetic tensors keep the entire matrix runnable on one GPU.
    auto cfg = Config::production_40();
    cfg.hidden_size = 64;
    cfg.vocab_size = 256;
    cfg.num_heads = 8;
    cfg.head_dim = 64;
    cfg.rope_head_dim = 32;
    cfg.q_lora_rank = 64;
    cfg.o_groups = 2;
    cfg.o_lora_rank = 32;
    cfg.moe_experts = 8;
    cfg.moe_topk = 2;
    cfg.moe_inter_dim = 64;
    cfg.index_n_heads = 4;
    cfg.index_head_dim = 64;
    cfg.index_topk = 16;
    cfg.candidate_topk_blocks = 32;
    cfg.max_position_embeddings = 32768;
    const auto model = build_mini_model(cfg, 3501u);
    const auto run = [&](const Model& model, int chunk, int rows, int width, int evicted = 0, bool rotate = false) {
        const auto& cfg = model.config;
        const SnapshotIdentity identity{3501u, config_digest(cfg), vf::precision::exact, kSnapshotVersion};
        std::vector<Session> stock, cone;
        stock.reserve(width);
        cone.reserve(width);
        std::vector<Session*> stock_lanes, cone_lanes;
        for (int lane = 0; lane < width; ++lane) {
            stock_lanes.push_back(&stock.emplace_back(cfg));
            cone_lanes.push_back(&cone.emplace_back(cfg));
        }

        std::vector<Array> stock_logits, cone_logits;
        for (int start = 0; start < rows; start += chunk) {
            const int end = std::min(start + chunk, rows);
            const bool final = end == rows;
            std::vector<PrefillSegment> segments;
            for (int lane = 0; lane < width; ++lane) {
                const int len = end - start - (final ? std::min(end - start - 1, lane * 3) : 0);
                std::vector<int32_t> tokens(len);
                std::vector<uint8_t> images(len);
                for (int t = 0; t < len; ++t) {
                    tokens[t] = ((start + t) * 17 + lane * 31 + 7) % cfg.vocab_size;
                    images[t] = ((start + t + lane) % 29 == 0) ? 1 : 0;
                }
                segments.push_back({.tokens = std::move(tokens), .is_image = std::move(images),
                                    .flush_cone = final, .emit_logits = final});
            }
            EngramBatchInput engram;
            std::vector<Array> embeddings;
            const int rotation = rotate ? (start / chunk + (final ? 1 : 0)) % width : 0;
            if (rotate) {
                const int dim = cfg.engram_n_cols * cfg.engram_head_dim;
                for (int lane = 0; lane < width; ++lane) {
                    const int count = static_cast<int>(segments[lane].tokens.size());
                    embeddings.push_back(synth_array({count, dim}, mx::bfloat16,
                                                     4201u + start + lane * 1579, 0.25f));
                }
                std::rotate(embeddings.begin(), embeddings.begin() + rotation, embeddings.end());
                const auto make_input = [](const std::vector<Array>& rows) -> EngramLayerInput {
                    auto packed = mx::concatenate(rows, 0);
                    auto mask = mx::not_equal(mx::remainder(mx::arange(packed.shape(0), mx::int32), Array(3)),
                                             Array(0));
                    return {std::move(packed), std::nullopt, std::nullopt, std::move(mask)};
                };
                auto input = make_input(embeddings);
                engram.by_layer.emplace(cfg.engram_layers.front(), input);
                engram.provider = [&embeddings, input = std::move(input)](int, int,
                    std::span<const size_t> caller_by_lane) -> std::optional<EngramLayerInput> {
                    if (caller_by_lane.empty()) return input;
                    std::vector<Array> rows;
                    std::vector<Array> masks;
                    std::vector<int> starts{0};
                    for (const auto& lane : embeddings) starts.push_back(starts.back() + lane.shape(0));
                    for (size_t caller : caller_by_lane) {
                        rows.push_back(embeddings[caller]);
                        masks.push_back(mx::slice(*input.token_mask, {starts[caller]}, {starts[caller + 1]}));
                    }
                    return EngramLayerInput{mx::concatenate(rows, 0), std::nullopt, std::nullopt,
                                             mx::concatenate(masks, 0)};
                };
                std::rotate(segments.begin(), segments.begin() + rotation, segments.end());
                std::rotate(stock_lanes.begin(), stock_lanes.begin() + rotation, stock_lanes.end());
                std::rotate(cone_lanes.begin(), cone_lanes.begin() + rotation, cone_lanes.end());
            }
            const auto* input = rotate ? &engram : nullptr;
            forward_prefill_cohort(model, stock_lanes, segments, input, vf::precision::exact, false, stock_logits);
            forward_prefill_cohort(model, cone_lanes, segments, input, vf::precision::exact, true, cone_logits);
            if (rotation != 0) {
                std::rotate(stock_logits.begin(), stock_logits.end() - rotation, stock_logits.end());
                std::rotate(cone_logits.begin(), cone_logits.end() - rotation, cone_logits.end());
                std::rotate(stock_lanes.begin(), stock_lanes.end() - rotation, stock_lanes.end());
                std::rotate(cone_lanes.begin(), cone_lanes.end() - rotation, cone_lanes.end());
            }
            if (!final) {
                for (const auto& session : cone) {
                    require_true(session.cone.active != nullptr, "stable cohort flushed before the end");
                }
            }
        }

        std::vector<Session> restored;
        restored.reserve(width);
        std::vector<Session*> restored_lanes;
        for (int lane = 0; lane < width; ++lane) {
            require_true(compare_exact_f32(stock_logits[lane], cone_logits[lane], "40-layer cone prefill").equal,
                         "cone changed final logits");
            for (int s = 0; s < cfg.dspark_num_stages; ++s) {
                const auto& expected = stock[lane].dspark_rings[s];
                const auto& actual = cone[lane].dspark_rings[s];
                require_true(expected.length() == actual.length() &&
                                 compare_exact_bf16(expected.ring_array(), actual.ring_array(), "DSpark ring").equal,
                             "cone changed the DSpark ring");
            }
            require_true(cone[lane].cone.evicted_chunks == static_cast<uint64_t>(evicted) &&
                         cone[lane].cone.skipped_upper_rows == static_cast<uint64_t>(evicted * chunk),
                         "cone did not skip the expected whole prefill chunks");
            require_true(!cone[lane].cone.active, "final logits left deferred state");
            const auto blocks = export_blocks(cone[lane], identity);
            const auto anchor = export_anchor(cone[lane], identity);
            require_true(blocks == export_blocks(stock[lane], identity) &&
                         anchor == export_anchor(stock[lane], identity),
                         "cone changed saved prefill state, including the live SWA windows");
            restored_lanes.push_back(&restored.emplace_back(cfg));
            import_snapshot(restored.back(), blocks, anchor, identity);
        }

        std::vector<PrefillSegment> suffix;
        for (int lane = 0; lane < width; ++lane) {
            suffix.push_back({.tokens = {3, 29, 51 + lane}, .is_image = {}});
        }
        std::vector<Array> restored_logits;
        forward_prefill_cohort(model, stock_lanes, suffix, nullptr, vf::precision::exact, false, stock_logits);
        forward_prefill_cohort(model, cone_lanes, suffix, nullptr, vf::precision::exact, true, cone_logits);
        forward_prefill_cohort(model, restored_lanes, suffix, nullptr, vf::precision::exact, true, restored_logits);
        for (int lane = 0; lane < width; ++lane) {
            require_true(compare_exact_f32(stock_logits[lane], cone_logits[lane], "40-layer cone suffix").equal &&
                         compare_exact_f32(stock_logits[lane], restored_logits[lane], "40-layer restored suffix").equal,
                         "cone changed suffix logits after snapshot restore");
        }

        for (int step = 0; step < 8; ++step) {
            std::vector<int32_t> tokens;
            for (int lane = 0; lane < width; ++lane) tokens.push_back(step * 11 + lane * 19 + 3);
            Array expected(0.0f), actual(0.0f), resumed(0.0f);
            forward_decode_batch(model, stock_lanes, tokens, nullptr, nullptr, vf::precision::exact, expected);
            forward_decode_batch(model, cone_lanes, tokens, nullptr, nullptr, vf::precision::exact, actual);
            forward_decode_batch(model, restored_lanes, tokens, nullptr, nullptr, vf::precision::exact, resumed);
            require_true(compare_exact_f32(expected, actual, "40-layer cone decode").equal &&
                         compare_exact_f32(expected, resumed, "40-layer restored cone decode").equal,
                         "cone changed subsequent decode logits");
        }
        for (int lane = 0; lane < width; ++lane) {
            const auto expected = export_anchor(stock[lane], identity);
            require_true(expected == export_anchor(cone[lane], identity) &&
                         expected == export_anchor(restored[lane], identity),
                         "cone changed subsequent decode state");
        }
        std::printf("[Cone] layers=%d chunk=%d rows=%d width=%d%s evicted_chunks=%d skipped_upper_rows_per_lane=%d 0-ULP\n",
                    cfg.num_layers, chunk, rows, width, rotate ? " rotating" : "", evicted, evicted * chunk);
        std::fflush(stdout);
    };

    for (int chunk : {256, 512, 1024}) {
        for (int width : {1, 2, 3, 4}) run(model, chunk, chunk + 17, width);
    }
    for (int rows : {2541, 2668, 2669}) run(model, 1024, rows, 1);
    for (int width : {1, 4}) {
        run(model, 512, 6 * 512 + 17, width);
        run(model, 512, 8 * 512 + 17, width, 2);
    }
    run(model, 512, 8 * 512 + 17, 4, 2, true);
    run(model, 1024, 8192 + 17, 1, 5);

    // Cover the three late target taps and all physical draft ring slots.
    cfg.dspark_num_stages = 3;
    cfg.dspark_noise_token_id = cfg.vocab_size - 1;
    cfg.dspark_target_layer_ids = {37, 38, 39};
    cfg.dspark_n_routed_experts = cfg.moe_experts;
    cfg.dspark_num_experts_per_tok = cfg.moe_topk;
    auto draft = build_mini_model(cfg, 3501u);
    const auto attn = draft.layer_key(0) + ".attn";
    const auto mtp = draft.key("mtp.");
    for (int stage = 0; stage < cfg.dspark_num_stages; ++stage) {
        const auto name = mtp + std::to_string(stage) + ".attn";
        insert_tensor(draft.weights, name + ".wkv.weight", draft.weights.get(attn + ".wkv.weight"));
        insert_tensor(draft.weights, name + ".kv_norm.weight", draft.weights.get(attn + ".kv_norm.weight"));
    }
    insert_tensor(draft.weights, mtp + "0.main_proj.weight",
                  synth_array({cfg.hidden_size, 3 * cfg.hidden_size}, mx::bfloat16, 3502u, 0.08f));
    insert_tensor(draft.weights, mtp + "0.main_norm.weight", mx::ones({cfg.hidden_size}, mx::bfloat16));
    run(draft, 2048, 4732, 1, 1);
    run(draft, 2048, 8192, 2, 2);
    run(draft, 1024, 16384, 4, 13);

    // Dropping a pending lane must leave enough state to replay its peers'
    // original grids. A lagging lane can also force an early grouped flush.
    for (bool lagging : {false, true}) {
        auto mini = Config::mini_4();
        mini.prefill_chunk_rows = 8;
        const auto lifecycle_model = build_mini_model(mini, 3503u);
        std::array<Session, 4> stock{Session(mini), Session(mini), Session(mini), Session(mini)};
        std::array<std::optional<Session>, 4> cone;
        std::vector<Session*> stocks, cones;
        for (size_t lane = 0; lane < cone.size(); ++lane) {
            stocks.push_back(&stock[lane]);
            cones.push_back(&cone[lane].emplace(mini));
        }
        std::vector<Array> expected, actual;
        uint64_t initial_id = 0;
        for (int step = 0; step < (lagging ? 4 : 8); ++step) {
            std::vector<PrefillSegment> segments;
            for (int lane = 0; lane < 4; ++lane) {
                const int len = lagging && lane == 1 ? 1 : 8;
                std::vector<int32_t> tokens(len);
                for (int t = 0; t < len; ++t) tokens[t] = step * 7 + lane * 19 + t;
                segments.push_back({.tokens = std::move(tokens), .is_image = {}, .flush_cone = false,
                                    .emit_logits = false});
            }
            forward_prefill_cohort(lifecycle_model, stocks, segments, nullptr, vf::precision::exact, false, expected);
            forward_prefill_cohort(lifecycle_model, cones, segments, nullptr, vf::precision::exact, true, actual);
            if (step == 0) initial_id = cone_cohort_id(*cone[0]);
        }
        for (const auto& lane : cone) {
            const uint64_t id = cone_cohort_id(*lane);
            require_true(id != 0 && (lagging ? (id != initial_id) : (id == initial_id)),
                         "cohort must restart immediately when a slow lane pins the ring");
            require_true(lane->cone.evicted_chunks == (lagging ? 0u : 5u),
                         "unexpected whole chunk eviction before the cohort changes");
        }
        stocks.erase(stocks.begin() + 1);
        cones.erase(cones.begin() + 1);
        cone[1].reset();
        std::vector<PrefillSegment> tail;
        for (int lane = 0; lane < 3; ++lane) {
            tail.push_back({.tokens = {11 + lane, 43 + lane, 72 + lane}, .is_image = {}});
        }
        forward_prefill_cohort(lifecycle_model, stocks, tail, nullptr, vf::precision::exact, false, expected);
        forward_prefill_cohort(lifecycle_model, cones, tail, nullptr, vf::precision::exact, true, actual);
        for (size_t lane = 0; lane < cones.size(); ++lane) {
            require_true(compare_exact_f32(expected[lane], actual[lane], "cone cohort change").equal,
                         "changing cone cohort lanes changed logits");
        }
        std::printf("[Cone] %s fallback 0-ULP\n", lagging ? "lagging lane" : "cancelled lane");
    }

    // A cohort keeps one nonzero id while any lane holds it. Flushing one lane
    // leaves its peers on the old id, and the next shared chunk starts a new id.
    {
        auto mini = Config::mini_4();
        mini.prefill_chunk_rows = 8;
        const auto id_model = build_mini_model(mini, 3504u);
        std::array<Session, 4> lanes{Session(mini), Session(mini), Session(mini), Session(mini)};
        std::vector<Session*> group;
        for (auto& lane : lanes) group.push_back(&lane);
        std::vector<Array> logits;
        const auto step = [&](int base, vf::precision::Plan plan = vf::precision::exact) {
            std::vector<PrefillSegment> segments;
            for (int lane = 0; lane < 4; ++lane) {
                std::vector<int32_t> tokens(8);
                for (int t = 0; t < 8; ++t) tokens[t] = base + lane * 13 + t;
                segments.push_back({.tokens = std::move(tokens), .is_image = {}, .flush_cone = false,
                                    .emit_logits = false});
            }
            forward_prefill_cohort(id_model, group, segments, nullptr, plan, true, logits);
        };
        require_true(cone_cohort_id(lanes[0]) == 0, "fresh session reported a cohort");
        step(3);
        const uint64_t first = cone_cohort_id(lanes[0]);
        step(29);
        for (const auto& lane : lanes) {
            require_true(first != 0 && cone_cohort_id(lane) == first, "cohort lanes disagree on the cohort id");
        }
        flush_cone_tail(id_model, lanes[0], vf::precision::exact);
        require_true(cone_cohort_id(lanes[0]) == 0, "flushed lane still reports its cohort");
        for (size_t lane = 1; lane < lanes.size(); ++lane) {
            require_true(cone_cohort_id(lanes[lane]) == first, "flushing one lane released its peers");
        }
        step(57);
        const uint64_t second = cone_cohort_id(lanes[0]);
        for (const auto& lane : lanes) {
            require_true(second != 0 && second != first && cone_cohort_id(lane) == second,
                         "a new shared chunk did not start a new cohort id");
        }
        step(81, vf::precision::c_ds41_prefill);
        const uint64_t candidate = cone_cohort_id(lanes[0]);
        for (const auto& lane : lanes) {
            require_true(candidate != 0 && candidate != second && cone_cohort_id(lane) == candidate,
                         "plan change did not flush the exact cone and open a candidate cone");
        }
        step(99, vf::precision::c_ds41_prefill);
        for (const auto& lane : lanes) {
            require_true(cone_cohort_id(lane) == candidate, "candidate cone did not stay active");
        }
        step(113);
        const uint64_t resumed = cone_cohort_id(lanes[0]);
        for (const auto& lane : lanes) {
            require_true(resumed != 0 && resumed != candidate && cone_cohort_id(lane) == resumed,
                         "plan change did not flush the candidate cone and open an exact cone");
        }
        std::printf("[Cone] cohort ids first=%llu second=%llu\n", static_cast<unsigned long long>(first),
                    static_cast<unsigned long long>(second));
    }

    // A full-logit call first materializes older deferred state, then runs its
    // own entire trunk and emits one logit row per token.
    auto mini = Config::mini_4();
    const auto mini_model = build_mini_model(mini, 3502u);
    for (int width : {1, 4}) run(mini_model, 7, 52, width, 4);
    Session stock(mini), cone(mini);
    std::vector<Session*> stock_lane{&stock}, cone_lane{&cone};
    std::vector<Array> stock_logits, cone_logits;
    const std::vector<PrefillSegment> first{
        {.tokens = {9, 17, 23, 32, 71}, .is_image = {}, .flush_cone = false, .emit_logits = false},
    };
    const std::vector<PrefillSegment> second{
        {.tokens = {21, 45, 64}, .is_image = {}, .full_logits = true},
    };
    forward_prefill_cohort(mini_model, stock_lane, first, nullptr, vf::precision::exact, false, stock_logits);
    forward_prefill_cohort(mini_model, cone_lane, first, nullptr, vf::precision::exact, true, cone_logits);
    require_true(cone.cone.active != nullptr, "expected deferred cone before full-logit call");
    forward_prefill_cohort(mini_model, stock_lane, second, nullptr, vf::precision::exact, false, stock_logits);
    forward_prefill_cohort(mini_model, cone_lane, second, nullptr, vf::precision::exact, true, cone_logits);
    require_true(!cone.cone.active && cone_logits[0].shape(0) == 3 &&
                 compare_exact_f32(stock_logits[0], cone_logits[0], "full-logit cone bypass").equal,
                 "full-logit call did not preserve the stock trunk");
    mx::set_cache_limit(cache_limit);
}

// ============================================================================
// Gate (b): 4-layer mini CED 2+2: unchunked vs chunked vs DS_CONE vs ragged W=2/3/4 vs snapshot (0 ULP)
// ============================================================================
void test_gate_b_mini_ced_parity() {
    std::printf("[Gate B] Mini 4-layer CED 2+2 0-ULP parity (chunks, DS_CONE, ragged W=2/3/4, snapshot)...\n");
    Config cfg = Config::mini_4();
    Model model = build_mini_model(cfg, 2026u);
    require_true(model.weight_bytes() > 0, "weight_bytes must be positive");

    // 35-token prompt (> cone_rows=22, > window_size=8, odd length to exercise ratio-2 odd tail!)
    const int prompt_len = 35;
    std::vector<int32_t> prompt(prompt_len);
    for (int i = 0; i < prompt_len; ++i) {
        prompt[i] = (i * 17 + 5) % cfg.vocab_size;
    }

    // 1. Reference: unchunked single-shot full 4-layer prefill + 4 decode steps.
    Session ref_sess(cfg);
    std::vector<Session*> ref_sv{&ref_sess};
    std::vector<Array> ref_prefill_lg;
    forward_prefill_cohort(model, ref_sv, {{prompt, {}, true, false}}, nullptr,
                           vf::precision::exact, false, ref_prefill_lg);
    std::vector<Array> ref_decode_lg;
    for (int step = 0; step < 4; ++step) {
        Array lg(0.0f);
        forward_decode_batch(model, ref_sv, {(step * 31 + 9) % cfg.vocab_size}, nullptr, nullptr,
                             vf::precision::exact, lg);
        ref_decode_lg.push_back(lg);
    }

    const auto prefill_chunks = [&](Session& session, int chunk, bool use_cone) {
        std::vector<Session*> sessions{&session};
        Array last(0.0f);
        for (int off = 0; off < prompt_len; off += chunk) {
            const int end = std::min(off + chunk, prompt_len);
            const bool final = end == prompt_len;
            std::vector<Array> logits;
            forward_prefill_cohort(model, sessions,
                {{{prompt.begin() + off, prompt.begin() + end}, {}, final, false, final}},
                nullptr, vf::precision::exact, use_cone, logits);
            last = logits[0];
        }
        mx::eval(last);
        return last;
    };

    // Compare fixed grids bitwise. Very narrow matrices can select a different MLX
    // reduction than a wide prefill, so their reference uses the same chunk grid.
    for (int chunk : {1, 2, 3, 5, 7, 8, 16}) {
        Session s(cfg);
        Session same_grid(cfg);
        std::vector<Session*> sv{&s}, rv{&same_grid};
        auto last_lg = prefill_chunks(s, chunk, false);
        auto expected = prefill_chunks(same_grid, chunk, false);
        const auto label = "chunk=" + std::to_string(chunk);
        require_true(compare_exact_f32(expected, last_lg, label + " fixed-grid prefill").equal,
                     "repeated prefill grid diverged");
        if (chunk > 2) {
            require_true(compare_exact_f32(ref_prefill_lg[0], last_lg, label + " wide prefill").equal,
                         "wide chunked prefill diverged");
        }
        for (int step = 0; step < 4; ++step) {
            Array actual(0.0f), reference(0.0f);
            const auto token = (step * 31 + 9) % cfg.vocab_size;
            forward_decode_batch(model, sv, {token}, nullptr, nullptr, vf::precision::exact, actual);
            forward_decode_batch(model, rv, {token}, nullptr, nullptr, vf::precision::exact, reference);
            require_true(compare_exact_f32(reference, actual, label + " fixed-grid decode").equal,
                         "decode after a repeated prefill grid diverged");
            if (chunk > 2) {
                require_true(compare_exact_f32(ref_decode_lg[step], actual, label + " wide decode").equal,
                             "decode after wide chunked prefill diverged");
            }
        }
    }

    // 3. DS_CONE chunked prefill (chunk=5, chunk=8, chunk=13) -> 0-ULP vs full 4-layer!
    for (int chunk : {5, 8, 13}) {
        Session s(cfg);
        std::vector<Session*> sv{&s};
        Array last_lg(0.0f);
        for (int off = 0; off < prompt_len; off += chunk) {
            const int end = std::min(off + chunk, prompt_len);
            const bool is_last = (end == prompt_len);
            std::vector<int32_t> seg(prompt.begin() + off, prompt.begin() + end);
            std::vector<Array> lg;
            forward_prefill_cohort(model, sv, {{seg, {}, is_last, false}}, nullptr,
                                   vf::precision::exact, true, lg);
            if (is_last) last_lg = lg[0];
        }
        require_true(compare_exact_f32(ref_prefill_lg[0], last_lg,
                                       "DS_CONE chunk=" + std::to_string(chunk) + " prefill").equal,
                     "DS_CONE prefill diverged from full");
        for (int step = 0; step < 4; ++step) {
            Array lg(0.0f);
            forward_decode_batch(model, sv, {(step * 31 + 9) % cfg.vocab_size}, nullptr, nullptr,
                                 vf::precision::exact, lg);
            require_true(compare_exact_f32(ref_decode_lg[step], lg,
                                           "DS_CONE chunk=" + std::to_string(chunk) + " decode " + std::to_string(step)).equal,
                         "DS_CONE decode diverged from full");
        }
    }

    // Nonterminal chunks can run without the vocabulary head or a logits fence.
    {
        auto no_head = make_mini_model_variant(model);
        no_head.weights.tensors.erase(model.key("head.weight"));
        for (bool use_cone : {false, true}) {
            Session s(cfg);
            std::vector<Session*> sessions{&s};
            std::vector<Array> logits;
            for (int block = 0; block < 5; ++block) {
                const auto start = prompt.begin() + block * 7;
                const bool flush = block == 4;
                forward_prefill_cohort(no_head, sessions,
                    {{{start, start + 7}, {}, flush, false, false}}, nullptr,
                    vf::precision::exact, use_cone, logits);
                require_true(logits[0].ndim() == 0, "nonterminal prefill emitted logits");
                require_true(s.cursor == (block + 1) * 7, "nonterminal prefill lost its cursor");
                const int layers = s.cone.active ? cfg.candidate_source_layer : cfg.num_layers;
                for (int l = 0; l < layers; ++l) {
                    require_true(s.swa_rings[l].ring_array().is_available(), "SWA ring was not materialized");
                }
                for (const auto& pool : s.global_pools) {
                    if (const auto* slab = pool.page_ptr(0)) {
                        require_true(slab->main_bytes.is_available() && slab->index_bytes.is_available(),
                                     "global KV slab was not materialized");
                    }
                }
                for (const auto& pending : s.ratio2_pending) {
                    if (pending.has_pending) {
                        require_true(pending.kv_f32->is_available() && pending.score_f32->is_available(),
                                     "ratio-2 tail was not materialized");
                        require_true(pending.kv_f32->buffer_size() <= 2 * pending.kv_f32->nbytes() &&
                                         pending.score_f32->buffer_size() <= 2 * pending.score_f32->nbytes(),
                                     "ratio-2 prefill tail retained the projection buffer");
                    }
                }
                require_true(static_cast<bool>(s.cone.active) == (use_cone && !flush),
                             "nonterminal prefill changed its flush boundary");
            }
            require_true(!s.cone.active, "anchor still has an active cone");
            bool rejected = false;
            try { s.set_context_limit(s.cursor - 1); } catch (const std::invalid_argument&) {
                rejected = true;
            }
            require_true(rejected && s.context_limit >= s.cursor, "lease shrank below the cursor");
        }
    }

    // Preserve the one-row projection grid in the last deferred chunk.
    {
        Session stock(cfg), cone(cfg);
        auto stock_logits = prefill_chunks(stock, 17, false);
        auto cone_logits = prefill_chunks(cone, 17, true);
        require_true(compare_exact_f32(stock_logits, cone_logits, "DS_CONE one-row tail").equal,
                     "one-row tail diverged from deferred replay");
    }

    // 4. Ragged W = 2, 3, 4 shared-weight prefill cohort + batched decode -> 0-ULP vs W = 1!
    for (int W : {2, 3, 4}) {
        std::vector<std::vector<int32_t>> lane_prompts(static_cast<size_t>(W));
        std::vector<Session> w1_sessions;
        std::vector<Array> w1_prefill;
        std::vector<Array> w1_decode;
        for (int lane = 0; lane < W; ++lane) {
            // Keep per-lane rows above MLX's narrow-M split-K threshold (16) while mixing odd/even lengths.
            const int len = 17 + lane * 4;
            lane_prompts[lane].resize(len);
            for (int t = 0; t < len; ++t) {
                lane_prompts[lane][t] = ((lane + 1) * 29 + t * 13) % cfg.vocab_size;
            }
            w1_sessions.emplace_back(cfg);
            std::vector<Session*> sv{&w1_sessions.back()};
            std::vector<Array> lg;
            forward_prefill_cohort(model, sv, {{lane_prompts[lane], {}, true, false}}, nullptr,
                                   vf::precision::exact, false, lg);
            w1_prefill.push_back(lg[0]);
            Array dlg(0.0f);
            forward_decode_batch(model, sv, {(lane * 7 + 3) % cfg.vocab_size}, nullptr, nullptr,
                                 vf::precision::exact, dlg);
            w1_decode.push_back(dlg);
        }

        // Now run all W lanes together in one ragged cohort + one batched decode.
        std::vector<Session> batch_sessions;
        std::vector<Session*> bptrs;
        std::vector<PrefillSegment> bsegs;
        std::vector<int32_t> dtoks;
        for (int lane = 0; lane < W; ++lane) {
            batch_sessions.emplace_back(cfg);
        }
        for (int lane = 0; lane < W; ++lane) {
            bptrs.push_back(&batch_sessions[lane]);
            bsegs.push_back({lane_prompts[lane], {}, true, false});
            dtoks.push_back((lane * 7 + 3) % cfg.vocab_size);
        }
        std::vector<Array> batch_prefill;
        forward_prefill_cohort(model, bptrs, bsegs, nullptr, vf::precision::exact, false, batch_prefill);
        for (int lane = 0; lane < W; ++lane) {
            require_true(compare_exact_f32(w1_prefill[lane], batch_prefill[lane],
                                           "ragged W=" + std::to_string(W) + " lane=" + std::to_string(lane) + " prefill").equal,
                         "ragged cohort prefill diverged from W=1");
        }
        Array batch_decode(0.0f);
        forward_decode_batch(model, bptrs, dtoks, nullptr, nullptr, vf::precision::exact, batch_decode);
        for (int lane = 0; lane < W; ++lane) {
            auto row = mx::slice(batch_decode, {lane, 0}, {lane + 1, cfg.vocab_size});
            require_true(compare_exact_f32(w1_decode[lane], row,
                                           "ragged W=" + std::to_string(W) + " lane=" + std::to_string(lane) + " decode").equal,
                         "batched decode diverged from W=1");
        }
    }

    // 4b. W=4 equal-length (128, 256) and ragged (>=128) cohort prefill + decode 0-ULP on full logits and live state
    const std::array<std::pair<std::string, std::array<int, 4>>, 3> w4_cases{{
        {"W4-equal-128", {128, 128, 128, 128}},
        {"W4-equal-256", {256, 256, 256, 256}},
        {"W4-ragged>=128", {128, 133, 140, 151}},
    }};
    for (const auto& [tag, lens] : w4_cases) {
        std::vector<std::vector<int32_t>> lane_prompts(4);
        std::vector<Session> w1_sessions;
        std::vector<Array> w1_prefill;
        std::vector<Array> w1_decode;
        for (int lane = 0; lane < 4; ++lane) {
            lane_prompts[static_cast<size_t>(lane)].resize(static_cast<size_t>(lens[static_cast<size_t>(lane)]));
            for (int t = 0; t < lens[static_cast<size_t>(lane)]; ++t) {
                lane_prompts[static_cast<size_t>(lane)][static_cast<size_t>(t)] =
                    ((lane + 3) * 37 + t * 11) % cfg.vocab_size;
            }
            w1_sessions.emplace_back(cfg);
            std::vector<Session*> sv{&w1_sessions.back()};
            std::vector<Array> lg;
            forward_prefill_cohort(model, sv, {{lane_prompts[static_cast<size_t>(lane)], {}, true, true}},
                                   nullptr, vf::precision::exact, false, lg);
            w1_prefill.push_back(lg[0]);
            Array dlg(0.0f);
            forward_decode_batch(model, sv, {(lane * 13 + 5) % cfg.vocab_size}, nullptr, nullptr,
                                 vf::precision::exact, dlg);
            w1_decode.push_back(dlg);
        }

        std::vector<Session> batch_sessions;
        std::vector<Session*> bptrs;
        std::vector<PrefillSegment> bsegs;
        std::vector<int32_t> dtoks;
        for (int lane = 0; lane < 4; ++lane) {
            batch_sessions.emplace_back(cfg);
        }
        for (int lane = 0; lane < 4; ++lane) {
            bptrs.push_back(&batch_sessions[static_cast<size_t>(lane)]);
            bsegs.push_back({lane_prompts[static_cast<size_t>(lane)], {}, true, true});
            dtoks.push_back((lane * 13 + 5) % cfg.vocab_size);
        }
        std::vector<Array> batch_prefill;
        forward_prefill_cohort(model, bptrs, bsegs, nullptr, vf::precision::exact, false, batch_prefill);
        for (int lane = 0; lane < 4; ++lane) {
            require_true(compare_exact_f32(w1_prefill[static_cast<size_t>(lane)],
                                           batch_prefill[static_cast<size_t>(lane)],
                                           tag + " lane=" + std::to_string(lane) + " full logits").equal,
                         "hoisted cohort prefill full logits diverged from W=1");
        }
        Array batch_decode(0.0f);
        forward_decode_batch(model, bptrs, dtoks, nullptr, nullptr, vf::precision::exact, batch_decode);
        for (int lane = 0; lane < 4; ++lane) {
            auto row = mx::slice(batch_decode, {lane, 0}, {lane + 1, cfg.vocab_size});
            require_true(compare_exact_f32(w1_decode[static_cast<size_t>(lane)], row,
                                           tag + " lane=" + std::to_string(lane) + " decode").equal,
                         "hoisted cohort decode diverged from W=1");
            const auto& s_ref = w1_sessions[static_cast<size_t>(lane)];
            const auto& s_got = batch_sessions[static_cast<size_t>(lane)];
            require_true(s_ref.cursor == s_got.cursor, "cohort cursor mismatch");
            for (size_t l = 0; l < s_ref.swa_rings.size(); ++l) {
                auto a = mx::contiguous(s_ref.swa_rings[l].ring_array());
                auto b = mx::contiguous(s_got.swa_rings[l].ring_array());
                mx::eval({a, b});
                require_true(std::memcmp(a.data<uint8_t>(), b.data<uint8_t>(), a.nbytes()) == 0,
                             "cohort SWA ring state diverged from W=1");
            }
            for (size_t oi = 0; oi < s_ref.global_pools.size(); ++oi) {
                const int gl = s_ref.global_pools[oi].length();
                require_true(gl == s_got.global_pools[oi].length(), "cohort global pool length mismatch");
                if (gl > 0) {
                    auto ma = mx::contiguous(s_ref.global_pools[oi].main_view(gl));
                    auto mb = mx::contiguous(s_got.global_pools[oi].main_view(gl));
                    auto ia = mx::contiguous(s_ref.global_pools[oi].index_view(gl));
                    auto ib = mx::contiguous(s_got.global_pools[oi].index_view(gl));
                    mx::eval({ma, mb, ia, ib});
                    require_true(std::memcmp(ma.data<uint8_t>(), mb.data<uint8_t>(), ma.nbytes()) == 0 &&
                                     std::memcmp(ia.data<uint8_t>(), ib.data<uint8_t>(), ia.nbytes()) == 0,
                                 "cohort global pool state diverged from W=1");
                }
                require_true(s_ref.ratio2_pending[oi].has_pending == s_got.ratio2_pending[oi].has_pending,
                             "cohort ratio2 pending flag mismatch");
                if (s_ref.ratio2_pending[oi].has_pending) {
                    require_true(compare_exact_f32(*s_ref.ratio2_pending[oi].kv_f32,
                                                   *s_got.ratio2_pending[oi].kv_f32,
                                                   tag + " ratio2 pending kv").equal &&
                                     compare_exact_f32(*s_ref.ratio2_pending[oi].score_f32,
                                                       *s_got.ratio2_pending[oi].score_f32,
                                                       tag + " ratio2 pending score").equal,
                                 "cohort ratio2 pending state diverged from W=1");
                }
            }
        }
    }

    // 5. Snapshot export/import (including odd cursor + >256-token block + corrupt rejection) -> 0-ULP!
    {
        // Use a 261-token prompt (1 full 256-token block + 5 odd tail tokens) to test both blocks & anchor.
        std::vector<int32_t> long_p(261);
        for (int i = 0; i < 261; ++i) long_p[i] = (i * 19 + 3) % cfg.vocab_size;
        Session s_orig(cfg);
        std::vector<Session*> sv{&s_orig};
        std::vector<Array> lg_init;
        forward_prefill_cohort(model, sv, {{long_p, {}, true, false}}, nullptr,
                               vf::precision::exact, true, lg_init);

        SnapshotIdentity id{0x123456789ABCDEF0ULL, config_digest(cfg), vf::precision::exact, kSnapshotVersion};
        auto blocks = export_blocks(s_orig, id);
        auto anchor = export_anchor(s_orig, id);
        require_true(blocks.size() == 1, "expected 1 full 256-token snapshot block");

        Session s_restored(cfg);
        import_snapshot(s_restored, blocks, anchor, id);

        // Verify DB42/DA42 magics, reject legacy DB41/DA41, truncated, and out-of-order records
        // while leaving s_restored completely unmutated!
        require_true(blocks[0].size() >= 4 && blocks[0][0] == 'D' && blocks[0][1] == 'B' &&
                         blocks[0][2] == '4' && blocks[0][3] == '2',
                     "deepseek block must emit DB42 magic");
        require_true(anchor.size() >= 4 && anchor[0] == 'D' && anchor[1] == 'A' &&
                         anchor[2] == '4' && anchor[3] == '2',
                     "deepseek anchor must emit DA42 magic");

        auto legacy_anchor = anchor;
        legacy_anchor[3] = '1';  // DA41
        bool threw = false;
        try {
            import_snapshot(s_restored, blocks, legacy_anchor, id);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require_true(threw, "legacy DA41 anchor must be rejected");
        require_true(s_restored.cursor == 261, "failed import must not mutate live session");

        auto legacy_blocks = blocks;
        legacy_blocks[0][3] = '1';  // DB41
        threw = false;
        try {
            import_snapshot(s_restored, legacy_blocks, anchor, id);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require_true(threw, "legacy DB41 block must be rejected");

        auto trunc_anchor = anchor;
        trunc_anchor.pop_back();
        threw = false;
        try {
            import_snapshot(s_restored, blocks, trunc_anchor, id);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require_true(threw, "truncated snapshot anchor must be rejected");
        require_true(s_restored.cursor == 261, "failed import must not mutate live session");

        // Out-of-order block and abort must throw without leaking or mutating s_restored.
        {
            SnapshotImporter imp(s_restored, anchor, id, 261);
            bool ooo_threw = false;
            try {
                imp.stage_block(1, blocks[0]);
            } catch (const std::invalid_argument&) {
                ooo_threw = true;
            }
            require_true(ooo_threw, "out-of-order block index must be rejected");
            // Drop imp without calling finish() (abort path).
        }
        require_true(s_restored.cursor == 261, "aborted import must not mutate live session");

        // Multi-block + tail (530 tok = 2 blocks + 18 tail) + async_eval immediate export parity.
        {
            std::vector<int32_t> p530(530);
            for (int i = 0; i < 530; ++i) p530[static_cast<size_t>(i)] = (i * 11 + 5) % cfg.vocab_size;
            Session s_multi(cfg);
            std::vector<Session*> mv{&s_multi};
            std::vector<Array> lg_m;
            forward_prefill_cohort(model, mv, {{p530, {}, true, false}}, nullptr,
                                   vf::precision::exact, true, lg_m);
            // Re-export immediately after async_eval on global slabs.
            std::vector<Array> slab_roots;
            for (auto& pool : s_multi.global_pools) {
                auto* slab = pool.page_ptr(0);
                if (slab) {
                    slab_roots.push_back(slab->main_bytes);
                    slab_roots.push_back(slab->index_bytes);
                }
            }
            mx::async_eval(slab_roots);
            const auto mb_async = export_blocks(s_multi, id);
            const auto ma_async = export_anchor(s_multi, id);
            require_true(mb_async.size() == 2, "expected 2 blocks for 530-token snapshot");

            Session s_multi_restored(cfg);
            import_snapshot(s_multi_restored, mb_async, ma_async, id);
            require_true(export_blocks(s_multi_restored, id) == mb_async,
                         "multi-block DB42 re-export must match byte-for-byte");
            require_true(export_anchor(s_multi_restored, id) == ma_async,
                         "multi-block DA42 anchor re-export must match byte-for-byte");

            // Continue 12 tokens on both and verify 0-ULP logits.
            std::vector<int32_t> tail12(12);
            for (int i = 0; i < 12; ++i) tail12[static_cast<size_t>(i)] = (i * 13 + 7) % cfg.vocab_size;
            std::vector<Session*> rv{&s_multi}, gv{&s_multi_restored};
            std::vector<Array> lref, lgot;
            forward_prefill_cohort(model, rv, {{tail12, {}, true, true}}, nullptr,
                                   vf::precision::exact, true, lref);
            forward_prefill_cohort(model, gv, {{tail12, {}, true, true}}, nullptr,
                                   vf::precision::exact, true, lgot);
            mx::eval({lref[0], lgot[0]});
            require_true(mx::array_equal(mx::view(lref[0], mx::uint32),
                                         mx::view(lgot[0], mx::uint32)).item<bool>(),
                         "multi-block DB42/DA42 continuation must match 0-ULP");

            // Non-anchor incremental DB42 block export must preserve DS_CONE without flushing.
            Session s_cone_exp(cfg);
            std::vector<Session*> cv{&s_cone_exp};
            std::vector<std::vector<uint8_t>> inc_blocks;
            std::vector<uint8_t> inc_anchor;
            auto sink = [&](bool is_anchor, uint64_t, const std::vector<uint8_t>& rec, uint32_t) -> bool {
                if (is_anchor) {
                    inc_anchor = rec;
                } else {
                    inc_blocks.push_back(rec);
                }
                return true;
            };
            auto run_seg = [&](int start, int end) {
                std::vector<int32_t> seg(p530.begin() + start, p530.begin() + end);
                std::vector<Array> lg_seg;
                forward_prefill_cohort(model, cv, {{seg, {}, false, false, false}}, nullptr,
                                       vf::precision::exact, true, lg_seg);
            };
            run_seg(0, 128);
            run_seg(128, 256);
            require_true(s_cone_exp.cone.active != nullptr,
                         "DS_CONE must be active before incremental block 1 export");
            const std::array<uint64_t, 1> end256{256};
            vf::snapshot::export_deepseek(s_cone_exp, model, id, 256, end256, false, sink);
            require_true(s_cone_exp.cone.active != nullptr,
                         "non-anchor DB42 block export must preserve DS_CONE");
            require_true(s_cone_exp.cone.skipped_upper_rows > 0,
                         "DS_CONE must retain skipped_upper_rows across non-anchor export");
            const uint64_t skipped_at_256 = s_cone_exp.cone.skipped_upper_rows;

            run_seg(256, 384);
            run_seg(384, 512);
            const std::array<uint64_t, 1> end512{512};
            vf::snapshot::export_deepseek(s_cone_exp, model, id, 512, end512, false, sink);
            require_true(s_cone_exp.cone.active != nullptr,
                         "second non-anchor DB42 block export must preserve DS_CONE");
            require_true(s_cone_exp.cone.skipped_upper_rows > skipped_at_256,
                         "DS_CONE skipped_upper_rows must keep growing across non-anchor exports");

            run_seg(512, 530);
            vf::snapshot::export_deepseek(s_cone_exp, model, id, 530,
                                          std::span<const uint64_t>{}, true, sink);
            require_true(!s_cone_exp.cone.active,
                         "anchor DA42 export must flush DS_CONE");
            require_true(inc_blocks.size() == 2 && !inc_anchor.empty(),
                         "incremental export must produce 2 DB42 blocks and 1 DA42 anchor");

            Session s_cone_restored(cfg);
            import_snapshot(s_cone_restored, inc_blocks, inc_anchor, id);
            Session s_cold_ref(cfg);
            std::vector<Session*> cold_v{&s_cold_ref};
            std::vector<Array> lg_cold_pre;
            forward_prefill_cohort(model, cold_v, {{p530, {}, true, false}}, nullptr,
                                   vf::precision::exact, false, lg_cold_pre);
            std::vector<Session*> crv{&s_cone_restored};
            std::vector<Array> l_cold, l_rest;
            forward_prefill_cohort(model, cold_v, {{tail12, {}, true, true}}, nullptr,
                                   vf::precision::exact, false, l_cold);
            forward_prefill_cohort(model, crv, {{tail12, {}, true, true}}, nullptr,
                                   vf::precision::exact, false, l_rest);
            mx::eval({l_cold[0], l_rest[0]});
            require_true(mx::array_equal(mx::view(l_cold[0], mx::uint32),
                                         mx::view(l_rest[0], mx::uint32)).item<bool>(),
                         "cone-preserved incremental DB42/DA42 restore must match cold prefill 0-ULP");
        }

        // Wrong identity must throw
        SnapshotIdentity bad_id = id;
        bad_id.weight_digest ^= 1ULL;
        threw = false;
        try {
            import_snapshot(s_restored, blocks, anchor, bad_id);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require_true(threw, "mismatched snapshot identity must be rejected");

        // Verify import_snapshot (261 tok) followed by use_cone=true short suffix (< cone_rows)
        // matches non-cone continuation at 0 ULP!
        Session s_cone_after_snap(cfg);
        import_snapshot(s_cone_after_snap, blocks, anchor, id);
        Session s_full_after_snap(cfg);
        import_snapshot(s_full_after_snap, blocks, anchor, id);
        std::vector<int32_t> short_suffix{21, 22, 23, 24, 25};
        std::vector<Session*> sv_cs{&s_cone_after_snap};
        std::vector<Session*> sv_fs{&s_full_after_snap};
        std::vector<Array> lg_cs, lg_fs;
        forward_prefill_cohort(model, sv_cs, {{short_suffix, {}, true, false}}, nullptr,
                               vf::precision::exact, true, lg_cs);
        forward_prefill_cohort(model, sv_fs, {{short_suffix, {}, true, false}}, nullptr,
                               vf::precision::exact, false, lg_fs);
        require_true(compare_exact_f32(lg_fs[0], lg_cs[0], "snapshot + DS_CONE short suffix").equal,
                     "DS_CONE short suffix after import_snapshot diverged");

        // Decode 3 more tokens on both s_orig and s_restored -> 0-ULP match!
        std::vector<Session*> sv_orig{&s_orig};
        std::vector<Session*> sv_rest{&s_restored};
        for (int step = 0; step < 3; ++step) {
            const int32_t tok = (step * 41 + 11) % cfg.vocab_size;
            Array l1(0.0f), l2(0.0f);
            forward_decode_batch(model, sv_orig, {tok}, nullptr, nullptr, vf::precision::exact, l1);
            forward_decode_batch(model, sv_rest, {tok}, nullptr, nullptr, vf::precision::exact, l2);
            require_true(compare_exact_f32(l1, l2, "snapshot decode step " + std::to_string(step)).equal,
                         "restored snapshot diverged");
        }
    }

    test_cone_chunk_grid();
    std::printf("[Gate B] PASS\n");
}

// ============================================================================
// Gate (c): Nested TurnMark COW past RING=136, ratio-2 odd/even tape, 4-lane lifecycle
// ============================================================================
void test_gate_c_transactions_and_cow() {
    std::printf("[Gate C] Nested TurnMark COW past RING=136, ratio-2 odd/even boundaries, 4-lane lifecycle...\n");

    // DSpark can lag the trunk after an untracked decode. Rollback must restore its own frontier.
    for (const auto& [length, cursor] : std::array{std::pair{0, 10}, std::pair{6, 10}, std::pair{8, 8}}) {
        DsparkRing ring(8, 4, 32);
        ring.write_rows_gpu(0, mx::ones({length, 32}, mx::bfloat16));
        const auto mark = ring.capture_step(cursor);
        require_true(static_cast<bool>(mark.page) == (length < cursor),
                     "a DSpark ring behind the trunk needs a COW page");
        ring.write_rows_gpu(cursor, mx::zeros({1, 32}, mx::bfloat16));
        ring.restore_step(mark);
        require_true(ring.length() == length, "DSpark step rollback must restore its saved length");
        const int valid_start = ring.valid_start();
        ring.restore_step(mark);
        require_true(ring.valid_start() == valid_start, "repeated rollback must preserve the DSpark frontier");
        require_true(compare_exact_bf16(ring.read_window_gpu(length),
                                      mx::ones({std::min(length, 4), 32}, mx::bfloat16),
                                      "DSpark step rollback").equal,
                     "DSpark step rollback must restore live history rows");
    }

    {
        DsparkRing ring(16, 8, 32);
        const auto history = mx::reshape(mx::arange(0, 8 * 32, 1, mx::float32), {8, 32});
        ring.write_rows_gpu(0, history);
        const auto mark = ring.capture_step(8);
        require_true(!mark.page, "aligned DSpark step must keep its page exclusive");
        const auto next = mx::full({1, 32}, Array(512.0f), mx::bfloat16);
        ring.write_rows_gpu(9, next);
        for (int i = 0; i < 2; ++i) {
            ring.restore_step(mark);
            require_true(ring.length() == 8 && ring.valid_start() == 0,
                         "DSpark gap rollback must restore the saved frontier");
            require_true(compare_exact_bf16(ring.read_window_gpu(8), history, "DSpark gap rollback").equal,
                         "DSpark gap rollback must keep untouched history");
        }
        ring.write_rows_gpu(8, next);
        const auto expected = mx::concatenate({mx::slice(history, {1, 0}, {8, 32}),
                                               mx::astype(next, mx::float32)}, 0);
        require_true(compare_exact_bf16(ring.read_window_gpu(9), expected, "DSpark decode after gap rollback").equal,
                     "DSpark append after gap rollback must retain a full history window");
    }

    {
        DsparkRing ring(16, 8, 32);
        ring.write_rows_gpu(0, mx::ones({16, 32}, mx::bfloat16));
        const auto mark = ring.capture_step(16);
        ring.write_rows_gpu(16, mx::zeros({9, 32}, mx::bfloat16));
        bool rejected = false;
        try {
            ring.restore_step(mark);
        } catch (const std::logic_error&) {
            rejected = true;
        }
        require_true(rejected && ring.length() == 25, "DSpark step must reject rollback beyond ring slack");
    }

    // 1. Nested TurnMark crossing RING=136 overwrite COW verification
    {
        Config cfg = Config::mini_4();
        cfg.window_size = 128;
        cfg.swa_ring_size = 136;
        cfg.cone_rows = 256;
        Model model = build_mini_model(cfg, 303u);

        Session s(cfg, 1024, 0xCAFEBABE12345678ULL);
        std::vector<Session*> sv{&s};
        std::vector<int32_t> seed_toks(20);
        for (int i = 0; i < 20; ++i) seed_toks[i] = (i * 7 + 1) % cfg.vocab_size;
        std::vector<Array> init_lg;
        forward_prefill_cohort(model, sv, {{seed_toks, {}, true, false}}, nullptr,
                               vf::precision::exact, false, init_lg);

        // Save outer TurnMark at cursor = 20 and record page identities.
        const uint64_t turn_id = s.save_turn_mark();
        std::vector<const SwaRingPage*> saved_pages;
        for (size_t p = 0; p < s.swa_rings[0].page_count(); ++p) {
            saved_pages.push_back(s.swa_rings[0].page_identity(p));
        }

        // Advance 145 tokens (strictly past RING = 136!), triggering full ring wrap and COW.
        std::vector<int32_t> overwrite_toks(145);
        for (int i = 0; i < 145; ++i) overwrite_toks[i] = (i * 11 + 13) % cfg.vocab_size;
        std::vector<Array> ov_lg;
        forward_prefill_cohort(model, sv, {{overwrite_toks, {}, true, false}}, nullptr,
                               vf::precision::exact, false, ov_lg);
        require_true(s.cursor == 165, "cursor should advance past RING=136");
        // Verify COW replaced the active page pointers while writing.
        require_true(s.swa_rings[0].page_identity(0) != saved_pages[0],
                     "SWA ring write past TurnMark must trigger COW");

        // Record grown global slab identity right before rollback. Rollback must not reallocate it.
        const auto pre_rb_slab = s.global_pools[0].page_ptr(0);

        // Rollback outer TurnMark -> old page handles & contents restored intact!
        s.rollback_turn(turn_id);
        require_true(s.cursor == 20, "cursor after TurnMark rollback");
        for (size_t p = 0; p < saved_pages.size(); ++p) {
            require_true(s.swa_rings[0].page_identity(p) == saved_pages[p],
                         "TurnMark rollback must restore original COW page handles");
        }
        require_true(s.global_pools[0].page_ptr(0) == pre_rb_slab,
                     "append-only global pool slab must not be copied on rollback");

        // Compare subsequent decode logits against a clean reference session that never advanced past 20.
        Session s_ref(cfg, 1024, 0xCAFEBABE12345678ULL);
        std::vector<Session*> sv_ref{&s_ref};
        std::vector<Array> ref_init_lg;
        forward_prefill_cohort(model, sv_ref, {{seed_toks, {}, true, false}}, nullptr,
                               vf::precision::exact, false, ref_init_lg);
        for (int step = 0; step < 3; ++step) {
            const int32_t tok = (step * 23 + 5) % cfg.vocab_size;
            Array l_cow(0.0f), l_ref(0.0f);
            forward_decode_batch(model, sv, {tok}, nullptr, nullptr, vf::precision::exact, l_cow);
            forward_decode_batch(model, sv_ref, {tok}, nullptr, nullptr, vf::precision::exact, l_ref);
            require_true(compare_exact_f32(l_ref, l_cow, "post-COW decode " + std::to_string(step)).equal,
                         "post-COW rollback decode diverged");
        }
        s.commit_turn(turn_id);
    }

    // 2. Ratio-2 odd/even step rollback boundaries (q = 0, 1, partial=2, partial=3, full=4)
    {
        Config cfg = Config::mini_4();
        Model model = build_mini_model(cfg, 404u);
        for (int start_len : {6, 7}) {  // even start (6) and odd start (7)
            for (int accept_q : {0, 1, 2, 3, 4}) {
                std::vector<int32_t> base(start_len);
                for (int i = 0; i < start_len; ++i) base[i] = (i * 5 + 2) % cfg.vocab_size;
                std::vector<int32_t> cand{11, 22, 33, 44};

                // Speculative session: prefill base -> save_step_mark -> run 4 verify tokens -> rollback to accept_q
                Session s_spec(cfg);
                std::vector<Session*> sv_spec{&s_spec};
                std::vector<Array> tmp_lg;
                forward_prefill_cohort(model, sv_spec, {{base, {}, true, false}}, nullptr,
                                       vf::precision::exact, false, tmp_lg);
                const uint64_t step_id = s_spec.save_step_mark();
                forward_prefill_cohort(model, sv_spec, {{cand, {}, true, false}}, nullptr,
                                       vf::precision::exact, false, tmp_lg);
                s_spec.rollback_step(step_id, accept_q, cand.data(), nullptr, nullptr);
                s_spec.commit_step(step_id);

                // Clean reference session: prefill base ++ cand[0..accept_q)
                Session s_ref(cfg);
                std::vector<Session*> sv_ref{&s_ref};
                std::vector<int32_t> ref_toks = base;
                ref_toks.insert(ref_toks.end(), cand.begin(), cand.begin() + accept_q);
                forward_prefill_cohort(model, sv_ref, {{ref_toks, {}, true, false}}, nullptr,
                                       vf::precision::exact, false, tmp_lg);

                // Verify next 2 decode steps match 0-ULP!
                for (int d = 0; d < 2; ++d) {
                    const int32_t tok = (d * 19 + 7) % cfg.vocab_size;
                    Array l1(0.0f), l2(0.0f);
                    forward_decode_batch(model, sv_spec, {tok}, nullptr, nullptr, vf::precision::exact, l1);
                    forward_decode_batch(model, sv_ref, {tok}, nullptr, nullptr, vf::precision::exact, l2);
                    require_true(compare_exact_f32(l2, l1,
                                                   "ratio2 start=" + std::to_string(start_len) +
                                                       " q=" + std::to_string(accept_q) +
                                                       " step=" + std::to_string(d)).equal,
                                 "ratio-2 step rollback diverged");
                }
            }
        }

        // 2b. Reused StepMark: branch A crosses odd frontier, rollback to mark, then branch B crosses
        //     same odd frontier and rolls back to odd cursor -> 0-ULP vs clean branch B, zero stale tape.
        {
            std::vector<int32_t> base{2, 7, 12, 17, 22, 27};  // even start cursor = 6
            std::vector<int32_t> branch_a{11, 22, 33};
            std::vector<int32_t> branch_b{41, 42, 43};

            Session s_reuse(cfg);
            std::vector<Session*> sv_reuse{&s_reuse};
            std::vector<Array> tmp_lg;
            forward_prefill_cohort(model, sv_reuse, {{base, {}, true, false}}, nullptr,
                                   vf::precision::exact, false, tmp_lg);
            const uint64_t step_id = s_reuse.save_step_mark();

            forward_prefill_cohort(model, sv_reuse, {{branch_a, {}, true, false}}, nullptr,
                                   vf::precision::exact, false, tmp_lg);
            s_reuse.rollback_step(step_id, 0, nullptr, nullptr, nullptr);
            for (const auto& tape : s_reuse.active_step->ratio2_tape) {
                require_true(tape.empty(), "rollback_step(0) must erase stale ratio2_tape entries");
            }

            forward_prefill_cohort(model, sv_reuse, {{branch_b, {}, true, false}}, nullptr,
                                   vf::precision::exact, false, tmp_lg);
            s_reuse.rollback_step(step_id, 1, branch_b.data(), nullptr, nullptr);  // odd cursor = 7
            for (size_t i = 0; i < s_reuse.global_pools.size(); ++i) {
                if (s_reuse.global_pools[i].ratio() == 2) {
                    for (const auto& entry : s_reuse.active_step->ratio2_tape[i]) {
                        require_true(entry.pos < s_reuse.cursor,
                                     "rollback_step must truncate ratio2_tape entries at or past new_cursor");
                    }
                }
            }
            s_reuse.commit_step(step_id);

            Session s_clean(cfg);
            std::vector<Session*> sv_clean{&s_clean};
            std::vector<int32_t> clean_toks = base;
            clean_toks.push_back(branch_b[0]);
            forward_prefill_cohort(model, sv_clean, {{clean_toks, {}, true, false}}, nullptr,
                                   vf::precision::exact, false, tmp_lg);

            for (int d = 0; d < 2; ++d) {
                const int32_t tok = (d * 29 + 13) % cfg.vocab_size;
                Array l1(0.0f), l2(0.0f);
                forward_decode_batch(model, sv_reuse, {tok}, nullptr, nullptr, vf::precision::exact, l1);
                forward_decode_batch(model, sv_clean, {tok}, nullptr, nullptr, vf::precision::exact, l2);
                require_true(compare_exact_f32(l2, l1, "reused StepMark branch B step " + std::to_string(d)).equal,
                             "reused StepMark branch B diverged from clean run");
            }
        }
    }

    // 3. 4-lane lifecycle: lane 0 finishes, lane 1 cancels via turn rollback, lane 2 odd tail, lane 3 wraps ring
    {
        Config cfg = Config::mini_4();
        Model model = build_mini_model(cfg, 505u);
        std::array<Session, 4> lanes{Session(cfg), Session(cfg), Session(cfg), Session(cfg)};
        std::array<Session, 4> refs{Session(cfg), Session(cfg), Session(cfg), Session(cfg)};
        std::vector<std::vector<int32_t>> prompts{
            {1, 2, 3, 4},                                      // lane 0: short, finishes
            {5, 6, 7, 8, 9, 10},                               // lane 1: cancelled via turn rollback
            {11, 12, 13, 14, 15, 16, 17},                      // lane 2: odd tail (len 7)
            {1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 33, 35}  // lane 3: > RING=16
        };

        std::vector<Session*> bptrs{&lanes[0], &lanes[1], &lanes[2], &lanes[3]};
        std::vector<PrefillSegment> bsegs;
        for (int i = 0; i < 4; ++i) bsegs.push_back({prompts[i], {}, true, false});
        std::vector<Array> blg;
        forward_prefill_cohort(model, bptrs, bsegs, nullptr, vf::precision::exact, false, blg);

        for (int i = 0; i < 4; ++i) {
            std::vector<Session*> rv{&refs[i]};
            std::vector<Array> rlg;
            forward_prefill_cohort(model, rv, {{prompts[i], {}, true, false}}, nullptr,
                                   vf::precision::exact, false, rlg);
            require_true(compare_exact_f32(rlg[0], blg[i], "4-lane init lane " + std::to_string(i)).equal,
                         "4-lane init mismatch");
        }

        // Lane 1 saves turn mark, decodes alongside lanes 2 & 3 (lane 0 finished), then cancels.
        const uint64_t l1_mark = lanes[1].save_turn_mark();
        std::vector<Session*> active{&lanes[1], &lanes[2], &lanes[3]};
        Array d_out(0.0f);
        forward_decode_batch(model, active, {41, 42, 43}, nullptr, nullptr, vf::precision::exact, d_out);
        lanes[1].rollback_turn(l1_mark);
        lanes[1].commit_turn(l1_mark);

        // Verify lane 1 matches refs[1] before decode, while lanes 2 & 3 match refs[2..3] after decode.
        Array l1_after(0.0f), r1_after(0.0f);
        std::vector<Session*> sv1{&lanes[1]}, rv1{&refs[1]};
        forward_decode_batch(model, sv1, {55}, nullptr, nullptr, vf::precision::exact, l1_after);
        forward_decode_batch(model, rv1, {55}, nullptr, nullptr, vf::precision::exact, r1_after);
        require_true(compare_exact_f32(r1_after, l1_after, "4-lane cancelled lane 1 resume").equal,
                     "cancelled lane 1 diverged");

        for (int idx : {2, 3}) {
            std::vector<Session*> rv{&refs[idx]};
            Array rlg(0.0f);
            forward_decode_batch(model, rv, {40 + idx}, nullptr, nullptr, vf::precision::exact, rlg);
            auto brow = mx::slice(d_out, {idx - 1, 0}, {idx, cfg.vocab_size});
            require_true(compare_exact_f32(rlg, brow, "4-lane active lane " + std::to_string(idx)).equal,
                         "active lane diverged");
        }
    }

    std::printf("[Gate C] PASS\n");
}

// ============================================================================
// Gate (d): Standalone 40-layer [2,8,14,20] / [24,28,32,36] selector topology fixture
// ============================================================================
void test_gate_d_40layer_selector_topology() {
    std::printf("[Gate D] 40-layer [2,8,14,20]/[24,28,32,36] selector topology, >64-bit mask, +inf pin, ties...\n");
    Config prod = Config::production_40();
    prod.validate();

    // Verify exact 40-layer owner & reindex mapping
    require_true(prod.kv_sources == std::vector<int>({2, 8, 14, 20}), "prod kv_sources");
    require_true(prod.index_sources == std::vector<int>({2, 8, 14, 20, 24, 28, 32, 36}), "prod index_sources");
    for (int l = 2; l <= 7; ++l) require_true(prod.kv_source_index(l) == 0 && prod.compress_ratio(l) == 2, "L2..7");
    for (int l = 8; l <= 13; ++l) require_true(prod.kv_source_index(l) == 1 && prod.compress_ratio(l) == 2, "L8..13");
    for (int l = 14; l <= 19; ++l) require_true(prod.kv_source_index(l) == 2 && prod.compress_ratio(l) == 2, "L14..19");
    for (int l = 20; l <= 39; ++l) require_true(prod.kv_source_index(l) == 3 && prod.compress_ratio(l) == 1, "L20..39");

    // 1. 513 candidates with ties -> exact Top-512 breaks ties to smaller indices and sorts ascending.
    {
        std::vector<float> scores(513, 1.0f);
        scores[512] = 0.5f;  // strictly smaller, must be dropped
        scores[0] = 2.0f;    // strictly larger
        auto top = select_topk_positions(scores.data(), 513, 512, nullptr);
        require_true(top.size() == 512, "513 candidates must pick 512");
        require_true(top.front() == 0 && top.back() == 511, "deterministic tie-break + ascending sort");
        for (size_t i = 1; i < top.size(); ++i) {
            require_true(top[i - 1] < top[i], "selected indices must be strictly ascending");
        }
    }

    // 2. Multi-word mask (>64 blocks) & 2049 blocks with newest partial block pinned to +inf!
    // 2049 blocks * 8 = 16392, use compress_len = 16387 (2049 blocks, last partial block has 3 entries: 16384..16386).
    {
        const int comp_len = 2048 * 8 + 3;  // 16387 -> 2049 blocks, last = 2048
        std::vector<float> scores(comp_len, 10.0f);
        // Make the newest partial block (block 2048) have terrible score -999.0f!
        scores[16384] = -999.0f;
        scores[16385] = -999.0f;
        scores[16386] = -999.0f;
        // Make block 2047 have score 5.0f (lowest among older full blocks)
        for (int p = 2047 * 8; p < 2048 * 8; ++p) scores[p] = 5.0f;

        auto mask = select_candidate_blocks(scores.data(), comp_len, comp_len, 2048, 8);
        require_true(mask.uses_multi_word(), "2049 blocks must use multi-word mask path");
        require_true(mask.test_block(2048), "newest partial block 2048 MUST be pinned +inf");
        require_true(!mask.test_block(2047), "lowest older full block 2047 must be evicted");
        require_true(mask.test_block(0) && mask.test_block(64) && mask.test_block(2046),
                     "high-scoring blocks across 64-bit word boundaries must be kept");

        // Reindex layer (24/28/32/36) selects Top-512 strictly inside Layer 20's candidate mask.
        std::vector<float> reindex_scores(comp_len, 1.0f);
        for (int p = 2047 * 8; p < 2048 * 8; ++p) reindex_scores[p] = 999.0f;  // outside candidates!
        auto re_top = select_topk_positions(reindex_scores.data(), comp_len, 512, &mask);
        require_true(re_top.size() == 512, "reindex top-512 size");
        for (int32_t idx : re_top) {
            require_true(mask.test_position(idx), "reindex selected position outside Layer 20 candidates");
            require_true(idx < 2047 * 8 || idx >= 2048 * 8, "evicted block 2047 leaked into reindex");
        }
    }

    // 3. Single-word fast path (<= 64 blocks) parity
    {
        const int comp_len = 60 * 8 + 2;  // 61 blocks <= 64
        std::vector<float> scores(comp_len, 1.0f);
        scores[comp_len - 1] = -500.0f;
        scores[comp_len - 2] = -500.0f;
        auto mask = select_candidate_blocks(scores.data(), comp_len, comp_len, 16, 8);
        require_true(!mask.uses_multi_word(), "61 blocks must use single-word fast path");
        require_true(mask.test_block(60), "newest partial block 60 pinned in single-word fast path");
    }

    // 4. GPU scatter pack_candidate_bitmask_gpu bitwise parity across multi-word boundaries
    {
        const int q_len = 4;
        const int num_blocks = 2049;
        const int k_blk = 2048;
        const int mask_words = (num_blocks + 31) / 32;
        std::vector<int32_t> top_b(static_cast<size_t>(q_len) * k_blk, -1);
        std::vector<float> b_sc(static_cast<size_t>(q_len) * num_blocks, 1.0f);
        std::vector<uint32_t> expected(static_cast<size_t>(q_len) * mask_words, 0u);
        for (int t = 0; t < q_len; ++t) {
            for (int b = 0; b < num_blocks; ++b) {
                if ((b + t) % 19 == 0) {
                    b_sc[static_cast<size_t>(t) * num_blocks + b] = -std::numeric_limits<float>::infinity();
                }
            }
            for (int k = 0; k < k_blk; ++k) {
                int32_t b = (k % 23 == 0) ? -1 : ((k * 3 + t * 7) % num_blocks);
                top_b[static_cast<size_t>(t) * k_blk + k] = b;
                if (b >= 0 && b < num_blocks &&
                    b_sc[static_cast<size_t>(t) * num_blocks + b] > -std::numeric_limits<float>::infinity()) {
                    expected[static_cast<size_t>(t) * mask_words + (static_cast<uint32_t>(b) >> 5)] |=
                        (1u << (static_cast<uint32_t>(b) & 31u));
                }
            }
        }
        auto tb_buf = mx::allocator::malloc(top_b.size() * sizeof(int32_t));
        auto bs_buf = mx::allocator::malloc(b_sc.size() * sizeof(float));
        std::memcpy(tb_buf.buffer().raw_ptr(), top_b.data(), top_b.size() * sizeof(int32_t));
        std::memcpy(bs_buf.buffer().raw_ptr(), b_sc.data(), b_sc.size() * sizeof(float));
        auto got = mx::contiguous(pack_candidate_bitmask_gpu(
            Array(std::move(tb_buf), {q_len, k_blk}, mx::int32),
            Array(std::move(bs_buf), {q_len, num_blocks}, mx::float32),
            num_blocks));
        mx::eval(got);
        require_true(got.shape(0) == q_len && got.shape(1) == mask_words, "pack_candidate_bitmask_gpu shape");
        require_true(std::memcmp(got.data<uint32_t>(), expected.data(),
                                 expected.size() * sizeof(uint32_t)) == 0,
                     "pack_candidate_bitmask_gpu diverged from CPU reference");
    }

    std::printf("[Gate D] PASS\n");
}

// ============================================================================
// Gate (e): Standalone 3-layer mini DSpark contract oracle
// ============================================================================
void test_gate_e_dspark_contract_oracle() {
    std::printf("[Gate E] Standalone 3-layer mini DSpark contract oracle...\n");
    ref::MiniDsparkConfig dcfg;
    require_true(dcfg.num_stages == 3 && dcfg.noise_token_id == 128799 &&
                     dcfg.dring_size == 256 && dcfg.markov_rank == 256,
                 "DSpark contract constants");

    ref::MiniDsparkOracle oracle(dcfg);
    auto make_taps = [&](int pos) {
        std::array<std::vector<float>, 3> taps;
        for (int l = 0; l < 3; ++l) {
            taps[l].resize(static_cast<size_t>(dcfg.hc_mult) * dcfg.dim);
            for (size_t i = 0; i < taps[l].size(); ++i) {
                taps[l][i] = ref::bf16_round(std::sin(static_cast<float>(pos * 31 + l * 17 + i) * 0.11f));
            }
        }
        return taps;
    };

    // Seed 12 committed target positions into DR=256 ring.
    for (int p = 0; p < 12; ++p) {
        oracle.ingest_target_tap(p, make_taps(p));
    }

    // 1. Verify non-causal W x W bidirectional mask differs from causal mask (proving bidirectional active).
    auto res_bidir = oracle.propose(7, true);
    auto res_causal = oracle.propose(7, false);
    require_true(res_bidir.draft_tokens.size() == 5, "DSpark block_size=5");
    float max_mask_diff = 0.0f;
    for (int i = 0; i < 5; ++i) {
        for (int v = 0; v < dcfg.vocab_size; ++v) {
            max_mask_diff = std::max(max_mask_diff, std::fabs(res_bidir.logits[i][v] - res_causal.logits[i][v]));
        }
    }
    require_true(max_mask_diff > 1e-4f, "bidirectional W x W block mask must differ from causal");

    // 2. Verify Stage 2 learned pre_mix collapse (changing pre_mix changes logits).
    auto oracle_alt = oracle;
    oracle_alt.stage2_pre_mix = {1.0f, 0.0f, 0.0f, 0.0f};
    auto res_alt = oracle_alt.propose(7, true);
    float max_pre_diff = 0.0f;
    for (int v = 0; v < dcfg.vocab_size; ++v) {
        max_pre_diff = std::max(max_pre_diff, std::fabs(res_bidir.logits[0][v] - res_alt.logits[0][v]));
    }
    require_true(max_pre_diff > 1e-4f, "DSpark Stage 2 readout must use learned pre_mix");

    // 3. Verify early-stop confidence threshold truncates draft block cleanly.
    const float thr = res_bidir.confidence[2] + 100.0f;
    auto res_stop = oracle.propose(7, true, thr);
    require_true(res_stop.draft_tokens.size() == 0, "early-stop threshold must truncate drafts");

    // 4. Verify zero-copy eager verify ingest + reject rollback (DR=256):
    //    Eagerly ingest 6 verify rows (positions 12..17), then reject back to position 14 (2 accepted).
    //    Next proposal must match a clean oracle that only ingested 0..13 bit-for-bit!
    auto oracle_clean = oracle;
    for (int p = 12; p < 18; ++p) {
        oracle.ingest_target_tap(p, make_taps(p));
    }
    oracle.rollback_to(14);
    for (int p = 12; p < 14; ++p) {
        oracle_clean.ingest_target_tap(p, make_taps(p));
    }
    auto res_rb = oracle.propose(9, true);
    auto res_cl = oracle_clean.propose(9, true);
    require_true(res_rb.draft_tokens == res_cl.draft_tokens, "DSpark reject rollback draft tokens mismatch");
    for (int i = 0; i < 5; ++i) {
        for (int v = 0; v < dcfg.vocab_size; ++v) {
            require_true(std::bit_cast<uint32_t>(res_rb.logits[i][v]) ==
                             std::bit_cast<uint32_t>(res_cl.logits[i][v]),
                         "DSpark reject rollback logits must be 0-ULP identical");
        }
    }

    std::printf("[Gate E] PASS\n");
}

// ============================================================================
// Gate (f): Production-geometry GPU execution (hidden=5120, heads=64, head_dim=512,
//           index_n_heads=32, index_head_dim=128, pool_len=16384 via real PagedGlobalPool
//           and PagedSwaRing) + quantized MXFP8 compressor / wo_a + mixed-bit 2/3-bit
//           affine gs=64 experts.{w1,w3,w2} + BF16 head readout & active-cone guards
// ============================================================================
void test_sparse_nax_prefill() {
    if (!mx::metal::is_nax_available()) return;
    constexpr int heads = 16, dim = 512, ring = 256, start = 4096, bank = 4096;
    constexpr int swa_gs = 32, global_gs = 16;
    struct Geometry {
        const char* name;
        int start_pos, window, top, base, valid_start, swa_rows;
        bool use_ring, masked;
    };
    const auto calls = [] { return nax_sparse_prefill_calls().load(std::memory_order_relaxed); };
    {
        auto empty = unpack_swa_bf16_gpu(mx::zeros({0, dim + dim / swa_gs}, mx::uint8));
        mx::eval(empty);
        require_true(empty.shape() == mx::Shape{0, dim} && empty.dtype() == mx::bfloat16,
                     "unpack_swa_bf16_gpu must return an empty BF16 tile for zero rows");

        // An FP4-only call with zero SWA rows matches the call with one placeholder row.
        constexpr int rows = 16, top = 37;
        auto q = synth_array({rows, heads, dim}, mx::bfloat16, 8111u, 0.8f);
        auto global = quant::pack_fp4_e4m3_gpu(synth_array({bank, dim}, mx::bfloat16, 8112u, 0.5f), global_gs);
        auto sink = synth_array({heads}, mx::float32, 8113u, 2.5f);
        std::vector<int32_t> ids(static_cast<size_t>(rows) * top);
        for (int t = 0; t < rows; ++t)
            for (int i = 0; i < top; ++i) ids[static_cast<size_t>(t) * top + i] = (7919 * i + 127 * t) % bank;
        const Array indices(ids.data(), {rows, top}, mx::int32);
        auto no_swa = mx::zeros({0, dim + dim / swa_gs}, mx::uint8);
        auto one_swa = quant::pack_fp8_ue8m0_gpu(synth_array({1, dim}, mx::bfloat16, 8114u, 0.6f), swa_gs);
        const auto before = calls();
        auto empty_out = sparse_attn_gpu(q, no_swa, global, indices, sink, start, 0, ring, start, start, false,
                                         true, swa_gs, global_gs, false, true);
        auto placeholder_out = sparse_attn_gpu(q, one_swa, global, indices, sink, start, 0, ring, start, start, false,
                                               true, swa_gs, global_gs, false, true);
        mx::eval(empty_out, placeholder_out);
        require_true(calls() - before == 2, "zero-row FP4-only sparse attention did not launch NAX");
        require_true(compare_exact_bf16(empty_out, placeholder_out, "zero-row SWA fp4-only").equal,
                     "zero-row SWA fp4-only output must match the one-row placeholder at 0-ULP");
        bool threw = false;
        try {
            sparse_attn_gpu(q, no_swa, global, indices, sink, start, 128, ring, start - 127, start - 127, false,
                            true, swa_gs, global_gs, false, true);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require_true(threw, "zero SWA rows with a nonzero window must throw");
    }
    for (int seq : {16, 33}) {
        const std::array cases{
            Geometry{"swa-causal", 0, 16, 0, 0, 0, seq, false, false},
            Geometry{"swa-ring", start, 128, 0, 0, start - 127, ring, true, false},
            Geometry{"swa-empty", start, 128, 0, 0, start + seq, ring, true, false},
            Geometry{"fp4-only", start, 0, 37, start, start, 1, false, true},
            Geometry{"mixed-full", start, 128, 2048, start - 127, start - 127, seq + 127, false, false},
            Geometry{"mixed-tail37", start, 128, 37, start - 127, start - 127, seq + 127, false, true},
            Geometry{"mixed-tail19", start, 16, 19, start - 15, start - 15, seq + 15, false, true},
        };
        for (const auto& g : cases) {
            const int cols = std::max(1, g.top);
            const int bank_rows = g.top > 0 ? bank : 1;
            auto q = synth_array({seq, heads, dim}, mx::bfloat16, 8101u + seq, 0.8f);
            auto swa = quant::pack_fp8_ue8m0_gpu(synth_array({g.swa_rows, dim}, mx::bfloat16, 8102u, 0.6f), swa_gs);
            auto global = quant::pack_fp4_e4m3_gpu(synth_array({bank_rows, dim}, mx::bfloat16, 8103u, 0.5f), global_gs);
            auto sink = synth_array({heads}, mx::float32, 8104u, 2.5f);
            std::vector<int32_t> ids(static_cast<size_t>(seq) * cols, -1);
            for (int t = 0; t < seq; ++t) {
                for (int i = 0; i < g.top; ++i) {
                    if (!g.masked || (t % 8 != 0 && (i + t) % 11 != 0)) {
                        ids[static_cast<size_t>(t) * cols + i] = (7919 * i + 127 * t) % bank;
                    }
                }
            }
            const Array indices(ids.data(), {seq, cols}, mx::int32);
            const auto attend = [&](const Array& queries, const Array& selected, const Array& sinks,
                                    int pos, bool nax) {
                return sparse_attn_gpu(queries, swa, global, selected, sinks, pos, g.window, ring,
                                       g.valid_start, g.base, g.use_ring, g.top > 0, swa_gs, global_gs, false, nax);
            };
            const auto before = calls();
            auto stock = sparse_attn_gpu(q, swa, global, indices, sink, g.start_pos, g.window, ring,
                                        g.valid_start, g.base, g.use_ring, g.top > 0, swa_gs, global_gs);
            auto exact = attend(q, indices, sink, g.start_pos, false);
            const std::string label = std::string(g.name) + " rows=" + std::to_string(seq);
            require_true(compare_exact_bf16(stock, exact, label + " stock mqa16").equal, "exact mqa16 changed");
            require_true(calls() == before, label + " exact sparse attention used NAX");
            auto candidate = attend(q, indices, sink, g.start_pos, true);
            mx::eval(q, swa, global, sink, candidate, stock);
            require_true(calls() - before == 1, label + " did not launch NAX");

            // Independent FP32 dot products, softmax and value accumulation over the visible rows.
            std::vector<float> swa_values(static_cast<size_t>(g.swa_rows) * dim);
            std::vector<float> global_values(static_cast<size_t>(bank_rows) * dim);
            for (int row = 0; row < g.swa_rows; ++row) {
                const auto* packed = swa.data<uint8_t>() + static_cast<size_t>(row) * swa.shape(1);
                for (int d = 0; d < dim; ++d) {
                    swa_values[static_cast<size_t>(row) * dim + d] =
                        std::ldexp(quant::e4m3fn_to_f32(packed[d]), int(packed[dim + d / swa_gs]) - 127);
                }
            }
            for (int row = 0; row < bank_rows; ++row) {
                const auto* packed = global.data<uint8_t>() + static_cast<size_t>(row) * global.shape(1);
                for (int d = 0; d < dim; ++d) {
                    const unsigned nibble = (packed[d / 2] >> ((d % 2) * 4)) & 15u;
                    global_values[static_cast<size_t>(row) * dim + d] =
                        quant::e2m1fn_to_f32(nibble) * quant::e4m3fn_to_f32(packed[dim / 2 + d / global_gs]);
                }
            }

            double stock_sq = 0, nax_sq = 0, stock_max = 0, nax_max = 0;
            bool all_finite = true, sink_only_zero = true;
            const auto* gpu = candidate.data<mx::bfloat16_t>();
            const auto* simt = stock.data<mx::bfloat16_t>();
            for (int t = 0; t < seq; ++t) {
                const int pos = g.start_pos + t;
                std::vector<const float*> keys;
                for (int kp = std::max(g.valid_start, pos - g.window + 1); kp <= pos; ++kp) {
                    const auto row = g.use_ring ? kp % ring : kp - g.base;
                    keys.push_back(swa_values.data() + static_cast<size_t>(row) * dim);
                }
                for (int i = 0; i < g.top; ++i) {
                    const auto id = ids[static_cast<size_t>(t) * cols + i];
                    if (id >= 0) keys.push_back(global_values.data() + static_cast<size_t>(id) * dim);
                }
                std::vector<float> scores(keys.size());
                for (int h = 0; h < heads; ++h) {
                    const size_t off = (static_cast<size_t>(t) * heads + h) * dim;
                    const auto* query = q.data<mx::bfloat16_t>() + off;
                    std::array<float, dim> query_fp32{};
                    std::copy_n(query, dim, query_fp32.begin());
                    const float sink_score = sink.data<float>()[h];
                    float pivot = sink_score;
                    for (size_t k = 0; k < keys.size(); ++k) {
                        scores[k] = std::inner_product(query_fp32.begin(), query_fp32.end(), keys[k], 0.0f)
                            / std::sqrt(float(dim));
                        pivot = std::max(pivot, scores[k]);
                    }
                    float mass = std::exp(sink_score - pivot);
                    std::array<float, dim> oracle{};
                    for (size_t k = 0; k < keys.size(); ++k) {
                        const float weight = std::exp(scores[k] - pivot);
                        mass += weight;
                        for (int d = 0; d < dim; ++d) oracle[d] += weight * keys[k][d];
                    }
                    for (int d = 0; d < dim; ++d) {
                        const float actual = gpu[off + d], baseline = simt[off + d];
                        all_finite &= std::isfinite(actual) && std::isfinite(baseline);
                        sink_only_zero &= !keys.empty() || (actual == 0.0f && baseline == 0.0f);
                        const double expected = oracle[d] / mass;
                        const double a = std::abs(baseline - expected), b = std::abs(actual - expected);
                        stock_sq += a * a;
                        nax_sq += b * b;
                        stock_max = std::max(stock_max, a);
                        nax_max = std::max(nax_max, b);
                    }
                }
            }
            require_true(all_finite && sink_only_zero, label + " finite and sink-only exact zeros");
            require_true(nax_max <= std::max(0.005, 1.5 * stock_max)
                         && std::sqrt(nax_sq / q.size()) <= std::sqrt(stock_sq / q.size()) + 0.00002,
                         label + " FP32 tolerance");

            auto other_q = synth_array({seq, heads, dim}, mx::bfloat16, 8105u + seq, 0.9f);
            auto other_sink = synth_array({heads}, mx::float32, 8106u, 1.5f);
            auto other = attend(other_q, indices, other_sink, g.start_pos, true);
            auto wide = attend(mx::concatenate({q, other_q}, 1), indices,
                               mx::concatenate({sink, other_sink}, 0), g.start_pos, true);
            require_true(compare_exact_bf16(mx::slice(wide, {0, 0, 0}, {seq, heads, dim}), candidate,
                                            label + " first head group").equal, label + " first group parity");
            require_true(compare_exact_bf16(mx::slice(wide, {0, heads, 0}, {seq, 2 * heads, dim}), other,
                                            label + " second head group").equal, label + " second group parity");
            require_true(calls() - before == 3, label + " head groups did not launch NAX");
            if (seq == 33) {
                auto front = attend(mx::slice(q, {0, 0, 0}, {16, heads, dim}),
                                    mx::slice(indices, {0, 0}, {16, cols}), sink, g.start_pos, true);
                auto tail = attend(mx::slice(q, {16, 0, 0}, {seq, heads, dim}),
                                   mx::slice(indices, {16, 0}, {seq, cols}), sink, g.start_pos + 16, true);
                require_true(compare_exact_bf16(candidate, mx::concatenate({front, tail}, 0),
                                                label + " chunk parity").equal, label + " chunking");
                require_true(calls() - before == 5, label + " both chunks must launch NAX");
            }
        }
    }

    const auto first_query_dim = [&](int rows, float first) {
        std::vector<float> values(static_cast<size_t>(rows) * heads * dim, 0.0f);
        for (size_t i = 0; i < values.size(); i += dim) values[i] = first;
        return mx::astype(Array(values.data(), {rows, heads, dim}, mx::float32), mx::bfloat16);
    };
    constexpr int swa_stride = dim + dim / swa_gs;
    constexpr int global_stride = dim / 2 + dim / global_gs;
    const auto sink = mx::zeros({heads}, mx::float32);
    {
        constexpr int max_rows = 33, split = 16, window = 128;
        // At position 16 the first two live keys straddle a 16-key tile boundary.
        auto q = first_query_dim(max_rows, 4.0f);
        std::vector<uint8_t> packed_swa(max_rows * swa_stride, 0);
        for (int t = 0; t < max_rows; ++t) {
            std::fill_n(packed_swa.data() + t * swa_stride + dim, dim / swa_gs, uint8_t{127});
        }
        packed_swa[1] = 0x38;
        packed_swa[swa_stride] = 0x38;
        const Array swa(packed_swa.data(), {max_rows, swa_stride}, mx::uint8);
        const auto global = quant::pack_fp4_e4m3_gpu(
            synth_array({1, dim}, mx::bfloat16, 8107u, 0.5f), global_gs);
        const auto indices = mx::zeros({max_rows, 1}, mx::int32);
        for (bool has_global : {false, true}) {
            const auto attend = [&](const Array& queries, const Array& selected, int pos, bool nax) {
                return sparse_attn_gpu(queries, swa, global, selected, sink, pos, window, ring,
                                       0, 0, false, has_global, swa_gs, global_gs, false, nax);
            };
            for (int rows = 1; rows < 16; ++rows) {
                const auto before = calls();
                const auto queries = mx::slice(q, {split, 0, 0}, {split + rows, heads, dim});
                const auto selected = mx::slice(indices, {split, 0}, {split + rows, 1});
                const auto exact = attend(queries, selected, split, false);
                const auto candidate = attend(queries, selected, split, true);
                const auto label = std::string(has_global ? "SWA and global tail" : "SWA only tail")
                    + " rows=" + std::to_string(rows);
                require_true(compare_exact_bf16(exact, candidate, label).equal, label + " exact fallback");
                require_true(calls() == before, label + " must use the exact kernel");
            }
            for (int seq : {32, 33}) {
                const auto before = calls();
                auto whole = attend(mx::slice(q, {0, 0, 0}, {seq, heads, dim}),
                                    mx::slice(indices, {0, 0}, {seq, 1}), 0, true);
                auto front = attend(mx::slice(q, {0, 0, 0}, {split, heads, dim}),
                                    mx::slice(indices, {0, 0}, {split, 1}), 0, true);
                auto tail = attend(mx::slice(q, {split, 0, 0}, {seq, heads, dim}),
                                   mx::slice(indices, {split, 0}, {seq, 1}), split, true);
                const auto label = std::string(has_global ? "initial SWA and global" : "initial SWA only")
                    + " rows=" + std::to_string(seq);
                require_true(compare_exact_bf16(whole, mx::concatenate({front, tail}, 0), label).equal,
                             label + " chunk parity");
                require_true(calls() - before == 3, label + " all blocks must launch NAX");
            }
        }
    }
    {
        constexpr int seq = 16, live_keys = 17, top = 37;
        const auto swa = mx::zeros({1, swa_stride}, mx::uint8);
        std::vector<uint8_t> packed_global(live_keys * global_stride, 0);
        for (int k = 0; k < live_keys; ++k) {
            auto* row = packed_global.data() + k * global_stride;
            row[0] = k < 15 ? 0x50 : 0x02;
            std::fill_n(row + dim / 2, dim / global_gs, uint8_t{0x38});
        }
        std::vector<int32_t> ids(seq * top, -1);
        for (int t = 0; t < seq; ++t) std::iota(ids.data() + t * top, ids.data() + t * top + live_keys, 0);
        const Array indices(ids.data(), {seq, top}, mx::int32);
        const auto attend = [&](const Array& q, const Array& values, const Array& selected) {
            return sparse_attn_gpu(q, swa, values, selected, sink, 0, 0, ring,
                                   0, 0, false, true, swa_gs, global_gs, false, true);
        };
        const auto ordered_bf16_ulp_diff = [](mx::bfloat16_t actual, mx::bfloat16_t expected) {
            const auto ordered = [](mx::bfloat16_t value) {
                const uint16_t bits = std::bit_cast<uint16_t>(value);
                const int magnitude = bits & 0x7fff;
                return (bits & 0x8000) ? -magnitude : magnitude;
            };
            return std::abs(ordered(actual) - ordered(expected));
        };
        struct TailCase {
            const char* label;
            uint8_t packed;
            float v1;
            float query;
        };
        const std::array cases{
            TailCase{"FP4 tail 0x04", 0x04, 0.0f, 10.0f},
            TailCase{"FP4 tail 0xD4", 0xd4, -3.0f, 10.0f},
            TailCase{"FP4 tail cancellation", 0xd4, -3.0f, 30.625f},
        };
        for (const auto& [label, packed, v1, query] : cases) {
            packed_global[(live_keys - 1) * global_stride] = packed;
            const Array global(packed_global.data(), {live_keys, global_stride}, mx::uint8);
            const auto before = calls();
            auto output = attend(first_query_dim(seq, query), global, indices);
            mx::eval(output);
            require_true(calls() - before == 1, "FP4 tile maximum must launch NAX");
            // The last key raises the softmax maximum. Rounding the earlier tile's
            // probabilities to BF16 can flip the sign of the cancellation case.
            const float p = std::exp(-query / std::sqrt(float(dim)));
            const float mass = 1.0f + p + 16.0f * p * p;
            const std::array<mx::bfloat16_t, 2> expected{
                mx::bfloat16_t((2.0f + p) / mass), mx::bfloat16_t((45.0f * p * p + v1) / mass),
            };
            bool within_ulp = true;
            const auto* data = output.data<mx::bfloat16_t>();
            for (size_t i = 0; i < output.size(); ++i) {
                const int d = i % dim;
                const auto actual = data[i];
                within_ulp &= std::isfinite(float(actual))
                    && (d < 2 ? ordered_bf16_ulp_diff(actual, expected[d]) <= 1 : float(actual) == 0.0f);
            }
            require_true(within_ulp, std::string(label) + " must stay within one step of the rounded BF16 oracle");
        }

        // One live key with K[0] = 32 overflows a finite BF16 query's FP32 dot product.
        std::vector<uint8_t> overflow_key(global_stride, 0);
        overflow_key[0] = 0x24;
        overflow_key[dim / 2] = 0x58;
        const Array overflow_global(overflow_key.data(), {1, global_stride}, mx::uint8);
        const auto one_key = mx::zeros({seq, 1}, mx::int32);
        for (float first : {std::ldexp(1.0f, 124), std::numeric_limits<float>::quiet_NaN()}) {
            const auto before_nonfinite = calls();
            auto nonfinite = attend(first_query_dim(seq, first), overflow_global, one_key);
            mx::eval(nonfinite);
            require_true(calls() - before_nonfinite == 1, "nonfinite live score must launch NAX");
            require_true(!std::isfinite(float(nonfinite.data<mx::bfloat16_t>()[1])),
                         "nonfinite live score must propagate");
        }
    }

    // NaN-poisoned KV pool, non-aligned tail lengths, empty middle tiles and H=64 multi-tile parity.
    {
        constexpr int seq = 37, h64 = 64, window = 48, bank_rows = 256;
        auto q64 = synth_array({seq, h64, dim}, mx::bfloat16, 8110u, 0.8f);
        auto sink64 = synth_array({h64}, mx::float32, 8111u, 1.5f);
        auto swa_clean = quant::pack_fp8_ue8m0_gpu(
            synth_array({seq + 16, dim}, mx::bfloat16, 8112u, 0.6f), swa_gs);
        auto global_clean = quant::pack_fp4_e4m3_gpu(
            synth_array({bank_rows, dim}, mx::bfloat16, 8113u, 0.5f), global_gs);
        mx::eval(q64, sink64, swa_clean, global_clean);

        // Poison unreferenced global rows (>= 128) and future/unseen SWA rows (>= seq).
        std::vector<uint8_t> swa_poison_vec(
            swa_clean.data<uint8_t>(), swa_clean.data<uint8_t>() + swa_clean.size());
        for (int row = seq; row < seq + 16; ++row) {
            std::fill_n(swa_poison_vec.data() + static_cast<size_t>(row) * swa_stride, swa_stride, uint8_t{0x7f});
        }
        const Array swa_poison(swa_poison_vec.data(), {seq + 16, swa_stride}, mx::uint8);

        std::vector<uint8_t> global_poison_vec(
            global_clean.data<uint8_t>(), global_clean.data<uint8_t>() + global_clean.size());
        for (int row = 128; row < bank_rows; ++row) {
            std::fill_n(global_poison_vec.data() + static_cast<size_t>(row) * global_stride,
                        global_stride, uint8_t{0xff});
        }
        const Array global_poison(global_poison_vec.data(), {bank_rows, global_stride}, mx::uint8);

        for (int top : {1, 15, 17, 31, 33, 37}) {
            std::vector<int32_t> ids(static_cast<size_t>(seq) * top, -1);
            for (int t = 0; t < seq; ++t) {
                for (int i = 0; i < top; ++i) {
                    // Leave a full 16-slot masked gap [16..31] when top > 32 to test empty-tile skipping.
                    if (top > 32 && i >= 16 && i < 32) continue;
                    if ((i + t) % 5 != 0) {
                        ids[static_cast<size_t>(t) * top + i] = (31 * i + 7 * t) % 128;
                    }
                }
            }
            const Array indices(ids.data(), {seq, top}, mx::int32);
            const auto before = calls();
            auto clean_out = sparse_attn_gpu(q64, swa_clean, global_clean, indices, sink64,
                                             0, window, ring, 0, 0, false, true, swa_gs, global_gs, false, true);
            auto poison_out = sparse_attn_gpu(q64, swa_poison, global_poison, indices, sink64,
                                              0, window, ring, 0, 0, false, true, swa_gs, global_gs, false, true);
            mx::eval(clean_out, poison_out);
            const std::string tag = "H=64 NaN-poisoned tail top=" + std::to_string(top);
            require_true(calls() - before == 2, tag + " must launch NAX");
            require_true(compare_exact_bf16(clean_out, poison_out, tag).equal, tag + " exact parity");
            const auto* pdata = poison_out.data<mx::bfloat16_t>();
            bool finite = true;
            for (size_t i = 0; i < poison_out.size(); ++i) finite &= std::isfinite(float(pdata[i]));
            require_true(finite, tag + " must stay finite");

            if (top == 37) {
                // Compare against compact {seq, 21} indices (omitting the all-masked [16..31] tile)
                // to verify empty-tile skipping continues to trailing live keys at 0 ULP.
                std::vector<int32_t> compact_ids(static_cast<size_t>(seq) * 21, -1);
                for (int t = 0; t < seq; ++t) {
                    std::copy_n(ids.data() + static_cast<size_t>(t) * top, 16,
                                compact_ids.data() + static_cast<size_t>(t) * 21);
                    std::copy_n(ids.data() + static_cast<size_t>(t) * top + 32, 5,
                                compact_ids.data() + static_cast<size_t>(t) * 21 + 16);
                }
                const Array compact_indices(compact_ids.data(), {seq, 21}, mx::int32);
                auto compact_out = sparse_attn_gpu(q64, swa_poison, global_poison, compact_indices, sink64,
                                                   0, window, ring, 0, 0, false, true, swa_gs, global_gs, false, true);
                require_true(compare_exact_bf16(poison_out, compact_out, tag + " compact empty-tile parity").equal,
                             tag + " compact empty-tile parity");

                // Unaligned contiguous slice views (+2 B SWA, +4 B global) must match aligned buffers at 0 ULP.
                auto swa_padded = mx::concatenate(
                    {mx::full({2}, uint8_t{0x7f}, mx::uint8), mx::reshape(swa_poison, {-1})}, 0);
                auto global_padded = mx::concatenate(
                    {mx::full({4}, uint8_t{0xff}, mx::uint8), mx::reshape(global_poison, {-1})}, 0);
                mx::eval(swa_padded, global_padded);
                auto swa_unaligned = mx::reshape(
                    mx::slice(swa_padded, {2}, {2 + static_cast<int>(swa_poison.size())}), swa_poison.shape());
                auto global_unaligned = mx::reshape(
                    mx::slice(global_padded, {4}, {4 + static_cast<int>(global_poison.size())}), global_poison.shape());
                require_true(swa_unaligned.flags().row_contiguous && global_unaligned.flags().row_contiguous,
                             tag + " unaligned views must remain row-contiguous");
                auto unaligned_out = sparse_attn_gpu(q64, swa_unaligned, global_unaligned, indices, sink64,
                                                     0, window, ring, 0, 0, false, true, swa_gs, global_gs, false, true);
                require_true(compare_exact_bf16(poison_out, unaligned_out, tag + " unaligned slice parity").equal,
                             tag + " unaligned slice parity");

                for (int g_tile = 0; g_tile < 4; ++g_tile) {
                    const int h_lo = g_tile * 16;
                    auto slice_out = sparse_attn_gpu(
                        mx::slice(q64, {0, h_lo, 0}, {seq, h_lo + 16, dim}),
                        swa_poison, global_poison, indices,
                        mx::slice(sink64, {h_lo}, {h_lo + 16}),
                        0, window, ring, 0, 0, false, true, swa_gs, global_gs, false, true);
                    require_true(compare_exact_bf16(
                        mx::slice(poison_out, {0, h_lo, 0}, {seq, h_lo + 16, dim}),
                        slice_out, tag + " tile=" + std::to_string(g_tile)).equal,
                        tag + " multi-tile parity");
                }
            }
        }
    }

    {
        constexpr int seq = 16, width = 64;
        auto q = synth_array({seq, heads, width}, mx::bfloat16, 8108u, 0.8f);
        auto swa = quant::pack_fp8_ue8m0_gpu(
            synth_array({seq, width}, mx::bfloat16, 8109u, 0.6f), swa_gs);
        const auto global = mx::zeros({1, width / 2 + width / global_gs}, mx::uint8);
        const auto indices = mx::full({seq, 1}, -1, mx::int32);
        const auto attend = [&](bool nax) {
            return sparse_attn_gpu(q, swa, global, indices, sink, 0, 128, ring,
                                   0, 0, false, false, swa_gs, global_gs, false, nax);
        };
        const auto before = calls();
        require_true(compare_exact_bf16(attend(false), attend(true), "narrow head fallback").equal,
                     "narrow head fallback exact parity");
        require_true(calls() == before, "narrow head fallback must not launch NAX");
    }
    std::puts("PASS DeepSeek sparse NAX prefill FP32, BF16 ULP, exact fallback and chunk parity");
}

void test_gate_f_production_gpu_and_quant() {
    std::printf("[Gate F] Production-geometry GPU operators (5120d, 64h, 16384 pool) + MXFP8/affine2/3...\n");

    // 1. Production-geometry single-layer GPU Indexer + Sparse Attention + mHC + Router
    //    using real PagedGlobalPool (grown 4096 -> 8192 -> 16384) and PagedSwaRing (zero concat).
    {
        Config prod = Config::production_40();
        const int pool_len = 16384;
        const int n_heads = prod.num_heads;          // 64
        const int head_dim = prod.head_dim;          // 512
        const int idx_heads = prod.index_n_heads;    // 32
        const int idx_dim = prod.index_head_dim;     // 128
        const int swa_stride = prod.packed_swa_bytes_per_row();        // 528
        const int main_stride = prod.packed_global_kv_bytes_per_row(); // 288
        const int idx_stride = prod.packed_index_k_bytes_per_row();    // 68

        // Populate real PagedGlobalPool across multiple slab growths (4096 -> 8192 -> 16384)
        PagedGlobalPool pool(1, prod.global_page_rows, main_stride, idx_stride, prod.max_position_embeddings);
        for (int off = 0; off < pool_len; off += 4096) {
            pool.append_gpu(mx::zeros({4096, main_stride}, mx::uint8),
                            mx::zeros({4096, idx_stride}, mx::uint8));
        }
        require_true(pool.length() == pool_len && pool.capacity_rows() == 16384,
                     "PagedGlobalPool slab growth to 16384");

        PagedSwaRing ring(prod.swa_ring_size, prod.window_size, swa_stride);
        ring.write_rows_gpu(pool_len - prod.swa_ring_size,
                            mx::zeros({prod.swa_ring_size, swa_stride}, mx::uint8));
        auto main_pool = pool.main_view(pool_len);
        auto idx_pool = pool.index_view(pool_len);
        auto swa_ring = ring.ring_array();
        auto sink = synth_array({n_heads}, mx::float32, 701u, 0.3f);
        auto empty_cm = mx::zeros({1, 1}, mx::uint32);

        const int mix_hc = (2 + prod.hc_mult) * prod.hc_mult;
        auto hc_fn = synth_array({mix_hc, prod.hc_mult * prod.hidden_size}, mx::float32, 702u, 0.02f);
        auto hc_sc = synth_array({3}, mx::float32, 703u, 0.25f);
        auto hc_bs = synth_array({mix_hc}, mx::float32, 704u, 0.1f);
        Weights rw;
        insert_tensor(rw, "gate.weight", synth_array({prod.moe_experts, prod.hidden_size}, mx::bfloat16, 705u, 0.05f));
        insert_tensor(rw, "gate.bias", synth_array({prod.moe_experts}, mx::float32, 706u, 0.05f));
        mx::eval({main_pool, idx_pool, swa_ring, sink, hc_fn, hc_sc, hc_bs,
                  rw.get("gate.weight"), rw.get("gate.bias")});

        auto run_prod_case = [&](int seqlen, const char* label) {
            auto h = synth_array({seqlen, prod.hc_mult, prod.hidden_size}, mx::bfloat16, 710u + seqlen, 0.2f);
            auto q = synth_array({seqlen, n_heads, head_dim}, mx::bfloat16, 720u + seqlen, 0.2f);
            auto iq = synth_array({seqlen, idx_heads, idx_dim}, mx::bfloat16, 730u + seqlen, 0.2f);
            auto iw = synth_array({seqlen, idx_heads}, mx::bfloat16, 740u + seqlen, 0.1f);
            mx::eval({h, q, iq, iw});

            auto exec_once = [&]() {
                auto mv = pool.main_view(pool_len);
                auto iv = pool.index_view(pool_len);
                auto rv = ring.ring_array();
                auto mix = hc_mixes(h, hc_fn, hc_sc, hc_bs, prod, false);
                auto x_in = hc_pre(h, mix.pre);
                auto gsel = moe_gate_cohort(x_in, {x_in.shape(0)}, {nullptr}, rw, "gate", prod, false);
                auto [sc, keys] = indexer_score_and_keys_gpu(
                    iq, iw, iv, empty_cm, pool_len - seqlen, 1,
                    prod.candidate_block_size, 1, false, prod.index_k_group_size);
                auto topk = select_topk_gpu(sc, keys, prod.index_topk);
                auto attn_out = sparse_attn_gpu(
                    q, rv, mv, topk, sink,
                    pool_len - seqlen, prod.window_size, prod.swa_ring_size, 0,
                    0, true, true, prod.swa_main_group_size, prod.global_kv_group_size);
                mx::eval({mix.comb, gsel.indices, gsel.weights, topk, attn_out});
                return attn_out;
            };
            (void)exec_once();
            const auto t0 = std::chrono::steady_clock::now();
            auto attn_out = exec_once();
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            require_true(attn_out.shape(0) == seqlen && attn_out.shape(1) == n_heads &&
                             attn_out.shape(2) == head_dim,
                         "production GPU output shape");
            auto finite = mx::all(mx::isfinite(mx::astype(attn_out, mx::float32))).item<bool>();
            require_true(finite, "production GPU output must be finite");
            std::printf("  [Gate F] %s (seqlen=%d, pool=%d): %.2f ms\n", label, seqlen, pool_len, ms);
        };

        run_prod_case(1, "prod W=1 decode");
        run_prod_case(256, "prod prefill");

        // Timing probe for O(seqlen * topk) scatter pack_candidate_bitmask_gpu at 128K and 1M geometry.
        for (int num_words : {512, 4096}) {
            const int seqlen = 16;
            const int k_blk = 2048;
            const int num_blocks = num_words * 32;
            std::vector<int32_t> tb(static_cast<size_t>(seqlen) * k_blk);
            for (int t = 0; t < seqlen; ++t) {
                for (int k = 0; k < k_blk; ++k) {
                    tb[static_cast<size_t>(t) * k_blk + k] = (k * (num_blocks / k_blk) + t) % num_blocks;
                }
            }
            auto tb_buf = mx::allocator::malloc(tb.size() * sizeof(int32_t));
            std::memcpy(tb_buf.buffer().raw_ptr(), tb.data(), tb.size() * sizeof(int32_t));
            Array tb_arr(std::move(tb_buf), {seqlen, k_blk}, mx::int32);
            Array bs_arr = mx::ones({seqlen, num_blocks}, mx::float32);
            mx::eval({tb_arr, bs_arr});
            auto warm = pack_candidate_bitmask_gpu(tb_arr, bs_arr, num_blocks);
            mx::eval(warm);
            const auto p0 = std::chrono::steady_clock::now();
            auto res = pack_candidate_bitmask_gpu(tb_arr, bs_arr, num_blocks);
            mx::eval(res);
            const auto p1 = std::chrono::steady_clock::now();
            const double pms = std::chrono::duration<double, std::milli>(p1 - p0).count();
            require_true(res.shape(0) == seqlen && res.shape(1) == num_words,
                         "pack_candidate_bitmask_gpu prod shape");
            std::printf("  [Gate F] pack_cand_mask_gpu (seqlen=%d, num_words=%d, topk=%d): %.3f ms\n",
                        seqlen, num_words, k_blk, pms);
        }
    }

    // 2. Quantized MXFP8 compressor/wo_a + mixed-bit 2-bit/3-bit affine gs=64 experts.{w1,w3,w2}
    //    + BF16 head readout + active-cone TurnMark/StepMark guards
    {
        Config cfg = Config::mini_4();
        Model m = build_mini_model(cfg, 808u);
        m.weights.tensors.at(m.key("head.weight")) =
            mx::astype(m.weights.get(m.key("head.weight")), mx::bfloat16);

        const std::string lp1 = m.layer_key(1);
        auto quantize_to_mxfp8 = [&](const std::string& pfx) {
            auto w_bf16 = mx::astype(m.weights.get(pfx + ".weight"), mx::bfloat16);
            auto packed = mx::quantize(w_bf16, 32, 8, "mxfp8");
            m.weights.tensors.at(pfx + ".weight") = packed[0];
            m.weights.tensors.emplace(pfx + ".scales", packed[1]);
            m.weights.overrides[pfx] = {32, 8};
            m.weights.modes[pfx] = QuantMode::mxfp8;
        };
        auto quantize_to_affine = [&](const std::string& pfx, int bits) {
            auto w_bf16 = mx::astype(m.weights.get(pfx + ".weight"), mx::bfloat16);
            auto packed = mx::quantize(w_bf16, 64, bits, "affine");
            m.weights.tensors.at(pfx + ".weight") = packed[0];
            m.weights.tensors.emplace(pfx + ".scales", packed[1]);
            m.weights.tensors.emplace(pfx + ".biases", packed[2]);
            m.weights.overrides[pfx] = {64, bits};
            m.weights.modes[pfx] = QuantMode::affine;
        };
        quantize_to_mxfp8(lp1 + ".attn.compressor.wkv");
        quantize_to_mxfp8(lp1 + ".attn.compressor.wgate");
        quantize_to_mxfp8(lp1 + ".attn.wo_a");
        // Mixed-bit affine gs=64 experts: 2-bit w1/w3 + 3-bit w2
        quantize_to_affine(lp1 + ".ffn.experts.w1", 2);
        quantize_to_affine(lp1 + ".ffn.experts.w3", 2);
        quantize_to_affine(lp1 + ".ffn.experts.w2", 3);

        Session s(cfg);
        std::vector<Session*> sv{&s};
        std::vector<int32_t> toks{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
        std::vector<Array> lg;
        forward_prefill_cohort(m, sv, {{toks, {}, true, false}}, nullptr,
                               vf::precision::exact, false, lg);
        mx::eval(lg[0]);
        require_true(lg[0].dtype() == mx::float32 && lg[0].shape(1) == cfg.vocab_size,
                     "BF16 head readout must return FP32 logits");
        require_true(mx::all(mx::isfinite(lg[0])).item<bool>(),
                     "MXFP8 compressor/wo_a + affine2/3 experts logits must be finite");

        // Verify both save_turn_mark() and save_step_mark() reject active unflushed cone.
        Session s_cone(cfg);
        std::vector<Session*> svc{&s_cone};
        std::vector<Array> clg;
        forward_prefill_cohort(m, svc, {{{1, 2, 3, 4, 5}, {}, false, false}}, nullptr,
                               vf::precision::exact, true, clg);
        bool turn_threw = false;
        try { (void)s_cone.save_turn_mark(); } catch (const std::logic_error&) { turn_threw = true; }
        require_true(turn_threw, "save_turn_mark must reject active unflushed cone");
        bool step_threw = false;
        try { (void)s_cone.save_step_mark(); } catch (const std::logic_error&) { step_threw = true; }
        require_true(step_threw, "save_step_mark must reject active unflushed cone");
    }

    // 3. 0-ULP parity for fast MQA16/MQA8 sparse attention, NAX tiled indexer, fused weighted SwiGLU,
    //    and sorted grouped MoE prefill (W=1 vs W=4 lane equality).
    {
        Config prod = Config::production_40();
        const int pool_len = 512;
        PagedGlobalPool pool(1, prod.global_page_rows, prod.packed_global_kv_bytes_per_row(),
                             prod.packed_index_k_bytes_per_row(), prod.max_position_embeddings);
        auto kv_raw = synth_array({pool_len, prod.head_dim}, mx::bfloat16, 901u, 0.5f);
        auto ik_raw = synth_array({pool_len, prod.index_head_dim}, mx::bfloat16, 902u, 0.5f);
        pool.append_gpu(quant::pack_fp4_e4m3_gpu(kv_raw, prod.global_kv_group_size),
                        quant::pack_fp4_ue8m0_gpu(ik_raw, prod.index_k_group_size));
        PagedSwaRing ring(prod.swa_ring_size, prod.window_size, prod.packed_swa_bytes_per_row());
        ring.write_rows_gpu(0, quant::pack_fp8_ue8m0_gpu(
            synth_array({prod.swa_ring_size, prod.head_dim}, mx::bfloat16, 903u, 0.5f),
            prod.swa_main_group_size));
        auto mv = pool.main_view(pool_len);
        auto iv = pool.index_view(pool_len);
        auto rv = ring.ring_array();
        auto sink = synth_array({prod.num_heads}, mx::float32, 904u, 0.4f);

        // MQA16 (seqlen=16) and MQA8 (seqlen=4) must match 1-head (seqlen=1) at 0-ULP.
        auto q16 = synth_array({16, prod.num_heads, prod.head_dim}, mx::bfloat16, 905u, 0.3f);
        auto topk16 = mx::broadcast_to(mx::expand_dims(mx::arange(0, 512, mx::int32), 0), {16, 512});
        auto o_mqa16 = sparse_attn_gpu(q16, rv, mv, topk16, sink, 480, prod.window_size,
                                       prod.swa_ring_size, 0, 0, true, true,
                                       prod.swa_main_group_size, prod.global_kv_group_size);
        auto o_mqa8 = sparse_attn_gpu(mx::slice(q16, {0, 0, 0}, {4, prod.num_heads, prod.head_dim}),
                                      rv, mv, mx::slice(topk16, {0, 0}, {4, 512}), sink, 480,
                                      prod.window_size, prod.swa_ring_size, 0, 0, true, true,
                                      prod.swa_main_group_size, prod.global_kv_group_size);
        std::vector<Array> ref_slices;
        for (int t = 0; t < 16; ++t) {
            ref_slices.push_back(sparse_attn_gpu(
                mx::slice(q16, {t, 0, 0}, {t + 1, prod.num_heads, prod.head_dim}), rv, mv,
                mx::slice(topk16, {t, 0}, {t + 1, 512}), sink, 480 + t, prod.window_size,
                prod.swa_ring_size, 0, 0, true, true,
                prod.swa_main_group_size, prod.global_kv_group_size));
        }
        auto o_ref16 = mx::concatenate(ref_slices, 0);
        require_true(mx::array_equal(mx::view(mx::contiguous(o_mqa16), mx::uint16),
                                     mx::view(mx::contiguous(o_ref16), mx::uint16)).item<bool>(),
                     "mqa16 sparse_attn_gpu must match 1-head kernel at 0-ULP");
        require_true(mx::array_equal(mx::view(mx::contiguous(o_mqa8), mx::uint16),
                                     mx::view(mx::contiguous(mx::slice(o_ref16, {0, 0, 0}, {4, prod.num_heads, prod.head_dim})), mx::uint16)).item<bool>(),
                     "mqa8 sparse_attn_gpu must match 1-head kernel at 0-ULP");

        // NAX tiled indexer (max_vis=512, with and without candidate mask) must match scalar kernel.
        auto iq8 = quant::fp4_ue8m0_bf16_gpu(synth_array({8, prod.index_n_heads, prod.index_head_dim}, mx::bfloat16, 906u, 0.3f), 32);
        auto iw8 = synth_array({8, prod.index_n_heads}, mx::bfloat16, 907u, 0.2f);
        auto empty_cm = mx::zeros({1, 1}, mx::uint32);
        auto pre_k = dequant_index_k_bf16_gpu(iv, prod.index_head_dim, prod.index_k_group_size);
        auto [sc_fast, k_fast] = indexer_score_and_keys_gpu(iq8, iw8, iv, empty_cm, 500, 1, 8, 1, false, 32, &pre_k);
        auto iv200 = mx::slice(iv, {0, 0}, {200, iv.shape(1)});
        auto [sc_ref, k_ref] = indexer_score_and_keys_gpu(iq8, iw8, iv200, empty_cm, 500, 1, 8, 1, false, 32);
        require_true(mx::array_equal(mx::view(mx::contiguous(mx::slice(sc_fast, {0, 0}, {8, 200})), mx::uint32),
                                     mx::view(mx::contiguous(sc_ref), mx::uint32)).item<bool>(),
                     "NAX indexer scores must match scalar kernel at 0-ULP");
        require_true(mx::array_equal(mx::contiguous(mx::slice(k_fast, {0, 0}, {8, 200})),
                                     mx::contiguous(k_ref)).item<bool>(),
                     "NAX indexer sort keys must match scalar kernel at 0-ULP");
        // With candidate bitmask active (alternating blocks masked out)
        auto cm8 = mx::full({8, 2}, static_cast<uint32_t>(0x55555555u), mx::uint32);
        auto [sc_cm_fast, k_cm_fast] = indexer_score_and_keys_gpu(iq8, iw8, iv, cm8, 500, 1, 8, 2, true, 32, &pre_k);
        auto [sc_cm_ref, k_cm_ref] = indexer_score_and_keys_gpu(iq8, iw8, iv200, cm8, 500, 1, 8, 2, true, 32);
        require_true(mx::array_equal(mx::view(mx::contiguous(mx::slice(sc_cm_fast, {0, 0}, {8, 200})), mx::uint32),
                                     mx::view(mx::contiguous(sc_cm_ref), mx::uint32)).item<bool>(),
                     "NAX indexer with candidate mask must match scalar kernel at 0-ULP");
        require_true(mx::array_equal(mx::contiguous(mx::slice(k_cm_fast, {0, 0}, {8, 200})),
                                     mx::contiguous(k_cm_ref)).item<bool>(),
                     "NAX indexer candidate-masked keys must match scalar kernel at 0-ULP");

        // NAX indexer multi-chunk K_offset + causal boundary + non-trivial candidate mask + low-32 key bits
        // covering both k_chunk=8192 (q_len=33, max_vis=8200) and k_chunk=16384 (q_len=2, max_vis=16392)
        // on both shared pre-dequantized K and chunked on-the-fly dequantization paths.
        {
            const int k_total = 16392;
            PagedGlobalPool big_pool(1, prod.global_page_rows, prod.packed_global_kv_bytes_per_row(),
                                     prod.packed_index_k_bytes_per_row(), prod.max_position_embeddings);
            auto big_kv = mx::zeros({k_total, prod.head_dim}, mx::bfloat16);
            auto big_ik = synth_array({k_total, prod.index_head_dim}, mx::bfloat16, 920u, 0.5f);
            big_pool.append_gpu(quant::pack_fp4_e4m3_gpu(big_kv, prod.global_kv_group_size),
                                quant::pack_fp4_ue8m0_gpu(big_ik, prod.index_k_group_size));
            auto iv_big = big_pool.index_view(k_total);
            auto pre_big = dequant_index_k_bf16_gpu(iv_big, prod.index_head_dim, prod.index_k_group_size);

            struct ChunkCase {
                int q_len;
                int k_chunk;
                int max_vis;
            };
            const std::array<ChunkCase, 2> cases{{{33, 8192, 8200}, {2, 16384, 16392}}};
            for (const auto& cc : cases) {
                auto iq_c = quant::fp4_ue8m0_bf16_gpu(
                    synth_array({cc.q_len, prod.index_n_heads, prod.index_head_dim}, mx::bfloat16,
                                921u + static_cast<uint32_t>(cc.q_len), 0.3f), 32);
                auto iw_c = synth_array({cc.q_len, prod.index_n_heads}, mx::bfloat16,
                                        922u + static_cast<uint32_t>(cc.q_len), 0.2f);
                auto iv_c = mx::slice(iv_big, {0, 0}, {cc.max_vis, iv_big.shape(1)});
                auto pre_c = mx::slice(pre_big, {0, 0}, {cc.max_vis, prod.index_head_dim});
                const int bsz = prod.candidate_block_size;  // 8
                const int chunk_words = cc.k_chunk / (bsz * 32);  // 32 or 64 exact words
                const int mask_words = (cc.max_vis + bsz * 32 - 1) / (bsz * 32);
                // Non-trivial mask: word 0 is 0 (masked out) while chunk-2 word chunk_words has bit 0 set
                // (unmasked for g = k_chunk..k_chunk+7) and bit 1 clear, catching any k_offset=0 bug.
                std::vector<uint32_t> cm_host(static_cast<size_t>(cc.q_len) * static_cast<size_t>(mask_words), 0u);
                for (int t = 0; t < cc.q_len; ++t) {
                    cm_host[static_cast<size_t>(t) * static_cast<size_t>(mask_words) + static_cast<size_t>(chunk_words)] = 0x55555555u;
                }
                auto cm_buf = mx::allocator::malloc(cm_host.size() * sizeof(uint32_t));
                std::memcpy(cm_buf.buffer().raw_ptr(), cm_host.data(), cm_host.size() * sizeof(uint32_t));
                Array cm_c(std::move(cm_buf), {cc.q_len, mask_words}, mx::uint32);

                // q_start_pos = k_chunk -> t=0 has comp_len = k_chunk+1 (g=k_chunk visible, g=k_chunk+1 first invisible).
                const int q_start = cc.k_chunk;
                auto [sc_pre, k_pre] = indexer_score_and_keys_gpu(
                    iq_c, iw_c, iv_c, cm_c, q_start, 1, bsz, mask_words, true, 32, &pre_c);
                auto [sc_chk, k_chk] = indexer_score_and_keys_gpu(
                    iq_c, iw_c, iv_c, cm_c, q_start, 1, bsz, mask_words, true, 32, nullptr);

                require_true(mx::array_equal(mx::view(mx::contiguous(sc_pre), mx::uint32),
                                             mx::view(mx::contiguous(sc_chk), mx::uint32)).item<bool>(),
                             "NAX indexer shared pre_k vs chunked dequant scores must match at 0-ULP");
                require_true(mx::array_equal(mx::contiguous(k_pre), mx::contiguous(k_chk)).item<bool>(),
                             "NAX indexer shared pre_k vs chunked dequant keys must match at 0-ULP");

                // Independent scalar reference on chunk-2 tail [k_chunk..max_vis) (8 rows < 256 -> scalar Metal kernel).
                const int tail_n = cc.max_vis - cc.k_chunk;
                auto iv_tail = mx::slice(iv_c, {cc.k_chunk, 0}, {cc.max_vis, iv_c.shape(1)});
                auto cm_tail = mx::slice(cm_c, {0, chunk_words}, {cc.q_len, mask_words});
                auto [sc_ref_t, k_ref_t] = indexer_score_and_keys_gpu(
                    iq_c, iw_c, iv_tail, cm_tail, 0, 1, bsz, mask_words - chunk_words, true, 32, nullptr);

                auto sc_got_t = mx::contiguous(mx::slice(sc_pre, {0, cc.k_chunk}, {cc.q_len, cc.max_vis}));
                auto k_got_t = mx::contiguous(mx::slice(k_pre, {0, cc.k_chunk}, {cc.q_len, cc.max_vis}));
                auto sc_ref_c = mx::contiguous(sc_ref_t);
                auto k_ref_c = mx::contiguous(k_ref_t);
                mx::eval({sc_got_t, k_got_t, sc_ref_c, k_ref_c});

                require_true(mx::array_equal(mx::view(sc_got_t, mx::uint32),
                                             mx::view(sc_ref_c, mx::uint32)).item<bool>(),
                             "NAX indexer chunk-2 scores must match scalar kernel at 0-ULP");
                const float* sc_p = sc_got_t.data<float>();
                const uint64_t* kg_p = k_got_t.data<uint64_t>();
                const uint64_t* kr_p = k_ref_c.data<uint64_t>();
                // t=0: g=k_chunk visible (finite), g=k_chunk+1 first invisible (-inf).
                require_true(std::isfinite(sc_p[0]),
                             "NAX indexer chunk-2 cross-boundary key g=k_chunk must be finite/visible");
                require_true(sc_p[1] == -std::numeric_limits<float>::infinity(),
                             "NAX indexer chunk-2 first invisible key g=k_chunk+1 must be -inf");
                // t=1: g=k_chunk and g=k_chunk+1 visible, g=k_chunk+2 invisible.
                require_true(std::isfinite(sc_p[tail_n]) && std::isfinite(sc_p[tail_n + 1]) &&
                                 sc_p[tail_n + 2] == -std::numeric_limits<float>::infinity(),
                             "NAX indexer chunk-2 t=1 causal frontier mismatch");
                // Every key in chunk 2 must match scalar upper-32 score bits and carry exact absolute low-32 index.
                for (int t = 0; t < cc.q_len; ++t) {
                    for (int j = 0; j < tail_n; ++j) {
                        const uint64_t got = kg_p[t * tail_n + j];
                        const uint64_t ref = kr_p[t * tail_n + j];
                        const uint64_t expect = (ref & 0xFFFFFFFF00000000ULL) | static_cast<uint64_t>(cc.k_chunk + j);
                        require_true(got == expect,
                                     "NAX indexer chunk-2 uint64 sort key mismatch (high score or low-32 k_offset)");
                    }
                }
                // Word-0 masked-out column g=0 must be -inf with low-32 index 0.
                auto sc_g0 = mx::contiguous(mx::slice(sc_pre, {0, 0}, {1, 1}));
                auto k_g0 = mx::contiguous(mx::slice(k_pre, {0, 0}, {1, 1}));
                mx::eval({sc_g0, k_g0});
                require_true(sc_g0.data<float>()[0] == -std::numeric_limits<float>::infinity() &&
                                 (k_g0.data<uint64_t>()[0] & 0xFFFFFFFFULL) == 0ULL,
                             "NAX indexer masked-out chunk-1 key g=0 must be -inf with idx 0");
            }
        }

        // Fused weighted SwiGLU BF16 vs stock path at 0-ULP (including exact Sigmoid rounding boundary).
        {
            Array cg = mx::array({2.0f}, mx::bfloat16);
            Array cu = mx::array({1.0f}, mx::bfloat16);
            const float cw_f = std::bit_cast<float>(0x3e000251u);
            Array cw = mx::array({cw_f}, mx::float32);
            auto c_fused = swiglu_clamped_weighted_bf16_gpu(mx::reshape(cg, {1, 1, 1}),
                                                            mx::reshape(cu, {1, 1, 1}), cw, 10.0f);
            auto c_stock = mx::astype(mx::multiply(swiglu_clamped(mx::reshape(cg, {1, 1, 1}),
                                                                  mx::reshape(cu, {1, 1, 1}), 10.0f),
                                                   mx::reshape(cw, {1, 1, 1})),
                                      mx::bfloat16);
            auto cf_u = mx::contiguous(mx::view(c_fused, mx::uint16));
            auto cs_u = mx::contiguous(mx::view(c_stock, mx::uint16));
            mx::eval({cf_u, cs_u});
            require_true(cf_u.data<uint16_t>()[0] == 0x3e62u && cs_u.data<uint16_t>()[0] == 0x3e62u,
                         "fused weighted SwiGLU must match pinned MLX Sigmoid at 0x3e000251 -> 0x3e62");
        }
        auto sg = synth_array({128, 1, 256}, mx::bfloat16, 908u, 4.0f);
        auto su = synth_array({128, 1, 256}, mx::bfloat16, 909u, 4.0f);
        auto sw = synth_array({128}, mx::float32, 910u, 0.5f);
        auto sw_fused = swiglu_clamped_weighted_bf16_gpu(sg, su, sw, prod.swiglu_limit);
        auto sw_stock = mx::astype(mx::multiply(swiglu_clamped(sg, su, prod.swiglu_limit),
                                                mx::expand_dims(mx::expand_dims(sw, -1), -1)),
                                   mx::bfloat16);
        require_true(mx::array_equal(mx::view(mx::contiguous(sw_fused), mx::uint16),
                                     mx::view(mx::contiguous(sw_stock), mx::uint16)).item<bool>(),
                     "fused weighted SwiGLU must match stock at 0-ULP");

        // Sorted grouped MoE prefill with affine 2-bit w1/w3 + 3-bit w2 (gs=64) experts:
        // 1) N=63 matches stock MLX unsorted graph at 0-ULP,
        // 2) N=64 matches stock MLX sorted graph at 0-ULP (fused route_maps + weighted SwiGLU),
        // 3) equal-length W=1 vs W=4 (4 distinct lanes) matches at 0-ULP on both sides of 63/64
        //    (L=63 stays unsorted for both W=1 and W=4 via min_lane_len, L=64 stays sorted).
        Config mcfg = Config::mini_4();
        Model mm = build_mini_model(mcfg, 911u);
        const std::string lp0 = mm.layer_key(0);
        auto quantize_aff_exp = [&](const std::string& pfx, int bits) {
            auto w = mm.weights.get(pfx + ".weight");
            auto q = mx::quantize(w, 64, bits, "affine");
            mx::eval(q);
            mm.weights.tensors.insert_or_assign(pfx + ".weight", q[0]);
            mm.weights.tensors.insert_or_assign(pfx + ".scales", q[1]);
            mm.weights.tensors.insert_or_assign(pfx + ".biases", q[2]);
            mm.weights.overrides[pfx] = {64, bits};
            mm.weights.modes[pfx] = QuantMode::affine;
        };
        quantize_aff_exp(lp0 + ".ffn.experts.w1", 2);
        quantize_aff_exp(lp0 + ".ffn.experts.w3", 2);
        quantize_aff_exp(lp0 + ".ffn.experts.w2", 3);

        auto stock_moe = [&](const Array& x, const GateSelection& sel, bool sorted) {
            const int n = x.shape(0), topk = sel.indices.shape(1), dim = x.shape(1);
            auto ord = mx::argsort(sel.indices, -1);
            auto s_idx = mx::take_along_axis(sel.indices, ord, -1);
            auto s_w = mx::take_along_axis(sel.weights, ord, -1);
            Array dn(0.0f);
            if (sorted) {
                auto flat = mx::reshape(s_idx, {-1});
                auto order = mx::argsort(flat);
                auto ids = mx::take(flat, order, 0);
                auto inv = mx::argsort(order);
                auto rm = mx::floor_divide(order, Array(static_cast<uint32_t>(topk), mx::uint32));
                auto xs = mx::expand_dims(mx::take(x, rm, 0), 1);
                auto g = mm.weights.expert(xs, ids, lp0 + ".ffn.experts.w1", true);
                auto u = mm.weights.expert(xs, ids, lp0 + ".ffn.experts.w3", true);
                auto sws = mx::take(mx::reshape(s_w, {-1}), order, 0);
                auto act = mx::astype(mx::multiply(swiglu_clamped(g, u, mcfg.swiglu_limit),
                                                   mx::expand_dims(mx::expand_dims(sws, -1), -1)),
                                      x.dtype());
                dn = mx::reshape(mx::take(mx::squeeze(mm.weights.expert(act, ids, lp0 + ".ffn.experts.w2", true), 1), inv, 0),
                                 {n, topk, dim});
            } else {
                auto x_exp = mx::expand_dims(mx::expand_dims(x, 1), 2);
                auto g = mm.weights.expert(x_exp, s_idx, lp0 + ".ffn.experts.w1", false);
                auto u = mm.weights.expert(x_exp, s_idx, lp0 + ".ffn.experts.w3", false);
                auto act = mx::astype(mx::multiply(swiglu_clamped(g, u, mcfg.swiglu_limit),
                                                   mx::expand_dims(mx::expand_dims(s_w, -1), -1)),
                                      x.dtype());
                dn = mx::squeeze(mm.weights.expert(act, s_idx, lp0 + ".ffn.experts.w2", false), 2);
            }
            auto sh_g = mm.weights.linear(x, lp0 + ".ffn.shared_experts.w1", false);
            auto sh_u = mm.weights.linear(x, lp0 + ".ffn.shared_experts.w3", false);
            auto sh_act = mx::astype(swiglu_clamped(sh_g, sh_u, mcfg.swiglu_limit), x.dtype());
            auto sh_out = mm.weights.linear(sh_act, lp0 + ".ffn.shared_experts.w2", false);
            return moe_sum_routed_shared(dn, sh_out);
        };

        auto x64 = synth_array({64, mcfg.hidden_size}, mx::bfloat16, 912u, 0.2f);
        auto x63 = mx::slice(x64, {0, 0}, {63, mcfg.hidden_size});
        auto sel64 = moe_gate_cohort(x64, {x64.shape(0)}, {nullptr}, mm.weights, lp0 + ".ffn.gate", mcfg, false);
        GateSelection sel63{
            mx::slice(sel64.indices, {0, 0}, {63, mcfg.moe_topk}),
            mx::slice(sel64.weights, {0, 0}, {63, mcfg.moe_topk}),
        };
        auto y63_got = moe_forward_routed(x63, sel63, mm.weights, lp0 + ".ffn", mcfg, false);
        auto y63_ref = stock_moe(x63, sel63, false);
        auto y64_got = moe_forward_routed(x64, sel64, mm.weights, lp0 + ".ffn", mcfg, false);
        auto y64_ref = stock_moe(x64, sel64, true);
        require_true(mx::array_equal(mx::view(mx::contiguous(y63_got), mx::uint16),
                                     mx::view(mx::contiguous(y63_ref), mx::uint16)).item<bool>(),
                     "affine 2/3-bit MoE N=63 must match stock unsorted MLX graph at 0-ULP");
        require_true(mx::array_equal(mx::view(mx::contiguous(y64_got), mx::uint16),
                                     mx::view(mx::contiguous(y64_ref), mx::uint16)).item<bool>(),
                     "affine 2/3-bit MoE N=64 must match stock sorted MLX graph at 0-ULP");

        for (int L : {63, 64}) {
            auto lx0 = synth_array({L, mcfg.hidden_size}, mx::bfloat16, 930u + static_cast<uint32_t>(L), 0.2f);
            auto lx1 = synth_array({L, mcfg.hidden_size}, mx::bfloat16, 940u + static_cast<uint32_t>(L), 0.2f);
            auto lx2 = synth_array({L, mcfg.hidden_size}, mx::bfloat16, 950u + static_cast<uint32_t>(L), 0.2f);
            auto lx3 = synth_array({L, mcfg.hidden_size}, mx::bfloat16, 960u + static_cast<uint32_t>(L), 0.2f);
            auto ls0 = moe_gate_cohort(lx0, {lx0.shape(0)}, {nullptr}, mm.weights, lp0 + ".ffn.gate", mcfg, false);
            auto ls1 = moe_gate_cohort(lx1, {lx1.shape(0)}, {nullptr}, mm.weights, lp0 + ".ffn.gate", mcfg, false);
            auto ls2 = moe_gate_cohort(lx2, {lx2.shape(0)}, {nullptr}, mm.weights, lp0 + ".ffn.gate", mcfg, false);
            auto ls3 = moe_gate_cohort(lx3, {lx3.shape(0)}, {nullptr}, mm.weights, lp0 + ".ffn.gate", mcfg, false);
            auto ly1 = moe_forward_routed(lx0, ls0, mm.weights, lp0 + ".ffn", mcfg, false, L);
            auto lx4 = mx::concatenate({lx0, lx1, lx2, lx3}, 0);
            GateSelection ls4{
                mx::concatenate({ls0.indices, ls1.indices, ls2.indices, ls3.indices}, 0),
                mx::concatenate({ls0.weights, ls1.weights, ls2.weights, ls3.weights}, 0),
            };
            auto ly4 = moe_forward_routed(lx4, ls4, mm.weights, lp0 + ".ffn", mcfg, false, L);
            require_true(mx::array_equal(mx::view(mx::contiguous(ly1), mx::uint16),
                                         mx::view(mx::contiguous(mx::slice(ly4, {0, 0}, {L, mcfg.hidden_size})), mx::uint16)).item<bool>(),
                         "affine 2/3-bit MoE W=1 vs W=4 distinct lanes must match at 0-ULP on both sides of 63/64");
        }
    }

    std::printf("[Gate F] PASS\n");
}

void test_single_row_mqa8(bool benchmark) {
    const auto cfg = Config::production_40();
    const auto q = synth_array({1, cfg.num_heads, cfg.head_dim}, mx::bfloat16, 3301u, 0.4f);
    const auto sink = synth_array({cfg.num_heads}, mx::float32, 3302u, 0.4f);
    const auto ring = quant::pack_fp8_ue8m0_gpu(
        synth_array({cfg.swa_ring_size, cfg.head_dim}, mx::bfloat16, 3303u, 0.5f),
        cfg.swa_main_group_size);
    for (int context : {8192, 65536}) {
        const int pos = context - 1;
        for (int ratio : {0, 1, 2}) {
            if (benchmark && ratio == 0) continue;
            const int available = ratio == 0 ? 1 : context / ratio;
            const auto pool = quant::pack_fp4_e4m3_gpu(
                synth_array({available, cfg.head_dim}, mx::bfloat16, 3304u, 0.5f),
                cfg.global_kv_group_size);
            mx::eval(q, sink, ring, pool);
            for (int count : {1, 63, 64, 65, 512}) {
                if (benchmark && count != 512) continue;
                std::vector<int32_t> ids(static_cast<size_t>(count));
                for (int j = 0; j < count; ++j) {
                    ids[j] = (j % 17 == 0) ? -1 : ((j * 137 + pos / 3) % available);
                }
                Array topk(ids.begin(), {1, count}, mx::int32);
                const auto run = [&](bool mqa8, int valid_start) {
                    return sparse_attn_gpu(q, ring, pool, topk, sink, pos, cfg.window_size,
                                           cfg.swa_ring_size, valid_start, 0, true, ratio != 0,
                                           cfg.swa_main_group_size, cfg.global_kv_group_size, mqa8);
                };
                for (int live_swa : {1, 63, 64, 65, cfg.window_size}) {
                    require_true(compare_exact_bf16(run(false, pos + 1 - live_swa),
                                                    run(true, pos + 1 - live_swa),
                                                    "single-row MQA8").equal,
                                 "single-row MQA8 diverged");
                }
                if (benchmark) {
                    std::array<std::vector<double>, 2> samples;
                    for (int j = -4; j < 13; ++j) {
                        for (int k = 0; k < 2; ++k) {
                            const int mode = (j + k + 4) % 2;
                            const auto start = std::chrono::steady_clock::now();
                            mx::eval(run(mode != 0, 0));
                            if (j >= 0) {
                                samples[mode].push_back(std::chrono::duration<double, std::micro>(
                                    std::chrono::steady_clock::now() - start).count());
                            }
                        }
                    }
                    for (auto& sample : samples) std::sort(sample.begin(), sample.end());
                    std::printf("context=%d ratio=%d stock_us=%.2f mqa8_us=%.2f speedup=%.3fx\n",
                                context, ratio, samples[0][6], samples[1][6],
                                samples[0][6] / samples[1][6]);
                }
            }
        }
    }
    std::printf("[MQA8] SWA and ratio 1/2 attention 0-ULP\n");
}

// Decode logits must not change when the switch `env` turns on. Both runs turn `control_env` off,
// so the control run uses the 64-thread per-head kernel.
void require_decode_switch_exact(const char* env, const char* control_env, const char* label) {
    const auto cfg = Config::mini_4();
    const auto model = build_mini_model(cfg, 3401u);
    for (int width : {1, 4}) {
        std::vector<Array> stock_logits;
        for (bool candidate : {false, true}) {
            setenv(control_env, "0", 1);
            setenv(env, candidate ? "1" : "0", 1);
            std::vector<Session> storage;
            storage.reserve(width);
            std::vector<Session*> sessions;
            std::vector<PrefillSegment> segments;
            for (int i = 0; i < width; ++i) {
                storage.emplace_back(cfg);
                sessions.push_back(&storage.back());
                std::vector<int32_t> tokens(18 + i);
                for (size_t j = 0; j < tokens.size(); ++j) {
                    tokens[j] = (j * 19 + i * 23) % cfg.vocab_size;
                }
                segments.push_back({.tokens = std::move(tokens), .is_image = {}, .emit_logits = false});
            }
            std::vector<Array> logits;
            forward_prefill_cohort(model, sessions, segments, nullptr, vf::precision::exact, false, logits);
            for (int step = 0; step < 3; ++step) {
                std::vector<int32_t> tokens;
                for (int i = 0; i < width; ++i) tokens.push_back(step * 31 + i * 17 + 5);
                Array out(0.0f);
                forward_decode_batch(model, sessions, tokens, nullptr, nullptr, vf::precision::exact, out);
                mx::eval(out);
                if (candidate) {
                    require_true(compare_exact_f32(stock_logits[step], out, label).equal,
                                 std::string(label) + " changed decode logits");
                } else {
                    stock_logits.push_back(out);
                }
            }
        }
    }
    unsetenv(env);
    unsetenv(control_env);
    std::printf("[%s] decode trunk width 1 and 4 logits 0-ULP\n", label);
}

void test_mqa8_decode_batch() {
    require_decode_switch_exact("VESPERFORGE_DSV41_MQA8_DECODE", "VESPERFORGE_DSV41_SPLIT_ATTN", "MQA8");
}

void test_split_attn_decode_batch() {
    require_decode_switch_exact("VESPERFORGE_DSV41_SPLIT_ATTN", "VESPERFORGE_DSV41_MQA8_DECODE", "split attention");
}

void test_sparse_split_ragged_tails() {
    const auto cfg = Config::production_40();
    const int h = cfg.num_heads, d = cfg.head_dim, ring = cfg.swa_ring_size;
    const int sg = cfg.swa_main_group_size, gg = cfg.global_kv_group_size;
    const Array sink = synth_array({h}, mx::float32, 9101u, 1.0f);
    const Array inv = synth_array({cfg.rope_head_dim / 2}, mx::float32, 9102u, 0.1f);
    // The first row spans ten blocks. Other lanes exercise both sides of the
    // 8, 32 and 64 slot boundaries, an expired prefix and an empty window.
    struct Case { int window, live, top; };
    constexpr Case cases[] = {{128, 128, 512}, {7, 5, 0}, {1, 1, 8}, {31, 31, 1}, {17, 9, 16},
                              {63, 0, 0}, {64, 64, 1}, {128, 47, 65}, {9, 0, 54}, {0, 0, 127}};
    for (int rows : {6, 10, 17}) {
        std::vector<SparseAttnLane> lanes;
        std::vector<Array> expected;
        for (int r = 0; r < rows; ++r) {
            const auto [window, live, top] = cases[r % std::size(cases)];
            const int pos = 131072 + 17 * r, first = pos + 1 - live;
            const bool use_ring = r % 2 == 0;
            const uint32_t seed = 9110u + 3u * r;
            const auto q = synth_array({1, h, d}, mx::bfloat16, seed, 0.7f);
            auto swa = quant::pack_fp8_ue8m0_gpu(synth_array({ring, d}, mx::bfloat16, seed + 1, 0.9f), sg);
            auto pool = quant::pack_fp4_e4m3_gpu(synth_array({513, d}, mx::bfloat16, seed + 2, 0.8f), gg);
            mx::eval(q, swa, pool);
            mx::synchronize();
            // Poison expired SWA rows and the unused last row of the global pool.
            const int base = pos + 1 - window;
            const int stride = cfg.packed_swa_bytes_per_row();
            for (int i = 0; i < window - live; ++i) {
                const int row = use_ring ? (base + i) % ring : i;
                std::memset(swa.data<uint8_t>() + row * stride, 0x7f, stride);
            }
            const int global_stride = cfg.packed_global_kv_bytes_per_row();
            std::memset(pool.data<uint8_t>() + 512 * global_stride, 0x7f, global_stride);
            std::vector<int32_t> ids(std::max(1, top), -1);
            for (int i = 0; i < top; ++i) {
                if (i % 11 != 3 && r != 8) ids[i] = (i * 37 + r) % 512;
            }
            const Array indices(ids.begin(), {1, static_cast<int>(ids.size())}, mx::int32);
            lanes.push_back({q, swa, pool, indices, inv, pos, window, ring, first, base, use_ring, top > 0});
            auto ref = sparse_attn_gpu(q, swa, pool, indices, sink, pos, window, ring, first, base,
                                       use_ring, top > 0, sg, gg);
            expected.push_back(rope::apply_partial_traditional_gpu(ref, inv, pos, 1, cfg.rope_head_dim, true));
        }
        const auto stock = mx::concatenate(expected, 0);
        mx::eval(stock);
        mx::synchronize();
        const auto chunks = sparse_attn_split_qk_chunks(lanes, sg, gg);
        require_true(chunks.size() == (rows == 17 ? 2u : 1u), "ragged split chunk count");
        {
            std::vector<Array> poison;
            for (const auto& chunk : chunks) {
                for (const auto* buffer : {&chunk.scores, &chunk.kv}) {
                    poison.push_back(mx::full(buffer->shape(), std::numeric_limits<float>::quiet_NaN(),
                                              buffer->dtype()));
                }
            }
            mx::eval(poison);
            mx::synchronize();
        }
        const auto out = sparse_attn_split_pv_chunks(chunks, sink, h, d, true, &inv, cfg.rope_head_dim);
        const auto label = "ragged split tails rows=" + std::to_string(rows);
        require_true(out.has_primitive() && std::string_view(out.primitive().name()) == "CustomKernel",
                     label + " expected a Metal kernel");
        const auto& kernel = static_cast<const mx::fast::CustomKernel&>(out.primitive());
        const auto name = std::get<0>(kernel.state());
        const auto expected_pv = rows == 17 ? "vf_dsv41_sparse_simd_wide_pv_" : "vf_dsv41_sparse_simd_pv";
        require_true(name.find(expected_pv) != std::string::npos, label + " unexpected PV kernel " + name);
        require_true(compare_exact_bf16(out, stock, label).equal, label + " vs single-row attention");
        require_true(mx::all(mx::isfinite(out)).item<bool>(), label + " read poisoned storage");
    }
    std::printf("  [Sparse split] ragged tails and poisoned KV passed at 0 ULP\n");
}

void test_woa8_prefill_fusion(const Model& model) {
    constexpr const char* control = "VESPERFORGE_DSV41_WOA_INPUT_FUSED";
    struct RestoreFusionControl {
        const char* name;
        std::optional<std::string> original;
        ~RestoreFusionControl() {
            if (original) setenv(name, original->c_str(), 1);
            else unsetenv(name);
        }
    };
    const char* original = std::getenv(control);
    const RestoreFusionControl restore{control, original ? std::optional<std::string>{original} : std::nullopt};
    const auto& cfg = model.config;

    auto run = [&](const std::vector<int>& lengths, const std::vector<int>& starts, bool fused) {
        const int status = fused ? unsetenv(control) : setenv(control, "0", 1);
        require_true(status == 0, "could not select wo_a input fusion");
        std::vector<Session> storage;
        storage.reserve(lengths.size());
        std::vector<Session*> sessions;
        std::vector<PrefillSegment> prefixes;
        std::vector<PrefillSegment> suffixes;
        for (size_t lane = 0; lane < lengths.size(); ++lane) {
            storage.emplace_back(cfg);
            sessions.push_back(&storage.back());
            std::vector<int32_t> tokens(starts[lane] + lengths[lane]);
            for (size_t i = 0; i < tokens.size(); ++i) {
                tokens[i] = static_cast<int32_t>((i * 17 + lane * 29 + 3) % cfg.vocab_size);
            }
            const auto split = tokens.begin() + starts[lane];
            prefixes.push_back({.tokens = {tokens.begin(), split}, .is_image = {}, .emit_logits = false});
            suffixes.push_back({.tokens = {split, tokens.end()}, .is_image = {}, .full_logits = true});
        }
        std::vector<Array> logits;
        if (starts.front() != 0) {
            forward_prefill_cohort(model, sessions, prefixes, nullptr, vf::precision::exact, false, logits);
        }
        for (size_t lane = 0; lane < sessions.size(); ++lane) {
            require_true(sessions[lane]->cursor == starts[lane], "wrong wo_a prefill start position");
        }
        forward_prefill_cohort(model, sessions, suffixes, nullptr, vf::precision::exact, false, logits);
        mx::eval(logits);
        return logits;
    };

    for (int rows : {31, 32, 33, 65}) {
        const auto check = [&](const std::vector<int>& lengths, const std::vector<int>& starts) {
            const auto stock = run(lengths, starts, false);
            const auto fused = run(lengths, starts, true);
            const auto label = "wo_a prefill fusion N=" + std::to_string(rows)
                + (lengths.size() == 1 ? " single" : " ragged starts=5,13");
            for (size_t lane = 0; lane < lengths.size(); ++lane) {
                require_true(fused[lane].shape() == mx::Shape{lengths[lane], cfg.vocab_size} &&
                             compare_exact_f32(stock[lane], fused[lane], label).equal, label);
            }
            std::printf("%s: 0 ULP\n", label.c_str());
        };
        check({rows}, {0});
        check({rows / 3, rows - rows / 3}, {5, 13});
    }
}

void test_woa8_model_lifecycle() {
    auto cfg = Config::mini_4();
    // Keep the small trunk while meeting the grouped GEMV input and output tile sizes.
    cfg.num_heads = 32;
    cfg.o_lora_rank = 1024;
    const int cols = (cfg.num_heads / cfg.o_groups) * cfg.head_dim;
    const auto make_probe = [&](int width) {
        auto pattern = mx::arange(cfg.o_groups * width * cols);
        auto phases = mx::multiply(mx::astype(pattern, mx::float32), Array(0.113f));
        auto probe = mx::astype(mx::reshape(mx::sin(phases), {width, cfg.o_groups, cols}), mx::bfloat16);
        return quant::act_quant_bf16_gpu(probe, cfg.swa_main_group_size);
    };

    // Build a stock BF16 reference model whose wo_a weights are E4M3*E8M0-exact.
    Model ref_model = build_mini_model(cfg, 3501u);
    std::vector<Array> packed_by_layer;
    std::vector<Array> scales_by_layer;
    packed_by_layer.reserve(static_cast<size_t>(cfg.num_layers));
    scales_by_layer.reserve(static_cast<size_t>(cfg.num_layers));
    for (int l = 0; l < cfg.num_layers; ++l) {
        const auto key = ref_model.layer_key(l) + ".attn.wo_a.weight";
        auto q = mx::quantize(ref_model.weights.get(key), 32, 8, "mxfp8");
        auto packed = mx::contiguous(q[0]);
        auto scales = mx::contiguous(q[1]);
        auto exact_bf16 = mx::contiguous(
            mx::dequantize(packed, scales, std::nullopt, 32, 8, "mxfp8", std::nullopt, mx::bfloat16));
        mx::eval(packed, scales, exact_bf16);
        ref_model.weights.tensors.insert_or_assign(key, exact_bf16);
        packed_by_layer.push_back(std::move(packed));
        scales_by_layer.push_back(std::move(scales));
    }

    auto run_eval = [&](const Model& model, int width,
                        vf::precision::Plan decode_plan = vf::precision::exact) {
        std::vector<Session> storage;
        storage.reserve(static_cast<size_t>(width));
        std::vector<Session*> sessions;
        std::vector<PrefillSegment> segments;
        for (int i = 0; i < width; ++i) {
            storage.emplace_back(cfg);
            sessions.push_back(&storage.back());
            std::vector<int32_t> tokens(12 + i);
            for (size_t j = 0; j < tokens.size(); ++j) {
                tokens[j] = static_cast<int32_t>((j * 17 + i * 29 + 3) % cfg.vocab_size);
            }
            segments.push_back({.tokens = std::move(tokens), .is_image = {}, .emit_logits = true});
        }
        std::vector<Array> prefill_logits;
        forward_prefill_cohort(model, sessions, segments, nullptr, vf::precision::exact, false, prefill_logits);
        std::vector<int32_t> next_tokens;
        for (int i = 0; i < width; ++i) {
            next_tokens.push_back((i * 13 + 7) % cfg.vocab_size);
        }
        Array decode_logits(0.0f);
        forward_decode_batch(model, sessions, next_tokens, nullptr, nullptr, decode_plan, decode_logits);
        mx::eval(prefill_logits[0], decode_logits);
        return std::pair<Array, Array>{prefill_logits[0], decode_logits};
    };

    const auto [ref_pre1, ref_dec1] = run_eval(ref_model, 1);
    const auto [ref_pre2, ref_dec2] = run_eval(ref_model, 2);

    auto adopt_layers = [&](Model& model, const std::vector<int>& layers) {
        for (int l : layers) {
            const auto prefix = model.layer_key(l) + ".attn.wo_a";
            const auto& source = model.weights.get(prefix + ".weight");
            const auto policy = woa8_probe_policy(
                packed_by_layer[static_cast<size_t>(l)],
                scales_by_layer[static_cast<size_t>(l)],
                source, cfg.o_groups, cfg.o_lora_rank, cols, make_probe);
            require_true(policy.has_value(), "woa8_probe_policy must accept bit-exact mini_4 layer");
            model.weights.tensors.insert_or_assign(prefix + ".weight", packed_by_layer[static_cast<size_t>(l)]);
            model.weights.tensors.insert_or_assign(prefix + ".scales", scales_by_layer[static_cast<size_t>(l)]);
            model.weights.overrides.insert_or_assign(prefix, vf::Quant{32, 8});
            model.weights.modes.insert_or_assign(prefix, vf::QuantMode::mxfp8);
            model.set_woa8_policy(l, *policy);
        }
    };

    // 1. Partial adoption followed by early destruction (simulates mid-load failure).
    {
        Model partial = make_mini_model_variant(ref_model);
        for (int l = 0; l < cfg.num_layers; ++l) {
            require_true(!partial.woa8_policy(l).has_value(), "stock model variant must have no woa8 policy");
        }
        adopt_layers(partial, {0, 2});
        require_true(partial.woa8_policy(0).has_value() && !partial.woa8_policy(1).has_value() &&
                     partial.woa8_policy(2).has_value() && !partial.woa8_policy(3).has_value(),
                     "partial adoption policy slots mismatch");
        const auto [pre1, dec1] = run_eval(partial, 1);
        require_true(compare_exact_f32(ref_pre1, pre1, "woa8_partial_pre1").equal,
                     "partial WOA8 prefill W=1 diverged");
        require_true(compare_exact_f32(ref_dec1, dec1, "woa8_partial_dec1").equal,
                     "partial WOA8 decode W=1 diverged");
    }

    // 2. Repeated full load/unload cycles with zero global state or manual unregistration.
    for (int cycle = 0; cycle < 3; ++cycle) {
        Model loaded = make_mini_model_variant(ref_model);
        for (int l = 0; l < cfg.num_layers; ++l) {
            require_true(!loaded.woa8_policy(l).has_value(), "reloaded model must start with empty woa8 policies");
        }
        adopt_layers(loaded, {0, 1, 2, 3});
        const auto [pre1, dec1] = run_eval(loaded, 1);
        const auto [pre2, dec2] = run_eval(loaded, 2);
        require_true(compare_exact_f32(ref_pre1, pre1, "woa8_cycle_pre1").equal,
                     "reloaded WOA8 prefill W=1 diverged");
        require_true(compare_exact_f32(ref_dec1, dec1, "woa8_cycle_dec1").equal,
                     "reloaded WOA8 decode W=1 diverged");
        require_true(compare_exact_f32(ref_pre2, pre2, "woa8_cycle_pre2").equal,
                     "reloaded WOA8 prefill W=2 diverged");
        require_true(compare_exact_f32(ref_dec2, dec2, "woa8_cycle_dec2").equal,
                     "reloaded WOA8 decode W=2 diverged");
        if (cycle == 0) {
            test_woa8_prefill_fusion(loaded);
            for (int width : {1, 2, 3, 4}) {
                const auto expected = run_eval(ref_model, width).second;
                const auto before = bf16_gemv::woa8_calls;
                const auto actual = run_eval(loaded, width, vf::precision::c_tf32_prefill).second;
                require_true(compare_exact_f32(expected, actual, "woa8_auto_decode").equal,
                             "a non-exact plan changed row-exact WOA8 decode");
                require_true(bf16_gemv::woa8_calls == before + static_cast<uint64_t>(cfg.num_layers),
                             "a non-exact plan bypassed the WOA8 decode kernel");
            }
        }
    }

    std::printf("[WOA8 lifecycle] partial load, repeated reload and candidate-plan W=1..4 decode 0-ULP\n");
}

void test_copy_history_unanchored() {
    using vf::flash_mtp::CopyHistory;

    CopyDraftWindow width;
    for (const auto& [proposed, accepted, next] : std::array{
             std::array{4, 4, 8}, std::array{4, 4, 8}, std::array{8, 8, 15},
             std::array{15, 15, 15}, std::array{15, 3, 4}, std::array{4, 4, 8},
             std::array{0, 0, 4}, std::array{3, 3, 4}, std::array{4, 4, 8},
             std::array{8, 8, 15}, std::array{15, 14, 14}, std::array{14, 4, 4},
             std::array{4, 4, 8}, std::array{8, 6, 6}, std::array{6, 0, 4},
         }) {
        width.settle(proposed, accepted);
        require_true(width.drafts() == next, "adaptive copy window chose the wrong width");
    }
    // Anchored copy extension accepting 15 drafts widens immediately from 4 to 15.
    width.settle(0, 0);
    require_true(width.drafts() == 4, "reset copy window must start at 4");
    width.settle(15, 15);
    require_true(width.drafts() == 15, "accepted 15-draft anchored copy extension must widen directly to 15");
    width.settle(15, 7);
    require_true(width.drafts() == 7, "a partial hit of at least four drafts must keep the accepted width");
    width.settle(7, 3);
    require_true(width.drafts() == 4, "a partial hit below four drafts must reset copy window to 4");
    width.settle(4, 4);
    width.settle(8, 6, false, false);
    require_true(width.drafts() == 4, "the stock control must reset copy window to 4 after a partial hit");
    std::puts("[copy window] 4, 8 and 15 drafts, partial-hit width and miss backoff");

    // A confirmed twelve-token unanchored match drafts at least eight tokens.
    for (const auto& [prefix, draft_limit, cap, fixed, want] : std::array{
             std::tuple{size_t{12}, 4, 15, false, 8}, std::tuple{size_t{12}, 4, 6, false, 6},
             std::tuple{size_t{12}, 15, 15, false, 15}, std::tuple{size_t{12}, 4, 15, true, 4},
             std::tuple{size_t{0}, 4, 15, false, 4}, std::tuple{size_t{6}, 4, 15, false, 4},
         }) {
        require_true(CopyDraftWindow::unanchored_limit(prefix, draft_limit, cap, fixed) == want,
                     "unanchored copy limit mismatch (a fixed limit or the stock control keeps it)");
    }

    const auto never_stop = [](uint32_t) { return false; };

    // 1. Unanchored n=4 and n=6 matching, newest-match priority, limit and stop truncation.
    for (int n : {4, 6}) {
        CopyHistory h(n);
        require_true(h.match_ngram() == n, "CopyHistory match_ngram mismatch");
        std::vector<uint32_t> prefix;
        for (int i = 0; i < n; ++i) {
            prefix.push_back(static_cast<uint32_t>(100 + i));
        }
        std::vector<uint32_t> seq;
        seq.insert(seq.end(), prefix.begin(), prefix.end());
        seq.insert(seq.end(), {201u, 202u, 203u, 204u});
        // Second occurrence of the same n-gram with newer successors.
        seq.insert(seq.end(), prefix.begin(), prefix.end());
        seq.insert(seq.end(), {301u, 302u, 999u, 304u});
        // Trailing n-1 prefix tokens waiting for tok0 = prefix.back().
        seq.insert(seq.end(), prefix.begin(), prefix.end() - 1);
        h.append(seq);

        std::array<uint32_t, 4> out{};
        const int got = h.propose_unanchored(prefix.back(), 4, out, never_stop);
        require_true(got == 4 && out[0] == 301u && out[1] == 302u && out[2] == 999u && out[3] == 304u,
                     "unanchored CopyHistory must return newest match successors");

        const int capped = h.propose_unanchored(prefix.back(), 2, out, never_stop);
        require_true(capped == 2 && out[0] == 301u && out[1] == 302u,
                     "unanchored CopyHistory must honor limit");

        const int stopped = h.propose_unanchored(prefix.back(), 4, out,
                                                 [](uint32_t tok) { return tok == 999u; });
        require_true(stopped == 2 && out[0] == 301u && out[1] == 302u,
                     "unanchored CopyHistory must truncate before stop token");

        // Non-matching tok0 must return 0.
        require_true(h.propose_unanchored(77777u, 4, out, never_stop) == 0,
                     "unanchored CopyHistory must return 0 on miss");

        // Reset clears length and index.
        h.reset();
        require_true(h.length() == 0, "CopyHistory reset must clear length");
        require_true(h.propose_unanchored(prefix.back(), 4, out, never_stop) == 0,
                     "CopyHistory reset must clear index");

        // Rebuild restores exact unanchored matches.
        h.rebuild(seq);
        const int rebuilt = h.propose_unanchored(prefix.back(), 4, out, never_stop);
        require_true(rebuilt == 4 && out[0] == 301u && out[3] == 304u,
                     "CopyHistory rebuild must restore index");
    }

    // 2. Ring wrap-around evicts old matches while keeping recent matches.
    {
        CopyHistory h(4);
        const std::vector<uint32_t> old_pat{11u, 12u, 13u, 14u, 501u, 502u};
        h.append(old_pat);
        std::vector<uint32_t> filler(static_cast<size_t>(CopyHistory::window));
        for (size_t i = 0; i < filler.size(); ++i) {
            filler[i] = static_cast<uint32_t>(1000u + (i % 97u));
        }
        h.append(filler);
        const std::vector<uint32_t> query_prefix{11u, 12u, 13u};
        h.append(query_prefix);
        std::array<uint32_t, 2> out{};
        require_true(h.propose_unanchored(14u, 2, out, never_stop) == 0,
                     "evicted n-gram outside the ring must not match");
    }

    // 3. Anchored n=6 propose semantics remain intact.
    {
        CopyHistory h;
        const std::vector<uint32_t> seq{1u, 2u, 3u, 4u, 5u, 6u, 70u, 71u, 72u, 1u, 2u, 3u, 4u, 5u};
        h.append(seq);
        std::array<uint32_t, 4> out{};
        require_true(h.propose(6u, 99u, 2, out, never_stop) == 0,
                     "anchored propose must reject mismatched draft1");
        const int got = h.propose(6u, 70u, 2, out, never_stop);
        require_true(got == 2 && out[0] == 71u && out[1] == 72u,
                     "anchored propose must return successors after draft1");
    }

    {
        CopyHistory h(3);
        const std::vector<uint32_t> history{1, 2, 3, 4, 5, 6, 70, 71, 91, 92, 93, 4, 5};
        h.append(history);
        std::array<uint32_t, 2> out{};
        require_true(h.propose_unanchored(6, 2, out, never_stop) == 2,
                     "three-token suffix must match the earlier occurrence");
        require_true(h.propose_unanchored(6, 2, out, never_stop, 6) == 0,
                     "six-token prefix must reject the shorter false match");

        const std::array<uint32_t, 5> prefix{1, 2, 3, 4, 5};
        h.append(prefix);
        require_true(h.propose_unanchored(6, 2, out, never_stop, 6) == 2 &&
                     out == std::array<uint32_t, 2>{70, 71},
                     "six-token prefix must return the exact match successors");

        // Evict the first three tokens while preserving the indexed match and its successors.
        const std::vector<uint32_t> filler(static_cast<size_t>(CopyHistory::window) - history.size() + 3 - 10,
                                           1000);
        h.append(filler);
        h.append(prefix);
        require_true(h.propose_unanchored(6, 2, out, never_stop) == 2,
                     "wrapped history must retain the short suffix");
        require_true(h.propose_unanchored(6, 2, out, never_stop, 6) == 0,
                     "wrapped history must reject a prefix that spans evicted tokens");
    }

    // 4. Anchored propose with min_prefix extends up to MAX_SINGLE_VERIFY_ROWS - 1 (15 drafts)
    //    and truncates cleanly before a stop token.
    {
        CopyHistory h(3);
        const std::array<uint32_t, 5> long_pfx{11, 12, 13, 14, 15};
        const std::array<uint32_t, 2> anchor{80, 81};
        std::vector<uint32_t> tail(16);
        for (size_t i = 0; i < tail.size(); ++i) tail[i] = static_cast<uint32_t>(300 + i);
        h.append(long_pfx);
        h.append(std::array<uint32_t, 1>{16});
        h.append(anchor);
        h.append(tail);
        // Short false prefix matching only last 3 tokens (14, 15, 16) + anchor.
        h.append(std::array<uint32_t, 2>{99, 98});
        h.append(std::array<uint32_t, 2>{14, 15});
        std::array<uint32_t, MAX_SINGLE_VERIFY_ROWS - 1> ext_out{};
        require_true(h.propose(16u, anchor, 13, ext_out, never_stop, 4) == 0,
                     "anchored propose with min_prefix=4 must reject 3-token prefix mismatch");
        // Full matching prefix allows full 13-token extension (2 anchor + 13 copy = 15 drafts / 16 rows).
        h.append(long_pfx);
        const int got = h.propose(16u, anchor, 13, ext_out, never_stop, 4);
        require_true(got == 13 && ext_out[0] == 300u && ext_out[12] == 312u,
                     "anchored propose must extend up to 15 total drafts (16 rows)");
        const int stopped = h.propose(16u, anchor, 13, ext_out,
                                      [](uint32_t tok) { return tok == 305u; }, 4);
        require_true(stopped == 5 && ext_out[4] == 304u,
                     "anchored propose must truncate before stop token");
    }

    std::puts("[CopyHistory] suffix confirmation, wrap, stop, reset and anchored parity PASS");
}

void test_copy_history_chain_and_splice() {
    using vf::flash_mtp::CopyHistory;
    const auto never_stop = [](uint32_t) { return false; };

    // 1. The slot chain recovers a match that a colliding n-gram displaced from its slot.
    //    (1, 2, 3) and (7, 8, 559040) share one index slot.
    {
        CopyHistory h(3);
        h.append(std::array<uint32_t, 5>{1, 2, 3, 71, 72});
        h.append(std::array<uint32_t, 4>{7, 8, 559040, 900});
        h.append(std::array<uint32_t, 2>{1, 2});
        std::array<uint32_t, 2> out{};
        require_true(h.propose_unanchored(3, 2, out, never_stop) == 2 && out == std::array<uint32_t, 2>{71, 72},
                     "chain must find a match behind a colliding slot entry");
        h.append(std::array<uint32_t, 2>{3, 7});
        h.append(std::array<uint32_t, 1>{8});
        require_true(h.propose_unanchored(559040, 1, out, never_stop) == 1 && out[0] == 900,
                     "the colliding n-gram must keep its own match");
    }

    // 2. A twelve-token prefix check skips newer short matches up to the chain depth.
    for (const int decoys : {CopyHistory::chain_depth - 1, CopyHistory::chain_depth}) {
        CopyHistory h(3);
        std::vector<uint32_t> prefix(12);
        std::iota(prefix.begin(), prefix.end(), 100u);
        h.append(prefix);
        h.append(std::array<uint32_t, 3>{70, 71, 72});
        for (int i = 0; i < decoys; ++i) {
            h.append(std::array<uint32_t, 6>{500, 109, 110, 111, 900, 901});
        }
        h.append(std::span{prefix}.first(11));
        std::array<uint32_t, 3> out{};
        const int got = h.propose_unanchored(111, 3, out, never_stop, 12);
        if (decoys < CopyHistory::chain_depth) {
            require_true(got == 3 && out == std::array<uint32_t, 3>{70, 71, 72},
                         "chain must reach the confirmed match behind newer short matches");
            require_true(h.propose_unanchored(111, 3, out, never_stop, 12, 1) == 0,
                         "a one-entry lookup must not reach the confirmed match");
        } else {
            require_true(got == 0, "chain must stop after its depth");
        }
        require_true(h.propose_unanchored(111, 2, out, never_stop) == 2 && out[0] == 900,
                     "an unconfirmed lookup must keep the newest match");
    }

    // 3. Anchored copy takes an older match whose continuation equals the anchor.
    {
        CopyHistory h(3);
        h.append(std::array<uint32_t, 8>{1, 2, 3, 40, 41, 42, 43, 44});
        h.append(std::array<uint32_t, 5>{1, 2, 3, 50, 51});
        h.append(std::array<uint32_t, 2>{1, 2});
        std::array<uint32_t, 3> out{};
        require_true(h.propose(3u, 40u, 3, out, never_stop) == 3 && out == std::array<uint32_t, 3>{41, 42, 43},
                     "anchored copy must use the older match that repeats the anchor");
        require_true(h.propose(3u, 50u, 3, out, never_stop) == 3 && out == std::array<uint32_t, 3>{51, 1, 2},
                     "anchored copy must keep the newest matching continuation");
        require_true(h.propose(3u, std::span<const uint32_t>{std::array<uint32_t, 1>{40}}, 3, out, never_stop, 0,
                               1) == 0,
                     "a one-entry anchored lookup must not reach the older match");

        // The stock DSpark extension keeps the one-entry lookup.
        std::array<uint32_t, MAX_SINGLE_VERIFY_ROWS - 1> drafts{40};
        const DsparkCopyExtConfig stock{15, 4, 5, false, 0};
        const auto got = splice_and_extend(h, 3u, drafts, 1, 1, stock, never_stop);
        require_true(got.kept == 1 && got.copied == 0 && drafts[1] == 0,
                     "the stock control must not extend from an older anchored match");
    }

    {
        CopyHistory history(3);
        std::array<uint32_t, MAX_SINGLE_VERIFY_ROWS> tokens{};
        std::iota(tokens.begin(), tokens.end(), 32u);
        history.append(tokens);
        std::array<uint32_t, MAX_SINGLE_VERIFY_ROWS - 1> drafts{33, 34, 35, 36, 99};
        const DsparkCopyExtConfig config{15, 4, 5, false, 15};
        const auto splice = splice_and_extend(history, tokens.front(), drafts, 5, 5, config, never_stop);
        require_true(splice.kept == 4 && splice.copied == 11 &&
                     std::equal(drafts.begin(), drafts.end(), tokens.begin() + 1),
                     "DSpark splice must fill the borrowed sixteen-row lane");
    }

    // 4. DSpark splice: backward and forward keys, partial neural prefixes and negative controls.
    struct SpliceCase {
        const char* name;
        std::vector<uint32_t> history;  // Ends with the committed inputs before tok0 = 50.
        std::vector<uint32_t> block;    // Neural drafts.
        int ext_max;
        int kept;
        std::vector<uint32_t> copied;
    };
    std::vector<uint32_t> tail(16);
    std::iota(tail.begin(), tail.end(), 300u);
    const auto with = [](std::initializer_list<std::span<const uint32_t>> parts) {
        std::vector<uint32_t> out;
        for (const auto part : parts) out.insert(out.end(), part.begin(), part.end());
        return out;
    };
    const std::array<uint32_t, 5> ctx{10, 11, 12, 13, 14};
    const std::array<uint32_t, 1> tok0{50};
    const std::array<uint32_t, 2> other{900, 901};
    const auto tail_after = [&](size_t from, size_t n) {
        return std::vector<uint32_t>(tail.begin() + static_cast<ptrdiff_t>(from),
                                     tail.begin() + static_cast<ptrdiff_t>(from + n));
    };
    const std::vector<SpliceCase> cases{
        // Backward key, the block diverges after two drafts, five confirmed inputs: span 8.
        {"backward_partial", with({ctx, tok0, tail, other, ctx}), {300, 301, 77, 78, 79}, 15, 2, tail_after(2, 13)},
        // Backward key, whole block repeated: classic anchored extension.
        {"backward_full", with({ctx, tok0, tail, other, ctx}), {300, 301, 302}, 15, 3, tail_after(3, 12)},
        // Forward key only, four drafts repeated, the fifth replaced by history.
        {"forward_four", with({other, tok0, tail, ctx}), {300, 301, 302, 303, 99}, 15, 4, tail_after(4, 11)},
        // Forward key only, whole five-draft block repeated: span 6.
        {"forward_full", with({other, tok0, tail, ctx}), {300, 301, 302, 303, 304}, 15, 5, tail_after(5, 10)},
        // Forward key only, three drafts repeated: span 4 is too short.
        {"forward_short", with({other, tok0, tail, ctx}), {300, 301, 302, 99, 98}, 15, 5, {}},
        // Backward key with two confirmed inputs and two drafts: span 5 is too short.
        {"backward_short", with({std::array<uint32_t, 3>{1, 13, 14}, tok0, tail, other, ctx}),
         {300, 301, 77, 78, 79}, 15, 5, {}},
        // The copy ceiling bounds the spliced block.
        {"ceiling", with({ctx, tok0, tail, other, ctx}), {300, 301, 77, 78, 79}, 6, 2, tail_after(2, 4)},
        // Stock control extends only a whole repeated block.
        {"stock_partial", with({ctx, tok0, tail, other, ctx}), {300, 301, 77, 78, 79}, 0, 5, {}},
    };
    for (const auto& c : cases) {
        CopyHistory h(3);
        h.append(c.history);
        std::array<uint32_t, MAX_SINGLE_VERIFY_ROWS - 1> drafts{};
        std::copy(c.block.begin(), c.block.end(), drafts.begin());
        const DsparkCopyExtConfig cfg{
            .single_draft_cap = MAX_SINGLE_VERIFY_ROWS - 1,
            .draft_limit = 4,
            .dspark_limit = 5,
            .fixed_copy_k = false,
            .ext_max = c.ext_max,
        };
        const int count = static_cast<int>(c.block.size());
        const auto got = splice_and_extend(h, tok0[0], drafts, count, c.block.size(), cfg, never_stop);
        require_true(got.kept == c.kept && got.copied == static_cast<int>(c.copied.size()),
                     std::string("splice count mismatch: ") + c.name);
        for (int i = 0; i < got.kept; ++i) {
            require_true(drafts[static_cast<size_t>(i)] == c.block[static_cast<size_t>(i)],
                         std::string("splice must keep the neural prefix: ") + c.name);
        }
        for (size_t i = 0; i < c.copied.size(); ++i) {
            require_true(drafts[static_cast<size_t>(got.kept) + i] == c.copied[i],
                         std::string("splice copied the wrong history: ") + c.name);
        }
        if (c.copied.empty()) {
            require_true(std::equal(c.block.begin(), c.block.end(), drafts.begin()),
                         std::string("a rejected splice must leave the block intact: ") + c.name);
        }
    }

    // 5. A truncated neural block and a stop token in the history continuation.
    {
        CopyHistory h(3);
        h.append(with({ctx, tok0, tail, other, ctx}));
        std::array<uint32_t, MAX_SINGLE_VERIFY_ROWS - 1> drafts{300, 301, 77};
        const DsparkCopyExtConfig cfg{MAX_SINGLE_VERIFY_ROWS - 1, 4, 5, false, MAX_SINGLE_VERIFY_ROWS - 1};
        require_true(splice_and_extend(h, 50u, drafts, 3, 4, cfg, never_stop).copied == 0,
                     "a block cut by a stop token must not splice");
        const auto got = splice_and_extend(h, 50u, drafts, 3, 3, cfg, [](uint32_t t) { return t == 305; });
        require_true(got.kept == 2 && got.copied == 3 && drafts[4] == 304,
                     "splice must stop before a stop token");
        std::array<uint32_t, MAX_SINGLE_VERIFY_ROWS - 1> early{300, 301, 77};
        const auto none = splice_and_extend(h, 50u, early, 3, 3, cfg, [](uint32_t t) { return t == 302; });
        require_true(none.kept == 3 && none.copied == 0 && early[2] == 77,
                     "a splice that copies nothing must keep the neural block");
    }

    // 6. High-entropy history without repeats never proposes a copy or a splice.
    {
        CopyHistory h(3);
        uint64_t state = 0x243F6A8885A308D3ull;
        const auto next = [&] {
            state = state * 6364136223846793005ull + 1442695040888963407ull;
            return static_cast<uint32_t>(state >> 40);
        };
        std::vector<uint32_t> history(200'000);
        for (auto& t : history) t = next();
        h.append(history);
        const DsparkCopyExtConfig cfg{MAX_SINGLE_VERIFY_ROWS - 1, 4, 5, false, MAX_SINGLE_VERIFY_ROWS - 1};
        int triggered = 0;
        for (int i = 0; i < 4096; ++i) {
            std::array<uint32_t, MAX_SINGLE_VERIFY_ROWS - 1> drafts{};
            for (int j = 0; j < 5; ++j) drafts[static_cast<size_t>(j)] = next();
            const uint32_t t0 = next();
            std::array<uint32_t, 8> out{};
            triggered += h.propose_unanchored(t0, 8, out, never_stop) > 0;
            triggered += h.propose_unanchored(t0, 8, out, never_stop, 12) > 0;
            triggered += splice_and_extend(h, t0, drafts, 5, 5, cfg, never_stop).copied > 0;
            h.append(std::array<uint32_t, 1>{t0});
        }
        require_true(triggered == 0, "high-entropy history must not trigger copy or splice");
    }

    std::puts("[CopyHistory chain] collision recovery, chain depth, anchored fallback and DSpark splice PASS");
}

void test_copy_batch_budget_bounds() {
    for (const size_t width : {2, 3, 4}) {
        const auto exact = copy_batch_budget(width, false, vf::precision::exact);
        require_true(exact.rows == COPY_BATCH_ROWS && exact.lane_drafts == 4,
                     "exact copy budget must stay at sixteen rows");
        const auto candidate = copy_batch_budget(width, false, vf::precision::c_ds41_verify_nax);
        const auto narrow = copy_batch_budget(width, true, vf::precision::exact);
        require_true(candidate.rows == 6 && candidate.lane_drafts == (width == 2 ? 3 : 2) &&
                     candidate.rows == narrow.rows && candidate.lane_drafts == narrow.lane_drafts,
                     "candidate copy budget must keep the narrow policy");

        const std::array<int, 4> caps{15, 2, 0, 0};
        std::array<int, 4> grants{};
        const int remaining = COPY_BATCH_ROWS - static_cast<int>(width);
        distribute_copy_batch_drafts({caps.data(), width}, {grants.data(), width}, remaining, width - 1, 15);
        require_true(grants == std::array<int, 4>{remaining - 2, 2, 0, 0},
                     "copy drafts must borrow unused rows up to the shared budget");
    }
}

void test_priority_batch_draft_allocator() {
    // Env mode and stats switch parsing.
    require_true(resolve_batch_alloc_mode(nullptr) == BatchAllocMode::stock,
                 "unset batch alloc mode must default to stock");
    require_true(resolve_batch_alloc_mode("stock") == BatchAllocMode::stock,
                 "stock batch alloc mode must select stock");
    require_true(resolve_batch_alloc_mode("priority") == BatchAllocMode::priority,
                 "priority batch alloc mode must select priority");
    require_true(!batch_alloc_stats_enabled(nullptr) && !batch_alloc_stats_enabled("0"),
                 "batch alloc stats must default to disabled");
    require_true(batch_alloc_stats_enabled("1"),
                 "batch alloc stats must enable when set to 1");

    // 1. Long CopyHistory vs three moderate neural lanes in W=4 (extra_budget = 12, rows <= 16).
    {
        const std::array<int, 4> proposed{8, 3, 3, 3};
        const std::array<int, 4> neural{0, 3, 3, 3};
        const std::array<float, 3> mod_conf{0.80f, 0.60f, 0.40f};
        DsparkDraftBudget fresh{};
        std::array<int, 4> stock_grants{};
        distribute_copy_batch_drafts(proposed, stock_grants, 12, 0, 15);
        require_true(stock_grants == std::array<int, 4>{3, 3, 3, 3},
                     "stock round-robin chops long copy down to three rows");

        const std::array<BatchDraftLane, 4> lanes{{
            {8, 0, {}, &fresh},
            {3, 3, mod_conf, &fresh},
            {3, 3, mod_conf, &fresh},
            {3, 3, mod_conf, &fresh},
        }};
        std::array<int, 4> prio_grants{};
        distribute_priority_batch_drafts(lanes, prio_grants, 12, 0);
        const int prio_sum = std::accumulate(prio_grants.begin(), prio_grants.end(), 0);
        require_true(prio_grants[0] > 3 && prio_grants[0] <= 8,
                     "priority allocator must protect long copy over moderate neural tails");
        require_true(prio_sum == 12 && (4 + prio_sum) <= COPY_BATCH_ROWS,
                     "priority allocator must stay within the sixteen-row budget");

        BatchAllocStats stock_stats{};
        stock_stats.record(proposed, stock_grants, neural, COPY_BATCH_ROWS, true);
        require_true(stock_stats.steps == 1 && stock_stats.proposed_sum == 17 &&
                     stock_stats.kept_sum == 12 && stock_stats.copy_chopped_rows == 5 &&
                     stock_stats.splice_chopped_rows == 0 && stock_stats.neural_chopped_rows == 0 &&
                     stock_stats.unused_budget_rows == 0 &&
                     stock_stats.sum_rows_le_16_violations == 0,
                     "stock stats probe must record five chopped copy rows and zero violations");

        BatchAllocStats prio_stats{};
        prio_stats.record(proposed, prio_grants, neural, COPY_BATCH_ROWS, true);
        require_true(prio_stats.copy_chopped_rows < stock_stats.copy_chopped_rows &&
                     prio_stats.copy_chopped_rows + prio_stats.splice_chopped_rows +
                         prio_stats.neural_chopped_rows ==
                         prio_stats.proposed_sum - prio_stats.kept_sum &&
                     prio_stats.sum_rows_le_16_violations == 0,
                     "priority stats probe must reduce chopped copy rows with exact accounting");
    }

    // 2. Sparse lane (0..1 drafts) lends spare verify rows to high-confidence neural lanes (up to 5).
    {
        const std::array<float, 5> high_conf{0.96f, 0.94f, 0.92f, 0.90f, 0.88f};
        const std::array<float, 1> short_conf{0.90f};
        DsparkDraftBudget fresh{};
        const std::array<BatchDraftLane, 4> lanes{{
            {0, 0, {}, &fresh},
            {1, 1, short_conf, &fresh},
            {5, 5, high_conf, &fresh},
            {5, 5, high_conf, &fresh},
        }};
        std::array<int, 4> grants{};
        distribute_priority_batch_drafts(lanes, grants, 12, 0);
        require_true(grants == std::array<int, 4>{0, 1, 5, 5},
                     "sparse lanes must lend spare slots so high-confidence neural lanes reach five");
        const int total_rows = 4 + std::accumulate(grants.begin(), grants.end(), 0);
        require_true(total_rows <= COPY_BATCH_ROWS,
                     "borrowed neural drafts must never exceed sixteen total rows");

        const std::array<int, 4> proposed{0, 1, 5, 5};
        const std::array<int, 4> neural{0, 1, 5, 5};
        BatchAllocStats stats{};
        stats.record(proposed, grants, neural, COPY_BATCH_ROWS, true);
        require_true(stats.unused_budget_rows == 1 && stats.sum_rows_le_16_violations == 0,
                     "stats probe must record unused budget row when proposals sum below twelve");
    }

    // 3. Low-confidence neural tail (0.15) is trimmed or yields to high-confidence neural / CopySplice.
    {
        DsparkDraftBudget fresh{};
        const std::array<float, 3> trim_conf{0.60f, 0.50f, 0.15f};
        require_true(fresh.verify_drafts(trim_conf, 3) == 2,
                     "verify_drafts must trim a low-confidence neural tail");

        const std::array<float, 3> weak_tail{0.85f, 0.80f, 0.15f};
        const std::array<float, 5> strong_neural{0.95f, 0.92f, 0.90f, 0.88f, 0.85f};
        const std::array<float, 2> splice_conf{0.75f, 0.70f};
        const std::array<BatchDraftLane, 4> lanes{{
            {3, 3, weak_tail, &fresh},
            {5, 5, strong_neural, &fresh},
            {6, 2, splice_conf, &fresh},
            {3, 3, weak_tail, &fresh},
        }};
        std::array<int, 4> grants{};
        distribute_priority_batch_drafts(lanes, grants, 12, 0);
        require_true(grants[0] == 2 && grants[3] == 2,
                     "low-confidence neural tails must yield to higher-gain lanes");
        require_true(grants[1] >= 4 && grants[2] >= 4,
                     "high-confidence neural and CopySplice lanes must absorb yielded slots");
        require_true(4 + std::accumulate(grants.begin(), grants.end(), 0) == COPY_BATCH_ROWS,
                     "allocated verify rows must stay within sixteen");

        // Calibrated pass rate lowers an overconfident lane in favor of a calibrated peer.
        DsparkDraftBudget overconfident{};
        const std::array<float, 3> high_raw{0.95f, 0.95f, 0.95f};
        for (int step = 0; step < 6; ++step) {
            overconfident.observe(high_raw, 3, 0);
        }
        const std::array<BatchDraftLane, 2> cal_lanes{{
            {3, 3, high_raw, &overconfident},
            {3, 3, high_raw, &fresh},
        }};
        std::array<int, 2> cal_grants{};
        distribute_priority_batch_drafts(cal_lanes, cal_grants, 4, 0);
        require_true(cal_grants == std::array<int, 2>{1, 3},
                     "calibrated pass rate must shift extra slots away from an overconfident lane");
    }

    // 4. Anti-starvation and zero-overflow invariants across widths, cursors and edge inputs.
    {
        const std::array<float, 1> tiny_conf{0.05f};
        DsparkDraftBudget fresh{};
        const std::array<BatchDraftLane, 4> starve_lanes{{
            {12, 0, {}, &fresh},
            {1, 1, tiny_conf, &fresh},
            {1, 1, tiny_conf, &fresh},
            {1, 1, tiny_conf, &fresh},
        }};
        std::array<int, 4> starve_grants{};
        distribute_priority_batch_drafts(starve_lanes, starve_grants, 12, 0);
        require_true(starve_grants == std::array<int, 4>{9, 1, 1, 1},
                     "every lane with a legal proposal must keep at least one slot");

        const float nan_val = std::numeric_limits<float>::quiet_NaN();
        const std::array<std::vector<float>, 4> edge_confs{{
            {},
            {0.0f, 0.0f, 0.0f},
            {nan_val, 1.0f, 0.5f, 0.25f, 0.1f},
            {1.0f, 0.9f, 0.8f, 0.7f, 0.6f},
        }};
        uint32_t rng = 0x5A17C0DEu;
        auto next_u32 = [&]() {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            return rng;
        };
        BatchAllocStats fuzz_stats{};
        for (size_t width : {2u, 3u, 4u}) {
            const int extra = COPY_BATCH_ROWS - static_cast<int>(width);
            for (int trial = 0; trial < 200; ++trial) {
                std::array<int, 4> prop{};
                std::array<int, 4> neu{};
                std::array<BatchDraftLane, 4> lanes{};
                for (size_t i = 0; i < width; ++i) {
                    prop[i] = static_cast<int>(next_u32() % 16);
                    neu[i] = prop[i] > 0 ? static_cast<int>(next_u32() % static_cast<uint32_t>(std::min(prop[i], 5) + 1)) : 0;
                    const auto& c = edge_confs[next_u32() % edge_confs.size()];
                    lanes[i] = {prop[i], neu[i], c, (next_u32() & 1u) ? &fresh : nullptr};
                }
                std::array<int, 4> grants{};
                const size_t first = static_cast<size_t>(trial) % width;
                distribute_priority_batch_drafts({lanes.data(), width}, {grants.data(), width}, extra, first);
                int sum_grants = 0;
                for (size_t i = 0; i < width; ++i) {
                    require_true(grants[i] >= 0 && grants[i] <= prop[i],
                                 "priority grant must stay within [0, proposed]");
                    if (prop[i] > 0 && extra >= static_cast<int>(width)) {
                        require_true(grants[i] >= 1,
                                     "anti-starvation must grant at least one draft to each active lane");
                    }
                    sum_grants += grants[i];
                }
                require_true(static_cast<int>(width) + sum_grants <= COPY_BATCH_ROWS,
                             "sum(1 + kept_drafts) must never exceed sixteen");
                fuzz_stats.record({prop.data(), width}, {grants.data(), width},
                                  {neu.data(), width}, COPY_BATCH_ROWS, true);
            }
        }
        require_true(fuzz_stats.sum_rows_le_16_violations == 0,
                     "zero-overflow invariant must hold across all randomized trials");
    }

    // 5. Edge budgets (0 and < active_lanes), wide batches (W=5, W=32), mixed CopySplice
    //    dual chopping, and W=4 all-5-draft capping at sixteen total rows.
    {
        DsparkDraftBudget fresh{};
        const std::array<float, 5> high_conf{0.95f, 0.92f, 0.90f, 0.88f, 0.85f};
        const std::array<BatchDraftLane, 4> four_full{{
            {5, 5, high_conf, &fresh},
            {5, 5, high_conf, &fresh},
            {5, 5, high_conf, &fresh},
            {5, 5, high_conf, &fresh},
        }};

        // extra_budget == 0 must grant zero drafts.
        std::array<int, 4> zero_grants{9, 9, 9, 9};
        distribute_priority_batch_drafts(four_full, zero_grants, 0, 0);
        require_true(zero_grants == std::array<int, 4>{0, 0, 0, 0},
                     "zero extra budget must grant zero drafts");

        // extra_budget < active_lanes must honor rotating cursor in round one.
        std::array<int, 4> tight_grants{};
        distribute_priority_batch_drafts(four_full, tight_grants, 2, 2);
        require_true(tight_grants == std::array<int, 4>{0, 0, 1, 1},
                     "sub-width extra budget must grant one draft per lane in rotating order");

        // W=4 with 5 proposals per lane (20 drafts total) must cap verify rows at 16.
        std::array<int, 4> cap_grants{};
        distribute_priority_batch_drafts(four_full, cap_grants, COPY_BATCH_ROWS - 4, 0);
        const int cap_sum = std::accumulate(cap_grants.begin(), cap_grants.end(), 0);
        require_true(cap_sum == 12 && (4 + cap_sum) <= COPY_BATCH_ROWS,
                     "W=4 five-draft proposals must stay within sixteen verify rows");

        // Mixed CopySplice chopped below its neural prefix triggers both splice and neural chops.
        const std::array<int, 4> splice_prop{6, 5, 5, 5};
        const std::array<int, 4> splice_kept{1, 4, 4, 3};
        const std::array<int, 4> splice_neu{3, 5, 5, 5};
        BatchAllocStats splice_stats{};
        splice_stats.record(splice_prop, splice_kept, splice_neu, COPY_BATCH_ROWS, true);
        require_true(splice_stats.splice_chopped_rows == 3 &&
                     splice_stats.neural_chopped_rows == 6 &&
                     splice_stats.copy_chopped_rows == 0 &&
                     splice_stats.copy_chopped_rows + splice_stats.splice_chopped_rows +
                         splice_stats.neural_chopped_rows ==
                         splice_stats.proposed_sum - splice_stats.kept_sum &&
                     splice_stats.sum_rows_le_16_violations == 0,
                     "mixed CopySplice chop must split splice and neural counts with exact conservation");

        // Wide cohorts (W=5 and W=32) stay within MAX_COHORT_VERIFY_ROWS.
        for (size_t width : {5u, 32u}) {
            std::vector<BatchDraftLane> wide_lanes(width, BatchDraftLane{5, 5, high_conf, &fresh});
            std::vector<int> wide_grants(width, 0);
            std::vector<int> wide_prop(width, 5);
            std::vector<int> wide_neu(width, 5);
            const int extra = MAX_COHORT_VERIFY_ROWS - static_cast<int>(width);
            distribute_priority_batch_drafts(wide_lanes, wide_grants, extra, width - 1);
            const int granted = std::accumulate(wide_grants.begin(), wide_grants.end(), 0);
            require_true(static_cast<int>(width) + granted <= MAX_COHORT_VERIFY_ROWS,
                         "wide cohort allocation must stay within MAX_COHORT_VERIFY_ROWS");
            for (size_t i = 0; i < width; ++i) {
                require_true(wide_grants[i] >= 1 && wide_grants[i] <= 5,
                             "wide cohort must preserve anti-starvation and per-lane caps");
            }
            BatchAllocStats wide_stats{};
            wide_stats.record(wide_prop, wide_grants, wide_neu, MAX_COHORT_VERIFY_ROWS, false);
            require_true(wide_stats.sum_rows_le_16_violations == 0,
                         "wide cohort stats must record zero budget violations");
        }
    }
    std::puts("[DSpark batch allocator] priority marginal gain, trimming, borrowing and invariants PASS");
}

void test_dspark_copy_priority() {
    const std::array<uint32_t, 12> prefix{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const auto never_stop = [](uint32_t) { return false; };
    for (const size_t distance : {64'000, 200'000}) {
        flash_mtp::CopyHistory history(3);
        history.append(prefix);
        history.append(std::array<uint32_t, 4>{70, 71, 72, 73});
        std::vector<uint32_t> filler(distance, 900);
        for (size_t i = 0; i < filler.size(); i += 4) {
            filler[i] = 10;
            filler[i + 1] = 11;
            filler[i + 2] = 12;
        }
        history.append(filler);
        history.append(std::span{prefix}.subspan(0, 11));
        CopyDraftWindow width;
        std::array<uint32_t, 4> out{};
        const auto copy = [&](int dspark_limit) {
            const auto min_prefix = width.unanchored_prefix(dspark_limit);
            return min_prefix ? history.propose_unanchored(prefix.back(), 4, out, never_stop, *min_prefix) : 0;
        };
        require_true(copy(0) > 0 && out[0] == 900, "copy without DSpark must still use a short match");
        require_true(copy(4) == 0, "a long history with short matches must leave the step to DSpark");

        history.rebuild(prefix);
        history.append(std::array<uint32_t, 4>{70, 71, 72, 73});
        history.append(std::vector<uint32_t>(distance, 900));
        history.append(std::span{prefix}.first(11));
        const auto long_copy = [&] { return copy(4) == 4 && out[0] == 70; };
        for (int i = 0; i < 3; ++i) width.settle(4, 0, true);
        width.settle(4, 1, true);
        for (int i = 0; i < 4; ++i) {
            require_true(long_copy(), "four consecutive first-draft misses are required for cooldown");
            width.settle(4, 0, true);
        }
        for (int i = 0; i < 8; ++i) {
            require_true(copy(4) == 0, "long copy must defer to DSpark throughout cooldown");
            require_true(copy(0) == 4, "cooldown must not suppress copy without DSpark");
            width.settle(0, 0);
        }
        require_true(long_copy(), "long copy must resume after eight steps");

        const std::array<uint32_t, 2> anchor{70, 71};
        const std::array<uint32_t, 2> mismatch{70, 99};
        require_true(history.propose(prefix.back(), anchor, 2, out, never_stop) == 2 &&
                     out[0] == 72 && out[1] == 73, "copy must extend the full DSpark anchor");
        require_true(history.propose(prefix.back(), mismatch, 2, out, never_stop) == 0,
                     "copy must reject a mismatch anywhere in the DSpark anchor");
        require_true(history.propose(prefix.back(), anchor, 2, out, [](uint32_t t) { return t == 73; }) == 1,
                     "copy extension must stop before EOS");

        flash_mtp::CopyHistory six_gram;
        six_gram.append(prefix);
        six_gram.append(std::array<uint32_t, 4>{70, 71, 72, 73});
        six_gram.append(std::vector<uint32_t>(distance, 900));
        six_gram.append(std::span{prefix}.first(11));
        require_true(six_gram.propose_unanchored(prefix.back(), 4, out, never_stop) == 4 && out[3] == 73,
                     "the six-gram index must retain the distant match");
    }
    std::puts("[DSpark copy priority] 64K and 200K short misses, cooldown and anchored continuation PASS");
}

void test_sampled_copy_residual_distribution() {
    const std::array logits{0.0f, std::log(2.0f), std::log(4.0f), std::log(8.0f)};
    // Top-k drops weight 1. Top-p then keeps weights 4 and 8 (12/14 >= 0.8).
    sampling::Params sample{271828, 0, 1.0f, sampling::top_p_one * 4 / 5, 3, 0};
    constexpr uint32_t draft = 2;
    constexpr int draws = 24000;
    std::array<int, 4> counts{};
    for (int i = 0; i < draws; ++i) {
        sample.abs_pos = i;
        const uint32_t target = sampling::reference_sample(logits, sample, {}).value();
        ++counts[target];
    }
    const double expected_accepts = draws / 3.0;
    const double expected_rejects = draws - expected_accepts;
    const double accept_error = counts[draft] - expected_accepts;
    const double reject_error = counts[3] - expected_rejects;
    const double chi_square = accept_error * accept_error / expected_accepts
                            + reject_error * reject_error / expected_rejects;
    require_true(counts[0] == 0 && counts[1] == 0 && chi_square < 20.0,
                 "copy acceptance or residual draws broke the filtered target distribution");
    std::printf("[sampled copy law] %d accepts, %d residual draws, chi-square %.3f\n",
                counts[draft], counts[3], chi_square);
}

void test_sampled_verify_bf16_readout_parity() {
    // 1. Direct sampling::sample_readout parity between bfloat16 and float32 inputs.
    constexpr int vocab = 128;
    const std::array<sampling::Params, 3> configs{
        sampling::Params{314159, 17, 0.0f, sampling::top_p_one, 0u, 0},
        sampling::Params{314159, 17, 0.7f, sampling::top_p_one, 11u, 0},
        sampling::Params{314159, 17, 1.4f, sampling::top_p_one * 3 / 4, 7u, 0},
    };
    for (int rows : {1, 4}) {
        const auto bf16 = synth_array({rows, vocab}, mx::bfloat16, 9400u + static_cast<uint32_t>(rows), 2.0f);
        const auto fp32 = mx::astype(bf16, mx::float32);
        mx::eval({bf16, fp32});
        for (const auto& base : configs) {
            std::vector<sampling::Params> params(static_cast<size_t>(rows), base);
            for (int r = 0; r < rows; ++r) {
                params[static_cast<size_t>(r)].abs_pos += static_cast<uint64_t>(r);
            }
            auto out_bf16 = sampling::sample_readout(bf16, params, {});
            auto out_fp32 = sampling::sample_readout(fp32, params, {});
            mx::eval({out_bf16, out_fp32});
            mx::synchronize();
            require_true(out_bf16.dtype() == mx::uint32 && out_fp32.dtype() == mx::uint32 &&
                             out_bf16.shape() == out_fp32.shape() &&
                             out_bf16.nbytes() == out_fp32.nbytes() &&
                             std::memcmp(out_bf16.data<void>(), out_fp32.data<void>(), out_bf16.nbytes()) == 0,
                         "sample_readout bf16 vs fp32 bit mismatch for rows=" + std::to_string(rows));
        }
    }

    // 2. forward_verify_step with sample != nullptr: out_logits == nullptr keeps bf16 readout,
    //    out_logits != nullptr casts to fp32, and both produce identical results and state.
    const auto cfg = Config::mini_4();
    const auto base_model = build_mini_model(cfg, 9410u);
    auto bf16_model = make_mini_model_variant(base_model);
    const auto head_key = bf16_model.key("head.weight");
    bf16_model.weights.tensors.at(head_key) = mx::astype(bf16_model.weights.tensors.at(head_key), mx::bfloat16);
    mx::eval(bf16_model.weights.tensors.at(head_key));

    const std::vector<int32_t> prompt{5, 11, 23, 37, 41, 53};
    const auto make_eng = [&](const Session& s, const std::vector<int32_t>& toks) {
        const int width = cfg.engram_n_cols * cfg.engram_head_dim;
        EngramLayerInput payload;
        payload.embeddings_bf16 = synth_array({static_cast<int>(toks.size()), width}, mx::bfloat16,
                                              9420u + static_cast<uint32_t>(s.cursor), 0.25f);
        EngramBatchInput inputs;
        inputs.provider = [payload](int, int, std::span<const size_t>) {
            return std::optional<EngramLayerInput>{payload};
        };
        return inputs;
    };
    const SnapshotIdentity snap_id{0xCAFEBABE12345678ULL, config_digest(cfg), vf::precision::exact, kSnapshotVersion};
    const auto assert_sessions_bit_equal = [&](const Session& got, const Session& ref, const std::string& tag) {
        require_true(got.cursor == ref.cursor, tag + " cursor mismatch");
        require_true(!got.active_step.has_value(), tag + " leaked active_step");
        require_true(got.eng_hist == ref.eng_hist && got.eng_hist_image == ref.eng_hist_image,
                     tag + " eng_hist mismatch");
        require_true(export_anchor(got, snap_id) == export_anchor(ref, snap_id),
                     tag + " serialized anchor bytes diverged");
        require_true(export_blocks(got, snap_id) == export_blocks(ref, snap_id),
                     tag + " serialized block bytes diverged");
    };

    const sampling::Params sample{271828, 7, 0.8f, sampling::top_p_one * 3 / 4, 9u, 0};
    for (int rows : {1, 4}) {
        std::vector<int32_t> verify_toks(static_cast<size_t>(rows));
        for (int r = 0; r < rows; ++r) {
            verify_toks[static_cast<size_t>(r)] = (17 + r * 13) % cfg.vocab_size;
        }
        Session s_bf16(cfg), s_fp32(cfg);
        const auto init_eng = make_eng(s_bf16, prompt);
        std::vector<Array> unused;
        for (Session* s : {&s_bf16, &s_fp32}) {
            std::vector<Session*> lane{s};
            forward_prefill_cohort(bf16_model, lane, {{prompt, {}, true, false, false}}, &init_eng,
                                   vf::precision::exact, false, unused);
        }

        const auto ver_eng_bf16 = make_eng(s_bf16, verify_toks);
        const auto before_bf16 = verify_bf16_readout_calls;
        const auto res_bf16 = forward_verify_step(bf16_model, s_bf16, verify_toks, nullptr, &ver_eng_bf16,
                                                  vf::precision::exact, rows, {}, nullptr, true, &sample);
        require_true(verify_bf16_readout_calls == before_bf16 + 1,
                     "sampled verify with out_logits==nullptr did not keep bf16 readout for rows=" +
                         std::to_string(rows));

        Array out_logits(0.0f);
        const auto ver_eng_fp32 = make_eng(s_fp32, verify_toks);
        const auto before_fp32 = verify_bf16_readout_calls;
        const auto res_fp32 = forward_verify_step(bf16_model, s_fp32, verify_toks, nullptr, &ver_eng_fp32,
                                                  vf::precision::exact, rows, {}, &out_logits, true, &sample);
        require_true(verify_bf16_readout_calls == before_fp32,
                     "sampled verify with out_logits!=nullptr unexpectedly kept bf16 readout for rows=" +
                         std::to_string(rows));
        require_true(out_logits.dtype() == mx::float32,
                     "sampled verify with out_logits!=nullptr must return float32 logits");

        require_true(res_bf16.emitted == res_fp32.emitted &&
                         res_bf16.accepted_drafts == res_fp32.accepted_drafts &&
                         res_bf16.kept_inputs == res_fp32.kept_inputs &&
                         res_bf16.argmax == res_fp32.argmax,
                     "sampled verify bf16 vs fp32 result mismatch for rows=" + std::to_string(rows));
        assert_sessions_bit_equal(s_bf16, s_fp32, "sampled_verify_bf16_r" + std::to_string(rows));
    }
    std::puts("PASS [sampled verify bf16 readout] rows=1,4 sample_readout bf16==fp32 and out_logits null/non-null bit-exact");
}

void test_packed_verify_bf16_readout() {
    if (mx::default_device() != mx::Device::gpu || !mx::metal::is_nax_available()) return;
    auto cfg = Config::mini_4();
    cfg.hidden_size = 128;
    auto model = build_mini_model(cfg, 9430u);
    const auto head = model.key("head");
    auto& weight = model.weights.tensors.at(head + ".weight");
    weight = mx::astype(weight, mx::bfloat16);
    model.weights.prepare_packed_head(head);
    require_true(model.weights.packed_head.has_value(), "could not pack verifier head");

    const std::vector<int32_t> tokens{17, 30, 43, 56, 69};
    Session bf16(cfg), fp32(cfg);
    constexpr auto plan = vf::precision::c_ds41_verify_nax;
    const auto before = verify_bf16_readout_calls;
    const auto got = forward_verify_step(model, bf16, tokens, nullptr, nullptr, plan,
                                         static_cast<int>(tokens.size()), {}, nullptr, true);
    require_true(verify_bf16_readout_calls == before + 1, "packed verifier did not keep BF16");
    Array logits(0.0f);
    const auto ref = forward_verify_step(model, fp32, tokens, nullptr, nullptr, plan,
                                         static_cast<int>(tokens.size()), {}, &logits, true);
    require_true(verify_bf16_readout_calls == before + 1 && logits.dtype() == mx::float32,
                 "packed verifier must return FP32 logits when requested");
    require_true(got.emitted == ref.emitted && got.argmax == ref.argmax &&
                     got.accepted_drafts == ref.accepted_drafts && got.kept_inputs == ref.kept_inputs,
                 "packed BF16 verifier changed greedy results");
    std::puts("PASS [packed verifier] BF16 internal readout and FP32 returned logits");
}

void test_decode_engram_prefetch_order_and_zero_ulp() {
    const auto cfg = Config::mini_4();
    const auto model = build_mini_model(cfg, 7300u);
    const std::array<int32_t, 2> tokens{37, 48};
    const int width = cfg.engram_n_cols * cfg.engram_head_dim;
    enum class Route { decode_batch, verify_step, verify_cohort };
    for (auto route : {Route::decode_batch, Route::verify_step, Route::verify_cohort}) {
        const std::string tag = route == Route::decode_batch ? "decode batch Engram prefetch" :
            route == Route::verify_step ? "single-lane verify Engram prefetch" : "verify cohort Engram prefetch";
        const int first_rows = route == Route::decode_batch ? 1 : 2;
        const int second_rows = route == Route::verify_step ? 0 : 1;
        EngramLayerInput payload;
        payload.embeddings_bf16 = synth_array({first_rows + second_rows, width}, mx::bfloat16, 7312u, 0.25f);

        const auto run = [&](bool prefetch, bool profiling) {
            Session a(cfg), b(cfg);
            a.profiling = b.profiling = profiling;
            int prefetches = 0;
            int resolves = 0;
            EngramBatchInput inputs;
            if (prefetch) {
                inputs.prefetch_decode = [&] {
                    require_true(a.swa_rings[0].length() == 0 && b.swa_rings[0].length() == 0 && resolves == 0,
                                 tag + " callback must run before layer 0 writes");
                    ++prefetches;
                };
            }
            inputs.provider = [&](int layer, int table, std::span<const size_t> order) {
                require_true(layer == 1 && table == 0 && order.empty(),
                             tag + " must resolve layer 1 in caller order");
                require_true(a.swa_rings[0].length() == first_rows && b.swa_rings[0].length() == second_rows &&
                             prefetches == static_cast<int>(prefetch),
                             tag + " must resolve after layer 0 and after the optional callback");
                ++resolves;
                return std::optional<EngramLayerInput>{payload};
            };

            Array logits(0.0f);
            if (route == Route::verify_step) {
                const auto step = forward_verify_step(model, a, {tokens[0], tokens[1]}, nullptr, &inputs,
                                                      vf::precision::exact, 2, {}, &logits);
                require_true(step.kept_inputs > 0, tag + " must commit finite rows");
            } else if (route == Route::verify_cohort) {
                const std::array<VerifyCohortLane, 2> lanes{{
                    {&a, tokens, {}, 2, {}},
                    {&b, std::span{tokens}.last(1), {}, 1, {}},
                }};
                const auto steps = forward_verify_cohort(model, lanes, &inputs, vf::precision::exact, &logits);
                require_true(!steps[0].nonfinite && !steps[1].nonfinite && steps[0].count > 0 && steps[1].count > 0,
                             tag + " must commit finite rows");
            } else {
                std::vector<Session*> lanes{&a, &b};
                forward_decode_batch(model, lanes, {tokens[0], tokens[1]}, nullptr, &inputs,
                                     vf::precision::exact, logits);
            }
            require_true(resolves == 1 && prefetches == static_cast<int>(prefetch),
                         tag + " must resolve once and call prefetch once when set");
            mx::eval(logits);
            require_true(mx::all(mx::isfinite(logits)).item<bool>(), tag + " must produce finite logits");
            return logits;
        };

        const auto reference = run(false, false);
        for (bool profiling : {false, true}) {
            const auto actual = run(true, profiling);
            require_true(compare_exact_f32(reference, actual, tag).equal, tag + " must preserve logits at 0 ULP");
        }
    }
    std::puts("[engram prefetch] decode, single-lane verify and cohort verify match at 0 ULP");
}

void test_prefill_cone_width_transition_and_engram_async_eval() {
    auto cfg = Config::production_40();
    cfg.hidden_size = 64;
    cfg.vocab_size = 256;
    cfg.num_heads = 8;
    cfg.head_dim = 64;
    cfg.rope_head_dim = 32;
    cfg.q_lora_rank = 64;
    cfg.o_groups = 2;
    cfg.o_lora_rank = 32;
    cfg.moe_experts = 8;
    cfg.moe_topk = 2;
    cfg.moe_inter_dim = 64;
    cfg.index_n_heads = 4;
    cfg.index_head_dim = 64;
    cfg.index_topk = 16;
    cfg.candidate_topk_blocks = 32;
    cfg.max_position_embeddings = 8192;
    cfg.prefill_chunk_rows = 32;
    cfg.engram_n_cols = 4;
    cfg.engram_head_dim = 32;
    const auto model = build_mini_model(cfg, 7350u);

    // Part A: width transitions (1 -> 2 -> 3 with new lane first -> 4) flush the old cohort
    // and immediately reopen a fresh ConeCohort instead of running all 40 layers.
    {
        std::array<Session, 4> stock{Session(cfg), Session(cfg), Session(cfg), Session(cfg)};
        std::array<Session, 4> cone{Session(cfg), Session(cfg), Session(cfg), Session(cfg)};
        const auto run_step = [&](const std::vector<size_t>& order, int base, bool flush) {
            std::vector<Session*> stock_lanes, cone_lanes;
            std::vector<PrefillSegment> segments;
            for (size_t idx : order) {
                stock_lanes.push_back(&stock[idx]);
                cone_lanes.push_back(&cone[idx]);
                std::vector<int32_t> tokens(16);
                for (int t = 0; t < 16; ++t) {
                    tokens[static_cast<size_t>(t)] = (base + static_cast<int>(idx) * 31 + t * 5) % cfg.vocab_size;
                }
                segments.push_back({.tokens = std::move(tokens), .is_image = {},
                                    .flush_cone = flush, .emit_logits = flush});
            }
            std::vector<Array> expected, actual;
            forward_prefill_cohort(model, stock_lanes, segments, nullptr, vf::precision::exact, false, expected);
            forward_prefill_cohort(model, cone_lanes, segments, nullptr, vf::precision::exact, true, actual);
            if (flush) {
                for (size_t i = 0; i < order.size(); ++i) {
                    require_true(cone_cohort_id(cone[order[i]]) == 0,
                                 "final staircase chunk left deferred cone active");
                    require_true(compare_exact_f32(expected[i], actual[i],
                                                   "cone width staircase lane " + std::to_string(order[i])).equal,
                                 "cone width staircase diverged from stock at 0 ULP");
                }
            }
        };

        run_step({0}, 3, false);
        const uint64_t id1 = cone_cohort_id(cone[0]);
        require_true(id1 != 0, "width-1 step did not open a cone cohort");

        run_step({0, 1}, 23, false);
        const uint64_t id2 = cone_cohort_id(cone[0]);
        require_true(id2 != 0 && id2 != id1 && cone_cohort_id(cone[1]) == id2,
                     "width 1->2 transition did not reopen cone cohort");

        run_step({2, 0, 1}, 47, false);
        const uint64_t id3 = cone_cohort_id(cone[2]);
        require_true(id3 != 0 && id3 != id2 &&
                     cone_cohort_id(cone[0]) == id3 && cone_cohort_id(cone[1]) == id3,
                     "width 2->3 transition with fresh leading lane did not reopen cone cohort");

        run_step({0, 1, 2, 3}, 71, false);
        const uint64_t id4 = cone_cohort_id(cone[0]);
        for (const auto& s : cone) {
            require_true(id4 != 0 && id4 != id3 && cone_cohort_id(s) == id4,
                         "width 3->4 transition did not reopen cone cohort");
        }

        run_step({0, 1, 2, 3}, 97, false);
        for (const auto& s : cone) {
            require_true(cone_cohort_id(s) == id4, "steady width-4 step did not retain cohort");
        }

        run_step({0, 1, 2, 3}, 121, true);
        std::puts("[Cone] width staircase 1->2->3->4 reopens cone and matches stock at 0 ULP");
    }

    // Part B: prefill run_trunk must call vf::async_eval before invoking Engram provider
    // on both layer 1 (after l==0) and layer 14 (after l==13), with 0-ULP parity.
    {
        const int engram_dim = cfg.engram_n_cols * cfg.engram_head_dim;
        const std::vector<int32_t> tokens{5, 11, 17, 23, 29, 37, 41, 53};
        const int rows = static_cast<int>(tokens.size());
        EngramLayerInput payload0, payload1;
        payload0.embeddings_bf16 = synth_array({rows, engram_dim}, mx::bfloat16, 7360u, 0.25f);
        payload1.embeddings_bf16 = synth_array({rows, engram_dim}, mx::bfloat16, 7361u, 0.25f);
        mx::eval({*payload0.embeddings_bf16, *payload1.embeddings_bf16});

        EngramBatchInput eager_engram;
        eager_engram.by_layer.emplace(1, payload0);
        eager_engram.by_layer.emplace(14, payload1);

        for (bool use_cone : {false, true}) {
            Session eager_sess(cfg), async_sess(cfg);
            std::vector<Session*> eager_lanes{&eager_sess}, async_lanes{&async_sess};
            std::vector<int> seen_layers;
            EngramBatchInput provider_engram;
            provider_engram.provider = [&](int layer, int table, std::span<const size_t> order) {
                require_true(order.empty(), "single-lane prefill provider order must be empty");
                require_true(layer == 1 || layer == 14, "unexpected Engram layer in 40-layer prefill");
                require_true(table == (layer == 1 ? 0 : 1), "unexpected Engram table index");
                const auto& prev_ring = async_sess.swa_rings[static_cast<size_t>(layer - 1)].ring_array();
                require_true(prev_ring.status() != Array::Status::unscheduled,
                             "prefill did not async_eval prior layers before Engram provider at layer " +
                             std::to_string(layer));
                seen_layers.push_back(layer);
                return std::optional<EngramLayerInput>{layer == 1 ? payload0 : payload1};
            };

            const std::vector<PrefillSegment> first{
                {.tokens = tokens, .is_image = {}, .flush_cone = !use_cone, .emit_logits = !use_cone},
            };
            std::vector<Array> eager_logits, async_logits;
            forward_prefill_cohort(model, eager_lanes, first, &eager_engram, vf::precision::exact, use_cone, eager_logits);
            forward_prefill_cohort(model, async_lanes, first, &provider_engram, vf::precision::exact, use_cone, async_logits);
            require_true(seen_layers == std::vector<int>({1, 14}),
                         "prefill did not resolve both Engram layers 1 and 14");

            if (use_cone) {
                flush_cone_tail(model, eager_sess, vf::precision::exact);
                flush_cone_tail(model, async_sess, vf::precision::exact);
                Array eager_dec(0.0f), async_dec(0.0f);
                forward_decode_batch(model, eager_lanes, {61}, nullptr, nullptr, vf::precision::exact, eager_dec);
                forward_decode_batch(model, async_lanes, {61}, nullptr, nullptr, vf::precision::exact, async_dec);
                require_true(compare_exact_f32(eager_dec, async_dec, "prefill engram async_eval cone").equal,
                             "prefill Engram async_eval changed cone output");
            } else {
                require_true(compare_exact_f32(eager_logits[0], async_logits[0], "prefill engram async_eval").equal,
                             "prefill Engram async_eval changed full-trunk output");
            }
        }
        std::puts("[engram prefetch] prefill async_eval before layers 1 and 14 matches at 0 ULP");
    }
}

void test_single_stream_dspark_verify_zero_ulp() {
    auto cfg = Config::mini_4();
    cfg.num_heads = 16;
    cfg.head_dim = 128;
    cfg.rope_head_dim = 64;
    cfg.index_n_heads = 32;
    cfg.index_head_dim = 128;
    cfg.index_topk = 32;
    cfg.candidate_block_size = 8;
    cfg.candidate_topk_blocks = 32;
    cfg.engram_layers.clear();
    cfg.dspark_num_stages = 1;
    cfg.dspark_noise_token_id = cfg.vocab_size - 1;
    cfg.dspark_target_layer_ids = {2, 3};
    cfg.dspark_markov_rank = 16;
    cfg.dspark_n_routed_experts = cfg.moe_experts;
    cfg.dspark_num_experts_per_tok = cfg.moe_topk;
    cfg.dspark_ring_size = 32;
    auto model = build_mini_model(cfg, 7311u);

    // Reuse the SWA-only target layer as the draft stage.
    const auto source = model.layer_key(0) + ".";
    const auto stage = model.key("mtp.0");
    std::vector<std::pair<std::string, Array>> stage_weights;
    for (const auto& [key, tensor] : model.weights.tensors) {
        if (key.starts_with(source)) stage_weights.emplace_back(stage + "." + key.substr(source.size()), tensor);
    }
    for (auto& [key, tensor] : stage_weights) insert_tensor(model.weights, key, std::move(tensor));
    insert_tensor(model.weights, stage + ".main_proj.weight",
                  synth_array({cfg.hidden_size, 2 * cfg.hidden_size}, mx::bfloat16, 7312u, 0.08f));
    insert_tensor(model.weights, stage + ".main_norm.weight", mx::ones({cfg.hidden_size}, mx::bfloat16));
    insert_tensor(model.weights, stage + ".norm.weight", mx::ones({cfg.hidden_size}, mx::bfloat16));
    insert_tensor(model.weights, stage + ".markov_head.embed.weight",
                  synth_array({cfg.vocab_size, cfg.dspark_markov_rank}, mx::bfloat16, 7313u, 0.12f));
    insert_tensor(model.weights, stage + ".markov_head.head.weight",
                  synth_array({cfg.vocab_size, cfg.dspark_markov_rank}, mx::bfloat16, 7314u, 0.12f));
    insert_tensor(model.weights, stage + ".confidence_head.proj.weight",
                  synth_array({1, cfg.hidden_size + cfg.dspark_markov_rank}, mx::bfloat16, 7315u, 0.2f));

    // The first verify crosses the 256-key cohort threshold. Later steps cross
    // the DSpark ring wrap and verify with every row eligible for the NAX Indexer.
    std::vector<int32_t> prompt(254);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = (i * 7 + 3) % cfg.vocab_size;
    Session reference(cfg), candidate(cfg);
    reference.profiling = true;
    candidate.profiling = false;
    for (auto* session : {&reference, &candidate}) {
        std::vector<Session*> sessions{session};
        std::vector<Array> logits;
        forward_prefill_cohort(model, sessions, {{prompt, {}, true, false, true}}, nullptr,
                               vf::precision::exact, false, logits);
        require_true(session->dspark_warm(), "DSpark verify fixture needs a warm ring");
    }

    struct IndexerControl {
        const char* name;
        std::optional<std::string> saved;
        explicit IndexerControl(const char* env) : name(env) {
            if (const auto* value = std::getenv(name)) saved = value;
        }
        ~IndexerControl() {
            if (saved) setenv(name, saved->c_str(), 1);
            else unsetenv(name);
        }
        void select(bool enabled) const {
            require_true(setenv(name, enabled ? "1" : "0", 1) == 0, "could not select verify Indexer route");
        }
    } indexer("VESPERFORGE_DSV41_STOCK_INDEXER"), nax_indexer("VESPERFORGE_DSV41_INDEXER_NAX");

    const auto compare_proposals = [&](uint32_t anchor, const std::string& tag) {
        const auto got = forward_dspark_propose(model, candidate, anchor, 4, 0.0f, true, false, true);
        const auto want = forward_dspark_propose(model, reference, anchor, 4, 0.0f, true, false, true);
        require_true(got.draft_tokens == want.draft_tokens && got.draft_tokens.size() == 4,
                     tag + " next draft tokens differ");
        require_true(got.confidence_logits.size() == 4 && want.confidence_logits.size() == 4 &&
                         compare_exact_f32(Array(want.confidence_logits.data(), {4}, mx::float32),
                                           Array(got.confidence_logits.data(), {4}, mx::float32), tag).equal,
                     tag + " next draft confidence differs");
        return got.draft_tokens;
    };
    const SnapshotIdentity identity{7311u, config_digest(cfg), vf::precision::exact, kSnapshotVersion};
    const auto compare_state = [&](const std::string& tag) {
        require_true(candidate.cursor == reference.cursor && !candidate.active_step && !candidate.active_turn,
                     tag + " verify frontier differs");
        require_true(export_anchor(candidate, identity) == export_anchor(reference, identity) &&
                         export_blocks(candidate, identity) == export_blocks(reference, identity),
                     tag + " trunk state differs");
        const auto& got = candidate.dspark_rings[0];
        const auto& want = reference.dspark_rings[0];
        require_true(got.length() == candidate.cursor && got.length() == want.length() &&
                         got.valid_start() == want.valid_start() &&
                         compare_exact_f32(want.read_window_gpu(reference.cursor),
                                           got.read_window_gpu(candidate.cursor), tag).equal,
                     tag + " draft KV window differs");
    };
    uint32_t anchor = 17;
    auto drafts = compare_proposals(anchor, "initial DSpark proposal");
    const std::array<std::pair<int, bool>, 6> cases{{{2, true}, {1, true}, {3, true},
                                                    {4, true}, {5, true}, {5, false}}};
    for (const auto& [rows, nax] : cases) {
        nax_indexer.select(nax);
        const std::string tag = "DSpark W=1 R=" + std::to_string(rows) + (nax ? "" : " NAX Indexer disabled");
        std::vector<int32_t> tokens{static_cast<int32_t>(anchor)};
        tokens.insert(tokens.end(), drafts.begin(), drafts.begin() + (rows - 1));
        Array want_logits(0.0f), got_logits(0.0f);
        indexer.select(true);
        const auto want = forward_verify_step(model, reference, tokens, nullptr, nullptr,
                                               vf::precision::exact, 1, {}, &want_logits);
        indexer.select(false);
        const auto got = forward_verify_step(model, candidate, tokens, nullptr, nullptr,
                                              vf::precision::exact, 1, {}, &got_logits);
        require_true(got.kept_inputs == 1 && got.kept_inputs == want.kept_inputs &&
                         got.emitted == want.emitted && got.argmax == want.argmax &&
                         got.accepted_drafts == want.accepted_drafts,
                     tag + " verify result differs");
        anchor = got.emitted.front();
        drafts = compare_proposals(anchor, tag);
        require_true(compare_exact_f32(want_logits, got_logits, tag).equal, tag + " target logits differ");
        compare_state(tag);
        std::printf("[%s] logits, retained state and next proposal match at 0 ULP\n", tag.c_str());
    }

    nax_indexer.select(true);
    const auto mark = vf::transaction::savepoint(candidate, model, false);
    const std::vector<int32_t> tokens{static_cast<int32_t>(anchor), static_cast<int32_t>(drafts.front())};
    (void)forward_verify_step(model, candidate, tokens, nullptr, nullptr, vf::precision::exact);
    vf::transaction::rollback(candidate, mark);
    vf::transaction::commit(candidate, mark);
    compare_proposals(anchor, "DSpark transaction rollback");
    compare_state("DSpark transaction rollback");

    const auto tight = forward_dspark_propose(model, candidate, anchor, 4, 1.0f, true);
    require_true(tight.confidence_probs.size() == 4 && tight.confidence_probs.front() < 1.0f &&
                     tight.draft_tokens == std::vector<uint32_t>{drafts.front()},
                 "a valid first draft must survive even when its confidence is below the cutoff");
    require_true(forward_dspark_propose(model, candidate, anchor, 0, 1.0f, true).draft_tokens.empty(),
                 "a zero draft budget must not create a draft");
    Array plain_logits(0.0f), gated_logits(0.0f);
    std::vector<Session*> plain{&reference};
    forward_decode_batch(model, plain, {static_cast<int32_t>(anchor)}, nullptr, nullptr,
                         vf::precision::exact, plain_logits, false);
    const auto gated = forward_verify_step(model, candidate, tokens, nullptr, nullptr,
                                           vf::precision::exact, 1, {}, &gated_logits);
    const auto plain_readout = vf::verify_readout(plain_logits);
    mx::eval(plain_readout);
    require_true(gated.emitted == std::vector<uint32_t>{plain_readout.data<uint32_t>()[1]} &&
                     compare_exact_f32(plain_logits, mx::slice(gated_logits, {0, 0}, {1, cfg.vocab_size}),
                                       "low confidence DSpark versus plain decode").equal,
                 "verifying the retained first draft must match plain decode at 0 ULP");
    std::puts("[DSpark confidence floor] retained first draft matches plain decode at 0 ULP");
}

void test_speculative_verify_zero_ulp() {
    const auto cfg = Config::mini_4();
    Model model = build_mini_model(cfg, 7301u);

    // Quantize MoE experts (layers 0/2: 2-bit type23, layers 1/3: 3-bit type33),
    // MXFP8 projections and adopt WOA8 on all layers to exercise the production layout.
    const int o_cols = (cfg.num_heads / cfg.o_groups) * cfg.head_dim;
    const auto make_woa_probe = [&](int width) {
        auto pattern = mx::arange(cfg.o_groups * width * o_cols);
        auto phases = mx::multiply(mx::astype(pattern, mx::float32), Array(0.113f));
        auto probe = mx::astype(mx::reshape(mx::sin(phases), {width, cfg.o_groups, o_cols}), mx::bfloat16);
        return quant::act_quant_bf16_gpu(probe, cfg.swa_main_group_size);
    };
    auto quantize_affine = [&](const std::string& key, int gs, int bits) {
        auto w = model.weights.get(key + ".weight");
        auto q = mx::quantize(w, gs, bits, "affine");
        mx::eval(q[0], q[1], q[2]);
        model.weights.tensors.insert_or_assign(key + ".weight", std::move(q[0]));
        model.weights.tensors.insert_or_assign(key + ".scales", std::move(q[1]));
        model.weights.tensors.insert_or_assign(key + ".biases", std::move(q[2]));
        model.weights.overrides.insert_or_assign(key, vf::Quant{gs, bits});
        model.weights.modes.insert_or_assign(key, vf::QuantMode::affine);
    };
    auto quantize_mxfp8 = [&](const std::string& key) {
        auto w = model.weights.get(key + ".weight");
        auto q = mx::quantize(w, 32, 8, "mxfp8");
        mx::eval(q[0], q[1]);
        model.weights.tensors.insert_or_assign(key + ".weight", std::move(q[0]));
        model.weights.tensors.insert_or_assign(key + ".scales", std::move(q[1]));
        model.weights.overrides.insert_or_assign(key, vf::Quant{32, 8});
        model.weights.modes.insert_or_assign(key, vf::QuantMode::mxfp8);
    };

    for (int l = 0; l < cfg.num_layers; ++l) {
        const std::string lp = model.layer_key(l);
        const int w13_bits = (l % 2 == 0) ? 2 : 3;
        quantize_affine(lp + ".ffn.experts.w1", 64, w13_bits);
        quantize_affine(lp + ".ffn.experts.w3", 64, w13_bits);
        quantize_affine(lp + ".ffn.experts.w2", 64, 3);
        quantize_mxfp8(lp + ".attn.wq_a");
        quantize_mxfp8(lp + ".attn.wq_b");
        quantize_mxfp8(lp + ".attn.wo_b");
        quantize_mxfp8(lp + ".ffn.shared_experts.w1");
        quantize_mxfp8(lp + ".ffn.shared_experts.w3");
        quantize_mxfp8(lp + ".ffn.shared_experts.w2");

        const auto woa_prefix = lp + ".attn.wo_a";
        auto q = mx::quantize(model.weights.get(woa_prefix + ".weight"), 32, 8, "mxfp8");
        auto packed = mx::contiguous(q[0]);
        auto scales = mx::contiguous(q[1]);
        auto exact_bf16 = mx::contiguous(
            mx::dequantize(packed, scales, std::nullopt, 32, 8, "mxfp8", std::nullopt, mx::bfloat16));
        mx::eval(packed, scales, exact_bf16);
        const auto policy = woa8_probe_policy(packed, scales, exact_bf16, cfg.o_groups, cfg.o_lora_rank,
                                              o_cols, make_woa_probe);
        require_true(policy.has_value(), "woa8_probe_policy must accept quantized verify model");
        model.weights.tensors.insert_or_assign(woa_prefix + ".weight", std::move(packed));
        model.weights.tensors.insert_or_assign(woa_prefix + ".scales", std::move(scales));
        model.weights.overrides.insert_or_assign(woa_prefix, vf::Quant{32, 8});
        model.weights.modes.insert_or_assign(woa_prefix, vf::QuantMode::mxfp8);
        model.set_woa8_policy(l, *policy);
    }

    // Build deterministic 2/3/4-gram Engram inputs using all 3 history tokens + image flags.
    const auto make_engram = [&](const Session& s, const std::vector<int32_t>& tokens,
                                 const std::vector<uint8_t>* is_image) -> EngramBatchInput {
        EngramBatchInput batch;
        const int rows = static_cast<int>(tokens.size());
        const int width = cfg.engram_n_cols * cfg.engram_head_dim;
        for (int layer : cfg.engram_layers) {
            std::array<int32_t, 3> h3 = s.eng_hist;
            std::array<uint8_t, 3> img3 = s.eng_hist_image;
            std::vector<uint8_t> fp8(static_cast<size_t>(rows) * width);
            std::vector<uint8_t> sc(static_cast<size_t>(rows) * (width / 32));
            std::vector<uint8_t> mask(static_cast<size_t>(rows));
            for (int r = 0; r < rows; ++r) {
                const bool img = is_image != nullptr && !is_image->empty() && (*is_image)[static_cast<size_t>(r)] != 0;
                mask[static_cast<size_t>(r)] = img ? 0u : 1u;
                const uint64_t t0 = img ? 0u : static_cast<uint64_t>(tokens[static_cast<size_t>(r)] + 17);
                const uint64_t t1 = (img3[2] || h3[2] < 0) ? 0u : static_cast<uint64_t>(h3[2] + 31);
                const uint64_t t2 = (img3[1] || h3[1] < 0) ? 0u : static_cast<uint64_t>(h3[1] + 53);
                const uint64_t t3 = (img3[0] || h3[0] < 0) ? 0u : static_cast<uint64_t>(h3[0] + 79);
                const uint64_t h2g = (t0 * 0x9E3779B185EBCA87ULL) ^ (t1 * 0xC2B2AE3D27D4EB4FULL);
                const uint64_t h3g = h2g ^ (t2 * 0x165667B19E3779F9ULL);
                const uint64_t h4g = h3g ^ (t3 * 0x85EBCA77C2B2AE63ULL) ^ static_cast<uint64_t>(layer * 131);
                for (int c = 0; c < width; ++c) {
                    const uint64_t mix = (c < width / 3) ? h2g : ((c < 2 * width / 3) ? h3g : h4g);
                    const uint32_t v = static_cast<uint32_t>((mix >> ((c % 7) * 8)) ^ static_cast<uint64_t>(c * 29));
                    fp8[static_cast<size_t>(r) * width + c] = static_cast<uint8_t>((v & 0x3Fu) | ((v & 0x40u) << 1));
                }
                for (int g = 0; g < width / 32; ++g) {
                    sc[static_cast<size_t>(r) * (width / 32) + g] = static_cast<uint8_t>(124 + ((h4g + g) % 5));
                }
                h3 = {h3[1], h3[2], tokens[static_cast<size_t>(r)]};
                img3 = {img3[1], img3[2], static_cast<uint8_t>(img ? 1 : 0)};
            }
            EngramLayerInput li;
            li.fp8_weights = mx::contiguous(Array(fp8.data(), {rows, width}, mx::uint8));
            li.ue8m0_scales = mx::contiguous(Array(sc.data(), {rows, width / 32}, mx::uint8));
            li.token_mask = mx::contiguous(Array(mask.data(), {rows}, mx::bool_));
            batch.by_layer.emplace(layer, std::move(li));
        }
        return batch;
    };

    const SnapshotIdentity snap_id{0xCAFEBABE12345678ULL, config_digest(cfg), vf::precision::exact, kSnapshotVersion};

    auto assert_sessions_bit_equal = [&](const Session& got, const Session& ref, const std::string& tag) {
        require_true(got.cursor == ref.cursor, tag + " cursor mismatch");
        require_true(!got.active_step.has_value(), tag + " leaked active_step");
        require_true(got.eng_hist == ref.eng_hist && got.eng_hist_image == ref.eng_hist_image,
                     tag + " eng_hist mismatch");
        require_true(export_anchor(got, snap_id) == export_anchor(ref, snap_id),
                     tag + " serialized anchor bytes diverged");
        require_true(export_blocks(got, snap_id) == export_blocks(ref, snap_id),
                     tag + " serialized block bytes diverged");
    };

    auto run_seq_1row = [&](Session& s, const std::vector<int32_t>& seq,
                            const std::vector<uint8_t>* img) -> std::pair<Array, std::vector<uint32_t>> {
        std::vector<Array> rows_out;
        std::vector<uint32_t> preds;
        std::vector<Session*> sv{&s};
        for (size_t i = 0; i < seq.size(); ++i) {
            const std::vector<int32_t> one_tok{seq[i]};
            std::vector<uint8_t> one_img;
            if (img != nullptr && !img->empty()) {
                one_img.push_back((*img)[i]);
            }
            const auto eng = make_engram(s, one_tok, one_img.empty() ? nullptr : &one_img);
            Array lg(0.0f);
            forward_decode_batch(model, sv, one_tok, one_img.empty() ? nullptr : &one_img,
                                 &eng, vf::precision::exact, lg);
            Array pred = mx::argmax(lg, -1);
            mx::eval(lg, pred);
            preds.push_back(pred.item<uint32_t>());
            rows_out.push_back(std::move(lg));
        }
        return {rows_out.size() == 1 ? rows_out[0] : mx::concatenate(rows_out, 0), std::move(preds)};
    };

    // 1. Full FP32 logits 0-ULP parity up to the row ceiling at even and odd frontiers.
    for (int prompt_len : {14, 15}) {
        std::vector<int32_t> prompt(static_cast<size_t>(prompt_len));
        for (int i = 0; i < prompt_len; ++i) prompt[static_cast<size_t>(i)] = (i * 13 + 5) % cfg.vocab_size;

        for (int k_drafts : {1, 2, 3, 4, 8, MAX_SINGLE_VERIFY_ROWS - 1}) {
            Session s_ref(cfg);
            Session s_ver(cfg);
            std::vector<Session*> sv_ref{&s_ref};
            std::vector<Session*> sv_ver{&s_ver};
            std::vector<Array> init_lg;
            const auto init_eng = make_engram(s_ref, prompt, nullptr);
            forward_prefill_cohort(model, sv_ref, {{prompt, {}, true, false, false}}, &init_eng,
                                   vf::precision::exact, false, init_lg);
            forward_prefill_cohort(model, sv_ver, {{prompt, {}, true, false, false}}, &init_eng,
                                   vf::precision::exact, false, init_lg);

            std::vector<int32_t> verify_toks(static_cast<size_t>(1 + k_drafts));
            for (int i = 0; i < 1 + k_drafts; ++i) {
                verify_toks[static_cast<size_t>(i)] = (prompt_len * 7 + i * 19 + 3) % cfg.vocab_size;
            }
            const auto ver_eng = make_engram(s_ver, verify_toks, nullptr);
            Array ver_logits(0.0f);
            const auto res = forward_verify_step(model, s_ver, verify_toks, nullptr, &ver_eng,
                                                 vf::precision::exact, 0, {}, &ver_logits);
            const auto [ref_logits, ref_preds] = run_seq_1row(s_ref, verify_toks, nullptr);
            const std::string tag = "verify_p" + std::to_string(prompt_len) + "_K" + std::to_string(k_drafts);
            require_true(compare_exact_f32(ref_logits, ver_logits, tag).equal,
                         tag + " multi-row FP32 logits diverged from sequential 1-row");
            require_true(res.argmax == ref_preds, tag + " argmax mismatch");
        }
    }

    // 2. Acceptance modes (acc=0, acc=1, acc=K, stop truncation, max_emit) at even/odd frontiers
    //    and SWA ring wrap-around (prompt_len=122 crossing 128, and prompt_len=141),
    //    plus post-rollback next-step 0-ULP + snapshot equality.
    for (int prompt_len : {14, 15, 122, 141}) {
        std::vector<int32_t> prompt(static_cast<size_t>(prompt_len));
        for (int i = 0; i < prompt_len; ++i) prompt[static_cast<size_t>(i)] = (i * 23 + 11) % cfg.vocab_size;

        // Discover the exact greedy chain of 4 tokens from this frontier.
        Session s_oracle(cfg);
        std::vector<Session*> sv_o{&s_oracle};
        std::vector<Array> init_lg;
        const auto init_eng = make_engram(s_oracle, prompt, nullptr);
        forward_prefill_cohort(model, sv_o, {{prompt, {}, true, false, false}}, &init_eng,
                               vf::precision::exact, false, init_lg);

        std::vector<int32_t> greedy_inputs{(prompt_len * 5 + 9) % cfg.vocab_size};
        std::vector<uint32_t> greedy_preds;
        for (int step = 0; step < 3; ++step) {
            const auto [lg, pr] = run_seq_1row(s_oracle, {greedy_inputs.back()}, nullptr);
            (void)lg;
            greedy_preds.push_back(pr[0]);
            greedy_inputs.push_back(static_cast<int32_t>(pr[0]));
        }
        const auto wrong = [&](uint32_t good) -> int32_t {
            return static_cast<int32_t>((good + 1u) % static_cast<uint32_t>(cfg.vocab_size));
        };

        struct Case {
            const char* name;
            std::vector<int32_t> toks;
            int max_emit;
            std::vector<uint32_t> stops;
            int expect_acc;
            int expect_kept;
        };
        const std::vector<Case> cases{
            {"acc0", {greedy_inputs[0], wrong(greedy_preds[0]), wrong(greedy_preds[1])}, 0, {}, 0, 1},
            {"acc1", {greedy_inputs[0], greedy_inputs[1], wrong(greedy_preds[1]), wrong(greedy_preds[2])}, 0, {}, 1, 2},
            {"accK", {greedy_inputs[0], greedy_inputs[1], greedy_inputs[2]}, 0, {}, 2, 3},
            {"stop_trunc", {greedy_inputs[0], greedy_inputs[1], greedy_inputs[2]}, 0, {greedy_preds[0]}, 1, 1},
            {"budget_trunc", {greedy_inputs[0], greedy_inputs[1], greedy_inputs[2]}, 2, {}, 2, 2},
        };

        for (const auto& c : cases) {
            Session s_ver(cfg);
            Session s_ref(cfg);
            std::vector<Session*> sv_v{&s_ver};
            std::vector<Session*> sv_r{&s_ref};
            forward_prefill_cohort(model, sv_v, {{prompt, {}, true, false, false}}, &init_eng,
                                   vf::precision::exact, false, init_lg);
            forward_prefill_cohort(model, sv_r, {{prompt, {}, true, false, false}}, &init_eng,
                                   vf::precision::exact, false, init_lg);

            const auto ver_eng = make_engram(s_ver, c.toks, nullptr);
            const auto res = forward_verify_step(model, s_ver, c.toks, nullptr, &ver_eng,
                                                 vf::precision::exact, c.max_emit, c.stops);
            const std::string tag = "p" + std::to_string(prompt_len) + "_" + c.name;
            require_true(res.accepted_drafts == c.expect_acc, tag + " accepted_drafts mismatch");
            require_true(res.kept_inputs == c.expect_kept, tag + " kept_inputs mismatch");
            require_true(static_cast<int>(res.emitted.size()) == c.expect_kept, tag + " emitted count mismatch");

            std::vector<int32_t> ref_prefix(c.toks.begin(), c.toks.begin() + c.expect_kept);
            const auto [ref_lg, ref_pr] = run_seq_1row(s_ref, ref_prefix, nullptr);
            (void)ref_lg;
            require_true(res.emitted == ref_pr, tag + " emitted tokens mismatch");
            assert_sessions_bit_equal(s_ver, s_ref, tag);

            // Next single-row decode after rollback must be 0-ULP identical.
            const int32_t next_tok = static_cast<int32_t>(res.emitted.back());
            const auto [next_ver_lg, _nv] = run_seq_1row(s_ver, {next_tok}, nullptr);
            const auto [next_ref_lg, _nr] = run_seq_1row(s_ref, {next_tok}, nullptr);
            (void)_nv;
            (void)_nr;
            require_true(compare_exact_f32(next_ref_lg, next_ver_lg, tag + "_next").equal,
                         tag + " post-rollback next-step logits diverged");
            assert_sessions_bit_equal(s_ver, s_ref, tag + "_post_next");
        }
    }

    // At a wrapped ring frontier, couple deterministic copy to the serial target
    // draws. Exercise full acceptance, a rejected suffix, and early termination.
    for (const auto& [temperature, top_p, top_k, match, stop_after, max_emit] : std::array{
             std::tuple{0.7f, sampling::top_p_one, 11u, 15, 0, 16},
             std::tuple{1.4f, sampling::top_p_one * 3 / 4, 7u, 8, 0, 16},
             std::tuple{0.8f, sampling::top_p_one / 2, 9u, 0, 0, 16},
             std::tuple{0.9f, sampling::top_p_one, 1u, 15, 1, 16},
             std::tuple{0.9f, sampling::top_p_one, 0u, 15, 0, 5},
         }) {
        Session serial(cfg), copy(cfg);
        const std::vector<int32_t> prompt(2 * cfg.swa_ring_size + 1, 17);
        const auto eng = make_engram(serial, prompt, nullptr);
        std::vector<Array> unused;
        for (auto* session : {&serial, &copy}) {
            std::vector<Session*> lane{session};
            forward_prefill_cohort(model, lane, {{prompt, {}, true, false, false}}, &eng,
                                   vf::precision::exact, false, unused);
        }
        const sampling::Params sample{314159, static_cast<uint64_t>(serial.cursor) + 1,
                                      temperature, top_p, top_k, 0};
        auto pos = sample;
        std::vector<int32_t> inputs{19};
        std::vector<uint32_t> expected;
        const int kept = std::min({match + 1, max_emit, stop_after ? stop_after : max_emit});
        for (int i = 0; i < kept; ++i, ++pos.abs_pos) {
            const auto [logits, _] = run_seq_1row(serial, {inputs.back()}, nullptr);
            auto row = sampling::sample_readout(logits, {&pos, 1}, {});
            mx::eval(row);
            require_true(row.data<uint32_t>()[0] == 1, "non-finite oracle sample");
            expected.push_back(row.data<uint32_t>()[1]);
            if (i < match) inputs.push_back(static_cast<int32_t>(expected.back()));
        }
        if (match + 1 == kept && match < MAX_SINGLE_VERIFY_ROWS - 1) {
            inputs.push_back(static_cast<int32_t>((expected.back() + 1) % cfg.vocab_size));
        }
        inputs.resize(MAX_SINGLE_VERIFY_ROWS, 63);
        const std::span<const uint32_t> stops = stop_after
            ? std::span<const uint32_t>{expected.data(), 1} : std::span<const uint32_t>{};
        const auto copy_eng = make_engram(copy, inputs, nullptr);
        const auto verified = forward_verify_step(model, copy, inputs, nullptr, &copy_eng,
                                                   vf::precision::exact, max_emit, stops,
                                                   nullptr, true, &sample);
        require_true(verified.emitted == expected && verified.kept_inputs == kept,
                     "coupled copy changed the serial target draw or kept the wrong prefix");
        assert_sessions_bit_equal(copy, serial, "sampled copy frontier");
        const int32_t next = static_cast<int32_t>(expected.back());
        const auto [copy_logits, copy_preds] = run_seq_1row(copy, {next}, nullptr);
        const auto [serial_logits, serial_preds] = run_seq_1row(serial, {next}, nullptr);
        require_true(compare_exact_f32(serial_logits, copy_logits, "sampled copy next").equal,
                     "sampled copy changed the next logits after rollback");
    }
    std::puts("[sampled copy] same seeded target draws, stop and budget handling, and exact rollback");

    // 3. Verify after snapshot restore and exception rollback to 0 rows.
    {
        std::vector<int32_t> prompt(261);
        for (int i = 0; i < 261; ++i) prompt[static_cast<size_t>(i)] = (i * 29 + 7) % cfg.vocab_size;
        Session s_orig(cfg);
        std::vector<Session*> sv_o{&s_orig};
        std::vector<Array> init_lg;
        const auto init_eng = make_engram(s_orig, prompt, nullptr);
        forward_prefill_cohort(model, sv_o, {{prompt, {}, true, false, false}}, &init_eng,
                               vf::precision::exact, false, init_lg);

        const auto blocks = export_blocks(s_orig, snap_id);
        const auto anchor = export_anchor(s_orig, snap_id);

        Session s_restored(cfg);
        import_snapshot(s_restored, blocks, anchor, snap_id);

        // Exception mid-step must roll back to 0 kept rows with zero leaked draft state.
        EngramBatchInput failing_eng;
        failing_eng.provider = [](int, int, std::span<const size_t>) -> std::optional<EngramLayerInput> {
            throw std::runtime_error("injected engram failure");
        };
        bool threw = false;
        try {
            (void)forward_verify_step(model, s_restored, {1, 2, 3}, nullptr, &failing_eng,
                                      vf::precision::exact);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        require_true(threw, "injected engram failure must propagate");
        assert_sessions_bit_equal(s_restored, s_orig, "exception_rollback");

        // Now run a real verify step on the restored session and compare 0-ULP with s_orig.
        const std::vector<int32_t> vtoks{13, 17, 23};
        const auto veng = make_engram(s_restored, vtoks, nullptr);
        Array v_logits(0.0f);
        const auto res = forward_verify_step(model, s_restored, vtoks, nullptr, &veng,
                                             vf::precision::exact, 0, {}, &v_logits);
        std::vector<int32_t> kept_toks(vtoks.begin(), vtoks.begin() + res.kept_inputs);
        const auto [r_lg, r_pr] = run_seq_1row(s_orig, kept_toks, nullptr);
        (void)r_lg;
        require_true(res.emitted == r_pr, "snapshot_verify emitted mismatch");
        assert_sessions_bit_equal(s_restored, s_orig, "snapshot_verify");
        const auto [n_ver, _a] = run_seq_1row(s_restored, {static_cast<int32_t>(res.emitted.back())}, nullptr);
        const auto [n_ref, _b] = run_seq_1row(s_orig, {static_cast<int32_t>(res.emitted.back())}, nullptr);
        (void)_a;
        (void)_b;
        require_true(compare_exact_f32(n_ref, n_ver, "snapshot_verify_next").equal,
                     "snapshot_verify post-rollback next-step logits diverged");
    }

    // Each lane starts from an independent anchor near a ring wrap or a compression frontier.
    struct Frontier {
        std::vector<uint8_t> anchor;
        std::vector<std::vector<uint8_t>> blocks;
    };
    std::vector<Frontier> frontiers;
    for (const int start : {cfg.swa_ring_size - 2, cfg.swa_ring_size - 1, 33, 263}) {
        Session session(cfg);
        std::vector<Session*> sessions{&session};
        std::vector<int32_t> prompt(static_cast<size_t>(start));
        for (int r = 0; r < start; ++r) prompt[r] = (start + r * 23) % cfg.vocab_size;
        const auto eng = make_engram(session, prompt, nullptr);
        std::vector<Array> logits;
        forward_prefill_cohort(model, sessions, {{prompt, {}, true, false, false}}, &eng,
                               vf::precision::exact, false, logits);
        frontiers.push_back({export_anchor(session, snap_id), export_blocks(session, snap_id)});
    }

    struct CohortCase {
        const char* name;
        std::vector<int> lengths;
        std::vector<uint32_t> accepted;
        int stop_lane = -1;
        int budget_lane = -1;
        int bad_lane = -1;
        int bad_row = -1;
    };
    const std::vector<CohortCase> cohort_cases{
        {"two", {4, 2}, {3, 0}},
        {"three", {1, 3, 2}, {0, 1, 0}},
        {"four_stop", {3, 1, 1, 1}, {2, 0, 0, 0}, 0},
        {"four_budget", {2, 2, 1, 1}, {0, 1, 0, 0}, -1, 1},
        {"four_anchors", {1, 1, 1, 1}, {0, 0, 0, 0}},
        {"nonfinite_tail", {2, 1, 1}, {0, 0, 0}, -1, -1, 0, 1},
        {"nonfinite_anchor", {2, 1, 2, 1}, {1, 0, 1, 0}, -1, -1, 3, 0},
    };

    for (const auto& c : cohort_cases) {
        const size_t width = c.lengths.size();
        const bool abort = c.bad_row == 0;
        const std::string tag = std::string("verify_cohort_") + c.name;
        std::vector<Session> batched;
        batched.reserve(width);
        std::vector<std::vector<int32_t>> inputs(width);
        std::vector<std::vector<uint32_t>> stops(width);
        std::vector<Array> expected_logits;
        std::vector<uint32_t> first_predictions(width);
        for (size_t i = 0; i < width; ++i) {
            batched.emplace_back(cfg);
            import_snapshot(batched.back(), frontiers[i].blocks, frontiers[i].anchor, snap_id);
            Session oracle(cfg);
            import_snapshot(oracle, frontiers[i].blocks, frontiers[i].anchor, snap_id);

            auto& tokens = inputs[i];
            int32_t token = 37 + static_cast<int32_t>(i) * 11;
            for (int r = 0; r < c.lengths[i]; ++r) {
                tokens.push_back(token);
                const auto [lg, pred] = run_seq_1row(oracle, {token}, nullptr);
                expected_logits.push_back(lg);
                if (r == 0) {
                    first_predictions[i] = pred[0];
                    if (static_cast<int>(i) == c.stop_lane) stops[i].push_back(pred[0]);
                }
                token = static_cast<int32_t>(pred[0]);
                if (static_cast<uint32_t>(r) == c.accepted[i]) token = (token + 1) % cfg.vocab_size;
            }
        }

        std::optional<Model> poison_model;
        if (c.bad_lane >= 0) {
            int poison = cfg.vocab_size - 1;
            while (poison == static_cast<int>(first_predictions[c.bad_lane]) ||
                   std::any_of(inputs.begin(), inputs.end(), [&](const auto& tokens) {
                       return std::find(tokens.begin(), tokens.end(), poison) != tokens.end();
                   })) {
                --poison;
            }
            inputs[c.bad_lane][c.bad_row] = poison;
            poison_model.emplace(make_mini_model_variant(model));
            const auto embed_key = model.key("embed.weight");
            const auto nan = std::numeric_limits<float>::quiet_NaN();
            auto bad_embedding = mx::full({1, cfg.hidden_size}, nan, mx::bfloat16);
            poison_model->weights.tensors.at(embed_key) = mx::slice_update(
                model.weights.get(embed_key), bad_embedding, {poison, 0}, {poison + 1, cfg.hidden_size});
        }

        std::vector<VerifyCohortLane> lanes;
        EngramBatchInput engram;
        for (size_t i = 0; i < width; ++i) {
            const auto& tokens = inputs[i];
            const auto lane_engram = make_engram(batched[i], tokens, nullptr);
            for (const auto& [layer, data] : lane_engram.by_layer) {
                auto [it, inserted] = engram.by_layer.try_emplace(layer, data);
                if (!inserted) {
                    auto& all = it->second;
                    all.fp8_weights = mx::concatenate({*all.fp8_weights, *data.fp8_weights}, 0);
                    all.ue8m0_scales = mx::concatenate({*all.ue8m0_scales, *data.ue8m0_scales}, 0);
                    all.token_mask = mx::concatenate({*all.token_mask, *data.token_mask}, 0);
                }
            }
            const int max_emit = static_cast<int>(i) == c.budget_lane ? 1 : c.lengths[i];
            lanes.push_back({&batched[i], tokens, {}, max_emit, stops[i]});
        }

        Array logits(0.0f);
        const auto& active_model = poison_model ? *poison_model : model;
        const auto results = forward_verify_cohort(active_model, lanes, &engram, vf::precision::exact, &logits);
        int offset = 0;
        for (size_t i = 0; i < width; ++i) {
            const bool bad_lane = static_cast<int>(i) == c.bad_lane;
            for (int r = 0; r < c.lengths[i]; ++r) {
                auto row = mx::slice(logits, {offset, 0}, {offset + 1, cfg.vocab_size});
                if (bad_lane && r == c.bad_row) {
                    require_true(!mx::all(mx::isfinite(row)).item<bool>(),
                                 tag + " fixture must produce a non-finite row");
                } else {
                    require_true(compare_exact_f32(expected_logits[offset], row, tag).equal,
                                 tag + " cohort row differs from serial logits");
                }
                ++offset;
            }

            Session serial(cfg);
            import_snapshot(serial, frontiers[i].blocks, frontiers[i].anchor, snap_id);
            const auto& result = results[i];
            const uint32_t kept = abort ? 0 : (static_cast<int>(i) == c.stop_lane ||
                static_cast<int>(i) == c.budget_lane ? 1 : 1 + c.accepted[i]);
            require_true(result.nonfinite == (abort && bad_lane) && result.count == kept,
                         tag + " non-finite flag or committed count differs");
            require_true(result.drafted + 1 == static_cast<uint32_t>(c.lengths[i]),
                         tag + " draft count differs");

            auto& actual = batched[i];
            auto& tokens = inputs[i];
            int32_t next = 37 + static_cast<int32_t>(i) * 11;
            if (kept > 0) {
                require_true(result.accepted == c.accepted[i], tag + " acceptance differs");
                const auto [lg, pred] = run_seq_1row(serial, {tokens.begin(), tokens.begin() + kept}, nullptr);
                (void)lg;
                require_true(std::equal(pred.begin(), pred.end(), result.emitted.begin()),
                             tag + " emitted tokens differ from serial decode");
                next = static_cast<int32_t>(result.emitted[kept - 1]);
            }
            assert_sessions_bit_equal(actual, serial, tag);
            if (i == 0 && std::string_view(c.name) == "four_budget") {
                require_true(actual.cursor % 2 == 1 && actual.ratio2_pending[0].has_pending &&
                             actual.ratio2_pending[0].pending_pos == actual.cursor - 1,
                             tag + " rejected second row must restore the even input's ratio-2 state");
            }
            for (int step = 0; step < 3; ++step) {
                const auto [actual_row, actual_pred] = run_seq_1row(actual, {next}, nullptr);
                const auto [serial_row, serial_pred] = run_seq_1row(serial, {next}, nullptr);
                require_true(actual_pred == serial_pred && compare_exact_f32(serial_row, actual_row, tag).equal,
                             tag + " continuation differs from serial decode");
                next = static_cast<int32_t>(serial_pred[0]);
                assert_sessions_bit_equal(actual, serial, tag);
            }
        }
    }

    {
        Session a(cfg), b(cfg), ref_a(cfg), ref_b(cfg);
        import_snapshot(a, frontiers[0].blocks, frontiers[0].anchor, snap_id);
        import_snapshot(ref_a, frontiers[0].blocks, frontiers[0].anchor, snap_id);
        import_snapshot(b, frontiers[1].blocks, frontiers[1].anchor, snap_id);
        import_snapshot(ref_b, frontiers[1].blocks, frontiers[1].anchor, snap_id);
        const std::array<int32_t, 2> tokens{37, 48};
        const std::array<VerifyCohortLane, 2> lanes{{{&a, tokens, {}, 2, {}},
                                                   {&b, std::span{tokens}.first(1), {}, 1, {}}}};
        EngramBatchInput failing_engram;
        failing_engram.provider = [](int, int, std::span<const size_t>) -> std::optional<EngramLayerInput> {
            throw std::runtime_error("injected cohort Engram failure");
        };
        bool threw = false;
        try {
            (void)forward_verify_cohort(model, lanes, &failing_engram, vf::precision::exact);
        } catch (const std::runtime_error& err) {
            threw = std::string_view(err.what()) == "injected cohort Engram failure";
        }
        require_true(threw, "cohort Engram failure must propagate");
        assert_sessions_bit_equal(a, ref_a, "cohort exception rollback for draft lane");
        assert_sessions_bit_equal(b, ref_b, "cohort exception rollback for one-row lane");
    }

    std::puts("[speculative verify] single and ragged cohort rows match serial decode at 0 ULP");
}

void test_independent_wide_prefill_groups_resume_at_zero_ulp() {
    auto cfg = Config::mini_4();
    cfg.engram_layers.clear();
    const auto model = build_mini_model(cfg, 9037u);
    std::array<std::vector<Session>, 2> actual;
    std::array<std::vector<Session>, 2> reference;
    for (size_t group = 0; group < actual.size(); ++group) {
        for (size_t lane = 0; lane < MAX_PREFILL_LANES; ++lane) {
            actual[group].emplace_back(cfg);
            reference[group].emplace_back(cfg);
        }
    }
    const auto prefill = [&](size_t group, int cursor, int rows, bool finish) {
        std::vector<PrefillSegment> segments;
        std::vector<Session*> lanes, serial;
        for (size_t i = 0; i < MAX_PREFILL_LANES; ++i) {
            std::vector<int32_t> tokens(rows);
            for (int t = 0; t < rows; ++t) {
                tokens[t] = static_cast<int32_t>((group * 31 + i * 7 + (cursor + t) * 13) % cfg.vocab_size);
            }
            segments.push_back({.tokens = std::move(tokens), .flush_cone = finish, .emit_logits = finish});
            lanes.push_back(&actual[group][i]);
            serial.push_back(&reference[group][i]);
        }
        std::vector<Array> got, expected;
        forward_prefill_cohort(model, lanes, segments, nullptr, vf::precision::exact, true, got);
        forward_prefill_cohort(model, serial, segments, nullptr, vf::precision::exact, false, expected);
        if (finish) {
            for (size_t i = 0; i < got.size(); ++i) {
                require_true(compare_exact_f32(expected[i], got[i], "alternating prefill").equal,
                             "alternating prefill changed final logits");
            }
        }
    };
    prefill(0, 0, 32, false);
    prefill(0, 32, 32, false);
    prefill(1, 0, 32, false);
    prefill(1, 32, 32, false);
    require_true(std::none_of(actual[0].begin(), actual[0].end(), cone_midpoint_resident),
                 "second cohort did not release first cohort midpoints");
    prefill(0, 64, 32, false);
    require_true(std::none_of(actual[1].begin(), actual[1].end(), cone_midpoint_resident),
                 "resumed cohort did not release the other cohort midpoints");
    prefill(0, 96, 25, true);
    prefill(1, 64, 25, true);

    for (size_t group = 0; group < actual.size(); ++group) {
        for (size_t i = 0; i < MAX_PREFILL_LANES; ++i) {
            std::vector<Session*> lane{&actual[group][i]}, serial{&reference[group][i]};
            Array got(0.0f), expected(0.0f);
            forward_decode_batch(model, lane, {29}, nullptr, nullptr, vf::precision::exact, got);
            forward_decode_batch(model, serial, {29}, nullptr, nullptr, vf::precision::exact, expected);
            require_true(compare_exact_f32(expected, got, "alternating prefill decode").equal,
                         "alternating prefill changed decode logits");
        }
    }
    std::puts("[Cone] independent four-lane prefill groups resume at 0 ULP");
}

void test_wide_decode_and_verify_zero_ulp() {
    auto cfg = Config::mini_4();
    cfg.hidden_size = 1024;
    cfg.q_lora_rank = 1024;
    cfg.num_heads = 32;
    cfg.o_lora_rank = 1024;
    cfg.moe_inter_dim = 256;
    cfg.engram_layers.clear();
    auto model = build_mini_model(cfg, 9041u);
    const auto pack = [&](const std::string& key, int group, int bits, vf::QuantMode mode) {
        const bool affine = mode == vf::QuantMode::affine;
        auto q = mx::quantize(model.weights.get(key + ".weight"), group, bits,
                              affine ? "affine" : "mxfp8");
        mx::eval(q);
        model.weights.tensors.insert_or_assign(key + ".weight", std::move(q[0]));
        model.weights.tensors.insert_or_assign(key + ".scales", std::move(q[1]));
        if (affine) model.weights.tensors.insert_or_assign(key + ".biases", std::move(q[2]));
        model.weights.overrides.insert_or_assign(key, vf::Quant{group, bits});
        model.weights.modes.insert_or_assign(key, mode);
    };
    for (int l = 0; l < cfg.num_layers; ++l) {
        const auto lp = model.layer_key(l);
        pack(lp + ".attn.wq_b", 32, 8, vf::QuantMode::mxfp8);
        pack(lp + ".attn.wo_a", 32, 8, vf::QuantMode::mxfp8);
        model.set_woa8_policy(l, {});
        for (const auto* key : {"w1", "w3", "w2"}) {
            pack(lp + ".ffn.experts." + key, 64, l % 2 == 0 ? 2 : 3, vf::QuantMode::affine);
        }
    }
    const SnapshotIdentity identity{7301u, config_digest(cfg), vf::precision::exact, kSnapshotVersion};
    std::array<std::vector<std::vector<uint8_t>>, 2> blocks;
    std::array<std::vector<uint8_t>, 2> anchors;
    for (size_t i = 0; i < anchors.size(); ++i) {
        Session session(cfg);
        std::vector<Session*> lanes{&session};
        std::vector<Array> logits;
        std::vector<int32_t> prompt(static_cast<size_t>(cfg.swa_ring_size) - 1 + i);
        std::iota(prompt.begin(), prompt.end(), 11);
        forward_prefill_cohort(model, lanes, {{prompt, {}, true, false, false}}, nullptr,
                               vf::precision::exact, false, logits);
        blocks[i] = export_blocks(session, identity);
        anchors[i] = export_anchor(session, identity);
    }
    const auto restore = [&](Session& lane, int index) {
        const size_t i = static_cast<size_t>(index) % anchors.size();
        import_snapshot(lane, blocks[i], anchors[i], identity);
    };
    const auto calls = [] {
        return std::array{bf16_gemv::calls, mxfp8_gemv::calls, bf16_gemv::woa8_calls, moe_fused::calls};
    };
    for (const auto& [width, rows] : std::array{
             std::pair{8, 17}, std::pair{16, 32}, std::pair{16, 64}, std::pair{32, 128}}) {
        const std::string label = "W=" + std::to_string(width) + " R=" + std::to_string(rows);
        std::vector<Session> sessions, decode_sessions;
        sessions.reserve(width);
        decode_sessions.reserve(width);
        std::vector<std::vector<int32_t>> inputs(width);
        std::vector<std::vector<uint32_t>> outputs(width);
        std::vector<int32_t> decode_tokens;
        std::vector<Session*> decode_lanes;
        std::vector<VerifyCohortLane> lanes;
        std::vector<Array> oracle;
        for (int i = 0; i < width; ++i) {
            Session serial(cfg);
            restore(serial, i);
            std::vector<Session*> single{&serial};
            int32_t token = (19 + i * 7) % cfg.vocab_size;
            const int len = rows / width + (i == width - 1 ? rows % width : 0);
            for (int r = 0; r < len; ++r) {
                inputs[i].push_back(token);
                Array logits(0.0f);
                forward_decode_batch(model, single, {token}, nullptr, nullptr, vf::precision::exact, logits);
                token = mx::argmax(logits, -1).item<int32_t>();
                outputs[i].push_back(static_cast<uint32_t>(token));
                oracle.push_back(std::move(logits));
            }
            sessions.emplace_back(cfg);
            restore(sessions.back(), i);
            lanes.push_back({&sessions.back(), inputs[i], {}, len, {}});
            decode_sessions.emplace_back(cfg);
            restore(decode_sessions.back(), i);
            decode_lanes.push_back(&decode_sessions.back());
            decode_tokens.push_back(inputs[i][0]);
        }

        Array greedy(0.0f), logits(0.0f);
        forward_decode_batch(model, decode_lanes, decode_tokens, nullptr, nullptr, vf::precision::exact, greedy);
        const auto before = calls();
        const auto steps = forward_verify_cohort(model, lanes, nullptr, vf::precision::exact, &logits);
        const auto after = calls();
        for (size_t i = 0; i < before.size(); ++i) {
            require_true(after[i] - before[i] >= static_cast<uint64_t>(cfg.num_layers),
                         label + " missed a BF16, MXFP8, WOA8 or compact MoE dispatch");
        }
        require_true(compare_exact_f32(mx::concatenate(oracle, 0), logits, label).equal,
                     label + " cohort logits diverged from one-row decode");
        int offset = 0;
        for (int i = 0; i < width; ++i) {
            const auto actual = mx::slice(greedy, {i, 0}, {i + 1, cfg.vocab_size});
            require_true(compare_exact_f32(oracle[offset], actual, label).equal, label + " plain decode diverged");
            require_true(steps[i].count == outputs[i].size() &&
                         std::equal(outputs[i].begin(), outputs[i].end(), steps[i].emitted.begin()),
                         label + " accepted tokens differ");
            offset += static_cast<int>(outputs[i].size());
        }
        std::printf("[wide decode] %s 0-ULP with BF16, MXFP8, WOA8 and compact MoE dispatches\n", label.c_str());
    }

    // Mixed draft step 30x1 + 2x2 (W=32, R=34) with NAX indexer dimensions (H=32, D=128, vis>=256),
    // L2 candidate_source_layer -> L3 uses_cands, and PROFILE=1 enabled.
    {
        auto mcfg = Config::mini_4();
        mcfg.num_heads = 16;
        mcfg.head_dim = 128;
        mcfg.rope_head_dim = 64;
        mcfg.index_n_heads = 32;
        mcfg.index_head_dim = 128;
        mcfg.index_topk = 32;
        mcfg.candidate_block_size = 8;
        mcfg.candidate_topk_blocks = 32;
        mcfg.engram_layers.clear();
        auto mmodel = build_mini_model(mcfg, 9137u);
        const SnapshotIdentity mid{9137u, config_digest(mcfg), vf::precision::exact, kSnapshotVersion};
        // Two ragged snapshot lengths >= 256 so L2 (ratio=1) and L3 (uses_cands) hit NAX cohort while L1 (ratio=2)
        // exercises vis < 256 fallback in the same mixed draft step.
        std::array<int, 2> snap_lens{260, 267};
        std::array<std::vector<std::vector<uint8_t>>, 2> mblocks;
        std::array<std::vector<uint8_t>, 2> manchors;
        for (size_t i = 0; i < snap_lens.size(); ++i) {
            Session s(mcfg);
            std::vector<Session*> sv{&s};
            std::vector<Array> lg;
            std::vector<int32_t> prompt(static_cast<size_t>(snap_lens[i]));
            for (int t = 0; t < snap_lens[i]; ++t) prompt[static_cast<size_t>(t)] = (t * 7 + static_cast<int>(i) * 13 + 3) % mcfg.vocab_size;
            forward_prefill_cohort(mmodel, sv, {{prompt, {}, true, false, false}}, nullptr,
                                   vf::precision::exact, false, lg);
            mblocks[i] = export_blocks(s, mid);
            manchors[i] = export_anchor(s, mid);
        }

        constexpr int width = 32;
        std::vector<Session> sessions;
        sessions.reserve(width);
        std::vector<std::vector<int32_t>> inputs(width);
        std::vector<std::vector<uint32_t>> outputs(width);
        std::vector<VerifyCohortLane> lanes;
        std::vector<Array> oracle;
        for (int i = 0; i < width; ++i) {
            const int len = (i == 3 || i == 19) ? 2 : 1;
            Session serial(mcfg);
            import_snapshot(serial, mblocks[static_cast<size_t>(i % 2)], manchors[static_cast<size_t>(i % 2)], mid);
            std::vector<Session*> single{&serial};
            int32_t token = (29 + i * 5) % mcfg.vocab_size;
            for (int r = 0; r < len; ++r) {
                inputs[static_cast<size_t>(i)].push_back(token);
                Array lg(0.0f);
                forward_decode_batch(mmodel, single, {token}, nullptr, nullptr, vf::precision::exact, lg);
                token = mx::argmax(lg, -1).item<int32_t>();
                outputs[static_cast<size_t>(i)].push_back(static_cast<uint32_t>(token));
                oracle.push_back(std::move(lg));
            }
            sessions.emplace_back(mcfg);
            import_snapshot(sessions.back(), mblocks[static_cast<size_t>(i % 2)], manchors[static_cast<size_t>(i % 2)], mid);
            sessions.back().profiling = true;
            lanes.push_back({&sessions.back(), inputs[static_cast<size_t>(i)], {}, len, {}});
        }

        Array logits(0.0f);
        const auto steps = forward_verify_cohort(mmodel, lanes, nullptr, vf::precision::exact, &logits);
        require_true(compare_exact_f32(mx::concatenate(oracle, 0), logits, "mixed 30x1+2x2 PROFILE=1").equal,
                     "mixed 30x1+2x2 cohort verify logits diverged from one-row decode");
        for (int i = 0; i < width; ++i) {
            require_true(steps[static_cast<size_t>(i)].count == outputs[static_cast<size_t>(i)].size() &&
                             std::equal(outputs[static_cast<size_t>(i)].begin(), outputs[static_cast<size_t>(i)].end(),
                                        steps[static_cast<size_t>(i)].emitted.begin()),
                         "mixed 30x1+2x2 accepted tokens differ");
        }
        std::printf("[wide decode] W=32 R=34 (30x1+2x2) NAX indexer + cand_mask + PROFILE=1 0-ULP\n");
    }
}

void test_single_row_cohort_rollback_zero_ulp() {
    auto cfg = Config::mini_4();
    cfg.engram_layers.clear();
    auto model = build_mini_model(cfg, 6043u);
    const auto comp = model.layer_key(1) + ".attn.compressor";
    for (const auto* projection : {".wkv", ".wgate"}) {
        const auto key = comp + projection;
        auto packed = mx::quantize(model.weights.get(key + ".weight"), 32, 8, "mxfp8");
        mx::eval(packed);
        model.weights.tensors.insert_or_assign(key + ".weight", std::move(packed[0]));
        model.weights.tensors.insert_or_assign(key + ".scales", std::move(packed[1]));
        model.weights.overrides.insert_or_assign(key, vf::Quant{32, 8});
        model.weights.modes.insert_or_assign(key, vf::QuantMode::mxfp8);
    }

    const SnapshotIdentity identity{6043u, config_digest(cfg), vf::precision::exact, kSnapshotVersion};
    const std::array starts{cfg.swa_ring_size - 1, cfg.swa_ring_size + 2,
                            cfg.swa_ring_size - 2, cfg.swa_ring_size + 1};
    std::array<std::vector<std::vector<uint8_t>>, starts.size()> blocks;
    std::array<std::vector<uint8_t>, starts.size()> anchors;
    for (size_t i = 0; i < starts.size(); ++i) {
        Session session(cfg);
        std::vector<Session*> single{&session};
        std::vector<Array> logits;
        std::vector<int32_t> prompt(static_cast<size_t>(starts[i]));
        std::iota(prompt.begin(), prompt.end(), 11 + static_cast<int>(i) * 13);
        forward_prefill_cohort(model, single, {{prompt, {}, true, false}}, nullptr,
                               vf::precision::exact, false, logits);
        blocks[i] = export_blocks(session, identity);
        anchors[i] = export_anchor(session, identity);
    }

    for (const int width : {2, 4, 8, 13, 14, 16, 17, 32}) {
        const auto label = "single-row W=" + std::to_string(width);
        std::vector<Session> serial, cohort;
        serial.reserve(width);
        cohort.reserve(width);
        std::vector<Session*> lanes;
        std::vector<uint64_t> serial_turn, cohort_turn, serial_step, cohort_step;
        for (int i = 0; i < width; ++i) {
            const auto seed = static_cast<size_t>(i) % starts.size();
            serial.emplace_back(cfg);
            cohort.emplace_back(cfg);
            import_snapshot(serial.back(), blocks[seed], anchors[seed], identity);
            import_snapshot(cohort.back(), blocks[seed], anchors[seed], identity);
            cohort.back().profiling = width == 2;
            lanes.push_back(&cohort.back());
            serial_turn.push_back(serial.back().save_turn_mark());
            cohort_turn.push_back(cohort.back().save_turn_mark());
            serial_step.push_back(serial.back().save_step_mark());
            cohort_step.push_back(cohort.back().save_step_mark());
        }

        const auto check_owner_rows = [&] {
            // Wait for the work that decode already submitted without evaluating its lazy roots.
            mx::synchronize();
            const auto check_row = [&](const Array& row, std::unordered_set<const void*>& buffers,
                                       const std::string& context) {
                require_true(row.is_available() && !row.has_primitive(), context + " was not materialized");
                require_true(row.buffer_size() <= 2 * row.nbytes(), context + " retained a projection buffer");
                const auto* buffer = row.buffer().raw_ptr();
                require_true(buffer != nullptr && buffers.insert(buffer).second,
                             context + " shares a buffer with another row");
            };
            std::unordered_set<const void*> pending_buffers, tape_buffers;
            const auto owner = static_cast<size_t>(cfg.kv_source_index(1));
            for (int i = 0; i < width; ++i) {
                const auto& lane = cohort[i];
                const auto context = label + " lane " + std::to_string(i);
                const auto& pending = lane.ratio2_pending[owner];
                require_true(pending.has_pending == (lane.cursor % 2 != 0), context + " pending parity");
                if (pending.has_pending) {
                    check_row(*pending.kv_f32, pending_buffers, context + " pending KV");
                    check_row(*pending.score_f32, pending_buffers, context + " pending score");
                }
                if (lane.active_step) {
                    const auto& tape = lane.active_step->ratio2_tape[owner];
                    if (pending.has_pending) {
                        require_true(!tape.empty() && tape.back().pos == lane.cursor - 1,
                                     context + " missing the retained step row");
                    }
                    for (const auto& entry : tape) {
                        check_row(entry.kv_f32, tape_buffers, context + " tape KV");
                        check_row(entry.score_f32, tape_buffers, context + " tape score");
                    }
                }
            }
        };

        const auto decode = [&](int token_base, bool compare) {
            std::vector<int32_t> tokens(width);
            for (int i = 0; i < width; ++i) tokens[i] = (token_base + i * 7) % cfg.vocab_size;
            Array got(0.0f);
            forward_decode_batch(model, lanes, tokens, nullptr, nullptr, vf::precision::exact, got);
            check_owner_rows();
            if (compare) {
                for (int i = 0; i < width; ++i) {
                    Array expected(0.0f);
                    std::vector<Session*> single{&serial[i]};
                    forward_decode_batch(model, single, {tokens[i]}, nullptr, nullptr,
                                         vf::precision::exact, expected);
                    const auto row = mx::slice(got, {i, 0}, {i + 1, cfg.vocab_size});
                    require_true(compare_exact_f32(expected, row, label + " token " +
                                                   std::to_string(tokens[i])).equal,
                                 label + " logits diverged from serial");
                }
            } else {
                mx::eval(got);
            }
            return tokens;
        };
        const auto check_state = [&](const std::string& stage) {
            for (int i = 0; i < width; ++i) {
                require_true(export_anchor(cohort[i], identity) == export_anchor(serial[i], identity),
                             label + " lane " + std::to_string(i) + " state diverged " + stage);
            }
        };

        const auto accepted = decode(31, true);
        decode(71, false);
        for (int i = 0; i < width; ++i) {
            cohort[i].rollback_step(cohort_step[i], 1, &accepted[i]);
        }
        check_state("after partial step rollback");
        for (int i = 0; i < width; ++i) {
            serial[i].rollback_step(serial_step[i]);
            cohort[i].rollback_step(cohort_step[i]);
        }
        decode(101, true);
        for (int i = 0; i < width; ++i) {
            serial[i].commit_step(serial_step[i]);
            cohort[i].commit_step(cohort_step[i]);
            serial[i].rollback_turn(serial_turn[i]);
            cohort[i].rollback_turn(cohort_turn[i]);
        }
        check_state("after turn rollback");
        decode(131, true);
        for (int i = 0; i < width; ++i) {
            serial[i].rollback_turn(serial_turn[i]);
            cohort[i].rollback_turn(cohort_turn[i]);
            serial[i].commit_turn(serial_turn[i]);
            cohort[i].commit_turn(cohort_turn[i]);
        }
        decode(151, true);
        check_state("after turn reuse and next decode");
        std::printf("[single-row decode] W=%d 0-ULP logits, rollback state, and isolated owner rows\n", width);
    }
}

void test_single_row_cohort_kv_append_zero_ulp() {
    auto compare_raw_bytes = [](const Array& a, const Array& b, const std::string& label) {
        auto ac = mx::contiguous(a);
        auto bc = mx::contiguous(b);
        mx::eval({ac, bc});
        require_true(ac.shape() == bc.shape() && ac.dtype() == bc.dtype() && ac.nbytes() == bc.nbytes(),
                     label + " shape/dtype mismatch");
        require_true(std::memcmp(ac.data<uint8_t>(), bc.data<uint8_t>(), ac.nbytes()) == 0,
                     label + " raw bytes diverged");
    };

    // 1. Production-geometry operator parity (head_dim=512, index_head_dim=128) with MXFP8 projections,
    //    capacity growth, mixed/all-even/all-odd parities, and ratio-2 pending validation error checks.
    {
        Config cfg = Config::mini_4();
        cfg.hidden_size = 512;
        cfg.head_dim = 512;
        cfg.rope_head_dim = 64;
        cfg.index_head_dim = 128;
        cfg.global_page_rows = 4;  // Force slab growth during cohort append.
        cfg.max_position_embeddings = 64;

        Weights weights;
        uint32_t seed = 9101u;
        auto add_bf16 = [&](const std::string& key, const mx::Shape& shape, float scale = 0.08f) {
            insert_tensor(weights, key, synth_array(shape, mx::bfloat16, seed += 97u, scale));
        };
        auto add_mxfp8 = [&](const std::string& key, const mx::Shape& shape) {
            auto w = synth_array(shape, mx::bfloat16, seed += 97u, 0.08f);
            auto packed = mx::quantize(w, 32, 8, "mxfp8");
            mx::eval(packed);
            weights.tensors.insert_or_assign(key + ".weight", std::move(packed[0]));
            weights.tensors.insert_or_assign(key + ".scales", std::move(packed[1]));
            weights.overrides.insert_or_assign(key, vf::Quant{32, 8});
            weights.modes.insert_or_assign(key, vf::QuantMode::mxfp8);
        };
        for (const int layer : {1, 2}) {
            const std::string ap = "language_model.layers." + std::to_string(layer) + ".attn";
            add_mxfp8(ap + ".compressor.wkv", {cfg.head_dim, cfg.hidden_size});
            if (cfg.compress_ratio(layer) == 2) {
                add_mxfp8(ap + ".compressor.wgate", {cfg.head_dim, cfg.hidden_size});
            }
            add_bf16(ap + ".compressor.norm.weight", {cfg.head_dim}, 1.0f);
            add_mxfp8(ap + ".indexer.wk", {cfg.index_head_dim, cfg.head_dim});
            add_bf16(ap + ".indexer.k_norm.weight", {cfg.index_head_dim}, 1.0f);
        }

        const rope::LayerInvFreqs rope_freqs(cfg);
        const std::array<int, 2> owner_layers{1, 2};
        for (const int width : {1, 2, 4, 16, 32}) {
            for (const int mode : {0, 1, 2}) {  // 0: mixed even/odd, 1: all even, 2: all odd
                std::vector<Session> stock_s, batch_s;
                stock_s.reserve(static_cast<size_t>(width));
                batch_s.reserve(static_cast<size_t>(width));
                std::vector<Session*> stock_ptrs, batch_ptrs;
                std::vector<int> starts(static_cast<size_t>(width));
                for (int i = 0; i < width; ++i) {
                    stock_s.emplace_back(cfg);
                    batch_s.emplace_back(cfg);
                    stock_ptrs.push_back(&stock_s.back());
                    batch_ptrs.push_back(&batch_s.back());
                    const int parity = (mode == 0) ? (i % 2) : (mode == 1 ? 0 : 1);
                    const int base_pos = 6 + (i % 4) * 2 + parity;
                    starts[static_cast<size_t>(i)] = base_pos;
                    // Seed pre-existing rows near page boundary (4) and pending for odd lanes.
                    for (const int layer : owner_layers) {
                        const int oidx = cfg.kv_source_index(layer);
                        const int pre_rows = (i % 3) + 2;
                        auto pre_main = synth_array({pre_rows, stock_s.back().global_pools[oidx].main_stride()},
                                                    mx::uint8, 3000u + static_cast<uint32_t>(i * 11 + oidx), 100.0f);
                        auto pre_idx = synth_array({pre_rows, stock_s.back().global_pools[oidx].index_stride()},
                                                   mx::uint8, 4000u + static_cast<uint32_t>(i * 11 + oidx), 100.0f);
                        mx::eval({pre_main, pre_idx});
                        stock_s.back().global_pools[oidx].append_gpu(pre_main, pre_idx);
                        batch_s.back().global_pools[oidx].append_gpu(pre_main, pre_idx);
                        if (cfg.compress_ratio(layer) == 2 && parity == 1) {
                            auto pkv = synth_array({1, cfg.head_dim}, mx::float32,
                                                   5000u + static_cast<uint32_t>(i), 0.5f);
                            auto psc = synth_array({1, cfg.head_dim}, mx::float32,
                                                   6000u + static_cast<uint32_t>(i), 0.5f);
                            mx::eval({pkv, psc});
                            stock_s.back().ratio2_pending[oidx] = {true, base_pos - 1, pkv, psc};
                            batch_s.back().ratio2_pending[oidx] = {true, base_pos - 1, pkv, psc};
                        }
                    }
                    stock_s.back().cursor = base_pos;
                    batch_s.back().cursor = base_pos;
                    stock_s.back().save_step_mark();
                    batch_s.back().save_step_mark();
                }

                auto x = synth_array({width, cfg.hidden_size}, mx::bfloat16,
                                     7000u + static_cast<uint32_t>(width * 7 + mode), 0.35f);
                mx::eval(x);
                const std::vector<int> lengths(static_cast<size_t>(width), 1);

                for (const int layer : owner_layers) {
                    const std::string ap = "language_model.layers." + std::to_string(layer) + ".attn";
                    const auto& inv = rope_freqs.for_ratio(cfg.compress_ratio(layer));
                    append_owner_projection_cohort(x, starts, lengths, layer, stock_ptrs, weights, ap,
                                                   true, inv, nullptr, false);
                    append_owner_projection_cohort(x, starts, lengths, layer, batch_ptrs, weights, ap,
                                                   true, inv, nullptr, true);
                }

                std::unordered_set<const void*> pending_bufs, tape_bufs;
                for (int i = 0; i < width; ++i) {
                    const std::string tag = "W=" + std::to_string(width) + " mode=" + std::to_string(mode) +
                                            " lane=" + std::to_string(i);
                    for (const int layer : owner_layers) {
                        const int oidx = cfg.kv_source_index(layer);
                        const auto& sp = stock_s[i].global_pools[oidx];
                        const auto& bp = batch_s[i].global_pools[oidx];
                        require_true(sp.length() == bp.length(), tag + " pool length mismatch");
                        if (sp.length() > 0) {
                            const auto* ss = sp.page_ptr(0);
                            const auto* bs = bp.page_ptr(0);
                            compare_raw_bytes(mx::slice(ss->main_bytes, {0, 0}, {sp.length(), sp.main_stride()}),
                                              mx::slice(bs->main_bytes, {0, 0}, {bp.length(), bp.main_stride()}),
                                              tag + " main_bytes");
                            compare_raw_bytes(mx::slice(ss->index_bytes, {0, 0}, {sp.length(), sp.index_stride()}),
                                              mx::slice(bs->index_bytes, {0, 0}, {bp.length(), bp.index_stride()}),
                                              tag + " index_bytes");
                        }
                        if (cfg.compress_ratio(layer) == 2) {
                            const auto& spend = stock_s[i].ratio2_pending[oidx];
                            const auto& bpend = batch_s[i].ratio2_pending[oidx];
                            require_true(spend.has_pending == bpend.has_pending &&
                                             spend.pending_pos == bpend.pending_pos,
                                         tag + " pending meta mismatch");
                            if (bpend.has_pending) {
                                mx::eval({*bpend.kv_f32, *bpend.score_f32});
                                compare_raw_bytes(*spend.kv_f32, *bpend.kv_f32, tag + " pending kv");
                                compare_raw_bytes(*spend.score_f32, *bpend.score_f32, tag + " pending score");
                                require_true(bpend.kv_f32->buffer_size() <= 2 * bpend.kv_f32->nbytes(),
                                             tag + " pending kv retained batch buffer");
                                require_true(pending_bufs.insert(bpend.kv_f32->buffer().raw_ptr()).second,
                                             tag + " pending kv shared buffer");
                                require_true(pending_bufs.insert(bpend.score_f32->buffer().raw_ptr()).second,
                                             tag + " pending score shared buffer");
                            }
                            const auto& stape = stock_s[i].active_step->ratio2_tape[oidx];
                            const auto& btape = batch_s[i].active_step->ratio2_tape[oidx];
                            require_true(stape.size() == btape.size(), tag + " tape size mismatch");
                            for (size_t t = 0; t < btape.size(); ++t) {
                                require_true(stape[t].pos == btape[t].pos, tag + " tape pos mismatch");
                                mx::eval({btape[t].kv_f32, btape[t].score_f32});
                                compare_raw_bytes(stape[t].kv_f32, btape[t].kv_f32, tag + " tape kv");
                                compare_raw_bytes(stape[t].score_f32, btape[t].score_f32, tag + " tape score");
                                require_true(btape[t].kv_f32.buffer_size() <= 2 * btape[t].kv_f32.nbytes(),
                                             tag + " tape kv retained batch buffer");
                                require_true(tape_bufs.insert(btape[t].kv_f32.buffer().raw_ptr()).second,
                                             tag + " tape kv shared buffer");
                                require_true(tape_bufs.insert(btape[t].score_f32.buffer().raw_ptr()).second,
                                             tag + " tape score shared buffer");
                            }
                        }
                    }
                }
            }
        }

        // Ratio-2 pending validation errors must throw std::logic_error and leave all lanes untouched.
        {
            auto check_throws_untouched = [&](const std::string& name,
                                              const std::vector<int>& err_starts,
                                              const std::array<Ratio2Pending, 2>& init_pend) {
                std::vector<Session> err_s;
                err_s.emplace_back(cfg);
                err_s.emplace_back(cfg);
                err_s[0].ratio2_pending[0] = init_pend[0];
                err_s[1].ratio2_pending[0] = init_pend[1];
                std::vector<Session*> ptrs{&err_s[0], &err_s[1]};
                const std::vector<int> lengths{1, 1};
                auto x = synth_array({2, cfg.hidden_size}, mx::bfloat16, 8103u, 0.2f);
                for (const bool batched : {false, true}) {
                    bool threw = false;
                    try {
                        append_owner_projection_cohort(x, err_starts, lengths, 1, ptrs, weights,
                                                       "language_model.layers.1.attn", true,
                                                       rope_freqs.for_ratio(2), nullptr, batched);
                    } catch (const std::logic_error&) {
                        threw = true;
                    }
                    require_true(threw, name + " must throw logic_error");
                    for (int i = 0; i < 2; ++i) {
                        require_true(err_s[i].ratio2_pending[0].has_pending == init_pend[i].has_pending &&
                                         err_s[i].ratio2_pending[0].pending_pos == init_pend[i].pending_pos &&
                                         err_s[i].global_pools[0].length() == 0,
                                     name + " mutated lane state on throw");
                    }
                }
            };
            auto pkv = synth_array({1, cfg.head_dim}, mx::float32, 8101u, 0.5f);
            auto psc = synth_array({1, cfg.head_dim}, mx::float32, 8102u, 0.5f);
            mx::eval({pkv, psc});
            // 1) Odd start missing pending.
            check_throws_untouched("odd missing pending", {4, 5},
                                   {Ratio2Pending{}, Ratio2Pending{}});
            // 2) Even start with unexpected pending.
            check_throws_untouched("even unexpected pending", {4, 5},
                                   {Ratio2Pending{true, 3, pkv, psc}, Ratio2Pending{true, 4, pkv, psc}});
            // 3) Non-adjacent pending at odd start.
            check_throws_untouched("non-adjacent pending", {4, 5},
                                   {Ratio2Pending{}, Ratio2Pending{true, 2, pkv, psc}});
            // 4) Odd start with has_pending=true but missing kv/score arrays.
            check_throws_untouched("incomplete pending arrays", {4, 5},
                                   {Ratio2Pending{}, Ratio2Pending{true, 4, std::nullopt, psc}});
        }
    }

    // 2. End-to-end mini_4 model decode + rollback + replay logits with MXFP8 indexer.wk and
    //    compressor.{wkv,wgate}, small page size to exercise capacity growth.
    {
        auto cfg = Config::mini_4();
        cfg.engram_layers.clear();
        cfg.global_page_rows = 4;
        auto model = build_mini_model(cfg, 6089u);
        for (const int layer : {1, 2}) {
            const std::string ap = model.layer_key(layer) + ".attn";
            std::vector<std::string> keys{ap + ".compressor.wkv", ap + ".indexer.wk"};
            if (cfg.compress_ratio(layer) == 2) keys.push_back(ap + ".compressor.wgate");
            for (const auto& key : keys) {
                auto packed = mx::quantize(model.weights.get(key + ".weight"), 32, 8, "mxfp8");
                mx::eval(packed);
                model.weights.tensors.insert_or_assign(key + ".weight", std::move(packed[0]));
                model.weights.tensors.insert_or_assign(key + ".scales", std::move(packed[1]));
                model.weights.overrides.insert_or_assign(key, vf::Quant{32, 8});
                model.weights.modes.insert_or_assign(key, vf::QuantMode::mxfp8);
            }
        }
        const SnapshotIdentity identity{6089u, config_digest(cfg), vf::precision::exact, kSnapshotVersion};
        const std::array<int, 4> starts{6, 7, 8, 9};
        std::array<std::vector<std::vector<uint8_t>>, 4> blocks;
        std::array<std::vector<uint8_t>, 4> anchors;
        for (size_t i = 0; i < starts.size(); ++i) {
            Session s(cfg);
            std::vector<Session*> single{&s};
            std::vector<Array> logits;
            std::vector<int32_t> prompt(static_cast<size_t>(starts[i]));
            std::iota(prompt.begin(), prompt.end(), 23 + static_cast<int>(i) * 11);
            forward_prefill_cohort(model, single, {{prompt, {}, true, false}}, nullptr,
                                   vf::precision::exact, false, logits);
            blocks[i] = export_blocks(s, identity);
            anchors[i] = export_anchor(s, identity);
        }
        for (const int width : {1, 2, 4, 16, 32}) {
            std::vector<Session> serial, cohort;
            serial.reserve(static_cast<size_t>(width));
            cohort.reserve(static_cast<size_t>(width));
            std::vector<Session*> lanes;
            std::vector<uint64_t> serial_step, cohort_step;
            for (int i = 0; i < width; ++i) {
                const size_t seed = static_cast<size_t>(i) % starts.size();
                serial.emplace_back(cfg);
                cohort.emplace_back(cfg);
                import_snapshot(serial.back(), blocks[seed], anchors[seed], identity);
                import_snapshot(cohort.back(), blocks[seed], anchors[seed], identity);
                lanes.push_back(&cohort.back());
                serial_step.push_back(serial.back().save_step_mark());
                cohort_step.push_back(cohort.back().save_step_mark());
            }
            for (int step = 0; step < 3; ++step) {
                std::vector<int32_t> tokens(static_cast<size_t>(width));
                for (int i = 0; i < width; ++i) tokens[i] = (41 + step * 29 + i * 5) % cfg.vocab_size;
                Array got(0.0f);
                forward_decode_batch(model, lanes, tokens, nullptr, nullptr, vf::precision::exact, got);
                for (int i = 0; i < width; ++i) {
                    Array expected(0.0f);
                    std::vector<Session*> single{&serial[i]};
                    forward_decode_batch(model, single, {tokens[i]}, nullptr, nullptr,
                                         vf::precision::exact, expected);
                    const auto row = mx::slice(got, {i, 0}, {i + 1, cfg.vocab_size});
                    require_true(compare_exact_f32(expected, row, "kv_append W=" + std::to_string(width)).equal,
                                 "kv_append cohort decode logits diverged");
                }
            }
            for (int i = 0; i < width; ++i) {
                serial[i].rollback_step(serial_step[i]);
                cohort[i].rollback_step(cohort_step[i]);
                require_true(export_anchor(cohort[i], identity) == export_anchor(serial[i], identity),
                             "kv_append rollback anchor diverged");
            }
            std::vector<int32_t> replay_tokens(static_cast<size_t>(width));
            for (int i = 0; i < width; ++i) replay_tokens[i] = (113 + i * 3) % cfg.vocab_size;
            Array replay_got(0.0f);
            forward_decode_batch(model, lanes, replay_tokens, nullptr, nullptr, vf::precision::exact, replay_got);
            for (int i = 0; i < width; ++i) {
                Array expected(0.0f);
                std::vector<Session*> single{&serial[i]};
                forward_decode_batch(model, single, {replay_tokens[i]}, nullptr, nullptr,
                                     vf::precision::exact, expected);
                const auto row = mx::slice(replay_got, {i, 0}, {i + 1, cfg.vocab_size});
                require_true(compare_exact_f32(expected, row, "kv_append replay W=" + std::to_string(width)).equal,
                             "kv_append replay logits diverged");
            }
        }
    }
    std::printf("[kv-append cohort] 0-ULP pending/tape/pools, growth, errors, and rollback replay PASSED\n");
}

void bench_kv_append_cohort() {
    Config cfg = Config::production_40();
    cfg.global_page_rows = 256;
    const std::array<int, 4> owner_layers{2, 8, 14, 20};
    constexpr int width = 32;  // 16 even + 16 odd -> R = 3*16 + 32 = 80 completed rows/step.

    Weights weights;
    uint32_t seed = 9901u;
    auto add_bf16 = [&](const std::string& key, const mx::Shape& shape, float scale = 0.08f) {
        insert_tensor(weights, key, synth_array(shape, mx::bfloat16, seed += 97u, scale));
    };
    auto add_mxfp8 = [&](const std::string& key, const mx::Shape& shape) {
        auto w = synth_array(shape, mx::bfloat16, seed += 97u, 0.08f);
        auto packed = mx::quantize(w, 32, 8, "mxfp8");
        mx::eval(packed);
        weights.tensors.insert_or_assign(key + ".weight", std::move(packed[0]));
        weights.tensors.insert_or_assign(key + ".scales", std::move(packed[1]));
        weights.overrides.insert_or_assign(key, vf::Quant{32, 8});
        weights.modes.insert_or_assign(key, vf::QuantMode::mxfp8);
    };
    for (const int layer : owner_layers) {
        const std::string ap = "language_model.layers." + std::to_string(layer) + ".attn";
        add_mxfp8(ap + ".compressor.wkv", {cfg.head_dim, cfg.hidden_size});
        if (cfg.compress_ratio(layer) == 2) {
            add_mxfp8(ap + ".compressor.wgate", {cfg.head_dim, cfg.hidden_size});
        }
        add_bf16(ap + ".compressor.norm.weight", {cfg.head_dim}, 1.0f);
        add_mxfp8(ap + ".indexer.wk", {cfg.index_head_dim, cfg.head_dim});
        add_bf16(ap + ".indexer.k_norm.weight", {cfg.index_head_dim}, 1.0f);
    }

    const rope::LayerInvFreqs rope_freqs(cfg);
    std::vector<Array> x_layers;
    x_layers.reserve(owner_layers.size());
    for (size_t li = 0; li < owner_layers.size(); ++li) {
        x_layers.push_back(synth_array({width, cfg.hidden_size}, mx::bfloat16,
                                       8001u + static_cast<uint32_t>(li), 0.25f));
    }
    mx::eval(x_layers);

    std::vector<int> starts(width);
    for (int i = 0; i < width; ++i) {
        starts[i] = 128 + (i % 2);  // 16 even (128), 16 odd (129)
    }
    const std::vector<int> lengths(static_cast<size_t>(width), 1);

    std::vector<Session> sessions;
    sessions.reserve(width);
    std::vector<Session*> ptrs;
    std::vector<std::array<Ratio2Pending, 4>> initial_pending(width);
    for (int i = 0; i < width; ++i) {
        sessions.emplace_back(cfg);
        ptrs.push_back(&sessions.back());
        for (size_t li = 0; li < owner_layers.size(); ++li) {
            const int layer = owner_layers[li];
            const int oidx = cfg.kv_source_index(layer);
            auto pre_main = mx::zeros({16, sessions.back().global_pools[oidx].main_stride()}, mx::uint8);
            auto pre_idx = mx::zeros({16, sessions.back().global_pools[oidx].index_stride()}, mx::uint8);
            mx::eval({pre_main, pre_idx});
            sessions.back().global_pools[oidx].append_gpu(pre_main, pre_idx);
            if (cfg.compress_ratio(layer) == 2 && (starts[i] % 2) == 1) {
                auto pkv = synth_array({1, cfg.head_dim}, mx::float32,
                                       9000u + static_cast<uint32_t>(i * 7 + li), 0.5f);
                auto psc = synth_array({1, cfg.head_dim}, mx::float32,
                                       9500u + static_cast<uint32_t>(i * 7 + li), 0.5f);
                mx::eval({pkv, psc});
                initial_pending[i][oidx] = {true, starts[i] - 1, pkv, psc};
            }
        }
    }

    auto reset_state = [&] {
        for (int i = 0; i < width; ++i) {
            for (const int layer : owner_layers) {
                const int oidx = cfg.kv_source_index(layer);
                sessions[i].global_pools[oidx].truncate(16);
                sessions[i].ratio2_pending[oidx] = initial_pending[i][oidx];
            }
        }
    };

    auto measure = [&](bool batched) {
        reset_state();
        std::vector<Array> roots;
        roots.reserve(width * 10);
        mx::synchronize();
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t li = 0; li < owner_layers.size(); ++li) {
            const int layer = owner_layers[li];
            const std::string ap = "language_model.layers." + std::to_string(layer) + ".attn";
            append_owner_projection_cohort(x_layers[li], starts, lengths, layer, ptrs, weights, ap,
                                           true, rope_freqs.for_ratio(cfg.compress_ratio(layer)),
                                           nullptr, batched);
        }
        for (int i = 0; i < width; ++i) {
            for (const int layer : owner_layers) {
                const int oidx = cfg.kv_source_index(layer);
                const auto* slab = sessions[i].global_pools[oidx].page_ptr(0);
                roots.push_back(slab->main_bytes);
                roots.push_back(slab->index_bytes);
                if (sessions[i].ratio2_pending[oidx].has_pending) {
                    roots.push_back(*sessions[i].ratio2_pending[oidx].kv_f32);
                    roots.push_back(*sessions[i].ratio2_pending[oidx].score_f32);
                }
            }
        }
        mx::eval(roots);
        mx::synchronize();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };

    for (int w = 0; w < 3; ++w) {
        measure(false);
        measure(true);
    }
    constexpr int pairs = 10;
    std::array<double, pairs> stock_ms{}, batch_ms{};
    for (int i = 0; i < pairs; ++i) {
        const bool ab = (i % 2) == 0;
        if (ab) {
            stock_ms[i] = measure(false);
            batch_ms[i] = measure(true);
        } else {
            batch_ms[i] = measure(true);
            stock_ms[i] = measure(false);
        }
        std::printf("kv_append W=32 R=80 %s sample=%d stock=%.4f batched=%.4f ms/step\n",
                    ab ? "AB" : "BA", i + 1, stock_ms[i], batch_ms[i]);
    }
    std::sort(stock_ms.begin(), stock_ms.end());
    std::sort(batch_ms.begin(), batch_ms.end());
    const double stock_med = (stock_ms[4] + stock_ms[5]) * 0.5;
    const double batch_med = (batch_ms[4] + batch_ms[5]) * 0.5;
    std::printf("kv_append W=32 R=80 median stock=%.4f batched=%.4f delta=%.4f (%.2f%%) ms/step\n",
                stock_med, batch_med, stock_med - batch_med, (stock_med - batch_med) / stock_med * 100.0);
}

void test_single_row_indexer_topk_batching_zero_ulp() {
    auto cfg = Config::mini_4();
    cfg.engram_layers.clear();
    auto model = build_mini_model(cfg, 6079u);
    const SnapshotIdentity identity{6079u, config_digest(cfg), vf::precision::exact, kSnapshotVersion};
    const uint64_t source_layers = static_cast<uint64_t>(cfg.index_sources.size());

    auto make_snapshots = [&](const std::vector<int>& lengths) {
        std::vector<std::vector<std::vector<uint8_t>>> blocks(lengths.size());
        std::vector<std::vector<uint8_t>> anchors(lengths.size());
        for (size_t i = 0; i < lengths.size(); ++i) {
            Session s(cfg);
            std::vector<Session*> single{&s};
            std::vector<Array> logits;
            std::vector<int32_t> prompt(static_cast<size_t>(lengths[i]));
            std::iota(prompt.begin(), prompt.end(), 17 + static_cast<int>(i) * 19);
            forward_prefill_cohort(model, single, {{prompt, {}, true, false}}, nullptr,
                                   vf::precision::exact, false, logits);
            blocks[i] = export_blocks(s, identity);
            anchors[i] = export_anchor(s, identity);
        }
        return std::pair{std::move(blocks), std::move(anchors)};
    };

    auto run_case = [&](const std::string& label,
                        const std::vector<int>& unique_lengths,
                        const std::vector<size_t>& lane_length_idx,
                        uint64_t expected_calls,
                        uint64_t expected_batched_calls,
                        uint64_t expected_batched_rows,
                        uint64_t expected_total_rows,
                        bool test_transactions) {
        const int width = static_cast<int>(lane_length_idx.size());
        auto [blocks, anchors] = make_snapshots(unique_lengths);
        std::vector<Session> serial, cohort;
        serial.reserve(static_cast<size_t>(width));
        cohort.reserve(static_cast<size_t>(width));
        std::vector<Session*> lanes;
        lanes.reserve(static_cast<size_t>(width));
        std::vector<uint64_t> serial_turn, cohort_turn, serial_step, cohort_step;
        for (int i = 0; i < width; ++i) {
            const size_t idx = lane_length_idx[static_cast<size_t>(i)];
            serial.emplace_back(cfg);
            cohort.emplace_back(cfg);
            import_snapshot(serial.back(), blocks[idx], anchors[idx], identity);
            import_snapshot(cohort.back(), blocks[idx], anchors[idx], identity);
            lanes.push_back(&cohort.back());
            if (test_transactions) {
                serial_turn.push_back(serial.back().save_turn_mark());
                cohort_turn.push_back(cohort.back().save_turn_mark());
                serial_step.push_back(serial.back().save_step_mark());
                cohort_step.push_back(cohort.back().save_step_mark());
            }
        }

        auto step_and_verify = [&](int token_base, vf::precision::Plan plan, bool check_counts) {
            std::vector<int32_t> tokens(static_cast<size_t>(width));
            for (int i = 0; i < width; ++i) tokens[static_cast<size_t>(i)] = (token_base + i * 11) % cfg.vocab_size;

            g_select_topk_stats = {};
            Array got(0.0f);
            forward_decode_batch(model, lanes, tokens, nullptr, nullptr, plan, got);
            const auto batch_stats = g_select_topk_stats;
            if (check_counts) {
                require_true(batch_stats.calls == expected_calls,
                             label + " select_topk_gpu calls=" + std::to_string(batch_stats.calls) +
                             " expected=" + std::to_string(expected_calls));
                require_true(batch_stats.batched_calls == expected_batched_calls,
                             label + " batched_calls=" + std::to_string(batch_stats.batched_calls) +
                             " expected=" + std::to_string(expected_batched_calls));
                require_true(batch_stats.batched_rows == expected_batched_rows,
                             label + " batched_rows=" + std::to_string(batch_stats.batched_rows) +
                             " expected=" + std::to_string(expected_batched_rows));
                require_true(batch_stats.rows == expected_total_rows,
                             label + " total_rows=" + std::to_string(batch_stats.rows) +
                             " expected=" + std::to_string(expected_total_rows));
            }

            for (int i = 0; i < width; ++i) {
                Array expected(0.0f);
                std::vector<Session*> single{&serial[static_cast<size_t>(i)]};
                forward_decode_batch(model, single, {tokens[static_cast<size_t>(i)]}, nullptr, nullptr, plan, expected);
                const auto row = mx::slice(got, {i, 0}, {i + 1, cfg.vocab_size});
                require_true(compare_exact_f32(expected, row, label + " lane " + std::to_string(i)).equal,
                             label + " logits diverged from serial");
            }
        };

        step_and_verify(41, vf::precision::exact, true);
        if (test_transactions) {
            for (int i = 0; i < width; ++i) {
                serial[static_cast<size_t>(i)].rollback_step(serial_step[static_cast<size_t>(i)]);
                cohort[static_cast<size_t>(i)].rollback_step(cohort_step[static_cast<size_t>(i)]);
                require_true(export_anchor(cohort[static_cast<size_t>(i)], identity) ==
                                 export_anchor(serial[static_cast<size_t>(i)], identity),
                             label + " anchor diverged after step rollback");
            }
            step_and_verify(73, vf::precision::c_ds41_prefill, true);
            for (int i = 0; i < width; ++i) {
                serial[static_cast<size_t>(i)].commit_step(serial_step[static_cast<size_t>(i)]);
                cohort[static_cast<size_t>(i)].commit_step(cohort_step[static_cast<size_t>(i)]);
                serial[static_cast<size_t>(i)].rollback_turn(serial_turn[static_cast<size_t>(i)]);
                cohort[static_cast<size_t>(i)].rollback_turn(cohort_turn[static_cast<size_t>(i)]);
                require_true(export_anchor(cohort[static_cast<size_t>(i)], identity) ==
                                 export_anchor(serial[static_cast<size_t>(i)], identity),
                             label + " anchor diverged after turn rollback");
            }
            step_and_verify(97, vf::precision::exact, true);
            for (int i = 0; i < width; ++i) {
                serial[static_cast<size_t>(i)].commit_turn(serial_turn[static_cast<size_t>(i)]);
                cohort[static_cast<size_t>(i)].commit_turn(cohort_turn[static_cast<size_t>(i)]);
            }
        }
        std::printf("[single-row topk batch] %s 0-ULP (calls=%llu batched=%llu/%llu rows)\n",
                    label.c_str(),
                    static_cast<unsigned long long>(expected_calls),
                    static_cast<unsigned long long>(expected_batched_rows),
                    static_cast<unsigned long long>(expected_total_rows));
    };

    // 1. W=32 same-length decode (V > topk on all 3 index source layers): 96 -> 3 calls.
    run_case("W=32 same-len V>topk", {30}, std::vector<size_t>(32, 0),
             source_layers, source_layers, 32 * source_layers, 32 * source_layers, true);

    // 2. W=32 same-length decode (V <= topk boundary on all 3 index source layers): 96 -> 3 calls.
    run_case("W=32 same-len V<=topk", {4}, std::vector<size_t>(32, 0),
             source_layers, source_layers, 32 * source_layers, 32 * source_layers, false);

    // 3. W=32 mixed-length decode: 16x len=26 + 12x len=18 + 4 distinct lengths (1, 5, 11, 23)
    // spanning both V <= topk and V > topk, with distinct max_vis_len per group on every source layer.
    std::vector<size_t> mixed_idx;
    mixed_idx.reserve(32);
    for (int i = 0; i < 16; ++i) mixed_idx.push_back(0);
    for (int i = 0; i < 12; ++i) mixed_idx.push_back(1);
    mixed_idx.push_back(2);
    mixed_idx.push_back(3);
    mixed_idx.push_back(4);
    mixed_idx.push_back(5);
    run_case("W=32 mixed 16+12+4", {26, 18, 1, 5, 11, 23}, mixed_idx,
             6 * source_layers, 2 * source_layers, 28 * source_layers, 32 * source_layers, true);
}

void test_compact_candidate_cone() {
    constexpr int rows = 32771;
    constexpr int heads = 32;
    constexpr int dim = 128;
    constexpr int gs = 32;
    constexpr int widths = 4;
    constexpr int k = 512;
    constexpr int blocks = (rows + 7) / 8;
    std::vector<int32_t> unsorted;
    for (int r = 0; r < widths; ++r) {
        for (int j = 2047; j >= 0; --j) {
            unsorted.push_back(2 * j + r % 2 + 1);
        }
    }
    auto query_blocks = mx::sort(Array(unsorted.data(), {widths, 2048}, mx::int32), -1);
    auto block_scores = mx::zeros({widths, blocks}, mx::float32);
    auto mask = pack_candidate_bitmask_gpu(query_blocks, block_scores, blocks);
    auto keys = synth_array({rows, dim}, mx::bfloat16, 811u, 0.7f);
    auto packed = quant::pack_fp4_ue8m0_gpu(keys, gs);
    for (bool tied : {false, true}) {
        auto iq = tied ? mx::zeros({widths, heads, dim}, mx::bfloat16)
                       : synth_array({widths, heads, dim}, mx::bfloat16, 812u, 0.7f);
        auto iw = synth_array({widths, heads}, mx::bfloat16, 813u, 0.7f);
        auto got = select_cone_index_gpu(iq, iw, packed, query_blocks, mask, rows - widths, 1, gs, k);
        for (int r = 0; r < widths; ++r) {
            const int visible = rows - widths + r + 1;
            auto iq_r = mx::slice(iq, {r, 0, 0}, {r + 1, heads, dim});
            auto iw_r = mx::slice(iw, {r, 0}, {r + 1, heads});
            auto packed_r = mx::slice(packed, {0, 0}, {visible, packed.shape(1)});
            auto mask_r = mx::slice(mask, {r, 0}, {r + 1, mask.shape(1)});
            auto [scores, sort_keys] = indexer_score_and_keys_gpu(
                iq_r, iw_r, packed_r, mask_r, visible - 1, 1, 8, mask.shape(1), true, gs);
            auto expected = select_topk_gpu(scores, sort_keys, k);
            auto actual = mx::slice(got, {r, 0}, {r + 1, k});
            require_true(mx::array_equal(expected, actual).item<bool>(),
                         "compact candidate selection differs from the masked global selector");
            if (tied) {
                auto exact = mx::contiguous(actual);
                mx::eval(exact);
                for (int i = 0; i < k; ++i) {
                    const int want = (2 * (i / 8) + r % 2 + 1) * 8 + i % 8;
                    require_true(exact.data<int32_t>()[i] == want, "tied candidates must prefer lower global IDs");
                }
            }
        }
    }
    require_true(!use_compact_cone(Config::checkpoint(40), 16384), "full cone must avoid gather");
    require_true(use_compact_cone(Config::checkpoint(40), 16385), "long cone must gather");
    std::puts("[candidate cone] masked full vs compact, four rows and global ties, exact");
}

void test_prefill_compact_candidate_cone() {
    const Config cfg = Config::checkpoint(40);
    constexpr int queries = 1025;
    constexpr int visible = 65539;
    constexpr int source = 20;
    constexpr int consumer = 24;
    const int start = visible - queries;
    const int heads = cfg.index_n_heads;
    const int dim = cfg.index_head_dim;
    const int gs = cfg.index_k_group_size;
    auto iq = quant::fp4_ue8m0_bf16_gpu(synth_array({queries, heads, dim}, mx::bfloat16, 814u, 0.7f), gs);
    auto iw = synth_array({queries, heads}, mx::bfloat16, 815u, 0.7f);
    if (!indexer_nax_route(iq.dtype(), heads, dim, gs)) return;

    Session session(cfg);
    auto& pool = session.global_pools[static_cast<size_t>(cfg.kv_source_index(source))];
    auto packed = quant::pack_fp4_ue8m0_gpu(synth_array({visible, dim}, mx::bfloat16, 816u, 0.7f), gs);
    pool.append_gpu(mx::zeros({visible, cfg.packed_global_kv_bytes_per_row()}, mx::uint8), packed);

    LaneSharedAttn compact;
    attention_select_globals(&iq, &iw, start, queries, source, session, compact, true);
    require_true(compact.cand_blocks && compact.cand_mask &&
                 compact.cand_blocks->shape(0) == queries &&
                 compact.cand_blocks->shape(1) == cfg.candidate_topk_blocks,
                 "candidate source must retain sorted blocks for every prefill row");
    auto stock = compact;
    stock.cand_blocks.reset();
    auto [global, selected, has_global] = attention_select_globals(
        &iq, &iw, start, queries, consumer, session, compact, true);
    auto [stock_global, expected, stock_has_global] = attention_select_globals(
        &iq, &iw, start, queries, consumer, session, stock, true);
    require_true(has_global && stock_has_global && global.shape() == stock_global.shape() &&
                 mx::array_equal(selected, expected).item<bool>(),
                 "multi-row compact selection must match the full masked selector bitwise");

    auto picks = mx::contiguous(selected);
    auto mask = mx::contiguous(*compact.cand_mask);
    mx::eval(picks, mask);
    const int topk = picks.shape(1);
    const int words = mask.shape(1);
    for (int t = 0; t < queries; ++t) {
        for (int k = 0; k < topk; ++k) {
            const int pos = picks.data<int32_t>()[static_cast<size_t>(t) * topk + k];
            if (pos < 0) continue;
            const int block = pos / cfg.candidate_block_size;
            require_true(pos < (start + t + 1) / cfg.compress_ratio(consumer) &&
                         (mask.data<uint32_t>()[static_cast<size_t>(t) * words + block / 32] &
                          (1u << (block % 32))) != 0,
                         "compact prefill selected a future key or a key outside the row's cone");
        }
    }
    std::puts("[candidate cone] compact prefill tail, row-specific candidates and causal frontier exact");

    struct CancellationCase {
        int rows;
        int visible;
        uint64_t full_tiles;
        uint64_t full_rows;
        bool keeps_last_key;
    };
    const std::array cases{
        CancellationCase{21, 65536, 0, 0, true},
        CancellationCase{21, 131072, 0, 0, true},
        CancellationCase{18, 131072, 1, 2, false},
        CancellationCase{1026, 131072, 1, 2, false},
        CancellationCase{16, 65539, 1, 16, false},
        CancellationCase{1025, 65539, 64, 1024, false},
    };
    std::vector<float> cancellation_values(dim, 0.0f);
    cancellation_values[0] = 1.0f;
    cancellation_values[64] = -1.0f;
    cancellation_values[96] = 0x1p-27f;
    const auto cancellation = mx::astype(Array(cancellation_values.data(), {1, dim}), mx::bfloat16);
    std::vector<float> competitor_values(dim, 0.0f);
    competitor_values[96] = 0x1p-28f;
    const auto competitors = mx::broadcast_to(
        mx::astype(Array(competitor_values.data(), {1, dim}), mx::bfloat16), {cfg.index_topk, dim});
    const auto& stats = indexer_shard_stats(true);
    for (const auto& test : cases) {
        const int ratio = cfg.compress_ratio(consumer);
        const int pos = test.visible * ratio - test.rows;
        // The source pins the last visible block, which holds the cancellation key.
        const int key_id = test.visible - 2;
        auto keys = mx::zeros({test.visible, dim}, mx::bfloat16);
        keys = mx::slice_update(keys, competitors, {0, 0}, {cfg.index_topk, dim});
        keys = mx::slice_update(keys, cancellation, {key_id, 0}, {key_id + 1, dim});
        Session fixture(cfg);
        fixture.global_pools[static_cast<size_t>(cfg.kv_source_index(source))].append_gpu(
            mx::zeros({test.visible, cfg.packed_global_kv_bytes_per_row()}, mx::uint8),
            quant::pack_fp4_ue8m0_gpu(keys, gs));
        auto query = mx::ones({test.rows, heads, dim}, mx::bfloat16);
        auto weight = mx::broadcast_to(mx::astype(mx::arange(heads) == 0, mx::bfloat16), {test.rows, heads});
        LaneSharedAttn compact_case;
        attention_select_globals(&query, &weight, pos, test.rows, source, fixture, compact_case, true);
        const std::string label = "compact cancellation Q=" + std::to_string(test.rows) +
                                  " V=" + std::to_string(test.visible);
        require_true(compact_case.cand_blocks && compact_case.cand_mask, label + " missing candidates");
        auto full_case = compact_case;
        full_case.cand_blocks.reset();

        const auto calls_before = stats.calls.load(std::memory_order_relaxed);
        const auto rows_before = stats.rows.load(std::memory_order_relaxed);
        auto [main, got, has_main] = attention_select_globals(
            &query, &weight, pos, test.rows, consumer, fixture, compact_case, true);
        require_true(stats.calls.load(std::memory_order_relaxed) - calls_before == test.full_tiles &&
                     stats.rows.load(std::memory_order_relaxed) - rows_before == test.full_rows,
                     label + " unexpected full selector tiles or rows");
        auto [full_main, want, has_full_main] = attention_select_globals(
            &query, &weight, pos, test.rows, consumer, fixture, full_case, true);
        require_true(has_main && has_full_main && mx::array_equal(got, want).item<bool>(),
                     label + " differs from the full selector");

        // Serial K leaves 2^-27, which displaces one of the 512 competitors. Split K leaves zero.
        auto last = mx::slice(got, {test.rows - 1, 0}, {test.rows, cfg.index_topk});
        require_true(mx::any(last == key_id).item<bool>() == test.keeps_last_key,
                     label + " cancellation key reached the wrong side of the top-k cutoff");
        std::printf("[candidate cone] Q=%d V=%d cancellation exact, full tiles=%llu rows=%llu\n",
                    test.rows, test.visible, static_cast<unsigned long long>(test.full_tiles),
                    static_cast<unsigned long long>(test.full_rows));
    }
}

void test_wide_indexer_scores() {
    constexpr int heads = 32, dim = 128, gs = 32, block = 8, ratio = 2;
    if (!indexer_nax_route(mx::bfloat16, heads, dim, gs)) return;
    for (int visible : {35, 513}) {
        auto packed = quant::pack_fp4_ue8m0_gpu(
            synth_array({visible, dim}, mx::bfloat16, 817u, 0.7f), gs);
        for (int rows : {15, 16, 17, 33, 65}) {
            const int words = (visible + block * 32 - 1) / (block * 32);
            std::vector<uint32_t> mask_bits(static_cast<size_t>(rows) * words);
            for (int q = 0; q < rows; ++q) {
                std::fill_n(mask_bits.data() + static_cast<size_t>(q) * words, words,
                            q % 2 == 0 ? 0xaaaaaaaau : 0x55555555u);
            }
            const Array mask(mask_bits.data(), {rows, words}, mx::uint32);
            const int start = visible * ratio - rows;
            auto iq = quant::fp4_ue8m0_bf16_gpu(
                synth_array({rows, heads, dim}, mx::bfloat16, 818u, 0.7f), gs);
            auto iw = synth_array({rows, heads}, mx::bfloat16, 819u, 0.7f);
            auto got = indexer_score_nax_gpu<true>(iq, iw, packed, mask, 0, visible, start, ratio,
                                                   block, words, true, gs, indexer_nax_split_k(rows, visible), false);
            auto [scores, keys] = indexer_score_and_keys_gpu(
                mx::astype(iq, mx::float32), iw, packed, mask, start, ratio, block, words, true, gs);
            require_true(mx::array_equal(mx::view(got[0], mx::uint32), mx::view(scores, mx::uint32)).item<bool>() &&
                         mx::array_equal(got[1], keys).item<bool>(),
                         "NAX indexer query tails and causal masks must match scalar score and key bits");
        }
    }
    std::puts("[wide indexer] split and non-split query tails match scalar score and key bits");
}

void test_shared_indexer_scores() {
    constexpr const char* control = "VESPERFORGE_DSV41_INDEXER_NAX";
    const char* initial = std::getenv(control);
    const std::optional<std::string> original = initial ? std::optional<std::string>{initial} : std::nullopt;
    const auto restore_control = [&] {
        if (original) setenv(control, original->c_str(), 1);
        else unsetenv(control);
    };
    constexpr int heads = 32;
    constexpr int dim = 128;
    constexpr int gs = 32;
    constexpr int topk = 512;
    constexpr int ratio = 2;
    for (const int width : {517, 16385, 16513, 100013}) {
        const Array mask = mx::zeros({1, 1}, mx::uint32);
        auto k = synth_array({width, dim}, mx::bfloat16, 991u, 0.7f);
        if (width == 517) {
            auto ids = mx::arange(width);
            auto major = mx::ones({width, 96}, mx::bfloat16);
            auto minor = mx::where(ids < 256, Array(0.03125f), Array(0.015625f));
            minor = mx::where(ids < 516, minor, Array(0.0f));
            minor = mx::broadcast_to(mx::reshape(mx::astype(minor, mx::bfloat16), {width, 1}),
                                     {width, 32});
            k = mx::concatenate({major, minor}, 1);
            // This last key exposes the difference between split and serial accumulation.
            std::array<float, dim> cancellation{};
            cancellation[0] = 1.0f;
            cancellation[64] = -1.0f;
            cancellation[96] = 0x1p-27f;
            auto tail = mx::astype(Array(cancellation.data(), {1, dim}), mx::bfloat16);
            k = mx::slice_update(k, tail, {width - 1, 0}, {width, dim});
        }
        auto packed = quant::pack_fp4_ue8m0_gpu(k, gs);
        auto pre_k = dequant_index_k_bf16_gpu(packed, dim, gs);
        mx::eval(packed, pre_k);
        const std::vector<int> row_counts = mx::metal::is_nax_available()
            ? std::vector<int>{1, 2, 4, 6, 12, 16}
            : std::vector<int>{1, 2, 3, 4, 5, 6};
        for (const int rows : row_counts) {
            const int start = width * ratio - rows;
            auto q = quant::fp4_ue8m0_bf16_gpu(
                synth_array({rows, heads, dim}, mx::bfloat16, 993u, 0.7f), gs);
            auto iw = synth_array({rows, heads}, mx::bfloat16, 994u, 0.7f);
            if (width == 517) {
                q = mx::ones({rows, heads, dim}, mx::bfloat16);
                iw = mx::broadcast_to(mx::astype(mx::arange(heads) == 0, mx::bfloat16), {rows, heads});
            }
            auto [scores, keys] = mx::metal::is_nax_available()
                ? indexer_shared_nax_scores_gpu(q, iw, packed, start, ratio, gs)
                : indexer_shared_simd_scores_gpu(q, iw, pre_k, start, ratio);
            setenv(control, "0", 1);
            for (int r = 0; r < rows; ++r) {
                const int vis = (start + r + 1) / ratio;
                auto qr = mx::slice(q, {r, 0, 0}, {r + 1, heads, dim});
                auto wr = mx::slice(iw, {r, 0}, {r + 1, heads});
                auto packed_r = mx::slice(packed, {0, 0}, {vis, packed.shape(1)});
                auto pre_r = mx::slice(pre_k, {0, 0}, {vis, dim});
                auto [want_s, want_k] = indexer_score_and_keys_gpu(
                    qr, wr, packed_r, mask, start + r, ratio, 1, 1, false, gs, &pre_r);
                auto got_s = mx::slice(scores, {r, 0}, {r + 1, vis});
                auto got_k = mx::slice(keys, {r, 0}, {r + 1, vis});
                require_true(mx::array_equal(mx::view(mx::contiguous(got_s), mx::uint32),
                                             mx::view(want_s, mx::uint32)).item<bool>(),
                             "shared indexer scores must match one-row MLX scores at 0-ULP");
                require_true(mx::array_equal(got_k, want_k).item<bool>(),
                             "shared indexer sort keys must match one-row MLX keys");
                auto picks = select_topk_gpu(got_s, got_k, topk);
                require_true(mx::array_equal(picks, select_topk_gpu(want_s, want_k, topk)).item<bool>(),
                             "shared indexer top-k must match one-row MLX picks");
                if (width == 517) {
                    const int expected_k = std::min(topk, vis);
                    require_true(mx::array_equal(picks, mx::reshape(mx::arange(expected_k), {1, expected_k})).item<bool>(),
                                 "shared indexer must prefer lower IDs at a tied top-k boundary");
                    if (vis == width) {
                        const float tail = mx::slice(got_s, {0, vis - 1}, {1, vis}).item<float>();
                        const float expected = mx::metal::is_nax_available() ? 0.0f : 0x1p-27f;
                        require_true(tail == expected, "indexer must preserve the reference split order");
                    }
                }
            }
            restore_control();
        }
    }
    std::puts("[shared indexer] scores, keys and top-512 exact for 1 to 16 rows");
}

void test_sharded_indexer_topk() {
    constexpr int topk = 512;
    constexpr int stride = 1024;
    constexpr float negative_nan = std::bit_cast<float>(0xffc00000u);
    const auto make_parts = [&](int rows, int width, int shard_width, int pattern) {
        IndexerScoreShards parts;
        for (int start = 0; start < width; start += shard_width) {
            const int n = std::min(shard_width, width - start);
            std::vector<float> scores;
            std::vector<uint64_t> keys;
            for (int row = 0; row < rows; ++row) {
                for (int pos = 0; pos < n; ++pos) {
                    const int id = start + pos;
                    float score = 0.0f;
                    if (pattern == 1) {
                        score = id % 257 == 0 ? 1.0f : -std::numeric_limits<float>::infinity();
                    } else if (pattern == 2) {
                        score = static_cast<float>((37 * id + 7 * row) % 127 - 63) / 16.0f;
                        if (id % 7 == 0) score = -0.0f;
                        if (id % 13 == 0) score = -std::numeric_limits<float>::infinity();
                        if (id % 379 == 0) score = std::numeric_limits<float>::infinity();
                        if (id % 907 == 0) score = std::numeric_limits<float>::quiet_NaN();
                        if (id % 911 == 0) score = negative_nan;
                    } else if (pattern == 3) {
                        const int valid = row == 0 ? topk - 7 : topk + 7;
                        score = row == 0 || id % 2 == 0 ? negative_nan
                                                       : -std::numeric_limits<float>::infinity();
                        if (id < valid) score = 1.0f;
                    }
                    const auto bits = std::bit_cast<uint32_t>(score == 0.0f ? 0.0f : score);
                    const auto ordered = bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
                    scores.push_back(score);
                    keys.push_back((uint64_t(~ordered) << 32) | uint32_t(id));
                }
            }
            parts.scores.emplace_back(scores.data(), mx::Shape{rows, n}, mx::float32);
            parts.keys.emplace_back(keys.data(), mx::Shape{rows, n}, mx::uint64);
        }
        return parts;
    };
    const auto stock = [&](const IndexerScoreShards& parts) {
        return select_topk_gpu(mx::concatenate(parts.scores, 1), mx::concatenate(parts.keys, 1), topk);
    };
    const auto same = [](const Array& a, const Array& b) { return mx::array_equal(a, b).item<bool>(); };
    for (int rows : {1, 16, 63, 64, 65}) {
        const int chunk = indexer_shard_width(rows);
        for (int width : {255, 256, 8191, 8192, 8193, 16383, 16384, 16385, 65535, 65536, 65537}) {
            for (int pattern : {0, 1, 2}) {
                const auto parts = make_parts(rows, width, chunk, pattern);
                if (parts.keys.size() > 1) {
                    require_true(same(stock(parts), select_indexer_shards(parts.keys, topk)),
                                 "sharded Indexer changed selected positions");
                }
            }
        }
        require_true(!use_sharded_indexer(rows, 65536, topk) &&
                     use_sharded_indexer(rows, 65537, topk) == (rows <= 16),
                     "sharded Indexer must use the long visibility and query tile");
    }

    // u32 shard keys hold the score rank and the shard position. The selector restores the
    // full key, also past 16 shards where the groups merge twice.
    const auto narrow = [](const IndexerScoreShards& parts) {
        std::vector<Array> keys;
        for (const auto& shard : parts.keys) {
            auto wide = mx::contiguous(shard);
            mx::eval(wide);
            const auto* data = wide.data<uint64_t>();
            const int n = shard.shape(1);
            std::vector<uint32_t> out(wide.size());
            for (size_t i = 0; i < out.size(); ++i) {
                out[i] = static_cast<uint32_t>((data[i] >> 48) << 16) | static_cast<uint32_t>(i % n);
            }
            keys.emplace_back(out.data(), shard.shape(), mx::uint32);
        }
        return keys;
    };
    for (int rows : {1, 16}) {
        const int chunk = indexer_shard_width(rows);
        for (int width : {65537, 131072, 524288}) {
            for (int pattern : {0, 1, 2}) {
                const auto parts = make_parts(rows, width, chunk, pattern);
                const auto wide = select_indexer_shards(parts.keys, topk);
                require_true(same(stock(parts), wide) && same(wide, select_indexer_shards(narrow(parts), topk)),
                             "u32 shard keys changed selected positions");
            }
        }
    }

    // Every full shard runs radix, including buffers 9 through 15.
    // The next group still contributes to the global result.
    for (int width : {17 * stride, 17 * stride + 1}) {
        const auto many = make_parts(4, width, stride, 2);
        require_true(same(stock(many), select_indexer_shards(many.keys, topk)), "group merge lost a key");
    }
    auto tied = make_parts(1, 2 * stride + 1, stride, 0);
    const auto tie_ref = stock(tied);
    const auto& first = tied.keys.front();
    tied.keys.front() = mx::concatenate({mx::slice(first, {0, 0}, {1, topk - 1}),
                                        mx::slice(first, {0, topk}, {1, topk + 1}),
                                        mx::slice(first, {0, topk - 1}, {1, topk}),
                                        mx::slice(first, {0, topk + 1}, {1, stride})}, 1);
    require_true(!same(tie_ref, select_indexer_shards(tied.keys, topk)),
                 "radix tie cutoff accepted a higher ID before the lower ID");
    const auto masked = make_parts(1, 2 * stride + 1, stride, 1);
    const auto picks = select_indexer_shards(masked.keys, topk);
    require_true(same(stock(masked), picks) && !same(picks, mx::sort(picks, -1)),
                 "moving invalid positions before sorting escaped parity");
    const auto ragged = make_parts(2, 2 * stride + 1, stride, 3);
    const auto ragged_picks = select_indexer_shards(ragged.keys, topk);
    const auto valid_counts = mx::sum(mx::astype(mx::greater_equal(ragged_picks, Array(0, mx::int32)),
                                                mx::int32), -1);
    require_true(same(stock(ragged), ragged_picks) &&
                 same(valid_counts, Array({topk - 7, topk}, {2}, mx::int32)),
                 "sharded Indexer changed negative NaN or mixed row validity");
    std::puts("[sharded indexer] boundaries, ties, invalid positions and grouped merge exact");
}

void test_sharded_indexer_prefill() {
    constexpr int index_heads = 2, attn_heads = 16, index_dim = 128, head_dim = 512;
    constexpr int stride = 4096, ratio = 2, window = 16, sgs = 32, ggs = 16;
    const auto cfg = Config::checkpoint(40);
    const auto same = [](const Array& a, const Array& b) { return mx::array_equal(a, b).item<bool>(); };
    for (const int rows : {16, 64}) {
        const int chunk = indexer_shard_width(rows);
        const std::array widths = rows == 16 ? std::array{65535, 65536, 65537}
                                            : std::array{24575, 24576, 24577};
        for (const int width : widths) {
            const int start = width * ratio - rows;
            auto iq = synth_array({rows, index_heads, index_dim}, mx::bfloat16, 9919u, 0.7f);
            auto iw = synth_array({rows, index_heads}, mx::bfloat16, 9920u, 0.7f);
            auto packed = quant::pack_fp4_ue8m0_gpu(
                synth_array({width, index_dim}, mx::bfloat16, 9921u, 0.7f), cfg.index_k_group_size);
            auto global = quant::pack_fp4_e4m3_gpu(
                synth_array({width, head_dim}, mx::bfloat16, 9922u, 0.7f), ggs);
            PagedGlobalPool pool(ratio, stride, global.shape(1), packed.shape(1), width);
            pool.append_gpu(global, packed);
            const auto state = pool.page_ptr(0);
            auto pk = pool.index_view(width);
            auto pre = dequant_index_k_bf16_gpu(pk, index_dim, cfg.index_k_group_size);
            const int block = cfg.candidate_block_size;
            const int blocks = (width + block - 1) / block;
            auto no_mask = mx::zeros({1, 1}, mx::uint32);
            auto [score, key] = indexer_score_and_keys_gpu(
                iq, iw, pk, no_mask, start, ratio, block, 1, false, cfg.index_k_group_size, &pre);
            auto parts = indexer_score_bf16_shards(
                mx::reshape(mx::contiguous(iq), {rows * index_heads, index_dim}), iw, pk, no_mask,
                rows, index_heads, index_dim, chunk, start, ratio, block, 1, false, cfg.index_k_group_size, &pre);
            auto joined_score = mx::concatenate(parts.scores, 1);
            require_true(same(mx::view(score, mx::uint32), mx::view(joined_score, mx::uint32)) &&
                         same(key, mx::concatenate(parts.keys, 1)), "sharding changed Indexer scores or keys");

            const auto mask_from = [&](const Array& scores) {
                auto [bs, bk] = block_scores_and_keys_gpu(scores, start, ratio, block);
                constexpr int keep = 67;
                auto ids = mx::astype(mx::slice(mx::argpartition(bk, keep, -1), {0, 0}, {rows, keep}), mx::int32);
                return pack_candidate_bitmask_gpu(ids, bs, blocks);
            };
            const auto mask = mask_from(score);
            require_true(same(mask, mask_from(joined_score)), "sharding changed the candidate block mask");

            auto q = synth_array({rows, attn_heads, head_dim}, mx::bfloat16, 9923u, 0.7f);
            auto swa = quant::pack_fp8_ue8m0_gpu(
                synth_array({rows + window - 1, head_dim}, mx::bfloat16, 9924u, 0.7f), sgs);
            auto sink = synth_array({attn_heads}, mx::float32, 9925u, 0.7f);
            const auto attend = [&](const Array& ids) {
                return sparse_attn_gpu(q, swa, pool.main_view(width), ids, sink, start, window, 0,
                                       start - window + 1, start - window + 1, false, true, sgs, ggs);
            };
            for (bool masked : {false, true}) {
                const auto& cm = masked ? mask : no_mask;
                const auto& stats = indexer_shard_stats(masked);
                const auto prior_calls = stats.calls.load(std::memory_order_relaxed);
                const auto prior_rows = stats.rows.load(std::memory_order_relaxed);
                auto old_ids = select_indexer_tile(iq, iw, pk, cm, start, ratio, cfg, masked, &pre, false);
                auto new_ids = select_indexer_tile(iq, iw, pk, cm, start, ratio, cfg, masked, &pre, true);
                const bool routed = rows == 16 && width > 65536;
                require_true(stats.calls.load(std::memory_order_relaxed) == prior_calls + (routed ? 1 : 0) &&
                             stats.rows.load(std::memory_order_relaxed) == prior_rows + (routed ? rows : 0),
                             "Indexer threshold selected the wrong route");
                require_true(same(old_ids, new_ids), "sharded Indexer changed final IDs");

                auto flat = mx::reshape(mx::contiguous(iq), {rows * index_heads, index_dim});
                auto only_keys = indexer_score_bf16_shards<false>(
                    flat, iw, pk, cm, rows, index_heads, index_dim, chunk, start, ratio, block,
                    cm.shape(1), masked, cfg.index_k_group_size, &pre);
                auto actual = mx::contiguous(mx::concatenate(only_keys.keys, 1));
                auto [ref_score, ref_key] = indexer_score_and_keys_gpu(
                    iq, iw, pk, cm, start, ratio, block, cm.shape(1), masked, cfg.index_k_group_size, &pre);
                require_true(only_keys.scores.empty() && same(ref_key, actual) &&
                             same(old_ids, select_topk_gpu(ref_score, ref_key, cfg.index_topk)),
                             "key only scorer changed the keys or stock selection");
                mx::eval(actual);
                const auto* key_data = actual.data<uint64_t>();
                require_true(std::all_of(key_data, key_data + actual.size(), [](uint64_t key) {
                    const auto trailing_rank = (key >> 32) & 0xffffu;
                    return trailing_rank == 0 || trailing_rank == 0xffffu;
                }), "Indexer score key does not embed BF16");
                require_true(compare_exact_bf16(attend(old_ids), attend(new_ids), "sharded Indexer sparse output").equal,
                             "sharded Indexer changed sparse attention output");
            }
            require_true(pool.length() == width && pool.page_ptr(0) == state &&
                         same(pool.main_view(width), global) && same(pool.index_view(width), packed),
                         "sharded Indexer changed the packed KV state");
        }
    }
    std::puts("[sharded indexer] threshold, score bits, masks, sparse output and KV state exact");
}

void test_sharded_indexer_cone_replay() {
    constexpr int start = 131072, rows = 16;
    constexpr const char* control = "VESPERFORGE_DSV41_STOCK_INDEXER";
    struct RestoreStockControl {
        const char* name;
        std::optional<std::string> original;
        ~RestoreStockControl() {
            if (original) setenv(name, original->c_str(), 1);
            else unsetenv(name);
        }
    };
    const char* original = std::getenv(control);
    const RestoreStockControl restore{control, original ? std::optional<std::string>{original} : std::nullopt};
    auto cfg = Config::mini_4();
    cfg.max_position_embeddings = start + cfg.prefill_chunk_rows;
    cfg.global_page_rows = 4096;
    const auto model = build_mini_model(cfg, 9926u);

    // Seed a valid prefix without running the first 128 Ki tokens through the trunk.
    Session stock(cfg), cone(cfg);
    for (size_t i = 0; i < cfg.kv_sources.size(); ++i) {
        const int count = start / stock.global_pools[i].ratio();
        auto main = quant::pack_fp4_e4m3_gpu(synth_array({count, cfg.head_dim}, mx::bfloat16, 9927u, 0.5f),
                                           cfg.global_kv_group_size);
        auto index = quant::pack_fp4_ue8m0_gpu(synth_array({count, cfg.index_head_dim}, mx::bfloat16, 9928u, 0.5f),
                                             cfg.index_k_group_size);
        mx::eval({main, index});
        stock.global_pools[i].append_gpu(main, index);
        cone.global_pools[i].append_gpu(main, index);
    }
    auto swa = quant::pack_fp8_ue8m0_gpu(
        synth_array({cfg.window_size, cfg.head_dim}, mx::bfloat16, 9929u, 0.5f), cfg.swa_main_group_size);
    for (auto* session : {&stock, &cone}) {
        session->cursor = start;
        for (auto& ring : session->swa_rings) ring.write_rows_gpu(start - cfg.window_size, swa);
    }

    const std::vector<PrefillSegment> segments{{.tokens = std::vector<int32_t>(rows, 7),
                                                .is_image = {}, .flush_cone = false, .emit_logits = false}};
    const auto prefill = [&](Session& session, bool deferred) {
        const vf::precision::Scope scope({.phase = vf::precision::Phase::prefill});
        std::vector<Session*> lanes{&session};
        std::vector<Array> logits;
        forward_prefill_cohort(model, lanes, segments, nullptr, vf::precision::exact, deferred, logits);
    };
    const auto counters = [] {
        const auto& lower = indexer_shard_stats(false);
        const auto& upper = indexer_shard_stats(true);
        return std::array{lower.calls.load(std::memory_order_relaxed), lower.rows.load(std::memory_order_relaxed),
                          upper.calls.load(std::memory_order_relaxed), upper.rows.load(std::memory_order_relaxed)};
    };
    require_true(setenv(control, "1", 1) == 0, "could not select stock Indexer");
    const auto before = counters();
    prefill(stock, false);
    require_true(counters() == before, "stock prefill used a sharded Indexer");
    require_true(unsetenv(control) == 0, "could not select sharded Indexer");
    prefill(cone, true);
    const auto deferred = counters();
    require_true(cone_cohort_id(cone) != 0 &&
                 deferred == std::array{before[0] + 1, before[1] + rows, before[2], before[3]},
                 "prefill did not shard only the lower Indexer before replay");
    require_true(setenv(control, "1", 1) == 0, "could not select stock Indexer for the caller");
    {
        const vf::precision::Scope scope({.phase = vf::precision::Phase::decode});
        flush_cone_tail(model, cone, vf::precision::exact);
    }
    require_true(cone_cohort_id(cone) == 0 &&
                 counters() == std::array{deferred[0], deferred[1], deferred[2] + 1, deferred[3] + rows},
                 "deferred Cone changed the Indexer route on flush");
    require_true(stock.cursor == cone.cursor && cone.cursor == start + rows, "Cone changed the prefill cursor");
    for (int layer = 0; layer < cfg.num_layers; ++layer) {
        require_true(mx::array_equal(stock.swa_rings[layer].ring_array(), cone.swa_rings[layer].ring_array()).item<bool>(),
                     "deferred sharded Indexer changed a SWA ring");
    }
    std::puts("[sharded indexer] prefill and deferred Cone replay use the latched route");
}

void test_profile_expert_counts() {
    std::array<uint64_t, 6> seen{};
    const std::array<uint32_t, 9> ids{0, 0, 63, 64, 65, 65, 383, 384, UINT32_MAX};
    require_true(count_unique_experts(ids, seen) == 5, "profile must count unique IDs across rows and words");
    require_true(count_unique_experts(ids, {}) == 0, "an empty expert bank must count zero");
    require_true(count_unique_experts({}, seen) == 0, "an empty routing result must count zero");
    require_true(count_unique_experts(ids, seen) == 5, "profile must clear expert IDs between layers");
    std::puts("[profile] unique expert counts");
}

// The per-lane router before fusion: each lane projects its rows and routes them with the
// stock MLX graph, then the lanes are concatenated.
GateSelection stock_gate_cohort(const Array& x, const std::vector<int>& lane_lengths,
                                const std::vector<const std::vector<uint8_t>*>& lane_image_masks,
                                const Weights& weights, const std::string& gate_prefix, const Config& cfg,
                                bool exact_lanes) {
    std::vector<Array> idx_parts;
    std::vector<Array> w_parts;
    int offset = 0;
    for (size_t i = 0; i < lane_lengths.size(); ++i) {
        const int len = lane_lengths[i];
        if (len <= 0) continue;
        auto x_lane = lane_lengths.size() == 1 ? x : mx::slice(x, {offset, 0}, {offset + len, x.shape(1)});
        auto logits = linear_f32_quant_aware(x_lane, weights, gate_prefix, exact_lanes);
        std::vector<uint8_t> rows;
        const auto* mask = lane_image_masks[i];
        if (mask != nullptr && !mask->empty()) {
            rows.assign(static_cast<size_t>(len), 0);
            for (int t = 0; t < len && t < static_cast<int>(mask->size()); ++t) {
                rows[static_cast<size_t>(t)] = (*mask)[static_cast<size_t>(t)] != 0;
            }
        }
        auto sel = moe_route_stock(logits, rows, weights, gate_prefix, cfg);
        idx_parts.push_back(std::move(sel.indices));
        w_parts.push_back(std::move(sel.weights));
        offset += len;
    }
    return {idx_parts.size() == 1 ? idx_parts[0] : mx::concatenate(idx_parts, 0),
            w_parts.size() == 1 ? w_parts[0] : mx::concatenate(w_parts, 0)};
}

void require_same_route(const GateSelection& got, const GateSelection& ref, const std::string& label) {
    auto gi = mx::contiguous(got.indices);
    auto ri = mx::contiguous(ref.indices);
    auto gw = mx::contiguous(got.weights);
    auto rw = mx::contiguous(ref.weights);
    mx::eval({gi, ri, gw, rw});
    require_true(gi.shape() == ri.shape() && gw.shape() == rw.shape(), label + ": shape mismatch");
    require_true(gi.dtype() == mx::uint32 && gw.dtype() == mx::float32, label + ": dtype mismatch");
    const uint32_t* pgi = gi.data<uint32_t>();
    const uint32_t* pri = ri.data<uint32_t>();
    const float* pgw = gw.data<float>();
    const float* prw = rw.data<float>();
    for (size_t i = 0; i < gi.size(); ++i) {
        if (pgi[i] != pri[i] || std::bit_cast<uint32_t>(pgw[i]) != std::bit_cast<uint32_t>(prw[i])) {
            char buf[256];
            std::snprintf(buf, sizeof(buf), "%s: route %zu differs: expert %u vs %u, weight %08x vs %08x",
                          label.c_str(), i, pgi[i], pri[i], std::bit_cast<uint32_t>(pgw[i]),
                          std::bit_cast<uint32_t>(prw[i]));
            require_true(false, buf);
        }
    }
}

// The fused router must match the per-lane stock router at 0 ULP in indices and weights.
void test_moe_route_zero_ulp() {
    // 1. Production geometry, gate projection included: one lane of W rows, W decode lanes of
    //    one row, and ragged lanes with image masks, in exact and cohort modes.
    {
        Config cfg = Config::production_40();
        Weights w;
        insert_tensor(w, "gate.weight", synth_array({cfg.moe_experts, cfg.hidden_size}, mx::bfloat16, 1601u, 0.05f));
        insert_tensor(w, "gate.bias", synth_array({cfg.moe_experts}, mx::float32, 1602u, 0.05f));
        insert_tensor(w, "gate.bias_vl", synth_array({cfg.moe_experts}, mx::float32, 1603u, 0.5f));
        for (int width : {1, 2, 4, 6, 16, 256, 1024}) {
            auto x = synth_array({width, cfg.hidden_size}, mx::bfloat16, 1700u + static_cast<uint32_t>(width), 0.5f);
            mx::eval(x);
            std::vector<std::pair<std::string, std::vector<int>>> layouts{{"one lane", {width}}};
            if (width <= 16) {
                layouts.push_back({"decode lanes", std::vector<int>(static_cast<size_t>(width), 1)});
            }
            if (width >= 4) {
                std::vector<int> ragged{width / 2, 0, width / 4};
                ragged.push_back(width - width / 2 - width / 4);
                layouts.push_back({"ragged lanes", ragged});
            }
            for (const auto& [name, lengths] : layouts) {
                std::vector<std::vector<uint8_t>> masks(lengths.size());
                for (bool with_images : {false, true}) {
                    std::vector<const std::vector<uint8_t>*> lane_masks(lengths.size(), nullptr);
                    if (with_images) {
                        for (size_t i = 0; i < lengths.size(); ++i) {
                            if (i % 3 == 1) continue;  // a lane without image tokens
                            // A mask may be shorter than its lane: the rows past it are text.
                            const int len = std::max(1, lengths[i] - static_cast<int>(i % 2));
                            masks[i].assign(static_cast<size_t>(len), 0);
                            for (int t = 0; t < len; ++t) masks[i][static_cast<size_t>(t)] = (t + i) % 2 == 0;
                            lane_masks[i] = &masks[i];
                        }
                    }
                    for (bool exact : {true, false}) {
                        const std::string label = "router W=" + std::to_string(width) + " " + name +
                                                  (with_images ? " images" : "") + (exact ? " exact" : " cohort");
                        auto got = moe_gate_cohort(x, lengths, lane_masks, w, "gate", cfg, exact);
                        auto ref = stock_gate_cohort(x, lengths, lane_masks, w, "gate", cfg, exact);
                        require_same_route(got, ref, label);
                    }
                }
            }
        }
    }

    // Resident FP32 and BF16 gates use single pass for 5..16 rows and four-row dispatch
    // for the other widths. Both match MLX at 0 ULP with qNaN-poisoned recycled buffers.
    {
        static const auto poison_gate_f32 = vf::metal_kernel(
            "dsv41_gate_poison_f32", {}, {"out"},
            "out[thread_position_in_grid.x] = as_type<float>(0x7FC00000u);");
        const Config cfg = Config::production_40();
        for (const auto gate_dtype : {mx::float32, mx::bfloat16}) {
            Weights w;
            insert_tensor(w, "gate.weight",
                          synth_array({cfg.moe_experts, cfg.hidden_size}, gate_dtype, 1711u, 0.05f));
            insert_tensor(w, "gate.bias",
                          synth_array({cfg.moe_experts}, mx::float32, 1712u, 0.05f));
            std::vector<std::vector<int>> test_cohorts;
            for (int r = 1; r <= 17; ++r) {
                test_cohorts.push_back({r});
            }
            test_cohorts.push_back({2, 2, 1, 1});
            test_cohorts.push_back({3, 3, 2, 2});
            for (const auto& lengths : test_cohorts) {
                const int rows = std::accumulate(lengths.begin(), lengths.end(), 0);
                const bool exact = rows != 1;
                const auto x = synth_array({rows, cfg.hidden_size}, mx::bfloat16,
                                           1713u + static_cast<uint32_t>(rows * 17 + lengths.size()), 0.5f);
                const auto ref_logits = linear_f32_quant_aware(x, w, "gate", true);
                const std::vector<const std::vector<uint8_t>*> masks(lengths.size(), nullptr);
                const auto ref_route = stock_gate_cohort(x, lengths, masks, w, "gate", cfg, exact);
                mx::eval(x, ref_logits, ref_route.indices, ref_route.weights);
                mx::synchronize();
                // Leave only the poisoned buffers in the cache, so the logits must reuse one.
                mx::clear_cache();
                const void* poison_ptr = nullptr;
                {
                    auto p_logits = poison_gate_f32({}, {{rows, cfg.moe_experts}}, {mx::float32},
                                                    {rows * cfg.moe_experts, 1, 1}, {128, 1, 1},
                                                    {}, std::nullopt, false, mx::Device::gpu)[0];
                    auto p_weights = poison_gate_f32({}, {{rows, cfg.moe_topk}}, {mx::float32},
                                                     {rows * cfg.moe_topk, 1, 1}, {32, 1, 1},
                                                     {}, std::nullopt, false, mx::Device::gpu)[0];
                    mx::eval(p_logits, p_weights);
                    mx::synchronize();
                    poison_ptr = p_logits.data<float>();
                }

                const std::string dt_name = gate_dtype == mx::bfloat16 ? "BF16" : "FP32";
                const auto label = dt_name + " router rows=" + std::to_string(rows) +
                                   " lanes=" + std::to_string(lengths.size());
                const bool single_pass = rows > 4 && rows <= 16;
                const size_t dtype_index = gate_dtype == mx::bfloat16;
                auto four_row_calls = moe_gate_four_row_calls;
                auto single_pass_calls = moe_gate_single_pass_calls;
                ++(single_pass ? single_pass_calls : four_row_calls)[dtype_index];
                const auto logits = moe_gate_cohort_logits(x, lengths, w, "gate", exact);
                require_true(moe_gate_four_row_calls == four_row_calls &&
                             moe_gate_single_pass_calls == single_pass_calls,
                             label + " must use the " + (single_pass ? "single-pass" : "four-row") + " gate kernel");
                mx::eval(logits);
                mx::synchronize();
                require_true(logits.data<float>() == poison_ptr, label + " must reuse the poisoned buffer");
                for (size_t i = 0; i < logits.size(); ++i) {
                    require_true(std::isfinite(logits.data<float>()[i]),
                                 label + " qNaN-poisoned gate logits must be finite");
                }
                require_true(mx::array_equal(mx::view(logits, mx::uint32),
                                             mx::view(ref_logits, mx::uint32)).item<bool>(),
                             label + " gate logits must match stock MLX bit for bit");
                require_same_route(moe_gate_cohort(x, lengths, masks, w, "gate", cfg, exact),
                                   ref_route, label);
            }
        }
        std::puts("[router] FP32/BF16 four-row and single-pass gate R=1..17 + qNaN pool 0-ULP bit exact");
    }

    // 2. Edge logits fed straight to the router: exact ties, both sides of the softplus
    //    threshold, huge, tiny, negative, subnormal, signed zero and NaN, across expert counts
    //    that leave unused slots, top-k equal to the expert count, temperature and no
    //    normalization.
    {
        const float fmax = std::numeric_limits<float>::max();
        const float fmin = std::numeric_limits<float>::min();
        const float dmin = std::numeric_limits<float>::denorm_min();
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        const float neg_nan = std::bit_cast<float>(0xFFFFFFFFu);
        struct Case {
            const char* name;
            int experts;
            int topk;
            float temp;
            bool norm;
        };
        const std::array<Case, 8> cases{{
            {"production", 384, 6, 1.0f, true},
            {"temperature", 384, 6, 0.7f, true},
            {"no normalization", 384, 6, 1.0f, false},
            {"single expert", 384, 1, 1.0f, true},
            {"few experts", 8, 2, 1.0f, true},
            {"partial slot", 40, 6, 1.0f, true},
            {"top-k is all", 24, 24, 1.0f, true},
            {"full slots", 1024, 32, 1.0f, true},
        }};
        for (const auto& c : cases) {
            Config cfg = Config::production_40();
            cfg.moe_experts = c.experts;
            cfg.moe_topk = c.topk;
            cfg.gate_temp = c.temp;
            cfg.norm_topk_prob = c.norm;
            const int e = c.experts;
            std::vector<std::vector<float>> rows;
            rows.push_back(std::vector<float>(static_cast<size_t>(e), 0.0f));
            rows.push_back(std::vector<float>(static_cast<size_t>(e), 25.0f));
            rows.push_back(std::vector<float>(static_cast<size_t>(e), -200.0f));
            const std::array<float, 12> edge{fmax, -fmax, 3e38f, -3e38f, fmin, -fmin, dmin, -dmin, 0.0f, -0.0f,
                                             1e-40f, -1e-40f};
            const std::array<float, 9> near20{19.999998f, 20.0f, 20.000002f, 88.7f, -87.3f, -103.9f, 1e-7f,
                                              -1e-7f, 0.5f};
            std::vector<float> r_edge(static_cast<size_t>(e)), r_near(static_cast<size_t>(e)),
                r_pairs(static_cast<size_t>(e)), r_nan(static_cast<size_t>(e)), r_inf(static_cast<size_t>(e));
            for (int i = 0; i < e; ++i) {
                r_edge[static_cast<size_t>(i)] = edge[static_cast<size_t>(i) % edge.size()];
                r_near[static_cast<size_t>(i)] = near20[static_cast<size_t>(i) % near20.size()];
                r_pairs[static_cast<size_t>(i)] = static_cast<float>((i / 2) % 7) * 0.25f - 0.5f;
                r_nan[static_cast<size_t>(i)] = i == e / 2 ? nan : i == e - 1 ? neg_nan : static_cast<float>(i % 5) - 2.0f;
                r_inf[static_cast<size_t>(i)] = i % 3 == 0 ? inf : i % 3 == 1 ? -inf : static_cast<float>(i % 4);
            }
            rows.push_back(r_edge);
            rows.push_back(r_near);
            rows.push_back(r_pairs);
            rows.push_back(r_nan);
            rows.push_back(r_inf);
            const int n = static_cast<int>(rows.size());
            std::vector<float> flat;
            for (const auto& r : rows) flat.insert(flat.end(), r.begin(), r.end());
            auto logits = Array(flat.data(), {n, e}, mx::float32);
            for (bool zero_bias : {true, false}) {
                Weights w;
                if (zero_bias) {
                    insert_tensor(w, "g.bias", mx::zeros({e}, mx::float32));
                    insert_tensor(w, "g.bias_vl", mx::zeros({e}, mx::bfloat16));
                } else {
                    insert_tensor(w, "g.bias", synth_array({e}, mx::bfloat16, 1801u, 0.5f));
                    insert_tensor(w, "g.bias_vl", synth_array({e}, mx::float32, 1802u, 2.0f));
                }
                std::vector<uint8_t> image_rows(static_cast<size_t>(n));
                for (int i = 0; i < n; ++i) image_rows[static_cast<size_t>(i)] = i % 2;
                for (bool with_images : {false, true}) {
                    const std::vector<uint8_t> none;
                    const auto& mask = with_images ? image_rows : none;
                    const std::string label = std::string("router edge ") + c.name +
                                              (zero_bias ? " zero bias" : " bias") + (with_images ? " images" : "");
                    require_same_route(moe_route(logits, mask, w, "g", cfg),
                                       moe_route_stock(logits, mask, w, "g", cfg), label);
                }
            }
        }
    }
    std::puts("[router] fused MoE router matches the stock per-lane router at 0 ULP");
}

void test_q8_compressor_projections() {
    Weights w;
    w.defaults = {64, 8};
    uint32_t seed = 851;
    for (const std::string key : {"comp.wkv", "comp.wgate"}) {
        const auto q = mx::quantize(synth_array({512, 5120}, mx::bfloat16, ++seed, 0.2f), 64, 8, "affine");
        w.tensors.emplace(key + ".weight", q[0]);
        w.tensors.emplace(key + ".scales", q[1]);
        w.tensors.emplace(key + ".biases", q[2]);
    }
    const auto check = [&](int rows, bool exact_lanes, bool fused) {
        const auto x = synth_array({rows, 5120}, mx::bfloat16, ++seed, 1.0f);
        const auto before = affine_gemv::q8_compressor_calls;
        const auto [kv, gate] = compressor_projections(x, w, "comp", exact_lanes);
        require_true(affine_gemv::q8_compressor_calls == before + fused, "unexpected Q8 compressor dispatch");
        const auto ref_kv = linear_f32_quant_aware(x, w, "comp.wkv", exact_lanes);
        const auto ref_gate = linear_f32_quant_aware(x, w, "comp.wgate", exact_lanes);
        require_true(kv.dtype() == mx::float32 && gate.dtype() == mx::float32 &&
                     compare_exact_f32(kv, ref_kv, "Q8 wkv").equal &&
                     compare_exact_f32(gate, ref_gate, "Q8 wgate").equal, "Q8 compressor mismatch");
    };
    for (int rows = 1; rows <= 16; ++rows) check(rows, rows > 1, true);
    check(1, true, true);
    check(17, true, false);
    check(4, false, false);
    for (const auto* key : {"comp.wgate.scales", "comp.wgate.biases"}) {
        auto& t = w.tensors.at(key);
        t = mx::astype(t, mx::float32);
    }
    check(6, true, false);
    std::puts("[compressor] paired Q8 projections match stock at 0 ULP");
}

void test_verify_readout() {
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::array<float, 15> values{0.0f, -0.0f, -1.0f, 2.0f, 2.0f,
                                       -3.0f, -3.0f, -5.0f, -9.0f, -3.0f,
                                       -inf, nan, 3.0f, inf, 5.0f};
    auto logits = Array(values.data(), {3, 5}, mx::float32);
    for (auto dtype : {mx::float32, mx::bfloat16, mx::float16}) {
        auto input = mx::astype(logits, dtype);
        auto got = vf::verify_readout(input);
        if (dtype == mx::bfloat16) {
            auto widened = vf::verify_readout(mx::astype(input, mx::float32));
            require_true(mx::array_equal(got, widened).item<bool>(), "BF16 verify readout changed bits");
        }
        auto finite = mx::astype(mx::all(mx::isfinite(input), -1), mx::uint32);
        auto stock = mx::argmax(mx::slice(input, {0, 0}, {2, 5}), -1);
        require_true(mx::array_equal(mx::squeeze(mx::slice(got, {0, 0}, {3, 1}), 1), finite).item<bool>(),
                     "verify readout changed the all-finite flags");
        require_true(mx::array_equal(mx::squeeze(mx::slice(got, {0, 1}, {2, 2}), 1), stock).item<bool>(),
                     "verify readout changed finite argmax or tie order");
    }
    std::puts("[verify readout] exact finite flags and argmax");
}

void test_bos_sink_guard_fingerprint_and_routing() {
    auto require = [](bool cond, const std::string& msg) {
        if (!cond) {
            throw std::runtime_error("BOS sink guard test failed: " + msg);
        }
    };
    auto require_exact = [&](const Array& a, const Array& b, const std::string& label) {
        require(compare_exact_f32(a, b, label).equal, label);
    };
    auto arrays_bit_equal = [](const Array& a_in, const Array& b_in) {
        auto a = mx::contiguous(mx::astype(a_in, mx::float32));
        auto b = mx::contiguous(mx::astype(b_in, mx::float32));
        mx::eval(a, b);
        if (a.shape() != b.shape()) return false;
        return std::memcmp(a.data<float>(), b.data<float>(), a.size() * sizeof(float)) == 0;
    };

    // 1. Verify the 19-layer, 22-expert table and absence of L36 E370.
    {
        require(kBosSinkExperts.size() == 22, "expected 22 BOS sink experts");
        std::unordered_set<int> layers;
        for (const auto& entry : kBosSinkExperts) {
            layers.insert(entry.layer);
            require(!(entry.layer == 36 && entry.expert == 370), "L36 E370 must not be in BOS sink table");
        }
        require(layers.size() == 19, "expected 19 distinct layers in BOS sink table");
    }

    // 2. Verify SHA-256 fingerprint normalization (BF16 vs F32 round-to-nearest-even) and hit/miss gates.
    {
        Config cfg = Config::production_40();
        Weights w_bf16;
        Weights w_f32;
        for (int l = 0; l < 40; ++l) {
            auto f32 = synth_array({384}, mx::float32, 9001u + static_cast<uint32_t>(l), 1.5f);
            auto bf16 = mx::astype(f32, mx::bfloat16);
            mx::eval(f32, bf16);
            const std::string key = "language_model.layers." + std::to_string(l) + ".ffn.gate.bias";
            insert_tensor(w_bf16, key, bf16);
            insert_tensor(w_f32, key, f32);
        }
        const auto d_bf16 = compute_gate_bias_bf16_sha256(w_bf16, "language_model", 40, 384);
        const auto d_f32 = compute_gate_bias_bf16_sha256(w_f32, "language_model", 40, 384);
        require(d_bf16.has_value() && d_f32.has_value(), "gate.bias SHA-256 must compute");
        require(*d_bf16 == *d_f32, "F32 RNE and BF16 gate.bias SHA-256 must match");
        require(*d_bf16 != kBosSinkGateBiasSha256, "synthetic weights must not match real checkpoint SHA-256");

        Model m_prod(cfg, std::move(w_bf16), "language_model");
        require(!m_prod.has_bos_sink_guard, "synthetic weights must not enable BOS sink guard");

        // Exact match activates only the 19 affected layers with -1e4f on the 22 sink experts.
        require(m_prod.refresh_bos_sink_guard_with_spec(*d_bf16, 40, 384, kBosSinkExperts),
                "matching SHA-256 spec must enable BOS sink guard");
        require(m_prod.has_bos_sink_guard, "has_bos_sink_guard must be true after match");
        int active_layers = 0;
        for (int l = 0; l < 40; ++l) {
            const Array* pen = m_prod.bos_sink_bias_for_layer(l);
            std::unordered_set<int> expected_sinks;
            for (const auto& entry : kBosSinkExperts) {
                if (entry.layer == l) expected_sinks.insert(entry.expert);
            }
            if (expected_sinks.empty()) {
                require(pen == nullptr, "unaffected layer must have null bos_sink_bias");
            } else {
                ++active_layers;
                require(pen != nullptr && pen->dtype() == mx::float32 && pen->shape(0) == 384,
                        "affected layer must precompute [384] FP32 bos_sink_bias");
                auto orig = mx::astype(m_prod.weights.get(m_prod.layer_key(l) + ".ffn.gate.bias"), mx::float32);
                auto pen_c = mx::contiguous(*pen);
                mx::eval(orig, pen_c);
                const float* op = orig.data<float>();
                const float* pp = pen_c.data<float>();
                for (int e = 0; e < 384; ++e) {
                    const float expected = op[e] - (expected_sinks.count(e) ? kBosSinkBiasPenalty : 0.0f);
                    require(std::memcmp(&pp[e], &expected, sizeof(float)) == 0,
                            "precomputed bos_sink_bias value mismatch");
                }
            }
        }
        require(active_layers == 19, "exactly 19 layers must hold bos_sink_bias");

        // Wrong bos_token_id must disable guard.
        m_prod.config.bos_token_id = 1;
        require(!m_prod.refresh_bos_sink_guard_with_spec(*d_bf16, 40, 384, kBosSinkExperts),
                "non-zero bos_token_id must reject BOS sink guard");
        require(!m_prod.has_bos_sink_guard, "has_bos_sink_guard must reset on mismatch");
        m_prod.config.bos_token_id = 0;

        // 1-bit flip in gate.bias must miss SHA-256.
        auto flipped = mx::contiguous(m_prod.weights.get("language_model.layers.15.ffn.gate.bias"));
        mx::eval(flipped);
        std::vector<uint16_t> raw_bits(384);
        std::memcpy(raw_bits.data(), flipped.data<uint16_t>(), 384 * sizeof(uint16_t));
        raw_bits[355] ^= 1u;
        auto buf = mx::allocator::malloc(384 * sizeof(uint16_t));
        std::memcpy(buf.buffer().raw_ptr(), raw_bits.data(), 384 * sizeof(uint16_t));
        m_prod.weights.tensors.insert_or_assign(
            "language_model.layers.15.ffn.gate.bias", Array(std::move(buf), {384}, mx::bfloat16));
        require(!m_prod.refresh_bos_sink_guard_with_spec(*d_bf16, 40, 384, kBosSinkExperts),
                "1-bit gate.bias flip must reject BOS sink guard");
    }

    // 3. Verify 3-state moe_route vs moe_route_stock (0-ULP) and zero-overhead all_non_bos fast path.
    {
        Config cfg = Config::production_40();
        Weights w;
        insert_tensor(w, "gate.bias", synth_array({384}, mx::float32, 9201u, 0.05f));
        insert_tensor(w, "gate.bias_vl", synth_array({384}, mx::float32, 9202u, 0.5f));
        auto bias_f32 = mx::contiguous(w.get("gate.bias"));
        mx::eval(bias_f32);
        std::vector<float> pen(384);
        std::memcpy(pen.data(), bias_f32.data<float>(), 384 * sizeof(float));
        pen[355] -= kBosSinkBiasPenalty;
        Array bias_non_bos(pen.data(), {384}, mx::float32);

        // Give expert 355 a huge logit so BOS/default picks it, while non-BOS must exclude it.
        std::vector<float> logit_vals(4 * 384, 0.0f);
        for (int r = 0; r < 4; ++r) {
            logit_vals[static_cast<size_t>(r * 384 + 355)] = 25.0f;
            for (int e = 0; e < 8; ++e) {
                logit_vals[static_cast<size_t>(r * 384 + e)] = 1.0f + 0.1f * static_cast<float>(e);
            }
        }
        Array logits(logit_vals.data(), {4, 384}, mx::float32);
        const std::vector<uint8_t> mixed_kinds{kRouteRowDefault, kRouteRowImage, kRouteRowNonBos, kRouteRowNonBos};
        auto got_mixed = moe_route(logits, mixed_kinds, w, "gate", cfg, &bias_non_bos, false);
        auto ref_mixed = moe_route_stock(logits, mixed_kinds, w, "gate", cfg, &bias_non_bos, false);
        require_same_route(got_mixed, ref_mixed, "moe_route 3-state mixed");

        auto idx_c = mx::contiguous(got_mixed.indices);
        mx::eval(idx_c);
        const uint32_t* idx = idx_c.data<uint32_t>();
        auto row_has_355 = [&](int row) {
            for (int k = 0; k < cfg.moe_topk; ++k) {
                if (idx[static_cast<size_t>(row * cfg.moe_topk + k)] == 355u) return true;
            }
            return false;
        };
        require(row_has_355(0), "BOS/default row must allow sink expert 355");
        require(!row_has_355(2) && !row_has_355(3), "non-BOS text rows must exclude sink expert 355");

        // Fast path (empty row_kinds, all_non_bos = true) must match explicit {2,2,2,2} at 0-ULP.
        const std::vector<uint8_t> all_two(4, kRouteRowNonBos);
        auto got_fast = moe_route(logits, {}, w, "gate", cfg, &bias_non_bos, true);
        auto ref_two = moe_route_stock(logits, all_two, w, "gate", cfg, &bias_non_bos, false);
        require_same_route(got_fast, ref_two, "moe_route all_non_bos fast path");
    }

    // 4. End-to-end mini_4 model: exact vs auto isolation, [BOS, tok1, tok2] mixed rows,
    //    ConeCohort replay across L2..L3, ragged cohort, decode batch, verify step & cohort.
    {
        Config cfg = Config::mini_4();
        Model unguarded = build_mini_model(cfg, 777u);
        Model guarded = build_mini_model(cfg, 777u);
        const std::array<BosSinkExpertEntry, 3> mini_sinks{{{1, 3}, {2, 5}, {3, 6}}};
        guarded.enable_bos_sink_guard_for_test(mini_sinks);
        require(guarded.has_bos_sink_guard, "test helper must enable BOS sink guard on mini_4");

        // Pure BOS [0] prefill: auto must match exact at 0-ULP.
        {
            Session s_exact(cfg, 128), s_auto(cfg, 128);
            s_exact.bos_sink_guard = false;
            s_auto.bos_sink_guard = true;
            std::vector<Session*> l_exact{&s_exact}, l_auto{&s_auto};
            std::vector<Array> out_exact, out_auto;
            forward_prefill_cohort(guarded, l_exact, {{.tokens = {0}}}, nullptr, vf::precision::exact, false, out_exact);
            forward_prefill_cohort(guarded, l_auto, {{.tokens = {0}}}, nullptr, vf::precision::exact, false, out_auto);
            require_exact(out_auto[0], out_exact[0], "pure BOS prefill auto vs exact");
        }

        // Mixed [BOS=0, tok1, tok2, ...] prefill where exact matches unguarded at 0-ULP, auto diverges,
        // and ConeCohort (use_cone=true) matches non-cone (use_cone=false) at 0-ULP across 2 chunks.
        const std::vector<int32_t> chunk0{0, 11, 22, 33, 44, 55, 66, 77};
        const std::vector<int32_t> chunk1{88, 99, 101, 112, 123, 134};
        auto make_prefilled = [&](const Model& m, bool guard, bool use_cone, Array* last_logits = nullptr) {
            Session s(cfg, 128);
            s.bos_sink_guard = guard;
            std::vector<Session*> lanes{&s};
            std::vector<Array> out;
            forward_prefill_cohort(m, lanes, {{.tokens = chunk0, .flush_cone = false, .emit_logits = false}},
                                   nullptr, vf::precision::exact, use_cone, out);
            forward_prefill_cohort(m, lanes, {{.tokens = chunk1, .flush_cone = true, .emit_logits = true}},
                                   nullptr, vf::precision::exact, use_cone, out);
            if (last_logits) *last_logits = std::move(out[0]);
            return s;
        };
        {
            Array ou(0.0f), oe(0.0f), of(0.0f), oc(0.0f);
            Session s_unguarded = make_prefilled(unguarded, false, false, &ou);
            Session s_exact = make_prefilled(guarded, false, false, &oe);
            Session s_auto_flat = make_prefilled(guarded, true, false, &of);
            Session s_auto_cone = make_prefilled(guarded, true, true, &oc);
            (void)s_unguarded;
            (void)s_auto_cone;

            require_exact(oe, ou, "exact session on guarded model vs unguarded model");
            require_exact(oc, of, "ConeCohort replay with BOS sink guard vs flat prefill");
            require(!arrays_bit_equal(of, oe), "auto guarded prefill must diverge from exact on non-BOS tokens");

            // Decode batch mixing exact lane + auto lane must match single-lane references at 0-ULP.
            Session s_exact_ref = make_prefilled(guarded, false, false);
            Session s_auto_ref = make_prefilled(guarded, true, false);
            std::vector<Session*> mix_lanes{&s_exact, &s_auto_flat};
            std::vector<Session*> ref_e{&s_exact_ref}, ref_a{&s_auto_ref};
            Array mix_logits(0.0f), ref_e_logits(0.0f), ref_a_logits(0.0f);
            forward_decode_batch(guarded, mix_lanes, {15, 27}, nullptr, nullptr, vf::precision::exact, mix_logits, false);
            forward_decode_batch(guarded, ref_e, {15}, nullptr, nullptr, vf::precision::exact, ref_e_logits, false);
            forward_decode_batch(guarded, ref_a, {27}, nullptr, nullptr, vf::precision::exact, ref_a_logits, false);
            require_exact(mx::slice(mix_logits, {0, 0}, {1, cfg.vocab_size}), ref_e_logits,
                          "mixed decode batch exact lane vs single-lane exact");
            require_exact(mx::slice(mix_logits, {1, 0}, {2, cfg.vocab_size}), ref_a_logits,
                          "mixed decode batch auto lane vs single-lane auto");

            // VerifyStep (with [tok1, BOS=0, tok2]) and VerifyCohort (mixed exact + auto) must match sequential decode.
            Session s_verify = make_prefilled(guarded, true, false);
            Session s_seq = make_prefilled(guarded, true, false);
            const std::vector<int32_t> verify_toks{41, 0, 52};
            Array verify_logits(0.0f);
            forward_verify_step(guarded, s_verify, verify_toks, nullptr, nullptr, vf::precision::exact,
                                3, {}, &verify_logits, false);
            for (size_t r = 0; r < verify_toks.size(); ++r) {
                std::vector<Session*> one{&s_seq};
                Array seq_logits(0.0f);
                forward_decode_batch(guarded, one, {verify_toks[r]}, nullptr, nullptr, vf::precision::exact, seq_logits, false);
                require_exact(
                    mx::slice(verify_logits, {static_cast<int>(r), 0}, {static_cast<int>(r) + 1, cfg.vocab_size}),
                    seq_logits, "verify_step with BOS + non-BOS vs sequential decode");
            }

            Session vc_exact = make_prefilled(guarded, false, false);
            Session vc_auto = make_prefilled(guarded, true, false);
            Session vc_exact_seq = make_prefilled(guarded, false, false);
            Session vc_auto_seq = make_prefilled(guarded, true, false);
            const std::vector<int32_t> vc_toks_e{19, 29};
            const std::vector<int32_t> vc_toks_a{0, 61};
            const std::array<VerifyCohortLane, 2> vc_lanes{{
                {&vc_exact, vc_toks_e, {}, 2, {}},
                {&vc_auto, vc_toks_a, {}, 2, {}},
            }};
            Array vc_logits(0.0f);
            forward_verify_cohort(guarded, vc_lanes, nullptr, vf::precision::exact, &vc_logits, false);
            for (size_t r = 0; r < vc_toks_e.size(); ++r) {
                std::vector<Session*> one{&vc_exact_seq};
                Array seq_logits(0.0f);
                forward_decode_batch(guarded, one, {vc_toks_e[r]}, nullptr, nullptr, vf::precision::exact, seq_logits, false);
                require_exact(
                    mx::slice(vc_logits, {static_cast<int>(r), 0}, {static_cast<int>(r) + 1, cfg.vocab_size}),
                    seq_logits, "verify_cohort mixed exact lane vs sequential decode");
            }
            for (size_t r = 0; r < vc_toks_a.size(); ++r) {
                std::vector<Session*> one{&vc_auto_seq};
                Array seq_logits(0.0f);
                forward_decode_batch(guarded, one, {vc_toks_a[r]}, nullptr, nullptr, vf::precision::exact, seq_logits, false);
                require_exact(
                    mx::slice(vc_logits, {static_cast<int>(vc_toks_e.size() + r), 0},
                              {static_cast<int>(vc_toks_e.size() + r) + 1, cfg.vocab_size}),
                    seq_logits, "verify_cohort mixed auto lane vs sequential decode");
            }
        }

        // 5. Multi-lane exact + auto mixed ConeCohort replay across 2 chunks matches flat prefill at 0-ULP.
        {
            const std::vector<int32_t> lane0_c0{0, 13, 25, 37, 49, 61};
            const std::vector<int32_t> lane0_c1{73, 85, 97, 109};
            const std::vector<int32_t> lane1_c0{0, 17, 29, 41, 53, 65, 77, 89};
            const std::vector<int32_t> lane1_c1{101, 113, 125, 137, 149};

            Session flat_e(cfg, 128), flat_a(cfg, 128), cone_e(cfg, 128), cone_a(cfg, 128), unguarded_e(cfg, 128);
            flat_e.bos_sink_guard = false;
            flat_a.bos_sink_guard = true;
            cone_e.bos_sink_guard = false;
            cone_a.bos_sink_guard = true;

            std::vector<Session*> flat_lanes{&flat_e, &flat_a};
            std::vector<Session*> cone_lanes{&cone_e, &cone_a};
            std::vector<Session*> ung_lanes{&unguarded_e};
            std::vector<Array> out_flat, out_cone, out_ung;

            forward_prefill_cohort(guarded, flat_lanes,
                                   {{.tokens = lane0_c0, .flush_cone = false, .emit_logits = false},
                                    {.tokens = lane1_c0, .flush_cone = false, .emit_logits = false}},
                                   nullptr, vf::precision::exact, false, out_flat);
            forward_prefill_cohort(guarded, flat_lanes,
                                   {{.tokens = lane0_c1, .flush_cone = true, .emit_logits = true},
                                    {.tokens = lane1_c1, .flush_cone = true, .emit_logits = true}},
                                   nullptr, vf::precision::exact, false, out_flat);

            forward_prefill_cohort(guarded, cone_lanes,
                                   {{.tokens = lane0_c0, .flush_cone = false, .emit_logits = false},
                                    {.tokens = lane1_c0, .flush_cone = false, .emit_logits = false}},
                                   nullptr, vf::precision::exact, true, out_cone);
            forward_prefill_cohort(guarded, cone_lanes,
                                   {{.tokens = lane0_c1, .flush_cone = true, .emit_logits = true},
                                    {.tokens = lane1_c1, .flush_cone = true, .emit_logits = true}},
                                   nullptr, vf::precision::exact, true, out_cone);

            forward_prefill_cohort(unguarded, ung_lanes,
                                   {{.tokens = lane0_c0, .flush_cone = false, .emit_logits = false}},
                                   nullptr, vf::precision::exact, false, out_ung);
            forward_prefill_cohort(unguarded, ung_lanes,
                                   {{.tokens = lane0_c1, .flush_cone = true, .emit_logits = true}},
                                   nullptr, vf::precision::exact, false, out_ung);

            require_exact(out_cone[0], out_flat[0], "mixed ConeCohort exact lane vs flat");
            require_exact(out_cone[1], out_flat[1], "mixed ConeCohort auto lane vs flat");
            require_exact(out_cone[0], out_ung[0], "mixed ConeCohort exact lane vs unguarded");
        }

        // 6. Guarded snapshot round-trip preserves bos_sink_guard, matches cold run at 0-ULP,
        //    supports deeper re-export, and rejects cross-mode exact/auto identity mismatch.
        {
            const SnapshotIdentity base_id{0x1122334455667788ULL, 0x99aabbccddeeff01ULL};
            const SnapshotIdentity guarded_id{base_id.weight_digest, base_id.config_digest ^ 0x424f5353494e4b31ULL};
            std::vector<int32_t> prompt(520);
            prompt[0] = 0;
            for (size_t i = 1; i < prompt.size(); ++i) {
                prompt[i] = static_cast<int32_t>(1 + (i * 17) % (cfg.vocab_size - 1));
            }
            const std::vector<int32_t> p256(prompt.begin(), prompt.begin() + 256);
            const std::vector<int32_t> p512(prompt.begin() + 256, prompt.begin() + 512);
            const std::vector<int32_t> tail(prompt.begin() + 512, prompt.end());

            Session cold(cfg, 640);
            cold.bos_sink_guard = true;
            std::vector<Session*> cold_lanes{&cold};
            std::vector<Array> cold_out;
            forward_prefill_cohort(guarded, cold_lanes, {{.tokens = p256, .flush_cone = false, .emit_logits = false}},
                                   nullptr, vf::precision::exact, false, cold_out);
            forward_prefill_cohort(guarded, cold_lanes, {{.tokens = p512, .flush_cone = false, .emit_logits = false}},
                                   nullptr, vf::precision::exact, false, cold_out);
            forward_prefill_cohort(guarded, cold_lanes, {{.tokens = tail, .flush_cone = true, .emit_logits = true}},
                                   nullptr, vf::precision::exact, false, cold_out);
            Array cold_decode(0.0f);
            forward_decode_batch(guarded, cold_lanes, {42}, nullptr, nullptr, vf::precision::exact, cold_decode, false);

            Session src(cfg, 640);
            src.bos_sink_guard = true;
            std::vector<Session*> src_lanes{&src};
            std::vector<Array> src_out;
            forward_prefill_cohort(guarded, src_lanes, {{.tokens = p256, .flush_cone = true, .emit_logits = false}},
                                   nullptr, vf::precision::exact, false, src_out);

            std::vector<std::vector<uint8_t>> blocks_256;
            std::vector<uint8_t> anchor_256;
            const std::array<uint64_t, 1> ends_256{256};
            vf::snapshot::export_deepseek(
                src, guarded, guarded_id, 256, ends_256, true,
                [&](bool is_anchor, uint64_t, std::span<const uint8_t> bytes, uint32_t) {
                    if (is_anchor) anchor_256.assign(bytes.begin(), bytes.end());
                    else blocks_256.emplace_back(bytes.begin(), bytes.end());
                    return true;
                });

            // Cross-mode exact session must reject guarded snapshot anchor.
            Session wrong_mode(cfg, 640);
            wrong_mode.bos_sink_guard = false;
            bool rejected = false;
            try {
                SnapshotImporter imp(wrong_mode, anchor_256, base_id, 256);
                (void)imp;
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            require(rejected, "exact identity must reject guarded snapshot anchor");

            // Guarded import must preserve bos_sink_guard and match cold run at 0-ULP through re-export + decode.
            Session restored(cfg, 640);
            restored.bos_sink_guard = true;
            {
                SnapshotImporter imp(restored, anchor_256, guarded_id, 256);
                for (size_t i = 0; i < blocks_256.size(); ++i) imp.stage_block(i, blocks_256[i]);
                imp.finish();
            }
            require(restored.bos_sink_guard, "SnapshotImporter::finish must preserve bos_sink_guard");

            std::vector<Session*> res_lanes{&restored};
            std::vector<Array> res_out;
            forward_prefill_cohort(guarded, res_lanes, {{.tokens = p512, .flush_cone = true, .emit_logits = false}},
                                   nullptr, vf::precision::exact, false, res_out);

            // Second deeper export at 512 tokens with guarded_id must succeed and re-import cleanly.
            std::vector<std::vector<uint8_t>> blocks_512;
            std::vector<uint8_t> anchor_512;
            const std::array<uint64_t, 2> ends_512{256, 512};
            vf::snapshot::export_deepseek(
                restored, guarded, guarded_id, 512, ends_512, true,
                [&](bool is_anchor, uint64_t, std::span<const uint8_t> bytes, uint32_t) {
                    if (is_anchor) anchor_512.assign(bytes.begin(), bytes.end());
                    else blocks_512.emplace_back(bytes.begin(), bytes.end());
                    return true;
                });
            Session restored2(cfg, 640);
            restored2.bos_sink_guard = true;
            {
                SnapshotImporter imp(restored2, anchor_512, guarded_id, 512);
                for (size_t i = 0; i < blocks_512.size(); ++i) imp.stage_block(i, blocks_512[i]);
                imp.finish();
            }
            require(restored2.bos_sink_guard, "second SnapshotImporter::finish must preserve bos_sink_guard");

            std::vector<Session*> res2_lanes{&restored2};
            std::vector<Array> res2_out;
            forward_prefill_cohort(guarded, res2_lanes, {{.tokens = tail, .flush_cone = true, .emit_logits = true}},
                                   nullptr, vf::precision::exact, false, res2_out);
            require_exact(res2_out[0], cold_out[0], "guarded snapshot round-trip tail prefill vs cold");
            Array res2_decode(0.0f);
            forward_decode_batch(guarded, res2_lanes, {42}, nullptr, nullptr, vf::precision::exact, res2_decode, false);
            require_exact(res2_decode, cold_decode, "guarded snapshot round-trip decode vs cold");
        }

        // 7. Guarded multimodal 3-state end-to-end: [BOS=0, image, non_bos_text] keeps
        //    eng_hist_image strictly 0/1, routes BOS to bias, image to bias_vl, non-BOS to bias_non_bos.
        {
            auto make_mm_model = [&](bool enable_guard, bool alt_vl) {
                Model m = build_mini_model(cfg, 777u);
                for (const auto& entry : mini_sinks) {
                    const std::string key = m.layer_key(entry.layer) + ".ffn.gate.bias";
                    auto cur = mx::contiguous(mx::astype(m.weights.get(key), mx::float32));
                    mx::eval(cur);
                    std::vector<float> vals(static_cast<size_t>(cfg.moe_experts));
                    std::memcpy(vals.data(), cur.data<float>(), vals.size() * sizeof(float));
                    vals[static_cast<size_t>(entry.expert)] += 5.0f;
                    m.weights.tensors.insert_or_assign(key, Array(vals.data(), {cfg.moe_experts}, mx::float32));
                }
                if (alt_vl) {
                    m.weights.tensors.insert_or_assign(
                        "language_model.layers.2.ffn.gate.bias_vl",
                        synth_array({cfg.moe_experts}, mx::float32, 9999u, 5.0f));
                }
                if (enable_guard) {
                    m.enable_bos_sink_guard_for_test(mini_sinks);
                }
                return m;
            };
            Model mm_unguarded = make_mm_model(false, false);
            Model mm_guarded = make_mm_model(true, false);
            Model mm_guarded_alt_vl = make_mm_model(true, true);

            const std::vector<int32_t> mm_tokens{0, 129, 77};
            const std::vector<uint8_t> mm_image_mask{0, 1, 0};
            const Array mm_emb = embed_tokens(mm_guarded, mm_tokens);

            Session mm_ung(cfg, 128), mm_exact(cfg, 128), mm_auto(cfg, 128);
            mm_exact.bos_sink_guard = false;
            mm_auto.bos_sink_guard = true;
            Array out_ung = forward_prefill_multimodal(
                mm_unguarded, mm_ung, mm_tokens, mm_emb, &mm_image_mask, nullptr, vf::precision::exact, true);
            Array out_exact = forward_prefill_multimodal(
                mm_guarded, mm_exact, mm_tokens, mm_emb, &mm_image_mask, nullptr, vf::precision::exact, true);
            Array out_auto = forward_prefill_multimodal(
                mm_guarded, mm_auto, mm_tokens, mm_emb, &mm_image_mask, nullptr, vf::precision::exact, true);

            require_exact(out_exact, out_ung, "multimodal exact on guarded model vs unguarded");
            require(!arrays_bit_equal(out_auto, out_exact), "multimodal auto must apply non-BOS guard");
            require(mm_auto.eng_hist_image == std::array<uint8_t, kEngramHistoryLen>{0, 1, 0},
                    "multimodal eng_hist_image must remain 0/1 without kRouteRowNonBos pollution");

            // Perturbing bias_vl on layer 2 must change multimodal auto output (proves image row uses bias_vl).
            Session mm_alt_vl(cfg, 128);
            mm_alt_vl.bos_sink_guard = true;
            Array out_alt_vl = forward_prefill_multimodal(
                mm_guarded_alt_vl, mm_alt_vl, mm_tokens, mm_emb, &mm_image_mask, nullptr, vf::precision::exact, true);
            require(!arrays_bit_equal(out_alt_vl, out_auto), "multimodal image row must use bias_vl under guard");

            // Pure BOS multimodal prefill must match exact at 0-ULP.
            const std::vector<int32_t> bos_only{0};
            const std::vector<uint8_t> bos_img{0};
            const Array bos_emb = embed_tokens(mm_guarded, bos_only);
            Session bos_exact(cfg, 128), bos_auto(cfg, 128);
            bos_exact.bos_sink_guard = false;
            bos_auto.bos_sink_guard = true;
            Array out_bos_exact = forward_prefill_multimodal(
                mm_guarded, bos_exact, bos_only, bos_emb, &bos_img, nullptr, vf::precision::exact, true);
            Array out_bos_auto = forward_prefill_multimodal(
                mm_guarded, bos_auto, bos_only, bos_emb, &bos_img, nullptr, vf::precision::exact, true);
            require_exact(out_bos_auto, out_bos_exact, "multimodal pure BOS auto vs exact");
        }
    }
    std::printf("PASS: test_bos_sink_guard_fingerprint_and_routing\n");
}

}  // namespace

void test_short_prefill_keeps_four_deferred_lanes_at_zero_ulp() {
    auto cfg = Config::mini_4();
    cfg.engram_layers.clear();
    const auto model = build_mini_model(cfg, 9041u);
    for (const bool replay_others : {false, true}) {
        const std::string tag = replay_others ? "replaying short prefill" : "keeping short prefill";
        std::vector<Session> actual, reference;
        for (size_t lane = 0; lane <= MAX_PREFILL_LANES; ++lane) {
            actual.emplace_back(cfg);
            reference.emplace_back(cfg);
        }
        const auto prefill = [&](size_t first, size_t count, int cursor, int rows, bool finish) {
            std::vector<PrefillSegment> segments;
            std::vector<Session*> lanes, serial;
            for (size_t i = first; i < first + count; ++i) {
                std::vector<int32_t> tokens(rows);
                for (int t = 0; t < rows; ++t) {
                    tokens[t] = static_cast<int32_t>((i * 7 + (cursor + t) * 13) % cfg.vocab_size);
                }
                segments.push_back({.tokens = std::move(tokens), .flush_cone = finish, .emit_logits = finish,
                                    .replay_others = count > 1 || replay_others});
                lanes.push_back(&actual[i]);
                serial.push_back(&reference[i]);
            }
            std::vector<Array> got, expected;
            forward_prefill_cohort(model, lanes, segments, nullptr, vf::precision::exact, true, got);
            forward_prefill_cohort(model, serial, segments, nullptr, vf::precision::exact, false, expected);
            for (size_t i = 0; finish && i < got.size(); ++i) {
                require_true(compare_exact_f32(expected[i], got[i], tag).equal, tag + " changed final logits");
            }
        };
        const auto deferred = [&] {
            return std::count_if(actual.begin(), actual.begin() + MAX_PREFILL_LANES, cone_midpoint_resident);
        };
        const auto kept = static_cast<std::ptrdiff_t>(MAX_PREFILL_LANES);
        prefill(0, MAX_PREFILL_LANES, 0, 32, false);
        require_true(deferred() == kept, tag + " needs four deferred lanes");
        // The short prompt spans two chunks, so only its last one asks for a flush.
        prefill(MAX_PREFILL_LANES, 1, 0, 32, false);
        require_true(deferred() == (replay_others ? 0 : kept), tag + " held the wrong deferred lanes");
        require_true(cone_midpoint_resident(actual.back()) == replay_others, tag + " deferred the wrong work");
        prefill(MAX_PREFILL_LANES, 1, 32, 17, true);
        require_true(deferred() == (replay_others ? 0 : kept), tag + " lost deferred lanes at its last chunk");
        prefill(0, MAX_PREFILL_LANES, 32, 32, false);
        prefill(0, MAX_PREFILL_LANES, 64, 25, true);
        for (size_t i = 0; i < actual.size(); ++i) {
            std::vector<Session*> lane{&actual[i]}, serial{&reference[i]};
            Array got(0.0f), expected(0.0f);
            forward_decode_batch(model, lane, {29}, nullptr, nullptr, vf::precision::exact, got);
            forward_decode_batch(model, serial, {29}, nullptr, nullptr, vf::precision::exact, expected);
            require_true(compare_exact_f32(expected, got, tag).equal, tag + " changed decode logits");
        }
    }
    std::puts("[Cone] a short prefill keeps four deferred lanes at 0 ULP");
}

void test_prefill_chunk_rows_scaling_and_ragged_cohort() {
    constexpr char override_name[] = "VESPERFORGE_DSV41_PREFILL_CHUNK_ROWS";
    std::printf("[prefill-chunk] Checking %s, 2048/4096 0-ULP, cone wrap, and W=4 ragged cohorts...\n",
                override_name);
    // Verify the production default and environment overrides.
    {
        const char* prev_raw = std::getenv(override_name);
        const std::optional<std::string> prev = prev_raw ? std::optional<std::string>(prev_raw) : std::nullopt;
        const auto restore = [&]() {
            if (prev) {
                setenv(override_name, prev->c_str(), 1);
            } else {
                unsetenv(override_name);
            }
        };
        try {
            unsetenv(override_name);
            require_true(Config::production_40().prefill_chunk_rows == 4096,
                         "production default prefill_chunk_rows must be 4096");
            require_true(Config::mini_4().prefill_chunk_rows == 256,
                         "mini_4 prefill_chunk_rows must remain 256");
            for (const auto& [val, expected] : std::array<std::pair<const char*, int>, 6>{{
                     {"1024", 1024},
                     {"2048", 2048},
                     {"4096", 4096},
                     {"512", 4096},
                     {"", 4096},
                     {" 1024", 4096},
                 }}) {
                setenv(override_name, val, 1);
                require_true(Config::production_40().prefill_chunk_rows == expected,
                             std::string(override_name) + "=" + val + " mismatch");
                require_true(Config::mini_4().prefill_chunk_rows == 256,
                             std::string("mini_4 prefill_chunk_rows must remain 256 under override ") + val);
            }
            restore();
        } catch (...) {
            restore();
            throw;
        }
    }

    // 2. Verify 1024/2048/4096 prefill chunk parity at 0-ULP (with and without decoder cone)
    //    plus W=4 ragged cohorts with >=2 non-final chunks, cone eviction/wrap, and next-step decode.
    Config base = Config::mini_4();
    base.max_position_embeddings = 16384;
    base.engram_layers = {};
    Model base_model = build_mini_model(base, 4103u);

    auto make_tokens = [&](int len, int salt) {
        std::vector<int32_t> toks(static_cast<size_t>(len));
        for (int i = 0; i < len; ++i) {
            toks[static_cast<size_t>(i)] = static_cast<int32_t>((i * 29 + salt * 73 + 11) % base.vocab_size);
        }
        return toks;
    };

    struct SingleOutcome {
        Array prefill_logits;
        Array decode_logits;
    };
    auto run_single = [&](const std::vector<int32_t>& prompt, int chunk_rows, bool use_cone,
                          int32_t decode_tok, int cone_rows_override = 0) -> SingleOutcome {
        Config cfg = base;
        cfg.prefill_chunk_rows = chunk_rows;
        if (cone_rows_override > 0) cfg.cone_rows = cone_rows_override;
        Model model(cfg, vf::test::make_weights_variant(base_model.weights), base_model.prefix);
        Session sess(cfg);
        std::vector<Session*> ptrs{&sess};
        std::vector<Array> out;
        const int len = static_cast<int>(prompt.size());
        for (int start = 0; start < len; start += chunk_rows) {
            const int take = std::min(chunk_rows, len - start);
            const bool is_last = (start + take == len);
            std::vector<int32_t> slice(prompt.begin() + start, prompt.begin() + start + take);
            forward_prefill_cohort(
                model, ptrs,
                {{.tokens = std::move(slice), .flush_cone = is_last, .emit_logits = is_last}},
                nullptr, vf::precision::exact, use_cone, out);
        }
        mx::eval(out[0]);
        Array dec_logits(0.0f);
        forward_decode_batch(model, ptrs, {decode_tok}, nullptr, nullptr, vf::precision::exact, dec_logits);
        mx::eval(dec_logits);
        return {std::move(out[0]), std::move(dec_logits)};
    };

    const auto prompt_4096 = make_tokens(4096, 0);
    const SingleOutcome ref_1024 = run_single(prompt_4096, 1024, false, 17);
    for (int chunk_rows : {1024, 2048, 4096}) {
        for (bool use_cone : {false, true}) {
            const SingleOutcome got = run_single(prompt_4096, chunk_rows, use_cone, 17);
            const std::string label = "single-lane 4096 chunk=" + std::to_string(chunk_rows) +
                                      (use_cone ? " cone" : " nocone");
            require_true(compare_exact_f32(ref_1024.prefill_logits, got.prefill_logits, label + " prefill").equal,
                         label + " prefill must match 1024 at 0-ULP");
            require_true(compare_exact_f32(ref_1024.decode_logits, got.decode_logits, label + " decode").equal,
                         label + " decode must match 1024 at 0-ULP");
        }
    }

    // 3. W=4 ragged cohort at 2048 and 4096 chunk widths: all 4 lanes run >=2 non-final chunks
    //    before staggered tails, exercising cone ring wrap-around, eviction, replay, and next-step decode.
    struct CohortCase {
        int chunk_rows;
        std::array<int, 4> lengths;
    };
    for (const auto& cc : std::array<CohortCase, 2>{{
             {2048, {5200, 5000, 4900, 4800}},
             {4096, {9600, 9400, 9200, 9000}},
         }}) {
        std::array<std::vector<int32_t>, 4> prompts{
            make_tokens(cc.lengths[0], 1),
            make_tokens(cc.lengths[1], 2),
            make_tokens(cc.lengths[2], 3),
            make_tokens(cc.lengths[3], 4),
        };
        const std::vector<int32_t> decode_toks{23, 41, 59, 83};
        const int cone_rows = cc.chunk_rows + 620;
        std::array<SingleOutcome, 4> refs{
            run_single(prompts[0], cc.chunk_rows, false, decode_toks[0]),
            run_single(prompts[1], cc.chunk_rows, false, decode_toks[1]),
            run_single(prompts[2], cc.chunk_rows, false, decode_toks[2]),
            run_single(prompts[3], cc.chunk_rows, false, decode_toks[3]),
        };
        for (bool use_cone : {false, true}) {
            Config cfg = base;
            cfg.prefill_chunk_rows = cc.chunk_rows;
            if (use_cone) cfg.cone_rows = cone_rows;
            Model model(cfg, vf::test::make_weights_variant(base_model.weights), base_model.prefix);
            std::vector<Session> sessions;
            sessions.reserve(4);
            for (int i = 0; i < 4; ++i) sessions.emplace_back(cfg);
            std::array<int, 4> cursors{0, 0, 0, 0};
            std::array<Array, 4> cohort_logits{Array(0.0f), Array(0.0f), Array(0.0f), Array(0.0f)};
            while (cursors[0] < cc.lengths[0] || cursors[1] < cc.lengths[1] ||
                   cursors[2] < cc.lengths[2] || cursors[3] < cc.lengths[3]) {
                std::vector<size_t> active;
                std::vector<Session*> ptrs;
                std::vector<PrefillSegment> segs;
                for (size_t i = 0; i < 4; ++i) {
                    if (cursors[i] >= cc.lengths[i]) continue;
                    const int take = std::min(cc.chunk_rows, cc.lengths[i] - cursors[i]);
                    const bool is_last = (cursors[i] + take == cc.lengths[i]);
                    std::vector<int32_t> slice(prompts[i].begin() + cursors[i],
                                               prompts[i].begin() + cursors[i] + take);
                    active.push_back(i);
                    ptrs.push_back(&sessions[i]);
                    segs.push_back({.tokens = std::move(slice), .flush_cone = is_last, .emit_logits = is_last});
                    cursors[i] += take;
                }
                std::vector<Array> out;
                forward_prefill_cohort(model, ptrs, segs, nullptr, vf::precision::exact, use_cone, out);
                for (size_t j = 0; j < active.size(); ++j) {
                    if (segs[j].emit_logits) {
                        mx::eval(out[j]);
                        cohort_logits[active[j]] = std::move(out[j]);
                    }
                }
            }
            if (use_cone) {
                for (size_t i = 0; i < 4; ++i) {
                    require_true(sessions[i].cone.evicted_chunks > 0,
                                 "W=4 ragged cohort must exercise cone chunk eviction");
                }
            }
            std::vector<Session*> all_ptrs{&sessions[0], &sessions[1], &sessions[2], &sessions[3]};
            Array cohort_dec(0.0f);
            forward_decode_batch(model, all_ptrs, decode_toks, nullptr, nullptr, vf::precision::exact, cohort_dec);
            mx::eval(cohort_dec);
            for (size_t i = 0; i < 4; ++i) {
                const std::string label = "ragged W=4 chunk=" + std::to_string(cc.chunk_rows) +
                                          " lane=" + std::to_string(i) + (use_cone ? " cone" : " nocone");
                require_true(compare_exact_f32(refs[i].prefill_logits, cohort_logits[i], label + " prefill").equal,
                             label + " prefill must match single-lane at 0-ULP");
                auto lane_dec = mx::slice(cohort_dec, {static_cast<int>(i), 0},
                                          {static_cast<int>(i) + 1, cfg.vocab_size});
                require_true(compare_exact_f32(refs[i].decode_logits, lane_dec, label + " decode").equal,
                             label + " decode must match single-lane at 0-ULP");
            }
        }
    }
    std::printf("  [prefill-chunk] PASSED\n");
}

void test_verify_nax_affine_woa_row_boundary() {
    std::printf("[VerifyNAX] Testing affine wo_a at R=15 and R=16...\n");
    const bool has_nax = mx::default_device() == mx::Device::gpu && mx::metal::is_nax_available();
    auto cfg = Config::mini_4();
    cfg.num_heads = 4;
    cfg.o_groups = 2;
    cfg.head_dim = 128;
    cfg.o_lora_rank = 64;
    const int cols = cfg.num_heads * cfg.head_dim;
    const int group_in = cols / cfg.o_groups;
    const int projected = cfg.o_groups * cfg.o_lora_rank;

    const auto values = [](int rows, int cols, float frequency) {
        auto x = mx::cos(mx::arange(rows * cols, mx::float32) * Array(frequency));
        return mx::astype(mx::reshape(x, {rows, cols}), mx::bfloat16);
    };
    auto packed = mx::quantize(values(projected, group_in, 0.073f), 64, 4, "affine");
    Weights weights;
    weights.tensors.emplace("attn.wo_a.weight", packed[0]);
    weights.tensors.emplace("attn.wo_a.scales", packed[1]);
    weights.tensors.emplace("attn.wo_a.biases", packed[2]);
    weights.overrides.emplace("attn.wo_a", vf::Quant{64, 4});
    weights.modes.emplace("attn.wo_a", vf::QuantMode::affine);
    const auto idx = mx::arange(projected);
    weights.tensors.emplace("attn.wo_b.weight", mx::astype(mx::equal(mx::expand_dims(idx, 1), idx), mx::bfloat16));

    for (int rows : {15, 16}) {
        auto o = values(rows, cols, 0.019f);
        const bool expect_batch = has_nax && rows == 16;
        auto got = attention_output_proj_cohort(o, weights, "attn", cfg, true, std::nullopt, true);
        auto expected = attention_output_proj_cohort(o, weights, "attn", cfg, !expect_batch,
                                                    std::nullopt, expect_batch);
        require_true(compare_exact_f32(got, expected, "affine wo_a R=" + std::to_string(rows)).equal,
                     "affine wo_a must match the expected row or batch path bit for bit");
    }
}

void test_verify_nax_readout_engram_indexer() {
    auto cfg = Config::mini_4();
    cfg.num_layers = 1;
    cfg.hidden_size = 1024;
    cfg.vocab_size = 1024;
    cfg.q_lora_rank = 1280;
    cfg.index_n_heads = 32;
    cfg.engram_head_dim = 256;
    cfg.compress_ratios = {1};
    cfg.kv_sources = {0};
    cfg.index_sources = {0};
    cfg.engram_layers = {0};
    cfg.candidate_source_layer = -1;
    auto model = build_mini_model(cfg, 6079u);
    const auto lp = model.layer_key(0);
    const auto head = model.key("head");
    const auto engram = lp + ".engram.wkv";
    const auto query = lp + ".attn.indexer.wq_b";
    const auto mix = lp + ".attn.indexer.weights_proj";
    auto& weights = model.weights;
    auto head_weight = mx::astype(weights.get(head + ".weight"), mx::bfloat16);
    mx::eval(head_weight);
    weights.tensors.insert_or_assign(head + ".weight", head_weight);
    for (const auto& key : {engram, query}) {
        auto packed = mx::quantize(weights.get(key + ".weight"), 32, 8, "mxfp8");
        mx::eval(packed);
        weights.tensors.insert_or_assign(key + ".weight", packed[0]);
        weights.tensors.emplace(key + ".scales", packed[1]);
        weights.overrides.emplace(key, vf::Quant{32, 8});
        weights.modes.emplace(key, vf::QuantMode::mxfp8);
    }

    Session prefix(cfg);
    std::vector<Session*> prefill_lanes{&prefix};
    std::vector<int32_t> prompt(24);
    std::iota(prompt.begin(), prompt.end(), 1);
    std::vector<Array> prefill_logits;
    forward_prefill_cohort(model, prefill_lanes, {{prompt, {}, true, false, false}}, nullptr,
                           vf::precision::exact, false, prefill_logits);
    const SnapshotIdentity identity{7309u, config_digest(cfg), vf::precision::exact, kSnapshotVersion};
    const auto blocks = export_blocks(prefix, identity);
    const auto anchor = export_anchor(prefix, identity);

    const bool has_nax = mx::metal::is_nax_available();
    for (int rows : {15, 16, 32}) {
        const int engram_width = cfg.engram_head_dim * cfg.engram_n_cols;
        EngramBatchInput input;
        input.by_layer[0].embeddings_bf16 = synth_array({rows, engram_width}, mx::bfloat16, 6199u, 0.25f);
        std::vector<int32_t> tokens(static_cast<size_t>(rows));
        std::iota(tokens.begin(), tokens.end(), 41);
        for (const auto plan : {vf::precision::exact, vf::precision::c_ds41_verify_nax}) {
            // DeepSeek decode under auto uses the row-exact plan.
            const bool batched = has_nax && rows >= 16 && plan == vf::precision::c_ds41_verify_nax;
            std::vector<Session> sessions;
            std::vector<Session*> lanes;
            sessions.reserve(static_cast<size_t>(rows));
            for (int row = 0; row < rows; ++row) {
                auto& lane = sessions.emplace_back(cfg);
                import_snapshot(lane, blocks, anchor, identity);
                lanes.push_back(&lane);
            }
            Array logits(0.0f);
            forward_decode_batch(model, lanes, tokens, nullptr, &input, plan, logits, false);

            // Match graph nodes by their weight input, including transpose and broadcast views.
            std::vector<Array> stack{logits};
            std::unordered_set<decltype(logits.id())> visited;
            std::array<std::optional<Array>, 4> outputs;
            const std::array keys{head, engram, query, mix};
            while (!stack.empty()) {
                auto node = stack.back();
                stack.pop_back();
                if (!node.has_primitive() || !visited.insert(node.id()).second) continue;
                const auto& args = node.inputs();
                stack.insert(stack.end(), args.begin(), args.end());
                const std::string_view op = node.primitive().name();
                if ((op != "Matmul" && op != "QuantizedMatmul" && op != "CustomKernel") ||
                    args.size() < 2) continue;
                for (size_t i = 0; i < keys.size(); ++i) {
                    const auto weight_id = weights.get(keys[i] + ".weight").id();
                    const Array* weight = &args[1];
                    while (weight->id() != weight_id &&
                           weight->has_primitive() && weight->inputs().size() == 1) {
                        weight = &weight->inputs()[0];
                    }
                    if (weight->id() == weight_id) outputs[i] = node;
                }
            }

            std::vector<Array> actual, expected;
            for (size_t i = 0; i < keys.size(); ++i) {
                const auto label = keys[i] + " R=" + std::to_string(rows);
                require_true(outputs[i].has_value(), "missing projection in decode graph: " + label);
                const auto& node = *outputs[i];
                const auto& x = node.inputs()[0];
                const bool quantized = i == 1 || i == 2;
                const std::string_view op = node.primitive().name();
                const bool matrix = op == (quantized ? "QuantizedMatmul" : "Matmul") && x.ndim() == 2;
                const bool expect_matrix = batched && keys[i] != mix;
                require_true(matrix == expect_matrix, "unexpected verify NAX projection route: " + label);
                const int cols = weights.get(keys[i] + ".weight").shape(0);
                require_true(node.size() == static_cast<size_t>(rows) * cols,
                             "unexpected projection extent: " + label);
                actual.push_back(mx::reshape(node, {rows, cols}));
                expected.push_back(decode_linear(weights, mx::reshape(x, {rows, x.shape(-1)}), keys[i], true));
            }
            mx::eval(actual);
            mx::eval(expected);
            for (size_t i = 0; i < keys.size(); ++i) {
                const auto label = keys[i] + " R=" + std::to_string(rows);
                require_true(mx::all(mx::isfinite(actual[i])).item<bool>(), "non-finite projection: " + label);
                if (batched && keys[i] != mix) {
                    require_true(mx::allclose(actual[i], expected[i], 0.015f, 0.001f).item<bool>(),
                                 "projection exceeded BF16 tolerance: " + label);
                } else {
                    require_true(compare_exact_bf16(actual[i], expected[i], label).equal,
                                 "row-exact projection changed: " + label);
                }
            }
        }
    }
    std::puts("[VerifyNAX] head, Engram and indexer projection routes and precision passed");
}

void test_verify_nax_narrow_projection_and_rollback() {
    auto cfg = Config::mini_4();
    cfg.num_layers = 1;
    cfg.num_heads = 64;
    cfg.head_dim = 512;
    cfg.q_lora_rank = 1280;
    cfg.o_groups = 8;
    cfg.compress_ratios = {0};
    cfg.kv_sources.clear();
    cfg.index_sources.clear();
    cfg.engram_layers.clear();
    cfg.candidate_source_layer = -1;
    auto model = build_mini_model(cfg, 9059u);
    const auto key = model.layer_key(0) + ".attn.wq_b";
    const auto source = model.weights.get(key + ".weight");
    const bool has_nax = verify_nax_active(vf::precision::c_ds41_verify_nax);
    const SnapshotIdentity identity{7331u, config_digest(cfg), vf::precision::exact, kSnapshotVersion};
    for (int bits : {4, 8}) {
        auto packed = mx::quantize(source, 64, bits);
        mx::eval(packed);
        model.weights.tensors.insert_or_assign(key + ".weight", packed[0]);
        model.weights.tensors.insert_or_assign(key + ".scales", packed[1]);
        model.weights.tensors.insert_or_assign(key + ".biases", packed[2]);
        model.weights.overrides.insert_or_assign(key, vf::Quant{64, bits});

        Session prefix(cfg);
        std::vector<Session*> prefill_lanes{&prefix};
        std::vector<Array> prefill_logits;
        const std::vector<int32_t> prompt{1, 2, 3, 4};
        forward_prefill_cohort(model, prefill_lanes, {{prompt, {}, true, false, false}},
                               nullptr, vf::precision::exact, false, prefill_logits);
        const auto blocks = export_blocks(prefix, identity);
        const auto anchor = export_anchor(prefix, identity);
        for (int rows : {3, 4, 5, 6, 15}) {
            const auto label = "Q" + std::to_string(bits) + " R=" + std::to_string(rows);
            const bool expect_nax = has_nax && rows >= (bits == 4 ? 4 : 6);
            std::vector<int32_t> tokens(static_cast<size_t>(rows));
            std::iota(tokens.begin(), tokens.end(), 11);
            Session exact(cfg), candidate(cfg);
            import_snapshot(exact, blocks, anchor, identity);
            import_snapshot(candidate, blocks, anchor, identity);
            const auto mark = vf::transaction::savepoint(candidate, model, false);
            const auto before = verify_nax_dense_calls;
            Array exact_logits(0.0f), candidate_logits(0.0f), replay_logits(0.0f);
            (void)forward_verify_step(model, exact, tokens, nullptr, nullptr, vf::precision::exact,
                                      1, {}, &exact_logits, false, nullptr);
            require_true(verify_nax_dense_calls == before, "exact projection hit NAX: " + label);
            (void)forward_verify_step(model, candidate, tokens, nullptr, nullptr,
                                      vf::precision::c_ds41_verify_nax, 1, {}, &candidate_logits, false, nullptr);
            require_true(verify_nax_dense_calls == before + expect_nax, "wrong narrow NAX route: " + label);
            require_true(mx::all(mx::isfinite(candidate_logits)).item<bool>(),
                         "non-finite candidate logits: " + label);
            vf::transaction::rollback(candidate, mark);
            vf::transaction::commit(candidate, mark);
            require_true(export_anchor(candidate, identity) == anchor &&
                         export_blocks(candidate, identity) == blocks, "rollback changed snapshot: " + label);
            (void)forward_verify_step(model, candidate, tokens, nullptr, nullptr, vf::precision::exact,
                                      1, {}, &replay_logits, false, nullptr);
            require_true(compare_exact_f32(exact_logits, replay_logits, label).equal,
                         "narrow projection rollback changed exact replay: " + label);
        }
    }
    std::puts("[VerifyNAX] narrow affine projection row boundaries and rollback passed");
}

void test_verify_nax_wide_decode_and_rollback() {
    std::printf("[VerifyNAX] Testing C_DS41_VERIFY_NAX (R=15/16/32/64/128, WOA8, oQh, rollback)...\n");
    const bool has_nax = mx::default_device() == mx::Device::gpu && mx::metal::is_nax_available();
    auto cfg = Config::mini_4();
    cfg.hidden_size = 1024;
    cfg.q_lora_rank = 1024;
    cfg.num_heads = 32;
    cfg.o_lora_rank = 1024;
    cfg.moe_inter_dim = 256;
    cfg.engram_layers.clear();
    auto model = build_mini_model(cfg, 9047u);
    const auto pack = [&](const std::string& key, int group, int bits, vf::QuantMode mode) {
        const bool affine = mode == vf::QuantMode::affine;
        auto q = mx::quantize(model.weights.get(key + ".weight"), group, bits,
                              affine ? "affine" : "mxfp8");
        mx::eval(q);
        model.weights.tensors.insert_or_assign(key + ".weight", std::move(q[0]));
        model.weights.tensors.insert_or_assign(key + ".scales", std::move(q[1]));
        if (affine) model.weights.tensors.insert_or_assign(key + ".biases", std::move(q[2]));
        model.weights.overrides.insert_or_assign(key, vf::Quant{group, bits});
        model.weights.modes.insert_or_assign(key, mode);
    };
    model.weights.oqh = std::make_unique<vf::oqh::Topology>();
    std::vector<uint32_t> oqh_words(static_cast<size_t>(cfg.moe_inter_dim / 32), 0xa361076au);
    for (int l = 0; l < cfg.num_layers; ++l) {
        const auto lp = model.layer_key(l);
        pack(lp + ".attn.wq_b", 32, 8, vf::QuantMode::mxfp8);
        pack(lp + ".attn.wo_a", 32, 8, vf::QuantMode::mxfp8);
        model.set_woa8_policy(l, Woa8Policy{.allow_mxfp8_prefill = has_nax});
        for (const auto* key : {"w1", "w3", "w2"}) {
            pack(lp + ".ffn.experts." + key, 64, l % 2 == 0 ? 2 : 3, vf::QuantMode::affine);
        }
        if (l % 2 == 1) {
            model.weights.oqh->add(lp + ".ffn.experts.w2", 256, cfg.moe_inter_dim,
                                   oqh_words.data(), oqh_words.size());
        }
    }

    // Check WOA8 routing: admitted R>=16 takes QMM on NAX, and unadmitted or R<16 stays on GEMV (no BF16 dequant).
    {
        const auto lp0 = model.layer_key(0);
        const auto& w_raw = model.weights.get(lp0 + ".attn.wo_a.weight");
        const auto& s_raw = model.weights.get(lp0 + ".attn.wo_a.scales");
        const int group_in = (cfg.num_heads / cfg.o_groups) * cfg.head_dim;
        auto make_o = [&](int rows) {
            return mx::reshape(
                mx::astype(mx::sin(mx::arange(rows * cfg.o_groups * group_in, mx::float32) * Array(0.017f)),
                           mx::bfloat16),
                {rows, cfg.o_groups, group_in});
        };
        Woa8Route route = Woa8Route::dequant_bf16_fallback;
        (void)woa8_dispatch(make_o(15), w_raw, s_raw, cfg.o_groups, cfg.o_lora_rank, group_in,
                            true, Woa8Policy{true}, &route, {}, true);
        require_true(route == Woa8Route::gemv_q8_to_bf16, "WOA8 R<16 must stay on GEMV");
        (void)woa8_dispatch(make_o(16), w_raw, s_raw, cfg.o_groups, cfg.o_lora_rank, group_in,
                            true, Woa8Policy{false}, &route, {}, true);
        require_true(route == Woa8Route::gemv_q8_to_bf16,
                     "WOA8 without admitted policy must stay on GEMV, never BF16 dequant");
        (void)woa8_dispatch(make_o(16), w_raw, s_raw, cfg.o_groups, cfg.o_lora_rank, group_in,
                            true, Woa8Policy{true}, &route, {}, true);
        require_true(route == (has_nax ? Woa8Route::mxfp8_qmm_prefill : Woa8Route::gemv_q8_to_bf16),
                     "WOA8 admitted R>=16 must use mxfp8 QMM on NAX");
    }

    const SnapshotIdentity identity{7309u, config_digest(cfg), vf::precision::exact, kSnapshotVersion};
    std::array<std::vector<std::vector<uint8_t>>, 2> blocks;
    std::array<std::vector<uint8_t>, 2> anchors;
    for (size_t i = 0; i < anchors.size(); ++i) {
        Session session(cfg);
        std::vector<Session*> lanes{&session};
        std::vector<Array> logits;
        std::vector<int32_t> prompt(static_cast<size_t>(cfg.swa_ring_size) - 1 + i);
        std::iota(prompt.begin(), prompt.end(), 13);
        forward_prefill_cohort(model, lanes, {{prompt, {}, true, false, false}}, nullptr,
                               vf::precision::exact, false, logits);
        blocks[i] = export_blocks(session, identity);
        anchors[i] = export_anchor(session, identity);
    }
    const auto restore = [&](Session& lane, int index) {
        const size_t i = static_cast<size_t>(index) % anchors.size();
        import_snapshot(lane, blocks[i], anchors[i], identity);
    };
    const auto diff_stats = [](const Array& cand, const Array& ref) {
        auto a = mx::contiguous(mx::astype(cand, mx::float32));
        auto b = mx::contiguous(mx::astype(ref, mx::float32));
        mx::eval(a, b);
        const auto* ap = a.data<float>();
        const auto* bp = b.data<float>();
        double diff_sq = 0.0;
        double ref_sq = 0.0;
        float max_abs = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) {
            require_true(std::isfinite(ap[i]) && std::isfinite(bp[i]),
                         "non-finite logits in C_DS41_VERIFY_NAX");
            const float d = std::fabs(ap[i] - bp[i]);
            max_abs = std::max(max_abs, d);
            diff_sq += static_cast<double>(d) * static_cast<double>(d);
            ref_sq += static_cast<double>(bp[i]) * static_cast<double>(bp[i]);
        }
        const float rel_l2 = ref_sq > 0.0 ? static_cast<float>(std::sqrt(diff_sq / ref_sq)) : max_abs;
        return std::pair{rel_l2, max_abs};
    };

    // 1. R=15 keeps projections exact, and H=32 is ineligible for NAX sparse attention.
    {
        constexpr int width = 15;
        std::vector<Session> exact_s, cand_s;
        exact_s.reserve(width);
        cand_s.reserve(width);
        std::vector<Session*> exact_p, cand_p;
        std::vector<int32_t> toks;
        for (int i = 0; i < width; ++i) {
            exact_s.emplace_back(cfg);
            cand_s.emplace_back(cfg);
            restore(exact_s.back(), i);
            restore(cand_s.back(), i);
            exact_p.push_back(&exact_s.back());
            cand_p.push_back(&cand_s.back());
            toks.push_back((17 + i * 5) % cfg.vocab_size);
        }
        const auto seg_before = verify_nax_seg_calls;
        const auto woa8_qmm_before = woa8_qmm_calls;
        Array exact_lg(0.0f), cand_lg(0.0f);
        forward_decode_batch(model, exact_p, toks, nullptr, nullptr, vf::precision::exact, exact_lg);
        forward_decode_batch(model, cand_p, toks, nullptr, nullptr, vf::precision::c_ds41_verify_nax, cand_lg);
        require_true(compare_exact_f32(exact_lg, cand_lg, "verify_nax R=15 decode").equal,
                     "C_DS41_VERIFY_NAX at R<16 must be 0-ULP identical to exact");

        constexpr int cohort_width = 8;
        std::vector<std::vector<int32_t>> inputs(cohort_width);
        std::vector<VerifyCohortLane> exact_lanes, cand_lanes;
        for (int i = 0; i < cohort_width; ++i) {
            const int len = i == cohort_width - 1 ? 1 : 2;
            for (int r = 0; r < len; ++r) inputs[i].push_back((23 + i * 11 + r) % cfg.vocab_size);
            exact_lanes.push_back({&exact_s[i], inputs[i], {}, len, {}});
            cand_lanes.push_back({&cand_s[i], inputs[i], {}, len, {}});
        }
        Array exact_v(0.0f), cand_v(0.0f);
        (void)forward_verify_cohort(model, exact_lanes, nullptr, vf::precision::exact, &exact_v);
        (void)forward_verify_cohort(model, cand_lanes, nullptr, vf::precision::c_ds41_verify_nax, &cand_v);
        require_true(compare_exact_f32(exact_v, cand_v, "verify_nax R=15 cohort").equal,
                     "C_DS41_VERIFY_NAX cohort verify at R<16 must be 0-ULP identical to exact");
        require_true(verify_nax_seg_calls == seg_before && woa8_qmm_calls == woa8_qmm_before,
                     "R=15 must keep segmented MoE and WOA8 on the exact route");
    }

    // 2. R = 16 decode + zero-copy SessionTransaction rollback to EXACT (0 ULP).
    {
        constexpr int width = 16;
        std::vector<Session> exact_s, cand_s;
        exact_s.reserve(width);
        cand_s.reserve(width);
        std::vector<Session*> exact_p, cand_p;
        std::vector<uint64_t> marks;
        std::vector<int32_t> toks;
        std::vector<const SwaRingPage*> pages;
        for (int i = 0; i < width; ++i) {
            exact_s.emplace_back(cfg);
            cand_s.emplace_back(cfg);
            restore(exact_s.back(), i);
            restore(cand_s.back(), i);
            for (const auto& ring : cand_s.back().swa_rings) {
                mx::eval(ring.ring_array());
                pages.push_back(ring.page_identity(0));
            }
            mx::synchronize();
            marks.push_back(vf::transaction::savepoint(cand_s.back(), model, true));
            for (const auto& ring : cand_s.back().swa_rings) {
                require_true(ring.is_donatable_exclusive(), "a single-step savepoint must allow SWA donation");
            }
            exact_p.push_back(&exact_s.back());
            cand_p.push_back(&cand_s.back());
            toks.push_back((31 + i * 7) % cfg.vocab_size);
        }
        Array exact_lg(0.0f), cand_lg(0.0f);
        forward_decode_batch(model, exact_p, toks, nullptr, nullptr, vf::precision::exact, exact_lg);
        const auto moe_before = moe_fused::calls;
        const auto woa8_before = bf16_gemv::woa8_calls;
        const auto seg_before = verify_nax_seg_calls;
        const auto woa8_qmm_before = woa8_qmm_calls;
        forward_decode_batch(model, cand_p, toks, nullptr, nullptr, vf::precision::c_ds41_verify_nax, cand_lg);
        if (has_nax) {
            require_true(moe_fused::calls == moe_before, "R=16 decode must bypass scalar moe_fused");
            require_true(bf16_gemv::woa8_calls == woa8_before, "R=16 decode must bypass WOA8 GEMV");
            require_true(verify_nax_seg_calls == seg_before + static_cast<uint64_t>(cfg.num_layers),
                         "R=16 decode must record seg_nax hits on every layer");
            require_true(woa8_qmm_calls == woa8_qmm_before + static_cast<uint64_t>(cfg.num_layers),
                         "R=16 decode must record WOA8 QMM hits on every layer");
            const auto [rel_l2, max_abs] = diff_stats(cand_lg, exact_lg);
            std::printf("  [VerifyNAX] decode R=16 rel_L2=%.6f max_abs=%.6f\n", rel_l2, max_abs);
            require_true(rel_l2 < 0.25f && max_abs < 5.0f, "R=16 decode exceeded tolerance");
        } else {
            require_true(verify_nax_seg_calls == seg_before, "non-NAX decode must not hit seg_nax");
            require_true(woa8_qmm_calls == woa8_qmm_before, "non-NAX decode must not hit WOA8 QMM");
            require_true(compare_exact_f32(exact_lg, cand_lg, "verify_nax non-NAX R=16 decode").equal,
                         "non-NAX C_DS41_VERIFY_NAX decode must match EXACT at 0 ULP");
        }

        // Roll back the candidate cohort to the saved frontier and replay with EXACT at 0 ULP.
        size_t page = 0;
        for (int i = 0; i < width; ++i) {
            for (const auto& ring : cand_s[i].swa_rings) {
                require_true(ring.page_identity(0) == pages[page++], "single-step decode copied an SWA page");
            }
            vf::transaction::rollback(cand_s[i], marks[i]);
            vf::transaction::commit(cand_s[i], marks[i]);
            require_true(export_anchor(cand_s[i], identity) == anchors[i % anchors.size()],
                         "single-step rollback must restore the saved frontier bit for bit");
        }
        Array replay_lg(0.0f);
        forward_decode_batch(model, cand_p, toks, nullptr, nullptr, vf::precision::exact, replay_lg);
        require_true(compare_exact_f32(exact_lg, replay_lg, "verify_nax R=16 rollback replay").equal,
                     "SessionTransaction rollback from C_DS41_VERIFY_NAX to EXACT must be 0 ULP");
        std::puts("  [VerifyNAX] W=16 SWA pages stayed exclusive and rollback state and replay logits matched at 0 ULP");
    }

    // 3. R = 16, 32, 64, 128 cohort verify tolerance + rollback to EXACT (0 ULP).
    for (const auto& [width, rows] : std::array{std::pair{4, 16}, std::pair{16, 32},
                                                       std::pair{16, 64}, std::pair{32, 128}}) {
        std::vector<Session> exact_s, cand_s;
        exact_s.reserve(width);
        cand_s.reserve(width);
        std::vector<std::vector<int32_t>> inputs(width);
        std::vector<VerifyCohortLane> exact_lanes, cand_lanes;
        std::vector<uint64_t> marks;
        for (int i = 0; i < width; ++i) {
            exact_s.emplace_back(cfg);
            cand_s.emplace_back(cfg);
            restore(exact_s.back(), i);
            restore(cand_s.back(), i);
            marks.push_back(cand_s.back().save_turn_mark());
            const int len = rows / width;
            for (int r = 0; r < len; ++r) inputs[i].push_back((41 + i * 13 + r * 3) % cfg.vocab_size);
            exact_lanes.push_back({&exact_s[i], inputs[i], {}, len, {}});
            cand_lanes.push_back({&cand_s[i], inputs[i], {}, len, {}});
        }
        Array exact_v(0.0f), cand_v(0.0f);
        (void)forward_verify_cohort(model, exact_lanes, nullptr, vf::precision::exact, &exact_v);
        const auto moe_before = moe_fused::calls;
        const auto woa8_before = bf16_gemv::woa8_calls;
        const auto seg_before = verify_nax_seg_calls;
        const auto woa8_qmm_before = woa8_qmm_calls;
        (void)forward_verify_cohort(model, cand_lanes, nullptr, vf::precision::c_ds41_verify_nax, &cand_v);
        if (has_nax) {
            require_true(moe_fused::calls == moe_before, "cohort verify R>=16 must bypass scalar moe_fused");
            require_true(bf16_gemv::woa8_calls == woa8_before, "cohort verify R>=16 must bypass WOA8 GEMV");
            require_true(verify_nax_seg_calls == seg_before + static_cast<uint64_t>(cfg.num_layers),
                         "cohort verify R>=16 must record seg_nax hits on every layer");
            require_true(woa8_qmm_calls == woa8_qmm_before + static_cast<uint64_t>(cfg.num_layers),
                         "cohort verify R>=16 must record WOA8 QMM hits on every layer");
            const auto [rel_l2, max_abs] = diff_stats(cand_v, exact_v);
            std::printf("  [VerifyNAX] verify W=%d R=%d rel_L2=%.6f max_abs=%.6f\n", width, rows, rel_l2, max_abs);
            require_true(rel_l2 < 0.25f && max_abs < 5.0f, "cohort verify exceeded tolerance");
        } else {
            require_true(verify_nax_seg_calls == seg_before, "non-NAX cohort verify must not hit seg_nax");
            require_true(woa8_qmm_calls == woa8_qmm_before, "non-NAX cohort verify must not hit WOA8 QMM");
            require_true(compare_exact_f32(exact_v, cand_v, "verify_nax non-NAX cohort").equal,
                         "non-NAX C_DS41_VERIFY_NAX cohort verify must match EXACT at 0 ULP");
        }

        for (int i = 0; i < width; ++i) {
            cand_s[i].rollback_turn(marks[i]);
            cand_s[i].commit_turn(marks[i]);
        }
        Array replay_v(0.0f);
        (void)forward_verify_cohort(model, cand_lanes, nullptr, vf::precision::exact, &replay_v);
        require_true(compare_exact_f32(exact_v, replay_v, "verify_nax cohort rollback replay").equal,
                     "SessionTransaction cohort rollback from C_DS41_VERIFY_NAX to EXACT must be 0 ULP");
    }
    std::printf("  [VerifyNAX] PASSED\n");
}

void test_sparse_split_nax_decode() {
    const bool has_nax = mx::default_device() == mx::Device::gpu && mx::metal::is_nax_available();
    constexpr int num_heads = 64;
    constexpr int head_dim = 512;
    constexpr int swa_gs = 32;
    constexpr int global_gs = 16;
    constexpr int rope_dim = 64;
    constexpr int ring_size = 256;
    constexpr int bank_rows = 512;
    const auto calls = [] { return nax_sparse_split_calls(); };
    const Array inv_freqs = rope::inv_freqs_array(rope::compute_inv_freqs(rope_dim, 1000000.0f, 0, 1.0f, 32, 1));
    mx::eval(inv_freqs);

    // Poison recycled Metal buffers with NaN before NAX dispatches to catch any out-of-bounds 0*NaN read.
    {
        auto poison = mx::full({4, 64, 512}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16);
        mx::eval(poison);
        mx::synchronize();
    }

    auto verify_pair = [&](const std::vector<SparseAttnLane>& lanes, const Array& sink,
                           const Array* q_batched, const Array* topk_batched,
                           const Array* freqs_ptr, int rdim, const std::string& label,
                           bool expect_nax, bool check_all_zero = false,
                           SparseDecodeNax sparse_nax = SparseDecodeNax::wide) {
        const int h_cnt = q_batched ? q_batched->shape(1) : lanes[0].q.shape(1);
        const int d_cnt = q_batched ? q_batched->shape(2) : lanes[0].q.shape(2);
        const auto before = calls();
        auto exact_out = sparse_attn_split_gpu(lanes, sink, swa_gs, global_gs, q_batched, topk_batched,
                                               freqs_ptr, rdim);
        mx::eval(exact_out);
        require_true(calls() == before, label + ": exact path must not invoke NAX");

        auto nax_out = sparse_attn_split_gpu(lanes, sink, swa_gs, global_gs, q_batched, topk_batched,
                                             freqs_ptr, rdim, sparse_nax);
        mx::eval(nax_out);
        const uint64_t delta = calls() - before;
        if (!expect_nax) {
            require_true(delta == 0, label + ": fallback path must not increment NAX counter");
            require_true(compare_exact_bf16(exact_out, nax_out, label + " fallback 0-ULP").equal,
                         label + ": fallback path must be 0-ULP identical to exact");
            return;
        }
        require_true(delta == 1, label + ": NAX path did not increment call counter");

        // At small widths, check every row against stock attention followed by inverse RoPE.
        const int stock_rows = lanes.size() <= 4 ? static_cast<int>(lanes.size()) : 1;
        for (int row = 0; row < stock_rows; ++row) {
            const auto& lane = lanes[row];
            Array q = q_batched ? mx::slice(*q_batched, {row, 0, 0}, {row + 1, h_cnt, d_cnt}) : lane.q;
            Array topk = topk_batched ? mx::slice(*topk_batched, {row, 0}, {row + 1, topk_batched->shape(1)})
                                     : lane.topk_idxs;
            Array stock = sparse_attn_gpu(q, lane.swa_src, lane.global_main, topk, sink, lane.start_pos,
                                          lane.window_size, lane.ring_size, lane.swa_valid_start, lane.swa_base,
                                          lane.use_ring, lane.has_global, swa_gs, global_gs);
            if (freqs_ptr != nullptr && rdim > 0) {
                stock = rope::apply_partial_traditional_gpu(stock, *freqs_ptr, lane.start_pos, 1, rdim, true);
            }
            Array exact = mx::slice(exact_out, {row, 0, 0}, {row + 1, h_cnt, d_cnt});
            require_true(compare_exact_bf16(stock, exact, label + " exact vs stock").equal,
                         label + ": exact split path drifted from stock 0 ULP");
        }

        const size_t n = exact_out.size();
        const auto* rptr = exact_out.data<mx::bfloat16_t>();
        const auto* nptr = nax_out.data<mx::bfloat16_t>();
        double sq_err = 0.0, sq_ref = 0.0;
        float max_abs = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            const float rv = static_cast<float>(rptr[i]);
            const float nv = static_cast<float>(nptr[i]);
            require_true(std::isfinite(nv), label + ": non-finite output in NAX sparse split");
            if (check_all_zero) {
                require_true(nv == 0.0f, label + ": fully masked row must be exact zero");
            }
            const float d = std::fabs(nv - rv);
            max_abs = std::max(max_abs, d);
            sq_err += static_cast<double>(d) * d;
            sq_ref += static_cast<double>(rv) * rv;
        }
        const double rel_l2 = (sq_ref > 0.0) ? std::sqrt(sq_err / sq_ref) : std::sqrt(sq_err);
        if (sparse_nax == SparseDecodeNax::all_rows) {
            std::printf("  [Sparse Decode NAX operator] %s exact_hits=0 sparse_hits=%llu max_abs=%.6g rms_rel=%.4f%%\n",
                        label.c_str(), static_cast<unsigned long long>(delta), max_abs, 100 * rel_l2);
            require_true(max_abs < 0.005f && rel_l2 < 0.005, label + ": candidate exceeded tolerance");
            return;
        }
        require_true(max_abs <= 5e-3f, label + ": max_abs exceeded tolerance");
        require_true(rel_l2 <= 5e-3, label + ": rel_L2 exceeded tolerance");
    };

    const Array empty_q(0.0f);
    // 1. Compare the wide gate and the candidate on shared and independent KV buffers.
    for (int width : {1, 4, 6, 15, 16, 32}) {
        const bool expect_nax = has_nax && width >= kVerifyNaxMinRows;
        for (bool shared_kv : {false, true}) {
            const int kv_count = shared_kv ? 1 : width;
            std::vector<Array> swas, globs;
            swas.reserve(static_cast<size_t>(kv_count));
            globs.reserve(static_cast<size_t>(kv_count));
            for (int k = 0; k < kv_count; ++k) {
                swas.push_back(quant::pack_fp8_ue8m0_gpu(
                    synth_array({ring_size, head_dim}, mx::bfloat16, 9200u + width * 31u + k, 0.5f), swa_gs));
                globs.push_back(quant::pack_fp4_e4m3_gpu(
                    synth_array({bank_rows, head_dim}, mx::bfloat16, 9400u + width * 31u + k, 0.5f), global_gs));
            }
            auto q = synth_array({width, num_heads, head_dim}, mx::bfloat16, 9600u + width, 0.7f);
            auto sink = synth_array({num_heads}, mx::float32, 9700u + width, 2.0f);
            constexpr int topk_k = 137;  // non-multiple of 32 to stress tail zero-padding
            std::vector<int32_t> tk_vals(static_cast<size_t>(width) * topk_k);
            for (int w = 0; w < width; ++w) {
                for (int i = 0; i < topk_k; ++i) {
                    tk_vals[static_cast<size_t>(w) * topk_k + i] = ((i + w) % 19 == 0) ? -1 : ((i * 73 + w * 17) % bank_rows);
                }
            }
            Array topk(tk_vals.data(), {width, topk_k}, mx::int32);
            std::vector<SparseAttnLane> lanes;
            lanes.reserve(static_cast<size_t>(width));
            for (int w = 0; w < width; ++w) {
                const int ki = shared_kv ? 0 : w;
                const int pos = 4096 + w;
                lanes.push_back({empty_q, swas[ki], globs[ki], mx::slice(topk, {w, 0}, {w + 1, topk_k}),
                                 inv_freqs, pos, 128, ring_size, pos - 127, 0, true, true});
            }
            const auto label = "R=" + std::to_string(width) + (shared_kv ? " shared" : " independent");
            verify_pair(lanes, sink, &q, &topk, &inv_freqs, rope_dim, label, expect_nax);
            if (width <= 6) {
                verify_pair(lanes, sink, &q, &topk, &inv_freqs, rope_dim, label, has_nax,
                            false, SparseDecodeNax::all_rows);
            }
        }
    }

    // 2. Geometry fallbacks on NAX: H != 64 (H=32, D=512) and D != 512 (H=64, D=256) stay 0-ULP.
    for (const auto [fh, fd, name] : std::array<std::tuple<int, int, const char*>, 2>{
             {{32, 512, "fallback-H32-D512"}, {64, 256, "fallback-H64-D256"}}}) {
        auto swa = quant::pack_fp8_ue8m0_gpu(synth_array({ring_size, fd}, mx::bfloat16, 9750u + fh, 0.5f), swa_gs);
        auto glob = quant::pack_fp4_e4m3_gpu(synth_array({64, fd}, mx::bfloat16, 9760u + fd, 0.5f), global_gs);
        auto q = synth_array({2, fh, fd}, mx::bfloat16, 9770u + fh, 0.7f);
        auto sink = synth_array({fh}, mx::float32, 9780u + fd, 2.0f);
        Array tk = mx::reshape(mx::arange(64, mx::int32), {2, 32});
        std::vector<SparseAttnLane> flanes{
            {empty_q, swa, glob, mx::slice(tk, {0, 0}, {1, 32}), inv_freqs, 400, 128, ring_size, 273, 0, true, true},
            {empty_q, swa, glob, mx::slice(tk, {1, 0}, {2, 32}), inv_freqs, 401, 128, ring_size, 274, 0, true, true},
        };
        verify_pair(flanes, sink, &q, &tk, &inv_freqs, rope_dim, name, false);
    }

    // 3. Boundary cases: fully masked row, negative swa_origin causal draft steps, and ragged mixed cohort.
    {
        auto swa = quant::pack_fp8_ue8m0_gpu(synth_array({ring_size, head_dim}, mx::bfloat16, 9801u, 0.5f), swa_gs);
        auto glob = quant::pack_fp4_e4m3_gpu(synth_array({bank_rows, head_dim}, mx::bfloat16, 9802u, 0.5f), global_gs);
        auto sink = synth_array({num_heads}, mx::float32, 9803u, 2.0f);

        // 3a. Fully masked rows (all SWA expired, all global topk == -1) -> exact 0.0f.
        auto q_masked = synth_array({kVerifyNaxMinRows, num_heads, head_dim}, mx::bfloat16, 9804u, 0.7f);
        Array tk_masked = mx::full({1, 37}, -1, mx::int32);
        std::vector<SparseAttnLane> masked_lanes;
        masked_lanes.reserve(kVerifyNaxMinRows);
        for (int r = 0; r < kVerifyNaxMinRows; ++r) {
            masked_lanes.push_back({mx::slice(q_masked, {r, 0, 0}, {r + 1, num_heads, head_dim}),
                                    swa, glob, tk_masked, inv_freqs, 200 + r, 128, ring_size, 250 + r, 0, true, true});
        }
        verify_pair(masked_lanes, sink, nullptr, nullptr, &inv_freqs, rope_dim,
                    "nax-split fully-masked", has_nax, true);

        // 3b. Shared-SWA causal draft steps with 0 < start_pos < window_size - 1 (negative swa_origin half-block mask).
        auto q_draft = synth_array({kVerifyNaxMinRows, num_heads, head_dim}, mx::bfloat16, 9806u, 0.7f);
        Array tk_none = mx::full({1, 1}, -1, mx::int32);
        std::vector<SparseAttnLane> draft_lanes;
        draft_lanes.reserve(kVerifyNaxMinRows);
        for (int r = 0; r < kVerifyNaxMinRows; ++r) {
            draft_lanes.push_back({empty_q, swa, glob, tk_none, inv_freqs,
                                   17 + (r % 4), 128, ring_size, 0, 0, true, false});
        }
        verify_pair(draft_lanes, sink, &q_draft, nullptr, &inv_freqs, rope_dim,
                    "nax-split neg-swa-origin", has_nax);

        // 3c. Ragged mixed cohort: start_pos==0 SWA-only + tail-19 SWA+Global + fully-masked lane + no-RoPE check.
        auto q_rag = synth_array({kVerifyNaxMinRows, num_heads, head_dim}, mx::bfloat16, 9805u, 0.7f);
        std::vector<int32_t> tk19(19);
        for (int i = 0; i < 19; ++i) tk19[static_cast<size_t>(i)] = (i % 5 == 0) ? -1 : (i * 23 % bank_rows);
        Array tk_small(tk19.data(), {1, 19}, mx::int32);
        std::vector<SparseAttnLane> ragged_lanes;
        ragged_lanes.reserve(kVerifyNaxMinRows);
        for (int r = 0; r < kVerifyNaxMinRows; ++r) {
            auto q_row = mx::slice(q_rag, {r, 0, 0}, {r + 1, num_heads, head_dim});
            if (r % 3 == 0) {
                ragged_lanes.push_back({q_row, swa, glob, tk_none, inv_freqs, 0, 128, ring_size, 0, 0, true, false});
            } else if (r % 3 == 1) {
                ragged_lanes.push_back({q_row, swa, glob, tk_small, inv_freqs, 512, 19, ring_size, 494, 0, true, true});
            } else {
                ragged_lanes.push_back({q_row, swa, glob, tk_masked, inv_freqs, 300, 64, ring_size, 310, 0, true, true});
            }
        }
        verify_pair(ragged_lanes, sink, nullptr, nullptr, &inv_freqs, rope_dim, "nax-split ragged-rope", has_nax);
        verify_pair(ragged_lanes, sink, nullptr, nullptr, nullptr, 0, "nax-split ragged-norope", has_nax);
    }

    // 3d. Adversarial 1-pass NAX decode checks: NaN-poisoned KV pools, non-aligned short tails,
    //     empty-tile skipping, +2B/+4B unaligned slice views, wide R=128 cohort and FP32 oracle checks.
    if (has_nax) {
        constexpr int window = 48, adv_rows = 5;
        auto q_adv = synth_array({adv_rows, num_heads, head_dim}, mx::bfloat16, 9810u, 0.8f);
        auto sink_adv = synth_array({num_heads}, mx::float32, 9811u, 1.5f);
        auto swa_clean = quant::pack_fp8_ue8m0_gpu(
            synth_array({ring_size, head_dim}, mx::bfloat16, 9812u, 0.6f), swa_gs);
        auto global_clean = quant::pack_fp4_e4m3_gpu(
            synth_array({bank_rows, head_dim}, mx::bfloat16, 9813u, 0.5f), global_gs);
        mx::eval(q_adv, sink_adv, swa_clean, global_clean);
        const int swa_stride = swa_clean.shape(1);
        const int global_stride = global_clean.shape(1);

        // Poison unseen SWA rows (>= 64) and unreferenced global rows (>= 128).
        std::vector<uint8_t> swa_poison_vec(
            swa_clean.data<uint8_t>(), swa_clean.data<uint8_t>() + swa_clean.size());
        for (int row = 64; row < ring_size; ++row) {
            std::fill_n(swa_poison_vec.data() + static_cast<size_t>(row) * swa_stride, swa_stride, uint8_t{0x7f});
        }
        const Array swa_poison(swa_poison_vec.data(), {ring_size, swa_stride}, mx::uint8);

        std::vector<uint8_t> global_poison_vec(
            global_clean.data<uint8_t>(), global_clean.data<uint8_t>() + global_clean.size());
        for (int row = 128; row < bank_rows; ++row) {
            std::fill_n(global_poison_vec.data() + static_cast<size_t>(row) * global_stride,
                        global_stride, uint8_t{0xff});
        }
        const Array global_poison(global_poison_vec.data(), {bank_rows, global_stride}, mx::uint8);

        for (int top : {1, 15, 17, 31, 33, 37}) {
            std::vector<int32_t> ids(static_cast<size_t>(adv_rows) * top, -1);
            for (int r = 0; r < adv_rows; ++r) {
                for (int i = 0; i < top; ++i) {
                    if (top > 32 && i >= 16 && i < 32) continue;  // all-masked middle tile
                    if ((i + r) % 5 != 0) {
                        ids[static_cast<size_t>(r) * top + i] = (31 * i + 7 * r) % 128;
                    }
                }
            }
            const Array tk_adv(ids.data(), {adv_rows, top}, mx::int32);
            std::vector<SparseAttnLane> clean_lanes, poison_lanes;
            clean_lanes.reserve(adv_rows);
            poison_lanes.reserve(adv_rows);
            for (int r = 0; r < adv_rows; ++r) {
                const int pos = 55 + (r % 5);  // all live SWA rows stay in [8..59] (< 64)
                clean_lanes.push_back({empty_q, swa_clean, global_clean, mx::slice(tk_adv, {r, 0}, {r + 1, top}),
                                       inv_freqs, pos, window, ring_size, pos - window + 1, 0, true, true});
                poison_lanes.push_back({empty_q, swa_poison, global_poison, mx::slice(tk_adv, {r, 0}, {r + 1, top}),
                                        inv_freqs, pos, window, ring_size, pos - window + 1, 0, true, true});
            }
            const auto before = calls();
            auto clean_out = sparse_attn_decode_nax_gpu(clean_lanes, sink_adv, swa_gs, global_gs,
                                                        &q_adv, &tk_adv, &inv_freqs, rope_dim);
            auto poison_out = sparse_attn_decode_nax_gpu(poison_lanes, sink_adv, swa_gs, global_gs,
                                                         &q_adv, &tk_adv, &inv_freqs, rope_dim);
            mx::eval(clean_out, poison_out);
            const std::string tag = "nax-decode NaN-poisoned tail top=" + std::to_string(top);
            require_true(calls() == before, tag + " direct decode NAX call");
            require_true(compare_exact_bf16(clean_out, poison_out, tag).equal, tag + " exact parity");
            const auto* pdata = poison_out.data<mx::bfloat16_t>();
            for (size_t i = 0; i < poison_out.size(); ++i) {
                require_true(std::isfinite(float(pdata[i])), tag + " must stay finite");
            }

            if (top == 37) {
                // Empty-tile skipping parity against compact {adv_rows, 21} indices.
                std::vector<int32_t> compact_ids(static_cast<size_t>(adv_rows) * 21, -1);
                for (int r = 0; r < adv_rows; ++r) {
                    std::copy_n(ids.data() + static_cast<size_t>(r) * top, 16,
                                compact_ids.data() + static_cast<size_t>(r) * 21);
                    std::copy_n(ids.data() + static_cast<size_t>(r) * top + 32, 5,
                                compact_ids.data() + static_cast<size_t>(r) * 21 + 16);
                }
                const Array tk_compact(compact_ids.data(), {adv_rows, 21}, mx::int32);
                std::vector<SparseAttnLane> compact_lanes;
                compact_lanes.reserve(adv_rows);
                for (int r = 0; r < adv_rows; ++r) {
                    const int pos = 55 + (r % 5);
                    compact_lanes.push_back({empty_q, swa_poison, global_poison,
                                             mx::slice(tk_compact, {r, 0}, {r + 1, 21}),
                                             inv_freqs, pos, window, ring_size, pos - window + 1, 0, true, true});
                }
                auto compact_out = sparse_attn_decode_nax_gpu(compact_lanes, sink_adv, swa_gs, global_gs,
                                                              &q_adv, &tk_compact, &inv_freqs, rope_dim);
                require_true(compare_exact_bf16(poison_out, compact_out, tag + " compact empty-tile").equal,
                             tag + " compact empty-tile parity");

                // Unaligned contiguous slice views (+2B SWA, +4B global) must match aligned buffers at 0 ULP.
                auto swa_padded = mx::concatenate(
                    {mx::full({2}, uint8_t{0x7f}, mx::uint8), mx::reshape(swa_poison, {-1})}, 0);
                auto global_padded = mx::concatenate(
                    {mx::full({4}, uint8_t{0xff}, mx::uint8), mx::reshape(global_poison, {-1})}, 0);
                auto swa_unaligned = mx::reshape(
                    mx::slice(swa_padded, {2}, {2 + static_cast<int>(swa_poison.size())}), swa_poison.shape());
                auto global_unaligned = mx::reshape(
                    mx::slice(global_padded, {4}, {4 + static_cast<int>(global_poison.size())}),
                    global_poison.shape());
                mx::eval(swa_padded, global_padded, swa_unaligned, global_unaligned);
                require_true(swa_unaligned.flags().row_contiguous && global_unaligned.flags().row_contiguous,
                             tag + " unaligned views must remain row-contiguous");
                const auto swa_byte_off =
                    reinterpret_cast<std::uintptr_t>(swa_unaligned.data<uint8_t>()) -
                    reinterpret_cast<std::uintptr_t>(swa_padded.data<uint8_t>());
                const auto global_byte_off =
                    reinterpret_cast<std::uintptr_t>(global_unaligned.data<uint8_t>()) -
                    reinterpret_cast<std::uintptr_t>(global_padded.data<uint8_t>());
                require_true(swa_byte_off == 2u && global_byte_off == 4u,
                             tag + " slice views must preserve exact +2B/+4B byte offsets");
                std::vector<SparseAttnLane> unaligned_lanes;
                unaligned_lanes.reserve(adv_rows);
                for (int r = 0; r < adv_rows; ++r) {
                    const int pos = 55 + (r % 5);
                    unaligned_lanes.push_back({empty_q, swa_unaligned, global_unaligned,
                                               mx::slice(tk_adv, {r, 0}, {r + 1, top}),
                                               inv_freqs, pos, window, ring_size, pos - window + 1, 0, true, true});
                }
                auto unaligned_out = sparse_attn_decode_nax_gpu(unaligned_lanes, sink_adv, swa_gs, global_gs,
                                                                &q_adv, &tk_adv, &inv_freqs, rope_dim);
                require_true(compare_exact_bf16(poison_out, unaligned_out, tag + " unaligned slice").equal,
                             tag + " unaligned slice parity");

                // Check the exact split reference and the wide route fallback below 16 rows.
                auto exact_ref = sparse_attn_split_gpu(clean_lanes, sink_adv, swa_gs, global_gs,
                                                       &q_adv, &tk_adv, &inv_freqs, rope_dim);
                auto gated_ref = sparse_attn_split_gpu(clean_lanes, sink_adv, swa_gs, global_gs,
                                                       &q_adv, &tk_adv, &inv_freqs, rope_dim, SparseDecodeNax::wide);
                mx::eval(exact_ref, gated_ref);
                require_true(compare_exact_bf16(exact_ref, gated_ref, tag + " R<16 gate fallback").equal,
                             tag + " R<16 gate must fall back to 0-ULP scalar split");
                const auto* ep = exact_ref.data<mx::bfloat16_t>();
                const auto* np = clean_out.data<mx::bfloat16_t>();
                auto bf_ord = [](mx::bfloat16_t v) -> int32_t {
                    uint16_t u = 0;
                    std::memcpy(&u, &v, sizeof(u));
                    return (u & 0x8000u) ? (0x8000 - static_cast<int32_t>(u)) : static_cast<int32_t>(u);
                };
                {
                    double sq_err = 0.0, sq_ref = 0.0;
                    float max_abs = 0.0f;
                    int32_t max_ulp_sig = 0;
                    int sign_flips = 0;
                    for (size_t i = 0; i < exact_ref.size(); ++i) {
                        const float rv = float(ep[i]);
                        const float nv = float(np[i]);
                        const float d = std::fabs(nv - rv);
                        max_abs = std::max(max_abs, d);
                        sq_err += static_cast<double>(d) * d;
                        sq_ref += static_cast<double>(rv) * rv;
                        if (std::fabs(rv) >= 5e-2f) {
                            max_ulp_sig = std::max(max_ulp_sig, std::abs(bf_ord(np[i]) - bf_ord(ep[i])));
                        }
                        if (std::fabs(rv) >= 1e-3f &&
                            ((rv > 0.0f && nv < 0.0f) || (rv < 0.0f && nv > 0.0f))) {
                            ++sign_flips;
                        }
                    }
                    const double rel_l2 = (sq_ref > 0.0) ? std::sqrt(sq_err / sq_ref) : std::sqrt(sq_err);
                    std::printf("  [NAX Decode ExactRef] rel_L2=%.3e max_abs=%.3e max_ulp(|r|>=5e-2)=%d sign_flips=%d\n",
                                rel_l2, max_abs, max_ulp_sig, sign_flips);
                    require_true(max_abs <= 2e-3f, tag + " exact-ref max_abs exceeded 2e-3");
                    require_true(rel_l2 <= 3e-3, tag + " exact-ref rel_L2 exceeded 3e-3");
                    require_true(max_ulp_sig <= 2, tag + " exact-ref max_ulp(|r|>=5e-2) exceeded 2");
                    require_true(sign_flips == 0, tag + " exact-ref sign_flips must be 0");
                }

                // Independent host FP32 oracle: dot products, attn_sink softmax, PV and inverse partial RoPE.
                {
                    std::vector<float> swa_vals(static_cast<size_t>(ring_size) * head_dim);
                    std::vector<float> glob_vals(static_cast<size_t>(bank_rows) * head_dim);
                    for (int row = 0; row < ring_size; ++row) {
                        const auto* packed = swa_clean.data<uint8_t>() + static_cast<size_t>(row) * swa_stride;
                        for (int d = 0; d < head_dim; ++d) {
                            swa_vals[static_cast<size_t>(row) * head_dim + d] =
                                std::ldexp(quant::e4m3fn_to_f32(packed[d]), int(packed[head_dim + d / swa_gs]) - 127);
                        }
                    }
                    for (int row = 0; row < bank_rows; ++row) {
                        const auto* packed = global_clean.data<uint8_t>() + static_cast<size_t>(row) * global_stride;
                        for (int d = 0; d < head_dim; ++d) {
                            const unsigned nibble = (packed[d / 2] >> ((d % 2) * 4)) & 15u;
                            glob_vals[static_cast<size_t>(row) * head_dim + d] =
                                quant::e2m1fn_to_f32(nibble) *
                                quant::e4m3fn_to_f32(packed[head_dim / 2 + d / global_gs]);
                        }
                    }
                    const auto* qp = q_adv.data<mx::bfloat16_t>();
                    const auto* sink_p = sink_adv.data<float>();
                    const auto* freq_p = inv_freqs.data<float>();
                    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
                    const int nope_dim = head_dim - rope_dim;

                    double sq_err = 0.0, sq_ref = 0.0;
                    float max_abs = 0.0f;
                    int32_t max_ulp_sig = 0;
                    int sign_flips = 0;
                    for (int r = 0; r < adv_rows; ++r) {
                        const int pos = 55 + (r % 5);
                        std::vector<const float*> keys;
                        keys.reserve(static_cast<size_t>(window + top));
                        for (int kp = pos - window + 1; kp <= pos; ++kp) {
                            keys.push_back(swa_vals.data() + static_cast<size_t>(kp % ring_size) * head_dim);
                        }
                        for (int i = 0; i < top; ++i) {
                            const int id = ids[static_cast<size_t>(r) * top + i];
                            if (id >= 0) keys.push_back(glob_vals.data() + static_cast<size_t>(id) * head_dim);
                        }
                        for (int h = 0; h < num_heads; ++h) {
                            const size_t q_off = (static_cast<size_t>(r) * num_heads + h) * head_dim;
                            std::vector<float> logits(keys.size());
                            float max_l = sink_p[h];
                            for (size_t k = 0; k < keys.size(); ++k) {
                                float dot = 0.0f;
                                for (int d = 0; d < head_dim; ++d) {
                                    dot += float(qp[q_off + d]) * keys[k][d];
                                }
                                logits[k] = dot * sm_scale;
                                max_l = std::max(max_l, logits[k]);
                            }
                            float denom = std::exp(sink_p[h] - max_l);
                            std::vector<float> probs(keys.size());
                            for (size_t k = 0; k < keys.size(); ++k) {
                                probs[k] = std::exp(logits[k] - max_l);
                                denom += probs[k];
                            }
                            std::array<float, head_dim> ref_h{};
                            for (size_t k = 0; k < keys.size(); ++k) {
                                const float w = probs[k] / denom;
                                for (int d = 0; d < head_dim; ++d) {
                                    ref_h[d] += w * keys[k][d];
                                }
                            }
                            for (int p = 0; p < rope_dim / 2; ++p) {
                                const int d0 = nope_dim + 2 * p;
                                const float angle = static_cast<float>(pos) * freq_p[p];
                                const float c = std::cos(angle);
                                const float s = -std::sin(angle);
                                const float re = ref_h[d0];
                                const float im = ref_h[d0 + 1];
                                ref_h[d0] = re * c - im * s;
                                ref_h[d0 + 1] = re * s + im * c;
                            }
                            for (int d = 0; d < head_dim; ++d) {
                                const float rv = ref_h[d];
                                const float nv = float(np[q_off + d]);
                                const float diff = std::fabs(nv - rv);
                                max_abs = std::max(max_abs, diff);
                                sq_err += static_cast<double>(diff) * diff;
                                sq_ref += static_cast<double>(rv) * rv;
                                if (std::fabs(rv) >= 5e-2f) {
                                    max_ulp_sig = std::max(
                                        max_ulp_sig, std::abs(bf_ord(np[q_off + d]) - bf_ord(mx::bfloat16_t(rv))));
                                }
                                if (std::fabs(rv) >= 1e-3f &&
                                    ((rv > 0.0f && nv < 0.0f) || (rv < 0.0f && nv > 0.0f))) {
                                    ++sign_flips;
                                }
                            }
                        }
                    }
                    const double rel_l2 = (sq_ref > 0.0) ? std::sqrt(sq_err / sq_ref) : std::sqrt(sq_err);
                    std::printf("  [NAX Decode HostFP32] rel_L2=%.3e max_abs=%.3e max_ulp(|r|>=5e-2)=%d sign_flips=%d\n",
                                rel_l2, max_abs, max_ulp_sig, sign_flips);
                    require_true(max_abs <= 2e-3f, tag + " host-fp32 max_abs exceeded 2e-3");
                    require_true(rel_l2 <= 3e-3, tag + " host-fp32 rel_L2 exceeded 3e-3");
                    require_true(max_ulp_sig <= 2, tag + " host-fp32 max_ulp(|r|>=5e-2) exceeded 2");
                    require_true(sign_flips == 0, tag + " host-fp32 sign_flips must be 0");
                }
            }
        }

        // Wide cohort R=128 across W=32 distinct-seed sessions with 4 consecutive shared-KV rows
        // per session so shared-KV groups straddle multi-chunk boundaries (rows 42|43 and 85|86).
        {
            constexpr int w32 = 32, rows_per_session = 4, r128 = w32 * rows_per_session, tk_w = 37;
            std::vector<Array> swas32, globs32;
            swas32.reserve(w32);
            globs32.reserve(w32);
            for (int w = 0; w < w32; ++w) {
                swas32.push_back(quant::pack_fp8_ue8m0_gpu(
                    synth_array({ring_size, head_dim}, mx::bfloat16, 9840u + static_cast<uint32_t>(w), 0.55f),
                    swa_gs));
                globs32.push_back(quant::pack_fp4_e4m3_gpu(
                    synth_array({128, head_dim}, mx::bfloat16, 9900u + static_cast<uint32_t>(w), 0.5f),
                    global_gs));
            }
            auto q128 = synth_array({r128, num_heads, head_dim}, mx::bfloat16, 9830u, 0.7f);
            std::vector<int32_t> tk128_v(static_cast<size_t>(r128) * tk_w);
            for (int r = 0; r < r128; ++r) {
                for (int i = 0; i < tk_w; ++i) {
                    tk128_v[static_cast<size_t>(r) * tk_w + i] = ((i + r) % 13 == 0) ? -1 : ((i * 29 + r * 11) % 128);
                }
            }
            Array tk128(tk128_v.data(), {r128, tk_w}, mx::int32);
            std::vector<SparseAttnLane> lanes128;
            lanes128.reserve(r128);
            for (int r = 0; r < r128; ++r) {
                const int w = r / rows_per_session;
                const int pos = 55 + (r % rows_per_session);
                lanes128.push_back({empty_q, swas32[w], globs32[w], mx::slice(tk128, {r, 0}, {r + 1, tk_w}),
                                    inv_freqs, pos, window, ring_size, pos - window + 1, 0, true, true});
            }
            verify_pair(lanes128, sink_adv, &q128, &tk128, &inv_freqs, rope_dim, "nax-decode W=32 R=128", true);

            // Explicitly verify chunk-boundary rows (first, straddled 42/43 and 85/86, last) against stock attention.
            auto nax128 = sparse_attn_split_gpu(lanes128, sink_adv, swa_gs, global_gs,
                                                &q128, &tk128, &inv_freqs, rope_dim, SparseDecodeNax::wide);
            mx::eval(nax128);
            for (int row : {0, 42, 43, 85, 86, 127}) {
                const auto& l = lanes128[static_cast<size_t>(row)];
                Array q_r = mx::slice(q128, {row, 0, 0}, {row + 1, num_heads, head_dim});
                Array tk_r = mx::slice(tk128, {row, 0}, {row + 1, tk_w});
                Array stock_r = sparse_attn_gpu(q_r, l.swa_src, l.global_main, tk_r, sink_adv,
                                                l.start_pos, l.window_size, l.ring_size,
                                                l.swa_valid_start, l.swa_base, l.use_ring, l.has_global,
                                                swa_gs, global_gs);
                stock_r = rope::apply_partial_traditional_gpu(stock_r, inv_freqs, l.start_pos, 1, rope_dim, true);
                Array nax_r = mx::slice(nax128, {row, 0, 0}, {row + 1, num_heads, head_dim});
                mx::eval(stock_r, nax_r);
                const auto* sp = stock_r.data<mx::bfloat16_t>();
                const auto* np_r = nax_r.data<mx::bfloat16_t>();
                double sq_e = 0.0, sq_r = 0.0;
                float ma = 0.0f;
                for (size_t i = 0; i < stock_r.size(); ++i) {
                    const float rv = float(sp[i]);
                    const float nv = float(np_r[i]);
                    const float d = std::fabs(nv - rv);
                    ma = std::max(ma, d);
                    sq_e += static_cast<double>(d) * d;
                    sq_r += static_cast<double>(rv) * rv;
                }
                const double rl2 = (sq_r > 0.0) ? std::sqrt(sq_e / sq_r) : std::sqrt(sq_e);
                require_true(ma <= 5e-3f && rl2 <= 5e-3,
                             "nax-decode W=32 R=128 boundary row=" + std::to_string(row) + " exceeded tolerance");
            }
        }
    }

    // 4. Route decode and target verification independently of the projection row threshold.
    {
        auto cfg = Config::mini_4();
        cfg.num_heads = 64;
        cfg.head_dim = 512;
        cfg.rope_head_dim = 64;
        cfg.o_groups = 4;
        cfg.engram_layers.clear();
        auto model = build_mini_model(cfg, 9881u);
        const SnapshotIdentity identity{9883u, config_digest(cfg), vf::precision::exact, kSnapshotVersion};
        Session seed_session(cfg);
        std::vector<Session*> seed_lanes{&seed_session};
        std::vector<Array> seed_logits;
        std::vector<int32_t> prompt(static_cast<size_t>(cfg.window_size) + 4);
        std::iota(prompt.begin(), prompt.end(), 11);
        forward_prefill_cohort(model, seed_lanes, {{prompt, {}, true, false, false}}, nullptr,
                               vf::precision::exact, false, seed_logits);
        const auto blocks = export_blocks(seed_session, identity);
        const auto anchor = export_anchor(seed_session, identity);

        const auto run_case = [&](const std::string& label, int width, int rows, bool single_step,
                                  bool expect_nax, auto&& step) {
            std::vector<Session> sessions;
            sessions.reserve(static_cast<size_t>(width));
            std::vector<Session*> lanes;
            std::vector<uint64_t> marks;
            for (int i = 0; i < width; ++i) {
                auto& session = sessions.emplace_back(cfg);
                import_snapshot(session, blocks, anchor, identity);
                marks.push_back(vf::transaction::savepoint(session, model, single_step));
                lanes.push_back(&session);
            }
            auto reset = [&] {
                for (int i = 0; i < width; ++i) {
                    vf::transaction::rollback(sessions[i], marks[i]);
                }
            };

            const auto before = calls();
            const auto seg_before = verify_nax_seg_calls;
            const auto woa8_before = woa8_qmm_calls;
            Array cand = step(lanes, vf::precision::c_ds41_verify_nax);
            mx::eval(cand);
            const auto hits = calls() - before;
            require_true((hits > 0) == expect_nax, label + ": unexpected NAX sparse attention count");
            if (rows < kVerifyNaxMinRows) {
                require_true(verify_nax_seg_calls == seg_before && woa8_qmm_calls == woa8_before,
                             label + ": small batches must keep weight projections exact");
            }
            const auto* cand_data = cand.data<float>();
            for (size_t i = 0; i < cand.size(); ++i) {
                require_true(std::isfinite(cand_data[i]), label + ": candidate produced non-finite logits");
            }

            reset();
            Array exact = step(lanes, vf::precision::exact);
            require_true(calls() == before + hits, label + ": exact plan used NAX sparse attention");
            sessions.clear();
            for (int i = 0; i < width; ++i) {
                auto& session = sessions.emplace_back(cfg);
                import_snapshot(session, blocks, anchor, identity);
                lanes[i] = &session;
            }
            Array fresh = step(lanes, vf::precision::exact);
            require_true(calls() == before + hits, label + ": fresh exact plan used NAX sparse attention");
            require_true(compare_exact_f32(fresh, exact, label).equal, label + ": exact rollback must match at 0 ULP");
            if (!expect_nax) {
                require_true(compare_exact_f32(fresh, cand, label).equal, label + ": fallback must match at 0 ULP");
            }
            std::printf("  [NAX Sparse Split Decode] %s R=%d sparse_hits=%llu exact_hits=0\n",
                        label.c_str(), rows, static_cast<unsigned long long>(hits));
        };

        for (int width : {1, 4, 8, 15, 16}) {
            std::vector<int32_t> tokens(static_cast<size_t>(width));
            std::iota(tokens.begin(), tokens.end(), 19);
            run_case("decode", width, width, true, has_nax && width >= kVerifyNaxMinRows,
                     [&](auto& lanes, auto plan) {
                Array logits(0.0f);
                forward_decode_batch(model, lanes, tokens, nullptr, nullptr, plan, logits);
                return logits;
            });
        }
        const sampling::Params sample{314159, 12, 1.0f, sampling::top_p_one, 3, 0};
        for (int rows : {2, 3, 4, 16}) {
            std::vector<int32_t> tokens(static_cast<size_t>(rows));
            std::iota(tokens.begin(), tokens.end(), 22);
            for (const auto* params : {static_cast<const sampling::Params*>(nullptr), &sample}) {
                run_case(params ? "sampled verify" : "single verify", 1, rows, false,
                         has_nax && !params && rows >= kVerifyNaxMinRows,
                         [&](auto& lanes, auto plan) {
                    Array logits(0.0f);
                    (void)forward_verify_step(model, *lanes[0], tokens, nullptr, nullptr, plan, 1, {},
                                              &logits, false, params);
                    return logits;
                });
            }
        }
        for (const auto& lengths : {std::array{1, 1, 1, 1}, std::array{1, 2, 2, 3},
                                    std::array{2, 3, 3, 4}, std::array{4, 4, 4, 4}}) {
            const int rows = std::accumulate(lengths.begin(), lengths.end(), 0);
            run_case("cohort verify", 4, rows, false, has_nax && rows >= kVerifyNaxMinRows,
                     [&](auto& lanes, auto plan) {
                std::array<std::array<int32_t, 4>, 4> tokens{};
                std::array<VerifyCohortLane, 4> verify{};
                for (size_t i = 0; i < verify.size(); ++i) {
                    std::iota(tokens[i].begin(), tokens[i].end(), 31 + static_cast<int>(i) * 7);
                    verify[i] = {lanes[i], std::span(tokens[i]).first(static_cast<size_t>(lengths[i])), {}, 1, {}};
                }
                Array logits(0.0f);
                (void)forward_verify_cohort(model, verify, nullptr, plan, &logits, false);
                return logits;
            });
        }
    }

    // 5. Thread-local isolation: mutating or resetting nax_sparse_split_calls() on thread A
    //    must not affect thread B.
    {
        const uint64_t saved = nax_sparse_split_calls();
        nax_sparse_split_calls() = 42u;
        uint64_t seen_on_worker = 999u;
        std::thread worker([&] {
            seen_on_worker = nax_sparse_split_calls();
            nax_sparse_split_calls() = 7u;
            nax_sparse_split_calls() = 0u;
        });
        worker.join();
        require_true(seen_on_worker == 0u, "worker thread must start with zero thread_local counter");
        require_true(nax_sparse_split_calls() == 42u, "worker thread reset must not affect caller thread");
        nax_sparse_split_calls() = saved;
    }

    std::printf("[NAX Sparse Split Decode] PASS\n");
}

void test_moe_gate_prewarm() {
    {
        const auto bf16_gate = synth_array({384, 5120}, mx::bfloat16, 9540u, 0.05f);
        const auto fp32_gate = synth_array({384, 5120}, mx::float32, 9541u, 0.05f);
        mx::eval(bf16_gate, fp32_gate);
        const auto quant_gate = mx::quantize(synth_array({384, 5120}, mx::bfloat16, 9542u, 0.25f),
                                             64, 8, "affine");
        mx::eval(quant_gate);
        enum Gate { bf16, fp32, quantized };
        struct Case {
            const char* name;
            std::array<Gate, 2> gates;
            std::set<mx::Dtype> four_row;
            std::set<mx::Dtype> single_pass;
        };
        const auto gate_config = Config::production_40();
        const auto gate_model = [&](const std::optional<std::array<Gate, 2>>& gates) {
            Weights w;
            w.defaults = Quant{64, 8};
            for (int layer = 0; gates && layer < gate_config.num_layers; ++layer) {
                const auto key = "language_model.layers." + std::to_string(layer) + ".ffn.gate";
                const Gate gate = (*gates)[static_cast<size_t>(layer % 2)];
                if (gate == quantized) {
                    w.tensors.insert_or_assign(key + ".weight", quant_gate[0]);
                    w.tensors.insert_or_assign(key + ".scales", quant_gate[1]);
                    w.tensors.insert_or_assign(key + ".biases", quant_gate[2]);
                    w.overrides.insert_or_assign(key, Quant{64, 8});
                } else {
                    w.tensors.insert_or_assign(key + ".weight", gate == bf16 ? bf16_gate : fp32_gate);
                }
            }
            return Model(gate_config, std::move(w), "language_model");
        };
        const std::vector<std::string> prefixes{"language_model.layers.0.ffn.gate", "language_model.layers.1.ffn.gate"};
        const size_t without_gates = prewarm_decode(gate_model(std::nullopt)).dispatches;
        for (const auto& c : std::to_array<Case>({
                 {"BF16", {bf16, bf16}, {mx::bfloat16}, {mx::bfloat16}},
                 {"quantized", {quantized, quantized}, {mx::float32}, {}},
                 {"BF16 and quantized", {bf16, quantized}, {mx::bfloat16, mx::float32}, {mx::bfloat16}},
                 {"BF16 and FP32", {bf16, fp32}, {mx::bfloat16, mx::float32}, {mx::bfloat16, mx::float32}},
             })) {
            const std::string label = std::string(c.name) + " gate prewarm";
            const auto gate_case = gate_model(c.gates);
            const auto dtypes = moe_gate_kernel_dtypes(gate_case.weights, prefixes);
            require_true(dtypes.four_row == c.four_row && dtypes.single_pass == c.single_pass,
                         label + " kernel weight types");
            const auto four_row_calls = moe_gate_four_row_calls;
            const auto single_pass_calls = moe_gate_single_pass_calls;
            // A quantized gate also warms three affine row widths.
            const auto gate_stats = prewarm_decode(gate_case);
            const size_t gate_dispatches = gate_stats.dispatches - 3u * gate_stats.affine_shapes - without_gates;
            require_true(gate_dispatches == 4u * c.four_row.size() + 7u * c.single_pass.size(),
                         label + " must dispatch each reachable kernel variant once, got " +
                             std::to_string(gate_dispatches));
            require_true(moe_gate_four_row_calls == four_row_calls && moe_gate_single_pass_calls == single_pass_calls,
                         label + " must restore the gate counters");
            for (const auto& prefix : prefixes) {
                const auto& w = gate_case.weights;
                for (int rows = 5; rows <= 19; ++rows) {
                    const auto x = synth_array({rows, 5120}, mx::bfloat16, 9543u + static_cast<uint32_t>(rows), 0.5f);
                    mx::eval(x);
                    const auto four = moe_gate_four_row_calls;
                    const auto single = moe_gate_single_pass_calls;
                    const auto got = moe_gate_cohort_logits(x, std::vector<int>(static_cast<size_t>(rows), 1), w,
                                                            prefix, true);
                    for (const auto dtype : {mx::float32, mx::bfloat16}) {
                        const size_t i = dtype == mx::bfloat16;
                        require_true((moe_gate_four_row_calls[i] == four[i] || dtypes.four_row.contains(dtype)) &&
                                     (moe_gate_single_pass_calls[i] == single[i] || dtypes.single_pass.contains(dtype)),
                                     label + " must cover the kernel of " + std::to_string(rows) + " rows");
                    }
                    const bool quantized_gate = w.has(prefix + ".scales");
                    require_true((moe_gate_single_pass_calls != single) == (!quantized_gate && rows <= 16),
                                 label + " single-pass dispatch at " + std::to_string(rows) + " rows");
                    require_true((moe_gate_four_row_calls != four) == (rows > 16 || (quantized_gate && rows == 16)),
                                 label + " four-row dispatch at " + std::to_string(rows) + " rows");
                    const auto ref = linear_f32_quant_aware(x, w, prefix, true);
                    require_true(mx::array_equal(mx::view(got, mx::uint32), mx::view(ref, mx::uint32)).item<bool>(),
                                 label + " logits must match MLX at " + std::to_string(rows) + " rows");
                }
            }
        }
    }
    {
        auto gate_w = synth_array({384, 5120}, mx::float32, 9550u, 0.05f);
        mx::eval(gate_w);
        for (const int rows : {1, 4, 6, 8, 10, 15, 16}) {
            auto x = synth_array({rows, 5120}, mx::bfloat16, 9560u + static_cast<uint32_t>(rows), 0.5f);
            mx::eval(x);
            auto got_gate = moe_gate_four_row_logits(x, gate_w);
            auto ref_gate = linear_f32_rows(mx::astype(x, mx::float32), mx::transpose(gate_w), true);
            mx::eval(got_gate, ref_gate);
            require_true(mx::array_equal(mx::view(got_gate, mx::uint32),
                                         mx::view(ref_gate, mx::uint32)).item<bool>(),
                         "post-prewarm moe_gate_four_row_logits 0 ULP at R=" + std::to_string(rows));
        }
    }

    {
        auto flat_w = synth_array({384 * 5120 + 1}, mx::float32, 9577u, 0.05f);
        auto w = mx::reshape(mx::slice(flat_w, {1}, {384 * 5120 + 1}), {384, 5120});
        mx::eval(w);
        require_true(w.offset() == 4 && w.flags().row_contiguous, "gate weight must have a 4-byte offset");
        for (const int rows : {8, 12, 16}) {
            auto flat_x = synth_array({rows * 5120 + 2}, mx::bfloat16, 9580u + rows, 0.5f);
            mx::eval(flat_x);
            flat_x.data<mx::bfloat16_t>()[2 + 5120] =
                mx::bfloat16_t(std::numeric_limits<float>::quiet_NaN());
            auto x = mx::reshape(mx::slice(flat_x, {2}, {rows * 5120 + 2}), {rows, 5120});
            mx::eval(x);
            require_true(x.offset() == 4 && x.flags().row_contiguous, "gate input must have a 4-byte offset");
            const auto before = moe_gate_single_pass_calls[0];
            const auto got = moe_gate_four_row_logits(x, w);
            require_true(moe_gate_single_pass_calls[0] == before + 1, "offset gate must use single pass");
            const auto ref = linear_f32_rows(mx::astype(x, mx::float32), mx::transpose(w), true);
            mx::eval(got, ref);
            for (int row = 0; row < rows; ++row) {
                const auto* actual = got.data<float>() + row * 384;
                if (row == 1) {
                    require_true(std::all_of(actual, actual + 384, [](float v) { return std::isnan(v); }),
                                 "NaN input must poison only its own gate row");
                } else {
                    require_true(std::memcmp(actual, ref.data<float>() + row * 384, 384 * sizeof(float)) == 0,
                                 "offset gate finite row must match MLX at 0 ULP");
                }
            }
        }
    }

    std::puts("[MoE Gate Prewarm] PASS");
}

void test_decode_kernel_prewarm() {
    struct DeviceGuard {
        mx::Device saved;
        explicit DeviceGuard(mx::Device next) : saved(mx::default_device()) {
            mx::set_default_device(next);
        }
        ~DeviceGuard() { mx::set_default_device(saved); }
    };
    struct EnvGuard {
        std::string name;
        std::optional<std::string> saved;
        EnvGuard(const char* key, const char* value) : name(key) {
            if (const char* prev = std::getenv(key)) {
                saved = prev;
            }
            setenv(key, value, 1);
        }
        ~EnvGuard() {
            if (saved) {
                setenv(name.c_str(), saved->c_str(), 1);
            } else {
                unsetenv(name.c_str());
            }
        }
    };

    auto make_quant = [](int n, int k, int bits, int gs, uint32_t seed) {
        auto raw = synth_array({n, k}, mx::bfloat16, seed, 0.25f);
        auto q = mx::quantize(raw, gs, bits, "affine");
        mx::eval(q);
        return q;
    };

    // Construct a 40-layer plus 2-stage MTP Model with deduplicated and negative shapes.
    auto cfg = Config::checkpoint(40);
    cfg.shared_experts = 1;
    cfg.dspark_num_stages = 2;
    cfg.dspark_target_layer_ids = {0, 1};

    Weights weights;
    weights.defaults = Quant{64, 4};
    auto add_affine = [&](const std::string& prefix, const std::vector<Array>& q, Quant params) {
        weights.tensors.insert_or_assign(prefix + ".weight", q[0]);
        weights.tensors.insert_or_assign(prefix + ".scales", q[1]);
        weights.tensors.insert_or_assign(prefix + ".biases", q[2]);
        weights.overrides.insert_or_assign(prefix, params);
    };

    auto make_quant_3d = [](int experts, int n, int k, int bits, int gs, uint32_t seed) {
        auto raw = synth_array({experts, n, k}, mx::bfloat16, seed, 0.25f);
        auto q = mx::quantize(raw, gs, bits, "affine");
        mx::eval(q);
        return q;
    };

    const auto q4_a = make_quant(512, 1024, 4, 64, 9101u);
    const auto q4_b = make_quant(1024, 512, 4, 64, 9102u);
    const auto q4_sh1 = make_quant(1024, 1024, 4, 64, 9103u);
    const auto q4_sh3 = make_quant(1024, 1024, 4, 64, 9104u);
    const auto q8_kv = make_quant(512, 1024, 8, 64, 9105u);
    const auto q8_head = make_quant(1536, 1024, 8, 128, 9106u);
    const auto q8_mtp_only = make_quant(512, 1536, 8, 64, 9107u);
    const auto q4_embed_only = make_quant(768, 1024, 4, 64, 9108u);
    const auto q4_small_k = make_quant(512, 256, 4, 64, 9109u);
    const auto q8_mtp_sh1 = make_quant(768, 1024, 8, 64, 9110u);
    const auto q8_mtp_sh3 = make_quant(768, 1024, 8, 64, 9111u);
    const auto q2_exp_w1 = make_quant_3d(2, 256, 1024, 2, 64, 9113u);
    const auto q2_exp_w3 = make_quant_3d(2, 256, 1024, 2, 64, 9114u);
    const auto q2_exp_w2 = make_quant_3d(2, 1024, 256, 2, 64, 9115u);
    const auto q3_exp_w1 = make_quant_3d(2, 256, 1024, 3, 64, 9116u);
    const auto q3_exp_w3 = make_quant_3d(2, 256, 1024, 3, 64, 9117u);
    const auto q3_exp_w2 = make_quant_3d(2, 1024, 256, 3, 64, 9118u);
    const auto q2g32_exp_bad_w2 = make_quant_3d(2, 1024, 256, 2, 32, 9119u);
    const auto q5g32_exp_w1 = make_quant_3d(2, 256, 1024, 5, 32, 9120u);
    const auto q5g32_exp_w3 = make_quant_3d(2, 256, 1024, 5, 32, 9121u);
    const auto q5g32_exp_w2 = make_quant_3d(2, 1024, 256, 5, 32, 9122u);
    const auto q4g128_exp_w1 = make_quant_3d(2, 256, 1024, 4, 128, 9123u);
    const auto q4g128_exp_w3 = make_quant_3d(2, 256, 1024, 4, 128, 9124u);
    const auto q4g128_exp_w2 = make_quant_3d(2, 1024, 256, 4, 128, 9125u);

    for (int layer = 0; layer < 40; ++layer) {
        const std::string base = "language_model.layers." + std::to_string(layer);
        add_affine(base + ".attn.wq_a", q4_a, Quant{64, 4});
        add_affine(base + ".attn.wq_b", q4_b, Quant{64, 4});
        add_affine(base + ".attn.wkv", q8_kv, Quant{64, 8});
        add_affine(base + ".attn.wo_b", q4_a, Quant{64, 4});
        add_affine(base + ".ffn.shared_experts.w1", q4_sh1, Quant{64, 4});
        // Layer 0 uses a mismatched w3 shape so collect_shared must skip it without shadowing layer 1.
        add_affine(base + ".ffn.shared_experts.w3", layer == 0 ? q4_a : q4_sh3, Quant{64, 4});
        add_affine(base + ".ffn.shared_experts.w2", q4_sh1, Quant{64, 4});
        if (layer == 1) {
            // Layer 1 has valid 2-bit g64 w1/w3 and 2-bit g32 w2 (distinct key from layer 2's 2-bit g64 w2).
            add_affine(base + ".ffn.experts.w1", q2_exp_w1, Quant{64, 2});
            add_affine(base + ".ffn.experts.w3", q2_exp_w3, Quant{64, 2});
            add_affine(base + ".ffn.experts.w2", q2g32_exp_bad_w2, Quant{32, 2});
        } else if (layer >= 2 && layer < 18) {
            add_affine(base + ".ffn.experts.w1", q2_exp_w1, Quant{64, 2});
            add_affine(base + ".ffn.experts.w3", q2_exp_w3, Quant{64, 2});
            add_affine(base + ".ffn.experts.w2", q2_exp_w2, Quant{64, 2});
        } else if (layer == 18) {
            add_affine(base + ".ffn.experts.w1", q5g32_exp_w1, Quant{32, 5});
            add_affine(base + ".ffn.experts.w3", q5g32_exp_w3, Quant{32, 5});
            add_affine(base + ".ffn.experts.w2", q5g32_exp_w2, Quant{32, 5});
        } else if (layer == 19) {
            add_affine(base + ".ffn.experts.w1", q4g128_exp_w1, Quant{128, 4});
            add_affine(base + ".ffn.experts.w3", q4g128_exp_w3, Quant{128, 4});
            add_affine(base + ".ffn.experts.w2", q4g128_exp_w2, Quant{128, 4});
        } else if (layer >= 20) {
            add_affine(base + ".ffn.experts.w1", q3_exp_w1, Quant{64, 3});
            add_affine(base + ".ffn.experts.w3", q3_exp_w3, Quant{64, 3});
            add_affine(base + ".ffn.experts.w2", q3_exp_w2, Quant{64, 3});
        }
    }
    for (int stage = 0; stage < 2; ++stage) {
        const std::string base = "language_model.mtp." + std::to_string(stage);
        add_affine(base + ".attn.wq_a", q4_a, Quant{64, 4});
        add_affine(base + ".attn.wkv", q8_kv, Quant{64, 8});
        add_affine(base + ".ffn.shared_experts.w1", q8_mtp_sh1, Quant{64, 8});
        add_affine(base + ".ffn.shared_experts.w3", q8_mtp_sh3, Quant{64, 8});
        add_affine(base + ".ffn.experts.w1", q2_exp_w1, Quant{64, 2});
        add_affine(base + ".ffn.experts.w3", q2_exp_w3, Quant{64, 2});
        // Use 3-bit w2 on MTP so trunk layer 2 remains the sole source of 2-bit w2.
        add_affine(base + ".ffn.experts.w2", q3_exp_w2, Quant{64, 3});
    }
    // MTP-only affine shape must be included.
    add_affine("language_model.mtp.0.main_proj", q8_mtp_only, Quant{64, 8});
    add_affine("language_model.head", q8_head, Quant{128, 8});

    // Negative cases: embeddings, 3D 4-bit routed expert bank (layer 0), and k < 512 must be skipped.
    add_affine("language_model.embed", q4_embed_only, Quant{64, 4});
    add_affine("language_model.mtp.1.markov_head.embed", q4_embed_only, Quant{64, 4});
    add_affine("language_model.layers.0.attn.small_proj", q4_small_k, Quant{64, 4});
    {
        auto exp_raw = synth_array({2, 512, 1024}, mx::bfloat16, 9112u, 0.25f);
        auto exp_q = mx::quantize(exp_raw, 64, 4, "affine");
        mx::eval(exp_q);
        add_affine("language_model.layers.0.ffn.experts.w1", exp_q, Quant{64, 4});
    }

    const Model model(std::move(cfg), std::move(weights), "language_model");

    mx::synchronize();
    mx::clear_cache();
    const size_t active_before = mx::get_active_memory();

    const uint64_t saved_affine_calls = affine_gemv::calls;
    const uint64_t saved_shared_calls = shared_ffn::calls;
    const uint64_t saved_moe_calls = moe_fused::calls;
    const uint64_t saved_moe_w2u_calls = moe_fused::w2_union_calls;
    const uint64_t saved_moe_w2c_calls = moe_fused::w2_compact_calls;
    const uint64_t saved_woa_calls = woa_input_calls;
    const uint64_t saved_woa_lanes_calls = woa_input_lanes_calls;
    affine_gemv::calls = 17u;
    shared_ffn::calls = 23u;
    moe_fused::calls = 31u;
    moe_fused::w2_union_calls = 37u;
    moe_fused::w2_compact_calls = 43u;
    woa_input_calls = 53u;
    woa_input_lanes_calls = 59u;

    const auto t0 = std::chrono::steady_clock::now();
    const auto stats = prewarm_decode(model);
    const double prewarm_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const size_t active_after = mx::get_active_memory();

    // Expect 7 affine shapes: q4_a(512,1024), q4_b(1024,512), q4_sh(1024,1024),
    // q8_kv(512,1024), q8_head(1536,1024), q8_mtp_only(512,1536), q8_mtp_sh(768,1024).
    // Expect 2 shared_ffn shapes: trunk q4(1024,1024) + MTP q8(768,1024).
    // Expect 5 moe_w13 shapes: trunk 2-bit g64(topk=6), trunk 3-bit g64(topk=6),
    // trunk 5-bit g32(topk=6), trunk 4-bit g128(topk=6, batch only), MTP 2-bit g64(topk=3).
    // Expect 5 moe_w2 shapes: 2-bit g32 from trunk layer 1, 2-bit g64 from trunk layer 2,
    // 3-bit g64, 5-bit g32, 4-bit g128.
    // Expect 2 unique moe topk values (3, 6) with extra expert_union roots for rows {2, 3, 5}.
    // Expect 2 hc_post shapes: trunk(topk=6, hidden) and MTP(topk=3, hidden), each for rows {1, 4}.
    const size_t expected_moe_dispatches =
        moe_fused::enabled() ? (moe_fused::batch_enabled() ? (4u * 2u + 1u + 5u + 2u * 3u) : 4u) : 0u;
    const size_t expected_hc_dispatches = 2u * 2u;
    // Sixteen decode projection tiles and one prefill tile, two mHC norms at two widths and two weight types,
    // two query RoPE paths, one multi-lane wo_a input path (when enabled), and two SWA widths per norm type.
    const size_t expected_woa_lanes_dispatches = woa_lanes_enabled() ? 1u : 0u;
    const size_t expected_fused_dispatches = 17u + 2u * 2u * 2u + 2u + expected_woa_lanes_dispatches + 2u * 2u;
    const auto& geom = model.config;
    const size_t expected_cone_dispatches =
        indexer_nax_route(mx::bfloat16, geom.index_n_heads, geom.index_head_dim, geom.index_k_group_size)
            ? (fused_cone_select_enabled() ? 3u : 2u)
            : 0u;
    // Two QK tiles, each with a shared global page and with one global page per lane.
    const size_t expected_sparse_dispatches =
        sparse_attn_split_supported(geom.num_heads, geom.head_dim, geom.swa_main_group_size,
                                    geom.global_kv_group_size) ? 2u * 2u : 0u;
    require_true(stats.affine_shapes == 7u, "expected 7 deduplicated affine shapes");
    require_true(stats.shared_shapes == 2u, "expected 2 deduplicated shared_ffn shapes");
    require_true(stats.dispatches ==
                     stats.affine_shapes * 3u + stats.shared_shapes +
                         expected_moe_dispatches + expected_hc_dispatches +
                         expected_fused_dispatches + expected_cone_dispatches + expected_sparse_dispatches,
                 "expected one prewarm dispatch per decode kernel variant");
    require_true(affine_gemv::calls == 17u, "prewarm_decode must restore affine_gemv::calls");
    require_true(shared_ffn::calls == 23u, "prewarm_decode must restore shared_ffn::calls");
    require_true(moe_fused::calls == 31u, "prewarm_decode must restore moe_fused::calls");
    require_true(moe_fused::w2_union_calls == 37u, "prewarm_decode must restore moe_fused::w2_union_calls");
    require_true(moe_fused::w2_compact_calls == 43u, "prewarm_decode must restore moe_fused::w2_compact_calls");
    require_true(woa_input_calls == 53u, "prewarm_decode must restore woa_input_calls");
    require_true(woa_input_lanes_calls == 59u, "prewarm_decode must restore woa_input_lanes_calls");
    woa_input_calls = saved_woa_calls;
    woa_input_lanes_calls = saved_woa_lanes_calls;
    require_true(active_after <= active_before,
                 "prewarm_decode must not leave residual temporary GPU memory");

    // Verify 0-ULP numerical parity after prewarm for affine_gemv (R=2,3,4), shared_ffn (R=4),
    // routed moe_fused (2-bit and 3-bit at R=1 and R=4), and moe_sum_routed_shared_hc_post (R=1).
    for (const int rows : {2, 3, 4}) {
        auto x = synth_array({rows, 1024}, mx::bfloat16, 9200u + static_cast<uint32_t>(rows), 0.5f);
        mx::eval(x);
        auto got4 = affine_gemv::project(x, q4_a[0], q4_a[1], q4_a[2], Quant{64, 4});
        require_true(got4.has_value(), "post-prewarm q4 affine_gemv hit");
        std::vector<Array> ref4_rows;
        for (int r = 0; r < rows; ++r) {
            auto xr = mx::slice(x, {r, 0}, {r + 1, 1024});
            ref4_rows.push_back(mx::quantized_matmul(xr, q4_a[0], q4_a[1], q4_a[2], true, 64, 4, "affine"));
        }
        auto ref4 = mx::concatenate(ref4_rows, 0);
        require_true(compare_exact_bf16(*got4, ref4, "prewarm affine q4 R=" + std::to_string(rows)).equal,
                     "post-prewarm q4 affine_gemv 0 ULP");

        auto got8 = affine_gemv::project(x, q8_head[0], q8_head[1], q8_head[2], Quant{128, 8});
        require_true(got8.has_value(), "post-prewarm q8 affine_gemv hit");
        std::vector<Array> ref8_rows;
        for (int r = 0; r < rows; ++r) {
            auto xr = mx::slice(x, {r, 0}, {r + 1, 1024});
            ref8_rows.push_back(mx::quantized_matmul(xr, q8_head[0], q8_head[1], q8_head[2], true, 128, 8, "affine"));
        }
        auto ref8 = mx::concatenate(ref8_rows, 0);
        require_true(compare_exact_bf16(*got8, ref8, "prewarm affine q8 R=" + std::to_string(rows)).equal,
                     "post-prewarm q8 affine_gemv 0 ULP");
    }
    {
        auto x4 = synth_array({4, 1024}, mx::bfloat16, 9304u, 0.5f);
        mx::eval(x4);
        auto got_sh = shared_ffn::project_w13_swiglu(
            x4, q4_sh1[0], q4_sh1[1], q4_sh1[2], q4_sh3[0], q4_sh3[1], q4_sh3[2], 64, 4, 7.0f);
        require_true(got_sh.has_value(), "post-prewarm shared_ffn hit");
        std::vector<Array> ref_sh_rows;
        for (int r = 0; r < 4; ++r) {
            auto xr = mx::slice(x4, {r, 0}, {r + 1, 1024});
            auto g = mx::quantized_matmul(xr, q4_sh1[0], q4_sh1[1], q4_sh1[2], true, 64, 4, "affine");
            auto u = mx::quantized_matmul(xr, q4_sh3[0], q4_sh3[1], q4_sh3[2], true, 64, 4, "affine");
            ref_sh_rows.push_back(swiglu_clamped_bf16(g, u, 7.0f, mx::bfloat16));
        }
        auto ref_sh = mx::concatenate(ref_sh_rows, 0);
        require_true(compare_exact_bf16(*got_sh, ref_sh, "prewarm shared_ffn R=4").equal,
                     "post-prewarm shared_ffn 0 ULP");
    }
    for (const int layer_idx : {2, 18, 19, 20}) {
        const std::string ep = model.layer_key(layer_idx) + ".ffn.experts";
        for (const int rows : {1, 4}) {
            auto x = synth_array({rows, 1024}, mx::bfloat16, 9400u + static_cast<uint32_t>(layer_idx * 10 + rows), 0.5f);
            std::vector<uint32_t> idx_vals(static_cast<size_t>(rows * model.config.moe_topk));
            std::vector<float> sw_vals(idx_vals.size());
            for (size_t i = 0; i < idx_vals.size(); ++i) {
                idx_vals[i] = static_cast<uint32_t>(i % 2u);
                sw_vals[i] = 0.1f + 0.05f * static_cast<float>(i % 5u);
            }
            Array sidx(idx_vals.data(), {rows, model.config.moe_topk}, mx::uint32);
            Array sw(sw_vals.data(), {rows, model.config.moe_topk}, mx::float32);
            mx::eval(x, sidx, sw);
            const uint64_t calls_before = moe_fused::calls;
            const uint64_t w2u_before = moe_fused::w2_union_calls;
            auto got_moe = moe_fused::project_routed(x, sidx, sw, model.weights, ep, model.config.swiglu_limit);
            if (layer_idx == 19 && rows == 1) {
                require_true(!got_moe.has_value() && moe_fused::calls == calls_before &&
                                 moe_fused::w2_union_calls == w2u_before,
                             "post-prewarm 4-bit g128 R=1 must fall back without hitting moe_fused");
                continue;
            }
            require_true(got_moe.has_value() && moe_fused::calls == calls_before + 1u &&
                             moe_fused::w2_union_calls == w2u_before + (rows > 1 ? 1u : 0u),
                         "post-prewarm moe_fused hit");
            auto x_exp = mx::expand_dims(mx::expand_dims(x, 1), 2);
            auto g = model.weights.expert(x_exp, sidx, ep + ".w1");
            auto u = model.weights.expert(x_exp, sidx, ep + ".w3");
            auto act = swiglu_clamped(g, u, model.config.swiglu_limit);
            auto weighted = mx::astype(mx::multiply(act, mx::expand_dims(mx::expand_dims(sw, -1), -1)), mx::bfloat16);
            auto ref_moe = mx::squeeze(model.weights.expert(weighted, sidx, ep + ".w2"), 2);
            require_true(compare_exact_bf16(*got_moe, ref_moe,
                                            "prewarm moe layer=" + std::to_string(layer_idx) +
                                                " R=" + std::to_string(rows))
                             .equal,
                         "post-prewarm moe_fused 0 ULP");
        }
    }
    for (const int rows : {1, 4}) {
        const int topk = model.config.moe_topk;
        const int dim = model.config.hidden_size;
        const uint32_t seed_base = 9500u + static_cast<uint32_t>(rows) * 10u;
        auto down = synth_array({rows, topk, dim}, mx::bfloat16, seed_base + 1u, 0.25f);
        auto shared = synth_array({rows, dim}, mx::bfloat16, seed_base + 2u, 0.25f);
        auto residual = synth_array({rows, dsv41_prefill_seg::hc_post_streams, dim}, mx::bfloat16, seed_base + 3u, 0.25f);
        auto post = synth_array({rows, dsv41_prefill_seg::hc_post_streams}, mx::float32, seed_base + 4u, 0.5f);
        auto comb = synth_array({rows, dsv41_prefill_seg::hc_post_streams, dsv41_prefill_seg::hc_post_streams},
                                mx::float32, seed_base + 5u, 0.5f);
        mx::eval(down, shared, residual, post, comb);
        auto got_hc = moe_sum_routed_shared_hc_post(down, shared, residual, post, comb);
        require_true(got_hc.has_value(), "post-prewarm moe_sum_routed_shared_hc_post hit");
        auto ref_hc = hc_post(moe_sum_routed_shared(down, shared), residual, post, comb);
        require_true(compare_exact_bf16(*got_hc, ref_hc,
                                        "prewarm moe_sum_routed_shared_hc_post R=" + std::to_string(rows))
                         .equal,
                     "post-prewarm moe_sum_routed_shared_hc_post 0 ULP");
    }
    // A resident gate warms four row remainders and four row caps with its own type.
    // A quantized gate warms only the FP32 four-row kernel that its 16-row and wider steps use.
    test_moe_gate_prewarm();

    // Non-GPU device must bypass prewarm_decode with zero work.
    {
        const DeviceGuard cpu_guard(mx::Device::cpu);
        const auto cpu_stats = prewarm_decode(model);
        require_true(cpu_stats.affine_shapes == 0u && cpu_stats.shared_shapes == 0u &&
                     cpu_stats.dispatches == 0u,
                     "CPU device must bypass prewarm_decode");
    }

    // VESPERFORGE_DSV41_DECODE_PREWARM=0 must bypass prewarm_decode with zero work.
    {
        const EnvGuard env_guard("VESPERFORGE_DSV41_DECODE_PREWARM", "0");
        const auto env_stats = prewarm_decode(model);
        require_true(env_stats.affine_shapes == 0u && env_stats.shared_shapes == 0u &&
                     env_stats.dispatches == 0u,
                     "VESPERFORGE_DSV41_DECODE_PREWARM=0 must bypass prewarm_decode");
    }

    affine_gemv::calls = saved_affine_calls;
    shared_ffn::calls = saved_shared_calls;
    moe_fused::calls = saved_moe_calls;
    moe_fused::w2_union_calls = saved_moe_w2u_calls;
    moe_fused::w2_compact_calls = saved_moe_w2c_calls;

    std::printf("[Decode Kernel Prewarm] PASS (affine_shapes=%zu shared_shapes=%zu dispatches=%zu prewarm=%.2fms)\n",
                stats.affine_shapes, stats.shared_shapes, stats.dispatches, prewarm_ms);
}

void test_snapshot_rejects_v1_payloads() {
    require_true(kSnapshotVersion == 2u, "DeepSeek snapshot version must be 2");
    auto cfg = Config::mini_4();
    cfg.engram_layers.clear();
    auto model = build_mini_model(cfg, 8001u);

    std::vector<int32_t> prompt(260);
    for (int i = 0; i < 260; ++i) prompt[static_cast<size_t>(i)] = (i * 13 + 3) % cfg.vocab_size;
    Session orig(cfg);
    std::vector<Session*> sv{&orig};
    std::vector<Array> out;
    forward_prefill_cohort(model, sv, {{prompt, {}, true, false, false}}, nullptr,
                           vf::precision::exact, false, out);

    const SnapshotIdentity id_v2{8001u, config_digest(cfg), vf::precision::exact, kSnapshotVersion};
    const auto blocks = export_blocks(orig, id_v2);
    const auto anchor = export_anchor(orig, id_v2);
    require_true(blocks.size() == 1 && !anchor.empty(), "260-token snapshot must produce one DB42 block and one DA42 anchor");

    {
        Session ok(cfg);
        import_snapshot(ok, blocks, anchor, id_v2);
        require_true(ok.cursor == orig.cursor, "v2 snapshot import must restore cursor");
    }

    auto patch_v1 = [](std::vector<uint8_t> raw) {
        require_true(raw.size() >= 32, "snapshot payload too short");
        const uint32_t v1 = 1u;
        std::memcpy(raw.data() + 4, &v1, sizeof(v1));
        std::memcpy(raw.data() + 28, &v1, sizeof(v1));
        return raw;
    };
    const std::vector<std::vector<uint8_t>> blocks_v1{patch_v1(blocks[0])};
    const auto anchor_v1 = patch_v1(anchor);
    const SnapshotIdentity id_v1{8001u, config_digest(cfg), vf::precision::exact, 1u};

    auto assert_rejected = [&](const std::vector<std::vector<uint8_t>>& b,
                               const std::vector<uint8_t>& a,
                               const SnapshotIdentity& id,
                               const char* label) {
        Session s(cfg);
        std::string err;
        try {
            import_snapshot(s, b, a, id);
        } catch (const std::invalid_argument& e) {
            err = e.what();
        }
        require_true(err.find("unsupported") != std::string::npos && err.find("version") != std::string::npos,
                     std::string(label) + " (got: " + err + ")");
    };
    assert_rejected(blocks_v1, anchor, id_v2, "DB42 v1 payload must be rejected against v2 identity");
    assert_rejected(blocks, anchor_v1, id_v2, "DA42 v1 payload must be rejected against v2 identity");
    assert_rejected(blocks_v1, anchor_v1, id_v1, "DB42/DA42 v1 payload must be rejected even with v1 identity");
    std::puts("[snapshot v2] DB42 and DA42 reject legacy format_version == 1 payloads");
}

void install_trellis_test_weights(Model& model, int first_layer) {
    const auto& cfg = model.config;
    uint32_t rng_state = 8106u;
    auto rng = [&]() -> uint32_t {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 17;
        rng_state ^= rng_state << 5;
        return rng_state;
    };
    std::vector<std::string> trellis_keys;
    std::vector<uint32_t> trellis_widths;
    auto add_trellis = [&](const std::string& key, vf::TrellisCode code, int n, int k, int experts, bool shared) {
        const int width = static_cast<int>(code);
        const size_t e = static_cast<size_t>(std::max(1, experts));
        std::vector<uint32_t> words(e * static_cast<size_t>(n / 16) * static_cast<size_t>(k / 16) * width);
        for (auto& w : words) w = rng();
        std::vector<float> rscale(e * static_cast<size_t>(n));
        for (auto& s : rscale) s = 0.015f + 0.005f * static_cast<float>(rng() % 7);
        std::vector<uint32_t> isign(static_cast<size_t>(shared ? 1 : std::max(1, experts)) * static_cast<size_t>(k / 32));
        for (auto& s : isign) s = rng();
        std::vector<uint32_t> osign(e * static_cast<size_t>(n / 32));
        for (auto& s : osign) s = rng();
        const int word_cols = (k * width) / 256;
        model.weights.tensors.erase(key + ".weight");
        insert_tensor(model.weights, key + ".tq_words",
                      Array(words.data(), experts ? mx::Shape{experts, n, word_cols}
                                                  : mx::Shape{n, word_cols}, mx::uint32));
        insert_tensor(model.weights, key + ".tq_rscale",
                      Array(rscale.data(), experts ? mx::Shape{experts, n} : mx::Shape{n}, mx::float32));
        insert_tensor(model.weights, key + ".tq_isign",
                      Array(isign.data(), experts && !shared ? mx::Shape{experts, k / 128, 4}
                                                             : mx::Shape{k / 128, 4}, mx::uint32));
        insert_tensor(model.weights, key + ".tq_osign",
                      Array(osign.data(), experts ? mx::Shape{experts, n / 128, 4}
                                                  : mx::Shape{n / 128, 4}, mx::uint32));
        trellis_keys.push_back(key);
        trellis_widths.push_back(static_cast<uint32_t>(width));
    };

    add_trellis(model.key("head"), vf::TrellisCode::T2p5, cfg.vocab_size, cfg.hidden_size, 0, false);
    for (int l = first_layer; l < cfg.num_layers; ++l) {
        const auto lp = model.layer_key(l);
        const auto ap = lp + ".attn";
        add_trellis(ap + ".wq_a", vf::TrellisCode::T3, cfg.q_lora_rank, cfg.hidden_size, 0, false);
        add_trellis(ap + ".wq_b", vf::TrellisCode::T3, cfg.num_heads * cfg.head_dim, cfg.q_lora_rank, 0, false);
        add_trellis(ap + ".wkv", vf::TrellisCode::T3, cfg.head_dim, cfg.hidden_size, 0, false);
        const auto sp = lp + ".ffn.shared_experts";
        add_trellis(sp + ".w1", vf::TrellisCode::T2p5, cfg.moe_inter_dim, cfg.hidden_size, 0, false);
        add_trellis(sp + ".w3", vf::TrellisCode::T2p5, cfg.moe_inter_dim, cfg.hidden_size, 0, false);
        add_trellis(sp + ".w2", vf::TrellisCode::T2p5, cfg.hidden_size, cfg.moe_inter_dim, 0, false);
        const auto ep = lp + ".ffn.experts";
        model.weights.tensors.erase(ep + ".w1.weight");
        model.weights.tensors.erase(ep + ".w3.weight");
        model.weights.tensors.erase(ep + ".w2.weight");
        add_trellis(ep + ".gate_up_proj", vf::TrellisCode::T3, cfg.moe_inter_dim * 2, cfg.hidden_size,
                    cfg.moe_experts, true);
        add_trellis(ep + ".down_proj", vf::TrellisCode::T2p5, cfg.hidden_size, cfg.moe_inter_dim,
                    cfg.moe_experts, false);
    }
    std::vector<const char*> key_ptrs;
    key_ptrs.reserve(trellis_keys.size());
    for (const auto& k : trellis_keys) key_ptrs.push_back(k.c_str());
    model.weights.register_trellis_codes(key_ptrs, trellis_widths);
    model.weights.finalize_trellis();
}

void test_sparse_decode_nax_candidate() {
    auto cfg = Config::mini_4();
    cfg.hidden_size = 128;
    cfg.q_lora_rank = 128;
    cfg.moe_inter_dim = 128;
    cfg.num_heads = 64;
    cfg.head_dim = 512;
    cfg.rope_head_dim = 64;
    cfg.o_groups = 4;
    cfg.engram_layers.clear();
    const bool has_nax = sparse_attn_split_nax_supported(
        cfg.num_heads, cfg.head_dim, cfg.swa_main_group_size, cfg.global_kv_group_size);
    constexpr auto candidate = vf::precision::c_ds41_sparse_decode_nax;
    const auto saved_calls = nax_sparse_split_calls();
    nax_sparse_split_calls() = 0;
    require_true(prewarm_decode(cfg, vf::precision::exact) == 0, "exact plan must not prewarm sparse decode NAX");
    require_true((prewarm_decode(cfg, candidate) > 0) == has_nax, "candidate sparse decode NAX prewarm");
    require_true(nax_sparse_split_calls() == 0, "prewarm must not count as decode");

    for (bool trellis_weights : {false, true}) {
        const std::string quant = trellis_weights ? "oQ2.5h" : "oQ4e";
        auto model = build_mini_model(cfg, 9881u);
        if (trellis_weights) {
            install_trellis_test_weights(model, 0);
        } else {
            for (int layer = 0; layer < cfg.num_layers; ++layer) {
                const auto key = model.layer_key(layer) + ".attn.wq_a";
                auto packed = mx::quantize(model.weights.get(key + ".weight"), 64, 4, "affine");
                model.weights.tensors.at(key + ".weight") = std::move(packed[0]);
                insert_tensor(model.weights, key + ".scales", std::move(packed[1]));
                insert_tensor(model.weights, key + ".biases", std::move(packed[2]));
                model.weights.overrides[key] = {64, 4};
                model.weights.modes[key] = QuantMode::affine;
            }
        }

        const SnapshotIdentity id{9883u, config_digest(cfg), vf::precision::exact, kSnapshotVersion};
        Session seed(cfg);
        std::vector<Session*> seed_lanes{&seed};
        std::vector<Array> seed_logits;
        std::vector<int32_t> prompt(static_cast<size_t>(cfg.window_size) + 4);
        std::iota(prompt.begin(), prompt.end(), 11);
        forward_prefill_cohort(model, seed_lanes, {{prompt, {}, true, false, false}}, nullptr,
                               vf::precision::exact, false, seed_logits);
        const auto blocks = export_blocks(seed, id);
        const auto anchor = export_anchor(seed, id);

        const auto run = [&](int width, int rows, std::string_view route, auto&& step) {
            const auto invoke = [&](vf::precision::Plan plan) {
                std::vector<Session> sessions;
                sessions.reserve(static_cast<size_t>(width));
                std::vector<Session*> lanes;
                for (int i = 0; i < width; ++i) {
                    auto& session = sessions.emplace_back(cfg);
                    import_snapshot(session, blocks, anchor, id);
                    lanes.push_back(&session);
                }
                Array logits(0.0f);
                step(lanes, plan, logits);
                mx::eval(logits);
                return logits;
            };

            const auto label = quant + " " + std::string(route) + " R=" + std::to_string(rows);
            nax_sparse_split_calls() = 0;
            const Array exact_out = invoke(vf::precision::exact);
            require_true(nax_sparse_split_calls() == 0, label + ": exact plan used sparse NAX");
            const auto projection_hits = verify_nax_dense_calls;
            const auto moe_hits = verify_nax_seg_calls;
            const auto woa_hits = woa8_qmm_calls;
            const Array candidate_out = invoke(candidate);
            const auto hits = nax_sparse_split_calls();
            require_true((hits > 0) == has_nax, label + ": sparse NAX dispatch");
            require_true(verify_nax_dense_calls == projection_hits && verify_nax_seg_calls == moe_hits &&
                         woa8_qmm_calls == woa_hits, label + ": candidate enabled a projection or MoE route");
            nax_sparse_split_calls() = 0;
            const Array replay = invoke(vf::precision::exact);
            require_true(nax_sparse_split_calls() == 0 &&
                         compare_exact_f32(exact_out, replay, label).equal, label + ": exact replay drifted");
            if (!has_nax) {
                require_true(compare_exact_f32(exact_out, candidate_out, label).equal,
                             label + ": fallback drifted");
            }

            double sq_error = 0.0, sq_ref = 0.0;
            float max_abs = 0.0f;
            for (size_t i = 0; i < exact_out.size(); ++i) {
                const float ref = exact_out.data<float>()[i];
                const float actual = candidate_out.data<float>()[i];
                require_true(std::isfinite(actual), label + ": non-finite candidate logit");
                const double error = static_cast<double>(actual) - ref;
                max_abs = std::max(max_abs, static_cast<float>(std::abs(error)));
                sq_error += error * error;
                sq_ref += static_cast<double>(ref) * ref;
            }
            const double rms_rel = sq_ref > 0.0 ? std::sqrt(sq_error / sq_ref) : std::sqrt(sq_error);
            std::printf("  [Sparse Decode NAX] %s exact_hits=0 sparse_hits=%llu max_abs=%.6g rms_rel=%.4f%%\n",
                        label.c_str(), static_cast<unsigned long long>(hits), max_abs, 100 * rms_rel);
        };

        for (int rows : {1, 4, 6}) {
            std::vector<int32_t> tokens(static_cast<size_t>(rows));
            std::iota(tokens.begin(), tokens.end(), 19);
            run(rows, rows, "decode", [&](auto& lanes, auto plan, Array& logits) {
                forward_decode_batch(model, lanes, tokens, nullptr, nullptr, plan, logits, false);
            });
            run(1, rows, "single verify", [&](auto& lanes, auto plan, Array& logits) {
                (void)forward_verify_step(model, *lanes[0], tokens, nullptr, nullptr, plan, 1, {},
                                          &logits, false, nullptr);
            });
            if (rows > 1) {
                run(2, rows, "cohort verify", [&](auto& lanes, auto plan, Array& logits) {
                    const auto target = std::span(tokens);
                    const std::array<VerifyCohortLane, 2> verify{{
                        {lanes[0], target.first(1), {}, 1, {}},
                        {lanes[1], target.subspan(1), {}, 1, {}},
                    }};
                    (void)forward_verify_cohort(model, verify, nullptr, plan, &logits, false);
                });
            }
        }
    }
    nax_sparse_split_calls() = saved_calls;
}

void test_dspark_batch_k_policy() {
    constexpr uint64_t gib = 1ULL << 30;
    struct Case {
        size_t width;
        bool trellis;
        int gpu_cores;
        uint64_t physical;
        uint64_t working_set;
        const char* override_k;
        int expected;
    };
    for (const auto& c : std::to_array<Case>({
             {1, true, 64, 256 * gib, 184 * gib, nullptr, 0},
             {2, true, 64, 256 * gib, 184 * gib, nullptr, 3},
             {2, false, 64, 256 * gib, 184 * gib, nullptr, 0},
             {2, true, 20, 64 * gib, 48 * gib, nullptr, 0},
             {3, true, 64, 256 * gib, 184 * gib, nullptr, 3},
             {4, true, 64, 256 * gib, 184 * gib, nullptr, 3},
             {4, true, 33, 192 * gib, 160 * gib, nullptr, 3},
             {4, false, 64, 256 * gib, 184 * gib, nullptr, 0},
             {4, true, 32, 256 * gib, 184 * gib, nullptr, 0},
             {4, true, 64, 192 * gib - 1, 160 * gib, nullptr, 0},
             {4, true, 64, 256 * gib, 160 * gib - 1, nullptr, 0},
             {4, true, 64, 128 * gib, 96 * gib, nullptr, 0},
             {4, true, 64, 64 * gib, 48 * gib, nullptr, 0},
             {4, true, 64, 256 * gib, 0, nullptr, 0},
             {5, true, 64, 256 * gib, 184 * gib, nullptr, 0},
             {32, true, 64, 256 * gib, 184 * gib, nullptr, 0},
             {4, true, 64, 256 * gib, 184 * gib, "0", 0},
             {4, true, 64, 256 * gib, 184 * gib, "1", 1},
             {4, true, 64, 256 * gib, 184 * gib, "2", 2},
             {4, true, 64, 256 * gib, 184 * gib, "invalid", 0},
             {5, false, 20, 64 * gib, 48 * gib, "3", 3},
             {32, true, 64, 256 * gib, 184 * gib, "5", 5},
         })) {
        require_true(resolve_dspark_batch_k(c.override_k, c.width, c.trellis, c.gpu_cores,
                                            c.physical, c.working_set) == c.expected,
                     "DSpark batch cap mismatch for width " + std::to_string(c.width) +
                         ", " + std::to_string(c.gpu_cores) + " GPU cores, physical memory " +
                         std::to_string(c.physical) + ", working set " + std::to_string(c.working_set) +
                         ", expected " + std::to_string(c.expected));
    }
    std::puts("[DSpark batch policy] PASS");
}

void test_trellis_full_model_end_to_end_zero_ulp() {
    auto cfg = Config::mini_4();
    cfg.hidden_size = 128;
    cfg.q_lora_rank = 128;
    cfg.num_heads = 4;
    cfg.head_dim = 128;
    cfg.rope_head_dim = 64;
    cfg.o_lora_rank = 64;
    cfg.o_groups = 1;
    cfg.moe_inter_dim = 128;
    cfg.moe_experts = 4;
    cfg.moe_topk = 2;
    cfg.shared_experts = 1;
    cfg.vocab_size = 128;
    cfg.window_size = 16;
    cfg.swa_ring_size = 32;
    cfg.prefill_chunk_rows = 2048;
    cfg.dspark_num_stages = 1;
    cfg.dspark_noise_token_id = cfg.vocab_size - 1;
    cfg.dspark_target_layer_ids = {2, 3};
    cfg.dspark_block_size = 4;
    cfg.dspark_ring_size = 32;
    cfg.dspark_n_routed_experts = cfg.moe_experts;
    cfg.dspark_num_experts_per_tok = cfg.moe_topk;
    cfg.dspark_markov_rank = 16;

    auto model = build_mini_model(cfg, 8101u);

    // Attach 1-stage DSpark weights reusing layer 0 layout.
    const auto source = model.layer_key(0) + ".";
    const auto stage = model.key("mtp.0");
    std::vector<std::pair<std::string, Array>> stage_weights;
    for (const auto& [key, tensor] : model.weights.tensors) {
        if (key.starts_with(source)) {
            stage_weights.emplace_back(stage + "." + key.substr(source.size()), tensor);
        }
    }
    for (auto& [key, tensor] : stage_weights) insert_tensor(model.weights, key, std::move(tensor));
    insert_tensor(model.weights, stage + ".main_proj.weight",
                  synth_array({cfg.hidden_size, 2 * cfg.hidden_size}, mx::bfloat16, 8102u, 0.08f));
    insert_tensor(model.weights, stage + ".main_norm.weight", mx::ones({cfg.hidden_size}, mx::bfloat16));
    insert_tensor(model.weights, stage + ".norm.weight", mx::ones({cfg.hidden_size}, mx::bfloat16));
    insert_tensor(model.weights, stage + ".markov_head.embed.weight",
                  synth_array({cfg.vocab_size, cfg.dspark_markov_rank}, mx::bfloat16, 8103u, 0.12f));
    insert_tensor(model.weights, stage + ".markov_head.head.weight",
                  synth_array({cfg.vocab_size, cfg.dspark_markov_rank}, mx::bfloat16, 8104u, 0.12f));
    insert_tensor(model.weights, stage + ".confidence_head.proj.weight",
                  synth_array({1, cfg.hidden_size + cfg.dspark_markov_rank}, mx::bfloat16, 8105u, 0.2f));

    install_trellis_test_weights(model, 0);

    const auto prewarm_stats = prewarm_decode(model);
    require_true(prewarm_stats.dispatches > 0, "Trellis model prewarm_decode must dispatch kernels");

    // Request prewarm runs a scratch session without changing outputs, memory or dispatch counters.
    {
        const std::vector<int32_t> probe{3, 1, 4, 1, 5, 9, 2, 6};
        const int rows = static_cast<int>(probe.size());
        const int engram_width = cfg.engram_n_cols * cfg.engram_head_dim;
        EngramBatchInput engram;
        engram.by_layer.emplace(cfg.engram_layers.front(), EngramLayerInput{
            .fp8_weights = mx::full({rows, engram_width}, Array(48), mx::uint8),
            .ue8m0_scales = mx::full({rows, engram_width / 32}, Array(127), mx::uint8),
            .token_mask = mx::ones({rows}, mx::bool_),
        });
        const auto probe_logits = [&] {
            Session s(cfg, 64);
            std::vector<Session*> lanes{&s};
            std::vector<Array> out;
            forward_prefill_cohort(model, lanes, {{probe, {}, true, false, true}}, &engram,
                                   vf::precision::exact, false, out);
            mx::eval(out[0]);
            return out[0];
        };
        const Array before = probe_logits();
        mx::synchronize();
        mx::clear_cache();
        const size_t active_before = mx::get_active_memory();
        const auto counters = [] {
            return std::array<uint64_t, 14>{
                vf::trellis::nax_rows_calls, vf::trellis_moe::nax_launches, verify_nax_dense_calls,
                woa8_qmm_calls, nax_sparse_split_calls(), nax_sparse_prefill_calls().load(),
                bf16_gemv::calls, bf16_gemv::woa8_calls, g_select_topk_stats.calls,
                indexer_shard_stats(false).calls.load(), indexer_shard_stats(true).calls.load(),
                affine_gemv::q8_compressor_calls, dspark_tap_concat_calls, verify_bf16_readout_calls};
        };
        auto counters_expected = counters();
        // Another thread keeps counting while the prewarm runs, and its increments must survive.
        constexpr uint64_t side_increments = 1000;
        std::thread side([] {
            for (uint64_t i = 0; i < side_increments; ++i) {
                nax_sparse_prefill_calls().fetch_add(1, std::memory_order_relaxed);
                indexer_shard_stats(false).calls.fetch_add(1, std::memory_order_relaxed);
            }
        });
        const size_t steps = prewarm_request(model, true, EngramTableFormat{});
        side.join();
        counters_expected[5] += side_increments;
        counters_expected[9] += side_increments;
        require_true(steps == static_cast<size_t>(cfg.dspark_block_size + 1 + MAX_SINGLE_VERIFY_ROWS),
                     "request prewarm must propose every DSpark block size, decode one row and verify 1..16 rows");
        require_true(counters() == counters_expected,
                     "request prewarm must restore its own counters and keep other threads' increments");
        require_true(!process_counters_paused, "request prewarm must resume process-wide counters");
        require_true(mx::get_active_memory() <= active_before, "request prewarm must free its scratch session");
        require_true(compare_exact_f32(before, probe_logits(), "request prewarm logits").equal,
                     "request prewarm must not change model outputs");
        const char* prior = std::getenv("VESPERFORGE_DSV41_DECODE_PREWARM");
        const std::optional<std::string> saved = prior ? std::optional<std::string>(prior) : std::nullopt;
        setenv("VESPERFORGE_DSV41_DECODE_PREWARM", "0", 1);
        const size_t disabled_steps = prewarm_request(model, true, EngramTableFormat{});
        if (saved) {
            setenv("VESPERFORGE_DSV41_DECODE_PREWARM", saved->c_str(), 1);
        } else {
            unsetenv("VESPERFORGE_DSV41_DECODE_PREWARM");
        }
        require_true(disabled_steps == 0, "VESPERFORGE_DSV41_DECODE_PREWARM=0 must skip request prewarm");
    }

    // 1. Prefill at M = {1, 4, 64, 2048}: finite and 0-ULP deterministic.
    for (const int m : {1, 4, 64, 2048}) {
        std::vector<int32_t> tokens(static_cast<size_t>(m));
        for (int i = 0; i < m; ++i) tokens[static_cast<size_t>(i)] = (i * 19 + 5) % cfg.vocab_size;
        const int cap = std::max(64, m + 32);
        Session s_a(cfg, cap), s_b(cfg, cap);
        std::vector<Session*> va{&s_a}, vb{&s_b};
        std::vector<Array> la, lb;
        const auto before_nax_prefill = vf::trellis::nax_prefill_calls;
        const auto before_moe_nax = vf::trellis_moe::nax_launches;
        forward_prefill_cohort(model, va, {{tokens, {}, true, false, true}}, nullptr, vf::precision::exact, false, la);
        forward_prefill_cohort(model, vb, {{tokens, {}, true, false, true}}, nullptr, vf::precision::exact, false, lb);
        mx::eval({la[0], lb[0]});
        require_true(compare_exact_f32(la[0], lb[0], "trellis prefill M=" + std::to_string(m)).equal,
                     "Trellis prefill must be 0-ULP deterministic");
        if (m == 2048 && mx::metal::is_nax_available()) {
            require_true(vf::trellis::nax_prefill_calls > before_nax_prefill,
                         "M=2048 Trellis prefill on NAX GPU must hit dense_prefill_nax");
            require_true(vf::trellis_moe::nax_launches > before_moe_nax,
                         "M=2048 Trellis prefill on NAX GPU must hit trellis_moe_prefill_nax");
        }
    }

    // 2. W = 1..32 batched decode 0-ULP parity against W = 1 serial decode.
    const std::vector<int32_t> base_prompt{1, 3, 5, 7, 11, 13, 17, 19};
    const SnapshotIdentity id_e2e{8106u, config_digest(cfg), vf::precision::exact, kSnapshotVersion};
    const auto prefill_base = [&](Session& session) {
        std::vector<Session*> lanes{&session};
        std::vector<Array> unused;
        forward_prefill_cohort(model, lanes, {{base_prompt, {}, true, false, false}}, nullptr,
                               vf::precision::exact, false, unused);
    };
    Session base(cfg, 64);
    prefill_base(base);
    const auto base_blocks = export_blocks(base, id_e2e);
    const auto base_anchor = export_anchor(base, id_e2e);

    std::vector<Array> serial_logits(32, Array(0.0f));
    for (int i = 0; i < 32; ++i) {
        Session s(cfg, 64);
        import_snapshot(s, base_blocks, base_anchor, id_e2e);
        std::vector<Session*> sv{&s};
        const int32_t tok = (23 + i) % cfg.vocab_size;
        forward_decode_batch(model, sv, {tok}, nullptr, nullptr, vf::precision::exact, serial_logits[static_cast<size_t>(i)]);
        mx::eval(serial_logits[static_cast<size_t>(i)]);
    }
    for (const int w : {1, 2, 4, 9, 16, 17, 32}) {
        std::vector<Session> lanes;
        lanes.reserve(static_cast<size_t>(w));
        std::vector<Session*> ptrs;
        ptrs.reserve(static_cast<size_t>(w));
        std::vector<int32_t> toks(static_cast<size_t>(w));
        for (int i = 0; i < w; ++i) {
            lanes.emplace_back(cfg, 64);
            import_snapshot(lanes.back(), base_blocks, base_anchor, id_e2e);
            ptrs.push_back(&lanes.back());
            toks[static_cast<size_t>(i)] = (23 + i) % cfg.vocab_size;
        }
        Array batch_out(0.0f);
        forward_decode_batch(model, ptrs, toks, nullptr, nullptr, vf::precision::exact, batch_out);
        mx::eval(batch_out);
        for (int i = 0; i < w; ++i) {
            auto row = mx::slice(batch_out, {i, 0}, {i + 1, cfg.vocab_size});
            require_true(compare_exact_f32(row, serial_logits[static_cast<size_t>(i)],
                                           "trellis decode W=" + std::to_string(w) + " lane=" + std::to_string(i)).equal,
                         "Trellis batched decode must match W=1 at 0-ULP");
        }
    }

    // 3. Copy / DSpark verify 0-ULP parity against serial decode.
    {
        Session s_verify(cfg, 64), s_serial(cfg, 64);
        import_snapshot(s_verify, base_blocks, base_anchor, id_e2e);
        import_snapshot(s_serial, base_blocks, base_anchor, id_e2e);
        const uint32_t anchor_tok = 29;
        const auto proposal = forward_dspark_propose(model, s_verify, anchor_tok, 3, 0.0f, true);
        std::vector<int32_t> vtoks{static_cast<int32_t>(anchor_tok)};
        for (uint32_t d : proposal.draft_tokens) vtoks.push_back(static_cast<int32_t>(d));
        while (vtoks.size() < 4) vtoks.push_back(static_cast<int32_t>((anchor_tok + vtoks.size()) % cfg.vocab_size));

        const auto res = forward_verify_step(model, s_verify, vtoks, nullptr, nullptr,
                                             vf::precision::exact, static_cast<int>(vtoks.size()), {}, nullptr, true);
        require_true(res.kept_inputs >= 1 && res.emitted.size() == static_cast<size_t>(res.kept_inputs),
                     "Trellis verify step must emit at least one token");

        std::vector<uint32_t> serial_emitted;
        for (int step = 0; step < res.kept_inputs; ++step) {
            std::vector<Session*> sv{&s_serial};
            Array lg(0.0f);
            forward_decode_batch(model, sv, {vtoks[static_cast<size_t>(step)]}, nullptr, nullptr,
                                 vf::precision::exact, lg, true);
            auto rd = vf::verify_readout(lg);
            mx::eval(rd);
            require_true(rd.data<uint32_t>()[0] == 1u, "serial decode readout must be finite");
            serial_emitted.push_back(rd.data<uint32_t>()[1]);
        }
        require_true(res.emitted == serial_emitted, "Trellis verify emitted tokens must match serial decode");
        require_true(export_blocks(s_verify, id_e2e) == export_blocks(s_serial, id_e2e) &&
                     export_anchor(s_verify, id_e2e) == export_anchor(s_serial, id_e2e),
                     "trellis verify vs serial session state must match bit-for-bit");
        const int32_t next_tok = static_cast<int32_t>(res.emitted.back());
        Array lv(0.0f), ls(0.0f);
        std::vector<Session*> pv{&s_verify}, ps{&s_serial};
        forward_decode_batch(model, pv, {next_tok}, nullptr, nullptr, vf::precision::exact, lv, true);
        forward_decode_batch(model, ps, {next_tok}, nullptr, nullptr, vf::precision::exact, ls, true);
        mx::eval({lv, ls});
        require_true(compare_exact_f32(lv, ls, "trellis verify continuation").equal,
                     "Trellis verify continuation logits must match serial at 0-ULP");
    }

    // Compare the target logits for neural drafts and the borrowed history tail.
    for (const auto& [width, rows] : {std::pair{2, 16}, std::pair{3, 16}, std::pair{4, 16}}) {
        constexpr uint64_t gib = 1ULL << 30;
        const int k = resolve_dspark_batch_k(nullptr, width, model.weights.has_trellis_weights(),
                                             64, 256 * gib, 184 * gib);
        require_true(k == 3, "Trellis fixture must enable three drafts per lane");
        std::vector<DsparkProposeLane> draft_lanes(width);
        std::vector<Session> cohort;
        cohort.reserve(draft_lanes.size());
        for (size_t i = 0; i < draft_lanes.size(); ++i) {
            auto& session = cohort.emplace_back(cfg, 64);
            prefill_base(session);
            require_true(session.dspark_warm(), "Trellis DSpark fixture needs a warm ring");
            draft_lanes[i] = {&session, static_cast<uint32_t>(31 + i), k};
        }
        const auto proposals = forward_dspark_propose_batch(model, draft_lanes, 0.0f, true);
        std::vector<std::vector<int32_t>> inputs(width);
        std::vector<VerifyCohortLane> lanes(width);
        int extra = rows - width * (k + 1);
        std::vector<Array> serial;
        for (size_t i = 0; i < inputs.size(); ++i) {
            const auto& drafts = proposals[i].draft_tokens;
            require_true(drafts.size() == static_cast<size_t>(k), "expected three DSpark drafts per lane");
            inputs[i].push_back(static_cast<int32_t>(draft_lanes[i].anchor_token));
            inputs[i].insert(inputs[i].end(), drafts.begin(), drafts.end());
            const int borrowed = std::min(extra, MAX_VERIFY_ROWS_PER_LANE - (k + 1));
            for (int j = 0; j < borrowed; ++j) {
                inputs[i].push_back((j * 7 + 11) % cfg.vocab_size);
            }
            extra -= borrowed;
            lanes[i] = {&cohort[i], inputs[i], {}, static_cast<int>(inputs[i].size()), {}};

            Session oracle(cfg, 64);
            prefill_base(oracle);
            std::vector<Session*> one{&oracle};
            for (const int32_t token : inputs[i]) {
                serial.emplace_back(0.0f);
                forward_decode_batch(model, one, {token}, nullptr, nullptr,
                                     vf::precision::exact, serial.back(), true);
                mx::eval(serial.back());
            }
        }
        Array logits(0.0f);
        (void)forward_verify_cohort(model, lanes, nullptr, vf::precision::exact, &logits, true);
        require_true(extra == 0 && logits.shape(0) == rows &&
                     compare_exact_f32(mx::concatenate(serial, 0), logits, "Trellis DSpark cohort").equal,
                     "every DSpark verify row must match single-lane logits at 0 ULP");
        std::printf("[trellis e2e] W=%d R=%d DSpark verify matches single-lane logits at 0 ULP\n",
                    width, rows);
    }

    // 4. SessionTransaction rollback 0-ULP parity.
    {
        Session s_tx(cfg, 64), s_ref(cfg, 64);
        import_snapshot(s_tx, base_blocks, base_anchor, id_e2e);
        import_snapshot(s_ref, base_blocks, base_anchor, id_e2e);
        const uint64_t mark = s_tx.save_turn_mark();
        {
            std::vector<Session*> pt{&s_tx};
            Array discarded(0.0f);
            forward_decode_batch(model, pt, {31}, nullptr, nullptr, vf::precision::exact, discarded, true);
            mx::eval(discarded);
        }
        s_tx.rollback_turn(mark);
        s_tx.commit_turn(mark);
        require_true(export_blocks(s_tx, id_e2e) == export_blocks(s_ref, id_e2e) &&
                     export_anchor(s_tx, id_e2e) == export_anchor(s_ref, id_e2e),
                     "trellis turn rollback state must match reference bit-for-bit");
        Array lt(0.0f), lr(0.0f);
        std::vector<Session*> pt{&s_tx}, pr{&s_ref};
        forward_decode_batch(model, pt, {37}, nullptr, nullptr, vf::precision::exact, lt, true);
        forward_decode_batch(model, pr, {37}, nullptr, nullptr, vf::precision::exact, lr, true);
        mx::eval({lt, lr});
        require_true(compare_exact_f32(lt, lr, "trellis post-rollback decode").equal,
                     "Trellis post-rollback decode must match reference at 0-ULP");
    }

    // 5. DB42/DA42 snapshot export, restore and continuation 0-ULP parity.
    {
        std::vector<int32_t> long_prompt(261);
        for (int i = 0; i < 261; ++i) long_prompt[static_cast<size_t>(i)] = (i * 29 + 7) % cfg.vocab_size;
        Session s_orig(cfg, 320), s_restored(cfg, 320);
        std::vector<Session*> po{&s_orig};
        std::vector<Array> pl;
        forward_prefill_cohort(model, po, {{long_prompt, {}, true, false, true}}, nullptr,
                               vf::precision::exact, false, pl);
        const auto blocks = export_blocks(s_orig, id_e2e);
        const auto anchor = export_anchor(s_orig, id_e2e);
        require_true(blocks.size() == 1 && !anchor.empty(), "Trellis snapshot must export DB42 + DA42");
        import_snapshot(s_restored, blocks, anchor, id_e2e);
        for (int step = 0; step < 3; ++step) {
            const int32_t tok = (41 + step * 7) % cfg.vocab_size;
            Array lo(0.0f), lr(0.0f);
            std::vector<Session*> p1{&s_orig}, p2{&s_restored};
            forward_decode_batch(model, p1, {tok}, nullptr, nullptr, vf::precision::exact, lo, true);
            forward_decode_batch(model, p2, {tok}, nullptr, nullptr, vf::precision::exact, lr, true);
            mx::eval({lo, lr});
            require_true(compare_exact_f32(lo, lr, "trellis snapshot resume step " + std::to_string(step)).equal,
                         "Trellis snapshot resume must match live session at 0-ULP");
        }
    }
    std::puts("[trellis e2e] M={1,4,64,2048} prefill, W=1..32 decode, verify, rollback, DB42/DA42 resume 0-ULP passed");
}

void test_trellis_folded_t6_shared_model_zero_ulp() {
    struct FoldEnvScope {
        std::optional<std::string> saved;
        FoldEnvScope() {
            if (const char* prev = std::getenv("VESPERFORGE_DSV41_FOLD_MOE")) {
                saved = prev;
            }
        }
        ~FoldEnvScope() {
            if (saved) {
                setenv("VESPERFORGE_DSV41_FOLD_MOE", saved->c_str(), 1);
            } else {
                unsetenv("VESPERFORGE_DSV41_FOLD_MOE");
            }
        }
    } env_guard;

    auto cfg = Config::mini_4();
    cfg.hidden_size = 512;
    cfg.q_lora_rank = 256;
    cfg.num_heads = 4;
    cfg.head_dim = 128;
    cfg.rope_head_dim = 64;
    cfg.o_lora_rank = 128;
    cfg.o_groups = 1;
    cfg.moe_inter_dim = 256;
    cfg.moe_experts = 32;
    cfg.moe_topk = 4;
    cfg.shared_experts = 1;
    cfg.vocab_size = 128;
    cfg.window_size = 16;
    cfg.swa_ring_size = 32;
    cfg.engram_layers.clear();

    auto model = build_mini_model(cfg, 8481u);
    uint32_t rng_state = 8482u;
    auto rng = [&]() -> uint32_t {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 17;
        rng_state ^= rng_state << 5;
        return rng_state;
    };
    std::vector<std::string> trellis_keys;
    std::vector<uint32_t> trellis_widths;
    auto add_trellis_rot = [&](const std::string& key, vf::TrellisCode code,
                               int n, int k, int rot, int experts, bool shared) {
        const int width = static_cast<int>(code);
        const size_t e = static_cast<size_t>(std::max(1, experts));
        std::vector<uint32_t> words(e * static_cast<size_t>(n / 16) * static_cast<size_t>(k / 16) * width);
        for (auto& w : words) w = rng();
        std::vector<float> rscale(e * static_cast<size_t>(n));
        for (auto& s : rscale) s = 0.015f + 0.005f * static_cast<float>(rng() % 7);
        std::vector<uint32_t> isign(static_cast<size_t>(shared ? 1 : std::max(1, experts)) * static_cast<size_t>(k / 32));
        for (auto& s : isign) s = rng();
        std::vector<uint32_t> osign(e * static_cast<size_t>(n / 32));
        for (auto& s : osign) s = rng();
        const int word_cols = (k * width) / 256;
        model.weights.tensors.erase(key + ".weight");
        const auto is_shape = (experts && !shared)
            ? mx::Shape{experts, k / rot, rot / 32}
            : mx::Shape{k / rot, rot / 32};
        insert_tensor(model.weights, key + ".tq_words",
                      Array(words.data(), experts ? mx::Shape{experts, n, word_cols}
                                                  : mx::Shape{n, word_cols}, mx::uint32));
        insert_tensor(model.weights, key + ".tq_rscale",
                      Array(rscale.data(), experts ? mx::Shape{experts, n} : mx::Shape{n}, mx::float32));
        insert_tensor(model.weights, key + ".tq_isign", Array(isign.data(), is_shape, mx::uint32));
        insert_tensor(model.weights, key + ".tq_osign",
                      Array(osign.data(), experts ? mx::Shape{experts, n / 128, 4}
                                                  : mx::Shape{n / 128, 4}, mx::uint32));
        trellis_keys.push_back(key);
        trellis_widths.push_back(static_cast<uint32_t>(width));
    };

    for (int l = 0; l < cfg.num_layers; ++l) {
        const auto lp = model.layer_key(l);
        const auto sp = lp + ".ffn.shared_experts";
        add_trellis_rot(sp + ".w1", vf::TrellisCode::T6, cfg.moe_inter_dim, cfg.hidden_size, 512, 0, true);
        add_trellis_rot(sp + ".w3", vf::TrellisCode::T6, cfg.moe_inter_dim, cfg.hidden_size, 512, 0, true);
        if ((l % 2) == 0) {
            model.weights.tensors.at(sp + ".w3.tq_isign") = model.weights.get(sp + ".w1.tq_isign");
        }
        add_trellis_rot(sp + ".w2", vf::TrellisCode::T6, cfg.hidden_size, cfg.moe_inter_dim, 128, 0, true);
        const auto ep = lp + ".ffn.experts";
        model.weights.tensors.erase(ep + ".w1.weight");
        model.weights.tensors.erase(ep + ".w3.weight");
        model.weights.tensors.erase(ep + ".w2.weight");
        add_trellis_rot(ep + ".gate_up_proj", vf::TrellisCode::T3, cfg.moe_inter_dim * 2, cfg.hidden_size,
                        256, cfg.moe_experts, (l % 2) == 0);
        add_trellis_rot(ep + ".down_proj", vf::TrellisCode::T3, cfg.hidden_size, cfg.moe_inter_dim,
                        128, cfg.moe_experts, false);
    }
    std::vector<const char*> key_ptrs;
    key_ptrs.reserve(trellis_keys.size());
    for (const auto& k : trellis_keys) key_ptrs.push_back(k.c_str());
    model.weights.register_trellis_codes(key_ptrs, trellis_widths);
    model.weights.finalize_trellis();

    const bool has_nax = mx::metal::is_nax_available();
    const int max_fold_rows = vf::trellis_moe::folded_max_rows;
    // Every GPU core count warms two split plans per folded shape (1 and 9 rows on
    // <=32 cores, 1 and 17 rows on >32 cores).
    const size_t expected_saved = has_nax ? 18u : 0u;
    setenv("VESPERFORGE_DSV41_FOLD_MOE", "0", 1);
    const auto stats_off = prewarm_decode(model);
    unsetenv("VESPERFORGE_DSV41_FOLD_MOE");
    mx::synchronize();
    mx::clear_cache();
    const size_t active_before = mx::get_active_memory();
    const uint64_t saved_folded = vf::trellis_moe::folded_calls;
    vf::trellis_moe::folded_calls = 41u;
    const auto stats = prewarm_decode(model);
    require_true(stats.dispatches + expected_saved == stats_off.dispatches,
                 "folded Trellis model prewarm_decode dispatch reduction mismatch");
    require_true(vf::trellis_moe::folded_calls == 41u, "prewarm_decode must restore trellis_moe::folded_calls");
    require_true(mx::get_active_memory() <= active_before, "folded prewarm_decode must free temporaries");
    vf::trellis_moe::folded_calls = saved_folded;
    const SnapshotIdentity id_fold{8483u, config_digest(cfg), vf::precision::exact, kSnapshotVersion};
    const std::vector<int32_t> base_prompt{2, 5, 9, 14, 19, 23, 27, 31};

    auto run_prefill_mode = [&](const char* mode_val, int prompt_len, uint64_t expected_inc) {
        if (mode_val != nullptr) setenv("VESPERFORGE_DSV41_FOLD_MOE", mode_val, 1);
        else unsetenv("VESPERFORGE_DSV41_FOLD_MOE");
        std::vector<int32_t> toks(static_cast<size_t>(prompt_len));
        for (int i = 0; i < prompt_len; ++i) toks[static_cast<size_t>(i)] = (i * 11 + 3) % cfg.vocab_size;
        Session s(cfg, 64);
        std::vector<Session*> sv{&s};
        std::vector<Array> out;
        const uint64_t before = vf::trellis_moe::folded_calls;
        forward_prefill_cohort(model, sv, {{toks, {}, true, false, true}}, nullptr,
                               vf::precision::exact, false, out);
        mx::eval(out[0]);
        require_true(vf::trellis_moe::folded_calls - before == expected_inc,
                     "prefill folded_calls increment mismatch for len=" + std::to_string(prompt_len));
        return out[0];
    };

    for (const int m : {8, 12, 16, 17, 32, 33}) {
        const Array ref_logits = run_prefill_mode("0", m, 0u);
        const uint64_t want = (has_nax && m <= max_fold_rows)
            ? static_cast<uint64_t>(cfg.num_layers) : 0u;
        const Array def_logits = run_prefill_mode(nullptr, m, want);
        require_true(compare_exact_f32(ref_logits, def_logits, "folded model prefill m=" + std::to_string(m)).equal,
                     "default folded model prefill diverged from stock");
    }

    Session base(cfg, 64);
    {
        unsetenv("VESPERFORGE_DSV41_FOLD_MOE");
        std::vector<Session*> vb{&base};
        std::vector<Array> unused;
        forward_prefill_cohort(model, vb, {{base_prompt, {}, true, false, false}}, nullptr,
                               vf::precision::exact, false, unused);
    }
    const auto base_blocks = export_blocks(base, id_fold);
    const auto base_anchor = export_anchor(base, id_fold);

    auto run_decode_width = [&](const char* mode_val, int w, uint64_t expected_inc) {
        if (mode_val != nullptr) setenv("VESPERFORGE_DSV41_FOLD_MOE", mode_val, 1);
        else unsetenv("VESPERFORGE_DSV41_FOLD_MOE");
        std::vector<Session> lanes;
        lanes.reserve(static_cast<size_t>(w));
        std::vector<Session*> ptrs;
        ptrs.reserve(static_cast<size_t>(w));
        std::vector<int32_t> toks(static_cast<size_t>(w));
        for (int i = 0; i < w; ++i) {
            lanes.emplace_back(cfg, 64);
            import_snapshot(lanes.back(), base_blocks, base_anchor, id_fold);
            ptrs.push_back(&lanes.back());
            toks[static_cast<size_t>(i)] = (17 + i * 5) % cfg.vocab_size;
        }
        Array logits(0.0f);
        const uint64_t before = vf::trellis_moe::folded_calls;
        forward_decode_batch(model, ptrs, toks, nullptr, nullptr, vf::precision::exact, logits);
        mx::eval(logits);
        require_true(vf::trellis_moe::folded_calls - before == expected_inc,
                     "decode folded_calls increment mismatch for W=" + std::to_string(w));
        return logits;
    };

    const Array serial_one = run_decode_width("0", 1, 0u);
    for (const int w : {1, 4, 9, 12, 13, 16, 17}) {
        const Array stock_out = run_decode_width("0", w, 0u);
        const uint64_t want = (has_nax && w <= max_fold_rows)
            ? static_cast<uint64_t>(cfg.num_layers) : 0u;
        const Array def_out = run_decode_width(nullptr, w, want);
        require_true(compare_exact_f32(stock_out, def_out, "folded decode W=" + std::to_string(w)).equal,
                     "default folded batched decode diverged from stock");
        if (w == 1) {
            require_true(compare_exact_f32(serial_one, def_out, "folded decode W=1").equal,
                         "folded W=1 diverged");
        }
    }

    for (const int vlen : {1, 6, 12, 13, 16}) {
        std::vector<int32_t> vtoks(static_cast<size_t>(vlen));
        for (int i = 0; i < vlen; ++i) vtoks[static_cast<size_t>(i)] = (31 + i * 7) % cfg.vocab_size;
        auto run_verify_mode = [&](const char* mode_val, uint64_t expected_inc) {
            if (mode_val != nullptr) setenv("VESPERFORGE_DSV41_FOLD_MOE", mode_val, 1);
            else unsetenv("VESPERFORGE_DSV41_FOLD_MOE");
            Session s(cfg, 64);
            import_snapshot(s, base_blocks, base_anchor, id_fold);
            Array logits(0.0f);
            const uint64_t before = vf::trellis_moe::folded_calls;
            auto res = forward_verify_step(model, s, vtoks, nullptr, nullptr,
                                           vf::precision::exact, vlen, {}, &logits, true);
            mx::eval(logits);
            require_true(vf::trellis_moe::folded_calls - before == expected_inc,
                         "verify folded_calls increment mismatch for R=" + std::to_string(vlen));
            return std::tuple{std::move(logits), res.emitted, export_anchor(s, id_fold)};
        };
        const auto [stock_lg, stock_em, stock_anc] = run_verify_mode("0", 0u);
        const uint64_t want = (has_nax && vlen <= max_fold_rows)
            ? static_cast<uint64_t>(cfg.num_layers) : 0u;
        const auto [def_lg, def_em, def_anc] = run_verify_mode(nullptr, want);
        require_true(stock_em == def_em && stock_anc == def_anc,
                     "folded verify emitted tokens or session state diverged");
        require_true(compare_exact_f32(stock_lg, def_lg, "folded verify R=" + std::to_string(vlen)).equal,
                     "folded verify logits diverged from stock");
    }

    std::puts("[trellis folded e2e] prewarm, M={8,12,16,17,32,33} prefill, W={1,4,9,12,13,16,17} decode, R={1,6,12,13,16} verify 0-ULP passed");
}

void test_trellis_trunk_sibling_stacking_zero_ulp() {
    struct ScopedSibEnv {
        std::optional<std::string> prev;
        explicit ScopedSibEnv(const char* val) {
            if (const char* p = std::getenv("VESPERFORGE_TRELLIS_SIBLING_STACK")) prev = p;
            if (val != nullptr) setenv("VESPERFORGE_TRELLIS_SIBLING_STACK", val, 1);
            else unsetenv("VESPERFORGE_TRELLIS_SIBLING_STACK");
        }
        ~ScopedSibEnv() {
            if (prev) setenv("VESPERFORGE_TRELLIS_SIBLING_STACK", prev->c_str(), 1);
            else unsetenv("VESPERFORGE_TRELLIS_SIBLING_STACK");
        }
    };
    struct ScopedDefaultDevice {
        mx::Device prev;
        explicit ScopedDefaultDevice(mx::Device dev) : prev(mx::default_device()) {
            mx::set_default_device(dev);
        }
        ~ScopedDefaultDevice() {
            mx::set_default_device(prev);
        }
    };

    auto bit_eq = [](const Array& a, const Array& b, const std::string& label) {
        Array ac = mx::contiguous(a);
        Array bc = mx::contiguous(b);
        mx::eval(ac, bc);
        mx::synchronize();
        require_true(ac.dtype() == bc.dtype() && ac.shape() == bc.shape() && ac.nbytes() == bc.nbytes(),
                     label + ": shape/dtype mismatch");
        if (ac.nbytes() > 0) {
            require_true(std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0,
                         label + ": non-zero ULP bit mismatch");
        }
    };

    auto build_sibling_model = [](bool trellis_compressor, uint32_t seed, int q_lora_rank = 128) {
        auto cfg = Config::mini_4();
        cfg.hidden_size = 128;
        cfg.q_lora_rank = q_lora_rank;
        cfg.num_heads = 8;
        cfg.head_dim = 128;
        cfg.rope_head_dim = 64;
        cfg.o_lora_rank = 64;
        cfg.o_groups = 1;
        cfg.index_n_heads = 2;
        cfg.index_head_dim = 128;
        cfg.moe_inter_dim = 128;
        cfg.moe_experts = 4;
        cfg.moe_topk = 2;
        cfg.shared_experts = 1;
        cfg.vocab_size = 128;
        cfg.window_size = 8;
        cfg.swa_ring_size = 32;
        cfg.prefill_chunk_rows = 256;
        cfg.engram_layers.clear();
        cfg.cone_rows = cfg.default_cone_rows();

        auto model = build_mini_model(cfg, seed);
        uint32_t rng_state = seed ^ 0x51a7u;
        auto rng = [&]() -> uint32_t {
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 17;
            rng_state ^= rng_state << 5;
            return rng_state;
        };
        std::vector<std::string> trellis_keys;
        std::vector<uint32_t> trellis_widths;
        auto add_tr = [&](const std::string& key, vf::TrellisCode code, int n, int k,
                          const Array* shared_isign = nullptr) {
            const int width = static_cast<int>(code);
            std::vector<uint32_t> words(static_cast<size_t>(n / 16) * static_cast<size_t>(k / 16) * width);
            for (auto& w : words) w = rng();
            std::vector<float> rscale(static_cast<size_t>(n));
            for (auto& s : rscale) s = 0.015f + 0.004f * static_cast<float>(rng() % 7);
            std::vector<uint32_t> osign(static_cast<size_t>(n / 32));
            for (auto& s : osign) s = rng();
            const int word_cols = (k * width) / 256;
            model.weights.tensors.erase(key + ".weight");
            insert_tensor(model.weights, key + ".tq_words",
                          Array(words.data(), mx::Shape{n, word_cols}, mx::uint32));
            insert_tensor(model.weights, key + ".tq_rscale",
                          Array(rscale.data(), mx::Shape{n}, mx::float32));
            if (shared_isign != nullptr) {
                insert_tensor(model.weights, key + ".tq_isign", *shared_isign);
            } else {
                std::vector<uint32_t> isign(static_cast<size_t>(k / 32));
                for (auto& s : isign) s = rng();
                const int rot_in = (k == 1536) ? 512 : 128;
                insert_tensor(model.weights, key + ".tq_isign",
                              Array(isign.data(), mx::Shape{k / rot_in, rot_in / 32}, mx::uint32));
            }
            insert_tensor(model.weights, key + ".tq_osign",
                          Array(osign.data(), mx::Shape{n / 128, 4}, mx::uint32));
            trellis_keys.push_back(key);
            trellis_widths.push_back(static_cast<uint32_t>(width));
        };

        for (int l = 0; l < cfg.num_layers; ++l) {
            const std::string ap = model.layer_key(l) + ".attn";
            add_tr(ap + ".wq_a", vf::TrellisCode::T3, cfg.q_lora_rank, cfg.hidden_size);
            const Array x_isign = model.weights.get(ap + ".wq_a.tq_isign");
            add_tr(ap + ".wkv", vf::TrellisCode::T3, cfg.head_dim, cfg.hidden_size, &x_isign);
            add_tr(ap + ".wq_b", vf::TrellisCode::T3, cfg.num_heads * cfg.head_dim, cfg.q_lora_rank);
            if (cfg.compress_ratio(l) > 0 && cfg.is_index_source(l)) {
                const Array qr_isign = model.weights.get(ap + ".wq_b.tq_isign");
                add_tr(ap + ".indexer.wq_b", vf::TrellisCode::T3,
                       cfg.index_n_heads * cfg.index_head_dim, cfg.q_lora_rank, &qr_isign);
            }
            if (cfg.compress_ratio(l) == 2 && cfg.is_kv_source(l)) {
                if (trellis_compressor) {
                    add_tr(ap + ".compressor.wkv", vf::TrellisCode::T3, cfg.head_dim, cfg.hidden_size, &x_isign);
                    add_tr(ap + ".compressor.wgate", vf::TrellisCode::T3, cfg.head_dim, cfg.hidden_size, &x_isign);
                } else {
                    for (const std::string& sub : {ap + ".compressor.wkv", ap + ".compressor.wgate"}) {
                        auto packed = mx::quantize(model.weights.get(sub + ".weight"), 64, 8, "affine");
                        model.weights.tensors.at(sub + ".weight") = std::move(packed[0]);
                        insert_tensor(model.weights, sub + ".scales", std::move(packed[1]));
                        insert_tensor(model.weights, sub + ".biases", std::move(packed[2]));
                        model.weights.overrides[sub] = {64, 8};
                        model.weights.modes[sub] = QuantMode::affine;
                    }
                }
            }
        }
        std::vector<const char*> ptrs;
        ptrs.reserve(trellis_keys.size());
        for (const auto& k : trellis_keys) ptrs.push_back(k.c_str());
        model.weights.register_trellis_codes(ptrs, trellis_widths);
        model.weights.finalize_trellis();
        return model;
    };

    const bool has_nax = mx::default_device() == mx::Device::gpu && mx::metal::is_nax_available();
    auto full_model = build_sibling_model(true, 9201u);
    auto mixed_model = build_sibling_model(false, 9209u);
    const auto& cfg = full_model.config;

    // 1. prewarm_decode dispatches extra sibling shapes, restores sibling counters and frees GPU memory.
    {
        size_t off_dispatches = 0;
        {
            ScopedSibEnv off("0");
            off_dispatches = prewarm_decode(full_model).dispatches;
        }
        ScopedSibEnv on("1");
        const auto first_stats = prewarm_decode(full_model);
        require_true(first_stats.dispatches > 0, "sibling model prewarm_decode must dispatch");
        if (has_nax) {
            require_true(first_stats.dispatches > off_dispatches,
                         "sibling prewarm_decode must dispatch additional sibling shapes when enabled");
        }
        mx::synchronize();
        mx::clear_cache();
        const size_t active_before = mx::get_active_memory();
        const uint64_t saved_grp = vf::trellis::nax_sibling_group_calls;
        const uint64_t saved_rot = vf::trellis::nax_shared_rotate_calls;
        const uint64_t saved_r512 = vf::trellis::rms_norm_rot512_hits.load(std::memory_order_relaxed);
        vf::trellis::nax_sibling_group_calls = 53u;
        vf::trellis::nax_shared_rotate_calls = 59u;
        vf::trellis::rms_norm_rot512_hits.store(61u, std::memory_order_relaxed);
        const auto stats = prewarm_decode(full_model);
        require_true(stats.dispatches == first_stats.dispatches,
                     "sibling model prewarm_decode dispatch count must be deterministic");
        require_true(vf::trellis::nax_sibling_group_calls == 53u,
                     "prewarm_decode must restore trellis::nax_sibling_group_calls");
        require_true(vf::trellis::nax_shared_rotate_calls == 59u,
                     "prewarm_decode must restore trellis::nax_shared_rotate_calls");
        require_true(vf::trellis::rms_norm_rot512_hits.load(std::memory_order_relaxed) == 61u,
                     "prewarm_decode must restore trellis::rms_norm_rot512_hits");
        require_true(mx::get_active_memory() <= active_before,
                     "sibling model prewarm_decode must not leak GPU memory");
        vf::trellis::nax_sibling_group_calls = saved_grp;
        vf::trellis::nax_shared_rotate_calls = saved_rot;
        vf::trellis::rms_norm_rot512_hits.store(saved_r512, std::memory_order_relaxed);
    }

    // 2. End-to-end prefill across rows={1, 3, 6, 16, 64} (covers NaxRowsGroupPrimitive and all_prefill).
    for (const int rows : {1, 3, 6, 16, 64}) {
        std::vector<int32_t> toks(static_cast<size_t>(rows));
        for (int i = 0; i < rows; ++i) toks[static_cast<size_t>(i)] = (i * 13 + 7) % cfg.vocab_size;
        const int cap = std::max(64, rows + 32);

        auto run_prefill = [&](const Model& m, const char* env_val, uint64_t& d_grp, uint64_t& d_rot) {
            ScopedSibEnv env(env_val);
            Session s(cfg, cap);
            std::vector<Session*> lanes{&s};
            std::vector<Array> out;
            const uint64_t g0 = vf::trellis::nax_sibling_group_calls;
            const uint64_t r0 = vf::trellis::nax_shared_rotate_calls;
            forward_prefill_cohort(m, lanes, {{toks, {}, true, false, true}}, nullptr,
                                   vf::precision::exact, false, out);
            mx::eval(out[0]);
            d_grp = vf::trellis::nax_sibling_group_calls - g0;
            d_rot = vf::trellis::nax_shared_rotate_calls - r0;
            return out[0];
        };

        uint64_t off_g = 0, off_r = 0, on_g = 0, on_r = 0;
        const Array ref_full = run_prefill(full_model, "0", off_g, off_r);
        const Array opt_full = run_prefill(full_model, "1", on_g, on_r);
        require_true(off_g == 0u && off_r == 0u, "ENV=0 must not invoke sibling stacking");
        if (has_nax) {
            if (rows <= 16) {
                // Exact 7 groups (4 x_attn with 4-way on L1 + 3 qr_all on L1..L3; distinguishes 4-way from 2+2-way=8).
                require_true(on_g == 7u && on_r == 0u,
                             "expected exact 7 sibling group calls for rows=" + std::to_string(rows));
            } else {
                // rows=64 exercises all_prefill shared rotate across 4 x_attn + 3 qr_all = 7.
                require_true(on_r == 7u && on_g == 0u,
                             "expected exact 7 shared rotate calls for rows=64");
            }
        }
        bit_eq(ref_full, opt_full, "full trellis sibling prefill rows=" + std::to_string(rows));

        // Mixed quantization (Trellis wq_a/wkv/wq_b/idx.wq_b + Q8 affine compressor)
        uint64_t m_off_g = 0, m_off_r = 0, m_on_g = 0, m_on_r = 0;
        const Array ref_mix = run_prefill(mixed_model, "0", m_off_g, m_off_r);
        const Array opt_mix = run_prefill(mixed_model, "1", m_on_g, m_on_r);
        require_true(m_off_g == 0u && m_off_r == 0u, "mixed quant ENV=0 must not invoke sibling stacking");
        if (has_nax) {
            if (rows <= 16) {
                require_true(m_on_g == 7u && m_on_r == 0u,
                             "mixed quant expected 7 sibling group calls for rows=" + std::to_string(rows));
            } else {
                require_true(m_on_r == 7u && m_on_g == 0u,
                             "mixed quant expected 7 shared rotate calls for rows=64");
            }
        }
        bit_eq(ref_mix, opt_mix, "mixed quant sibling prefill rows=" + std::to_string(rows));
    }

    // 2b. True two-stage DS_CONE prefill (use_cone=true, flush_cone=false -> true) triggering replay_cone_decoder.
    {
        std::vector<std::vector<int32_t>> chunks(3, std::vector<int32_t>(16));
        for (int c = 0; c < 3; ++c) {
            for (int i = 0; i < 16; ++i) {
                chunks[static_cast<size_t>(c)][static_cast<size_t>(i)] = ((c * 16 + i) * 11 + 5) % cfg.vocab_size;
            }
        }
        auto run_cone_seq = [&](const char* env_val, bool use_cone) {
            ScopedSibEnv env(env_val);
            Session s(cfg, 96);
            std::vector<Session*> lanes{&s};
            std::vector<Array> out;
            for (int c = 0; c < 3; ++c) {
                const bool is_final = (c == 2);
                forward_prefill_cohort(full_model, lanes,
                                       {{chunks[static_cast<size_t>(c)], {}, is_final, false, is_final}},
                                       nullptr, vf::precision::exact, use_cone, out);
                if (use_cone && !is_final) {
                    require_true(s.cone.active != nullptr,
                                 "DS_CONE chunk must keep active PrefillCohort before final flush");
                }
            }
            if (use_cone) {
                require_true(s.cone.skipped_upper_rows > 0u,
                             "DS_CONE must evict upper rows before replay_cone_decoder");
                require_true(s.cone.active == nullptr, "DS_CONE final flush must clear active cohort");
            }
            mx::eval(out[0]);
            return out[0];
        };
        const Array stock_no_cone = run_cone_seq("0", false);
        const Array cone_off = run_cone_seq("0", true);
        const Array cone_on = run_cone_seq("1", true);
        bit_eq(stock_no_cone, cone_off, "DS_CONE ENV=0 vs non-cone");
        bit_eq(cone_off, cone_on, "DS_CONE ENV=1 vs ENV=0");
    }

    // 3. Multi-step batched decode (W=3, 3 consecutive steps: even->odd pooling->subsequent attention read).
    {
        const std::vector<int32_t> seed_toks{2, 5, 9, 14, 19, 23};
        const SnapshotIdentity id{9221u, config_digest(cfg), vf::precision::exact, kSnapshotVersion};
        Session base(cfg, 64);
        {
            ScopedSibEnv off("0");
            std::vector<Session*> vb{&base};
            std::vector<Array> unused;
            forward_prefill_cohort(full_model, vb, {{seed_toks, {}, true, false, false}}, nullptr,
                                   vf::precision::exact, false, unused);
        }
        const auto blocks = export_blocks(base, id);
        const auto anchor = export_anchor(base, id);
        auto run_dec_steps = [&](const char* env_val, std::vector<uint64_t>& step_grps) {
            ScopedSibEnv env(env_val);
            std::vector<Session> lanes;
            lanes.reserve(3);
            std::vector<Session*> ptrs;
            ptrs.reserve(3);
            for (int i = 0; i < 3; ++i) {
                lanes.emplace_back(cfg, 64);
                import_snapshot(lanes.back(), blocks, anchor, id);
                ptrs.push_back(&lanes.back());
            }
            std::vector<Array> step_logits;
            step_logits.reserve(3);
            for (int step = 0; step < 3; ++step) {
                std::vector<int32_t> toks{(11 + step * 3) % cfg.vocab_size,
                                          (22 + step * 5) % cfg.vocab_size,
                                          (33 + step * 7) % cfg.vocab_size};
                Array logits(0.0f);
                const uint64_t g0 = vf::trellis::nax_sibling_group_calls;
                forward_decode_batch(full_model, ptrs, toks, nullptr, nullptr, vf::precision::exact, logits);
                mx::eval(logits);
                step_grps.push_back(vf::trellis::nax_sibling_group_calls - g0);
                step_logits.push_back(std::move(logits));
            }
            return step_logits;
        };
        std::vector<uint64_t> off_grps, on_grps;
        const auto ref_dec = run_dec_steps("0", off_grps);
        const auto opt_dec = run_dec_steps("1", on_grps);
        for (size_t s = 0; s < 3; ++s) {
            require_true(off_grps[s] == 0u, "decode ENV=0 must not invoke sibling stacking");
            if (has_nax) {
                require_true(on_grps[s] == 7u,
                             "decode W=3 step " + std::to_string(s) +
                                 " must invoke 7 sibling groups (4 x_attn incl. 4-way L1 + 3 qr_all)");
            }
            bit_eq(ref_dec[s], opt_dec[s], "decode W=3 step " + std::to_string(s) + " sibling parity");
        }
    }

    // 3b. Multi-lane unequal-length !exact_lanes ragged prefill & 2-lane exact forward_verify_cohort
    //     (both SPLIT_ATTN=1 batch_ragged_cohort and SPLIT_ATTN=0 !batch_ragged_cohort 2-way compressor fallback).
    {
        struct ScopedSplitEnv {
            std::optional<std::string> prev;
            explicit ScopedSplitEnv(const char* val) {
                if (const char* p = std::getenv("VESPERFORGE_DSV41_SPLIT_ATTN")) prev = p;
                if (val != nullptr) setenv("VESPERFORGE_DSV41_SPLIT_ATTN", val, 1);
                else unsetenv("VESPERFORGE_DSV41_SPLIT_ATTN");
            }
            ~ScopedSplitEnv() {
                if (prev) setenv("VESPERFORGE_DSV41_SPLIT_ATTN", prev->c_str(), 1);
                else unsetenv("VESPERFORGE_DSV41_SPLIT_ATTN");
            }
        };

        // 2-lane unequal-length !exact_lanes ragged prefill (5 + 9 = 14 <= 16 rows)
        {
            const std::vector<int32_t> t0{1, 4, 7, 10, 13};
            const std::vector<int32_t> t1{2, 5, 8, 11, 14, 17, 20, 23, 26};
            auto run_ragged_pf = [&](const char* env_val, uint64_t& d_grp) {
                ScopedSibEnv env(env_val);
                Session s0(cfg, 64), s1(cfg, 64);
                std::vector<Session*> lanes{&s0, &s1};
                std::vector<Array> out;
                const uint64_t g0 = vf::trellis::nax_sibling_group_calls;
                forward_prefill_cohort(full_model, lanes,
                                       {{t0, {}, true, false, true}, {t1, {}, true, false, true}},
                                       nullptr, vf::precision::exact, false, out);
                mx::eval(out[0], out[1]);
                d_grp = vf::trellis::nax_sibling_group_calls - g0;
                return std::pair{out[0], out[1]};
            };
            uint64_t off_g = 0, on_g = 0;
            auto [r0, r1] = run_ragged_pf("0", off_g);
            auto [o0, o1] = run_ragged_pf("1", on_g);
            require_true(off_g == 0u, "ragged !exact_lanes prefill ENV=0 must not stack");
            if (has_nax) {
                require_true(on_g == 7u, "ragged !exact_lanes prefill must invoke 7 sibling groups");
            }
            bit_eq(r0, o0, "ragged !exact_lanes prefill lane 0");
            bit_eq(r1, o1, "ragged !exact_lanes prefill lane 1");
        }

        // 2-lane exact forward_verify_cohort: SPLIT_ATTN=1 (4-way, on_g==7) and SPLIT_ATTN=0 (2-way comp fallback, on_g==9)
        {
            const std::vector<int32_t> seed_toks{2, 5, 9, 14, 19, 23};
            const SnapshotIdentity id{9229u, config_digest(cfg), vf::precision::exact, kSnapshotVersion};
            Session base(cfg, 64);
            {
                ScopedSibEnv off("0");
                std::vector<Session*> vb{&base};
                std::vector<Array> unused;
                forward_prefill_cohort(full_model, vb, {{seed_toks, {}, true, false, false}}, nullptr,
                                       vf::precision::exact, false, unused);
            }
            const auto blocks = export_blocks(base, id);
            const auto anchor = export_anchor(base, id);
            const std::vector<int32_t> v0{11, 22, 33};
            const std::vector<int32_t> v1{15, 25, 35, 45, 55};
            for (const bool split_on : {true, false}) {
                ScopedSplitEnv split_env(split_on ? "1" : "0");
                auto run_vc = [&](const char* env_val, uint64_t& d_grp) {
                    ScopedSibEnv env(env_val);
                    Session s0(cfg, 64), s1(cfg, 64);
                    import_snapshot(s0, blocks, anchor, id);
                    import_snapshot(s1, blocks, anchor, id);
                    std::vector<VerifyCohortLane> vlanes{
                        {&s0, v0, {}, static_cast<int>(v0.size()), {}},
                        {&s1, v1, {}, static_cast<int>(v1.size()), {}},
                    };
                    Array logits(0.0f);
                    const uint64_t g0 = vf::trellis::nax_sibling_group_calls;
                    (void)forward_verify_cohort(full_model, vlanes, nullptr, vf::precision::exact, &logits, false);
                    mx::eval(logits);
                    d_grp = vf::trellis::nax_sibling_group_calls - g0;
                    return logits;
                };
                uint64_t off_g = 0, on_g = 0;
                const Array ref_vc = run_vc("0", off_g);
                const Array opt_vc = run_vc("1", on_g);
                require_true(off_g == 0u, "verify cohort ENV=0 must not stack");
                if (has_nax) {
                    const uint64_t want = split_on ? 7u : 9u;
                    require_true(on_g == want,
                                 std::string("verify cohort SPLIT_ATTN=") + (split_on ? "1" : "0") +
                                     " expected " + std::to_string(want) + " sibling groups");
                }
                bit_eq(ref_vc, opt_vc, std::string("verify cohort SPLIT_ATTN=") + (split_on ? "1" : "0"));
            }
        }
    }

    // 4. Direct compressor_projections mechanical self-checks:
    //    empty rows==0, strided/non-contiguous slice, float16 dtype, CPU fallback, and row-isolated qNaN/specials.
    {
        const std::string comp = full_model.layer_key(1) + ".attn.compressor";

        // 4a. Empty rows == 0
        {
            ScopedSibEnv on("1");
            const uint64_t g0 = vf::trellis::nax_sibling_group_calls;
            const uint64_t r0 = vf::trellis::nax_shared_rotate_calls;
            auto [kv0, gt0] = compressor_projections(mx::zeros({0, cfg.hidden_size}, mx::bfloat16),
                                                     full_model.weights, comp, true);
            mx::eval(kv0, gt0);
            require_true(kv0.shape() == mx::Shape({0, cfg.head_dim}) && kv0.dtype() == mx::float32,
                         "empty compressor_projections kv shape/dtype mismatch");
            require_true(gt0.shape() == mx::Shape({0, cfg.head_dim}) && gt0.dtype() == mx::float32,
                         "empty compressor_projections gate shape/dtype mismatch");
            require_true(vf::trellis::nax_sibling_group_calls == g0 && vf::trellis::nax_shared_rotate_calls == r0,
                         "empty compressor_projections must not launch sibling kernels");
        }

        // 4b. Strided non-contiguous slice & non-default float16 dtype
        {
            Array src = synth_array({12, cfg.hidden_size}, mx::bfloat16, 9231u, 0.1f);
            Array strided = mx::slice(src, {1, 0}, {11, cfg.hidden_size}, {2, 1}); // [5, hidden] strided
            Array f16 = mx::astype(synth_array({4, cfg.hidden_size}, mx::float32, 9232u, 0.1f), mx::float16);
            mx::eval(src, f16);
            for (const auto& [label, input] : std::vector<std::pair<std::string, Array>>{
                     {"strided_bf16", strided}, {"nondefault_f16", f16}}) {
                Array ref_kv(0.0f), ref_gt(0.0f), opt_kv(0.0f), opt_gt(0.0f);
                {
                    ScopedSibEnv off("0");
                    std::tie(ref_kv, ref_gt) = compressor_projections(input, full_model.weights, comp, true);
                }
                {
                    ScopedSibEnv on("1");
                    const uint64_t g0 = vf::trellis::nax_sibling_group_calls;
                    std::tie(opt_kv, opt_gt) = compressor_projections(input, full_model.weights, comp, true);
                    if (has_nax) {
                        require_true(vf::trellis::nax_sibling_group_calls - g0 == 1u,
                                     "compressor_projections " + label + " must hit sibling group");
                    }
                }
                bit_eq(ref_kv, opt_kv, "compressor_projections " + label + " kv");
                bit_eq(ref_gt, opt_gt, "compressor_projections " + label + " gate");
            }
        }

        // 4c. ScopedDefaultDevice(cpu) negative fallback
        {
            Array x = synth_array({4, cfg.hidden_size}, mx::bfloat16, 9233u, 0.1f);
            mx::eval(x);
            Array ref_kv(0.0f), ref_gt(0.0f), opt_kv(0.0f), opt_gt(0.0f);
            {
                ScopedDefaultDevice cpu(mx::Device::cpu);
                ScopedSibEnv off("0");
                std::tie(ref_kv, ref_gt) = compressor_projections(x, full_model.weights, comp, true);
            }
            {
                ScopedDefaultDevice cpu(mx::Device::cpu);
                ScopedSibEnv on("1");
                const uint64_t g0 = vf::trellis::nax_sibling_group_calls;
                const uint64_t r0 = vf::trellis::nax_shared_rotate_calls;
                std::tie(opt_kv, opt_gt) = compressor_projections(x, full_model.weights, comp, true);
                mx::eval(opt_kv, opt_gt);
                require_true(vf::trellis::nax_sibling_group_calls == g0 && vf::trellis::nax_shared_rotate_calls == r0,
                             "CPU device must bypass NAX sibling stacking");
            }
            bit_eq(ref_kv, opt_kv, "compressor_projections cpu fallback kv");
            bit_eq(ref_gt, opt_gt, "compressor_projections cpu fallback gate");
        }

        // 4d. Row-isolated special values: row 0 normal, row 1 finite specials (+/-0, subnormal),
        //     row 2 +/-Inf, row 3 isolated qNaN (verifies zero NaN bleed into finite rows).
        {
            std::vector<float> buf(static_cast<size_t>(4 * cfg.hidden_size), 0.0f);
            for (int c = 0; c < cfg.hidden_size; ++c) {
                buf[static_cast<size_t>(0 * cfg.hidden_size + c)] = static_cast<float>((c % 17) - 8) * 0.05f;
                const int m = c % 4;
                buf[static_cast<size_t>(1 * cfg.hidden_size + c)] =
                    (m == 0) ? 0.0f : (m == 1) ? -0.0f : (m == 2) ? 1.0e-38f : -1.0e-38f;
                buf[static_cast<size_t>(2 * cfg.hidden_size + c)] =
                    (c == 0) ? std::numeric_limits<float>::infinity()
                             : (c == 1) ? -std::numeric_limits<float>::infinity() : 0.02f;
                buf[static_cast<size_t>(3 * cfg.hidden_size + c)] =
                    (c == 7) ? std::numeric_limits<float>::quiet_NaN() : 0.03f;
            }
            Array x_sp = mx::astype(Array(buf.data(), {4, cfg.hidden_size}, mx::float32), mx::bfloat16);
            mx::eval(x_sp);
            Array ref_kv(0.0f), ref_gt(0.0f), opt_kv(0.0f), opt_gt(0.0f);
            {
                ScopedSibEnv off("0");
                std::tie(ref_kv, ref_gt) = compressor_projections(x_sp, full_model.weights, comp, true);
            }
            {
                ScopedSibEnv on("1");
                const uint64_t g0 = vf::trellis::nax_sibling_group_calls;
                std::tie(opt_kv, opt_gt) = compressor_projections(x_sp, full_model.weights, comp, true);
                if (has_nax) {
                    require_true(vf::trellis::nax_sibling_group_calls - g0 == 1u,
                                 "compressor_projections row-isolated specials must hit sibling group");
                }
            }
            bit_eq(ref_kv, opt_kv, "compressor_projections row-isolated specials kv");
            bit_eq(ref_gt, opt_gt, "compressor_projections row-isolated specials gate");
            // Rows 0 and 1 must stay 100% finite (no NaN bleed from row 3).
            Array r01_kv = mx::contiguous(mx::slice(opt_kv, {0, 0}, {2, cfg.head_dim}));
            Array r01_gt = mx::contiguous(mx::slice(opt_gt, {0, 0}, {2, cfg.head_dim}));
            mx::eval(r01_kv, r01_gt);
            const float* pk = r01_kv.data<float>();
            const float* pg = r01_gt.data<float>();
            for (size_t i = 0; i < r01_kv.size(); ++i) {
                require_true(std::isfinite(pk[i]) && std::isfinite(pg[i]),
                             "finite rows must not receive NaN bleed from isolated qNaN row");
            }
        }

        // 4e. Affine oQ4e control: zero sibling counter increments and bit-exact parity.
        {
            auto affine_model = build_mini_model(cfg, 9241u);
            for (int l = 0; l < cfg.num_layers; ++l) {
                const std::string ap = affine_model.layer_key(l) + ".attn";
                for (const std::string& sub : {ap + ".wq_a", ap + ".wkv", ap + ".wq_b"}) {
                    auto packed = mx::quantize(affine_model.weights.get(sub + ".weight"), 64, 4, "affine");
                    affine_model.weights.tensors.at(sub + ".weight") = std::move(packed[0]);
                    insert_tensor(affine_model.weights, sub + ".scales", std::move(packed[1]));
                    insert_tensor(affine_model.weights, sub + ".biases", std::move(packed[2]));
                    affine_model.weights.overrides[sub] = {64, 4};
                    affine_model.weights.modes[sub] = QuantMode::affine;
                }
            }
            const std::vector<int32_t> toks{3, 7, 11, 15, 19, 23};
            auto run_aff = [&](const char* env_val) {
                ScopedSibEnv env(env_val);
                Session s(cfg, 64);
                std::vector<Session*> lanes{&s};
                std::vector<Array> out;
                const uint64_t g0 = vf::trellis::nax_sibling_group_calls;
                const uint64_t r0 = vf::trellis::nax_shared_rotate_calls;
                forward_prefill_cohort(affine_model, lanes, {{toks, {}, true, false, true}}, nullptr,
                                       vf::precision::exact, false, out);
                mx::eval(out[0]);
                require_true(vf::trellis::nax_sibling_group_calls == g0 &&
                                 vf::trellis::nax_shared_rotate_calls == r0,
                             "oQ4e affine model must not invoke Trellis sibling stacking");
                return out[0];
            };
            bit_eq(run_aff("0"), run_aff("1"), "oQ4e affine control parity");
        }
    }

    // 7. End-to-end DS-V4.1 K=1536 ROT=512 fused q_norm + (wq_b, indexer.wq_b) sibling reuse
    //    and dead qr_all elimination (L0 SWA + L1..L3 Indexer) across rows={24, 33}.
    {
        auto model_1536 = build_sibling_model(true, 9223u, 1536);
        const auto& cfg_1536 = model_1536.config;
        struct ScopedQNormRotEnv {
            std::optional<std::string> prev;
            explicit ScopedQNormRotEnv(const char* v) {
                if (const char* cur = std::getenv("VESPERFORGE_DSV41_FUSED_Q_NORM_ROT512")) prev = cur;
                setenv("VESPERFORGE_DSV41_FUSED_Q_NORM_ROT512", v, 1);
            }
            ~ScopedQNormRotEnv() {
                if (prev) setenv("VESPERFORGE_DSV41_FUSED_Q_NORM_ROT512", prev->c_str(), 1);
                else unsetenv("VESPERFORGE_DSV41_FUSED_Q_NORM_ROT512");
            }
        };
        if (has_nax) {
            size_t off_dispatches = 0;
            {
                ScopedQNormRotEnv qnorm_off("0");
                off_dispatches = prewarm_decode(model_1536).dispatches;
            }
            ScopedQNormRotEnv qnorm_on("1");
            const uint64_t saved_r512 = vf::trellis::rms_norm_rot512_hits.load(std::memory_order_relaxed);
            vf::trellis::rms_norm_rot512_hits.store(67u, std::memory_order_relaxed);
            const auto on_stats = prewarm_decode(model_1536);
            require_true(on_stats.dispatches > off_dispatches,
                         "K=1536 prewarm_decode must dispatch try_rms_norm_project_512 when enabled");
            require_true(vf::trellis::rms_norm_rot512_hits.load(std::memory_order_relaxed) == 67u,
                         "K=1536 prewarm_decode must restore trellis::rms_norm_rot512_hits after real hit");
            vf::trellis::rms_norm_rot512_hits.store(saved_r512, std::memory_order_relaxed);
        }
        for (const int rows : {24, 33}) {
            std::vector<int32_t> toks(static_cast<size_t>(rows));
            for (int i = 0; i < rows; ++i) toks[static_cast<size_t>(i)] = (i * 19 + 3) % cfg_1536.vocab_size;
            auto run_1536 = [&](const char* qnorm_env, uint64_t& d_r512, uint64_t& d_grp) {
                ScopedSibEnv sib_on("1");
                ScopedQNormRotEnv qnorm(qnorm_env);
                Session s(cfg_1536, 96);
                std::vector<Session*> lanes{&s};
                std::vector<Array> out;
                const uint64_t h0 = vf::trellis::rms_norm_rot512_hits.load(std::memory_order_relaxed);
                const uint64_t g0 = vf::trellis::nax_sibling_group_calls;
                forward_prefill_cohort(model_1536, lanes, {{toks, {}, true, false, true}}, nullptr,
                                       vf::precision::exact, false, out);
                mx::eval(out[0]);
                d_r512 = vf::trellis::rms_norm_rot512_hits.load(std::memory_order_relaxed) - h0;
                d_grp = vf::trellis::nax_sibling_group_calls - g0;
                return out[0];
            };
            uint64_t off_h = 0, off_g = 0, on_h = 0, on_g = 0;
            const Array ref = run_1536("0", off_h, off_g);
            const Array got = run_1536("1", on_h, on_g);
            require_true(off_h == 0u, "VESPERFORGE_DSV41_FUSED_Q_NORM_ROT512=0 must record 0 hits");
            if (has_nax) {
                // 4 layers (1 SWA + 3 Indexer) all hit fused rms_norm_rot512.
                require_true(on_h == 4u, "expected 4 fused rms_norm_rot512 hits for rows=" + std::to_string(rows));
                if (rows == 24) {
                    // rows=24 stacks 4 x_attn + 3 (wq_b, indexer.wq_b) = 7 NaxRowsGroupPrimitive launches.
                    require_true(on_g == 7u, "rows=24 fused q_norm must stack all 3 indexer sibling pairs");
                }
            }
            bit_eq(ref, got, "DS-V4.1 K=1536 fused q_norm sibling reuse rows=" + std::to_string(rows));
        }
    }

    std::puts("[trellis trunk sibling stacking] PASS");
}

void test_sliced_cone_replay(bool benchmark = false) {
    constexpr const char* control = "VESPERFORGE_DSV41_FULL_CONE_REPLAY";
    const char* original = std::getenv(control);
    struct RestoreControl {
        const char* name;
        std::optional<std::string> value;
        ~RestoreControl() {
            if (value) setenv(name, value->c_str(), 1);
            else unsetenv(name);
        }
    } restore{control, original ? std::optional<std::string>{original} : std::nullopt};

    struct Case {
        std::vector<int> lengths;
        bool dspark;
        bool bos_sink_guard;
        bool trellis;
        bool small_ring = false;
        int prefix_rows = 0;
    };
    const std::vector<Case> cases{
        {{4096}, false, false, true},
        {{4096}, true, true, false},
        {{4096, 4096, 4096, 4096}, false, true, false},
        {{4096, 3999, 3113, 129}, true, true, true},
        {{4096}, false, true, true, true},
        {{1024}, false, false, true, false, 4096},
        {{1024}, true, true, false, false, 4096},
        {{512}, false, false, true, false, 8192},
        {{512}, true, true, false, false, 8192},
    };
    for (const auto& test : cases) {
        if (benchmark && test.small_ring) continue;
        const size_t width = test.lengths.size();
        const bool wide_weights = width == 1 && !test.small_ring && !test.prefix_rows;
        auto cfg = Config::production_40();
        cfg.hidden_size = cfg.q_lora_rank = cfg.moe_inter_dim = wide_weights ? 1024 : 128;
        cfg.num_heads = 4;
        cfg.head_dim = wide_weights && !test.trellis ? 512 : 128;
        cfg.o_groups = 1;
        cfg.o_lora_rank = 128;
        cfg.vocab_size = 256;
        cfg.moe_experts = 8;
        cfg.moe_topk = 2;
        cfg.index_topk = 16;
        cfg.candidate_topk_blocks = 32;
        cfg.engram_layers.clear();
        cfg.prefill_chunk_rows = std::max(4096, test.prefix_rows);
        cfg.max_position_embeddings = cfg.prefill_chunk_rows + 4096;
        if (test.small_ring) {
            cfg.window_size = 48;
            cfg.swa_ring_size = 64;
            cfg.cone_rows = cfg.default_cone_rows();
        }
        if (test.dspark) {
            cfg.dspark_num_stages = 3;
            cfg.dspark_target_layer_ids = {37, 38, 39};
            cfg.dspark_noise_token_id = cfg.vocab_size - 1;
        }
        auto model = build_mini_model(cfg, 8110u);
        if (test.dspark) {
            const auto source = model.layer_key(0) + ".attn";
            for (int n = 0; n < cfg.dspark_num_stages; ++n) {
                const auto stage = model.key("mtp.") + std::to_string(n) + ".attn";
                for (const auto* suffix : {".wkv.weight", ".kv_norm.weight"}) {
                    insert_tensor(model.weights, stage + suffix, model.weights.get(source + suffix));
                }
            }
            insert_tensor(model.weights, model.key("mtp.0.main_proj.weight"),
                          synth_array({cfg.hidden_size, 3 * cfg.hidden_size}, mx::bfloat16, 8111u, 0.08f));
            insert_tensor(model.weights, model.key("mtp.0.main_norm.weight"),
                          mx::ones({cfg.hidden_size}, mx::bfloat16));
        }
        if (test.bos_sink_guard) {
            const std::array<BosSinkExpertEntry, 4> sinks{{{20, 0}, {24, 1}, {32, 2}, {39, 3}}};
            model.enable_bos_sink_guard_for_test(sinks);
        }
        if (test.trellis) {
            install_trellis_test_weights(model, cfg.candidate_source_layer);
        } else {
            for (int layer = cfg.candidate_source_layer; layer < cfg.num_layers; ++layer) {
                for (const auto* suffix : {".attn.wq_a", ".attn.wkv", ".ffn.experts.w1",
                                           ".ffn.experts.w3", ".ffn.experts.w2",
                                           ".ffn.shared_experts.w1", ".ffn.shared_experts.w3"}) {
                    const auto key = model.layer_key(layer) + suffix;
                    const auto packed = mx::quantize(model.weights.get(key + ".weight"), 64, 4, "affine");
                    model.weights.tensors.at(key + ".weight") = packed[0];
                    insert_tensor(model.weights, key + ".scales", packed[1]);
                    insert_tensor(model.weights, key + ".biases", packed[2]);
                    model.weights.overrides[key] = {64, 4};
                    model.weights.modes[key] = QuantMode::affine;
                }
            }
            if (wide_weights) {
                for (int layer : {cfg.candidate_source_layer + 1, cfg.candidate_source_layer + 2}) {
                    const auto key = model.layer_key(layer) + ".attn.wo_a";
                    const auto packed = mx::quantize(model.weights.get(key + ".weight"), 32, 8, "mxfp8");
                    model.weights.tensors.at(key + ".weight") = packed[0];
                    insert_tensor(model.weights, key + ".scales", packed[1]);
                    model.weights.overrides[key] = {32, 8};
                    model.weights.modes[key] = QuantMode::mxfp8;
                    model.set_woa8_policy(layer, {.allow_mxfp8_prefill = layer == cfg.candidate_source_layer + 2});
                }
            }
        }

        std::vector<PrefillSegment> prefix, tail;
        for (size_t lane = 0; lane < width; ++lane) {
            auto& first = prefix.emplace_back();
            first.flush_cone = false;
            first.emit_logits = false;
            const int prefix_rows = test.prefix_rows ? test.prefix_rows : 151 + static_cast<int>(lane) * 11;
            for (int i = 0; i < prefix_rows; ++i) {
                first.tokens.push_back(test.prefix_rows ? 1 + i * 29 % (cfg.vocab_size - 1) : 7);
            }
            auto& segment = tail.emplace_back();
            segment.flush_cone = !benchmark;
            segment.emit_logits = !benchmark;
            const int len = test.lengths[lane];
            const bool mixed = width > 1 || !test.bos_sink_guard;
            for (int i = 0; i < len; ++i) {
                const int token = mixed && (i + lane) % 191 == 0
                    ? cfg.bos_token_id : 1 + (i * 17 + lane * 31) % (cfg.vocab_size - 1);
                segment.tokens.push_back(token);
                if (mixed) segment.is_image.push_back((i + lane) % 113 == 0);
            }
        }
        struct Result {
            std::vector<Session> sessions;
            std::vector<Array> logits;
            uint64_t layer_rows = 0;
            double ms = 0;
            size_t peak = 0;
        };
        const auto run = [&](bool full, bool use_cone = true) {
            require_true(setenv(control, full ? "1" : "0", 1) == 0, "could not set cone replay control");
            Result out;
            out.sessions.reserve(width);
            std::vector<Session*> lanes;
            for (size_t i = 0; i < width; ++i) {
                auto& session = out.sessions.emplace_back(cfg);
                session.bos_sink_guard = test.bos_sink_guard;
                lanes.push_back(&session);
            }
            forward_prefill_cohort(model, lanes, prefix, nullptr, vf::precision::exact, use_cone, out.logits);
            require_true((cone_cohort_id(*lanes.front()) != 0) == use_cone, "fixture used the wrong prefix route");
            if (benchmark) {
                forward_prefill_cohort(model, lanes, tail, nullptr, vf::precision::exact, true, out.logits);
                mx::synchronize();
                mx::reset_peak_memory();
                const auto start = std::chrono::steady_clock::now();
                for (auto* lane : lanes) flush_cone_tail(model, *lane, vf::precision::exact);
                mx::synchronize();
                out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
                out.peak = mx::get_peak_memory();
            } else {
                auto profile = std::make_shared<ProfileRun>(true, cfg.prefill_chunk_rows, test.dspark);
                ProfileScope scope(profile, true);
                forward_prefill_cohort(model, lanes, tail, nullptr, vf::precision::exact, use_cone, out.logits);
                out.layer_rows = scope.totals.cone_replay_layer_rows;
            }
            require_true(cone_cohort_id(*lanes.front()) == 0, "fixture did not flush the cone");
            return out;
        };
        if (benchmark) {
            for (bool full : {true, false}) run(full);
            for (bool full : {true, false, false, true}) {
                const auto out = run(full);
                std::printf("[cone replay ABBA] W=%zu K=%d DSpark=%d guard=%d weights=%s mode=%s ms=%.3f mlx_peak_bytes=%zu\n",
                            width, cfg.hidden_size, test.dspark, test.bos_sink_guard, test.trellis ? "trellis" : "affine",
                            full ? "full" : "sliced", out.ms, out.peak);
                std::fflush(stdout);
            }
            continue;
        }
        const auto expected = run(true);
        auto actual = run(false);
        const auto eager = run(false, false);
        require_true(actual.layer_rows * 4 <= expected.layer_rows * 3 && actual.layer_rows > 0,
                     "sliced cone did not reduce replay layer-rows by at least 25 percent");
        for (const auto* reference : {&expected, &eager}) {
            for (size_t i = 0; i < width; ++i) {
                const auto& a = actual.sessions[i];
                const auto& e = reference->sessions[i];
                const auto label = std::string(reference == &eager ? "eager" : "full replay") +
                    " W=" + std::to_string(width) + " lane=" + std::to_string(i);
                require_true(compare_exact_f32(reference->logits[i], actual.logits[i], label).equal,
                             label + " logits changed");
                require_true(a.cursor == e.cursor, label + " cursor changed");
                for (int l = 0; l < cfg.num_layers; ++l) {
                    const auto& want = e.swa_rings[l];
                    const auto& got = a.swa_rings[l];
                    require_true(want.length() == got.length() &&
                                     mx::array_equal(want.ring_array(), got.ring_array()).item<bool>(),
                                 label + " SWA ring changed at layer " + std::to_string(l));
                }
                for (int s = 0; s < cfg.dspark_num_stages; ++s) {
                    const auto& want = e.dspark_rings[s];
                    const auto& got = a.dspark_rings[s];
                    require_true(want.length() == got.length() && want.valid_start() == got.valid_start() &&
                                     compare_exact_bf16(want.ring_array(), got.ring_array(), label).equal,
                                 label + " DSpark ring changed at stage " + std::to_string(s));
                }
            }
        }
        if (test.prefix_rows) {
            const SnapshotIdentity identity{8110u, config_digest(cfg), vf::precision::exact, kSnapshotVersion};
            const auto& reference = eager.sessions.front();
            const auto blocks = export_blocks(reference, identity);
            const auto anchor = export_anchor(reference, identity);
            auto& session = actual.sessions.front();
            const auto check_snapshot = [&] {
                require_true(export_blocks(session, identity) == blocks &&
                             export_anchor(session, identity) == anchor, "sliced cone snapshot changed");
            };
            check_snapshot();
            const auto mark = vf::transaction::savepoint(session, model, false);
            Array discarded(0.0f);
            std::vector<Session*> lanes{&session};
            forward_decode_batch(model, lanes, {31}, nullptr, nullptr, vf::precision::exact, discarded, true);
            mx::eval(discarded);
            vf::transaction::rollback(session, mark);
            vf::transaction::commit(session, mark);
            check_snapshot();

            Session restored(cfg);
            restored.bos_sink_guard = test.bos_sink_guard;
            import_snapshot(restored, blocks, anchor, identity);
            std::vector<Session*> restored_lanes{&restored};
            Array resumed(0.0f), want(0.0f);
            forward_decode_batch(model, lanes, {37}, nullptr, nullptr, vf::precision::exact, resumed, true);
            forward_decode_batch(model, restored_lanes, {37}, nullptr, nullptr, vf::precision::exact, want, true);
            require_true(compare_exact_f32(want, resumed, "sliced cone rollback and snapshot continuation").equal,
                         "sliced cone rollback and snapshot continuation changed");
        }
        std::printf("[cone replay] W=%zu K=%d SWA=%d DSpark=%d guard=%d Trellis=%d prompt=%d+%d layer-rows=%llu->%llu 0 ULP\n",
                    width, cfg.hidden_size, cfg.swa_ring_size, test.dspark, test.bos_sink_guard, test.trellis,
                    static_cast<int>(prefix.front().tokens.size()), test.lengths.front(),
                    static_cast<unsigned long long>(expected.layer_rows),
                    static_cast<unsigned long long>(actual.layer_rows));
        std::fflush(stdout);
    }
}

// A chunk paused at any layer boundary must finish with the bytes of an uninterrupted chunk,
// whatever other sessions run during the pause.
void test_prefill_pause_zero_ulp() {
    auto cfg = Config::production_40();
    cfg.hidden_size = 64;
    cfg.vocab_size = 256;
    cfg.num_heads = 8;
    cfg.head_dim = 64;
    cfg.rope_head_dim = 32;
    cfg.q_lora_rank = 64;
    cfg.o_groups = 2;
    cfg.o_lora_rank = 32;
    cfg.moe_experts = 8;
    cfg.moe_topk = 2;
    cfg.moe_inter_dim = 64;
    cfg.index_n_heads = 4;
    cfg.index_head_dim = 64;
    cfg.index_topk = 16;
    cfg.candidate_topk_blocks = 32;
    cfg.max_position_embeddings = 8192;
    cfg.prefill_chunk_rows = 256;
    cfg.engram_n_cols = 4;
    cfg.engram_head_dim = 32;
    cfg.dspark_num_stages = 1;
    cfg.dspark_noise_token_id = cfg.vocab_size - 1;
    cfg.dspark_target_layer_ids = {37, 38, 39};
    cfg.dspark_n_routed_experts = cfg.moe_experts;
    cfg.dspark_num_experts_per_tok = cfg.moe_topk;
    auto model = build_mini_model(cfg, 6101u);
    const auto attn = model.layer_key(0) + ".attn";
    const auto stage = model.key("mtp.0");
    insert_tensor(model.weights, stage + ".attn.wkv.weight", model.weights.get(attn + ".wkv.weight"));
    insert_tensor(model.weights, stage + ".attn.kv_norm.weight", model.weights.get(attn + ".kv_norm.weight"));
    insert_tensor(model.weights, stage + ".main_proj.weight",
                  synth_array({cfg.hidden_size, 3 * cfg.hidden_size}, mx::bfloat16, 6102u, 0.08f));
    insert_tensor(model.weights, stage + ".main_norm.weight", mx::ones({cfg.hidden_size}, mx::bfloat16));
    const std::array<BosSinkExpertEntry, 3> sinks{{{3, 1}, {17, 5}, {30, 2}}};
    model.enable_bos_sink_guard_for_test(sinks);
    const SnapshotIdentity identity{6101u, config_digest(cfg), vf::precision::exact, kSnapshotVersion};
    const int mid = cfg.candidate_source_layer;

    const auto make_session = [&] {
        Session session(cfg);
        session.bos_sink_guard = true;
        return session;
    };
    const auto make_segment = [&](int rows, int salt, bool last) {
        std::vector<int32_t> tokens(rows);
        std::vector<uint8_t> images(rows);
        for (int t = 0; t < rows; ++t) {
            tokens[t] = (t * 17 + salt * 31) % cfg.vocab_size;
            images[t] = (t + salt) % 29 == 0;
        }
        return PrefillSegment{.tokens = std::move(tokens), .is_image = std::move(images),
                              .flush_cone = last, .emit_logits = last};
    };
    // Lane inputs come in caller order. The provider packs them in the lane order of the trunk.
    const auto make_engram = [&](const std::vector<PrefillSegment>& segments, int salt) {
        std::vector<Array> lanes;
        for (size_t i = 0; i < segments.size(); ++i) {
            lanes.push_back(synth_array({static_cast<int>(segments[i].tokens.size()),
                                         cfg.engram_n_cols * cfg.engram_head_dim},
                                        mx::bfloat16, 6200u + salt * 97 + i * 1579, 0.25f));
        }
        EngramBatchInput engram;
        engram.provider = [lanes = std::move(lanes)](int, int, std::span<const size_t> order) {
            std::vector<Array> rows;
            for (size_t i = 0; i < lanes.size(); ++i) rows.push_back(lanes[order.empty() ? i : order[i]]);
            return std::optional<EngramLayerInput>{{.embeddings_bf16 = mx::concatenate(rows, 0)}};
        };
        return engram;
    };
    const auto pointers = [](std::vector<Session>& sessions) {
        std::vector<Session*> out;
        for (auto& session : sessions) out.push_back(&session);
        return out;
    };
    const auto make_group = [&](size_t width) {
        std::vector<Session> out;
        for (size_t i = 0; i < width; ++i) out.push_back(make_session());
        return out;
    };
    const auto throws = [](auto&& call) {
        try {
            call();
        } catch (const std::exception&) {
            return true;
        }
        return false;
    };
    // Whether the call failed because its session has a paused prefill.
    const auto rejects_pause = [](auto&& call) {
        try {
            call();
        } catch (const std::logic_error& error) {
            return std::string_view(error.what()) == "DeepSeek session has a paused prefill";
        }
        return false;
    };
    const auto require_same_state = [&](Session& expected, Session& actual, const std::string& label) {
        flush_cone_tail(model, expected, vf::precision::exact);
        flush_cone_tail(model, actual, vf::precision::exact);
        require_true(expected.cursor == actual.cursor && expected.eng_hist == actual.eng_hist &&
                         expected.eng_hist_image == actual.eng_hist_image,
                     label + ": host state differs");
        require_true(export_blocks(expected, identity) == export_blocks(actual, identity) &&
                         export_anchor(expected, identity) == export_anchor(actual, identity),
                     label + ": saved state differs");
        const auto& want = expected.dspark_rings[0];
        const auto& got = actual.dspark_rings[0];
        require_true(want.length() == got.length() && want.valid_start() == got.valid_start() &&
                         compare_exact_bf16(want.ring_array(), got.ring_array(), label + " DSpark ring").equal,
                     label + ": DSpark state differs");
    };
    const auto require_same_decode = [&](std::vector<Session>& expected, std::vector<Session>& actual,
                                         const std::string& label) {
        auto want_lanes = pointers(expected), got_lanes = pointers(actual);
        for (int step = 0; step < 2; ++step) {
            const std::vector<int32_t> tokens(expected.size(), 61 + step);
            Array want(0.0f), got(0.0f);
            forward_decode_batch(model, want_lanes, tokens, nullptr, nullptr, vf::precision::exact, want);
            forward_decode_batch(model, got_lanes, tokens, nullptr, nullptr, vf::precision::exact, got);
            require_true(compare_exact_f32(want, got, label + " decode").equal, label + ": decode differs");
        }
        for (size_t i = 0; i < expected.size(); ++i) require_same_state(expected[i], actual[i], label);
    };

    // Sessions that run during a pause: one decodes and verifies, the other prefills in chunks.
    struct Visitors {
        std::vector<Session> decoding, prefilling;
        int visits = 0;
    };
    const auto make_visitors = [&](size_t prefill_width) {
        Visitors out{make_group(1), make_group(prefill_width)};
        auto lanes = pointers(out.decoding);
        std::vector<Array> logits;
        forward_prefill_cohort(model, lanes, {make_segment(40, 91, true)}, nullptr, vf::precision::exact, true, logits);
        return out;
    };
    const auto visit = [&](Visitors& visitors) {
        auto decoding = pointers(visitors.decoding), prefilling = pointers(visitors.prefilling);
        Array token(0.0f), verify(0.0f);
        forward_decode_batch(model, decoding, {7 + visitors.visits}, nullptr, nullptr, vf::precision::exact, token);
        forward_verify_step(model, *decoding[0], {11, 13, 19}, nullptr, nullptr, vf::precision::exact, 0, {}, &verify);
        std::vector<PrefillSegment> segments;
        for (size_t i = 0; i < prefilling.size(); ++i) {
            segments.push_back(make_segment(33, 70 + visitors.visits + static_cast<int>(i), false));
        }
        std::vector<Array> logits;
        require_true(forward_prefill_cohort(model, prefilling, segments, nullptr, vf::precision::exact, true, logits),
                     "a call without a pause must finish");
        ++visitors.visits;
        return std::array{token, verify};
    };

    struct Case {
        const char* name;
        size_t width;
        bool use_cone;
        bool last;
        bool rotate;            // Reuse the cohort in another caller order.
        size_t visitor_width;   // Four prefilling visitors evict the paused cohort's midpoints.
        vf::precision::Plan plan = vf::precision::exact;
        bool every = false;     // Pause once per boundary in separate runs, instead of at all boundaries in one.
    };
    const std::array<Case, 10> cases{{
        {"cone, each boundary", 1, true, true, false, 1, vf::precision::exact, true},
        {"full trunk, each boundary", 1, false, true, false, 1, vf::precision::exact, true},
        {"cone", 1, true, false, false, 1},
        {"cone evicted", 1, true, true, false, 4},
        {"cone evicted, deferred", 1, true, false, false, 4},
        {"ragged cone", 4, true, true, true, 1},
        {"ragged cone evicted", 4, true, true, true, 4},
        {"ragged cone evicted, deferred", 3, true, false, true, 4},
        {"ragged full trunk", 4, false, true, false, 1},
        {"ragged cone with the prefill plan", 4, true, true, true, 4, vf::precision::c_ds41_prefill},
    }};
    for (const auto& test : cases) {
        const int layers = test.use_cone ? mid : cfg.num_layers;
        // Boundary 0 stands for a pause at every boundary of one chunk.
        for (int boundary = test.every ? 1 : 0; boundary < (test.every ? layers : 1); ++boundary) {
            const std::string label = std::string(test.name) + " boundary " + std::to_string(boundary);
            auto expected = make_group(test.width), actual = make_group(test.width);
            auto want_lanes = pointers(expected), got_lanes = pointers(actual);
            auto want_visitors = make_visitors(test.visitor_width), got_visitors = make_visitors(test.visitor_width);
            std::vector<Array> want, got;
            size_t pauses = 0;
            for (int chunk = 0; chunk < 3; ++chunk) {
                std::vector<PrefillSegment> segments;
                for (size_t i = 0; i < test.width; ++i) {
                    segments.push_back(make_segment(131 - 9 * static_cast<int>(i), chunk * 5 + static_cast<int>(i),
                                                    test.last && chunk == 2));
                }
                if (test.rotate && chunk > 0) {
                    std::rotate(want_lanes.begin(), want_lanes.begin() + 1, want_lanes.end());
                    std::rotate(got_lanes.begin(), got_lanes.begin() + 1, got_lanes.end());
                }
                const auto engram = make_engram(segments, chunk);
                require_true(forward_prefill_cohort(model, want_lanes, segments, &engram, test.plan, test.use_cone, want),
                             label + ": reference did not finish");
                std::vector<int> polled;
                PrefillPause pause{.yield = [&](int next_layer) {
                    polled.push_back(next_layer);
                    return chunk > 0 && (boundary == 0 || boundary == next_layer);
                }, .trunk = nullptr};
                while (!forward_prefill_cohort(model, got_lanes, segments, &engram, test.plan, test.use_cone, got,
                                               &pause)) {
                    ++pauses;
                    require_true(pause.active(), label + ": a stopped call must hold its trunk");
                    // Layers 1 and 14 read the two Engram tables.
                    const int next = polled.back();
                    require_true(pause.next_layer() == next &&
                                     pause.next_engram_table(cfg) == (next <= 1 ? 0u : next <= 14 ? 1u : 2u),
                                 label + ": wrong next layer or Engram table");
                    const auto want_out = visit(want_visitors);
                    const auto got_out = visit(got_visitors);
                    for (size_t i = 0; i < want_out.size(); ++i) {
                        require_true(compare_exact_f32(want_out[i], got_out[i], label + " visitor").equal,
                                     label + ": the pause changed a visiting session");
                    }
                    if (test.use_cone && test.visitor_width == 4) {
                        require_true(std::none_of(actual.begin(), actual.end(), cone_midpoint_resident),
                                     label + ": visitors did not evict the paused cohort");
                    }
                }
                require_true(!pause.active(), label + ": a finished call must release its trunk");
                std::vector<int> boundaries(layers - 1);
                std::iota(boundaries.begin(), boundaries.end(), 1);
                require_true(polled == boundaries, label + ": each layer must run once");
            }
            require_true(pauses == (boundary == 0 ? 2u * (layers - 1) : 2u), label + ": wrong pause count");
            if (test.last) {
                for (size_t i = 0; i < test.width; ++i) {
                    require_true(compare_exact_f32(want[i], got[i], label + " prefill").equal,
                                 label + ": prefill logits differ");
                }
            }
            for (size_t i = 0; i < test.width; ++i) require_same_state(expected[i], actual[i], label);
            require_same_decode(expected, actual, label);
            for (size_t i = 0; i < want_visitors.prefilling.size(); ++i) {
                require_same_state(want_visitors.prefilling[i], got_visitors.prefilling[i], label + " visitor");
            }
            require_same_decode(want_visitors.decoding, got_visitors.decoding, label + " visitor");
        }
        std::printf("[prefill-pause] %s 0-ULP\n", test.name);
        std::fflush(stdout);
    }

    // Two trunks can wait at once and finish in either order.
    {
        auto expected = make_group(2), actual = make_group(2);
        std::array<PrefillPause, 2> pauses;
        std::array<std::vector<PrefillSegment>, 2> segments;
        std::array<std::vector<Array>, 2> want, got;
        const auto run = [&](std::vector<Session>& group, size_t i, std::vector<Array>& out, PrefillPause* pause) {
            std::vector<Session*> lane{&group[i]};
            return forward_prefill_cohort(model, lane, segments[i], nullptr, vf::precision::exact, true, out, pause);
        };
        for (size_t i = 0; i < 2; ++i) {
            segments[i] = {make_segment(130, 40 + static_cast<int>(i), true)};
            run(expected, i, want[i], nullptr);
            pauses[i].yield = [i](int next_layer) { return next_layer == 5 + static_cast<int>(i) * 6; };
            require_true(!run(actual, i, got[i], &pauses[i]), "trunk did not pause");
        }
        for (size_t i : {size_t{0}, size_t{1}}) {
            require_true(run(actual, i, got[i], &pauses[i]) &&
                             compare_exact_f32(want[i][0], got[i][0], "two paused trunks").equal,
                         "a second paused trunk changed logits");
        }
        require_same_decode(expected, actual, "two paused trunks");
    }

    // Another cohort keeps its midpoints when a cohort that lost a lane continues with the rest.
    for (bool paused : {false, true}) {
        const auto run = [&](std::vector<Session>& group, int salt, bool use_cone, PrefillPause* pause = nullptr) {
            auto lanes = pointers(group);
            std::vector<PrefillSegment> segments;
            for (size_t i = 0; i < lanes.size(); ++i) {
                segments.push_back(make_segment(64, salt + static_cast<int>(i), false));
            }
            std::vector<Array> logits;
            return forward_prefill_cohort(model, lanes, segments, nullptr, vf::precision::exact, use_cone, logits, pause);
        };
        auto reduced = make_group(2), kept = make_group(2), want_reduced = make_group(2), want_kept = make_group(2);
        run(reduced, 50, true);
        run(kept, 60, true);
        run(want_reduced, 50, false);
        run(want_kept, 60, false);
        reduced.pop_back();
        want_reduced.pop_back();
        run(want_reduced, 55, false);
        PrefillPause pause{.yield = [&](int next_layer) { return paused && next_layer == 9; }, .trunk = nullptr};
        require_true(run(reduced, 55, true, &pause) == !paused, "wrong pause of the reduced cohort");
        if (paused) require_true(run(reduced, 55, true, &pause), "the reduced cohort did not resume");
        require_true(std::all_of(kept.begin(), kept.end(), cone_midpoint_resident) &&
                         cone_midpoint_resident(reduced[0]),
                     "lanes freed by a flush still counted against the other cohort");
        require_same_decode(want_reduced, reduced, "reduced cohort");
        require_same_decode(want_kept, kept, "kept cohort");
    }

    // A paused session accepts only the resume with the arguments of its call.
    {
        auto expected = make_group(2), actual = make_group(2);
        auto want_lanes = pointers(expected), got_lanes = pointers(actual);
        const std::vector<PrefillSegment> segments{make_segment(80, 3, true), make_segment(80, 4, true)};
        std::vector<Array> want, got;
        forward_prefill_cohort(model, want_lanes, segments, nullptr, vf::precision::exact, true, want);
        PrefillPause pause{.yield = [](int next_layer) { return next_layer == 11; }, .trunk = nullptr};
        const auto resume = [&](std::vector<Session*> lanes, const std::vector<PrefillSegment>& with,
                                vf::precision::Plan plan, bool use_cone) {
            return forward_prefill_cohort(model, lanes, with, nullptr, plan, use_cone, got, &pause);
        };
        require_true(!resume(got_lanes, segments, vf::precision::exact, true), "trunk did not pause");
        auto changed = segments;
        changed[1].tokens[7] ^= 1;
        Array scores(0.0f);
        std::vector<Session*> first{got_lanes[0]};
        const auto blocks = export_blocks(expected[0], identity);
        const auto anchor = export_anchor(expected[0], identity);
        const Array hidden = mx::zeros({1, cfg.hc_mult, cfg.hidden_size}, mx::bfloat16);
        const Array pre_mix = mx::zeros({1, cfg.hc_mult}, mx::float32);
        LaneSharedAttn shared;
        const std::array propose{DsparkProposeLane{first[0], 5, 1}};
        const std::vector<std::pair<const char*, std::function<void()>>> guarded{
            {"turn commit", [&] { first[0]->commit_turn(1); }},
            {"step commit", [&] { first[0]->commit_step(1); }},
            {"context limit", [&] { first[0]->set_context_limit(cfg.max_position_embeddings); }},
            {"single layer", [&] {
                forward_prefill_layer(model, 0, hidden, pre_mix, *first[0], shared, nullptr, vf::precision::exact);
            }},
            {"DSpark proposal", [&] { forward_dspark_propose(model, *first[0], 5, 1); }},
            {"DSpark proposal batch", [&] { forward_dspark_propose_batch(model, propose); }},
            {"snapshot importer", [&] { SnapshotImporter(*first[0], anchor, identity); }},
            {"snapshot import", [&] { import_snapshot(*first[0], blocks, anchor, identity); }},
        };
        for (const auto& [name, call] : guarded) {
            require_true(rejects_pause(call), std::string("a paused session accepted: ") + name);
        }
        const std::vector<std::pair<const char*, std::function<void()>>> rejected{
            {"other routing guard", [&] {
                struct Restore {
                    Session& session;
                    ~Restore() { session.bos_sink_guard = true; }
                } restore{*got_lanes[1]};
                got_lanes[1]->bos_sink_guard = false;
                resume(got_lanes, segments, vf::precision::exact, true);
            }},
            {"other tokens", [&] { resume(got_lanes, changed, vf::precision::exact, true); }},
            {"other lane order", [&] { resume({got_lanes[1], got_lanes[0]}, segments, vf::precision::exact, true); }},
            {"other lanes", [&] { resume({got_lanes[0], want_lanes[1]}, segments, vf::precision::exact, true); }},
            {"other plan", [&] { resume(got_lanes, segments, vf::precision::c_ds41_prefill, true); }},
            {"other trunk", [&] { resume(got_lanes, segments, vf::precision::exact, false); }},
            {"new prefill", [&] {
                forward_prefill_cohort(model, got_lanes, segments, nullptr, vf::precision::exact, true, got);
            }},
            {"decode", [&] {
                forward_decode_batch(model, first, {5}, nullptr, nullptr, vf::precision::exact, scores);
            }},
            {"verify", [&] {
                forward_verify_step(model, *first[0], {5, 6}, nullptr, nullptr, vf::precision::exact);
            }},
            {"flush", [&] { flush_cone_tail(model, *first[0], vf::precision::exact); }},
            {"turn savepoint", [&] { first[0]->save_turn_mark(); }},
            {"step savepoint", [&] { first[0]->save_step_mark(); }},
            {"snapshot", [&] { export_anchor(*first[0], identity); }},
        };
        for (const auto& [name, call] : rejected) {
            require_true(throws(call), std::string("a paused session accepted: ") + name);
        }
        require_true(pause.active() && resume(got_lanes, segments, vf::precision::exact, true),
                     "rejected calls must leave the pause usable");
        for (size_t i = 0; i < 2; ++i) {
            require_true(compare_exact_f32(want[i], got[i], "resume after rejected calls").equal,
                         "a rejected call changed the paused trunk");
        }
        require_same_decode(expected, actual, "resume after rejected calls");
    }

    // Cancel a paused chunk: destroy its session, or roll back to the savepoint before it.
    for (bool step_mark : {false, true}) {
        auto expected = make_group(1), actual = make_group(1);
        auto want_lanes = pointers(expected), got_lanes = pointers(actual);
        std::vector<Array> want, got;
        const std::vector<PrefillSegment> prefix{make_segment(151, 21, true)};
        forward_prefill_cohort(model, want_lanes, prefix, nullptr, vf::precision::exact, true, want);
        forward_prefill_cohort(model, got_lanes, prefix, nullptr, vf::precision::exact, true, got);
        for (int boundary : {1, 3, 9, 15, 21, 39}) {
            const std::vector<PrefillSegment> chunk{make_segment(step_mark ? 7 : 200, 22, true)};
            const uint64_t mark = step_mark ? actual[0].save_step_mark() : actual[0].save_turn_mark();
            {
                PrefillPause pause{.yield = [&](int next_layer) { return next_layer == boundary; }, .trunk = nullptr};
                require_true(!forward_prefill_cohort(model, got_lanes, chunk, nullptr, vf::precision::exact, true, got,
                                                     &pause),
                             "trunk did not pause inside a savepoint");
                require_true(rejects_pause([&] {
                    if (step_mark) actual[0].commit_step(mark);
                    else actual[0].commit_turn(mark);
                }), "a paused session committed its savepoint");
            }
            if (step_mark) {
                actual[0].rollback_step(mark);
                actual[0].commit_step(mark);
            } else {
                actual[0].rollback_turn(mark);
                actual[0].commit_turn(mark);
            }
            require_same_state(expected[0], actual[0], "rollback of a paused chunk");
        }
        const std::vector<PrefillSegment> next{make_segment(66, 23, true)};
        forward_prefill_cohort(model, want_lanes, next, nullptr, vf::precision::exact, true, want);
        forward_prefill_cohort(model, got_lanes, next, nullptr, vf::precision::exact, true, got);
        require_true(compare_exact_f32(want[0], got[0], "prefill after rollback of a paused chunk").equal,
                     "a cancelled chunk changed the next prefill");
        require_same_decode(expected, actual, "rollback of a paused chunk");
    }
    {
        PrefillPause pause{.yield = [](int next_layer) { return next_layer == 5; }, .trunk = nullptr};
        const std::vector<PrefillSegment> segments{make_segment(90, 31, true)};
        std::vector<Array> want, got;
        {
            auto cancelled = make_group(1);
            auto lanes = pointers(cancelled);
            require_true(!forward_prefill_cohort(model, lanes, segments, nullptr, vf::precision::exact, true, got, &pause),
                         "trunk did not pause");
        }
        auto expected = make_group(1), actual = make_group(1);
        auto want_lanes = pointers(expected), got_lanes = pointers(actual);
        require_true(throws([&] {
            forward_prefill_cohort(model, got_lanes, segments, nullptr, vf::precision::exact, true, got, &pause);
        }), "a new session resumed the trunk of a destroyed session");
        pause = {};
        forward_prefill_cohort(model, want_lanes, segments, nullptr, vf::precision::exact, true, want);
        forward_prefill_cohort(model, got_lanes, segments, nullptr, vf::precision::exact, true, got, &pause);
        require_true(compare_exact_f32(want[0], got[0], "prefill after a destroyed paused session").equal,
                     "a cancelled session changed the next prefill");
        require_same_decode(expected, actual, "prefill after a destroyed paused session");
    }
    std::puts("[prefill-pause] resume checks, savepoint rollback and cancelled sessions passed");
}

void test_indexer_tile_eval_pipelining() {
    struct ScopedPipeEnv {
        std::optional<std::string> prev;
        explicit ScopedPipeEnv(const char* val) {
            if (const char* cur = std::getenv("VESPERFORGE_DSV41_INDEXER_PIPE")) {
                prev = cur;
            }
            if (val != nullptr) {
                setenv("VESPERFORGE_DSV41_INDEXER_PIPE", val, 1);
            } else {
                unsetenv("VESPERFORGE_DSV41_INDEXER_PIPE");
            }
        }
        ~ScopedPipeEnv() {
            if (prev) {
                setenv("VESPERFORGE_DSV41_INDEXER_PIPE", prev->c_str(), 1);
            } else {
                unsetenv("VESPERFORGE_DSV41_INDEXER_PIPE");
            }
        }
    };

    {
        const mx::Device saved = mx::default_device();
        mx::set_default_device(mx::Device::cpu);
        {
            ScopedPipeEnv env_default(nullptr);
            require_true(!indexer_pipe_enabled(), "CPU device must disable indexer tile pipelining by default");
        }
        {
            ScopedPipeEnv env_force("1");
            require_true(!indexer_pipe_enabled(), "CPU device must disable indexer tile pipelining even when set to 1");
        }
        mx::set_default_device(saved);
    }

    if (mx::default_device() != mx::Device::gpu || !mx::metal::is_available()) {
        std::puts("[indexer pipe] CPU only toggle verified, GPU pipelining skipped");
        return;
    }

    {
        ScopedPipeEnv env_off("0");
        require_true(!indexer_pipe_enabled(), "VESPERFORGE_DSV41_INDEXER_PIPE=0 must disable pipelining");
    }
    {
        ScopedPipeEnv env_on(nullptr);
        require_true(indexer_pipe_enabled(), "GPU default must enable indexer tile pipelining");
    }

    const Config cfg = Config::checkpoint(40);
    const int heads = cfg.index_n_heads;
    const int dim = cfg.index_head_dim;
    const int gs = cfg.index_k_group_size;

    const auto require_bytes_equal = [](const Array& got_in, const Array& want_in, const char* label) {
        auto got = mx::contiguous(got_in);
        auto want = mx::contiguous(want_in);
        mx::eval({got, want});
        require_true(got.shape() == want.shape() && got.dtype() == want.dtype() && got.nbytes() == want.nbytes(),
                     std::string(label) + " shape or dtype mismatch");
        require_true(std::memcmp(got.data<void>(), want.data<void>(), got.nbytes()) == 0,
                     std::string(label) + " bitwise mismatch");
    };

    const auto check_layer_case = [&](int layer, int queries, int visible, uint32_t seed_base,
                                      uint64_t expected_lag, bool measure_peak, bool poison_pool) {
        const int ratio = cfg.compress_ratio(layer);
        const bool is_cand_src = (layer == cfg.candidate_source_layer);
        const int start = visible * ratio - queries;
        auto iq = quant::fp4_ue8m0_bf16_gpu(synth_array({queries, heads, dim}, mx::bfloat16, seed_base, 0.7f), gs);
        auto iw = synth_array({queries, heads}, mx::bfloat16, seed_base + 1u, 0.7f);
        auto packed = quant::pack_fp4_ue8m0_gpu(synth_array({visible, dim}, mx::bfloat16, seed_base + 2u, 0.7f), gs);
        mx::eval({iq, iw, packed});

        Session session(cfg);
        auto& pool = session.global_pools[static_cast<size_t>(cfg.kv_source_index(layer))];
        pool.append_gpu(mx::zeros({visible, cfg.packed_global_kv_bytes_per_row()}, mx::uint8), packed);
        // Materialize index_view outside peak measurements so both paths see identical baseline state.
        auto pre_view = pool.index_view(visible);
        mx::eval(pre_view);
        mx::synchronize();

        const int full_tile_rows = visible > indexer_long_visible ? indexer_long_query_tile : 64;
        const bool wide = indexer_nax_wide_prefill() && indexer_nax_route(iq.dtype(), heads, dim, gs);
        const bool rank16 = wide && visible >= 256 && !stock_indexer_control() &&
            (!is_cand_src || (cfg.candidate_block_size == 8 && indexer_block_max_enabled()));
        const int num_blocks = (visible + cfg.candidate_block_size - 1) / cfg.candidate_block_size;
        const size_t rank_row_bytes = (size_t(visible) + (is_cand_src ? num_blocks : 0)) * sizeof(uint16_t);
        const int max_rank_rows = std::clamp(
            int(std::bit_floor(indexer_rank_tile_bytes / rank_row_bytes)),
            indexer_nax_prefill_rows, indexer_rank_tile_rows);
        uint64_t expected_tiles = 0;
        int first_tile_rows = 0;
        for (int q0 = 0, qn = 0; q0 < queries; q0 += qn) {
            const int rem = queries - q0;
            const bool wide_tile = wide && rem >= indexer_nax_prefill_rows;
            const bool rank_tile = rank16 && wide_tile;
            qn = wide_tile ? indexer_nax_prefill_rows : std::min(full_tile_rows, rem);
            if (rank_tile) {
                const int wide_rows = rem - rem % indexer_nax_prefill_rows;
                qn = std::min(max_rank_rows, wide_rows);
            }
            if (q0 == 0) first_tile_rows = qn;
            ++expected_tiles;
        }
        const uint64_t expected_calls = expected_tiles > expected_lag ? expected_tiles : 0;
        const uint64_t expected_fences = expected_tiles > expected_lag ? expected_tiles - expected_lag : 0;

        LaneSharedAttn stock_shared;
        double stock_peak_mib = 0.0;
        {
            ScopedPipeEnv env_off("0");
            const uint64_t calls_before = indexer_pipe_calls().load(std::memory_order_relaxed);
            const uint64_t fences_before = indexer_pipe_fences().load(std::memory_order_relaxed);
            if (measure_peak) {
                mx::synchronize();
                mx::clear_cache();
                mx::reset_peak_memory();
            }
            const size_t base_active = mx::get_active_memory();
            auto [g, topk, has_g] = attention_select_globals(&iq, &iw, start, queries, layer, session, stock_shared, true);
            require_true(has_g && g.shape(0) >= visible, "stock indexer selection must produce global pool");
            std::vector<Array> roots{topk};
            if (stock_shared.cand_mask) roots.push_back(*stock_shared.cand_mask);
            if (stock_shared.cand_blocks) roots.push_back(*stock_shared.cand_blocks);
            mx::eval(roots);
            mx::synchronize();
            const size_t peak = mx::get_peak_memory();
            stock_peak_mib = double(peak > base_active ? peak - base_active : 0) / (1024.0 * 1024.0);
            const uint64_t calls_after = indexer_pipe_calls().load(std::memory_order_relaxed);
            const uint64_t fences_after = indexer_pipe_fences().load(std::memory_order_relaxed);
            require_true(calls_after == calls_before, "VESPERFORGE_DSV41_INDEXER_PIPE=0 must record zero pipeline hits");
            require_true(fences_after == fences_before, "VESPERFORGE_DSV41_INDEXER_PIPE=0 must record zero pipeline fences");
        }

        std::unordered_set<const void*> tile_poisoned;
        std::unordered_set<const void*> final_poisoned;
        if (poison_pool) {
            constexpr uint32_t kQuietNaN = 0x7fc00000u;
            const int mask_words = (num_blocks + 31) / 32;
            mx::synchronize();
            mx::clear_cache();
            std::vector<Array> tile_decoys;
            std::vector<Array> final_decoys;
            for (int i = 0; i < 4; ++i) {
                tile_decoys.push_back(mx::full({first_tile_rows, cfg.index_topk}, kQuietNaN, mx::uint32));
                tile_decoys.push_back(mx::full({first_tile_rows, mask_words}, kQuietNaN, mx::uint32));
                tile_decoys.push_back(mx::full({first_tile_rows, cfg.candidate_topk_blocks}, kQuietNaN, mx::uint32));
                final_decoys.push_back(mx::full({queries, cfg.index_topk}, kQuietNaN, mx::uint32));
                final_decoys.push_back(mx::full({queries, mask_words}, kQuietNaN, mx::uint32));
                final_decoys.push_back(mx::full({queries, cfg.candidate_topk_blocks}, kQuietNaN, mx::uint32));
            }
            mx::eval(tile_decoys);
            mx::eval(final_decoys);
            mx::synchronize();
            for (const auto& d : tile_decoys) {
                tile_poisoned.insert(d.data<void>());
            }
            for (const auto& d : final_decoys) {
                final_poisoned.insert(d.data<void>());
            }
            tile_decoys.clear();
            final_decoys.clear();
        }

        LaneSharedAttn pipe_shared;
        double pipe_peak_mib = 0.0;
        {
            ScopedPipeEnv env_on(nullptr);
            const uint64_t calls_before = indexer_pipe_calls().load(std::memory_order_relaxed);
            const uint64_t fences_before = indexer_pipe_fences().load(std::memory_order_relaxed);
            if (measure_peak) {
                mx::synchronize();
                mx::clear_cache();
                mx::reset_peak_memory();
            }
            const size_t base_active = mx::get_active_memory();
            static thread_local const std::unordered_set<const void*>* active_tile_poisoned = nullptr;
            static thread_local bool active_tile_hit = false;
            struct ScopedTileObserver {
                void (*prev)(std::span<const Array>);
                explicit ScopedTileObserver(const std::unordered_set<const void*>* target)
                    : prev(indexer_pipe_tile_observer) {
                    active_tile_poisoned = target;
                    active_tile_hit = false;
                    if (target != nullptr) {
                        indexer_pipe_tile_observer = [](std::span<const Array> roots) {
                            for (const auto& arr : roots) {
                                if (active_tile_poisoned->count(arr.data<void>()) > 0) {
                                    active_tile_hit = true;
                                }
                            }
                        };
                    }
                }
                ~ScopedTileObserver() {
                    indexer_pipe_tile_observer = prev;
                    active_tile_poisoned = nullptr;
                }
            } tile_observer(poison_pool ? &tile_poisoned : nullptr);

            auto [g, topk, has_g] = attention_select_globals(&iq, &iw, start, queries, layer, session, pipe_shared, true);
            require_true(has_g && g.shape(0) >= visible, "pipelined indexer selection must produce global pool");
            const bool tile_hit = active_tile_hit;
            std::vector<Array> roots{topk};
            if (pipe_shared.cand_mask) roots.push_back(*pipe_shared.cand_mask);
            if (pipe_shared.cand_blocks) roots.push_back(*pipe_shared.cand_blocks);
            mx::eval(roots);
            mx::synchronize();
            const size_t peak = mx::get_peak_memory();
            pipe_peak_mib = double(peak > base_active ? peak - base_active : 0) / (1024.0 * 1024.0);
            const uint64_t calls_delta = indexer_pipe_calls().load(std::memory_order_relaxed) - calls_before;
            const uint64_t fences_delta = indexer_pipe_fences().load(std::memory_order_relaxed) - fences_before;
            require_true(calls_delta == expected_calls, "pipelined indexer tile submission count mismatch");
            require_true(fences_delta == expected_fences, "pipelined indexer backpressure fence count mismatch");

            if (is_cand_src) {
                require_true(pipe_shared.cand_mask.has_value(), "candidate source must produce cand_mask");
                if (use_compact_cone(cfg, visible) && visible >= indexer_long_visible &&
                    queries >= compact_cone_prefill_min_rows &&
                    indexer_nax_route(iq.dtype(), heads, dim, gs)) {
                    require_true(pipe_shared.cand_blocks.has_value(), "candidate source must produce cand_blocks");
                }
            }

            if (poison_pool) {
                require_true(tile_hit, "pipelined indexer tile output must reuse a qNaN-poisoned cached buffer");
                bool final_hit = final_poisoned.count(topk.data<void>()) > 0;
                if (pipe_shared.cand_mask) {
                    final_hit = final_hit || final_poisoned.count(pipe_shared.cand_mask->data<void>()) > 0;
                }
                if (pipe_shared.cand_blocks) {
                    final_hit = final_hit || final_poisoned.count(pipe_shared.cand_blocks->data<void>()) > 0;
                }
                require_true(final_hit, "pipelined indexer final output must reuse a qNaN-poisoned cached buffer");
            }
        }

        require_bytes_equal(*pipe_shared.topk_idxs, *stock_shared.topk_idxs, "indexer pipe topk");
        require_true(pipe_shared.cand_mask.has_value() == stock_shared.cand_mask.has_value(),
                     "indexer pipe cand_mask presence mismatch");
        if (pipe_shared.cand_mask) {
            require_bytes_equal(*pipe_shared.cand_mask, *stock_shared.cand_mask, "indexer pipe cand_mask");
        }
        require_true(pipe_shared.cand_blocks.has_value() == stock_shared.cand_blocks.has_value(),
                     "indexer pipe cand_blocks presence mismatch");
        if (pipe_shared.cand_blocks) {
            require_bytes_equal(*pipe_shared.cand_blocks, *stock_shared.cand_blocks, "indexer pipe cand_blocks");
        }

        if (measure_peak) {
            const double drop_mib = stock_peak_mib - pipe_peak_mib;
            std::printf("[indexer pipe] layer=%d M=%d vis=%d peak %.1f -> %.1f MiB (delta -%.1f MiB)\n",
                        layer, queries, visible, stock_peak_mib, pipe_peak_mib, drop_mib);
            require_true(drop_mib >= 128.0, "pipelined prefill indexer must reduce peak memory by at least 128 MiB");
        }
    };

    // W=4 prefill chunk (1024 rows = 2 tiles <= 2-lag) skips pipelining with 0-ULP parity.
    check_layer_case(2, 1024, 32768, 905u, 2u, false, false);
    // Non-candidate-source boundary at 65,536 visible keys (2-lag: fences = tiles - 2).
    check_layer_case(2, 2048, 65536, 910u, 2u, false, false);
    // Non-candidate-source above 65,536 visible keys (1-lag: fences = tiles - 1).
    check_layer_case(2, 2048, 65537, 915u, 1u, false, false);
    // Non-multiple tail rows (512 + 512 + 3 rows, 2-lag: fences = tiles - 2).
    check_layer_case(2, 1027, 17408, 918u, 2u, false, false);
    // Candidate-source 1-lag with qNaN pool poisoning and symmetric >= 128 MiB peak drop check.
    check_layer_case(20, 2048, 202048, 920u, 1u, false, true);
    check_layer_case(20, 2048, 202048, 930u, 1u, true, false);
    std::puts("[indexer pipe] GPU multi-tile pipelining, 1-lag/2-lag fence counts, qNaN buffer reuse, and peak drop verified");
}

void test_paged_global_pool_fused_grow() {
    struct ScopedPoolEnv {
        const char* key;
        std::optional<std::string> prev;
        ScopedPoolEnv(const char* k, const char* v) : key(k) {
            if (const char* cur = std::getenv(k)) prev = std::string(cur);
            setenv(k, v, 1);
        }
        ~ScopedPoolEnv() {
            if (prev) setenv(key, prev->c_str(), 1);
            else unsetenv(key);
        }
    };
    auto bytes_eq = [](const Array& a_in, const Array& b_in) {
        auto a = mx::contiguous(a_in);
        auto b = mx::contiguous(b_in);
        mx::eval({a, b});
        if (a.shape() != b.shape() || a.dtype() != b.dtype()) return false;
        return std::memcmp(a.data<uint8_t>(), b.data<uint8_t>(), a.nbytes()) == 0;
    };
    auto make_u8 = [](int rows, int cols, uint32_t seed) {
        std::vector<uint8_t> buf(static_cast<size_t>(rows) * static_cast<size_t>(cols));
        for (size_t i = 0; i < buf.size(); ++i) {
            buf[i] = static_cast<uint8_t>((i * 131u + seed * 17u + (i >> 7)) & 0xffu);
        }
        return Array(buf.data(), {rows, cols}, mx::uint8);
    };

    for (int dim : {288, 68, 36, 34, 17}) {
        constexpr int old_rows = 20, past = 11, add = 5, cap = 32;
        const int wide_cols = dim + 6;
        auto base_old = make_u8(old_rows, wide_cols, 101u + static_cast<uint32_t>(dim));
        auto base_src = make_u8(add * 2, wide_cols, 202u + static_cast<uint32_t>(dim));
        mx::eval({base_old, base_src});

        for (int off : {0, 1, 2, 4}) {
            for (bool eager : {false, true}) {
                auto old_v = mx::slice(base_old, {0, off}, {old_rows, off + dim});
                auto src_v = mx::slice(base_src, {0, off}, {add, off + dim});
                if (eager) {
                    mx::eval({old_v, src_v});
                    require_true(static_cast<int>(old_v.offset()) == off &&
                                     static_cast<int>(src_v.offset()) == off,
                                 "pool grow byte-offset fixture lost offset");
                }
                Array fused(0), stock(0);
                {
                    ScopedPoolEnv on("VESPERFORGE_DSV41_FUSED_POOL_GROW", "1");
                    fused = vf::dsv41::pool_bytes_grow_append(old_v, src_v, past, cap);
                    require_true(fused.has_primitive() &&
                                     std::string_view(fused.primitive().name()) == "CustomKernel",
                                 "pool_bytes_grow_append must dispatch CustomKernel");
                    mx::eval(fused);
                }
                {
                    ScopedPoolEnv off_env("VESPERFORGE_DSV41_FUSED_POOL_GROW", "0");
                    stock = vf::dsv41::pool_bytes_grow_append(old_v, src_v, past, cap);
                    mx::eval(stock);
                }
                require_true(bytes_eq(fused, stock),
                             "pool grow offset parity dim=" + std::to_string(dim));
                auto tail = mx::slice(fused, {past + add, 0}, {cap, dim});
                require_true(bytes_eq(tail, mx::zeros({cap - past - add, dim}, mx::uint8)),
                             "pool grow zero tail mismatch");
            }
        }

        // Non-contiguous transposed src and strided old slice.
        auto src_t = mx::transpose(
            mx::slice(mx::contiguous(mx::transpose(base_src, {1, 0})), {2, 0}, {2 + dim, add}),
            {1, 0});
        auto old_s = mx::slice(base_old, {0, 2}, {old_rows, 2 + dim}, {2, 1});
        mx::eval({src_t, old_s});
        require_true(!src_t.flags().row_contiguous, "pool grow src_t must be non-contiguous");
        Array fused(0), stock(0);
        {
            ScopedPoolEnv on("VESPERFORGE_DSV41_FUSED_POOL_GROW", "1");
            fused = vf::dsv41::pool_bytes_grow_append(old_s, src_t, 7, cap);
            mx::eval(fused);
        }
        {
            ScopedPoolEnv off_env("VESPERFORGE_DSV41_FUSED_POOL_GROW", "0");
            stock = vf::dsv41::pool_bytes_grow_append(old_s, src_t, 7, cap);
            mx::eval(stock);
        }
        require_true(bytes_eq(fused, stock),
                     "pool grow non-contiguous parity dim=" + std::to_string(dim));
    }

    // <8 element guard fallback (both src < 8 and old < 8).
    {
        auto small_old = make_u8(1, 4, 301u);
        auto small_src = make_u8(1, 4, 302u);
        auto big_src = make_u8(4, 4, 303u);
        Array f1(0), s1(0), f2(0), s2(0);
        {
            ScopedPoolEnv on("VESPERFORGE_DSV41_FUSED_POOL_GROW", "1");
            f1 = vf::dsv41::pool_bytes_grow_append(small_old, small_src, 1, 8);
            f2 = vf::dsv41::pool_bytes_grow_append(small_old, big_src, 1, 8);
            mx::eval({f1, f2});
        }
        {
            ScopedPoolEnv off_env("VESPERFORGE_DSV41_FUSED_POOL_GROW", "0");
            s1 = vf::dsv41::pool_bytes_grow_append(small_old, small_src, 1, 8);
            s2 = vf::dsv41::pool_bytes_grow_append(small_old, big_src, 1, 8);
            mx::eval({s1, s2});
        }
        require_true(bytes_eq(f1, s1) && bytes_eq(f2, s2),
                     "pool grow <8 element fallback parity");
    }

    // PagedGlobalPool multi-grow, truncate rollback, truncate(0) grow, snapshot export/restore.
    {
        auto run_pool_seq = [&](const char* env_val) {
            ScopedPoolEnv env("VESPERFORGE_DSV41_FUSED_POOL_GROW", env_val);
            PagedGlobalPool pool(1, 16, 288, 68, 256);
            pool.append_gpu(make_u8(10, 288, 1u), make_u8(10, 68, 2u));  // 0 -> 16
            pool.append_gpu(make_u8(12, 288, 3u), make_u8(12, 68, 4u));  // 10+12=22 -> 32
            if (std::string_view(env_val) == "1") {
                const auto& mb = pool.page_ptr(0)->main_bytes;
                const auto& ib = pool.page_ptr(0)->index_bytes;
                require_true(mb.status() == mx::array::Status::unscheduled && mb.has_primitive() &&
                                 std::string_view(mb.primitive().name()) == "SliceUpdate" &&
                                 !mb.inputs().empty() && mb.inputs()[0].is_available() &&
                                 ib.status() == mx::array::Status::unscheduled && ib.has_primitive() &&
                                 std::string_view(ib.primitive().name()) == "SliceUpdate" &&
                                 !ib.inputs().empty() && ib.inputs()[0].is_available(),
                             "pool replacement grow must materialize prefix slab before lazy slice_update");
            }
            pool.truncate(14);
            pool.append_gpu(make_u8(25, 288, 5u), make_u8(25, 68, 6u));  // 14+25=39 -> 64
            struct VecWriter {
                std::vector<uint8_t> data;
                void bytes(const uint8_t* p, size_t n) { data.insert(data.end(), p, p + n); }
            } w;
            pool.copy_planar_rows_into(0, pool.length(), w);

            PagedGlobalPool restored(1, 16, 288, 68, 256);
            restored.allocate_restored_slab(pool.length());
            const size_t mb = static_cast<size_t>(pool.length()) * 288u;
            const size_t ib = static_cast<size_t>(pool.length()) * 68u;
            restored.write_restored_rows(0,
                                         std::span<const uint8_t>(w.data.data(), mb),
                                         std::span<const uint8_t>(w.data.data() + mb, ib),
                                         pool.length());
            restored.set_restored_rows(pool.length());
            restored.append_gpu(make_u8(40, 288, 7u), make_u8(40, 68, 8u));  // 39+40=79 -> 128
            mx::eval({restored.page_ptr(0)->main_bytes, restored.page_ptr(0)->index_bytes});

            // Also exercise truncate(0) followed by cross-capacity grow.
            pool.truncate(0);
            pool.append_gpu(make_u8(70, 288, 9u), make_u8(70, 68, 10u));  // 0+70 -> 128
            mx::eval({pool.page_ptr(0)->main_bytes, pool.page_ptr(0)->index_bytes});
            return std::array<Array, 4>{
                restored.page_ptr(0)->main_bytes,
                restored.page_ptr(0)->index_bytes,
                pool.page_ptr(0)->main_bytes,
                pool.page_ptr(0)->index_bytes,
            };
        };
        const auto fused_out = run_pool_seq("1");
        const auto stock_out = run_pool_seq("0");
        for (size_t k = 0; k < 4; ++k) {
            require_true(bytes_eq(fused_out[k], stock_out[k]),
                         "pool sequence/truncate/snapshot parity idx=" + std::to_string(k));
        }
    }

    // CPU device fallback.
    {
        const auto prev_dev = mx::default_device();
        mx::set_default_device(mx::Device::cpu);
        try {
            PagedGlobalPool pf(1, 16, 288, 68, 128), ps(1, 16, 288, 68, 128);
            auto m1 = make_u8(16, 288, 11u), i1 = make_u8(16, 68, 12u);
            auto m2 = make_u8(8, 288, 13u), i2 = make_u8(8, 68, 14u);
            {
                ScopedPoolEnv on("VESPERFORGE_DSV41_FUSED_POOL_GROW", "1");
                pf.append_gpu(m1, i1);
                pf.append_gpu(m2, i2);
            }
            {
                ScopedPoolEnv off("VESPERFORGE_DSV41_FUSED_POOL_GROW", "0");
                ps.append_gpu(m1, i1);
                ps.append_gpu(m2, i2);
            }
            require_true(bytes_eq(pf.page_ptr(0)->main_bytes, ps.page_ptr(0)->main_bytes) &&
                             bytes_eq(pf.page_ptr(0)->index_bytes, ps.page_ptr(0)->index_bytes),
                         "pool grow CPU fallback parity");
        } catch (...) {
            mx::set_default_device(prev_dev);
            throw;
        }
        mx::set_default_device(prev_dev);
    }
    std::puts("PagedGlobalPool fused grow-append: all boundary gates passed");
}

void test_paged_global_pool_growth_policy() {
    struct ScopedEnvOpt {
        const char* key;
        std::optional<std::string> prev;
        ScopedEnvOpt(const char* k, const char* v) : key(k) {
            if (const char* cur = std::getenv(k)) prev = std::string(cur);
            if (v) setenv(key, v, 1);
            else unsetenv(key);
        }
        ~ScopedEnvOpt() {
            if (prev) setenv(key, prev->c_str(), 1);
            else unsetenv(key);
        }
    };

    auto bytes_eq = [](const Array& a_in, const Array& b_in) {
        auto a = mx::contiguous(a_in);
        auto b = mx::contiguous(b_in);
        mx::eval({a, b});
        if (a.shape() != b.shape() || a.dtype() != b.dtype()) return false;
        return std::memcmp(a.data<uint8_t>(), b.data<uint8_t>(), a.nbytes()) == 0;
    };
    auto make_u8 = [](int rows, int cols, uint32_t seed) {
        std::vector<uint8_t> buf(static_cast<size_t>(rows) * static_cast<size_t>(cols));
        for (size_t i = 0; i < buf.size(); ++i) {
            buf[i] = static_cast<uint8_t>((i * 131u + seed * 17u + (i >> 7)) & 0xffu);
        }
        return Array(buf.data(), {rows, cols}, mx::uint8);
    };

    // 1. Working-set and concurrency threshold pure function across all tiers and override modes.
    {
        constexpr size_t kGiB = 1024ull * 1024 * 1024;
        static_assert(vf::dsv41::dsv41_pool_eager_release_min_capacity(1, 0, false) == 0);
        static_assert(vf::dsv41::dsv41_pool_eager_release_min_capacity(1, 48 * kGiB, false) == 0);
        static_assert(vf::dsv41::dsv41_pool_eager_release_min_capacity(1, 256 * kGiB, true) == 0);
        static_assert(vf::dsv41::dsv41_pool_eager_release_min_capacity(-1, 0, false) == 0);
        static_assert(vf::dsv41::dsv41_pool_eager_release_min_capacity(-1, 16 * kGiB, false) == 0);
        static_assert(vf::dsv41::dsv41_pool_eager_release_min_capacity(-1, 35 * kGiB, true) == 0);
        static_assert(vf::dsv41::dsv41_pool_eager_release_min_capacity(-1, 36 * kGiB, true) == 65536);
        static_assert(vf::dsv41::dsv41_pool_eager_release_min_capacity(-1, 256 * kGiB, true) == 65536);
        static_assert(vf::dsv41::dsv41_pool_eager_release_min_capacity(-1, 36 * kGiB, false) == 262144);
        static_assert(vf::dsv41::dsv41_pool_eager_release_min_capacity(-1, 48 * kGiB, false) == 262144);
        static_assert(vf::dsv41::dsv41_pool_eager_release_min_capacity(-1, 128 * kGiB, false) == 327680);
        static_assert(vf::dsv41::dsv41_pool_eager_release_min_capacity(-1, 256 * kGiB, false) == 327680);
        static_assert(vf::dsv41::dsv41_pool_eager_release_min_capacity(0, 36 * kGiB, true) == 65536);
        static_assert(vf::dsv41::dsv41_pool_eager_release_min_capacity(0, 48 * kGiB, false) == 262144);
        static_assert(vf::dsv41::dsv41_pool_eager_release_min_capacity(0, 256 * kGiB, false) == 327680);

        const std::array<size_t, 7> ws_grid{
            0, 16 * kGiB, 35 * kGiB, 36 * kGiB, 48 * kGiB, 128 * kGiB, 256 * kGiB};
        for (int mode : {-1, 0, 1}) {
            for (size_t ws : ws_grid) {
                for (bool multi_lane : {false, true}) {
                    const int got =
                        vf::dsv41::dsv41_pool_eager_release_min_capacity(mode, ws, multi_lane);
                    int expected = 327680;
                    if (mode == 1 || ws < 36 * kGiB) {
                        expected = 0;
                    } else if (multi_lane) {
                        expected = 65536;
                    } else if (ws < 128 * kGiB) {
                        expected = 262144;
                    }
                    require_true(got == expected, "pool eager release threshold table mismatch");
                }
            }
        }
        for (size_t ws : ws_grid) {
            for (bool multi_lane : {false, true}) {
                require_true(vf::dsv41::dsv41_pool_eager_release_min_capacity(0, ws, multi_lane) ==
                                 vf::dsv41::dsv41_pool_eager_release_min_capacity(-1, ws, multi_lane),
                             "mode=0 must share the auto release threshold schedule");
            }
        }
    }

    // 2. next_capacity ladder and final-step jump.
    {
        auto walk_caps = [](int page_rows, int max_rows, const char* jump_env) {
            ScopedEnvOpt env("VESPERFORGE_DSV41_POOL_FINAL_JUMP", jump_env);
            const auto prev_dev = mx::default_device();
            mx::set_default_device(mx::Device::cpu);
            std::vector<int> seq;
            try {
                PagedGlobalPool p(1, page_rows, 1, 1, max_rows);
                int cap = 0;
                while (cap < max_rows) {
                    const int next = p.next_capacity(cap + 1);
                    require_true(next > cap && next <= max_rows, "next_capacity must advance");
                    seq.push_back(next);
                    p.allocate_restored_slab(cap + 1);
                    require_true(p.capacity_rows() == next, "restored slab capacity mismatch");
                    cap = next;
                }
            } catch (...) {
                mx::set_default_device(prev_dev);
                throw;
            }
            mx::set_default_device(prev_dev);
            return seq;
        };

        // 200K L20 (max_rows=200704): jumps 131072 -> 200704, skipping 196608.
        const auto seq_200k_jump = walk_caps(4096, 200704, nullptr);
        const std::vector<int> exp_200k_jump{4096, 8192, 16384, 32768, 65536, 131072, 200704};
        require_true(seq_200k_jump == exp_200k_jump, "200K L20 final-step jump sequence mismatch");

        const auto seq_200k_linear = walk_caps(4096, 200704, "0");
        const std::vector<int> exp_200k_linear{
            4096, 8192, 16384, 32768, 65536, 131072, 196608, 200704};
        require_true(seq_200k_linear == exp_200k_linear,
                     "200K L20 linear fallback sequence mismatch");

        // 1M L20 (max_rows=1048576): jumps 524288 -> 1048576, skipping 7 linear steps.
        const auto seq_1m_jump = walk_caps(4096, 1048576, nullptr);
        const std::vector<int> exp_1m_jump{
            4096, 8192, 16384, 32768, 65536, 131072, 196608, 262144, 327680, 393216, 458752,
            524288, 1048576};
        require_true(seq_1m_jump == exp_1m_jump, "1M L20 final-step jump sequence mismatch");

        const auto seq_1m_linear = walk_caps(4096, 1048576, "0");
        require_true(seq_1m_linear.size() == exp_1m_jump.size() + 7u &&
                         seq_1m_linear.back() == 1048576,
                     "1M L20 linear fallback must take 7 more steps");

        // 1M L2/8/14 (max_rows=524288): jumps 262144 -> 524288, skipping 3 linear steps.
        const auto seq_512k_jump = walk_caps(4096, 524288, nullptr);
        const std::vector<int> exp_512k_jump{
            4096, 8192, 16384, 32768, 65536, 131072, 196608, 262144, 524288};
        require_true(seq_512k_jump == exp_512k_jump, "1M ratio-2 final-step jump sequence mismatch");

        // Small context below step_cap must not jump early.
        {
            ScopedEnvOpt env("VESPERFORGE_DSV41_POOL_FINAL_JUMP", nullptr);
            PagedGlobalPool small_pool(1, 4096, 288, 68, 6000);
            require_true(small_pool.next_capacity(3100) == 4096,
                         "small context below step_cap must keep page_rows capacity");
            bool threw = false;
            try {
                small_pool.ensure_capacity(6001);
            } catch (const std::length_error&) {
                threw = true;
            }
            require_true(threw, "ensure_capacity past max_rows must throw std::length_error");
        }
    }

    // 3. Lazy deferral on >= 36 GiB GPU vs unsubmitted_old guard in tight un-evaled loops.
    {
        constexpr size_t kMediumWs = 36ull * 1024 * 1024 * 1024;
        auto m0 = make_u8(4096, 288, 41u);
        auto i0 = make_u8(4096, 68, 42u);
        auto m1 = make_u8(4096, 288, 43u);
        auto i1 = make_u8(4096, 68, 44u);
        auto m2 = make_u8(4096, 288, 45u);
        auto i2 = make_u8(4096, 68, 46u);
        mx::eval({m0, i0, m1, i1, m2, i2});

        auto run_ref = [&](const char* grow_val, bool third) {
            ScopedEnvOpt e1("VESPERFORGE_DSV41_FUSED_POOL_GROW", grow_val);
            ScopedEnvOpt e2("VESPERFORGE_DSV41_POOL_FINAL_JUMP", "0");
            PagedGlobalPool p(1, 4096, 288, 68, 32768);
            p.append_gpu(m0, i0);
            p.append_gpu(m1, i1);
            if (third) p.append_gpu(m2, i2);
            mx::eval({p.page_ptr(0)->main_bytes, p.page_ptr(0)->index_bytes});
            return std::pair<Array, Array>{p.page_ptr(0)->main_bytes, p.page_ptr(0)->index_bytes};
        };

        const auto [ref0_m2, ref0_i2] = run_ref("0", false);
        const auto [ref1_m2, ref1_i2] = run_ref("1", false);
        const auto [ref0_m3, ref0_i3] = run_ref("0", true);

        // Submitted first slab -> second replacement grow stays lazy on >= 36 GiB GPU.
        {
            ScopedEnvOpt e1("VESPERFORGE_DSV41_FUSED_POOL_GROW", nullptr);
            ScopedEnvOpt e2("VESPERFORGE_DSV41_POOL_FINAL_JUMP", nullptr);
            PagedGlobalPool p(1, 4096, 288, 68, 32768);
            p.append_gpu(m0, i0);
            vf::async_eval({p.page_ptr(0)->main_bytes, p.page_ptr(0)->index_bytes});
            p.append_gpu(m1, i1);
            if (vf::dsv41::dsv41_pool_working_set_bytes() >= kMediumWs) {
                require_true(p.page_ptr(0)->main_bytes.status() == mx::array::Status::unscheduled &&
                                 p.page_ptr(0)->main_bytes.has_primitive() &&
                                 p.page_ptr(0)->index_bytes.status() ==
                                     mx::array::Status::unscheduled &&
                                 p.page_ptr(0)->index_bytes.has_primitive(),
                             "submitted old slab replacement grow must stay lazy on >= 36 GiB GPU");
            }
            mx::eval({p.page_ptr(0)->main_bytes, p.page_ptr(0)->index_bytes});
            require_true(bytes_eq(p.page_ptr(0)->main_bytes, ref0_m2) &&
                             bytes_eq(p.page_ptr(0)->index_bytes, ref0_i2) &&
                             bytes_eq(p.page_ptr(0)->main_bytes, ref1_m2) &&
                             bytes_eq(p.page_ptr(0)->index_bytes, ref1_i2),
                         "deferred replacement grow byte parity mismatch");
        }

        // Tight un-evaled loop -> unsubmitted_old guard eagerly materializes replacement prefix.
        {
            ScopedEnvOpt e1("VESPERFORGE_DSV41_FUSED_POOL_GROW", nullptr);
            ScopedEnvOpt e2("VESPERFORGE_DSV41_POOL_FINAL_JUMP", nullptr);
            PagedGlobalPool p(1, 4096, 288, 68, 32768);
            p.append_gpu(m0, i0);  // unsubmitted lazy slab
            p.append_gpu(m1, i1);  // unsubmitted_old == true -> decoupled prefix mx::eval
            const auto& mb = p.page_ptr(0)->main_bytes;
            const auto& ib = p.page_ptr(0)->index_bytes;
            require_true(mb.status() == mx::array::Status::unscheduled && mb.has_primitive() &&
                             std::string_view(mb.primitive().name()) == "SliceUpdate" &&
                             !mb.inputs().empty() && mb.inputs()[0].is_available() &&
                             ib.status() == mx::array::Status::unscheduled && ib.has_primitive() &&
                             std::string_view(ib.primitive().name()) == "SliceUpdate" &&
                             !ib.inputs().empty() && ib.inputs()[0].is_available(),
                         "unsubmitted_old guard must materialize replacement prefix before slice_update");
            p.append_gpu(m2, i2);
            mx::eval({p.page_ptr(0)->main_bytes, p.page_ptr(0)->index_bytes});
            require_true(bytes_eq(p.page_ptr(0)->main_bytes, ref0_m3) &&
                             bytes_eq(p.page_ptr(0)->index_bytes, ref0_i3),
                         "unsubmitted_old tight loop byte parity mismatch");
        }

        // Decoupled multi-lane cohort grow invariants, mode=0 threshold parity, and prefix parity.
        {
            auto a_m = make_u8(4 * 4096, 288, 51u);
            auto b_m = make_u8(4 * 4096, 288, 52u);
            auto a_i = make_u8(4 * 4096, 68, 53u);
            auto b_i = make_u8(4 * 4096, 68, 54u);
            mx::eval({a_m, b_m, a_i, b_i});

            Array packed_main = mx::bitwise_xor(a_m, b_m);
            Array packed_idx = mx::bitwise_xor(a_i, b_i);
            Array lane0_main = mx::slice(packed_main, {0, 0}, {4096, 288});
            Array lane0_idx = mx::slice(packed_idx, {0, 0}, {4096, 68});
            Array full_slice = mx::slice(packed_main, {0, 0}, {4 * 4096, 288});

            require_true(vf::dsv41::dsv41_is_multi_lane_pool_src(lane0_main),
                         "multi-lane sub-slice must be detected");
            require_true(!vf::dsv41::dsv41_is_multi_lane_pool_src(full_slice) &&
                             !vf::dsv41::dsv41_is_multi_lane_pool_src(packed_main) &&
                             !vf::dsv41::dsv41_is_multi_lane_pool_src(a_m),
                         "full slice and direct tensors must not be detected as multi-lane");

            auto init_m = make_u8(32768, 288, 55u);
            auto init_i = make_u8(32768, 68, 56u);
            mx::eval({init_m, init_i});

            auto run_multi_lane = [&](const char* grow_val, bool check_invariants) {
                ScopedEnvOpt e1("VESPERFORGE_DSV41_FUSED_POOL_GROW", grow_val);
                ScopedEnvOpt e2("VESPERFORGE_DSV41_POOL_FINAL_JUMP", nullptr);
                Array pm = mx::bitwise_xor(a_m, b_m);
                Array pi = mx::bitwise_xor(a_i, b_i);
                Array lm = mx::slice(pm, {0, 0}, {4096, 288});
                Array li = mx::slice(pi, {0, 0}, {4096, 68});

                PagedGlobalPool p(1, 4096, 288, 68, 131072);
                p.append_gpu(init_m, init_i);
                mx::eval({p.page_ptr(0)->main_bytes, p.page_ptr(0)->index_bytes});
                mx::synchronize();
                std::weak_ptr<mx::array::Data> old_main_weak(
                    p.page_ptr(0)->main_bytes.data_shared_ptr());
                std::weak_ptr<mx::array::Data> old_idx_weak(
                    p.page_ptr(0)->index_bytes.data_shared_ptr());

                p.append_gpu(lm, li);  // 32768 -> 65536
                if (check_invariants && vf::dsv41::dsv41_pool_working_set_bytes() >= kMediumWs) {
                    require_true(pm.status() == mx::array::Status::unscheduled &&
                                     pi.status() == mx::array::Status::unscheduled,
                                 "decoupled prefix grow must not flush current-layer producers");
                    require_true(old_main_weak.expired() && old_idx_weak.expired(),
                                 "decoupled prefix grow must release old slab before return");
                    const auto& mb = p.page_ptr(0)->main_bytes;
                    const auto& ib = p.page_ptr(0)->index_bytes;
                    require_true(mb.status() == mx::array::Status::unscheduled &&
                                     mb.has_primitive() &&
                                     std::string_view(mb.primitive().name()) == "SliceUpdate" &&
                                     !mb.inputs().empty() &&
                                     ib.status() == mx::array::Status::unscheduled &&
                                     ib.has_primitive() &&
                                     std::string_view(ib.primitive().name()) == "SliceUpdate" &&
                                     !ib.inputs().empty(),
                                 "decoupled multi-lane append must keep lazy SliceUpdate");
                    const auto& grown_m = mb.inputs()[0];
                    const auto& grown_i = ib.inputs()[0];
                    require_true(grown_m.is_available() &&
                                     grown_m.data_shared_ptr().use_count() == 1 &&
                                     grown_i.is_available() &&
                                     grown_i.data_shared_ptr().use_count() == 1,
                                 "grown prefix slab must be exclusively donatable to SliceUpdate");
                }
                mx::eval({p.page_ptr(0)->main_bytes, p.page_ptr(0)->index_bytes});
                return std::pair<Array, Array>{
                    p.page_ptr(0)->main_bytes, p.page_ptr(0)->index_bytes};
            };

            const auto [auto_m, auto_i] = run_multi_lane(nullptr, true);
            const auto [stock_m, stock_i] = run_multi_lane("0", false);
            const auto [force_m, force_i] = run_multi_lane("1", false);
            require_true(bytes_eq(auto_m, stock_m) && bytes_eq(auto_i, stock_i) &&
                             bytes_eq(auto_m, force_m) && bytes_eq(auto_i, force_i),
                         "multi-lane decoupled grow byte parity mismatch across modes");

            // mode=0 on >= 36 GiB single-lane must keep submitted 4096 -> 8192 grow lazy.
            {
                ScopedEnvOpt e1("VESPERFORGE_DSV41_FUSED_POOL_GROW", "0");
                ScopedEnvOpt e2("VESPERFORGE_DSV41_POOL_FINAL_JUMP", nullptr);
                PagedGlobalPool p(1, 4096, 288, 68, 32768);
                p.append_gpu(m0, i0);
                vf::async_eval({p.page_ptr(0)->main_bytes, p.page_ptr(0)->index_bytes});
                p.append_gpu(m1, i1);
                if (vf::dsv41::dsv41_pool_working_set_bytes() >= kMediumWs) {
                    require_true(p.page_ptr(0)->main_bytes.status() ==
                                         mx::array::Status::unscheduled &&
                                     p.page_ptr(0)->index_bytes.status() ==
                                         mx::array::Status::unscheduled,
                                 "mode=0 single-lane below threshold must stay lazy");
                }
                mx::eval({p.page_ptr(0)->main_bytes, p.page_ptr(0)->index_bytes});
                require_true(bytes_eq(p.page_ptr(0)->main_bytes, ref0_m2) &&
                                 bytes_eq(p.page_ptr(0)->index_bytes, ref0_i2),
                             "mode=0 deferred single-lane grow byte parity mismatch");
            }

            // pool_bytes_grow_prefix parity including a non-4B-aligned column slice input.
            {
                auto parent = make_u8(20, 71, 57u);
                mx::eval(parent);
                Array unaligned_old = mx::slice(parent, {1, 1}, {17, 69});  // [16, 68], +1B offset
                Array pf(0), ps(0);
                {
                    ScopedEnvOpt e1("VESPERFORGE_DSV41_FUSED_POOL_GROW", nullptr);
                    pf = vf::dsv41::pool_bytes_grow_prefix(unaligned_old, 13, 32);
                    mx::eval(pf);
                }
                {
                    ScopedEnvOpt e1("VESPERFORGE_DSV41_FUSED_POOL_GROW", "0");
                    ps = vf::dsv41::pool_bytes_grow_prefix(unaligned_old, 13, 32);
                    mx::eval(ps);
                }
                require_true(bytes_eq(pf, ps),
                             "pool_bytes_grow_prefix unaligned slice parity mismatch");
            }
        }
    }

    // 4. End-to-end mini_4 W=4 forward_prefill_cohort (DS_CONE + replay_cone_decoder) +
    //    forward_decode_batch across step_cap final-step jump at strict 0-ULP.
    {
        Config cfg = Config::mini_4();
        cfg.max_position_embeddings = 1800;  // page_rows=32, step_cap=512
        Model model = build_mini_model(cfg, 6571u);
        const SnapshotIdentity identity{6571u, config_digest(cfg), vf::precision::exact,
                                        kSnapshotVersion};

        constexpr int width = 4;
        constexpr int total_tokens = 1100;
        constexpr int chunk = 256;

        std::vector<std::vector<int32_t>> prompts(width);
        for (int lane = 0; lane < width; ++lane) {
            prompts[lane].resize(total_tokens);
            for (int t = 0; t < total_tokens; ++t) {
                prompts[lane][t] = static_cast<int32_t>((t * 17 + lane * 31 + 3) % cfg.vocab_size);
            }
        }

        using BlocksT = decltype(export_blocks(std::declval<const Session&>(), identity));
        using AnchorT = decltype(export_anchor(std::declval<const Session&>(), identity));
        struct RunOut {
            std::vector<Array> prefill_logits;
            std::vector<Array> decode_logits;
            std::vector<BlocksT> blocks;
            std::vector<AnchorT> anchors;
            int owner_ratio1_cap = 0;
        };

        auto run_e2e = [&](const char* grow_val, const char* jump_val) -> RunOut {
            ScopedEnvOpt e1("VESPERFORGE_DSV41_FUSED_POOL_GROW", grow_val);
            ScopedEnvOpt e2("VESPERFORGE_DSV41_POOL_FINAL_JUMP", jump_val);
            std::vector<Session> sessions;
            sessions.reserve(width);
            std::vector<Session*> ptrs;
            for (int lane = 0; lane < width; ++lane) {
                ptrs.push_back(&sessions.emplace_back(cfg));
            }
            std::vector<Array> prefill_logits;
            for (int start = 0; start < total_tokens; start += chunk) {
                const int end = std::min(total_tokens, start + chunk);
                const bool is_last = (end == total_tokens);
                std::vector<PrefillSegment> segs(width);
                for (int lane = 0; lane < width; ++lane) {
                    segs[lane].tokens.assign(prompts[lane].begin() + start,
                                             prompts[lane].begin() + end);
                    segs[lane].flush_cone = is_last;
                    segs[lane].emit_logits = is_last;
                }
                forward_prefill_cohort(model, ptrs, segs, nullptr, vf::precision::exact, true,
                                       prefill_logits);
            }
            std::vector<Array> decode_logits;
            for (int step = 0; step < 4; ++step) {
                std::vector<int32_t> tokens(width);
                for (int lane = 0; lane < width; ++lane) {
                    tokens[lane] = static_cast<int32_t>((step * 13 + lane * 23 + 5) % cfg.vocab_size);
                }
                Array step_logits(0.0f);
                forward_decode_batch(model, ptrs, tokens, nullptr, nullptr, vf::precision::exact,
                                     step_logits);
                decode_logits.push_back(step_logits);
            }
            RunOut out;
            out.prefill_logits = std::move(prefill_logits);
            out.decode_logits = std::move(decode_logits);
            out.blocks.reserve(width);
            out.anchors.reserve(width);
            for (int lane = 0; lane < width; ++lane) {
                out.blocks.push_back(export_blocks(sessions[lane], identity));
                out.anchors.push_back(export_anchor(sessions[lane], identity));
            }
            for (const auto& pool : sessions[0].global_pools) {
                if (pool.ratio() == 1) {
                    out.owner_ratio1_cap = pool.capacity_rows();
                }
            }
            return out;
        };

        const auto cand = run_e2e(nullptr, nullptr);
        const auto stock = run_e2e("0", "0");
        const auto eager = run_e2e("1", "0");

        require_true(cand.owner_ratio1_cap == 1800,
                     "candidate mini_4 ratio-1 owner must jump to max_rows=1800");
        require_true(stock.owner_ratio1_cap == 1536 && eager.owner_ratio1_cap == 1536,
                     "linear fallback mini_4 ratio-1 owner must stay at 1536");

        for (int lane = 0; lane < width; ++lane) {
            require_true(compare_exact_f32(cand.prefill_logits[lane], stock.prefill_logits[lane],
                                           "pool jump e2e prefill vs stock")
                             .equal,
                         "pool jump e2e prefill mismatch vs stock");
            require_true(compare_exact_f32(cand.prefill_logits[lane], eager.prefill_logits[lane],
                                           "pool jump e2e prefill vs eager")
                             .equal,
                         "pool jump e2e prefill mismatch vs eager");
            require_true(cand.blocks[lane] == stock.blocks[lane] &&
                             cand.anchors[lane] == stock.anchors[lane] &&
                             cand.blocks[lane] == eager.blocks[lane] &&
                             cand.anchors[lane] == eager.anchors[lane],
                         "pool jump e2e state/SWA export mismatch");
        }
        for (size_t step = 0; step < cand.decode_logits.size(); ++step) {
            require_true(compare_exact_f32(cand.decode_logits[step], stock.decode_logits[step],
                                           "pool jump e2e decode vs stock")
                             .equal,
                         "pool jump e2e decode mismatch vs stock");
            require_true(compare_exact_f32(cand.decode_logits[step], eager.decode_logits[step],
                                           "pool jump e2e decode vs eager")
                             .equal,
                         "pool jump e2e decode mismatch vs eager");
        }
    }

    std::puts("PagedGlobalPool working-set gating and final-step jump: all gates passed");
}

void bench_dsv41_pool_grow() {
    struct ScopedEnvOpt {
        const char* key;
        std::optional<std::string> prev;
        ScopedEnvOpt(const char* k, const char* v) : key(k) {
            if (const char* cur = std::getenv(k)) prev = std::string(cur);
            if (v) setenv(key, v, 1);
            else unsetenv(key);
        }
        ~ScopedEnvOpt() {
            if (prev) setenv(key, prev->c_str(), 1);
            else unsetenv(key);
        }
    };

    struct CellSpec {
        const char* id;
        int width;
        int context_limit;
        int chunk_rows;
    };
    const std::array<CellSpec, 4> cells{{
        {"G1_W1_200K_c4096", 1, 200704, 4096},
        {"G2_W4_200K_c1024", 4, 200704, 1024},
        {"G3_W1_1M_c4096", 1, 1048576, 4096},
        {"G4_W4_1M_c4096", 4, 1048576, 4096},
    }};

    const char* cell_filter = std::getenv("VESPERFORGE_BENCH_DSV41_POOL_CELL");
    int abba_blocks = 8;
    if (const char* raw = std::getenv("VESPERFORGE_BENCH_DSV41_POOL_BLOCKS")) {
        const int parsed = std::atoi(raw);
        if (parsed > 0) abba_blocks = parsed;
    }

    // 4 CSA2 owner layers in production_40: L2, L8, L14 (ratio=2), L20 (ratio=1).
    constexpr std::array<int, 4> kOwnerRatios{2, 2, 2, 1};
    constexpr int kPageRows = 4096;
    constexpr int kMainStride = 288;
    constexpr int kIndexStride = 68;
    constexpr int kRowBytes = kMainStride + kIndexStride;

    // Lightweight GPU layer compute tensors to keep the Metal command pipeline realistically busy
    // between owner pool appends, matching run_trunk per-layer vf::async_eval(step_roots).
    Array w_layer = synth_array({512, 512}, mx::bfloat16, 7001u, 0.05f);
    Array x_layer = synth_array({512, 512}, mx::bfloat16, 7002u, 0.05f);
    mx::eval({w_layer, x_layer});
    mx::synchronize();

    auto make_chunk_u8 = [](int rows, int cols, uint32_t seed) {
        std::vector<uint8_t> buf(static_cast<size_t>(rows) * static_cast<size_t>(cols));
        for (size_t i = 0; i < buf.size(); ++i) {
            buf[i] = static_cast<uint8_t>((i * 73u + seed * 29u + (i >> 6)) & 0xffu);
        }
        Array arr(buf.data(), {rows, cols}, mx::uint8);
        mx::eval(arr);
        return arr;
    };

    struct RunStats {
        double ms = 0.0;
        int sync_evals = 0;
        int resizes = 0;
        uint64_t copied_rw_bytes = 0;
        size_t peak_bytes = 0;
    };

    auto run_once = [&](const CellSpec& cell,
                        bool candidate,
                        const std::array<Array, 4>& main_src,
                        const std::array<Array, 4>& index_src,
                        bool keep_pools,
                        std::vector<std::array<PagedGlobalPool, 4>>* out_pools) -> RunStats {
        ScopedEnvOpt e1("VESPERFORGE_DSV41_FUSED_POOL_GROW", candidate ? nullptr : "1");
        ScopedEnvOpt e2("VESPERFORGE_DSV41_POOL_FINAL_JUMP", candidate ? nullptr : "0");

        std::vector<std::array<PagedGlobalPool, 4>> pools(static_cast<size_t>(cell.width));
        for (int w = 0; w < cell.width; ++w) {
            for (int o = 0; o < 4; ++o) {
                const int ratio = kOwnerRatios[o];
                const int max_rows = (cell.context_limit + ratio - 1) / ratio;
                pools[w][o] = PagedGlobalPool(ratio, kPageRows, kMainStride, kIndexStride, max_rows);
            }
        }

        const int num_chunks = cell.context_limit / cell.chunk_rows;
        const bool multi_lane = cell.width > 1;
        std::array<Array, 4> packed_main_base{Array(0), Array(0), Array(0), Array(0)};
        std::array<Array, 4> packed_index_base{Array(0), Array(0), Array(0), Array(0)};
        std::array<Array, 4> packed_main_zero{Array(0), Array(0), Array(0), Array(0)};
        std::array<Array, 4> packed_index_zero{Array(0), Array(0), Array(0), Array(0)};
        if (multi_lane) {
            for (int o = 0; o < 4; ++o) {
                std::vector<Array> m_rep(static_cast<size_t>(cell.width), main_src[o]);
                std::vector<Array> i_rep(static_cast<size_t>(cell.width), index_src[o]);
                packed_main_base[o] = mx::concatenate(m_rep, 0);
                packed_index_base[o] = mx::concatenate(i_rep, 0);
                packed_main_zero[o] = mx::zeros(packed_main_base[o].shape(), mx::uint8);
                packed_index_zero[o] = mx::zeros(packed_index_base[o].shape(), mx::uint8);
                mx::eval({packed_main_base[o], packed_index_base[o],
                          packed_main_zero[o], packed_index_zero[o]});
            }
        }
        RunStats st;
        mx::synchronize();
        const auto t0 = std::chrono::steady_clock::now();

        Array h = x_layer;
        for (int c = 0; c < num_chunks; ++c) {
            for (int o = 0; o < 4; ++o) {
                // Simulate preceding trunk layer compute before owner projection append.
                h = mx::matmul(h, w_layer);
                Array cohort_main =
                    multi_lane ? mx::bitwise_xor(packed_main_base[o], packed_main_zero[o])
                               : main_src[o];
                Array cohort_index =
                    multi_lane ? mx::bitwise_xor(packed_index_base[o], packed_index_zero[o])
                               : index_src[o];
                const int lane_rows = main_src[o].shape(0);
                std::vector<Array> step_roots;
                step_roots.reserve(static_cast<size_t>(cell.width) * 2u + 1u);
                step_roots.push_back(h);
                for (int w = 0; w < cell.width; ++w) {
                    auto& pool = pools[w][o];
                    const int old_cap = pool.capacity_rows();
                    const int old_len = pool.length();
                    const int add = lane_rows;
                    const bool will_grow = (old_len + add > old_cap);
                    const bool has_old = (old_cap > 0 && old_len > 0);
                    int next_cap = old_cap;
                    if (will_grow) {
                        next_cap = pool.next_capacity(old_len + add);
                    }
                    if (multi_lane) {
                        const int row0 = w * lane_rows;
                        pool.append_gpu(
                            mx::slice(cohort_main, {row0, 0}, {row0 + lane_rows, kMainStride}),
                            mx::slice(cohort_index, {row0, 0}, {row0 + lane_rows, kIndexStride}));
                    } else {
                        pool.append_gpu(main_src[o], index_src[o]);
                    }
                    if (will_grow && has_old) {
                        st.resizes += 1;
                        st.copied_rw_bytes +=
                            2ull * static_cast<uint64_t>(old_len) * static_cast<uint64_t>(kRowBytes);
                        if (vf::dsv41::dsv41_pool_should_eager_eval(next_cap, false, multi_lane)) {
                            st.sync_evals += 1;
                        }
                    }
                    if (const auto* slab = pool.page_ptr(0)) {
                        step_roots.push_back(slab->main_bytes);
                        step_roots.push_back(slab->index_bytes);
                    }
                }
                if (o < 3) {
                    vf::async_eval(std::move(step_roots));
                } else {
                    mx::eval(std::move(step_roots));
                }
            }
            // Keep activation bounded across chunks.
            h = x_layer;
        }
        mx::synchronize();
        const auto t1 = std::chrono::steady_clock::now();
        st.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        st.peak_bytes = mx::get_peak_memory();
        if (keep_pools && out_pools) {
            *out_pools = std::move(pools);
        }
        return st;
    };

    auto median_of = [](std::vector<double> vals) {
        std::sort(vals.begin(), vals.end());
        const size_t n = vals.size();
        return (n % 2 == 1) ? vals[n / 2] : 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
    };

    std::printf(
        "cell,width,context_limit,chunk_rows,blocks,base_ms,cand_ms,speedup_x,delta_pct,"
        "base_sync_evals,cand_sync_evals,base_resizes,cand_resizes,base_copied_mb,cand_copied_mb,"
        "saved_copied_mb,cold_base_peak_mib,cold_cand_peak_mib,warm320_base_peak_mib,"
        "warm320_cand_peak_mib,max_ulp\n");
    std::fflush(stdout);

    for (const auto& cell : cells) {
        if (cell_filter && cell_filter[0] != '\0' && std::string_view(cell_filter) != cell.id) {
            continue;
        }

        std::array<Array, 4> main_src{Array(0), Array(0), Array(0), Array(0)};
        std::array<Array, 4> index_src{Array(0), Array(0), Array(0), Array(0)};
        for (int o = 0; o < 4; ++o) {
            const int rows = cell.chunk_rows / kOwnerRatios[o];
            main_src[o] = make_chunk_u8(rows, kMainStride, static_cast<uint32_t>(8100 + o * 10));
            index_src[o] = make_chunk_u8(rows, kIndexStride, static_cast<uint32_t>(8200 + o * 10));
        }

        // 0-ULP byte-exact check on full cell + cold peak memory.
        mx::synchronize();
        mx::clear_cache();
        mx::reset_peak_memory();
        std::vector<std::array<PagedGlobalPool, 4>> base_pools;
        const RunStats base_cold = run_once(cell, false, main_src, index_src, true, &base_pools);

        // Hash/fingerprint final bytes so we do not hold two 3.5 GiB pools simultaneously on 1M W=4.
        auto fingerprint_pools = [](const std::vector<std::array<PagedGlobalPool, 4>>& ps) {
            std::vector<uint64_t> hashes;
            for (const auto& lane : ps) {
                for (const auto& p : lane) {
                    auto mv = mx::contiguous(p.main_view(p.length()));
                    auto iv = mx::contiguous(p.index_view(p.length()));
                    mx::eval({mv, iv});
                    mx::synchronize();
                    auto fnv = [](const uint8_t* ptr, size_t n) {
                        uint64_t h = 14695981039346656037ull;
                        for (size_t i = 0; i < n; ++i) {
                            h ^= static_cast<uint64_t>(ptr[i]);
                            h *= 1099511628211ull;
                        }
                        return h;
                    };
                    hashes.push_back(static_cast<uint64_t>(p.length()));
                    hashes.push_back(fnv(mv.data<uint8_t>(), mv.nbytes()));
                    hashes.push_back(fnv(iv.data<uint8_t>(), iv.nbytes()));
                }
            }
            return hashes;
        };
        const auto base_fp = fingerprint_pools(base_pools);
        base_pools.clear();

        mx::synchronize();
        mx::clear_cache();
        mx::reset_peak_memory();
        std::vector<std::array<PagedGlobalPool, 4>> cand_pools;
        const RunStats cand_cold = run_once(cell, true, main_src, index_src, true, &cand_pools);
        const auto cand_fp = fingerprint_pools(cand_pools);
        cand_pools.clear();

        int max_ulp = (base_fp == cand_fp) ? 0 : 1;
        require_true(max_ulp == 0, std::string("pool grow bench 0-ULP mismatch on ") + cell.id);

        // Steady-state 320 MiB pre-warmed BufferCache peak memory check.
        auto measure_warm320_peak = [&](bool candidate) {
            mx::synchronize();
            mx::clear_cache();
            {
                Array warm = mx::zeros({320 * 1024 * 1024}, mx::uint8);
                mx::eval(warm);
                mx::synchronize();
            }
            mx::reset_peak_memory();
            const RunStats st = run_once(cell, candidate, main_src, index_src, false, nullptr);
            mx::synchronize();
            mx::clear_cache();
            return st.peak_bytes;
        };
        const size_t warm_base_peak = measure_warm320_peak(false);
        const size_t warm_cand_peak = measure_warm320_peak(true);

        // Timed ABBA blocks.
        std::vector<double> base_times;
        std::vector<double> cand_times;
        base_times.reserve(static_cast<size_t>(abba_blocks) * 2u);
        cand_times.reserve(static_cast<size_t>(abba_blocks) * 2u);
        for (int b = 0; b < abba_blocks; ++b) {
            for (bool cand : {false, true, true, false}) {
                mx::synchronize();
                mx::clear_cache();
                const RunStats st = run_once(cell, cand, main_src, index_src, false, nullptr);
                if (cand) cand_times.push_back(st.ms);
                else base_times.push_back(st.ms);
            }
        }

        const double base_med = median_of(base_times);
        const double cand_med = median_of(cand_times);
        const double speedup = base_med / cand_med;
        const double delta_pct = (base_med - cand_med) / base_med * 100.0;
        const double base_copied_mb = static_cast<double>(base_cold.copied_rw_bytes) / 1e6;
        const double cand_copied_mb = static_cast<double>(cand_cold.copied_rw_bytes) / 1e6;
        const double saved_mb = base_copied_mb - cand_copied_mb;
        constexpr double kMiB = 1024.0 * 1024.0;

        std::printf(
            "%s,%d,%d,%d,%d,%.3f,%.3f,%.4f,%.2f,%d,%d,%d,%d,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%d\n",
            cell.id, cell.width, cell.context_limit, cell.chunk_rows, abba_blocks,
            base_med, cand_med, speedup, delta_pct,
            base_cold.sync_evals, cand_cold.sync_evals,
            base_cold.resizes, cand_cold.resizes,
            base_copied_mb, cand_copied_mb, saved_mb,
            static_cast<double>(base_cold.peak_bytes) / kMiB,
            static_cast<double>(cand_cold.peak_bytes) / kMiB,
            static_cast<double>(warm_base_peak) / kMiB,
            static_cast<double>(warm_cand_peak) / kMiB,
            max_ulp);
        std::fflush(stdout);
    }
}

int main(int argc, char** argv) {
    try {
        mx::set_default_device(mx::Device::gpu);
        if (argc == 2 && (std::string_view(argv[1]) == "--cone-replay" ||
                          std::string_view(argv[1]) == "--bench-cone-replay")) {
            test_sliced_cone_replay(std::string_view(argv[1]) == "--bench-cone-replay");
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--woa-input") {
            test_woa_input_zero_ulp();
            test_woa_input_lanes_zero_ulp();
            test_grouped_woa_prefill();
            test_woa8_model_lifecycle();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--bench-decode-fusions") {
            bench_decode_fusions();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--bench-hc-pre-norm") {
            bench_hc_pre_norm();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--bench-mqa8") {
            test_single_row_mqa8(true);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--sharded-indexer") {
            test_sharded_indexer_topk();
            test_sharded_indexer_prefill();
            test_indexer_tile_eval_pipelining();
            test_sharded_indexer_cone_replay();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--shared-indexer") {
            test_shared_indexer_scores();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--router") {
            test_moe_route_zero_ulp();
            test_bos_sink_guard_fingerprint_and_routing();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--copy-verify") {
            test_copy_history_unanchored();
            test_copy_history_chain_and_splice();
            test_copy_batch_budget_bounds();
            test_priority_batch_draft_allocator();
            test_dspark_copy_priority();
            test_speculative_verify_zero_ulp();
            test_sampled_copy_residual_distribution();
            test_sampled_verify_bf16_readout_parity();
            test_packed_verify_bf16_readout();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--prefill-pause") {
            test_prefill_pause_zero_ulp();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--batched-topk") {
            test_single_row_indexer_topk_batching_zero_ulp();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--kv-append-cohort") {
            test_single_row_cohort_kv_append_zero_ulp();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--bench-kv-append-cohort") {
            bench_kv_append_cohort();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--verify-nax-projections") {
            test_verify_nax_readout_engram_indexer();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--moe-gate-prewarm") {
            test_moe_gate_prewarm();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--decode-prewarm") {
            test_decode_kernel_prewarm();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--bos-sink-guard") {
            test_bos_sink_guard_fingerprint_and_routing();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--indexer-pipe") {
            test_indexer_tile_eval_pipelining();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--trellis-e2e") {
            test_snapshot_rejects_v1_payloads();
            test_dspark_batch_k_policy();
            test_trellis_full_model_end_to_end_zero_ulp();
            test_trellis_folded_t6_shared_model_zero_ulp();
            return 0;
        }
        if (const char* bench_pool = std::getenv("VESPERFORGE_BENCH_DSV41_POOL_GROW");
            (bench_pool && std::string_view(bench_pool) == "1") ||
            (argc == 2 && std::string_view(argv[1]) == "--bench-pool-grow")) {
            bench_dsv41_pool_grow();
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--pool-grow") {
            test_paged_global_pool_fused_grow();
            test_paged_global_pool_growth_policy();
            return 0;
        }
        const auto t0 = std::chrono::steady_clock::now();
        test_paged_global_pool_fused_grow();
        test_paged_global_pool_growth_policy();
        test_hc_post_vector_zero_ulp();
        test_hc_pre_norm_zero_ulp();
        test_hc_mixes_zero_ulp();
        test_rms_norm_zero_ulp();
        test_swiglu_clamped_zero_ulp();
        test_layer_rope_constants_zero_ulp();
        test_woa_input_zero_ulp();
        test_woa_input_lanes_zero_ulp();
        test_sharded_indexer_topk();
        test_sharded_indexer_prefill();
        test_indexer_tile_eval_pipelining();
        test_sharded_indexer_cone_replay();
        test_shared_indexer_scores();
        test_sliced_cone_replay();
        test_compact_candidate_cone();
        test_prefill_compact_candidate_cone();
        test_wide_indexer_scores();
        test_q8_compressor_projections();
        test_verify_readout();
        test_moe_route_zero_ulp();
        test_bos_sink_guard_fingerprint_and_routing();
        test_profile_expert_counts();
        test_single_row_mqa8(false);
        test_mqa8_decode_batch();
        test_split_attn_decode_batch();
        test_sparse_split_ragged_tails();
        test_woa8_model_lifecycle();
        test_copy_history_unanchored();
        test_copy_history_chain_and_splice();
        test_copy_batch_budget_bounds();
        test_priority_batch_draft_allocator();
        test_dspark_copy_priority();
        test_decode_engram_prefetch_order_and_zero_ulp();
        test_prefill_cone_width_transition_and_engram_async_eval();
        test_prefill_pause_zero_ulp();
        test_speculative_verify_zero_ulp();
        test_single_stream_dspark_verify_zero_ulp();
        test_independent_wide_prefill_groups_resume_at_zero_ulp();
        test_short_prefill_keeps_four_deferred_lanes_at_zero_ulp();
        test_wide_decode_and_verify_zero_ulp();
        test_single_row_cohort_rollback_zero_ulp();
        test_single_row_cohort_kv_append_zero_ulp();
        test_single_row_indexer_topk_batching_zero_ulp();
        test_sampled_copy_residual_distribution();
        test_sampled_verify_bf16_readout_parity();
        test_packed_verify_bf16_readout();
        test_gate_a_official_oracle();
        test_gate_b_mini_ced_parity();
        test_gate_c_transactions_and_cow();
        test_gate_d_40layer_selector_topology();
        test_gate_e_dspark_contract_oracle();
        test_gate_f_production_gpu_and_quant();
        test_sparse_nax_prefill();
        test_grouped_woa_prefill();
        test_sparse_split_nax_decode();
        test_sparse_decode_nax_candidate();
        test_verify_nax_affine_woa_row_boundary();
        test_verify_nax_readout_engram_indexer();
        test_verify_nax_narrow_projection_and_rollback();
        test_verify_nax_wide_decode_and_rollback();
        test_prefill_chunk_rows_scaling_and_ragged_cohort();
        test_decode_kernel_prewarm();
        test_snapshot_rejects_v1_payloads();
        test_dspark_batch_k_policy();
        test_trellis_full_model_end_to_end_zero_ulp();
        test_trellis_folded_t6_shared_model_zero_ulp();
        test_trellis_trunk_sibling_stacking_zero_ulp();

        // Fused SWA KV RoPE + FP8-UE8M0 packing 0-ULP, negative-zero, and guard checks.
        if (mx::default_device() == mx::Device::gpu) {
            struct ScopedEnv {
                const char* key;
                std::optional<std::string> prev;
                ScopedEnv(const char* k, const char* val) : key(k) {
                    if (const char* p = std::getenv(k)) prev = p;
                    setenv(k, val, 1);
                }
                ~ScopedEnv() {
                    if (prev) setenv(key, prev->c_str(), 1);
                    else unsetenv(key);
                }
            };
            auto bit_eq = [](const Array& a, const Array& b) {
                auto ac = mx::contiguous(a);
                auto bc = mx::contiguous(b);
                mx::eval(ac, bc);
                mx::synchronize();
                return ac.dtype() == bc.dtype() && ac.shape() == bc.shape() &&
                       ac.nbytes() == bc.nbytes() &&
                       std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
            };
            constexpr int dim = 512;
            constexpr int rope_dim = 64;
            std::vector<float> freqs(rope_dim / 2);
            for (int i = 0; i < rope_dim / 2; ++i) {
                freqs[static_cast<size_t>(i)] = std::pow(10000.0f, -2.0f * static_cast<float>(i) / rope_dim);
            }
            Array inv_freqs(freqs.data(), {rope_dim / 2}, mx::float32);
            mx::eval(inv_freqs);
            for (const auto& [rows, start_pos, stride_pos] :
                 std::vector<std::tuple<int, int, int>>{{1, 0, 1}, {17, 77, 3}, {32, 1024, 1}, {256, 1024, 1}}) {
                std::vector<float> buf(static_cast<size_t>(rows * dim));
                for (size_t i = 0; i < buf.size(); ++i) {
                    const int idx = static_cast<int>(i % 251u) - 125;
                    buf[i] = static_cast<float>(idx) * 0.03125f;
                }
                Array x = mx::astype(Array(buf.data(), {rows, dim}, mx::float32), mx::bfloat16);
                mx::eval(x);
                Array fused(0), stock(0);
                {
                    ScopedEnv on("VESPERFORGE_DSV41_SWA_ROPE_PACK_FP8", "1");
                    vf::dsv41::swa_rope_pack_fp8_hits.store(0, std::memory_order_relaxed);
                    fused = vf::dsv41::swa_rope_pack_fp8_gpu(x, inv_freqs, start_pos, stride_pos, rope_dim, 32);
                    if (vf::dsv41::swa_rope_pack_fp8_hits.load(std::memory_order_relaxed) != 1) {
                        throw std::runtime_error("swa_rope_pack_fp8 positive hit count mismatch");
                    }
                }
                {
                    ScopedEnv off("VESPERFORGE_DSV41_SWA_ROPE_PACK_FP8", "0");
                    vf::dsv41::swa_rope_pack_fp8_hits.store(0, std::memory_order_relaxed);
                    stock = vf::dsv41::swa_rope_pack_fp8_gpu(x, inv_freqs, start_pos, stride_pos, rope_dim, 32);
                    if (vf::dsv41::swa_rope_pack_fp8_hits.load(std::memory_order_relaxed) != 0) {
                        throw std::runtime_error("swa_rope_pack_fp8 off switch hit count non-zero");
                    }
                }
                if (!bit_eq(fused, stock)) {
                    throw std::runtime_error("swa_rope_pack_fp8 differs from stock");
                }
            }
            // Negative-zero input.
            {
                std::vector<uint16_t> raw(16 * dim, 0x8000u);
                Array xn0 = mx::view(Array(raw.data(), {16, dim}, mx::uint16), mx::bfloat16);
                mx::eval(xn0);
                Array f0(0), s0(0);
                {
                    ScopedEnv on("VESPERFORGE_DSV41_SWA_ROPE_PACK_FP8", "1");
                    vf::dsv41::swa_rope_pack_fp8_hits.store(0, std::memory_order_relaxed);
                    f0 = vf::dsv41::swa_rope_pack_fp8_gpu(xn0, inv_freqs, 0, 1, rope_dim, 32);
                    if (vf::dsv41::swa_rope_pack_fp8_hits.load(std::memory_order_relaxed) != 1) {
                        throw std::runtime_error("swa_rope_pack_fp8 neg0 hit count mismatch");
                    }
                }
                {
                    ScopedEnv off("VESPERFORGE_DSV41_SWA_ROPE_PACK_FP8", "0");
                    s0 = vf::dsv41::swa_rope_pack_fp8_gpu(xn0, inv_freqs, 0, 1, rope_dim, 32);
                }
                if (!bit_eq(f0, s0)) {
                    throw std::runtime_error("swa_rope_pack_fp8 neg0 differs from stock");
                }
            }
            // Negative cases inside env=1: lazy non-contiguous transpose, strided slice, column slice, gs=16, FP32.
            {
                ScopedEnv on("VESPERFORGE_DSV41_SWA_ROPE_PACK_FP8", "1");
                std::vector<float> sbuf(static_cast<size_t>(32 * dim * 2));
                for (size_t i = 0; i < sbuf.size(); ++i) {
                    const int idx = static_cast<int>(i % 233u) - 116;
                    sbuf[i] = static_cast<float>(idx) * 0.03125f;
                }
                Array base = mx::astype(Array(sbuf.data(), {dim, 16}, mx::float32), mx::bfloat16);
                Array lazy_nc = mx::transpose(base, {1, 0});
                Array x_src = mx::astype(Array(sbuf.data(), {32, dim}, mx::float32), mx::bfloat16);
                Array x_strided = mx::slice(x_src, {0, 0}, {32, dim}, {2, 1});
                Array x_wide = mx::astype(Array(sbuf.data(), {16, dim * 2}, mx::float32), mx::bfloat16);
                Array x_col = mx::slice(x_wide, {0, 0}, {16, dim}, {1, 1});
                Array x_ok = mx::zeros({16, dim}, mx::bfloat16);
                Array x_f32 = mx::zeros({16, dim}, mx::float32);
                mx::eval(base, x_src, x_wide, x_ok, x_f32);
                vf::dsv41::swa_rope_pack_fp8_hits.store(0, std::memory_order_relaxed);
                auto o1 = vf::dsv41::swa_rope_pack_fp8_gpu(lazy_nc, inv_freqs, 0, 1, rope_dim, 32);
                auto o2 = vf::dsv41::swa_rope_pack_fp8_gpu(x_ok, inv_freqs, 0, 1, rope_dim, 16);
                auto o3 = vf::dsv41::swa_rope_pack_fp8_gpu(x_f32, inv_freqs, 0, 1, rope_dim, 32);
                auto o4 = vf::dsv41::swa_rope_pack_fp8_gpu(x_strided, inv_freqs, 5, 2, rope_dim, 32);
                auto o5 = vf::dsv41::swa_rope_pack_fp8_gpu(x_col, inv_freqs, 5, 2, rope_dim, 32);
                mx::eval(o1, o2, o3, o4, o5);
                if (vf::dsv41::swa_rope_pack_fp8_hits.load(std::memory_order_relaxed) != 0) {
                    throw std::runtime_error("swa_rope_pack_fp8 negative cases hit fused path");
                }
                Array r1(0), r4(0), r5(0);
                {
                    ScopedEnv off("VESPERFORGE_DSV41_SWA_ROPE_PACK_FP8", "0");
                    r1 = vf::dsv41::swa_rope_pack_fp8_gpu(lazy_nc, inv_freqs, 0, 1, rope_dim, 32);
                    r4 = vf::dsv41::swa_rope_pack_fp8_gpu(x_strided, inv_freqs, 5, 2, rope_dim, 32);
                    r5 = vf::dsv41::swa_rope_pack_fp8_gpu(x_col, inv_freqs, 5, 2, rope_dim, 32);
                }
                if (!bit_eq(o1, r1) || !bit_eq(o4, r4) || !bit_eq(o5, r5)) {
                    throw std::runtime_error("swa_rope_pack_fp8 negative cases parity mismatch");
                }
            }
            // Pure 64-bit dimension overflow guard checks (no large allocation).
            {
                if (!vf::dsv41::swa_rope_pack_fp8_dims_fit_int32(256, 512, 64, 32)) {
                    throw std::runtime_error("swa_rope_pack_fp8_dims_fit_int32 rejected valid dims");
                }
                if (vf::dsv41::swa_rope_pack_fp8_dims_fit_int32(16777215LL, 512, 64, 32)) {
                    throw std::runtime_error("swa_rope_pack_fp8_dims_fit_int32 accepted [16777215, 512]");
                }
                if (vf::dsv41::swa_rope_pack_fp8_dims_fit_int32(1, 2147483616LL, 64, 32)) {
                    throw std::runtime_error("swa_rope_pack_fp8_dims_fit_int32 accepted [1, 2147483616]");
                }
                bool threw1 = false, threw2 = false;
                try {
                    vf::dsv41::validate_swa_rope_pack_fp8_dims(16777215LL, 512, 64, 32);
                } catch (const std::overflow_error&) {
                    threw1 = true;
                }
                try {
                    vf::dsv41::validate_swa_rope_pack_fp8_dims(1, 2147483616LL, 64, 32);
                } catch (const std::overflow_error&) {
                    threw2 = true;
                }
                if (!threw1 || !threw2) {
                    throw std::runtime_error("validate_swa_rope_pack_fp8_dims failed to throw on overflow");
                }
            }
        }
        // ConeMidpointBuffer single-pass dual-output cold initialization and full-ring fast path.
        {
            struct ScopedEnv {
                const char* key;
                std::optional<std::string> prev;
                ScopedEnv(const char* k, const char* v) : key(k) {
                    if (const char* old = std::getenv(k)) prev = old;
                    if (v) {
                        setenv(k, v, 1);
                    } else {
                        unsetenv(k);
                    }
                }
                ~ScopedEnv() {
                    if (prev) {
                        setenv(key, prev->c_str(), 1);
                    } else {
                        unsetenv(key);
                    }
                }
            };

            auto check_parity = [&](const std::string& label, int cap, int hc, int dim,
                                    int start_pos, const Array& h_in, const Array& pre_in,
                                    const std::vector<uint8_t>* mask, uint8_t default_kind = 0) {
                ConeMidpointBuffer fused(cap, hc, dim);
                ConeMidpointBuffer stock(cap, hc, dim);
                {
                    ScopedEnv on("VESPERFORGE_DSV41_FUSED_MIDPOINT_INIT", "1");
                    fused.push_rows_gpu(start_pos, h_in, pre_in, mask, default_kind);
                    mx::eval(*fused.h_bf16, *fused.pre_mix_f32);
                }
                {
                    ScopedEnv off("VESPERFORGE_DSV41_FUSED_MIDPOINT_INIT", "0");
                    stock.push_rows_gpu(start_pos, h_in, pre_in, mask, default_kind);
                    mx::eval(*stock.h_bf16, *stock.pre_mix_f32);
                }
                mx::synchronize();
                if (!compare_exact_bf16(*fused.h_bf16, *stock.h_bf16, label + ".h").equal ||
                    !compare_exact_f32(*fused.pre_mix_f32, *stock.pre_mix_f32, label + ".pre").equal ||
                    fused.image_mask != stock.image_mask) {
                    throw std::runtime_error("ConeMidpointBuffer fused init parity mismatch: " + label);
                }
                return fused;
            };

            // 1. Special bit-pattern preservation: qNaN(0x7fc7/0x7fe1), +-Inf, -0.0, subnormals.
            {
                constexpr int cap = 20, take = 11, hc = 4, dim = 32;
                const std::array<uint16_t, 10> bf16_specials{
                    0x7fc7u, 0x7fe1u, 0x7f80u, 0xff80u, 0x8000u,
                    0x0000u, 0x0001u, 0x8001u, 0x3f80u, 0xbf80u};
                const std::array<uint32_t, 10> f32_specials{
                    0x7fc70001u, 0x7fe10002u, 0x7f800000u, 0xff800000u, 0x80000000u,
                    0x00000000u, 0x00000001u, 0x80000001u, 0x3f800000u, 0xbf800000u};
                std::vector<uint16_t> h_bits(static_cast<size_t>(take * hc * dim));
                for (size_t i = 0; i < h_bits.size(); ++i) {
                    h_bits[i] = bf16_specials[i % bf16_specials.size()];
                }
                std::vector<uint32_t> p_bits(static_cast<size_t>(take * hc));
                for (size_t i = 0; i < p_bits.size(); ++i) {
                    p_bits[i] = f32_specials[i % f32_specials.size()];
                }
                Array h_in = mx::view(Array(h_bits.data(), {take, hc, dim}, mx::uint16), mx::bfloat16);
                Array p_in = mx::view(Array(p_bits.data(), {take, hc}, mx::uint32), mx::float32);
                mx::eval(h_in, p_in);
                std::vector<uint8_t> mask(take);
                for (int i = 0; i < take; ++i) mask[static_cast<size_t>(i)] = static_cast<uint8_t>(i & 3);
                check_parity("special_bits_nowrap", cap, hc, dim, 3, h_in, p_in, &mask);
                check_parity("special_bits_wrap", cap, hc, dim, 15, h_in, p_in, &mask);
            }

            // 2. qNaN-poisoned recycled Metal pool: verify strict 0x0000 / 0x00000000u zero tail.
            {
                constexpr int cap = 64, take = 19, hc = 4, dim = 64;
                {
                    Array poison_h = mx::view(mx::full({cap, hc, dim}, uint16_t(0x7fc7u), mx::uint16), mx::bfloat16);
                    Array poison_p = mx::view(mx::full({cap, hc}, uint32_t(0x7fc70001u), mx::uint32), mx::float32);
                    mx::eval(poison_h, poison_p);
                    mx::synchronize();
                }
                Array h_in = synth_array({take, hc, dim}, mx::bfloat16, 6041, 0.5f);
                Array p_in = synth_array({take, hc}, mx::float32, 6042, 0.5f);
                mx::eval(h_in, p_in);
                for (int start_pos : {0, 50}) {
                    auto buf = check_parity("nan_poison_tail_" + std::to_string(start_pos),
                                            cap, hc, dim, start_pos, h_in, p_in, nullptr);
                    auto h_c = mx::contiguous(*buf.h_bf16);
                    auto p_c = mx::contiguous(*buf.pre_mix_f32);
                    mx::eval(h_c, p_c);
                    mx::synchronize();
                    const auto* hp = reinterpret_cast<const uint16_t*>(h_c.data<mx::bfloat16_t>());
                    const auto* pp = reinterpret_cast<const uint32_t*>(p_c.data<float>());
                    const int slot0 = start_pos % cap;
                    for (int r = 0; r < cap; ++r) {
                        const int rel = (r >= slot0) ? (r - slot0) : (r + cap - slot0);
                        if (rel >= take) {
                            for (int c = 0; c < hc * dim; ++c) {
                                if (hp[static_cast<size_t>(r) * hc * dim + c] != 0u) {
                                    throw std::runtime_error("ConeMidpointBuffer zero-tail h_bf16 non-zero");
                                }
                            }
                            for (int h = 0; h < hc; ++h) {
                                if (pp[static_cast<size_t>(r) * hc + h] != 0u) {
                                    throw std::runtime_error("ConeMidpointBuffer zero-tail pre_mix_f32 non-zero");
                                }
                            }
                        }
                    }
                }
            }

            // 3. Over-ring (count > cap) with full/partial/null image_mask, aligned and wrapped.
            {
                constexpr int cap = 16, count = 27, hc = 4, dim = 32;
                Array h_in = synth_array({count, hc, dim}, mx::bfloat16, 6043, 0.5f);
                Array p_in = synth_array({count, hc}, mx::float32, 6044, 0.5f);
                mx::eval(h_in, p_in);
                std::vector<uint8_t> full_mask(count);
                for (int i = 0; i < count; ++i) full_mask[static_cast<size_t>(i)] = static_cast<uint8_t>((i * 3 + 1) & 7);
                std::vector<uint8_t> short_mask(20);
                for (int i = 0; i < 20; ++i) short_mask[static_cast<size_t>(i)] = static_cast<uint8_t>((i + 2) & 7);
                // src_base = 11; start_pos = 5 => (5 + 11) % 16 == 0 (full-ring fast path).
                check_parity("overring_full_fast", cap, hc, dim, 5, h_in, p_in, &full_mask, 9);
                check_parity("overring_short_mask", cap, hc, dim, 5, h_in, p_in, &short_mask, 9);
                // start_pos = 9 => (9 + 11) % 16 == 4 (wrapped full-ring kernel path).
                check_parity("overring_wrap", cap, hc, dim, 9, h_in, p_in, &full_mask, 9);
                check_parity("overring_null_mask", cap, hc, dim, 9, h_in, p_in, nullptr, 5);
            }

            // 4. +2B / +4B odd-offset slices and transposed non-contiguous inputs.
            {
                constexpr int cap = 24, take = 13, hc = 4, dim = 32;
                Array h_wide = synth_array({take, hc, dim + 4}, mx::bfloat16, 6045, 0.5f);
                Array p_wide = synth_array({take, hc + 2}, mx::float32, 6046, 0.5f);
                mx::eval(h_wide, p_wide);
                Array h_off2 = mx::slice(h_wide, {0, 0, 1}, {take, hc, 1 + dim});  // +2B
                Array h_off4 = mx::slice(h_wide, {0, 0, 2}, {take, hc, 2 + dim});  // +4B
                Array p_off4 = mx::slice(p_wide, {0, 1}, {take, 1 + hc});
                check_parity("odd_offset_2B", cap, hc, dim, 17, h_off2, p_off4, nullptr);
                check_parity("odd_offset_4B", cap, hc, dim, 4, h_off4, p_off4, nullptr);

                Array h_base = synth_array({hc, dim, take}, mx::bfloat16, 6047, 0.5f);
                Array p_base = synth_array({hc, take}, mx::float32, 6048, 0.5f);
                mx::eval(h_base, p_base);
                Array h_t = mx::transpose(h_base, {2, 0, 1});
                Array p_t = mx::transpose(p_base, {1, 0});
                check_parity("transposed_noncontig", cap, hc, dim, 19, h_t, p_t, nullptr);
            }

            // 5. take=1, hc_mult=4 (<8 elements fallback guard, matching mini_4()).
            {
                constexpr int cap = 16, take = 1, hc = 4, dim = 64;
                Array h_in = synth_array({take, hc, dim}, mx::bfloat16, 6049, 0.5f);
                Array p_in = synth_array({take, hc}, mx::float32, 6050, 0.5f);
                mx::eval(h_in, p_in);
                check_parity("small_take1_hc4_fallback", cap, hc, dim, 0, h_in, p_in, nullptr);
                check_parity("small_take1_hc4_wrap", cap, hc, dim, 15, h_in, p_in, nullptr);
            }

            // 6. Non-multiple-of-8 hidden_size (30) with hc=4 (row_elems=120) and hc=3 (row_elems=90).
            {
                constexpr int cap = 20, take = 12;
                for (int hc : {4, 3}) {
                    constexpr int dim = 30;
                    Array h_in = synth_array({take, hc, dim}, mx::bfloat16, static_cast<uint32_t>(6051 + hc), 0.5f);
                    Array p_in = synth_array({take, hc}, mx::float32, static_cast<uint32_t>(6055 + hc), 0.5f);
                    mx::eval(h_in, p_in);
                    check_parity("non8_dim30_hc" + std::to_string(hc) + "_nowrap", cap, hc, dim, 2, h_in, p_in, nullptr);
                    check_parity("non8_dim30_hc" + std::to_string(hc) + "_wrap", cap, hc, dim, 14, h_in, p_in, nullptr);
                }
            }

            // 7. Full-ring fast path: multi-stream mx::slice does not pin parent; standalone zero-copies.
            {
                constexpr int cap = 32, hc = 4, dim = 64;
                Array h_parent = synth_array({4 * cap, hc, dim}, mx::bfloat16, 6060, 0.5f);
                Array p_parent = synth_array({4 * cap, hc}, mx::float32, 6061, 0.5f);
                mx::eval(h_parent, p_parent);
                mx::synchronize();
                for (int lane : {0, 2}) {
                    Array h_sl = mx::slice(h_parent, {lane * cap, 0, 0}, {(lane + 1) * cap, hc, dim});
                    Array p_sl = mx::slice(p_parent, {lane * cap, 0}, {(lane + 1) * cap, hc});
                    auto buf = check_parity("fullring_slice_lane" + std::to_string(lane),
                                            cap, hc, dim, 0, h_sl, p_sl, nullptr);
                    if (buf.h_bf16->data_shared_ptr().get() == h_parent.data_shared_ptr().get() ||
                        buf.pre_mix_f32->data_shared_ptr().get() == p_parent.data_shared_ptr().get() ||
                        buf.h_bf16->buffer_size() >= h_parent.buffer_size()) {
                        throw std::runtime_error("ConeMidpointBuffer full-ring slice pinned parent buffer");
                    }
                }
                // Standalone exact-owned input zero-copies h_bf16 and pre_mix_f32.
                Array h_own = synth_array({cap, hc, dim}, mx::bfloat16, 6062, 0.5f);
                Array p_own = synth_array({cap, hc}, mx::float32, 6063, 0.5f);
                mx::eval(h_own, p_own);
                mx::synchronize();
                auto buf_own = check_parity("fullring_standalone_zerocopy", cap, hc, dim, 0, h_own, p_own, nullptr);
                if (buf_own.h_bf16->data_shared_ptr().get() != h_own.data_shared_ptr().get() ||
                    buf_own.pre_mix_f32->data_shared_ptr().get() != p_own.data_shared_ptr().get()) {
                    throw std::runtime_error("ConeMidpointBuffer full-ring standalone missed zero-copy");
                }
            }

            // 8. Hot-path push after cold init matches stock at 0-ULP.
            {
                constexpr int cap = 24, hc = 4, dim = 32;
                Array h0 = synth_array({10, hc, dim}, mx::bfloat16, 6064, 0.5f);
                Array p0 = synth_array({10, hc}, mx::float32, 6065, 0.5f);
                Array h1 = synth_array({18, hc, dim}, mx::bfloat16, 6066, 0.5f);
                Array p1 = synth_array({18, hc}, mx::float32, 6067, 0.5f);
                mx::eval(h0, p0, h1, p1);
                ConeMidpointBuffer fused(cap, hc, dim), stock(cap, hc, dim);
                {
                    ScopedEnv on("VESPERFORGE_DSV41_FUSED_MIDPOINT_INIT", "1");
                    fused.push_rows_gpu(0, h0, p0, nullptr);
                    mx::eval(*fused.h_bf16, *fused.pre_mix_f32);
                    fused.push_rows_gpu(10, h1, p1, nullptr);
                    mx::eval(*fused.h_bf16, *fused.pre_mix_f32);
                }
                {
                    ScopedEnv off("VESPERFORGE_DSV41_FUSED_MIDPOINT_INIT", "0");
                    stock.push_rows_gpu(0, h0, p0, nullptr);
                    mx::eval(*stock.h_bf16, *stock.pre_mix_f32);
                    stock.push_rows_gpu(10, h1, p1, nullptr);
                    mx::eval(*stock.h_bf16, *stock.pre_mix_f32);
                }
                mx::synchronize();
                if (!compare_exact_bf16(*fused.h_bf16, *stock.h_bf16, "hot_after_cold.h").equal ||
                    !compare_exact_f32(*fused.pre_mix_f32, *stock.pre_mix_f32, "hot_after_cold.pre").equal) {
                    throw std::runtime_error("ConeMidpointBuffer hot push after cold init mismatch");
                }
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double secs = std::chrono::duration<double>(t1 - t0).count();
        std::printf("ALL DEEPSEEK41 GATES PASSED (%.2fs)\n", secs);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "DEEPSEEK41 GATE FAILED: %s\n", e.what());
        return 1;
    }
}
