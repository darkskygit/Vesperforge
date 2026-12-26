// DeepSeek-V4.1 tiled mHC projection and fused post-pre-norm 0-ULP parity suite.
//
// Standalone build and run command (macOS Apple silicon, MLX_ROOT set):
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native \
//     -isystem "$MLX_ROOT/include" -isystem "$MLX_ROOT/include/metal_cpp" \
//     tests/native_dsv41_mhc_fused.cpp \
//     -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o /tmp/native_dsv41_mhc_fused
//   /tmp/native_dsv41_mhc_fused

#include "deepseek41_block.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace mx = mlx::core;
namespace ds = vf::dsv41;
using mx::array;

void require_true(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

void require_all_finite(const array& a, const std::string& label) {
    if (a.dtype() == mx::float32) {
        const float* p = a.data<float>();
        for (size_t i = 0; i < a.size(); ++i) {
            if (!std::isfinite(p[i])) {
                throw std::runtime_error(label + ": non-finite FP32 at index " + std::to_string(i));
            }
        }
    } else if (a.dtype() == mx::bfloat16) {
        const auto* p = reinterpret_cast<const uint16_t*>(a.data<mx::bfloat16_t>());
        for (size_t i = 0; i < a.size(); ++i) {
            if ((p[i] & 0x7f80u) == 0x7f80u) {
                throw std::runtime_error(label + ": non-finite BF16 at index " + std::to_string(i));
            }
        }
    }
}

void require_bits_equal(const array& a_in, const array& b_in, const std::string& label) {
    auto a = mx::contiguous(a_in);
    auto b = mx::contiguous(b_in);
    mx::eval(a, b);
    require_true(a.dtype() == b.dtype(), label + ": dtype mismatch");
    require_true(a.shape() == b.shape(), label + ": shape mismatch");
    require_all_finite(a, label + " actual");
    require_all_finite(b, label + " expected");
    if (a.nbytes() == 0 || std::memcmp(a.data<char>(), b.data<char>(), a.nbytes()) == 0) {
        return;
    }
    if (a.dtype() == mx::float32) {
        const auto* pa = reinterpret_cast<const uint32_t*>(a.data<float>());
        const auto* pb = reinterpret_cast<const uint32_t*>(b.data<float>());
        const auto* fa = a.data<float>();
        const auto* fb = b.data<float>();
        for (size_t i = 0; i < a.size(); ++i) {
            if (pa[i] != pb[i]) {
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "%s: FP32 bit mismatch at index %zu (a=%.9g [0x%08x], b=%.9g [0x%08x], ulp=%u)",
                              label.c_str(), i, fa[i], pa[i], fb[i], pb[i],
                              pa[i] > pb[i] ? (pa[i] - pb[i]) : (pb[i] - pa[i]));
                throw std::runtime_error(buf);
            }
        }
    } else if (a.dtype() == mx::bfloat16) {
        const auto* pa = reinterpret_cast<const uint16_t*>(a.data<mx::bfloat16_t>());
        const auto* pb = reinterpret_cast<const uint16_t*>(b.data<mx::bfloat16_t>());
        for (size_t i = 0; i < a.size(); ++i) {
            if (pa[i] != pb[i]) {
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "%s: BF16 bit mismatch at index %zu (a=0x%04x, b=0x%04x)",
                              label.c_str(), i, pa[i], pb[i]);
                throw std::runtime_error(buf);
            }
        }
    }
    throw std::runtime_error(label + ": byte mismatch");
}

array rand_bf16(const mx::Shape& shape, uint32_t seed, float scale = 0.5f) {
    auto key = mx::random::key(seed);
    auto x = mx::multiply(mx::random::normal(shape, mx::float32, key), array(scale, mx::float32));
    auto out = mx::astype(x, mx::bfloat16);
    mx::eval(out);
    return out;
}

array rand_f32(const mx::Shape& shape, uint32_t seed, float scale = 0.5f) {
    auto key = mx::random::key(seed);
    auto out = mx::multiply(mx::random::normal(shape, mx::float32, key), array(scale, mx::float32));
    mx::eval(out);
    return out;
}

void test_identity_pre_mix() {
    auto p1 = ds::make_identity_pre_mix(1, 4);
    auto p6 = ds::make_identity_pre_mix(6, 4);
    auto p6_c = mx::contiguous(p6);
    mx::eval(p1, p6_c);
    require_true(p1.shape() == mx::Shape{1, 4}, "identity pre_mix shape N=1");
    require_true(p6_c.shape() == mx::Shape{6, 4}, "identity pre_mix shape N=6");
    const float* d = p6_c.data<float>();
    for (int r = 0; r < 6; ++r) {
        require_true(d[r * 4 + 0] == 1.0f && d[r * 4 + 1] == 0.0f &&
                         d[r * 4 + 2] == 0.0f && d[r * 4 + 3] == 0.0f,
                     "identity pre_mix values");
    }
    std::puts("make_identity_pre_mix: passed");
}

void test_all_shapes_zero_ulp() {
    const auto cfg = ds::Config::production_40();
    const int hc = cfg.hc_mult;
    const int dim = cfg.hidden_size;
    const int k_dim = hc * dim;
    const int mix_hc = (2 + hc) * hc;

    const auto hc_fn = rand_f32({mix_hc, k_dim}, 101, 0.05f);
    const auto hc_scale = rand_f32({3}, 102, 0.25f);
    const auto hc_base = rand_f32({mix_hc}, 103, 0.25f);
    const auto nw_bf16 = rand_bf16({dim}, 104, 1.0f);
    const auto nw_f32 = rand_f32({dim}, 105, 1.0f);

    const std::vector<int> shapes = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 63, 64, 1024, 2048};
    for (int n : shapes) {
        const std::string tag = "N=" + std::to_string(n);
        const auto h = rand_bf16({n, hc, dim}, static_cast<uint32_t>(200 + n), 0.7f);
        const auto attn_out = rand_bf16({n, dim}, static_cast<uint32_t>(300 + n), 0.7f);
        const auto attn_post = rand_f32({n, hc}, static_cast<uint32_t>(400 + n), 0.4f);
        const auto attn_comb = rand_f32({n, hc, hc}, static_cast<uint32_t>(500 + n), 0.3f);
        const auto pre_in = (n == 1 || n == 6) ? ds::make_identity_pre_mix(n, hc)
                                               : rand_f32({n, hc}, static_cast<uint32_t>(600 + n), 0.5f);

        // 1. Standalone hc_mixes vs hc_mixes_stock
        auto mix_fused = ds::hc_mixes(h, hc_fn, hc_scale, hc_base, cfg, true);
        auto mix_stock = ds::hc_mixes_stock(h, hc_fn, hc_scale, hc_base, cfg);
        require_bits_equal(mix_fused.pre, mix_stock.pre, tag + " hc_mixes pre");
        require_bits_equal(mix_fused.post, mix_stock.post, tag + " hc_mixes post");
        require_bits_equal(mix_fused.comb, mix_stock.comb, tag + " hc_mixes comb");

        // 2. Layer-entry hc_mixes_and_pre_norm vs stock (BF16 norm weight)
        auto entry_bf = ds::hc_mixes_and_pre_norm(h, hc_fn, hc_scale, hc_base, pre_in, nw_bf16, cfg, true);
        auto ref_x_bf = ds::rms_norm_stock(ds::hc_pre_stock(h, pre_in), nw_bf16, cfg.norm_eps);
        require_bits_equal(entry_bf.x_norm, ref_x_bf, tag + " hc_mixes_and_pre_norm x_out bf16w");
        require_bits_equal(entry_bf.mix.pre, mix_stock.pre, tag + " hc_mixes_and_pre_norm pre bf16w");
        require_bits_equal(entry_bf.mix.post, mix_stock.post, tag + " hc_mixes_and_pre_norm post bf16w");
        require_bits_equal(entry_bf.mix.comb, mix_stock.comb, tag + " hc_mixes_and_pre_norm comb bf16w");

        // 3. Attention-to-FFN boundary hc_post_mixes_and_pre_norm vs stock + dispatch check
        auto post_fused = ds::hc_post_mixes_and_pre_norm(
            attn_out, h, attn_post, attn_comb, hc_fn, hc_scale, hc_base, pre_in, nw_bf16, cfg, true);
        const size_t expected_post_siblings = (n <= 16) ? 2u : 4u;
        require_true(post_fused.h_mid.has_primitive() &&
                         std::string_view(post_fused.h_mid.primitive().name()) == "CustomKernel" &&
                         post_fused.h_mid.siblings().size() == expected_post_siblings,
                     tag + " hc_post_mixes_and_pre_norm must dispatch fused CustomKernel");
        auto ref_h_mid = ds::hc_post_stock(attn_out, h, attn_post, attn_comb);
        auto ref_ffn_mix = ds::hc_mixes_stock(ref_h_mid, hc_fn, hc_scale, hc_base, cfg);
        auto ref_x_ffn = ds::rms_norm_stock(ds::hc_pre_stock(ref_h_mid, pre_in), nw_bf16, cfg.norm_eps);
        require_bits_equal(post_fused.h_mid, ref_h_mid, tag + " hc_post_mixes_and_pre_norm h_mid");
        require_bits_equal(post_fused.x_norm, ref_x_ffn, tag + " hc_post_mixes_and_pre_norm x_out");
        require_bits_equal(post_fused.mix.pre, ref_ffn_mix.pre, tag + " hc_post_mixes_and_pre_norm pre");
        require_bits_equal(post_fused.mix.post, ref_ffn_mix.post, tag + " hc_post_mixes_and_pre_norm post");
        require_bits_equal(post_fused.mix.comb, ref_ffn_mix.comb, tag + " hc_post_mixes_and_pre_norm comb");

        if (n == 6 || n == 10 || n == 16 || n == 17 || n == 64) {
            auto pre_bf16 = mx::astype(pre_in, mx::bfloat16);
            mx::eval(pre_bf16);
            auto entry_f32 = ds::hc_mixes_and_pre_norm(h, hc_fn, hc_scale, hc_base, pre_bf16, nw_f32, cfg, true);
            auto ref_x_f32 = ds::rms_norm_stock(ds::hc_pre_stock(h, pre_bf16), nw_f32, cfg.norm_eps);
            require_bits_equal(entry_f32.x_norm, ref_x_f32, tag + " hc_mixes_and_pre_norm x_out f32w bf16pre");

            auto post_f32 = ds::hc_post_mixes_and_pre_norm(
                attn_out, h, attn_post, attn_comb, hc_fn, hc_scale, hc_base, pre_bf16, nw_f32, cfg, true);
            auto ref_x_ffn_f32 = ds::rms_norm_stock(ds::hc_pre_stock(ref_h_mid, pre_bf16), nw_f32, cfg.norm_eps);
            require_bits_equal(post_f32.x_norm, ref_x_ffn_f32, tag + " hc_post_mixes_and_pre_norm x_out f32w bf16pre");
            require_bits_equal(post_f32.h_mid, ref_h_mid, tag + " hc_post_mixes_and_pre_norm h_mid f32w bf16pre");
            require_bits_equal(post_f32.mix.pre, ref_ffn_mix.pre, tag + " hc_post_mixes_and_pre_norm pre f32w bf16pre");
        }

        std::printf("  %s: 0-ULP passed\n", tag.c_str());
    }
}

void test_near_zero_rows_and_edge_cases() {
    const auto cfg = ds::Config::production_40();
    const int hc = cfg.hc_mult;
    const int dim = cfg.hidden_size;
    const int k_dim = hc * dim;
    const int mix_hc = (2 + hc) * hc;

    const auto hc_fn = rand_f32({mix_hc, k_dim}, 801, 0.05f);
    const auto hc_scale = rand_f32({3}, 802, 0.25f);
    const auto hc_base = rand_f32({mix_hc}, 803, 0.25f);
    const auto nw = rand_bf16({dim}, 804, 1.0f);

    // Near-zero and exact-zero rows exercising production norm_eps = 1e-20f.
    for (int n : {2, 10, 16, 17}) {
        auto h_zero = mx::zeros({n, hc, dim}, mx::bfloat16);
        auto h_tiny = mx::full({n, hc, dim}, 1e-12f, mx::bfloat16);
        auto h_mix = mx::concatenate({mx::slice(h_zero, {0, 0, 0}, {1, hc, dim}),
                                      mx::slice(h_tiny, {1, 0, 0}, {n, hc, dim})},
                                     0);
        auto attn_tiny = mx::full({n, dim}, 1e-12f, mx::bfloat16);
        auto attn_post = rand_f32({n, hc}, 810 + n, 0.4f);
        auto attn_comb = rand_f32({n, hc, hc}, 820 + n, 0.3f);
        auto pre_in = ds::make_identity_pre_mix(n, hc);
        mx::eval(h_mix, attn_tiny, attn_post, attn_comb);

        auto entry = ds::hc_mixes_and_pre_norm(h_mix, hc_fn, hc_scale, hc_base, pre_in, nw, cfg, true);
        auto ref_m = ds::hc_mixes_stock(h_mix, hc_fn, hc_scale, hc_base, cfg);
        auto ref_x = ds::rms_norm_stock(ds::hc_pre_stock(h_mix, pre_in), nw, cfg.norm_eps);
        require_bits_equal(entry.x_norm, ref_x, "near-zero entry x_norm");
        require_bits_equal(entry.mix.pre, ref_m.pre, "near-zero entry pre");
        require_bits_equal(entry.mix.post, ref_m.post, "near-zero entry post");
        require_bits_equal(entry.mix.comb, ref_m.comb, "near-zero entry comb");

        auto post = ds::hc_post_mixes_and_pre_norm(
            attn_tiny, h_mix, attn_post, attn_comb, hc_fn, hc_scale, hc_base, pre_in, nw, cfg, true);
        auto ref_h_mid = ds::hc_post_stock(attn_tiny, h_mix, attn_post, attn_comb);
        auto ref_fm = ds::hc_mixes_stock(ref_h_mid, hc_fn, hc_scale, hc_base, cfg);
        auto ref_fx = ds::rms_norm_stock(ds::hc_pre_stock(ref_h_mid, pre_in), nw, cfg.norm_eps);
        require_bits_equal(post.h_mid, ref_h_mid, "near-zero post h_mid");
        require_bits_equal(post.x_norm, ref_fx, "near-zero post x_norm");
        require_bits_equal(post.mix.pre, ref_fm.pre, "near-zero post pre");
        require_bits_equal(post.mix.post, ref_fm.post, "near-zero post post");
        require_bits_equal(post.mix.comb, ref_fm.comb, "near-zero post comb");
    }

    // N = 0 empty batch fallback.
    {
        auto h0 = mx::zeros({0, hc, dim}, mx::bfloat16);
        auto a0 = mx::zeros({0, dim}, mx::bfloat16);
        auto p0 = mx::zeros({0, hc}, mx::float32);
        auto c0 = mx::zeros({0, hc, hc}, mx::float32);
        auto res = ds::hc_post_mixes_and_pre_norm(a0, h0, p0, c0, hc_fn, hc_scale, hc_base, p0, nw, cfg, true);
        mx::eval(res.h_mid, res.x_norm, res.mix.pre, res.mix.post, res.mix.comb);
        require_true(res.h_mid.shape() == mx::Shape{0, hc, dim}, "N=0 h_mid shape");
        require_true(res.x_norm.shape() == mx::Shape{0, dim}, "N=0 x_norm shape");
        require_true(res.mix.pre.shape() == mx::Shape{0, hc}, "N=0 pre shape");
    }

    // hc_mult != 4 fallback.
    {
        ds::Config cfg2 = cfg;
        cfg2.hc_mult = 2;
        const int hc2 = 2;
        const int mix2 = (2 + hc2) * hc2;
        auto h2 = rand_bf16({3, hc2, dim}, 850, 0.5f);
        auto a2 = rand_bf16({3, dim}, 851, 0.5f);
        auto p2 = rand_f32({3, hc2}, 852, 0.4f);
        auto c2 = rand_f32({3, hc2, hc2}, 853, 0.3f);
        auto fn2 = rand_f32({mix2, hc2 * dim}, 854, 0.05f);
        auto sc2 = rand_f32({3}, 855, 0.25f);
        auto bs2 = rand_f32({mix2}, 856, 0.25f);
        auto res = ds::hc_post_mixes_and_pre_norm(a2, h2, p2, c2, fn2, sc2, bs2, p2, nw, cfg2, true);
        auto ref_mid = ds::hc_post_stock(a2, h2, p2, c2);
        auto ref_m = ds::hc_mixes_stock(ref_mid, fn2, sc2, bs2, cfg2);
        auto ref_x = ds::rms_norm_stock(ds::hc_pre_stock(ref_mid, p2), nw, cfg2.norm_eps);
        require_bits_equal(res.h_mid, ref_mid, "hc_mult=2 h_mid");
        require_bits_equal(res.x_norm, ref_x, "hc_mult=2 x_norm");
        require_bits_equal(res.mix.pre, ref_m.pre, "hc_mult=2 pre");
        require_bits_equal(res.mix.post, ref_m.post, "hc_mult=2 post");
        require_bits_equal(res.mix.comb, ref_m.comb, "hc_mult=2 comb");
    }

    std::puts("near_zero_and_edge_cases: passed");
}

void test_col_contiguous_hc_fn_adversarial() {
    const auto cfg = ds::Config::production_40();
    const int hc = cfg.hc_mult;
    const int dim = cfg.hidden_size;
    const int k_dim = hc * dim;
    const int mix_hc = (2 + hc) * hc;

    // Build column-contiguous hc_fn = transpose(B) with catastrophic cancellation values
    // (2^25, 1, -2^25) so any reduction-order mismatch against MLX GEMV_T (K stride 128) is caught.
    std::vector<float> b_host(static_cast<size_t>(k_dim) * mix_hc, 0.0f);
    for (int c = 0; c < mix_hc; ++c) {
        b_host[static_cast<size_t>(0) * mix_hc + c] = 33554432.0f;       // 2^25
        b_host[static_cast<size_t>(128) * mix_hc + c] = 1.0f;            // stride-128 lane
        b_host[static_cast<size_t>(256) * mix_hc + c] = -33554432.0f;    // -2^25
        b_host[static_cast<size_t>(512) * mix_hc + c] = 1.0f;
        b_host[static_cast<size_t>(1024) * mix_hc + c] = 33554432.0f;
        b_host[static_cast<size_t>(1152) * mix_hc + c] = -33554432.0f;
    }
    auto b_mat = array(b_host.data(), {k_dim, mix_hc}, mx::float32);
    mx::eval(b_mat);
    auto hc_fn_col = mx::transpose(b_mat);
    mx::eval(hc_fn_col);
    require_true(!hc_fn_col.flags().row_contiguous && hc_fn_col.flags().col_contiguous,
                 "evaluated transposed hc_fn must be column-contiguous");
    auto hc_fn_unscheduled = mx::transpose(b_mat);
    require_true(hc_fn_unscheduled.status() == array::unscheduled,
                 "unevaluated transposed hc_fn must be unscheduled");

    const auto hc_scale = rand_f32({3}, 901, 0.25f);
    const auto hc_base = rand_f32({mix_hc}, 902, 0.25f);
    const auto nw = rand_bf16({dim}, 903, 1.0f);

    for (bool use_unscheduled : {false, true}) {
        for (int n : {1, 6, 16}) {
            auto h = mx::ones({n, hc, dim}, mx::bfloat16);
            auto attn_out = rand_bf16({n, dim}, 910 + n, 0.5f);
            auto attn_post = rand_f32({n, hc}, 920 + n, 0.4f);
            auto attn_comb = rand_f32({n, hc, hc}, 930 + n, 0.3f);
            auto pre_in = ds::make_identity_pre_mix(n, hc);
            mx::eval(h);

            auto fn1 = use_unscheduled ? mx::transpose(b_mat) : hc_fn_col;
            auto mix_got = ds::hc_mixes(h, fn1, hc_scale, hc_base, cfg, true);
            auto mix_ref = ds::hc_mixes_stock(h, hc_fn_col, hc_scale, hc_base, cfg);
            require_bits_equal(mix_got.pre, mix_ref.pre, "col-contig hc_mixes pre");
            require_bits_equal(mix_got.post, mix_ref.post, "col-contig hc_mixes post");
            require_bits_equal(mix_got.comb, mix_ref.comb, "col-contig hc_mixes comb");

            auto fn2 = use_unscheduled ? mx::transpose(b_mat) : hc_fn_col;
            auto entry_got = ds::hc_mixes_and_pre_norm(h, fn2, hc_scale, hc_base, pre_in, nw, cfg, true);
            auto ref_x = ds::rms_norm_stock(ds::hc_pre_stock(h, pre_in), nw, cfg.norm_eps);
            require_bits_equal(entry_got.x_norm, ref_x, "col-contig entry x_norm");
            require_bits_equal(entry_got.mix.pre, mix_ref.pre, "col-contig entry pre");

            auto fn3 = use_unscheduled ? mx::transpose(b_mat) : hc_fn_col;
            auto post_got = ds::hc_post_mixes_and_pre_norm(
                attn_out, h, attn_post, attn_comb, fn3, hc_scale, hc_base, pre_in, nw, cfg, true);
            auto ref_mid = ds::hc_post_stock(attn_out, h, attn_post, attn_comb);
            auto ref_fm = ds::hc_mixes_stock(ref_mid, hc_fn_col, hc_scale, hc_base, cfg);
            auto ref_fx = ds::rms_norm_stock(ds::hc_pre_stock(ref_mid, pre_in), nw, cfg.norm_eps);
            require_bits_equal(post_got.h_mid, ref_mid, "col-contig post h_mid");
            require_bits_equal(post_got.x_norm, ref_fx, "col-contig post x_norm");
            require_bits_equal(post_got.mix.pre, ref_fm.pre, "col-contig post pre");
            require_bits_equal(post_got.mix.post, ref_fm.post, "col-contig post post");
            require_bits_equal(post_got.mix.comb, ref_fm.comb, "col-contig post comb");
        }
    }
    std::puts("col_contiguous_hc_fn_adversarial: passed");
}

void test_cross_width_zero_ulp() {
    const auto cfg = ds::Config::production_40();
    const int hc = cfg.hc_mult;
    const int dim = cfg.hidden_size;
    const int k_dim = hc * dim;
    const int mix_hc = (2 + hc) * hc;

    const auto hc_fn = rand_f32({mix_hc, k_dim}, 701, 0.05f);
    const auto hc_scale = rand_f32({3}, 702, 0.25f);
    const auto hc_base = rand_f32({mix_hc}, 703, 0.25f);
    const auto nw = rand_bf16({dim}, 704, 1.0f);

    const int n = 25;
    const auto h = rand_bf16({n, hc, dim}, 705, 0.7f);
    const auto attn_out = rand_bf16({n, dim}, 706, 0.7f);
    const auto attn_post = rand_f32({n, hc}, 707, 0.4f);
    const auto attn_comb = rand_f32({n, hc, hc}, 708, 0.3f);
    const auto pre_in = rand_f32({n, hc}, 709, 0.5f);

    auto full = ds::hc_post_mixes_and_pre_norm(
        attn_out, h, attn_post, attn_comb, hc_fn, hc_scale, hc_base, pre_in, nw, cfg, true);
    for (int row : {0, 5, 23, 24}) {
        auto h1 = mx::slice(h, {row, 0, 0}, {row + 1, hc, dim});
        auto a1 = mx::slice(attn_out, {row, 0}, {row + 1, dim});
        auto p1 = mx::slice(attn_post, {row, 0}, {row + 1, hc});
        auto c1 = mx::slice(attn_comb, {row, 0, 0}, {row + 1, hc, hc});
        auto pre1 = mx::slice(pre_in, {row, 0}, {row + 1, hc});
        auto one = ds::hc_post_mixes_and_pre_norm(
            a1, h1, p1, c1, hc_fn, hc_scale, hc_base, pre1, nw, cfg, true);
        require_bits_equal(one.h_mid, mx::slice(full.h_mid, {row, 0, 0}, {row + 1, hc, dim}), "cross-width h_mid");
        require_bits_equal(one.x_norm, mx::slice(full.x_norm, {row, 0}, {row + 1, dim}), "cross-width x_norm");
        require_bits_equal(one.mix.pre, mx::slice(full.mix.pre, {row, 0}, {row + 1, hc}), "cross-width pre");
        require_bits_equal(one.mix.post, mx::slice(full.mix.post, {row, 0}, {row + 1, hc}), "cross-width post");
        require_bits_equal(one.mix.comb, mx::slice(full.mix.comb, {row, 0, 0}, {row + 1, hc, hc}), "cross-width comb");
    }
    std::puts("cross_width_zero_ulp: passed");
}

void test_cross_layer_chain_and_isolation() {
    const auto cfg = ds::Config::production_40();
    const int hc = cfg.hc_mult;
    const int dim = cfg.hidden_size;
    const int k_dim = hc * dim;
    const int mix_hc = (2 + hc) * hc;
    constexpr int n = 19;
    constexpr int topk = 6;

    const auto hc_fn = rand_f32({mix_hc, k_dim}, 1101, 0.05f);
    const auto hc_scale = rand_f32({3}, 1102, 0.25f);
    const auto hc_base = rand_f32({mix_hc}, 1103, 0.25f);
    const auto nw = rand_bf16({dim}, 1104, 1.0f);
    const auto h = rand_bf16({n, hc, dim}, 1105, 0.5f);
    const auto down_idx = rand_bf16({n * topk, 1, dim}, 1106, 0.2f);
    const auto inv = mx::arange(n * topk - 1, -1, -1, mx::uint32);
    const auto shared = rand_bf16({n, dim}, 1107, 0.2f);
    const auto ffn_post = rand_f32({n, hc}, 1108, 0.4f);
    const auto ffn_comb = rand_f32({n, hc, hc}, 1109, 0.3f);
    const auto pre_in = rand_f32({n, hc}, 1110, 0.5f);
    mx::eval(inv);

    // 1. Cross-layer FFN->Attn chaining parity (0-ULP against immediate indexed_sum_hc_post + entry).
    auto h_immediate = *vf::dsv41_prefill_seg::indexed_sum_hc_post(
        down_idx, inv, shared, h, ffn_post, ffn_comb);
    auto ref_entry = ds::hc_mixes_and_pre_norm(h_immediate, hc_fn, hc_scale, hc_base, pre_in, nw, cfg, false);

    auto ffn_out = vf::dsv41_prefill_seg::indexed_sum(down_idx, inv, shared);
    auto chained = ds::hc_post_mixes_and_pre_norm(
        ffn_out, h, ffn_post, ffn_comb, hc_fn, hc_scale, hc_base, pre_in, nw, cfg, false);
    require_bits_equal(chained.h_mid, h_immediate, "cross-layer chain h_mid");
    require_bits_equal(chained.x_norm, ref_entry.x_norm, "cross-layer chain x_norm");
    require_bits_equal(chained.mix.pre, ref_entry.mix.pre, "cross-layer chain pre");
    require_bits_equal(chained.mix.post, ref_entry.mix.post, "cross-layer chain post");
    require_bits_equal(chained.mix.comb, ref_entry.mix.comb, "cross-layer chain comb");

    // 2. VESPERFORGE_DSV41_HC_CHAIN toggle.
    setenv("VESPERFORGE_DSV41_HC_CHAIN", "0", 1);
    require_true(!ds::detail::hc_chain_requested(), "VESPERFORGE_DSV41_HC_CHAIN=0 must disable chaining");
    setenv("VESPERFORGE_DSV41_HC_CHAIN", "1", 1);
    require_true(ds::detail::hc_chain_requested(), "VESPERFORGE_DSV41_HC_CHAIN=1 must enable chaining");
    unsetenv("VESPERFORGE_DSV41_HC_CHAIN");
    require_true(ds::detail::hc_chain_requested(), "unset VESPERFORGE_DSV41_HC_CHAIN must default to enabled");

    // 3. qNaN / +/-Inf row isolation: poisoned rows must not leak into clean rows.
    std::vector<float> bad_vals(static_cast<size_t>(n) * dim, 0.0f);
    auto ffn_f32 = mx::contiguous(mx::astype(ffn_out, mx::float32));
    mx::eval(ffn_f32);
    std::memcpy(bad_vals.data(), ffn_f32.data<float>(), bad_vals.size() * sizeof(float));
    bad_vals[0] = std::numeric_limits<float>::quiet_NaN();
    bad_vals[static_cast<size_t>(16) * dim] = std::numeric_limits<float>::infinity();
    bad_vals[static_cast<size_t>(16) * dim + 1] = -std::numeric_limits<float>::infinity();
    auto bad_ffn = mx::astype(array(bad_vals.data(), {n, dim}, mx::float32), mx::bfloat16);
    mx::eval(bad_ffn);
    auto bad_chained = ds::hc_post_mixes_and_pre_norm(
        bad_ffn, h, ffn_post, ffn_comb, hc_fn, hc_scale, hc_base, pre_in, nw, cfg, false);
    for (int clean_row : {1, 7, 15, 17, 18}) {
        require_bits_equal(mx::slice(bad_chained.h_mid, {clean_row, 0, 0}, {clean_row + 1, hc, dim}),
                           mx::slice(chained.h_mid, {clean_row, 0, 0}, {clean_row + 1, hc, dim}),
                           "nan/inf isolation h_mid");
        require_bits_equal(mx::slice(bad_chained.x_norm, {clean_row, 0}, {clean_row + 1, dim}),
                           mx::slice(chained.x_norm, {clean_row, 0}, {clean_row + 1, dim}),
                           "nan/inf isolation x_norm");
        require_bits_equal(mx::slice(bad_chained.mix.pre, {clean_row, 0}, {clean_row + 1, hc}),
                           mx::slice(chained.mix.pre, {clean_row, 0}, {clean_row + 1, hc}),
                           "nan/inf isolation pre");
    }

    std::puts("cross_layer_chain_and_isolation: passed");
}

}  // namespace

int main() {
    if (mx::default_device() != mx::Device::gpu) {
        std::puts("SKIP: GPU device unavailable");
        return 0;
    }
    test_identity_pre_mix();
    test_all_shapes_zero_ulp();
    test_near_zero_rows_and_edge_cases();
    test_col_contiguous_hc_fn_adversarial();
    test_cross_width_zero_ulp();
    test_cross_layer_chain_and_isolation();
    std::puts("native_dsv41_mhc_fused: ALL PASSED");
    return 0;
}
