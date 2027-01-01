// Offline 0-ULP parity suite for 3-stream WideResidual mixing, MoE add write,
// and cross-block write-then-read-norm and write-then-dual-read-norm kernels.
//
// Standalone build and run command (macOS Apple silicon, MLX_ROOT set):
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native \
//     -isystem "$MLX_ROOT/include" -isystem "$MLX_ROOT/include/metal_cpp" \
//     tests/native_nemochonk_wide_residual.cpp \
//     -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o /tmp/native_nemochonk_wide_residual
//   /tmp/native_nemochonk_wide_residual

#include "nemochonk_wide_residual.hpp"

#include <mlx/config.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

namespace mx = mlx::core;
using namespace vf::nemochonk::wide_residual;

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

Array make_f32(const mx::Shape& shape, std::mt19937& rng, float scale) {
    size_t n = 1;
    for (int d : shape) n *= static_cast<size_t>(d);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> buf(n);
    for (size_t i = 0; i < n; ++i) buf[i] = dist(rng);
    return Array(buf.data(), shape, mx::float32);
}

Array make_bf16(const mx::Shape& shape, std::mt19937& rng, float scale) {
    return mx::contiguous(mx::astype(make_f32(shape, rng, scale), mx::bfloat16));
}

void require_exact_bits(const Array& a_in, const Array& b_in, const std::string& label) {
    Array a = mx::contiguous(a_in);
    Array b = mx::contiguous(b_in);
    mx::eval({a, b});
    require(a.shape() == b.shape() && a.dtype() == b.dtype(), label + " metadata mismatch");
    if (std::memcmp(a.data<char>(), b.data<char>(), a.nbytes()) != 0) {
        if (a.dtype() == mx::bfloat16) {
            const auto* pa = reinterpret_cast<const uint16_t*>(a.data<mx::bfloat16_t>());
            const auto* pb = reinterpret_cast<const uint16_t*>(b.data<mx::bfloat16_t>());
            for (size_t i = 0; i < a.size(); ++i) {
                if (pa[i] != pb[i]) {
                    const int ulp = static_cast<int>(pa[i] > pb[i] ? (pa[i] - pb[i]) : (pb[i] - pa[i]));
                    std::fprintf(stderr, "FAIL [%s]: bf16 idx=%zu a=0x%04x b=0x%04x ulp=%d\n",
                                 label.c_str(), i, pa[i], pb[i], ulp);
                    break;
                }
            }
        } else {
            std::fprintf(stderr, "FAIL [%s]: byte mismatch\n", label.c_str());
        }
        std::exit(1);
    }
}

void test_wide_residual_cross_block_fusion_zero_ulp() {
    std::mt19937 rng(7301);
    const std::array<float, 3> extreme_a = {-41.0f, 0.0f, 16.75f};
    const std::array<float, 3> extreme_b = {16.75f, -41.0f, 1.25f};
    const std::array<float, 3> extreme_ret = {-41.0f, 16.75f, 0.5f};
    const std::array<float, 3> extreme_wr = {16.75f, -41.0f, -0.75f};

    Array ra(extreme_a.data(), {3}, mx::float32);
    Array rb(extreme_b.data(), {3}, mx::float32);
    Array ret(extreme_ret.data(), {3}, mx::float32);
    Array wr(extreme_wr.data(), {3}, mx::float32);

    for (int dim : {256, 512, 3072, 5632}) {
        Array na = make_bf16({dim}, rng, 1.1f);
        Array nb = make_bf16({dim}, rng, 1.1f);

        // Empty batch guards across all fused cross-block kernels.
        {
            Array s0 = mx::zeros({0, 3, dim}, mx::bfloat16);
            Array y0 = mx::zeros({0, dim}, mx::bfloat16);
            Array aw0 = vf_nemochonk_wide_res_add_write(s0, y0, y0, ret, wr);
            auto wd0 = vf_nemochonk_wide_res_write_then_dual_read_norm(s0, y0, ret, wr, ra, na, rb, nb);
            auto [ar_s0, ar_x0] = vf_nemochonk_wide_res_add_write_then_read_norm(s0, y0, y0, ret, wr, ra, na);
            auto ad0 = vf_nemochonk_wide_res_add_write_then_dual_read_norm(s0, y0, y0, ret, wr, ra, na, rb, nb);
            require(aw0.shape() == mx::Shape({0, 3, dim}) &&
                    wd0[0].shape() == mx::Shape({0, 3, dim}) &&
                    wd0[1].shape() == mx::Shape({0, dim}) &&
                    wd0[2].shape() == mx::Shape({0, dim}) &&
                    ar_s0.shape() == mx::Shape({0, 3, dim}) &&
                    ar_x0.shape() == mx::Shape({0, dim}) &&
                    ad0[0].shape() == mx::Shape({0, 3, dim}) &&
                    ad0[1].shape() == mx::Shape({0, dim}) &&
                    ad0[2].shape() == mx::Shape({0, dim}),
                    "empty batch shapes mismatch for dim=" + std::to_string(dim));
        }

        for (int rows : {1, 4, 16}) {
            Array streams = make_bf16({rows, 3, dim}, rng, 1.2f);
            Array ya = make_bf16({rows, dim}, rng, 0.85f);
            Array yb = make_bf16({rows, dim}, rng, 0.85f);
            const std::string tag = "D" + std::to_string(dim) + "_R" + std::to_string(rows);

            // 1. add_write matches mx::add(ya, yb) followed by wide_res_write at 0 ULP.
            Array y_sum = mx::add(ya, yb);
            Array s_add_ref = vf_nemochonk_wide_res_write(streams, y_sum, ret, wr, 0.15f);
            Array s_add_got = vf_nemochonk_wide_res_add_write(streams, ya, yb, ret, wr, 0.15f);
            Array s_add_cpu = wide_res_write_ref(streams, y_sum, ret, wr, 0.15f);
            require_exact_bits(s_add_got, s_add_ref, "add_write_vs_gpu_" + tag);
            require_exact_bits(s_add_got, s_add_cpu, "add_write_vs_cpu_" + tag);

            // 2. write_then_dual_read_norm matches separate write plus dual_read_norm at 0 ULP.
            Array s_w_ref = vf_nemochonk_wide_res_write(streams, ya, ret, wr, 0.15f);
            auto [xa_w_ref, xb_w_ref] = vf_nemochonk_wide_res_dual_read_norm(s_w_ref, ra, na, rb, nb, 1e-5f);
            auto wd_got = vf_nemochonk_wide_res_write_then_dual_read_norm(
                streams, ya, ret, wr, ra, na, rb, nb, 0.15f, 1e-5f);
            require_exact_bits(wd_got[0], s_w_ref, "write_dual_s_" + tag);
            require_exact_bits(wd_got[1], xa_w_ref, "write_dual_xa_" + tag);
            require_exact_bits(wd_got[2], xb_w_ref, "write_dual_xb_" + tag);

            // 3. add_write_then_read_norm matches separate add, write, and read_norm at 0 ULP.
            Array x_ar_ref = vf_nemochonk_wide_res_read_norm(s_add_ref, ra, na, 1e-5f);
            auto [s_ar_got, x_ar_got] = vf_nemochonk_wide_res_add_write_then_read_norm(
                streams, ya, yb, ret, wr, ra, na, 0.15f, 1e-5f);
            require_exact_bits(s_ar_got, s_add_ref, "add_write_read_s_" + tag);
            require_exact_bits(x_ar_got, x_ar_ref, "add_write_read_x_" + tag);

            // 4. add_write_then_dual_read_norm matches separate add, write, and dual_read_norm at 0 ULP.
            auto [xa_ad_ref, xb_ad_ref] = vf_nemochonk_wide_res_dual_read_norm(s_add_ref, ra, na, rb, nb, 1e-5f);
            auto ad_got = vf_nemochonk_wide_res_add_write_then_dual_read_norm(
                streams, ya, yb, ret, wr, ra, na, rb, nb, 0.15f, 1e-5f);
            require_exact_bits(ad_got[0], s_add_ref, "add_write_dual_s_" + tag);
            require_exact_bits(ad_got[1], xa_ad_ref, "add_write_dual_xa_" + tag);
            require_exact_bits(ad_got[2], xb_ad_ref, "add_write_dual_xb_" + tag);

            // 5. Row invariance: W=4 rows match W=1 at 0 ULP.
            if (rows == 4) {
                for (int r = 0; r < 4; ++r) {
                    Array sr = mx::contiguous(mx::slice(streams, {r, 0, 0}, {r + 1, 3, dim}));
                    Array yar = mx::contiguous(mx::slice(ya, {r, 0}, {r + 1, dim}));
                    Array ybr = mx::contiguous(mx::slice(yb, {r, 0}, {r + 1, dim}));
                    auto ad1 = vf_nemochonk_wide_res_add_write_then_dual_read_norm(
                        sr, yar, ybr, ret, wr, ra, na, rb, nb, 0.15f, 1e-5f);
                    require_exact_bits(mx::slice(ad_got[0], {r, 0, 0}, {r + 1, 3, dim}), ad1[0],
                                       "row_invariance_s_" + tag + "_r" + std::to_string(r));
                    require_exact_bits(mx::slice(ad_got[1], {r, 0}, {r + 1, dim}), ad1[1],
                                       "row_invariance_xa_" + tag + "_r" + std::to_string(r));
                    require_exact_bits(mx::slice(ad_got[2], {r, 0}, {r + 1, dim}), ad1[2],
                                       "row_invariance_xb_" + tag + "_r" + std::to_string(r));
                }
            }
        }
    }
    std::puts("PASS [wide_residual_cross_block_fusion_zero_ulp]: D in {256,512,3072,5632}, rows in {0,1,4,16} 0-ULP");
}

}  // namespace

int main() {
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    test_wide_residual_cross_block_fusion_zero_ulp();
    std::puts("ALL native_nemochonk_wide_residual TESTS PASSED");
    return 0;
}
