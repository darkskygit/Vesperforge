// Offline 0-ULP parity suite for 512->10 Router, Clamped ReLU^2 boundaries,
// 3-backend MoE (MXFP4, oQ3e 3-bit affine, oQ3h 3-bit T3 Trellis), dense FFN,
// and 3-stream WideResidual fusion.
//
// Standalone build and run command (macOS Apple silicon, MLX_ROOT set):
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native \
//     -isystem "$MLX_ROOT/include" -isystem "$MLX_ROOT/include/metal_cpp" \
//     tests/native_nemochonk_moe.cpp \
//     -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o /tmp/native_nemochonk_moe
//   /tmp/native_nemochonk_moe

#include "glm_router.hpp"
#include "nemochonk_moe.hpp"
#include "nemochonk_wide_residual.hpp"

#include <mlx/config.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace mx = mlx::core;
using namespace vf::nemochonk::moe;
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
        } else if (a.dtype() == mx::float32) {
            const float* pa = a.data<float>();
            const float* pb = b.data<float>();
            for (size_t i = 0; i < a.size(); ++i) {
                if (std::bit_cast<uint32_t>(pa[i]) != std::bit_cast<uint32_t>(pb[i])) {
                    std::fprintf(stderr, "FAIL [%s]: f32 idx=%zu a=%g b=%g\n",
                                 label.c_str(), i, pa[i], pb[i]);
                    break;
                }
            }
        } else {
            std::fprintf(stderr, "FAIL [%s]: bit mismatch\n", label.c_str());
        }
        std::exit(1);
    }
}

void test_router_512_to_10_and_glm_regression() {
    std::mt19937 rng(6101);
    using vf::glm_router::RouterBiasSpace;

    for (int dim : {3072, 5632}) {
        const int E = 512;
        const int K = 10;
        const float scale = 3.16f;
        Array w = make_bf16({E, dim}, rng, 0.2f);
        Array b_f32 = make_f32({E}, rng, 0.15f);
        Array b_bf16 = mx::astype(b_f32, mx::bfloat16);

        for (int rows : {1, 2, 4, 8, 12}) {
            Array x = make_bf16({rows, dim}, rng, 0.5f);
            for (auto space : {RouterBiasSpace::Score, RouterBiasSpace::Logit}) {
                for (bool unbiased : {false, true}) {
                    if (space == RouterBiasSpace::Score && unbiased) continue;
                    const Array& bias = (rows % 2 == 0) ? b_bf16 : b_f32;
                    auto got = vf::glm_router::select_routed(x, w, bias, K, scale, space, unbiased);
                    auto ref = vf::glm_router::select_routed_stock(x, w, bias, K, scale, space, unbiased);
                    const std::string tag = "router_D" + std::to_string(dim) + "_R" + std::to_string(rows) +
                                            (space == RouterBiasSpace::Logit ? "_logit" : "_score") +
                                            (unbiased ? "_unbiased" : "");
                    require_exact_bits(got.ids, ref.selected.ids, tag + "_ids");
                    require_exact_bits(got.weights, ref.selected.weights, tag + "_weights");
                }
            }
        }

        // Exact tie-breaking test: identical weights and biases across all 512 experts
        // must deterministically pick experts 0..9 in ascending order.
        Array x_tie = mx::ones({2, dim}, mx::bfloat16);
        Array w_tie = mx::ones({E, dim}, mx::bfloat16);
        Array b_tie = mx::zeros({E}, mx::float32);
        auto tie_got = vf::glm_router::select_routed(x_tie, w_tie, b_tie, K, scale, RouterBiasSpace::Score);
        mx::eval(tie_got.ids);
        const uint32_t* idp = tie_got.ids.data<uint32_t>();
        for (int r = 0; r < 2; ++r) {
            for (int k = 0; k < K; ++k) {
                require(idp[r * K + k] == static_cast<uint32_t>(k),
                        "router tie-break must select smallest expert id");
            }
        }
    }

    // Regression check: existing GLM-5.3 288 -> 8 path stays 0-ULP exact.
    {
        Array x = make_bf16({4, vf::glm_router::hidden}, rng, 0.4f);
        Array w = make_bf16({vf::glm_router::experts, vf::glm_router::hidden}, rng, 0.15f);
        Array b = make_f32({vf::glm_router::experts}, rng, 0.1f);
        auto scores = vf::glm_router::score(x, w, b, true);
        auto sel = vf::glm_router::select(scores[0], scores[1]);
        const auto diffs = vf::glm_router::compare(x, w, b, scores, sel);
        for (size_t i = 0; i < diffs.size(); ++i) {
            require(diffs[i] == 0, "GLM 288->8 regression detected");
        }
    }

    std::puts("PASS [router_512_to_10_and_glm_regression]: D in {3072,5632} Score/Logit/tie 0-ULP + GLM 288->8 0-ULP");
}

void test_clamped_relu2_boundaries() {
    const float inf = std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> vals = {
        -1000.0f, -0.0f, 0.0f, 1e-4f, 8.0f, 16.0f, 64.0f, 1e6f, inf, qnan
    };
    Array x(vals.data(), {static_cast<int>(vals.size())}, mx::float32);
    Array y = vf_nemochonk_clamped_relu2_metal(x, 16.0f, mx::float32);
    mx::eval(y);
    const float* yp = y.data<float>();

    require(yp[0] == 0.0f && !std::signbit(yp[0]), "-1000 -> +0.0f");
    require(yp[1] == 0.0f && !std::signbit(yp[1]), "-0.0 -> +0.0f");
    require(yp[2] == 0.0f && !std::signbit(yp[2]), "+0.0 -> +0.0f");
    for (size_t i = 3; i <= 7; ++i) {
        const float expected = clamped_relu2_f32(vals[i], 16.0f);
        require(std::isfinite(yp[i]) && std::fabs(yp[i] - expected) <= 1e-5f * std::max(1.0f, expected),
                "clamped_relu2 finite parity at idx=" + std::to_string(i));
    }
    require(yp[7] == 256.0f, "1e6 -> 256.0f");
    require(yp[8] == 256.0f, "+INF -> 256.0f");
    require(std::isnan(yp[9]), "NaN must propagate and never be silently masked");
    std::puts("PASS [clamped_relu2_boundaries]: {-1000,-0,0,1e-4,8,16,64,1e6,+INF,NaN} verified");
}

Array make_route_ids(int rows, int topk, int num_experts, std::mt19937& rng) {
    std::vector<uint32_t> ids(static_cast<size_t>(rows) * topk);
    // Concentrate routes in a subset so multi-hit expert union compact is heavily stressed.
    std::uniform_int_distribution<int> pool(0, std::min(num_experts - 1, 23));
    std::uniform_int_distribution<int> wide(0, num_experts - 1);
    for (int r = 0; r < rows; ++r) {
        std::vector<uint32_t> picked;
        picked.reserve(static_cast<size_t>(topk));
        while (static_cast<int>(picked.size()) < topk) {
            const uint32_t e = static_cast<uint32_t>(
                (static_cast<int>(picked.size()) < 6) ? pool(rng) : wide(rng));
            if (std::find(picked.begin(), picked.end(), e) == picked.end()) {
                picked.push_back(e);
            }
        }
        for (int k = 0; k < topk; ++k) ids[static_cast<size_t>(r) * topk + k] = picked[static_cast<size_t>(k)];
    }
    return Array(ids.data(), {rows, topk}, mx::uint32);
}

Array make_route_weights(int rows, int topk, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(0.05f, 1.0f);
    std::vector<float> w(static_cast<size_t>(rows) * topk);
    for (int r = 0; r < rows; ++r) {
        float sum = 0.0f;
        for (int k = 0; k < topk; ++k) {
            w[static_cast<size_t>(r) * topk + k] = dist(rng);
            sum += w[static_cast<size_t>(r) * topk + k];
        }
        for (int k = 0; k < topk; ++k) {
            w[static_cast<size_t>(r) * topk + k] = (w[static_cast<size_t>(r) * topk + k] / sum) * 3.16f;
        }
    }
    return Array(w.data(), {rows, topk}, mx::float32);
}

void test_moe_mxfp4_backend() {
    std::mt19937 rng(6102);
    const int E = 512;
    const int K_lat = 768;
    const int N_hid = 4096;
    const int topk = 10;

    // Construct synthetic 512-expert MXFP4 banks (uint32 packed [E, N, K/8], uint8 scale [E, N, K/32]).
    auto rand_u32 = [&](const mx::Shape& s, uint64_t seed) {
        auto lo = mx::random::randint(0, 65536, s, mx::uint32, mx::random::key(seed));
        auto hi = mx::random::randint(0, 65536, s, mx::uint32, mx::random::key(seed + 1u));
        return mx::contiguous(mx::bitwise_or(lo, mx::left_shift(hi, Array(16u, mx::uint32))));
    };
    auto rand_e8m0 = [&](const mx::Shape& s, uint64_t seed) {
        return mx::contiguous(mx::astype(
            mx::random::randint(120, 128, s, mx::int32, mx::random::key(seed)), mx::uint8));
    };

    Array w1 = rand_u32({E, N_hid, K_lat / 8}, 7001);
    Array s1 = rand_e8m0({E, N_hid, K_lat / 32}, 7003);
    Array w2 = rand_u32({E, K_lat, N_hid / 8}, 7005);
    Array s2 = rand_e8m0({E, K_lat, N_hid / 32}, 7007);
    mx::eval({w1, s1, w2, s2});

    for (int rows : {1, 2, 4, 8, 16}) {
        Array z = make_bf16({rows, K_lat}, rng, 0.4f);
        Array ids = make_route_ids(rows, topk, E, rng);
        Array rw = make_route_weights(rows, topk, rng);
        Array got = nemochonk_moe_mxfp4(z, w1, s1, w2, s2, ids, rw, 16.0f);
        Array ref = nemochonk_moe_mxfp4_ref(z, w1, s1, w2, s2, ids, rw, 16.0f);
        require_exact_bits(got, ref, "moe_mxfp4_R" + std::to_string(rows));
    }
    std::puts("PASS [moe_mxfp4_backend]: 512 experts [4096,768]/[768,4096] rows in {1,2,4,8,16} 0-ULP");
}

void test_moe_oq3e_affine_backend() {
    std::mt19937 rng(6103);
    const int E = 512;
    const int K_lat = 768;
    const int N_hid = 4096;
    const int topk = 10;
    const int bits = 3;
    const int gs = 64;

    auto rand_u32 = [&](const mx::Shape& s, uint64_t seed) {
        auto lo = mx::random::randint(0, 65536, s, mx::uint32, mx::random::key(seed));
        auto hi = mx::random::randint(0, 65536, s, mx::uint32, mx::random::key(seed + 1u));
        return mx::contiguous(mx::bitwise_or(lo, mx::left_shift(hi, Array(16u, mx::uint32))));
    };
    auto rand_sb = [&](const mx::Shape& s, uint64_t seed) {
        return mx::contiguous(mx::astype(
            mx::random::normal(s, mx::float32, 0.0f, 0.04f, mx::random::key(seed)), mx::bfloat16));
    };

    Array w1 = rand_u32({E, N_hid, (K_lat * bits) / 32}, 8001);
    Array s1 = rand_sb({E, N_hid, K_lat / gs}, 8003);
    Array b1 = rand_sb({E, N_hid, K_lat / gs}, 8005);
    Array w2 = rand_u32({E, K_lat, (N_hid * bits) / 32}, 8007);
    Array s2 = rand_sb({E, K_lat, N_hid / gs}, 8009);
    Array b2 = rand_sb({E, K_lat, N_hid / gs}, 8011);
    mx::eval({w1, s1, b1, w2, s2, b2});

    for (int rows : {1, 2, 4, 8, 16}) {
        Array z = make_bf16({rows, K_lat}, rng, 0.4f);
        Array ids = make_route_ids(rows, topk, E, rng);
        Array rw = make_route_weights(rows, topk, rng);
        Array got = nemochonk_moe_affine(z, w1, s1, b1, w2, s2, b2, ids, rw, bits, gs, 16.0f);
        Array ref = nemochonk_moe_affine_ref(z, w1, s1, b1, w2, s2, b2, ids, rw, bits, gs, 16.0f);
        require_exact_bits(got, ref, "moe_oq3e_R" + std::to_string(rows));
    }
    std::puts("PASS [moe_oq3e_affine_backend]: 512 experts 3-bit gs=64 rows in {1,2,4,8,16} 0-ULP");
}

vf::TrellisLinearEntry make_trellis_t3_bank(
    int num_experts, int n, int k, int rot_in, bool shared_isign, bool grouped_words, uint64_t seed) {
    constexpr auto code = vf::TrellisCode::T3;
    const int words_per_tile = static_cast<int>(code);
    const int tiles_n = n / 16;
    const int tiles_k = k / 16;
    const int words_per_expert = tiles_n * tiles_k * words_per_tile;

    auto lo = mx::random::randint(0, 65536, {num_experts, words_per_expert}, mx::uint32, mx::random::key(seed));
    auto hi = mx::random::randint(0, 65536, {num_experts, words_per_expert}, mx::uint32, mx::random::key(seed + 1u));
    Array words = mx::contiguous(mx::bitwise_or(lo, mx::left_shift(hi, Array(16u, mx::uint32))));

    Array rscale = mx::contiguous(mx::random::uniform(
        Array(0.0005f), Array(0.002f), {num_experts, n}, mx::float32, mx::random::key(seed + 2u)));

    mx::Shape isign_shape = shared_isign ? mx::Shape{k / 32} : mx::Shape{num_experts, k / 32};
    auto ilo = mx::random::randint(0, 65536, isign_shape, mx::uint32, mx::random::key(seed + 3u));
    auto ihi = mx::random::randint(0, 65536, isign_shape, mx::uint32, mx::random::key(seed + 4u));
    Array isign = mx::contiguous(mx::bitwise_or(ilo, mx::left_shift(ihi, Array(16u, mx::uint32))));

    auto olo = mx::random::randint(0, 65536, {num_experts, n / 32}, mx::uint32, mx::random::key(seed + 5u));
    auto ohi = mx::random::randint(0, 65536, {num_experts, n / 32}, mx::uint32, mx::random::key(seed + 6u));
    Array osign = mx::contiguous(mx::bitwise_or(olo, mx::left_shift(ohi, Array(16u, mx::uint32))));

    mx::eval({words, rscale, isign, osign});
    return vf::TrellisLinearEntry{
        code, n, k, rot_in,
        std::move(words), std::move(rscale), std::move(isign), std::move(osign),
        mx::zeros({0}, mx::uint32), grouped_words};
}

void test_moe_oq3h_trellis_backend() {
    std::mt19937 rng(6104);
    const int E = 512;
    const int K_lat = 768;
    const int N_hid = 4096;
    const int topk = 10;

    for (bool grouped : {false, true}) {
        TrellisMoe2MatBank bank{
            make_trellis_t3_bank(E, N_hid, K_lat, 256, true, grouped, grouped ? 9201 : 9001),
            make_trellis_t3_bank(E, K_lat, N_hid, 256, false, grouped, grouped ? 9301 : 9101),
            E,
            true,
        };

        // Empty batch guard.
        Array z0 = mx::zeros({0, K_lat}, mx::bfloat16);
        Array ids0 = mx::zeros({0, topk}, mx::uint32);
        Array rw0 = mx::zeros({0, topk}, mx::float32);
        Array out0 = nemochonk_moe_trellis(bank, z0, ids0, rw0, 16.0f);
        require(out0.shape() == mx::Shape({0, K_lat}), "trellis empty batch shape");

        for (int rows : {1, 2, 4, 8, 16}) {
            Array z = make_bf16({rows, K_lat}, rng, 0.4f);
            Array ids = make_route_ids(rows, topk, E, rng);
            Array rw = make_route_weights(rows, topk, rng);
            Array got = nemochonk_moe_trellis(bank, z, ids, rw, 16.0f);
            Array ref = nemochonk_moe_trellis_ref(bank, z, ids, rw, 16.0f);
            require_exact_bits(got, ref,
                               std::string("moe_oq3h_T3_") + (grouped ? "grouped" : "plain") +
                                   "_R" + std::to_string(rows));
        }
    }
    std::puts("PASS [moe_oq3h_trellis_backend]: 512 experts T3 ROT=256 grouped={false,true} rows in {0,1,2,4,8,16} 0-ULP");
}

void test_dense_clamped_relu2_ffn() {
    std::mt19937 rng(6105);
    const int rows = 4;
    const int D = 512;
    const int H = 1024;
    Array x = make_bf16({rows, D}, rng, 0.4f);
    Array w1 = make_bf16({H, D}, rng, 0.1f);
    Array w2 = make_bf16({D, H}, rng, 0.1f);

    Array got_bf16 = nemochonk_dense_clamped_relu2_ffn(x, w1, w2, 16.0f);
    Array ref_h = mx::matmul(x, mx::transpose(w1));
    Array ref_act = vf_nemochonk_clamped_relu2_metal(ref_h, 16.0f, mx::bfloat16);
    Array ref_bf16 = mx::matmul(ref_act, mx::transpose(w2));
    require_exact_bits(got_bf16, ref_bf16, "dense_ffn_bf16");

    // MXFP8 path.
    auto q1 = mx::quantize(w1, 32, 8, "mxfp8");
    auto q2 = mx::quantize(w2, 32, 8, "mxfp8");
    Array got_fp8 = nemochonk_dense_clamped_relu2_ffn(x, q1[0], q2[0], 16.0f, &q1[1], &q2[1]);
    Array h_fp8 = mx::quantized_matmul(x, q1[0], q1[1], std::nullopt, true, 32, 8, "mxfp8");
    Array a_fp8 = vf_nemochonk_clamped_relu2_metal(h_fp8, 16.0f, mx::bfloat16);
    Array ref_fp8 = mx::quantized_matmul(a_fp8, q2[0], q2[1], std::nullopt, true, 32, 8, "mxfp8");
    require_exact_bits(got_fp8, ref_fp8, "dense_ffn_mxfp8");
    std::puts("PASS [dense_clamped_relu2_ffn]: BF16 and MXFP8 paths 0-ULP");
}

void test_wide_residual_fusion() {
    std::mt19937 rng(6106);

    for (int dim : {3072, 5632}) {
        // Test broadcast initialization.
        Array emb = make_bf16({4, dim}, rng, 0.8f);
        Array s_init = wide_residual_init_broadcast(emb);
        require(s_init.shape() == mx::Shape({4, 3, dim}), "wide_residual_init_broadcast shape");
        for (int r = 0; r < 3; ++r) {
            Array sl = mx::squeeze(mx::slice(s_init, {0, r, 0}, {4, r + 1, dim}), 1);
            require_exact_bits(sl, emb, "wide_res_init_stream_" + std::to_string(r));
        }

        // Test extreme logits [-41.0, 0.0, +16.75] and moderate logits across rows in {1, 4, 16}.
        const std::array<float, 3> extreme_a = {-41.0f, 0.0f, 16.75f};
        const std::array<float, 3> extreme_b = {16.75f, -41.0f, 1.25f};
        const std::array<float, 3> extreme_ret = {-41.0f, 16.75f, 0.5f};
        const std::array<float, 3> extreme_wr = {16.75f, -41.0f, -0.75f};

        Array ra(extreme_a.data(), {3}, mx::float32);
        Array rb(extreme_b.data(), {3}, mx::float32);
        Array ret(extreme_ret.data(), {3}, mx::float32);
        Array wr(extreme_wr.data(), {3}, mx::float32);
        Array na = make_bf16({dim}, rng, 1.1f);
        Array nb = make_bf16({dim}, rng, 1.1f);

        // Empty batch guards on WideResidual entry points.
        {
            Array s0 = mx::zeros({0, 3, dim}, mx::bfloat16);
            Array y0 = mx::zeros({0, dim}, mx::bfloat16);
            auto [da0, db0] = vf_nemochonk_wide_res_dual_read_norm(s0, ra, na, rb, nb);
            auto [ws0, wx0] = vf_nemochonk_wide_res_write_then_read_norm(s0, y0, ret, wr, rb, nb);
            require(da0.shape() == mx::Shape({0, dim}) && db0.shape() == mx::Shape({0, dim}) &&
                    ws0.shape() == mx::Shape({0, 3, dim}) && wx0.shape() == mx::Shape({0, dim}),
                    "wide_residual empty batch shapes");
        }

        for (int rows : {1, 4, 16}) {
            Array streams = make_bf16({rows, 3, dim}, rng, 1.2f);
            Array delta_y = make_bf16({rows, dim}, rng, 0.9f);

            // 1. Dual read + norm fusion matches two separate read_norm calls bit-for-bit (0-ULP).
            auto [xa_fused, xb_fused] = vf_nemochonk_wide_res_dual_read_norm(streams, ra, na, rb, nb);
            Array xa_sep = vf_nemochonk_wide_res_read_norm(streams, ra, na);
            Array xb_sep = vf_nemochonk_wide_res_read_norm(streams, rb, nb);
            require_exact_bits(xa_fused, xa_sep, "wr_dual_a_D" + std::to_string(dim) + "_R" + std::to_string(rows));
            require_exact_bits(xb_fused, xb_sep, "wr_dual_b_D" + std::to_string(dim) + "_R" + std::to_string(rows));

            // Cross-check against CPU FP32 reference.
            Array xa_cpu = wide_res_read_norm_ref(streams, ra, na);
            Array diff_a = mx::max(mx::abs(mx::astype(xa_fused, mx::float32) - mx::astype(xa_cpu, mx::float32)));
            mx::eval(diff_a);
            require(diff_a.item<float>() < 2e-2f, "wr_dual_a cpu ref parity");

            // 2. Write-then-read-norm fusion matches separate write + read_norm bit-for-bit (0-ULP).
            auto [s_fused, x_fused] = vf_nemochonk_wide_res_write_then_read_norm(
                streams, delta_y, ret, wr, rb, nb);
            Array s_sep = vf_nemochonk_wide_res_write(streams, delta_y, ret, wr);
            Array s_cpu = wide_res_write_ref(streams, delta_y, ret, wr);
            Array x_sep = vf_nemochonk_wide_res_read_norm(s_sep, rb, nb);
            require_exact_bits(s_fused, s_sep, "wr_wtr_s_D" + std::to_string(dim) + "_R" + std::to_string(rows));
            require_exact_bits(s_fused, s_cpu, "wr_wtr_s_cpu_D" + std::to_string(dim) + "_R" + std::to_string(rows));
            require_exact_bits(x_fused, x_sep, "wr_wtr_x_D" + std::to_string(dim) + "_R" + std::to_string(rows));
        }

        // Verify analytic formula: retention = 1 - max_forget * sigmoid(-r) and write_scale = 2 * sigmoid(w).
        {
            const std::array<float, 3> r_vals = {-41.0f, 0.0f, 16.75f};
            const std::array<float, 3> w_vals = {16.75f, 0.0f, -41.0f};
            const float mf = 0.2f;
            Array s_one = mx::ones({1, 3, dim}, mx::bfloat16);
            Array y_one = mx::ones({1, dim}, mx::bfloat16);
            Array r_arr(r_vals.data(), {3}, mx::float32);
            Array w_arr(w_vals.data(), {3}, mx::float32);
            Array out_sep = vf_nemochonk_wide_res_write(s_one, y_one, r_arr, w_arr, mf);
            Array out_cpu = wide_res_write_ref(s_one, y_one, r_arr, w_arr, mf);
            auto [out_fused, _] = vf_nemochonk_wide_res_write_then_read_norm(
                s_one, y_one, r_arr, w_arr, rb, nb, mf);
            require_exact_bits(out_sep, out_cpu, "wr_formula_sep_vs_cpu_D" + std::to_string(dim));
            require_exact_bits(out_fused, out_cpu, "wr_formula_fused_vs_cpu_D" + std::to_string(dim));
            Array out_f32 = mx::contiguous(mx::astype(out_sep, mx::float32));
            mx::eval(out_f32);
            const float* p = out_f32.data<float>();
            const std::array<float, 3> expected = {
                static_cast<float>(mx::bfloat16_t((1.0f - mf * host_sigmoid_f32(-r_vals[0])) + 2.0f * host_sigmoid_f32(w_vals[0]))),
                static_cast<float>(mx::bfloat16_t((1.0f - mf * host_sigmoid_f32(-r_vals[1])) + 2.0f * host_sigmoid_f32(w_vals[1]))),
                static_cast<float>(mx::bfloat16_t((1.0f - mf * host_sigmoid_f32(-r_vals[2])) + 2.0f * host_sigmoid_f32(w_vals[2]))),
            };
            for (int st = 0; st < 3; ++st) {
                require(p[static_cast<size_t>(st) * static_cast<size_t>(dim)] == expected[static_cast<size_t>(st)],
                        "wide_residual write formula mismatch on stream " + std::to_string(st));
            }
        }
    }
    std::puts("PASS [wide_residual_fusion]: D in {3072,5632}, extreme logits [-41,+16.75], dual-read & write-then-read 0-ULP");
}

void test_trellis_w2_1d_isign_rejected_and_multirow_collision_zero_ulp() {
    std::mt19937 rng(6107);

    // 1. 1D shared isign must be rejected by vf_nemochonk_trellis_rotate_clamped_relu2_256.
    {
        const int k = 512;
        const int total_routes = 4;
        Array h1 = make_bf16({total_routes, k}, rng, 0.5f);
        Array bad_isign_1d = mx::zeros({k / 32}, mx::uint32);
        const std::array<uint32_t, 4> exp_host = {0u, 1u, 2u, 3u};
        Array experts(exp_host.data(), {total_routes}, mx::uint32);
        bool rejected = false;
        try {
            (void)vf_nemochonk_trellis_rotate_clamped_relu2_256(h1, bad_isign_1d, experts, k / 32);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected, "1D isign must throw std::invalid_argument in trellis rotate");
    }

    // 2. Full route collision across rows=4 must match rows=1 at 0-ULP for MXFP4, Affine, and Trellis.
    const int E = 32;
    const int K_lat = 768;
    const int N_hid = 1024;
    const int topk = 10;
    const int rows = 4;

    Array z4 = make_bf16({rows, K_lat}, rng, 0.4f);
    Array base_ids = make_route_ids(1, topk, E, rng);
    Array ids4 = mx::contiguous(mx::tile(base_ids, {rows, 1}));
    Array rw4 = make_route_weights(rows, topk, rng);

    auto rand_u32 = [&](const mx::Shape& s, uint64_t seed) {
        auto lo = mx::random::randint(0, 65536, s, mx::uint32, mx::random::key(seed));
        auto hi = mx::random::randint(0, 65536, s, mx::uint32, mx::random::key(seed + 1u));
        return mx::contiguous(mx::bitwise_or(lo, mx::left_shift(hi, Array(16u, mx::uint32))));
    };
    auto rand_e8m0 = [&](const mx::Shape& s, uint64_t seed) {
        return mx::contiguous(mx::astype(
            mx::random::randint(120, 128, s, mx::int32, mx::random::key(seed)), mx::uint8));
    };
    auto rand_sb = [&](const mx::Shape& s, uint64_t seed) {
        return mx::contiguous(mx::astype(
            mx::random::normal(s, mx::float32, 0.0f, 0.04f, mx::random::key(seed)), mx::bfloat16));
    };

    // MXFP4 full collision.
    {
        Array w1 = rand_u32({E, N_hid, K_lat / 8}, 9501);
        Array s1 = rand_e8m0({E, N_hid, K_lat / 32}, 9503);
        Array w2 = rand_u32({E, K_lat, N_hid / 8}, 9505);
        Array s2 = rand_e8m0({E, K_lat, N_hid / 32}, 9507);
        Array bat = nemochonk_moe_mxfp4(z4, w1, s1, w2, s2, ids4, rw4, 16.0f);
        for (int r = 0; r < rows; ++r) {
            Array ref = nemochonk_moe_mxfp4(
                mx::slice(z4, {r, 0}, {r + 1, K_lat}), w1, s1, w2, s2,
                mx::slice(ids4, {r, 0}, {r + 1, topk}),
                mx::slice(rw4, {r, 0}, {r + 1, topk}), 16.0f);
            require_exact_bits(mx::slice(bat, {r, 0}, {r + 1, K_lat}), ref,
                               "collision_mxfp4_r" + std::to_string(r));
        }
    }

    // Affine full collision.
    {
        const int bits = 3;
        const int gs = 64;
        Array w1 = rand_u32({E, N_hid, (K_lat * bits) / 32}, 9601);
        Array s1 = rand_sb({E, N_hid, K_lat / gs}, 9603);
        Array b1 = rand_sb({E, N_hid, K_lat / gs}, 9605);
        Array w2 = rand_u32({E, K_lat, (N_hid * bits) / 32}, 9607);
        Array s2 = rand_sb({E, K_lat, N_hid / gs}, 9609);
        Array b2 = rand_sb({E, K_lat, N_hid / gs}, 9611);
        Array bat = nemochonk_moe_affine(z4, w1, s1, b1, w2, s2, b2, ids4, rw4, bits, gs, 16.0f);
        for (int r = 0; r < rows; ++r) {
            Array ref = nemochonk_moe_affine(
                mx::slice(z4, {r, 0}, {r + 1, K_lat}), w1, s1, b1, w2, s2, b2,
                mx::slice(ids4, {r, 0}, {r + 1, topk}),
                mx::slice(rw4, {r, 0}, {r + 1, topk}), bits, gs, 16.0f);
            require_exact_bits(mx::slice(bat, {r, 0}, {r + 1, K_lat}), ref,
                               "collision_affine_r" + std::to_string(r));
        }
    }

    // Trellis full collision.
    for (bool grouped : {false, true}) {
        TrellisMoe2MatBank bank{
            make_trellis_t3_bank(E, N_hid, K_lat, 256, true, grouped, grouped ? 9751 : 9701),
            make_trellis_t3_bank(E, K_lat, N_hid, 256, false, grouped, grouped ? 9771 : 9721),
            E,
            true,
        };
        Array bat = nemochonk_moe_trellis(bank, z4, ids4, rw4, 16.0f);
        for (int r = 0; r < rows; ++r) {
            Array ref = nemochonk_moe_trellis(
                bank,
                mx::slice(z4, {r, 0}, {r + 1, K_lat}),
                mx::slice(ids4, {r, 0}, {r + 1, topk}),
                mx::slice(rw4, {r, 0}, {r + 1, topk}), 16.0f);
            require_exact_bits(mx::slice(bat, {r, 0}, {r + 1, K_lat}), ref,
                               std::string("collision_trellis_") + (grouped ? "grouped" : "plain") +
                                   "_r" + std::to_string(r));
        }
    }

    std::puts("PASS [trellis_w2_1d_isign_rejected_and_multirow_collision_zero_ulp]: 1D isign rejected + MXFP4/Affine/Trellis collision 0-ULP");
}

void test_rms_norm_and_weighted_reduce_norm_zero_ulp() {
    std::mt19937 rng(6108);
    auto stock_rms_norm = [](const Array& x, const Array& weight, float eps) {
        Array xf = mx::astype(x, mx::float32);
        Array wf = mx::astype(weight, mx::float32);
        Array inv = mx::rsqrt(mx::mean(mx::square(xf), -1, true) + Array(eps));
        return mx::astype((xf * inv) * wf, mx::bfloat16);
    };

    for (int dim : {256, 512, 768, 1536}) {
        Array nw = make_bf16({dim}, rng, 0.25f) + Array(1.0f, mx::bfloat16);
        for (int rows : {0, 1, 4}) {
            Array x = make_bf16({rows, dim}, rng, 0.6f);
            Array got_norm = vf_nemochonk_rms_norm_bf16(x, nw, 1e-5f);
            if (rows == 0) {
                require(got_norm.shape() == mx::Shape({0, dim}), "rms_norm empty batch shape");
                continue;
            }
            Array ref_norm = stock_rms_norm(x, nw, 1e-5f);
            require_exact_bits(got_norm, ref_norm, "rms_norm_D" + std::to_string(dim) + "_R" + std::to_string(rows));
        }

        const int topk = 10;
        Array y4 = make_bf16({4, topk, dim}, rng, 0.5f);
        Array rw4 = make_route_weights(4, topk, rng);
        for (bool already_weighted : {false, true}) {
            Array fused4 = vf_nemochonk_moe_weighted_reduce_norm(y4, rw4, nw, 1e-5f, already_weighted);
            Array red4 = vf_nemochonk_moe_weighted_reduce(y4, rw4, already_weighted);
            Array ref4 = stock_rms_norm(red4, nw, 1e-5f);
            const std::string tag = "wrn_D" + std::to_string(dim) + (already_weighted ? "_aw" : "_rw");
            require_exact_bits(fused4, ref4, tag + "_W4_vs_unfused");

            for (int r = 0; r < 4; ++r) {
                Array y1 = mx::contiguous(mx::slice(y4, {r, 0, 0}, {r + 1, topk, dim}));
                Array rw1 = mx::contiguous(mx::slice(rw4, {r, 0}, {r + 1, topk}));
                Array fused1 = vf_nemochonk_moe_weighted_reduce_norm(y1, rw1, nw, 1e-5f, already_weighted);
                require_exact_bits(mx::slice(fused4, {r, 0}, {r + 1, dim}), fused1,
                                   tag + "_W4_vs_W1_r" + std::to_string(r));
            }
        }
    }
    std::puts("PASS [rms_norm_and_weighted_reduce_norm_zero_ulp]: dim in {256,512,768,1536} W=1==W=4 vs unfused 0-ULP");
}

void test_moe_single_row_and_fused_norm_zero_ulp() {
    std::mt19937 rng(6109);
    const int E = 64;
    const int K_lat = 768;
    const int N_hid = 1024;
    const int topk = 10;

    auto rand_u32 = [&](const mx::Shape& s, uint64_t seed) {
        auto lo = mx::random::randint(0, 65536, s, mx::uint32, mx::random::key(seed));
        auto hi = mx::random::randint(0, 65536, s, mx::uint32, mx::random::key(seed + 1u));
        return mx::contiguous(mx::bitwise_or(lo, mx::left_shift(hi, Array(16u, mx::uint32))));
    };
    auto rand_e8m0 = [&](const mx::Shape& s, uint64_t seed) {
        return mx::contiguous(mx::astype(
            mx::random::randint(120, 128, s, mx::int32, mx::random::key(seed)), mx::uint8));
    };
    auto rand_sb = [&](const mx::Shape& s, uint64_t seed) {
        return mx::contiguous(mx::astype(
            mx::random::normal(s, mx::float32, 0.0f, 0.04f, mx::random::key(seed)), mx::bfloat16));
    };

    Array nw = make_bf16({K_lat}, rng, 0.25f) + Array(1.0f, mx::bfloat16);
    Array z1 = make_bf16({1, K_lat}, rng, 0.4f);
    Array ids1 = make_route_ids(1, topk, E, rng);
    Array flat_ids = mx::contiguous(mx::reshape(ids1, {-1}));
    Array rw1 = make_route_weights(1, topk, rng);

    // MXFP4 single-row bypass vs union_compact plus fused routed_expert_norm.
    {
        Array w1 = rand_u32({E, N_hid, K_lat / 8}, 9801);
        Array s1 = rand_e8m0({E, N_hid, K_lat / 32}, 9803);
        Array w2 = rand_u32({E, K_lat, N_hid / 8}, 9805);
        Array s2 = rand_e8m0({E, K_lat, N_hid / 32}, 9807);
        auto table = vf::dsv41::moe_fused::expert_union_compact(flat_ids, E);
        Array act_u = vf_nemochonk_moe_w1_clamped_relu2_mxfp4_union_compact(z1, w1, s1, table, 1, topk, 16.0f);
        Array ref_u = vf_nemochonk_moe_w2_mxfp4_union_compact(act_u, w2, s2, rw1, table);
        Array ref_un = nemochonk_rms_norm_bf16(ref_u, nw, 1e-5f);
        Array got_sr = nemochonk_moe_mxfp4(z1, w1, s1, w2, s2, ids1, rw1, 16.0f);
        Array got_srn = nemochonk_moe_mxfp4(z1, w1, s1, w2, s2, ids1, rw1, 16.0f, &nw, 1e-5f);
        require_exact_bits(got_sr, ref_u, "mxfp4_single_row_vs_union");
        require_exact_bits(got_srn, ref_un, "mxfp4_single_row_fused_norm");
    }

    // Affine single-row bypass vs union_compact plus fused routed_expert_norm.
    {
        const int bits = 3;
        const int gs = 64;
        Array w1 = rand_u32({E, N_hid, (K_lat * bits) / 32}, 9811);
        Array s1 = rand_sb({E, N_hid, K_lat / gs}, 9813);
        Array b1 = rand_sb({E, N_hid, K_lat / gs}, 9815);
        Array w2 = rand_u32({E, K_lat, (N_hid * bits) / 32}, 9817);
        Array s2 = rand_sb({E, K_lat, N_hid / gs}, 9819);
        Array b2 = rand_sb({E, K_lat, N_hid / gs}, 9821);
        auto table = vf::dsv41::moe_fused::expert_union_compact(flat_ids, E);
        Array act_u = vf_nemochonk_moe_w1_clamped_relu2_affine_union_compact(
            z1, w1, s1, b1, table, 1, topk, bits, gs, 16.0f);
        Array ref_u = vf_nemochonk_moe_w2_affine_union_compact(act_u, w2, s2, b2, rw1, table, bits, gs);
        Array ref_un = nemochonk_rms_norm_bf16(ref_u, nw, 1e-5f);
        Array got_sr = nemochonk_moe_affine(z1, w1, s1, b1, w2, s2, b2, ids1, rw1, bits, gs, 16.0f);
        Array got_srn = nemochonk_moe_affine(z1, w1, s1, b1, w2, s2, b2, ids1, rw1, bits, gs, 16.0f, &nw, 1e-5f);
        require_exact_bits(got_sr, ref_u, "affine_single_row_vs_union");
        require_exact_bits(got_srn, ref_un, "affine_single_row_fused_norm");
    }

    // Trellis fused routed_expert_norm parity across W=1 and W=4.
    {
        TrellisMoe2MatBank bank{
            make_trellis_t3_bank(E, N_hid, K_lat, 256, true, true, 9831),
            make_trellis_t3_bank(E, K_lat, N_hid, 256, false, true, 9841),
            E,
            true,
        };
        for (int rows : {1, 4}) {
            Array z = make_bf16({rows, K_lat}, rng, 0.4f);
            Array ids = make_route_ids(rows, topk, E, rng);
            Array rw = make_route_weights(rows, topk, rng);
            Array ref_un = nemochonk_rms_norm_bf16(nemochonk_moe_trellis(bank, z, ids, rw, 16.0f), nw, 1e-5f);
            Array got_fn = nemochonk_moe_trellis(bank, z, ids, rw, 16.0f, &nw, 1e-5f);
            require_exact_bits(got_fn, ref_un, "trellis_fused_norm_R" + std::to_string(rows));
        }
    }
    std::puts("PASS [moe_single_row_and_fused_norm_zero_ulp]: MXFP4/Affine single_row + Trellis fused norm 0-ULP");
}

struct ScopedEnvOverride {
    std::string key;
    std::optional<std::string> prev;

    ScopedEnvOverride(const char* name, const char* value) : key(name) {
        if (const char* cur = std::getenv(name)) {
            prev = std::string(cur);
        }
        setenv(name, value, 1);
    }

    ~ScopedEnvOverride() {
        if (prev.has_value()) {
            setenv(key.c_str(), prev->c_str(), 1);
        } else {
            unsetenv(key.c_str());
        }
    }
};

void test_trellis_folded_five_wave_zero_ulp_and_fallback() {
    if (mx::default_device() != mx::Device::gpu || !mx::metal::is_nax_available()) {
        std::puts("SKIP [trellis_folded_five_wave_zero_ulp_and_fallback]: NAX unavailable");
        return;
    }

    std::mt19937 rng(6110);
    const int E = 64;
    const int dim = 512;
    const int k_lat = 768;
    const int n_exp = 1024;
    const int sh_hid = 512;
    const int topk = 8;

    auto rand_u32 = [&](const mx::Shape& s, uint64_t seed) {
        auto lo = mx::random::randint(0, 65536, s, mx::uint32, mx::random::key(seed));
        auto hi = mx::random::randint(0, 65536, s, mx::uint32, mx::random::key(seed + 1u));
        return mx::contiguous(mx::bitwise_or(lo, mx::left_shift(hi, Array(16u, mx::uint32))));
    };
    auto rand_e8m0 = [&](const mx::Shape& s, uint64_t seed) {
        return mx::contiguous(mx::astype(
            mx::random::randint(120, 128, s, mx::int32, mx::random::key(seed)), mx::uint8));
    };

    Array sh_w1_w = rand_u32({sh_hid, dim / 4}, 9901);
    Array sh_w1_sc = rand_e8m0({sh_hid, dim / 32}, 9903);
    Array sh_w2_w = rand_u32({dim, sh_hid / 4}, 9905);
    Array sh_w2_sc = rand_e8m0({dim, sh_hid / 32}, 9907);
    Array nw = make_bf16({k_lat}, rng, 0.25f) + Array(1.0f, mx::bfloat16);

    for (bool shared_w1_isign : {true, false}) {
        for (bool grouped : {true, false}) {
            TrellisMoe2MatBank bank{
                make_trellis_t3_bank(E, n_exp, k_lat, 256, shared_w1_isign, grouped,
                                     9911 + (shared_w1_isign ? 0 : 100) + (grouped ? 10 : 0)),
                make_trellis_t3_bank(E, k_lat, n_exp, 256, false, grouped,
                                     9921 + (shared_w1_isign ? 0 : 100) + (grouped ? 10 : 0)),
                E,
                shared_w1_isign,
            };

            for (bool has_norm : {true, false}) {
                for (int rows : {1, 2, 4, 8, 16}) {
                    Array x_ffn = make_bf16({rows, dim}, rng, 0.4f);
                    Array z_lat = make_bf16({rows, k_lat}, rng, 0.4f);
                    Array ids = make_route_ids(rows, topk, E, rng);
                    Array rw = make_route_weights(rows, topk, rng);
                    const Array* norm_ptr = has_norm ? &nw : nullptr;

                    const uint64_t calls_before = trellis_folded_calls;
                    auto folded = try_forward_nemochonk_trellis_folded(
                        bank, sh_w1_w, sh_w1_sc, sh_w2_w, sh_w2_sc,
                        x_ffn, z_lat, ids, rw, 16.0f, norm_ptr, 1e-5f);
                    require(folded.has_value() && folded->size() == 2,
                            "folded trellis path must activate for eligible shapes");
                    require(trellis_folded_calls == calls_before + 1,
                            "trellis_folded_calls must increment");
                    require(vf::is_known_row_contiguous((*folded)[0]),
                            "folded routed output must be known row contiguous");
                    require(vf::is_known_row_contiguous((*folded)[1]),
                            "folded shared output must be known row contiguous");

                    Array ref_routed = nemochonk_moe_trellis(bank, z_lat, ids, rw, 16.0f, norm_ptr, 1e-5f);
                    Array ref_shared = nemochonk_dense_clamped_relu2_ffn(
                        x_ffn, sh_w1_w, sh_w2_w, 16.0f, &sh_w1_sc, &sh_w2_sc);

                    const std::string tag =
                        "folded_sx" + std::to_string(shared_w1_isign ? 1 : 0) +
                        "_g" + std::to_string(grouped ? 1 : 0) +
                        "_nm" + std::to_string(has_norm ? 1 : 0) +
                        "_W" + std::to_string(rows);
                    require_exact_bits((*folded)[0], ref_routed, tag + "_routed");
                    require_exact_bits((*folded)[1], ref_shared, tag + "_shared");
                }
            }
        }
    }

    // Verify VESPERFORGE_NEMOCHONK_TRELLIS_FOLD=0 disables the folded path cleanly.
    {
        TrellisMoe2MatBank bank{
            make_trellis_t3_bank(E, n_exp, k_lat, 256, true, true, 9981),
            make_trellis_t3_bank(E, k_lat, n_exp, 256, false, true, 9991),
            E,
            true,
        };
        Array x_ffn = make_bf16({4, dim}, rng, 0.4f);
        Array z_lat = make_bf16({4, k_lat}, rng, 0.4f);
        Array ids = make_route_ids(4, topk, E, rng);
        Array rw = make_route_weights(4, topk, rng);

        ScopedEnvOverride disable_fold("VESPERFORGE_NEMOCHONK_TRELLIS_FOLD", "0");
        require(!trellis_fold_enabled(), "env=0 must disable trellis_fold_enabled");
        auto fallback = try_forward_nemochonk_trellis_folded(
            bank, sh_w1_w, sh_w1_sc, sh_w2_w, sh_w2_sc,
            x_ffn, z_lat, ids, rw, 16.0f, &nw, 1e-5f);
        require(!fallback.has_value(), "env=0 must return nullopt");
    }
    require(trellis_fold_enabled(), "RAII restore must re-enable trellis_fold_enabled");

    std::puts("PASS [trellis_folded_five_wave_zero_ulp_and_fallback]: W=1/2/4/8/16 has_norm/shared_w1_isign/grouped 0-ULP + env=0 fallback");
}

}  // namespace

int main() {
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    test_router_512_to_10_and_glm_regression();
    test_clamped_relu2_boundaries();
    test_moe_mxfp4_backend();
    test_moe_oq3e_affine_backend();
    test_moe_oq3h_trellis_backend();
    test_dense_clamped_relu2_ffn();
    test_wide_residual_fusion();
    test_trellis_w2_1d_isign_rejected_and_multirow_collision_zero_ulp();
    test_rms_norm_and_weighted_reduce_norm_zero_ulp();
    test_moe_single_row_and_fused_norm_zero_ulp();
    test_trellis_folded_five_wave_zero_ulp_and_fallback();
    std::puts("ALL native_nemochonk_moe TESTS PASSED");
    return 0;
}
