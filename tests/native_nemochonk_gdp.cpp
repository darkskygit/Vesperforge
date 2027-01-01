// Offline 0-ULP parity, reverse-gate counter-proof, and chunk associativity
// tests for the GDP 3-Householder Metal operator.
//
// Standalone build and run command (macOS Apple silicon, MLX_ROOT set):
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native \
//     -isystem "$MLX_ROOT/include" -isystem "$MLX_ROOT/include/metal_cpp" \
//     tests/native_nemochonk_gdp.cpp \
//     -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o /tmp/native_nemochonk_gdp
//   /tmp/native_nemochonk_gdp

#include "nemochonk_gdp.hpp"

#include <mlx/config.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace mx = mlx::core;
using namespace vf::nemochonk::gdp;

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

bool all_finite(const Array& a) {
    Array ok = mx::all(mx::isfinite(mx::astype(a, mx::float32)));
    mx::eval(ok);
    return ok.item<bool>();
}

struct DiffStats {
    size_t diff_bits = 0;
    int max_ulp = 0;
    float max_abs = 0.0f;
};

DiffStats compare_bf16(const Array& a_in, const Array& b_in) {
    Array a = mx::contiguous(mx::astype(a_in, mx::bfloat16));
    Array b = mx::contiguous(mx::astype(b_in, mx::bfloat16));
    mx::eval({a, b});
    require(a.shape() == b.shape(), "bf16 shape mismatch");
    const auto* pa = reinterpret_cast<const uint16_t*>(a.data<mx::bfloat16_t>());
    const auto* pb = reinterpret_cast<const uint16_t*>(b.data<mx::bfloat16_t>());
    DiffStats st;
    for (size_t i = 0; i < a.size(); ++i) {
        const float fa = static_cast<float>(a.data<mx::bfloat16_t>()[i]);
        const float fb = static_cast<float>(b.data<mx::bfloat16_t>()[i]);
        st.max_abs = std::max(st.max_abs, std::fabs(fa - fb));
        if (pa[i] != pb[i]) {
            ++st.diff_bits;
            const int ulp = static_cast<int>(pa[i] > pb[i] ? (pa[i] - pb[i]) : (pb[i] - pa[i]));
            st.max_ulp = std::max(st.max_ulp, ulp);
        }
    }
    return st;
}

DiffStats compare_f32(const Array& a_in, const Array& b_in) {
    Array a = mx::contiguous(mx::astype(a_in, mx::float32));
    Array b = mx::contiguous(mx::astype(b_in, mx::float32));
    mx::eval({a, b});
    require(a.shape() == b.shape(), "f32 shape mismatch");
    const float* fa = a.data<float>();
    const float* fb = b.data<float>();
    DiffStats st;
    for (size_t i = 0; i < a.size(); ++i) {
        const uint32_t ua = std::bit_cast<uint32_t>(fa[i]);
        const uint32_t ub = std::bit_cast<uint32_t>(fb[i]);
        st.max_abs = std::max(st.max_abs, std::fabs(fa[i] - fb[i]));
        if (ua != ub) {
            ++st.diff_bits;
            const int ulp = static_cast<int>(ua > ub ? (ua - ub) : (ub - ua));
            st.max_ulp = std::max(st.max_ulp, ulp);
        }
    }
    return st;
}

void require_exact_bf16(const Array& a, const Array& b, const std::string& label) {
    const auto st = compare_bf16(a, b);
    if (st.diff_bits != 0) {
        std::fprintf(stderr, "FAIL [%s]: bf16 diff=%zu max_ulp=%d max_abs=%g\n",
                     label.c_str(), st.diff_bits, st.max_ulp, st.max_abs);
        std::exit(1);
    }
}

void require_exact_f32(const Array& a, const Array& b, const std::string& label) {
    const auto st = compare_f32(a, b);
    if (st.diff_bits != 0) {
        std::fprintf(stderr, "FAIL [%s]: f32 diff=%zu max_ulp=%d max_abs=%g\n",
                     label.c_str(), st.diff_bits, st.max_ulp, st.max_abs);
        std::exit(1);
    }
}

struct GdpInputs {
    Array q_raw, k_raw, v_raw, w_decay, w_beta, gate;
    Array conv_q_in, conv_k_in, conv_v_in, state_in;
    Array q_conv_w, k_conv_w, v_conv_w, a_log, dt_bias, o_norm;
};

GdpInputs make_gdp_inputs(int B, int T, int H, std::mt19937& rng) {
    const int q_dim = H * 128;
    const int k_dim = 3 * H * 128;
    const int v_dim = 3 * H * 64;
    const int o_dim = H * 64;
    return {
        make_bf16({B, T, q_dim}, rng, 0.5f),
        make_bf16({B, T, k_dim}, rng, 0.5f),
        make_bf16({B, T, v_dim}, rng, 0.5f),
        make_bf16({B, T, H}, rng, 1.5f),
        make_bf16({B, T, 3 * H}, rng, 1.5f),
        make_bf16({B, T, o_dim}, rng, 2.0f),
        make_bf16({B, q_dim, 3}, rng, 0.4f),
        make_bf16({B, k_dim, 3}, rng, 0.4f),
        make_bf16({B, v_dim, 3}, rng, 0.4f),
        make_f32({B, H, 64, 128}, rng, 0.2f),
        make_bf16({q_dim, 4}, rng, 0.35f),
        make_bf16({k_dim, 4}, rng, 0.35f),
        make_bf16({v_dim, 4}, rng, 0.35f),
        make_f32({H}, rng, 0.3f),
        make_f32({H}, rng, 0.3f),
        make_bf16({o_dim}, rng, 1.2f),
    };
}

void test_gdp_parity_matrix() {
    std::mt19937 rng(4201);

    struct Case {
        const char* name;
        int B;
        int T;
        int H;
        std::optional<float> lower_bound;
        HouseholderAxisOrder order;
        float beta_scale;
        bool extreme_decay;
    };

    require(GdpConfig{}.beta_scale == 1.0f, "GdpConfig default beta_scale must be 1.0f");

    const std::vector<Case> cases = {
        {"nano_b1_t1", 1, 1, 24, std::nullopt, HouseholderAxisOrder::HeadMajor, 1.0f, false},
        {"nano_b1_t2", 1, 2, 24, std::nullopt, HouseholderAxisOrder::HeadMajor, 1.0f, false},
        {"nano_b1_t7", 1, 7, 24, std::nullopt, HouseholderAxisOrder::HeadMajor, 1.0f, false},
        {"nano_b4_t16", 4, 16, 24, std::nullopt, HouseholderAxisOrder::HeadMajor, 1.0f, false},
        {"nano_b1_t64", 1, 64, 24, std::nullopt, HouseholderAxisOrder::HeadMajor, 1.0f, false},
        {"nano_step_major", 2, 7, 24, std::nullopt, HouseholderAxisOrder::StepMajor, 1.0f, false},
        {"nano_beta2", 1, 7, 24, std::nullopt, HouseholderAxisOrder::HeadMajor, 2.0f, false},
        {"flash_b1_t16_lb", 1, 16, 40, -20.0f, HouseholderAxisOrder::HeadMajor, 1.0f, true},
        {"flash_b4_t7_lb", 4, 7, 40, -20.0f, HouseholderAxisOrder::StepMajor, 1.0f, true},
    };

    for (const auto& tc : cases) {
        GdpConfig cfg;
        cfg.num_heads = tc.H;
        cfg.decay_lower_bound = tc.lower_bound;
        cfg.axis_order = tc.order;
        cfg.beta_scale = tc.beta_scale;

        auto in = make_gdp_inputs(tc.B, tc.T, tc.H, rng);
        if (tc.extreme_decay) {
            // Mix extreme negative (-500) and extreme positive (+500) w_decay to stress softplus and -20 clamp.
            std::vector<float> wd(static_cast<size_t>(tc.B) * tc.T * tc.H);
            for (size_t i = 0; i < wd.size(); ++i) {
                wd[i] = (i % 3 == 0) ? -500.0f : ((i % 3 == 1) ? 500.0f : 1.0f);
            }
            in.w_decay = mx::astype(Array(wd.data(), {tc.B, tc.T, tc.H}, mx::float32), mx::bfloat16);
        }

        auto got = gdp_fused_metal(
            in.q_raw, in.k_raw, in.v_raw, in.w_decay, in.w_beta, in.gate,
            in.conv_q_in, in.conv_k_in, in.conv_v_in, in.state_in,
            in.q_conv_w, in.k_conv_w, in.v_conv_w, in.a_log, in.dt_bias, in.o_norm, cfg);

        auto gpu_unfused = gdp_unfused_step_gpu_ref(
            in.q_raw, in.k_raw, in.v_raw, in.w_decay, in.w_beta, in.gate,
            in.conv_q_in, in.conv_k_in, in.conv_v_in, in.state_in,
            in.q_conv_w, in.k_conv_w, in.v_conv_w, in.a_log, in.dt_bias, in.o_norm, cfg);

        auto ref = gdp_reference_fp32(
            in.q_raw, in.k_raw, in.v_raw, in.w_decay, in.w_beta, in.gate,
            in.conv_q_in, in.conv_k_in, in.conv_v_in, in.state_in,
            in.q_conv_w, in.k_conv_w, in.v_conv_w, in.a_log, in.dt_bias, in.o_norm, cfg, true);

        require(all_finite(got.out) && all_finite(got.state_out),
                std::string(tc.name) + " outputs must be finite");

        // Strict 0-ULP fusion parity against unfused step-by-step GPU reference.
        require_exact_bf16(got.out, gpu_unfused.out, std::string(tc.name) + " fused_vs_unfused_out");
        require_exact_f32(got.state_out, gpu_unfused.state_out, std::string(tc.name) + " fused_vs_unfused_state");
        require_exact_bf16(got.conv_q_out, gpu_unfused.conv_q_out, std::string(tc.name) + " conv_q");
        require_exact_bf16(got.conv_k_out, gpu_unfused.conv_k_out, std::string(tc.name) + " conv_k");
        require_exact_bf16(got.conv_v_out, gpu_unfused.conv_v_out, std::string(tc.name) + " conv_v");

        // Independent CPU FP32 oracle verification (libm vs Metal transcendentals).
        const auto st_out = compare_bf16(got.out, ref.out);
        const auto st_state = compare_f32(got.state_out, ref.state_out);
        if ((st_out.max_ulp > 1 && st_out.max_abs > 1e-3f) || st_state.max_abs > 1e-5f) {
            std::fprintf(stderr,
                         "FAIL [%s cpu oracle]: out_diff=%zu(max_ulp=%d,max_abs=%g) state_max_abs=%g\n",
                         tc.name, st_out.diff_bits, st_out.max_ulp, st_out.max_abs, st_state.max_abs);
            std::exit(1);
        }
        require_exact_bf16(got.conv_q_out, ref.conv_q_out, std::string(tc.name) + " cpu_conv_q");
        require_exact_bf16(got.conv_k_out, ref.conv_k_out, std::string(tc.name) + " cpu_conv_k");
        require_exact_bf16(got.conv_v_out, ref.conv_v_out, std::string(tc.name) + " cpu_conv_v");
    }
    std::puts("PASS [gdp_parity_matrix]: Nano/Flash B in {1,4} T in {1,2,7,16,64} + lower_bound -20 0-ULP");
}

void test_reverse_gate_counter_proof() {
    std::mt19937 rng(4202);
    GdpConfig cfg;
    cfg.num_heads = 24;
    auto in = make_gdp_inputs(1, 4, 24, rng);

    auto got = gdp_fused_metal(
        in.q_raw, in.k_raw, in.v_raw, in.w_decay, in.w_beta, in.gate,
        in.conv_q_in, in.conv_k_in, in.conv_v_in, in.state_in,
        in.q_conv_w, in.k_conv_w, in.v_conv_w, in.a_log, in.dt_bias, in.o_norm, cfg);

    auto ref_gpu_reverse = gdp_unfused_step_gpu_ref(
        in.q_raw, in.k_raw, in.v_raw, in.w_decay, in.w_beta, in.gate,
        in.conv_q_in, in.conv_k_in, in.conv_v_in, in.state_in,
        in.q_conv_w, in.k_conv_w, in.v_conv_w, in.a_log, in.dt_bias, in.o_norm, cfg);

    auto ref_reverse = gdp_reference_fp32(
        in.q_raw, in.k_raw, in.v_raw, in.w_decay, in.w_beta, in.gate,
        in.conv_q_in, in.conv_k_in, in.conv_v_in, in.state_in,
        in.q_conv_w, in.k_conv_w, in.v_conv_w, in.a_log, in.dt_bias, in.o_norm, cfg, true);

    auto ref_forward = gdp_reference_fp32(
        in.q_raw, in.k_raw, in.v_raw, in.w_decay, in.w_beta, in.gate,
        in.conv_q_in, in.conv_k_in, in.conv_v_in, in.state_in,
        in.q_conv_w, in.k_conv_w, in.v_conv_w, in.a_log, in.dt_bias, in.o_norm, cfg, false);

    require_exact_bf16(got.out, ref_gpu_reverse.out, "reverse_gate_mamba2_order_gpu");
    const auto rev_cpu = compare_bf16(got.out, ref_reverse.out);
    require(rev_cpu.max_ulp <= 1, "reverse_gate_mamba2_order_cpu");
    const auto fwd_diff = compare_bf16(got.out, ref_forward.out);
    require(fwd_diff.diff_bits > 0 && fwd_diff.max_abs > 1e-2f,
            "reverse-order gate must differ substantially from forward-order gate");
    std::printf("PASS [reverse_gate_counter_proof]: 0-ULP match to RMSNorm(y*SiLU(g))*w, "
                "forward-order diff=%zu max_abs=%.4f\n",
                fwd_diff.diff_bits, fwd_diff.max_abs);
}

void test_chunk_vs_single_step_associativity() {
    std::mt19937 rng(4203);
    GdpConfig cfg;
    cfg.num_heads = 24;
    cfg.decay_lower_bound = -20.0f;
    const int B = 2;
    const int T_chunk = 17;
    const int T_tail = 5;
    const int T_total = T_chunk + T_tail;

    auto in = make_gdp_inputs(B, T_total, cfg.num_heads, rng);

    auto slice_t = [](const Array& a, int t0, int t1) {
        mx::Shape start = {0, t0, 0};
        mx::Shape stop = {a.shape(0), t1, a.shape(2)};
        return mx::contiguous(mx::slice(a, start, stop));
    };

    // Path A: T = 17 chunk followed by 5 single-step decodes.
    auto chunk_out = gdp_fused_metal(
        slice_t(in.q_raw, 0, T_chunk), slice_t(in.k_raw, 0, T_chunk), slice_t(in.v_raw, 0, T_chunk),
        slice_t(in.w_decay, 0, T_chunk), slice_t(in.w_beta, 0, T_chunk), slice_t(in.gate, 0, T_chunk),
        in.conv_q_in, in.conv_k_in, in.conv_v_in, in.state_in,
        in.q_conv_w, in.k_conv_w, in.v_conv_w, in.a_log, in.dt_bias, in.o_norm, cfg);

    std::vector<Array> path_a_outs;
    path_a_outs.push_back(chunk_out.out);
    Array st_a = chunk_out.state_out;
    Array cq_a = chunk_out.conv_q_out;
    Array ck_a = chunk_out.conv_k_out;
    Array cv_a = chunk_out.conv_v_out;

    for (int t = T_chunk; t < T_total; ++t) {
        auto step = gdp_fused_metal(
            slice_t(in.q_raw, t, t + 1), slice_t(in.k_raw, t, t + 1), slice_t(in.v_raw, t, t + 1),
            slice_t(in.w_decay, t, t + 1), slice_t(in.w_beta, t, t + 1), slice_t(in.gate, t, t + 1),
            cq_a, ck_a, cv_a, st_a,
            in.q_conv_w, in.k_conv_w, in.v_conv_w, in.a_log, in.dt_bias, in.o_norm, cfg);
        path_a_outs.push_back(step.out);
        st_a = step.state_out;
        cq_a = step.conv_q_out;
        ck_a = step.conv_k_out;
        cv_a = step.conv_v_out;
    }
    Array out_a = mx::concatenate(path_a_outs, 1);

    // Path B: 22 single-step decodes from start to finish.
    std::vector<Array> path_b_outs;
    Array st_b = in.state_in;
    Array cq_b = in.conv_q_in;
    Array ck_b = in.conv_k_in;
    Array cv_b = in.conv_v_in;
    for (int t = 0; t < T_total; ++t) {
        auto step = gdp_fused_metal(
            slice_t(in.q_raw, t, t + 1), slice_t(in.k_raw, t, t + 1), slice_t(in.v_raw, t, t + 1),
            slice_t(in.w_decay, t, t + 1), slice_t(in.w_beta, t, t + 1), slice_t(in.gate, t, t + 1),
            cq_b, ck_b, cv_b, st_b,
            in.q_conv_w, in.k_conv_w, in.v_conv_w, in.a_log, in.dt_bias, in.o_norm, cfg);
        path_b_outs.push_back(step.out);
        st_b = step.state_out;
        cq_b = step.conv_q_out;
        ck_b = step.conv_k_out;
        cv_b = step.conv_v_out;
    }
    Array out_b = mx::concatenate(path_b_outs, 1);

    require_exact_bf16(out_a, out_b, "chunk_vs_single_out");
    require_exact_f32(st_a, st_b, "chunk_vs_single_state");
    require_exact_bf16(cq_a, cq_b, "chunk_vs_single_conv_q");
    require_exact_bf16(ck_a, ck_b, "chunk_vs_single_conv_k");
    require_exact_bf16(cv_a, cv_b, "chunk_vs_single_conv_v");
    std::puts("PASS [chunk_vs_single_step_associativity]: T=17+5 matches 22xT=1 at 0-ULP on out, state, and conv tails");
}

void test_gdp_decode_batch_w2_to_w4_zero_ulp_and_standalone_state() {
    std::mt19937 rng(4204);
    const int steps = 8;

    for (int W : {2, 3, 4}) {
        for (int H : {4, 24}) {
            for (auto order : {HouseholderAxisOrder::HeadMajor, HouseholderAxisOrder::StepMajor}) {
                for (std::optional<float> lb : {std::optional<float>{}, std::optional<float>{-20.0f}}) {
                    GdpConfig cfg;
                    cfg.num_heads = H;
                    cfg.axis_order = order;
                    cfg.decay_lower_bound = lb;

                    auto in = make_gdp_inputs(W, steps, H, rng);

                    std::vector<Array> ref_s, ref_cq, ref_ck, ref_cv;
                    std::vector<Array> bat_s, bat_cq, bat_ck, bat_cv;
                    ref_s.reserve(static_cast<size_t>(W));
                    ref_cq.reserve(static_cast<size_t>(W));
                    ref_ck.reserve(static_cast<size_t>(W));
                    ref_cv.reserve(static_cast<size_t>(W));
                    bat_s.reserve(static_cast<size_t>(W));
                    bat_cq.reserve(static_cast<size_t>(W));
                    bat_ck.reserve(static_cast<size_t>(W));
                    bat_cv.reserve(static_cast<size_t>(W));

                    const int q_dim = H * 128;
                    const int k_dim = 3 * H * 128;
                    const int v_dim = 3 * H * 64;
                    for (int b = 0; b < W; ++b) {
                        Array s0 = mx::contiguous(mx::slice(in.state_in, {b, 0, 0, 0}, {b + 1, H, 64, 128}));
                        Array cq0 = mx::contiguous(mx::slice(in.conv_q_in, {b, 0, 0}, {b + 1, q_dim, 3}));
                        Array ck0 = mx::contiguous(mx::slice(in.conv_k_in, {b, 0, 0}, {b + 1, k_dim, 3}));
                        Array cv0 = mx::contiguous(mx::slice(in.conv_v_in, {b, 0, 0}, {b + 1, v_dim, 3}));
                        ref_s.push_back(s0);
                        ref_cq.push_back(cq0);
                        ref_ck.push_back(ck0);
                        ref_cv.push_back(cv0);
                        bat_s.push_back(s0);
                        bat_cq.push_back(cq0);
                        bat_ck.push_back(ck0);
                        bat_cv.push_back(cv0);
                    }

                    for (int t = 0; t < steps; ++t) {
                        Array qr = mx::contiguous(mx::slice(in.q_raw, {0, t, 0}, {W, t + 1, q_dim}));
                        Array kr = mx::contiguous(mx::slice(in.k_raw, {0, t, 0}, {W, t + 1, k_dim}));
                        Array vr = mx::contiguous(mx::slice(in.v_raw, {0, t, 0}, {W, t + 1, v_dim}));
                        Array wd = mx::contiguous(mx::slice(in.w_decay, {0, t, 0}, {W, t + 1, H}));
                        Array wb = mx::contiguous(mx::slice(in.w_beta, {0, t, 0}, {W, t + 1, 3 * H}));
                        Array gt = mx::contiguous(mx::slice(in.gate, {0, t, 0}, {W, t + 1, H * 64}));

                        std::array<GdpLaneStatePtrs, 4> ptrs{};
                        for (int b = 0; b < W; ++b) {
                            ptrs[static_cast<size_t>(b)] = {
                                &bat_cq[static_cast<size_t>(b)],
                                &bat_ck[static_cast<size_t>(b)],
                                &bat_cv[static_cast<size_t>(b)],
                                &bat_s[static_cast<size_t>(b)],
                            };
                        }
                        auto got = gdp_decode_batch_metal(
                            qr, kr, vr, wd, wb, gt,
                            std::span<const GdpLaneStatePtrs>(ptrs.data(), static_cast<size_t>(W)),
                            in.q_conv_w, in.k_conv_w, in.v_conv_w,
                            in.a_log, in.dt_bias, in.o_norm, cfg);

                        std::vector<Array> ref_outs;
                        ref_outs.reserve(static_cast<size_t>(W));
                        for (int b = 0; b < W; ++b) {
                            auto single = gdp_fused_metal(
                                mx::slice(qr, {b, 0, 0}, {b + 1, 1, q_dim}),
                                mx::slice(kr, {b, 0, 0}, {b + 1, 1, k_dim}),
                                mx::slice(vr, {b, 0, 0}, {b + 1, 1, v_dim}),
                                mx::slice(wd, {b, 0, 0}, {b + 1, 1, H}),
                                mx::slice(wb, {b, 0, 0}, {b + 1, 1, 3 * H}),
                                mx::slice(gt, {b, 0, 0}, {b + 1, 1, H * 64}),
                                ref_cq[static_cast<size_t>(b)],
                                ref_ck[static_cast<size_t>(b)],
                                ref_cv[static_cast<size_t>(b)],
                                ref_s[static_cast<size_t>(b)],
                                in.q_conv_w, in.k_conv_w, in.v_conv_w,
                                in.a_log, in.dt_bias, in.o_norm, cfg);
                            ref_outs.push_back(std::move(single.out));
                            ref_s[static_cast<size_t>(b)] = std::move(single.state_out);
                            ref_cq[static_cast<size_t>(b)] = std::move(single.conv_q_out);
                            ref_ck[static_cast<size_t>(b)] = std::move(single.conv_k_out);
                            ref_cv[static_cast<size_t>(b)] = std::move(single.conv_v_out);

                            bat_s[static_cast<size_t>(b)] = std::move(got.state_out[static_cast<size_t>(b)]);
                            bat_cq[static_cast<size_t>(b)] = std::move(got.conv_q_out[static_cast<size_t>(b)]);
                            bat_ck[static_cast<size_t>(b)] = std::move(got.conv_k_out[static_cast<size_t>(b)]);
                            bat_cv[static_cast<size_t>(b)] = std::move(got.conv_v_out[static_cast<size_t>(b)]);

                            const std::string tag = "gdp_batch_W" + std::to_string(W) +
                                "_H" + std::to_string(H) + "_t" + std::to_string(t) +
                                "_b" + std::to_string(b);
                            require_exact_f32(bat_s[static_cast<size_t>(b)], ref_s[static_cast<size_t>(b)], tag + "_s");
                            require_exact_bf16(bat_cq[static_cast<size_t>(b)], ref_cq[static_cast<size_t>(b)], tag + "_cq");
                            require_exact_bf16(bat_ck[static_cast<size_t>(b)], ref_ck[static_cast<size_t>(b)], tag + "_ck");
                            require_exact_bf16(bat_cv[static_cast<size_t>(b)], ref_cv[static_cast<size_t>(b)], tag + "_cv");
                        }
                        Array ref_out_cat = mx::concatenate(std::move(ref_outs), 0);
                        require_exact_bf16(got.out, ref_out_cat,
                                           "gdp_batch_W" + std::to_string(W) + "_H" + std::to_string(H) +
                                               "_t" + std::to_string(t) + "_out");
                    }

                    // Verify each lane state is an independent standalone [1, H, 64, 128] buffer.
                    const size_t expected_elems = static_cast<size_t>(H) * 64u * 128u;
                    const size_t expected_bytes = expected_elems * sizeof(float);
                    for (int b = 0; b < W; ++b) {
                        mx::eval({bat_s[static_cast<size_t>(b)], bat_cq[static_cast<size_t>(b)],
                                  bat_ck[static_cast<size_t>(b)], bat_cv[static_cast<size_t>(b)]});
                        require(bat_s[static_cast<size_t>(b)].nbytes() == expected_bytes &&
                                bat_s[static_cast<size_t>(b)].data_size() == expected_elems,
                                "batch decode state_out must be a standalone lane buffer");
                    }
                    if (W == 4 && H == 24 && order == HouseholderAxisOrder::HeadMajor && !lb.has_value()) {
                        ref_s.clear();
                        ref_cq.clear();
                        ref_ck.clear();
                        ref_cv.clear();
                        mx::synchronize();
                        mx::clear_cache();
                        const size_t mem_before = mx::get_active_memory();
                        bat_s.erase(bat_s.begin() + 1, bat_s.end());
                        bat_cq.erase(bat_cq.begin() + 1, bat_cq.end());
                        bat_ck.erase(bat_ck.begin() + 1, bat_ck.end());
                        bat_cv.erase(bat_cv.begin() + 1, bat_cv.end());
                        mx::synchronize();
                        mx::clear_cache();
                        const size_t mem_after = mx::get_active_memory();
                        require(mem_before > mem_after && (mem_before - mem_after) >= 3u * expected_bytes,
                                "releasing 3 GDP batch decode lanes must free 3 standalone state buffers");
                    }
                }
            }
        }
    }
    std::puts("PASS [gdp_decode_batch_w2_to_w4_zero_ulp_and_standalone_state]: W in {2,3,4}, H in {4,24}, 8 steps 0-ULP + standalone memory");
}

void test_gdp_decode_fused_t1_zero_ulp() {
    std::mt19937 rng(4205);

    // Verify single-kernel W=1 (packed and split overloads) matches 2-kernel prework+recurrence at 0 ULP.
    for (int H : {4, 24, 40}) {
        for (auto order : {HouseholderAxisOrder::HeadMajor, HouseholderAxisOrder::StepMajor}) {
            for (std::optional<float> lb : {std::optional<float>{}, std::optional<float>{-20.0f}}) {
                GdpConfig cfg;
                cfg.num_heads = H;
                cfg.axis_order = order;
                cfg.decay_lower_bound = lb;
                cfg.beta_scale = (order == HouseholderAxisOrder::StepMajor) ? 2.0f : 1.0f;

                auto in = make_gdp_inputs(1, 1, H, rng);
                auto pre = vf_nemochonk_gdp_prework_metal(
                    in.q_raw, in.k_raw, in.v_raw, in.w_decay, in.w_beta,
                    in.conv_q_in, in.conv_k_in, in.conv_v_in,
                    in.q_conv_w, in.k_conv_w, in.v_conv_w, in.a_log, in.dt_bias, cfg);
                auto [ref_out, ref_st] = vf_nemochonk_gdp_recurrence_gated_metal(
                    pre.q_hat, pre.k_hat, pre.v_act, pre.alpha, pre.beta,
                    in.gate, in.o_norm, in.state_in, cfg);

                auto got_split = vf_nemochonk_gdp_decode_fused_t1_metal(
                    in.q_raw, in.k_raw, in.v_raw, in.w_decay, in.w_beta, in.gate,
                    in.conv_q_in, in.conv_k_in, in.conv_v_in, in.state_in,
                    in.q_conv_w, in.k_conv_w, in.v_conv_w, in.a_log, in.dt_bias, in.o_norm, cfg);

                const int q_dim = H * 128;
                const int k_dim = 3 * H * 128;
                const int v_dim = 3 * H * 64;
                Array fused_in = mx::contiguous(mx::concatenate({
                    mx::reshape(in.q_raw, {1, q_dim}),
                    mx::reshape(in.k_raw, {1, k_dim}),
                    mx::reshape(in.v_raw, {1, v_dim}),
                    mx::reshape(in.w_decay, {1, H}),
                    mx::reshape(in.w_beta, {1, 3 * H}),
                    mx::reshape(in.gate, {1, H * 64})}, 1));
                auto got_packed = vf_nemochonk_gdp_decode_fused_t1_metal(
                    fused_in, in.conv_q_in, in.conv_k_in, in.conv_v_in, in.state_in,
                    in.q_conv_w, in.k_conv_w, in.v_conv_w, in.a_log, in.dt_bias, in.o_norm, cfg);

                const std::string tag = "t1_H" + std::to_string(H);
                require_exact_bf16(got_split.out, ref_out, tag + "_split_out");
                require_exact_f32(got_split.state_out, ref_st, tag + "_split_state");
                require_exact_bf16(got_split.conv_q_out, pre.conv_q_out, tag + "_split_cq");
                require_exact_bf16(got_split.conv_k_out, pre.conv_k_out, tag + "_split_ck");
                require_exact_bf16(got_split.conv_v_out, pre.conv_v_out, tag + "_split_cv");

                require_exact_bf16(got_packed.out, ref_out, tag + "_packed_out");
                require_exact_f32(got_packed.state_out, ref_st, tag + "_packed_state");
                require_exact_bf16(got_packed.conv_q_out, pre.conv_q_out, tag + "_packed_cq");
                require_exact_bf16(got_packed.conv_k_out, pre.conv_k_out, tag + "_packed_ck");
                require_exact_bf16(got_packed.conv_v_out, pre.conv_v_out, tag + "_packed_cv");
            }
        }
    }

    // Verify batch fused T=1 for W in {2, 3, 4} and non-zero row_offset matches 3-kernel batch at 0 ULP.
    const int steps = 6;
    for (int W : {2, 3, 4}) {
        for (int H : {4, 24}) {
            GdpConfig cfg;
            cfg.num_heads = H;
            cfg.decay_lower_bound = (W == 3) ? std::optional<float>{-20.0f} : std::nullopt;
            cfg.axis_order = (W == 3) ? HouseholderAxisOrder::StepMajor : HouseholderAxisOrder::HeadMajor;

            auto in = make_gdp_inputs(W, steps, H, rng);
            const int q_dim = H * 128;
            const int k_dim = 3 * H * 128;
            const int v_dim = 3 * H * 64;
            const int total_in = q_dim + k_dim + v_dim + H + 3 * H + H * 64;

            std::vector<Array> ref_s, ref_cq, ref_ck, ref_cv;
            std::vector<Array> bat_s, bat_cq, bat_ck, bat_cv;
            for (int b = 0; b < W; ++b) {
                Array s0 = mx::contiguous(mx::slice(in.state_in, {b, 0, 0, 0}, {b + 1, H, 64, 128}));
                Array cq0 = mx::contiguous(mx::slice(in.conv_q_in, {b, 0, 0}, {b + 1, q_dim, 3}));
                Array ck0 = mx::contiguous(mx::slice(in.conv_k_in, {b, 0, 0}, {b + 1, k_dim, 3}));
                Array cv0 = mx::contiguous(mx::slice(in.conv_v_in, {b, 0, 0}, {b + 1, v_dim, 3}));
                ref_s.push_back(s0); ref_cq.push_back(cq0); ref_ck.push_back(ck0); ref_cv.push_back(cv0);
                bat_s.push_back(s0); bat_cq.push_back(cq0); bat_ck.push_back(ck0); bat_cv.push_back(cv0);
            }

            Array pad_prefix = make_bf16({2, total_in}, rng, 0.3f);
            for (int t = 0; t < steps; ++t) {
                Array qr = mx::contiguous(mx::slice(in.q_raw, {0, t, 0}, {W, t + 1, q_dim}));
                Array kr = mx::contiguous(mx::slice(in.k_raw, {0, t, 0}, {W, t + 1, k_dim}));
                Array vr = mx::contiguous(mx::slice(in.v_raw, {0, t, 0}, {W, t + 1, v_dim}));
                Array wd = mx::contiguous(mx::slice(in.w_decay, {0, t, 0}, {W, t + 1, H}));
                Array wb = mx::contiguous(mx::slice(in.w_beta, {0, t, 0}, {W, t + 1, 3 * H}));
                Array gt = mx::contiguous(mx::slice(in.gate, {0, t, 0}, {W, t + 1, H * 64}));

                Array packed = mx::contiguous(mx::concatenate({
                    mx::reshape(qr, {W, q_dim}), mx::reshape(kr, {W, k_dim}),
                    mx::reshape(vr, {W, v_dim}), mx::reshape(wd, {W, H}),
                    mx::reshape(wb, {W, 3 * H}), mx::reshape(gt, {W, H * 64})}, 1));
                const int row_off = (t % 2 == 1) ? 2 : 0;
                Array fused_in = (row_off > 0)
                    ? mx::contiguous(mx::concatenate({pad_prefix, packed}, 0))
                    : packed;

                std::array<GdpLaneStatePtrs, 4> ref_ptrs{};
                std::array<GdpLaneStatePtrs, 4> bat_ptrs{};
                for (int b = 0; b < W; ++b) {
                    ref_ptrs[static_cast<size_t>(b)] = {
                        &ref_cq[static_cast<size_t>(b)], &ref_ck[static_cast<size_t>(b)],
                        &ref_cv[static_cast<size_t>(b)], &ref_s[static_cast<size_t>(b)]};
                    bat_ptrs[static_cast<size_t>(b)] = {
                        &bat_cq[static_cast<size_t>(b)], &bat_ck[static_cast<size_t>(b)],
                        &bat_cv[static_cast<size_t>(b)], &bat_s[static_cast<size_t>(b)]};
                }

                auto ref = gdp_decode_batch_metal(
                    qr, kr, vr, wd, wb, gt,
                    std::span<const GdpLaneStatePtrs>(ref_ptrs.data(), static_cast<size_t>(W)),
                    in.q_conv_w, in.k_conv_w, in.v_conv_w, in.a_log, in.dt_bias, in.o_norm, cfg);
                auto got = vf_nemochonk_gdp_decode_batch_fused_t1_metal(
                    fused_in, row_off,
                    std::span<const GdpLaneStatePtrs>(bat_ptrs.data(), static_cast<size_t>(W)),
                    in.q_conv_w, in.k_conv_w, in.v_conv_w, in.a_log, in.dt_bias, in.o_norm, cfg);

                const std::string tag = "batch_t1_W" + std::to_string(W) + "_H" + std::to_string(H) + "_t" + std::to_string(t);
                require_exact_bf16(got.out, ref.out, tag + "_out");
                for (int b = 0; b < W; ++b) {
                    ref_s[static_cast<size_t>(b)] = std::move(ref.state_out[static_cast<size_t>(b)]);
                    ref_cq[static_cast<size_t>(b)] = std::move(ref.conv_q_out[static_cast<size_t>(b)]);
                    ref_ck[static_cast<size_t>(b)] = std::move(ref.conv_k_out[static_cast<size_t>(b)]);
                    ref_cv[static_cast<size_t>(b)] = std::move(ref.conv_v_out[static_cast<size_t>(b)]);
                    bat_s[static_cast<size_t>(b)] = std::move(got.state_out[static_cast<size_t>(b)]);
                    bat_cq[static_cast<size_t>(b)] = std::move(got.conv_q_out[static_cast<size_t>(b)]);
                    bat_ck[static_cast<size_t>(b)] = std::move(got.conv_k_out[static_cast<size_t>(b)]);
                    bat_cv[static_cast<size_t>(b)] = std::move(got.conv_v_out[static_cast<size_t>(b)]);
                    require_exact_f32(bat_s[static_cast<size_t>(b)], ref_s[static_cast<size_t>(b)], tag + "_s" + std::to_string(b));
                    require_exact_bf16(bat_cq[static_cast<size_t>(b)], ref_cq[static_cast<size_t>(b)], tag + "_cq" + std::to_string(b));
                    require_exact_bf16(bat_ck[static_cast<size_t>(b)], ref_ck[static_cast<size_t>(b)], tag + "_ck" + std::to_string(b));
                    require_exact_bf16(bat_cv[static_cast<size_t>(b)], ref_cv[static_cast<size_t>(b)], tag + "_cv" + std::to_string(b));
                }
            }
        }
    }
    std::puts("PASS [gdp_decode_fused_t1_zero_ulp]: W=1 packed/split + W in {2,3,4} batch fused T=1 0-ULP");
}

}  // namespace

int main() {
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    test_gdp_parity_matrix();
    test_reverse_gate_counter_proof();
    test_chunk_vs_single_step_associativity();
    test_gdp_decode_batch_w2_to_w4_zero_ulp_and_standalone_state();
    test_gdp_decode_fused_t1_zero_ulp();
    std::puts("ALL native_nemochonk_gdp TESTS PASSED");
    return 0;
}
