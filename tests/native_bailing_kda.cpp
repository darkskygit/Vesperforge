// Ling-3.2 (Bailing V3) fused Metal KDA kernel parity, 0-ULP rs_replay,
// and M4 microbenchmark suite.
//
// Standalone build and run command (macOS Apple silicon, MLX_ROOT set):
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" \
//     tests/native_bailing_kda.cpp \
//     -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o /tmp/native_bailing_kda
//   /tmp/native_bailing_kda

#include "bailing_kda.hpp"

#include <mlx/config.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace vf;
using namespace vf::bailing;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

Array rand_f32(const mx::Shape& shape, std::mt19937& rng, float scale = 0.25f) {
    size_t count = 1;
    for (int d : shape) {
        count *= static_cast<size_t>(d);
    }
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> buf(count);
    for (size_t i = 0; i < count; ++i) {
        buf[i] = dist(rng);
    }
    return Array(buf.data(), shape, mx::float32);
}

Array rand_bf16(const mx::Shape& shape, std::mt19937& rng, float scale = 0.25f) {
    return mx::astype(rand_f32(shape, rng, scale), mx::bfloat16);
}

bool bits_equal(const Array& a, const Array& b) {
    Array ac = mx::contiguous(a);
    Array bc = mx::contiguous(b);
    mx::eval({ac, bc});
    if (ac.shape() != bc.shape() || ac.dtype() != bc.dtype()) {
        return false;
    }
    if (ac.dtype() == mx::float32) {
        return mx::array_equal(mx::view(ac, mx::uint32), mx::view(bc, mx::uint32)).item<bool>();
    }
    if (ac.dtype() == mx::bfloat16) {
        return mx::array_equal(mx::view(ac, mx::uint16), mx::view(bc, mx::uint16)).item<bool>();
    }
    return mx::array_equal(ac, bc).item<bool>();
}

float max_abs_diff(const Array& a, const Array& b) {
    Array diff = mx::max(mx::abs(mx::astype(a, mx::float32) - mx::astype(b, mx::float32)));
    mx::eval(diff);
    return diff.item<float>();
}

bool all_finite(const Array& a) {
    Array ok = mx::all(mx::isfinite(mx::astype(a, mx::float32)));
    mx::eval(ok);
    return ok.item<bool>();
}

KdaLayerWeights build_synth_kda(const BailingV3Config& cfg, std::mt19937& rng) {
    KdaLayerWeights kda;
    const int d = cfg.hidden_size;
    const int p = cfg.kda_proj_dim();
    const int h = cfg.num_heads;
    kda.q_proj = LinearWeight::make_dense(rand_bf16({p, d}, rng, 0.15f));
    kda.k_proj = LinearWeight::make_dense(rand_bf16({p, d}, rng, 0.15f));
    kda.v_proj = LinearWeight::make_dense(rand_bf16({p, d}, rng, 0.15f));
    kda.f_proj = LinearWeight::make_dense(rand_bf16({p, d}, rng, 0.15f));
    kda.g_proj = LinearWeight::make_dense(rand_bf16({p, d}, rng, 0.15f));
    kda.b_proj = LinearWeight::make_dense(rand_bf16({h, d}, rng, 0.15f));
    kda.o_proj = LinearWeight::make_dense(rand_bf16({d, p}, rng, 0.15f));
    kda.q_conv1d = rand_bf16({p, 1, cfg.short_conv_kernel_size}, rng, 0.3f);
    kda.k_conv1d = rand_bf16({p, 1, cfg.short_conv_kernel_size}, rng, 0.3f);
    kda.v_conv1d = rand_bf16({p, 1, cfg.short_conv_kernel_size}, rng, 0.3f);
    kda.a_log = rand_f32({h}, rng, 0.2f);
    kda.dt_bias = rand_f32({p}, rng, 0.2f);
    kda.o_norm = rand_bf16({cfg.head_dim}, rng, 1.0f);
    return kda;
}

void test_prework_parity_and_row_exact() {
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    std::mt19937 rng(1001);

    struct ShapeCase {
        const char* name;
        int heads;
        int head_dim;
    };
    const std::vector<ShapeCase> shapes = {
        {"mini", 4, 32},
        {"mid64", 8, 64},
        {"air", 32, 128},
        {"flash", 64, 128},
    };
    const std::vector<int> seq_lens = {1, 2, 4, 8, 16, 40, 256};

    for (const auto& sc : shapes) {
        const int h = sc.heads;
        const int d = sc.head_dim;
        const int p = h * d;
        const float q_scale = 1.0f / std::sqrt(static_cast<float>(d));
        const float eps = 1e-6f;
        const float lb = -5.0f;

        Array w_q = rand_bf16({p, 1, 4}, rng, 0.3f);
        Array w_k = rand_bf16({p, 1, 4}, rng, 0.3f);
        Array w_v = rand_bf16({p, 1, 4}, rng, 0.3f);
        Array a_log = rand_f32({h}, rng, 0.3f);
        Array dt_bias = rand_f32({p}, rng, 0.3f);
        Array cq0 = rand_bf16({3, p}, rng, 0.4f);
        Array ck0 = rand_bf16({3, p}, rng, 0.4f);
        Array cv0 = rand_bf16({3, p}, rng, 0.4f);

        for (int t : seq_lens) {
            Array q_raw = rand_bf16({t, p}, rng, 0.5f);
            Array k_raw = rand_bf16({t, p}, rng, 0.5f);
            Array v_raw = rand_bf16({t, p}, rng, 0.5f);
            Array f_raw = rand_bf16({t, p}, rng, 0.5f);
            Array b_raw = rand_bf16({t, h}, rng, 0.5f);

            auto pre = vf_bailing_kda_prework_metal(
                q_raw, k_raw, v_raw, f_raw, b_raw,
                cq0, ck0, cv0, w_q, w_k, w_v, a_log, dt_bias,
                h, d, q_scale, eps, lb, true);

            // Compare against scalar MLX reference ops and verify 0-ULP parity with separate ops.
            auto [q_conv, ref_cq] = kda_causal_conv1d_silu(q_raw, cq0, w_q, 4);
            auto [k_conv, ref_ck] = kda_causal_conv1d_silu(k_raw, ck0, w_k, 4);
            auto [v_conv, ref_cv] = kda_causal_conv1d_silu(v_raw, cv0, w_v, 4);
            Array ref_q_stock = kda_l2_norm_ref(mx::reshape(q_conv, {t, h, d}), q_scale, eps);
            Array ref_k_stock = kda_l2_norm_ref(mx::reshape(k_conv, {t, h, d}), 1.0f, eps);
            Array ref_q = kda_l2_norm(mx::reshape(q_conv, {t, h, d}), q_scale, eps);
            Array ref_k = kda_l2_norm(mx::reshape(k_conv, {t, h, d}), 1.0f, eps);
            Array ref_v = mx::reshape(v_conv, {t, h, d});
            Array ref_g = kda_safe_gate_log_decay(f_raw, a_log, dt_bias, h, d, lb);
            Array ref_b = mx::sigmoid(mx::astype(b_raw, mx::float32));

            check(all_finite(pre.q_h) && all_finite(pre.k_h) && all_finite(pre.v_h) &&
                      all_finite(pre.g_log) && all_finite(pre.beta),
                  std::string(sc.name) + " prework outputs must be finite");
            check(max_abs_diff(pre.q_h, ref_q_stock) < 1e-5f,
                  std::string(sc.name) + " prework q_h stock ref mismatch");
            check(max_abs_diff(pre.k_h, ref_k_stock) < 1e-5f,
                  std::string(sc.name) + " prework k_h stock ref mismatch");
            check(bits_equal(pre.q_h, ref_q) && bits_equal(pre.k_h, ref_k) &&
                      bits_equal(pre.v_h, ref_v) && bits_equal(pre.g_log, ref_g) &&
                      bits_equal(pre.beta, ref_b),
                  std::string(sc.name) + " prework must match separate KDA ops at 0 ULP");
            check(bits_equal(pre.next_cq, ref_cq) && bits_equal(pre.next_ck, ref_ck) &&
                      bits_equal(pre.next_cv, ref_cv),
                  std::string(sc.name) + " prework next_conv_state must be 0-ULP");

            // Verify T=2..8 row-by-row 0-ULP parity against sequential T=1 calls.
            if (t >= 2 && t <= 8) {
                Array cur_cq = cq0;
                Array cur_ck = ck0;
                Array cur_cv = cv0;
                for (int row = 0; row < t; ++row) {
                    Array q1 = mx::slice(q_raw, {row, 0}, {row + 1, p});
                    Array k1 = mx::slice(k_raw, {row, 0}, {row + 1, p});
                    Array v1 = mx::slice(v_raw, {row, 0}, {row + 1, p});
                    Array f1 = mx::slice(f_raw, {row, 0}, {row + 1, p});
                    Array b1 = mx::slice(b_raw, {row, 0}, {row + 1, h});
                    auto step = vf_bailing_kda_prework_metal(
                        q1, k1, v1, f1, b1,
                        cur_cq, cur_ck, cur_cv, w_q, w_k, w_v, a_log, dt_bias,
                        h, d, q_scale, eps, lb, true);
                    cur_cq = step.next_cq;
                    cur_ck = step.next_ck;
                    cur_cv = step.next_cv;

                    check(bits_equal(mx::slice(pre.q_h, {row, 0, 0}, {row + 1, h, d}), step.q_h),
                          std::string(sc.name) + " prework q_h T>1 vs T=1 must be 0-ULP");
                    check(bits_equal(mx::slice(pre.k_h, {row, 0, 0}, {row + 1, h, d}), step.k_h),
                          std::string(sc.name) + " prework k_h T>1 vs T=1 must be 0-ULP");
                    check(bits_equal(mx::slice(pre.v_h, {row, 0, 0}, {row + 1, h, d}), step.v_h),
                          std::string(sc.name) + " prework v_h T>1 vs T=1 must be 0-ULP");
                    check(bits_equal(mx::slice(pre.g_log, {row, 0, 0}, {row + 1, h, d}), step.g_log),
                          std::string(sc.name) + " prework g_log T>1 vs T=1 must be 0-ULP");
                    check(bits_equal(mx::slice(pre.beta, {row, 0}, {row + 1, h}), step.beta),
                          std::string(sc.name) + " prework beta T>1 vs T=1 must be 0-ULP");
                }
                check(bits_equal(pre.next_cq, cur_cq) && bits_equal(pre.next_ck, cur_ck) &&
                          bits_equal(pre.next_cv, cur_cv),
                      std::string(sc.name) + " prework final conv state T>1 vs T=1 must be 0-ULP");
            }
        }
    }
    std::cout << "PASS test_prework_parity_and_row_exact\n";
}

void test_recurrence_worst_gate_and_seq_exact() {
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    std::mt19937 rng(2002);

    struct RecCase {
        const char* name;
        int heads;
        int head_dim;
        std::vector<int> seq_lens;
    };
    const std::vector<RecCase> cases = {
        {"mini", 4, 32, {1, 2, 4, 8, 16, 40, 256}},
        {"air", 32, 128, {1, 2, 4, 8, 16, 40, 256}},
        {"flash", 64, 128, {1, 4, 16, 40, 256}},
    };

    for (const auto& rc : cases) {
        const int h = rc.heads;
        const int d = rc.head_dim;
        const float q_scale = 1.0f / std::sqrt(static_cast<float>(d));
        Array a_log = rand_f32({h}, rng, 0.2f);
        Array dt_bias = rand_f32({h * d}, rng, 0.2f);
        Array s0 = rand_f32({h, d, d}, rng, 0.1f);

        for (int t : rc.seq_lens) {
            Array q = kda_l2_norm(rand_f32({t, h, d}, rng, 1.0f), q_scale, 1e-6f);
            Array k = kda_l2_norm(rand_f32({t, h, d}, rng, 1.0f), 1.0f, 1e-6f);
            Array v = rand_f32({t, h, d}, rng, 0.5f);
            // Drive Safe-Gate to worst-case lower_bound = -5.0 on every channel.
            Array f_extreme = mx::full({t, h * d}, 50.0f, mx::float32);
            Array g_log = kda_safe_gate_log_decay(f_extreme, a_log, dt_bias, h, d, -5.0f);
            Array beta = mx::sigmoid(rand_f32({t, h}, rng, 1.0f));

            auto [o_fused, s_fused] = vf_bailing_kda_recurrence_metal(
                q, k, v, g_log, beta, s0, true, true);
            check(all_finite(o_fused) && all_finite(s_fused),
                  std::string(rc.name) + " fused recurrence must be finite under -5.0 gate");

            // Compare against scalar MLX reference (keep scalar ref to t <= 40 for flash to stay fast).
            if (t <= 40 || h <= 32) {
                auto [o_ref, s_ref] = kda_recurrence_scalar_ref(q, k, v, g_log, beta, s0);
                const float err_o = max_abs_diff(o_fused, o_ref);
                const float err_s = max_abs_diff(s_fused, s_ref);
                check(err_o < 1e-5f,
                      std::string(rc.name) + " T=" + std::to_string(t) +
                          " recurrence output diff=" + std::to_string(err_o));
                check(err_s < 1e-5f,
                      std::string(rc.name) + " T=" + std::to_string(t) +
                          " recurrence state diff=" + std::to_string(err_s));
            }

            // Verify write_state=0 output matches write_state=1 output at 0 ULP.
            auto [o_nowrite, unused_s] = vf_bailing_kda_recurrence_metal(
                q, k, v, g_log, beta, s0, false, true);
            (void)unused_s;
            check(bits_equal(o_fused, o_nowrite),
                  std::string(rc.name) + " write_state=0 output must be 0-ULP");

            // Verify write_y=0 state matches write_y=1 state at 0 ULP.
            auto [unused_y, s_noy] = vf_bailing_kda_recurrence_metal(
                q, k, v, g_log, beta, s0, true, false);
            (void)unused_y;
            check(bits_equal(s_fused, s_noy),
                  std::string(rc.name) + " write_y=0 state must be 0-ULP");

            // Verify T=2..8 matches sequential T=1 recurrence at 0 ULP.
            if (t >= 2 && t <= 8) {
                Array s_cur = s0;
                for (int row = 0; row < t; ++row) {
                    Array q1 = mx::slice(q, {row, 0, 0}, {row + 1, h, d});
                    Array k1 = mx::slice(k, {row, 0, 0}, {row + 1, h, d});
                    Array v1 = mx::slice(v, {row, 0, 0}, {row + 1, h, d});
                    Array g1 = mx::slice(g_log, {row, 0, 0}, {row + 1, h, d});
                    Array b1 = mx::slice(beta, {row, 0}, {row + 1, h});
                    auto [o1, s1] = vf_bailing_kda_recurrence_metal(
                        q1, k1, v1, g1, b1, s_cur, true, true);
                    s_cur = s1;
                    check(bits_equal(mx::slice(o_fused, {row, 0, 0}, {row + 1, h, d}), o1),
                          std::string(rc.name) + " recurrence T>1 vs T=1 output must be 0-ULP");
                }
                check(bits_equal(s_fused, s_cur),
                      std::string(rc.name) + " recurrence T>1 vs T=1 state must be 0-ULP");
            }
        }
    }
    std::cout << "PASS test_recurrence_worst_gate_and_seq_exact\n";
}

void test_output_gate_parity_and_row_exact() {
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    std::mt19937 rng(3003);

    struct GateCase {
        const char* name;
        int heads;
        int head_dim;
    };
    const std::vector<GateCase> cases = {
        {"mini", 4, 32},
        {"air", 32, 128},
        {"flash", 64, 128},
    };

    for (const auto& gc : cases) {
        const int h = gc.heads;
        const int d = gc.head_dim;
        Array o_norm = rand_bf16({d}, rng, 1.0f);
        for (int t : {1, 2, 4, 8, 40, 256}) {
            Array o_f32 = rand_f32({t, h, d}, rng, 1.0f);
            Array g_raw = rand_bf16({t, h * d}, rng, 1.0f);

            Array fused = vf_bailing_kda_output_gate_metal(o_f32, g_raw, o_norm, h, d, 1e-6f);
            Array ref = kda_output_gate_ref(o_f32, g_raw, o_norm, h, d, 1e-6f);
            check(all_finite(fused), std::string(gc.name) + " output_gate must be finite");
            // BF16 rounding tolerance (~1 ULP of BF16 at magnitude ~1 is 1/128).
            check(max_abs_diff(fused, ref) < 0.02f,
                  std::string(gc.name) + " output_gate vs ref mismatch");

            if (t >= 2 && t <= 8) {
                for (int row = 0; row < t; ++row) {
                    Array o1 = mx::slice(o_f32, {row, 0, 0}, {row + 1, h, d});
                    Array g1 = mx::slice(g_raw, {row, 0}, {row + 1, h * d});
                    Array fused1 = vf_bailing_kda_output_gate_metal(o1, g1, o_norm, h, d, 1e-6f);
                    Array fused_row = mx::slice(fused, {row, 0}, {row + 1, h * d});
                    check(bits_equal(fused1, fused_row),
                          std::string(gc.name) + " output_gate T>1 vs T=1 must be 0-ULP");
                }
            }
        }
    }
    std::cout << "PASS test_output_gate_parity_and_row_exact\n";
}

void test_verify_and_rs_replay_zero_ulp() {
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    std::mt19937 rng(4004);

    auto make_cfg = [](int heads, int head_dim, int hidden) {
        BailingV3Config c = BailingV3Config::mini_air();
        c.num_heads = heads;
        c.head_dim = head_dim;
        c.hidden_size = hidden;
        return c;
    };

    const std::vector<std::pair<const char*, BailingV3Config>> cfgs = {
        {"mini(H=4,d=32)", make_cfg(4, 32, 128)},
        {"air(H=32,d=128)", make_cfg(32, 128, 128)},
        {"flash(H=64,d=128)", make_cfg(64, 128, 128)},
    };

    for (const auto& [label, cfg] : cfgs) {
        auto kda = build_synth_kda(cfg, rng);
        KdaLayerState base_state(cfg.num_heads, cfg.head_dim, cfg.conv_history_len());

        // Warm up conv and recurrent state with 4 tokens.
        Array warm = rand_bf16({4, cfg.hidden_size}, rng, 0.5f);
        (void)kda_layer_forward(warm, kda, base_state, cfg, true, false);
        mx::eval({base_state.conv_q, base_state.conv_k, base_state.conv_v, base_state.recurrent});

        Array x_ver = rand_bf16({5, cfg.hidden_size}, rng, 0.5f);
        auto [ver_out, rec] = kda_layer_verify_forward(x_ver, kda, base_state, cfg);
        mx::eval(ver_out);

        for (int kept = 0; kept <= 5; ++kept) {
            KdaLayerState replay_state = base_state;
            kda_commit_replay(replay_state, kda, cfg, rec, kept);

            KdaLayerState seq_state = base_state;
            for (int t = 0; t < kept; ++t) {
                Array xt = mx::slice(x_ver, {t, 0}, {t + 1, cfg.hidden_size});
                Array ot = kda_layer_forward(xt, kda, seq_state, cfg, true, true);
                Array vt = mx::slice(ver_out, {t, 0}, {t + 1, cfg.hidden_size});
                check(bits_equal(ot, vt),
                      std::string(label) + " verify output must match T=1 decode at 0 ULP");
            }
            check(bits_equal(replay_state.conv_q, seq_state.conv_q),
                  std::string(label) + " rs_replay conv_q 0-ULP");
            check(bits_equal(replay_state.conv_k, seq_state.conv_k),
                  std::string(label) + " rs_replay conv_k 0-ULP");
            check(bits_equal(replay_state.conv_v, seq_state.conv_v),
                  std::string(label) + " rs_replay conv_v 0-ULP");
            check(bits_equal(replay_state.recurrent, seq_state.recurrent),
                  std::string(label) + " rs_replay recurrent 0-ULP");
        }
    }
    std::cout << "PASS test_verify_and_rs_replay_zero_ulp\n";
}

double median_ms(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

template <class Fn>
double bench_ms(Fn&& fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) {
        fn();
        mx::synchronize();
    }
    std::vector<double> times;
    times.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        fn();
        mx::synchronize();
        auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return median_ms(std::move(times));
}

void run_microbenchmarks() {
    std::mt19937 rng(5005);
    const int h = 32;
    const int d = 128;
    const int p = h * d;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(d));
    const float eps = 1e-6f;
    const float lb = -5.0f;

    Array w_q = rand_bf16({p, 1, 4}, rng, 0.3f);
    Array w_k = rand_bf16({p, 1, 4}, rng, 0.3f);
    Array w_v = rand_bf16({p, 1, 4}, rng, 0.3f);
    Array a_log = rand_f32({h}, rng, 0.2f);
    Array dt_bias = rand_f32({p}, rng, 0.2f);
    Array o_norm = rand_bf16({d}, rng, 1.0f);
    Array cq0 = rand_bf16({3, p}, rng, 0.4f);
    Array ck0 = rand_bf16({3, p}, rng, 0.4f);
    Array cv0 = rand_bf16({3, p}, rng, 0.4f);
    Array s0 = rand_f32({h, d, d}, rng, 0.1f);
    mx::eval({w_q, w_k, w_v, a_log, dt_bias, o_norm, cq0, ck0, cv0, s0});

    std::cout << std::fixed << std::setprecision(3);
    for (int seq : {1, 256}) {
        Array q_raw = rand_bf16({seq, p}, rng, 0.4f);
        Array k_raw = rand_bf16({seq, p}, rng, 0.4f);
        Array v_raw = rand_bf16({seq, p}, rng, 0.4f);
        Array f_raw = rand_bf16({seq, p}, rng, 0.4f);
        Array g_raw = rand_bf16({seq, p}, rng, 0.4f);
        Array b_raw = rand_bf16({seq, h}, rng, 0.4f);
        mx::eval({q_raw, k_raw, v_raw, f_raw, g_raw, b_raw});

        const int iters = (seq == 1) ? 15 : 5;
        const int warmup = (seq == 1) ? 3 : 2;

        // Precompute recurrence inputs for standalone recurrence comparison.
        auto pre_in = vf_bailing_kda_prework_metal(
            q_raw, k_raw, v_raw, f_raw, b_raw,
            cq0, ck0, cv0, w_q, w_k, w_v, a_log, dt_bias,
            h, d, q_scale, eps, lb, false);
        mx::eval({pre_in.q_h, pre_in.k_h, pre_in.v_h, pre_in.g_log, pre_in.beta});

        double old_rec_ms = bench_ms([&] {
            auto [o, s] = (seq == 1)
                ? kda_recurrence_scalar_ref(pre_in.q_h, pre_in.k_h, pre_in.v_h,
                                            pre_in.g_log, pre_in.beta, s0)
                : kda_recurrence_chunk_wy_ref(pre_in.q_h, pre_in.k_h, pre_in.v_h,
                                              pre_in.g_log, pre_in.beta, s0, 16);
            mx::eval({o, s});
        }, warmup, iters);

        double new_rec_ms = bench_ms([&] {
            auto [o, s] = vf_bailing_kda_recurrence_metal(
                pre_in.q_h, pre_in.k_h, pre_in.v_h,
                pre_in.g_log, pre_in.beta, s0, true, true);
            mx::eval({o, s});
        }, warmup, iters);

        double old_core_ms = bench_ms([&] {
            auto [qc, ncq] = kda_causal_conv1d_silu(q_raw, cq0, w_q, 4);
            auto [kc, nck] = kda_causal_conv1d_silu(k_raw, ck0, w_k, 4);
            auto [vc, ncv] = kda_causal_conv1d_silu(v_raw, cv0, w_v, 4);
            Array qh = kda_l2_norm(mx::reshape(qc, {seq, h, d}), q_scale, eps);
            Array kh = kda_l2_norm(mx::reshape(kc, {seq, h, d}), 1.0f, eps);
            Array vh = mx::reshape(vc, {seq, h, d});
            Array gl = kda_safe_gate_log_decay(f_raw, a_log, dt_bias, h, d, lb);
            Array bt = mx::sigmoid(mx::astype(b_raw, mx::float32));
            auto [o, s] = (seq == 1)
                ? kda_recurrence_scalar_ref(qh, kh, vh, gl, bt, s0)
                : kda_recurrence_chunk_wy_ref(qh, kh, vh, gl, bt, s0, 16);
            Array gated = kda_output_gate_ref(o, g_raw, o_norm, h, d, eps);
            mx::eval({gated, ncq, nck, ncv, s});
        }, warmup, iters);

        double new_core_ms = bench_ms([&] {
            auto pre = vf_bailing_kda_prework_metal(
                q_raw, k_raw, v_raw, f_raw, b_raw,
                cq0, ck0, cv0, w_q, w_k, w_v, a_log, dt_bias,
                h, d, q_scale, eps, lb, true);
            auto [o, s] = vf_bailing_kda_recurrence_metal(
                pre.q_h, pre.k_h, pre.v_h, pre.g_log, pre.beta, s0, true, true);
            Array gated = vf_bailing_kda_output_gate_metal(o, g_raw, o_norm, h, d, eps);
            mx::eval({gated, pre.next_cq, pre.next_ck, pre.next_cv, s});
        }, warmup, iters);

        std::cout << "BENCH H=" << h << " d=" << d << " T=" << seq
                  << " | recurrence: old=" << old_rec_ms << " ms, fused=" << new_rec_ms
                  << " ms (" << (old_rec_ms / new_rec_ms) << "x)"
                  << " | core(prework+rec+gate): old=" << old_core_ms << " ms, fused=" << new_core_ms
                  << " ms (" << (old_core_ms / new_core_ms) << "x)\n";
    }
}

}  // namespace

int main() {
    test_prework_parity_and_row_exact();
    test_recurrence_worst_gate_and_seq_exact();
    test_output_gate_parity_and_row_exact();
    test_verify_and_rs_replay_zero_ulp();
    run_microbenchmarks();
    std::cout << "ALL native_bailing_kda TESTS PASSED\n";
    return 0;
}
