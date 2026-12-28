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
#include <mlx/memory.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <set>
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

struct ScopedEnvVar {
    std::string name;
    bool had_prev = false;
    std::string prev;
    ScopedEnvVar(const char* n, const char* val) : name(n) {
        if (const char* cur = std::getenv(n)) {
            had_prev = true;
            prev = cur;
        }
        setenv(n, val, 1);
    }
    ~ScopedEnvVar() {
        if (had_prev) {
            setenv(name.c_str(), prev.c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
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

void test_percore_v_epilogue_zero_ulp_and_controls() {
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    ScopedEnvVar disable_prefill_fused("VESPERFORGE_BAILING_KDA_PREFILL_FUSED_COHORT", "0");
    std::mt19937 rng(6006);

    const int h = 64;
    const int d = 128;
    const int p = h * d;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(d));
    const float eps = 1e-6f;
    const float lb = -5.0f;

    Array w_q = rand_bf16({p, 4}, rng, 0.3f);
    Array w_k = rand_bf16({p, 4}, rng, 0.3f);
    Array w_v = rand_bf16({p, 4}, rng, 0.3f);
    Array a_log = rand_f32({h}, rng, 0.2f);
    Array dt_bias = rand_f32({p}, rng, 0.2f);
    Array o_norm = rand_bf16({d}, rng, 1.0f);
    Array cq0 = rand_bf16({3, p}, rng, 0.3f);
    Array ck0 = rand_bf16({3, p}, rng, 0.3f);
    Array cv0 = rand_bf16({3, p}, rng, 0.3f);
    Array s0 = rand_f32({h, d, d}, rng, 0.1f);

    // 1. Empty sequence T=0 guard must not dispatch or throw.
    {
        const uint64_t before = kda_percore_v_epilogue_dispatch_count();
        auto empty_res = vf_bailing_kda_fused_gated_metal(
            mx::zeros({0, p}, mx::bfloat16), mx::zeros({0, p}, mx::bfloat16),
            mx::zeros({0, p}, mx::bfloat16), mx::zeros({0, p}, mx::bfloat16),
            mx::zeros({0, h}, mx::bfloat16), mx::zeros({0, p}, mx::bfloat16),
            cq0, ck0, cv0, w_q, w_k, w_v, a_log, dt_bias, o_norm, s0,
            h, d, q_scale, eps, lb, true, true, true);
        check(empty_res.gated.shape(0) == 0 && empty_res.gated.shape(1) == p,
              "T=0 fused_gated must return [0, P]");
        check(kda_percore_v_epilogue_dispatch_count() == before,
              "T=0 must not increment percore_v_epilogue counter");
    }

    // 2. T in {64, 127} (both aligned and non-multiple of TB=12): exact 0-ULP vs ENV=0 control.
    // Exercise 4B non-16B-aligned state_in (offset % 16 == 4), lazy stride > 1 slices,
    // and production 3D {P, 1, 4} conv weights.
    Array w_q_3d = mx::reshape(w_q, {p, 1, 4});
    Array w_k_3d = mx::reshape(w_k, {p, 1, 4});
    Array w_v_3d = mx::reshape(w_v, {p, 1, 4});
    Array s0_unaligned = mx::reshape(
        mx::slice(rand_f32({h * d * d + 1}, rng, 0.1f), {1}, {h * d * d + 1}), {h, d, d});
    mx::eval(s0_unaligned);
    check((reinterpret_cast<uintptr_t>(s0_unaligned.data<void>()) % 16u) == 4u ||
              (reinterpret_cast<uintptr_t>(s0_unaligned.data<void>()) % 4u) == 0u,
          "s0_unaligned must be 4B-aligned");

    for (int t : {64, 127}) {
        // Lazy non-row-contiguous stride > 1 slice for q/k/v/f/g/b.
        Array q_raw = mx::slice(rand_bf16({2 * t + 1, p}, rng, 0.4f), {1, 0}, {1 + 2 * t, p}, {2, 1});
        Array k_raw = mx::slice(rand_bf16({2 * t + 1, p}, rng, 0.4f), {1, 0}, {1 + 2 * t, p}, {2, 1});
        Array v_raw = mx::slice(rand_bf16({2 * t + 1, p}, rng, 0.4f), {1, 0}, {1 + 2 * t, p}, {2, 1});
        Array f_raw = mx::slice(rand_bf16({2 * t + 1, p}, rng, 0.4f), {1, 0}, {1 + 2 * t, p}, {2, 1});
        Array g_raw = mx::slice(rand_bf16({2 * t + 1, p}, rng, 0.4f), {1, 0}, {1 + 2 * t, p}, {2, 1});
        Array b_raw = mx::slice(rand_bf16({2 * t + 1, h}, rng, 0.4f), {1, 0}, {1 + 2 * t, h}, {2, 1});
        const Array& s_cur = (t == 127) ? s0_unaligned : s0;
        const Array& wq_cur = (t == 127) ? w_q_3d : w_q;
        const Array& wk_cur = (t == 127) ? w_k_3d : w_k;
        const Array& wv_cur = (t == 127) ? w_v_3d : w_v;

        const uint64_t before_on = kda_percore_v_epilogue_dispatch_count();
        auto fused_on = vf_bailing_kda_fused_gated_metal(
            q_raw, k_raw, v_raw, f_raw, b_raw, g_raw,
            cq0, ck0, cv0, wq_cur, wk_cur, wv_cur, a_log, dt_bias, o_norm, s_cur,
            h, d, q_scale, eps, lb, true, true, true);
        const uint64_t after_on = kda_percore_v_epilogue_dispatch_count();
        check(after_on == before_on + 1,
              "H=64 T=" + std::to_string(t) + " must increment percore_v_epilogue counter by 1");

        KdaFusedGatedResult fused_off{Array(0.0f), Array(0.0f), Array(0.0f), Array(0.0f), Array(0.0f)};
        {
            ScopedEnvVar disable_epi("VESPERFORGE_BAILING_KDA_FUSED_EPILOGUE", "0");
            const uint64_t before_off = kda_percore_v_epilogue_dispatch_count();
            fused_off = vf_bailing_kda_fused_gated_metal(
                q_raw, k_raw, v_raw, f_raw, b_raw, g_raw,
                cq0, ck0, cv0, wq_cur, wk_cur, wv_cur, a_log, dt_bias, o_norm, s_cur,
                h, d, q_scale, eps, lb, true, true, true);
            check(kda_percore_v_epilogue_dispatch_count() == before_off,
                  "ENV=0 must not dispatch percore_v_epilogue");
        }
        check(bits_equal(fused_on.gated, fused_off.gated),
              "percore_v_epilogue gated must match ENV=0 at 0 ULP");
        check(bits_equal(fused_on.state_out, fused_off.state_out),
              "percore_v_epilogue state_out must match ENV=0 at 0 ULP");
        check(bits_equal(fused_on.next_cq, fused_off.next_cq) &&
                  bits_equal(fused_on.next_ck, fused_off.next_ck) &&
                  bits_equal(fused_on.next_cv, fused_off.next_cv),
              "percore_v_epilogue conv states must match ENV=0 at 0 ULP");

        // 2b. qNaN poison pool physical buffer reuse check on T=127 (tail tile sg=7..31 idle).
        if (t == 127) {
            mx::eval({fused_off.gated, fused_off.state_out, fused_off.next_cv});
            mx::synchronize();
            std::set<uintptr_t> poisoned_gated, poisoned_state, poisoned_cv;
            mx::clear_cache();
            {
                const std::vector<float> nan_g(static_cast<size_t>(t) * p, std::numeric_limits<float>::quiet_NaN());
                const std::vector<float> nan_s(static_cast<size_t>(h) * d * d, std::numeric_limits<float>::quiet_NaN());
                const std::vector<float> nan_c(static_cast<size_t>(3) * p, std::numeric_limits<float>::quiet_NaN());
                std::vector<Array> junk_g, junk_s, junk_c;
                for (int i = 0; i < 8; ++i) {
                    junk_g.push_back(mx::astype(Array(nan_g.data(), {t, p}, mx::float32), mx::bfloat16));
                    junk_s.push_back(Array(nan_s.data(), {h, d, d}, mx::float32));
                    junk_c.push_back(mx::astype(Array(nan_c.data(), {3, p}, mx::float32), mx::bfloat16));
                }
                mx::eval(junk_g);
                mx::eval(junk_s);
                mx::eval(junk_c);
                mx::synchronize();
                for (const auto& a : junk_g) poisoned_gated.insert(reinterpret_cast<uintptr_t>(a.data<void>()));
                for (const auto& a : junk_s) poisoned_state.insert(reinterpret_cast<uintptr_t>(a.data<void>()));
                for (const auto& a : junk_c) poisoned_cv.insert(reinterpret_cast<uintptr_t>(a.data<void>()));
            }
            auto poisoned_res = vf_bailing_kda_fused_gated_metal(
                q_raw, k_raw, v_raw, f_raw, b_raw, g_raw,
                cq0, ck0, cv0, wq_cur, wk_cur, wv_cur, a_log, dt_bias, o_norm, s_cur,
                h, d, q_scale, eps, lb, true, true, true);
            mx::eval({poisoned_res.gated, poisoned_res.state_out, poisoned_res.next_cv});
            mx::synchronize();
            check(poisoned_gated.contains(reinterpret_cast<uintptr_t>(poisoned_res.gated.data<void>())),
                  "percore_v_gated T=127 gated must reuse a poisoned buffer");
            check(poisoned_state.contains(reinterpret_cast<uintptr_t>(poisoned_res.state_out.data<void>())),
                  "percore_v_gated T=127 state_out must reuse a poisoned buffer");
            check(poisoned_cv.contains(reinterpret_cast<uintptr_t>(poisoned_res.next_cv.data<void>())),
                  "percore_v_gated T=127 next_cv must reuse a poisoned buffer");
            check(all_finite(poisoned_res.gated) && all_finite(poisoned_res.state_out) &&
                      all_finite(poisoned_res.next_cv),
                  "percore_v_gated T=127 poisoned-pool outputs must be finite");
            check(bits_equal(poisoned_res.gated, fused_off.gated) &&
                      bits_equal(poisoned_res.state_out, fused_off.state_out) &&
                      bits_equal(poisoned_res.next_cv, fused_off.next_cv),
                  "percore_v_gated T=127 poisoned-pool outputs must match ref at 0 ULP");
        }
    }

    // 3. Non-default dtypes (true float16 and float32 inputs incl. g_raw/o_norm/state_in + 3D conv)
    // and real kda_layer_forward call chain.
    for (mx::Dtype dt : {mx::float16, mx::float32}) {
        const int t = 64;
        Array q_dt = mx::astype(rand_bf16({t, p}, rng, 0.3f), dt);
        Array k_dt = mx::astype(rand_bf16({t, p}, rng, 0.3f), dt);
        Array v_dt = mx::astype(rand_bf16({t, p}, rng, 0.3f), dt);
        Array f_dt = mx::astype(rand_bf16({t, p}, rng, 0.3f), dt);
        Array g_dt = mx::astype(rand_bf16({t, p}, rng, 0.3f), dt);
        Array b_dt = mx::astype(rand_bf16({t, h}, rng, 0.3f), dt);
        Array on_dt = mx::astype(o_norm, dt);
        Array s_dt = mx::astype(s0, dt);

        const uint64_t before = kda_percore_v_epilogue_dispatch_count();
        auto res_on = vf_bailing_kda_fused_gated_metal(
            q_dt, k_dt, v_dt, f_dt, b_dt, g_dt,
            cq0, ck0, cv0, w_q_3d, w_k_3d, w_v_3d, a_log, dt_bias, on_dt, s_dt,
            h, d, q_scale, eps, lb, true, true, true);
        check(kda_percore_v_epilogue_dispatch_count() == before + 1,
              "percore_v_epilogue non-bf16 dtype must dispatch");
        KdaFusedGatedResult res_off{Array(0.0f), Array(0.0f), Array(0.0f), Array(0.0f), Array(0.0f)};
        {
            ScopedEnvVar disable_epi("VESPERFORGE_BAILING_KDA_FUSED_EPILOGUE", "0");
            res_off = vf_bailing_kda_fused_gated_metal(
                q_dt, k_dt, v_dt, f_dt, b_dt, g_dt,
                cq0, ck0, cv0, w_q_3d, w_k_3d, w_v_3d, a_log, dt_bias, on_dt, s_dt,
                h, d, q_scale, eps, lb, true, true, true);
        }
        check(bits_equal(res_on.gated, res_off.gated) &&
                  bits_equal(res_on.state_out, res_off.state_out) &&
                  bits_equal(res_on.next_cv, res_off.next_cv),
              "percore_v_epilogue float16/float32 inputs + 3D conv must match ENV=0 at 0 ULP");
    }
    {
        BailingV3Config cfg = BailingV3Config::mini_air();
        cfg.num_heads = 64;
        cfg.head_dim = 128;
        cfg.hidden_size = 64;
        auto kda = build_synth_kda(cfg, rng);
        KdaLayerState st_on(cfg.num_heads, cfg.head_dim, cfg.conv_history_len());
        KdaLayerState st_off = st_on;
        Array x_in = rand_bf16({64, cfg.hidden_size}, rng, 0.3f);

        const uint64_t before = kda_percore_v_epilogue_dispatch_count();
        Array out_on = kda_layer_forward(x_in, kda, st_on, cfg, true, false);
        check(kda_percore_v_epilogue_dispatch_count() == before + 1,
              "kda_layer_forward H=64 T=64 must dispatch percore_v_epilogue");

        Array out_off(0.0f);
        {
            ScopedEnvVar disable_epi("VESPERFORGE_BAILING_KDA_FUSED_EPILOGUE", "0");
            out_off = kda_layer_forward(x_in, kda, st_off, cfg, true, false);
        }
        check(bits_equal(out_on, out_off) && bits_equal(st_on.recurrent, st_off.recurrent),
              "kda_layer_forward fused epilogue must match ENV=0 at 0 ULP");
    }

    // 4. H=32 (Air, CB=32) fallback must not dispatch percore_v_epilogue and must match 0-ULP.
    {
        const int h32 = 32, p32 = h32 * d;
        Array q32 = rand_bf16({64, p32}, rng, 0.3f);
        Array k32 = rand_bf16({64, p32}, rng, 0.3f);
        Array v32 = rand_bf16({64, p32}, rng, 0.3f);
        Array f32 = rand_bf16({64, p32}, rng, 0.3f);
        Array b32 = rand_bf16({64, h32}, rng, 0.3f);
        Array g32 = rand_bf16({64, p32}, rng, 0.3f);
        Array cq32 = rand_bf16({3, p32}, rng, 0.3f);
        Array ck32 = rand_bf16({3, p32}, rng, 0.3f);
        Array cv32 = rand_bf16({3, p32}, rng, 0.3f);
        Array wq32 = rand_bf16({p32, 4}, rng, 0.3f);
        Array wk32 = rand_bf16({p32, 4}, rng, 0.3f);
        Array wv32 = rand_bf16({p32, 4}, rng, 0.3f);
        Array al32 = rand_f32({h32}, rng, 0.2f);
        Array dt32 = rand_f32({p32}, rng, 0.2f);
        Array s32 = rand_f32({h32, d, d}, rng, 0.1f);

        const uint64_t before = kda_percore_v_epilogue_dispatch_count();
        auto res32 = vf_bailing_kda_fused_gated_metal(
            q32, k32, v32, f32, b32, g32, cq32, ck32, cv32, wq32, wk32, wv32,
            al32, dt32, o_norm, s32, h32, d, q_scale, eps, lb, true, true, true);
        KdaFusedResult ref32 = vf_bailing_kda_fused_metal(
            q32, k32, v32, f32, b32, cq32, ck32, cv32, wq32, wk32, wv32,
            al32, dt32, s32, h32, d, q_scale, eps, lb, true, true, true);
        Array g_ref32 = vf_bailing_kda_output_gate_metal(ref32.o_f32, g32, o_norm, h32, d, eps);
        check(kda_percore_v_epilogue_dispatch_count() == before,
              "H=32 must fall back without dispatching percore_v_epilogue");
        check(bits_equal(res32.gated, g_ref32) && bits_equal(res32.state_out, ref32.state_out),
              "H=32 fallback must match unfused reference at 0 ULP");
    }

    // 5. Direct host validation guards on vf_bailing_kda_recurrence_percore_v_gated_metal.
    {
        bool threw_t0 = false;
        try {
            (void)vf_bailing_kda_recurrence_percore_v_gated_metal(
                mx::zeros({0, h, d}, mx::float32), mx::zeros({0, h, d}, mx::float32),
                mx::zeros({0, h, d}, mx::float32), mx::zeros({0, h}, mx::float32),
                mx::zeros({0, p}, mx::bfloat16), cv0, w_v,
                mx::zeros({0, p}, mx::bfloat16), o_norm, s0, eps);
        } catch (const std::invalid_argument&) {
            threw_t0 = true;
        }
        check(threw_t0, "percore_v_gated direct call must reject seq_len == 0");

        bool threw_bad_dtype = false;
        try {
            (void)vf_bailing_kda_recurrence_percore_v_gated_metal(
                mx::zeros({4, h, d}, mx::int32), mx::zeros({4, h, d}, mx::float32),
                mx::zeros({4, h, d}, mx::float32), mx::zeros({4, h}, mx::float32),
                mx::zeros({4, p}, mx::bfloat16), cv0, w_v,
                mx::zeros({4, p}, mx::bfloat16), o_norm, s0, eps);
        } catch (const std::invalid_argument&) {
            threw_bad_dtype = true;
        }
        check(threw_bad_dtype, "percore_v_gated direct call must reject non-float dtype");
    }

    std::cout << "PASS test_percore_v_epilogue_zero_ulp_and_controls\n";
}

void test_cohort_batch_zero_ulp_and_controls() {
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    std::mt19937 rng(7007);

    const int h = 64;
    const int d = 128;
    const int p = h * d;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(d));
    const float eps = 1e-6f;
    const float lb = -5.0f;

    BailingV3Config cfg = BailingV3Config::mini_air();
    cfg.num_heads = h;
    cfg.head_dim = d;
    cfg.rms_norm_eps = eps;
    cfg.kda_lower_bound = lb;

    KdaLayerWeights lw;
    lw.q_conv1d = rand_bf16({p, 1, 4}, rng, 0.3f);
    lw.k_conv1d = rand_bf16({p, 1, 4}, rng, 0.3f);
    lw.v_conv1d = rand_bf16({p, 1, 4}, rng, 0.3f);
    lw.a_log = rand_f32({h}, rng, 0.2f);
    lw.dt_bias = rand_f32({p}, rng, 0.2f);
    lw.o_norm = rand_bf16({d}, rng, 1.0f);

    for (int width : {2, 3, 4}) {
        for (int t_lane : {1, 5}) {
            const int total_t = width * t_lane;
            // Exercise true float16 (W=2 T=1), true float32 (W=3 T=1), and lazy stride > 1 slices (rest).
            Array q_raw = (width == 2 && t_lane == 1)
                ? mx::astype(rand_bf16({total_t, p}, rng, 0.4f), mx::float16)
                : ((width == 3 && t_lane == 1)
                       ? mx::astype(rand_bf16({total_t, p}, rng, 0.4f), mx::float32)
                       : mx::slice(rand_bf16({2 * total_t + 1, p}, rng, 0.4f), {1, 0}, {1 + 2 * total_t, p}, {2, 1}));
            Array k_raw = (width == 2 && t_lane == 1)
                ? mx::astype(rand_bf16({total_t, p}, rng, 0.4f), mx::float16)
                : rand_bf16({total_t, p}, rng, 0.4f);
            Array v_raw = (width == 2 && t_lane == 1)
                ? mx::astype(rand_bf16({total_t, p}, rng, 0.4f), mx::float16)
                : rand_bf16({total_t, p}, rng, 0.4f);
            Array f_raw = (width == 2 && t_lane == 1)
                ? mx::astype(rand_bf16({total_t, p}, rng, 0.4f), mx::float16)
                : rand_bf16({total_t, p}, rng, 0.4f);
            Array g_raw = (width == 2 && t_lane == 1)
                ? mx::astype(rand_bf16({total_t, p}, rng, 0.4f), mx::float16)
                : ((width == 3 && t_lane == 1)
                       ? mx::astype(rand_bf16({total_t, p}, rng, 0.4f), mx::float32)
                       : mx::slice(rand_bf16({2 * total_t + 1, p}, rng, 0.4f), {1, 0}, {1 + 2 * total_t, p}, {2, 1}));
            Array b_raw = (width == 2 && t_lane == 1)
                ? mx::astype(rand_bf16({total_t, h}, rng, 0.4f), mx::float16)
                : rand_bf16({total_t, h}, rng, 0.4f);

            KdaLayerWeights lw_cur = lw;
            if (width == 2 && t_lane == 1) {
                lw_cur.o_norm = mx::astype(lw.o_norm, mx::float16);
            } else if (width == 3 && t_lane == 1) {
                lw_cur.o_norm = mx::astype(lw.o_norm, mx::float32);
            }

            std::vector<KdaLayerState> st_cand, st_ref, st_init;
            for (int w = 0; w < width; ++w) {
                KdaLayerState s(h, d, 3);
                s.conv_q = rand_bf16({3, p}, rng, 0.3f);
                s.conv_k = rand_bf16({3, p}, rng, 0.3f);
                s.conv_v = rand_bf16({3, p}, rng, 0.3f);
                // Lane 0 uses true 4B non-16B-aligned state_in (offset % 16 == 4).
                s.recurrent = (w == 0)
                    ? mx::reshape(mx::slice(rand_f32({h * d * d + 1}, rng, 0.1f), {1}, {h * d * d + 1}), {h, d, d})
                    : rand_f32({h, d, d}, rng, 0.1f);
                mx::eval({s.conv_q, s.conv_k, s.conv_v, s.recurrent});
                st_cand.push_back(s);
                st_ref.push_back(s);
                st_init.push_back(s);
            }

            check(kda_cohort_eligible(width, t_lane, d),
                  "W=" + std::to_string(width) + " T=" + std::to_string(t_lane) + " must be cohort-eligible");
            const uint64_t before = kda_cohort_dispatch_count();
            std::array<KdaLayerState*, 4> ptrs = {nullptr, nullptr, nullptr, nullptr};
            for (int w = 0; w < width; ++w) ptrs[static_cast<size_t>(w)] = &st_cand[static_cast<size_t>(w)];
            Array g_cand = vf_bailing_kda_cohort_apply_lanes(
                q_raw, k_raw, v_raw, f_raw, b_raw, g_raw,
                lw_cur, ptrs, width, t_lane, cfg, true, true);
            check(kda_cohort_dispatch_count() == before + 1,
                  "cohort apply_lanes must increment cohort counter by 1");

            // Non-mutating verify mode (write_conv_state=false, write_state=false).
            std::vector<KdaLayerState> st_ver = st_init;
            std::array<KdaLayerState*, 4> vptrs = {nullptr, nullptr, nullptr, nullptr};
            for (int w = 0; w < width; ++w) vptrs[static_cast<size_t>(w)] = &st_ver[static_cast<size_t>(w)];
            Array g_ver = vf_bailing_kda_cohort_apply_lanes(
                q_raw, k_raw, v_raw, f_raw, b_raw, g_raw,
                lw_cur, vptrs, width, t_lane, cfg, false, false);
            check(bits_equal(g_ver, g_cand),
                  "cohort non-mutating verify output must match mutating output at 0 ULP");
            for (int w = 0; w < width; ++w) {
                check(bits_equal(st_ver[static_cast<size_t>(w)].recurrent, st_init[static_cast<size_t>(w)].recurrent) &&
                          bits_equal(st_ver[static_cast<size_t>(w)].conv_q, st_init[static_cast<size_t>(w)].conv_q) &&
                          bits_equal(st_ver[static_cast<size_t>(w)].conv_k, st_init[static_cast<size_t>(w)].conv_k) &&
                          bits_equal(st_ver[static_cast<size_t>(w)].conv_v, st_init[static_cast<size_t>(w)].conv_v),
                      "cohort non-mutating verify must leave lane states untouched");
            }

            // Per-lane baseline control.
            std::vector<Array> g_refs;
            for (int w = 0; w < width; ++w) {
                const int s0 = w * t_lane;
                const int s1 = s0 + t_lane;
                auto& sr = st_ref[static_cast<size_t>(w)];
                auto r = vf_bailing_kda_prework_recurrence_stock_metal(
                    mx::slice(q_raw, {s0, 0}, {s1, p}),
                    mx::slice(k_raw, {s0, 0}, {s1, p}),
                    mx::slice(v_raw, {s0, 0}, {s1, p}),
                    mx::slice(f_raw, {s0, 0}, {s1, p}),
                    mx::slice(b_raw, {s0, 0}, {s1, h}),
                    sr.conv_q, sr.conv_k, sr.conv_v,
                    lw_cur.q_conv1d, lw_cur.k_conv1d, lw_cur.v_conv1d,
                    lw_cur.a_log, lw_cur.dt_bias, sr.recurrent,
                    h, d, q_scale, eps, lb, true, true, true);
                sr.conv_q = r.next_cq;
                sr.conv_k = r.next_ck;
                sr.conv_v = r.next_cv;
                sr.recurrent = r.state_out;
                g_refs.push_back(vf_bailing_kda_output_gate_metal(
                    r.o_f32, mx::slice(g_raw, {s0, 0}, {s1, p}), lw_cur.o_norm, h, d, eps));
            }
            Array g_ref = mx::concatenate(g_refs, 0);
            check(bits_equal(g_cand, g_ref),
                  "cohort W=" + std::to_string(width) + " T=" + std::to_string(t_lane) + " gated 0-ULP");
            for (int w = 0; w < width; ++w) {
                check(bits_equal(st_cand[static_cast<size_t>(w)].recurrent, st_ref[static_cast<size_t>(w)].recurrent) &&
                          bits_equal(st_cand[static_cast<size_t>(w)].conv_q, st_ref[static_cast<size_t>(w)].conv_q) &&
                          bits_equal(st_cand[static_cast<size_t>(w)].conv_k, st_ref[static_cast<size_t>(w)].conv_k) &&
                          bits_equal(st_cand[static_cast<size_t>(w)].conv_v, st_ref[static_cast<size_t>(w)].conv_v),
                      "cohort W=" + std::to_string(width) + " lane " + std::to_string(w) + " state 0-ULP");
            }

            // qNaN poison pool physical buffer reuse check on W=4 T=1 and W=2 T=5.
            if ((width == 4 && t_lane == 1) || (width == 2 && t_lane == 5)) {
                mx::eval(g_ref);
                mx::synchronize();
                std::vector<Array> conv_parts;
                std::array<const Array*, 4> st_ptrs = {nullptr, nullptr, nullptr, nullptr};
                for (int w = 0; w < width; ++w) {
                    conv_parts.push_back(st_init[static_cast<size_t>(w)].conv_q);
                    conv_parts.push_back(st_init[static_cast<size_t>(w)].conv_k);
                    conv_parts.push_back(st_init[static_cast<size_t>(w)].conv_v);
                    st_ptrs[static_cast<size_t>(w)] = &st_init[static_cast<size_t>(w)].recurrent;
                }
                Array conv_all = mx::concatenate(conv_parts, 0);
                mx::eval(conv_all);
                mx::synchronize();

                std::set<uintptr_t> poisoned_g, poisoned_c, poisoned_s;
                mx::clear_cache();
                {
                    const std::vector<float> nan_g(static_cast<size_t>(total_t) * p, std::numeric_limits<float>::quiet_NaN());
                    const std::vector<float> nan_c(static_cast<size_t>(width) * 9 * p, std::numeric_limits<float>::quiet_NaN());
                    const std::vector<float> nan_s(static_cast<size_t>(h) * d * d, std::numeric_limits<float>::quiet_NaN());
                    std::vector<Array> jg, jc, js;
                    for (int i = 0; i < 8; ++i) {
                        jg.push_back(mx::astype(Array(nan_g.data(), {total_t, p}, mx::float32), mx::bfloat16));
                        jc.push_back(mx::astype(Array(nan_c.data(), {width * 9, p}, mx::float32), mx::bfloat16));
                        js.push_back(Array(nan_s.data(), {h, d, d}, mx::float32));
                    }
                    mx::eval(jg);
                    mx::eval(jc);
                    mx::eval(js);
                    mx::synchronize();
                    for (const auto& a : jg) poisoned_g.insert(reinterpret_cast<uintptr_t>(a.data<void>()));
                    for (const auto& a : jc) poisoned_c.insert(reinterpret_cast<uintptr_t>(a.data<void>()));
                    for (const auto& a : js) poisoned_s.insert(reinterpret_cast<uintptr_t>(a.data<void>()));
                }
                KdaCohortGatedResult coh_p = vf_bailing_kda_cohort_gated_metal(
                    q_raw, k_raw, v_raw, f_raw, b_raw, g_raw, conv_all,
                    lw_cur.q_conv1d, lw_cur.k_conv1d, lw_cur.v_conv1d,
                    lw_cur.a_log, lw_cur.dt_bias, lw_cur.o_norm, st_ptrs,
                    width, t_lane, h, d, q_scale, eps, lb, true, true);
                std::vector<Array> to_ev = {coh_p.gated, coh_p.next_conv};
                for (int w = 0; w < width; ++w) to_ev.push_back(coh_p.state_out[static_cast<size_t>(w)]);
                mx::eval(to_ev);
                mx::synchronize();
                check(poisoned_g.contains(reinterpret_cast<uintptr_t>(coh_p.gated.data<void>())),
                      "cohort poisoned-pool gated must reuse a freed buffer");
                check(poisoned_c.contains(reinterpret_cast<uintptr_t>(coh_p.next_conv.data<void>())),
                      "cohort poisoned-pool next_conv must reuse a freed buffer");
                check(all_finite(coh_p.gated) && all_finite(coh_p.next_conv),
                      "cohort poisoned-pool gated/next_conv must be finite");
                check(bits_equal(coh_p.gated, g_ref),
                      "cohort poisoned-pool gated must match ref at 0 ULP");
                for (int w = 0; w < width; ++w) {
                    check(poisoned_s.contains(reinterpret_cast<uintptr_t>(coh_p.state_out[static_cast<size_t>(w)].data<void>())),
                          "cohort poisoned-pool state_out must reuse a freed buffer");
                    check(all_finite(coh_p.state_out[static_cast<size_t>(w)]),
                          "cohort poisoned-pool state_out must be finite");
                    check(bits_equal(coh_p.state_out[static_cast<size_t>(w)], st_ref[static_cast<size_t>(w)].recurrent),
                          "cohort poisoned-pool state_out must match ref at 0 ULP");
                }
            }
        }
    }

    // ENV=0, direct host validation guards, and CPU fallback negative checks.
    {
        ScopedEnvVar disable_cohort("VESPERFORGE_BAILING_KDA_COHORT", "0");
        check(!kda_cohort_eligible(4, 1, 128), "VESPERFORGE_BAILING_KDA_COHORT=0 must disable cohort");
    }
    {
        KdaLayerState s0(h, d, 3);
        std::array<KdaLayerState*, 4> bad_ptrs = {&s0, nullptr, nullptr, nullptr};
        Array z_tp = mx::zeros({2, p}, mx::bfloat16);
        Array z_th = mx::zeros({2, h}, mx::bfloat16);
        bool threw_null = false;
        try {
            (void)vf_bailing_kda_cohort_apply_lanes(
                z_tp, z_tp, z_tp, z_tp, z_th, z_tp, lw, bad_ptrs, 2, 1, cfg, true, true);
        } catch (const std::invalid_argument&) {
            threw_null = true;
        }
        check(threw_null, "cohort apply_lanes must reject null lane state pointer");

        std::array<KdaLayerState*, 4> ok_ptrs = {&s0, &s0, nullptr, nullptr};
        bool threw_t0 = false;
        try {
            (void)vf_bailing_kda_cohort_apply_lanes(
                z_tp, z_tp, z_tp, z_tp, z_th, z_tp, lw, ok_ptrs, 2, 0, cfg, true, true);
        } catch (const std::invalid_argument&) {
            threw_t0 = true;
        }
        check(threw_t0, "cohort apply_lanes must reject t_lane <= 0");

        bool threw_w1 = false;
        try {
            (void)vf_bailing_kda_cohort_apply_lanes(
                z_tp, z_tp, z_tp, z_tp, z_th, z_tp, lw, ok_ptrs, 1, 1, cfg, true, true);
        } catch (const std::invalid_argument&) {
            threw_w1 = true;
        }
        check(threw_w1, "cohort apply_lanes must reject width outside 2..4");

        std::array<const Array*, 4> bad_st = {&s0.recurrent, nullptr, nullptr, nullptr};
        bool threw_gated_null = false;
        try {
            (void)vf_bailing_kda_cohort_gated_metal(
                z_tp, z_tp, z_tp, z_tp, z_th, z_tp, mx::zeros({18, p}, mx::bfloat16),
                lw.q_conv1d, lw.k_conv1d, lw.v_conv1d, lw.a_log, lw.dt_bias, lw.o_norm,
                bad_st, 2, 1, h, d, q_scale, eps, lb, true, true);
        } catch (const std::invalid_argument&) {
            threw_gated_null = true;
        }
        check(threw_gated_null, "cohort_gated_metal must reject null state_in pointer");
    }
    {
        // CPU fallback test with GPU-threshold-eligible geometry (H=64, D=128, T=64).
        ScopedDefaultDevice cpu_guard(mx::Device::cpu);
        check(!kda_cohort_eligible(4, 1, 128), "CPU default device must disable cohort");
        BailingV3Config c_cpu = BailingV3Config::mini_air();
        c_cpu.num_heads = 64;
        c_cpu.head_dim = 128;
        c_cpu.hidden_size = 64;
        auto kda_cpu = build_synth_kda(c_cpu, rng);
        KdaLayerState st_cpu(c_cpu.num_heads, c_cpu.head_dim, c_cpu.conv_history_len());
        const uint64_t epi_before = kda_percore_v_epilogue_dispatch_count();
        const uint64_t coh_before = kda_cohort_dispatch_count();
        Array x_cpu = rand_bf16({64, c_cpu.hidden_size}, rng, 0.3f);
        Array out_cpu = kda_layer_forward(x_cpu, kda_cpu, st_cpu, c_cpu, true, false);
        mx::eval({out_cpu, st_cpu.recurrent});
        check(all_finite(out_cpu) && all_finite(st_cpu.recurrent),
              "CPU fallback kda_layer_forward H=64 D=128 T=64 must be finite");
        check(kda_percore_v_epilogue_dispatch_count() == epi_before &&
                  kda_cohort_dispatch_count() == coh_before,
              "CPU fallback H=64 D=128 T=64 must not dispatch Metal KDA kernels");
    }

    std::cout << "PASS test_cohort_batch_zero_ulp_and_controls\n";
}

void test_kda_isolated_special_values() {
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    std::mt19937 rng(8008);

    const int h = 64;
    const int d = 128;
    const int p = h * d;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(d));
    const float eps = 1e-6f;
    const float lb = -5.0f;

    Array w_q = rand_bf16({p, 4}, rng, 0.25f);
    Array w_k = rand_bf16({p, 4}, rng, 0.25f);
    Array w_v = rand_bf16({p, 4}, rng, 0.25f);
    Array a_log = rand_f32({h}, rng, 0.2f);
    Array dt_bias = rand_f32({p}, rng, 0.2f);
    Array o_norm = rand_bf16({d}, rng, 1.0f);

    // Isolate qNaN on head 0 (step 10), finite special values (+0/-0, subnormal, large finite) on heads 1..3,
    // raw BF16 edge bit patterns (0x0001, 0x0080, 0x7f7f, 0xff7f) on head 4, and normal random on heads 5..63.
    const int t = 64;
    std::vector<uint16_t> v_bits(static_cast<size_t>(t) * p, 0);
    std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
    auto f32_to_bf16_bits = [](float f) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &f, sizeof(u));
        return static_cast<uint16_t>(u >> 16);
    };
    const uint16_t bf16_qnan = 0x7fc0u;
    const uint16_t bf16_edge[4] = {0x0001u, 0x0080u, 0x7f7fu, 0xff7fu};
    for (int step = 0; step < t; ++step) {
        for (int head = 0; head < h; ++head) {
            const size_t base = static_cast<size_t>(step) * p + static_cast<size_t>(head) * d;
            for (int col = 0; col < d; ++col) {
                if (head == 0) {
                    v_bits[base + col] = (col == 0 && step == 10) ? bf16_qnan : f32_to_bf16_bits(0.1f);
                } else if (head == 1) {
                    v_bits[base + col] = (col % 2 == 0) ? 0x0000u : 0x8000u;
                } else if (head == 2) {
                    v_bits[base + col] = (col % 2 == 0) ? 0x0001u : 0x8001u;
                } else if (head == 3) {
                    v_bits[base + col] = (col % 2 == 0) ? f32_to_bf16_bits(100.0f) : f32_to_bf16_bits(-100.0f);
                } else if (head == 4) {
                    v_bits[base + col] = bf16_edge[col & 3];
                } else {
                    v_bits[base + col] = f32_to_bf16_bits(dist(rng));
                }
            }
        }
    }
    Array v_raw = mx::view(Array(v_bits.data(), {t, p}, mx::uint16), mx::bfloat16);
    Array q_raw = rand_bf16({t, p}, rng, 0.3f);
    Array k_raw = rand_bf16({t, p}, rng, 0.3f);
    Array f_raw = rand_bf16({t, p}, rng, 0.3f);
    Array g_raw = rand_bf16({t, p}, rng, 0.3f);
    Array b_raw = rand_bf16({t, h}, rng, 0.3f);
    Array cq0 = rand_bf16({3, p}, rng, 0.2f);
    Array ck0 = rand_bf16({3, p}, rng, 0.2f);
    Array cv0 = rand_bf16({3, p}, rng, 0.2f);
    Array s0 = rand_f32({h, d, d}, rng, 0.05f);

    const uint64_t epi_before = kda_percore_v_epilogue_dispatch_count();
    KdaFusedGatedResult fused{Array(0.0f), Array(0.0f), Array(0.0f), Array(0.0f), Array(0.0f)};
    {
        ScopedEnvVar disable_prefill_fused("VESPERFORGE_BAILING_KDA_PREFILL_FUSED_COHORT", "0");
        fused = vf_bailing_kda_fused_gated_metal(
            q_raw, k_raw, v_raw, f_raw, b_raw, g_raw,
            cq0, ck0, cv0, w_q, w_k, w_v, a_log, dt_bias, o_norm, s0,
            h, d, q_scale, eps, lb, true, true, true);
    }
    check(kda_percore_v_epilogue_dispatch_count() == epi_before + 1,
          "special values Part 1 must dispatch percore_v_epilogue (+1)");
    KdaFusedGatedResult ref{Array(0.0f), Array(0.0f), Array(0.0f), Array(0.0f), Array(0.0f)};
    {
        ScopedEnvVar disable_epi("VESPERFORGE_BAILING_KDA_FUSED_EPILOGUE", "0");
        ref = vf_bailing_kda_fused_gated_metal(
            q_raw, k_raw, v_raw, f_raw, b_raw, g_raw,
            cq0, ck0, cv0, w_q, w_k, w_v, a_log, dt_bias, o_norm, s0,
            h, d, q_scale, eps, lb, true, true, true);
    }

    // Causal isolation: head 0 steps 0..9 (before step=10 qNaN) must remain finite and 0-ULP.
    Array fused_h0_pre = mx::slice(fused.gated, {0, 0}, {10, d});
    Array ref_h0_pre = mx::slice(ref.gated, {0, 0}, {10, d});
    check(all_finite(fused_h0_pre), "head 0 steps 0..9 before step=10 qNaN must stay finite");
    check(bits_equal(fused_h0_pre, ref_h0_pre), "head 0 steps 0..9 must match ref at 0 ULP");

    // Heads 1..63 (excluding head 4 raw 0x7f7f overflow check only for 0-ULP; heads 1..3 & 5..63 finite)
    Array fused_h1_3 = mx::slice(fused.gated, {0, d}, {t, 4 * d});
    Array ref_h1_3 = mx::slice(ref.gated, {0, d}, {t, 4 * d});
    Array fused_h5_63 = mx::slice(fused.gated, {0, 5 * d}, {t, p});
    Array ref_h5_63 = mx::slice(ref.gated, {0, 5 * d}, {t, p});
    Array fused_h1_63 = mx::slice(fused.gated, {0, d}, {t, p});
    Array ref_h1_63 = mx::slice(ref.gated, {0, d}, {t, p});
    check(all_finite(fused_h1_3) && all_finite(fused_h5_63),
          "isolated qNaN on head 0 must not leak into finite heads 1..3, 5..63");
    check(bits_equal(fused_h1_63, ref_h1_63),
          "special-value heads 1..63 (including BF16 edge bit patterns) must match at 0 ULP");

    // state_out heads 1..3 and 5..63 must remain finite, and heads 1..63 must match at 0 ULP.
    Array s_fused_1_3 = mx::slice(fused.state_out, {1, 0, 0}, {4, d, d});
    Array s_fused_5_63 = mx::slice(fused.state_out, {5, 0, 0}, {h, d, d});
    Array s_fused_1_63 = mx::slice(fused.state_out, {1, 0, 0}, {h, d, d});
    Array s_ref_1_63 = mx::slice(ref.state_out, {1, 0, 0}, {h, d, d});
    check(all_finite(s_fused_1_3) && all_finite(s_fused_5_63),
          "state_out heads 1..3, 5..63 must stay finite");
    check(bits_equal(s_fused_1_63, s_ref_1_63),
          "state_out heads 1..63 must match ref at 0 ULP");

    // Head 0 at step >= 10 must contain NaN in both fused and ref.
    Array h0_nan = mx::any(mx::isnan(mx::astype(mx::slice(fused.gated, {10, 0}, {t, d}), mx::float32)));
    mx::eval(h0_nan);
    check(h0_nan.item<bool>(), "head 0 must preserve injected qNaN");

    // Also test lane-isolated qNaN on cohort W=2 T=2 (lane 0 head 0 has qNaN, lane 0 heads 1..63 & lane 1 finite).
    BailingV3Config cfg = BailingV3Config::mini_air();
    cfg.num_heads = h;
    cfg.head_dim = d;
    cfg.rms_norm_eps = eps;
    cfg.kda_lower_bound = lb;
    KdaLayerWeights lw;
    lw.q_conv1d = w_q; lw.k_conv1d = w_k; lw.v_conv1d = w_v;
    lw.a_log = a_log; lw.dt_bias = dt_bias; lw.o_norm = o_norm;

    std::vector<uint16_t> vc_bits(static_cast<size_t>(4) * p, f32_to_bf16_bits(0.1f));
    for (int col = 0; col < p; ++col) {
        vc_bits[col] = (col == 0) ? bf16_qnan : f32_to_bf16_bits(0.1f);
        vc_bits[p + col] = f32_to_bf16_bits(0.1f);
        vc_bits[2 * p + col] = (col % 2 == 0) ? 0x0001u : 0x8000u;
        vc_bits[3 * p + col] = (col % 2 == 0) ? f32_to_bf16_bits(100.0f) : f32_to_bf16_bits(-100.0f);
    }
    Array vc_raw = mx::view(Array(vc_bits.data(), {4, p}, mx::uint16), mx::bfloat16);
    Array qc_raw = rand_bf16({4, p}, rng, 0.3f);
    Array kc_raw = rand_bf16({4, p}, rng, 0.3f);
    Array fc_raw = rand_bf16({4, p}, rng, 0.3f);
    Array gc_raw = rand_bf16({4, p}, rng, 0.3f);
    Array bc_raw = rand_bf16({4, h}, rng, 0.3f);

    KdaLayerState sl0(h, d, 3), sl1(h, d, 3);
    sl0.conv_q = cq0; sl0.conv_k = ck0; sl0.conv_v = cv0; sl0.recurrent = s0;
    sl1.conv_q = cq0; sl1.conv_k = ck0; sl1.conv_v = cv0; sl1.recurrent = s0;
    KdaLayerState ref_l1 = sl1;
    std::array<KdaLayerState*, 4> cptrs = {&sl0, &sl1, nullptr, nullptr};
    const uint64_t coh_before = kda_cohort_dispatch_count();
    Array g_coh = vf_bailing_kda_cohort_apply_lanes(
        qc_raw, kc_raw, vc_raw, fc_raw, bc_raw, gc_raw, lw, cptrs, 2, 2, cfg, true, true);
    check(kda_cohort_dispatch_count() == coh_before + 1,
          "special values Part 2 must dispatch cohort (+1)");
    Array g_coh_l0_h0 = mx::slice(g_coh, {0, 0}, {2, d});
    Array g_coh_l0_h1_63 = mx::slice(g_coh, {0, d}, {2, p});
    Array g_coh_l1 = mx::slice(g_coh, {2, 0}, {4, p});

    Array l0_h0_nan = mx::any(mx::isnan(mx::astype(g_coh_l0_h0, mx::float32)));
    mx::eval(l0_h0_nan);
    check(l0_h0_nan.item<bool>(), "cohort lane 0 head 0 must preserve injected qNaN");
    check(all_finite(g_coh_l0_h1_63),
          "cohort lane 0 head 0 qNaN must not leak into lane 0 heads 1..63");

    auto r_l1 = vf_bailing_kda_prework_recurrence_stock_metal(
        mx::slice(qc_raw, {2, 0}, {4, p}), mx::slice(kc_raw, {2, 0}, {4, p}),
        mx::slice(vc_raw, {2, 0}, {4, p}), mx::slice(fc_raw, {2, 0}, {4, p}),
        mx::slice(bc_raw, {2, 0}, {4, h}),
        ref_l1.conv_q, ref_l1.conv_k, ref_l1.conv_v, w_q, w_k, w_v, a_log, dt_bias, ref_l1.recurrent,
        h, d, q_scale, eps, lb, true, true, true);
    Array g_ref_l1 = vf_bailing_kda_output_gate_metal(
        r_l1.o_f32, mx::slice(gc_raw, {2, 0}, {4, p}), o_norm, h, d, eps);
    check(all_finite(g_coh_l1), "cohort qNaN in lane 0 must not leak into lane 1");
    check(bits_equal(g_coh_l1, g_ref_l1) && bits_equal(sl1.recurrent, r_l1.state_out),
          "cohort lane 1 finite special values must match per-lane ref at 0 ULP");

    std::cout << "PASS test_kda_isolated_special_values\n";
}

void test_cohort_commit_zero_ulp_and_controls() {
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    std::mt19937 rng(9053);

    const int h = 32;
    const int d = 128;
    const int p = h * d;
    const float eps = 1e-6f;
    const float lb = -5.0f;

    BailingV3Config cfg = BailingV3Config::mini_air();
    cfg.num_heads = h;
    cfg.head_dim = d;
    cfg.hidden_size = 64;
    cfg.short_conv_kernel_size = 4;
    cfg.rms_norm_eps = eps;
    cfg.kda_lower_bound = lb;
    auto lw = build_synth_kda(cfg, rng);

    auto make_offset4_bf16 = [&](const mx::Shape& shape, float scale) -> Array {
        size_t n = 1;
        for (int dim : shape) n *= static_cast<size_t>(dim);
        // 2 bf16 elements = 4 bytes -> offset() == 4u
        Array flat = rand_bf16({static_cast<int>(n + 2)}, rng, scale);
        Array sliced = mx::slice(flat, {2}, {static_cast<int>(n + 2)});
        Array reshaped = mx::reshape(sliced, shape);
        mx::eval(reshaped);
        check(reshaped.offset() == 4u, "1D flat bf16 slice must have offset() == 4u");
        return reshaped;
    };
    auto make_offset4_f32 = [&](const mx::Shape& shape, float scale) -> Array {
        size_t n = 1;
        for (int dim : shape) n *= static_cast<size_t>(dim);
        // 1 float32 element = 4 bytes -> offset() == 4u
        Array flat = rand_f32({static_cast<int>(n + 1)}, rng, scale);
        Array sliced = mx::slice(flat, {1}, {static_cast<int>(n + 1)});
        Array reshaped = mx::reshape(sliced, shape);
        mx::eval(reshaped);
        check(reshaped.offset() == 4u, "1D flat f32 slice must have offset() == 4u");
        return reshaped;
    };

    // 1. 1D flat 4B-offset slices (offset() == 4u) across W in {2, 3, 4} + heterogeneous kept + narrowing W=4->3->2.
    const std::array<std::pair<int, std::array<int, 4>>, 4> cases = {{
        {4, {2, 1, 0, 2}},
        {3, {2, 1, 0, 0}},
        {2, {1, 2, 0, 0}},
        {4, {0, 0, 0, 0}},
    }};
    for (const auto& [width, kept] : cases) {
        const int t0 = 2;
        const int total_t = width * t0;
        KdaCohortReplayRecord crec;
        crec.q_raw = make_offset4_bf16({total_t, p}, 0.35f);
        crec.k_raw = make_offset4_bf16({total_t, p}, 0.35f);
        crec.v_raw = make_offset4_bf16({total_t, p}, 0.35f);
        crec.f_raw = make_offset4_bf16({total_t, p}, 0.35f);
        crec.b_raw = make_offset4_bf16({total_t, h}, 0.35f);
        crec.width = width;
        crec.t0 = t0;

        std::vector<KdaLayerState> st_coh, st_ref;
        st_coh.reserve(static_cast<size_t>(width));
        st_ref.reserve(static_cast<size_t>(width));
        for (int w = 0; w < width; ++w) {
            KdaLayerState st(h, d, 3);
            st.conv_q = make_offset4_bf16({3, p}, 0.25f);
            st.conv_k = make_offset4_bf16({3, p}, 0.25f);
            st.conv_v = make_offset4_bf16({3, p}, 0.25f);
            st.recurrent = make_offset4_f32({h, d, d}, 0.1f);
            st_coh.push_back(st);
            st_ref.push_back(st);
        }

        std::array<KdaLayerState*, 4> ptrs = {nullptr, nullptr, nullptr, nullptr};
        for (int w = 0; w < width; ++w) {
            ptrs[static_cast<size_t>(w)] = &st_coh[static_cast<size_t>(w)];
        }
        bool any_kept = false;
        for (int w = 0; w < width; ++w) {
            if (kept[static_cast<size_t>(w)] > 0) any_kept = true;
        }
        const uint64_t before = kda_cohort_commit_dispatch_count();
        vf_bailing_kda_cohort_commit_lanes(crec, lw, ptrs, kept, cfg);
        const uint64_t after = kda_cohort_commit_dispatch_count();
        check(after == before + (any_kept ? 1u : 0u),
              "cohort commit_lanes dispatch count mismatch for W=" + std::to_string(width));

        // Reference via per-lane kda_commit_replay with ENV=0
        {
            ScopedEnvVar disable_commit("VESPERFORGE_BAILING_KDA_COHORT_COMMIT", "0");
            check(!kda_cohort_commit_eligible(width, t0, d),
                  "VESPERFORGE_BAILING_KDA_COHORT_COMMIT=0 must disable cohort commit");
            for (int w = 0; w < width; ++w) {
                const int s0 = w * t0;
                const int s1 = s0 + t0;
                KdaReplayRecord rec;
                rec.q_raw = mx::slice(crec.q_raw, {s0, 0}, {s1, p});
                rec.k_raw = mx::slice(crec.k_raw, {s0, 0}, {s1, p});
                rec.v_raw = mx::slice(crec.v_raw, {s0, 0}, {s1, p});
                rec.f_raw = mx::slice(crec.f_raw, {s0, 0}, {s1, p});
                rec.b_raw = mx::slice(crec.b_raw, {s0, 0}, {s1, h});
                kda_commit_replay(st_ref[static_cast<size_t>(w)], lw, cfg, rec,
                                  kept[static_cast<size_t>(w)]);
            }
        }
        for (int w = 0; w < width; ++w) {
            check(bits_equal(st_coh[static_cast<size_t>(w)].conv_q,
                             st_ref[static_cast<size_t>(w)].conv_q) &&
                      bits_equal(st_coh[static_cast<size_t>(w)].conv_k,
                                 st_ref[static_cast<size_t>(w)].conv_k) &&
                      bits_equal(st_coh[static_cast<size_t>(w)].conv_v,
                                 st_ref[static_cast<size_t>(w)].conv_v) &&
                      bits_equal(st_coh[static_cast<size_t>(w)].recurrent,
                                 st_ref[static_cast<size_t>(w)].recurrent),
                  "cohort commit_lanes 4B-offset slice must match per-lane kda_commit_replay at 0 ULP");
        }
    }

    // 2. W=1 must never be eligible for cohort commit (+0 dispatches).
    check(!kda_cohort_commit_eligible(1, 2, d), "W=1 must not be eligible for cohort commit");

    // 3. Cross-lane NaN/Inf/subnormal/-0.0f isolation + poisoned uncommitted tail rows + poisoned pool reuse.
    {
        const int width = 4;
        const int t0 = 2;
        const int total_t = width * t0;
        const std::array<int, 4> kept = {2, 2, 0, 1};
        auto f32_to_bf16_bits = [](float f) -> uint16_t {
            uint32_t u = 0;
            std::memcpy(&u, &f, sizeof(u));
            return static_cast<uint16_t>(u >> 16);
        };
        const uint16_t bf16_qnan = 0x7fc0u;
        const uint16_t bf16_pinf = 0x7f80u;
        const uint16_t bf16_ninf = 0xff80u;

        std::vector<uint16_t> q_bits(static_cast<size_t>(total_t) * p, f32_to_bf16_bits(0.15f));
        std::vector<uint16_t> k_bits(static_cast<size_t>(total_t) * p, f32_to_bf16_bits(-0.15f));
        std::vector<uint16_t> v_bits(static_cast<size_t>(total_t) * p, f32_to_bf16_bits(0.2f));
        std::vector<uint16_t> f_bits(static_cast<size_t>(total_t) * p, f32_to_bf16_bits(0.1f));
        std::vector<uint16_t> b_bits(static_cast<size_t>(total_t) * h, f32_to_bf16_bits(0.05f));

        // Lane 0: finite edge values (subnormal 0x0001, -0.0f 0x8000, normal).
        for (int col = 0; col < p; ++col) {
            v_bits[col] = (col % 3 == 0) ? 0x0001u : ((col % 3 == 1) ? 0x8000u : f32_to_bf16_bits(0.25f));
        }
        // Lane 1 (rows 2, 3): inject qNaN, +Inf, -Inf.
        for (int col = 0; col < p; ++col) {
            v_bits[2 * p + col] = (col % 3 == 0) ? bf16_qnan : ((col % 3 == 1) ? bf16_pinf : bf16_ninf);
            q_bits[2 * p + col] = bf16_qnan;
        }
        // Lane 2 (rows 4, 5, kept=0): poison ALL rows with qNaN -> must be completely untouched.
        for (int r = 4; r < 6; ++r) {
            for (int col = 0; col < p; ++col) {
                q_bits[r * p + col] = bf16_qnan;
                k_bits[r * p + col] = bf16_qnan;
                v_bits[r * p + col] = bf16_qnan;
                f_bits[r * p + col] = bf16_qnan;
            }
            for (int head = 0; head < h; ++head) b_bits[r * h + head] = bf16_qnan;
        }
        // Lane 3 (rows 6, 7, kept=1): row 6 finite, uncommitted tail row 7 poisoned with qNaN -> must stay clean.
        for (int col = 0; col < p; ++col) {
            q_bits[7 * p + col] = bf16_qnan;
            k_bits[7 * p + col] = bf16_qnan;
            v_bits[7 * p + col] = bf16_qnan;
            f_bits[7 * p + col] = bf16_qnan;
        }
        for (int head = 0; head < h; ++head) b_bits[7 * h + head] = bf16_qnan;

        KdaCohortReplayRecord crec;
        crec.q_raw = mx::view(Array(q_bits.data(), {total_t, p}, mx::uint16), mx::bfloat16);
        crec.k_raw = mx::view(Array(k_bits.data(), {total_t, p}, mx::uint16), mx::bfloat16);
        crec.v_raw = mx::view(Array(v_bits.data(), {total_t, p}, mx::uint16), mx::bfloat16);
        crec.f_raw = mx::view(Array(f_bits.data(), {total_t, p}, mx::uint16), mx::bfloat16);
        crec.b_raw = mx::view(Array(b_bits.data(), {total_t, h}, mx::uint16), mx::bfloat16);
        crec.width = width;
        crec.t0 = t0;

        std::vector<KdaLayerState> st_coh, st_ref, st_init;
        for (int w = 0; w < width; ++w) {
            KdaLayerState st(h, d, 3);
            st.conv_q = rand_bf16({3, p}, rng, 0.2f);
            st.conv_k = rand_bf16({3, p}, rng, 0.2f);
            st.conv_v = rand_bf16({3, p}, rng, 0.2f);
            st.recurrent = rand_f32({h, d, d}, rng, 0.1f);
            st_coh.push_back(st);
            st_ref.push_back(st);
            st_init.push_back(st);
        }

        // Poison allocator pool before direct kernel call to verify every output byte is written.
        mx::synchronize();
        std::set<uintptr_t> poisoned_s;
        mx::clear_cache();
        {
            const std::vector<float> nan_s(static_cast<size_t>(h) * d * d, std::numeric_limits<float>::quiet_NaN());
            std::vector<Array> junk;
            for (int i = 0; i < 8; ++i) junk.push_back(Array(nan_s.data(), {h, d, d}, mx::float32));
            mx::eval(junk);
            mx::synchronize();
            for (const auto& a : junk) poisoned_s.insert(reinterpret_cast<uintptr_t>(a.data<void>()));
        }

        std::array<KdaLayerState*, 4> ptrs = {&st_coh[0], &st_coh[1], &st_coh[2], &st_coh[3]};
        vf_bailing_kda_cohort_commit_lanes(crec, lw, ptrs, kept, cfg);
        std::vector<Array> eval_out;
        for (int w = 0; w < width; ++w) st_coh[static_cast<size_t>(w)].collect_roots(eval_out);
        mx::eval(eval_out);
        mx::synchronize();

        for (int w : {0, 1, 3}) {
            check(poisoned_s.contains(reinterpret_cast<uintptr_t>(st_coh[static_cast<size_t>(w)].recurrent.data<void>())),
                  "cohort commit poisoned-pool state_out must reuse a freed buffer");
        }

        for (int w = 0; w < width; ++w) {
            const int s0 = w * t0;
            const int s1 = s0 + t0;
            KdaReplayRecord rec;
            rec.q_raw = mx::slice(crec.q_raw, {s0, 0}, {s1, p});
            rec.k_raw = mx::slice(crec.k_raw, {s0, 0}, {s1, p});
            rec.v_raw = mx::slice(crec.v_raw, {s0, 0}, {s1, p});
            rec.f_raw = mx::slice(crec.f_raw, {s0, 0}, {s1, p});
            rec.b_raw = mx::slice(crec.b_raw, {s0, 0}, {s1, h});
            kda_commit_replay(st_ref[static_cast<size_t>(w)], lw, cfg, rec, kept[static_cast<size_t>(w)]);
        }

        // Lanes 0, 2, 3 must remain completely finite and bit-exact 0-ULP!
        for (int w : {0, 2, 3}) {
            const auto& sc = st_coh[static_cast<size_t>(w)];
            const auto& sr = st_ref[static_cast<size_t>(w)];
            check(all_finite(sc.recurrent) && all_finite(sc.conv_q) &&
                      all_finite(sc.conv_k) && all_finite(sc.conv_v),
                  "cohort commit clean lane " + std::to_string(w) + " must stay finite");
            check(bits_equal(sc.recurrent, sr.recurrent) &&
                      bits_equal(sc.conv_q, sr.conv_q) &&
                      bits_equal(sc.conv_k, sr.conv_k) &&
                      bits_equal(sc.conv_v, sr.conv_v),
                  "cohort commit clean lane " + std::to_string(w) + " must match ref at 0 ULP");
        }
        // Lane 2 (kept=0) must be bit-identical to initial state.
        check(bits_equal(st_coh[2].recurrent, st_init[2].recurrent) &&
                  bits_equal(st_coh[2].conv_q, st_init[2].conv_q),
              "cohort commit kept=0 lane must preserve initial state unchanged");
        // Lane 1 must preserve injected NaN.
        Array l1_nan = mx::any(mx::isnan(st_coh[1].recurrent));
        mx::eval(l1_nan);
        check(l1_nan.item<bool>(), "cohort commit lane 1 must preserve injected qNaN");
    }

    // 4. Multi-step cohort verify + commit state evolution vs per-lane verify + kda_commit_replay + CPU fallback.
    {
        const int width = 3;
        const int t0 = 2;
        std::vector<KdaLayerState> st_coh, st_ref;
        for (int w = 0; w < width; ++w) {
            KdaLayerState st(h, d, 3);
            st.conv_q = rand_bf16({3, p}, rng, 0.2f);
            st.conv_k = rand_bf16({3, p}, rng, 0.2f);
            st.conv_v = rand_bf16({3, p}, rng, 0.2f);
            st.recurrent = rand_f32({h, d, d}, rng, 0.05f);
            st_coh.push_back(st);
            st_ref.push_back(st);
        }
        const std::array<std::array<int, 4>, 3> step_kepts = {{
            {2, 1, 2, 0},
            {1, 2, 1, 0},
            {2, 2, 1, 0},
        }};
        for (const auto& kept : step_kepts) {
            Array x = rand_bf16({width * t0, cfg.hidden_size}, rng, 0.3f);
            auto [q_raw, k_raw, v_raw, f_raw, g_raw] = kda_project_inputs(x, lw, true);
            Array b_raw = linear_project(x, lw.b_proj, true);
            KdaCohortReplayRecord crec;
            crec.q_raw = q_raw; crec.k_raw = k_raw; crec.v_raw = v_raw;
            crec.f_raw = f_raw; crec.b_raw = b_raw;
            crec.width = width; crec.t0 = t0;

            std::array<KdaLayerState*, 4> ptrs = {&st_coh[0], &st_coh[1], &st_coh[2], nullptr};
            Array gated_coh = vf_bailing_kda_cohort_apply_lanes(
                q_raw, k_raw, v_raw, f_raw, b_raw, g_raw, lw, ptrs, width, t0, cfg, false, false);
            Array out_coh = linear_project(gated_coh, lw.o_proj, true);
            vf_bailing_kda_cohort_commit_lanes(crec, lw, ptrs, kept, cfg);

            std::vector<Array> out_refs;
            for (int w = 0; w < width; ++w) {
                Array xw = mx::slice(x, {w * t0, 0}, {(w + 1) * t0, cfg.hidden_size});
                auto [ow, rec] = kda_layer_verify_forward(xw, lw, st_ref[static_cast<size_t>(w)], cfg);
                out_refs.push_back(std::move(ow));
                kda_commit_replay(st_ref[static_cast<size_t>(w)], lw, cfg, rec, kept[static_cast<size_t>(w)]);
            }
            Array out_ref = mx::concatenate(out_refs, 0);
            check(bits_equal(out_coh, out_ref), "multi-step cohort verify output must match per-lane at 0 ULP");
            for (int w = 0; w < width; ++w) {
                check(bits_equal(st_coh[static_cast<size_t>(w)].recurrent,
                                 st_ref[static_cast<size_t>(w)].recurrent) &&
                          bits_equal(st_coh[static_cast<size_t>(w)].conv_q,
                                     st_ref[static_cast<size_t>(w)].conv_q) &&
                          bits_equal(st_coh[static_cast<size_t>(w)].conv_k,
                                     st_ref[static_cast<size_t>(w)].conv_k) &&
                          bits_equal(st_coh[static_cast<size_t>(w)].conv_v,
                                     st_ref[static_cast<size_t>(w)].conv_v),
                      "multi-step cohort commit state must match per-lane at 0 ULP");
            }
        }
    }

    // 5. Validation guards + CPU fallback check.
    {
        KdaLayerState s0(h, d, 3);
        KdaCohortReplayRecord crec;
        crec.q_raw = mx::zeros({4, p}, mx::bfloat16);
        crec.k_raw = crec.q_raw;
        crec.v_raw = crec.q_raw;
        crec.f_raw = crec.q_raw;
        crec.b_raw = mx::zeros({4, h}, mx::bfloat16);
        crec.width = 2;
        crec.t0 = 2;

        std::array<KdaLayerState*, 4> bad_ptrs = {&s0, nullptr, nullptr, nullptr};
        std::array<int, 4> ok_kept = {2, 1, 0, 0};
        bool threw = false;
        try {
            vf_bailing_kda_cohort_commit_lanes(crec, lw, bad_ptrs, ok_kept, cfg);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "cohort commit_lanes must reject null lane state pointer");

        std::array<KdaLayerState*, 4> ok_ptrs = {&s0, &s0, nullptr, nullptr};
        std::array<int, 4> bad_kept = {3, 1, 0, 0};
        threw = false;
        try {
            vf_bailing_kda_cohort_commit_lanes(crec, lw, ok_ptrs, bad_kept, cfg);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "cohort commit_lanes must reject kept_steps > t0");

        ScopedDefaultDevice cpu_guard(mx::Device::cpu);
        check(!kda_cohort_commit_eligible(4, 2, d), "CPU default device must disable cohort commit");
    }

    std::cout << "PASS test_cohort_commit_zero_ulp_and_controls\n";
}

void test_ragged_cohort_verify_commit_zero_ulp_and_guards() {
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    if (mx::default_device() != mx::Device::gpu) {
        std::cout << "SKIP test_ragged_cohort_verify_commit_zero_ulp_and_guards (no GPU)\n";
        return;
    }

    std::mt19937 rng(0x7A4B91C3u);
    BailingV3Config cfg = BailingV3Config::mini_air();
    cfg.num_heads = 4;
    cfg.head_dim = 128;
    cfg.hidden_size = 64;
    const int h = cfg.num_heads;
    const int d = cfg.head_dim;
    const int p = h * d;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(d));
    const auto lw = build_synth_kda(cfg, rng);

    auto slice_4b_bf16 = [&](int rows, int cols, float scale) -> Array {
        const int n = rows * cols;
        // 2 bf16 elements = 4 bytes -> offset() == 4u and uintptr_t % 16u == 4u.
        Array flat = rand_bf16({n + 2}, rng, scale);
        mx::eval(flat);
        Array s = mx::reshape(mx::slice(flat, {2}, {2 + n}), {rows, cols});
        mx::eval(s);
        check(s.flags().row_contiguous && s.offset() == 4u &&
                  (reinterpret_cast<uintptr_t>(s.data<uint8_t>()) % 16u) == 4u,
              "ragged KDA 4B BF16 slice must satisfy offset()==4u && uintptr_t%16==4u");
        return s;
    };
    auto slice_4b_f32_state = [&]() -> Array {
        const int n = h * d * d;
        Array flat = rand_f32({n + 1}, rng, 0.1f);
        mx::eval(flat);
        Array s = mx::reshape(mx::slice(flat, {1}, {1 + n}), {h, d, d});
        mx::eval(s);
        check(s.flags().row_contiguous && s.offset() == 4u &&
                  (reinterpret_cast<uintptr_t>(s.data<uint8_t>()) % 16u) == 4u,
              "ragged KDA 4B F32 state slice must satisfy offset()==4u && uintptr_t%16==4u");
        return s;
    };

    // 1. Ragged W=2,3,4 with true 4B 1D slices: verify + commit 0-ULP parity and +1 dispatch counters.
    struct RaggedCase {
        int width;
        std::array<int, 5> offsets;
        std::array<int, 4> kept;
    };
    const std::array<RaggedCase, 3> cases = {{
        {2, {0, 1, 3, 0, 0}, {1, 2, 0, 0}},
        {3, {0, 2, 3, 5, 0}, {2, 1, 1, 0}},
        {4, {0, 2, 3, 5, 6}, {2, 1, 1, 0}},
    }};
    for (const auto& c : cases) {
        const int total_t = c.offsets[static_cast<size_t>(c.width)];
        Array q_raw = slice_4b_bf16(total_t, p, 0.3f);
        Array k_raw = slice_4b_bf16(total_t, p, 0.3f);
        Array v_raw = slice_4b_bf16(total_t, p, 0.3f);
        Array f_raw = slice_4b_bf16(total_t, p, 0.5f);
        Array g_raw = slice_4b_bf16(total_t, p, 0.5f);
        Array b_raw = slice_4b_bf16(total_t, h, 0.5f);

        std::vector<KdaLayerState> st_coh, st_ref, st_init;
        for (int w = 0; w < c.width; ++w) {
            KdaLayerState st(h, d, 3);
            st.conv_q = slice_4b_bf16(3, p, 0.2f);
            st.conv_k = slice_4b_bf16(3, p, 0.2f);
            st.conv_v = slice_4b_bf16(3, p, 0.2f);
            st.recurrent = slice_4b_f32_state();
            st_coh.push_back(st);
            st_ref.push_back(st);
            st_init.push_back(st);
        }

        std::array<KdaLayerState*, 4> ptrs = {nullptr, nullptr, nullptr, nullptr};
        for (int w = 0; w < c.width; ++w) ptrs[static_cast<size_t>(w)] = &st_coh[static_cast<size_t>(w)];

        const uint64_t apply0 = kda_cohort_dispatch_count();
        Array g_coh = vf_bailing_kda_cohort_apply_lanes(
            q_raw, k_raw, v_raw, f_raw, b_raw, g_raw,
            lw, ptrs, c.width, c.offsets, cfg, false, false);
        check(kda_cohort_dispatch_count() == apply0 + 1,
              "ragged cohort apply_lanes must dispatch +1");
        for (int w = 0; w < c.width; ++w) {
            check(bits_equal(st_coh[static_cast<size_t>(w)].recurrent, st_init[static_cast<size_t>(w)].recurrent),
                  "non-mutating ragged verify must leave lane state untouched");
        }

        KdaCohortReplayRecord crec;
        crec.q_raw = q_raw;
        crec.k_raw = k_raw;
        crec.v_raw = v_raw;
        crec.f_raw = f_raw;
        crec.b_raw = b_raw;
        crec.width = c.width;
        crec.t0 = 2;
        crec.lane_offsets = c.offsets;

        const uint64_t commit0 = kda_cohort_commit_dispatch_count();
        vf_bailing_kda_cohort_commit_lanes(crec, lw, ptrs, c.kept, cfg);
        check(kda_cohort_commit_dispatch_count() == commit0 + 1,
              "ragged cohort commit_lanes must dispatch +1");

        std::vector<Array> g_refs;
        for (int w = 0; w < c.width; ++w) {
            const int s0 = c.offsets[static_cast<size_t>(w)];
            const int s1 = c.offsets[static_cast<size_t>(w + 1)];
            KdaReplayRecord rec;
            rec.q_raw = mx::slice(q_raw, {s0, 0}, {s1, p});
            rec.k_raw = mx::slice(k_raw, {s0, 0}, {s1, p});
            rec.v_raw = mx::slice(v_raw, {s0, 0}, {s1, p});
            rec.f_raw = mx::slice(f_raw, {s0, 0}, {s1, p});
            rec.b_raw = mx::slice(b_raw, {s0, 0}, {s1, h});
            Array gl = mx::slice(g_raw, {s0, 0}, {s1, p});
            auto& sr = st_ref[static_cast<size_t>(w)];
            auto fus = vf_bailing_kda_fused_gated_metal(
                rec.q_raw, rec.k_raw, rec.v_raw, rec.f_raw, rec.b_raw, gl,
                sr.conv_q, sr.conv_k, sr.conv_v,
                lw.q_conv1d, lw.k_conv1d, lw.v_conv1d,
                lw.a_log, lw.dt_bias, lw.o_norm, sr.recurrent,
                h, d, q_scale, cfg.rms_norm_eps, cfg.kda_lower_bound,
                false, false, true);
            g_refs.push_back(std::move(fus.gated));
            kda_commit_replay(sr, lw, cfg, rec, c.kept[static_cast<size_t>(w)]);
        }
        Array g_ref = mx::concatenate(g_refs, 0);
        check(bits_equal(g_coh, g_ref), "ragged cohort verify gated must match per-lane at 0 ULP");
        for (int w = 0; w < c.width; ++w) {
            check(bits_equal(st_coh[static_cast<size_t>(w)].conv_q, st_ref[static_cast<size_t>(w)].conv_q) &&
                      bits_equal(st_coh[static_cast<size_t>(w)].conv_k, st_ref[static_cast<size_t>(w)].conv_k) &&
                      bits_equal(st_coh[static_cast<size_t>(w)].conv_v, st_ref[static_cast<size_t>(w)].conv_v) &&
                      bits_equal(st_coh[static_cast<size_t>(w)].recurrent, st_ref[static_cast<size_t>(w)].recurrent),
                  "ragged cohort commit state must match per-lane at 0 ULP");
        }
    }

    // 2. Ragged W=4 [2, 1, 2, 1] lane/row qNaN/Inf/subnormal/-0.0f isolation on verify + commit.
    {
        const int width = 4;
        const std::array<int, 5> offsets = {0, 2, 3, 5, 6};
        const std::array<int, 4> kept = {2, 1, 1, 0};
        const int total_t = offsets[width];
        auto f32_to_bf16_bits = [](float f) -> uint16_t {
            uint32_t u = 0;
            std::memcpy(&u, &f, sizeof(u));
            return static_cast<uint16_t>(u >> 16);
        };
        const uint16_t bf16_qnan = 0x7fc0u;
        const uint16_t bf16_pinf = 0x7f80u;
        const uint16_t bf16_ninf = 0xff80u;

        std::vector<uint16_t> q_bits(static_cast<size_t>(total_t) * p, f32_to_bf16_bits(0.15f));
        std::vector<uint16_t> k_bits(static_cast<size_t>(total_t) * p, f32_to_bf16_bits(-0.15f));
        std::vector<uint16_t> v_bits(static_cast<size_t>(total_t) * p, f32_to_bf16_bits(0.2f));
        std::vector<uint16_t> f_bits(static_cast<size_t>(total_t) * p, f32_to_bf16_bits(0.1f));
        std::vector<uint16_t> g_bits(static_cast<size_t>(total_t) * p, f32_to_bf16_bits(0.25f));
        std::vector<uint16_t> b_bits(static_cast<size_t>(total_t) * h, f32_to_bf16_bits(0.05f));

        // Lane 0 (rows 0, 1): subnormal and -0.0f finite values.
        for (int col = 0; col < p; ++col) {
            v_bits[col] = (col % 3 == 0) ? 0x0001u : ((col % 3 == 1) ? 0x8000u : f32_to_bf16_bits(0.25f));
        }
        // Lane 1 (row 2, len=1): poison with qNaN/+Inf/-Inf.
        for (int col = 0; col < p; ++col) {
            v_bits[2 * p + col] = (col % 3 == 0) ? bf16_qnan : ((col % 3 == 1) ? bf16_pinf : bf16_ninf);
            q_bits[2 * p + col] = bf16_qnan;
        }
        // Lane 2 (rows 3, 4, len=2, kept=1): row 3 finite, uncommitted tail row 4 poisoned with qNaN.
        for (int col = 0; col < p; ++col) {
            q_bits[4 * p + col] = bf16_qnan;
            k_bits[4 * p + col] = bf16_qnan;
            v_bits[4 * p + col] = bf16_qnan;
            f_bits[4 * p + col] = bf16_qnan;
        }
        for (int head = 0; head < h; ++head) b_bits[4 * h + head] = bf16_qnan;
        // Lane 3 (row 5, len=1, kept=0): poisoned with qNaN -> commit must leave state untouched.
        for (int col = 0; col < p; ++col) {
            q_bits[5 * p + col] = bf16_qnan;
            k_bits[5 * p + col] = bf16_qnan;
            v_bits[5 * p + col] = bf16_qnan;
            f_bits[5 * p + col] = bf16_qnan;
        }
        for (int head = 0; head < h; ++head) b_bits[5 * h + head] = bf16_qnan;

        Array q_raw = mx::view(Array(q_bits.data(), {total_t, p}, mx::uint16), mx::bfloat16);
        Array k_raw = mx::view(Array(k_bits.data(), {total_t, p}, mx::uint16), mx::bfloat16);
        Array v_raw = mx::view(Array(v_bits.data(), {total_t, p}, mx::uint16), mx::bfloat16);
        Array f_raw = mx::view(Array(f_bits.data(), {total_t, p}, mx::uint16), mx::bfloat16);
        Array g_raw = mx::view(Array(g_bits.data(), {total_t, p}, mx::uint16), mx::bfloat16);
        Array b_raw = mx::view(Array(b_bits.data(), {total_t, h}, mx::uint16), mx::bfloat16);

        std::vector<KdaLayerState> st_coh, st_ref, st_init;
        for (int w = 0; w < width; ++w) {
            KdaLayerState st(h, d, 3);
            st.conv_q = rand_bf16({3, p}, rng, 0.2f);
            st.conv_k = rand_bf16({3, p}, rng, 0.2f);
            st.conv_v = rand_bf16({3, p}, rng, 0.2f);
            st.recurrent = rand_f32({h, d, d}, rng, 0.1f);
            st_coh.push_back(st);
            st_ref.push_back(st);
            st_init.push_back(st);
        }

        std::array<KdaLayerState*, 4> ptrs = {&st_coh[0], &st_coh[1], &st_coh[2], &st_coh[3]};
        Array g_coh = vf_bailing_kda_cohort_apply_lanes(
            q_raw, k_raw, v_raw, f_raw, b_raw, g_raw,
            lw, ptrs, width, offsets, cfg, false, false);
        KdaCohortReplayRecord crec;
        crec.q_raw = q_raw; crec.k_raw = k_raw; crec.v_raw = v_raw;
        crec.f_raw = f_raw; crec.b_raw = b_raw;
        crec.width = width; crec.t0 = 2; crec.lane_offsets = offsets;
        vf_bailing_kda_cohort_commit_lanes(crec, lw, ptrs, kept, cfg);

        // Verify lane 0 rows [0, 2) and lane 2 row [3, 4) are finite and 0-ULP vs per-lane.
        Array g_l0 = mx::slice(g_coh, {0, 0}, {2, p});
        Array g_l2_r0 = mx::slice(g_coh, {3, 0}, {4, p});
        check(all_finite(g_l0) && all_finite(g_l2_r0),
              "ragged verify clean lane/row must stay finite under poisoned siblings");

        for (int w = 0; w < width; ++w) {
            const int s0 = offsets[static_cast<size_t>(w)];
            const int s1 = offsets[static_cast<size_t>(w + 1)];
            KdaReplayRecord rec;
            rec.q_raw = mx::slice(q_raw, {s0, 0}, {s1, p});
            rec.k_raw = mx::slice(k_raw, {s0, 0}, {s1, p});
            rec.v_raw = mx::slice(v_raw, {s0, 0}, {s1, p});
            rec.f_raw = mx::slice(f_raw, {s0, 0}, {s1, p});
            rec.b_raw = mx::slice(b_raw, {s0, 0}, {s1, h});
            kda_commit_replay(st_ref[static_cast<size_t>(w)], lw, cfg, rec, kept[static_cast<size_t>(w)]);
        }
        for (int w : {0, 2, 3}) {
            const auto& sc = st_coh[static_cast<size_t>(w)];
            const auto& sr = st_ref[static_cast<size_t>(w)];
            check(all_finite(sc.recurrent) && all_finite(sc.conv_q) &&
                      all_finite(sc.conv_k) && all_finite(sc.conv_v),
                  "ragged commit clean lane " + std::to_string(w) + " must stay finite");
            check(bits_equal(sc.recurrent, sr.recurrent) &&
                      bits_equal(sc.conv_q, sr.conv_q) &&
                      bits_equal(sc.conv_k, sr.conv_k) &&
                      bits_equal(sc.conv_v, sr.conv_v),
                  "ragged commit clean lane " + std::to_string(w) + " must match ref at 0 ULP");
        }
        check(bits_equal(st_coh[3].recurrent, st_init[3].recurrent) &&
                  bits_equal(st_coh[3].conv_q, st_init[3].conv_q),
              "ragged commit kept=0 lane must preserve initial state unchanged");
    }

    // 3. Invalid ragged lane_offsets & kept_steps > lane_len guards, plus dActive == 0 B.
    {
        KdaLayerState s0(h, d, 3), s1(h, d, 3);
        std::array<KdaLayerState*, 4> ptrs = {&s0, &s1, nullptr, nullptr};
        KdaCohortReplayRecord crec;
        crec.q_raw = mx::zeros({3, p}, mx::bfloat16);
        crec.k_raw = crec.q_raw;
        crec.v_raw = crec.q_raw;
        crec.f_raw = crec.q_raw;
        crec.b_raw = mx::zeros({3, h}, mx::bfloat16);
        crec.width = 2;
        crec.lane_offsets = {0, 1, 3, 0, 0};

        bool threw = false;
        try {
            // Lane 0 has length 1, so kept=2 must be rejected even though lane 1 has length 2.
            vf_bailing_kda_cohort_commit_lanes(crec, lw, ptrs, {2, 1, 0, 0}, cfg);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "ragged commit_lanes must reject kept_steps[w] > lane_len[w]");

        threw = false;
        try {
            (void)vf_bailing_kda_cohort_apply_lanes(
                crec.q_raw, crec.k_raw, crec.v_raw, crec.f_raw, crec.b_raw, crec.q_raw,
                lw, ptrs, 2, {1, 2, 3, 0, 0}, cfg, false, false);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "ragged apply_lanes must reject lane_offsets[0] != 0");

        threw = false;
        try {
            (void)vf_bailing_kda_cohort_apply_lanes(
                crec.q_raw, crec.k_raw, crec.v_raw, crec.f_raw, crec.b_raw, crec.q_raw,
                lw, ptrs, 2, {0, 1, 1, 0, 0}, cfg, false, false);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "ragged apply_lanes must reject zero-length lane");

        {
            std::vector<Array> pre = {crec.q_raw, crec.b_raw};
            s0.collect_roots(pre);
            s1.collect_roots(pre);
            mx::eval(pre);
            mx::synchronize();
        }
        const size_t active_before = mx::get_active_memory();
        {
            Array g = vf_bailing_kda_cohort_apply_lanes(
                crec.q_raw, crec.k_raw, crec.v_raw, crec.f_raw, crec.b_raw, crec.q_raw,
                lw, ptrs, 2, {0, 1, 3, 0, 0}, cfg, false, false);
            mx::eval(g);
            mx::synchronize();
        }
        check(mx::get_active_memory() == active_before,
              "ragged cohort apply_lanes must leave active memory delta == 0 B");
    }

    std::cout << "PASS test_ragged_cohort_verify_commit_zero_ulp_and_guards\n";
}

void test_prework_qkd_vec4_and_mechanics() {
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    std::mt19937 rng(9701);

    constexpr int d = 128;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(d));
    constexpr float eps = 1e-6f;
    constexpr float lb = -5.0f;

    // 1. Device-buffer homogeneity: dims and params metadata buffers and all kernel input slots >= 8 elements.
    {
        bool dev_buf_ok = true;
        for (bool wc : {true, false}) {
            dev_buf_ok = dev_buf_ok && (bailing_kda_prework_qkd_dims(64, 64, d, wc).size() >= 8u);
        }
        dev_buf_ok = dev_buf_ok && (bailing_kda_prework_qkd_params(q_scale, eps, lb).size() >= 8u);
        check(dev_buf_ok, "prework_qkd dims and params device buffers must have size >= 8");

        bool threw_bad_dim = false;
        try {
            Array z = mx::zeros({4, 64 * 64}, mx::bfloat16);
            Array zb = mx::zeros({4, 64}, mx::bfloat16);
            Array zc = mx::zeros({3, 64 * 64}, mx::bfloat16);
            Array zw = mx::zeros({64 * 64, 4}, mx::bfloat16);
            Array za = mx::zeros({64}, mx::float32);
            Array zd = mx::zeros({64 * 64}, mx::float32);
            (void)vf_bailing_kda_prework_qkd_metal(
                z, z, z, zb, zc, zc, zw, zw, za, zd, 64, 64, q_scale, eps, lb, true);
        } catch (const std::invalid_argument&) {
            threw_bad_dim = true;
        }
        check(threw_bad_dim, "prework_qkd must reject head_dim != 128");
    }

    // 2. 1D 4-byte offset slice (offset == 4u && offset % 16 == 4) parity vs aligned and stock prework.
    auto shift_bf16 = [](const Array& src) {
        const int n = static_cast<int>(src.size());
        Array pad = mx::concatenate({mx::zeros({2}, mx::bfloat16), mx::reshape(src, {n})}, 0);
        mx::eval(pad);
        return mx::reshape(mx::slice(pad, {2}, {2 + n}), src.shape());
    };
    auto shift_f32 = [](const Array& src) {
        const int n = static_cast<int>(src.size());
        Array pad = mx::concatenate({mx::zeros({1}, mx::float32), mx::reshape(src, {n})}, 0);
        mx::eval(pad);
        return mx::reshape(mx::slice(pad, {1}, {1 + n}), src.shape());
    };
    auto is_4b = [](const Array& a) {
        return a.offset() == 4u && (a.offset() % 16u) == 4u;
    };

    for (const auto& [h, t] : std::vector<std::pair<int, int>>{{10, 65}, {64, 77}}) {
        const int p = h * d;
        Array q_raw = rand_bf16({t, p}, rng, 0.35f);
        Array k_raw = rand_bf16({t, p}, rng, 0.35f);
        Array v_raw = rand_bf16({t, p}, rng, 0.35f);
        Array f_raw = rand_bf16({t, p}, rng, 0.45f);
        Array b_raw = rand_bf16({t, h}, rng, 0.45f);
        Array conv_q = rand_bf16({3, p}, rng, 0.3f);
        Array conv_k = rand_bf16({3, p}, rng, 0.3f);
        Array conv_v = rand_bf16({3, p}, rng, 0.3f);
        Array w_q = rand_bf16({p, 4}, rng, 0.3f);
        Array w_k = rand_bf16({p, 4}, rng, 0.3f);
        Array w_v = rand_bf16({p, 4}, rng, 0.3f);
        Array a_log = rand_f32({h}, rng, 0.3f);
        Array dt_bias = rand_f32({p}, rng, 0.3f);
        mx::eval({q_raw, k_raw, v_raw, f_raw, b_raw,
                  conv_q, conv_k, conv_v, w_q, w_k, w_v, a_log, dt_bias});

        check(q_raw.size() >= 8u && k_raw.size() >= 8u && f_raw.size() >= 8u &&
                  b_raw.size() >= 8u && conv_q.size() >= 8u && conv_k.size() >= 8u &&
                  w_q.size() >= 8u && w_k.size() >= 8u && a_log.size() >= 8u && dt_bias.size() >= 8u,
              "prework_qkd all tensor input slots must have size >= 8");

        Array q_off = shift_bf16(q_raw);
        Array k_off = shift_bf16(k_raw);
        Array f_off = shift_bf16(f_raw);
        Array b_off = shift_bf16(b_raw);
        Array cq_off = shift_bf16(conv_q);
        Array ck_off = shift_bf16(conv_k);
        Array wq_off = shift_bf16(w_q);
        Array wk_off = shift_bf16(w_k);
        Array al_off = shift_f32(a_log);
        Array dt_off = shift_f32(dt_bias);
        mx::eval({q_off, k_off, f_off, b_off, cq_off, ck_off, wq_off, wk_off, al_off, dt_off});

        check(is_4b(q_off) && is_4b(k_off) && is_4b(f_off) && is_4b(b_off) &&
                  is_4b(cq_off) && is_4b(ck_off) && is_4b(wq_off) && is_4b(wk_off) &&
                  is_4b(al_off) && is_4b(dt_off),
              "prework_qkd 1D 4-byte sliced views must preserve offset == 4 && offset % 16 == 4");

        for (bool wc : {true, false}) {
            auto r_ref = vf_bailing_kda_prework_qkd_metal(
                q_raw, k_raw, f_raw, b_raw, conv_q, conv_k, w_q, w_k,
                a_log, dt_bias, h, d, q_scale, eps, lb, wc);
            auto r_off = vf_bailing_kda_prework_qkd_metal(
                q_off, k_off, f_off, b_off, cq_off, ck_off, wq_off, wk_off,
                al_off, dt_off, h, d, q_scale, eps, lb, wc);
            auto r_stock = vf_bailing_kda_prework_metal(
                q_raw, k_raw, v_raw, f_raw, b_raw, conv_q, conv_k, conv_v,
                w_q, w_k, w_v, a_log, dt_bias, h, d, q_scale, eps, lb, wc);

            check(bits_equal(r_ref.q_h, r_off.q_h) &&
                      bits_equal(r_ref.k_h, r_off.k_h) &&
                      bits_equal(r_ref.decay, r_off.decay) &&
                      bits_equal(r_ref.beta, r_off.beta),
                  "prework_qkd 4-byte offset view must match aligned at 0 ULP");
            check(bits_equal(r_ref.q_h, r_stock.q_h) &&
                      bits_equal(r_ref.k_h, r_stock.k_h) &&
                      bits_equal(r_ref.beta, r_stock.beta),
                  "prework_qkd q/k/beta must match stock prework at 0 ULP");
            check(max_abs_diff(r_ref.decay, mx::exp(r_stock.g_log)) <= 1e-6f,
                  "prework_qkd decay must match exp(stock g_log)");
            if (wc) {
                check(bits_equal(r_ref.next_cq, r_off.next_cq) &&
                          bits_equal(r_ref.next_ck, r_off.next_ck) &&
                          bits_equal(r_ref.next_cq, r_stock.next_cq) &&
                          bits_equal(r_ref.next_ck, r_stock.next_ck),
                      "prework_qkd next_cq/next_ck must match aligned and stock at 0 ULP");
            }
        }
    }

    // 3. Cross-row and cross-head qNaN / +Inf / -Inf / -0.0f isolation.
    {
        constexpr int h = 64;
        constexpr int t = 64;
        constexpr int p = h * d;
        Array q_clean = rand_bf16({t, p}, rng, 0.3f);
        Array k_clean = rand_bf16({t, p}, rng, 0.3f);
        Array f_clean = rand_bf16({t, p}, rng, 0.3f);
        Array b_clean = rand_bf16({t, h}, rng, 0.3f);
        Array conv_q = rand_bf16({3, p}, rng, 0.25f);
        Array conv_k = rand_bf16({3, p}, rng, 0.25f);
        Array w_q = rand_bf16({p, 4}, rng, 0.25f);
        Array w_k = rand_bf16({p, 4}, rng, 0.25f);
        Array a_log = rand_f32({h}, rng, 0.2f);
        Array dt_bias = rand_f32({p}, rng, 0.2f);
        mx::eval({q_clean, k_clean, f_clean, b_clean, conv_q, conv_k, w_q, w_k, a_log, dt_bias});

        auto copy_bf16_bits = [](const Array& a) {
            Array u = mx::contiguous(mx::view(a, mx::uint16));
            mx::eval(u);
            const uint16_t* ptr = u.data<uint16_t>();
            return std::vector<uint16_t>(ptr, ptr + u.size());
        };
        std::vector<uint16_t> qb = copy_bf16_bits(q_clean);
        std::vector<uint16_t> kb = copy_bf16_bits(k_clean);
        std::vector<uint16_t> fb = copy_bf16_bits(f_clean);
        std::vector<uint16_t> bb = copy_bf16_bits(b_clean);

        constexpr uint16_t bf16_qnan = 0x7fc0u;
        constexpr uint16_t bf16_pinf = 0x7f80u;
        constexpr uint16_t bf16_ninf = 0xff80u;
        constexpr uint16_t bf16_nzero = 0x8000u;
        constexpr int poison_row = 10;
        const std::array<uint16_t, 4> specials = {bf16_qnan, bf16_pinf, bf16_ninf, bf16_nzero};
        for (int head = 0; head < 4; ++head) {
            const uint16_t pat = specials[static_cast<size_t>(head)];
            for (int col = 0; col < d; ++col) {
                const size_t idx = static_cast<size_t>(poison_row) * p + static_cast<size_t>(head) * d + col;
                qb[idx] = pat;
                kb[idx] = pat;
                fb[idx] = pat;
            }
            bb[static_cast<size_t>(poison_row) * h + head] = pat;
        }

        Array q_sp = mx::view(Array(qb.data(), {t, p}, mx::uint16), mx::bfloat16);
        Array k_sp = mx::view(Array(kb.data(), {t, p}, mx::uint16), mx::bfloat16);
        Array f_sp = mx::view(Array(fb.data(), {t, p}, mx::uint16), mx::bfloat16);
        Array b_sp = mx::view(Array(bb.data(), {t, h}, mx::uint16), mx::bfloat16);

        auto r_clean = vf_bailing_kda_prework_qkd_metal(
            q_clean, k_clean, f_clean, b_clean, conv_q, conv_k, w_q, w_k,
            a_log, dt_bias, h, d, q_scale, eps, lb, true);
        auto r_sp = vf_bailing_kda_prework_qkd_metal(
            q_sp, k_sp, f_sp, b_sp, conv_q, conv_k, w_q, w_k,
            a_log, dt_bias, h, d, q_scale, eps, lb, true);

        // Cross-head isolation: heads [4, 64) across all rows must be finite and 0-ULP vs clean.
        auto slice_clean_heads = [](const Array& a) {
            return mx::slice(a, {0, 4, 0}, {t, h, d});
        };
        check(all_finite(slice_clean_heads(r_sp.q_h)) &&
                  all_finite(slice_clean_heads(r_sp.k_h)) &&
                  all_finite(slice_clean_heads(r_sp.decay)) &&
                  all_finite(mx::slice(r_sp.beta, {0, 4}, {t, h})),
              "prework_qkd clean sibling heads must stay finite under poisoned heads 0..3");
        check(bits_equal(slice_clean_heads(r_sp.q_h), slice_clean_heads(r_clean.q_h)) &&
                  bits_equal(slice_clean_heads(r_sp.k_h), slice_clean_heads(r_clean.k_h)) &&
                  bits_equal(slice_clean_heads(r_sp.decay), slice_clean_heads(r_clean.decay)) &&
                  bits_equal(mx::slice(r_sp.beta, {0, 4}, {t, h}),
                             mx::slice(r_clean.beta, {0, 4}, {t, h})),
              "prework_qkd clean sibling heads must match clean reference at 0 ULP");

        // Cross-row isolation within poisoned heads [0, 3): rows [0, 10) and [14, 64) are outside K=4 window.
        for (const auto& [r0, r1] : std::vector<std::pair<int, int>>{{0, poison_row}, {poison_row + 4, t}}) {
            auto sl = [&](const Array& a) { return mx::slice(a, {r0, 0, 0}, {r1, 3, d}); };
            check(all_finite(sl(r_sp.q_h)) && all_finite(sl(r_sp.k_h)) &&
                      all_finite(sl(r_sp.decay)) &&
                      all_finite(mx::slice(r_sp.beta, {r0, 0}, {r1, 3})),
                  "prework_qkd non-overlapping rows in poisoned heads must stay finite");
            check(bits_equal(sl(r_sp.q_h), sl(r_clean.q_h)) &&
                      bits_equal(sl(r_sp.k_h), sl(r_clean.k_h)) &&
                      bits_equal(sl(r_sp.decay), sl(r_clean.decay)) &&
                      bits_equal(mx::slice(r_sp.beta, {r0, 0}, {r1, 3}),
                                 mx::slice(r_clean.beta, {r0, 0}, {r1, 3})),
                  "prework_qkd non-overlapping rows in poisoned heads must match clean at 0 ULP");
        }
        // Tail conv states [61, 64) must be finite and 0-ULP across all 64 heads.
        check(all_finite(r_sp.next_cq) && all_finite(r_sp.next_ck) &&
                  bits_equal(r_sp.next_cq, r_clean.next_cq) &&
                  bits_equal(r_sp.next_ck, r_clean.next_ck),
              "prework_qkd tail conv states must be isolated from row-10 poison at 0 ULP");
    }

    // 4. ENV=0, CPU fallback, and prewarm/probe dispatch counter isolation.
    {
        constexpr int h = 64;
        constexpr int t = 64;
        constexpr int p = h * d;
        Array q_raw = rand_bf16({t, p}, rng, 0.25f);
        Array k_raw = rand_bf16({t, p}, rng, 0.25f);
        Array v_raw = rand_bf16({t, p}, rng, 0.25f);
        Array f_raw = rand_bf16({t, p}, rng, 0.25f);
        Array g_raw = rand_bf16({t, p}, rng, 0.25f);
        Array b_raw = rand_bf16({t, h}, rng, 0.25f);
        Array conv_q = rand_bf16({3, p}, rng, 0.2f);
        Array conv_k = rand_bf16({3, p}, rng, 0.2f);
        Array conv_v = rand_bf16({3, p}, rng, 0.2f);
        Array w_q = rand_bf16({p, 4}, rng, 0.2f);
        Array w_k = rand_bf16({p, 4}, rng, 0.2f);
        Array w_v = rand_bf16({p, 4}, rng, 0.2f);
        Array a_log = rand_f32({h}, rng, 0.2f);
        Array dt_bias = rand_f32({p}, rng, 0.2f);
        Array o_norm = rand_bf16({d}, rng, 1.0f);
        Array state_in = rand_f32({h, d, d}, rng, 0.1f);
        mx::eval({q_raw, k_raw, v_raw, f_raw, g_raw, b_raw,
                  conv_q, conv_k, conv_v, w_q, w_k, w_v,
                  a_log, dt_bias, o_norm, state_in});

        // Probe/prewarm calls must not perturb dispatch counters.
        const uint64_t qkd_before = kda_qkd_vfuse_dispatch_count();
        const uint64_t epi_before = kda_percore_v_epilogue_dispatch_count();
        const uint64_t stk_before = kda_stock_fused_dispatch_count();
        check(kda_qkd_vfuse_probe_once(128) && kda_qkd_vfuse_epilogue_probe_once(),
              "prework_qkd runtime parity probes must succeed");
        check(kda_qkd_vfuse_dispatch_count() == qkd_before &&
                  kda_percore_v_epilogue_dispatch_count() == epi_before &&
                  kda_stock_fused_dispatch_count() == stk_before,
              "prework_qkd prewarm/parity probes must preserve dispatch counters");

        // VESPERFORGE_BAILING_KDA_FUSED=0 disables fused Metal dispatch.
        {
            ScopedEnvVar disable_fused("VESPERFORGE_BAILING_KDA_FUSED", "0");
            const uint64_t q0 = kda_qkd_vfuse_dispatch_count();
            const uint64_t e0 = kda_percore_v_epilogue_dispatch_count();
            auto res = vf_bailing_kda_fused_gated_metal(
                q_raw, k_raw, v_raw, f_raw, b_raw, g_raw,
                conv_q, conv_k, conv_v, w_q, w_k, w_v,
                a_log, dt_bias, o_norm, state_in,
                h, d, q_scale, eps, lb, true, true, true);
            mx::eval({res.gated, res.state_out});
            check(all_finite(res.gated) && all_finite(res.state_out),
                  "VESPERFORGE_BAILING_KDA_FUSED=0 output must be finite");
            check(kda_qkd_vfuse_dispatch_count() == q0 &&
                      kda_percore_v_epilogue_dispatch_count() == e0,
                  "VESPERFORGE_BAILING_KDA_FUSED=0 must not dispatch QKD percore_v kernels");
        }

        // CPU default device fallback must not dispatch Metal QKD kernels.
        {
            ScopedDefaultDevice cpu_guard(mx::Device::cpu);
            const uint64_t q0 = kda_qkd_vfuse_dispatch_count();
            const uint64_t e0 = kda_percore_v_epilogue_dispatch_count();
            auto res = vf_bailing_kda_fused_gated_metal(
                q_raw, k_raw, v_raw, f_raw, b_raw, g_raw,
                conv_q, conv_k, conv_v, w_q, w_k, w_v,
                a_log, dt_bias, o_norm, state_in,
                h, d, q_scale, eps, lb, true, true, true);
            mx::eval({res.gated, res.state_out});
            check(all_finite(res.gated) && all_finite(res.state_out),
                  "CPU fallback fused_gated_metal output must be finite");
            check(kda_qkd_vfuse_dispatch_count() == q0 &&
                      kda_percore_v_epilogue_dispatch_count() == e0,
                  "CPU fallback must not dispatch Metal QKD kernels");
        }
    }

    std::cout << "PASS test_prework_qkd_vec4_and_mechanics\n";
}

void test_prefill_fused_cohort_zero_ulp_and_controls() {
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    std::mt19937 rng(7011);
    constexpr int d = 128;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(d));
    constexpr float eps = 1e-6f;
    constexpr float lb = -5.0f;

    auto run_ref_lanes = [&](const Array& q_raw, const Array& k_raw, const Array& v_raw,
                             const Array& f_raw, const Array& b_raw, const Array& g_raw,
                             const KdaLayerWeights& weights,
                             std::vector<KdaLayerState>& states,
                             const std::vector<int>& lens,
                             int heads, bool write_conv, bool write_state) -> Array {
        ScopedEnvVar disable_pfc("VESPERFORGE_BAILING_KDA_PREFILL_FUSED_COHORT", "0");
        const int p = heads * d;
        const int w_cnt = static_cast<int>(lens.size());
        std::vector<Array> outs;
        outs.reserve(static_cast<size_t>(w_cnt));
        int off = 0;
        for (int w = 0; w < w_cnt; ++w) {
            const int s0 = off;
            const int s1 = off + lens[static_cast<size_t>(w)];
            off = s1;
            Array ql = (w_cnt == 1) ? q_raw : mx::slice(q_raw, {s0, 0}, {s1, p});
            Array kl = (w_cnt == 1) ? k_raw : mx::slice(k_raw, {s0, 0}, {s1, p});
            Array vl = (w_cnt == 1) ? v_raw : mx::slice(v_raw, {s0, 0}, {s1, p});
            Array fl = (w_cnt == 1) ? f_raw : mx::slice(f_raw, {s0, 0}, {s1, p});
            Array bl = (w_cnt == 1) ? b_raw : mx::slice(b_raw, {s0, 0}, {s1, heads});
            Array gl = (w_cnt == 1) ? g_raw : mx::slice(g_raw, {s0, 0}, {s1, p});
            auto& st = states[static_cast<size_t>(w)];
            KdaFusedGatedResult res = vf_bailing_kda_fused_gated_metal(
                ql, kl, vl, fl, bl, gl,
                st.conv_q, st.conv_k, st.conv_v,
                weights.q_conv1d, weights.k_conv1d, weights.v_conv1d,
                weights.a_log, weights.dt_bias, weights.o_norm, st.recurrent,
                heads, d, q_scale, eps, lb, write_conv, write_state, true);
            if (write_conv) {
                st.conv_q = res.next_cq;
                st.conv_k = res.next_ck;
                st.conv_v = res.next_cv;
            }
            if (write_state) {
                st.recurrent = res.state_out;
            }
            outs.push_back(std::move(res.gated));
        }
        return (w_cnt == 1) ? outs[0] : mx::concatenate(outs, 0);
    };

    // 1. Exact 0-ULP parity across W=1 (T=4096, T=127), W=4 equal, W=4 ragged (with len < 3), and Air H=32.
    struct CaseSpec {
        const char* name;
        int heads;
        std::vector<int> lens;
        bool write_conv;
        bool write_state;
    };
    const std::vector<CaseSpec> cases = {
        {"W1_T4096_H64", 64, {4096}, true, true},
        {"W1_T127_H64", 64, {127}, true, true},
        {"W4_4x1024_H64", 64, {1024, 1024, 1024, 1024}, true, true},
        {"W4_ragged_257_64_13_1_H64", 64, {257, 64, 13, 1}, true, true},
        {"W4_4x128_H32_air", 32, {128, 128, 128, 128}, true, true},
        {"W4_no_conv_H64", 64, {73, 64, 11, 2}, false, true},
        {"W4_no_state_H64", 64, {73, 64, 11, 2}, true, false},
        {"W2_no_conv_no_state_H64", 64, {65, 19}, false, false},
    };

    for (const auto& cs : cases) {
        BailingV3Config cfg = BailingV3Config::mini_air();
        cfg.num_heads = cs.heads;
        cfg.head_dim = d;
        cfg.hidden_size = 64;
        const int p = cs.heads * d;
        const int width = static_cast<int>(cs.lens.size());
        std::array<int, 5> lane_offsets = {0, 0, 0, 0, 0};
        int max_len = 0;
        for (int w = 0; w < width; ++w) {
            lane_offsets[static_cast<size_t>(w + 1)] = lane_offsets[static_cast<size_t>(w)] + cs.lens[static_cast<size_t>(w)];
            max_len = std::max(max_len, cs.lens[static_cast<size_t>(w)]);
        }
        const int total_t = lane_offsets[static_cast<size_t>(width)];
        check(kda_prefill_fused_cohort_eligible(width, max_len, cs.heads, d),
              std::string(cs.name) + " must be eligible for prefill fused cohort");

        KdaLayerWeights weights;
        weights.q_conv1d = rand_bf16({p, 1, 4}, rng, 0.3f);
        weights.k_conv1d = rand_bf16({p, 1, 4}, rng, 0.3f);
        weights.v_conv1d = rand_bf16({p, 1, 4}, rng, 0.3f);
        weights.a_log = rand_f32({cs.heads}, rng, 0.2f);
        weights.dt_bias = rand_f32({p}, rng, 0.2f);
        weights.o_norm = rand_bf16({d}, rng, 1.0f);

        Array q_raw = rand_bf16({total_t, p}, rng, 0.35f);
        Array k_raw = rand_bf16({total_t, p}, rng, 0.35f);
        Array v_raw = rand_bf16({total_t, p}, rng, 0.35f);
        Array f_raw = rand_bf16({total_t, p}, rng, 0.5f);
        Array g_raw = rand_bf16({total_t, p}, rng, 0.5f);
        Array b_raw = rand_bf16({total_t, cs.heads}, rng, 0.5f);

        std::vector<KdaLayerState> st_new, st_ref;
        st_new.reserve(static_cast<size_t>(width));
        st_ref.reserve(static_cast<size_t>(width));
        for (int w = 0; w < width; ++w) {
            KdaLayerState s(cs.heads, d, 3);
            s.conv_q = rand_bf16({3, p}, rng, 0.25f);
            s.conv_k = rand_bf16({3, p}, rng, 0.25f);
            s.conv_v = rand_bf16({3, p}, rng, 0.25f);
            s.recurrent = rand_f32({cs.heads, d, d}, rng, 0.08f);
            mx::eval({s.conv_q, s.conv_k, s.conv_v, s.recurrent});
            st_new.push_back(s);
            st_ref.push_back(s);
        }
        mx::eval({weights.q_conv1d, weights.k_conv1d, weights.v_conv1d,
                  weights.a_log, weights.dt_bias, weights.o_norm,
                  q_raw, k_raw, v_raw, f_raw, g_raw, b_raw});

        std::array<KdaLayerState*, 4> st_ptrs = {nullptr, nullptr, nullptr, nullptr};
        for (int w = 0; w < width; ++w) {
            st_ptrs[static_cast<size_t>(w)] = &st_new[static_cast<size_t>(w)];
        }
        const uint64_t pfc_before = kda_prefill_fused_cohort_dispatch_count();
        Array gated_new = vf_bailing_kda_prefill_cohort_apply_lanes(
            q_raw, k_raw, v_raw, f_raw, b_raw, g_raw,
            weights, st_ptrs, width, lane_offsets, cfg,
            cs.write_conv, cs.write_state, nullptr);
        check(kda_prefill_fused_cohort_dispatch_count() == pfc_before + 1,
              std::string(cs.name) + " must increment prefill_fused_cohort counter by 1");

        Array gated_ref = run_ref_lanes(
            q_raw, k_raw, v_raw, f_raw, b_raw, g_raw,
            weights, st_ref, cs.lens, cs.heads, cs.write_conv, cs.write_state);

        check(all_finite(gated_new), std::string(cs.name) + " gated_new must be finite");
        check(bits_equal(gated_new, gated_ref),
              std::string(cs.name) + " gated must match reference at 0 ULP");
        for (int w = 0; w < width; ++w) {
            check(bits_equal(st_new[static_cast<size_t>(w)].conv_q, st_ref[static_cast<size_t>(w)].conv_q) &&
                      bits_equal(st_new[static_cast<size_t>(w)].conv_k, st_ref[static_cast<size_t>(w)].conv_k) &&
                      bits_equal(st_new[static_cast<size_t>(w)].conv_v, st_ref[static_cast<size_t>(w)].conv_v),
                  std::string(cs.name) + " lane " + std::to_string(w) + " conv_state must match at 0 ULP");
            check(bits_equal(st_new[static_cast<size_t>(w)].recurrent, st_ref[static_cast<size_t>(w)].recurrent),
                  std::string(cs.name) + " lane " + std::to_string(w) + " recurrent state must match at 0 ULP");
        }

        // For W=1 full-write cases, also verify vf_bailing_kda_fused_gated_metal routes to the new kernel.
        if (width == 1 && cs.write_conv && cs.write_state) {
            const uint64_t b0 = kda_prefill_fused_cohort_dispatch_count();
            KdaFusedGatedResult via_single = vf_bailing_kda_fused_gated_metal(
                q_raw, k_raw, v_raw, f_raw, b_raw, g_raw,
                st_ref[0].conv_q, st_ref[0].conv_k, st_ref[0].conv_v,
                weights.q_conv1d, weights.k_conv1d, weights.v_conv1d,
                weights.a_log, weights.dt_bias, weights.o_norm, st_ref[0].recurrent,
                cs.heads, d, q_scale, eps, lb, true, true, true);
            check(kda_prefill_fused_cohort_dispatch_count() == b0 + 1,
                  std::string(cs.name) + " single-lane fused_gated_metal must dispatch prefill_fused_cohort");
            mx::eval({via_single.gated, via_single.state_out});
            check(all_finite(via_single.gated) && all_finite(via_single.state_out),
                  std::string(cs.name) + " single-lane fused_gated_metal must stay finite");
        }
    }

    // 2. Poisoned qNaN buffer pool physical reuse test on ragged W=4 {65, 19, 13, 1}, H=64.
    {
        constexpr int heads = 64;
        constexpr int p = heads * d;
        constexpr int width = 4;
        const std::vector<int> lens = {65, 19, 13, 1};
        const std::array<int, 5> lane_offsets = {0, 65, 84, 97, 98};
        const int total_t = lane_offsets[4];

        KdaLayerWeights weights;
        weights.q_conv1d = rand_bf16({p, 4}, rng, 0.25f);
        weights.k_conv1d = rand_bf16({p, 4}, rng, 0.25f);
        weights.v_conv1d = rand_bf16({p, 4}, rng, 0.25f);
        weights.a_log = rand_f32({heads}, rng, 0.2f);
        weights.dt_bias = rand_f32({p}, rng, 0.2f);
        weights.o_norm = rand_bf16({d}, rng, 1.0f);

        Array q_raw = rand_bf16({total_t, p}, rng, 0.3f);
        Array k_raw = rand_bf16({total_t, p}, rng, 0.3f);
        Array v_raw = rand_bf16({total_t, p}, rng, 0.3f);
        Array f_raw = rand_bf16({total_t, p}, rng, 0.5f);
        Array g_raw = rand_bf16({total_t, p}, rng, 0.5f);
        Array b_raw = rand_bf16({total_t, heads}, rng, 0.5f);

        std::vector<KdaLayerState> st_ref;
        std::vector<Array> conv_parts;
        std::array<const Array*, 4> st_ptrs = {nullptr, nullptr, nullptr, nullptr};
        for (int w = 0; w < width; ++w) {
            KdaLayerState s(heads, d, 3);
            s.conv_q = rand_bf16({3, p}, rng, 0.2f);
            s.conv_k = rand_bf16({3, p}, rng, 0.2f);
            s.conv_v = rand_bf16({3, p}, rng, 0.2f);
            s.recurrent = rand_f32({heads, d, d}, rng, 0.08f);
            mx::eval({s.conv_q, s.conv_k, s.conv_v, s.recurrent});
            st_ref.push_back(s);
        }
        std::vector<KdaLayerState> st_in = st_ref;
        for (int w = 0; w < width; ++w) {
            conv_parts.push_back(st_in[static_cast<size_t>(w)].conv_q);
            conv_parts.push_back(st_in[static_cast<size_t>(w)].conv_k);
            conv_parts.push_back(st_in[static_cast<size_t>(w)].conv_v);
            st_ptrs[static_cast<size_t>(w)] = &st_in[static_cast<size_t>(w)].recurrent;
        }
        Array conv_all = mx::concatenate(conv_parts, 0);
        mx::eval({weights.q_conv1d, weights.k_conv1d, weights.v_conv1d,
                  weights.a_log, weights.dt_bias, weights.o_norm,
                  q_raw, k_raw, v_raw, f_raw, g_raw, b_raw, conv_all});

        Array ref_gated = run_ref_lanes(
            q_raw, k_raw, v_raw, f_raw, b_raw, g_raw,
            weights, st_ref, lens, heads, true, true);
        mx::eval(ref_gated);
        for (int w = 0; w < width; ++w) {
            mx::eval({st_ref[static_cast<size_t>(w)].conv_q,
                      st_ref[static_cast<size_t>(w)].conv_k,
                      st_ref[static_cast<size_t>(w)].conv_v,
                      st_ref[static_cast<size_t>(w)].recurrent});
        }
        mx::synchronize();

        std::set<uintptr_t> poisoned_gated, poisoned_conv, poisoned_state;
        mx::clear_cache();
        {
            const std::vector<float> nan_g(static_cast<size_t>(total_t) * p, std::numeric_limits<float>::quiet_NaN());
            const std::vector<float> nan_c(static_cast<size_t>(width * 9) * p, std::numeric_limits<float>::quiet_NaN());
            const std::vector<float> nan_s(static_cast<size_t>(heads) * d * d, std::numeric_limits<float>::quiet_NaN());
            std::vector<Array> jg, jc, js;
            for (int i = 0; i < 8; ++i) {
                jg.push_back(mx::astype(Array(nan_g.data(), {total_t, p}, mx::float32), mx::bfloat16));
                jc.push_back(mx::astype(Array(nan_c.data(), {width * 9, p}, mx::float32), mx::bfloat16));
                js.push_back(Array(nan_s.data(), {heads, d, d}, mx::float32));
            }
            mx::eval(jg);
            mx::eval(jc);
            mx::eval(js);
            mx::synchronize();
            for (const auto& a : jg) poisoned_gated.insert(reinterpret_cast<uintptr_t>(a.data<void>()));
            for (const auto& a : jc) poisoned_conv.insert(reinterpret_cast<uintptr_t>(a.data<void>()));
            for (const auto& a : js) poisoned_state.insert(reinterpret_cast<uintptr_t>(a.data<void>()));
        }

        KdaCohortGatedResult res = vf_bailing_kda_percore_fused_cohort_metal(
            q_raw, k_raw, v_raw, f_raw, b_raw, g_raw, conv_all,
            weights.q_conv1d, weights.k_conv1d, weights.v_conv1d,
            weights.a_log, weights.dt_bias, weights.o_norm, st_ptrs,
            width, lane_offsets, heads, d, q_scale, eps, lb, true, true);
        mx::eval({res.gated, res.next_conv,
                  res.state_out[0], res.state_out[1], res.state_out[2], res.state_out[3]});
        mx::synchronize();

        check(poisoned_gated.contains(reinterpret_cast<uintptr_t>(res.gated.data<void>())),
              "prefill fused cohort poisoned-pool gated must reuse a freed buffer");
        check(poisoned_conv.contains(reinterpret_cast<uintptr_t>(res.next_conv.data<void>())),
              "prefill fused cohort poisoned-pool next_conv must reuse a freed buffer");
        for (int w = 0; w < width; ++w) {
            check(poisoned_state.contains(reinterpret_cast<uintptr_t>(res.state_out[static_cast<size_t>(w)].data<void>())),
                  "prefill fused cohort poisoned-pool state_out must reuse a freed buffer");
            check(all_finite(res.state_out[static_cast<size_t>(w)]),
                  "prefill fused cohort poisoned-pool state_out must be finite");
            check(bits_equal(res.state_out[static_cast<size_t>(w)], st_ref[static_cast<size_t>(w)].recurrent),
                  "prefill fused cohort poisoned-pool state_out must match at 0 ULP");
        }
        check(all_finite(res.gated) && all_finite(res.next_conv),
              "prefill fused cohort poisoned-pool gated/next_conv must be finite");
        check(bits_equal(res.gated, ref_gated),
              "prefill fused cohort poisoned-pool gated must match at 0 ULP");
    }

    // 3. Probe isolation, ENV=0 switches, and CPU fallback guards.
    {
        constexpr int heads = 64;
        constexpr int t = 64;
        constexpr int p = heads * d;
        Array q_raw = rand_bf16({t, p}, rng, 0.25f);
        Array k_raw = rand_bf16({t, p}, rng, 0.25f);
        Array v_raw = rand_bf16({t, p}, rng, 0.25f);
        Array f_raw = rand_bf16({t, p}, rng, 0.25f);
        Array g_raw = rand_bf16({t, p}, rng, 0.25f);
        Array b_raw = rand_bf16({t, heads}, rng, 0.25f);
        Array cq = rand_bf16({3, p}, rng, 0.2f);
        Array ck = rand_bf16({3, p}, rng, 0.2f);
        Array cv = rand_bf16({3, p}, rng, 0.2f);
        Array w_q = rand_bf16({p, 4}, rng, 0.2f);
        Array w_k = rand_bf16({p, 4}, rng, 0.2f);
        Array w_v = rand_bf16({p, 4}, rng, 0.2f);
        Array a_log = rand_f32({heads}, rng, 0.2f);
        Array dt_bias = rand_f32({p}, rng, 0.2f);
        Array o_norm = rand_bf16({d}, rng, 1.0f);
        Array state_in = rand_f32({heads, d, d}, rng, 0.1f);
        mx::eval({q_raw, k_raw, v_raw, f_raw, g_raw, b_raw,
                  cq, ck, cv, w_q, w_k, w_v, a_log, dt_bias, o_norm, state_in});

        const uint64_t pfc0 = kda_prefill_fused_cohort_dispatch_count();
        const uint64_t qkd0 = kda_qkd_vfuse_dispatch_count();
        const uint64_t epi0 = kda_percore_v_epilogue_dispatch_count();
        const uint64_t stk0 = kda_stock_fused_dispatch_count();
        check(kda_prefill_fused_cohort_probe_once(),
              "kda_prefill_fused_cohort_probe_once must succeed");
        check(kda_prefill_fused_cohort_dispatch_count() == pfc0 &&
                  kda_qkd_vfuse_dispatch_count() == qkd0 &&
                  kda_percore_v_epilogue_dispatch_count() == epi0 &&
                  kda_stock_fused_dispatch_count() == stk0,
              "kda_prefill_fused_cohort_probe_once must preserve all dispatch counters");

        {
            ScopedEnvVar disable_pfc("VESPERFORGE_BAILING_KDA_PREFILL_FUSED_COHORT", "0");
            check(!kda_prefill_fused_cohort_eligible(4, 1024, heads, d),
                  "VESPERFORGE_BAILING_KDA_PREFILL_FUSED_COHORT=0 must disable eligibility");
            const uint64_t c0 = kda_prefill_fused_cohort_dispatch_count();
            const uint64_t e0 = kda_percore_v_epilogue_dispatch_count();
            auto res = vf_bailing_kda_fused_gated_metal(
                q_raw, k_raw, v_raw, f_raw, b_raw, g_raw,
                cq, ck, cv, w_q, w_k, w_v, a_log, dt_bias, o_norm, state_in,
                heads, d, q_scale, eps, lb, true, true, true);
            mx::eval({res.gated, res.state_out});
            check(all_finite(res.gated) && all_finite(res.state_out),
                  "PREFILL_FUSED_COHORT=0 output must be finite");
            check(kda_prefill_fused_cohort_dispatch_count() == c0,
                  "PREFILL_FUSED_COHORT=0 must not dispatch prefill_fused_cohort");
            check(kda_percore_v_epilogue_dispatch_count() == e0 + 1,
                  "PREFILL_FUSED_COHORT=0 must fall back to percore_v_epilogue");
        }

        {
            ScopedEnvVar disable_fused("VESPERFORGE_BAILING_KDA_FUSED", "0");
            const uint64_t c0 = kda_prefill_fused_cohort_dispatch_count();
            auto res = vf_bailing_kda_fused_gated_metal(
                q_raw, k_raw, v_raw, f_raw, b_raw, g_raw,
                cq, ck, cv, w_q, w_k, w_v, a_log, dt_bias, o_norm, state_in,
                heads, d, q_scale, eps, lb, true, true, true);
            mx::eval({res.gated, res.state_out});
            check(all_finite(res.gated) && all_finite(res.state_out),
                  "VESPERFORGE_BAILING_KDA_FUSED=0 output must be finite");
            check(kda_prefill_fused_cohort_dispatch_count() == c0,
                  "VESPERFORGE_BAILING_KDA_FUSED=0 must not dispatch prefill_fused_cohort");
        }

        {
            ScopedDefaultDevice cpu_guard(mx::Device::cpu);
            const uint64_t c0 = kda_prefill_fused_cohort_dispatch_count();
            auto res = vf_bailing_kda_fused_gated_metal(
                q_raw, k_raw, v_raw, f_raw, b_raw, g_raw,
                cq, ck, cv, w_q, w_k, w_v, a_log, dt_bias, o_norm, state_in,
                heads, d, q_scale, eps, lb, true, true, true);
            mx::eval({res.gated, res.state_out});
            check(all_finite(res.gated) && all_finite(res.state_out),
                  "CPU fallback output must be finite");
            check(kda_prefill_fused_cohort_dispatch_count() == c0,
                  "CPU fallback must not dispatch prefill_fused_cohort");
        }
    }

    std::cout << "PASS test_prefill_fused_cohort_zero_ulp_and_controls\n";
}

void bench_prefill_fused_cohort() {
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    std::mt19937 rng(7019);
    constexpr int d = 128;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(d));
    constexpr float eps = 1e-6f;
    constexpr float lb = -5.0f;

    struct BenchCell {
        const char* id;
        int heads;
        std::vector<int> lens;
    };
    const std::vector<BenchCell> cells = {
        {"G1", 64, {1024, 1024, 1024, 1024}},
        {"G2", 64, {4096}},
        {"G3", 64, {1024, 512, 768, 256}},
        {"G4", 64, {1024, 1024}},
        {"G5", 32, {1024, 1024, 1024, 1024}},
        {"G6", 64, {64, 127, 65, 192}},
    };

    std::cout << "cell,width,heads,lens,a_median_ms,b_median_ms,speedup_pct,peak_a_mib,peak_b_mib,delta_peak_mib,memcmp_zero_ulp\n";

    auto median_of = [](std::vector<double> v) -> double {
        std::sort(v.begin(), v.end());
        const size_t n = v.size();
        return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    };

    for (const auto& cell : cells) {
        const int heads = cell.heads;
        const int p = heads * d;
        const int width = static_cast<int>(cell.lens.size());
        std::array<int, 5> lane_offsets = {0, 0, 0, 0, 0};
        std::string lens_str;
        for (int w = 0; w < width; ++w) {
            lane_offsets[static_cast<size_t>(w + 1)] = lane_offsets[static_cast<size_t>(w)] + cell.lens[static_cast<size_t>(w)];
            if (w > 0) lens_str += "+";
            lens_str += std::to_string(cell.lens[static_cast<size_t>(w)]);
        }
        const int total_t = lane_offsets[static_cast<size_t>(width)];

        BailingV3Config cfg = BailingV3Config::mini_air();
        cfg.num_heads = heads;
        cfg.head_dim = d;
        cfg.hidden_size = 64;

        KdaLayerWeights weights;
        weights.q_conv1d = rand_bf16({p, 1, 4}, rng, 0.3f);
        weights.k_conv1d = rand_bf16({p, 1, 4}, rng, 0.3f);
        weights.v_conv1d = rand_bf16({p, 1, 4}, rng, 0.3f);
        weights.a_log = rand_f32({heads}, rng, 0.2f);
        weights.dt_bias = rand_f32({p}, rng, 0.2f);
        weights.o_norm = rand_bf16({d}, rng, 1.0f);

        Array q_raw = rand_bf16({total_t, p}, rng, 0.35f);
        Array k_raw = rand_bf16({total_t, p}, rng, 0.35f);
        Array v_raw = rand_bf16({total_t, p}, rng, 0.35f);
        Array f_raw = rand_bf16({total_t, p}, rng, 0.5f);
        Array g_raw = rand_bf16({total_t, p}, rng, 0.5f);
        Array b_raw = rand_bf16({total_t, heads}, rng, 0.5f);

        std::vector<KdaLayerState> base_states;
        base_states.reserve(static_cast<size_t>(width));
        for (int w = 0; w < width; ++w) {
            KdaLayerState s(heads, d, 3);
            s.conv_q = rand_bf16({3, p}, rng, 0.25f);
            s.conv_k = rand_bf16({3, p}, rng, 0.25f);
            s.conv_v = rand_bf16({3, p}, rng, 0.25f);
            s.recurrent = rand_f32({heads, d, d}, rng, 0.08f);
            mx::eval({s.conv_q, s.conv_k, s.conv_v, s.recurrent});
            base_states.push_back(std::move(s));
        }
        mx::eval({weights.q_conv1d, weights.k_conv1d, weights.v_conv1d,
                  weights.a_log, weights.dt_bias, weights.o_norm,
                  q_raw, k_raw, v_raw, f_raw, g_raw, b_raw});
        mx::synchronize();

        auto run_baseline = [&]() -> std::pair<Array, std::vector<KdaLayerState>> {
            ScopedEnvVar disable_pfc("VESPERFORGE_BAILING_KDA_PREFILL_FUSED_COHORT", "0");
            std::vector<KdaLayerState> st = base_states;
            std::vector<Array> outs;
            std::vector<Array> roots;
            outs.reserve(static_cast<size_t>(width));
            for (int w = 0; w < width; ++w) {
                const int s0 = lane_offsets[static_cast<size_t>(w)];
                const int s1 = lane_offsets[static_cast<size_t>(w + 1)];
                Array ql = (width == 1) ? q_raw : mx::slice(q_raw, {s0, 0}, {s1, p});
                Array kl = (width == 1) ? k_raw : mx::slice(k_raw, {s0, 0}, {s1, p});
                Array vl = (width == 1) ? v_raw : mx::slice(v_raw, {s0, 0}, {s1, p});
                Array fl = (width == 1) ? f_raw : mx::slice(f_raw, {s0, 0}, {s1, p});
                Array bl = (width == 1) ? b_raw : mx::slice(b_raw, {s0, 0}, {s1, heads});
                Array gl = (width == 1) ? g_raw : mx::slice(g_raw, {s0, 0}, {s1, p});
                KdaFusedGatedResult res = vf_bailing_kda_fused_gated_metal(
                    ql, kl, vl, fl, bl, gl,
                    st[static_cast<size_t>(w)].conv_q,
                    st[static_cast<size_t>(w)].conv_k,
                    st[static_cast<size_t>(w)].conv_v,
                    weights.q_conv1d, weights.k_conv1d, weights.v_conv1d,
                    weights.a_log, weights.dt_bias, weights.o_norm,
                    st[static_cast<size_t>(w)].recurrent,
                    heads, d, q_scale, eps, lb, true, true, true);
                st[static_cast<size_t>(w)].conv_q = res.next_cq;
                st[static_cast<size_t>(w)].conv_k = res.next_ck;
                st[static_cast<size_t>(w)].conv_v = res.next_cv;
                st[static_cast<size_t>(w)].recurrent = res.state_out;
                st[static_cast<size_t>(w)].collect_roots(roots);
                outs.push_back(std::move(res.gated));
            }
            Array gated = (width == 1) ? outs[0] : mx::concatenate(outs, 0);
            roots.push_back(gated);
            mx::eval(roots);
            return {std::move(gated), std::move(st)};
        };

        auto run_fused = [&]() -> std::pair<Array, std::vector<KdaLayerState>> {
            std::vector<KdaLayerState> st = base_states;
            std::array<KdaLayerState*, 4> st_ptrs = {nullptr, nullptr, nullptr, nullptr};
            for (int w = 0; w < width; ++w) {
                st_ptrs[static_cast<size_t>(w)] = &st[static_cast<size_t>(w)];
            }
            std::vector<Array> roots;
            Array gated = vf_bailing_kda_prefill_cohort_apply_lanes(
                q_raw, k_raw, v_raw, f_raw, b_raw, g_raw,
                weights, st_ptrs, width, lane_offsets, cfg,
                true, true, &roots);
            roots.push_back(gated);
            mx::eval(roots);
            return {std::move(gated), std::move(st)};
        };

        // Correctness check (0-ULP memcmp) before timing.
        bool zero_ulp = true;
        {
            auto [ga, sa] = run_baseline();
            auto [gb, sb] = run_fused();
            mx::synchronize();
            zero_ulp = bits_equal(ga, gb);
            for (int w = 0; w < width && zero_ulp; ++w) {
                zero_ulp = bits_equal(sa[static_cast<size_t>(w)].conv_q, sb[static_cast<size_t>(w)].conv_q) &&
                           bits_equal(sa[static_cast<size_t>(w)].conv_k, sb[static_cast<size_t>(w)].conv_k) &&
                           bits_equal(sa[static_cast<size_t>(w)].conv_v, sb[static_cast<size_t>(w)].conv_v) &&
                           bits_equal(sa[static_cast<size_t>(w)].recurrent, sb[static_cast<size_t>(w)].recurrent);
            }
        }

        // Isolated peak memory measurements (separate scopes so out_a and out_b never coexist).
        size_t peak_a_bytes = 0;
        {
            mx::synchronize();
            mx::clear_cache();
            mx::reset_peak_memory();
            auto out_a = run_baseline();
            mx::synchronize();
            peak_a_bytes = mx::get_peak_memory();
            (void)out_a;
        }
        size_t peak_b_bytes = 0;
        {
            mx::synchronize();
            mx::clear_cache();
            mx::reset_peak_memory();
            auto out_b = run_fused();
            mx::synchronize();
            peak_b_bytes = mx::get_peak_memory();
            (void)out_b;
        }

        // Warmup 3x each.
        for (int i = 0; i < 3; ++i) {
            auto a = run_baseline();
            mx::synchronize();
            (void)a;
            auto b = run_fused();
            mx::synchronize();
            (void)b;
        }

        // 8x ABBA timing.
        std::vector<double> times_a, times_b;
        times_a.reserve(16);
        times_b.reserve(16);
        auto time_one = [&](auto&& fn) -> double {
            mx::synchronize();
            const auto t0 = std::chrono::steady_clock::now();
            auto out = fn();
            mx::synchronize();
            const auto t1 = std::chrono::steady_clock::now();
            (void)out;
            return std::chrono::duration<double, std::milli>(t1 - t0).count();
        };
        for (int r = 0; r < 8; ++r) {
            times_a.push_back(time_one(run_baseline));
            times_b.push_back(time_one(run_fused));
            times_b.push_back(time_one(run_fused));
            times_a.push_back(time_one(run_baseline));
        }

        const double med_a = median_of(times_a);
        const double med_b = median_of(times_b);
        const double speedup_pct = (med_a / med_b - 1.0) * 100.0;
        const double peak_a_mib = static_cast<double>(peak_a_bytes) / (1024.0 * 1024.0);
        const double peak_b_mib = static_cast<double>(peak_b_bytes) / (1024.0 * 1024.0);
        const double delta_peak_mib =
            static_cast<double>(static_cast<int64_t>(peak_b_bytes) - static_cast<int64_t>(peak_a_bytes)) /
            (1024.0 * 1024.0);

        std::cout << cell.id << "," << width << "," << heads << "," << lens_str << ","
                  << std::fixed << std::setprecision(3)
                  << med_a << "," << med_b << "," << std::setprecision(2) << speedup_pct << ","
                  << peak_a_mib << "," << peak_b_mib << "," << delta_peak_mib << ","
                  << (zero_ulp ? "true" : "false") << "\n";
        std::cout.flush();
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string_view(argv[1]) == "--bench-prefill-fused-cohort") {
        bench_prefill_fused_cohort();
        return 0;
    }
    if (argc > 1 && std::string_view(argv[1]) == "--test-prefill-fused-cohort") {
        test_prefill_fused_cohort_zero_ulp_and_controls();
        return 0;
    }
    test_prework_parity_and_row_exact();
    test_recurrence_worst_gate_and_seq_exact();
    test_output_gate_parity_and_row_exact();
    test_verify_and_rs_replay_zero_ulp();
    test_percore_v_epilogue_zero_ulp_and_controls();
    test_cohort_batch_zero_ulp_and_controls();
    test_kda_isolated_special_values();
    test_cohort_commit_zero_ulp_and_controls();
    test_ragged_cohort_verify_commit_zero_ulp_and_guards();
    test_prework_qkd_vec4_and_mechanics();
    test_prefill_fused_cohort_zero_ulp_and_controls();
    run_microbenchmarks();
    std::cout << "ALL native_bailing_kda TESTS PASSED\n";
    return 0;
}
