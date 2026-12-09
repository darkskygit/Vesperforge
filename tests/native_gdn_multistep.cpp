// Multi-step register-resident GDN decode & W x HV single-launch gate.
// Build on macOS (Apple Silicon) with MLX:
//   c++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" tests/native_gdn_multistep.cpp \
//     -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc \
//     -framework Metal -framework Foundation -framework Accelerate \
//     -o target/native_gdn_multistep
//   target/native_gdn_multistep [--timing-gate]

#include "gdn_multi_step.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace {
using namespace vf;
using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

void check(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

// Wall-clock JIT limits fail the run only with --timing-gate on an idle host.
// A shared GPU makes single-call times noisy, so the default run prints a miss.
bool timing_gate = false;

void check_timing(bool cond, const std::string& msg) {
    if (timing_gate) {
        check(cond, msg);
    } else if (!cond) {
        std::printf("TIMING (not gated) %s\n", msg.c_str());
    }
}

bool bytes_equal(const Array& a, const Array& b) {
    if (a.dtype() != b.dtype() || a.shape() != b.shape()) {
        return false;
    }
    auto ac = mx::contiguous(a);
    auto bc = mx::contiguous(b);
    mx::eval(ac, bc);
    if (ac.nbytes() != bc.nbytes()) {
        return false;
    }
    return std::memcmp(ac.data<uint8_t>(), bc.data<uint8_t>(), ac.nbytes()) == 0;
}

Array make_bf16(const mx::Shape& shape, uint32_t seed, float std_dev = 0.8f) {
    return mx::astype(
        mx::random::normal(shape, mx::float32, 0.0f, std_dev, mx::random::key(seed)),
        mx::bfloat16);
}

Array make_f32(const mx::Shape& shape, uint32_t seed, float std_dev = 0.25f) {
    return mx::random::normal(shape, mx::float32, 0.0f, std_dev, mx::random::key(seed));
}

struct TestBundle {
    Array qkv;
    Array z;
    Array b;
    Array a;
    Array conv_states;
    Array conv_weight;
    Array rate_log;
    Array step_bias;
    Array states;
    Array norm;
};

TestBundle make_bundle(int hv, int lanes, int steps, mx::Dtype rate_dtype, uint32_t seed_base) {
    const int c = gdn::channels_for(hv);
    const int rows = lanes * steps;
    auto qkv = make_bf16({rows, c}, seed_base + 1, 0.9f);
    auto z = make_bf16({rows, hv * gdn::dim}, seed_base + 2, 1.2f);
    auto b = make_bf16({rows, hv}, seed_base + 3, 1.1f);
    auto a = make_bf16({rows, hv}, seed_base + 4, 0.9f);
    auto conv_states = make_bf16({lanes, gdn::tail, c}, seed_base + 5, 0.7f);
    auto conv_weight = make_bf16({c, gdn::conv_width, 1}, seed_base + 6, 0.35f);
    auto rate_log = rate_dtype == mx::float32
        ? make_f32({hv}, seed_base + 7, 0.45f)
        : make_bf16({hv}, seed_base + 7, 0.45f);
    auto step_bias = make_bf16({hv}, seed_base + 8, 0.4f);
    auto states = make_f32({lanes, hv, gdn::dim, gdn::dim}, seed_base + 9, 0.2f);
    auto norm = make_bf16({gdn::dim}, seed_base + 10, 1.0f);
    mx::eval({qkv, z, b, a, conv_states, conv_weight, rate_log, step_bias, states, norm});
    return {std::move(qkv), std::move(z), std::move(b), std::move(a),
            std::move(conv_states), std::move(conv_weight), std::move(rate_log),
            std::move(step_bias), std::move(states), std::move(norm)};
}

template <bool DenseVariant>
void run_parity_case(int hv, int lanes, int steps, mx::Dtype rate_dtype,
                     bool save_checkpoints, bool non_contiguous, uint32_t seed_base) {
    const int c = gdn::channels_for(hv);
    auto data = make_bundle(hv, lanes, steps, rate_dtype, seed_base);

    // Run serial reference using original single-step vf::gdn::decode.
    std::vector<Array> ref_outs;
    std::vector<Array> ref_conv_final;
    std::vector<Array> ref_state_final;
    std::vector<Array> ref_conv_cps;
    std::vector<Array> ref_state_cps;
    ref_outs.reserve(static_cast<size_t>(lanes) * steps);

    for (int w = 0; w < lanes; ++w) {
        auto cur_conv = mx::reshape(
            mx::slice(data.conv_states, {w, 0, 0}, {w + 1, gdn::tail, c}),
            {gdn::tail, c});
        auto cur_state = mx::slice(data.states, {w, 0, 0, 0}, {w + 1, hv, gdn::dim, gdn::dim});
        for (int s = 0; s < steps; ++s) {
            const int row = w * steps + s;
            auto step_qkv = mx::slice(data.qkv, {row, 0}, {row + 1, c});
            auto step_z = mx::reshape(mx::slice(data.z, {row, 0}, {row + 1, hv * gdn::dim}),
                                      {1, 1, hv, gdn::dim});
            auto step_b = mx::slice(data.b, {row, 0}, {row + 1, hv});
            auto step_a = mx::slice(data.a, {row, 0}, {row + 1, hv});
            auto dec = gdn::decode<DenseVariant>(
                step_qkv, step_z, step_b, step_a, cur_conv, data.conv_weight,
                data.rate_log, data.step_bias, cur_state, data.norm, 1e-6f);
            cur_conv = std::move(dec[0]);
            cur_state = std::move(dec[1]);
            ref_outs.push_back(std::move(dec[2]));
            if (save_checkpoints && s + 1 < steps) {
                ref_conv_cps.push_back(cur_conv);
                ref_state_cps.push_back(cur_state);
            }
        }
        ref_conv_final.push_back(cur_conv);
        ref_state_final.push_back(cur_state);
    }
    auto ref_out_all = mx::concatenate(std::move(ref_outs), 0);

    // Optionally wrap inputs as non-contiguous slices to exercise stride normalization.
    Array qkv_in = data.qkv;
    Array z_in = data.z;
    Array b_in = data.b;
    Array a_in = data.a;
    Array conv_in = data.conv_states;
    if (non_contiguous) {
        qkv_in = mx::slice(mx::concatenate({data.qkv, data.qkv}, 1), {0, 0}, {lanes * steps, c});
        z_in = mx::slice(mx::concatenate({data.z, data.z}, 1), {0, 0}, {lanes * steps, hv * gdn::dim});
        b_in = mx::slice(mx::concatenate({data.b, data.b}, 1), {0, 0}, {lanes * steps, hv});
        a_in = mx::slice(mx::concatenate({data.a, data.a}, 1), {0, 0}, {lanes * steps, hv});
        conv_in = mx::slice(mx::concatenate({data.conv_states, data.conv_states}, 2),
                            {0, 0, 0}, {lanes, gdn::tail, c});
        mx::eval({qkv_in, z_in, b_in, a_in, conv_in});
    }

    // Keep a snapshot of initial states to verify S_0 stays strictly read-only.
    auto states_copy = mx::contiguous(data.states);
    mx::eval(states_copy);

    auto actual = gdn_multistep::decode<DenseVariant>(
        qkv_in, z_in, b_in, a_in, conv_in, data.conv_weight,
        data.rate_log, data.step_bias, data.states, data.norm,
        1e-6f, lanes, steps, save_checkpoints);

    const std::string tag = "hv=" + std::to_string(hv) +
        " dense=" + std::to_string(DenseVariant) +
        " W=" + std::to_string(lanes) +
        " R=" + std::to_string(steps) +
        " rate=" + (rate_dtype == mx::float32 ? "f32" : "bf16") +
        " cp=" + std::to_string(save_checkpoints) +
        " nc=" + std::to_string(non_contiguous);

    check(bytes_equal(actual.out, ref_out_all), "out 0-ULP mismatch for " + tag);
    check(bytes_equal(data.states, states_copy), "state_in was mutated for " + tag);
    for (int w = 0; w < lanes; ++w) {
        check(bytes_equal(actual.lane_conv_out(w), ref_conv_final[w]),
              "conv_out 0-ULP mismatch at lane " + std::to_string(w) + " for " + tag);
        check(bytes_equal(actual.lane_state_out(w), ref_state_final[w]),
              "state_out 0-ULP mismatch at lane " + std::to_string(w) + " for " + tag);
        if (save_checkpoints && steps > 1) {
            // accept == 0 and accept == T must reuse S_0 and state_final with zero rs_replay launches.
            const uint64_t before_boundary = gdn_multistep::replay_calls;
            auto s0_view = mx::slice(states_copy, {w, 0, 0, 0}, {w + 1, hv, gdn::dim, gdn::dim});
            check(bytes_equal(actual.replay_state(w, 0), s0_view),
                  "accept=0 0-ULP mismatch at lane=" + std::to_string(w) + " for " + tag);
            check(bytes_equal(actual.replay_state(w, steps), ref_state_final[w]),
                  "accept=T 0-ULP mismatch at lane=" + std::to_string(w) + " for " + tag);
            check(gdn_multistep::replay_calls == before_boundary,
                  "accept=0 or accept=T invoked rs_replay for " + tag);
            for (int s = 0; s < steps - 1; ++s) {
                const int idx = w * (steps - 1) + s;
                check(bytes_equal(actual.lane_conv_checkpoint(w, s), ref_conv_cps[idx]),
                      "conv_checkpoint 0-ULP mismatch at lane=" + std::to_string(w) +
                      " step=" + std::to_string(s) + " for " + tag);
                check(bytes_equal(actual.lane_state_checkpoint(w, s), ref_state_cps[idx]),
                      "state_checkpoint 0-ULP mismatch at lane=" + std::to_string(w) +
                      " step=" + std::to_string(s) + " for " + tag);
            }
        }
    }
    if (!save_checkpoints || steps == 1) {
        check(!actual.replay.has_value(), "unexpected replay tensors for " + tag);
    }
}

void eval_result(const gdn_multistep::Result& res) {
    std::vector<Array> roots{res.conv_out, res.state_out, res.out};
    if (res.replay) {
        roots.push_back(res.replay->k);
        roots.push_back(res.replay->gd);
    }
    mx::eval(std::move(roots));
}

void test_cold_zero_jit() {
    std::printf("[1/4] Cold-start zero-JIT gate...\n");
    const auto check_geom = [&](int hv, bool dense_variant, uint32_t seed) {
        // Warm ONLY (W=1, R=2, save_checkpoints=true) directly.
        auto warm_in = make_bundle(hv, 1, 2, mx::float32, seed);
        auto warm_res = gdn_multistep::decode(
            warm_in.qkv, warm_in.z, warm_in.b, warm_in.a, warm_in.conv_states,
            warm_in.conv_weight, warm_in.rate_log, warm_in.step_bias,
            warm_in.states, warm_in.norm, 1e-6f, 1, 2, dense_variant, true);
        eval_result(warm_res);
        mx::eval(warm_res.lane_state_checkpoint(0, 0));

        // First-ever (W=1, R=3) must reuse compiled pipeline (< 2.0 ms).
        auto in_1x3 = make_bundle(hv, 1, 3, mx::float32, seed + 100);
        const auto t0 = Clock::now();
        auto r_1x3 = gdn_multistep::decode(
            in_1x3.qkv, in_1x3.z, in_1x3.b, in_1x3.a, in_1x3.conv_states,
            in_1x3.conv_weight, in_1x3.rate_log, in_1x3.step_bias,
            in_1x3.states, in_1x3.norm, 1e-6f, 1, 3, dense_variant, true);
        eval_result(r_1x3);
        const double ms_1x3 = elapsed_ms(t0);

        const auto tr = Clock::now();
        mx::eval(r_1x3.lane_state_checkpoint(0, 1));
        const double ms_replay = elapsed_ms(tr);
        check_timing(ms_replay < 2.0, "Cold JIT spike on rs_replay (W=1, accept=2): " + std::to_string(ms_replay) + " ms");

        // First-ever (W=4, R=4) must reuse compiled pipeline (zero JIT spike vs warm steady state).
        auto in_4x4 = make_bundle(hv, 4, 4, mx::float32, seed + 200);
        const auto t1 = Clock::now();
        auto r_4x4 = gdn_multistep::decode(
            in_4x4.qkv, in_4x4.z, in_4x4.b, in_4x4.a, in_4x4.conv_states,
            in_4x4.conv_weight, in_4x4.rate_log, in_4x4.step_bias,
            in_4x4.states, in_4x4.norm, 1e-6f, 4, 4, dense_variant, true);
        eval_result(r_4x4);
        const double ms_4x4 = elapsed_ms(t1);

        // Warm steady-state (W=4, R=4) for comparison.
        std::vector<double> warm_4x4;
        for (int k = 0; k < 5; ++k) {
            const auto tw = Clock::now();
            auto rw = gdn_multistep::decode(
                in_4x4.qkv, in_4x4.z, in_4x4.b, in_4x4.a, in_4x4.conv_states,
                in_4x4.conv_weight, in_4x4.rate_log, in_4x4.step_bias,
                in_4x4.states, in_4x4.norm, 1e-6f, 4, 4, dense_variant, true);
            eval_result(rw);
            warm_4x4.push_back(elapsed_ms(tw));
        }
        std::sort(warm_4x4.begin(), warm_4x4.end());
        const double warm_med = warm_4x4[warm_4x4.size() / 2];

        std::printf("  HV=%d Dense=%d: first (W=1,R=3)=%.3f ms, first (W=4,R=4)=%.3f ms (warm median=%.3f ms, delta=%.3f ms)\n",
                    hv, dense_variant ? 1 : 0, ms_1x3, ms_4x4, warm_med, ms_4x4 - warm_med);
        check_timing(ms_1x3 < 2.0, "Cold JIT spike on first (W=1, R=3): " + std::to_string(ms_1x3) + " ms");
        check_timing(ms_4x4 < 2.0, "Cold JIT spike on first (W=4, R=4): " + std::to_string(ms_4x4) + " ms");
    };

    check_geom(gdn::a3b_value_heads, false, 1000);
    check_geom(gdn::value_heads, true, 2000);

    // Also test prewarm() API for (HV=48, Dense=false) across both checkpoint modes.
    const auto before_calls = gdn_multistep::calls;
    gdn_multistep::prewarm(gdn::value_heads, false, mx::float32);
    check(gdn_multistep::calls == before_calls, "prewarm() modified call counter");

    auto in_4x1 = make_bundle(gdn::value_heads, 4, 1, mx::float32, 3000);
    const auto t2 = Clock::now();
    auto r_4x1 = gdn_multistep::decode<false>(
        in_4x1.qkv, in_4x1.z, in_4x1.b, in_4x1.a, in_4x1.conv_states,
        in_4x1.conv_weight, in_4x1.rate_log, in_4x1.step_bias,
        in_4x1.states, in_4x1.norm, 1e-6f, 4, 1, false);
    eval_result(r_4x1);
    const double ms_4x1 = elapsed_ms(t2);

    auto in_4x4_f = make_bundle(gdn::value_heads, 4, 4, mx::float32, 3100);
    const auto t3 = Clock::now();
    auto r_4x4_f = gdn_multistep::decode<false>(
        in_4x4_f.qkv, in_4x4_f.z, in_4x4_f.b, in_4x4_f.a, in_4x4_f.conv_states,
        in_4x4_f.conv_weight, in_4x4_f.rate_log, in_4x4_f.step_bias,
        in_4x4_f.states, in_4x4_f.norm, 1e-6f, 4, 4, true);
    eval_result(r_4x4_f);
    const double ms_4x4_f = elapsed_ms(t3);

    std::printf("  HV=48 Dense=0 (after prewarm): first (W=4,R=1)=%.3f ms, first (W=4,R=4)=%.3f ms\n",
                ms_4x1, ms_4x4_f);
    check_timing(ms_4x1 < 2.0, "Cold JIT spike after prewarm on (W=4, R=1)");
    check_timing(ms_4x4_f < 2.0, "Cold JIT spike after prewarm on (W=4, R=4)");
}

void test_0ulp_parity_matrix() {
    std::printf("[2/4] 100%% 0-ULP bit-exact parity matrix (32 primary + extended cases)...\n");
    int count = 0;
    // Primary 32 combinations: HV=32 (Flash/Qwen4) and HV=48 (Qwen27) x W={1..4} x R={1..4}.
    for (int w = 1; w <= 4; ++w) {
        for (int r = 1; r <= 4; ++r) {
            run_parity_case<false>(gdn::a3b_value_heads, w, r, mx::float32, true, false,
                                   10000 + w * 100 + r * 10);
            ++count;
            run_parity_case<true>(gdn::value_heads, w, r, mx::float32, true, false,
                                  20000 + w * 100 + r * 10);
            ++count;
        }
    }
    // Extended: Flash-Next 80B (HV=48, Dense=false), bfloat16 A_log, no checkpoints, non-contiguous slices.
    run_parity_case<false>(gdn::value_heads, 4, 2, mx::float32, true, false, 30100);
    run_parity_case<false>(gdn::value_heads, 2, 4, mx::bfloat16, true, false, 30200);
    run_parity_case<true>(gdn::value_heads, 3, 3, mx::bfloat16, true, true, 30300);
    run_parity_case<false>(gdn::a3b_value_heads, 4, 3, mx::bfloat16, false, true, 30400);
    run_parity_case<true>(gdn::a3b_value_heads, 2, 2, mx::float32, true, false, 30500);
    count += 5;
    // CopyHistory depths T in {2, 4, 6, 8} across every rejection point accept in [0..T].
    for (int t : {2, 4, 6, 8}) {
        run_parity_case<false>(gdn::a3b_value_heads, 1, t, mx::float32, true, false, 31000 + t);
        run_parity_case<false>(gdn::value_heads, 1, t, mx::bfloat16, true, false, 32000 + t);
        run_parity_case<true>(gdn::value_heads, 1, t, mx::float32, true, false, 33000 + t);
        count += 3;
    }
    std::printf("  Passed %d/%d 0-ULP exact memcmp cases.\n", count, count);
}

// Compile-time unrolled variant used solely in the ablation benchmark to compare against
// the single-pipeline runtime `steps` loop.
inline constexpr auto unrolled_kernel_source = R"metal(
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint wg = threadgroup_position_in_grid.z;
    const uint w_idx = wg / uint(HV);
    const uint hv = wg % uint(HV);
    const uint hk = hv / uint(HV / HK);

    threadgroup T tq[DK];
    threadgroup T tk[DK];
    threadgroup T tv[DV];
    threadgroup T ty[DV];
    threadgroup float tg_g[1];
    threadgroup T tg_beta[1];

    constexpr int lanes_per_row = 4;
    constexpr int rows_per_simdgroup = 32 / lanes_per_row;
    constexpr int values_per_lane = DK / lanes_per_row;
    constexpr int partials_per_lane = values_per_lane / 4;
    const int lane_in_row = int(lane) & (lanes_per_row - 1);
    const int dv_idx = int(sg) * rows_per_simdgroup + int(lane) / lanes_per_row;

    const size_t head_state_base =
        (size_t(w_idx) * size_t(HV) + size_t(hv)) * size_t(DV) * size_t(DK);
    const size_t row_lane_offset =
        size_t(dv_idx) * size_t(DK) + size_t(lane_in_row * values_per_lane);
    auto i_state = state_in + head_state_base + row_lane_offset;
    auto o_state = state_out + head_state_base + row_lane_offset;

    float state[values_per_lane];
    for (int i = 0; i < values_per_lane; ++i) {
        state[i] = static_cast<float>(i_state[i]);
    }

    const bool is_q = sg == 0;
    const bool is_k = sg == 1;
    const uint conv_head = (is_q || is_k) ? hk : hv;
    const uint channel_base = is_q
        ? conv_head * uint(DK)
        : (is_k ? uint(HK) * uint(DK) + conv_head * uint(DK)
                : 2 * uint(HK) * uint(DK) + conv_head * uint(DV));
    const bool write_conv = !(is_q || is_k) || (hv % uint(HV / HK)) == 0;

    T c0[4], c1[4], c2[4];
    if (sg < 3) {
        const size_t lane_conv_in = size_t(w_idx) * 3u * size_t(C);
        for (uint i = 0; i < 4; ++i) {
            const uint channel = channel_base + lane * 4 + i;
            c0[i] = conv_state[lane_conv_in + channel];
            c1[i] = conv_state[lane_conv_in + size_t(C) + channel];
            c2[i] = conv_state[lane_conv_in + 2u * size_t(C) + channel];
        }
    }

    #pragma unroll
    for (int step = 0; step < Steps; ++step) {
        if (sg < 3) {
            const size_t step_qkv_base =
                (size_t(w_idx) * size_t(Steps) + size_t(step)) * size_t(C);
            T activated[4];
            T l2acc = T(0);
            float sumsq = 0.0f;
            for (uint i = 0; i < 4; ++i) {
                const uint channel = channel_base + lane * 4 + i;
                const T x_cur = qkv[step_qkv_base + channel];
                const T taps[4] = {c0[i], c1[i], c2[i], x_cur};
                float acc = 0.0f;
                for (uint tap = 0; tap < 4; ++tap) {
                    acc += float(taps[tap]) * float(conv_w[channel * 4 + tap]);
                }
                const T conv = T(acc);
                const auto sy = 1 / (1 + metal::precise::exp(metal::abs(conv)));
                const T act = conv * T((conv < T(0)) ? sy : 1 - sy);
                activated[i] = act;
                if constexpr (DenseVariant) {
                    const float val = float(act);
                    sumsq += val * val;
                } else {
                    const T sqv = T(float(act) * float(act));
                    l2acc = T(float(l2acc) + float(sqv));
                }
                c0[i] = c1[i];
                c1[i] = c2[i];
                c2[i] = x_cur;
                if (write_conv) {
                    if constexpr (Steps > 1) {
                        if (step + 1 < Steps) {
                            const size_t cp_base =
                                (size_t(w_idx) * size_t(Steps - 1) + size_t(step)) * 3u * size_t(C);
                            conv_checkpoints_out[cp_base + channel] = c0[i];
                            conv_checkpoints_out[cp_base + size_t(C) + channel] = c1[i];
                            conv_checkpoints_out[cp_base + 2u * size_t(C) + channel] = c2[i];
                        } else {
                            const size_t lane_conv_out = size_t(w_idx) * 3u * size_t(C);
                            conv_out[lane_conv_out + channel] = c0[i];
                            conv_out[lane_conv_out + size_t(C) + channel] = c1[i];
                            conv_out[lane_conv_out + 2u * size_t(C) + channel] = c2[i];
                        }
                    } else {
                        const size_t lane_conv_out = size_t(w_idx) * 3u * size_t(C);
                        conv_out[lane_conv_out + channel] = c0[i];
                        conv_out[lane_conv_out + size_t(C) + channel] = c1[i];
                        conv_out[lane_conv_out + 2u * size_t(C) + channel] = c2[i];
                    }
                }
            }
            if (is_q || is_k) {
                if constexpr (DenseVariant) {
                    sumsq = simd_sum(sumsq);
                    const float inv = metal::precise::rsqrt(sumsq / float(DK) + float(eps) / float(DK));
                    const T scale = is_q ? q_scale : k_scale;
                    for (uint i = 0; i < 4; ++i) {
                        const T rms = T(float(activated[i]) * inv);
                        const T value = T(float(scale) * float(rms));
                        if (is_q) tq[lane * 4 + i] = value; else tk[lane * 4 + i] = value;
                    }
                } else {
                    float tv_sum = omlx_l2_row_sum(l2acc);
                    const T eps_l2 = T(float(T(tv_sum)) + float(T(1e-6f)));
                    const T inv = T(metal::precise::rsqrt(float(eps_l2)));
                    for (uint i = 0; i < 4; ++i) {
                        const T l2 = T(float(activated[i]) * float(inv));
                        if (is_q) tq[lane * 4 + i] = T(float(l2) * float(q_scale)); else tk[lane * 4 + i] = l2;
                    }
                }
            } else {
                for (uint i = 0; i < 4; ++i) tv[lane * 4 + i] = activated[i];
            }
        } else if (sg == 3 && lane == 0) {
            const size_t step_head =
                (size_t(w_idx) * size_t(Steps) + size_t(step)) * size_t(HV) + size_t(hv);
            const T bv = b_in[step_head];
            const auto by = 1 / (1 + metal::precise::exp(metal::abs(bv)));
            tg_beta[0] = T((bv < T(0)) ? by : 1 - by);
            const T apd = T(float(a_in[step_head]) + float(dt_bias[hv]));
            const T sp = omlx_softplus(apd);
            float ea = metal::precise::exp(float(A_log[hv]));
            tg_g[0] = metal::precise::exp(-(ea * float(sp)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            float gt = static_cast<float>(tg_g[0]);
            const threadgroup T* q_ = tq + lane_in_row * values_per_lane;
            const threadgroup T* k_ = tk + lane_in_row * values_per_lane;
            float part[partials_per_lane];
            for (int pb = 0; pb < partials_per_lane; ++pb) {
                float acc = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    int e = pb * 4 + i;
                    state[e] = state[e] * gt;
                    acc += state[e] * static_cast<float>(k_[e]);
                }
                part[pb] = acc;
            }
            float kv_mem =
                ((part[0] + part[1]) + (part[2] + part[3])) +
                ((part[4] + part[5]) + (part[6] + part[7]));
            kv_mem += simd_shuffle_xor(kv_mem, 1);
            kv_mem += simd_shuffle_xor(kv_mem, 2);
            auto delta =
                (static_cast<float>(tv[dv_idx]) - kv_mem) *
                static_cast<float>(tg_beta[0]);
            for (int pb = 0; pb < partials_per_lane; ++pb) {
                float acc = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    int e = pb * 4 + i;
                    state[e] = state[e] + static_cast<float>(k_[e]) * delta;
                    acc += state[e] * static_cast<float>(q_[e]);
                }
                part[pb] = acc;
            }
            float row_out =
                ((part[0] + part[1]) + (part[2] + part[3])) +
                ((part[4] + part[5]) + (part[6] + part[7]));
            row_out += simd_shuffle_xor(row_out, 1);
            row_out += simd_shuffle_xor(row_out, 2);
            if (lane_in_row == 0) ty[dv_idx] = static_cast<T>(row_out);
            if constexpr (Steps > 1) {
                if (step + 1 < Steps) {
                    const size_t cp_head_base =
                        ((size_t(w_idx) * size_t(Steps - 1) + size_t(step)) * size_t(HV) +
                         size_t(hv)) * size_t(DV) * size_t(DK);
                    auto cp_state = checkpoints_out + cp_head_base + row_lane_offset;
                    for (int i = 0; i < values_per_lane; ++i) cp_state[i] = static_cast<float>(state[i]);
                } else {
                    for (int i = 0; i < values_per_lane; ++i) o_state[i] = static_cast<float>(state[i]);
                }
            } else {
                for (int i = 0; i < values_per_lane; ++i) o_state[i] = static_cast<float>(state[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0) {
            const size_t base =
                ((size_t(w_idx) * size_t(Steps) + size_t(step)) * size_t(HV) + size_t(hv)) *
                    size_t(DV) +
                size_t(lane * 4);
            float xs[4];
            float sumsq = 0.0f;
            for (uint i = 0; i < 4; ++i) {
                xs[i] = float(ty[lane * 4 + i]);
                sumsq += xs[i] * xs[i];
            }
            sumsq = simd_sum(sumsq);
            float inv = metal::precise::rsqrt(sumsq / float(DV) + float(eps));
            for (uint i = 0; i < 4; ++i) {
                const T normed = norm_w[lane * 4 + i] * T(xs[i] * inv);
                float zv = float(z[base + i]);
                float sy = 1.0f / (1.0f + metal::precise::exp(metal::abs(zv)));
                float sig = zv < 0.0f ? sy : 1.0f - sy;
                if constexpr (DenseVariant) {
                    out[base + i] = T(float(normed) * (zv * sig));
                } else {
                    out[base + i] = T(float(normed) * sig);
                }
            }
        }
        if constexpr (Steps > 1) {
            if (step + 1 < Steps) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
)metal";

template <bool DenseVariant>
std::vector<Array> dispatch_unrolled(const TestBundle& d, int lanes, int steps) {
    static const auto kernel = mx::fast::metal_kernel(
        DenseVariant ? "vf_gdn_unrolled_bench_dense" : "vf_gdn_unrolled_bench",
        {"qkv", "z", "b_in", "a_in", "conv_state", "conv_w", "q_scale", "k_scale",
         "A_log", "dt_bias", "state_in", "norm_w", "eps"},
        {"conv_out", "state_out", "out", "conv_checkpoints_out", "checkpoints_out"},
        unrolled_kernel_source, gdn::metal::decode_header);
    const int hv = d.states.shape(1);
    const int c = gdn::channels_for(hv);
    const auto dtype = d.qkv.dtype();
    const float scale = 1.0f / std::sqrt(gdn::dim);
    const Array q_scale = Array(DenseVariant ? scale * scale : scale, dtype);
    const Array k_scale = Array(DenseVariant ? scale : 1.0f, dtype);
    auto tmpl = gdn::geometry(dtype, DenseVariant, hv);
    tmpl.emplace_back("Steps", steps);
    return kernel(
        {d.qkv, d.z, d.b, d.a, d.conv_states, d.conv_weight, q_scale, k_scale,
         d.rate_log, d.step_bias, d.states, d.norm, Array(1e-6f)},
        {{lanes, gdn::tail, c}, {lanes, hv, gdn::dim, gdn::dim}, {lanes * steps, hv * gdn::dim},
         {lanes, steps - 1, gdn::tail, c}, {lanes, steps - 1, hv, gdn::dim, gdn::dim}},
        {dtype, mx::float32, dtype, dtype, mx::float32},
        {32, gdn::dim / 8, lanes * hv}, {32, gdn::dim / 8, 1}, tmpl, std::nullopt, false, {});
}

template <class Fn>
double median_32_ms(Fn&& fn) {
    for (int i = 0; i < 6; ++i) {
        fn();
    }
    std::vector<double> samples;
    samples.reserve(32);
    for (int i = 0; i < 32; ++i) {
        const auto t0 = Clock::now();
        fn();
        samples.push_back(elapsed_ms(t0));
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

template <bool DenseVariant>
void bench_pipeline(int layers, int hv, int lanes, int steps, const char* label) {
    const int c = gdn::channels_for(hv);
    std::vector<TestBundle> layer_data;
    layer_data.reserve(layers);
    for (int l = 0; l < layers; ++l) {
        layer_data.push_back(make_bundle(hv, lanes, steps, mx::float32,
                                         static_cast<uint32_t>(50000 + l * 31)));
    }

    // Pre-split views for the serial baseline so tensor slicing overhead is fair.
    struct SerialViews {
        std::vector<Array> conv;   // [lanes] of [3, C]
        std::vector<Array> state;  // [lanes] of [1, HV, 128, 128]
        std::vector<Array> qkv;    // [lanes * steps] of [1, C]
        std::vector<Array> z;      // [lanes * steps] of [1, 1, HV, 128]
        std::vector<Array> b;      // [lanes * steps] of [1, HV]
        std::vector<Array> a;      // [lanes * steps] of [1, HV]
    };
    std::vector<SerialViews> views(layers);
    for (int l = 0; l < layers; ++l) {
        const auto& d = layer_data[l];
        for (int w = 0; w < lanes; ++w) {
            views[l].conv.push_back(mx::contiguous(mx::reshape(
                mx::slice(d.conv_states, {w, 0, 0}, {w + 1, gdn::tail, c}), {gdn::tail, c})));
            views[l].state.push_back(mx::contiguous(
                mx::slice(d.states, {w, 0, 0, 0}, {w + 1, hv, gdn::dim, gdn::dim})));
            for (int s = 0; s < steps; ++s) {
                const int row = w * steps + s;
                views[l].qkv.push_back(mx::contiguous(mx::slice(d.qkv, {row, 0}, {row + 1, c})));
                views[l].z.push_back(mx::contiguous(mx::reshape(
                    mx::slice(d.z, {row, 0}, {row + 1, hv * gdn::dim}), {1, 1, hv, gdn::dim})));
                views[l].b.push_back(mx::contiguous(mx::slice(d.b, {row, 0}, {row + 1, hv})));
                views[l].a.push_back(mx::contiguous(mx::slice(d.a, {row, 0}, {row + 1, hv})));
            }
        }
        mx::eval(views[l].conv);
        mx::eval(views[l].state);
        mx::eval(views[l].qkv);
        mx::eval(views[l].z);
        mx::eval(views[l].b);
        mx::eval(views[l].a);
    }

    const double serial_ms = median_32_ms([&] {
        std::vector<Array> roots;
        roots.reserve(layers * (lanes * 2 + 1));
        for (int l = 0; l < layers; ++l) {
            const auto& d = layer_data[l];
            const auto& v = views[l];
            std::vector<Array> layer_outs;
            layer_outs.reserve(lanes * steps);
            for (int w = 0; w < lanes; ++w) {
                Array cur_c = v.conv[w];
                Array cur_s = v.state[w];
                for (int s = 0; s < steps; ++s) {
                    const int row = w * steps + s;
                    auto dec = gdn::decode<DenseVariant>(
                        v.qkv[row], v.z[row], v.b[row], v.a[row],
                        cur_c, d.conv_weight, d.rate_log, d.step_bias,
                        cur_s, d.norm, 1e-6f);
                    cur_c = std::move(dec[0]);
                    cur_s = std::move(dec[1]);
                    layer_outs.push_back(std::move(dec[2]));
                    if (s + 1 < steps) {
                        roots.push_back(cur_c);
                        roots.push_back(cur_s);
                    }
                }
                roots.push_back(std::move(cur_c));
                roots.push_back(std::move(cur_s));
            }
            roots.push_back(mx::concatenate(std::move(layer_outs), 0));
        }
        mx::eval(std::move(roots));
    });
    mx::clear_cache();

    const double multistep_ms = median_32_ms([&] {
        std::vector<Array> roots;
        roots.reserve(layers * 5);
        for (int l = 0; l < layers; ++l) {
            const auto& d = layer_data[l];
            auto res = gdn_multistep::decode<DenseVariant>(
                d.qkv, d.z, d.b, d.a, d.conv_states, d.conv_weight,
                d.rate_log, d.step_bias, d.states, d.norm,
                1e-6f, lanes, steps, steps > 1);
            roots.push_back(std::move(res.conv_out));
            roots.push_back(std::move(res.state_out));
            roots.push_back(std::move(res.out));
            if (res.replay) {
                roots.push_back(std::move(res.replay->k));
                roots.push_back(std::move(res.replay->gd));
            }
        }
        mx::eval(std::move(roots));
    });
    mx::clear_cache();

    const double unrolled_ms = steps > 1 ? median_32_ms([&] {
        std::vector<Array> roots;
        roots.reserve(layers * 5);
        for (int l = 0; l < layers; ++l) {
            auto outs = dispatch_unrolled<DenseVariant>(layer_data[l], lanes, steps);
            for (auto& a : outs) roots.push_back(std::move(a));
        }
        mx::eval(std::move(roots));
    }) : 0.0;
    mx::clear_cache();

    if (steps > 1) {
        std::printf("  %-26s (W=%d, R=%d): serial=%.3f ms/tick, multistep=%.3f ms/tick (%.2fx), unrolled=%.3f ms/tick\n",
                    label, lanes, steps, serial_ms, multistep_ms, serial_ms / multistep_ms, unrolled_ms);
    } else {
        std::printf("  %-26s (W=%d, R=%d): serial=%.3f ms/tick, multistep=%.3f ms/tick (%.2fx)\n",
                    label, lanes, steps, serial_ms, multistep_ms, serial_ms / multistep_ms);
    }
}

void bench_replay_footprint() {
    constexpr int layers = 36;
    constexpr int hv = gdn::a3b_value_heads;
    constexpr int steps = 8;
    const auto d = make_bundle(hv, 1, steps, mx::float32, 61000);
    auto res = gdn_multistep::decode<false>(
        d.qkv, d.z, d.b, d.a, d.conv_states, d.conv_weight,
        d.rate_log, d.step_bias, d.states, d.norm, 1e-6f, 1, steps, true);
    eval_result(res);
    const size_t replay_bytes = (res.replay->k.nbytes() + res.replay->gd.nbytes()) * layers;
    const size_t old_cp_bytes =
        size_t(steps - 1) * hv * gdn::dim * gdn::dim * sizeof(float) * layers;
    const double ratio = double(old_cp_bytes) / double(replay_bytes);
    check(ratio >= 64.0, "replay write footprint reduction below 64x");
    const double replay4_ms = median_32_ms([&] {
        std::vector<Array> outs;
        outs.reserve(layers);
        for (int l = 0; l < layers; ++l) {
            outs.push_back(res.replay_state(0, 4));
        }
        mx::eval(std::move(outs));
    });
    std::printf("  36L HV=32 T=8 checkpoint write: old=%.2f MiB vs replay=%.2f MiB (%.1fx smaller), rs_replay(accept=4)=%.3f ms\n",
                double(old_cp_bytes) / (1024.0 * 1024.0),
                double(replay_bytes) / (1024.0 * 1024.0),
                ratio, replay4_ms);
    mx::clear_cache();
}

void run_benchmarks() {
    mx::set_cache_limit(size_t{256} << 20);
    std::printf("[3/4] 36-layer (Flash/Qwen4 HV=32) & 48-layer (Qwen27 HV=48) GPU benchmarks (32-tick median)...\n");
    for (const auto& [w, r] : {std::pair{1, 2}, std::pair{1, 4}, std::pair{1, 8}, std::pair{4, 1}, std::pair{4, 2}, std::pair{4, 4}}) {
        bench_pipeline<false>(36, gdn::a3b_value_heads, w, r, "36L HV=32 Dense=0");
        mx::clear_cache();
    }
    for (const auto& [w, r] : {std::pair{1, 2}, std::pair{1, 4}, std::pair{4, 1}, std::pair{4, 2}, std::pair{4, 4}}) {
        bench_pipeline<true>(48, gdn::value_heads, w, r, "48L HV=48 Dense=1");
        mx::clear_cache();
    }
    bench_replay_footprint();
}

struct LaneViews {
    std::vector<Array> conv;   // lanes x [3, C]
    std::vector<Array> state;  // lanes x [1, HV, 128, 128]
};

LaneViews split_lanes(const TestBundle& d, int lanes, int hv) {
    const int c = gdn::channels_for(hv);
    LaneViews v;
    for (int w = 0; w < lanes; ++w) {
        v.conv.push_back(mx::contiguous(mx::reshape(
            mx::slice(d.conv_states, {w, 0, 0}, {w + 1, gdn::tail, c}), {gdn::tail, c})));
        v.state.push_back(mx::contiguous(
            mx::slice(d.states, {w, 0, 0, 0}, {w + 1, hv, gdn::dim, gdn::dim})));
    }
    mx::eval(v.conv);
    mx::eval(v.state);
    return v;
}

// Per-session buffers: the split launch must equal the packed multi-lane launch bit for bit.
template <bool DenseVariant>
void run_split_case(int hv, int lanes, int steps, mx::Dtype rate_dtype, bool save, uint32_t seed) {
    const auto d = make_bundle(hv, lanes, steps, rate_dtype, seed);
    const auto v = split_lanes(d, lanes, hv);
    const auto packed = gdn_multistep::decode<DenseVariant>(
        d.qkv, d.z, d.b, d.a, d.conv_states, d.conv_weight, d.rate_log, d.step_bias, d.states,
        d.norm, 1e-6f, lanes, steps, save);
    const auto split = gdn_multistep::decode_split<DenseVariant>(
        d.qkv, d.z, d.b, d.a, v.conv, d.conv_weight, d.rate_log, d.step_bias, v.state, d.norm,
        1e-6f, steps, save);
    const std::string tag = " split HV=" + std::to_string(hv) + " Dense=" +
        std::to_string(DenseVariant) + " W=" + std::to_string(lanes) + " R=" + std::to_string(steps);
    check(bytes_equal(split.out, packed.out), "out mismatch" + tag);
    for (int w = 0; w < lanes; ++w) {
        check(bytes_equal(split.conv_out[w], packed.lane_conv_out(w)), "conv mismatch" + tag);
        check(bytes_equal(split.state_out[w],
                          mx::reshape(packed.lane_state_out(w), gdn::recurrent_shape(hv))),
              "state mismatch" + tag);
        if (save && steps > 1) {
            const uint64_t before_boundary = gdn_multistep::replay_calls;
            check(bytes_equal(split.replay_state(w, 0), v.state[w]), "split accept=0 mismatch" + tag);
            check(bytes_equal(split.replay_state(w, steps), split.state_out[w]),
                  "split accept=T mismatch" + tag);
            check(gdn_multistep::replay_calls == before_boundary,
                  "split accept=0 or accept=T invoked rs_replay" + tag);
        }
        for (int s = 0; save && s + 1 < steps; ++s) {
            check(bytes_equal(split.lane_conv_checkpoint(w, s), packed.lane_conv_checkpoint(w, s)),
                  "conv checkpoint mismatch" + tag);
            check(bytes_equal(split.lane_state_checkpoint(w, s), packed.lane_state_checkpoint(w, s)),
                  "state checkpoint mismatch" + tag);
        }
    }
}

void test_split_lanes() {
    std::printf("[5/6] Split-lane (per-session buffers) 0-ULP parity vs packed launch...\n");
    int count = 0;
    for (int w = 1; w <= 4; ++w) {
        for (int r : {1, 2, 3, 4, 6, 8}) {
            run_split_case<false>(gdn::a3b_value_heads, w, r, mx::float32, true, 40000 + w * 100 + r);
            run_split_case<true>(gdn::value_heads, w, r, mx::bfloat16, true, 41000 + w * 100 + r);
            run_split_case<false>(gdn::value_heads, w, r, mx::bfloat16, false, 42000 + w * 100 + r);
            count += 3;
        }
    }
    std::printf("  Passed %d/%d split-lane 0-ULP cases.\n", count, count);
}

// Decode with per-session state arrays, as sessions hold them: serial launches, packed
// launch after concatenating the states, and the split launch.
template <bool DenseVariant>
void bench_sessions(int layers, int hv, int lanes, int steps, const char* label) {
    std::vector<TestBundle> data;
    std::vector<LaneViews> views;
    for (int l = 0; l < layers; ++l) {
        data.push_back(make_bundle(hv, lanes, steps, mx::float32, 50000 + l * 31));
        views.push_back(split_lanes(data.back(), lanes, hv));
    }
    const int c = gdn::channels_for(hv);
    const double serial = median_32_ms([&] {
        std::vector<Array> roots;
        for (int l = 0; l < layers; ++l) {
            const auto& d = data[l];
            for (int w = 0; w < lanes; ++w) {
                Array conv = views[l].conv[w], state = views[l].state[w];
                for (int s = 0; s < steps; ++s) {
                    const int row = w * steps + s;
                    auto dec = gdn::decode<DenseVariant>(
                        mx::slice(d.qkv, {row, 0}, {row + 1, c}),
                        mx::reshape(mx::slice(d.z, {row, 0}, {row + 1, hv * gdn::dim}), {1, 1, hv, gdn::dim}),
                        mx::slice(d.b, {row, 0}, {row + 1, hv}), mx::slice(d.a, {row, 0}, {row + 1, hv}),
                        conv, d.conv_weight, d.rate_log, d.step_bias, state, d.norm, 1e-6f);
                    conv = dec[0];
                    state = dec[1];
                    roots.push_back(dec[2]);
                    if (s + 1 < steps) {
                        roots.push_back(conv);
                        roots.push_back(state);
                    }
                }
                roots.push_back(conv);
                roots.push_back(state);
            }
        }
        mx::eval(std::move(roots));
    });
    mx::clear_cache();
    const double packed = median_32_ms([&] {
        std::vector<Array> roots;
        for (int l = 0; l < layers; ++l) {
            const auto& d = data[l];
            auto r = gdn_multistep::decode<DenseVariant>(
                d.qkv, d.z, d.b, d.a, mx::concatenate(views[l].conv, 0), d.conv_weight, d.rate_log,
                d.step_bias, mx::concatenate(views[l].state, 0), d.norm, 1e-6f, lanes, steps, steps > 1);
            roots.push_back(r.out);
            roots.push_back(r.state_out);
            roots.push_back(r.conv_out);
            if (r.replay) {
                roots.push_back(r.replay->k);
                roots.push_back(r.replay->gd);
            }
        }
        mx::eval(std::move(roots));
    });
    mx::clear_cache();
    const double split = median_32_ms([&] {
        std::vector<Array> roots;
        for (int l = 0; l < layers; ++l) {
            const auto& d = data[l];
            auto r = gdn_multistep::decode_split<DenseVariant>(
                d.qkv, d.z, d.b, d.a, views[l].conv, d.conv_weight, d.rate_log, d.step_bias,
                views[l].state, d.norm, 1e-6f, steps, steps > 1);
            roots.push_back(r.out);
            roots.insert(roots.end(), r.state_out.begin(), r.state_out.end());
            roots.insert(roots.end(), r.conv_out.begin(), r.conv_out.end());
            if (r.replay) {
                roots.push_back(r.replay->k);
                roots.push_back(r.replay->gd);
            }
        }
        mx::eval(std::move(roots));
    });
    std::printf("  %-18s (W=%d, R=%d): serial=%.3f ms  packed+concat=%.3f ms (%.2fx)  split=%.3f ms (%.2fx)\n",
                label, lanes, steps, serial, packed, serial / packed, split, serial / split);
}

void run_session_benchmarks() {
    std::printf("[6/6] Per-session state buffers (36L HV=32 / 48L HV=48 dense, 32-tick median)...\n");
    for (const auto& [w, r] : {std::pair{1, 2}, std::pair{2, 1}, std::pair{4, 1}, std::pair{2, 2}, std::pair{4, 2}}) {
        bench_sessions<false>(36, gdn::a3b_value_heads, w, r, "36L HV=32");
        mx::clear_cache();
    }
    for (const auto& [w, r] : {std::pair{1, 2}, std::pair{2, 1}, std::pair{4, 1}, std::pair{4, 2}}) {
        bench_sessions<true>(48, gdn::value_heads, w, r, "48L HV=48 dense");
        mx::clear_cache();
    }
}

void test_prewarm_defaults() {
    std::printf("[4/4] Default prewarm helper smoke check...\n");
    gdn_multistep::prewarm_defaults();
    std::printf("  prewarm_defaults() passed.\n");
}

} // namespace

int main(int argc, char** argv) {
    timing_gate = argc == 2 && std::string_view(argv[1]) == "--timing-gate";
    if (mx::default_device() != mx::Device::gpu) {
        std::fprintf(stderr, "Metal GPU required\n");
        return 2;
    }
    try {
        test_cold_zero_jit();
        test_0ulp_parity_matrix();
        run_benchmarks();
        test_prewarm_defaults();
        test_split_lanes();
        run_session_benchmarks();
        std::printf("ALL GDN MULTISTEP CHECKS PASSED (100%% 0-ULP)\n");
        return 0;
    } catch (const std::exception& failure) {
        std::fprintf(stderr, "FAILED: %s\n", failure.what());
        return 1;
    }
}
