// Fused paged Flash-MLA prefill parity, memory watermark, and A/B benchmark suite.
//
// Standalone build and run command (macOS Apple silicon, MLX_ROOT set):
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" \
//     tests/native_bailing_mla_prefill.cpp \
//     -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o /tmp/native_bailing_mla_prefill
//   /tmp/native_bailing_mla_prefill

#include "bailing_mla.hpp"
#include "bailing_mla_prefill.hpp"

#include <mlx/mlx.h>

#include <sys/sysctl.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace vf::bailing;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

double system_swap_used_mib() {
    struct xsw_usage swap_info {};
    size_t len = sizeof(swap_info);
    if (sysctlbyname("vm.swapusage", &swap_info, &len, nullptr, 0) != 0) {
        return 0.0;
    }
    return static_cast<double>(swap_info.xsu_used) / (1024.0 * 1024.0);
}

double system_ram_gib() {
    uint64_t memsize = 0;
    size_t len = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &len, nullptr, 0) != 0) {
        return 16.0;
    }
    return static_cast<double>(memsize) / (1024.0 * 1024.0 * 1024.0);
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

struct ParityStats {
    float max_abs = 0.0f;
    float rel_rms = 0.0f;
    bool all_finite = false;
};

ParityStats compare_outputs(const Array& actual, const Array& expected) {
    Array af = mx::astype(actual, mx::float32);
    Array ef = mx::astype(expected, mx::float32);
    Array diff = af - ef;
    Array fin = mx::all(mx::isfinite(af));
    Array max_abs = mx::max(mx::abs(diff));
    Array err_sq = mx::sum(diff * diff);
    Array ref_sq = mx::sum(ef * ef);
    mx::eval({fin, max_abs, err_sq, ref_sq});
    const float es = err_sq.item<float>();
    const float rs = ref_sq.item<float>();
    const float rel = rs > 1e-12f ? std::sqrt(es / rs) : std::sqrt(es);
    return {max_abs.item<float>(), rel, fin.item<bool>()};
}

std::pair<Array, Array> split_kv_b_f32(const Array& kv_b_bf16, int num_heads, int nope_dim,
                                       int v_dim, int r_kv) {
    Array kv_f = mx::astype(kv_b_bf16, mx::float32);
    Array r = mx::reshape(kv_f, {num_heads, nope_dim + v_dim, r_kv});
    Array w_uk = mx::contiguous(mx::slice(r, {0, 0, 0}, {num_heads, nope_dim, r_kv}));
    Array w_uv = mx::contiguous(mx::slice(r, {0, nope_dim, 0}, {num_heads, nope_dim + v_dim, r_kv}));
    mx::eval({w_uk, w_uv});
    return {w_uk, w_uv};
}

void test_supported_predicate() {
    const bool on_gpu = mx::default_device() == mx::Device::gpu;
    check(mla_prefill_flash_supported(128, 64, 128) == on_gpu,
          "mla_prefill_flash_supported(128, 64, 128) mismatch");
    check(!mla_prefill_flash_supported(64, 64, 128), "unexpected support for nope=64");
    check(!mla_prefill_flash_supported(128, 32, 128), "unexpected support for rope=32");
    check(!mla_prefill_flash_supported(128, 64, 64), "unexpected support for v=64");
    std::cout << "[PASS] test_supported_predicate\n";
}

struct ParityCase {
    const char* name;
    int num_heads;
    int seq_q;
    int total_k;
    int page_rows;
    int start_pos;
    LatentKvMode kv_mode;
};

void test_parity_matrix() {
    constexpr int nope_dim = 128;
    constexpr int rope_dim = 64;
    constexpr int v_dim = 128;
    constexpr int r_kv = 512;
    const float scale = 1.0f / std::sqrt(static_cast<float>(nope_dim + rope_dim));

    const std::vector<ParityCase> cases = {
        {"air_bf16_q16_s0_short", 32, 16, 137, 4096, 0, LatentKvMode::bf16},
        {"air_bf16_q37_s0_multipage", 32, 37, 700, 256, 0, LatentKvMode::bf16},
        {"air_bf16_q64_s500_multipage", 32, 64, 700, 256, 500, LatentKvMode::bf16},
        {"air_q8_q37_s300_multipage", 32, 37, 600, 256, 300, LatentKvMode::q8_0},
        {"air_bf16_q256_s4744_tailpage", 32, 256, 5000, 4096, 4744, LatentKvMode::bf16},
        {"air_q8_q256_s4744_tailpage", 32, 256, 5000, 4096, 4744, LatentKvMode::q8_0},
        {"air_bf16_q1024_s0_exact", 32, 1024, 1024, 4096, 0, LatentKvMode::bf16},
        {"air_bf16_q1024_s3976_tailpage", 32, 1024, 5000, 4096, 3976, LatentKvMode::bf16},
        {"flash_bf16_q37_s0_subpage", 64, 37, 4500, 4096, 0, LatentKvMode::bf16},
        {"flash_q8_q64_s4436_subpage", 64, 64, 4500, 4096, 4436, LatentKvMode::q8_0},
        {"flash_bf16_q256_s2100_subpage", 64, 256, 2500, 4096, 2100, LatentKvMode::bf16},
        {"air_bf16_q7_s120_odd", 32, 7, 137, 64, 120, LatentKvMode::bf16},
        {"air_bf16_q4096_s0_exact", 32, 4096, 4096, 4096, 0, LatentKvMode::bf16},
        {"air_bf16_q4096_s4096_tail", 32, 4096, 8192, 4096, 4096, LatentKvMode::bf16},
    };

    std::mt19937 rng(32026);
    // Reuse synthetic kv_b_bf16 per head count to keep test runtime fast.
    Array kv_b_32 = rand_bf16({32 * (nope_dim + v_dim), r_kv}, rng, 0.12f);
    Array kv_b_64 = rand_bf16({64 * (nope_dim + v_dim), r_kv}, rng, 0.12f);
    auto [w_uk_32, w_uv_32] = split_kv_b_f32(kv_b_32, 32, nope_dim, v_dim, r_kv);
    auto [w_uk_64, w_uv_64] = split_kv_b_f32(kv_b_64, 64, nope_dim, v_dim, r_kv);
    mx::eval({kv_b_32, kv_b_64});

    for (const auto& tc : cases) {
        const Array& kv_b = (tc.num_heads == 32) ? kv_b_32 : kv_b_64;
        const Array& w_uk = (tc.num_heads == 32) ? w_uk_32 : w_uk_64;
        const Array& w_uv = (tc.num_heads == 32) ? w_uv_32 : w_uv_64;

        Array q_nope = rand_bf16({tc.seq_q, tc.num_heads, nope_dim}, rng, 0.25f);
        Array q_pe = rand_bf16({tc.seq_q, tc.num_heads, rope_dim}, rng, 0.25f);
        Array g_gate = mx::sigmoid(rand_f32({tc.seq_q, tc.num_heads}, rng, 1.0f));
        Array c_kv = rand_bf16({tc.total_k, r_kv}, rng, 0.25f);
        Array k_pe = rand_bf16({tc.total_k, rope_dim}, rng, 0.25f);

        PagedLatentKvPool pool(r_kv, rope_dim, tc.page_rows, tc.total_k + 4096, tc.kv_mode);
        pool.append(c_kv, k_pe);
        std::vector<Array> roots = {q_nope, q_pe, g_gate};
        pool.retain_append_roots(0, roots);
        mx::eval(roots);

        Array actual = mla_prefill_flash_paged(
            q_nope, q_pe, pool, g_gate, kv_b, tc.start_pos, scale, nope_dim, v_dim);
        mx::eval(actual);
        Array expected = actual;
        if (tc.seq_q <= 1024) {
            expected = mla_attention_absorbed(
                q_nope, q_pe, pool, g_gate, w_uk, w_uv, tc.start_pos, scale, true);
            mx::eval(expected);
        } else {
            // Chunk the FP32 absorbed reference along seq_q to stay under 512 MiB on 16 GiB hosts.
            std::vector<Array> ref_chunks;
            constexpr int kRefChunk = 512;
            for (int qb = 0; qb < tc.seq_q; qb += kRefChunk) {
                const int qlen = std::min(kRefChunk, tc.seq_q - qb);
                Array qn_c = mx::slice(q_nope, {qb, 0, 0}, {qb + qlen, tc.num_heads, nope_dim});
                Array qp_c = mx::slice(q_pe, {qb, 0, 0}, {qb + qlen, tc.num_heads, rope_dim});
                Array g_c = mx::slice(g_gate, {qb, 0}, {qb + qlen, tc.num_heads});
                Array exp_c = mla_attention_absorbed(
                    qn_c, qp_c, pool, g_c, w_uk, w_uv, tc.start_pos + qb, scale, true);
                mx::eval(exp_c);
                ref_chunks.push_back(std::move(exp_c));
            }
            expected = mx::concatenate(ref_chunks, 0);
            mx::eval(expected);
        }

        check(actual.shape() == expected.shape(), std::string(tc.name) + ": shape mismatch");
        check(actual.dtype() == mx::bfloat16, std::string(tc.name) + ": dtype mismatch");

        const auto stats = compare_outputs(actual, expected);
        std::printf(
            "[PARITY] %-30s H=%d q=%4d K=%4d pg=%4d pos=%4d mode=%s max_abs=%.5f rel_rms=%.5f\n",
            tc.name, tc.num_heads, tc.seq_q, tc.total_k, tc.page_rows, tc.start_pos,
            tc.kv_mode == LatentKvMode::bf16 ? "bf16" : "q8_0",
            stats.max_abs, stats.rel_rms);

        check(stats.all_finite, std::string(tc.name) + ": non-finite output");
        check(stats.max_abs < 0.03f, std::string(tc.name) + ": max_abs >= 0.03");
        check(stats.rel_rms < 0.005f, std::string(tc.name) + ": rel_rms >= 0.5%");
    }
    std::cout << "[PASS] test_parity_matrix\n";
}

PagedLatentKvPool build_repeated_pool(int pages, int page_rows, int r_kv, int rope_dim,
                                      LatentKvMode mode, std::mt19937& rng) {
    Array c_one = rand_bf16({page_rows, r_kv}, rng, 0.2f);
    Array k_one = rand_bf16({page_rows, rope_dim}, rng, 0.2f);
    mx::eval({c_one, k_one});

    PagedLatentKvPool pool(r_kv, rope_dim, page_rows, pages * page_rows + page_rows, mode);
    for (int p = 0; p < pages; ++p) {
        pool.append(c_one, k_one);
        std::vector<Array> roots;
        pool.retain_append_roots(p * page_rows, roots);
        mx::eval(roots);
    }
    mx::synchronize();
    return pool;
}

void test_memory_watermark_200k() {
    constexpr int num_heads = 32;
    constexpr int seq_q = 1024;
    constexpr int nope_dim = 128;
    constexpr int rope_dim = 64;
    constexpr int v_dim = 128;
    constexpr int r_kv = 512;
    constexpr int page_rows = 4096;
    constexpr int pages = 50;
    constexpr int total_k = pages * page_rows;
    const int start_pos = total_k - seq_q;
    const float scale = 1.0f / std::sqrt(static_cast<float>(nope_dim + rope_dim));

    std::mt19937 rng(200000);
    PagedLatentKvPool pool = build_repeated_pool(pages, page_rows, r_kv, rope_dim,
                                                 LatentKvMode::bf16, rng);
    Array q_nope = rand_bf16({seq_q, num_heads, nope_dim}, rng, 0.2f);
    Array q_pe = rand_bf16({seq_q, num_heads, rope_dim}, rng, 0.2f);
    Array g_gate = mx::sigmoid(rand_f32({seq_q, num_heads}, rng, 1.0f));
    Array kv_b = rand_bf16({num_heads * (nope_dim + v_dim), r_kv}, rng, 0.12f);
    mx::eval({q_nope, q_pe, g_gate, kv_b});
    mx::synchronize();
    mx::clear_cache();
    mx::reset_peak_memory();

    const size_t active_before = mx::get_active_memory();
    const double swap_before = system_swap_used_mib();

    Array out = mla_prefill_flash_paged(
        q_nope, q_pe, pool, g_gate, kv_b, start_pos, scale, nope_dim, v_dim);
    mx::eval(out);
    mx::synchronize();

    const size_t peak_after = mx::get_peak_memory();
    const double swap_after = system_swap_used_mib();
    const double delta_mib = static_cast<double>(peak_after > active_before ? (peak_after - active_before) : 0) /
                             (1024.0 * 1024.0);
    Array fin = mx::all(mx::isfinite(out));
    mx::eval(fin);

    std::printf(
        "[MEM200K] pages=%d total_k=%d active_before=%.1f MiB peak=%.1f MiB delta=%.1f MiB swap_delta=%.1f MiB\n",
        pages, total_k,
        static_cast<double>(active_before) / (1024.0 * 1024.0),
        static_cast<double>(peak_after) / (1024.0 * 1024.0),
        delta_mib, swap_after - swap_before);

    check(fin.item<bool>(), "200K watermark output contains non-finite values");
    check(delta_mib < 400.0, "200K incremental peak memory exceeded 400 MiB");
    std::cout << "[PASS] test_memory_watermark_200k\n";
}

void check_state_bits(const std::vector<Array>& actual, const std::vector<Array>& expected,
                      const std::string& name) {
    constexpr std::array planes{"output", "max", "mass"};
    check(actual.size() == planes.size() && expected.size() == planes.size(), name + " state size");
    mx::eval(actual);
    mx::eval(expected);
    for (size_t i = 0; i < planes.size(); ++i) {
        const auto& a = actual[i];
        const auto& b = expected[i];
        check(a.shape() == b.shape() && a.dtype() == mx::float32 && b.dtype() == mx::float32 &&
                  a.flags().row_contiguous && b.flags().row_contiguous &&
                  std::memcmp(a.data<float>(), b.data<float>(), a.nbytes()) == 0,
              name + " " + planes[i] + " bits differ");
    }
}

void test_v_tail_nan_regression() {
    constexpr int nope_dim = 128;
    constexpr int rope_dim = 64;
    constexpr int v_dim = 128;
    constexpr int r_kv = 512;
    const float scale = 1.0f / std::sqrt(static_cast<float>(nope_dim + rope_dim));
    std::mt19937 rng(323232);

    // 1. Direct flash_mla_page_step sweep with explicit qNaN immediately after sub_rows
    //    (H=1 so head 0's trailing rows [step..63] sit contiguously in memory).
    {
        constexpr int num_heads = 1;
        constexpr int seq_q = 64;
        const std::vector<int> steps = {1, 15, 16, 17, 31, 32, 33, 48, 63, 64};
        Array q_nope_h = rand_bf16({num_heads, seq_q, nope_dim}, rng, 0.25f);
        Array q_pe_h = rand_bf16({num_heads, seq_q, rope_dim}, rng, 0.25f);
        Array z_o = mx::zeros({num_heads, seq_q, v_dim}, mx::float32);
        Array z_m = mx::zeros({num_heads, seq_q}, mx::float32);
        Array z_l = mx::zeros({num_heads, seq_q}, mx::float32);
        Array nan_bf = mx::astype(mx::full({1, 64, nope_dim + v_dim},
                                           std::numeric_limits<float>::quiet_NaN(), mx::float32),
                                  mx::bfloat16);
        Array nan_kp = mx::astype(mx::full({64, rope_dim},
                                           std::numeric_limits<float>::quiet_NaN(), mx::float32),
                                  mx::bfloat16);
        mx::eval({q_nope_h, q_pe_h, z_o, z_m, z_l, nan_bf, nan_kp});

        for (int step : steps) {
            Array kv_valid = rand_bf16({1, step, nope_dim + v_dim}, rng, 0.25f);
            Array kp_valid = rand_bf16({step, rope_dim}, rng, 0.25f);
            Array kv_buf = (step < 64)
                ? mx::concatenate({kv_valid, mx::slice(nan_bf, {0, step, 0}, {1, 64, nope_dim + v_dim})}, 1)
                : kv_valid;
            Array kp_buf = (step < 64)
                ? mx::concatenate({kp_valid, mx::slice(nan_kp, {step, 0}, {64, rope_dim})}, 0)
                : kp_valid;
            mx::eval({kv_buf, kp_buf});

            auto res = vf::bailing::mla_prefill_detail::flash_mla_page_step(
                q_nope_h, q_pe_h, kv_buf, kp_buf, z_o, z_m, z_l,
                num_heads, seq_q, step, 0, 0, scale, 1);
            if (mx::metal::is_nax_available()) {
                const auto clean = vf::bailing::mla_prefill_detail::flash_mla_page_step(
                    q_nope_h, q_pe_h, kv_valid, kp_valid, z_o, z_m, z_l,
                    num_heads, seq_q, step, 0, 0, scale, 1);
                check_state_bits(res, clean, "poisoned tail K=" + std::to_string(step));
            }
            Array out_o = res[0];
            Array out_l = mx::maximum(mx::expand_dims(res[2], -1), Array(1e-30f, mx::float32));
            Array actual = mx::astype(out_o / out_l, mx::bfloat16);
            mx::eval(actual);

            // Reference FP32 causal attention over the valid [0..step-1] prefix.
            Array qn_f = mx::astype(mx::squeeze(q_nope_h, 0), mx::float32);
            Array qp_f = mx::astype(mx::squeeze(q_pe_h, 0), mx::float32);
            Array kv_f = mx::astype(mx::squeeze(kv_valid, 0), mx::float32);
            Array kn_f = mx::slice(kv_f, {0, 0}, {step, nope_dim});
            Array v_f = mx::slice(kv_f, {0, nope_dim}, {step, nope_dim + v_dim});
            Array kp_f = mx::astype(kp_valid, mx::float32);
            Array scores = (mx::matmul(qn_f, mx::transpose(kn_f)) +
                            mx::matmul(qp_f, mx::transpose(kp_f))) * scale;
            Array qi = mx::expand_dims(mx::arange(seq_q, mx::int32), 1);
            Array ki = mx::expand_dims(mx::arange(step, mx::int32), 0);
            Array masked = mx::where(ki <= qi, scores, Array(-std::numeric_limits<float>::infinity(), mx::float32));
            Array probs = mx::softmax(masked, -1, true);
            Array expected = mx::expand_dims(mx::astype(mx::matmul(probs, v_f), mx::bfloat16), 0);
            mx::eval(expected);

            const auto stats = compare_outputs(actual, expected);
            check(stats.all_finite, "direct V-tail NaN failed finiteness at step=" + std::to_string(step));
            check(stats.max_abs < 0.03f, "direct V-tail NaN max_abs too large at step=" + std::to_string(step));
            check(stats.rel_rms < 0.005f, "direct V-tail NaN rel_rms too large at step=" + std::to_string(step));
        }
    }

    // 2. End-to-end mla_prefill_flash_paged with recycled Metal buffer NaN poisoning
    //    across short single-page lengths and multi-page 32-row tail pages.
    {
        constexpr int num_heads = 32;
        Array kv_b = rand_bf16({num_heads * (nope_dim + v_dim), r_kv}, rng, 0.12f);
        auto [w_uk, w_uv] = split_kv_b_f32(kv_b, num_heads, nope_dim, v_dim, r_kv);
        mx::eval(kv_b);

        const std::vector<std::tuple<int, int, int, int>> shapes = {
            {16, 16, 256, 0},
            {17, 17, 256, 0},
            {24, 24, 256, 0},
            {31, 31, 256, 0},
            {32, 32, 256, 0},
            {33, 33, 256, 0},
            {39, 39, 256, 0},
            {43, 43, 256, 0},
            {64, 64, 256, 0},
            {65, 65, 256, 0},
            {32, 288, 256, 256},
            {40, 288, 256, 248},
        };
        for (const auto& [seq_q, total_k, page_rows, start_pos] : shapes) {
            {
                Array poison = mx::astype(
                    mx::full({32, 64, nope_dim + v_dim}, std::numeric_limits<float>::quiet_NaN(), mx::float32),
                    mx::bfloat16);
                mx::eval(poison);
                mx::synchronize();
            }
            Array q_nope = rand_bf16({seq_q, num_heads, nope_dim}, rng, 0.25f);
            Array q_pe = rand_bf16({seq_q, num_heads, rope_dim}, rng, 0.25f);
            Array g_gate = mx::sigmoid(rand_f32({seq_q, num_heads}, rng, 1.0f));
            Array c_kv = rand_bf16({total_k, r_kv}, rng, 0.25f);
            Array k_pe = rand_bf16({total_k, rope_dim}, rng, 0.25f);

            PagedLatentKvPool pool(r_kv, rope_dim, page_rows, total_k + 256, LatentKvMode::bf16);
            pool.append(c_kv, k_pe);
            std::vector<Array> roots = {q_nope, q_pe, g_gate};
            pool.retain_append_roots(0, roots);
            mx::eval(roots);

            Array actual = mla_prefill_flash_paged(
                q_nope, q_pe, pool, g_gate, kv_b, start_pos, scale, nope_dim, v_dim);
            Array expected = mla_attention_absorbed(
                q_nope, q_pe, pool, g_gate, w_uk, w_uv, start_pos, scale, true);
            mx::eval({actual, expected});

            const auto stats = compare_outputs(actual, expected);
            check(stats.all_finite,
                  "recycled-pool V-tail NaN failed finiteness at seq_q=" + std::to_string(seq_q) +
                  " total_k=" + std::to_string(total_k));
            check(stats.max_abs < 0.03f,
                  "recycled-pool V-tail max_abs failed at seq_q=" + std::to_string(seq_q));
            check(stats.rel_rms < 0.005f,
                  "recycled-pool V-tail rel_rms failed at seq_q=" + std::to_string(seq_q));
        }
    }
    std::cout << "[PASS] test_v_tail_nan_regression\n";
}

void test_nax_prefill_nonfinite_and_page_chain() {
    if (!mx::metal::is_nax_available()) {
        std::cout << "[SKIP] test_nax_prefill_nonfinite_and_page_chain requires NAX\n";
        return;
    }
    constexpr int q_rows = 64;
    constexpr int nope = 128;
    constexpr int rope = 64;
    constexpr int value = 128;
    constexpr int page_rows = 64;
    constexpr int start_pos = 127;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const auto qn = mx::contiguous(mx::full({1, q_rows, nope}, 1.0f, mx::bfloat16));
    const auto qp = mx::contiguous(mx::zeros({1, q_rows, rope}, mx::bfloat16));
    const auto kv = [](int rows, float v) {
        return mx::contiguous(mx::concatenate({
            mx::zeros({1, rows, nope}, mx::bfloat16), mx::full({1, rows, value}, v, mx::bfloat16),
        }, -1));
    };
    const auto state = [](float sum, float mass) {
        return std::vector<Array>{
            mx::contiguous(mx::full({1, q_rows, value}, sum, mx::float32)),
            mx::contiguous(mx::zeros({1, q_rows}, mx::float32)),
            mx::contiguous(mx::full({1, q_rows}, mass, mx::float32)),
        };
    };
    const auto step = [&](const Array& q, const Array& kv_rows, const std::vector<Array>& prior,
                          int offset) {
        const int rows = kv_rows.shape(1);
        const auto kp = mx::contiguous(mx::zeros({rows, rope}, mx::bfloat16));
        return mla_prefill_detail::flash_mla_page_step(
            q, qp, kv_rows, kp, prior[0], prior[1], prior[2], 1, q_rows, rows, offset,
            start_pos, 1.0f, offset == 0 ? 1 : 0);
    };

    // Zero scores make the online max, mass and weighted sum exact at every page.
    const auto first = step(qn, kv(page_rows, 1.0f), state(0, 0), 0);
    const auto second = step(qn, kv(33, 2.0f), first, page_rows);
    const auto third = step(qn, kv(31, -1.0f), second, page_rows + 33);
    check_state_bits(first, state(64, 64), "first page");
    check_state_bits(second, state(130, 97), "K33 page");
    check_state_bits(third, state(99, 128), "K31 page");

    const auto clean = kv(page_rows, 2.0f);
    const auto q_nan = mx::slice_update(qn, mx::full({1, 1, 1}, nan, mx::bfloat16),
                                       {0, 0, 0}, {1, 1, 1});
    auto expected_q = state(192, 128);
    expected_q[0] = mx::slice_update(expected_q[0], mx::full({1, 1, value}, 64.0f, mx::float32),
                                    {0, 0, 0}, {1, 1, value});
    expected_q[2] = mx::slice_update(expected_q[2], mx::full({1, 1}, 64.0f, mx::float32),
                                    {0, 0}, {1, 1});
    check_state_bits(step(q_nan, clean, first, page_rows), expected_q, "Q NaN preserves prior row");

    const auto k_nan = mx::slice_update(clean, mx::full({1, 1, 1}, nan, mx::bfloat16),
                                       {0, 0, 0}, {1, 1, 1});
    check_state_bits(step(qn, k_nan, first, page_rows), state(190, 127), "K NaN drops one score");

    const std::array signed_inf{inf, -inf};
    const Array v_inf = mx::slice_update(clean, mx::astype(
        Array(signed_inf.data(), {1, 1, 2}, mx::float32), mx::bfloat16), {0, 0, nope}, {1, 1, nope + 2});
    auto expected_v = state(192, 128);
    expected_v[0] = mx::slice_update(expected_v[0], mx::broadcast_to(
        Array(signed_inf.data(), {1, 1, 2}, mx::float32), {1, q_rows, 2}), {0, 0, 0}, {1, q_rows, 2});
    check_state_bits(step(qn, v_inf, first, page_rows), expected_v, "signed V infinity");
    std::cout << "[PASS] test_nax_prefill_nonfinite_and_page_chain (max_ulp=0)\n";
}

void check_bf16_bits(const Array& actual, const Array& expected, const std::string& name) {
    Array a = mx::contiguous(actual);
    Array b = mx::contiguous(expected);
    mx::eval({a, b});
    mx::synchronize();
    check(a.shape() == b.shape(), name + ": shape mismatch");
    check(a.dtype() == mx::bfloat16 && b.dtype() == mx::bfloat16, name + ": dtype mismatch");
    check(a.flags().row_contiguous && b.flags().row_contiguous, name + ": contiguity mismatch");
    check(std::memcmp(a.data<uint16_t>(), b.data<uint16_t>(), a.nbytes()) == 0,
          name + ": bf16 bits differ (>0 ULP)");
}

Array reference_post_lanes(const std::vector<MlaFlashPostLane>& lanes,
                           const Array& g_all, int num_heads, int v_dim) {
    std::vector<Array> parts;
    parts.reserve(lanes.size());
    int row_off = 0;
    for (const auto& lane : lanes) {
        if (lane.lane_rows == 0) continue;
        if (lane.valid_rows == 0) {
            parts.push_back(mx::zeros({lane.lane_rows, num_heads * v_dim}, mx::bfloat16));
        } else {
            Array g_lane = mx::slice(
                g_all, {row_off + lane.skip_rows, 0},
                {row_off + lane.skip_rows + lane.valid_rows, num_heads});
            Array tail = mla_flash_post(lane.o_run, lane.l_run, g_lane);
            const int suffix = lane.lane_rows - lane.skip_rows - lane.valid_rows;
            if (lane.skip_rows == 0 && suffix == 0) {
                parts.push_back(std::move(tail));
            } else {
                std::vector<Array> segs;
                if (lane.skip_rows > 0) {
                    segs.push_back(mx::zeros({lane.skip_rows, num_heads * v_dim}, mx::bfloat16));
                }
                segs.push_back(std::move(tail));
                if (suffix > 0) {
                    segs.push_back(mx::zeros({suffix, num_heads * v_dim}, mx::bfloat16));
                }
                parts.push_back(mx::concatenate(segs, 0));
            }
        }
        row_off += lane.lane_rows;
    }
    return parts.size() == 1 ? std::move(parts[0]) : mx::concatenate(parts, 0);
}

void test_mla_flash_post_lanes_and_hoisted_rope() {
    constexpr int v_dim = 128;
    std::mt19937 rng(104104);

    // 1. W = 2, 3, 4 x H in {32, 64} x {skip==0, mixed skip>0, valid==0} strict 0-ULP.
    struct LaneSpec {
        int lane_rows;
        int skip_rows;
        int valid_rows;
    };
    const std::vector<std::pair<const char*, std::vector<LaneSpec>>> configs = {
        {"W2_skip0", {{19, 0, 19}, {37, 0, 37}}},
        {"W3_mixed_skip", {{64, 0, 64}, {96, 64, 32}, {80, 64, 16}}},
        {"W4_skip0", {{17, 0, 17}, {32, 0, 32}, {1, 0, 1}, {65, 0, 65}}},
        {"W4_mixed_and_valid0", {{64, 64, 0}, {80, 64, 16}, {33, 0, 33}, {128, 64, 64}}},
        {"W2_all_valid0", {{16, 16, 0}, {32, 32, 0}}},
    };

    for (int num_heads : {32, 64}) {
        for (const auto& [name, specs] : configs) {
            std::vector<MlaFlashPostLane> lanes;
            lanes.reserve(specs.size());
            int total_rows = 0;
            bool any_valid = false;
            for (const auto& sp : specs) {
                total_rows += sp.lane_rows;
                if (sp.valid_rows > 0) {
                    any_valid = true;
                    Array o = rand_f32({num_heads, sp.valid_rows, v_dim}, rng, 2.0f);
                    Array l = mx::abs(rand_f32({num_heads, sp.valid_rows}, rng, 3.0f)) + Array(0.25f);
                    lanes.push_back({std::move(o), std::move(l), sp.lane_rows, sp.skip_rows, sp.valid_rows});
                } else {
                    lanes.push_back({Array(0.0f), Array(0.0f), sp.lane_rows, sp.skip_rows, 0});
                }
            }
            Array g_all = mx::sigmoid(rand_f32({total_rows, num_heads}, rng, 2.0f));
            mx::eval(g_all);

            const uint64_t before = bailing_mla_flash_post_lanes_dispatch_count();
            Array actual = mla_flash_post_lanes(lanes, g_all, num_heads, v_dim);
            Array expected = reference_post_lanes(lanes, g_all, num_heads, v_dim);
            check_bf16_bits(actual, expected,
                            std::string(name) + "_H" + std::to_string(num_heads));
            const uint64_t after = bailing_mla_flash_post_lanes_dispatch_count();
            if (any_valid) {
                check(after == before + 1,
                      std::string(name) + ": expected 1 mla_flash_post_lanes dispatch");
            } else {
                check(after == before,
                      std::string(name) + ": expected 0 dispatches when all valid==0");
            }
        }
    }

    // 2. True 1D 4-byte slice alignment check (offset == 4u && offset % 16 == 4).
    {
        constexpr int H = 32;
        constexpr int M0 = 13;
        constexpr int M1 = 19;
        auto make_4b_sliced = [&](const mx::Shape& shape, float scale, float bias, bool positive) {
            size_t total = 1;
            for (int d : shape) total *= static_cast<size_t>(d);
            Array base = rand_f32({static_cast<int>(total + 1)}, rng, scale);
            Array raw = positive ? (mx::abs(base) + Array(bias)) : (base + Array(bias));
            mx::eval(raw);
            Array sl = mx::slice(raw, {1}, {static_cast<int>(total + 1)});
            Array reshaped = mx::reshape(sl, shape);
            mx::eval(reshaped);
            check(reshaped.offset() == 4u && (reshaped.offset() % 16u) == 4u,
                  "expected 1D 4B slice offset == 4 && % 16 == 4");
            check(reshaped.flags().row_contiguous, "4B slice must stay row_contiguous");
            return reshaped;
        };

        std::vector<MlaFlashPostLane> lanes = {
            {make_4b_sliced({H, M0, v_dim}, 1.5f, 0.0f, false),
             make_4b_sliced({H, M0}, 2.0f, 0.5f, true), M0, 0, M0},
            {make_4b_sliced({H, M1, v_dim}, 1.5f, 0.0f, false),
             make_4b_sliced({H, M1}, 2.0f, 0.5f, true), M1 + 7, 7, M1},
        };
        Array g_all = make_4b_sliced({M0 + M1 + 7, H}, 0.5f, 0.5f, true);
        check(lanes[0].o_run.offset() == 4u && (lanes[0].o_run.offset() % 16u) == 4u,
              "o0 offset must remain 4B");
        check(lanes[0].l_run.offset() == 4u && (lanes[0].l_run.offset() % 16u) == 4u,
              "l0 offset must remain 4B");
        check(g_all.offset() == 4u && (g_all.offset() % 16u) == 4u,
              "g_all offset must remain 4B");
        Array actual = mla_flash_post_lanes(lanes, g_all, H, v_dim);
        Array expected = reference_post_lanes(lanes, g_all, H, v_dim);
        check_bf16_bits(actual, expected, "4B_offset_slice");
    }

    // 3. Single-lane qNaN / +-Inf / -0.0f / subnormal / l_in==0 cross-lane isolation.
    {
        constexpr int H = 32;
        constexpr int M = 8;
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        const float sub = 1e-40f;

        Array o_clean = rand_f32({H, M, v_dim}, rng, 1.0f);
        Array l_clean = mx::abs(rand_f32({H, M}, rng, 2.0f)) + Array(0.5f);
        std::vector<float> o_bad_vec(static_cast<size_t>(H) * M * v_dim, 0.25f);
        o_bad_vec[0] = nan;
        o_bad_vec[1] = inf;
        o_bad_vec[2] = -inf;
        o_bad_vec[3] = -0.0f;
        o_bad_vec[4] = sub;
        Array o_bad(o_bad_vec.data(), {H, M, v_dim}, mx::float32);

        std::vector<float> l_bad_vec(static_cast<size_t>(H) * M, 1.0f);
        l_bad_vec[0] = 0.0f;
        l_bad_vec[1] = nan;
        l_bad_vec[2] = inf;
        l_bad_vec[3] = -inf;
        l_bad_vec[4] = -0.0f;
        l_bad_vec[5] = sub;
        Array l_bad(l_bad_vec.data(), {H, M}, mx::float32);

        std::vector<MlaFlashPostLane> lanes = {
            {o_clean, l_clean, M, 0, M},
            {o_bad, l_bad, M, 0, M},
            {o_clean, l_clean, M, 0, M},
        };
        Array g_all = mx::sigmoid(rand_f32({3 * M, H}, rng, 1.5f));
        mx::eval({o_clean, l_clean, o_bad, l_bad, g_all});

        Array actual = mla_flash_post_lanes(lanes, g_all, H, v_dim);
        Array expected = reference_post_lanes(lanes, g_all, H, v_dim);
        check_bf16_bits(actual, expected, "nonfinite_isolation");

        Array lane0_out = mx::slice(actual, {0, 0}, {M, H * v_dim});
        Array lane2_out = mx::slice(actual, {2 * M, 0}, {3 * M, H * v_dim});
        Array fin0 = mx::all(mx::isfinite(lane0_out));
        Array fin2 = mx::all(mx::isfinite(lane2_out));
        mx::eval({fin0, fin2});
        check(fin0.item<bool>() && fin2.item<bool>(),
              "clean lanes contaminated by poisoned lane");
    }

    // 4. VESPERFORGE_BAILING_FUSED_OPS=0 and CPU fallback parity (0 GPU dispatches).
    {
        constexpr int H = 32;
        constexpr int M0 = 12;
        constexpr int M1 = 16;
        std::vector<MlaFlashPostLane> lanes = {
            {rand_f32({H, M0, v_dim}, rng, 1.0f),
             mx::abs(rand_f32({H, M0}, rng, 2.0f)) + Array(0.5f), M0, 0, M0},
            {rand_f32({H, M1, v_dim}, rng, 1.0f),
             mx::abs(rand_f32({H, M1}, rng, 2.0f)) + Array(0.5f), M1 + 8, 8, M1},
        };
        Array g_all = mx::sigmoid(rand_f32({M0 + M1 + 8, H}, rng, 1.0f));
        mx::eval(g_all);

        Array gpu_out = mla_flash_post_lanes(lanes, g_all, H, v_dim);
        mx::eval(gpu_out);

        // ENV=0 fallback
        const char* prev_env = std::getenv("VESPERFORGE_BAILING_FUSED_OPS");
        std::string saved_env = prev_env ? prev_env : "";
        const bool had_env = prev_env != nullptr;
        setenv("VESPERFORGE_BAILING_FUSED_OPS", "0", 1);
        const uint64_t env_before = bailing_mla_flash_post_lanes_dispatch_count();
        Array env0_out = mla_flash_post_lanes(lanes, g_all, H, v_dim);
        mx::eval(env0_out);
        const uint64_t env_after = bailing_mla_flash_post_lanes_dispatch_count();
        if (had_env) setenv("VESPERFORGE_BAILING_FUSED_OPS", saved_env.c_str(), 1);
        else unsetenv("VESPERFORGE_BAILING_FUSED_OPS");
        check(env_after == env_before, "ENV=0 must not dispatch mla_flash_post_lanes_metal");
        check_bf16_bits(env0_out, gpu_out, "ENV0_fallback");

        // CPU device fallback
        const auto saved_dev = mx::default_device();
        mx::set_default_device(mx::Device::cpu);
        const uint64_t cpu_before = bailing_mla_flash_post_lanes_dispatch_count();
        Array cpu_out = mla_flash_post_lanes(lanes, g_all, H, v_dim);
        mx::eval(cpu_out);
        const uint64_t cpu_after = bailing_mla_flash_post_lanes_dispatch_count();
        mx::set_default_device(saved_dev);
        check(cpu_after == cpu_before, "CPU device must not dispatch mla_flash_post_lanes_metal");
        const auto cpu_stats = compare_outputs(cpu_out, gpu_out);
        check(cpu_stats.all_finite && cpu_stats.max_abs == 0.0f, "CPU fallback must match GPU");
    }

    // 5. End-to-end hoisted apply_interleaved_yarn_rope_spans + mla_prefill_flash_paged_raw +
    //    mla_flash_post_lanes matches per-lane mla_prefill_flash_paged + concat at 0 ULP.
    {
        BailingV3Config cfg;
        cfg.num_heads = 32;
        cfg.qk_nope_dim = 128;
        cfg.qk_rope_dim = 64;
        cfg.v_head_dim = 128;
        cfg.kv_lora_rank = 512;
        cfg.max_position_embeddings = 16384;
        const float scale = mla_softmax_scale(cfg);

        Array kv_b = rand_bf16({cfg.num_heads * (cfg.qk_nope_dim + cfg.v_head_dim), cfg.kv_lora_rank},
                               rng, 0.12f);
        const std::array<int, 3> lens{64, 128, 80};
        const std::array<int, 3> starts{0, 128, 64};
        const std::array<int, 3> skips{0, 64, 64};
        const int total_rows = lens[0] + lens[1] + lens[2];
        Array q_all = rand_bf16({total_rows, cfg.num_heads, cfg.qk_head_dim()}, rng, 0.25f);
        Array g_all = mx::sigmoid(rand_f32({total_rows, cfg.num_heads}, rng, 1.0f));
        mx::eval({kv_b, q_all, g_all});

        std::vector<PagedLatentKvPool> pools;
        for (int i = 0; i < 3; ++i) {
            const int total_k = starts[i] + lens[i];
            PagedLatentKvPool pool(cfg.kv_lora_rank, cfg.qk_rope_dim, 256, total_k + 256,
                                   LatentKvMode::bf16);
            Array c_kv = rand_bf16({total_k, cfg.kv_lora_rank}, rng, 0.25f);
            Array k_pe = rand_bf16({total_k, cfg.qk_rope_dim}, rng, 0.25f);
            pool.append(c_kv, k_pe);
            std::vector<Array> roots;
            pool.retain_append_roots(0, roots);
            mx::eval(roots);
            pools.push_back(std::move(pool));
        }

        // Reference per-lane path
        std::vector<Array> ref_lanes;
        int off = 0;
        for (int i = 0; i < 3; ++i) {
            const int s0 = off;
            const int s1 = off + lens[i];
            const int sk = skips[i];
            Array q_nope = mx::slice(q_all, {s0 + sk, 0, 0}, {s1, cfg.num_heads, cfg.qk_nope_dim});
            Array q_pe = mx::slice(q_all, {s0 + sk, 0, cfg.qk_nope_dim},
                                   {s1, cfg.num_heads, cfg.qk_head_dim()});
            Array g_l = mx::slice(g_all, {s0 + sk, 0}, {s1, cfg.num_heads});
            Array q_pe_rot = apply_interleaved_yarn_rope(q_pe, starts[i] + sk, cfg, true);
            Array tail = mla_prefill_flash_paged(
                q_nope, q_pe_rot, pools[i], g_l, kv_b, starts[i] + sk, scale,
                cfg.qk_nope_dim, cfg.v_head_dim, true);
            if (sk > 0) {
                ref_lanes.push_back(mx::concatenate(
                    {mx::zeros({sk, cfg.num_heads * cfg.v_head_dim}, mx::bfloat16), tail}, 0));
            } else {
                ref_lanes.push_back(std::move(tail));
            }
            off = s1;
        }
        Array ref_cat = mx::concatenate(ref_lanes, 0);

        // Hoisted multi-span RoPE + raw paged Flash-MLA + mla_flash_post_lanes
        std::vector<Array> q_pe_parts;
        std::array<MlaRopeSpan, 3> fspans{};
        std::array<int, 3> q_offs{};
        int active_q = 0;
        off = 0;
        for (int i = 0; i < 3; ++i) {
            const int s0 = off;
            const int s1 = off + lens[i];
            const int valid = lens[i] - skips[i];
            q_offs[i] = active_q;
            q_pe_parts.push_back(mx::slice(q_all, {s0 + skips[i], 0, cfg.qk_nope_dim},
                                           {s1, cfg.num_heads, cfg.qk_head_dim()}));
            active_q += valid;
            fspans[i] = {active_q, starts[i] + skips[i]};
            off = s1;
        }
        Array q_pe_rot_all = apply_interleaved_yarn_rope_spans(
            mx::concatenate(q_pe_parts, 0), fspans, cfg, true);
        std::array<MlaFlashPostLane, 3> post_lanes{};
        off = 0;
        for (int i = 0; i < 3; ++i) {
            const int s0 = off;
            const int s1 = off + lens[i];
            const int valid = lens[i] - skips[i];
            Array q_nope = mx::slice(q_all, {s0 + skips[i], 0, 0},
                                     {s1, cfg.num_heads, cfg.qk_nope_dim});
            Array q_pe_l = mx::slice(q_pe_rot_all, {0, q_offs[i], 0},
                                     {cfg.num_heads, q_offs[i] + valid, cfg.qk_rope_dim});
            auto raw = mla_prefill_flash_paged_raw(
                q_nope, q_pe_l, pools[i], kv_b, starts[i] + skips[i], scale,
                cfg.qk_nope_dim, cfg.v_head_dim, true);
            post_lanes[i] = {std::move(raw.o_run), std::move(raw.l_run), lens[i], skips[i], valid};
            off = s1;
        }
        Array fused_cat = mla_flash_post_lanes(post_lanes, g_all, cfg.num_heads, cfg.v_head_dim);
        check_bf16_bits(fused_cat, ref_cat, "hoisted_rope_and_post_lanes_e2e");
    }

    // 6. Prewarm zero-counter-leak check (numel >= 8 device buffers, counter delta == 0).
    {
        for (int num_heads : {4, 32, 64}) {
            const uint64_t before = bailing_mla_flash_post_lanes_dispatch_count();
            prewarm_mla_flash_post_lanes(num_heads, 128, 64, v_dim);
            const uint64_t after = bailing_mla_flash_post_lanes_dispatch_count();
            check(after == before,
                  "prewarm_mla_flash_post_lanes must not leak dispatch counter for H=" +
                      std::to_string(num_heads));
        }
    }

    // 7. Peak memory gate and full 4096-row 0-ULP check: 4x1024 H=32 peak_on + 28 MiB <= peak_off.
    {
        constexpr int H = 32;
        constexpr int W = 4;
        constexpr int lane_rows = 1024;
        constexpr int total_rows = W * lane_rows;
        std::vector<MlaFlashPostLane> lanes;
        std::vector<Array> ins;
        for (int w = 0; w < W; ++w) {
            Array o = rand_f32({H, lane_rows, v_dim}, rng, 1.0f);
            Array l = mx::abs(rand_f32({H, lane_rows}, rng, 2.0f)) + Array(0.5f);
            ins.push_back(o);
            ins.push_back(l);
            lanes.push_back({std::move(o), std::move(l), lane_rows, 0, lane_rows});
        }
        Array g_all = mx::sigmoid(rand_f32({total_rows, H}, rng, 1.0f));
        ins.push_back(g_all);
        mx::eval(ins);
        mx::synchronize();

        check_bf16_bits(mla_flash_post_lanes(lanes, g_all, H, v_dim),
                        reference_post_lanes(lanes, g_all, H, v_dim),
                        "4x1024_H32_full_4096_rows");

        auto measure_peak_bytes = [&](bool fused_path) {
            mx::synchronize();
            mx::clear_cache();
            mx::reset_peak_memory();
            const size_t active0 = mx::get_active_memory();
            Array out = fused_path
                ? mla_flash_post_lanes(lanes, g_all, H, v_dim)
                : reference_post_lanes(lanes, g_all, H, v_dim);
            mx::eval(out);
            mx::synchronize();
            const size_t peak = mx::get_peak_memory();
            return peak > active0 ? peak - active0 : 0;
        };
        const size_t peak_off = measure_peak_bytes(false);
        const size_t peak_on = measure_peak_bytes(true);
        constexpr size_t kMinSavingsBytes = 28u * 1024u * 1024u;
        std::printf("[PEAK] 4x1024_H32_skip0: peak_off=%.2f MiB peak_on=%.2f MiB delta=%+.2f MiB\n",
                    static_cast<double>(peak_off) / (1024.0 * 1024.0),
                    static_cast<double>(peak_on) / (1024.0 * 1024.0),
                    static_cast<double>(static_cast<ptrdiff_t>(peak_on) -
                                        static_cast<ptrdiff_t>(peak_off)) /
                        (1024.0 * 1024.0));
        check(peak_on + kMinSavingsBytes <= peak_off,
              "4x1024 H=32 peak_on + 28 MiB must be <= peak_off");
    }

    std::cout << "[PASS] test_mla_flash_post_lanes_and_hoisted_rope (max_ulp=0)\n";
}

struct ScopedUnmaskedEnv {
    std::string old_val;
    bool had_val = false;

    explicit ScopedUnmaskedEnv(int enabled) {
        if (const char* e = std::getenv("VESPERFORGE_BAILING_MLA_PREFILL_UNMASKED")) {
            had_val = true;
            old_val = e;
        }
        setenv("VESPERFORGE_BAILING_MLA_PREFILL_UNMASKED", std::to_string(enabled).c_str(), 1);
    }

    ~ScopedUnmaskedEnv() {
        if (had_val) {
            setenv("VESPERFORGE_BAILING_MLA_PREFILL_UNMASKED", old_val.c_str(), 1);
        } else {
            unsetenv("VESPERFORGE_BAILING_MLA_PREFILL_UNMASKED");
        }
    }
};

void check_f32_bits(const Array& actual, const Array& expected, const std::string& name) {
    Array a = mx::contiguous(actual);
    Array b = mx::contiguous(expected);
    mx::eval({a, b});
    mx::synchronize();
    check(a.shape() == b.shape(), name + ": shape mismatch");
    check(a.dtype() == mx::float32 && b.dtype() == mx::float32, name + ": dtype mismatch");
    check(a.flags().row_contiguous && b.flags().row_contiguous, name + ": contiguity mismatch");
    check(std::memcmp(a.data<float>(), b.data<float>(), a.nbytes()) == 0,
          name + ": fp32 bits differ (>0 ULP)");
}

void test_unmasked_and_alpha_skip_zero_ulp() {
    if (!mx::metal::is_nax_available()) {
        std::cout << "[SKIP] test_unmasked_and_alpha_skip_zero_ulp requires NAX\n";
        return;
    }
    constexpr int nope_dim = 128;
    constexpr int rope_dim = 64;
    constexpr int v_dim = 128;
    constexpr int r_kv = 512;
    const float scale = 1.0f / std::sqrt(static_cast<float>(nope_dim + rope_dim));
    std::mt19937 rng(671671);

    struct ShapeCase {
        const char* name;
        int num_heads;
        int seq_q;
        int total_k;
        int page_rows;
        int start_pos;
        LatentKvMode mode;
    };
    const std::vector<ShapeCase> cases = {
        {"H32_3p_causal_tail", 32, 64, 3 * 256 + 100, 256, 3 * 256 + 36, LatentKvMode::bf16},
        {"H32_5p_nondiv_k31", 32, 37, 5 * 256 + 31, 256, 5 * 256 - 6, LatentKvMode::bf16},
        {"H32_7p_nondiv_q65", 32, 65, 7 * 128 + 17, 128, 7 * 128 - 48, LatentKvMode::bf16},
        {"H32_5p_q8_0", 32, 64, 5 * 256, 256, 4 * 256, LatentKvMode::q8_0},
        {"H64_5p_flash", 64, 64, 5 * 256 + 32, 256, 5 * 256 - 32, LatentKvMode::bf16},
        {"H64_7p_flash_q37", 64, 37, 7 * 128 + 33, 128, 7 * 128 - 4, LatentKvMode::bf16},
    };

    Array kv_b_32 = rand_bf16({32 * (nope_dim + v_dim), r_kv}, rng, 0.12f);
    Array kv_b_64 = rand_bf16({64 * (nope_dim + v_dim), r_kv}, rng, 0.12f);
    mx::eval({kv_b_32, kv_b_64});

    for (const auto& tc : cases) {
        const Array& kv_b = (tc.num_heads == 32) ? kv_b_32 : kv_b_64;
        Array q_nope = rand_bf16({tc.seq_q, tc.num_heads, nope_dim}, rng, 0.25f);
        Array q_pe = rand_bf16({tc.seq_q, tc.num_heads, rope_dim}, rng, 0.25f);
        Array g_gate = mx::sigmoid(rand_f32({tc.seq_q, tc.num_heads}, rng, 1.0f));
        Array c_kv = rand_bf16({tc.total_k, r_kv}, rng, 0.25f);
        Array k_pe = rand_bf16({tc.total_k, rope_dim}, rng, 0.25f);

        PagedLatentKvPool pool(r_kv, rope_dim, tc.page_rows, tc.total_k + 256, tc.mode);
        pool.append(c_kv, k_pe);
        std::vector<Array> roots = {q_nope, q_pe, g_gate};
        pool.retain_append_roots(0, roots);
        mx::eval(roots);

        MlaFlashRawResult base_raw{Array(0.0f), Array(0.0f), false};
        Array base_out = Array(0.0f);
        {
            ScopedUnmaskedEnv env(0);
            base_raw = mla_prefill_flash_paged_raw(
                q_nope, q_pe, pool, kv_b, tc.start_pos, scale, nope_dim, v_dim);
            base_out = mla_flash_post(base_raw.o_run, base_raw.l_run, g_gate);
            mx::eval({base_raw.o_run, base_raw.l_run, base_out});
        }

        // Poison recycled Metal buffer pool with qNaN before running the unmasked path.
        {
            Array poison = mx::astype(
                mx::full({32, 64, nope_dim + v_dim},
                         std::numeric_limits<float>::quiet_NaN(), mx::float32),
                mx::bfloat16);
            mx::eval(poison);
            mx::synchronize();
        }
        ScopedUnmaskedEnv env(1);
        auto raw = mla_prefill_flash_paged_raw(
            q_nope, q_pe, pool, kv_b, tc.start_pos, scale, nope_dim, v_dim);
        Array out = mla_flash_post(raw.o_run, raw.l_run, g_gate);
        const std::string tag = std::string(tc.name) + "_unmasked";
        check_f32_bits(raw.o_run, base_raw.o_run, tag + "_o_run");
        check_f32_bits(raw.l_run, base_raw.l_run, tag + "_l_run");
        check_bf16_bits(out, base_out, tag + "_bf16");
    }
    std::cout << "[PASS] test_unmasked_and_alpha_skip_zero_ulp (max_ulp=0)\n";
}

void run_ab_benchmark(int max_old_pages, int seq_q, const std::vector<int>& page_counts) {
    constexpr int num_heads = 32;
    constexpr int nope_dim = 128;
    constexpr int rope_dim = 64;
    constexpr int v_dim = 128;
    constexpr int r_kv = 512;
    constexpr int page_rows = 4096;
    const float scale = 1.0f / std::sqrt(static_cast<float>(nope_dim + rope_dim));
    const double ram_gib = system_ram_gib();

    std::printf("Bench config: H=%d seq_q=%d nope=%d rope=%d v=%d r_kv=%d nax=%d ram=%.1f GiB\n",
                num_heads, seq_q, nope_dim, rope_dim, v_dim, r_kv,
                mx::metal::is_nax_available() ? 1 : 0, ram_gib);

    std::mt19937 rng(991122);
    Array q_nope = rand_bf16({seq_q, num_heads, nope_dim}, rng, 0.2f);
    Array q_pe = rand_bf16({seq_q, num_heads, rope_dim}, rng, 0.2f);
    Array g_gate = mx::sigmoid(rand_f32({seq_q, num_heads}, rng, 1.0f));
    Array kv_b = rand_bf16({num_heads * (nope_dim + v_dim), r_kv}, rng, 0.12f);
    auto [w_uk, w_uv] = split_kv_b_f32(kv_b, num_heads, nope_dim, v_dim, r_kv);
    mx::eval({q_nope, q_pe, g_gate, kv_b, w_uk, w_uv});

    for (int pages : page_counts) {
        const int total_k = pages * page_rows;
        const int start_pos = total_k - seq_q;
        PagedLatentKvPool pool = build_repeated_pool(pages, page_rows, r_kv, rope_dim,
                                                     LatentKvMode::bf16, rng);

        // Compute effective FLOPs for expanded paged Flash-MLA:
        // 1) KV expansion GEMM: 2 * total_k * r_kv * (H * (nope + v))
        // 2) Attention QK^T + PV (causal on last seq_q rows):
        //    effective_k = total_k - seq_q / 2
        //    flops = 2 * H * seq_q * effective_k * (nope + rope + v)
        const double eff_k = static_cast<double>(total_k) - 0.5 * static_cast<double>(seq_q);
        const double expand_flops =
            2.0 * static_cast<double>(total_k) * r_kv * (num_heads * (nope_dim + v_dim));
        const double attn_flops =
            2.0 * num_heads * seq_q * eff_k * (nope_dim + rope_dim + v_dim);
        const double total_tflops = (expand_flops + attn_flops) / 1e12;

        const bool run_old = (pages <= max_old_pages);
        const double swap0 = system_swap_used_mib();

        // Warmup new path (and old path when enabled).
        {
            Array w_new = mla_prefill_flash_paged(
                q_nope, q_pe, pool, g_gate, kv_b, start_pos, scale, nope_dim, v_dim);
            mx::eval(w_new);
            mx::synchronize();
            if (run_old) {
                Array w_old = mla_attention_absorbed(
                    q_nope, q_pe, pool, g_gate, w_uk, w_uv, start_pos, scale, false);
                mx::eval(w_old);
                mx::synchronize();
            }
        }

        const int iters = (pages >= 50) ? 2 : 3;
        std::vector<double> new_ms_list;
        std::vector<double> old_ms_list;
        double new_delta_mib = 0.0;
        double old_delta_mib = 0.0;

        for (int it = 0; it < iters; ++it) {
            const bool new_first = (it % 2 == 0);
            for (int arm = 0; arm < 2; ++arm) {
                const bool is_new = (arm == 0) ? new_first : !new_first;
                if (!is_new && !run_old) {
                    continue;
                }
                mx::synchronize();
                mx::clear_cache();
                mx::reset_peak_memory();
                const size_t active_before = mx::get_active_memory();
                const auto t0 = std::chrono::steady_clock::now();
                Array out = is_new
                    ? mla_prefill_flash_paged(
                          q_nope, q_pe, pool, g_gate, kv_b, start_pos, scale, nope_dim, v_dim)
                    : mla_attention_absorbed(
                          q_nope, q_pe, pool, g_gate, w_uk, w_uv, start_pos, scale, false);
                mx::eval(out);
                mx::synchronize();
                const auto t1 = std::chrono::steady_clock::now();
                const double ms =
                    std::chrono::duration<double, std::milli>(t1 - t0).count();
                const size_t peak = mx::get_peak_memory();
                const double delta = static_cast<double>(peak > active_before ? (peak - active_before) : 0) /
                                     (1024.0 * 1024.0);
                if (is_new) {
                    new_ms_list.push_back(ms);
                    new_delta_mib = std::max(new_delta_mib, delta);
                } else {
                    old_ms_list.push_back(ms);
                    old_delta_mib = std::max(old_delta_mib, delta);
                }
            }
        }

        const double swap1 = system_swap_used_mib();
        std::sort(new_ms_list.begin(), new_ms_list.end());
        const double new_med = new_ms_list[new_ms_list.size() / 2];
        const double new_tflops_s = total_tflops / (new_med / 1000.0);

        if (run_old) {
            std::sort(old_ms_list.begin(), old_ms_list.end());
            const double old_med = old_ms_list[old_ms_list.size() / 2];
            const double speedup = old_med / new_med;
            std::printf(
                "[BENCH] S=%6d (%2d pg): old=%8.2f ms (delta=%7.1f MiB) | new=%8.2f ms (delta=%6.1f MiB) | "
                "speedup=%5.2fx | eff=%.2f TFLOP/s | swap_delta=%.1f MiB\n",
                total_k, pages, old_med, old_delta_mib, new_med, new_delta_mib,
                speedup, new_tflops_s, swap1 - swap0);
        } else {
            std::printf(
                "[BENCH] S=%6d (%2d pg): old=SKIPPED (RAM<48GiB, +22.9GiB would swap) | "
                "new=%8.2f ms (delta=%6.1f MiB) | eff=%.2f TFLOP/s | swap_delta=%.1f MiB\n",
                total_k, pages, new_med, new_delta_mib, new_tflops_s, swap1 - swap0);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    int max_old_pages = (system_ram_gib() >= 48.0) ? 100 : 4;
    int bench_seq_q = 0;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) {
            do_bench = true;
        } else if (std::strcmp(argv[i], "--max-old-pages") == 0 && i + 1 < argc) {
            max_old_pages = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--seq-q") == 0 && i + 1 < argc) {
            bench_seq_q = std::atoi(argv[++i]);
        }
    }

    if (mx::default_device() != mx::Device::gpu) {
        std::cout << "SKIP: GPU device not available\n";
        return 0;
    }

    if (!do_bench) {
        test_supported_predicate();
        test_parity_matrix();
        test_v_tail_nan_regression();
        test_nax_prefill_nonfinite_and_page_chain();
        test_mla_flash_post_lanes_and_hoisted_rope();
        test_unmasked_and_alpha_skip_zero_ulp();
        test_memory_watermark_200k();
    } else if (bench_seq_q > 0) {
        run_ab_benchmark(max_old_pages, bench_seq_q, {2, 16, 50});
    } else {
        run_ab_benchmark(max_old_pages, 1024, {2, 16, 50});
        run_ab_benchmark(0, 4096, {50});
    }
    return 0;
}
