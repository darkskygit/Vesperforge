// Verify 0-ULP parity and measure bandwidth of the two-pass Split-K causal pair
// GQA SDPA kernel with fused sigmoid gate for Qwen3.8-27B MTP verification
// (24 query heads, 4 KV heads, head_dim 256, BF16, inside a larger KV buffer)
// across single-stream (W=1) and batched multi-stream (W=2..4) lengths around the stock one-pass and two-pass boundary.
//
//   c++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" tests/native_qwen27_pair_sdpa.cpp \
//     -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o target/native_qwen27_pair_sdpa

#include "qwen27_pair_sdpa.hpp"
#include "qwen35.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string_view>
#include <sys/sysctl.h>
#include <string>
#include <vector>

namespace mx = mlx::core;
namespace pair_sdpa = vf::qwen27_pair_sdpa;

namespace {
constexpr int heads = pair_sdpa::query_heads;
constexpr int kv_heads = pair_sdpa::kv_heads;
constexpr int dim = pair_sdpa::head_dim;
constexpr int query_width = pair_sdpa::query_width;

mx::array stock_attend(const mx::array& q, const mx::array& k, const mx::array& v, const char* mask) {
    auto out = mx::fast::scaled_dot_product_attention(
        mx::expand_dims(mx::transpose(q, {1, 0, 2}), 0), mx::expand_dims(k, 0),
        mx::expand_dims(v, 0), 1.0f / 16.0f, -1, mask);
    return mx::squeeze(out, 0);
}

mx::array stock_split_gated(const mx::array& q, const mx::array& qg,
                            const mx::array& keys, const mx::array& values, int past) {
    std::vector<mx::array> rows;
    rows.reserve(2);
    for (int row = 0; row < 2; ++row) {
        const int end = past + row + 1;
        rows.push_back(stock_attend(mx::slice(q, {row, 0, 0}, {row + 1, heads, dim}),
                                    mx::slice(keys, {0, 0, 0}, {kv_heads, end, dim}),
                                    mx::slice(values, {0, 0, 0}, {kv_heads, end, dim}), ""));
    }
    return vf::qwen35::full_gate_stock(mx::concatenate(std::move(rows), 1), qg);
}

mx::array stock_causal_gated(const mx::array& q, const mx::array& qg,
                             const mx::array& keys, const mx::array& values, int past) {
    auto att = stock_attend(q, mx::slice(keys, {0, 0, 0}, {kv_heads, past + 2, dim}),
                            mx::slice(values, {0, 0, 0}, {kv_heads, past + 2, dim}), "causal");
    return vf::qwen35::full_gate_stock(att, qg);
}

int count_diff_bits(const mx::array& a, const mx::array& b) {
    return mx::sum(mx::not_equal(mx::view(a, mx::uint16), mx::view(b, mx::uint16))).item<int>();
}

template<class F>
double min_milliseconds(F&& f, int repeats) {
    mx::eval(f());
    double best = 1e9;
    for (int i = 0; i < repeats; ++i) {
        const auto start = std::chrono::steady_clock::now();
        mx::eval(f());
        const double elapsed =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        best = std::min(best, elapsed);
    }
    return best;
}

mx::array evaluated_kv(int capacity, const mx::array& parts, int index) {
    // Generate normal samples directly into BF16 storage without full-size RNG scratch.
    static const auto fill = vf::metal_kernel(
        "vf_test_pair_sdpa_kv", {"seed"}, {"kv"}, R"metal(
            const uint i = thread_position_in_grid.x;
            const float u = float((mix(i ^ seed[0]) >> 9) + 1) * 0x1p-23f;
            const float v = float(mix(i ^ seed[1] ^ 0x9e3779b9u) >> 9) * 0x1p-23f;
            kv[i] = bfloat16_t(sqrt(-2.f * log(u)) * cos(6.283185307f * v));
        )metal", R"metal(
            inline uint mix(uint n) {
                n = (n ^ (n >> 16)) * 0x7feb352du;
                n = (n ^ (n >> 15)) * 0x846ca68bu;
                return n ^ (n >> 16);
            }
        )metal");
    const auto key = mx::take(parts, mx::array(index), 0);
    auto kv = fill({key}, {{kv_heads, capacity, dim}}, {mx::bfloat16},
                   {kv_heads * capacity * dim, 1, 1}, {256, 1, 1},
                   {}, std::nullopt, false, {})[0];
    mx::eval(kv);
    return kv;
}

bool check_w1(bool full) {
    bool all_ok = true;
    std::vector<int> lengths = {
        255, 512, 1022, 1023, 1024, 2048, 4094, 4095, 4096, 4097, 8190, 8191, 8192,
        16382, 16383, 16384, 32767, 32768, 65534, 65535, 65536
    };
    if (full) {
        lengths.insert(lengths.end(), {131071, 200391});
    }
    const int max_cap = lengths.back() + 66;
    auto base_parts = mx::random::split(mx::random::key(0x270001u), 4);
    const auto all_keys = evaluated_kv(max_cap, base_parts, 0);
    const auto all_values = evaluated_kv(max_cap, base_parts, 1);
    auto q = mx::astype(
        mx::random::normal({2, heads, dim}, mx::float32, 0.0f, 1.0f,
                           mx::take(base_parts, mx::array(2), 0)),
        mx::bfloat16);
    auto qg = mx::astype(
        mx::random::normal({2, 2 * query_width}, mx::float32, 0.0f, 2.5f,
                           mx::take(base_parts, mx::array(3), 0)),
        mx::bfloat16);
    mx::eval(all_keys, all_values, q, qg);

    vf::qwen35::Cache cache;
    cache.keys = all_keys;
    cache.values = all_values;

    for (const int past : lengths) {
        const int blocks = pair_sdpa::shared_plan_blocks(past);
        const uint64_t calls_before = pair_sdpa::counts.calls;
        auto ref = stock_split_gated(q, qg, all_keys, all_values, past);
        auto stock_c = stock_causal_gated(q, qg, all_keys, all_values, past);
        auto ours = vf::qwen35::full_state_pair_attend(q, qg, cache, past, true);
        mx::eval(ref, stock_c, ours);

        const int diff_ours = count_diff_bits(ref, ours);
        const int diff_stock_causal = count_diff_bits(ref, stock_c);
        const bool kernel_used = pair_sdpa::counts.calls > calls_before;
        const bool expected_kernel = blocks >= 32;
        const bool ok = (diff_ours == 0) && (kernel_used == expected_kernel);
        all_ok &= ok;

        const bool bench = past == 512 || past == 4096 || past == 16384;
        if (bench) {
            constexpr int reps = 10;
            const double split_ms = min_milliseconds(
                [&] { return stock_split_gated(q, qg, all_keys, all_values, past); }, reps);
            const double causal_ms = min_milliseconds(
                [&] { return stock_causal_gated(q, qg, all_keys, all_values, past); }, reps);
            const double ours_ms = min_milliseconds(
                [&] { return vf::qwen35::full_state_pair_attend(q, qg, cache, past, true); }, reps);
            const double kv_gb = (double(kv_heads) * (past + 2) * dim * 4.0) / 1e9;
            std::printf(
                "{\"mode\":\"W1\",\"past\":%d,\"kv\":%d,\"blocks\":%d,\"kernel\":%s,"
                "\"differing_values\":%d,\"stock_causal_diff\":%d,"
                "\"split_ms\":%.4f,\"causal_ms\":%.4f,\"pair_splitk_ms\":%.4f,"
                "\"split_eff_gbs\":%.1f,\"causal_eff_gbs\":%.1f,\"pair_splitk_eff_gbs\":%.1f}\n",
                past, past + 2, blocks, kernel_used ? "true" : "false",
                diff_ours, diff_stock_causal,
                split_ms, causal_ms, ours_ms,
                kv_gb / (split_ms * 1e-3), kv_gb / (causal_ms * 1e-3), kv_gb / (ours_ms * 1e-3));
        } else {
            std::printf(
                "{\"mode\":\"W1\",\"past\":%d,\"kv\":%d,\"blocks\":%d,\"kernel\":%s,"
                "\"differing_values\":%d,\"stock_causal_diff\":%d}\n",
                past, past + 2, blocks, kernel_used ? "true" : "false",
                diff_ours, diff_stock_causal);
        }
    }

    // Verify VESPERFORGE_QWEN_PAIR_SDPA_KERNEL=0 fallback control.
    setenv("VESPERFORGE_QWEN_PAIR_SDPA_KERNEL", "0", 1);
    const uint64_t calls_before_off = pair_sdpa::counts.calls;
    const int last_past = lengths.back();
    auto off_out = vf::qwen35::full_state_pair_attend(q, qg, cache, last_past, true);
    auto off_ref = stock_split_gated(q, qg, all_keys, all_values, last_past);
    mx::eval(off_out, off_ref);
    const int off_diff = count_diff_bits(off_ref, off_out);
    const bool off_bypassed = pair_sdpa::counts.calls == calls_before_off;
    unsetenv("VESPERFORGE_QWEN_PAIR_SDPA_KERNEL");
    std::printf("{\"mode\":\"W1_env_off\",\"past\":%d,\"bypassed\":%s,\"differing_values\":%d}\n",
                last_past, off_bypassed ? "true" : "false", off_diff);
    all_ok &= (off_diff == 0 && off_bypassed);
    return all_ok;
}

bool check_multi_stream(bool full) {
    bool all_ok = true;
    constexpr int W = 4;
    const std::array<int, W> medium_pasts{16384, 16500, 16600, 16700};
    const std::array<int, W> max_pasts = full ? std::array{200391, 200100, 199800, 199500} : medium_pasts;
    auto parts = mx::random::split(mx::random::key(0x270004u), 2 * W + 2);
    std::vector<mx::array> ks;
    std::vector<mx::array> vs;
    ks.reserve(W);
    vs.reserve(W);
    for (int s = 0; s < W; ++s) {
        const int cap = max_pasts[s] + 66;
        ks.push_back(evaluated_kv(cap, parts, 2 * s));
        vs.push_back(evaluated_kv(cap, parts, 2 * s + 1));
    }
    auto q_all = mx::astype(
        mx::random::normal({2 * W, heads, dim}, mx::float32, 0.0f, 1.0f,
                           mx::take(parts, mx::array(2 * W), 0)),
        mx::bfloat16);
    auto qg_all = mx::astype(
        mx::random::normal({2 * W, 2 * query_width}, mx::float32, 0.0f, 2.5f,
                           mx::take(parts, mx::array(2 * W + 1), 0)),
        mx::bfloat16);
    mx::eval(q_all, qg_all);

    struct BatchCase {
        int width;
        std::array<int, W> pasts;
        bool bench;
    };
    std::vector<BatchCase> cases = {
        {2, {512, 768, 0, 0}, false},
        {2, {4095, 4120, 0, 0}, false},
        {3, {4096, 4100, 4110, 0}, false},
        {4, {4095, 4100, 4110, 4120}, false},
    };
    if (full) {
        cases.insert(cases.end(), {{3, medium_pasts, false}, {4, medium_pasts, false},
                                   {4, {65536, 65600, 65700, 65800}, false}});
    }
    cases.push_back({4, max_pasts, true});

    for (const auto& c : cases) {
        auto q = mx::slice(q_all, {0, 0, 0}, {2 * c.width, heads, dim});
        auto qg = mx::slice(qg_all, {0, 0}, {2 * c.width, 2 * query_width});
        std::array<const mx::array*, W> kp{};
        std::array<const mx::array*, W> vp{};
        for (int s = 0; s < c.width; ++s) {
            kp[s] = &ks[s];
            vp[s] = &vs[s];
        }

        const auto run_split = [&] {
            std::vector<mx::array> outs;
            outs.reserve(c.width);
            for (int s = 0; s < c.width; ++s) {
                auto qs = mx::slice(q, {2 * s, 0, 0}, {2 * s + 2, heads, dim});
                auto qgs = mx::slice(qg, {2 * s, 0}, {2 * s + 2, 2 * query_width});
                outs.push_back(stock_split_gated(qs, qgs, ks[s], vs[s], c.pasts[s]));
            }
            return mx::concatenate(std::move(outs), 0);
        };
        const auto run_causal = [&] {
            std::vector<mx::array> outs;
            outs.reserve(c.width);
            for (int s = 0; s < c.width; ++s) {
                auto qs = mx::slice(q, {2 * s, 0, 0}, {2 * s + 2, heads, dim});
                auto qgs = mx::slice(qg, {2 * s, 0}, {2 * s + 2, 2 * query_width});
                outs.push_back(stock_causal_gated(qs, qgs, ks[s], vs[s], c.pasts[s]));
            }
            return mx::concatenate(std::move(outs), 0);
        };
        const auto run_ours = [&] {
            auto out = pair_sdpa::attend_gated_batch(
                q, qg,
                {kp.data(), static_cast<size_t>(c.width)},
                {vp.data(), static_cast<size_t>(c.width)},
                {c.pasts.data(), static_cast<size_t>(c.width)});
            if (!out) {
                throw std::runtime_error("expected batched pair SDPA kernel to run");
            }
            return *out;
        };

        const uint64_t batch_before = pair_sdpa::counts.batch_calls;
        auto ref = run_split();
        auto ours = run_ours();
        mx::eval(ref, ours);
        const int diff = count_diff_bits(ref, ours);
        const bool batched = pair_sdpa::counts.batch_calls > batch_before;
        const bool ok = (diff == 0) && batched;
        all_ok &= ok;

        if (c.bench) {
            double total_kv_gb = 0.0;
            for (int s = 0; s < c.width; ++s) {
                total_kv_gb += (double(kv_heads) * (c.pasts[s] + 2) * dim * 4.0) / 1e9;
            }
            const double split_ms = min_milliseconds(run_split, 5);
            const double causal_ms = min_milliseconds(run_causal, 5);
            const double ours_ms = min_milliseconds(run_ours, 5);
            std::printf(
                "{\"mode\":\"W%d\",\"past0\":%d,\"kv_gb\":%.3f,\"batched\":%s,"
                "\"differing_values\":%d,\"split_ms\":%.4f,\"causal_ms\":%.4f,"
                "\"pair_splitk_ms\":%.4f,\"split_eff_gbs\":%.1f,"
                "\"causal_eff_gbs\":%.1f,\"pair_splitk_eff_gbs\":%.1f}\n",
                c.width, c.pasts[0], total_kv_gb, batched ? "true" : "false",
                diff, split_ms, causal_ms, ours_ms,
                total_kv_gb / (split_ms * 1e-3),
                total_kv_gb / (causal_ms * 1e-3),
                total_kv_gb / (ours_ms * 1e-3));
        } else {
            std::printf(
                "{\"mode\":\"W%d\",\"past0\":%d,\"batched\":%s,\"differing_values\":%d}\n",
                c.width, c.pasts[0], batched ? "true" : "false", diff);
        }
    }
    return all_ok;
}

mx::array fp32_split_gated(const mx::array& q, const mx::array& qg,
                           const mx::array& keys, const mx::array& values, int past, int rows) {
    auto qf = mx::astype(q, mx::float32);
    auto kf = mx::astype(keys, mx::float32);
    auto vf = mx::astype(values, mx::float32);
    std::vector<mx::array> out_rows;
    out_rows.reserve(rows);
    for (int row = 0; row < rows; ++row) {
        const int end = past + row + 1;
        auto att = stock_attend(mx::slice(qf, {row, 0, 0}, {row + 1, heads, dim}),
                                mx::slice(kf, {0, 0, 0}, {kv_heads, end, dim}),
                                mx::slice(vf, {0, 0, 0}, {kv_heads, end, dim}), "");
        out_rows.push_back(mx::astype(att, mx::bfloat16));
    }
    return vf::qwen35::full_gate_stock(mx::concatenate(std::move(out_rows), 1), qg);
}

int count_non_finite(const mx::array& x) {
    return mx::sum(mx::logical_not(mx::isfinite(mx::astype(x, mx::float32)))).item<int>();
}

bool check_nax_dflash_rows() {
    constexpr int block = pair_sdpa::nax_block_k;
    const std::array<int, 4> pasts{block - 4, block + 1, 2 * block - 2, 15};
    const auto seed = mx::random::key(0x27d002u);
    const auto parts = mx::random::split(seed, 10);
    std::vector<mx::array> keys, values;
    std::array<const mx::array*, 4> ks{}, vs{};
    for (int lane = 0; lane < 4; ++lane) {
        keys.push_back(evaluated_kv(pasts[lane] + 8, parts, 2 * lane));
        values.push_back(evaluated_kv(pasts[lane] + 8, parts, 2 * lane + 1));
    }
    for (int lane = 0; lane < 4; ++lane) {
        ks[lane] = &keys[lane];
        vs[lane] = &values[lane];
    }

    vf::precision::Context context;
    context.phase = vf::precision::Phase::decode;
    context.plan = vf::precision::c_verify_nax_sdpa;
    const vf::precision::Scope scope(context);
    for (const int rows : {3, 4, 5, 6, 7, 8}) {
        for (const size_t width : {size_t{1}, size_t{4}}) {
            const int total = static_cast<int>(width) * rows;
            auto q = mx::astype(mx::random::normal({total, heads, dim}, mx::float32,
                0.f, 0.5f, mx::take(parts, mx::array(8), 0)), mx::bfloat16);
            auto qg = mx::astype(mx::random::normal({total, 2 * query_width}, mx::float32,
                0.f, 0.5f, mx::take(parts, mx::array(9), 0)), mx::bfloat16);
            const auto before = pair_sdpa::nax_calls[total];
            auto out = pair_sdpa::attend_gated_rows_batch(q, qg, {ks.data(), width}, {vs.data(), width},
                                                         {pasts.data(), width}, rows);
            if (!out || pair_sdpa::nax_calls[total] != before + 1 || count_non_finite(*out) != 0) {
                return false;
            }
            for (size_t lane = 0; lane < width; ++lane) {
                const int first = static_cast<int>(lane) * rows;
                auto q_lane = mx::slice(q, {first, 0, 0}, {first + rows, heads, dim});
                auto qg_lane = mx::slice(qg, {first, 0}, {first + rows, 2 * query_width});
                auto out_lane = mx::slice(*out, {first, 0}, {first + rows, query_width});
                auto ref = fp32_split_gated(q_lane, qg_lane, keys[lane], values[lane], pasts[lane], rows);
                auto error = mx::astype(out_lane, mx::float32) - mx::astype(ref, mx::float32);
                const auto max_abs = mx::max(mx::abs(error)).item<float>();
                const auto rms = mx::sqrt(mx::mean(mx::square(error))).item<float>();
                if (!(max_abs <= 0.01f && rms <= 0.001f)) return false;
                auto single = pair_sdpa::attend_gated_nax_batch(q_lane, qg_lane,
                    {ks.data() + lane, 1}, {vs.data() + lane, 1}, {pasts.data() + lane, 1}, rows);
                if (!single || count_diff_bits(out_lane, *single) != 0) return false;
            }
        }
    }
    std::puts("PASS DFlash2 NAX SDPA rows, width parity and FP32 tolerance");
    return true;
}

bool check_nax_suite() {
    bool all_ok = true;

    // 1. FP32/SIMT tolerance check and RoPE spike 0-ULP check.
    {
        constexpr int past = 1024;
        auto parts = mx::random::split(mx::random::key(0x27a001u), 4);
        auto k = evaluated_kv(past + 32, parts, 0);
        auto v = evaluated_kv(past + 32, parts, 1);
        auto q2 = mx::astype(
            mx::random::normal({2, heads, dim}, mx::float32, 0.f, 1.f,
                               mx::take(parts, mx::array(2), 0)),
            mx::bfloat16);
        auto qg2 = mx::astype(
            mx::random::normal({2, 2 * query_width}, mx::float32, 0.f, 2.5f,
                               mx::take(parts, mx::array(3), 0)),
            mx::bfloat16);
        mx::eval(q2, qg2);
        const std::array<const mx::array*, 1> ks{&k};
        const std::array<const mx::array*, 1> vs{&v};
        const std::array<int, 1> pasts{past};

        auto nax2 = pair_sdpa::attend_gated_nax_batch(q2, qg2, ks, vs, pasts, 2);
        auto nax1 = pair_sdpa::attend_gated_nax_batch(
            mx::slice(q2, {0, 0, 0}, {1, heads, dim}),
            mx::slice(qg2, {0, 0}, {1, 2 * query_width}), ks, vs, pasts, 1);
        if (!nax2 || !nax1) {
            std::puts("{\"mode\":\"nax_tol\",\"status\":\"unavailable\"}");
            return false;
        }
        auto ref_fp32_2 = fp32_split_gated(q2, qg2, k, v, past, 2);
        auto ref_simt_2 = stock_split_gated(q2, qg2, k, v, past);
        mx::eval(*nax2, *nax1, ref_fp32_2, ref_simt_2);
        const int nf2 = count_non_finite(*nax2);
        const int nf1 = count_non_finite(*nax1);
        const float max_fp32 = mx::max(mx::abs(mx::astype(*nax2, mx::float32) -
                                               mx::astype(ref_fp32_2, mx::float32))).item<float>();
        const float max_simt = mx::max(mx::abs(mx::astype(*nax2, mx::float32) -
                                               mx::astype(ref_simt_2, mx::float32))).item<float>();
        const bool tol_ok = (nf2 == 0) && (nf1 == 0) && (max_fp32 < 0.05f) && (max_simt < 0.05f);
        all_ok &= tol_ok;
        std::printf("{\"mode\":\"nax_tol\",\"past\":%d,\"nf2\":%d,\"nf1\":%d,"
                    "\"max_fp32\":%.6f,\"max_simt\":%.6f,\"ok\":%s}\n",
                    past, nf2, nf1, max_fp32, max_simt, tol_ok ? "true" : "false");

        // Spike query and key concentrate attention on one slot and must match SIMT at 0 ULP.
        constexpr int spike_past = 600;
        constexpr int spike_slot = 513;
        auto ks_buf = mx::zeros({kv_heads, spike_past + 4, dim}, mx::bfloat16);
        auto spike_k = mx::full({kv_heads, 1, dim}, 4.0f, mx::bfloat16);
        ks_buf = mx::slice_update(ks_buf, spike_k, {0, spike_slot, 0}, {kv_heads, spike_slot + 1, dim});
        auto vs_buf = mx::zeros({kv_heads, spike_past + 4, dim}, mx::bfloat16);
        auto spike_v = mx::full({kv_heads, 1, dim}, 1.5f, mx::bfloat16);
        vs_buf = mx::slice_update(vs_buf, spike_v, {0, spike_slot, 0}, {kv_heads, spike_slot + 1, dim});
        auto qs_buf = mx::full({2, heads, dim}, 4.0f, mx::bfloat16);
        auto qgs_buf = mx::full({2, 2 * query_width}, 1.0f, mx::bfloat16);
        mx::eval(ks_buf, vs_buf, qs_buf, qgs_buf);
        const std::array<const mx::array*, 1> sks{&ks_buf};
        const std::array<const mx::array*, 1> svs{&vs_buf};
        const std::array<int, 1> sp{spike_past};
        auto spike_nax = pair_sdpa::attend_gated_nax_batch(qs_buf, qgs_buf, sks, svs, sp, 2);
        auto spike_simt = stock_split_gated(qs_buf, qgs_buf, ks_buf, vs_buf, spike_past);
        mx::eval(*spike_nax, spike_simt);
        const int spike_diff = count_diff_bits(*spike_nax, spike_simt);
        all_ok &= (spike_diff == 0);
        std::printf("{\"mode\":\"nax_spike\",\"diff_bits\":%d}\n", spike_diff);
    }

    // 2. 1-row == 2-row 0-ULP across block boundaries plus tight ROWS=1 capacity boundary.
    {
        constexpr std::array pasts{0, 1, 30, 31, 32, 510, 511, 512, 1022, 1023, 1024, 4094, 4095};
        const int max_past = pasts.back();
        auto parts = mx::random::split(mx::random::key(0x27a002u), 4);
        auto k = evaluated_kv(max_past + 16, parts, 0);
        auto v = evaluated_kv(max_past + 16, parts, 1);
        auto q2 = mx::astype(
            mx::random::normal({2, heads, dim}, mx::float32, 0.f, 1.f,
                               mx::take(parts, mx::array(2), 0)),
            mx::bfloat16);
        auto qg2 = mx::astype(
            mx::random::normal({2, 2 * query_width}, mx::float32, 0.f, 2.5f,
                               mx::take(parts, mx::array(3), 0)),
            mx::bfloat16);
        auto q0 = mx::slice(q2, {0, 0, 0}, {1, heads, dim});
        auto q1 = mx::slice(q2, {1, 0, 0}, {2, heads, dim});
        auto qg0 = mx::slice(qg2, {0, 0}, {1, 2 * query_width});
        auto qg1 = mx::slice(qg2, {1, 0}, {2, 2 * query_width});
        mx::eval(q2, qg2, q0, q1, qg0, qg1);

        const std::array<const mx::array*, 1> ks{&k};
        const std::array<const mx::array*, 1> vs{&v};
        int total_diff = 0;
        int tight_diff = 0;
        for (int past : pasts) {
            const std::array<int, 1> p0{past};
            const std::array<int, 1> p1{past + 1};
            auto out2 = pair_sdpa::attend_gated_nax_batch(q2, qg2, ks, vs, p0, 2);
            auto r0 = pair_sdpa::attend_gated_nax_batch(q0, qg0, ks, vs, p0, 1);
            auto r1 = pair_sdpa::attend_gated_nax_batch(q1, qg1, ks, vs, p1, 1);
            if (!out2 || !r0 || !r1) {
                std::printf("{\"mode\":\"nax_1v2\",\"past\":%d,\"status\":\"nullopt\"}\n", past);
                return false;
            }
            auto cat = mx::concatenate({*r0, *r1}, 0);
            mx::eval(*out2, cat);
            total_diff += count_diff_bits(*out2, cat);

            // Exact capacity boundary k.shape(1) == past + 1 must stay on NAX for ROWS=1.
            auto kt = mx::contiguous(mx::slice(k, {0, 0, 0}, {kv_heads, past + 1, dim}));
            auto vt = mx::contiguous(mx::slice(v, {0, 0, 0}, {kv_heads, past + 1, dim}));
            mx::eval(kt, vt);
            if (!pair_sdpa::supports_nax_kv(kt, vt, past, 1) ||
                pair_sdpa::supports_nax_kv(kt, vt, past, 2)) {
                std::printf("{\"mode\":\"nax_tight_guard\",\"past\":%d,\"ok\":false}\n", past);
                return false;
            }
            const std::array<const mx::array*, 1> tks{&kt};
            const std::array<const mx::array*, 1> tvs{&vt};
            auto tight_r0 = pair_sdpa::attend_gated_nax_batch(q0, qg0, tks, tvs, p0, 1);
            if (!tight_r0) {
                std::printf("{\"mode\":\"nax_tight\",\"past\":%d,\"status\":\"nullopt\"}\n", past);
                return false;
            }
            mx::eval(*tight_r0);
            tight_diff += count_diff_bits(*r0, *tight_r0);
        }
        all_ok &= (total_diff == 0) && (tight_diff == 0);
        std::printf("{\"mode\":\"nax_1v2\",\"cases\":%zu,\"diff_bits\":%d,\"tight_diff_bits\":%d}\n",
                    pasts.size(), total_diff, tight_diff);
    }

    // 3. Ragged W=4 == W=1 0-ULP with heterogeneous capacities and strides for rows in {1, 2}.
    {
        constexpr std::array ragged_pasts{31, 512, 1025, 4095};
        auto parts = mx::random::split(mx::random::key(0x27a003u), 10);
        std::vector<mx::array> rks, rvs;
        for (int s = 0; s < 4; ++s) {
            const int cap = ragged_pasts[s] + 2 + s * 17;
            rks.push_back(evaluated_kv(cap, parts, 2 * s));
            rvs.push_back(evaluated_kv(cap, parts, 2 * s + 1));
        }
        std::array<const mx::array*, 4> rkp{&rks[0], &rks[1], &rks[2], &rks[3]};
        std::array<const mx::array*, 4> rvp{&rvs[0], &rvs[1], &rvs[2], &rvs[3]};
        for (int rows : {1, 2}) {
            auto rq = mx::astype(
                mx::random::normal({4 * rows, heads, dim}, mx::float32, 0.f, 1.f,
                                   mx::take(parts, mx::array(8), 0)),
                mx::bfloat16);
            auto rqg = mx::astype(
                mx::random::normal({4 * rows, 2 * query_width}, mx::float32, 0.f, 2.5f,
                                   mx::take(parts, mx::array(9), 0)),
                mx::bfloat16);
            mx::eval(rq, rqg);
            auto w4 = pair_sdpa::attend_gated_nax_batch(rq, rqg, rkp, rvp, ragged_pasts, rows);
            if (!w4) {
                std::printf("{\"mode\":\"nax_ragged\",\"rows\":%d,\"status\":\"nullopt\"}\n", rows);
                return false;
            }
            std::vector<mx::array> w1s;
            for (int s = 0; s < 4; ++s) {
                const std::array<const mx::array*, 1> sk{&rks[s]};
                const std::array<const mx::array*, 1> sv{&rvs[s]};
                const std::array<int, 1> sp{ragged_pasts[s]};
                auto one = pair_sdpa::attend_gated_nax_batch(
                    mx::slice(rq, {s * rows, 0, 0}, {(s + 1) * rows, heads, dim}),
                    mx::slice(rqg, {s * rows, 0}, {(s + 1) * rows, 2 * query_width}),
                    sk, sv, sp, rows);
                if (!one) {
                    return false;
                }
                w1s.push_back(*one);
            }
            auto cat = mx::concatenate(std::move(w1s), 0);
            mx::eval(*w4, cat);
            const int diff = count_diff_bits(*w4, cat);
            all_ok &= (diff == 0);
            std::printf("{\"mode\":\"nax_ragged\",\"rows\":%d,\"diff_bits\":%d}\n", rows, diff);
        }
    }

    // 4. NaN poisoning in uninitialized tail slots >= past + rows.
    {
        auto parts = mx::random::split(mx::random::key(0x27a004u), 4);
        constexpr int cap = 600;
        auto clean_k = evaluated_kv(cap, parts, 0);
        auto clean_v = evaluated_kv(cap, parts, 1);
        auto q8 = mx::astype(
            mx::random::normal({8, heads, dim}, mx::float32, 0.f, 1.f,
                               mx::take(parts, mx::array(2), 0)),
            mx::bfloat16);
        auto qg8 = mx::astype(
            mx::random::normal({8, 2 * query_width}, mx::float32, 0.f, 2.5f,
                               mx::take(parts, mx::array(3), 0)),
            mx::bfloat16);
        mx::eval(q8, qg8);
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        int total_nf = 0;
        int total_diff = 0;
        for (int past : {0, 1, 30, 31, 32, 511, 512}) {
            for (int rows : {1, 2, 8}) {
                const int end = past + rows;
                auto nan_tail = mx::full({kv_heads, cap - end, dim}, qnan, mx::bfloat16);
                auto pk = mx::slice_update(clean_k, nan_tail, {0, end, 0}, {kv_heads, cap, dim});
                auto pv = mx::slice_update(clean_v, nan_tail, {0, end, 0}, {kv_heads, cap, dim});
                mx::eval(pk, pv);
                auto q_in = mx::slice(q8, {0, 0, 0}, {rows, heads, dim});
                auto qg_in = mx::slice(qg8, {0, 0}, {rows, 2 * query_width});
                const std::array<const mx::array*, 1> cks{&clean_k}, cvs{&clean_v};
                const std::array<const mx::array*, 1> pks{&pk}, pvs{&pv};
                const std::array<int, 1> p{past};
                auto out_clean = pair_sdpa::attend_gated_nax_batch(q_in, qg_in, cks, cvs, p, rows);
                auto out_poison = pair_sdpa::attend_gated_nax_batch(q_in, qg_in, pks, pvs, p, rows);
                if (!out_clean || !out_poison) {
                    return false;
                }
                mx::eval(*out_clean, *out_poison);
                total_nf += count_non_finite(*out_poison);
                total_diff += count_diff_bits(*out_clean, *out_poison);
            }
        }
        all_ok &= (total_nf == 0) && (total_diff == 0);
        std::printf("{\"mode\":\"nax_nan_poison\",\"non_finite\":%d,\"diff_bits\":%d}\n",
                    total_nf, total_diff);
    }

    // 5. Plan::EXACT keeps nax_calls at zero while c_verify_nax_sdpa increments nax_calls[width * rows].
    {
        auto parts = mx::random::split(mx::random::key(0x27a005u), 4);
        auto k = evaluated_kv(1056, parts, 0);
        auto v = evaluated_kv(1056, parts, 1);
        auto q8 = mx::astype(
            mx::random::normal({8, heads, dim}, mx::float32, 0.f, 1.f,
                               mx::take(parts, mx::array(2), 0)),
            mx::bfloat16);
        auto qg8 = mx::astype(
            mx::random::normal({8, 2 * query_width}, mx::float32, 0.f, 2.5f,
                               mx::take(parts, mx::array(3), 0)),
            mx::bfloat16);
        mx::eval(q8, qg8);
        std::array<const mx::array*, 4> ks{&k, &k, &k, &k};
        std::array<const mx::array*, 4> vs{&v, &v, &v, &v};
        std::array<int, 4> pasts{1024, 1024, 1024, 1024};

        bool routing_ok = true;
        {
            vf::precision::Context ctx;
            ctx.plan = vf::precision::exact;
            ctx.phase = vf::precision::Phase::decode;
            vf::precision::Scope scope(ctx);
            const auto before = pair_sdpa::nax_calls;
            auto out = pair_sdpa::attend_gated_batch(
                mx::slice(q8, {0, 0, 0}, {2, heads, dim}),
                mx::slice(qg8, {0, 0}, {2, 2 * query_width}),
                {ks.data(), 1}, {vs.data(), 1}, {pasts.data(), 1});
            routing_ok &= out.has_value() && (pair_sdpa::nax_calls == before);
        }
        {
            vf::precision::Context ctx;
            ctx.plan = vf::precision::c_verify_nax_sdpa;
            ctx.phase = vf::precision::Phase::prefill;
            vf::precision::Scope scope(ctx);
            const auto before = pair_sdpa::nax_calls;
            auto out = pair_sdpa::attend_gated_batch(
                mx::slice(q8, {0, 0, 0}, {2, heads, dim}),
                mx::slice(qg8, {0, 0}, {2, 2 * query_width}),
                {ks.data(), 1}, {vs.data(), 1}, {pasts.data(), 1});
            routing_ok &= out.has_value() && (pair_sdpa::nax_calls == before);
        }
        {
            vf::precision::Context ctx;
            ctx.plan = vf::precision::c_verify_nax_sdpa;
            ctx.phase = vf::precision::Phase::decode;
            vf::precision::Scope scope(ctx);
            for (int w = 1; w <= 4; ++w) {
                const uint64_t b2 = pair_sdpa::nax_calls[static_cast<size_t>(2 * w)];
                auto out2 = pair_sdpa::attend_gated_batch(
                    mx::slice(q8, {0, 0, 0}, {2 * w, heads, dim}),
                    mx::slice(qg8, {0, 0}, {2 * w, 2 * query_width}),
                    {ks.data(), static_cast<size_t>(w)},
                    {vs.data(), static_cast<size_t>(w)},
                    {pasts.data(), static_cast<size_t>(w)});
                routing_ok &= out2.has_value() &&
                              (pair_sdpa::nax_calls[static_cast<size_t>(2 * w)] == b2 + 1);

                const uint64_t b1 = pair_sdpa::nax_calls[static_cast<size_t>(w)];
                auto out1 = pair_sdpa::attend_gated_nax_batch(
                    mx::slice(q8, {0, 0, 0}, {w, heads, dim}),
                    mx::slice(qg8, {0, 0}, {w, 2 * query_width}),
                    {ks.data(), static_cast<size_t>(w)},
                    {vs.data(), static_cast<size_t>(w)},
                    {pasts.data(), static_cast<size_t>(w)}, 1);
                routing_ok &= out1.has_value() &&
                              (pair_sdpa::nax_calls[static_cast<size_t>(w)] == b1 + 1);
            }
        }
        all_ok &= routing_ok;
        std::printf("{\"mode\":\"nax_routing\",\"ok\":%s}\n", routing_ok ? "true" : "false");
    }

    return all_ok;
}
} // namespace

int main(int argc, char** argv) {
    const std::string_view mode = argc == 2 ? argv[1] : "";
    if (argc > 2 || (argc == 2 && mode != "--compact" && mode != "--full")) {
        return 2;
    }
    uint64_t memory = 0;
    size_t size = sizeof(memory);
    const bool large_host = sysctlbyname("hw.memsize", &memory, &size, nullptr, 0) == 0 &&
                            memory >= (uint64_t{48} << 30);
    const bool full = mode == "--full" || (mode != "--compact" && large_host);
    std::printf("{\"coverage\":\"%s\"}\n", full ? "full" : "compact");
    mx::set_default_device(mx::Device::gpu);
    mx::set_cache_limit(0);
    const auto& info = mx::device_info();
    const auto arch_it = info.find("architecture");
    const std::string arch = arch_it != info.end() ? std::get<std::string>(arch_it->second) : "unknown";
    std::printf("{\"architecture\":\"%s\"}\n", arch.c_str());

    const bool available = pair_sdpa::available();
    std::printf("{\"available\":%s}\n", available ? "true" : "false");
    if (!available) {
        return 1;
    }
    for (const char tail : {'p', 'g'}) {
        for (const int keys : {512, 1024, 2048, 4095, 4096, 4097, 8192, 16384, 32768, 65536, 131072}) {
            if (pair_sdpa::stock_plan_blocks(keys, tail) != (keys < 4096 ? 32 : 64)) {
                return 1;
            }
        }
    }
    const bool w1_ok = check_w1(full);
    mx::synchronize();
    mx::clear_cache();
    const bool multi_ok = check_multi_stream(full);
    const bool nax_avail = pair_sdpa::nax_available();
    const bool nax_ok = !nax_avail || (check_nax_suite() && check_nax_dflash_rows());
    const bool all_ok = w1_ok && multi_ok && nax_ok;
    std::printf("{\"status\":\"%s\",\"kernel_calls\":%llu,\"batch_calls\":%llu,\"lanes\":%llu,\"nax_available\":%s}\n",
                all_ok ? "equal" : "different",
                static_cast<unsigned long long>(pair_sdpa::counts.calls),
                static_cast<unsigned long long>(pair_sdpa::counts.batch_calls),
                static_cast<unsigned long long>(pair_sdpa::counts.lanes),
                nax_avail ? "true" : "false");
    return all_ok ? 0 : 1;
}
