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
#include <cstdio>
#include <cstdlib>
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
    const bool all_ok = w1_ok && multi_ok;
    std::printf("{\"status\":\"%s\",\"kernel_calls\":%llu,\"batch_calls\":%llu,\"lanes\":%llu}\n",
                all_ok ? "equal" : "different",
                static_cast<unsigned long long>(pair_sdpa::counts.calls),
                static_cast<unsigned long long>(pair_sdpa::counts.batch_calls),
                static_cast<unsigned long long>(pair_sdpa::counts.lanes));
    return all_ok ? 0 : 1;
}
