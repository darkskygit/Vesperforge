// Standalone Apple silicon build (set MLX_ROOT to the pinned MLX SDK).
// clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native -isystem "$MLX_ROOT/include" \
//   -isystem "$MLX_ROOT/include/metal_cpp" tests/native_bailing_mla_decode.cpp \
//   -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o /tmp/native_bailing_mla_decode
// /tmp/native_bailing_mla_decode
// /tmp/native_bailing_mla_decode --bench bf16 204800 2

#include "bailing_mla.hpp"
#include "bailing_mla_decode.hpp"

#include <sys/resource.h>
#include <sys/sysctl.h>

#include <array>
#include <chrono>
#include <cstdio>
#include <optional>
#include <random>
#include <string_view>

namespace {

using namespace vf::bailing;

constexpr int latent = 512;
constexpr int rope = 64;
constexpr int page_rows = 4096;
constexpr float mib = 1024.0f * 1024.0f;
const float scale = 1.0f / std::sqrt(192.0f);

void check(bool ok, const std::string& message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

Array random_array(const mx::Shape& shape, std::mt19937& rng, float amplitude = 0.25f) {
    size_t count = 1;
    for (int d : shape) {
        count *= static_cast<size_t>(d);
    }
    std::vector<float> values(count);
    std::uniform_real_distribution<float> dist(-amplitude, amplitude);
    for (float& value : values) {
        value = dist(rng);
    }
    return Array(values.data(), shape, mx::float32);
}

PagedLatentKvPool make_pool(int rows, int capacity, LatentKvMode mode, std::mt19937& rng) {
    PagedLatentKvPool pool(latent, rope, capacity, rows, mode);
    for (int start = 0; start < rows; start += capacity) {
        const int count = std::min(capacity, rows - start);
        pool.append(random_array({count, latent}, rng), random_array({count, rope}, rng));
        std::vector<Array> roots;
        pool.retain_append_roots(start, roots);
        mx::eval(roots);
    }
    return pool;
}

Array query_slice(const Array& x, int start, int count) {
    return mx::slice(x, {0, start, 0}, {x.shape(0), start + count, x.shape(2)});
}

bool bits_equal(const Array& a, const Array& b) {
    return mx::array_equal(mx::view(mx::contiguous(a), mx::uint32),
                           mx::view(mx::contiguous(b), mx::uint32)).item<bool>();
}

const char* mode_name(LatentKvMode mode) {
    return mode == LatentKvMode::bf16 ? "bf16" : "q8_0";
}

void test_causal_rows(LatentKvMode mode, int capacity, int heads, const std::vector<int>& positions,
                      std::mt19937& rng) {
    constexpr int max_queries = 8;
    const int length = positions.back() + max_queries;
    auto pool = make_pool(length, capacity, mode, rng);
    // Keep queries strided to exercise the same transpose as the caller.
    auto qa = mx::transpose(random_array({max_queries, heads, latent}, rng, 1.0f), {1, 0, 2});
    auto qp = mx::transpose(random_array({max_queries, heads, rope}, rng, 1.0f), {1, 0, 2});
    for (int pos : positions) {
        std::vector<Array> single;
        for (int q = 0; q < max_queries; ++q) {
            auto prefix = pool;
            prefix.truncate(pos + q + 1);
            single.push_back(mla_decode_paged_2pass(query_slice(qa, q, 1),
                                                  query_slice(qp, q, 1), prefix, pos + q, scale));
        }
        auto expected = mx::concatenate(single, 1);
        mx::eval(expected);
        for (int width : {2, 3, 4, 5, 6, 7, 8}) {
            auto actual = mla_decode_paged_2pass(query_slice(qa, 0, width),
                                               query_slice(qp, 0, width), pool, pos, scale);
            check(bits_equal(actual, query_slice(expected, 0, width)),
                  std::string(mode_name(mode)) + " row mismatch at " + std::to_string(pos) +
                  " width " + std::to_string(width) + " page rows " + std::to_string(capacity));
        }
    }
    std::printf("PASS %s causal bit equality heads=%d page_rows=%d positions=%zu widths=2..8\n",
                mode_name(mode), heads, capacity, positions.size());
}

void test_independent_lanes(LatentKvMode mode, std::mt19937& rng) {
    constexpr int heads = 32;
    constexpr int lanes = 4;
    constexpr int capacity = 256;
    auto shared = make_pool(4095 + lanes, capacity, mode, rng);
    shared.truncate(4095);
    std::vector<Array> together, single;
    for (int lane = 0; lane < lanes; ++lane) {
        auto pool = shared;
        const int width = lane + 1;
        pool.append(random_array({width, latent}, rng), random_array({width, rope}, rng));
        auto qa = random_array({heads, width, latent}, rng, 1.0f);
        auto qp = random_array({heads, width, rope}, rng, 1.0f);
        together.push_back(mla_decode_paged_2pass(qa, qp, pool, shared.length(), scale));
        std::vector<Array> rows;
        for (int q = 0; q < width; ++q) {
            auto prefix = pool;
            prefix.truncate(shared.length() + q + 1);
            rows.push_back(mla_decode_paged_2pass(query_slice(qa, q, 1), query_slice(qp, q, 1),
                                                prefix, shared.length() + q, scale));
        }
        auto expected = mx::concatenate(rows, 1);
        mx::eval(expected);
        single.push_back(std::move(expected));
    }
    mx::eval(together);
    for (int lane = 0; lane < lanes; ++lane) {
        check(bits_equal(together[lane], single[lane]), "independent paged MLA lane mismatch");
    }
    std::printf("PASS %s four independent lanes match singleton evaluation\n", mode_name(mode));
}

void test_reference(LatentKvMode mode, int heads, std::mt19937& rng) {
    constexpr int rows = 10007;
    constexpr int width = 8;
    const auto pool = make_pool(rows, page_rows, mode, rng);
    auto qa = random_array({heads, width, latent}, rng, 1.0f);
    auto qp = random_array({heads, width, rope}, rng, 1.0f);
    const auto identity = mx::broadcast_to(mx::expand_dims(mx::eye(latent, mx::float32), 0),
                                          {heads, latent, latent});
    auto reference = mla_attention_absorbed(
        mx::transpose(qa, {1, 0, 2}), mx::transpose(qp, {1, 0, 2}), pool,
        mx::ones({width, heads}, mx::float32), identity, identity, rows - width, scale, true);
    reference = mx::transpose(mx::reshape(mx::astype(reference, mx::float32),
                                         {width, heads, latent}), {1, 0, 2});
    const auto actual = mla_decode_paged_2pass(qa, qp, pool, rows - width, scale);
    check(mx::all(mx::isfinite(actual)).item<bool>(), "nonfinite paged MLA result");
    const float diff = mx::max(mx::abs(reference - actual)).item<float>();
    check(diff < 1e-4f, "absorbed MLA reference difference " + std::to_string(diff));
    std::printf("PASS %s reference heads=%d rows=%d max_abs_diff=%.8g\n",
                mode_name(mode), heads, rows, diff);
}

void test_q8_single_buffer_dequant(std::mt19937& rng) {
    constexpr int rows = 530;
    constexpr int capacity = 256;
    PagedLatentKvPool pool(latent, rope, capacity, rows, LatentKvMode::q8_0);
    std::vector<Array> ref_c, ref_pe;
    for (int start = 0; start < rows; start += capacity) {
        const int count = std::min(capacity, rows - start);
        Array c_in = mx::astype(random_array({count, latent}, rng, 1.0f), mx::bfloat16);
        Array pe_in = mx::astype(random_array({count, rope}, rng, 1.0f), mx::bfloat16);
        auto [q8, sc] = quantize_latent_c_kv_q8(c_in);
        ref_c.push_back(dequantize_latent_c_kv_q8(q8, sc));
        ref_pe.push_back(pe_in);
        pool.append(c_in, pe_in);
        std::vector<Array> roots;
        pool.retain_append_roots(start, roots);
        mx::eval(roots);
    }
    check(pool.q8_row_bytes() == 672, "unexpected Q8_0 packed row stride");
    for (size_t p = 0; p < pool.page_count(); ++p) {
        const int valid = pool.page_valid_rows(p, rows);
        Array packed = pool.read_page_q8_packed(p, valid);
        check(packed.ndim() == 2 && packed.shape(0) == valid && packed.shape(1) == 672 &&
                  packed.dtype() == mx::uint8,
              "unexpected Q8_0 packed page shape or dtype");
        auto [got_c, got_pe] = pool.read_page(p, valid);
        check(mx::array_equal(got_c, ref_c[p]).item<bool>(), "Q8_0 packed c_kv dequant mismatch");
        check(mx::array_equal(got_pe, ref_pe[p]).item<bool>(), "Q8_0 packed k_pe mismatch");
    }
    std::puts("PASS q8_0 single-buffer packed page exact dequantization parity");
}

void test_nan_poisoned_tail_boundaries(LatentKvMode mode, std::mt19937& rng) {
    // Poison the Metal allocator pool with NaNs before allocating KV pages and partials.
    {
        std::vector<Array> poison;
        for (int i = 0; i < 8; ++i) {
            poison.push_back(mx::full({1024, 576}, std::numeric_limits<float>::quiet_NaN(), mx::float32));
        }
        mx::eval(poison);
        mx::synchronize();
    }
    // Exercise BK=16, BK=32, block_rows=1024, page, and 22-page batch transitions
    // with distinct non-aliased pages across 1, 2, 17, and 49 pages.
    constexpr int heads = 32;
    constexpr int cap = 256;
    const std::vector<int> page_counts = {1, 2, 17, 49};
    for (int np : page_counts) {
        const int length = np * cap;
        auto pool = make_pool(length, cap, mode, rng);
        auto qa = random_array({heads, 8, latent}, rng, 1.0f);
        auto qp = random_array({heads, 8, rope}, rng, 1.0f);
        std::vector<int> positions;
        for (int p : {0, 15, 31, 63, cap - 1, length - 8, length - 2}) {
            if (p >= 0 && p + 8 <= length) {
                positions.push_back(p);
            }
        }
        for (int pos : positions) {
            std::vector<Array> single;
            for (int q = 0; q < 8; ++q) {
                auto prefix = pool;
                prefix.truncate(pos + q + 1);
                single.push_back(mla_decode_paged_2pass(query_slice(qa, q, 1),
                                                        query_slice(qp, q, 1), prefix, pos + q, scale));
            }
            auto expected = mx::concatenate(single, 1);
            mx::eval(expected);
            check(mx::all(mx::isfinite(expected)).item<bool>(), "nonfinite singleton MLA output");
            for (int width : {1, 2, 4, 8}) {
                auto actual = mla_decode_paged_2pass(query_slice(qa, 0, width),
                                                     query_slice(qp, 0, width), pool, pos, scale);
                mx::eval(actual);
                check(mx::all(mx::isfinite(actual)).item<bool>(), "nonfinite batched MLA output");
                check(bits_equal(actual, query_slice(expected, 0, width)),
                      std::string(mode_name(mode)) + " NaN-pool boundary mismatch pages=" +
                          std::to_string(np) + " pos=" + std::to_string(pos) +
                          " width=" + std::to_string(width));
            }
        }
    }
    std::printf("PASS %s NaN-poisoned pool and 1/2/17/49-page causal boundaries 0-ULP\n",
                mode_name(mode));
}

uint64_t swap_bytes() {
    struct xsw_usage usage {};
    size_t size = sizeof(usage);
    check(sysctlbyname("vm.swapusage", &usage, &size, nullptr, 0) == 0, "cannot read vm.swapusage");
    return usage.xsu_used;
}

template <class Fn>
double time_ms(Fn&& fn, int repeats) {
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeats; ++i) {
        mx::eval(fn());
        mx::synchronize();
    }
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() /
        repeats;
}

void benchmark(LatentKvMode mode, int rows, int width, std::mt19937& rng) {
    constexpr int heads = 32;
    constexpr int projected = 128;
    const auto swap_start = swap_bytes();
    const auto pool = make_pool(rows, page_rows, mode, rng);
    auto qn = random_array({width, heads, projected}, rng, 1.0f);
    auto qp = random_array({width, heads, rope}, rng, 1.0f);
    auto uk = random_array({heads, projected, latent}, rng, 0.08f);
    auto uv = random_array({heads, projected, latent}, rng, 0.08f);
    auto gate = mx::ones({width, heads}, mx::float32);
    mx::eval({qn, qp, uk, uv, gate});
    mx::synchronize();
    mx::clear_cache();

    const auto stock = [&] {
        return mla_attention_absorbed(qn, qp, pool, gate, uk, uv, rows - width, scale, true);
    };
    const auto fused = [&](bool nax) {
        auto qa = row_exact_matmul(mx::transpose(qn, {1, 0, 2}), uk, width > 1);
        auto o = mla_decode_detail::run(qa, mx::transpose(qp, {1, 0, 2}), pool, rows - width, scale, nax);
        o = o * mx::expand_dims(mx::transpose(gate), -1);
        auto y = row_exact_matmul(o, mx::transpose(uv, {0, 2, 1}), width > 1);
        return mx::astype(mx::reshape(mx::transpose(y, {1, 0, 2}), {width, heads * projected}),
                          mx::bfloat16);
    };

    const auto baseline = [&] { return fused(false); };
    const auto candidate = [&] { return fused(mx::metal::is_nax_available()); };
    // Compile each graph and bring the GPU to a steady state before sampling.
    const auto warm = [](const auto& fn) {
        const double initial = time_ms(fn, 8);
        const int repeats = std::clamp(static_cast<int>(100.0 / std::max(0.1, initial)), 8, 800);
        return time_ms(fn, repeats);
    };
    const std::array controls{warm(stock), warm(baseline), warm(candidate)};
    const auto sample = [](auto&& fn, double estimate) {
        mx::clear_cache();
        time_ms(fn, 5);
        const int repeats = std::clamp(static_cast<int>(250.0 / std::max(0.1, estimate)), 4, 800);
        return time_ms(fn, repeats);
    };
    std::array<double, 4> stock_ms, baseline_ms, candidate_ms;
    for (size_t i = 0; i < stock_ms.size(); i += 2) {
        stock_ms[i] = sample(stock, controls[0]);
        baseline_ms[i] = sample(baseline, controls[1]);
        candidate_ms[i] = sample(candidate, controls[2]);
        candidate_ms[i + 1] = sample(candidate, controls[2]);
        baseline_ms[i + 1] = sample(baseline, controls[1]);
        stock_ms[i + 1] = sample(stock, controls[0]);
    }
    const double aa = stock_ms.back() / stock_ms.front();
    const auto median = [](auto& samples) {
        std::sort(samples.begin(), samples.end());
        return (samples[1] + samples[2]) / 2;
    };
    const double a = median(stock_ms);
    const double b = median(baseline_ms);
    const double c = median(candidate_ms);
    const double kv_bytes = double(rows) * (mode == LatentKvMode::bf16 ? 1152 : 672);
    struct rusage usage {};
    check(getrusage(RUSAGE_SELF, &usage) == 0, "cannot read peak RSS");
    const double swap_delta = (double(swap_bytes()) - double(swap_start)) / mib;
    std::printf("%s rows=%d seq_q=%d stock_ms=%.3f baseline_ms=%.3f candidate_ms=%.3f "
                "vs_stock=%.3fx vs_baseline=%.3fx stock_GB/s=%.2f baseline_GB/s=%.2f candidate_GB/s=%.2f "
                "peak_rss_MiB=%.2f swap_delta_MiB=%.3f stock_A/A=%.3fx\n",
                mode_name(mode), rows, width, a, b, c, a / c, b / c, kv_bytes / (1e6 * a),
                kv_bytes / (1e6 * b), kv_bytes / (1e6 * c), usage.ru_maxrss / mib, swap_delta, aa);
    check(swap_delta == 0.0, "swap changed during benchmark");
}

void test_mla_kv_prep_fused_0ulp_and_guards() {
    struct ScopedEnv {
        const char* name;
        bool had = false;
        std::string old_val;
        ScopedEnv(const char* n, const char* v) : name(n) {
            if (const char* cur = std::getenv(name)) {
                had = true;
                old_val = cur;
            }
            if (v) setenv(name, v, 1);
            else unsetenv(name);
        }
        ~ScopedEnv() {
            if (had) setenv(name, old_val.c_str(), 1);
            else unsetenv(name);
        }
    };
    struct ScopedDev {
        mx::Device prev;
        explicit ScopedDev(mx::Device d) : prev(mx::default_device()) { mx::set_default_device(d); }
        ~ScopedDev() { mx::set_default_device(prev); }
    };

    auto memcmp_eq = [](const Array& a, const Array& b) {
        if (a.shape() != b.shape() || a.dtype() != b.dtype()) return false;
        const auto ac = mx::contiguous(a);
        const auto bc = mx::contiguous(b);
        mx::eval(ac, bc);
        mx::synchronize();
        return std::memcmp(ac.data<uint8_t>(), bc.data<uint8_t>(), ac.nbytes()) == 0;
    };

    BailingV3Config cfg{};
    cfg.kv_lora_rank = 512;
    cfg.qk_rope_dim = 64;
    cfg.rms_norm_eps = 1e-6f;
    cfg.rope_theta = 10000.0f;
    cfg.yarn_factor = 1.0f;
    const int total_d = cfg.kv_lora_rank + cfg.qk_rope_dim;

    auto stock_ref = [&](const Array& kv_a, const Array& w, int start_pos) -> std::pair<Array, Array> {
        const int T = kv_a.shape(0);
        Array c_kv = rms_norm(mx::slice(kv_a, {0, 0}, {T, cfg.kv_lora_rank}), w, cfg.rms_norm_eps);
        Array k_pe = apply_interleaved_yarn_rope(
            mx::slice(kv_a, {0, cfg.kv_lora_rank}, {T, total_d}), start_pos, cfg);
        return {std::move(c_kv), std::move(k_pe)};
    };

    // 1. 0-ULP parity on odd rows (1, 7, 17) with positive weights, -0.0, and qNaN.
    std::vector<float> w_host(static_cast<size_t>(cfg.kv_lora_rank));
    for (int i = 0; i < cfg.kv_lora_rank; ++i) {
        w_host[static_cast<size_t>(i)] = 0.75f + 0.002f * static_cast<float>(i % 128);
    }
    const Array w = mx::astype(Array(w_host.data(), {cfg.kv_lora_rank}, mx::float32), mx::bfloat16);
    mx::eval(w);

    {
        ScopedEnv en("VESPERFORGE_BAILING_FUSED_MLA_KV_PREP", "1");
        for (int T : {1, 7, 17}) {
            std::vector<float> kv_host(static_cast<size_t>(T * total_d));
            for (size_t i = 0; i < kv_host.size(); ++i) {
                kv_host[i] = static_cast<float>(static_cast<int>(i % 37) - 18) * 0.15f;
            }
            // Keep -0.0 on finite row 0 and place qNaN on row 1 (when T > 1) so row 0 RMS is finite.
            kv_host[0] = -0.0f;
            kv_host[static_cast<size_t>(cfg.kv_lora_rank)] = -0.0f;
            if (T > 1) {
                const size_t row1 = static_cast<size_t>(total_d);
                kv_host[row1 + 1u] = std::numeric_limits<float>::quiet_NaN();
                kv_host[row1 + static_cast<size_t>(cfg.kv_lora_rank) + 1u] =
                    std::numeric_limits<float>::quiet_NaN();
            }
            kv_host[kv_host.size() - 1] = -0.0f;
            const Array kv_a = mx::astype(Array(kv_host.data(), {T, total_d}, mx::float32), mx::bfloat16);
            mx::eval(kv_a);

            const uint64_t h0 = bailing_mla_kv_prep_dispatch_count();
            auto [c_got, k_got] = mla_kv_prep_fused(kv_a, w, 137, cfg);
            auto [c_ref, k_ref] = stock_ref(kv_a, w, 137);
            check(bailing_mla_kv_prep_dispatch_count() == h0 + 1u, "mla_kv_prep env=1 hit");
            check(memcmp_eq(c_got, c_ref), "mla_kv_prep c_kv 0-ULP");
            check(memcmp_eq(k_got, k_ref), "mla_kv_prep k_pe 0-ULP");
            const Array c_contig = mx::contiguous(c_got);
            mx::eval(c_contig);
            mx::synchronize();
            const uint16_t neg_zero_bits =
                *reinterpret_cast<const uint16_t*>(c_contig.data<mx::bfloat16_t>());
            check(neg_zero_bits == 0x8000u, "mla_kv_prep c_kv preserves -0.0 sign bit");
        }
    }

    // 2. env=0 negative, 3. True lazy transpose negative, 4. Direct CPU negative.
    const Array kv_contig = mx::astype(
        mx::random::normal({7, total_d}, mx::float32, mx::random::key(8801)), mx::bfloat16);
    const Array kv_base = mx::astype(
        mx::random::normal({total_d, 7}, mx::float32, mx::random::key(8802)), mx::bfloat16);
    mx::eval(kv_contig, kv_base);
    mx::synchronize();

    {
        ScopedEnv dis("VESPERFORGE_BAILING_FUSED_MLA_KV_PREP", "0");
        const uint64_t h0 = bailing_mla_kv_prep_dispatch_count();
        auto [c_out, k_out] = mla_kv_prep_fused(kv_contig, w, 41, cfg);
        auto [c_ref, k_ref] = stock_ref(kv_contig, w, 41);
        check(bailing_mla_kv_prep_dispatch_count() == h0, "mla_kv_prep env=0 zero hits");
        check(memcmp_eq(c_out, c_ref) && memcmp_eq(k_out, k_ref), "mla_kv_prep env=0 0-ULP");
    }
    {
        ScopedEnv en("VESPERFORGE_BAILING_FUSED_MLA_KV_PREP", "1");
        const uint64_t h_pos = bailing_mla_kv_prep_dispatch_count();
        auto [c_pos, k_pos] = mla_kv_prep_fused(kv_contig, w, 41, cfg);
        mx::eval(c_pos, k_pos);
        check(bailing_mla_kv_prep_dispatch_count() == h_pos + 1u, "mla_kv_prep contig hit");

        const Array kv_lazy_t = mx::transpose(kv_base, {1, 0});
        check(kv_lazy_t.status() == Array::unscheduled, "mla_kv_prep lazy_t unscheduled");
        const uint64_t h_neg = bailing_mla_kv_prep_dispatch_count();
        auto [c_neg, k_neg] = mla_kv_prep_fused(kv_lazy_t, w, 41, cfg);
        auto [c_ref, k_ref] = stock_ref(mx::contiguous(mx::transpose(kv_base, {1, 0})), w, 41);
        check(bailing_mla_kv_prep_dispatch_count() == h_neg, "mla_kv_prep lazy_t zero hits");
        check(memcmp_eq(c_neg, c_ref) && memcmp_eq(k_neg, k_ref), "mla_kv_prep lazy_t 0-ULP");
    }
    {
        ScopedEnv en("VESPERFORGE_BAILING_FUSED_MLA_KV_PREP", "1");
        ScopedDev cpu(mx::Device::cpu);
        const uint64_t h0 = bailing_mla_kv_prep_dispatch_count();
        auto [c_cpu, k_cpu] = mla_kv_prep_fused(kv_contig, w, 41, cfg);
        auto [c_ref, k_ref] = stock_ref(kv_contig, w, 41);
        check(bailing_mla_kv_prep_dispatch_count() == h0, "mla_kv_prep cpu zero hits");
        check(memcmp_eq(c_cpu, c_ref) && memcmp_eq(k_cpu, k_ref), "mla_kv_prep cpu 0-ULP");
    }
    std::puts("PASS mla_kv_prep_fused 0-ULP and guards");
}

void test_mla_packed_qkv_0ulp_and_vram_parity() {
    struct ScopedEnv {
        const char* name;
        bool had = false;
        std::string old_val;
        ScopedEnv(const char* n, const char* v) : name(n) {
            if (const char* cur = std::getenv(name)) {
                had = true;
                old_val = cur;
            }
            if (v) setenv(name, v, 1);
            else unsetenv(name);
        }
        ~ScopedEnv() {
            if (had) setenv(name, old_val.c_str(), 1);
            else unsetenv(name);
        }
    };
    struct ScopedDev {
        mx::Device prev;
        explicit ScopedDev(mx::Device d) : prev(mx::default_device()) { mx::set_default_device(d); }
        ~ScopedDev() { mx::set_default_device(prev); }
    };
    auto memcmp_eq = [](const Array& a, const Array& b) {
        if (a.shape() != b.shape() || a.dtype() != b.dtype()) return false;
        const auto ac = mx::contiguous(a);
        const auto bc = mx::contiguous(b);
        mx::eval(ac, bc);
        mx::synchronize();
        return std::memcmp(ac.data<uint8_t>(), bc.data<uint8_t>(), ac.nbytes()) == 0;
    };

    std::mt19937 rng(91234);
    const int d_in = 256;
    for (bool use_lora : {true, false}) {
        for (bool keep_kv_view : {false, true}) {
            BailingV3Config cfg{};
            cfg.hidden_size = d_in;
            cfg.num_heads = 8;
            cfg.qk_nope_dim = 128;
            cfg.qk_rope_dim = 64;
            cfg.kv_lora_rank = 512;
            cfg.q_lora_rank = use_lora ? std::optional<int>{1536} : std::nullopt;
            const int q_dim = use_lora ? 1536 : (cfg.num_heads * cfg.qk_head_dim());
            const int kv_dim = cfg.latent_dim();

            auto [qw, qs] = quantize_fp8_block_128(random_array({q_dim, d_in}, rng, 0.25f));
            auto [kvw, kvs] = quantize_fp8_block_128(random_array({kv_dim, d_in}, rng, 0.25f));
            mx::eval(qw, qs, kvw, kvs);

            MlaLayerWeights unpacked;
            if (use_lora) unpacked.q_a_proj = LinearWeight::make_fp8_block(qw, qs);
            else unpacked.q_proj = LinearWeight::make_fp8_block(qw, qs);
            unpacked.kv_a_proj_with_mqa = LinearWeight::make_fp8_block(kvw, kvs);

            MlaLayerWeights packed = unpacked;
            const size_t bytes_before = packed.nbytes();
            LinearWeight* q_ptr = use_lora ? &*packed.q_a_proj : &*packed.q_proj;
            pack_fp8_parts(packed.packed_qkv, std::array{q_ptr, &packed.kv_a_proj_with_mqa}, false);
            if (keep_kv_view) {
                packed.kv_a_proj_with_mqa = fp8_part_view(packed.packed_qkv, q_dim, q_dim + kv_dim);
                mx::eval(packed.kv_a_proj_with_mqa.weight, packed.kv_a_proj_with_mqa.scales);
            }
            check(packed.packed_qkv.out_dim == q_dim + kv_dim, "packed_qkv out_dim");
            check(packed.nbytes() == bytes_before, "packed_qkv delta_nbytes == 0");

            for (int m : {0, 1, 4, 8, 17}) {
                Array x = m == 0
                    ? mx::zeros({0, d_in}, mx::bfloat16)
                    : mx::astype(random_array({m, d_in}, rng, 0.5f), mx::bfloat16);
                mx::eval(x);
                auto [q_ref, kv_ref] = mla_project_q_and_kv_a(x, unpacked, cfg, true);
                {
                    ScopedEnv en("VESPERFORGE_BAILING_PACKED_MLA_QKV", "1");
                    const uint64_t h0 = bailing_mla_packed_qkv_dispatch_count();
                    auto [q_got, kv_got] = mla_project_q_and_kv_a(x, packed, cfg, true);
                    check(bailing_mla_packed_qkv_dispatch_count() == h0 + 1u, "packed_qkv env=1 hit");
                    check(memcmp_eq(q_got, q_ref), "packed_qkv q 0-ULP");
                    check(memcmp_eq(kv_got, kv_ref), "packed_qkv kv_a 0-ULP");
                }
                {
                    ScopedEnv dis("VESPERFORGE_BAILING_PACKED_MLA_QKV", "0");
                    const uint64_t h0 = bailing_mla_packed_qkv_dispatch_count();
                    auto [q_got, kv_got] = mla_project_q_and_kv_a(x, packed, cfg, true);
                    check(bailing_mla_packed_qkv_dispatch_count() == h0, "packed_qkv env=0 zero hits");
                    check(memcmp_eq(q_got, q_ref), "packed_qkv env=0 q 0-ULP");
                    check(memcmp_eq(kv_got, kv_ref), "packed_qkv env=0 kv_a 0-ULP");
                }
                if (keep_kv_view && m > 0) {
                    Array kv_view_out = linear_project(x, packed.kv_a_proj_with_mqa, true);
                    check(memcmp_eq(kv_view_out, kv_ref), "packed_qkv mtp kv_a view 0-ULP");
                }
            }
            {
                Array x = mx::astype(random_array({4, d_in}, rng, 0.5f), mx::bfloat16);
                mx::eval(x);
                ScopedEnv en("VESPERFORGE_BAILING_PACKED_MLA_QKV", "1");
                ScopedDev cpu(mx::Device::cpu);
                const uint64_t h0 = bailing_mla_packed_qkv_dispatch_count();
                auto [q_got, kv_got] = mla_project_q_and_kv_a(x, packed, cfg, true);
                auto [q_ref, kv_ref] = mla_project_q_and_kv_a(x, unpacked, cfg, true);
                check(bailing_mla_packed_qkv_dispatch_count() == h0, "packed_qkv cpu zero hits");
                check(memcmp_eq(q_got, q_ref) && memcmp_eq(kv_got, kv_ref), "packed_qkv cpu 0-ULP");
            }
        }
    }
    std::puts("PASS mla packed_qkv 0-ULP, delta_nbytes=0, and cpu/env=0 guards");
}

void test_mla_kv_prep_and_rope_spans_0ulp_and_guards() {
    struct ScopedEnv {
        const char* name;
        bool had = false;
        std::string old_val;
        ScopedEnv(const char* n, const char* v) : name(n) {
            if (const char* cur = std::getenv(name)) {
                had = true;
                old_val = cur;
            }
            if (v) setenv(name, v, 1);
            else unsetenv(name);
        }
        ~ScopedEnv() {
            if (had) setenv(name, old_val.c_str(), 1);
            else unsetenv(name);
        }
    };
    struct ScopedDev {
        mx::Device prev;
        explicit ScopedDev(mx::Device d) : prev(mx::default_device()) { mx::set_default_device(d); }
        ~ScopedDev() { mx::set_default_device(prev); }
    };
    auto memcmp_eq = [](const Array& a, const Array& b) {
        if (a.shape() != b.shape() || a.dtype() != b.dtype()) return false;
        const auto ac = mx::contiguous(a);
        const auto bc = mx::contiguous(b);
        mx::eval(ac, bc);
        mx::synchronize();
        return std::memcmp(ac.data<uint8_t>(), bc.data<uint8_t>(), ac.nbytes()) == 0;
    };

    BailingV3Config cfg{};
    cfg.num_heads = 8;
    cfg.qk_nope_dim = 128;
    cfg.qk_rope_dim = 64;
    cfg.kv_lora_rank = 512;
    cfg.rms_norm_eps = 1e-6f;
    cfg.rope_theta = 6000000.0f;
    cfg.yarn_factor = 4.0f;
    cfg.yarn_mscale = 1.0f;
    cfg.yarn_mscale_all_dim = 0.0f;
    const int total_d = cfg.kv_lora_rank + cfg.qk_rope_dim;
    const int qk_dim = cfg.qk_head_dim();

    std::vector<float> w_host(static_cast<size_t>(cfg.kv_lora_rank));
    for (int i = 0; i < cfg.kv_lora_rank; ++i) {
        w_host[static_cast<size_t>(i)] = 0.7f + 0.003f * static_cast<float>(i % 97);
    }
    const Array w = mx::astype(Array(w_host.data(), {cfg.kv_lora_rank}, mx::float32), mx::bfloat16);
    mx::eval(w);

    auto ref_kv_spans = [&](const Array& kv_a, std::span<const MlaRopeSpan> spans) -> std::pair<Array, Array> {
        const int T = kv_a.shape(0);
        Array c_kv = rms_norm(mx::slice(kv_a, {0, 0}, {T, cfg.kv_lora_rank}), w, cfg.rms_norm_eps);
        std::vector<Array> kp;
        int begin = 0;
        for (const auto& sp : spans) {
            kp.push_back(apply_interleaved_yarn_rope(
                mx::slice(kv_a, {begin, cfg.kv_lora_rank}, {sp.end_row, total_d}), sp.start_pos, cfg));
            begin = sp.end_row;
        }
        return {std::move(c_kv), kp.size() == 1 ? std::move(kp[0]) : mx::concatenate(kp, 0)};
    };

    auto ref_q_spans = [&](const Array& q_pe, std::span<const MlaRopeSpan> spans) -> Array {
        std::vector<Array> qp;
        int begin = 0;
        for (const auto& sp : spans) {
            qp.push_back(apply_interleaved_yarn_rope(
                mx::slice(q_pe, {begin, 0, 0}, {sp.end_row, cfg.num_heads, cfg.qk_rope_dim}),
                sp.start_pos, cfg));
            begin = sp.end_row;
        }
        return qp.size() == 1 ? std::move(qp[0]) : mx::concatenate(qp, 0);
    };

    // 1. Multi-span W=1..4 with ragged lengths and distinct start positions + row-isolated specials.
    const std::vector<std::vector<MlaRopeSpan>> span_cases = {
        {{1, 0}},
        {{1, 7}, {2, 1025}},
        {{1, 13}, {2, 4096}, {3, 32768}, {4, 131071}},
        {{1, 5}, {4, 512}, {6, 2048}, {11, 65536}},
    };
    {
        ScopedEnv en("VESPERFORGE_BAILING_FUSED_MLA_KV_PREP", "1");
        for (const auto& spans : span_cases) {
            const int T = spans.back().end_row;
            std::vector<uint16_t> kv_bits(static_cast<size_t>(T * total_d));
            std::vector<float> kv_f(static_cast<size_t>(T * total_d));
            for (size_t i = 0; i < kv_f.size(); ++i) {
                kv_f[i] = static_cast<float>(static_cast<int>(i % 41) - 20) * 0.12f;
            }
            Array kv_base = mx::astype(Array(kv_f.data(), {T, total_d}, mx::float32), mx::bfloat16);
            mx::eval(kv_base);
            std::memcpy(kv_bits.data(), kv_base.data<uint16_t>(), kv_bits.size() * sizeof(uint16_t));
            // Row 0: finite + -0.0 + true BF16 subnormal (0x0001, 0x8001).
            kv_bits[0] = 0x8000u;
            kv_bits[1] = 0x0001u;
            kv_bits[2] = 0x8001u;
            kv_bits[static_cast<size_t>(cfg.kv_lora_rank)] = 0x0001u;
            // Row 1: +/-Inf (isolated).
            if (T > 1) {
                kv_bits[static_cast<size_t>(total_d)] = 0x7f80u;
                kv_bits[static_cast<size_t>(total_d) + 1u] = 0xff80u;
            }
            // Row 2: qNaN (isolated so row 0 and row 3 stay finite).
            if (T > 2) {
                kv_bits[static_cast<size_t>(2 * total_d) + 3u] = 0x7fc0u;
                kv_bits[static_cast<size_t>(2 * total_d) + static_cast<size_t>(cfg.kv_lora_rank)] = 0x7fc0u;
            }
            Array kv_a = mx::view(Array(kv_bits.data(), {T, total_d}, mx::uint16), mx::bfloat16);

            std::vector<float> q_f(static_cast<size_t>(T * cfg.num_heads * qk_dim));
            for (size_t i = 0; i < q_f.size(); ++i) {
                q_f[i] = static_cast<float>(static_cast<int>(i % 29) - 14) * 0.1f;
            }
            Array q_h = mx::astype(Array(q_f.data(), {T, cfg.num_heads, qk_dim}, mx::float32), mx::bfloat16);
            mx::eval(kv_a, q_h);
            Array q_pe_strided = mx::slice(q_h, {0, 0, cfg.qk_nope_dim}, {T, cfg.num_heads, qk_dim});

            const uint64_t kv_h0 = bailing_mla_kv_prep_dispatch_count();
            const uint64_t rq_h0 = bailing_yarn_rope_spans_dispatch_count();
            const uint64_t rs_h0 = bailing_yarn_rope_strided_dispatch_count();
            auto [c_got, k_got] = mla_kv_prep_spans_fused(kv_a, w, spans, cfg);
            Array q_got = apply_interleaved_yarn_rope_spans(q_pe_strided, spans, cfg, false);
            check(bailing_mla_kv_prep_dispatch_count() == kv_h0 + 1u, "kv_prep_spans hit");
            check(bailing_yarn_rope_spans_dispatch_count() == rq_h0 + 1u, "rope_spans hit");
            check(bailing_yarn_rope_strided_dispatch_count() == rs_h0 + 1u, "rope_spans strided hit");

            auto [c_ref, k_ref] = ref_kv_spans(kv_a, spans);
            Array q_ref = ref_q_spans(q_pe_strided, spans);
            check(memcmp_eq(c_got, c_ref), "kv_prep_spans c_kv 0-ULP");
            check(memcmp_eq(k_got, k_ref), "kv_prep_spans k_pe 0-ULP");
            check(memcmp_eq(q_got, q_ref), "rope_spans q_pe 0-ULP");
        }

        // 2. Empty input guard (T == 0 -> 0 hits).
        const uint64_t kv_empty0 = bailing_mla_kv_prep_dispatch_count();
        const uint64_t rq_empty0 = bailing_yarn_rope_spans_dispatch_count();
        auto [c_e, k_e] = mla_kv_prep_spans_fused(mx::zeros({0, total_d}, mx::bfloat16), w, {}, cfg);
        Array q_e = apply_interleaved_yarn_rope_spans(
            mx::zeros({0, cfg.num_heads, cfg.qk_rope_dim}, mx::bfloat16), {}, cfg, false);
        check(bailing_mla_kv_prep_dispatch_count() == kv_empty0, "kv_prep_spans empty zero hits");
        check(bailing_yarn_rope_spans_dispatch_count() == rq_empty0, "rope_spans empty zero hits");
        check(c_e.shape() == mx::Shape({0, cfg.kv_lora_rank}) &&
              k_e.shape() == mx::Shape({0, cfg.qk_rope_dim}) &&
              q_e.shape() == mx::Shape({0, cfg.num_heads, cfg.qk_rope_dim}),
              "empty span shapes");

        // 3. 4B non-16B aligned mx::slice view (2 BF16 elements = 4 bytes offset).
        Array padded = mx::astype(
            mx::random::normal({1, total_d + 4}, mx::float32, mx::random::key(9911)), mx::bfloat16);
        mx::eval(padded);
        Array kv_4b = mx::slice(padded, {0, 2}, {1, 2 + total_d});
        const std::array<MlaRopeSpan, 1> sp1{MlaRopeSpan{1, 23}};
        auto [c_4b, k_4b] = mla_kv_prep_spans_fused(kv_4b, w, sp1, cfg);
        auto [c_4b_ref, k_4b_ref] = ref_kv_spans(kv_4b, sp1);
        check(memcmp_eq(c_4b, c_4b_ref) && memcmp_eq(k_4b, k_4b_ref), "kv_prep 4B-offset slice 0-ULP");

        // 4. Non-default dtype (float32) fallback -> 0 hits.
        Array kv_f32 = mx::random::normal({4, total_d}, mx::float32, mx::random::key(9912));
        Array q_f32 = mx::random::normal({4, cfg.num_heads, cfg.qk_rope_dim}, mx::float32, mx::random::key(9913));
        mx::eval(kv_f32, q_f32);
        const std::array<MlaRopeSpan, 4> sp4{
            MlaRopeSpan{1, 3}, MlaRopeSpan{2, 9}, MlaRopeSpan{3, 27}, MlaRopeSpan{4, 81}};
        const uint64_t kv_f0 = bailing_mla_kv_prep_dispatch_count();
        const uint64_t rq_f0 = bailing_yarn_rope_spans_dispatch_count();
        auto [cf, kf] = mla_kv_prep_spans_fused(kv_f32, w, sp4, cfg);
        Array qf = apply_interleaved_yarn_rope_spans(q_f32, sp4, cfg, false);
        check(bailing_mla_kv_prep_dispatch_count() == kv_f0, "kv_prep f32 zero hits");
        check(bailing_yarn_rope_spans_dispatch_count() == rq_f0, "rope_spans f32 zero hits");
        auto [cf_ref, kf_ref] = ref_kv_spans(kv_f32, sp4);
        Array qf_ref = ref_q_spans(q_f32, sp4);
        check(memcmp_eq(cf, cf_ref) && memcmp_eq(kf, kf_ref) && memcmp_eq(qf, qf_ref),
              "non-default f32 fallback parity");
    }

    // 5. env=0 and CPU fallback negative guards.
    Array kv4 = mx::astype(
        mx::random::normal({4, total_d}, mx::float32, mx::random::key(9914)), mx::bfloat16);
    Array q4 = mx::astype(
        mx::random::normal({4, cfg.num_heads, cfg.qk_rope_dim}, mx::float32, mx::random::key(9915)),
        mx::bfloat16);
    mx::eval(kv4, q4);
    const std::array<MlaRopeSpan, 4> sp4{
        MlaRopeSpan{1, 11}, MlaRopeSpan{2, 22}, MlaRopeSpan{3, 33}, MlaRopeSpan{4, 44}};
    {
        ScopedEnv dis("VESPERFORGE_BAILING_FUSED_MLA_KV_PREP", "0");
        const uint64_t kv0 = bailing_mla_kv_prep_dispatch_count();
        const uint64_t rq0 = bailing_yarn_rope_spans_dispatch_count();
        auto [c_o, k_o] = mla_kv_prep_spans_fused(kv4, w, sp4, cfg);
        Array q_o = apply_interleaved_yarn_rope_spans(q4, sp4, cfg, false);
        check(bailing_mla_kv_prep_dispatch_count() == kv0, "kv_prep_spans env=0 zero hits");
        check(bailing_yarn_rope_spans_dispatch_count() == rq0, "rope_spans env=0 zero hits");
        auto [c_r, k_r] = ref_kv_spans(kv4, sp4);
        Array q_r = ref_q_spans(q4, sp4);
        check(memcmp_eq(c_o, c_r) && memcmp_eq(k_o, k_r) && memcmp_eq(q_o, q_r), "env=0 spans 0-ULP");
    }
    {
        ScopedEnv en("VESPERFORGE_BAILING_FUSED_MLA_KV_PREP", "1");
        ScopedDev cpu(mx::Device::cpu);
        const uint64_t kv0 = bailing_mla_kv_prep_dispatch_count();
        const uint64_t rq0 = bailing_yarn_rope_spans_dispatch_count();
        auto [c_o, k_o] = mla_kv_prep_spans_fused(kv4, w, sp4, cfg);
        Array q_o = apply_interleaved_yarn_rope_spans(q4, sp4, cfg, false);
        check(bailing_mla_kv_prep_dispatch_count() == kv0, "kv_prep_spans cpu zero hits");
        check(bailing_yarn_rope_spans_dispatch_count() == rq0, "rope_spans cpu zero hits");
        auto [c_r, k_r] = ref_kv_spans(kv4, sp4);
        Array q_r = ref_q_spans(q4, sp4);
        check(memcmp_eq(c_o, c_r) && memcmp_eq(k_o, k_r) && memcmp_eq(q_o, q_r), "cpu spans 0-ULP");
    }
    std::puts("PASS mla multi-span kv_prep and q_pe yarn_rope 0-ULP, 4B-slice, row-isolated NaN/subnormal, and guards");
}

void test_mla_decode_batch_0ulp_and_guards(std::mt19937& rng) {
    struct ScopedEnv {
        const char* name;
        bool had = false;
        std::string old_val;
        ScopedEnv(const char* n, const char* v) : name(n) {
            if (const char* cur = std::getenv(name)) {
                had = true;
                old_val = cur;
            }
            if (v) setenv(name, v, 1);
            else unsetenv(name);
        }
        ~ScopedEnv() {
            if (had) setenv(name, old_val.c_str(), 1);
            else unsetenv(name);
        }
    };
    struct ScopedDev {
        mx::Device prev;
        explicit ScopedDev(mx::Device d) : prev(mx::default_device()) { mx::set_default_device(d); }
        ~ScopedDev() { mx::set_default_device(prev); }
    };

    constexpr int heads = 32;
    constexpr int nope = 128;
    constexpr int W = 4;
    const std::array<int, W> hetero_starts{0, 137, 4097, 16385};
    const Array w_uk = random_array({heads, nope, latent}, rng, 0.08f);
    const Array w_uv_t = random_array({heads, latent, nope}, rng, 0.08f);
    const Array g_gate = mx::sigmoid(random_array({W, heads}, rng, 0.5f));
    mx::eval(w_uk, w_uv_t, g_gate);

    // 1. BF16 and q8_0 pools, heterogeneous start_pos = {0, 137, 4097, 16385},
    //    both 4096-row pages and 256-row pages (>22 pages super-batch path), W = 2..4 0-ULP vs W = 1.
    for (auto mode : {LatentKvMode::bf16, LatentKvMode::q8_0}) {
        for (int cap : {page_rows, 256}) {
            std::vector<PagedLatentKvPool> pools;
            pools.reserve(W);
            for (int w = 0; w < W; ++w) {
                pools.push_back(make_pool(hetero_starts[w] + 1, cap, mode, rng));
            }
            const Array qn = mx::astype(random_array({W, heads, nope}, rng, 0.5f), mx::bfloat16);
            const Array qp = mx::astype(random_array({W, heads, rope}, rng, 0.5f), mx::bfloat16);
            mx::eval(qn, qp);

            std::vector<Array> single_lanes;
            for (int w = 0; w < W; ++w) {
                single_lanes.push_back(mla_attention_decode_fused(
                    mx::slice(qn, {w, 0, 0}, {w + 1, heads, nope}),
                    mx::slice(qp, {w, 0, 0}, {w + 1, heads, rope}),
                    pools[static_cast<size_t>(w)],
                    mx::slice(g_gate, {w, 0}, {w + 1, heads}),
                    w_uk, w_uv_t, hetero_starts[w], scale, true));
            }
            const Array expected_all = mx::concatenate(single_lanes, 0);
            mx::eval(expected_all);

            for (int width : {2, 3, 4}) {
                std::vector<const PagedLatentKvPool*> ptrs;
                for (int w = 0; w < width; ++w) ptrs.push_back(&pools[static_cast<size_t>(w)]);
                const Array qn_w = mx::slice(qn, {0, 0, 0}, {width, heads, nope});
                const Array qp_w = mx::slice(qp, {0, 0, 0}, {width, heads, rope});
                const Array g_w = mx::slice(g_gate, {0, 0}, {width, heads});
                const auto starts_w = std::span<const int>(hetero_starts.data(), static_cast<size_t>(width));
                int max_pages_w = 0;
                int single_partials_w = 0;
                for (int w = 0; w < width; ++w) {
                    const int lp = hetero_starts[w] / cap + 1;
                    max_pages_w = std::max(max_pages_w, lp);
                    single_partials_w += (lp + mla_decode_detail::batch_pages - 1) /
                                         mla_decode_detail::batch_pages;
                }
                int batch_partials_w = 0;
                for (int super = 0; super < max_pages_w; super += mla_decode_detail::batch_pages) {
                    const int span = std::min(mla_decode_detail::batch_pages, max_pages_w - super);
                    batch_partials_w += (span + mla_decode_detail::multi_lane_pages_per_lane - 1) /
                                        mla_decode_detail::multi_lane_pages_per_lane;
                }

                const uint64_t c0 = bailing_mla_decode_batch_dispatch_count();
                const Array actual = mla_attention_decode_batch_fused(
                    qn_w, qp_w, ptrs, starts_w, g_w, w_uk, w_uv_t, scale, true);
                mx::eval(actual);
                const bool page_gate_ok =
                    max_pages_w <= mla_decode_detail::multi_lane_pages_per_lane ||
                    (bailing_mla_decode_batch_long_enabled() &&
                     max_pages_w > mla_decode_detail::batch_pages &&
                     heads * width >= 8 &&
                     max_pages_w <= mla_decode_detail::bound_supers * mla_decode_detail::batch_pages &&
                     batch_partials_w <= single_partials_w);
                const uint64_t expected_hits = page_gate_ok ? 1u : 0u;
                check(bailing_mla_decode_batch_dispatch_count() == c0 + expected_hits,
                      "mla_attention_decode_batch_fused dispatch count mismatch for page gate");
                check(bits_equal(actual, mx::slice(expected_all, {0, 0}, {width, heads * nope})),
                      std::string("batched MLA decode 0-ULP mismatch mode=") + mode_name(mode) +
                          " cap=" + std::to_string(cap) + " width=" + std::to_string(width));
            }

            // Direct super-batch + non-NAX (nax=false) parity on both bf16 and q8_0
            // including >22 pages (cap=256 -> 65 pages).
            std::array<const PagedLatentKvPool*, W> all_ptrs{&pools[0], &pools[1], &pools[2], &pools[3]};
            const Array qa_direct = random_array({heads, W, latent}, rng, 0.5f);
            const Array qp_direct = random_array({heads, W, rope}, rng, 0.5f);
            mx::eval(qa_direct, qp_direct);
            for (const bool use_nax : {false, mx::metal::is_nax_available()}) {
                const uint64_t c0 = bailing_mla_decode_batch_dispatch_count();
                const Array batch_out = mla_decode_detail::run_batch(
                    qa_direct, qp_direct, all_ptrs, hetero_starts, scale, use_nax);
                mx::eval(batch_out);
                check(bailing_mla_decode_batch_dispatch_count() == c0 + 1u,
                      "direct run_batch must dispatch +1");
                std::vector<Array> ref_lanes;
                for (int w = 0; w < W; ++w) {
                    ref_lanes.push_back(mla_decode_detail::run(
                        mx::slice(qa_direct, {0, w, 0}, {heads, w + 1, latent}),
                        mx::slice(qp_direct, {0, w, 0}, {heads, w + 1, rope}),
                        pools[static_cast<size_t>(w)], hetero_starts[w], scale, use_nax));
                }
                check(bits_equal(batch_out, mx::concatenate(ref_lanes, 1)),
                      std::string("run_batch 0-ULP mismatch nax=") + (use_nax ? "1" : "0") +
                          " mode=" + mode_name(mode) + " cap=" + std::to_string(cap));
            }
        }
    }

    // 2. Heterogeneous KV pools (mixed BF16 and Q8_0) fall back to per-lane decode (+0 batch hits)
    //    while keeping w_uk/w_uv_t hoisted and 0-ULP vs single-lane.
    {
        std::vector<PagedLatentKvPool> mixed;
        mixed.push_back(make_pool(hetero_starts[0] + 1, 256, LatentKvMode::bf16, rng));
        mixed.push_back(make_pool(hetero_starts[1] + 1, 256, LatentKvMode::q8_0, rng));
        mixed.push_back(make_pool(hetero_starts[2] + 1, 256, LatentKvMode::bf16, rng));
        mixed.push_back(make_pool(hetero_starts[3] + 1, 256, LatentKvMode::q8_0, rng));
        std::array<const PagedLatentKvPool*, W> ptrs{&mixed[0], &mixed[1], &mixed[2], &mixed[3]};
        const Array qn = mx::astype(random_array({W, heads, nope}, rng, 0.5f), mx::bfloat16);
        const Array qp = mx::astype(random_array({W, heads, rope}, rng, 0.5f), mx::bfloat16);
        mx::eval(qn, qp);

        std::vector<Array> single_lanes;
        for (int w = 0; w < W; ++w) {
            single_lanes.push_back(mla_attention_decode_fused(
                mx::slice(qn, {w, 0, 0}, {w + 1, heads, nope}),
                mx::slice(qp, {w, 0, 0}, {w + 1, heads, rope}),
                mixed[static_cast<size_t>(w)],
                mx::slice(g_gate, {w, 0}, {w + 1, heads}),
                w_uk, w_uv_t, hetero_starts[w], scale, true));
        }
        const Array expected = mx::concatenate(single_lanes, 0);
        const uint64_t c0 = bailing_mla_decode_batch_dispatch_count();
        const Array actual = mla_attention_decode_batch_fused(
            qn, qp, ptrs, hetero_starts, g_gate, w_uk, w_uv_t, scale, true);
        mx::eval(expected, actual);
        check(bailing_mla_decode_batch_dispatch_count() == c0,
              "heterogeneous KV pools must fall back with +0 batch dispatches");
        check(bits_equal(actual, expected), "heterogeneous KV pools must match single-lane at 0-ULP");
    }

    // 3. 1D flat slice (offset == 4u && uintptr_t % 16 == 4u) + batch counter +1 + ENV=0 0-ULP.
    {
        std::vector<PagedLatentKvPool> pools;
        for (int w = 0; w < W; ++w) {
            pools.push_back(make_pool(256 + w * 137, 256, LatentKvMode::bf16, rng));
        }
        std::array<const PagedLatentKvPool*, W> ptrs{&pools[0], &pools[1], &pools[2], &pools[3]};
        const std::array<int, W> starts{255, 255 + 137, 255 + 274, 255 + 411};

        // BF16 flat slice at index 2 -> 4-byte offset.
        const int qn_total = W * heads * nope;
        const int qp_total = W * heads * rope;
        Array qn_flat = mx::astype(random_array({qn_total + 4}, rng, 0.5f), mx::bfloat16);
        Array qp_flat = mx::astype(random_array({qp_total + 4}, rng, 0.5f), mx::bfloat16);
        mx::eval(qn_flat, qp_flat);
        Array qn_4b = mx::reshape(mx::slice(qn_flat, {2}, {2 + qn_total}), {W, heads, nope});
        Array qp_4b = mx::reshape(mx::slice(qp_flat, {2}, {2 + qp_total}), {W, heads, rope});
        mx::eval(qn_4b, qp_4b);
        check(qn_4b.flags().row_contiguous && qn_4b.offset() == 4u &&
                  (reinterpret_cast<uintptr_t>(qn_4b.data<uint8_t>()) % 16u) == 4u,
              "qn_4b must be row_contiguous with offset()==4u and uintptr_t%16==4u");
        check(qp_4b.flags().row_contiguous && qp_4b.offset() == 4u &&
                  (reinterpret_cast<uintptr_t>(qp_4b.data<uint8_t>()) % 16u) == 4u,
              "qp_4b must be row_contiguous with offset()==4u and uintptr_t%16==4u");

        // FP32 flat slice at index 1 -> 4-byte offset directly into mla_decode_paged_2pass_batch.
        const int qa_total = heads * W * latent;
        const int qpe_total = heads * W * rope;
        Array qa_flat = random_array({qa_total + 4}, rng, 0.5f);
        Array qpe_flat = random_array({qpe_total + 4}, rng, 0.5f);
        mx::eval(qa_flat, qpe_flat);
        Array qa_4b = mx::reshape(mx::slice(qa_flat, {1}, {1 + qa_total}), {heads, W, latent});
        Array qpe_4b = mx::reshape(mx::slice(qpe_flat, {1}, {1 + qpe_total}), {heads, W, rope});
        mx::eval(qa_4b, qpe_4b);
        check(qa_4b.flags().row_contiguous && qa_4b.offset() == 4u &&
                  (reinterpret_cast<uintptr_t>(qa_4b.data<uint8_t>()) % 16u) == 4u,
              "qa_4b must be row_contiguous with offset()==4u and uintptr_t%16==4u");
        check(qpe_4b.flags().row_contiguous && qpe_4b.offset() == 4u &&
                  (reinterpret_cast<uintptr_t>(qpe_4b.data<uint8_t>()) % 16u) == 4u,
              "qpe_4b must be row_contiguous with offset()==4u and uintptr_t%16==4u");

        const uint64_t d0 = bailing_mla_decode_batch_dispatch_count();
        const Array direct_got = mla_decode_paged_2pass_batch(qa_4b, qpe_4b, ptrs, starts, scale);
        mx::eval(direct_got);
        check(bailing_mla_decode_batch_dispatch_count() == d0 + 1u,
              "4B-offset direct batch dispatch count must increment by +1");
        std::vector<Array> direct_ref;
        for (int w = 0; w < W; ++w) {
            direct_ref.push_back(mla_decode_paged_2pass(
                mx::slice(qa_4b, {0, w, 0}, {heads, w + 1, latent}),
                mx::slice(qpe_4b, {0, w, 0}, {heads, w + 1, rope}),
                pools[static_cast<size_t>(w)], starts[w], scale));
        }
        check(bits_equal(direct_got, mx::concatenate(direct_ref, 1)),
              "4B-offset direct mla_decode_paged_2pass_batch 0-ULP mismatch");

        // Exercise non-NAX packed_float4 path with 4B-aligned qa_4b/qpe_4b on both BF16 and Q8_0.
        for (auto mode : {LatentKvMode::bf16, LatentKvMode::q8_0}) {
            std::vector<PagedLatentKvPool> m_pools;
            for (int w = 0; w < W; ++w) {
                m_pools.push_back(make_pool(256 + w * 137, 256, mode, rng));
            }
            std::array<const PagedLatentKvPool*, W> m_ptrs{&m_pools[0], &m_pools[1], &m_pools[2], &m_pools[3]};
            const uint64_t n0 = bailing_mla_decode_batch_dispatch_count();
            const Array non_nax_got = mla_decode_detail::run_batch(qa_4b, qpe_4b, m_ptrs, starts, scale, false);
            mx::eval(non_nax_got);
            check(bailing_mla_decode_batch_dispatch_count() == n0 + 1u,
                  "4B-offset non-NAX run_batch must dispatch +1");
            std::vector<Array> non_nax_ref;
            for (int w = 0; w < W; ++w) {
                non_nax_ref.push_back(mla_decode_detail::run(
                    mx::slice(qa_4b, {0, w, 0}, {heads, w + 1, latent}),
                    mx::slice(qpe_4b, {0, w, 0}, {heads, w + 1, rope}),
                    m_pools[static_cast<size_t>(w)], starts[w], scale, false));
            }
            check(bits_equal(non_nax_got, mx::concatenate(non_nax_ref, 1)),
                  std::string("4B-offset non-NAX packed_float4 0-ULP mismatch mode=") + mode_name(mode));
        }

        // Validation guards: mismatched start_positions size and null pool pointer.
        {
            bool mismatch_threw = false;
            try {
                const std::array<int, 3> bad_starts{0, 1, 2};
                (void)mla_attention_decode_batch_fused(
                    qn_4b, qp_4b, ptrs, bad_starts, g_gate, w_uk, w_uv_t, scale, true);
            } catch (const std::invalid_argument&) {
                mismatch_threw = true;
            }
            check(mismatch_threw, "mismatched start_positions size must throw");

            bool null_threw = false;
            try {
                std::array<const PagedLatentKvPool*, W> bad_ptrs = ptrs;
                bad_ptrs[2] = nullptr;
                (void)mla_attention_decode_batch_fused(
                    qn_4b, qp_4b, bad_ptrs, starts, g_gate, w_uk, w_uv_t, scale, true);
            } catch (const std::invalid_argument&) {
                null_threw = true;
            }
            check(null_threw, "null kv_pools element must throw");
        }

        const uint64_t b0 = bailing_mla_decode_batch_dispatch_count();
        const Array fused_on = mla_attention_decode_batch_fused(
            qn_4b, qp_4b, ptrs, starts, g_gate, w_uk, w_uv_t, scale, true);
        mx::eval(fused_on);
        check(bailing_mla_decode_batch_dispatch_count() == b0 + 1u,
              "4B-offset fused batch dispatch count must increment by +1");
        Array fused_off(0.0f);
        {
            ScopedEnv dis("VESPERFORGE_BAILING_MLA_DECODE_BATCH", "0");
            const uint64_t b_off = bailing_mla_decode_batch_dispatch_count();
            fused_off = mla_attention_decode_batch_fused(
                qn_4b, qp_4b, ptrs, starts, g_gate, w_uk, w_uv_t, scale, true);
            mx::eval(fused_off);
            check(bailing_mla_decode_batch_dispatch_count() == b_off,
                  "VESPERFORGE_BAILING_MLA_DECODE_BATCH=0 must have 0 batch dispatches");
        }
        check(bits_equal(fused_on, fused_off), "4B-offset ENV=0 stock 0-ULP mismatch");
    }

    // 4. qNaN and +/-Inf row isolation across lanes, plus empty input and CPU negative guards.
    {
        std::vector<PagedLatentKvPool> pools;
        for (int w = 0; w < W; ++w) {
            pools.push_back(make_pool(64 + w * 32, 256, LatentKvMode::bf16, rng));
        }
        std::array<const PagedLatentKvPool*, W> ptrs{&pools[0], &pools[1], &pools[2], &pools[3]};
        const std::array<int, W> starts{63, 95, 127, 159};

        std::vector<float> qa_host(static_cast<size_t>(heads * W * latent));
        std::vector<float> qp_host(static_cast<size_t>(heads * W * rope));
        for (size_t i = 0; i < qa_host.size(); ++i) {
            qa_host[i] = static_cast<float>(static_cast<int>(i % 23) - 11) * 0.05f;
        }
        for (size_t i = 0; i < qp_host.size(); ++i) {
            qp_host[i] = static_cast<float>(static_cast<int>(i % 19) - 9) * 0.05f;
        }
        // Poison lane 1 with qNaN and lane 2 with +Inf/-Inf; lanes 0 and 3 must stay finite and 0-ULP.
        for (int h = 0; h < heads; ++h) {
            qa_host[static_cast<size_t>((h * W + 1) * latent)] = std::numeric_limits<float>::quiet_NaN();
            qa_host[static_cast<size_t>((h * W + 2) * latent)] = std::numeric_limits<float>::infinity();
            qa_host[static_cast<size_t>((h * W + 2) * latent + 1)] = -std::numeric_limits<float>::infinity();
        }
        const Array qa = Array(qa_host.data(), {heads, W, latent}, mx::float32);
        const Array qp = Array(qp_host.data(), {heads, W, rope}, mx::float32);
        mx::eval(qa, qp);

        const Array out = mla_decode_paged_2pass_batch(qa, qp, ptrs, starts, scale);
        mx::eval(out);
        for (int clean_lane : {0, 3}) {
            const Array got_lane = mx::slice(out, {0, clean_lane, 0}, {heads, clean_lane + 1, latent});
            const Array ref_lane = mla_decode_paged_2pass(
                mx::slice(qa, {0, clean_lane, 0}, {heads, clean_lane + 1, latent}),
                mx::slice(qp, {0, clean_lane, 0}, {heads, clean_lane + 1, rope}),
                pools[static_cast<size_t>(clean_lane)], starts[clean_lane], scale);
            mx::eval(got_lane, ref_lane);
            check(mx::all(mx::isfinite(got_lane)).item<bool>(), "clean lane must stay finite under qNaN/Inf siblings");
            check(bits_equal(got_lane, ref_lane), "clean lane must match single-lane at 0-ULP");
        }

        // Empty input guard: 0 dispatches and empty shape.
        const uint64_t e0 = bailing_mla_decode_batch_dispatch_count();
        const Array empty_out = mla_decode_paged_2pass_batch(
            mx::zeros({heads, 0, latent}, mx::float32),
            mx::zeros({heads, 0, rope}, mx::float32),
            {}, {}, scale);
        check(bailing_mla_decode_batch_dispatch_count() == e0, "empty batch input must have 0 dispatches");
        check(empty_out.shape() == mx::Shape({heads, 0, latent}), "empty batch output shape");

        // CPU negative guard: 0 dispatches and invalid_argument from paged GPU-only entry.
        ScopedDev cpu(mx::Device::cpu);
        const uint64_t c0 = bailing_mla_decode_batch_dispatch_count();
        bool threw = false;
        try {
            (void)mla_decode_paged_2pass_batch(qa, qp, ptrs, starts, scale);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw && bailing_mla_decode_batch_dispatch_count() == c0,
              "CPU device must reject paged MLA decode batch with 0 dispatches");
    }

    std::puts("PASS mla_decode_paged_2pass_batch 0-ULP, 4B-slice, qNaN/Inf isolation, and guards");
}

void test_mla_absorb_rows_0ulp_and_guards(std::mt19937& rng) {
    struct ScopedEnv {
        const char* name;
        std::string prev;
        bool had = false;
        ScopedEnv(const char* n, const char* v) : name(n) {
            if (const char* cur = std::getenv(n)) {
                had = true;
                prev = cur;
            }
            setenv(n, v, 1);
        }
        ~ScopedEnv() {
            if (had) setenv(name, prev.c_str(), 1);
            else unsetenv(name);
        }
    };
    struct ScopedDev {
        mx::Device prev = mx::default_device();
        explicit ScopedDev(mx::Device d) { mx::set_default_device(d); }
        ~ScopedDev() { mx::set_default_device(prev); }
    };

    constexpr int nope = 128;

    // 1. R in 2..8 0-ULP parity and dispatch counter +1 across H in {16, 32, 64}.
    for (int heads : {16, 32, 64}) {
        const Array w_uk = random_array({heads, nope, latent}, rng, 0.1f);
        const Array w_uv_t = random_array({heads, latent, nope}, rng, 0.1f);
        mx::eval(w_uk, w_uv_t);
        for (int r : {2, 3, 4, 5, 6, 7, 8}) {
            const Array qn = random_array({heads, r, nope}, rng, 0.5f);
            const Array ol = random_array({heads, r, latent}, rng, 0.5f);
            mx::eval(qn, ol);

            const uint64_t uk0 = bailing_mla_absorb_rows_uk_dispatch_count();
            const uint64_t uv0 = bailing_mla_absorb_rows_uv_dispatch_count();
            const Array got_uk = row_exact_matmul(qn, w_uk, true);
            const Array got_uv = row_exact_matmul(ol, w_uv_t, true);
            mx::eval(got_uk, got_uv);
            check(bailing_mla_absorb_rows_uk_dispatch_count() == uk0 + 1u,
                  "R>=2 uk row_exact_matmul must dispatch +1");
            check(bailing_mla_absorb_rows_uv_dispatch_count() == uv0 + 1u,
                  "R>=2 uv row_exact_matmul must dispatch +1");

            Array ref_uk(0.0f), ref_uv(0.0f);
            {
                ScopedEnv off("VESPERFORGE_BAILING_MLA_ABSORB_ROWS", "0");
                const uint64_t d0 = bailing_mla_absorb_rows_dispatch_count();
                ref_uk = row_exact_matmul(qn, w_uk, true);
                ref_uv = row_exact_matmul(ol, w_uv_t, true);
                mx::eval(ref_uk, ref_uv);
                check(bailing_mla_absorb_rows_dispatch_count() == d0,
                      "VESPERFORGE_BAILING_MLA_ABSORB_ROWS=0 must dispatch +0");
            }
            check(bits_equal(got_uk, ref_uk),
                  "mla_absorb_uk_rows 0-ULP mismatch H=" + std::to_string(heads) +
                  " R=" + std::to_string(r));
            check(bits_equal(got_uv, ref_uv),
                  "mla_absorb_uv_rows 0-ULP mismatch H=" + std::to_string(heads) +
                  " R=" + std::to_string(r));
        }
    }

    // 2. Strict R=1/R=9 negative gate (+0 dispatches), H<16, lazy non-contiguous input,
    //    and PauseMlaAbsorbRowsDispatchCounter across R in {2, 3, 4}.
    {
        constexpr int heads = 16;
        const Array w_uk = random_array({heads, nope, latent}, rng, 0.1f);
        const Array w_uv_t = random_array({heads, latent, nope}, rng, 0.1f);
        mx::eval(w_uk, w_uv_t);
        for (int r : {1, 9}) {
            const Array qn = random_array({heads, r, nope}, rng, 0.5f);
            const Array ol = random_array({heads, r, latent}, rng, 0.5f);
            mx::eval(qn, ol);
            const uint64_t d0 = bailing_mla_absorb_rows_dispatch_count();
            check(!mla_absorb_uk_rows(qn, w_uk).has_value(), "R outside 2..8 must not dispatch uk");
            check(!mla_absorb_uv_rows(ol, w_uv_t).has_value(), "R outside 2..8 must not dispatch uv");
            const Array yk = row_exact_matmul(qn, w_uk, true);
            const Array yv = row_exact_matmul(ol, w_uv_t, true);
            mx::eval(yk, yv);
            check(bailing_mla_absorb_rows_dispatch_count() == d0,
                  "R=" + std::to_string(r) + " must keep absorb dispatch count +0");
        }
        for (int bad_h : {8, 15}) {
            const Array w_uk_small = random_array({bad_h, nope, latent}, rng, 0.1f);
            const Array w_uv_small = random_array({bad_h, latent, nope}, rng, 0.1f);
            const Array qn_small = random_array({bad_h, 2, nope}, rng, 0.5f);
            const Array ol_small = random_array({bad_h, 2, latent}, rng, 0.5f);
            mx::eval(w_uk_small, w_uv_small, qn_small, ol_small);
            const uint64_t d0 = bailing_mla_absorb_rows_dispatch_count();
            check(!mla_absorb_uk_rows(qn_small, w_uk_small).has_value(),
                  "H<16 must not dispatch uk");
            check(!mla_absorb_uv_rows(ol_small, w_uv_small).has_value(),
                  "H<16 must not dispatch uv");
            const Array yk = row_exact_matmul(qn_small, w_uk_small, true);
            const Array yv = row_exact_matmul(ol_small, w_uv_small, true);
            mx::eval(yk, yv);
            check(bailing_mla_absorb_rows_dispatch_count() == d0,
                  "H=" + std::to_string(bad_h) + " must keep absorb dispatch count +0");
        }
        for (int r : {2, 3}) {
            const Array qn_t_src = random_array({r, heads, nope}, rng, 0.5f);
            const Array ol_t_src = random_array({r, heads, latent}, rng, 0.5f);
            mx::eval(qn_t_src, ol_t_src);
            const Array qn_lazy_t = mx::transpose(qn_t_src, {1, 0, 2});
            const Array ol_lazy_t = mx::transpose(ol_t_src, {1, 0, 2});
            check(!vf::is_known_row_contiguous(qn_lazy_t) && !vf::is_known_row_contiguous(ol_lazy_t),
                  "lazy transpose inputs must not be classified as row contiguous");
            auto ok = mla_absorb_uk_rows(qn_lazy_t, w_uk);
            auto ov = mla_absorb_uv_rows(ol_lazy_t, w_uv_t);
            check(ok.has_value() && ov.has_value(), "lazy transpose absorb must dispatch");
            Array ref_uk(0.0f), ref_uv(0.0f);
            {
                ScopedEnv off("VESPERFORGE_BAILING_MLA_ABSORB_ROWS", "0");
                ref_uk = row_exact_matmul(qn_lazy_t, w_uk, true);
                ref_uv = row_exact_matmul(ol_lazy_t, w_uv_t, true);
                mx::eval(ref_uk, ref_uv);
            }
            check(bits_equal(*ok, ref_uk) && bits_equal(*ov, ref_uv),
                  "lazy transpose absorb 0-ULP mismatch R=" + std::to_string(r));
        }
        for (int r : {2, 3, 4}) {
            const Array qn_r = random_array({heads, r, nope}, rng, 0.5f);
            const Array ol_r = random_array({heads, r, latent}, rng, 0.5f);
            mx::eval(qn_r, ol_r);
            const uint64_t p0 = bailing_mla_absorb_rows_dispatch_count();
            {
                const PauseMlaAbsorbRowsDispatchCounter pause;
                auto ok = mla_absorb_uk_rows(qn_r, w_uk);
                auto ov = mla_absorb_uv_rows(ol_r, w_uv_t);
                check(ok.has_value() && ov.has_value(), "paused R=2..4 absorb calls must still run");
                mx::eval(*ok, *ov);
            }
            check(bailing_mla_absorb_rows_dispatch_count() == p0,
                  "PauseMlaAbsorbRowsDispatchCounter must preserve dispatch count");
        }
    }

    // 3. 1D flat 4-byte-offset slices (offset()==4u, uintptr_t%16==4u) on both x and w.
    {
        constexpr int heads = 16;
        const int w_elems = heads * nope * latent;
        Array w_uk_flat = random_array({w_elems + 4}, rng, 0.1f);
        Array w_uv_flat = random_array({w_elems + 4}, rng, 0.1f);
        mx::eval(w_uk_flat, w_uv_flat);
        Array w_uk_4b = mx::reshape(mx::slice(w_uk_flat, {1}, {1 + w_elems}), {heads, nope, latent});
        Array w_uv_4b = mx::reshape(mx::slice(w_uv_flat, {1}, {1 + w_elems}), {heads, latent, nope});
        mx::eval(w_uk_4b, w_uv_4b);
        check(w_uk_4b.flags().row_contiguous && w_uk_4b.offset() == 4u &&
                  (reinterpret_cast<uintptr_t>(w_uk_4b.data<uint8_t>()) % 16u) == 4u,
              "w_uk_4b must be row_contiguous with offset()==4u and uintptr_t%16==4u");
        check(w_uv_4b.flags().row_contiguous && w_uv_4b.offset() == 4u &&
                  (reinterpret_cast<uintptr_t>(w_uv_4b.data<uint8_t>()) % 16u) == 4u,
              "w_uv_4b must be row_contiguous with offset()==4u and uintptr_t%16==4u");

        for (int r : {2, 3, 4, 8}) {
            const int qn_elems = heads * r * nope;
            const int ol_elems = heads * r * latent;
            Array qn_flat = random_array({qn_elems + 4}, rng, 0.5f);
            Array ol_flat = random_array({ol_elems + 4}, rng, 0.5f);
            mx::eval(qn_flat, ol_flat);
            Array qn_4b = mx::reshape(mx::slice(qn_flat, {1}, {1 + qn_elems}), {heads, r, nope});
            Array ol_4b = mx::reshape(mx::slice(ol_flat, {1}, {1 + ol_elems}), {heads, r, latent});
            mx::eval(qn_4b, ol_4b);
            check(qn_4b.flags().row_contiguous && qn_4b.offset() == 4u &&
                      (reinterpret_cast<uintptr_t>(qn_4b.data<uint8_t>()) % 16u) == 4u,
                  "qn_4b must be row_contiguous with offset()==4u and uintptr_t%16==4u");
            check(ol_4b.flags().row_contiguous && ol_4b.offset() == 4u &&
                      (reinterpret_cast<uintptr_t>(ol_4b.data<uint8_t>()) % 16u) == 4u,
                  "ol_4b must be row_contiguous with offset()==4u and uintptr_t%16==4u");

            auto got_uk = mla_absorb_uk_rows(qn_4b, w_uk_4b);
            auto got_uv = mla_absorb_uv_rows(ol_4b, w_uv_4b);
            check(got_uk.has_value() && got_uv.has_value(), "4B-offset absorb must dispatch");
            mx::eval(*got_uk, *got_uv);

            Array ref_uk(0.0f), ref_uv(0.0f);
            {
                ScopedEnv off("VESPERFORGE_BAILING_MLA_ABSORB_ROWS", "0");
                ref_uk = row_exact_matmul(qn_4b, w_uk_4b, true);
                ref_uv = row_exact_matmul(ol_4b, w_uv_4b, true);
                mx::eval(ref_uk, ref_uv);
            }
            check(bits_equal(*got_uk, ref_uk), "4B-offset uk 0-ULP mismatch R=" + std::to_string(r));
            check(bits_equal(*got_uv, ref_uv), "4B-offset uv 0-ULP mismatch R=" + std::to_string(r));
        }
    }

    // 4. qNaN and +/-Inf row isolation across rows (R in {2, 3, 8}), plus CPU negative guard and dActive == 0 B.
    {
        constexpr int heads = 16;
        const Array w_uk = random_array({heads, nope, latent}, rng, 0.1f);
        const Array w_uv_t = random_array({heads, latent, nope}, rng, 0.1f);
        mx::eval(w_uk, w_uv_t);

        for (int r : {2, 3, 8}) {
            std::vector<float> qn_host(static_cast<size_t>(heads * r * nope));
            std::vector<float> ol_host(static_cast<size_t>(heads * r * latent));
            for (size_t i = 0; i < qn_host.size(); ++i) {
                qn_host[i] = static_cast<float>(static_cast<int>(i % 29) - 14) * 0.04f;
            }
            for (size_t i = 0; i < ol_host.size(); ++i) {
                ol_host[i] = static_cast<float>(static_cast<int>(i % 31) - 15) * 0.04f;
            }
            for (int h = 0; h < heads; ++h) {
                qn_host[static_cast<size_t>((h * r + 1) * nope)] = std::numeric_limits<float>::quiet_NaN();
                ol_host[static_cast<size_t>((h * r + 1) * latent)] = std::numeric_limits<float>::quiet_NaN();
                if (r >= 3) {
                    qn_host[static_cast<size_t>((h * r + 2) * nope)] = std::numeric_limits<float>::infinity();
                    qn_host[static_cast<size_t>((h * r + 2) * nope + 1)] = -std::numeric_limits<float>::infinity();
                    ol_host[static_cast<size_t>((h * r + 2) * latent)] = std::numeric_limits<float>::infinity();
                    ol_host[static_cast<size_t>((h * r + 2) * latent + 1)] = -std::numeric_limits<float>::infinity();
                } else {
                    qn_host[static_cast<size_t>((h * r + 1) * nope + 1)] = std::numeric_limits<float>::infinity();
                    ol_host[static_cast<size_t>((h * r + 1) * latent + 1)] = -std::numeric_limits<float>::infinity();
                }
            }
            const Array qn = Array(qn_host.data(), {heads, r, nope}, mx::float32);
            const Array ol = Array(ol_host.data(), {heads, r, latent}, mx::float32);
            mx::eval(qn, ol);

            auto got_uk = mla_absorb_uk_rows(qn, w_uk);
            auto got_uv = mla_absorb_uv_rows(ol, w_uv_t);
            check(got_uk.has_value() && got_uv.has_value(), "qNaN/Inf test absorb must dispatch");
            mx::eval(*got_uk, *got_uv);
            for (int clean_r = 0; clean_r < r; ++clean_r) {
                if (clean_r == 1 || (r >= 3 && clean_r == 2)) continue;
                const Array got_uk_r = mx::slice(*got_uk, {0, clean_r, 0}, {heads, clean_r + 1, latent});
                const Array got_uv_r = mx::slice(*got_uv, {0, clean_r, 0}, {heads, clean_r + 1, nope});
                const Array ref_uk_r = mx::matmul(mx::slice(qn, {0, clean_r, 0}, {heads, clean_r + 1, nope}), w_uk);
                const Array ref_uv_r = mx::matmul(mx::slice(ol, {0, clean_r, 0}, {heads, clean_r + 1, latent}), w_uv_t);
                mx::eval(got_uk_r, got_uv_r, ref_uk_r, ref_uv_r);
                check(mx::all(mx::isfinite(got_uk_r)).item<bool>() && mx::all(mx::isfinite(got_uv_r)).item<bool>(),
                      "clean row must stay finite under qNaN/Inf siblings");
                check(bits_equal(got_uk_r, ref_uk_r) && bits_equal(got_uv_r, ref_uv_r),
                      "clean row must match singleton M=1 matmul at 0-ULP");
            }
        }

        const Array qn = random_array({heads, 3, nope}, rng, 0.5f);
        const Array ol = random_array({heads, 3, latent}, rng, 0.5f);
        mx::eval(qn, ol);

        // CPU negative guard.
        {
            ScopedDev cpu(mx::Device::cpu);
            const uint64_t c0 = bailing_mla_absorb_rows_dispatch_count();
            check(!mla_absorb_uk_rows(qn, w_uk).has_value() &&
                      !mla_absorb_uv_rows(ol, w_uv_t).has_value(),
                  "CPU device must skip mla_absorb_uk/uv_rows");
            check(bailing_mla_absorb_rows_dispatch_count() == c0,
                  "CPU device must keep absorb dispatch count +0");
        }

        // Active memory delta == 0 B after releasing temporary outputs.
        mx::synchronize();
        const size_t active_before = mx::get_active_memory();
        {
            auto ok = mla_absorb_uk_rows(qn, w_uk);
            auto ov = mla_absorb_uv_rows(ol, w_uv_t);
            check(ok.has_value() && ov.has_value(), "active-memory check absorb must dispatch");
            mx::eval(*ok, *ov);
            mx::synchronize();
        }
        const size_t active_after = mx::get_active_memory();
        check(active_after == active_before,
              "mla_absorb_rows leaked active memory: delta=" +
                  std::to_string(static_cast<int64_t>(active_after) - static_cast<int64_t>(active_before)));
    }

    std::puts("PASS mla_absorb_uk/uv_rows R=2..8 0-ULP, 4B-slice, qNaN/Inf isolation, R=1/9/ENV/CPU guards, dActive=0B");
}

struct ScopedVar {
    const char* name;
    std::optional<std::string> prev;
    ScopedVar(const char* n, const char* v) : name(n) {
        if (const char* cur = std::getenv(n)) prev = cur;
        setenv(n, v, 1);
    }
    ~ScopedVar() {
        if (prev) setenv(name, prev->c_str(), 1);
        else unsetenv(name);
    }
};

struct ScopedCpu {
    mx::Device prev = mx::default_device();
    ScopedCpu() { mx::set_default_device(mx::Device::cpu); }
    ~ScopedCpu() { mx::set_default_device(prev); }
};

// Returns `x` as a packed view that starts 4 bytes into its buffer.
Array offset_4b(const Array& x) {
    const int lead = 4 / static_cast<int>(x.itemsize());
    const int count = static_cast<int>(x.size());
    Array flat = mx::contiguous(mx::concatenate(
        {mx::zeros({lead}, x.dtype()), mx::reshape(x, {count}), mx::zeros({lead}, x.dtype())}, 0));
    mx::eval(flat);
    Array out = mx::reshape(mx::slice(flat, {lead}, {lead + count}), x.shape());
    mx::eval(out);
    check(out.flags().row_contiguous && out.offset() == 4u &&
              reinterpret_cast<uintptr_t>(out.data<uint8_t>()) % 16u == 4u,
          "the shifted input must be a packed view at byte 4");
    return out;
}

bool bytes_equal(const Array& a, const Array& b) {
    const Array ac = mx::contiguous(a);
    const Array bc = mx::contiguous(b);
    mx::eval(ac, bc);
    return ac.shape() == bc.shape() && ac.dtype() == bc.dtype() &&
        std::memcmp(ac.data<uint8_t>(), bc.data<uint8_t>(), ac.nbytes()) == 0;
}

void test_latent_kv_pack_0ulp_and_guards(std::mt19937& rng) {
    const auto bf16 = [&](const mx::Shape& shape, float amplitude) {
        Array x = mx::contiguous(mx::astype(random_array(shape, rng, amplitude), mx::bfloat16));
        mx::eval(x);
        return x;
    };
    const auto stock = [](const Array& c, const Array& k) {
        const ScopedVar off("VESPERFORGE_BAILING_KV_PACK", "0");
        const uint64_t before = bailing_kv_pack_dispatch_count();
        Array out = pack_latent_kv_q8(c, k);
        check(bailing_kv_pack_dispatch_count() == before, "KV_PACK=0 must not launch the pack kernel");
        return out;
    };
    const auto compare = [&](const Array& c, const Array& k, const std::string& label) {
        const uint64_t before = bailing_kv_pack_dispatch_count();
        const Array got = pack_latent_kv_q8(c, k);
        check(bailing_kv_pack_dispatch_count() == before + 1u, label + " must launch one pack kernel");
        check(bytes_equal(got, stock(c, k)), label + " must match the stock pack at 0 ULP");
    };

    for (const auto& [rank, rope_dim] : {std::pair{512, 64}, std::pair{64, 16}}) {
        for (const int rows : {1, 2, 7, 8, 33, 2048}) {
            for (const float amplitude : {1e-9f, 0.25f, 300.0f}) {
                compare(bf16({rows, rank}, amplitude), bf16({rows, rope_dim}, 0.25f),
                        "pack rows=" + std::to_string(rows) + " rank=" + std::to_string(rank));
            }
        }
    }
    const Array c = bf16({5, 512}, 0.25f);
    const Array k = bf16({5, 64}, 0.25f);
    compare(offset_4b(c), offset_4b(k), "pack from a 4-byte offset");
    compare(mx::transpose(bf16({512, 5}, 0.25f)), mx::transpose(bf16({64, 5}, 0.25f)), "pack from a transpose");
    compare(mx::zeros({5, 512}, mx::bfloat16), k, "pack of zero rows");

    // Ties, signed zeros and non-finite values. A bad value stays inside its 32-value block.
    {
        std::vector<float> values(3 * 512);
        for (size_t i = 0; i < values.size(); ++i) {
            values[i] = static_cast<float>(static_cast<int>(i % 509) - 254) * 0.5f;
        }
        values[0] = -0.0f;
        const Array clean = mx::astype(Array(values.data(), {3, 512}, mx::float32), mx::bfloat16);
        compare(clean, mx::slice(k, {0, 0}, {3, 64}), "pack of ties and signed zeros");
        const float inf = std::numeric_limits<float>::infinity();
        values[512 + 40] = std::numeric_limits<float>::quiet_NaN();
        values[512 + 100] = inf;
        values[512 + 200] = -inf;
        const Array bad = mx::astype(Array(values.data(), {3, 512}, mx::float32), mx::bfloat16);
        compare(bad, mx::slice(k, {0, 0}, {3, 64}), "pack of qNaN and Inf");
        const Array got_clean = pack_latent_kv_q8(clean, mx::slice(k, {0, 0}, {3, 64}));
        const Array got_bad = pack_latent_kv_q8(bad, mx::slice(k, {0, 0}, {3, 64}));
        for (const auto& [start, stop] : {std::pair{0, 32}, std::pair{128, 192}, std::pair{224, 512}}) {
            check(bytes_equal(mx::slice(got_bad, {1, start}, {2, stop}), mx::slice(got_clean, {1, start}, {2, stop})),
                  "a non-finite value must stay inside its block");
        }
        for (const int row : {0, 2}) {
            check(bytes_equal(mx::slice(got_bad, {row, 0}, {row + 1, 672}),
                              mx::slice(got_clean, {row, 0}, {row + 1, 672})),
                  "a non-finite value must stay inside its row");
        }
    }

    // Appends that cross pages keep both modes byte exact and leave a held snapshot unchanged.
    const Array c_long = bf16({23, 512}, 0.25f);
    const Array k_long = bf16({23, 64}, 0.25f);
    for (const auto mode : {LatentKvMode::bf16, LatentKvMode::q8_0}) {
        PagedLatentKvPool pool(latent, rope, 8, 64, mode);
        pool.append(mx::slice(c_long, {0, 0}, {5, 512}), mx::slice(k_long, {0, 0}, {5, 64}));
        const PagedLatentKvPool held = pool;
        const auto page = [&](const PagedLatentKvPool& p, size_t index, int rows) {
            Array out = mode == LatentKvMode::bf16 ? p.read_page_packed_bf16(index, rows)
                                                   : p.read_page_q8_packed(index, rows);
            return mx::copy(out);
        };
        const Array before = page(held, 0, 8);
        mx::eval(before);
        pool.append(mx::slice(c_long, {5, 0}, {23, 512}), mx::slice(k_long, {5, 0}, {23, 64}));
        check(bytes_equal(page(held, 0, 8), before), "an append must not change a held page");
        for (int start = 0; start < 23; start += 8) {
            const int stop = std::min(start + 8, 23);
            const Array cs = mx::slice(c_long, {start, 0}, {stop, 512});
            const Array ks = mx::slice(k_long, {start, 0}, {stop, 64});
            const Array ref = mode == LatentKvMode::bf16 ? mx::concatenate({cs, ks}, -1) : stock(cs, ks);
            check(bytes_equal(page(pool, static_cast<size_t>(start / 8), stop - start), ref),
                  "a paged append must match the stock pack");
        }
    }

    {
        const uint64_t before = bailing_kv_pack_dispatch_count();
        {
            const PauseKvPackDispatchCounter pause;
            mx::eval(pack_latent_kv_q8(c, k));
        }
        (void)pack_latent_kv_q8(mx::astype(c, mx::float32), k);
        {
            const ScopedCpu cpu;
            mx::eval(pack_latent_kv_q8(c, k));
        }
        check(bailing_kv_pack_dispatch_count() == before,
              "paused, FP32 and CPU packs must not change the dispatch count");
    }
    std::puts("PASS latent KV pack: 0 ULP, 4-byte offsets, non-finite blocks, pages, snapshots and guards");
}

void test_mla_absorb_lanes_0ulp_and_guards(std::mt19937& rng) {
    const auto ready = [](Array x) {
        x = mx::contiguous(x);
        mx::eval(x);
        return x;
    };
    struct Inputs {
        Array q, q_pe, gate, w_uk, w_uv_t;
        std::vector<Array> latents;
        std::vector<int> ends;
    };
    const auto make = [&](int heads, const std::vector<int>& lane_rows) {
        std::vector<int> ends{0};
        std::vector<Array> latents;
        for (const int rows : lane_rows) {
            ends.push_back(ends.back() + rows);
            latents.push_back(ready(random_array({heads, rows, latent}, rng, 0.5f)));
        }
        const int rows = ends.back();
        return Inputs{ready(mx::astype(random_array({rows, heads, 192}, rng, 0.5f), mx::bfloat16)),
                      ready(mx::astype(random_array({rows, heads, rope}, rng, 0.5f), mx::bfloat16)),
                      ready(random_array({rows, heads}, rng, 1.0f)),
                      ready(random_array({heads, 128, latent}, rng, 0.1f)),
                      ready(random_array({heads, latent, 128}, rng, 0.1f)), std::move(latents), std::move(ends)};
    };
    const auto supported = [](const Inputs& in) {
        return mla_absorb_lanes_supported(in.q, in.q_pe, in.gate, in.w_uk, in.w_uv_t, in.ends);
    };
    // Rows compare with stock single-row products unless `skip_row` names a poisoned one.
    const auto compare = [&](const Inputs& in, const std::string& label, int skip_row = -1) {
        check(supported(in), label + " must be supported");
        const int heads = in.w_uk.shape(0);
        const uint64_t before = bailing_mla_absorb_lanes_dispatch_count();
        const auto queries = mla_absorb_uk_rows_lanes(in.q, in.q_pe, in.w_uk, in.ends);
        const Array out = mla_absorb_uv_rows_lanes(in.latents, in.gate, in.w_uv_t, in.ends);
        check(bailing_mla_absorb_lanes_dispatch_count() == before + 2u, label + " must launch two kernels");
        for (size_t i = 0; i + 1 < in.ends.size(); ++i) {
            for (int row = in.ends[i]; row < in.ends[i + 1]; ++row) {
                if (row == skip_row) continue;
                const int local = row - in.ends[i];
                const auto head_major = [&](const Array& x, int dim) {
                    return mx::transpose(mx::astype(mx::slice(x, {row, 0, 0}, {row + 1, heads, dim}), mx::float32),
                                         {1, 0, 2});
                };
                const auto lane_row = [&](const Array& x) {
                    return mx::slice(x, {0, local, 0}, {heads, local + 1, x.shape(2)});
                };
                const std::string where = label + " row " + std::to_string(row);
                check(bytes_equal(lane_row(queries[i].first), mx::matmul(head_major(in.q, 128), in.w_uk)),
                      where + " uk mismatch");
                check(bytes_equal(lane_row(queries[i].second), head_major(in.q_pe, rope)), where + " rope mismatch");
                const Array gated = lane_row(in.latents[i]) *
                    mx::reshape(mx::slice(in.gate, {row, 0}, {row + 1, heads}), {heads, 1, 1});
                const Array ref = mx::astype(mx::reshape(mx::matmul(gated, in.w_uv_t), {1, heads * 128}), mx::bfloat16);
                const Array got = mx::slice(out, {row, 0}, {row + 1, heads * 128});
                check(bytes_equal(got, ref), where + " uv mismatch");
                check(mx::all(mx::isfinite(got)).item<bool>(), where + " must stay finite");
            }
        }
    };

    const std::vector<std::vector<int>> shapes{
        {1, 1}, {1, 2}, {1, 1, 1, 1}, {2, 3}, {2, 2, 2}, {1, 3, 2, 1}, {2, 2, 2, 2}, {8, 1},
        {1, 8, 2}, {3, 3, 3, 3}, {5, 8}, {4, 4, 4, 4}, {8, 1, 7, 1}, {8, 8, 5}, {8, 8, 8, 1}, {8, 8, 8, 8}};
    for (const auto& lanes : shapes) {
        for (const int heads : {16, 32, 64}) {
            std::string label = "lanes H=" + std::to_string(heads) + " rows";
            for (const int rows : lanes) label += " " + std::to_string(rows);
            compare(make(heads, lanes), label);
        }
    }

    // Every input starts at byte 4 of its buffer.
    for (const auto& lanes : {std::vector<int>{2, 2, 2, 2}, std::vector<int>{3, 8, 1}}) {
        Inputs in = make(16, lanes);
        for (Array* x : {&in.q, &in.q_pe, &in.gate, &in.w_uk, &in.w_uv_t}) *x = offset_4b(*x);
        for (Array& x : in.latents) x = offset_4b(x);
        compare(in, "lanes from 4-byte offsets");
    }
    {
        // Strided inputs are packed first.
        Inputs in = make(16, {2, 3});
        in.q = mx::transpose(ready(mx::transpose(in.q, {1, 0, 2})), {1, 0, 2});
        in.gate = mx::transpose(ready(mx::transpose(in.gate)));
        in.latents[1] = mx::transpose(ready(mx::transpose(in.latents[1], {1, 0, 2})), {1, 0, 2});
        compare(in, "lanes from strided inputs");
    }

    // Non-finite values in one row leave every other row finite and exact.
    for (const auto& lanes : {std::vector<int>{2, 2, 2, 2}, std::vector<int>{4, 4, 4, 4}}) {
        const float inf = std::numeric_limits<float>::infinity();
        for (const float value : {std::numeric_limits<float>::quiet_NaN(), inf, -inf}) {
            Inputs in = make(16, lanes);
            const int row = in.ends[1];
            const Array bad(value);
            in.q = ready(mx::slice_update(in.q, mx::full({1, 16, 192}, bad, mx::bfloat16), {row, 0, 0}, {row + 1, 16, 192}));
            in.q_pe = ready(mx::slice_update(in.q_pe, mx::full({1, 16, rope}, bad, mx::bfloat16), {row, 0, 0}, {row + 1, 16, rope}));
            in.gate = ready(mx::slice_update(in.gate, mx::full({1, 16}, bad, mx::float32), {row, 0}, {row + 1, 16}));
            in.latents[1] = ready(mx::slice_update(in.latents[1], mx::full({16, 1, latent}, bad, mx::float32),
                                                  {0, 0, 0}, {16, 1, latent}));
            compare(in, "lanes beside a non-finite row", row);
        }
    }

    // Guards decline without a launch.
    {
        const Inputs in = make(16, {2, 2});
        const uint64_t before = bailing_mla_absorb_lanes_dispatch_count();
        for (const char* name : {"VESPERFORGE_BAILING_MLA_ABSORB_LANES", "VESPERFORGE_BAILING_MLA_ABSORB_ROWS"}) {
            const ScopedVar off(name, "0");
            check(!supported(in), std::string(name) + "=0 must decline lanes");
        }
        {
            const ScopedCpu cpu;
            check(!supported(in), "a CPU device must decline lanes");
        }
        check(!supported(make(8, {2, 2})), "fewer than 16 heads must decline lanes");
        check(!supported(make(16, {4})), "one lane must decline lanes");
        check(!supported(make(16, {9, 1})), "a lane of 9 rows must decline lanes");
        check(!supported(make(16, {1, 1, 1, 1, 1})), "five lanes must decline lanes");
        Inputs wide = in;
        wide.q = mx::astype(in.q, mx::float32);
        check(!supported(wide), "FP32 queries must decline lanes");
        check(bailing_mla_absorb_lanes_dispatch_count() == before, "guards and probes must not count launches");

        mx::synchronize();
        const size_t active = mx::get_active_memory();
        {
            const PauseMlaAbsorbRowsDispatchCounter pause;
            for (const auto& lane : mla_absorb_uk_rows_lanes(in.q, in.q_pe, in.w_uk, in.ends)) {
                mx::eval(lane.first, lane.second);
            }
            mx::eval(mla_absorb_uv_rows_lanes(in.latents, in.gate, in.w_uv_t, in.ends));
            mx::synchronize();
        }
        check(bailing_mla_absorb_lanes_dispatch_count() == before, "a paused launch must not count");
        check(mx::get_active_memory() == active, "lane absorption kept memory");
    }
    std::puts("PASS MLA lane absorption: 0 ULP for 2..32 rows, 4-byte offsets, non-finite rows and guards");
}

void test_bound_decode_reduction(std::mt19937& rng) {
    using namespace mla_decode_detail;
    constexpr int heads = 32;
    const auto pool = make_pool(256 * 4, 4, LatentKvMode::bf16, rng);
    const auto q = random_array({heads, 4, latent}, rng);
    const auto p = random_array({heads, 4, rope}, rng);
    const auto q1 = query_slice(q, 0, 1);
    const auto p1 = query_slice(p, 0, 1);
    const bool nax = mx::metal::is_nax_available();
    const std::array<const PagedLatentKvPool*, 4> pools{&pool, &pool, &pool, &pool};
    std::vector<Array> tail;
    for (int pages : {1, 6, 7, 21, 22, 23, 44, 45, 255, 256}) {
        const int start = pages * 4 - 1;
        const auto single = run(q1, p1, pool, start, scale, nax);
        const auto direct = run(q1, p1, pool, start, scale, nax, &tail);
        check(bits_equal(single, direct), "bound decode single-row page boundary");
        const std::array starts{0, start / 3, start / 2, start};
        std::vector<Array> expected;
        for (int lane = 0; lane < 4; ++lane) {
            expected.push_back(run(query_slice(q, lane, 1), query_slice(p, lane, 1),
                                   pool, starts[lane], scale, nax));
        }
        const auto actual = run_batch(q, p, pools, starts, scale, nax);
        check(bits_equal(mx::concatenate(expected, 1), actual), "bound decode batched page boundary");
    }

    const mx::Shape shape{4, 2, latent};
    constexpr int rows = 8;
    std::vector<float> storage(1 + rows * latent, -0.0f);
    for (int row = 0; row < rows; ++row) {
        const std::array poison{std::numeric_limits<float>::quiet_NaN(),
                                std::numeric_limits<float>::infinity(),
                                -std::numeric_limits<float>::infinity(),
                                std::numeric_limits<float>::denorm_min(), -0.0f};
        std::fill_n(storage.data() + 1 + row * latent, latent, poison[row % poison.size()]);
    }
    const auto offset = mx::reshape(mx::slice(
        Array(storage.data(), {1 + rows * latent}, mx::float32), {1}, {1 + rows * latent}),
        {1, 4, 2, latent});
    const auto regular = mx::ones({1, 4, 2, latent}, mx::float32);
    const auto maxima = mx::zeros({1, 4, 2}, mx::float32);
    const auto counts = mx::ones({1, 4, 2}, mx::float32);
    const auto masked = Array({1.f, 1.f, 1.f, 1.f, 1.f, 0.f, 1.f, 1.f}, {1, 4, 2});
    const std::vector<std::vector<Array>> rounds{{offset, maxima, masked}, {regular, maxima, counts}};
    const auto legacy = vf::metal_kernel("vf_bailing_mla_reduce",
        {"part_o", "part_m", "part_l", "dims"}, {"out"}, reduce_source);
    const auto expected = legacy({mx::concatenate({offset, regular}, 0),
                                  mx::concatenate({maxima, maxima}, 0),
                                  mx::concatenate({masked, counts}, 0), Array({rows, 2})},
                                 {shape}, {mx::float32}, {128, rows, 1}, {128, 1, 1},
                                 {}, std::nullopt, false, {})[0];
    check(bits_equal(expected, bound_reduce(rounds, shape, true)),
          "bound decode offset and nonfinite row isolation");
    mx::eval(bound_reduce(rounds, shape, false));

    // A three-super-batch group submits when the fourth starts. The final
    // group hands its pending outputs to the next lane.
    const auto packed_query = mx::zeros({64, 4, latent}, mx::float32);
    BoundDecode first(packed_query, 256, 1048576, 1024, 1, &tail, true);
    const auto partial = mx::ones({256, 516}, mx::float32);
    for (int batch = 0; batch < 5; ++batch) {
        const auto& query = first.query();
        check(query.id() == packed_query.id() ? batch < 3 : batch >= 3, "bound decode submit boundary");
        first.push(mx::add(partial, Array(float(batch))));
    }
    const auto output = first.finish(packed_query.shape());
    check(tail.size() == 2, "bound decode tail group");
    const auto short_lane = run(q1, p1, pool, 0, scale, nax, &tail);
    check(tail.size() == 2, "short lane must preserve the pending tail");
    mx::eval(tail);
    check(tail[0].is_available() && tail[1].is_available(), "bound decode deferred tail drain");
    mx::eval(output, short_lane);

    const auto empty = run_batch(q, p, {}, {}, scale, false);
    check(empty.size() == 0, "empty bound decode guard");
    const auto small_q = mx::slice(q, {0, 0, 0}, {1, 4, latent});
    const auto small_p = mx::slice(p, {0, 0, 0}, {1, 4, rope});
    const std::array small_starts{0, 20, 50, 100};
    std::vector<Array> small_expected;
    for (int lane = 0; lane < 4; ++lane) {
        small_expected.push_back(run(query_slice(small_q, lane, 1), query_slice(small_p, lane, 1),
                                     pool, small_starts[lane], scale, false));
    }
    check(bits_equal(mx::concatenate(small_expected, 1),
                     run_batch(small_q, small_p, pools, small_starts, scale, false)),
          "bound decode small statistics fallback");
    std::puts("PASS bound MLA decode page boundaries, row isolation, scheduling and guards");
}

void test_bound_decode_pipe_gate(std::mt19937& rng) {
    using namespace mla_decode_detail;
    struct ScopedEnv {
        const char* name;
        bool had = false;
        std::string prev;
        ScopedEnv(const char* key, const char* value) : name(key) {
            if (const char* cur = std::getenv(name)) {
                had = true;
                prev = cur;
            }
            if (value) setenv(name, value, 1);
            else unsetenv(name);
        }
        ~ScopedEnv() {
            if (had) setenv(name, prev.c_str(), 1);
            else unsetenv(name);
        }
    };

    constexpr const char* kPipeEnv = "VESPERFORGE_BAILING_MLA_DECODE_PIPE";
    constexpr size_t kGiB = 1024ull * 1024 * 1024;
    constexpr size_t kLowBytes = 48ull * 1024 * 1024;
    constexpr size_t kHighBytes = 384ull * 1024 * 1024;
    constexpr size_t kTightWs = 36ull * kGiB;

    // 1. Tri-state env switch x working_set_bytes threshold matrix.
    const std::array<size_t, 7> working_sets{
        0, 16 * kGiB, 32 * kGiB, kTightWs - 1, kTightWs, 64 * kGiB, 512 * kGiB};
    const std::array<std::pair<const char*, int>, 5> env_modes{{
        {"0", 0}, {"1", 1}, {nullptr, -1}, {"", -1}, {"auto", -1}
    }};

    const auto q_1m_q1 = mx::zeros({64, 1, latent}, mx::float32);
    const auto q_1m_q2 = mx::zeros({64, 2, latent}, mx::float32);
    const auto q_1m_w4 = mx::zeros({64, 4, latent}, mx::float32);
    const auto q_1m_q3 = mx::zeros({64, 3, latent}, mx::float32);
    constexpr int k1MPages = 256;
    constexpr int k1MTotal = 1048576;
    constexpr int kBlockRows = 1024;

    for (const auto& [env_val, expected_mode] : env_modes) {
        ScopedEnv guard(kPipeEnv, env_val);
        check(bailing_mla_decode_pipe_mode() == expected_mode,
              "bailing_mla_decode_pipe_mode mismatch");
        for (size_t ws : working_sets) {
            const size_t expected_min =
                (expected_mode == 1 || (expected_mode < 0 && ws > 0 && ws < kTightWs))
                    ? kLowBytes
                    : kHighBytes;
            check(bailing_mla_decode_pipe_min_bytes(expected_mode, ws) == expected_min,
                  "bailing_mla_decode_pipe_min_bytes mismatch");
            const std::string tag =
                " mode=" + std::to_string(expected_mode) + " ws=" + std::to_string(ws);
            // At or below batch_pages, pipe_group_size must always return 0.
            check(pipe_group_size(q_1m_q3, batch_pages, k1MTotal, kBlockRows, 1, ws) == 0,
                  "pages <= batch_pages must stay unchained" + tag);
            if (expected_mode == 0) {
                check(pipe_group_size(q_1m_q1, k1MPages, k1MTotal, kBlockRows, 1, ws) == 0,
                      "mode=0 must disable pipe for 1M q=1" + tag);
                check(pipe_group_size(q_1m_q2, k1MPages, k1MTotal, kBlockRows, 1, ws) == 0,
                      "mode=0 must disable pipe for 1M q=2" + tag);
                check(pipe_group_size(q_1m_w4, k1MPages, k1MTotal, kBlockRows, 4, ws) == 0,
                      "mode=0 must disable pipe for 1M W=4" + tag);
                check(pipe_group_size(q_1m_q3, k1MPages, k1MTotal, kBlockRows, 1, ws) == 0,
                      "mode=0 must disable pipe at 384 MiB" + tag);
            } else if (expected_min == kLowBytes) {
                check(pipe_group_size(q_1m_q1, k1MPages, k1MTotal, kBlockRows, 1, ws) == 3,
                      "1M q=1 (128 MiB) must chain under 48 MiB threshold" + tag);
                check(pipe_group_size(q_1m_q2, k1MPages, k1MTotal, kBlockRows, 1, ws) == 3,
                      "1M q=2 (256 MiB) must chain under 48 MiB threshold" + tag);
                check(pipe_group_size(q_1m_w4, k1MPages, k1MTotal, kBlockRows, 4, ws) == 2,
                      "1M W=4 (128 MiB/lane) must chain with group=2 under 48 MiB threshold" + tag);
                check(pipe_group_size(q_1m_q1, k1MPages, 383 * kBlockRows, kBlockRows, 1, ws) == 0,
                      "below 48 MiB must stay unchained" + tag);
                check(pipe_group_size(q_1m_q1, k1MPages, 384 * kBlockRows, kBlockRows, 1, ws) == 3,
                      "inclusive 48 MiB threshold must chain" + tag);
            } else {
                check(pipe_group_size(q_1m_q1, k1MPages, k1MTotal, kBlockRows, 1, ws) == 0,
                      "1M q=1 (128 MiB) must stay unchained under 384 MiB threshold" + tag);
                check(pipe_group_size(q_1m_q2, k1MPages, k1MTotal, kBlockRows, 1, ws) == 0,
                      "1M q=2 (256 MiB) must stay unchained under 384 MiB threshold" + tag);
                check(pipe_group_size(q_1m_w4, k1MPages, k1MTotal, kBlockRows, 4, ws) == 2,
                      "1M W=4 (512 MiB total) must chain with group=2 under 256 MiB multi-lane threshold" + tag);
                check(pipe_group_size(q_1m_w4, k1MPages, 384 * kBlockRows, kBlockRows, 4, ws) == 0,
                      "W=4 at 192 MiB total must stay unchained under 256 MiB multi-lane threshold" + tag);
                check(pipe_group_size(q_1m_w4, k1MPages, 512 * kBlockRows, kBlockRows, 4, ws) == 2,
                      "W=4 at 256 MiB total must chain with group=2 under 256 MiB multi-lane threshold" + tag);
                check(pipe_group_size(q_1m_q3, k1MPages, 1023 * kBlockRows, kBlockRows, 1, ws) == 0,
                      "below 384 MiB must stay unchained" + tag);
                check(pipe_group_size(q_1m_q3, k1MPages, k1MTotal, kBlockRows, 1, ws) == 3,
                      "inclusive 384 MiB threshold must chain" + tag);
            }
        }
    }

    // 2. Real GPU cross-super-batch parity and fence counter assertions.
    // 384 pages x 256 rows = 98304 rows (18 super-batches <= bound_supers=24).
    // With heads=64 and block_rows=256: W=1 q=1 is 48 MiB, W=1 q=2 is 96 MiB, W=4 q=1 is 48 MiB/lane.
    constexpr int heads = 64;
    constexpr int cap = 256;
    constexpr int np = 384;
    constexpr int total_rows = np * cap;
    const auto pool = make_pool(total_rows, cap, LatentKvMode::q8_0, rng);
    const auto qa4 = random_array({heads, 4, latent}, rng, 0.5f);
    const auto qp4 = random_array({heads, 4, rope}, rng, 0.5f);
    mx::eval(qa4, qp4);
    const bool nax = mx::metal::is_nax_available();
    const size_t host_ws = bailing_mla_decode_working_set_bytes();
    const bool auto_chains = host_ws > 0 && host_ws < kTightWs;

    const auto run_w1 = [&](int q_len) {
        const auto qa = query_slice(qa4, 0, q_len);
        const auto qp = query_slice(qp4, 0, q_len);
        const int start_pos = total_rows - q_len;
        const Array ref_pipe1 = [&] {
            ScopedEnv env(kPipeEnv, "1");
            std::vector<Array> tail;
            const uint64_t f0 = bailing_mla_decode_pipe_fences;
            Array out = run(qa, qp, pool, start_pos, scale, nax, &tail, true);
            const uint64_t df = bailing_mla_decode_pipe_fences - f0;
            check(df > 0, "PIPE=1 must emit pipe fences for W=1 q=" + std::to_string(q_len));
            check(!tail.empty(), "PIPE=1 defer_tail must populate lane_tail");
            mx::eval(tail);
            mx::eval(out);
            return out;
        }();
        {
            ScopedEnv env(kPipeEnv, "0");
            std::vector<Array> tail;
            const uint64_t f0 = bailing_mla_decode_pipe_fences;
            Array out = run(qa, qp, pool, start_pos, scale, nax, &tail, true);
            const uint64_t df = bailing_mla_decode_pipe_fences - f0;
            check(df == 0, "PIPE=0 must emit zero pipe fences for W=1 q=" + std::to_string(q_len));
            check(tail.empty(), "PIPE=0 must keep lane_tail empty");
            mx::eval(out);
            check(bits_equal(ref_pipe1, out), "PIPE=0 0-ULP mismatch for W=1 q=" + std::to_string(q_len));
        }
        {
            ScopedEnv env(kPipeEnv, "auto");
            std::vector<Array> tail;
            const uint64_t f0 = bailing_mla_decode_pipe_fences;
            Array out = run(qa, qp, pool, start_pos, scale, nax, &tail, true);
            const uint64_t df = bailing_mla_decode_pipe_fences - f0;
            if (auto_chains) {
                check(df > 0, "PIPE=auto on tight working set must emit pipe fences");
                check(!tail.empty(), "PIPE=auto on tight working set must populate lane_tail");
                mx::eval(tail);
            } else {
                check(df == 0, "PIPE=auto on >=36 GiB working set must emit zero pipe fences");
                check(tail.empty(), "PIPE=auto on >=36 GiB working set must keep lane_tail empty");
            }
            mx::eval(out);
            check(bits_equal(ref_pipe1, out), "PIPE=auto 0-ULP mismatch for W=1 q=" + std::to_string(q_len));
        }
    };
    run_w1(1);
    run_w1(2);

    // W=4 batched cross-super-batch parity and fence checks.
    const std::array<const PagedLatentKvPool*, 4> pools{&pool, &pool, &pool, &pool};
    const std::array<int, 4> starts{total_rows - 1, total_rows - 1, total_rows - 1, total_rows - 1};
    const Array batch_pipe1 = [&] {
        ScopedEnv env(kPipeEnv, "1");
        const uint64_t f0 = bailing_mla_decode_pipe_fences;
        Array out = run_batch(qa4, qp4, pools, starts, scale, nax);
        const uint64_t df = bailing_mla_decode_pipe_fences - f0;
        check(df > 0, "PIPE=1 must emit pipe fences for W=4");
        mx::eval(out);
        return out;
    }();
    {
        ScopedEnv env(kPipeEnv, "0");
        const uint64_t f0 = bailing_mla_decode_pipe_fences;
        Array out = run_batch(qa4, qp4, pools, starts, scale, nax);
        const uint64_t df = bailing_mla_decode_pipe_fences - f0;
        check(df == 0, "PIPE=0 must emit zero pipe fences for W=4");
        mx::eval(out);
        check(bits_equal(batch_pipe1, out), "PIPE=0 0-ULP mismatch for W=4");
    }
    {
        ScopedEnv env(kPipeEnv, "auto");
        const uint64_t f0 = bailing_mla_decode_pipe_fences;
        Array out = run_batch(qa4, qp4, pools, starts, scale, nax);
        const uint64_t df = bailing_mla_decode_pipe_fences - f0;
        if (auto_chains) {
            check(df > 0, "PIPE=auto on tight working set must emit pipe fences for W=4");
        } else {
            check(df == 0, "PIPE=auto on >=36 GiB working set must emit zero pipe fences for W=4");
        }
        mx::eval(out);
        check(bits_equal(batch_pipe1, out), "PIPE=auto 0-ULP mismatch for W=4");
    }
    // 3. Fence-free single-group async launch (pages=64, total=262144, q=2, defer_tail=false, lane_tail=nullptr).
    {
        ScopedEnv env_auto(kPipeEnv, "auto");
        for (size_t ws : working_sets) {
            check(pipe_group_size(q_1m_q2, 64, 262144, kBlockRows, 1, ws, true) == 3,
                  "fence-free single-group 256K q=2 must keep group_size=3");
            if (ws == 0 || ws >= kTightWs) {
                check(pipe_group_size(q_1m_q2, 64, 262144, kBlockRows, 1, ws, false) == 0,
                      "non-fence-free 256K q=2 must stay unchained at >=36 GiB");
            }
        }
        ScopedEnv env_off(kPipeEnv, "0");
        check(pipe_group_size(q_1m_q2, 64, 262144, kBlockRows, 1, 64 * kGiB, true) == 0,
              "mode=0 must disable fence-free single-group async launch");
    }
    {
        constexpr int k256KRows = 262144;
        PagedLatentKvPool pool_256k(latent, rope, page_rows, k256KRows, LatentKvMode::q8_0);
        const Array c_page = mx::astype(random_array({page_rows, latent}, rng, 0.25f), mx::bfloat16);
        const Array pe_page = mx::astype(random_array({page_rows, rope}, rng, 0.25f), mx::bfloat16);
        mx::eval(c_page, pe_page);
        for (int start = 0; start < k256KRows; start += page_rows) {
            pool_256k.append(c_page, pe_page);
            std::vector<Array> roots;
            pool_256k.retain_append_roots(start, roots);
            mx::eval(roots);
        }
        const auto qa2 = query_slice(qa4, 0, 2);
        const auto qp2 = query_slice(qp4, 0, 2);
        const Array ref_256k = [&] {
            ScopedEnv env(kPipeEnv, "0");
            const uint64_t f0 = bailing_mla_decode_pipe_fences;
            Array out = run(qa2, qp2, pool_256k, k256KRows - 2, scale, nax, nullptr, false);
            check(bailing_mla_decode_pipe_fences - f0 == 0, "256K q=2 PIPE=0 must emit zero fences");
            mx::eval(out);
            return out;
        }();
        {
            ScopedEnv env(kPipeEnv, "auto");
            check(pipe_group_size(qa2, 64, k256KRows, kBlockRows, 1, host_ws, true) == 3,
                  "256K q=2 PIPE=auto fence-free single-group must select group_size=3");
            const uint64_t f0 = bailing_mla_decode_pipe_fences;
            Array out = run(qa2, qp2, pool_256k, k256KRows - 2, scale, nax, nullptr, false);
            check(bailing_mla_decode_pipe_fences - f0 == 0,
                  "256K q=2 PIPE=auto fence-free single-group must emit zero fences");
            mx::eval(out);
            check(bits_equal(ref_256k, out), "256K q=2 PIPE=auto 0-ULP mismatch");
        }
    }
    std::printf("PASS bound MLA decode pipe gate (working_set=%.1f GiB, 0-ULP)\n",
                double(host_ws) / double(kGiB));
}

void test_mla_decode_batch_long_context_0ulp_and_guards(std::mt19937& rng) {
    constexpr int heads = 32;
    constexpr int nope = 128;
    constexpr int cap = 256;
    const Array w_uk = random_array({heads, nope, latent}, rng, 0.08f);
    const Array w_uv_t = random_array({heads, latent, nope}, rng, 0.08f);
    mx::eval(w_uk, w_uv_t);

    auto run_case = [&](LatentKvMode mode, const std::vector<int>& lane_pages,
                        uint64_t expected_long_hits, const std::string& label) {
        const int width = static_cast<int>(lane_pages.size());
        std::vector<PagedLatentKvPool> pools;
        std::vector<const PagedLatentKvPool*> ptrs;
        std::vector<int> starts;
        pools.reserve(static_cast<size_t>(width));
        ptrs.reserve(static_cast<size_t>(width));
        starts.reserve(static_cast<size_t>(width));
        for (int w = 0; w < width; ++w) {
            const int rows = lane_pages[static_cast<size_t>(w)] * cap;
            pools.push_back(make_pool(rows, cap, mode, rng));
            starts.push_back(rows - 1);
        }
        for (int w = 0; w < width; ++w) {
            ptrs.push_back(&pools[static_cast<size_t>(w)]);
        }
        const Array qn = mx::astype(random_array({width, heads, nope}, rng, 0.5f), mx::bfloat16);
        const Array qp = mx::astype(random_array({width, heads, rope}, rng, 0.5f), mx::bfloat16);
        const Array g_gate = mx::sigmoid(random_array({width, heads}, rng, 0.5f));
        mx::eval(qn, qp, g_gate);

        Array out_off(0.0f);
        {
            const ScopedVar long_off("VESPERFORGE_BAILING_MLA_DECODE_BATCH_LONG", "0");
            const uint64_t c0 = bailing_mla_decode_batch_dispatch_count();
            out_off = mla_attention_decode_batch_fused(
                qn, qp, ptrs, starts, g_gate, w_uk, w_uv_t, scale, true);
            mx::eval(out_off);
            check(bailing_mla_decode_batch_dispatch_count() == c0,
                  label + " LONG=0 must not dispatch batch kernel");
        }
        Array out_on(0.0f);
        {
            const ScopedVar long_on("VESPERFORGE_BAILING_MLA_DECODE_BATCH_LONG", "1");
            const uint64_t c0 = bailing_mla_decode_batch_dispatch_count();
            out_on = mla_attention_decode_batch_fused(
                qn, qp, ptrs, starts, g_gate, w_uk, w_uv_t, scale, true);
            mx::eval(out_on);
            check(bailing_mla_decode_batch_dispatch_count() == c0 + expected_long_hits,
                  label + " LONG=1 dispatch count mismatch");
        }
        check(bits_equal(out_on, out_off), label + " LONG=1 vs LONG=0 0-ULP mismatch");
    };

    // 1. W=4 28 pages (crosses batch_pages=22 -> multi_super + BoundDecode): +1 dispatch, 0-ULP.
    for (auto mode : {LatentKvMode::q8_0, LatentKvMode::bf16}) {
        run_case(mode, {28, 28, 28, 28}, 1u,
                 std::string("W4 28-page ") + mode_name(mode));
    }

    // 2. Mid-range (7..22 pages), skewed lanes, and W=2 long context:
    //    (16, 16, 16, 16) has max_pages <= batch_pages (22) -> falls back (+0);
    //    (28, 1, 1, 1) has batch_partials=5 == single_partials=5 -> dispatches +1;
    //    (29, 1, 1, 1) has batch_partials=6 > single_partials=5 -> falls back (+0);
    //    (50, 1, 1, 1) has batch_partials=9 > single_partials=6 -> falls back (+0);
    //    W=2 (28, 28) has batch_partials=5 > single_partials=4 -> falls back (+0).
    run_case(LatentKvMode::q8_0, {16, 16, 16, 16}, 0u, "W4 16-page mid-range fallback");
    run_case(LatentKvMode::q8_0, {28, 1, 1, 1}, 1u, "W4 skew 28/1/1/1 tie boundary");
    run_case(LatentKvMode::q8_0, {29, 1, 1, 1}, 0u, "W4 skew 29/1/1/1 fallback");
    run_case(LatentKvMode::q8_0, {50, 1, 1, 1}, 0u, "W4 skew 50/1/1/1 fallback");
    run_case(LatentKvMode::q8_0, {28, 28}, 0u, "W2 28-page fallback");

    // 3. qNaN/Inf dirty lane isolation at W=4 28 pages under LONG=1,
    //    plus VESPERFORGE_BAILING_MLA_DECODE_BATCH=0 override over LONG=1.
    {
        constexpr int W = 4;
        constexpr int pages = 28;
        constexpr int rows = pages * cap;
        std::vector<PagedLatentKvPool> pools;
        std::array<const PagedLatentKvPool*, W> ptrs{};
        std::array<int, W> starts{};
        for (int w = 0; w < W; ++w) {
            pools.push_back(make_pool(rows, cap, LatentKvMode::q8_0, rng));
            starts[static_cast<size_t>(w)] = rows - 1;
        }
        for (int w = 0; w < W; ++w) {
            ptrs[static_cast<size_t>(w)] = &pools[static_cast<size_t>(w)];
        }

        std::vector<float> qn_host(static_cast<size_t>(W * heads * nope));
        std::vector<float> qp_host(static_cast<size_t>(W * heads * rope));
        for (size_t i = 0; i < qn_host.size(); ++i) {
            qn_host[i] = static_cast<float>(static_cast<int>(i % 23) - 11) * 0.05f;
        }
        for (size_t i = 0; i < qp_host.size(); ++i) {
            qp_host[i] = static_cast<float>(static_cast<int>(i % 19) - 9) * 0.05f;
        }
        for (int h = 0; h < heads; ++h) {
            qn_host[static_cast<size_t>((1 * heads + h) * nope)] =
                std::numeric_limits<float>::quiet_NaN();
            qn_host[static_cast<size_t>((2 * heads + h) * nope)] =
                std::numeric_limits<float>::infinity();
            qn_host[static_cast<size_t>((2 * heads + h) * nope + 1)] =
                -std::numeric_limits<float>::infinity();
        }
        const Array qn = mx::astype(Array(qn_host.data(), {W, heads, nope}, mx::float32), mx::bfloat16);
        const Array qp = mx::astype(Array(qp_host.data(), {W, heads, rope}, mx::float32), mx::bfloat16);
        const Array g_gate = mx::sigmoid(random_array({W, heads}, rng, 0.5f));
        mx::eval(qn, qp, g_gate);

        Array out_on(0.0f);
        {
            const ScopedVar long_on("VESPERFORGE_BAILING_MLA_DECODE_BATCH_LONG", "1");
            const uint64_t c0 = bailing_mla_decode_batch_dispatch_count();
            out_on = mla_attention_decode_batch_fused(
                qn, qp, ptrs, starts, g_gate, w_uk, w_uv_t, scale, true);
            mx::eval(out_on);
            check(bailing_mla_decode_batch_dispatch_count() == c0 + 1u,
                  "W4 28-page qNaN/Inf test must dispatch +1 under LONG=1");
        }
        Array out_off(0.0f);
        {
            const ScopedVar long_off("VESPERFORGE_BAILING_MLA_DECODE_BATCH_LONG", "0");
            out_off = mla_attention_decode_batch_fused(
                qn, qp, ptrs, starts, g_gate, w_uk, w_uv_t, scale, true);
            mx::eval(out_off);
        }
        for (int clean_lane : {0, 3}) {
            const Array got = mx::slice(out_on, {clean_lane, 0}, {clean_lane + 1, heads * nope});
            const Array ref = mx::slice(out_off, {clean_lane, 0}, {clean_lane + 1, heads * nope});
            mx::eval(got, ref);
            check(mx::all(mx::isfinite(got)).item<bool>(),
                  "clean lane must stay finite under qNaN/Inf siblings at 28 pages");
            check(bits_equal(got, ref),
                  "clean lane must match LONG=0 at 0-ULP at 28 pages");
        }

        // Master switch BATCH=0 must override LONG=1.
        {
            const ScopedVar batch_off("VESPERFORGE_BAILING_MLA_DECODE_BATCH", "0");
            const ScopedVar long_on("VESPERFORGE_BAILING_MLA_DECODE_BATCH_LONG", "1");
            const uint64_t c0 = bailing_mla_decode_batch_dispatch_count();
            const Array out_disabled = mla_attention_decode_batch_fused(
                qn, qp, ptrs, starts, g_gate, w_uk, w_uv_t, scale, true);
            mx::eval(out_disabled);
            check(bailing_mla_decode_batch_dispatch_count() == c0,
                  "BATCH=0 must override LONG=1 with +0 dispatches");
            for (int clean_lane : {0, 3}) {
                const Array got = mx::slice(out_disabled, {clean_lane, 0}, {clean_lane + 1, heads * nope});
                const Array ref = mx::slice(out_off, {clean_lane, 0}, {clean_lane + 1, heads * nope});
                mx::eval(got, ref);
                check(bits_equal(got, ref), "BATCH=0 override 0-ULP mismatch");
            }
        }
    }

    std::puts("PASS long-context batched paged MLA decode: 28-page 0-ULP, skew/W2 fallback, qNaN/Inf isolation, BATCH=0 override");
}

void benchmark_batch_long(std::mt19937& rng) {
    struct Cell {
        const char* name;
        LatentKvMode mode;
        std::vector<int> lane_pages;
        uint64_t expected_b_hits;
    };
    const std::vector<Cell> cells{
        {"W4_32K_q8", LatentKvMode::q8_0, {8, 8, 8, 8}, 0u},
        {"W4_64K_q8", LatentKvMode::q8_0, {16, 16, 16, 16}, 0u},
        {"W4_200K_q8", LatentKvMode::q8_0, {50, 50, 50, 50}, 1u},
        {"W4_200K_bf16", LatentKvMode::bf16, {50, 50, 50, 50}, 1u},
        {"W4_1M_q8", LatentKvMode::q8_0, {256, 256, 256, 256}, 1u},
        {"W3_200K_q8", LatentKvMode::q8_0, {50, 50, 50}, 1u},
        {"W4_skew_200K_4K_q8", LatentKvMode::q8_0, {50, 1, 1, 1}, 0u},
    };

    constexpr int heads = 32;
    constexpr int nope = 128;
    const Array w_uk = random_array({heads, nope, latent}, rng, 0.08f);
    const Array w_uv_t = random_array({heads, latent, nope}, rng, 0.08f);
    mx::eval(w_uk, w_uv_t);

    auto make_fast_pool = [&](int num_pages, LatentKvMode mode) {
        const int rows = num_pages * page_rows;
        PagedLatentKvPool pool(latent, rope, page_rows, rows, mode);
        const Array c_page = mx::astype(random_array({page_rows, latent}, rng, 0.25f), mx::bfloat16);
        const Array pe_page = mx::astype(random_array({page_rows, rope}, rng, 0.25f), mx::bfloat16);
        mx::eval(c_page, pe_page);
        for (int p = 0; p < num_pages; ++p) {
            pool.append(c_page, pe_page);
            std::vector<Array> roots;
            pool.retain_append_roots(p * page_rows, roots);
            mx::eval(roots);
        }
        return pool;
    };

    std::puts("cell,mode,width,max_pages,a_ms,b_ms,speedup_pct,lat_red_pct,ulp_ok,a_peak_bytes,b_peak_bytes,delta_peak_bytes,a_dispatches,b_dispatches,swap_delta_bytes");

    for (const auto& cell : cells) {
        const auto swap_start = swap_bytes();
        const int width = static_cast<int>(cell.lane_pages.size());
        int max_pages = 0;
        std::vector<PagedLatentKvPool> pools;
        std::vector<const PagedLatentKvPool*> ptrs;
        std::vector<int> starts;
        pools.reserve(static_cast<size_t>(width));
        ptrs.reserve(static_cast<size_t>(width));
        starts.reserve(static_cast<size_t>(width));
        for (int w = 0; w < width; ++w) {
            const int np = cell.lane_pages[static_cast<size_t>(w)];
            max_pages = std::max(max_pages, np);
            pools.push_back(make_fast_pool(np, cell.mode));
            starts.push_back(np * page_rows - 1);
        }
        for (int w = 0; w < width; ++w) {
            ptrs.push_back(&pools[static_cast<size_t>(w)]);
        }

        const Array qn = mx::astype(random_array({width, heads, nope}, rng, 0.5f), mx::bfloat16);
        const Array qp = mx::astype(random_array({width, heads, rope}, rng, 0.5f), mx::bfloat16);
        const Array g_gate = mx::sigmoid(random_array({width, heads}, rng, 0.5f));
        mx::eval(qn, qp, g_gate);
        mx::synchronize();
        mx::clear_cache();

        auto run_once = [&](bool long_on) {
            const ScopedVar env("VESPERFORGE_BAILING_MLA_DECODE_BATCH_LONG", long_on ? "1" : "0");
            return mla_attention_decode_batch_fused(
                qn, qp, ptrs, starts, g_gate, w_uk, w_uv_t, scale, true);
        };

        // 0-ULP parity, dispatch counts, and peak memory comparison (isolated scopes).
        uint64_t a_hits = 0;
        size_t a_peak = 0;
        {
            mx::clear_cache();
            mx::synchronize();
            mx::reset_peak_memory();
            const uint64_t a_c0 = bailing_mla_decode_batch_dispatch_count();
            const Array out_a = run_once(false);
            mx::eval(out_a);
            mx::synchronize();
            a_hits = bailing_mla_decode_batch_dispatch_count() - a_c0;
            a_peak = mx::get_peak_memory();
        }

        uint64_t b_hits = 0;
        size_t b_peak = 0;
        {
            mx::clear_cache();
            mx::synchronize();
            mx::reset_peak_memory();
            const uint64_t b_c0 = bailing_mla_decode_batch_dispatch_count();
            const Array out_b = run_once(true);
            mx::eval(out_b);
            mx::synchronize();
            b_hits = bailing_mla_decode_batch_dispatch_count() - b_c0;
            b_peak = mx::get_peak_memory();
        }

        const bool ulp_ok = bits_equal(run_once(false), run_once(true));
        mx::synchronize();
        check(ulp_ok, std::string(cell.name) + " failed 0-ULP check");
        check(a_hits == 0u, std::string(cell.name) + " A (LONG=0) must have 0 batch dispatches");
        check(b_hits == cell.expected_b_hits,
              std::string(cell.name) + " B (LONG=1) unexpected batch dispatch count");

        // Warmup and repeat selection.
        const auto warm = [&](bool long_on) {
            const double initial = time_ms([&] { return run_once(long_on); }, 4);
            const int reps = std::clamp(static_cast<int>(120.0 / std::max(0.1, initial)), 4, 400);
            return time_ms([&] { return run_once(long_on); }, reps);
        };
        const double est_a = warm(false);
        const double est_b = warm(true);
        const int reps = std::clamp(static_cast<int>(150.0 / std::max(0.1, std::min(est_a, est_b))), 4, 400);

        auto sample = [&](bool long_on) {
            time_ms([&] { return run_once(long_on); }, 2);
            return time_ms([&] { return run_once(long_on); }, reps);
        };

        // 8xABBA interleaved sampling (16 samples each).
        std::vector<double> a_samples, b_samples;
        a_samples.reserve(16);
        b_samples.reserve(16);
        for (int blk = 0; blk < 8; ++blk) {
            a_samples.push_back(sample(false));
            b_samples.push_back(sample(true));
            b_samples.push_back(sample(true));
            a_samples.push_back(sample(false));
        }
        auto median = [](std::vector<double>& v) {
            std::sort(v.begin(), v.end());
            const size_t n = v.size();
            return (v[n / 2 - 1] + v[n / 2]) * 0.5;
        };
        const double a_med = median(a_samples);
        const double b_med = median(b_samples);
        const double speedup_pct = (a_med / b_med - 1.0) * 100.0;
        const double lat_red_pct = (a_med - b_med) / a_med * 100.0;
        const int64_t delta_peak = static_cast<int64_t>(b_peak) - static_cast<int64_t>(a_peak);
        const int64_t swap_delta = static_cast<int64_t>(swap_bytes()) - static_cast<int64_t>(swap_start);

        std::printf("%s,%s,%d,%d,%.4f,%.4f,%+.2f,%+.2f,%s,%zu,%zu,%lld,%llu,%llu,%lld\n",
                    cell.name, mode_name(cell.mode), width, max_pages,
                    a_med, b_med, speedup_pct, lat_red_pct,
                    ulp_ok ? "PASS" : "FAIL",
                    a_peak, b_peak, static_cast<long long>(delta_peak),
                    static_cast<unsigned long long>(a_hits),
                    static_cast<unsigned long long>(b_hits),
                    static_cast<long long>(swap_delta));
        std::fflush(stdout);
        mx::clear_cache();
        mx::synchronize();
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::mt19937 rng(782188);
        check(mla_decode_paged_supported(latent, rope, page_rows), "paged MLA GPU unavailable");
        if (argc == 5 && std::string_view(argv[1]) == "--bench") {
            const std::string_view mode = argv[2];
            const int rows = std::stoi(argv[3]);
            const int width = std::stoi(argv[4]);
            check((mode == "bf16" || mode == "q8_0") && width >= 1 && width <= 8 && rows >= width,
                  "invalid benchmark dimensions");
            benchmark(mode == "bf16" ? LatentKvMode::bf16 : LatentKvMode::q8_0, rows, width, rng);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--bench-batch-long") {
            benchmark_batch_long(rng);
            return 0;
        }
        check(argc == 1, "usage: native_bailing_mla_decode [--bench bf16|q8_0 rows seq_q | --bench-batch-long]");
        const auto swap_start = swap_bytes();
        test_q8_single_buffer_dequant(rng);
        test_mla_kv_prep_fused_0ulp_and_guards();
        test_mla_packed_qkv_0ulp_and_vram_parity();
        test_mla_kv_prep_and_rope_spans_0ulp_and_guards();
        test_mla_decode_batch_0ulp_and_guards(rng);
        test_mla_decode_batch_long_context_0ulp_and_guards(rng);
        test_bound_decode_reduction(rng);
        test_bound_decode_pipe_gate(rng);
        test_mla_absorb_rows_0ulp_and_guards(rng);
        test_latent_kv_pack_0ulp_and_guards(rng);
        test_mla_absorb_lanes_0ulp_and_guards(rng);
        for (auto mode : {LatentKvMode::bf16, LatentKvMode::q8_0}) {
            test_causal_rows(mode, page_rows, 32,
                             {0, 1, 15, 31, 63, 254, 255, 256, 1022, 1023, 1024, 4094, 4095, 4096, 8191, 16383}, rng);
            test_causal_rows(mode, 256, 64, {1790, 1791, 3583, 4094, 4095, 5119, 5375, 5631}, rng);
            test_causal_rows(mode, 1030, 4, {513, 514, 1029}, rng);
            test_causal_rows(mode, 1030, 32, {204, 205, 513, 514, 1029}, rng);
            test_nan_poisoned_tail_boundaries(mode, rng);
            test_reference(mode, 32, rng);
            test_reference(mode, 64, rng);
        }
        for (auto mode : {LatentKvMode::bf16, LatentKvMode::q8_0}) {
            test_independent_lanes(mode, rng);
        }
        check(swap_bytes() == swap_start, "swap changed during correctness tests");
        std::puts("PASS paged MLA decode (swap_delta_MiB=0.000)");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
