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
        check(argc == 1, "usage: native_bailing_mla_decode [--bench bf16|q8_0 rows seq_q]");
        const auto swap_start = swap_bytes();
        test_q8_single_buffer_dequant(rng);
        test_mla_kv_prep_fused_0ulp_and_guards();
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
