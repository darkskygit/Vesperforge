#include "flash_batch_qsa.hpp"
#include "qsa_indexed_decode.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string_view>
#include <vector>

namespace {
namespace mx = mlx::core;
using mx::array;
using vf::qsa_indexed_decode::attention;
using vf::qsa_indexed_decode::calls;
using vf::qsa_indexed_decode::supports;
namespace indexed = vf::qsa_indexed_decode;
namespace batch = vf::flash_batch_qsa;

array query() {
    return mx::random::normal({1, 24, 256}, mx::bfloat16);
}

array bank(int length, bool padded) {
    auto input = mx::random::normal({2, length + (padded ? 31 : 0), 256}, mx::bfloat16);
    return mx::slice(input, {0, 0, 0}, {2, length, 256});
}

array selected(int context, int tail) {
    std::vector<int32_t> ids;
    const int full = context - tail;
    for (int block = 0; block < 512; ++block) {
        const int row = 4 * (block * (full / 4) / 512);
        for (int column = 0; column < 4; ++column) {
            ids.push_back(row + column);
        }
    }
    for (int row = full; row < context; ++row) {
        ids.push_back(row);
    }
    return array(ids.data(), {1, static_cast<int>(ids.size())}, mx::int32);
}

template <class Fn>
double mean_us(Fn fn) {
    using clock = std::chrono::steady_clock;
    constexpr int repeats = 48;
    const auto start = clock::now();
    for (int i = 0; i < repeats; ++i) {
        mx::eval(fn());
    }
    return std::chrono::duration<double, std::micro>(clock::now() - start).count() / repeats;
}

int cpu_check() {
    mx::set_default_device(mx::Device::cpu);
    const auto q = mx::zeros({1, 24, 256}, mx::bfloat16);
    const auto k = mx::zeros({2, 7544, 256}, mx::bfloat16);
    const auto ids = selected(7544, 0);
    const auto transposed = mx::transpose(mx::zeros({2, 256, 7544}, mx::bfloat16), {0, 2, 1});
    mx::eval(transposed);
    const bool passed = transposed.strides(2) != 1 && !supports(q, transposed, k, ids) &&
        supports(q, k, k, ids) && !attention(q, k, k, ids) &&
        !supports(mx::zeros({2, 24, 256}, mx::bfloat16), k, k, ids) &&
        !supports(q, k, k, mx::astype(ids, mx::uint32)) &&
        !supports(q, k, k, mx::zeros({1, 2047}, mx::int32)) && calls == 0;
    std::printf("{\"mode\":\"cpu\",\"passed\":%s}\n", passed ? "true" : "false");
    return passed ? 0 : 1;
}

bool batch_check(int heads) {
    if (!indexed::launches(heads) || !batch::launches(heads)) {
        return false;
    }
    int cases = 0;
    for (const auto& [width, rows_per_lane] : {std::pair{1, 4}, {1, 6}, {1, 8}, {2, 1}, {3, 2}, {4, 2}}) {
        std::vector<array> q, k, v, ids, padded;
        constexpr int context = 4096;
        for (int lane = 0; lane < width; ++lane) {
            k.push_back(bank(context + 3, true));
            v.push_back(bank(context + 3, true));
            for (int r = 0; r < rows_per_lane; ++r) {
                const int tail = (lane * rows_per_lane + r) % 4;
                q.push_back(mx::random::normal({1, heads, 256}, mx::bfloat16));
                ids.push_back(selected(context + tail, tail));
                padded.push_back(mx::pad(ids.back(), {{0, 0}, {0, 3 - tail}}, array(0)));
            }
        }
        auto packed = mx::concatenate(padded, 0);
        const auto transposed = mx::contiguous(mx::transpose(packed));
        const auto lazy_view = mx::transpose(transposed);
        const auto evaluated_view = mx::transpose(transposed);
        mx::eval(evaluated_view);
        if (evaluated_view.flags().row_contiguous || evaluated_view.strides(1) == 1) {
            return false;
        }
        for (const array* tokens : std::array<const array*, 4>{nullptr, &packed, &lazy_view, &evaluated_view}) {
            const auto actual = batch::attention(q, k, v, ids, rows_per_lane, tokens);
            if (!actual) {
                return false;
            }
            for (size_t r = 0; r < q.size(); ++r) {
                const size_t lane = r / rows_per_lane;
                const auto expected = indexed::stock_attention(q[r], k[lane], v[lane], ids[r]);
                const auto solo = indexed::attention(q[r], k[lane], v[lane], ids[r]);
                if (!solo || !indexed::same_bits(*solo, expected) ||
                    !indexed::same_bits((*actual)[r], expected)) {
                    return false;
                }
            }
            ++cases;
        }
    }
    std::printf("{\"heads\":%d,\"singleton_launches\":true,\"batch_launches\":true,"
                "\"batch_cases\":%d,\"batch_calls\":[%llu,%llu,%llu,%llu],\"different\":0}\n",
                heads, cases, static_cast<unsigned long long>(batch::attention_calls[1]),
                static_cast<unsigned long long>(batch::attention_calls[2]),
                static_cast<unsigned long long>(batch::attention_calls[3]),
                static_cast<unsigned long long>(batch::attention_calls[4]));
    return true;
}

struct ScopedFastEnv {
    std::string saved;
    bool had = false;
    explicit ScopedFastEnv(const char* value) {
        if (const char* prev = std::getenv("VESPERFORGE_QSA_INDEXED_DECODE_FAST")) {
            had = true;
            saved = prev;
        }
        if (value) {
            setenv("VESPERFORGE_QSA_INDEXED_DECODE_FAST", value, 1);
        } else {
            unsetenv("VESPERFORGE_QSA_INDEXED_DECODE_FAST");
        }
    }
    ~ScopedFastEnv() {
        if (had) {
            setenv("VESPERFORGE_QSA_INDEXED_DECODE_FAST", saved.c_str(), 1);
        } else {
            unsetenv("VESPERFORGE_QSA_INDEXED_DECODE_FAST");
        }
    }
};

array unaligned_bf16_slice(const mx::Shape& shape, int elem_shift) {
    int total = 1;
    for (int d : shape) {
        total *= d;
    }
    auto flat = mx::random::normal({total + elem_shift}, mx::bfloat16);
    mx::eval(flat);
    auto sliced = mx::reshape(mx::slice(flat, {elem_shift}, {elem_shift + total}), shape);
    mx::eval(sliced);
    return sliced;
}

bool single_pass_check() {
    auto run_pair = [](const array& q, const array& k, const array& v, const array& ids) {
        array fast_out(0), legacy_out(0);
        {
            ScopedFastEnv env("1");
            if (!indexed::fast_enabled()) {
                return false;
            }
            fast_out = indexed::launch_single_pass(q, k, v, ids);
            mx::eval(fast_out);
        }
        {
            ScopedFastEnv env("0");
            if (indexed::fast_enabled()) {
                return false;
            }
            legacy_out = indexed::launch_single_pass(q, k, v, ids);
            mx::eval(legacy_out);
        }
        if (!indexed::same_bits(fast_out, legacy_out)) {
            return false;
        }
        if (indexed::stock_single_pass() && indexed::supports(q, k, v, ids)) {
            auto stock = indexed::stock_attention(q, k, v, ids);
            mx::eval(stock);
            if (!indexed::same_bits(fast_out, stock)) {
                return false;
            }
        }
        return true;
    };

    // 1. GQA in {8, 12} and non-divisible boundaries (GQA in {3, 5, 7}) across count edge cases.
    constexpr int ctx = 4096;
    const auto k_base = bank(ctx, false);
    const auto v_base = bank(ctx, false);
    mx::eval(k_base, v_base);
    for (int heads : {6, 10, 14, 16, 24}) {
        const auto q = mx::random::normal({1, heads, 256}, mx::bfloat16);
        mx::eval(q);
        for (int count : {1, 31, 32, 33, 2048, 2051}) {
            std::vector<int32_t> idx_vals(count);
            for (int i = 0; i < count; ++i) {
                idx_vals[i] = (i * 2) % ctx;
            }
            const auto ids = array(idx_vals.data(), {1, count}, mx::int32);
            mx::eval(ids);
            if (!run_pair(q, k_base, v_base, ids)) {
                std::fprintf(stderr, "single_pass_check failed heads=%d count=%d\n", heads, count);
                return false;
            }
        }
    }

    // 2. +2B and +4B row-contiguous non-16B-aligned slices.
    for (int elem_shift : {1, 2}) {
        const int64_t expected_offset = static_cast<int64_t>(elem_shift) * 2;
        const auto q_u = unaligned_bf16_slice({1, 24, 256}, elem_shift);
        const auto k_u = unaligned_bf16_slice({2, 2100, 256}, elem_shift);
        const auto v_u = unaligned_bf16_slice({2, 2100, 256}, elem_shift);
        if (!q_u.flags().row_contiguous || q_u.offset() != expected_offset ||
            !k_u.flags().row_contiguous || k_u.offset() != expected_offset ||
            !v_u.flags().row_contiguous || v_u.offset() != expected_offset) {
            std::fprintf(stderr, "unaligned slice invariant failed shift=%d off=%lld\n",
                         elem_shift, static_cast<long long>(k_u.offset()));
            return false;
        }
        const auto ids = selected(2051, 3);
        mx::eval(ids);
        if (!run_pair(q_u, k_u, v_u, ids)) {
            std::fprintf(stderr, "single_pass_check unaligned failed shift=%d\n", elem_shift);
            return false;
        }
    }

    // 3. qNaN / +/-Inf / -0.0 / subnormal row isolation and sibling head isolation.
    {
        constexpr int rows = 64;
        std::vector<uint16_t> q_bits(24 * 256, 0x3c00u);
        std::vector<uint16_t> k_bits(2 * rows * 256, 0x3b80u);
        std::vector<uint16_t> v_bits(2 * rows * 256, 0x3b80u);
        auto set_row = [](std::vector<uint16_t>& buf, int kv, int row, uint16_t val) {
            for (int d = 0; d < 256; ++d) {
                buf[(kv * rows + row) * 256 + d] = val;
            }
        };
        // Poison unselected rows with qNaN and +/-Inf.
        set_row(k_bits, 0, 0, 0x7fc0u);
        set_row(v_bits, 0, 0, 0x7fc0u);
        set_row(k_bits, 1, 1, 0x7f80u);
        set_row(v_bits, 1, 1, 0xff80u);
        // Put -0.0 and BF16 subnormal (0x0001) on selected rows.
        set_row(k_bits, 0, 2, 0x8000u);
        set_row(v_bits, 0, 2, 0x8000u);
        set_row(k_bits, 0, 3, 0x0001u);
        set_row(v_bits, 0, 3, 0x0001u);
        set_row(k_bits, 1, 3, 0x8001u);
        set_row(v_bits, 1, 3, 0x0002u);
        // Poison head 0 (qNaN), head 2 (+Inf), head 12 (-Inf); keep sibling heads 1, 3, 13 finite.
        for (int d = 0; d < 256; ++d) {
            q_bits[0 * 256 + d] = 0x7fc0u;
            q_bits[2 * 256 + d] = 0x7f80u;
            q_bits[12 * 256 + d] = 0xff80u;
            q_bits[1 * 256 + d] = (d & 1) ? 0x8000u : 0x0001u;
        }
        auto q_sp = mx::view(array(q_bits.data(), {1, 24, 256}, mx::uint16), mx::bfloat16);
        auto k_sp = mx::view(array(k_bits.data(), {2, rows, 256}, mx::uint16), mx::bfloat16);
        auto v_sp = mx::view(array(v_bits.data(), {2, rows, 256}, mx::uint16), mx::bfloat16);
        std::vector<int32_t> sel;
        for (int r = 2; r < 35; ++r) {
            sel.push_back(r);
        }
        auto ids_sp = array(sel.data(), {1, static_cast<int>(sel.size())}, mx::int32);
        mx::eval(q_sp, k_sp, v_sp, ids_sp);
        if (!run_pair(q_sp, k_sp, v_sp, ids_sp)) {
            std::fprintf(stderr, "single_pass_check special-values parity failed\n");
            return false;
        }
        ScopedFastEnv env("1");
        auto out = mx::astype(indexed::launch_single_pass(q_sp, k_sp, v_sp, ids_sp), mx::float32);
        mx::eval(out);
        const float* ptr = out.data<float>();
        for (int finite_head : {1, 3, 13, 23}) {
            for (int d = 0; d < 256; ++d) {
                if (!std::isfinite(ptr[finite_head * 256 + d])) {
                    std::fprintf(stderr, "sibling head %d polluted at d=%d\n", finite_head, d);
                    return false;
                }
            }
        }
    }

    // 4. Prewarm hits without polluting call counters.
    {
        const uint64_t saved_calls = calls;
        const auto saved_batch = indexed::batch_lane_calls;
        indexed::prewarm(24);
        indexed::prewarm(16);
        if (calls != saved_calls || indexed::batch_lane_calls != saved_batch ||
            !indexed::launches(24) || !indexed::launches(16)) {
            std::fprintf(stderr, "single_pass_check prewarm failed\n");
            return false;
        }
    }

    std::printf("{\"single_pass_check\":true}\n");
    return true;
}

struct ScopedTwoPassFastEnv {
    std::string saved;
    bool had = false;
    explicit ScopedTwoPassFastEnv(const char* value) {
        if (const char* prev = std::getenv("VESPERFORGE_QSA_INDEXED_DECODE_2PASS_FAST")) {
            had = true;
            saved = prev;
        }
        if (value) {
            setenv("VESPERFORGE_QSA_INDEXED_DECODE_2PASS_FAST", value, 1);
        } else {
            unsetenv("VESPERFORGE_QSA_INDEXED_DECODE_2PASS_FAST");
        }
    }
    ~ScopedTwoPassFastEnv() {
        if (had) {
            setenv("VESPERFORGE_QSA_INDEXED_DECODE_2PASS_FAST", saved.c_str(), 1);
        } else {
            unsetenv("VESPERFORGE_QSA_INDEXED_DECODE_2PASS_FAST");
        }
    }
};

bool two_pass_check() {
    auto run_pair = [](const array& q, const array& k, const array& v, const array& ids) {
        array fast_out(0), ref_out(0);
        {
            ScopedTwoPassFastEnv env("1");
            if (!indexed::two_pass_fast_enabled()) {
                return false;
            }
            fast_out = indexed::launch_two_pass(q, k, v, ids);
            mx::eval(fast_out);
        }
        {
            ScopedTwoPassFastEnv env("0");
            if (indexed::two_pass_fast_enabled()) {
                return false;
            }
            ref_out = indexed::launch_two_pass(q, k, v, ids);
            mx::eval(ref_out);
        }
        return indexed::same_bits(fast_out, ref_out);
    };

    // Default toggle (unset) must keep the shared two-pass path disabled.
    {
        ScopedTwoPassFastEnv env(nullptr);
        if (indexed::two_pass_fast_enabled()) {
            std::fprintf(stderr, "two_pass_check default toggle expected false\n");
            return false;
        }
    }

    // 1. heads in {16, 24} x count in {2048..2051} x indices_strides[1] in {0, 1, 2}.
    constexpr int ctx = 4096;
    const auto k_base = bank(ctx, false);
    const auto v_base = bank(ctx, false);
    mx::eval(k_base, v_base);
    for (int heads : {16, 24}) {
        const auto q = mx::random::normal({1, heads, 256}, mx::bfloat16);
        mx::eval(q);
        for (int tail = 0; tail < 4; ++tail) {
            const int count = 2048 + tail;
            const auto ids_s1 = selected(ctx, tail);
            mx::eval(ids_s1);
            if (ids_s1.shape(1) != count || ids_s1.strides(1) != 1 ||
                !run_pair(q, k_base, v_base, ids_s1)) {
                std::fprintf(stderr, "two_pass_check failed heads=%d count=%d stride=1\n",
                             heads, count);
                return false;
            }

            // Stride 0 (broadcast).
            const int32_t single_idx = 37;
            auto ids_s0 = mx::broadcast_to(array(&single_idx, {1, 1}, mx::int32), {1, count});
            mx::eval(ids_s0);
            if (ids_s0.strides(1) != 0 || !run_pair(q, k_base, v_base, ids_s0)) {
                std::fprintf(stderr, "two_pass_check failed heads=%d count=%d stride=0\n",
                             heads, count);
                return false;
            }

            // Stride 2 (strided slice with distinct odd slots).
            std::vector<int32_t> wide(static_cast<size_t>(count) * 2);
            const int32_t* s1_ptr = ids_s1.data<int32_t>();
            for (int i = 0; i < count; ++i) {
                wide[static_cast<size_t>(i) * 2] = s1_ptr[i];
                wide[static_cast<size_t>(i) * 2 + 1] = 0;
            }
            auto wide_arr = array(wide.data(), {1, count * 2}, mx::int32);
            auto ids_s2 = mx::slice(wide_arr, {0, 0}, {1, count * 2}, {1, 2});
            mx::eval(ids_s2);
            if (ids_s2.strides(1) != 2 || !run_pair(q, k_base, v_base, ids_s2)) {
                std::fprintf(stderr, "two_pass_check failed heads=%d count=%d stride=2\n",
                             heads, count);
                return false;
            }
        }
    }

    // 2. +2B and +4B unaligned slices across heads in {16, 24} and count in {2048, 2051}.
    for (int elem_shift : {1, 2}) {
        const int64_t expected_offset = static_cast<int64_t>(elem_shift) * 2;
        for (int heads : {16, 24}) {
            const auto q_u = unaligned_bf16_slice({1, heads, 256}, elem_shift);
            const auto k_u = unaligned_bf16_slice({2, 2100, 256}, elem_shift);
            const auto v_u = unaligned_bf16_slice({2, 2100, 256}, elem_shift);
            if (!q_u.flags().row_contiguous || q_u.offset() != expected_offset ||
                !k_u.flags().row_contiguous || k_u.offset() != expected_offset ||
                !v_u.flags().row_contiguous || v_u.offset() != expected_offset) {
                std::fprintf(stderr, "two_pass_check unaligned slice invariant failed shift=%d\n",
                             elem_shift);
                return false;
            }
            for (int tail : {0, 3}) {
                const auto ids = selected(2048 + tail, tail);
                mx::eval(ids);
                if (!run_pair(q_u, k_u, v_u, ids)) {
                    std::fprintf(stderr,
                                 "two_pass_check unaligned failed shift=%d heads=%d count=%d\n",
                                 elem_shift, heads, 2048 + tail);
                    return false;
                }
            }
        }
    }

    // 3. NaN / +/-Inf poison on unselected rows and -0.0 / subnormals on selected rows.
    for (int heads : {16, 24}) {
        constexpr int rows = 2060;
        std::vector<uint16_t> q_bits(static_cast<size_t>(heads) * 256, 0x3c00u);
        std::vector<uint16_t> k_bits(static_cast<size_t>(2) * rows * 256, 0x3b80u);
        std::vector<uint16_t> v_bits(static_cast<size_t>(2) * rows * 256, 0x3b80u);
        auto set_row = [&](std::vector<uint16_t>& buf, int kv, int row, uint16_t val) {
            for (int d = 0; d < 256; ++d) {
                buf[(static_cast<size_t>(kv) * rows + row) * 256 + d] = val;
            }
        };
        for (int kv = 0; kv < 2; ++kv) {
            set_row(k_bits, kv, 0, 0x7fc0u);
            set_row(v_bits, kv, 0, 0x7fc0u);
            set_row(k_bits, kv, 1, 0x7f80u);
            set_row(v_bits, kv, 1, 0x7f80u);
            set_row(k_bits, kv, 2, 0xff80u);
            set_row(v_bits, kv, 2, 0xff80u);
            set_row(k_bits, kv, 3, 0x8000u);
            set_row(v_bits, kv, 3, 0x8000u);
            set_row(k_bits, kv, 4, kv == 0 ? 0x0001u : 0x8001u);
            set_row(v_bits, kv, 4, kv == 0 ? 0x0002u : 0x0001u);
        }
        auto q_p = mx::view(array(q_bits.data(), {1, heads, 256}, mx::uint16), mx::bfloat16);
        auto k_p = mx::view(array(k_bits.data(), {2, rows, 256}, mx::uint16), mx::bfloat16);
        auto v_p = mx::view(array(v_bits.data(), {2, rows, 256}, mx::uint16), mx::bfloat16);
        mx::eval(q_p, k_p, v_p);
        for (int count : {2048, 2051}) {
            std::vector<int32_t> sel(count);
            for (int i = 0; i < count; ++i) {
                sel[i] = 3 + i;
            }
            auto ids_p = array(sel.data(), {1, count}, mx::int32);
            mx::eval(ids_p);
            if (!run_pair(q_p, k_p, v_p, ids_p)) {
                std::fprintf(stderr, "two_pass_check poison parity failed heads=%d count=%d\n",
                             heads, count);
                return false;
            }
            ScopedTwoPassFastEnv env("1");
            auto out = mx::astype(indexed::launch_two_pass(q_p, k_p, v_p, ids_p), mx::float32);
            mx::eval(out);
            const float* ptr = out.data<float>();
            for (int i = 0; i < heads * 256; ++i) {
                if (!std::isfinite(ptr[i])) {
                    std::fprintf(stderr, "two_pass_check poison leaked heads=%d count=%d idx=%d\n",
                                 heads, count, i);
                    return false;
                }
            }
        }
    }

    // 4. 1M (1,048,576) 64-bit KV offset parity check.
    {
        constexpr int ctx_1m = 1048576;
        auto k_1m = mx::random::uniform(-1.0f, 1.0f, {2, ctx_1m, 256}, mx::bfloat16);
        auto v_1m = mx::random::uniform(-1.0f, 1.0f, {2, ctx_1m, 256}, mx::bfloat16);
        mx::eval(k_1m, v_1m);
        for (int heads : {16, 24}) {
            const auto q_1m = mx::random::normal({1, heads, 256}, mx::bfloat16);
            const auto ids_1m = selected(ctx_1m, 3);
            mx::eval(q_1m, ids_1m);
            if (!run_pair(q_1m, k_1m, v_1m, ids_1m)) {
                std::fprintf(stderr, "two_pass_check 1M failed heads=%d\n", heads);
                return false;
            }
        }
        mx::synchronize();
        mx::clear_cache();
    }

    std::printf("{\"two_pass_check\":true}\n");
    return true;
}

int bench_two_pass() {
    mx::set_default_device(mx::Device::gpu);
    mx::set_cache_limit(0);
    mx::random::seed(42);
    using clock = std::chrono::steady_clock;

    auto median = [](std::vector<double> vals) {
        std::sort(vals.begin(), vals.end());
        const size_t n = vals.size();
        return (n & 1) ? vals[n / 2] : 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
    };

    std::printf("heads,context,count,med_a_us,med_b_us,speedup_pct,delta_peak_bytes,zero_ulp\n");
    std::fflush(stdout);

    bool all_exact = true;
    for (int context : {131072, 204800, 262144, 1048576}) {
        auto k = mx::random::normal({2, context, 256}, mx::bfloat16);
        auto v = mx::random::normal({2, context, 256}, mx::bfloat16);
        mx::eval(k, v);
        mx::synchronize();

        for (int heads : {16, 24}) {
            auto q = mx::random::normal({1, heads, 256}, mx::bfloat16);
            mx::eval(q);
            for (int tail : {0, 3}) {
                const int count = 2048 + tail;
                auto ids = selected(context, tail);
                mx::eval(ids);
                mx::synchronize();

                auto run_a = [&] {
                    ScopedTwoPassFastEnv env("0");
                    return indexed::launch_two_pass(q, k, v, ids);
                };
                auto run_b = [&] {
                    ScopedTwoPassFastEnv env("1");
                    return indexed::launch_two_pass(q, k, v, ids);
                };

                // Warmup + exactness check.
                auto out_a = run_a();
                auto out_b = run_b();
                mx::eval(out_a, out_b);
                mx::synchronize();
                const bool zero_ulp = indexed::same_bits(out_a, out_b);
                all_exact = all_exact && zero_ulp;

                // Measure peak memory delta.
                mx::synchronize();
                mx::reset_peak_memory();
                {
                    auto tmp = run_a();
                    mx::eval(tmp);
                    mx::synchronize();
                }
                const size_t peak_a = mx::get_peak_memory();

                mx::synchronize();
                mx::reset_peak_memory();
                {
                    auto tmp = run_b();
                    mx::eval(tmp);
                    mx::synchronize();
                }
                const size_t peak_b = mx::get_peak_memory();
                const int64_t delta_peak =
                    static_cast<int64_t>(peak_b) - static_cast<int64_t>(peak_a);

                constexpr int iters = 32;
                auto sample_us = [&](bool fast) {
                    ScopedTwoPassFastEnv env(fast ? "1" : "0");
                    mx::synchronize();
                    const auto t0 = clock::now();
                    for (int i = 0; i < iters; ++i) {
                        auto out = indexed::launch_two_pass(q, k, v, ids);
                        mx::eval(out);
                    }
                    mx::synchronize();
                    return std::chrono::duration<double, std::micro>(clock::now() - t0).count() /
                           iters;
                };

                // 8x ABBA paired timing.
                std::vector<double> samples_a, samples_b;
                samples_a.reserve(16);
                samples_b.reserve(16);
                for (int r = 0; r < 8; ++r) {
                    samples_a.push_back(sample_us(false));
                    samples_b.push_back(sample_us(true));
                    samples_b.push_back(sample_us(true));
                    samples_a.push_back(sample_us(false));
                }
                const double med_a = median(samples_a);
                const double med_b = median(samples_b);
                const double speedup_pct = (med_a - med_b) / med_a * 100.0;
                std::printf("%d,%d,%d,%.3f,%.3f,%.2f,%lld,%s\n",
                            heads, context, count, med_a, med_b, speedup_pct,
                            static_cast<long long>(delta_peak), zero_ulp ? "true" : "false");
                std::fflush(stdout);
            }
        }
        mx::synchronize();
        mx::clear_cache();
    }
    return all_exact ? 0 : 1;
}

int gpu_check() {
    mx::set_default_device(mx::Device::gpu);
    mx::set_cache_limit(0);
    mx::random::seed(42);
    namespace keys = vf::qsa_block_keys;
    static_assert(keys::default_prefill_slc_band_rows(20, 0) == 256);
    static_assert(keys::default_prefill_slc_band_rows(21, 0) == 512);
    static_assert(keys::default_prefill_slc_band_rows(0, 0) == 512);
    static_assert(keys::default_prefill_slc_band_rows(80, uint64_t{192} << 30) == 1024);
    const int cores = vf::glm_kda_prefill::gpu_core_count();
    const int band = keys::effective_prefill_slc_band_rows();
    std::printf("{\"gpu_cores\":%d,\"slc_band_rows\":%d}\n", cores, band);
    if (cores > 0 && cores <= 20 && !std::getenv("VESPERFORGE_QSA_SLC_BAND_ROWS") && band != 256) {
        return 1;
    }
    if (!vf::qsa_indexed_decode::matches_stock_plan()) {
        std::printf("{\"mode\":\"gpu\",\"matched_stock_plan\":false}\n");
        return 2;
    }
    int total_different = 0;
    int cases = 0;
    for (int full : {7544, 16096}) {
        for (bool padded : {false, true}) {
            for (int tail = 0; tail < 4; ++tail) {
                const int context = full + tail;
                const auto q = query();
                const auto k = bank(context, padded);
                const auto v = bank(context, padded);
                const auto ids = selected(context, tail);
                mx::eval(q, k, v, ids);

                const auto a = [&] { return indexed::stock_attention(q, k, v, ids); };
                const auto b = [&] { return attention(q, k, v, ids).value(); };
                const auto expected = a();
                const auto actual = b();
                const auto diff = mx::not_equal(mx::view(expected, mx::uint16), mx::view(actual, mx::uint16));
                const int different = mx::sum(mx::astype(diff, mx::int32)).item<int>();
                const auto max_abs = mx::max(mx::abs(mx::astype(expected, mx::float32) -
                                                      mx::astype(actual, mx::float32))).item<float>();
                const auto old_first = mean_us(a);
                const auto new_first = mean_us(b);
                const auto new_second = mean_us(b);
                const auto old_second = mean_us(a);
                std::printf("{\"keys\":%d,\"tail\":%d,\"padded\":%s,\"dtype\":\"bf16\","
                            "\"different\":%d,\"max_abs\":%.9g,\"launches\":%llu,"
                            "\"stock_us\":[%.6f,%.6f],\"indexed_us\":[%.6f,%.6f]}\n",
                            context, tail, padded ? "true" : "false",
                            different, max_abs, static_cast<unsigned long long>(calls),
                            old_first, old_second, new_first, new_second);
                std::fflush(stdout);
                total_different += different;
                ++cases;
            }
        }
    }
    const bool passed = total_different == 0 && calls == static_cast<uint64_t>(cases) * 97 &&
                        single_pass_check() && two_pass_check() && batch_check(16) && batch_check(24);
    std::printf("{\"mode\":\"gpu\",\"cases\":%d,\"different\":%d,\"singleton_calls\":%llu,\"passed\":%s}\n",
                cases, total_different, static_cast<unsigned long long>(calls), passed ? "true" : "false");
    return passed ? 0 : 1;
}
}

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--cpu") {
            return cpu_check();
        }
        if (argc == 2 && std::string_view(argv[1]) == "--gpu") {
            return gpu_check();
        }
        if (argc == 2 && std::string_view(argv[1]) == "--bench-2pass") {
            return bench_two_pass();
        }
        return 2;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
