#include "moss_norm_residual.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

namespace mx = mlx::core;
using namespace vf::moss::norm_residual;

int main() {
    mx::set_default_device(mx::Device::gpu);
    const auto report = probe_result();
    std::printf(
        "probe checked=%d bitwise=%d selected_fma=%d default=%d "
        "fma_y_abs=%.9g fma_b_abs=%.9g fma_ulp=(%u,%u) "
        "nofma_y_abs=%.9g nofma_b_abs=%.9g nofma_ulp=(%u,%u)\n",
        report.checked ? 1 : 0,
        report.has_bitwise_exact ? 1 : 0,
        report.selected_fma,
        report.default_enabled ? 1 : 0,
        report.fma_y_max_abs, report.fma_b_max_abs, report.fma_y_max_ulp, report.fma_b_max_ulp,
        report.non_fma_y_max_abs, report.non_fma_b_max_abs,
        report.non_fma_y_max_ulp, report.non_fma_b_max_ulp);

    if (!report.checked) {
        std::fprintf(stderr, "probe did not run on GPU\n");
        return 1;
    }

    // Verify skip_negative subset row count (4150) and full paired 1024x1024 row count (8450).
    for (int rows : {1, 16, 4150, 8450}) {
        const int base = 1000 + rows * 16;
        const auto x = mx::random::normal({rows, hidden}, mx::float32, mx::random::key(base + 0));
        const auto proj = mx::random::normal({rows, hidden}, mx::float32, mx::random::key(base + 1));
        const auto gate = mx::random::normal({1, hidden}, mx::float32, mx::random::key(base + 2));
        const auto shift = mx::random::normal({1, hidden}, mx::float32, mx::random::key(base + 3));
        const auto scale = mx::random::normal({1, hidden}, mx::float32, mx::random::key(base + 4)) * 0.25f;
        const auto nw = mx::astype(
            mx::ones({hidden}, mx::float32)
                + mx::random::normal({hidden}, mx::float32, mx::random::key(base + 5)) * 0.2f,
            mx::bfloat16);
        mx::eval(x, proj, gate, shift, scale, nw);

        const auto ref = reference_pair(x, gate, proj, nw, shift, scale);
        const auto cand = dispatch_variant(x, gate, proj, nw, shift, scale, report.selected_fma);
        mx::eval(ref.y, ref.b, cand.y, cand.b);

        if (!enabled(true, false, x, gate, proj, nw, shift, scale)) {
            std::fprintf(stderr, "expected norm_residual::enabled to be true by default at rows=%d\n", rows);
            return 1;
        }
        if (enabled(false, false, x, gate, proj, nw, shift, scale)
            || enabled(true, true, x, gate, proj, nw, shift, scale)) {
            std::fprintf(stderr, "expected norm_residual::enabled guard to block disabled/bf16\n");
            return 1;
        }

        const auto [dy, uy] = diff_metrics(cand.y, ref.y);
        const auto [db, ub] = diff_metrics(cand.b, ref.b);
        std::printf("rows=%d y_abs=%.9g y_ulp=%u b_abs=%.9g b_ulp=%u\n", rows, dy, uy, db, ub);
        if (report.has_bitwise_exact && (uy != 0 || ub != 0 || dy != 0.0f || db != 0.0f)) {
            std::fprintf(stderr, "bitwise mismatch at rows=%d\n", rows);
            return 1;
        }
        if (db > 1e-4f || dy > 1e-4f) {
            std::fprintf(stderr, "excessive numerical diff at rows=%d\n", rows);
            return 1;
        }
    }

    {
        const auto x = mx::random::normal({197, hidden}, mx::float32, mx::random::key(6001));
        const auto proj = mx::random::normal({197, hidden}, mx::float32, mx::random::key(6002));
        const auto gate = mx::random::normal({1, hidden}, mx::float32, mx::random::key(6003));
        const auto shift = mx::random::normal({1, hidden}, mx::float32, mx::random::key(6004));
        const auto scale = mx::random::normal({1, hidden}, mx::float32, mx::random::key(6005));
        const auto weight = mx::ones({hidden}, mx::bfloat16);
        std::optional<vf::moss::fp16_nax::PrescaledTensor> fused;
        const auto candidate = apply(x, gate, proj, weight, shift, scale, &fused);
        const auto reference = apply(x, gate, proj, weight, shift, scale);
        const auto scaled = vf::moss::fp16_nax::prescale_2d(reference.b);
        if (!fused || !mx::array_equal(candidate.y, reference.y).item<bool>() ||
            !mx::array_equal(candidate.b, reference.b).item<bool>() ||
            !mx::array_equal(fused->meta, scaled.meta).item<bool>() ||
            !mx::array_equal(mx::view(fused->fp16, mx::uint16),
                             mx::view(scaled.fp16, mx::uint16)).item<bool>()) {
            std::fprintf(stderr, "FAIL fused RMS prescale differs from unfused reference\n");
            return 1;
        }
        std::printf("fused RMS prescale matches unfused reference at 0 ULP\n");
    }

    // Verify skip_negative sliced subset (rows(x, 0, split) from [8450, 3072]) and FP32 norm_weight.
    {
        constexpr int full_rows = 8450;
        constexpr int split = 4150;
        const auto x_full = mx::random::normal({full_rows, hidden}, mx::float32, mx::random::key(7770));
        const auto p_full = mx::random::normal({full_rows, hidden}, mx::float32, mx::random::key(7771));
        const auto x_sub = mx::slice(x_full, {0, 0}, {split, hidden});
        const auto p_sub = mx::slice(p_full, {0, 0}, {split, hidden});
        const auto gate = mx::random::normal({1, hidden}, mx::float32, mx::random::key(7772));
        const auto shift = mx::random::normal({1, hidden}, mx::float32, mx::random::key(7773));
        const auto scale = mx::random::normal({1, hidden}, mx::float32, mx::random::key(7774)) * 0.25f;
        const auto nw_f32 = mx::ones({hidden}, mx::float32)
            + mx::random::normal({hidden}, mx::float32, mx::random::key(7775)) * 0.2f;
        mx::eval(x_full, p_full, gate, shift, scale, nw_f32);
        const auto ref = reference_pair(x_sub, gate, p_sub, nw_f32, shift, scale);
        const auto cand = apply(x_sub, gate, p_sub, nw_f32, shift, scale);
        mx::eval(ref.y, ref.b, cand.y, cand.b);
        const auto [dy, uy] = diff_metrics(cand.y, ref.y);
        const auto [db, ub] = diff_metrics(cand.b, ref.b);
        std::printf("skip_subset_f32 rows=%d y_ulp=%u b_ulp=%u\n", split, uy, ub);
        if (uy != 0 || ub != 0 || dy != 0.0f || db != 0.0f) {
            std::fprintf(stderr, "skip_negative subset bitwise mismatch\n");
            return 1;
        }
    }

    for (const auto norm_dtype : {mx::float32, mx::bfloat16}) {
        const auto x = mx::random::normal({17, hidden}, mx::float32, mx::random::key(8801));
        const auto proj = mx::random::normal({17, hidden}, mx::bfloat16, mx::random::key(8802));
        const auto gate = mx::random::normal({1, hidden}, mx::float32, mx::random::key(8803));
        const auto shift = mx::random::normal({1, hidden}, mx::float32, mx::random::key(8804));
        const auto scale = mx::random::normal({1, hidden}, mx::float32, mx::random::key(8805)) * 0.25f;
        const auto weight = mx::astype(mx::random::normal({hidden}, mx::float32, mx::random::key(8806)),
                                      norm_dtype);
        const auto expected = reference_pair(x, gate, mx::astype(proj, mx::float32), weight, shift, scale);
        const auto actual = apply(x, gate, proj, weight, shift, scale, nullptr, mx::bfloat16);
        const auto expected_b = mx::astype(expected.b, mx::bfloat16);
        if (!enabled(true, false, x, gate, proj, weight, shift, scale)
            || actual.y.dtype() != mx::float32 || actual.b.dtype() != mx::bfloat16
            || !mx::array_equal(mx::view(actual.y, mx::uint32), mx::view(expected.y, mx::uint32)).item<bool>()
            || !mx::array_equal(mx::view(actual.b, mx::uint16), mx::view(expected_b, mx::uint16)).item<bool>()) {
            std::fprintf(stderr, "BF16 projection and norm output differ from the stock graph\n");
            return 1;
        }
    }

    // Microbenchmark on [8450, 3072] (MOSS 1024x1024 paired DiT shape).
    constexpr int bench_rows = 8450;
    const auto x = mx::random::normal({bench_rows, hidden}, mx::float32, mx::random::key(84500));
    const auto proj = mx::random::normal({bench_rows, hidden}, mx::float32, mx::random::key(84501));
    const auto gate = mx::random::normal({1, hidden}, mx::float32, mx::random::key(84502));
    const auto shift = mx::random::normal({1, hidden}, mx::float32, mx::random::key(84503));
    const auto scale = mx::random::normal({1, hidden}, mx::float32, mx::random::key(84504)) * 0.25f;
    const auto nw = mx::astype(
        mx::ones({hidden}, mx::float32)
            + mx::random::normal({hidden}, mx::float32, mx::random::key(84505)) * 0.2f,
        mx::bfloat16);
    mx::eval(x, proj, gate, shift, scale, nw);

    constexpr int warmup = 5;
    constexpr int iters = 30;
    auto bench = [&](auto&& fn) {
        for (int i = 0; i < warmup; ++i) {
            auto [y, b] = fn();
            mx::eval(y, b);
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            auto [y, b] = fn();
            mx::eval(y, b);
        }
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    };

    const double ref_ms = bench([&] { return reference_pair(x, gate, proj, nw, shift, scale); });
    const double fused_ms = bench([&] {
        return dispatch_variant(x, gate, proj, nw, shift, scale, report.selected_fma);
    });
    std::printf(
        "bench shape=[%d,%d] ref_ms=%.4f fused_ms=%.4f speedup=%.3fx\n",
        bench_rows, hidden, ref_ms, fused_ms, ref_ms / fused_ms);
    return 0;
}
