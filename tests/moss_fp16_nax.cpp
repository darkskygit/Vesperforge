// Build on Apple silicon with MLX 0.32.5:
//   c++ -std=c++20 -O2 -Inative -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" \
//     tests/moss_fp16_nax.cpp -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc \
//     -framework Metal -framework Foundation -framework Accelerate \
//     -o target/moss_fp16_nax

#include "moss_fp16.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace mx = mlx::core;
using namespace vf::moss::fp16_nax;

namespace {

double rel_l2_vs_f64(const mx::array& cand, const std::vector<double>& ref_f64) {
    const auto c = mx::contiguous(mx::astype(cand, mx::float32));
    mx::eval(c);
    const float* cp = c.data<float>();
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < ref_f64.size(); ++i) {
        const double d = static_cast<double>(cp[i]) - ref_f64[i];
        num += d * d;
        den += ref_f64[i] * ref_f64[i];
    }
    return std::sqrt(num) / std::max(std::sqrt(den), 1e-30);
}

std::vector<double> cpu_matmul_f64(const mx::array& a, const mx::array& b) {
    const auto a32 = mx::contiguous(mx::astype(a, mx::float32));
    const auto b32 = mx::contiguous(mx::astype(b, mx::float32));
    mx::eval(a32, b32);
    const int M = a32.shape(0), K = a32.shape(1), N = b32.shape(0);
    const float* ap = a32.data<float>();
    const float* bp = b32.data<float>();
    std::vector<double> out(static_cast<size_t>(M) * N, 0.0);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(ap[static_cast<size_t>(m) * K + k])
                    * static_cast<double>(bp[static_cast<size_t>(n) * K + k]);
            }
            out[static_cast<size_t>(m) * N + n] = acc;
        }
    }
    return out;
}

bool check_proj_case(const char* label, const mx::array& x, const mx::array& w,
                     int expected_ok, double max_rel_err) {
    std::vector<vf::Array> status_flags;
    const auto y = project_fp16_nax(x, w, &status_flags);
    mx::eval(y, status_flags[0]);
    const int got_ok = status_flags[0].item<int32_t>();
    const auto ref = cpu_matmul_f64(x, w);
    const double err = rel_l2_vs_f64(y, ref);
    std::printf("proj %-32s ok=%d (want %d) rel_l2_f64=%.3e\n", label, got_ok, expected_ok, err);
    if (got_ok != expected_ok) {
        std::fprintf(stderr, "FAIL %s: status=%d want=%d\n", label, got_ok, expected_ok);
        return false;
    }
    if (!std::isfinite(err) || err > max_rel_err) {
        std::fprintf(stderr, "FAIL %s: rel_l2=%.3e > %.3e\n", label, err, max_rel_err);
        return false;
    }
    return true;
}

bool check_sdpa_case(const char* label, const mx::array& q, const mx::array& k, const mx::array& v,
                     int expected_ok, double max_rel_err) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(q.shape(2)));
    std::vector<vf::Array> ok_flags;
    const auto out = sdpa_prescaled_f16(q, k, v, scale, &ok_flags);
    mx::eval(out, ok_flags[0]);
    const int got_ok = ok_flags[0].item<int32_t>();
    if (got_ok != expected_ok) {
        std::fprintf(stderr, "FAIL %s: sdpa ok=%d want=%d\n", label, got_ok, expected_ok);
        return false;
    }
    const auto out_check = (got_ok == 0)
        ? sdpa_prescaled_f16(q, k, v, scale, nullptr)
        : out;
    const auto pack = [](const mx::array& a) {
        return mx::transpose(mx::expand_dims(a, 0), {0, 2, 1, 3});
    };
    const auto ref = mx::reshape(
        mx::transpose(mx::fast::scaled_dot_product_attention(pack(q), pack(k), pack(v), scale), {0, 2, 1, 3}),
        {q.shape(0), q.shape(1) * v.shape(2)});
    mx::eval(out_check, ref);
    const auto rel = mx::sqrt(mx::sum(mx::square(out_check - ref)))
        / mx::maximum(mx::sqrt(mx::sum(mx::square(ref))), mx::array(1e-30f));
    mx::eval(rel);
    const float err = rel.item<float>();
    std::printf("sdpa %-32s ok=%d (want %d) rel_l2_f32=%.3e\n", label, got_ok, expected_ok, err);
    if (!std::isfinite(err) || err > max_rel_err) {
        std::fprintf(stderr, "FAIL %s: rel_l2=%.3e > %.3e\n", label, err, max_rel_err);
        return false;
    }
    return true;
}

bool assert_bitwise_f32(const char* label, const mx::array& actual, const mx::array& expected) {
    if (actual.shape() != expected.shape() || actual.dtype() != expected.dtype()) {
        std::fprintf(stderr, "FAIL %s: shape or dtype mismatch\n", label);
        return false;
    }
    const auto a = mx::contiguous(mx::astype(actual, mx::float32));
    const auto e = mx::contiguous(mx::astype(expected, mx::float32));
    mx::eval(a, e);
    const uint32_t* ap = reinterpret_cast<const uint32_t*>(a.data<float>());
    const uint32_t* ep = reinterpret_cast<const uint32_t*>(e.data<float>());
    const size_t n = a.size();
    size_t diffs = 0;
    for (size_t i = 0; i < n; ++i) {
        if (ap[i] != ep[i]) {
            if (diffs == 0) {
                std::fprintf(stderr, "FAIL %s: first bit diff at %zu got=0x%08x want=0x%08x\n",
                             label, i, ap[i], ep[i]);
            }
            ++diffs;
        }
    }
    if (diffs != 0) {
        std::fprintf(stderr, "FAIL %s: %zu bit diffs out of %zu\n", label, diffs, n);
        return false;
    }
    return true;
}

mx::array array_from_f32_bits(const std::vector<uint32_t>& bits, const mx::Shape& shape) {
    std::vector<float> vals(bits.size());
    std::memcpy(vals.data(), bits.data(), bits.size() * sizeof(float));
    auto out = mx::array(vals.data(), shape, mx::float32);
    mx::eval(out);
    return out;
}

bool check_prescale_special_bits() {
    // Verify +-0.0 sign preservation and exact FP16 representable round-trip on scalar and vec4 paths.
    for (int count : {128, 4096}) {
        std::vector<uint32_t> bits(static_cast<size_t>(count), 0x00000000u);
        for (int i = 0; i < count; ++i) {
            if (i % 4 == 1) bits[i] = 0x80000000u;  // -0.0f
            if (i % 4 == 2) bits[i] = 0x3F800000u;  // 1.0f
            if (i % 4 == 3) bits[i] = 0x3F802000u;  // 1.0f + 2^-10
        }
        const auto src = array_from_f32_bits(bits, {1, count});
        const auto scaled = prescale_2d(src);
        const auto fp16_u16 = mx::view(mx::contiguous(scaled.fp16), mx::uint16);
        mx::eval(scaled.meta, fp16_u16);
        if (scaled.meta.data<int32_t>()[1] != 1) {
            std::fprintf(stderr, "FAIL prescale_special_%d: meta ok=%d\n", count, scaled.meta.data<int32_t>()[1]);
            return false;
        }
        const uint16_t* hp = fp16_u16.data<uint16_t>();
        const int exp = scaled.meta.data<int32_t>()[0];
        const float inv_scale = std::ldexp(1.0f, exp);
        const auto fp16_bits = mx::contiguous(mx::astype(scaled.fp16, mx::float32));
        mx::eval(fp16_bits);
        const float* fp = fp16_bits.data<float>();
        for (int i = 0; i < 16; ++i) {
            if (i % 4 == 0 && hp[i] != 0x0000u) {
                std::fprintf(stderr, "FAIL +0.0 sign at %d: 0x%04x\n", i, hp[i]);
                return false;
            }
            if (i % 4 == 1 && hp[i] != 0x8000u) {
                std::fprintf(stderr, "FAIL -0.0 sign at %d: 0x%04x\n", i, hp[i]);
                return false;
            }
            if (i % 4 == 2 && fp[i] * inv_scale != 1.0f) {
                std::fprintf(stderr, "FAIL prescale 1.0 at %d: got=%.9g\n", i, fp[i] * inv_scale);
                return false;
            }
            if (i % 4 == 3 && fp[i] * inv_scale != 1.0f + std::ldexp(1.0f, -10)) {
                std::fprintf(stderr, "FAIL prescale 1+2^-10 at %d: got=%.9g\n", i, fp[i] * inv_scale);
                return false;
            }
        }
    }

    // All-zero with -0.0 preserves -0.0 sign bit and sets ok=1.
    {
        std::vector<uint32_t> bits(4096, 0x00000000u);
        bits[0] = 0x80000000u;
        bits[3] = 0x80000000u;
        const auto src = array_from_f32_bits(bits, {64, 64});
        const auto scaled = prescale_2d(src);
        const auto u16 = mx::view(mx::contiguous(scaled.fp16), mx::uint16);
        mx::eval(scaled.meta, u16);
        const uint16_t* hp = u16.data<uint16_t>();
        if (scaled.meta.data<int32_t>()[1] != 1 || hp[0] != 0x8000u || hp[1] != 0x0000u || hp[3] != 0x8000u) {
            std::fprintf(stderr, "FAIL all-zero signed zero prescale\n");
            return false;
        }
    }

    // FP32 subnormals alone fall back (ok=0), while FP16 min normal and min subnormal stay in range (ok=1).
    {
        std::vector<uint32_t> f32_sub_bits(4096, 0x00401234u);  // ~5.877e-39 (FP32 subnormal)
        const auto f32_sub = array_from_f32_bits(f32_sub_bits, {64, 64});
        const auto meta_sub = compute_prescale_meta(f32_sub);
        mx::eval(meta_sub);
        if (meta_sub.data<int32_t>()[1] != 0) {
            std::fprintf(stderr, "FAIL f32 subnormal should fall back (ok=0)\n");
            return false;
        }

        const float f16_min_norm = std::ldexp(1.0f, -14);
        const float f16_min_sub = std::ldexp(1.0f, -24);
        const auto a_norm = mx::full({64, 64}, f16_min_norm, mx::float32);
        const auto a_sub = mx::full({64, 64}, f16_min_sub, mx::float32);
        const auto s_norm = prescale_2d(a_norm);
        const auto s_sub = prescale_2d(a_sub);
        mx::eval(s_norm.meta, s_sub.meta, s_norm.fp16, s_sub.fp16);
        if (s_norm.meta.data<int32_t>()[1] != 1 || s_sub.meta.data<int32_t>()[1] != 1) {
            std::fprintf(stderr, "FAIL fp16 min normal/subnormal prescale ok\n");
            return false;
        }
        const auto rec_sub = mx::astype(s_sub.fp16, mx::float32) * std::ldexp(1.0f, s_sub.meta.data<int32_t>()[0]);
        mx::eval(rec_sub);
        if (rec_sub.data<float>()[0] != f16_min_sub) {
            std::fprintf(stderr, "FAIL fp16 min subnormal recovery\n");
            return false;
        }
    }

    // FTZ mixed case: 1.0f alongside 1e-40f subnormal flushes tiny value cleanly without NaN/Inf.
    {
        std::vector<uint32_t> bits(4096, 0x3F800000u);
        bits[7] = 0x00011C01u;
        const auto src = array_from_f32_bits(bits, {64, 64});
        const auto scaled = prescale_2d(src);
        const auto fin = mx::all(mx::isfinite(scaled.fp16));
        mx::eval(scaled.meta, scaled.fp16, fin);
        if (scaled.meta.data<int32_t>()[1] != 1 || !fin.item<bool>()) {
            std::fprintf(stderr, "FAIL mixed FTZ prescale\n");
            return false;
        }
    }

    // NaN / +Inf / -Inf must mark meta ok=0 so callers fall back to stock FP32.
    for (uint32_t nf_bits : {0x7F800000u, 0xFF800000u, 0x7FC01234u, 0xFFC05678u}) {
        std::vector<uint32_t> bits(4096, 0x3F800000u);
        bits[17] = nf_bits;
        const auto src = array_from_f32_bits(bits, {64, 64});
        const auto meta = compute_prescale_meta(src);
        mx::eval(meta);
        if (meta.data<int32_t>()[1] != 0) {
            std::fprintf(stderr, "FAIL nonfinite 0x%08x did not trigger fallback\n", nf_bits);
            return false;
        }
    }

    // Mixed dynamic range 1e-5..1e4 across rows triggers fallback (ok=0), while 1e-1..1e4 succeeds (ok=1).
    {
        auto m_wide = mx::ones({64, 64}, mx::float32) * 1e-5f;
        m_wide = mx::slice_update(m_wide, mx::ones({1, 64}, mx::float32) * 1e4f, {0, 0}, {1, 64});
        const auto meta_wide = compute_prescale_meta(m_wide);
        auto m_ok = mx::ones({64, 64}, mx::float32) * 1e-1f;
        m_ok = mx::slice_update(m_ok, mx::ones({1, 64}, mx::float32) * 1e4f, {0, 0}, {1, 64});
        const auto meta_ok = compute_prescale_meta(m_ok);
        mx::eval(meta_wide, meta_ok);
        if (meta_wide.data<int32_t>()[1] != 0 || meta_ok.data<int32_t>()[1] != 1) {
            std::fprintf(stderr, "FAIL dynamic range gate wide=%d ok=%d\n",
                         meta_wide.data<int32_t>()[1], meta_ok.data<int32_t>()[1]);
            return false;
        }
    }
    std::printf("scalar prescale adversarial checks PASSED\n");
    return true;
}

bool check_situ_prescale() {
    constexpr int rows = 129;
    constexpr int width = 8192;
    const auto packed = mx::random::normal({rows, 2 * width}, mx::float32, mx::random::key(811));
    const auto x = mx::slice(packed, {0, 0}, {rows, width});
    const auto gate = mx::slice(packed, {0, width}, {rows, 2 * width});
    static const auto stock = mx::compile(+[](const std::vector<mx::array>& inputs) {
        const auto& x = inputs[0];
        const auto& gate = inputs[1];
        return std::vector<mx::array>{
            (4.0f * mx::tanh(gate / 4.0f) * mx::sigmoid(gate)) * (25.0f * mx::tanh(x / 25.0f))};
    });
    const auto reference = stock({x, gate})[0];
    const auto fused = prescale_packed_situ(packed);
    const float error = mx::max(mx::abs(fused.original - reference)).item<float>();
    const auto control = prescale_2d(reference);
    if (error > 1e-4f || !mx::array_equal(control.meta, fused.scaled.meta).item<bool>() ||
        !mx::array_equal(mx::view(control.fp16, mx::uint16),
                         mx::view(fused.scaled.fp16, mx::uint16)).item<bool>()) {
        std::fprintf(stderr, "FAIL fused SiTU prescale max error %.9g\n", error);
        return false;
    }
    std::printf("fused SiTU prescale metadata and FP16 match at 0 ULP max error %.9g\n", error);
    return true;
}

bool check_sdpa_accuracy() {
    const double tol = 3e-3;
    const int N = 512;
    const int H = 8;
    const int D = 128;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    auto pack = [](const mx::array& a) {
        return mx::transpose(mx::expand_dims(a, 0), {0, 2, 1, 3});
    };

    // iid case
    {
        const auto q = mx::random::normal({N, H, D}, mx::float32, mx::random::key(201));
        const auto k = mx::random::normal({N, H, D}, mx::float32, mx::random::key(202));
        const auto v = mx::random::normal({N, H, D}, mx::float32, mx::random::key(203));
        if (!check_sdpa_case("sdpa_iid", q, k, v, 1, tol)) {
            return false;
        }
    }

    {
        const auto q = mx::random::normal({N, H, D}, mx::float32, mx::random::key(211));
        const auto k = mx::random::normal({N, H, D}, mx::float32, mx::random::key(212));
        const auto qkv = mx::random::normal({N, 3 * H * D}, mx::float32, mx::random::key(213));
        const auto v = mx::reshape(mx::slice(qkv, {0, 2 * H * D}, {N, 3 * H * D}), {N, H, D});
        const auto result = sdpa_prescaled_f16(q, k, v, scale);
        const auto reference = sdpa_prescaled_f16(q, k, mx::contiguous(v), scale);
        if (!mx::array_equal(mx::view(result, mx::uint32), mx::view(reference, mx::uint32)).item<bool>()) {
            std::fprintf(stderr, "FAIL strided SDPA values differ from contiguous values\n");
            return false;
        }
        std::printf("strided SDPA values match contiguous values at 0 ULP\n");
    }

    // sharp softmax case (clustered Q/K with gain=2.5)
    {
        std::mt19937 rng(777);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        constexpr int clusters = 32;
        std::vector<float> cent(static_cast<size_t>(clusters) * H * D);
        for (float& c : cent) c = nd(rng);
        std::vector<float> qv(static_cast<size_t>(N) * H * D);
        std::vector<float> kv(static_cast<size_t>(N) * H * D);
        std::vector<float> vv(static_cast<size_t>(N) * H * D);
        auto fill_qk = [&](std::vector<float>& dst) {
            std::vector<float> row(D);
            for (int n = 0; n < N; ++n) {
                const int cl = static_cast<int>(rng() % clusters);
                for (int h = 0; h < H; ++h) {
                    double ss = 0.0;
                    for (int d = 0; d < D; ++d) {
                        const float val = cent[(static_cast<size_t>(cl) * H + h) * D + d] + 0.7f * nd(rng);
                        row[d] = val;
                        ss += static_cast<double>(val) * val;
                    }
                    const float inv = static_cast<float>(1.0 / std::sqrt(ss / D + 1e-6));
                    for (int d = 0; d < D; ++d) {
                        dst[(static_cast<size_t>(n) * H + h) * D + d] = row[d] * inv * 2.5f;
                    }
                }
            }
        };
        fill_qk(qv);
        fill_qk(kv);
        for (float& x : vv) x = nd(rng);
        const mx::array q(qv.data(), {N, H, D}, mx::float32);
        const mx::array k(kv.data(), {N, H, D}, mx::float32);
        const mx::array v(vv.data(), {N, H, D}, mx::float32);
        if (!check_sdpa_case("sdpa_sharp", q, k, v, 1, tol)) {
            return false;
        }
    }

    // SDPA nonfinite marker and mixed dynamic range fallback
    {
        auto q = mx::random::normal({64, 4, 128}, mx::float32, mx::random::key(301));
        auto k = mx::random::normal({64, 4, 128}, mx::float32, mx::random::key(302));
        auto v = mx::random::normal({64, 4, 128}, mx::float32, mx::random::key(303));
        v = mx::slice_update(v, mx::array({std::numeric_limits<float>::infinity()}, {1, 1, 1}, mx::float32),
                             {0, 0, 0}, {1, 1, 1});
        std::vector<vf::Array> ok_flags;
        const auto out = sdpa_prescaled_f16(q, k, v, scale, &ok_flags);
        mx::eval(out, ok_flags[0]);
        if (ok_flags[0].item<int32_t>() != 0) {
            std::fprintf(stderr, "FAIL sdpa nonfinite did not set ok=0\n");
            return false;
        }
        const auto fb = sdpa_prescaled_f16(q, k, v, scale, nullptr);
        const auto ref = mx::reshape(
            mx::transpose(mx::fast::scaled_dot_product_attention(pack(q), pack(k), pack(v), scale), {0, 2, 1, 3}),
            {64, 4 * 128});
        if (!assert_bitwise_f32("sdpa_nonfinite_stock_fallback", fb, ref)) {
            return false;
        }
    }
    return true;
}

bool check_nax_shapes_and_nonfinite() {
    struct ProjShape {
        const char* name;
        int M;
        int N;
        int K;
    };
    const std::vector<ProjShape> shapes = {
        {"qkv_aligned", 64, 384, 128},
        {"o_aligned", 64, 128, 128},
        {"gate_up_aligned", 64, 512, 128},
        {"down_aligned", 64, 128, 256},
        {"cooperative_aligned", 256, 128, 192},
        {"cooperative_edge", 257, 131, 192},
        {"qkv_nonaligned", 67, 387, 132},
        {"o_nonaligned", 71, 133, 132},
        {"gate_up_nonaligned", 65, 519, 132},
        {"down_nonaligned", 67, 133, 260},
    };

    bool ok = true;
    for (const auto& s : shapes) {
        const auto x = mx::random::normal({s.M, s.K}, mx::float32, mx::random::key(400 + s.M));
        const auto w = mx::astype(mx::random::normal({s.N, s.K}, mx::float32, mx::random::key(500 + s.N)), mx::bfloat16);
        ok = ok && check_proj_case(s.name, x, w, 1, 2e-3);
    }

    // Verify NaN/Inf nonfinite marker preservation on NAX fallback path.
    {
        std::vector<uint32_t> xbits(64 * 128, 0x3F800000u);
        xbits[0] = 0x7F800000u;              // +Inf
        xbits[128] = 0xFF800000u;            // -Inf
        xbits[2 * 128] = 0x7FC01234u;        // qNaN
        const auto x = array_from_f32_bits(xbits, {64, 128});
        const auto w = mx::ones({64, 128}, mx::float32);
        std::vector<vf::Array> flags;
        const auto y = project_fp16_nax(x, w, &flags);
        const auto ref = mx::matmul(x, mx::transpose(w));
        mx::eval(y, ref, flags[0]);
        if (flags[0].item<int32_t>() != 0) {
            std::fprintf(stderr, "FAIL nax nonfinite did not fall back\n");
            return false;
        }
        const float* yp = y.data<float>();
        const float* rp = ref.data<float>();
        for (size_t i = 0; i < y.size(); ++i) {
            if (std::isnan(rp[i])) {
                if (!std::isnan(yp[i])) {
                    std::fprintf(stderr, "FAIL nax nonfinite lost NaN at %zu\n", i);
                    return false;
                }
            } else if (std::memcmp(&yp[i], &rp[i], sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL nax nonfinite mismatch at %zu: got=%g want=%g\n", i, yp[i], rp[i]);
                return false;
            }
        }
    }
    if (ok) {
        std::printf("MOSS 4-shape and nonfinite checks PASSED\n");
    }
    return ok;
}

// A cached weight has no source tensor, so every fallback reads its FP16 copy scaled back by 2^meta[0].
bool check_cached_weight_fallbacks() {
    // Nonfinite activations take the in-kernel fallback and keep NaN and Inf, as the uncached path does.
    {
        std::vector<uint32_t> xbits(64 * 128, 0x3F800000u);
        xbits[0] = 0x7F800000u;
        xbits[128] = 0xFF800000u;
        xbits[2 * 128] = 0x7FC01234u;
        const auto x = array_from_f32_bits(xbits, {64, 128});
        const auto w = mx::ones({64, 128}, mx::float32);
        const auto cached = prescale_2d(w);
        std::vector<vf::Array> flags;
        const auto y = project_fp16_nax(x, cached, &flags);
        const auto uncached = project_fp16_nax(x, w);
        mx::eval(y, uncached, flags[0]);
        if (flags[0].item<int32_t>() != 0 || !assert_bitwise_f32("cached_nonfinite_fallback", y, uncached)) {
            return false;
        }
    }
    // An exponent sum below the bound takes the fallback with the dequantized weight.
    {
        const auto x = mx::random::normal({64, 128}, mx::float32, mx::random::key(61)) * 1e-15f;
        const auto w = mx::random::normal({64, 128}, mx::float32, mx::random::key(62)) * 1e-14f;
        const auto cached = prescale_2d(w);
        std::vector<vf::Array> flags;
        const auto y = project_fp16_nax(x, cached, &flags);
        const auto ref = cpu_matmul_f64(x, dequantize_prescaled(cached));
        mx::eval(y, flags[0]);
        const double err = rel_l2_vs_f64(y, ref);
        std::printf("proj cached_exp_sum_fallback ok=%d rel_l2_f64=%.3e\n", flags[0].item<int32_t>(), err);
        if (flags[0].item<int32_t>() != 0 || !(err < 1e-5)) {
            std::fprintf(stderr, "FAIL cached exponent sum fallback\n");
            return false;
        }
    }
    // Below 4096 elements the projection is a stock matmul on the dequantized weight.
    {
        const auto x = mx::random::normal({8, 64}, mx::float32, mx::random::key(63));
        const auto w = mx::astype(mx::random::normal({48, 64}, mx::float32, mx::random::key(64)), mx::bfloat16);
        const auto cached = prescale_2d(w);
        const auto y = project_fp16_nax(x, cached);
        const auto ref = mx::matmul(x, mx::transpose(dequantize_prescaled(cached)));
        if (!assert_bitwise_f32("cached_small_bypass", y, ref)) {
            return false;
        }
        const auto dq = dequantize_prescaled(cached);
        const auto meta = cached.meta;
        const auto rebuilt = mx::astype(cached.fp16, mx::float32);
        mx::eval(dq, meta, rebuilt);
        const float scale = std::ldexp(1.0f, meta.data<int32_t>()[0]);
        const float* dp = dq.data<float>();
        const float* rp = rebuilt.data<float>();
        for (size_t i = 0; i < dq.size(); ++i) {
            if (dp[i] != rp[i] * scale) {
                std::fprintf(stderr, "FAIL dequantize_prescaled at %zu\n", i);
                return false;
            }
        }
    }
    std::printf("cached weight fallback checks PASSED\n");
    return true;
}

bool projection_kernel_runs() {
    try {
        const auto x = mx::random::normal({64, 128}, mx::float32, mx::random::key(1));
        const auto y = project_fp16_nax(x, mx::random::normal({64, 128}, mx::float32, mx::random::key(2)));
        mx::eval(y);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

} // namespace

int main() {
    mx::set_default_device(mx::Device::gpu);
    if (!sdpa_available(mx::Device::gpu)) {
        std::fprintf(stderr, "FP16 SDPA not available on GPU\n");
        return 1;
    }

    const bool has_nax = available(mx::Device::gpu);
    bool ok = true;
    ok = ok && check_prescale_special_bits();
    ok = ok && check_situ_prescale();
    ok = ok && check_sdpa_accuracy();
    // The projection kernel also runs without NAX acceleration on some GPUs.
    if (has_nax || projection_kernel_runs()) {
        ok = ok && check_cached_weight_fallbacks();
    }

    if (!has_nax) {
        std::printf("SKIP: NAX not available on GPU, scalar and SDPA checks %s\n",
                    ok ? "PASSED" : "FAILED");
        return ok ? 0 : 1;
    }

    ok = ok && check_nax_shapes_and_nonfinite();

    // 1. Edge tile shape + BF16/FP32 weights
    ok = ok && check_proj_case(
        "edge_67x128_bf16",
        mx::random::normal({67, 128}, mx::float32, mx::random::key(1)),
        mx::astype(mx::random::normal({96, 128}, mx::float32, mx::random::key(2)), mx::bfloat16),
        1, 5e-3);
    // 2. Overflow prevention: x ~ 1e5, w ~ 1e5 (each overflows FP16 without prescaling)
    ok = ok && check_proj_case(
        "overflow_1e5_x_1e5",
        mx::random::normal({64, 128}, mx::float32, mx::random::key(3)) * 1e5f,
        mx::random::normal({64, 128}, mx::float32, mx::random::key(4)) * 1e5f,
        1, 2e-3);
    // 3. Underflow & subnormal prevention: x ~ 1e-7, w ~ 1e-7
    ok = ok && check_proj_case(
        "underflow_1e-7_x_1e-7",
        mx::random::normal({64, 128}, mx::float32, mx::random::key(5)) * 1e-7f,
        mx::random::normal({64, 128}, mx::float32, mx::random::key(6)) * 1e-7f,
        1, 2e-3);
    // 4. High dynamic range across rows -> must fall back without clamping
    {
        auto w = mx::random::normal({64, 128}, mx::float32, mx::random::key(7)) * 1e-4f;
        auto big_row = mx::random::normal({1, 128}, mx::float32, mx::random::key(8)) * 1e5f;
        w = mx::slice_update(w, big_row, {0, 0}, {1, 128});
        auto x = mx::random::normal({64, 128}, mx::float32, mx::random::key(9));
        ok = ok && check_proj_case("oob_row_disparity_1e9", x, w, 0, 1e-5);
    }
    // 5. Extreme spike within a single row -> must fall back without clamping
    {
        auto w = mx::random::normal({64, 128}, mx::float32, mx::random::key(10)) * 1e-4f;
        w = mx::slice_update(w, mx::array({1e7f}, {1, 1}, mx::float32), {0, 0}, {1, 1});
        auto x = mx::random::normal({64, 128}, mx::float32, mx::random::key(11));
        ok = ok && check_proj_case("oob_single_spike_1e11", x, w, 0, 1e-5);
    }
    // 6. Extreme exponent outside safe FP32 ldexp bounds (w ~ 1e-35 -> exp < -110) -> fallback
    ok = ok && check_proj_case(
        "oob_exp_extreme_1e35_1e-35",
        mx::random::normal({64, 128}, mx::float32, mx::random::key(12)) * 1e35f,
        mx::random::normal({64, 128}, mx::float32, mx::random::key(13)) * 1e-35f,
        0, 1e-5);

    // 7. SDPA cases
    ok = ok && check_sdpa_case(
        "sdpa_normal",
        mx::random::normal({128, 4, 128}, mx::float32, mx::random::key(20)),
        mx::random::normal({128, 4, 128}, mx::float32, mx::random::key(21)),
        mx::random::normal({128, 4, 128}, mx::float32, mx::random::key(22)),
        1, 2e-3);
    ok = ok && check_sdpa_case(
        "sdpa_v_huge_1e5_qk_balanced",
        mx::random::normal({128, 4, 128}, mx::float32, mx::random::key(23)) * 1e5f,
        mx::random::normal({128, 4, 128}, mx::float32, mx::random::key(24)) * 1e-5f,
        mx::random::normal({128, 4, 128}, mx::float32, mx::random::key(25)) * 1e5f,
        1, 2e-3);
    ok = ok && check_sdpa_case(
        "sdpa_v_tiny_1e-7",
        mx::random::normal({128, 4, 128}, mx::float32, mx::random::key(26)),
        mx::random::normal({128, 4, 128}, mx::float32, mx::random::key(27)),
        mx::random::normal({128, 4, 128}, mx::float32, mx::random::key(28)) * 1e-7f,
        1, 2e-3);
    ok = ok && check_sdpa_case(
        "sdpa_oob_qk_both_1e5",
        mx::random::normal({128, 4, 128}, mx::float32, mx::random::key(29)) * 1e5f,
        mx::random::normal({128, 4, 128}, mx::float32, mx::random::key(30)) * 1e5f,
        mx::random::normal({128, 4, 128}, mx::float32, mx::random::key(31)),
        0, 1e-5);

    if (!ok) return 1;

    // Microbenchmark: MOSS 512x512 paired shape (2*1024 + 256 ~ 2304 rows) & 1024x1024 (4352 / 8450 rows)
    const int bench_shapes[3][3] = {
        {4352, 9216, 3072},
        {4352, 3072, 8192},
        {8450, 16384, 3072},
    };
    for (auto& s : bench_shapes) {
        const int M = s[0], N = s[1], K = s[2];
        const auto x = mx::random::normal({M, K}, mx::float32, mx::random::key(40));
        const auto w = mx::astype(mx::random::normal({N, K}, mx::float32, mx::random::key(41)), mx::bfloat16);
        const auto w_cached = prescale_2d(w);
        mx::eval(x, w, w_cached.fp16, w_cached.meta);

        for (int i = 0; i < 3; ++i) {
            auto r0 = mx::matmul(x, mx::transpose(mx::astype(w, mx::float32)));
            auto r1 = project_fp16_nax(x, w_cached);
            mx::eval(r0, r1);
        }
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 10; ++i) {
            auto r0 = mx::matmul(x, mx::transpose(mx::astype(w, mx::float32)));
            mx::eval(r0);
        }
        double ms_fp32 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 10.0;

        t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 10; ++i) {
            auto r1 = project_fp16_nax(x, w_cached);
            mx::eval(r1);
        }
        double ms_fp16 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 10.0;
        std::printf("bench proj [%d x %d x %d]: stock_tf32=%.3f ms (%.2f TF/s) | prescaled_fp16=%.3f ms (%.2f TF/s) | speedup=%.3fx\n",
                    M, N, K, ms_fp32, (2.0 * M * N * K) / (ms_fp32 * 1e9),
                    ms_fp16, (2.0 * M * N * K) / (ms_fp16 * 1e9), ms_fp32 / ms_fp16);
    }

    // Bench SDPA [4352, 24, 128] (one paired branch or 1024^2 branch)
    {
        const int L = 4352, H = 24, D = 128;
        const auto q = mx::random::normal({L, H, D}, mx::float32, mx::random::key(50));
        const auto k = mx::random::normal({L, H, D}, mx::float32, mx::random::key(51));
        const auto v = mx::random::normal({L, H, D}, mx::float32, mx::random::key(52));
        const float scale = 1.0f / std::sqrt(float(D));
        mx::eval(q, k, v);
        auto pack = [](const mx::array& a) { return mx::transpose(mx::expand_dims(a, 0), {0, 2, 1, 3}); };
        for (int i = 0; i < 3; ++i) {
            std::vector<vf::Array> flags;
            auto y0 = mx::fast::scaled_dot_product_attention(pack(q), pack(k), pack(v), scale);
            auto y1 = sdpa_prescaled_f16(q, k, v, scale, &flags);
            mx::eval(y0, y1, flags[0]);
        }
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 10; ++i) {
            auto y0 = mx::fast::scaled_dot_product_attention(pack(q), pack(k), pack(v), scale);
            mx::eval(y0);
        }
        double ms32 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 10.0;
        t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 10; ++i) {
            std::vector<vf::Array> flags;
            auto y1 = sdpa_prescaled_f16(q, k, v, scale, &flags);
            mx::eval(y1, flags[0]);
        }
        double ms16 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 10.0;
        std::printf("bench sdpa [%d x %d x %d]: stock_f32=%.3f ms | prescaled_f16=%.3f ms | speedup=%.3fx\n",
                    L, H, D, ms32, ms16, ms32 / ms16);
    }

    // Compact 2-layer stock-geometry DiT block ablation benchmark (512^2 paired rows = 2176, hidden=3072, ffn=8192, 24x128).
    {
        const int R = 2176, H_DIM = 3072, FFN = 8192, HEADS = 24, D_HEAD = 128, NLAYERS = 2;
        struct BlockW {
            mx::array w_qkv, w_o, w_gu, w_down;
            mx::array n1, n2, s_msa, sc_msa, g_msa, s_mlp, sc_mlp, g_mlp;
            PrescaledTensor c_qkv, c_o, c_gu, c_down;
        };
        std::vector<BlockW> blocks;
        blocks.reserve(NLAYERS);
        auto mk_bf16 = [](const mx::Shape& sh, uint64_t seed, float sc) {
            return mx::astype(mx::random::normal(sh, mx::float32, mx::random::key(seed)) * sc, mx::bfloat16);
        };
        for (int l = 0; l < NLAYERS; ++l) {
            const uint64_t b = 1000 + l * 32;
            auto w_qkv = mk_bf16({3 * H_DIM, H_DIM}, b + 0, 0.02f);
            auto w_o = mk_bf16({H_DIM, H_DIM}, b + 1, 0.02f);
            auto w_gu = mk_bf16({2 * FFN, H_DIM}, b + 2, 0.02f);
            auto w_down = mk_bf16({H_DIM, FFN}, b + 3, 0.02f);
            auto c_qkv = prescale_2d(w_qkv);
            auto c_o = prescale_2d(w_o);
            auto c_gu = prescale_2d(w_gu);
            auto c_down = prescale_2d(w_down);
            BlockW bw{
                std::move(w_qkv),
                std::move(w_o),
                std::move(w_gu),
                std::move(w_down),
                mx::ones({H_DIM}, mx::float32),
                mx::ones({H_DIM}, mx::float32),
                mx::random::normal({1, H_DIM}, mx::float32, mx::random::key(b + 4)) * 0.05f,
                mx::random::normal({1, H_DIM}, mx::float32, mx::random::key(b + 5)) * 0.05f,
                mx::ones({1, H_DIM}, mx::float32) * 0.25f,
                mx::random::normal({1, H_DIM}, mx::float32, mx::random::key(b + 6)) * 0.05f,
                mx::random::normal({1, H_DIM}, mx::float32, mx::random::key(b + 7)) * 0.05f,
                mx::ones({1, H_DIM}, mx::float32) * 0.25f,
                std::move(c_qkv),
                std::move(c_o),
                std::move(c_gu),
                std::move(c_down),
            };
            mx::eval(bw.w_qkv, bw.w_o, bw.w_gu, bw.w_down,
                     bw.c_qkv.fp16, bw.c_qkv.meta, bw.c_o.fp16, bw.c_o.meta,
                     bw.c_gu.fp16, bw.c_gu.meta, bw.c_down.fp16, bw.c_down.meta,
                     bw.s_msa, bw.sc_msa, bw.g_msa, bw.s_mlp, bw.sc_mlp, bw.g_mlp);
            blocks.push_back(std::move(bw));
        }
        const auto x0 = mx::random::normal({R, H_DIM}, mx::float32, mx::random::key(2026));
        mx::eval(x0);
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D_HEAD));

        auto run_stack = [&](bool use_proj, bool use_sdpa) {
            mx::array x = x0;
            std::vector<vf::Array> proj_flags;
            std::vector<vf::Array> sdpa_flags;
            for (const auto& bw : blocks) {
                const auto h1 = mx::fast::rms_norm(x, bw.n1, 1e-6f) * (1.0f + bw.sc_msa) + bw.s_msa;
                const auto qkv = use_proj
                    ? project_fp16_nax(h1, bw.c_qkv, &proj_flags)
                    : mx::matmul(h1, mx::transpose(mx::astype(bw.w_qkv, mx::float32)));
                const auto q = mx::reshape(mx::slice(qkv, {0, 0}, {R, H_DIM}), {R, HEADS, D_HEAD});
                const auto k = mx::reshape(mx::slice(qkv, {0, H_DIM}, {R, 2 * H_DIM}), {R, HEADS, D_HEAD});
                const auto v = mx::reshape(mx::slice(qkv, {0, 2 * H_DIM}, {R, 3 * H_DIM}), {R, HEADS, D_HEAD});
                mx::array attn_out = use_sdpa
                    ? sdpa_prescaled_f16(q, k, v, attn_scale, &sdpa_flags)
                    : mx::reshape(
                        mx::transpose(
                            mx::fast::scaled_dot_product_attention(
                                mx::transpose(mx::expand_dims(q, 0), {0, 2, 1, 3}),
                                mx::transpose(mx::expand_dims(k, 0), {0, 2, 1, 3}),
                                mx::transpose(mx::expand_dims(v, 0), {0, 2, 1, 3}),
                                attn_scale),
                            {0, 2, 1, 3}),
                        {R, H_DIM});
                const auto o = use_proj
                    ? project_fp16_nax(attn_out, bw.c_o, &proj_flags)
                    : mx::matmul(attn_out, mx::transpose(mx::astype(bw.w_o, mx::float32)));
                x = x + bw.g_msa * o;
                const auto h2 = mx::fast::rms_norm(x, bw.n2, 1e-6f) * (1.0f + bw.sc_mlp) + bw.s_mlp;
                const auto gu = use_proj
                    ? project_fp16_nax(h2, bw.c_gu, &proj_flags)
                    : mx::matmul(h2, mx::transpose(mx::astype(bw.w_gu, mx::float32)));
                const auto gate = mx::slice(gu, {0, 0}, {R, FFN});
                const auto up = mx::slice(gu, {0, FFN}, {R, 2 * FFN});
                const auto silu_up = (gate * mx::sigmoid(gate)) * up;
                const auto down = use_proj
                    ? project_fp16_nax(silu_up, bw.c_down, &proj_flags)
                    : mx::matmul(silu_up, mx::transpose(mx::astype(bw.w_down, mx::float32)));
                x = x + bw.g_mlp * down;
            }
            if (!sdpa_flags.empty()) {
                mx::eval(x, mx::all(mx::concatenate(sdpa_flags, 0)));
            } else if (!proj_flags.empty()) {
                mx::eval(x, mx::concatenate(proj_flags, 0));
            } else {
                mx::eval(x);
            }
            return x;
        };

        const auto ref_out = run_stack(false, false);
        struct AblMode { const char* name; bool proj; bool sdpa; };
        const AblMode modes[] = {
            {"stock_fp32", false, false},
            {"fp16_proj_only", true, false},
            {"fp16_sdpa_only", false, true},
            {"fp16_proj_and_sdpa", true, true},
        };
        double baseline_ms = 0.0;
        for (const auto& m : modes) {
            for (int i = 0; i < 2; ++i) {
                (void)run_stack(m.proj, m.sdpa);
            }
            auto t0 = std::chrono::steady_clock::now();
            mx::array last(0.0f);
            for (int i = 0; i < 5; ++i) {
                last = run_stack(m.proj, m.sdpa);
            }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 5.0;
            if (!m.proj && !m.sdpa) {
                baseline_ms = ms;
            }
            const auto rel = mx::sqrt(mx::sum(mx::square(last - ref_out)))
                / mx::maximum(mx::sqrt(mx::sum(mx::square(ref_out))), mx::array(1e-30f));
            const auto fin = mx::all(mx::isfinite(last));
            mx::eval(rel, fin);
            const float err = rel.item<float>();
            const bool is_fin = fin.item<bool>();
            std::printf("dit_2layer_%-18s ms=%.3f speedup=%.3fx rel_l2=%.3e finite=%d\n",
                        m.name, ms, baseline_ms / ms, err, is_fin ? 1 : 0);
            if (!is_fin || err > 1e-2f) {
                std::fprintf(stderr, "FAIL dit_2layer_%s\n", m.name);
                return 1;
            }
        }
    }

    std::printf("ALL moss_fp16_nax checks PASSED\n");
    return 0;
}
