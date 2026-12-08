// Build on Apple silicon with MLX 0.32.5:
//   c++ -std=c++20 -O2 -Wall -Wextra -Werror -Inative -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" \
//     tests/native_moss_dit_fused.cpp native/moss_dit.cpp native/moss_vae.cpp \
//     -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc \
//     -framework Metal -framework Foundation -framework Accelerate \
//     -o target/native_moss_dit_fused

#include "moss_dit.hpp"

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace mx = mlx::core;
using namespace vf;
using namespace vf::moss;

namespace {

bool assert_bitwise_equal(const char* label, const Array& actual, const Array& expected) {
    if (actual.shape() != expected.shape() || actual.dtype() != expected.dtype()) {
        std::fprintf(stderr, "FAIL %s: shape/dtype mismatch\n", label);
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
    std::printf("%s: 0-ULP bitwise exact (%zu elements)\n", label, n);
    return true;
}

bool test_qk_norm_rope_parity() {
    struct Case {
        const char* name;
        int N;
        int H;
        mx::Dtype qkv_dt;
        mx::Dtype w_dt;
        bool strided;
    };
    const std::vector<Case> cases = {
        {"d128_f32_bf16_contig_n64", 64, 24, mx::float32, mx::bfloat16, false},
        {"d128_f32_bf16_joint_strided_n1057", 1057, 24, mx::float32, mx::bfloat16, true},
        {"d128_bf16_bf16_strided_n273", 273, 24, mx::bfloat16, mx::bfloat16, true},
        {"d128_f32_f32_strided_n1", 1, 24, mx::float32, mx::float32, true},
        {"d128_f32_f32_strided_n257", 257, 24, mx::float32, mx::float32, true},
        {"d128_f32_bf16_empty_n0", 0, 24, mx::float32, mx::bfloat16, false},
    };
    constexpr int D = 128;
    constexpr int half = D / 2;
    for (const auto& c : cases) {
        const int hidden = c.H * D;
        const int total_n = c.strided ? (c.N + 13) : c.N;
        const auto qkv_full = mx::astype(
            mx::random::normal({total_n, 3 * hidden}, mx::float32, mx::random::key(5000 + c.N + D)),
            c.qkv_dt);
        const auto qw = mx::astype(
            mx::ones({D}, mx::float32)
                + mx::random::normal({D}, mx::float32, mx::random::key(5100 + D)) * 0.2f,
            c.w_dt);
        const auto kw = mx::astype(
            mx::ones({D}, mx::float32)
                + mx::random::normal({D}, mx::float32, mx::random::key(5200 + D)) * 0.2f,
            c.w_dt);
        const auto theta = mx::random::normal({total_n, 1, half}, mx::float32, mx::random::key(5300 + c.N));
        const auto cos_full = mx::cos(theta);
        const auto sin_full = mx::sin(theta);
        mx::eval(qkv_full, qw, kw, cos_full, sin_full);

        const auto qkv = c.strided ? mx::slice(qkv_full, {7, 0}, {7 + c.N, 3 * hidden}) : qkv_full;
        const auto cos_v = c.strided ? mx::slice(cos_full, {7, 0, 0}, {7 + c.N, 1, half}) : cos_full;
        const auto sin_v = c.strided ? mx::slice(sin_full, {7, 0, 0}, {7 + c.N, 1, half}) : sin_full;

        DitConfig cfg{};
        cfg.heads = c.H;
        cfg.head_dim = D;
        cfg.hidden = hidden;

        const auto q_in = mx::reshape(mx::slice(qkv, {0, 0}, {c.N, hidden}), {c.N, c.H, D});
        const auto k_in = mx::reshape(mx::slice(qkv, {0, hidden}, {c.N, 2 * hidden}), {c.N, c.H, D});
        auto stock_rot = [&](const Array& x, const Array& w) {
            const auto normed = mx::fast::rms_norm(x, w, 1e-6f);
            const auto re = mx::astype(mx::slice(normed, {0, 0, 0}, {c.N, c.H, half}), mx::float32);
            const auto im = mx::astype(mx::slice(normed, {0, 0, half}, {c.N, c.H, D}), mx::float32);
            return mx::astype(
                mx::concatenate({re * cos_v - im * sin_v, im * cos_v + re * sin_v}, -1),
                c.qkv_dt);
        };
        const auto q_ref = stock_rot(q_in, qw);
        const auto k_ref = stock_rot(k_in, kw);
        const auto [q_got, k_got] = qk_norm_rope_fused(qkv, qw, kw, cos_v, sin_v, cfg);
        if (!assert_bitwise_equal((std::string(c.name) + "_q").c_str(), q_got, q_ref)
            || !assert_bitwise_equal((std::string(c.name) + "_k").c_str(), k_got, k_ref)) {
            return false;
        }
    }
    return true;
}

bool test_rejects_unsupported_layouts() {
    auto expect_throw = [](const char* label, auto&& fn) {
        try {
            fn();
            std::fprintf(stderr, "FAIL %s: expected invalid_argument\n", label);
            return false;
        } catch (const std::invalid_argument&) {
            std::printf("%s: rejected as expected\n", label);
            return true;
        }
    };

    // Non-128 head_dim must be rejected rather than silently diverging from stock.
    {
        DitConfig cfg{};
        cfg.heads = 4;
        cfg.head_dim = 96;
        cfg.hidden = 384;
        const auto qkv = mx::zeros({8, 3 * cfg.hidden}, mx::float32);
        const auto w = mx::ones({cfg.head_dim}, mx::bfloat16);
        const auto c = mx::ones({8, 1, cfg.head_dim / 2}, mx::float32);
        const auto s = mx::zeros({8, 1, cfg.head_dim / 2}, mx::float32);
        if (!expect_throw("reject_d96", [&] { (void)qk_norm_rope_fused(qkv, w, w, c, s, cfg); })) {
            return false;
        }
    }

    // BF16 activations with FP32 norm weights promote to FP32 in stock and must be rejected here.
    {
        DitConfig cfg{};
        cfg.heads = 4;
        cfg.head_dim = 128;
        cfg.hidden = 512;
        const auto qkv = mx::zeros({8, 3 * cfg.hidden}, mx::bfloat16);
        const auto w = mx::ones({cfg.head_dim}, mx::float32);
        const auto c = mx::ones({8, 1, cfg.head_dim / 2}, mx::float32);
        const auto s = mx::zeros({8, 1, cfg.head_dim / 2}, mx::float32);
        if (!expect_throw("reject_bf16_f32_weight", [&] { (void)qk_norm_rope_fused(qkv, w, w, c, s, cfg); })) {
            return false;
        }
    }
    return true;
}

} // namespace

int main() {
    mx::set_default_device(mx::Device::gpu);
    bool ok = true;
    ok = ok && test_qk_norm_rope_parity();
    ok = ok && test_rejects_unsupported_layouts();
    if (!ok) {
        return 1;
    }
    std::printf("ALL native_moss_dit_fused checks PASSED\n");
    return 0;
}
