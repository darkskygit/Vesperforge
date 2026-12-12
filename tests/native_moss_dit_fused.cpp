// Build on Apple silicon with MLX 0.32.5:
//   c++ -std=c++20 -O2 -Wall -Wextra -Werror -Inative -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" \
//     tests/native_moss_dit_fused.cpp native/moss_dit.cpp native/moss_vae.cpp \
//     -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc \
//     -framework Metal -framework Foundation -framework Accelerate \
//     -o target/native_moss_dit_fused

#include "moss_dit.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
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
    const auto a = mx::contiguous(actual);
    const auto e = mx::contiguous(expected);
    mx::eval(a, e);
    mx::synchronize();
    const auto* ap = a.data<unsigned char>();
    const auto* ep = e.data<unsigned char>();
    const size_t n = a.size();
    const size_t bytes = a.itemsize();
    size_t diffs = 0;
    for (size_t i = 0; i < n; ++i) {
        if (std::memcmp(ap + i * bytes, ep + i * bytes, bytes) != 0) {
            if (diffs == 0) {
                std::fprintf(stderr, "FAIL %s: first bit diff at %zu\n", label, i);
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

Array packed_situ_reference(const Array& packed, int ffn) {
    const auto f32 = mx::astype(packed, mx::float32);
    const int n = packed.shape(0);
    const auto x = mx::slice(f32, {0, 0}, {n, ffn});
    const auto gate = mx::slice(f32, {0, ffn}, {n, 2 * ffn});
    return mx::astype(
        (4.0f * mx::tanh(gate / 4.0f) * mx::sigmoid(gate)) * (25.0f * mx::tanh(x / 25.0f)),
        packed.dtype());
}

Array situ_edge_input(int ffn) {
    constexpr std::array<uint16_t, 22> bits{
        0x0000, 0x8000, 0x0001, 0x8001, 0x007f, 0x807f, 0x0080, 0x8080,
        0x3f7f, 0xbf7f, 0x4080, 0xc080, 0x41c8, 0xc1c8, 0x42b0, 0xc2b0,
        0x7f7f, 0xff7f, 0x7f80, 0xff80, 0x7fc1, 0xffc1,
    };
    std::vector<uint16_t> packed(4 * ffn);
    for (size_t i = 0; i < bits.size(); ++i) {
        for (size_t j = 0; j < bits.size(); ++j) {
            const size_t col = i * bits.size() + j;
            packed[col] = bits[i];
            packed[ffn + col] = bits[j];
            packed[2 * ffn + col] = bits[j];
            packed[3 * ffn + col] = bits[i];
        }
    }
    return mx::view(Array(packed.begin(), {2, 2 * ffn}, mx::uint16), mx::bfloat16);
}

bool test_compiled_situ_parity() {
    constexpr int stock_ffn = 8192;
    constexpr int rows = 7;
    const auto source = mx::random::normal(
        {rows, 2 * stock_ffn + 2}, mx::bfloat16, mx::random::key(5400));
    const auto strided = mx::slice(source, {0, 1}, {rows, 2 * stock_ffn + 1});
    const auto packed = mx::contiguous(strided);
    const auto fp32 = mx::astype(packed, mx::float32);
    const auto edges = situ_edge_input(stock_ffn);
    mx::eval(source, strided, packed, fp32, edges);

    static const auto compiled_reference = mx::compile(+[](const std::vector<Array>& inputs) {
        return std::vector<Array>{packed_situ_reference(inputs[0], stock_ffn)};
    });
    struct Case {
        const char* label;
        Array input;
        int ffn;
        bool compile;
        bool expect_compiled;
    };
    const std::array cases{
        Case{"situ_bf16_packed", packed, stock_ffn, true, true},
        Case{"situ_fp32_packed", fp32, stock_ffn, true, true},
        Case{"situ_bf16_strided_pack", strided, stock_ffn, true, true},
        Case{"situ_bf16_edges", edges, stock_ffn, true, true},
        Case{"situ_bf16_nonstock_width",
             mx::slice(source, {0, 1}, {rows, 2 * (stock_ffn - 1) + 1}), stock_ffn - 1, true, false},
        Case{"situ_bf16_uncompiled", packed, stock_ffn, false, false},
    };
    for (const auto& c : cases) {
        DitConfig cfg{};
        cfg.ffn = c.ffn;
        DenoiseOptions options{};
        options.compiled_situ = c.compile;
        DenoiseStats stats{};
        const auto got = dit_situ(c.input, cfg, options, &stats);
        if (stats.compiled_gpu_outputs != static_cast<size_t>(c.expect_compiled)) {
            std::fprintf(stderr, "FAIL %s: unexpected compiled SiTU route\n", c.label);
            return false;
        }
        if (c.expect_compiled && c.input.dtype() == mx::bfloat16) {
            const auto views = std::count_if(got.inputs().begin(), got.inputs().end(), [&](const Array& input) {
                return input.dtype() == mx::bfloat16 && input.shape() == got.shape();
            });
            if (views != 2) {
                std::fprintf(stderr, "FAIL %s: compiled SiTU requires two BF16 views\n", c.label);
                return false;
            }
        }
        const auto ref = c.expect_compiled
            ? compiled_reference({c.input})[0]
            : packed_situ_reference(c.input, c.ffn);
        if (!assert_bitwise_equal(c.label, got, ref)) {
            return false;
        }
    }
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
    ok = ok && test_compiled_situ_parity();
    ok = ok && test_qk_norm_rope_parity();
    ok = ok && test_rejects_unsupported_layouts();
    if (!ok) {
        return 1;
    }
    std::printf("ALL native_moss_dit_fused checks PASSED\n");
    return 0;
}
