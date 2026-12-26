// Build on Apple silicon with MLX 0.32.5:
//   c++ -std=c++20 -O2 -Wall -Wextra -Werror -Inative -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" \
//     tests/native_moss_dit_fused.cpp native/moss_dit.cpp native/moss_vae.cpp \
//     native/image_projection.cpp \
//     -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc \
//     -framework Metal -framework Foundation -framework Accelerate \
//     -o target/native_moss_dit_fused

#include "image_projection.hpp"
#include "moss_dit.hpp"
#include "moss_norm_residual.hpp"

#include <mlx/primitives.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace mx = mlx::core;
using namespace vf;
using namespace vf::moss;

namespace {

struct ScopedDevice {
    mx::Device prev;
    explicit ScopedDevice(mx::Device d) : prev(mx::default_device()) { mx::set_default_device(d); }
    ~ScopedDevice() { mx::set_default_device(prev); }
};

bool fail(const char* label) {
    std::fprintf(stderr, "FAIL %s\n", label);
    return false;
}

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

bool test_compiled_situ_parity() {
    ScopedEnv force_compiled("VESPERFORGE_MOSS_FUSED_SITU", "0");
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

Array make_comfy_quant_u8() {
    static constexpr const char kJson[] =
        R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256})";
    const auto* ptr = reinterpret_cast<const uint8_t*>(kJson);
    const int len = static_cast<int>(std::strlen(kJson));
    auto arr = Array(ptr, {len}, mx::uint8);
    mx::eval(arr);
    return arr;
}

Array make_comfy_attention_config_u8() {
    static constexpr const char kJson[] = R"({"backend":"sdpa"})";
    const auto* ptr = reinterpret_cast<const uint8_t*>(kJson);
    const int len = static_cast<int>(std::strlen(kJson));
    auto arr = Array(ptr, {len}, mx::uint8);
    mx::eval(arr);
    return arr;
}

Weights make_synthetic_convrot_dit_weights(int num_layers, int hidden, int head_dim, int ffn,
                                           int text_in, int latent_ch,
                                           mx::Dtype boundary_dtype = mx::float32) {
    Weights w;
    uint64_t seed = 7000;
    const auto cq = make_comfy_quant_u8();
    const auto attn_cfg = make_comfy_attention_config_u8();
    auto add_dense = [&](const std::string& name, const mx::Shape& shape, float scale,
                         mx::Dtype dt) {
        ++seed;
        auto arr = mx::astype(mx::random::normal(shape, mx::float32, mx::random::key(seed)) * scale, dt);
        mx::eval(arr);
        w.tensors.emplace(name, std::move(arr));
    };
    auto add_convrot = [&](const std::string& prefix, int n, int k, bool add_bias, bool scalar_scale) {
        ++seed;
        const auto w_f32 = mx::random::normal({n, k}, mx::float32, mx::random::key(seed)) * 0.04f;
        const auto w_rot = vf::image_proj::apply_conference_h256(w_f32);
        Array scale_raw(0.0f);
        Array w_q(0);
        if (scalar_scale) {
            const auto amax = mx::max(mx::abs(w_rot));
            scale_raw = mx::maximum(amax / 127.0f, Array(1e-6f, mx::float32));
            w_q = mx::astype(mx::clip(mx::round(w_rot / scale_raw), Array(-127.0f), Array(127.0f)), mx::int8);
        } else {
            const auto amax = mx::max(mx::abs(w_rot), /*axis=*/1, /*keepdims=*/true);
            scale_raw = mx::maximum(amax / 127.0f, Array(1e-6f, mx::float32));
            w_q = mx::astype(mx::clip(mx::round(w_rot / scale_raw), Array(-127.0f), Array(127.0f)), mx::int8);
        }
        mx::eval(w_q, scale_raw);
        w.tensors.emplace(prefix + ".weight", std::move(w_q));
        w.tensors.emplace(prefix + ".weight_scale", std::move(scale_raw));
        w.tensors.emplace(prefix + ".comfy_quant", cq);
        if (add_bias) {
            add_dense(prefix + ".bias", {n}, 0.02f, boundary_dtype);
        }
    };

    for (int l = 0; l < num_layers; ++l) {
        const auto p = "layers." + std::to_string(l);
        const bool scalar_scale = (l % 2) == 1;
        add_convrot(p + ".proj.qkv", 3 * hidden, hidden, true, scalar_scale);
        add_convrot(p + ".proj.o", hidden, hidden, true, scalar_scale);
        add_convrot(p + ".proj.ffn_up_gate", 2 * ffn, hidden, true, scalar_scale);
        add_convrot(p + ".proj.ffn_down", hidden, ffn, true, scalar_scale);
        add_dense(p + ".norm1.weight", {hidden}, 1.0f, boundary_dtype);
        add_dense(p + ".norm2.weight", {hidden}, 1.0f, boundary_dtype);
        add_dense(p + ".q_norm.weight", {head_dim}, 1.0f, boundary_dtype);
        add_dense(p + ".k_norm.weight", {head_dim}, 1.0f, boundary_dtype);
        w.tensors.emplace(p + ".comfy_attention.config", attn_cfg);
    }

    add_convrot("text_embedder.proj", hidden, text_in, true, false);
    {
        const std::string p = "text_embedder.blocks.0";
        add_convrot(p + ".qkv", 3 * hidden, hidden, true, false);
        add_convrot(p + ".proj", hidden, hidden, true, false);
        add_convrot(p + ".ffn_up", ffn, hidden, true, false);
        add_convrot(p + ".ffn_gate", ffn, hidden, true, false);
        add_convrot(p + ".ffn_down", hidden, ffn, true, false);
        add_dense(p + ".norm1.weight", {hidden}, 1.0f, boundary_dtype);
        add_dense(p + ".norm2.weight", {hidden}, 1.0f, boundary_dtype);
        add_dense(p + ".q_norm.weight", {head_dim}, 1.0f, boundary_dtype);
        add_dense(p + ".k_norm.weight", {head_dim}, 1.0f, boundary_dtype);
        w.tensors.emplace(p + ".comfy_attention.config", attn_cfg);
    }
    add_dense("time_embedding.0.weight", {hidden, 256}, 0.03f, boundary_dtype);
    add_dense("time_embedding.0.bias", {hidden}, 0.01f, boundary_dtype);
    add_dense("time_embedding.2.weight", {hidden, hidden}, 0.03f, boundary_dtype);
    add_dense("time_embedding.2.bias", {hidden}, 0.01f, boundary_dtype);
    add_dense("shared_block_modulation.weight", {6 * hidden, hidden}, 0.02f, boundary_dtype);
    add_dense("shared_block_modulation.bias", {6 * hidden}, 0.01f, boundary_dtype);
    add_dense("video_embedder.weight", {hidden, latent_ch}, 0.03f, boundary_dtype);
    add_dense("video_embedder.bias", {hidden}, 0.01f, boundary_dtype);
    add_dense("video_head_modulation.weight", {2 * hidden, hidden}, 0.02f, boundary_dtype);
    add_dense("video_head_modulation.bias", {2 * hidden}, 0.01f, boundary_dtype);
    add_dense("final_norm_video.weight", {hidden}, 1.0f, boundary_dtype);
    add_convrot("final_linear_video", latent_ch, hidden, true, false);
    return w;
}

struct ScopedW8A8Ref {
    explicit ScopedW8A8Ref(bool enable) {
        if (enable) {
            setenv("VESPERFORGE_W8A8_REF", "1", 1);
        } else {
            unsetenv("VESPERFORGE_W8A8_REF");
        }
    }
    ~ScopedW8A8Ref() { unsetenv("VESPERFORGE_W8A8_REF"); }
};

Weights clone_weights(const Weights& src) {
    Weights dst;
    dst.tensors = src.tensors;
    return dst;
}

bool test_convrot_w8a8_parity() {
    constexpr int num_layers = 2;
    constexpr int hidden = 512;
    constexpr int head_dim = 128;
    constexpr int ffn = 512;
    constexpr int text_in = 256;
    constexpr int latent_ch = 128;

    Weights raw = make_synthetic_convrot_dit_weights(num_layers, hidden, head_dim, ffn, text_in, latent_ch);
    Weights prepared = clone_weights(raw);
    const int n_prepared = vf::image_proj::prepare_convrot_weights(prepared);
    // 2 layers * 4 block projs + text_embedder.proj + 5 text block projs + final_linear_video = 15
    if (n_prepared != 15) {
        std::fprintf(stderr, "FAIL convrot_prepare: expected 15 layers, got %d\n", n_prepared);
        return false;
    }
    const auto cfg = DitConfig::from_weights(prepared);
    if (supports_bf16_projections_for_config(prepared, cfg)) {
        std::fprintf(stderr, "FAIL convrot_supports_bf16: expected false for int8_convrot\n");
        return false;
    }

    DenoiseOptions opts{};
    opts.compiled_situ = true;
    opts.compiled_residual = true;
    opts.async_blocks = false;
    opts.bf16_trunk = false;
    opts.nax_keep_o_fp32 = true;

    // Stock channel widths exercise both fused activation producers across two blocks.
    {
        const DitConfig stock{};
        auto weights = make_synthetic_convrot_dit_weights(2, stock.hidden, stock.head_dim,
            stock.ffn, text_in, latent_ch);
        if (image_proj::prepare_convrot_weights(weights) != 15) {
            return fail("stock-width ConvRot fixture preparation");
        }
        DenoiseOptions step_options = opts;
        step_options.async_blocks = true;
        const auto encoded = mx::random::normal({10, text_in}, mx::float32, mx::random::key(8180));
        const auto latent = mx::random::normal({1, 5, 5, latent_ch}, mx::float32, mx::random::key(8181));
        mx::eval(encoded, latent);
        Denoiser denoiser(weights, encoded, 5, 5, step_options);
        const auto forward = [&](const char* fused) {
            ScopedEnv env("VESPERFORGE_MOSS_FUSED_W8A8", fused);
            const auto result = denoiser.forward(latent, 0.75f, -1, nullptr, ProjectionMode::fp32, {});
            mx::eval(result);
            return result;
        };
        ScopedEnv situ_env("VESPERFORGE_MOSS_FUSED_SITU", "1");
        const auto before = moss_dit_situ_vec4_dispatch_count();
        const auto stock_output = forward("0");
        const auto stock_dispatches = moss_dit_situ_vec4_dispatch_count();
        const auto fused_output = forward("1");
        if (stock_dispatches != before + 2 || moss_dit_situ_vec4_dispatch_count() != stock_dispatches) {
            return fail("stock-width ConvRot did not exercise the fused SiTU route");
        }
        if (!mx::all(mx::isfinite(stock_output)).item<bool>()) {
            return fail("stock-width ConvRot produced nonfinite output");
        }
        if (!assert_bitwise_equal("convrot_stock_width_w8a8_env", fused_output, stock_output)) {
            return false;
        }

        const auto neg = mx::random::normal({9, text_in}, mx::float32, mx::random::key(8182));
        Denoiser negative(weights, neg, 5, 5, step_options);
        const auto paired = [&](const char* fused, int skip_layer) {
            ScopedEnv env("VESPERFORGE_MOSS_FUSED_PAIR_H256", fused);
            auto [p, n] = denoiser.forward_pair(negative, latent, 0.75f, skip_layer,
                                                nullptr, ProjectionMode::fp32, {});
            mx::eval(p, n);
            return std::pair{p, n};
        };
        for (const int skip_layer : {-1, 0}) {
            const auto [base_pos, base_neg] = paired("0", skip_layer);
            const auto [fused_pos, fused_neg] = paired("1", skip_layer);
            if (!assert_bitwise_equal("convrot_stock_width_pair_pos", fused_pos, base_pos) ||
                !assert_bitwise_equal("convrot_stock_width_pair_neg", fused_neg, base_neg)) {
                return false;
            }
        }
    }

    // 1. Non-aligned small-M single forward (M = 25 + 10 = 35, exercises w8a8_nax_sg1 / edge).
    {
        const auto enc = mx::random::normal({10, text_in}, mx::float32, mx::random::key(8100));
        const auto latent = mx::random::normal({1, 5, 5, latent_ch}, mx::float32, mx::random::key(8101));
        mx::eval(enc, latent);

        Array out_fast(0.0f);
        {
            ScopedW8A8Ref guard(false);
            Denoiser d(prepared, enc, 5, 5, opts);
            out_fast = d.forward(latent, 0.75f, -1, nullptr, ProjectionMode::fp32, {});
            mx::eval(out_fast);
        }
        Array out_ref(0.0f);
        {
            ScopedW8A8Ref guard(true);
            Denoiser d(prepared, enc, 5, 5, opts);
            out_ref = d.forward(latent, 0.75f, -1, nullptr, ProjectionMode::fp32, {});
            mx::eval(out_ref);
        }
        if (out_fast.dtype() != mx::float32) {
            std::fprintf(stderr, "FAIL convrot_single_m35: expected FP32 output\n");
            return false;
        }
        if (!mx::all(mx::isfinite(out_fast)).item<bool>()) {
            std::fprintf(stderr, "FAIL convrot_single_m35: non-finite output\n");
            return false;
        }
        if (!assert_bitwise_equal("convrot_single_m35", out_fast, out_ref)) {
            return false;
        }
    }

    // 2. Non-aligned paired CFG forward (split = 56 + 11 = 67, paired M = 134, exercises w8a8_nax_sg4 edge tiles).
    {
        const auto enc_pos = mx::random::normal({11, text_in}, mx::float32, mx::random::key(8200));
        const auto enc_neg = mx::random::normal({11, text_in}, mx::float32, mx::random::key(8201));
        const auto latent = mx::random::normal({1, 8, 7, latent_ch}, mx::float32, mx::random::key(8202));
        mx::eval(enc_pos, enc_neg, latent);

        Array pos_fast(0.0f), neg_fast(0.0f);
        {
            ScopedW8A8Ref guard(false);
            Denoiser d_pos(prepared, enc_pos, 8, 7, opts);
            Denoiser d_neg(prepared, enc_neg, 8, 7, opts);
            auto [p, n] = d_pos.forward_pair(d_neg, latent, 0.5f, -1, nullptr, ProjectionMode::fp32, {});
            pos_fast = std::move(p);
            neg_fast = std::move(n);
            mx::eval(pos_fast, neg_fast);
        }
        Array pos_ref(0.0f), neg_ref(0.0f);
        {
            ScopedW8A8Ref guard(true);
            Denoiser d_pos(prepared, enc_pos, 8, 7, opts);
            Denoiser d_neg(prepared, enc_neg, 8, 7, opts);
            auto [p, n] = d_pos.forward_pair(d_neg, latent, 0.5f, -1, nullptr, ProjectionMode::fp32, {});
            pos_ref = std::move(p);
            neg_ref = std::move(n);
            mx::eval(pos_ref, neg_ref);
        }
        if (!assert_bitwise_equal("convrot_paired_m134_pos", pos_fast, pos_ref)
            || !assert_bitwise_equal("convrot_paired_m134_neg", neg_fast, neg_ref)) {
            return false;
        }
    }

    // 3. MossModel constructor + staged insert_pristine_tensor/finalize_dit_weights parity via MossRun::advance.
    {
        MossModel direct_model(clone_weights(raw), std::nullopt, "", opts, false, false);
        NativeTensorBytes quantized_pristine{};
        quantized_pristine.dtype = NativeDType::i8;
        bool rejected_lora = false;
        try {
            direct_model.apply_lora_to_tensor("layers.0.proj.o.weight", quantized_pristine, nullptr, 0, true);
        } catch (const std::runtime_error& error) {
            rejected_lora = std::string_view(error.what()).find("LoRA fusion on quantized MOSS weight") != std::string_view::npos;
        }
        if (!rejected_lora) return fail("convrot MOSS rejects LoRA fusion");
        MossModel staged_model(std::nullopt, "", opts, false);
        for (const auto& [name, tensor] : raw.tensors) {
            auto contig = mx::contiguous(tensor);
            mx::eval(contig);
            std::vector<int> shape(contig.shape().begin(), contig.shape().end());
            NativeTensorBytes bytes{};
            bytes.ndim = shape.size();
            bytes.shape = shape.empty() ? nullptr : shape.data();
            if (contig.dtype() == mx::float32) {
                bytes.dtype = NativeDType::f32;
                bytes.ptr = reinterpret_cast<const uint8_t*>(contig.data<float>());
                bytes.byte_len = contig.size() * sizeof(float);
            } else if (contig.dtype() == mx::bfloat16) {
                bytes.dtype = NativeDType::bf16;
                bytes.ptr = reinterpret_cast<const uint8_t*>(contig.data<mx::bfloat16_t>());
                bytes.byte_len = contig.size() * sizeof(mx::bfloat16_t);
            } else if (contig.dtype() == mx::float16) {
                bytes.dtype = NativeDType::f16;
                bytes.ptr = reinterpret_cast<const uint8_t*>(contig.data<mx::float16_t>());
                bytes.byte_len = contig.size() * sizeof(mx::float16_t);
            } else if (contig.dtype() == mx::int8) {
                bytes.dtype = NativeDType::i8;
                bytes.ptr = reinterpret_cast<const uint8_t*>(contig.data<int8_t>());
                bytes.byte_len = contig.size();
            } else if (contig.dtype() == mx::uint8) {
                bytes.dtype = NativeDType::u8;
                bytes.ptr = contig.data<uint8_t>();
                bytes.byte_len = contig.size();
            } else {
                std::fprintf(stderr, "FAIL convrot_staged: unexpected dtype for %s\n", name.c_str());
                return false;
            }
            staged_model.insert_pristine_tensor(name, bytes);
        }
        staged_model.finalize_dit_weights(false, false, false);
        if (direct_model.supports_bf16() || staged_model.supports_bf16()) {
            std::fprintf(stderr, "FAIL convrot_models: expected supports_bf16 == false\n");
            return false;
        }

        const auto enc_pos = mx::random::normal({11, text_in}, mx::float32, mx::random::key(8300));
        const auto enc_neg = mx::random::normal({11, text_in}, mx::float32, mx::random::key(8301));
        const auto noise = mx::random::normal({1, latent_ch, 8, 7}, mx::float32, mx::random::key(8302));
        mx::eval(enc_pos, enc_neg, noise);
        const std::vector<float> sigmas = {1.0f, 0.5f, 0.0f};

        auto run_one_step = [&](MossModel& m, bool ref_mode) {
            ScopedW8A8Ref guard(ref_mode);
            MossRun run(m, enc_pos, &enc_neg, noise, sigmas, 8, 7, 4.0f, -1, true,
                        false, false, 0, -1.0f, false, false, false, Sampler::euler);
            // Advance all blocks of step 0 (2 layers) and stop before VAE decode.
            const auto prog = run.advance(num_layers);
            if (prog.current_step != 1 || prog.done) {
                throw std::runtime_error("unexpected MossRun step progress");
            }
            Array lat = run.latent();
            mx::eval(lat);
            return lat;
        };

        const auto lat_direct_fast = run_one_step(direct_model, false);
        const auto lat_staged_fast = run_one_step(staged_model, false);
        const auto lat_direct_ref = run_one_step(direct_model, true);
        if (!assert_bitwise_equal("convrot_mossrun_direct_vs_ref", lat_direct_fast, lat_direct_ref)
            || !assert_bitwise_equal("convrot_mossrun_staged_vs_ref", lat_staged_fast, lat_direct_ref)) {
            return false;
        }

        // 4. Staged begin_exact_restore + restore_pristine_tensor + finish_exact_restore
        //    must re-populate validated_convrot_prefixes and keep 0-ULP parity.
        staged_model.begin_exact_restore();
        for (const auto& [name, tensor] : raw.tensors) {
            auto contig = mx::contiguous(tensor);
            mx::eval(contig);
            std::vector<int> shape(contig.shape().begin(), contig.shape().end());
            NativeTensorBytes bytes{};
            bytes.ndim = shape.size();
            bytes.shape = shape.empty() ? nullptr : shape.data();
            if (contig.dtype() == mx::float32) {
                bytes.dtype = NativeDType::f32;
                bytes.ptr = reinterpret_cast<const uint8_t*>(contig.data<float>());
                bytes.byte_len = contig.size() * sizeof(float);
            } else if (contig.dtype() == mx::bfloat16) {
                bytes.dtype = NativeDType::bf16;
                bytes.ptr = reinterpret_cast<const uint8_t*>(contig.data<mx::bfloat16_t>());
                bytes.byte_len = contig.size() * sizeof(mx::bfloat16_t);
            } else if (contig.dtype() == mx::float16) {
                bytes.dtype = NativeDType::f16;
                bytes.ptr = reinterpret_cast<const uint8_t*>(contig.data<mx::float16_t>());
                bytes.byte_len = contig.size() * sizeof(mx::float16_t);
            } else if (contig.dtype() == mx::int8) {
                bytes.dtype = NativeDType::i8;
                bytes.ptr = reinterpret_cast<const uint8_t*>(contig.data<int8_t>());
                bytes.byte_len = contig.size();
            } else {
                bytes.dtype = NativeDType::u8;
                bytes.ptr = contig.data<uint8_t>();
                bytes.byte_len = contig.size();
            }
            const bool is_block = name.rfind("layers.", 0) == 0 && name.find(".proj.") != std::string::npos;
            staged_model.restore_pristine_tensor(name, bytes, is_block);
        }
        staged_model.finish_exact_restore();
        const auto& restored_w = staged_model.dit_weights();
        if (restored_w.validated_convrot_prefixes.size() != 15) {
            std::fprintf(stderr, "FAIL convrot_exact_restore_cache: expected 15 prepared prefixes, got %zu\n",
                         restored_w.validated_convrot_prefixes.size());
            return false;
        }
        for (const auto& [prefix, cached_id] : restored_w.validated_convrot_prefixes) {
            const auto actual_id = restored_w.get(prefix + ".comfy_quant").id();
            if (cached_id != actual_id) {
                std::fprintf(stderr,
                             "FAIL convrot_exact_restore_cache_id: prefix %s cached id %llu != actual %llu\n",
                             prefix.c_str(),
                             static_cast<unsigned long long>(cached_id),
                             static_cast<unsigned long long>(actual_id));
                return false;
            }
        }
        const auto lat_restored_fast = run_one_step(staged_model, false);
        if (!assert_bitwise_equal("convrot_mossrun_exact_restore_vs_ref", lat_restored_fast, lat_direct_ref)) {
            return false;
        }
    }

    // 5. Real BF16 conditioning + BF16 boundary layers + non-64/128 N (latent_ch=100)
    //    + T>=32 text_projection (T=37) must keep FP32 trunk/output and 0-ULP parity.
    {
        constexpr int odd_latent_ch = 100;
        Weights raw_bf16 = make_synthetic_convrot_dit_weights(
            num_layers, hidden, head_dim, ffn, text_in, odd_latent_ch, mx::bfloat16);
        DenoiseOptions opts_fp16_req = opts;
        opts_fp16_req.fp16_proj = true;
        MossModel bf16_cond_model(clone_weights(raw_bf16), std::nullopt, "", opts_fp16_req, false, false);
        if (bf16_cond_model.supports_bf16() || bf16_cond_model.options().fp16_proj) {
            std::fprintf(stderr, "FAIL convrot_bf16_cond: expected supports_bf16=false and fp16_proj=false\n");
            return false;
        }

        const auto enc_pos = mx::astype(
            mx::random::normal({37, text_in}, mx::float32, mx::random::key(8400)), mx::bfloat16);
        const auto enc_neg = mx::astype(
            mx::random::normal({37, text_in}, mx::float32, mx::random::key(8401)), mx::bfloat16);
        const auto latent = mx::random::normal({1, 5, 5, odd_latent_ch}, mx::float32, mx::random::key(8402));
        mx::eval(enc_pos, enc_neg, latent);

        Array out_fast(0.0f);
        {
            ScopedW8A8Ref guard(false);
            Denoiser d(bf16_cond_model.dit_weights(), enc_pos, 5, 5, bf16_cond_model.options());
            out_fast = d.forward(latent, 0.6f, -1, nullptr, ProjectionMode::fp32, {});
            mx::eval(out_fast);
        }
        Array out_ref(0.0f);
        {
            ScopedW8A8Ref guard(true);
            Denoiser d(bf16_cond_model.dit_weights(), enc_pos, 5, 5, bf16_cond_model.options());
            out_ref = d.forward(latent, 0.6f, -1, nullptr, ProjectionMode::fp32, {});
            mx::eval(out_ref);
        }
        if (out_fast.dtype() != mx::float32 || out_ref.dtype() != mx::float32) {
            std::fprintf(stderr, "FAIL convrot_bf16_cond: expected FP32 output trunk\n");
            return false;
        }
        if (!assert_bitwise_equal("convrot_bf16_cond_t37_n100", out_fast, out_ref)) {
            return false;
        }

        const auto noise = mx::random::normal({1, odd_latent_ch, 5, 5}, mx::float32, mx::random::key(8403));
        mx::eval(noise);
        const std::vector<float> sigmas = {1.0f, 0.5f, 0.0f};
        auto run_bf16_cond_step = [&](bool ref_mode) {
            ScopedW8A8Ref guard(ref_mode);
            MossRun run(bf16_cond_model, enc_pos, &enc_neg, noise, sigmas, 5, 5, 4.0f, -1, true,
                        false, false, 0, -1.0f, false, false, false, Sampler::euler);
            const auto prog = run.advance(num_layers);
            if (prog.current_step != 1 || prog.done) {
                throw std::runtime_error("unexpected BF16-cond MossRun step progress");
            }
            Array lat = run.latent();
            mx::eval(lat);
            return lat;
        };
        const auto lat_fast = run_bf16_cond_step(false);
        const auto lat_ref = run_bf16_cond_step(true);
        if (lat_fast.dtype() != mx::float32) {
            std::fprintf(stderr, "FAIL convrot_bf16_cond_mossrun: expected FP32 latent\n");
            return false;
        }
        if (!assert_bitwise_equal("convrot_bf16_cond_mossrun_vs_ref", lat_fast, lat_ref)) {
            return false;
        }
    }

    // 6. Non-metadata uint8 weight tensor must fail closed.
    {
        Weights bad_w = clone_weights(raw);
        auto bad_u8 = mx::zeros({16, 16}, mx::uint8);
        mx::eval(bad_u8);
        bad_w.tensors.emplace("layers.0.proj.bad_packed.weight", std::move(bad_u8));
        bool rejected = false;
        try {
            MossModel m(std::move(bad_w), std::nullopt, "", opts, false, false);
            (void)m;
        } catch (const std::exception&) {
            rejected = true;
        }
        if (!rejected) {
            std::fprintf(stderr, "FAIL convrot_reject_u8: expected non-metadata uint8 rejection\n");
            return false;
        }
        std::printf("convrot_reject_non_metadata_u8: rejected as expected\n");
    }

    // 7. Dense BF16 precast_f32 staged exact restore must not re-run BF16-only
    //    materialization inside finish_exact_restore, must keep FP32 blocks, and
    //    must match a fresh precast_f32 model at 0-ULP.
    {
        Weights dense_bf16;
        uint64_t seed = 9000;
        auto add_t = [&](const std::string& name, const mx::Shape& shape, float scale, mx::Dtype dt) {
            ++seed;
            auto arr = mx::astype(mx::random::normal(shape, mx::float32, mx::random::key(seed)) * scale, dt);
            mx::eval(arr);
            dense_bf16.tensors.emplace(name, std::move(arr));
        };
        for (int l = 0; l < num_layers; ++l) {
            const auto p = "layers." + std::to_string(l);
            add_t(p + ".proj.qkv.weight", {3 * hidden, hidden}, 0.04f, mx::bfloat16);
            add_t(p + ".proj.o.weight", {hidden, hidden}, 0.04f, mx::bfloat16);
            add_t(p + ".proj.ffn_up_gate.weight", {2 * ffn, hidden}, 0.04f, mx::bfloat16);
            add_t(p + ".proj.ffn_down.weight", {hidden, ffn}, 0.04f, mx::bfloat16);
            add_t(p + ".norm1.weight", {hidden}, 1.0f, mx::bfloat16);
            add_t(p + ".norm2.weight", {hidden}, 1.0f, mx::bfloat16);
            add_t(p + ".q_norm.weight", {head_dim}, 1.0f, mx::bfloat16);
            add_t(p + ".k_norm.weight", {head_dim}, 1.0f, mx::bfloat16);
        }
        add_t("text_embedder.proj.weight", {hidden, text_in}, 0.04f, mx::bfloat16);
        add_t("text_embedder.proj.bias", {hidden}, 0.01f, mx::bfloat16);
        add_t("time_embedding.0.weight", {hidden, 256}, 0.03f, mx::bfloat16);
        add_t("time_embedding.0.bias", {hidden}, 0.01f, mx::bfloat16);
        add_t("time_embedding.2.weight", {hidden, hidden}, 0.03f, mx::bfloat16);
        add_t("time_embedding.2.bias", {hidden}, 0.01f, mx::bfloat16);
        add_t("shared_block_modulation.weight", {6 * hidden, hidden}, 0.02f, mx::bfloat16);
        add_t("shared_block_modulation.bias", {6 * hidden}, 0.01f, mx::bfloat16);
        add_t("video_embedder.weight", {hidden, latent_ch}, 0.03f, mx::bfloat16);
        add_t("video_embedder.bias", {hidden}, 0.01f, mx::bfloat16);
        add_t("video_head_modulation.weight", {2 * hidden, hidden}, 0.02f, mx::bfloat16);
        add_t("video_head_modulation.bias", {2 * hidden}, 0.01f, mx::bfloat16);
        add_t("final_norm_video.weight", {hidden}, 1.0f, mx::bfloat16);
        add_t("final_linear_video.weight", {latent_ch, hidden}, 0.04f, mx::bfloat16);

        DenoiseOptions opts_precast = opts;
        opts_precast.bf16_fused = false;
        MossModel fresh_precast(clone_weights(dense_bf16), std::nullopt, "", opts_precast, true, true);
        MossModel restored_precast(clone_weights(dense_bf16), std::nullopt, "", opts_precast, true, true);

        restored_precast.begin_exact_restore();
        for (const auto& [name, tensor] : dense_bf16.tensors) {
            auto contig = mx::contiguous(tensor);
            mx::eval(contig);
            std::vector<int> shape(contig.shape().begin(), contig.shape().end());
            NativeTensorBytes bytes{};
            bytes.ndim = shape.size();
            bytes.shape = shape.empty() ? nullptr : shape.data();
            bytes.dtype = NativeDType::bf16;
            bytes.ptr = reinterpret_cast<const uint8_t*>(contig.data<mx::bfloat16_t>());
            bytes.byte_len = contig.size() * sizeof(mx::bfloat16_t);
            const bool is_block = name.rfind("layers.", 0) == 0 && name.find(".proj.") != std::string::npos;
            restored_precast.restore_pristine_tensor(name, bytes, is_block);
        }
        restored_precast.finish_exact_restore();
        if (restored_precast.dit_weights().get("layers.0.proj.qkv.weight").dtype() != mx::float32) {
            std::fprintf(stderr, "FAIL bf16_precast_staged_exact_restore: expected FP32 block weight\n");
            return false;
        }

        const auto enc_pos = mx::astype(
            mx::random::normal({11, text_in}, mx::float32, mx::random::key(9100)), mx::bfloat16);
        const auto enc_neg = mx::astype(
            mx::random::normal({11, text_in}, mx::float32, mx::random::key(9101)), mx::bfloat16);
        const auto noise = mx::random::normal({1, latent_ch, 5, 5}, mx::float32, mx::random::key(9102));
        mx::eval(enc_pos, enc_neg, noise);
        const std::vector<float> sigmas = {1.0f, 0.5f, 0.0f};

        auto run_precast_step = [&](MossModel& m) {
            MossRun run(m, enc_pos, &enc_neg, noise, sigmas, 5, 5, 4.0f, -1, true,
                        false, false, 0, -1.0f, false, false, false, Sampler::euler);
            const auto prog = run.advance(num_layers);
            if (prog.current_step != 1 || prog.done) {
                throw std::runtime_error("unexpected precast MossRun step progress");
            }
            Array lat = run.latent();
            mx::eval(lat);
            return lat;
        };
        const auto lat_fresh = run_precast_step(fresh_precast);
        const auto lat_restored = run_precast_step(restored_precast);
        if (!assert_bitwise_equal("bf16_precast_staged_exact_restore", lat_restored, lat_fresh)) {
            return false;
        }
    }

    return true;
}

bool test_fused_situ_and_qk_rope_vec4_guards() {
    // Part 1: dit_situ fused vec4 0-ULP + env + lazy transpose + CPU guards.
    {
        constexpr int stock_ffn = 8192;
        DitConfig cfg{};
        cfg.ffn = stock_ffn;
        DenoiseOptions opts{};
        opts.compiled_situ = true;

        const Array edges = situ_edge_input(stock_ffn);
        const Array odd_bf16 = mx::astype(
            mx::random::normal({7, 2 * stock_ffn}, mx::float32, mx::random::key(6101)), mx::bfloat16);
        const Array odd_fp32 = mx::random::normal({7, 2 * stock_ffn}, mx::float32, mx::random::key(6102));
        const Array base_t = mx::astype(
            mx::random::normal({2 * stock_ffn, 7}, mx::float32, mx::random::key(6103)), mx::bfloat16);
        mx::eval(edges, odd_bf16, odd_fp32, base_t);
        mx::synchronize();

        {
            ScopedEnv en("VESPERFORGE_MOSS_FUSED_SITU", "1");
            for (const auto& [label, in] : {std::pair{"situ_vec4_edges", edges},
                                            std::pair{"situ_vec4_odd_bf16", odd_bf16},
                                            std::pair{"situ_vec4_odd_fp32", odd_fp32}}) {
                const uint64_t h0 = moss_dit_situ_vec4_dispatch_count();
                const Array got = dit_situ(in, cfg, opts, nullptr);
                if (moss_dit_situ_vec4_dispatch_count() != h0 + 1u) {
                    std::fprintf(stderr, "FAIL %s: expected +1 hit\n", label);
                    return false;
                }
                if (got.inputs().size() != 2 || got.primitive().stream().device != mx::Device::gpu
                    || got.inputs()[0].size() < 8 || got.inputs()[1].size() < 8) {
                    return fail("SiTU device input slots");
                }
                if (!assert_bitwise_equal(label, got, packed_situ_reference(in, stock_ffn))) {
                    return false;
                }
            }
            const Array lazy_t = mx::transpose(base_t, {1, 0});
            if (lazy_t.status() != Array::unscheduled) {
                std::fprintf(stderr, "FAIL situ_vec4_lazy_t: expected unscheduled\n");
                return false;
            }
            const uint64_t h_neg = moss_dit_situ_vec4_dispatch_count();
            const Array got_t = dit_situ(lazy_t, cfg, opts, nullptr);
            if (moss_dit_situ_vec4_dispatch_count() != h_neg) {
                std::fprintf(stderr, "FAIL situ_vec4_lazy_t: expected 0 hits\n");
                return false;
            }
            if (!assert_bitwise_equal("situ_vec4_lazy_t", got_t,
                                      packed_situ_reference(mx::contiguous(mx::transpose(base_t, {1, 0})), stock_ffn))) {
                return false;
            }
        }
        {
            ScopedEnv dis("VESPERFORGE_MOSS_FUSED_SITU", "0");
            const uint64_t h0 = moss_dit_situ_vec4_dispatch_count();
            const Array got = dit_situ(odd_bf16, cfg, opts, nullptr);
            if (moss_dit_situ_vec4_dispatch_count() != h0) {
                std::fprintf(stderr, "FAIL situ_vec4_env0: expected 0 hits\n");
                return false;
            }
            if (!assert_bitwise_equal("situ_vec4_env0", got, packed_situ_reference(odd_bf16, stock_ffn))) {
                return false;
            }
        }
        {
            ScopedEnv en("VESPERFORGE_MOSS_FUSED_SITU", "1");
            ScopedDevice cpu(mx::Device::cpu);
            const uint64_t h0 = moss_dit_situ_vec4_dispatch_count();
            const Array got_cpu = dit_situ(odd_bf16, cfg, opts, nullptr);
            const Array ref_cpu = packed_situ_reference(odd_bf16, stock_ffn);
            if (moss_dit_situ_vec4_dispatch_count() != h0) {
                std::fprintf(stderr, "FAIL situ_vec4_cpu: expected 0 hits\n");
                return false;
            }
            if (!assert_bitwise_equal("situ_vec4_cpu", got_cpu, ref_cpu)) {
                return false;
            }
        }
    }

    // Part 2: qk_norm_rope_d128_vec4 0-ULP + env + lazy transpose + CPU guards.
    {
        constexpr int N = 7, H = 8, D = 128, half = 64;
        DitConfig cfg{};
        cfg.heads = H;
        cfg.head_dim = D;
        cfg.hidden = H * D;

        std::vector<float> qkv_host(static_cast<size_t>(N * 3 * cfg.hidden));
        for (size_t i = 0; i < qkv_host.size(); ++i) {
            qkv_host[i] = static_cast<float>(static_cast<int>(i % 29) - 14) * 0.2f;
        }
        qkv_host[0] = -0.0f;
        qkv_host[1] = std::numeric_limits<float>::quiet_NaN();
        qkv_host[static_cast<size_t>(cfg.hidden)] = -0.0f;
        std::vector<float> w_host(D);
        for (int i = 0; i < D; ++i) w_host[static_cast<size_t>(i)] = 0.8f + 0.005f * static_cast<float>(i);

        const Array qkv = mx::astype(Array(qkv_host.data(), {N, 3 * cfg.hidden}, mx::float32), mx::bfloat16);
        const Array qkv_base_t = mx::astype(
            mx::random::normal({3 * cfg.hidden, N}, mx::float32, mx::random::key(6201)), mx::bfloat16);
        const Array qw = mx::astype(Array(w_host.data(), {D}, mx::float32), mx::bfloat16);
        const Array kw = mx::astype(Array(w_host.data(), {D}, mx::float32), mx::bfloat16);
        const Array theta = mx::random::normal({N, 1, half}, mx::float32, mx::random::key(6202));
        const Array cos_v = mx::cos(theta);
        const Array sin_v = mx::sin(theta);
        mx::eval(qkv, qkv_base_t, qw, kw, cos_v, sin_v);
        mx::synchronize();

        auto stock_qk = [&](const Array& in_qkv, bool round_norm) -> std::pair<Array, Array> {
            const auto q_in = mx::reshape(mx::slice(in_qkv, {0, 0}, {N, cfg.hidden}), {N, H, D});
            const auto k_in = mx::reshape(mx::slice(in_qkv, {0, cfg.hidden}, {N, 2 * cfg.hidden}), {N, H, D});
            auto run_one = [&](const Array& x, const Array& w) {
                const auto normed = round_norm
                    ? mx::fast::rms_norm(x, w, 1e-6f)
                    : mx::fast::rms_norm(mx::astype(x, mx::float32), mx::astype(w, mx::float32), 1e-6f);
                const auto re = mx::astype(mx::slice(normed, {0, 0, 0}, {N, H, half}), mx::float32);
                const auto im = mx::astype(mx::slice(normed, {0, 0, half}, {N, H, D}), mx::float32);
                return mx::astype(mx::concatenate({re * cos_v - im * sin_v, im * cos_v + re * sin_v}, -1), in_qkv.dtype());
            };
            return {run_one(q_in, qw), run_one(k_in, kw)};
        };

        for (bool round_norm : {true, false}) {
            ScopedEnv en("VESPERFORGE_MOSS_FUSED_QK_ROPE_VEC4", "1");
            const uint64_t h0 = moss_qk_norm_rope_vec4_dispatch_count();
            auto [qg, kg] = qk_norm_rope_fused(qkv, qw, kw, cos_v, sin_v, cfg, {}, round_norm);
            if (moss_qk_norm_rope_vec4_dispatch_count() != h0 + 1u) {
                std::fprintf(stderr, "FAIL qk_rope_vec4: expected +1 hit\n");
                return false;
            }
            auto [qr, kr] = stock_qk(qkv, round_norm);
            if (!assert_bitwise_equal(round_norm ? "qk_rope_vec4_round_q" : "qk_rope_vec4_f32_q", qg, qr)
                || !assert_bitwise_equal(round_norm ? "qk_rope_vec4_round_k" : "qk_rope_vec4_f32_k", kg, kr)) {
                return false;
            }
        }
        // Paired CFG axis-0 slice positive (both unscheduled lazy slice and second half).
        {
            ScopedEnv en("VESPERFORGE_MOSS_FUSED_QK_ROPE_VEC4", "1");
            const Array qkv_paired = mx::astype(
                mx::random::normal({2 * N, 3 * cfg.hidden}, mx::float32, mx::random::key(6203)), mx::bfloat16);
            mx::eval(qkv_paired);
            const Array lazy_s0 = mx::slice(qkv_paired, {0, 0}, {N, 3 * cfg.hidden});
            const Array lazy_s1 = mx::slice(qkv_paired, {N, 0}, {2 * N, 3 * cfg.hidden});
            if (lazy_s0.status() != Array::unscheduled || lazy_s1.status() != Array::unscheduled) {
                std::fprintf(stderr, "FAIL qk_rope_vec4_axis0_slice: expected unscheduled slices\n");
                return false;
            }
            for (const auto& [lbl, sl] : {std::pair{"qk_rope_vec4_slice0", lazy_s0},
                                          std::pair{"qk_rope_vec4_slice1", lazy_s1}}) {
                const uint64_t hs = moss_qk_norm_rope_vec4_dispatch_count();
                auto [qg, kg] = qk_norm_rope_fused(sl, qw, kw, cos_v, sin_v, cfg, {}, true);
                if (moss_qk_norm_rope_vec4_dispatch_count() != hs + 1u) {
                    std::fprintf(stderr, "FAIL %s: expected +1 hit\n", lbl);
                    return false;
                }
                auto [qr, kr] = stock_qk(sl, true);
                if (!assert_bitwise_equal(lbl, qg, qr) || !assert_bitwise_equal(lbl, kg, kr)) {
                    return false;
                }
            }
        }
        // Contiguous all-FP32 inputs (qkv, q_w, k_w all FP32) positive.
        {
            ScopedEnv en("VESPERFORGE_MOSS_FUSED_QK_ROPE_VEC4", "1");
            const Array qkv_f32 = Array(qkv_host.data(), {N, 3 * cfg.hidden}, mx::float32);
            const Array qw_f32 = Array(w_host.data(), {D}, mx::float32);
            const Array kw_f32 = Array(w_host.data(), {D}, mx::float32);
            mx::eval(qkv_f32, qw_f32, kw_f32);
            const uint64_t hf = moss_qk_norm_rope_vec4_dispatch_count();
            auto [qg, kg] = qk_norm_rope_fused(qkv_f32, qw_f32, kw_f32, cos_v, sin_v, cfg, {}, true);
            if (moss_qk_norm_rope_vec4_dispatch_count() != hf + 1u) {
                std::fprintf(stderr, "FAIL qk_rope_vec4_all_fp32: expected +1 hit\n");
                return false;
            }
            auto stock_qk_f32 = [&](const Array& in_qkv) -> std::pair<Array, Array> {
                const auto q_in = mx::reshape(mx::slice(in_qkv, {0, 0}, {N, cfg.hidden}), {N, H, D});
                const auto k_in = mx::reshape(mx::slice(in_qkv, {0, cfg.hidden}, {N, 2 * cfg.hidden}), {N, H, D});
                auto run_one = [&](const Array& x, const Array& w) {
                    const auto normed = mx::fast::rms_norm(x, w, 1e-6f);
                    const auto re = mx::slice(normed, {0, 0, 0}, {N, H, half});
                    const auto im = mx::slice(normed, {0, 0, half}, {N, H, D});
                    return mx::concatenate({re * cos_v - im * sin_v, im * cos_v + re * sin_v}, -1);
                };
                return {run_one(q_in, qw_f32), run_one(k_in, kw_f32)};
            };
            auto [qr, kr] = stock_qk_f32(qkv_f32);
            if (!assert_bitwise_equal("qk_rope_vec4_all_fp32_q", qg, qr)
                || !assert_bitwise_equal("qk_rope_vec4_all_fp32_k", kg, kr)) {
                return false;
            }
        }
        {
            ScopedEnv dis("VESPERFORGE_MOSS_FUSED_QK_ROPE_VEC4", "0");
            const uint64_t h0 = moss_qk_norm_rope_vec4_dispatch_count();
            auto [qg, kg] = qk_norm_rope_fused(qkv, qw, kw, cos_v, sin_v, cfg, {}, true);
            if (moss_qk_norm_rope_vec4_dispatch_count() != h0) {
                std::fprintf(stderr, "FAIL qk_rope_vec4_env0: expected 0 hits\n");
                return false;
            }
            auto [qr, kr] = stock_qk(qkv, true);
            if (!assert_bitwise_equal("qk_rope_vec4_env0_q", qg, qr)
                || !assert_bitwise_equal("qk_rope_vec4_env0_k", kg, kr)) {
                return false;
            }
        }
        {
            ScopedEnv en("VESPERFORGE_MOSS_FUSED_QK_ROPE_VEC4", "1");
            const Array qkv_lazy_t = mx::transpose(qkv_base_t, {1, 0});
            if (qkv_lazy_t.status() != Array::unscheduled) {
                std::fprintf(stderr, "FAIL qk_rope_vec4_lazy_t: expected unscheduled\n");
                return false;
            }
            const uint64_t h_neg = moss_qk_norm_rope_vec4_dispatch_count();
            auto [qg, kg] = qk_norm_rope_fused(qkv_lazy_t, qw, kw, cos_v, sin_v, cfg, {}, true);
            if (moss_qk_norm_rope_vec4_dispatch_count() != h_neg) {
                std::fprintf(stderr, "FAIL qk_rope_vec4_lazy_t: expected 0 hits\n");
                return false;
            }
            auto [qr, kr] = stock_qk(mx::contiguous(mx::transpose(qkv_base_t, {1, 0})), true);
            if (!assert_bitwise_equal("qk_rope_vec4_lazy_t_q", qg, qr)
                || !assert_bitwise_equal("qk_rope_vec4_lazy_t_k", kg, kr)) {
                return false;
            }
        }
        {
            ScopedEnv en("VESPERFORGE_MOSS_FUSED_QK_ROPE_VEC4", "1");
            ScopedDevice cpu(mx::Device::cpu);
            const uint64_t h0 = moss_qk_norm_rope_vec4_dispatch_count();
            auto [qg, kg] = qk_norm_rope_fused(qkv, qw, kw, cos_v, sin_v, cfg, {}, true);
            auto [qr, kr] = stock_qk(qkv, true);
            if (moss_qk_norm_rope_vec4_dispatch_count() != h0) {
                std::fprintf(stderr, "FAIL qk_rope_vec4_cpu: expected 0 hits\n");
                return false;
            }
            if (!assert_bitwise_equal("qk_rope_vec4_cpu_q", qg, qr)
                || !assert_bitwise_equal("qk_rope_vec4_cpu_k", kg, kr)) {
                return false;
            }
        }
    }
    return true;
}

bool test_text_situ() {
    constexpr const char* kEnv = "VESPERFORGE_MOSS_TEXT_FUSED_SITU";
    struct ScopedDev {
        mx::Device prev;
        explicit ScopedDev(mx::Device d) : prev(mx::default_device()) { mx::set_default_device(d); }
        ~ScopedDev() { mx::set_default_device(prev); }
    };
    const auto fail = [](const std::string& what) {
        std::fprintf(stderr, "FAIL text_situ: %s\n", what.c_str());
        return false;
    };
    const auto is_compiled = [](const Array& a) {
        return a.has_primitive() && dynamic_cast<const mx::Compiled*>(&a.primitive()) != nullptr;
    };
    const auto stock = [](const Array& x, const Array& gate) {
        return (4.0f * mx::tanh(gate / 4.0f) * mx::sigmoid(gate)) * (25.0f * mx::tanh(x / 25.0f));
    };
    ScopedEnv default_env(kEnv, nullptr);

    struct Case {
        const char* name;
        mx::Device device;
        const char* env;
        uint64_t hits;
    };
    const std::array cases{
        Case{"gpu", mx::Device::gpu, nullptr, 1},
        Case{"gpu_env0", mx::Device::gpu, "0", 0},
        Case{"cpu", mx::Device::cpu, nullptr, 0},
    };

    // Lazy projections feed the activation, as in a text projection block.
    for (const auto dtype : {mx::bfloat16, mx::float32}) {
        const auto normal = [&](const mx::Shape& shape, uint64_t key) {
            auto a = mx::astype(mx::random::normal(shape, mx::float32, mx::random::key(key)), dtype);
            mx::eval(a);
            return a;
        };
        const auto y = normal({37, 64}, 9701);
        const auto up_w = normal({64, 512}, 9702);
        const auto gate_w = normal({64, 512}, 9703);
        for (const auto& c : cases) {
            ScopedDev device(c.device);
            ScopedEnv env(kEnv, c.env);
            const auto up = mx::matmul(y, up_w);
            const auto gate = mx::matmul(y, gate_w);
            const uint64_t before = moss_text_situ_count();
            const auto got = text_situ(up, gate);
            const std::string label = std::string("text_situ_") + c.name + (dtype == mx::float32 ? "_f32" : "_bf16");
            if (moss_text_situ_count() != before + c.hits || is_compiled(got) != (c.hits != 0)) {
                return fail(label + " took the wrong route");
            }
            if (!assert_bitwise_equal(label.c_str(), got, stock(up, gate))) {
                return false;
            }
        }
    }

    // Every BF16 bit pattern passes through each operand, plus signed zero, subnormal, infinity and qNaN pairs.
    {
        constexpr int ffn = 512;
        const auto edges = situ_edge_input(ffn);
        const auto edge_up = mx::slice(edges, {0, 0}, {2, ffn});
        const auto edge_gate = mx::slice(edges, {0, ffn}, {2, 2 * ffn});
        constexpr std::array<uint16_t, 8> finite{0x0000, 0x8000, 0x0001, 0x807f, 0x3f80, 0xc080, 0x42b0, 0xff7f};
        std::vector<uint16_t> all(65536);
        std::vector<uint16_t> other(65536);
        for (size_t i = 0; i < all.size(); ++i) {
            all[i] = static_cast<uint16_t>(i);
            other[i] = finite[(i / finite.size() + i) % finite.size()];
        }
        const auto patterns = mx::view(Array(all.data(), {128, ffn}, mx::uint16), mx::bfloat16);
        const auto values = mx::view(Array(other.data(), {128, ffn}, mx::uint16), mx::bfloat16);
        mx::eval(edge_up, edge_gate, patterns, values);
        const auto edge_up32 = mx::astype(edge_up, mx::float32);
        const auto edge_gate32 = mx::astype(edge_gate, mx::float32);
        for (const auto& [label, up, gate] : {
                 std::tuple{"text_situ_edges_bf16", edge_up, edge_gate},
                 std::tuple{"text_situ_edges_f32", edge_up32, edge_gate32},
                 std::tuple{"text_situ_all_bf16_up_patterns", patterns, values},
                 std::tuple{"text_situ_all_bf16_gate_patterns", values, patterns},
             }) {
            const auto got = text_situ(up, gate);
            if (!is_compiled(got)) {
                return fail(std::string(label) + " did not emit a Compiled primitive");
            }
            if (!assert_bitwise_equal(label, got, stock(up, gate))) {
                return false;
            }
        }
    }

    // The production text projection fuses both blocks, matches stock and does not raise peak memory.
    DitConfig cfg{};
    cfg.hidden = 256;
    cfg.heads = 2;
    cfg.head_dim = 128;
    cfg.ffn = 4096;
    Weights w;
    uint64_t seed = 9800;
    const auto add = [&](const std::string& name, const mx::Shape& shape, float scale) {
        auto a = mx::astype(mx::random::normal(shape, mx::float32, mx::random::key(++seed)) * scale, mx::bfloat16);
        mx::eval(a);
        w.tensors.emplace(name, std::move(a));
    };
    add("text_embedder.proj.weight", {cfg.hidden, 64}, 0.1f);
    add("text_embedder.proj.bias", {cfg.hidden}, 0.01f);
    for (int b = 0; b < 2; ++b) {
        const auto p = "text_embedder.blocks." + std::to_string(b);
        add(p + ".qkv.weight", {3 * cfg.hidden, cfg.hidden}, 0.05f);
        add(p + ".proj.weight", {cfg.hidden, cfg.hidden}, 0.05f);
        add(p + ".ffn_up.weight", {cfg.ffn, cfg.hidden}, 0.05f);
        add(p + ".ffn_gate.weight", {cfg.ffn, cfg.hidden}, 0.05f);
        add(p + ".ffn_down.weight", {cfg.hidden, cfg.ffn}, 0.05f);
        add(p + ".norm1.weight", {cfg.hidden}, 1.0f);
        add(p + ".norm2.weight", {cfg.hidden}, 1.0f);
        add(p + ".q_norm.weight", {cfg.head_dim}, 1.0f);
        add(p + ".k_norm.weight", {cfg.head_dim}, 1.0f);
    }
    const auto encoded = mx::astype(
        mx::random::normal({256, 64}, mx::float32, mx::random::key(9900)), mx::bfloat16);
    mx::eval(encoded);
    for (const auto& c : cases) {
        ScopedDev device(c.device);
        const auto project = [&] { return build_denoiser_context(w, cfg, encoded, 4, 4).text; };
        const auto reference = [&] {
            ScopedEnv off(kEnv, "0");
            return project();
        }();
        ScopedEnv env(kEnv, c.env);
        const uint64_t before = moss_text_situ_count();
        const auto got = project();
        if (moss_text_situ_count() != before + 2 * c.hits) {
            return fail(std::string("text projection hit count on ") + c.name);
        }
        if (!assert_bitwise_equal((std::string("text_projection_") + c.name).c_str(), got, reference)) {
            return false;
        }
    }
    const auto peak = [&](const char* env_value) {
        ScopedEnv env(kEnv, env_value);
        (void)build_denoiser_context(w, cfg, encoded, 4, 4);
        mx::synchronize();
        mx::clear_cache();
        const size_t active = mx::get_active_memory();
        mx::reset_peak_memory();
        (void)build_denoiser_context(w, cfg, encoded, 4, 4);
        mx::synchronize();
        return mx::get_peak_memory() - active;
    };
    const size_t stock_peak = peak("0");
    const size_t fused_peak = peak(nullptr);
    std::printf("text_projection MLX peak: %zu -> %zu bytes\n", stock_peak, fused_peak);
    return fused_peak <= stock_peak || fail("fused text projection raised peak memory");
}

bool test_packed_situ_w8a8() {
    ScopedEnv fused("VESPERFORGE_MOSS_FUSED_W8A8", "1");
    ScopedEnv situ("VESPERFORGE_MOSS_FUSED_SITU", "1");
    const DitConfig cfg{};
    DenoiseOptions options{};
    options.compiled_situ = true;
    constexpr auto mode = ProjectionMode::fp32;
    const int cols = cfg.ffn * 2;
    const auto check = [&](const Array& packed) {
        const auto got = dit_situ_w8a8(packed, cfg, options, mode);
        if (!got || got->x_q.inputs().size() != 2 || got->x_q.inputs()[1].size() < 8 ||
            got->x_q.primitive().stream().device != mx::Device::gpu) {
            return fail("packed SiTU W8A8 dispatch or parameter buffer");
        }
        const auto ref = image_proj::rotate_quantize_h256(dit_situ(packed, cfg, options, nullptr));
        return assert_bitwise_equal("packed_situ_w8a8_q", got->x_q, ref.x_q)
            && assert_bitwise_equal("packed_situ_w8a8_scale", got->x_scale, ref.x_scale);
    };
    std::vector<uint16_t> data(size_t(8 * cols + 2), 0x3f80);
    for (size_t i = 0; i < 65536; ++i) {
        const size_t row = i / cfg.ffn;
        const size_t col = i % cfg.ffn;
        data[2 + row * cols + col] = uint16_t(i);
        data[2 + row * cols + cfg.ffn + col] = uint16_t(65535 - i);
    }
    const auto backing = Array(data.data(), {int(data.size())}, mx::uint16);
    const auto slice = mx::slice(backing, {2}, {int(data.size())});
    const auto packed = mx::view(mx::reshape(slice, {8, cols}), mx::bfloat16);
    mx::eval(packed);
    if (packed.offset() != 4u || packed.offset() % 16 != 4 || !check(packed)) {
        return fail("packed SiTU W8A8 BF16 patterns or 4-byte slice");
    }
    {
        ScopedEnv disabled("VESPERFORGE_MOSS_FUSED_W8A8", "0");
        if (dit_situ_w8a8(packed, cfg, options, mode)) return fail("W8A8 disable switch");
    }
    if (dit_situ_w8a8(packed, cfg, options, ProjectionMode::fp16_nax)) {
        return fail("W8A8 excludes FP16 NAX");
    }
    options.bf16_trunk = true;
    if (dit_situ_w8a8(packed, cfg, options, mode)) return fail("W8A8 excludes BF16 trunk");
    options.bf16_trunk = false;
    mx::set_default_device(mx::Device::cpu);
    const bool fell_back = !dit_situ_w8a8(packed, cfg, options, mode);
    mx::set_default_device(mx::Device::gpu);
    return fell_back || fail("W8A8 excludes CPU");
}

bool test_rotate_quantize_h256_pair() {
    constexpr int width = norm_residual::hidden;
    // Slice a flat allocation before reshaping so the binding starts four bytes into it.
    const auto source = mx::random::normal({2 * width + 1}, mx::float32, mx::random::key(847));
    const auto pos = mx::reshape(mx::slice(source, {1}, {2 * width + 1}), {2, width});
    mx::eval(pos);
    if (pos.offset() != 4u) return fail("paired H256 expected a 4-byte slice");

    const auto neg = Array({std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::infinity(),
                            -std::numeric_limits<float>::infinity()}, mx::float32);
    const auto special = mx::concatenate(
        {mx::reshape(neg, {3, 1}), mx::ones({3, width - 1}, mx::float32)}, 1);
    for (const auto dtype : {mx::float32, mx::bfloat16}) {
        const auto p = mx::astype(pos, dtype);
        const auto n = mx::astype(special, dtype);
        const auto got = norm_residual::rotate_quantize_h256_pair(p, n);
        if (!got) return fail("paired H256 supported input");
        const auto ref = image_proj::rotate_quantize_h256(mx::concatenate({p, n}, 0));
        const auto pos_only = image_proj::rotate_quantize_h256(p);
        if (!assert_bitwise_equal("paired H256 q", got->x_q, ref.x_q) ||
            !assert_bitwise_equal("paired H256 scales", got->x_scale, ref.x_scale) ||
            !assert_bitwise_equal("paired H256 special value isolation q",
                mx::slice(got->x_q, {0, 0}, {2, width}), pos_only.x_q) ||
            !assert_bitwise_equal("paired H256 special value isolation scale",
                mx::slice(got->x_scale, {0, 0}, {2, 1}), pos_only.x_scale)) {
            return false;
        }
    }
    const auto noncontiguous = mx::transpose(mx::random::normal({width, 2}, mx::float32, mx::random::key(848)));
    mx::eval(noncontiguous);
    if (norm_residual::rotate_quantize_h256_pair(pos, noncontiguous)) {
        return fail("paired H256 rejects noncontiguous rows");
    }
    {
        ScopedDevice cpu(mx::Device::cpu);
        if (norm_residual::rotate_quantize_h256_pair(pos, pos)) return fail("paired H256 excludes CPU");
    }
    return true;
}

bool test_norm_residual_w8a8() {
    constexpr int width = norm_residual::hidden;
    // Compare aligned reference inputs with true 4-byte views for every vector load.
    const auto slice4 = [](const mx::Shape& shape, int count, uint64_t seed) {
        const auto source = mx::random::normal({count + 1}, mx::float32, mx::random::key(seed));
        const auto slice = mx::slice(source, {1}, {count + 1});
        const auto view = mx::reshape(slice, shape);
        mx::eval(slice, view);
        const auto aligned = Array(slice.data<float>(), shape, mx::float32);
        return std::pair{aligned, view};
    };
    const auto [x_ref, x_view] = slice4({4, width}, 4 * width, 841);
    const auto [p_ref, p_view] = slice4({4, width}, 4 * width, 842);
    const auto [g_ref, g_view] = slice4({1, width}, width, 843);
    const auto [sh_ref, sh_view] = slice4({1, width}, width, 844);
    const auto [sc_ref, sc_view] = slice4({1, width}, width, 845);
    const auto [w_ref, w_view] = slice4({width}, width, 846);
    for (const auto& view : {x_view, p_view, g_view, sh_view, sc_view, w_view}) {
        if (view.offset() != 4u || view.offset() % 16 != 4u) {
            return fail("NormResidual expected a 4-byte slice");
        }
    }
    for (const int fma : {0, 1}) {
        const auto ref = norm_residual::dispatch_variant(x_ref, g_ref, p_ref, w_ref, sh_ref, sc_ref, fma);
        const auto q = image_proj::rotate_quantize_h256(ref.b);
        const auto [residual, quant] = norm_residual::apply_w8a8(
            x_view, g_view, p_view, w_view, sh_view, sc_view, fma, mx::float32);
        if (!assert_bitwise_equal("norm_residual_w8a8_offset4_y", residual, ref.y)
            || !assert_bitwise_equal("norm_residual_w8a8_offset4_q", quant.x_q, q.x_q)
            || !assert_bitwise_equal("norm_residual_w8a8_offset4_scale", quant.x_scale, q.x_scale)) {
            return false;
        }
    }
    const auto empty = mx::zeros({0, width}, mx::float32);
    const auto [empty_y, empty_q] = norm_residual::apply_w8a8(
        empty, g_ref, empty, w_ref, sh_ref, sc_ref, 0, mx::float32);
    if (!assert_bitwise_equal("norm_residual_w8a8_empty_y", empty_y, empty)
        || !assert_bitwise_equal("norm_residual_w8a8_empty_q", empty_q.x_q, mx::zeros({0, width}, mx::int8))
        || !assert_bitwise_equal("norm_residual_w8a8_empty_scale", empty_q.x_scale, mx::zeros({0, 1}, mx::float32))) {
        return false;
    }
    try {
        (void)norm_residual::apply_w8a8(x_ref, g_ref, empty, w_ref, sh_ref, sc_ref, 0, mx::float32);
        return fail("NormResidual accepted a mismatched projection shape");
    } catch (const std::invalid_argument&) {
    }

    const auto x = mx::random::normal({4, width}, mx::float32, mx::random::key(827));
    std::vector<float> host(4 * width, 0.125f);
    host[width] = std::numeric_limits<float>::quiet_NaN();
    host[2 * width] = std::numeric_limits<float>::infinity();
    host[3 * width] = -std::numeric_limits<float>::infinity();
    const auto p = Array(host.data(), {4, width}, mx::float32);
    const auto g = mx::ones({1, width});
    const auto z = mx::zeros({1, width});
    const auto w = mx::ones({width}, mx::bfloat16);
    for (const int fma : {0, 1}) {
        const auto ref = norm_residual::dispatch_variant(x, g, p, w, z, z, fma, {}, nullptr, mx::bfloat16);
        const auto q = image_proj::rotate_quantize_h256(ref.b);
        const auto [residual, quant] = norm_residual::apply_w8a8(x, g, p, w, z, z, fma, mx::bfloat16);
        if (!assert_bitwise_equal("norm_residual_w8a8_y", residual, ref.y)
            || !assert_bitwise_equal("norm_residual_w8a8_q", quant.x_q, q.x_q)
            || !assert_bitwise_equal("norm_residual_w8a8_scale", quant.x_scale, q.x_scale)) {
            return false;
        }
        const auto* scales = quant.x_scale.data<float>();
        if (!std::isfinite(scales[0]) || !std::isnan(scales[1]) ||
            !std::isnan(scales[2]) || !std::isnan(scales[3])) {
            return fail("NormResidual row isolation");
        }
    }
    return true;
}

bool test_mixed_qk_rope_packed() {
    ScopedEnv enabled("VESPERFORGE_MOSS_FUSED_QK_ROPE_VEC4", "1");
    constexpr int N = 4, H = 2, D = 128;
    DitConfig cfg{};
    cfg.heads = H;
    cfg.head_dim = D;
    cfg.hidden = H * D;

    const auto offset_view = [](const Array& flat, int first, const mx::Shape& shape) {
        return mx::reshape(mx::slice(flat, {first}, {flat.shape(0)}), shape);
    };
    constexpr int qkv_size = N * 3 * H * D;
    std::vector<uint16_t> bits(qkv_size + 2);
    for (size_t i = 0; i < bits.size(); ++i) {
        bits[i] = uint16_t(0x3e80 + i % 128);
    }
    bits[2] = 0x7fc1;
    bits[2 + 3 * H * D] = 0x7f80;
    bits[2 + 2 * 3 * H * D] = 0xff80;
    const auto qkv = mx::view(
        offset_view(Array(bits.data(), {qkv_size + 2}, mx::uint16), 2, {N, 3 * H * D}), mx::bfloat16);
    const auto qw = offset_view(mx::random::normal({D + 1}, mx::float32, mx::random::key(742)), 1, {D});
    const auto kw = offset_view(mx::random::normal({D + 1}, mx::float32, mx::random::key(743)), 1, {D});
    const auto a = mx::random::normal({N * D / 2 + 1}, mx::float32, mx::random::key(744));
    const auto c = offset_view(mx::cos(a), 1, {N, 1, D / 2});
    const auto s = offset_view(mx::sin(a), 1, {N, 1, D / 2});
    mx::eval(qkv, qw, kw, c, s);
    for (const auto& slot : {qkv, qw, kw, c, s}) {
        if (slot.offset() != 4u || slot.offset() % 16 != 4u) return fail("mixed Q/K expected a 4-byte slice");
    }

    const auto dispatch = [&](mx::StreamOrDevice stream = {}) {
        return qk_norm_rope_fused(qkv, qw, kw, c, s, cfg, stream, false, true);
    };
    const auto initial_hits = moss_qk_norm_rope_vec4_dispatch_count();
    auto [q, k] = dispatch();
    if (moss_qk_norm_rope_vec4_dispatch_count() != initial_hits + 1u) return fail("mixed Q/K dispatch");
    for (const auto& out : {q, k}) {
        if (out.inputs().size() != 6 || out.primitive().stream().device != mx::Device::gpu) {
            return fail("mixed Q/K GPU input slots");
        }
        for (const auto& slot : out.inputs()) {
            if (slot.size() < 8) return fail("mixed Q/K device buffer size");
        }
    }
    {
        ScopedEnv disabled("VESPERFORGE_MOSS_FUSED_QK_ROPE_VEC4", "0");
        const auto [q_ref, k_ref] = dispatch();
        if (moss_qk_norm_rope_vec4_dispatch_count() != initial_hits + 1u
            || !assert_bitwise_equal("mixed packed Q", q, q_ref)
            || !assert_bitwise_equal("mixed packed K", k, k_ref)) return false;
    }
    if (q.shape() != mx::Shape{1, H, N, D} || !q.flags().row_contiguous || !k.flags().row_contiguous) {
        return fail("mixed Q/K contiguous BHLD");
    }
    const auto q_finite = mx::all(mx::isfinite(q), 3);
    const auto k_finite = mx::all(mx::isfinite(k));
    mx::eval(q_finite, k_finite);
    const auto* rows = q_finite.data<bool>();
    if (rows[0] || rows[1] || rows[2] || !rows[3] || !rows[4] || !rows[5] || !rows[6] || !rows[7]
        || !k_finite.item<bool>()) return fail("mixed Q/K special-value isolation");

    {
        ScopedDevice cpu(mx::Device::cpu);
        const auto [q_cpu, k_cpu] = dispatch(mx::Device::cpu);
        const auto [q_blhd, k_blhd] = qk_norm_rope_fused(qkv, qw, kw, c, s, cfg, mx::Device::cpu, false);
        const auto pack = [](const Array& x) { return mx::transpose(mx::expand_dims(x, 0), {0, 2, 1, 3}); };
        if (moss_qk_norm_rope_vec4_dispatch_count() != initial_hits + 1u
            || !assert_bitwise_equal("mixed CPU packed Q", q_cpu, pack(q_blhd))
            || !assert_bitwise_equal("mixed CPU packed K", k_cpu, pack(k_blhd))) return false;
    }
    return true;
}

bool test_batched_bf16_attention() {
    const ScopedEnv fused("VESPERFORGE_MOSS_FUSED_QK_ROPE", "1");
    const ScopedEnv vec4("VESPERFORGE_MOSS_FUSED_QK_ROPE_VEC4", "1");
    DitConfig cfg;
    cfg.heads = 24;
    cfg.head_dim = 128;
    cfg.hidden = cfg.heads * cfg.head_dim;

    const auto offset_view = [](const mx::Shape& shape, mx::Dtype dtype, uint64_t seed) {
        int count = 1;
        for (const int dim : shape) count *= dim;
        const int offset = dtype == mx::bfloat16 ? 2 : 1;
        const auto base = mx::random::normal({count + offset}, dtype, mx::random::key(seed));
        return mx::reshape(mx::slice(base, {offset}, {count + offset}), shape);
    };
    Weights w;
    w.tensors.emplace("attn.q_norm.weight", offset_view({cfg.head_dim}, mx::float32, 152));
    w.tensors.emplace("attn.k_norm.weight", offset_view({cfg.head_dim}, mx::bfloat16, 153));
    const auto& qw = w.get("attn.q_norm.weight");
    const auto& kw = w.get("attn.k_norm.weight");

    for (const auto& [pos, neg, bf16, fp16, cpu, expected] : {
             std::tuple{1, 1, true, false, false, true}, {9, 9, true, false, false, true},
             {33, 33, true, false, false, true}, {7, 7, true, false, false, false},
             {9, 11, true, false, false, false}, {9, 11, false, false, false, false},
             {9, 9, false, true, false, false}, {9, 9, true, false, true, false}}) {
        const auto qkv = offset_view({pos + neg, 3 * cfg.hidden},
                                     bf16 ? mx::bfloat16 : mx::float32, 154);
        const auto cp = offset_view({pos, 1, 64}, mx::float32, 155);
        const auto sp = offset_view({pos, 1, 64}, mx::float32, 156);
        const auto cn = offset_view({neg, 1, 64}, mx::float32, 157);
        const auto sn = offset_view({neg, 1, 64}, mx::float32, 158);
        mx::eval(qkv, qw, kw, cp, sp, cn, sn);
        for (const auto& slot : {qkv, qw, kw, cp, sp, cn, sn}) {
            if (slot.offset() != 4u || slot.offset() % 16 != 4u || slot.size() < 8) {
                return fail("batched BF16 attention input requires a four-byte offset and device storage");
            }
        }

        const ScopedDevice device(cpu ? mx::Device::cpu : mx::Device::gpu);
        const auto run = [&](const Array& input, const char* control) {
            const ScopedEnv env("VESPERFORGE_MOSS_PAIRED_ATTENTION", control);
            return paired_self_attention(w, input, "attn", cp, sp, cn, sn, cfg, fp16, nullptr, bf16);
        };
        const auto [p_ref, n_ref] = run(qkv, "0");
        const uint64_t before = moss_qk_norm_rope_vec4_dispatch_count();
        const auto [p, n] = run(qkv, "1");
        const uint64_t dispatches = moss_qk_norm_rope_vec4_dispatch_count() - before;
        if (!n_ref || n.has_value() == expected || (expected && dispatches != 1)) {
            return fail("batched BF16 attention route or dispatch count");
        }
        if (n) {
            if (!assert_bitwise_equal("split attention positive", p, p_ref) ||
                !assert_bitwise_equal("split attention negative", *n, *n_ref)) return false;
        } else if (!assert_bitwise_equal("batched BF16 attention", p,
                                        mx::concatenate({p_ref, *n_ref}, 0))) {
            return false;
        }
        if (expected && pos == 33) {
            const std::array<uint16_t, 4> bits{0x7fc1, 0x7f80, 0xff80, 0x8000};
            // Change Q in four positive rows. All other query rows and the negative branch stay exact.
            const auto special = mx::view(Array(bits.begin(), {4, 1}, mx::uint16), mx::bfloat16);
            const auto altered = mx::slice_update(qkv, special, {0, 0}, {4, 1});
            mx::eval(altered);
            const auto [isolated, split_result] = run(altered, "1");
            if (split_result ||
                !assert_bitwise_equal("batched attention special value isolation",
                    mx::slice(isolated, {4, 0}, {pos + neg, cfg.hidden}),
                    mx::slice(p, {4, 0}, {pos + neg, cfg.hidden}))) return false;
        }
    }
    return true;
}

} // namespace

int main() {
    mx::set_default_device(mx::Device::gpu);
    bool ok = true;
    ok = ok && test_compiled_situ_parity();
    ok = ok && test_fused_situ_and_qk_rope_vec4_guards();
    ok = ok && test_text_situ();
    ok = ok && test_qk_norm_rope_parity();
    ok = ok && test_mixed_qk_rope_packed();
    ok = ok && test_batched_bf16_attention();
    ok = ok && test_rejects_unsupported_layouts();
    ok = ok && test_convrot_w8a8_parity();
    ok = ok && test_packed_situ_w8a8();
    ok = ok && test_norm_residual_w8a8();
    ok = ok && test_rotate_quantize_h256_pair();
    if (!ok) {
        return 1;
    }
    std::printf("ALL native_moss_dit_fused checks PASSED\n");
    return 0;
}
