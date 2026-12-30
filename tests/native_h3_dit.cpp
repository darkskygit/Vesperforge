// Synthetic parity suite for the MiniMax-H3-Image single-stream DiT backbone.
//
//   c++ -std=c++20 -O2 -Wall -Wextra -Inative -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" tests/native_h3_dit.cpp \
//     native/h3_dit.cpp native/image_projection.cpp -L"$MLX_ROOT/lib" \
//     -Wl,-rpath,"$MLX_ROOT/lib" -framework Foundation -framework Metal \
//     -lmlx -lobjc -o target/native_h3_dit
//   target/native_h3_dit
//
// 1. Verifies that AdaLN precomputation + unloading matches online AdaLN
//    projection at 0 ULP bit-for-bit using real Diffusers keys (proj_in,
//    transformer_blocks, token_refiner.refiner_blocks, affine norm1/norm2/norm_out).
// 2. Verifies Partial-96 3D MM-RoPE (f64 endpoint=False area-invariant grid,
//    c <-> c+48 half-split pairing, last 32 dims pass-through) against a scalar
//    double-precision reference.
// 3. Verifies 6-head PDD readout switching, affine RMSNorm sensitivity and FP32
//    output precision boundary.

#include "h3_dit.hpp"
#include "image_projection.hpp"
#include "metal41_nax.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace {

using namespace vf;
using namespace vf::h3;

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what);
    } else {
        std::printf("PASS %s\n", what);
    }
}

Array synth_bf16(mx::Shape shape, uint32_t seed, float scale = 0.04f) {
    return mx::astype(
        mx::random::normal(shape, mx::float32, 0.0f, scale, mx::random::key(seed)),
        mx::bfloat16);
}

Array synth_f32(mx::Shape shape, uint32_t seed, float scale = 0.04f) {
    return mx::random::normal(shape, mx::float32, 0.0f, scale, mx::random::key(seed));
}

Array synth_norm_bf16(int dim, uint32_t seed) {
    return mx::astype(1.0f + synth_f32({dim}, seed, 0.1f), mx::bfloat16);
}

Weights build_tiny_dit_weights(const H3DitConfig& cfg) {
    Weights w;
    uint32_t seed = 500;
    const int d = cfg.hidden_size;
    const int inner = cfg.num_heads * cfg.head_dim;
    const int patch_dim = cfg.latent_channels * cfg.patch_size * cfg.patch_size;

    w.tensors.emplace("proj_in.weight", synth_f32({d, patch_dim}, seed++));
    w.tensors.emplace("proj_in.bias", synth_f32({d}, seed++, 0.01f));

    w.tensors.emplace("context_embedder.weight", synth_bf16({d, cfg.text_dim}, seed++));
    w.tensors.emplace("context_embedder.bias", synth_bf16({d}, seed++, 0.01f));

    w.tensors.emplace("time_embedder.linear_1.weight",
                      synth_f32({cfg.time_hidden_dim, cfg.time_freq_dim}, seed++));
    w.tensors.emplace("time_embedder.linear_1.bias",
                      synth_f32({cfg.time_hidden_dim}, seed++, 0.01f));
    w.tensors.emplace("time_embedder.linear_2.weight",
                      synth_f32({cfg.time_embed_dim, cfg.time_hidden_dim}, seed++));
    w.tensors.emplace("time_embedder.linear_2.bias",
                      synth_f32({cfg.time_embed_dim}, seed++, 0.01f));

    auto add_attn_ff = [&](const std::string& p) {
        w.tensors.emplace(p + ".norm1.weight", synth_norm_bf16(d, seed++));
        w.tensors.emplace(p + ".attn.to_q.weight", synth_bf16({inner, d}, seed++));
        w.tensors.emplace(p + ".attn.to_k.weight", synth_bf16({inner, d}, seed++));
        w.tensors.emplace(p + ".attn.to_v.weight", synth_bf16({inner, d}, seed++));
        w.tensors.emplace(p + ".attn.norm_q.weight", synth_norm_bf16(cfg.head_dim, seed++));
        w.tensors.emplace(p + ".attn.norm_k.weight", synth_norm_bf16(cfg.head_dim, seed++));
        w.tensors.emplace(p + ".attn.to_out.0.weight", synth_bf16({d, inner}, seed++));
        w.tensors.emplace(p + ".norm2.weight", synth_norm_bf16(d, seed++));
        w.tensors.emplace(p + ".ff.net.0.proj.weight", synth_bf16({2 * cfg.ffn_size, d}, seed++));
        w.tensors.emplace(p + ".ff.net.2.weight", synth_bf16({d, cfg.ffn_size}, seed++));
    };

    for (int i = 0; i < cfg.num_refiner_layers; ++i) {
        add_attn_ff("token_refiner.refiner_blocks." + std::to_string(i));
    }
    w.tensors.emplace("token_refiner.final_norm.weight", synth_norm_bf16(d, seed++));

    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string blk = "transformer_blocks." + std::to_string(i);
        add_attn_ff(blk);
        w.tensors.emplace(blk + ".adaln_proj.linear.weight",
                          synth_bf16({3 * 6 * d, cfg.time_embed_dim}, seed++));
        w.tensors.emplace(blk + ".adaln_proj.linear.bias",
                          synth_bf16({3 * 6 * d}, seed++, 0.01f));
    }

    w.tensors.emplace("norm_out.norm.weight", synth_norm_bf16(d, seed++));
    w.tensors.emplace("norm_out.linear.weight", synth_bf16({2 * d, cfg.time_embed_dim}, seed++));
    w.tensors.emplace("norm_out.linear.bias", synth_bf16({2 * d}, seed++, 0.01f));

    for (int k = 0; k < cfg.num_pdd_heads; ++k) {
        const std::string hp = "pdd_proj_out." + std::to_string(k);
        w.tensors.emplace(hp + ".weight", synth_f32({patch_dim, d}, seed++));
        w.tensors.emplace(hp + ".bias", synth_f32({patch_dim}, seed++, 0.02f));
    }
    return w;
}

void test_adaln_precompute_and_pdd_heads() {
    const H3DitConfig tiny{
        .num_layers = 2,
        .num_refiner_layers = 2,
        .hidden_size = 128,
        .num_heads = 2,
        .head_dim = 128,
        .ffn_size = 256,
        .text_dim = 64,
        .latent_channels = 24,
        .patch_size = 2,
        .time_freq_dim = 32,
        .time_hidden_dim = 64,
        .time_embed_dim = 64,
        .num_pdd_heads = 6,
        .rms_eps = 1e-5f,
        .rope_theta = 10000.0,
        .rope_axes_freqs = 16,
    };

    Weights w_online = build_tiny_dit_weights(tiny);
    Weights w_precomp = build_tiny_dit_weights(tiny);

    const int text_len = 5;
    const int lat_h = 4;
    const int lat_w = 6;
    const auto prompt_embeds = synth_bf16({text_len, tiny.text_dim}, 9001, 0.2f);
    const auto latent = synth_f32({1, tiny.latent_channels, lat_h, lat_w}, 9002, 1.0f);

    const auto refined_online = run_h3_token_refiner(w_online, prompt_embeds, tiny);
    const auto refined_precomp = run_h3_token_refiner(w_precomp, prompt_embeds, tiny);
    const auto rope = build_h3_mm_rope(text_len, lat_h, lat_w, tiny);

    // 1. Single-timestep (u=1) precompute + unload vs online projection must be 0 ULP bit-exact.
    Weights w_precomp_u1 = build_tiny_dit_weights(tiny);
    const auto refined_u1 = run_h3_token_refiner(w_precomp_u1, prompt_embeds, tiny);
    const auto adaln_u1 = precompute_h3_adaln(w_precomp_u1, {0.25f}, tiny, true);
    check(!w_precomp_u1.has("transformer_blocks.0.adaln_proj.linear.weight"), "adaln_u1_block0_unloaded");
    check(!w_precomp_u1.has("norm_out.linear.weight"), "norm_out_u1_linear_unloaded");

    // In T2I, text rows and image rows share t_k and differ by modality tag.
    const auto v_online = h3_dit_forward_step(
        w_online, latent, refined_online, rope, 0.25f, 0.25f, 2, nullptr, tiny);
    const auto v_precomp_u1 = h3_dit_forward_step(
        w_precomp_u1, latent, refined_u1, rope, 0.25f, 0.25f, 2, &adaln_u1, tiny);
    mx::eval(v_online, v_precomp_u1);

    check(v_precomp_u1.dtype() == mx::float32, "pdd_velocity_output_is_fp32");
    const float max_abs_u1 = mx::max(mx::abs(v_online - v_precomp_u1)).item<float>();
    std::printf("adaln_u1_vs_online max_abs=%.3e\n", max_abs_u1);
    const bool exact_u1 = mx::array_equal(
        mx::view(v_online, mx::uint32),
        mx::view(v_precomp_u1, mx::uint32)).item<bool>();
    check(exact_u1, "adaln_u1_precompute_unload_matches_online_at_0_ulp");

    // 2. Multi-timestep (u=3) batched precompute + unload: verify 0 ULP against
    //    batched precompute without unload, and measure GEMM (M=3) vs GEMV (M=1) delta.
    const std::vector<float> unique_ts = {0.0f, 0.25f, 0.76799113f};
    Weights w_precomp_keep = build_tiny_dit_weights(tiny);
    const auto refined_keep = run_h3_token_refiner(w_precomp_keep, prompt_embeds, tiny);
    const auto adaln_keep = precompute_h3_adaln(w_precomp_keep, unique_ts, tiny, false);
    const auto adaln = precompute_h3_adaln(w_precomp, unique_ts, tiny, true);

    check(!w_precomp.has("transformer_blocks.0.adaln_proj.linear.weight"), "adaln_block0_unloaded");
    check(!w_precomp.has("transformer_blocks.1.adaln_proj.linear.weight"), "adaln_block1_unloaded");
    check(!w_precomp.has("norm_out.linear.weight"), "norm_out_linear_unloaded");

    const auto v_precomp = h3_dit_forward_step(
        w_precomp, latent, refined_precomp, rope, 0.25f, 0.25f, 2, &adaln, tiny);
    const auto v_precomp_keep = h3_dit_forward_step(
        w_precomp_keep, latent, refined_keep, rope, 0.25f, 0.25f, 2, &adaln_keep, tiny);
    mx::eval(v_precomp, v_precomp_keep);

    const bool exact_u3_unload = mx::array_equal(
        mx::view(v_precomp, mx::uint32),
        mx::view(v_precomp_keep, mx::uint32)).item<bool>();
    check(exact_u3_unload, "adaln_u3_unload_matches_kept_batch_at_0_ulp");

    const float mod0_diff = mx::max(mx::abs(
        mx::astype(mx::slice(adaln.blocks[0], {1, 0, 0, 0}, {2, 3, 6, tiny.hidden_size}), mx::float32) -
        mx::astype(adaln_u1.blocks[0], mx::float32))).item<float>();
    const float max_abs_u3 = mx::max(mx::abs(v_online - v_precomp)).item<float>();
    std::printf("adaln_u3_vs_u1 mod0_max_abs=%.3e v_max_abs=%.3e\n", mod0_diff, max_abs_u3);
    check(max_abs_u3 < 1e-3f, "adaln_u3_batched_matches_online_within_bf16_tolerance");

    // Verify affine RMSNorm weights affect output.
    Weights w_perturbed = build_tiny_dit_weights(tiny);
    w_perturbed.tensors.at("norm_out.norm.weight") = mx::astype(
        2.0f * mx::astype(w_perturbed.get("norm_out.norm.weight"), mx::float32), mx::bfloat16);
    const auto v_perturbed = h3_dit_forward_step(
        w_perturbed, latent, refined_online, rope, 0.25f, 0.25f, 2, nullptr, tiny);
    mx::eval(v_perturbed);
    check(!mx::array_equal(mx::view(v_online, mx::uint32), mx::view(v_perturbed, mx::uint32)).item<bool>(),
          "affine_norm_out_weight_is_applied");

    // Verify PDD head switching produces distinct outputs for different step indices.
    const auto v_head0 = h3_dit_forward_step(
        w_precomp, latent, refined_precomp, rope, 0.25f, 0.25f, 0, &adaln, tiny);
    const auto v_head5 = h3_dit_forward_step(
        w_precomp, latent, refined_precomp, rope, 0.25f, 0.25f, 5, &adaln, tiny);
    mx::eval(v_head0, v_head5);
    const bool heads_differ = !mx::array_equal(
        mx::view(v_head0, mx::uint32),
        mx::view(v_head5, mx::uint32)).item<bool>();
    check(heads_differ, "pdd_head_switching_selects_distinct_heads");
}

void test_partial_96_rope() {
    H3DitConfig cfg{};
    const int text_len = 3;
    const int lat_h = 4;
    const int lat_w = 8;
    const int hp = lat_h / 2;
    const int wp = lat_w / 2;
    const int n = text_len + hp * wp;

    const auto rope = build_h3_mm_rope(text_len, lat_h, lat_w, cfg);
    const auto x = synth_f32({n, 2, 128}, 7777, 1.0f);
    const auto actual = mx::contiguous(apply_h3_partial_rope(x, rope, cfg));
    const auto x_contig = mx::contiguous(x);
    mx::eval(actual, x_contig);

    const float* xp = x_contig.data<float>();
    const float* ap = actual.data<float>();

    bool passthrough_exact = true;
    for (int row = 0; row < n; ++row) {
        for (int h = 0; h < 2; ++h) {
            const size_t base = static_cast<size_t>((row * 2 + h) * 128);
            for (int c = 96; c < 128; ++c) {
                if (xp[base + c] != ap[base + c]) {
                    passthrough_exact = false;
                }
            }
        }
    }
    check(passthrough_exact, "partial_96_rope_last_32_dims_pass_through_exact");

    const double area = std::sqrt(static_cast<double>(lat_h) * static_cast<double>(lat_w));
    const double r_h = static_cast<double>(lat_h) / area;
    const double r_w = static_cast<double>(lat_w) / area;
    const double y0 = 32.0 * (1.0 - r_h) * 0.5;
    const double x0 = 32.0 * (1.0 - r_w) * 0.5;
    double max_err = 0.0;
    const size_t base = static_cast<size_t>((text_len * 2) * 128);
    for (int m = 0; m < 16; ++m) {
        const double inv_f = std::pow(10000.0, -static_cast<double>(m) / 16.0);
        const double angles[3] = {static_cast<double>(text_len) * inv_f, y0 * inv_f, x0 * inv_f};
        for (int axis = 0; axis < 3; ++axis) {
            const int c = axis * 16 + m;
            const double cs = std::cos(angles[axis]);
            const double sn = std::sin(angles[axis]);
            const double v1 = xp[base + c];
            const double v2 = xp[base + c + 48];
            max_err = std::max(max_err, std::abs(static_cast<double>(ap[base + c]) - (v1 * cs - v2 * sn)));
            max_err = std::max(max_err, std::abs(static_cast<double>(ap[base + c + 48]) - (v2 * cs + v1 * sn)));
        }
    }
    std::printf("partial_96_rope max_err=%.3e\n", max_err);
    check(max_err < 1e-5, "partial_96_rope_matches_f64_scalar_reference");
}

struct ScopedEnv {
    std::string key;
    std::optional<std::string> prev;
    ScopedEnv(const char* k, const char* v) : key(k) {
        if (const char* old = std::getenv(k)) {
            prev = std::string(old);
        }
        setenv(k, v, 1);
    }
    ~ScopedEnv() {
        if (prev.has_value()) {
            setenv(key.c_str(), prev->c_str(), 1);
        } else {
            unsetenv(key.c_str());
        }
    }
};

struct ScopedDevice {
    mx::Device prev;
    explicit ScopedDevice(mx::Device dev) : prev(mx::default_device()) {
        mx::set_default_device(dev);
    }
    ~ScopedDevice() {
        mx::set_default_device(prev);
    }
};

bool memcmp_equal(const Array& a_in, const Array& b_in) {
    Array a = mx::contiguous(a_in);
    Array b = mx::contiguous(b_in);
    mx::eval(a, b);
    mx::synchronize();
    return a.shape() == b.shape() && a.dtype() == b.dtype() && a.nbytes() == b.nbytes() &&
           std::memcmp(a.data<void>(), b.data<void>(), a.nbytes()) == 0;
}

std::vector<const void*> poison_bf16_pool(const mx::Shape& shape) {
    mx::synchronize();
    mx::clear_cache();
    size_t count = 1;
    for (int ext : shape) {
        count *= static_cast<size_t>(ext);
    }
    constexpr uint16_t kQnan = 0x7fc5;
    std::vector<Array> buffers;
    std::vector<const void*> addresses;
    for (int i = 0; i < 8; ++i) {
        Array bits(mx::allocator::malloc(count * sizeof(uint16_t)), shape, mx::uint16);
        std::fill_n(bits.data<uint16_t>(), count, kQnan);
        Array poisoned = mx::view(bits, mx::bfloat16);
        Array raw = mx::view(poisoned, mx::uint16);
        mx::eval(raw);
        check(raw.data<uint16_t>()[0] == kQnan && raw.data<uint16_t>()[count - 1] == kQnan,
              "qnan_pool_buffer_initialized");
        addresses.push_back(raw.data<void>());
        buffers.push_back(std::move(raw));
    }
    mx::synchronize();
    return addresses;
}

struct ScopedWideOverride {
    explicit ScopedWideOverride(std::optional<bool> v) {
        set_h3_rms_adaln_wide_qualified_override_for_test(v);
    }
    ~ScopedWideOverride() {
        set_h3_rms_adaln_wide_qualified_override_for_test(std::nullopt);
    }
};

bool is_gpu_compiled_primitive(const Array& a) {
    if (!a.has_primitive()) {
        return false;
    }
    const std::string_view name = a.primitive().name();
    return name.rfind("Compiled", 0) == 0 && a.primitive().stream().device == mx::Device::gpu;
}

bool is_any_compiled_primitive(const Array& a) {
    if (!a.has_primitive()) {
        return false;
    }
    return std::string_view(a.primitive().name()).rfind("Compiled", 0) == 0;
}

void test_fused_extremes_qnan_strided_and_guards() {
    if (!mx::is_available(mx::Device::gpu)) {
        return;
    }
    ScopedDevice gpu_guard(mx::Device::gpu);
    ScopedEnv fused_on("VESPERFORGE_H3_DIT_FUSED", "1");

    constexpr int n = 8;
    constexpr int n_txt = 3;
    constexpr int d = 5376;
    constexpr int ffn = 256;
    constexpr float eps = 1e-5f;

    // 1. Raw uint16_t extreme bit-pattern readback and 0-ULP parity.
    std::vector<uint16_t> x_bits(static_cast<size_t>(n) * d, 0x3f80);
    std::fill_n(x_bits.data() + 0 * d, d, uint16_t{0x7f7f});
    std::fill_n(x_bits.data() + 1 * d, d, uint16_t{0x8000});
    std::fill_n(x_bits.data() + 2 * d, d, uint16_t{0x0001});
    std::fill_n(x_bits.data() + 3 * d, d, uint16_t{0x8001});
    std::fill_n(x_bits.data() + 4 * d, d, uint16_t{0xff7f});
    Array x_ext = mx::view(Array(x_bits.data(), {n, d}, mx::uint16), mx::bfloat16);
    Array x_ext_raw = mx::view(x_ext, mx::uint16);
    mx::eval(x_ext_raw);
    mx::synchronize();
    const uint16_t* raw_ptr = x_ext_raw.data<uint16_t>();
    check(raw_ptr[0 * d] == 0x7f7f && raw_ptr[1 * d] == 0x8000 && raw_ptr[2 * d] == 0x0001,
          "h3_extremes_raw_uint16_readback_verified");

    const auto nw = synth_norm_bf16(d, 3001);
    const auto g_txt = synth_bf16({1, d}, 3002, 0.2f);
    const auto b_txt = synth_bf16({1, d}, 3003, 0.2f);
    const auto g_img = synth_bf16({1, d}, 3004, 0.2f);
    const auto b_img = synth_bf16({1, d}, 3005, 0.2f);
    const auto a_txt = synth_bf16({1, d}, 3006, 0.2f);
    const auto a_img = synth_bf16({1, d}, 3007, 0.2f);
    const auto delta_ext = x_ext;
    mx::eval(nw, g_txt, b_txt, g_img, b_img, a_txt, a_img);

    Array ref_rms(0.0f);
    Array ref_gate(0.0f);
    {
        ScopedEnv off("VESPERFORGE_H3_DIT_FUSED", "0");
        reset_h3_dit_fused_hit_counts();
        ref_rms = h3_rms_adaln_dual(x_ext, nw, g_txt, b_txt, g_img, b_img, n_txt, eps);
        ref_gate = h3_gated_residual_dual(x_ext, delta_ext, a_txt, a_img, n_txt);
        mx::eval(ref_rms, ref_gate);
        const auto off_hits = h3_dit_fused_hit_counts();
        check(off_hits.rms_adaln == 0 && off_hits.gated_residual == 0,
              "h3_fused_off_switch_zero_hits_rms_gate");
    }

    // Hard-assert wide BF16 qualification across production and boundary widths.
    const bool wide_4224 = h3_rms_adaln_wide_qualified_for_test(4224);
    const bool wide_5376 = h3_rms_adaln_wide_qualified_for_test(d);
    const bool wide_8192 = h3_rms_adaln_wide_qualified_for_test(8192);
    std::printf("INFO h3_rms_adaln_wide_qualified: d4224=%d d5376=%d d8192=%d\n",
                wide_4224 ? 1 : 0, wide_5376 ? 1 : 0, wide_8192 ? 1 : 0);
    check(wide_4224, "h3_rms_adaln_wide_qualified_4224");
    check(wide_5376, "h3_rms_adaln_wide_qualified_5376");
    check(wide_8192, "h3_rms_adaln_wide_qualified_8192");
    {
        Array warm = h3_rms_adaln_dual(x_ext, nw, g_txt, b_txt, g_img, b_img, n_txt, eps);
        mx::eval(warm);
        mx::synchronize();
    }

    // 2. qNaN physical poison pool reuse for wide D=5376 rms_adaln and gated_residual.
    {
        reset_h3_dit_fused_hit_counts();
        auto pool_addrs = poison_bf16_pool({n, d});
        Array got_rms = h3_rms_adaln_dual(x_ext, nw, g_txt, b_txt, g_img, b_img, n_txt, eps);
        mx::eval(got_rms);
        mx::synchronize();
        check(memcmp_equal(ref_rms, got_rms), "h3_rms_adaln_wide_extremes_0_ulp");
        const bool reused = std::find(pool_addrs.begin(), pool_addrs.end(), got_rms.data<void>()) != pool_addrs.end();
        check(reused, "h3_rms_adaln_wide_reuses_qnan_pool");
        check(h3_dit_fused_hit_counts().rms_adaln == 1, "h3_rms_adaln_wide_hit_count");
    }
    // Negative-zero preservation check on h3_rms_adaln_dual (x=-0.0bf, g=0, b=-0.0bf -> -0.0bf).
    {
        constexpr int d_nz = 256;
        std::vector<uint16_t> nz_bits(static_cast<size_t>(4) * d_nz, uint16_t{0x8000});
        std::vector<uint16_t> b_nz_bits(d_nz, uint16_t{0x8000});
        Array x_nz = mx::view(Array(nz_bits.data(), {4, d_nz}, mx::uint16), mx::bfloat16);
        Array nw_nz = mx::ones({d_nz}, mx::bfloat16);
        Array g_zero = mx::zeros({1, d_nz}, mx::bfloat16);
        Array b_nz = mx::view(Array(b_nz_bits.data(), {1, d_nz}, mx::uint16), mx::bfloat16);
        mx::eval(x_nz, nw_nz, g_zero, b_nz);
        Array ref_nz(0.0f);
        {
            ScopedEnv off("VESPERFORGE_H3_DIT_FUSED", "0");
            ref_nz = h3_rms_adaln_dual(x_nz, nw_nz, g_zero, b_nz, g_zero, b_nz, 2, eps);
            mx::eval(ref_nz);
        }
        reset_h3_dit_fused_hit_counts();
        Array got_nz = h3_rms_adaln_dual(x_nz, nw_nz, g_zero, b_nz, g_zero, b_nz, 2, eps);
        Array got_nz_raw = mx::view(mx::contiguous(got_nz), mx::uint16);
        mx::eval(got_nz_raw);
        mx::synchronize();
        check(got_nz_raw.data<uint16_t>()[0] == 0x8000, "h3_rms_adaln_preserves_negative_zero");
        check(memcmp_equal(ref_nz, got_nz), "h3_rms_adaln_negative_zero_0_ulp");
        check(h3_dit_fused_hit_counts().rms_adaln == 1, "h3_rms_adaln_negative_zero_hit_count");
    }
    {
        reset_h3_dit_fused_hit_counts();
        auto pool_addrs = poison_bf16_pool({n, d});
        Array got_gate = h3_gated_residual_dual(x_ext, delta_ext, a_txt, a_img, n_txt);
        mx::eval(got_gate);
        mx::synchronize();
        const bool reused = std::find(pool_addrs.begin(), pool_addrs.end(), got_gate.data<void>()) != pool_addrs.end();
        check(reused, "h3_gated_residual_reuses_qnan_pool");
        check(memcmp_equal(ref_gate, got_gate), "h3_gated_residual_extremes_0_ulp");
        check(h3_dit_fused_hit_counts().gated_residual == 1, "h3_gated_residual_hit_count");
    }

    // 3. Joint Q/K norm + Partial-96 RoPE + Pack: isolated middle-row qNaN, finite/special
    //    rows with distinct per-(head, col) values, qNaN pool reuse, row-contiguous slice,
    //    size==0, and 6-input single-point non-contiguous/FP32/head64/CPU fallbacks.
    {
        constexpr int pn = 9;
        constexpr int ph = 4;
        constexpr int qnan_row = 4;
        constexpr uint16_t kDistinctQnan = 0x7fe1u;
        const auto qnw_p = synth_norm_bf16(128, 3501);
        const auto knw_p = synth_norm_bf16(128, 3502);
        const auto ang_p = synth_f32({pn, 1, 48}, 3503, 2.0f);
        const auto cos_p = mx::cos(ang_p);
        const auto sin_p = mx::sin(ang_p);
        mx::eval(qnw_p, knw_p, cos_p, sin_p);

        // Middle row holds an isolated qNaN payload distinct from poison_bf16_pool (0x7fc5).
        // Boundary and remaining rows hold finite extremes, +/-0, subnormals, +/-Inf, and
        // distinct normal values across every (head, col).
        std::vector<uint16_t> q_bits_p(static_cast<size_t>(pn) * ph * 128, 0x3f80);
        std::vector<uint16_t> k_bits_p(static_cast<size_t>(pn) * ph * 128, 0xbf80);
        for (int r = 0; r < pn; ++r) {
            for (int h = 0; h < ph; ++h) {
                const size_t base = (static_cast<size_t>(r) * ph + h) * 128;
                for (int c = 0; c < 128; ++c) {
                    const uint16_t salt = static_cast<uint16_t>((h * 13 + c) & 0x3f);
                    uint16_t qb = 0x3f80u;
                    uint16_t kb = 0xbf80u;
                    switch (r) {
                        case 0:
                            qb = static_cast<uint16_t>(0x7f7fu - salt);
                            kb = static_cast<uint16_t>(0xff7fu - salt);
                            break;
                        case 1:
                            qb = ((h + c) & 1) ? uint16_t{0x8000u} : uint16_t{0x0000u};
                            kb = ((h + c) & 1) ? uint16_t{0x0000u} : uint16_t{0x8000u};
                            break;
                        case 2:
                            qb = static_cast<uint16_t>(0x0001u + (salt & 0x1fu));
                            kb = static_cast<uint16_t>(0x8001u + (salt & 0x1fu));
                            break;
                        case 3:
                            qb = static_cast<uint16_t>(0xff40u + (salt & 0x1fu));
                            kb = static_cast<uint16_t>(0x7f40u + (salt & 0x1fu));
                            break;
                        case qnan_row:
                            qb = kDistinctQnan;
                            kb = kDistinctQnan;
                            break;
                        case 5:
                            qb = ((h + c) & 1) ? uint16_t{0x7f80u} : uint16_t{0xff80u};
                            kb = ((h + c) & 1) ? uint16_t{0xff80u} : uint16_t{0x7f80u};
                            break;
                        default:
                            qb = static_cast<uint16_t>(0x3e00u + ((r * 31 + h * 17 + c * 3) & 0x01ffu));
                            kb = static_cast<uint16_t>(0xbe00u + ((r * 29 + h * 19 + c * 5) & 0x01ffu));
                            break;
                    }
                    q_bits_p[base + c] = qb;
                    k_bits_p[base + c] = kb;
                }
            }
        }
        Array q_p = mx::view(Array(q_bits_p.data(), {pn, ph, 128}, mx::uint16), mx::bfloat16);
        Array k_p = mx::view(Array(k_bits_p.data(), {pn, ph, 128}, mx::uint16), mx::bfloat16);
        {
            Array q_raw = mx::view(q_p, mx::uint16);
            Array k_raw = mx::view(k_p, mx::uint16);
            mx::eval(q_raw, k_raw);
            mx::synchronize();
            const uint16_t* qp_raw = q_raw.data<uint16_t>();
            const uint16_t* kp_raw = k_raw.data<uint16_t>();
            check(qp_raw[0] == 0x7f7fu &&
                  qp_raw[static_cast<size_t>(qnan_row) * ph * 128] == kDistinctQnan &&
                  kp_raw[static_cast<size_t>(qnan_row) * ph * 128] == kDistinctQnan &&
                  qp_raw[0] != qp_raw[128],
                  "h3_qk_pair_raw_uint16_readback_verified");
        }

        Array ref_qp(0.0f), ref_kp(0.0f);
        {
            ScopedEnv off("VESPERFORGE_H3_DIT_FUSED", "0");
            reset_h3_dit_fused_hit_counts();
            std::tie(ref_qp, ref_kp) = h3_qk_norm_partial_rope_pack_pair(
                q_p, k_p, qnw_p, knw_p, cos_p, sin_p, eps);
            mx::eval(ref_qp, ref_kp);
            check(h3_dit_fused_hit_counts().qk_norm_partial_rope_pair == 0,
                  "h3_qk_pair_off_switch_zero_hits");
        }

        reset_h3_dit_fused_hit_counts();
        auto pool_addrs = poison_bf16_pool({1, ph, pn, 128});
        auto [got_qp, got_kp] = h3_qk_norm_partial_rope_pack_pair(
            q_p, k_p, qnw_p, knw_p, cos_p, sin_p, eps);
        mx::eval(got_qp, got_kp);
        mx::synchronize();
        const bool reused_q = std::find(pool_addrs.begin(), pool_addrs.end(), got_qp.data<void>()) != pool_addrs.end();
        const bool reused_k = std::find(pool_addrs.begin(), pool_addrs.end(), got_kp.data<void>()) != pool_addrs.end();
        check(reused_q && reused_k, "h3_qk_pair_reuses_qnan_pool");
        check(h3_dit_fused_hit_counts().qk_norm_partial_rope_pair == 1, "h3_qk_pair_hit_count");

        auto is_bf16_nan = [](uint16_t b) {
            return ((b & 0x7f80u) == 0x7f80u) && ((b & 0x007fu) != 0u);
        };
        auto finite_rows_clean = [&](const Array& out_packed) {
            Array raw = mx::contiguous(mx::view(out_packed, mx::uint16));
            mx::eval(raw);
            mx::synchronize();
            const uint16_t* p = raw.data<uint16_t>();
            for (int h = 0; h < ph; ++h) {
                for (int r : {0, 1, 2, 3, 6, 7, 8}) {
                    const size_t base = (static_cast<size_t>(h) * pn + r) * 128;
                    for (int c = 0; c < 128; ++c) {
                        if (is_bf16_nan(p[base + c])) {
                            return false;
                        }
                    }
                }
                const size_t qnan_base = (static_cast<size_t>(h) * pn + qnan_row) * 128;
                if (!is_bf16_nan(p[qnan_base])) {
                    return false;
                }
            }
            return true;
        };
        check(finite_rows_clean(got_qp) && finite_rows_clean(got_kp),
              "h3_qk_pair_finite_rows_free_of_nan_and_middle_qnan_isolated");
        check(memcmp_equal(ref_qp, got_qp) && memcmp_equal(ref_kp, got_kp),
              "h3_qk_pair_extremes_and_middle_qnan_0_ulp");

        // Row-contiguous leading-axis slice hits fused pair kernel and matches stock at 0-ULP.
        {
            const auto q_big = synth_bf16({pn + 2, ph, 128}, 3510, 0.5f);
            const auto k_big = synth_bf16({pn + 2, ph, 128}, 3511, 0.5f);
            mx::eval(q_big, k_big);
            const Array q_slice = mx::slice(q_big, {1, 0, 0}, {1 + pn, ph, 128});
            const Array k_slice = mx::slice(k_big, {1, 0, 0}, {1 + pn, ph, 128});
            reset_h3_dit_fused_hit_counts();
            auto [sq_f, sk_f] = h3_qk_norm_partial_rope_pack_pair(
                q_slice, k_slice, qnw_p, knw_p, cos_p, sin_p, eps);
            mx::eval(sq_f, sk_f);
            check(h3_dit_fused_hit_counts().qk_norm_partial_rope_pair == 1,
                  "h3_qk_pair_row_contiguous_slice_hit");
            Array sq_s(0.0f), sk_s(0.0f);
            {
                ScopedEnv off("VESPERFORGE_H3_DIT_FUSED", "0");
                std::tie(sq_s, sk_s) = h3_qk_norm_partial_rope_pack_pair(
                    q_slice, k_slice, qnw_p, knw_p, cos_p, sin_p, eps);
            }
            check(memcmp_equal(sq_s, sq_f) && memcmp_equal(sk_s, sk_f),
                  "h3_qk_pair_row_contiguous_slice_0_ulp");
        }

        // size==0 (n==0) safely falls back with 0 fused hits.
        {
            const auto q_empty = mx::zeros({0, ph, 128}, mx::bfloat16);
            const auto k_empty = mx::zeros({0, ph, 128}, mx::bfloat16);
            const auto c_empty = mx::zeros({0, 1, 48}, mx::float32);
            const auto s_empty = mx::zeros({0, 1, 48}, mx::float32);
            reset_h3_dit_fused_hit_counts();
            auto [eq, ek] = h3_qk_norm_partial_rope_pack_pair(
                q_empty, k_empty, qnw_p, knw_p, c_empty, s_empty, eps);
            mx::eval(eq, ek);
            check(h3_dit_fused_hit_counts().qk_norm_partial_rope_pair == 0 &&
                  eq.shape() == mx::Shape({1, ph, 0, 128}) &&
                  ek.shape() == mx::Shape({1, ph, 0, 128}),
                  "h3_qk_pair_empty_size_zero_fallback");
        }

        // Single-point non-contiguous guard across all 6 inputs (1 contiguous control + 6 lazy strided slices).
        {
            const auto q_c = synth_bf16({pn, ph, 128}, 3530, 0.5f);
            const auto k_c = synth_bf16({pn, ph, 128}, 3531, 0.5f);
            const auto q_wide = synth_bf16({pn, ph, 256}, 3532, 0.5f);
            const auto k_wide = synth_bf16({pn, ph, 256}, 3533, 0.5f);
            const auto qnw_wide = synth_norm_bf16(256, 3534);
            const auto knw_wide = synth_norm_bf16(256, 3535);
            const auto cos_wide = mx::cos(synth_f32({pn, 1, 96}, 3536, 1.5f));
            const auto sin_wide = mx::sin(synth_f32({pn, 1, 96}, 3537, 1.5f));
            mx::eval(q_c, k_c, q_wide, k_wide, qnw_wide, knw_wide, cos_wide, sin_wide);

            reset_h3_dit_fused_hit_counts();
            auto [ctrl_q, ctrl_k] = h3_qk_norm_partial_rope_pack_pair(
                q_c, k_c, qnw_p, knw_p, cos_p, sin_p, eps);
            mx::eval(ctrl_q, ctrl_k);
            check(h3_dit_fused_hit_counts().qk_norm_partial_rope_pair == 1,
                  "h3_qk_pair_six_input_contiguous_control_hit");

            bool all_six_ok = true;
            for (int which = 0; which < 6; ++which) {
                Array qa = q_c;
                Array ka = k_c;
                Array qna = qnw_p;
                Array kna = knw_p;
                Array ca = cos_p;
                Array sa = sin_p;
                Array lazy_nc(0.0f);
                switch (which) {
                    case 0:
                        lazy_nc = mx::slice(q_wide, {0, 0, 0}, {pn, ph, 256}, {1, 1, 2});
                        qa = lazy_nc;
                        break;
                    case 1:
                        lazy_nc = mx::slice(k_wide, {0, 0, 0}, {pn, ph, 256}, {1, 1, 2});
                        ka = lazy_nc;
                        break;
                    case 2:
                        lazy_nc = mx::slice(qnw_wide, {0}, {256}, {2});
                        qna = lazy_nc;
                        break;
                    case 3:
                        lazy_nc = mx::slice(knw_wide, {0}, {256}, {2});
                        kna = lazy_nc;
                        break;
                    case 4:
                        lazy_nc = mx::slice(cos_wide, {0, 0, 0}, {pn, 1, 96}, {1, 1, 2});
                        ca = lazy_nc;
                        break;
                    case 5:
                        lazy_nc = mx::slice(sin_wide, {0, 0, 0}, {pn, 1, 96}, {1, 1, 2});
                        sa = lazy_nc;
                        break;
                }
                all_six_ok &= !lazy_nc.is_available();
                reset_h3_dit_fused_hit_counts();
                auto [got_q, got_k] = h3_qk_norm_partial_rope_pack_pair(
                    qa, ka, qna, kna, ca, sa, eps);
                mx::eval(lazy_nc, got_q, got_k);
                mx::synchronize();
                all_six_ok &= !lazy_nc.flags().row_contiguous;
                all_six_ok &= (h3_dit_fused_hit_counts().qk_norm_partial_rope_pair == 0);
                Array stock_q(0.0f), stock_k(0.0f);
                {
                    ScopedEnv off("VESPERFORGE_H3_DIT_FUSED", "0");
                    std::tie(stock_q, stock_k) = h3_qk_norm_partial_rope_pack_pair(
                        qa, ka, qna, kna, ca, sa, eps);
                }
                all_six_ok &= memcmp_equal(stock_q, got_q) && memcmp_equal(stock_k, got_k);
            }
            check(all_six_ok, "h3_qk_pair_all_six_inputs_non_contiguous_fallback_0_ulp");
        }

        // FP32, unsupported head_dim=64, and CPU fallbacks.
        {
            const auto q_f32 = synth_f32({pn, ph, 128}, 3522, 0.5f);
            const auto k_f32 = synth_f32({pn, ph, 128}, 3523, 0.5f);
            const auto nw_f32 = mx::ones({128}, mx::float32);

            const auto q_64 = synth_bf16({pn, ph, 64}, 3524, 0.5f);
            const auto k_64 = synth_bf16({pn, ph, 64}, 3525, 0.5f);
            const auto nw_64 = synth_norm_bf16(64, 3526);
            const auto c_24 = mx::cos(synth_f32({pn, 1, 24}, 3527, 1.0f));
            const auto s_24 = mx::sin(synth_f32({pn, 1, 24}, 3528, 1.0f));

            reset_h3_dit_fused_hit_counts();
            auto [f32_qf, f32_kf] = h3_qk_norm_partial_rope_pack_pair(
                q_f32, k_f32, nw_f32, nw_f32, cos_p, sin_p, eps);
            auto [h64_qf, h64_kf] = h3_qk_norm_partial_rope_pack_pair(
                q_64, k_64, nw_64, nw_64, c_24, s_24, eps);
            mx::eval(f32_qf, f32_kf, h64_qf, h64_kf);
            check(h3_dit_fused_hit_counts().qk_norm_partial_rope_pair == 0,
                  "h3_qk_pair_fp32_and_head64_zero_hits");
            {
                ScopedEnv off("VESPERFORGE_H3_DIT_FUSED", "0");
                auto [f32_qs, f32_ks] = h3_qk_norm_partial_rope_pack_pair(
                    q_f32, k_f32, nw_f32, nw_f32, cos_p, sin_p, eps);
                auto [h64_qs, h64_ks] = h3_qk_norm_partial_rope_pack_pair(
                    q_64, k_64, nw_64, nw_64, c_24, s_24, eps);
                check(memcmp_equal(f32_qs, f32_qf) && memcmp_equal(f32_ks, f32_kf),
                      "h3_qk_pair_fp32_fallback_0_ulp");
                check(memcmp_equal(h64_qs, h64_qf) && memcmp_equal(h64_ks, h64_kf),
                      "h3_qk_pair_head64_fallback_0_ulp");
            }

            {
                ScopedDevice cpu_guard(mx::Device::cpu);
                Array cpu_qs(0.0f), cpu_ks(0.0f);
                {
                    ScopedEnv off("VESPERFORGE_H3_DIT_FUSED", "0");
                    std::tie(cpu_qs, cpu_ks) = h3_qk_norm_partial_rope_pack_pair(
                        q_p, k_p, qnw_p, knw_p, cos_p, sin_p, eps);
                    mx::eval(cpu_qs, cpu_ks);
                }
                reset_h3_dit_fused_hit_counts();
                auto [cpu_qf, cpu_kf] = h3_qk_norm_partial_rope_pack_pair(
                    q_p, k_p, qnw_p, knw_p, cos_p, sin_p, eps);
                mx::eval(cpu_qf, cpu_kf);
                check(h3_dit_fused_hit_counts().qk_norm_partial_rope_pair == 0,
                      "h3_qk_pair_cpu_fallback_zero_hits");
                check(memcmp_equal(cpu_qs, cpu_qf) && memcmp_equal(cpu_ks, cpu_kf),
                      "h3_qk_pair_cpu_fallback_0_ulp");
            }
        }
    }

    // 4. Packed SwiGLU: raw uint16 readback, Compiled primitive check, qNaN pool reuse.
    std::vector<uint16_t> uv_bits(static_cast<size_t>(n) * 2 * ffn, 0x3f80);
    std::fill_n(uv_bits.data() + 0 * 2 * ffn, 2 * ffn, uint16_t{0x7f7f});
    std::fill_n(uv_bits.data() + 1 * 2 * ffn, 2 * ffn, uint16_t{0x8000});
    std::fill_n(uv_bits.data() + 2 * 2 * ffn, 2 * ffn, uint16_t{0x0001});
    Array uv_ext = mx::view(Array(uv_bits.data(), {n, 2 * ffn}, mx::uint16), mx::bfloat16);
    {
        Array uv_raw = mx::view(uv_ext, mx::uint16);
        mx::eval(uv_raw);
        mx::synchronize();
        check(uv_raw.data<uint16_t>()[0] == 0x7f7f &&
              uv_raw.data<uint16_t>()[2 * ffn] == 0x8000 &&
              uv_raw.data<uint16_t>()[4 * ffn] == 0x0001,
              "h3_swiglu_extremes_raw_uint16_readback_verified");

        Array ref_sw(0.0f);
        {
            ScopedEnv off("VESPERFORGE_H3_DIT_FUSED", "0");
            reset_h3_dit_fused_hit_counts();
            ref_sw = h3_packed_swiglu(uv_ext, ffn);
            check(!is_any_compiled_primitive(ref_sw), "h3_swiglu_off_switch_not_compiled");
            mx::eval(ref_sw);
            check(h3_dit_fused_hit_counts().packed_swiglu == 0, "h3_swiglu_off_switch_zero_hits");
        }
        reset_h3_dit_fused_hit_counts();
        auto pool_addrs = poison_bf16_pool({n, ffn});
        Array got_sw = h3_packed_swiglu(uv_ext, ffn);
        check(is_gpu_compiled_primitive(got_sw), "h3_packed_swiglu_uses_gpu_compiled_primitive");
        mx::eval(got_sw);
        mx::synchronize();
        const bool reused = std::find(pool_addrs.begin(), pool_addrs.end(), got_sw.data<void>()) != pool_addrs.end();
        check(reused, "h3_packed_swiglu_reuses_qnan_pool");
        check(memcmp_equal(ref_sw, got_sw), "h3_packed_swiglu_extremes_0_ulp");
        check(h3_dit_fused_hit_counts().packed_swiglu == 1, "h3_packed_swiglu_hit_count");
    }

    // 5. Non-contiguous lazy slices (stride {1, 2} for D=256 and D=5376).
    for (int d_case : {256, d}) {
        const auto base_x = synth_bf16({n, 2 * d_case}, 3020 + d_case, 0.5f);
        const auto base_d = synth_bf16({n, 2 * d_case}, 3021 + d_case, 0.5f);
        const auto nw_s = synth_norm_bf16(d_case, 3022 + d_case);
        const auto gt_s = synth_bf16({1, d_case}, 3023 + d_case, 0.2f);
        const auto bt_s = synth_bf16({1, d_case}, 3024 + d_case, 0.2f);
        const auto gi_s = synth_bf16({1, d_case}, 3025 + d_case, 0.2f);
        const auto bi_s = synth_bf16({1, d_case}, 3026 + d_case, 0.2f);
        const auto at_s = synth_bf16({1, d_case}, 3027 + d_case, 0.2f);
        const auto ai_s = synth_bf16({1, d_case}, 3028 + d_case, 0.2f);
        mx::eval(base_x, base_d, nw_s, gt_s, bt_s, gi_s, bi_s, at_s, ai_s);

        Array lazy_x = mx::slice(base_x, {0, 0}, {n, 2 * d_case}, {1, 2});
        Array lazy_d = mx::slice(base_d, {0, 0}, {n, 2 * d_case}, {1, 2});
        check(!lazy_x.is_available() && !lazy_d.is_available(), "h3_strided_slices_lazy_before_dispatch");

        reset_h3_dit_fused_hit_counts();
        Array got_rms = h3_rms_adaln_dual(lazy_x, nw_s, gt_s, bt_s, gi_s, bi_s, n_txt, eps);
        Array got_gate = h3_gated_residual_dual(lazy_x, lazy_d, at_s, ai_s, n_txt);
        mx::eval(lazy_x, lazy_d, got_rms, got_gate);
        mx::synchronize();
        check(!lazy_x.flags().row_contiguous && lazy_x.strides()[1] == 2,
              "h3_strided_slice_x_non_contiguous_stride_2");
        check(!lazy_d.flags().row_contiguous && lazy_d.strides()[1] == 2,
              "h3_strided_slice_d_non_contiguous_stride_2");
        const auto hits = h3_dit_fused_hit_counts();
        check(hits.rms_adaln == 1 && hits.gated_residual == 1, "h3_strided_slice_fused_hits");

        Array contig_x = mx::contiguous(lazy_x);
        Array contig_d = mx::contiguous(lazy_d);
        ScopedEnv off("VESPERFORGE_H3_DIT_FUSED", "0");
        Array ref_r = h3_rms_adaln_dual(contig_x, nw_s, gt_s, bt_s, gi_s, bi_s, n_txt, eps);
        Array ref_g = h3_gated_residual_dual(contig_x, contig_d, at_s, ai_s, n_txt);
        check(memcmp_equal(ref_r, got_rms), "h3_strided_rms_adaln_matches_contiguous_stock_0_ulp");
        check(memcmp_equal(ref_g, got_gate), "h3_strided_gated_residual_matches_contiguous_stock_0_ulp");
    }

    // 6. Negative guards: wide override=false, unsupported shapes (incl. {D, 1} and D=4), CPU device.
    {
        reset_h3_dit_fused_hit_counts();
        Array fallback_wide(0.0f);
        {
            ScopedWideOverride wide_off(false);
            fallback_wide = h3_rms_adaln_dual(x_ext, nw, g_txt, b_txt, g_img, b_img, n_txt, eps);
        }
        check(h3_dit_fused_hit_counts().rms_adaln == 0, "h3_wide_override_false_zero_hits");
        check(memcmp_equal(ref_rms, fallback_wide), "h3_wide_override_false_0_ulp");

        // Unsupported shapes: D=130, f32 uv, {D, 1} modulation, D=4 gated residual.
        const auto x_odd = synth_bf16({4, 130}, 3030, 0.5f);
        const auto nw_odd = synth_norm_bf16(130, 3031);
        const auto m_odd = synth_bf16({1, 130}, 3032, 0.2f);
        const auto uv_f32 = synth_f32({4, 32}, 3037, 0.5f);
        const auto x_d4 = synth_bf16({4, 4}, 3039, 0.5f);
        const auto m_d4 = synth_bf16({1, 4}, 3040, 0.2f);
        const auto x_col = synth_bf16({256, 128}, 3041, 0.5f);
        const auto nw_col = synth_norm_bf16(128, 3042);
        const auto m_col = synth_bf16({128, 1}, 3043, 0.2f);

        reset_h3_dit_fused_hit_counts();
        Array r1 = h3_rms_adaln_dual(x_odd, nw_odd, m_odd, m_odd, m_odd, m_odd, 2, eps);
        Array r2 = h3_gated_residual_dual(x_odd, x_odd, m_odd, m_odd, 2);
        Array r4 = h3_packed_swiglu(uv_f32, 16);
        Array r5 = h3_gated_residual_dual(x_d4, x_d4, m_d4, m_d4, 2);
        Array r6 = h3_rms_adaln_dual(x_col, nw_col, m_col, m_col, m_col, m_col, 128, eps);
        Array r7 = h3_gated_residual_dual(x_col, x_col, m_col, m_col, 128);
        mx::eval(r1, r2, r4, r5, r6, r7);
        const auto bad_hits = h3_dit_fused_hit_counts();
        check(bad_hits.rms_adaln == 0 && bad_hits.gated_residual == 0 &&
              bad_hits.qk_norm_partial_rope_pair == 0 && bad_hits.packed_swiglu == 0,
              "h3_unsupported_shapes_zero_hits");

        {
            ScopedEnv off("VESPERFORGE_H3_DIT_FUSED", "0");
            check(memcmp_equal(h3_rms_adaln_dual(x_odd, nw_odd, m_odd, m_odd, m_odd, m_odd, 2, eps), r1),
                  "h3_unsupported_rms_odd_0_ulp");
            check(memcmp_equal(h3_gated_residual_dual(x_odd, x_odd, m_odd, m_odd, 2), r2),
                  "h3_unsupported_gate_odd_0_ulp");
            check(memcmp_equal(h3_packed_swiglu(uv_f32, 16), r4),
                  "h3_unsupported_swiglu_f32_0_ulp");
            check(memcmp_equal(h3_gated_residual_dual(x_d4, x_d4, m_d4, m_d4, 2), r5),
                  "h3_unsupported_gate_d4_0_ulp");
            check(memcmp_equal(h3_rms_adaln_dual(x_col, nw_col, m_col, m_col, m_col, m_col, 128, eps), r6),
                  "h3_unsupported_rms_col_mod_0_ulp");
            check(memcmp_equal(h3_gated_residual_dual(x_col, x_col, m_col, m_col, 128), r7),
                  "h3_unsupported_gate_col_mod_0_ulp");
        }

        // CPU device guard: ops zero hits, not compiled, and 0-ULP vs FUSED=0 on CPU.
        {
            ScopedDevice cpu_guard(mx::Device::cpu);
            Array cpu_ref_rms(0.0f);
            Array cpu_ref_gate(0.0f);
            Array cpu_ref_sw(0.0f);
            {
                ScopedEnv off("VESPERFORGE_H3_DIT_FUSED", "0");
                cpu_ref_rms = h3_rms_adaln_dual(x_ext, nw, g_txt, b_txt, g_img, b_img, n_txt, eps);
                cpu_ref_gate = h3_gated_residual_dual(x_ext, delta_ext, a_txt, a_img, n_txt);
                cpu_ref_sw = h3_packed_swiglu(uv_ext, ffn);
                mx::eval(cpu_ref_rms, cpu_ref_gate, cpu_ref_sw);
            }
            reset_h3_dit_fused_hit_counts();
            Array c1 = h3_rms_adaln_dual(x_ext, nw, g_txt, b_txt, g_img, b_img, n_txt, eps);
            Array c2 = h3_gated_residual_dual(x_ext, delta_ext, a_txt, a_img, n_txt);
            Array c4 = h3_packed_swiglu(uv_ext, ffn);
            check(!is_any_compiled_primitive(c4), "h3_cpu_swiglu_not_compiled");
            mx::eval(c1, c2, c4);
            const auto cpu_hits = h3_dit_fused_hit_counts();
            check(cpu_hits.rms_adaln == 0 && cpu_hits.gated_residual == 0 &&
                  cpu_hits.qk_norm_partial_rope_pair == 0 && cpu_hits.packed_swiglu == 0,
                  "h3_cpu_device_zero_hits");
            check(memcmp_equal(cpu_ref_rms, c1), "h3_cpu_rms_adaln_0_ulp");
            check(memcmp_equal(cpu_ref_gate, c2), "h3_cpu_gated_residual_0_ulp");
            check(memcmp_equal(cpu_ref_sw, c4), "h3_cpu_packed_swiglu_0_ulp");
        }
    }

    // 7. Full h3_dit_forward_step fused vs VESPERFORGE_H3_DIT_FUSED=0 0-ULP and hit count check.
    {
        const H3DitConfig tiny{
            .num_layers = 2,
            .num_refiner_layers = 1,
            .hidden_size = 128,
            .num_heads = 2,
            .head_dim = 128,
            .ffn_size = 256,
            .text_dim = 64,
            .latent_channels = 24,
            .patch_size = 2,
            .time_freq_dim = 32,
            .time_hidden_dim = 64,
            .time_embed_dim = 64,
            .num_pdd_heads = 6,
            .rms_eps = 1e-5f,
            .rope_theta = 10000.0,
            .rope_axes_freqs = 16,
        };
        Weights w = build_tiny_dit_weights(tiny);
        const auto prompt = synth_bf16({5, tiny.text_dim}, 9101, 0.2f);
        const auto latent = synth_f32({1, tiny.latent_channels, 4, 6}, 9102, 1.0f);
        const auto refined = run_h3_token_refiner(w, prompt, tiny);
        const auto rope = build_h3_mm_rope(5, 4, 6, tiny);
        const auto adaln = precompute_h3_adaln(w, {0.25f}, tiny, true);

        reset_h3_dit_fused_hit_counts();
        const auto v_fused = h3_dit_forward_step(w, latent, refined, rope, 0.25f, 0.25f, 1, &adaln, tiny);
        mx::eval(v_fused);
        const auto step_hits = h3_dit_fused_hit_counts();
        check(step_hits.rms_adaln == 1 && step_hits.gated_residual == 1 &&
              step_hits.gated_residual_rms_adaln == 3 &&
              step_hits.qk_norm_partial_rope_pair == 2 &&
              step_hits.packed_swiglu == 2,
              "h3_dit_forward_step_exact_fused_hit_counts");

        Array v_stock(0.0f);
        {
            ScopedEnv off("VESPERFORGE_H3_DIT_FUSED", "0");
            reset_h3_dit_fused_hit_counts();
            v_stock = h3_dit_forward_step(w, latent, refined, rope, 0.25f, 0.25f, 1, &adaln, tiny);
            mx::eval(v_stock);
            const auto off_hits = h3_dit_fused_hit_counts();
            check(off_hits.rms_adaln == 0 && off_hits.gated_residual == 0 &&
                  off_hits.gated_residual_rms_adaln == 0 &&
                  off_hits.qk_norm_partial_rope_pair == 0 &&
                  off_hits.packed_swiglu == 0,
                  "h3_dit_forward_step_off_switch_zero_hits");
        }
        check(memcmp_equal(v_stock, v_fused), "h3_dit_forward_step_fused_matches_stock_at_0_ulp");
    }

    // 7. Fused gated_residual_rms_adaln_dual 0-ULP, wide row, negative-zero, and negative guards.
    {
        for (int d : {256, 5376}) {
            const int n = 12;
            const int n_txt = 5;
            const auto x = synth_bf16({n, d}, 9201 + d, 0.75f);
            const auto delta = synth_bf16({n, d}, 9202 + d, 0.75f);
            const auto a_txt = synth_bf16({1, d}, 9203 + d, 0.5f);
            const auto a_img = synth_bf16({1, d}, 9204 + d, 0.5f);
            const auto nw = mx::astype(mx::abs(synth_f32({d}, 9205 + d, 1.0f)) + Array(0.1f, mx::float32), mx::bfloat16);
            const auto g_txt = synth_bf16({1, d}, 9206 + d, 0.5f);
            const auto b_txt = synth_bf16({1, d}, 9207 + d, 0.5f);
            const auto g_img = synth_bf16({1, d}, 9208 + d, 0.5f);
            const auto b_img = synth_bf16({1, d}, 9209 + d, 0.5f);
            mx::eval(x, delta, a_txt, a_img, nw, g_txt, b_txt, g_img, b_img);

            Array xf(0.0f), hf(0.0f), xs(0.0f), hs(0.0f);
            {
                ScopedEnv on("VESPERFORGE_H3_DIT_FUSED", "1");
                reset_h3_dit_fused_hit_counts();
                std::tie(xf, hf) = h3_gated_residual_rms_adaln_dual(
                    x, delta, a_txt, a_img, nw, g_txt, b_txt, g_img, b_img, n_txt, 1e-5f);
                check(h3_dit_fused_hit_counts().gated_residual_rms_adaln == 1,
                      "h3_gated_residual_rms_adaln_hit_count");
            }
            {
                ScopedEnv off("VESPERFORGE_H3_DIT_FUSED", "0");
                reset_h3_dit_fused_hit_counts();
                std::tie(xs, hs) = h3_gated_residual_rms_adaln_dual(
                    x, delta, a_txt, a_img, nw, g_txt, b_txt, g_img, b_img, n_txt, 1e-5f);
                check(h3_dit_fused_hit_counts().gated_residual_rms_adaln == 0,
                      "h3_gated_residual_rms_adaln_off_zero_hits");
            }
            check(memcmp_equal(xf, xs) && memcmp_equal(hf, hs),
                  "h3_gated_residual_rms_adaln_0ulp");
        }

        // Negative-zero input with positive weights and negative-zero bias so both xf and hf preserve 0x8000.
        {
            const int n = 8, d = 5376;
            std::vector<uint16_t> n0_raw(static_cast<size_t>(n * d), 0x8000u);
            std::vector<uint16_t> bn0_raw(static_cast<size_t>(d), 0x8000u);
            auto xn0 = mx::view(Array(n0_raw.data(), {n, d}, mx::uint16), mx::bfloat16);
            auto dn0 = mx::view(Array(n0_raw.data(), {n, d}, mx::uint16), mx::bfloat16);
            auto ones_a = mx::ones({1, d}, mx::bfloat16);
            auto pos_w = mx::full({d}, 1.5f, mx::bfloat16);
            auto zeros_g = mx::zeros({1, d}, mx::bfloat16);
            auto neg0_b = mx::view(Array(bn0_raw.data(), {1, d}, mx::uint16), mx::bfloat16);
            mx::eval(xn0, dn0, ones_a, pos_w, zeros_g, neg0_b);
            Array xf(0.0f), hf(0.0f), xs(0.0f), hs(0.0f);
            {
                ScopedEnv on("VESPERFORGE_H3_DIT_FUSED", "1");
                reset_h3_dit_fused_hit_counts();
                std::tie(xf, hf) = h3_gated_residual_rms_adaln_dual(
                    xn0, dn0, ones_a, ones_a, pos_w, zeros_g, neg0_b, zeros_g, neg0_b, 4, 1e-5f);
                check(h3_dit_fused_hit_counts().gated_residual_rms_adaln == 1,
                      "h3_gated_residual_rms_adaln_neg0_hit");
            }
            {
                ScopedEnv off("VESPERFORGE_H3_DIT_FUSED", "0");
                std::tie(xs, hs) = h3_gated_residual_rms_adaln_dual(
                    xn0, dn0, ones_a, ones_a, pos_w, zeros_g, neg0_b, zeros_g, neg0_b, 4, 1e-5f);
            }
            auto has_neg0 = [](const Array& a) {
                auto ac = mx::contiguous(mx::view(a, mx::uint16));
                mx::eval(ac);
                mx::synchronize();
                const auto* p = ac.data<uint16_t>();
                for (size_t i = 0; i < ac.size(); ++i) {
                    if (p[i] == 0x8000u) return true;
                }
                return false;
            };
            check(memcmp_equal(xf, xs) && memcmp_equal(hf, hs) && has_neg0(xf) && has_neg0(hf),
                  "h3_gated_residual_rms_adaln_neg0_0ulp");
        }

        // Negative cases inside env=1: lazy non-contiguous view, strided slice, and wide override false.
        {
            ScopedEnv on("VESPERFORGE_H3_DIT_FUSED", "1");
            const auto xt = mx::transpose(synth_bf16({256, 8}, 9301, 0.5f), {1, 0});
            const auto dt = synth_bf16({8, 256}, 9302, 0.5f);
            const auto mv = synth_bf16({1, 256}, 9303, 0.5f);
            const auto nw = mx::ones({256}, mx::bfloat16);
            reset_h3_dit_fused_hit_counts();
            auto [ox, oh] = h3_gated_residual_rms_adaln_dual(
                xt, dt, mv, mv, nw, mv, mv, mv, mv, 4, 1e-5f);
            mx::eval(ox, oh);
            check(h3_dit_fused_hit_counts().gated_residual_rms_adaln == 0,
                  "h3_gated_residual_rms_adaln_lazy_nc_zero_hits");

            const auto xw = synth_bf16({4, 5376}, 9304, 0.5f);
            const auto dw = synth_bf16({4, 5376}, 9305, 0.5f);
            const auto mw = synth_bf16({1, 5376}, 9306, 0.5f);
            const auto nww = mx::ones({5376}, mx::bfloat16);
            set_h3_rms_adaln_wide_qualified_override_for_test(false);
            reset_h3_dit_fused_hit_counts();
            auto [ox2, oh2] = h3_gated_residual_rms_adaln_dual(
                xw, dw, mw, mw, nww, mw, mw, mw, mw, 2, 1e-5f);
            mx::eval(ox2, oh2);
            set_h3_rms_adaln_wide_qualified_override_for_test(std::nullopt);
            check(h3_dit_fused_hit_counts().gated_residual_rms_adaln == 0,
                  "h3_gated_residual_rms_adaln_wide_override_zero_hits");

            Array rx1(0.0f), rh1(0.0f), rx2(0.0f), rh2(0.0f);
            {
                ScopedEnv off("VESPERFORGE_H3_DIT_FUSED", "0");
                std::tie(rx1, rh1) = h3_gated_residual_rms_adaln_dual(
                    xt, dt, mv, mv, nw, mv, mv, mv, mv, 4, 1e-5f);
                std::tie(rx2, rh2) = h3_gated_residual_rms_adaln_dual(
                    xw, dw, mw, mw, nww, mw, mw, mw, mw, 2, 1e-5f);
            }
            check(memcmp_equal(ox, rx1) && memcmp_equal(oh, rh1) &&
                  memcmp_equal(ox2, rx2) && memcmp_equal(oh2, rh2),
                  "h3_gated_residual_rms_adaln_negative_parity");

            // Lazy step=2 Slice modulation vector: contiguous control hits +1, strided slice hits +0 and matches stock.
            const auto xs_in = synth_bf16({8, 256}, 9307, 0.5f);
            const auto ds_in = synth_bf16({8, 256}, 9308, 0.5f);
            const auto nws = mx::ones({256}, mx::bfloat16);
            const auto mv_ok = synth_bf16({1, 256}, 9309, 0.5f);
            const auto mv_wide = synth_bf16({1, 512}, 9310, 0.5f);
            mx::eval(xs_in, ds_in, nws, mv_ok, mv_wide);
            const auto mv_step2 = mx::slice(mv_wide, {0, 0}, {1, 512}, {1, 2});

            reset_h3_dit_fused_hit_counts();
            auto [cx_ok, ch_ok] = h3_gated_residual_rms_adaln_dual(
                xs_in, ds_in, mv_ok, mv_ok, nws, mv_ok, mv_ok, mv_ok, mv_ok, 4, 1e-5f);
            mx::eval(cx_ok, ch_ok);
            check(h3_dit_fused_hit_counts().gated_residual_rms_adaln == 1,
                  "h3_gated_residual_rms_adaln_step2_control_hit");

            reset_h3_dit_fused_hit_counts();
            auto [sx_f, sh_f] = h3_gated_residual_rms_adaln_dual(
                xs_in, ds_in, mv_step2, mv_ok, nws, mv_ok, mv_ok, mv_ok, mv_ok, 4, 1e-5f);
            mx::eval(sx_f, sh_f);
            check(h3_dit_fused_hit_counts().gated_residual_rms_adaln == 0,
                  "h3_gated_residual_rms_adaln_step2_slice_zero_hits");

            Array sx_s(0.0f), sh_s(0.0f);
            {
                ScopedEnv off("VESPERFORGE_H3_DIT_FUSED", "0");
                std::tie(sx_s, sh_s) = h3_gated_residual_rms_adaln_dual(
                    xs_in, ds_in, mv_step2, mv_ok, nws, mv_ok, mv_ok, mv_ok, mv_ok, 4, 1e-5f);
            }
            check(memcmp_equal(sx_f, sx_s) && memcmp_equal(sh_f, sh_s),
                  "h3_gated_residual_rms_adaln_step2_slice_parity");
        }
    }
}

void test_adaln_cache_parity_invalidation_and_benchmark() {
    const H3DitConfig cfg{
        .num_layers = 50,
        .num_refiner_layers = 1,
        .hidden_size = 128,
        .num_heads = 2,
        .head_dim = 128,
        .ffn_size = 256,
        .text_dim = 64,
        .latent_channels = 24,
        .patch_size = 2,
        .time_freq_dim = 32,
        .time_hidden_dim = 64,
        .time_embed_dim = 64,
        .num_pdd_heads = 6,
        .rms_eps = 1e-5f,
        .rope_theta = 10000.0,
        .rope_axes_freqs = 16,
    };

    const auto tmp_root = std::filesystem::temp_directory_path() /
        ("vf_h3_adaln_cache_test_" + std::to_string(::getpid()));
    std::error_code ec;
    std::filesystem::remove_all(tmp_root, ec);
    std::filesystem::create_directories(tmp_root);
    struct DirCleanup {
        std::filesystem::path dir;
        ~DirCleanup() {
            std::error_code cleanup_ec;
            std::filesystem::remove_all(dir, cleanup_ec);
        }
    } cleanup{tmp_root};

    const auto dit_path = tmp_root / "dit.safetensors";
    const auto cache_dir = tmp_root / "adaln_cache";
    {
        Weights synth = build_tiny_dit_weights(cfg);
        std::vector<Array> to_eval;
        to_eval.reserve(synth.tensors.size());
        for (const auto& [name, arr] : synth.tensors) {
            (void)name;
            to_eval.push_back(arr);
        }
        mx::eval(to_eval);
        mx::synchronize();
        mx::save_safetensors(dit_path.string(), synth.tensors);
    }

    const std::vector<float> unique_ts = {
        0.0f, 0.032476306f, 0.112451494f, 0.25f, 0.467226088f, 0.767991126f
    };
    const auto prompt = synth_bf16({4, cfg.text_dim}, 9401, 0.2f);
    const auto latent = synth_f32({1, cfg.latent_channels, 4, 4}, 9402, 1.0f);
    const auto rope = build_h3_mm_rope(4, 4, 4, cfg);
    mx::eval(prompt, latent, rope.cos, rope.sin);

    std::array<uint8_t, 32> digest{};
    for (size_t i = 0; i < digest.size(); ++i) {
        digest[i] = static_cast<uint8_t>(0x30u + i);
    }
    const auto key = make_h3_adaln_cache_key(digest, unique_ts, cfg);

    auto tables_memcmp_equal = [](const H3AdalnTable& a, const H3AdalnTable& b) {
        if (a.timesteps.size() != b.timesteps.size() || a.blocks.size() != b.blocks.size()) {
            return false;
        }
        for (size_t i = 0; i < a.timesteps.size(); ++i) {
            uint32_t ba = 0, bb = 0;
            std::memcpy(&ba, &a.timesteps[i], sizeof(uint32_t));
            std::memcpy(&bb, &b.timesteps[i], sizeof(uint32_t));
            if (ba != bb) return false;
        }
        for (size_t i = 0; i < a.blocks.size(); ++i) {
            if (!memcmp_equal(a.blocks[i], b.blocks[i])) return false;
        }
        return memcmp_equal(a.norm_out, b.norm_out);
    };

    ScopedEnv cache_on("VESPERFORGE_H3_ADALN_CACHE", "1");
    clear_h3_adaln_memory_cache();
    reset_h3_adaln_cache_stats();

    // 1. Cold miss: compute table, store to disk + memory cache, record reference output.
    using Clock = std::chrono::steady_clock;
    const auto t_cold0 = Clock::now();
    check(!try_load_h3_adaln_cached(key, cache_dir).has_value(), "adaln_cache_cold_miss");
    Weights w_cold = load_h3_dit_weights(dit_path, true, cfg.num_layers);
    const H3AdalnTable ref_table = precompute_h3_adaln(w_cold, unique_ts, cfg, true);
    check(store_h3_adaln_cached(key, ref_table, cache_dir), "adaln_cache_store_ok");
    const double cold_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_cold0).count();
    const auto cold_stats = h3_adaln_cache_stats();
    // 50 blocks * (weight + bias) + norm_out.linear (weight + bias) + time_embedder (4 tensors) = 106.
    check(cold_stats.misses == 1 && cold_stats.disk_writes == 1 &&
          cold_stats.adaln_tensors_loaded == 106 && cold_stats.adaln_tensors_skipped == 0 &&
          cold_stats.adaln_bytes_loaded > 0 && cold_stats.adaln_bytes_skipped == 0,
          "adaln_cache_cold_stats");
    const auto refined_cold = run_h3_token_refiner(w_cold, prompt, cfg);
    const auto v_ref = h3_dit_forward_step(w_cold, latent, refined_cold, rope, unique_ts[3], unique_ts[3], 3, &ref_table, cfg);
    mx::eval(v_ref);

    // 2. In-process memory cache hit: skips all 51 adaln projection layers (106 tensors), 0-ULP parity.
    reset_h3_adaln_cache_stats();
    const auto t_mem0 = Clock::now();
    auto mem_hit = try_load_h3_adaln_cached(key, cache_dir);
    check(mem_hit.has_value(), "adaln_cache_memory_hit");
    Weights w_mem = load_h3_dit_weights(dit_path, false, cfg.num_layers);
    const double mem_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_mem0).count();
    const auto mem_stats = h3_adaln_cache_stats();
    check(mem_stats.memory_hits == 1 && mem_stats.disk_hits == 0 &&
          mem_stats.adaln_tensors_loaded == 0 && mem_stats.adaln_tensors_skipped == 106 &&
          mem_stats.adaln_bytes_loaded == 0 && mem_stats.adaln_bytes_skipped == cold_stats.adaln_bytes_loaded,
          "adaln_cache_memory_hit_skips_all_adaln_weights");
    check(!w_mem.has("transformer_blocks.0.adaln_proj.linear.weight") &&
          !w_mem.has("transformer_blocks.49.adaln_proj.linear.weight") &&
          !w_mem.has("norm_out.linear.weight") &&
          !w_mem.has("time_embedder.linear_1.weight") &&
          w_mem.has("norm_out.norm.weight"),
          "adaln_cache_skipped_weight_keys_verified");
    if (mem_hit.has_value()) {
        check(tables_memcmp_equal(ref_table, *mem_hit), "adaln_cache_memory_table_memcmp_zero");
        const auto refined_mem = run_h3_token_refiner(w_mem, prompt, cfg);
        const auto v_mem = h3_dit_forward_step(w_mem, latent, refined_mem, rope, unique_ts[3], unique_ts[3], 3, &*mem_hit, cfg);
        mx::eval(v_mem);
        check(memcmp_equal(v_ref, v_mem), "adaln_cache_memory_forward_memcmp_zero");
    }

    // 3. Cross-process disk cache hit (after clearing memory cache): skips all 51 layers, 0-ULP parity.
    clear_h3_adaln_memory_cache();
    reset_h3_adaln_cache_stats();
    const auto t_disk0 = Clock::now();
    auto disk_hit = try_load_h3_adaln_cached(key, cache_dir);
    check(disk_hit.has_value(), "adaln_cache_disk_hit");
    Weights w_disk = load_h3_dit_weights(dit_path, false, cfg.num_layers);
    const double disk_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_disk0).count();
    const auto disk_stats = h3_adaln_cache_stats();
    check(disk_stats.memory_hits == 0 && disk_stats.disk_hits == 1 &&
          disk_stats.adaln_tensors_loaded == 0 && disk_stats.adaln_tensors_skipped == 106 &&
          disk_stats.adaln_bytes_loaded == 0 && disk_stats.adaln_bytes_skipped == cold_stats.adaln_bytes_loaded,
          "adaln_cache_disk_hit_skips_all_adaln_weights");
    if (disk_hit.has_value()) {
        check(tables_memcmp_equal(ref_table, *disk_hit), "adaln_cache_disk_table_memcmp_zero");
        const auto refined_disk = run_h3_token_refiner(w_disk, prompt, cfg);
        const auto v_disk = h3_dit_forward_step(w_disk, latent, refined_disk, rope, unique_ts[3], unique_ts[3], 3, &*disk_hit, cfg);
        mx::eval(v_disk);
        check(memcmp_equal(v_ref, v_disk), "adaln_cache_disk_forward_memcmp_zero");
    }

    // 4. Timestep 1-ULP perturbation misses both memory and disk cache, and store rejects mismatched table.
    {
        auto perturbed_ts = unique_ts;
        perturbed_ts[1] = std::nextafter(perturbed_ts[1], 1.0f);
        const auto bad_ts_key = make_h3_adaln_cache_key(digest, perturbed_ts, cfg);
        reset_h3_adaln_cache_stats();
        check(!try_load_h3_adaln_cached(bad_ts_key, cache_dir).has_value() &&
              h3_adaln_cache_stats().misses == 1,
              "adaln_cache_1ulp_timestep_change_misses");
        check(!store_h3_adaln_cached(bad_ts_key, ref_table, cache_dir),
              "adaln_cache_store_rejects_mismatched_timestep_bits");
    }

    // 5. Weight digest 1-bit change misses both memory and disk cache.
    {
        auto other_digest = digest;
        other_digest[0] ^= 0x01u;
        const auto bad_digest_key = make_h3_adaln_cache_key(other_digest, unique_ts, cfg);
        reset_h3_adaln_cache_stats();
        check(!try_load_h3_adaln_cached(bad_digest_key, cache_dir).has_value() &&
              h3_adaln_cache_stats().misses == 1,
              "adaln_cache_weight_digest_change_misses");
    }

    // 6. Corrupt / truncated / version-mismatched disk file safely rejects, falls back, and overwrites.
    const auto cache_file = h3_adaln_cache_file_path(cache_dir, key);
    {
        // 6a. Truncate file by 17 bytes.
        const auto orig_size = std::filesystem::file_size(cache_file);
        std::filesystem::resize_file(cache_file, orig_size - 17);
        clear_h3_adaln_memory_cache();
        reset_h3_adaln_cache_stats();
        check(!try_load_h3_adaln_cached(key, cache_dir).has_value() &&
              h3_adaln_cache_stats().disk_rejects == 1,
              "adaln_cache_truncated_file_rejected");
        // Re-store atomically overwrites the truncated file.
        check(store_h3_adaln_cached(key, ref_table, cache_dir), "adaln_cache_overwrite_after_truncate");
        clear_h3_adaln_memory_cache();
        auto repaired = try_load_h3_adaln_cached(key, cache_dir);
        check(repaired.has_value(), "adaln_cache_repaired_after_truncate_loaded");
        if (repaired.has_value()) {
            check(tables_memcmp_equal(ref_table, *repaired),
                  "adaln_cache_repaired_after_truncate_memcmp_zero");
        }

        // 6b. Flip 1 bit inside payload.
        {
            std::fstream f(cache_file, std::ios::in | std::ios::out | std::ios::binary);
            f.seekg(128);
            char b = 0;
            f.read(&b, 1);
            b ^= 0x04;
            f.seekp(128);
            f.write(&b, 1);
        }
        clear_h3_adaln_memory_cache();
        reset_h3_adaln_cache_stats();
        check(!try_load_h3_adaln_cached(key, cache_dir).has_value() &&
              h3_adaln_cache_stats().disk_rejects == 1,
              "adaln_cache_corrupt_payload_rejected");

        // 6c. Bump format version in header.
        check(store_h3_adaln_cached(key, ref_table, cache_dir), "adaln_cache_restore_before_version_test");
        {
            std::fstream f(cache_file, std::ios::in | std::ios::out | std::ios::binary);
            f.seekp(8);
            const char bad_ver[4] = {99, 0, 0, 0};
            f.write(bad_ver, 4);
        }
        clear_h3_adaln_memory_cache();
        reset_h3_adaln_cache_stats();
        check(!try_load_h3_adaln_cached(key, cache_dir).has_value() &&
              h3_adaln_cache_stats().disk_rejects == 1,
              "adaln_cache_bad_version_rejected");
        check(store_h3_adaln_cached(key, ref_table, cache_dir), "adaln_cache_restore_after_version_test");
    }

    // 7. VESPERFORGE_H3_ADALN_CACHE=0 disables both memory and disk cache.
    {
        ScopedEnv cache_off("VESPERFORGE_H3_ADALN_CACHE", "0");
        reset_h3_adaln_cache_stats();
        check(!h3_adaln_cache_enabled(), "adaln_cache_env_zero_disabled");
        check(!try_load_h3_adaln_cached(key, cache_dir).has_value(), "adaln_cache_env_zero_skips_lookup");
        check(!store_h3_adaln_cached(key, ref_table, cache_dir), "adaln_cache_env_zero_skips_store");
        const auto off_stats = h3_adaln_cache_stats();
        check(off_stats.memory_hits == 0 && off_stats.disk_hits == 0 &&
              off_stats.misses == 0 && off_stats.disk_writes == 0,
              "adaln_cache_env_zero_no_cache_activity");
    }

    clear_h3_adaln_memory_cache();
    std::printf("BENCH h3_adaln_cache_synthetic(50L,D=128,U=6): cold=%.2fms (loaded=%llu B) "
                "disk_hit=%.2fms (skipped=%llu B) mem_hit=%.2fms (skipped=%llu B)\n",
                cold_ms,
                static_cast<unsigned long long>(cold_stats.adaln_bytes_loaded),
                disk_ms,
                static_cast<unsigned long long>(disk_stats.adaln_bytes_skipped),
                mem_ms,
                static_cast<unsigned long long>(mem_stats.adaln_bytes_skipped));
}

Array make_u8_tensor(std::string_view text) {
    std::vector<uint8_t> bytes(text.begin(), text.end());
    return Array(bytes.data(), {static_cast<int>(bytes.size())}, mx::uint8);
}

void encode_convrot_layer(std::unordered_map<std::string, Array>& dst,
                          const std::string& prefix,
                          const Array& bf16_w,
                          Array& deq_ref_out) {
    const Array w_f32 = mx::astype(bf16_w, mx::float32);
    const Array w_rot = vf::image_proj::apply_conference_h256(w_f32);
    const Array row_max = mx::max(mx::abs(w_rot), -1, true);
    const Array scale = mx::maximum(row_max / Array(127.0f), Array(1e-8f));
    const Array w_i8 = mx::astype(
        mx::clip(mx::round(w_rot / scale), Array(-127.0f), Array(127.0f)),
        mx::int8);
    const Array w_deq_rot = mx::astype(w_i8, mx::float32) * scale;
    deq_ref_out = mx::astype(vf::image_proj::apply_conference_h256(w_deq_rot), mx::bfloat16);
    mx::eval(w_i8, scale, deq_ref_out);
    dst.emplace(prefix + ".weight", w_i8);
    dst.emplace(prefix + ".weight_scale", mx::reshape(scale, {bf16_w.shape(0), 1}));
    dst.emplace(prefix + ".comfy_quant",
                make_u8_tensor(R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256})"));
}

void encode_nvfp4_layer(std::unordered_map<std::string, Array>& dst,
                        const std::string& prefix,
                        const Array& bf16_w,
                        Array& deq_ref_out) {
    const int n = bf16_w.shape(0);
    const int k = bf16_w.shape(1);
    const int k_blocks = k / 16;
    const int n_pad = ((n + 127) / 128) * 128;
    const int k_pad = ((k_blocks + 3) / 4) * 4;
    const int n_cb = k_pad / 4;
    const Array w_f32 = mx::contiguous(mx::astype(bf16_w, mx::float32));
    mx::eval(w_f32);
    const float* wf = w_f32.data<float>();
    const float s2 = 0.0025f;

    std::vector<uint8_t> packed(static_cast<size_t>(n) * static_cast<size_t>(k / 2), 0u);
    std::vector<uint8_t> logical_s(static_cast<size_t>(n) * static_cast<size_t>(k_blocks), 0u);
    std::vector<float> ref(static_cast<size_t>(n) * static_cast<size_t>(k), 0.0f);
    for (int r = 0; r < n; ++r) {
        for (int kb = 0; kb < k_blocks; ++kb) {
            float amax = 0.0f;
            for (int j = 0; j < 16; ++j) {
                amax = std::fmax(amax, std::fabs(wf[static_cast<size_t>(r) * k + kb * 16 + j]));
            }
            uint8_t sb = 0u;
            float s_f32 = 0.0f;
            if (amax > 0.0f) {
                const float target = std::fmin(amax / (6.0f * s2), 448.0f);
                sb = vf::metal41::encode_fp8_e4m3fn(target);
                if (sb == 0u) sb = 1u;
                if (sb > 0x7Eu) sb = 0x7Eu;
                s_f32 = vf::metal41::decode_fp8_e4m3fn(sb);
            }
            logical_s[static_cast<size_t>(r) * k_blocks + kb] = sb;
            const float inv = (s_f32 > 0.0f) ? (1.0f / (s_f32 * s2)) : 0.0f;
            for (int j = 0; j < 16; j += 2) {
                const size_t i0 = static_cast<size_t>(r) * k + kb * 16 + j;
                const uint8_t n0 = (s_f32 > 0.0f) ? vf::metal41::encode_fp4_e2m1fn(wf[i0] * inv) : 0u;
                const uint8_t n1 = (s_f32 > 0.0f) ? vf::metal41::encode_fp4_e2m1fn(wf[i0 + 1] * inv) : 0u;
                packed[static_cast<size_t>(r) * (k / 2) + kb * 8 + j / 2] =
                    static_cast<uint8_t>(((n0 & 0x0Fu) << 4) | (n1 & 0x0Fu));
                ref[i0] = vf::metal41::decode_fp4_e2m1fn(n0) * s_f32 * s2;
                ref[i0 + 1] = vf::metal41::decode_fp4_e2m1fn(n1) * s_f32 * s2;
            }
        }
    }
    std::vector<uint8_t> blocked(static_cast<size_t>(n_pad) * static_cast<size_t>(k_pad), 0u);
    for (int r = 0; r < n; ++r) {
        const int rb = r / 128;
        const int g4 = (r % 128) / 32;
        const int lane32 = r % 32;
        for (int c = 0; c < k_blocks; ++c) {
            const int cb = c / 4;
            const int k4 = c % 4;
            const size_t idx = (((static_cast<size_t>(rb) * n_cb + cb) * 32u + lane32) * 4u + g4) * 4u + k4;
            blocked[idx] = logical_s[static_cast<size_t>(r) * k_blocks + c];
        }
    }
    dst.emplace(prefix + ".weight", Array(packed.data(), {n, k / 2}, mx::uint8));
    dst.emplace(prefix + ".weight_scale", Array(blocked.data(), {n_pad, k_pad}, mx::uint8));
    dst.emplace(prefix + ".weight_scale_2", Array(s2, mx::float32));
    dst.emplace(prefix + ".comfy_quant",
                make_u8_tensor(R"({"format":"nvfp4","full_precision_matrix_mult":true})"));
    deq_ref_out = mx::astype(Array(ref.data(), {n, k}, mx::float32), mx::bfloat16);
}

float cosine_sim_f32(const Array& a, const Array& b) {
    const Array af = mx::reshape(mx::astype(a, mx::float32), {-1});
    const Array bf = mx::reshape(mx::astype(b, mx::float32), {-1});
    const float dot = mx::sum(af * bf).item<float>();
    const float na = std::sqrt(mx::sum(af * af).item<float>());
    const float nb = std::sqrt(mx::sum(bf * bf).item<float>());
    return (na > 0.0f && nb > 0.0f) ? (dot / (na * nb)) : 0.0f;
}

void test_comfy_pruned_bf16_zero_ulp_and_quantized() {
    const H3DitConfig cfg{
        .num_layers = 2,
        .num_refiner_layers = 2,
        .hidden_size = 256,
        .num_heads = 2,
        .head_dim = 128,
        .ffn_size = 512,
        .text_dim = 256,
        .latent_channels = 24,
        .patch_size = 2,
        .time_freq_dim = 32,
        .time_hidden_dim = 64,
        .time_embed_dim = 64,
        .num_pdd_heads = 6,
        .rms_eps = 1e-5f,
        .rope_theta = 10000.0,
        .rope_axes_freqs = 16,
    };

    const int d = cfg.hidden_size;
    const int inner = cfg.num_heads * cfg.head_dim;
    const int patch_dim = cfg.latent_channels * cfg.patch_size * cfg.patch_size;
    uint32_t seed = 41000;

    // Build paired Diffusers and Comfy pruned BF16 weight maps with identical math.
    Weights w_diff;
    std::unordered_map<std::string, Array> comfy_bf16_map;
    std::unordered_map<std::string, Array> comfy_i8_map;
    std::unordered_map<std::string, Array> comfy_fp4_map;
    Weights w_i8_ref;
    Weights w_fp4_ref;

    auto put_common = [&](const std::string& comfy_k, const std::string& diff_k, const Array& arr) {
        w_diff.tensors.emplace(diff_k, arr);
        comfy_bf16_map.emplace(comfy_k, arr);
        comfy_i8_map.emplace(comfy_k, arr);
        comfy_fp4_map.emplace(comfy_k, arr);
        w_i8_ref.tensors.emplace(comfy_k, arr);
        w_fp4_ref.tensors.emplace(comfy_k, arr);
    };

    auto put_linear = [&](const std::string& comfy_p, const Array& wt) {
        comfy_bf16_map.emplace(comfy_p + ".weight", wt);
        comfy_bf16_map.emplace(comfy_p + ".input_scale", Array(1.0f, mx::float32));
        Array i8_deq(0.0f);
        encode_convrot_layer(comfy_i8_map, comfy_p, wt, i8_deq);
        comfy_i8_map.emplace(comfy_p + ".input_scale", Array(1.0f, mx::float32));
        w_i8_ref.tensors.emplace(comfy_p + ".weight", i8_deq);
        Array fp4_deq(0.0f);
        encode_nvfp4_layer(comfy_fp4_map, comfy_p, wt, fp4_deq);
        comfy_fp4_map.emplace(comfy_p + ".input_scale", Array(1.0f, mx::float32));
        w_fp4_ref.tensors.emplace(comfy_p + ".weight", fp4_deq);
    };

    // Patch input projection (FP32).
    put_common("video_patch_proj.weight", "proj_in.weight", synth_f32({d, patch_dim}, seed++));
    put_common("video_patch_proj.bias", "proj_in.bias", synth_f32({d}, seed++, 0.01f));

    // Condition projection (BF16 / quantized).
    {
        const Array cw = synth_bf16({d, cfg.text_dim}, seed++);
        const Array cb = synth_bf16({d}, seed++, 0.01f);
        w_diff.tensors.emplace("context_embedder.weight", cw);
        put_linear("condition_proj", cw);
        put_common("condition_proj.bias", "context_embedder.bias", cb);
    }

    // TokenRefiner blocks + final_norm.
    auto build_block_pair = [&](const std::string& comfy_blk, const std::string& diff_blk, bool is_trunk) {
        put_common(comfy_blk + ".norm1.weight", diff_blk + ".norm1.weight", synth_norm_bf16(d, seed++));
        const Array wq = synth_bf16({inner, d}, seed++);
        const Array wk = synth_bf16({inner, d}, seed++);
        const Array wv = synth_bf16({inner, d}, seed++);
        const Array wqkv = mx::concatenate({wq, wk, wv}, 0);
        w_diff.tensors.emplace(diff_blk + ".attn.to_q.weight", wq);
        w_diff.tensors.emplace(diff_blk + ".attn.to_k.weight", wk);
        w_diff.tensors.emplace(diff_blk + ".attn.to_v.weight", wv);
        put_linear(comfy_blk + ".attn.qkv_proj", wqkv);
        put_common(comfy_blk + ".attn.q_norm.weight", diff_blk + ".attn.norm_q.weight", synth_norm_bf16(cfg.head_dim, seed++));
        put_common(comfy_blk + ".attn.k_norm.weight", diff_blk + ".attn.norm_k.weight", synth_norm_bf16(cfg.head_dim, seed++));
        const Array wo = synth_bf16({d, inner}, seed++);
        w_diff.tensors.emplace(diff_blk + ".attn.to_out.0.weight", wo);
        put_linear(comfy_blk + ".attn.out_proj", wo);

        // Add Comfy attention config sidecar metadata (U8) on trunk blocks.
        if (is_trunk) {
            const Array cfg_u8 = make_u8_tensor(R"({"attn_mode":"flash"})");
            comfy_bf16_map.emplace(comfy_blk + ".attn.comfy_attention.config", cfg_u8);
            comfy_i8_map.emplace(comfy_blk + ".attn.comfy_attention.config", cfg_u8);
            comfy_fp4_map.emplace(comfy_blk + ".attn.comfy_attention.config", cfg_u8);
        }

        put_common(comfy_blk + ".norm2.weight", diff_blk + ".norm2.weight", synth_norm_bf16(d, seed++));
        const Array w_val = synth_bf16({cfg.ffn_size, d}, seed++);
        const Array w_gate = synth_bf16({cfg.ffn_size, d}, seed++);
        // Diffusers ff.net.0.proj is [value, gate]; Comfy mlp.fc1 is [gate, up].
        w_diff.tensors.emplace(diff_blk + ".ff.net.0.proj.weight", mx::concatenate({w_val, w_gate}, 0));
        put_linear(comfy_blk + ".mlp.fc1", mx::concatenate({w_gate, w_val}, 0));
        const Array w_fc2 = synth_bf16({d, cfg.ffn_size}, seed++);
        w_diff.tensors.emplace(diff_blk + ".ff.net.2.weight", w_fc2);
        put_linear(comfy_blk + ".mlp.fc2", w_fc2);
    };

    for (int i = 0; i < cfg.num_refiner_layers; ++i) {
        build_block_pair("token_refiner.blocks." + std::to_string(i),
                         "token_refiner.refiner_blocks." + std::to_string(i), false);
    }
    put_common("token_refiner.final_norm.weight", "token_refiner.final_norm.weight", synth_norm_bf16(d, seed++));

    // Rank-8 AdaLN curve table [5, 8] + per-block and final_layer projections.
    const Array t_table = synth_f32({5, 8}, seed++, 0.5f);
    comfy_bf16_map.emplace("adaln_t_table", t_table);
    comfy_i8_map.emplace("adaln_t_table", t_table);
    comfy_fp4_map.emplace("adaln_t_table", t_table);
    w_i8_ref.tensors.emplace("adaln_t_table", t_table);
    w_fp4_ref.tensors.emplace("adaln_t_table", t_table);

    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string cblk = "blocks." + std::to_string(i);
        const std::string dblk = "transformer_blocks." + std::to_string(i);
        build_block_pair(cblk, dblk, true);
        // Official Comfy H3 DiT stores adaln_proj.linear.weight in FP16 and bias in BF16.
        const Array aw = mx::astype(synth_f32({3 * 6 * d, 8}, seed++), mx::float16);
        const Array ab = synth_bf16({3 * 6 * d}, seed++, 0.01f);
        comfy_bf16_map.emplace(cblk + ".adaln_proj.linear.weight", aw);
        comfy_bf16_map.emplace(cblk + ".adaln_proj.linear.bias", ab);
        comfy_i8_map.emplace(cblk + ".adaln_proj.linear.weight", aw);
        comfy_i8_map.emplace(cblk + ".adaln_proj.linear.bias", ab);
        comfy_fp4_map.emplace(cblk + ".adaln_proj.linear.weight", aw);
        comfy_fp4_map.emplace(cblk + ".adaln_proj.linear.bias", ab);
        w_i8_ref.tensors.emplace(cblk + ".adaln_proj.linear.weight", aw);
        w_i8_ref.tensors.emplace(cblk + ".adaln_proj.linear.bias", ab);
        w_fp4_ref.tensors.emplace(cblk + ".adaln_proj.linear.weight", aw);
        w_fp4_ref.tensors.emplace(cblk + ".adaln_proj.linear.bias", ab);
    }

    put_common("final_layer.norm.weight", "norm_out.norm.weight", synth_norm_bf16(d, seed++));
    {
        const Array naw = mx::astype(synth_f32({2 * d, 8}, seed++), mx::float16);
        const Array nab = synth_bf16({2 * d}, seed++, 0.01f);
        comfy_bf16_map.emplace("final_layer.adaln_proj.linear.weight", naw);
        comfy_bf16_map.emplace("final_layer.adaln_proj.linear.bias", nab);
        comfy_i8_map.emplace("final_layer.adaln_proj.linear.weight", naw);
        comfy_i8_map.emplace("final_layer.adaln_proj.linear.bias", nab);
        comfy_fp4_map.emplace("final_layer.adaln_proj.linear.weight", naw);
        comfy_fp4_map.emplace("final_layer.adaln_proj.linear.bias", nab);
        w_i8_ref.tensors.emplace("final_layer.adaln_proj.linear.weight", naw);
        w_i8_ref.tensors.emplace("final_layer.adaln_proj.linear.bias", nab);
        w_fp4_ref.tensors.emplace("final_layer.adaln_proj.linear.weight", naw);
        w_fp4_ref.tensors.emplace("final_layer.adaln_proj.linear.bias", nab);
    }

    // Comfy final_layer.video_out stores head 0 as base and heads 1..5 as deltas relative to head 0.
    std::vector<Array> comfy_pdd_ws;
    std::vector<Array> comfy_pdd_bs;
    const Array base_hw = synth_f32({patch_dim, d}, seed++);
    const Array base_hb = synth_f32({patch_dim}, seed++, 0.02f);
    for (int k = 0; k < cfg.num_pdd_heads; ++k) {
        if (k == 0) {
            w_diff.tensors.emplace("pdd_proj_out.0.weight", base_hw);
            w_diff.tensors.emplace("pdd_proj_out.0.bias", base_hb);
            comfy_pdd_ws.push_back(base_hw);
            comfy_pdd_bs.push_back(base_hb);
        } else {
            const Array dw = synth_f32({patch_dim, d}, seed++, 0.01f);
            const Array db = synth_f32({patch_dim}, seed++, 0.005f);
            w_diff.tensors.emplace("pdd_proj_out." + std::to_string(k) + ".weight", base_hw + dw);
            w_diff.tensors.emplace("pdd_proj_out." + std::to_string(k) + ".bias", base_hb + db);
            comfy_pdd_ws.push_back(dw);
            comfy_pdd_bs.push_back(db);
        }
    }
    const Array video_out_w = mx::concatenate(comfy_pdd_ws, 0);
    const Array video_out_b = mx::concatenate(comfy_pdd_bs, 0);
    comfy_bf16_map.emplace("final_layer.video_out.weight", video_out_w);
    comfy_bf16_map.emplace("final_layer.video_out.bias", video_out_b);
    comfy_i8_map.emplace("final_layer.video_out.weight", video_out_w);
    comfy_i8_map.emplace("final_layer.video_out.bias", video_out_b);
    comfy_fp4_map.emplace("final_layer.video_out.weight", video_out_w);
    comfy_fp4_map.emplace("final_layer.video_out.bias", video_out_b);
    w_i8_ref.tensors.emplace("final_layer.video_out.weight", video_out_w);
    w_i8_ref.tensors.emplace("final_layer.video_out.bias", video_out_b);
    w_fp4_ref.tensors.emplace("final_layer.video_out.weight", video_out_w);
    w_fp4_ref.tensors.emplace("final_layer.video_out.bias", video_out_b);

    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / ("vf_test_comfy_h3_dit_" + std::to_string(::getpid()));
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);
    struct CleanupDir {
        std::filesystem::path p;
        ~CleanupDir() {
            std::error_code ec;
            std::filesystem::remove_all(p, ec);
        }
    } cleanup{tmp_dir};

    const auto bf16_path = tmp_dir / "comfy_bf16.safetensors";
    const auto i8_path = tmp_dir / "comfy_i8.safetensors";
    const auto fp4_path = tmp_dir / "comfy_fp4.safetensors";
    mx::save_safetensors(bf16_path.string(), comfy_bf16_map);
    mx::save_safetensors(i8_path.string(), comfy_i8_map);
    mx::save_safetensors(fp4_path.string(), comfy_fp4_map);

    // 1. Verify loader skips .input_scale and .comfy_attention.config, and include_adaln=false skips Rank-8 AdaLN.
    Weights w_comfy_no_adaln = load_h3_dit_weights(bf16_path, false, cfg.num_layers);
    check(!w_comfy_no_adaln.has("blocks.0.attn.qkv_proj.input_scale") &&
          !w_comfy_no_adaln.has("blocks.0.attn.comfy_attention.config"),
          "comfy_loader_skips_input_scale_and_attention_config");
    check(!w_comfy_no_adaln.has("adaln_t_table") &&
          !w_comfy_no_adaln.has("blocks.0.adaln_proj.linear.weight") &&
          !w_comfy_no_adaln.has("final_layer.adaln_proj.linear.weight"),
          "comfy_loader_include_adaln_false_skips_rank8_adaln");

    Weights w_comfy = load_h3_dit_weights(bf16_path, true, cfg.num_layers);
    const std::vector<float> unique_ts = {0.0f, 0.375f, 1.0f};
    const auto adaln = precompute_h3_adaln(w_comfy, unique_ts, cfg, true);
    check(!w_comfy.has("adaln_t_table") &&
          !w_comfy.has("blocks.0.adaln_proj.linear.weight") &&
          !w_comfy.has("blocks.1.adaln_proj.linear.weight") &&
          !w_comfy.has("final_layer.adaln_proj.linear.weight"),
          "comfy_precompute_adaln_unloads_table_and_projections");

    // Verify F16 adaln_proj.linear.weight + BF16 bias produces BF16 H3AdalnTable and round-trips through disk cache.
    check(adaln.norm_out.dtype() == mx::bfloat16 && adaln.blocks[0].dtype() == mx::bfloat16,
          "comfy_f16_adaln_proj_outputs_bfloat16_table");
    {
        std::array<uint8_t, 32> digest{};
        digest.fill(0x5au);
        const auto cache_dir = tmp_dir / "comfy_adaln_cache";
        const auto key = make_h3_adaln_cache_key(digest, unique_ts, cfg);
        clear_h3_adaln_memory_cache();
        check(store_h3_adaln_cached(key, adaln, cache_dir), "comfy_f16_adaln_cache_store_ok");
        clear_h3_adaln_memory_cache();
        const auto loaded = try_load_h3_adaln_cached(key, cache_dir);
        check(loaded.has_value() && memcmp_equal(adaln.norm_out, loaded->norm_out) &&
                  memcmp_equal(adaln.blocks[0], loaded->blocks[0]),
              "comfy_f16_adaln_cache_roundtrip_0_ulp");
        clear_h3_adaln_memory_cache();
    }

    // Verify Rank-8 interpolation does NOT apply SiLU by checking midpoint lerp directly.
    {
        const Array t_c = mx::contiguous(t_table);
        mx::eval(t_c);
        const float* tp = t_c.data<float>();
        std::vector<float> mid(8);
        for (int c = 0; c < 8; ++c) {
            mid[static_cast<size_t>(c)] = std::lerp(tp[1 * 8 + c], tp[2 * 8 + c], 0.5f);
        }
        const Array mid_bf16 = mx::astype(Array(mid.data(), {1, 8}, mx::float32), mx::bfloat16);
        const Array expected_norm = mx::reshape(
            mx::astype(
                mx::matmul(mid_bf16, mx::transpose(comfy_bf16_map.at("final_layer.adaln_proj.linear.weight"))) +
                    mx::astype(comfy_bf16_map.at("final_layer.adaln_proj.linear.bias"), mx::float32),
                mx::bfloat16),
            {1, 2, d});
        const Array got_norm = mx::slice(adaln.norm_out, {1, 0, 0}, {2, 2, d});
        mx::eval(expected_norm, got_norm);
        check(memcmp_equal(expected_norm, got_norm), "comfy_rank8_adaln_lerp_no_silu_0_ulp");
    }

    // 2. Compare Comfy BF16 vs Diffusers BF16: TokenRefiner + 2-layer DiT forward step across all 6 PDD heads at 0 ULP.
    const int text_len = 5;
    const int lat_h = 4;
    const int lat_w = 6;
    const Array prompt_embeds = synth_bf16({text_len, cfg.text_dim}, 49001, 0.2f);
    const Array latent = synth_f32({1, cfg.latent_channels, lat_h, lat_w}, 49002, 1.0f);
    const auto rope = build_h3_mm_rope(text_len, lat_h, lat_w, cfg);

    const Array refined_diff = run_h3_token_refiner(w_diff, prompt_embeds, cfg);
    const Array refined_comfy = run_h3_token_refiner(w_comfy, prompt_embeds, cfg);
    mx::eval(refined_diff, refined_comfy);
    check(memcmp_equal(refined_diff, refined_comfy), "comfy_bf16_token_refiner_matches_diffusers_0_ulp");

    erase_h3_token_refiner_weights(w_comfy);
    check(!w_comfy.has("condition_proj.weight") &&
          !w_comfy.has("token_refiner.blocks.0.attn.qkv_proj.weight") &&
          !w_comfy.has("token_refiner.final_norm.weight"),
          "comfy_erase_token_refiner_weights_clears_all_keys");

    bool all_six_heads_0_ulp = true;
    for (int head = 0; head < cfg.num_pdd_heads; ++head) {
        const Array v_diff = h3_dit_forward_step(
            w_diff, latent, refined_diff, rope, 0.375f, 0.375f, head, &adaln, cfg);
        const Array v_comfy = h3_dit_forward_step(
            w_comfy, latent, refined_comfy, rope, 0.375f, 0.375f, head, &adaln, cfg);
        mx::eval(v_diff, v_comfy);
        const bool eq = memcmp_equal(v_diff, v_comfy);
        if (!eq) {
            const float diff = mx::max(mx::abs(v_diff - v_comfy)).item<float>();
            std::printf("comfy_bf16_vs_diffusers head=%d max_abs=%.3e\n", head, diff);
            all_six_heads_0_ulp = false;
        }
    }
    check(all_six_heads_0_ulp, "comfy_bf16_forward_all_6_pdd_heads_match_diffusers_0_ulp");

    // 3. Quantized Comfy pruned H3 DiT (int8_convrot) vs dequantized reference forward.
    {
        Weights w_i8 = load_h3_dit_weights(i8_path, true, cfg.num_layers);
        const auto adaln_i8 = precompute_h3_adaln(w_i8, unique_ts, cfg, true);
        const auto adaln_i8_ref = precompute_h3_adaln(w_i8_ref, unique_ts, cfg, true);
        const Array ref_txt = run_h3_token_refiner(w_i8_ref, prompt_embeds, cfg);
        const Array got_txt = run_h3_token_refiner(w_i8, prompt_embeds, cfg);
        erase_h3_token_refiner_weights(w_i8);
        const Array v_ref = h3_dit_forward_step(w_i8_ref, latent, ref_txt, rope, 0.375f, 0.375f, 2, &adaln_i8_ref, cfg);
        const Array v_got = h3_dit_forward_step(w_i8, latent, got_txt, rope, 0.375f, 0.375f, 2, &adaln_i8, cfg);
        mx::eval(v_ref, v_got);
        const bool finite = mx::all(mx::isfinite(v_got)).item<bool>();
        const float cos = cosine_sim_f32(v_ref, v_got);
        const float max_abs = mx::max(mx::abs(v_ref - v_got)).item<float>();
        std::printf("comfy_i8_vs_deq_ref cos=%.6f max_abs=%.3e\n", cos, max_abs);
        check(finite && cos > 0.99f && max_abs < 0.05f, "comfy_int8_convrot_forward_matches_deq_ref");
    }

    // 4. Quantized Comfy pruned H3 DiT (nvfp4) vs dequantized reference forward.
    {
        Weights w_fp4 = load_h3_dit_weights(fp4_path, true, cfg.num_layers);
        const auto adaln_fp4 = precompute_h3_adaln(w_fp4, unique_ts, cfg, true);
        const auto adaln_fp4_ref = precompute_h3_adaln(w_fp4_ref, unique_ts, cfg, true);
        const Array ref_txt = run_h3_token_refiner(w_fp4_ref, prompt_embeds, cfg);
        const Array got_txt = run_h3_token_refiner(w_fp4, prompt_embeds, cfg);
        erase_h3_token_refiner_weights(w_fp4);
        const Array v_ref = h3_dit_forward_step(w_fp4_ref, latent, ref_txt, rope, 0.375f, 0.375f, 3, &adaln_fp4_ref, cfg);
        const Array v_got = h3_dit_forward_step(w_fp4, latent, got_txt, rope, 0.375f, 0.375f, 3, &adaln_fp4, cfg);
        mx::eval(v_ref, v_got);
        const bool finite = mx::all(mx::isfinite(v_got)).item<bool>();
        const float cos = cosine_sim_f32(v_ref, v_got);
        const float max_abs = mx::max(mx::abs(v_ref - v_got)).item<float>();
        std::printf("comfy_nvfp4_vs_deq_ref cos=%.6f max_abs=%.3e\n", cos, max_abs);
        check(finite && cos > 0.999f && max_abs < 0.01f, "comfy_nvfp4_forward_matches_deq_ref");
    }

    // 5. Fail-closed validation of malformed adaln_t_table (N < 2, bad rank, NaN).
    {
        auto expect_throws_matching = [&](const Array& bad_table, std::string_view expected_substr) -> bool {
            Weights wb;
            wb.tensors.emplace("adaln_t_table", bad_table);
            try {
                (void)precompute_h3_adaln(wb, {0.5f}, cfg, false);
                return false;
            } catch (const std::exception& ex) {
                return std::string_view(ex.what()).find(expected_substr) != std::string_view::npos;
            }
        };
        check(expect_throws_matching(mx::zeros({1, 8}, mx::float32), "adaln_t_table shape"),
              "comfy_rank8_rejects_n_lt_2");
        check(expect_throws_matching(mx::zeros({4, 7}, mx::float32), "adaln_t_table shape"),
              "comfy_rank8_rejects_bad_rank");
        const float nan_vals[16] = {0, 0, 0, 0, 0, 0, 0, std::numeric_limits<float>::quiet_NaN()};
        check(expect_throws_matching(Array(nan_vals, {2, 8}, mx::float32), "Non-finite value in adaln_t_table"),
              "comfy_rank8_rejects_nan");
    }
}

void test_h3_dit_streaming_0_ulp_and_budget() {
    struct ScopedEnv {
        const char* name;
        std::optional<std::string> prev;
        ScopedEnv(const char* k, const char* v) : name(k) {
            if (const char* cur = std::getenv(k)) {
                prev = cur;
            }
            if (v) {
                setenv(k, v, 1);
            } else {
                unsetenv(k);
            }
        }
        ~ScopedEnv() {
            if (prev) {
                setenv(name, prev->c_str(), 1);
            } else {
                unsetenv(name);
            }
        }
    };

    const H3DitConfig cfg{
        .num_layers = 4,
        .num_refiner_layers = 2,
        .hidden_size = 256,
        .num_heads = 2,
        .head_dim = 128,
        .ffn_size = 512,
        .text_dim = 256,
        .latent_channels = 24,
        .patch_size = 2,
        .time_freq_dim = 32,
        .time_hidden_dim = 64,
        .time_embed_dim = 64,
        .num_pdd_heads = 6,
        .rms_eps = 1e-5f,
        .rope_theta = 10000.0,
        .rope_axes_freqs = 16,
    };

    const int d = cfg.hidden_size;
    const int inner = cfg.num_heads * cfg.head_dim;
    const int patch_dim = cfg.latent_channels * cfg.patch_size * cfg.patch_size;
    uint32_t seed = 61000;

    std::unordered_map<std::string, Array> diff_map;
    std::unordered_map<std::string, Array> comfy_bf16_map;
    std::unordered_map<std::string, Array> comfy_i8_map;
    std::unordered_map<std::string, Array> comfy_fp4_map;

    auto put_common = [&](const std::string& ck, const std::string& dk, const Array& arr) {
        diff_map.emplace(dk, arr);
        comfy_bf16_map.emplace(ck, arr);
        comfy_i8_map.emplace(ck, arr);
        comfy_fp4_map.emplace(ck, arr);
    };
    auto put_linear = [&](const std::string& cp, const Array& wt, bool with_pqs) {
        comfy_bf16_map.emplace(cp + ".weight", wt);
        Array i8_deq(0.0f);
        encode_convrot_layer(comfy_i8_map, cp, wt, i8_deq);
        Array fp4_deq(0.0f);
        encode_nvfp4_layer(comfy_fp4_map, cp, wt, fp4_deq);
        if (with_pqs) {
            const Array pqs = mx::astype(
                0.5f + mx::abs(mx::random::normal({wt.shape(1)}, mx::float32, 0.0f, 0.25f, mx::random::key(seed++))),
                mx::bfloat16);
            comfy_fp4_map.emplace(cp + ".pre_quant_scale", pqs);
        }
    };

    put_common("video_patch_proj.weight", "proj_in.weight", synth_f32({d, patch_dim}, seed++));
    put_common("video_patch_proj.bias", "proj_in.bias", synth_f32({d}, seed++, 0.01f));
    {
        const Array cw = synth_bf16({d, cfg.text_dim}, seed++);
        const Array cb = synth_bf16({d}, seed++, 0.01f);
        diff_map.emplace("context_embedder.weight", cw);
        put_linear("condition_proj", cw, false);
        put_common("condition_proj.bias", "context_embedder.bias", cb);
    }
    diff_map.emplace("time_embedder.linear_1.weight", synth_f32({cfg.time_hidden_dim, cfg.time_freq_dim}, seed++));
    diff_map.emplace("time_embedder.linear_1.bias", synth_f32({cfg.time_hidden_dim}, seed++, 0.01f));
    diff_map.emplace("time_embedder.linear_2.weight", synth_f32({cfg.time_embed_dim, cfg.time_hidden_dim}, seed++));
    diff_map.emplace("time_embedder.linear_2.bias", synth_f32({cfg.time_embed_dim}, seed++, 0.01f));
    const Array t_table = synth_f32({5, 8}, seed++, 0.5f);
    comfy_bf16_map.emplace("adaln_t_table", t_table);
    comfy_i8_map.emplace("adaln_t_table", t_table);
    comfy_fp4_map.emplace("adaln_t_table", t_table);

    auto add_blk = [&](const std::string& cb, const std::string& db, bool with_pqs) {
        put_common(cb + ".norm1.weight", db + ".norm1.weight", synth_norm_bf16(d, seed++));
        const Array wq = synth_bf16({inner, d}, seed++);
        const Array wk = synth_bf16({inner, d}, seed++);
        const Array wv = synth_bf16({inner, d}, seed++);
        diff_map.emplace(db + ".attn.to_q.weight", wq);
        diff_map.emplace(db + ".attn.to_k.weight", wk);
        diff_map.emplace(db + ".attn.to_v.weight", wv);
        put_linear(cb + ".attn.qkv_proj", mx::concatenate({wq, wk, wv}, 0), false);
        put_common(cb + ".attn.q_norm.weight", db + ".attn.norm_q.weight", synth_norm_bf16(cfg.head_dim, seed++));
        put_common(cb + ".attn.k_norm.weight", db + ".attn.norm_k.weight", synth_norm_bf16(cfg.head_dim, seed++));
        const Array wo = synth_bf16({d, inner}, seed++);
        diff_map.emplace(db + ".attn.to_out.0.weight", wo);
        put_linear(cb + ".attn.out_proj", wo, with_pqs);
        put_common(cb + ".norm2.weight", db + ".norm2.weight", synth_norm_bf16(d, seed++));
        const Array w_val = synth_bf16({cfg.ffn_size, d}, seed++);
        const Array w_gate = synth_bf16({cfg.ffn_size, d}, seed++);
        diff_map.emplace(db + ".ff.net.0.proj.weight", mx::concatenate({w_val, w_gate}, 0));
        put_linear(cb + ".mlp.fc1", mx::concatenate({w_gate, w_val}, 0), false);
        const Array w_fc2 = synth_bf16({d, cfg.ffn_size}, seed++);
        diff_map.emplace(db + ".ff.net.2.weight", w_fc2);
        put_linear(cb + ".mlp.fc2", w_fc2, with_pqs);
    };

    for (int i = 0; i < cfg.num_refiner_layers; ++i) {
        add_blk("token_refiner.blocks." + std::to_string(i),
                "token_refiner.refiner_blocks." + std::to_string(i), false);
    }
    put_common("token_refiner.final_norm.weight", "token_refiner.final_norm.weight", synth_norm_bf16(d, seed++));

    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string cb = "blocks." + std::to_string(i);
        const std::string db = "transformer_blocks." + std::to_string(i);
        add_blk(cb, db, true);
        diff_map.emplace(db + ".adaln_proj.linear.weight", synth_bf16({3 * 6 * d, cfg.time_embed_dim}, seed++));
        diff_map.emplace(db + ".adaln_proj.linear.bias", synth_bf16({3 * 6 * d}, seed++, 0.01f));
        const Array aw = mx::astype(synth_f32({3 * 6 * d, 8}, seed++), mx::float16);
        const Array ab = synth_bf16({3 * 6 * d}, seed++, 0.01f);
        comfy_bf16_map.emplace(cb + ".adaln_proj.linear.weight", aw);
        comfy_bf16_map.emplace(cb + ".adaln_proj.linear.bias", ab);
        comfy_i8_map.emplace(cb + ".adaln_proj.linear.weight", aw);
        comfy_i8_map.emplace(cb + ".adaln_proj.linear.bias", ab);
        comfy_fp4_map.emplace(cb + ".adaln_proj.linear.weight", aw);
        comfy_fp4_map.emplace(cb + ".adaln_proj.linear.bias", ab);
    }

    put_common("final_layer.norm.weight", "norm_out.norm.weight", synth_norm_bf16(d, seed++));
    diff_map.emplace("norm_out.linear.weight", synth_bf16({2 * d, cfg.time_embed_dim}, seed++));
    diff_map.emplace("norm_out.linear.bias", synth_bf16({2 * d}, seed++, 0.01f));
    const Array naw = mx::astype(synth_f32({2 * d, 8}, seed++), mx::float16);
    const Array nab = synth_bf16({2 * d}, seed++, 0.01f);
    comfy_bf16_map.emplace("final_layer.adaln_proj.linear.weight", naw);
    comfy_bf16_map.emplace("final_layer.adaln_proj.linear.bias", nab);
    comfy_i8_map.emplace("final_layer.adaln_proj.linear.weight", naw);
    comfy_i8_map.emplace("final_layer.adaln_proj.linear.bias", nab);
    comfy_fp4_map.emplace("final_layer.adaln_proj.linear.weight", naw);
    comfy_fp4_map.emplace("final_layer.adaln_proj.linear.bias", nab);

    std::vector<Array> pdd_ws;
    std::vector<Array> pdd_bs;
    for (int k = 0; k < cfg.num_pdd_heads; ++k) {
        const Array hw = synth_f32({patch_dim, d}, seed++);
        const Array hb = synth_f32({patch_dim}, seed++, 0.02f);
        diff_map.emplace("pdd_proj_out." + std::to_string(k) + ".weight", hw);
        diff_map.emplace("pdd_proj_out." + std::to_string(k) + ".bias", hb);
        pdd_ws.push_back(hw);
        pdd_bs.push_back(hb);
    }
    const Array vo_w = mx::concatenate(pdd_ws, 0);
    const Array vo_b = mx::concatenate(pdd_bs, 0);
    comfy_bf16_map.emplace("final_layer.video_out.weight", vo_w);
    comfy_bf16_map.emplace("final_layer.video_out.bias", vo_b);
    comfy_i8_map.emplace("final_layer.video_out.weight", vo_w);
    comfy_i8_map.emplace("final_layer.video_out.bias", vo_b);
    comfy_fp4_map.emplace("final_layer.video_out.weight", vo_w);
    comfy_fp4_map.emplace("final_layer.video_out.bias", vo_b);

    const auto tmp_dir = std::filesystem::temp_directory_path() /
        ("vf_test_h3_stream_" + std::to_string(::getpid()));
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);
    struct CleanupDir {
        std::filesystem::path p;
        ~CleanupDir() {
            std::error_code ec;
            std::filesystem::remove_all(p, ec);
        }
    } cleanup{tmp_dir};

    const auto diff_path = tmp_dir / "diff_4l.safetensors";
    const auto comfy_bf16_path = tmp_dir / "comfy_bf16_4l.safetensors";
    const auto comfy_i8_path = tmp_dir / "comfy_i8_4l.safetensors";
    const auto comfy_fp4_path = tmp_dir / "comfy_fp4_4l.safetensors";
    mx::save_safetensors(diff_path.string(), diff_map);
    mx::save_safetensors(comfy_bf16_path.string(), comfy_bf16_map);
    mx::save_safetensors(comfy_i8_path.string(), comfy_i8_map);
    mx::save_safetensors(comfy_fp4_path.string(), comfy_fp4_map);

    const int text_len = 5;
    const int lat_h = 4;
    const int lat_w = 6;
    const Array prompt_embeds = synth_bf16({text_len, cfg.text_dim}, 69001, 0.2f);
    const Array latent = synth_f32({1, cfg.latent_channels, lat_h, lat_w}, 69002, 1.0f);
    const auto rope = build_h3_mm_rope(text_len, lat_h, lat_w, cfg);
    const std::vector<float> unique_ts = {0.0f, 0.375f, 1.0f};

    auto verify_variant = [&](const char* tag, const std::filesystem::path& path, bool expect_comfy) {
        Weights w_full = load_h3_dit_weights(path, true, cfg.num_layers, /*finalize_nvfp4=*/true);
        const auto adaln_full = precompute_h3_adaln(w_full, unique_ts, cfg, true);
        const Array txt_full = run_h3_token_refiner(w_full, prompt_embeds, cfg);
        erase_h3_token_refiner_weights(w_full);
        const Array v_full = h3_dit_forward_step(
            w_full, latent, txt_full, rope, 0.375f, 0.375f, 2, &adaln_full, cfg, nullptr);
        mx::eval(v_full);

        for (int resident : {0, 1, 2}) {
            Weights w_str = load_h3_dit_weights(path, true, cfg.num_layers, /*finalize_nvfp4=*/false);
            const auto adaln_str = precompute_h3_adaln(w_str, unique_ts, cfg, true);
            const Array txt_str = run_h3_token_refiner(w_str, prompt_embeds, cfg);
            erase_h3_token_refiner_weights(w_str);

            const std::string res_str = std::to_string(resident);
            ScopedEnv env("VESPERFORGE_H3_RESIDENT_LAYERS", res_str.c_str());
            const int resolved = resolve_h3_resident_layers(w_str, cfg, h3_dit_activation_bytes(text_len + 6, cfg));
            const auto stream = split_h3_streamed_layers(w_str, cfg, resolved);
            if (vf::image_proj::finalize_nvfp4_weights(w_str) > 0) {
                mx::synchronize();
                mx::clear_cache();
            }

            // Verify 2D weights stripped for streamed layers and 1D norms kept resident.
            bool layout_ok = (resolved == resident) && (stream.comfy == expect_comfy);
            for (int i = 0; i < cfg.num_layers; ++i) {
                const std::string blk = expect_comfy
                    ? ("blocks." + std::to_string(i))
                    : ("transformer_blocks." + std::to_string(i));
                const std::string w2d = expect_comfy
                    ? (blk + ".attn.qkv_proj.weight")
                    : (blk + ".attn.to_q.weight");
                if (!w_str.has(blk + ".norm1.weight") || !w_str.has(blk + ".norm2.weight")) {
                    layout_ok = false;
                }
                if (i >= resident) {
                    if (w_str.has(w2d) || stream.sources[static_cast<size_t>(i)].empty()) {
                        layout_ok = false;
                    }
                } else {
                    if (!w_str.has(w2d) || !stream.sources[static_cast<size_t>(i)].empty()) {
                        layout_ok = false;
                    }
                }
            }
            const Array v_str = h3_dit_forward_step(
                w_str, latent, txt_str, rope, 0.375f, 0.375f, 2, &adaln_str, cfg, &stream);
            mx::eval(v_str);
            const std::string label = std::string("h3_stream_") + tag + "_res" + res_str + "_0_ulp";
            check(layout_ok && memcmp_equal(v_full, v_str), label.c_str());
        }
    };

    verify_variant("comfy_bf16", comfy_bf16_path, true);
    verify_variant("comfy_i8", comfy_i8_path, true);
    verify_variant("comfy_fp4", comfy_fp4_path, true);
    verify_variant("diffusers_bf16", diff_path, false);

    // Table-driven budget calculation checks across 16G / 32G / 64G tiers.
    {
        Weights w_budget = load_h3_dit_weights(comfy_bf16_path, true, cfg.num_layers, /*finalize_nvfp4=*/false);
        (void)precompute_h3_adaln(w_budget, unique_ts, cfg, true);
        erase_h3_token_refiner_weights(w_budget);

        size_t total_bytes = 0;
        for (const auto& [k, v] : w_budget.tensors) {
            total_bytes += v.nbytes();
        }
        size_t layer_bytes = 0;
        for (const auto& [k, v] : w_budget.tensors) {
            if (k.starts_with("blocks.0.") && k.ends_with(".weight") && v.ndim() == 2) {
                layer_bytes += v.nbytes();
            }
        }
        const int r_full = h3_dit_resident_layers(w_budget, cfg, 0, total_bytes);
        const int r_zero = h3_dit_resident_layers(w_budget, cfg, 0, 1024);
        const int r_partial = h3_dit_resident_layers(w_budget, cfg, 0, total_bytes - layer_bytes / 2);
        check(r_full == cfg.num_layers && r_zero == 0 && r_partial > 0 && r_partial < cfg.num_layers,
              "h3_dit_resident_layers_full_partial_zero_tiers");

        constexpr size_t kGiB = 1024ULL * 1024ULL * 1024ULL;
        const size_t b16 = h3_dit_resident_budget_bytes(10922ULL << 20);
        const size_t b32 = h3_dit_resident_budget_bytes(21845ULL << 20);
        const size_t b64 = h3_dit_resident_budget_bytes(48ULL * kGiB);
        check(b16 >= (7ULL * kGiB) && b16 <= (8ULL * kGiB) &&
              b32 >= (18ULL * kGiB) && b32 <= (19ULL * kGiB) &&
              b64 >= (42ULL * kGiB) && b64 <= (43ULL * kGiB),
              "h3_dit_resident_budget_16g_32g_64g_curve");
    }
}

} // namespace

int main() {
    test_adaln_precompute_and_pdd_heads();
    test_partial_96_rope();
    test_fused_extremes_qnan_strided_and_guards();
    test_adaln_cache_parity_invalidation_and_benchmark();
    test_comfy_pruned_bf16_zero_ulp_and_quantized();
    test_h3_dit_streaming_0_ulp_and_budget();
    return failures == 0 ? 0 : 1;
}
