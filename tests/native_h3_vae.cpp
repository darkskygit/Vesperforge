// Synthetic parity suite for the MiniMax-H3-Image 24L 2D ViT-VAE decoder.
//
//   c++ -std=c++20 -O2 -Wall -Wextra -Inative -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" tests/native_h3_vae.cpp \
//     native/h3_vae.cpp -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" \
//     -lmlx -lobjc -o target/native_h3_vae
//   target/native_h3_vae
//
// 1. Verifies Diffusers round-robin 256px (64px min overlap) tiling geometry
//    and stitched 2x2 tile reconstruction on a synthetic 384x384 (24x24 latent)
//    grid with post_quant_conv, SwiGLU FFN, weightless QK RMSNorm and scale1/2.
// 2. Verifies 4 register + 1 zero cls suffix token concatenation and stripping.
// 3. Verifies ImageNet denormalization, config latents_mean/std and half-dim
//    2*pi center-aligned [-1, 1) 2D RoPE (rope_dim_ratio=0.5).

#include "h3_vae.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numbers>
#include <string>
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

Array synth_f32(mx::Shape shape, uint32_t seed, float scale = 0.05f) {
    return mx::random::normal(shape, mx::float32, 0.0f, scale, mx::random::key(seed));
}

Weights build_tiny_vae_weights(const H3VaeConfig& cfg) {
    Weights w;
    uint32_t seed = 1200;
    const int d = cfg.hidden_size;
    const int ffn_inner = d * cfg.ffn_mult;
    const int out_dim = 3 * cfg.patch_pixels * cfg.patch_pixels;

    w.tensors.emplace("post_quant_conv.weight",
                      synth_f32({cfg.latent_channels, cfg.latent_channels, 1, 1}, seed++, 0.1f));
    w.tensors.emplace("post_quant_conv.bias", synth_f32({cfg.latent_channels}, seed++, 0.01f));
    w.tensors.emplace("decoder.proj_in.weight", synth_f32({d, cfg.latent_channels}, seed++));
    w.tensors.emplace("decoder.proj_in.bias", synth_f32({d}, seed++, 0.01f));
    w.tensors.emplace("decoder.register_tokens", synth_f32({1, cfg.num_registers, d}, seed++, 0.1f));

    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string b = "decoder.transformer_blocks." + std::to_string(i);
        w.tensors.emplace(b + ".norm1.weight", 1.0f + synth_f32({d}, seed++, 0.02f));
        w.tensors.emplace(b + ".attn.to_q.weight", synth_f32({d, d}, seed++));
        w.tensors.emplace(b + ".attn.to_q.bias", synth_f32({d}, seed++, 0.01f));
        w.tensors.emplace(b + ".attn.to_k.weight", synth_f32({d, d}, seed++));
        w.tensors.emplace(b + ".attn.to_k.bias", synth_f32({d}, seed++, 0.01f));
        w.tensors.emplace(b + ".attn.to_v.weight", synth_f32({d, d}, seed++));
        w.tensors.emplace(b + ".attn.to_v.bias", synth_f32({d}, seed++, 0.01f));
        w.tensors.emplace(b + ".attn.to_out.0.weight", synth_f32({d, d}, seed++));
        w.tensors.emplace(b + ".attn.to_out.0.bias", synth_f32({d}, seed++, 0.01f));
        w.tensors.emplace(b + ".scale1", 0.5f + synth_f32({d}, seed++, 0.05f));
        w.tensors.emplace(b + ".norm2.weight", 1.0f + synth_f32({d}, seed++, 0.02f));
        w.tensors.emplace(b + ".ff.net.0.proj.weight", synth_f32({2 * ffn_inner, d}, seed++));
        w.tensors.emplace(b + ".ff.net.0.proj.bias", synth_f32({2 * ffn_inner}, seed++, 0.01f));
        w.tensors.emplace(b + ".ff.net.2.weight", synth_f32({d, ffn_inner}, seed++));
        w.tensors.emplace(b + ".ff.net.2.bias", synth_f32({d}, seed++, 0.01f));
        w.tensors.emplace(b + ".scale2", 0.5f + synth_f32({d}, seed++, 0.05f));
    }

    w.tensors.emplace("decoder.norm_out.weight", 1.0f + synth_f32({d}, seed++, 0.02f));
    w.tensors.emplace("decoder.norm_out.bias", synth_f32({d}, seed++, 0.01f));
    w.tensors.emplace("decoder.proj_out.weight", synth_f32({out_dim, d}, seed++));
    w.tensors.emplace("decoder.proj_out.bias", synth_f32({out_dim}, seed++, 0.01f));
    return w;
}

void test_tiling_and_register_tokens() {
    H3VaeConfig tiny{
        .num_layers = 2,
        .hidden_size = 64,
        .num_heads = 4,
        .head_dim = 16,
        .ffn_mult = 4,
        .latent_channels = 24,
        .patch_pixels = 16,
        .num_registers = 4,
        .tile_px = 256,
        .overlap_px = 64,
        .norm_eps = 1e-5f,
        .rope_theta = 100.0,
        .rope_dim_ratio = 0.5,
    };
    tiny.latents_mean[0] = 0.25f;
    tiny.latents_std[0] = 1.5f;

    // 384px -> 2 tiles of 256px with 128px overlap (starts [0, 128]).
    const auto plan_384 = h3_vae_split_tiles(384, 256, 64, 16);
    check(plan_384.starts.size() == 2 && plan_384.starts[0] == 0 && plan_384.starts[1] == 128 &&
              plan_384.overlaps[0] == 128,
          "tiling_plan_384px_round_robin");

    // 768px -> 4 tiles of 256px, uneven Round-Robin overlaps [96, 80, 80], starts [0, 160, 336, 512].
    const auto plan_768 = h3_vae_split_tiles(768, 256, 64, 16);
    check(plan_768.starts == std::vector<int>({0, 160, 336, 512}) &&
              plan_768.overlaps == std::vector<int>({96, 80, 80}),
          "tiling_plan_768px_uneven_round_robin");

    // 1024px -> 5 tiles of 256px, total slack 256px -> overlaps [64, 64, 64, 64], starts [0, 192, 384, 576, 768].
    const auto plan_1024 = h3_vae_split_tiles(1024, 256, 64, 16);
    check(plan_1024.starts.size() == 5 && plan_1024.starts.front() == 0 &&
              plan_1024.starts.back() == 768 && plan_1024.overlaps.size() == 4,
          "tiling_plan_1024px_round_robin");

    Weights w1 = build_tiny_vae_weights(tiny);
    const auto latent = synth_f32({1, tiny.latent_channels, 24, 24}, 4201, 0.5f);
    const auto rgb = mx::contiguous(h3_vae_decode(w1, latent, tiny));
    mx::eval(rgb);

    check(rgb.shape() == mx::Shape({384, 384, 3}), "tiled_decode_output_shape_384x384x3");
    const bool in_range = mx::all((rgb >= 0.0f) & (rgb <= 1.0f)).item<bool>();
    check(in_range, "tiled_decode_values_in_0_1");

    // Verify exact stitched pixel values on a 256x384 (16x24 latent) 2-tile horizontal strip.
    const auto strip_z = synth_f32({1, tiny.latent_channels, 16, 24}, 4203, 0.5f);
    const auto stitched = mx::contiguous(h3_vae_decode(w1, strip_z, tiny));
    const Array mean_arr(tiny.latents_mean.data(), {1, 24, 1, 1}, mx::float32);
    const Array std_arr(tiny.latents_std.data(), {1, 24, 1, 1}, mx::float32);
    const auto z_denorm = strip_z * std_arr + mean_arr;
    const auto left_raw = mx::contiguous(h3_vae_decode_tile(
        w1, mx::slice(z_denorm, {0, 0, 0, 0}, {1, 24, 16, 16}), tiny));
    const auto right_raw = mx::contiguous(h3_vae_decode_tile(
        w1, mx::slice(z_denorm, {0, 0, 0, 8}, {1, 24, 16, 24}), tiny));
    mx::eval(stitched, left_raw, right_raw);
    const float* sp = stitched.data<float>();
    const float* lp = left_raw.data<float>();
    const float* rp = right_raw.data<float>();
    double max_stitch_err = 0.0;
    for (int y = 0; y < 256; ++y) {
        for (int x = 0; x < 384; ++x) {
            for (int ch = 0; ch < 3; ++ch) {
                double raw_v = 0.0;
                if (x < 128) {
                    raw_v = lp[(y * 256 + x) * 3 + ch];
                } else if (x < 256) {
                    const double t = static_cast<double>(x - 128) / 128.0;
                    const double lv = lp[(y * 256 + x) * 3 + ch];
                    const double rv = rp[(y * 256 + (x - 128)) * 3 + ch];
                    raw_v = lv * (1.0 - t) + rv * t;
                } else {
                    raw_v = rp[(y * 256 + (x - 128)) * 3 + ch];
                }
                double exp_v = raw_v * tiny.imagenet_std[ch] + tiny.imagenet_mean[ch];
                exp_v = std::clamp(exp_v, 0.0, 1.0);
                const double got_v = sp[(y * 384 + x) * 3 + ch];
                max_stitch_err = std::max(max_stitch_err, std::abs(got_v - exp_v));
            }
        }
    }
    std::printf("vae_stitch_256x384 max_err=%.3e\n", max_stitch_err);
    check(max_stitch_err < 1e-5, "tiled_decode_stitched_values_match_reference");

    // Verify suffix register tokens participate in attention and affect output.
    Weights w2 = build_tiny_vae_weights(tiny);
    w2.tensors.at("decoder.register_tokens") = mx::zeros({1, tiny.num_registers, tiny.hidden_size}, mx::float32);
    const auto single_z = synth_f32({1, tiny.latent_channels, 4, 4}, 4202, 0.5f);
    const auto out_with_reg = h3_vae_decode_tile(w1, single_z, tiny);
    const auto out_zero_reg = h3_vae_decode_tile(w2, single_z, tiny);
    mx::eval(out_with_reg, out_zero_reg);
    check(!mx::array_equal(out_with_reg, out_zero_reg).item<bool>(),
          "suffix_register_tokens_participate_in_vit_attention");
}

void test_imagenet_denormalize_and_half_rope() {
    const std::vector<float> raw_host = {
        0.0f, 0.0f, 0.0f,
        1.0f, -1.0f, 0.5f,
    };
    const Array raw(raw_host.data(), {1, 2, 3}, mx::float32);
    const auto denorm = mx::contiguous(h3_imagenet_denormalize(raw));
    mx::eval(denorm);
    const float* p = denorm.data<float>();

    const double err0 = std::max({
        std::abs(p[0] - 0.485),
        std::abs(p[1] - 0.456),
        std::abs(p[2] - 0.406),
    });
    const double err1 = std::max({
        std::abs(p[3] - (0.485 + 0.229)),
        std::abs(p[4] - (0.456 - 0.224)),
        std::abs(p[5] - (0.406 + 0.5 * 0.225)),
    });
    check(err0 < 1e-6 && err1 < 1e-6, "imagenet_denormalization_exact");

    // Half-dim 2D RoPE (head_dim=64, ratio=0.5 -> rotary_dim=32 -> half_rot=16),
    // 2x2 grid + 5 suffix tokens -> 9 rows total.
    const auto [cos_t, sin_t] = build_h3_vae_2d_rope(2, 2, 5, 64, 0.5, 100.0);
    const auto cos_c = mx::contiguous(cos_t);
    const auto sin_c = mx::contiguous(sin_t);
    mx::eval(cos_c, sin_c);
    check(cos_c.shape() == mx::Shape({9, 1, 16}), "vae_half_2d_rope_shape_9x1x16");
    const float* cp = cos_c.data<float>();
    const float* sp = sin_c.data<float>();

    // Token 0 has y = -0.5, freq 0 = 1.0 -> angle = 2*pi*(-0.5) = -pi -> cos = -1.0.
    const double expected_cos_y0 = std::cos(2.0 * std::numbers::pi * (-0.5));
    check(std::abs(cp[0] - expected_cos_y0) < 1e-5, "vae_half_2d_rope_2pi_center_aligned");
    // Suffix token (index 4) has pos=(0, 0) -> cos=1.0, sin=0.0.
    check(std::abs(cp[4 * 16] - 1.0f) < 1e-6f && std::abs(sp[4 * 16]) < 1e-6f,
          "vae_half_2d_rope_suffix_tokens_unrotated");
}

} // namespace

int main() {
    test_tiling_and_register_tokens();
    test_imagenet_denormalize_and_half_rope();
    return failures == 0 ? 0 : 1;
}
