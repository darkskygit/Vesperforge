// Synthetic parity suite for the MiniMax-H3-Image single-stream DiT backbone.
//
//   c++ -std=c++20 -O2 -Wall -Wextra -Inative -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" tests/native_h3_dit.cpp \
//     native/h3_dit.cpp -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" \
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

#include <cmath>
#include <cstdint>
#include <cstdio>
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

} // namespace

int main() {
    test_adaln_precompute_and_pdd_heads();
    test_partial_96_rope();
    return failures == 0 ? 0 : 1;
}
