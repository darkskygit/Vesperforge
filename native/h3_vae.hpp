#pragma once

// 24-layer 2D ViT-VAE decoder for MiniMax-H3-Image with mandatory 256px
// Round-Robin spatial tiling, SwiGLU FFN, half-dim 2D RoPE and ImageNet
// denormalization.
// Numerical reference: huggingface/diffusers@9e047a04 (Apache-2.0).

#include "text_weights.hpp"

#include <array>
#include <filesystem>
#include <vector>

namespace vf::h3 {

struct H3VaeConfig {
    int num_layers = 24;
    int hidden_size = 1024;
    int num_heads = 16;
    int head_dim = 64;
    int ffn_mult = 4;
    int latent_channels = 24;
    int patch_pixels = 16;   // 3 * 16 * 16 = 768 output channels per latent cell
    int num_registers = 4;   // 4 register tokens + 1 zero cls token appended as suffix
    int tile_px = 256;       // mandatory default 256px tile (16x16 latent)
    int overlap_px = 64;     // minimum 64px overlap (4 latent cells)
    float norm_eps = 1e-5f;
    double rope_theta = 100.0;
    double rope_dim_ratio = 0.5; // rotates 32/64 dims, trailing 32 dims pass through
    std::array<float, 3> imagenet_mean = {0.485f, 0.456f, 0.406f};
    std::array<float, 3> imagenet_std = {0.229f, 0.224f, 0.225f};
    std::array<float, 24> latents_mean = {};
    std::array<float, 24> latents_std = {
        1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
        1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
        1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
    };
};

struct H3TilePlan {
    std::vector<int> starts;   // pixel start coordinates (multiples of patch_pixels)
    std::vector<int> lengths;  // pixel tile lengths
    std::vector<int> overlaps; // pixel overlaps between adjacent tiles
};

// Loads ViT-VAE decoder and post_quant_conv weights from a file or directory.
Weights load_h3_vae_weights(const std::filesystem::path& path);

// Builds center-aligned [-1, 1) 2D RoPE cos/sin tables [n_total, 1, rotary_dim / 2]
// scaled by 2 * pi with theta = 100.0 and rope_dim_ratio = 0.5. Suffix tokens
// (register_tokens + cls_token) receive (0, 0) positions.
std::pair<Array, Array> build_h3_vae_2d_rope(int h_lat, int w_lat, int suffix_tokens,
                                             int head_dim, double rope_dim_ratio = 0.5,
                                             double theta = 100.0);

// Computes Diffusers round-robin tile layout in pixel space aligned to patch_pixels.
H3TilePlan h3_vae_split_tiles(int length_px, int tile_px, int min_overlap_px, int patch_pixels = 16);

// Applies ImageNet denormalization (x * std + mean, clipped to [0, 1]) to a
// [H, W, 3] FP32 tensor.
Array h3_imagenet_denormalize(const Array& raw_hwc,
                              std::array<float, 3> mean = {0.485f, 0.456f, 0.406f},
                              std::array<float, 3> std = {0.229f, 0.224f, 0.225f});

// Decodes a single latent tile [1, C, h_lat, w_lat] through post_quant_conv
// and the 2D ViT decoder to raw pre-denorm [h_px, w_px, 3] FP32.
Array h3_vae_decode_tile(const Weights& w, const Array& tile_latent, const H3VaeConfig& cfg = {});

// Decodes a full latent [1, 24, H_lat, W_lat] using 24-channel latents_mean/std
// denormalization, 256px (>= 64px overlap) Round-Robin spatial tiling, and
// ImageNet denormalization. Returns [H_px, W_px, 3] float32 in [0, 1].
Array h3_vae_decode(const Weights& w, const Array& latent, const H3VaeConfig& cfg = {});

// Fused FP32 weightless RMSNorm, partial 2D RoPE, and SDPA head packing
// [tiles * N, H, 64] -> [tiles, H, N, 64]. Every tile uses the same N rows of cos_t and sin_t.
Array h3_vae_qk_norm_partial_rope_pack(const Array& x, const Array& cos_t, const Array& sin_t, float eps,
                                       int tiles = 1);

// Fused FP32 packed SwiGLU for [N, 2 * ffn_inner] -> [N, ffn_inner].
Array h3_vae_packed_swiglu(const Array& uv, int ffn_inner);

// Compiled FP32 bias, scale, and residual add x + (mm + bias) * scale.
Array h3_vae_bias_scale_residual(const Array& x, const Array& mm, const Array& bias, const Array& scale);

uint64_t h3_vae_qk_norm_rope_hits() noexcept;
uint64_t h3_vae_packed_swiglu_hits() noexcept;
uint64_t h3_vae_fused_residual_hits() noexcept;
// Counts ViT passes that decode more than one tile.
uint64_t h3_vae_tile_batch_hits() noexcept;

} // namespace vf::h3
