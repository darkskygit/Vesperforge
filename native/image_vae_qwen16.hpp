#pragma once

// Shared 16-channel 8x spatial AutoencoderKLQwenImage decoder collapsed to 2D
// for single-frame (T=1) generation.
// Numerical reference: huggingface/diffusers AutoencoderKLQwenImage (Apache-2.0).

#include "text_weights.hpp"

#include <array>
#include <filesystem>

namespace vf::image_vae16 {

struct Qwen16VaeConfig {
    int z_dim = 16;
    int base_dim = 96;
    std::array<int, 4> dim_mult = {1, 2, 4, 4};
    int num_res_blocks = 2;
    int tile_size = 256;    // Pixel space. Zero disables tiling.
    int tile_overlap = 64;  // Pixel space.
    std::array<float, 16> latents_mean{};
    std::array<float, 16> latents_std = {
        1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
        1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
    };
};

struct Qwen16VaeWeights {
    Weights weights;
    Qwen16VaeConfig config;
};

// Loads a single-file or directory safetensors checkpoint, canonicalizes
// Diffusers and Wan decoder keys, slices 3D CausalConv3d weights to their
// final temporal frame (T=1 2D collapse), skips encoder and time_conv tensors,
// and fails closed on unknown keys.
Qwen16VaeWeights load_qwen16_vae(const std::filesystem::path& path, const Qwen16VaeConfig& cfg = {});

// Same canonicalization and T=1 2D collapse from an in-memory Weights map.
Qwen16VaeWeights load_qwen16_vae_from_weights(const Weights& raw, const Qwen16VaeConfig& cfg = {});

// Decodes a [B, z_dim, H_lat, W_lat] latent to [B, 3, H_lat * 8, W_lat * 8]
// in the VAE weights dtype, applying latents_std / latents_mean and optional
// spatial tiling.
Array decode_qwen16_latent(const Qwen16VaeWeights& vae, const Array& latent_nchw);

// Decodes a [1, z_dim, H_lat, W_lat] latent and converts it on Metal GPU to
// uint8 [H, W, 3] via ((x + 1) * 0.5).clip(0, 1) * 255 + 0.5.
Array decode_qwen16_rgb8(const Qwen16VaeWeights& vae, const Array& latent_nchw);

// Fused 2x nearest-neighbor spatial upsample on NHWC [B, H, W, C] -> [B, 2H, 2W, C].
Array qwen16_upsample2x(const Array& x);

// Fused channel-last RMSNorm (eps=1e-12) and SiLU for BF16 NHWC tensors.
Array qwen16_rms_norm_silu(const Array& x, const Array& gamma);

// Fused channel-last bias add, RMSNorm (eps=1e-12), and SiLU for BF16 NHWC tensors.
Array qwen16_bias_rms_norm_silu(const Array& x, const Array& bias, const Array& gamma);

// Fused (x + bias) + residual for NHWC tensors after an untiled residual block convolution.
Array qwen16_bias_residual(const Array& x, const Array& bias, const Array& residual);

uint64_t qwen16_upsample2x_hits() noexcept;
uint64_t qwen16_rms_norm_silu_hits() noexcept;
uint64_t qwen16_bias_rms_norm_silu_hits() noexcept;
uint64_t qwen16_bias_residual_hits() noexcept;

} // namespace vf::image_vae16
