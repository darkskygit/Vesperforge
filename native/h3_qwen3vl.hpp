#pragma once

// Truncated 50-layer Qwen3-VL-32B language encoder for MiniMax-H3-Image.
// Numerical reference: huggingface/diffusers@9e047a04 (Apache-2.0) and
// Hugging Face Transformers Qwen3-VL text backbone (Apache-2.0).

#include "text_weights.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>

namespace vf::h3 {

struct Qwen3VlConfig {
    int num_layers = 50;
    int hidden_size = 5120;
    int num_heads = 64;
    int num_kv_heads = 8;
    int head_dim = 128;
    int ffn_size = 25600;
    float rms_eps = 1e-6f;
    float rope_theta = 5000000.0f;
    std::array<int, 3> mrope_section = {24, 20, 20};
};

// Returns true when a checkpoint tensor name belongs to the truncated language
// tower (embed_tokens or layers[0..keep_layers-1]). Skips layers[keep_layers..],
// final norm, lm_head and all visual.* tensors.
bool should_keep_qwen3vl_tensor(std::string_view name, int keep_layers);

// Loads only the kept language-tower tensors from a single .safetensors file or
// a Hugging Face directory of shards.
Weights load_qwen3vl_weights(const std::filesystem::path& path, int keep_layers = 50);

// Builds the interleaved 3D M-RoPE axis selector of length head_dim / 2.
// Axis 1 occupies indices 1, 4, 7, ... up to section[1] entries.
// Axis 2 occupies indices 2, 5, 8, ... up to section[2] entries.
// Axis 0 occupies all remaining indices.
Array build_interleaved_mrope_axes(std::array<int, 3> mrope_section);

// Applies full-dimension interleaved 3D M-RoPE to x [L, H, head_dim] using
// positions [L, 3] (t, h, w).
Array apply_interleaved_mrope(const Array& x, const Array& positions,
                              std::array<int, 3> mrope_section, float rope_theta);

// Encodes bare token IDs (no chat template, no BOS/EOS) through layers
// [0..cfg.num_layers-1] and returns the raw output of the last kept layer
// without applying the final RMSNorm.
Array encode_qwen3vl_text(const Weights& w, std::span<const uint32_t> token_ids,
                          const Qwen3VlConfig& cfg = {});

// Same as encode_qwen3vl_text with explicit [L, 3] int32 positions.
Array encode_qwen3vl_with_positions(const Weights& w, std::span<const uint32_t> token_ids,
                                    const Array& positions, const Qwen3VlConfig& cfg = {});

} // namespace vf::h3
