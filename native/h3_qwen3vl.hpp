#pragma once

// Truncated 50-layer Qwen3-VL-32B language encoder for MiniMax-H3-Image.
// Thin wrapper over vf::image_text::Qwen3TextConfig with apply_final_norm=false.

#include "image_text_encoder.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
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

bool should_keep_qwen3vl_tensor(std::string_view name, int keep_layers);

Weights load_qwen3vl_weights(const std::filesystem::path& path, int keep_layers = 50);

Array build_interleaved_mrope_axes(std::array<int, 3> mrope_section);

Array apply_interleaved_mrope(const Array& x, const Array& positions,
                              std::array<int, 3> mrope_section, float rope_theta);

Array encode_qwen3vl_text(const Weights& w, std::span<const uint32_t> token_ids,
                          const Qwen3VlConfig& cfg = {});

Array encode_qwen3vl_with_positions(const Weights& w, std::span<const uint32_t> token_ids,
                                    const Array& positions, const Qwen3VlConfig& cfg = {});

Array encode_qwen3vl_text_from_path(const std::filesystem::path& path,
                                    std::span<const uint32_t> token_ids,
                                    const Qwen3VlConfig& cfg = {},
                                    size_t resident_bytes = 0);

} // namespace vf::h3
