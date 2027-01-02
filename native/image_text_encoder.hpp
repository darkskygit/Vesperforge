#pragma once

// Shared Qwen3 language-tower encoder for image pipelines.
// Numerical reference: huggingface/diffusers (Apache-2.0) and
// Hugging Face Transformers Qwen3 and Qwen3-VL backbones (Apache-2.0).

#include "text_weights.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace vf::image_text {

struct Qwen3TextConfig {
    int num_layers = 28;
    int hidden_size = 1024;
    int num_heads = 16;
    int num_kv_heads = 8;
    int head_dim = 128;
    int ffn_size = 3072;
    float rms_eps = 1e-6f;
    float rope_theta = 1000000.0f;
    std::array<int, 3> mrope_section = {24, 20, 20};
    bool apply_final_norm = true;
};

// Returns true when a checkpoint tensor belongs to embed_tokens,
// layers[0..keep_layers-1], or norm.weight (only when keep_final_norm is true).
// Preserves .weight_scale and .comfy_quant metadata for int8_convrot weights
// and skips layers[keep_layers..], lm_head.* and visual.* tensors.
bool should_keep_qwen3_tensor(std::string_view name, int keep_layers, bool keep_final_norm);

// Loads only kept Qwen3 language-tower tensors from a single .safetensors file
// or a directory of shards (validating index shard filenames against traversal).
Weights load_qwen3_weights(const std::filesystem::path& path, int keep_layers, bool keep_final_norm);

// Builds the interleaved 3D M-RoPE axis selector of length head_dim / 2.
Array build_interleaved_mrope_axes(std::array<int, 3> mrope_section);

// Applies full-dimension interleaved 3D M-RoPE to x [L, H, head_dim] using
// positions [L, 3]. When all three columns match (p, p, p), this reduces
// identically to 1D Split-Half RoPE.
Array apply_interleaved_mrope(const Array& x, const Array& positions,
                              std::array<int, 3> mrope_section, float rope_theta);

// Applies Q/K RMSNorm, interleaved M-RoPE, and SDPA head-major pack
// [L, H, D] -> [1, H, L, D].
Array qk_norm_mrope_pack(const Array& x, const Array& norm_w,
                         const Array& cosine, const Array& sine, float eps);

uint64_t qk_norm_mrope_pack_hit_count() noexcept;
void reset_qk_norm_mrope_pack_hit_count() noexcept;

uint64_t image_text_stream_run_count() noexcept;
void reset_image_text_stream_run_count() noexcept;

// Set VESPERFORGE_IMAGE_TEXT_EMBED_STREAM=0 to disable row-only F_NOCACHE lookup for A/B runs.
uint64_t image_text_embed_disk_hit_count() noexcept;
void reset_image_text_embed_disk_hit_count() noexcept;

// Returns true when kept text-encoder weights plus resident weights and 1 GiB
// of activation headroom exceed the device memory budget. Set
// VESPERFORGE_IMAGE_TEXT_STREAM=1 or 0 to force streaming or resident loading.
bool should_stream_qwen3_text_encoder(size_t kept_weight_bytes,
                                      size_t working_set_bytes,
                                      uint64_t host_memory_bytes,
                                      size_t resident_bytes = 0);

// Encodes bare token IDs [0..rows-1] through layers [0..cfg.num_layers-1],
// optionally applying the final RMSNorm according to cfg.apply_final_norm.
Array encode_qwen3_text(const Weights& w, std::span<const uint32_t> token_ids,
                        const Qwen3TextConfig& cfg = {});

// Same as encode_qwen3_text with explicit [L, 3] int32 positions.
Array encode_qwen3_with_positions(const Weights& w, std::span<const uint32_t> token_ids,
                                  const Array& positions, const Qwen3TextConfig& cfg = {});

// Encodes token IDs with explicit [L, 3] int32 positions and returns hidden
// states at the requested Hugging Face hidden_states tap indices (tap 0 is
// embed_tokens output and tap l + 1 is layers.{l} output).
std::vector<Array> encode_qwen3_taps(const Weights& w, std::span<const uint32_t> token_ids,
                                     const Array& positions, std::span<const int> tap_indices,
                                     const Qwen3TextConfig& cfg = {});

struct Qwen3EncodeRequest {
    std::span<const uint32_t> token_ids;
    std::optional<Array> positions;
};

struct Qwen3EncodeStats {
    int quantized_layers = 0;  // count of layers containing >=1 int8_convrot projection
    bool streamed = false;
};

// Cooperative stepped Qwen3 batch tap encoder that reuses shard selection,
// row-only F_NOCACHE DiskEmbed lookup, and per-layer streaming across ticks.
class Qwen3BatchEncoder {
public:
    Qwen3BatchEncoder(const std::filesystem::path& path,
                      std::span<const Qwen3EncodeRequest> requests,
                      std::span<const int> tap_indices,
                      const Qwen3TextConfig& cfg = {},
                      size_t resident_bytes = 0);
    ~Qwen3BatchEncoder();
    Qwen3BatchEncoder(Qwen3BatchEncoder&&) noexcept;
    Qwen3BatchEncoder& operator=(Qwen3BatchEncoder&&) noexcept;

    bool step(int max_layers);
    int next_layer() const noexcept;
    int num_layers() const noexcept;
    Qwen3EncodeStats stats() const noexcept;
    std::vector<std::vector<Array>> take_results();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Path-based entry points using uncached PinnedFdReader lazy loads and adaptive
// per-layer streaming when kept weights exceed the device memory budget.
std::vector<std::vector<Array>> encode_qwen3_taps_batch_from_path(
    const std::filesystem::path& path,
    std::span<const Qwen3EncodeRequest> requests,
    std::span<const int> tap_indices,
    const Qwen3TextConfig& cfg = {},
    size_t resident_bytes = 0,
    Qwen3EncodeStats* stats_out = nullptr);

std::vector<Array> encode_qwen3_taps_from_path(const std::filesystem::path& path,
                                               std::span<const uint32_t> token_ids,
                                               const Array& positions,
                                               std::span<const int> tap_indices,
                                               const Qwen3TextConfig& cfg = {},
                                               size_t resident_bytes = 0);

Array encode_qwen3_with_positions_from_path(const std::filesystem::path& path,
                                            std::span<const uint32_t> token_ids,
                                            const Array& positions,
                                            const Qwen3TextConfig& cfg = {},
                                            size_t resident_bytes = 0);

Array encode_qwen3_text_from_path(const std::filesystem::path& path,
                                  std::span<const uint32_t> token_ids,
                                  const Qwen3TextConfig& cfg = {},
                                  size_t resident_bytes = 0);

} // namespace vf::image_text
