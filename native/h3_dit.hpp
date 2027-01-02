#pragma once

// 50-layer single-stream DiT backbone for MiniMax-H3-Image.
// Numerical reference: huggingface/diffusers@9e047a04 (Apache-2.0) and
// sgl-project/sglang@4c7038ea (Apache-2.0, AdaLN precomputation cache).

#include "text_weights.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace vf::h3 {

struct H3DitFusedHitCounts {
    uint64_t rms_adaln = 0;
    uint64_t gated_residual = 0;
    uint64_t gated_residual_rms_adaln = 0;
    uint64_t qk_norm_partial_rope_pair = 0;
    uint64_t packed_swiglu = 0;
};

H3DitFusedHitCounts h3_dit_fused_hit_counts() noexcept;
void reset_h3_dit_fused_hit_counts() noexcept;
void set_h3_rms_adaln_wide_qualified_override_for_test(std::optional<bool> value) noexcept;
bool h3_rms_adaln_wide_qualified_for_test(int d);

// Fused 0-ULP H3 DiT helpers (fall back to stock MLX when VESPERFORGE_H3_DIT_FUSED=0,
// on CPU, or on unsupported dtypes and shapes).
Array h3_rms_adaln_dual(const Array& x, const Array& norm_w,
                        const Array& g_txt, const Array& b_txt,
                        const Array& g_img, const Array& b_img,
                        int n_txt, float eps);
Array h3_gated_residual_dual(const Array& x, const Array& delta,
                             const Array& a_txt, const Array& a_img, int n_txt);
std::pair<Array, Array> h3_gated_residual_rms_adaln_dual(
    const Array& x, const Array& delta,
    const Array& a_txt, const Array& a_img,
    const Array& norm_w,
    const Array& g_txt, const Array& b_txt,
    const Array& g_img, const Array& b_img,
    int n_txt, float eps);
std::pair<Array, Array> h3_qk_norm_partial_rope_pack_pair(
    const Array& q, const Array& k,
    const Array& q_norm_w, const Array& k_norm_w,
    const Array& cos_t, const Array& sin_t, float eps);
Array h3_packed_swiglu(const Array& uv, int ffn_size);
Array h3_packed_swiglu_gate_first(const Array& uv, int ffn_size);

struct H3DitConfig {
    int num_layers = 50;
    int num_refiner_layers = 2;
    int hidden_size = 5376;
    int num_heads = 56;
    int head_dim = 128;
    int ffn_size = 14336;
    int text_dim = 5120;
    int latent_channels = 24;
    int patch_size = 2;
    int time_freq_dim = 256;
    int time_hidden_dim = 5376;
    int time_embed_dim = 2688;
    int num_pdd_heads = 6;
    float rms_eps = 1e-5f;
    double rope_theta = 10000.0;
    int rope_axes_freqs = 16; // 3 * 16 = 48 frequencies -> 96 rotated dims, 32 pass-through
};

struct H3RopeTable {
    Array cos; // [N, 1, 48] float32
    Array sin; // [N, 1, 48] float32
};

// Precomputed modulation tables across unique timesteps. Once populated,
// blocks.{i}.adaln_proj.linear and norm_out.linear are erased from Weights.
struct H3AdalnTable {
    std::vector<float> timesteps;
    std::vector<Array> blocks;   // [num_layers] each [U, 3, 6, D] bfloat16
    Array norm_out;              // [U, 2, D] bfloat16 (index 0: shift, index 1: scale)

    H3AdalnTable() : norm_out(0.0f) {}
    int find_timestep(float t) const;
};

struct H3AdalnCacheKey {
    std::array<uint8_t, 32> weight_digest{};
    std::vector<uint32_t> timestep_bits;
    int num_layers = 0;
    int hidden_size = 0;
    int time_freq_dim = 0;
    int time_hidden_dim = 0;
    int time_embed_dim = 0;

    bool operator==(const H3AdalnCacheKey&) const = default;
};

struct H3AdalnCacheStats {
    uint64_t memory_hits = 0;
    uint64_t disk_hits = 0;
    uint64_t misses = 0;
    uint64_t disk_writes = 0;
    uint64_t disk_rejects = 0;
    uint64_t adaln_tensors_loaded = 0;
    uint64_t adaln_tensors_skipped = 0;
    uint64_t adaln_bytes_loaded = 0;
    uint64_t adaln_bytes_skipped = 0;
};

// Set VESPERFORGE_H3_ADALN_CACHE=0 to disable in-memory and on-disk AdaLN table
// caching for A/B runs.
bool h3_adaln_cache_enabled() noexcept;
H3AdalnCacheStats h3_adaln_cache_stats() noexcept;
void reset_h3_adaln_cache_stats() noexcept;
void clear_h3_adaln_memory_cache() noexcept;

H3AdalnCacheKey make_h3_adaln_cache_key(
    const std::array<uint8_t, 32>& weight_digest,
    const std::vector<float>& unique_timesteps,
    const H3DitConfig& cfg = {});

std::filesystem::path h3_adaln_cache_file_path(
    const std::filesystem::path& cache_dir,
    const H3AdalnCacheKey& key);

std::optional<H3AdalnTable> try_load_h3_adaln_cached(
    const H3AdalnCacheKey& key,
    const std::filesystem::path& cache_dir = {});

bool store_h3_adaln_cached(
    const H3AdalnCacheKey& key,
    const H3AdalnTable& table,
    const std::filesystem::path& cache_dir = {});

// Loads DiT weights from a single .safetensors file or a directory of shards
// using uncached PinnedFdReader lazy loads. Keeps BF16 weights in BF16 without
// FP32 upcasting. When include_adaln is false, skips time_embedder,
// blocks.<0..num_layers>.adaln_proj.linear, and norm_out.linear. When
// finalize_nvfp4 is false, leaves 2D NVFP4 weights unevaluated so streamed
// blocks can be split before finalizing remaining resident layers.
Weights load_h3_dit_weights(
    const std::filesystem::path& path,
    bool include_adaln = true,
    int num_layers = H3DitConfig{}.num_layers,
    bool finalize_nvfp4 = true);

struct H3DitLayerStream {
    int resident_layers = 0;
    bool comfy = false;
    std::vector<std::vector<std::pair<std::string, Array>>> sources;
};

size_t h3_dit_activation_bytes(int seq_rows, const H3DitConfig& cfg = {});
size_t h3_dit_resident_budget_bytes(size_t working_set_bytes);
int h3_dit_resident_layers(const Weights& w, const H3DitConfig& cfg,
                           size_t activation_bytes, size_t budget_bytes);
// Set VESPERFORGE_H3_RESIDENT_LAYERS=0..num_layers to override resident block count.
int resolve_h3_resident_layers(const Weights& w, const H3DitConfig& cfg,
                               size_t activation_bytes);
H3DitLayerStream split_h3_streamed_layers(Weights& w, const H3DitConfig& cfg,
                                          int resident_layers);
Weights materialize_h3_streamed_block(const Weights& w, const H3DitLayerStream& stream,
                                      int layer);

bool is_comfy_h3_dit_weights(const Weights& w) noexcept;
std::string h3_block_prefix(int index, bool comfy);

// Computes sinusoidal timestep embeddings [U, time_freq_dim] in FP32 with
// cos first and sin second, without multiplying t by 1000.
Array h3_timestep_sinusoidal(const std::vector<float>& timesteps, int freq_dim = 256);

// Runs the FP32 time_embedder MLP (time_freq_dim -> time_hidden_dim -> time_embed_dim).
Array h3_time_embed(const Weights& w, const std::vector<float>& timesteps, const H3DitConfig& cfg = {});

// Incremental state for computing H3 AdaLN modulation tables in bounded slices.
struct H3AdalnBuilder {
    H3AdalnTable table;
    Array adaln_in;
    H3DitConfig cfg;
    bool has_rank8 = false;
    bool comfy = false;
    bool unload_projections = true;
    int next_layer = 0;
    bool finished = false;

    H3AdalnBuilder() : adaln_in(0.0f) {}
};

H3AdalnBuilder begin_h3_adaln(Weights& w, const std::vector<float>& unique_timesteps,
                              const H3DitConfig& cfg = {}, bool unload_projections = true);

// Advances AdaLN precomputation by at most max_layers blocks and computes
// norm_out on the final step. Returns true once the table is complete.
bool precompute_h3_adaln_step(H3AdalnBuilder& builder, Weights& w, int max_layers);

// Precomputes all 50-layer AdaLN tables and norm_out tables for the unique
// timesteps, evaluates them, and optionally unloads adaln_proj.linear and
// norm_out.linear from Weights to free 24.34 GiB of BF16 weights.
H3AdalnTable precompute_h3_adaln(Weights& w, const std::vector<float>& unique_timesteps,
                                 const H3DitConfig& cfg = {}, bool unload_projections = true);

// Builds the Partial-96 3D MM-RoPE cos/sin tables using an f64 endpoint=False
// area-invariant [0, 32) spatial grid.
H3RopeTable build_h3_mm_rope(int text_len, int lat_h, int lat_w, const H3DitConfig& cfg = {});

// Applies Partial-96 3D MM-RoPE (c <-> c + 48 half-split pairing, last 32 dims
// pass through) to x [N, H, head_dim].
Array apply_h3_partial_rope(const Array& x, const H3RopeTable& rope, const H3DitConfig& cfg = {});

// Runs context_embedder/condition_proj + 2-layer TokenRefiner (no RoPE, no AdaLN) + final RMSNorm.
Array run_h3_token_refiner(const Weights& w, const Array& prompt_embeds, const H3DitConfig& cfg = {});

// Erases condition_proj/context_embedder and token_refiner weights after prompt refinement.
void erase_h3_token_refiner_weights(Weights& w);

// Runs one single-stream DiT denoising step using either a precomputed
// H3AdalnTable (recommended, adaln_proj already unloaded) or online AdaLN
// projection when adaln_table is nullptr.
// latent: [1, C, lat_h, lat_w] float32 -> returns velocity [1, C, lat_h, lat_w] float32.
Array h3_dit_forward_step(const Weights& w, const Array& latent, const Array& refined_text,
                          const H3RopeTable& rope, float t_img, float t_text, int step_index,
                          const H3AdalnTable* adaln_table, const H3DitConfig& cfg = {},
                          const H3DitLayerStream* stream = nullptr);

} // namespace vf::h3
