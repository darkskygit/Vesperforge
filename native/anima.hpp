#pragma once

// Anima text-to-image engine: AnimaTextConditioner (llm_adapter),
// CosmosTransformer3DModel (DiT), native MLX softmax-sink cross-attention,
// dual-domain static FP32 LoRA, and Euler / ER-SDE-3 sampling.
// Numerical reference: huggingface/diffusers@e502c0c5da (Apache-2.0) and
// mflux-community/mflux@a2874f24d1 (MIT).

#include "image_projection.hpp"
#include "text_weights.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vf::anima {

struct ConditionerConfig {
    int num_layers = 6;
    int hidden_size = 1024;
    int num_heads = 16;
    int head_dim = 64;
    int ffn_size = 4096;
    int vocab_size = 32128;
    float rms_eps = 1e-6f;
    double rope_theta = 10000.0;
};

struct DitConfig {
    int num_layers = 28;
    int hidden_size = 2048;
    int num_heads = 16;
    int head_dim = 128;
    int text_dim = 1024;
    int ffn_size = 8192;
    int adaln_rank = 256;
    int latent_channels = 16;
    int patch_h = 2;
    int patch_w = 2;
    int context_pad_len = 512;
    float norm_eps = 1e-6f;
    double rope_theta = 10000.0;
    double rope_scale_t = 1.0;
    double rope_scale_h = 4.0;
    double rope_scale_w = 4.0;
};

enum class LoraDomain {
    All,
    LlmAdapter,
    Dit,
};

struct AnimaLoraBypasses {
    std::unordered_map<std::string, std::vector<vf::image_proj::LoraBypass>> layers;

    std::span<const vf::image_proj::LoraBypass> find(const std::string& prefix) const {
        const auto it = layers.find(prefix);
        if (it == layers.end()) {
            return {};
        }
        return it->second;
    }

    bool empty() const { return layers.empty(); }
};

using AnimaDeferredDenseLoraMap =
    std::unordered_map<std::string, std::vector<vf::image_proj::LoraBypass>>;

struct AnimaDitLayerStream {
    int resident_layers = 0;
    mx::Dtype trunk_dtype = mx::bfloat16;
    std::vector<std::vector<std::pair<std::string, Array>>> sources;
    std::vector<AnimaDeferredDenseLoraMap> block_dense_loras;
};

struct Rope3DTable {
    int half_t = 0;
    int half_spatial = 0;
    Array cos; // [L_img, 1, half_spatial] float32
    Array sin; // [L_img, 1, half_spatial] float32

    Rope3DTable() : cos(0.0f), sin(0.0f) {}
};

struct CrossKvLayer {
    Array k; // [1, H, T_ctx, D_h]
    Array v; // [1, H, T_ctx, D_h]

    CrossKvLayer() : k(0.0f), v(0.0f) {}
};

struct CrossKvCache {
    int valid_tokens = 0;
    int pad_tokens = 0;
    bool use_sink = true;
    std::vector<CrossKvLayer> layers;
};

struct ErSde3StepCoeffs {
    float x_scale = 1.0f;
    float d0_scale = 0.0f;
    float d1_scale = 0.0f;
    float d2_scale = 0.0f;
    float noise_scale = 0.0f;
};

// Loads AnimaTextConditioner weights from either a Diffusers text_conditioner
// directory or a single-file Anima checkpoint (net.llm_adapter.* or
// model.diffusion_model.llm_adapter.*), infers ConditionerConfig from shapes,
// and validates against config.json when present.
Weights load_conditioner_weights(const std::filesystem::path& path, ConditionerConfig& cfg);

// Loads CosmosTransformer3DModel weights from either a Diffusers transformer
// directory or a single-file Anima checkpoint (net.* or
// model.diffusion_model.*), slices 68->64 zero padding-mask columns on patch
// projection, whitelists pos_embedder.* buffers, infers DitConfig dynamically
// (supporting 28L, 40L, and synthetic layer counts), and validates against
// config.json when present.
Weights load_dit_weights(const std::filesystem::path& path, DitConfig& cfg);

// Normalizes a raw tensor map (Diffusers, net.*, or model.diffusion_model.*)
// into canonical DiT and/or llm_adapter weights. Fails closed on unknown keys
// while whitelisting pos_embedder.* buffers.
void normalize_anima_tensors(
    const std::unordered_map<std::string, Array>& raw_tensors,
    Weights* dit_out,
    Weights* cond_out,
    DitConfig* dit_cfg,
    ConditionerConfig* cond_cfg);

// Applies one or more LoRA safetensors files to canonical weights for the
// requested domain. Dense BF16/FP32 layers merge statically in FP32 while
// int8_convrot layers record unrotated LoRA entries in bypasses. Supports
// lora_A/B and lora_down/up, defaults alpha to rank when .alpha is absent,
// and fails closed on unknown or unsupported keys.
void apply_lora_file(Weights& weights, const std::filesystem::path& path, float scale,
                     LoraDomain domain, AnimaLoraBypasses* bypasses = nullptr,
                     AnimaDeferredDenseLoraMap* deferred_dense = nullptr);
void apply_lora_tensors(Weights& weights,
                        const std::unordered_map<std::string, Array>& lora_tensors,
                        float scale, LoraDomain domain,
                        AnimaLoraBypasses* bypasses = nullptr,
                        AnimaDeferredDenseLoraMap* deferred_dense = nullptr);

// Estimates pure denoise activation bytes for one Anima DiT forward pass.
size_t anima_dit_activation_bytes(int seq_rows, const DitConfig& cfg);

// Returns the target DiT resident memory budget for a given GPU working set size.
size_t anima_dit_resident_budget_bytes(size_t working_set);

// Selects how many leading DiT blocks remain resident within budget_bytes,
// accounting for extra_resident_bytes during both prepare and denoise phases,
// a two-block sliding window, and deferred dense LoRA FP32 merge scratch.
// Returns std::nullopt when no feasible resident count fits within budget_bytes.
std::optional<int> anima_dit_resident_layers(
    const Weights& w, const DitConfig& cfg,
    size_t activation_bytes, size_t budget_bytes,
    const AnimaDeferredDenseLoraMap* deferred_dense = nullptr,
    const AnimaLoraBypasses* bypasses = nullptr,
    size_t extra_resident_bytes = 0);

// Resolves the DiT resident layer count from VESPERFORGE_ANIMA_RESIDENT_LAYERS
// when set, or from the active GPU working set otherwise. Throws when auto
// planning finds no feasible resident layer count within budget.
int resolve_anima_resident_layers(const Weights& w, const DitConfig& cfg,
                                  size_t activation_bytes,
                                  const AnimaDeferredDenseLoraMap* deferred_dense = nullptr,
                                  const AnimaLoraBypasses* bypasses = nullptr,
                                  size_t extra_resident_bytes = 0);

// Moves streamable block weights for layers [resident_layers, cfg.num_layers) out
// of `w` into an AnimaDitLayerStream. When merge_resident_loras is true, merges
// resident deferred dense LoRAs into `w` and clears deferred_dense. When false,
// leaves resident entries in deferred_dense for WarmResidentDit to merge in place.
AnimaDitLayerStream split_anima_streamed_layers(
    Weights& w, const DitConfig& cfg, int resident_layers,
    AnimaDeferredDenseLoraMap* deferred_dense = nullptr,
    bool merge_resident_loras = true);

// Exact erf GELU: 0.5 * x * (1 + erf(x / sqrt(2))).
Array exact_gelu(const Array& x);

// 1D split-half RoPE in FP32 for AnimaTextConditioner (q and k in both self
// and cross attention). x: [T, H, D_h].
Array apply_1d_rope_fp32(const Array& x, double theta = 10000.0);

// Runs AnimaTextConditioner in FP32.
// qwen_hidden: [S_qwen, D_cond] (already masked by qwen_mask).
// qwen_mask: [S_qwen] int32 (0 or 1).
// t5_ids: [T_t5] uint32.
// t5_mask: [T_t5] int32 (0 or 1).
// Returns unpadded valid embeddings [T_t5, D_cond] in FP32.
Array run_conditioner(const Weights& w, const Array& qwen_hidden,
                      std::span<const int32_t> qwen_mask,
                      std::span<const uint32_t> t5_ids,
                      std::span<const int32_t> t5_mask,
                      const ConditionerConfig& cfg,
                      const AnimaLoraBypasses* bypasses = nullptr);

// Patchify [1, C, H_lat, W_lat] -> [H_p * W_p, C * p_h * p_w] in (c, p_t, p_h, p_w) order.
Array patchify_latent_64(const Array& latent_nchw, int patch_h = 2, int patch_w = 2);

// Asymmetric unpatchify [H_p * W_p, p_h * p_w * C] in (p_h, p_w, p_t, c) order
// -> [1, C, H_lat, W_lat].
Array unpatchify_latent_asymmetric(const Array& tokens, int c, int lat_h, int lat_w,
                                   int patch_h = 2, int patch_w = 2);

// Builds 3D NTK RoPE cos/sin tables for T=1 (skipping the first d_t identity
// temporal dimensions).
Rope3DTable build_3d_ntk_rope(int hp, int wp, const DitConfig& cfg);

// Applies 3D NTK split-half RoPE in FP32 to x [L_img, H, D_h], leaving the
// first d_t/2 channels of each half untouched (T=1 identity).
Array apply_3d_ntk_rope_fp32(const Array& x, const Rope3DTable& rope);

// Sinusoidal timestep embedding [1, D] in FP32 with [cos, sin] ordering for
// continuous sigma in [0, 1] (never multiplied by 1000).
Array timestep_sinusoidal_cos_sin(float sigma, int dim);

// Returns false when VESPERFORGE_ANIMA_NO_SINK=1 is set in the environment.
bool anima_sink_enabled();

// Returns false when VESPERFORGE_ANIMA_FUSED_ROPE=0 is set in the environment,
// disabling both the fused self-attention QK RMSNorm + 3D NTK RoPE kernel and
// the fused cross-attention Q RMSNorm + FP32 pack kernel.
bool anima_fused_rope_enabled();

// Fuses Q/K RMSNorm and 3D NTK split-half RoPE in one Metal kernel.
// q and k have shape [L_img, H, D_h] with matching dtype (FP32, BF16, or FP16)
// and D_h in {32, 64, 128}. When output_bhld is true, outputs have contiguous
// [1, H, L_img, D_h] layout, or [L_img, H, D_h] otherwise.
std::pair<Array, Array> qk_norm_3d_ntk_rope_fused(
    const Array& q, const Array& k,
    const Array& q_norm_weight, const Array& k_norm_weight,
    const Rope3DTable& rope, float eps,
    bool output_bhld = false,
    mx::StreamOrDevice stream = {});

// Precomputes Cross-Attention K (after k_norm) and V for all DiT layers.
// context_valid: [T_t5, D_text]. When use_sink is true, stores only T_t5
// tokens and records pad_tokens = max(0, context_pad_len - T_t5) for native
// MLX softmax sinks. When use_sink is false, zero-pads context to
// max(T_t5, context_pad_len) and sets pad_tokens = 0.
CrossKvCache precompute_cross_kv(const Weights& w, const Array& context_valid,
                                 const DitConfig& cfg, bool use_sink = true,
                                 const AnimaLoraBypasses* bypasses = nullptr);

// Runs one CosmosTransformer3DModel forward step for a single condition.
// latent: [1, C, H_lat, W_lat] float32 -> velocity [1, C, H_lat, W_lat] float32.
Array dit_forward_step(const Weights& w, const Array& latent_nchw,
                       const CrossKvCache& cross_kv, const Rope3DTable& rope,
                       float sigma, const DitConfig& cfg,
                       const AnimaLoraBypasses* bypasses = nullptr,
                       const AnimaDitLayerStream* stream = nullptr);

// Runs paired conditional and unconditional forward passes sharing timestep
// embedding (t_lora and e_t) computation. Returns {v_cond, v_uncond}.
std::pair<Array, Array> dit_forward_pair(const Weights& w, const Array& latent_nchw,
                                         const CrossKvCache& cond_kv,
                                         const CrossKvCache& uncond_kv,
                                         const Rope3DTable& rope, float sigma,
                                         const DitConfig& cfg,
                                         const AnimaLoraBypasses* bypasses = nullptr,
                                         const AnimaDitLayerStream* stream = nullptr);

// Euler step in FP32: x_next = x + (sigma_next - sigma) * velocity.
Array euler_step(const Array& x, const Array& velocity, float sigma, float sigma_next);

// ER-SDE-3 step in FP32 on GPU using Rust-computed scalar coefficients.
// d0 = x - sigma * velocity is the denoised estimate at current step.
// When coeffs.noise_scale > 0 and unit_noise is provided, adds noise_scale * unit_noise.
Array er_sde3_step(const Array& x, const Array& d0,
                   const std::optional<Array>& d1,
                   const std::optional<Array>& d2,
                   const ErSde3StepCoeffs& coeffs,
                   const std::optional<Array>& unit_noise = std::nullopt);

} // namespace vf::anima

extern "C" {

enum VfAnimaRunStage : int32_t {
    VF_ANIMA_STAGE_ENCODE_TEXT = 0,
    VF_ANIMA_STAGE_ENCODE_CONDITIONER = 1,
    VF_ANIMA_STAGE_PREPARE_DIT = 2,
    VF_ANIMA_STAGE_WARM_RESIDENT_DIT = 3,
    VF_ANIMA_STAGE_DENOISE_STEP = 4,
    VF_ANIMA_STAGE_DECODE_VAE = 5,
    VF_ANIMA_STAGE_DONE = 6,
};

struct VfAnimaRequest {
    const char* text_encoder;
    const char* conditioner;
    const char* transformer;
    const char* vae;
    const char* output;
    const char* noise_file;
    const char* dump_stages_dir;
    const char* const* lora_paths;
    const float* lora_scales;
    size_t lora_count;
    const uint32_t* pos_qwen_ids;
    const int32_t* pos_qwen_mask;
    size_t pos_qwen_len;
    const uint32_t* pos_t5_ids;
    const int32_t* pos_t5_mask;
    size_t pos_t5_len;
    const uint32_t* neg_qwen_ids;
    const int32_t* neg_qwen_mask;
    size_t neg_qwen_len;
    const uint32_t* neg_t5_ids;
    const int32_t* neg_t5_mask;
    size_t neg_t5_len;
    const float* sigmas;
    size_t sigma_count;
    const vf::anima::ErSde3StepCoeffs* er_sde_coeffs;
    int32_t sampler_kind; // 0 = Euler, 1 = ErSde3
    float cfg_scale;
    int32_t width;
    int32_t height;
    uint64_t seed;
};

struct VfAnimaReceipt {
    double total_seconds;
    double encode_seconds;
    double denoise_seconds;
    double decode_seconds;
    size_t steps;
    int32_t dit_layers;
    int32_t conditioner_layers;
};

struct VfAnimaRunStep {
    int32_t stage;
    bool done;
    size_t step_index;
    size_t total_steps;
};

int vf_anima_run_new(const VfAnimaRequest* req, void** out_run,
                     char* error, size_t error_cap) noexcept;
int vf_anima_run_step(void* run, VfAnimaRunStep* out_step,
                      char* error, size_t error_cap) noexcept;
uint8_t* vf_anima_run_take_rgb8(void* run, uint32_t* out_width, uint32_t* out_height,
                                size_t* out_len, char* error, size_t error_cap) noexcept;
void vf_anima_free_u8_buf(uint8_t* ptr) noexcept;
int vf_anima_run_write_png(void* run, const char* output_path,
                           char* error, size_t error_cap) noexcept;
int vf_anima_run_receipt(const void* run, VfAnimaReceipt* out_receipt,
                         char* error, size_t error_cap) noexcept;
void vf_anima_run_free(void* run) noexcept;
int vf_anima_generate(const void* req_ptr, void* receipt_ptr,
                      char* error, size_t error_cap) noexcept;

} // extern "C"
