#pragma once

// Krea 2 (Raw and Turbo) native C++ engine:
// Qwen3-VL-4B multi-tap language tower, TextFusion + txt_in hoisting,
// 28-layer single-stream 4:1 GQA DiT with Conference-4 W8A8 INT8 support,
// 3-dialect LoRA + diff_b fusion/bypass, and z16 QwenImage VAE decoding.
// Numerical reference: huggingface/diffusers@e502c0c5da (Apache-2.0).

#include "image_projection.hpp"
#include "image_text_encoder.hpp"
#include "text_weights.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vf::krea2 {

inline constexpr std::array<int, 12> kKrea2TapIndices = {
    2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35,
};

struct DitConfig {
    int num_layers = 28;
    int hidden_size = 6144;
    int num_heads = 48;
    int num_kv_heads = 12;
    int head_dim = 128;
    int ffn_size = 16384;
    int text_hidden_size = 2560;
    int text_fusion_num_heads = 20;
    int text_fusion_num_kv_heads = 20;
    int text_fusion_head_dim = 128;
    int text_fusion_ffn_size = 6912;
    int num_layerwise_blocks = 2;
    int num_refiner_blocks = 2;
    int num_taps = 12;
    int timestep_embed_dim = 256;
    int latent_channels = 16;
    int patch_h = 2;
    int patch_w = 2;
    float norm_eps = 1e-5f;
    double rope_theta = 1000.0;
    std::array<int, 3> rope_axes_dim = {32, 48, 48};
};

// Returns the built-in Qwen3-VL-4B preset for Krea 2 (rope_theta = 5000000.0f,
// 35 kept layers, apply_final_norm = false), reading and validating against
// text_encoder/config.json when present.
vf::image_text::Qwen3TextConfig krea2_qwen3vl_config(const std::filesystem::path& text_encoder_path = {});

using LoraBypassMap = std::unordered_map<std::string, std::vector<vf::image_proj::LoraBypass>>;
using DeferredDenseLoraMap = LoraBypassMap;

struct Rope3DTable {
    int half_dim = 0;
    Array cos; // [L_img, 1, head_dim / 2] float32
    Array sin; // [L_img, 1, head_dim / 2] float32

    Rope3DTable() : cos(0.0f), sin(0.0f) {}
};

struct ErSde3StepCoeffs {
    float x_scale = 1.0f;
    float d0_scale = 0.0f;
    float d1_scale = 0.0f;
    float d2_scale = 0.0f;
    float noise_scale = 0.0f;
};

// Normalizes raw single-file (Comfy-Org/Krea-2) or Diffusers Krea 2 DiT tensors
// into canonical keys (blocks.*, txtfusion.*, txtmlp.*, first.*, last.*, tmlp.*, tproj.*),
// preserving .weight_scale and .comfy_quant metadata and failing closed on unknown keys
// or unsupported quantized dtypes.
void normalize_krea2_tensors(const std::unordered_map<std::string, Array>& raw_tensors,
                             Weights& dit_out,
                             DitConfig* cfg_out = nullptr);

// Loads Krea 2 DiT weights from a single .safetensors file or Diffusers directory,
// infers DitConfig from tensor shapes, and validates against config.json when present.
Weights load_krea2_dit_weights(const std::filesystem::path& path, DitConfig& cfg);

// Applies a LoRA safetensors tensor map (Diffusers, Turbo with diff_b, or Style Ref).
// Dense layers are merged statically in FP32 unless deferred_dense_out defers
// unevaluated block weights, while quantized layers receive a LoraBypass entry.
void apply_lora_tensors(Weights& weights,
                        const std::unordered_map<std::string, Array>& lora_tensors,
                        float scale,
                        LoraBypassMap* bypass_out = nullptr,
                        DeferredDenseLoraMap* deferred_dense_out = nullptr);

void apply_lora_file(Weights& weights,
                     const std::filesystem::path& path,
                     float scale,
                     LoraBypassMap* bypass_out = nullptr,
                     DeferredDenseLoraMap* deferred_dense_out = nullptr);

// Zero-centered FP32 RMSNorm: (x_f32 / rms) * (1 + w_f32), cast back to x.dtype().
Array zero_center_rms_norm(const Array& x, const Array& weight, float eps = 1e-5f);

// Tanh-approximated GELU in FP32, cast back to x.dtype().
Array gelu_tanh(const Array& x);

// Symmetric FLUX-style 2x2 patchify [1, C, H, W] -> [H_p * W_p, C * p_h * p_w]
// in (c, p_h, p_w) order and its exact inverse unpatchify.
Array patchify_symmetric(const Array& latent_nchw, int patch_h = 2, int patch_w = 2);
Array unpatchify_symmetric(const Array& tokens, int c, int lat_h, int lat_w,
                           int patch_h = 2, int patch_w = 2);

// Builds interleaved complex-pair 3D RoPE tables for image positions (0, h, w)
// with theta = 1000.0 and axes_dim = [32, 48, 48].
Rope3DTable build_3d_interleaved_rope(int hp, int wp, const DitConfig& cfg);

// Applies interleaved complex-pair RoPE in FP32 to x [L_img, H, D_h].
Array apply_3d_interleaved_rope_fp32(const Array& x, const Rope3DTable& rope);

// Fused BF16 sigmoid gate multiplication on row-contiguous [L, H*D] attention output.
Array attn_sig_gate_fused(const Array& attn_flat, const Array& gate_raw);
uint64_t krea2_attn_sig_gate_dispatch_count();

// Returns false when VESPERFORGE_KREA2_FUSED_ROPE=0 is set in the environment,
// disabling the fused ZeroCenter-QKNorm + 3D interleaved RoPE + BHLD pack kernel.
bool krea2_fused_rope_enabled();

// Fuses zero-centered FP32 Q/K RMSNorm (1 + w), text/image split with identity
// on [0, l_txt), interleaved 3D RoPE on [l_txt, L), and optional [1, H, L, D_h]
// pack into one Metal kernel. Supports GQA (Hq != Hkv) and D_h in {32, 64, 128}.
std::pair<Array, Array> qk_zero_center_norm_3d_interleaved_rope_fused(
    const Array& q,
    const Array& k,
    const Array& q_norm_scale,
    const Array& k_norm_scale,
    const Rope3DTable& rope,
    int l_txt,
    float eps = 1e-5f,
    bool output_bhld = false,
    mx::StreamOrDevice stream = {});

// Sinusoidal timestep embedding [1, dim] in FP32 with [cos, sin] ordering for
// 1000.0f * float(bf16(sigma)).
Array timestep_sinusoidal_cos_sin(float sigma, int dim = 256);

// Runs TextFusion (2 layerwise_blocks, projector, 2 refiner_blocks) + txtmlp (txt_in)
// on compact VLM taps [L_txt, 12, text_hidden_size], returning [L_txt, hidden_size].
Array run_text_fusion_and_txt_in(const Weights& w,
                                 const Array& vlm_taps,
                                 const DitConfig& cfg,
                                 const LoraBypassMap* loras = nullptr);

// Drops txtfusion.* and txtmlp.* weights and bypasses once hoisted outside the loop.
void unload_text_fusion(Weights& w, LoraBypassMap* loras = nullptr);

// Timestep embedding (tmlp) and block modulation (tproj) for one sigma.
struct TimestepMod {
    Array temb;     // [1, D] float32 (used directly by the final layer)
    Array temb_mod; // [1, 6 * D] float32 (used by transformer blocks)

    TimestepMod() : temb(0.0f), temb_mod(0.0f) {}
};

TimestepMod compute_timestep_mod(const Weights& w,
                                 float sigma,
                                 const DitConfig& cfg,
                                 const LoraBypassMap* loras = nullptr);

// Drops tmlp.* and tproj.* weights and bypasses once every step's TimestepMod is evaluated.
void unload_timestep_mlp(Weights& w, LoraBypassMap* loras = nullptr);

// Linear weights of DiT blocks [resident_layers, num_layers) that each step reads again
// from the checkpoint. Every source is an unevaluated load that is only copied, never
// evaluated, so a block holds memory only while it runs. The forward pass reads the next
// block while the current one computes, so at most two streamed blocks are live.
struct DitLayerStream {
    int resident_layers = 0;
    std::vector<std::vector<std::pair<std::string, Array>>> sources; // per block
    std::vector<DeferredDenseLoraMap> block_dense_loras;             // per block
};

// Live activation bytes of one DiT block over seq_rows joint tokens.
size_t dit_activation_bytes(int seq_rows, const DitConfig& cfg);

// Computes the DiT resident-plus-stream byte budget from the Metal working set,
// reserving extra OS and allocator headroom on low-memory (<= 16 GiB) working sets
// and ramping monotonically to 88% on 32 GB+ hosts.
size_t krea2_resident_budget_bytes(size_t working_set);

// Returns how many leading DiT blocks stay resident so that the weights, two streamed
// blocks and activation_bytes fit in budget_bytes. Returns num_layers when every block
// fits. Only block weights that are still unevaluated loads can stream.
int dit_resident_layers(const Weights& w,
                        const DitConfig& cfg,
                        size_t activation_bytes,
                        size_t budget_bytes,
                        const DeferredDenseLoraMap* deferred_dense = nullptr,
                        const LoraBypassMap* bypass_loras = nullptr);

// Moves the unevaluated block weights of blocks >= resident_layers from w into the stream,
// merging resident deferred dense LoRAs layer by layer and attaching streamed ones.
DitLayerStream split_streamed_layers(Weights& w,
                                     const DitConfig& cfg,
                                     int resident_layers,
                                     DeferredDenseLoraMap* deferred_dense = nullptr);

// Runs the DiT for one condition with a precomputed TimestepMod, reading blocks
// >= stream->resident_layers from the stream when it is set.
Array dit_forward_with_mod(const Weights& w,
                           const Array& latent_nchw,
                           const Array& txt_cond,
                           const Rope3DTable& rope,
                           const TimestepMod& tm,
                           const DitConfig& cfg,
                           const LoraBypassMap* loras = nullptr,
                           const DitLayerStream* stream = nullptr);

// Runs one Krea 2 DiT step for a single condition (txt_cond: [L_txt, hidden_size]).
Array dit_forward_step(const Weights& w,
                       const Array& latent_nchw,
                       const Array& txt_cond,
                       const Rope3DTable& rope,
                       float sigma,
                       const DitConfig& cfg,
                       const LoraBypassMap* loras = nullptr);

// Runs paired conditional and unconditional forward passes sharing timestep
// modulation. Fully resident runs overlap branches with vf::async_eval;
// streamed runs evaluate v_cond first so at most two streamed blocks are live.
std::pair<Array, Array> dit_forward_pair(const Weights& w,
                                         const Array& latent_nchw,
                                         const Array& cond_txt,
                                         const Array& uncond_txt,
                                         const Rope3DTable& rope,
                                         const TimestepMod& tm,
                                         const DitConfig& cfg,
                                         const LoraBypassMap* loras = nullptr,
                                         const DitLayerStream* stream = nullptr);

Array euler_step(const Array& x, const Array& velocity, float sigma, float sigma_next);

Array er_sde3_step(const Array& x,
                   const Array& d0,
                   const std::optional<Array>& d1,
                   const std::optional<Array>& d2,
                   const ErSde3StepCoeffs& coeffs,
                   const std::optional<Array>& unit_noise = std::nullopt);

} // namespace vf::krea2

extern "C" {
struct VfKrea2Lora {
    const char* path;
    float scale;
};
struct VfKrea2ErSde3StepCoeffs {
    float x_scale;
    float d0_scale;
    float d1_scale;
    float d2_scale;
    float noise_scale;
};
struct VfKrea2Request {
    const char* text_encoder;
    const char* transformer;
    const char* vae;
    const char* output;
    const char* noise_path;
    const char* dump_stages_dir;
    const uint32_t* pos_ids;
    size_t pos_ids_len;
    size_t pos_prefix_drop;
    const uint32_t* neg_ids;
    size_t neg_ids_len;
    size_t neg_prefix_drop;
    const float* sigmas;
    size_t sigmas_len;
    const VfKrea2ErSde3StepCoeffs* er_sde3_coeffs;
    size_t er_sde3_len;
    const VfKrea2Lora* loras;
    size_t loras_len;
    uint32_t width;
    uint32_t height;
    uint32_t steps;
    uint32_t sampler_kind;
    float krea_guidance_scale;
    uint64_t seed;
};
struct VfKrea2Receipt {
    double encode_seconds;
    double denoise_seconds;
    double decode_seconds;
    double total_seconds;
    int32_t dit_layers;
    int32_t text_layers;
    int32_t quantized_dit_layers;
    int32_t quantized_text_layers;
    int32_t resident_dit_layers;
};
struct VfKrea2Run;
enum VfKrea2RunStage : uint32_t {
    VF_KREA2_STAGE_ENCODE_TEXT = 0,
    VF_KREA2_STAGE_PREPARE_DIT = 1,
    VF_KREA2_STAGE_WARM_RESIDENT_DIT = 2,
    VF_KREA2_STAGE_DENOISE_STEP = 3,
    VF_KREA2_STAGE_DECODE_VAE = 4,
    VF_KREA2_STAGE_DONE = 5,
};
enum VfKrea2HostDType : uint32_t {
    VF_KREA2_DTYPE_F32 = 0,
    VF_KREA2_DTYPE_BF16 = 1,
    VF_KREA2_DTYPE_F16 = 2,
    VF_KREA2_DTYPE_I8 = 3,
    VF_KREA2_DTYPE_U8 = 4,
    VF_KREA2_DTYPE_I32 = 5,
};
struct VfKrea2HostTensor {
    const char* name;
    const uint8_t* data;
    size_t data_len;
    const int32_t* shape;
    size_t ndim;
    uint32_t dtype;
};
struct VfKrea2RunStep {
    uint32_t stage;
    uint32_t step_index;
    uint32_t total_steps;
    bool done;
};
int vf_krea2_run_new(const VfKrea2Request* req, VfKrea2Run** out_run, char* error, size_t error_cap) noexcept;
int vf_krea2_run_step(VfKrea2Run* run,
                      VfKrea2RunStep* out_step,
                      VfKrea2Receipt* out_receipt,
                      char* error,
                      size_t error_cap) noexcept;
int vf_krea2_run_warm_dit_layer(VfKrea2Run* run,
                                uint32_t layer_index,
                                const VfKrea2HostTensor* tensors,
                                size_t tensors_len,
                                VfKrea2RunStep* out_step,
                                VfKrea2Receipt* out_receipt,
                                char* error,
                                size_t error_cap) noexcept;
int vf_krea2_run_resident_layers_materialized(const VfKrea2Run* run,
                                              int32_t* out_materialized,
                                              int32_t* out_resident) noexcept;
int vf_krea2_run_take_rgb8(VfKrea2Run* run,
                           uint8_t* dst,
                           size_t dst_cap,
                           size_t* out_len,
                           uint32_t* out_width,
                           uint32_t* out_height,
                           VfKrea2RunStep* out_step,
                           char* error,
                           size_t error_cap) noexcept;
void vf_krea2_run_free(VfKrea2Run* run) noexcept;
int vf_krea2_generate(const VfKrea2Request* req, VfKrea2Receipt* receipt, char* error, size_t error_cap) noexcept;
}

namespace vf::krea2 {

// Test helper: injects host tensors into a fresh lazy DiT load and returns the
// remaining unevaluated Load tensor count in `layer_index`.
size_t count_unevaluated_dit_layer_tensors_after_inject(
    const std::filesystem::path& dit_path,
    int layer_index,
    const VfKrea2HostTensor* tensors,
    size_t tensors_len);

} // namespace vf::krea2
