#pragma once

#include "moss.hpp"
#include "image_projection.hpp"
#include "moss_fp16.hpp"
#include "moss_sampler.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vf::moss {

struct DitConfig {
    int num_layers = 42;
    int hidden = 3072;
    int heads = 24;
    int head_dim = 128;
    int ffn = 8192;
    int latent_channels = 128;
    int time_in_dim = 256;

    static DitConfig from_weights(const Weights& w);
    bool is_stock_layout() const;
};

struct DenoiserContext {
    Array cos;
    Array sin;
    Array text;

    DenoiserContext() : cos(0.0f), sin(0.0f), text(0.0f) {}
};

DenoiserContext build_denoiser_context(
    const Weights& w,
    const DitConfig& cfg,
    const Array& encoded,
    int height,
    int width);

struct Modulation {
    Array time;
    Array shift1;
    Array scale1;
    Array gate1;
    Array shift2;
    Array scale2;
    Array gate2;
};

struct DitNormInput {
    Array original;
    std::optional<fp16_nax::PrescaledTensor> prescaled;
    std::optional<image_proj::RotatedQuantActivation> w8a8;
};

struct DitStepCursor {
    bool active = false;
    bool paired = false;
    int next_block = 0;
    int num_layers = 0;
    int split = 0;
    int total = 0;
    int skip_layer = -1;
    int pending_async = 0;
    ProjectionMode projection_mode = ProjectionMode::fp32;
    bool fp16_sdpa = false;
    Array latent;
    Array image;
    Array x;
    std::optional<DitNormInput> pre_norm1;
    std::optional<Modulation> mod;
    bool record_residual = false;
    bool dump_step0 = false;
    float sigma = 0.0f;
    float next_sigma = 0.0f;
    float guidance = 1.0f;

    DitStepCursor() : latent(0.0f), image(0.0f), x(0.0f) {}
};

struct DitStepOutput {
    Array next_latent;
    std::optional<Array> measured_residual;
    std::optional<Array> flow_cond_0;
    std::optional<Array> flow_uncond_0;

    DitStepOutput() : next_latent(0.0f) {}
};

DitStepCursor begin_dit_step(
    const Weights& w,
    const DitConfig& cfg,
    const Array& text_pos,
    const Array* text_neg,
    int pixels,
    const DenoiseOptions& options,
    const Array& latent,
    float sigma,
    float next_sigma,
    float guidance,
    int skip_layer,
    ProjectionMode proj_mode,
    bool fp16_sdpa,
    bool paired,
    bool record_residual,
    bool dump_step0);

bool advance_dit_blocks(
    const Weights& w,
    const DitConfig& cfg,
    const Array& cos_pos,
    const Array& sin_pos,
    const Array* cos_neg,
    const Array* sin_neg,
    int pixels,
    const DenoiseOptions& options,
    DenoiseStats* stats,
    DitStepCursor& cursor,
    int max_blocks,
    int& executed_blocks,
    const std::unordered_map<std::string, fp16_nax::PrescaledTensor>* fp16_cache = nullptr,
    std::vector<Array>* proj_status_flags = nullptr,
    std::vector<Array>* sdpa_ok_flags = nullptr);

Array dit_situ(const Array& packed, const DitConfig& cfg, const DenoiseOptions& options, DenoiseStats* stats);

std::optional<image_proj::RotatedQuantActivation> dit_situ_w8a8(
    const Array& packed, const DitConfig& cfg, const DenoiseOptions& options, ProjectionMode mode);

// SiTU over the separate up and gate projections of a text projection block.
Array text_situ(const Array& up, const Array& gate);

std::pair<Array, Array> qk_norm_rope_fused(
    const Array& qkv,
    const Array& q_norm_weight,
    const Array& k_norm_weight,
    const Array& cosine,
    const Array& sine,
    const DitConfig& cfg,
    mx::StreamOrDevice stream = {},
    bool round_norm = true);

// Write contiguous [1, H, N, D] outputs on the vectorized SDPA route.
std::pair<Array, Array> qk_norm_rope_fused(
    const Array& qkv, const Array& q_norm_weight, const Array& k_norm_weight,
    const Array& cosine, const Array& sine, const DitConfig& cfg,
    mx::StreamOrDevice stream, bool round_norm, bool out_bhld);

// Return one flat attention output for a batched pair, or separate positive and negative outputs.
std::pair<Array, std::optional<Array>> paired_self_attention(
    const Weights& w, const Array& qkv, const std::string& name,
    const Array& cos_pos, const Array& sin_pos, const Array& cos_neg, const Array& sin_neg,
    const DitConfig& cfg, bool fp16_sdpa, std::vector<Array>* sdpa_ok_flags, bool bf16_fused);

uint64_t moss_dit_situ_vec4_dispatch_count();
uint64_t moss_text_situ_count();
uint64_t moss_qk_norm_rope_vec4_dispatch_count();

DitStepOutput finish_dit_step(
    const Weights& w,
    const DitConfig& cfg,
    int pixels,
    const DenoiseOptions& options,
    DenoiseStats* stats,
    DitStepCursor& cursor);

Array run_predicted_residual_step(
    const Weights& w,
    const DitConfig& cfg,
    int pixels,
    const DenoiseOptions& options,
    const Array& latent,
    float sigma,
    float next_sigma,
    float guidance,
    bool paired,
    const Array& predicted_pos,
    const Array* predicted_neg,
    bool dump_step0,
    std::optional<Array>* flow_cond_0,
    std::optional<Array>* flow_uncond_0);

enum class NativeDType : int32_t {
    f32 = 0,
    bf16 = 1,
    f16 = 2,
    i8 = 3,
    u8 = 4,
};

enum class NativeLoraOpKind : int32_t {
    low_rank = 0,
    full_weight = 1,
    full_bias = 2,
};

struct NativeTensorBytes {
    const uint8_t* ptr = nullptr;
    size_t byte_len = 0;
    NativeDType dtype = NativeDType::bf16;
    const int* shape = nullptr;
    size_t ndim = 0;
};

struct NativeLoraTensorOp {
    uint32_t target_row_begin = 0;
    uint32_t target_row_end = 0;
    uint32_t lora_row_offset = 0;
    NativeLoraOpKind kind = NativeLoraOpKind::low_rank;
    float effective_scale = 1.0f;
    NativeTensorBytes down;
    NativeTensorBytes up;
    NativeTensorBytes diff;
};

Array array_from_bytes_on_gpu(const NativeTensorBytes& bytes);

Array fuse_tensor_fp32_on_gpu(
    const Array& pristine_base,
    const NativeLoraTensorOp* ops,
    size_t op_count,
    std::optional<mx::Dtype> output_dtype = std::nullopt);

bool is_block_weight_name(std::string_view name);
bool supports_bf16_projections_for_config(const Weights& weights, const DitConfig& cfg);
void materialize_dit_weights_for_config(Weights& weights, const DitConfig& cfg, bool timing);

struct MossRunStepProgress {
    bool done = false;
    bool vae_decoded = false;
    size_t current_step = 0;
    size_t total_steps = 0;
    size_t current_block = 0;
    size_t blocks_per_step = 0;
    size_t blocks_executed_in_call = 0;
};

class MossModel {
public:
    MossModel(
        Weights dit_weights,
        std::optional<Weights> vae_weights,
        std::string vae_path,
        DenoiseOptions options,
        bool precast_f32,
        bool supports_bf16);

    // Construct an empty shell to be populated tensor-by-tensor via `insert_pristine_tensor`
    // and `finalize_dit_weights` (e.g. from `F_NOCACHE` `PristineSource`).
    MossModel(
        std::optional<Weights> vae_weights,
        std::string vae_path,
        DenoiseOptions options,
        bool precast_f32);

    const Weights& dit_weights() const { return dit_weights_; }
    const Weights& vae_weights() const;
    const DitConfig& config() const { return cfg_; }
    const DenoiseOptions& options() const { return options_; }
    bool precast_f32() const { return precast_f32_; }
    bool resident_block_fp32() const { return resident_block_fp32_; }
    bool supports_bf16() const { return supports_bf16_; }

    void set_vae_weights(Weights vae_weights);
    void release_dit_weights();
    void insert_pristine_tensor(const std::string& name, const NativeTensorBytes& bytes);
    void compute_config();
    void finalize_dit_weights(bool use_d1c, bool use_nax_f32_out, bool timing);
    const std::unordered_map<std::string, fp16_nax::PrescaledTensor>* fp16_weight_cache(bool enabled);
    const fp16_nax::PrescaledTensor* prescaled_weight(const std::string& name) const;

    // True when every block weight is resident in its exact form, which a stock replay reads.
    bool has_exact_dit_weights() const;
    // Keep the block weights restored after this call in their exact form until the next FP16 step prescales
    // them again. The owner then restores every DiT tensor from disk. Each restored tensor replaces its FP16
    // copy, so a restore that fails halfway leaves one usable form of every weight. Block weights return in the
    // checkpoint dtype unless the model keeps them resident in FP32.
    void begin_exact_restore();
    void finish_exact_restore();
    void restore_exact_weights(Weights loaded);
    void acquire_exact_replay() { ++active_exact_replays_; }
    void release_exact_replay() {
        if (active_exact_replays_ > 0) {
            --active_exact_replays_;
        }
    }
    size_t active_exact_replays() const { return active_exact_replays_; }

    void gpu_fence() const;
    void restore_pristine_tensor(const std::string& name, const NativeTensorBytes& bytes, bool is_block);
    void apply_lora_to_tensor(
        const std::string& name,
        const NativeTensorBytes& pristine_bytes,
        const NativeLoraTensorOp* ops,
        size_t op_count,
        bool is_block);

private:
    void prescale_block_weight(const std::string& name);
    void prescale_block_weights();

    Weights dit_weights_;
    mutable std::optional<Weights> vae_weights_;
    std::unordered_map<std::string, fp16_nax::PrescaledTensor> fp16_weight_cache_;
    std::string vae_path_;
    DitConfig cfg_;
    DenoiseOptions options_;
    bool precast_f32_;
    bool exact_block_fp32_;
    bool resident_block_fp32_;
    bool supports_bf16_;
    bool exact_blocks_pinned_ = false;
    bool blocks_prescaled_ = false;
    size_t active_exact_replays_ = 0;
};

class MossRun {
public:
    MossRun(
        MossModel& model,
        const Array& positive_encoded,
        const Array* negative_encoded,
        const Array& initial_noise_nchw,
        std::vector<float> sigmas,
        int height_lat,
        int width_lat,
        float guidance,
        int skip_unconditional,
        bool paired,
        bool use_d1c,
        bool use_nax_f32_out,
        size_t fp32_edge_steps,
        float cache_delta,
        bool record_dump,
        bool release_dit_on_finish,
        bool timing,
        Sampler sampler = Sampler::euler,
        bool exact = false);
    ~MossRun();
    MossRun(const MossRun&) = delete;
    MossRun& operator=(const MossRun&) = delete;
    MossRun(MossRun&&) = delete;
    MossRun& operator=(MossRun&&) = delete;

    MossRunStepProgress advance(size_t max_blocks);
    MossRunStepProgress progress() const;
    // Makes `advance` return once after the last denoise step. The next call releases the DiT weights and decodes
    // the image, so a queue can denoise every image before the first decode.
    void pause_before_decode() {
        pause_before_decode_ = true;
        release_dit_on_finish_ = true;
    }
    bool awaits_decode() const { return awaiting_decode_; }
    // Bytes this run holds while it awaits its decode, with or without the first-step flows of a dump.
    size_t paused_bytes(bool record_dump) const;

    const Array& latent() const { return latent_; }
    const Array& image() const;
    bool is_done() const { return done_; }
    // An exact run or a stock replay is waiting for the owner to restore the exact DiT weights
    // (`MossModel::has_exact_dit_weights`).
    bool awaits_exact_weights() const { return awaiting_exact_weights_; }

    double first_step_seconds() const;
    double steady_percentile(double fraction) const;
    size_t full_steps() const { return full_steps_; }
    size_t cached_steps() const { return cached_steps_; }
    size_t probe_fallbacks() const { return probe_fallbacks_; }
    size_t bf16_steps() const { return bf16_steps_; }
    size_t fp16_proj_steps() const { return fp16_proj_steps_; }
    size_t fp16_sdpa_steps() const { return fp16_sdpa_steps_; }
    size_t nonfinite_fallbacks() const { return nonfinite_fallbacks_; }
    const DenoiseStats& stats() const { return stats_; }
    const std::optional<Array>& flow_cond_0() const { return flow_cond_0_; }
    const std::optional<Array>& flow_uncond_0() const { return flow_uncond_0_; }

private:
    MossModel& model_;
    int pixels_;
    std::vector<float> sigmas_;
    size_t total_steps_;
    float guidance_;
    int skip_unconditional_;
    bool paired_cfg_;
    bool use_d1c_;
    bool use_nax_f32_out_;
    bool use_fp16_proj_;
    bool use_fp16_sdpa_;
    bool use_bf16_fused_;
    bool step_disable_fp16_sdpa_ = false;
    bool mixed_ever_used_ = false;
    bool stock_replayed_ = false;
    bool holding_exact_replay_ = false;
    bool awaiting_exact_weights_ = false;
    bool pause_before_decode_ = false;
    bool awaiting_decode_ = false;
    size_t fp32_edge_steps_;
    float cache_delta_;
    bool cache_enabled_;
    bool record_dump_;
    bool release_dit_on_finish_;
    bool timing_;

    DenoiserContext pos_ctx_;
    std::optional<DenoiserContext> neg_ctx_;

    Array initial_noise_nchw_;
    Array latent_;
    Array prev_latent_;
    std::optional<Array> image_;
    DitStepCursor cursor_;
    std::optional<DitStepCursor> neg_cursor_;
    size_t step_index_ = 0;
    bool done_ = false;

    std::vector<double> step_seconds_;
    double current_step_accum_seconds_ = 0.0;
    size_t full_steps_ = 0;
    size_t cached_steps_ = 0;
    size_t probe_fallbacks_ = 0;
    size_t bf16_steps_ = 0;
    size_t fp16_proj_steps_ = 0;
    size_t fp16_sdpa_steps_ = 0;
    size_t nonfinite_fallbacks_ = 0;
    DenoiseStats stats_;
    std::vector<Array> step_proj_status_flags_;
    std::vector<Array> step_sdpa_ok_flags_;
    std::optional<Array> flow_cond_0_;
    std::optional<Array> flow_uncond_0_;
    std::optional<Array> prev_flow_cond_0_;
    std::optional<Array> prev_flow_uncond_0_;

    struct ResidualSample {
        size_t step;
        std::optional<Array> pos;
        std::optional<Array> neg;
    };
    std::vector<ResidualSample> residual_samples_;
    MossSampler sampler_;

    bool residual_ready(size_t step) const;
    std::pair<Array, std::optional<Array>> predict_residual(size_t step) const;
    bool residual_within_delta(const Array& pred_pos, const std::optional<Array>& pred_neg) const;
    void record_residual(size_t step, Array pos, std::optional<Array> neg);
};

} // namespace vf::moss
