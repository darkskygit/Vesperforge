#pragma once

#include "text_weights.hpp"
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace vf::moss {

inline Array silu(const Array& x) {
    return x * mx::sigmoid(x);
}

inline Array linear(const Weights& w, const Array& x, const std::string& prefix) {
    auto y = w.linear(x, prefix);
    return w.has(prefix + ".bias") ? y + w.get(prefix + ".bias") : y;
}

inline Array rms(const Weights& w, const Array& x, const std::string& prefix) {
    return mx::fast::rms_norm(x, w.get(prefix + ".weight"), 1e-6f);
}

inline Array attention_heads(const Array& q, const Array& k, const Array& v, float scale,
                             const std::string& mask = "") {
    const auto pack = [](const Array& a) {
        return mx::transpose(mx::expand_dims(a, 0), {0, 2, 1, 3});
    };
    const auto y = mx::fast::scaled_dot_product_attention(pack(q), pack(k), pack(v), scale, -1, mask);
    return mx::reshape(mx::transpose(y, {0, 2, 1, 3}), {q.shape(0), q.shape(1) * v.shape(-1)});
}

Array encode(const Weights& w, std::span<const uint32_t> ids);
struct DeltanetQkvPrep {
    Array q;
    Array k;
    Array v;
};
DeltanetQkvPrep deltanet_conv1d_qkv_prep(const Array& qkv, const Array& conv_w);
std::pair<Array, Array> deltanet_decay_beta(const Array& a, const Array& b,
                                            const Array& a_log, const Array& dt_bias);
uint64_t text_embed_disk_hit_count() noexcept;
void reset_text_embed_disk_hit_count() noexcept;

uint64_t deltanet_conv1d_qkv_prep_hit_count() noexcept;
void reset_deltanet_conv1d_qkv_prep_hit_count() noexcept;
uint64_t deltanet_decay_beta_hit_count() noexcept;
void reset_deltanet_decay_beta_hit_count() noexcept;
Array deltanet_rms_norm_silu_gate(const Array& out, const Array& z, const Array& norm_w,
                                  float eps = 1e-6f);
uint64_t deltanet_rms_norm_silu_gate_hit_count() noexcept;
void reset_deltanet_rms_norm_silu_gate_hit_count() noexcept;

struct EncodedTextPair {
    Array positive;
    std::optional<Array> negative;

    EncodedTextPair() : positive(0.0f) {}
};

// Queries physical host memory size in bytes via sysctl hw.memsize (0 if unavailable).
uint64_t host_memory_bytes();

// Returns true when holding resident weights plus all MOSS text encoder weights and activation
// headroom would exceed the safe unified-memory budget.
bool should_stream_text_encoder(size_t weight_bytes,
                                size_t working_set_bytes,
                                uint64_t host_memory_bytes,
                                size_t resident_bytes = 0);

// Encodes positive (and optional negative) prompt token IDs from a SafeTensors text encoder
// file using F_NOCACHE row-only embedding reads and layer-by-layer weight release.
EncodedTextPair encode_streaming(const char* path,
                                 std::span<const uint32_t> positive_ids,
                                 std::optional<std::span<const uint32_t>> negative_ids = std::nullopt);

// Encodes positive (and optional negative) prompt token IDs from a SafeTensors text encoder
// file, choosing streaming on low-memory hosts and full-resident loading otherwise.
EncodedTextPair encode_text_file(const char* path,
                                 std::span<const uint32_t> positive_ids,
                                 std::optional<std::span<const uint32_t>> negative_ids = std::nullopt,
                                 size_t resident_bytes = 0);

// Cooperative stepped MOSS text encoder with per-layer streaming and bounded ticks.
class MossTextEncoder {
public:
    MossTextEncoder(const char* path,
                    std::span<const uint32_t> positive_ids,
                    std::optional<std::span<const uint32_t>> negative_ids = std::nullopt);
    ~MossTextEncoder();
    MossTextEncoder(MossTextEncoder&&) noexcept;
    MossTextEncoder& operator=(MossTextEncoder&&) noexcept;
    MossTextEncoder(const MossTextEncoder&) = delete;
    MossTextEncoder& operator=(const MossTextEncoder&) = delete;

    bool step(int max_layers = 2);
    int next_layer() const noexcept;
    int num_layers() const noexcept;
    EncodedTextPair take_result();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
// `finite` is reduced from the unclipped image, so an overflow to +inf or -inf cannot pass as a saturated pixel.
struct DecodedImage {
    Array image;
    Array finite;
};
DecodedImage clip_decoded_image(const Array& unclipped);
DecodedImage decode_image(const Weights& w, const Array& latent);
uint64_t vae_tiled_decode_count() noexcept;
Array vae_upsample_2x(const Array& x);
uint64_t vae_fused_upsample_count() noexcept;
Array vae_bias_add_shortcut(const Array& y, const Array& bias, const Array& shortcut);
uint64_t vae_fused_residual_count() noexcept;

struct DenoiseStats {
    size_t fp32_inputs = 0;
    size_t bf16_inputs = 0;
    size_t compiled_gpu_outputs = 0;
    size_t shared_steps = 0;
    size_t shared_blocks = 0;
    size_t isolated_attentions = 0;
    size_t block_syncs = 0;
    size_t async_evals = 0;
    size_t flow_syncs = 0;
    size_t bf16_projections = 0;
};

struct DenoiseOptions {
    bool compiled_situ;
    bool compiled_residual;
    bool async_blocks;
    bool limited_memory = false;
    bool bf16_fused = false;

    bool bound_high_resolution(int pixels) const {
        return limited_memory && pixels > 4096;
    }
};

enum class ProjectionMode {
    fp32,
    bf16_fused,
};

// A retained sample contains only stack output minus stack input on image
// rows. Text rows participate in full steps and are discarded at readout.
struct StackResidual {
    const Array* predicted = nullptr;
    std::optional<Array>* measured = nullptr;
};

class Denoiser {
public:
    Denoiser(const Weights& weights, const Array& encoded, int height, int width, DenoiseOptions options);
    Array forward(const Array& latent, float sigma, int skip_layer, DenoiseStats* stats,
                  ProjectionMode projection_mode, StackResidual residual) const;
    std::pair<Array, Array> forward_pair(const Denoiser& negative, const Array& latent,
                                        float sigma, int skip_negative, DenoiseStats* stats,
                                        ProjectionMode projection_mode, StackResidual residual) const;

private:
    const Weights& w_;
    int pixels_;
    DenoiseOptions options_;
    Array cos_;
    Array sin_;
    Array text_;
};

} // namespace vf::moss
