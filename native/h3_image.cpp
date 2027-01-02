// Staged sequential text-to-image pipeline for MiniMax-H3-Image.
// Numerical reference: huggingface/diffusers@9e047a04 (Apache-2.0).

#include "h3_image.hpp"
#include "image_io.hpp"
#include "image_projection.hpp"
#include "stream_sync.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vf::h3 {
namespace {

using Clock = std::chrono::steady_clock;

constexpr int kH3EncodeTextLayersPerTick = 2;
constexpr int kH3AdalnLayersPerTick = 4;

enum class H3PrepareState : int32_t {
    InitAndOpenDit = 0,
    PrecomputeAdaln = 1,
    TokenRefinerAndSplit = 2,
};

vf::image_text::Qwen3TextConfig to_text_config(const Qwen3VlConfig& cfg) {
    return vf::image_text::Qwen3TextConfig{
        .num_layers = cfg.num_layers,
        .hidden_size = cfg.hidden_size,
        .num_heads = cfg.num_heads,
        .num_kv_heads = cfg.num_kv_heads,
        .head_dim = cfg.head_dim,
        .ffn_size = cfg.ffn_size,
        .rms_eps = cfg.rms_eps,
        .rope_theta = cfg.rope_theta,
        .mrope_section = cfg.mrope_section,
        .apply_final_norm = false,
    };
}

bool is_h3_block_tensor(std::string_view key, bool comfy) {
    return key.starts_with(comfy ? "blocks." : "transformer_blocks.");
}

int finalize_non_block_nvfp4(Weights& w, bool comfy) {
    std::vector<std::string> stems;
    for (const auto& [key, tensor] : w.tensors) {
        if (is_h3_block_tensor(key, comfy)) {
            continue;
        }
        if (key.size() > 7 && key.compare(key.size() - 7, 7, ".weight") == 0 &&
            tensor.dtype() == mx::uint8) {
            const std::string stem = key.substr(0, key.size() - 7);
            if (vf::image_proj::classify_layer(w, stem) == vf::image_proj::StorageKind::Nvfp4) {
                stems.push_back(stem);
            }
        }
    }
    int finalized = 0;
    for (const auto& stem : stems) {
        finalized += vf::image_proj::finalize_nvfp4_weights_for_prefix(w, stem + ".");
    }
    return finalized;
}

void write_error(char* error, size_t capacity, const char* msg) {
    if (error && capacity > 0) {
        std::snprintf(error, capacity, "%s", msg ? msg : "Unknown MiniMax-H3-Image error");
    }
}

Array load_initial_noise(const std::string& noise_path, uint64_t seed, int c, int lat_h, int lat_w) {
    const mx::Shape expected{1, c, lat_h, lat_w};
    if (noise_path.empty()) {
        return mx::random::normal(expected, mx::float32, mx::random::key(seed));
    }
    const std::filesystem::path p(noise_path);
    if (p.extension() == ".safetensors") {
        auto [tensors, metadata] = mx::load_safetensors(p.string());
        (void)metadata;
        auto it = tensors.find("noise");
        if (it == tensors.end() && tensors.size() == 1) {
            it = tensors.begin();
        }
        if (it == tensors.end()) {
            throw std::runtime_error("Noise safetensors file lacks a 'noise' tensor");
        }
        auto arr = it->second.dtype() == mx::float32 ? it->second : mx::astype(it->second, mx::float32);
        if (arr.shape() != expected) {
            throw std::runtime_error("Noise tensor shape does not match [1, C, height/16, width/16]");
        }
        return arr;
    }

    // Raw little-endian float32 binary file.
    const size_t count = static_cast<size_t>(c) * static_cast<size_t>(lat_h) * static_cast<size_t>(lat_w);
    std::ifstream in(p, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open noise file: " + p.string());
    }
    std::vector<float> buf(count);
    in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(count * sizeof(float)));
    if (!in || static_cast<size_t>(in.gcount()) != count * sizeof(float)) {
        throw std::runtime_error("Raw noise file size does not match expected float32 element count");
    }
    return Array(buf.data(), expected, mx::float32);
}

void push_unique_timestep(std::vector<float>& unique_ts, float t) {
    for (float existing : unique_ts) {
        if (std::fabs(existing - t) <= 1e-6f) {
            return;
        }
    }
    unique_ts.push_back(t);
}

void validate_run_request(const H3RunRequest& req) {
    if (!req.text_encoder || req.text_encoder[0] == '\0' ||
        !req.transformer || req.transformer[0] == '\0' ||
        !req.vae || req.vae[0] == '\0') {
        throw std::invalid_argument("H3 run requires non-empty text_encoder, transformer, and vae paths");
    }
    if (req.width < 32 || req.width > 4096 || req.height < 32 || req.height > 4096 ||
        req.width % 32 != 0 || req.height % 32 != 0) {
        throw std::invalid_argument("Width and height must be multiples of 32 from 32 to 4096");
    }
    if (!req.token_ids || req.token_count == 0 || req.token_count > 4096) {
        throw std::invalid_argument("H3 image generation requires 1 to 4096 prompt tokens");
    }
    if (req.token_tags) {
        for (size_t i = 0; i < req.token_count; ++i) {
            if (req.token_tags[i] != 1) {
                throw std::invalid_argument("H3 text-to-image requires all token_tags to be 1");
            }
        }
    }
    if (!req.sigmas || req.sigma_count != 7 || req.sigmas[0] != 1.0f ||
        req.sigmas[req.sigma_count - 1] != 0.0f) {
        throw std::invalid_argument("H3 image generation requires the 6-step PDD schedule (7 sigma values)");
    }
    for (size_t i = 0; i + 1 < req.sigma_count; ++i) {
        if (!std::isfinite(req.sigmas[i]) || !std::isfinite(req.sigmas[i + 1]) ||
            req.sigmas[i] <= req.sigmas[i + 1]) {
            throw std::invalid_argument("H3 sigma schedule must be finite and strictly decreasing");
        }
    }
    if (!req.latents_mean || !req.latents_std) {
        throw std::invalid_argument("H3 image generation requires 24-channel VAE latents_mean and latents_std");
    }
    for (size_t i = 0; i < 24; ++i) {
        if (!std::isfinite(req.latents_mean[i]) || !std::isfinite(req.latents_std[i]) ||
            req.latents_std[i] <= 0.0f) {
            throw std::invalid_argument("Invalid non-finite or non-positive VAE latent statistics");
        }
    }
}

class H3Run {
public:
    H3Run(
        const H3RunRequest& req,
        Qwen3VlConfig enc_cfg,
        H3DitConfig dit_cfg,
        H3VaeConfig vae_cfg)
        : text_encoder_path_(req.text_encoder),
          transformer_path_(req.transformer),
          vae_path_(req.vae),
          noise_file_path_(req.noise_file ? req.noise_file : ""),
          dump_stages_dir_(req.dump_stages_dir ? req.dump_stages_dir : ""),
          adaln_cache_dir_(req.adaln_cache_dir ? req.adaln_cache_dir : ""),
          dump_(!dump_stages_dir_.empty()),
          token_ids_(req.token_ids, req.token_ids + req.token_count),
          sigmas_(req.sigmas, req.sigmas + req.sigma_count),
          width_(static_cast<uint32_t>(req.width)),
          height_(static_cast<uint32_t>(req.height)),
          seed_(req.seed),
          total_steps_(static_cast<uint32_t>(req.sigma_count - 1)),
          enc_cfg_(std::move(enc_cfg)),
          dit_cfg_(std::move(dit_cfg)),
          vae_cfg_(std::move(vae_cfg)) {
        std::copy_n(req.latents_mean, 24, vae_cfg_.latents_mean.begin());
        std::copy_n(req.latents_std, 24, vae_cfg_.latents_std.begin());
        if (req.adaln_weight_digest && req.adaln_shards != nullptr && req.adaln_shard_count > 0) {
            const auto captured = transformer_path_.safetensors_files();
            bool shards_match = (captured.size() == req.adaln_shard_count);
            for (size_t i = 0; shards_match && i < captured.size(); ++i) {
                const auto& f = captured[i];
                const auto& s = req.adaln_shards[i];
                if (!s.name || f.name.string() != s.name ||
                    static_cast<uint64_t>(f.device) != s.device ||
                    static_cast<uint64_t>(f.inode) != s.inode ||
                    static_cast<uint64_t>(f.size) != s.size ||
                    static_cast<int64_t>(f.modified.tv_sec) != s.mtime_sec ||
                    static_cast<int64_t>(f.modified.tv_nsec) != s.mtime_nsec ||
                    static_cast<int64_t>(f.changed.tv_sec) != s.ctime_sec ||
                    static_cast<int64_t>(f.changed.tv_nsec) != s.ctime_nsec) {
                    shards_match = false;
                }
            }
            if (shards_match) {
                std::array<uint8_t, 32> digest{};
                std::memcpy(digest.data(), req.adaln_weight_digest, digest.size());
                adaln_weight_digest_ = digest;
            }
        }
        if (dump_) {
            vf::set_default_device(mx::Device::gpu);
            std::vector<int32_t> ids_i32(token_ids_.size());
            for (size_t i = 0; i < token_ids_.size(); ++i) {
                ids_i32[i] = static_cast<int32_t>(token_ids_[i]);
            }
            stage_dump_.emplace(
                "token_ids", Array(ids_i32.data(), {static_cast<int>(ids_i32.size())}, mx::int32));
            if (req.token_tags) {
                stage_dump_.emplace(
                    "token_tags",
                    Array(req.token_tags, {static_cast<int>(req.token_count)}, mx::int32));
            }
        }
    }

    ~H3Run() {
        release_gpu_state();
    }

    H3Run(const H3Run&) = delete;
    H3Run& operator=(const H3Run&) = delete;
    H3Run(H3Run&&) = delete;
    H3Run& operator=(H3Run&&) = delete;

    H3RunStep progress() const noexcept {
        return H3RunStep{
            .stage = stage_,
            .step_index = step_index_,
            .total_steps = total_steps_,
            .width = width_,
            .height = height_,
            .done = stage_ == H3RunStage::Done,
        };
    }

    H3RunStep step() {
        if (failed_) {
            throw std::runtime_error("H3Run cannot step after a failure");
        }
        if (stage_ == H3RunStage::Done) {
            return progress();
        }
        try {
            switch (stage_) {
            case H3RunStage::EncodeText:
                step_encode_text();
                break;
            case H3RunStage::PrepareDit:
                step_prepare_dit();
                break;
            case H3RunStage::WarmResidentDit:
                step_warm_resident_dit();
                break;
            case H3RunStage::DenoiseStep:
                step_denoise();
                break;
            case H3RunStage::DecodeVae:
                step_decode_vae();
                break;
            case H3RunStage::Done:
                break;
            }
        } catch (...) {
            failed_ = true;
            release_gpu_state();
            throw;
        }
        return progress();
    }

    void take_rgb8(
        uint8_t** out_data,
        size_t* out_len,
        uint32_t* out_width,
        uint32_t* out_height,
        H3RunStep* out_step) {
        if (!out_data) {
            throw std::invalid_argument("Null out_data pointer in vf_h3_run_take_rgb8");
        }
        if (failed_) {
            throw std::runtime_error("H3Run failed before producing an RGB8 frame");
        }
        if (stage_ != H3RunStage::Done) {
            throw std::runtime_error("H3Run has not reached Done stage");
        }
        if (rgb8_taken_) {
            throw std::runtime_error("H3Run RGB8 frame was already taken");
        }
        const size_t nbytes = rgb8_.size();
        auto buf = std::make_unique<uint8_t[]>(nbytes);
        if (nbytes > 0) {
            std::memcpy(buf.get(), rgb8_.data(), nbytes);
        }
        std::vector<uint8_t>().swap(rgb8_);
        rgb8_taken_ = true;

        *out_data = buf.release();
        if (out_len) *out_len = nbytes;
        if (out_width) *out_width = width_;
        if (out_height) *out_height = height_;
        if (out_step) *out_step = progress();
    }

    H3ImageReceipt write_png(const char* output_path) {
        if (!output_path || output_path[0] == '\0') {
            throw std::invalid_argument("H3Run PNG output path must not be empty");
        }
        if (failed_) {
            throw std::runtime_error("H3Run failed before producing an image");
        }
        if (stage_ != H3RunStage::Done) {
            throw std::runtime_error("H3Run cannot write PNG before reaching Done stage");
        }
        if (rgb8_taken_) {
            throw std::runtime_error("H3Run RGB8 frame was already taken");
        }
        const auto t0 = Clock::now();
        vf::write_png_rgb8(output_path, vf::Rgb8ImageView{
            rgb8_.data(), static_cast<int>(width_), static_cast<int>(height_)});
        const double write_secs = std::chrono::duration<double>(Clock::now() - t0).count();
        decode_seconds_ += write_secs;
        total_seconds_ = encode_seconds_ + denoise_seconds_ + decode_seconds_;
        return H3ImageReceipt{
            .total_seconds = total_seconds_,
            .encode_seconds = encode_seconds_,
            .denoise_seconds = denoise_seconds_,
            .decode_seconds = decode_seconds_,
            .steps = total_steps_,
        };
    }

    H3ResidentWarmState inspect_warm_state() const {
        H3ResidentWarmState state{};
        state.resident_layers = resident_dit_layers_;
        state.num_layers = dit_cfg_.num_layers;
        if (!dit_weights_.has_value()) {
            return state;
        }
        for (int i = 0; i < resident_dit_layers_; ++i) {
            const std::string prefix = h3_block_prefix(i, dit_comfy_) + ".";
            bool has_tensor = false;
            bool all_available = true;
            for (const auto& [key, tensor] : dit_weights_->tensors) {
                if (key.starts_with(prefix)) {
                    has_tensor = true;
                    if (!tensor.is_available()) {
                        all_available = false;
                        break;
                    }
                }
            }
            if (has_tensor && all_available) {
                ++state.resident_available_layers;
            }
        }
        if (dit_stream_.has_value()) {
            for (int i = resident_dit_layers_; i < dit_cfg_.num_layers; ++i) {
                const auto& sources = dit_stream_->sources[static_cast<size_t>(i)];
                bool any_available = false;
                for (const auto& [key, tensor] : sources) {
                    (void)key;
                    if (tensor.is_available()) {
                        any_available = true;
                        break;
                    }
                }
                if (any_available) {
                    ++state.streamed_available_layers;
                }
            }
        }
        return state;
    }

private:
    void release_gpu_state() noexcept {
        try {
            te_encoder_.reset();
            adaln_builder_.reset();
            cache_key_.reset();
            unique_ts_.clear();
            hidden_50_.reset();
            latents_.reset();
            dit_stream_.reset();
            dit_weights_.reset();
            refined_text_.reset();
            rope_.reset();
            adaln_.reset();
            stage_dump_.clear();
            vf::sync_current_thread_streams();
            mx::clear_cache();
        } catch (...) {
        }
    }

    void step_encode_text() {
        vf::set_default_device(mx::Device::gpu);
        const auto t0 = Clock::now();
        if (!te_encoder_) {
            const auto& path = text_encoder_path_.check();
            const auto qcfg = to_text_config(enc_cfg_);
            const std::array<vf::image_text::Qwen3EncodeRequest, 1> reqs{{
                vf::image_text::Qwen3EncodeRequest{
                    .token_ids = std::span<const uint32_t>(token_ids_),
                    .positions = std::nullopt,
                },
            }};
            const std::array<int, 1> last_tap{qcfg.num_layers};
            te_encoder_ = std::make_unique<vf::image_text::Qwen3BatchEncoder>(
                path, reqs, last_tap, qcfg);
        }
        const bool te_done = te_encoder_->step(kH3EncodeTextLayersPerTick);
        if (!te_done) {
            text_encoder_path_.check();
            encode_seconds_ += std::chrono::duration<double>(Clock::now() - t0).count();
            return;
        }
        auto results = te_encoder_->take_results();
        hidden_50_.emplace(std::move(results[0][0]));
        mx::eval(*hidden_50_);
        text_encoder_path_.check();
        te_encoder_.reset();
        vf::sync_current_thread_streams();
        mx::clear_cache();
        encode_seconds_ += std::chrono::duration<double>(Clock::now() - t0).count();
        if (dump_) {
            stage_dump_.emplace("hidden_states_50", mx::astype(*hidden_50_, mx::float32));
        }
        prepare_state_ = H3PrepareState::InitAndOpenDit;
        stage_ = H3RunStage::PrepareDit;
    }

    void step_prepare_dit() {
        vf::set_default_device(mx::Device::gpu);
        const auto t0 = Clock::now();
        const int lat_h = static_cast<int>(height_ / 16);
        const int lat_w = static_cast<int>(width_ / 16);

        switch (prepare_state_) {
        case H3PrepareState::InitAndOpenDit: {
            latents_.emplace(load_initial_noise(
                noise_file_path_, seed_, dit_cfg_.latent_channels, lat_h, lat_w));
            mx::eval(*latents_);
            if (dump_) {
                stage_dump_.emplace("initial_noise", *latents_);
            }

            // FP32 round-trip timesteps: t_k = f32(1 - f32(sigma_k)), sigma_eff_k = 1 - t_k.
            t_steps_.resize(sigmas_.size());
            sigma_eff_.resize(sigmas_.size());
            for (size_t i = 0; i < sigmas_.size(); ++i) {
                const float s = sigmas_[i];
                const float t = 1.0f - s;
                t_steps_[i] = t;
                sigma_eff_[i] = 1.0f - t;
            }

            unique_ts_.clear();
            for (size_t k = 0; k < total_steps_; ++k) {
                push_unique_timestep(unique_ts_, t_steps_[k]);
            }

            cache_key_.reset();
            std::optional<H3AdalnTable> cached_adaln;
            if (adaln_weight_digest_.has_value() && h3_adaln_cache_enabled()) {
                cache_key_.emplace(make_h3_adaln_cache_key(*adaln_weight_digest_, unique_ts_, dit_cfg_));
                cached_adaln = try_load_h3_adaln_cached(*cache_key_, adaln_cache_dir_);
            }

            if (cached_adaln.has_value()) {
                dit_weights_.emplace(load_h3_dit_weights(
                    transformer_path_.check(), false, dit_cfg_.num_layers, /*finalize_nvfp4=*/false));
                adaln_.emplace(std::move(*cached_adaln));
                should_store_adaln_ = false;
                prepare_state_ = H3PrepareState::TokenRefinerAndSplit;
            } else {
                dit_weights_.emplace(load_h3_dit_weights(
                    transformer_path_.check(), true, dit_cfg_.num_layers, /*finalize_nvfp4=*/false));
                adaln_builder_.emplace(
                    begin_h3_adaln(*dit_weights_, unique_ts_, dit_cfg_, /*unload_projections=*/true));
                should_store_adaln_ = cache_key_.has_value();
                prepare_state_ = H3PrepareState::PrecomputeAdaln;
            }
            transformer_path_.check();
            denoise_seconds_ += std::chrono::duration<double>(Clock::now() - t0).count();
            return;
        }
        case H3PrepareState::PrecomputeAdaln: {
            transformer_path_.check();
            const bool done = precompute_h3_adaln_step(
                *adaln_builder_, *dit_weights_, kH3AdalnLayersPerTick);
            if (done) {
                adaln_.emplace(std::move(adaln_builder_->table));
                adaln_builder_.reset();
                prepare_state_ = H3PrepareState::TokenRefinerAndSplit;
            }
            transformer_path_.check();
            denoise_seconds_ += std::chrono::duration<double>(Clock::now() - t0).count();
            return;
        }
        case H3PrepareState::TokenRefinerAndSplit: {
            transformer_path_.check();
            refined_text_.emplace(run_h3_token_refiner(*dit_weights_, *hidden_50_, dit_cfg_));
            hidden_50_.reset();
            erase_h3_token_refiner_weights(*dit_weights_);
            rope_.emplace(build_h3_mm_rope(static_cast<int>(token_ids_.size()), lat_h, lat_w, dit_cfg_));
            mx::eval(*refined_text_, rope_->cos, rope_->sin);

            const int seq_rows = static_cast<int>(token_ids_.size()) +
                (lat_h / dit_cfg_.patch_size) * (lat_w / dit_cfg_.patch_size);
            resident_dit_layers_ = resolve_h3_resident_layers(
                *dit_weights_, dit_cfg_, h3_dit_activation_bytes(seq_rows, dit_cfg_));
            dit_comfy_ = is_comfy_h3_dit_weights(*dit_weights_);
            dit_stream_.reset();
            if (resident_dit_layers_ < dit_cfg_.num_layers) {
                dit_stream_.emplace(
                    split_h3_streamed_layers(*dit_weights_, dit_cfg_, resident_dit_layers_));
            }
            if (resident_dit_layers_ == 0) {
                finalize_non_block_nvfp4(*dit_weights_, dit_comfy_);
            }

            transformer_path_.check();
            if (should_store_adaln_ && cache_key_.has_value()) {
                store_h3_adaln_cached(*cache_key_, *adaln_, adaln_cache_dir_);
                should_store_adaln_ = false;
            }
            vf::sync_current_thread_streams();
            mx::clear_cache();

            if (dump_) {
                stage_dump_.emplace("token_refiner_out", mx::astype(*refined_text_, mx::float32));
                stage_dump_.emplace("rope_cos", mx::squeeze(rope_->cos, 1));
                stage_dump_.emplace("rope_sin", mx::squeeze(rope_->sin, 1));
            }

            denoise_seconds_ += std::chrono::duration<double>(Clock::now() - t0).count();
            warm_layer_index_ = 0;
            step_index_ = 0;
            stage_ = resident_dit_layers_ > 0 ? H3RunStage::WarmResidentDit
                                              : H3RunStage::DenoiseStep;
            return;
        }
        }
    }

    void step_warm_resident_dit() {
        vf::set_default_device(mx::Device::gpu);
        const auto t0 = Clock::now();
        transformer_path_.check();
        const int layer = warm_layer_index_;
        const std::string blk_prefix = h3_block_prefix(layer, dit_comfy_) + ".";

        std::vector<Array> pending;
        if (layer == 0) {
            finalize_non_block_nvfp4(*dit_weights_, dit_comfy_);
            for (const auto& [key, tensor] : dit_weights_->tensors) {
                if (!is_h3_block_tensor(key, dit_comfy_) && !tensor.is_available()) {
                    pending.push_back(tensor);
                }
            }
        }
        vf::image_proj::finalize_nvfp4_weights_for_prefix(*dit_weights_, blk_prefix);
        for (const auto& [key, tensor] : dit_weights_->tensors) {
            if (key.starts_with(blk_prefix) && !tensor.is_available()) {
                pending.push_back(tensor);
            }
        }
        if (!pending.empty()) {
            mx::eval(pending);
        }
        mx::synchronize();
        mx::clear_cache();

        if (layer + 1 < resident_dit_layers_) {
            const std::string next_prefix = h3_block_prefix(layer + 1, dit_comfy_) + ".";
            std::vector<Array> next_pending;
            for (const auto& [key, tensor] : dit_weights_->tensors) {
                if (!key.starts_with(next_prefix) || tensor.is_available()) {
                    continue;
                }
                if (key.size() > 7 && key.compare(key.size() - 7, 7, ".weight") == 0 &&
                    tensor.dtype() == mx::uint8) {
                    const std::string stem = key.substr(0, key.size() - 7);
                    if (vf::image_proj::classify_layer(*dit_weights_, stem) ==
                        vf::image_proj::StorageKind::Nvfp4) {
                        continue;
                    }
                }
                next_pending.push_back(tensor);
            }
            if (!next_pending.empty()) {
                vf::async_eval(std::move(next_pending));
            }
        }

        transformer_path_.check();
        ++warm_layer_index_;
        if (warm_layer_index_ >= resident_dit_layers_) {
            step_index_ = 0;
            stage_ = H3RunStage::DenoiseStep;
        }
        denoise_seconds_ += std::chrono::duration<double>(Clock::now() - t0).count();
    }

    void step_denoise() {
        vf::set_default_device(mx::Device::gpu);
        const auto t0 = Clock::now();
        const uint32_t k = step_index_;
        {
            if (dit_stream_.has_value()) {
                transformer_path_.check();
            }
            // In T2I, both text and image rows receive t_k (differing by modality tag).
            const auto vel = h3_dit_forward_step(
                *dit_weights_, *latents_, *refined_text_, *rope_, t_steps_[k], t_steps_[k],
                static_cast<int>(k), &*adaln_, dit_cfg_, dit_stream_ ? &*dit_stream_ : nullptr);
            // Positive '+' velocity Euler update: x_{k+1} = x_k + (sigma_eff_k - sigma_eff_{k+1}) * v_k.
            const float dt = sigma_eff_[k] - sigma_eff_[k + 1];
            *latents_ = *latents_ + Array(dt) * vel;
            mx::eval(vel, *latents_);
            if (dit_stream_.has_value() || k == 0) {
                transformer_path_.check();
            }
            if (dump_) {
                stage_dump_.emplace("step_" + std::to_string(k) + "_vel", vel);
                stage_dump_.emplace("step_" + std::to_string(k) + "_latent", *latents_);
            }
        }
        ++step_index_;
        if (step_index_ >= total_steps_) {
            adaln_.reset();
            rope_.reset();
            refined_text_.reset();
            dit_stream_.reset();
            dit_weights_.reset();
            vf::sync_current_thread_streams();
            mx::clear_cache();
            stage_ = H3RunStage::DecodeVae;
        }
        denoise_seconds_ += std::chrono::duration<double>(Clock::now() - t0).count();
    }

    void step_decode_vae() {
        vf::set_default_device(mx::Device::gpu);
        const auto t0 = Clock::now();
        {
            Array rgb_hwc(0.0f);
            {
                Weights vae_weights = load_h3_vae_weights(vae_path_.check());
                rgb_hwc = h3_vae_decode(vae_weights, *latents_, vae_cfg_);
                mx::eval(rgb_hwc);
                vae_path_.check();
            }
            latents_.reset();
            if (!mx::all(mx::isfinite(rgb_hwc)).item<bool>()) {
                throw std::runtime_error("H3 VAE produced non-finite RGB output");
            }
            const int h = rgb_hwc.shape(0);
            const int w = rgb_hwc.shape(1);
            // Match Diffusers decoders.py: (image * 255).clamp(0, 255).to(uint8) truncation.
            const auto u8 = mx::contiguous(mx::astype(
                mx::clip(255.0f * rgb_hwc, Array(0.0f), Array(255.0f)), mx::uint8));
            mx::eval(u8);
            const uint8_t* src = u8.data<uint8_t>();
            const size_t nbytes = static_cast<size_t>(w) * static_cast<size_t>(h) * 3;
            rgb8_.assign(src, src + nbytes);

            if (dump_) {
                stage_dump_.emplace("vae_rgb", rgb_hwc);
                const std::filesystem::path dump_dir(dump_stages_dir_);
                std::filesystem::create_directories(dump_dir);
                mx::save_safetensors((dump_dir / "h3_stages.safetensors").string(), stage_dump_);
                stage_dump_.clear();
            }
        }
        vf::sync_current_thread_streams();
        mx::clear_cache();
        decode_seconds_ += std::chrono::duration<double>(Clock::now() - t0).count();
        total_seconds_ = encode_seconds_ + denoise_seconds_ + decode_seconds_;
        stage_ = H3RunStage::Done;
    }

    StagedCheckpointFiles text_encoder_path_;
    StagedCheckpointFiles transformer_path_;
    StagedCheckpointFiles vae_path_;
    std::string noise_file_path_;
    std::string dump_stages_dir_;
    std::string adaln_cache_dir_;
    std::optional<std::array<uint8_t, 32>> adaln_weight_digest_;
    bool dump_ = false;
    std::vector<uint32_t> token_ids_;
    std::vector<float> sigmas_;
    uint32_t width_ = 0;
    uint32_t height_ = 0;
    uint64_t seed_ = 0;
    uint32_t total_steps_ = 0;
    uint32_t step_index_ = 0;
    H3RunStage stage_ = H3RunStage::EncodeText;
    H3PrepareState prepare_state_ = H3PrepareState::InitAndOpenDit;
    int resident_dit_layers_ = 0;
    int warm_layer_index_ = 0;
    bool dit_comfy_ = false;
    bool should_store_adaln_ = false;
    bool failed_ = false;
    bool rgb8_taken_ = false;

    Qwen3VlConfig enc_cfg_;
    H3DitConfig dit_cfg_;
    H3VaeConfig vae_cfg_;

    std::unique_ptr<vf::image_text::Qwen3BatchEncoder> te_encoder_;
    std::optional<H3AdalnBuilder> adaln_builder_;
    std::optional<H3AdalnCacheKey> cache_key_;
    std::vector<float> unique_ts_;
    std::optional<Array> hidden_50_;
    std::optional<Array> latents_;
    std::optional<Weights> dit_weights_;
    std::optional<H3DitLayerStream> dit_stream_;
    std::optional<Array> refined_text_;
    std::optional<H3RopeTable> rope_;
    std::optional<H3AdalnTable> adaln_;
    std::vector<float> t_steps_;
    std::vector<float> sigma_eff_;
    std::unordered_map<std::string, Array> stage_dump_;
    std::vector<uint8_t> rgb8_;

    double encode_seconds_ = 0.0;
    double denoise_seconds_ = 0.0;
    double decode_seconds_ = 0.0;
    double total_seconds_ = 0.0;
};

} // namespace

void* create_h3_run_with_configs(
    const H3RunRequest& req,
    const Qwen3VlConfig& enc_cfg,
    const H3DitConfig& dit_cfg,
    const H3VaeConfig& vae_cfg) {
    validate_run_request(req);
    return new H3Run(req, enc_cfg, dit_cfg, vae_cfg);
}

H3ResidentWarmState inspect_h3_run_warm_state_for_test(const void* run) {
    if (!run) {
        return H3ResidentWarmState{};
    }
    return static_cast<const H3Run*>(run)->inspect_warm_state();
}

} // namespace vf::h3

extern "C" int vf_h3_run_new(
    const vf::h3::H3RunRequest* req,
    void** out_run,
    char* error,
    size_t error_cap) noexcept {
    using namespace vf::h3;
    try {
        if (!req || !out_run) {
            write_error(error, error_cap, "Null request or out_run pointer");
            return -1;
        }
        *out_run = nullptr;
        validate_run_request(*req);
        *out_run = new H3Run(*req, Qwen3VlConfig{}, H3DitConfig{}, H3VaeConfig{});
        return 0;
    } catch (const std::exception& ex) {
        write_error(error, error_cap, ex.what());
        return -1;
    } catch (...) {
        write_error(error, error_cap, "Unknown non-standard exception creating MiniMax-H3-Image run");
        return -1;
    }
}

extern "C" int vf_h3_run_new_synthetic_for_test(
    const vf::h3::H3RunRequest* req,
    int32_t enc_layers,
    int32_t dit_layers,
    void** out_run,
    char* error,
    size_t error_cap) noexcept {
    using namespace vf::h3;
    try {
        if (!req || !out_run) {
            write_error(error, error_cap, "Null request or out_run pointer");
            return -1;
        }
        *out_run = nullptr;
        validate_run_request(*req);
        const Qwen3VlConfig enc_cfg{
            .num_layers = enc_layers,
            .hidden_size = 64,
            .num_heads = 4,
            .num_kv_heads = 2,
            .head_dim = 16,
            .ffn_size = 128,
            .rms_eps = 1e-6f,
            .rope_theta = 5000000.0f,
            .mrope_section = {4, 2, 2},
        };
        const H3DitConfig dit_cfg{
            .num_layers = dit_layers,
            .num_refiner_layers = 2,
            .hidden_size = 128,
            .num_heads = 2,
            .head_dim = 128,
            .ffn_size = 256,
            .text_dim = 64,
            .latent_channels = 24,
            .patch_size = 2,
            .time_freq_dim = 32,
            .time_hidden_dim = 64,
            .time_embed_dim = 64,
            .num_pdd_heads = 6,
            .rms_eps = 1e-5f,
            .rope_theta = 10000.0,
            .rope_axes_freqs = 16,
        };
        const H3VaeConfig vae_cfg{
            .num_layers = 2,
            .hidden_size = 64,
            .num_heads = 4,
            .head_dim = 16,
            .ffn_mult = 4,
            .latent_channels = 24,
            .patch_pixels = 16,
            .num_registers = 4,
            .tile_px = 256,
            .overlap_px = 64,
            .norm_eps = 1e-5f,
            .rope_theta = 100.0,
            .rope_dim_ratio = 0.5,
        };
        *out_run = new H3Run(*req, enc_cfg, dit_cfg, vae_cfg);
        return 0;
    } catch (const std::exception& ex) {
        write_error(error, error_cap, ex.what());
        return -1;
    } catch (...) {
        write_error(error, error_cap, "Unknown non-standard exception creating synthetic H3 run");
        return -1;
    }
}

extern "C" int vf_h3_run_step(
    void* run,
    vf::h3::H3RunStep* out_step,
    char* error,
    size_t error_cap) noexcept {
    using namespace vf::h3;
    try {
        if (!run) {
            write_error(error, error_cap, "Null H3 run handle");
            return -1;
        }
        const H3RunStep step = static_cast<H3Run*>(run)->step();
        if (out_step) {
            *out_step = step;
        }
        return 0;
    } catch (const std::exception& ex) {
        write_error(error, error_cap, ex.what());
        return -1;
    } catch (...) {
        write_error(error, error_cap, "Unknown non-standard exception stepping MiniMax-H3-Image run");
        return -1;
    }
}

extern "C" int vf_h3_run_take_rgb8(
    void* run,
    uint8_t** out_data,
    size_t* out_len,
    uint32_t* out_width,
    uint32_t* out_height,
    vf::h3::H3RunStep* out_step,
    char* error,
    size_t error_cap) noexcept {
    using namespace vf::h3;
    try {
        if (!run) {
            write_error(error, error_cap, "Null H3 run handle");
            return -1;
        }
        static_cast<H3Run*>(run)->take_rgb8(out_data, out_len, out_width, out_height, out_step);
        return 0;
    } catch (const std::exception& ex) {
        write_error(error, error_cap, ex.what());
        return -1;
    } catch (...) {
        write_error(error, error_cap, "Unknown non-standard exception reading MiniMax-H3-Image RGB8 frame");
        return -1;
    }
}

extern "C" void vf_h3_free_u8_buf(uint8_t* ptr) noexcept {
    delete[] ptr;
}

extern "C" int vf_h3_run_write_png(
    void* run,
    const char* output_path,
    vf::h3::H3ImageReceipt* out_receipt,
    char* error,
    size_t error_cap) noexcept {
    using namespace vf::h3;
    try {
        if (!run) {
            write_error(error, error_cap, "Null H3 run handle");
            return -1;
        }
        const H3ImageReceipt receipt = static_cast<H3Run*>(run)->write_png(output_path);
        if (out_receipt) {
            *out_receipt = receipt;
        }
        return 0;
    } catch (const std::exception& ex) {
        write_error(error, error_cap, ex.what());
        return -1;
    } catch (...) {
        write_error(error, error_cap, "Unknown non-standard exception writing MiniMax-H3-Image PNG");
        return -1;
    }
}

extern "C" void vf_h3_run_free(void* run) noexcept {
    delete static_cast<vf::h3::H3Run*>(run);
}
