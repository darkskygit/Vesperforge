#pragma once

// Staged sequential execution handle for MiniMax-H3-Image.
// Numerical reference: huggingface/diffusers@9e047a04 (Apache-2.0).

#include "h3_dit.hpp"
#include "h3_qwen3vl.hpp"
#include "h3_vae.hpp"

#include <cstddef>
#include <cstdint>

namespace vf::h3 {

enum class H3RunStage : int32_t {
    EncodeText = 0,
    PrepareDit = 1,
    DenoiseStep = 2,
    DecodeVae = 3,
    Done = 4,
};

struct H3RunRequest {
    const char* text_encoder;
    const char* transformer;
    const char* vae;
    const char* noise_file;
    const char* dump_stages_dir;
    const uint32_t* token_ids;
    size_t token_count;
    const int32_t* token_tags;
    const float* sigmas;
    size_t sigma_count;
    const float* latents_mean;
    const float* latents_std;
    int32_t width;
    int32_t height;
    uint64_t seed;
};

struct H3RunStep {
    H3RunStage stage;
    uint32_t step_index;
    uint32_t total_steps;
    uint32_t width;
    uint32_t height;
    bool done;
};

struct H3ImageReceipt {
    double total_seconds;
    double encode_seconds;
    double denoise_seconds;
    double decode_seconds;
    size_t steps;
};

// Creates an H3Run instance with custom model configs for synthetic C++ tests.
void* create_h3_run_with_configs(
    const H3RunRequest& req,
    const Qwen3VlConfig& enc_cfg,
    const H3DitConfig& dit_cfg,
    const H3VaeConfig& vae_cfg);

} // namespace vf::h3

extern "C" {

int vf_h3_run_new(
    const vf::h3::H3RunRequest* req,
    void** out_run,
    char* error,
    size_t error_cap) noexcept;

int vf_h3_run_step(
    void* run,
    vf::h3::H3RunStep* out_step,
    char* error,
    size_t error_cap) noexcept;

int vf_h3_run_take_rgb8(
    void* run,
    uint8_t** out_data,
    size_t* out_len,
    uint32_t* out_width,
    uint32_t* out_height,
    vf::h3::H3RunStep* out_step,
    char* error,
    size_t error_cap) noexcept;

void vf_h3_free_u8_buf(uint8_t* ptr) noexcept;

int vf_h3_run_write_png(
    void* run,
    const char* output_path,
    vf::h3::H3ImageReceipt* out_receipt,
    char* error,
    size_t error_cap) noexcept;

void vf_h3_run_free(void* run) noexcept;

} // extern "C"
