// Synthetic parity and cancellation suite for stepped MiniMax-H3-Image RunHandle.
//
//   c++ -std=c++20 -O2 -Wall -Wextra -Werror -Inative -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" tests/native_h3_run.cpp \
//     native/h3_image.cpp native/h3_dit.cpp native/h3_qwen3vl.cpp native/h3_vae.cpp \
//     native/image_projection.cpp native/image_text_encoder.cpp \
//     -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" \
//     -framework Foundation -framework CoreFoundation -framework CoreGraphics \
//     -framework ImageIO -lmlx -lobjc -o target/native_h3_run
//   target/native_h3_run
//
// 1. Verifies stepped vf_h3_run_step + vf_h3_run_take_rgb8 matches synchronous
//    end-to-end execution at max_abs_diff == 0 (0-pixel-diff), including the
//    Diffusers * 255.0f truncation rounding boundary.
// 2. Verifies mid-run cancellation via vf_h3_run_free after EncodeText,
//    PrepareDit, and DenoiseStep(0) leaves zero MLX active and cache memory.

#include "h3_image.hpp"
#include "metal41_nax.hpp"
#include "stream_sync.hpp"

#include <mlx/memory.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fcntl.h>
#include <filesystem>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

using namespace vf;
using namespace vf::h3;

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what);
    } else {
        std::printf("PASS %s\n", what);
    }
}

constexpr std::array<float, 7> kPddSigmas = {
    1.0f,
    0.9675236940383911f,
    0.8875485062599182f,
    0.75f,
    0.5327739119529724f,
    0.23200887441635132f,
    0.0f,
};

Array synth_bf16(mx::Shape shape, uint32_t seed, float scale = 0.04f) {
    return mx::astype(
        mx::random::normal(shape, mx::float32, 0.0f, scale, mx::random::key(seed)),
        mx::bfloat16);
}

Array synth_f32(mx::Shape shape, uint32_t seed, float scale = 0.04f) {
    return mx::random::normal(shape, mx::float32, 0.0f, scale, mx::random::key(seed));
}

Array synth_norm_bf16(int dim, uint32_t seed) {
    return mx::astype(1.0f + synth_f32({dim}, seed, 0.05f), mx::bfloat16);
}

std::unordered_map<std::string, Array> build_qwen_tensors(const Qwen3VlConfig& cfg, int vocab) {
    std::unordered_map<std::string, Array> m;
    uint32_t seed = 100;
    const std::string root = "model.language_model.";
    m.emplace(root + "embed_tokens.weight", synth_bf16({vocab, cfg.hidden_size}, seed++, 0.1f));
    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string l = root + "layers." + std::to_string(i);
        m.emplace(l + ".input_layernorm.weight", synth_norm_bf16(cfg.hidden_size, seed++));
        m.emplace(l + ".self_attn.q_proj.weight",
                  synth_bf16({cfg.num_heads * cfg.head_dim, cfg.hidden_size}, seed++));
        m.emplace(l + ".self_attn.k_proj.weight",
                  synth_bf16({cfg.num_kv_heads * cfg.head_dim, cfg.hidden_size}, seed++));
        m.emplace(l + ".self_attn.v_proj.weight",
                  synth_bf16({cfg.num_kv_heads * cfg.head_dim, cfg.hidden_size}, seed++));
        m.emplace(l + ".self_attn.o_proj.weight",
                  synth_bf16({cfg.hidden_size, cfg.num_heads * cfg.head_dim}, seed++));
        m.emplace(l + ".self_attn.q_norm.weight", synth_norm_bf16(cfg.head_dim, seed++));
        m.emplace(l + ".self_attn.k_norm.weight", synth_norm_bf16(cfg.head_dim, seed++));
        m.emplace(l + ".post_attention_layernorm.weight", synth_norm_bf16(cfg.hidden_size, seed++));
        m.emplace(l + ".mlp.gate_proj.weight", synth_bf16({cfg.ffn_size, cfg.hidden_size}, seed++));
        m.emplace(l + ".mlp.up_proj.weight", synth_bf16({cfg.ffn_size, cfg.hidden_size}, seed++));
        m.emplace(l + ".mlp.down_proj.weight", synth_bf16({cfg.hidden_size, cfg.ffn_size}, seed++));
    }
    return m;
}

std::unordered_map<std::string, Array> build_dit_tensors(const H3DitConfig& cfg) {
    std::unordered_map<std::string, Array> m;
    uint32_t seed = 500;
    const int d = cfg.hidden_size;
    const int inner = cfg.num_heads * cfg.head_dim;
    const int patch_dim = cfg.latent_channels * cfg.patch_size * cfg.patch_size;

    m.emplace("proj_in.weight", synth_f32({d, patch_dim}, seed++));
    m.emplace("proj_in.bias", synth_f32({d}, seed++, 0.01f));
    m.emplace("context_embedder.weight", synth_bf16({d, cfg.text_dim}, seed++));
    m.emplace("context_embedder.bias", synth_bf16({d}, seed++, 0.01f));
    m.emplace("time_embedder.linear_1.weight", synth_f32({cfg.time_hidden_dim, cfg.time_freq_dim}, seed++));
    m.emplace("time_embedder.linear_1.bias", synth_f32({cfg.time_hidden_dim}, seed++, 0.01f));
    m.emplace("time_embedder.linear_2.weight", synth_f32({cfg.time_embed_dim, cfg.time_hidden_dim}, seed++));
    m.emplace("time_embedder.linear_2.bias", synth_f32({cfg.time_embed_dim}, seed++, 0.01f));

    auto add_attn_ff = [&](const std::string& p) {
        m.emplace(p + ".norm1.weight", synth_norm_bf16(d, seed++));
        m.emplace(p + ".attn.to_q.weight", synth_bf16({inner, d}, seed++));
        m.emplace(p + ".attn.to_k.weight", synth_bf16({inner, d}, seed++));
        m.emplace(p + ".attn.to_v.weight", synth_bf16({inner, d}, seed++));
        m.emplace(p + ".attn.norm_q.weight", synth_norm_bf16(cfg.head_dim, seed++));
        m.emplace(p + ".attn.norm_k.weight", synth_norm_bf16(cfg.head_dim, seed++));
        m.emplace(p + ".attn.to_out.0.weight", synth_bf16({d, inner}, seed++));
        m.emplace(p + ".norm2.weight", synth_norm_bf16(d, seed++));
        m.emplace(p + ".ff.net.0.proj.weight", synth_bf16({2 * cfg.ffn_size, d}, seed++));
        m.emplace(p + ".ff.net.2.weight", synth_bf16({d, cfg.ffn_size}, seed++));
    };

    for (int i = 0; i < cfg.num_refiner_layers; ++i) {
        add_attn_ff("token_refiner.refiner_blocks." + std::to_string(i));
    }
    m.emplace("token_refiner.final_norm.weight", synth_norm_bf16(d, seed++));

    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string blk = "transformer_blocks." + std::to_string(i);
        add_attn_ff(blk);
        m.emplace(blk + ".adaln_proj.linear.weight", synth_bf16({3 * 6 * d, cfg.time_embed_dim}, seed++));
        m.emplace(blk + ".adaln_proj.linear.bias", synth_bf16({3 * 6 * d}, seed++, 0.01f));
    }

    m.emplace("norm_out.norm.weight", synth_norm_bf16(d, seed++));
    m.emplace("norm_out.linear.weight", synth_bf16({2 * d, cfg.time_embed_dim}, seed++));
    m.emplace("norm_out.linear.bias", synth_bf16({2 * d}, seed++, 0.01f));

    for (int k = 0; k < cfg.num_pdd_heads; ++k) {
        const std::string hp = "pdd_proj_out." + std::to_string(k);
        m.emplace(hp + ".weight", synth_f32({patch_dim, d}, seed++));
        m.emplace(hp + ".bias", synth_f32({patch_dim}, seed++, 0.02f));
    }
    return m;
}

std::unordered_map<std::string, Array> build_vae_tensors(const H3VaeConfig& cfg) {
    std::unordered_map<std::string, Array> m;
    uint32_t seed = 1200;
    const int d = cfg.hidden_size;
    const int ffn_inner = d * cfg.ffn_mult;
    const int out_dim = 3 * cfg.patch_pixels * cfg.patch_pixels;

    m.emplace("post_quant_conv.weight", synth_f32({cfg.latent_channels, cfg.latent_channels, 1, 1}, seed++, 0.1f));
    m.emplace("post_quant_conv.bias", synth_f32({cfg.latent_channels}, seed++, 0.01f));
    m.emplace("decoder.proj_in.weight", synth_f32({d, cfg.latent_channels}, seed++));
    m.emplace("decoder.proj_in.bias", synth_f32({d}, seed++, 0.01f));
    m.emplace("decoder.register_tokens", synth_f32({1, cfg.num_registers, d}, seed++, 0.1f));

    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string b = "decoder.transformer_blocks." + std::to_string(i);
        m.emplace(b + ".norm1.weight", 1.0f + synth_f32({d}, seed++, 0.02f));
        m.emplace(b + ".attn.to_q.weight", synth_f32({d, d}, seed++));
        m.emplace(b + ".attn.to_q.bias", synth_f32({d}, seed++, 0.01f));
        m.emplace(b + ".attn.to_k.weight", synth_f32({d, d}, seed++));
        m.emplace(b + ".attn.to_k.bias", synth_f32({d}, seed++, 0.01f));
        m.emplace(b + ".attn.to_v.weight", synth_f32({d, d}, seed++));
        m.emplace(b + ".attn.to_v.bias", synth_f32({d}, seed++, 0.01f));
        m.emplace(b + ".attn.to_out.0.weight", synth_f32({d, d}, seed++));
        m.emplace(b + ".attn.to_out.0.bias", synth_f32({d}, seed++, 0.01f));
        m.emplace(b + ".scale1", 0.5f + synth_f32({d}, seed++, 0.05f));
        m.emplace(b + ".norm2.weight", 1.0f + synth_f32({d}, seed++, 0.02f));
        m.emplace(b + ".ff.net.0.proj.weight", synth_f32({2 * ffn_inner, d}, seed++));
        m.emplace(b + ".ff.net.0.proj.bias", synth_f32({2 * ffn_inner}, seed++, 0.01f));
        m.emplace(b + ".ff.net.2.weight", synth_f32({d, ffn_inner}, seed++));
        m.emplace(b + ".ff.net.2.bias", synth_f32({d}, seed++, 0.01f));
        m.emplace(b + ".scale2", 0.5f + synth_f32({d}, seed++, 0.05f));
    }

    m.emplace("decoder.norm_out.weight", 1.0f + synth_f32({d}, seed++, 0.02f));
    m.emplace("decoder.norm_out.bias", synth_f32({d}, seed++, 0.01f));
    m.emplace("decoder.proj_out.weight", synth_f32({out_dim, d}, seed++));
    m.emplace("decoder.proj_out.bias", synth_f32({out_dim}, seed++, 0.01f));
    return m;
}

struct SynthFixture {
    std::filesystem::path dir;
    std::filesystem::path enc_file;
    std::filesystem::path dit_file;
    std::filesystem::path vae_file;
    std::filesystem::path png_file;
    Qwen3VlConfig enc_cfg;
    H3DitConfig dit_cfg;
    H3VaeConfig vae_cfg;

    ~SynthFixture() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

SynthFixture make_fixture(const char* tag) {
    SynthFixture fx;
    fx.dir = std::filesystem::temp_directory_path() /
             ("vf_test_h3_run_" + std::string(tag) + "_" + std::to_string(getpid()));
    std::filesystem::remove_all(fx.dir);
    std::filesystem::create_directories(fx.dir);
    fx.enc_file = fx.dir / "text_encoder.safetensors";
    fx.dit_file = fx.dir / "transformer.safetensors";
    fx.vae_file = fx.dir / "vae.safetensors";
    fx.png_file = fx.dir / "out.png";

    fx.enc_cfg = Qwen3VlConfig{
        .num_layers = 2,
        .hidden_size = 64,
        .num_heads = 4,
        .num_kv_heads = 2,
        .head_dim = 16,
        .ffn_size = 128,
        .rms_eps = 1e-6f,
        .rope_theta = 5000000.0f,
        .mrope_section = {4, 2, 2},
    };
    fx.dit_cfg = H3DitConfig{
        .num_layers = 2,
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
    fx.vae_cfg = H3VaeConfig{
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
    for (int i = 0; i < 24; ++i) {
        fx.vae_cfg.latents_mean[static_cast<size_t>(i)] = static_cast<float>(i) * 0.02f - 0.2f;
        fx.vae_cfg.latents_std[static_cast<size_t>(i)] = 1.0f + static_cast<float>(i) * 0.01f;
    }

    mx::save_safetensors(fx.enc_file.string(), build_qwen_tensors(fx.enc_cfg, 32));
    mx::save_safetensors(fx.dit_file.string(), build_dit_tensors(fx.dit_cfg));
    mx::save_safetensors(fx.vae_file.string(), build_vae_tensors(fx.vae_cfg));
    vf::sync_current_thread_streams();
    mx::clear_cache();
    return fx;
}

std::vector<uint8_t> run_sync_reference(
    const SynthFixture& fx,
    const std::vector<uint32_t>& tokens,
    int width,
    int height,
    uint64_t seed) {
    mx::set_default_device(mx::Device::gpu);
    Array hidden_50(0.0f);
    {
        Weights enc_w = load_qwen3vl_weights(fx.enc_file, fx.enc_cfg.num_layers);
        hidden_50 = encode_qwen3vl_text(enc_w, tokens, fx.enc_cfg);
        mx::eval(hidden_50);
    }
    vf::sync_current_thread_streams();
    mx::clear_cache();

    const int lat_h = height / 16;
    const int lat_w = width / 16;
    Array latents = mx::random::normal({1, 24, lat_h, lat_w}, mx::float32, mx::random::key(seed));
    mx::eval(latents);

    {
        Weights dit_w = load_h3_dit_weights(fx.dit_file);
        const auto refined_text = run_h3_token_refiner(dit_w, hidden_50, fx.dit_cfg);
        const auto rope = build_h3_mm_rope(static_cast<int>(tokens.size()), lat_h, lat_w, fx.dit_cfg);

        std::vector<float> t_steps(kPddSigmas.size());
        std::vector<float> sigma_eff(kPddSigmas.size());
        for (size_t i = 0; i < kPddSigmas.size(); ++i) {
            const float t = 1.0f - kPddSigmas[i];
            t_steps[i] = t;
            sigma_eff[i] = 1.0f - t;
        }
        std::vector<float> unique_ts;
        for (size_t k = 0; k + 1 < kPddSigmas.size(); ++k) {
            bool seen = false;
            for (float existing : unique_ts) {
                if (std::fabs(existing - t_steps[k]) <= 1e-6f) {
                    seen = true;
                    break;
                }
            }
            if (!seen) {
                unique_ts.push_back(t_steps[k]);
            }
        }
        const auto adaln = precompute_h3_adaln(dit_w, unique_ts, fx.dit_cfg, true);

        for (size_t k = 0; k + 1 < kPddSigmas.size(); ++k) {
            const auto vel = h3_dit_forward_step(
                dit_w, latents, refined_text, rope, t_steps[k], t_steps[k],
                static_cast<int>(k), &adaln, fx.dit_cfg);
            const float dt = sigma_eff[k] - sigma_eff[k + 1];
            latents = latents + Array(dt) * vel;
            mx::eval(vel, latents);
        }
    }
    vf::sync_current_thread_streams();
    mx::clear_cache();

    std::vector<uint8_t> out;
    {
        Weights vae_w = load_h3_vae_weights(fx.vae_file);
        const auto rgb_hwc = h3_vae_decode(vae_w, latents, fx.vae_cfg);
        mx::eval(rgb_hwc);
        const auto u8 = mx::contiguous(mx::astype(
            mx::clip(255.0f * rgb_hwc, Array(0.0f), Array(255.0f)), mx::uint8));
        mx::eval(u8);
        const uint8_t* src = u8.data<uint8_t>();
        out.assign(src, src + static_cast<size_t>(width) * static_cast<size_t>(height) * 3);
    }
    return out;
}

void test_stepped_run_matches_sync_zero_pixel_diff() {
    const auto fx = make_fixture("parity");
    const std::vector<uint32_t> tokens = {1, 5, 12, 23, 7};
    const std::vector<int32_t> tags(tokens.size(), 1);
    const int width = 64;
    const int height = 64;
    const uint64_t seed = 42;

    std::vector<uint8_t> sync_rgb8 = run_sync_reference(fx, tokens, width, height, seed);
    vf::sync_current_thread_streams();
    mx::clear_cache();

    const H3RunRequest req{
        .text_encoder = fx.enc_file.c_str(),
        .transformer = fx.dit_file.c_str(),
        .vae = fx.vae_file.c_str(),
        .noise_file = nullptr,
        .dump_stages_dir = nullptr,
        .token_ids = tokens.data(),
        .token_count = tokens.size(),
        .token_tags = tags.data(),
        .sigmas = kPddSigmas.data(),
        .sigma_count = kPddSigmas.size(),
        .latents_mean = fx.vae_cfg.latents_mean.data(),
        .latents_std = fx.vae_cfg.latents_std.data(),
        .width = width,
        .height = height,
        .seed = seed,
    };

    void* run = create_h3_run_with_configs(req, fx.enc_cfg, fx.dit_cfg, fx.vae_cfg);
    check(run != nullptr, "create_h3_run_with_configs_non_null");

    char err[256] = {};
    H3RunStep step{};
    uint8_t* early_buf = nullptr;
    check(vf_h3_run_take_rgb8(run, &early_buf, nullptr, nullptr, nullptr, nullptr, err, sizeof(err)) != 0,
          "take_rgb8_before_done_fails_closed");

    // 1. EncodeText (2 layers in 1 tick)
    check(vf_h3_run_step(run, &step, err, sizeof(err)) == 0, "step_1_encode_text_ok");
    check(step.stage == H3RunStage::PrepareDit && step.step_index == 0 && step.total_steps == 6 && !step.done,
          "after_encode_text_stage_is_prepare_dit");

    // 2. PrepareDit (InitAndOpenDit -> PrecomputeAdaln -> TokenRefinerAndSplit)
    int prep_ticks = 0;
    while (step.stage == H3RunStage::PrepareDit && prep_ticks < 16) {
        check(vf_h3_run_step(run, &step, err, sizeof(err)) == 0, "step_prepare_dit_ok");
        ++prep_ticks;
    }
    check(prep_ticks == 3 && step.stage == H3RunStage::WarmResidentDit && step.step_index == 0 &&
              step.total_steps == 6 && !step.done,
          "after_prepare_dit_stage_is_warm_resident_dit");

    // 3. WarmResidentDit (2 resident layers, 1 per tick)
    int warm_ticks = 0;
    while (step.stage == H3RunStage::WarmResidentDit && warm_ticks < 16) {
        check(vf_h3_run_step(run, &step, err, sizeof(err)) == 0, "step_warm_resident_dit_ok");
        ++warm_ticks;
    }
    check(warm_ticks == fx.dit_cfg.num_layers && step.stage == H3RunStage::DenoiseStep &&
              step.step_index == 0 && step.total_steps == 6 && !step.done,
          "after_warm_resident_dit_stage_is_denoise_step_0");

    // 4..9. DenoiseStep(0..5)
    for (uint32_t k = 0; k < 6; ++k) {
        check(vf_h3_run_step(run, &step, err, sizeof(err)) == 0, "step_denoise_ok");
        if (k < 5) {
            check(step.stage == H3RunStage::DenoiseStep && step.step_index == k + 1 && !step.done,
                  "denoise_step_increments_step_index");
        } else {
            check(step.stage == H3RunStage::DecodeVae && step.step_index == 6 && !step.done,
                  "after_final_denoise_step_stage_is_decode_vae");
        }
    }

    // 10. DecodeVae -> Done
    check(vf_h3_run_step(run, &step, err, sizeof(err)) == 0, "step_decode_vae_ok");
    check(step.stage == H3RunStage::Done && step.step_index == 6 && step.total_steps == 6 &&
              step.width == static_cast<uint32_t>(width) && step.height == static_cast<uint32_t>(height) &&
              step.done,
          "after_decode_vae_stage_is_done");
    check(mx::get_active_memory() == 0 && mx::get_cache_memory() == 0,
          "done_releases_all_gpu_active_and_cache_memory");

    // Idempotent step after Done.
    check(vf_h3_run_step(run, &step, err, sizeof(err)) == 0 && step.done && step.stage == H3RunStage::Done,
          "step_after_done_is_idempotent");

    uint8_t* step_buf = nullptr;
    size_t step_len = 0;
    uint32_t out_w = 0;
    uint32_t out_h = 0;
    H3RunStep out_step{};
    check(vf_h3_run_take_rgb8(run, &step_buf, &step_len, &out_w, &out_h, &out_step, err, sizeof(err)) == 0,
          "take_rgb8_after_done_ok");
    check(out_w == static_cast<uint32_t>(width) && out_h == static_cast<uint32_t>(height) &&
              step_len == sync_rgb8.size(),
          "take_rgb8_dimensions_match");
    check(out_step.stage == H3RunStage::Done && out_step.step_index == 6 && out_step.total_steps == 6 &&
              out_step.done,
          "take_rgb8_reports_step_progress");

    int max_abs_diff = 0;
    for (size_t i = 0; i < step_len; ++i) {
        const int diff = std::abs(static_cast<int>(sync_rgb8[i]) - static_cast<int>(step_buf[i]));
        max_abs_diff = std::max(max_abs_diff, diff);
    }
    std::printf("sync_vs_stepped max_abs_diff=%d\n", max_abs_diff);
    check(max_abs_diff == 0, "sync_vs_stepped_zero_pixel_diff");

    // Second take_rgb8 fails closed.
    uint8_t* second_buf = nullptr;
    check(vf_h3_run_take_rgb8(run, &second_buf, nullptr, nullptr, nullptr, nullptr, err, sizeof(err)) != 0,
          "double_take_rgb8_fails_closed");

    vf_h3_free_u8_buf(step_buf);
    vf_h3_run_free(run);
    check(mx::get_active_memory() == 0 && mx::get_cache_memory() == 0,
          "free_after_done_keeps_zero_memory");

    // Also verify CLI write_png path produces a valid PNG and receipt.
    void* png_run = create_h3_run_with_configs(req, fx.enc_cfg, fx.dit_cfg, fx.vae_cfg);
    step = H3RunStep{};
    for (int i = 0; i < 64 && !step.done; ++i) {
        check(vf_h3_run_step(png_run, &step, err, sizeof(err)) == 0, "png_run_step_ok");
    }
    check(step.done, "png_run_reached_done");
    H3ImageReceipt receipt{};
    check(vf_h3_run_write_png(png_run, fx.png_file.c_str(), &receipt, err, sizeof(err)) == 0,
          "write_png_ok");
    check(std::filesystem::is_regular_file(fx.png_file) && std::filesystem::file_size(fx.png_file) > 0,
          "write_png_created_nonempty_file");
    check(receipt.steps == 6 && receipt.total_seconds >= 0.0, "write_png_receipt_valid");
    vf_h3_run_free(png_run);
}

void test_diffusers_truncation_boundary() {
    auto fx = make_fixture("truncation");
    // Override VAE weights so proj_out.bias directly determines pre-denorm pixels,
    // and set imagenet_mean=0, imagenet_std=1 so decoded RGB equals clamped proj_out.bias.
    const int d = fx.vae_cfg.hidden_size;
    const int out_dim = 3 * fx.vae_cfg.patch_pixels * fx.vae_cfg.patch_pixels;
    std::unordered_map<std::string, Array> vae_m = build_vae_tensors(fx.vae_cfg);
    vae_m.insert_or_assign("decoder.proj_out.weight", mx::zeros({out_dim, d}, mx::float32));

    // Channel pattern exercising truncation (not +0.5 rounding) and [0, 255] clipping:
    // R: 0.99/255 -> 0 (not 1), G: 127.9/255 -> 127 (not 128), B: 254.99/255 -> 254 (not 255).
    // proj_out layout per patch is [3, patch_pixels, patch_pixels].
    std::vector<float> bias(static_cast<size_t>(out_dim));
    const std::array<float, 3> target_f = {0.99f / 255.0f, 127.9f / 255.0f, 254.99f / 255.0f};
    const int plane = fx.vae_cfg.patch_pixels * fx.vae_cfg.patch_pixels;
    for (int i = 0; i < out_dim; ++i) {
        bias[static_cast<size_t>(i)] = target_f[static_cast<size_t>(i / plane)];
    }
    vae_m.insert_or_assign("decoder.proj_out.bias", Array(bias.data(), {out_dim}, mx::float32));
    mx::save_safetensors(fx.vae_file.string(), vae_m);
    fx.vae_cfg.imagenet_mean = {0.0f, 0.0f, 0.0f};
    fx.vae_cfg.imagenet_std = {1.0f, 1.0f, 1.0f};

    const std::vector<uint32_t> tokens = {1, 5, 12};
    const std::vector<int32_t> tags(tokens.size(), 1);
    const H3RunRequest req{
        .text_encoder = fx.enc_file.c_str(),
        .transformer = fx.dit_file.c_str(),
        .vae = fx.vae_file.c_str(),
        .noise_file = nullptr,
        .dump_stages_dir = nullptr,
        .token_ids = tokens.data(),
        .token_count = tokens.size(),
        .token_tags = tags.data(),
        .sigmas = kPddSigmas.data(),
        .sigma_count = kPddSigmas.size(),
        .latents_mean = fx.vae_cfg.latents_mean.data(),
        .latents_std = fx.vae_cfg.latents_std.data(),
        .width = 64,
        .height = 64,
        .seed = 99,
    };

    const std::vector<uint8_t> sync_rgb8 = run_sync_reference(fx, tokens, 64, 64, 99);
    vf::sync_current_thread_streams();
    mx::clear_cache();

    void* run = create_h3_run_with_configs(req, fx.enc_cfg, fx.dit_cfg, fx.vae_cfg);
    char err[256] = {};
    H3RunStep step{};
    for (int i = 0; i < 64 && !step.done; ++i) {
        check(vf_h3_run_step(run, &step, err, sizeof(err)) == 0, "trunc_step_ok");
    }
    check(step.done, "trunc_reached_done");
    uint8_t* buf = nullptr;
    size_t len = 0;
    check(vf_h3_run_take_rgb8(run, &buf, &len, nullptr, nullptr, nullptr, err, sizeof(err)) == 0,
          "trunc_take_rgb8_ok");

    int max_abs_diff = 0;
    bool trunc_exact = (len == 64 * 64 * 3);
    for (size_t i = 0; i < len; ++i) {
        const uint8_t expected = static_cast<uint8_t>((i % 3 == 0) ? 0 : (i % 3 == 1) ? 127 : 254);
        if (buf[i] != expected) {
            trunc_exact = false;
        }
        max_abs_diff = std::max(max_abs_diff, std::abs(static_cast<int>(sync_rgb8[i]) - static_cast<int>(buf[i])));
    }
    check(trunc_exact, "diffusers_truncation_floor_matches_0_127_254");
    check(max_abs_diff == 0, "diffusers_truncation_sync_vs_stepped_zero_pixel_diff");

    vf_h3_free_u8_buf(buf);
    vf_h3_run_free(run);
}

void test_mid_run_cancel_zero_memory() {
    auto fx = make_fixture("cancel");
    fx.enc_cfg.num_layers = 4;
    fx.dit_cfg.num_layers = 6;
    mx::save_safetensors(fx.enc_file.string(), build_qwen_tensors(fx.enc_cfg, 32));
    mx::save_safetensors(fx.dit_file.string(), build_dit_tensors(fx.dit_cfg));
    vf::sync_current_thread_streams();
    mx::clear_cache();

    const std::vector<uint32_t> tokens = {1, 5, 12, 23, 7};
    const std::vector<int32_t> tags(tokens.size(), 1);
    const H3RunRequest req{
        .text_encoder = fx.enc_file.c_str(),
        .transformer = fx.dit_file.c_str(),
        .vae = fx.vae_file.c_str(),
        .noise_file = nullptr,
        .dump_stages_dir = nullptr,
        .token_ids = tokens.data(),
        .token_count = tokens.size(),
        .token_tags = tags.data(),
        .sigmas = kPddSigmas.data(),
        .sigma_count = kPddSigmas.size(),
        .latents_mean = fx.vae_cfg.latents_mean.data(),
        .latents_std = fx.vae_cfg.latents_std.data(),
        .width = 64,
        .height = 64,
        .seed = 7,
    };

    const struct CancelPoint {
        int steps;
        H3RunStage expected_stage;
        const char* label;
    } cases[] = {
        {1, H3RunStage::EncodeText, "cancel_mid_encode_text"},
        {2, H3RunStage::PrepareDit, "cancel_after_encode_text"},
        {3, H3RunStage::PrepareDit, "cancel_after_init_and_open_dit"},
        {4, H3RunStage::PrepareDit, "cancel_mid_precompute_adaln"},
        {6, H3RunStage::WarmResidentDit, "cancel_after_prepare_dit"},
        {7, H3RunStage::WarmResidentDit, "cancel_mid_warm_resident_dit"},
        {12, H3RunStage::DenoiseStep, "cancel_after_warm_resident_dit"},
        {13, H3RunStage::DenoiseStep, "cancel_after_denoise_step_0"},
    };

    char err[256] = {};
    for (const auto& tc : cases) {
        vf::sync_current_thread_streams();
        mx::clear_cache();
        void* run = create_h3_run_with_configs(req, fx.enc_cfg, fx.dit_cfg, fx.vae_cfg);
        H3RunStep step{};
        for (int s = 0; s < tc.steps; ++s) {
            check(vf_h3_run_step(run, &step, err, sizeof(err)) == 0, tc.label);
        }
        check(step.stage == tc.expected_stage && !step.done, tc.label);
        check(mx::get_active_memory() > 0, "mid_run_has_active_memory_before_cancel");
        vf_h3_run_free(run);
        const size_t active = mx::get_active_memory();
        const size_t cache = mx::get_cache_memory();
        std::printf("%s after free: active=%zu cache=%zu\n", tc.label, active, cache);
        check(active == 0 && cache == 0, tc.label);
    }

    for (const auto& [target_stage, path] : {
             std::pair{H3RunStage::PrepareDit, fx.dit_file},
             std::pair{H3RunStage::WarmResidentDit, fx.dit_file},
             std::pair{H3RunStage::DecodeVae, fx.vae_file},
         }) {
        void* run = create_h3_run_with_configs(req, fx.enc_cfg, fx.dit_cfg, fx.vae_cfg);
        H3RunStep step{};
        for (int i = 0; i < 64 && step.stage != target_stage; ++i) {
            check(vf_h3_run_step(run, &step, err, sizeof(err)) == 0, "h3_step_before_checkpoint_swap");
        }
        check(step.stage == target_stage, "h3_reached_swap_target_stage");
        const auto replacement = fx.dir / "replacement.safetensors";
        std::filesystem::copy_file(path, replacement);
        std::filesystem::rename(replacement, path);
        check(vf_h3_run_step(run, &step, err, sizeof(err)) != 0 &&
              std::string(err) == "Staged checkpoint changed: " + path.string(),
              "h3_rejects_atomic_checkpoint_replacement");
        vf_h3_run_free(run);
    }

    vf_h3_free_u8_buf(nullptr);
    vf_h3_run_free(nullptr);
    check(true, "free_null_handles_no_crash");
}

void test_stepped_run_adaln_cache_hit_skips_weights_zero_pixel_diff() {
    const auto fx = make_fixture("adaln_cache");
    const std::vector<uint32_t> tokens = {1, 5, 12, 23, 7};
    const std::vector<int32_t> tags(tokens.size(), 1);
    const int width = 64;
    const int height = 64;
    const uint64_t seed = 42;
    const auto cache_dir = fx.dir / "adaln_cache";
    std::array<uint8_t, 32> digest{};
    for (size_t i = 0; i < digest.size(); ++i) {
        digest[i] = static_cast<uint8_t>(0x71u + i);
    }

    auto run_once = [&](const char* cache_dir_cstr,
                        const uint8_t* digest_ptr,
                        const H3ShardIdentity* shards_ptr = nullptr,
                        size_t shard_count = 0) {
        const H3RunRequest req{
            .text_encoder = fx.enc_file.c_str(),
            .transformer = fx.dit_file.c_str(),
            .vae = fx.vae_file.c_str(),
            .noise_file = nullptr,
            .dump_stages_dir = nullptr,
            .token_ids = tokens.data(),
            .token_count = tokens.size(),
            .token_tags = tags.data(),
            .sigmas = kPddSigmas.data(),
            .sigma_count = kPddSigmas.size(),
            .latents_mean = fx.vae_cfg.latents_mean.data(),
            .latents_std = fx.vae_cfg.latents_std.data(),
            .width = width,
            .height = height,
            .seed = seed,
            .adaln_cache_dir = cache_dir_cstr,
            .adaln_weight_digest = digest_ptr,
            .adaln_shards = shards_ptr,
            .adaln_shard_count = shard_count,
        };
        void* run = create_h3_run_with_configs(req, fx.enc_cfg, fx.dit_cfg, fx.vae_cfg);
        char err[256] = {};
        H3RunStep step{};
        bool step_ok = true;
        while (true) {
            if (vf_h3_run_step(run, &step, err, sizeof(err)) != 0) {
                step_ok = false;
                break;
            }
            if (step.done) break;
        }
        check(step_ok, "adaln_cached_run_step_ok");
        std::vector<uint8_t> out;
        if (step_ok) {
            uint8_t* raw = nullptr;
            size_t len = 0;
            const bool took = vf_h3_run_take_rgb8(
                run, &raw, &len, nullptr, nullptr, nullptr, err, sizeof(err)) == 0;
            check(took, "adaln_cached_run_take_rgb8_ok");
            if (took && raw && len > 0) {
                out.assign(raw, raw + len);
            }
            vf_h3_free_u8_buf(raw);
        }
        vf_h3_run_free(run);
        return out;
    };

    struct LiveShards {
        std::vector<std::string> names;
        std::vector<H3ShardIdentity> ids;
    };
    auto capture_live_shards = [&]() {
        LiveShards out;
        const auto files = vf::StagedCheckpointFiles(fx.dit_file).safetensors_files();
        out.names.reserve(files.size());
        out.ids.reserve(files.size());
        for (const auto& f : files) {
            out.names.push_back(f.name.string());
        }
        for (size_t i = 0; i < files.size(); ++i) {
            const auto& f = files[i];
            out.ids.push_back(H3ShardIdentity{
                .name = out.names[i].c_str(),
                .device = static_cast<uint64_t>(f.device),
                .inode = static_cast<uint64_t>(f.inode),
                .size = static_cast<uint64_t>(f.size),
                .mtime_sec = static_cast<int64_t>(f.modified.tv_sec),
                .mtime_nsec = static_cast<int64_t>(f.modified.tv_nsec),
                .ctime_sec = static_cast<int64_t>(f.changed.tv_sec),
                .ctime_nsec = static_cast<int64_t>(f.changed.tv_nsec),
            });
        }
        return out;
    };
    const auto live_shards = capture_live_shards();

    clear_h3_adaln_memory_cache();
    reset_h3_adaln_cache_stats();
    const auto rgb_cold = run_once(
        cache_dir.c_str(), digest.data(), live_shards.ids.data(), live_shards.ids.size());
    const auto s_cold = h3_adaln_cache_stats();
    check(s_cold.misses == 1 && s_cold.disk_writes == 1 &&
          s_cold.adaln_bytes_loaded > 0 && s_cold.adaln_bytes_skipped == 0,
          "h3_run_adaln_cold_miss_writes_cache");
    // Host-only memory cache holds zero live MLX arrays: idle GPU memory must be 0 without clearing cache.
    check(mx::get_active_memory() == 0 && mx::get_cache_memory() == 0,
          "h3_run_adaln_idle_zero_gpu_memory_after_cold_run");

    reset_h3_adaln_cache_stats();
    const auto rgb_mem = run_once(
        cache_dir.c_str(), digest.data(), live_shards.ids.data(), live_shards.ids.size());
    const auto s_mem = h3_adaln_cache_stats();
    check(s_mem.memory_hits == 1 && s_mem.disk_hits == 0 &&
          s_mem.adaln_bytes_loaded == 0 && s_mem.adaln_bytes_skipped == s_cold.adaln_bytes_loaded,
          "h3_run_adaln_memory_hit_skips_weights");
    check(rgb_cold == rgb_mem, "h3_run_adaln_memory_hit_zero_pixel_diff");
    check(mx::get_active_memory() == 0 && mx::get_cache_memory() == 0,
          "h3_run_adaln_idle_zero_gpu_memory_after_mem_hit");

    // Mid-run cancel with active cache entry also leaves zero GPU memory without clearing cache.
    {
        const H3RunRequest cancel_req{
            .text_encoder = fx.enc_file.c_str(),
            .transformer = fx.dit_file.c_str(),
            .vae = fx.vae_file.c_str(),
            .noise_file = nullptr,
            .dump_stages_dir = nullptr,
            .token_ids = tokens.data(),
            .token_count = tokens.size(),
            .token_tags = tags.data(),
            .sigmas = kPddSigmas.data(),
            .sigma_count = kPddSigmas.size(),
            .latents_mean = fx.vae_cfg.latents_mean.data(),
            .latents_std = fx.vae_cfg.latents_std.data(),
            .width = width,
            .height = height,
            .seed = seed,
            .adaln_cache_dir = cache_dir.c_str(),
            .adaln_weight_digest = digest.data(),
            .adaln_shards = live_shards.ids.data(),
            .adaln_shard_count = live_shards.ids.size(),
        };
        void* run = create_h3_run_with_configs(cancel_req, fx.enc_cfg, fx.dit_cfg, fx.vae_cfg);
        char err[256] = {};
        H3RunStep step{};
        bool stepped = true;
        for (int i = 0; i < 16 && step.stage != H3RunStage::WarmResidentDit &&
                        step.stage != H3RunStage::DenoiseStep; ++i) {
            if (vf_h3_run_step(run, &step, err, sizeof(err)) != 0) {
                stepped = false;
                break;
            }
        }
        check(stepped && (step.stage == H3RunStage::WarmResidentDit ||
                          step.stage == H3RunStage::DenoiseStep),
              "h3_run_adaln_cancel_steps_through_prepare_dit");
        vf_h3_run_free(run);
        check(mx::get_active_memory() == 0 && mx::get_cache_memory() == 0,
              "h3_run_adaln_cancel_zero_gpu_memory_without_cache_clear");
    }

    clear_h3_adaln_memory_cache();
    reset_h3_adaln_cache_stats();
    const auto rgb_disk = run_once(
        cache_dir.c_str(), digest.data(), live_shards.ids.data(), live_shards.ids.size());
    const auto s_disk = h3_adaln_cache_stats();
    check(s_disk.memory_hits == 0 && s_disk.disk_hits == 1 &&
          s_disk.adaln_bytes_loaded == 0 && s_disk.adaln_bytes_skipped == s_cold.adaln_bytes_loaded,
          "h3_run_adaln_disk_hit_skips_weights");
    check(rgb_cold == rgb_disk, "h3_run_adaln_disk_hit_zero_pixel_diff");
    check(mx::get_active_memory() == 0 && mx::get_cache_memory() == 0,
          "h3_run_adaln_idle_zero_gpu_memory_after_disk_hit");

    // Missing shard identity snapshot (nullptr / 0) unconditionally bypasses cache read and write.
    {
        reset_h3_adaln_cache_stats();
        const auto rgb_no_snap = run_once(cache_dir.c_str(), digest.data(), nullptr, 0);
        const auto s_no_snap = h3_adaln_cache_stats();
        check(s_no_snap.memory_hits == 0 && s_no_snap.disk_hits == 0 &&
              s_no_snap.disk_writes == 0 && s_no_snap.adaln_bytes_skipped == 0 &&
              s_no_snap.adaln_bytes_loaded == s_cold.adaln_bytes_loaded,
              "h3_run_adaln_missing_shard_snapshot_bypasses_cache");
        check(rgb_cold == rgb_no_snap, "h3_run_adaln_missing_shard_snapshot_zero_pixel_diff");
    }

    // Stale shard identity snapshot disables both cache read and cache write.
    {
        const std::string shard_name = fx.dit_file.filename().string();
        const H3ShardIdentity stale_shard{
            .name = shard_name.c_str(),
            .device = 0,
            .inode = 0,
            .size = 1,
            .mtime_sec = 0,
            .mtime_nsec = 0,
            .ctime_sec = 0,
            .ctime_nsec = 0,
        };
        reset_h3_adaln_cache_stats();
        const auto rgb_stale = run_once(cache_dir.c_str(), digest.data(), &stale_shard, 1);
        const auto s_stale = h3_adaln_cache_stats();
        check(s_stale.memory_hits == 0 && s_stale.disk_hits == 0 &&
              s_stale.disk_writes == 0 && s_stale.adaln_bytes_skipped == 0 &&
              s_stale.adaln_bytes_loaded == s_cold.adaln_bytes_loaded,
              "h3_run_adaln_stale_shard_snapshot_bypasses_cache");
        check(rgb_cold == rgb_stale, "h3_run_adaln_stale_shard_snapshot_zero_pixel_diff");
    }

    // Shard replacement before PrepareDit fails without polluting memory or disk cache.
    {
        const auto swap_cache_dir = fx.dir / "adaln_swap_cache";
        std::array<uint8_t, 32> swap_digest{};
        swap_digest.fill(0x9au);
        clear_h3_adaln_memory_cache();
        reset_h3_adaln_cache_stats();

        const H3RunRequest swap_req{
            .text_encoder = fx.enc_file.c_str(),
            .transformer = fx.dit_file.c_str(),
            .vae = fx.vae_file.c_str(),
            .noise_file = nullptr,
            .dump_stages_dir = nullptr,
            .token_ids = tokens.data(),
            .token_count = tokens.size(),
            .token_tags = tags.data(),
            .sigmas = kPddSigmas.data(),
            .sigma_count = kPddSigmas.size(),
            .latents_mean = fx.vae_cfg.latents_mean.data(),
            .latents_std = fx.vae_cfg.latents_std.data(),
            .width = width,
            .height = height,
            .seed = seed,
            .adaln_cache_dir = swap_cache_dir.c_str(),
            .adaln_weight_digest = swap_digest.data(),
            .adaln_shards = live_shards.ids.data(),
            .adaln_shard_count = live_shards.ids.size(),
        };
        void* run = create_h3_run_with_configs(swap_req, fx.enc_cfg, fx.dit_cfg, fx.vae_cfg);
        char err[256] = {};
        H3RunStep step{};
        check(vf_h3_run_step(run, &step, err, sizeof(err)) == 0, "h3_run_adaln_swap_encode_ok");
        const auto replacement = fx.dir / "dit_replacement.safetensors";
        std::filesystem::copy_file(fx.dit_file, replacement);
        std::filesystem::rename(replacement, fx.dit_file);
        check(vf_h3_run_step(run, &step, err, sizeof(err)) != 0,
              "h3_run_adaln_swap_prepare_dit_fails");
        vf_h3_run_free(run);

        const auto s_swap = h3_adaln_cache_stats();
        std::vector<float> unique_ts;
        for (size_t k = 0; k + 1 < kPddSigmas.size(); ++k) {
            unique_ts.push_back(1.0f - kPddSigmas[k]);
        }
        const auto swap_key = make_h3_adaln_cache_key(swap_digest, unique_ts, fx.dit_cfg);
        check(s_swap.disk_writes == 0 &&
              !try_load_h3_adaln_cached(swap_key, swap_cache_dir).has_value(),
              "h3_run_adaln_swap_failure_does_not_pollute_cache");
    }
    clear_h3_adaln_memory_cache();
}

std::unordered_map<std::string, Array> build_comfy_dit_tensors(const H3DitConfig& cfg) {
    std::unordered_map<std::string, Array> m;
    uint32_t seed = 5500;
    const int d = cfg.hidden_size;
    const int inner = cfg.num_heads * cfg.head_dim;
    const int patch_dim = cfg.latent_channels * cfg.patch_size * cfg.patch_size;

    m.emplace("video_patch_proj.weight", synth_f32({d, patch_dim}, seed++));
    m.emplace("video_patch_proj.bias", synth_f32({d}, seed++, 0.01f));
    m.emplace("condition_proj.weight", synth_bf16({d, cfg.text_dim}, seed++));
    m.emplace("condition_proj.bias", synth_bf16({d}, seed++, 0.01f));
    m.emplace("adaln_t_table", synth_f32({16, 8}, seed++, 0.25f));

    auto add_block = [&](const std::string& p, bool trunk) {
        m.emplace(p + ".norm1.weight", synth_norm_bf16(d, seed++));
        m.emplace(p + ".attn.qkv_proj.weight", synth_bf16({3 * inner, d}, seed++));
        m.emplace(p + ".attn.qkv_proj.input_scale", Array(1.0f, mx::float32));
        m.emplace(p + ".attn.q_norm.weight", synth_norm_bf16(cfg.head_dim, seed++));
        m.emplace(p + ".attn.k_norm.weight", synth_norm_bf16(cfg.head_dim, seed++));
        m.emplace(p + ".attn.out_proj.weight", synth_bf16({d, inner}, seed++));
        if (trunk) {
            const std::string cfg_json = R"({"mode":"flash"})";
            std::vector<uint8_t> bytes(cfg_json.begin(), cfg_json.end());
            m.emplace(p + ".attn.comfy_attention.config",
                      Array(bytes.data(), {static_cast<int>(bytes.size())}, mx::uint8));
        }
        m.emplace(p + ".norm2.weight", synth_norm_bf16(d, seed++));
        m.emplace(p + ".mlp.fc1.weight", synth_bf16({2 * cfg.ffn_size, d}, seed++));
        m.emplace(p + ".mlp.fc2.weight", synth_bf16({d, cfg.ffn_size}, seed++));
    };

    for (int i = 0; i < cfg.num_refiner_layers; ++i) {
        add_block("token_refiner.blocks." + std::to_string(i), false);
    }
    m.emplace("token_refiner.final_norm.weight", synth_norm_bf16(d, seed++));

    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string blk = "blocks." + std::to_string(i);
        add_block(blk, true);
        m.emplace(blk + ".adaln_proj.linear.weight", mx::astype(synth_f32({3 * 6 * d, 8}, seed++), mx::float16));
        m.emplace(blk + ".adaln_proj.linear.bias", synth_bf16({3 * 6 * d}, seed++, 0.01f));
    }

    m.emplace("final_layer.norm.weight", synth_norm_bf16(d, seed++));
    m.emplace("final_layer.adaln_proj.linear.weight", mx::astype(synth_f32({2 * d, 8}, seed++), mx::float16));
    m.emplace("final_layer.adaln_proj.linear.bias", synth_bf16({2 * d}, seed++, 0.01f));
    m.emplace("final_layer.video_out.weight", synth_f32({cfg.num_pdd_heads * patch_dim, d}, seed++));
    m.emplace("final_layer.video_out.bias", synth_f32({cfg.num_pdd_heads * patch_dim}, seed++, 0.02f));
    return m;
}

void test_stepped_run_comfy_pruned_end_to_end() {
    auto fx = make_fixture("comfy_pruned");
    mx::save_safetensors(fx.dit_file.string(), build_comfy_dit_tensors(fx.dit_cfg));

    const std::vector<uint32_t> tokens = {1, 5, 9, 13};
    const std::vector<int32_t> tags(tokens.size(), 1);
    const H3RunRequest req{
        .text_encoder = fx.enc_file.c_str(),
        .transformer = fx.dit_file.c_str(),
        .vae = fx.vae_file.c_str(),
        .noise_file = nullptr,
        .dump_stages_dir = nullptr,
        .token_ids = tokens.data(),
        .token_count = tokens.size(),
        .token_tags = tags.data(),
        .sigmas = kPddSigmas.data(),
        .sigma_count = kPddSigmas.size(),
        .latents_mean = fx.vae_cfg.latents_mean.data(),
        .latents_std = fx.vae_cfg.latents_std.data(),
        .width = 64,
        .height = 64,
        .seed = 42,
        .adaln_cache_dir = nullptr,
        .adaln_weight_digest = nullptr,
        .adaln_shards = nullptr,
        .adaln_shard_count = 0,
    };

    void* run = create_h3_run_with_configs(req, fx.enc_cfg, fx.dit_cfg, fx.vae_cfg);
    char err[256] = {};
    H3RunStep step{};
    bool all_ok = true;
    for (int i = 0; i < 64 && !step.done; ++i) {
        if (vf_h3_run_step(run, &step, err, sizeof(err)) != 0) {
            std::printf("comfy_pruned step failed: %s\n", err);
            all_ok = false;
            break;
        }
    }
    check(all_ok && step.done && step.stage == H3RunStage::Done, "h3_run_comfy_pruned_reaches_done");

    uint8_t* rgb = nullptr;
    size_t len = 0;
    uint32_t w = 0;
    uint32_t h = 0;
    const int rc = vf_h3_run_take_rgb8(run, &rgb, &len, &w, &h, &step, err, sizeof(err));
    check(rc == 0 && rgb != nullptr && len == 64u * 64u * 3u && w == 64 && h == 64,
          "h3_run_comfy_pruned_rgb8_valid");
    vf_h3_free_u8_buf(rgb);
    vf_h3_run_free(run);

    vf::sync_current_thread_streams();
    mx::clear_cache();
    check(mx::get_active_memory() == 0 && mx::get_cache_memory() == 0,
          "h3_run_comfy_pruned_zero_gpu_memory_after_free");
}

void test_stepped_run_streaming_0_ulp() {
    struct ScopedEnv {
        const char* name;
        std::optional<std::string> prev;
        ScopedEnv(const char* k, const char* v) : name(k) {
            if (const char* cur = std::getenv(k)) {
                prev = cur;
            }
            if (v) {
                setenv(k, v, 1);
            } else {
                unsetenv(k);
            }
        }
        ~ScopedEnv() {
            if (prev) {
                setenv(name, prev->c_str(), 1);
            } else {
                unsetenv(name);
            }
        }
    };

    auto run_to_rgb8 = [](const SynthFixture& fx, const char* te_stream, const char* dit_res) {
        ScopedEnv e1("VESPERFORGE_IMAGE_TEXT_STREAM", te_stream);
        ScopedEnv e2("VESPERFORGE_H3_RESIDENT_LAYERS", dit_res);
        const std::vector<uint32_t> tokens = {1, 5, 9, 13};
        const std::vector<int32_t> tags(tokens.size(), 1);
        const H3RunRequest req{
            .text_encoder = fx.enc_file.c_str(),
            .transformer = fx.dit_file.c_str(),
            .vae = fx.vae_file.c_str(),
            .noise_file = nullptr,
            .dump_stages_dir = nullptr,
            .token_ids = tokens.data(),
            .token_count = tokens.size(),
            .token_tags = tags.data(),
            .sigmas = kPddSigmas.data(),
            .sigma_count = kPddSigmas.size(),
            .latents_mean = fx.vae_cfg.latents_mean.data(),
            .latents_std = fx.vae_cfg.latents_std.data(),
            .width = 64,
            .height = 64,
            .seed = 77,
            .adaln_cache_dir = nullptr,
            .adaln_weight_digest = nullptr,
            .adaln_shards = nullptr,
            .adaln_shard_count = 0,
        };
        void* run = create_h3_run_with_configs(req, fx.enc_cfg, fx.dit_cfg, fx.vae_cfg);
        char err[256] = {};
        H3RunStep step{};
        for (int i = 0; i < 64 && !step.done; ++i) {
            if (vf_h3_run_step(run, &step, err, sizeof(err)) != 0) {
                std::printf("streaming h3_run step failed: %s\n", err);
                vf_h3_run_free(run);
                return std::vector<uint8_t>{};
            }
        }
        uint8_t* rgb = nullptr;
        size_t len = 0;
        uint32_t w = 0;
        uint32_t h = 0;
        std::vector<uint8_t> out;
        if (vf_h3_run_take_rgb8(run, &rgb, &len, &w, &h, &step, err, sizeof(err)) == 0 && rgb) {
            out.assign(rgb, rgb + len);
            vf_h3_free_u8_buf(rgb);
        }
        vf_h3_run_free(run);
        vf::sync_current_thread_streams();
        mx::clear_cache();
        return out;
    };

    for (bool comfy : {false, true}) {
        auto fx = make_fixture(comfy ? "stream_comfy" : "stream_diff");
        if (comfy) {
            mx::save_safetensors(fx.dit_file.string(), build_comfy_dit_tensors(fx.dit_cfg));
        }
        vf::image_text::reset_image_text_stream_run_count();
        const auto rgb_default = run_to_rgb8(fx, "0", "2");
        const uint64_t count_default = vf::image_text::image_text_stream_run_count();
        const auto rgb_stream = run_to_rgb8(fx, "1", "1");
        const uint64_t count_stream = vf::image_text::image_text_stream_run_count();
        const bool eq = !rgb_default.empty() && rgb_default.size() == rgb_stream.size() &&
                        std::memcmp(rgb_default.data(), rgb_stream.data(), rgb_default.size()) == 0;
        check(eq && count_default == 1 && count_stream == 2 &&
              mx::get_active_memory() == 0 && mx::get_cache_memory() == 0,
              comfy ? "h3_run_comfy_streaming_0_ulp_rgb8" : "h3_run_diffusers_streaming_0_ulp_rgb8");
    }

    // In-place same-size/same-inode overwrite of a streamed layer after DenoiseStep 0
    // must be rejected on DenoiseStep 1 with "Staged checkpoint changed" and zero leaked GPU memory.
    {
        auto fx = make_fixture("stream_inplace_mutate");
        ScopedEnv e1("VESPERFORGE_IMAGE_TEXT_STREAM", "0");
        ScopedEnv e2("VESPERFORGE_H3_RESIDENT_LAYERS", "1");
        const std::vector<uint32_t> tokens = {1, 5, 9, 13};
        const std::vector<int32_t> tags(tokens.size(), 1);
        const H3RunRequest req{
            .text_encoder = fx.enc_file.c_str(),
            .transformer = fx.dit_file.c_str(),
            .vae = fx.vae_file.c_str(),
            .noise_file = nullptr,
            .dump_stages_dir = nullptr,
            .token_ids = tokens.data(),
            .token_count = tokens.size(),
            .token_tags = tags.data(),
            .sigmas = kPddSigmas.data(),
            .sigma_count = kPddSigmas.size(),
            .latents_mean = fx.vae_cfg.latents_mean.data(),
            .latents_std = fx.vae_cfg.latents_std.data(),
            .width = 64,
            .height = 64,
            .seed = 99,
            .adaln_cache_dir = nullptr,
            .adaln_weight_digest = nullptr,
            .adaln_shards = nullptr,
            .adaln_shard_count = 0,
        };
        void* run = create_h3_run_with_configs(req, fx.enc_cfg, fx.dit_cfg, fx.vae_cfg);
        char err[256] = {};
        H3RunStep step{};
        bool reached_step1 = false;
        for (int i = 0; i < 64; ++i) {
            if (vf_h3_run_step(run, &step, err, sizeof(err)) != 0) {
                break;
            }
            if (step.stage == H3RunStage::DenoiseStep && step.step_index == 1) {
                reached_step1 = true;
                break;
            }
        }
        check(reached_step1, "h3_run_stream_mutate_step0_ok");

        // Locate transformer_blocks.1.attn.to_q.weight data offset and flip one byte in place.
        struct stat st_before{};
        check(::stat(fx.dit_file.c_str(), &st_before) == 0, "h3_run_stream_mutate_stat_before");
        bool mutated = false;
        const int fd = ::open(fx.dit_file.c_str(), O_RDWR);
        if (fd >= 0) {
            uint64_t hlen = 0;
            if (::pread(fd, &hlen, sizeof(hlen), 0) == static_cast<ssize_t>(sizeof(hlen)) &&
                hlen > 0 && hlen < (16u << 20)) {
                std::string hdr(static_cast<size_t>(hlen), '\0');
                if (::pread(fd, hdr.data(), static_cast<size_t>(hlen), 8) == static_cast<ssize_t>(hlen)) {
                    const auto key_pos = hdr.find("\"transformer_blocks.1.attn.to_q.weight\"");
                    const auto off_pos = key_pos != std::string::npos
                        ? hdr.find("\"data_offsets\"", key_pos) : std::string::npos;
                    const auto lb = off_pos != std::string::npos ? hdr.find('[', off_pos) : std::string::npos;
                    if (lb != std::string::npos) {
                        const uint64_t rel_off = std::strtoull(hdr.c_str() + lb + 1, nullptr, 10);
                        const off_t abs_off = static_cast<off_t>(8 + hlen + rel_off);
                        uint8_t b = 0;
                        if (::pread(fd, &b, 1, abs_off) == 1) {
                            b ^= 0xFFu;
                            if (::pwrite(fd, &b, 1, abs_off) == 1) {
                                mutated = true;
                            }
                        }
                    }
                }
            }
            ::close(fd);
        }
        struct stat st_after{};
        check(mutated && ::stat(fx.dit_file.c_str(), &st_after) == 0 &&
                  st_after.st_ino == st_before.st_ino && st_after.st_size == st_before.st_size,
              "h3_run_stream_mutate_inplace_same_inode_and_size");

        std::memset(err, 0, sizeof(err));
        const int rc = vf_h3_run_step(run, &step, err, sizeof(err));
        check(rc != 0 && std::string_view(err).find("Staged checkpoint changed") != std::string_view::npos,
              "h3_run_stream_mutate_step1_rejects_changed_checkpoint");
        vf_h3_run_free(run);
        vf::sync_current_thread_streams();
        mx::clear_cache();
        check(mx::get_active_memory() == 0 && mx::get_cache_memory() == 0,
              "h3_run_stream_mutate_zero_gpu_memory_after_failure");
    }
}

Array make_u8_json_tensor(const char* text) {
    const size_t n = std::strlen(text);
    return Array(reinterpret_cast<const uint8_t*>(text), {static_cast<int>(n)}, mx::uint8);
}

void encode_nvfp4_weight(std::unordered_map<std::string, Array>& dst,
                         const std::string& prefix,
                         const Array& bf16_w) {
    const int n = bf16_w.shape(0);
    const int k = bf16_w.shape(1);
    const int k_blocks = k / 16;
    const int n_pad = ((n + 127) / 128) * 128;
    const int k_pad = ((k_blocks + 3) / 4) * 4;
    const int n_cb = k_pad / 4;
    const Array w_f32 = mx::contiguous(mx::astype(bf16_w, mx::float32));
    mx::eval(w_f32);
    const float* wf = w_f32.data<float>();
    const float s2 = 0.0025f;

    std::vector<uint8_t> packed(static_cast<size_t>(n) * static_cast<size_t>(k / 2), 0u);
    std::vector<uint8_t> logical_s(static_cast<size_t>(n) * static_cast<size_t>(k_blocks), 0u);
    for (int r = 0; r < n; ++r) {
        for (int kb = 0; kb < k_blocks; ++kb) {
            float amax = 0.0f;
            for (int j = 0; j < 16; ++j) {
                amax = std::fmax(amax, std::fabs(wf[static_cast<size_t>(r) * k + kb * 16 + j]));
            }
            uint8_t sb = 0u;
            float s_f32 = 0.0f;
            if (amax > 0.0f) {
                const float target = std::fmin(amax / (6.0f * s2), 448.0f);
                sb = vf::metal41::encode_fp8_e4m3fn(target);
                if (sb == 0u) sb = 1u;
                if (sb > 0x7Eu) sb = 0x7Eu;
                s_f32 = vf::metal41::decode_fp8_e4m3fn(sb);
            }
            logical_s[static_cast<size_t>(r) * k_blocks + kb] = sb;
            const float inv = (s_f32 > 0.0f) ? (1.0f / (s_f32 * s2)) : 0.0f;
            for (int j = 0; j < 16; j += 2) {
                const size_t i0 = static_cast<size_t>(r) * k + kb * 16 + j;
                const uint8_t n0 = (s_f32 > 0.0f) ? vf::metal41::encode_fp4_e2m1fn(wf[i0] * inv) : 0u;
                const uint8_t n1 = (s_f32 > 0.0f) ? vf::metal41::encode_fp4_e2m1fn(wf[i0 + 1] * inv) : 0u;
                packed[static_cast<size_t>(r) * (k / 2) + kb * 8 + j / 2] =
                    static_cast<uint8_t>(((n0 & 0x0Fu) << 4) | (n1 & 0x0Fu));
            }
        }
    }
    std::vector<uint8_t> blocked(static_cast<size_t>(n_pad) * static_cast<size_t>(k_pad), 0u);
    for (int r = 0; r < n; ++r) {
        const int rb = r / 128;
        const int g4 = (r % 128) / 32;
        const int lane32 = r % 32;
        for (int c = 0; c < k_blocks; ++c) {
            const int cb = c / 4;
            const int k4 = c % 4;
            const size_t idx = (((static_cast<size_t>(rb) * n_cb + cb) * 32u + lane32) * 4u + g4) * 4u + k4;
            blocked[idx] = logical_s[static_cast<size_t>(r) * k_blocks + c];
        }
    }
    dst.emplace(prefix + ".weight", Array(packed.data(), {n, k / 2}, mx::uint8));
    dst.emplace(prefix + ".weight_scale", Array(blocked.data(), {n_pad, k_pad}, mx::uint8));
    dst.emplace(prefix + ".weight_scale_2", Array(s2, mx::float32));
    dst.emplace(prefix + ".comfy_quant",
                make_u8_json_tensor(R"({"format":"nvfp4","full_precision_matrix_mult":true})"));
}

std::unordered_map<std::string, Array> build_comfy_nvfp4_dit_tensors(const H3DitConfig& cfg) {
    std::unordered_map<std::string, Array> m;
    uint32_t seed = 7700;
    const int d = cfg.hidden_size;
    const int inner = cfg.num_heads * cfg.head_dim;
    const int patch_dim = cfg.latent_channels * cfg.patch_size * cfg.patch_size;

    m.emplace("video_patch_proj.weight", synth_f32({d, patch_dim}, seed++));
    m.emplace("video_patch_proj.bias", synth_f32({d}, seed++, 0.01f));
    m.emplace("condition_proj.weight", synth_bf16({d, cfg.text_dim}, seed++));
    m.emplace("condition_proj.bias", synth_bf16({d}, seed++, 0.01f));
    m.emplace("adaln_t_table", synth_f32({16, 8}, seed++, 0.25f));

    for (int i = 0; i < cfg.num_refiner_layers; ++i) {
        const std::string p = "token_refiner.blocks." + std::to_string(i);
        m.emplace(p + ".norm1.weight", synth_norm_bf16(d, seed++));
        m.emplace(p + ".attn.qkv_proj.weight", synth_bf16({3 * inner, d}, seed++));
        m.emplace(p + ".attn.q_norm.weight", synth_norm_bf16(cfg.head_dim, seed++));
        m.emplace(p + ".attn.k_norm.weight", synth_norm_bf16(cfg.head_dim, seed++));
        m.emplace(p + ".attn.out_proj.weight", synth_bf16({d, inner}, seed++));
        m.emplace(p + ".norm2.weight", synth_norm_bf16(d, seed++));
        m.emplace(p + ".mlp.fc1.weight", synth_bf16({2 * cfg.ffn_size, d}, seed++));
        m.emplace(p + ".mlp.fc2.weight", synth_bf16({d, cfg.ffn_size}, seed++));
    }
    m.emplace("token_refiner.final_norm.weight", synth_norm_bf16(d, seed++));

    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string blk = "blocks." + std::to_string(i);
        m.emplace(blk + ".norm1.weight", synth_norm_bf16(d, seed++));
        encode_nvfp4_weight(m, blk + ".attn.qkv_proj", synth_bf16({3 * inner, d}, seed++));
        m.emplace(blk + ".attn.q_norm.weight", synth_norm_bf16(cfg.head_dim, seed++));
        m.emplace(blk + ".attn.k_norm.weight", synth_norm_bf16(cfg.head_dim, seed++));
        encode_nvfp4_weight(m, blk + ".attn.out_proj", synth_bf16({d, inner}, seed++));
        m.emplace(blk + ".norm2.weight", synth_norm_bf16(d, seed++));
        encode_nvfp4_weight(m, blk + ".mlp.fc1", synth_bf16({2 * cfg.ffn_size, d}, seed++));
        encode_nvfp4_weight(m, blk + ".mlp.fc2", synth_bf16({d, cfg.ffn_size}, seed++));
        m.emplace(blk + ".adaln_proj.linear.weight",
                  mx::astype(synth_f32({3 * 6 * d, 8}, seed++), mx::float16));
        m.emplace(blk + ".adaln_proj.linear.bias", synth_bf16({3 * 6 * d}, seed++, 0.01f));
    }

    m.emplace("final_layer.norm.weight", synth_norm_bf16(d, seed++));
    m.emplace("final_layer.adaln_proj.linear.weight",
              mx::astype(synth_f32({2 * d, 8}, seed++), mx::float16));
    m.emplace("final_layer.adaln_proj.linear.bias", synth_bf16({2 * d}, seed++, 0.01f));
    m.emplace("final_layer.video_out.weight", synth_f32({cfg.num_pdd_heads * patch_dim, d}, seed++));
    m.emplace("final_layer.video_out.bias", synth_f32({cfg.num_pdd_heads * patch_dim}, seed++, 0.02f));
    return m;
}

void test_warm_resident_dit_boundary_and_nvfp4_parity() {
    struct ScopedEnv {
        const char* name;
        std::optional<std::string> prev;
        ScopedEnv(const char* k, const char* v) : name(k) {
            if (const char* cur = std::getenv(k)) {
                prev = cur;
            }
            if (v) {
                setenv(k, v, 1);
            } else {
                unsetenv(k);
            }
        }
        ~ScopedEnv() {
            if (prev) {
                setenv(name, prev->c_str(), 1);
            } else {
                unsetenv(name);
            }
        }
    };

    auto fx = make_fixture("nvfp4_warm");
    fx.enc_cfg.num_layers = 4;
    fx.dit_cfg.num_layers = 4;
    fx.dit_cfg.hidden_size = 256;
    fx.dit_cfg.num_heads = 2;
    fx.dit_cfg.head_dim = 128;
    fx.dit_cfg.ffn_size = 512;
    mx::save_safetensors(fx.enc_file.string(), build_qwen_tensors(fx.enc_cfg, 32));
    mx::save_safetensors(fx.dit_file.string(), build_comfy_nvfp4_dit_tensors(fx.dit_cfg));
    vf::sync_current_thread_streams();
    mx::clear_cache();

    const std::vector<uint32_t> tokens = {1, 5, 9, 13};
    const std::vector<int32_t> tags(tokens.size(), 1);
    const std::vector<uint8_t> sync_rgb = run_sync_reference(fx, tokens, 64, 64, 123);
    vf::sync_current_thread_streams();
    mx::clear_cache();

    const auto cache_dir = fx.dir / "nvfp4_adaln_cache";
    std::array<uint8_t, 32> digest{};
    digest.fill(0x5au);
    const auto files = vf::StagedCheckpointFiles(fx.dit_file).safetensors_files();
    const std::string shard_name = files[0].name.string();
    const H3ShardIdentity shard_id{
        .name = shard_name.c_str(),
        .device = static_cast<uint64_t>(files[0].device),
        .inode = static_cast<uint64_t>(files[0].inode),
        .size = static_cast<uint64_t>(files[0].size),
        .mtime_sec = static_cast<int64_t>(files[0].modified.tv_sec),
        .mtime_nsec = static_cast<int64_t>(files[0].modified.tv_nsec),
        .ctime_sec = static_cast<int64_t>(files[0].changed.tv_sec),
        .ctime_nsec = static_cast<int64_t>(files[0].changed.tv_nsec),
    };

    auto run_stepped = [&](const char* resident_env, bool check_boundary, bool check_cache_bound) {
        ScopedEnv env("VESPERFORGE_H3_RESIDENT_LAYERS", resident_env);
        const H3RunRequest req{
            .text_encoder = fx.enc_file.c_str(),
            .transformer = fx.dit_file.c_str(),
            .vae = fx.vae_file.c_str(),
            .noise_file = nullptr,
            .dump_stages_dir = nullptr,
            .token_ids = tokens.data(),
            .token_count = tokens.size(),
            .token_tags = tags.data(),
            .sigmas = kPddSigmas.data(),
            .sigma_count = kPddSigmas.size(),
            .latents_mean = fx.vae_cfg.latents_mean.data(),
            .latents_std = fx.vae_cfg.latents_std.data(),
            .width = 64,
            .height = 64,
            .seed = 123,
            .adaln_cache_dir = cache_dir.c_str(),
            .adaln_weight_digest = digest.data(),
            .adaln_shards = &shard_id,
            .adaln_shard_count = 1,
        };
        void* run = create_h3_run_with_configs(req, fx.enc_cfg, fx.dit_cfg, fx.vae_cfg);
        char err[256] = {};
        H3RunStep step{};
        int warm_ticks = 0;
        size_t max_cache_during_warm = 0;
        bool boundary_checked = false;
        for (int i = 0; i < 64 && !step.done; ++i) {
            const bool was_warm = (step.stage == H3RunStage::WarmResidentDit);
            if (vf_h3_run_step(run, &step, err, sizeof(err)) != 0) {
                std::printf("nvfp4 stepped failed: %s\n", err);
                vf_h3_run_free(run);
                return std::vector<uint8_t>{};
            }
            if (was_warm) {
                ++warm_ticks;
                max_cache_during_warm = std::max(max_cache_during_warm, mx::get_cache_memory());
                if (step.stage == H3RunStage::DenoiseStep && check_boundary) {
                    const auto ws = inspect_h3_run_warm_state_for_test(run);
                    check(ws.resident_layers == 2 && ws.num_layers == 4 &&
                              ws.resident_available_layers == 2 && ws.streamed_available_layers == 0,
                          "warm_resident_dit_boundary_0_to_R_available_and_R_to_N_unavailable");
                    boundary_checked = true;
                }
            }
        }
        if (check_boundary) {
            check(boundary_checked && warm_ticks == 2, "warm_resident_dit_ran_exact_R_ticks");
        }
        if (check_cache_bound) {
            std::printf("nvfp4_warm_max_cache_bytes=%zu warm_ticks=%d\n",
                        max_cache_during_warm, warm_ticks);
            check(warm_ticks == 4 && max_cache_during_warm == 0,
                  "nvfp4_per_layer_finalize_does_not_accumulate_cache_memory");
        }
        uint8_t* raw = nullptr;
        size_t len = 0;
        std::vector<uint8_t> out;
        if (vf_h3_run_take_rgb8(run, &raw, &len, nullptr, nullptr, nullptr, err, sizeof(err)) == 0 && raw) {
            out.assign(raw, raw + len);
            vf_h3_free_u8_buf(raw);
        }
        vf_h3_run_free(run);
        vf::sync_current_thread_streams();
        mx::clear_cache();
        return out;
    };

    clear_h3_adaln_memory_cache();
    reset_h3_adaln_cache_stats();
    // Cold adaln cache, all 4 layers resident: checks 0-ULP parity and bounded NVFP4 finalize cache.
    const auto rgb_nvfp4_cold_res = run_stepped("4", false, true);
    check(rgb_nvfp4_cold_res == sync_rgb, "nvfp4_cold_resident_matches_sync_0_ulp");

    // Warm adaln cache hit, 2 resident + 2 streamed: checks 0-ULP parity and WarmResidentDit boundary.
    const auto rgb_nvfp4_warm_stream = run_stepped("2", true, false);
    check(rgb_nvfp4_warm_stream == sync_rgb, "nvfp4_warm_streamed_matches_sync_0_ulp");
    clear_h3_adaln_memory_cache();
}

} // namespace

int main() {
    test_stepped_run_matches_sync_zero_pixel_diff();
    test_diffusers_truncation_boundary();
    test_mid_run_cancel_zero_memory();
    test_stepped_run_adaln_cache_hit_skips_weights_zero_pixel_diff();
    test_stepped_run_comfy_pruned_end_to_end();
    test_stepped_run_streaming_0_ulp();
    test_warm_resident_dit_boundary_and_nvfp4_parity();
    return failures == 0 ? 0 : 1;
}
