// Staged sequential text-to-image pipeline for MiniMax-H3-Image.
// Numerical reference: huggingface/diffusers@9e047a04 (Apache-2.0).

#include "h3_dit.hpp"
#include "h3_qwen3vl.hpp"
#include "h3_vae.hpp"

#include <CoreFoundation/CoreFoundation.h>
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace vf::h3 {
namespace {

template <class T>
using CFObject = std::unique_ptr<std::remove_pointer_t<T>, decltype(&CFRelease)>;

struct H3ImageRequest {
    const char* text_encoder;
    const char* transformer;
    const char* vae;
    const char* output;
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

struct H3ImageReceipt {
    double total_seconds;
    double encode_seconds;
    double denoise_seconds;
    double decode_seconds;
    size_t steps;
};

void write_error(char* error, size_t capacity, const char* msg) {
    if (error && capacity > 0) {
        std::snprintf(error, capacity, "%s", msg ? msg : "Unknown MiniMax-H3-Image error");
    }
}

void write_png_rgb(const std::string& path, const Array& rgb_hwc) {
    const int h = rgb_hwc.shape(0);
    const int w = rgb_hwc.shape(1);
    // Match Diffusers decoders.py: (image * 255).clamp(0, 255).to(uint8) truncation.
    const auto u8 = mx::contiguous(mx::astype(
        mx::clip(255.0f * rgb_hwc, Array(0.0f), Array(255.0f)), mx::uint8));
    mx::eval(u8);
    const uint8_t* src = u8.data<uint8_t>();
    const size_t pixels = static_cast<size_t>(w) * static_cast<size_t>(h);
    std::vector<uint8_t> rgba(pixels * 4, 255);
    for (size_t i = 0; i < pixels; ++i) {
        std::memcpy(rgba.data() + 4 * i, src + 3 * i, 3);
    }

    CFObject<CFDataRef> bytes(CFDataCreate(nullptr, rgba.data(), rgba.size()), CFRelease);
    if (!bytes) {
        throw std::runtime_error("Failed to allocate PNG image bytes");
    }
    CFObject<CGDataProviderRef> provider(CGDataProviderCreateWithCFData(bytes.get()), CFRelease);
    CFObject<CGColorSpaceRef> colors(CGColorSpaceCreateWithName(kCGColorSpaceSRGB), CFRelease);
    if (!provider || !colors) {
        throw std::runtime_error("Failed to initialize PNG color space");
    }
    CFObject<CGImageRef> cg(
        CGImageCreate(w, h, 8, 32, static_cast<size_t>(w) * 4, colors.get(),
                      static_cast<CGBitmapInfo>(kCGImageAlphaNoneSkipLast), provider.get(), nullptr,
                      false, kCGRenderingIntentDefault),
        CFRelease);
    CFObject<CFURLRef> url(CFURLCreateFromFileSystemRepresentation(
        nullptr, reinterpret_cast<const UInt8*>(path.c_str()), path.size(), false), CFRelease);
    if (!cg || !url) {
        throw std::runtime_error("Failed to create PNG image destination");
    }
    CFObject<CGImageDestinationRef> dest(
        CGImageDestinationCreateWithURL(url.get(), CFSTR("public.png"), 1, nullptr), CFRelease);
    if (!dest) {
        throw std::runtime_error("Failed to open PNG output file");
    }
    CGImageDestinationAddImage(dest.get(), cg.get(), nullptr);
    if (!CGImageDestinationFinalize(dest.get())) {
        throw std::runtime_error("Failed to finalize PNG output");
    }
}

Array load_initial_noise(const char* noise_path, uint64_t seed, int c, int lat_h, int lat_w) {
    const mx::Shape expected{1, c, lat_h, lat_w};
    if (!noise_path || noise_path[0] == '\0') {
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
            throw std::runtime_error("Noise tensor shape does not match [1, 24, height/16, width/16]");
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

} // namespace
} // namespace vf::h3

extern "C" int vf_h3_image_generate(const void* req_ptr, void* receipt_ptr,
                                    char* error, size_t error_cap) noexcept {
    using namespace vf;
    using namespace vf::h3;
    try {
        if (!req_ptr || !receipt_ptr) {
            write_error(error, error_cap, "Null request or receipt pointer");
            return -1;
        }
        mx::set_default_device(mx::Device::gpu);
        const auto& req = *static_cast<const H3ImageRequest*>(req_ptr);
        auto& receipt = *static_cast<H3ImageReceipt*>(receipt_ptr);
        receipt = H3ImageReceipt{};

        if (req.width < 32 || req.width > 4096 || req.height < 32 || req.height > 4096 ||
            req.width % 32 != 0 || req.height % 32 != 0) {
            write_error(error, error_cap, "Width and height must be multiples of 32 from 32 to 4096");
            return -1;
        }
        if (!req.token_ids || req.token_count == 0 || req.token_count > 4096) {
            write_error(error, error_cap, "H3 image generation requires 1 to 4096 prompt tokens");
            return -1;
        }
        if (req.token_tags) {
            for (size_t i = 0; i < req.token_count; ++i) {
                if (req.token_tags[i] != 1) {
                    write_error(error, error_cap, "H3 text-to-image requires all token_tags to be 1");
                    return -1;
                }
            }
        }
        if (!req.sigmas || req.sigma_count != 7) {
            write_error(error, error_cap, "H3 image generation requires the 6-step PDD schedule (7 sigma values)");
            return -1;
        }
        if (!req.latents_mean || !req.latents_std) {
            write_error(error, error_cap, "H3 image generation requires 24-channel VAE latents_mean and latents_std");
            return -1;
        }

        const auto t_total_start = std::chrono::steady_clock::now();
        const bool dump = req.dump_stages_dir && req.dump_stages_dir[0] != '\0';
        std::unordered_map<std::string, Array> stage_dump;

        if (dump) {
            std::vector<int32_t> ids_i32(req.token_count);
            for (size_t i = 0; i < req.token_count; ++i) {
                ids_i32[i] = static_cast<int32_t>(req.token_ids[i]);
            }
            stage_dump.emplace("token_ids", Array(ids_i32.data(), {static_cast<int>(req.token_count)}, mx::int32));
            if (req.token_tags) {
                stage_dump.emplace(
                    "token_tags", Array(req.token_tags, {static_cast<int>(req.token_count)}, mx::int32));
            }
        }

        // Stage 1: Load 50-layer Qwen3-VL encoder -> encode -> unload + clear_cache.
        const auto t_enc_start = std::chrono::steady_clock::now();
        Array hidden_50(0.0f);
        {
            const Qwen3VlConfig enc_cfg{};
            Weights enc_weights = load_qwen3vl_weights(req.text_encoder, enc_cfg.num_layers);
            hidden_50 = encode_qwen3vl_text(
                enc_weights, std::span<const uint32_t>(req.token_ids, req.token_count), enc_cfg);
            mx::eval(hidden_50);
        }
        mx::clear_cache();
        receipt.encode_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_enc_start).count();
        if (dump) {
            stage_dump.emplace("hidden_states_50", mx::astype(hidden_50, mx::float32));
        }

        // Stage 2: Load DiT -> TokenRefiner -> precompute AdaLN & unload -> 6-step PDD -> unload + clear_cache.
        const auto t_denoise_start = std::chrono::steady_clock::now();
        const int lat_h = req.height / 16;
        const int lat_w = req.width / 16;
        const size_t num_steps = req.sigma_count - 1;
        receipt.steps = num_steps;

        Array latents = load_initial_noise(req.noise_file, req.seed, 24, lat_h, lat_w);
        mx::eval(latents);
        if (dump) {
            stage_dump.emplace("initial_noise", latents);
        }

        {
            const H3DitConfig dit_cfg{};
            Weights dit_weights = load_h3_dit_weights(req.transformer);
            const auto refined_text = run_h3_token_refiner(dit_weights, hidden_50, dit_cfg);
            const auto rope = build_h3_mm_rope(static_cast<int>(req.token_count), lat_h, lat_w, dit_cfg);

            // FP32 round-trip timesteps: t_k = f32(1 - f32(sigma_k)), sigma_eff_k = 1 - t_k.
            std::vector<float> t_steps(req.sigma_count);
            std::vector<float> sigma_eff(req.sigma_count);
            for (size_t i = 0; i < req.sigma_count; ++i) {
                const float s = req.sigmas[i];
                const float t = 1.0f - s;
                t_steps[i] = t;
                sigma_eff[i] = 1.0f - t;
            }

            std::vector<float> unique_ts;
            for (size_t k = 0; k < num_steps; ++k) {
                push_unique_timestep(unique_ts, t_steps[k]);
            }
            const auto adaln = precompute_h3_adaln(dit_weights, unique_ts, dit_cfg, true);

            if (dump) {
                stage_dump.emplace("token_refiner_out", mx::astype(refined_text, mx::float32));
                stage_dump.emplace("rope_cos", mx::squeeze(rope.cos, 1));
                stage_dump.emplace("rope_sin", mx::squeeze(rope.sin, 1));
            }

            for (size_t k = 0; k < num_steps; ++k) {
                // In T2I, both text and image rows receive t_k (differing by modality tag).
                const auto vel = h3_dit_forward_step(
                    dit_weights, latents, refined_text, rope, t_steps[k], t_steps[k],
                    static_cast<int>(k), &adaln, dit_cfg);
                // Positive '+' velocity Euler update: x_{k+1} = x_k + (sigma_eff_k - sigma_eff_{k+1}) * v_k.
                const float dt = sigma_eff[k] - sigma_eff[k + 1];
                latents = latents + Array(dt) * vel;
                mx::eval(vel, latents);
                if (dump) {
                    stage_dump.emplace("step_" + std::to_string(k) + "_vel", vel);
                    stage_dump.emplace("step_" + std::to_string(k) + "_latent", latents);
                }
            }
        }
        mx::clear_cache();
        receipt.denoise_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_denoise_start).count();

        // Stage 3: Load 24L 2D ViT-VAE -> 256px Round-Robin tiled decode -> PNG -> unload + clear_cache.
        const auto t_dec_start = std::chrono::steady_clock::now();
        Array rgb_hwc(0.0f);
        {
            H3VaeConfig vae_cfg{};
            std::copy_n(req.latents_mean, 24, vae_cfg.latents_mean.begin());
            std::copy_n(req.latents_std, 24, vae_cfg.latents_std.begin());
            Weights vae_weights = load_h3_vae_weights(req.vae);
            rgb_hwc = h3_vae_decode(vae_weights, latents, vae_cfg);
            mx::eval(rgb_hwc);
        }
        mx::clear_cache();
        if (!mx::all(mx::isfinite(rgb_hwc)).item<bool>()) {
            throw std::runtime_error("H3 VAE produced non-finite RGB output");
        }
        write_png_rgb(req.output, rgb_hwc);
        receipt.decode_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_dec_start).count();

        if (dump) {
            stage_dump.emplace("vae_rgb", rgb_hwc);
            const std::filesystem::path dump_dir(req.dump_stages_dir);
            std::filesystem::create_directories(dump_dir);
            mx::save_safetensors((dump_dir / "h3_stages.safetensors").string(), stage_dump);
        }

        receipt.total_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_total_start).count();
        return 0;
    } catch (const std::exception& ex) {
        write_error(error, error_cap, ex.what());
        return -1;
    } catch (...) {
        write_error(error, error_cap, "Unknown non-standard exception in MiniMax-H3-Image");
        return -1;
    }
}
