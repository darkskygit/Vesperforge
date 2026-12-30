// Synthetic parity suite for the MiniMax-H3-Image 24L 2D ViT-VAE decoder.
//
//   c++ -std=c++20 -O2 -Wall -Wextra -Inative -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" tests/native_h3_vae.cpp \
//     native/h3_vae.cpp -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" \
//     -lmlx -lobjc -o target/native_h3_vae
//   target/native_h3_vae
//
// 1. Verifies Diffusers round-robin 256px (64px min overlap) tiling geometry
//    and stitched 2x2 tile reconstruction on a synthetic 384x384 (24x24 latent)
//    grid with post_quant_conv, SwiGLU FFN, weightless QK RMSNorm and scale1/2.
// 2. Verifies 4 register + 1 zero cls suffix token concatenation and stripping.
// 3. Verifies ImageNet denormalization, config latents_mean/std and half-dim
//    2*pi center-aligned [-1, 1) 2D RoPE (rope_dim_ratio=0.5).
// 4. Verifies batched tile decode against one tile per pass, with hit counts and peak memory.

#include "h3_vae.hpp"
#include <mlx/primitives.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <numbers>
#include <optional>
#include <set>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace vf::h3 {
uint64_t vae_pipe_stage_step_count() noexcept;
} // namespace vf::h3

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

Array synth_f32(mx::Shape shape, uint32_t seed, float scale = 0.05f) {
    return mx::random::normal(shape, mx::float32, 0.0f, scale, mx::random::key(seed));
}

Weights build_tiny_vae_weights(const H3VaeConfig& cfg) {
    Weights w;
    uint32_t seed = 1200;
    const int d = cfg.hidden_size;
    const int ffn_inner = d * cfg.ffn_mult;
    const int out_dim = 3 * cfg.patch_pixels * cfg.patch_pixels;

    w.tensors.emplace("post_quant_conv.weight",
                      synth_f32({cfg.latent_channels, cfg.latent_channels, 1, 1}, seed++, 0.1f));
    w.tensors.emplace("post_quant_conv.bias", synth_f32({cfg.latent_channels}, seed++, 0.01f));
    w.tensors.emplace("decoder.proj_in.weight", synth_f32({d, cfg.latent_channels}, seed++));
    w.tensors.emplace("decoder.proj_in.bias", synth_f32({d}, seed++, 0.01f));
    w.tensors.emplace("decoder.register_tokens", synth_f32({1, cfg.num_registers, d}, seed++, 0.1f));

    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string b = "decoder.transformer_blocks." + std::to_string(i);
        w.tensors.emplace(b + ".norm1.weight", 1.0f + synth_f32({d}, seed++, 0.02f));
        w.tensors.emplace(b + ".attn.to_q.weight", synth_f32({d, d}, seed++));
        w.tensors.emplace(b + ".attn.to_q.bias", synth_f32({d}, seed++, 0.01f));
        w.tensors.emplace(b + ".attn.to_k.weight", synth_f32({d, d}, seed++));
        w.tensors.emplace(b + ".attn.to_k.bias", synth_f32({d}, seed++, 0.01f));
        w.tensors.emplace(b + ".attn.to_v.weight", synth_f32({d, d}, seed++));
        w.tensors.emplace(b + ".attn.to_v.bias", synth_f32({d}, seed++, 0.01f));
        w.tensors.emplace(b + ".attn.to_out.0.weight", synth_f32({d, d}, seed++));
        w.tensors.emplace(b + ".attn.to_out.0.bias", synth_f32({d}, seed++, 0.01f));
        w.tensors.emplace(b + ".scale1", 0.5f + synth_f32({d}, seed++, 0.05f));
        w.tensors.emplace(b + ".norm2.weight", 1.0f + synth_f32({d}, seed++, 0.02f));
        w.tensors.emplace(b + ".ff.net.0.proj.weight", synth_f32({2 * ffn_inner, d}, seed++));
        w.tensors.emplace(b + ".ff.net.0.proj.bias", synth_f32({2 * ffn_inner}, seed++, 0.01f));
        w.tensors.emplace(b + ".ff.net.2.weight", synth_f32({d, ffn_inner}, seed++));
        w.tensors.emplace(b + ".ff.net.2.bias", synth_f32({d}, seed++, 0.01f));
        w.tensors.emplace(b + ".scale2", 0.5f + synth_f32({d}, seed++, 0.05f));
    }

    w.tensors.emplace("decoder.norm_out.weight", 1.0f + synth_f32({d}, seed++, 0.02f));
    w.tensors.emplace("decoder.norm_out.bias", synth_f32({d}, seed++, 0.01f));
    w.tensors.emplace("decoder.proj_out.weight", synth_f32({out_dim, d}, seed++));
    w.tensors.emplace("decoder.proj_out.bias", synth_f32({out_dim}, seed++, 0.01f));
    return w;
}

void test_tiling_and_register_tokens() {
    H3VaeConfig tiny{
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
    tiny.latents_mean[0] = 0.25f;
    tiny.latents_std[0] = 1.5f;

    // 384px -> 2 tiles of 256px with 128px overlap (starts [0, 128]).
    const auto plan_384 = h3_vae_split_tiles(384, 256, 64, 16);
    check(plan_384.starts.size() == 2 && plan_384.starts[0] == 0 && plan_384.starts[1] == 128 &&
              plan_384.overlaps[0] == 128,
          "tiling_plan_384px_round_robin");

    // 768px -> 4 tiles of 256px, uneven Round-Robin overlaps [96, 80, 80], starts [0, 160, 336, 512].
    const auto plan_768 = h3_vae_split_tiles(768, 256, 64, 16);
    check(plan_768.starts == std::vector<int>({0, 160, 336, 512}) &&
              plan_768.overlaps == std::vector<int>({96, 80, 80}),
          "tiling_plan_768px_uneven_round_robin");

    // 1024px -> 5 tiles of 256px, total slack 256px -> overlaps [64, 64, 64, 64], starts [0, 192, 384, 576, 768].
    const auto plan_1024 = h3_vae_split_tiles(1024, 256, 64, 16);
    check(plan_1024.starts.size() == 5 && plan_1024.starts.front() == 0 &&
              plan_1024.starts.back() == 768 && plan_1024.overlaps.size() == 4,
          "tiling_plan_1024px_round_robin");

    Weights w1 = build_tiny_vae_weights(tiny);
    const auto latent = synth_f32({1, tiny.latent_channels, 24, 24}, 4201, 0.5f);
    const auto rgb = mx::contiguous(h3_vae_decode(w1, latent, tiny));
    mx::eval(rgb);

    check(rgb.shape() == mx::Shape({384, 384, 3}), "tiled_decode_output_shape_384x384x3");
    const bool in_range = mx::all((rgb >= 0.0f) & (rgb <= 1.0f)).item<bool>();
    check(in_range, "tiled_decode_values_in_0_1");

    // Verify exact stitched pixel values on a 256x384 (16x24 latent) 2-tile horizontal strip.
    const auto strip_z = synth_f32({1, tiny.latent_channels, 16, 24}, 4203, 0.5f);
    const auto stitched = mx::contiguous(h3_vae_decode(w1, strip_z, tiny));
    const Array mean_arr(tiny.latents_mean.data(), {1, 24, 1, 1}, mx::float32);
    const Array std_arr(tiny.latents_std.data(), {1, 24, 1, 1}, mx::float32);
    const auto z_denorm = strip_z * std_arr + mean_arr;
    const auto left_raw = mx::contiguous(h3_vae_decode_tile(
        w1, mx::slice(z_denorm, {0, 0, 0, 0}, {1, 24, 16, 16}), tiny));
    const auto right_raw = mx::contiguous(h3_vae_decode_tile(
        w1, mx::slice(z_denorm, {0, 0, 0, 8}, {1, 24, 16, 24}), tiny));
    mx::eval(stitched, left_raw, right_raw);
    const float* sp = stitched.data<float>();
    const float* lp = left_raw.data<float>();
    const float* rp = right_raw.data<float>();
    double max_stitch_err = 0.0;
    for (int y = 0; y < 256; ++y) {
        for (int x = 0; x < 384; ++x) {
            for (int ch = 0; ch < 3; ++ch) {
                double raw_v = 0.0;
                if (x < 128) {
                    raw_v = lp[(y * 256 + x) * 3 + ch];
                } else if (x < 256) {
                    const double t = static_cast<double>(x - 128) / 128.0;
                    const double lv = lp[(y * 256 + x) * 3 + ch];
                    const double rv = rp[(y * 256 + (x - 128)) * 3 + ch];
                    raw_v = lv * (1.0 - t) + rv * t;
                } else {
                    raw_v = rp[(y * 256 + (x - 128)) * 3 + ch];
                }
                double exp_v = raw_v * tiny.imagenet_std[ch] + tiny.imagenet_mean[ch];
                exp_v = std::clamp(exp_v, 0.0, 1.0);
                const double got_v = sp[(y * 384 + x) * 3 + ch];
                max_stitch_err = std::max(max_stitch_err, std::abs(got_v - exp_v));
            }
        }
    }
    std::printf("vae_stitch_256x384 max_err=%.3e\n", max_stitch_err);
    check(max_stitch_err < 1e-5, "tiled_decode_stitched_values_match_reference");

    // Verify suffix register tokens participate in attention and affect output.
    Weights w2 = build_tiny_vae_weights(tiny);
    w2.tensors.at("decoder.register_tokens") = mx::zeros({1, tiny.num_registers, tiny.hidden_size}, mx::float32);
    const auto single_z = synth_f32({1, tiny.latent_channels, 4, 4}, 4202, 0.5f);
    const auto out_with_reg = h3_vae_decode_tile(w1, single_z, tiny);
    const auto out_zero_reg = h3_vae_decode_tile(w2, single_z, tiny);
    mx::eval(out_with_reg, out_zero_reg);
    check(!mx::array_equal(out_with_reg, out_zero_reg).item<bool>(),
          "suffix_register_tokens_participate_in_vit_attention");
}

void test_imagenet_denormalize_and_half_rope() {
    const std::vector<float> raw_host = {
        0.0f, 0.0f, 0.0f,
        1.0f, -1.0f, 0.5f,
    };
    const Array raw(raw_host.data(), {1, 2, 3}, mx::float32);
    const auto denorm = mx::contiguous(h3_imagenet_denormalize(raw));
    mx::eval(denorm);
    const float* p = denorm.data<float>();

    const double err0 = std::max({
        std::abs(p[0] - 0.485),
        std::abs(p[1] - 0.456),
        std::abs(p[2] - 0.406),
    });
    const double err1 = std::max({
        std::abs(p[3] - (0.485 + 0.229)),
        std::abs(p[4] - (0.456 - 0.224)),
        std::abs(p[5] - (0.406 + 0.5 * 0.225)),
    });
    check(err0 < 1e-6 && err1 < 1e-6, "imagenet_denormalization_exact");

    // Half-dim 2D RoPE (head_dim=64, ratio=0.5 -> rotary_dim=32 -> half_rot=16),
    // 2x2 grid + 5 suffix tokens -> 9 rows total.
    const auto [cos_t, sin_t] = build_h3_vae_2d_rope(2, 2, 5, 64, 0.5, 100.0);
    const auto cos_c = mx::contiguous(cos_t);
    const auto sin_c = mx::contiguous(sin_t);
    mx::eval(cos_c, sin_c);
    check(cos_c.shape() == mx::Shape({9, 1, 16}), "vae_half_2d_rope_shape_9x1x16");
    const float* cp = cos_c.data<float>();
    const float* sp = sin_c.data<float>();

    // Token 0 has y = -0.5, freq 0 = 1.0 -> angle = 2*pi*(-0.5) = -pi -> cos = -1.0.
    const double expected_cos_y0 = std::cos(2.0 * std::numbers::pi * (-0.5));
    check(std::abs(cp[0] - expected_cos_y0) < 1e-5, "vae_half_2d_rope_2pi_center_aligned");
    // Suffix token (index 4) has pos=(0, 0) -> cos=1.0, sin=0.0.
    check(std::abs(cp[4 * 16] - 1.0f) < 1e-6f && std::abs(sp[4 * 16]) < 1e-6f,
          "vae_half_2d_rope_suffix_tokens_unrotated");
}

struct ScopedEnvVar {
    std::string name;
    std::optional<std::string> prev;

    ScopedEnvVar(const char* key, const char* value) : name(key) {
        if (const char* cur = std::getenv(key)) {
            prev = std::string(cur);
        }
        if (value) {
            setenv(name.c_str(), value, 1);
        } else {
            unsetenv(name.c_str());
        }
    }

    ~ScopedEnvVar() {
        if (prev) {
            setenv(name.c_str(), prev->c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }

    ScopedEnvVar(const ScopedEnvVar&) = delete;
    ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;
};

struct ScopedDefaultDevice {
    mx::Device prev;

    explicit ScopedDefaultDevice(mx::Device target) : prev(mx::default_device()) {
        mx::set_default_device(target);
    }

    ~ScopedDefaultDevice() {
        mx::set_default_device(prev);
    }

    ScopedDefaultDevice(const ScopedDefaultDevice&) = delete;
    ScopedDefaultDevice& operator=(const ScopedDefaultDevice&) = delete;
};

bool all_finite(const Array& a) {
    const auto f = mx::all(mx::isfinite(a));
    mx::eval(f);
    return f.item<bool>();
}

bool bit_equal_f32(const Array& a, const Array& b) {
    const auto ac = mx::contiguous(a);
    const auto bc = mx::contiguous(b);
    mx::eval(ac, bc);
    mx::synchronize();
    if (ac.shape() != bc.shape() || ac.dtype() != mx::float32 || bc.dtype() != mx::float32 ||
        ac.nbytes() != bc.nbytes()) {
        return false;
    }
    return std::memcmp(ac.data<float>(), bc.data<float>(), ac.nbytes()) == 0;
}

bool poison_metal_pool_qnan_and_verify_reuse(const mx::Shape& shape, int count = 4) {
    mx::synchronize();
    mx::clear_cache();

    size_t nelems = 1;
    for (int d : shape) {
        nelems *= static_cast<size_t>(d);
    }
    const size_t nbytes = nelems * sizeof(uint32_t);

    std::set<const void*> addrs;
    {
        std::vector<Array> junk;
        junk.reserve(static_cast<size_t>(count));
        for (int k = 0; k < count; ++k) {
            auto buffer = mx::allocator::malloc(nbytes);
            void* raw = buffer.buffer().raw_ptr();
            Array a(std::move(buffer), shape, mx::float32);
            const uint32_t pattern = 0x7fc0deadU + static_cast<uint32_t>(k);
            auto* dst = static_cast<uint32_t*>(raw);
            std::fill_n(dst, nelems, pattern);
            if (dst[0] != pattern || dst[nelems - 1] != pattern) {
                return false;
            }
            addrs.insert(raw);
            junk.push_back(std::move(a));
        }
        mx::synchronize();
    }
    if (addrs.size() != static_cast<size_t>(count)) {
        return false;
    }

    // Verify a same-shape allocation actually recycles one of the poisoned pool addresses,
    // then re-poison it before returning it to the pool without calling clear_cache().
    bool reused = false;
    {
        auto probe = mx::allocator::malloc(nbytes);
        void* raw = probe.buffer().raw_ptr();
        Array a(std::move(probe), shape, mx::float32);
        reused = addrs.contains(raw);
        auto* dst = static_cast<uint32_t*>(raw);
        std::fill_n(dst, nelems, 0x7fc0deadU);
    }
    return reused;
}

void test_vae_pipe_stage_0_ulp_and_gating() {
    ScopedDefaultDevice gpu_dev(mx::Device::gpu);
    ScopedEnvVar single_tile("VESPERFORGE_H3_VAE_TILE_BATCH", "0");
    const auto make_cfg = [](int num_layers) {
        H3VaeConfig cfg{
            .num_layers = num_layers,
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
        cfg.latents_mean[0] = 0.25f;
        cfg.latents_std[0] = 1.5f;
        return cfg;
    };

    // 1. Table-driven GPU parity & step-count checks across single-tile and multi-tile
    //    geometries (non-multiple-of-4 and exact multiple-of-4 layer counts).
    struct PipeCase {
        const char* name;
        int num_layers;
        int lat_h;
        int lat_w;
        bool multi_tile;
        uint64_t expected_hits;
        uint32_t seed;
    };
    const PipeCase cases[] = {
        {"vae_pipe_stage_single_tile_6l_hits_and_0_ulp", 6, 8, 8, false, 2, 4301},
        {"vae_pipe_stage_multi_tile_5l_hits_and_0_ulp", 5, 24, 24, true, 8, 4302},
        {"vae_pipe_stage_multi_tile_8l_hits_and_0_ulp", 8, 16, 24, true, 4, 4303},
    };
    for (const auto& tc : cases) {
        const H3VaeConfig cfg = make_cfg(tc.num_layers);
        const Weights w = build_tiny_vae_weights(cfg);
        const Array lat = synth_f32({1, cfg.latent_channels, tc.lat_h, tc.lat_w}, tc.seed, 0.4f);
        mx::eval(lat);

        const auto run_decode = [&]() {
            return tc.multi_tile ? h3_vae_decode(w, lat, cfg) : h3_vae_decode_tile(w, lat, cfg);
        };

        Array stock_out(0.0f);
        uint64_t stock_hits = 0;
        {
            ScopedEnvVar disable("VESPERFORGE_H3_VAE_PIPE_STAGE", "0");
            const uint64_t c0 = vae_pipe_stage_step_count();
            stock_out = run_decode();
            mx::eval(stock_out);
            stock_hits = vae_pipe_stage_step_count() - c0;
        }

        const bool pool_reused = poison_metal_pool_qnan_and_verify_reuse(stock_out.shape(), 4);
        Array pipe_out(0.0f);
        uint64_t pipe_hits = 0;
        {
            ScopedEnvVar enable("VESPERFORGE_H3_VAE_PIPE_STAGE", nullptr);
            const uint64_t c0 = vae_pipe_stage_step_count();
            pipe_out = run_decode();
            mx::eval(pipe_out);
            pipe_hits = vae_pipe_stage_step_count() - c0;
        }

        check(pool_reused && stock_hits == 0 && pipe_hits == tc.expected_hits &&
                  all_finite(pipe_out) && bit_equal_f32(pipe_out, stock_out),
              tc.name);
    }

    // 2. CPU default device must bypass GPU stage pipelining (0 hits) on single and multi-tile.
    {
        const H3VaeConfig cfg = make_cfg(5);
        const Weights w = build_tiny_vae_weights(cfg);
        const Array lat_single = synth_f32({1, cfg.latent_channels, 4, 4}, 4304, 0.4f);
        const Array lat_multi = synth_f32({1, cfg.latent_channels, 16, 24}, 4305, 0.4f);
        mx::eval(lat_single, lat_multi);

        ScopedEnvVar enable("VESPERFORGE_H3_VAE_PIPE_STAGE", nullptr);
        ScopedDefaultDevice cpu_dev(mx::Device::cpu);
        const uint64_t c0 = vae_pipe_stage_step_count();
        const Array out_single = h3_vae_decode_tile(w, lat_single, cfg);
        const Array out_multi = h3_vae_decode(w, lat_multi, cfg);
        mx::eval(out_single, out_multi);
        const uint64_t cpu_hits = vae_pipe_stage_step_count() - c0;
        check(cpu_hits == 0 && all_finite(out_single) && all_finite(out_multi),
              "vae_pipe_stage_cpu_device_zero_hits");
    }
}

void test_h3_vae_fused_qk_rope_and_swiglu_guards() {
    if (!mx::metal::is_available()) {
        return;
    }
    ScopedDefaultDevice gpu_dev(mx::Device::gpu);

    auto memcmp_eq = [](const Array& a, const Array& b) {
        Array ac = mx::contiguous(a);
        Array bc = mx::contiguous(b);
        mx::eval(ac, bc);
        mx::synchronize();
        return ac.shape() == bc.shape() && ac.dtype() == bc.dtype() && ac.nbytes() == bc.nbytes() &&
               std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
    };

    // 1. Fused FP32 weightless QK RMSNorm + partial 2D RoPE + pack [N, H, 64] -> [1, H, N, 64].
    {
        constexpr int n = 8, h = 4, d = 64, half_rot = 16;
        std::vector<float> xh(static_cast<size_t>(n * h * d), 0.0f);
        std::vector<float> ch(static_cast<size_t>(n * half_rot), 1.0f);
        std::vector<float> sh(static_cast<size_t>(n * half_rot), 0.0f);
        const float ext_vals[6] = {1e4f, -1e4f, 1e-5f, -1e-5f, 0.0f, -0.0f};
        for (int r = 0; r < n; ++r) {
            for (int hi = 0; hi < h; ++hi) {
                for (int c = 0; c < d; ++c) {
                    const size_t idx = static_cast<size_t>((r * h + hi) * d + c);
                    if (r == 0) {
                        xh[idx] = ext_vals[(hi * d + c) % 6];
                    } else if (r == 1) {
                        xh[idx] = -0.0f;
                    } else if (r == 2 && hi == 1 && c == 7) {
                        xh[idx] = std::numeric_limits<float>::quiet_NaN();
                    } else {
                        xh[idx] = static_cast<float>(static_cast<int>((idx * 13u) % 23u) - 11) * 0.15f;
                    }
                }
            }
            for (int f = 0; f < half_rot; ++f) {
                const float ang = static_cast<float>(r * 16 + f) * 0.17f;
                ch[static_cast<size_t>(r * half_rot + f)] = std::cos(ang);
                sh[static_cast<size_t>(r * half_rot + f)] = std::sin(ang);
            }
        }
        Array x(xh.data(), {n, h, d}, mx::float32);
        Array c_t(ch.data(), {n, 1, half_rot}, mx::float32);
        Array s_t(sh.data(), {n, 1, half_rot}, mx::float32);
        mx::eval(x, c_t, s_t);

        Array ref(0.0f), got(0.0f);
        {
            ScopedEnvVar off("VESPERFORGE_H3_VAE_FUSED", "0");
            const uint64_t b = h3_vae_qk_norm_rope_hits();
            ref = h3_vae_qk_norm_partial_rope_pack(x, c_t, s_t, 1e-5f);
            mx::eval(ref);
            check(h3_vae_qk_norm_rope_hits() == b, "h3_vae_qk_rope env=0 must record 0 hits");
        }
        {
            ScopedEnvVar on("VESPERFORGE_H3_VAE_FUSED", "1");
            const uint64_t b = h3_vae_qk_norm_rope_hits();
            got = h3_vae_qk_norm_partial_rope_pack(x, c_t, s_t, 1e-5f);
            mx::eval(got);
            check(h3_vae_qk_norm_rope_hits() == b + 1u, "h3_vae_qk_rope env=1 must increment hits");
            check(memcmp_eq(got, ref), "h3_vae_qk_rope 0-ULP (ext+-0+qNaN)");
            Array finite_row0 = mx::slice(got, {0, 0, 0, 0}, {1, h, 1, d});
            mx::eval(finite_row0);
            check(mx::all(mx::isfinite(finite_row0)).item<bool>(), "h3_vae_qk_rope finite extreme row");

            // 1D offset-by-1 unaligned reshape.
            const int nelem = static_cast<int>(x.size());
            Array cat = mx::concatenate({mx::zeros({1}, mx::float32), mx::reshape(x, {nelem})}, 0);
            mx::eval(cat);
            Array unaligned = mx::reshape(mx::slice(cat, {1}, {1 + nelem}), {n, h, d});
            mx::eval(unaligned);
            check(unaligned.flags().row_contiguous &&
                      (reinterpret_cast<uintptr_t>(unaligned.data<void>()) % 16u) != 0u,
                  "h3_vae_qk_rope offset-by-1 must be row_contiguous and unaligned");
            const uint64_t bu = h3_vae_qk_norm_rope_hits();
            Array got_u = h3_vae_qk_norm_partial_rope_pack(unaligned, c_t, s_t, 1e-5f);
            mx::eval(got_u);
            check(h3_vae_qk_norm_rope_hits() == bu + 1u, "h3_vae_qk_rope unaligned must hit");
            check(memcmp_eq(got_u, ref), "h3_vae_qk_rope unaligned 0-ULP");

            // True lazy strided slice for x and non-contiguous cos/sin.
            Array wide = mx::concatenate({x, x}, 2);
            Array c_wide = mx::concatenate({c_t, c_t}, 2);
            Array s_wide = mx::concatenate({s_t, s_t}, 2);
            mx::eval(wide, c_wide, s_wide);
            Array lazy_strided = mx::slice(wide, {0, 0, 0}, {n, h, d});
            Array c_lazy = mx::slice(c_wide, {0, 0, 0}, {n, 1, half_rot});
            Array s_lazy = mx::slice(s_wide, {0, 0, 0}, {n, 1, half_rot});
            check(!lazy_strided.is_available() && !c_lazy.is_available() && !s_lazy.is_available(),
                  "h3_vae_qk_rope lazy slices must be unevaluated");
            const uint64_t bl = h3_vae_qk_norm_rope_hits();
            Array got_lazy = h3_vae_qk_norm_partial_rope_pack(lazy_strided, c_lazy, s_lazy, 1e-5f);
            mx::eval(got_lazy);
            check(h3_vae_qk_norm_rope_hits() == bl + 1u, "h3_vae_qk_rope lazy strided must hit");
            check(memcmp_eq(got_lazy, ref), "h3_vae_qk_rope lazy strided 0-ULP");

            // Non-64 head_dim negative guard (+0 hits).
            Array x32 = mx::ones({4, 2, 32}, mx::float32);
            Array c8 = mx::ones({4, 1, 8}, mx::float32);
            Array s8 = mx::zeros({4, 1, 8}, mx::float32);
            mx::eval(x32, c8, s8);
            const uint64_t b32 = h3_vae_qk_norm_rope_hits();
            Array out32 = h3_vae_qk_norm_partial_rope_pack(x32, c8, s8, 1e-5f);
            mx::eval(out32);
            check(h3_vae_qk_norm_rope_hits() == b32, "h3_vae_qk_rope head_dim!=64 must record 0 hits");

            // CPU negative guard.
            ScopedDefaultDevice cpu_dev(mx::Device::cpu);
            const uint64_t b_cpu = h3_vae_qk_norm_rope_hits();
            Array out_cpu = h3_vae_qk_norm_partial_rope_pack(x, c_t, s_t, 1e-5f);
            mx::eval(out_cpu);
            check(h3_vae_qk_norm_rope_hits() == b_cpu, "h3_vae_qk_rope CPU must record 0 hits");
        }
    }

    // 2. Fused FP32 packed SwiGLU [N, 2 * F] -> [N, F].
    {
        constexpr int n = 8, f = 128;
        std::vector<float> uvh(static_cast<size_t>(n * 2 * f), 0.0f);
        const float ext_vals[6] = {80.0f, -80.0f, 1e-5f, -1e-5f, 0.0f, -0.0f};
        for (int r = 0; r < n; ++r) {
            for (int c = 0; c < 2 * f; ++c) {
                const size_t idx = static_cast<size_t>(r * 2 * f + c);
                if (r == 0) {
                    uvh[idx] = ext_vals[c % 6];
                } else if (r == 1) {
                    uvh[idx] = -0.0f;
                } else if (r == 2 && c == f + 3) {
                    uvh[idx] = std::numeric_limits<float>::quiet_NaN();
                } else {
                    uvh[idx] = static_cast<float>(static_cast<int>((idx * 19u) % 27u) - 13) * 0.2f;
                }
            }
        }
        Array uv(uvh.data(), {n, 2 * f}, mx::float32);
        mx::eval(uv);

        Array ref(0.0f), got(0.0f);
        {
            ScopedEnvVar off("VESPERFORGE_H3_VAE_FUSED", "0");
            const uint64_t b = h3_vae_packed_swiglu_hits();
            ref = h3_vae_packed_swiglu(uv, f);
            mx::eval(ref);
            check(h3_vae_packed_swiglu_hits() == b, "h3_vae_packed_swiglu env=0 must record 0 hits");
        }
        {
            ScopedEnvVar on("VESPERFORGE_H3_VAE_FUSED", "1");
            const uint64_t b = h3_vae_packed_swiglu_hits();
            got = h3_vae_packed_swiglu(uv, f);
            mx::eval(got);
            check(h3_vae_packed_swiglu_hits() == b + 1u, "h3_vae_packed_swiglu env=1 must increment hits");
            check(memcmp_eq(got, ref), "h3_vae_packed_swiglu 0-ULP (ext+-0+qNaN)");
            Array finite_row0 = mx::slice(got, {0, 0}, {1, f});
            mx::eval(finite_row0);
            check(mx::all(mx::isfinite(finite_row0)).item<bool>(), "h3_vae_packed_swiglu finite extreme row");

            // 1D offset-by-1 unaligned reshape.
            const int nelem = static_cast<int>(uv.size());
            Array cat = mx::concatenate({mx::zeros({1}, mx::float32), mx::reshape(uv, {nelem})}, 0);
            mx::eval(cat);
            Array unaligned = mx::reshape(mx::slice(cat, {1}, {1 + nelem}), {n, 2 * f});
            mx::eval(unaligned);
            check(unaligned.flags().row_contiguous &&
                      (reinterpret_cast<uintptr_t>(unaligned.data<void>()) % 16u) != 0u,
                  "h3_vae_packed_swiglu offset-by-1 must be row_contiguous and unaligned");
            const uint64_t bu = h3_vae_packed_swiglu_hits();
            Array got_u = h3_vae_packed_swiglu(unaligned, f);
            mx::eval(got_u);
            check(h3_vae_packed_swiglu_hits() == bu + 1u, "h3_vae_packed_swiglu unaligned must hit");
            check(memcmp_eq(got_u, ref), "h3_vae_packed_swiglu unaligned 0-ULP");

            // True lazy strided slice.
            Array wide = mx::concatenate({uv, uv}, 1);
            mx::eval(wide);
            Array lazy_strided = mx::slice(wide, {0, 0}, {n, 2 * f});
            check(!lazy_strided.is_available(), "h3_vae_packed_swiglu lazy_strided must be unevaluated");
            const uint64_t bl = h3_vae_packed_swiglu_hits();
            Array got_lazy = h3_vae_packed_swiglu(lazy_strided, f);
            mx::eval(got_lazy);
            check(h3_vae_packed_swiglu_hits() == bl + 1u, "h3_vae_packed_swiglu lazy strided must hit");
            check(memcmp_eq(got_lazy, ref), "h3_vae_packed_swiglu lazy strided 0-ULP");

            // F < 8 and non-multiple-of-4 negative guards (+0 hits).
            for (const int bad_f : {4, 10}) {
                Array uvb = mx::ones({4, 2 * bad_f}, mx::float32);
                mx::eval(uvb);
                const uint64_t bb = h3_vae_packed_swiglu_hits();
                Array out_b = h3_vae_packed_swiglu(uvb, bad_f);
                mx::eval(out_b);
                check(h3_vae_packed_swiglu_hits() == bb, "h3_vae_packed_swiglu invalid F must record 0 hits");
            }

            // CPU negative guard.
            ScopedDefaultDevice cpu_dev(mx::Device::cpu);
            const uint64_t b_cpu = h3_vae_packed_swiglu_hits();
            Array out_cpu = h3_vae_packed_swiglu(uv, f);
            mx::eval(out_cpu);
            check(h3_vae_packed_swiglu_hits() == b_cpu, "h3_vae_packed_swiglu CPU must record 0 hits");
        }
    }

    // 3. End-to-end tile decode parity (head_dim=64) env=1 vs env=0.
    {
        H3VaeConfig cfg{
            .num_layers = 2,
            .hidden_size = 128,
            .num_heads = 2,
            .head_dim = 64,
            .ffn_mult = 2,
            .latent_channels = 24,
            .patch_pixels = 4,
            .num_registers = 2,
            .tile_px = 64,
            .overlap_px = 16,
            .norm_eps = 1e-5f,
            .rope_theta = 100.0,
            .rope_dim_ratio = 0.5,
        };
        const Weights w = build_tiny_vae_weights(cfg);
        const Array lat = synth_f32({1, cfg.latent_channels, 4, 4}, 4401, 0.35f);
        mx::eval(lat);

        Array ref_tile(0.0f), got_tile(0.0f);
        {
            ScopedEnvVar off("VESPERFORGE_H3_VAE_FUSED", "0");
            const uint64_t q0 = h3_vae_qk_norm_rope_hits();
            const uint64_t s0 = h3_vae_packed_swiglu_hits();
            ref_tile = h3_vae_decode_tile(w, lat, cfg);
            mx::eval(ref_tile);
            check(h3_vae_qk_norm_rope_hits() == q0 && h3_vae_packed_swiglu_hits() == s0,
                  "h3_vae_decode_tile env=0 must record 0 fused hits");
        }
        {
            ScopedEnvVar on("VESPERFORGE_H3_VAE_FUSED", "1");
            const uint64_t q0 = h3_vae_qk_norm_rope_hits();
            const uint64_t s0 = h3_vae_packed_swiglu_hits();
            got_tile = h3_vae_decode_tile(w, lat, cfg);
            mx::eval(got_tile);
            check(h3_vae_qk_norm_rope_hits() == q0 + 4u && h3_vae_packed_swiglu_hits() == s0 + 2u,
                  "h3_vae_decode_tile env=1 must hit fused qk_rope (4) and swiglu (2)");
        }
        check(memcmp_eq(got_tile, ref_tile), "h3_vae_decode_tile fused 0-ULP parity");
    }
}

void test_h3_vae_fused_residual_0ulp_and_guards() {
    if (!mx::metal::is_available()) {
        return;
    }
    ScopedDefaultDevice gpu(mx::Device::gpu);
    ScopedEnvVar residual_env("VESPERFORGE_H3_VAE_FUSED_RESIDUAL", nullptr);
    auto memcmp_eq = [](const Array& a_in, const Array& b_in) {
        if (a_in.shape() != b_in.shape() || a_in.dtype() != b_in.dtype()) {
            return false;
        }
        Array a = mx::contiguous(a_in);
        Array b = mx::contiguous(b_in);
        mx::eval({a, b});
        mx::synchronize();
        return std::memcmp(a.data<void>(), b.data<void>(), a.nbytes()) == 0;
    };

    // 1. Direct operator parity on real lazy matmul upstream (1D and scalar scales).
    {
        const int n = 37;
        const int d = 128;
        const Array x = synth_f32({n, d}, 5101, 0.4f);
        const Array a = synth_f32({n, d}, 5102, 0.3f);
        const Array wt = synth_f32({d, d}, 5103, 0.05f);
        const Array bias = synth_f32({d}, 5104, 0.1f);
        const Array scale_vec = synth_f32({d}, 5105, 0.2f) + Array(1.0f);
        const Array scale_scalar = Array(0.75f, mx::float32);
        mx::eval({x, a, wt, bias, scale_vec, scale_scalar});

        for (const Array* sc : {&scale_vec, &scale_scalar}) {
            Array mm_lazy = mx::matmul(a, wt);
            Array ref = x + (mm_lazy + bias) * (*sc);
            const uint64_t b0 = h3_vae_fused_residual_hits();
            Array got = h3_vae_bias_scale_residual(x, mm_lazy, bias, *sc);
            check(got.has_primitive() && dynamic_cast<const mx::Compiled*>(&got.primitive()) != nullptr,
                  "h3_vae_bias_scale_residual must emit Compiled primitive on GPU");
            mx::eval({ref, got});
            check(h3_vae_fused_residual_hits() == b0 + 1u,
                  "h3_vae_bias_scale_residual GPU must increment hits");
            check(memcmp_eq(got, ref), "h3_vae_bias_scale_residual GPU 0-ULP parity");
        }

        // A single-element scale of higher rank broadcasts the result shape and must use stock ops.
        {
            const Array scale_rank3 = mx::full({1, 1, 1}, 0.75f, mx::float32);
            Array mm_lazy = mx::matmul(a, wt);
            Array ref = x + (mm_lazy + bias) * scale_rank3;
            const uint64_t b0 = h3_vae_fused_residual_hits();
            Array got = h3_vae_bias_scale_residual(x, mm_lazy, bias, scale_rank3);
            mx::eval({ref, got});
            check(h3_vae_fused_residual_hits() == b0, "h3_vae_bias_scale_residual rank-3 scale must record 0 hits");
            check(got.shape() == mx::Shape({1, n, d}), "h3_vae_bias_scale_residual rank-3 scale must keep stock shape");
            check(memcmp_eq(got, ref), "h3_vae_bias_scale_residual rank-3 scale 0-ULP parity");
        }

        // env=0 negative guard.
        {
            ScopedEnvVar off("VESPERFORGE_H3_VAE_FUSED_RESIDUAL", "0");
            Array mm_lazy = mx::matmul(a, wt);
            Array ref = x + (mm_lazy + bias) * scale_vec;
            const uint64_t b0 = h3_vae_fused_residual_hits();
            Array got = h3_vae_bias_scale_residual(x, mm_lazy, bias, scale_vec);
            check(!got.has_primitive() || dynamic_cast<const mx::Compiled*>(&got.primitive()) == nullptr,
                  "h3_vae_bias_scale_residual env=0 must not emit Compiled primitive");
            mx::eval({ref, got});
            check(h3_vae_fused_residual_hits() == b0, "h3_vae_bias_scale_residual env=0 must record 0 hits");
            check(memcmp_eq(got, ref), "h3_vae_bias_scale_residual env=0 0-ULP parity");
        }

        // CPU negative guard.
        {
            ScopedDefaultDevice cpu(mx::Device::cpu);
            Array mm_cpu = mx::matmul(a, wt);
            Array ref_cpu = x + (mm_cpu + bias) * scale_vec;
            const uint64_t bc = h3_vae_fused_residual_hits();
            Array got_cpu = h3_vae_bias_scale_residual(x, mm_cpu, bias, scale_vec);
            check(!got_cpu.has_primitive() || dynamic_cast<const mx::Compiled*>(&got_cpu.primitive()) == nullptr,
                  "h3_vae_bias_scale_residual CPU must not emit Compiled primitive");
            mx::eval({ref_cpu, got_cpu});
            check(h3_vae_fused_residual_hits() == bc, "h3_vae_bias_scale_residual CPU must record 0 hits");
            check(memcmp_eq(got_cpu, ref_cpu), "h3_vae_bias_scale_residual CPU 0-ULP parity");
        }
    }

    // 2. Finite extremes, negative zero, and isolated qNaN in separate rows.
    {
        const int n = 4;
        const int d = 16;
        std::vector<float> x_raw(static_cast<size_t>(n * d), 0.25f);
        std::vector<float> mm_raw(static_cast<size_t>(n * d), 0.125f);
        std::vector<float> b_raw(static_cast<size_t>(d), 0.0f);
        std::vector<float> s_raw(static_cast<size_t>(d), 1.0f);
        x_raw[0] = 1e30f;
        mm_raw[1] = -1e30f;
        x_raw[d + 0] = std::bit_cast<float>(0x80000000u);
        mm_raw[d + 0] = std::bit_cast<float>(0x80000000u);
        b_raw[0] = std::bit_cast<float>(0x80000000u);
        mm_raw[3 * d + 0] = std::bit_cast<float>(0x7fc01234u);
        Array x(x_raw.data(), {n, d}, mx::float32);
        Array mm(mm_raw.data(), {n, d}, mx::float32);
        Array b(b_raw.data(), {d}, mx::float32);
        Array s(s_raw.data(), {d}, mx::float32);
        mx::eval({x, mm, b, s});

        Array ref = x + (mm + b) * s;
        const uint64_t b0 = h3_vae_fused_residual_hits();
        Array got = h3_vae_bias_scale_residual(x, mm, b, s);
        check(got.has_primitive() && dynamic_cast<const mx::Compiled*>(&got.primitive()) != nullptr,
              "h3_vae_bias_scale_residual special values must emit Compiled primitive");
        check(h3_vae_fused_residual_hits() == b0 + 1u,
              "h3_vae_bias_scale_residual special values must increment hits");
        mx::eval({ref, got});
        check(memcmp_eq(got, ref), "h3_vae_bias_scale_residual extreme/neg0/qNaN 0-ULP parity");
        Array finite_rows = mx::slice(got, {0, 0}, {3, d});
        check(mx::all(mx::isfinite(finite_rows)).item<bool>(),
              "h3_vae_bias_scale_residual finite rows must stay finite");
    }

    // 3. End-to-end tile decode with bias and scale, without bias, and without scale.
    {
        H3VaeConfig cfg{
            .num_layers = 2,
            .hidden_size = 128,
            .num_heads = 2,
            .head_dim = 64,
            .ffn_mult = 2,
            .latent_channels = 24,
            .patch_pixels = 4,
            .num_registers = 2,
            .tile_px = 64,
            .overlap_px = 16,
            .norm_eps = 1e-5f,
            .rope_theta = 100.0,
            .rope_dim_ratio = 0.5,
        };
        const Weights w_bias = build_tiny_vae_weights(cfg);
        const Array lat = synth_f32({1, cfg.latent_channels, 4, 4}, 5401, 0.35f);
        mx::eval(lat);

        Array ref_tile(0.0f), got_tile(0.0f);
        {
            ScopedEnvVar off("VESPERFORGE_H3_VAE_FUSED_RESIDUAL", "0");
            const uint64_t r0 = h3_vae_fused_residual_hits();
            ref_tile = h3_vae_decode_tile(w_bias, lat, cfg);
            mx::eval(ref_tile);
            check(h3_vae_fused_residual_hits() == r0, "h3_vae_decode_tile env=0 must record 0 residual hits");
        }
        {
            ScopedEnvVar on("VESPERFORGE_H3_VAE_FUSED_RESIDUAL", "1");
            const uint64_t r0 = h3_vae_fused_residual_hits();
            got_tile = h3_vae_decode_tile(w_bias, lat, cfg);
            mx::eval(got_tile);
            check(h3_vae_fused_residual_hits() == r0 + 4u,
                  "h3_vae_decode_tile env=1 with bias+scale must record 4 residual hits");
        }
        check(memcmp_eq(got_tile, ref_tile), "h3_vae_decode_tile bias+scale 0-ULP parity");

        // Missing bias or scale must match a stock graph with an explicit zero bias or unit scale.
        struct MissingCase {
            const char* name;
            std::array<const char*, 2> keys;
            float identity;
        };
        for (const auto& c : {MissingCase{"no-bias", {".attn.to_out.0.bias", ".ff.net.2.bias"}, 0.0f},
                              MissingCase{"no-scale", {".scale1", ".scale2"}, 1.0f}}) {
            Weights w_missing = build_tiny_vae_weights(cfg);
            Weights w_identity = build_tiny_vae_weights(cfg);
            for (int i = 0; i < cfg.num_layers; ++i) {
                const std::string blk = "decoder.transformer_blocks." + std::to_string(i);
                for (const char* key : c.keys) {
                    check(w_missing.tensors.erase(blk + key) == 1u,
                          (std::string("h3_vae_decode_tile must remove ") + key).c_str());
                    w_identity.tensors.insert_or_assign(
                        blk + key, mx::full({cfg.hidden_size}, c.identity, mx::float32));
                }
            }
            const uint64_t r0 = h3_vae_fused_residual_hits();
            Array got = h3_vae_decode_tile(w_missing, lat, cfg);
            mx::eval(got);
            check(h3_vae_fused_residual_hits() == r0,
                  (std::string("h3_vae_decode_tile must record 0 residual hits: ") + c.name).c_str());
            ScopedEnvVar off("VESPERFORGE_H3_VAE_FUSED_RESIDUAL", "0");
            Array ref = h3_vae_decode_tile(w_identity, lat, cfg);
            mx::eval(ref);
            check(memcmp_eq(got, ref), (std::string("h3_vae_decode_tile 0-ULP parity: ") + c.name).c_str());
        }
    }
}

void test_h3_vae_tile_batch_0ulp_hits_and_peak() {
    if (!mx::metal::is_available()) {
        return;
    }
    ScopedDefaultDevice gpu(mx::Device::gpu);
    const bool nax = mx::metal::is_nax_available();

    // 1. Batched QK norm, RoPE, and packing match one call per tile on the fused and stock routes.
    for (const char* fused : {"1", "0"}) {
        ScopedEnvVar env("VESPERFORGE_H3_VAE_FUSED", fused);
        constexpr int tiles = 3, n = 21, heads = 4;
        const auto [cos_t, sin_t] = build_h3_vae_2d_rope(4, 4, 5, 64);
        const Array x = synth_f32({tiles * n, heads, 64}, 5501, 0.7f);
        std::vector<Array> parts;
        for (int t = 0; t < tiles; ++t) {
            parts.push_back(h3_vae_qk_norm_partial_rope_pack(
                mx::slice(x, {t * n, 0, 0}, {(t + 1) * n, heads, 64}), cos_t, sin_t, 1e-5f));
        }
        const uint64_t q0 = h3_vae_qk_norm_rope_hits();
        const Array got = h3_vae_qk_norm_partial_rope_pack(x, cos_t, sin_t, 1e-5f, tiles);
        check(h3_vae_qk_norm_rope_hits() == q0 + (fused[0] == '1' ? 1u : 0u),
              fused[0] == '1' ? "h3_vae_qk_rope batched tiles fused hit" : "h3_vae_qk_rope batched tiles stock 0 hits");
        check(got.shape() == mx::Shape({tiles, heads, n, 64}) && bit_equal_f32(got, mx::concatenate(parts, 0)),
              fused[0] == '1' ? "h3_vae_qk_rope batched tiles fused 0-ULP" : "h3_vae_qk_rope batched tiles stock 0-ULP");
        const auto rejects = [&](const Array& cos_in, const Array& sin_in, int tile_count) {
            try {
                (void)h3_vae_qk_norm_partial_rope_pack(x, cos_in, sin_in, 1e-5f, tile_count);
            } catch (const std::invalid_argument&) {
                return true;
            }
            return false;
        };
        check(rejects(cos_t, sin_t, tiles - 1), "h3_vae_qk_rope must reject rows that do not match the tile count");
        check(rejects(cos_t, mx::zeros({n, 1, 1}, mx::float32), tiles),
              "h3_vae_qk_rope must reject a sin shape that broadcasts");
        check(rejects(mx::ones({n, heads, 16}, mx::float32), mx::zeros({n, heads, 16}, mx::float32), tiles),
              "h3_vae_qk_rope must reject per-head RoPE tables");
    }

    // 2. Decode parity. Hidden size 1024 covers the matmul shapes of the released decoder.
    const auto make_cfg = [](int layers, int hidden, int heads, int ffn_mult = 4) {
        H3VaeConfig cfg;
        cfg.num_layers = layers;
        cfg.hidden_size = hidden;
        cfg.num_heads = heads;
        cfg.head_dim = hidden / heads;
        cfg.ffn_mult = ffn_mult;
        return cfg;
    };
    H3VaeConfig one_cell = make_cfg(2, 128, 2, 2);
    one_cell.tile_px = one_cell.patch_pixels;
    one_cell.overlap_px = 0;
    one_cell.num_registers = 12;
    H3VaeConfig short_rows = make_cfg(2, 128, 2, 2);
    short_rows.tile_px = 2 * short_rows.patch_pixels;
    short_rows.overlap_px = 0;
    auto batch_four = make_cfg(2, 1024, 16);
    batch_four.num_registers = 20;
    auto batch_two = make_cfg(2, 1024, 16);
    batch_two.num_registers = 205;
    auto ffn_split_mismatch = make_cfg(2, 128, 2);
    ffn_split_mismatch.num_registers = 67;
    struct BatchCase {
        const char* name;
        H3VaeConfig cfg;
        int lat_h;
        int lat_w;
        const char* pipe_stage;
        uint64_t expected_hits;
        int conv_channels = 24;
    };
    const BatchCase cases[] = {
        // 25 tiles: five full batches.
        {"h3_vae_tile_batch 1024x1024 25 tiles", make_cfg(4, 1024, 16), 64, 64, nullptr, 5},
        {"h3_vae_tile_batch falls back to four tiles", batch_four, 16, 76, nullptr, 2},
        {"h3_vae_tile_batch falls back to three tiles for non-square conv",
         make_cfg(2, 128, 2, 2), 4, 64, nullptr, 2, 400},
        {"h3_vae_tile_batch falls back to two tiles", batch_two, 16, 76, nullptr, 3},
        {"h3_vae_tile_batch 512x512 9 tiles", make_cfg(2, 1024, 16), 32, 32, nullptr, 2},
        {"h3_vae_tile_batch 256x384 partial batch", make_cfg(2, 1024, 16), 16, 24, nullptr, 1},
        {"h3_vae_tile_batch 128x1024 short tiles", make_cfg(2, 1024, 16), 8, 64, nullptr, 1},
        {"h3_vae_tile_batch per-layer eval", make_cfg(2, 1024, 16), 32, 32, "0", 2},
        // 7 tiles: one batch of five and one of two.
        {"h3_vae_tile_batch 7 tiles pipelined", make_cfg(5, 1024, 16), 16, 88, nullptr, 2},
        {"h3_vae_tile_batch 7 tiles per-layer eval", make_cfg(5, 1024, 16), 16, 88, "0", 2},
        // Each case below breaks one batching condition and must decode one tile per pass.
        {"h3_vae_tile_batch FFN K split mismatch", ffn_split_mismatch, 4, 64, nullptr, 0},
        {"h3_vae_tile_batch one 512-dim head", make_cfg(2, 512, 1, 2), 16, 40, nullptr, 0},
        {"h3_vae_tile_batch 32-dim heads", make_cfg(2, 64, 2, 2), 16, 40, nullptr, 0},
        {"h3_vae_tile_batch one latent cell per tile", one_cell, 1, 8, nullptr, 0},
        {"h3_vae_tile_batch short attention rows", short_rows, 1, 8, nullptr, 0},
        {"h3_vae_tile_batch K above 4096", make_cfg(2, 1280, 20), 16, 40, nullptr, 0},
    };
    constexpr double max_peak_mib = 1536.0;
    const mx::config::ScopedUpdate tf32_on(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 1}});
    for (const auto& tc : cases) {
        Weights w = build_tiny_vae_weights(tc.cfg);
        if (tc.conv_channels != tc.cfg.latent_channels) {
            w.tensors.insert_or_assign("post_quant_conv.weight",
                                       synth_f32({tc.conv_channels, tc.cfg.latent_channels, 1, 1}, 5504, 0.1f));
            w.tensors.insert_or_assign("post_quant_conv.bias", synth_f32({tc.conv_channels}, 5505, 0.01f));
            w.tensors.insert_or_assign("decoder.proj_in.weight",
                                       synth_f32({tc.cfg.hidden_size, tc.conv_channels}, 5506));
        }
        const Array lat = synth_f32({1, tc.cfg.latent_channels, tc.lat_h, tc.lat_w}, 5502, 0.6f);
        for (const auto& [name, tensor] : w.tensors) {
            mx::eval(tensor);
        }
        mx::eval(lat);
        ScopedEnvVar pipe("VESPERFORGE_H3_VAE_PIPE_STAGE", tc.pipe_stage);

        Array ref(0.0f);
        {
            ScopedEnvVar off("VESPERFORGE_H3_VAE_TILE_BATCH", "0");
            const uint64_t h0 = h3_vae_tile_batch_hits();
            ref = h3_vae_decode(w, lat, tc.cfg);
            mx::eval(ref);
            check(h3_vae_tile_batch_hits() == h0, (std::string(tc.name) + " env=0 records 0 hits").c_str());
        }
        const bool reused = poison_metal_pool_qnan_and_verify_reuse(ref.shape(), 4);
        ScopedEnvVar on("VESPERFORGE_H3_VAE_TILE_BATCH", nullptr);
        mx::synchronize();
        const size_t base = mx::get_active_memory();
        mx::reset_peak_memory();
        const uint64_t h0 = h3_vae_tile_batch_hits();
        const Array got = h3_vae_decode(w, lat, tc.cfg);
        mx::eval(got);
        mx::synchronize();
        const double peak_mib = static_cast<double>(mx::get_peak_memory() - base) / (1024.0 * 1024.0);
        const uint64_t hits = h3_vae_tile_batch_hits() - h0;
        std::printf("%s hits=%llu net_peak=%.0f MiB\n", tc.name, static_cast<unsigned long long>(hits), peak_mib);
        check(hits == (nax ? tc.expected_hits : 0u), (std::string(tc.name) + " hit count").c_str());
        check(reused && all_finite(got) && bit_equal_f32(got, ref), (std::string(tc.name) + " 0-ULP parity").c_str());
        check(peak_mib <= max_peak_mib, (std::string(tc.name) + " peak memory").c_str());
    }

    // 3. The single-tile entry rejects batches. CPU and disabled TF32 keep one tile per pass.
    {
        const H3VaeConfig cfg = make_cfg(1, 128, 2);
        const Weights w = build_tiny_vae_weights(cfg);
        const Array lat = synth_f32({1, cfg.latent_channels, 16, 24}, 5503, 0.6f);
        mx::eval(lat);
        for (const mx::Shape& shape : {mx::Shape{2, 24, 4, 4}, mx::Shape{24, 4, 4}}) {
            bool rejected = false;
            try {
                (void)h3_vae_decode_tile(w, mx::zeros(shape, mx::float32), cfg);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            check(rejected, "h3_vae_decode_tile must reject a latent that is not one tile");
        }
        ScopedEnvVar on("VESPERFORGE_H3_VAE_TILE_BATCH", nullptr);
        const uint64_t h0 = h3_vae_tile_batch_hits();
        {
            const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
            mx::eval(h3_vae_decode(w, lat, cfg));
        }
        {
            ScopedDefaultDevice cpu(mx::Device::cpu);
            mx::eval(h3_vae_decode(w, lat, cfg));
        }
        check(h3_vae_tile_batch_hits() == h0, "h3_vae_tile_batch CPU and TF32=0 record 0 hits");
    }
}

void test_comfy_fp16_vae_remap_0_ulp() {
    // 2-layer H3 VAE with production [H=16, D=64] attention head layout (hidden=1024)
    // in float16, verifying exact 0-ULP parity between Comfy and Diffusers safetensors.
    H3VaeConfig cfg{
        .num_layers = 2,
        .hidden_size = 1024,
        .num_heads = 16,
        .head_dim = 64,
        .ffn_mult = 2,
        .latent_channels = 24,
        .patch_pixels = 4,
        .num_registers = 4,
        .tile_px = 64,
        .overlap_px = 16,
    };
    const int d = cfg.hidden_size;
    const int h = cfg.num_heads;
    const int hd = cfg.head_dim;
    const int ffn_inner = d * cfg.ffn_mult;
    const int out_dim = 3 * cfg.patch_pixels * cfg.patch_pixels;

    uint32_t seed = 6700;
    auto synth_f16 = [&](mx::Shape shape, float scale = 0.05f) {
        return mx::astype(synth_f32(std::move(shape), seed++, scale), mx::float16);
    };

    std::unordered_map<std::string, Array> diffusers_tensors;
    std::unordered_map<std::string, Array> comfy_tensors;
    auto put_both = [&](const std::string& key, const Array& t) {
        diffusers_tensors.emplace(key, t);
        comfy_tensors.emplace(key, t);
    };

    const Array proj_in_w = synth_f16({d, cfg.latent_channels});
    const Array proj_in_b = synth_f16({d}, 0.01f);
    diffusers_tensors.emplace("decoder.proj_in.weight", proj_in_w);
    diffusers_tensors.emplace("decoder.proj_in.bias", proj_in_b);
    comfy_tensors.emplace("decoder.x_embedder.weight", proj_in_w);
    comfy_tensors.emplace("decoder.x_embedder.bias", proj_in_b);
    comfy_tensors.emplace("decoder.mask_token", synth_f16({1, 1, d}, 0.1f));
    comfy_tensors.emplace("encoder.unused.weight", synth_f16({4, 4}, 0.1f));

    put_both("decoder.register_tokens", synth_f16({1, cfg.num_registers, d}, 0.1f));
    put_both("decoder.norm_out.weight", mx::astype(1.0f + synth_f32({d}, seed++, 0.02f), mx::float16));
    put_both("decoder.norm_out.bias", synth_f16({d}, 0.01f));
    put_both("decoder.proj_out.weight", synth_f16({out_dim, d}));
    put_both("decoder.proj_out.bias", synth_f16({out_dim}, 0.01f));

    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string b = "decoder.transformer_blocks." + std::to_string(i);
        put_both(b + ".norm1.weight", mx::astype(1.0f + synth_f32({d}, seed++, 0.02f), mx::float16));
        put_both(b + ".scale1", mx::astype(0.5f + synth_f32({d}, seed++, 0.05f), mx::float16));
        put_both(b + ".norm2.weight", mx::astype(1.0f + synth_f32({d}, seed++, 0.02f), mx::float16));
        put_both(b + ".scale2", mx::astype(0.5f + synth_f32({d}, seed++, 0.05f), mx::float16));

        // Build head-interleaved [H=16, 3, D=64, ...] Comfy to_qkv from distinct Q, K, V.
        const Array qw = synth_f16({d, d});
        const Array kw = synth_f16({d, d});
        const Array vw = synth_f16({d, d});
        const Array qb = synth_f16({d}, 0.01f);
        const Array kb = synth_f16({d}, 0.01f);
        const Array vb = synth_f16({d}, 0.01f);
        diffusers_tensors.emplace(b + ".attn.to_q.weight", qw);
        diffusers_tensors.emplace(b + ".attn.to_k.weight", kw);
        diffusers_tensors.emplace(b + ".attn.to_v.weight", vw);
        diffusers_tensors.emplace(b + ".attn.to_q.bias", qb);
        diffusers_tensors.emplace(b + ".attn.to_k.bias", kb);
        diffusers_tensors.emplace(b + ".attn.to_v.bias", vb);

        const Array qkv_w = mx::reshape(
            mx::stack({mx::reshape(qw, {h, hd, d}),
                       mx::reshape(kw, {h, hd, d}),
                       mx::reshape(vw, {h, hd, d})}, 1),
            {3 * d, d});
        const Array qkv_b = mx::reshape(
            mx::stack({mx::reshape(qb, {h, hd}),
                       mx::reshape(kb, {h, hd}),
                       mx::reshape(vb, {h, hd})}, 1),
            {3 * d});
        comfy_tensors.emplace(b + ".attn.to_qkv.weight", qkv_w);
        comfy_tensors.emplace(b + ".attn.to_qkv.bias", qkv_b);

        const Array out_w = synth_f16({d, d});
        const Array out_b = synth_f16({d}, 0.01f);
        diffusers_tensors.emplace(b + ".attn.to_out.0.weight", out_w);
        diffusers_tensors.emplace(b + ".attn.to_out.0.bias", out_b);
        comfy_tensors.emplace(b + ".attn.to_out.weight", out_w);
        comfy_tensors.emplace(b + ".attn.to_out.bias", out_b);

        // Diffusers ff.net.0.proj is [up, gate]; Comfy ff.w1 is [gate, up].
        const Array up_w = synth_f16({ffn_inner, d});
        const Array gate_w = synth_f16({ffn_inner, d});
        const Array up_b = synth_f16({ffn_inner}, 0.01f);
        const Array gate_b = synth_f16({ffn_inner}, 0.01f);
        diffusers_tensors.emplace(b + ".ff.net.0.proj.weight", mx::concatenate({up_w, gate_w}, 0));
        diffusers_tensors.emplace(b + ".ff.net.0.proj.bias", mx::concatenate({up_b, gate_b}, 0));
        comfy_tensors.emplace(b + ".ff.w1.weight", mx::concatenate({gate_w, up_w}, 0));
        comfy_tensors.emplace(b + ".ff.w1.bias", mx::concatenate({gate_b, up_b}, 0));

        const Array w2_w = synth_f16({d, ffn_inner});
        const Array w2_b = synth_f16({d}, 0.01f);
        diffusers_tensors.emplace(b + ".ff.net.2.weight", w2_w);
        diffusers_tensors.emplace(b + ".ff.net.2.bias", w2_b);
        comfy_tensors.emplace(b + ".ff.w2.weight", w2_w);
        comfy_tensors.emplace(b + ".ff.w2.bias", w2_b);
    }

    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / ("vf_h3_comfy_vae_" + std::to_string(getpid()));
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);
    const std::filesystem::path diff_path = tmp_dir / "diffusers_fp16.safetensors";
    const std::filesystem::path comfy_path = tmp_dir / "comfy_fp16.safetensors";
    mx::save_safetensors(diff_path.string(), diffusers_tensors, {});
    mx::save_safetensors(comfy_path.string(), comfy_tensors, {});

    const Weights w_diff = load_h3_vae_weights(diff_path);
    const Weights w_comfy = load_h3_vae_weights(comfy_path);
    check(!w_comfy.has("decoder.mask_token") && !w_comfy.has("encoder.unused.weight") &&
              w_comfy.has("decoder.proj_in.weight") &&
              w_comfy.has("decoder.transformer_blocks.0.attn.to_q.weight") &&
              w_comfy.has("decoder.transformer_blocks.0.ff.net.0.proj.weight"),
          "comfy_fp16_vae_keys_remapped_and_mask_token_dropped");

    const Array lat = synth_f32({1, cfg.latent_channels, 4, 4}, seed++, 0.6f);
    mx::eval(lat);
    const Array out_diff = h3_vae_decode(w_diff, lat, cfg);
    const Array out_comfy = h3_vae_decode(w_comfy, lat, cfg);
    mx::eval(out_diff, out_comfy);
    check(all_finite(out_comfy) && bit_equal_f32(out_comfy, out_diff),
          "comfy_fp16_vae_decode_0_ulp_matches_diffusers");

    std::filesystem::remove_all(tmp_dir);
}

} // namespace

int main() {
    test_tiling_and_register_tokens();
    test_imagenet_denormalize_and_half_rope();
    test_vae_pipe_stage_0_ulp_and_gating();
    test_h3_vae_fused_qk_rope_and_swiglu_guards();
    test_h3_vae_fused_residual_0ulp_and_guards();
    test_h3_vae_tile_batch_0ulp_hits_and_peak();
    test_comfy_fp16_vae_remap_0_ulp();
    return failures == 0 ? 0 : 1;
}
