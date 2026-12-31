// clang++ -std=c++20 -Werror tests/native_moss_vae.cpp
#include "../native/moss_vae.cpp"

#include <mlx/primitives.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace mx = mlx::core;
using vf::Array;
using vf::Weights;

namespace {

struct Fixture {
    Weights ldm;
    Weights diffusers;
    mx::Dtype dtype;
    int seed = 1;

    void add(std::string ldm_key, std::string diffusers_key, const mx::Shape& shape,
             float scale = 0.02f, float offset = 0.0f, bool flatten = false) {
        const auto tensor = mx::astype(offset + scale * mx::random::normal(
            shape, mx::float32, mx::random::key(seed++)), dtype);
        ldm.tensors.emplace(std::move(ldm_key), tensor);
        diffusers.tensors.emplace(std::move(diffusers_key),
            flatten ? mx::reshape(tensor, {shape[0], shape[1]}) : tensor);
    }

    void convolution(const std::string& a, const std::string& b, int in, int out, int kernel, bool flatten = false) {
        add(a + ".weight", b + ".weight", {out, in, kernel, kernel}, 0.02f, 0.0f, flatten);
        add(a + ".bias", b + ".bias", {out});
    }

    void norm(const std::string& a, const std::string& b, int width) {
        add(a + ".weight", b + ".weight", {width}, 0.02f, 1.0f);
        add(a + ".bias", b + ".bias", {width});
    }

    void residual(const std::string& a, const std::string& b, int in, int out) {
        norm(a + ".norm1", b + ".norm1", in);
        convolution(a + ".conv1", b + ".conv1", in, out, 3);
        norm(a + ".norm2", b + ".norm2", out);
        convolution(a + ".conv2", b + ".conv2", out, out, 3);
        if (in != out) {
            convolution(a + ".nin_shortcut", b + ".conv_shortcut", in, out, 1);
        }
    }
};

// Decode the LDM fixture with the original separate GroupNorm and SiLU graphs.
Array decode_image_reference(const Weights& w, const Array& latent, int omitted_silu = -1) {
    using vf::moss::conv;
    int activation = 0;
    const auto normalize = [&](const Array& x, const std::string& key) {
        const auto y = vf::moss::group_norm(w, x, key);
        return activation++ == omitted_silu ? y : y * mx::sigmoid(y);
    };
    const auto resblock = [&](const Array& x, const std::string& key) {
        auto y = conv(w, normalize(x, key + ".norm1"), key + ".conv1");
        y = conv(w, normalize(y, key + ".norm2"), key + ".conv2");
        const auto shortcut = key + ".nin_shortcut";
        return y + (w.has(shortcut + ".weight") ? conv(w, x, shortcut) : x);
    };

    const int h = latent.shape(1), width = latent.shape(2);
    const auto unnormalized = mx::astype(latent, mx::float32)
        * mx::sqrt(mx::astype(w.get("bn.running_var"), mx::float32) + 1e-4f)
        + mx::astype(w.get("bn.running_mean"), mx::float32);
    const auto packed = mx::reshape(unnormalized, {1, h, width, 32, 2, 2});
    auto x = mx::reshape(mx::transpose(packed, {0, 1, 4, 2, 5, 3}), {1, h * 2, width * 2, 32});
    x = conv(w, x, "decoder.post_quant_conv");
    x = conv(w, x, "decoder.conv_in");
    x = resblock(x, "decoder.mid.block_1");
    x = vf::moss::middle_attention(w, x, "decoder.mid.attn_1", false);
    x = resblock(x, "decoder.mid.block_2");
    mx::eval(x);
    for (int stage = 3; stage >= 0; --stage) {
        const auto key = "decoder.up." + std::to_string(stage);
        for (int block = 0; block < 3; ++block) {
            x = resblock(x, key + ".block." + std::to_string(block));
            mx::eval(x);
        }
        if (stage > 0) {
            x = conv(w, mx::repeat(mx::repeat(x, 2, 1), 2, 2), key + ".upsample.conv");
        }
    }
    const auto y = normalize(x, "decoder.norm_out");
    return mx::clip((conv(w, y, "decoder.conv_out") + 1.0f) / 2.0f, Array(0.0f), Array(1.0f));
}

bool same_image_bits(const Array& a, const Array& b) {
    return a.shape() == b.shape() && a.dtype() == mx::float32 && b.dtype() == mx::float32 &&
           std::memcmp(a.data<uint32_t>(), b.data<uint32_t>(), a.nbytes()) == 0;
}

bool check(mx::Dtype dtype, const std::string& prefix) {
    Fixture f{Weights{}, Weights{}, dtype};
    f.add("bn.running_mean", "bn.running_mean", {128}, 0.1f);
    f.add("bn.running_var", "bn.running_var", {128}, 0.1f, 0.7f);
    f.convolution("decoder.post_quant_conv", "post_quant_conv", 32, 32, 1);
    f.convolution("decoder.conv_in", prefix + "conv_in", 32, 32, 3);
    f.residual("decoder.mid.block_1", prefix + "mid_block.resnets.0", 32, 32);
    const std::string a = "decoder.mid.attn_1.";
    const auto b = prefix + "mid_block.attentions.0.";
    f.norm(a + "norm", b + "group_norm", 32);
    for (const auto* key : {"q", "k", "v"}) {
        f.convolution(a + key, b + "to_" + key, 32, 32, 1, true);
    }
    f.convolution(a + "proj_out", b + "to_out.0", 32, 32, 1, true);
    f.residual("decoder.mid.block_2", prefix + "mid_block.resnets.1", 32, 32);

    int channels = 32;
    for (int stage = 0; stage < 4; ++stage) {
        const auto ldm = "decoder.up." + std::to_string(3 - stage);
        const auto diffusers = prefix + "up_blocks." + std::to_string(stage);
        const int out = stage == 0 ? 64 : 32;
        for (int block = 0; block < 3; ++block) {
            f.residual(ldm + ".block." + std::to_string(block),
                       diffusers + ".resnets." + std::to_string(block), channels, out);
            channels = out;
        }
        if (stage != 3) {
            f.convolution(ldm + ".upsample.conv", diffusers + ".upsamplers.0.conv", channels, channels, 3);
        }
    }
    f.norm("decoder.norm_out", prefix + "conv_norm_out", channels);
    f.convolution("decoder.conv_out", prefix + "conv_out", channels, 3, 3);
    const auto latent = mx::random::normal({1, 2, 3, 128}, mx::float32, mx::random::key(42));
    const auto ldm = vf::moss::decode_image(f.ldm, latent);
    const auto diffusers = vf::moss::decode_image(f.diffusers, latent);
    const auto stock = decode_image_reference(f.ldm, latent);
    mx::eval(ldm.image, ldm.finite, diffusers.image, diffusers.finite, stock);
    if (stock.shape() != mx::Shape{1, 32, 48, 3} || !ldm.finite.item<bool>() || !diffusers.finite.item<bool>() ||
        !same_image_bits(stock, ldm.image) || !same_image_bits(stock, diffusers.image)) {
        std::fputs("Full VAE decode differs from the unfused reference\n", stderr);
        return false;
    }

    constexpr int activations = 2 * (2 + 4 * 3) + 1;
    for (int omitted = 0; omitted < activations; ++omitted) {
        const auto mutant = decode_image_reference(f.ldm, latent, omitted);
        mx::eval(mutant);
        if (same_image_bits(stock, mutant)) {
            std::fprintf(stderr, "Full VAE reference failed to detect omitted SiLU %d\n", omitted);
            return false;
        }
    }
    std::printf("Full VAE decode matches unfused %s weights at prefix '%s' and detects %d SiLU omissions\n",
                dtype == mx::float32 ? "FP32" : "BF16", prefix.c_str(), activations);
    return true;
}

Array group_norm_reference(const Weights& w, const Array& x, const std::string& key = "norm") {
    const auto grouped = mx::reshape(x, {1, x.shape(1) * x.shape(2), 32, x.shape(3) / 32});
    const auto mean = mx::mean(grouped, {1, 3}, true);
    const auto centered = grouped - mean;
    const auto var = mx::mean(mx::square(centered), {1, 3}, true);
    const auto normed = mx::reshape(centered * mx::rsqrt(var + 1e-6f), x.shape());
    return normed * w.get(key + ".weight") + w.get(key + ".bias");
}

bool check_group_norm(bool activate) {
    constexpr int side = 257;
    constexpr int channels = 96;
    constexpr int elements = side * side * channels;
    constexpr float poison_nan = std::bit_cast<float>(0x7fc05173u);
    const mx::Shape shape{1, side, side, channels};
    Weights w;
    w.tensors.emplace("norm.weight", mx::arange(channels, mx::float32) * 0.003f + 0.9f);
    w.tensors.emplace("norm.bias", mx::arange(channels, mx::float32) * 0.0003f - 0.01f);

    const auto indices = mx::arange(elements, mx::int32);
    const auto finite = mx::astype(indices % Array(113), mx::float32) * 0.017f - 0.9f;
    const auto alternating = mx::where(indices % Array(2) == Array(0), Array(65536.f), Array(-65536.f));
    const auto negative_zero = mx::view(Array(uint32_t{0x80000000}), mx::float32);
    const auto input_nan = mx::view(Array(uint32_t{0x7fc01234}), mx::float32);
    const std::array cases{
        finite,
        mx::where(indices % Array(7) == Array(0), negative_zero, alternating),
        mx::where(indices == Array(0), input_nan, finite),
    };
    const char* name = activate ? "GroupNorm SiLU" : "GroupNorm";
    mx::eval(w.get("norm.weight"), w.get("norm.bias"));
    for (size_t i = 0; i < cases.size(); ++i) {
        const auto input = mx::reshape(cases[i], shape);
        mx::eval(input);
        const auto expected = activate ? vf::moss::silu(vf::moss::group_norm(w, input, "norm"))
                                       : group_norm_reference(w, input);
        mx::eval(expected);
        mx::synchronize();
        mx::clear_cache();
        std::array<std::uintptr_t, 4> poisoned{};
        {
            std::vector<Array> buffers;
            for (size_t j = 0; j < poisoned.size(); ++j) {
                auto buffer = mx::allocator::malloc(input.nbytes());
                auto* data = static_cast<float*>(buffer.buffer().raw_ptr());
                std::fill_n(data, input.size(), poison_nan);
                poisoned[j] = reinterpret_cast<std::uintptr_t>(data);
                buffers.emplace_back(std::move(buffer), shape, mx::float32);
            }
        }
        const auto actual = activate ? vf::moss::group_norm_silu(w, input, "norm")
                                     : vf::moss::group_norm(w, input, "norm");
        mx::eval(actual);
        const auto address = reinterpret_cast<std::uintptr_t>(actual.data<float>());
        if (std::find(poisoned.begin(), poisoned.end(), address) == poisoned.end()) {
            std::fprintf(stderr, "%s case %zu did not reuse a poisoned output buffer\n", name, i);
            return false;
        }
        if (actual.shape() != expected.shape() || actual.dtype() != mx::float32 ||
            std::memcmp(actual.data<float>(), expected.data<float>(), expected.nbytes()) != 0 ||
            (i != 2 && !mx::all(mx::isfinite(actual)).item<bool>())) {
            std::fprintf(stderr, "%s case %zu differs from stock\n", name, i);
            return false;
        }

        std::printf("%s case %zu matches stock at 0 ULP with poisoned buffer reuse\n", name, i);
    }
    return true;
}

bool check_group_norm_peak(bool activate) {
    constexpr int channels = 96;
    Weights w;
    w.tensors.emplace("norm.weight", mx::ones({channels}, mx::float32));
    w.tensors.emplace("norm.bias", mx::zeros({channels}, mx::float32));
    const auto input = mx::random::uniform(
        -1.0f, 1.0f, {1, 1024, 1024, channels}, mx::float32, mx::random::key(17));
    mx::eval(input, w.get("norm.weight"), w.get("norm.bias"));

    const auto stock = [&] {
        return activate ? vf::moss::silu(vf::moss::group_norm(w, input, "norm"))
                        : group_norm_reference(w, input);
    };
    const auto fused = [&] {
        return activate ? vf::moss::group_norm_silu(w, input, "norm")
                        : vf::moss::group_norm(w, input, "norm");
    };
    mx::eval(stock());
    mx::eval(fused());
    const auto peak = [](const auto& normalize) {
        mx::synchronize();
        mx::clear_cache();
        const auto active = mx::get_active_memory();
        mx::reset_peak_memory();
        mx::eval(normalize());
        mx::synchronize();
        return mx::get_peak_memory() - active;
    };
    const auto stock_peak = peak(stock);
    const auto fused_peak = peak(fused);
    std::printf("%s MLX peak above live input: %zu -> %zu bytes\n",
                activate ? "GroupNorm SiLU" : "GroupNorm", stock_peak, fused_peak);
    if (stock_peak < fused_peak || stock_peak - fused_peak < input.nbytes() / 2) {
        std::fprintf(stderr, "GroupNorm peak did not shrink by half an activation\n");
        return false;
    }
    mx::clear_cache();
    return true;
}

bool check_attention_without_silu() {
    constexpr int channels = 32;
    const std::string key = "attn";
    Fixture f{Weights{}, Weights{}, mx::float32};
    f.norm(key + ".norm", key + ".group_norm", channels);
    for (const auto* name : {"q", "k", "v", "proj_out"}) {
        f.convolution(key + "." + name, key + "." + name, channels, channels, 1);
    }
    const auto x = mx::random::normal({1, 2, 3, channels}, mx::float32, mx::random::key(61));
    const auto project = [&](const Array& y, const char* name) {
        return mx::reshape(vf::moss::conv(f.ldm, y, key + "." + name), {6, 1, channels});
    };
    const auto reference = [&](const Array& y) {
        const auto attended = vf::moss::attention_heads(project(y, "q"), project(y, "k"), project(y, "v"),
                                                        1.0f / std::sqrt(static_cast<float>(channels)));
        return x + vf::moss::conv(f.ldm, mx::reshape(attended, x.shape()), key + ".proj_out");
    };
    const auto normed = group_norm_reference(f.ldm, x, key + ".norm");
    const auto stock = reference(normed);
    const auto with_silu = reference(vf::moss::silu(normed));
    const auto actual = vf::moss::middle_attention(f.ldm, x, key, false);
    mx::eval(stock, with_silu, actual);
    if (std::memcmp(stock.data<float>(), actual.data<float>(), stock.nbytes()) != 0 ||
        std::memcmp(stock.data<float>(), with_silu.data<float>(), stock.nbytes()) == 0) {
        std::fputs("Middle attention must use GroupNorm without SiLU\n", stderr);
        return false;
    }
    std::puts("Middle attention matches the GroupNorm-only reference at 0 ULP");
    return true;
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

bool poison_metal_pool_qnan_f32(const mx::Shape& shape, int count = 4) {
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

Weights build_compact_diffusers_vae(mx::Dtype dtype) {
    Fixture f{Weights{}, Weights{}, dtype};
    const std::string prefix = "decoder.";
    f.add("bn.running_mean", "bn.running_mean", {128}, 0.1f);
    f.add("bn.running_var", "bn.running_var", {128}, 0.1f, 0.7f);
    f.convolution("decoder.post_quant_conv", "post_quant_conv", 32, 32, 1);
    f.convolution("decoder.conv_in", prefix + "conv_in", 32, 32, 3);
    f.residual("decoder.mid.block_1", prefix + "mid_block.resnets.0", 32, 32);
    const std::string a = "decoder.mid.attn_1.";
    const auto b = prefix + "mid_block.attentions.0.";
    f.norm(a + "norm", b + "group_norm", 32);
    for (const auto* key : {"q", "k", "v"}) {
        f.convolution(a + key, b + "to_" + key, 32, 32, 1, true);
    }
    f.convolution(a + "proj_out", b + "to_out.0", 32, 32, 1, true);
    f.residual("decoder.mid.block_2", prefix + "mid_block.resnets.1", 32, 32);

    for (int stage = 0; stage < 4; ++stage) {
        const auto ldm = "decoder.up." + std::to_string(3 - stage);
        const auto diffusers = prefix + "up_blocks." + std::to_string(stage);
        for (int block = 0; block < 3; ++block) {
            f.residual(ldm + ".block." + std::to_string(block),
                       diffusers + ".resnets." + std::to_string(block), 32, 32);
        }
        if (stage != 3) {
            f.convolution(ldm + ".upsample.conv", diffusers + ".upsamplers.0.conv", 32, 32, 3);
        }
    }
    f.norm("decoder.norm_out", prefix + "conv_norm_out", 32);
    f.convolution("decoder.conv_out", prefix + "conv_out", 32, 3, 3);
    return std::move(f.diffusers);
}

constexpr const char* kTileSizeEnv = "VESPERFORGE_MOSS_VAE_TILE_SIZE";
constexpr const char* kTileOverlapEnv = "VESPERFORGE_MOSS_VAE_TILE_OVERLAP";
constexpr const char* kPipeEnv = "VESPERFORGE_MOSS_VAE_PIPE";

bool valid_decoded_image(const vf::moss::DecodedImage& decoded, const mx::Shape& shape) {
    mx::eval(decoded.image, decoded.finite);
    return decoded.image.shape() == shape && decoded.image.dtype() == mx::float32 &&
        decoded.finite.item<bool>() && mx::min(decoded.image).item<float>() >= 0.0f &&
        mx::max(decoded.image).item<float>() <= 1.0f;
}

bool check_vae_tiled_modes(const Weights& w) {
    using vf::moss::decode_image;
    using vf::moss::vae_tiled_decode_count;
    ScopedEnvVar pipe(kPipeEnv, "1");
    ScopedEnvVar default_size(kTileSizeEnv, nullptr);
    ScopedEnvVar default_overlap(kTileOverlapEnv, "");

    const auto boundary = mx::random::normal({1, 64, 64, 128}, mx::float32, mx::random::key(71));
    const auto before = vae_tiled_decode_count();
    const auto default_decode = decode_image(w, boundary);
    mx::eval(default_decode.image, default_decode.finite);
    {
        ScopedEnvVar untiled(kTileSizeEnv, "0");
        ScopedEnvVar ignored_overlap(kTileOverlapEnv, "invalid");
        const auto forced = decode_image(w, boundary);
        mx::eval(forced.image, forced.finite);
        if (vae_tiled_decode_count() != before || !valid_decoded_image(default_decode, {1, 1024, 1024, 3}) ||
            !forced.finite.item<bool>() || !same_image_bits(default_decode.image, forced.image)) {
            std::fputs("Default 1024x1024 decode differs from forced untiled decode\n", stderr);
            return false;
        }
    }
    std::puts("Default 1024x1024 decode stays untiled and matches forced untiled decode at 0 ULP");

    const auto above = mx::random::normal({1, 64, 65, 128}, mx::float32, mx::random::key(72));
    const auto tiled = decode_image(w, above);
    if (vae_tiled_decode_count() != before + 1 || !valid_decoded_image(tiled, {1, 1024, 1040, 3})) {
        std::fputs("Default 1024x1040 decode failed to tile\n", stderr);
        return false;
    }
    std::puts("Default 1024x1040 decode tiles and produces finite RGB pixels");

    struct Case {
        int h;
        int w;
        const char* overlap;
    };
    const ScopedEnvVar size(kTileSizeEnv, "64");
    for (const auto& [h, width, overlap] : std::array<Case, 6>{{
             {8, 8, nullptr}, {5, 7, nullptr}, {3, 7, nullptr}, {5, 7, "0"}, {4, 4, "16"}, {5, 7, "48"},
         }}) {
        const ScopedEnvVar tile_overlap(kTileOverlapEnv, overlap);
        const auto latent = mx::random::normal({1, h, width, 128}, mx::float32, mx::random::key(73));
        mx::eval(latent);
        const auto start = vae_tiled_decode_count();
        const auto piped = decode_image(w, latent);
        mx::eval(piped.image, piped.finite);
        const uint64_t calls = h > 4 || width > 4 ? 1 : 0;
        if (vae_tiled_decode_count() != start + calls) {
            std::fputs("Unexpected tiled decode counter in pipelined mode\n", stderr);
            return false;
        }
        const ScopedEnvVar sync(kPipeEnv, "0");
        const auto serial = decode_image(w, latent);
        mx::eval(serial.image, serial.finite);
        const mx::Shape expected{1, h * 16, width * 16, 3};
        if (vae_tiled_decode_count() != start + 2 * calls || !valid_decoded_image(piped, expected) ||
            !valid_decoded_image(serial, expected) || !same_image_bits(piped.image, serial.image)) {
            std::fprintf(stderr, "Tiled pipe parity failed on %dx%d latent\n", h, width);
            return false;
        }
        std::printf("%dx%d latent with overlap %s matches across pipeline modes at 0 ULP (%s)\n",
                    h, width, overlap ? overlap : "default", calls ? "tiled" : "single tile");
    }
    return true;
}

bool check_vae_tile_crossings() {
    using vf::moss::VaeTileConfig;
    for (const auto cfg : {VaeTileConfig{512, 64}, VaeTileConfig{64, 48}}) {
        const int stride = cfg.tile_size - cfg.tile_overlap;
        const int side = cfg.tile_size + stride;
        const auto stitched = vf::moss::stitch_decoded_tiles(side / 16, side / 16, cfg,
            [](int i, int j, int i_end, int j_end) {
                return mx::full({1, (i_end - i) * 16, (j_end - j) * 16, 3},
                                j == 0 ? 0.0f : 1.0f, mx::float32);
            });
        mx::eval(stitched);
        if (stitched.shape() != mx::Shape{1, side, side, 3}) {
            std::fputs("Unexpected VAE crossing image shape\n", stderr);
            return false;
        }
        const int x = stride + cfg.tile_overlap / 2;
        const auto* pixels = stitched.data<float>();
        const float above = pixels[((stride - 1) * side + x) * 3];
        const float below = pixels[(stride * side + x) * 3];
        if (above != 0.5f || below != 0.5f) {
            std::fprintf(stderr, "VAE crossing with tile %d overlap %d jumped from %g to %g\n",
                         cfg.tile_size, cfg.tile_overlap, above, below);
            return false;
        }
        std::printf("VAE crossing with tile %d overlap %d stays at exactly 0.5\n",
                    cfg.tile_size, cfg.tile_overlap);
    }

    const auto tile = mx::reshape(mx::arange(64 * 64 * 3, mx::float32), {1, 64, 64, 3});
    for (const int axis : {1, 2}) {
        const auto edge = vf::moss::copy_nhwc_axis(tile, axis, 16, 64);
        mx::eval(tile, edge);
        if (edge.shape(axis) != 48 || edge.buffer().raw_ptr() == tile.buffer().raw_ptr()) {
            std::fprintf(stderr, "VAE overlap on axis %d retains the full tile buffer\n", axis);
            return false;
        }
    }
    std::puts("VAE right and bottom overlap bands own separate buffers");
    return true;
}

bool check_vae_tiled_nonfinite(const Weights& w) {
    constexpr float inf = std::numeric_limits<float>::infinity();
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    for (const int axis : {1, 2}) {
        mx::Shape shape{1, 1, 1, 1};
        shape[axis] = 4;
        const auto a = mx::full(shape, 0.25f, mx::float32);
        for (const float bad : {inf, -inf, nan}) {
            for (const int index : {0, 3}) {
                std::array<float, 4> values{0.5f, 0.5f, 0.5f, 0.5f};
                values[index] = bad;
                const auto blend = vf::moss::blend_nhwc_axis(a, Array(values.data(), shape, mx::float32), 2, axis);
                const auto decoded = vf::moss::clip_decoded_image(blend);
                mx::eval(blend, decoded.image, decoded.finite);
                if (decoded.finite.item<bool>() || (index == 0 && !std::isnan(blend.data<float>()[0]))) {
                    std::fprintf(stderr, "VAE blend lost a non-finite pixel at axis %d index %d\n", axis, index);
                    return false;
                }
            }
        }
    }

    const ScopedEnvVar size(kTileSizeEnv, "64");
    const ScopedEnvVar overlap(kTileOverlapEnv, nullptr);
    const auto latent = mx::random::normal({1, 5, 7, 128}, mx::float32, mx::random::key(74));
    for (const float bad : {inf, -inf, nan}) {
        const auto stitched = vf::moss::stitch_decoded_tiles(6, 6, {64, 32},
            [&](int i, int j, int i_end, int j_end) {
                const mx::Shape shape{1, (i_end - i) * 16, (j_end - j) * 16, 3};
                if (i == 0 || j == 0) {
                    return mx::full(shape, 0.5f, mx::float32);
                }
                std::vector<float> pixels(shape[1] * shape[2] * 3, 0.5f);
                pixels[16 * 3] = bad;
                return Array(pixels.data(), shape, mx::float32);
            });
        const auto crossing = vf::moss::clip_decoded_image(stitched);
        mx::eval(stitched, crossing.finite);
        const auto bad_count = mx::sum(mx::logical_not(mx::isfinite(stitched))).item<int>();
        if (crossing.finite.item<bool>() || bad_count != 1 ||
            !std::isnan(stitched.data<float>()[(32 * 96 + 48) * 3])) {
            std::fputs("Tiled stitch lost a single non-finite sample at a crossing\n", stderr);
            return false;
        }

        Weights poisoned;
        poisoned.tensors = w.tensors;
        poisoned.tensors.at("decoder.conv_out.bias") = mx::full({3}, bad, mx::float32);
        const auto decoded = vf::moss::decode_image(poisoned, latent);
        mx::eval(decoded.image, decoded.finite);
        if (decoded.finite.item<bool>()) {
            std::fputs("Tiled decode lost a non-finite value from the output convolution\n", stderr);
            return false;
        }
    }
    std::puts("Tiled decode detects +inf, -inf, and NaN at single-pixel crossings and inside tiles");
    return true;
}

bool check_vae_tiled_invalid_inputs() {
    const auto latent = mx::zeros({1, 3, 7, 128}, mx::float32);
    const auto rejects = [](const Array& input, const char* message) {
        try {
            vf::moss::decode_image(Weights{}, input);
        } catch (const std::invalid_argument& error) {
            if (std::string_view(error.what()).find(message) != std::string_view::npos) {
                return true;
            }
            std::fprintf(stderr, "VAE expected '%s' in '%s'\n", message, error.what());
            return false;
        }
        std::fprintf(stderr, "VAE did not reject invalid %s\n", message);
        return false;
    };
    for (const auto* bad : {"abc", "-16", "-0", "16", "50", "64px", " 64", "+64", "99999999999999999999"}) {
        const ScopedEnvVar size(kTileSizeEnv, bad);
        if (!rejects(latent, kTileSizeEnv)) return false;
    }
    const ScopedEnvVar size(kTileSizeEnv, "64");
    for (const auto* bad : {"-16", "24", "64", "16px", "99999999999999999999"}) {
        const ScopedEnvVar overlap(kTileOverlapEnv, bad);
        if (!rejects(latent, kTileOverlapEnv)) return false;
    }
    for (const auto& shape : {mx::Shape{2, 3, 7, 128}, mx::Shape{1, 3, 7, 64}, mx::Shape{1, 0, 7, 128},
                              mx::Shape{3, 7, 128}, mx::Shape{1, 1, 134217728, 128}}) {
        if (!rejects(mx::zeros(shape, mx::float32), "latent shape")) return false;
    }
    std::puts("VAE rejects invalid tile and overlap settings and invalid latent shapes");
    return true;
}

bool check_vae_tiled_peak(const Weights& w) {
    const ScopedEnvVar pipe(kPipeEnv, "1");
    const auto peak = [&](const Array& latent, const char* size) {
        const ScopedEnvVar tile_size(kTileSizeEnv, size);
        mx::synchronize();
        mx::clear_cache();
        const auto active = mx::get_active_memory();
        mx::reset_peak_memory();
        const auto decoded = vf::moss::decode_image(w, latent);
        mx::eval(decoded.image, decoded.finite);
        mx::synchronize();
        return mx::get_peak_memory() - active;
    };
    struct Case {
        int h;
        int w;
        const char* overlap;
    };
    for (const auto& [h, width, overlap] : std::array<Case, 2>{{{16, 16, "32"}, {5, 128, "48"}}}) {
        const ScopedEnvVar tile_overlap(kTileOverlapEnv, overlap);
        const auto latent = mx::random::normal({1, h, width, 128}, mx::float32, mx::random::key(75));
        mx::eval(latent);
        const auto untiled = peak(latent, "0");
        const auto tiled = peak(latent, "64");
        std::printf("%dx%d VAE MLX peak above live inputs at tile 64 overlap %s: %zu -> %zu bytes\n",
                    h * 16, width * 16, overlap, untiled, tiled);
        if (tiled >= untiled / 2) {
            std::fputs("Tiled VAE peak did not shrink by at least half\n", stderr);
            return false;
        }
    }
    return true;
}

bool check_vae_pipeline_modes() {
    const auto w = build_compact_diffusers_vae(mx::float32);
    const auto lat_small = mx::random::normal({1, 2, 3, 128}, mx::float32, mx::random::key(101));
    const auto lat_512 = mx::random::normal({1, 32, 32, 128}, mx::float32, mx::random::key(202));
    mx::eval(lat_small, lat_512);

    auto run_sync_ref = [&](const Array& lat) {
        ScopedEnvVar off("VESPERFORGE_MOSS_VAE_PIPE", "0");
        auto d = vf::moss::decode_image(w, lat);
        auto img = mx::contiguous(d.image);
        mx::eval(img, d.finite);
        mx::synchronize();
        return std::pair{img, d.finite.item<bool>()};
    };
    const auto [ref_small, ref_small_ok] = run_sync_ref(lat_small);
    const auto [ref_512, ref_512_ok] = run_sync_ref(lat_512);
    if (!ref_small_ok || !ref_512_ok) {
        std::fputs("MOSS VAE sync reference returned non-finite\n", stderr);
        return false;
    }

    struct Case {
        const char* name;
        mx::Device device;
        const char* env_value;
        const Array* latent;
        const Array* ref;
        uint64_t expected_steps;
        bool poison_pool;
    };
    const Case cases[] = {
        {"gpu_default_small", mx::Device::gpu, nullptr, &lat_small, &ref_small, 16, true},
        {"gpu_default_512x512", mx::Device::gpu, nullptr, &lat_512, &ref_512, 19, true},
        {"gpu_disabled_small", mx::Device::gpu, "0", &lat_small, &ref_small, 0, false},
        {"gpu_disabled_512x512", mx::Device::gpu, "0", &lat_512, &ref_512, 0, false},
        {"cpu_default_small", mx::Device::cpu, nullptr, &lat_small, nullptr, 0, false},
    };

    for (const auto& c : cases) {
        ScopedDefaultDevice dev(c.device);
        ScopedEnvVar env("VESPERFORGE_MOSS_VAE_PIPE", c.env_value);
        if (c.poison_pool) {
            if (!poison_metal_pool_qnan_f32(c.ref->shape())) {
                std::fprintf(stderr, "%s: poisoned pool reuse check failed\n", c.name);
                return false;
            }
        }
        const uint64_t before = vf::moss::vae_pipe_stage_step_count();
        const auto decoded = vf::moss::decode_image(w, *c.latent);
        const auto img = mx::contiguous(decoded.image);
        mx::eval(img, decoded.finite);
        mx::synchronize();
        const uint64_t delta = vf::moss::vae_pipe_stage_step_count() - before;
        if (delta != c.expected_steps) {
            std::fprintf(stderr, "%s: expected %llu pipe steps, got %llu\n",
                         c.name, static_cast<unsigned long long>(c.expected_steps),
                         static_cast<unsigned long long>(delta));
            return false;
        }
        if (!decoded.finite.item<bool>()) {
            std::fprintf(stderr, "%s: decoded image was non-finite\n", c.name);
            return false;
        }
        if (c.ref && (img.shape() != c.ref->shape() || img.dtype() != c.ref->dtype() ||
                      std::memcmp(img.data<void>(), c.ref->data<void>(), img.nbytes()) != 0)) {
            std::fprintf(stderr, "%s: memcmp != 0 against sync reference\n", c.name);
            return false;
        }
        std::printf("MOSS VAE pipeline case %s: steps=%llu, 0-ULP + finite PASS\n",
                    c.name, static_cast<unsigned long long>(delta));
    }
    return true;
}

bool check_vae_upsample_2x() {
    auto memcmp_eq = [](const Array& a_in, const Array& b_in) {
        if (a_in.shape() != b_in.shape() || a_in.dtype() != b_in.dtype()) {
            return false;
        }
        auto a = mx::contiguous(a_in);
        auto b = mx::contiguous(b_in);
        mx::eval(a, b);
        mx::synchronize();
        return a.nbytes() == b.nbytes() &&
               (a.nbytes() == 0 || std::memcmp(a.data<void>(), b.data<void>(), a.nbytes()) == 0);
    };
    auto stock_upsample = [](const Array& x) {
        return mx::repeat(mx::repeat(x, 2, 1), 2, 2);
    };

    for (const auto dt : {mx::float32, mx::bfloat16, mx::float16}) {
        const std::vector<mx::Shape> shapes = {{1, 5, 7, 16}, {2, 3, 5, 32}};
        for (const auto& shape : shapes) {
            auto x = mx::astype(mx::random::normal(shape, mx::float32, mx::random::key(701)), dt);
            mx::eval(x);
            auto ref = stock_upsample(x);
            const uint64_t before = vf::moss::vae_fused_upsample_count();
            auto got = vf::moss::vae_upsample_2x(x);
            mx::eval(ref, got);
            if (vf::moss::vae_fused_upsample_count() != before + 1 || !memcmp_eq(got, ref)) {
                std::fputs("vae_upsample_2x GPU positive parity failed\n", stderr);
                return false;
            }
        }
    }

    // Finite extremes, negative zero, and isolated qNaN in separate rows.
    {
        std::vector<float> raw(1 * 4 * 5 * 8, 0.25f);
        raw[0] = 1e30f;
        raw[1] = -1e30f;
        raw[2] = std::bit_cast<float>(0x80000000u);
        raw[3] = 1e-30f;
        raw[3 * 5 * 8 + 0] = std::bit_cast<float>(0x7fc01234u);
        Array x(raw.data(), {1, 4, 5, 8}, mx::float32);
        mx::eval(x);
        auto ref = stock_upsample(x);
        const uint64_t before = vf::moss::vae_fused_upsample_count();
        auto got = vf::moss::vae_upsample_2x(x);
        mx::eval(ref, got);
        auto ref_finite = mx::slice(ref, {0, 0, 0, 0}, {1, 6, 10, 8});
        auto got_finite = mx::slice(got, {0, 0, 0, 0}, {1, 6, 10, 8});
        if (vf::moss::vae_fused_upsample_count() != before + 1 || !memcmp_eq(got, ref) ||
            !mx::all(mx::isfinite(ref_finite)).item<bool>() ||
            !mx::all(mx::isfinite(got_finite)).item<bool>()) {
            std::fputs("vae_upsample_2x extreme/qNaN/-0.0 parity failed\n", stderr);
            return false;
        }
    }

    // Unaligned 1D offset slice [1, 9) reshaped to {1, 1, 1, 8} across FP32, BF16, and FP16.
    for (const auto dt : {mx::float32, mx::bfloat16, mx::float16}) {
        auto flat = mx::astype(mx::random::normal({9}, mx::float32, mx::random::key(709)), dt);
        mx::eval(flat);
        auto unaligned = mx::reshape(mx::slice(flat, {1}, {9}), {1, 1, 1, 8});
        mx::eval(unaligned);
        const auto addr = reinterpret_cast<std::uintptr_t>(unaligned.data<void>());
        const size_t align_mod = dt == mx::float32 ? 16u : 8u;
        const size_t expected_rem = dt == mx::float32 ? 4u : 2u;
        if (!unaligned.flags().row_contiguous || (addr % align_mod) != expected_rem) {
            std::fputs("vae_upsample_2x unaligned slice did not preserve expected offset\n", stderr);
            return false;
        }
        auto ref = stock_upsample(unaligned);
        const uint64_t before = vf::moss::vae_fused_upsample_count();
        auto got = vf::moss::vae_upsample_2x(unaligned);
        if (vf::moss::vae_fused_upsample_count() != before + 1 || !memcmp_eq(got, ref)) {
            std::fputs("vae_upsample_2x unaligned 1D slice parity failed\n", stderr);
            return false;
        }
    }

    // Negative guards: env=0, CPU device, < 8 elements, and C % 4 != 0.
    {
        auto x = mx::random::normal({1, 4, 4, 16}, mx::float32, mx::random::key(719));
        mx::eval(x);
        auto ref = stock_upsample(x);
        {
            ScopedEnvVar off("VESPERFORGE_MOSS_VAE_FUSED_UPSAMPLE", "0");
            const uint64_t before = vf::moss::vae_fused_upsample_count();
            auto got = vf::moss::vae_upsample_2x(x);
            if (vf::moss::vae_fused_upsample_count() != before || !memcmp_eq(got, ref)) {
                std::fputs("vae_upsample_2x env=0 guard failed\n", stderr);
                return false;
            }
        }
        {
            ScopedDefaultDevice cpu(mx::Device::cpu);
            const uint64_t before = vf::moss::vae_fused_upsample_count();
            auto got = vf::moss::vae_upsample_2x(x);
            auto ref_cpu = stock_upsample(x);
            if (vf::moss::vae_fused_upsample_count() != before || !memcmp_eq(got, ref_cpu)) {
                std::fputs("vae_upsample_2x CPU guard failed\n", stderr);
                return false;
            }
        }
        auto tiny = mx::random::normal({1, 1, 1, 4}, mx::float32, mx::random::key(727));
        auto odd_c = mx::random::normal({1, 2, 2, 6}, mx::float32, mx::random::key(733));
        mx::eval(tiny, odd_c);
        const uint64_t before = vf::moss::vae_fused_upsample_count();
        auto got_tiny = vf::moss::vae_upsample_2x(tiny);
        auto got_odd = vf::moss::vae_upsample_2x(odd_c);
        if (vf::moss::vae_fused_upsample_count() != before ||
            !memcmp_eq(got_tiny, stock_upsample(tiny)) ||
            !memcmp_eq(got_odd, stock_upsample(odd_c))) {
            std::fputs("vae_upsample_2x small/odd-C fallback failed\n", stderr);
            return false;
        }
    }

    // End-to-end VAE decode exercises 3 fused upsamples on GPU and 0 when disabled.
    {
        const auto w = build_compact_diffusers_vae(mx::float32);
        const auto lat = mx::random::normal({1, 2, 3, 128}, mx::float32, mx::random::key(739));
        mx::eval(lat);
        const uint64_t before_on = vf::moss::vae_fused_upsample_count();
        auto d_on = vf::moss::decode_image(w, lat);
        mx::eval(d_on.image, d_on.finite);
        if (vf::moss::vae_fused_upsample_count() != before_on + 3) {
            std::fputs("decode_image did not invoke 3 fused upsamples\n", stderr);
            return false;
        }
        ScopedEnvVar off("VESPERFORGE_MOSS_VAE_FUSED_UPSAMPLE", "0");
        const uint64_t before_off = vf::moss::vae_fused_upsample_count();
        auto d_off = vf::moss::decode_image(w, lat);
        mx::eval(d_off.image, d_off.finite);
        if (vf::moss::vae_fused_upsample_count() != before_off ||
            !memcmp_eq(d_on.image, d_off.image)) {
            std::fputs("decode_image fused vs disabled upsample mismatch\n", stderr);
            return false;
        }
    }
    std::puts("MOSS VAE fused 2x upsample matches stock at 0 ULP across dtypes and guards");
    return true;
}

bool check_vae_bias_add_shortcut() {
    ScopedDefaultDevice gpu(mx::Device::gpu);
    ScopedEnvVar residual_env("VESPERFORGE_MOSS_VAE_FUSED_RESIDUAL", nullptr);
    auto memcmp_eq = [](const Array& a_in, const Array& b_in) {
        if (a_in.shape() != b_in.shape() || a_in.dtype() != b_in.dtype()) {
            return false;
        }
        auto a = mx::contiguous(a_in);
        auto b = mx::contiguous(b_in);
        mx::eval(a, b);
        mx::synchronize();
        return a.nbytes() == b.nbytes() &&
               (a.nbytes() == 0 || std::memcmp(a.data<void>(), b.data<void>(), a.nbytes()) == 0);
    };

    // Real conv2d lazy upstream on GPU exercises Compiled primitive at 0 ULP.
    {
        auto x = mx::random::normal({1, 8, 8, 16}, mx::float32, mx::random::key(811));
        auto k = mx::random::normal({16, 3, 3, 16}, mx::float32, mx::random::key(812)) * 0.05f;
        auto bias = mx::random::normal({16}, mx::float32, mx::random::key(813)) * 0.1f;
        auto skip = mx::random::normal({1, 8, 8, 16}, mx::float32, mx::random::key(814));
        mx::eval(x, k, bias, skip);

        auto conv_lazy = mx::conv2d(x, k, {1, 1}, {1, 1});
        auto ref = (conv_lazy + bias) + skip;
        const uint64_t before = vf::moss::vae_fused_residual_count();
        auto got = vf::moss::vae_bias_add_shortcut(conv_lazy, bias, skip);
        if (!got.has_primitive() || dynamic_cast<const mx::Compiled*>(&got.primitive()) == nullptr) {
            std::fputs("vae_bias_add_shortcut did not emit a Compiled primitive on GPU\n", stderr);
            return false;
        }
        if (vf::moss::vae_fused_residual_count() != before + 1 || !memcmp_eq(got, ref)) {
            std::fputs("vae_bias_add_shortcut GPU conv2d parity failed\n", stderr);
            return false;
        }

        // env=0 disables compiled fusion and matches stock at 0 ULP.
        {
            ScopedEnvVar off("VESPERFORGE_MOSS_VAE_FUSED_RESIDUAL", "0");
            const uint64_t b0 = vf::moss::vae_fused_residual_count();
            auto out0 = vf::moss::vae_bias_add_shortcut(conv_lazy, bias, skip);
            if (out0.has_primitive() && dynamic_cast<const mx::Compiled*>(&out0.primitive()) != nullptr) {
                std::fputs("vae_bias_add_shortcut env=0 must not emit Compiled primitive\n", stderr);
                return false;
            }
            if (vf::moss::vae_fused_residual_count() != b0 || !memcmp_eq(out0, ref)) {
                std::fputs("vae_bias_add_shortcut env=0 guard failed\n", stderr);
                return false;
            }
        }

        // CPU device negative guard records 0 hits and matches stock.
        {
            ScopedDefaultDevice cpu(mx::Device::cpu);
            auto conv_cpu = mx::conv2d(x, k, {1, 1}, {1, 1});
            auto ref_cpu = (conv_cpu + bias) + skip;
            const uint64_t bc = vf::moss::vae_fused_residual_count();
            auto out_cpu = vf::moss::vae_bias_add_shortcut(conv_cpu, bias, skip);
            if (out_cpu.has_primitive() && dynamic_cast<const mx::Compiled*>(&out_cpu.primitive()) != nullptr) {
                std::fputs("vae_bias_add_shortcut CPU must not emit Compiled primitive\n", stderr);
                return false;
            }
            if (vf::moss::vae_fused_residual_count() != bc || !memcmp_eq(out_cpu, ref_cpu)) {
                std::fputs("vae_bias_add_shortcut CPU guard failed\n", stderr);
                return false;
            }
        }
    }

    // Finite extremes, negative zero, and isolated qNaN in separate rows.
    {
        std::vector<float> y_raw(1 * 4 * 4 * 8, 0.25f);
        std::vector<float> b_raw(8, 0.0f);
        std::vector<float> s_raw(1 * 4 * 4 * 8, 0.5f);
        y_raw[0] = 1e30f;
        y_raw[1] = -1e30f;
        y_raw[4 * 8 + 2] = std::bit_cast<float>(0x80000000u);
        s_raw[4 * 8 + 2] = std::bit_cast<float>(0x80000000u);
        b_raw[2] = std::bit_cast<float>(0x80000000u);
        y_raw[3 * 4 * 8 + 0] = std::bit_cast<float>(0x7fc01234u);
        Array y(y_raw.data(), {1, 4, 4, 8}, mx::float32);
        Array b(b_raw.data(), {8}, mx::float32);
        Array s(s_raw.data(), {1, 4, 4, 8}, mx::float32);
        mx::eval(y, b, s);

        auto ref = (y + b) + s;
        const uint64_t before = vf::moss::vae_fused_residual_count();
        auto got = vf::moss::vae_bias_add_shortcut(y, b, s);
        if (!got.has_primitive() || dynamic_cast<const mx::Compiled*>(&got.primitive()) == nullptr ||
            vf::moss::vae_fused_residual_count() != before + 1) {
            std::fputs("vae_bias_add_shortcut special values did not use the compiled path\n", stderr);
            return false;
        }
        auto got_finite = mx::slice(got, {0, 0, 0, 0}, {1, 3, 4, 8});
        if (!memcmp_eq(got, ref) || !mx::all(mx::isfinite(got_finite)).item<bool>()) {
            std::fputs("vae_bias_add_shortcut extreme/neg0/qNaN parity failed\n", stderr);
            return false;
        }
    }

    // End-to-end decode_image hits 14 fused residuals on GPU and 0 when disabled.
    {
        const auto w = build_compact_diffusers_vae(mx::float32);
        const auto lat = mx::random::normal({1, 2, 3, 128}, mx::float32, mx::random::key(821));
        mx::eval(lat);
        const uint64_t b_on = vf::moss::vae_fused_residual_count();
        auto d_on = vf::moss::decode_image(w, lat);
        mx::eval(d_on.image, d_on.finite);
        if (vf::moss::vae_fused_residual_count() != b_on + 14) {
            std::fputs("decode_image did not invoke 14 fused residuals\n", stderr);
            return false;
        }
        ScopedEnvVar off("VESPERFORGE_MOSS_VAE_FUSED_RESIDUAL", "0");
        const uint64_t b_off = vf::moss::vae_fused_residual_count();
        auto d_off = vf::moss::decode_image(w, lat);
        mx::eval(d_off.image, d_off.finite);
        if (vf::moss::vae_fused_residual_count() != b_off || !memcmp_eq(d_on.image, d_off.image)) {
            std::fputs("decode_image fused vs disabled residual mismatch\n", stderr);
            return false;
        }
    }
    std::puts("MOSS VAE compiled bias-add-shortcut matches stock at 0 ULP across guards");
    return true;
}

} // namespace

int main() {
    if (!mx::metal::is_available()) {
        std::fputs("MOSS VAE tests require a Metal GPU\n", stderr);
        return 1;
    }
    mx::set_default_device(mx::Device::gpu);
    for (const bool activate : {false, true}) {
        if (!check_group_norm_peak(activate) || !check_group_norm(activate)) return 1;
    }
    if (!check_attention_without_silu()) return 1;
    if (!check_vae_upsample_2x()) return 1;
    if (!check_vae_bias_add_shortcut()) return 1;
    if (!check_vae_pipeline_modes()) return 1;
    const auto tiled_weights = build_compact_diffusers_vae(mx::float32);
    if (!check_vae_tiled_invalid_inputs() || !check_vae_tiled_modes(tiled_weights) || !check_vae_tile_crossings() ||
        !check_vae_tiled_nonfinite(tiled_weights) || !check_vae_tiled_peak(tiled_weights)) return 1;
    for (const auto dtype : {mx::bfloat16, mx::float32}) {
        for (const auto* prefix : {"", "decoder."}) {
            if (!check(dtype, prefix)) {
                std::fprintf(stderr, "Diffusers VAE differs from LDM at prefix '%s'\n", prefix);
                return 1;
            }
        }
    }
    std::puts("Diffusers and LDM decode at 0 ULP for BF16 and FP32 weights");
}
