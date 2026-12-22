// clang++ -std=c++20 -Werror tests/native_moss_vae.cpp
#include "../native/moss_vae.cpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>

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
