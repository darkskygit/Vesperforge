// clang++ -std=c++20 -Werror tests/native_moss_vae.cpp native/moss_vae.cpp
#include "moss.hpp"

#include <cstdio>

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
    const auto equal = mx::array_equal(mx::view(ldm.image, mx::uint32), mx::view(diffusers.image, mx::uint32));
    mx::eval(ldm.finite, diffusers.finite, equal);
    return ldm.image.shape() == mx::Shape{1, 32, 48, 3}
        && ldm.image.dtype() == mx::float32 && diffusers.image.dtype() == mx::float32
        && ldm.finite.item<bool>() && diffusers.finite.item<bool>()
        && equal.item<bool>();
}

} // namespace

int main() {
    mx::set_default_device(mx::Device::gpu);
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
