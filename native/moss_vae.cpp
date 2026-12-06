#include "moss.hpp"

#include <cmath>

namespace vf::moss {
namespace {

Array conv(const Weights& w, const Array& x, const std::string& key) {
    const auto& weights = w.get(key + ".weight");
    const int padding = weights.shape(-1) / 2;
    return mx::conv2d(x, mx::transpose(weights, {0, 2, 3, 1}), {1, 1}, {padding, padding})
        + w.get(key + ".bias");
}

Array group_norm(const Weights& w, const Array& x, const std::string& key) {
    constexpr int groups = 32;
    const int channels = x.shape(-1);
    const auto grouped = mx::reshape(x, {1, x.shape(1) * x.shape(2), groups, channels / groups});
    const auto mean = mx::mean(grouped, {1, 3}, true);
    const auto centered = grouped - mean;
    const auto var = mx::mean(mx::square(centered), {1, 3}, true);
    auto normed = mx::reshape(centered * mx::rsqrt(var + 1e-6f), x.shape());
    return normed * w.get(key + ".weight") + w.get(key + ".bias");
}

Array residual(const Weights& w, const Array& x, const std::string& key) {
    auto y = conv(w, silu(group_norm(w, x, key + ".norm1")), key + ".conv1");
    y = conv(w, silu(group_norm(w, y, key + ".norm2")), key + ".conv2");
    return y + (w.has(key + ".nin_shortcut.weight") ? conv(w, x, key + ".nin_shortcut") : x);
}

Array middle_attention(const Weights& w, const Array& x) {
    const std::string key = "decoder.mid.attn_1";
    const auto y = group_norm(w, x, key + ".norm");
    const int d = x.shape(-1);
    const auto pack = [&](const std::string& name) {
        return mx::reshape(conv(w, y, key + "." + name), {x.shape(1) * x.shape(2), 1, d});
    };
    const auto attended = attention_heads(pack("q"), pack("k"), pack("v"), 1.0f / std::sqrt(static_cast<float>(d)));
    return x + conv(w, mx::reshape(attended, x.shape()), key + ".proj_out");
}

} // namespace

DecodedImage clip_decoded_image(const Array& unclipped) {
    return {mx::clip(unclipped, Array(0.0f), Array(1.0f)), mx::all(mx::isfinite(unclipped))};
}

DecodedImage decode_image(const Weights& w, const Array& latent) {
    const int h = latent.shape(1);
    const int width = latent.shape(2);
    const auto unnormalized = mx::astype(latent, mx::float32)
        * mx::sqrt(w.get("bn.running_var") + 1e-4f) + w.get("bn.running_mean");
    const auto packed = mx::reshape(unnormalized, {1, h, width, 32, 2, 2});
    auto x = mx::reshape(mx::transpose(packed, {0, 1, 4, 2, 5, 3}), {1, h * 2, width * 2, 32});
    x = conv(w, x, "decoder.post_quant_conv");
    x = conv(w, x, "decoder.conv_in");
    x = residual(w, x, "decoder.mid.block_1");
    x = middle_attention(w, x);
    x = residual(w, x, "decoder.mid.block_2");
    mx::eval(x);

    for (int level = 3; level >= 0; --level) {
        const auto key = "decoder.up." + std::to_string(level);
        for (int block = 0; block < 3; ++block) {
            x = residual(w, x, key + ".block." + std::to_string(block));
            mx::eval(x);
        }
        if (level != 0) {
            x = conv(w, mx::repeat(mx::repeat(x, 2, 1), 2, 2), key + ".upsample.conv");
        }
    }
    return clip_decoded_image((conv(w, silu(group_norm(w, x, "decoder.norm_out")), "decoder.conv_out") + 1.0f) / 2.0f);
}

} // namespace vf::moss
