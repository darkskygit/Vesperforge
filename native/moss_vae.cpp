#include "moss.hpp"
#include "stream_sync.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string_view>

namespace vf::moss {
namespace {

thread_local uint64_t g_moss_vae_pipe_steps = 0;

// Set VESPERFORGE_MOSS_VAE_PIPE=0 to disable 1-lag pipelined GPU evaluation
// and fall back to per-block synchronous evaluation.
bool moss_vae_pipe_enabled() {
    if (mx::default_device() != mx::Device::gpu) {
        return false;
    }
    const char* value = std::getenv("VESPERFORGE_MOSS_VAE_PIPE");
    return !(value && std::string_view(value) == "0");
}

void pipe_stage_step(std::vector<Array>& prev_roots, std::vector<Array> cur) {
    vf::async_eval(cur);
    ++g_moss_vae_pipe_steps;
    if (!prev_roots.empty()) {
        mx::eval(prev_roots);
    }
    prev_roots = std::move(cur);
}

Array conv(const Weights& w, const Array& x, const std::string& key) {
    const auto weights = mx::astype(w.get(key + ".weight"), mx::float32);
    const auto kernel = weights.ndim() == 2
        ? mx::reshape(weights, {weights.shape(0), 1, 1, weights.shape(1)})
        : mx::transpose(weights, {0, 2, 3, 1});
    const int padding = kernel.shape(2) / 2;
    return mx::conv2d(x, kernel, {1, 1}, {padding, padding})
        + mx::astype(w.get(key + ".bias"), mx::float32);
}

std::vector<Array> group_norm_inputs(const Weights& w, const Array& x, const std::string& key) {
    constexpr int groups = 32;
    const int channels = x.shape(-1);
    if (channels % groups != 0) {
        throw std::invalid_argument("MOSS VAE group norm channels must be divisible by 32");
    }
    const auto grouped = mx::reshape(x, {1, x.shape(1) * x.shape(2), groups, channels / groups});
    const auto mean = mx::mean(grouped, {1, 3}, true);
    // Recompute the centered values in each consumer to avoid storing a full activation.
    static const auto squared_deviation = mx::compile(+[](const std::vector<Array>& inputs) {
        return std::vector<Array>{mx::square(inputs[0] - inputs[1])};
    });
    const auto var = mx::mean(squared_deviation({grouped, mean})[0], {1, 3}, true);
    const mx::Shape affine_shape{1, 1, groups, channels / groups};
    const auto weight = mx::reshape(mx::astype(w.get(key + ".weight"), mx::float32), affine_shape);
    const auto bias = mx::reshape(mx::astype(w.get(key + ".bias"), mx::float32), affine_shape);
    return {grouped, mean, mx::rsqrt(var + 1e-6f), weight, bias};
}

template <bool activate>
Array apply_group_norm(const Weights& w, const Array& x, const std::string& key) {
    static const auto affine = mx::compile(+[](const std::vector<Array>& inputs) {
        const auto y = ((inputs[0] - inputs[1]) * inputs[2]) * inputs[3] + inputs[4];
        if constexpr (activate) {
            return std::vector<Array>{silu(y)};
        }
        return std::vector<Array>{y};
    });
    return mx::reshape(affine(group_norm_inputs(w, x, key))[0], x.shape());
}

Array group_norm(const Weights& w, const Array& x, const std::string& key) {
    return apply_group_norm<false>(w, x, key);
}

Array group_norm_silu(const Weights& w, const Array& x, const std::string& key) {
    return apply_group_norm<true>(w, x, key);
}

Array residual(const Weights& w, const Array& x, const std::string& key, bool diffusers,
               std::vector<Array>* pipe_prev = nullptr) {
    auto y = conv(w, group_norm_silu(w, x, key + ".norm1"), key + ".conv1");
    if (pipe_prev && int64_t{x.shape(1)} * x.shape(2) >= 512LL * 512LL) {
        pipe_stage_step(*pipe_prev, {y});
    }
    y = conv(w, group_norm_silu(w, y, key + ".norm2"), key + ".conv2");
    const auto shortcut = key + (diffusers ? ".conv_shortcut" : ".nin_shortcut");
    return y + (w.has(shortcut + ".weight") ? conv(w, x, shortcut) : x);
}

Array middle_attention(const Weights& w, const Array& x, const std::string& key, bool diffusers) {
    const auto y = group_norm(w, x, key + (diffusers ? ".group_norm" : ".norm"));
    const int d = x.shape(-1);
    const auto pack = [&](const std::string& name) {
        return mx::reshape(conv(w, y, key + "." + name), {x.shape(1) * x.shape(2), 1, d});
    };
    const auto attended = attention_heads(pack(diffusers ? "to_q" : "q"), pack(diffusers ? "to_k" : "k"),
                                          pack(diffusers ? "to_v" : "v"), 1.0f / std::sqrt(static_cast<float>(d)));
    return x + conv(w, mx::reshape(attended, x.shape()), key + (diffusers ? ".to_out.0" : ".proj_out"));
}

DecodedImage decode_image_impl(const Weights& w, const Array& latent, std::vector<Array>* pipe_prev) {
    const int h = latent.shape(1);
    const int width = latent.shape(2);
    const bool diffusers = !w.has("decoder.post_quant_conv.weight") && w.has("post_quant_conv.weight");
    const std::string dec = !diffusers || w.has("decoder.mid_block.resnets.0.conv1.weight") ? "decoder." : "";
    const auto unnormalized = mx::astype(latent, mx::float32)
        * mx::sqrt(mx::astype(w.get("bn.running_var"), mx::float32) + 1e-4f)
        + mx::astype(w.get("bn.running_mean"), mx::float32);
    const auto packed = mx::reshape(unnormalized, {1, h, width, 32, 2, 2});
    auto x = mx::reshape(mx::transpose(packed, {0, 1, 4, 2, 5, 3}), {1, h * 2, width * 2, 32});
    x = conv(w, x, diffusers ? "post_quant_conv" : "decoder.post_quant_conv");
    x = conv(w, x, dec + "conv_in");
    x = residual(w, x, dec + (diffusers ? "mid_block.resnets.0" : "mid.block_1"), diffusers, pipe_prev);
    x = middle_attention(w, x, dec + (diffusers ? "mid_block.attentions.0" : "mid.attn_1"), diffusers);
    x = residual(w, x, dec + (diffusers ? "mid_block.resnets.1" : "mid.block_2"), diffusers, pipe_prev);
    if (pipe_prev) {
        pipe_stage_step(*pipe_prev, {x});
    } else {
        mx::eval(x);
    }

    for (int stage = 0; stage < 4; ++stage) {
        const auto key = dec + (diffusers ? "up_blocks." + std::to_string(stage) : "up." + std::to_string(3 - stage));
        for (int block = 0; block < 3; ++block) {
            x = residual(w, x, key + (diffusers ? ".resnets." : ".block.") + std::to_string(block),
                         diffusers, pipe_prev);
            if (pipe_prev) {
                pipe_stage_step(*pipe_prev, {x});
            } else {
                mx::eval(x);
            }
        }
        if (stage != 3) {
            x = conv(w, mx::repeat(mx::repeat(x, 2, 1), 2, 2),
                     key + (diffusers ? ".upsamplers.0.conv" : ".upsample.conv"));
            if (pipe_prev) {
                pipe_stage_step(*pipe_prev, {x});
            }
        }
    }
    const auto y = group_norm_silu(w, x, dec + (diffusers ? "conv_norm_out" : "norm_out"));
    return clip_decoded_image((conv(w, y, dec + "conv_out") + 1.0f) / 2.0f);
}

} // namespace

uint64_t vae_pipe_stage_step_count() noexcept {
    return g_moss_vae_pipe_steps;
}

DecodedImage clip_decoded_image(const Array& unclipped) {
    return {mx::clip(unclipped, Array(0.0f), Array(1.0f)), mx::all(mx::isfinite(unclipped))};
}

DecodedImage decode_image(const Weights& w, const Array& latent) {
    if (moss_vae_pipe_enabled()) {
        std::vector<Array> prev_roots;
        auto decoded = decode_image_impl(w, latent, &prev_roots);
        if (!prev_roots.empty()) {
            mx::eval(prev_roots);
        }
        return decoded;
    }
    return decode_image_impl(w, latent, nullptr);
}

} // namespace vf::moss
