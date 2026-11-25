#include "moss.hpp"
#include "moss_nax_proj.hpp"
#include "moss_norm_residual.hpp"
#include <mlx/primitives.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <utility>

namespace vf::moss {
namespace {

constexpr int hidden = 3072;
constexpr int heads = 24;
constexpr int dim = 128;
constexpr int half = dim / 2;
constexpr int ffn = 8192;

Array interval(const Array& matrix, int first, int last) {
    return mx::slice(matrix, {0, first}, {matrix.shape(0), last});
}

Array rows(const Array& matrix, int begin, int end) {
    return mx::slice(matrix, {begin, 0}, {end, matrix.shape(1)});
}

Array trunk(const Array& x, bool bf16) {
    return bf16 ? mx::astype(x, mx::bfloat16) : x;
}

Array rotate(const Array& x, const Array& cosine, const Array& sine) {
    const int n = x.shape(0);
    const auto re = mx::astype(mx::slice(x, {0, 0, 0}, {n, heads, half}), mx::float32);
    const auto im = mx::astype(mx::slice(x, {0, 0, half}, {n, heads, dim}), mx::float32);
    return mx::astype(mx::concatenate({re * cosine - im * sine, im * cosine + re * sine}, -1), x.dtype());
}

Array self_attention(const Weights& w, const Array& qkv, const std::string& name,
                     const Array& cos, const Array& sin) {
    const int n = qkv.shape(0);
    const auto q = mx::reshape(interval(qkv, 0, hidden), {n, heads, dim});
    const auto k = mx::reshape(interval(qkv, hidden, 2 * hidden), q.shape());
    const auto v = mx::reshape(interval(qkv, 2 * hidden, 3 * hidden), q.shape());
    return attention_heads(rotate(rms(w, q, name + ".q_norm"), cos, sin),
                           rotate(rms(w, k, name + ".k_norm"), cos, sin),
                           v, 1.0f / std::sqrt(static_cast<float>(dim)));
}

Array situ(const Array& x, const Array& gate) {
    return (4.0f * mx::tanh(gate / 4.0f) * mx::sigmoid(gate)) * (25.0f * mx::tanh(x / 25.0f));
}

Array packed_situ(const Array& packed) {
    return situ(interval(packed, 0, ffn), interval(packed, ffn, 2 * ffn));
}

Array dit_situ(const Array& packed, const DenoiseOptions& options, DenoiseStats* stats) {
    const auto dtype = packed.dtype();
    if (stats) {
        stats->fp32_inputs += dtype == mx::float32;
        stats->bf16_inputs += dtype == mx::bfloat16;
    }
    if (options.compiled_situ && (dtype == mx::float32 || options.bf16_trunk)
        && mx::default_device() == mx::Device::gpu) {
        // Preserve FP32 from the native text conditioning.
        static const auto compiled = [] {
            const auto* timing = std::getenv("VESPERFORGE_MOSS_TIMING");
            if (timing && std::string_view(timing) == "1") {
                std::fprintf(stderr, "moss_route compiled_situ=float32_math\n");
            }
            return mx::compile(+[](const std::vector<Array>& inputs) {
                const auto dtype = inputs[0].dtype();
                return std::vector<Array>{mx::astype(
                    packed_situ(mx::astype(inputs[0], mx::float32)), dtype)};
            });
        }();
        auto output = compiled({packed})[0];
        if (stats && output.has_primitive()
            && dynamic_cast<const mx::Compiled*>(&output.primitive())
            && output.primitive().stream().device == mx::Device::gpu) {
            ++stats->compiled_gpu_outputs;
        }
        return output;
    }
    return trunk(packed_situ(options.bf16_trunk ? mx::astype(packed, mx::float32) : packed),
                 options.bf16_trunk);
}

Array detach_gain(const Weights& w, const Array& x, const std::string& name,
                  const Array& shift, const Array& scale, const DenoiseOptions& options) {
    const auto& weight = w.get(name + ".weight");
    if (options.compiled_residual && x.dtype() == mx::float32
        && shift.dtype() == mx::float32 && scale.dtype() == mx::float32
        && mx::default_device() == mx::Device::gpu) {
        static const auto compiled = mx::compile(+[](const std::vector<Array>& inputs) {
            // Comfy folds the learned norm scale into the conditioning scale.
            const auto gain = inputs[1] * (1.0f + mx::squeeze(inputs[3], 0));
            return std::vector<Array>{mx::fast::rms_norm(inputs[0], gain, 1e-6f) + inputs[2]};
        });
        return compiled({x, weight, shift, scale})[0];
    }
    // Comfy folds the learned norm scale into the conditioning scale.
    return mx::fast::rms_norm(x, weight * (1.0f + mx::squeeze(scale, 0)), 1e-6f) + shift;
}

Array gated_residual(const Array& x, const Array& gate, const Array& proj,
                     const DenoiseOptions& options) {
    if (options.compiled_residual && x.dtype() == mx::float32
        && gate.dtype() == mx::float32 && proj.dtype() == mx::float32
        && mx::default_device() == mx::Device::gpu) {
        static const auto compiled = mx::compile(+[](const std::vector<Array>& inputs) {
            return std::vector<Array>{inputs[0] + inputs[1] * inputs[2]};
        });
        return compiled({x, gate, proj})[0];
    }
    return x + gate * proj;
}

std::pair<Array, Array> rope(int height, int width, int text) {
    const auto pixels = height * width;
    const int count = pixels + text;
    std::vector<float> angles(count * half);
    for (int row = 0; row < count; ++row) {
        const bool image = row < pixels;
        const float position[] = {0.0f, image ? static_cast<float>(text) : static_cast<float>(row - pixels),
            image ? row / width - (height - 1) / 2.0f : 0.0f,
            image ? row % width - (width - 1) / 2.0f : 0.0f};
        for (int j = 0; j < half; ++j) {
            angles[row * half + j] = position[j / 16] * std::pow(10000.0f, -(j % 16) / 16.0f);
        }
    }
    const Array theta(angles.data(), {count, 1, half});
    return {mx::cos(theta), mx::sin(theta)};
}

Array text_projection(const Weights& w, const Array& encoded, const Array& cos, const Array& sin) {
    auto x = linear(w, encoded, "text_embedder.proj");
    for (int i = 0; i < 2; ++i) {
        const auto name = "text_embedder.blocks." + std::to_string(i);
        const auto qkv = linear(w, rms(w, x, name + ".norm1"), name + ".qkv");
        x = x + linear(w, self_attention(w, qkv, name, cos, sin), name + ".proj");
        const auto y = rms(w, x, name + ".norm2");
        x = x + linear(w, situ(linear(w, y, name + ".ffn_up"), linear(w, y, name + ".ffn_gate")),
                       name + ".ffn_down");
    }
    return x;
}

struct Modulation {
    Array time, shift1, scale1, gate1, shift2, scale2, gate2;
};

Modulation modulation(const Weights& w, float sigma, mx::Dtype dtype) {
    const auto phases = (1000.0f * sigma) * mx::exp(mx::arange(128, mx::float32) * (-std::log(10000.0f) / 128.0f));
    const auto encoding = mx::astype(mx::reshape(mx::concatenate({mx::cos(phases), mx::sin(phases)}), {1, 256}), dtype);
    auto time = linear(w, silu(linear(w, encoding, "time_embedding.0")), "time_embedding.2");
    const auto mod = linear(w, time, "shared_block_modulation");
    const auto part = [&](int i) { return interval(mod, i * hidden, (i + 1) * hidden); };
    return {std::move(time), part(0), part(1), part(2), part(3), part(4), part(5)};
}

Array image_projection(const Weights& w, const Array& latent, int pixels, mx::Dtype dtype, bool bf16) {
    const auto x0 = trunk(mx::astype(latent, dtype), bf16);
    return trunk(linear(w, mx::reshape(x0, {pixels, 128}), "video_embedder"), bf16);
}

Array block_projection(const Weights& w, const Array& x, const std::string& name,
                       ProjectionMode mode, bool is_o_proj, const DenoiseOptions& options,
                       DenoiseStats* stats) {
    if (mode == ProjectionMode::fp32
        || (mode == ProjectionMode::nax_f32 && options.nax_keep_o_fp32 && is_o_proj)) {
        return linear(w, x, name);
    }
    if (x.dtype() != mx::float32) {
        throw std::runtime_error("Mixed-precision MOSS expects an FP32 projection boundary");
    }
    if (mode == ProjectionMode::nax_f32) {
        const auto output = nax_proj::project(x, w.get(name + ".weight"));
        if (stats) {
            ++stats->nax_f32_projections;
        }
        const auto bias = name + ".bias";
        return w.has(bias) ? output + mx::astype(w.get(bias), mx::float32) : output;
    }
    const auto projected = w.linear(mx::astype(x, mx::bfloat16), name);
    if (projected.dtype() != mx::bfloat16) {
        throw std::runtime_error("MOSS block projection did not use BF16 operands");
    }
    const auto output = mx::astype(projected, mx::float32);
    if (stats) {
        ++stats->bf16_projections;
    }
    const auto bias = name + ".bias";
    return w.has(bias) ? output + mx::astype(w.get(bias), mx::float32) : output;
}

template <typename Attend>
std::pair<Array, std::optional<Array>> block(
    const Weights& w, const Array& x, int layer, const Modulation& m,
    const DenoiseOptions& options, DenoiseStats* stats, ProjectionMode projection_mode,
    Attend attend, std::optional<Array> pre_norm1 = std::nullopt,
    const std::string* next_norm1 = nullptr) {
    const auto name = "layers." + std::to_string(layer);
    const bool bf16 = options.bf16_trunk;
    const auto a = pre_norm1
        ? std::move(*pre_norm1)
        : trunk(detach_gain(w, x, name + ".norm1", m.shift1, m.scale1, options), bf16);
    const auto project = [&](const Array& input, const char* suffix, bool is_o_proj = false) {
        return block_projection(w, input, name + suffix, projection_mode, is_o_proj, options, stats);
    };
    const auto qkv = project(a, ".proj.qkv");
    const auto attn_proj = project(trunk(attend(qkv, name), bf16), ".proj.o", true);
    const auto& norm2_w = w.get(name + ".norm2.weight");
    Array y(0.0f), b(0.0f);
    if (norm_residual::enabled(options.compiled_residual, bf16, x, m.gate1, attn_proj,
                               norm2_w, m.shift2, m.scale2)) {
        auto fused = norm_residual::apply(x, m.gate1, attn_proj, norm2_w, m.shift2, m.scale2);
        y = std::move(fused.y);
        b = std::move(fused.b);
    } else {
        y = trunk(gated_residual(x, m.gate1, attn_proj, options), bf16);
        b = trunk(detach_gain(w, y, name + ".norm2", m.shift2, m.scale2, options), bf16);
    }
    const auto h = trunk(project(b, ".proj.ffn_up_gate"), bf16);
    const auto ffn_proj = project(dit_situ(h, options, stats), ".proj.ffn_down");
    if (next_norm1) {
        const auto& next_w = w.get(*next_norm1);
        if (norm_residual::enabled(options.compiled_residual, bf16, y, m.gate2, ffn_proj,
                                   next_w, m.shift1, m.scale1)) {
            auto fused = norm_residual::apply(y, m.gate2, ffn_proj, next_w, m.shift1, m.scale1);
            return {std::move(fused.y), std::move(fused.b)};
        }
    }
    return {trunk(gated_residual(y, m.gate2, ffn_proj, options), bf16), std::nullopt};
}

Array output_projection(const Weights& w, const Array& image, const Modulation& m,
                        const DenoiseOptions& options, bool bf16) {
    const auto out_mod = linear(w, m.time, "video_head_modulation");
    const auto out = detach_gain(w, image, "final_norm_video",
                                 interval(out_mod, 0, hidden), interval(out_mod, hidden, 2 * hidden),
                                 options);
    return linear(w, trunk(out, bf16), "final_linear_video");
}


} // namespace

Denoiser::Denoiser(const Weights& weights, const Array& encoded, int height, int width, DenoiseOptions options)
    : w_(weights), pixels_(height * width), options_(options), cos_(0.0f), sin_(0.0f), text_(0.0f) {
    const int count = pixels_ + encoded.shape(0);
    auto [cos, sin] = rope(height, width, encoded.shape(0));
    cos_ = std::move(cos);
    sin_ = std::move(sin);
    text_ = text_projection(w_, encoded,
        mx::slice(cos_, {pixels_, 0, 0}, {count, 1, half}),
        mx::slice(sin_, {pixels_, 0, 0}, {count, 1, half}));
    mx::eval(cos_, sin_, text_);
}

Array Denoiser::forward(const Array& latent, float sigma, int skip_layer, DenoiseStats* stats,
                        ProjectionMode projection_mode, StackResidual residual) const {
    const bool bf16 = options_.bf16_trunk;
    const auto m = modulation(w_, sigma, text_.dtype());
    const auto image = image_projection(w_, latent, pixels_, text_.dtype(), bf16);
    if (residual.predicted) {
        return mx::reshape(output_projection(w_, image + *residual.predicted, m, options_, false),
                           latent.shape());
    }
    auto x = mx::concatenate({image, trunk(text_, bf16)}, 0);
    std::optional<Array> pre_norm1;
    int pending = 0;
    for (int i = 0; i < 42; ++i) {
        if (i == skip_layer) {
            pre_norm1.reset();
            continue;
        }
        const std::string next_norm1_name = (i + 1 < 42 && i + 1 != skip_layer)
            ? ("layers." + std::to_string(i + 1) + ".norm1.weight")
            : std::string{};
        auto [x_next, next_a] = block(
            w_, x, i, m, options_, stats, projection_mode,
            [&](const Array& qkv, const std::string& name) {
                return self_attention(w_, qkv, name, cos_, sin_);
            },
            std::move(pre_norm1),
            next_norm1_name.empty() ? nullptr : &next_norm1_name);
        x = std::move(x_next);
        pre_norm1 = std::move(next_a);
        if (!options_.async_blocks) {
            mx::eval(x);
            if (stats) {
                ++stats->block_syncs;
            }
        } else if (++pending == 7) {
            if (pre_norm1) {
                mx::async_eval(x, *pre_norm1);
            } else {
                mx::async_eval(x);
            }
            pending = 0;
            if (stats) {
                ++stats->async_evals;
            }
        }
    }
    const auto output = rows(x, 0, pixels_);
    if (residual.measured) {
        residual.measured->emplace(output - image);
    }
    return mx::reshape(output_projection(w_, output, m, options_, bf16), latent.shape());
}

std::pair<Array, Array> Denoiser::forward_pair(const Denoiser& negative, const Array& latent,
                                              float sigma, int skip_negative, DenoiseStats* stats,
                                              ProjectionMode projection_mode, StackResidual residual) const {
    const auto m = modulation(w_, sigma, text_.dtype());
    const auto image = image_projection(w_, latent, pixels_, text_.dtype(), false);
    const auto finish = [&](const Array& images) {
        const auto flow = output_projection(w_, images, m, options_, false);
        return std::pair{mx::reshape(rows(flow, 0, pixels_), latent.shape()),
                         mx::reshape(rows(flow, pixels_, 2 * pixels_), latent.shape())};
    };
    if (residual.predicted) {
        return finish(mx::concatenate({image, image}, 0) + *residual.predicted);
    }
    const int split = pixels_ + text_.shape(0);
    auto x = mx::concatenate({image, text_, image, negative.text_}, 0);
    const int total = x.shape(0);
    std::optional<Array> pre_norm1;
    int pending = 0;
    for (int i = 0; i < 42; ++i) {
        if (i == skip_negative) {
            pre_norm1.reset();
            auto [positive, unused] = block(
                w_, rows(x, 0, split), i, m, options_, stats, projection_mode,
                [&](const Array& qkv, const std::string& name) {
                    return self_attention(w_, qkv, name, cos_, sin_);
                });
            (void)unused;
            x = mx::concatenate({positive, rows(x, split, total)}, 0);
            if (stats) {
                ++stats->isolated_attentions;
            }
        } else {
            const std::string next_norm1_name = (i + 1 < 42 && i + 1 != skip_negative)
                ? ("layers." + std::to_string(i + 1) + ".norm1.weight")
                : std::string{};
            auto [x_next, next_a] = block(
                w_, x, i, m, options_, stats, projection_mode,
                [&](const Array& qkv, const std::string& name) {
                    const auto pos = self_attention(w_, rows(qkv, 0, split), name, cos_, sin_);
                    const auto neg = self_attention(w_, rows(qkv, split, total), name, negative.cos_, negative.sin_);
                    return mx::concatenate({pos, neg}, 0);
                },
                std::move(pre_norm1),
                next_norm1_name.empty() ? nullptr : &next_norm1_name);
            x = std::move(x_next);
            pre_norm1 = std::move(next_a);
            if (stats) {
                ++stats->shared_blocks;
                stats->isolated_attentions += 2;
            }
        }
        if (!options_.async_blocks) {
            mx::eval(x);
            if (stats) {
                ++stats->block_syncs;
            }
        } else if (++pending == 7) {
            if (pre_norm1) {
                mx::async_eval(x, *pre_norm1);
            } else {
                mx::async_eval(x);
            }
            pending = 0;
            if (stats) {
                ++stats->async_evals;
            }
        }
    }
    if (stats) {
        ++stats->shared_steps;
    }
    const auto images = mx::concatenate({rows(x, 0, pixels_), rows(x, split, split + pixels_)}, 0);
    if (residual.measured) {
        residual.measured->emplace(images - mx::concatenate({image, image}, 0));
    }
    return finish(images);
}

} // namespace vf::moss
