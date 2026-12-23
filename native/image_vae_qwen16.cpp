// Shared 16-channel 8x spatial AutoencoderKLQwenImage decoder collapsed to 2D
// for single-frame (T=1) generation.
// Numerical reference: huggingface/diffusers AutoencoderKLQwenImage (Apache-2.0).

#include "image_vae_qwen16.hpp"
#include "stream_sync.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace vf::image_vae16 {
namespace {

constexpr int kSpatialCompression = 8;
thread_local uint64_t g_qwen16_vae_pipe_steps = 0;

// Set VESPERFORGE_QWEN16_VAE_PIPE=0 to disable 1-lag pipelined GPU evaluation
// for BF16 decoding and fall back to synchronous stage and tile evaluation.
bool qwen16_vae_pipe_enabled(mx::Dtype vae_dtype) {
    if (vae_dtype != mx::bfloat16 || mx::default_device() != mx::Device::gpu) {
        return false;
    }
    const char* value = std::getenv("VESPERFORGE_QWEN16_VAE_PIPE");
    return !(value && std::string_view(value) == "0");
}

void pipe_stage_step(std::vector<Array>& prev_roots, std::vector<Array> cur) {
    vf::async_eval(cur);
    ++g_qwen16_vae_pipe_steps;
    if (!prev_roots.empty()) {
        mx::eval(prev_roots);
    }
    prev_roots = std::move(cur);
}

void validate_config(const Qwen16VaeConfig& cfg) {
    if (cfg.z_dim <= 0 || cfg.base_dim <= 0 || cfg.num_res_blocks < 0) {
        throw std::runtime_error("Invalid Qwen16VaeConfig dimensions");
    }
    for (int m : cfg.dim_mult) {
        if (m <= 0) {
            throw std::runtime_error("Qwen16VaeConfig dim_mult entries must be positive");
        }
    }
    if (cfg.tile_size < 0 ||
        (cfg.tile_size > 0 &&
         (cfg.tile_size % kSpatialCompression != 0 || cfg.tile_overlap < 0 ||
          cfg.tile_overlap >= cfg.tile_size || cfg.tile_overlap % kSpatialCompression != 0))) {
        throw std::runtime_error("Invalid Qwen16VaeConfig tiling geometry");
    }
}

bool parse_nonneg_int(std::string_view text, int& out) {
    if (text.empty()) {
        return false;
    }
    int val = 0;
    for (char c : text) {
        if (c < '0' || c > '9') {
            return false;
        }
        val = val * 10 + (c - '0');
    }
    out = val;
    return true;
}

bool split_first_index(std::string_view rest, int& index_out, std::string_view& tail_out) {
    const auto dot = rest.find('.');
    if (dot == std::string_view::npos || dot == 0) {
        return false;
    }
    if (!parse_nonneg_int(rest.substr(0, dot), index_out)) {
        return false;
    }
    tail_out = rest.substr(dot + 1);
    return !tail_out.empty();
}

std::string map_resnet_leaf(std::string_view tail) {
    if (tail == "norm1.gamma" || tail == "norm1.weight" || tail == "residual.0.gamma") {
        return "norm1.gamma";
    }
    if (tail == "norm2.gamma" || tail == "norm2.weight" || tail == "residual.3.gamma") {
        return "norm2.gamma";
    }
    if (tail == "conv1.weight" || tail == "residual.2.weight") {
        return "conv1.weight";
    }
    if (tail == "conv1.bias" || tail == "residual.2.bias") {
        return "conv1.bias";
    }
    if (tail == "conv2.weight" || tail == "residual.6.weight") {
        return "conv2.weight";
    }
    if (tail == "conv2.bias" || tail == "residual.6.bias") {
        return "conv2.bias";
    }
    if (tail == "conv_shortcut.weight" || tail == "shortcut.weight") {
        return "conv_shortcut.weight";
    }
    if (tail == "conv_shortcut.bias" || tail == "shortcut.bias") {
        return "conv_shortcut.bias";
    }
    return "";
}

std::string map_attention_leaf(std::string_view tail) {
    if (tail == "norm.gamma" || tail == "norm.weight") {
        return "norm.gamma";
    }
    if (tail == "to_qkv.weight" || tail == "to_qkv.bias" ||
        tail == "proj.weight" || tail == "proj.bias") {
        return std::string(tail);
    }
    return "";
}

bool is_skipped_vae_key(std::string_view name) {
    if (name.starts_with("encoder.") ||
        name == "quant_conv.weight" || name == "quant_conv.bias" ||
        name == "conv1.weight" || name == "conv1.bias") {
        return true;
    }
    return name.ends_with(".time_conv.weight") || name.ends_with(".time_conv.bias");
}

std::string canonicalize_vae_key(std::string_view name, const Qwen16VaeConfig& cfg) {
    if (name == "post_quant_conv.weight" || name == "conv2.weight") {
        return "post_quant_conv.weight";
    }
    if (name == "post_quant_conv.bias" || name == "conv2.bias") {
        return "post_quant_conv.bias";
    }
    if (name == "decoder.conv_in.weight" || name == "decoder.conv1.weight") {
        return "decoder.conv_in.weight";
    }
    if (name == "decoder.conv_in.bias" || name == "decoder.conv1.bias") {
        return "decoder.conv_in.bias";
    }
    if (name == "decoder.norm_out.gamma" || name == "decoder.norm_out.weight" ||
        name == "decoder.conv_norm_out.gamma" || name == "decoder.conv_norm_out.weight" ||
        name == "decoder.head.0.gamma") {
        return "decoder.norm_out.gamma";
    }
    if (name == "decoder.conv_out.weight" || name == "decoder.head.2.weight") {
        return "decoder.conv_out.weight";
    }
    if (name == "decoder.conv_out.bias" || name == "decoder.head.2.bias") {
        return "decoder.conv_out.bias";
    }

    if (name.starts_with("decoder.mid_block.")) {
        const auto rest = name.substr(std::string_view("decoder.mid_block.").size());
        if (rest.starts_with("resnets.")) {
            int idx = -1;
            std::string_view tail;
            if (split_first_index(rest.substr(std::string_view("resnets.").size()), idx, tail) &&
                (idx == 0 || idx == 1)) {
                const auto leaf = map_resnet_leaf(tail);
                if (!leaf.empty()) {
                    return "decoder.mid_block.resnets." + std::to_string(idx) + "." + leaf;
                }
            }
        } else if (rest.starts_with("attentions.0.")) {
            const auto leaf = map_attention_leaf(rest.substr(std::string_view("attentions.0.").size()));
            if (!leaf.empty()) {
                return "decoder.mid_block.attentions.0." + leaf;
            }
        }
        throw std::runtime_error("Unknown Qwen16 VAE mid_block key: " + std::string(name));
    }

    if (name.starts_with("decoder.middle.")) {
        int idx = -1;
        std::string_view tail;
        if (split_first_index(name.substr(std::string_view("decoder.middle.").size()), idx, tail)) {
            if (idx == 0 || idx == 2) {
                const auto leaf = map_resnet_leaf(tail);
                if (!leaf.empty()) {
                    const int res_idx = idx == 0 ? 0 : 1;
                    return "decoder.mid_block.resnets." + std::to_string(res_idx) + "." + leaf;
                }
            } else if (idx == 1) {
                const auto leaf = map_attention_leaf(tail);
                if (!leaf.empty()) {
                    return "decoder.mid_block.attentions.0." + leaf;
                }
            }
        }
        throw std::runtime_error("Unknown Qwen16 VAE middle key: " + std::string(name));
    }

    const int num_stages = static_cast<int>(cfg.dim_mult.size());
    if (name.starts_with("decoder.up_blocks.")) {
        int block_idx = -1;
        std::string_view rest;
        if (split_first_index(name.substr(std::string_view("decoder.up_blocks.").size()), block_idx, rest) &&
            block_idx >= 0 && block_idx < num_stages) {
            if (rest.starts_with("resnets.")) {
                int res_idx = -1;
                std::string_view tail;
                if (split_first_index(rest.substr(std::string_view("resnets.").size()), res_idx, tail) &&
                    res_idx >= 0 && res_idx <= cfg.num_res_blocks) {
                    const auto leaf = map_resnet_leaf(tail);
                    if (!leaf.empty()) {
                        return "decoder.up_blocks." + std::to_string(block_idx) +
                               ".resnets." + std::to_string(res_idx) + "." + leaf;
                    }
                }
            } else if (block_idx + 1 < num_stages) {
                std::string_view tail;
                if (rest.starts_with("upsamplers.0.")) {
                    tail = rest.substr(std::string_view("upsamplers.0.").size());
                } else if (rest.starts_with("upsampler.")) {
                    tail = rest.substr(std::string_view("upsampler.").size());
                }
                if (tail == "resample.1.weight" || tail == "resample.1.bias") {
                    return "decoder.up_blocks." + std::to_string(block_idx) +
                           ".upsamplers.0." + std::string(tail);
                }
            }
        }
        throw std::runtime_error("Unknown Qwen16 VAE up_blocks key: " + std::string(name));
    }

    if (name.starts_with("decoder.upsamples.")) {
        int flat_idx = -1;
        std::string_view tail;
        if (split_first_index(name.substr(std::string_view("decoder.upsamples.").size()), flat_idx, tail)) {
            const int stride = cfg.num_res_blocks + 2;
            const int block_idx = flat_idx / stride;
            const int offset = flat_idx % stride;
            if (block_idx >= 0 && block_idx < num_stages) {
                if (offset <= cfg.num_res_blocks) {
                    const auto leaf = map_resnet_leaf(tail);
                    if (!leaf.empty()) {
                        return "decoder.up_blocks." + std::to_string(block_idx) +
                               ".resnets." + std::to_string(offset) + "." + leaf;
                    }
                } else if (block_idx + 1 < num_stages &&
                           (tail == "resample.1.weight" || tail == "resample.1.bias")) {
                    return "decoder.up_blocks." + std::to_string(block_idx) +
                           ".upsamplers.0." + std::string(tail);
                }
            }
        }
        throw std::runtime_error("Unknown Qwen16 VAE upsamples key: " + std::string(name));
    }

    throw std::runtime_error("Unknown Qwen16 VAE tensor key: " + std::string(name));
}

bool is_norm_gamma_key(std::string_view canon) {
    return canon.ends_with(".gamma");
}

bool is_conv_weight_key(std::string_view canon) {
    return canon.ends_with(".weight");
}

Array normalize_gamma(const Array& raw, std::string_view canon) {
    if (raw.ndim() < 1 || raw.shape(0) <= 0) {
        throw std::runtime_error("Invalid Qwen16 VAE norm gamma shape for " + std::string(canon));
    }
    for (size_t d = 1; d < raw.ndim(); ++d) {
        if (raw.shape(d) != 1) {
            throw std::runtime_error("Expected trailing singleton dims for " + std::string(canon));
        }
    }
    auto out = mx::contiguous(mx::reshape(raw, {raw.shape(0)}));
    mx::eval(out);
    return out;
}

Array collapse_conv_weight_to_ohwi(const Array& raw, std::string_view canon) {
    if (raw.ndim() == 5) {
        const int o = raw.shape(0);
        const int i = raw.shape(1);
        const int kt = raw.shape(2);
        const int kh = raw.shape(3);
        const int kw = raw.shape(4);
        if (kt <= 0) {
            throw std::runtime_error("Invalid 5D conv kernel temporal dim for " + std::string(canon));
        }
        // CausalConv3d pads front=2, back=0, so at T=1 only the last temporal slice (kt-1) hits frame 0.
        const auto slice = mx::slice(raw, {0, 0, kt - 1, 0, 0}, {o, i, kt, kh, kw});
        const auto w2d = mx::reshape(slice, {o, i, kh, kw});
        auto ohwi = mx::contiguous(mx::transpose(w2d, {0, 2, 3, 1}));
        mx::eval(ohwi);
        return ohwi;
    }
    if (raw.ndim() == 4) {
        auto ohwi = mx::contiguous(mx::transpose(raw, {0, 2, 3, 1}));
        mx::eval(ohwi);
        return ohwi;
    }
    throw std::runtime_error("Expected 4D or 5D conv weight for " + std::string(canon));
}

void require_tensor(const Weights& w, const std::string& key) {
    if (!w.has(key)) {
        throw std::runtime_error("Missing required Qwen16 VAE tensor: " + key);
    }
}

void validate_required_weights(const Weights& w, const Qwen16VaeConfig& cfg) {
    require_tensor(w, "post_quant_conv.weight");
    require_tensor(w, "decoder.conv_in.weight");
    require_tensor(w, "decoder.norm_out.gamma");
    require_tensor(w, "decoder.conv_out.weight");

    for (int r = 0; r < 2; ++r) {
        const std::string p = "decoder.mid_block.resnets." + std::to_string(r);
        require_tensor(w, p + ".norm1.gamma");
        require_tensor(w, p + ".conv1.weight");
        require_tensor(w, p + ".norm2.gamma");
        require_tensor(w, p + ".conv2.weight");
    }
    require_tensor(w, "decoder.mid_block.attentions.0.norm.gamma");
    require_tensor(w, "decoder.mid_block.attentions.0.to_qkv.weight");
    require_tensor(w, "decoder.mid_block.attentions.0.proj.weight");

    const int num_stages = static_cast<int>(cfg.dim_mult.size());
    for (int b = 0; b < num_stages; ++b) {
        for (int r = 0; r <= cfg.num_res_blocks; ++r) {
            const std::string p = "decoder.up_blocks." + std::to_string(b) +
                                  ".resnets." + std::to_string(r);
            require_tensor(w, p + ".norm1.gamma");
            require_tensor(w, p + ".conv1.weight");
            require_tensor(w, p + ".norm2.gamma");
            require_tensor(w, p + ".conv2.weight");
        }
        if (b + 1 < num_stages) {
            const std::string u = "decoder.up_blocks." + std::to_string(b) +
                                  ".upsamplers.0.resample.1.weight";
            require_tensor(w, u);
        }
    }
}

std::vector<std::filesystem::path> collect_safetensors(const std::filesystem::path& path) {
    if (std::filesystem::is_regular_file(path)) {
        return {path};
    }
    if (!std::filesystem::is_directory(path)) {
        throw std::runtime_error("Qwen16 VAE path does not exist: " + path.string());
    }
    std::vector<std::filesystem::path> files;
    for (const auto& entry : std::filesystem::directory_iterator(path)) {
        if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
            files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end());
    if (files.empty()) {
        throw std::runtime_error("No .safetensors files found in " + path.string());
    }
    return files;
}

Array silu(const Array& x) {
    if (mx::default_device() != mx::Device::gpu) {
        return x * mx::sigmoid(x);
    }
    static const auto compiled = mx::compile(+[](const std::vector<Array>& in) {
        return std::vector<Array>{in[0] * mx::sigmoid(in[0])};
    }, true);
    return compiled({x})[0];
}

Array rms_norm_nhwc(const Array& x, const Weights& w, const std::string& gamma_key) {
    // QwenImageRMS_norm applies channel-wise RMSNorm (no spatial mean subtraction).
    return mx::fast::rms_norm(x, w.get(gamma_key), 1e-12f);
}

Array conv2d_nhwc(const Array& x, const Weights& w, const std::string& prefix, int padding) {
    const auto& weight = w.get(prefix + ".weight");
    auto y = mx::conv2d(x, weight, {1, 1}, {padding, padding});
    const std::string bias_key = prefix + ".bias";
    if (w.has(bias_key)) {
        y = y + w.get(bias_key);
    }
    return y;
}

Array resblock_2d(const Array& x, const Weights& w, const std::string& prefix,
                  std::vector<Array>* pipe_prev = nullptr) {
    const std::string sc = prefix + ".conv_shortcut";
    const Array residual = w.has(sc + ".weight") ? conv2d_nhwc(x, w, sc, 0) : x;
    auto h = silu(rms_norm_nhwc(x, w, prefix + ".norm1.gamma"));
    h = conv2d_nhwc(h, w, prefix + ".conv1", 1);
    if (pipe_prev && int64_t{x.shape(1)} * x.shape(2) >= 512LL * 512LL) {
        pipe_stage_step(*pipe_prev, {h});
    }
    h = silu(rms_norm_nhwc(h, w, prefix + ".norm2.gamma"));
    h = conv2d_nhwc(h, w, prefix + ".conv2", 1);
    return h + residual;
}

Array mid_attention_2d(const Array& x, const Weights& w, const std::string& prefix) {
    const int b = x.shape(0);
    const int h = x.shape(1);
    const int width = x.shape(2);
    const int c = x.shape(3);
    const int n = h * width;

    const auto normed = rms_norm_nhwc(x, w, prefix + ".norm.gamma");
    const auto qkv = mx::reshape(conv2d_nhwc(normed, w, prefix + ".to_qkv", 0), {b, 1, n, 3 * c});
    const auto q = mx::slice(qkv, {0, 0, 0, 0}, {b, 1, n, c});
    const auto k = mx::slice(qkv, {0, 0, 0, c}, {b, 1, n, 2 * c});
    const auto v = mx::slice(qkv, {0, 0, 0, 2 * c}, {b, 1, n, 3 * c});

    const float scale = 1.0f / std::sqrt(static_cast<float>(c));
    const auto attn = mx::fast::scaled_dot_product_attention(q, k, v, scale, -1, "");
    const auto attn_nhwc = mx::reshape(attn, {b, h, width, c});
    return x + conv2d_nhwc(attn_nhwc, w, prefix + ".proj", 0);
}

Array decode_tile_nchw(const Qwen16VaeWeights& vae, const Array& z_nchw, bool eval_stages,
                       std::vector<Array>* pipe_prev = nullptr) {
    const auto& w = vae.weights;
    const auto& cfg = vae.config;

    // Convert NCHW -> NHWC for MLX Conv2d and channel-last RMSNorm.
    auto x = mx::transpose(z_nchw, {0, 2, 3, 1});
    x = conv2d_nhwc(x, w, "post_quant_conv", 0);
    x = conv2d_nhwc(x, w, "decoder.conv_in", 1);

    x = resblock_2d(x, w, "decoder.mid_block.resnets.0", pipe_prev);
    x = mid_attention_2d(x, w, "decoder.mid_block.attentions.0");
    x = resblock_2d(x, w, "decoder.mid_block.resnets.1", pipe_prev);
    if (pipe_prev) {
        pipe_stage_step(*pipe_prev, {x});
    }

    const int num_stages = static_cast<int>(cfg.dim_mult.size());
    for (int b = 0; b < num_stages; ++b) {
        const std::string up = "decoder.up_blocks." + std::to_string(b);
        const bool eval_blocks = eval_stages &&
            int64_t{x.shape(0)} * x.shape(1) * x.shape(2) > 256 * 256;
        for (int r = 0; r <= cfg.num_res_blocks; ++r) {
            x = resblock_2d(x, w, up + ".resnets." + std::to_string(r), pipe_prev);
            if (pipe_prev) {
                pipe_stage_step(*pipe_prev, {x});
            } else if (eval_blocks && (r < cfg.num_res_blocks || b + 1 < num_stages)) {
                mx::eval(x);
            }
        }
        if (b + 1 < num_stages) {
            x = mx::repeat(mx::repeat(x, 2, 1), 2, 2);
            x = conv2d_nhwc(x, w, up + ".upsamplers.0.resample.1", 1);
            if (pipe_prev) {
                pipe_stage_step(*pipe_prev, {x});
            }
        }
        if (eval_stages && !pipe_prev) {
            mx::eval(x);
        }
    }

    x = silu(rms_norm_nhwc(x, w, "decoder.norm_out.gamma"));
    x = conv2d_nhwc(x, w, "decoder.conv_out", 1);
    return mx::transpose(x, {0, 3, 1, 2});
}

// Linear feathering along axis (2 = H, 3 = W) on [B, C, H, W] matching Diffusers blend_v / blend_h.
Array blend_nchw_axis(const Array& a, const Array& b, int blend_extent, int axis) {
    const int dim_a = a.shape(axis);
    const int dim_b = b.shape(axis);
    const int ext = std::min({dim_a, dim_b, blend_extent});
    if (ext <= 0) {
        return b;
    }

    std::vector<float> wa_host(static_cast<size_t>(ext));
    std::vector<float> wb_host(static_cast<size_t>(ext));
    for (int k = 0; k < ext; ++k) {
        const float t = static_cast<float>(k) / static_cast<float>(ext);
        wa_host[static_cast<size_t>(k)] = 1.0f - t;
        wb_host[static_cast<size_t>(k)] = t;
    }
    const mx::Shape w_shape = axis == 2 ? mx::Shape{1, 1, ext, 1} : mx::Shape{1, 1, 1, ext};
    const Array wa(wa_host.data(), w_shape, mx::float32);
    const Array wb(wb_host.data(), w_shape, mx::float32);

    const int batch = a.shape(0);
    const int ch = a.shape(1);
    const int ha = a.shape(2), wa_dim = a.shape(3);
    const int hb = b.shape(2), wb_dim = b.shape(3);
    const auto slice_a = axis == 2
        ? mx::slice(a, {0, 0, ha - ext, 0}, {batch, ch, ha, wa_dim})
        : mx::slice(a, {0, 0, 0, wa_dim - ext}, {batch, ch, ha, wa_dim});
    const auto slice_b = axis == 2
        ? mx::slice(b, {0, 0, 0, 0}, {batch, ch, ext, wb_dim})
        : mx::slice(b, {0, 0, 0, 0}, {batch, ch, hb, ext});

    const auto a32 = slice_a.dtype() == mx::float32 ? slice_a : mx::astype(slice_a, mx::float32);
    const auto b32 = slice_b.dtype() == mx::float32 ? slice_b : mx::astype(slice_b, mx::float32);
    auto blended = a32 * wa + b32 * wb;
    if (b.dtype() != mx::float32) {
        blended = mx::astype(blended, b.dtype());
    }
    if (ext == dim_b) {
        return blended;
    }
    const auto rest = axis == 2
        ? mx::slice(b, {0, 0, ext, 0}, {batch, ch, hb, wb_dim})
        : mx::slice(b, {0, 0, 0, ext}, {batch, ch, hb, wb_dim});
    return mx::concatenate({blended, rest}, axis);
}

} // namespace

uint64_t vae_pipe_stage_step_count() noexcept {
    return g_qwen16_vae_pipe_steps;
}

Qwen16VaeWeights load_qwen16_vae_from_weights(const Weights& raw, const Qwen16VaeConfig& cfg) {
    validate_config(cfg);
    Qwen16VaeWeights out;
    out.config = cfg;

    for (const auto& [name, tensor] : raw.tensors) {
        if (is_skipped_vae_key(name)) {
            continue;
        }
        const std::string canon = canonicalize_vae_key(name, cfg);
        Array processed(0.0f);
        if (is_norm_gamma_key(canon)) {
            processed = normalize_gamma(tensor, canon);
        } else if (is_conv_weight_key(canon)) {
            processed = collapse_conv_weight_to_ohwi(tensor, canon);
        } else {
            if (tensor.ndim() != 1) {
                throw std::runtime_error("Expected 1D bias tensor for " + canon);
            }
            processed = mx::contiguous(tensor);
            mx::eval(processed);
        }
        if (!out.weights.tensors.emplace(canon, std::move(processed)).second) {
            throw std::runtime_error("Duplicate Qwen16 VAE tensor: " + canon);
        }
    }

    validate_required_weights(out.weights, cfg);
    return out;
}

Qwen16VaeWeights load_qwen16_vae(const std::filesystem::path& path, const Qwen16VaeConfig& cfg) {
    validate_config(cfg);
    Weights raw;
    for (const auto& shard : collect_safetensors(path)) {
        auto [tensors, metadata] = mx::load_safetensors(shard.string());
        (void)metadata;
        for (auto& [name, tensor] : tensors) {
            if (is_skipped_vae_key(name)) {
                continue;
            }
            if (!raw.tensors.emplace(name, std::move(tensor)).second) {
                throw std::runtime_error("Duplicate safetensors key in Qwen16 VAE: " + name);
            }
        }
    }
    return load_qwen16_vae_from_weights(raw, cfg);
}

Array decode_qwen16_latent(const Qwen16VaeWeights& vae, const Array& latent_nchw) {
    const auto& cfg = vae.config;
    validate_config(cfg);
    if (latent_nchw.ndim() != 4 || latent_nchw.shape(0) <= 0 ||
        latent_nchw.shape(1) != cfg.z_dim ||
        latent_nchw.shape(2) <= 0 || latent_nchw.shape(3) <= 0) {
        throw std::runtime_error("Expected latent_nchw shape [B, z_dim, H_lat, W_lat]");
    }

    const int batch = latent_nchw.shape(0);
    const int h_lat = latent_nchw.shape(2);
    const int w_lat = latent_nchw.shape(3);
    const int out_h = h_lat * kSpatialCompression;
    const int out_w = w_lat * kSpatialCompression;

    const auto vae_dtype = vae.weights.get("post_quant_conv.weight").dtype();
    const Array std_arr(cfg.latents_std.data(), {1, cfg.z_dim, 1, 1}, mx::float32);
    const Array mean_arr(cfg.latents_mean.data(), {1, cfg.z_dim, 1, 1}, mx::float32);
    auto z = (latent_nchw.dtype() == mx::float32 ? latent_nchw : mx::astype(latent_nchw, mx::float32))
        * std_arr + mean_arr;
    if (z.dtype() != vae_dtype) {
        z = mx::astype(z, vae_dtype);
    }

    const bool use_pipe = qwen16_vae_pipe_enabled(vae_dtype);
    if (cfg.tile_size == 0 || (out_h <= cfg.tile_size && out_w <= cfg.tile_size)) {
        Array out(0.0f);
        if (use_pipe) {
            std::vector<Array> prev_roots;
            out = decode_tile_nchw(vae, z, true, &prev_roots);
            if (!prev_roots.empty()) {
                mx::eval(prev_roots);
            }
        } else {
            out = decode_tile_nchw(vae, z, true, nullptr);
        }
        const auto finite_ok = mx::all(mx::isfinite(out));
        mx::eval(out, finite_ok);
        if (!finite_ok.item<bool>()) {
            throw std::runtime_error("Qwen16 VAE decoded non-finite values");
        }
        return out;
    }

    const int tile_lat = cfg.tile_size / kSpatialCompression;
    const int overlap_lat = cfg.tile_overlap / kSpatialCompression;
    const int stride_lat = tile_lat - overlap_lat;
    const int stride_px = cfg.tile_size - cfg.tile_overlap;

    std::vector<std::vector<Array>> rows;
    if (use_pipe) {
        std::vector<Array> prev_roots;
        for (int i = 0; i < h_lat; i += stride_lat) {
            const int i_end = std::min(i + tile_lat, h_lat);
            std::vector<Array> row;
            for (int j = 0; j < w_lat; j += stride_lat) {
                const int j_end = std::min(j + tile_lat, w_lat);
                const auto tile_z = mx::slice(z, {0, 0, i, j}, {batch, cfg.z_dim, i_end, j_end});
                auto decoded = decode_tile_nchw(vae, tile_z, false, nullptr);
                pipe_stage_step(prev_roots, {decoded});
                row.push_back(std::move(decoded));
                if (j_end == w_lat) {
                    break;
                }
            }
            rows.push_back(std::move(row));
            if (i_end == h_lat) {
                break;
            }
        }
        if (!prev_roots.empty()) {
            mx::eval(prev_roots);
        }
    } else {
        for (int i = 0; i < h_lat; i += stride_lat) {
            const int i_end = std::min(i + tile_lat, h_lat);
            std::vector<Array> row;
            for (int j = 0; j < w_lat; j += stride_lat) {
                const int j_end = std::min(j + tile_lat, w_lat);
                const auto tile_z = mx::slice(z, {0, 0, i, j}, {batch, cfg.z_dim, i_end, j_end});
                auto decoded = decode_tile_nchw(vae, tile_z, false, nullptr);
                mx::eval(decoded);
                row.push_back(std::move(decoded));
                if (j_end == w_lat) {
                    break;
                }
            }
            rows.push_back(std::move(row));
            if (i_end == h_lat) {
                break;
            }
        }
    }

    std::vector<Array> stitched_rows;
    stitched_rows.reserve(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        const bool last_row = (i + 1 == rows.size());
        std::vector<Array> stitched_cols;
        stitched_cols.reserve(rows[i].size());
        for (size_t j = 0; j < rows[i].size(); ++j) {
            const bool last_col = (j + 1 == rows[i].size());
            Array tile = rows[i][j];
            if (i > 0) {
                tile = blend_nchw_axis(rows[i - 1][j], tile, cfg.tile_overlap, 2);
            }
            if (j > 0) {
                tile = blend_nchw_axis(rows[i][j - 1], tile, cfg.tile_overlap, 3);
            }
            rows[i][j] = tile;
            const int keep_h = last_row ? tile.shape(2) : std::min(tile.shape(2), stride_px);
            const int keep_w = last_col ? tile.shape(3) : std::min(tile.shape(3), stride_px);
            stitched_cols.push_back(mx::slice(tile, {0, 0, 0, 0}, {batch, 3, keep_h, keep_w}));
        }
        stitched_rows.push_back(mx::concatenate(stitched_cols, 3));
    }
    auto stitched = mx::concatenate(stitched_rows, 2);
    if (stitched.shape(2) != out_h || stitched.shape(3) != out_w) {
        stitched = mx::slice(stitched, {0, 0, 0, 0}, {batch, 3, out_h, out_w});
    }
    const auto finite_ok = mx::all(mx::isfinite(stitched));
    mx::eval(stitched, finite_ok);
    if (!finite_ok.item<bool>()) {
        throw std::runtime_error("Qwen16 VAE decoded non-finite values");
    }
    return stitched;
}

Array decode_qwen16_rgb8(const Qwen16VaeWeights& vae, const Array& latent_nchw) {
    if (latent_nchw.ndim() != 4 || latent_nchw.shape(0) != 1) {
        throw std::runtime_error("decode_qwen16_rgb8 expects batch size 1 [1, z_dim, H_lat, W_lat]");
    }
    const auto decoded = decode_qwen16_latent(vae, latent_nchw);
    const auto x32 = decoded.dtype() == mx::float32 ? decoded : mx::astype(decoded, mx::float32);
    const auto hwc = mx::transpose(mx::squeeze(x32, 0), {1, 2, 0});
    const auto scaled = mx::clip((hwc + 1.0f) * 0.5f, Array(0.0f), Array(1.0f)) * 255.0f + 0.5f;
    auto u8 = mx::contiguous(mx::astype(scaled, mx::uint8));
    mx::eval(u8);
    return u8;
}

} // namespace vf::image_vae16
