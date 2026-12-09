// Krea 2 (Raw and Turbo) native C++ engine implementation.
// Numerical reference: huggingface/diffusers@e502c0c5da (Apache-2.0).

#include "krea2.hpp"
#include "image_vae_qwen16.hpp"

#include <mlx/compile.h>

#include <CoreFoundation/CoreFoundation.h>
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vf::krea2 {
namespace {

bool starts_with(std::string_view s, std::string_view prefix) {
    return s.size() >= prefix.size() && s.substr(0, prefix.size()) == prefix;
}

bool ends_with(std::string_view s, std::string_view suffix) {
    return s.size() >= suffix.size() && s.substr(s.size() - suffix.size()) == suffix;
}

bool parse_nonneg_int(std::string_view s, int& out) {
    if (s.empty()) {
        return false;
    }
    int val = 0;
    for (char c : s) {
        if (c < '0' || c > '9') {
            return false;
        }
        val = val * 10 + (c - '0');
    }
    out = val;
    return true;
}

std::string_view strip_known_prefix(std::string_view key) {
    bool stripped = true;
    while (stripped) {
        stripped = false;
        for (std::string_view p : {
                 std::string_view("base_model.model."),
                 std::string_view("model.diffusion_model."),
                 std::string_view("diffusion_model."),
                 std::string_view("transformer."),
             }) {
            if (starts_with(key, p)) {
                key.remove_prefix(p.size());
                stripped = true;
                break;
            }
        }
    }
    return key;
}

std::string canonicalize_block_linear(std::string_view sub) {
    if (sub == "attn.wq" || sub == "attn.to_q") return "attn.wq";
    if (sub == "attn.wk" || sub == "attn.to_k") return "attn.wk";
    if (sub == "attn.wv" || sub == "attn.to_v") return "attn.wv";
    if (sub == "attn.gate" || sub == "attn.to_gate") return "attn.gate";
    if (sub == "attn.wo" || sub == "attn.to_out.0") return "attn.wo";
    if (sub == "mlp.gate" || sub == "ff.gate") return "mlp.gate";
    if (sub == "mlp.up" || sub == "ff.up") return "mlp.up";
    if (sub == "mlp.down" || sub == "ff.down") return "mlp.down";
    return {};
}

std::string canonicalize_block_non_linear(std::string_view sub) {
    if (sub == "attn.qnorm.scale" || sub == "attn.qnorm.weight" ||
        sub == "attn.qknorm.qnorm.scale" || sub == "attn.qknorm.qnorm.weight" ||
        sub == "attn.norm_q.weight") {
        return "attn.qnorm.scale";
    }
    if (sub == "attn.knorm.scale" || sub == "attn.knorm.weight" ||
        sub == "attn.qknorm.knorm.scale" || sub == "attn.qknorm.knorm.weight" ||
        sub == "attn.norm_k.weight") {
        return "attn.knorm.scale";
    }
    if (sub == "prenorm.scale" || sub == "prenorm.weight" || sub == "norm1.weight") {
        return "prenorm.scale";
    }
    if (sub == "postnorm.scale" || sub == "postnorm.weight" || sub == "norm2.weight") {
        return "postnorm.scale";
    }
    return {};
}

std::string canonicalize_linear_prefix(std::string_view key) {
    if (key == "first" || key == "img_in") return "first";
    if (key == "last.linear" || key == "final_layer.linear") return "last.linear";
    if (key == "tmlp.0" || key == "time_embed.linear_1") return "tmlp.0";
    if (key == "tmlp.2" || key == "time_embed.linear_2") return "tmlp.2";
    if (key == "tproj.1" || key == "time_mod_proj") return "tproj.1";
    if (key == "txtmlp.1" || key == "txt_in.linear_1") return "txtmlp.1";
    if (key == "txtmlp.3" || key == "txt_in.linear_2") return "txtmlp.3";
    if (key == "txtfusion.projector" || key == "text_fusion.projector") return "txtfusion.projector";

    auto map_indexed = [&](std::string_view in_prefix, const std::string& out_prefix) -> std::string {
        if (!starts_with(key, in_prefix)) {
            return {};
        }
        std::string_view rest = key.substr(in_prefix.size());
        const size_t dot = rest.find('.');
        if (dot == std::string_view::npos) {
            return {};
        }
        int idx = -1;
        if (!parse_nonneg_int(rest.substr(0, dot), idx)) {
            return {};
        }
        std::string sub = canonicalize_block_linear(rest.substr(dot + 1));
        if (sub.empty()) {
            return {};
        }
        return out_prefix + std::to_string(idx) + "." + sub;
    };

    if (auto m = map_indexed("blocks.", "blocks."); !m.empty()) return m;
    if (auto m = map_indexed("transformer_blocks.", "blocks."); !m.empty()) return m;
    if (auto m = map_indexed("txtfusion.layerwise_blocks.", "txtfusion.layerwise_blocks."); !m.empty()) {
        return m;
    }
    if (auto m = map_indexed("text_fusion.layerwise_blocks.", "txtfusion.layerwise_blocks."); !m.empty()) {
        return m;
    }
    if (auto m = map_indexed("txtfusion.refiner_blocks.", "txtfusion.refiner_blocks."); !m.empty()) {
        return m;
    }
    if (auto m = map_indexed("text_fusion.refiner_blocks.", "txtfusion.refiner_blocks."); !m.empty()) {
        return m;
    }
    return {};
}

std::string canonicalize_dit_key(std::string_view raw_key) {
    const std::string_view k = strip_known_prefix(raw_key);

    if (k == "txtmlp.0.scale" || k == "txt_in.norm.weight") return "txtmlp.0.scale";
    if (k == "last.norm.scale" || k == "last.norm.weight" || k == "final_layer.norm.weight") {
        return "last.norm.scale";
    }
    if (k == "last.modulation.lin" || k == "last.modulation.lin.weight" ||
        k == "final_layer.scale_shift_table") {
        return "last.modulation.lin";
    }

    auto map_block_special = [&](std::string_view in_prefix, const std::string& out_prefix,
                                 bool allow_mod) -> std::string {
        if (!starts_with(k, in_prefix)) {
            return {};
        }
        std::string_view rest = k.substr(in_prefix.size());
        const size_t dot = rest.find('.');
        if (dot == std::string_view::npos) {
            return {};
        }
        int idx = -1;
        if (!parse_nonneg_int(rest.substr(0, dot), idx)) {
            return {};
        }
        std::string_view sub = rest.substr(dot + 1);
        if (allow_mod && (sub == "mod.lin" || sub == "mod.lin.weight" || sub == "scale_shift_table")) {
            return out_prefix + std::to_string(idx) + ".mod.lin";
        }
        std::string norm_sub = canonicalize_block_non_linear(sub);
        if (!norm_sub.empty()) {
            return out_prefix + std::to_string(idx) + "." + norm_sub;
        }
        return {};
    };

    if (auto m = map_block_special("blocks.", "blocks.", true); !m.empty()) return m;
    if (auto m = map_block_special("transformer_blocks.", "blocks.", true); !m.empty()) return m;
    if (auto m = map_block_special("txtfusion.layerwise_blocks.", "txtfusion.layerwise_blocks.", false);
        !m.empty()) {
        return m;
    }
    if (auto m = map_block_special("text_fusion.layerwise_blocks.", "txtfusion.layerwise_blocks.", false);
        !m.empty()) {
        return m;
    }
    if (auto m = map_block_special("txtfusion.refiner_blocks.", "txtfusion.refiner_blocks.", false);
        !m.empty()) {
        return m;
    }
    if (auto m = map_block_special("text_fusion.refiner_blocks.", "txtfusion.refiner_blocks.", false);
        !m.empty()) {
        return m;
    }

    for (std::string_view suffix : {
             std::string_view(".weight"),
             std::string_view(".bias"),
             std::string_view(".weight_scale"),
             std::string_view(".comfy_quant"),
         }) {
        if (ends_with(k, suffix)) {
            std::string stem = canonicalize_linear_prefix(k.substr(0, k.size() - suffix.size()));
            if (!stem.empty()) {
                return stem + std::string(suffix);
            }
        }
    }
    return {};
}

std::vector<std::filesystem::path> collect_safetensors(const std::filesystem::path& path) {
    if (std::filesystem::is_regular_file(path)) {
        return {path};
    }
    if (!std::filesystem::is_directory(path)) {
        throw std::runtime_error("Krea 2 weight path does not exist: " + path.string());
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

std::unordered_map<std::string, Array> load_raw_safetensors(const std::filesystem::path& path) {
    std::unordered_map<std::string, Array> out;
    for (const auto& shard : collect_safetensors(path)) {
        auto [tensors, metadata] = mx::load_safetensors(shard.string());
        (void)metadata;
        for (auto& [k, v] : tensors) {
            out.emplace(k, std::move(v));
        }
    }
    return out;
}

std::string read_text_file(const std::filesystem::path& p) {
    std::ifstream in(p);
    if (!in) {
        return {};
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::optional<std::string> extract_json_object(const std::string& json, const std::string& key) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = json.find(needle);
    if (pos == std::string::npos) {
        return std::nullopt;
    }
    pos = json.find(':', pos + needle.size());
    if (pos == std::string::npos) {
        return std::nullopt;
    }
    const size_t open = json.find('{', pos + 1);
    if (open == std::string::npos) {
        return std::nullopt;
    }
    int depth = 0;
    bool in_str = false;
    bool esc = false;
    for (size_t i = open; i < json.size(); ++i) {
        const char c = json[i];
        if (in_str) {
            if (esc) {
                esc = false;
            } else if (c == '\\') {
                esc = true;
            } else if (c == '"') {
                in_str = false;
            }
            continue;
        }
        if (c == '"') {
            in_str = true;
        } else if (c == '{') {
            ++depth;
        } else if (c == '}') {
            --depth;
            if (depth == 0) {
                return json.substr(open, i - open + 1);
            }
        }
    }
    return std::nullopt;
}

std::optional<double> find_json_number(const std::string& json, const std::string& key) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = json.find(needle);
    if (pos == std::string::npos) {
        return std::nullopt;
    }
    pos = json.find(':', pos + needle.size());
    if (pos == std::string::npos) {
        return std::nullopt;
    }
    ++pos;
    while (pos < json.size() &&
           (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\n' || json[pos] == '\r')) {
        ++pos;
    }
    if (pos >= json.size()) {
        return std::nullopt;
    }
    char* end_ptr = nullptr;
    const double val = std::strtod(json.c_str() + pos, &end_ptr);
    if (end_ptr == json.c_str() + pos) {
        return std::nullopt;
    }
    return val;
}

std::optional<std::vector<double>> find_json_number_array(const std::string& json, const std::string& key) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = json.find(needle);
    if (pos == std::string::npos) {
        return std::nullopt;
    }
    pos = json.find(':', pos + needle.size());
    if (pos == std::string::npos) {
        return std::nullopt;
    }
    const size_t open = json.find('[', pos + 1);
    const size_t close = open == std::string::npos ? std::string::npos : json.find(']', open + 1);
    if (open == std::string::npos || close == std::string::npos) {
        return std::nullopt;
    }
    std::vector<double> vals;
    const char* p = json.c_str() + open + 1;
    const char* end = json.c_str() + close;
    while (p < end) {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == ',')) {
            ++p;
        }
        if (p >= end) {
            break;
        }
        char* next = nullptr;
        const double v = std::strtod(p, &next);
        if (next == p) {
            return std::nullopt;
        }
        vals.push_back(v);
        p = next;
    }
    return vals;
}

int count_contiguous_blocks(const Weights& w, std::string_view prefix) {
    std::set<int> ids;
    for (const auto& [k, _] : w.tensors) {
        if (!starts_with(k, prefix)) {
            continue;
        }
        std::string_view rest = std::string_view(k).substr(prefix.size());
        const size_t dot = rest.find('.');
        int idx = -1;
        if (dot != std::string_view::npos && parse_nonneg_int(rest.substr(0, dot), idx)) {
            ids.insert(idx);
        }
    }
    const int n = static_cast<int>(ids.size());
    for (int i = 0; i < n; ++i) {
        if (!ids.contains(i)) {
            throw std::runtime_error("Non-contiguous block index " + std::to_string(i) + " under " +
                                     std::string(prefix));
        }
    }
    return n;
}

void validate_dit_shapes_and_quant(Weights& w, DitConfig& cfg) {
    cfg.num_layers = count_contiguous_blocks(w, "blocks.");
    if (cfg.num_layers <= 0) {
        throw std::runtime_error("Krea 2 DiT weights contain no blocks");
    }
    cfg.num_layerwise_blocks = count_contiguous_blocks(w, "txtfusion.layerwise_blocks.");
    cfg.num_refiner_blocks = count_contiguous_blocks(w, "txtfusion.refiner_blocks.");
    if (cfg.num_layerwise_blocks <= 0 || cfg.num_refiner_blocks <= 0) {
        throw std::runtime_error("Krea 2 DiT weights require txtfusion layerwise and refiner blocks");
    }

    const auto& wq = w.get("blocks.0.attn.wq.weight");
    const auto& wk = w.get("blocks.0.attn.wk.weight");
    const auto& qnorm = w.get("blocks.0.attn.qnorm.scale");
    const auto& mlp_gate = w.get("blocks.0.mlp.gate.weight");
    const auto& first = w.get("first.weight");
    const auto& last = w.get("last.linear.weight");
    const auto& txtmlp1 = w.get("txtmlp.1.weight");
    const auto& tmlp0 = w.get("tmlp.0.weight");

    cfg.hidden_size = wq.shape(1);
    cfg.head_dim = qnorm.shape(0);
    if (cfg.head_dim <= 0 || wq.shape(0) % cfg.head_dim != 0 || wk.shape(0) % cfg.head_dim != 0) {
        throw std::runtime_error("Krea 2 DiT Q/K projection shape incompatible with qnorm head_dim");
    }
    cfg.num_heads = wq.shape(0) / cfg.head_dim;
    cfg.num_kv_heads = wk.shape(0) / cfg.head_dim;
    cfg.ffn_size = mlp_gate.shape(0);
    cfg.text_hidden_size = txtmlp1.shape(1);
    cfg.timestep_embed_dim = tmlp0.shape(1);

    const int patch_area = cfg.patch_h * cfg.patch_w;
    if (first.shape(1) <= 0 || first.shape(1) % patch_area != 0 || last.shape(0) != first.shape(1)) {
        throw std::runtime_error("Krea 2 DiT first/last patch channel dimensions are invalid");
    }
    cfg.latent_channels = first.shape(1) / patch_area;

    const auto& tf_wq = w.get("txtfusion.layerwise_blocks.0.attn.wq.weight");
    const auto& tf_wk = w.get("txtfusion.layerwise_blocks.0.attn.wk.weight");
    const auto& tf_qnorm = w.get("txtfusion.layerwise_blocks.0.attn.qnorm.scale");
    const auto& tf_gate = w.get("txtfusion.layerwise_blocks.0.mlp.gate.weight");
    const auto& tf_proj = w.get("txtfusion.projector.weight");

    cfg.text_fusion_head_dim = tf_qnorm.shape(0);
    if (cfg.text_fusion_head_dim <= 0 || tf_wq.shape(0) % cfg.text_fusion_head_dim != 0 ||
        tf_wk.shape(0) % cfg.text_fusion_head_dim != 0) {
        throw std::runtime_error("Krea 2 TextFusion Q/K shape incompatible with qnorm head_dim");
    }
    cfg.text_fusion_num_heads = tf_wq.shape(0) / cfg.text_fusion_head_dim;
    cfg.text_fusion_num_kv_heads = tf_wk.shape(0) / cfg.text_fusion_head_dim;
    cfg.text_fusion_ffn_size = tf_gate.shape(0);
    cfg.num_taps = tf_proj.shape(1);

    if (cfg.head_dim != cfg.rope_axes_dim[0] + cfg.rope_axes_dim[1] + cfg.rope_axes_dim[2]) {
        const int half = cfg.head_dim / 2;
        const int a0 = (half / 4) * 2;
        const int rem = cfg.head_dim - a0;
        const int a1 = (rem / 4) * 2;
        cfg.rope_axes_dim = {a0, a1, rem - a1};
    }

    vf::image_proj::prepare_convrot_weights(w);
    for (const auto& [name, tensor] : w.tensors) {
        if (!ends_with(name, ".weight")) {
            continue;
        }
        const auto dt = tensor.dtype();
        if (dt != mx::int8 && dt != mx::bfloat16 && dt != mx::float32) {
            throw std::runtime_error("Unsupported Krea 2 weight dtype for " + name);
        }
    }
}

void validate_dit_config_json(const std::filesystem::path& path, DitConfig& cfg) {
    if (!std::filesystem::is_directory(path)) {
        return;
    }
    const std::string json = read_text_file(path / "config.json");
    if (json.empty()) {
        return;
    }
    auto check_int = [&](const char* key, int inferred) {
        if (auto v = find_json_number(json, key); v && static_cast<int>(std::llround(*v)) != inferred) {
            throw std::runtime_error("Krea 2 DiT config.json mismatch for " + std::string(key) +
                                     ": config=" + std::to_string(static_cast<int>(std::llround(*v))) +
                                     " weights=" + std::to_string(inferred));
        }
    };
    const int packed_channels = cfg.latent_channels * cfg.patch_h * cfg.patch_w;
    check_int("num_layers", cfg.num_layers);
    check_int("num_attention_heads", cfg.num_heads);
    check_int("num_key_value_heads", cfg.num_kv_heads);
    check_int("attention_head_dim", cfg.head_dim);
    check_int("in_channels", packed_channels);
    check_int("out_channels", packed_channels);
    if (auto theta = find_json_number(json, "rope_theta")) {
        cfg.rope_theta = *theta;
    }
    if (auto axes = find_json_number_array(json, "axes_dims_rope"); axes && axes->size() == 3) {
        cfg.rope_axes_dim = {
            static_cast<int>(std::llround((*axes)[0])),
            static_cast<int>(std::llround((*axes)[1])),
            static_cast<int>(std::llround((*axes)[2])),
        };
        if (cfg.rope_axes_dim[0] + cfg.rope_axes_dim[1] + cfg.rope_axes_dim[2] != cfg.head_dim) {
            throw std::runtime_error("Krea 2 DiT config.json axes_dims_rope sum != head_dim");
        }
    }
}

Array silu(const Array& x) {
    return x * mx::sigmoid(x);
}

std::span<const vf::image_proj::LoraBypass> find_loras(const LoraBypassMap* map, const std::string& prefix) {
    if (!map) {
        return {};
    }
    auto it = map->find(prefix);
    if (it == map->end()) {
        return {};
    }
    return it->second;
}

Array linear_typed_shared(const Array& x,
                          const vf::image_proj::RotatedQuantActivation* shared_qx,
                          const Weights& w,
                          const std::string& prefix,
                          const LoraBypassMap* loras) {
    const auto bypass = find_loras(loras, prefix);
    if (vf::image_proj::is_int8_convrot_layer(w, prefix)) {
        return vf::image_proj::linear_auto_shared(x, shared_qx, w, prefix, bypass);
    }
    const auto& wt = w.get(prefix + ".weight");
    const Array wt_typed = wt.dtype() == x.dtype() ? wt : mx::astype(wt, x.dtype());
    Array y = mx::matmul(x, mx::transpose(wt_typed));
    if (w.has(prefix + ".bias")) {
        const auto& b = w.get(prefix + ".bias");
        const Array b_typed = b.dtype() == x.dtype() ? b : mx::astype(b, x.dtype());
        y = y + b_typed;
    }
    if (!bypass.empty()) {
        const Array x32 = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
        Array acc = y.dtype() == mx::float32 ? y : mx::astype(y, mx::float32);
        for (const auto& l : bypass) {
            const Array d32 = l.down.dtype() == mx::float32 ? l.down : mx::astype(l.down, mx::float32);
            const Array u32 = l.up.dtype() == mx::float32 ? l.up : mx::astype(l.up, mx::float32);
            acc = acc + Array(l.coeff, mx::float32) *
                            mx::matmul(mx::matmul(x32, mx::transpose(d32)), mx::transpose(u32));
        }
        y = acc.dtype() == x.dtype() ? acc : mx::astype(acc, x.dtype());
    }
    return y;
}

Array linear_typed(const Array& x, const Weights& w, const std::string& prefix,
                   const LoraBypassMap* loras) {
    return linear_typed_shared(x, nullptr, w, prefix, loras);
}

Array run_fusion_block(const Weights& w,
                       Array x,
                       const std::string& blk,
                       int num_heads,
                       int num_kv_heads,
                       int head_dim,
                       float norm_eps,
                       const LoraBypassMap* loras) {
    const int batch = x.shape(0);
    const int seq = x.shape(1);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const auto pack = [](const Array& a) {
        return mx::transpose(a, {0, 2, 1, 3});
    };

    // 1. Bidirectional GQA attention with sigmoid output gate (no RoPE, no mask)
    {
        const auto h = zero_center_rms_norm(x, w.get(blk + ".prenorm.scale"), norm_eps);
        const std::string qk = blk + ".attn.wq";
        const std::string kk = blk + ".attn.wk";
        const std::string vk = blk + ".attn.wv";
        const std::string gk = blk + ".attn.gate";
        std::optional<vf::image_proj::RotatedQuantActivation> qh;
        if (vf::image_proj::is_int8_convrot_layer(w, qk) ||
            vf::image_proj::is_int8_convrot_layer(w, kk) ||
            vf::image_proj::is_int8_convrot_layer(w, vk) ||
            vf::image_proj::is_int8_convrot_layer(w, gk)) {
            qh.emplace(vf::image_proj::rotate_quantize_h256(h));
        }
        const auto* shared = qh ? &*qh : nullptr;
        auto q = mx::reshape(linear_typed_shared(h, shared, w, qk, loras),
                             {batch, seq, num_heads, head_dim});
        auto k = mx::reshape(linear_typed_shared(h, shared, w, kk, loras),
                             {batch, seq, num_kv_heads, head_dim});
        const auto v = mx::reshape(linear_typed_shared(h, shared, w, vk, loras),
                                   {batch, seq, num_kv_heads, head_dim});
        const auto gate = mx::sigmoid(linear_typed_shared(h, shared, w, gk, loras));

        q = zero_center_rms_norm(q, w.get(blk + ".attn.qnorm.scale"), norm_eps);
        k = zero_center_rms_norm(k, w.get(blk + ".attn.knorm.scale"), norm_eps);

        const auto attn = mx::fast::scaled_dot_product_attention(
            pack(q), pack(k), pack(v), attn_scale, -1, "", std::nullopt, std::nullopt);
        const auto attn_flat = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}),
                                           {batch, seq, num_heads * head_dim});
        x = x + linear_typed(attn_flat * gate, w, blk + ".attn.wo", loras);
    }

    // 2. SwiGLU FFN
    {
        const auto u = zero_center_rms_norm(x, w.get(blk + ".postnorm.scale"), norm_eps);
        const std::string fg = blk + ".mlp.gate";
        const std::string fu = blk + ".mlp.up";
        std::optional<vf::image_proj::RotatedQuantActivation> qh;
        if (vf::image_proj::is_int8_convrot_layer(w, fg) ||
            vf::image_proj::is_int8_convrot_layer(w, fu)) {
            qh.emplace(vf::image_proj::rotate_quantize_h256(u));
        }
        const auto* shared = qh ? &*qh : nullptr;
        const auto g = silu(linear_typed_shared(u, shared, w, fg, loras));
        const auto up = linear_typed_shared(u, shared, w, fu, loras);
        x = x + linear_typed(g * up, w, blk + ".mlp.down", loras);
    }
    return x;
}

struct TimestepMod {
    Array temb;     // [1, D] float32 (used directly by final_layer)
    Array temb_mod; // [1, 6 * D] float32 (used by transformer blocks)

    TimestepMod() : temb(0.0f), temb_mod(0.0f) {}
};

TimestepMod compute_timestep_mod_fp32(const Weights& w,
                                      float sigma,
                                      const DitConfig& cfg,
                                      const LoraBypassMap* loras) {
    const Array ts = timestep_sinusoidal_cos_sin(sigma, cfg.timestep_embed_dim);
    TimestepMod out;
    const auto t1 = gelu_tanh(linear_typed(ts, w, "tmlp.0", loras));
    out.temb = linear_typed(t1, w, "tmlp.2", loras);
    out.temb_mod = linear_typed(gelu_tanh(out.temb), w, "tproj.1", loras);
    return out;
}

Array dit_forward_with_mod(const Weights& w,
                           const Array& latent_nchw,
                           const Array& txt_cond,
                           const Rope3DTable& rope,
                           const TimestepMod& tm,
                           const DitConfig& cfg,
                           const LoraBypassMap* loras) {
    if (latent_nchw.ndim() != 4 || latent_nchw.shape(0) != 1 ||
        latent_nchw.shape(1) != cfg.latent_channels) {
        throw std::runtime_error("Krea 2 DiT expected latent [1, C, H_lat, W_lat]");
    }
    if (txt_cond.ndim() != 2 || txt_cond.shape(1) != cfg.hidden_size) {
        throw std::runtime_error("Krea 2 DiT expected txt_cond [L_txt, hidden_size]");
    }

    const int lat_h = latent_nchw.shape(2);
    const int lat_w = latent_nchw.shape(3);
    const int d = cfg.hidden_size;
    const int hq = cfg.num_heads;
    const int hkv = cfg.num_kv_heads;
    const int dh = cfg.head_dim;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(dh));

    const auto trunk_dtype = vf::image_proj::infer_activation_dtype(w.get("blocks.0.attn.wq.weight"));
    const auto patches = patchify_symmetric(latent_nchw, cfg.patch_h, cfg.patch_w);
    const auto patches_typed = patches.dtype() == trunk_dtype ? patches : mx::astype(patches, trunk_dtype);
    const auto img_tokens = linear_typed(patches_typed, w, "first", loras);
    const auto txt_typed = txt_cond.dtype() == trunk_dtype ? txt_cond : mx::astype(txt_cond, trunk_dtype);

    const int l_txt = txt_typed.shape(0);
    const int l_img = img_tokens.shape(0);
    const int seq = l_txt + l_img;
    if (rope.cos.shape(0) != l_img) {
        throw std::runtime_error("Krea 2 RoPE table length does not match image token count");
    }

    // Joint single-stream sequence: [txt_tokens, img_tokens]
    Array x = mx::concatenate({txt_typed, img_tokens}, 0);
    const Array temb_mod_6d = mx::reshape(tm.temb_mod, {6, d});
    const auto pack = [](const Array& a) {
        return mx::transpose(mx::expand_dims(a, 0), {0, 2, 1, 3});
    };

    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string blk = "blocks." + std::to_string(i);
        const auto& mod_lin_raw = w.get(blk + ".mod.lin");
        const auto mod_lin_f32 = mx::reshape(
            mod_lin_raw.dtype() == mx::float32 ? mod_lin_raw : mx::astype(mod_lin_raw, mx::float32),
            {6, d});
        const auto mod = temb_mod_6d + mod_lin_f32;

        const auto scale1 = mx::slice(mod, {0, 0}, {1, d});
        const auto shift1 = mx::slice(mod, {1, 0}, {2, d});
        const auto gate1 = mx::slice(mod, {2, 0}, {3, d});
        const auto scale2 = mx::slice(mod, {3, 0}, {4, d});
        const auto shift2 = mx::slice(mod, {4, 0}, {5, d});
        const auto gate2 = mx::slice(mod, {5, 0}, {6, d});

        // 1. Attention with zero-center FP32 RMSNorm, 4:1 GQA, 3D RoPE on image tokens, and sigmoid gate
        {
            const auto x_f32 = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
            const auto& norm_scale1 = w.get(blk + ".prenorm.scale");
            const auto norm_weight1 = Array(1.0f, mx::float32) + mx::astype(norm_scale1, mx::float32);
            const auto norm1 = mx::fast::rms_norm(x_f32, norm_weight1, cfg.norm_eps);
            const auto gain1 = Array(1.0f, mx::float32) + scale1;
            const auto h1_f32 = gain1 * norm1 + shift1;
            const auto h1 = h1_f32.dtype() == trunk_dtype ? h1_f32 : mx::astype(h1_f32, trunk_dtype);

            const std::string wqk = blk + ".attn.wq";
            const std::string wkk = blk + ".attn.wk";
            const std::string wvk = blk + ".attn.wv";
            const std::string wgk = blk + ".attn.gate";
            std::optional<vf::image_proj::RotatedQuantActivation> qh;
            if (vf::image_proj::is_int8_convrot_layer(w, wqk) ||
                vf::image_proj::is_int8_convrot_layer(w, wkk) ||
                vf::image_proj::is_int8_convrot_layer(w, wvk) ||
                vf::image_proj::is_int8_convrot_layer(w, wgk)) {
                qh.emplace(vf::image_proj::rms_modulate_rotate_quantize_h256(
                    x, norm_weight1, gain1, shift1, cfg.norm_eps, h1));
            }
            const auto* shared = qh ? &*qh : nullptr;
            auto q = mx::reshape(linear_typed_shared(h1, shared, w, wqk, loras), {seq, hq, dh});
            auto k = mx::reshape(linear_typed_shared(h1, shared, w, wkk, loras), {seq, hkv, dh});
            const auto v = mx::reshape(linear_typed_shared(h1, shared, w, wvk, loras), {seq, hkv, dh});
            const auto sig_gate = mx::sigmoid(linear_typed_shared(h1, shared, w, wgk, loras));

            q = zero_center_rms_norm(q, w.get(blk + ".attn.qnorm.scale"), cfg.norm_eps);
            k = zero_center_rms_norm(k, w.get(blk + ".attn.knorm.scale"), cfg.norm_eps);

            // Text positions are (0, 0, 0) so RoPE is identity on [0, l_txt).
            const auto q_txt = mx::slice(q, {0, 0, 0}, {l_txt, hq, dh});
            const auto q_img = apply_3d_interleaved_rope_fp32(
                mx::slice(q, {l_txt, 0, 0}, {seq, hq, dh}), rope);
            q = mx::concatenate({q_txt, q_img}, 0);

            const auto k_txt = mx::slice(k, {0, 0, 0}, {l_txt, hkv, dh});
            const auto k_img = apply_3d_interleaved_rope_fp32(
                mx::slice(k, {l_txt, 0, 0}, {seq, hkv, dh}), rope);
            k = mx::concatenate({k_txt, k_img}, 0);

            const auto attn = mx::fast::scaled_dot_product_attention(
                pack(q), pack(k), pack(v), attn_scale, -1, "", std::nullopt, std::nullopt);
            const auto attn_flat = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {seq, hq * dh});
            const auto wo_out = linear_typed(attn_flat * sig_gate, w, blk + ".attn.wo", loras);
            const auto wo_f32 = wo_out.dtype() == mx::float32 ? wo_out : mx::astype(wo_out, mx::float32);
            const auto gated_f32 = gate1 * wo_f32;
            x = x + (gated_f32.dtype() == trunk_dtype ? gated_f32 : mx::astype(gated_f32, trunk_dtype));
        }

        // 2. SwiGLU FFN
        {
            const auto x_f32 = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
            const auto& norm_scale2 = w.get(blk + ".postnorm.scale");
            const auto norm_weight2 = Array(1.0f, mx::float32) + mx::astype(norm_scale2, mx::float32);
            const auto norm2 = mx::fast::rms_norm(x_f32, norm_weight2, cfg.norm_eps);
            const auto gain2 = Array(1.0f, mx::float32) + scale2;
            const auto h2_f32 = gain2 * norm2 + shift2;
            const auto h2 = h2_f32.dtype() == trunk_dtype ? h2_f32 : mx::astype(h2_f32, trunk_dtype);

            const std::string fgk = blk + ".mlp.gate";
            const std::string fuk = blk + ".mlp.up";
            std::optional<vf::image_proj::RotatedQuantActivation> qh;
            if (vf::image_proj::is_int8_convrot_layer(w, fgk) ||
                vf::image_proj::is_int8_convrot_layer(w, fuk)) {
                qh.emplace(vf::image_proj::rms_modulate_rotate_quantize_h256(
                    x, norm_weight2, gain2, shift2, cfg.norm_eps, h2));
            }
            const auto* shared = qh ? &*qh : nullptr;
            const auto g = silu(linear_typed_shared(h2, shared, w, fgk, loras));
            const auto up = linear_typed_shared(h2, shared, w, fuk, loras);
            const auto ff_out = linear_typed(g * up, w, blk + ".mlp.down", loras);
            const auto ff_f32 = ff_out.dtype() == mx::float32 ? ff_out : mx::astype(ff_out, mx::float32);
            const auto gated_f32 = gate2 * ff_f32;
            x = x + (gated_f32.dtype() == trunk_dtype ? gated_f32 : mx::astype(gated_f32, trunk_dtype));
        }

        if ((i + 1) % 4 == 0 && (i + 1) < cfg.num_layers) {
            mx::async_eval(x);
        }
    }

    // Final layer uses raw temb (not temb_mod) + last.modulation.lin -> (scale, shift).
    const auto x_img = mx::slice(x, {l_txt, 0}, {seq, d});
    const auto& last_mod_raw = w.get("last.modulation.lin");
    const auto last_mod_f32 = mx::reshape(
        last_mod_raw.dtype() == mx::float32 ? last_mod_raw : mx::astype(last_mod_raw, mx::float32),
        {2, d});
    const auto final_mod = tm.temb + last_mod_f32;
    const auto scale_f = mx::slice(final_mod, {0, 0}, {1, d});
    const auto shift_f = mx::slice(final_mod, {1, 0}, {2, d});

    const auto x_img_f32 = x_img.dtype() == mx::float32 ? x_img : mx::astype(x_img, mx::float32);
    const auto norm_f = zero_center_rms_norm(x_img_f32, w.get("last.norm.scale"), cfg.norm_eps);
    const auto h_final_f32 = (Array(1.0f, mx::float32) + scale_f) * norm_f + shift_f;
    const auto h_final = h_final_f32.dtype() == trunk_dtype ? h_final_f32 : mx::astype(h_final_f32, trunk_dtype);
    const auto out_tokens = linear_typed(h_final, w, "last.linear", loras);
    const auto out_f32 = out_tokens.dtype() == mx::float32 ? out_tokens : mx::astype(out_tokens, mx::float32);
    return unpatchify_symmetric(out_f32, cfg.latent_channels, lat_h, lat_w, cfg.patch_h, cfg.patch_w);
}

template <class T>
using CFObject = std::unique_ptr<std::remove_pointer_t<T>, decltype(&CFRelease)>;

void write_png_rgb8(const std::string& path, const Array& rgb8_hwc) {
    const int h = rgb8_hwc.shape(0);
    const int w = rgb8_hwc.shape(1);
    const auto u8 = mx::contiguous(rgb8_hwc.dtype() == mx::uint8 ? rgb8_hwc : mx::astype(rgb8_hwc, mx::uint8));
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
        if (it == tensors.end()) {
            it = tensors.find("initial_noise");
        }
        if (it == tensors.end() && tensors.size() == 1) {
            it = tensors.begin();
        }
        if (it == tensors.end()) {
            throw std::runtime_error("Noise safetensors file lacks a 'noise' tensor");
        }
        auto arr = it->second.dtype() == mx::float32 ? it->second : mx::astype(it->second, mx::float32);
        if (arr.ndim() == 5 && arr.shape(2) == 1) {
            arr = mx::squeeze(arr, 2);
        }
        if (arr.shape() != expected) {
            throw std::runtime_error("Noise tensor shape does not match [1, 16, height/8, width/8]");
        }
        return arr;
    }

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

vf::image_vae16::Qwen16VaeConfig build_krea2_vae_config(const std::filesystem::path& vae_path,
                                                       uint32_t width,
                                                       uint32_t height) {
    vf::image_vae16::Qwen16VaeConfig vcfg{};
    const int64_t pixel_count = static_cast<int64_t>(width) * static_cast<int64_t>(height);
    vcfg.tile_size = (pixel_count <= 1024LL * 1024LL) ? 0 : 256;
    vcfg.tile_overlap = 64;
    vcfg.latents_mean = {
        -0.7571f, -0.7089f, -0.9113f, 0.1075f,
        -0.1745f,  0.9653f, -0.1517f, 1.5508f,
         0.4134f, -0.0715f,  0.5517f, -0.3632f,
        -0.1922f, -0.9497f,  0.2503f, -0.2921f,
    };
    vcfg.latents_std = {
        2.8184f, 1.4541f, 2.3275f, 2.6558f,
        1.2196f, 1.7708f, 2.6052f, 2.0743f,
        3.2687f, 2.1526f, 2.8652f, 1.5579f,
        1.6382f, 1.1253f, 2.8251f, 1.9160f,
    };
    if (std::filesystem::is_directory(vae_path)) {
        const std::string json = read_text_file(vae_path / "config.json");
        if (!json.empty()) {
            if (auto mean = find_json_number_array(json, "latents_mean"); mean && mean->size() == 16) {
                for (size_t i = 0; i < 16; ++i) {
                    vcfg.latents_mean[i] = static_cast<float>((*mean)[i]);
                }
            }
            if (auto stdv = find_json_number_array(json, "latents_std"); stdv && stdv->size() == 16) {
                for (size_t i = 0; i < 16; ++i) {
                    vcfg.latents_std[i] = static_cast<float>((*stdv)[i]);
                }
            }
        }
    }
    return vcfg;
}

void write_error(char* error, size_t capacity, const char* msg) {
    if (error && capacity > 0) {
        std::snprintf(error, capacity, "%s", msg ? msg : "Unknown Krea 2 error");
    }
}

int count_quantized_text_layers(const Weights& w, int num_layers) {
    std::string root;
    for (const char* candidate :
         {"model.language_model.", "language_model.model.", "language_model.", "model.", ""}) {
        if (w.has(std::string(candidate) + "embed_tokens.weight")) {
            root = candidate;
            break;
        }
    }
    int count = 0;
    for (int i = 0; i < num_layers; ++i) {
        const std::string l = root + "layers." + std::to_string(i);
        if (vf::image_proj::is_int8_convrot_layer(w, l + ".self_attn.q_proj") ||
            vf::image_proj::is_int8_convrot_layer(w, l + ".self_attn.k_proj") ||
            vf::image_proj::is_int8_convrot_layer(w, l + ".self_attn.v_proj") ||
            vf::image_proj::is_int8_convrot_layer(w, l + ".self_attn.o_proj") ||
            vf::image_proj::is_int8_convrot_layer(w, l + ".mlp.gate_proj") ||
            vf::image_proj::is_int8_convrot_layer(w, l + ".mlp.up_proj") ||
            vf::image_proj::is_int8_convrot_layer(w, l + ".mlp.down_proj")) {
            ++count;
        }
    }
    return count;
}

int count_quantized_dit_layers(const Weights& w, int num_layers) {
    int count = 0;
    for (int i = 0; i < num_layers; ++i) {
        const std::string b = "blocks." + std::to_string(i);
        if (vf::image_proj::is_int8_convrot_layer(w, b + ".attn.wq") ||
            vf::image_proj::is_int8_convrot_layer(w, b + ".attn.wk") ||
            vf::image_proj::is_int8_convrot_layer(w, b + ".attn.wv") ||
            vf::image_proj::is_int8_convrot_layer(w, b + ".attn.gate") ||
            vf::image_proj::is_int8_convrot_layer(w, b + ".attn.wo") ||
            vf::image_proj::is_int8_convrot_layer(w, b + ".mlp.gate") ||
            vf::image_proj::is_int8_convrot_layer(w, b + ".mlp.up") ||
            vf::image_proj::is_int8_convrot_layer(w, b + ".mlp.down")) {
            ++count;
        }
    }
    return count;
}

} // namespace

vf::image_text::Qwen3TextConfig krea2_qwen3vl_config(const std::filesystem::path& text_encoder_path) {
    vf::image_text::Qwen3TextConfig cfg{
        .num_layers = 35,
        .hidden_size = 2560,
        .num_heads = 32,
        .num_kv_heads = 8,
        .head_dim = 128,
        .ffn_size = 9728,
        .rms_eps = 1e-6f,
        .rope_theta = 5000000.0f,
        .mrope_section = {24, 20, 20},
        .apply_final_norm = false,
    };
    if (text_encoder_path.empty() || !std::filesystem::is_directory(text_encoder_path)) {
        return cfg;
    }
    const std::string raw_json = read_text_file(text_encoder_path / "config.json");
    if (raw_json.empty()) {
        return cfg;
    }
    const std::string json = extract_json_object(raw_json, "text_config").value_or(raw_json);
    if (auto v = find_json_number(json, "num_hidden_layers")) {
        const int total_layers = static_cast<int>(std::llround(*v));
        if (total_layers < cfg.num_layers) {
            throw std::runtime_error("Qwen3-VL text_encoder config.json has fewer than 35 layers");
        }
    }
    if (auto v = find_json_number(json, "hidden_size")) {
        cfg.hidden_size = static_cast<int>(std::llround(*v));
    }
    if (auto v = find_json_number(json, "intermediate_size")) {
        cfg.ffn_size = static_cast<int>(std::llround(*v));
    }
    if (auto v = find_json_number(json, "num_attention_heads")) {
        cfg.num_heads = static_cast<int>(std::llround(*v));
    }
    if (auto v = find_json_number(json, "num_key_value_heads")) {
        cfg.num_kv_heads = static_cast<int>(std::llround(*v));
    }
    if (auto v = find_json_number(json, "head_dim")) {
        cfg.head_dim = static_cast<int>(std::llround(*v));
    }
    if (auto v = find_json_number(json, "rms_norm_eps")) {
        cfg.rms_eps = static_cast<float>(*v);
    }
    if (auto v = find_json_number(json, "rope_theta")) {
        cfg.rope_theta = static_cast<float>(*v);
    }
    if (auto sec = find_json_number_array(json, "mrope_section"); sec && sec->size() == 3) {
        cfg.mrope_section = {
            static_cast<int>(std::llround((*sec)[0])),
            static_cast<int>(std::llround((*sec)[1])),
            static_cast<int>(std::llround((*sec)[2])),
        };
    }
    return cfg;
}

void normalize_krea2_tensors(const std::unordered_map<std::string, Array>& raw_tensors,
                             Weights& dit_out,
                             DitConfig* cfg_out) {
    dit_out.tensors.clear();
    dit_out.validated_convrot_prefixes.clear();
    for (const auto& [raw_key, tensor] : raw_tensors) {
        std::string mapped = canonicalize_dit_key(raw_key);
        if (mapped.empty()) {
            throw std::runtime_error("Unknown Krea 2 DiT tensor key: " + raw_key);
        }
        Array val = tensor;
        if (!ends_with(mapped, ".comfy_quant") && !ends_with(mapped, ".weight_scale")) {
            val = ingest_tensor(std::move(val));
        }
        if (!dit_out.tensors.emplace(std::move(mapped), std::move(val)).second) {
            throw std::runtime_error("Duplicate canonical Krea 2 DiT tensor for key: " + raw_key);
        }
    }
    DitConfig tmp{};
    DitConfig& target_cfg = cfg_out ? *cfg_out : tmp;
    validate_dit_shapes_and_quant(dit_out, target_cfg);
}

Weights load_krea2_dit_weights(const std::filesystem::path& path, DitConfig& cfg) {
    const auto raw = load_raw_safetensors(path);
    Weights dit;
    normalize_krea2_tensors(raw, dit, &cfg);
    validate_dit_config_json(path, cfg);
    return dit;
}

void apply_lora_tensors(Weights& weights,
                        const std::unordered_map<std::string, Array>& lora_tensors,
                        float scale,
                        LoraBypassMap* bypass_out) {
    struct LoraEntry {
        std::optional<Array> down;
        std::optional<Array> up;
        std::optional<float> alpha;
        std::optional<Array> diff_b;
    };
    std::unordered_map<std::string, LoraEntry> entries;

    for (const auto& [raw_key, tensor] : lora_tensors) {
        if (raw_key.find(".lokr_") != std::string::npos || starts_with(raw_key, "lycoris_")) {
            throw std::runtime_error("Unsupported LyCORIS/LoKr tensor in Krea 2 LoRA: " + raw_key);
        }

        const std::string_view k = strip_known_prefix(raw_key);
        std::string_view target;
        int role = 0; // 1 = down/A, 2 = up/B, 3 = alpha, 4 = diff_b
        if (ends_with(k, ".lora_A.weight")) {
            target = k.substr(0, k.size() - 14);
            role = 1;
        } else if (ends_with(k, ".lora_down.weight")) {
            target = k.substr(0, k.size() - 17);
            role = 1;
        } else if (ends_with(k, ".lora.down.weight")) {
            target = k.substr(0, k.size() - 17);
            role = 1;
        } else if (ends_with(k, ".lora_B.weight")) {
            target = k.substr(0, k.size() - 14);
            role = 2;
        } else if (ends_with(k, ".lora_up.weight")) {
            target = k.substr(0, k.size() - 15);
            role = 2;
        } else if (ends_with(k, ".lora.up.weight")) {
            target = k.substr(0, k.size() - 15);
            role = 2;
        } else if (ends_with(k, ".alpha")) {
            target = k.substr(0, k.size() - 6);
            role = 3;
        } else if (ends_with(k, ".diff_b")) {
            target = k.substr(0, k.size() - 7);
            role = 4;
        } else {
            throw std::runtime_error("Unknown Krea 2 LoRA tensor key: " + raw_key);
        }

        const std::string canonical = canonicalize_linear_prefix(target);
        if (canonical.empty()) {
            throw std::runtime_error("Unknown Krea 2 LoRA target key: " + raw_key);
        }

        auto& entry = entries[canonical];
        if (role == 1) {
            entry.down = tensor;
        } else if (role == 2) {
            entry.up = tensor;
        } else if (role == 3) {
            auto a_f32 = tensor.dtype() == mx::float32 ? tensor : mx::astype(tensor, mx::float32);
            mx::eval(a_f32);
            entry.alpha = a_f32.item<float>();
        } else {
            entry.diff_b = tensor;
        }
    }

    for (const auto& [prefix, entry] : entries) {
        if (entry.down.has_value() != entry.up.has_value()) {
            throw std::runtime_error("Incomplete Krea 2 LoRA pair for " + prefix);
        }
        const std::string wkey = prefix + ".weight";
        if (!weights.has(wkey)) {
            throw std::runtime_error("Krea 2 LoRA target missing from base weights: " + wkey);
        }
        const Array& base = weights.get(wkey);

        if (entry.down.has_value()) {
            const Array down = *entry.down;
            const Array up = *entry.up;
            if (down.ndim() != 2 || up.ndim() != 2 || down.shape(0) <= 0 ||
                down.shape(0) != up.shape(1) || up.shape(0) != base.shape(0) ||
                down.shape(1) != base.shape(1)) {
                throw std::runtime_error("Krea 2 LoRA shape mismatch for " + prefix);
            }
            const int rank = down.shape(0);
            const float alpha = entry.alpha.value_or(static_cast<float>(rank));
            const float coeff = scale * (alpha / static_cast<float>(rank));

            if (vf::image_proj::is_int8_convrot_layer(weights, prefix)) {
                if (!bypass_out) {
                    throw std::runtime_error("Krea 2 int8_convrot LoRA requires LoraBypassMap: " + prefix);
                }
                (*bypass_out)[prefix].emplace_back(down, up, coeff);
            } else {
                const auto down32 = down.dtype() == mx::float32 ? down : mx::astype(down, mx::float32);
                const auto up32 = up.dtype() == mx::float32 ? up : mx::astype(up, mx::float32);
                const auto delta = Array(coeff, mx::float32) * mx::matmul(up32, down32);
                const auto base32 = base.dtype() == mx::float32 ? base : mx::astype(base, mx::float32);
                auto merged = base32 + delta;
                if (merged.dtype() != base.dtype()) {
                    merged = mx::astype(merged, base.dtype());
                }
                mx::eval(merged);
                weights.tensors.insert_or_assign(wkey, std::move(merged));
            }
        }

        if (entry.diff_b.has_value()) {
            const Array& db = *entry.diff_b;
            if (db.ndim() != 1 || db.shape(0) != base.shape(0)) {
                throw std::runtime_error("Krea 2 LoRA diff_b shape mismatch for " + prefix);
            }
            const auto db32 = db.dtype() == mx::float32 ? db : mx::astype(db, mx::float32);
            const auto scaled_db = Array(scale, mx::float32) * db32;
            const std::string bkey = prefix + ".bias";
            if (weights.has(bkey)) {
                const Array& base_b = weights.get(bkey);
                const auto base_b32 = base_b.dtype() == mx::float32 ? base_b : mx::astype(base_b, mx::float32);
                auto merged_b = base_b32 + scaled_db;
                if (merged_b.dtype() != base_b.dtype()) {
                    merged_b = mx::astype(merged_b, base_b.dtype());
                }
                mx::eval(merged_b);
                weights.tensors.insert_or_assign(bkey, std::move(merged_b));
            } else {
                const mx::Dtype target_dt = vf::image_proj::infer_activation_dtype(base);
                auto merged_b = scaled_db.dtype() == target_dt ? scaled_db : mx::astype(scaled_db, target_dt);
                mx::eval(merged_b);
                weights.tensors.insert_or_assign(bkey, std::move(merged_b));
            }
        }
    }
    mx::clear_cache();
}

void apply_lora_file(Weights& weights,
                     const std::filesystem::path& path,
                     float scale,
                     LoraBypassMap* bypass_out) {
    auto [tensors, metadata] = mx::load_safetensors(path.string());
    (void)metadata;
    apply_lora_tensors(weights, tensors, scale, bypass_out);
}

Array zero_center_rms_norm(const Array& x, const Array& weight, float eps) {
    const auto x32 = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
    const auto w32 = weight.dtype() == mx::float32 ? weight : mx::astype(weight, mx::float32);
    const auto y32 = mx::fast::rms_norm(x32, Array(1.0f, mx::float32) + w32, eps);
    return x.dtype() == mx::float32 ? y32 : mx::astype(y32, x.dtype());
}

Array gelu_tanh(const Array& x) {
    static const auto compiled = mx::compile(+[](const std::vector<Array>& inputs) {
        const auto& x = inputs[0];
        const auto x32 = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
        const auto t = mx::clip(x32, Array(-10.0f, mx::float32), Array(10.0f, mx::float32));
        const auto inner = Array(0.7978845608028654f, mx::float32) *
                           (t + Array(0.044715f, mx::float32) * t * t * t);
        const auto y32 = Array(0.5f, mx::float32) * x32 * (Array(1.0f, mx::float32) + mx::tanh(inner));
        return std::vector<Array>{x.dtype() == mx::float32 ? y32 : mx::astype(y32, x.dtype())};
    });
    return compiled({x})[0];
}

Array patchify_symmetric(const Array& latent_nchw, int patch_h, int patch_w) {
    const int c = latent_nchw.shape(1);
    const int lat_h = latent_nchw.shape(2);
    const int lat_w = latent_nchw.shape(3);
    if (lat_h % patch_h != 0 || lat_w % patch_w != 0) {
        throw std::runtime_error("Latent spatial dimensions must be divisible by patch size");
    }
    const int hp = lat_h / patch_h;
    const int wp = lat_w / patch_w;
    auto x = mx::reshape(latent_nchw, {c, hp, patch_h, wp, patch_w});
    x = mx::transpose(x, {1, 3, 0, 2, 4});
    return mx::reshape(x, {hp * wp, c * patch_h * patch_w});
}

Array unpatchify_symmetric(const Array& tokens, int c, int lat_h, int lat_w,
                           int patch_h, int patch_w) {
    if (lat_h % patch_h != 0 || lat_w % patch_w != 0) {
        throw std::runtime_error("Latent spatial dimensions must be divisible by patch size");
    }
    const int hp = lat_h / patch_h;
    const int wp = lat_w / patch_w;
    auto x = mx::reshape(tokens, {hp, wp, c, patch_h, patch_w});
    x = mx::transpose(x, {2, 0, 3, 1, 4});
    return mx::reshape(x, {1, c, lat_h, lat_w});
}

Rope3DTable build_3d_interleaved_rope(int hp, int wp, const DitConfig& cfg) {
    const int d0 = cfg.rope_axes_dim[0];
    const int d1 = cfg.rope_axes_dim[1];
    const int d2 = cfg.rope_axes_dim[2];
    if (d0 <= 0 || d1 <= 0 || d2 <= 0 || d0 % 2 != 0 || d1 % 2 != 0 || d2 % 2 != 0 ||
        d0 + d1 + d2 != cfg.head_dim) {
        throw std::runtime_error("Invalid Krea 2 rope_axes_dim for head_dim");
    }
    const int h0 = d0 / 2;
    const int h1 = d1 / 2;
    const int h2 = d2 / 2;
    const int half_dim = h0 + h1 + h2;

    std::vector<double> omega_h(static_cast<size_t>(h1));
    for (int m = 0; m < h1; ++m) {
        omega_h[static_cast<size_t>(m)] =
            1.0 / std::pow(cfg.rope_theta, static_cast<double>(2 * m) / static_cast<double>(d1));
    }
    std::vector<double> omega_w(static_cast<size_t>(h2));
    for (int m = 0; m < h2; ++m) {
        omega_w[static_cast<size_t>(m)] =
            1.0 / std::pow(cfg.rope_theta, static_cast<double>(2 * m) / static_cast<double>(d2));
    }

    const int l_img = hp * wp;
    std::vector<float> cos_buf(static_cast<size_t>(l_img * half_dim), 1.0f);
    std::vector<float> sin_buf(static_cast<size_t>(l_img * half_dim), 0.0f);
    for (int ph = 0; ph < hp; ++ph) {
        for (int pw = 0; pw < wp; ++pw) {
            const size_t row = static_cast<size_t>((ph * wp + pw) * half_dim);
            // Axis 0 (position = 0) stays cos=1.0f, sin=0.0f.
            for (int m = 0; m < h1; ++m) {
                const double angle = static_cast<double>(ph) * omega_h[static_cast<size_t>(m)];
                cos_buf[row + static_cast<size_t>(h0 + m)] = static_cast<float>(std::cos(angle));
                sin_buf[row + static_cast<size_t>(h0 + m)] = static_cast<float>(std::sin(angle));
            }
            for (int m = 0; m < h2; ++m) {
                const double angle = static_cast<double>(pw) * omega_w[static_cast<size_t>(m)];
                cos_buf[row + static_cast<size_t>(h0 + h1 + m)] = static_cast<float>(std::cos(angle));
                sin_buf[row + static_cast<size_t>(h0 + h1 + m)] = static_cast<float>(std::sin(angle));
            }
        }
    }

    Rope3DTable table;
    table.half_dim = half_dim;
    table.cos = Array(cos_buf.data(), {l_img, 1, half_dim}, mx::float32);
    table.sin = Array(sin_buf.data(), {l_img, 1, half_dim}, mx::float32);
    return table;
}

Array apply_3d_interleaved_rope_fp32(const Array& x, const Rope3DTable& rope) {
    const int rows = x.shape(0);
    const int heads = x.shape(1);
    const int dh = x.shape(2);
    const int half = dh / 2;
    if (dh % 2 != 0 || half != rope.half_dim || rows != rope.cos.shape(0)) {
        throw std::runtime_error("Interleaved 3D RoPE shape mismatch");
    }
    const auto x32 = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
    const auto pairs = mx::reshape(x32, {rows, heads, half, 2});
    const auto x_even = mx::squeeze(mx::slice(pairs, {0, 0, 0, 0}, {rows, heads, half, 1}), -1);
    const auto x_odd = mx::squeeze(mx::slice(pairs, {0, 0, 0, 1}, {rows, heads, half, 2}), -1);
    static const auto rotate = mx::compile(+[](const std::vector<Array>& inputs) {
        const auto& a = inputs[0];
        const auto& b = inputs[1];
        const auto& cos = inputs[2];
        const auto& sin = inputs[3];
        return std::vector<Array>{a * cos - b * sin, b * cos + a * sin};
    });
    const auto pair = rotate({x_even, x_odd, rope.cos, rope.sin});
    const auto out = mx::reshape(mx::stack(pair, -1), {rows, heads, dh});
    return x.dtype() == mx::float32 ? out : mx::astype(out, x.dtype());
}

Array timestep_sinusoidal_cos_sin(float sigma, int dim) {
    if (dim <= 0 || dim % 2 != 0) {
        throw std::runtime_error("Timestep sinusoidal dim must be positive and even");
    }
    const int half = dim / 2;
    std::vector<float> buf(static_cast<size_t>(dim));
    const double sigma_bf16 = static_cast<double>(static_cast<float>(mx::bfloat16_t(sigma)));
    const double t = 1000.0 * sigma_bf16;
    for (int k = 0; k < half; ++k) {
        const double omega = std::exp(-std::log(10000.0) * static_cast<double>(k) / static_cast<double>(half));
        const double angle = t * omega;
        buf[static_cast<size_t>(k)] = static_cast<float>(std::cos(angle));
        buf[static_cast<size_t>(half + k)] = static_cast<float>(std::sin(angle));
    }
    return Array(buf.data(), {1, dim}, mx::float32);
}

Array run_text_fusion_and_txt_in(const Weights& w,
                                 const Array& vlm_taps,
                                 const DitConfig& cfg,
                                 const LoraBypassMap* loras) {
    if (vlm_taps.ndim() != 3 || vlm_taps.shape(0) <= 0 || vlm_taps.shape(1) != cfg.num_taps ||
        vlm_taps.shape(2) != cfg.text_hidden_size) {
        throw std::runtime_error("TextFusion expects [L_txt > 0, num_taps, text_hidden_size]");
    }
    const auto fusion_dtype = vf::image_proj::infer_activation_dtype(
        w.get("txtfusion.layerwise_blocks.0.attn.wq.weight"));
    const auto trunk_dtype = vf::image_proj::infer_activation_dtype(
        w.get("blocks.0.attn.wq.weight"));

    Array x = vlm_taps.dtype() == fusion_dtype ? vlm_taps : mx::astype(vlm_taps, fusion_dtype);

    // 1. Layerwise fusion blocks over [L_txt, num_taps, D_txt]
    for (int i = 0; i < cfg.num_layerwise_blocks; ++i) {
        x = run_fusion_block(w, std::move(x), "txtfusion.layerwise_blocks." + std::to_string(i),
                             cfg.text_fusion_num_heads, cfg.text_fusion_num_kv_heads,
                             cfg.text_fusion_head_dim, cfg.norm_eps, loras);
    }

    // 2. Bias-free projector [1, num_taps] across tap axis: [L_txt, D_txt, num_taps] -> [L_txt, D_txt]
    x = mx::transpose(x, {0, 2, 1});
    x = mx::squeeze(linear_typed(x, w, "txtfusion.projector", loras), -1);

    // 3. Refiner blocks over [1, L_txt, D_txt]
    x = mx::expand_dims(x, 0);
    for (int i = 0; i < cfg.num_refiner_blocks; ++i) {
        x = run_fusion_block(w, std::move(x), "txtfusion.refiner_blocks." + std::to_string(i),
                             cfg.text_fusion_num_heads, cfg.text_fusion_num_kv_heads,
                             cfg.text_fusion_head_dim, cfg.norm_eps, loras);
    }
    x = mx::squeeze(x, 0);

    // 4. txt_in (txtmlp): ZeroCenterRMSNorm(2560) -> Linear(2560, D)+b -> GELU_tanh -> Linear(D, D)+b
    if (x.dtype() != trunk_dtype) {
        x = mx::astype(x, trunk_dtype);
    }
    x = zero_center_rms_norm(x, w.get("txtmlp.0.scale"), cfg.norm_eps);
    x = gelu_tanh(linear_typed(x, w, "txtmlp.1", loras));
    return linear_typed(x, w, "txtmlp.3", loras);
}

void unload_text_fusion(Weights& w, LoraBypassMap* loras) {
    for (auto it = w.tensors.begin(); it != w.tensors.end();) {
        if (starts_with(it->first, "txtfusion.") || starts_with(it->first, "txtmlp.")) {
            it = w.tensors.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = w.validated_convrot_prefixes.begin(); it != w.validated_convrot_prefixes.end();) {
        if (starts_with(it->first, "txtfusion.") || starts_with(it->first, "txtmlp.")) {
            it = w.validated_convrot_prefixes.erase(it);
        } else {
            ++it;
        }
    }
    if (loras) {
        for (auto it = loras->begin(); it != loras->end();) {
            if (starts_with(it->first, "txtfusion.") || starts_with(it->first, "txtmlp.")) {
                it = loras->erase(it);
            } else {
                ++it;
            }
        }
    }
    mx::synchronize();
    mx::clear_cache();
}

Array dit_forward_step(const Weights& w,
                       const Array& latent_nchw,
                       const Array& txt_cond,
                       const Rope3DTable& rope,
                       float sigma,
                       const DitConfig& cfg,
                       const LoraBypassMap* loras) {
    const auto tm = compute_timestep_mod_fp32(w, sigma, cfg, loras);
    return dit_forward_with_mod(w, latent_nchw, txt_cond, rope, tm, cfg, loras);
}

std::pair<Array, Array> dit_forward_pair(const Weights& w,
                                         const Array& latent_nchw,
                                         const Array& cond_txt,
                                         const Array& uncond_txt,
                                         const Rope3DTable& rope,
                                         float sigma,
                                         const DitConfig& cfg,
                                         const LoraBypassMap* loras) {
    const auto tm = compute_timestep_mod_fp32(w, sigma, cfg, loras);
    auto v_cond = dit_forward_with_mod(w, latent_nchw, cond_txt, rope, tm, cfg, loras);
    mx::async_eval(v_cond);
    auto v_uncond = dit_forward_with_mod(w, latent_nchw, uncond_txt, rope, tm, cfg, loras);
    return {std::move(v_cond), std::move(v_uncond)};
}

Array euler_step(const Array& x, const Array& velocity, float sigma, float sigma_next) {
    const auto x32 = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
    const auto v32 = velocity.dtype() == mx::float32 ? velocity : mx::astype(velocity, mx::float32);
    return x32 + Array(sigma_next - sigma, mx::float32) * v32;
}

Array er_sde3_step(const Array& x,
                   const Array& d0,
                   const std::optional<Array>& d1,
                   const std::optional<Array>& d2,
                   const ErSde3StepCoeffs& coeffs,
                   const std::optional<Array>& unit_noise) {
    const auto x32 = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
    const auto d0_32 = d0.dtype() == mx::float32 ? d0 : mx::astype(d0, mx::float32);
    Array out = Array(coeffs.x_scale, mx::float32) * x32 +
                Array(coeffs.d0_scale, mx::float32) * d0_32;
    if (d1.has_value() && coeffs.d1_scale != 0.0f) {
        const auto d1_32 = d1->dtype() == mx::float32 ? *d1 : mx::astype(*d1, mx::float32);
        out = out + Array(coeffs.d1_scale, mx::float32) * d1_32;
    }
    if (d2.has_value() && coeffs.d2_scale != 0.0f) {
        const auto d2_32 = d2->dtype() == mx::float32 ? *d2 : mx::astype(*d2, mx::float32);
        out = out + Array(coeffs.d2_scale, mx::float32) * d2_32;
    }
    if (unit_noise.has_value() && coeffs.noise_scale > 0.0f) {
        const auto z32 = unit_noise->dtype() == mx::float32 ? *unit_noise : mx::astype(*unit_noise, mx::float32);
        out = out + Array(coeffs.noise_scale, mx::float32) * z32;
    }
    return out;
}

} // namespace vf::krea2

extern "C" int vf_krea2_generate(const VfKrea2Request* req,
                                 VfKrea2Receipt* receipt,
                                 char* error,
                                 size_t error_cap) noexcept {
    using namespace vf;
    using namespace vf::krea2;
    try {
        if (!req || !receipt) {
            write_error(error, error_cap, "Null Krea 2 request or receipt pointer");
            return -1;
        }
        *receipt = VfKrea2Receipt{};
        if (!req->text_encoder || !req->text_encoder[0] ||
            !req->transformer || !req->transformer[0] ||
            !req->vae || !req->vae[0] ||
            !req->output || !req->output[0]) {
            write_error(error, error_cap, "Krea 2 requires text_encoder, transformer, vae, and output paths");
            return -1;
        }
        if (req->width < 16 || req->width > 4096 || req->height < 16 || req->height > 4096 ||
            req->width % 16 != 0 || req->height % 16 != 0) {
            write_error(error, error_cap, "Krea 2 width and height must be multiples of 16 from 16 to 4096");
            return -1;
        }
        if (req->steps == 0 || !req->sigmas ||
            req->sigmas_len < static_cast<size_t>(req->steps) + 1) {
            write_error(error, error_cap, "Krea 2 requires steps >= 1 and sigmas_len >= steps + 1");
            return -1;
        }
        for (size_t i = 0; i <= static_cast<size_t>(req->steps); ++i) {
            if (!std::isfinite(req->sigmas[i])) {
                write_error(error, error_cap, "Krea 2 sigma schedule contains non-finite value");
                return -1;
            }
        }
        if (req->sampler_kind > 1) {
            write_error(error, error_cap, "Unsupported Krea 2 sampler_kind (expected 0=Euler or 1=ErSde3)");
            return -1;
        }
        if (req->sampler_kind == 1 &&
            (!req->er_sde3_coeffs || req->er_sde3_len < static_cast<size_t>(req->steps))) {
            write_error(error, error_cap, "Krea 2 ER-SDE-3 sampler requires precomputed step coefficients");
            return -1;
        }
        if (!req->pos_ids || req->pos_ids_len <= req->pos_prefix_drop) {
            write_error(error, error_cap, "Krea 2 positive token sequence must exceed pos_prefix_drop");
            return -1;
        }
        const bool use_cfg = req->krea_guidance_scale > 0.0f;
        if (use_cfg && (!req->neg_ids || req->neg_ids_len <= req->neg_prefix_drop)) {
            write_error(error, error_cap, "Krea 2 guidance > 0 requires negative token sequence exceeding neg_prefix_drop");
            return -1;
        }

        mx::set_default_device(mx::Device::gpu);
        const auto t_total_start = std::chrono::steady_clock::now();
        const bool dump = req->dump_stages_dir && req->dump_stages_dir[0] != '\0';
        std::unordered_map<std::string, Array> stage_dump;

        if (dump) {
            std::vector<int32_t> pos_i32(req->pos_ids_len);
            for (size_t i = 0; i < req->pos_ids_len; ++i) {
                pos_i32[i] = static_cast<int32_t>(req->pos_ids[i]);
            }
            stage_dump.emplace("token_ids", Array(pos_i32.data(), {static_cast<int>(req->pos_ids_len)}, mx::int32));
        }

        // Stage 1: Qwen3-VL-4B 12-tap extraction -> unload + synchronize + clear_cache
        const auto t_enc_start = std::chrono::steady_clock::now();
        Array pos_vlm_taps(0.0f);
        Array neg_vlm_taps(0.0f);
        {
            const auto qcfg = krea2_qwen3vl_config(req->text_encoder);
            receipt->text_layers = qcfg.num_layers;
            const Weights qw = vf::image_text::load_qwen3_weights(
                req->text_encoder, qcfg.num_layers, qcfg.apply_final_norm);
            receipt->quantized_text_layers = count_quantized_text_layers(qw, qcfg.num_layers);

            auto encode_compact_taps = [&](const uint32_t* ids_ptr, size_t ids_len, size_t drop) {
                const int rows = static_cast<int>(ids_len);
                const int d_drop = static_cast<int>(drop);
                const auto p = mx::arange(rows, mx::int32);
                const auto positions = mx::stack({p, p, p}, 1);
                auto taps = vf::image_text::encode_qwen3_taps(
                    qw, std::span<const uint32_t>(ids_ptr, ids_len),
                    positions, kKrea2TapIndices, qcfg);
                for (auto& t : taps) {
                    t = mx::slice(t, {d_drop, 0}, {rows, t.shape(1)});
                }
                return mx::stack(taps, 1);
            };

            pos_vlm_taps = encode_compact_taps(req->pos_ids, req->pos_ids_len, req->pos_prefix_drop);
            if (use_cfg) {
                neg_vlm_taps = encode_compact_taps(req->neg_ids, req->neg_ids_len, req->neg_prefix_drop);
                mx::eval(pos_vlm_taps, neg_vlm_taps);
            } else {
                mx::eval(pos_vlm_taps);
            }
        }
        mx::synchronize();
        mx::clear_cache();
        receipt->encode_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_enc_start).count();
        if (dump) {
            stage_dump.emplace("vlm_taps", mx::astype(pos_vlm_taps, mx::float32));
        }

        // Stage 2: Load DiT + LoRA -> Hoist TextFusion + txt_in -> Unload TextFusion -> Denoise -> Unload DiT
        const auto t_denoise_start = std::chrono::steady_clock::now();
        const int lat_h = static_cast<int>(req->height / 8);
        const int lat_w = static_cast<int>(req->width / 8);
        Array latents = load_initial_noise(req->noise_path, req->seed, 16, lat_h, lat_w);
        mx::eval(latents);
        if (dump) {
            stage_dump.emplace("initial_noise", latents);
        }

        {
            DitConfig dcfg{};
            Weights dw = load_krea2_dit_weights(req->transformer, dcfg);
            receipt->dit_layers = dcfg.num_layers;
            receipt->quantized_dit_layers = count_quantized_dit_layers(dw, dcfg.num_layers);

            LoraBypassMap bypasses;
            for (size_t i = 0; i < req->loras_len; ++i) {
                if (!req->loras[i].path || !req->loras[i].path[0]) {
                    write_error(error, error_cap, "Null Krea 2 LoRA path");
                    return -1;
                }
                apply_lora_file(dw, req->loras[i].path, req->loras[i].scale, &bypasses);
            }

            // Hoist TextFusion + txt_in outside the denoising loop and immediately unload fusion weights.
            const Array pos_txt = run_text_fusion_and_txt_in(dw, pos_vlm_taps, dcfg, &bypasses);
            Array neg_txt(0.0f);
            if (use_cfg) {
                neg_txt = run_text_fusion_and_txt_in(dw, neg_vlm_taps, dcfg, &bypasses);
                mx::eval(pos_txt, neg_txt);
            } else {
                mx::eval(pos_txt);
            }
            pos_vlm_taps = Array(0.0f);
            neg_vlm_taps = Array(0.0f);
            unload_text_fusion(dw, &bypasses);

            if (dump) {
                stage_dump.emplace("txtfusion_out", mx::astype(pos_txt, mx::float32));
            }

            std::vector<Array> static_modulations;
            for (auto& [name, value] : dw.tensors) {
                if ((ends_with(name, ".mod.lin") || name == "last.modulation.lin") &&
                    value.dtype() != mx::float32) {
                    value = mx::astype(value, mx::float32);
                    static_modulations.push_back(value);
                }
            }
            mx::eval(static_modulations);

            const auto rope = build_3d_interleaved_rope(lat_h / dcfg.patch_h, lat_w / dcfg.patch_w, dcfg);
            std::optional<Array> prev_d1;
            std::optional<Array> prev_d2;
            const size_t num_steps = static_cast<size_t>(req->steps);

            for (size_t k = 0; k < num_steps; ++k) {
                const float sigma = req->sigmas[k];
                const float sigma_next = req->sigmas[k + 1];
                Array vel(0.0f);
                if (use_cfg) {
                    auto [v_cond, v_uncond] = dit_forward_pair(
                        dw, latents, pos_txt, neg_txt, rope, sigma, dcfg, &bypasses);
                    vel = v_cond + Array(req->krea_guidance_scale, mx::float32) * (v_cond - v_uncond);
                } else {
                    vel = dit_forward_step(dw, latents, pos_txt, rope, sigma, dcfg, &bypasses);
                }

                if (req->sampler_kind == 1) {
                    const auto& c = req->er_sde3_coeffs[k];
                    const ErSde3StepCoeffs coeffs{
                        .x_scale = c.x_scale,
                        .d0_scale = c.d0_scale,
                        .d1_scale = c.d1_scale,
                        .d2_scale = c.d2_scale,
                        .noise_scale = c.noise_scale,
                    };
                    const Array d0 = latents - Array(sigma, mx::float32) * vel;
                    std::optional<Array> step_noise;
                    if (coeffs.noise_scale > 0.0f) {
                        uint64_t z_seed = req->seed ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(k + 1));
                        z_seed = (z_seed ^ (z_seed >> 30)) * 0xbf58476d1ce4e5b9ULL;
                        z_seed = (z_seed ^ (z_seed >> 27)) * 0x94d049bb133111ebULL;
                        z_seed ^= (z_seed >> 31);
                        step_noise.emplace(
                            mx::random::normal(latents.shape(), mx::float32, mx::random::key(z_seed)));
                    }
                    latents = er_sde3_step(latents, d0, prev_d1, prev_d2, coeffs, step_noise);
                    mx::eval(vel, d0, latents);
                    prev_d2 = std::move(prev_d1);
                    prev_d1 = d0;
                } else {
                    latents = euler_step(latents, vel, sigma, sigma_next);
                    mx::eval(vel, latents);
                }
                if (dump && k == 0) {
                    stage_dump.emplace("step_0_velocity", vel);
                }
            }
            const auto lat_finite = mx::all(mx::isfinite(latents));
            mx::eval(lat_finite);
            if (!lat_finite.item<bool>()) {
                write_error(error, error_cap, "Krea 2 DiT produced non-finite latent values");
                return -1;
            }
        }
        mx::synchronize();
        mx::clear_cache();
        receipt->denoise_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_denoise_start).count();
        if (dump) {
            stage_dump.emplace("final_latent", latents);
        }

        // Stage 3: z16 QwenImage VAE -> RGB8 PNG -> unload + synchronize + clear_cache
        const auto t_dec_start = std::chrono::steady_clock::now();
        Array rgb8(0.0f);
        {
            const auto vcfg = build_krea2_vae_config(req->vae, req->width, req->height);
            auto vae = vf::image_vae16::load_qwen16_vae(req->vae, vcfg);
            const auto decoded_nchw = vf::image_vae16::decode_qwen16_latent(vae, latents);
            const auto x32 = decoded_nchw.dtype() == mx::float32
                                 ? decoded_nchw
                                 : mx::astype(decoded_nchw, mx::float32);
            const auto rgb_hwc_raw = (mx::transpose(mx::squeeze(x32, 0), {1, 2, 0}) + 1.0f) * 0.5f;
            const auto finite_ok = mx::all(mx::isfinite(rgb_hwc_raw));
            const auto rgb_hwc = mx::clip(rgb_hwc_raw, Array(0.0f), Array(1.0f));
            rgb8 = mx::contiguous(mx::astype(rgb_hwc * 255.0f + 0.5f, mx::uint8));
            if (dump) {
                mx::eval(finite_ok, rgb_hwc, rgb8);
            } else {
                mx::eval(finite_ok, rgb8);
            }
            if (!finite_ok.item<bool>()) {
                write_error(error, error_cap, "Krea 2 VAE decoded non-finite RGB values");
                return -1;
            }
            if (dump) {
                stage_dump.emplace("vae_rgb", rgb_hwc);
            }
        }
        mx::synchronize();
        mx::clear_cache();
        write_png_rgb8(req->output, rgb8);
        receipt->decode_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_dec_start).count();

        if (dump) {
            const std::filesystem::path dump_dir(req->dump_stages_dir);
            std::filesystem::create_directories(dump_dir);
            mx::save_safetensors((dump_dir / "krea2_stages.safetensors").string(), stage_dump);
        }

        receipt->total_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_total_start).count();
        return 0;
    } catch (const std::exception& ex) {
        write_error(error, error_cap, ex.what());
        return -1;
    } catch (...) {
        write_error(error, error_cap, "Unknown Krea 2 C++ exception");
        return -1;
    }
}
