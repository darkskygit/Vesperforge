// Krea 2 (Raw and Turbo) native C++ engine implementation.
// Numerical reference: huggingface/diffusers@e502c0c5da (Apache-2.0).

#include "krea2.hpp"
#include "h3_image.hpp"
#include "image_io.hpp"
#include "image_vae_qwen16.hpp"
#include "metal_kernel.hpp"
#include "pinned_fd_reader.hpp"
#include "row_contiguous.hpp"
#include "stream_sync.hpp"

#include <mlx/compile.h>
#include <mlx/primitives.h>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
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
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace vf::krea2 {

Array zero_center_rms_norm(const Array& x, const Array& weight, float eps);
Array swiglu_fused(const Array& gate_raw, const Array& up);
Array adaln_mod_cast_fused(const Array& norm_f32,
                           const Array& gain_f32,
                           const Array& shift_f32,
                           mx::Dtype trunk_dtype);
Array gated_residual_fused(const Array& x,
                           const Array& proj_out,
                           const Array& gate_f32,
                           mx::Dtype trunk_dtype);
Array attn_sig_gate_fused(const Array& attn_flat, const Array& gate_raw);
Array rms_adaln_cast_fused(const Array& x,
                           const Array& norm_weight_f32,
                           const Array& gain_f32,
                           const Array& shift_f32,
                           float eps,
                           mx::Dtype trunk_dtype);
std::pair<Array, Array> gated_residual_rms_adaln_cast_fused(const Array& x,
                                                            const Array& proj_out,
                                                            const Array& gate_f32,
                                                            const Array& norm_weight_f32,
                                                            const Array& gain_f32,
                                                            const Array& shift_f32,
                                                            float eps,
                                                            mx::Dtype trunk_dtype);
uint64_t rms_adaln_cast_fused_hit_count() noexcept;
uint64_t gated_residual_rms_adaln_cast_fused_hit_count() noexcept;
void set_rms_adaln_wide_qualified_override_for_test(std::optional<bool> value) noexcept;
uint64_t dit_pipe_stage_step_count() noexcept;
Array step_mod_6d_fused(const Array& temb_mod_6d, const Array& mod_lin_f32);
uint64_t krea2_step_mod_6d_dispatch_count() noexcept;
uint64_t krea2_resident_mod_norm_cache_hit_count() noexcept;
void clear_krea2_resident_mod_norm_cache() noexcept;
uint64_t krea2_stream_block_materialization_count() noexcept;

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
             std::string_view(".weight_packed"),
             std::string_view(".bias"),
             std::string_view(".weight_scale"),
             std::string_view(".weight_scale_inv"),
             std::string_view(".weight_scale_2"),
             std::string_view(".comfy_quant"),
         }) {
        if (ends_with(k, suffix)) {
            std::string stem = canonicalize_linear_prefix(k.substr(0, k.size() - suffix.size()));
            if (!stem.empty()) {
                const std::string_view canon_suffix =
                    (suffix == ".weight_packed") ? std::string_view(".weight") : suffix;
                return stem + std::string(canon_suffix);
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

struct RawSafetensors {
    std::unordered_map<std::string, Array> tensors;
    std::vector<std::string> quantization_metadata;
};

RawSafetensors load_raw_safetensors(const std::filesystem::path& path) {
    RawSafetensors out;
    for (const auto& shard : collect_safetensors(path)) {
        // Uncached reads keep the weights out of the file cache, and the pinned
        // descriptor keeps streamed blocks on the same file.
        const int fd = ::open(shard.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            throw std::runtime_error("Cannot open Krea 2 weight shard: " + shard.string());
        }
        std::shared_ptr<vf::PinnedFdReader> reader;
        try {
            reader = std::make_shared<vf::PinnedFdReader>(fd, shard.string(), true);
        } catch (...) {
            ::close(fd);
            throw;
        }
        ::close(fd);
        auto [tensors, metadata] = mx::load_safetensors(reader, mx::Device::cpu);
        for (auto& [k, v] : tensors) {
            out.tensors.emplace(k, std::move(v));
        }
        if (auto it = metadata.find("_quantization_metadata");
            it != metadata.end() && !it->second.empty()) {
            out.quantization_metadata.push_back(std::move(it->second));
        }
    }
    return out;
}

void skip_json_ws(std::string_view sv, size_t& pos) {
    while (pos < sv.size() &&
           (sv[pos] == ' ' || sv[pos] == '\t' || sv[pos] == '\r' || sv[pos] == '\n')) {
        ++pos;
    }
}

bool parse_json_str(std::string_view sv, size_t& pos, std::string& out) {
    skip_json_ws(sv, pos);
    if (pos >= sv.size() || sv[pos] != '"') {
        return false;
    }
    ++pos;
    out.clear();
    while (pos < sv.size()) {
        const char c = sv[pos++];
        if (c == '"') {
            return true;
        }
        if (c == '\\') {
            if (pos >= sv.size()) {
                return false;
            }
            const char esc = sv[pos++];
            switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                default: return false;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

bool parse_json_bool_val(std::string_view sv, size_t& pos, bool& out) {
    skip_json_ws(sv, pos);
    if (sv.substr(pos, 4) == "true") {
        pos += 4;
        out = true;
        return true;
    }
    if (sv.substr(pos, 5) == "false") {
        pos += 5;
        out = false;
        return true;
    }
    return false;
}

bool parse_json_int_val(std::string_view sv, size_t& pos, int& out) {
    skip_json_ws(sv, pos);
    if (pos >= sv.size()) {
        return false;
    }
    bool neg = false;
    if (sv[pos] == '-') {
        neg = true;
        ++pos;
    }
    if (pos >= sv.size() || sv[pos] < '0' || sv[pos] > '9') {
        return false;
    }
    int64_t val = 0;
    while (pos < sv.size() && sv[pos] >= '0' && sv[pos] <= '9') {
        val = val * 10 + (sv[pos] - '0');
        if (val > 1000000) {
            return false;
        }
        ++pos;
    }
    out = static_cast<int>(neg ? -val : val);
    return true;
}

bool skip_json_value(std::string_view sv, size_t& pos, int depth = 0) {
    if (depth > 32) {
        return false;
    }
    skip_json_ws(sv, pos);
    if (pos >= sv.size()) {
        return false;
    }
    const char c = sv[pos];
    if (c == '"') {
        std::string dummy;
        return parse_json_str(sv, pos, dummy);
    }
    if (c == '{') {
        ++pos;
        skip_json_ws(sv, pos);
        if (pos < sv.size() && sv[pos] == '}') {
            ++pos;
            return true;
        }
        while (pos < sv.size()) {
            std::string k;
            if (!parse_json_str(sv, pos, k)) return false;
            skip_json_ws(sv, pos);
            if (pos >= sv.size() || sv[pos] != ':') return false;
            ++pos;
            if (!skip_json_value(sv, pos, depth + 1)) return false;
            skip_json_ws(sv, pos);
            if (pos < sv.size() && sv[pos] == ',') {
                ++pos;
                continue;
            }
            if (pos < sv.size() && sv[pos] == '}') {
                ++pos;
                return true;
            }
            return false;
        }
        return false;
    }
    if (c == '[') {
        ++pos;
        skip_json_ws(sv, pos);
        if (pos < sv.size() && sv[pos] == ']') {
            ++pos;
            return true;
        }
        while (pos < sv.size()) {
            if (!skip_json_value(sv, pos, depth + 1)) return false;
            skip_json_ws(sv, pos);
            if (pos < sv.size() && sv[pos] == ',') {
                ++pos;
                continue;
            }
            if (pos < sv.size() && sv[pos] == ']') {
                ++pos;
                return true;
            }
            return false;
        }
        return false;
    }
    if (sv.substr(pos, 4) == "true") {
        pos += 4;
        return true;
    }
    if (sv.substr(pos, 5) == "false") {
        pos += 5;
        return true;
    }
    if (sv.substr(pos, 4) == "null") {
        pos += 4;
        return true;
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
        if (sv[pos] == '-') ++pos;
        if (pos >= sv.size() || sv[pos] < '0' || sv[pos] > '9') return false;
        while (pos < sv.size() && sv[pos] >= '0' && sv[pos] <= '9') ++pos;
        if (pos < sv.size() && sv[pos] == '.') {
            ++pos;
            if (pos >= sv.size() || sv[pos] < '0' || sv[pos] > '9') return false;
            while (pos < sv.size() && sv[pos] >= '0' && sv[pos] <= '9') ++pos;
        }
        if (pos < sv.size() && (sv[pos] == 'e' || sv[pos] == 'E')) {
            ++pos;
            if (pos < sv.size() && (sv[pos] == '+' || sv[pos] == '-')) ++pos;
            if (pos >= sv.size() || sv[pos] < '0' || sv[pos] > '9') return false;
            while (pos < sv.size() && sv[pos] >= '0' && sv[pos] <= '9') ++pos;
        }
        return true;
    }
    return false;
}

void validate_quantization_metadata(std::string_view sv, const Weights& dit) {
    if (sv.empty()) {
        return;
    }
    size_t pos = 0;
    skip_json_ws(sv, pos);
    if (pos >= sv.size() || sv[pos] != '{') {
        throw std::runtime_error("Malformed safetensors _quantization_metadata JSON");
    }
    ++pos;
    skip_json_ws(sv, pos);

    bool first_top = true;
    while (pos < sv.size()) {
        skip_json_ws(sv, pos);
        if (pos < sv.size() && sv[pos] == '}') {
            ++pos;
            break;
        }
        if (!first_top) {
            if (pos >= sv.size() || sv[pos] != ',') {
                throw std::runtime_error("Malformed safetensors _quantization_metadata JSON");
            }
            ++pos;
        }
        first_top = false;

        std::string top_key;
        if (!parse_json_str(sv, pos, top_key)) {
            throw std::runtime_error("Malformed safetensors _quantization_metadata key");
        }
        skip_json_ws(sv, pos);
        if (pos >= sv.size() || sv[pos] != ':') {
            throw std::runtime_error("Malformed safetensors _quantization_metadata colon");
        }
        ++pos;

        if (top_key != "layers") {
            if (!skip_json_value(sv, pos)) {
                throw std::runtime_error("Malformed safetensors _quantization_metadata value for " + top_key);
            }
            continue;
        }

        skip_json_ws(sv, pos);
        if (pos >= sv.size() || sv[pos] != '{') {
            throw std::runtime_error("Expected object for _quantization_metadata.layers");
        }
        ++pos;
        bool first_layer = true;
        while (pos < sv.size()) {
            skip_json_ws(sv, pos);
            if (pos < sv.size() && sv[pos] == '}') {
                ++pos;
                break;
            }
            if (!first_layer) {
                if (pos >= sv.size() || sv[pos] != ',') {
                    throw std::runtime_error("Malformed _quantization_metadata.layers entry");
                }
                ++pos;
            }
            first_layer = false;

            std::string layer_name;
            if (!parse_json_str(sv, pos, layer_name)) {
                throw std::runtime_error("Malformed _quantization_metadata.layers key");
            }
            skip_json_ws(sv, pos);
            if (pos >= sv.size() || sv[pos] != ':') {
                throw std::runtime_error("Malformed _quantization_metadata.layers colon for " + layer_name);
            }
            ++pos;
            skip_json_ws(sv, pos);
            if (pos >= sv.size() || sv[pos] != '{') {
                throw std::runtime_error("Expected object for _quantization_metadata layer " + layer_name);
            }
            ++pos;

            bool seen_format = false;
            bool seen_gs = false;
            bool seen_full_prec = false;
            bool seen_convrot = false;
            bool seen_convrot_gs = false;
            bool seen_per_row = false;
            std::string fmt;
            int gs = 0;
            bool full_prec_val = false;
            bool convrot_val = false;
            int convrot_gs = 0;
            bool per_row_val = false;
            bool first_field = true;
            while (pos < sv.size()) {
                skip_json_ws(sv, pos);
                if (pos < sv.size() && sv[pos] == '}') {
                    ++pos;
                    break;
                }
                if (!first_field) {
                    if (pos >= sv.size() || sv[pos] != ',') {
                        throw std::runtime_error("Malformed _quantization_metadata spec for " + layer_name);
                    }
                    ++pos;
                }
                first_field = false;

                std::string fkey;
                if (!parse_json_str(sv, pos, fkey)) {
                    throw std::runtime_error("Malformed _quantization_metadata field key for " + layer_name);
                }
                skip_json_ws(sv, pos);
                if (pos >= sv.size() || sv[pos] != ':') {
                    throw std::runtime_error("Malformed _quantization_metadata field colon for " + layer_name);
                }
                ++pos;

                if (fkey == "format") {
                    if (seen_format || !parse_json_str(sv, pos, fmt)) {
                        throw std::runtime_error("Invalid _quantization_metadata format for " + layer_name);
                    }
                    seen_format = true;
                } else if (fkey == "group_size") {
                    if (seen_gs || !parse_json_int_val(sv, pos, gs)) {
                        throw std::runtime_error("Invalid _quantization_metadata group_size for " + layer_name);
                    }
                    seen_gs = true;
                } else if (fkey == "full_precision_matrix_mult") {
                    if (seen_full_prec || !parse_json_bool_val(sv, pos, full_prec_val)) {
                        throw std::runtime_error("Invalid _quantization_metadata full_precision_matrix_mult for " + layer_name);
                    }
                    seen_full_prec = true;
                } else if (fkey == "convrot") {
                    if (seen_convrot || !parse_json_bool_val(sv, pos, convrot_val)) {
                        throw std::runtime_error("Invalid _quantization_metadata convrot for " + layer_name);
                    }
                    seen_convrot = true;
                } else if (fkey == "per_row") {
                    if (seen_per_row || !parse_json_bool_val(sv, pos, per_row_val)) {
                        throw std::runtime_error("Invalid _quantization_metadata per_row for " + layer_name);
                    }
                    seen_per_row = true;
                } else if (fkey == "convrot_groupsize") {
                    if (seen_convrot_gs || !parse_json_int_val(sv, pos, convrot_gs)) {
                        throw std::runtime_error("Invalid _quantization_metadata convrot_groupsize for " + layer_name);
                    }
                    seen_convrot_gs = true;
                } else {
                    throw std::runtime_error("Unsupported _quantization_metadata key '" + fkey + "' for " + layer_name);
                }
            }

            if (!seen_format) {
                throw std::runtime_error("Missing format in _quantization_metadata for " + layer_name);
            }
            (void)full_prec_val;
            std::string_view stripped = strip_known_prefix(layer_name);
            if (ends_with(stripped, ".weight_packed")) {
                stripped.remove_suffix(14);
            } else if (ends_with(stripped, ".weight")) {
                stripped.remove_suffix(7);
            }
            const std::string canon = canonicalize_linear_prefix(stripped);
            if (canon.empty() || !dit.has(canon + ".weight")) {
                throw std::runtime_error("Unknown layer '" + layer_name + "' in _quantization_metadata");
            }
            if (fmt == "nvfp4") {
                if ((seen_gs && gs != 16) || seen_convrot || seen_convrot_gs || seen_per_row) {
                    throw std::runtime_error("Unsupported NVFP4 _quantization_metadata spec for " + layer_name);
                }
                if (vf::image_proj::classify_layer(dit, canon) != vf::image_proj::StorageKind::Nvfp4) {
                    throw std::runtime_error("Layer " + layer_name + " metadata specifies nvfp4 but tensors do not match");
                }
            } else if (fmt == "mxfp4") {
                if ((seen_gs && gs != 32) || seen_full_prec || seen_convrot || seen_convrot_gs || seen_per_row) {
                    throw std::runtime_error("Unsupported MXFP4 _quantization_metadata spec for " + layer_name);
                }
                if (vf::image_proj::classify_layer(dit, canon) != vf::image_proj::StorageKind::Mxfp4) {
                    throw std::runtime_error("Layer " + layer_name + " metadata specifies mxfp4 but tensors do not match");
                }
            } else if (fmt == "float8_e4m3fn" || fmt == "fp8_e4m3fn" ||
                       fmt == "float8_e4m3fn_rowwise" || fmt == "float8_e4m3fn_blockwise") {
                if (seen_full_prec || seen_convrot_gs || (seen_convrot && convrot_val) || (seen_gs && gs != 128)) {
                    throw std::runtime_error("Unsupported FP8 _quantization_metadata spec for " + layer_name);
                }
                if (!vf::image_proj::is_fp8_layer(dit, canon)) {
                    throw std::runtime_error("Layer " + layer_name + " metadata specifies fp8 but tensors do not match");
                }
            } else if (fmt == "int8_tensorwise") {
                if (seen_full_prec || seen_gs || !seen_convrot || !convrot_val ||
                    (seen_convrot_gs && convrot_gs != 256) || (seen_per_row && !per_row_val)) {
                    throw std::runtime_error("Unsupported int8_tensorwise _quantization_metadata spec for " + layer_name);
                }
                if (!vf::image_proj::is_int8_convrot_layer(dit, canon)) {
                    throw std::runtime_error("Layer " + layer_name + " metadata specifies int8_tensorwise but tensors do not match");
                }
            } else {
                throw std::runtime_error("Unsupported _quantization_metadata format '" + fmt + "' for " + layer_name);
            }
        }
    }

    skip_json_ws(sv, pos);
    if (pos != sv.size()) {
        throw std::runtime_error("Trailing content in safetensors _quantization_metadata JSON");
    }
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

    vf::image_proj::prepare_convrot_weights(w);
    vf::image_proj::prepare_fp8_weights(w);
    vf::image_proj::prepare_fp4_weights(w);

    const auto& wq = w.get("blocks.0.attn.wq.weight");
    const auto& wk = w.get("blocks.0.attn.wk.weight");
    const auto& qnorm = w.get("blocks.0.attn.qnorm.scale");
    const auto& mlp_gate = w.get("blocks.0.mlp.gate.weight");
    const auto& last = w.get("last.linear.weight");

    cfg.hidden_size = vf::image_proj::logical_in_features(w, "blocks.0.attn.wq");
    cfg.head_dim = qnorm.shape(0);
    if (cfg.head_dim <= 0 || wq.shape(0) % cfg.head_dim != 0 || wk.shape(0) % cfg.head_dim != 0) {
        throw std::runtime_error("Krea 2 DiT Q/K projection shape incompatible with qnorm head_dim");
    }
    cfg.num_heads = wq.shape(0) / cfg.head_dim;
    cfg.num_kv_heads = wk.shape(0) / cfg.head_dim;
    cfg.ffn_size = mlp_gate.shape(0);
    cfg.text_hidden_size = vf::image_proj::logical_in_features(w, "txtmlp.1");
    cfg.timestep_embed_dim = vf::image_proj::logical_in_features(w, "tmlp.0");

    const int first_in = vf::image_proj::logical_in_features(w, "first");
    const int patch_area = cfg.patch_h * cfg.patch_w;
    if (first_in <= 0 || first_in % patch_area != 0 || last.shape(0) != first_in) {
        throw std::runtime_error("Krea 2 DiT first/last patch channel dimensions are invalid");
    }
    cfg.latent_channels = first_in / patch_area;

    const auto& tf_wq = w.get("txtfusion.layerwise_blocks.0.attn.wq.weight");
    const auto& tf_wk = w.get("txtfusion.layerwise_blocks.0.attn.wk.weight");
    const auto& tf_qnorm = w.get("txtfusion.layerwise_blocks.0.attn.qnorm.scale");
    const auto& tf_gate = w.get("txtfusion.layerwise_blocks.0.mlp.gate.weight");

    cfg.text_fusion_head_dim = tf_qnorm.shape(0);
    if (cfg.text_fusion_head_dim <= 0 || tf_wq.shape(0) % cfg.text_fusion_head_dim != 0 ||
        tf_wk.shape(0) % cfg.text_fusion_head_dim != 0) {
        throw std::runtime_error("Krea 2 TextFusion Q/K shape incompatible with qnorm head_dim");
    }
    cfg.text_fusion_num_heads = tf_wq.shape(0) / cfg.text_fusion_head_dim;
    cfg.text_fusion_num_kv_heads = tf_wk.shape(0) / cfg.text_fusion_head_dim;
    cfg.text_fusion_ffn_size = tf_gate.shape(0);
    cfg.num_taps = vf::image_proj::logical_in_features(w, "txtfusion.projector");

    if (cfg.head_dim != cfg.rope_axes_dim[0] + cfg.rope_axes_dim[1] + cfg.rope_axes_dim[2]) {
        const int half = cfg.head_dim / 2;
        const int a0 = (half / 4) * 2;
        const int rem = cfg.head_dim - a0;
        const int a1 = (rem / 4) * 2;
        cfg.rope_axes_dim = {a0, a1, rem - a1};
    }

    for (const auto& [name, tensor] : w.tensors) {
        if (!ends_with(name, ".weight")) {
            continue;
        }
        const auto dt = tensor.dtype();
        if (dt != mx::int8 && dt != mx::uint8 && dt != mx::bfloat16 && dt != mx::float32) {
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

// Set VESPERFORGE_KREA2_FUSED_ACTIVATIONS=0 to disable compiled elementwise
// SwiGLU, adaLN modulation, gated residual, attention gate and BF16 RMSNorm
// adaLN fusion for A/B runs.
bool krea2_fused_activations_enabled() {
    const char* v = std::getenv("VESPERFORGE_KREA2_FUSED_ACTIVATIONS");
    return !(v && v[0] == '0' && v[1] == '\0');
}

// Set VESPERFORGE_KREA2_FUSED_QUANT=0 to disable fused SwiGLU and gated-attention
// H_256 quantization for A/B runs against the unfused path.
bool krea2_fused_quant_enabled() {
    const char* v = std::getenv("VESPERFORGE_KREA2_FUSED_QUANT");
    return !(v && v[0] == '0' && v[1] == '\0');
}

// Set VESPERFORGE_KREA2_PIPE_STAGE=0 to disable 4-stage 1-lag pipelined GPU
// evaluation for resident int8_convrot and resident dense bfloat16 DiT blocks
// and revert to 4-block async_eval flushing.
bool krea2_pipe_stage_enabled() {
    if (mx::default_device() != mx::Device::gpu) {
        return false;
    }
    const char* v = std::getenv("VESPERFORGE_KREA2_PIPE_STAGE");
    return !(v && v[0] == '0' && v[1] == '\0');
}

// Set VESPERFORGE_KREA2_STEP_MOD_6D=0 to disable resident FP32 norm/mod
// hoisting and the fused vf_krea2_step_mod_6d modulation kernel for A/B runs.
bool krea2_step_mod_6d_enabled() {
    const char* v = std::getenv("VESPERFORGE_KREA2_STEP_MOD_6D");
    return !(v && v[0] == '0' && v[1] == '\0');
}

// Set VESPERFORGE_KREA2_H256_NR8=0 to disable register-only Conference-4 H_256
// SwiGLU, RMS+AdaLN and ZeroCenter-RMS quantization kernels for A/B runs.
bool krea2_h256_nr8_enabled() {
    const char* v = std::getenv("VESPERFORGE_KREA2_H256_NR8");
    return !(v && v[0] == '0' && v[1] == '\0');
}

// Set VESPERFORGE_KREA2_STREAM_SHARED_BLOCK=0 to disable sharing each streamed
// DiT block across cond and uncond CFG passes for A/B runs.
bool krea2_stream_shared_block_enabled() noexcept {
    const char* v = std::getenv("VESPERFORGE_KREA2_STREAM_SHARED_BLOCK");
    return !(v && v[0] == '0' && v[1] == '\0');
}

thread_local uint64_t g_dit_pipe_stage_steps = 0;
thread_local uint64_t g_rms_adaln_cast_fused_hits = 0;
std::atomic<uint64_t> g_gated_res_rms_adaln_cast_fused_hits{0};
std::atomic<uint64_t> g_krea2_step_mod_6d_dispatches{0};
std::atomic<uint64_t> g_krea2_resident_mod_norm_cache_hits{0};
std::atomic<uint64_t> g_krea2_stream_block_materializations{0};
std::atomic<uint64_t> g_krea2_swiglu_h256_nr8_dispatches{0};
std::atomic<uint64_t> g_krea2_rms_adaln_h256_nr8_dispatches{0};
std::atomic<uint64_t> g_krea2_zero_center_rms_h256_nr8_dispatches{0};
thread_local std::optional<bool> g_rms_adaln_wide_qualified_override;

struct ResidentLayerModNorm {
    uint64_t mod_id = 0;
    uint64_t pre_id = 0;
    uint64_t post_id = 0;
    int d = 0;
    Array mod_lin_f32{0.0f};
    Array norm_weight1{0.0f};
    Array norm_weight2{0.0f};
};

struct ResidentLastModNorm {
    uint64_t mod_id = 0;
    uint64_t norm_id = 0;
    int d = 0;
    Array mod_lin_f32{0.0f};
    Array norm_weight{0.0f};
};

struct ResidentModNormCache {
    const Weights* owner = nullptr;
    std::vector<std::optional<ResidentLayerModNorm>> layers;
    std::optional<ResidentLastModNorm> last;
};

std::mutex g_resident_mod_norm_mutex;
ResidentModNormCache g_resident_mod_norm_cache;

struct ResolvedLayerModNorm {
    Array mod_lin_f32;
    Array norm_weight1;
    Array norm_weight2;
};

struct ResolvedLastModNorm {
    Array mod_lin_f32;
    Array norm_weight;
};

ResolvedLayerModNorm resolve_resident_layer_mod_norm(
    const Weights& w,
    int layer,
    int num_layers,
    int d,
    const Array& mod_lin_raw,
    const Array& prenorm_scale,
    const Array& postnorm_scale) {
    const uint64_t mod_id = mod_lin_raw.id();
    const uint64_t pre_id = prenorm_scale.id();
    const uint64_t post_id = postnorm_scale.id();
    {
        std::lock_guard<std::mutex> lock(g_resident_mod_norm_mutex);
        if (g_resident_mod_norm_cache.owner == &w &&
            static_cast<size_t>(layer) < g_resident_mod_norm_cache.layers.size() &&
            g_resident_mod_norm_cache.layers[static_cast<size_t>(layer)].has_value()) {
            const auto& entry = *g_resident_mod_norm_cache.layers[static_cast<size_t>(layer)];
            if (entry.mod_id == mod_id && entry.pre_id == pre_id &&
                entry.post_id == post_id && entry.d == d) {
                g_krea2_resident_mod_norm_cache_hits.fetch_add(1, std::memory_order_relaxed);
                return {entry.mod_lin_f32, entry.norm_weight1, entry.norm_weight2};
            }
        }
    }
    Array mod_lin_f32 = mx::reshape(
        mod_lin_raw.dtype() == mx::float32 ? mod_lin_raw : mx::astype(mod_lin_raw, mx::float32),
        {6, d});
    Array norm_weight1 = Array(1.0f, mx::float32) + mx::astype(prenorm_scale, mx::float32);
    Array norm_weight2 = Array(1.0f, mx::float32) + mx::astype(postnorm_scale, mx::float32);
    {
        std::lock_guard<std::mutex> lock(g_resident_mod_norm_mutex);
        if (g_resident_mod_norm_cache.owner != &w) {
            g_resident_mod_norm_cache.owner = &w;
            g_resident_mod_norm_cache.layers.clear();
            g_resident_mod_norm_cache.last.reset();
        }
        if (g_resident_mod_norm_cache.layers.size() < static_cast<size_t>(num_layers)) {
            g_resident_mod_norm_cache.layers.resize(static_cast<size_t>(num_layers));
        }
        auto& entry = g_resident_mod_norm_cache.layers[static_cast<size_t>(layer)].emplace();
        entry.mod_id = mod_id;
        entry.pre_id = pre_id;
        entry.post_id = post_id;
        entry.d = d;
        entry.mod_lin_f32 = mod_lin_f32;
        entry.norm_weight1 = norm_weight1;
        entry.norm_weight2 = norm_weight2;
    }
    return {std::move(mod_lin_f32), std::move(norm_weight1), std::move(norm_weight2)};
}

ResolvedLastModNorm resolve_resident_last_mod_norm(
    const Weights& w,
    int d,
    const Array& last_mod_raw,
    const Array& last_norm_scale) {
    const uint64_t mod_id = last_mod_raw.id();
    const uint64_t norm_id = last_norm_scale.id();
    {
        std::lock_guard<std::mutex> lock(g_resident_mod_norm_mutex);
        if (g_resident_mod_norm_cache.owner == &w &&
            g_resident_mod_norm_cache.last.has_value() &&
            g_resident_mod_norm_cache.last->mod_id == mod_id &&
            g_resident_mod_norm_cache.last->norm_id == norm_id &&
            g_resident_mod_norm_cache.last->d == d) {
            g_krea2_resident_mod_norm_cache_hits.fetch_add(1, std::memory_order_relaxed);
            return {g_resident_mod_norm_cache.last->mod_lin_f32,
                    g_resident_mod_norm_cache.last->norm_weight};
        }
    }
    Array mod_lin_f32 = mx::reshape(
        last_mod_raw.dtype() == mx::float32 ? last_mod_raw : mx::astype(last_mod_raw, mx::float32),
        {2, d});
    const Array w32 = last_norm_scale.dtype() == mx::float32
        ? last_norm_scale
        : mx::astype(last_norm_scale, mx::float32);
    Array norm_weight = Array(1.0f, mx::float32) + w32;
    {
        std::lock_guard<std::mutex> lock(g_resident_mod_norm_mutex);
        if (g_resident_mod_norm_cache.owner != &w) {
            g_resident_mod_norm_cache.owner = &w;
            g_resident_mod_norm_cache.layers.clear();
        }
        auto& last = g_resident_mod_norm_cache.last.emplace();
        last.mod_id = mod_id;
        last.norm_id = norm_id;
        last.d = d;
        last.mod_lin_f32 = mod_lin_f32;
        last.norm_weight = norm_weight;
    }
    return {std::move(mod_lin_f32), std::move(norm_weight)};
}

void hoist_resident_mod_norm_for_layer(const Weights& w, const DitConfig& cfg, int layer_idx) {
    if (mx::default_device() != mx::Device::gpu || !krea2_step_mod_6d_enabled()) {
        return;
    }
    const std::string blk = "blocks." + std::to_string(layer_idx);
    auto resolved = resolve_resident_layer_mod_norm(
        w, layer_idx, cfg.num_layers, cfg.hidden_size,
        w.get(blk + ".mod.lin"),
        w.get(blk + ".prenorm.scale"),
        w.get(blk + ".postnorm.scale"));
    mx::eval(resolved.mod_lin_f32, resolved.norm_weight1, resolved.norm_weight2);
}

void hoist_resident_last_mod_norm(const Weights& w, const DitConfig& cfg) {
    if (mx::default_device() != mx::Device::gpu || !krea2_step_mod_6d_enabled()) {
        return;
    }
    if (w.has("last.modulation.lin") && w.has("last.norm.scale")) {
        auto last_resolved = resolve_resident_last_mod_norm(
            w, cfg.hidden_size, w.get("last.modulation.lin"), w.get("last.norm.scale"));
        mx::eval(last_resolved.mod_lin_f32, last_resolved.norm_weight);
    }
}

inline constexpr auto krea2_gated_res_rms_adaln_source = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    const size_t row = size_t(threadgroup_position_in_grid.y);
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const size_t row_base = row * size_t(D);
    const size_t stride = size_t(TG_SIZE) * 4ul;

    float reg_y[8];
    float squares = 0.0f;
    int iter = 0;
    for (size_t base = size_t(tid) * 4ul; base < size_t(D); base += stride) {
        const size_t off = row_base + base;
        const packed_bfloat4 xv = *reinterpret_cast<const device packed_bfloat4*>(x + off);
        const packed_bfloat4 pv = *reinterpret_cast<const device packed_bfloat4*>(proj + off);
        const packed_float4 gv = *reinterpret_cast<const device packed_float4*>(gate + base);
        const bfloat y0 = bfloat(float(xv.x) + float(bfloat(gv.x * float(pv.x))));
        const bfloat y1 = bfloat(float(xv.y) + float(bfloat(gv.y * float(pv.y))));
        const bfloat y2 = bfloat(float(xv.z) + float(bfloat(gv.z * float(pv.z))));
        const bfloat y3 = bfloat(float(xv.w) + float(bfloat(gv.w * float(pv.w))));
        *reinterpret_cast<device packed_bfloat4*>(y_out + off) = packed_bfloat4(y0, y1, y2, y3);
        const float f0 = float(y0);
        const float f1 = float(y1);
        const float f2 = float(y2);
        const float f3 = float(y3);
        reg_y[iter * 4 + 0] = f0;
        reg_y[iter * 4 + 1] = f1;
        reg_y[iter * 4 + 2] = f2;
        reg_y[iter * 4 + 3] = f3;
        squares = metal::fma(f0, f0, squares);
        squares = metal::fma(f1, f1, squares);
        squares = metal::fma(f2, f2, squares);
        squares = metal::fma(f3, f3, squares);
        ++iter;
    }
    const float sg_squares = simd_sum(squares);
    threadgroup float sums[32];
    if (lane == 0u) {
        sums[sg] = sg_squares;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float v = (lane < uint(SG_COUNT)) ? sums[lane] : 0.0f;
    const float sum = simd_sum(v);
    const float inv_rms = metal::precise::rsqrt(sum / float(D) + eps[0]);

    iter = 0;
    for (size_t base = size_t(tid) * 4ul; base < size_t(D); base += stride) {
        const packed_float4 nwv = *reinterpret_cast<const device packed_float4*>(norm_w + base);
        const packed_float4 gnv = *reinterpret_cast<const device packed_float4*>(gain + base);
        const packed_float4 shv = *reinterpret_cast<const device packed_float4*>(shift + base);
        const float m0 = gnv.x * ((reg_y[iter * 4 + 0] * inv_rms) * nwv.x) + shv.x;
        const float m1 = gnv.y * ((reg_y[iter * 4 + 1] * inv_rms) * nwv.y) + shv.y;
        const float m2 = gnv.z * ((reg_y[iter * 4 + 2] * inv_rms) * nwv.z) + shv.z;
        const float m3 = gnv.w * ((reg_y[iter * 4 + 3] * inv_rms) * nwv.w) + shv.w;
        *reinterpret_cast<device packed_bfloat4*>(h_out + row_base + base) =
            packed_bfloat4(bfloat(m0), bfloat(m1), bfloat(m2), bfloat(m3));
        ++iter;
    }
)metal";

std::pair<Array, Array> gated_residual_rms_adaln_launch(const Array& x,
                                                        const Array& proj_out,
                                                        const Array& gate_f32,
                                                        const Array& norm_weight_f32,
                                                        const Array& gain_f32,
                                                        const Array& shift_f32,
                                                        float eps) {
    const int rows = x.shape(0);
    const int d = x.shape(1);
    const int tg_size = (d >= 4096) ? 1024 : (d / 4);
    const int sg_count = tg_size / 32;
    const float params[8] = {eps};
    static const auto kernel = vf::metal_kernel(
        "vf_krea2_gated_residual_rms_adaln_cast",
        {"x", "proj", "gate", "norm_w", "gain", "shift", "eps"},
        {"y_out", "h_out"},
        krea2_gated_res_rms_adaln_source,
        "",
        false);
    auto outs = kernel(
        {x, proj_out, mx::reshape(gate_f32, {d}), norm_weight_f32,
         mx::reshape(gain_f32, {d}), mx::reshape(shift_f32, {d}),
         Array(params, {8}, mx::float32)},
        {{rows, d}, {rows, d}},
        {mx::bfloat16, mx::bfloat16},
        {tg_size, rows, 1},
        {tg_size, 1, 1},
        {{"D", d}, {"TG_SIZE", tg_size}, {"SG_COUNT", sg_count}},
        std::nullopt,
        false,
        {});
    return {std::move(outs[0]), std::move(outs[1])};
}

bool gated_residual_rms_adaln_launchable(int d) {
    const int tg_size = (d >= 4096) ? 1024 : (d / 4);
    if (tg_size <= 512) {
        return true;
    }
    static std::mutex cache_mu;
    static std::unordered_map<int, bool> cache;
    {
        std::lock_guard<std::mutex> lock(cache_mu);
        if (const auto it = cache.find(d); it != cache.end()) {
            return it->second;
        }
    }
    const bool ok = vf::launches("krea2 gated_residual_rms_adaln", [&] {
        auto z = mx::zeros({1, d}, mx::bfloat16);
        auto f = mx::zeros({d}, mx::float32);
        auto [y, h] = gated_residual_rms_adaln_launch(z, z, f, f, f, f, 1e-5f);
        mx::eval(y, h);
        mx::synchronize();
    });
    {
        std::lock_guard<std::mutex> lock(cache_mu);
        cache.emplace(d, ok);
    }
    return ok;
}

bool rms_adaln_cast_width_supported(int d) noexcept {
    return d >= 128 && d <= 8192 && (d % 128 == 0);
}

inline constexpr auto krea2_rms_adaln_cast_source = R"metal(
    #pragma clang fp contract(off)
    const size_t row = size_t(threadgroup_position_in_grid.y);
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const size_t row_base = row * size_t(D);
    const size_t stride = size_t(TG_SIZE) * 4ul;

    float squares = 0.0f;
    for (size_t base = size_t(tid) * 4ul; base < size_t(D); base += stride) {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4u; ++i) {
            const float xi = float(x[row_base + base + size_t(i)]);
            squares = metal::fma(xi, xi, squares);
        }
    }
    const float sg_squares = simd_sum(squares);
    threadgroup float sums[32];
    if (lane == 0u) {
        sums[sg] = sg_squares;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float v = (lane < uint(SG_COUNT)) ? sums[lane] : 0.0f;
    const float sum = simd_sum(v);
    const float inv_rms = metal::precise::rsqrt(sum / float(D) + eps[0]);

    for (size_t base = size_t(tid) * 4ul; base < size_t(D); base += stride) {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4u; ++i) {
            const size_t col = base + size_t(i);
            const float xi = float(x[row_base + col]);
            const float normed = (xi * inv_rms) * norm_w[col];
            const float mod = gain[col] * normed + shift[col];
            out[row_base + col] = OUT_T(mod);
        }
    }
)metal";

Array rms_adaln_cast_launch(const Array& x,
                            const Array& norm_weight_f32,
                            const Array& gain_f32,
                            const Array& shift_f32,
                            float eps,
                            mx::Dtype trunk_dtype) {
    const int rows = x.shape(0);
    const int d = x.shape(1);
    const int tg_size = (d >= 4096) ? 1024 : (d / 4);
    const int sg_count = tg_size / 32;
    const float params[8] = {eps};
    static const auto kernel = vf::metal_kernel(
        "vf_krea2_rms_adaln_cast",
        {"x", "norm_w", "gain", "shift", "eps"},
        {"out"},
        krea2_rms_adaln_cast_source,
        "",
        true);
    return kernel(
        {x, norm_weight_f32, gain_f32, shift_f32, Array(params, {8}, mx::float32)},
        {{rows, d}},
        {trunk_dtype},
        {tg_size, rows, 1},
        {tg_size, 1, 1},
        {{"D", d}, {"TG_SIZE", tg_size}, {"SG_COUNT", sg_count}, {"OUT_T", trunk_dtype}},
        std::nullopt,
        false,
        {})[0];
}

// Verify once per width above 4096 that the active GPU matches stock MLX
// looped RMSNorm reduction order bit for bit across all 31 sub-1024 SIMD
// threadgroup caps before admitting wide fused paths.
bool rms_adaln_cast_wide_qualified(int d) {
    if (!rms_adaln_cast_width_supported(d)) {
        return false;
    }
    if (d <= 4096) {
        return true;
    }
    if (mx::default_device() != mx::Device::gpu) {
        return false;
    }
    if (g_rms_adaln_wide_qualified_override.has_value()) {
        return *g_rms_adaln_wide_qualified_override;
    }
    static std::mutex cache_mu;
    static std::unordered_map<int, bool> cache;
    {
        std::lock_guard<std::mutex> lock(cache_mu);
        if (const auto it = cache.find(d); it != cache.end()) {
            return it->second;
        }
    }
    bool ok = false;
    try {
        constexpr int kCapRows = 31;
        constexpr int kRowA = 31;
        constexpr int kRowB = 32;
        constexpr int kProbeRows = 33;
        constexpr float kProbeEps = 1e-5f;
        constexpr float kBigCandidates[] = {
            4128.0f, 4160.0f, 4192.0f, 4224.0f, 4256.0f, 4288.0f, 4320.0f, 4352.0f,
        };
        auto f32_bits = [](float v) -> uint32_t {
            uint32_t u = 0;
            std::memcpy(&u, &v, sizeof(u));
            return u;
        };
        const Array nw = mx::ones({d}, mx::float32);
        const size_t stride_d = static_cast<size_t>(d);
        for (float big : kBigCandidates) {
            std::vector<float> x_vals(static_cast<size_t>(kProbeRows) * stride_d, 0.0f);
            for (int k = 0; k < kCapRows; ++k) {
                const int cap_threads = 32 * (k + 1);
                const size_t row_off = static_cast<size_t>(k) * stride_d;
                x_vals[row_off] = big;
                const size_t stride_col = static_cast<size_t>(4 * cap_threads);
                for (size_t j = 0; j < 4; ++j) {
                    x_vals[row_off + stride_col + j] = 1.0f;
                }
            }
            x_vals[static_cast<size_t>(kRowA) * stride_d] = big;
            x_vals[static_cast<size_t>(kRowB) * stride_d] = big;
            x_vals[static_cast<size_t>(kRowB) * stride_d + 4] = 2.0f;

            const Array x_probe = mx::astype(
                Array(x_vals.data(), {kProbeRows, d}, mx::float32), mx::bfloat16);
            const Array ref_norm = mx::contiguous(
                mx::fast::rms_norm(mx::astype(x_probe, mx::float32), nw, kProbeEps));
            mx::eval(ref_norm);
            mx::synchronize();

            const float* ref_ptr = ref_norm.data<float>();
            const uint32_t bits_a = f32_bits(ref_ptr[static_cast<size_t>(kRowA) * stride_d]);
            const uint32_t bits_b = f32_bits(ref_ptr[static_cast<size_t>(kRowB) * stride_d]);
            if (bits_a == bits_b) {
                continue;
            }

            bool all_caps_full = true;
            for (int k = 0; k < kCapRows; ++k) {
                if (f32_bits(ref_ptr[static_cast<size_t>(k) * stride_d]) != bits_b) {
                    all_caps_full = false;
                    break;
                }
            }
            if (!all_caps_full) {
                ok = false;
                break;
            }

            std::vector<float> gain_vals(stride_d, 1.0f);
            std::vector<float> shift_vals(stride_d, 0.0f);
            gain_vals[0] = 65536.0f;
            shift_vals[0] = -65536.0f * ref_ptr[static_cast<size_t>(kRowB) * stride_d];
            const Array gain = Array(gain_vals.data(), {1, d}, mx::float32);
            const Array shift = Array(shift_vals.data(), {1, d}, mx::float32);
            const Array ref_out = mx::contiguous(mx::astype(gain * ref_norm + shift, mx::bfloat16));
            const Array got_out = mx::contiguous(
                rms_adaln_cast_launch(x_probe, nw, gain, shift, kProbeEps, mx::bfloat16));
            mx::eval(ref_out, got_out);
            mx::synchronize();
            ok = ref_out.shape() == got_out.shape() &&
                 ref_out.dtype() == got_out.dtype() &&
                 ref_out.nbytes() == got_out.nbytes() &&
                 std::memcmp(ref_out.data<void>(), got_out.data<void>(), ref_out.nbytes()) == 0;
            break;
        }
    } catch (...) {
        ok = false;
    }
    std::lock_guard<std::mutex> lock(cache_mu);
    cache[d] = ok;
    return ok;
}

void pipe_stage_step(std::vector<Array>& prev_roots, std::vector<Array> cur) {
    vf::async_eval(cur);
    ++g_dit_pipe_stage_steps;
    if (!prev_roots.empty()) {
        mx::eval(prev_roots);
    }
    prev_roots = std::move(cur);
}

inline constexpr auto krea2_qk_norm_rope_header = R"metal(
#include <metal_stdlib>
using namespace metal;

inline float vf_krea2_rope_sub(float a, float b, float c, float d) {
#pragma clang fp contract(off)
    return a * b - c * d;
}

inline float vf_krea2_rope_add(float a, float b, float c, float d) {
#pragma clang fp contract(off)
    return a * b + c * d;
}
)metal";

inline constexpr auto krea2_qk_norm_rope_3d_source = R"metal(
#pragma clang fp reassociate(off)
const uint lid = thread_position_in_threadgroup.x;
const uint y_idx = threadgroup_position_in_grid.y;
const uint row = threadgroup_position_in_grid.z;
const uint L = uint(q_shape[0]);
const uint HQ = uint(q_shape[1]);
const uint HKV = uint(k_shape[1]);
const bool is_k = y_idx >= HQ;
const uint head = is_k ? (y_idx - HQ) : y_idx;
const uint H = is_k ? HKV : HQ;
constexpr uint ACTIVE_THREADS = uint(D) / 4u;
const uint base = lid * 4u;

float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
float sum = 0.0f;
if (lid < ACTIVE_THREADS) {
    const size_t x_off = (size_t(row) * size_t(H) + size_t(head)) * size_t(D) + size_t(base);
    const device T* in_ptr = (is_k ? k : q) + x_off;
    for (uint i = 0u; i < 4u; ++i) {
        const float v = float(in_ptr[i]);
        vals[i] = v;
        sum += v * v;
    }
}
sum = simd_sum(sum);
const float inv = metal::precise::rsqrt(sum * (1.0f / float(D)) + norm_eps);

if (lid < ACTIVE_THREADS) {
    const device WT* w_ptr = (is_k ? k_w : q_w) + base;
    T normed_t[4];
    for (uint i = 0u; i < 4u; ++i) {
        const float wv = 1.0f + float(w_ptr[i]);
        normed_t[i] = T((vals[i] * inv) * wv);
    }

    const size_t out_off = OUT_BHLD == 1
        ? (size_t(head) * size_t(L) + size_t(row)) * size_t(D) + size_t(base)
        : (size_t(row) * size_t(H) + size_t(head)) * size_t(D) + size_t(base);
    device T* dst = (is_k ? k_out : q_out) + out_off;

    if (row < uint(l_txt)) {
        for (uint i = 0u; i < 4u; ++i) {
            dst[i] = normed_t[i];
        }
    } else {
        const size_t cs_base = size_t(row - uint(l_txt)) * size_t(uint(D) / 2u) + size_t(lid * 2u);
        for (uint p = 0u; p < 2u; ++p) {
            const float a = float(normed_t[2u * p]);
            const float b = float(normed_t[2u * p + 1u]);
            const float c = cosine[cs_base + size_t(p)];
            const float s = sine[cs_base + size_t(p)];
            dst[2u * p] = T(vf_krea2_rope_sub(a, c, b, s));
            dst[2u * p + 1u] = T(vf_krea2_rope_add(b, c, a, s));
        }
    }
}
)metal";

bool is_supported_qk_dtype(mx::Dtype dt) {
    return dt == mx::float32 || dt == mx::bfloat16 || dt == mx::float16;
}

bool qk_zero_center_norm_3d_interleaved_rope_supported(
    const Array& q,
    const Array& k,
    const Array& q_norm_scale,
    const Array& k_norm_scale,
    const Rope3DTable& rope,
    int l_txt) {
    if (q.ndim() != 3 || k.ndim() != 3 || q.shape(0) != k.shape(0) || q.shape(2) != k.shape(2)) {
        return false;
    }
    const int seq = q.shape(0);
    const int dh = q.shape(2);
    if (q.shape(1) <= 0 || k.shape(1) <= 0 || (dh != 32 && dh != 64 && dh != 128)) {
        return false;
    }
    if (!is_supported_qk_dtype(q.dtype()) || k.dtype() != q.dtype()) {
        return false;
    }
    if (q_norm_scale.ndim() != 1 || k_norm_scale.ndim() != 1 ||
        q_norm_scale.shape(0) != dh || k_norm_scale.shape(0) != dh ||
        !is_supported_qk_dtype(q_norm_scale.dtype()) || k_norm_scale.dtype() != q_norm_scale.dtype()) {
        return false;
    }
    if (l_txt < 0 || l_txt > seq) {
        return false;
    }
    const int l_img = seq - l_txt;
    if (rope.half_dim != dh / 2 ||
        rope.cos.ndim() != 3 || rope.sin.ndim() != 3 ||
        rope.cos.shape(0) != l_img || rope.sin.shape(0) != l_img ||
        rope.cos.shape(1) != 1 || rope.sin.shape(1) != 1 ||
        rope.cos.shape(2) != rope.half_dim || rope.sin.shape(2) != rope.half_dim ||
        rope.cos.dtype() != mx::float32 || rope.sin.dtype() != mx::float32) {
        return false;
    }
    return true;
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
    if (vf::image_proj::is_int8_convrot_layer(w, prefix) ||
        vf::image_proj::is_fp8_layer(w, prefix) ||
        vf::image_proj::is_fp4_layer(w, prefix)) {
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

inline constexpr auto krea2_h256_nr8_header = R"metal(
#include <metal_stdlib>
using namespace metal;

template <typename T> struct vf_krea2_packed4;
template <> struct vf_krea2_packed4<bfloat> { using type = packed_bfloat4; };
template <> struct vf_krea2_packed4<half> { using type = packed_half4; };
template <> struct vf_krea2_packed4<float> { using type = packed_float4; };

inline void vf_krea2_h4_reg(thread float& a0, thread float& a1, thread float& a2, thread float& a3) {
    #pragma clang fp reassociate(off) contract(off)
    const float s01 = a0 + a1;
    const float s23 = a2 + a3;
    const float sum4 = s01 + s23;
    const float r0 = sum4 - 2.0f * a3;
    const float r1 = sum4 - 2.0f * a2;
    const float r2 = sum4 - 2.0f * a1;
    const float r3 = sum4 - 2.0f * a0;
    a0 = r0;
    a1 = r1;
    a2 = r2;
    a3 = r3;
}

inline void vf_krea2_h256_sg_nr8(thread float h[8], thread bool& local_nonfinite, thread float& local_amax) {
    #pragma clang fp reassociate(off) contract(off)
    #pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i) {
        if (!isfinite(h[i])) {
            local_nonfinite = true;
        }
    }
    // Pass 0 (stride 1): within each 4-element register group.
    vf_krea2_h4_reg(h[0], h[1], h[2], h[3]);
    vf_krea2_h4_reg(h[4], h[5], h[6], h[7]);

    // Pass 1 (stride 4): pair h[k], h[k+4] with lane^1.
    #pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) {
        const float s01 = h[k] + h[k + 4];
        const float sum4 = s01 + simd_shuffle_xor(s01, ushort(1u));
        const float mate_lo = simd_shuffle_xor(h[k], ushort(1u));
        const float mate_hi = simd_shuffle_xor(h[k + 4], ushort(1u));
        h[k] = sum4 - 2.0f * mate_hi;
        h[k + 4] = sum4 - 2.0f * mate_lo;
    }

    // Pass 2 (stride 16 = lane xor 2, 4, 6) and Pass 3 (stride 64 = lane xor 8, 16, 24).
    #pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i) {
        float v = h[i];
        {
            const float s01 = v + simd_shuffle_xor(v, ushort(2u));
            const float sum4 = s01 + simd_shuffle_xor(s01, ushort(4u));
            const float opp = simd_shuffle_xor(v, ushort(6u));
            v = sum4 - 2.0f * opp;
        }
        {
            const float s01 = v + simd_shuffle_xor(v, ushort(8u));
            const float sum4 = s01 + simd_shuffle_xor(s01, ushort(16u));
            const float opp = simd_shuffle_xor(v, ushort(24u));
            v = (sum4 - 2.0f * opp) * 0.0625f;
        }
        h[i] = v;
        if (!isfinite(v)) {
            local_nonfinite = true;
        } else {
            local_amax = fmax(local_amax, fabs(v));
        }
    }
}
)metal";

inline constexpr auto krea2_swiglu_h256_nr8_source = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    using P4 = typename vf_krea2_packed4<IN_T>::type;
    const int groups = params[0];
    const size_t width = size_t(groups) * 256ul;
    const size_t row = size_t(threadgroup_position_in_grid.y);
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const size_t row_base = row * width;

    float saved[ITERS][8];
    float local_amax = 0.0f;
    bool local_nonfinite = false;

    #pragma clang loop unroll(full)
    for (int it = 0; it < ITERS; ++it) {
        const int g = int(sg) + it * 32;
        if (g < groups) {
            const size_t col = size_t(g) * 256ul + size_t(lane) * 8ul;
            const size_t off0 = row_base + col;
            {
                const P4 g0 = *reinterpret_cast<const device P4*>(gate + off0);
                const P4 u0 = *reinterpret_cast<const device P4*>(up + off0);
                const IN_T gv[4] = {g0.x, g0.y, g0.z, g0.w};
                const IN_T uv[4] = {u0.x, u0.y, u0.z, u0.w};
                #pragma clang loop unroll(full)
                for (int i = 0; i < 4; ++i) {
                    const IN_T gi = gv[i];
                    const auto sy = 1 / (1 + metal::precise::exp(metal::abs(gi)));
                    const IN_T sig = (gi < IN_T(0)) ? sy : (IN_T(1) - sy);
                    const IN_T silu_g = gi * sig;
                    saved[it][i] = float(OUT_T(silu_g * uv[i]));
                }
            }
            {
                const P4 g1 = *reinterpret_cast<const device P4*>(gate + off0 + 4ul);
                const P4 u1 = *reinterpret_cast<const device P4*>(up + off0 + 4ul);
                const IN_T gv[4] = {g1.x, g1.y, g1.z, g1.w};
                const IN_T uv[4] = {u1.x, u1.y, u1.z, u1.w};
                #pragma clang loop unroll(full)
                for (int i = 0; i < 4; ++i) {
                    const IN_T gi = gv[i];
                    const auto sy = 1 / (1 + metal::precise::exp(metal::abs(gi)));
                    const IN_T sig = (gi < IN_T(0)) ? sy : (IN_T(1) - sy);
                    const IN_T silu_g = gi * sig;
                    saved[it][4 + i] = float(OUT_T(silu_g * uv[i]));
                }
            }
            vf_krea2_h256_sg_nr8(saved[it], local_nonfinite, local_amax);
        }
    }

    const float sg_max = simd_max(local_amax);
    const bool sg_nf = simd_any(local_nonfinite);
    threadgroup float tg_max[32];
    if (lane == 0u) {
        tg_max[sg] = sg_nf ? INFINITY : sg_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float amax = simd_max(tg_max[lane]);
    const bool row_nonfinite = !isfinite(amax);
    const float scale = row_nonfinite ? NAN : fmax(amax / 127.0f, 1e-12f);
    const float inv_scale = row_nonfinite ? 0.0f : (1.0f / scale);

    #pragma clang loop unroll(full)
    for (int it = 0; it < ITERS; ++it) {
        const int g = int(sg) + it * 32;
        if (g < groups) {
            const size_t col = size_t(g) * 256ul + size_t(lane) * 8ul;
            const size_t off0 = row_base + col;
            int8_t qv[8];
            #pragma clang loop unroll(full)
            for (int i = 0; i < 8; ++i) {
                const float qf = row_nonfinite
                    ? 0.0f
                    : clamp(rint(saved[it][i] * inv_scale), -127.0f, 127.0f);
                qv[i] = int8_t(int(qf));
            }
            *reinterpret_cast<device packed_char4*>(out_q + off0) =
                packed_char4(qv[0], qv[1], qv[2], qv[3]);
            *reinterpret_cast<device packed_char4*>(out_q + off0 + 4ul) =
                packed_char4(qv[4], qv[5], qv[6], qv[7]);
        }
    }
    if (sg == 0u && lane == 0u) {
        out_scale[row] = scale;
    }
)metal";

inline constexpr auto krea2_rms_adaln_h256_nr8_source = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    using P4 = typename vf_krea2_packed4<IN_T>::type;
    const int groups = params[0];
    const float eps = as_type<float>(params[3]);
    const size_t width = size_t(groups) * 256ul;
    const size_t row = size_t(threadgroup_position_in_grid.y);
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const size_t row_base = row * width;

    threadgroup float sums[32];
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < (32u / uint(SG_COUNT)); ++s) {
        const uint orig_sg = sg + s * uint(SG_COUNT);
        const uint orig_tid = orig_sg * 32u + lane;
        float squares = 0.0f;
        for (size_t base = size_t(orig_tid) * 4ul; base < width; base += 4096ul) {
            const P4 xv = *reinterpret_cast<const device P4*>(x + row_base + base);
            const float f0 = float(xv.x);
            const float f1 = float(xv.y);
            const float f2 = float(xv.z);
            const float f3 = float(xv.w);
            squares = metal::fma(f0, f0, squares);
            squares = metal::fma(f1, f1, squares);
            squares = metal::fma(f2, f2, squares);
            squares = metal::fma(f3, f3, squares);
        }
        const float sg_squares = simd_sum(squares);
        if (lane == 0u) {
            sums[orig_sg] = sg_squares;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sum = simd_sum(sums[lane]);
    const float inverse_rms = metal::precise::rsqrt(sum / float(width) + eps);

    float saved[ITERS][8];
    float local_amax = 0.0f;
    bool local_nonfinite = false;

    #pragma clang loop unroll(full)
    for (int it = 0; it < ITERS; ++it) {
        const int g = int(sg) + it * SG_COUNT;
        if (g < groups) {
            const size_t col = size_t(g) * 256ul + size_t(lane) * 8ul;
            const size_t off0 = row_base + col;
            {
                const P4 x0 = *reinterpret_cast<const device P4*>(x + off0);
                const packed_float4 w0 = *reinterpret_cast<const device packed_float4*>(weight + col);
                const packed_float4 g0 = *reinterpret_cast<const device packed_float4*>(gain + col);
                const packed_float4 s0 = *reinterpret_cast<const device packed_float4*>(shift + col);
                saved[it][0] = float(OUT_T(g0.x * ((float(x0.x) * inverse_rms) * w0.x) + s0.x));
                saved[it][1] = float(OUT_T(g0.y * ((float(x0.y) * inverse_rms) * w0.y) + s0.y));
                saved[it][2] = float(OUT_T(g0.z * ((float(x0.z) * inverse_rms) * w0.z) + s0.z));
                saved[it][3] = float(OUT_T(g0.w * ((float(x0.w) * inverse_rms) * w0.w) + s0.w));
            }
            {
                const P4 x1 = *reinterpret_cast<const device P4*>(x + off0 + 4ul);
                const packed_float4 w1 = *reinterpret_cast<const device packed_float4*>(weight + col + 4ul);
                const packed_float4 g1 = *reinterpret_cast<const device packed_float4*>(gain + col + 4ul);
                const packed_float4 s1 = *reinterpret_cast<const device packed_float4*>(shift + col + 4ul);
                saved[it][4] = float(OUT_T(g1.x * ((float(x1.x) * inverse_rms) * w1.x) + s1.x));
                saved[it][5] = float(OUT_T(g1.y * ((float(x1.y) * inverse_rms) * w1.y) + s1.y));
                saved[it][6] = float(OUT_T(g1.z * ((float(x1.z) * inverse_rms) * w1.z) + s1.z));
                saved[it][7] = float(OUT_T(g1.w * ((float(x1.w) * inverse_rms) * w1.w) + s1.w));
            }
            vf_krea2_h256_sg_nr8(saved[it], local_nonfinite, local_amax);
        }
    }

    const float sg_max = simd_max(local_amax);
    const bool sg_nf = simd_any(local_nonfinite);
    threadgroup float tg_max[SG_COUNT];
    if (lane == 0u) {
        tg_max[sg] = sg_nf ? INFINITY : sg_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float amax = simd_max(lane < uint(SG_COUNT) ? tg_max[lane] : 0.0f);
    const bool row_nonfinite = !isfinite(amax);
    const float scale = row_nonfinite ? NAN : fmax(amax / 127.0f, 1e-12f);
    const float inv_scale = row_nonfinite ? 0.0f : (1.0f / scale);

    #pragma clang loop unroll(full)
    for (int it = 0; it < ITERS; ++it) {
        const int g = int(sg) + it * SG_COUNT;
        if (g < groups) {
            const size_t col = size_t(g) * 256ul + size_t(lane) * 8ul;
            const size_t off0 = row_base + col;
            int8_t qv[8];
            #pragma clang loop unroll(full)
            for (int i = 0; i < 8; ++i) {
                const float qf = row_nonfinite
                    ? 0.0f
                    : clamp(rint(saved[it][i] * inv_scale), -127.0f, 127.0f);
                qv[i] = int8_t(int(qf));
            }
            *reinterpret_cast<device packed_char4*>(out_q + off0) =
                packed_char4(qv[0], qv[1], qv[2], qv[3]);
            *reinterpret_cast<device packed_char4*>(out_q + off0 + 4ul) =
                packed_char4(qv[4], qv[5], qv[6], qv[7]);
        }
    }
    if (sg == 0u && lane == 0u) {
        out_scale[row] = scale;
    }
)metal";

inline constexpr auto krea2_zero_center_rms_h256_nr8_source = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    using P4 = typename vf_krea2_packed4<IN_T>::type;
    using WP4 = typename vf_krea2_packed4<WT>::type;
    const int groups = params[0];
    const float eps = as_type<float>(params[3]);
    const size_t width = size_t(groups) * 256ul;
    const size_t row = size_t(threadgroup_position_in_grid.y);
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const size_t row_base = row * width;

    threadgroup float sums[32];
    #pragma clang loop unroll(full)
    for (uint s = 0u; s < (32u / uint(SG_COUNT)); ++s) {
        const uint orig_sg = sg + s * uint(SG_COUNT);
        const uint orig_tid = orig_sg * 32u + lane;
        float squares = 0.0f;
        for (size_t base = size_t(orig_tid) * 4ul; base < width; base += 4096ul) {
            const P4 xv = *reinterpret_cast<const device P4*>(x + row_base + base);
            const float f0 = float(xv.x);
            const float f1 = float(xv.y);
            const float f2 = float(xv.z);
            const float f3 = float(xv.w);
            squares = metal::fma(f0, f0, squares);
            squares = metal::fma(f1, f1, squares);
            squares = metal::fma(f2, f2, squares);
            squares = metal::fma(f3, f3, squares);
        }
        const float sg_squares = simd_sum(squares);
        if (lane == 0u) {
            sums[orig_sg] = sg_squares;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sum = simd_sum(sums[lane]);
    const float inverse_rms = metal::precise::rsqrt(sum / float(width) + eps);

    float saved[ITERS][8];
    float local_amax = 0.0f;
    bool local_nonfinite = false;

    #pragma clang loop unroll(full)
    for (int it = 0; it < ITERS; ++it) {
        const int g = int(sg) + it * SG_COUNT;
        if (g < groups) {
            const size_t col = size_t(g) * 256ul + size_t(lane) * 8ul;
            const size_t off0 = row_base + col;
            {
                const P4 x0 = *reinterpret_cast<const device P4*>(x + off0);
                const WP4 w0 = *reinterpret_cast<const device WP4*>(scale_w + col);
                saved[it][0] = float(OUT_T((float(x0.x) * inverse_rms) * (1.0f + float(w0.x))));
                saved[it][1] = float(OUT_T((float(x0.y) * inverse_rms) * (1.0f + float(w0.y))));
                saved[it][2] = float(OUT_T((float(x0.z) * inverse_rms) * (1.0f + float(w0.z))));
                saved[it][3] = float(OUT_T((float(x0.w) * inverse_rms) * (1.0f + float(w0.w))));
            }
            {
                const P4 x1 = *reinterpret_cast<const device P4*>(x + off0 + 4ul);
                const WP4 w1 = *reinterpret_cast<const device WP4*>(scale_w + col + 4ul);
                saved[it][4] = float(OUT_T((float(x1.x) * inverse_rms) * (1.0f + float(w1.x))));
                saved[it][5] = float(OUT_T((float(x1.y) * inverse_rms) * (1.0f + float(w1.y))));
                saved[it][6] = float(OUT_T((float(x1.z) * inverse_rms) * (1.0f + float(w1.z))));
                saved[it][7] = float(OUT_T((float(x1.w) * inverse_rms) * (1.0f + float(w1.w))));
            }
            vf_krea2_h256_sg_nr8(saved[it], local_nonfinite, local_amax);
        }
    }

    const float sg_max = simd_max(local_amax);
    const bool sg_nf = simd_any(local_nonfinite);
    threadgroup float tg_max[SG_COUNT];
    if (lane == 0u) {
        tg_max[sg] = sg_nf ? INFINITY : sg_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float amax = simd_max(lane < uint(SG_COUNT) ? tg_max[lane] : 0.0f);
    const bool row_nonfinite = !isfinite(amax);
    const float scale = row_nonfinite ? NAN : fmax(amax / 127.0f, 1e-12f);
    const float inv_scale = row_nonfinite ? 0.0f : (1.0f / scale);

    #pragma clang loop unroll(full)
    for (int it = 0; it < ITERS; ++it) {
        const int g = int(sg) + it * SG_COUNT;
        if (g < groups) {
            const size_t col = size_t(g) * 256ul + size_t(lane) * 8ul;
            const size_t off0 = row_base + col;
            int8_t qv[8];
            #pragma clang loop unroll(full)
            for (int i = 0; i < 8; ++i) {
                const float qf = row_nonfinite
                    ? 0.0f
                    : clamp(rint(saved[it][i] * inv_scale), -127.0f, 127.0f);
                qv[i] = int8_t(int(qf));
            }
            *reinterpret_cast<device packed_char4*>(out_q + off0) =
                packed_char4(qv[0], qv[1], qv[2], qv[3]);
            *reinterpret_cast<device packed_char4*>(out_q + off0 + 4ul) =
                packed_char4(qv[4], qv[5], qv[6], qv[7]);
        }
    }
    if (sg == 0u && lane == 0u) {
        out_scale[row] = scale;
    }
)metal";

bool krea2_h256_nr8_dtype_supported(mx::Dtype dt) noexcept {
    return dt == mx::bfloat16 || dt == mx::float16 || dt == mx::float32;
}

} // namespace

uint64_t krea2_swiglu_h256_nr8_dispatch_count() noexcept {
    return g_krea2_swiglu_h256_nr8_dispatches.load(std::memory_order_relaxed);
}

uint64_t krea2_rms_adaln_h256_nr8_dispatch_count() noexcept {
    return g_krea2_rms_adaln_h256_nr8_dispatches.load(std::memory_order_relaxed);
}

uint64_t krea2_zero_center_rms_h256_nr8_dispatch_count() noexcept {
    return g_krea2_zero_center_rms_h256_nr8_dispatches.load(std::memory_order_relaxed);
}

vf::image_proj::RotatedQuantActivation krea2_swiglu_rotate_quantize_h256(
    const Array& gate, const Array& up, mx::Dtype out_dtype) {
    if (gate.ndim() < 1 || gate.shape() != up.shape()) {
        return vf::image_proj::swiglu_rotate_quantize_h256(gate, up, out_dtype);
    }
    const int k = gate.shape(-1);
    if (k <= 0 || (k % 256) != 0) {
        return vf::image_proj::swiglu_rotate_quantize_h256(gate, up, out_dtype);
    }
    const int groups = k / 256;
    const size_t rows_sz = gate.size() / static_cast<size_t>(k);
    if (mx::default_device() != mx::Device::gpu || !krea2_h256_nr8_enabled() ||
        rows_sz == 0 || rows_sz > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
        groups > 64 || gate.dtype() != up.dtype() ||
        !krea2_h256_nr8_dtype_supported(gate.dtype()) ||
        !krea2_h256_nr8_dtype_supported(out_dtype)) {
        return vf::image_proj::swiglu_rotate_quantize_h256(gate, up, out_dtype);
    }
    const int rows = static_cast<int>(rows_sz);
    const int iters = (groups + 31) / 32;
    const Array gate_2d = gate.ndim() == 2 ? gate : mx::reshape(gate, {rows, k});
    const Array up_2d = up.ndim() == 2 ? up : mx::reshape(up, {rows, k});
    const int32_t params_data[8] = {groups, rows, k, 0, 0, 0, 0, 0};
    const Array params(params_data, {8}, mx::int32);

    static const auto kernel = vf::metal_kernel(
        "vf_krea2_swiglu_rot_quant_h256_nr8",
        {"gate", "up", "params"},
        {"out_q", "out_scale"},
        krea2_swiglu_h256_nr8_source,
        krea2_h256_nr8_header,
        true);
    auto outs = kernel(
        {gate_2d, up_2d, params},
        {{rows, k}, {rows}},
        {mx::int8, mx::float32},
        {1024, rows, 1},
        {1024, 1, 1},
        {{"ITERS", iters}, {"IN_T", gate.dtype()}, {"OUT_T", out_dtype}},
        std::nullopt,
        false,
        {});
    g_krea2_swiglu_h256_nr8_dispatches.fetch_add(1, std::memory_order_relaxed);

    mx::Shape sshape = gate.shape();
    sshape.back() = 1;
    vf::image_proj::RotatedQuantActivation out;
    out.x_q = gate.ndim() == 2 ? std::move(outs[0]) : mx::reshape(outs[0], gate.shape());
    out.x_scale = mx::reshape(outs[1], sshape);
    return out;
}

vf::image_proj::RotatedQuantActivation krea2_rms_adaln_rotate_quantize_h256(
    const Array& x,
    const Array& weight,
    const Array& gain,
    const Array& shift,
    float eps,
    const Array& modulated) {
    if (mx::default_device() != mx::Device::gpu || !krea2_h256_nr8_enabled() ||
        x.ndim() != 2 || x.shape() != modulated.shape() || x.size() == 0 ||
        x.shape(1) <= 0 || (x.shape(1) % 256) != 0 || x.shape(1) > 8192 ||
        !krea2_h256_nr8_dtype_supported(x.dtype()) ||
        !krea2_h256_nr8_dtype_supported(modulated.dtype()) ||
        weight.ndim() != 1 || weight.shape(0) != x.shape(1) || weight.dtype() != mx::float32 ||
        gain.size() != static_cast<size_t>(x.shape(1)) || shift.shape() != gain.shape() ||
        gain.dtype() != mx::float32 || shift.dtype() != mx::float32 ||
        !rms_adaln_cast_wide_qualified(x.shape(1))) {
        return vf::image_proj::rms_modulate_rotate_quantize_h256(
            x, weight, gain, shift, eps, modulated);
    }
    const int rows = x.shape(0);
    const int width = x.shape(1);
    const int groups = width / 256;
    const int sg_count = (groups <= 24) ? 8 : 16;
    const int threads = sg_count * 32;
    const int iters = (groups + sg_count - 1) / sg_count;
    int32_t eps_bits = 0;
    std::memcpy(&eps_bits, &eps, sizeof(eps_bits));
    const int32_t params_data[8] = {groups, rows, width, eps_bits, 0, 0, 0, 0};
    const Array params(params_data, {8}, mx::int32);
    const Array gain_1d = gain.ndim() == 1 ? gain : mx::reshape(gain, {width});
    const Array shift_1d = shift.ndim() == 1 ? shift : mx::reshape(shift, {width});

    static const auto kernel = vf::metal_kernel(
        "vf_krea2_rms_adaln_rot_quant_h256_nr8",
        {"x", "params", "weight", "gain", "shift"},
        {"out_q", "out_scale"},
        krea2_rms_adaln_h256_nr8_source,
        krea2_h256_nr8_header,
        true);
    auto outs = kernel(
        {x, params, weight, gain_1d, shift_1d},
        {{rows, width}, {rows, 1}},
        {mx::int8, mx::float32},
        {threads, rows, 1},
        {threads, 1, 1},
        {{"SG_COUNT", sg_count}, {"ITERS", iters}, {"IN_T", x.dtype()}, {"OUT_T", modulated.dtype()}},
        std::nullopt,
        false,
        {});
    g_krea2_rms_adaln_h256_nr8_dispatches.fetch_add(1, std::memory_order_relaxed);

    vf::image_proj::RotatedQuantActivation result;
    result.x_q = std::move(outs[0]);
    result.x_scale = std::move(outs[1]);
    result.x_orig = modulated;
    return result;
}

bool krea2_zero_center_rms_h256_supported(const Array& x, const Array& scale_w) {
    if (mx::default_device() != mx::Device::gpu || !krea2_h256_nr8_enabled() ||
        x.ndim() < 1 || x.size() == 0) {
        return false;
    }
    const int d = x.shape(-1);
    if (d <= 0 || (d % 256) != 0 || d > 8192) {
        return false;
    }
    const size_t rows_sz = x.size() / static_cast<size_t>(d);
    if (rows_sz == 0 || rows_sz > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        return false;
    }
    return krea2_h256_nr8_dtype_supported(x.dtype()) &&
           scale_w.ndim() == 1 && scale_w.shape(0) == d &&
           krea2_h256_nr8_dtype_supported(scale_w.dtype()) &&
           rms_adaln_cast_wide_qualified(d);
}

vf::image_proj::RotatedQuantActivation krea2_zero_center_rms_rotate_quantize_h256(
    const Array& x,
    const Array& scale_w,
    float eps,
    const Array& x_orig) {
    if (!krea2_zero_center_rms_h256_supported(x, scale_w) || x.shape() != x_orig.shape() ||
        x.dtype() != x_orig.dtype()) {
        const Array h = zero_center_rms_norm(x, scale_w, eps);
        auto q = vf::image_proj::rotate_quantize_h256(h);
        q.x_orig = h;
        return q;
    }
    const int d = x.shape(-1);
    const int groups = d / 256;
    const int rows = static_cast<int>(x.size() / static_cast<size_t>(d));
    const int sg_count = (groups <= 24) ? 8 : 16;
    const int threads = sg_count * 32;
    const int iters = (groups + sg_count - 1) / sg_count;
    int32_t eps_bits = 0;
    std::memcpy(&eps_bits, &eps, sizeof(eps_bits));
    const int32_t params_data[8] = {groups, rows, d, eps_bits, 0, 0, 0, 0};
    const Array params(params_data, {8}, mx::int32);
    const Array x_2d = x.ndim() == 2 ? x : mx::reshape(x, {rows, d});

    static const auto kernel = vf::metal_kernel(
        "vf_krea2_zero_center_rms_rot_quant_h256_nr8",
        {"x", "scale_w", "params"},
        {"out_q", "out_scale"},
        krea2_zero_center_rms_h256_nr8_source,
        krea2_h256_nr8_header,
        true);
    auto outs = kernel(
        {x_2d, scale_w, params},
        {{rows, d}, {rows}},
        {mx::int8, mx::float32},
        {threads, rows, 1},
        {threads, 1, 1},
        {{"SG_COUNT", sg_count}, {"ITERS", iters}, {"IN_T", x.dtype()}, {"WT", scale_w.dtype()}, {"OUT_T", x.dtype()}},
        std::nullopt,
        false,
        {});
    g_krea2_zero_center_rms_h256_nr8_dispatches.fetch_add(1, std::memory_order_relaxed);

    mx::Shape sshape = x.shape();
    sshape.back() = 1;
    vf::image_proj::RotatedQuantActivation result;
    result.x_q = x.ndim() == 2 ? std::move(outs[0]) : mx::reshape(outs[0], x.shape());
    result.x_scale = mx::reshape(outs[1], sshape);
    result.x_orig = x_orig;
    return result;
}

namespace {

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
        const std::string qk = blk + ".attn.wq";
        const std::string kk = blk + ".attn.wk";
        const std::string vk = blk + ".attn.wv";
        const std::string gk = blk + ".attn.gate";
        const bool q_i8 = vf::image_proj::is_int8_convrot_layer(w, qk);
        const bool k_i8 = vf::image_proj::is_int8_convrot_layer(w, kk);
        const bool v_i8 = vf::image_proj::is_int8_convrot_layer(w, vk);
        const bool g_i8 = vf::image_proj::is_int8_convrot_layer(w, gk);
        const bool any_i8 = q_i8 || k_i8 || v_i8 || g_i8;
        const bool all_i8 = q_i8 && k_i8 && v_i8 && g_i8;
        const bool any_lora = !find_loras(loras, qk).empty() ||
            !find_loras(loras, kk).empty() ||
            !find_loras(loras, vk).empty() ||
            !find_loras(loras, gk).empty();
        const auto& prenorm_scale = w.get(blk + ".prenorm.scale");
        const bool can_fused = any_i8 && krea2_zero_center_rms_h256_supported(x, prenorm_scale);
        const bool skip_h = all_i8 && !any_lora && can_fused;
        Array h = x;
        if (!skip_h) {
            h = zero_center_rms_norm(x, prenorm_scale, norm_eps);
        }
        std::optional<vf::image_proj::RotatedQuantActivation> qh;
        if (any_i8) {
            if (can_fused) {
                qh.emplace(krea2_zero_center_rms_rotate_quantize_h256(
                    x, prenorm_scale, norm_eps, h));
            } else {
                qh.emplace(vf::image_proj::rotate_quantize_h256(h));
            }
        }
        const auto* shared = qh ? &*qh : nullptr;
        auto q = mx::reshape(linear_typed_shared(h, shared, w, qk, loras),
                             {batch, seq, num_heads, head_dim});
        auto k = mx::reshape(linear_typed_shared(h, shared, w, kk, loras),
                             {batch, seq, num_kv_heads, head_dim});
        const auto v = mx::reshape(linear_typed_shared(h, shared, w, vk, loras),
                                   {batch, seq, num_kv_heads, head_dim});
        const auto gate_raw = linear_typed_shared(h, shared, w, gk, loras);

        q = zero_center_rms_norm(q, w.get(blk + ".attn.qnorm.scale"), norm_eps);
        k = zero_center_rms_norm(k, w.get(blk + ".attn.knorm.scale"), norm_eps);

        const auto attn = mx::fast::scaled_dot_product_attention(
            pack(q), pack(k), pack(v), attn_scale, -1, "", std::nullopt, std::nullopt);
        const auto attn_flat = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}),
                                           {batch, seq, num_heads * head_dim});
        const std::string wok = blk + ".attn.wo";
        if (krea2_fused_quant_enabled() && find_loras(loras, wok).empty() &&
            vf::image_proj::is_int8_convrot_layer(w, wok)) {
            const auto qwo = vf::image_proj::sig_gate_rotate_quantize_h256(
                attn_flat, gate_raw, attn_flat.dtype());
            x = x + vf::image_proj::linear_w8a8(qwo, w, wok, attn_flat.dtype());
        } else {
            x = x + linear_typed(attn_sig_gate_fused(attn_flat, gate_raw), w, wok, loras);
        }
    }

    // 2. SwiGLU FFN
    {
        const std::string fg = blk + ".mlp.gate";
        const std::string fu = blk + ".mlp.up";
        const bool fg_i8 = vf::image_proj::is_int8_convrot_layer(w, fg);
        const bool fu_i8 = vf::image_proj::is_int8_convrot_layer(w, fu);
        const bool any_i8 = fg_i8 || fu_i8;
        const bool all_i8 = fg_i8 && fu_i8;
        const bool any_lora = !find_loras(loras, fg).empty() ||
            !find_loras(loras, fu).empty();
        const auto& postnorm_scale = w.get(blk + ".postnorm.scale");
        const bool can_fused = any_i8 && krea2_zero_center_rms_h256_supported(x, postnorm_scale);
        const bool skip_u = all_i8 && !any_lora && can_fused;
        Array u = x;
        if (!skip_u) {
            u = zero_center_rms_norm(x, postnorm_scale, norm_eps);
        }
        std::optional<vf::image_proj::RotatedQuantActivation> qh;
        if (any_i8) {
            if (can_fused) {
                qh.emplace(krea2_zero_center_rms_rotate_quantize_h256(
                    x, postnorm_scale, norm_eps, u));
            } else {
                qh.emplace(vf::image_proj::rotate_quantize_h256(u));
            }
        }
        const auto* shared = qh ? &*qh : nullptr;
        const auto gate_raw = linear_typed_shared(u, shared, w, fg, loras);
        const auto up = linear_typed_shared(u, shared, w, fu, loras);
        const std::string fdk = blk + ".mlp.down";
        if (krea2_fused_quant_enabled() && find_loras(loras, fdk).empty() &&
            vf::image_proj::is_int8_convrot_layer(w, fdk)) {
            const auto qff = krea2_swiglu_rotate_quantize_h256(
                gate_raw, up, gate_raw.dtype());
            x = x + vf::image_proj::linear_w8a8(qff, w, fdk, gate_raw.dtype());
        } else {
            x = x + linear_typed(swiglu_fused(gate_raw, up), w, fdk, loras);
        }
    }
    return x;
}

// Copies an unevaluated load so that evaluating the copy reads the file again
// and leaves the source unevaluated.
Array fresh_load(const Array& source) {
    return Array(source.shape(), source.dtype(), source.primitive_ptr(), source.inputs());
}

bool is_unevaluated_load(const Array& a) {
    return a.has_primitive() && !a.is_available() && a.inputs().empty() &&
        std::string_view(a.primitive().name()) == "Load";
}

std::string block_prefix(int layer) {
    return "blocks." + std::to_string(layer) + ".";
}

bool is_block_weight(std::string_view key, std::string_view prefix) {
    return starts_with(key, prefix) && ends_with(key, ".weight");
}

std::optional<int> parse_block_layer_index(std::string_view prefix) {
    if (!starts_with(prefix, "blocks.")) return std::nullopt;
    const std::string_view rest = prefix.substr(7);
    const size_t dot = rest.find('.');
    int layer = -1;
    if (dot == std::string_view::npos || dot == 0 || dot > 9 || dot + 1 >= rest.size() ||
        !parse_nonneg_int(rest.substr(0, dot), layer)) {
        return std::nullopt;
    }
    return layer;
}

Array apply_dense_lora_chain(Array base, const std::vector<vf::image_proj::LoraBypass>& entries) {
    const mx::Dtype orig_dt = base.dtype();
    for (const auto& e : entries) {
        const auto down32 = e.down.dtype() == mx::float32 ? e.down : mx::astype(e.down, mx::float32);
        const auto up32 = e.up.dtype() == mx::float32 ? e.up : mx::astype(e.up, mx::float32);
        const auto base32 = base.dtype() == mx::float32 ? base : mx::astype(base, mx::float32);
        Array merged = base32 + Array(e.coeff, mx::float32) * mx::matmul(up32, down32);
        if (merged.dtype() != orig_dt) merged = mx::astype(merged, orig_dt);
        mx::eval(merged);
        base = std::move(merged);
    }
    return base;
}

size_t deferred_dense_lora_bytes(const DeferredDenseLoraMap* deferred_dense) {
    size_t bytes = 0;
    if (!deferred_dense) return 0;
    for (const auto& [prefix, entries] : *deferred_dense) {
        (void)prefix;
        for (const auto& e : entries) bytes += e.down.nbytes() + e.up.nbytes();
    }
    return bytes;
}

size_t block_merge_scratch_bytes(const Weights& w, int layer, const DeferredDenseLoraMap* deferred_dense) {
    if (!deferred_dense || deferred_dense->empty()) return 0;
    const std::string prefix = block_prefix(layer);
    size_t peak = 0;
    for (const auto& [stem, entries] : *deferred_dense) {
        if (entries.empty() || !starts_with(stem, prefix)) continue;
        const std::string wkey = stem + ".weight";
        if (!w.has(wkey)) continue;
        const Array& base = w.get(wkey);
        const size_t base_f32 = base.size() * sizeof(float);
        const size_t base_cast = base.dtype() == mx::float32 ? 0u : base_f32;
        const size_t out_orig = base.dtype() == mx::float32 ? 0u : base.nbytes();
        for (const auto& e : entries) {
            const size_t down_cast = e.down.dtype() == mx::float32 ? 0u : e.down.size() * sizeof(float);
            const size_t up_cast = e.up.dtype() == mx::float32 ? 0u : e.up.size() * sizeof(float);
            peak = std::max(peak, down_cast + up_cast + base_cast + 2u * base_f32 + out_orig);
        }
    }
    return peak;
}

// Builds the weight view of one streamed block: its resident tensors from w and
// fresh loads of its streamed weights.
Weights materialize_streamed_block(const Weights& w, const DitLayerStream& stream, int layer) {
    g_krea2_stream_block_materializations.fetch_add(1, std::memory_order_relaxed);
    const std::string prefix = block_prefix(layer);
    Weights lw;
    for (const auto& [key, value] : w.tensors) {
        if (starts_with(key, prefix)) {
            lw.tensors.emplace(key, value);
        }
    }
    for (const auto& [key, id] : w.validated_convrot_prefixes) {
        if (starts_with(key, prefix)) {
            lw.validated_convrot_prefixes.emplace(key, id);
        }
    }
    for (const auto& [key, id] : w.validated_fp8_prefixes) {
        if (starts_with(key, prefix)) {
            lw.validated_fp8_prefixes.emplace(key, id);
        }
    }
    for (const auto& [key, entry] : w.validated_fp8_scales) {
        if (starts_with(key, prefix)) {
            lw.validated_fp8_scales.emplace(key, entry);
        }
    }
    for (const auto& [key, id] : w.validated_fp4_prefixes) {
        if (starts_with(key, prefix)) {
            lw.validated_fp4_prefixes.emplace(key, id);
        }
    }
    for (const auto& [key, entry] : w.validated_fp4_scales) {
        if (starts_with(key, prefix)) {
            lw.validated_fp4_scales.emplace(key, entry);
        }
    }
    for (const auto& [key, id] : w.unswizzled_nvfp4_scales) {
        if (starts_with(key, prefix)) {
            lw.unswizzled_nvfp4_scales.emplace(key, id);
        }
    }
    for (const auto& [key, entry] : w.validated_nvfp4_scale2) {
        if (starts_with(key, prefix)) {
            lw.validated_nvfp4_scale2.emplace(key, entry);
        }
    }
    for (const auto& [key, id] : w.swapped_nvfp4_weights) {
        if (starts_with(key, prefix)) {
            lw.swapped_nvfp4_weights.emplace(key, id);
        }
    }
    const DeferredDenseLoraMap* block_loras =
        static_cast<size_t>(layer) < stream.block_dense_loras.size()
            ? &stream.block_dense_loras[static_cast<size_t>(layer)]
            : nullptr;
    for (const auto& [key, source] : stream.sources[static_cast<size_t>(layer)]) {
        Array loaded = fresh_load(source);
        if (ends_with(key, ".weight")) {
            const std::string stem = key.substr(0, key.size() - 7);
            if (lw.has(stem + ".weight_scale_2")) {
                loaded = vf::image_proj::swap_nvfp4_nibbles(loaded);
                lw.swapped_nvfp4_weights.insert_or_assign(stem, loaded.id());
            } else if (block_loras) {
                if (auto it = block_loras->find(stem); it != block_loras->end() && !it->second.empty()) {
                    loaded = apply_dense_lora_chain(std::move(loaded), it->second);
                }
            }
        }
        lw.tensors.emplace(key, std::move(loaded));
    }
    return lw;
}

void async_eval_weights(const Weights& w) {
    std::vector<Array> pending;
    pending.reserve(w.tensors.size());
    for (const auto& [key, value] : w.tensors) {
        if (!value.is_available()) {
            pending.push_back(value);
        }
    }
    if (!pending.empty()) {
        vf::async_eval(std::move(pending));
    }
}

} // namespace

uint64_t rms_adaln_cast_fused_hit_count() noexcept {
    return g_rms_adaln_cast_fused_hits;
}

void set_rms_adaln_wide_qualified_override_for_test(std::optional<bool> value) noexcept {
    g_rms_adaln_wide_qualified_override = value;
}

uint64_t dit_pipe_stage_step_count() noexcept {
    return g_dit_pipe_stage_steps;
}

uint64_t krea2_step_mod_6d_dispatch_count() noexcept {
    return g_krea2_step_mod_6d_dispatches.load(std::memory_order_relaxed);
}

uint64_t krea2_resident_mod_norm_cache_hit_count() noexcept {
    return g_krea2_resident_mod_norm_cache_hits.load(std::memory_order_relaxed);
}

uint64_t krea2_stream_block_materialization_count() noexcept {
    return g_krea2_stream_block_materializations.load(std::memory_order_relaxed);
}

void clear_krea2_resident_mod_norm_cache() noexcept {
    std::lock_guard<std::mutex> lock(g_resident_mod_norm_mutex);
    g_resident_mod_norm_cache.owner = nullptr;
    g_resident_mod_norm_cache.layers.clear();
    g_resident_mod_norm_cache.last.reset();
}

Array step_mod_6d_fused(const Array& temb_mod_6d, const Array& mod_lin_f32) {
    if (temb_mod_6d.ndim() != 2 || mod_lin_f32.ndim() != 2 ||
        temb_mod_6d.shape(0) != 6 || mod_lin_f32.shape() != temb_mod_6d.shape() ||
        temb_mod_6d.shape(1) <= 0) {
        throw std::runtime_error("step_mod_6d_fused requires matching [6, D] tensors with D > 0");
    }
    const int d = temb_mod_6d.shape(1);
    if (mx::default_device() != mx::Device::gpu ||
        !krea2_step_mod_6d_enabled() ||
        temb_mod_6d.dtype() != mx::float32 ||
        mod_lin_f32.dtype() != mx::float32) {
        const auto t32 = temb_mod_6d.dtype() == mx::float32 ? temb_mod_6d : mx::astype(temb_mod_6d, mx::float32);
        const auto m32 = mod_lin_f32.dtype() == mx::float32 ? mod_lin_f32 : mx::astype(mod_lin_f32, mx::float32);
        const auto mod = t32 + m32;
        const auto gain1 = Array(1.0f, mx::float32) + mx::slice(mod, {0, 0}, {1, d});
        const auto shift1 = mx::slice(mod, {1, 0}, {2, d});
        const auto gate1 = mx::slice(mod, {2, 0}, {3, d});
        const auto gain2 = Array(1.0f, mx::float32) + mx::slice(mod, {3, 0}, {4, d});
        const auto shift2 = mx::slice(mod, {4, 0}, {5, d});
        const auto gate2 = mx::slice(mod, {5, 0}, {6, d});
        return mx::concatenate({gain1, shift1, gate1, gain2, shift2, gate2}, 0);
    }
    static const auto kernel = vf::metal_kernel(
        "vf_krea2_step_mod_6d",
        {"temb_mod_6d", "mod_lin_f32", "dims"},
        {"mod_out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const int d = dims[0];
        const int rows = dims[1];
        const int c = int(thread_position_in_grid.x);
        const int r = int(thread_position_in_grid.y);
        if (c >= d || r >= rows) {
            return;
        }
        const size_t idx = size_t(r) * size_t(d) + size_t(c);
        const float m = temb_mod_6d[idx] + mod_lin_f32[idx];
        mod_out[idx] = (r == 0 || r == 3) ? (1.0f + m) : m;
        )metal",
        "",
        true);
    const int32_t dims_data[8] = {d, 6, 0, 0, 0, 0, 0, 0};
    const Array dims(dims_data, {8}, mx::int32);
    const int tg_x = std::min(256, d);
    const int grid_x = ((d + tg_x - 1) / tg_x) * tg_x;
    g_krea2_step_mod_6d_dispatches.fetch_add(1, std::memory_order_relaxed);
    return kernel(
        {temb_mod_6d, mod_lin_f32, dims},
        {{6, d}},
        {mx::float32},
        {grid_x, 6, 1},
        {tg_x, 1, 1},
        {},
        std::nullopt,
        false,
        {})[0];
}

TimestepMod compute_timestep_mod(const Weights& w,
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

namespace {

Array dit_forward_block(const Weights& w,
                        const Weights& bw,
                        int i,
                        Array x,
                        int l_txt,
                        const Rope3DTable& rope,
                        const Array& temb_mod_6d,
                        const DitConfig& cfg,
                        mx::Dtype trunk_dtype,
                        const LoraBypassMap* loras,
                        bool streamed_layer,
                        bool pipe_stage_enabled,
                        bool use_step_mod_6d,
                        std::vector<Array>& prev_pipe_roots,
                        bool* block_pipe_out = nullptr) {
    const int d = cfg.hidden_size;
    const int hq = cfg.num_heads;
    const int hkv = cfg.num_kv_heads;
    const int dh = cfg.head_dim;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(dh));
    const int seq = x.shape(0);
    const auto pack = [](const Array& a) {
        return mx::transpose(mx::expand_dims(a, 0), {0, 2, 1, 3});
    };

    const std::string blk = "blocks." + std::to_string(i);
    const std::string wqk = blk + ".attn.wq";
    const std::string wkk = blk + ".attn.wk";
    const std::string wvk = blk + ".attn.wv";
    const std::string wgk = blk + ".attn.gate";
    const std::string wok = blk + ".attn.wo";
    const std::string fgk = blk + ".mlp.gate";
    const std::string fuk = blk + ".mlp.up";
    const std::string fdk = blk + ".mlp.down";
    const bool all_i8_block =
        vf::image_proj::is_int8_convrot_layer(bw, wqk) &&
        vf::image_proj::is_int8_convrot_layer(bw, wkk) &&
        vf::image_proj::is_int8_convrot_layer(bw, wvk) &&
        vf::image_proj::is_int8_convrot_layer(bw, wgk) &&
        vf::image_proj::is_int8_convrot_layer(bw, wok) &&
        vf::image_proj::is_int8_convrot_layer(bw, fgk) &&
        vf::image_proj::is_int8_convrot_layer(bw, fuk) &&
        vf::image_proj::is_int8_convrot_layer(bw, fdk);
    const auto is_quant_layer = [&](const std::string& key) {
        return vf::image_proj::is_int8_convrot_layer(bw, key) ||
               vf::image_proj::is_fp8_layer(bw, key) ||
               vf::image_proj::is_fp4_layer(bw, key);
    };
    const bool dense_bf16_block =
        pipe_stage_enabled && !streamed_layer &&
        trunk_dtype == mx::bfloat16 &&
        krea2_fused_activations_enabled() &&
        rms_adaln_cast_width_supported(d) &&
        !is_quant_layer(wqk) && !is_quant_layer(wkk) &&
        !is_quant_layer(wvk) && !is_quant_layer(wgk) &&
        !is_quant_layer(wok) && !is_quant_layer(fgk) &&
        !is_quant_layer(fuk) && !is_quant_layer(fdk) &&
        rms_adaln_cast_wide_qualified(d);
    const bool block_pipe = pipe_stage_enabled && !streamed_layer &&
        (all_i8_block || dense_bf16_block);
    if (block_pipe_out) {
        *block_pipe_out = block_pipe;
    }
    if (!block_pipe && !prev_pipe_roots.empty()) {
        prev_pipe_roots.clear();
    }
    const auto& mod_lin_raw = bw.get(blk + ".mod.lin");
    const auto& norm_scale1 = bw.get(blk + ".prenorm.scale");
    const auto& norm_scale2 = bw.get(blk + ".postnorm.scale");
    Array norm_weight1(0.0f);
    Array norm_weight2(0.0f);
    Array gain1(0.0f);
    Array shift1(0.0f);
    Array gate1(0.0f);
    Array gain2(0.0f);
    Array shift2(0.0f);
    Array gate2(0.0f);
    if (use_step_mod_6d) {
        Array mod_lin_f32(0.0f);
        if (!streamed_layer) {
            auto resolved = resolve_resident_layer_mod_norm(
                w, i, cfg.num_layers, d, mod_lin_raw, norm_scale1, norm_scale2);
            mod_lin_f32 = std::move(resolved.mod_lin_f32);
            norm_weight1 = std::move(resolved.norm_weight1);
            norm_weight2 = std::move(resolved.norm_weight2);
        } else {
            mod_lin_f32 = mx::reshape(
                mod_lin_raw.dtype() == mx::float32 ? mod_lin_raw : mx::astype(mod_lin_raw, mx::float32),
                {6, d});
            norm_weight1 = Array(1.0f, mx::float32) + mx::astype(norm_scale1, mx::float32);
            norm_weight2 = Array(1.0f, mx::float32) + mx::astype(norm_scale2, mx::float32);
        }
        const auto mod_out = step_mod_6d_fused(temb_mod_6d, mod_lin_f32);
        gain1 = mx::slice(mod_out, {0, 0}, {1, d});
        shift1 = mx::slice(mod_out, {1, 0}, {2, d});
        gate1 = mx::slice(mod_out, {2, 0}, {3, d});
        gain2 = mx::slice(mod_out, {3, 0}, {4, d});
        shift2 = mx::slice(mod_out, {4, 0}, {5, d});
        gate2 = mx::slice(mod_out, {5, 0}, {6, d});
    } else {
        const auto mod_lin_f32 = mx::reshape(
            mod_lin_raw.dtype() == mx::float32 ? mod_lin_raw : mx::astype(mod_lin_raw, mx::float32),
            {6, d});
        const auto mod = temb_mod_6d + mod_lin_f32;
        const auto scale1 = mx::slice(mod, {0, 0}, {1, d});
        shift1 = mx::slice(mod, {1, 0}, {2, d});
        gate1 = mx::slice(mod, {2, 0}, {3, d});
        const auto scale2 = mx::slice(mod, {3, 0}, {4, d});
        shift2 = mx::slice(mod, {4, 0}, {5, d});
        gate2 = mx::slice(mod, {5, 0}, {6, d});
        norm_weight1 = Array(1.0f, mx::float32) + mx::astype(norm_scale1, mx::float32);
        gain1 = Array(1.0f, mx::float32) + scale1;
        norm_weight2 = Array(1.0f, mx::float32) + mx::astype(norm_scale2, mx::float32);
        gain2 = Array(1.0f, mx::float32) + scale2;
    }

    // 1. Attention with zero-center FP32 RMSNorm, 4:1 GQA, 3D RoPE on image tokens, and sigmoid gate
    std::optional<Array> prefetched_h2;
    if (block_pipe) {
        Array attn_gated(0.0f);
        std::optional<vf::image_proj::RotatedQuantActivation> qwo_stage;
        {

            Array h1 = x;
            std::optional<vf::image_proj::RotatedQuantActivation> qh;
            if (all_i8_block) {
                const bool any_lora = !find_loras(loras, wqk).empty() ||
                    !find_loras(loras, wkk).empty() ||
                    !find_loras(loras, wvk).empty() ||
                    !find_loras(loras, wgk).empty();
                const bool skip_h1 = !any_lora &&
                    x.ndim() == 2 && x.size() > 0 && d % 256 == 0 && d <= 8192 &&
                    x.dtype() == trunk_dtype &&
                    norm_weight1.shape() == mx::Shape{d};
                if (!skip_h1) {
                    const auto x_f32 = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
                    const auto norm1 = mx::fast::rms_norm(x_f32, norm_weight1, cfg.norm_eps);
                    h1 = adaln_mod_cast_fused(norm1, gain1, shift1, trunk_dtype);
                }
                qh.emplace(krea2_rms_adaln_rotate_quantize_h256(
                    x, norm_weight1, gain1, shift1, cfg.norm_eps, h1));
            } else {
                h1 = rms_adaln_cast_fused(x, norm_weight1, gain1, shift1, cfg.norm_eps, trunk_dtype);
            }
            const auto* shared = qh ? &*qh : nullptr;
            auto q = mx::reshape(linear_typed_shared(h1, shared, bw, wqk, loras), {seq, hq, dh});
            auto k = mx::reshape(linear_typed_shared(h1, shared, bw, wkk, loras), {seq, hkv, dh});
            const auto v = mx::reshape(linear_typed_shared(h1, shared, bw, wvk, loras), {seq, hkv, dh});
            const auto gate_raw = linear_typed_shared(h1, shared, bw, wgk, loras);

            const auto& qnorm_scale = bw.get(blk + ".attn.qnorm.scale");
            const auto& knorm_scale = bw.get(blk + ".attn.knorm.scale");
            Array q_packed(0.0f);
            Array k_packed(0.0f);
            if (krea2_fused_rope_enabled() &&
                qk_zero_center_norm_3d_interleaved_rope_supported(
                    q, k, qnorm_scale, knorm_scale, rope, l_txt)) {
                std::tie(q_packed, k_packed) = qk_zero_center_norm_3d_interleaved_rope_fused(
                    q, k, qnorm_scale, knorm_scale, rope, l_txt, cfg.norm_eps, true);
            } else {
                q = zero_center_rms_norm(q, qnorm_scale, cfg.norm_eps);
                k = zero_center_rms_norm(k, knorm_scale, cfg.norm_eps);

                const auto q_txt = mx::slice(q, {0, 0, 0}, {l_txt, hq, dh});
                const auto q_img = apply_3d_interleaved_rope_fp32(
                    mx::slice(q, {l_txt, 0, 0}, {seq, hq, dh}), rope);
                q = mx::concatenate({q_txt, q_img}, 0);

                const auto k_txt = mx::slice(k, {0, 0, 0}, {l_txt, hkv, dh});
                const auto k_img = apply_3d_interleaved_rope_fp32(
                    mx::slice(k, {l_txt, 0, 0}, {seq, hkv, dh}), rope);
                k = mx::concatenate({k_txt, k_img}, 0);

                q_packed = pack(q);
                k_packed = pack(k);
            }

            const auto attn = mx::fast::scaled_dot_product_attention(
                q_packed, k_packed, pack(v), attn_scale, -1, "", std::nullopt, std::nullopt);
            const auto attn_flat = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {seq, hq * dh});
            if (all_i8_block && krea2_fused_quant_enabled() && find_loras(loras, wok).empty()) {
                qwo_stage.emplace(vf::image_proj::sig_gate_rotate_quantize_h256(
                    attn_flat, gate_raw, trunk_dtype));
            } else {
                attn_gated = attn_sig_gate_fused(attn_flat, gate_raw);
            }
        }
        if (qwo_stage) {
            pipe_stage_step(prev_pipe_roots, {qwo_stage->x_q, qwo_stage->x_scale});
        } else {
            pipe_stage_step(prev_pipe_roots, {attn_gated});
        }
        {
            Array wo_out(0.0f);
            if (qwo_stage) {
                wo_out = vf::image_proj::linear_w8a8(*qwo_stage, bw, wok, trunk_dtype);
                qwo_stage.reset();
            } else {
                wo_out = linear_typed(attn_gated, bw, wok, loras);
                attn_gated = Array(0.0f);
            }
            if (!all_i8_block) {
                auto [x_next, h2_next] = gated_residual_rms_adaln_cast_fused(
                    x, wo_out, gate1, norm_weight2, gain2, shift2, cfg.norm_eps, trunk_dtype);
                x = std::move(x_next);
                prefetched_h2 = std::move(h2_next);
            } else {
                x = gated_residual_fused(x, wo_out, gate1, trunk_dtype);
            }
        }
        if (prefetched_h2) {
            pipe_stage_step(prev_pipe_roots, {x, *prefetched_h2});
        } else {
            pipe_stage_step(prev_pipe_roots, {x});
        }
    } else {

        const bool q_i8 = vf::image_proj::is_int8_convrot_layer(bw, wqk);
        const bool k_i8 = vf::image_proj::is_int8_convrot_layer(bw, wkk);
        const bool v_i8 = vf::image_proj::is_int8_convrot_layer(bw, wvk);
        const bool g_i8 = vf::image_proj::is_int8_convrot_layer(bw, wgk);
        const bool any_i8 = q_i8 || k_i8 || v_i8 || g_i8;
        const bool all_i8 = q_i8 && k_i8 && v_i8 && g_i8;
        const bool any_lora = !find_loras(loras, wqk).empty() ||
            !find_loras(loras, wkk).empty() ||
            !find_loras(loras, wvk).empty() ||
            !find_loras(loras, wgk).empty();
        const bool skip_h1 = all_i8 && !any_lora &&
            mx::default_device() == mx::Device::gpu &&
            x.ndim() == 2 && x.size() > 0 && d % 256 == 0 && d <= 8192 &&
            x.dtype() == trunk_dtype &&
            norm_weight1.shape() == mx::Shape{d};

        Array h1 = x;
        if (!skip_h1) {
            h1 = rms_adaln_cast_fused(x, norm_weight1, gain1, shift1, cfg.norm_eps, trunk_dtype);
        }
        std::optional<vf::image_proj::RotatedQuantActivation> qh;
        if (any_i8) {
            qh.emplace(krea2_rms_adaln_rotate_quantize_h256(
                x, norm_weight1, gain1, shift1, cfg.norm_eps, h1));
        }
        const auto* shared = qh ? &*qh : nullptr;
        auto q = mx::reshape(linear_typed_shared(h1, shared, bw, wqk, loras), {seq, hq, dh});
        auto k = mx::reshape(linear_typed_shared(h1, shared, bw, wkk, loras), {seq, hkv, dh});
        const auto v = mx::reshape(linear_typed_shared(h1, shared, bw, wvk, loras), {seq, hkv, dh});
        const auto gate_raw = linear_typed_shared(h1, shared, bw, wgk, loras);

        const auto& qnorm_scale = bw.get(blk + ".attn.qnorm.scale");
        const auto& knorm_scale = bw.get(blk + ".attn.knorm.scale");
        Array q_packed(0.0f);
        Array k_packed(0.0f);
        if (krea2_fused_rope_enabled() &&
            mx::default_device() == mx::Device::gpu &&
            qk_zero_center_norm_3d_interleaved_rope_supported(
                q, k, qnorm_scale, knorm_scale, rope, l_txt)) {
            std::tie(q_packed, k_packed) = qk_zero_center_norm_3d_interleaved_rope_fused(
                q, k, qnorm_scale, knorm_scale, rope, l_txt, cfg.norm_eps, true);
        } else {
            q = zero_center_rms_norm(q, qnorm_scale, cfg.norm_eps);
            k = zero_center_rms_norm(k, knorm_scale, cfg.norm_eps);

            // Text positions are (0, 0, 0) so RoPE is identity on [0, l_txt).
            const auto q_txt = mx::slice(q, {0, 0, 0}, {l_txt, hq, dh});
            const auto q_img = apply_3d_interleaved_rope_fp32(
                mx::slice(q, {l_txt, 0, 0}, {seq, hq, dh}), rope);
            q = mx::concatenate({q_txt, q_img}, 0);

            const auto k_txt = mx::slice(k, {0, 0, 0}, {l_txt, hkv, dh});
            const auto k_img = apply_3d_interleaved_rope_fp32(
                mx::slice(k, {l_txt, 0, 0}, {seq, hkv, dh}), rope);
            k = mx::concatenate({k_txt, k_img}, 0);

            q_packed = pack(q);
            k_packed = pack(k);
        }

        const auto attn = mx::fast::scaled_dot_product_attention(
            q_packed, k_packed, pack(v), attn_scale, -1, "", std::nullopt, std::nullopt);
        const auto attn_flat = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {seq, hq * dh});
        Array wo_out(0.0f);
        if (krea2_fused_quant_enabled() && find_loras(loras, wok).empty() &&
            vf::image_proj::is_int8_convrot_layer(bw, wok)) {
            const auto qwo = vf::image_proj::sig_gate_rotate_quantize_h256(
                attn_flat, gate_raw, trunk_dtype);
            wo_out = vf::image_proj::linear_w8a8(qwo, bw, wok, trunk_dtype);
        } else {
            wo_out = linear_typed(attn_sig_gate_fused(attn_flat, gate_raw), bw, wok, loras);
        }
        if (!vf::image_proj::is_int8_convrot_layer(bw, fgk) &&
            !vf::image_proj::is_int8_convrot_layer(bw, fuk)) {
            auto [x_next, h2_next] = gated_residual_rms_adaln_cast_fused(
                x, wo_out, gate1, norm_weight2, gain2, shift2, cfg.norm_eps, trunk_dtype);
            x = std::move(x_next);
            prefetched_h2 = std::move(h2_next);
        } else {
            x = gated_residual_fused(x, wo_out, gate1, trunk_dtype);
        }
    }

    // 2. SwiGLU FFN
    if (block_pipe) {
        Array ff_act(0.0f);
        std::optional<vf::image_proj::RotatedQuantActivation> qff_stage;
        {

            Array h2 = x;
            std::optional<vf::image_proj::RotatedQuantActivation> qh;
            if (all_i8_block) {
                const bool any_lora = !find_loras(loras, fgk).empty() ||
                    !find_loras(loras, fuk).empty();
                const bool skip_h2 = !any_lora &&
                    x.ndim() == 2 && x.size() > 0 && d % 256 == 0 && d <= 8192 &&
                    x.dtype() == trunk_dtype &&
                    norm_weight2.shape() == mx::Shape{d};
                if (!skip_h2) {
                    const auto x_f32 = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
                    const auto norm2 = mx::fast::rms_norm(x_f32, norm_weight2, cfg.norm_eps);
                    h2 = adaln_mod_cast_fused(norm2, gain2, shift2, trunk_dtype);
                }
                qh.emplace(krea2_rms_adaln_rotate_quantize_h256(
                    x, norm_weight2, gain2, shift2, cfg.norm_eps, h2));
            } else if (prefetched_h2) {
                h2 = std::move(*prefetched_h2);
                prefetched_h2.reset();
            } else {
                h2 = rms_adaln_cast_fused(x, norm_weight2, gain2, shift2, cfg.norm_eps, trunk_dtype);
            }
            const auto* shared = qh ? &*qh : nullptr;
            const auto gate_raw = linear_typed_shared(h2, shared, bw, fgk, loras);
            const auto up = linear_typed_shared(h2, shared, bw, fuk, loras);
            if (all_i8_block && krea2_fused_quant_enabled() && find_loras(loras, fdk).empty()) {
                qff_stage.emplace(krea2_swiglu_rotate_quantize_h256(
                    gate_raw, up, trunk_dtype));
            } else {
                ff_act = swiglu_fused(gate_raw, up);
            }
        }
        if (qff_stage) {
            pipe_stage_step(prev_pipe_roots, {qff_stage->x_q, qff_stage->x_scale});
        } else {
            pipe_stage_step(prev_pipe_roots, {ff_act});
        }
        {
            Array ff_out(0.0f);
            if (qff_stage) {
                ff_out = vf::image_proj::linear_w8a8(*qff_stage, bw, fdk, trunk_dtype);
                qff_stage.reset();
            } else {
                ff_out = linear_typed(ff_act, bw, fdk, loras);
                ff_act = Array(0.0f);
            }
            x = gated_residual_fused(x, ff_out, gate2, trunk_dtype);
        }
        pipe_stage_step(prev_pipe_roots, {x});
    } else {
        const bool fg_i8 = vf::image_proj::is_int8_convrot_layer(bw, fgk);
        const bool fu_i8 = vf::image_proj::is_int8_convrot_layer(bw, fuk);
        const bool any_i8 = fg_i8 || fu_i8;
        const bool all_i8 = fg_i8 && fu_i8;
        const bool any_lora = !find_loras(loras, fgk).empty() ||
            !find_loras(loras, fuk).empty();
        const bool skip_h2 = all_i8 && !any_lora &&
            mx::default_device() == mx::Device::gpu &&
            x.ndim() == 2 && x.size() > 0 && d % 256 == 0 && d <= 8192 &&
            x.dtype() == trunk_dtype &&
            norm_weight2.shape() == mx::Shape{d};

        Array h2 = x;
        if (prefetched_h2) {
            h2 = std::move(*prefetched_h2);
            prefetched_h2.reset();
        } else if (!skip_h2) {
            h2 = rms_adaln_cast_fused(x, norm_weight2, gain2, shift2, cfg.norm_eps, trunk_dtype);
        }
        std::optional<vf::image_proj::RotatedQuantActivation> qh;
        if (any_i8) {
            qh.emplace(krea2_rms_adaln_rotate_quantize_h256(
                x, norm_weight2, gain2, shift2, cfg.norm_eps, h2));
        }
        const auto* shared = qh ? &*qh : nullptr;
        const auto gate_raw = linear_typed_shared(h2, shared, bw, fgk, loras);
        const auto up = linear_typed_shared(h2, shared, bw, fuk, loras);
        Array ff_out(0.0f);
        if (krea2_fused_quant_enabled() && find_loras(loras, fdk).empty() &&
            vf::image_proj::is_int8_convrot_layer(bw, fdk)) {
            const auto qff = krea2_swiglu_rotate_quantize_h256(
                gate_raw, up, trunk_dtype);
            ff_out = vf::image_proj::linear_w8a8(qff, bw, fdk, trunk_dtype);
        } else {
            ff_out = linear_typed(swiglu_fused(gate_raw, up), bw, fdk, loras);
        }
        x = gated_residual_fused(x, ff_out, gate2, trunk_dtype);
    }

    return x;
}

Array dit_finalize_tokens(const Weights& w,
                          const Array& x,
                          int l_txt,
                          int lat_h,
                          int lat_w,
                          const TimestepMod& tm,
                          const DitConfig& cfg,
                          mx::Dtype trunk_dtype,
                          bool use_step_mod_6d,
                          const LoraBypassMap* loras) {
    const int d = cfg.hidden_size;
    const int seq = x.shape(0);
    // Final layer uses raw temb (not temb_mod) + last.modulation.lin -> (scale, shift).
    const auto x_img = mx::slice(x, {l_txt, 0}, {seq, d});
    const auto& last_mod_raw = w.get("last.modulation.lin");
    const auto& last_norm_scale = w.get("last.norm.scale");
    Array last_mod_f32(0.0f);
    Array last_norm_weight(0.0f);
    if (use_step_mod_6d) {
        auto last_resolved = resolve_resident_last_mod_norm(w, d, last_mod_raw, last_norm_scale);
        last_mod_f32 = std::move(last_resolved.mod_lin_f32);
        last_norm_weight = std::move(last_resolved.norm_weight);
    } else {
        last_mod_f32 = mx::reshape(
            last_mod_raw.dtype() == mx::float32 ? last_mod_raw : mx::astype(last_mod_raw, mx::float32),
            {2, d});
        last_norm_weight = Array(1.0f, mx::float32) + mx::astype(last_norm_scale, mx::float32);
    }
    const auto final_mod = tm.temb + last_mod_f32;
    const auto scale_f = mx::slice(final_mod, {0, 0}, {1, d});
    const auto shift_f = mx::slice(final_mod, {1, 0}, {2, d});

    const auto h_final = rms_adaln_cast_fused(
        x_img, last_norm_weight, Array(1.0f, mx::float32) + scale_f, shift_f, cfg.norm_eps, trunk_dtype);
    const auto out_tokens = linear_typed(h_final, w, "last.linear", loras);
    const auto out_f32 = out_tokens.dtype() == mx::float32 ? out_tokens : mx::astype(out_tokens, mx::float32);
    return unpatchify_symmetric(out_f32, cfg.latent_channels, lat_h, lat_w, cfg.patch_h, cfg.patch_w);
}

} // namespace

Array dit_forward_with_mod(const Weights& w,
                           const Array& latent_nchw,
                           const Array& txt_cond,
                           const Rope3DTable& rope,
                           const TimestepMod& tm,
                           const DitConfig& cfg,
                           const LoraBypassMap* loras,
                           const DitLayerStream* stream) {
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

    const int resident_layers = stream ? stream->resident_layers : cfg.num_layers;
    if (stream && (resident_layers < 0 || resident_layers > cfg.num_layers ||
                   stream->sources.size() != static_cast<size_t>(cfg.num_layers) ||
                   (!stream->block_dense_loras.empty() &&
                    stream->block_dense_loras.size() != static_cast<size_t>(cfg.num_layers)))) {
        throw std::runtime_error("Krea 2 DiT layer stream does not match the block count");
    }
    const auto is_streamed = [&](int layer) {
        return layer >= resident_layers && layer < cfg.num_layers;
    };
    std::optional<Weights> streamed_block;
    if (is_streamed(0)) {
        streamed_block.emplace(materialize_streamed_block(w, *stream, 0));
    }
    const Weights& first_block = streamed_block ? *streamed_block : w;
    const auto trunk_dtype = vf::image_proj::infer_activation_dtype(first_block.get("blocks.0.attn.wq.weight"));
    const auto patches = patchify_symmetric(latent_nchw, cfg.patch_h, cfg.patch_w);
    const auto patches_typed = patches.dtype() == trunk_dtype ? patches : mx::astype(patches, trunk_dtype);
    const auto img_tokens = linear_typed(patches_typed, w, "first", loras);
    const auto txt_typed = txt_cond.dtype() == trunk_dtype ? txt_cond : mx::astype(txt_cond, trunk_dtype);

    const int l_txt = txt_typed.shape(0);
    const int l_img = img_tokens.shape(0);
    if (rope.cos.shape(0) != l_img) {
        throw std::runtime_error("Krea 2 RoPE table length does not match image token count");
    }

    // Joint single-stream sequence: [txt_tokens, img_tokens]
    Array x = mx::concatenate({txt_typed, img_tokens}, 0);
    const Array temb_mod_6d = mx::reshape(tm.temb_mod, {6, d});

    // Streamed blocks run one at a time: the previous block finishes and drops its
    // weights before the next block starts to read, so at most two streamed blocks are live.
    const bool pipe_stage_enabled = krea2_pipe_stage_enabled();
    const bool use_step_mod_6d =
        mx::default_device() == mx::Device::gpu && krea2_step_mod_6d_enabled();
    std::vector<Array> prev_pipe_roots;
    std::optional<Weights> next_block;
    for (int i = 0; i < cfg.num_layers; ++i) {
        if (is_streamed(i)) {
            if (i > 0 && is_streamed(i - 1)) {
                mx::eval(x);
            }
            if (next_block) {
                streamed_block = std::move(next_block);
                next_block.reset();
            } else if (i > 0) {
                streamed_block.emplace(materialize_streamed_block(w, *stream, i));
            }
        } else {
            streamed_block.reset();
        }
        if (is_streamed(i + 1)) {
            next_block.emplace(materialize_streamed_block(w, *stream, i + 1));
            async_eval_weights(*next_block);
        }
        const Weights& bw = streamed_block ? *streamed_block : w;
        bool block_pipe = false;
        x = dit_forward_block(
            w, bw, i, std::move(x), l_txt, rope, temb_mod_6d, cfg, trunk_dtype,
            loras, is_streamed(i), pipe_stage_enabled, use_step_mod_6d,
            prev_pipe_roots, &block_pipe);

        if (!block_pipe && (is_streamed(i) || (i + 1) % 4 == 0) && (i + 1) < cfg.num_layers) {
            vf::async_eval(x);
        }
    }
    streamed_block.reset();

    return dit_finalize_tokens(
        w, x, l_txt, lat_h, lat_w, tm, cfg, trunk_dtype, use_step_mod_6d, loras);
}

namespace {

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

// Picks the resident DiT block count for this device. VESPERFORGE_KREA2_RESIDENT_LAYERS
// sets the count directly for an A/B run against the fully resident or streamed path.
int resolve_resident_layers(const Weights& w,
                            const DitConfig& cfg,
                            size_t activation_bytes,
                            const DeferredDenseLoraMap* deferred_dense = nullptr,
                            const LoraBypassMap* bypass_loras = nullptr) {
    if (const char* forced = std::getenv("VESPERFORGE_KREA2_RESIDENT_LAYERS"); forced && forced[0] != '\0') {
        int value = -1;
        if (std::strlen(forced) > 6 || !parse_nonneg_int(forced, value) || value > cfg.num_layers) {
            throw std::runtime_error("VESPERFORGE_KREA2_RESIDENT_LAYERS must be an integer from 0 to the block count");
        }
        return value;
    }
    const size_t working_set = static_cast<size_t>(vf::gpu_working_set_bytes());
    if (working_set == 0) {
        return cfg.num_layers;
    }
    const size_t budget = krea2_resident_budget_bytes(working_set);
    return dit_resident_layers(w, cfg, activation_bytes, budget, deferred_dense, bypass_loras);
}

int count_quantized_dit_layers(const Weights& w, int num_layers) {
    int count = 0;
    auto is_quant = [&](const std::string& p) {
        return vf::image_proj::is_int8_convrot_layer(w, p) ||
               vf::image_proj::is_fp8_layer(w, p) ||
               vf::image_proj::is_fp4_layer(w, p);
    };
    for (int i = 0; i < num_layers; ++i) {
        const std::string b = "blocks." + std::to_string(i);
        if (is_quant(b + ".attn.wq") || is_quant(b + ".attn.wk") ||
            is_quant(b + ".attn.wv") || is_quant(b + ".attn.gate") ||
            is_quant(b + ".attn.wo") || is_quant(b + ".mlp.gate") ||
            is_quant(b + ".mlp.up") || is_quant(b + ".mlp.down")) {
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
    dit_out.validated_fp8_prefixes.clear();
    dit_out.validated_fp8_scales.clear();
    dit_out.validated_fp4_prefixes.clear();
    dit_out.validated_fp4_scales.clear();
    dit_out.unswizzled_nvfp4_scales.clear();
    dit_out.validated_nvfp4_scale2.clear();
    dit_out.swapped_nvfp4_weights.clear();
    for (const auto& [raw_key, tensor] : raw_tensors) {
        std::string mapped = canonicalize_dit_key(raw_key);
        if (mapped.empty()) {
            throw std::runtime_error("Unknown Krea 2 DiT tensor key: " + raw_key);
        }
        Array val = tensor;
        if (!ends_with(mapped, ".comfy_quant") && !ends_with(mapped, ".weight_scale") &&
            !ends_with(mapped, ".weight_scale_inv") && !ends_with(mapped, ".weight_scale_2")) {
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
    normalize_krea2_tensors(raw.tensors, dit, &cfg);
    for (const auto& qmeta : raw.quantization_metadata) {
        validate_quantization_metadata(qmeta, dit);
    }
    validate_dit_config_json(path, cfg);
    return dit;
}

void apply_lora_tensors(Weights& weights,
                        const std::unordered_map<std::string, Array>& lora_tensors,
                        float scale,
                        LoraBypassMap* bypass_out,
                        DeferredDenseLoraMap* deferred_dense_out) {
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
            const int base_in = vf::image_proj::logical_in_features(weights, prefix);
            if (down.ndim() != 2 || up.ndim() != 2 || down.shape(0) <= 0 ||
                down.shape(0) != up.shape(1) || up.shape(0) != base.shape(0) ||
                down.shape(1) != base_in) {
                throw std::runtime_error("Krea 2 LoRA shape mismatch for " + prefix);
            }
            const int rank = down.shape(0);
            const float alpha = entry.alpha.value_or(static_cast<float>(rank));
            const float coeff = scale * (alpha / static_cast<float>(rank));

            if (vf::image_proj::is_int8_convrot_layer(weights, prefix) ||
                vf::image_proj::is_fp8_layer(weights, prefix) ||
                vf::image_proj::is_fp4_layer(weights, prefix)) {
                if (!bypass_out) {
                    throw std::runtime_error("Krea 2 quantized LoRA requires LoraBypassMap: " + prefix);
                }
                (*bypass_out)[prefix].emplace_back(down, up, coeff);
            } else if (deferred_dense_out && parse_block_layer_index(prefix).has_value() &&
                       is_unevaluated_load(base)) {
                (*deferred_dense_out)[prefix].emplace_back(down, up, coeff);
            } else {
                Array cur = base;
                if (deferred_dense_out) {
                    if (auto it = deferred_dense_out->find(prefix); it != deferred_dense_out->end()) {
                        cur = apply_dense_lora_chain(std::move(cur), it->second);
                        deferred_dense_out->erase(it);
                    }
                }
                auto merged = apply_dense_lora_chain(
                    std::move(cur), {vf::image_proj::LoraBypass(down, up, coeff)});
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
    vf::sync_current_thread_streams();
    mx::clear_cache();
}

void apply_lora_file(Weights& weights,
                     const std::filesystem::path& path,
                     float scale,
                     LoraBypassMap* bypass_out,
                     DeferredDenseLoraMap* deferred_dense_out) {
    auto [tensors, metadata] = vf::load_safetensors_nocache(path, "Krea2 LoRA");
    (void)metadata;
    apply_lora_tensors(weights, tensors, scale, bypass_out, deferred_dense_out);
}

Array zero_center_rms_norm(const Array& x, const Array& weight, float eps) {
    const auto x32 = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
    const auto w32 = weight.dtype() == mx::float32 ? weight : mx::astype(weight, mx::float32);
    const auto y32 = mx::fast::rms_norm(x32, Array(1.0f, mx::float32) + w32, eps);
    return x.dtype() == mx::float32 ? y32 : mx::astype(y32, x.dtype());
}

Array gelu_tanh(const Array& x) {
    // Pass scalar constants as inputs so MLX's compile cache retains 0 bytes of GPU memory.
    static const auto compiled = mx::compile(+[](const std::vector<Array>& inputs) {
        const auto& x = inputs[0];
        const auto x32 = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
        const auto t = mx::clip(x32, inputs[1], inputs[2]);
        const auto inner = inputs[3] * (t + inputs[4] * t * t * t);
        const auto y32 = inputs[5] * x32 * (inputs[6] + mx::tanh(inner));
        return std::vector<Array>{x.dtype() == mx::float32 ? y32 : mx::astype(y32, x.dtype())};
    });
    return compiled({
        x,
        Array(-10.0f, mx::float32),
        Array(10.0f, mx::float32),
        Array(0.7978845608028654f, mx::float32),
        Array(0.044715f, mx::float32),
        Array(0.5f, mx::float32),
        Array(1.0f, mx::float32),
    })[0];
}

Array swiglu_fused(const Array& gate_raw, const Array& up) {
    if (mx::default_device() != mx::Device::gpu || !krea2_fused_activations_enabled()) {
        return (gate_raw * mx::sigmoid(gate_raw)) * up;
    }
    static const auto compiled = mx::compile(+[](const std::vector<Array>& inputs) {
        const auto& g = inputs[0];
        const auto& u = inputs[1];
        return std::vector<Array>{(g * mx::sigmoid(g)) * u};
    }, true);
    return compiled({gate_raw, up})[0];
}

Array adaln_mod_cast_fused(const Array& norm_f32,
                           const Array& gain_f32,
                           const Array& shift_f32,
                           mx::Dtype trunk_dtype) {
    auto stock = [&]() {
        const auto h_f32 = gain_f32 * norm_f32 + shift_f32;
        return h_f32.dtype() == trunk_dtype ? h_f32 : mx::astype(h_f32, trunk_dtype);
    };
    if (mx::default_device() != mx::Device::gpu || !krea2_fused_activations_enabled()) {
        return stock();
    }
    if (trunk_dtype == mx::bfloat16) {
        static const auto compiled_bf16 = mx::compile(+[](const std::vector<Array>& inputs) {
            return std::vector<Array>{mx::astype(inputs[1] * inputs[0] + inputs[2], mx::bfloat16)};
        }, true);
        return compiled_bf16({norm_f32, gain_f32, shift_f32})[0];
    }
    if (trunk_dtype == mx::float16) {
        static const auto compiled_fp16 = mx::compile(+[](const std::vector<Array>& inputs) {
            return std::vector<Array>{mx::astype(inputs[1] * inputs[0] + inputs[2], mx::float16)};
        }, true);
        return compiled_fp16({norm_f32, gain_f32, shift_f32})[0];
    }
    if (trunk_dtype == mx::float32) {
        static const auto compiled_fp32 = mx::compile(+[](const std::vector<Array>& inputs) {
            return std::vector<Array>{inputs[1] * inputs[0] + inputs[2]};
        }, true);
        return compiled_fp32({norm_f32, gain_f32, shift_f32})[0];
    }
    return stock();
}

Array gated_residual_fused(const Array& x,
                           const Array& proj_out,
                           const Array& gate_f32,
                           mx::Dtype trunk_dtype) {
    auto stock = [&]() {
        const auto proj_f32 = proj_out.dtype() == mx::float32 ? proj_out : mx::astype(proj_out, mx::float32);
        const auto gated_f32 = gate_f32 * proj_f32;
        return x + (gated_f32.dtype() == trunk_dtype ? gated_f32 : mx::astype(gated_f32, trunk_dtype));
    };
    if (mx::default_device() != mx::Device::gpu || !krea2_fused_activations_enabled()) {
        return stock();
    }
    if (trunk_dtype == mx::bfloat16) {
        static const auto compiled_bf16 = mx::compile(+[](const std::vector<Array>& inputs) {
            const auto proj_f32 = inputs[1].dtype() == mx::float32
                ? inputs[1]
                : mx::astype(inputs[1], mx::float32);
            return std::vector<Array>{inputs[0] + mx::astype(inputs[2] * proj_f32, mx::bfloat16)};
        }, true);
        return compiled_bf16({x, proj_out, gate_f32})[0];
    }
    if (trunk_dtype == mx::float16) {
        static const auto compiled_fp16 = mx::compile(+[](const std::vector<Array>& inputs) {
            const auto proj_f32 = inputs[1].dtype() == mx::float32
                ? inputs[1]
                : mx::astype(inputs[1], mx::float32);
            return std::vector<Array>{inputs[0] + mx::astype(inputs[2] * proj_f32, mx::float16)};
        }, true);
        return compiled_fp16({x, proj_out, gate_f32})[0];
    }
    if (trunk_dtype == mx::float32) {
        static const auto compiled_fp32 = mx::compile(+[](const std::vector<Array>& inputs) {
            const auto proj_f32 = inputs[1].dtype() == mx::float32
                ? inputs[1]
                : mx::astype(inputs[1], mx::float32);
            return std::vector<Array>{inputs[0] + inputs[2] * proj_f32};
        }, true);
        return compiled_fp32({x, proj_out, gate_f32})[0];
    }
    return stock();
}

namespace {

bool krea2_fused_attn_gate_enabled() {
    // Select compiled sigmoid gate with VESPERFORGE_KREA2_FUSED_ATTN_GATE=0.
    const char* value = std::getenv("VESPERFORGE_KREA2_FUSED_ATTN_GATE");
    return !(value && std::string_view(value) == "0");
}

std::atomic<uint64_t>& krea2_attn_sig_gate_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

// MLX GPU SDPA writes physical [1, L, H, D] (BLHD) when L == 1 or L > 8.
// In sdpa_vector mode (L in [2, 8]) it can write BHLD, so only bypass
// contiguous for unscheduled SDPA when L == 1 or L > 8 and Transpose perm is {0, 2, 1, 3}.
bool krea2_attn_flat_row_contiguous(const Array& a) {
    if (is_known_row_contiguous(a)) {
        return true;
    }
    if (a.status() == Array::unscheduled && a.has_primitive() &&
        std::string_view(a.primitive().name()) == "Reshape" &&
        a.ndim() == 2 && a.inputs().size() == 1) {
        const Array& t = a.inputs()[0];
        if (t.status() == Array::unscheduled && t.has_primitive() &&
            std::string_view(t.primitive().name()) == "Transpose" &&
            t.ndim() == 4 && t.shape(0) == 1 && t.inputs().size() == 1 &&
            static_cast<const mx::Transpose&>(t.primitive()).state() ==
                std::vector<int>{0, 2, 1, 3}) {
            const Array& src = t.inputs()[0];
            if (src.ndim() == 4 && src.shape(0) == 1 &&
                t.shape(1) == src.shape(2) && t.shape(2) == src.shape(1) &&
                t.shape(3) == src.shape(3) &&
                a.shape(0) == t.shape(1) && a.shape(1) == t.shape(2) * t.shape(3)) {
                const int rows = src.shape(2);
                if (src.status() != Array::unscheduled) {
                    const auto& st = src.strides();
                    return st.size() == 4 && st[3] == 1 &&
                           st[1] == static_cast<int64_t>(src.shape(3)) &&
                           (rows == 1 ||
                            st[2] == static_cast<int64_t>(src.shape(1)) *
                                         static_cast<int64_t>(src.shape(3)));
                }
                if (src.has_primitive() &&
                    std::string_view(src.primitive().name()) == "ScaledDotProductAttention" &&
                    (rows == 1 || rows > 8)) {
                    return true;
                }
            }
        }
    }
    return false;
}

} // namespace

uint64_t krea2_attn_sig_gate_dispatch_count() {
    return krea2_attn_sig_gate_counter().load(std::memory_order_relaxed);
}

Array attn_sig_gate_fused(const Array& attn_flat, const Array& gate_raw) {
    if (mx::default_device() != mx::Device::gpu || !krea2_fused_activations_enabled()) {
        return attn_flat * mx::sigmoid(gate_raw);
    }
    if (krea2_fused_attn_gate_enabled() &&
        attn_flat.ndim() == 2 && gate_raw.ndim() == 2 &&
        attn_flat.shape() == gate_raw.shape() &&
        attn_flat.dtype() == mx::bfloat16 && gate_raw.dtype() == mx::bfloat16 &&
        attn_flat.size() >= 8 && (attn_flat.size() % 4) == 0 &&
        attn_flat.size() / 4 <= static_cast<size_t>(std::numeric_limits<int>::max()) &&
        krea2_attn_flat_row_contiguous(attn_flat) &&
        is_known_row_contiguous(gate_raw)) {
        static const auto kernel = vf::metal_kernel(
            "vf_krea2_attn_sig_gate_bf16",
            {"attn_flat", "gate_raw"},
            {"out"},
            R"metal(
            const uint idx = thread_position_in_grid.x;
            const bfloat4 av = bfloat4(((const device packed_bfloat4*)attn_flat)[size_t(idx)]);
            const bfloat4 gv = bfloat4(((const device packed_bfloat4*)gate_raw)[size_t(idx)]);
            ((device packed_bfloat4*)out)[size_t(idx)] = packed_bfloat4(
                av.x * vf_krea2_mlx_sigmoid_bf16(gv.x),
                av.y * vf_krea2_mlx_sigmoid_bf16(gv.y),
                av.z * vf_krea2_mlx_sigmoid_bf16(gv.z),
                av.w * vf_krea2_mlx_sigmoid_bf16(gv.w));
            )metal",
            R"metal(
            inline bfloat16_t vf_krea2_mlx_sigmoid_bf16(bfloat16_t v) {
                auto y = bfloat16_t(1) / (bfloat16_t(1) + bfloat16_t(metal::precise::exp(metal::abs(float(v)))));
                return (v < bfloat16_t(0)) ? y : (bfloat16_t(1) - y);
            }
            )metal",
            true);
        const int total_vecs = static_cast<int>(attn_flat.size() / 4);
        krea2_attn_sig_gate_counter().fetch_add(1, std::memory_order_relaxed);
        return kernel(
            {attn_flat, gate_raw},
            {attn_flat.shape()},
            {mx::bfloat16},
            {total_vecs, 1, 1},
            {256, 1, 1},
            {},
            std::nullopt,
            false,
            {})[0];
    }
    static const auto compiled = mx::compile(+[](const std::vector<Array>& inputs) {
        return std::vector<Array>{inputs[0] * mx::sigmoid(inputs[1])};
    }, true);
    return compiled({attn_flat, gate_raw})[0];
}

Array rms_adaln_cast_fused(const Array& x,
                           const Array& norm_weight_f32,
                           const Array& gain_f32,
                           const Array& shift_f32,
                           float eps,
                           mx::Dtype trunk_dtype) {
    auto fallback = [&]() {
        const auto x_f32 = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
        const auto norm = mx::fast::rms_norm(x_f32, norm_weight_f32, eps);
        return adaln_mod_cast_fused(norm, gain_f32, shift_f32, trunk_dtype);
    };
    const bool supported =
        mx::default_device() == mx::Device::gpu &&
        krea2_fused_activations_enabled() &&
        x.ndim() == 2 &&
        x.shape(0) > 0 &&
        rms_adaln_cast_width_supported(x.shape(1)) &&
        x.dtype() == mx::bfloat16 &&
        trunk_dtype == mx::bfloat16 &&
        norm_weight_f32.dtype() == mx::float32 &&
        norm_weight_f32.ndim() == 1 &&
        norm_weight_f32.shape(0) == x.shape(1) &&
        gain_f32.dtype() == mx::float32 &&
        gain_f32.ndim() >= 1 && gain_f32.ndim() <= 2 &&
        gain_f32.size() == static_cast<size_t>(x.shape(1)) &&
        gain_f32.shape(gain_f32.ndim() - 1) == x.shape(1) &&
        shift_f32.dtype() == mx::float32 &&
        shift_f32.ndim() >= 1 && shift_f32.ndim() <= 2 &&
        shift_f32.size() == static_cast<size_t>(x.shape(1)) &&
        shift_f32.shape(shift_f32.ndim() - 1) == x.shape(1) &&
        rms_adaln_cast_wide_qualified(x.shape(1));
    if (!supported) {
        return fallback();
    }
    ++g_rms_adaln_cast_fused_hits;
    return rms_adaln_cast_launch(x, norm_weight_f32, gain_f32, shift_f32, eps, trunk_dtype);
}

uint64_t gated_residual_rms_adaln_cast_fused_hit_count() noexcept {
    return g_gated_res_rms_adaln_cast_fused_hits.load(std::memory_order_relaxed);
}

std::pair<Array, Array> gated_residual_rms_adaln_cast_fused(const Array& x,
                                                            const Array& proj_out,
                                                            const Array& gate_f32,
                                                            const Array& norm_weight_f32,
                                                            const Array& gain_f32,
                                                            const Array& shift_f32,
                                                            float eps,
                                                            mx::Dtype trunk_dtype) {
    auto fallback = [&]() -> std::pair<Array, Array> {
        auto y = gated_residual_fused(x, proj_out, gate_f32, trunk_dtype);
        auto h = rms_adaln_cast_fused(y, norm_weight_f32, gain_f32, shift_f32, eps, trunk_dtype);
        return {std::move(y), std::move(h)};
    };
    const bool supported =
        mx::default_device() == mx::Device::gpu &&
        krea2_fused_activations_enabled() &&
        x.ndim() == 2 &&
        x.shape(0) > 0 &&
        proj_out.shape() == x.shape() &&
        rms_adaln_cast_width_supported(x.shape(1)) &&
        x.size() >= 8 &&
        x.dtype() == mx::bfloat16 &&
        proj_out.dtype() == mx::bfloat16 &&
        trunk_dtype == mx::bfloat16 &&
        gate_f32.dtype() == mx::float32 &&
        norm_weight_f32.dtype() == mx::float32 &&
        gain_f32.dtype() == mx::float32 &&
        shift_f32.dtype() == mx::float32 &&
        norm_weight_f32.ndim() == 1 &&
        norm_weight_f32.shape(0) == x.shape(1) &&
        gate_f32.ndim() >= 1 && gate_f32.ndim() <= 2 &&
        gain_f32.ndim() >= 1 && gain_f32.ndim() <= 2 &&
        shift_f32.ndim() >= 1 && shift_f32.ndim() <= 2 &&
        gate_f32.size() == static_cast<size_t>(x.shape(1)) &&
        gate_f32.shape(gate_f32.ndim() - 1) == x.shape(1) &&
        gain_f32.size() == static_cast<size_t>(x.shape(1)) &&
        gain_f32.shape(gain_f32.ndim() - 1) == x.shape(1) &&
        shift_f32.size() == static_cast<size_t>(x.shape(1)) &&
        shift_f32.shape(shift_f32.ndim() - 1) == x.shape(1) &&
        is_known_row_contiguous(x) &&
        is_known_row_contiguous(proj_out) &&
        is_known_row_contiguous(gate_f32) &&
        is_known_row_contiguous(norm_weight_f32) &&
        is_known_row_contiguous(gain_f32) &&
        is_known_row_contiguous(shift_f32) &&
        rms_adaln_cast_wide_qualified(x.shape(1)) &&
        gated_residual_rms_adaln_launchable(x.shape(1));
    if (!supported) {
        return fallback();
    }
    g_gated_res_rms_adaln_cast_fused_hits.fetch_add(1, std::memory_order_relaxed);
    return gated_residual_rms_adaln_launch(
        x, proj_out, gate_f32, norm_weight_f32, gain_f32, shift_f32, eps);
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

// Set VESPERFORGE_KREA2_FUSED_ROPE=0 to disable the fused ZeroCenter-QKNorm +
// 3D interleaved RoPE + BHLD pack kernel and run the stock MLX path for A/B checks.
bool krea2_fused_rope_enabled() {
    const char* v = std::getenv("VESPERFORGE_KREA2_FUSED_ROPE");
    return !(v && v[0] == '0' && v[1] == '\0');
}

std::pair<Array, Array> qk_zero_center_norm_3d_interleaved_rope_fused(
    const Array& q,
    const Array& k,
    const Array& q_norm_scale,
    const Array& k_norm_scale,
    const Rope3DTable& rope,
    int l_txt,
    float eps,
    bool output_bhld,
    mx::StreamOrDevice stream) {
    if (!qk_zero_center_norm_3d_interleaved_rope_supported(
            q, k, q_norm_scale, k_norm_scale, rope, l_txt)) {
        throw std::invalid_argument(
            "qk_zero_center_norm_3d_interleaved_rope_fused requires [L, H, D] FP32/BF16/FP16 inputs with D in {32, 64, 128}");
    }
    const int seq = q.shape(0);
    const int hq = q.shape(1);
    const int hkv = k.shape(1);
    const int dh = q.shape(2);
    const mx::Shape q_out_shape = output_bhld ? mx::Shape{1, hq, seq, dh} : mx::Shape{seq, hq, dh};
    const mx::Shape k_out_shape = output_bhld ? mx::Shape{1, hkv, seq, dh} : mx::Shape{seq, hkv, dh};
    if (seq == 0) {
        return {mx::zeros(q_out_shape, q.dtype(), stream), mx::zeros(k_out_shape, k.dtype(), stream)};
    }
    static const auto kernel = vf::metal_kernel(
        "vf_krea2_qk_norm_rope_3d",
        {"q", "k", "q_w", "k_w", "cosine", "sine", "l_txt", "norm_eps"},
        {"q_out", "k_out"},
        krea2_qk_norm_rope_3d_source,
        krea2_qk_norm_rope_header,
        true);
    auto outs = kernel(
        {q, k, q_norm_scale, k_norm_scale, rope.cos, rope.sin,
         Array(l_txt, mx::int32), Array(eps, mx::float32)},
        {q_out_shape, k_out_shape},
        {q.dtype(), k.dtype()},
        {32, hq + hkv, seq},
        {32, 1, 1},
        {{"T", q.dtype()},
         {"WT", q_norm_scale.dtype()},
         {"D", dh},
         {"OUT_BHLD", output_bhld ? 1 : 0}},
        std::nullopt,
        false,
        stream);
    return {std::move(outs[0]), std::move(outs[1])};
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
    const auto is_text_fusion = [](const std::string& key) {
        return starts_with(key, "txtfusion.") || starts_with(key, "txtmlp.");
    };
    std::erase_if(w.tensors, [&](const auto& entry) { return is_text_fusion(entry.first); });
    std::erase_if(w.validated_convrot_prefixes, [&](const auto& entry) { return is_text_fusion(entry.first); });
    std::erase_if(w.validated_fp8_prefixes, [&](const auto& entry) { return is_text_fusion(entry.first); });
    std::erase_if(w.validated_fp8_scales, [&](const auto& entry) { return is_text_fusion(entry.first); });
    std::erase_if(w.validated_fp4_prefixes, [&](const auto& entry) { return is_text_fusion(entry.first); });
    std::erase_if(w.validated_fp4_scales, [&](const auto& entry) { return is_text_fusion(entry.first); });
    std::erase_if(w.unswizzled_nvfp4_scales, [&](const auto& entry) { return is_text_fusion(entry.first); });
    std::erase_if(w.validated_nvfp4_scale2, [&](const auto& entry) { return is_text_fusion(entry.first); });
    std::erase_if(w.swapped_nvfp4_weights, [&](const auto& entry) { return is_text_fusion(entry.first); });
    if (loras) {
        std::erase_if(*loras, [&](const auto& entry) { return is_text_fusion(entry.first); });
    }
    vf::sync_current_thread_streams();
    mx::clear_cache();
}

void unload_timestep_mlp(Weights& w, LoraBypassMap* loras) {
    const auto is_timestep_mlp = [](const std::string& key) {
        return starts_with(key, "tmlp.") || starts_with(key, "tproj.");
    };
    std::erase_if(w.tensors, [&](const auto& entry) { return is_timestep_mlp(entry.first); });
    std::erase_if(w.validated_convrot_prefixes, [&](const auto& entry) { return is_timestep_mlp(entry.first); });
    std::erase_if(w.validated_fp8_prefixes, [&](const auto& entry) { return is_timestep_mlp(entry.first); });
    std::erase_if(w.validated_fp8_scales, [&](const auto& entry) { return is_timestep_mlp(entry.first); });
    std::erase_if(w.validated_fp4_prefixes, [&](const auto& entry) { return is_timestep_mlp(entry.first); });
    std::erase_if(w.validated_fp4_scales, [&](const auto& entry) { return is_timestep_mlp(entry.first); });
    std::erase_if(w.unswizzled_nvfp4_scales, [&](const auto& entry) { return is_timestep_mlp(entry.first); });
    std::erase_if(w.validated_nvfp4_scale2, [&](const auto& entry) { return is_timestep_mlp(entry.first); });
    std::erase_if(w.swapped_nvfp4_weights, [&](const auto& entry) { return is_timestep_mlp(entry.first); });
    if (loras) {
        std::erase_if(*loras, [&](const auto& entry) { return is_timestep_mlp(entry.first); });
    }
    vf::sync_current_thread_streams();
    mx::clear_cache();
}

size_t krea2_resident_budget_bytes(size_t working_set) {
    if (working_set == 0) {
        return 0;
    }
    constexpr size_t kGiB = 1024ULL * 1024ULL * 1024ULL;
    constexpr size_t kWs10 = 10ULL * kGiB;
    constexpr size_t kWs12 = 12ULL * kGiB;
    constexpr size_t kWs16 = 16ULL * kGiB;
    constexpr size_t kWs21 = 21ULL * kGiB;

    // 75% up to 10 GiB (7.80 GiB at 10.67 GiB, 8.40 GiB at 12 GiB, 12.0 GiB at 16 GiB),
    // then ramp monotonically to 88% by 21 GiB so 32 GB+ hosts stay unchanged.
    constexpr size_t kBudget10 = (kWs10 / 100u) * 75u;
    constexpr size_t kBudget12 = (kWs12 / 10u) * 7u;
    constexpr size_t kBudget16 = (kWs16 / 4u) * 3u;
    constexpr size_t kBudget21 = (kWs21 / 100u) * 88u;

    if (working_set <= kWs10) {
        return (working_set / 100u) * 75u;
    }
    if (working_set <= kWs12) {
        return kBudget10 + ((working_set - kWs10) * (kBudget12 - kBudget10)) / (kWs12 - kWs10);
    }
    if (working_set <= kWs16) {
        return kBudget12 + ((working_set - kWs12) * (kBudget16 - kBudget12)) / (kWs16 - kWs12);
    }
    if (working_set < kWs21) {
        const size_t dx = working_set - kWs16;
        const size_t span = kWs21 - kWs16;
        const size_t dy = kBudget21 - kBudget16;
        return kBudget16 + static_cast<size_t>(
            (static_cast<double>(dx) * static_cast<double>(dy)) / static_cast<double>(span));
    }
    return (working_set / 100u) * 88u;
}

size_t dit_activation_bytes(int seq_rows, const DitConfig& cfg) {
    // One block keeps up to eight FP32 hidden-width rows (residual, norm, modulated input,
    // RoPE query and key, attention output, gated sum) and three FFN-width rows of the
    // trunk dtype (gate, up and their product) live at once.
    const size_t rows = static_cast<size_t>(std::max(seq_rows, 0));
    const size_t hidden = static_cast<size_t>(cfg.hidden_size) * 8u * sizeof(float);
    const size_t ffn = static_cast<size_t>(cfg.ffn_size) * 3u * 2u;
    return rows * (hidden + ffn);
}

int dit_resident_layers(const Weights& w,
                        const DitConfig& cfg,
                        size_t activation_bytes,
                        size_t budget_bytes,
                        const DeferredDenseLoraMap* deferred_dense,
                        const LoraBypassMap* bypass_loras) {
    size_t total = deferred_dense_lora_bytes(deferred_dense) + deferred_dense_lora_bytes(bypass_loras);
    for (const auto& [key, value] : w.tensors) {
        total += value.nbytes();
    }
    std::vector<size_t> streamable(static_cast<size_t>(cfg.num_layers), 0);
    std::vector<size_t> scratch(static_cast<size_t>(cfg.num_layers), 0);
    bool any_streamable = false;
    size_t all_scratch = 0;
    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string prefix = block_prefix(i);
        for (const auto& [key, value] : w.tensors) {
            if (is_block_weight(key, prefix) && is_unevaluated_load(value)) {
                streamable[static_cast<size_t>(i)] += value.nbytes();
                any_streamable = true;
            }
        }
        scratch[static_cast<size_t>(i)] = block_merge_scratch_bytes(w, i, deferred_dense);
        all_scratch = std::max(all_scratch, scratch[static_cast<size_t>(i)]);
    }
    if (!any_streamable || std::max(total + all_scratch, total + activation_bytes) <= budget_bytes) {
        return cfg.num_layers;
    }
    // Stream the last blocks until both prepare-stage resident merge and forward-stage
    // streaming (resident + two-block read window + merge scratch + activations) fit.
    size_t resident = total;
    for (int r = cfg.num_layers - 1; r >= 0; --r) {
        resident -= streamable[static_cast<size_t>(r)];
        size_t prefix_scratch = 0, suffix_scratch = 0, window = streamable[static_cast<size_t>(r)];
        for (int i = 0; i < r; ++i) prefix_scratch = std::max(prefix_scratch, scratch[static_cast<size_t>(i)]);
        for (int i = r; i < cfg.num_layers; ++i) {
            if (i + 1 < cfg.num_layers) {
                window = std::max(window,
                                  streamable[static_cast<size_t>(i)] + streamable[static_cast<size_t>(i + 1)]);
            }
            suffix_scratch = std::max(suffix_scratch, scratch[static_cast<size_t>(i)]);
        }
        if (std::max(resident + prefix_scratch,
                     resident + window + suffix_scratch + activation_bytes) <= budget_bytes) {
            return r;
        }
    }
    return 0;
}

DitLayerStream split_streamed_layers_defer_resident(Weights& w,
                                                    const DitConfig& cfg,
                                                    int resident_layers,
                                                    DeferredDenseLoraMap* deferred_dense) {
    if (resident_layers < 0 || resident_layers > cfg.num_layers) {
        throw std::runtime_error("Krea 2 resident DiT layer count out of range");
    }
    std::vector<std::vector<std::string>> per_layer;
    if (deferred_dense && !deferred_dense->empty()) {
        per_layer.resize(static_cast<size_t>(cfg.num_layers));
        for (const auto& [prefix, entries] : *deferred_dense) {
            const auto layer = parse_block_layer_index(prefix);
            if (!layer.has_value() || *layer < 0 || *layer >= cfg.num_layers) {
                throw std::runtime_error("Krea 2 deferred dense LoRA prefix out of block range: " + prefix);
            }
            const std::string wkey = prefix + ".weight";
            if (!w.has(wkey)) {
                throw std::runtime_error("Krea 2 deferred dense LoRA target missing from weights: " + wkey);
            }
            if (!entries.empty()) per_layer[static_cast<size_t>(*layer)].push_back(prefix);
        }
        for (auto& prefixes : per_layer) std::sort(prefixes.begin(), prefixes.end());
    }
    DitLayerStream stream;
    stream.resident_layers = resident_layers;
    stream.sources.resize(static_cast<size_t>(cfg.num_layers));
    for (int i = resident_layers; i < cfg.num_layers; ++i) {
        const std::string prefix = block_prefix(i);
        auto& sources = stream.sources[static_cast<size_t>(i)];
        for (auto it = w.tensors.begin(); it != w.tensors.end();) {
            if (is_block_weight(it->first, prefix) && is_unevaluated_load(it->second)) {
                sources.emplace_back(it->first, std::move(it->second));
                it = w.tensors.erase(it);
            } else {
                ++it;
            }
        }
        if (per_layer.empty() || per_layer[static_cast<size_t>(i)].empty()) continue;
        bool merged_any = false;
        for (const auto& stem : per_layer[static_cast<size_t>(i)]) {
            const std::string wkey = stem + ".weight";
            auto it = deferred_dense->find(stem);
            if (w.has(wkey)) {
                w.tensors.insert_or_assign(wkey, apply_dense_lora_chain(w.get(wkey), it->second));
                merged_any = true;
            } else {
                if (stream.block_dense_loras.empty()) {
                    stream.block_dense_loras.resize(static_cast<size_t>(cfg.num_layers));
                }
                stream.block_dense_loras[static_cast<size_t>(i)].emplace(stem, std::move(it->second));
            }
            deferred_dense->erase(it);
        }
        if (merged_any) {
            vf::sync_current_thread_streams();
            mx::clear_cache();
        }
    }
    return stream;
}

int finalize_nvfp4_weights_matching(Weights& w, std::string_view prefix_filter, bool invert_filter) {
    std::vector<std::string> prefixes;
    for (const auto& [key, tensor] : w.tensors) {
        if (key.size() <= 7 || key.compare(key.size() - 7, 7, ".weight") != 0 ||
            tensor.dtype() != mx::uint8) {
            continue;
        }
        const bool matches = starts_with(key, prefix_filter);
        if (matches == invert_filter) {
            continue;
        }
        const std::string prefix = key.substr(0, key.size() - 7);
        if (vf::image_proj::classify_layer(w, prefix) == vf::image_proj::StorageKind::Nvfp4) {
            prefixes.push_back(prefix);
        }
    }
    std::sort(prefixes.begin(), prefixes.end());
    int finalized = 0;
    for (const auto& prefix : prefixes) {
        const std::string wkey = prefix + ".weight";
        auto it = w.tensors.find(wkey);
        if (it == w.tensors.end()) {
            continue;
        }
        const auto swit = w.swapped_nvfp4_weights.find(prefix);
        if (swit != w.swapped_nvfp4_weights.end() && swit->second == it->second.id()) {
            continue;
        }
        Array swapped = vf::image_proj::swap_nvfp4_nibbles(it->second);
        mx::eval(swapped);
        const uintptr_t new_id = swapped.id();
        it->second = std::move(swapped);
        w.swapped_nvfp4_weights.insert_or_assign(prefix, new_id);
        ++finalized;
    }
    return finalized;
}

DitLayerStream split_streamed_layers(Weights& w,
                                     const DitConfig& cfg,
                                     int resident_layers,
                                     DeferredDenseLoraMap* deferred_dense) {
    if (resident_layers < 0 || resident_layers > cfg.num_layers) {
        throw std::runtime_error("Krea 2 resident DiT layer count out of range");
    }
    std::vector<std::vector<std::string>> per_layer;
    if (deferred_dense && !deferred_dense->empty()) {
        per_layer.resize(static_cast<size_t>(cfg.num_layers));
        for (const auto& [prefix, entries] : *deferred_dense) {
            const auto layer = parse_block_layer_index(prefix);
            if (!layer.has_value() || *layer < 0 || *layer >= cfg.num_layers) {
                throw std::runtime_error("Krea 2 deferred dense LoRA prefix out of block range: " + prefix);
            }
            const std::string wkey = prefix + ".weight";
            if (!w.has(wkey)) {
                throw std::runtime_error("Krea 2 deferred dense LoRA target missing from weights: " + wkey);
            }
            if (!entries.empty()) per_layer[static_cast<size_t>(*layer)].push_back(prefix);
        }
        for (auto& prefixes : per_layer) std::sort(prefixes.begin(), prefixes.end());
        for (int i = 0; i < resident_layers; ++i) {
            const auto& prefixes = per_layer[static_cast<size_t>(i)];
            if (prefixes.empty()) continue;
            for (const auto& prefix : prefixes) {
                const std::string wkey = prefix + ".weight";
                auto it = deferred_dense->find(prefix);
                w.tensors.insert_or_assign(wkey, apply_dense_lora_chain(w.get(wkey), it->second));
                deferred_dense->erase(it);
            }
            vf::sync_current_thread_streams();
            mx::clear_cache();
        }
    }
    DitLayerStream stream;
    stream.resident_layers = resident_layers;
    stream.sources.resize(static_cast<size_t>(cfg.num_layers));
    for (int i = resident_layers; i < cfg.num_layers; ++i) {
        const std::string prefix = block_prefix(i);
        auto& sources = stream.sources[static_cast<size_t>(i)];
        for (auto it = w.tensors.begin(); it != w.tensors.end();) {
            if (is_block_weight(it->first, prefix) && is_unevaluated_load(it->second)) {
                sources.emplace_back(it->first, std::move(it->second));
                it = w.tensors.erase(it);
            } else {
                ++it;
            }
        }
        if (per_layer.empty() || per_layer[static_cast<size_t>(i)].empty()) continue;
        bool merged_any = false;
        for (const auto& stem : per_layer[static_cast<size_t>(i)]) {
            const std::string wkey = stem + ".weight";
            auto it = deferred_dense->find(stem);
            if (w.has(wkey)) {
                w.tensors.insert_or_assign(wkey, apply_dense_lora_chain(w.get(wkey), it->second));
                merged_any = true;
            } else {
                if (stream.block_dense_loras.empty()) {
                    stream.block_dense_loras.resize(static_cast<size_t>(cfg.num_layers));
                }
                stream.block_dense_loras[static_cast<size_t>(i)].emplace(stem, std::move(it->second));
            }
            deferred_dense->erase(it);
        }
        if (merged_any) {
            vf::sync_current_thread_streams();
            mx::clear_cache();
        }
    }
    if (deferred_dense) deferred_dense->clear();
    return stream;
}

Array dit_forward_step(const Weights& w,
                       const Array& latent_nchw,
                       const Array& txt_cond,
                       const Rope3DTable& rope,
                       float sigma,
                       const DitConfig& cfg,
                       const LoraBypassMap* loras) {
    const auto tm = compute_timestep_mod(w, sigma, cfg, loras);
    return dit_forward_with_mod(w, latent_nchw, txt_cond, rope, tm, cfg, loras);
}

std::pair<Array, Array> dit_forward_pair(const Weights& w,
                                         const Array& latent_nchw,
                                         const Array& cond_txt,
                                         const Array& uncond_txt,
                                         const Rope3DTable& rope,
                                         const TimestepMod& tm,
                                         const DitConfig& cfg,
                                         const LoraBypassMap* loras,
                                         const DitLayerStream* stream) {
    if (stream && stream->resident_layers < cfg.num_layers && cfg.num_layers > 0 &&
        krea2_stream_shared_block_enabled()) {
        if (latent_nchw.ndim() != 4 || latent_nchw.shape(0) != 1 ||
            latent_nchw.shape(1) != cfg.latent_channels) {
            throw std::runtime_error("Krea 2 DiT expected latent [1, C, H_lat, W_lat]");
        }
        if (cond_txt.ndim() != 2 || cond_txt.shape(1) != cfg.hidden_size ||
            uncond_txt.ndim() != 2 || uncond_txt.shape(1) != cfg.hidden_size) {
            throw std::runtime_error("Krea 2 DiT expected txt_cond [L_txt, hidden_size]");
        }

        const int lat_h = latent_nchw.shape(2);
        const int lat_w = latent_nchw.shape(3);
        const int d = cfg.hidden_size;
        const int resident_layers = stream->resident_layers;
        if (resident_layers < 0 || resident_layers > cfg.num_layers ||
            stream->sources.size() != static_cast<size_t>(cfg.num_layers) ||
            (!stream->block_dense_loras.empty() &&
             stream->block_dense_loras.size() != static_cast<size_t>(cfg.num_layers))) {
            throw std::runtime_error("Krea 2 DiT layer stream does not match the block count");
        }
        const auto is_streamed = [&](int layer) {
            return layer >= resident_layers && layer < cfg.num_layers;
        };

        std::optional<Weights> streamed_block;
        if (is_streamed(0)) {
            streamed_block.emplace(materialize_streamed_block(w, *stream, 0));
        }
        const Weights& first_block = streamed_block ? *streamed_block : w;
        const auto trunk_dtype = vf::image_proj::infer_activation_dtype(first_block.get("blocks.0.attn.wq.weight"));
        const auto patches = patchify_symmetric(latent_nchw, cfg.patch_h, cfg.patch_w);
        const auto patches_typed = patches.dtype() == trunk_dtype ? patches : mx::astype(patches, trunk_dtype);
        const auto img_tokens = linear_typed(patches_typed, w, "first", loras);
        const auto cond_txt_typed = cond_txt.dtype() == trunk_dtype ? cond_txt : mx::astype(cond_txt, trunk_dtype);
        const auto uncond_txt_typed = uncond_txt.dtype() == trunk_dtype ? uncond_txt : mx::astype(uncond_txt, trunk_dtype);

        const int l_txt_c = cond_txt_typed.shape(0);
        const int l_txt_u = uncond_txt_typed.shape(0);
        const int l_img = img_tokens.shape(0);
        if (rope.cos.shape(0) != l_img) {
            throw std::runtime_error("Krea 2 RoPE table length does not match image token count");
        }

        // Keep cond and uncond as independent sequences on each loaded block to stay bit-exact.
        Array x_cond = mx::concatenate({cond_txt_typed, img_tokens}, 0);
        Array x_uncond = mx::concatenate({uncond_txt_typed, img_tokens}, 0);
        const Array temb_mod_6d = mx::reshape(tm.temb_mod, {6, d});

        const bool pipe_stage_enabled = krea2_pipe_stage_enabled();
        const bool use_step_mod_6d =
            mx::default_device() == mx::Device::gpu && krea2_step_mod_6d_enabled();
        std::vector<Array> prev_pipe_roots_c;
        std::vector<Array> prev_pipe_roots_u;
        std::optional<Weights> next_block;
        for (int i = 0; i < cfg.num_layers; ++i) {
            if (is_streamed(i)) {
                if (i > 0 && is_streamed(i - 1)) {
                    mx::eval(x_cond, x_uncond);
                }
                if (next_block) {
                    streamed_block = std::move(next_block);
                    next_block.reset();
                } else if (i > 0) {
                    streamed_block.emplace(materialize_streamed_block(w, *stream, i));
                }
            } else {
                streamed_block.reset();
            }
            if (is_streamed(i + 1)) {
                next_block.emplace(materialize_streamed_block(w, *stream, i + 1));
                async_eval_weights(*next_block);
            }
            const Weights& bw = streamed_block ? *streamed_block : w;
            bool block_pipe_c = false;
            bool block_pipe_u = false;
            x_cond = dit_forward_block(
                w, bw, i, std::move(x_cond), l_txt_c, rope, temb_mod_6d, cfg, trunk_dtype,
                loras, is_streamed(i), pipe_stage_enabled, use_step_mod_6d,
                prev_pipe_roots_c, &block_pipe_c);
            if (is_streamed(i)) {
                vf::async_eval(x_cond);
            }
            x_uncond = dit_forward_block(
                w, bw, i, std::move(x_uncond), l_txt_u, rope, temb_mod_6d, cfg, trunk_dtype,
                loras, is_streamed(i), pipe_stage_enabled, use_step_mod_6d,
                prev_pipe_roots_u, &block_pipe_u);
            if (is_streamed(i)) {
                if (i + 1 < cfg.num_layers) {
                    vf::async_eval(x_uncond);
                } else {
                    mx::eval(x_cond, x_uncond);
                }
            } else if (!block_pipe_c && !block_pipe_u && (i + 1) % 4 == 0 && (i + 1) < cfg.num_layers) {
                vf::async_eval(x_cond, x_uncond);
            }
        }
        streamed_block.reset();

        auto v_cond = dit_finalize_tokens(
            w, x_cond, l_txt_c, lat_h, lat_w, tm, cfg, trunk_dtype, use_step_mod_6d, loras);
        auto v_uncond = dit_finalize_tokens(
            w, x_uncond, l_txt_u, lat_h, lat_w, tm, cfg, trunk_dtype, use_step_mod_6d, loras);
        return {std::move(v_cond), std::move(v_uncond)};
    }

    auto v_cond = dit_forward_with_mod(w, latent_nchw, cond_txt, rope, tm, cfg, loras, stream);
    if (stream && stream->resident_layers < cfg.num_layers) {
        mx::eval(v_cond);
    } else {
        vf::async_eval(v_cond);
    }
    auto v_uncond = dit_forward_with_mod(w, latent_nchw, uncond_txt, rope, tm, cfg, loras, stream);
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

constexpr int kEncodeTextLayersPerTick = 5;

mx::Dtype host_dtype_to_mlx(uint32_t raw_dtype) {
    switch (raw_dtype) {
        case VF_KREA2_DTYPE_F32: return mx::float32;
        case VF_KREA2_DTYPE_BF16: return mx::bfloat16;
        case VF_KREA2_DTYPE_F16: return mx::float16;
        case VF_KREA2_DTYPE_I8: return mx::int8;
        case VF_KREA2_DTYPE_U8: return mx::uint8;
        case VF_KREA2_DTYPE_I32: return mx::int32;
        default:
            throw std::runtime_error("Unsupported Krea 2 host tensor dtype");
    }
}

Array make_array_from_host_bytes(const uint8_t* data, size_t data_len, const mx::Shape& shape, mx::Dtype dt) {
    auto build = [&]<typename T>() -> Array {
        const size_t count = data_len / sizeof(T);
        std::vector<T> buf(count);
        if (data_len > 0) {
            std::memcpy(buf.data(), data, data_len);
        }
        return Array(buf.data(), shape, dt);
    };
    if (dt == mx::float32) return build.template operator()<float>();
    if (dt == mx::bfloat16) return build.template operator()<mx::bfloat16_t>();
    if (dt == mx::float16) return build.template operator()<mx::float16_t>();
    if (dt == mx::int8) return build.template operator()<int8_t>();
    if (dt == mx::uint8) return build.template operator()<uint8_t>();
    if (dt == mx::int32) return build.template operator()<int32_t>();
    throw std::runtime_error("Unsupported Krea 2 host tensor dtype");
}

void inject_host_tensors_for_resident_layer(Weights& w,
                                            int layer_idx,
                                            const VfKrea2HostTensor* tensors,
                                            size_t tensors_len) {
    const std::string expected_prefix = block_prefix(layer_idx);
    for (size_t i = 0; i < tensors_len; ++i) {
        const auto& t = tensors[i];
        if (!t.name || !t.name[0]) {
            throw std::runtime_error("Null Krea 2 host tensor name");
        }
        const std::string mapped = canonicalize_dit_key(t.name);
        if (mapped.empty() || !starts_with(mapped, expected_prefix)) {
            continue;
        }
        auto it = w.tensors.find(mapped);
        if (it == w.tensors.end() || !is_unevaluated_load(it->second)) {
            continue;
        }
        if (t.ndim > 0 && !t.shape) {
            throw std::runtime_error("Null Krea 2 host tensor shape for " + mapped);
        }
        const mx::Dtype dt = host_dtype_to_mlx(t.dtype);
        mx::Shape shape;
        shape.reserve(t.ndim);
        size_t numel = 1;
        for (size_t d = 0; d < t.ndim; ++d) {
            if (t.shape[d] < 0) {
                throw std::runtime_error("Negative Krea 2 host tensor dim for " + mapped);
            }
            const size_t dim = static_cast<size_t>(t.shape[d]);
            if (dim > 0 && numel > std::numeric_limits<size_t>::max() / dim) {
                throw std::runtime_error("Overflowing Krea 2 host tensor shape for " + mapped);
            }
            numel *= dim;
            shape.push_back(t.shape[d]);
        }
        const size_t elem_size = mx::size_of(dt);
        if (numel > std::numeric_limits<size_t>::max() / elem_size ||
            numel * elem_size != t.data_len) {
            throw std::runtime_error("Krea 2 host tensor byte length mismatch for " + mapped);
        }
        if (t.data_len > 0 && !t.data) {
            throw std::runtime_error("Null Krea 2 host tensor data for " + mapped);
        }
        Array val = make_array_from_host_bytes(t.data, t.data_len, shape, dt);
        if (!ends_with(mapped, ".comfy_quant") && !ends_with(mapped, ".weight_scale") &&
            !ends_with(mapped, ".weight_scale_inv") && !ends_with(mapped, ".weight_scale_2")) {
            val = ingest_tensor(std::move(val));
        }
        it->second = std::move(val);
    }
}

size_t count_unevaluated_dit_layer_tensors_after_inject(
    const std::filesystem::path& dit_path,
    int layer_index,
    const VfKrea2HostTensor* tensors,
    size_t tensors_len) {
    DitConfig cfg;
    Weights w = load_krea2_dit_weights(dit_path, cfg);
    vf::image_proj::prepare_convrot_weights(w);
    vf::image_proj::prepare_fp4_weights(w);
    inject_host_tensors_for_resident_layer(w, layer_index, tensors, tensors_len);
    const std::string pfx = block_prefix(layer_index);
    size_t remaining = 0;
    for (const auto& [k, v] : w.tensors) {
        if (starts_with(k, pfx) && is_unevaluated_load(v)) {
            ++remaining;
        }
    }
    return remaining;
}

void warm_resident_dit_layer_weights(Weights& w,
                                     const DitConfig& cfg,
                                     int layer_idx,
                                     DeferredDenseLoraMap& deferred_dense) {
    const std::string prefix = block_prefix(layer_idx);
    std::vector<std::string> layer_prefixes;
    for (const auto& [stem, entries] : deferred_dense) {
        const auto parsed = parse_block_layer_index(stem);
        if (parsed.has_value() && *parsed == layer_idx && !entries.empty()) {
            layer_prefixes.push_back(stem);
        }
    }
    std::sort(layer_prefixes.begin(), layer_prefixes.end());
    for (const auto& stem : layer_prefixes) {
        const std::string wkey = stem + ".weight";
        auto it = deferred_dense.find(stem);
        if (it != deferred_dense.end()) {
            w.tensors.insert_or_assign(wkey, apply_dense_lora_chain(w.get(wkey), it->second));
            deferred_dense.erase(it);
        }
    }
    hoist_resident_mod_norm_for_layer(w, cfg, layer_idx);
    (void)finalize_nvfp4_weights_matching(w, prefix, /*invert_filter=*/false);

    std::vector<Array> to_eval;
    for (const auto& [key, tensor] : w.tensors) {
        if (starts_with(key, prefix)) {
            to_eval.push_back(tensor);
        }
    }
    if (!to_eval.empty()) {
        mx::eval(to_eval);
    }
    vf::sync_current_thread_streams();
    mx::clear_cache();
}

int count_materialized_resident_layers(const Weights& w, int resident_layers) {
    int materialized = 0;
    for (int i = 0; i < resident_layers; ++i) {
        const std::string prefix = block_prefix(i);
        bool saw_tensor = false;
        bool has_lazy = false;
        for (const auto& [key, tensor] : w.tensors) {
            if (starts_with(key, prefix)) {
                saw_tensor = true;
                if (is_unevaluated_load(tensor)) {
                    has_lazy = true;
                    break;
                }
            }
        }
        if (saw_tensor && !has_lazy) {
            ++materialized;
        }
    }
    return materialized;
}

} // namespace vf::krea2

struct VfKrea2Run {
    explicit VfKrea2Run(const VfKrea2Request& req)
        : text_encoder(req.text_encoder), transformer(req.transformer), vae(req.vae) {}

    vf::StagedCheckpointFiles text_encoder;
    vf::StagedCheckpointFiles transformer;
    vf::StagedCheckpointFiles vae;
    std::string output;
    std::string noise_path;
    std::string dump_stages_dir;
    std::vector<uint32_t> pos_ids;
    size_t pos_prefix_drop = 0;
    std::vector<uint32_t> neg_ids;
    size_t neg_prefix_drop = 0;
    std::vector<float> sigmas;
    std::vector<vf::krea2::ErSde3StepCoeffs> er_sde3_coeffs;
    std::vector<std::pair<vf::StagedCheckpointFiles, float>> loras;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t steps = 0;
    uint32_t sampler_kind = 0;
    float krea_guidance_scale = 0.0f;
    uint64_t seed = 0;
    bool use_cfg = false;
    bool dump = false;

    std::chrono::steady_clock::time_point t_total_start{};
    bool started = false;
    VfKrea2Receipt receipt{};

    VfKrea2RunStage next_stage = VF_KREA2_STAGE_ENCODE_TEXT;
    uint32_t next_denoise_step = 0;
    bool failed = false;

    std::unique_ptr<vf::image_text::Qwen3BatchEncoder> te_encoder;
    std::chrono::steady_clock::time_point te_start{};
    std::optional<vf::Array> pos_vlm_taps;
    std::optional<vf::Array> neg_vlm_taps;

    vf::krea2::DitConfig dcfg{};
    std::optional<vf::Weights> dit_weights;
    std::optional<vf::krea2::DitLayerStream> dit_stream;
    vf::krea2::DeferredDenseLoraMap deferred_dense_loras;
    int resident_dit_layers = 0;
    int next_warm_dit_layer = 0;
    std::vector<vf::krea2::TimestepMod> timestep_mods;
    vf::krea2::LoraBypassMap bypasses;
    std::optional<vf::Array> pos_txt;
    std::optional<vf::Array> neg_txt;
    std::optional<vf::krea2::Rope3DTable> rope;
    std::optional<vf::Array> latents;
    std::optional<vf::Array> prev_d1;
    std::optional<vf::Array> prev_d2;

    std::unordered_map<std::string, vf::Array> stage_dump;

    std::vector<uint8_t> rgb8_host;
    bool rgb8_ready = false;
    bool rgb8_taken = false;

    void release_gpu_state() noexcept {
        vf::krea2::clear_krea2_resident_mod_norm_cache();
        te_encoder.reset();
        pos_vlm_taps.reset();
        neg_vlm_taps.reset();
        dit_weights.reset();
        dit_stream.reset();
        deferred_dense_loras.clear();
        timestep_mods.clear();
        bypasses.clear();
        pos_txt.reset();
        neg_txt.reset();
        rope.reset();
        latents.reset();
        prev_d1.reset();
        prev_d2.reset();
        stage_dump.clear();
        try {
            vf::sync_current_thread_streams();
            vf::mx::clear_cache();
        } catch (...) {
        }
    }

    ~VfKrea2Run() noexcept {
        release_gpu_state();
    }
};

extern "C" int vf_krea2_run_new(const VfKrea2Request* req,
                                VfKrea2Run** out_run,
                                char* error,
                                size_t error_cap) noexcept {
    using namespace vf;
    using namespace vf::krea2;
    try {
        vf::track_default_gpu_stream();
        if (!out_run) {
            write_error(error, error_cap, "Null Krea 2 run output pointer");
            return -1;
        }
        *out_run = nullptr;
        if (!req) {
            write_error(error, error_cap, "Null Krea 2 request pointer");
            return -1;
        }
        if (!req->text_encoder || !req->text_encoder[0] ||
            !req->transformer || !req->transformer[0] ||
            !req->vae || !req->vae[0]) {
            write_error(error, error_cap, "Krea 2 requires text_encoder, transformer, and vae paths");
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
        if (req->loras_len > 0 && !req->loras) {
            write_error(error, error_cap, "Null Krea 2 LoRA list pointer");
            return -1;
        }

        auto run = std::make_unique<VfKrea2Run>(*req);
        if (req->output && req->output[0] != '\0') {
            run->output = req->output;
        }
        if (req->noise_path && req->noise_path[0] != '\0') {
            run->noise_path = req->noise_path;
        }
        if (req->dump_stages_dir && req->dump_stages_dir[0] != '\0') {
            run->dump_stages_dir = req->dump_stages_dir;
            run->dump = true;
        }
        run->pos_ids.assign(req->pos_ids, req->pos_ids + req->pos_ids_len);
        run->pos_prefix_drop = req->pos_prefix_drop;
        if (use_cfg) {
            run->neg_ids.assign(req->neg_ids, req->neg_ids + req->neg_ids_len);
            run->neg_prefix_drop = req->neg_prefix_drop;
        }
        run->sigmas.assign(req->sigmas, req->sigmas + static_cast<size_t>(req->steps) + 1);
        if (req->sampler_kind == 1) {
            run->er_sde3_coeffs.reserve(static_cast<size_t>(req->steps));
            for (size_t i = 0; i < static_cast<size_t>(req->steps); ++i) {
                const auto& c = req->er_sde3_coeffs[i];
                run->er_sde3_coeffs.push_back(ErSde3StepCoeffs{
                    .x_scale = c.x_scale,
                    .d0_scale = c.d0_scale,
                    .d1_scale = c.d1_scale,
                    .d2_scale = c.d2_scale,
                    .noise_scale = c.noise_scale,
                });
            }
        }
        run->loras.reserve(req->loras_len);
        for (size_t i = 0; i < req->loras_len; ++i) {
            if (!req->loras[i].path || !req->loras[i].path[0]) {
                write_error(error, error_cap, "Null Krea 2 LoRA path");
                return -1;
            }
            if (!std::isfinite(req->loras[i].scale)) {
                write_error(error, error_cap, "Non-finite Krea 2 LoRA scale");
                return -1;
            }
            run->loras.emplace_back(vf::StagedCheckpointFiles(req->loras[i].path), req->loras[i].scale);
        }
        run->width = req->width;
        run->height = req->height;
        run->steps = req->steps;
        run->sampler_kind = req->sampler_kind;
        run->krea_guidance_scale = req->krea_guidance_scale;
        run->seed = req->seed;
        run->use_cfg = use_cfg;

        *out_run = run.release();
        return 0;
    } catch (const std::exception& ex) {
        write_error(error, error_cap, ex.what());
        return -1;
    } catch (...) {
        write_error(error, error_cap, "Unknown Krea 2 C++ exception");
        return -1;
    }
}

extern "C" int vf_krea2_run_step(VfKrea2Run* run,
                                 VfKrea2RunStep* out_step,
                                 VfKrea2Receipt* out_receipt,
                                 char* error,
                                 size_t error_cap) noexcept {
    using namespace vf;
    using namespace vf::krea2;
    try {
        if (!run) {
            write_error(error, error_cap, "Null Krea 2 run handle");
            return -1;
        }
        if (run->failed) {
            write_error(error, error_cap, "Krea 2 run already failed");
            return -1;
        }

        vf::set_default_device(mx::Device::gpu);
        if (!run->started) {
            run->t_total_start = std::chrono::steady_clock::now();
            run->started = true;
        }

        VfKrea2RunStep step_out{};
        switch (run->next_stage) {
            case VF_KREA2_STAGE_ENCODE_TEXT: {
                if (!run->te_encoder) {
                    if (run->dump) {
                        std::vector<int32_t> pos_i32(run->pos_ids.size());
                        for (size_t i = 0; i < run->pos_ids.size(); ++i) {
                            pos_i32[i] = static_cast<int32_t>(run->pos_ids[i]);
                        }
                        run->stage_dump.emplace(
                            "token_ids",
                            Array(pos_i32.data(), {static_cast<int>(run->pos_ids.size())}, mx::int32));
                    }
                    run->te_start = std::chrono::steady_clock::now();
                    const auto& path = run->text_encoder.check();
                    const auto qcfg = krea2_qwen3vl_config(path);
                    std::vector<vf::image_text::Qwen3EncodeRequest> reqs;
                    reqs.push_back(vf::image_text::Qwen3EncodeRequest{
                        .token_ids = run->pos_ids,
                        .positions = std::nullopt,
                    });
                    if (run->use_cfg) {
                        reqs.push_back(vf::image_text::Qwen3EncodeRequest{
                            .token_ids = run->neg_ids,
                            .positions = std::nullopt,
                        });
                    }
                    run->te_encoder = std::make_unique<vf::image_text::Qwen3BatchEncoder>(
                        path, reqs, kKrea2TapIndices, qcfg);
                    run->receipt.text_layers = run->te_encoder->num_layers();
                }

                const bool te_done = run->te_encoder->step(kEncodeTextLayersPerTick);
                const uint32_t total_text_layers =
                    static_cast<uint32_t>(run->te_encoder->num_layers());

                if (!te_done) {
                    step_out = VfKrea2RunStep{
                        .stage = VF_KREA2_STAGE_ENCODE_TEXT,
                        .step_index = static_cast<uint32_t>(run->te_encoder->next_layer()),
                        .total_steps = total_text_layers,
                        .done = false,
                    };
                    break;
                }

                run->receipt.quantized_text_layers = run->te_encoder->stats().quantized_layers;
                auto batch_taps = run->te_encoder->take_results();
                auto compact_taps = [&](size_t req_idx, size_t total_rows, size_t drop) {
                    std::vector<Array> taps;
                    taps.reserve(kKrea2TapIndices.size());
                    const int rows = static_cast<int>(total_rows);
                    const int d_drop = static_cast<int>(drop);
                    for (size_t ti = 0; ti < kKrea2TapIndices.size(); ++ti) {
                        const auto& t = batch_taps[req_idx][ti];
                        taps.push_back(mx::slice(t, {d_drop, 0}, {rows, t.shape(1)}));
                    }
                    return mx::stack(taps, 1);
                };

                run->pos_vlm_taps.emplace(
                    compact_taps(0, run->pos_ids.size(), run->pos_prefix_drop));
                if (run->use_cfg) {
                    run->neg_vlm_taps.emplace(
                        compact_taps(1, run->neg_ids.size(), run->neg_prefix_drop));
                    mx::eval(*run->pos_vlm_taps, *run->neg_vlm_taps);
                } else {
                    mx::eval(*run->pos_vlm_taps);
                }
                run->text_encoder.check();
                run->te_encoder.reset();
                vf::sync_current_thread_streams();
                mx::clear_cache();
                run->receipt.encode_seconds = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - run->te_start).count();
                if (run->dump) {
                    run->stage_dump.emplace("vlm_taps", mx::astype(*run->pos_vlm_taps, mx::float32));
                }

                run->next_stage = VF_KREA2_STAGE_PREPARE_DIT;
                step_out = VfKrea2RunStep{
                    .stage = VF_KREA2_STAGE_ENCODE_TEXT,
                    .step_index = total_text_layers,
                    .total_steps = total_text_layers,
                    .done = false,
                };
                break;
            }

            case VF_KREA2_STAGE_PREPARE_DIT: {
                // Stage 2a: Load DiT headers + LoRA, hoist TextFusion, timestep mods, and RoPE
                const auto t_prep_start = std::chrono::steady_clock::now();
                const int lat_h = static_cast<int>(run->height / 8);
                const int lat_w = static_cast<int>(run->width / 8);
                const char* noise_cstr = run->noise_path.empty() ? nullptr : run->noise_path.c_str();
                run->latents.emplace(load_initial_noise(noise_cstr, run->seed, 16, lat_h, lat_w));
                mx::eval(*run->latents);
                if (run->dump) {
                    run->stage_dump.emplace("initial_noise", *run->latents);
                }

                run->dcfg = DitConfig{};
                run->dit_weights.emplace(load_krea2_dit_weights(run->transformer.check(), run->dcfg));
                run->receipt.dit_layers = run->dcfg.num_layers;
                run->receipt.quantized_dit_layers =
                    count_quantized_dit_layers(*run->dit_weights, run->dcfg.num_layers);

                run->bypasses.clear();
                run->deferred_dense_loras.clear();
                for (const auto& [lora, lora_scale] : run->loras) {
                    apply_lora_file(*run->dit_weights, lora.check(), lora_scale,
                                    &run->bypasses, &run->deferred_dense_loras);
                    lora.check();
                }

                run->pos_txt.emplace(run_text_fusion_and_txt_in(
                    *run->dit_weights, *run->pos_vlm_taps, run->dcfg, &run->bypasses));
                if (run->use_cfg) {
                    run->neg_txt.emplace(run_text_fusion_and_txt_in(
                        *run->dit_weights, *run->neg_vlm_taps, run->dcfg, &run->bypasses));
                    mx::eval(*run->pos_txt, *run->neg_txt);
                } else {
                    mx::eval(*run->pos_txt);
                }
                run->pos_vlm_taps.reset();
                run->neg_vlm_taps.reset();
                unload_text_fusion(*run->dit_weights, &run->bypasses);

                if (run->dump) {
                    run->stage_dump.emplace("txtfusion_out", mx::astype(*run->pos_txt, mx::float32));
                }

                // Every step's timestep modulation depends only on its sigma, so compute all of
                // them now and drop the timestep MLP before the blocks load.
                run->timestep_mods.clear();
                run->timestep_mods.reserve(run->steps);
                std::vector<Array> step_mods;
                for (uint32_t k = 0; k < run->steps; ++k) {
                    run->timestep_mods.push_back(compute_timestep_mod(
                        *run->dit_weights, run->sigmas[k], run->dcfg, &run->bypasses));
                    step_mods.push_back(run->timestep_mods.back().temb);
                    step_mods.push_back(run->timestep_mods.back().temb_mod);
                }
                mx::eval(step_mods);
                unload_timestep_mlp(*run->dit_weights, &run->bypasses);

                std::vector<Array> static_modulations;
                for (auto& [name, value] : run->dit_weights->tensors) {
                    if ((ends_with(name, ".mod.lin") || name == "last.modulation.lin") &&
                        value.dtype() != mx::float32) {
                        value = mx::astype(value, mx::float32);
                        static_modulations.push_back(value);
                    }
                }
                mx::eval(static_modulations);

                run->rope.emplace(build_3d_interleaved_rope(
                    lat_h / run->dcfg.patch_h, lat_w / run->dcfg.patch_w, run->dcfg));
                mx::eval(run->rope->cos, run->rope->sin);

                const int txt_rows = std::max(run->pos_txt->shape(0), run->neg_txt ? run->neg_txt->shape(0) : 0);
                const int seq_rows = txt_rows + run->rope->cos.shape(0);
                const int resident = resolve_resident_layers(
                    *run->dit_weights, run->dcfg, dit_activation_bytes(seq_rows, run->dcfg),
                    &run->deferred_dense_loras, &run->bypasses);
                run->resident_dit_layers = resident;
                run->next_warm_dit_layer = 0;
                run->receipt.resident_dit_layers = resident;
                run->dit_stream.reset();
                if (resident < run->dcfg.num_layers) {
                    run->dit_stream.emplace(split_streamed_layers_defer_resident(
                        *run->dit_weights, run->dcfg, resident, &run->deferred_dense_loras));
                } else if (!run->deferred_dense_loras.empty()) {
                    (void)split_streamed_layers_defer_resident(
                        *run->dit_weights, run->dcfg, resident, &run->deferred_dense_loras);
                }
                hoist_resident_last_mod_norm(*run->dit_weights, run->dcfg);
                if (finalize_nvfp4_weights_matching(*run->dit_weights, "blocks.", /*invert_filter=*/true) > 0) {
                    mx::synchronize();
                    mx::clear_cache();
                }
                run->transformer.check();
                for (const auto& [lora, scale] : run->loras) {
                    lora.check();
                }
                run->prev_d1.reset();
                run->prev_d2.reset();
                run->next_denoise_step = 0;
                run->next_stage = resident > 0 ? VF_KREA2_STAGE_WARM_RESIDENT_DIT
                                               : VF_KREA2_STAGE_DENOISE_STEP;
                run->receipt.denoise_seconds += std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t_prep_start).count();
                step_out = VfKrea2RunStep{
                    .stage = VF_KREA2_STAGE_PREPARE_DIT,
                    .step_index = 0,
                    .total_steps = static_cast<uint32_t>(resident),
                    .done = false,
                };
                break;
            }

            case VF_KREA2_STAGE_WARM_RESIDENT_DIT: {
                const auto t_warm_start = std::chrono::steady_clock::now();
                const int layer_idx = run->next_warm_dit_layer;
                if (layer_idx < run->resident_dit_layers) {
                    warm_resident_dit_layer_weights(
                        *run->dit_weights, run->dcfg, layer_idx, run->deferred_dense_loras);
                    run->next_warm_dit_layer = layer_idx + 1;
                }
                if (run->next_warm_dit_layer >= run->resident_dit_layers) {
                    run->deferred_dense_loras.clear();
                    run->transformer.check();
                    for (const auto& [lora, scale] : run->loras) {
                        lora.check();
                    }
                    run->next_stage = VF_KREA2_STAGE_DENOISE_STEP;
                }
                run->receipt.denoise_seconds += std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t_warm_start).count();
                step_out = VfKrea2RunStep{
                    .stage = VF_KREA2_STAGE_WARM_RESIDENT_DIT,
                    .step_index = static_cast<uint32_t>(run->next_warm_dit_layer),
                    .total_steps = static_cast<uint32_t>(run->resident_dit_layers),
                    .done = false,
                };
                break;
            }

            case VF_KREA2_STAGE_DENOISE_STEP: {
                // Stage 2b: One denoising step k (0..N-1), preserving per-step mx::eval boundary.
                const auto t_step_start = std::chrono::steady_clock::now();
                const size_t k = static_cast<size_t>(run->next_denoise_step);
                const float sigma = run->sigmas[k];
                const float sigma_next = run->sigmas[k + 1];
                Array vel(0.0f);
                const auto& tm = run->timestep_mods[k];
                const DitLayerStream* stream = run->dit_stream ? &*run->dit_stream : nullptr;
                if (run->use_cfg) {
                    auto [v_cond, v_uncond] = dit_forward_pair(
                        *run->dit_weights, *run->latents, *run->pos_txt, *run->neg_txt,
                        *run->rope, tm, run->dcfg, &run->bypasses, stream);
                    vel = v_cond + Array(run->krea_guidance_scale, mx::float32) * (v_cond - v_uncond);
                } else {
                    vel = dit_forward_with_mod(
                        *run->dit_weights, *run->latents, *run->pos_txt,
                        *run->rope, tm, run->dcfg, &run->bypasses, stream);
                }

                if (run->sampler_kind == 1) {
                    const auto& coeffs = run->er_sde3_coeffs[k];
                    const Array d0 = *run->latents - Array(sigma, mx::float32) * vel;
                    std::optional<Array> step_noise;
                    if (coeffs.noise_scale > 0.0f) {
                        uint64_t z_seed = run->seed ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(k + 1));
                        z_seed = (z_seed ^ (z_seed >> 30)) * 0xbf58476d1ce4e5b9ULL;
                        z_seed = (z_seed ^ (z_seed >> 27)) * 0x94d049bb133111ebULL;
                        z_seed ^= (z_seed >> 31);
                        step_noise.emplace(
                            mx::random::normal(run->latents->shape(), mx::float32, mx::random::key(z_seed)));
                    }
                    *run->latents = er_sde3_step(*run->latents, d0, run->prev_d1, run->prev_d2, coeffs, step_noise);
                    mx::eval(vel, d0, *run->latents);
                    run->prev_d2 = std::move(run->prev_d1);
                    run->prev_d1 = d0;
                } else {
                    *run->latents = euler_step(*run->latents, vel, sigma, sigma_next);
                    mx::eval(vel, *run->latents);
                }
                if (k == 0) {
                    run->transformer.check();
                    for (const auto& [lora, scale] : run->loras) {
                        lora.check();
                    }
                }
                if (run->dump && k == 0) {
                    run->stage_dump.emplace("step_0_velocity", vel);
                }

                run->next_denoise_step = static_cast<uint32_t>(k + 1);
                if (run->next_denoise_step == run->steps) {
                    const auto lat_finite = mx::all(mx::isfinite(*run->latents));
                    mx::eval(lat_finite);
                    if (!lat_finite.item<bool>()) {
                        throw std::runtime_error("Krea 2 DiT produced non-finite latent values");
                    }
                    vf::krea2::clear_krea2_resident_mod_norm_cache();
                    run->dit_weights.reset();
                    run->dit_stream.reset();
                    run->timestep_mods.clear();
                    run->bypasses.clear();
                    run->pos_txt.reset();
                    run->neg_txt.reset();
                    run->rope.reset();
                    run->prev_d1.reset();
                    run->prev_d2.reset();
                    vf::sync_current_thread_streams();
                    mx::clear_cache();
                    if (run->dump) {
                        run->stage_dump.emplace("final_latent", *run->latents);
                    }
                    run->next_stage = VF_KREA2_STAGE_DECODE_VAE;
                }
                run->receipt.denoise_seconds += std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t_step_start).count();

                step_out = VfKrea2RunStep{
                    .stage = VF_KREA2_STAGE_DENOISE_STEP,
                    .step_index = static_cast<uint32_t>(k),
                    .total_steps = run->steps,
                    .done = false,
                };
                break;
            }

            case VF_KREA2_STAGE_DECODE_VAE: {
                // Stage 3: z16 QwenImage VAE -> host RGB8 (and optional PNG) -> unload + stream sync + clear_cache
                const auto t_dec_start = std::chrono::steady_clock::now();
                {
                    const auto& path = run->vae.check();
                    const auto vcfg = build_krea2_vae_config(path, run->width, run->height);
                    auto vae = vf::image_vae16::load_qwen16_vae(path, vcfg);
                    const auto decoded_nchw = vf::image_vae16::decode_qwen16_latent(vae, *run->latents);
                    const auto x32 = decoded_nchw.dtype() == mx::float32
                                         ? decoded_nchw
                                         : mx::astype(decoded_nchw, mx::float32);
                    const auto rgb_hwc_raw = (mx::transpose(mx::squeeze(x32, 0), {1, 2, 0}) + 1.0f) * 0.5f;
                    const auto finite_ok = mx::all(mx::isfinite(rgb_hwc_raw));
                    const auto rgb_hwc = mx::clip(rgb_hwc_raw, Array(0.0f), Array(1.0f));
                    const auto rgb8 = mx::contiguous(mx::astype(rgb_hwc * 255.0f + 0.5f, mx::uint8));
                    if (run->dump) {
                        mx::eval(finite_ok, rgb_hwc, rgb8);
                    } else {
                        mx::eval(finite_ok, rgb8);
                    }
                    run->vae.check();
                    if (!finite_ok.item<bool>()) {
                        throw std::runtime_error("Krea 2 VAE decoded non-finite RGB values");
                    }
                    const size_t expected_bytes =
                        static_cast<size_t>(run->height) * static_cast<size_t>(run->width) * 3;
                    if (rgb8.ndim() != 3 ||
                        rgb8.shape(0) != static_cast<int>(run->height) ||
                        rgb8.shape(1) != static_cast<int>(run->width) ||
                        rgb8.shape(2) != 3 ||
                        rgb8.size() != expected_bytes) {
                        throw std::runtime_error("Krea 2 VAE decoded unexpected RGB8 shape");
                    }
                    run->rgb8_host.resize(expected_bytes);
                    std::memcpy(run->rgb8_host.data(), rgb8.data<uint8_t>(), expected_bytes);
                    run->rgb8_ready = true;
                    if (run->dump) {
                        run->stage_dump.emplace("vae_rgb", rgb_hwc);
                    }
                }
                run->latents.reset();
                if (run->dump) {
                    const std::filesystem::path dump_dir(run->dump_stages_dir);
                    std::filesystem::create_directories(dump_dir);
                    mx::save_safetensors((dump_dir / "krea2_stages.safetensors").string(), run->stage_dump);
                    run->stage_dump.clear();
                }
                vf::sync_current_thread_streams();
                mx::clear_cache();

                if (!run->output.empty()) {
                    vf::write_png_rgb8(
                        run->output,
                        vf::Rgb8ImageView{
                            .data = run->rgb8_host.data(),
                            .width = static_cast<int>(run->width),
                            .height = static_cast<int>(run->height),
                        });
                }
                run->receipt.decode_seconds = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t_dec_start).count();
                run->receipt.total_seconds = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - run->t_total_start).count();
                run->next_stage = VF_KREA2_STAGE_DONE;
                step_out = VfKrea2RunStep{
                    .stage = VF_KREA2_STAGE_DECODE_VAE,
                    .step_index = run->steps,
                    .total_steps = run->steps,
                    .done = true,
                };
                break;
            }

            case VF_KREA2_STAGE_DONE: {
                step_out = VfKrea2RunStep{
                    .stage = VF_KREA2_STAGE_DONE,
                    .step_index = run->steps,
                    .total_steps = run->steps,
                    .done = true,
                };
                break;
            }
        }

        if (out_step) {
            *out_step = step_out;
        }
        if (out_receipt) {
            *out_receipt = run->receipt;
        }
        return 0;
    } catch (const std::exception& ex) {
        if (run) {
            run->failed = true;
            run->release_gpu_state();
        }
        write_error(error, error_cap, ex.what());
        return -1;
    } catch (...) {
        if (run) {
            run->failed = true;
            run->release_gpu_state();
        }
        write_error(error, error_cap, "Unknown Krea 2 C++ exception");
        return -1;
    }
}

extern "C" int vf_krea2_run_warm_dit_layer(VfKrea2Run* run,
                                           uint32_t layer_index,
                                           const VfKrea2HostTensor* tensors,
                                           size_t tensors_len,
                                           VfKrea2RunStep* out_step,
                                           VfKrea2Receipt* out_receipt,
                                           char* error,
                                           size_t error_cap) noexcept {
    using namespace vf;
    using namespace vf::krea2;
    try {
        if (!run) {
            write_error(error, error_cap, "Null Krea 2 run handle");
            return -1;
        }
        if (run->failed) {
            write_error(error, error_cap, "Krea 2 run already failed");
            return -1;
        }
        if (run->next_stage != VF_KREA2_STAGE_WARM_RESIDENT_DIT || !run->dit_weights.has_value()) {
            write_error(error, error_cap, "Krea 2 run is not in WarmResidentDit stage");
            return -1;
        }
        if (static_cast<int>(layer_index) != run->next_warm_dit_layer ||
            run->next_warm_dit_layer >= run->resident_dit_layers) {
            write_error(error, error_cap, "Krea 2 WarmResidentDit layer index out of order");
            return -1;
        }
        if (tensors_len > 0 && !tensors) {
            write_error(error, error_cap, "Null Krea 2 host tensor array");
            return -1;
        }

        vf::set_default_device(mx::Device::gpu);
        const auto t_warm_start = std::chrono::steady_clock::now();
        if (tensors_len > 0) {
            inject_host_tensors_for_resident_layer(
                *run->dit_weights, static_cast<int>(layer_index), tensors, tensors_len);
        }
        warm_resident_dit_layer_weights(
            *run->dit_weights, run->dcfg, static_cast<int>(layer_index), run->deferred_dense_loras);
        run->next_warm_dit_layer = static_cast<int>(layer_index) + 1;
        if (run->next_warm_dit_layer >= run->resident_dit_layers) {
            run->deferred_dense_loras.clear();
            run->transformer.check();
            for (const auto& [lora, scale] : run->loras) {
                lora.check();
            }
            run->next_stage = VF_KREA2_STAGE_DENOISE_STEP;
        }
        run->receipt.denoise_seconds += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_warm_start).count();

        if (out_step) {
            *out_step = VfKrea2RunStep{
                .stage = VF_KREA2_STAGE_WARM_RESIDENT_DIT,
                .step_index = static_cast<uint32_t>(run->next_warm_dit_layer),
                .total_steps = static_cast<uint32_t>(run->resident_dit_layers),
                .done = false,
            };
        }
        if (out_receipt) {
            *out_receipt = run->receipt;
        }
        return 0;
    } catch (const std::exception& ex) {
        if (run) {
            run->failed = true;
            run->release_gpu_state();
        }
        write_error(error, error_cap, ex.what());
        return -1;
    } catch (...) {
        if (run) {
            run->failed = true;
            run->release_gpu_state();
        }
        write_error(error, error_cap, "Unknown Krea 2 C++ exception");
        return -1;
    }
}

extern "C" int vf_krea2_run_resident_layers_materialized(const VfKrea2Run* run,
                                                         int32_t* out_materialized,
                                                         int32_t* out_resident) noexcept {
    if (!run || !out_materialized || !out_resident) {
        return -1;
    }
    *out_resident = static_cast<int32_t>(run->resident_dit_layers);
    if (!run->dit_weights.has_value()) {
        *out_materialized = 0;
        return 0;
    }
    *out_materialized = static_cast<int32_t>(
        vf::krea2::count_materialized_resident_layers(*run->dit_weights, run->resident_dit_layers));
    return 0;
}

extern "C" int vf_krea2_run_take_rgb8(VfKrea2Run* run,
                                      uint8_t* dst,
                                      size_t dst_cap,
                                      size_t* out_len,
                                      uint32_t* out_width,
                                      uint32_t* out_height,
                                      VfKrea2RunStep* out_step,
                                      char* error,
                                      size_t error_cap) noexcept {
    using namespace vf::krea2;
    try {
        if (!run) {
            write_error(error, error_cap, "Null Krea 2 run handle");
            return -1;
        }
        if (run->failed) {
            write_error(error, error_cap, "Cannot read RGB8 from a failed Krea 2 run");
            return -1;
        }
        if (run->next_stage != VF_KREA2_STAGE_DONE || !run->rgb8_ready) {
            write_error(error, error_cap, "Krea 2 run has not finished decoding RGB8");
            return -1;
        }
        if (run->rgb8_taken) {
            write_error(error, error_cap, "Krea 2 RGB8 buffer was already taken");
            return -1;
        }
        const size_t n = run->rgb8_host.size();
        if (out_len) *out_len = n;
        if (out_width) *out_width = run->width;
        if (out_height) *out_height = run->height;
        if (out_step) {
            *out_step = VfKrea2RunStep{
                .stage = VF_KREA2_STAGE_DONE,
                .step_index = run->steps,
                .total_steps = run->steps,
                .done = true,
            };
        }
        if (!dst) {
            return 0;
        }
        if (dst_cap < n) {
            write_error(error, error_cap, "Krea 2 RGB8 destination buffer is too small");
            return -1;
        }
        if (n > 0) {
            std::memcpy(dst, run->rgb8_host.data(), n);
        }
        run->rgb8_host.clear();
        run->rgb8_host.shrink_to_fit();
        run->rgb8_taken = true;
        return 0;
    } catch (const std::exception& ex) {
        write_error(error, error_cap, ex.what());
        return -1;
    } catch (...) {
        write_error(error, error_cap, "Unknown Krea 2 C++ exception");
        return -1;
    }
}

extern "C" void vf_krea2_run_free(VfKrea2Run* run) noexcept {
    delete run;
}

extern "C" int vf_krea2_generate(const VfKrea2Request* req,
                                 VfKrea2Receipt* receipt,
                                 char* error,
                                 size_t error_cap) noexcept {
    using namespace vf::krea2;
    if (!req || !receipt) {
        write_error(error, error_cap, "Null Krea 2 request or receipt pointer");
        return -1;
    }
    *receipt = VfKrea2Receipt{};
    if (!req->output || !req->output[0]) {
        write_error(error, error_cap, "Krea 2 requires text_encoder, transformer, vae, and output paths");
        return -1;
    }
    VfKrea2Run* raw_run = nullptr;
    if (vf_krea2_run_new(req, &raw_run, error, error_cap) != 0) {
        return -1;
    }
    std::unique_ptr<VfKrea2Run, decltype(&vf_krea2_run_free)> run(raw_run, &vf_krea2_run_free);
    VfKrea2RunStep step{};
    while (!step.done) {
        if (vf_krea2_run_step(run.get(), &step, receipt, error, error_cap) != 0) {
            return -1;
        }
    }
    return 0;
}
