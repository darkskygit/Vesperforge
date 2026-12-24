// Shared Qwen3 language-tower encoder for image pipelines.
// Numerical reference: huggingface/diffusers (Apache-2.0) and
// Hugging Face Transformers Qwen3 and Qwen3-VL backbones (Apache-2.0).

#include "image_text_encoder.hpp"
#include "image_projection.hpp"
#include "metal_kernel.hpp"
#include "stream_sync.hpp"

#include <mlx/primitives.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace vf::image_text {
namespace {

thread_local uint64_t g_image_text_pipe_steps = 0;
std::atomic<uint64_t> g_qk_norm_mrope_pack_hits{0};

// Set VESPERFORGE_IMAGE_TEXT_FUSED=0 to disable the fused Qwen3 Q/K RMSNorm,
// M-RoPE, and head-major pack Metal kernel for A/B runs.
bool image_text_fused_enabled() {
    const char* value = std::getenv("VESPERFORGE_IMAGE_TEXT_FUSED");
    return !(value && value[0] == '0' && value[1] == '\0');
}

bool is_known_row_contiguous(const Array& a, int depth = 0) {
    if (depth > 16) {
        return false;
    }
    if (a.status() != Array::Status::unscheduled) {
        return a.flags().row_contiguous;
    }
    if (!a.has_primitive()) {
        return false;
    }
    const std::string_view op = a.primitive().name();
    if (op == "Reshape" || op == "Squeeze" || op == "ExpandDims" || op == "AsType" ||
        op == "Copy" || op == "Abs" || op == "Sqrt" || op == "Cos" || op == "Sin") {
        return a.inputs().size() == 1 && is_known_row_contiguous(a.inputs()[0], depth + 1);
    }
    if (op.starts_with("Compiled")) {
        if (a.inputs().empty()) {
            return false;
        }
        for (const auto& in : a.inputs()) {
            if (in.size() == 1) {
                continue;
            }
            if (!is_known_row_contiguous(in, depth + 1)) {
                return false;
            }
        }
        return true;
    }
    if (op == "Add" || op == "Subtract" || op == "Multiply" || op == "Divide" ||
        op == "Maximum" || op == "Minimum") {
        if (a.inputs().empty()) {
            return false;
        }
        for (const auto& raw_in : a.inputs()) {
            const Array& in = (raw_in.status() == Array::Status::unscheduled &&
                               raw_in.has_primitive() &&
                               std::string_view(raw_in.primitive().name()) == "Broadcast" &&
                               raw_in.inputs().size() == 1)
                                  ? raw_in.inputs()[0]
                                  : raw_in;
            if (in.size() == 1) {
                continue;
            }
            if (in.shape() == a.shape()) {
                if (!is_known_row_contiguous(in, depth + 1)) {
                    return false;
                }
            } else if (a.ndim() >= 1 && in.size() == static_cast<size_t>(a.shape(-1)) &&
                       in.shape(-1) == a.shape(-1)) {
                if (!is_known_row_contiguous(in, depth + 1)) {
                    return false;
                }
            } else {
                return false;
            }
        }
        return true;
    }
    return op == "Matmul" || op == "QuantizedMatmul" || op == "GatherQMM" ||
           op == "CustomKernel" || op == "Concatenate" || op == "Load" ||
           op == "AddMM" || op == "Full" || op == "RandomBits" || op == "Gather" ||
           op == "RMSNorm";
}

inline constexpr auto kQkNormMropePackSrc = R"metal(
    #pragma clang fp contract(off)
    const size_t head = size_t(threadgroup_position_in_grid.x);
    const size_t row = size_t(threadgroup_position_in_grid.y);
    const uint lane = thread_index_in_simdgroup;
    const size_t d4 = size_t(dim) >> 2;
    const size_t half4 = d4 >> 1;
    const size_t in_base4 = (row * size_t(heads) + head) * d4;
    const device packed_vec<T, 4>* x4 = (const device packed_vec<T, 4>*)x + in_base4;
    const device packed_vec<T, 4>* nw4 = (const device packed_vec<T, 4>*)norm_w;

    float4 xv = float4(0.0f);
    float sq = 0.0f;
    if (size_t(lane) < d4) {
        xv = float4(vec<T, 4>(x4[lane]));
        sq = metal::fma(xv.x, xv.x, sq);
        sq = metal::fma(xv.y, xv.y, sq);
        sq = metal::fma(xv.z, xv.z, sq);
        sq = metal::fma(xv.w, xv.w, sq);
    }
    const float sum = simd_sum(sq);
    const float inv_rms = metal::precise::rsqrt(sum / float(dim) + eps);

    alignas(16) threadgroup packed_vec<T, 4> smem4[32];
    if (size_t(lane) < d4) {
        const vec<T, 4> nw = vec<T, 4>(nw4[lane]);
        smem4[lane] = packed_vec<T, 4>(nw * vec<T, 4>(xv * inv_rms));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (size_t(lane) < half4) {
        const size_t cs_base4 = row * half4;
        const device packed_float4* c4 = (const device packed_float4*)cosine + cs_base4;
        const device packed_float4* s4 = (const device packed_float4*)sine + cs_base4;
        const float4 x1 = float4(vec<T, 4>(smem4[lane]));
        const float4 x2 = float4(vec<T, 4>(smem4[lane + half4]));
        const float4 cv = float4(c4[lane]);
        const float4 sv = float4(s4[lane]);
        const size_t out_base4 = (head * size_t(rows) + row) * d4;
        device packed_vec<T, 4>* o4 = (device packed_vec<T, 4>*)out + out_base4;
        o4[lane] = packed_vec<T, 4>(vec<T, 4>(x1 * cv - x2 * sv));
        o4[lane + half4] = packed_vec<T, 4>(vec<T, 4>(x2 * cv + x1 * sv));
    }
)metal";

// Set VESPERFORGE_IMAGE_TEXT_PIPE=0 to disable 1-lag pipelined GPU evaluation
// across Qwen3 text encoder layers and fall back to per-layer synchronous eval.
bool image_text_pipe_enabled() {
    if (mx::default_device() != mx::Device::gpu) {
        return false;
    }
    const char* value = std::getenv("VESPERFORGE_IMAGE_TEXT_PIPE");
    return !(value && std::string_view(value) == "0");
}

void pipe_layer_step(std::optional<Array>& prev_root, const Array& cur) {
    vf::async_eval(cur);
    ++g_image_text_pipe_steps;
    if (prev_root.has_value()) {
        mx::eval(*prev_root);
    }
    prev_root = cur;
}

Array silu(const Array& x) {
    return x * mx::sigmoid(x);
}

struct MropeTrig {
    Array cosine;
    Array sine;
};

MropeTrig compute_interleaved_mrope_trig(const Array& positions, int dim,
                                         std::array<int, 3> mrope_section, float rope_theta) {
    const int half = dim / 2;
    if (dim % 2 != 0 || mrope_section[0] + mrope_section[1] + mrope_section[2] != half) {
        throw std::runtime_error("mrope_section must sum to head_dim / 2");
    }
    const auto axes = build_interleaved_mrope_axes(mrope_section);
    std::vector<float> inv_freq_host(static_cast<size_t>(half));
    for (int k = 0; k < half; ++k) {
        const double exponent = static_cast<double>(2 * k) / static_cast<double>(dim);
        inv_freq_host[static_cast<size_t>(k)] = static_cast<float>(
            1.0 / std::pow(static_cast<double>(rope_theta), exponent));
    }
    const Array inv_freq(inv_freq_host.data(), {half}, mx::float32);
    if (positions.ndim() != 2 || positions.shape(1) != 3) {
        throw std::runtime_error("positions must have shape [rows, 3]");
    }
    const int rows = positions.shape(0);
    const bool flat_index_fits =
        rows > 0 && positions.size() <= static_cast<size_t>(std::numeric_limits<int32_t>::max());
    const auto pos_selected = mx::astype(
        flat_index_fits
            ? mx::take(mx::reshape(positions, {-1}),
                       mx::expand_dims(mx::arange(rows, mx::int32) * 3, 1) + axes, 0)
            : mx::take(positions, axes, 1),
        mx::float32);
    const auto angles = mx::expand_dims(pos_selected * inv_freq, 1);
    return {mx::cos(angles), mx::sin(angles)};
}

Array apply_mrope_trig(const Array& x, const Array& cosine, const Array& sine) {
    const int rows = x.shape(0);
    const int heads = x.shape(1);
    const int dim = x.shape(2);
    const int half = dim / 2;
    const auto x1_raw = mx::slice(x, {0, 0, 0}, {rows, heads, half});
    const auto x2_raw = mx::slice(x, {0, 0, half}, {rows, heads, dim});
    if (mx::default_device() != mx::Device::gpu) {
        const auto x1 = mx::astype(x1_raw, mx::float32);
        const auto x2 = mx::astype(x2_raw, mx::float32);
        const auto rot1 = mx::astype(x1 * cosine - x2 * sine, x.dtype());
        const auto rot2 = mx::astype(x2 * cosine + x1 * sine, x.dtype());
        return mx::concatenate({rot1, rot2}, -1);
    }
    static const auto compiled = mx::compile([](const std::vector<Array>& input) {
        const auto dt = input[0].dtype();
        const auto x1 = mx::astype(input[0], mx::float32);
        const auto x2 = mx::astype(input[1], mx::float32);
        const auto& c = input[2];
        const auto& s = input[3];
        return std::vector{mx::astype(x1 * c - x2 * s, dt), mx::astype(x2 * c + x1 * s, dt)};
    }, true);
    auto rots = compiled({x1_raw, x2_raw, cosine, sine});
    return mx::concatenate({rots[0], rots[1]}, -1);
}

std::string detect_language_prefix(const Weights& w) {
    for (const char* candidate :
         {"model.language_model.", "language_model.model.", "language_model.", "model.", ""}) {
        if (w.has(std::string(candidate) + "embed_tokens.weight")) {
            return candidate;
        }
    }
    throw std::runtime_error("Qwen3 checkpoint lacks embed_tokens.weight");
}

std::string_view strip_language_prefix(std::string_view name) {
    for (std::string_view prefix :
         {"model.language_model.", "language_model.model.", "language_model.", "model."}) {
        if (name.starts_with(prefix)) {
            return name.substr(prefix.size());
        }
    }
    return name;
}

bool parse_layer_index(std::string_view tail, int& index_out) {
    constexpr std::string_view kLayers = "layers.";
    if (!tail.starts_with(kLayers)) {
        return false;
    }
    const auto rest = tail.substr(kLayers.size());
    const auto dot = rest.find('.');
    if (dot == std::string_view::npos || dot == 0) {
        return false;
    }
    int value = 0;
    for (size_t i = 0; i < dot; ++i) {
        const char c = rest[i];
        if (c < '0' || c > '9') {
            return false;
        }
        value = value * 10 + (c - '0');
    }
    index_out = value;
    return true;
}

std::vector<std::filesystem::path> select_safetensors_shards(const std::filesystem::path& path,
                                                             int keep_layers,
                                                             bool keep_final_norm) {
    if (std::filesystem::is_regular_file(path)) {
        return {path};
    }
    if (!std::filesystem::is_directory(path)) {
        throw std::runtime_error("Qwen3 path does not exist: " + path.string());
    }

    // If a Hugging Face index file exists, open only shards that hold kept tensors.
    const auto index_path = path / "model.safetensors.index.json";
    if (std::filesystem::is_regular_file(index_path)) {
        std::ifstream in(index_path);
        std::ostringstream ss;
        ss << in.rdbuf();
        const std::string text = ss.str();
        const auto map_pos = text.find("\"weight_map\"");
        if (map_pos != std::string::npos) {
            const auto brace_start = text.find('{', map_pos);
            const auto brace_end = text.find('}', brace_start);
            if (brace_start != std::string::npos && brace_end != std::string::npos) {
                std::set<std::string> shards;
                size_t cursor = brace_start + 1;
                while (cursor < brace_end) {
                    const auto k1 = text.find('"', cursor);
                    if (k1 == std::string::npos || k1 >= brace_end) break;
                    const auto k2 = text.find('"', k1 + 1);
                    if (k2 == std::string::npos || k2 >= brace_end) break;
                    const auto v1 = text.find('"', k2 + 1);
                    if (v1 == std::string::npos || v1 >= brace_end) break;
                    const auto v2 = text.find('"', v1 + 1);
                    if (v2 == std::string::npos || v2 >= brace_end) break;
                    const std::string_view key(text.data() + k1 + 1, k2 - k1 - 1);
                    const std::string val(text.data() + v1 + 1, v2 - v1 - 1);
                    const std::filesystem::path sp(val);
                    if (val.empty() || val.find('/') != std::string::npos ||
                        val.find('\\') != std::string::npos || sp.is_absolute() ||
                        sp.filename() != sp || val == "." || val == ".." ||
                        sp.extension() != ".safetensors") {
                        throw std::runtime_error(
                            "Invalid shard filename in model.safetensors.index.json: " + val);
                    }
                    if (should_keep_qwen3_tensor(key, keep_layers, keep_final_norm)) {
                        shards.insert(val);
                    }
                    cursor = v2 + 1;
                }
                if (!shards.empty()) {
                    std::vector<std::filesystem::path> files;
                    files.reserve(shards.size());
                    for (const auto& s : shards) {
                        files.push_back(path / s);
                    }
                    return files;
                }
            }
        }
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

Array sdpa_gqa_packed(const Array& q_packed, const Array& k_packed, const Array& v, float scale) {
    // q_packed: [1, H, L, D], k_packed: [1, H_kv, L, D], v: [L, H_kv, D].
    const auto v_packed = mx::transpose(mx::expand_dims(v, 0), {0, 2, 1, 3});
    const auto y = mx::fast::scaled_dot_product_attention(q_packed, k_packed, v_packed, scale, -1, "causal");
    return mx::reshape(mx::transpose(y, {0, 2, 1, 3}), {q_packed.shape(2), q_packed.shape(1) * q_packed.shape(3)});
}

} // namespace

uint64_t image_text_pipe_step_count() noexcept {
    return g_image_text_pipe_steps;
}

uint64_t qk_norm_mrope_pack_hit_count() noexcept {
    return g_qk_norm_mrope_pack_hits.load(std::memory_order_relaxed);
}

void reset_qk_norm_mrope_pack_hit_count() noexcept {
    g_qk_norm_mrope_pack_hits.store(0, std::memory_order_relaxed);
}

Array qk_norm_mrope_pack(const Array& x, const Array& norm_w,
                         const Array& cosine, const Array& sine, float eps) {
    const bool dtype_ok = x.dtype() == mx::bfloat16 || x.dtype() == mx::float16 ||
                          x.dtype() == mx::float32;
    const bool shape_ok =
        mx::default_device() == mx::Device::gpu && dtype_ok &&
        x.ndim() == 3 && norm_w.ndim() == 1 && cosine.ndim() == 3 && sine.ndim() == 3 &&
        x.shape(0) > 0 && x.shape(1) > 0 &&
        x.shape(2) >= 16 && x.shape(2) <= 128 && (x.shape(2) % 8) == 0 &&
        norm_w.shape(0) == x.shape(2) &&
        cosine.shape(0) == x.shape(0) && cosine.shape(1) == 1 &&
        cosine.shape(2) == x.shape(2) / 2 && sine.shape() == cosine.shape() &&
        norm_w.dtype() == x.dtype() &&
        cosine.dtype() == mx::float32 && sine.dtype() == mx::float32 &&
        x.size() >= 8 && norm_w.size() >= 8 && cosine.size() >= 8 && sine.size() >= 8 &&
        static_cast<int64_t>(x.shape(1)) * 32 <= std::numeric_limits<int32_t>::max() &&
        is_known_row_contiguous(x) && is_known_row_contiguous(norm_w) &&
        is_known_row_contiguous(cosine) && is_known_row_contiguous(sine);
    if (shape_ok && image_text_fused_enabled()) {
        g_qk_norm_mrope_pack_hits.fetch_add(1, std::memory_order_relaxed);
        const int rows = x.shape(0);
        const int heads = x.shape(1);
        const int dim = x.shape(2);
        static const auto kernel = vf::metal_kernel(
            "vf_image_text_qk_norm_mrope_pack",
            {"x", "norm_w", "cosine", "sine", "rows", "heads", "dim", "eps"},
            {"out"},
            kQkNormMropePackSrc,
            "",
            true,
            false);
        return kernel(
            {mx::contiguous(x), mx::contiguous(norm_w), mx::contiguous(cosine), mx::contiguous(sine),
             Array(rows, mx::int32), Array(heads, mx::int32), Array(dim, mx::int32),
             Array(eps, mx::float32)},
            {{1, heads, rows, dim}},
            {x.dtype()},
            {heads * 32, rows, 1},
            {32, 1, 1},
            {{"T", x.dtype()}},
            std::nullopt,
            false,
            {})[0];
    }
    auto y = mx::fast::rms_norm(x, norm_w, eps);
    y = apply_mrope_trig(y, cosine, sine);
    return mx::transpose(mx::expand_dims(y, 0), {0, 2, 1, 3});
}

bool should_keep_qwen3_tensor(std::string_view name, int keep_layers, bool keep_final_norm) {
    if (name.starts_with("visual.") || name.starts_with("model.visual.") ||
        name.starts_with("lm_head.") || name == "lm_head.weight") {
        return false;
    }
    const auto tail = strip_language_prefix(name);
    if (tail == "embed_tokens.weight" || tail == "embed_tokens.scales" ||
        tail == "embed_tokens.biases" || tail == "embed_tokens.weight_scale" ||
        tail == "embed_tokens.comfy_quant") {
        return true;
    }
    if (tail == "norm.weight" || tail.starts_with("norm.")) {
        return keep_final_norm && tail == "norm.weight";
    }
    int layer_idx = -1;
    if (parse_layer_index(tail, layer_idx)) {
        return layer_idx >= 0 && layer_idx < keep_layers;
    }
    return false;
}

Weights load_qwen3_weights(const std::filesystem::path& path, int keep_layers, bool keep_final_norm) {
    if (keep_layers <= 0) {
        throw std::runtime_error("keep_layers must be positive");
    }
    Weights weights;
    for (const auto& shard : select_safetensors_shards(path, keep_layers, keep_final_norm)) {
        auto [tensors, metadata] = mx::load_safetensors(shard.string());
        (void)metadata;
        for (auto& [name, tensor] : tensors) {
            if (should_keep_qwen3_tensor(name, keep_layers, keep_final_norm)) {
                weights.tensors.emplace(name, std::move(tensor));
            }
        }
    }
    vf::image_proj::prepare_convrot_weights(weights);
    return weights;
}

Array build_interleaved_mrope_axes(std::array<int, 3> mrope_section) {
    const int half = mrope_section[0] + mrope_section[1] + mrope_section[2];
    if (half <= 0) {
        throw std::runtime_error("mrope_section sum must be positive");
    }
    std::vector<int32_t> axes(static_cast<size_t>(half), 0);
    for (int i = 0; i < mrope_section[1]; ++i) {
        const int idx = 1 + 3 * i;
        if (idx < half) {
            axes[static_cast<size_t>(idx)] = 1;
        }
    }
    for (int i = 0; i < mrope_section[2]; ++i) {
        const int idx = 2 + 3 * i;
        if (idx < half) {
            axes[static_cast<size_t>(idx)] = 2;
        }
    }
    return Array(axes.data(), {half}, mx::int32);
}

Array silu_mul(const Array& gate, const Array& up) {
    if (mx::default_device() != mx::Device::gpu) {
        return silu(gate) * up;
    }
    static const auto compiled = mx::compile([](const std::vector<Array>& input) {
        return std::vector{(input[0] * mx::sigmoid(input[0])) * input[1]};
    }, true);
    return compiled({gate, up})[0];
}

Array apply_interleaved_mrope(const Array& x, const Array& positions,
                              std::array<int, 3> mrope_section, float rope_theta) {
    const auto trig = compute_interleaved_mrope_trig(positions, x.shape(2), mrope_section, rope_theta);
    return apply_mrope_trig(x, trig.cosine, trig.sine);
}

std::vector<Array> encode_qwen3_taps(const Weights& w, std::span<const uint32_t> token_ids,
                                     const Array& positions, std::span<const int> tap_indices,
                                     const Qwen3TextConfig& cfg) {
    if (token_ids.empty()) {
        throw std::runtime_error("Qwen3 encoder requires at least one token");
    }
    if (tap_indices.empty()) {
        throw std::runtime_error("Qwen3 encoder requires at least one tap index");
    }
    std::set<int> wanted_taps;
    for (int tap : tap_indices) {
        if (tap < 0 || tap > cfg.num_layers) {
            throw std::runtime_error("Qwen3 tap index out of range: " + std::to_string(tap));
        }
        wanted_taps.insert(tap);
    }

    const std::string root = detect_language_prefix(w);
    const int rows = static_cast<int>(token_ids.size());
    if (positions.ndim() != 2 || positions.shape(0) != rows || positions.shape(1) != 3) {
        throw std::runtime_error("Qwen3 positions must have shape [rows, 3]");
    }

    const std::string embed_prefix = root + "embed_tokens";
    const auto& embed_w = w.get(embed_prefix + ".weight");
    const int64_t vocab_size = embed_w.ndim() == 2 ? embed_w.shape(0) : 0;
    for (uint32_t id : token_ids) {
        if (vocab_size <= 0 || static_cast<int64_t>(id) >= vocab_size) {
            throw std::runtime_error(
                "Qwen3 token id out of range (check --tokenizer): " +
                std::to_string(id) + " >= " + std::to_string(vocab_size));
        }
    }
    const Array token_arr(token_ids.data(), {rows}, mx::uint32);
    Array x(0.0f);
    if (vf::image_proj::is_int8_convrot_layer(w, embed_prefix)) {
        mx::Dtype embed_dtype = mx::bfloat16;
        if (cfg.num_layers > 0 && w.has(root + "layers.0.input_layernorm.weight")) {
            embed_dtype = vf::image_proj::infer_activation_dtype(
                w.get(root + "layers.0.input_layernorm.weight"));
        }
        x = vf::image_proj::take_dequant_embed_h256(w, embed_prefix, token_arr, embed_dtype);
    } else {
        x = w.embedding(token_arr, embed_prefix);
    }

    std::unordered_map<int, Array> captured;
    if (wanted_taps.contains(0)) {
        mx::eval(x);
        captured.emplace(0, x);
    }

    const std::optional<MropeTrig> rope_trig =
        cfg.num_layers > 0
            ? std::optional<MropeTrig>(
                  compute_interleaved_mrope_trig(positions, cfg.head_dim, cfg.mrope_section, cfg.rope_theta))
            : std::nullopt;

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
    const bool use_pipe = image_text_pipe_enabled();
    std::optional<Array> prev_root;
    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string layer = root + "layers." + std::to_string(i);
        const auto h = mx::fast::rms_norm(x, w.get(layer + ".input_layernorm.weight"), cfg.rms_eps);

        const std::string attn = layer + ".self_attn";
        const std::string q_prefix = attn + ".q_proj";
        const std::string k_prefix = attn + ".k_proj";
        const std::string v_prefix = attn + ".v_proj";
        std::optional<vf::image_proj::RotatedQuantActivation> qh_attn;
        if (vf::image_proj::is_int8_convrot_layer(w, q_prefix) ||
            vf::image_proj::is_int8_convrot_layer(w, k_prefix) ||
            vf::image_proj::is_int8_convrot_layer(w, v_prefix)) {
            qh_attn.emplace(vf::image_proj::rotate_quantize_h256(h));
        }
        const auto* attn_shared = qh_attn ? &*qh_attn : nullptr;
        auto q = mx::reshape(vf::image_proj::linear_auto_shared(h, attn_shared, w, q_prefix),
                             {rows, cfg.num_heads, cfg.head_dim});
        auto k = mx::reshape(vf::image_proj::linear_auto_shared(h, attn_shared, w, k_prefix),
                             {rows, cfg.num_kv_heads, cfg.head_dim});
        const auto v = mx::reshape(vf::image_proj::linear_auto_shared(h, attn_shared, w, v_prefix),
                                   {rows, cfg.num_kv_heads, cfg.head_dim});

        const auto q_packed = qk_norm_mrope_pack(
            q, w.get(attn + ".q_norm.weight"), rope_trig->cosine, rope_trig->sine, cfg.rms_eps);
        const auto k_packed = qk_norm_mrope_pack(
            k, w.get(attn + ".k_norm.weight"), rope_trig->cosine, rope_trig->sine, cfg.rms_eps);

        const auto attended = sdpa_gqa_packed(q_packed, k_packed, v, attn_scale);
        x = x + vf::image_proj::linear_auto(attended, w, attn + ".o_proj");

        const auto h2 = mx::fast::rms_norm(x, w.get(layer + ".post_attention_layernorm.weight"), cfg.rms_eps);
        const std::string mlp = layer + ".mlp";
        const std::string gate_prefix = mlp + ".gate_proj";
        const std::string up_prefix = mlp + ".up_proj";
        std::optional<vf::image_proj::RotatedQuantActivation> qh_mlp;
        if (vf::image_proj::is_int8_convrot_layer(w, gate_prefix) ||
            vf::image_proj::is_int8_convrot_layer(w, up_prefix)) {
            qh_mlp.emplace(vf::image_proj::rotate_quantize_h256(h2));
        }
        const auto* mlp_shared = qh_mlp ? &*qh_mlp : nullptr;
        const auto gate_in = vf::image_proj::linear_auto_shared(h2, mlp_shared, w, gate_prefix);
        const auto up = vf::image_proj::linear_auto_shared(h2, mlp_shared, w, up_prefix);
        x = x + vf::image_proj::linear_auto(silu_mul(gate_in, up), w, mlp + ".down_proj");
        if (use_pipe) {
            pipe_layer_step(prev_root, x);
        } else {
            mx::eval(x);
        }

        const int tap_idx = i + 1;
        if (wanted_taps.contains(tap_idx) && !(cfg.apply_final_norm && tap_idx == cfg.num_layers)) {
            captured.emplace(tap_idx, x);
        }
    }

    if (cfg.apply_final_norm) {
        x = mx::fast::rms_norm(x, w.get(root + "norm.weight"), cfg.rms_eps);
        if (use_pipe) {
            vf::async_eval(x);
            if (prev_root.has_value()) {
                mx::eval(*prev_root);
                prev_root.reset();
            }
        }
        mx::eval(x);
        if (wanted_taps.contains(cfg.num_layers)) {
            captured.emplace(cfg.num_layers, x);
        }
    } else if (prev_root.has_value()) {
        mx::eval(*prev_root);
        prev_root.reset();
    }

    std::vector<Array> out;
    out.reserve(tap_indices.size());
    for (int tap : tap_indices) {
        out.push_back(captured.at(tap));
    }
    return out;
}

Array encode_qwen3_with_positions(const Weights& w, std::span<const uint32_t> token_ids,
                                  const Array& positions, const Qwen3TextConfig& cfg) {
    const std::array<int, 1> last_tap{cfg.num_layers};
    return encode_qwen3_taps(w, token_ids, positions, last_tap, cfg).front();
}

Array encode_qwen3_text(const Weights& w, std::span<const uint32_t> token_ids,
                        const Qwen3TextConfig& cfg) {
    const int rows = static_cast<int>(token_ids.size());
    const auto p = mx::arange(rows, mx::int32);
    const auto positions = mx::stack({p, p, p}, 1);
    return encode_qwen3_with_positions(w, token_ids, positions, cfg);
}

} // namespace vf::image_text
