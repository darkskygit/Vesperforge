// Shared Qwen3 language-tower encoder for image pipelines.
// Numerical reference: huggingface/diffusers (Apache-2.0) and
// Hugging Face Transformers Qwen3 and Qwen3-VL backbones (Apache-2.0).

#include "image_text_encoder.hpp"
#include "image_projection.hpp"
#include "metal_kernel.hpp"
#include "pinned_fd_reader.hpp"
#include "row_contiguous.hpp"
#include "stream_sync.hpp"

#include <mlx/primitives.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace vf::image_text {
namespace {

thread_local uint64_t g_image_text_pipe_steps = 0;
std::atomic<uint64_t> g_qk_norm_mrope_pack_hits{0};
std::atomic<uint64_t> g_image_text_stream_runs{0};

uint64_t host_memory_bytes() {
#ifdef __APPLE__
    uint64_t memsize = 0;
    size_t len = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &len, nullptr, 0) != 0) {
        return 0;
    }
    return memsize;
#else
    return 0;
#endif
}

size_t working_set_budget_bytes(size_t working_set) {
    if (working_set == 0) {
        return 0;
    }
    constexpr size_t kGiB = 1024ULL * 1024ULL * 1024ULL;
    constexpr size_t kWs10 = 10ULL * kGiB;
    constexpr size_t kWs12 = 12ULL * kGiB;
    constexpr size_t kWs16 = 16ULL * kGiB;
    constexpr size_t kWs21 = 21ULL * kGiB;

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

void async_eval_layer(const Weights& lw) {
    std::vector<Array> pending;
    pending.reserve(lw.tensors.size());
    for (const auto& [name, tensor] : lw.tensors) {
        if (!tensor.is_available()) {
            pending.push_back(tensor);
        }
    }
    if (!pending.empty()) {
        vf::async_eval(std::move(pending));
    }
}

void prepare_qwen3_bucket(Weights& bucket, bool finalize_nvfp4) {
    vf::image_proj::prepare_convrot_weights(bucket);
    vf::image_proj::prepare_fp4_weights(bucket);
    if (finalize_nvfp4 && vf::image_proj::finalize_nvfp4_weights(bucket) > 0) {
        mx::synchronize();
        mx::clear_cache();
    }
}

// Set VESPERFORGE_IMAGE_TEXT_FUSED=0 to disable the fused Qwen3 Q/K RMSNorm,
// M-RoPE, and head-major pack Metal kernel for A/B runs.
bool image_text_fused_enabled() {
    const char* value = std::getenv("VESPERFORGE_IMAGE_TEXT_FUSED");
    return !(value && value[0] == '0' && value[1] == '\0');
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

uint64_t image_text_stream_run_count() noexcept {
    return g_image_text_stream_runs.load(std::memory_order_relaxed);
}

void reset_image_text_stream_run_count() noexcept {
    g_image_text_stream_runs.store(0, std::memory_order_relaxed);
}

bool should_stream_qwen3_text_encoder(size_t kept_weight_bytes,
                                      size_t working_set_bytes,
                                      uint64_t host_memory_bytes,
                                      size_t resident_bytes) {
    // Set VESPERFORGE_IMAGE_TEXT_STREAM=1 or 0 to force streaming or resident loading.
    if (const char* value = std::getenv("VESPERFORGE_IMAGE_TEXT_STREAM"); value && value[0] != '\0') {
        if (std::string_view(value) == "1") {
            return true;
        }
        if (std::string_view(value) == "0") {
            return false;
        }
    }
    constexpr size_t kHeadroomBytes = 1024ULL * 1024ULL * 1024ULL;
    size_t budget = working_set_budget_bytes(working_set_bytes);
    if (host_memory_bytes > 0) {
        const size_t host_budget = static_cast<size_t>((host_memory_bytes / 16u) * 13u);
        budget = budget > 0 ? std::min(budget, host_budget) : host_budget;
    }
    if (budget == 0) {
        return false;
    }
    const size_t max_sz = std::numeric_limits<size_t>::max();
    const size_t resident_plus_weights =
        resident_bytes > max_sz - kept_weight_bytes ? max_sz : resident_bytes + kept_weight_bytes;
    const size_t needed =
        resident_plus_weights > max_sz - kHeadroomBytes
            ? max_sz
            : resident_plus_weights + kHeadroomBytes;
    return needed > budget;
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
        auto [tensors, metadata] = vf::load_safetensors_nocache(shard, "Qwen3 text encoder shard");
        (void)metadata;
        for (auto& [name, tensor] : tensors) {
            if (should_keep_qwen3_tensor(name, keep_layers, keep_final_norm)) {
                weights.tensors.emplace(name, std::move(tensor));
            }
        }
    }
    vf::image_proj::prepare_convrot_weights(weights);
    vf::image_proj::prepare_fp4_weights(weights);
    if (vf::image_proj::finalize_nvfp4_weights(weights) > 0) {
        mx::synchronize();
        mx::clear_cache();
    }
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

namespace {

Array embed_qwen3_tokens(const Weights& embed_w, const std::string& root,
                         std::span<const uint32_t> token_ids, mx::Dtype embed_dtype) {
    const std::string embed_prefix = root + "embed_tokens";
    const auto& weight = embed_w.get(embed_prefix + ".weight");
    const int64_t vocab_size = weight.ndim() == 2 ? weight.shape(0) : 0;
    for (uint32_t id : token_ids) {
        if (vocab_size <= 0 || static_cast<int64_t>(id) >= vocab_size) {
            throw std::runtime_error(
                "Qwen3 token id out of range (check --tokenizer): " +
                std::to_string(id) + " >= " + std::to_string(vocab_size));
        }
    }
    const int rows = static_cast<int>(token_ids.size());
    const Array token_arr(token_ids.data(), {rows}, mx::uint32);
    if (vf::image_proj::is_int8_convrot_layer(embed_w, embed_prefix)) {
        return vf::image_proj::take_dequant_embed_h256(embed_w, embed_prefix, token_arr, embed_dtype);
    }
    if (vf::image_proj::is_int8_tensorwise_embed(embed_w, embed_prefix)) {
        return vf::image_proj::take_dequant_embed_i8(embed_w, embed_prefix, token_arr, embed_dtype);
    }
    return embed_w.embedding(token_arr, embed_prefix);
}

Array run_qwen3_layer(const Weights& w, const Array& x_in, int layer_idx,
                      const std::string& root, const MropeTrig& rope_trig,
                      float attn_scale, const Qwen3TextConfig& cfg) {
    const int rows = x_in.shape(0);
    const std::string layer = root + "layers." + std::to_string(layer_idx);
    const auto h = mx::fast::rms_norm(x_in, w.get(layer + ".input_layernorm.weight"), cfg.rms_eps);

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
        q, w.get(attn + ".q_norm.weight"), rope_trig.cosine, rope_trig.sine, cfg.rms_eps);
    const auto k_packed = qk_norm_mrope_pack(
        k, w.get(attn + ".k_norm.weight"), rope_trig.cosine, rope_trig.sine, cfg.rms_eps);

    const auto attended = sdpa_gqa_packed(q_packed, k_packed, v, attn_scale);
    Array x = x_in + vf::image_proj::linear_auto(attended, w, attn + ".o_proj");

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
    return x + vf::image_proj::linear_auto(silu_mul(gate_in, up), w, mlp + ".down_proj");
}

std::set<int> validate_qwen3_taps_and_positions(std::span<const uint32_t> token_ids,
                                                const Array& positions,
                                                std::span<const int> tap_indices,
                                                const Qwen3TextConfig& cfg) {
    if (token_ids.empty()) {
        throw std::runtime_error("Qwen3 encoder requires at least one token");
    }
    if (tap_indices.empty()) {
        throw std::runtime_error("Qwen3 encoder requires at least one tap index");
    }
    if (cfg.num_layers < 0) {
        throw std::runtime_error("Qwen3 num_layers must be non-negative");
    }
    std::set<int> wanted_taps;
    for (int tap : tap_indices) {
        if (tap < 0 || tap > cfg.num_layers) {
            throw std::runtime_error("Qwen3 tap index out of range: " + std::to_string(tap));
        }
        wanted_taps.insert(tap);
    }
    const int rows = static_cast<int>(token_ids.size());
    if (positions.ndim() != 2 || positions.shape(0) != rows || positions.shape(1) != 3) {
        throw std::runtime_error("Qwen3 positions must have shape [rows, 3]");
    }
    return wanted_taps;
}

bool layer_has_int8_convrot(const Weights& w, const std::string& root, int layer_idx) {
    const std::string l = root + "layers." + std::to_string(layer_idx);
    return vf::image_proj::is_int8_convrot_layer(w, l + ".self_attn.q_proj") ||
           vf::image_proj::is_int8_convrot_layer(w, l + ".self_attn.k_proj") ||
           vf::image_proj::is_int8_convrot_layer(w, l + ".self_attn.v_proj") ||
           vf::image_proj::is_int8_convrot_layer(w, l + ".self_attn.o_proj") ||
           vf::image_proj::is_int8_convrot_layer(w, l + ".mlp.gate_proj") ||
           vf::image_proj::is_int8_convrot_layer(w, l + ".mlp.up_proj") ||
           vf::image_proj::is_int8_convrot_layer(w, l + ".mlp.down_proj");
}

} // namespace

std::vector<Array> encode_qwen3_taps(const Weights& w, std::span<const uint32_t> token_ids,
                                     const Array& positions, std::span<const int> tap_indices,
                                     const Qwen3TextConfig& cfg) {
    const auto wanted_taps = validate_qwen3_taps_and_positions(token_ids, positions, tap_indices, cfg);
    const std::string root = detect_language_prefix(w);

    mx::Dtype embed_dtype = mx::bfloat16;
    if (cfg.num_layers > 0 && w.has(root + "layers.0.input_layernorm.weight")) {
        embed_dtype = vf::image_proj::infer_activation_dtype(
            w.get(root + "layers.0.input_layernorm.weight"));
    }
    Array x = embed_qwen3_tokens(w, root, token_ids, embed_dtype);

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
        x = run_qwen3_layer(w, x, i, root, *rope_trig, attn_scale, cfg);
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

std::vector<std::vector<Array>> encode_qwen3_taps_batch_from_path(
    const std::filesystem::path& path,
    std::span<const Qwen3EncodeRequest> requests,
    std::span<const int> tap_indices,
    const Qwen3TextConfig& cfg,
    size_t resident_bytes,
    Qwen3EncodeStats* stats_out) {
    if (requests.empty()) {
        throw std::runtime_error("Qwen3 batch encoder requires at least one request");
    }

    const size_t num_reqs = requests.size();
    std::vector<Array> resolved_positions;
    resolved_positions.reserve(num_reqs);
    std::set<int> wanted_taps;
    for (size_t r = 0; r < num_reqs; ++r) {
        const auto& req = requests[r];
        if (req.positions.has_value()) {
            resolved_positions.push_back(*req.positions);
        } else {
            const int rows_r = static_cast<int>(req.token_ids.size());
            const auto p = mx::arange(rows_r, mx::int32);
            resolved_positions.push_back(mx::stack({p, p, p}, 1));
        }
        wanted_taps = validate_qwen3_taps_and_positions(
            req.token_ids, resolved_positions.back(), tap_indices, cfg);
    }

    std::unordered_map<std::string, Array> kept;
    size_t kept_weight_bytes = 0;
    for (const auto& shard : select_safetensors_shards(path, cfg.num_layers, cfg.apply_final_norm)) {
        auto [tensors, metadata] = vf::load_safetensors_nocache(shard, "Qwen3 weight shard");
        (void)metadata;
        for (auto& [name, tensor] : tensors) {
            if (should_keep_qwen3_tensor(name, cfg.num_layers, cfg.apply_final_norm)) {
                kept_weight_bytes += tensor.nbytes();
                kept.emplace(name, std::move(tensor));
            }
        }
    }

    const bool stream = should_stream_qwen3_text_encoder(
        kept_weight_bytes,
        static_cast<size_t>(vf::gpu_working_set_bytes()),
        host_memory_bytes(),
        resident_bytes);
    if (!stream) {
        Weights w;
        w.tensors = std::move(kept);
        prepare_qwen3_bucket(w, /*finalize_nvfp4=*/true);
        const std::string root = detect_language_prefix(w);
        int quantized_layers = 0;
        for (int i = 0; i < cfg.num_layers; ++i) {
            if (layer_has_int8_convrot(w, root, i)) {
                ++quantized_layers;
            }
        }
        std::vector<std::vector<Array>> results;
        results.reserve(num_reqs);
        for (size_t r = 0; r < num_reqs; ++r) {
            results.push_back(
                encode_qwen3_taps(w, requests[r].token_ids, resolved_positions[r], tap_indices, cfg));
        }
        if (stats_out) {
            stats_out->quantized_layers = quantized_layers;
            stats_out->streamed = false;
        }
        return results;
    }

    g_image_text_stream_runs.fetch_add(1, std::memory_order_relaxed);
    Weights embed_w;
    std::vector<Weights> layers(static_cast<size_t>(cfg.num_layers));
    Weights final_norm_w;
    for (auto& [name, tensor] : kept) {
        const auto tail = strip_language_prefix(name);
        int layer_idx = -1;
        if (tail.starts_with("embed_tokens.")) {
            embed_w.tensors.emplace(name, std::move(tensor));
        } else if (parse_layer_index(tail, layer_idx) &&
                   layer_idx >= 0 && layer_idx < cfg.num_layers) {
            layers[static_cast<size_t>(layer_idx)].tensors.emplace(name, std::move(tensor));
        } else if (tail == "norm.weight") {
            final_norm_w.tensors.emplace(name, std::move(tensor));
        }
    }
    kept.clear();

    const std::string root = detect_language_prefix(embed_w);
    mx::Dtype embed_dtype = mx::bfloat16;
    if (cfg.num_layers > 0 &&
        layers[0].has(root + "layers.0.input_layernorm.weight")) {
        embed_dtype = vf::image_proj::infer_activation_dtype(
            layers[0].get(root + "layers.0.input_layernorm.weight"));
    }

    prepare_qwen3_bucket(embed_w, /*finalize_nvfp4=*/false);
    std::vector<Array> xs;
    xs.reserve(num_reqs);
    for (size_t r = 0; r < num_reqs; ++r) {
        xs.push_back(embed_qwen3_tokens(embed_w, root, requests[r].token_ids, embed_dtype));
    }
    mx::eval(xs);
    std::vector<std::unordered_map<int, Array>> captured(num_reqs);
    if (wanted_taps.contains(0)) {
        for (size_t r = 0; r < num_reqs; ++r) {
            captured[r].emplace(0, xs[r]);
        }
    }
    embed_w.tensors.clear();
    mx::synchronize();
    mx::clear_cache();

    std::vector<MropeTrig> trigs;
    if (cfg.num_layers > 0) {
        trigs.reserve(num_reqs);
        for (size_t r = 0; r < num_reqs; ++r) {
            trigs.push_back(compute_interleaved_mrope_trig(
                resolved_positions[r], cfg.head_dim, cfg.mrope_section, cfg.rope_theta));
        }
    }
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));

    int quantized_layers = 0;
    if (cfg.num_layers > 0) {
        async_eval_layer(layers[0]);
    }
    for (int i = 0; i < cfg.num_layers; ++i) {
        Weights lw = std::move(layers[static_cast<size_t>(i)]);
        if (i + 1 < cfg.num_layers) {
            async_eval_layer(layers[static_cast<size_t>(i + 1)]);
        }
        prepare_qwen3_bucket(lw, /*finalize_nvfp4=*/true);
        if (layer_has_int8_convrot(lw, root, i)) {
            ++quantized_layers;
        }

        for (size_t r = 0; r < num_reqs; ++r) {
            xs[r] = run_qwen3_layer(lw, xs[r], i, root, trigs[r], attn_scale, cfg);
        }
        mx::eval(xs);

        const int tap_idx = i + 1;
        if (wanted_taps.contains(tap_idx) && !(cfg.apply_final_norm && tap_idx == cfg.num_layers)) {
            for (size_t r = 0; r < num_reqs; ++r) {
                captured[r].emplace(tap_idx, xs[r]);
            }
        }
        lw.tensors.clear();
        mx::synchronize();
        mx::clear_cache();
    }

    if (cfg.apply_final_norm) {
        prepare_qwen3_bucket(final_norm_w, /*finalize_nvfp4=*/false);
        const auto& norm_w = final_norm_w.get(root + "norm.weight");
        for (size_t r = 0; r < num_reqs; ++r) {
            xs[r] = mx::fast::rms_norm(xs[r], norm_w, cfg.rms_eps);
        }
        mx::eval(xs);
        if (wanted_taps.contains(cfg.num_layers)) {
            for (size_t r = 0; r < num_reqs; ++r) {
                captured[r].emplace(cfg.num_layers, xs[r]);
            }
        }
        final_norm_w.tensors.clear();
        mx::synchronize();
        mx::clear_cache();
    }

    if (stats_out) {
        stats_out->quantized_layers = quantized_layers;
        stats_out->streamed = true;
    }

    std::vector<std::vector<Array>> results;
    results.reserve(num_reqs);
    for (size_t r = 0; r < num_reqs; ++r) {
        std::vector<Array> out;
        out.reserve(tap_indices.size());
        for (int tap : tap_indices) {
            out.push_back(captured[r].at(tap));
        }
        results.push_back(std::move(out));
    }
    return results;
}

std::vector<Array> encode_qwen3_taps_from_path(const std::filesystem::path& path,
                                               std::span<const uint32_t> token_ids,
                                               const Array& positions,
                                               std::span<const int> tap_indices,
                                               const Qwen3TextConfig& cfg,
                                               size_t resident_bytes) {
    const std::array<Qwen3EncodeRequest, 1> reqs{{
        Qwen3EncodeRequest{.token_ids = token_ids, .positions = positions},
    }};
    return encode_qwen3_taps_batch_from_path(path, reqs, tap_indices, cfg, resident_bytes).front();
}

Array encode_qwen3_with_positions_from_path(const std::filesystem::path& path,
                                            std::span<const uint32_t> token_ids,
                                            const Array& positions,
                                            const Qwen3TextConfig& cfg,
                                            size_t resident_bytes) {
    const std::array<int, 1> last_tap{cfg.num_layers};
    return encode_qwen3_taps_from_path(path, token_ids, positions, last_tap, cfg, resident_bytes).front();
}

Array encode_qwen3_text_from_path(const std::filesystem::path& path,
                                  std::span<const uint32_t> token_ids,
                                  const Qwen3TextConfig& cfg,
                                  size_t resident_bytes) {
    const int rows = static_cast<int>(token_ids.size());
    const auto p = mx::arange(rows, mx::int32);
    const auto positions = mx::stack({p, p, p}, 1);
    return encode_qwen3_with_positions_from_path(path, token_ids, positions, cfg, resident_bytes);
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
