// Anima text-to-image engine implementation.
// Numerical reference: huggingface/diffusers@e502c0c5da (Apache-2.0) and
// mflux-community/mflux@a2874f24d1 (MIT).

#include "anima.hpp"
#include "metal_kernel.hpp"
#include "pinned_fd_reader.hpp"
#include "row_contiguous.hpp"
#include "stream_sync.hpp"

#include <mlx/compile.h>
#include <mlx/primitives.h>

#include "h3_image.hpp"
#include "image_io.hpp"
#include "image_text_encoder.hpp"
#include "image_vae_qwen16.hpp"
#include <dlfcn.h>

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
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vf::anima {

Array layernorm_adaln_fused(const Array& x,
                            const Array& scale,
                            const Array& shift,
                            float eps,
                            mx::Dtype trunk_dtype);
std::pair<Array, Array> gated_residual_layernorm_adaln_fused(const Array& x,
                                                             const Array& gate,
                                                             const Array& update,
                                                             const Array& scale,
                                                             const Array& shift,
                                                             float eps,
                                                             mx::Dtype trunk_dtype);
uint64_t layernorm_adaln_fused_hit_count() noexcept;
uint64_t gated_residual_layernorm_adaln_fused_hit_count() noexcept;
Array exact_gelu(const Array& x);
uint64_t exact_gelu_fused_hit_count() noexcept;
vf::image_proj::RotatedQuantActivation exact_gelu_rotate_quantize_h256(const Array& x);
vf::image_proj::RotatedQuantActivation layernorm_adaln_rotate_quantize_h256(
    const Array& x, const Array& scale, const Array& shift, float eps, mx::Dtype trunk_dtype);
std::pair<Array, vf::image_proj::RotatedQuantActivation>
gated_residual_layernorm_adaln_rotate_quantize_h256(const Array& x,
                                                    const Array& gate,
                                                    const Array& update,
                                                    const Array& scale,
                                                    const Array& shift,
                                                    float eps,
                                                    mx::Dtype trunk_dtype);
vf::image_proj::RotatedQuantActivation cross_attn_cast_rotate_quantize_h256(
    const Array& x, mx::Dtype out_dtype);
uint64_t exact_gelu_rotate_quantize_h256_hit_count() noexcept;
uint64_t layernorm_adaln_rotate_quantize_h256_hit_count() noexcept;
uint64_t gated_residual_layernorm_adaln_rotate_quantize_h256_hit_count() noexcept;
uint64_t cross_attn_cast_rotate_quantize_h256_hit_count() noexcept;
uint64_t anima_stream_block_materialization_count() noexcept;

namespace {

// VESPERFORGE_ANIMA_FUSED_NORM=0 disables fused LayerNorm AdaLN and
// gated-residual LayerNorm AdaLN kernels for stock comparison.
bool anima_fused_norm_enabled() {
    const char* v = std::getenv("VESPERFORGE_ANIMA_FUSED_NORM");
    return !(v && v[0] == '0' && v[1] == '\0');
}

// VESPERFORGE_ANIMA_FUSED_GELU=0 disables the vectorized Metal exact_gelu
// kernel and falls back to the compiled MLX stock implementation.
bool anima_fused_gelu_enabled() noexcept {
    const char* v = std::getenv("VESPERFORGE_ANIMA_FUSED_GELU");
    return !(v && v[0] == '0' && v[1] == '\0');
}

// VESPERFORGE_ANIMA_FUSED_QUANT=0 disables fused activation, LayerNorm AdaLN,
// and cross-attention cast Conference-4 H_256 quantization kernels for A/B runs.
bool anima_fused_quant_enabled() noexcept {
    const char* v = std::getenv("VESPERFORGE_ANIMA_FUSED_QUANT");
    return !(v && v[0] == '0' && v[1] == '\0');
}

// VESPERFORGE_ANIMA_STREAM_SHARED_BLOCK=0 disables sharing each streamed DiT
// block across cond and uncond CFG passes for A/B runs.
bool anima_stream_shared_block_enabled() noexcept {
    const char* v = std::getenv("VESPERFORGE_ANIMA_STREAM_SHARED_BLOCK");
    return !(v && v[0] == '0' && v[1] == '\0');
}

std::atomic<uint64_t> g_anima_ln_adaln_hits{0};
std::atomic<uint64_t> g_anima_res_ln_adaln_hits{0};
std::atomic<uint64_t> g_anima_exact_gelu_hits{0};
std::atomic<uint64_t> g_anima_exact_gelu_rot_quant_hits{0};
std::atomic<uint64_t> g_anima_ln_adaln_rot_quant_hits{0};
std::atomic<uint64_t> g_anima_res_ln_adaln_rot_quant_hits{0};
std::atomic<uint64_t> g_anima_cross_cast_rot_quant_hits{0};
std::atomic<uint64_t> g_anima_stream_block_materializations{0};

bool anima_norm_width_supported(int d) noexcept {
    return d >= 256 && d <= 4096 && (d % 256 == 0);
}

constexpr float kInvSqrt2 = 0.70710678118654752440f;

inline constexpr auto anima_qk_norm_rope_header = R"metal(
#include <metal_stdlib>
using namespace metal;

inline float vf_anima_rope_sub(float a, float b, float c, float d) {
#pragma clang fp contract(off)
    return a * b - c * d;
}

inline float vf_anima_rope_add(float a, float b, float c, float d) {
#pragma clang fp contract(off)
    return a * b + c * d;
}
)metal";

inline constexpr auto anima_qk_norm_rope_3d_source = R"metal(
#pragma clang fp reassociate(off)
const uint lid = thread_position_in_threadgroup.x;
const uint y_idx = threadgroup_position_in_grid.y;
const uint row = threadgroup_position_in_grid.z;
const uint L = uint(q_shape[0]);
const uint H = uint(q_shape[1]);
const bool is_k = y_idx >= H;
const uint head = is_k ? (y_idx - H) : y_idx;
constexpr uint ACTIVE_THREADS = uint(D) / 4u;
constexpr uint HALF_THREADS = uint(D) / 8u;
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

float normed[4] = {0.0f, 0.0f, 0.0f, 0.0f};
if (lid < ACTIVE_THREADS) {
    const device T* w_ptr = (is_k ? k_w : q_w) + base;
    for (uint i = 0u; i < 4u; ++i) {
        const float wv = float(w_ptr[i]);
        if constexpr (ROUND_T == 1) {
            normed[i] = float(T(vals[i] * inv) * T(wv));
        } else {
            normed[i] = (vals[i] * inv) * wv;
        }
    }
}

const size_t cs_base = size_t(row) * size_t(cosine_shape[2]);
device T* dst = nullptr;
if (lid < ACTIVE_THREADS) {
    const size_t out_off = OUT_BHLD == 1
        ? (size_t(head) * size_t(L) + size_t(row)) * size_t(D) + size_t(base)
        : (size_t(row) * size_t(H) + size_t(head)) * size_t(D) + size_t(base);
    dst = (is_k ? k_out : q_out) + out_off;
}

const bool first_half = lid < HALF_THREADS;
const uint half_lane = first_half ? lid : (lid - HALF_THREADS);
for (uint i = 0u; i < 4u; ++i) {
    const float self_f = normed[i];
    const float mate_f = simd_shuffle_xor(self_f, HALF_THREADS);
    if (lid < ACTIVE_THREADS) {
        const uint local_col = half_lane * 4u + i;
        float out_f = self_f;
        if (local_col >= uint(HALF_T)) {
            const uint s_col = local_col - uint(HALF_T);
            const float c = float(cosine[cs_base + size_t(s_col)]);
            const float s = float(sine[cs_base + size_t(s_col)]);
            out_f = first_half ? vf_anima_rope_sub(self_f, c, mate_f, s)
                               : vf_anima_rope_add(self_f, c, mate_f, s);
        }
        dst[i] = T(out_f);
    }
}
)metal";

inline constexpr auto anima_q_norm_pack_f32_source = R"metal(
#pragma clang fp reassociate(off)
const uint lid = thread_position_in_threadgroup.x;
const uint head = threadgroup_position_in_grid.y;
const uint row = threadgroup_position_in_grid.z;
const uint L = uint(q_shape[0]);
const uint H = uint(q_shape[1]);
constexpr uint ACTIVE_THREADS = uint(D) / 4u;
const uint base = lid * 4u;

float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
float sum = 0.0f;
if (lid < ACTIVE_THREADS) {
    const size_t x_off = (size_t(row) * size_t(H) + size_t(head)) * size_t(D) + size_t(base);
    const device T* in_ptr = q + x_off;
    for (uint i = 0u; i < 4u; ++i) {
        const float v = float(in_ptr[i]);
        vals[i] = v;
        sum += v * v;
    }
}
sum = simd_sum(sum);
const float inv = metal::precise::rsqrt(sum * (1.0f / float(D)) + norm_eps);

if (lid < ACTIVE_THREADS) {
    const device T* w_ptr = q_w + base;
    const size_t out_off = (size_t(head) * size_t(L) + size_t(row)) * size_t(D) + size_t(base);
    device float* dst = q_out + out_off;
    for (uint i = 0u; i < 4u; ++i) {
        const float wv = float(w_ptr[i]);
        if constexpr (ROUND_T == 1) {
            dst[i] = float(T(vals[i] * inv) * T(wv));
        } else {
            dst[i] = (vals[i] * inv) * wv;
        }
    }
}
)metal";

bool is_supported_fused_norm_dtype(mx::Dtype dtype) {
    return dtype == mx::float32 || dtype == mx::bfloat16 || dtype == mx::float16;
}

bool is_supported_fused_head_dim(int dh) {
    return dh == 32 || dh == 64 || dh == 128;
}

bool qk_norm_3d_ntk_rope_supported(const Array& q, const Array& k,
                                   const Array& q_w, const Array& k_w,
                                   const Rope3DTable& rope) {
    if (q.ndim() != 3 || k.ndim() != 3 || q.shape() != k.shape()) {
        return false;
    }
    const int l_img = q.shape(0);
    const int h = q.shape(1);
    const int dh = q.shape(2);
    if (l_img < 0 || h <= 0 || !is_supported_fused_head_dim(dh)) {
        return false;
    }
    if (!is_supported_fused_norm_dtype(q.dtype()) ||
        k.dtype() != q.dtype() ||
        q_w.dtype() != q.dtype() ||
        k_w.dtype() != q.dtype()) {
        return false;
    }
    if (q_w.ndim() != 1 || q_w.shape(0) != dh || k_w.ndim() != 1 || k_w.shape(0) != dh) {
        return false;
    }
    const int half = dh / 2;
    if (rope.half_t < 0 || rope.half_spatial <= 0 || rope.half_t + rope.half_spatial != half) {
        return false;
    }
    if (rope.cos.dtype() != mx::float32 || rope.sin.dtype() != mx::float32 ||
        rope.cos.ndim() != 3 || rope.sin.ndim() != 3 ||
        rope.cos.shape(0) != l_img || rope.cos.shape(1) != 1 || rope.cos.shape(2) != rope.half_spatial ||
        rope.sin.shape() != rope.cos.shape()) {
        return false;
    }
    return true;
}

bool q_norm_pack_fp32_supported(const Array& q, const Array& q_w) {
    if (q.ndim() != 3) {
        return false;
    }
    const int l_img = q.shape(0);
    const int h = q.shape(1);
    const int dh = q.shape(2);
    if (l_img < 0 || h <= 0 || !is_supported_fused_head_dim(dh)) {
        return false;
    }
    if (!is_supported_fused_norm_dtype(q.dtype()) || q_w.dtype() != q.dtype()) {
        return false;
    }
    return q_w.ndim() == 1 && q_w.shape(0) == dh;
}

Array q_norm_pack_fp32_fused(const Array& q, const Array& q_w, float eps,
                             mx::StreamOrDevice stream = {}) {
    const int l_img = q.shape(0);
    const int h = q.shape(1);
    const int dh = q.shape(2);
    const mx::Shape out_shape{1, h, l_img, dh};
    if (l_img == 0) {
        return mx::zeros(out_shape, mx::float32, stream);
    }
    static const auto kernel = vf::metal_kernel(
        "vf_anima_q_norm_pack_f32",
        {"q", "q_w", "norm_eps"},
        {"q_out"},
        anima_q_norm_pack_f32_source,
        "#include <metal_stdlib>\nusing namespace metal;\n",
        true);
    const int round_t = q.dtype() == mx::float32 ? 0 : 1;
    return kernel(
        {q, q_w, Array(eps, mx::float32)},
        {out_shape},
        {mx::float32},
        {32, h, l_img},
        {32, 1, 1},
        {{"T", q.dtype()}, {"D", dh}, {"ROUND_T", round_t}},
        std::nullopt,
        false,
        stream)[0];
}

Array silu(const Array& x) {
    return x * mx::sigmoid(x);
}

std::span<const vf::image_proj::LoraBypass> bypasses_for(const AnimaLoraBypasses* bypasses,
                                                         const std::string& prefix) {
    if (bypasses == nullptr) {
        return {};
    }
    return bypasses->find(prefix);
}

Array linear_fp32(const Weights& w, const Array& x, const std::string& prefix,
                  const vf::image_proj::RotatedQuantActivation* shared_qx = nullptr,
                  const AnimaLoraBypasses* bypasses = nullptr) {
    const auto x32 = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
    const auto loras = bypasses_for(bypasses, prefix);
    if (vf::image_proj::is_int8_convrot_layer(w, prefix)) {
        return vf::image_proj::linear_auto_shared(x32, shared_qx, w, prefix, loras);
    }
    const auto& wt = w.get(prefix + ".weight");
    const auto wt32 = wt.dtype() == mx::float32 ? wt : mx::astype(wt, mx::float32);
    auto y = mx::matmul(x32, mx::transpose(wt32));
    if (w.has(prefix + ".bias")) {
        const auto& b = w.get(prefix + ".bias");
        y = y + (b.dtype() == mx::float32 ? b : mx::astype(b, mx::float32));
    }
    for (const auto& l : loras) {
        const auto d32 = l.down.dtype() == mx::float32 ? l.down : mx::astype(l.down, mx::float32);
        const auto u32 = l.up.dtype() == mx::float32 ? l.up : mx::astype(l.up, mx::float32);
        y = y + Array(l.coeff, mx::float32) * mx::matmul(mx::matmul(x32, mx::transpose(d32)), mx::transpose(u32));
    }
    return y;
}

bool starts_with(std::string_view s, std::string_view prefix) {
    return s.size() >= prefix.size() && s.substr(0, prefix.size()) == prefix;
}

bool ends_with(std::string_view s, std::string_view suffix) {
    return s.size() >= suffix.size() && s.substr(s.size() - suffix.size()) == suffix;
}

std::string_view strip_known_prefix(std::string_view key) {
    for (std::string_view p : {
             std::string_view("base_model.model."),
             std::string_view("model.diffusion_model."),
             std::string_view("diffusion_model."),
             std::string_view("transformer."),
             std::string_view("net."),
         }) {
        if (starts_with(key, p)) {
            key.remove_prefix(p.size());
        }
    }
    return key;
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

bool is_norm_weight_key(std::string_view canonical_weight_key) {
    return canonical_weight_key == "t_embedding_norm.weight" ||
           canonical_weight_key == "llm_adapter.norm.weight" ||
           ends_with(canonical_weight_key, ".q_norm.weight") ||
           ends_with(canonical_weight_key, ".k_norm.weight") ||
           ends_with(canonical_weight_key, ".norm_self_attn.weight") ||
           ends_with(canonical_weight_key, ".norm_cross_attn.weight") ||
           ends_with(canonical_weight_key, ".norm_mlp.weight");
}

// Maps Diffusers or single-file llm_adapter keys (with llm_adapter. stripped)
// to canonical "llm_adapter.<rest>". Returns empty string if unrecognized.
std::string canonicalize_adapter_key(std::string_view k) {
    for (std::string_view suffix : {std::string_view(".weight_scale"), std::string_view(".comfy_quant")}) {
        if (ends_with(k, suffix)) {
            const std::string as_weight = std::string(k.substr(0, k.size() - suffix.size())) + ".weight";
            const std::string mapped = canonicalize_adapter_key(as_weight);
            if (!mapped.empty() && !is_norm_weight_key(mapped)) {
                return mapped.substr(0, mapped.size() - 7) + std::string(suffix);
            }
            return {};
        }
    }
    if (k == "embed.weight" || k == "out_proj.weight" || k == "out_proj.bias" ||
        k == "norm.weight") {
        return "llm_adapter." + std::string(k);
    }
    if (k == "out_norm.weight") {
        return "llm_adapter.norm.weight";
    }
    if (!starts_with(k, "blocks.")) {
        return {};
    }
    std::string_view rest = k.substr(7);
    const size_t dot = rest.find('.');
    if (dot == std::string_view::npos) {
        return {};
    }
    int idx = -1;
    if (!parse_nonneg_int(rest.substr(0, dot), idx)) {
        return {};
    }
    std::string_view sub = rest.substr(dot + 1);
    const std::string p = "llm_adapter.blocks." + std::to_string(idx) + ".";

    if (sub == "norm_self_attn.weight" || sub == "norm_cross_attn.weight" ||
        sub == "norm_mlp.weight" || sub == "mlp.0.weight" || sub == "mlp.0.bias" ||
        sub == "mlp.2.weight" || sub == "mlp.2.bias") {
        return p + std::string(sub);
    }
    if (sub == "norm1.weight") return p + "norm_self_attn.weight";
    if (sub == "norm2.weight") return p + "norm_cross_attn.weight";
    if (sub == "norm3.weight") return p + "norm_mlp.weight";

    auto map_attn = [&](std::string_view attn_in, const std::string& attn_out) -> std::string {
        if (!starts_with(sub, attn_in)) {
            return {};
        }
        std::string_view tail = sub.substr(attn_in.size());
        if (tail == "q_proj.weight" || tail == "to_q.weight") return p + attn_out + "q_proj.weight";
        if (tail == "k_proj.weight" || tail == "to_k.weight") return p + attn_out + "k_proj.weight";
        if (tail == "v_proj.weight" || tail == "to_v.weight") return p + attn_out + "v_proj.weight";
        if (tail == "o_proj.weight" || tail == "out_proj.weight" || tail == "to_out.0.weight") {
            return p + attn_out + "o_proj.weight";
        }
        if (tail == "q_norm.weight" || tail == "norm_q.weight") return p + attn_out + "q_norm.weight";
        if (tail == "k_norm.weight" || tail == "norm_k.weight") return p + attn_out + "k_norm.weight";
        return {};
    };

    if (auto mapped = map_attn("self_attn.", "self_attn."); !mapped.empty()) return mapped;
    if (auto mapped = map_attn("attn1.", "self_attn."); !mapped.empty()) return mapped;
    if (auto mapped = map_attn("cross_attn.", "cross_attn."); !mapped.empty()) return mapped;
    if (auto mapped = map_attn("attn2.", "cross_attn."); !mapped.empty()) return mapped;
    return {};
}

// Maps Diffusers or single-file Cosmos DiT keys (prefix already stripped) to
// canonical single-file keys. Returns empty string if unrecognized.
std::string canonicalize_dit_key(std::string_view k) {
    for (std::string_view suffix : {std::string_view(".weight_scale"), std::string_view(".comfy_quant")}) {
        if (ends_with(k, suffix)) {
            const std::string as_weight = std::string(k.substr(0, k.size() - suffix.size())) + ".weight";
            const std::string mapped = canonicalize_dit_key(as_weight);
            if (!mapped.empty() && !is_norm_weight_key(mapped)) {
                return mapped.substr(0, mapped.size() - 7) + std::string(suffix);
            }
            return {};
        }
    }
    if (k == "x_embedder.proj.1.weight" || k == "patch_embed.proj.weight") {
        return "x_embedder.proj.1.weight";
    }
    if (k == "t_embedder.1.linear_1.weight" || k == "time_embed.t_embedder.linear_1.weight") {
        return "t_embedder.1.linear_1.weight";
    }
    if (k == "t_embedder.1.linear_2.weight" || k == "time_embed.t_embedder.linear_2.weight") {
        return "t_embedder.1.linear_2.weight";
    }
    if (k == "t_embedding_norm.weight" || k == "time_embed.norm.weight") {
        return "t_embedding_norm.weight";
    }
    if (k == "final_layer.adaln_modulation.1.weight" || k == "norm_out.linear_1.weight") {
        return "final_layer.adaln_modulation.1.weight";
    }
    if (k == "final_layer.adaln_modulation.2.weight" || k == "norm_out.linear_2.weight") {
        return "final_layer.adaln_modulation.2.weight";
    }
    if (k == "final_layer.linear.weight" || k == "proj_out.weight") {
        return "final_layer.linear.weight";
    }

    std::string_view rest;
    bool is_diffusers = false;
    if (starts_with(k, "blocks.")) {
        rest = k.substr(7);
    } else if (starts_with(k, "transformer_blocks.")) {
        rest = k.substr(19);
        is_diffusers = true;
    } else {
        return {};
    }

    const size_t dot = rest.find('.');
    if (dot == std::string_view::npos) {
        return {};
    }
    int idx = -1;
    if (!parse_nonneg_int(rest.substr(0, dot), idx)) {
        return {};
    }
    std::string_view sub = rest.substr(dot + 1);
    const std::string p = "blocks." + std::to_string(idx) + ".";

    if (!is_diffusers) {
        if (sub == "self_attn.q_proj.weight" || sub == "self_attn.k_proj.weight" ||
            sub == "self_attn.v_proj.weight" || sub == "self_attn.output_proj.weight" ||
            sub == "self_attn.q_norm.weight" || sub == "self_attn.k_norm.weight" ||
            sub == "cross_attn.q_proj.weight" || sub == "cross_attn.k_proj.weight" ||
            sub == "cross_attn.v_proj.weight" || sub == "cross_attn.output_proj.weight" ||
            sub == "cross_attn.q_norm.weight" || sub == "cross_attn.k_norm.weight" ||
            sub == "mlp.layer1.weight" || sub == "mlp.layer2.weight" ||
            sub == "adaln_modulation_self_attn.1.weight" ||
            sub == "adaln_modulation_self_attn.2.weight" ||
            sub == "adaln_modulation_cross_attn.1.weight" ||
            sub == "adaln_modulation_cross_attn.2.weight" ||
            sub == "adaln_modulation_mlp.1.weight" ||
            sub == "adaln_modulation_mlp.2.weight") {
            return p + std::string(sub);
        }
        return {};
    }

    // Diffusers transformer_blocks.{i}.* mapping
    if (sub == "attn1.to_q.weight") return p + "self_attn.q_proj.weight";
    if (sub == "attn1.to_k.weight") return p + "self_attn.k_proj.weight";
    if (sub == "attn1.to_v.weight") return p + "self_attn.v_proj.weight";
    if (sub == "attn1.to_out.0.weight") return p + "self_attn.output_proj.weight";
    if (sub == "attn1.norm_q.weight") return p + "self_attn.q_norm.weight";
    if (sub == "attn1.norm_k.weight") return p + "self_attn.k_norm.weight";

    if (sub == "attn2.to_q.weight") return p + "cross_attn.q_proj.weight";
    if (sub == "attn2.to_k.weight") return p + "cross_attn.k_proj.weight";
    if (sub == "attn2.to_v.weight") return p + "cross_attn.v_proj.weight";
    if (sub == "attn2.to_out.0.weight") return p + "cross_attn.output_proj.weight";
    if (sub == "attn2.norm_q.weight") return p + "cross_attn.q_norm.weight";
    if (sub == "attn2.norm_k.weight") return p + "cross_attn.k_norm.weight";

    if (sub == "ff.net.0.proj.weight") return p + "mlp.layer1.weight";
    if (sub == "ff.net.2.weight") return p + "mlp.layer2.weight";

    if (sub == "norm1.linear_1.weight") return p + "adaln_modulation_self_attn.1.weight";
    if (sub == "norm1.linear_2.weight") return p + "adaln_modulation_self_attn.2.weight";
    if (sub == "norm2.linear_1.weight") return p + "adaln_modulation_cross_attn.1.weight";
    if (sub == "norm2.linear_2.weight") return p + "adaln_modulation_cross_attn.2.weight";
    if (sub == "norm3.linear_1.weight") return p + "adaln_modulation_mlp.1.weight";
    if (sub == "norm3.linear_2.weight") return p + "adaln_modulation_mlp.2.weight";
    return {};
}

std::vector<std::filesystem::path> collect_safetensors(const std::filesystem::path& path) {
    if (std::filesystem::is_regular_file(path)) {
        return {path};
    }
    if (!std::filesystem::is_directory(path)) {
        throw std::runtime_error("Anima weight path does not exist: " + path.string());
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
        auto [tensors, metadata] = vf::load_safetensors_nocache(shard, "Anima weight shard");
        (void)metadata;
        for (auto& [k, v] : tensors) {
            out.emplace(k, std::move(v));
        }
    }
    return out;
}

// Minimal JSON integer field reader for bidirectional config.json validation.
std::optional<int> find_json_int(const std::string& json, const std::string& key) {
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
    while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\n' || json[pos] == '\r')) {
        ++pos;
    }
    if (pos >= json.size() || json[pos] < '0' || json[pos] > '9') {
        return std::nullopt;
    }
    int val = 0;
    while (pos < json.size() && json[pos] >= '0' && json[pos] <= '9') {
        val = val * 10 + (json[pos] - '0');
        ++pos;
    }
    return val;
}

void validate_dit_config_json(const std::filesystem::path& path, const DitConfig& cfg) {
    if (!std::filesystem::is_directory(path)) {
        return;
    }
    const auto cfg_path = path / "config.json";
    if (!std::filesystem::is_regular_file(cfg_path)) {
        return;
    }
    std::ifstream in(cfg_path);
    if (!in) {
        return;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string json = ss.str();

    auto check_field = [&](const char* name, int inferred) {
        if (auto v = find_json_int(json, name); v && *v != inferred) {
            throw std::runtime_error("Anima DiT config.json mismatch for " + std::string(name) +
                                     ": config=" + std::to_string(*v) +
                                     " weights=" + std::to_string(inferred));
        }
    };
    check_field("num_layers", cfg.num_layers);
    check_field("num_attention_heads", cfg.num_heads);
    check_field("attention_head_dim", cfg.head_dim);
    check_field("text_embed_dim", cfg.text_dim);
    check_field("adaln_lora_dim", cfg.adaln_rank);
}

void validate_conditioner_config_json(const std::filesystem::path& path,
                                      const Weights& w,
                                      const ConditionerConfig& cfg) {
    if (!std::filesystem::is_directory(path)) {
        return;
    }
    const auto cfg_path = path / "config.json";
    if (!std::filesystem::is_regular_file(cfg_path)) {
        return;
    }
    std::ifstream in(cfg_path);
    if (!in) {
        return;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string json = ss.str();

    auto check_field = [&](const char* name, int inferred) {
        if (auto v = find_json_int(json, name); v && *v != inferred) {
            throw std::runtime_error("Anima conditioner config.json mismatch for " +
                                     std::string(name) + ": config=" + std::to_string(*v) +
                                     " weights=" + std::to_string(inferred));
        }
    };
    check_field("num_layers", cfg.num_layers);
    check_field("model_dim", cfg.hidden_size);
    check_field("hidden_size", cfg.hidden_size);
    check_field("num_attention_heads", cfg.num_heads);
    if (w.has("llm_adapter.embed.weight")) {
        check_field("target_vocab_size", w.get("llm_adapter.embed.weight").shape(0));
    }
}

void infer_dit_config(const Weights& w, DitConfig& cfg) {
    std::set<int> block_ids;
    for (const auto& [k, _] : w.tensors) {
        if (starts_with(k, "blocks.")) {
            std::string_view rest = std::string_view(k).substr(7);
            const size_t dot = rest.find('.');
            int idx = -1;
            if (dot != std::string_view::npos && parse_nonneg_int(rest.substr(0, dot), idx)) {
                block_ids.insert(idx);
            }
        }
    }
    if (block_ids.empty()) {
        throw std::runtime_error("Anima DiT weights contain no transformer blocks");
    }
    const int num_layers = static_cast<int>(block_ids.size());
    for (int i = 0; i < num_layers; ++i) {
        if (block_ids.find(i) == block_ids.end()) {
            throw std::runtime_error("Anima DiT weights have non-contiguous block index " +
                                     std::to_string(i));
        }
    }
    cfg.num_layers = num_layers;

    const auto& q_proj = w.get("blocks.0.self_attn.q_proj.weight");
    const auto& q_norm = w.get("blocks.0.self_attn.q_norm.weight");
    const auto& k_cross = w.get("blocks.0.cross_attn.k_proj.weight");
    const auto& mlp1 = w.get("blocks.0.mlp.layer1.weight");
    const auto& adaln1 = w.get("blocks.0.adaln_modulation_self_attn.1.weight");
    const auto& final_lin = w.get("final_layer.linear.weight");

    cfg.hidden_size = q_proj.shape(1);
    cfg.head_dim = q_norm.shape(0);
    if (cfg.head_dim <= 0 || q_proj.shape(0) % cfg.head_dim != 0) {
        throw std::runtime_error("Anima DiT q_proj shape is incompatible with q_norm head_dim");
    }
    cfg.num_heads = q_proj.shape(0) / cfg.head_dim;
    cfg.text_dim = k_cross.shape(1);
    cfg.ffn_size = mlp1.shape(0);
    cfg.adaln_rank = adaln1.shape(0);
    const int patch_area = cfg.patch_h * cfg.patch_w;
    if (final_lin.shape(0) % patch_area != 0) {
        throw std::runtime_error("Anima DiT final_layer.linear output dim not divisible by patch area");
    }
    cfg.latent_channels = final_lin.shape(0) / patch_area;
}

void infer_conditioner_config(const Weights& w, ConditionerConfig& cfg) {
    std::set<int> block_ids;
    for (const auto& [k, _] : w.tensors) {
        if (starts_with(k, "llm_adapter.blocks.")) {
            std::string_view rest = std::string_view(k).substr(19);
            const size_t dot = rest.find('.');
            int idx = -1;
            if (dot != std::string_view::npos && parse_nonneg_int(rest.substr(0, dot), idx)) {
                block_ids.insert(idx);
            }
        }
    }
    if (block_ids.empty()) {
        throw std::runtime_error("Anima conditioner weights contain no llm_adapter blocks");
    }
    const int num_layers = static_cast<int>(block_ids.size());
    for (int i = 0; i < num_layers; ++i) {
        if (block_ids.find(i) == block_ids.end()) {
            throw std::runtime_error("Anima conditioner weights have non-contiguous block index " +
                                     std::to_string(i));
        }
    }
    cfg.num_layers = num_layers;

    const auto& embed = w.get("llm_adapter.embed.weight");
    const auto& q_proj = w.get("llm_adapter.blocks.0.self_attn.q_proj.weight");
    const auto& q_norm = w.get("llm_adapter.blocks.0.self_attn.q_norm.weight");
    const auto& mlp0 = w.get("llm_adapter.blocks.0.mlp.0.weight");

    cfg.vocab_size = embed.shape(0);
    cfg.hidden_size = embed.shape(1);
    cfg.head_dim = q_norm.shape(0);
    if (cfg.head_dim <= 0 || q_proj.shape(0) % cfg.head_dim != 0) {
        throw std::runtime_error("Anima conditioner q_proj shape incompatible with q_norm head_dim");
    }
    cfg.num_heads = q_proj.shape(0) / cfg.head_dim;
    cfg.ffn_size = mlp0.shape(0);
}

std::optional<Array> build_key_mask(std::span<const int32_t> mask) {
    bool has_zero = false;
    bool has_one = false;
    for (int32_t v : mask) {
        if (v == 0) {
            has_zero = true;
        } else {
            has_one = true;
        }
    }
    // When all keys are valid, or when all keys are masked out (empty prompt
    // with zeroed hidden state), omit additive -inf mask so softmax stays finite.
    if (!has_zero || !has_one) {
        return std::nullopt;
    }
    std::vector<float> m(mask.size(), 0.0f);
    for (size_t i = 0; i < mask.size(); ++i) {
        if (mask[i] == 0) {
            m[i] = -std::numeric_limits<float>::infinity();
        }
    }
    return Array(m.data(), {1, 1, 1, static_cast<int>(mask.size())}, mx::float32);
}

Array sdpa_with_optional_mask(const Array& q, const Array& k, const Array& v, float scale,
                              const std::optional<Array>& key_mask) {
    // q: [T_q, H, D_h], k/v: [T_k, H, D_h]
    const auto pack = [](const Array& a) {
        return mx::transpose(mx::expand_dims(a, 0), {0, 2, 1, 3});
    };
    const auto y = mx::fast::scaled_dot_product_attention(
        pack(q), pack(k), pack(v), scale, -1, "", key_mask, std::nullopt);
    return mx::reshape(mx::transpose(y, {0, 2, 1, 3}), {q.shape(0), q.shape(1) * q.shape(2)});
}

struct TimestepCond {
    Array t_lora;  // [1, 3 * D]
    Array silu_et; // [1, D]
    std::optional<vf::image_proj::RotatedQuantActivation> silu_et_qx;

    TimestepCond() : t_lora(0.0f), silu_et(0.0f) {}
};

bool any_adaln_stage1_quantized(const Weights& w, const DitConfig& cfg) {
    if (vf::image_proj::is_int8_convrot_layer(w, "final_layer.adaln_modulation.1")) {
        return true;
    }
    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string blk = "blocks." + std::to_string(i);
        if (vf::image_proj::is_int8_convrot_layer(w, blk + ".adaln_modulation_self_attn.1") ||
            vf::image_proj::is_int8_convrot_layer(w, blk + ".adaln_modulation_cross_attn.1") ||
            vf::image_proj::is_int8_convrot_layer(w, blk + ".adaln_modulation_mlp.1")) {
            return true;
        }
    }
    return false;
}

TimestepCond compute_timestep_cond(const Weights& w, float sigma, const DitConfig& cfg,
                                   mx::Dtype trunk_dtype,
                                   const AnimaLoraBypasses* bypasses = nullptr) {
    const auto gamma_f32 = timestep_sinusoidal_cos_sin(sigma, cfg.hidden_size);
    const auto gamma = gamma_f32.dtype() == trunk_dtype ? gamma_f32 : mx::astype(gamma_f32, trunk_dtype);

    TimestepCond out;
    const auto t1 = silu(vf::image_proj::linear_auto(
        gamma, w, "t_embedder.1.linear_1", bypasses_for(bypasses, "t_embedder.1.linear_1")));
    out.t_lora = vf::image_proj::linear_auto(
        t1, w, "t_embedder.1.linear_2", bypasses_for(bypasses, "t_embedder.1.linear_2"));
    const auto e_t = mx::fast::rms_norm(gamma, w.get("t_embedding_norm.weight"), cfg.norm_eps);
    out.silu_et = silu(e_t);
    if (any_adaln_stage1_quantized(w, cfg)) {
        out.silu_et_qx = vf::image_proj::rotate_quantize_h256(out.silu_et);
    }
    return out;
}

struct AdalnTriple {
    Array shift; // [1, D]
    Array scale; // [1, D]
    Array gate;  // [1, D]
};

struct BlockModulation {
    AdalnTriple self_attn;
    AdalnTriple cross_attn;
    AdalnTriple mlp;
};

// All timestep-dependent DiT inputs for one denoise step.
struct StepModulation {
    std::vector<BlockModulation> blocks;
    Array final_scale; // [1, D]
    Array final_shift; // [1, D]

    StepModulation() : final_scale(0.0f), final_shift(0.0f) {}
};

AdalnTriple compute_adaln_triple(const Weights& w, const TimestepCond& tc,
                                 const std::string& prefix, int d,
                                 const AnimaLoraBypasses* bypasses = nullptr) {
    const std::string p1 = prefix + ".1";
    const std::string p2 = prefix + ".2";
    const auto* silu_qx = tc.silu_et_qx ? &*tc.silu_et_qx : nullptr;
    const auto mid = vf::image_proj::linear_auto_shared(
        tc.silu_et, silu_qx, w, p1, bypasses_for(bypasses, p1));
    const auto delta = vf::image_proj::linear_auto(
        mid, w, p2, bypasses_for(bypasses, p2));
    const auto mod = delta + tc.t_lora;
    return {mx::slice(mod, {0, 0}, {1, d}),
            mx::slice(mod, {0, d}, {1, 2 * d}),
            mx::slice(mod, {0, 2 * d}, {1, 3 * d})};
}

BlockModulation compute_block_modulation(const Weights& w, const TimestepCond& tc, int layer, int d,
                                         const AnimaLoraBypasses* bypasses = nullptr) {
    const std::string prefix = "blocks." + std::to_string(layer) + ".adaln_modulation_";
    return {compute_adaln_triple(w, tc, prefix + "self_attn", d, bypasses),
            compute_adaln_triple(w, tc, prefix + "cross_attn", d, bypasses),
            compute_adaln_triple(w, tc, prefix + "mlp", d, bypasses)};
}

// Returns {scale, shift} for the final norm.
std::pair<Array, Array> compute_final_scale_shift(const Weights& w, const TimestepCond& tc, int d,
                                                  const AnimaLoraBypasses* bypasses = nullptr) {
    const std::string p1 = "final_layer.adaln_modulation.1";
    const std::string p2 = "final_layer.adaln_modulation.2";
    const auto* silu_qx = tc.silu_et_qx ? &*tc.silu_et_qx : nullptr;
    const auto mid = vf::image_proj::linear_auto_shared(
        tc.silu_et, silu_qx, w, p1, bypasses_for(bypasses, p1));
    const auto delta = vf::image_proj::linear_auto(mid, w, p2, bypasses_for(bypasses, p2));
    const auto mod = delta + mx::slice(tc.t_lora, {0, 0}, {1, 2 * d});
    return {mx::slice(mod, {0, d}, {1, 2 * d}), mx::slice(mod, {0, 0}, {1, d})};
}

StepModulation compute_step_modulation(const Weights& w, const TimestepCond& tc, const DitConfig& cfg,
                                       const AnimaLoraBypasses* bypasses = nullptr) {
    StepModulation out;
    out.blocks.reserve(static_cast<size_t>(cfg.num_layers));
    for (int i = 0; i < cfg.num_layers; ++i) {
        out.blocks.push_back(compute_block_modulation(w, tc, i, cfg.hidden_size, bypasses));
    }
    std::tie(out.final_scale, out.final_shift) =
        compute_final_scale_shift(w, tc, cfg.hidden_size, bypasses);
    return out;
}

// Bytes of the per-step table that `precompute_step_modulations` builds.
size_t step_modulation_bytes(size_t steps, const DitConfig& cfg, mx::Dtype trunk_dtype) {
    const size_t rows = 9 * static_cast<size_t>(cfg.num_layers) + 2;
    return steps * rows * static_cast<size_t>(cfg.hidden_size) * mx::size_of(trunk_dtype);
}

size_t adaln_projection_bytes(const Weights& w) {
    size_t bytes = 0;
    for (const auto& [name, tensor] : w.tensors) {
        bytes += name.find(".adaln_modulation") != std::string::npos ? tensor.nbytes() : 0;
    }
    return bytes;
}

void erase_projection(Weights& w, AnimaLoraBypasses& bypasses, const std::string& prefix) {
    for (const char* suffix : {".weight", ".bias", ".weight_scale", ".comfy_quant"}) {
        w.tensors.erase(prefix + suffix);
    }
    w.validated_convrot_prefixes.erase(prefix);
    bypasses.layers.erase(prefix);
}

size_t sat_add(size_t a, size_t b) noexcept {
    return a > std::numeric_limits<size_t>::max() - b
        ? std::numeric_limits<size_t>::max()
        : (a + b);
}

size_t sat_mul(size_t a, size_t b) noexcept {
    if (a == 0 || b == 0) {
        return 0;
    }
    return a > std::numeric_limits<size_t>::max() / b
        ? std::numeric_limits<size_t>::max()
        : (a * b);
}

Array fresh_load(const Array& source) {
    return Array(source.shape(), source.dtype(), source.primitive_ptr(), source.inputs());
}

bool is_unevaluated_load(const Array& a) {
    return a.has_primitive() && !a.is_available() && a.inputs().empty() &&
           std::string_view(a.primitive().name()) == "Load";
}

int parse_streamable_anima_block_weight(std::string_view key, int num_layers) {
    if (num_layers <= 0 || !starts_with(key, "blocks.")) {
        return -1;
    }
    std::string_view rest = key.substr(7);
    const size_t dot = rest.find('.');
    if (dot == std::string_view::npos || dot == 0 || dot > 6) {
        return -1;
    }
    const std::string_view idx_sv = rest.substr(0, dot);
    if (idx_sv.size() > 1 && idx_sv[0] == '0') {
        return -1;
    }
    int layer = -1;
    if (!parse_nonneg_int(idx_sv, layer) || layer < 0 || layer >= num_layers) {
        return -1;
    }
    const std::string_view sub = rest.substr(dot + 1);
    if (sub == "self_attn.q_proj.weight" ||
        sub == "self_attn.k_proj.weight" ||
        sub == "self_attn.v_proj.weight" ||
        sub == "self_attn.output_proj.weight" ||
        sub == "cross_attn.q_proj.weight" ||
        sub == "cross_attn.output_proj.weight" ||
        sub == "mlp.layer1.weight" ||
        sub == "mlp.layer2.weight") {
        return layer;
    }
    return -1;
}

Array apply_dense_lora_chain(Array base, const std::vector<vf::image_proj::LoraBypass>& entries) {
    const mx::Dtype base_dtype = base.dtype();
    for (const auto& entry : entries) {
        const Array down =
            entry.down.dtype() == mx::float32 ? entry.down : mx::astype(entry.down, mx::float32);
        const Array up =
            entry.up.dtype() == mx::float32 ? entry.up : mx::astype(entry.up, mx::float32);
        const auto delta = Array(entry.coeff, mx::float32) * mx::matmul(up, down);
        const auto sum_f32 = mx::astype(base, mx::float32) + delta;
        base = base_dtype == mx::float32 ? sum_f32 : mx::astype(sum_f32, base_dtype);
    }
    return base;
}

void async_eval_weights(const Weights& w) {
    std::vector<Array> pending;
    pending.reserve(w.tensors.size());
    for (const auto& [key, value] : w.tensors) {
        (void)key;
        if (!value.is_available()) {
            pending.push_back(value);
        }
    }
    if (!pending.empty()) {
        vf::async_eval(std::move(pending));
    }
}

void validate_dit_layer_stream(const AnimaDitLayerStream* stream, const DitConfig& cfg) {
    if (stream == nullptr) {
        return;
    }
    if (cfg.num_layers < 0 ||
        stream->resident_layers < 0 ||
        stream->resident_layers > cfg.num_layers ||
        stream->sources.size() != static_cast<size_t>(cfg.num_layers) ||
        stream->block_dense_loras.size() != static_cast<size_t>(cfg.num_layers)) {
        throw std::invalid_argument(
            "Anima DiT layer stream metadata does not match DitConfig num_layers");
    }
    for (int i = 0; i < cfg.num_layers; ++i) {
        const auto idx = static_cast<size_t>(i);
        std::set<std::string_view> source_keys;
        for (const auto& [key, _] : stream->sources[idx]) {
            const int key_layer = parse_streamable_anima_block_weight(key, cfg.num_layers);
            if (key_layer != i) {
                throw std::invalid_argument(
                    "Anima DiT layer stream metadata has invalid or misplaced source key on layer " +
                    std::to_string(i) + ": " + key);
            }
            if (!source_keys.insert(key).second) {
                throw std::invalid_argument(
                    "Anima DiT layer stream metadata contains duplicate source key on layer " +
                    std::to_string(i) + ": " + key);
            }
        }
        const auto& loras = stream->block_dense_loras[idx];
        if (i < stream->resident_layers) {
            if (!loras.empty()) {
                throw std::invalid_argument(
                    "Anima DiT layer stream metadata has deferred dense LoRA on resident layer " +
                    std::to_string(i));
            }
            continue;
        }
        for (const auto& [key, entries] : loras) {
            (void)entries;
            if (source_keys.find(key) == source_keys.end()) {
                throw std::invalid_argument(
                    "Anima DiT layer stream metadata has deferred dense LoRA target missing from layer " +
                    std::to_string(i) + " sources: " + key);
            }
        }
    }
}

mx::Dtype resolve_trunk_dtype(const Weights& w, const DitConfig& cfg,
                              const AnimaDitLayerStream* stream) {
    if (stream != nullptr) {
        return stream->trunk_dtype;
    }
    if (cfg.num_layers > 0 && w.has("blocks.0.self_attn.q_proj.weight")) {
        return vf::image_proj::infer_activation_dtype(w.get("blocks.0.self_attn.q_proj.weight"));
    }
    if (w.has("x_embedder.proj.1.weight")) {
        return vf::image_proj::infer_activation_dtype(w.get("x_embedder.proj.1.weight"));
    }
    return mx::bfloat16;
}

Weights materialize_anima_streamed_block(const Weights& base_w,
                                         const AnimaDitLayerStream& stream,
                                         int layer) {
    g_anima_stream_block_materializations.fetch_add(1, std::memory_order_relaxed);
    const std::string prefix = "blocks." + std::to_string(layer) + ".";
    Weights lw;
    for (const auto& [key, value] : base_w.tensors) {
        if (starts_with(key, prefix)) {
            lw.tensors.emplace(key, value);
        }
    }
    for (const auto& [key, value] : base_w.validated_convrot_prefixes) {
        if (starts_with(key, prefix)) {
            lw.validated_convrot_prefixes.emplace(key, value);
        }
    }
    const auto& dense_loras = stream.block_dense_loras[static_cast<size_t>(layer)];
    for (const auto& [key, source] : stream.sources[static_cast<size_t>(layer)]) {
        Array loaded = fresh_load(source);
        if (const auto it = dense_loras.find(key); it != dense_loras.end() && !it->second.empty()) {
            loaded = apply_dense_lora_chain(std::move(loaded), it->second);
        }
        lw.tensors.insert_or_assign(key, std::move(loaded));
    }
    return lw;
}

[[maybe_unused]] std::pair<CrossKvCache, std::optional<CrossKvCache>>
precompute_cross_kv_and_release(
    Weights& w, AnimaLoraBypasses& bypasses,
    const Array& pos_cond, const Array* neg_cond,
    const DitConfig& cfg, bool use_sink) {
    const int h = cfg.num_heads;
    const int dh = cfg.head_dim;
    const auto trunk_dtype = vf::image_proj::infer_activation_dtype(
        w.get("blocks.0.cross_attn.k_proj.weight"));

    auto prepare_ctx = [&](const Array& context_valid, CrossKvCache& cache) -> Array {
        const int t_valid = context_valid.shape(0);
        cache.valid_tokens = t_valid;
        cache.use_sink = use_sink;
        Array ctx = context_valid.dtype() == trunk_dtype
            ? context_valid
            : mx::astype(context_valid, trunk_dtype);
        const int pad_needed = std::max(0, cfg.context_pad_len - t_valid);
        if (use_sink) {
            cache.pad_tokens = pad_needed;
        } else {
            cache.pad_tokens = 0;
            if (pad_needed > 0) {
                const auto zeros = mx::zeros({pad_needed, context_valid.shape(1)}, trunk_dtype);
                ctx = mx::concatenate({ctx, zeros}, 0);
            }
        }
        cache.layers.resize(static_cast<size_t>(cfg.num_layers));
        return ctx;
    };

    CrossKvCache pos_kv;
    const Array pos_ctx = prepare_ctx(pos_cond, pos_kv);
    std::optional<CrossKvCache> neg_kv;
    std::optional<Array> neg_ctx;
    if (neg_cond != nullptr) {
        neg_kv.emplace();
        neg_ctx.emplace(prepare_ctx(*neg_cond, *neg_kv));
    }

    bool any_convrot = false;
    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string blk = "blocks." + std::to_string(i);
        if (vf::image_proj::is_int8_convrot_layer(w, blk + ".cross_attn.k_proj") ||
            vf::image_proj::is_int8_convrot_layer(w, blk + ".cross_attn.v_proj")) {
            any_convrot = true;
            break;
        }
    }
    std::optional<vf::image_proj::RotatedQuantActivation> pos_ctx_qx;
    std::optional<vf::image_proj::RotatedQuantActivation> neg_ctx_qx;
    if (any_convrot) {
        pos_ctx_qx = vf::image_proj::rotate_quantize_h256(pos_ctx);
        if (neg_ctx.has_value()) {
            neg_ctx_qx = vf::image_proj::rotate_quantize_h256(*neg_ctx);
        }
    }
    const auto* pos_qx_ptr = pos_ctx_qx ? &*pos_ctx_qx : nullptr;
    const auto* neg_qx_ptr = neg_ctx_qx ? &*neg_ctx_qx : nullptr;

    const auto* bp_ptr = bypasses.empty() ? nullptr : &bypasses;
    const int pos_t_ctx = pos_ctx.shape(0);
    const int neg_t_ctx = neg_ctx.has_value() ? neg_ctx->shape(0) : 0;

    auto project_layer = [&](const Array& ctx, const vf::image_proj::RotatedQuantActivation* qx,
                             int t_ctx, const std::string& blk, CrossKvLayer& out) {
        const std::string k_key = blk + ".cross_attn.k_proj";
        const std::string v_key = blk + ".cross_attn.v_proj";
        auto k = mx::reshape(
            vf::image_proj::linear_auto_shared(ctx, qx, w, k_key, bypasses_for(bp_ptr, k_key)),
            {t_ctx, h, dh});
        k = mx::fast::rms_norm(k, w.get(blk + ".cross_attn.k_norm.weight"), cfg.norm_eps);
        const auto v = mx::reshape(
            vf::image_proj::linear_auto_shared(ctx, qx, w, v_key, bypasses_for(bp_ptr, v_key)),
            {t_ctx, h, dh});
        auto k_t = mx::transpose(mx::expand_dims(k, 0), {0, 2, 1, 3});
        auto v_t = mx::transpose(mx::expand_dims(v, 0), {0, 2, 1, 3});
        out.k = k_t.dtype() == mx::float32 ? std::move(k_t) : mx::astype(k_t, mx::float32);
        out.v = v_t.dtype() == mx::float32 ? std::move(v_t) : mx::astype(v_t, mx::float32);
    };

    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string blk = "blocks." + std::to_string(i);
        auto& pos_layer = pos_kv.layers[static_cast<size_t>(i)];
        project_layer(pos_ctx, pos_qx_ptr, pos_t_ctx, blk, pos_layer);
        if (neg_kv.has_value()) {
            auto& neg_layer = neg_kv->layers[static_cast<size_t>(i)];
            project_layer(*neg_ctx, neg_qx_ptr, neg_t_ctx, blk, neg_layer);
            mx::eval(pos_layer.k, pos_layer.v, neg_layer.k, neg_layer.v);
        } else {
            mx::eval(pos_layer.k, pos_layer.v);
        }
        erase_projection(w, bypasses, blk + ".cross_attn.k_proj");
        erase_projection(w, bypasses, blk + ".cross_attn.v_proj");
        w.tensors.erase(blk + ".cross_attn.k_norm.weight");
    }
    mx::clear_cache();
    return {std::move(pos_kv), std::move(neg_kv)};
}

// Computes the modulation of every denoise step and drops the timestep embedder and AdaLN
// projections. Each step keeps its own one-row products because a multi-row product can round
// differently. Projections load and drop one layer at a time. Returns an empty table and keeps the
// projections when the table would not be smaller, so each step then computes its own modulation.
[[maybe_unused]] std::vector<StepModulation> precompute_step_modulations(
    Weights& w, std::span<const float> sigmas,
                                                        const DitConfig& cfg,
                                                        AnimaLoraBypasses& bypasses) {
    const auto trunk_dtype = vf::image_proj::infer_activation_dtype(
        w.get("blocks.0.self_attn.q_proj.weight"));
    if (step_modulation_bytes(sigmas.size(), cfg, trunk_dtype) >= adaln_projection_bytes(w)) {
        return {};
    }
    std::vector<TimestepCond> conds;
    std::vector<Array> pending;
    conds.reserve(sigmas.size());
    for (const float sigma : sigmas) {
        conds.push_back(compute_timestep_cond(w, sigma, cfg, trunk_dtype, &bypasses));
        pending.push_back(conds.back().t_lora);
        pending.push_back(conds.back().silu_et);
    }
    mx::eval(pending);
    erase_projection(w, bypasses, "t_embedder.1.linear_1");
    erase_projection(w, bypasses, "t_embedder.1.linear_2");
    w.tensors.erase("t_embedding_norm.weight");

    std::vector<StepModulation> steps(sigmas.size());
    for (int i = 0; i < cfg.num_layers; ++i) {
        pending.clear();
        for (size_t k = 0; k < steps.size(); ++k) {
            steps[k].blocks.push_back(
                compute_block_modulation(w, conds[k], i, cfg.hidden_size, &bypasses));
            const auto& block = steps[k].blocks.back();
            for (const auto* triple : {&block.self_attn, &block.cross_attn, &block.mlp}) {
                pending.insert(pending.end(), {triple->shift, triple->scale, triple->gate});
            }
        }
        mx::eval(pending);
        const std::string prefix = "blocks." + std::to_string(i) + ".adaln_modulation_";
        for (const char* part : {"self_attn", "cross_attn", "mlp"}) {
            erase_projection(w, bypasses, prefix + part + ".1");
            erase_projection(w, bypasses, prefix + part + ".2");
        }
    }
    pending.clear();
    for (size_t k = 0; k < steps.size(); ++k) {
        std::tie(steps[k].final_scale, steps[k].final_shift) =
            compute_final_scale_shift(w, conds[k], cfg.hidden_size, &bypasses);
        pending.insert(pending.end(), {steps[k].final_scale, steps[k].final_shift});
    }
    mx::eval(pending);
    erase_projection(w, bypasses, "final_layer.adaln_modulation.1");
    erase_projection(w, bypasses, "final_layer.adaln_modulation.2");
    return steps;
}

Array modulate_norm(const Array& normed, const Array& scale, const Array& shift, mx::Dtype dtype) {
    static const auto compiled = mx::compile(+[](const std::vector<Array>& inputs) {
        return std::vector<Array>{inputs[0] * (inputs[3] + inputs[1]) + inputs[2]};
    });
    return compiled({normed, scale, shift, Array(1.0f, dtype)})[0];
}

Array add_gated(const Array& x, const Array& gate, const Array& update) {
    static const auto compiled = mx::compile(+[](const std::vector<Array>& inputs) {
        return std::vector<Array>{inputs[0] + inputs[1] * inputs[2]};
    });
    return compiled({x, gate, update})[0];
}

struct AnimaBlockState {
    Array x{0.0f};
    Array h1{0.0f};
    std::optional<vf::image_proj::RotatedQuantActivation> h1_qx;
};

bool anima_can_skip_h1(int layer_idx,
                       const Weights& layer_w,
                       const AnimaLoraBypasses* bypasses) {
    if (!anima_fused_quant_enabled()) {
        return false;
    }
    const std::string p = "blocks." + std::to_string(layer_idx) + ".self_attn.";
    return vf::image_proj::is_int8_convrot_layer(layer_w, p + "q_proj") &&
           vf::image_proj::is_int8_convrot_layer(layer_w, p + "k_proj") &&
           vf::image_proj::is_int8_convrot_layer(layer_w, p + "v_proj") &&
           bypasses_for(bypasses, p + "q_proj").empty() &&
           bypasses_for(bypasses, p + "k_proj").empty() &&
           bypasses_for(bypasses, p + "v_proj").empty();
}

std::vector<Array> dit_forward_block_modulated(const Weights& bw,
                                               int i,
                                               AnimaBlockState& state,
                                               const CrossKvCache& cross_kv,
                                               const std::optional<Array>& sinks,
                                               const Rope3DTable& rope,
                                               const StepModulation& modulation,
                                               const DitConfig& cfg,
                                               mx::Dtype trunk_dtype,
                                               int l_img,
                                               float scale,
                                               const AnimaLoraBypasses* bypasses,
                                               bool next_can_skip_h1,
                                               Array* h_final_out = nullptr) {
    const int h = cfg.num_heads;
    const int dh = cfg.head_dim;
    const std::string blk = "blocks." + std::to_string(i);
    const auto& mod = modulation.blocks[static_cast<size_t>(i)];

    // 1. Self-Attention
    Array sa_out(0.0f);
    {
        const std::string q_key = blk + ".self_attn.q_proj";
        const std::string k_key = blk + ".self_attn.k_proj";
        const std::string v_key = blk + ".self_attn.v_proj";
        Array q(0.0f);
        Array k(0.0f);
        Array v(0.0f);
        if (state.h1_qx.has_value()) {
            q = mx::reshape(vf::image_proj::linear_w8a8(*state.h1_qx, bw, q_key, trunk_dtype, {}),
                            {l_img, h, dh});
            k = mx::reshape(vf::image_proj::linear_w8a8(*state.h1_qx, bw, k_key, trunk_dtype, {}),
                            {l_img, h, dh});
            v = mx::reshape(vf::image_proj::linear_w8a8(*state.h1_qx, bw, v_key, trunk_dtype, {}),
                            {l_img, h, dh});
            state.h1_qx.reset();
        } else {
            std::optional<vf::image_proj::RotatedQuantActivation> local_h1_qx;
            if (vf::image_proj::is_int8_convrot_layer(bw, q_key) ||
                vf::image_proj::is_int8_convrot_layer(bw, k_key) ||
                vf::image_proj::is_int8_convrot_layer(bw, v_key)) {
                local_h1_qx = vf::image_proj::rotate_quantize_h256(state.h1);
            }
            const auto* h1_qx_ptr = local_h1_qx ? &*local_h1_qx : nullptr;
            q = mx::reshape(
                vf::image_proj::linear_auto_shared(state.h1, h1_qx_ptr, bw, q_key, bypasses_for(bypasses, q_key)),
                {l_img, h, dh});
            k = mx::reshape(
                vf::image_proj::linear_auto_shared(state.h1, h1_qx_ptr, bw, k_key, bypasses_for(bypasses, k_key)),
                {l_img, h, dh});
            v = mx::reshape(
                vf::image_proj::linear_auto_shared(state.h1, h1_qx_ptr, bw, v_key, bypasses_for(bypasses, v_key)),
                {l_img, h, dh});
        }

        const auto& q_norm_w = bw.get(blk + ".self_attn.q_norm.weight");
        const auto& k_norm_w = bw.get(blk + ".self_attn.k_norm.weight");
        const auto pack = [](const Array& a) {
            return mx::transpose(mx::expand_dims(a, 0), {0, 2, 1, 3});
        };
        Array q_packed(0.0f);
        Array k_packed(0.0f);
        if (anima_fused_rope_enabled() &&
            mx::default_device() == mx::Device::gpu &&
            qk_norm_3d_ntk_rope_supported(q, k, q_norm_w, k_norm_w, rope)) {
            auto [qf, kf] = qk_norm_3d_ntk_rope_fused(
                q, k, q_norm_w, k_norm_w, rope, cfg.norm_eps, true);
            q_packed = std::move(qf);
            k_packed = std::move(kf);
        } else {
            q = mx::fast::rms_norm(q, q_norm_w, cfg.norm_eps);
            k = mx::fast::rms_norm(k, k_norm_w, cfg.norm_eps);
            q = apply_3d_ntk_rope_fp32(q, rope);
            k = apply_3d_ntk_rope_fp32(k, rope);
            q_packed = pack(q);
            k_packed = pack(k);
        }

        const auto attn = mx::fast::scaled_dot_product_attention(
            q_packed, k_packed, pack(v), scale, -1, "", std::nullopt, std::nullopt);
        const auto attn_flat = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {l_img, h * dh});
        const std::string o_key = blk + ".self_attn.output_proj";
        sa_out = vf::image_proj::linear_auto(attn_flat, bw, o_key, bypasses_for(bypasses, o_key));
    }

    // 2. Cross-Attention (cached K/V + native MLX softmax sinks)
    Array ca_out(0.0f);
    {
        const std::string cq_key = blk + ".cross_attn.q_proj";
        const bool skip_h2 =
            anima_fused_quant_enabled() &&
            vf::image_proj::is_int8_convrot_layer(bw, cq_key) &&
            bypasses_for(bypasses, cq_key).empty();
        Array q(0.0f);
        if (skip_h2) {
            auto [x_after_sa, h2_qx] = gated_residual_layernorm_adaln_rotate_quantize_h256(
                state.x, mod.self_attn.gate, sa_out, mod.cross_attn.scale, mod.cross_attn.shift,
                cfg.norm_eps, trunk_dtype);
            state.x = std::move(x_after_sa);
            sa_out = Array(0.0f);
            q = mx::reshape(vf::image_proj::linear_w8a8(h2_qx, bw, cq_key, trunk_dtype, {}),
                            {l_img, h, dh});
        } else {
            auto [x_after_sa, h2] = gated_residual_layernorm_adaln_fused(
                state.x, mod.self_attn.gate, sa_out, mod.cross_attn.scale, mod.cross_attn.shift,
                cfg.norm_eps, trunk_dtype);
            state.x = std::move(x_after_sa);
            sa_out = Array(0.0f);
            q = mx::reshape(
                vf::image_proj::linear_auto(h2, bw, cq_key, bypasses_for(bypasses, cq_key)),
                {l_img, h, dh});
        }
        const auto& cq_norm_w = bw.get(blk + ".cross_attn.q_norm.weight");
        const auto& kv = cross_kv.layers[static_cast<size_t>(i)];
        Array q32(0.0f);
        if (anima_fused_rope_enabled() &&
            mx::default_device() == mx::Device::gpu &&
            q_norm_pack_fp32_supported(q, cq_norm_w)) {
            q32 = q_norm_pack_fp32_fused(q, cq_norm_w, cfg.norm_eps);
        } else {
            q = mx::fast::rms_norm(q, cq_norm_w, cfg.norm_eps);
            const auto q_packed = mx::transpose(mx::expand_dims(q, 0), {0, 2, 1, 3});
            q32 = q_packed.dtype() == mx::float32 ? q_packed : mx::astype(q_packed, mx::float32);
        }
        auto attn = mx::fast::scaled_dot_product_attention(
            q32, kv.k, kv.v, scale, -1, "", std::nullopt, sinks);
        const std::string co_key = blk + ".cross_attn.output_proj";
        if (anima_fused_quant_enabled() &&
            attn.dtype() != trunk_dtype &&
            vf::image_proj::is_int8_convrot_layer(bw, co_key) &&
            bypasses_for(bypasses, co_key).empty()) {
            const auto attn_flat_f32 =
                mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {l_img, h * dh});
            const auto co_qx = cross_attn_cast_rotate_quantize_h256(attn_flat_f32, trunk_dtype);
            ca_out = vf::image_proj::linear_w8a8(co_qx, bw, co_key, trunk_dtype, {});
        } else {
            if (attn.dtype() != trunk_dtype) {
                attn = mx::astype(attn, trunk_dtype);
            }
            const auto attn_flat = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {l_img, h * dh});
            ca_out = vf::image_proj::linear_auto(attn_flat, bw, co_key, bypasses_for(bypasses, co_key));
        }
    }

    // 3. Exact erf GELU FFN (zero bias) fused into next block or final norm
    {
        const std::string m1_key = blk + ".mlp.layer1";
        const std::string m2_key = blk + ".mlp.layer2";
        const bool skip_h3 =
            anima_fused_quant_enabled() &&
            vf::image_proj::is_int8_convrot_layer(bw, m1_key) &&
            bypasses_for(bypasses, m1_key).empty();
        Array m1_out(0.0f);
        if (skip_h3) {
            auto [x_after_ca, h3_qx] = gated_residual_layernorm_adaln_rotate_quantize_h256(
                state.x, mod.cross_attn.gate, ca_out, mod.mlp.scale, mod.mlp.shift,
                cfg.norm_eps, trunk_dtype);
            state.x = std::move(x_after_ca);
            ca_out = Array(0.0f);
            m1_out = vf::image_proj::linear_w8a8(h3_qx, bw, m1_key, trunk_dtype, {});
        } else {
            auto [x_after_ca, h3] = gated_residual_layernorm_adaln_fused(
                state.x, mod.cross_attn.gate, ca_out, mod.mlp.scale, mod.mlp.shift,
                cfg.norm_eps, trunk_dtype);
            state.x = std::move(x_after_ca);
            ca_out = Array(0.0f);
            m1_out = vf::image_proj::linear_auto(h3, bw, m1_key, bypasses_for(bypasses, m1_key));
        }
        Array ff(0.0f);
        if (anima_fused_quant_enabled() &&
            vf::image_proj::is_int8_convrot_layer(bw, m2_key) &&
            bypasses_for(bypasses, m2_key).empty()) {
            const auto ff_qx = exact_gelu_rotate_quantize_h256(m1_out);
            m1_out = Array(0.0f);
            ff = vf::image_proj::linear_w8a8(ff_qx, bw, m2_key, trunk_dtype, {});
        } else {
            const auto ff_mid = exact_gelu(m1_out);
            m1_out = Array(0.0f);
            ff = vf::image_proj::linear_auto(ff_mid, bw, m2_key, bypasses_for(bypasses, m2_key));
        }
        if (i + 1 < cfg.num_layers) {
            const auto& next = modulation.blocks[static_cast<size_t>(i) + 1].self_attn;
            if (next_can_skip_h1) {
                auto [x_next, h1_next_qx] = gated_residual_layernorm_adaln_rotate_quantize_h256(
                    state.x, mod.mlp.gate, ff, next.scale, next.shift, cfg.norm_eps, trunk_dtype);
                state.x = std::move(x_next);
                state.h1 = Array(0.0f);
                state.h1_qx = std::move(h1_next_qx);
                return {state.x, state.h1_qx->x_q, state.h1_qx->x_scale};
            }
            auto [x_next, h1_next] = gated_residual_layernorm_adaln_fused(
                state.x, mod.mlp.gate, ff, next.scale, next.shift, cfg.norm_eps, trunk_dtype);
            state.x = std::move(x_next);
            state.h1 = std::move(h1_next);
            state.h1_qx.reset();
            return {state.x, state.h1};
        }
        auto [x_final, h_out] = gated_residual_layernorm_adaln_fused(
            state.x, mod.mlp.gate, ff, modulation.final_scale, modulation.final_shift,
            cfg.norm_eps, trunk_dtype);
        state.x = std::move(x_final);
        if (h_final_out) {
            *h_final_out = std::move(h_out);
            return {*h_final_out};
        }
        return {std::move(h_out)};
    }
}

Array dit_forward_modulated(const Weights& w, const Array& latent_nchw,
                            const CrossKvCache& cross_kv, const Rope3DTable& rope,
                            const StepModulation& modulation, const DitConfig& cfg,
                            const AnimaLoraBypasses* bypasses = nullptr,
                            const AnimaDitLayerStream* stream = nullptr) {
    validate_dit_layer_stream(stream, cfg);
    const int lat_h = latent_nchw.shape(2);
    const int lat_w = latent_nchw.shape(3);
    const int h = cfg.num_heads;
    const int dh = cfg.head_dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(dh));

    const auto trunk_dtype = resolve_trunk_dtype(w, cfg, stream);
    const auto patches = patchify_latent_64(latent_nchw, cfg.patch_h, cfg.patch_w);
    const auto patches_typed = patches.dtype() == trunk_dtype ? patches : mx::astype(patches, trunk_dtype);
    Array x = vf::image_proj::linear_auto(
        patches_typed, w, "x_embedder.proj.1", bypasses_for(bypasses, "x_embedder.proj.1"));
    const int l_img = x.shape(0);

    std::optional<Array> sinks;
    if (cross_kv.use_sink && cross_kv.pad_tokens > 0) {
        sinks = mx::full({h}, std::log(static_cast<float>(cross_kv.pad_tokens)), mx::float32);
    }

    Array h_final(0.0f);
    if (cfg.num_layers == 0) {
        h_final = layernorm_adaln_fused(
            x, modulation.final_scale, modulation.final_shift, cfg.norm_eps, trunk_dtype);
    } else {
        const bool has_streamed = stream != nullptr && stream->resident_layers < cfg.num_layers;
        const auto is_streamed = [&](int layer) {
            return has_streamed && layer >= stream->resident_layers && layer < cfg.num_layers;
        };
        std::optional<Weights> streamed_block;
        std::optional<Weights> next_block;
        if (is_streamed(0)) {
            streamed_block.emplace(materialize_anima_streamed_block(w, *stream, 0));
            async_eval_weights(*streamed_block);
        }

        const Weights& block0_w = streamed_block ? *streamed_block : w;
        const auto& first = modulation.blocks.front().self_attn;
        AnimaBlockState state;
        state.x = std::move(x);
        if (anima_can_skip_h1(0, block0_w, bypasses)) {
            state.h1_qx = layernorm_adaln_rotate_quantize_h256(
                state.x, first.scale, first.shift, cfg.norm_eps, trunk_dtype);
        } else {
            state.h1 = layernorm_adaln_fused(state.x, first.scale, first.shift, cfg.norm_eps, trunk_dtype);
        }

        std::vector<Array> prev_eval;
        for (int i = 0; i < cfg.num_layers; ++i) {
            if (has_streamed) {
                if (is_streamed(i)) {
                    if (next_block) {
                        streamed_block = std::move(next_block);
                        next_block.reset();
                    } else if (!streamed_block) {
                        streamed_block.emplace(materialize_anima_streamed_block(w, *stream, i));
                    }
                } else {
                    streamed_block.reset();
                }
                if (is_streamed(i + 1)) {
                    if (!prev_eval.empty()) {
                        mx::eval(prev_eval);
                        prev_eval.clear();
                    }
                    next_block.emplace(materialize_anima_streamed_block(w, *stream, i + 1));
                    async_eval_weights(*next_block);
                }
            }
            const Weights& bw = streamed_block ? *streamed_block : w;
            const bool next_skip = (i + 1 < cfg.num_layers) &&
                anima_can_skip_h1(i + 1, next_block ? *next_block : w, bypasses);
            std::vector<Array> cur_eval = dit_forward_block_modulated(
                bw, i, state, cross_kv, sinks, rope, modulation, cfg, trunk_dtype,
                l_img, scale, bypasses, next_skip, &h_final);
            if (i + 1 < cfg.num_layers) {
                vf::async_eval(cur_eval);
                if (!prev_eval.empty()) {
                    mx::eval(prev_eval);
                }
                prev_eval = std::move(cur_eval);
            } else if (has_streamed) {
                mx::eval(h_final);
                streamed_block.reset();
            }
        }
        prev_eval.clear();
    }
    const auto out_tokens = vf::image_proj::linear_auto(
        h_final, w, "final_layer.linear", bypasses_for(bypasses, "final_layer.linear"));
    const auto out_f32 = out_tokens.dtype() == mx::float32 ? out_tokens : mx::astype(out_tokens, mx::float32);
    return unpatchify_latent_asymmetric(out_f32, cfg.latent_channels, lat_h, lat_w, cfg.patch_h, cfg.patch_w);
}

std::pair<Array, Array> dit_forward_pair_modulated(const Weights& w, const Array& latent_nchw,
                                                   const CrossKvCache& cond_kv,
                                                   const CrossKvCache& uncond_kv,
                                                   const Rope3DTable& rope,
                                                   const StepModulation& modulation,
                                                   const DitConfig& cfg,
                                                   const AnimaLoraBypasses* bypasses = nullptr,
                                                   const AnimaDitLayerStream* stream = nullptr) {
    if (stream != nullptr && stream->resident_layers < cfg.num_layers && cfg.num_layers > 0 &&
        anima_stream_shared_block_enabled()) {
        validate_dit_layer_stream(stream, cfg);
        const int lat_h = latent_nchw.shape(2);
        const int lat_w = latent_nchw.shape(3);
        const int h = cfg.num_heads;
        const int dh = cfg.head_dim;
        const float scale = 1.0f / std::sqrt(static_cast<float>(dh));

        const auto trunk_dtype = resolve_trunk_dtype(w, cfg, stream);
        const auto patches = patchify_latent_64(latent_nchw, cfg.patch_h, cfg.patch_w);
        const auto patches_typed = patches.dtype() == trunk_dtype ? patches : mx::astype(patches, trunk_dtype);
        const Array x0 = vf::image_proj::linear_auto(
            patches_typed, w, "x_embedder.proj.1", bypasses_for(bypasses, "x_embedder.proj.1"));
        const int l_img = x0.shape(0);

        std::optional<Array> sinks_cond;
        if (cond_kv.use_sink && cond_kv.pad_tokens > 0) {
            sinks_cond = mx::full({h}, std::log(static_cast<float>(cond_kv.pad_tokens)), mx::float32);
        }
        std::optional<Array> sinks_uncond;
        if (uncond_kv.use_sink && uncond_kv.pad_tokens > 0) {
            sinks_uncond = mx::full({h}, std::log(static_cast<float>(uncond_kv.pad_tokens)), mx::float32);
        }

        const auto is_streamed = [&](int layer) {
            return layer >= stream->resident_layers && layer < cfg.num_layers;
        };
        std::optional<Weights> streamed_block;
        std::optional<Weights> next_block;
        if (is_streamed(0)) {
            streamed_block.emplace(materialize_anima_streamed_block(w, *stream, 0));
            async_eval_weights(*streamed_block);
        }

        const Weights& block0_w = streamed_block ? *streamed_block : w;
        const auto& first = modulation.blocks.front().self_attn;
        AnimaBlockState cond_state;
        AnimaBlockState uncond_state;
        cond_state.x = x0;
        uncond_state.x = x0;
        if (anima_can_skip_h1(0, block0_w, bypasses)) {
            const auto h1_qx0 = layernorm_adaln_rotate_quantize_h256(
                x0, first.scale, first.shift, cfg.norm_eps, trunk_dtype);
            cond_state.h1_qx = h1_qx0;
            uncond_state.h1_qx = h1_qx0;
        } else {
            const Array h1_0 = layernorm_adaln_fused(x0, first.scale, first.shift, cfg.norm_eps, trunk_dtype);
            cond_state.h1 = h1_0;
            uncond_state.h1 = h1_0;
        }

        Array h_final_cond(0.0f);
        Array h_final_uncond(0.0f);
        std::vector<Array> prev_eval;
        for (int i = 0; i < cfg.num_layers; ++i) {
            if (is_streamed(i)) {
                if (next_block) {
                    streamed_block = std::move(next_block);
                    next_block.reset();
                } else if (!streamed_block) {
                    streamed_block.emplace(materialize_anima_streamed_block(w, *stream, i));
                }
            } else {
                streamed_block.reset();
            }
            if (is_streamed(i + 1)) {
                if (!prev_eval.empty()) {
                    mx::eval(prev_eval);
                    prev_eval.clear();
                }
                next_block.emplace(materialize_anima_streamed_block(w, *stream, i + 1));
                async_eval_weights(*next_block);
            }
            const Weights& bw = streamed_block ? *streamed_block : w;
            const bool next_skip = (i + 1 < cfg.num_layers) &&
                anima_can_skip_h1(i + 1, next_block ? *next_block : w, bypasses);

            std::vector<Array> cond_eval = dit_forward_block_modulated(
                bw, i, cond_state, cond_kv, sinks_cond, rope, modulation, cfg, trunk_dtype,
                l_img, scale, bypasses, next_skip, &h_final_cond);
            if (is_streamed(i)) {
                mx::eval(cond_eval);
            } else if (i + 1 < cfg.num_layers) {
                vf::async_eval(cond_eval);
            }
            std::vector<Array> uncond_eval = dit_forward_block_modulated(
                bw, i, uncond_state, uncond_kv, sinks_uncond, rope, modulation, cfg, trunk_dtype,
                l_img, scale, bypasses, next_skip, &h_final_uncond);

            if (is_streamed(i)) {
                mx::eval(uncond_eval);
                if (i + 1 == cfg.num_layers) {
                    streamed_block.reset();
                }
            } else if (i + 1 < cfg.num_layers) {
                vf::async_eval(uncond_eval);
                if (!prev_eval.empty()) {
                    mx::eval(prev_eval);
                }
                cond_eval.insert(cond_eval.end(),
                                 std::make_move_iterator(uncond_eval.begin()),
                                 std::make_move_iterator(uncond_eval.end()));
                prev_eval = std::move(cond_eval);
            } else {
                mx::eval(h_final_cond, h_final_uncond);
                streamed_block.reset();
            }
        }
        prev_eval.clear();

        const auto final_bypasses = bypasses_for(bypasses, "final_layer.linear");
        const auto out_cond = vf::image_proj::linear_auto(
            h_final_cond, w, "final_layer.linear", final_bypasses);
        const auto out_cond_f32 = out_cond.dtype() == mx::float32 ? out_cond : mx::astype(out_cond, mx::float32);
        auto v_cond = unpatchify_latent_asymmetric(
            out_cond_f32, cfg.latent_channels, lat_h, lat_w, cfg.patch_h, cfg.patch_w);

        const auto out_uncond = vf::image_proj::linear_auto(
            h_final_uncond, w, "final_layer.linear", final_bypasses);
        const auto out_uncond_f32 =
            out_uncond.dtype() == mx::float32 ? out_uncond : mx::astype(out_uncond, mx::float32);
        auto v_uncond = unpatchify_latent_asymmetric(
            out_uncond_f32, cfg.latent_channels, lat_h, lat_w, cfg.patch_h, cfg.patch_w);
        return {std::move(v_cond), std::move(v_uncond)};
    }

    auto v_cond = dit_forward_modulated(
        w, latent_nchw, cond_kv, rope, modulation, cfg, bypasses, stream);
    if (stream != nullptr && stream->resident_layers < cfg.num_layers) {
        mx::eval(v_cond);
    } else {
        vf::async_eval(v_cond);
    }
    auto v_uncond = dit_forward_modulated(
        w, latent_nchw, uncond_kv, rope, modulation, cfg, bypasses, stream);
    return {std::move(v_cond), std::move(v_uncond)};
}

// Canonicalizes a LoRA target base path (without .lora_A/.lora_B/.alpha suffix)
// into a canonical weight key (ending in .weight). Returns empty string if unknown.
std::string canonicalize_lora_target(std::string_view raw_target) {
    std::string_view k = strip_known_prefix(raw_target);
    if (starts_with(k, "llm_adapter.")) {
        std::string_view sub = k.substr(12);
        return canonicalize_adapter_key(std::string(sub) + ".weight");
    }
    if (auto dit = canonicalize_dit_key(std::string(k) + ".weight"); !dit.empty()) {
        return dit;
    }
    if (auto cond = canonicalize_adapter_key(std::string(k) + ".weight"); !cond.empty()) {
        return cond;
    }
    return {};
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

void write_error(char* error, size_t capacity, const char* msg) {
    if (error && capacity > 0) {
        std::snprintf(error, capacity, "%s", msg ? msg : "Unknown Anima error");
    }
}

vf::image_text::Qwen3TextConfig load_qwen3_text_config(const std::filesystem::path& path) {
    vf::image_text::Qwen3TextConfig qcfg{};
    qcfg.apply_final_norm = true;
    if (!std::filesystem::is_directory(path)) {
        return qcfg;
    }
    const auto cfg_path = path / "config.json";
    if (!std::filesystem::is_regular_file(cfg_path)) {
        return qcfg;
    }
    std::ifstream in(cfg_path);
    if (!in) {
        return qcfg;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string json = ss.str();
    if (auto v = find_json_int(json, "num_hidden_layers"); v && *v > 0) {
        qcfg.num_layers = *v;
    }
    if (auto v = find_json_int(json, "hidden_size"); v && *v > 0) {
        qcfg.hidden_size = *v;
    }
    if (auto v = find_json_int(json, "intermediate_size"); v && *v > 0) {
        qcfg.ffn_size = *v;
    }
    if (auto v = find_json_int(json, "num_attention_heads"); v && *v > 0) {
        qcfg.num_heads = *v;
    }
    if (auto v = find_json_int(json, "num_key_value_heads"); v && *v > 0) {
        qcfg.num_kv_heads = *v;
    }
    if (auto v = find_json_int(json, "head_dim"); v && *v > 0) {
        qcfg.head_dim = *v;
    }
    return qcfg;
}

constexpr int kTextEncodeResidentLayersPerTick = 4;
constexpr int kTextEncodeStreamedLayersPerTick = 1;
constexpr int kPrepareModLayersPerTick = 4;
constexpr int kPrepareCrossKvLayersPerTick = 4;
constexpr int kWarmResidentLayersPerTick = 1;

struct AnimaPrepareState {
    enum class Phase {
        InitAndLoad,
        PrecomputeModulations,
        PrecomputeCrossKv,
    };

    Phase phase = Phase::InitAndLoad;
    int hp = 0;
    int wp = 0;
    size_t completed_ticks = 0;

    bool mod_initialized = false;
    int mod_next_layer = 0;
    std::vector<TimestepCond> mod_conds;

    bool kv_initialized = false;
    int kv_next_layer = 0;
    int pos_t_ctx = 0;
    int neg_t_ctx = 0;
    std::optional<Array> pos_ctx;
    std::optional<Array> neg_ctx;
    std::optional<vf::image_proj::RotatedQuantActivation> pos_ctx_qx;
    std::optional<vf::image_proj::RotatedQuantActivation> neg_ctx_qx;
};

struct AnimaWarmState {
    int resident_layers = 0;
    int next_layer = 0;
    int prefetched_layer = -1;
    bool non_block_warmed = false;
};

class AnimaRun {
public:
    enum class Stage {
        EncodeText,
        EncodeConditioner,
        PrepareDit,
        WarmResidentDit,
        DenoiseStep,
        DecodeVae,
        Done,
        Failed,
    };

    explicit AnimaRun(const VfAnimaRequest& req)
        : text_encoder_(req.text_encoder),
          conditioner_((req.conditioner && req.conditioner[0] != '\0') ? req.conditioner : req.transformer),
          transformer_(req.transformer),
          vae_(req.vae),
          noise_file_(req.noise_file ? req.noise_file : ""),
          dump_stages_dir_(req.dump_stages_dir ? req.dump_stages_dir : ""),
          dump_(!dump_stages_dir_.empty()),
          pos_qwen_ids_(req.pos_qwen_ids, req.pos_qwen_ids + req.pos_qwen_len),
          pos_qwen_mask_(req.pos_qwen_mask, req.pos_qwen_mask + req.pos_qwen_len),
          pos_t5_ids_(req.pos_t5_ids, req.pos_t5_ids + req.pos_t5_len),
          pos_t5_mask_(req.pos_t5_mask, req.pos_t5_mask + req.pos_t5_len),
          sigmas_(req.sigmas, req.sigmas + req.sigma_count),
          num_steps_(req.sigma_count - 1),
          sampler_kind_(req.sampler_kind),
          cfg_scale_(req.cfg_scale),
          use_cfg_(std::fabs(req.cfg_scale - 1.0f) > 1e-6f),
          width_(req.width),
          height_(req.height),
          seed_(req.seed) {
        if (use_cfg_) {
            neg_qwen_ids_.assign(req.neg_qwen_ids, req.neg_qwen_ids + req.neg_qwen_len);
            neg_qwen_mask_.assign(req.neg_qwen_mask, req.neg_qwen_mask + req.neg_qwen_len);
            neg_t5_ids_.assign(req.neg_t5_ids, req.neg_t5_ids + req.neg_t5_len);
            neg_t5_mask_.assign(req.neg_t5_mask, req.neg_t5_mask + req.neg_t5_len);
        }
        if (sampler_kind_ == 1) {
            er_sde_coeffs_.assign(req.er_sde_coeffs, req.er_sde_coeffs + num_steps_);
        }
        loras_.reserve(req.lora_count);
        for (size_t i = 0; i < req.lora_count; ++i) {
            loras_.emplace_back(req.lora_paths[i], req.lora_scales[i]);
        }
        receipt_.steps = num_steps_;
    }

    ~AnimaRun() {
        release_all();
    }

    AnimaRun(const AnimaRun&) = delete;
    AnimaRun& operator=(const AnimaRun&) = delete;

    void release_all() noexcept {
        text_encoder_state_.reset();
        prepare_state_.reset();
        warm_state_.reset();
        deferred_dense_.clear();
        pos_qwen_.reset();
        neg_qwen_.reset();
        pos_cond_.reset();
        neg_cond_.reset();
        latents_.reset();
        dit_stream_.reset();
        dit_weights_.reset();
        dit_bypasses_.layers.clear();
        step_modulations_.clear();
        pos_kv_.reset();
        neg_kv_.reset();
        rope_.reset();
        prev_d1_.reset();
        prev_d2_.reset();
        stage_dump_.clear();
        std::vector<uint8_t>{}.swap(rgb8_host_);
        try {
            vf::sync_current_thread_streams();
        } catch (...) {}
        try {
            mx::clear_cache();
        } catch (...) {}
    }

    VfAnimaRunStep step() {
        using Clock = std::chrono::steady_clock;
        vf::set_default_device(mx::Device::gpu);
        if (stage_ == Stage::Done) {
            return VfAnimaRunStep{VF_ANIMA_STAGE_DONE, true, num_steps_, num_steps_};
        }
        if (stage_ == Stage::Failed) {
            throw std::runtime_error("Anima run already failed");
        }
        if (!started_) {
            started_at_ = Clock::now();
            started_ = true;
        }

        try {
            switch (stage_) {
            case Stage::EncodeText:
                return run_encode_text();
            case Stage::EncodeConditioner:
                return run_encode_conditioner();
            case Stage::PrepareDit:
                return run_prepare_dit();
            case Stage::WarmResidentDit:
                return run_warm_resident_dit();
            case Stage::DenoiseStep:
                return run_denoise_step();
            case Stage::DecodeVae:
                return run_decode_vae();
            case Stage::Done:
                return VfAnimaRunStep{VF_ANIMA_STAGE_DONE, true, num_steps_, num_steps_};
            case Stage::Failed:
                throw std::runtime_error("Anima run already failed");
            }
        } catch (...) {
            stage_ = Stage::Failed;
            release_all();
            throw;
        }
        return VfAnimaRunStep{VF_ANIMA_STAGE_DONE, true, num_steps_, num_steps_};
    }

    std::vector<uint8_t> take_rgb8(uint32_t& out_width, uint32_t& out_height) {
        if (stage_ != Stage::Done || rgb8_host_.empty()) {
            throw std::runtime_error("Anima run has no available RGB8 frame");
        }
        out_width = static_cast<uint32_t>(width_);
        out_height = static_cast<uint32_t>(height_);
        std::vector<uint8_t> out;
        out.swap(rgb8_host_);
        return out;
    }

    void write_png(const std::string& output_path) {
        using Clock = std::chrono::steady_clock;
        if (stage_ != Stage::Done || rgb8_host_.empty()) {
            throw std::runtime_error("Anima run has no available RGB8 frame to write");
        }
        const auto t0 = Clock::now();
        vf::write_png_rgb8(output_path, vf::Rgb8ImageView{
            .data = rgb8_host_.data(),
            .width = width_,
            .height = height_,
        });
        const auto now = Clock::now();
        receipt_.decode_seconds += std::chrono::duration<double>(now - t0).count();
        if (started_) {
            receipt_.total_seconds = std::chrono::duration<double>(now - started_at_).count();
        }
    }

    const VfAnimaReceipt& receipt() const noexcept {
        return receipt_;
    }

    const std::optional<Weights>& dit_weights() const noexcept {
        return dit_weights_;
    }

    const std::optional<AnimaDitLayerStream>& dit_stream() const noexcept {
        return dit_stream_;
    }

    const AnimaLoraBypasses& dit_bypasses() const noexcept {
        return dit_bypasses_;
    }

    const AnimaDeferredDenseLoraMap& deferred_dense() const noexcept {
        return deferred_dense_;
    }

    int resident_dit_layers() const noexcept {
        return resident_dit_layers_;
    }

private:
    static size_t ceil_div_layers(int layers, int per_tick) noexcept {
        if (layers <= 0) {
            return 1;
        }
        return static_cast<size_t>((layers + per_tick - 1) / per_tick);
    }

    VfAnimaRunStep run_encode_text() {
        using Clock = std::chrono::steady_clock;
        const auto t0 = Clock::now();
        if (!text_encoder_state_) {
            if (dump_) {
                std::vector<int32_t> q_ids(pos_qwen_ids_.size());
                for (size_t i = 0; i < pos_qwen_ids_.size(); ++i) {
                    q_ids[i] = static_cast<int32_t>(pos_qwen_ids_[i]);
                }
                std::vector<int32_t> t_ids(pos_t5_ids_.size());
                for (size_t i = 0; i < pos_t5_ids_.size(); ++i) {
                    t_ids[i] = static_cast<int32_t>(pos_t5_ids_[i]);
                }
                stage_dump_.emplace(
                    "qwen_ids",
                    Array(q_ids.data(), {static_cast<int>(pos_qwen_ids_.size())}, mx::int32));
                stage_dump_.emplace(
                    "t5_ids",
                    Array(t_ids.data(), {static_cast<int>(pos_t5_ids_.size())}, mx::int32));
            }
            const auto& path = text_encoder_.check();
            const auto qcfg = load_qwen3_text_config(path);
            std::vector<vf::image_text::Qwen3EncodeRequest> reqs;
            reqs.reserve(use_cfg_ ? 2u : 1u);
            reqs.push_back(vf::image_text::Qwen3EncodeRequest{
                .token_ids = std::span<const uint32_t>(pos_qwen_ids_.data(), pos_qwen_ids_.size()),
                .positions = std::nullopt,
            });
            if (use_cfg_) {
                reqs.push_back(vf::image_text::Qwen3EncodeRequest{
                    .token_ids = std::span<const uint32_t>(neg_qwen_ids_.data(), neg_qwen_ids_.size()),
                    .positions = std::nullopt,
                });
            }
            const std::array<int, 1> last_tap{qcfg.num_layers};
            text_encoder_state_ = std::make_unique<vf::image_text::Qwen3BatchEncoder>(
                path, reqs, last_tap, qcfg);
            size_t te_bytes = 0;
            std::error_code ec;
            if (std::filesystem::is_regular_file(path, ec)) {
                te_bytes = static_cast<size_t>(std::filesystem::file_size(path, ec));
            } else if (std::filesystem::is_directory(path, ec)) {
                for (const auto& entry : std::filesystem::directory_iterator(path, ec)) {
                    if (entry.is_regular_file(ec) && entry.path().extension() == ".safetensors") {
                        te_bytes = sat_add(te_bytes, static_cast<size_t>(entry.file_size(ec)));
                    }
                }
            }
            const bool te_streamed = vf::image_text::should_stream_qwen3_text_encoder(
                te_bytes,
                static_cast<size_t>(vf::gpu_working_set_bytes()),
                0);
            text_encoder_layers_per_tick_ = te_streamed
                ? kTextEncodeStreamedLayersPerTick
                : kTextEncodeResidentLayersPerTick;
        }

        const bool te_done = text_encoder_state_->step(text_encoder_layers_per_tick_);
        const size_t total_layers =
            static_cast<size_t>(std::max(text_encoder_state_->num_layers(), 0));
        if (!te_done) {
            const size_t done_layers =
                static_cast<size_t>(std::max(text_encoder_state_->next_layer(), 0));
            receipt_.encode_seconds += std::chrono::duration<double>(Clock::now() - t0).count();
            return VfAnimaRunStep{VF_ANIMA_STAGE_ENCODE_TEXT, false, done_layers, total_layers};
        }

        auto batch_taps = text_encoder_state_->take_results();
        pos_qwen_.emplace(std::move(batch_taps[0][0]));
        if (use_cfg_) {
            neg_qwen_.emplace(std::move(batch_taps[1][0]));
            mx::eval(*pos_qwen_, *neg_qwen_);
        } else {
            mx::eval(*pos_qwen_);
        }
        text_encoder_.check();
        text_encoder_state_.reset();
        vf::sync_current_thread_streams();
        mx::clear_cache();

        if (dump_) {
            stage_dump_.emplace("qwen_hidden", mx::astype(*pos_qwen_, mx::float32));
        }
        receipt_.encode_seconds += std::chrono::duration<double>(Clock::now() - t0).count();
        stage_ = Stage::EncodeConditioner;
        return VfAnimaRunStep{VF_ANIMA_STAGE_ENCODE_TEXT, false, total_layers, total_layers};
    }

    VfAnimaRunStep run_encode_conditioner() {
        using Clock = std::chrono::steady_clock;
        const auto t0 = Clock::now();
        {
            ConditionerConfig ccfg{};
            Weights cw = load_conditioner_weights(conditioner_.check(), ccfg);
            receipt_.conditioner_layers = ccfg.num_layers;
            AnimaLoraBypasses cond_bypasses;
            for (const auto& [lora, scale] : loras_) {
                apply_lora_file(cw, lora.check(), scale, LoraDomain::LlmAdapter, &cond_bypasses);
            }
            const auto* cond_bp = cond_bypasses.empty() ? nullptr : &cond_bypasses;
            pos_cond_.emplace(run_conditioner(
                cw, *pos_qwen_, pos_qwen_mask_, pos_t5_ids_, pos_t5_mask_, ccfg, cond_bp));
            if (use_cfg_) {
                neg_cond_.emplace(run_conditioner(
                    cw, *neg_qwen_, neg_qwen_mask_, neg_t5_ids_, neg_t5_mask_, ccfg, cond_bp));
                mx::eval(*pos_cond_, *neg_cond_);
            } else {
                mx::eval(*pos_cond_);
            }
            conditioner_.check();
            for (const auto& [lora, scale] : loras_) {
                lora.check();
            }
        }
        pos_qwen_.reset();
        neg_qwen_.reset();
        vf::sync_current_thread_streams();
        mx::clear_cache();

        if (dump_) {
            stage_dump_.emplace("conditioner_out", mx::astype(*pos_cond_, mx::float32));
        }
        receipt_.encode_seconds += std::chrono::duration<double>(Clock::now() - t0).count();
        stage_ = Stage::PrepareDit;
        return VfAnimaRunStep{VF_ANIMA_STAGE_ENCODE_CONDITIONER, false, 1, 1};
    }

    VfAnimaRunStep run_prepare_dit() {
        using Clock = std::chrono::steady_clock;
        const auto t0 = Clock::now();
        if (!prepare_state_) {
            prepare_state_ = std::make_unique<AnimaPrepareState>();
        }
        auto& st = *prepare_state_;

        if (st.phase == AnimaPrepareState::Phase::InitAndLoad) {
            const int lat_h = height_ / 8;
            const int lat_w = width_ / 8;
            latents_.emplace(load_initial_noise(
                noise_file_.empty() ? nullptr : noise_file_.c_str(), seed_, 16, lat_h, lat_w));
            mx::eval(*latents_);
            if (dump_) {
                stage_dump_.emplace("initial_noise", *latents_);
            }

            dit_cfg_ = DitConfig{};
            dit_weights_.emplace(load_dit_weights(transformer_.check(), dit_cfg_));
            receipt_.dit_layers = dit_cfg_.num_layers;
            dit_bypasses_.layers.clear();
            dit_stream_.reset();
            deferred_dense_.clear();
            for (const auto& [lora, scale] : loras_) {
                apply_lora_file(*dit_weights_, lora.check(), scale, LoraDomain::Dit,
                                &dit_bypasses_, &deferred_dense_);
            }
            st.hp = lat_h / dit_cfg_.patch_h;
            st.wp = lat_w / dit_cfg_.patch_w;
            rope_.emplace(build_3d_ntk_rope(st.hp, st.wp, dit_cfg_));
            mx::eval(rope_->cos, rope_->sin);

            st.phase = AnimaPrepareState::Phase::PrecomputeModulations;
            st.completed_ticks += 1;
            const size_t rem_mod = ceil_div_layers(dit_cfg_.num_layers, kPrepareModLayersPerTick);
            const size_t rem_kv = ceil_div_layers(dit_cfg_.num_layers, kPrepareCrossKvLayersPerTick);
            const size_t total_ticks = st.completed_ticks + rem_mod + rem_kv;
            receipt_.denoise_seconds += std::chrono::duration<double>(Clock::now() - t0).count();
            return VfAnimaRunStep{VF_ANIMA_STAGE_PREPARE_DIT, false, st.completed_ticks, total_ticks};
        }

        auto& dw = *dit_weights_;
        if (st.phase == AnimaPrepareState::Phase::PrecomputeModulations) {
            if (!st.mod_initialized) {
                const auto trunk_dtype = vf::image_proj::infer_activation_dtype(
                    dw.get("blocks.0.self_attn.q_proj.weight"));
                if (step_modulation_bytes(num_steps_, dit_cfg_, trunk_dtype) >=
                    adaln_projection_bytes(dw)) {
                    step_modulations_.clear();
                    st.mod_initialized = true;
                    st.phase = AnimaPrepareState::Phase::PrecomputeCrossKv;
                    st.completed_ticks += 1;
                    const size_t rem_kv =
                        ceil_div_layers(dit_cfg_.num_layers, kPrepareCrossKvLayersPerTick);
                    receipt_.denoise_seconds +=
                        std::chrono::duration<double>(Clock::now() - t0).count();
                    return VfAnimaRunStep{
                        VF_ANIMA_STAGE_PREPARE_DIT, false, st.completed_ticks,
                        st.completed_ticks + rem_kv};
                }
                const auto active_sigmas = std::span(sigmas_).first(num_steps_);
                st.mod_conds.clear();
                st.mod_conds.reserve(active_sigmas.size());
                std::vector<Array> pending;
                pending.reserve(active_sigmas.size() * 2);
                for (const float sigma : active_sigmas) {
                    st.mod_conds.push_back(
                        compute_timestep_cond(dw, sigma, dit_cfg_, trunk_dtype, &dit_bypasses_));
                    pending.push_back(st.mod_conds.back().t_lora);
                    pending.push_back(st.mod_conds.back().silu_et);
                }
                mx::eval(pending);
                erase_projection(dw, dit_bypasses_, "t_embedder.1.linear_1");
                erase_projection(dw, dit_bypasses_, "t_embedder.1.linear_2");
                dw.tensors.erase("t_embedding_norm.weight");
                step_modulations_.assign(num_steps_, StepModulation{});
                st.mod_next_layer = 0;
                st.mod_initialized = true;
            }

            const int end_layer =
                std::min(st.mod_next_layer + kPrepareModLayersPerTick, dit_cfg_.num_layers);
            std::vector<Array> pending;
            for (int i = st.mod_next_layer; i < end_layer; ++i) {
                pending.clear();
                for (size_t k = 0; k < step_modulations_.size(); ++k) {
                    step_modulations_[k].blocks.push_back(compute_block_modulation(
                        dw, st.mod_conds[k], i, dit_cfg_.hidden_size, &dit_bypasses_));
                    const auto& block = step_modulations_[k].blocks.back();
                    for (const auto* triple : {&block.self_attn, &block.cross_attn, &block.mlp}) {
                        pending.insert(pending.end(), {triple->shift, triple->scale, triple->gate});
                    }
                }
                mx::eval(pending);
                const std::string prefix = "blocks." + std::to_string(i) + ".adaln_modulation_";
                for (const char* part : {"self_attn", "cross_attn", "mlp"}) {
                    erase_projection(dw, dit_bypasses_, prefix + part + ".1");
                    erase_projection(dw, dit_bypasses_, prefix + part + ".2");
                }
            }
            st.mod_next_layer = end_layer;

            if (st.mod_next_layer >= dit_cfg_.num_layers) {
                pending.clear();
                for (size_t k = 0; k < step_modulations_.size(); ++k) {
                    std::tie(step_modulations_[k].final_scale, step_modulations_[k].final_shift) =
                        compute_final_scale_shift(
                            dw, st.mod_conds[k], dit_cfg_.hidden_size, &dit_bypasses_);
                    pending.insert(pending.end(),
                                   {step_modulations_[k].final_scale,
                                    step_modulations_[k].final_shift});
                }
                mx::eval(pending);
                erase_projection(dw, dit_bypasses_, "final_layer.adaln_modulation.1");
                erase_projection(dw, dit_bypasses_, "final_layer.adaln_modulation.2");
                st.mod_conds.clear();
                st.phase = AnimaPrepareState::Phase::PrecomputeCrossKv;
            }
            mx::clear_cache();

            st.completed_ticks += 1;
            const size_t rem_mod = st.mod_next_layer < dit_cfg_.num_layers
                ? ceil_div_layers(dit_cfg_.num_layers - st.mod_next_layer, kPrepareModLayersPerTick)
                : 0;
            const size_t rem_kv = ceil_div_layers(dit_cfg_.num_layers, kPrepareCrossKvLayersPerTick);
            const size_t total_ticks = st.completed_ticks + rem_mod + rem_kv;
            receipt_.denoise_seconds += std::chrono::duration<double>(Clock::now() - t0).count();
            return VfAnimaRunStep{VF_ANIMA_STAGE_PREPARE_DIT, false, st.completed_ticks, total_ticks};
        }

        // Phase::PrecomputeCrossKv
        if (!st.kv_initialized) {
            const bool use_sink = anima_sink_enabled();
            const auto trunk_dtype = vf::image_proj::infer_activation_dtype(
                dw.get("blocks.0.cross_attn.k_proj.weight"));
            auto prepare_ctx = [&](const Array& context_valid, CrossKvCache& cache) -> Array {
                const int t_valid = context_valid.shape(0);
                cache.valid_tokens = t_valid;
                cache.use_sink = use_sink;
                Array ctx = context_valid.dtype() == trunk_dtype
                    ? context_valid
                    : mx::astype(context_valid, trunk_dtype);
                const int pad_needed = std::max(0, dit_cfg_.context_pad_len - t_valid);
                if (use_sink) {
                    cache.pad_tokens = pad_needed;
                } else {
                    cache.pad_tokens = 0;
                    if (pad_needed > 0) {
                        const auto zeros =
                            mx::zeros({pad_needed, context_valid.shape(1)}, trunk_dtype);
                        ctx = mx::concatenate({ctx, zeros}, 0);
                    }
                }
                cache.layers.resize(static_cast<size_t>(dit_cfg_.num_layers));
                return ctx;
            };

            pos_kv_.emplace();
            st.pos_ctx.emplace(prepare_ctx(*pos_cond_, *pos_kv_));
            if (use_cfg_) {
                neg_kv_.emplace();
                st.neg_ctx.emplace(prepare_ctx(*neg_cond_, *neg_kv_));
            } else {
                neg_kv_.reset();
                st.neg_ctx.reset();
            }

            bool any_convrot = false;
            for (int i = 0; i < dit_cfg_.num_layers; ++i) {
                const std::string blk = "blocks." + std::to_string(i);
                if (vf::image_proj::is_int8_convrot_layer(dw, blk + ".cross_attn.k_proj") ||
                    vf::image_proj::is_int8_convrot_layer(dw, blk + ".cross_attn.v_proj")) {
                    any_convrot = true;
                    break;
                }
            }
            if (any_convrot) {
                st.pos_ctx_qx = vf::image_proj::rotate_quantize_h256(*st.pos_ctx);
                if (st.neg_ctx.has_value()) {
                    st.neg_ctx_qx = vf::image_proj::rotate_quantize_h256(*st.neg_ctx);
                }
            }
            st.pos_t_ctx = st.pos_ctx->shape(0);
            st.neg_t_ctx = st.neg_ctx.has_value() ? st.neg_ctx->shape(0) : 0;
            st.kv_next_layer = 0;
            st.kv_initialized = true;
        }

        const int h = dit_cfg_.num_heads;
        const int dh = dit_cfg_.head_dim;
        const auto* pos_qx_ptr = st.pos_ctx_qx ? &*st.pos_ctx_qx : nullptr;
        const auto* neg_qx_ptr = st.neg_ctx_qx ? &*st.neg_ctx_qx : nullptr;
        const auto* bp_ptr = dit_bypasses_.empty() ? nullptr : &dit_bypasses_;
        auto project_layer = [&](const Array& ctx,
                                 const vf::image_proj::RotatedQuantActivation* qx,
                                 int t_ctx, const std::string& blk, CrossKvLayer& out) {
            const std::string k_key = blk + ".cross_attn.k_proj";
            const std::string v_key = blk + ".cross_attn.v_proj";
            auto k = mx::reshape(
                vf::image_proj::linear_auto_shared(ctx, qx, dw, k_key, bypasses_for(bp_ptr, k_key)),
                {t_ctx, h, dh});
            k = mx::fast::rms_norm(k, dw.get(blk + ".cross_attn.k_norm.weight"), dit_cfg_.norm_eps);
            const auto v = mx::reshape(
                vf::image_proj::linear_auto_shared(ctx, qx, dw, v_key, bypasses_for(bp_ptr, v_key)),
                {t_ctx, h, dh});
            auto k_t = mx::transpose(mx::expand_dims(k, 0), {0, 2, 1, 3});
            auto v_t = mx::transpose(mx::expand_dims(v, 0), {0, 2, 1, 3});
            out.k = k_t.dtype() == mx::float32 ? std::move(k_t) : mx::astype(k_t, mx::float32);
            out.v = v_t.dtype() == mx::float32 ? std::move(v_t) : mx::astype(v_t, mx::float32);
        };

        const int end_layer =
            std::min(st.kv_next_layer + kPrepareCrossKvLayersPerTick, dit_cfg_.num_layers);
        for (int i = st.kv_next_layer; i < end_layer; ++i) {
            const std::string blk = "blocks." + std::to_string(i);
            auto& pos_layer = pos_kv_->layers[static_cast<size_t>(i)];
            project_layer(*st.pos_ctx, pos_qx_ptr, st.pos_t_ctx, blk, pos_layer);
            if (neg_kv_.has_value()) {
                auto& neg_layer = neg_kv_->layers[static_cast<size_t>(i)];
                project_layer(*st.neg_ctx, neg_qx_ptr, st.neg_t_ctx, blk, neg_layer);
                mx::eval(pos_layer.k, pos_layer.v, neg_layer.k, neg_layer.v);
            } else {
                mx::eval(pos_layer.k, pos_layer.v);
            }
            erase_projection(dw, dit_bypasses_, blk + ".cross_attn.k_proj");
            erase_projection(dw, dit_bypasses_, blk + ".cross_attn.v_proj");
            dw.tensors.erase(blk + ".cross_attn.k_norm.weight");
        }
        st.kv_next_layer = end_layer;

        if (st.kv_next_layer < dit_cfg_.num_layers) {
            mx::clear_cache();
            st.completed_ticks += 1;
            const size_t rem_kv =
                ceil_div_layers(dit_cfg_.num_layers - st.kv_next_layer, kPrepareCrossKvLayersPerTick);
            receipt_.denoise_seconds += std::chrono::duration<double>(Clock::now() - t0).count();
            return VfAnimaRunStep{
                VF_ANIMA_STAGE_PREPARE_DIT, false, st.completed_ticks, st.completed_ticks + rem_kv};
        }

        // Final PrepareDit tick: release conditioner outputs, plan residency, and split streamed suffix.
        st.pos_ctx.reset();
        st.neg_ctx.reset();
        st.pos_ctx_qx.reset();
        st.neg_ctx_qx.reset();
        pos_cond_.reset();
        neg_cond_.reset();

        size_t extra_resident_bytes = sat_add(rope_->cos.nbytes(), rope_->sin.nbytes());
        auto add_kv_bytes = [&](const CrossKvCache& kv) {
            for (const auto& layer : kv.layers) {
                extra_resident_bytes = sat_add(
                    extra_resident_bytes, sat_add(layer.k.nbytes(), layer.v.nbytes()));
            }
        };
        add_kv_bytes(*pos_kv_);
        if (neg_kv_.has_value()) {
            add_kv_bytes(*neg_kv_);
        }
        for (const auto& sm : step_modulations_) {
            extra_resident_bytes = sat_add(
                extra_resident_bytes, sat_add(sm.final_scale.nbytes(), sm.final_shift.nbytes()));
            for (const auto& bm : sm.blocks) {
                for (const auto* triple : {&bm.self_attn, &bm.cross_attn, &bm.mlp}) {
                    extra_resident_bytes = sat_add(
                        extra_resident_bytes,
                        sat_add(triple->shift.nbytes(),
                                sat_add(triple->scale.nbytes(), triple->gate.nbytes())));
                }
            }
        }
        const size_t act_bytes = anima_dit_activation_bytes(st.hp * st.wp, dit_cfg_);
        const auto* dit_bp = dit_bypasses_.empty() ? nullptr : &dit_bypasses_;
        const auto* def_ptr = deferred_dense_.empty() ? nullptr : &deferred_dense_;
        const int resident_layers = resolve_anima_resident_layers(
            dw, dit_cfg_, act_bytes, def_ptr, dit_bp, extra_resident_bytes);
        auto stream = split_anima_streamed_layers(
            dw, dit_cfg_, resident_layers, &deferred_dense_, /*merge_resident_loras=*/false);
        if (stream.resident_layers < dit_cfg_.num_layers) {
            dit_stream_.emplace(std::move(stream));
        } else {
            dit_stream_.reset();
        }
        resident_dit_layers_ = resident_layers;
        denoise_step_index_ = 0;
        prev_d1_.reset();
        prev_d2_.reset();

        const size_t final_ticks = st.completed_ticks + 1;
        prepare_state_.reset();
        warm_state_ = std::make_unique<AnimaWarmState>();
        warm_state_->resident_layers = resident_dit_layers_;
        warm_state_->next_layer = 0;
        warm_state_->prefetched_layer = -1;
        warm_state_->non_block_warmed = false;

        vf::sync_current_thread_streams();
        mx::clear_cache();

        receipt_.denoise_seconds += std::chrono::duration<double>(Clock::now() - t0).count();
        stage_ = Stage::WarmResidentDit;
        return VfAnimaRunStep{VF_ANIMA_STAGE_PREPARE_DIT, false, final_ticks, final_ticks};
    }

    VfAnimaRunStep run_warm_resident_dit() {
        using Clock = std::chrono::steady_clock;
        const auto t0 = Clock::now();
        if (!warm_state_) {
            warm_state_ = std::make_unique<AnimaWarmState>();
            warm_state_->resident_layers = resident_dit_layers_;
        }
        auto& st = *warm_state_;
        auto& dw = *dit_weights_;

        auto warm_non_block_weights = [&]() {
            if (st.non_block_warmed) {
                return;
            }
            std::vector<std::string> keys;
            for (const auto& [key, value] : dw.tensors) {
                if (!starts_with(key, "blocks.") && !value.is_available()) {
                    keys.push_back(key);
                }
            }
            if (!keys.empty()) {
                std::sort(keys.begin(), keys.end());
                std::vector<Array> pending;
                pending.reserve(keys.size());
                for (const auto& key : keys) {
                    pending.push_back(dw.get(key));
                }
                mx::eval(pending);
            }
            st.non_block_warmed = true;
        };

        auto finish_warm = [&]() {
            deferred_dense_.clear();
            transformer_.check();
            for (const auto& [lora, scale] : loras_) {
                lora.check();
            }
            vf::sync_current_thread_streams();
            mx::clear_cache();
            warm_state_.reset();
            stage_ = Stage::DenoiseStep;
        };

        if (st.resident_layers == 0) {
            warm_non_block_weights();
            finish_warm();
            receipt_.denoise_seconds += std::chrono::duration<double>(Clock::now() - t0).count();
            return VfAnimaRunStep{VF_ANIMA_STAGE_WARM_RESIDENT_DIT, false, 0, 0};
        }

        const int end_layer =
            std::min(st.next_layer + kWarmResidentLayersPerTick, st.resident_layers);
        for (int layer = st.next_layer; layer < end_layer; ++layer) {
            if (layer == 0) {
                warm_non_block_weights();
            }
            const std::string prefix = "blocks." + std::to_string(layer) + ".";
            std::vector<std::string> layer_keys;
            for (const auto& [key, _] : dw.tensors) {
                if (starts_with(key, prefix)) {
                    layer_keys.push_back(key);
                }
            }
            std::sort(layer_keys.begin(), layer_keys.end());

            std::vector<Array> pending;
            pending.reserve(layer_keys.size());
            for (const auto& key : layer_keys) {
                if (auto it = deferred_dense_.find(key);
                    it != deferred_dense_.end() && !it->second.empty()) {
                    Array merged = apply_dense_lora_chain(dw.get(key), it->second);
                    mx::eval(merged);
                    dw.tensors.insert_or_assign(key, std::move(merged));
                    deferred_dense_.erase(it);
                } else {
                    const auto& tensor = dw.get(key);
                    if (!tensor.is_available()) {
                        pending.push_back(tensor);
                    }
                }
            }
            if (!pending.empty()) {
                mx::eval(pending);
            }
            mx::clear_cache();
        }
        st.next_layer = end_layer;

        // Prefetch at most one upcoming resident layer without overlapping deferred LoRA merges.
        if (st.next_layer < st.resident_layers && st.prefetched_layer < st.next_layer) {
            const std::string next_prefix = "blocks." + std::to_string(st.next_layer) + ".";
            std::vector<Array> prefetch;
            for (const auto& [key, value] : dw.tensors) {
                if (starts_with(key, next_prefix) &&
                    !value.is_available() &&
                    deferred_dense_.find(key) == deferred_dense_.end()) {
                    prefetch.push_back(value);
                }
            }
            if (!prefetch.empty()) {
                vf::async_eval(std::move(prefetch));
            }
            st.prefetched_layer = st.next_layer;
        }

        const size_t done_layers = static_cast<size_t>(st.next_layer);
        const size_t total_layers = static_cast<size_t>(st.resident_layers);
        if (st.next_layer >= st.resident_layers) {
            finish_warm();
        }
        receipt_.denoise_seconds += std::chrono::duration<double>(Clock::now() - t0).count();
        return VfAnimaRunStep{
            VF_ANIMA_STAGE_WARM_RESIDENT_DIT, false, done_layers, total_layers};
    }

    VfAnimaRunStep run_denoise_step() {
        using Clock = std::chrono::steady_clock;
        const auto t0 = Clock::now();
        const size_t k = denoise_step_index_;
        const float sigma = sigmas_[k];
        const float sigma_next = sigmas_[k + 1];
        const auto* dit_bp = dit_bypasses_.empty() ? nullptr : &dit_bypasses_;
        const auto* dit_stream = dit_stream_ ? &*dit_stream_ : nullptr;

        const auto& weights = *dit_weights_;
        const auto* modulation = step_modulations_.empty() ? nullptr : &step_modulations_[k];

        Array vel(0.0f);
        if (use_cfg_) {
            auto [v_cond, v_uncond] = modulation
                ? dit_forward_pair_modulated(
                      weights, *latents_, *pos_kv_, *neg_kv_, *rope_, *modulation,
                      dit_cfg_, dit_bp, dit_stream)
                : dit_forward_pair(
                      weights, *latents_, *pos_kv_, *neg_kv_, *rope_, sigma,
                      dit_cfg_, dit_bp, dit_stream);
            vel = v_uncond + Array(cfg_scale_, mx::float32) * (v_cond - v_uncond);
        } else {
            vel = modulation
                ? dit_forward_modulated(
                      weights, *latents_, *pos_kv_, *rope_, *modulation,
                      dit_cfg_, dit_bp, dit_stream)
                : dit_forward_step(
                      weights, *latents_, *pos_kv_, *rope_, sigma,
                      dit_cfg_, dit_bp, dit_stream);
        }

        if (sampler_kind_ == 1) {
            const auto& step_coeffs = er_sde_coeffs_[k];
            const Array d0 = *latents_ - Array(sigma, mx::float32) * vel;
            std::optional<Array> step_noise;
            if (step_coeffs.noise_scale > 0.0f) {
                uint64_t z_seed = seed_ ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(k + 1));
                z_seed = (z_seed ^ (z_seed >> 30)) * 0xbf58476d1ce4e5b9ULL;
                z_seed = (z_seed ^ (z_seed >> 27)) * 0x94d049bb133111ebULL;
                z_seed ^= (z_seed >> 31);
                step_noise.emplace(
                    mx::random::normal(latents_->shape(), mx::float32, mx::random::key(z_seed)));
            }
            *latents_ = er_sde3_step(*latents_, d0, prev_d1_, prev_d2_, step_coeffs, step_noise);
            mx::eval(vel, d0, *latents_);
            prev_d2_ = std::move(prev_d1_);
            prev_d1_ = d0;
        } else {
            *latents_ = euler_step(*latents_, vel, sigma, sigma_next);
            mx::eval(vel, *latents_);
        }

        if (k == 0) {
            transformer_.check();
            for (const auto& [lora, scale] : loras_) {
                lora.check();
            }
        }
        if (dump_ && k == 0) {
            stage_dump_.emplace("step_0_velocity", vel);
        }

        ++denoise_step_index_;
        if (denoise_step_index_ == num_steps_) {
            transformer_.check();
            dit_stream_.reset();
            dit_weights_.reset();
            dit_bypasses_.layers.clear();
            step_modulations_.clear();
            pos_kv_.reset();
            neg_kv_.reset();
            rope_.reset();
            prev_d1_.reset();
            prev_d2_.reset();
            vf::sync_current_thread_streams();
            mx::clear_cache();
            if (dump_) {
                stage_dump_.emplace("final_latent", *latents_);
            }
            stage_ = Stage::DecodeVae;
        }

        receipt_.denoise_seconds += std::chrono::duration<double>(Clock::now() - t0).count();
        return VfAnimaRunStep{VF_ANIMA_STAGE_DENOISE_STEP, false, k, num_steps_};
    }

    VfAnimaRunStep run_decode_vae() {
        using Clock = std::chrono::steady_clock;
        const auto t0 = Clock::now();
        {
            vf::image_vae16::Qwen16VaeConfig vcfg{};
            // Decode up to 1M pixels untiled for global mid-block attention parity.
            // Enable 256px tiled decoding for larger images.
            const int64_t pixel_count = static_cast<int64_t>(width_) * static_cast<int64_t>(height_);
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
            auto vae = vf::image_vae16::load_qwen16_vae(vae_.check(), vcfg);
            const auto decoded_nchw = vf::image_vae16::decode_qwen16_latent(vae, *latents_);
            const auto x32 = decoded_nchw.dtype() == mx::float32
                                 ? decoded_nchw
                                 : mx::astype(decoded_nchw, mx::float32);
            if (!mx::all(mx::isfinite(x32)).item<bool>()) {
                throw std::runtime_error("Anima VAE produced non-finite pixels");
            }
            const auto rgb_hwc = mx::clip(
                (mx::transpose(mx::squeeze(x32, 0), {1, 2, 0}) + 1.0f) * 0.5f,
                Array(0.0f), Array(1.0f));
            const Array rgb8 = mx::contiguous(mx::astype(rgb_hwc * 255.0f + 0.5f, mx::uint8));
            if (dump_) {
                mx::eval(rgb_hwc, rgb8);
                stage_dump_.emplace("vae_rgb", rgb_hwc);
            } else {
                mx::eval(rgb8);
            }
            vae_.check();
            const size_t expected_bytes =
                static_cast<size_t>(width_) * static_cast<size_t>(height_) * 3;
            if (rgb8.ndim() != 3 || rgb8.shape(0) != height_ || rgb8.shape(1) != width_ ||
                rgb8.shape(2) != 3 || rgb8.size() != expected_bytes) {
                throw std::runtime_error("Anima VAE RGB8 shape mismatch");
            }
            const uint8_t* src = rgb8.data<uint8_t>();
            rgb8_host_.assign(src, src + expected_bytes);
        }
        latents_.reset();
        if (dump_) {
            std::filesystem::create_directories(dump_stages_dir_);
            mx::save_safetensors((dump_stages_dir_ / "anima_stages.safetensors").string(), stage_dump_);
            stage_dump_.clear();
        }
        vf::sync_current_thread_streams();
        mx::clear_cache();

        const auto now = Clock::now();
        receipt_.decode_seconds += std::chrono::duration<double>(now - t0).count();
        receipt_.total_seconds = std::chrono::duration<double>(now - started_at_).count();
        stage_ = Stage::Done;
        return VfAnimaRunStep{VF_ANIMA_STAGE_DECODE_VAE, true, num_steps_, num_steps_};
    }

    StagedCheckpointFiles text_encoder_;
    StagedCheckpointFiles conditioner_;
    StagedCheckpointFiles transformer_;
    StagedCheckpointFiles vae_;
    std::string noise_file_;
    std::filesystem::path dump_stages_dir_;
    bool dump_ = false;
    std::vector<std::pair<StagedCheckpointFiles, float>> loras_;

    std::vector<uint32_t> pos_qwen_ids_;
    std::vector<int32_t> pos_qwen_mask_;
    std::vector<uint32_t> pos_t5_ids_;
    std::vector<int32_t> pos_t5_mask_;
    std::vector<uint32_t> neg_qwen_ids_;
    std::vector<int32_t> neg_qwen_mask_;
    std::vector<uint32_t> neg_t5_ids_;
    std::vector<int32_t> neg_t5_mask_;
    std::vector<float> sigmas_;
    std::vector<ErSde3StepCoeffs> er_sde_coeffs_;
    size_t num_steps_ = 0;
    int32_t sampler_kind_ = 0;
    float cfg_scale_ = 1.0f;
    bool use_cfg_ = false;
    int32_t width_ = 0;
    int32_t height_ = 0;
    uint64_t seed_ = 0;

    Stage stage_ = Stage::EncodeText;
    size_t denoise_step_index_ = 0;
    int resident_dit_layers_ = 0;
    int text_encoder_layers_per_tick_ = kTextEncodeResidentLayersPerTick;
    bool started_ = false;
    std::chrono::steady_clock::time_point started_at_{};
    VfAnimaReceipt receipt_{};

    std::unique_ptr<vf::image_text::Qwen3BatchEncoder> text_encoder_state_;
    std::unique_ptr<AnimaPrepareState> prepare_state_;
    std::unique_ptr<AnimaWarmState> warm_state_;
    AnimaDeferredDenseLoraMap deferred_dense_;

    std::optional<Array> pos_qwen_;
    std::optional<Array> neg_qwen_;
    std::optional<Array> pos_cond_;
    std::optional<Array> neg_cond_;
    std::optional<Array> latents_;
    DitConfig dit_cfg_{};
    std::optional<Weights> dit_weights_;
    std::optional<AnimaDitLayerStream> dit_stream_;
    AnimaLoraBypasses dit_bypasses_;
    std::vector<StepModulation> step_modulations_;
    std::optional<CrossKvCache> pos_kv_;
    std::optional<CrossKvCache> neg_kv_;
    std::optional<Rope3DTable> rope_;
    std::optional<Array> prev_d1_;
    std::optional<Array> prev_d2_;
    std::unordered_map<std::string, Array> stage_dump_;
    std::vector<uint8_t> rgb8_host_;
};

} // namespace

void normalize_anima_tensors(
    const std::unordered_map<std::string, Array>& raw_tensors,
    Weights* dit_out,
    Weights* cond_out,
    DitConfig* dit_cfg,
    ConditionerConfig* cond_cfg) {
    if (dit_out) {
        dit_out->tensors.clear();
        dit_out->validated_convrot_prefixes.clear();
    }
    if (cond_out) {
        cond_out->tensors.clear();
        cond_out->validated_convrot_prefixes.clear();
    }
    bool has_prefixed_adapter = false;
    bool has_dit_root = false;
    bool has_bare_adapter_root = false;
    for (const auto& [raw_key, _] : raw_tensors) {
        std::string_view k = strip_known_prefix(raw_key);
        if (starts_with(k, "llm_adapter.")) {
            has_prefixed_adapter = true;
        } else if (k == "x_embedder.proj.1.weight" || k == "patch_embed.proj.weight" ||
                   k == "final_layer.linear.weight" || k == "proj_out.weight" ||
                   k == "t_embedder.1.linear_1.weight" ||
                   k == "time_embed.t_embedder.linear_1.weight") {
            has_dit_root = true;
        } else if (k == "embed.weight" || k == "out_proj.weight" ||
                   k == "norm.weight" || k == "out_norm.weight") {
            has_bare_adapter_root = true;
        }
    }
    const bool standalone_conditioner =
        has_bare_adapter_root && !has_dit_root && !has_prefixed_adapter;
    if (standalone_conditioner && dit_out && !cond_out) {
        throw std::runtime_error(
            "Anima text_conditioner weights provided where DiT weights were expected");
    }

    for (const auto& [raw_key, tensor] : raw_tensors) {
        std::string_view k = strip_known_prefix(raw_key);

        // Explicitly whitelist only the 3 known non-parameter RoPE range buffers
        // present in 40L checkpoints so any learnable position embedding fails closed.
        if (k == "pos_embedder.seq" ||
            k == "pos_embedder.dim_spatial_range" ||
            k == "pos_embedder.dim_temporal_range") {
            continue;
        }

        if (standalone_conditioner) {
            std::string mapped = canonicalize_adapter_key(k);
            if (mapped.empty()) {
                throw std::runtime_error("Unknown Anima text_conditioner tensor key: " + raw_key);
            }
            if (cond_out) {
                if (!cond_out->tensors.emplace(std::move(mapped), tensor).second) {
                    throw std::runtime_error("Duplicate canonical Anima text_conditioner tensor for key: " + raw_key);
                }
            }
            continue;
        }

        if (starts_with(k, "llm_adapter.")) {
            std::string mapped = canonicalize_adapter_key(k.substr(12));
            if (mapped.empty()) {
                throw std::runtime_error("Unknown Anima llm_adapter tensor key: " + raw_key);
            }
            if (cond_out) {
                if (!cond_out->tensors.emplace(std::move(mapped), tensor).second) {
                    throw std::runtime_error("Duplicate canonical Anima llm_adapter tensor for key: " + raw_key);
                }
            }
            continue;
        }

        if (std::string mapped = canonicalize_dit_key(k); !mapped.empty()) {
            if (dit_out) {
                Array val = tensor;
                // Slice 68->64 zero padding-mask columns on patch embedder.
                if (mapped == "x_embedder.proj.1.weight" && val.ndim() == 2 && val.shape(1) == 68) {
                    val = mx::slice(val, {0, 0}, {val.shape(0), 64});
                }
                if (!dit_out->tensors.emplace(std::move(mapped), std::move(val)).second) {
                    throw std::runtime_error("Duplicate canonical Anima DiT tensor for key: " + raw_key);
                }
            }
            continue;
        }

        throw std::runtime_error("Unknown Anima tensor key: " + raw_key);
    }

    if (dit_out) {
        vf::image_proj::prepare_convrot_weights(*dit_out);
    }
    if (cond_out) {
        vf::image_proj::prepare_convrot_weights(*cond_out);
    }
    if (dit_out && dit_cfg) {
        infer_dit_config(*dit_out, *dit_cfg);
    }
    if (cond_out && cond_cfg) {
        infer_conditioner_config(*cond_out, *cond_cfg);
    }
}

Weights load_conditioner_weights(const std::filesystem::path& path, ConditionerConfig& cfg) {
    auto raw = load_raw_safetensors(path);
    Weights cond;
    normalize_anima_tensors(raw, nullptr, &cond, nullptr, &cfg);
    validate_conditioner_config_json(path, cond, cfg);
    return cond;
}

Weights load_dit_weights(const std::filesystem::path& path, DitConfig& cfg) {
    auto raw = load_raw_safetensors(path);
    Weights dit;
    normalize_anima_tensors(raw, &dit, nullptr, &cfg, nullptr);
    validate_dit_config_json(path, cfg);
    return dit;
}

void apply_lora_tensors(Weights& weights,
                        const std::unordered_map<std::string, Array>& lora_tensors,
                        float scale, LoraDomain domain,
                        AnimaLoraBypasses* bypasses,
                        AnimaDeferredDenseLoraMap* deferred_dense) {
    struct LoraPair {
        std::optional<Array> down;
        std::optional<Array> up;
        std::optional<float> alpha;
    };
    std::unordered_map<std::string, LoraPair> pairs;

    for (const auto& [raw_key, tensor] : lora_tensors) {
        if (raw_key.find(".lokr_") != std::string::npos || starts_with(raw_key, "lycoris_")) {
            throw std::runtime_error("Unsupported LyCORIS/LoKr tensor in Anima LoRA: " + raw_key);
        }

        std::string_view k(raw_key);
        std::string_view target;
        int role = 0; // 1 = down/A, 2 = up/B, 3 = alpha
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
        } else {
            throw std::runtime_error("Unknown Anima LoRA tensor key: " + raw_key);
        }

        const std::string canonical = canonicalize_lora_target(target);
        if (canonical.empty()) {
            throw std::runtime_error("Unknown Anima LoRA target key: " + raw_key);
        }

        auto& entry = pairs[canonical];
        if (role == 1) {
            entry.down = tensor;
        } else if (role == 2) {
            entry.up = tensor;
        } else {
            auto a_f32 = tensor.dtype() == mx::float32 ? tensor : mx::astype(tensor, mx::float32);
            mx::eval(a_f32);
            entry.alpha = a_f32.item<float>();
        }
    }

    for (const auto& [canonical_key, pair] : pairs) {
        if (!pair.down.has_value() || !pair.up.has_value()) {
            throw std::runtime_error("Incomplete Anima LoRA pair for " + canonical_key);
        }
        const bool is_adapter = starts_with(canonical_key, "llm_adapter.");
        if (domain == LoraDomain::LlmAdapter && !is_adapter) {
            continue;
        }
        if (domain == LoraDomain::Dit && is_adapter) {
            continue;
        }
        if (!weights.has(canonical_key)) {
            throw std::runtime_error("Anima LoRA target missing from base weights: " + canonical_key);
        }

        Array base = weights.get(canonical_key);
        const std::string prefix =
            ends_with(canonical_key, ".weight") ? canonical_key.substr(0, canonical_key.size() - 7) : canonical_key;
        const bool is_i8_convrot = vf::image_proj::is_int8_convrot_layer(weights, prefix);

        Array down_raw = *pair.down;
        Array up_raw = *pair.up;

        // Slice 68->64 on patch embedder LoRA A matrix when base weight is sliced.
        if (canonical_key == "x_embedder.proj.1.weight" && down_raw.ndim() == 2 &&
            down_raw.shape(1) == 68 && base.shape(1) == 64) {
            down_raw = mx::slice(down_raw, {0, 0}, {down_raw.shape(0), 64});
        }

        if (down_raw.ndim() != 2 || up_raw.ndim() != 2 || down_raw.shape(0) <= 0 ||
            down_raw.shape(0) != up_raw.shape(1) || up_raw.shape(0) != base.shape(0) ||
            down_raw.shape(1) != base.shape(1)) {
            throw std::runtime_error("Anima LoRA shape mismatch for " + canonical_key);
        }

        const int rank = down_raw.shape(0);
        const float alpha = pair.alpha.value_or(static_cast<float>(rank));
        const float coeff = scale * (alpha / static_cast<float>(rank));

        if (is_i8_convrot) {
            if (bypasses == nullptr) {
                throw std::runtime_error(
                    "Anima LoRA on int8_convrot layer requires AnimaLoraBypasses: " + canonical_key);
            }
            bypasses->layers[prefix].emplace_back(std::move(down_raw), std::move(up_raw), coeff);
            continue;
        }

        if (domain == LoraDomain::Dit &&
            deferred_dense != nullptr &&
            parse_streamable_anima_block_weight(canonical_key, std::numeric_limits<int>::max()) >= 0 &&
            base.ndim() == 2 &&
            is_unevaluated_load(base)) {
            mx::eval(down_raw, up_raw);
            (*deferred_dense)[canonical_key].emplace_back(
                std::move(down_raw), std::move(up_raw), coeff);
            continue;
        }

        Array merged(0.0f);
        if (domain == LoraDomain::LlmAdapter) {
            const Array down =
                down_raw.dtype() == mx::float32 ? down_raw : mx::astype(down_raw, mx::float32);
            const Array up =
                up_raw.dtype() == mx::float32 ? up_raw : mx::astype(up_raw, mx::float32);
            const auto delta = Array(coeff, mx::float32) * mx::matmul(up, down);
            // Keep llm_adapter fused weights in FP32 to match FP32 conditioner execution.
            merged = mx::astype(base, mx::float32) + delta;
        } else {
            merged = apply_dense_lora_chain(
                std::move(base),
                {vf::image_proj::LoraBypass(std::move(down_raw), std::move(up_raw), coeff)});
        }
        mx::eval(merged);
        weights.tensors.insert_or_assign(canonical_key, merged);
    }
    mx::clear_cache();
}

void apply_lora_file(Weights& weights, const std::filesystem::path& path, float scale,
                     LoraDomain domain, AnimaLoraBypasses* bypasses,
                     AnimaDeferredDenseLoraMap* deferred_dense) {
    auto [tensors, metadata] = vf::load_safetensors_nocache(path, "Anima LoRA");
    (void)metadata;
    apply_lora_tensors(weights, tensors, scale, domain, bypasses, deferred_dense);
}

size_t anima_dit_activation_bytes(int seq_rows, const DitConfig& cfg) {
    const size_t rows = static_cast<size_t>(std::max(seq_rows, 0));
    const size_t hidden = sat_mul(static_cast<size_t>(std::max(cfg.hidden_size, 0)), 10u * 2u);
    const size_t ffn = sat_mul(static_cast<size_t>(std::max(cfg.ffn_size, 0)), 3u * 2u);
    const size_t per_row = sat_add(hidden, ffn);
    return sat_add(sat_mul(rows, per_row), 512ULL << 20);
}

size_t anima_dit_resident_budget_bytes(size_t working_set) {
    if (working_set == 0) {
        return 0;
    }
    constexpr size_t kGiB = 1024ULL * 1024ULL * 1024ULL;
    constexpr size_t kWs10 = 10ULL * kGiB;
    constexpr size_t kWs12 = 12ULL * kGiB;
    constexpr size_t kWs16 = 16ULL * kGiB;
    constexpr size_t kWs21 = 21ULL * kGiB;

    auto pct = [](size_t x, size_t num, size_t den) -> size_t {
        return static_cast<size_t>((static_cast<__uint128_t>(x) * num) / den);
    };

    const size_t kBudget10 = pct(kWs10, 75u, 100u);
    const size_t kBudget12 = pct(kWs12, 7u, 10u);
    const size_t kBudget16 = pct(kWs16, 3u, 4u);
    const size_t kBudget21 = pct(kWs21, 88u, 100u);

    auto interp = [](size_t x, size_t x0, size_t x1, size_t y0, size_t y1) -> size_t {
        const __uint128_t dx = static_cast<__uint128_t>(x - x0);
        const __uint128_t dy = static_cast<__uint128_t>(y1 - y0);
        const __uint128_t span = static_cast<__uint128_t>(x1 - x0);
        return y0 + static_cast<size_t>((dx * dy) / span);
    };

    if (working_set <= kWs10) {
        return pct(working_set, 75u, 100u);
    }
    if (working_set <= kWs12) {
        return interp(working_set, kWs10, kWs12, kBudget10, kBudget12);
    }
    if (working_set <= kWs16) {
        return interp(working_set, kWs12, kWs16, kBudget12, kBudget16);
    }
    if (working_set < kWs21) {
        return interp(working_set, kWs16, kWs21, kBudget16, kBudget21);
    }
    return pct(working_set, 88u, 100u);
}

std::optional<int> anima_dit_resident_layers(
    const Weights& w, const DitConfig& cfg,
    size_t activation_bytes, size_t budget_bytes,
    const AnimaDeferredDenseLoraMap* deferred_dense,
    const AnimaLoraBypasses* bypasses,
    size_t extra_resident_bytes) {
    if (cfg.num_layers < 0 || budget_bytes == 0) {
        return std::nullopt;
    }
    const size_t n_layers = static_cast<size_t>(cfg.num_layers);
    size_t non_stream_bytes = 0;
    std::vector<size_t> streamable(n_layers, 0);
    bool any_streamable = false;

    for (const auto& [key, tensor] : w.tensors) {
        const int layer = parse_streamable_anima_block_weight(key, cfg.num_layers);
        if (layer >= 0 && tensor.ndim() == 2 && is_unevaluated_load(tensor)) {
            streamable[static_cast<size_t>(layer)] =
                sat_add(streamable[static_cast<size_t>(layer)], tensor.nbytes());
            any_streamable = true;
        } else {
            non_stream_bytes = sat_add(non_stream_bytes, tensor.nbytes());
        }
    }

    size_t bypass_bytes = 0;
    if (bypasses != nullptr) {
        for (const auto& [prefix, list] : bypasses->layers) {
            (void)prefix;
            for (const auto& entry : list) {
                bypass_bytes = sat_add(
                    bypass_bytes, sat_add(entry.down.nbytes(), entry.up.nbytes()));
            }
        }
    }

    size_t all_deferred_dense_bytes = 0;
    size_t non_stream_merge_scratch = 0;
    std::vector<size_t> stream_layer_deferred_bytes(n_layers, 0);
    std::vector<size_t> resident_layer_merge_scratch(n_layers, 0);
    std::vector<size_t> stream_block_merge_scratch(n_layers, 0);
    if (deferred_dense != nullptr) {
        for (const auto& [key, list] : *deferred_dense) {
            size_t key_raw_bytes = 0;
            for (const auto& entry : list) {
                key_raw_bytes = sat_add(
                    key_raw_bytes, sat_add(entry.down.nbytes(), entry.up.nbytes()));
            }
            all_deferred_dense_bytes = sat_add(all_deferred_dense_bytes, key_raw_bytes);
            if (list.empty() || !w.has(key)) {
                continue;
            }
            const auto& base_tensor = w.get(key);
            const size_t weight_f32 = sat_mul(base_tensor.size(), sizeof(float));
            const size_t weight_merge_scratch = sat_add(sat_mul(weight_f32, 3u), base_tensor.nbytes());
            size_t max_entry_scratch = 0;
            for (const auto& entry : list) {
                const size_t down_f32 = entry.down.dtype() == mx::float32
                    ? 0
                    : sat_mul(entry.down.size(), sizeof(float));
                const size_t up_f32 = entry.up.dtype() == mx::float32
                    ? 0
                    : sat_mul(entry.up.size(), sizeof(float));
                const size_t entry_scratch = sat_add(sat_add(down_f32, up_f32), weight_merge_scratch);
                max_entry_scratch = std::max(max_entry_scratch, entry_scratch);
            }
            const int layer = parse_streamable_anima_block_weight(key, cfg.num_layers);
            if (layer >= 0 && base_tensor.ndim() == 2 && is_unevaluated_load(base_tensor)) {
                const auto idx = static_cast<size_t>(layer);
                stream_layer_deferred_bytes[idx] =
                    sat_add(stream_layer_deferred_bytes[idx], key_raw_bytes);
                resident_layer_merge_scratch[idx] =
                    std::max(resident_layer_merge_scratch[idx], max_entry_scratch);
                stream_block_merge_scratch[idx] =
                    sat_add(stream_block_merge_scratch[idx], max_entry_scratch);
            } else {
                non_stream_merge_scratch = std::max(non_stream_merge_scratch, max_entry_scratch);
            }
        }
    }

    const size_t common_base = sat_add(
        sat_add(non_stream_bytes, extra_resident_bytes),
        bypass_bytes);

    if (!any_streamable) {
        const size_t prepare_peak = sat_add(
            sat_add(common_base, all_deferred_dense_bytes),
            non_stream_merge_scratch);
        const size_t denoise_peak = sat_add(common_base, activation_bytes);
        if (std::max(prepare_peak, denoise_peak) <= budget_bytes) {
            return cfg.num_layers;
        }
        return std::nullopt;
    }

    std::vector<size_t> prefix_streamable(n_layers + 1, 0);
    std::vector<size_t> prefix_merge_scratch(n_layers + 1, non_stream_merge_scratch);
    for (size_t i = 0; i < n_layers; ++i) {
        prefix_streamable[i + 1] = sat_add(prefix_streamable[i], streamable[i]);
        prefix_merge_scratch[i + 1] =
            std::max(prefix_merge_scratch[i], resident_layer_merge_scratch[i]);
    }

    size_t suffix_window = 0;
    size_t suffix_deferred_bytes = 0;
    size_t suffix_max_merge_scratch = 0;
    for (int r = cfg.num_layers; r >= 0; --r) {
        const auto ur = static_cast<size_t>(r);
        if (r < cfg.num_layers) {
            if (r + 1 == cfg.num_layers) {
                suffix_window = streamable[ur];
            } else {
                suffix_window = std::max(
                    suffix_window, sat_add(streamable[ur], streamable[ur + 1]));
            }
            suffix_deferred_bytes =
                sat_add(suffix_deferred_bytes, stream_layer_deferred_bytes[ur]);
            suffix_max_merge_scratch =
                std::max(suffix_max_merge_scratch, stream_block_merge_scratch[ur]);
        }
        const size_t resident_prefix = sat_add(common_base, prefix_streamable[ur]);
        const size_t prepare_peak = sat_add(
            sat_add(resident_prefix, all_deferred_dense_bytes),
            prefix_merge_scratch[ur]);
        const size_t denoise_peak = sat_add(
            sat_add(resident_prefix, suffix_window),
            sat_add(suffix_deferred_bytes, sat_add(activation_bytes, suffix_max_merge_scratch)));
        if (std::max(prepare_peak, denoise_peak) <= budget_bytes) {
            return r;
        }
    }
    return std::nullopt;
}

int resolve_anima_resident_layers(const Weights& w, const DitConfig& cfg,
                                  size_t activation_bytes,
                                  const AnimaDeferredDenseLoraMap* deferred_dense,
                                  const AnimaLoraBypasses* bypasses,
                                  size_t extra_resident_bytes) {
    // Set VESPERFORGE_ANIMA_RESIDENT_LAYERS=0..num_layers for A/B runs.
    if (const char* forced = std::getenv("VESPERFORGE_ANIMA_RESIDENT_LAYERS");
        forced != nullptr && forced[0] != '\0') {
        const std::string_view sv(forced);
        int value = -1;
        if (sv.size() > 6 || !parse_nonneg_int(sv, value) || value < 0 || value > cfg.num_layers) {
            throw std::invalid_argument(
                "VESPERFORGE_ANIMA_RESIDENT_LAYERS must be an integer from 0 to " +
                std::to_string(cfg.num_layers) + ", got '" + std::string(sv) + "'");
        }
        return value;
    }
    const size_t working_set = static_cast<size_t>(vf::gpu_working_set_bytes());
    if (working_set == 0) {
        return cfg.num_layers;
    }
    const size_t budget = anima_dit_resident_budget_bytes(working_set);
    const auto planned = anima_dit_resident_layers(
        w, cfg, activation_bytes, budget, deferred_dense, bypasses, extra_resident_bytes);
    if (!planned.has_value()) {
        throw std::runtime_error(
            "Anima DiT does not fit within resident memory budget (" +
            std::to_string(budget) + " bytes) even with all blocks streamed");
    }
    return *planned;
}

AnimaDitLayerStream split_anima_streamed_layers(
    Weights& w, const DitConfig& cfg, int resident_layers,
    AnimaDeferredDenseLoraMap* deferred_dense,
    bool merge_resident_loras) {
    if (cfg.num_layers < 0 || resident_layers < 0 || resident_layers > cfg.num_layers) {
        throw std::invalid_argument("Anima resident DiT layer count out of range");
    }
    AnimaDitLayerStream stream;
    stream.resident_layers = resident_layers;
    stream.trunk_dtype = resolve_trunk_dtype(w, cfg, nullptr);
    stream.sources.resize(static_cast<size_t>(cfg.num_layers));
    stream.block_dense_loras.resize(static_cast<size_t>(cfg.num_layers));

    for (auto it = w.tensors.begin(); it != w.tensors.end();) {
        const int layer = parse_streamable_anima_block_weight(it->first, cfg.num_layers);
        if (layer >= resident_layers && layer < cfg.num_layers &&
            it->second.ndim() == 2 && is_unevaluated_load(it->second)) {
            stream.sources[static_cast<size_t>(layer)].emplace_back(
                it->first, std::move(it->second));
            it = w.tensors.erase(it);
        } else {
            ++it;
        }
    }
    for (auto& layer_sources : stream.sources) {
        std::sort(layer_sources.begin(), layer_sources.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
    }

    if (deferred_dense != nullptr) {
        for (auto it = deferred_dense->begin(); it != deferred_dense->end();) {
            auto& entries = it->second;
            if (entries.empty()) {
                it = deferred_dense->erase(it);
                continue;
            }
            const std::string& key = it->first;
            const int layer = parse_streamable_anima_block_weight(key, cfg.num_layers);
            if (layer >= resident_layers && layer < cfg.num_layers && !w.has(key)) {
                stream.block_dense_loras[static_cast<size_t>(layer)].emplace(
                    key, std::move(entries));
                it = deferred_dense->erase(it);
            } else if (merge_resident_loras && w.has(key)) {
                Array merged = apply_dense_lora_chain(w.get(key), entries);
                mx::eval(merged);
                w.tensors.insert_or_assign(key, std::move(merged));
                it = deferred_dense->erase(it);
            } else {
                ++it;
            }
        }
        if (merge_resident_loras) {
            deferred_dense->clear();
        }
    }

    mx::clear_cache();
    return stream;
}

const std::string& anima_exact_gelu_erf_header() {
    static const std::string header = []() -> std::string {
        Dl_info info{};
        if (!dladdr(reinterpret_cast<const void*>(&mx::default_device), &info) || !info.dli_fname) {
            return {};
        }
        const auto include_dir =
            std::filesystem::path(info.dli_fname).parent_path().parent_path() / "include";
        std::ostringstream oss;
        for (const char* name : {"expm1f.h", "erf.h"}) {
            const auto path = include_dir / "mlx/backend/metal/kernels" / name;
            std::ifstream ifs(path);
            if (!ifs) {
                return {};
            }
            std::string line;
            while (std::getline(ifs, line)) {
                if (line.rfind("#pragma", 0) == 0 || line.rfind("#include", 0) == 0) {
                    continue;
                }
                oss << line << '\n';
            }
        }
        return oss.str();
    }();
    return header;
}

Array exact_gelu_stock(const Array& x) {
    static const auto compiled = mx::compile(+[](const std::vector<Array>& inputs) {
        const auto& x = inputs[0];
        const auto x32 = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
        const auto y32 = Array(0.5f, mx::float32) * x32 *
                         (Array(1.0f, mx::float32) + mx::erf(x32 * Array(kInvSqrt2, mx::float32)));
        return std::vector<Array>{x.dtype() == mx::float32 ? y32 : mx::astype(y32, x.dtype())};
    });
    return compiled({x})[0];
}

Array exact_gelu_bf16_metal(const Array& x) {
    static const auto kernel = vf::metal_kernel(
        "vf_anima_exact_gelu_bf16",
        {"x", "n_arr"},
        {"out"},
        R"metal(
        const size_t n = size_t(n_arr[0]);
        const size_t base = size_t(thread_position_in_grid.x) * 4u;
        if (base >= n) return;
        constexpr float kInvSqrt2 = 0.70710678118654752440f;
        if (base + 4u <= n) {
            const packed_bfloat4 xv = *(const device packed_bfloat4*)(x + base);
            packed_bfloat4 r;
            for (uint j = 0; j < 4u; ++j) {
                const float x32 = float(xv[j]);
                const float y32 = (0.5f * x32) * (1.0f + erf(x32 * kInvSqrt2));
                r[j] = bfloat16_t(y32);
            }
            *(device packed_bfloat4*)(out + base) = r;
        } else {
            for (size_t i = base; i < n; ++i) {
                const float x32 = float(x[i]);
                const float y32 = (0.5f * x32) * (1.0f + erf(x32 * kInvSqrt2));
                out[i] = bfloat16_t(y32);
            }
        }
        )metal",
        anima_exact_gelu_erf_header(),
        true,
        false);
    const uint64_t n = static_cast<uint64_t>(x.size());
    const uint64_t groups = (n + 3ULL) / 4ULL;
    const int tg = static_cast<int>(std::min<uint64_t>(groups, 256ULL));
    const int grid = static_cast<int>(((groups + static_cast<uint64_t>(tg) - 1ULL) /
                                       static_cast<uint64_t>(tg)) *
                                      static_cast<uint64_t>(tg));
    Array n_arr(&n, {1}, mx::uint64);
    g_anima_exact_gelu_hits.fetch_add(1, std::memory_order_relaxed);
    return kernel({x, n_arr}, {x.shape()}, {mx::bfloat16},
                  {grid, 1, 1}, {tg, 1, 1}, {}, std::nullopt, false, {})[0];
}

struct Rope1DTable {
    Array cos;
    Array sin;

    Rope1DTable(Array c, Array s) : cos(std::move(c)), sin(std::move(s)) {}
};

Rope1DTable build_1d_rope_trig(int seq, int dh, double theta) {
    if (dh % 2 != 0) {
        throw std::runtime_error("1D RoPE requires even head_dim");
    }
    const int half = dh / 2;
    std::vector<float> cos_buf(static_cast<size_t>(seq * half));
    std::vector<float> sin_buf(static_cast<size_t>(seq * half));
    for (int p = 0; p < seq; ++p) {
        for (int i = 0; i < half; ++i) {
            const double omega = std::pow(theta, -2.0 * static_cast<double>(i) / static_cast<double>(dh));
            const double angle = static_cast<double>(p) * omega;
            const size_t idx = static_cast<size_t>(p * half + i);
            cos_buf[idx] = static_cast<float>(std::cos(angle));
            sin_buf[idx] = static_cast<float>(std::sin(angle));
        }
    }
    return {Array(cos_buf.data(), {seq, 1, half}, mx::float32),
            Array(sin_buf.data(), {seq, 1, half}, mx::float32)};
}

Array apply_1d_rope_trig(const Array& x, const Rope1DTable& rope) {
    const int seq = x.shape(0);
    const int h = x.shape(1);
    const int dh = x.shape(2);
    const int half = dh / 2;
    const auto u1_raw = mx::slice(x, {0, 0, 0}, {seq, h, half});
    const auto u2_raw = mx::slice(x, {0, 0, half}, {seq, h, dh});
    if (mx::default_device() != mx::Device::gpu) {
        const auto u1 = u1_raw.dtype() == mx::float32 ? u1_raw : mx::astype(u1_raw, mx::float32);
        const auto u2 = u2_raw.dtype() == mx::float32 ? u2_raw : mx::astype(u2_raw, mx::float32);
        const auto r1 = u1 * rope.cos - u2 * rope.sin;
        const auto r2 = u2 * rope.cos + u1 * rope.sin;
        const auto r1_out = x.dtype() == mx::float32 ? r1 : mx::astype(r1, x.dtype());
        const auto r2_out = x.dtype() == mx::float32 ? r2 : mx::astype(r2, x.dtype());
        return mx::concatenate({r1_out, r2_out}, -1);
    }
    static const auto compiled = mx::compile(+[](const std::vector<Array>& inputs) {
        const auto dt = inputs[0].dtype();
        const auto a = dt == mx::float32 ? inputs[0] : mx::astype(inputs[0], mx::float32);
        const auto b = dt == mx::float32 ? inputs[1] : mx::astype(inputs[1], mx::float32);
        const auto& c = inputs[2];
        const auto& s = inputs[3];
        const auto r1 = a * c - b * s;
        const auto r2 = b * c + a * s;
        return std::vector<Array>{dt == mx::float32 ? r1 : mx::astype(r1, dt),
                                  dt == mx::float32 ? r2 : mx::astype(r2, dt)};
    }, true);
    const auto rots = compiled({u1_raw, u2_raw, rope.cos, rope.sin});
    return mx::concatenate({rots[0], rots[1]}, -1);
}

Array apply_1d_rope_fp32(const Array& x, double theta) {
    // x: [T, H, D_h]
    const auto rope = build_1d_rope_trig(x.shape(0), x.shape(2), theta);
    return apply_1d_rope_trig(x, rope);
}

Array run_conditioner(const Weights& w, const Array& qwen_hidden,
                      std::span<const int32_t> qwen_mask,
                      std::span<const uint32_t> t5_ids,
                      std::span<const int32_t> t5_mask,
                      const ConditionerConfig& cfg,
                      const AnimaLoraBypasses* bypasses) {
    if (t5_ids.empty() || t5_ids.size() != t5_mask.size()) {
        throw std::runtime_error("Anima conditioner requires non-empty matching t5_ids and t5_mask");
    }
    if (qwen_hidden.ndim() != 2 || static_cast<size_t>(qwen_hidden.shape(0)) != qwen_mask.size()) {
        throw std::runtime_error("Anima conditioner qwen_hidden shape does not match qwen_mask");
    }

    const int t_t5 = static_cast<int>(t5_ids.size());
    const int s_qwen = static_cast<int>(qwen_mask.size());
    const int h = cfg.num_heads;
    const int dh = cfg.head_dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(dh));

    std::vector<int32_t> t5_i32(t5_ids.size());
    for (size_t i = 0; i < t5_ids.size(); ++i) {
        if (cfg.vocab_size <= 0 || t5_ids[i] >= static_cast<uint32_t>(cfg.vocab_size)) {
            throw std::runtime_error(
                "Anima T5 token id out of range (check --tokenizer vs --t5-tokenizer): " +
                std::to_string(t5_ids[i]) + " >= " + std::to_string(cfg.vocab_size));
        }
        t5_i32[i] = static_cast<int32_t>(t5_ids[i]);
    }
    const Array idx_arr(t5_i32.data(), {t_t5}, mx::int32);
    Array x(0.0f);
    if (vf::image_proj::is_int8_convrot_layer(w, "llm_adapter.embed")) {
        x = vf::image_proj::take_dequant_embed_h256(w, "llm_adapter.embed", idx_arr, mx::float32);
    } else {
        const auto embed_f32 = mx::astype(w.get("llm_adapter.embed.weight"), mx::float32);
        x = mx::take(embed_f32, idx_arr, 0);
    }

    // Mask Qwen hidden states in FP32.
    std::vector<float> qm_f32(qwen_mask.size());
    for (size_t i = 0; i < qwen_mask.size(); ++i) {
        qm_f32[i] = qwen_mask[i] != 0 ? 1.0f : 0.0f;
    }
    const Array qwen_mask_col(qm_f32.data(), {s_qwen, 1}, mx::float32);
    const Array s = (qwen_hidden.dtype() == mx::float32 ? qwen_hidden : mx::astype(qwen_hidden, mx::float32)) *
                    qwen_mask_col;

    std::optional<vf::image_proj::RotatedQuantActivation> s_qx;
    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string blk = "llm_adapter.blocks." + std::to_string(i);
        if (vf::image_proj::is_int8_convrot_layer(w, blk + ".cross_attn.k_proj") ||
            vf::image_proj::is_int8_convrot_layer(w, blk + ".cross_attn.v_proj")) {
            s_qx = vf::image_proj::rotate_quantize_h256(s);
            break;
        }
    }
    const auto* s_qx_ptr = s_qx ? &*s_qx : nullptr;

    const auto self_key_mask = build_key_mask(t5_mask);
    const auto cross_key_mask = build_key_mask(qwen_mask);
    const auto t5_rope = build_1d_rope_trig(t_t5, dh, cfg.rope_theta);
    const auto qwen_rope = (s_qwen == t_t5) ? t5_rope : build_1d_rope_trig(s_qwen, dh, cfg.rope_theta);

    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string blk = "llm_adapter.blocks." + std::to_string(i);

        // 1. Bidirectional Self-Attention with 1D RoPE on Q and K
        {
            const auto norm_w = mx::astype(w.get(blk + ".norm_self_attn.weight"), mx::float32);
            const auto xn = mx::fast::rms_norm(x, norm_w, cfg.rms_eps);
            const std::string q_key = blk + ".self_attn.q_proj";
            const std::string k_key = blk + ".self_attn.k_proj";
            const std::string v_key = blk + ".self_attn.v_proj";
            std::optional<vf::image_proj::RotatedQuantActivation> xn_qx;
            if (vf::image_proj::is_int8_convrot_layer(w, q_key) ||
                vf::image_proj::is_int8_convrot_layer(w, k_key) ||
                vf::image_proj::is_int8_convrot_layer(w, v_key)) {
                xn_qx = vf::image_proj::rotate_quantize_h256(xn);
            }
            const auto* xn_qx_ptr = xn_qx ? &*xn_qx : nullptr;
            auto q = mx::reshape(linear_fp32(w, xn, q_key, xn_qx_ptr, bypasses), {t_t5, h, dh});
            auto k = mx::reshape(linear_fp32(w, xn, k_key, xn_qx_ptr, bypasses), {t_t5, h, dh});
            const auto v = mx::reshape(linear_fp32(w, xn, v_key, xn_qx_ptr, bypasses), {t_t5, h, dh});

            q = mx::fast::rms_norm(q, mx::astype(w.get(blk + ".self_attn.q_norm.weight"), mx::float32),
                                   cfg.rms_eps);
            k = mx::fast::rms_norm(k, mx::astype(w.get(blk + ".self_attn.k_norm.weight"), mx::float32),
                                   cfg.rms_eps);
            q = apply_1d_rope_trig(q, t5_rope);
            k = apply_1d_rope_trig(k, t5_rope);

            const auto attn = sdpa_with_optional_mask(q, k, v, scale, self_key_mask);
            x = x + linear_fp32(w, attn, blk + ".self_attn.o_proj", nullptr, bypasses);
        }

        // 2. Cross-Attention with 1D RoPE on BOTH Q (T5) and K (Qwen3)
        {
            const auto norm_w = mx::astype(w.get(blk + ".norm_cross_attn.weight"), mx::float32);
            const auto yn = mx::fast::rms_norm(x, norm_w, cfg.rms_eps);
            auto q = mx::reshape(linear_fp32(w, yn, blk + ".cross_attn.q_proj", nullptr, bypasses), {t_t5, h, dh});
            auto k = mx::reshape(linear_fp32(w, s, blk + ".cross_attn.k_proj", s_qx_ptr, bypasses), {s_qwen, h, dh});
            const auto v = mx::reshape(linear_fp32(w, s, blk + ".cross_attn.v_proj", s_qx_ptr, bypasses), {s_qwen, h, dh});

            q = mx::fast::rms_norm(q, mx::astype(w.get(blk + ".cross_attn.q_norm.weight"), mx::float32),
                                   cfg.rms_eps);
            k = mx::fast::rms_norm(k, mx::astype(w.get(blk + ".cross_attn.k_norm.weight"), mx::float32),
                                   cfg.rms_eps);
            q = apply_1d_rope_trig(q, t5_rope);
            k = apply_1d_rope_trig(k, qwen_rope);

            const auto attn = sdpa_with_optional_mask(q, k, v, scale, cross_key_mask);
            x = x + linear_fp32(w, attn, blk + ".cross_attn.o_proj", nullptr, bypasses);
        }

        // 3. Biased exact erf GELU MLP
        {
            const auto norm_w = mx::astype(w.get(blk + ".norm_mlp.weight"), mx::float32);
            const auto zn = mx::fast::rms_norm(x, norm_w, cfg.rms_eps);
            const auto h_mlp = exact_gelu(linear_fp32(w, zn, blk + ".mlp.0", nullptr, bypasses));
            x = x + linear_fp32(w, h_mlp, blk + ".mlp.2", nullptr, bypasses);
        }
    }

    const auto projected = linear_fp32(w, x, "llm_adapter.out_proj", nullptr, bypasses);
    const auto normed = mx::fast::rms_norm(
        projected, mx::astype(w.get("llm_adapter.norm.weight"), mx::float32), cfg.rms_eps);

    std::vector<float> tm_f32(t5_mask.size());
    for (size_t i = 0; i < t5_mask.size(); ++i) {
        tm_f32[i] = t5_mask[i] != 0 ? 1.0f : 0.0f;
    }
    const Array t5_mask_col(tm_f32.data(), {t_t5, 1}, mx::float32);
    return normed * t5_mask_col;
}

Array patchify_latent_64(const Array& latent_nchw, int patch_h, int patch_w) {
    const int c = latent_nchw.shape(1);
    const int lat_h = latent_nchw.shape(2);
    const int lat_w = latent_nchw.shape(3);
    if (lat_h % patch_h != 0 || lat_w % patch_w != 0) {
        throw std::runtime_error("Latent spatial dimensions must be divisible by patch size");
    }
    const int hp = lat_h / patch_h;
    const int wp = lat_w / patch_w;
    // Order: (c, p_t=1, p_h, p_w) matching Cosmos PatchEmbed before padding mask columns.
    auto x = mx::reshape(latent_nchw, {c, hp, patch_h, wp, patch_w});
    x = mx::transpose(x, {1, 3, 0, 2, 4});
    return mx::reshape(x, {hp * wp, c * patch_h * patch_w});
}

Array unpatchify_latent_asymmetric(const Array& tokens, int c, int lat_h, int lat_w,
                                   int patch_h, int patch_w) {
    const int hp = lat_h / patch_h;
    const int wp = lat_w / patch_w;
    // Asymmetric Cosmos output layout: (p_h, p_w, p_t=1, c).
    auto x = mx::reshape(tokens, {hp, wp, patch_h, patch_w, c});
    x = mx::transpose(x, {4, 0, 2, 1, 3});
    return mx::reshape(x, {1, c, lat_h, lat_w});
}

Rope3DTable build_3d_ntk_rope(int hp, int wp, const DitConfig& cfg) {
    const int dh = cfg.head_dim;
    const int d_h = (dh / 6) * 2;
    const int d_w = (dh / 6) * 2;
    const int d_t = dh - d_h - d_w;
    if (d_h <= 2 || d_w <= 2 || d_t < 0 || dh % 2 != 0) {
        throw std::runtime_error("Invalid head_dim for 3D NTK RoPE");
    }
    const int half_t = d_t / 2;
    const int half_h = d_h / 2;
    const int half_w = d_w / 2;
    const int half_spatial = half_h + half_w;

    const double theta_h =
        cfg.rope_theta * std::pow(cfg.rope_scale_h, static_cast<double>(d_h) / static_cast<double>(d_h - 2));
    const double theta_w =
        cfg.rope_theta * std::pow(cfg.rope_scale_w, static_cast<double>(d_w) / static_cast<double>(d_w - 2));

    std::vector<double> omega_h(static_cast<size_t>(half_h));
    for (int m = 0; m < half_h; ++m) {
        omega_h[static_cast<size_t>(m)] = std::pow(theta_h, -2.0 * static_cast<double>(m) / static_cast<double>(d_h));
    }
    std::vector<double> omega_w(static_cast<size_t>(half_w));
    for (int m = 0; m < half_w; ++m) {
        omega_w[static_cast<size_t>(m)] = std::pow(theta_w, -2.0 * static_cast<double>(m) / static_cast<double>(d_w));
    }

    const int l_img = hp * wp;
    std::vector<float> cos_buf(static_cast<size_t>(l_img * half_spatial));
    std::vector<float> sin_buf(static_cast<size_t>(l_img * half_spatial));
    for (int ph = 0; ph < hp; ++ph) {
        for (int pw = 0; pw < wp; ++pw) {
            const size_t row = static_cast<size_t>((ph * wp + pw) * half_spatial);
            for (int m = 0; m < half_h; ++m) {
                const double angle = static_cast<double>(ph) * omega_h[static_cast<size_t>(m)];
                cos_buf[row + static_cast<size_t>(m)] = static_cast<float>(std::cos(angle));
                sin_buf[row + static_cast<size_t>(m)] = static_cast<float>(std::sin(angle));
            }
            for (int m = 0; m < half_w; ++m) {
                const double angle = static_cast<double>(pw) * omega_w[static_cast<size_t>(m)];
                cos_buf[row + static_cast<size_t>(half_h + m)] = static_cast<float>(std::cos(angle));
                sin_buf[row + static_cast<size_t>(half_h + m)] = static_cast<float>(std::sin(angle));
            }
        }
    }

    Rope3DTable table;
    table.half_t = half_t;
    table.half_spatial = half_spatial;
    table.cos = Array(cos_buf.data(), {l_img, 1, half_spatial}, mx::float32);
    table.sin = Array(sin_buf.data(), {l_img, 1, half_spatial}, mx::float32);
    return table;
}

Array apply_3d_ntk_rope_fp32(const Array& x, const Rope3DTable& rope) {
    // x: [L_img, H, D_h]. First half_t channels of each half are T=1 identity.
    const int l_img = x.shape(0);
    const int h = x.shape(1);
    const int dh = x.shape(2);
    const int half = dh / 2;
    const int ht = rope.half_t;

    const auto x32 = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
    const auto t1 = mx::slice(x32, {0, 0, 0}, {l_img, h, ht});
    const auto u1 = mx::slice(x32, {0, 0, ht}, {l_img, h, half});
    const auto t2 = mx::slice(x32, {0, 0, half}, {l_img, h, half + ht});
    const auto u2 = mx::slice(x32, {0, 0, half + ht}, {l_img, h, dh});

    static const auto rotate = mx::compile(+[](const std::vector<Array>& inputs) {
        const auto& a = inputs[0];
        const auto& b = inputs[1];
        const auto& cos = inputs[2];
        const auto& sin = inputs[3];
        return std::vector<Array>{a * cos - b * sin, b * cos + a * sin};
    });
    const auto pair = rotate({u1, u2, rope.cos, rope.sin});
    const auto out = mx::concatenate({t1, pair[0], t2, pair[1]}, -1);
    return x.dtype() == mx::float32 ? out : mx::astype(out, x.dtype());
}

Array timestep_sinusoidal_cos_sin(float sigma, int dim) {
    if (dim <= 0 || dim % 2 != 0) {
        throw std::runtime_error("Timestep sinusoidal dim must be positive and even");
    }
    const int half = dim / 2;
    std::vector<float> buf(static_cast<size_t>(dim));
    const double t = static_cast<double>(sigma);
    for (int k = 0; k < half; ++k) {
        const double omega = std::exp(-std::log(10000.0) * static_cast<double>(k) / static_cast<double>(half));
        const double angle = t * omega;
        buf[static_cast<size_t>(k)] = static_cast<float>(std::cos(angle));
        buf[static_cast<size_t>(half + k)] = static_cast<float>(std::sin(angle));
    }
    return Array(buf.data(), {1, dim}, mx::float32);
}

// Set VESPERFORGE_ANIMA_NO_SINK=1 to disable softmax-sink collapse and run
// explicit zero-padded 512-token cross-attention for numerical parity checks.
bool anima_sink_enabled() {
    const char* v = std::getenv("VESPERFORGE_ANIMA_NO_SINK");
    return !(v && v[0] == '1' && v[1] == '\0');
}

// Set VESPERFORGE_ANIMA_FUSED_ROPE=0 to disable both the fused self-attention
// QK RMSNorm + 3D NTK RoPE kernel and the fused cross-attention Q RMSNorm +
// FP32 pack kernel and run the stock MLX path for A/B parity checks.
bool anima_fused_rope_enabled() {
    const char* v = std::getenv("VESPERFORGE_ANIMA_FUSED_ROPE");
    return !(v && v[0] == '0' && v[1] == '\0');
}

uint64_t layernorm_adaln_fused_hit_count() noexcept {
    return g_anima_ln_adaln_hits.load(std::memory_order_relaxed);
}

uint64_t gated_residual_layernorm_adaln_fused_hit_count() noexcept {
    return g_anima_res_ln_adaln_hits.load(std::memory_order_relaxed);
}

uint64_t exact_gelu_fused_hit_count() noexcept {
    return g_anima_exact_gelu_hits.load(std::memory_order_relaxed);
}

uint64_t exact_gelu_rotate_quantize_h256_hit_count() noexcept {
    return g_anima_exact_gelu_rot_quant_hits.load(std::memory_order_relaxed);
}

uint64_t layernorm_adaln_rotate_quantize_h256_hit_count() noexcept {
    return g_anima_ln_adaln_rot_quant_hits.load(std::memory_order_relaxed);
}

uint64_t gated_residual_layernorm_adaln_rotate_quantize_h256_hit_count() noexcept {
    return g_anima_res_ln_adaln_rot_quant_hits.load(std::memory_order_relaxed);
}

uint64_t cross_attn_cast_rotate_quantize_h256_hit_count() noexcept {
    return g_anima_cross_cast_rot_quant_hits.load(std::memory_order_relaxed);
}

uint64_t anima_stream_block_materialization_count() noexcept {
    return g_anima_stream_block_materializations.load(std::memory_order_relaxed);
}

namespace {

inline constexpr auto anima_nr8_h256_header = R"metal(
#include <metal_stdlib>
using namespace metal;

inline void vf_anima_h4_reg(thread float& a0, thread float& a1, thread float& a2, thread float& a3) {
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

inline void vf_anima_h256_sg_nr8(thread float h[8], thread bool& local_nonfinite, thread float& local_amax) {
    #pragma clang fp reassociate(off) contract(off)
    #pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i) {
        if (!isfinite(h[i])) {
            local_nonfinite = true;
        }
    }
    // Pass 0 (stride 1): within each 4-element register group.
    vf_anima_h4_reg(h[0], h[1], h[2], h[3]);
    vf_anima_h4_reg(h[4], h[5], h[6], h[7]);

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

inline constexpr auto anima_h256_nr8_reg_source = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    const int groups = params[0];
    const size_t row = size_t(threadgroup_position_in_grid.y);
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const size_t row_base = row * size_t(groups) * 256ul;

    threadgroup float tg_max[32];
    float saved[ITERS][8];
    float local_amax = 0.0f;
    bool local_nonfinite = false;

    #pragma clang loop unroll(full)
    for (int it = 0; it < ITERS; ++it) {
        const int g = int(sg) + it * SG_COUNT;
        if (g < groups) {
            const size_t off0 = row_base + size_t(g) * 256ul + size_t(lane) * 8ul;
            float h[8];
#if defined(VF_ANIMA_EXACT_GELU)
            constexpr float kInvSqrt2 = 0.70710678118654752440f;
            const packed_bfloat4 x0 = *reinterpret_cast<const device packed_bfloat4*>(x + off0);
            const packed_bfloat4 x1 = *reinterpret_cast<const device packed_bfloat4*>(x + off0 + 4ul);
            const float raw[8] = {
                float(x0.x), float(x0.y), float(x0.z), float(x0.w),
                float(x1.x), float(x1.y), float(x1.z), float(x1.w)
            };
            #pragma clang loop unroll(full)
            for (int i = 0; i < 8; ++i) {
                const float x32 = raw[i];
                const float y32 = (0.5f * x32) * (1.0f + erf(x32 * kInvSqrt2));
                h[i] = float(bfloat16_t(y32));
            }
#else
            #pragma clang loop unroll(full)
            for (int i = 0; i < 8; ++i) {
                h[i] = float(OUT_T(x[off0 + size_t(i)]));
            }
#endif
            vf_anima_h256_sg_nr8(h, local_nonfinite, local_amax);
            #pragma clang loop unroll(full)
            for (int i = 0; i < 8; ++i) {
                saved[it][i] = h[i];
            }
        }
    }

    const float sg_max = simd_max(local_amax);
    const bool sg_nf = simd_any(local_nonfinite);
    if (lane == 0u) {
        tg_max[sg] = sg_nf ? INFINITY : sg_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float amax = 0.0f;
    #pragma clang loop unroll(full)
    for (int s = 0; s < SG_COUNT; ++s) {
        amax = fmax(amax, tg_max[s]);
    }
    const bool row_nonfinite = !isfinite(amax);
    const float scale = row_nonfinite ? NAN : fmax(amax / 127.0f, 1e-12f);
    const float inv_scale = row_nonfinite ? 0.0f : (1.0f / scale);

    auto q_byte = [&](float v) -> int8_t {
        const float qf = row_nonfinite ? 0.0f : clamp(rint(v * inv_scale), -127.0f, 127.0f);
        return int8_t(int(qf));
    };

    #pragma clang loop unroll(full)
    for (int it = 0; it < ITERS; ++it) {
        const int g = int(sg) + it * SG_COUNT;
        if (g < groups) {
            const size_t off0 = row_base + size_t(g) * 256ul + size_t(lane) * 8ul;
            *reinterpret_cast<device packed_char4*>(out_q + off0) = packed_char4(
                q_byte(saved[it][0]), q_byte(saved[it][1]),
                q_byte(saved[it][2]), q_byte(saved[it][3]));
            *reinterpret_cast<device packed_char4*>(out_q + off0 + 4ul) = packed_char4(
                q_byte(saved[it][4]), q_byte(saved[it][5]),
                q_byte(saved[it][6]), q_byte(saved[it][7]));
        }
    }
    if (tid == 0u) {
        out_scale[row] = scale;
    }
)metal";

inline constexpr auto anima_h256_nr8_2p_source = R"metal(
    #pragma clang fp reassociate(off) contract(off)
    const int groups = params[0];
    const size_t row = size_t(threadgroup_position_in_grid.y);
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const size_t row_base = row * size_t(groups) * 256ul;

    threadgroup float tg_max[16];
    float local_amax = 0.0f;
    bool local_nonfinite = false;

    for (int g = int(sg); g < groups; g += 16) {
        const size_t off0 = row_base + size_t(g) * 256ul + size_t(lane) * 8ul;
        float h[8];
#if defined(VF_ANIMA_EXACT_GELU)
        constexpr float kInvSqrt2 = 0.70710678118654752440f;
        const packed_bfloat4 x0 = *reinterpret_cast<const device packed_bfloat4*>(x + off0);
        const packed_bfloat4 x1 = *reinterpret_cast<const device packed_bfloat4*>(x + off0 + 4ul);
        const float raw[8] = {
            float(x0.x), float(x0.y), float(x0.z), float(x0.w),
            float(x1.x), float(x1.y), float(x1.z), float(x1.w)
        };
        #pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
            const float x32 = raw[i];
            const float y32 = (0.5f * x32) * (1.0f + erf(x32 * kInvSqrt2));
            h[i] = float(bfloat16_t(y32));
        }
#else
        #pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
            h[i] = float(OUT_T(x[off0 + size_t(i)]));
        }
#endif
        vf_anima_h256_sg_nr8(h, local_nonfinite, local_amax);
    }

    const float sg_max = simd_max(local_amax);
    const bool sg_nf = simd_any(local_nonfinite);
    if (lane == 0u) {
        tg_max[sg] = sg_nf ? INFINITY : sg_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float amax = 0.0f;
    #pragma clang loop unroll(full)
    for (int s = 0; s < 16; ++s) {
        amax = fmax(amax, tg_max[s]);
    }
    const bool row_nonfinite = !isfinite(amax);
    const float scale = row_nonfinite ? NAN : fmax(amax / 127.0f, 1e-12f);
    const float inv_scale = row_nonfinite ? 0.0f : (1.0f / scale);

    auto q_byte = [&](float v) -> int8_t {
        const float qf = row_nonfinite ? 0.0f : clamp(rint(v * inv_scale), -127.0f, 127.0f);
        return int8_t(int(qf));
    };

    for (int g = int(sg); g < groups; g += 16) {
        const size_t off0 = row_base + size_t(g) * 256ul + size_t(lane) * 8ul;
        float h[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (!row_nonfinite) {
#if defined(VF_ANIMA_EXACT_GELU)
            constexpr float kInvSqrt2 = 0.70710678118654752440f;
            const packed_bfloat4 x0 = *reinterpret_cast<const device packed_bfloat4*>(x + off0);
            const packed_bfloat4 x1 = *reinterpret_cast<const device packed_bfloat4*>(x + off0 + 4ul);
            const float raw[8] = {
                float(x0.x), float(x0.y), float(x0.z), float(x0.w),
                float(x1.x), float(x1.y), float(x1.z), float(x1.w)
            };
            #pragma clang loop unroll(full)
            for (int i = 0; i < 8; ++i) {
                const float x32 = raw[i];
                const float y32 = (0.5f * x32) * (1.0f + erf(x32 * kInvSqrt2));
                h[i] = float(bfloat16_t(y32));
            }
#else
            #pragma clang loop unroll(full)
            for (int i = 0; i < 8; ++i) {
                h[i] = float(OUT_T(x[off0 + size_t(i)]));
            }
#endif
            bool dummy_nf = false;
            float dummy_amax = 0.0f;
            vf_anima_h256_sg_nr8(h, dummy_nf, dummy_amax);
        }
        *reinterpret_cast<device packed_char4*>(out_q + off0) = packed_char4(
            q_byte(h[0]), q_byte(h[1]), q_byte(h[2]), q_byte(h[3]));
        *reinterpret_cast<device packed_char4*>(out_q + off0 + 4ul) = packed_char4(
            q_byte(h[4]), q_byte(h[5]), q_byte(h[6]), q_byte(h[7]));
    }
    if (tid == 0u) {
        out_scale[row] = scale;
    }
)metal";

} // namespace

vf::image_proj::RotatedQuantActivation exact_gelu_rotate_quantize_h256(const Array& x) {
    if (x.ndim() < 1) {
        throw std::runtime_error("exact_gelu_rotate_quantize_h256 requires rank >= 1");
    }
    const int k = x.shape(-1);
    if (k <= 0 || (k % 256) != 0) {
        throw std::runtime_error("exact_gelu_rotate_quantize_h256 requires last dim divisible by 256");
    }
    const int groups = k / 256;
    const int rows = static_cast<int>(x.size() / static_cast<size_t>(k));
    mx::Shape sshape = x.shape();
    sshape.back() = 1;

    if (rows == 0) {
        vf::image_proj::RotatedQuantActivation out;
        out.x_q = mx::zeros(x.shape(), mx::int8);
        out.x_scale = mx::zeros(sshape, mx::float32);
        return out;
    }

    if (!anima_fused_quant_enabled() ||
        !anima_fused_gelu_enabled() ||
        mx::default_device() != mx::Device::gpu ||
        x.dtype() != mx::bfloat16 ||
        anima_exact_gelu_erf_header().empty()) {
        return vf::image_proj::rotate_quantize_h256(exact_gelu(x));
    }

    const Array x_2d = x.ndim() == 2 ? x : mx::reshape(x, {rows, k});
    const int32_t params_data[8] = {groups, rows, k, 0, 0, 0, 0, 0};
    const Array params(params_data, {8}, mx::int32);
    std::vector<Array> outs;

    if (groups <= 48) {
        static const auto k_gelu_reg = vf::metal_kernel(
            "vf_anima_exact_gelu_rot_quant_h256_nr8",
            {"x", "params"},
            {"out_q", "out_scale"},
            anima_h256_nr8_reg_source,
            std::string(anima_nr8_h256_header) + "\n" + anima_exact_gelu_erf_header() +
                "\n#define VF_ANIMA_EXACT_GELU 1\n",
            true);
        const int sg_count = groups <= 16 ? groups : 16;
        const int tg_size = sg_count * 32;
        const int iters = (groups + sg_count - 1) / sg_count;
        outs = k_gelu_reg(
            {x_2d, params},
            {{rows, k}, {rows}},
            {mx::int8, mx::float32},
            {tg_size, rows, 1},
            {tg_size, 1, 1},
            {{"SG_COUNT", sg_count}, {"ITERS", iters}},
            std::nullopt,
            false,
            {});
    } else {
        static const auto k_gelu_2p = vf::metal_kernel(
            "vf_anima_exact_gelu_rot_quant_h256_nr8_2p",
            {"x", "params"},
            {"out_q", "out_scale"},
            anima_h256_nr8_2p_source,
            std::string(anima_nr8_h256_header) + "\n" + anima_exact_gelu_erf_header() +
                "\n#define VF_ANIMA_EXACT_GELU 1\n",
            true);
        outs = k_gelu_2p(
            {x_2d, params},
            {{rows, k}, {rows}},
            {mx::int8, mx::float32},
            {512, rows, 1},
            {512, 1, 1},
            {},
            std::nullopt,
            false,
            {});
    }

    g_anima_exact_gelu_rot_quant_hits.fetch_add(1, std::memory_order_relaxed);
    vf::image_proj::RotatedQuantActivation out;
    out.x_q = x.ndim() == 2 ? std::move(outs[0]) : mx::reshape(outs[0], x.shape());
    out.x_scale = mx::reshape(outs[1], sshape);
    return out;
}

vf::image_proj::RotatedQuantActivation cross_attn_cast_rotate_quantize_h256(
    const Array& x, mx::Dtype out_dtype) {
    if (x.ndim() < 1) {
        throw std::runtime_error("cross_attn_cast_rotate_quantize_h256 requires rank >= 1");
    }
    const int k = x.shape(-1);
    if (k <= 0 || (k % 256) != 0) {
        throw std::runtime_error("cross_attn_cast_rotate_quantize_h256 requires last dim divisible by 256");
    }
    const int groups = k / 256;
    const int rows = static_cast<int>(x.size() / static_cast<size_t>(k));
    mx::Shape sshape = x.shape();
    sshape.back() = 1;

    if (rows == 0) {
        vf::image_proj::RotatedQuantActivation out;
        out.x_q = mx::zeros(x.shape(), mx::int8);
        out.x_scale = mx::zeros(sshape, mx::float32);
        return out;
    }

    const bool supported_dtype =
        (x.dtype() == mx::float32 || x.dtype() == mx::bfloat16 || x.dtype() == mx::float16) &&
        (out_dtype == mx::float32 || out_dtype == mx::bfloat16 || out_dtype == mx::float16);
    if (!anima_fused_quant_enabled() ||
        mx::default_device() != mx::Device::gpu ||
        !supported_dtype) {
        const Array casted = x.dtype() == out_dtype ? x : mx::astype(x, out_dtype);
        return vf::image_proj::rotate_quantize_h256(casted);
    }

    const Array x_2d = x.ndim() == 2 ? x : mx::reshape(x, {rows, k});
    const int32_t params_data[8] = {groups, rows, k, 0, 0, 0, 0, 0};
    const Array params(params_data, {8}, mx::int32);
    std::vector<Array> outs;

    if (groups <= 48) {
        static const auto k_cast_reg = vf::metal_kernel(
            "vf_anima_cast_rot_quant_h256_nr8",
            {"x", "params"},
            {"out_q", "out_scale"},
            anima_h256_nr8_reg_source,
            anima_nr8_h256_header,
            true);
        const int sg_count = groups <= 16 ? groups : 16;
        const int tg_size = sg_count * 32;
        const int iters = (groups + sg_count - 1) / sg_count;
        outs = k_cast_reg(
            {x_2d, params},
            {{rows, k}, {rows}},
            {mx::int8, mx::float32},
            {tg_size, rows, 1},
            {tg_size, 1, 1},
            {{"SG_COUNT", sg_count}, {"ITERS", iters}, {"OUT_T", out_dtype}},
            std::nullopt,
            false,
            {});
    } else {
        static const auto k_cast_2p = vf::metal_kernel(
            "vf_anima_cast_rot_quant_h256_nr8_2p",
            {"x", "params"},
            {"out_q", "out_scale"},
            anima_h256_nr8_2p_source,
            anima_nr8_h256_header,
            true);
        outs = k_cast_2p(
            {x_2d, params},
            {{rows, k}, {rows}},
            {mx::int8, mx::float32},
            {512, rows, 1},
            {512, 1, 1},
            {{"OUT_T", out_dtype}},
            std::nullopt,
            false,
            {});
    }

    g_anima_cross_cast_rot_quant_hits.fetch_add(1, std::memory_order_relaxed);
    vf::image_proj::RotatedQuantActivation out;
    out.x_q = x.ndim() == 2 ? std::move(outs[0]) : mx::reshape(outs[0], x.shape());
    out.x_scale = mx::reshape(outs[1], sshape);
    return out;
}

vf::image_proj::RotatedQuantActivation layernorm_adaln_rotate_quantize_h256(
    const Array& x, const Array& scale, const Array& shift, float eps, mx::Dtype trunk_dtype) {
    auto fallback = [&]() {
        return vf::image_proj::rotate_quantize_h256(
            layernorm_adaln_fused(x, scale, shift, eps, trunk_dtype));
    };
    const bool supported =
        anima_fused_quant_enabled() &&
        anima_fused_norm_enabled() &&
        mx::default_device() == mx::Device::gpu &&
        x.ndim() == 2 &&
        x.shape(0) > 0 &&
        anima_norm_width_supported(x.shape(1)) &&
        x.size() >= 8 &&
        x.dtype() == mx::bfloat16 &&
        trunk_dtype == mx::bfloat16 &&
        scale.dtype() == mx::bfloat16 &&
        shift.dtype() == mx::bfloat16 &&
        scale.ndim() >= 1 && scale.ndim() <= 2 &&
        shift.ndim() >= 1 && shift.ndim() <= 2 &&
        scale.size() == static_cast<size_t>(x.shape(1)) &&
        shift.size() == static_cast<size_t>(x.shape(1)) &&
        scale.shape(scale.ndim() - 1) == x.shape(1) &&
        shift.shape(shift.ndim() - 1) == x.shape(1) &&
        is_known_row_contiguous(x) &&
        is_known_row_contiguous(scale) &&
        is_known_row_contiguous(shift);
    if (!supported) {
        return fallback();
    }
    const int rows = x.shape(0);
    const int d = x.shape(1);
    const int tg_size = d / 8;
    const int sg_count = tg_size / 32;
    static const auto kernel = vf::metal_kernel(
        "vf_anima_layernorm_adaln_rot_quant_h256_nr8",
        {"x", "sc", "shift", "params"},
        {"q_out", "scale_out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const size_t row = size_t(threadgroup_position_in_grid.y);
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const size_t row_base = row * size_t(D);
        const size_t col0 = size_t(tid) * 8ul;
        const size_t off0 = row_base + col0;

        const packed_bfloat4 x0 = *reinterpret_cast<const device packed_bfloat4*>(x + off0);
        const packed_bfloat4 x1 = *reinterpret_cast<const device packed_bfloat4*>(x + off0 + 4ul);
        float vals[8] = {
            float(x0.x), float(x0.y), float(x0.z), float(x0.w),
            float(x1.x), float(x1.y), float(x1.z), float(x1.w)
        };
        float sum = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) sum += vals[i];
        threadgroup float sh[32];
        const float sg_s = simd_sum(sum);
        if (lane == 0u) sh[sg] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float mean = simd_sum((lane < uint(SG_COUNT)) ? sh[lane] : 0.0f) / float(D);

        float vsum = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
            const float diff = vals[i] - mean;
            vsum = metal::fma(diff, diff, vsum);
        }
        const float sg_v = simd_sum(vsum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) sh[sg] = sg_v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_std = metal::precise::rsqrt(
            simd_sum((lane < uint(SG_COUNT)) ? sh[lane] : 0.0f) / float(D) + params[0]);

        const packed_bfloat4 sc0 = *reinterpret_cast<const device packed_bfloat4*>(sc + col0);
        const packed_bfloat4 sc1 = *reinterpret_cast<const device packed_bfloat4*>(sc + col0 + 4ul);
        const packed_bfloat4 sh0 = *reinterpret_cast<const device packed_bfloat4*>(shift + col0);
        const packed_bfloat4 sh1 = *reinterpret_cast<const device packed_bfloat4*>(shift + col0 + 4ul);
        auto step_h = [&](int idx, bfloat scb, bfloat shb) -> float {
            const float norm = (vals[idx] - mean) * inv_std;
            const bfloat ln_bf = bfloat(norm * 1.0f + 0.0f);
            const bfloat gain_bf = bfloat(1.0f) + scb;
            const bfloat mul_bf = ln_bf * gain_bf;
            const bfloat h_bf = mul_bf + shb;
            return float(h_bf);
        };
        float h[8] = {
            step_h(0, sc0.x, sh0.x), step_h(1, sc0.y, sh0.y),
            step_h(2, sc0.z, sh0.z), step_h(3, sc0.w, sh0.w),
            step_h(4, sc1.x, sh1.x), step_h(5, sc1.y, sh1.y),
            step_h(6, sc1.z, sh1.z), step_h(7, sc1.w, sh1.w)
        };

        bool local_nonfinite = false;
        float local_amax = 0.0f;
        vf_anima_h256_sg_nr8(h, local_nonfinite, local_amax);

        const float sg_max = simd_max(local_amax);
        const bool sg_nf = simd_any(local_nonfinite);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) sh[sg] = sg_nf ? INFINITY : sg_max;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float amax = 0.0f;
        #pragma clang loop unroll(full)
        for (int s = 0; s < SG_COUNT; ++s) {
            amax = fmax(amax, sh[s]);
        }
        const bool row_nonfinite = !isfinite(amax);
        const float q_scale = row_nonfinite ? NAN : fmax(amax / 127.0f, 1e-12f);
        const float inv_scale = row_nonfinite ? 0.0f : (1.0f / q_scale);

        auto q_byte = [&](float v) -> int8_t {
            const float qf = row_nonfinite ? 0.0f : clamp(rint(v * inv_scale), -127.0f, 127.0f);
            return int8_t(int(qf));
        };
        *reinterpret_cast<device packed_char4*>(q_out + off0) =
            packed_char4(q_byte(h[0]), q_byte(h[1]), q_byte(h[2]), q_byte(h[3]));
        *reinterpret_cast<device packed_char4*>(q_out + off0 + 4ul) =
            packed_char4(q_byte(h[4]), q_byte(h[5]), q_byte(h[6]), q_byte(h[7]));
        if (tid == 0u) {
            scale_out[row] = q_scale;
        }
        )metal",
        anima_nr8_h256_header,
        false);
    const float params_data[8] = {eps, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const Array params(params_data, {8}, mx::float32);
    g_anima_ln_adaln_rot_quant_hits.fetch_add(1, std::memory_order_relaxed);
    auto outs = kernel(
        {x, mx::reshape(scale, {d}), mx::reshape(shift, {d}), params},
        {{rows, d}, {rows, 1}},
        {mx::int8, mx::float32},
        {tg_size, rows, 1},
        {tg_size, 1, 1},
        {{"D", d}, {"SG_COUNT", sg_count}},
        std::nullopt,
        false,
        {});
    vf::image_proj::RotatedQuantActivation out;
    out.x_q = std::move(outs[0]);
    out.x_scale = std::move(outs[1]);
    return out;
}

std::pair<Array, vf::image_proj::RotatedQuantActivation>
gated_residual_layernorm_adaln_rotate_quantize_h256(const Array& x,
                                                    const Array& gate,
                                                    const Array& update,
                                                    const Array& scale,
                                                    const Array& shift,
                                                    float eps,
                                                    mx::Dtype trunk_dtype) {
    auto fallback = [&]() -> std::pair<Array, vf::image_proj::RotatedQuantActivation> {
        auto [y, h] = gated_residual_layernorm_adaln_fused(
            x, gate, update, scale, shift, eps, trunk_dtype);
        auto qx = vf::image_proj::rotate_quantize_h256(h);
        return {std::move(y), std::move(qx)};
    };
    const bool supported =
        anima_fused_quant_enabled() &&
        anima_fused_norm_enabled() &&
        mx::default_device() == mx::Device::gpu &&
        x.ndim() == 2 &&
        x.shape(0) > 0 &&
        update.shape() == x.shape() &&
        anima_norm_width_supported(x.shape(1)) &&
        x.size() >= 8 &&
        x.dtype() == mx::bfloat16 &&
        update.dtype() == mx::bfloat16 &&
        gate.dtype() == mx::bfloat16 &&
        scale.dtype() == mx::bfloat16 &&
        shift.dtype() == mx::bfloat16 &&
        trunk_dtype == mx::bfloat16 &&
        gate.ndim() >= 1 && gate.ndim() <= 2 &&
        scale.ndim() >= 1 && scale.ndim() <= 2 &&
        shift.ndim() >= 1 && shift.ndim() <= 2 &&
        gate.size() == static_cast<size_t>(x.shape(1)) &&
        scale.size() == static_cast<size_t>(x.shape(1)) &&
        shift.size() == static_cast<size_t>(x.shape(1)) &&
        gate.shape(gate.ndim() - 1) == x.shape(1) &&
        scale.shape(scale.ndim() - 1) == x.shape(1) &&
        shift.shape(shift.ndim() - 1) == x.shape(1) &&
        is_known_row_contiguous(x) &&
        is_known_row_contiguous(update) &&
        is_known_row_contiguous(gate) &&
        is_known_row_contiguous(scale) &&
        is_known_row_contiguous(shift);
    if (!supported) {
        return fallback();
    }
    const int rows = x.shape(0);
    const int d = x.shape(1);
    const int tg_size = d / 8;
    const int sg_count = tg_size / 32;
    static const auto kernel = vf::metal_kernel(
        "vf_anima_gated_residual_layernorm_adaln_rot_quant_h256_nr8",
        {"x", "gate", "upd", "sc", "shift", "params"},
        {"y_out", "q_out", "scale_out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const size_t row = size_t(threadgroup_position_in_grid.y);
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const size_t row_base = row * size_t(D);
        const size_t col0 = size_t(tid) * 8ul;
        const size_t off0 = row_base + col0;

        const packed_bfloat4 x0 = *reinterpret_cast<const device packed_bfloat4*>(x + off0);
        const packed_bfloat4 x1 = *reinterpret_cast<const device packed_bfloat4*>(x + off0 + 4ul);
        const packed_bfloat4 u0 = *reinterpret_cast<const device packed_bfloat4*>(upd + off0);
        const packed_bfloat4 u1 = *reinterpret_cast<const device packed_bfloat4*>(upd + off0 + 4ul);
        const packed_bfloat4 g0 = *reinterpret_cast<const device packed_bfloat4*>(gate + col0);
        const packed_bfloat4 g1 = *reinterpret_cast<const device packed_bfloat4*>(gate + col0 + 4ul);

        float vals[8];
        auto step_y = [&](bfloat xb, bfloat gb, bfloat ub, int idx) -> bfloat {
            const bfloat prod = gb * ub;
            const bfloat yb = xb + prod;
            vals[idx] = float(yb);
            return yb;
        };
        *reinterpret_cast<device packed_bfloat4*>(y_out + off0) = packed_bfloat4(
            step_y(x0.x, g0.x, u0.x, 0), step_y(x0.y, g0.y, u0.y, 1),
            step_y(x0.z, g0.z, u0.z, 2), step_y(x0.w, g0.w, u0.w, 3));
        *reinterpret_cast<device packed_bfloat4*>(y_out + off0 + 4ul) = packed_bfloat4(
            step_y(x1.x, g1.x, u1.x, 4), step_y(x1.y, g1.y, u1.y, 5),
            step_y(x1.z, g1.z, u1.z, 6), step_y(x1.w, g1.w, u1.w, 7));

        float sum = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) sum += vals[i];
        threadgroup float sh[32];
        const float sg_s = simd_sum(sum);
        if (lane == 0u) sh[sg] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float mean = simd_sum((lane < uint(SG_COUNT)) ? sh[lane] : 0.0f) / float(D);

        float vsum = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
            const float diff = vals[i] - mean;
            vsum = metal::fma(diff, diff, vsum);
        }
        const float sg_v = simd_sum(vsum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) sh[sg] = sg_v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_std = metal::precise::rsqrt(
            simd_sum((lane < uint(SG_COUNT)) ? sh[lane] : 0.0f) / float(D) + params[0]);

        const packed_bfloat4 sc0 = *reinterpret_cast<const device packed_bfloat4*>(sc + col0);
        const packed_bfloat4 sc1 = *reinterpret_cast<const device packed_bfloat4*>(sc + col0 + 4ul);
        const packed_bfloat4 sh0 = *reinterpret_cast<const device packed_bfloat4*>(shift + col0);
        const packed_bfloat4 sh1 = *reinterpret_cast<const device packed_bfloat4*>(shift + col0 + 4ul);
        auto step_h = [&](int idx, bfloat scb, bfloat shb) -> float {
            const float norm = (vals[idx] - mean) * inv_std;
            const bfloat ln_bf = bfloat(norm * 1.0f + 0.0f);
            const bfloat gain_bf = bfloat(1.0f) + scb;
            const bfloat mul_bf = ln_bf * gain_bf;
            const bfloat h_bf = mul_bf + shb;
            return float(h_bf);
        };
        float h[8] = {
            step_h(0, sc0.x, sh0.x), step_h(1, sc0.y, sh0.y),
            step_h(2, sc0.z, sh0.z), step_h(3, sc0.w, sh0.w),
            step_h(4, sc1.x, sh1.x), step_h(5, sc1.y, sh1.y),
            step_h(6, sc1.z, sh1.z), step_h(7, sc1.w, sh1.w)
        };

        bool local_nonfinite = false;
        float local_amax = 0.0f;
        vf_anima_h256_sg_nr8(h, local_nonfinite, local_amax);

        const float sg_max = simd_max(local_amax);
        const bool sg_nf = simd_any(local_nonfinite);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) sh[sg] = sg_nf ? INFINITY : sg_max;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float amax = 0.0f;
        #pragma clang loop unroll(full)
        for (int s = 0; s < SG_COUNT; ++s) {
            amax = fmax(amax, sh[s]);
        }
        const bool row_nonfinite = !isfinite(amax);
        const float q_scale = row_nonfinite ? NAN : fmax(amax / 127.0f, 1e-12f);
        const float inv_scale = row_nonfinite ? 0.0f : (1.0f / q_scale);

        auto q_byte = [&](float v) -> int8_t {
            const float qf = row_nonfinite ? 0.0f : clamp(rint(v * inv_scale), -127.0f, 127.0f);
            return int8_t(int(qf));
        };
        *reinterpret_cast<device packed_char4*>(q_out + off0) =
            packed_char4(q_byte(h[0]), q_byte(h[1]), q_byte(h[2]), q_byte(h[3]));
        *reinterpret_cast<device packed_char4*>(q_out + off0 + 4ul) =
            packed_char4(q_byte(h[4]), q_byte(h[5]), q_byte(h[6]), q_byte(h[7]));
        if (tid == 0u) {
            scale_out[row] = q_scale;
        }
        )metal",
        anima_nr8_h256_header,
        false);
    const float params_data[8] = {eps, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const Array params(params_data, {8}, mx::float32);
    g_anima_res_ln_adaln_rot_quant_hits.fetch_add(1, std::memory_order_relaxed);
    auto outs = kernel(
        {x, mx::reshape(gate, {d}), update, mx::reshape(scale, {d}), mx::reshape(shift, {d}), params},
        {{rows, d}, {rows, d}, {rows, 1}},
        {mx::bfloat16, mx::int8, mx::float32},
        {tg_size, rows, 1},
        {tg_size, 1, 1},
        {{"D", d}, {"SG_COUNT", sg_count}},
        std::nullopt,
        false,
        {});
    vf::image_proj::RotatedQuantActivation qx;
    qx.x_q = std::move(outs[1]);
    qx.x_scale = std::move(outs[2]);
    return {std::move(outs[0]), std::move(qx)};
}

Array exact_gelu(const Array& x) {
    const uint64_t n = static_cast<uint64_t>(x.size());
    const uint64_t groups = (n + 3ULL) / 4ULL;
    const uint64_t tg = std::min<uint64_t>(groups, 256ULL);
    const uint64_t grid = tg > 0 ? ((groups + tg - 1ULL) / tg) * tg : 0ULL;
    if (anima_fused_gelu_enabled() &&
        mx::default_device() == mx::Device::gpu &&
        x.dtype() == mx::bfloat16 &&
        n >= 8ULL &&
        grid > 0ULL && grid <= static_cast<uint64_t>(std::numeric_limits<int>::max()) &&
        is_known_row_contiguous(x) &&
        !anima_exact_gelu_erf_header().empty()) {
        return exact_gelu_bf16_metal(x);
    }
    return exact_gelu_stock(x);
}

Array layernorm_adaln_fused(const Array& x,
                            const Array& scale,
                            const Array& shift,
                            float eps,
                            mx::Dtype trunk_dtype) {
    auto fallback = [&]() {
        return modulate_norm(
            mx::fast::layer_norm(x, std::nullopt, std::nullopt, eps), scale, shift, trunk_dtype);
    };
    const bool supported =
        anima_fused_norm_enabled() &&
        mx::default_device() == mx::Device::gpu &&
        x.ndim() == 2 &&
        x.shape(0) > 0 &&
        anima_norm_width_supported(x.shape(1)) &&
        x.size() >= 8 &&
        x.dtype() == mx::bfloat16 &&
        trunk_dtype == mx::bfloat16 &&
        scale.dtype() == mx::bfloat16 &&
        shift.dtype() == mx::bfloat16 &&
        scale.ndim() >= 1 && scale.ndim() <= 2 &&
        shift.ndim() >= 1 && shift.ndim() <= 2 &&
        scale.size() == static_cast<size_t>(x.shape(1)) &&
        shift.size() == static_cast<size_t>(x.shape(1)) &&
        scale.shape(scale.ndim() - 1) == x.shape(1) &&
        shift.shape(shift.ndim() - 1) == x.shape(1) &&
        is_known_row_contiguous(x) &&
        is_known_row_contiguous(scale) &&
        is_known_row_contiguous(shift);
    if (!supported) {
        return fallback();
    }
    const int rows = x.shape(0);
    const int d = x.shape(1);
    const int tg_size = d / 8;
    const int sg_count = tg_size / 32;
    static const auto kernel = vf::metal_kernel(
        "vf_anima_layernorm_adaln_nr8",
        {"x", "sc", "shift", "eps"},
        {"h_out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const size_t row = size_t(threadgroup_position_in_grid.y);
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const size_t row_base = row * size_t(D);
        const size_t col0 = size_t(tid) * 8ul;
        const size_t off0 = row_base + col0;

        const packed_bfloat4 x0 = *reinterpret_cast<const device packed_bfloat4*>(x + off0);
        const packed_bfloat4 x1 = *reinterpret_cast<const device packed_bfloat4*>(x + off0 + 4ul);
        float vals[8] = {
            float(x0.x), float(x0.y), float(x0.z), float(x0.w),
            float(x1.x), float(x1.y), float(x1.z), float(x1.w)
        };
        float sum = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) sum += vals[i];
        threadgroup float sh[32];
        const float sg_s = simd_sum(sum);
        if (lane == 0u) sh[sg] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float mean = simd_sum((lane < uint(SG_COUNT)) ? sh[lane] : 0.0f) / float(D);

        float vsum = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
            const float diff = vals[i] - mean;
            vsum = metal::fma(diff, diff, vsum);
        }
        const float sg_v = simd_sum(vsum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) sh[sg] = sg_v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_std = metal::precise::rsqrt(
            simd_sum((lane < uint(SG_COUNT)) ? sh[lane] : 0.0f) / float(D) + eps[0]);

        const packed_bfloat4 sc0 = *reinterpret_cast<const device packed_bfloat4*>(sc + col0);
        const packed_bfloat4 sc1 = *reinterpret_cast<const device packed_bfloat4*>(sc + col0 + 4ul);
        const packed_bfloat4 sh0 = *reinterpret_cast<const device packed_bfloat4*>(shift + col0);
        const packed_bfloat4 sh1 = *reinterpret_cast<const device packed_bfloat4*>(shift + col0 + 4ul);
        auto step_h = [&](int idx, bfloat scb, bfloat shb) -> bfloat {
            const float norm = (vals[idx] - mean) * inv_std;
            const bfloat ln_bf = bfloat(norm * 1.0f + 0.0f);
            const bfloat gain_bf = bfloat(1.0f) + scb;
            const bfloat mul_bf = ln_bf * gain_bf;
            return mul_bf + shb;
        };
        *reinterpret_cast<device packed_bfloat4*>(h_out + off0) = packed_bfloat4(
            step_h(0, sc0.x, sh0.x), step_h(1, sc0.y, sh0.y),
            step_h(2, sc0.z, sh0.z), step_h(3, sc0.w, sh0.w));
        *reinterpret_cast<device packed_bfloat4*>(h_out + off0 + 4ul) = packed_bfloat4(
            step_h(4, sc1.x, sh1.x), step_h(5, sc1.y, sh1.y),
            step_h(6, sc1.z, sh1.z), step_h(7, sc1.w, sh1.w));
        )metal",
        "",
        false);
    g_anima_ln_adaln_hits.fetch_add(1, std::memory_order_relaxed);
    return kernel(
        {x, mx::reshape(scale, {d}), mx::reshape(shift, {d}), Array({eps}, mx::float32)},
        {{rows, d}},
        {mx::bfloat16},
        {tg_size, rows, 1},
        {tg_size, 1, 1},
        {{"D", d}, {"SG_COUNT", sg_count}},
        std::nullopt,
        false,
        {})[0];
}

std::pair<Array, Array> gated_residual_layernorm_adaln_fused(const Array& x,
                                                             const Array& gate,
                                                             const Array& update,
                                                             const Array& scale,
                                                             const Array& shift,
                                                             float eps,
                                                             mx::Dtype trunk_dtype) {
    auto fallback = [&]() -> std::pair<Array, Array> {
        auto y = add_gated(x, gate, update);
        auto h = layernorm_adaln_fused(y, scale, shift, eps, trunk_dtype);
        return {std::move(y), std::move(h)};
    };
    const bool supported =
        anima_fused_norm_enabled() &&
        mx::default_device() == mx::Device::gpu &&
        x.ndim() == 2 &&
        x.shape(0) > 0 &&
        update.shape() == x.shape() &&
        anima_norm_width_supported(x.shape(1)) &&
        x.size() >= 8 &&
        x.dtype() == mx::bfloat16 &&
        update.dtype() == mx::bfloat16 &&
        gate.dtype() == mx::bfloat16 &&
        scale.dtype() == mx::bfloat16 &&
        shift.dtype() == mx::bfloat16 &&
        trunk_dtype == mx::bfloat16 &&
        gate.ndim() >= 1 && gate.ndim() <= 2 &&
        scale.ndim() >= 1 && scale.ndim() <= 2 &&
        shift.ndim() >= 1 && shift.ndim() <= 2 &&
        gate.size() == static_cast<size_t>(x.shape(1)) &&
        scale.size() == static_cast<size_t>(x.shape(1)) &&
        shift.size() == static_cast<size_t>(x.shape(1)) &&
        gate.shape(gate.ndim() - 1) == x.shape(1) &&
        scale.shape(scale.ndim() - 1) == x.shape(1) &&
        shift.shape(shift.ndim() - 1) == x.shape(1) &&
        is_known_row_contiguous(x) &&
        is_known_row_contiguous(update) &&
        is_known_row_contiguous(gate) &&
        is_known_row_contiguous(scale) &&
        is_known_row_contiguous(shift);
    if (!supported) {
        return fallback();
    }
    const int rows = x.shape(0);
    const int d = x.shape(1);
    const int tg_size = d / 8;
    const int sg_count = tg_size / 32;
    static const auto kernel = vf::metal_kernel(
        "vf_anima_gated_residual_layernorm_adaln_nr8",
        {"x", "gate", "upd", "sc", "shift", "eps"},
        {"y_out", "h_out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const size_t row = size_t(threadgroup_position_in_grid.y);
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const size_t row_base = row * size_t(D);
        const size_t col0 = size_t(tid) * 8ul;
        const size_t off0 = row_base + col0;

        const packed_bfloat4 x0 = *reinterpret_cast<const device packed_bfloat4*>(x + off0);
        const packed_bfloat4 x1 = *reinterpret_cast<const device packed_bfloat4*>(x + off0 + 4ul);
        const packed_bfloat4 u0 = *reinterpret_cast<const device packed_bfloat4*>(upd + off0);
        const packed_bfloat4 u1 = *reinterpret_cast<const device packed_bfloat4*>(upd + off0 + 4ul);
        const packed_bfloat4 g0 = *reinterpret_cast<const device packed_bfloat4*>(gate + col0);
        const packed_bfloat4 g1 = *reinterpret_cast<const device packed_bfloat4*>(gate + col0 + 4ul);

        float vals[8];
        auto step_y = [&](bfloat xb, bfloat gb, bfloat ub, int idx) -> bfloat {
            const bfloat prod = gb * ub;
            const bfloat yb = xb + prod;
            vals[idx] = float(yb);
            return yb;
        };
        *reinterpret_cast<device packed_bfloat4*>(y_out + off0) = packed_bfloat4(
            step_y(x0.x, g0.x, u0.x, 0), step_y(x0.y, g0.y, u0.y, 1),
            step_y(x0.z, g0.z, u0.z, 2), step_y(x0.w, g0.w, u0.w, 3));
        *reinterpret_cast<device packed_bfloat4*>(y_out + off0 + 4ul) = packed_bfloat4(
            step_y(x1.x, g1.x, u1.x, 4), step_y(x1.y, g1.y, u1.y, 5),
            step_y(x1.z, g1.z, u1.z, 6), step_y(x1.w, g1.w, u1.w, 7));

        float sum = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) sum += vals[i];
        threadgroup float sh[32];
        const float sg_s = simd_sum(sum);
        if (lane == 0u) sh[sg] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float mean = simd_sum((lane < uint(SG_COUNT)) ? sh[lane] : 0.0f) / float(D);

        float vsum = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
            const float diff = vals[i] - mean;
            vsum = metal::fma(diff, diff, vsum);
        }
        const float sg_v = simd_sum(vsum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) sh[sg] = sg_v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_std = metal::precise::rsqrt(
            simd_sum((lane < uint(SG_COUNT)) ? sh[lane] : 0.0f) / float(D) + eps[0]);

        const packed_bfloat4 sc0 = *reinterpret_cast<const device packed_bfloat4*>(sc + col0);
        const packed_bfloat4 sc1 = *reinterpret_cast<const device packed_bfloat4*>(sc + col0 + 4ul);
        const packed_bfloat4 sh0 = *reinterpret_cast<const device packed_bfloat4*>(shift + col0);
        const packed_bfloat4 sh1 = *reinterpret_cast<const device packed_bfloat4*>(shift + col0 + 4ul);
        auto step_h = [&](int idx, bfloat scb, bfloat shb) -> bfloat {
            const float norm = (vals[idx] - mean) * inv_std;
            const bfloat ln_bf = bfloat(norm * 1.0f + 0.0f);
            const bfloat gain_bf = bfloat(1.0f) + scb;
            const bfloat mul_bf = ln_bf * gain_bf;
            return mul_bf + shb;
        };
        *reinterpret_cast<device packed_bfloat4*>(h_out + off0) = packed_bfloat4(
            step_h(0, sc0.x, sh0.x), step_h(1, sc0.y, sh0.y),
            step_h(2, sc0.z, sh0.z), step_h(3, sc0.w, sh0.w));
        *reinterpret_cast<device packed_bfloat4*>(h_out + off0 + 4ul) = packed_bfloat4(
            step_h(4, sc1.x, sh1.x), step_h(5, sc1.y, sh1.y),
            step_h(6, sc1.z, sh1.z), step_h(7, sc1.w, sh1.w));
        )metal",
        "",
        false);
    g_anima_res_ln_adaln_hits.fetch_add(1, std::memory_order_relaxed);
    auto outs = kernel(
        {x, mx::reshape(gate, {d}), update, mx::reshape(scale, {d}), mx::reshape(shift, {d}),
         Array({eps}, mx::float32)},
        {{rows, d}, {rows, d}},
        {mx::bfloat16, mx::bfloat16},
        {tg_size, rows, 1},
        {tg_size, 1, 1},
        {{"D", d}, {"SG_COUNT", sg_count}},
        std::nullopt,
        false,
        {});
    return {std::move(outs[0]), std::move(outs[1])};
}

std::pair<Array, Array> qk_norm_3d_ntk_rope_fused(
    const Array& q, const Array& k,
    const Array& q_norm_weight, const Array& k_norm_weight,
    const Rope3DTable& rope, float eps,
    bool output_bhld,
    mx::StreamOrDevice stream) {
    if (!qk_norm_3d_ntk_rope_supported(q, k, q_norm_weight, k_norm_weight, rope)) {
        throw std::invalid_argument(
            "qk_norm_3d_ntk_rope_fused requires [L, H, D] FP32/BF16/FP16 inputs with D in {32, 64, 128}");
    }
    const int l_img = q.shape(0);
    const int h = q.shape(1);
    const int dh = q.shape(2);
    const mx::Shape out_shape = output_bhld ? mx::Shape{1, h, l_img, dh} : mx::Shape{l_img, h, dh};
    if (l_img == 0) {
        return {mx::zeros(out_shape, q.dtype(), stream), mx::zeros(out_shape, q.dtype(), stream)};
    }
    static const auto kernel = vf::metal_kernel(
        "vf_anima_qk_norm_rope_3d",
        {"q", "k", "q_w", "k_w", "cosine", "sine", "norm_eps"},
        {"q_out", "k_out"},
        anima_qk_norm_rope_3d_source,
        anima_qk_norm_rope_header,
        true);
    const int round_t = q.dtype() == mx::float32 ? 0 : 1;
    auto outs = kernel(
        {q, k, q_norm_weight, k_norm_weight, rope.cos, rope.sin, Array(eps, mx::float32)},
        {out_shape, out_shape},
        {q.dtype(), k.dtype()},
        {32, 2 * h, l_img},
        {32, 1, 1},
        {{"T", q.dtype()},
         {"D", dh},
         {"HALF_T", rope.half_t},
         {"ROUND_T", round_t},
         {"OUT_BHLD", output_bhld ? 1 : 0}},
        std::nullopt,
        false,
        stream);
    return {std::move(outs[0]), std::move(outs[1])};
}

CrossKvCache precompute_cross_kv(const Weights& w, const Array& context_valid,
                                 const DitConfig& cfg, bool use_sink,
                                 const AnimaLoraBypasses* bypasses) {
    const int t_valid = context_valid.shape(0);
    const int h = cfg.num_heads;
    const int dh = cfg.head_dim;
    const auto trunk_dtype = vf::image_proj::infer_activation_dtype(
        w.get("blocks.0.cross_attn.k_proj.weight"));

    CrossKvCache cache;
    cache.valid_tokens = t_valid;
    cache.use_sink = use_sink;

    Array ctx = context_valid.dtype() == trunk_dtype ? context_valid : mx::astype(context_valid, trunk_dtype);
    const int pad_needed = std::max(0, cfg.context_pad_len - t_valid);
    if (use_sink) {
        cache.pad_tokens = pad_needed;
    } else {
        cache.pad_tokens = 0;
        if (pad_needed > 0) {
            const auto zeros = mx::zeros({pad_needed, context_valid.shape(1)}, trunk_dtype);
            ctx = mx::concatenate({ctx, zeros}, 0);
        }
    }

    std::optional<vf::image_proj::RotatedQuantActivation> ctx_qx;
    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string blk = "blocks." + std::to_string(i);
        if (vf::image_proj::is_int8_convrot_layer(w, blk + ".cross_attn.k_proj") ||
            vf::image_proj::is_int8_convrot_layer(w, blk + ".cross_attn.v_proj")) {
            ctx_qx = vf::image_proj::rotate_quantize_h256(ctx);
            break;
        }
    }
    const auto* ctx_qx_ptr = ctx_qx ? &*ctx_qx : nullptr;

    const int t_ctx = ctx.shape(0);
    cache.layers.resize(static_cast<size_t>(cfg.num_layers));
    std::vector<Array> projected;
    projected.reserve(2 * cache.layers.size());
    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string blk = "blocks." + std::to_string(i);
        const std::string k_key = blk + ".cross_attn.k_proj";
        const std::string v_key = blk + ".cross_attn.v_proj";
        auto k = mx::reshape(
            vf::image_proj::linear_auto_shared(ctx, ctx_qx_ptr, w, k_key, bypasses_for(bypasses, k_key)),
            {t_ctx, h, dh});
        k = mx::fast::rms_norm(k, w.get(blk + ".cross_attn.k_norm.weight"), cfg.norm_eps);
        const auto v = mx::reshape(
            vf::image_proj::linear_auto_shared(ctx, ctx_qx_ptr, w, v_key, bypasses_for(bypasses, v_key)),
            {t_ctx, h, dh});

        auto k_t = mx::transpose(mx::expand_dims(k, 0), {0, 2, 1, 3});
        auto v_t = mx::transpose(mx::expand_dims(v, 0), {0, 2, 1, 3});
        cache.layers[static_cast<size_t>(i)].k =
            k_t.dtype() == mx::float32 ? std::move(k_t) : mx::astype(k_t, mx::float32);
        cache.layers[static_cast<size_t>(i)].v =
            v_t.dtype() == mx::float32 ? std::move(v_t) : mx::astype(v_t, mx::float32);
        projected.push_back(cache.layers[static_cast<size_t>(i)].k);
        projected.push_back(cache.layers[static_cast<size_t>(i)].v);
    }
    mx::eval(projected);
    return cache;
}

Array dit_forward_step(const Weights& w, const Array& latent_nchw,
                       const CrossKvCache& cross_kv, const Rope3DTable& rope,
                       float sigma, const DitConfig& cfg,
                       const AnimaLoraBypasses* bypasses,
                       const AnimaDitLayerStream* stream) {
    validate_dit_layer_stream(stream, cfg);
    const auto trunk_dtype = resolve_trunk_dtype(w, cfg, stream);
    const auto tc = compute_timestep_cond(w, sigma, cfg, trunk_dtype, bypasses);
    return dit_forward_modulated(w, latent_nchw, cross_kv, rope,
                                 compute_step_modulation(w, tc, cfg, bypasses),
                                 cfg, bypasses, stream);
}

std::pair<Array, Array> dit_forward_pair(const Weights& w, const Array& latent_nchw,
                                         const CrossKvCache& cond_kv,
                                         const CrossKvCache& uncond_kv,
                                         const Rope3DTable& rope, float sigma,
                                         const DitConfig& cfg,
                                         const AnimaLoraBypasses* bypasses,
                                         const AnimaDitLayerStream* stream) {
    validate_dit_layer_stream(stream, cfg);
    const auto trunk_dtype = resolve_trunk_dtype(w, cfg, stream);
    const auto tc = compute_timestep_cond(w, sigma, cfg, trunk_dtype, bypasses);
    return dit_forward_pair_modulated(w, latent_nchw, cond_kv, uncond_kv, rope,
                                      compute_step_modulation(w, tc, cfg, bypasses),
                                      cfg, bypasses, stream);
}

Array euler_step(const Array& x, const Array& velocity, float sigma, float sigma_next) {
    const auto x32 = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
    const auto v32 = velocity.dtype() == mx::float32 ? velocity : mx::astype(velocity, mx::float32);
    return x32 + Array(sigma_next - sigma, mx::float32) * v32;
}

Array er_sde3_step(const Array& x, const Array& d0,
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

} // namespace vf::anima

extern "C" int vf_anima_run_new(const VfAnimaRequest* req, void** out_run,
                                char* error, size_t error_cap) noexcept {
    using namespace vf::anima;
    if (out_run) *out_run = nullptr;
    try {
        if (!req || !out_run) {
            write_error(error, error_cap, "Null request or output handle pointer");
            return -1;
        }
        if (!req->text_encoder || req->text_encoder[0] == '\0' ||
            !req->transformer || req->transformer[0] == '\0' ||
            !req->vae || req->vae[0] == '\0') {
            write_error(error, error_cap, "Anima requires text_encoder, transformer, and vae paths");
            return -1;
        }
        if (req->width < 16 || req->width > 4096 || req->height < 16 || req->height > 4096 ||
            req->width % 16 != 0 || req->height % 16 != 0) {
            write_error(error, error_cap, "Anima width and height must be multiples of 16 from 16 to 4096");
            return -1;
        }
        if (!req->sigmas || req->sigma_count < 2) {
            write_error(error, error_cap, "Anima requires at least 2 sigma values");
            return -1;
        }
        for (size_t i = 0; i < req->sigma_count; ++i) {
            if (!std::isfinite(req->sigmas[i])) {
                write_error(error, error_cap, "Anima sigma schedule contains nonfinite values");
                return -1;
            }
        }
        if (req->sampler_kind != 0 && req->sampler_kind != 1) {
            write_error(error, error_cap, "Anima sampler_kind must be 0 (Euler) or 1 (ErSde3)");
            return -1;
        }
        if (req->sampler_kind == 1 && !req->er_sde_coeffs) {
            write_error(error, error_cap, "ER-SDE-3 sampler requires precomputed step coefficients");
            return -1;
        }
        if (!std::isfinite(req->cfg_scale) || req->cfg_scale < 0.0f) {
            write_error(error, error_cap, "Anima cfg_scale must be finite and non-negative");
            return -1;
        }
        if (req->lora_count > 0) {
            if (!req->lora_paths || !req->lora_scales) {
                write_error(error, error_cap, "Anima lora_paths and lora_scales must be non-null");
                return -1;
            }
            for (size_t i = 0; i < req->lora_count; ++i) {
                if (!req->lora_paths[i] || req->lora_paths[i][0] == '\0') {
                    write_error(error, error_cap, "Anima lora_paths entry must be non-empty");
                    return -1;
                }
            }
        }
        if (!req->pos_qwen_ids || !req->pos_qwen_mask || req->pos_qwen_len == 0 ||
            !req->pos_t5_ids || !req->pos_t5_mask || req->pos_t5_len == 0) {
            write_error(error, error_cap, "Anima requires non-empty positive Qwen and T5 token sequences");
            return -1;
        }
        const bool use_cfg = std::fabs(req->cfg_scale - 1.0f) > 1e-6f;
        if (use_cfg && (!req->neg_qwen_ids || !req->neg_qwen_mask || req->neg_qwen_len == 0 ||
                        !req->neg_t5_ids || !req->neg_t5_mask || req->neg_t5_len == 0)) {
            write_error(error, error_cap, "Anima CFG != 1.0 requires non-empty negative token sequences");
            return -1;
        }

        auto run = std::make_unique<AnimaRun>(*req);
        *out_run = run.release();
        return 0;
    } catch (const std::exception& ex) {
        write_error(error, error_cap, ex.what());
        return -1;
    } catch (...) {
        write_error(error, error_cap, "Unknown non-standard exception creating Anima run");
        return -1;
    }
}

extern "C" int vf_anima_run_step(void* run, VfAnimaRunStep* out_step,
                                 char* error, size_t error_cap) noexcept {
    using namespace vf::anima;
    try {
        if (!run) {
            write_error(error, error_cap, "Null Anima run handle");
            return -1;
        }
        auto* r = static_cast<AnimaRun*>(run);
        const VfAnimaRunStep step = r->step();
        if (out_step) {
            *out_step = step;
        }
        return 0;
    } catch (const std::exception& ex) {
        write_error(error, error_cap, ex.what());
        return -1;
    } catch (...) {
        write_error(error, error_cap, "Unknown non-standard exception stepping Anima run");
        return -1;
    }
}

extern "C" uint8_t* vf_anima_run_take_rgb8(void* run, uint32_t* out_width, uint32_t* out_height,
                                           size_t* out_len, char* error, size_t error_cap) noexcept {
    using namespace vf::anima;
    try {
        if (!run) {
            write_error(error, error_cap, "Null Anima run handle");
            return nullptr;
        }
        auto* r = static_cast<AnimaRun*>(run);
        uint32_t w = 0;
        uint32_t h = 0;
        auto bytes = r->take_rgb8(w, h);
        auto buf = std::make_unique<uint8_t[]>(bytes.size());
        if (!bytes.empty()) {
            std::memcpy(buf.get(), bytes.data(), bytes.size());
        }
        if (out_width) *out_width = w;
        if (out_height) *out_height = h;
        if (out_len) *out_len = bytes.size();
        return buf.release();
    } catch (const std::exception& ex) {
        write_error(error, error_cap, ex.what());
        return nullptr;
    } catch (...) {
        write_error(error, error_cap, "Unknown non-standard exception reading Anima RGB8 frame");
        return nullptr;
    }
}

extern "C" void vf_anima_free_u8_buf(uint8_t* ptr) noexcept {
    delete[] ptr;
}

extern "C" int vf_anima_run_write_png(void* run, const char* output_path,
                                      char* error, size_t error_cap) noexcept {
    using namespace vf::anima;
    try {
        if (!run || !output_path || output_path[0] == '\0') {
            write_error(error, error_cap, "Null Anima run handle or empty output path");
            return -1;
        }
        static_cast<AnimaRun*>(run)->write_png(output_path);
        return 0;
    } catch (const std::exception& ex) {
        write_error(error, error_cap, ex.what());
        return -1;
    } catch (...) {
        write_error(error, error_cap, "Unknown non-standard exception writing Anima PNG");
        return -1;
    }
}

extern "C" int vf_anima_run_receipt(const void* run, VfAnimaReceipt* out_receipt,
                                    char* error, size_t error_cap) noexcept {
    using namespace vf::anima;
    try {
        if (!run || !out_receipt) {
            write_error(error, error_cap, "Null Anima run handle or receipt pointer");
            return -1;
        }
        *out_receipt = static_cast<const AnimaRun*>(run)->receipt();
        return 0;
    } catch (const std::exception& ex) {
        write_error(error, error_cap, ex.what());
        return -1;
    } catch (...) {
        write_error(error, error_cap, "Unknown non-standard exception reading Anima receipt");
        return -1;
    }
}

extern "C" void vf_anima_run_free(void* run) noexcept {
    delete static_cast<vf::anima::AnimaRun*>(run);
}

extern "C" int vf_anima_generate(const void* req_ptr, void* receipt_ptr,
                                 char* error, size_t error_cap) noexcept {
    using namespace vf::anima;
    if (!req_ptr || !receipt_ptr) {
        write_error(error, error_cap, "Null request or receipt pointer");
        return -1;
    }
    const auto& req = *static_cast<const VfAnimaRequest*>(req_ptr);
    auto& receipt = *static_cast<VfAnimaReceipt*>(receipt_ptr);
    receipt = VfAnimaReceipt{};
    if (!req.output || req.output[0] == '\0') {
        write_error(error, error_cap, "Anima synchronous generation requires an output path");
        return -1;
    }

    void* raw_run = nullptr;
    if (vf_anima_run_new(&req, &raw_run, error, error_cap) != 0) {
        return -1;
    }
    std::unique_ptr<void, decltype(&vf_anima_run_free)> guard(raw_run, &vf_anima_run_free);

    VfAnimaRunStep step{};
    while (!step.done) {
        if (vf_anima_run_step(guard.get(), &step, error, error_cap) != 0) {
            return -1;
        }
    }
    if (vf_anima_run_write_png(guard.get(), req.output, error, error_cap) != 0) {
        return -1;
    }
    if (vf_anima_run_receipt(guard.get(), &receipt, error, error_cap) != 0) {
        return -1;
    }
    return 0;
}
