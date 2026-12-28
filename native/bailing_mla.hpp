#pragma once

// Head-Wise Gated Multi-Head Latent Attention (MLA) for Ling-3.2:
// - Parameterized Q-LoRA (flash: q_lora_rank=1536, air: nullopt direct q_proj)
// - Interleaved RoPE (rope_theta = 6,000,000) with YaRN mscale_all_dim = 0:
//   softmax temperature stays 1 / sqrt(qk_nope_dim + qk_rope_dim), and
//   mscale = 1 + 0.1 * ln(factor) scales cos/sin only
// - Matrix absorption with head-wise sigmoid gate commutativity
// - Mandatory absorbed latent prefill when S > 2048 to avoid [B, H, S, 128] blowup
// - Output projection named .dense (distinct from KDA .o_proj)

#include "bailing_kda.hpp"
#include "bailing_mla_decode.hpp"
#include "bailing_mla_prefill.hpp"
#include "bailing_quant.hpp"
#include "bailing_state.hpp"
#include "row_contiguous.hpp"

#include <mlx/mlx.h>
#include <mlx/primitives.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vf::bailing {

enum class MlaExecPath : uint8_t {
    auto_select = 0,
    force_absorbed = 1,
    force_expanded = 2,
};

struct MlaLayerWeights {
    // When q_lora_rank is set (flash), q_a_proj + q_a_layernorm + q_b_proj are used.
    // When q_lora_rank is nullopt (air), q_proj is used directly.
    std::optional<LinearWeight> q_a_proj;
    std::optional<Array> q_a_layernorm;
    std::optional<LinearWeight> q_b_proj;
    std::optional<LinearWeight> q_proj;

    LinearWeight kv_a_proj_with_mqa;  // [576, D] (tail block: 64 rows in FP8 block 4)
    LinearWeight packed_qkv;          // Packed [q_a_proj|q_proj, kv_a_proj_with_mqa] FP8 weights
    Array kv_a_layernorm;             // [512] BF16
    LinearWeight kv_b_proj;           // [H * (qk_nope_dim + v_head_dim), 512]
    LinearWeight g_proj;              // [H, D] (BF16 in trunk, FP8 tail block in MTP)
    LinearWeight dense;               // [D, H * v_head_dim] (MLA output projection)

    // Lazily cached projections of kv_b_proj to avoid repeated dequantization
    // and strided transposes across prefill and decode steps.
    mutable std::optional<Array> cached_w_uk;
    mutable std::optional<Array> cached_w_uv;
    mutable std::optional<Array> cached_w_uv_t;
    mutable std::optional<Array> cached_kv_b_bf16;

    MlaLayerWeights() : kv_a_layernorm(Array(0.0f)) {}

    size_t nbytes() const {
        size_t total = kv_a_layernorm.nbytes() + kv_b_proj.nbytes() +
                       g_proj.nbytes() + dense.nbytes();
        if (packed_qkv.out_dim != 0) {
            total += packed_qkv.nbytes();
        } else {
            total += kv_a_proj_with_mqa.nbytes();
            if (q_a_proj) total += q_a_proj->nbytes();
            if (q_proj) total += q_proj->nbytes();
        }
        if (q_a_layernorm) total += q_a_layernorm->nbytes();
        if (q_b_proj) total += q_b_proj->nbytes();
        return total;
    }
};

inline float yarn_get_mscale(float factor, float mscale) {
    if (factor <= 1.0f) {
        return 1.0f;
    }
    return 0.1f * mscale * std::log(factor) + 1.0f;
}

inline float yarn_find_correction_dim(float num_rotations, int dim, float base, int max_pos) {
    constexpr double kTwoPi = 6.28318530717958647692;
    return static_cast<float>(
        (static_cast<double>(dim) *
         std::log(static_cast<double>(max_pos) / (static_cast<double>(num_rotations) * kTwoPi))) /
        (2.0 * std::log(static_cast<double>(base))));
}

// Compute YaRN inverse frequencies [rope_dim / 2] and cos/sin amplitude scale.
// When mscale_all_dim == 0, attention temperature stays 1 / sqrt(qk_head_dim),
// and mscale = 1 + 0.1 * ln(factor) is applied solely to cos and sin.
inline std::pair<Array, float> yarn_inv_freq_and_scale(const BailingV3Config& config) {
    struct YarnKey {
        int dim;
        int orig_max_pos;
        float theta;
        float factor;
        float beta_fast;
        float beta_slow;
        float mscale;
        float mscale_all_dim;
        bool operator==(const YarnKey&) const = default;
    };
    const YarnKey key{
        config.qk_rope_dim,
        config.original_max_position_embeddings,
        config.rope_theta,
        config.yarn_factor,
        config.yarn_beta_fast,
        config.yarn_beta_slow,
        config.yarn_mscale,
        config.yarn_mscale_all_dim,
    };

    static std::mutex cache_mu;
    static std::vector<std::pair<YarnKey, std::pair<std::vector<float>, float>>> cache;
    {
        std::lock_guard<std::mutex> lock(cache_mu);
        for (const auto& entry : cache) {
            if (entry.first == key) {
                return {Array(entry.second.first.data(), {key.dim / 2}, mx::float32),
                        entry.second.second};
            }
        }
    }

    const int dim = config.qk_rope_dim;
    const int half = dim / 2;
    std::vector<float> inv_freq(static_cast<size_t>(half));

    const float factor = config.yarn_factor;
    float cos_sin_scale = 1.0f;
    if (factor <= 1.0f) {
        for (int i = 0; i < half; ++i) {
            const double exp = static_cast<double>(2 * i) / static_cast<double>(dim);
            inv_freq[static_cast<size_t>(i)] =
                static_cast<float>(1.0 / std::pow(static_cast<double>(config.rope_theta), exp));
        }
    } else {
        const float low = std::max(
            std::floor(yarn_find_correction_dim(
                config.yarn_beta_fast, dim, config.rope_theta,
                config.original_max_position_embeddings)),
            0.0f);
        const float high = std::min(
            std::ceil(yarn_find_correction_dim(
                config.yarn_beta_slow, dim, config.rope_theta,
                config.original_max_position_embeddings)),
            static_cast<float>(dim - 1));
        const float span = std::max(high - low, 0.001f);

        for (int i = 0; i < half; ++i) {
            const double exp = static_cast<double>(2 * i) / static_cast<double>(dim);
            const float extrap =
                static_cast<float>(1.0 / std::pow(static_cast<double>(config.rope_theta), exp));
            const float interp = extrap / factor;
            const float ramp = std::clamp((static_cast<float>(i) - low) / span, 0.0f, 1.0f);
            // ramp = 0 keeps high-frequency extrapolation, ramp = 1 uses interpolation.
            inv_freq[static_cast<size_t>(i)] = interp * ramp + extrap * (1.0f - ramp);
        }

        const float mscale = yarn_get_mscale(factor, config.yarn_mscale);
        const float mscale_all = (config.yarn_mscale_all_dim == 0.0f)
            ? 1.0f
            : yarn_get_mscale(factor, config.yarn_mscale_all_dim);
        cos_sin_scale = mscale / mscale_all;
    }

    {
        std::lock_guard<std::mutex> lock(cache_mu);
        if (cache.size() < 16) {
            cache.push_back({key, {inv_freq, cos_sin_scale}});
        }
    }
    return {Array(inv_freq.data(), {half}, mx::float32), cos_sin_scale};
}

// MLA attention softmax scale.
// When yarn_mscale_all_dim == 0, returns 1 / sqrt(qk_nope_dim + qk_rope_dim)
// without multiplying by mscale^2.
inline float mla_softmax_scale(const BailingV3Config& config) {
    float scale = 1.0f / std::sqrt(static_cast<float>(config.qk_head_dim()));
    if (config.yarn_factor > 1.0f && config.yarn_mscale_all_dim != 0.0f) {
        const float m = yarn_get_mscale(config.yarn_factor, config.yarn_mscale_all_dim);
        scale *= (m * m);
    }
    return scale;
}

inline std::atomic<uint64_t>& bailing_yarn_rope_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t bailing_yarn_rope_dispatch_count() {
    return bailing_yarn_rope_dispatch_counter().load(std::memory_order_relaxed);
}

inline std::atomic<uint64_t>& bailing_yarn_rope_strided_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t bailing_yarn_rope_strided_dispatch_count() {
    return bailing_yarn_rope_strided_dispatch_counter().load(std::memory_order_relaxed);
}

inline std::vector<int64_t> bailing_yarn_rope_make_row_contig_strides(const mx::Shape& shape) {
    std::vector<int64_t> out(shape.size(), 1);
    int64_t running = 1;
    for (size_t i = shape.size(); i-- > 0;) {
        out[i] = running;
        running *= static_cast<int64_t>(shape[i]);
    }
    return out;
}

inline bool bailing_yarn_rope_is_row_contiguous(const mx::Shape& shape,
                                                const std::vector<int64_t>& strides) {
    if (shape.size() != strides.size()) {
        return false;
    }
    int64_t expected = 1;
    for (size_t i = shape.size(); i-- > 0;) {
        if (shape[i] == 1) {
            continue;
        }
        if (strides[i] != expected) {
            return false;
        }
        expected *= static_cast<int64_t>(shape[i]);
    }
    return true;
}

inline bool bailing_yarn_rope_synthesize_strides(const Array& a,
                                                 std::vector<int64_t>& out_strides,
                                                 int depth) {
    if (depth > 4) {
        return false;
    }
    if (a.is_available()) {
        const auto& strides = a.strides();
        if (strides.size() != static_cast<size_t>(a.ndim()) || strides.empty() ||
            strides.back() != 1) {
            return false;
        }
        for (size_t i = 0; i + 1 < strides.size(); ++i) {
            if (strides[i] < 0) {
                return false;
            }
        }
        out_strides.assign(strides.begin(), strides.end());
        return true;
    }
    if (!a.has_primitive()) {
        return false;
    }
    const std::string_view op = a.primitive().name();
    if (op == "Slice") {
        if (a.inputs().size() != 1) {
            return false;
        }
        const auto* sl = static_cast<const mx::Slice*>(&a.primitive());
        const auto [starts, ends, step] = sl->state();
        (void)starts;
        (void)ends;
        if (step.size() != static_cast<size_t>(a.ndim()) || step.empty() || step.back() != 1) {
            return false;
        }
        for (size_t i = 0; i < step.size(); ++i) {
            if (step[i] <= 0) {
                return false;
            }
        }
        std::vector<int64_t> base_strides;
        if (!bailing_yarn_rope_synthesize_strides(a.inputs()[0], base_strides, depth + 1) ||
            base_strides.size() != step.size()) {
            return false;
        }
        out_strides.resize(step.size());
        for (size_t i = 0; i < step.size(); ++i) {
            out_strides[i] = base_strides[i] * static_cast<int64_t>(step[i]);
        }
        return true;
    }
    if (op == "Broadcast" && a.inputs().size() == 1) {
        const Array& base = a.inputs()[0];
        std::vector<int64_t> base_strides;
        if (!bailing_yarn_rope_synthesize_strides(base, base_strides, depth + 1)) {
            return false;
        }
        const size_t out_nd = static_cast<size_t>(a.ndim());
        const size_t in_nd = base_strides.size();
        if (in_nd > out_nd || out_nd == 0) {
            return false;
        }
        out_strides.assign(out_nd, 0);
        const size_t pad = out_nd - in_nd;
        for (size_t i = 0; i < in_nd; ++i) {
            const int in_dim = base.shape(static_cast<int>(i));
            const int out_dim = a.shape(static_cast<int>(pad + i));
            if (in_dim == 1 && out_dim > 1) {
                out_strides[pad + i] = 0;
            } else if (in_dim == out_dim) {
                out_strides[pad + i] = base_strides[i];
            } else {
                return false;
            }
        }
        return out_strides.back() == 1;
    }
    if (is_known_row_contiguous(a, depth)) {
        out_strides = bailing_yarn_rope_make_row_contig_strides(a.shape());
        return true;
    }
    return false;
}

inline bool bailing_yarn_rope_strided_eligible(const Array& x) {
    if ((x.ndim() != 2 && x.ndim() != 3) || x.size() < 8) {
        return false;
    }
    std::vector<int64_t> strides;
    if (!bailing_yarn_rope_synthesize_strides(x, strides, 0)) {
        return false;
    }
    if (strides.size() != static_cast<size_t>(x.ndim()) || strides.back() != 1) {
        return false;
    }
    for (size_t i = 0; i + 1 < strides.size(); ++i) {
        if (strides[i] < 0) {
            return false;
        }
    }
    return !bailing_yarn_rope_is_row_contiguous(x.shape(), strides);
}

struct MlaRopeSpan {
    int end_row;
    int start_pos;
};

inline Array apply_interleaved_yarn_rope_spans_metal(const Array& x,
                                                     std::span<const MlaRopeSpan> spans,
                                                     const Array& inv_freq, float cos_sin_scale,
                                                     bool transpose_ht) {
    static const auto contig_kernel = vf::metal_kernel(
        "vf_bailing_yarn_rope_bf16",
        {"x", "inv_freq", "params_i", "params_f"},
        {"out"},
        R"metal(
        #pragma clang fp contract(off)
        const uint k = thread_position_in_threadgroup.x;
        const uint t = threadgroup_position_in_grid.y;
        const uint h = threadgroup_position_in_grid.z;
        const uint T = uint(params_i[0]);
        const uint H = uint(params_i[1]);
        const uint half_d = uint(params_i[2]);
        if (t >= T || h >= H || k >= half_d) return;

        int span_begin = 0;
        int span_pos = params_i[8];
        const int t_i = int(t);
        const int n_spans = params_i[3];
        if (n_spans > 1) {
            if (t_i >= params_i[4]) { span_begin = params_i[4]; span_pos = params_i[9]; }
            if (n_spans > 2 && t_i >= params_i[5]) { span_begin = params_i[5]; span_pos = params_i[10]; }
            if (n_spans > 3 && t_i >= params_i[6]) { span_begin = params_i[6]; span_pos = params_i[11]; }
        }
        const float pos = float(span_pos + (t_i - span_begin));
        const float angle = pos * inv_freq[k];
        const float cs = params_f[0];
        const float c = metal::precise::cos(angle) * cs;
        const float s = metal::precise::sin(angle) * cs;

        const uint D = half_d * 2u;
        const size_t src = (size_t(t) * size_t(H) + size_t(h)) * size_t(D) + size_t(k) * 2u;
        const float x_even = float(x[src]);
        const float x_odd = float(x[src + 1u]);
        const float r_even = x_even * c - x_odd * s;
        const float r_odd = x_odd * c + x_even * s;

        size_t dst;
        if constexpr (TRANSPOSE_HT) {
            dst = (size_t(h) * size_t(T) + size_t(t)) * size_t(D) + size_t(k) * 2u;
        } else {
            dst = src;
        }
        out[dst] = bfloat16_t(r_even);
        out[dst + 1u] = bfloat16_t(r_odd);
        )metal");

    static const auto strided_kernel = vf::metal_kernel(
        "vf_bailing_yarn_rope_strided_bf16",
        {"x", "inv_freq", "params_i", "params_f"},
        {"out"},
        R"metal(
        #pragma clang fp contract(off)
        const uint k = thread_position_in_threadgroup.x;
        const uint t = threadgroup_position_in_grid.y;
        const uint h = threadgroup_position_in_grid.z;
        const uint T = uint(params_i[0]);
        const uint H = uint(params_i[1]);
        const uint half_d = uint(params_i[2]);
        if (t >= T || h >= H || k >= half_d) return;

        int span_begin = 0;
        int span_pos = params_i[8];
        const int t_i = int(t);
        const int n_spans = params_i[3];
        if (n_spans > 1) {
            if (t_i >= params_i[4]) { span_begin = params_i[4]; span_pos = params_i[9]; }
            if (n_spans > 2 && t_i >= params_i[5]) { span_begin = params_i[5]; span_pos = params_i[10]; }
            if (n_spans > 3 && t_i >= params_i[6]) { span_begin = params_i[6]; span_pos = params_i[11]; }
        }
        const float pos = float(span_pos + (t_i - span_begin));
        const float angle = pos * inv_freq[k];
        const float cs = params_f[0];
        const float c = metal::precise::cos(angle) * cs;
        const float s = metal::precise::sin(angle) * cs;

        const int64_t s_t = int64_t(x_strides[0]);
        const int64_t s_h = (NDIM == 3) ? int64_t(x_strides[1]) : 0;
        const int64_t s_d = (NDIM == 3) ? int64_t(x_strides[2]) : int64_t(x_strides[1]);
        const int64_t src_base = int64_t(t) * s_t + int64_t(h) * s_h;
        const int64_t src_even = src_base + int64_t(k * 2u) * s_d;
        const int64_t src_odd = src_base + int64_t(k * 2u + 1u) * s_d;
        const float x_even = float(x[src_even]);
        const float x_odd = float(x[src_odd]);
        const float r_even = x_even * c - x_odd * s;
        const float r_odd = x_odd * c + x_even * s;

        const uint D = half_d * 2u;
        size_t dst;
        if constexpr (TRANSPOSE_HT) {
            dst = (size_t(h) * size_t(T) + size_t(t)) * size_t(D) + size_t(k) * 2u;
        } else {
            dst = (size_t(t) * size_t(H) + size_t(h)) * size_t(D) + size_t(k) * 2u;
        }
        out[dst] = bfloat16_t(r_even);
        out[dst + 1u] = bfloat16_t(r_odd);
        )metal",
        "",
        false);

    const int seq_len = x.shape(0);
    const int num_heads = x.ndim() == 3 ? x.shape(1) : 1;
    const int rope_dim = x.shape(-1);
    const int half_d = rope_dim / 2;
    std::array<int32_t, 12> pi{seq_len, num_heads, half_d, static_cast<int32_t>(spans.size()),
                               seq_len, seq_len, seq_len, seq_len, 0, 0, 0, 0};
    for (size_t i = 0; i < spans.size(); ++i) {
        pi[4 + i] = spans[i].end_row;
        pi[8 + i] = spans[i].start_pos;
    }
    Array params_i(pi.data(), {12}, mx::int32);
    Array params_f(&cos_sin_scale, {1}, mx::float32);
    Array inv_c = mx::contiguous(inv_freq);

    mx::Shape out_shape = (transpose_ht && x.ndim() == 3)
        ? mx::Shape{num_heads, seq_len, rope_dim}
        : x.shape();
    bailing_yarn_rope_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
    if (bailing_yarn_rope_strided_eligible(x)) {
        bailing_yarn_rope_strided_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
        return strided_kernel({x, inv_c, params_i, params_f}, {out_shape}, {mx::bfloat16},
                              {half_d, seq_len, num_heads}, {half_d, 1, 1},
                              {{"TRANSPOSE_HT", transpose_ht && x.ndim() == 3},
                               {"NDIM", static_cast<int>(x.ndim())}},
                              std::nullopt, false, {})[0];
    }

    Array x_c = mx::contiguous(x);
    return contig_kernel({x_c, inv_c, params_i, params_f}, {out_shape}, {mx::bfloat16},
                         {half_d, seq_len, num_heads}, {half_d, 1, 1},
                         {{"TRANSPOSE_HT", transpose_ht && x.ndim() == 3}},
                         std::nullopt, false, {})[0];
}

inline Array apply_interleaved_yarn_rope_metal(const Array& x, int start_pos,
                                               const Array& inv_freq, float cos_sin_scale,
                                               bool transpose_ht) {
    const std::array<MlaRopeSpan, 1> span{MlaRopeSpan{x.shape(0), start_pos}};
    return apply_interleaved_yarn_rope_spans_metal(x, span, inv_freq, cos_sin_scale, transpose_ht);
}

inline bool bailing_mla_packed_qkv_enabled() {
    // Select separate q and kv_a projections with VESPERFORGE_BAILING_PACKED_MLA_QKV=0.
    const char* value = std::getenv("VESPERFORGE_BAILING_PACKED_MLA_QKV");
    return !(value && std::string_view(value) == "0");
}

inline std::atomic<uint64_t>& bailing_mla_packed_qkv_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t bailing_mla_packed_qkv_dispatch_count() {
    return bailing_mla_packed_qkv_dispatch_counter().load(std::memory_order_relaxed);
}

inline std::pair<Array, Array> mla_project_q_and_kv_a(const Array& x,
                                                      const MlaLayerWeights& weights,
                                                      const BailingV3Config& config,
                                                      bool exact_lanes) {
    const int q_dim = config.q_lora_rank.has_value()
        ? *config.q_lora_rank
        : config.num_heads * config.qk_head_dim();
    const int kv_dim = config.latent_dim();
    if (weights.packed_qkv.out_dim == q_dim + kv_dim && q_dim % kFp8BlockSize == 0) {
        if (!bailing_mla_packed_qkv_enabled() || mx::default_device() != mx::Device::gpu) {
            return {linear_project(x, fp8_part_view(weights.packed_qkv, 0, q_dim), exact_lanes),
                    linear_project(x, fp8_part_view(weights.packed_qkv, q_dim, q_dim + kv_dim),
                                   exact_lanes)};
        }
        if (!exact_lanes && x.shape(0) >= 16) {
            const bool q_fast = size_t(q_dim) * weights.packed_qkv.in_dim * sizeof(uint16_t) <=
                                fp8_prefill_budget;
            const bool kv_fast = size_t(kv_dim) * weights.packed_qkv.in_dim * sizeof(uint16_t) <=
                                 fp8_prefill_budget;
            if (q_fast || kv_fast) {
                return {linear_project(x, fp8_part_view(weights.packed_qkv, 0, q_dim), false),
                        linear_project(x, fp8_part_view(weights.packed_qkv, q_dim, q_dim + kv_dim),
                                       false)};
            }
        }
        bailing_mla_packed_qkv_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
        auto [q_in, kv_a] = fp8_block_split2_metal(
            x, weights.packed_qkv.weight, weights.packed_qkv.scales, q_dim);
        return {std::move(q_in), std::move(kv_a)};
    }
    if (config.q_lora_rank.has_value()) {
        if (!weights.q_a_proj) {
            throw std::invalid_argument("flash MLA requires q_a_proj, q_a_layernorm, and q_b_proj");
        }
        return {linear_project(x, *weights.q_a_proj, exact_lanes),
                linear_project(x, weights.kv_a_proj_with_mqa, exact_lanes)};
    }
    if (!weights.q_proj) {
        throw std::invalid_argument("air MLA requires q_proj");
    }
    return {linear_project(x, *weights.q_proj, exact_lanes),
            linear_project(x, weights.kv_a_proj_with_mqa, exact_lanes)};
}

inline std::atomic<uint64_t>& bailing_yarn_rope_spans_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t bailing_yarn_rope_spans_dispatch_count() {
    return bailing_yarn_rope_spans_dispatch_counter().load(std::memory_order_relaxed);
}

inline bool bailing_mla_kv_prep_enabled() {
    // Select stock slice, RMSNorm, and YaRN RoPE with VESPERFORGE_BAILING_FUSED_MLA_KV_PREP=0.
    const char* value = std::getenv("VESPERFORGE_BAILING_FUSED_MLA_KV_PREP");
    return !(value && std::string_view(value) == "0");
}

inline Array apply_interleaved_yarn_rope(const Array& x, int start_pos,
                                         const BailingV3Config& config,
                                         bool transpose_ht = false);

// Apply odd-even interleaved YaRN RoPE across 1..4 contiguous row spans with distinct
// start positions in one 3D Metal dispatch. Matches per-span apply_interleaved_yarn_rope at 0 ULP.
inline Array apply_interleaved_yarn_rope_spans(const Array& x,
                                               std::span<const MlaRopeSpan> spans,
                                               const BailingV3Config& config,
                                               bool transpose_ht = false) {
    const int seq_len = x.ndim() >= 2 ? x.shape(0) : 0;
    const int rope_dim = config.qk_rope_dim;
    const int half = rope_dim / 2;
    const mx::Shape out_shape = (transpose_ht && x.ndim() == 3)
        ? mx::Shape{x.shape(1), seq_len, rope_dim}
        : x.shape();
    if (seq_len == 0) {
        return mx::zeros(out_shape, x.dtype());
    }
    if (spans.empty() || spans.size() > 4) {
        throw std::invalid_argument("apply_interleaved_yarn_rope_spans supports 1..4 spans");
    }
    int prev_end = 0;
    for (const auto& sp : spans) {
        if (sp.end_row < prev_end || sp.end_row > seq_len) {
            throw std::invalid_argument("invalid RoPE span boundary");
        }
        prev_end = sp.end_row;
    }
    if (prev_end != seq_len) {
        throw std::invalid_argument("RoPE spans must cover all rows");
    }

    const auto fallback = [&]() -> Array {
        if (spans.size() == 1) {
            return apply_interleaved_yarn_rope(x, spans[0].start_pos, config, transpose_ht);
        }
        std::vector<Array> parts;
        parts.reserve(spans.size());
        int begin = 0;
        for (const auto& sp : spans) {
            if (sp.end_row == begin) continue;
            Array seg = x.ndim() == 3
                ? mx::slice(x, {begin, 0, 0}, {sp.end_row, x.shape(1), rope_dim})
                : mx::slice(x, {begin, 0}, {sp.end_row, rope_dim});
            parts.push_back(apply_interleaved_yarn_rope(seg, sp.start_pos, config, false));
            begin = sp.end_row;
        }
        Array out = parts.size() == 1 ? std::move(parts[0]) : mx::concatenate(parts, 0);
        if (transpose_ht && x.ndim() == 3) {
            return mx::contiguous(mx::transpose(out, {1, 0, 2}));
        }
        return out;
    };

    if (!bailing_fused_ops_enabled() || !bailing_mla_kv_prep_enabled() ||
        mx::default_device() != mx::Device::gpu ||
        x.dtype() != mx::bfloat16 ||
        (x.ndim() != 2 && x.ndim() != 3) ||
        x.shape(-1) != rope_dim ||
        rope_dim < 16 || (rope_dim % 2) != 0 || half > 128 ||
        (x.ndim() == 3 && x.shape(1) <= 0)) {
        return fallback();
    }

    auto [inv_freq, cos_sin_scale] = yarn_inv_freq_and_scale(config);
    if (inv_freq.size() < 8) {
        return fallback();
    }

    bailing_yarn_rope_spans_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
    return apply_interleaved_yarn_rope_spans_metal(x, spans, inv_freq, cos_sin_scale, transpose_ht);
}

// Apply odd-even interleaved YaRN RoPE to x [T, ..., rope_dim] at positions
// [start_pos, start_pos + T). When transpose_ht is true and x is 3D [T, H, D],
// returns [H, T, D] directly.
inline Array apply_interleaved_yarn_rope(const Array& x, int start_pos,
                                         const BailingV3Config& config,
                                         bool transpose_ht) {
    const int seq_len = x.shape(0);
    const int rope_dim = config.qk_rope_dim;
    const int half = rope_dim / 2;

    auto [inv_freq, cos_sin_scale] = yarn_inv_freq_and_scale(config);
    if (bailing_fused_ops_enabled() &&
        mx::default_device() == mx::Device::gpu &&
        x.dtype() == mx::bfloat16 &&
        (x.ndim() == 2 || x.ndim() == 3) &&
        seq_len > 0 && x.shape(-1) == rope_dim &&
        rope_dim >= 16 && (rope_dim % 2) == 0 && half <= 128 &&
        (x.ndim() == 2 || x.shape(1) > 0) &&
        static_cast<size_t>(seq_len) * static_cast<size_t>(half) <=
            static_cast<size_t>(std::numeric_limits<int>::max())) {
        return apply_interleaved_yarn_rope_metal(x, start_pos, inv_freq, cos_sin_scale, transpose_ht);
    }

    Array pos = mx::astype(mx::arange(start_pos, start_pos + seq_len, mx::int32), mx::float32);
    Array angles = mx::expand_dims(pos, -1) * mx::expand_dims(inv_freq, 0);  // [T, half]
    Array cos_v = mx::cos(angles) * Array(cos_sin_scale);
    Array sin_v = mx::sin(angles) * Array(cos_sin_scale);

    Array xf = mx::astype(x, mx::float32);
    mx::Shape pair_shape = xf.shape();
    pair_shape.back() = half;
    pair_shape.push_back(2);
    Array pairs = mx::reshape(xf, pair_shape);

    mx::Shape start_even(pair_shape.size(), 0);
    mx::Shape stop_even = pair_shape;
    stop_even.back() = 1;
    mx::Shape start_odd(pair_shape.size(), 0);
    start_odd.back() = 1;
    mx::Shape stop_odd = pair_shape;

    Array x_even = mx::squeeze(mx::slice(pairs, start_even, stop_even), -1);
    Array x_odd = mx::squeeze(mx::slice(pairs, start_odd, stop_odd), -1);

    mx::Shape trig_shape(x_even.ndim(), 1);
    trig_shape[0] = seq_len;
    trig_shape.back() = half;
    Array c = mx::reshape(cos_v, trig_shape);
    Array s = mx::reshape(sin_v, trig_shape);

    Array r_even = x_even * c - x_odd * s;
    Array r_odd = x_odd * c + x_even * s;
    Array stacked = mx::stack({r_even, r_odd}, -1);
    Array out = mx::astype(mx::reshape(stacked, xf.shape()), x.dtype());
    if (transpose_ht && x.ndim() == 3) {
        return mx::contiguous(mx::transpose(out, {1, 0, 2}));
    }
    return out;
}

// Apply 3D interleaved YaRN M-RoPE to x [T, ..., rope_dim] using per-token
// [T, 3] (T, H, W) positions. Matches BailingV3-VL mrope_section = [T, H, W]
// with [H+W, T] layout per half-dim: indices [0, H+W) alternate H(1) and W(2),
// and indices [H+W, half) take T(0).
inline Array apply_interleaved_yarn_mrope(const Array& x, const int32_t* positions_3d,
                                          const BailingV3Config& config) {
    const int seq_len = x.shape(0);
    const int rope_dim = config.qk_rope_dim;
    const int half = rope_dim / 2;
    const int t_sec = config.mrope_section[0];
    const int h_sec = config.mrope_section[1];
    const int w_sec = config.mrope_section[2];
    if (!positions_3d || t_sec < 0 || h_sec < 0 || w_sec < 0 ||
        t_sec + h_sec + w_sec != half || h_sec != w_sec) {
        throw std::invalid_argument("invalid Bailing 3D M-RoPE section or positions");
    }

    auto [inv_freq, cos_sin_scale] = yarn_inv_freq_and_scale(config);
    const int hw_len = h_sec + w_sec;
    std::vector<float> pos_buf(static_cast<size_t>(seq_len) * static_cast<size_t>(half));
    for (int t = 0; t < seq_len; ++t) {
        const float pt = static_cast<float>(positions_3d[t * 3 + 0]);
        const float ph = static_cast<float>(positions_3d[t * 3 + 1]);
        const float pw = static_cast<float>(positions_3d[t * 3 + 2]);
        float* row = pos_buf.data() + static_cast<size_t>(t) * static_cast<size_t>(half);
        for (int k = 0; k < hw_len; ++k) {
            row[k] = (k % 2 == 0) ? ph : pw;
        }
        for (int k = hw_len; k < half; ++k) {
            row[k] = pt;
        }
    }
    Array pos_mat(pos_buf.data(), {seq_len, half}, mx::float32);
    Array angles = pos_mat * mx::expand_dims(inv_freq, 0);
    Array cos_v = mx::cos(angles) * Array(cos_sin_scale);
    Array sin_v = mx::sin(angles) * Array(cos_sin_scale);

    Array xf = mx::astype(x, mx::float32);
    mx::Shape pair_shape = xf.shape();
    pair_shape.back() = half;
    pair_shape.push_back(2);
    Array pairs = mx::reshape(xf, pair_shape);

    mx::Shape start_even(pair_shape.size(), 0);
    mx::Shape stop_even = pair_shape;
    stop_even.back() = 1;
    mx::Shape start_odd(pair_shape.size(), 0);
    start_odd.back() = 1;
    mx::Shape stop_odd = pair_shape;

    Array x_even = mx::squeeze(mx::slice(pairs, start_even, stop_even), -1);
    Array x_odd = mx::squeeze(mx::slice(pairs, start_odd, stop_odd), -1);

    mx::Shape trig_shape(x_even.ndim(), 1);
    trig_shape[0] = seq_len;
    trig_shape.back() = half;
    Array c = mx::reshape(cos_v, trig_shape);
    Array s = mx::reshape(sin_v, trig_shape);

    Array r_even = x_even * c - x_odd * s;
    Array r_odd = x_odd * c + x_even * s;
    Array stacked = mx::stack({r_even, r_odd}, -1);
    return mx::astype(mx::reshape(stacked, xf.shape()), x.dtype());
}

// Decompose kv_b_proj [H * (qk_nope_dim + v_head_dim), kv_lora_rank] into
// W_uk [H, qk_nope_dim, kv_lora_rank] and W_uv [H, v_head_dim, kv_lora_rank] in FP32.
// Cached lazily on MlaLayerWeights so subsequent decode steps reuse it directly.
inline std::pair<Array, Array> mla_decompose_kv_b(const MlaLayerWeights& weights,
                                                  const BailingV3Config& config) {
    if (weights.cached_w_uk && weights.cached_w_uv) {
        return {*weights.cached_w_uk, *weights.cached_w_uv};
    }
    Array kv_b = weights.kv_b_proj.dequantize_f32();
    const int num_heads = config.num_heads;
    const int nope = config.qk_nope_dim;
    const int vdim = config.v_head_dim;
    const int r_kv = config.kv_lora_rank;
    Array r = mx::reshape(kv_b, {num_heads, nope + vdim, r_kv});
    Array w_uk = mx::contiguous(mx::slice(r, {0, 0, 0}, {num_heads, nope, r_kv}));
    Array w_uv = mx::contiguous(mx::slice(r, {0, nope, 0}, {num_heads, nope + vdim, r_kv}));
    Array w_uv_t = mx::contiguous(mx::transpose(w_uv, {0, 2, 1}));
    mx::eval({w_uk, w_uv, w_uv_t});
    weights.cached_w_uk = w_uk;
    weights.cached_w_uv = w_uv;
    weights.cached_w_uv_t = w_uv_t;
    return {w_uk, w_uv};
}

inline Array mla_cached_w_uv_t(const MlaLayerWeights& weights, const BailingV3Config& config) {
    if (!weights.cached_w_uv_t) {
        (void)mla_decompose_kv_b(weights, config);
    }
    return *weights.cached_w_uv_t;
}

inline Array mla_cached_kv_b_bf16(const MlaLayerWeights& weights) {
    if (weights.cached_kv_b_bf16) {
        return *weights.cached_kv_b_bf16;
    }
    Array kv_b_bf16 = mx::contiguous(mx::astype(weights.kv_b_proj.dequantize_f32(), mx::bfloat16));
    mx::eval(kv_b_bf16);
    weights.cached_kv_b_bf16 = kv_b_bf16;
    return kv_b_bf16;
}

// Row-exact batched matmul for decode/verify widths (2 <= M <= 8): keeps M=1 GEMV
// reduction order on every query row so MTP verify matches plain decode at 0 ULP.
inline Array row_exact_matmul(const Array& a, const Array& b, bool exact_rows) {
    if (!exact_rows || a.shape(-2) <= 1 || a.shape(-2) > 8) {
        return mx::matmul(a, b);
    }
    if (auto fast = mla_absorb_uk_rows(a, b)) {
        return std::move(*fast);
    }
    if (auto fast = mla_absorb_uv_rows(a, b)) {
        return std::move(*fast);
    }
    Array ac = a.flags().row_contiguous ? a : mx::contiguous(a);
    Array a4 = mx::expand_dims(ac, -2);
    Array b4 = b.ndim() == 2 ? b : mx::expand_dims(b, -3);
    return mx::squeeze(mx::matmul(a4, b4), -2);
}

// Streaming paged absorbed latent MLA attention with Online Softmax.
// Reads and dequantizes at most one page (<= page_rows) at a time with zero
// full-history concatenation and zero full-history Q8_0 -> BF16 expansion.
inline Array mla_attention_absorbed(const Array& q_nope, const Array& q_pe,
                                    const PagedLatentKvPool& kv_pool,
                                    const Array& g_gate, const Array& w_uk,
                                    const Array& w_uv, int start_pos, float scale,
                                    bool exact_lanes = true) {
    const int seq_q = q_nope.shape(0);
    const int num_heads = q_nope.shape(1);
    const int total_k = kv_pool.length();
    const int r_kv = kv_pool.kv_lora_rank();
    const int page_rows = kv_pool.page_rows();
    const bool exact_rows = exact_lanes && seq_q > 1 && seq_q <= 8;
    const float neg_inf = -std::numeric_limits<float>::infinity();

    // Fast BF16 NAX prefill path: outer KV-page sweep reads and dequantizes each page
    // exactly once across all query blocks, single [H, qlen, 576] @ [576, rows] GEMM,
    // and strict FP32 online softmax accumulation. Decode/verify stays 100% FP32 0-ULP.
    if (!exact_lanes && seq_q >= 16) {
        Array w_uk_bf16 = mx::astype(w_uk, mx::bfloat16);
        Array w_uv_t_bf16 = mx::transpose(mx::astype(w_uv, mx::bfloat16), {0, 2, 1});
        Array qn_h = mx::transpose(mx::astype(q_nope, mx::bfloat16), {1, 0, 2});
        Array qp_h = mx::transpose(mx::astype(q_pe, mx::bfloat16), {1, 0, 2});
        Array q_abs = mx::matmul(qn_h, w_uk_bf16);               // [H, seq_q, r_kv] BF16
        Array q_full = mx::concatenate({q_abs, qp_h}, -1);       // [H, seq_q, r_kv + rope] BF16

        const int q_block = (num_heads <= 32) ? 256 : 128;
        const int n_qblocks = (seq_q + q_block - 1) / q_block;
        std::vector<Array> q_full_b;
        std::vector<Array> q_pos_b;
        std::vector<Array> m_run;
        std::vector<Array> l_run;
        std::vector<Array> acc_lat;
        q_full_b.reserve(static_cast<size_t>(n_qblocks));
        q_pos_b.reserve(static_cast<size_t>(n_qblocks));
        m_run.reserve(static_cast<size_t>(n_qblocks));
        l_run.reserve(static_cast<size_t>(n_qblocks));
        acc_lat.reserve(static_cast<size_t>(n_qblocks));

        for (int b = 0; b < n_qblocks; ++b) {
            const int qb = b * q_block;
            const int qlen = std::min(q_block, seq_q - qb);
            q_full_b.push_back(mx::slice(q_full, {0, qb, 0}, {num_heads, qb + qlen, q_full.shape(2)}));
            q_pos_b.push_back(mx::arange(start_pos + qb, start_pos + qb + qlen, mx::int32));
            m_run.push_back(mx::full({num_heads, qlen, 1}, neg_inf, mx::float32));
            l_run.push_back(mx::zeros({num_heads, qlen, 1}, mx::float32));
            acc_lat.push_back(mx::zeros({num_heads, qlen, r_kv}, mx::float32));
        }

        const int seq_max_pos = start_pos + seq_q - 1;
        for (size_t p = 0; p < kv_pool.page_count(); ++p) {
            const int rows = kv_pool.page_valid_rows(p, total_k);
            if (rows <= 0) break;
            const int page_start = static_cast<int>(p) * page_rows;
            if (page_start > seq_max_pos) break;

            Array packed_bf16 = kv_pool.read_page_packed_bf16(p, rows);  // [rows, r_kv + rope] BF16
            Array packed_t = mx::transpose(packed_bf16);                  // [r_kv + rope, rows] BF16
            Array c_bf16 = mx::slice(packed_bf16, {0, 0}, {rows, r_kv});  // [rows, r_kv] BF16

            for (int b = 0; b < n_qblocks; ++b) {
                const int qb = b * q_block;
                const int qlen = std::min(q_block, seq_q - qb);
                const int q_min_pos = start_pos + qb;
                const int q_max_pos = q_min_pos + qlen - 1;
                if (page_start > q_max_pos) continue;

                Array scores = mx::astype(mx::matmul(q_full_b[b], packed_t), mx::float32) * Array(scale);
                if (page_start + rows > q_min_pos) {
                    Array k_pos = mx::arange(page_start, page_start + rows, mx::int32);
                    Array mask = mx::greater(mx::expand_dims(k_pos, 0), mx::expand_dims(q_pos_b[b], 1));
                    scores = mx::where(mx::expand_dims(mask, 0), Array(neg_inf), scores);
                }

                Array m_page = mx::max(scores, -1, true);
                Array m_new = mx::maximum(m_run[b], m_page);
                Array safe_m = mx::where(mx::isfinite(m_new), m_new, Array(0.0f));
                Array alpha = mx::where(mx::isfinite(m_run[b]), mx::exp(m_run[b] - safe_m), Array(0.0f));
                Array p_exp = mx::where(mx::isfinite(scores), mx::exp(scores - safe_m), Array(0.0f));

                l_run[b] = l_run[b] * alpha + mx::sum(p_exp, -1, true);
                Array p_bf16 = mx::astype(p_exp, mx::bfloat16);
                acc_lat[b] = acc_lat[b] * alpha + mx::astype(mx::matmul(p_bf16, c_bf16), mx::float32);
                m_run[b] = m_new;
            }
        }

        std::vector<Array> out_blocks;
        out_blocks.reserve(static_cast<size_t>(n_qblocks));
        for (int b = 0; b < n_qblocks; ++b) {
            const int qb = b * q_block;
            const int qlen = std::min(q_block, seq_q - qb);
            Array o_lat = acc_lat[b] / l_run[b];
            Array g_b = mx::transpose(mx::slice(g_gate, {qb, 0}, {qb + qlen, num_heads}), {1, 0});
            Array o_gated = mx::astype(o_lat * mx::expand_dims(g_b, -1), mx::bfloat16);
            Array y_b = mx::matmul(o_gated, w_uv_t_bf16);
            out_blocks.push_back(mx::transpose(y_b, {1, 0, 2}));
        }
        Array y = out_blocks.size() == 1 ? out_blocks[0] : mx::concatenate(out_blocks, 0);
        return mx::astype(mx::reshape(y, {seq_q, num_heads * y.shape(2)}), mx::bfloat16);
    }

    // Absorb W_uk into q_nope: [H, T, nope] @ [H, nope, r_kv] -> [H, T, r_kv].
    Array qn_h = mx::transpose(mx::astype(q_nope, mx::float32), {1, 0, 2});
    Array qp_h = mx::transpose(mx::astype(q_pe, mx::float32), {1, 0, 2});
    Array q_abs = row_exact_matmul(qn_h, w_uk, exact_rows);  // [H, T, r_kv]

    // Process in query blocks of 128 rows to cap peak score memory for long S.
    constexpr int kQueryBlock = 128;
    std::vector<Array> out_blocks;

    for (int qb = 0; qb < seq_q; qb += kQueryBlock) {
        const int qlen = std::min(kQueryBlock, seq_q - qb);
        Array qa_b = mx::slice(q_abs, {0, qb, 0}, {num_heads, qb + qlen, r_kv});
        Array qp_b = mx::slice(qp_h, {0, qb, 0}, {num_heads, qb + qlen, qp_h.shape(2)});

        Array m_run = mx::full({num_heads, qlen, 1}, neg_inf, mx::float32);
        Array l_run = mx::zeros({num_heads, qlen, 1}, mx::float32);
        Array acc_lat = mx::zeros({num_heads, qlen, r_kv}, mx::float32);

        const int q_min_pos = start_pos + qb;
        const int q_max_pos = q_min_pos + qlen - 1;
        Array q_pos = seq_q > 1
            ? mx::arange(q_min_pos, q_max_pos + 1, mx::int32)
            : Array(0);

        for (size_t p = 0; p < kv_pool.page_count(); ++p) {
            const int rows = kv_pool.page_valid_rows(p, total_k);
            if (rows <= 0) {
                break;
            }
            const int page_start = static_cast<int>(p) * page_rows;
            if (seq_q > 1 && page_start > q_max_pos) {
                break;
            }

            auto [c_page, k_page] = kv_pool.read_page(p, rows);
            Array c_f = mx::astype(c_page, mx::float32);  // [rows, r_kv]
            Array k_f = mx::astype(k_page, mx::float32);  // [rows, r_pe]

            if (exact_rows && page_start + rows > q_min_pos) {
                // On tail page(s) where each verify query has a distinct causal length,
                // evaluate each row against its exact prefix so K-dimension GEMV tiling
                // matches sequential seq_q == 1 decode at 0 ULP.
                std::vector<Array> m_parts, l_parts, a_parts;
                m_parts.reserve(static_cast<size_t>(qlen));
                l_parts.reserve(static_cast<size_t>(qlen));
                a_parts.reserve(static_cast<size_t>(qlen));
                for (int q = 0; q < qlen; ++q) {
                    Array m_q = mx::slice(m_run, {0, q, 0}, {num_heads, q + 1, 1});
                    Array l_q = mx::slice(l_run, {0, q, 0}, {num_heads, q + 1, 1});
                    Array a_q = mx::slice(acc_lat, {0, q, 0}, {num_heads, q + 1, r_kv});
                    const int valid = std::min(rows, (q_min_pos + q) - page_start + 1);
                    if (valid <= 0) {
                        m_parts.push_back(m_q);
                        l_parts.push_back(l_q);
                        a_parts.push_back(a_q);
                        continue;
                    }
                    Array c_sub = (valid == rows) ? c_f : mx::slice(c_f, {0, 0}, {valid, r_kv});
                    Array k_sub = (valid == rows) ? k_f : mx::slice(k_f, {0, 0}, {valid, k_f.shape(1)});
                    Array qa_q = mx::contiguous(mx::slice(qa_b, {0, q, 0}, {num_heads, q + 1, r_kv}));
                    Array qp_q = mx::contiguous(mx::slice(qp_b, {0, q, 0}, {num_heads, q + 1, qp_b.shape(2)}));
                    Array scores = (mx::matmul(qa_q, mx::transpose(c_sub)) +
                                    mx::matmul(qp_q, mx::transpose(k_sub))) * Array(scale);
                    Array m_page = mx::max(scores, -1, true);
                    Array m_new = mx::maximum(m_q, m_page);
                    Array safe_m = mx::where(mx::isfinite(m_new), m_new, Array(0.0f));
                    Array alpha = mx::where(mx::isfinite(m_q), mx::exp(m_q - safe_m), Array(0.0f));
                    Array p_exp = mx::where(mx::isfinite(scores), mx::exp(scores - safe_m), Array(0.0f));
                    m_parts.push_back(m_new);
                    l_parts.push_back(l_q * alpha + mx::sum(p_exp, -1, true));
                    a_parts.push_back(a_q * alpha + mx::matmul(p_exp, c_sub));
                }
                m_run = mx::concatenate(m_parts, 1);
                l_run = mx::concatenate(l_parts, 1);
                acc_lat = mx::concatenate(a_parts, 1);
                continue;
            }

            Array scores = (row_exact_matmul(qa_b, mx::transpose(c_f), exact_rows) +
                            row_exact_matmul(qp_b, mx::transpose(k_f), exact_rows)) * Array(scale);

            if (seq_q > 1 && page_start + rows > q_min_pos) {
                Array k_pos = mx::arange(page_start, page_start + rows, mx::int32);
                Array mask = mx::greater(mx::expand_dims(k_pos, 0), mx::expand_dims(q_pos, 1));
                scores = mx::where(mx::expand_dims(mask, 0), Array(neg_inf), scores);
            }

            Array m_page = mx::max(scores, -1, true);
            Array m_new = mx::maximum(m_run, m_page);
            Array safe_m = mx::where(mx::isfinite(m_new), m_new, Array(0.0f));
            Array alpha = mx::where(mx::isfinite(m_run), mx::exp(m_run - safe_m), Array(0.0f));
            Array p_exp = mx::where(mx::isfinite(scores), mx::exp(scores - safe_m), Array(0.0f));

            l_run = l_run * alpha + mx::sum(p_exp, -1, true);
            acc_lat = acc_lat * alpha + row_exact_matmul(p_exp, c_f, exact_rows);
            m_run = m_new;
        }

        Array o_lat = acc_lat / l_run;  // [H, qlen, r_kv]

        // Head-wise scalar sigmoid gate commutes with W_uv.
        Array g_b = mx::transpose(
            mx::slice(g_gate, {qb, 0}, {qb + qlen, num_heads}), {1, 0});  // [H, qlen]
        o_lat = o_lat * mx::expand_dims(g_b, -1);

        // Project latent output back to v_head_dim: [H, qlen, r_kv] @ [H, r_kv, vdim].
        Array y_b = row_exact_matmul(o_lat, mx::transpose(w_uv, {0, 2, 1}), exact_rows);
        out_blocks.push_back(mx::transpose(y_b, {1, 0, 2}));            // [qlen, H, vdim]
    }

    Array y = out_blocks.size() == 1 ? out_blocks[0] : mx::concatenate(out_blocks, 0);
    return mx::astype(mx::reshape(y, {seq_q, num_heads * y.shape(2)}), mx::bfloat16);
}

// Fused 2-pass paged MLA decode and verify attention with 0-ULP parity across
// seq_q in 1..8 and both BF16 and Q8_0 paged latent KV pools.
inline Array mla_attention_decode_fused(const Array& q_nope, const Array& q_pe,
                                        const PagedLatentKvPool& kv_pool,
                                        const Array& g_gate, const Array& w_uk,
                                        const Array& w_uv_t, int start_pos, float scale,
                                        bool exact_lanes = true) {
    const int seq_q = q_nope.shape(0);
    const int num_heads = q_nope.shape(1);
    const bool exact_rows = exact_lanes && seq_q > 1 && seq_q <= 8;

    Array qn_h = mx::transpose(mx::astype(q_nope, mx::float32), {1, 0, 2});
    Array qp_h = mx::transpose(mx::astype(q_pe, mx::float32), {1, 0, 2});
    Array q_abs = row_exact_matmul(qn_h, w_uk, exact_rows);
    Array o_lat = mla_decode_paged_2pass(q_abs, qp_h, kv_pool, start_pos, scale);

    Array g_h = mx::transpose(
        g_gate.dtype() == mx::float32 ? g_gate : mx::astype(g_gate, mx::float32), {1, 0});
    o_lat = o_lat * mx::expand_dims(g_h, -1);

    Array y_h = row_exact_matmul(o_lat, w_uv_t, exact_rows);
    Array y = mx::transpose(y_h, {1, 0, 2});
    return mx::astype(mx::reshape(y, {seq_q, num_heads * y.shape(2)}), mx::bfloat16);
}

// Set VESPERFORGE_BAILING_MLA_DECODE_BATCH_LONG=0 to restrict multi-lane paged
// MLA decode to single-round page counts (<= 6 pages per lane).
inline bool bailing_mla_decode_batch_long_enabled() {
    const char* value = std::getenv("VESPERFORGE_BAILING_MLA_DECODE_BATCH_LONG");
    return !(value && std::string_view(value) == "0");
}

// Multi-lane (W = 2..4) paged MLA decode hoisting w_uk and w_uv_t across lanes,
// using z-grid mla_decode_paged_2pass_batch for homogeneous KV pools and falling
// back to per-lane paged decode for heterogeneous pools while keeping projections hoisted.
inline Array mla_attention_decode_batch_fused(const Array& q_nope, const Array& q_pe,
                                              std::span<const PagedLatentKvPool* const> kv_pools,
                                              std::span<const int> start_positions,
                                              const Array& g_gate, const Array& w_uk,
                                              const Array& w_uv_t, float scale,
                                              bool exact_lanes = true) {
    if (start_positions.size() != kv_pools.size()) {
        throw std::invalid_argument("mla_attention_decode_batch_fused pool and position count mismatch");
    }
    const int width = static_cast<int>(kv_pools.size());
    const int num_heads = q_nope.shape(1);
    if (width == 0) {
        return mx::zeros({0, num_heads * w_uv_t.shape(2)}, mx::bfloat16);
    }
    int max_pages = 0;
    int single_partials = 0;
    for (int lane = 0; lane < width; ++lane) {
        if (!kv_pools[lane]) {
            throw std::invalid_argument("mla_attention_decode_batch_fused lane has null KV pool");
        }
        const int pr = kv_pools[lane]->page_rows();
        if (pr > 0 && start_positions[lane] >= 0) {
            const int lp = start_positions[lane] / pr + 1;
            max_pages = std::max(max_pages, lp);
            single_partials += (lp + mla_decode_detail::batch_pages - 1) /
                               mla_decode_detail::batch_pages;
        }
    }
    int batch_partials = 0;
    for (int super = 0; super < max_pages; super += mla_decode_detail::batch_pages) {
        const int span = std::min(mla_decode_detail::batch_pages, max_pages - super);
        batch_partials += (span + mla_decode_detail::multi_lane_pages_per_lane - 1) /
                          mla_decode_detail::multi_lane_pages_per_lane;
    }
    const bool exact_rows = exact_lanes && width > 1 && width <= 8;

    Array qn_h = mx::transpose(mx::astype(q_nope, mx::float32), {1, 0, 2});
    Array qp_h = mx::transpose(mx::astype(q_pe, mx::float32), {1, 0, 2});
    Array q_abs = row_exact_matmul(qn_h, w_uk, exact_rows);

    // Use the multi-lane z-grid kernel for single-round contexts (<= 6 pages per lane)
    // and for multi-super-batch contexts (> 22 pages) within BoundDecode capacity when
    // batched partial launches do not exceed per-lane launches.
    const bool page_count_ok =
        max_pages <= mla_decode_detail::multi_lane_pages_per_lane ||
        (bailing_mla_decode_batch_long_enabled() &&
         max_pages > mla_decode_detail::batch_pages &&
         num_heads * width >= 8 &&
         max_pages <= mla_decode_detail::bound_supers * mla_decode_detail::batch_pages &&
         batch_partials <= single_partials);
    bool homogeneous_paged = width >= 2 && width <= 4 &&
                             page_count_ok &&
                             bailing_mla_decode_batch_enabled() &&
                             mla_decode_paged_supported(kv_pools[0]->kv_lora_rank(),
                                                        kv_pools[0]->qk_rope_dim(),
                                                        kv_pools[0]->page_rows());
    if (homogeneous_paged) {
        const auto mode0 = kv_pools[0]->mode();
        const int pr0 = kv_pools[0]->page_rows();
        for (int lane = 1; lane < width; ++lane) {
            if (kv_pools[lane]->mode() != mode0 || kv_pools[lane]->page_rows() != pr0) {
                homogeneous_paged = false;
                break;
            }
        }
    }

    Array o_lat(0.0f);
    if (homogeneous_paged) {
        o_lat = mla_decode_paged_2pass_batch(q_abs, qp_h, kv_pools, start_positions, scale);
    } else {
        std::vector<Array> o_lanes;
        o_lanes.reserve(static_cast<size_t>(width));
        for (int lane = 0; lane < width; ++lane) {
            Array qa_l = mx::slice(q_abs, {0, lane, 0}, {num_heads, lane + 1, q_abs.shape(2)});
            Array qp_l = mx::slice(qp_h, {0, lane, 0}, {num_heads, lane + 1, qp_h.shape(2)});
            o_lanes.push_back(mla_decode_paged_2pass(
                qa_l, qp_l, *kv_pools[lane], start_positions[lane], scale));
        }
        o_lat = width == 1 ? std::move(o_lanes[0]) : mx::concatenate(o_lanes, 1);
    }

    Array g_h = mx::transpose(
        g_gate.dtype() == mx::float32 ? g_gate : mx::astype(g_gate, mx::float32), {1, 0});
    o_lat = o_lat * mx::expand_dims(g_h, -1);

    Array y_h = row_exact_matmul(o_lat, w_uv_t, exact_rows);
    Array y = mx::transpose(y_h, {1, 0, 2});
    return mx::astype(mx::reshape(y, {width, num_heads * y.shape(2)}), mx::bfloat16);
}

// Expanded MLA attention (used for short prefill S <= 2048 and parity checks).
inline Array mla_attention_expanded(const Array& q_nope, const Array& q_pe,
                                    const Array& c_kv_all, const Array& k_pe_all,
                                    const Array& g_gate, const Array& w_uk,
                                    const Array& w_uv, int start_pos, float scale,
                                    bool exact_lanes = true) {
    const int seq_q = q_nope.shape(0);
    const int num_heads = q_nope.shape(1);
    const int seq_k = c_kv_all.shape(0);

    if (!exact_lanes && seq_q >= 16) {
        Array c_bf16 = mx::expand_dims(mx::astype(c_kv_all, mx::bfloat16), 0);  // [1, S, r_kv]
        Array k_pe_bf16 = mx::astype(k_pe_all, mx::bfloat16);                   // [S, r_pe]
        Array w_uk_t = mx::transpose(mx::astype(w_uk, mx::bfloat16), {0, 2, 1});
        Array w_uv_t = mx::transpose(mx::astype(w_uv, mx::bfloat16), {0, 2, 1});

        Array k_nope = mx::matmul(c_bf16, w_uk_t);  // [H, S, nope] BF16
        Array v_exp = mx::matmul(c_bf16, w_uv_t);   // [H, S, vdim] BF16

        Array qn_h = mx::transpose(mx::astype(q_nope, mx::bfloat16), {1, 0, 2});
        Array qp_h = mx::transpose(mx::astype(q_pe, mx::bfloat16), {1, 0, 2});

        Array scores = (mx::astype(mx::matmul(qn_h, mx::transpose(k_nope, {0, 2, 1})), mx::float32) +
                        mx::astype(mx::matmul(qp_h, mx::transpose(k_pe_bf16)), mx::float32)) * Array(scale);

        Array q_pos = mx::arange(start_pos, start_pos + seq_q, mx::int32);
        Array k_pos = mx::arange(seq_k, mx::int32);
        Array mask = mx::greater(mx::expand_dims(k_pos, 0), mx::expand_dims(q_pos, 1));
        scores = mx::where(mx::expand_dims(mask, 0),
                           Array(-std::numeric_limits<float>::infinity()), scores);

        Array probs = mx::softmax(scores, -1, true);
        Array y_h = mx::astype(mx::matmul(mx::astype(probs, mx::bfloat16), v_exp), mx::float32);
        Array g_h = mx::transpose(g_gate, {1, 0});
        y_h = y_h * mx::expand_dims(g_h, -1);

        Array y = mx::transpose(y_h, {1, 0, 2});
        return mx::astype(mx::reshape(y, {seq_q, num_heads * y.shape(2)}), mx::bfloat16);
    }

    Array c_f = mx::astype(c_kv_all, mx::float32);  // [S, r_kv]
    Array k_pe_f = mx::astype(k_pe_all, mx::float32);  // [S, r_pe]
    Array c_b = mx::expand_dims(c_f, 0);  // [1, S, r_kv]

    Array k_nope = mx::matmul(c_b, mx::transpose(w_uk, {0, 2, 1}));  // [H, S, nope]
    Array v_exp = mx::matmul(c_b, mx::transpose(w_uv, {0, 2, 1}));   // [H, S, vdim]

    Array qn_h = mx::transpose(mx::astype(q_nope, mx::float32), {1, 0, 2});
    Array qp_h = mx::transpose(mx::astype(q_pe, mx::float32), {1, 0, 2});

    Array scores = (mx::matmul(qn_h, mx::transpose(k_nope, {0, 2, 1})) +
                    mx::matmul(qp_h, mx::transpose(k_pe_f))) * Array(scale);

    if (seq_q > 1) {
        Array q_pos = mx::arange(start_pos, start_pos + seq_q, mx::int32);
        Array k_pos = mx::arange(seq_k, mx::int32);
        Array mask = mx::greater(mx::expand_dims(k_pos, 0), mx::expand_dims(q_pos, 1));
        scores = mx::where(mx::expand_dims(mask, 0),
                           Array(-std::numeric_limits<float>::infinity()), scores);
    }

    Array probs = mx::softmax(scores, -1, true);
    Array y_h = mx::matmul(probs, v_exp);  // [H, T, vdim]
    Array g_h = mx::transpose(g_gate, {1, 0});  // [H, T]
    y_h = y_h * mx::expand_dims(g_h, -1);

    Array y = mx::transpose(y_h, {1, 0, 2});  // [T, H, vdim]
    return mx::astype(mx::reshape(y, {seq_q, num_heads * y.shape(2)}), mx::bfloat16);
}

inline std::atomic<uint64_t>& bailing_mla_kv_prep_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t bailing_mla_kv_prep_dispatch_count() {
    return bailing_mla_kv_prep_dispatch_counter().load(std::memory_order_relaxed);
}

inline bool& bailing_mla_kv_prep_dispatch_counter_paused() {
    thread_local bool paused = false;
    return paused;
}

// Pauses the process-wide MLA KV prep dispatch counter on this thread while a prewarm runs.
struct PauseMlaKvPrepDispatchCounter {
    bool saved = bailing_mla_kv_prep_dispatch_counter_paused();
    PauseMlaKvPrepDispatchCounter() noexcept {
        bailing_mla_kv_prep_dispatch_counter_paused() = true;
    }
    ~PauseMlaKvPrepDispatchCounter() noexcept {
        bailing_mla_kv_prep_dispatch_counter_paused() = saved;
    }
};

// Fused MLA kv_a [T, r_kv + rope_dim] split, RMSNorm(c_kv), and multi-span interleaved YaRN RoPE(k_pe).
inline std::pair<Array, Array> mla_kv_prep_spans_fused(const Array& kv_a,
                                                       const Array& kv_a_layernorm,
                                                       std::span<const MlaRopeSpan> spans,
                                                       const BailingV3Config& config) {
    const int seq_len = kv_a.ndim() == 2 ? kv_a.shape(0) : 0;
    const int r_kv = config.kv_lora_rank;
    const int rope_dim = config.qk_rope_dim;
    const int half_d = rope_dim / 2;

    if (kv_a.ndim() == 2 && seq_len == 0) {
        return {mx::zeros({0, r_kv}, kv_a.dtype()), mx::zeros({0, rope_dim}, kv_a.dtype())};
    }
    if (spans.empty() || spans.size() > 4) {
        throw std::invalid_argument("mla_kv_prep_spans_fused supports 1..4 spans");
    }
    int prev_end = 0;
    for (const auto& sp : spans) {
        if (sp.end_row < prev_end || sp.end_row > seq_len) {
            throw std::invalid_argument("invalid MLA KV prep span boundary");
        }
        prev_end = sp.end_row;
    }
    if (prev_end != seq_len) {
        throw std::invalid_argument("MLA KV prep spans must cover all rows");
    }

    const auto fallback = [&]() -> std::pair<Array, Array> {
        Array c_kv_raw = mx::slice(kv_a, {0, 0}, {seq_len, r_kv});
        Array k_pe_raw = mx::slice(kv_a, {0, r_kv}, {seq_len, r_kv + rope_dim});
        Array c_kv = rms_norm(c_kv_raw, kv_a_layernorm, config.rms_norm_eps);
        if (spans.size() == 1) {
            Array k_pe_rot = apply_interleaved_yarn_rope(k_pe_raw, spans[0].start_pos, config);
            return {std::move(c_kv), std::move(k_pe_rot)};
        }
        std::vector<Array> k_parts;
        k_parts.reserve(spans.size());
        int begin = 0;
        for (const auto& sp : spans) {
            if (sp.end_row == begin) continue;
            Array seg = mx::slice(k_pe_raw, {begin, 0}, {sp.end_row, rope_dim});
            k_parts.push_back(apply_interleaved_yarn_rope(seg, sp.start_pos, config));
            begin = sp.end_row;
        }
        Array k_pe_rot = k_parts.size() == 1 ? std::move(k_parts[0]) : mx::concatenate(k_parts, 0);
        return {std::move(c_kv), std::move(k_pe_rot)};
    };

    if (!bailing_fused_ops_enabled() || !bailing_mla_kv_prep_enabled() ||
        mx::default_device() != mx::Device::gpu ||
        kv_a.ndim() != 2 || kv_a_layernorm.ndim() != 1 ||
        kv_a.dtype() != mx::bfloat16 || kv_a_layernorm.dtype() != mx::bfloat16 ||
        seq_len <= 0 || kv_a.shape(1) != r_kv + rope_dim ||
        kv_a_layernorm.shape(0) != r_kv ||
        kv_a.size() < 8 || kv_a_layernorm.size() < 8 ||
        !bailing_rms_norm_metal_dim_supported(r_kv) ||
        rope_dim < 16 || (rope_dim % 2) != 0 || half_d > 128) {
        return fallback();
    }

    const int tg = bailing_rms_norm_metal_tg(r_kv);
    if (half_d > tg || (tg > 512 && !rms_norm_metal_1024_launches()) ||
        !is_known_row_contiguous(kv_a) ||
        !is_known_row_contiguous(kv_a_layernorm)) {
        return fallback();
    }

    auto [inv_freq, cos_sin_scale] = yarn_inv_freq_and_scale(config);
    if (inv_freq.size() < 8) {
        return fallback();
    }

    static const auto kernel = vf::metal_kernel(
        "vf_bailing_mla_kv_prep_bf16",
        {"kv_a", "w", "inv_freq", "params_i", "params_f"},
        {"c_kv", "k_pe_rot"},
        R"metal(
        #pragma clang fp contract(off)
        const uint row = threadgroup_position_in_grid.y;
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint T = uint(params_i[0]);
        const uint R_KV = uint(params_i[1]);
        const uint HALF_D = uint(params_i[2]);
        const uint TG = threads_per_threadgroup.x;
        if (row >= T) return;

        const size_t stride = size_t(R_KV + HALF_D * 2u);
        const size_t in_base = size_t(row) * stride;
        const size_t c_base = size_t(row) * size_t(R_KV);

        float4 vals[4];
        float acc = 0.0f;
        uint it = 0u;
        for (uint col = tid * 4u; col < R_KV; col += TG * 4u, ++it) {
            const float4 v = float4(*(const device packed_bfloat4*)(kv_a + in_base + col));
            vals[it] = v;
            const float4 sq = v * v;
            acc = (((acc + sq.x) + sq.y) + sq.z) + sq.w;
        }
        acc = simd_sum(acc);
        threadgroup float sg_sums[32];
        if (lane == 0u) {
            sg_sums[sg] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint num_sg = TG / 32u;
        if (sg == 0u) {
            float s = (lane < num_sg) ? sg_sums[lane] : 0.0f;
            s = simd_sum(s);
            if (lane == 0u) {
                sg_sums[0] = metal::precise::rsqrt(s * (1.0f / float(R_KV)) + params_f[1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv = sg_sums[0];
        it = 0u;
        for (uint col = tid * 4u; col < R_KV; col += TG * 4u, ++it) {
            const float4 wv = float4(*(const device packed_bfloat4*)(w + col));
            const float4 o = wv * (vals[it] * inv);
            *(device packed_bfloat4*)(c_kv + c_base + col) =
                packed_bfloat4(bfloat16_t(o.x), bfloat16_t(o.y), bfloat16_t(o.z), bfloat16_t(o.w));
        }

        if (tid < HALF_D) {
            int span_begin = 0;
            int span_pos = params_i[8];
            const int r_i = int(row);
            const int n_spans = params_i[3];
            if (n_spans > 1) {
                if (r_i >= params_i[4]) { span_begin = params_i[4]; span_pos = params_i[9]; }
                if (n_spans > 2 && r_i >= params_i[5]) { span_begin = params_i[5]; span_pos = params_i[10]; }
                if (n_spans > 3 && r_i >= params_i[6]) { span_begin = params_i[6]; span_pos = params_i[11]; }
            }
            const float pos = float(span_pos + (r_i - span_begin));
            const float angle = pos * inv_freq[tid];
            const float cs = params_f[0];
            const float c = metal::precise::cos(angle) * cs;
            const float s = metal::precise::sin(angle) * cs;
            const size_t pe_in = in_base + size_t(R_KV) + size_t(tid) * 2u;
            const float x_even = float(kv_a[pe_in]);
            const float x_odd = float(kv_a[pe_in + 1u]);
            const float r_even = x_even * c - x_odd * s;
            const float r_odd = x_odd * c + x_even * s;
            const size_t pe_out = size_t(row) * size_t(HALF_D * 2u) + size_t(tid) * 2u;
            k_pe_rot[pe_out] = bfloat16_t(r_even);
            k_pe_rot[pe_out + 1u] = bfloat16_t(r_odd);
        }
        )metal",
        "",
        true);

    std::array<int32_t, 12> pi{seq_len, r_kv, half_d, static_cast<int32_t>(spans.size()),
                               seq_len, seq_len, seq_len, seq_len, 0, 0, 0, 0};
    for (size_t i = 0; i < spans.size(); ++i) {
        pi[4 + i] = spans[i].end_row;
        pi[8 + i] = spans[i].start_pos;
    }
    const std::array<float, 8> pf{cos_sin_scale, config.rms_norm_eps, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    Array params_i(pi.data(), {12}, mx::int32);
    Array params_f(pf.data(), {8}, mx::float32);
    Array inv_c = mx::contiguous(inv_freq);

    if (!bailing_mla_kv_prep_dispatch_counter_paused()) {
        bailing_mla_kv_prep_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
    }
    auto outs = kernel(
        {kv_a, kv_a_layernorm, inv_c, params_i, params_f},
        {{seq_len, r_kv}, {seq_len, rope_dim}},
        {mx::bfloat16, mx::bfloat16},
        {tg, seq_len, 1},
        {tg, 1, 1},
        {},
        std::nullopt,
        false,
        {});
    return {std::move(outs[0]), std::move(outs[1])};
}

// Fused MLA kv_a [T, r_kv + rope_dim] split, RMSNorm(c_kv), and interleaved YaRN RoPE(k_pe).
inline std::pair<Array, Array> mla_kv_prep_fused(const Array& kv_a,
                                                 const Array& kv_a_layernorm,
                                                 int start_pos,
                                                 const BailingV3Config& config) {
    const int seq_len = kv_a.ndim() == 2 ? kv_a.shape(0) : 0;
    const std::array<MlaRopeSpan, 1> span{MlaRopeSpan{seq_len, start_pos}};
    return mla_kv_prep_spans_fused(kv_a, kv_a_layernorm, span, config);
}

// Forward pass for one Head-Wise Gated MLA layer.
// Appends [c_kv, k_pe] to the paged 576-dim latent KV pool.
// When S_total > config.absorb_prefill_threshold (2048), auto_select forces
// absorbed latent attention.
inline Array mla_layer_forward(const Array& x, const MlaLayerWeights& weights,
                               PagedLatentKvPool& kv_pool, int start_pos,
                               const BailingV3Config& config,
                               bool exact_lanes = true,
                               MlaExecPath path = MlaExecPath::auto_select,
                               bool* used_absorbed_out = nullptr) {
    const int seq_len = x.shape(0);
    const int num_heads = config.num_heads;
    const int qk_dim = config.qk_head_dim();
    const int nope_dim = config.qk_nope_dim;
    const int rope_dim = config.qk_rope_dim;
    const int r_kv = config.kv_lora_rank;

    // 1. Parameterized Q + latent KV_a projection (Q-LoRA for flash, direct q_proj for air).
    auto [q_in, kv_a] = mla_project_q_and_kv_a(x, weights, config, exact_lanes);
    Array q_flat = Array(0.0f);
    if (config.q_lora_rank.has_value()) {
        if (!weights.q_a_layernorm || !weights.q_b_proj) {
            throw std::invalid_argument("flash MLA requires q_a_proj, q_a_layernorm, and q_b_proj");
        }
        Array qa_norm = rms_norm(q_in, *weights.q_a_layernorm, config.rms_norm_eps);
        q_flat = linear_project(qa_norm, *weights.q_b_proj, exact_lanes);
    } else {
        q_flat = std::move(q_in);
    }

    Array q_h = mx::reshape(q_flat, {seq_len, num_heads, qk_dim});
    Array q_nope = mx::slice(q_h, {0, 0, 0}, {seq_len, num_heads, nope_dim});
    Array q_pe = mx::slice(q_h, {0, 0, nope_dim}, {seq_len, num_heads, qk_dim});

    // 2. Latent KV split (512, 64) + RMSNorm(512) + YaRN RoPE(64).
    auto [c_kv, k_pe_rot] = mla_kv_prep_fused(kv_a, weights.kv_a_layernorm, start_pos, config);

    const bool use_flash = (path == MlaExecPath::auto_select && !exact_lanes && seq_len > 8 &&
                            mla_prefill_flash_supported(nope_dim, rope_dim, config.v_head_dim));

    // 3. Odd-even interleaved YaRN RoPE (mscale_all_dim = 0 scales cos/sin only).
    Array q_pe_rot = apply_interleaved_yarn_rope(q_pe, start_pos, config, use_flash);

    // 4. Append 576-dim latent to paged KV pool.
    kv_pool.append(c_kv, k_pe_rot);
    const int total_k = kv_pool.length();

    // 5. Head-wise sigmoid gate: g = sigmoid(g_proj(x)) in FP32 [T, H].
    Array g_raw = linear_project(x, weights.g_proj, exact_lanes, mx::float32);
    Array g_gate = mx::sigmoid(g_raw);

    // 6. Attention dispatch: fused paged Flash-MLA for non-exact prefill (T > 8),
    // fused 2-pass 0-ULP paged decode for T in 1..8, and streaming fallback otherwise.
    const float scale = mla_softmax_scale(config);
    const bool use_absorbed = (path == MlaExecPath::force_absorbed) ||
                              (path == MlaExecPath::auto_select &&
                               (total_k > config.absorb_prefill_threshold || seq_len <= 8));
    if (used_absorbed_out) {
        *used_absorbed_out = use_absorbed;
    }

    Array attn_out = Array(0.0f);
    if (use_flash) {
        Array kv_b_bf16 = mla_cached_kv_b_bf16(weights);
        attn_out = mla_prefill_flash_paged(q_nope, q_pe_rot, kv_pool, g_gate, kv_b_bf16,
                                           start_pos, scale, nope_dim, config.v_head_dim, true);
    } else if (path == MlaExecPath::auto_select && seq_len >= 1 && seq_len <= 8 &&
               mla_decode_paged_supported(r_kv, rope_dim, kv_pool.page_rows())) {
        auto [w_uk, w_uv] = mla_decompose_kv_b(weights, config);
        (void)w_uv;
        Array w_uv_t = mla_cached_w_uv_t(weights, config);
        attn_out = mla_attention_decode_fused(q_nope, q_pe_rot, kv_pool, g_gate,
                                              w_uk, w_uv_t, start_pos, scale, exact_lanes);
    } else if (use_absorbed) {
        auto [w_uk, w_uv] = mla_decompose_kv_b(weights, config);
        attn_out = mla_attention_absorbed(q_nope, q_pe_rot, kv_pool,
                                          g_gate, w_uk, w_uv, start_pos, scale, exact_lanes);
    } else {
        auto [w_uk, w_uv] = mla_decompose_kv_b(weights, config);
        auto [c_kv_all, k_pe_all] = kv_pool.read_latent(total_k);
        attn_out = mla_attention_expanded(q_nope, q_pe_rot, c_kv_all, k_pe_all,
                                          g_gate, w_uk, w_uv, start_pos, scale, exact_lanes);
    }

    // 7. MLA output projection (.dense).
    return linear_project(attn_out, weights.dense, exact_lanes);
}

// Exact reference MLA forward with 3D YaRN M-RoPE for multimodal prefill.
// Never dispatches fused flash MLA prefill, keeping pure-text kernels untouched.
inline Array mla_layer_forward_mrope(const Array& x, const MlaLayerWeights& weights,
                                     PagedLatentKvPool& kv_pool, int kv_start_pos,
                                     const int32_t* positions_3d,
                                     const BailingV3Config& config) {
    const int seq_len = x.shape(0);
    const int num_heads = config.num_heads;
    const int qk_dim = config.qk_head_dim();
    const int nope_dim = config.qk_nope_dim;
    const int rope_dim = config.qk_rope_dim;
    const int r_kv = config.kv_lora_rank;

    auto [q_in, kv_a] = mla_project_q_and_kv_a(x, weights, config, true);
    Array q_flat = Array(0.0f);
    if (config.q_lora_rank.has_value()) {
        if (!weights.q_a_layernorm || !weights.q_b_proj) {
            throw std::invalid_argument("flash MLA requires q_a_proj, q_a_layernorm, and q_b_proj");
        }
        Array qa_norm = rms_norm(q_in, *weights.q_a_layernorm, config.rms_norm_eps);
        q_flat = linear_project(qa_norm, *weights.q_b_proj, true);
    } else {
        q_flat = std::move(q_in);
    }

    Array q_h = mx::reshape(q_flat, {seq_len, num_heads, qk_dim});
    Array q_nope = mx::slice(q_h, {0, 0, 0}, {seq_len, num_heads, nope_dim});
    Array q_pe = mx::slice(q_h, {0, 0, nope_dim}, {seq_len, num_heads, qk_dim});

    Array c_kv_raw = mx::slice(kv_a, {0, 0}, {seq_len, r_kv});
    Array k_pe_raw = mx::slice(kv_a, {0, r_kv}, {seq_len, r_kv + rope_dim});
    Array c_kv = rms_norm(c_kv_raw, weights.kv_a_layernorm, config.rms_norm_eps);

    Array q_pe_rot = apply_interleaved_yarn_mrope(q_pe, positions_3d, config);
    Array k_pe_rot = apply_interleaved_yarn_mrope(k_pe_raw, positions_3d, config);

    kv_pool.append(c_kv, k_pe_rot);
    const int total_k = kv_pool.length();

    Array g_raw = linear_project(x, weights.g_proj, true, mx::float32);
    Array g_gate = mx::sigmoid(g_raw);

    const float scale = mla_softmax_scale(config);
    Array attn_out = Array(0.0f);
    if (seq_len >= 1 && seq_len <= 8 &&
        mla_decode_paged_supported(r_kv, rope_dim, kv_pool.page_rows())) {
        auto [w_uk, w_uv] = mla_decompose_kv_b(weights, config);
        (void)w_uv;
        Array w_uv_t = mla_cached_w_uv_t(weights, config);
        attn_out = mla_attention_decode_fused(q_nope, q_pe_rot, kv_pool, g_gate,
                                              w_uk, w_uv_t, kv_start_pos, scale, true);
    } else if (total_k > config.absorb_prefill_threshold || seq_len <= 8) {
        auto [w_uk, w_uv] = mla_decompose_kv_b(weights, config);
        attn_out = mla_attention_absorbed(q_nope, q_pe_rot, kv_pool,
                                          g_gate, w_uk, w_uv, kv_start_pos, scale, true);
    } else {
        auto [w_uk, w_uv] = mla_decompose_kv_b(weights, config);
        auto [c_kv_all, k_pe_all] = kv_pool.read_latent(total_k);
        attn_out = mla_attention_expanded(q_nope, q_pe_rot, c_kv_all, k_pe_all,
                                          g_gate, w_uk, w_uv, kv_start_pos, scale, true);
    }

    return linear_project(attn_out, weights.dense, true);
}

}  // namespace vf::bailing
