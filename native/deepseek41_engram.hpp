#pragma once

// DeepSeek-V4.1 GPU Engram gated residual operator.
// Matches the official DeepSeek-V4.1-Flash Engram specification:
// per-stream eps = 1e-20 RMSNorm, exact IEEE copysign(sqrt(max(|dot|, 1e-6)), dot),
// and zero gate on non-text / image positions (token_mask == false).
// All FP8+UE8M0 dequantization and gating run on GPU with zero CPU sync.

#include "metal_kernel.hpp"
#include "deepseek41_state.hpp"
#include "deepseek41_linear.hpp"

#include <cmath>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace vf::dsv41 {

struct EngramLayerInput {
    std::optional<Array> embeddings_bf16;
    std::optional<Array> fp8_weights;    // [total_rows, cols * head_dim] uint8 (E4M3FN)
    std::optional<Array> ue8m0_scales;   // [total_rows, cols * (head_dim / 32)] uint8 (UE8M0)
    std::optional<Array> token_mask;     // [total_rows] bool (true = text, false = image/masked)
    std::optional<Array> affine_weights = std::nullopt;
    std::optional<Array> affine_scales = std::nullopt;
    std::optional<Array> affine_biases = std::nullopt;
    int affine_bits = 0;
    int affine_group_size = 0;
};

struct EngramBatchInput {
    std::unordered_map<int, EngramLayerInput> by_layer;
    std::function<std::optional<EngramLayerInput>(int layer_id, int layer_hash_index,
                                                   std::span<const size_t> caller_by_lane)> provider;
    std::function<void(int layer_hash_index)> consumed;

    std::optional<EngramLayerInput> resolve(int layer_id, int layer_hash_index,
                                            std::span<const size_t> caller_by_lane = {},
                                            std::span<const int> lane_lengths = {}) const {
        const auto it = by_layer.find(layer_id);
        if (it == by_layer.end()) {
            return provider ? provider(layer_id, layer_hash_index, caller_by_lane) : std::nullopt;
        }
        if (caller_by_lane.empty()) return it->second;

        std::vector<int> starts(caller_by_lane.size() + 1, 0);
        for (size_t lane = 0; lane < caller_by_lane.size(); ++lane) {
            starts[caller_by_lane[lane] + 1] = lane_lengths[lane];
        }
        for (size_t i = 1; i < starts.size(); ++i) starts[i] += starts[i - 1];

        // Materialized inputs are packed in caller order before the cohort is known.
        const auto reorder = [&](const std::optional<Array>& input) -> std::optional<Array> {
            if (!input) return std::nullopt;
            std::vector<Array> parts;
            mx::Shape begin(input->ndim(), 0);
            auto end = input->shape();
            for (size_t caller : caller_by_lane) {
                begin[0] = starts[caller];
                end[0] = starts[caller + 1];
                parts.push_back(mx::slice(*input, begin, end));
            }
            return mx::concatenate(parts, 0);
        };
        const auto& input = it->second;
        return EngramLayerInput{reorder(input.embeddings_bf16), reorder(input.fp8_weights),
                                reorder(input.ue8m0_scales), reorder(input.token_mask),
                                reorder(input.affine_weights), reorder(input.affine_scales),
                                reorder(input.affine_biases), input.affine_bits, input.affine_group_size};
    }
};

namespace detail {

// Pure GPU Metal kernel for dual-extent Engram FP8 (E4M3FN) + UE8M0 (gs=32) -> BF16.
inline Array dequantize_engram_fp8_gpu(const Array& fp8_weights, const Array& ue8m0_scales) {
    if (fp8_weights.ndim() != 2 || ue8m0_scales.ndim() != 2 ||
        fp8_weights.dtype() != mx::uint8 || ue8m0_scales.dtype() != mx::uint8) {
        throw std::invalid_argument("engram fp8 inputs must be 2D uint8 arrays");
    }
    const int rows = fp8_weights.shape(0);
    const int cols = fp8_weights.shape(1);
    const int scale_cols = ue8m0_scales.shape(1);
    if (ue8m0_scales.shape(0) != rows || cols % 32 != 0 || scale_cols != cols / 32) {
        throw std::invalid_argument("engram fp8 weight and scale shapes do not match");
    }
    const int total = rows * cols;
    if (total == 0) {
        return mx::zeros({rows, cols}, mx::bfloat16);
    }

    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_dequant_engram_fp8",
        {"weights", "scales", "total_elems"},
        {"out"},
        R"metal(
        const uint i = thread_position_in_grid.x;
        if (i >= uint(total_elems)) return;
        const uchar b = weights[i];
        const uchar sc_b = scales[i >> 5];
        const uint sign_bit = (uint(b) & 0x80u) << 24;
        const uint mag = uint(b) & 0x7Fu;
        const uint exp = mag >> 3;
        const uint mant = mag & 0x7u;
        float val;
        if (mag == 0x7Fu) {
            val = NAN;
        } else if (exp == 0u) {
            const float sub = float(mant) * 0.001953125f;
            val = (sign_bit != 0u) ? -sub : sub;
        } else {
            val = as_type<float>(sign_bit | ((exp + 120u) << 23) | (mant << 20));
        }
        const float sc = (sc_b == 0u) ? as_type<float>(0x00400000u) : as_type<float>(uint(sc_b) << 23);
        out[i] = bfloat(val * sc);
        )metal");

    auto w = mx::contiguous(fp8_weights);
    auto s = mx::contiguous(ue8m0_scales);
    return kernel({w, s, Array(total, mx::int32)},
                  {{rows, cols}}, {mx::bfloat16},
                  {((total + 255) / 256) * 256, 1, 1}, {256, 1, 1},
                  {}, std::nullopt, false, {})[0];
}

inline Array ieee_copysign_f32(const Array& mag, const Array& sign_src) {
    auto mag_bits = mx::bitwise_and(mx::view(mag, mx::uint32), Array(0x7FFFFFFFu, mx::uint32));
    auto sign_bits = mx::bitwise_and(mx::view(sign_src, mx::uint32), Array(0x80000000u, mx::uint32));
    return mx::view(mx::bitwise_or(mag_bits, sign_bits), mx::float32);
}

}  // namespace detail

inline Array apply_engram(const Array& h,
                          const EngramLayerInput& input,
                          const Weights& weights,
                          const std::string& layer_prefix,
                          const Config& cfg,
                          bool exact_lanes = false) {
    Array emb_bf16 = [&] {
        if (input.embeddings_bf16) return *input.embeddings_bf16;
        if (input.affine_weights) {
            if (!input.affine_scales || !input.affine_biases || input.affine_bits <= 0 || input.affine_group_size <= 0) {
                throw std::invalid_argument("invalid affine DeepSeek Engram input");
            }
            return mx::dequantize(*input.affine_weights, *input.affine_scales, *input.affine_biases,
                                  input.affine_group_size, input.affine_bits, "affine", std::nullopt, mx::bfloat16);
        }
        return detail::dequantize_engram_fp8_gpu(*input.fp8_weights, *input.ue8m0_scales);
    }();
    if (emb_bf16.dtype() != mx::bfloat16) {
        emb_bf16 = mx::astype(emb_bf16, mx::bfloat16);
    }
    const int n_tokens = h.shape(0);
    const int hc = cfg.hc_mult;
    const int dim = cfg.hidden_size;

    const std::string p = layer_prefix + ".engram";
    auto kv = decode_linear(weights, emb_bf16, p + ".wkv", exact_lanes);
    auto key_flat = mx::slice(kv, {0, 0}, {n_tokens, hc * dim});
    auto val_raw = mx::slice(kv, {0, hc * dim}, {n_tokens, (hc + 1) * dim});

    auto key = mx::reshape(mx::astype(key_flat, mx::float32), {n_tokens, hc, dim});
    auto val = mx::astype(val_raw, mx::float32);
    auto h_f32 = mx::astype(h, mx::float32);

    auto q_w = mx::astype(weights.get(p + ".q_weight"), mx::float32);
    auto k_w = mx::astype(weights.get(p + ".k_weight"), mx::float32);
    auto prod_w = mx::multiply(q_w, k_w);

    const Array eps(cfg.norm_eps, mx::float32);
    auto h_var = mx::mean(mx::square(h_f32), -1);
    auto k_var = mx::mean(mx::square(key), -1);
    auto rstd = mx::multiply(mx::rsqrt(mx::add(h_var, eps)), mx::rsqrt(mx::add(k_var, eps)));

    auto weighted = mx::multiply(mx::multiply(h_f32, mx::expand_dims(prod_w, 0)), key);
    const float inv_sqrt_dim = 1.0f / std::sqrt(static_cast<float>(dim));
    auto dot = mx::multiply(mx::multiply(mx::sum(weighted, -1), rstd),
                            Array(inv_sqrt_dim, mx::float32));

    auto clamped = mx::maximum(mx::abs(dot), Array(1e-6f, mx::float32));
    auto mag = mx::sqrt(clamped);
    auto signed_sqrt = detail::ieee_copysign_f32(mag, dot);
    auto gate = mx::sigmoid(signed_sqrt);

    if (input.token_mask.has_value()) {
        auto mask = mx::expand_dims(*input.token_mask, -1);
        gate = mx::where(mask, gate, Array(0.0f, mx::float32));
    }

    auto out = mx::add(h_f32, mx::multiply(mx::expand_dims(gate, -1), mx::expand_dims(val, 1)));
    return mx::astype(out, h.dtype());
}

}  // namespace vf::dsv41
