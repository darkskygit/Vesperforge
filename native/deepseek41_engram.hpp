#pragma once

// DeepSeek-V4.1 GPU Engram gated residual operator.
// Matches the official DeepSeek-V4.1-Flash Engram specification:
// per-stream eps = 1e-20 RMSNorm, exact IEEE copysign(sqrt(max(|dot|, 1e-6)), dot),
// and zero gate on non-text / image positions (token_mask == false).
// All FP8+UE8M0 dequantization and gating run on GPU with zero CPU sync.

#include "deepseek41_attention.hpp"
#include "metal_kernel.hpp"
#include "deepseek41_state.hpp"
#include "deepseek41_linear.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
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
    std::function<void()> prefetch_decode = {};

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
    const size_t total = static_cast<size_t>(rows) * cols;
    if (total == 0) {
        return mx::zeros({rows, cols}, mx::bfloat16);
    }

    constexpr size_t threads = 256;
    const size_t vectors = total / 4;
    const size_t grid = ((vectors + threads - 1) / threads) * threads;
    // The custom-kernel API takes signed int grid dimensions.
    if (grid > std::numeric_limits<int>::max()) {
        throw std::length_error("engram fp8 dequantization grid is too large");
    }
    const auto grid_x = static_cast<uint32_t>(grid);
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_dequant_engram_fp8",
        {"weights", "scales", "total_vectors"},
        {"out"},
        R"metal(
        const uint i = thread_position_in_grid.x;
        if (i >= total_vectors) return;
        const auto w4 = (const device packed_uchar4*)weights;
        const uint word = as_type<uint>(uchar4(w4[i]));
        const uchar sc_b = scales[i >> 3];
        const float sc = (sc_b == 0u) ? as_type<float>(0x00400000u) : as_type<float>(uint(sc_b) << 23);
        const float4 values = float4(decode_fp8(word), decode_fp8(word >> 8),
                                     decode_fp8(word >> 16), decode_fp8(word >> 24));
        ((device bfloat4*)out)[i] = bfloat4(values * sc);
        )metal",
        R"metal(
        inline float decode_fp8(uint b) {
            const uint sign_bit = (b & 0x80u) << 24;
            const uint mag = b & 0x7Fu;
            const uint exp = mag >> 3;
            const uint mant = mag & 0x7u;
            if (mag == 0x7Fu) return NAN;
            if (exp == 0u) {
                const float sub = float(mant) * 0.001953125f;
                return (sign_bit != 0u) ? -sub : sub;
            }
            return as_type<float>(sign_bit | ((exp + 120u) << 23) | (mant << 20));
        }
        )metal");

    return kernel({fp8_weights, ue8m0_scales, Array(static_cast<uint32_t>(vectors), mx::uint32)},
                  {{rows, cols}}, {mx::bfloat16},
                  {grid_x, 1, 1}, {threads, 1, 1},
                  {}, std::nullopt, false, {})[0];
}

inline Array ieee_copysign_f32(const Array& mag, const Array& sign_src) {
    auto mag_bits = mx::bitwise_and(mx::view(mag, mx::uint32), Array(0x7FFFFFFFu, mx::uint32));
    auto sign_bits = mx::bitwise_and(mx::view(sign_src, mx::uint32), Array(0x80000000u, mx::uint32));
    return mx::view(mx::bitwise_or(mag_bits, sign_bits), mx::float32);
}

inline Array engram_merge_stock(const Array& h, const Array& kv, const Array& q_weight,
                                const Array& k_weight, const std::optional<Array>& token_mask,
                                int hc, int dim, float eps_value) {
    const int n_tokens = h.shape(0);
    auto key_flat = mx::slice(kv, {0, 0}, {n_tokens, hc * dim});
    auto val_raw = mx::slice(kv, {0, hc * dim}, {n_tokens, (hc + 1) * dim});

    auto key = mx::reshape(mx::astype(key_flat, mx::float32), {n_tokens, hc, dim});
    auto val = mx::astype(val_raw, mx::float32);
    auto h_f32 = mx::astype(h, mx::float32);

    auto q_w = mx::astype(q_weight, mx::float32);
    auto k_w = mx::astype(k_weight, mx::float32);
    auto prod_w = mx::multiply(q_w, k_w);

    const Array eps(eps_value, mx::float32);
    auto h_var = mx::mean(mx::square(h_f32), -1);
    auto k_var = mx::mean(mx::square(key), -1);
    auto rstd = mx::multiply(mx::rsqrt(mx::add(h_var, eps)), mx::rsqrt(mx::add(k_var, eps)));

    auto weighted = mx::multiply(mx::multiply(h_f32, mx::expand_dims(prod_w, 0)), key);
    const float inv_sqrt_dim = 1.0f / std::sqrt(static_cast<float>(dim));
    auto dot = mx::multiply(mx::multiply(mx::sum(weighted, -1), rstd),
                            Array(inv_sqrt_dim, mx::float32));

    auto clamped = mx::maximum(mx::abs(dot), Array(1e-6f, mx::float32));
    auto mag = mx::sqrt(clamped);
    auto signed_sqrt = ieee_copysign_f32(mag, dot);
    auto gate = mx::sigmoid(signed_sqrt);

    if (token_mask.has_value()) {
        auto mask = mx::expand_dims(*token_mask, -1);
        gate = mx::where(mask, gate, Array(0.0f, mx::float32));
    }

    auto out = mx::add(h_f32, mx::multiply(mx::expand_dims(gate, -1), mx::expand_dims(val, 1)));
    return mx::astype(out, h.dtype());
}

inline Array engram_merge(const Array& h, const Array& kv, const Array& q_weight,
                          const Array& k_weight, const std::optional<Array>& token_mask,
                          int hc, int dim, float eps) {
    const int n_tokens = h.shape(0);
    const size_t rows = dim > 0 ? h.size() / dim : 0;
    // VESPERFORGE_DSV41_ENGRAM_MERGE=0 uses the stock MLX graph for comparison.
    const char* env = std::getenv("VESPERFORGE_DSV41_ENGRAM_MERGE");
    if ((env && std::string_view(env) == "0") || mx::default_device() != mx::Device::gpu ||
        dim <= 64 || dim % 4 != 0 || rows <= 1 || rows > std::numeric_limits<int>::max() ||
        h.dtype() != mx::bfloat16 || h.shape() != mx::Shape{n_tokens, hc, dim} ||
        kv.dtype() != mx::bfloat16 || kv.shape() != mx::Shape{n_tokens, (hc + 1) * dim} ||
        q_weight.dtype() != mx::bfloat16 || q_weight.shape() != mx::Shape{hc, dim} ||
        k_weight.dtype() != mx::bfloat16 || k_weight.shape() != q_weight.shape() ||
        (token_mask && (token_mask->dtype() != mx::bool_ || token_mask->shape() != mx::Shape{n_tokens})) ||
        !rms_norm_row_reduction(h)) {
        return engram_merge_stock(h, kv, q_weight, k_weight, token_mask, hc, dim, eps);
    }

    const int vectors = dim / 4;
    const int red_threads = dim <= 512 ? 32 : dim <= 1024 ? 128 :
        std::min(1024, ((vectors + 31) / 32) * 32);
    const int threads = (red_threads > 256 && (red_threads % 256) == 0) ? 256 : red_threads;
    const int vgroups_per_sg = red_threads / threads;
    const int steps_per_vg = (vectors + red_threads - 1) / red_threads;
    const int cache_slots = vgroups_per_sg * steps_per_vg;
    const bool cache_h = cache_slots <= 8;
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_engram_merge", {"h", "kv", "q_weight", "k_weight", "token_mask", "params"}, {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const uint row = threadgroup_position_in_grid.y;
        const uint token = row / HC;
        const uint stream = row % HC;
        const auto query = (const device packed_bfloat4*)h + size_t(row) * VECTORS;
        const auto key = (const device packed_bfloat4*)kv + (size_t(token) * (HC + 1) + stream) * VECTORS;
        const auto val = key + (HC - stream) * VECTORS;
        const auto qw = (const device packed_bfloat4*)q_weight + stream * VECTORS;
        const auto kw = (const device packed_bfloat4*)k_weight + stream * VECTORS;
        auto output = (device bfloat4*)out + size_t(row) * VECTORS;
        threadgroup float3 partials[32];
        threadgroup float shared_gate;
        bfloat4 q_cache[CACHE_H ? CACHE_SLOTS : 1];

        float gate = 0.0f;
        if (!HAS_MASK || token_mask[token]) {
            float3 sg_sums(0.0f);
            for (uint vg_i = 0; vg_i < VGROUPS_PER_SG; ++vg_i) {
                const uint vg = group + vg_i * (THREADS / 32u);
                const uint vtid = vg * 32u + lane;
                float3 vsum(0.0f);
                for (uint s = 0; s < STEPS_PER_VG; ++s) {
                    const uint v = vtid + s * RED_THREADS;
                    if (v >= VECTORS) break;
                    const bfloat4 qb = bfloat4(query[v]);
                    if (CACHE_H) q_cache[vg_i * STEPS_PER_VG + s] = qb;
                    const float4 q = float4(qb);
                    const float4 k = float4(key[v]);
                    const float4 w = float4(qw[v]) * float4(kw[v]);
                    const float4 weighted = (q * w) * k;
                    for (uint i = 0; i < 4; ++i) {
                        vsum += float3(q[i] * q[i], k[i] * k[i], weighted[i]);
                    }
                }
                vsum = float3(simd_sum(vsum.x), simd_sum(vsum.y), simd_sum(vsum.z));
                if (RED_THREADS > 32) {
                    if (lane == 0) partials[vg] = vsum;
                } else {
                    sg_sums = vsum;
                }
            }

            float3 sums = sg_sums;
            if (RED_THREADS > 32) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (group == 0) {
                    sums = lane < RED_THREADS / 32 ? partials[lane] : float3(0.0f);
                    sums = float3(simd_sum(sums.x), simd_sum(sums.y), simd_sum(sums.z));
                }
            }

            if (tid == 0) {
                const float inv_dim = 1.0f / float(VECTORS * 4);
                const float q_rstd = metal::precise::rsqrt(sums.x * inv_dim + params[0]);
                const float k_rstd = metal::precise::rsqrt(sums.y * inv_dim + params[0]);
                const float dot = (sums.z * (q_rstd * k_rstd)) * params[1];
                const float abs_dot = fabs(dot);
                const float mag = metal::precise::sqrt(isnan(abs_dot) ? abs_dot : fmax(abs_dot, 1e-6f));
                const float x = as_type<float>((as_type<uint>(mag) & 0x7fffffffu) |
                                              (as_type<uint>(dot) & 0x80000000u));
                const float y = 1.0f / (1.0f + metal::precise::exp(fabs(x)));
                shared_gate = x < 0.0f ? y : 1.0f - y;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            gate = shared_gate;
        } else if (CACHE_H) {
            for (uint vg_i = 0; vg_i < VGROUPS_PER_SG; ++vg_i) {
                const uint vg = group + vg_i * (THREADS / 32u);
                const uint vtid = vg * 32u + lane;
                for (uint s = 0; s < STEPS_PER_VG; ++s) {
                    const uint v = vtid + s * RED_THREADS;
                    if (v >= VECTORS) break;
                    q_cache[vg_i * STEPS_PER_VG + s] = bfloat4(query[v]);
                }
            }
        }

        for (uint vg_i = 0; vg_i < VGROUPS_PER_SG; ++vg_i) {
            const uint vg = group + vg_i * (THREADS / 32u);
            const uint vtid = vg * 32u + lane;
            for (uint s = 0; s < STEPS_PER_VG; ++s) {
                const uint v = vtid + s * RED_THREADS;
                if (v >= VECTORS) break;
                const float4 q = CACHE_H ? float4(q_cache[vg_i * STEPS_PER_VG + s]) : float4(query[v]);
                output[v] = bfloat4(q + gate * float4(val[v]));
            }
        }
        )metal");
    const float params[] = {eps, 1.0f / std::sqrt(static_cast<float>(dim))};
    return kernel({h, kv, q_weight, k_weight, token_mask.value_or(Array({true}, {1}, mx::bool_)),
                   Array(params, {2}, mx::float32)},
                  {h.shape()}, {mx::bfloat16}, {threads, static_cast<int>(rows), 1}, {threads, 1, 1},
                  {{"HC", hc}, {"VECTORS", vectors}, {"THREADS", threads}, {"RED_THREADS", red_threads},
                   {"VGROUPS_PER_SG", vgroups_per_sg}, {"STEPS_PER_VG", steps_per_vg},
                   {"CACHE_SLOTS", cache_slots}, {"CACHE_H", cache_h}, {"HAS_MASK", token_mask.has_value()}},
                  std::nullopt, false, {})[0];
}

}  // namespace detail

inline Array apply_engram(const Array& h,
                          const EngramLayerInput& input,
                          const Weights& weights,
                          const std::string& layer_prefix,
                          const Config& cfg,
                          bool exact_lanes = false,
                          bool use_verify_nax = false,
                          bool exact_trellis = false,
                          bool trellis_nax = false) {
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
    const std::string p = layer_prefix + ".engram";
    auto kv = decode_linear(weights, emb_bf16, p + ".wkv", exact_lanes && !use_verify_nax,
                             false, exact_trellis, trellis_nax);
    return detail::engram_merge(h, kv, weights.get(p + ".q_weight"), weights.get(p + ".k_weight"),
                                input.token_mask, cfg.hc_mult, cfg.hidden_size, cfg.norm_eps);
}

}  // namespace vf::dsv41
