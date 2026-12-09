#pragma once

// Inkling-2 MoE operators and Metal kernels:
// - FP32 sigmoid top-8 router with bias-for-selection-only and route_scale = 8.0
// - NVFP4 gather_qmm(..., global_scale=nullopt) NAX fast path + epilogue alpha scaling
// - MXFP8 gather_qmm(..., 32, 8, "mxfp8", nullopt)
// - Fused bfloat2 interleaved (gate, up) + w13_alpha + uncapped-g Softcapped SwiGLU kernel
// - w2_alpha fused into routing weights with zero extra memory traffic

#include "inkling2_attention.hpp"
#include "inkling2_load.hpp"
#include "metal_kernel.hpp"

#include <mlx/mlx.h>

#include <cstdint>
#include <stdexcept>
#include <utility>

namespace vf::inkling2 {

struct RouterOutput {
    Array expert_ids;  // [T, top_k] uint32
    Array weights;     // [T, top_k] float32 (unbiased sigmoid * route_scale)
};

// Deterministic FP32 sigmoid top-k router with lowest-index tie breaking.
// Bias is used only for expert selection, never for the weight value.
inline RouterOutput inkling2_route_metal(const Array& h_norm, const Array& gate_weight,
                                         const Array& gate_bias, int top_k, float route_scale,
                                         bool exact_lanes) {
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_sigmoid_topk_route", {"logits", "bias", "params", "fparams"},
        {"indices", "weights"},
        R"metal(
        const int t_len = params[0];
        const int n_exp = params[1];
        const int top_k = params[2];
        const float route_scale = fparams[0];

        const int row = int(threadgroup_position_in_grid.x);
        const int lid = int(thread_index_in_simdgroup);
        if (row >= t_len) return;

        const device float* row_logits = logits + size_t(row) * n_exp;
        threadgroup float tg_scores[256];
        threadgroup float tg_biased[256];
        threadgroup bool tg_used[256];

        for (int e = lid; e < n_exp; e += 32) {
            const float s = 1.0f / (1.0f + exp(-row_logits[e]));
            tg_scores[e] = s;
            tg_biased[e] = s + bias[e];
            tg_used[e] = false;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lid == 0) {
            float w_sum = 0.0f;
            float sel_scores[16];
            for (int k = 0; k < top_k; ++k) {
                int best_idx = -1;
                float best_val = -INFINITY;
                for (int e = 0; e < n_exp; ++e) {
                    if (tg_used[e]) continue;
                    const float v = tg_biased[e];
                    if (best_idx < 0 || v > best_val) {
                        best_val = v;
                        best_idx = e;
                    }
                }
                tg_used[best_idx] = true;
                indices[size_t(row) * top_k + k] = uint(best_idx);
                sel_scores[k] = tg_scores[best_idx];
                w_sum += sel_scores[k];
            }
            const float denom = w_sum + 1e-20f;
            for (int k = 0; k < top_k; ++k) {
                weights[size_t(row) * top_k + k] = (sel_scores[k] / denom) * route_scale;
            }
        }
        )metal",
        "", true);

    Array logits = linear_project(h_norm, gate_weight, exact_lanes, mx::float32);
    Array bias_f = gate_bias.dtype() == mx::float32 ? gate_bias : mx::astype(gate_bias, mx::float32);
    const int t_len = logits.shape(0);
    const int n_exp = logits.shape(1);
    if (n_exp > 256 || top_k > 16) {
        throw std::invalid_argument("Inkling2 router exceeds supported expert or top_k bounds");
    }
    const int32_t params_buf[] = {t_len, n_exp, top_k};
    const float fparams_buf[] = {route_scale};
    Array params(params_buf, {3}, mx::int32);
    Array fparams(fparams_buf, {1}, mx::float32);
    auto outs = kernel({logits, bias_f, params, fparams},
                       {{t_len, top_k}, {t_len, top_k}},
                       {mx::uint32, mx::float32},
                       {t_len * 32, 1, 1}, {32, 1, 1}, {}, std::nullopt, false, {});
    return {outs[0], outs[1]};
}

// Fused interleaved (gate, up) bfloat2 reader + per-expert w13_alpha scaling +
// Softcapped SwiGLU: (gate_cap * tanh(g / gate_cap)) * sigmoid(g) * (up_cap * tanh(u / up_cap)).
// sigmoid(g) sees the uncapped g.
inline Array inkling2_interleaved_swiglu_metal(const Array& gate_up, const Array& expert_ids,
                                               const Array& w13_alpha, bool has_alpha,
                                               float gate_cap, float up_cap) {
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_interleaved_swiglu",
        {"gate_up", "expert_ids", "w13_alpha", "dims", "caps"},
        {"out"},
        R"metal(
        const int num_rows = dims[0];
        const int inter_dim = dims[1];
        const int has_alpha = dims[2];
        const float gate_cap = caps[0];
        const float up_cap = caps[1];

        const int col = int(thread_position_in_grid.x);
        const int row = int(thread_position_in_grid.y);
        if (col >= inter_dim || row >= num_rows) return;

        const device bfloat2* gu2 = reinterpret_cast<const device bfloat2*>(gate_up);
        const bfloat2 pair = gu2[size_t(row) * inter_dim + col];
        const float alpha = has_alpha ? w13_alpha[expert_ids[row]] : 1.0f;
        const float g = float(pair.x) * alpha;
        const float u = float(pair.y) * alpha;

        const float sig_g = 1.0f / (1.0f + exp(-g));
        const float g_scaled = clamp(g / gate_cap, -20.0f, 20.0f);
        const float u_scaled = clamp(u / up_cap, -20.0f, 20.0f);
        const float act = (gate_cap * tanh(g_scaled)) * sig_g * (up_cap * tanh(u_scaled));
        out[size_t(row) * inter_dim + col] = bfloat16_t(act);
        )metal",
        "", true);

    const int t_len = gate_up.shape(0);
    const int top_k = gate_up.shape(1);
    const int inter_dim = gate_up.shape(2) / 2;
    const int num_rows = t_len * top_k;
    Array gu_c = gate_up.flags().row_contiguous ? gate_up : mx::contiguous(gate_up);
    Array ids_flat = mx::reshape(expert_ids, {num_rows});
    Array alpha_arr = has_alpha ? w13_alpha : mx::ones({1}, mx::float32);
    const int32_t dims_buf[] = {num_rows, inter_dim, has_alpha ? 1 : 0};
    const float caps_buf[] = {gate_cap, up_cap};
    Array dims(dims_buf, {3}, mx::int32);
    Array caps(caps_buf, {2}, mx::float32);
    const int tg_x = std::min(inter_dim, 128);
    Array y = kernel({gu_c, ids_flat, alpha_arr, dims, caps},
                     {{t_len, top_k, inter_dim}}, {mx::bfloat16},
                     {inter_dim, num_rows, 1}, {tg_x, 1, 1}, {}, std::nullopt, false, {})[0];
    return y;
}

// Dispatch one quantized expert bank via mx::gather_qmm(..., global_scale=nullopt).
// Enforces x.dtype() == bfloat16 (never float16) to avoid unscaled NVFP4 overflow.
inline Array inkling2_gather_qmm_bank(const Array& x, const ExpertBank& bank,
                                      const std::optional<Array>& lhs_indices,
                                      const Array& rhs_indices, bool sorted_indices) {
    if (x.dtype() != mx::bfloat16) {
        throw std::invalid_argument("Inkling2 MoE requires bfloat16 activations");
    }
    if (bank.format == ExpertQuantFormat::nvfp4) {
        return mx::gather_qmm(
            x, bank.weight_u32, bank.scales_u8, std::nullopt,
            lhs_indices, rhs_indices, true, 16, 4, "nvfp4",
            std::nullopt, sorted_indices);
    }
    if (bank.format == ExpertQuantFormat::mxfp8) {
        return mx::gather_qmm(
            x, bank.weight_u32, bank.scales_u8, std::nullopt,
            lhs_indices, rhs_indices, true, 32, 8, "mxfp8",
            std::nullopt, sorted_indices);
    }
    throw std::invalid_argument("uninitialized Inkling2 expert bank");
}

inline Array inkling2_gather_qmm_bank(const Array& x, const ExpertBank& bank,
                                      const Array& rhs_indices, bool sorted_indices) {
    return inkling2_gather_qmm_bank(x, bank, std::nullopt, rhs_indices, sorted_indices);
}

// Complete Inkling-2 MoE layer forward (without mlp_sconv, applied by caller per lane).
inline Array inkling2_moe_forward(const Array& h_mlp_norm, const Inkling2MoeWeights& moe,
                                  const Inkling2Config& cfg, bool exact_lanes) {
    if (h_mlp_norm.dtype() != mx::bfloat16) {
        throw std::invalid_argument("Inkling2 MoE input must be bfloat16");
    }
    const int t_len = h_mlp_norm.shape(0);
    const int d_model = cfg.hidden_size;
    const int top_k = cfg.num_experts_per_tok;

    RouterOutput route = inkling2_route_metal(
        h_mlp_norm, moe.gate_weight, moe.gate_bias, top_k, cfg.route_scale, exact_lanes);

    // Decode and verify (rows <= 8) fix sorted_indices = false for 0-ULP batch parity.
    // Larger non-exact prefill batches sort expert assignments so gather_qmm(..., sorted_indices=true)
    // meets its sorted-rhs contract and unlocks NAX staged kernels.
    const bool use_sorted = (t_len > 16) || (!exact_lanes && t_len > 8);
    const bool w13_has_alpha = (moe.w13.format == ExpertQuantFormat::nvfp4);
    Array y2(0.0f);

    if (use_sorted) {
        const int n_routes = t_len * top_k;
        Array ids_flat = mx::reshape(route.expert_ids, {n_routes});
        Array order = mx::argsort(ids_flat);
        Array inv_order = mx::argsort(order);
        Array sorted_rhs = mx::take(ids_flat, order, 0);
        Array lhs_w13 = mx::floor_divide(order, Array(static_cast<uint32_t>(top_k), mx::uint32));

        // w13: [T, 1, D] gathered by lhs_w13 [N] against sorted_rhs [N] -> [N, 1, 2I].
        Array x_in = mx::reshape(h_mlp_norm, {t_len, 1, d_model});
        Array gate_up_sorted = inkling2_gather_qmm_bank(
            x_in, moe.w13, lhs_w13, sorted_rhs, true);

        Array sorted_rhs_2d = mx::reshape(sorted_rhs, {n_routes, 1});
        Array act_sorted = inkling2_interleaved_swiglu_metal(
            gate_up_sorted, sorted_rhs_2d, moe.w13.alpha, w13_has_alpha,
            cfg.mlp_gate_softcap, cfg.mlp_up_softcap);

        // w2 stays in expert-sorted order: [N, 1, I] x [E, D, I] -> [N, 1, D], then unsort once.
        Array y2_sorted = inkling2_gather_qmm_bank(
            act_sorted, moe.w2, std::nullopt, sorted_rhs, true);
        Array y2_unsorted = mx::take(mx::squeeze(y2_sorted, 1), inv_order, 0);
        y2 = mx::reshape(y2_unsorted, {t_len, top_k, d_model});
    } else {
        // w13: [T, 1, 1, D] x [E, 2I, D] -> [T, K, 1, 2I] -> [T, K, 2I].
        Array x_in = mx::reshape(h_mlp_norm, {t_len, 1, 1, d_model});
        Array gate_up_4d = inkling2_gather_qmm_bank(
            x_in, moe.w13, std::nullopt, route.expert_ids, false);
        Array gate_up = mx::squeeze(gate_up_4d, 2);

        Array act = inkling2_interleaved_swiglu_metal(
            gate_up, route.expert_ids, moe.w13.alpha, w13_has_alpha,
            cfg.mlp_gate_softcap, cfg.mlp_up_softcap);

        // w2: [T, K, 1, I] x [E, D, I] -> [T, K, 1, D] -> [T, K, D].
        Array act_in = mx::expand_dims(act, 2);
        Array y2_4d = inkling2_gather_qmm_bank(
            act_in, moe.w2, std::nullopt, route.expert_ids, false);
        y2 = mx::squeeze(y2_4d, 2);
    }

    // Fuse w2_alpha directly into routing weights (zero extra memory traffic).
    Array eff_weights = route.weights;
    if (moe.w2.format == ExpertQuantFormat::nvfp4) {
        eff_weights = eff_weights * mx::take(moe.w2.alpha, route.expert_ids, 0);
    }
    Array weighted = mx::astype(y2, mx::float32) * mx::expand_dims(eff_weights, -1);
    return mx::astype(mx::sum(weighted, 1), mx::bfloat16);
}

}  // namespace vf::inkling2
