#pragma once

// Inkling-2 MoE operators and Metal kernels:
// - FP32 sigmoid top-8 router with bias-for-selection-only and route_scale = 8.0
// - NVFP4 gather_qmm(..., global_scale=nullopt) NAX fast path + epilogue alpha scaling
// - MXFP8 gather_qmm(..., 32, 8, "mxfp8", nullopt)
// - Fused bfloat2 interleaved (gate, up) + w13_alpha + uncapped-g Softcapped SwiGLU kernel
// - w2_alpha fused into routing weights with zero extra memory traffic

#include "dsv41_moe_fused.hpp"
#include "inkling2_fused.hpp"
#include "inkling2_load.hpp"
#include "metal_kernel.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vf::inkling2 {

struct RouterOutput {
    Array expert_ids;  // [T, top_k] uint32
    Array weights;     // [T, top_k] float32 (unbiased sigmoid * route_scale)
};

// VESPERFORGE_INKLING2_FAST_ROUTE=0 forces the stock single-lane router kernel.
inline bool inkling2_fast_route_enabled() noexcept {
    const char* env = std::getenv("VESPERFORGE_INKLING2_FAST_ROUTE");
    return !(env && env[0] == '0' && env[1] == '\0');
}

inline std::atomic<uint64_t> inkling2_fast_route_calls{0};

// Deterministic FP32 sigmoid top-k router with lowest-index tie breaking.
// Bias is used only for expert selection, never for the weight value.
inline RouterOutput inkling2_route_metal(const Array& h_norm, const Array& gate_weight,
                                         const Array& gate_bias, int top_k, float route_scale,
                                         bool exact_lanes) {
    const int t_len = h_norm.shape(0);
    const int n_exp = gate_weight.shape(0);
    if (n_exp > 256 || top_k > 16) {
        throw std::invalid_argument("Inkling2 router exceeds supported expert or top_k bounds");
    }
    if (t_len == 0 || top_k == 0) {
        return {mx::zeros({t_len, top_k}, mx::uint32), mx::zeros({t_len, top_k}, mx::float32)};
    }

    Array logits = linear_project(h_norm, gate_weight, exact_lanes, mx::float32);
    if (mx::default_device() != mx::Device::gpu) {
        Array scores = mx::sigmoid(logits);
        Array bias_f = gate_bias.dtype() == mx::float32 ? gate_bias : mx::astype(gate_bias, mx::float32);
        Array biased = scores + bias_f;
        Array scores_c = mx::contiguous(scores);
        Array biased_c = mx::contiguous(biased);
        mx::eval({scores_c, biased_c});
        const float* s_ptr = scores_c.data<float>();
        const float* b_ptr = biased_c.data<float>();
        std::vector<uint32_t> out_ids(static_cast<size_t>(t_len) * static_cast<size_t>(top_k));
        std::vector<float> out_w(static_cast<size_t>(t_len) * static_cast<size_t>(top_k));
        std::vector<bool> used(static_cast<size_t>(n_exp));
        std::vector<float> sel_scores(static_cast<size_t>(top_k));
        for (int row = 0; row < t_len; ++row) {
            std::fill(used.begin(), used.end(), false);
            float w_sum = 0.0f;
            const float* rs = s_ptr + static_cast<size_t>(row) * static_cast<size_t>(n_exp);
            const float* rb = b_ptr + static_cast<size_t>(row) * static_cast<size_t>(n_exp);
            for (int k = 0; k < top_k; ++k) {
                int best_idx = -1;
                float best_val = -std::numeric_limits<float>::infinity();
                for (int e = 0; e < n_exp; ++e) {
                    if (used[static_cast<size_t>(e)]) continue;
                    const float v = rb[e];
                    if (std::isnan(v)) continue;
                    if (best_idx < 0 || v > best_val) {
                        best_val = v;
                        best_idx = e;
                    }
                }
                if (best_idx < 0) {
                    for (int e = 0; e < n_exp; ++e) {
                        if (!used[static_cast<size_t>(e)]) {
                            best_idx = e;
                            break;
                        }
                    }
                }
                used[static_cast<size_t>(best_idx)] = true;
                out_ids[static_cast<size_t>(row) * static_cast<size_t>(top_k) + static_cast<size_t>(k)] =
                    static_cast<uint32_t>(best_idx);
                sel_scores[static_cast<size_t>(k)] = rs[best_idx];
                w_sum += sel_scores[static_cast<size_t>(k)];
            }
            const float denom = w_sum + 1e-20f;
            for (int k = 0; k < top_k; ++k) {
                out_w[static_cast<size_t>(row) * static_cast<size_t>(top_k) + static_cast<size_t>(k)] =
                    (sel_scores[static_cast<size_t>(k)] / denom) * route_scale;
            }
        }
        return {Array(out_ids.data(), {t_len, top_k}, mx::uint32),
                Array(out_w.data(), {t_len, top_k}, mx::float32)};
    }

    const int32_t params_buf[] = {t_len, n_exp, top_k};
    const float fparams_buf[] = {route_scale};
    Array params(params_buf, {3}, mx::int32);
    Array fparams(fparams_buf, {1}, mx::float32);

    if (!inkling2_fast_route_enabled()) {
        static const auto stock_kernel = vf::metal_kernel(
            "vf_inkling2_sigmoid_topk_route_stock", {"logits", "bias", "params", "fparams"},
            {"indices", "weights"},
            R"metal(
            #pragma clang fp contract(off)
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

        Array bias_f = gate_bias.dtype() == mx::float32 ? gate_bias : mx::astype(gate_bias, mx::float32);
        auto outs = stock_kernel({logits, bias_f, params, fparams},
                                 {{t_len, top_k}, {t_len, top_k}},
                                 {mx::uint32, mx::float32},
                                 {t_len * 32, 1, 1}, {32, 1, 1}, {}, std::nullopt, false, {});
        return {outs[0], outs[1]};
    }

    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_sigmoid_topk_route", {"logits", "bias", "params", "fparams"},
        {"indices", "weights"},
        R"metal(
        #pragma clang fp contract(off)
        const uint t_len = uint(params[0]);
        const uint n_exp = uint(params[1]);
        const uint top_k = uint(params[2]);
        const float route_scale = fparams[0];

        const uint row = threadgroup_position_in_grid.y;
        const uint lid = thread_index_in_simdgroup;
        if (row >= t_len) return;

        const device float* row_logits = logits + size_t(row) * size_t(n_exp);
        float reg_score[8];
        float reg_biased[8];
        uint used_mask = 0u;

        for (uint j = 0u; j < 8u; ++j) {
            const uint e = lid + j * 32u;
            if (e < n_exp) {
                const float s = 1.0f / (1.0f + exp(-row_logits[e]));
                reg_score[j] = s;
                reg_biased[j] = s + float(bias[e]);
            } else {
                reg_score[j] = 0.0f;
                reg_biased[j] = -INFINITY;
                used_mask |= (1u << j);
            }
        }

        float w_sum = 0.0f;
        uint my_idx = 0u;
        float my_score = 0.0f;

        for (uint k = 0u; k < top_k; ++k) {
            bool has_valid = false;
            float local_val = -INFINITY;
            uint local_idx = 0xFFFFFFFFu;
            for (uint j = 0u; j < 8u; ++j) {
                if ((used_mask & (1u << j)) != 0u) continue;
                const float v = reg_biased[j];
                if (!isnan(v)) {
                    if (!has_valid || v > local_val) {
                        has_valid = true;
                        local_val = v;
                        local_idx = lid + j * 32u;
                    }
                }
            }
            const float global_max = simd_max(local_val);
            const uint cand_idx = (has_valid && local_val == global_max) ? local_idx : 0xFFFFFFFFu;
            uint best_idx = simd_min(cand_idx);
            if (best_idx == 0xFFFFFFFFu) {
                uint first_unused = 0xFFFFFFFFu;
                for (uint j = 0u; j < 8u; ++j) {
                    if ((used_mask & (1u << j)) == 0u) {
                        first_unused = lid + j * 32u;
                        break;
                    }
                }
                best_idx = simd_min(first_unused);
            }

            const uint win_lane = best_idx & 31u;
            const uint win_j = best_idx >> 5u;
            float win_score = 0.0f;
            if (lid == win_lane) {
                used_mask |= (1u << win_j);
                win_score = reg_score[win_j];
            }
            const float s_k = simd_shuffle(win_score, ushort(win_lane));
            w_sum += s_k;
            if (lid == k) {
                my_idx = best_idx;
                my_score = s_k;
            }
        }

        const float denom = w_sum + 1e-20f;
        if (lid < top_k) {
            indices[size_t(row) * size_t(top_k) + size_t(lid)] = my_idx;
            weights[size_t(row) * size_t(top_k) + size_t(lid)] = (my_score / denom) * route_scale;
        }
        )metal",
        "", true);

    Array bias_in = (gate_bias.dtype() == mx::float32 || gate_bias.dtype() == mx::bfloat16)
        ? gate_bias
        : mx::astype(gate_bias, mx::float32);
    inkling2_fast_route_calls.fetch_add(1, std::memory_order_relaxed);
    auto outs = kernel({logits, bias_in, params, fparams},
                       {{t_len, top_k}, {t_len, top_k}},
                       {mx::uint32, mx::float32},
                       {32, t_len, 1}, {32, 1, 1}, {}, std::nullopt, false, {});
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

inline thread_local uint64_t reduce_expert_routes_vec_calls = 0;

// Invert an expert sort permutation: inverse[order[i]] = i.
inline Array inkling2_invert_expert_order(const Array& order) {
    const int count = order.shape(0);
    if (count == 0) {
        return mx::zeros({0}, mx::uint32);
    }
    if (mx::default_device() != mx::Device::gpu) {
        return mx::astype(mx::argsort(order), mx::uint32);
    }
    static const auto invert = vf::metal_kernel(
        "vf_inkling2_invert_expert_order", {"order", "count"}, {"inverse"},
        R"metal(
        const uint i = thread_position_in_grid.x;
        if (i < count[0]) inverse[order[i]] = i;
        )metal", "", true);
    Array n(&count, {1}, mx::int32);
    return invert({order, n}, {{count}}, {mx::uint32}, {count, 1, 1}, {std::min(count, 256), 1, 1},
                  {}, std::nullopt, false, {})[0];
}

// Gather and reduce expert-sorted outputs back into token order using a precomputed inverse map.
inline Array inkling2_reduce_sorted_routes_with_inverse(const Array& sorted, const Array& inverse,
                                                        const Array& weights, const Array& experts,
                                                        const std::optional<Array>& alpha) {
    const int rows = weights.shape(0), top_k = weights.shape(1), d = sorted.shape(2);
    if (rows == 0 || d == 0 || top_k == 0) {
        return mx::zeros({rows, d}, mx::bfloat16);
    }
    static const auto reduce = vf::metal_kernel(
        "vf_inkling2_reduce_expert_routes", {"sorted", "inverse", "weights", "experts", "alpha", "dims"},
        {"out"}, R"metal(
        #pragma clang fp contract(off)
        const size_t row = size_t(thread_position_in_grid.y);
        const size_t d = size_t(dims[0]);
        const uint top_k = uint(dims[1]);
        const size_t rows = size_t(dims[2]);
        if (row >= rows) return;
        if constexpr (VECTOR) {
            const size_t col = size_t(thread_position_in_grid.x) * 4u;
            if (col >= d) return;
            if (col + 4u <= d) {
                float4 sum = float4(0.0f);
                for (uint k = 0u; k < top_k; ++k) {
                    const size_t i = row * size_t(top_k) + size_t(k);
                    const float w = USE_ALPHA ? weights[i] * alpha[experts[i]] : weights[i];
                    const float4 value = vf_ink2_read_bf16x4(sorted + size_t(inverse[i]) * d + col);
                    sum += value * w;
                }
                *(device packed_bfloat4*)(out + row * d + col) = packed_bfloat4(
                    bfloat16_t(sum.x), bfloat16_t(sum.y), bfloat16_t(sum.z), bfloat16_t(sum.w));
            } else {
                for (size_t c = col; c < d; ++c) {
                    float sum = 0.0f;
                    for (uint k = 0u; k < top_k; ++k) {
                        const size_t i = row * size_t(top_k) + size_t(k);
                        const float w = USE_ALPHA ? weights[i] * alpha[experts[i]] : weights[i];
                        const float value = float(sorted[size_t(inverse[i]) * d + c]);
                        sum += value * w;
                    }
                    out[row * d + c] = bfloat16_t(sum);
                }
            }
        } else {
            const size_t col = size_t(thread_position_in_grid.x);
            if (col >= d) return;
            float sum = 0.0f;
            for (uint k = 0u; k < top_k; ++k) {
                const size_t i = row * size_t(top_k) + size_t(k);
                const float w = USE_ALPHA ? weights[i] * alpha[experts[i]] : weights[i];
                const float value = float(sorted[size_t(inverse[i]) * d + col]);
                sum += value * w;
            }
            out[row * d + col] = bfloat16_t(sum);
        }
        )metal",
        R"metal(
        inline float4 vf_ink2_read_bf16x4(const device bfloat16_t* p) {
            return float4(*(const device packed_bfloat4*)p);
        }
        inline float4 vf_ink2_read_bf16x4(const constant bfloat16_t* p) {
            return float4(*(const constant packed_bfloat4*)p);
        }
        )metal",
        true);
    const int32_t dims_data[] = {d, top_k, rows};
    Array dims(dims_data, {3}, mx::int32);
    const bool vec = (d >= 8 && sorted.size() >= 8);
    const int grid_x = vec ? ((d - 1) / 4 + 1) : d;
    if (vec) ++reduce_expert_routes_vec_calls;
    return reduce({sorted, inverse, weights, experts, alpha ? *alpha : weights, dims},
                  {{rows, d}}, {mx::bfloat16}, {grid_x, rows, 1}, {std::min(grid_x, 128), 1, 1},
                  {{"USE_ALPHA", alpha.has_value()}, {"VECTOR", vec}}, std::nullopt, false, {})[0];
}

// Invert the expert permutation in linear time, then gather and reduce in route order.
inline Array inkling2_reduce_sorted_routes(const Array& sorted, const Array& order,
                                           const Array& weights, const Array& experts,
                                           const std::optional<Array>& alpha) {
    const int rows = weights.shape(0), top_k = weights.shape(1), d = sorted.shape(2);
    if (rows == 0 || d == 0 || top_k == 0) {
        return mx::zeros({rows, d}, mx::bfloat16);
    }
    Array inverse = inkling2_invert_expert_order(order);
    return inkling2_reduce_sorted_routes_with_inverse(sorted, inverse, weights, experts, alpha);
}

struct SortedRoutes {
    Array sorted_rhs;  // [n_routes] uint32
    Array lhs_w13;     // [n_routes] uint32
    Array inverse;     // [n_routes] uint32
};

// VESPERFORGE_INKLING2_FAST_ROUTE_SORT=0 forces the stock argsort + take + floor_divide + invert chain.
inline bool inkling2_fast_route_sort_enabled() noexcept {
    const char* env = std::getenv("VESPERFORGE_INKLING2_FAST_ROUTE_SORT");
    return !(env && env[0] == '0' && env[1] == '\0');
}

inline std::atomic<uint64_t> inkling2_fast_route_sort_calls{0};

inline SortedRoutes inkling2_sort_routes_stock(const Array& ids_flat, int top_k) {
    const int n_routes = ids_flat.shape(0);
    if (n_routes == 0) {
        Array empty = mx::zeros({0}, mx::uint32);
        return {empty, empty, empty};
    }
    Array order = mx::argsort(ids_flat);
    Array sorted_rhs = mx::take(ids_flat, order, 0);
    Array lhs_w13 = mx::floor_divide(order, Array(static_cast<uint32_t>(top_k), mx::uint32));
    Array inverse = inkling2_invert_expert_order(order);
    return {std::move(sorted_rhs), std::move(lhs_w13), std::move(inverse)};
}

// Single-pass deterministic stable counting sort for MoE route tables.
// Produces {sorted_rhs, lhs_w13, inverse} bit-identical to argsort + take + floor_divide + invert
// for num_experts <= 512 and n_routes <= 65536 (TG SRAM <= 8.2 KiB <= 10 KiB).
// Falls back to stock when disabled, on CPU, on empty/small (t_len <= 16) or oversized inputs,
// or when an untrusted input contains eid >= num_experts.
inline SortedRoutes inkling2_sort_routes_metal(const Array& ids_flat, int num_experts, int top_k,
                                               bool trusted_bounds = false) {
    if (ids_flat.ndim() != 1 || ids_flat.dtype() != mx::uint32 || top_k <= 0) {
        return inkling2_sort_routes_stock(ids_flat, std::max(top_k, 1));
    }
    const int n_routes = ids_flat.shape(0);
    if (n_routes == 0) {
        Array empty = mx::zeros({0}, mx::uint32);
        return {empty, empty, empty};
    }
    if (!inkling2_fast_route_sort_enabled() || mx::default_device() != mx::Device::gpu ||
        num_experts <= 0 || num_experts > 512 || n_routes > 65536 ||
        (n_routes % top_k) != 0 || (n_routes / top_k) <= 16) {
        return inkling2_sort_routes_stock(ids_flat, top_k);
    }

    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_moe_sort_routes", {"ids_flat", "params"},
        {"sorted_rhs", "lhs_w13", "inverse", "bad_flag"},
        R"metal(
        const uint n_routes = params[0];
        const uint num_experts = params[1];
        const uint top_k = params[2];

        const uint lid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;

        threadgroup atomic_uint counts[512];
        threadgroup uint offsets[512];
        threadgroup uchar sg_counts[8][512];
        threadgroup uint simd_totals[8];
        threadgroup atomic_uint bad_tg;

        if (lid == 0u) {
            atomic_store_explicit(&bad_tg, 0u, memory_order_relaxed);
        }
        for (uint ex = lid; ex < num_experts; ex += 256u) {
            atomic_store_explicit(&counts[ex], 0u, memory_order_relaxed);
            for (uint s = 0u; s < 8u; ++s) {
                sg_counts[s][ex] = 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = lid; i < n_routes; i += 256u) {
            const uint e = ids_flat[i];
            if (e < num_experts) {
                atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
            } else {
                atomic_store_explicit(&bad_tg, 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint is_bad = atomic_load_explicit(&bad_tg, memory_order_relaxed);
        if (lid == 0u) {
            bad_flag[0] = is_bad;
        }
        if (is_bad != 0u) {
            return;
        }

        const uint e0 = lid * 2u;
        const uint e1 = e0 + 1u;
        const uint c0 = (e0 < num_experts) ? atomic_load_explicit(&counts[e0], memory_order_relaxed) : 0u;
        const uint c1 = (e1 < num_experts) ? atomic_load_explicit(&counts[e1], memory_order_relaxed) : 0u;
        const uint pair_sum = c0 + c1;
        uint prefix = simd_prefix_exclusive_sum(pair_sum);
        if (lane == 31u) {
            simd_totals[sg] = prefix + pair_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 0u; s < sg; ++s) {
            prefix += simd_totals[s];
        }
        if (e0 < num_experts) offsets[e0] = prefix;
        if (e1 < num_experts) offsets[e1] = prefix + c0;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint base = 0u; base < n_routes; base += 256u) {
            const uint i = base + lid;
            const bool valid = (i < n_routes);
            const uint e = valid ? ids_flat[i] : 0xFFFFFFFFu;

            uint intra_rank = 0u;
            uint intra_total = 0u;
            for (uint l = 0u; l < 32u; ++l) {
                const uint other = simd_shuffle(e, ushort(l));
                const uint eq = uint(other == e);
                intra_total += eq;
                intra_rank += (l < lane) ? eq : 0u;
            }
            if (valid && intra_rank == 0u) {
                sg_counts[sg][e] = uchar(intra_total);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (valid) {
                uint prior_sgs = 0u;
                for (uint s = 0u; s < sg; ++s) {
                    prior_sgs += uint(sg_counts[s][e]);
                }
                const uint pos = offsets[e] + prior_sgs + intra_rank;
                sorted_rhs[pos] = e;
                lhs_w13[pos] = (top_k == 8u) ? (i >> 3u) : (i / top_k);
                inverse[i] = pos;
            }

            if (base + 256u < n_routes) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint ex = lid; ex < num_experts; ex += 256u) {
                    uint tile_sum = 0u;
                    for (uint s = 0u; s < 8u; ++s) {
                        tile_sum += uint(sg_counts[s][ex]);
                        sg_counts[s][ex] = 0u;
                    }
                    offsets[ex] += tile_sum;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        )metal",
        "", true);

    const uint32_t params_buf[] = {
        static_cast<uint32_t>(n_routes),
        static_cast<uint32_t>(num_experts),
        static_cast<uint32_t>(top_k),
    };
    Array params(params_buf, {3}, mx::uint32);
    auto outs = kernel(
        {ids_flat, params},
        {{n_routes}, {n_routes}, {n_routes}, {1}},
        {mx::uint32, mx::uint32, mx::uint32, mx::uint32},
        {256, 1, 1}, {256, 1, 1},
        {}, std::nullopt, false, {});
    if (!trusted_bounds) {
        Array bad_out = outs[3];
        mx::eval(bad_out);
        if (bad_out.item<uint32_t>() != 0u) {
            return inkling2_sort_routes_stock(ids_flat, top_k);
        }
    }
    inkling2_fast_route_sort_calls.fetch_add(1, std::memory_order_relaxed);
    return {std::move(outs[0]), std::move(outs[1]), std::move(outs[2])};
}

inline bool inkling2_moe_wsum_decode_enabled() noexcept {
    const char* env = std::getenv("VESPERFORGE_INKLING2_MOE_WSUM_DECODE");
    return !(env && env[0] == '0' && env[1] == '\0');
}

inline std::atomic<uint64_t> inkling2_moe_wsum_decode_calls{0};

// Single-pass decode MoE weighted reduction matching stock FP32 scaling,
// sequential K-axis summation, and BF16 conversion at 0 ULP.
inline Array inkling2_moe_wsum_decode_metal(const Array& y2,
                                            const Array& weights,
                                            const Array& expert_ids,
                                            const std::optional<Array>& w2_alpha) {
    auto stock_fallback = [&]() -> Array {
        Array eff_weights = weights;
        if (w2_alpha.has_value()) {
            eff_weights = eff_weights * mx::take(*w2_alpha, expert_ids, 0);
        }
        Array weighted = mx::astype(y2, mx::float32) * mx::expand_dims(eff_weights, -1);
        return mx::astype(mx::sum(weighted, 1), mx::bfloat16);
    };

    if (!inkling2_moe_wsum_decode_enabled() || mx::default_device() != mx::Device::gpu) {
        return stock_fallback();
    }
    if (y2.ndim() != 3 || weights.ndim() != 2 || expert_ids.ndim() != 2 ||
        y2.dtype() != mx::bfloat16 || weights.dtype() != mx::float32 ||
        expert_ids.dtype() != mx::uint32) {
        return stock_fallback();
    }
    const int rows = y2.shape(0);
    const int top_k = y2.shape(1);
    const int d = y2.shape(2);
    if (rows < 1 || top_k < 2 || top_k > 8 || d < 1 ||
        weights.shape(0) != rows || weights.shape(1) != top_k ||
        expert_ids.shape(0) != rows || expert_ids.shape(1) != top_k) {
        return stock_fallback();
    }
    if (w2_alpha.has_value() &&
        (w2_alpha->ndim() != 1 || w2_alpha->dtype() != mx::float32 || w2_alpha->shape(0) < 1)) {
        return stock_fallback();
    }

    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_moe_wsum_decode",
        {"y2", "weights", "expert_ids", "alpha", "dims"},
        {"out"},
        R"metal(
        #pragma clang fp contract(off)
        const uint col = thread_position_in_grid.x;
        const uint row = thread_position_in_grid.y;
        const uint rows = uint(dims[0]);
        const uint top_k = uint(dims[1]);
        const uint d = uint(dims[2]);
        const uint n_experts = uint(dims[3]);
        if (row >= rows || col >= d) return;

        const size_t w_base = size_t(row) * size_t(top_k);
        const size_t y_row = size_t(row) * size_t(top_k) * size_t(d) + size_t(col);
        float acc = 0.0f;
        for (uint k = 0; k < top_k; ++k) {
            float w = weights[w_base + size_t(k)];
            if constexpr (USE_ALPHA) {
                const uint eid = expert_ids[w_base + size_t(k)];
                const float a = (eid < n_experts) ? alpha[size_t(eid)] : 0.0f;
                w = w * a;
            }
            const float v = float(y2[y_row + size_t(k) * size_t(d)]);
            acc = (v * w) + acc;
        }
        out[size_t(row) * size_t(d) + size_t(col)] = bfloat16_t(acc);
        )metal",
        "", true);

    const int n_experts = w2_alpha.has_value() ? w2_alpha->shape(0) : 0;
    const int32_t dims_data[] = {rows, top_k, d, n_experts};
    Array dims(dims_data, {4}, mx::int32);
    inkling2_moe_wsum_decode_calls.fetch_add(1, std::memory_order_relaxed);
    return kernel(
        {y2, weights, expert_ids, w2_alpha ? *w2_alpha : weights, dims},
        {{rows, d}}, {mx::bfloat16},
        {d, rows, 1}, {std::min(d, 128), 1, 1},
        {{"USE_ALPHA", w2_alpha.has_value()}}, std::nullopt, false, {})[0];
}

// Decode uses the same 8-value lanes and 256-value blocks as MLX gather_qmv.
// Share each packed weight load across two hits without combining their reductions.
inline Array inkling2_nvfp4_union_projection(
    const Array& x, const ExpertBank& bank,
    const dsv41::moe_fused::CompactRouteTable& routes, int rows, bool w13,
    float gate_cap = 1.0f, float up_cap = 1.0f) {
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_nvfp4_union", {"x", "w", "s", "alpha", "meta", "hits", "caps"}, {"out"},
        R"metal(
        const uint lane = thread_index_in_simdgroup;
        const uint col = thread_position_in_grid.x / 32;
        const uint slot = thread_position_in_grid.z;
        const uint count = meta[3 * slot];
        if (!count) return;
        const uint expert = meta[3 * slot + 1];
        const uint offset = meta[3 * slot + 2];
        const uint r0 = expert * N + 2 * col;
        const float a = W13 ? alpha[expert] : 1.0f;
        for (uint h = 0; h < count; h += 2) {
            const uint route[2] = {hits[offset + h], hits[offset + min(h + 1, count - 1)]};
            float acc[2][2] = {};
            for (uint k = lane * 8; k < K; k += 256) {
                float xv[2][8];
                #pragma unroll
                for (uint j = 0; j < 2; ++j) {
                    const uint row = W13 ? route[j] / 8 : route[j];
                    #pragma unroll
                    for (uint i = 0; i < 8; ++i) xv[j][i] = float(x[row * K + k + i]);
                }
                #pragma unroll
                for (uint r = 0; r < 2; ++r) {
                    const uint wr = r0 + r;
                    const uint packed = w[wr * (K / 8) + k / 8];
                    const float scale = inkling2_e4m3(s[wr * (K / 16) + k / 16]);
                    float q[8];
                    #pragma unroll
                    for (uint i = 0; i < 8; ++i)
                        q[i] = dsv41_decode_fp4_e2m1(uchar(packed >> (4 * i)));
                    #pragma unroll
                    for (uint j = 0; j < 2; ++j) {
                        const float dot0 = xv[j][0] * q[0] + xv[j][1] * q[1] +
                                           xv[j][2] * q[2] + xv[j][3] * q[3];
                        const float dot1 = xv[j][4] * q[4] + xv[j][5] * q[5] +
                                           xv[j][6] * q[6] + xv[j][7] * q[7];
                        // Match the separate scale multiply and lane accumulation in MLX.
                        {
                            #pragma clang fp contract(off)
                            acc[j][r] += scale * (dot0 + dot1);
                        }
                    }
                }
            }
            #pragma unroll
            for (uint j = 0; j < 2; ++j) {
                const bfloat left = bfloat(simd_sum(acc[j][0]));
                const bfloat right = bfloat(simd_sum(acc[j][1]));
                if (lane == 0 && h + j < count) {
                    if constexpr (W13) {
                        const float g = float(left) * a;
                        const float u = float(right) * a;
                        const float sig = 1.0f / (1.0f + exp(-g));
                        const float gc = caps[0];
                        const float uc = caps[1];
                        out[route[j] * (N / 2) + col] = bfloat(
                            (gc * tanh(clamp(g / gc, -20.0f, 20.0f))) * sig *
                            (uc * tanh(clamp(u / uc, -20.0f, 20.0f))));
                    } else {
                        out[route[j] * N + col * 2] = left;
                        out[route[j] * N + col * 2 + 1] = right;
                    }
                }
            }
        }
        )metal",
        std::string(dsv41::moe_fused::kMoeQuantHeader) + R"metal(
        inline float inkling2_e4m3(uchar bits) {
            const uint magnitude = bits & 127;
            const uint sign = uint(bits & 128) << 8;
            const uint half_bits = magnitude == 127 ? 0x7f80u : magnitude << 7;
            return float(as_type<half>(ushort(sign | half_bits)) * 256.0h);
        }
        )metal");
    const float caps[] = {gate_cap, up_cap};
    return kernel({x, bank.weight_u32, bank.scales_u8, bank.alpha, routes.meta, routes.hits,
                   Array(caps, {2}, mx::float32)},
                  {{rows, 8, w13 ? bank.out_dim / 2 : bank.out_dim}}, {mx::bfloat16},
                  {bank.out_dim * 16, 1, routes.meta.shape(0)}, {128, 1, 1},
                  {{"K", bank.in_dim}, {"N", bank.out_dim}, {"W13", w13}},
                  std::nullopt, false, {})[0];
}

// Below the sorted matrix threshold, only replace sorted QMV at widths that win
// with both uniform and skewed expert routes.
inline bool inkling2_union_sorted_qmv_width(int rows) {
    return rows == 24 || rows == 28 || rows == 32 || rows == 40 ||
           rows == 48 || rows == 56 || rows == 63;
}

// VESPERFORGE_INKLING2_NVFP4_DECODE_UNION=0 uses stock gathered projections.
inline bool inkling2_nvfp4_decode_union_eligible(const Inkling2MoeWeights& moe,
                                                  int rows, int top_k, bool use_sorted = false) {
    const char* env = std::getenv("VESPERFORGE_INKLING2_NVFP4_DECODE_UNION");
    return !(env && env[0] == '0' && env[1] == '\0') &&
           mx::default_device() == mx::Device::gpu &&
           (use_sorted
                ? rows == 10 || rows == 20 || inkling2_union_sorted_qmv_width(rows)
                : rows == 1 || rows == 2 || rows == 5 || rows == 8 || (rows >= 10 && rows <= 16)) &&
           top_k == 8 &&
           moe.w13.format == ExpertQuantFormat::nvfp4 &&
           moe.w2.format == ExpertQuantFormat::nvfp4 &&
           moe.w13.num_experts == 128 && moe.w2.num_experts == 128 &&
           moe.w13.in_dim == 2304 && moe.w13.out_dim == 2304 &&
           moe.w2.in_dim == 1152 && moe.w2.out_dim == 2304;
}

inline Array inkling2_nvfp4_decode_union(const Array& x, const Inkling2MoeWeights& moe,
                                        const Inkling2Config& cfg, const RouterOutput& route) {
    const auto table = dsv41::moe_fused::expert_union_compact(mx::reshape(route.expert_ids, {-1}), 128);
    const int rows = x.shape(0);
    auto act = inkling2_nvfp4_union_projection(x, moe.w13, table, rows, true,
                                              cfg.mlp_gate_softcap, cfg.mlp_up_softcap);
    return inkling2_nvfp4_union_projection(act, moe.w2, table, rows, false);
}

// MLX uses eight values per lane for aligned gather_qmv_fast and four for
// gather_qmv. Keep their separate reductions for the two projections.
inline Array inkling2_mxfp8_union_projection(
    const Array& x, const ExpertBank& bank,
    const dsv41::moe_fused::CompactRouteTable& routes, int rows, bool w13,
    float gate_cap = 1.0f, float up_cap = 1.0f) {
    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_mxfp8_union", {"x", "w", "s", "meta", "hits", "caps"}, {"out"},
        R"metal(
        constexpr uint V = W13 ? 8 : 4;
        const uint lane = thread_index_in_simdgroup;
        const uint col = thread_position_in_grid.x / 32;
        const uint slot = thread_position_in_grid.z;
        const uint count = meta[3 * slot];
        if (!count) return;
        const uint expert = meta[3 * slot + 1];
        const uint offset = meta[3 * slot + 2];
        const uint r0 = expert * N + 2 * col;
        for (uint h = 0; h < count; h += 2) {
            const uint route[2] = {hits[offset + h], hits[offset + min(h + 1, count - 1)]};
            float acc[2][2] = {};
            for (uint k = lane * V; k < K; k += 32 * V) {
                float xv[2][V];
                #pragma unroll
                for (uint j = 0; j < 2; ++j) {
                    const uint row = W13 ? route[j] / 8 : route[j];
                    #pragma unroll
                    for (uint i = 0; i < V; ++i) xv[j][i] = float(x[row * K + k + i]);
                }
                #pragma unroll
                for (uint r = 0; r < 2; ++r) {
                    const uint wr = r0 + r;
                    const float scale = inkling2_mxfp8_scale(s[wr * (K / 32) + k / 32]);
                    float4 q[V / 4];
                    #pragma unroll
                    for (uint i = 0; i < V / 4; ++i)
                        q[i] = inkling2_mxfp8_unpack(w[wr * (K / 4) + k / 4 + i]);
                    #pragma unroll
                    for (uint j = 0; j < 2; ++j) {
                        float dot = 0.0f;
                        #pragma unroll
                        for (uint i = 0; i < V; ++i)
                            dot += xv[j][i] * q[i / 4][i % 4];
                        {
                            #pragma clang fp contract(off)
                            acc[j][r] += scale * dot;
                        }
                    }
                }
            }
            #pragma unroll
            for (uint j = 0; j < 2; ++j) {
                const bfloat left = bfloat(simd_sum(acc[j][0]));
                const bfloat right = bfloat(simd_sum(acc[j][1]));
                if (lane == 0 && h + j < count) {
                    if constexpr (W13) {
                        const float g = float(left);
                        const float u = float(right);
                        const float sig = 1.0f / (1.0f + exp(-g));
                        const float gc = caps[0];
                        const float uc = caps[1];
                        out[route[j] * (N / 2) + col] = bfloat(
                            (gc * tanh(clamp(g / gc, -20.0f, 20.0f))) * sig *
                            (uc * tanh(clamp(u / uc, -20.0f, 20.0f))));
                    } else {
                        out[route[j] * N + col * 2] = left;
                        out[route[j] * N + col * 2 + 1] = right;
                    }
                }
            }
        }
        )metal",
        R"metal(
        inline float4 inkling2_mxfp8_unpack(uint word) {
            const uchar4 b = as_type<uchar4>(word);
            const ushort4 v = ushort4(b & uchar4(0x7fu));
            const ushort4 sign = ushort4(b & uchar4(0x80u)) << 8;
            const ushort4 u = (v << 7) | (((v + ushort4(1)) >> 7) << 14) | sign;
            return float4(as_type<half4>(u) * half4(256.0h));
        }
        inline float inkling2_mxfp8_scale(uchar bits) {
            return as_type<float>(bits == 0 ? 0x400000u :
                bits == 0xffu ? 0x7fc00000u : uint(bits) << 23);
        }
        )metal");
    // Keep the caps in a device buffer like the other projection inputs.
    const float caps[8] = {gate_cap, up_cap};
    return kernel({x, bank.weight_u32, bank.scales_u8, routes.meta, routes.hits,
                   Array(caps, {8}, mx::float32)},
                  {{rows, 8, w13 ? bank.out_dim / 2 : bank.out_dim}}, {mx::bfloat16},
                  {bank.out_dim * 16, 1, routes.meta.shape(0)}, {128, 1, 1},
                  {{"K", bank.in_dim}, {"N", bank.out_dim}, {"W13", w13}},
                  std::nullopt, false, {})[0];
}

// VESPERFORGE_INKLING2_MXFP8_DECODE_UNION=0 uses stock gathered projections.
inline bool inkling2_mxfp8_decode_union_eligible(const Inkling2MoeWeights& moe,
                                                 int rows, int top_k, bool use_sorted = false) {
    const char* env = std::getenv("VESPERFORGE_INKLING2_MXFP8_DECODE_UNION");
    return !(env && env[0] == '0' && env[1] == '\0') &&
           mx::default_device() == mx::Device::gpu &&
           (use_sorted
                ? rows == 10 || inkling2_union_sorted_qmv_width(rows)
                : rows == 2 || rows == 4 || rows == 6 || (rows >= 8 && rows <= 16)) &&
           top_k == 8 &&
           moe.w13.format == ExpertQuantFormat::mxfp8 &&
           moe.w2.format == ExpertQuantFormat::mxfp8 &&
           moe.w13.num_experts == 128 && moe.w2.num_experts == 128 &&
           moe.w13.in_dim == 2304 && moe.w13.out_dim == 2304 &&
           moe.w2.in_dim == 1152 && moe.w2.out_dim == 2304;
}

inline Array inkling2_mxfp8_decode_union(const Array& x, const Inkling2MoeWeights& moe,
                                        const Inkling2Config& cfg, const RouterOutput& route) {
    const auto table = dsv41::moe_fused::expert_union_compact(mx::reshape(route.expert_ids, {-1}), 128);
    const int rows = x.shape(0);
    auto act = inkling2_mxfp8_union_projection(x, moe.w13, table, rows, true,
                                              cfg.mlp_gate_softcap, cfg.mlp_up_softcap);
    return inkling2_mxfp8_union_projection(act, moe.w2, table, rows, false);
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
    if (t_len == 0) {
        return mx::zeros({0, d_model}, mx::bfloat16);
    }

    RouterOutput route = inkling2_route_metal(
        h_mlp_norm, moe.gate_weight, moe.gate_bias, top_k, cfg.route_scale, exact_lanes);

    // Decode and verify (rows <= 8) fix sorted_indices = false for 0-ULP batch parity.
    // Larger batches sort expert assignments for MLX unless a measured union width
    // replaces sorted QMV. At 64 rows and above, keep the NAX matrix route.
    const bool use_sorted = (t_len > 16) || (!exact_lanes && t_len > 8);
    const bool w13_has_alpha = (moe.w13.format == ExpertQuantFormat::nvfp4);
    Array y2(0.0f);

    if (inkling2_nvfp4_decode_union_eligible(moe, t_len, top_k, use_sorted)) {
        y2 = inkling2_nvfp4_decode_union(h_mlp_norm, moe, cfg, route);
    } else if (inkling2_mxfp8_decode_union_eligible(moe, t_len, top_k, use_sorted)) {
        y2 = inkling2_mxfp8_decode_union(h_mlp_norm, moe, cfg, route);
    } else if (use_sorted) {
        const int n_routes = t_len * top_k;
        Array ids_flat = mx::reshape(route.expert_ids, {n_routes});
        SortedRoutes sr = inkling2_sort_routes_metal(
            ids_flat, cfg.n_routed_experts, top_k, /*trusted_bounds=*/true);

        // Pre-gather activations into expert-sorted order so MLX dispatches the segmented
        // NAX gather_qmm_rhs kernel (passing lhs_indices falls back to single-row qmv).
        Array x_sorted = mx::reshape(mx::take(h_mlp_norm, sr.lhs_w13, 0), {n_routes, 1, d_model});
        Array gate_up_sorted = inkling2_gather_qmm_bank(
            x_sorted, moe.w13, std::nullopt, sr.sorted_rhs, true);

        Array sorted_rhs_2d = mx::reshape(sr.sorted_rhs, {n_routes, 1});
        Array act_sorted = inkling2_interleaved_swiglu_metal(
            gate_up_sorted, sorted_rhs_2d, moe.w13.alpha, w13_has_alpha,
            cfg.mlp_gate_softcap, cfg.mlp_up_softcap);

        // Keep w2 in expert order until the fused weighted reduction.
        Array y2_sorted = inkling2_gather_qmm_bank(
            act_sorted, moe.w2, std::nullopt, sr.sorted_rhs, true);
        const std::optional<Array> alpha = moe.w2.format == ExpertQuantFormat::nvfp4
            ? std::optional<Array>(moe.w2.alpha) : std::nullopt;
        return inkling2_reduce_sorted_routes_with_inverse(
            y2_sorted, sr.inverse, route.weights, route.expert_ids, alpha);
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

    // Single-pass 0-ULP Metal reduction in original route order.
    const std::optional<Array> w2_alpha = moe.w2.format == ExpertQuantFormat::nvfp4
        ? std::optional<Array>(moe.w2.alpha) : std::nullopt;
    return inkling2_moe_wsum_decode_metal(y2, route.weights, route.expert_ids, w2_alpha);
}

}  // namespace vf::inkling2
