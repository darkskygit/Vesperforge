#pragma once

// Ling-3.2 MoE and Dense FFN:
// - Decoupled asymmetric ClipSwiGLU: min(silu(g), L) * clamp(u, -L, +L) when L > 0
// - Routed experts and shared expert read independent per-layer limits and are never merged
// - ALF-LB grouped sigmoid router: 8 groups, top-2 sum per group -> top-4 groups -> top-8
//   experts by (p + expert_bias), aggregated with UNBIASED p * 2.5 / (sum(p) + 1e-20)
// - Continuous 3D expert bank [num_experts, out, in] supporting FP8 and affine weights

#include "bailing_kda.hpp"
#include "bailing_quant.hpp"
#include "bailing_state.hpp"
#include "dsv41_moe_fused.hpp"
#include "glm_prefill_moe.hpp"
#include "metal_kernel.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <initializer_list>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace vf::bailing {

inline std::atomic<uint64_t>& bailing_clip_swiglu_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t bailing_clip_swiglu_dispatch_count() {
    return bailing_clip_swiglu_dispatch_counter().load(std::memory_order_relaxed);
}

inline Array clip_swiglu_metal(const Array& gate, const Array& up, float limit) {
    static const auto kernel = vf::metal_kernel(
        "vf_bailing_clip_swiglu_bf16",
        {"gate", "up", "lim_buf"},
        {"out"},
        R"metal(
        #pragma clang fp contract(off)
        const size_t vec_idx = size_t(thread_position_in_grid.x);
        const size_t total = size_t(gate_shape[0]) * size_t(gate_shape[1]);
        const size_t base = vec_idx * 4u;
        if (base >= total) return;

        const float4 gv = float4(*(const device packed_bfloat4*)(gate + base));
        const float4 uv = float4(*(const device packed_bfloat4*)(up + base));
        const float lim = lim_buf[0];

        bfloat16_t res[4];
        for (int i = 0; i < 4; ++i) {
            const float gi = gv[i];
            float ui = uv[i];
            const float sig = vf_bailing_sigmoid_f32(gi);
            float act = gi * sig;
            if (lim > 0.0f) {
                act = metal::isnan(act) ? act : (act > lim ? lim : act);
                ui = metal::isnan(ui) ? ui : (ui < -lim ? -lim : (ui > lim ? lim : ui));
            }
            res[i] = bfloat16_t(act * ui);
        }
        *(device packed_bfloat4*)(out + base) =
            packed_bfloat4(res[0], res[1], res[2], res[3]);
        )metal",
        std::string(bailing_sigmoid_source));

    const int rows = gate.shape(0);
    const int cols = gate.shape(1);
    const size_t nvecs = (static_cast<size_t>(rows) * static_cast<size_t>(cols)) / 4u;
    constexpr int tg = 256;
    const int grid = static_cast<int>(((nvecs + static_cast<size_t>(tg) - 1u) / static_cast<size_t>(tg)) *
                                      static_cast<size_t>(tg));
    Array g_c = mx::contiguous(gate);
    Array u_c = mx::contiguous(up);
    Array lim_buf(&limit, {1}, mx::float32);
    bailing_clip_swiglu_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
    return kernel({g_c, u_c, lim_buf}, {{rows, cols}}, {mx::bfloat16},
                  {grid, 1, 1}, {tg, 1, 1}, {}, std::nullopt, false, {})[0];
}

// Decoupled asymmetric ClipSwiGLU:
//   limit <= 0: silu(g) * u
//   limit >  0: min(silu(g), limit) * clamp(u, -limit, +limit)
inline Array clip_swiglu(const Array& gate, const Array& up, float limit,
                         mx::Dtype out_dtype = mx::bfloat16) {
    if (bailing_fused_ops_enabled() &&
        mx::default_device() == mx::Device::gpu &&
        out_dtype == mx::bfloat16 &&
        gate.ndim() == 2 && up.ndim() == 2 &&
        gate.shape(0) == up.shape(0) && gate.shape(1) == up.shape(1) &&
        gate.dtype() == mx::bfloat16 && up.dtype() == mx::bfloat16) {
        const int rows = gate.shape(0);
        const int cols = gate.shape(1);
        if (rows > 0 && cols >= 8 && (cols % 4) == 0) {
            const size_t nvecs = (static_cast<size_t>(rows) * static_cast<size_t>(cols)) / 4u;
            if (nvecs <= static_cast<size_t>(std::numeric_limits<int>::max() - 255)) {
                return clip_swiglu_metal(gate, up, limit);
            }
        }
    }
    Array gf = mx::astype(gate, mx::float32);
    Array uf = mx::astype(up, mx::float32);
    Array act = gf * mx::sigmoid(gf);
    if (limit > 0.0f) {
        act = mx::minimum(act, Array(limit));
        uf = mx::clip(uf, Array(-limit), Array(limit));
    }
    Array y = act * uf;
    return y.dtype() == out_dtype ? y : mx::astype(y, out_dtype);
}

struct DenseMlpWeights {
    LinearWeight gate_proj;
    LinearWeight up_proj;
    LinearWeight down_proj;

    size_t nbytes() const {
        return gate_proj.nbytes() + up_proj.nbytes() + down_proj.nbytes();
    }
};

struct MoeLayerWeights {
    LinearWeight gate;       // [num_experts, D] BF16 spine router
    Array expert_bias;       // [num_experts] F32 routing bias

    // Continuous 3D routed expert banks [num_experts, out, in].
    ExpertBank3D gate_bank;  // [E, moe_inter, D]
    ExpertBank3D up_bank;    // [E, moe_inter, D]
    ExpertBank3D down_bank;  // [E, D, moe_inter]

    // Independent shared expert (never merged as expert #513).
    LinearWeight shared_gate;
    LinearWeight shared_up;
    LinearWeight shared_gate_up;
    LinearWeight shared_down;

    MoeLayerWeights() : expert_bias(Array(0.0f)) {}

    size_t nbytes() const {
        return gate.nbytes() + expert_bias.nbytes() +
               gate_bank.nbytes() + up_bank.nbytes() + down_bank.nbytes() +
               shared_gate.nbytes() + shared_up.nbytes() + shared_gate_up.nbytes() + shared_down.nbytes();
    }
};

struct RouterOutput {
    Array expert_ids;  // [M, top_k] uint32
    Array weights;     // [M, top_k] float32 (computed from unbiased sigmoid p)
    Array raw_p;       // [M, E] float32 (unbiased sigmoid probability)
};

// ALF-LB grouped sigmoid router:
// 1. p = sigmoid(x @ gate^T) in FP32
// 2. s = p + expert_bias (used for group and expert selection only)
// 3. Split E experts into n_group groups, score each group by sum of its top-2 biased scores
// 4. Keep topk_group groups, mask out all other experts, pick top_k experts by biased s
// 5. Gather UNBIASED p at selected expert_ids and normalize:
//    weights = p_sel * routed_scaling_factor / (sum(p_sel) + 1e-20)
inline RouterOutput alf_lb_route_ref(const Array& logits, const Array& expert_bias,
                                     const BailingV3Config& config) {
    const int m_rows = logits.shape(0);
    const int num_experts = config.num_experts;
    const int n_group = config.n_group;
    const int group_size = num_experts / n_group;
    const int topk_group = config.topk_group;
    const int top_k = config.top_k;

    Array p = mx::sigmoid(logits);                                     // [M, E] unbiased
    Array bias_f = mx::reshape(mx::astype(expert_bias, mx::float32), {1, num_experts});
    Array s = p + bias_f;                                              // [M, E] biased

    // Group scores: sum of top-2 biased scores within each group.
    Array s_grouped = mx::reshape(s, {m_rows, n_group, group_size});
    Array sorted_desc = mx::sort(-s_grouped, -1);
    Array top2_sum = -(mx::slice(sorted_desc, {0, 0, 0}, {m_rows, n_group, 1}) +
                       mx::slice(sorted_desc, {0, 0, 1}, {m_rows, n_group, 2}));
    Array group_scores = mx::squeeze(top2_sum, -1);  // [M, n_group]

    // Select topk_group groups per token.
    Array group_order = mx::argsort(-group_scores, -1);
    Array top_groups = mx::slice(group_order, {0, 0}, {m_rows, topk_group});  // [M, topk_group]

    // Build boolean mask [M, n_group] for selected groups.
    Array g_arange = mx::reshape(mx::arange(n_group, mx::int32), {1, n_group, 1});
    Array top_g_exp = mx::expand_dims(mx::astype(top_groups, mx::int32), 1);  // [M, 1, topk_group]
    Array group_mask = mx::any(mx::equal(g_arange, top_g_exp), -1);           // [M, n_group]

    Array expert_mask = mx::reshape(
        mx::broadcast_to(mx::expand_dims(group_mask, -1), {m_rows, n_group, group_size}),
        {m_rows, num_experts});

    Array masked_s = mx::where(expert_mask, s, Array(-std::numeric_limits<float>::infinity()));
    Array expert_order = mx::argsort(-masked_s, -1);
    Array expert_ids = mx::contiguous(
        mx::astype(mx::slice(expert_order, {0, 0}, {m_rows, top_k}), mx::uint32));

    // Gather UNBIASED sigmoid probabilities p (never biased s).
    Array p_sel = mx::take_along_axis(p, mx::astype(expert_ids, mx::int32), -1);
    Array denom = mx::sum(p_sel, -1, true) + Array(1e-20f);
    Array weights = p_sel * Array(config.routed_scaling_factor) / denom;

    return {expert_ids, weights, p};
}

// Set VESPERFORGE_BAILING_MOE_FAST_EPILOGUE=0 to keep the stock raw_p router
// output and FP32 shared_down epilogue path.
inline bool bailing_moe_fast_epilogue_enabled() {
    const char* env = std::getenv("VESPERFORGE_BAILING_MOE_FAST_EPILOGUE");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

inline std::atomic<uint64_t>& bailing_moe_route_no_raw_p_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t bailing_moe_route_no_raw_p_dispatch_count() {
    return bailing_moe_route_no_raw_p_dispatch_counter().load(std::memory_order_relaxed);
}

inline auto make_alf_lb_route_kernel(bool emit_raw_p) {
    const std::string write_p = emit_raw_p ? "            p[base + e] = prob;\n" : "";
    const std::string body =
        R"metal(
        const int row = int(threadgroup_position_in_grid.y);
        const uint lane = thread_index_in_simdgroup;
        threadgroup float biased[512];
        threadgroup float probs[512];
        threadgroup float group_scores[8];
        threadgroup float selected[8];
        const size_t base = size_t(row) * 512;
        for (uint e = lane; e < 512; e += 32) {
            const float prob = vf_bailing_sigmoid_f32(logits[base + e]);
)metal" +
        write_p +
        R"metal(            probs[e] = prob;
            biased[e] = vf_bailing_router_score(prob + float(bias[e]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lane < 8) {
            float first = -INFINITY;
            float second = -INFINITY;
            for (uint j = 0; j < 64; ++j) {
                const float value = biased[lane * 64 + j];
                second = max(second, min(first, value));
                first = max(first, value);
            }
            group_scores[lane] = vf_bailing_router_score(first + second);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint groups = 0;
        for (int k = 0; k < 4; ++k) {
            const bool eligible = lane < 8 && (groups & (1u << lane)) == 0;
            const float score = eligible ? group_scores[lane] : -INFINITY;
            const float best = simd_max(score);
            const uint winner = simd_min(eligible && score == best ? lane : 32u);
            if (winner < 8) groups |= 1u << winner;
        }

        uint used = 0;
        for (uint k = 0; k < 8; ++k) {
            uint best_id = 512;
            float best_score = -INFINITY;
            for (uint e = lane; e < 512; e += 32) {
                if ((groups & (1u << (e / 64))) == 0 || (used & (1u << (e / 32)))) continue;
                const float score = biased[e];
                if (score > best_score || (score == best_score && e < best_id)) {
                    best_score = score;
                    best_id = e;
                }
            }
            const float best = simd_max(best_score);
            const uint winner = simd_min(best_score == best ? best_id : 512u);
            if (best_id == winner && winner < 512) {
                ids[size_t(row) * 8 + k] = winner;
                selected[k] = probs[winner];
                used |= 1u << (winner / 32);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lane < 8) {
            float sum = 0.0f;
            for (uint k = 0; k < 8; ++k) sum += selected[k];
            weights[size_t(row) * 8 + lane] = (selected[lane] * route_scale) / (sum + 1e-20f);
        }
        )metal";
    const std::string header = std::string(bailing_sigmoid_source) + R"metal(
        inline float vf_bailing_router_score(float score) {
            // Treat NaNs as the lowest score so even a poisoned row writes valid IDs.
            return (as_type<uint>(score) & 0x7fffffffu) > 0x7f800000u ? -INFINITY : score;
        }
        )metal";
    if (emit_raw_p) {
        return vf::metal_kernel(
            "vf_bailing_alf_lb_route", {"logits", "bias", "route_scale"}, {"ids", "weights", "p"},
            body, header);
    }
    return vf::metal_kernel(
        "vf_bailing_alf_lb_route_no_p", {"logits", "bias", "route_scale"}, {"ids", "weights"},
        body, header);
}

inline RouterOutput alf_lb_route_metal(const Array& logits, const Array& expert_bias,
                                       float route_scale, bool emit_raw_p = true) {
    const int rows = logits.shape(0);
    if (rows == 0) {
        return {mx::zeros({0, 8}, mx::uint32),
                mx::zeros({0, 8}, mx::float32),
                emit_raw_p ? mx::zeros({0, 512}, mx::float32) : Array(0.0f)};
    }
    if (!emit_raw_p) {
        static const auto kernel = make_alf_lb_route_kernel(false);
        bailing_moe_route_no_raw_p_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
        auto out = kernel({logits, expert_bias, Array(route_scale)},
                          {{rows, 8}, {rows, 8}},
                          {mx::uint32, mx::float32},
                          {32, rows, 1}, {32, 1, 1}, {}, std::nullopt, false, {});
        return {out[0], out[1], Array(0.0f)};
    }
    static const auto kernel = make_alf_lb_route_kernel(true);
    auto out = kernel({logits, expert_bias, Array(route_scale)},
                      {{rows, 8}, {rows, 8}, {rows, 512}},
                      {mx::uint32, mx::float32, mx::float32},
                      {32, rows, 1}, {32, 1, 1}, {}, std::nullopt, false, {});
    return {out[0], out[1], out[2]};
}

inline RouterOutput alf_lb_route(const Array& x, const LinearWeight& gate, const Array& expert_bias,
                                const BailingV3Config& config, bool exact_lanes = true,
                                bool emit_raw_p = true) {
    Array logits = linear_project(x, gate, exact_lanes, mx::float32);
    if (mx::default_device() == mx::Device::gpu && config.num_experts == 512 &&
        config.n_group == 8 && config.topk_group == 4 && config.top_k == 8) {
        return alf_lb_route_metal(logits, expert_bias, config.routed_scaling_factor, emit_raw_p);
    }
    return alf_lb_route_ref(logits, expert_bias, config);
}

inline Array dense_mlp_forward(const Array& x, const DenseMlpWeights& w,
                               float swiglu_limit, bool exact_lanes = true) {
    Array g = linear_project(x, w.gate_proj, exact_lanes);
    Array u = linear_project(x, w.up_proj, exact_lanes);
    Array act = clip_swiglu(g, u, swiglu_limit);
    return linear_project(act, w.down_proj, exact_lanes);
}

// Set VESPERFORGE_BAILING_AFFINE_SORTED_MOE=0 to use the unsorted affine gather.
inline bool bailing_affine_sorted_moe_enabled() {
    const char* env = std::getenv("VESPERFORGE_BAILING_AFFINE_SORTED_MOE");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

struct AffineRowBand {
    int first, last;
};

struct AffineBandBank {
    int hidden, group, gate_bits, down_bits;
    std::initializer_list<AffineRowBand> bands;
};

// Group-64 row bands measured on a 20-core GPU at 0 ULP with lower peak memory.
inline bool affine_seg_moe_qualified(int d, int i, int rows, int bits) {
    const bool air = d == 2560 && i == 768;
    if ((!air && !(d == 4096 && i == 1280)) || rows < 256 || rows > 8192) return false;

    switch (bits) {
        case 2:
            return true;
        case 3:
            return air || rows <= 4096 || rows >= 7168;
        case 4:
            if (!air) return rows >= 1024 && rows <= 3072;
            // Keep the qualified 1024-row point and skip the slower bands on either side.
            return rows == 1024 || (rows >= 2048 && rows <= 4096) || rows >= 7680;
        case 8:
            return air ? rows >= 512 : rows >= 768 && rows <= 4096;
        default:
            return false;
    }
}

inline bool affine_seg_moe_qualified(int d, int i, int rows, int gate_bits, int down_bits) {
    if (gate_bits == down_bits && gate_bits != 6) {
        return affine_seg_moe_qualified(d, i, rows, gate_bits);
    }
    const bool air = d == 2560 && i == 768;
    if ((!air && !(d == 4096 && i == 1280)) || rows < 256 || rows > 8192) return false;

    // Air 6-bit loses at intermediate rows below the 512-row anchor.
    if (air && gate_bits == 6 && down_bits == 6) return rows <= 257 || rows >= 512;
    // Keep the unqualified Flash 512-row anchor between the measured intervals.
    if (down_bits == 6 && (gate_bits == 4 || gate_bits == 6)) return air || rows != 512;
    return (gate_bits == 2 && (down_bits == 3 || down_bits == 4)) ||
        (gate_bits == 3 && down_bits == 4);
}

// Each band has measured endpoints and a midpoint at 0 ULP.
inline constexpr AffineBandBank affine_seg_measured_bands[] = {
    {2560, 32, 2, 4, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {2560, 32, 3, 4, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}}},
    {2560, 32, 3, 6, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {2560, 32, 4, 4, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {2560, 32, 4, 6, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {2560, 32, 5, 5, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {2560, 32, 6, 6, {{512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {4096, 32, 2, 4, {{512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {4096, 32, 3, 4, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {4096, 32, 3, 6, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {4096, 32, 4, 4, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {4096, 32, 4, 6, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {4096, 32, 5, 5, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {4096, 32, 6, 6, {{512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {2560, 128, 4, 6, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {4096, 128, 4, 6, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {2560, 128, 3, 4, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {4096, 128, 3, 4, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {2560, 128, 3, 6, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {4096, 128, 3, 6, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {2560, 128, 2, 4, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {4096, 128, 2, 4, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {2560, 128, 4, 4, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {4096, 128, 4, 4, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {2560, 128, 5, 5, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {4096, 128, 5, 5, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {2560, 128, 6, 6, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {4096, 128, 6, 6, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {2560, 128, 2, 2, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {4096, 128, 2, 2, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {2560, 128, 3, 3, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {4096, 128, 3, 3, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {2560, 128, 2, 3, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {4096, 128, 2, 3, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {2560, 128, 8, 8, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {4096, 128, 8, 8, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {2560, 32, 2, 2, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {4096, 32, 2, 2, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {2560, 32, 3, 3, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {4096, 32, 3, 3, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {2560, 32, 2, 3, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {4096, 32, 2, 3, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
    {2560, 32, 8, 8, {{256, 512}, {512, 1024}, {1024, 2048}, {2048, 4096}, {4096, 8192}}},
};

inline bool affine_seg_moe_qualified(int d, int i, int rows, int group,
                                     int gate_bits, int down_bits) {
    if (group == 64) return affine_seg_moe_qualified(d, i, rows, gate_bits, down_bits);
    if (!((d == 2560 && i == 768) || (d == 4096 && i == 1280))) return false;
    for (const auto& bank : affine_seg_measured_bands) {
        if (bank.hidden == d && bank.group == group &&
            bank.gate_bits == gate_bits && bank.down_bits == down_bits) {
            return std::ranges::any_of(bank.bands, [rows](const AffineRowBand& band) {
                return rows >= band.first && rows <= band.last;
            });
        }
    }
    return false;
}

inline std::optional<Array> affine_seg_moe(
    const Array& x, const ExpertBank3D& gate, const ExpertBank3D& up,
    const ExpertBank3D& down, const Array& ids, float limit, std::optional<Array>& inverse) {
    namespace gp = glm_prefill_moe;
    // Set VESPERFORGE_BAILING_AFFINE_SEG_MOE=0 to retain sorted affine gather.
    if (!gp::env_flag("VESPERFORGE_BAILING_AFFINE_SEG_MOE", true) ||
        !bailing_fused_ops_enabled() || !mx::metal::is_nax_available() ||
        x.ndim() != 2 || x.dtype() != mx::bfloat16) {
        return std::nullopt;
    }
    const int d = x.shape(1), i = gate.out_dim, e = gate.num_experts;
    const int gs = gate.group_size, bits = gate.bits;
    const gp::Packed g{gate.weight, gate.scales, gate.biases};
    const gp::Packed u{up.weight, up.scales, up.biases};
    const gp::Packed w{down.weight, down.scales, down.biases};
    if (e != 512 || ids.ndim() != 2 || ids.shape(1) != 8 || ids.shape(0) != x.shape(0) ||
        up.group_size != gs || down.group_size != gs ||
        up.bits != bits ||
        !affine_seg_moe_qualified(d, i, x.shape(0), gs, bits, down.bits) ||
        gp::gpu_cores() != 20 ||
        !gp::matches(g, e, i, d, x.dtype(), gs, bits) ||
        !gp::matches(u, e, i, d, x.dtype(), gs, bits) ||
        !gp::matches(w, e, d, i, x.dtype(), gs, down.bits)) {
        return std::nullopt;
    }
    const auto maps = gp::route_maps(ids, e);
    if (!maps) return std::nullopt;

    const int routes = static_cast<int>(ids.size());
    const auto gate_plan = gp::measured_tile(routes / e, bits)
        .value_or(gp::plan_for(routes, e, d, i * 2));
    const auto down_plan = gp::measured_tile(routes / e, down.bits)
        .value_or(gp::plan_for(routes, e, i, d));
    const auto tiles = gp::scan_tiles(maps->sorted_ids, e, gate_plan);
    const auto down_tiles = gp::down_tiles_for(maps->sorted_ids, e, tiles, down_plan);

    static const auto project = vf::metal_kernel(
        "vf_bailing_affine_seg_gate_up",
        {"x", "w", "scales", "biases", "wu", "su", "bu", "tiles", "tile_count", "params",
         "lim", "rmap"},
        {"y"}, omlx_moe::seg::split_act_source(
            "    const omlx_gqmm::ActArgs<T> args{T(0), 0, 0, 0, 0, 0, lim[0], nullptr};\n"),
        gp::seg_header() + bailing_sigmoid_source);
    // Row-mapped vector loads need eight-byte alignment. An unevaluated
    // slice can acquire its offset only when MLX schedules it.
    const Array tokens = x.status() == Array::Status::unscheduled || x.offset() % 8 != 0
        ? mx::take(x, mx::arange(x.shape(0), mx::uint32), 0)
        : mx::contiguous(x, false);
    const int wm = gp::seg_wm(gate_plan.bm, gate_plan.sched);
    const Array activated = project(
        {tokens, g.weight, g.scales, g.biases, u.weight, u.scales, u.biases,
         tiles.tiles, tiles.count, Array({2 * i, d}), Array(&limit, {1}, mx::float32),
         maps->row_map},
        {{routes, 1, i}}, {mx::bfloat16}, gp::seg_grid(tiles, 2 * i), {32, 2, wm},
        {{"T", mx::bfloat16}, {"GS", gs}, {"BITS", bits}, {"SCHED", gate_plan.sched},
         {"EPI", 5}, {"ALIGN_K", d % gate_plan.bk == 0}, {"BM", gate_plan.bm},
         {"BK", gate_plan.bk}, {"GX", gate_plan.gx}, {"PAD", gate_plan.pad}},
        std::nullopt, false, {})[0];
    inverse = mx::reshape(maps->inverse, ids.shape());
    return mx::reshape(gp::seg_down(activated, w, down_tiles, down.group_size, down.bits),
                       {ids.shape(0), ids.shape(1), d});
}

// Use the same per-lane affine dot and reduction as stock gather_qmv.
inline constexpr const char* bailing_affine_decode_header = R"metal(
inline bfloat vf_bailing_affine_clip(float gate, float up, float limit) {
    #pragma clang fp contract(off)
    const float gi = float(bfloat(gate));
    float ui = float(bfloat(up));
    float act = gi * vf_bailing_sigmoid_f32(gi);
    if (limit > 0.0f) {
        act = metal::isnan(act) ? act : (act > limit ? limit : act);
        ui = metal::isnan(ui) ? ui : (ui < -limit ? -limit : (ui > limit ? limit : ui));
    }
    return bfloat(act * ui);
}

template <int GBITS, int UBITS, int GS, int V, int K, int N, int TOPK, int RPS, int H, bool USE_LUT>
inline void vf_bailing_affine_gate_up_tile(const device bfloat* x, const device uint32_t* w1,
                          const device bfloat* s1, const device bfloat* b1,
                          const device uint32_t* w3, const device bfloat* s3,
                          const device bfloat* b3,
                          const thread uint* hits, uint expert, uint col, uint lane,
                          float limit, device bfloat* out,
                          const threadgroup float2* lut6) {
    constexpr uint STEP = 32 * V;
    constexpr size_t G_W_STRIDE = size_t(K) * size_t(GBITS) / 8;
    constexpr size_t U_W_STRIDE = size_t(K) * size_t(UBITS) / 8;
    constexpr size_t G_STRIDE = size_t(K) / size_t(GS);
    const size_t row = size_t(expert) * size_t(N) + size_t(col);
    const size_t gate_word = row * G_W_STRIDE + size_t(lane) * size_t(V * GBITS / 8);
    const size_t up_word = row * U_W_STRIDE + size_t(lane) * size_t(V * UBITS / 8);
    const size_t group = row * G_STRIDE + size_t(lane / (GS / V));
    uint routes[H];
    size_t inputs[H];
    float gate[H][RPS] = {};
    float up[H][RPS] = {};
    #pragma unroll
    for (uint h = 0; h < H; ++h) {
        routes[h] = hits[h];
        inputs[h] = size_t(routes[h] / TOPK) * size_t(K) + size_t(lane * V);
    }

    for (uint k = 0; k < K; k += STEP) {
        float values[H][V];
        float sums[H];
        #pragma unroll
        for (uint h = 0; h < H; ++h) {
            sums[h] = dsv41_load_vec<GBITS, V>(x + inputs[h] + k, values[h]);
        }
        #pragma unroll
        for (uint r = 0; r < RPS; ++r) {
            const size_t gate_offset = gate_word + size_t(k) * size_t(GBITS) / 8 + size_t(r) * G_W_STRIDE;
            const size_t up_offset = up_word + size_t(k) * size_t(UBITS) / 8 + size_t(r) * U_W_STRIDE;
            const size_t affine = group + size_t(k / GS) + size_t(r) * G_STRIDE;
            const float gs = float(s1[affine]);
            const float gb = float(b1[affine]);
            const float us = float(s3[affine]);
            const float ub = float(b3[affine]);
            Dsv41Packed<GBITS, V> g;
            Dsv41Packed<UBITS, V> u;
            g.load((const device uint8_t*)w1 + gate_offset);
            u.load((const device uint8_t*)w3 + up_offset);
            #pragma unroll
            for (uint h = 0; h < H; ++h) {
                gate[h][r] += g.dot(values[h], gs, gb, sums[h], lut6, USE_LUT);
                if constexpr (GBITS == UBITS) {
                    up[h][r] += u.dot(values[h], us, ub, sums[h], lut6, USE_LUT);
                } else {
                    float up_values[V];
                    const float up_sum = dsv41_load_vec<UBITS, V>(x + inputs[h] + k, up_values);
                    up[h][r] += u.dot(up_values, us, ub, up_sum, lut6, USE_LUT);
                }
            }
        }
    }
    #pragma unroll
    for (uint h = 0; h < H; ++h) {
        #pragma unroll
        for (uint r = 0; r < RPS; ++r) {
            const float g = simd_sum(gate[h][r]);
            const float u = simd_sum(up[h][r]);
            if (lane == 0) out[size_t(routes[h]) * size_t(N) + size_t(col + r)] =
                vf_bailing_affine_clip(g, u, limit);
        }
    }
}
)metal";

inline Array affine_decode_gate_up(const Array& x, const ExpertBank3D& gate,
                                   const ExpertBank3D& up, const Array& table,
                                   const Array& hits, float limit, int mode) {
    namespace ds = dsv41::moe_fused;
    static const auto kernel = vf::metal_kernel(
        "vf_bailing_affine_decode_gate_up",
        {"x", "w1", "s1", "b1", "w3", "s3", "b3", "table", "hits", "lim"}, {"out"},
        R"metal(
const uint slot = threadgroup_position_in_grid.z;
const uint col = (threadgroup_position_in_grid.x * SG + simdgroup_index_in_threadgroup) * RPS;
const uint lane = thread_index_in_simdgroup;
const uint base = slot * (MODE == 1 ? TABLE_STRIDE : 3u);
const uint count = MODE == 0 ? 1u : table[base];
if (count == 0) return;
threadgroup float2 lut6[(USE_LUT && (GBITS == 3 || UBITS == 3)) ? 64 : 1];
if constexpr (USE_LUT && (GBITS == 3 || UBITS == 3)) {
    const uint tid = thread_index_in_threadgroup;
    if (tid < 64) lut6[tid] = float2(tid & 7, tid & 56);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
if constexpr (MODE == 0) {
    const uint route = slot;
    vf_bailing_affine_gate_up_tile<GBITS, UBITS, GS, V, K_IN, N_OUT, TOPK, RPS, 1, USE_LUT>(
        x, w1, s1, b1, w3, s3, b3, &route, table[slot], col, lane, lim[0], out, lut6);
} else {
    const uint expert = table[base + 1];
    const device uint* routes = MODE == 1 ? table + base + 2 : hits + table[base + 2];
    uint h = 0;
    for (; h + 1 < count; h += 2) {
        const uint pair[2] = {routes[h], routes[h + 1]};
        vf_bailing_affine_gate_up_tile<GBITS, UBITS, GS, V, K_IN, N_OUT, TOPK, RPS, 2, USE_LUT>(
            x, w1, s1, b1, w3, s3, b3, pair, expert, col, lane, lim[0], out, lut6);
    }
    if (h < count) {
        const uint route = routes[h];
        vf_bailing_affine_gate_up_tile<GBITS, UBITS, GS, V, K_IN, N_OUT, TOPK, RPS, 1, USE_LUT>(
            x, w1, s1, b1, w3, s3, b3, &route, expert, col, lane, lim[0], out, lut6);
    }
}
)metal", std::string(ds::kMoeQuantHeader) + ds::kPackedQuantHeader +
             bailing_sigmoid_source + bailing_affine_decode_header);
    constexpr int sg = 4, rps = 2, topk = 8;
    const int gs = gate.group_size;
    // The qualified mixed Q3/Q2 pair uses the same 16 values per lane as Q2 and Q3 alone.
    const int d = x.shape(1), i = gate.out_dim, bits = gate.bits;
    const int slots = mode == 0 ? topk : table.shape(0);
    // Eight values keep the generated Metal limit argument in device address space.
    const std::array<float, 8> limits{limit};
    return kernel({x, gate.weight, gate.scales, gate.biases, up.weight, up.scales, up.biases,
                   table, hits, Array(limits.data(), {8}, mx::float32)},
                  {{x.shape(0), topk, i}}, {mx::bfloat16},
                  {i / rps * 32, 1, slots}, {sg * 32, 1, 1},
                  {{"GBITS", bits}, {"UBITS", up.bits}, {"GS", gs}, {"V", ds::affine_values_per_thread(bits, gs, d)},
                   {"K_IN", d}, {"N_OUT", i}, {"TOPK", topk}, {"TABLE_STRIDE", ds::kMaxTableStride},
                   {"SG", sg}, {"RPS", rps}, {"USE_LUT", bits == 3 || up.bits == 3}, {"MODE", mode}},
                  std::nullopt, false, {})[0];
}

// Set VESPERFORGE_BAILING_AFFINE_DECODE_MOE=0 to use stock affine gather.
inline bool bailing_affine_decode_moe_enabled() {
    return glm_prefill_moe::env_flag("VESPERFORGE_BAILING_AFFINE_DECODE_MOE", true);
}

inline std::atomic<uint64_t> bailing_affine_decode_moe_dispatches{0};

inline bool affine_decode_moe_qualified(int d, int i, int rows, int bits) {
    const bool air = d == 2560 && i == 768;
    if ((!air && !(d == 4096 && i == 1280)) || rows < 1 || rows > 128) return false;
    switch (bits) {
        case 2: return rows >= 2;
        case 3: return air ? (rows <= 8 || rows == 128) : (rows == 1 || rows >= 32);
        case 4: return rows >= (air ? 16 : 2);
        case 8: return rows >= (air ? 64 : 16);
        default: return false;
    }
}

inline bool affine_decode_moe_qualified(int d, int i, int rows,
                                       int gate_bits, int up_bits, int down_bits) {
    const bool uniform = gate_bits == up_bits && gate_bits == down_bits;
    if (rows <= 128 && uniform && gate_bits != 6) {
        return affine_decode_moe_qualified(d, i, rows, gate_bits);
    }
    const bool air = d == 2560 && i == 768;
    if ((!air && !(d == 4096 && i == 1280)) ||
        rows < 1 || rows > 255 || glm_prefill_moe::gpu_cores() != 20) return false;

    // Compact decode uses the same pipelines for every row count above 16.
    if (uniform) {
        if (gate_bits == 6) return rows == 8 || rows == 16 || rows >= (air ? 24 : 17);
        return rows >= 129 && (gate_bits == 2 || gate_bits == 3 || gate_bits == 4 || gate_bits == 8);
    }
    if (up_bits == 2 && down_bits == 3) {
        if (gate_bits == 2) {
            return rows >= 17 || (air ? rows == 1 || rows == 4 || rows == 8 : rows == 16);
        }
        if (gate_bits == 3) return rows >= 18;
    }
    return false;
}

struct AffineDecodeBank {
    int hidden, group, gate_bits, down_bits;
    std::initializer_list<int> rows;
};

// Each row count passed 0 ULP and both timing orders on a 20-core GPU.
inline constexpr AffineDecodeBank affine_decode_measured_banks[] = {
    {2560, 32, 2, 2, {1, 4, 16, 17, 128, 129, 192, 255}},
    {2560, 32, 2, 4, {2, 4, 65, 128, 129, 192, 255}},
    {2560, 32, 3, 3, {4, 128, 129, 192, 255}},
    {2560, 32, 3, 4, {1, 2, 4, 16, 65, 128, 129, 192, 255}},
    {2560, 32, 3, 6, {1, 2, 4, 17, 65, 128, 129, 192, 255}},
    {2560, 32, 4, 4, {2, 65, 128, 129, 192, 255}},
    {2560, 32, 4, 6, {1, 2, 16, 65, 128, 129, 192, 255}},
    {2560, 32, 5, 5, {1, 8, 65, 128, 129, 192, 255}},
    {2560, 32, 6, 6, {1, 4, 65, 128, 129, 192, 255}},
    {2560, 64, 2, 4, {1, 4, 16, 17, 65, 128, 129, 192, 255}},
    {2560, 64, 3, 4, {1, 2, 4, 8, 65, 128, 129, 192, 255}},
    {2560, 64, 3, 6, {2, 4, 17, 65, 128, 129, 192, 255}},
    {2560, 64, 4, 6, {1, 2, 4, 65, 128, 129, 192, 255}},
    {2560, 64, 5, 5, {1, 2, 4, 8, 65, 128, 129, 192, 255}},
    {2560, 64, 5, 6, {65, 128, 129, 192, 255}},
    {2560, 128, 2, 4, {2, 8, 16, 17, 128, 129, 192}},
    {2560, 128, 3, 4, {2, 8, 16, 128, 129, 192, 255}},
    {2560, 128, 3, 6, {4, 8, 16, 129, 192, 255}},
    {2560, 128, 4, 6, {1, 4, 65, 128, 129, 192, 255}},
    {4096, 32, 2, 2, {1, 8, 16, 17, 65, 128, 129, 192, 255}},
    {4096, 32, 2, 4, {1, 2, 4, 8, 128, 129, 192, 255}},
    {4096, 32, 3, 3, {128, 129, 192, 255}},
    {4096, 32, 3, 4, {128, 129, 192, 255}},
    {4096, 32, 3, 6, {1, 65, 128, 129, 192, 255}},
    {4096, 32, 4, 4, {1, 2, 8, 65, 128, 129, 192, 255}},
    {4096, 32, 4, 6, {1, 16, 17, 65, 128, 129, 192, 255}},
    {4096, 32, 5, 5, {1, 2, 16, 65, 128, 129, 192, 255}},
    {4096, 32, 6, 6, {16, 65, 128, 129, 192, 255}},
    {4096, 64, 2, 4, {1, 2, 4, 8, 16, 17, 65, 128, 129, 192, 255}},
    {4096, 64, 3, 4, {65, 128, 129, 192, 255}},
    {4096, 64, 3, 6, {1, 65, 128, 129, 192, 255}},
    {4096, 64, 4, 6, {1, 17, 65, 128, 129, 192, 255}},
    {4096, 64, 5, 5, {1, 2, 65, 128, 129, 192, 255}},
    {4096, 64, 5, 6, {2, 16, 17, 65, 128, 129, 192, 255}},
    {4096, 128, 3, 4, {4, 65, 128, 129, 192, 255}},
    {4096, 128, 3, 6, {1, 2, 65, 128, 129, 192, 255}},
    {4096, 128, 4, 6, {1, 2, 4, 65, 128, 129, 192, 255}},
    {2560, 128, 2, 2, {1, 2, 3, 4, 6, 8, 12, 16, 17, 24, 32, 48, 64, 65, 96, 128, 129, 192, 255}},
    {2560, 128, 3, 3, {1, 2, 4, 65, 96, 128, 129, 192, 255}},
    {2560, 128, 4, 4, {1, 2, 4, 6, 8, 12, 16, 17, 24, 32, 48, 64, 65, 96, 128, 129, 192, 255}},
    {2560, 128, 5, 5, {2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 65, 96, 128, 129, 192, 255}},
    {2560, 128, 6, 6, {1, 2, 24, 32, 64, 65, 96, 128, 129, 192, 255}},
    {2560, 128, 8, 8, {1, 2, 8, 12, 24, 32, 48, 64, 65, 96, 128, 129, 192, 255}},
    {2560, 128, 2, 3, {1, 2, 3, 4, 6, 8, 12, 16, 17, 24, 32, 48, 64, 65, 96, 128, 129, 192, 255}},
    {2560, 128, 5, 6, {2, 3, 4, 6, 8, 12, 16, 17, 24, 32, 48, 64, 65, 96, 128, 129, 192, 255}},
    {4096, 128, 2, 2, {1, 2, 3, 4, 6, 8, 12, 16, 17, 24, 32, 48, 64, 65, 96, 128, 129, 192, 255}},
    {4096, 128, 3, 3, {24, 65, 96, 128, 129, 192, 255}},
    {4096, 128, 4, 4, {1, 2, 4, 32, 48, 64, 65, 96, 128, 129, 192, 255}},
    {4096, 128, 5, 5, {1, 2, 8, 16, 32, 48, 64, 65, 96, 128, 129, 192, 255}},
    {4096, 128, 6, 6, {1, 4, 16, 17, 24, 32, 48, 65, 96, 128, 129, 192, 255}},
    {4096, 128, 8, 8, {1, 3, 8, 24, 32, 64, 65, 96, 128, 129, 192, 255}},
    {4096, 128, 2, 3, {1, 2, 3, 6, 8, 12, 17, 24, 64, 65, 96, 128, 192, 255}},
    {4096, 128, 5, 6, {17, 32, 48, 64, 96, 128, 129, 192, 255}},
    {4096, 128, 2, 4, {1, 2, 3, 4, 6, 8, 12, 16, 17, 24, 32, 48, 64, 65, 96, 128, 129, 192, 255}},
    {2560, 32, 2, 3, {4, 6, 8, 12, 17, 32, 48, 64, 65, 96, 128, 129, 192, 255}},
    {2560, 32, 5, 6, {2, 6, 8, 12, 16, 17, 48, 64, 65, 96, 128, 129, 192, 255}},
    {2560, 32, 8, 8, {1, 4, 6, 8, 16, 17, 24, 32, 48, 64, 65, 96, 128, 129, 192, 255}},
    {4096, 32, 2, 3, {1, 2, 3, 4, 6, 8, 17, 32, 48, 64, 65, 96, 128, 129, 192, 255}},
    {4096, 32, 5, 6, {2, 16, 17, 24, 32, 48, 64, 65, 96, 128, 129, 192, 255}},
    {4096, 32, 8, 8, {1, 6, 16, 24, 32, 48, 64, 65, 96, 128, 129, 192, 255}},
};

inline bool affine_decode_bank_qualified(int d, int i, int rows, int gs,
                                        int gate_bits, int up_bits, int down_bits) {
    if (gs == 64 && affine_decode_moe_qualified(d, i, rows, gate_bits, up_bits, down_bits)) {
        return true;
    }
    if (rows < 1 || rows > 255 || gate_bits != up_bits ||
        !((d == 2560 && i == 768) || (d == 4096 && i == 1280)) ||
        glm_prefill_moe::gpu_cores() != 20) return false;
    for (const auto& bank : affine_decode_measured_banks) {
        if (bank.hidden == d && bank.group == gs &&
            bank.gate_bits == gate_bits && bank.down_bits == down_bits) {
            return std::ranges::find(bank.rows, rows) != bank.rows.end();
        }
    }
    return false;
}

inline std::optional<Array> affine_decode_moe(const Array& x, const ExpertBank3D& gate,
                                             const ExpertBank3D& up, const ExpertBank3D& down,
                                             const Array& ids, float limit,
                                             bool prewarm = true) {
    namespace ds = dsv41::moe_fused;
    namespace gp = glm_prefill_moe;
    if (!bailing_affine_decode_moe_enabled() || !bailing_fused_ops_enabled() ||
        mx::default_device() != mx::Device::gpu ||
        x.ndim() != 2 || x.dtype() != mx::bfloat16) return std::nullopt;
    const int rows = x.shape(0), d = x.shape(1), i = gate.out_dim;
    constexpr int experts = 512, topk = 8;
    const int gs = gate.group_size;
    if (!gp::valid_group(gs) || up.group_size != gs || down.group_size != gs ||
        ids.shape() != mx::Shape{rows, topk} || ids.dtype() != mx::uint32) return std::nullopt;
    // Keep load-time prewarm on the original group-64 routes.
    const bool qualified = prewarm
        ? gs == 64 && affine_decode_moe_qualified(d, i, rows, gate.bits, up.bits, down.bits)
        : affine_decode_bank_qualified(d, i, rows, gs, gate.bits, up.bits, down.bits);
    if (!qualified) return std::nullopt;
    const auto matches = [&](const ExpertBank3D& bank, int n, int k) {
        return bank.format == WeightFormat::affine && bank.num_experts == experts && bank.in_dim == k && bank.out_dim == n &&
            gp::matches({bank.weight, bank.scales, bank.biases}, experts, n, k, mx::bfloat16, gs, bank.bits);
    };
    if (!matches(gate, i, d) || !matches(up, i, d) || !matches(down, d, i)) return std::nullopt;

    if (rows == 1) {
        return expert_bank_project(affine_decode_gate_up(x, gate, up, ids, ids, limit, 0), down, ids);
    }
    if (rows <= 16) {
        const Array table = ds::expert_union(ids);
        const Array act = affine_decode_gate_up(x, gate, up, table, table, limit, 1);
        return ds::project_w2_union(act, down.weight, down.scales, down.biases, table, down.bits, true, gs);
    }
    const auto table = ds::expert_union_compact(ids, experts);
    const Array act = affine_decode_gate_up(x, gate, up, table.meta, table.hits, limit, 2);
    return ds::project_w2_union_compact(act, down.weight, down.scales, down.biases, table, down.bits, true, gs);
}

inline Array moe_expert_project(const Array& x, const MoeLayerWeights& w,
                                const Array& ids, float limit, bool exact_lanes = true,
                                std::optional<Array>* inverse = nullptr) {
    const auto& gate = w.gate_bank;
    const auto& up = w.up_bank;
    const auto& down = w.down_bank;
    if (inverse) inverse->reset();
    const size_t routes = ids.size();
    if (inverse && !exact_lanes && mx::default_device() == mx::Device::gpu &&
        gate.format == WeightFormat::affine && up.format == WeightFormat::affine &&
        down.format == WeightFormat::affine &&
        routes >= 16 && routes >= 4u * static_cast<size_t>(gate.num_experts) &&
        routes <= static_cast<size_t>(std::numeric_limits<int>::max()) &&
        bailing_affine_sorted_moe_enabled()) {
        if (auto seg = affine_seg_moe(x, gate, up, down, ids, limit, *inverse)) {
            return std::move(*seg);
        }
        const int n = static_cast<int>(routes);
        const int k = ids.shape(1);
        Array flat_ids = mx::reshape(mx::astype(ids, mx::uint32), {n});
        Array order = mx::argsort(flat_ids);
        Array sorted_ids = mx::take(flat_ids, order, 0);
        Array tokens = mx::floor_divide(order, Array(static_cast<uint32_t>(k)));
        Array x_sorted = mx::reshape(mx::take(x, tokens, 0), {n, 1, gate.in_dim});
        Array g = mx::astype(affine_expert_gather(x_sorted, gate, sorted_ids, true), mx::bfloat16);
        Array u = mx::astype(affine_expert_gather(x_sorted, up, sorted_ids, true), mx::bfloat16);
        Array act = clip_swiglu(g, u, limit);
        Array y = affine_expert_gather(act, down, sorted_ids, true);
        *inverse = mx::reshape(mx::argsort(order), ids.shape());
        return mx::reshape(mx::astype(y, mx::bfloat16), {ids.shape(0), k, down.out_dim});
    }
    if (auto fused = affine_decode_moe(x, gate, up, down, ids, limit, /*prewarm=*/false)) {
        bailing_affine_decode_moe_dispatches.fetch_add(1, std::memory_order_relaxed);
        return std::move(*fused);
    }
    if (gate.format == WeightFormat::fp8_block_128 && up.format == WeightFormat::fp8_block_128 &&
        gate.weight.shape() == up.weight.shape() && gate.scales.shape() == up.scales.shape()) {
        const bool fp8_down = down.format == WeightFormat::fp8_block_128 &&
                              down.num_experts == gate.num_experts;
        const size_t experts = gate.num_experts;
        const bool matrix = !exact_lanes && mx::default_device() == mx::Device::gpu &&
                            vf::bfloat_simdgroup_matrix_supported() &&
                            x.dtype() == mx::bfloat16 && gate.in_dim % 64 == 0 &&
                            (!fp8_down || down.in_dim % 64 == 0) && routes >= 8 * experts;
        const bool nax = matrix && mx::metal::is_nax_available();
        // Grow the tile only when there are enough rows to fill it.
        const int matrix_rows = nax ? (routes >= 16 * experts ? 32 : 16)
                                    : (routes >= 32 * experts ? 32 : routes >= 16 * experts ? 16 : 8);
        const auto tiles = pack_fp8_expert_tiles(ids, gate.num_experts, matrix ? matrix_rows : 0);
        if (matrix && tiles) {
            auto act = fp8_expert_project_matrix(x, gate.weight, gate.scales, ids, *tiles,
                                                 &up.weight, &up.scales, limit, nax);
            if (fp8_down) {
                return fp8_expert_project_matrix(act, down.weight, down.scales, ids, *tiles, nullptr, nullptr, 0.0f, nax);
            }
            return expert_bank_project(act, down, ids);
        }
        Array act = fp8_expert_bank_gate_up_swiglu_metal(x, gate.weight, gate.scales,
                                                       up.weight, up.scales, ids, limit, tiles);
        if (fp8_down) {
            return fp8_expert_project_tiled(act, down.weight, down.scales, ids, tiles, mx::bfloat16);
        }
        return expert_bank_project(act, down, ids);
    }
    Array gate_value = expert_bank_project(x, gate, ids);
    Array up_value = expert_bank_project(x, up, ids);
    return expert_bank_project(clip_swiglu(gate_value, up_value, limit), down, ids);
}

// Set VESPERFORGE_BAILING_MOE_WSUM_VEC=0 to select the scalar MoE weighted-sum kernels.
inline bool bailing_moe_wsum_vec_enabled() {
    const char* env = std::getenv("VESPERFORGE_BAILING_MOE_WSUM_VEC");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

inline std::atomic<uint64_t>& bailing_moe_wsum_vec_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t bailing_moe_wsum_vec_dispatch_count() {
    return bailing_moe_wsum_vec_dispatch_counter().load(std::memory_order_relaxed);
}

inline std::atomic<uint64_t>& bailing_moe_wsum_add_vec_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t bailing_moe_wsum_add_vec_dispatch_count() {
    return bailing_moe_wsum_add_vec_dispatch_counter().load(std::memory_order_relaxed);
}

inline std::atomic<uint64_t>& moe_weighted_sum_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t moe_weighted_sum_dispatch_count() {
    return moe_weighted_sum_dispatch_counter().load(std::memory_order_relaxed);
}

inline Array moe_weighted_sum_ref(const Array& r_down, const Array& weights) {
    return mx::sum(mx::astype(r_down, mx::float32) * mx::expand_dims(weights, -1), 1);
}

inline Array moe_weighted_sum_vec4_metal(const Array& r_down, const Array& weights) {
    static const auto kernel = vf::metal_kernel(
        "vf_bailing_moe_wsum_seq_vec4", {"r_down", "weights"}, {"out"},
        R"metal(
        #pragma clang fp contract(off)
        const size_t vidx = size_t(thread_position_in_grid.x);
        const size_t M = size_t(r_down_shape[0]);
        const size_t K = size_t(r_down_shape[1]);
        const size_t D = size_t(r_down_shape[2]);
        const size_t D4 = D >> 2;
        const size_t total4 = M * D4;
        if (vidx >= total4) return;
        const size_t m = vidx / D4;
        const size_t col = (vidx % D4) << 2;
        const size_t w_base = m * K;
        const size_t r_base = (m * K) * D + col;
        float a0 = 0.0f;
        float a1 = 0.0f;
        float a2 = 0.0f;
        float a3 = 0.0f;
        for (size_t k = 0; k < K; ++k) {
            const float wk = weights[w_base + k];
            const float4 rv = float4(*(const device packed_bfloat4*)(r_down + r_base + k * D));
            a0 = (rv.x * wk) + a0;
            a1 = (rv.y * wk) + a1;
            a2 = (rv.z * wk) + a2;
            a3 = (rv.w * wk) + a3;
        }
        *(device packed_float4*)(out + m * D + col) = packed_float4(a0, a1, a2, a3);
        )metal");
    const int m_rows = r_down.shape(0);
    const int d_dim = r_down.shape(2);
    const size_t total4 = (static_cast<size_t>(m_rows) * static_cast<size_t>(d_dim)) / 4u;
    constexpr int tg = 256;
    const int grid = static_cast<int>(((total4 + static_cast<size_t>(tg) - 1u) / static_cast<size_t>(tg)) *
                                      static_cast<size_t>(tg));
    moe_weighted_sum_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
    bailing_moe_wsum_vec_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
    return kernel({r_down, weights}, {{m_rows, d_dim}}, {mx::float32},
                  {grid, 1, 1}, {tg, 1, 1}, {}, std::nullopt, false, {})[0];
}

// Fuses BF16 to FP32 cast, expert weight multiply and axis-1 sum in sequential k order
// for 2 <= K <= 8 with FP contraction disabled so outputs match moe_weighted_sum_ref
// at 0 ULP without materializing [M, K, D] FP32 intermediates.
inline Array moe_weighted_sum_metal(const Array& r_down, const Array& weights) {
    static const auto kernel = vf::metal_kernel(
        "vf_bailing_moe_wsum_seq", {"r_down", "weights"}, {"out"},
        R"metal(
        const uint idx = thread_position_in_grid.x;
        const size_t M = size_t(r_down_shape[0]);
        const size_t K = size_t(r_down_shape[1]);
        const size_t D = size_t(r_down_shape[2]);
        const size_t total = M * D;
        if (size_t(idx) >= total) return;
        const size_t m = size_t(idx) / D;
        const size_t d = size_t(idx) % D;
        const size_t w_base = m * K;
        const size_t r_base = (m * K) * D + d;
        float acc = 0.0f;
        {
            #pragma clang fp contract(off)
            for (size_t k = 0; k < K; ++k) {
                const float prod = float(r_down[r_base + k * D]) * weights[w_base + k];
                acc = prod + acc;
            }
        }
        out[idx] = acc;
        )metal");
    const int m_rows = r_down.shape(0);
    const int d_dim = r_down.shape(2);
    const size_t total = static_cast<size_t>(m_rows) * static_cast<size_t>(d_dim);
    constexpr int tg = 256;
    const int grid = static_cast<int>(((total + static_cast<size_t>(tg) - 1) / static_cast<size_t>(tg)) *
                                      static_cast<size_t>(tg));
    moe_weighted_sum_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
    auto outs = kernel({r_down, weights}, {{m_rows, d_dim}}, {mx::float32},
                       {grid, 1, 1}, {tg, 1, 1}, {}, std::nullopt, false, {});
    return outs[0];
}

inline Array moe_weighted_sum(const Array& r_down, const Array& weights) {
    if (mx::default_device() == mx::Device::gpu &&
        r_down.ndim() == 3 && weights.ndim() == 2 &&
        r_down.dtype() == mx::bfloat16 && weights.dtype() == mx::float32 &&
        r_down.shape(0) > 0 && r_down.shape(1) > 1 && r_down.shape(1) <= 8 && r_down.shape(2) > 0 &&
        weights.shape(0) == r_down.shape(0) && weights.shape(1) == r_down.shape(1)) {
        const int m_rows = r_down.shape(0);
        const int d_dim = r_down.shape(2);
        const size_t total = static_cast<size_t>(m_rows) * static_cast<size_t>(d_dim);
        if (m_rows >= 16 && d_dim >= 8 && (d_dim % 4) == 0 &&
            (total / 4u) <= static_cast<size_t>(std::numeric_limits<int>::max() - 255) &&
            bailing_moe_wsum_vec_enabled()) {
            return moe_weighted_sum_vec4_metal(r_down, weights);
        }
        if (total <= static_cast<size_t>(std::numeric_limits<int>::max() - 255)) {
            return moe_weighted_sum_metal(r_down, weights);
        }
    }
    return moe_weighted_sum_ref(r_down, weights);
}

inline std::atomic<uint64_t>& bailing_moe_wsum_add_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t bailing_moe_wsum_add_dispatch_count() {
    return bailing_moe_wsum_add_dispatch_counter().load(std::memory_order_relaxed);
}

inline std::atomic<uint64_t>& bailing_moe_wsum_add_bf16_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t bailing_moe_wsum_add_bf16_dispatch_count() {
    return bailing_moe_wsum_add_bf16_dispatch_counter().load(std::memory_order_relaxed);
}

inline Array moe_down_route_order(const Array& r_down, const Array* inverse) {
    if (!inverse) return r_down;
    const int d = r_down.shape(2);
    Array flat = mx::reshape(r_down, {r_down.shape(0) * r_down.shape(1), d});
    return mx::take(flat, *inverse, 0);
}

inline void check_moe_down_inverse(const Array& r_down, const Array* inverse) {
    if (inverse && (r_down.ndim() != 3 || inverse->ndim() != 2 ||
                    inverse->dtype() != mx::uint32 || inverse->shape(0) != r_down.shape(0) ||
                    inverse->shape(1) != r_down.shape(1))) {
        throw std::invalid_argument("MoE inverse routes must be uint32 [M, K]");
    }
}

template <auto MakeKernel>
inline const auto& moe_wsum_kernel(bool s_bf16, bool inverse) {
    if (s_bf16) {
        if (inverse) {
            static const auto kernel = MakeKernel(true, true);
            return kernel;
        }
        static const auto kernel = MakeKernel(true, false);
        return kernel;
    }
    if (inverse) {
        static const auto kernel = MakeKernel(false, true);
        return kernel;
    }
    static const auto kernel = MakeKernel(false, false);
    return kernel;
}

inline auto make_moe_wsum_add_vec4_kernel(bool s_bf16, bool inverse) {
    const std::string load_s = s_bf16
        ? "        const float4 sv = float4(*(const device packed_bfloat4*)(s_down + s_off));\n"
        : "        const float4 sv = float4(*(const device packed_float4*)(s_down + s_off));\n";
    const std::string route_offset = inverse
        ? "size_t(inverse[w_base + k]) * D + col" : "(w_base + k) * D + col";
    const std::string body =
        R"metal(
        #pragma clang fp contract(off)
        const size_t vcol = size_t(thread_position_in_grid.x);
        const size_t m = size_t(thread_position_in_grid.y);
        const size_t M = size_t(r_down_shape[0]);
        const size_t K = size_t(r_down_shape[1]);
        const size_t D = size_t(r_down_shape[2]);
        const size_t D4 = D >> 2;
        if (m >= M || vcol >= D4) return;
        const size_t col = vcol << 2;
        const size_t w_base = m * K;
        float a0 = 0.0f;
        float a1 = 0.0f;
        float a2 = 0.0f;
        float a3 = 0.0f;
        for (size_t k = 0; k < K; ++k) {
            const float wk = weights[w_base + k];
            const float4 rv = float4(*(const device packed_bfloat4*)(r_down + )metal" + route_offset + R"metal());
            a0 = (rv.x * wk) + a0;
            a1 = (rv.y * wk) + a1;
            a2 = (rv.z * wk) + a2;
            a3 = (rv.w * wk) + a3;
        }
        const size_t s_off = m * D + col;
)metal" +
        load_s +
        R"metal(        *(device packed_bfloat4*)(out + s_off) = packed_bfloat4(
            bfloat16_t(a0 + sv.x), bfloat16_t(a1 + sv.y),
            bfloat16_t(a2 + sv.z), bfloat16_t(a3 + sv.w));
        )metal";
    std::vector<std::string> inputs{"r_down", "weights", "s_down"};
    if (inverse) inputs.emplace_back("inverse");
    const std::string kernel_name =
        s_bf16 ? "vf_bailing_moe_wsum_add_bf16_sbf16_vec4" : "vf_bailing_moe_wsum_add_bf16_vec4";
    return vf::metal_kernel(kernel_name + (inverse ? "_inverse" : ""), inputs, {"out"}, body);
}

inline Array moe_weighted_sum_add_vec4_metal(const Array& r_down, const Array& weights,
                                             const Array& s_down, const Array* inverse = nullptr) {
    const int m_rows = r_down.shape(0);
    const int d_dim = r_down.shape(2);
    if (m_rows == 0) {
        return mx::zeros({0, d_dim}, mx::bfloat16);
    }
    const bool s_bf16 = s_down.dtype() == mx::bfloat16;
    const size_t d4 = static_cast<size_t>(d_dim) / 4u;
    constexpr int tg = 256;
    const int grid_x = static_cast<int>(((d4 + static_cast<size_t>(tg) - 1u) / static_cast<size_t>(tg)) *
                                        static_cast<size_t>(tg));
    bailing_moe_wsum_add_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
    bailing_moe_wsum_add_vec_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
    if (s_bf16) {
        bailing_moe_wsum_add_bf16_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
    }
    std::vector<Array> inputs{r_down, weights, s_down};
    if (inverse) inputs.push_back(mx::contiguous(*inverse));
    const auto& kernel = moe_wsum_kernel<make_moe_wsum_add_vec4_kernel>(s_bf16, inverse != nullptr);
    return kernel(inputs, {{m_rows, d_dim}}, {mx::bfloat16},
                  {grid_x, m_rows, 1}, {tg, 1, 1}, {}, std::nullopt, false, {})[0];
}

// Fuses routed expert weighted sum, shared expert FP32/BF16 addition, and BF16 cast
// in sequential k order without materializing [M, D] FP32 intermediates.
inline auto make_moe_wsum_add_scalar_kernel(bool s_bf16, bool inverse) {
    const std::string route_offset = inverse
        ? "size_t(inverse[w_base + k]) * D + d" : "(w_base + k) * D + d";
    const std::string body = R"metal(
        #pragma clang fp contract(off)
        const size_t d = size_t(thread_position_in_grid.x);
        const size_t m = size_t(thread_position_in_grid.y);
        const size_t M = size_t(r_down_shape[0]);
        const size_t K = size_t(r_down_shape[1]);
        const size_t D = size_t(r_down_shape[2]);
        if (m >= M || d >= D) return;
        const size_t w_base = m * K;
        float acc = 0.0f;
        for (size_t k = 0; k < K; ++k) {
            const float prod = float(r_down[)metal" + route_offset + R"metal(]) * weights[w_base + k];
            acc = prod + acc;
        }
        const size_t idx = m * D + d;
        out[idx] = bfloat16_t(acc + float(s_down[idx]));
        )metal";
    std::vector<std::string> inputs{"r_down", "weights", "s_down"};
    if (inverse) inputs.emplace_back("inverse");
    const std::string kernel_name =
        s_bf16 ? "vf_bailing_moe_wsum_add_bf16_sbf16" : "vf_bailing_moe_wsum_add_bf16";
    return vf::metal_kernel(kernel_name + (inverse ? "_inverse" : ""), inputs, {"out"}, body);
}

inline Array moe_weighted_sum_add_scalar_metal_kernel(const Array& r_down, const Array& weights,
                                                      const Array& s_down, const Array* inverse = nullptr) {
    const int m_rows = r_down.shape(0);
    const int d_dim = r_down.shape(2);
    if (m_rows == 0) {
        return mx::zeros({0, d_dim}, mx::bfloat16);
    }
    const bool s_bf16 = s_down.dtype() == mx::bfloat16;
    constexpr int tg = 256;
    const int grid_x = static_cast<int>(((static_cast<size_t>(d_dim) + static_cast<size_t>(tg) - 1u) /
                                         static_cast<size_t>(tg)) *
                                        static_cast<size_t>(tg));
    Array r_c = mx::contiguous(r_down);
    Array w_c = mx::contiguous(weights);
    Array s_c = mx::contiguous(s_down);
    std::vector<Array> inputs{r_c, w_c, s_c};
    if (inverse) inputs.push_back(mx::contiguous(*inverse));
    const auto& kernel = moe_wsum_kernel<make_moe_wsum_add_scalar_kernel>(s_bf16, inverse != nullptr);
    return kernel(inputs, {{m_rows, d_dim}}, {mx::bfloat16},
                  {grid_x, m_rows, 1}, {tg, 1, 1}, {}, std::nullopt, false, {})[0];
}

inline Array moe_weighted_sum_add_metal(const Array& r_down, const Array& weights,
                                        const Array& s_down, const Array* inverse = nullptr) {
    const int m_rows = r_down.shape(0);
    const int d_dim = r_down.shape(2);
    if (m_rows == 0) {
        return mx::zeros({0, d_dim}, mx::bfloat16);
    }
    bailing_moe_wsum_add_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
    if (s_down.dtype() == mx::bfloat16) {
        bailing_moe_wsum_add_bf16_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
    }
    return moe_weighted_sum_add_scalar_metal_kernel(r_down, weights, s_down, inverse);
}

inline Array moe_weighted_sum_add(const Array& r_down, const Array& weights,
                                  const Array& s_down, const Array* inverse = nullptr) {
    check_moe_down_inverse(r_down, inverse);
    if (r_down.ndim() == 3 && weights.ndim() == 2 && s_down.ndim() == 2 &&
        r_down.shape(0) == 0 && weights.shape(0) == 0 && s_down.shape(0) == 0 &&
        weights.shape(1) == r_down.shape(1) && s_down.shape(1) == r_down.shape(2)) {
        return mx::zeros({0, r_down.shape(2)}, mx::bfloat16);
    }
    const bool s_bf16 = s_down.dtype() == mx::bfloat16;
    if (bailing_fused_ops_enabled() &&
        (!s_bf16 || bailing_moe_fast_epilogue_enabled()) &&
        mx::default_device() == mx::Device::gpu &&
        r_down.ndim() == 3 && weights.ndim() == 2 && s_down.ndim() == 2 &&
        r_down.dtype() == mx::bfloat16 && weights.dtype() == mx::float32 &&
        (s_down.dtype() == mx::float32 || s_bf16) &&
        r_down.shape(0) > 0 && r_down.shape(1) > 1 && r_down.shape(1) <= 8 &&
        r_down.shape(2) >= 8 &&
        weights.shape(0) == r_down.shape(0) && weights.shape(1) == r_down.shape(1) &&
        s_down.shape(0) == r_down.shape(0) && s_down.shape(1) == r_down.shape(2)) {
        const int m_rows = r_down.shape(0);
        const int d_dim = r_down.shape(2);
        const size_t w_elems = static_cast<size_t>(m_rows) * static_cast<size_t>(r_down.shape(1));
        if (m_rows >= 16 && (d_dim % 4) == 0 && w_elems >= 8 &&
            (static_cast<size_t>(d_dim) / 4u) <=
                static_cast<size_t>(std::numeric_limits<int>::max() - 255) &&
            bailing_moe_wsum_vec_enabled()) {
            return moe_weighted_sum_add_vec4_metal(r_down, weights, s_down, inverse);
        }
        if (w_elems >= 8 &&
            static_cast<size_t>(d_dim) <=
                static_cast<size_t>(std::numeric_limits<int>::max() - 255)) {
            return moe_weighted_sum_add_metal(r_down, weights, s_down, inverse);
        }
    }
    Array routed_out = moe_weighted_sum(moe_down_route_order(r_down, inverse), weights);
    Array s_f32 = s_down.dtype() == mx::float32 ? s_down : mx::astype(s_down, mx::float32);
    return mx::astype(routed_out + s_f32, mx::bfloat16);
}

inline std::atomic<uint64_t> bailing_fp8_swiglu_dispatches{0};

inline Array project_fp8_swiglu(const Array& x, const LinearWeight& packed,
                                 const std::array<const LinearWeight*, 2>& parts,
                                 float limit, bool exact_lanes) {
    if (bailing_fused_ops_enabled() && fp8_block_swiglu_supported(x, packed)) {
        bailing_fp8_swiglu_dispatches.fetch_add(1, std::memory_order_relaxed);
        return fp8_block_swiglu_metal(x, packed, limit);
    }
    auto [gate, up] = project_fp8_parts(x, packed, parts, exact_lanes);
    return clip_swiglu(gate, up, limit);
}

inline bool shared_down_native_bf16(const Array& s_act, const LinearWeight& w, bool exact_lanes) {
    if (mx::default_device() != mx::Device::gpu) {
        return false;
    }
    if (w.format == WeightFormat::fp8_block_128) {
        return !exact_lanes && s_act.shape(0) >= 16 &&
               static_cast<size_t>(w.out_dim) * static_cast<size_t>(w.in_dim) * sizeof(uint16_t) <=
                   fp8_prefill_budget;
    }
    if (w.format == WeightFormat::affine) {
        return w.scales.dtype() == mx::bfloat16;
    }
    return false;
}

// Set VESPERFORGE_BAILING_MOE_WSUM_NORM_FUSED=0 to disable fused MoE weighted-sum + residual RMSNorm.
inline bool bailing_moe_wsum_norm_fused_enabled() {
    const char* env = std::getenv("VESPERFORGE_BAILING_MOE_WSUM_NORM_FUSED");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

inline std::atomic<uint64_t>& bailing_moe_wsum_add_res_rms_norm_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t bailing_moe_wsum_add_res_rms_norm_dispatch_count() {
    return bailing_moe_wsum_add_res_rms_norm_dispatch_counter().load(std::memory_order_relaxed);
}

inline std::atomic<uint64_t>& bailing_moe_wsum_add_res_rms_norm_bf16_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t bailing_moe_wsum_add_res_rms_norm_bf16_dispatch_count() {
    return bailing_moe_wsum_add_res_rms_norm_bf16_dispatch_counter().load(std::memory_order_relaxed);
}

inline bool bailing_moe_wsum_norm_dim_supported(int d) {
    return bailing_rms_norm_metal_dim_supported(d) || (d > 4096 && d <= 8192 && (d % 4) == 0);
}

inline auto make_moe_wsum_add_residual_rms_norm_kernel(bool s_bf16, bool inverse) {
    const std::string load_s = s_bf16
        ? "            const float4 sv = float4(*(const device packed_bfloat4*)(s_down + off));\n"
        : "            const float4 sv = float4(*(const device packed_float4*)(s_down + off));\n";
    const std::string route_offset = inverse
        ? "size_t(inverse[w_base + k]) * size_t(D) + size_t(col)" : "(w_base + size_t(k)) * size_t(D) + size_t(col)";
    const std::string body =
        R"metal(
        #pragma clang fp contract(off)
        const uint row = threadgroup_position_in_grid.y;
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint rows = uint(h_shape[0]);
        const uint K = uint(r_down_shape[1]);
        const uint D = uint(h_shape[1]);
        const uint TG = threads_per_threadgroup.x;
        if (row >= rows) return;

        const size_t base = size_t(row) * size_t(D);
        const size_t w_base = size_t(row) * size_t(K);
        float4 vals[4];
        float acc = 0.0f;
        uint it = 0u;
        for (uint col = tid * 4u; col < D; col += TG * 4u, ++it) {
            float a0 = 0.0f;
            float a1 = 0.0f;
            float a2 = 0.0f;
            float a3 = 0.0f;
            for (uint k = 0u; k < K; ++k) {
                const float wk = weights[w_base + size_t(k)];
                const float4 rv = float4(*(const device packed_bfloat4*)(r_down + )metal" + route_offset + R"metal());
                a0 = (rv.x * wk) + a0;
                a1 = (rv.y * wk) + a1;
                a2 = (rv.z * wk) + a2;
                a3 = (rv.w * wk) + a3;
            }
            const size_t off = base + size_t(col);
)metal" +
        load_s +
        R"metal(            const packed_bfloat4 ffn_bf = packed_bfloat4(
                bfloat16_t(a0 + sv.x), bfloat16_t(a1 + sv.y),
                bfloat16_t(a2 + sv.z), bfloat16_t(a3 + sv.w));
            const float4 hv = float4(*(const device packed_bfloat4*)(h + off));
            const float4 fv = float4(ffn_bf);
            const float4 s_f32 = hv + fv;
            const packed_bfloat4 h_bf = packed_bfloat4(
                bfloat16_t(s_f32.x), bfloat16_t(s_f32.y),
                bfloat16_t(s_f32.z), bfloat16_t(s_f32.w));
            *(device packed_bfloat4*)(h_out + off) = h_bf;
            const float4 v = float4(h_bf);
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
                sg_sums[0] = metal::precise::rsqrt(s * (1.0f / float(D)) + eps_buf[0]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv = sg_sums[0];
        it = 0u;
        for (uint col = tid * 4u; col < D; col += TG * 4u, ++it) {
            const float4 wv = float4(*(const device packed_bfloat4*)(w + col));
            const float4 o = (vals[it] * inv) * wv;
            *(device packed_bfloat4*)(norm_out + base + size_t(col)) =
                packed_bfloat4(bfloat16_t(o.x), bfloat16_t(o.y), bfloat16_t(o.z), bfloat16_t(o.w));
        }
        )metal";
    std::vector<std::string> inputs{"h", "r_down", "weights", "s_down", "w", "eps_buf"};
    if (inverse) inputs.emplace_back("inverse");
    const std::string kernel_name =
        s_bf16 ? "vf_bailing_moe_wsum_add_res_rms_norm_sbf16"
               : "vf_bailing_moe_wsum_add_res_rms_norm";
    return vf::metal_kernel(kernel_name + (inverse ? "_inverse" : ""), inputs,
                            {"h_out", "norm_out"}, body);
}

inline std::pair<Array, Array> moe_wsum_add_residual_rms_norm_metal_kernel(
    const Array& h, const Array& r_down, const Array& weights,
    const Array& s_down, const Array& norm_weight, float eps, const Array* inverse = nullptr) {
    const int rows = h.shape(0);
    const int d = h.shape(1);
    const int tg = bailing_rms_norm_metal_tg(d);
    const bool s_bf16 = s_down.dtype() == mx::bfloat16;
    Array h_c = mx::contiguous(h);
    Array r_c = mx::contiguous(r_down);
    Array w_c = mx::contiguous(weights);
    Array s_c = mx::contiguous(s_down);
    Array nw_c = mx::contiguous(norm_weight);
    const std::array<float, 8> eps_arr{eps, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    Array eps_buf(eps_arr.data(), {8}, mx::float32);
    std::vector<Array> inputs{h_c, r_c, w_c, s_c, nw_c, eps_buf};
    if (inverse) inputs.push_back(mx::contiguous(*inverse));
    const auto& kernel = moe_wsum_kernel<make_moe_wsum_add_residual_rms_norm_kernel>(s_bf16, inverse != nullptr);
    auto outs = kernel(inputs, {{rows, d}, {rows, d}},
                       {mx::bfloat16, mx::bfloat16},
                       {tg, rows, 1}, {tg, 1, 1}, {}, std::nullopt, false, {});
    return {outs[0], outs[1]};
}

inline bool moe_wsum_add_residual_rms_norm_metal_1024_launches(
    bool s_bf16, bool inverse = false) {
    auto probe = []<bool SharedBf16, bool HasInverse>() {
        static const bool launched = vf::launches("Bailing MoE wsum residual RMSNorm 1024-thread", [] {
            Array z = mx::zeros({1, 4096}, mx::bfloat16);
            Array r = mx::zeros({1, 8, 4096}, mx::bfloat16);
            Array w = mx::zeros({1, 8}, mx::float32);
            Array s = mx::zeros({1, 4096}, SharedBf16 ? mx::bfloat16 : mx::float32);
            Array order = mx::reshape(mx::arange(0, 8, 1, mx::uint32), {1, 8});
            auto [h, n] = moe_wsum_add_residual_rms_norm_metal_kernel(
                z, r, w, s, mx::ones({4096}, mx::bfloat16), 1e-6f, HasInverse ? &order : nullptr);
            mx::eval({h, n});
        });
        return launched;
    };
    if (s_bf16) {
        return inverse ? probe.template operator()<true, true>() : probe.template operator()<true, false>();
    }
    return inverse ? probe.template operator()<false, true>() : probe.template operator()<false, false>();
}

inline std::pair<Array, Array> moe_wsum_add_residual_rms_norm_metal(
    const Array& h, const Array& r_down, const Array& weights,
    const Array& s_down, const Array& norm_weight, float eps, const Array* inverse = nullptr) {
    bailing_moe_wsum_add_res_rms_norm_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
    if (s_down.dtype() == mx::bfloat16) {
        bailing_moe_wsum_add_res_rms_norm_bf16_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
    }
    return moe_wsum_add_residual_rms_norm_metal_kernel(h, r_down, weights, s_down, norm_weight, eps, inverse);
}

// Fuses MoE weighted sum, shared expert addition, residual addition, and RMSNorm
// into one full-width Metal kernel without materializing the [M, D] FFN tensor.
inline std::pair<Array, Array> moe_wsum_add_residual_rms_norm(
    const Array& h, const Array& r_down, const Array& weights,
    const Array& s_down, const Array& norm_weight, float eps, const Array* inverse = nullptr) {
    check_moe_down_inverse(r_down, inverse);
    const bool s_bf16 = s_down.dtype() == mx::bfloat16;
    if (bailing_fused_ops_enabled() &&
        bailing_moe_wsum_norm_fused_enabled() &&
        (!s_bf16 || bailing_moe_fast_epilogue_enabled()) &&
        mx::default_device() == mx::Device::gpu &&
        h.ndim() == 2 && r_down.ndim() == 3 && weights.ndim() == 2 &&
        s_down.ndim() == 2 && norm_weight.ndim() == 1 &&
        h.dtype() == mx::bfloat16 && r_down.dtype() == mx::bfloat16 &&
        weights.dtype() == mx::float32 &&
        (s_down.dtype() == mx::float32 || s_bf16) &&
        norm_weight.dtype() == mx::bfloat16) {
        const int rows = h.shape(0);
        const int k = r_down.shape(1);
        const int d = h.shape(1);
        if (rows > 0 && k > 1 && k <= 8 &&
            r_down.shape(0) == rows && r_down.shape(2) == d &&
            weights.shape(0) == rows && weights.shape(1) == k &&
            s_down.shape(0) == rows && s_down.shape(1) == d &&
            norm_weight.shape(0) == d &&
            bailing_moe_wsum_norm_dim_supported(d)) {
            const size_t w_elems = static_cast<size_t>(rows) * static_cast<size_t>(k);
            const int tg = bailing_rms_norm_metal_tg(d);
            if (w_elems >= 8 &&
                (tg <= 512 || moe_wsum_add_residual_rms_norm_metal_1024_launches(s_bf16, inverse != nullptr))) {
                return moe_wsum_add_residual_rms_norm_metal(h, r_down, weights, s_down, norm_weight, eps, inverse);
            }
        }
    }
    Array ffn = moe_weighted_sum_add(r_down, weights, s_down, inverse);
    return residual_rms_norm(h, ffn, norm_weight, eps);
}

inline std::tuple<Array, Array, Array, std::optional<Array>> moe_layer_epilogue_inputs(
    const Array& x, const MoeLayerWeights& w,
    const BailingV3Config& config, int layer_idx,
    bool exact_lanes = true) {
    const float routed_limit = config.routed_swiglu_limit(layer_idx);
    const float shared_limit = config.shared_swiglu_limit(layer_idx);
    const bool fast_epilogue = bailing_moe_fast_epilogue_enabled();

    // 1. Routed experts via ALF-LB router + 3D expert bank.
    RouterOutput route = alf_lb_route(
        x, w.gate, w.expert_bias, config, exact_lanes, /*emit_raw_p=*/!fast_epilogue);
    std::optional<Array> inverse;
    Array r_down = moe_expert_project(x, w, route.expert_ids, routed_limit, exact_lanes, &inverse);

    // 2. Independent shared expert with its own per-layer ClipSwiGLU limit.
    Array s_act = project_fp8_swiglu(
        x, w.shared_gate_up, std::array{&w.shared_gate, &w.shared_up}, shared_limit, exact_lanes);
    const mx::Dtype shared_down_dtype =
        (fast_epilogue && bailing_fused_ops_enabled() &&
         shared_down_native_bf16(s_act, w.shared_down, exact_lanes))
            ? mx::bfloat16
            : mx::float32;
    Array s_down = linear_project(s_act, w.shared_down, exact_lanes, shared_down_dtype);

    return {std::move(r_down), std::move(route.weights), std::move(s_down), std::move(inverse)};
}

inline Array moe_layer_forward(const Array& x, const MoeLayerWeights& w,
                               const BailingV3Config& config, int layer_idx,
                               bool exact_lanes = true) {
    auto [r_down, weights, s_down, inverse] = moe_layer_epilogue_inputs(x, w, config, layer_idx, exact_lanes);
    return moe_weighted_sum_add(r_down, weights, s_down, inverse ? &*inverse : nullptr);
}

inline std::pair<Array, Array> moe_layer_forward_residual_norm(
    const Array& x, const Array& h, const MoeLayerWeights& w,
    const Array& next_norm, const BailingV3Config& config, int layer_idx,
    bool exact_lanes = true) {
    auto [r_down, weights, s_down, inverse] = moe_layer_epilogue_inputs(x, w, config, layer_idx, exact_lanes);
    return moe_wsum_add_residual_rms_norm(h, r_down, weights, s_down, next_norm, config.rms_norm_eps,
                                          inverse ? &*inverse : nullptr);
}

}  // namespace vf::bailing
