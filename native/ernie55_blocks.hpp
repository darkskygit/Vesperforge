#pragma once

// Core native operators for ERNIE 5.5 Flash Preview:
// - Four-stream mHC (eps outside sqrt, Sinkhorn-20, pre-mix, post-combine)
// - Terminal mhc_contract with dual eps placement switch (outside vs inside sqrt)
// - SiTU-GLU activation and Layer-0 dense MLP
// - Dual-gate Latent MoE with native 3D MXFP4 expert banks and pre-gathered gather_qmm
// - Grouped WO-A projection for HCA
// - Dynamically loaded MultiMax piecewise logit calibration

#include "bailing_quant.hpp"
#include "ernie55_types.hpp"
#include "metal_kernel.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

namespace vf::ernie55 {

struct MhcMixes {
    Array pre;   // [N, hc_mult] float32
    Array post;  // [N, hc_mult] float32
    Array comb;  // [N, hc_mult, hc_mult] float32
};

// Replicate single-stream hidden state [N, D] into [N, hc_mult, D].
inline Array mhc_expand_streams(const Array& h, int hc_mult) {
    if (h.ndim() != 2 || hc_mult <= 0) {
        throw std::invalid_argument("mhc_expand_streams: expected 2D [N, D] and hc_mult > 0");
    }
    return mx::broadcast_to(mx::expand_dims(h, 1), {h.shape(0), hc_mult, h.shape(1)});
}

// GPU Metal kernel for ERNIE 5.5 mHC split + Sinkhorn-20.
// Input proj is [N, (2 + HC) * HC] FP32 and r_inv is 1 / (sqrt(mean(v^2)) + hc_eps).
inline MhcMixes mhc_split_sinkhorn(const Array& proj,
                                   const Array& r_inv,
                                   const MhcWeights& w,
                                   int n,
                                   const Ernie55Config& cfg) {
    const int hc = cfg.hc_mult;
    const int mix_hc = cfg.mhc_proj_dim();
    auto proj_c = mx::contiguous(proj.dtype() == mx::float32 ? proj : mx::astype(proj, mx::float32));
    auto r_c = mx::contiguous(mx::reshape(
        r_inv.dtype() == mx::float32 ? r_inv : mx::astype(r_inv, mx::float32), {n}));
    auto a_pre = mx::contiguous(mx::reshape(mx::astype(w.alpha_pre, mx::float32), {1}));
    auto a_post = mx::contiguous(mx::reshape(mx::astype(w.alpha_post, mx::float32), {1}));
    auto a_res = mx::contiguous(mx::reshape(mx::astype(w.alpha_res, mx::float32), {1}));
    auto bias_c = mx::contiguous(mx::reshape(mx::astype(w.bias, mx::float32), {mix_hc}));

    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_mhc_split_sinkhorn",
        {"proj", "r_inv", "alpha_pre", "alpha_post", "alpha_res", "bias", "n_tokens", "eps_arr"},
        {"pre_out", "post_out", "comb_out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint t = thread_position_in_grid.x;
        if (t >= uint(n_tokens)) return;
        const float eps = eps_arr;
        const float r = r_inv[t];
        const float ap = alpha_pre[0];
        const float aq = alpha_post[0];
        const float ar = alpha_res[0];
        const device float* m = proj + size_t(t) * MIX_HC;
        device float* pre_t = pre_out + size_t(t) * HC;
        device float* post_t = post_out + size_t(t) * HC;
        device float* comb_t = comb_out + size_t(t) * (HC * HC);

        for (int j = 0; j < HC; ++j) {
            const float va = (m[j] * r) * ap + bias[j];
            pre_t[j] = (1.0f / (1.0f + exp(-va))) + eps;
            const float vb = (m[j + HC] * r) * aq + bias[j + HC];
            post_t[j] = 2.0f * (1.0f / (1.0f + exp(-vb)));
        }

        float mat[HC * HC];
        for (int i = 0; i < HC; ++i) {
            for (int j = 0; j < HC; ++j) {
                const int idx = 2 * HC + i * HC + j;
                mat[i * HC + j] = (m[idx] * r) * ar + bias[idx];
            }
        }

        // Row softmax + eps.
        for (int i = 0; i < HC; ++i) {
            float rmax = mat[i * HC];
            for (int j = 1; j < HC; ++j) {
                rmax = max(rmax, mat[i * HC + j]);
            }
            float sum = 0.0f;
            for (int j = 0; j < HC; ++j) {
                const float e = exp(mat[i * HC + j] - rmax);
                mat[i * HC + j] = e;
                sum += e;
            }
            for (int j = 0; j < HC; ++j) {
                mat[i * HC + j] = mat[i * HC + j] / sum + eps;
            }
        }

        // First Sinkhorn step: column normalization.
        float csum[HC];
        for (int j = 0; j < HC; ++j) {
            float s = 0.0f;
            for (int i = 0; i < HC; ++i) s += mat[i * HC + j];
            csum[j] = s;
        }
        for (int i = 0; i < HC; ++i) {
            for (int j = 0; j < HC; ++j) {
                mat[i * HC + j] /= (csum[j] + eps);
            }
        }

        // Remaining (ITERS - 1) steps: row normalization then column normalization.
        float rsum[HC];
        for (int it = 0; it < ITERS - 1; ++it) {
            for (int i = 0; i < HC; ++i) {
                float s = 0.0f;
                for (int j = 0; j < HC; ++j) s += mat[i * HC + j];
                rsum[i] = s;
            }
            for (int i = 0; i < HC; ++i) {
                for (int j = 0; j < HC; ++j) {
                    mat[i * HC + j] /= (rsum[i] + eps);
                }
            }
            for (int j = 0; j < HC; ++j) {
                float s = 0.0f;
                for (int i = 0; i < HC; ++i) s += mat[i * HC + j];
                csum[j] = s;
            }
            for (int i = 0; i < HC; ++i) {
                for (int j = 0; j < HC; ++j) {
                    mat[i * HC + j] /= (csum[j] + eps);
                }
            }
        }

        for (int idx = 0; idx < HC * HC; ++idx) {
            comb_t[idx] = mat[idx];
        }
        )metal");

    const uint32_t gx = ((static_cast<uint32_t>(n) + 63u) / 64u) * 64u;
    auto res = kernel(
        {proj_c, r_c, a_pre, a_post, a_res, bias_c,
         Array(n, mx::int32), Array(cfg.hc_eps, mx::float32)},
        {{n, hc}, {n, hc}, {n, hc, hc}},
        {mx::float32, mx::float32, mx::float32},
        {gx, 1u, 1u},
        {64u, 1u, 1u},
        {{"HC", hc}, {"MIX_HC", mix_hc}, {"ITERS", cfg.hc_sinkhorn_iters}},
        std::nullopt, false, {});
    return {res[0], res[1], res[2]};
}

// Compute 4-stream mHC routing coefficients from x [N, hc_mult, hidden_size].
// Uses r = 1 / (sqrt(mean(v^2)) + hc_eps) with epsilon outside the square root.
inline Array mhc_project(const Array& rows, const Array& weight, bool exact_lanes) {
    if (exact_lanes && mx::default_device() == mx::Device::gpu) {
        return vf::bailing::dense_linear_exact_metal(rows, mx::transpose(weight), mx::float32);
    }
    return mx::matmul(rows, weight);
}

inline MhcMixes mhc_compute_mixes(const Array& x,
                                  const MhcWeights& w,
                                  const Ernie55Config& cfg,
                                  bool exact_lanes = true) {
    if (x.ndim() != 3 || x.shape(1) != cfg.hc_mult || x.shape(2) != cfg.hidden_size) {
        throw std::invalid_argument("mhc_compute_mixes: expected [N, hc_mult, hidden_size]");
    }
    const int n = x.shape(0);
    const int k_dim = cfg.mhc_flat_dim();
    const int mix_hc = cfg.mhc_proj_dim();
    if (w.mapping_proj.ndim() != 2 ||
        w.mapping_proj.shape(0) != k_dim || w.mapping_proj.shape(1) != mix_hc) {
        throw std::invalid_argument("mhc_compute_mixes: mapping_proj shape mismatch");
    }

    Array v = mx::reshape(mx::astype(x, mx::float32), {n, k_dim});
    Array mean_sq = mx::mean(mx::square(v), -1, true);
    Array denom = mx::add(mx::sqrt(mean_sq), Array(cfg.hc_eps, mx::float32));
    Array r_inv = mx::reshape(mx::divide(Array(1.0f, mx::float32), denom), {n});

    Array mp = w.mapping_proj.dtype() == mx::float32
        ? w.mapping_proj
        : mx::astype(w.mapping_proj, mx::float32);
    Array proj = mhc_project(v, mp, exact_lanes);
    return mhc_split_sinkhorn(proj, r_inv, w, n, cfg);
}

// Pre-mix across streams: u = sum_i pre_i * X_i, computed in FP32 and cast to x.dtype().
inline Array mhc_pre_mix(const Array& x, const Array& pre) {
    Array xf = mx::astype(x, mx::float32);
    Array pf = pre.dtype() == mx::float32 ? pre : mx::astype(pre, mx::float32);
    Array u = mx::sum(mx::multiply(mx::expand_dims(pf, -1), xf), 1);
    return u.dtype() == x.dtype() ? u : mx::astype(u, x.dtype());
}

// Pre-mix followed by standard branch RMSNorm (epsilon inside square root).
inline Array mhc_pre_norm(const Array& x,
                          const Array& pre,
                          const Array& norm_weight,
                          float rms_norm_eps) {
    Array u = mhc_pre_mix(x, pre);
    return mx::fast::rms_norm(u, norm_weight, rms_norm_eps);
}

// Post-combine residual update: X'_j = sum_i A_{i, j} * X_i + post_j * y.
// comb has shape [N, hc_mult (src i), hc_mult (dst j)].
inline Array mhc_post_combine(const Array& x_streams,
                              const Array& branch_y,
                              const Array& post,
                              const Array& comb) {
    Array xf = mx::astype(x_streams, mx::float32);
    Array yf = mx::astype(branch_y, mx::float32);
    Array pf = post.dtype() == mx::float32 ? post : mx::astype(post, mx::float32);
    Array cf = comb.dtype() == mx::float32 ? comb : mx::astype(comb, mx::float32);

    // term_res[t, j, d] = sum_i comb[t, i, j] * xf[t, i, d].
    Array term_res = mx::sum(mx::multiply(mx::expand_dims(cf, -1), mx::expand_dims(xf, 2)), 1);
    Array term_branch = mx::multiply(mx::expand_dims(pf, -1), mx::expand_dims(yf, 1));
    Array out = mx::add(term_res, term_branch);
    return out.dtype() == x_streams.dtype() ? out : mx::astype(out, x_streams.dtype());
}

// Terminal mhc_contract stream weights:
//   s = sigmoid(scale * (flatten(X) @ fn) / denom + base) + hc_eps
// Supports eps_outside_sqrt = true (denom = sqrt(mean(v^2)) + rms_norm_eps)
// and eps_outside_sqrt = false (denom = sqrt(mean(v^2) + rms_norm_eps)).
inline Array mhc_contract_scores(const Array& x,
                                 const MhcContractWeights& w,
                                 const Ernie55Config& cfg,
                                 std::optional<bool> eps_outside_sqrt_override = std::nullopt,
                                 bool exact_lanes = true) {
    if (x.ndim() != 3 || x.shape(1) != cfg.hc_mult || x.shape(2) != cfg.hidden_size) {
        throw std::invalid_argument("mhc_contract_scores: expected [N, hc_mult, hidden_size]");
    }
    const int n = x.shape(0);
    const int hc = cfg.hc_mult;
    const int k_dim = cfg.mhc_flat_dim();
    if (w.hc_head_fn.ndim() != 2 ||
        w.hc_head_fn.shape(0) != k_dim || w.hc_head_fn.shape(1) != hc) {
        throw std::invalid_argument("mhc_contract_scores: hc_head_fn shape mismatch");
    }

    const bool eps_outside = eps_outside_sqrt_override.value_or(cfg.mhc_contract_eps_outside_sqrt);
    Array v = mx::reshape(mx::astype(x, mx::float32), {n, k_dim});
    Array mean_sq = mx::mean(mx::square(v), -1, true);
    Array denom = eps_outside
        ? mx::add(mx::sqrt(mean_sq), Array(cfg.rms_norm_eps, mx::float32))
        : mx::sqrt(mx::add(mean_sq, Array(cfg.rms_norm_eps, mx::float32)));

    Array fn = w.hc_head_fn.dtype() == mx::float32
        ? w.hc_head_fn
        : mx::astype(w.hc_head_fn, mx::float32);
    Array proj = mhc_project(v, fn, exact_lanes);
    Array scale = mx::reshape(mx::astype(w.hc_head_scale, mx::float32), {1, 1});
    Array base = mx::reshape(mx::astype(w.hc_head_base, mx::float32), {1, hc});

    Array logits = mx::add(mx::divide(mx::multiply(scale, proj), denom), base);
    return mx::add(mx::sigmoid(logits), Array(cfg.hc_eps, mx::float32));
}

// Collapse 4 streams into single hidden vector [N, D] before final RMSNorm.
inline Array mhc_contract_collapse(const Array& x,
                                   const MhcContractWeights& w,
                                   const Ernie55Config& cfg,
                                   std::optional<bool> eps_outside_sqrt_override = std::nullopt,
                                   bool exact_lanes = true) {
    Array s = mhc_contract_scores(x, w, cfg, eps_outside_sqrt_override, exact_lanes);
    return mhc_pre_mix(x, s);
}

// Collapse 4 streams and apply final RMSNorm (model.norm.weight).
inline Array mhc_contract_norm(const Array& x,
                               const MhcContractWeights& w,
                               const Array& final_norm_weight,
                               const Ernie55Config& cfg,
                               std::optional<bool> eps_outside_sqrt_override = std::nullopt,
                               bool exact_lanes = true) {
    Array h_raw = mhc_contract_collapse(x, w, cfg, eps_outside_sqrt_override, exact_lanes);
    return mx::fast::rms_norm(h_raw, final_norm_weight, cfg.rms_norm_eps);
}

// SiTU-GLU activation computed in FP32 and returned in input dtype (or explicit out_dtype):
//   SiTU_GLU(g, u) = beta * tanh(g / beta) * sigmoid(g) * linear_beta * tanh(u / linear_beta)
inline Array situ_glu(const Array& g,
                      const Array& u,
                      float beta = 4.0f,
                      float linear_beta = 25.0f,
                      std::optional<mx::Dtype> out_dtype = std::nullopt) {
    Array gf = mx::astype(g, mx::float32);
    Array uf = mx::astype(u, mx::float32);
    Array inv_beta = Array(1.0f / beta, mx::float32);
    Array inv_lbeta = Array(1.0f / linear_beta, mx::float32);
    Array gate_act = mx::multiply(
        mx::multiply(Array(beta, mx::float32), mx::tanh(mx::multiply(gf, inv_beta))),
        mx::sigmoid(gf));
    Array up_act = mx::multiply(
        Array(linear_beta, mx::float32), mx::tanh(mx::multiply(uf, inv_lbeta)));
    Array y = mx::multiply(gate_act, up_act);
    const mx::Dtype target = out_dtype.value_or(g.dtype());
    return y.dtype() == target ? y : mx::astype(y, target);
}

// Layer-0 dense SiTU-GLU MLP: down(SiTU_GLU(gate(x), up(x))).
inline Array dense_situ_mlp_forward(const Array& x,
                                    const DenseSituMlpWeights& w,
                                    const Ernie55Config& cfg,
                                    bool exact_lanes = true) {
    Array g = ernie55_linear(x, w.gate_proj, exact_lanes, x.dtype());
    Array u = ernie55_linear(x, w.up_proj, exact_lanes, x.dtype());
    Array h = situ_glu(g, u, cfg.activation_situ_beta, cfg.activation_situ_linear_beta, x.dtype());
    return ernie55_linear(h, w.down_proj, exact_lanes, x.dtype());
}

struct MoeRouteOutput {
    Array expert_ids;  // [M, top_k] uint32
    Array weights;     // [M, top_k] float32
    Array raw_scores;  // [M, E] float32 (unbiased dual-sigmoid sum)
};

// Map FP32 scores [M, E] to unique ascending uint64 keys so smaller key means
// higher score and ties break deterministically to the smaller expert index.
inline Array scores_to_desc_keys_gpu(const Array& scores) {
    const int rows = scores.shape(0);
    const int cols = scores.shape(1);
    const int total = rows * cols;
    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_scores_to_desc_keys",
        {"scores", "dims"},
        {"keys"},
        R"metal(
        const uint gid = thread_position_in_grid.x;
        const uint total = uint(dims[0]);
        const uint cols = uint(dims[1]);
        if (gid >= total) return;
        const float v = scores[gid];
        uint desc_ord = 0xFFFFFFFFu;
        if (!metal::isnan(v)) {
            const uint bits = as_type<uint>(v);
            const uint asc_ord = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
            desc_ord = ~asc_ord;
        }
        const uint col = gid % cols;
        keys[gid] = (uint64_t(desc_ord) << 32) | uint64_t(col);
        )metal");
    const int32_t dims_buf[2] = {total, cols};
    const uint32_t gx = ((static_cast<uint32_t>(total) + 127u) / 128u) * 128u;
    return kernel({mx::contiguous(scores), Array(dims_buf, {2}, mx::int32)},
                  {{rows, cols}},
                  {mx::uint64},
                  {gx, 1u, 1u},
                  {128u, 1u, 1u},
                  {},
                  std::nullopt, false, {})[0];
}

// Dual-gate sigmoid router for ERNIE 5.5 Latent MoE:
//   s_i = sigmoid(W_gate x)_i + sigmoid(W_gate_1 x)_i
//   rank by s_i + e_score_correction_bias_i (bias used for ranking only)
//   a_i = (s_i / max(sum_selected(s), 1e-20)) * routed_scaling_factor_param_i
inline MoeRouteOutput ernie55_moe_route(const Array& x,
                                        const LatentMoeWeights& w,
                                        const Ernie55Config& cfg,
                                        bool exact_lanes = true) {
    const int m = x.shape(0);
    const int num_experts = cfg.n_routed_experts;
    const int top_k = cfg.num_experts_per_tok;

    Array logits_0 = ernie55_linear(x, w.gate, exact_lanes, mx::float32);
    Array logits_1 = ernie55_linear(x, w.gate_1, exact_lanes, mx::float32);
    Array s = mx::add(mx::sigmoid(logits_0), mx::sigmoid(logits_1));

    Array bias_f = mx::reshape(mx::astype(w.e_score_correction_bias, mx::float32), {1, num_experts});
    Array biased = mx::add(s, bias_f);
    Array keys = scores_to_desc_keys_gpu(biased);

    Array top_unsorted = (top_k < num_experts)
        ? mx::slice(mx::argpartition(keys, top_k, -1), {0, 0}, {m, top_k})
        : mx::argsort(keys, -1);
    Array top_keys = mx::take_along_axis(keys, top_unsorted, -1);
    Array within = mx::argsort(top_keys, -1);
    Array expert_ids = mx::astype(mx::take_along_axis(top_unsorted, within, -1), mx::uint32);

    Array s_sel = mx::take_along_axis(s, expert_ids, -1);
    Array s_norm = s_sel;
    if (cfg.norm_topk_prob) {
        Array denom = mx::maximum(mx::sum(s_sel, -1, true), Array(1e-20f, mx::float32));
        s_norm = mx::divide(s_sel, denom);
    }

    Array weights = s_norm;
    if (cfg.routed_scaling_factor_learnable) {
        Array scale_p = mx::reshape(
            mx::astype(w.routed_scaling_factor_param, mx::float32), {num_experts});
        Array sel_scale = mx::take(scale_p, expert_ids, 0);
        weights = mx::multiply(s_norm, sel_scale);
    } else {
        weights = mx::multiply(s_norm, Array(cfg.routed_scaling_factor, mx::float32));
    }
    return {expert_ids, weights, s};
}

// Project x through a native 3D MXFP4 expert bank for selected expert_ids [M, top_k].
// Always pre-gathers x in sorted expert order and passes lhs_indices = std::nullopt
// with sorted_indices = true so MLX stays on the batched RHS gather_qmm kernel.
inline Array mxfp4_expert_bank_project(const Array& x,
                                       const Mxfp4ExpertBank3D& bank,
                                       const Array& expert_ids,
                                       std::optional<mx::Dtype> out_dtype = std::nullopt) {
    if (expert_ids.ndim() != 2) {
        throw std::invalid_argument("mxfp4_expert_bank_project: expert_ids must be 2D [M, top_k]");
    }
    const int m = expert_ids.shape(0);
    const int top_k = expert_ids.shape(1);
    const int n_routes = m * top_k;
    if (x.ndim() != 2 && x.ndim() != 3) {
        throw std::invalid_argument("mxfp4_expert_bank_project: x must be [M, D] or [M, top_k, D]");
    }
    if (x.shape(0) != m || x.shape(-1) != bank.in_dim) {
        throw std::invalid_argument("mxfp4_expert_bank_project: x shape does not match bank");
    }
    if (x.ndim() == 3 && x.shape(1) != top_k) {
        throw std::invalid_argument("mxfp4_expert_bank_project: x top_k mismatch");
    }

    Array e_flat = mx::reshape(mx::astype(expert_ids, mx::uint32), {n_routes});
    Array order = mx::argsort(e_flat);
    Array sorted_e = mx::take(e_flat, order, 0);

    Array x_sorted = (x.ndim() == 2)
        ? mx::reshape(
              mx::take(x, mx::floor_divide(mx::astype(order, mx::int32), Array(top_k, mx::int32)), 0),
              {n_routes, 1, bank.in_dim})
        : mx::reshape(
              mx::take(mx::reshape(x, {n_routes, bank.in_dim}), order, 0),
              {n_routes, 1, bank.in_dim});

    Array y_sorted = mx::gather_qmm(
        x_sorted,
        bank.packed,
        bank.scales,
        std::nullopt,
        std::nullopt,
        sorted_e,
        true,
        bank.group_size,
        bank.bits,
        "mxfp4",
        std::nullopt,
        true);

    Array inv_order = mx::argsort(order);
    Array y_flat = mx::take(mx::squeeze(y_sorted, 1), inv_order, 0);
    Array y = mx::reshape(y_flat, {m, top_k, bank.out_dim});
    const mx::Dtype target = out_dtype.value_or(x.dtype());
    return y.dtype() == target ? y : mx::astype(y, target);
}

// Full ERNIE 5.5 Latent MoE forward pass:
//   z = W_fc1 x
//   E_i(z) = w2_i(SiTU_GLU(w1_i(z), w3_i(z)))
//   y = W_fc2(RMSNorm(sum_i a_i E_i(z))) + E_shared(x)
// Sorts routes once across w1, w3, and w2 to keep adjacent reads on the same expert.
inline Array latent_moe_forward(const Array& x,
                                const LatentMoeWeights& w,
                                const Ernie55Config& cfg,
                                bool exact_lanes = true) {
    const int m = x.shape(0);
    const int top_k = cfg.num_experts_per_tok;
    const int n_routes = m * top_k;

    MoeRouteOutput route = ernie55_moe_route(x, w, cfg, exact_lanes);
    Array z = ernie55_linear(x, w.fc1_latent_proj, exact_lanes, x.dtype());

    Array e_flat = mx::reshape(route.expert_ids, {n_routes});
    Array order = mx::argsort(e_flat);
    Array sorted_e = mx::take(e_flat, order, 0);
    Array tok_idx = mx::floor_divide(mx::astype(order, mx::int32), Array(top_k, mx::int32));
    Array z_sorted = mx::reshape(mx::take(z, tok_idx, 0), {n_routes, 1, cfg.moe_latent_size});

    // Keep the row-vector reduction in exact mode. The sorted matrix route may
    // select a different reduction order when an expert receives more rows.
    const bool sorted_matrix = !exact_lanes;
    Array g_sorted = mx::gather_qmm(
        z_sorted,
        w.w1_bank.packed,
        w.w1_bank.scales,
        std::nullopt,
        std::nullopt,
        sorted_e,
        true,
        w.w1_bank.group_size,
        w.w1_bank.bits,
        "mxfp4",
        std::nullopt,
        sorted_matrix);
    Array u_sorted = mx::gather_qmm(
        z_sorted,
        w.w3_bank.packed,
        w.w3_bank.scales,
        std::nullopt,
        std::nullopt,
        sorted_e,
        true,
        w.w3_bank.group_size,
        w.w3_bank.bits,
        "mxfp4",
        std::nullopt,
        sorted_matrix);
    Array act_sorted = situ_glu(
        g_sorted, u_sorted, cfg.activation_situ_beta, cfg.activation_situ_linear_beta, z.dtype());
    Array e_sorted = mx::gather_qmm(
        act_sorted,
        w.w2_bank.packed,
        w.w2_bank.scales,
        std::nullopt,
        std::nullopt,
        sorted_e,
        true,
        w.w2_bank.group_size,
        w.w2_bank.bits,
        "mxfp4",
        std::nullopt,
        sorted_matrix);

    Array inv_order = mx::argsort(order);
    Array e_out = mx::reshape(
        mx::take(mx::squeeze(e_sorted, 1), inv_order, 0),
        {m, top_k, cfg.moe_latent_size});

    Array routed_latent = mx::sum(
        mx::multiply(mx::astype(e_out, mx::float32), mx::expand_dims(route.weights, -1)), 1);
    Array routed_latent_t = mx::astype(routed_latent, x.dtype());
    if (cfg.latent_moe_use_norm) {
        routed_latent_t = mx::fast::rms_norm(routed_latent_t, w.latent_norm, cfg.rms_norm_eps);
    }
    Array routed_y = ernie55_linear(
        routed_latent_t, w.fc2_latent_proj, exact_lanes, x.dtype());

    // Shared expert runs on original 4096-d hidden input without latent norm.
    Array sg = ernie55_linear(x, w.shared_w1, exact_lanes, x.dtype());
    Array su = ernie55_linear(x, w.shared_w3, exact_lanes, x.dtype());
    Array sh = situ_glu(sg, su, cfg.activation_situ_beta, cfg.activation_situ_linear_beta, x.dtype());
    Array shared_y = ernie55_linear(sh, w.shared_w2, exact_lanes, x.dtype());

    Array total = mx::add(mx::astype(routed_y, mx::float32), mx::astype(shared_y, mx::float32));
    return total.dtype() == x.dtype() ? total : mx::astype(total, x.dtype());
}

// Grouped WO-A projection for HCA: splits [N, 64, 512] or [N, 8, 4096] into
// o_groups contiguous slices of group_in_dim, projects each with its own block,
// and concatenates to [N, o_groups * group_out_dim].
inline Array grouped_wo_a_project(const Array& x,
                                  const GroupedLinearWeight& w,
                                  bool exact_lanes = true,
                                  std::optional<mx::Dtype> out_dtype = std::nullopt) {
    if (w.num_groups <= 0 || static_cast<int>(w.groups.size()) != w.num_groups) {
        throw std::invalid_argument("grouped_wo_a_project: invalid GroupedLinearWeight");
    }
    const int n = x.shape(0);
    const int total_in = w.num_groups * w.group_in_dim;
    int flat_in = 1;
    for (int d = 1; d < static_cast<int>(x.ndim()); ++d) {
        flat_in *= x.shape(d);
    }
    if (flat_in != total_in) {
        throw std::invalid_argument("grouped_wo_a_project: input width mismatch");
    }

    Array x_grouped = mx::reshape(x, {n, w.num_groups, w.group_in_dim});
    const mx::Dtype target = out_dtype.value_or(x.dtype());
    std::vector<Array> parts;
    parts.reserve(static_cast<size_t>(w.num_groups));
    for (int g = 0; g < w.num_groups; ++g) {
        Array x_g = mx::squeeze(
            mx::slice(x_grouped, {0, g, 0}, {n, g + 1, w.group_in_dim}), 1);
        parts.push_back(ernie55_linear(x_g, w.groups[static_cast<size_t>(g)],
                                                    exact_lanes, target));
    }
    return mx::concatenate(parts, -1);
}

// Stock MLX MultiMax reference:
//   out = l + t0*relu(r0 - l) + t1*relu(l - r1) + t2*relu(r2 - l)^2 + t3*relu(l - r3)^2
// Every term uses the original logits l in FP32.
inline Array multimax_apply_stock(const Array& logits, const MultiMaxWeights& w) {
    Array lf = mx::astype(logits, mx::float32);
    Array rf = mx::reshape(mx::astype(w.ranges, mx::float32), {4});
    Array tf = mx::reshape(mx::astype(w.ts, mx::float32), {4});
    Array zero(0.0f, mx::float32);

    Array r0 = mx::slice(rf, {0}, {1});
    Array r1 = mx::slice(rf, {1}, {2});
    Array r2 = mx::slice(rf, {2}, {3});
    Array r3 = mx::slice(rf, {3}, {4});
    Array t0 = mx::slice(tf, {0}, {1});
    Array t1 = mx::slice(tf, {1}, {2});
    Array t2 = mx::slice(tf, {2}, {3});
    Array t3 = mx::slice(tf, {3}, {4});

    Array d0 = mx::maximum(mx::subtract(r0, lf), zero);
    Array d1 = mx::maximum(mx::subtract(lf, r1), zero);
    Array d2 = mx::maximum(mx::subtract(r2, lf), zero);
    Array d3 = mx::maximum(mx::subtract(lf, r3), zero);

    Array out = mx::add(lf, mx::multiply(t0, d0));
    out = mx::add(out, mx::multiply(t1, d1));
    out = mx::add(out, mx::multiply(t2, mx::multiply(d2, d2)));
    out = mx::add(out, mx::multiply(t3, mx::multiply(d3, d3)));
    return out.dtype() == logits.dtype() ? out : mx::astype(out, logits.dtype());
}

// Single-pass GPU Metal kernel for MultiMax that avoids materializing
// intermediate [N, vocab_size] tensors while matching multimax_apply_stock at 0 ULP.
inline Array multimax_apply(const Array& logits, const MultiMaxWeights& w) {
    if (w.ranges.size() != 4 || w.ts.size() != 4) {
        throw std::invalid_argument("multimax_apply: ranges and ts must have 4 elements");
    }
    if (logits.size() == 0) {
        return logits;
    }
    if (logits.dtype() != mx::float32 && logits.dtype() != mx::bfloat16) {
        return multimax_apply_stock(logits, w);
    }

    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_multimax",
        {"logits", "ranges", "ts", "n_elems"},
        {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint gid = thread_position_in_grid.x;
        if (gid >= uint(n_elems)) return;
        const float l = float(logits[gid]);
        const float d0 = max(ranges[0] - l, 0.0f);
        const float d1 = max(l - ranges[1], 0.0f);
        const float d2 = max(ranges[2] - l, 0.0f);
        const float d3 = max(l - ranges[3], 0.0f);
        float y = l + ts[0] * d0;
        y = y + ts[1] * d1;
        y = y + ts[2] * (d2 * d2);
        y = y + ts[3] * (d3 * d3);
        out[gid] = static_cast<T>(y);
        )metal");

    Array lc = mx::contiguous(logits);
    Array rf = mx::contiguous(mx::reshape(mx::astype(w.ranges, mx::float32), {4}));
    Array tf = mx::contiguous(mx::reshape(mx::astype(w.ts, mx::float32), {4}));
    const int64_t total = static_cast<int64_t>(lc.size());
    if (total > INT32_MAX) {
        return multimax_apply_stock(logits, w);
    }
    const int32_t n_elems = static_cast<int32_t>(total);
    const uint32_t gx = ((static_cast<uint32_t>(n_elems) + 255u) / 256u) * 256u;
    Array flat_out = kernel(
        {lc, rf, tf, Array(n_elems, mx::int32)},
        {{n_elems}},
        {lc.dtype()},
        {gx, 1u, 1u},
        {256u, 1u, 1u},
        {{"T", lc.dtype()}},
        std::nullopt, false, {})[0];
    return mx::reshape(flat_out, logits.shape());
}

}  // namespace vf::ernie55
