#pragma once

// Inkling-2 DSpark 3-layer draft model and rank-256 Markov RNN head.
// Uses RoPE (theta = 1e6), Pre-RoPE SWA-1024 (L0, L2) and SWA-16384 (L1),
// Split-K BF16 non-causal attention (zero FP32 KV copy or GQA broadcast),
// zero-sync GPU Markov RNN loop, and 2-pass monotonic fused fold_w argmax kernel.

#include "inkling2_attention.hpp"
#include "inkling2_fused.hpp"
#include "inkling2_load.hpp"
#include "precision.hpp"

#include <mlx/config.h>
#include <mlx/mlx.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace vf::inkling2 {

struct MtpDraftResult {
    std::vector<int32_t> draft_tokens;  // length block_size - 1
    Array base_logits;                  // [block_size - 1, unpadded_vocab_size] F32

    MtpDraftResult() : base_logits(Array(0.0f)) {}
};

struct MtpVerifyResult {
    std::vector<int32_t> argmax;
    std::vector<int32_t> emitted;
    int accepted_drafts = 0;
    int kept_inputs = 0;
};

// Apply standard half-split RoPE to [T, H, D] BF16 at positions start_pos..start_pos+T-1.
inline Array mtp_apply_rope(const Array& x, int start_pos, float rope_theta) {
    const int head_dim = x.shape(2);
    // mx::fast::rope expects [B, H, T, D].
    Array xt = mx::expand_dims(mx::transpose(x, {1, 0, 2}), 0);
    Array rot = mx::fast::rope(xt, head_dim, false, rope_theta, 1.0f, start_pos);
    return mx::transpose(mx::squeeze(rot, 0), {1, 0, 2});
}

// Rotate a unit vector in each half-split plane to get the stock FP32 coefficients.
inline Array mtp_rope_coefficients(int rows, int head_dim, int offset, float theta) {
    const mx::Shape half{1, 1, head_dim / 2};
    const auto basis = mx::concatenate(
        {mx::ones(half, mx::float32), mx::zeros(half, mx::float32)}, 2);
    return mtp_apply_rope(mx::broadcast_to(basis, {rows, 1, head_dim}), offset, theta);
}

inline Array mtp_context_attention(const Array& q, const Array& k, const Array& v,
                                   const SwaRingKvCache& ring, int block_pos, float theta) {
    const int end = ring.length();
    const int begin = std::max(0, end - ring.window_size());
    // Keep the original RoPE coordinates through the draft's long window.
    const int origin = block_pos <= kMtpLongWindow ? 0 : begin;
    const int offset = block_pos - origin;
    const int head_dim = ring.head_dim();
    const Array coeff = end == begin ? mx::zeros({0, 1, head_dim}, mx::float32)
                                    : mtp_rope_coefficients(end - begin, head_dim, begin - origin, theta);
    return inkling2_mtp_attention_ring(
        mtp_apply_rope(q, offset, theta), mtp_apply_rope(k, offset, theta), v, ring, coeff, begin);
}

// Inject captured target hidden states [target_layer_ids = 5, 23, 41, 48] into
// the three MTP context rings. Keys stay unrotated until the draft reads them.
inline void inject_mtp_context_kv(const Inkling2Model& model,
                                  Inkling2Session& session,
                                  const std::vector<Array>& target_hiddens,
                                  int /*start_pos*/,
                                  bool exact_lanes) {
    if (!model.mtp || target_hiddens.size() != 4) {
        return;
    }
    const auto& cfg = model.config;
    const auto& mtp = *model.mtp;
    const int t_len = target_hiddens[0].shape(0);
    if (t_len <= 0) {
        return;
    }

    const float* alpha_ptr = mtp.fuse_alpha.data();

    for (int l = 0; l < cfg.mtp_num_layers; ++l) {
        const auto& ml = mtp.layers[static_cast<size_t>(l)];
        Array mixed = mx::astype(target_hiddens[0], mx::float32) *
                      Array(alpha_ptr[l * 4 + 0], mx::float32);
        for (int s = 1; s < 4; ++s) {
            mixed = mixed + mx::astype(target_hiddens[static_cast<size_t>(s)], mx::float32) *
                            Array(alpha_ptr[l * 4 + s], mx::float32);
        }
        Array ctx = rms_norm_v2(mixed, ml.dflare_norm, cfg.rms_norm_eps);
        Array k_flat = linear_project(ctx, ml.k_proj_ctx, exact_lanes, mx::bfloat16);
        Array v_flat = linear_project(ctx, ml.v_proj_ctx, exact_lanes, mx::bfloat16);

        Array k_h = rms_norm_v2(
            mx::reshape(k_flat, {t_len, cfg.num_key_value_heads, cfg.head_dim}),
            ml.k_norm_ctx, cfg.rms_norm_eps);
        Array v_h = mx::reshape(v_flat, {t_len, cfg.num_key_value_heads, cfg.head_dim});
        session.mtp_kv(l).append(k_h, v_h);
    }
}

// Non-causal GQA attention for MTP block queries [B, H_q, D] over KV chunks.
// Delegates directly to the unified Split-K BF16 kernel (zero FP32 KV copy or GQA broadcast).
inline Array mtp_noncausal_attention(const Array& q,
                                     const std::vector<std::pair<Array, Array>>& kv_chunks,
                                     int num_q_heads, int num_kv_heads, int head_dim) {
    return inkling2_mtp_attention_splitk(q, kv_chunks, num_q_heads, num_kv_heads, head_dim);
}

// 2-Pass monotonic fused argmax kernel for Markov RNN step:
// computes argmax_v (base_k[v] + fold_b[v] + dot(latent, fold_w[v])) with lowest-ID
// tie-breaking. Because softcap * tanh(x / softcap) is strictly increasing on finite reals,
// argmax of the raw sum is 0-ULP identical to argmax of the softcapped logits, avoiding
// [200058] DRAM writeback and tanh evaluation.
inline Array inkling2_markov_fused_argmax_metal(const Array& base_k,
                                                const Array& fold_b,
                                                const Array& latent_bf16,
                                                const Array& fold_w) {
    static const auto pass1 = vf::metal_kernel(
        "vf_inkling2_markov_argmax_p1",
        {"base_k", "fold_b", "latent", "fold_w", "dims"},
        {"block_val", "block_idx"},
        R"metal(
        const int vocab = dims[0];
        const int rank = dims[1];
        const int n_blocks = dims[2];

        const int lid = int(thread_index_in_simdgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int tid = sg * 32 + lid;
        const int block = int(threadgroup_position_in_grid.x);
        if (block >= n_blocks) return;

        // Cache latent [rank] in TG SRAM (rank <= 512 => <= 2 KiB).
        threadgroup float tg_lat[512];
        for (int r = tid; r < rank; r += 128) {
            tg_lat[r] = float(latent[r]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Each simdgroup evaluates one vocab row per step using 32 lanes across rank.
        float best_v = -INFINITY;
        int best_i = vocab;
        const int step = n_blocks * 4;
        for (int v = block * 4 + sg; v < vocab; v += step) {
            const device bfloat16_t* w_row = fold_w + size_t(v) * rank;
            float acc = 0.0f;
            if constexpr (VECTOR) {
                for (int r = lid * 4; r < rank; r += 128) {
                    const float4 wq = read_quad(w_row + r);
                    const float4 lq = float4(tg_lat[r + 0], tg_lat[r + 1],
                                             tg_lat[r + 2], tg_lat[r + 3]);
                    acc += dot(lq, wq);
                }
            } else {
                for (int r = lid; r < rank; r += 32) {
                    acc += tg_lat[r] * float(w_row[r]);
                }
            }
            const float delta = simd_sum(acc);
            if (lid == 0) {
                const float score = base_k[v] + fold_b[v] + delta;
                if (score > best_v || (score == best_v && v < best_i)) {
                    best_v = score;
                    best_i = v;
                }
            }
        }

        threadgroup float sg_val[4];
        threadgroup int sg_idx[4];
        if (lid == 0) {
            sg_val[sg] = best_v;
            sg_idx[sg] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            float bv = sg_val[0];
            int bi = sg_idx[0];
            for (int s = 1; s < 4; ++s) {
                const float sv = sg_val[s];
                const int si = sg_idx[s];
                if (sv > bv || (sv == bv && si < bi)) {
                    bv = sv;
                    bi = si;
                }
            }
            block_val[block] = bv;
            block_idx[block] = bi;
        }
        )metal",
        kQuadHelperHeader, true);

    static const auto pass2 = vf::metal_kernel(
        "vf_inkling2_markov_argmax_p2",
        {"block_val", "block_idx", "dims"},
        {"out_tok"},
        R"metal(
        const int n_blocks = dims[0];
        const int tid = int(thread_index_in_threadgroup);
        threadgroup float tg_v[256];
        threadgroup int tg_i[256];
        tg_v[tid] = (tid < n_blocks) ? block_val[tid] : -INFINITY;
        tg_i[tid] = (tid < n_blocks) ? block_idx[tid] : 0x7fffffff;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                const float v1 = tg_v[tid + stride];
                const int i1 = tg_i[tid + stride];
                if (v1 > tg_v[tid] || (v1 == tg_v[tid] && i1 < tg_i[tid])) {
                    tg_v[tid] = v1;
                    tg_i[tid] = i1;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) {
            out_tok[0] = tg_i[0];
        }
        )metal",
        "", true);

    const int vocab = fold_w.shape(0);
    const int rank = fold_w.shape(1);
    if (rank > 512) {
        throw std::invalid_argument("Inkling2 Markov fused argmax supports rank <= 512");
    }
    const int n_blocks = std::min(256, std::max(1, (vocab + 3) / 4));
    const bool vector = (rank % 4) == 0;
    const int32_t dims1_buf[] = {vocab, rank, n_blocks};
    Array dims1(dims1_buf, {3}, mx::int32);
    Array bk_1d = mx::reshape(base_k, {vocab});
    Array fb_1d = mx::reshape(fold_b, {vocab});
    Array lat_1d = mx::reshape(latent_bf16, {rank});
    Array fw_c = fold_w.flags().row_contiguous ? fold_w : mx::contiguous(fold_w);

    auto p1 = pass1({bk_1d, fb_1d, lat_1d, fw_c, dims1},
                    {{n_blocks}, {n_blocks}}, {mx::float32, mx::int32},
                    {n_blocks * 128, 1, 1}, {128, 1, 1},
                    {{"VECTOR", vector}}, std::nullopt, false, {});
    const int32_t dims2_buf[] = {n_blocks};
    Array dims2(dims2_buf, {1}, mx::int32);
    return pass2({p1[0], p1[1], dims2}, {{1}}, {mx::int32},
                 {256, 1, 1}, {256, 1, 1}, {}, std::nullopt, false, {})[0];
}

// Run DSpark 3-layer draft forward + zero-sync Markov RNN head to propose block_size - 1 tokens.
inline MtpDraftResult forward_mtp_propose(const Inkling2Model& model,
                                          const Inkling2Session& session,
                                          int32_t anchor_id,
                                          vf::precision::Plan plan = vf::precision::exact) {
    vf::precision::check(plan);
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    if (anchor_id < 0 || anchor_id >= model.config.unpadded_vocab_size) {
        throw std::out_of_range("Inkling 2 MTP anchor is outside the unpadded vocabulary");
    }
    if (!model.mtp) {
        throw std::invalid_argument("Inkling2 model has no MTP weights loaded");
    }
    if (!session.has_last_target_hiddens() || session.last_target_hiddens().size() != 4) {
        throw std::logic_error("Inkling2 MTP propose requires captured target hidden states");
    }

    const auto& cfg = model.config;
    const auto& mtp = *model.mtp;
    const int b_len = cfg.mtp_block_size;
    const int d = cfg.hidden_size;
    const int block_pos = session.position();

    // Draft block input: slot 0 = embed_norm(embed[anchor_id]), slots 1..B-1 = mask_embed.
    Array anchor_idx(&anchor_id, {1}, mx::int32);
    Array anchor_emb = rms_norm_v2(mx::take(model.embed, anchor_idx, 0), model.embed_norm, cfg.rms_norm_eps);
    Array masks = mx::broadcast_to(mx::reshape(mtp.mask_embed, {1, d}), {b_len - 1, d});
    Array h = mx::concatenate({anchor_emb, masks}, 0);

    for (int l = 0; l < cfg.mtp_num_layers; ++l) {
        const auto& ml = mtp.layers[static_cast<size_t>(l)];
        Array h_norm = rms_norm_v2(h, ml.input_layernorm, cfg.rms_norm_eps);

        Array q = rms_norm_v2(
            mx::reshape(linear_project(h_norm, ml.q_proj, true, mx::bfloat16),
                        {b_len, cfg.num_attention_heads, cfg.head_dim}),
            ml.q_norm, cfg.rms_norm_eps);
        Array k_blk = rms_norm_v2(
            mx::reshape(linear_project(h_norm, ml.k_proj, true, mx::bfloat16),
                        {b_len, cfg.num_key_value_heads, cfg.head_dim}),
            ml.k_norm, cfg.rms_norm_eps);
        Array v_blk = mx::reshape(linear_project(h_norm, ml.v_proj, true, mx::bfloat16),
                                  {b_len, cfg.num_key_value_heads, cfg.head_dim});

        Array attn_h = mtp_context_attention(q, k_blk, v_blk, session.mtp_kv(l).swa_ring,
                                              block_pos, cfg.mtp_rope_theta);
        Array attn_out = linear_project(
            mx::reshape(attn_h, {b_len, cfg.q_dim()}), ml.o_proj, true, mx::bfloat16);
        h = mx::astype(mx::astype(h, mx::float32) + mx::astype(attn_out, mx::float32), mx::bfloat16);

        Array post_norm = rms_norm_v2(h, ml.post_attention_layernorm, cfg.rms_norm_eps);
        Array g_f = mx::astype(linear_project(post_norm, ml.gate_proj, true, mx::bfloat16), mx::float32);
        Array u_f = mx::astype(linear_project(post_norm, ml.up_proj, true, mx::bfloat16), mx::float32);
        Array mlp_act = mx::astype((g_f * mx::sigmoid(g_f)) * u_f, mx::bfloat16);
        Array mlp_out = linear_project(mlp_act, ml.down_proj, true, mx::bfloat16);
        h = mx::astype(mx::astype(h, mx::float32) + mx::astype(mlp_out, mx::float32), mx::bfloat16);
    }

    Array h_draft = rms_norm_v2(h, mtp.norm, cfg.rms_norm_eps);
    // Only rows 1..b_len-1 are used by the Markov RNN (saves 12.5% on unembed).
    Array h_draft_tail = mx::slice(h_draft, {1, 0}, {b_len, d});
    Array base_logits = linear_project(h_draft_tail, model.unembed, true, mx::float32);

    // Markov RNN head: precomputed fuse_alpha[3] mixes the 4 last target hidden states.
    const float* rnn_alpha = mtp.fuse_alpha.data() + 3 * 4;
    const auto& last_h = session.last_target_hiddens();
    Array f_mix = mx::astype(last_h[0], mx::float32) * Array(rnn_alpha[0], mx::float32);
    for (int s = 1; s < 4; ++s) {
        f_mix = f_mix + mx::astype(last_h[static_cast<size_t>(s)], mx::float32) *
                        Array(rnn_alpha[s], mx::float32);
    }
    Array f_rnn = rms_norm_v2(f_mix, mtp.markov_dflare_norm, cfg.rms_norm_eps);  // [1, D]

    const int rank = cfg.mtp_markov_rank;
    Array s_rnn = mx::zeros({1, rank}, mx::float32);
    Array rnn_bias = mx::reshape(mx::astype(mtp.markov_rnn_proj_bias, mx::float32), {1, 3 * rank});

    // Zero-sync GPU loop: chain prev_tok_arr directly without per-step mx::eval.
    Array prev_tok_arr = anchor_idx;
    std::vector<Array> draft_args;
    draft_args.reserve(static_cast<size_t>(b_len - 1));

    for (int k = 1; k < b_len; ++k) {
        Array w1_tok = mx::take(mtp.markov_w1, prev_tok_arr, 0);  // [1, rank] BF16
        Array hk = mx::slice(h_draft_tail, {k - 1, 0}, {k, d});   // [1, D] BF16
        Array inp = mx::concatenate({mx::astype(s_rnn, mx::bfloat16), w1_tok, hk, f_rnn}, -1);
        Array proj = linear_project(inp, mtp.markov_rnn_proj_weight, true, mx::float32) + rnn_bias;

        Array g_part = mx::slice(proj, {0, 0}, {1, rank});
        Array c_part = mx::slice(proj, {0, rank}, {1, 2 * rank});
        Array o_part = mx::slice(proj, {0, 2 * rank}, {1, 3 * rank});

        Array gate = mx::sigmoid(g_part);
        s_rnn = gate * s_rnn + (Array(1.0f, mx::float32) - gate) * mx::tanh(c_part);
        Array latent = mx::astype(mx::tanh(o_part), mx::bfloat16);

        Array base_k = mx::slice(base_logits, {k - 1, 0}, {k, cfg.unpadded_vocab_size});
        prev_tok_arr = inkling2_markov_fused_argmax_metal(base_k, mtp.fold_b, latent, mtp.fold_w);
        draft_args.push_back(prev_tok_arr);
    }

    Array all_drafts = mx::concatenate(draft_args, 0);
    mx::eval(all_drafts);
    const int32_t* dptr = all_drafts.data<int32_t>();

    MtpDraftResult res;
    res.base_logits = base_logits;
    res.draft_tokens.assign(dptr, dptr + (b_len - 1));
    return res;
}

}  // namespace vf::inkling2
