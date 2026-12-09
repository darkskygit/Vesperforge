#pragma once

// Inkling-2 DSpark 3-layer draft model and rank-256 Markov RNN head.
// Uses RoPE (theta = 1e6), hybrid SWA-1024 (L0, L2) + 4096-row paged Global (L1),
// non-causal block attention over [ctx_kv, block_kv], and pre-folded readout head.

#include "inkling2_attention.hpp"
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
    Array base_logits;                  // [block_size, unpadded_vocab_size] F32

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

// Inject captured target hidden states [target_layer_ids = 5, 23, 41, 48] into
// the 3 MTP layers' context KV caches (L0/L2 SWA-1040 ring, L1 4096-row paged pool).
inline void inject_mtp_context_kv(const Inkling2Model& model,
                                  Inkling2Session& session,
                                  const std::vector<Array>& target_hiddens,
                                  int start_pos,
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

    const auto& alpha = mtp.fuse_alpha;

    for (int l = 0; l < cfg.mtp_num_layers; ++l) {
        const auto& ml = mtp.layers[static_cast<size_t>(l)];
        Array mixed = mx::astype(target_hiddens[0], mx::float32) *
                      Array(alpha[l * 4 + 0], mx::float32);
        for (int s = 1; s < 4; ++s) {
            mixed = mixed + mx::astype(target_hiddens[static_cast<size_t>(s)], mx::float32) *
                            Array(alpha[l * 4 + s], mx::float32);
        }
        Array ctx = rms_norm(mixed, ml.dflare_norm, cfg.rms_norm_eps);
        Array k_flat = linear_project(ctx, ml.k_proj_ctx, exact_lanes, mx::bfloat16);
        Array v_flat = linear_project(ctx, ml.v_proj_ctx, exact_lanes, mx::bfloat16);

        Array k_h = rms_norm(
            mx::reshape(k_flat, {t_len, cfg.num_key_value_heads, cfg.head_dim}),
            ml.k_norm_ctx, cfg.rms_norm_eps);
        k_h = mtp_apply_rope(k_h, start_pos, cfg.mtp_rope_theta);
        Array v_h = mx::reshape(v_flat, {t_len, cfg.num_key_value_heads, cfg.head_dim});
        session.mtp_kv(l).append(k_h, v_h);
    }
}

// Non-causal GQA attention for MTP block queries [B, H_q, D] over a sequence of
// KV chunks (pages or SWA ring window + current draft block) using FP32 online softmax.
// Reshapes Q to [H_kv, gqa_ratio * B, D] to avoid 3x GQA KV broadcast copies, and
// pipelines async_eval / eval across pages to keep 1M context memory bounded.
inline Array mtp_noncausal_attention(const Array& q,
                                     const std::vector<std::pair<Array, Array>>& kv_chunks,
                                     int num_q_heads, int num_kv_heads, int head_dim) {
    const int b_len = q.shape(0);
    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int q_rows = gqa_ratio * b_len;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    // [B, H_kv, gqa_ratio, D] -> [H_kv, gqa_ratio, B, D] -> [H_kv, gqa_ratio * B, D].
    Array q_f = mx::reshape(
        mx::transpose(mx::reshape(mx::astype(q, mx::float32), {b_len, num_kv_heads, gqa_ratio, head_dim}),
                      {1, 2, 0, 3}),
        {num_kv_heads, q_rows, head_dim});

    Array m_run = mx::full({num_kv_heads, q_rows, 1}, -1e30f, mx::float32);
    Array l_run = mx::zeros({num_kv_heads, q_rows, 1}, mx::float32);
    Array acc = mx::zeros({num_kv_heads, q_rows, head_dim}, mx::float32);

    const bool pipeline = kv_chunks.size() > 2;
    std::vector<Array> prev_eval;

    for (size_t idx = 0; idx < kv_chunks.size(); ++idx) {
        const auto& [k_chunk, v_chunk] = kv_chunks[idx];
        const int k_len = k_chunk.shape(0);
        if (k_len <= 0) {
            continue;
        }
        // [K, H_kv, D] -> [H_kv, K, D] FP32 with zero GQA head broadcast.
        Array k_h = mx::transpose(mx::astype(k_chunk, mx::float32), {1, 0, 2});
        Array v_h = mx::transpose(mx::astype(v_chunk, mx::float32), {1, 0, 2});

        Array scores = mx::matmul(q_f, mx::transpose(k_h, {0, 2, 1})) * Array(scale, mx::float32);
        Array m_blk = mx::max(scores, -1, true);
        Array m_new = mx::maximum(m_run, m_blk);
        Array alpha = mx::exp(m_run - m_new);
        Array probs = mx::exp(scores - m_new);
        l_run = l_run * alpha + mx::sum(probs, -1, true);
        acc = acc * alpha + mx::matmul(probs, v_h);
        m_run = m_new;

        if (pipeline && idx + 1 < kv_chunks.size()) {
            std::vector<Array> cur_eval = {m_run, l_run, acc};
            mx::async_eval(cur_eval);
            if (!prev_eval.empty()) {
                mx::eval(prev_eval);
            }
            prev_eval = std::move(cur_eval);
        }
    }
    if (!prev_eval.empty()) {
        mx::eval(prev_eval);
    }

    Array out = acc / mx::maximum(l_run, Array(1e-20f, mx::float32));
    Array out_4d = mx::transpose(
        mx::reshape(out, {num_kv_heads, gqa_ratio, b_len, head_dim}),
        {2, 0, 1, 3});
    return mx::astype(mx::reshape(out_4d, {b_len, num_q_heads, head_dim}), mx::bfloat16);
}

// Run DSpark 3-layer draft forward + Markov RNN head to propose block_size - 1 tokens.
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
    Array anchor_emb = rms_norm(mx::take(model.embed, anchor_idx, 0), model.embed_norm, cfg.rms_norm_eps);
    Array masks = mx::broadcast_to(mx::reshape(mtp.mask_embed, {1, d}), {b_len - 1, d});
    Array h = mx::concatenate({anchor_emb, masks}, 0);

    for (int l = 0; l < cfg.mtp_num_layers; ++l) {
        const auto& ml = mtp.layers[static_cast<size_t>(l)];
        Array h_norm = rms_norm(h, ml.input_layernorm, cfg.rms_norm_eps);

        Array q = rms_norm(
            mx::reshape(linear_project(h_norm, ml.q_proj, true, mx::bfloat16),
                        {b_len, cfg.num_attention_heads, cfg.head_dim}),
            ml.q_norm, cfg.rms_norm_eps);
        Array k_blk = rms_norm(
            mx::reshape(linear_project(h_norm, ml.k_proj, true, mx::bfloat16),
                        {b_len, cfg.num_key_value_heads, cfg.head_dim}),
            ml.k_norm, cfg.rms_norm_eps);
        Array v_blk = mx::reshape(linear_project(h_norm, ml.v_proj, true, mx::bfloat16),
                                  {b_len, cfg.num_key_value_heads, cfg.head_dim});

        q = mtp_apply_rope(q, block_pos, cfg.mtp_rope_theta);
        k_blk = mtp_apply_rope(k_blk, block_pos, cfg.mtp_rope_theta);

        std::vector<std::pair<Array, Array>> kv_chunks;
        const auto& mkv = session.mtp_kv(l);
        if (mkv.is_global) {
            const int total = mkv.global_pool.length();
            for (size_t p = 0; p < mkv.global_pool.page_count(); ++p) {
                const int rows = mkv.global_pool.page_valid_rows(p, total);
                if (rows <= 0) break;
                kv_chunks.push_back(mkv.global_pool.read_page(p, rows));
            }
        } else {
            const int total = mkv.swa_ring.length();
            if (total > 0) {
                kv_chunks.push_back(mkv.swa_ring.read_window(total));
            }
        }
        kv_chunks.emplace_back(k_blk, v_blk);

        Array attn_h = mtp_noncausal_attention(
            q, kv_chunks, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim);
        Array attn_out = linear_project(
            mx::reshape(attn_h, {b_len, cfg.q_dim()}), ml.o_proj, true, mx::bfloat16);
        h = mx::astype(mx::astype(h, mx::float32) + mx::astype(attn_out, mx::float32), mx::bfloat16);

        Array post_norm = rms_norm(h, ml.post_attention_layernorm, cfg.rms_norm_eps);
        Array g_f = mx::astype(linear_project(post_norm, ml.gate_proj, true, mx::bfloat16), mx::float32);
        Array u_f = mx::astype(linear_project(post_norm, ml.up_proj, true, mx::bfloat16), mx::float32);
        Array mlp_act = mx::astype((g_f * mx::sigmoid(g_f)) * u_f, mx::bfloat16);
        Array mlp_out = linear_project(mlp_act, ml.down_proj, true, mx::bfloat16);
        h = mx::astype(mx::astype(h, mx::float32) + mx::astype(mlp_out, mx::float32), mx::bfloat16);
    }

    Array h_draft = rms_norm(h, mtp.norm, cfg.rms_norm_eps);
    Array base_logits = linear_project(h_draft, model.unembed, true, mx::float32);

    // Markov RNN head: fuse_alpha[3] mixes the 4 last target hidden states.
    const auto& alpha = mtp.fuse_alpha;
    const auto& last_h = session.last_target_hiddens();
    Array f_mix = mx::astype(last_h[0], mx::float32) * Array(alpha[12], mx::float32);
    for (int s = 1; s < 4; ++s) {
        f_mix = f_mix + mx::astype(last_h[static_cast<size_t>(s)], mx::float32) *
                        Array(alpha[12 + s], mx::float32);
    }
    Array f_rnn = rms_norm(f_mix, mtp.markov_dflare_norm, cfg.rms_norm_eps);  // [1, D]

    const int rank = cfg.mtp_markov_rank;
    const float softcap = cfg.final_logit_softcapping;
    Array s_rnn = mx::zeros({1, rank}, mx::float32);
    Array rnn_bias = mx::reshape(mx::astype(mtp.markov_rnn_proj_bias, mx::float32), {1, 3 * rank});
    Array fold_b = mx::reshape(mtp.fold_b, {1, cfg.unpadded_vocab_size});

    MtpDraftResult res;
    res.base_logits = base_logits;
    res.draft_tokens.reserve(static_cast<size_t>(b_len - 1));
    int32_t prev_tok = anchor_id;

    for (int k = 1; k < b_len; ++k) {
        Array tok_idx(&prev_tok, {1}, mx::int32);
        Array w1_tok = mx::take(mtp.markov_w1, tok_idx, 0);  // [1, rank] BF16
        Array hk = mx::slice(h_draft, {k, 0}, {k + 1, d});   // [1, D] BF16
        Array inp = mx::concatenate({mx::astype(s_rnn, mx::bfloat16), w1_tok, hk, f_rnn}, -1);
        Array proj = linear_project(inp, mtp.markov_rnn_proj_weight, true, mx::float32) + rnn_bias;

        Array g_part = mx::slice(proj, {0, 0}, {1, rank});
        Array c_part = mx::slice(proj, {0, rank}, {1, 2 * rank});
        Array o_part = mx::slice(proj, {0, 2 * rank}, {1, 3 * rank});

        Array gate = mx::sigmoid(g_part);
        s_rnn = gate * s_rnn + (Array(1.0f, mx::float32) - gate) * mx::tanh(c_part);
        Array latent = mx::tanh(o_part);

        Array base_k = mx::slice(base_logits, {k, 0}, {k + 1, cfg.unpadded_vocab_size});
        Array delta = linear_project(mx::astype(latent, mx::bfloat16), mtp.fold_w, true, mx::float32);
        Array raw = base_k + fold_b + delta;
        Array step_logits = Array(softcap, mx::float32) * mx::tanh(raw / Array(softcap, mx::float32));
        Array arg = mx::argmax(step_logits, -1);
        mx::eval(arg);
        prev_tok = static_cast<int32_t>(arg.item<uint32_t>());
        res.draft_tokens.push_back(prev_tok);
    }

    return res;
}

}  // namespace vf::inkling2
