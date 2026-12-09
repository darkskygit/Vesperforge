#pragma once

// Built-in NextN Multi-Token Prediction (MTP, layer L = num_hidden_layers):
// - eh_proj fusion of RMSNorm(emb) and RMSNorm(trunk_hidden)
// - Shifted token embeddings paired with the preceding trunk hidden row
// - Gated-MLA (with FP8 tail-block g_proj support) + 512-expert MoE
// - Shared trunk word_embeddings and lm_head
// - cache_prefix KV-only alignment, 0-ULP greedy verify, and rs_replay rollback

#include "bailing_kda.hpp"
#include "bailing_mla.hpp"
#include "bailing_moe.hpp"
#include "bailing_quant.hpp"
#include "bailing_state.hpp"

#include <mlx/mlx.h>

#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace vf::bailing {

struct MtpLayerWeights {
    Array enorm;                    // [D] BF16
    Array hnorm;                    // [D] BF16
    Array final_layernorm;          // [D] BF16
    LinearWeight eh_proj;           // [D, 2 * D] BF16 spine
    Array input_layernorm;          // [D] BF16
    Array post_attention_layernorm; // [D] BF16
    MlaLayerWeights mla;            // Gated-MLA (g_proj may be FP8 single tail block)
    MoeLayerWeights moe;            // 512 routed experts + 1 shared expert

    MtpLayerWeights()
        : enorm(Array(0.0f)),
          hnorm(Array(0.0f)),
          final_layernorm(Array(0.0f)),
          input_layernorm(Array(0.0f)),
          post_attention_layernorm(Array(0.0f)) {}

    size_t nbytes() const {
        return enorm.nbytes() + hnorm.nbytes() + final_layernorm.nbytes() +
               eh_proj.nbytes() + input_layernorm.nbytes() +
               post_attention_layernorm.nbytes() + mla.nbytes() + moe.nbytes();
    }
};

struct MtpDraftResult {
    Array logits;            // [1, vocab_size] FP32
    int32_t draft_token = 0;

    MtpDraftResult() : logits(Array(0.0f)) {}
};

struct MtpVerifyResult {
    int accepted_drafts = 0;
    int kept_inputs = 0;
    std::vector<int32_t> argmax;
    std::vector<int32_t> emitted;
};

// Fuse token embedding and trunk hidden state via eh_proj.
inline Array mtp_embed_fuse(const Array& word_embeddings, int32_t token_id,
                            const Array& trunk_hidden,
                            const MtpLayerWeights& mtp,
                            const BailingV3Config& config) {
    const int hidden_size = config.hidden_size;
    Array emb = mx::reshape(mx::take(word_embeddings, Array(token_id), 0), {1, hidden_size});
    Array h = trunk_hidden.ndim() == 1
        ? mx::reshape(trunk_hidden, {1, hidden_size})
        : trunk_hidden;

    Array e_n = rms_norm(emb, mtp.enorm, config.rms_norm_eps);
    Array h_n = rms_norm(h, mtp.hnorm, config.rms_norm_eps);
    Array cat = mx::concatenate({e_n, h_n}, -1);  // [1, 2 * D]
    return linear_project(cat, mtp.eh_proj, true);
}

// Each prefix row pairs a trunk hidden state with the next input token.
inline Array mtp_embed_fuse_batch(const Array& word_embeddings,
                                  std::span<const int32_t> token_ids,
                                  const Array& trunk_hiddens,
                                  const MtpLayerWeights& mtp,
                                  const BailingV3Config& config,
                                  bool exact_lanes = true) {
    const int seq_len = static_cast<int>(token_ids.size());
    if (seq_len <= 0 || trunk_hiddens.shape(0) != seq_len) {
        throw std::invalid_argument("mtp_embed_fuse_batch token and hidden count mismatch");
    }
    Array ids(token_ids.data(), {seq_len}, mx::int32);
    Array emb = mx::take(word_embeddings, ids, 0);

    Array e_n = rms_norm(emb, mtp.enorm, config.rms_norm_eps);
    Array h_n = rms_norm(trunk_hiddens, mtp.hnorm, config.rms_norm_eps);
    Array cat = mx::concatenate({e_n, h_n}, -1);  // [S, 2 * D]
    return linear_project(cat, mtp.eh_proj, exact_lanes);
}

// KV-only prefix catch-up for the NextN MTP layer:
// computes eh_proj -> input_layernorm -> kv_a_proj_with_mqa -> kv_a_layernorm + RoPE
// and appends [c_kv, k_pe] to mtp_kv, skipping Q, attention, dense, and 512-expert MoE.
inline void mtp_cache_prefix_kv_only(const Array& word_embeddings,
                                     const MtpLayerWeights& mtp,
                                     PagedLatentKvPool& mtp_kv,
                                     const Array& trunk_hiddens,
                                     std::span<const int32_t> token_ids,
                                     int start_pos,
                                     const BailingV3Config& config,
                                     bool exact_lanes = true) {
    const int seq_len = static_cast<int>(token_ids.size());
    if (seq_len <= 0) {
        return;
    }
    if (mtp_kv.length() > start_pos) {
        mtp_kv.truncate(start_pos);
    }

    const int r_kv = config.kv_lora_rank;
    const int rope_dim = config.qk_rope_dim;
    Array x = mtp_embed_fuse_batch(word_embeddings, token_ids, trunk_hiddens, mtp, config, exact_lanes);
    Array u = rms_norm(x, mtp.input_layernorm, config.rms_norm_eps);
    Array kv_a = linear_project(u, mtp.mla.kv_a_proj_with_mqa, exact_lanes);
    Array c_kv_raw = mx::slice(kv_a, {0, 0}, {seq_len, r_kv});
    Array k_pe_raw = mx::slice(kv_a, {0, r_kv}, {seq_len, r_kv + rope_dim});
    Array c_kv = rms_norm(c_kv_raw, mtp.mla.kv_a_layernorm, config.rms_norm_eps);
    Array k_pe_rot = apply_interleaved_yarn_rope(k_pe_raw, start_pos, config);
    mtp_kv.append(c_kv, k_pe_rot);
}

// Run one NextN MTP draft step aligned to trunk cache_prefix at `position`.
// Uses the MTP layer's own paged 576-dim latent KV pool and shared lm_head.
inline MtpDraftResult mtp_draft_step(const Array& word_embeddings,
                                     const LinearWeight& lm_head,
                                     const MtpLayerWeights& mtp,
                                     PagedLatentKvPool& mtp_kv,
                                     const Array& trunk_hidden,
                                     int32_t token_id,
                                     int position,
                                     const BailingV3Config& config) {
    // Keep MTP KV cache prefix aligned with trunk position.
    if (mtp_kv.length() > position) {
        mtp_kv.truncate(position);
    }

    Array x = mtp_embed_fuse(word_embeddings, token_id, trunk_hidden, mtp, config);

    Array u = rms_norm(x, mtp.input_layernorm, config.rms_norm_eps);
    Array attn = mla_layer_forward(u, mtp.mla, mtp_kv, position, config, true);
    Array h = mx::astype(mx::astype(x, mx::float32) + mx::astype(attn, mx::float32), mx::bfloat16);

    Array v = rms_norm(h, mtp.post_attention_layernorm, config.rms_norm_eps);
    Array ffn = moe_layer_forward(v, mtp.moe, config, config.num_hidden_layers, true);
    Array out = mx::astype(mx::astype(h, mx::float32) + mx::astype(ffn, mx::float32), mx::bfloat16);

    Array normed = rms_norm(out, mtp.final_layernorm, config.rms_norm_eps);
    Array logits = linear_project(normed, lm_head, true, mx::float32);

    Array tok_arr = mx::argmax(logits, -1);
    Array finite = mx::all(mx::isfinite(logits));
    mx::eval({logits, tok_arr, finite});
    if (!finite.item<bool>()) throw std::runtime_error("non-finite Bailing MTP logits");

    MtpDraftResult res;
    res.logits = logits;
    res.draft_token = static_cast<int32_t>(tok_arr.item<uint32_t>());
    return res;
}

}  // namespace vf::bailing
