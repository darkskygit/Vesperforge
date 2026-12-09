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
    int32_t draft_token = 0;
};

// Each group reduces a vocabulary tile. Long rows then reduce only the tile
// summaries. The result contains the argmax and finite flag for each row.
inline Array mtp_logit_readout(const Array& logits) {
    static const auto kernel = vf::metal_kernel(
        "vf_bailing_mtp_logit_readout", {"input", "count"}, {"result"},
        R"metal(
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint tid = thread_index_in_threadgroup;
        const uint row = threadgroup_position_in_grid.x;
        const uint tile = threadgroup_position_in_grid.y;
        threadgroup float maxima[8];
        threadgroup uint indices[8];
        threadgroup uint errors[8];
        float best = -INFINITY;
        uint id = UINT_MAX;
        uint invalid = 0;
        const uint start = tile * TILE;
        const uint end = min(start + TILE, count);
        for (uint i = start + tid; i < end; i += 256) {
            float value;
            uint index = i;
            if constexpr (PARTIALS) {
                const size_t src = (size_t(row) * count + i) * 3;
                value = as_type<float>(input[src]);
                index = input[src + 1];
                invalid |= uint(input[src + 2]);
            } else {
                value = input[size_t(row) * count + i];
                if ((as_type<uint>(value) & 0x7f800000u) == 0x7f800000u) {
                    invalid = 1;
                    continue;
                }
            }
            if (value > best || (value == best && index < id)) {
                best = value;
                id = index;
            }
        }
        const float maximum = simd_max(best);
        const uint index = simd_min(best == maximum ? id : UINT_MAX);
        const uint any_invalid = simd_max(invalid);
        if (lane == 0) {
            maxima[sg] = maximum;
            indices[sg] = index;
            errors[sg] = any_invalid;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            best = lane < 8 ? maxima[lane] : -INFINITY;
            const float top = simd_max(best);
            const uint winner = simd_min(lane < 8 && best == top ? indices[lane] : UINT_MAX);
            const uint bad = simd_max(lane < 8 ? errors[lane] : 0u);
            if (lane == 0) {
                if constexpr (FINAL) {
                    result[row * 2] = winner;
                    result[row * 2 + 1] = bad == 0;
                } else {
                    const uint tiles = threadgroups_per_grid.y;
                    const size_t dst = (size_t(row) * tiles + tile) * 3;
                    result[dst] = as_type<uint>(top);
                    result[dst + 1] = winner;
                    result[dst + 2] = bad;
                }
            }
        }
        )metal");
    constexpr int tile_width = 2048;
    const int rows = logits.shape(0);
    const int width = logits.shape(1);
    const int tiles = (width - 1) / tile_width + 1;
    const auto reduce = [&](const Array& input, int count, int tile, int groups, bool partials, bool final) {
        const auto shape = final ? mx::Shape{rows, 2} : mx::Shape{rows, groups, 3};
        return kernel({input, Array(static_cast<uint32_t>(count))},
                      {shape}, {mx::uint32}, {rows * 256, groups, 1}, {256, 1, 1},
                      {{"TILE", tile}, {"PARTIALS", partials}, {"FINAL", final}},
                      std::nullopt, false, {})[0];
    };
    auto out = reduce(logits, width, tile_width, tiles, false, tiles == 1);
    return tiles == 1 ? out : reduce(out, tiles, tiles, 1, true, true);
}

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
// Uses the MTP layer's own paged latent KV pool and the selected draft head.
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

    auto readout = mtp_logit_readout(logits);
    mx::eval(readout);
    const auto* result = readout.data<uint32_t>();
    if (!result[1]) throw std::runtime_error("non-finite Bailing MTP logits");
    return {static_cast<int32_t>(result[0])};
}

}  // namespace vf::bailing
