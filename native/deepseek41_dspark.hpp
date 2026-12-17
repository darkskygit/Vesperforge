#pragma once

// Checkpoint-local 3-layer DSpark speculative draft model for DeepSeek-V4.1:
//   - Target layer tap mean folding in FP32 left-associative order
//   - Zero-overhead trailing-window kv_proj_only context injection into DR=256 BF16 rings
//   - Non-causal bidirectional block attention over [history, block] with FP32 attn_sink
//   - Sequential rank-256 Markov bigram head with lowest-ID tie breaking
//   - Optional confidence head truncation over [hidden_before_norm, markov_latent]

#include "deepseek41_block.hpp"
#include "text_readout.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace vf::dsv41 {

struct DsparkProposal {
    std::vector<uint32_t> draft_tokens;
    std::vector<float> confidence_logits;
    std::vector<float> confidence_probs;
    int raw_block_size = 0;
};

// Drafts to keep under the confidence head: draft j survives verification with probability
// S_j = prob_0 * ... * prob_j. A nonempty block always keeps the first valid token.
// A threshold of 0 or less, or NaN, keeps every draft. A NaN product stops the block.
inline int dspark_confident_drafts(const std::vector<float>& probs, float threshold) {
    if (!(threshold > 0.0f)) {
        return static_cast<int>(probs.size());
    }
    float survival = 1.0f;
    for (size_t j = 0; j < probs.size(); ++j) {
        survival *= probs[j];
        if (!(survival >= threshold)) {
            return std::max(1, static_cast<int>(j));
        }
    }
    return static_cast<int>(probs.size());
}

inline std::string dspark_key(const std::string& prefix, const std::string& suffix) {
    return prefix.empty() ? suffix : (prefix + "." + suffix);
}

// Fold 4-stream mHC residual [N, hc_mult, hidden_size] to [N, hidden_size] BF16
// using FP32 left-associative arithmetic mean: 0.25f * (((h0 + h1) + h2) + h3).
inline Array fold_tap_mean_bf16(const Array& h) {
    const int n = h.shape(0);
    const int hc = h.shape(1);
    const int dim = h.shape(2);
    auto hf = h.dtype() == mx::float32 ? h : mx::astype(h, mx::float32);
    Array acc = mx::squeeze(mx::slice(hf, {0, 0, 0}, {n, 1, dim}), 1);
    for (int s = 1; s < hc; ++s) {
        acc = mx::add(acc, mx::squeeze(mx::slice(hf, {0, s, 0}, {n, s + 1, dim}), 1));
    }
    const float inv_hc = 1.0f / static_cast<float>(hc);
    return mx::astype(mx::multiply(acc, Array(inv_hc, mx::float32)), mx::bfloat16);
}

// Pure SWA RoPE inverse frequencies (theta = rope_theta, no YaRN scaling).
inline Array dspark_inv_freqs_gpu(const Config& cfg) {
    return rope::inv_freqs_array(rope::compute_inv_freqs(
        cfg.rope_head_dim, cfg.rope_theta, cfg.original_max_position_embeddings,
        1.0f, cfg.beta_fast, cfg.beta_slow));
}

// Project trailing target taps through mtp.0.main_proj -> mtp.0.main_norm and each
// draft stage's wkv -> kv_norm -> SWA RoPE -> FP8 round-trip, writing into dspark_rings.
inline void inject_dspark_context_kv(const Weights& weights,
                                     const std::string& prefix,
                                     const Config& cfg,
                                     Session& session,
                                     const std::vector<Array>& taps,
                                     int start_pos,
                                     bool exact_lanes) {
    if (!cfg.has_dspark() || taps.empty()) {
        return;
    }
    if (taps.size() != cfg.dspark_target_layer_ids.size()) {
        throw std::invalid_argument("DSpark tap count does not match target_layer_ids");
    }
    if (static_cast<int>(session.dspark_rings.size()) != cfg.dspark_num_stages) {
        throw std::logic_error("DSpark session rings are not initialized");
    }
    const int n_rows = taps[0].shape(0);
    if (n_rows <= 0) {
        return;
    }

    const int keep = std::min(n_rows, cfg.dspark_ring_size);
    const int src_base = n_rows - keep;
    const int pos_base = start_pos + src_base;

    std::vector<Array> sliced;
    sliced.reserve(taps.size());
    for (const auto& t : taps) {
        if (t.shape(0) != n_rows || t.shape(1) != cfg.hidden_size) {
            throw std::invalid_argument("DSpark tap shape mismatch");
        }
        sliced.push_back(src_base == 0 ? t : mx::slice(t, {src_base, 0}, {n_rows, cfg.hidden_size}));
    }
    Array captured = (sliced.size() == 1) ? sliced[0] : mx::concatenate(sliced, -1);

    const std::string p0 = dspark_key(prefix, "mtp.0");
    auto main_proj = decode_linear(weights, captured, p0 + ".main_proj", exact_lanes);
    auto main_x = rms_norm(main_proj, weights.get(p0 + ".main_norm.weight"), cfg.norm_eps);

    const Array inv_freqs = dspark_inv_freqs_gpu(cfg);
    for (int s = 0; s < cfg.dspark_num_stages; ++s) {
        const std::string ap = dspark_key(prefix, "mtp." + std::to_string(s) + ".attn");
        auto kv = rms_norm(decode_linear(weights, main_x, ap + ".wkv", exact_lanes),
                           weights.get(ap + ".kv_norm.weight"), cfg.norm_eps);
        kv = rope::apply_partial_traditional_gpu(kv, inv_freqs, pos_base, 1, cfg.rope_head_dim, false);
        kv = quant::act_quant_bf16_gpu(kv, cfg.swa_main_group_size);
        session.dspark_rings[static_cast<size_t>(s)].write_rows_gpu(pos_base, kv);
    }
}

// Batched multi-lane context KV injection across W >= 1 sessions with arbitrary
// per-lane row counts: runs main_proj + main_norm and each stage's wkv + kv_norm
// once over [sum(lane_lengths), dim], then applies per-lane RoPE and FP8 round-trip.
inline void inject_dspark_context_kv_cohort(const Weights& weights,
                                            const std::string& prefix,
                                            const Config& cfg,
                                            std::vector<Session*>& sessions,
                                            const std::vector<Array>& taps,
                                            const std::vector<int>& start_positions,
                                            const std::vector<int>& lane_lengths,
                                            bool exact_lanes) {
    const int w = static_cast<int>(sessions.size());
    if (!cfg.has_dspark() || taps.empty() || w <= 0) {
        return;
    }
    if (w == 1) {
        if (lane_lengths.empty() || lane_lengths[0] <= 0) {
            return;
        }
        inject_dspark_context_kv(weights, prefix, cfg, *sessions[0], taps,
                                 start_positions[0], exact_lanes);
        return;
    }
    if (taps.size() != cfg.dspark_target_layer_ids.size()) {
        throw std::invalid_argument("DSpark tap count does not match target_layer_ids");
    }
    if (static_cast<int>(start_positions.size()) != w || static_cast<int>(lane_lengths.size()) != w) {
        throw std::invalid_argument("DSpark cohort injection metadata size mismatch");
    }
    int total_rows = 0;
    for (int len : lane_lengths) {
        if (len > 0) total_rows += len;
    }
    if (total_rows <= 0) {
        return;
    }
    Array captured = (taps.size() == 1) ? taps[0] : mx::concatenate(taps, -1);

    const std::string p0 = dspark_key(prefix, "mtp.0");
    auto main_proj = decode_linear(weights, captured, p0 + ".main_proj", exact_lanes);
    auto main_x = rms_norm(main_proj, weights.get(p0 + ".main_norm.weight"), cfg.norm_eps);

    const Array inv_freqs = dspark_inv_freqs_gpu(cfg);
    for (int s = 0; s < cfg.dspark_num_stages; ++s) {
        const std::string ap = dspark_key(prefix, "mtp." + std::to_string(s) + ".attn");
        auto kv_all = rms_norm(decode_linear(weights, main_x, ap + ".wkv", exact_lanes),
                               weights.get(ap + ".kv_norm.weight"), cfg.norm_eps);
        int offset = 0;
        for (int i = 0; i < w; ++i) {
            const int len = lane_lengths[static_cast<size_t>(i)];
            if (len <= 0) {
                continue;
            }
            const int keep = std::min(len, cfg.dspark_ring_size);
            const int src_base = offset + (len - keep);
            const int pos_base = start_positions[static_cast<size_t>(i)] + (len - keep);
            auto kv_i = mx::slice(kv_all, {src_base, 0}, {src_base + keep, cfg.head_dim});
            kv_i = rope::apply_partial_traditional_gpu(
                kv_i, inv_freqs, pos_base, 1, cfg.rope_head_dim, false);
            kv_i = quant::act_quant_bf16_gpu(kv_i, cfg.swa_main_group_size);
            sessions[static_cast<size_t>(i)]->dspark_rings[static_cast<size_t>(s)].write_rows_gpu(
                pos_base, kv_i);
            offset += len;
        }
    }
}

// Batched single-token context KV injection across W >= 1 decode lanes.
inline void inject_dspark_context_kv_batch(const Weights& weights,
                                           const std::string& prefix,
                                           const Config& cfg,
                                           std::vector<Session*>& sessions,
                                           const std::vector<Array>& taps,
                                           const std::vector<int>& start_positions,
                                           bool exact_lanes) {
    std::vector<int> ones(sessions.size(), 1);
    inject_dspark_context_kv_cohort(weights, prefix, cfg, sessions, taps,
                                    start_positions, ones, exact_lanes);
}

// Dense attention over [kv_hist, kv_blk] with FP32 online softmax and attn_sink.
// Default causal=false gives full bidirectional visibility across all B block keys.
// Setting causal=true is only for causal-vs-bidirectional parity tests.
inline Array dspark_block_attention(const Array& q,
                                    const Array& kv_hist,
                                    const Array& kv_blk,
                                    const Array& attn_sink,
                                    int head_dim,
                                    bool causal = false) {
    const int block_len = q.shape(0);
    const int num_heads = q.shape(1);
    const int hist_len = kv_hist.shape(0);
    const int total_k = hist_len + block_len;

    Array kv_all = (hist_len > 0) ? mx::concatenate({kv_hist, kv_blk}, 0) : kv_blk;
    auto q_f32 = mx::transpose(mx::astype(q, mx::float32), {1, 0, 2});
    auto k_f32 = mx::astype(kv_all, mx::float32);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    auto scores = mx::multiply(mx::matmul(q_f32, mx::transpose(k_f32)), Array(scale, mx::float32));

    if (causal && block_len > 1) {
        std::vector<float> mask_vals(static_cast<size_t>(block_len) * static_cast<size_t>(total_k), 0.0f);
        const float neg_inf = -std::numeric_limits<float>::infinity();
        for (int qi = 0; qi < block_len; ++qi) {
            for (int ki = hist_len + qi + 1; ki < total_k; ++ki) {
                mask_vals[static_cast<size_t>(qi) * static_cast<size_t>(total_k) + static_cast<size_t>(ki)] =
                    neg_inf;
            }
        }
        auto mask = Array(mask_vals.data(), {1, block_len, total_k}, mx::float32);
        scores = mx::add(scores, mask);
    }

    auto sink = mx::broadcast_to(
        mx::reshape(mx::astype(attn_sink, mx::float32), {num_heads, 1, 1}),
        {num_heads, block_len, 1});
    auto probs_full = mx::softmax(mx::concatenate({scores, sink}, -1), -1);
    auto probs = mx::slice(probs_full, {0, 0, 0}, {num_heads, block_len, total_k});
    auto out = mx::transpose(mx::matmul(probs, k_f32), {1, 0, 2});
    return mx::astype(out, mx::bfloat16);
}

// Run the 3-stage DSpark drafter for one session without mutating session.dspark_rings.
// Draft block positions are [session.cursor .. session.cursor + B - 1] with
// ids = [anchor_token, noise_token_id, ..., noise_token_id].
inline DsparkProposal propose_dspark_block(const Weights& weights,
                                           const std::string& prefix,
                                           const Config& cfg,
                                           const Session& session,
                                           uint32_t anchor_token,
                                           int max_drafts,
                                           float confidence_threshold = 0.0f,
                                           bool exact_lanes = false,
                                           bool causal_block_for_test = false,
                                           bool always_eval_confidence = false) {
    DsparkProposal proposal;
    if (!cfg.has_dspark() || max_drafts <= 0) {
        return proposal;
    }
    if (!session.dspark_warm()) {
        return proposal;
    }

    const int block_len = std::min(cfg.dspark_block_size, max_drafts);
    if (block_len <= 0) {
        return proposal;
    }
    proposal.raw_block_size = block_len;

    std::vector<int32_t> block_ids(static_cast<size_t>(block_len), cfg.dspark_noise_token_id);
    block_ids[0] = static_cast<int32_t>(anchor_token);
    Array tok_arr(block_ids.data(), {block_len}, mx::int32);

    auto emb = weights.embedding(tok_arr, dspark_key(prefix, "embed"));
    if (emb.dtype() != mx::bfloat16) {
        emb = mx::astype(emb, mx::bfloat16);
    }
    Array h = mx::broadcast_to(mx::expand_dims(emb, 1), {block_len, cfg.hc_mult, cfg.hidden_size});
    Array pre_mix = make_identity_pre_mix(block_len, cfg.hc_mult);

    const Config stage_cfg = cfg.dspark_stage_config();
    const Array inv_freqs = dspark_inv_freqs_gpu(cfg);
    const int block_start_pos = session.cursor;
    const std::vector<int> lane_lengths{block_len};
    const std::vector<const std::vector<uint8_t>*> lane_image_masks{nullptr};

    for (int s = 0; s < cfg.dspark_num_stages; ++s) {
        const std::string lp = dspark_key(prefix, "mtp." + std::to_string(s));
        const std::string ap = lp + ".attn";

        auto attn_mix = hc_mixes(h, weights.get(lp + ".hc_attn_fn"),
                                 weights.get(lp + ".hc_attn_scale"),
                                 weights.get(lp + ".hc_attn_base"), stage_cfg, exact_lanes);
        auto x_attn = rms_norm(hc_pre(h, pre_mix),
                               weights.get(lp + ".attn_norm.weight"), cfg.norm_eps);

        auto qr = rms_norm(decode_linear(weights, x_attn, ap + ".wq_a", exact_lanes),
                           weights.get(ap + ".q_norm.weight"), cfg.norm_eps);
        auto q = mx::reshape(decode_linear(weights, qr, ap + ".wq_b", exact_lanes),
                             {block_len, cfg.num_heads, cfg.head_dim});
        q = rope::apply_partial_traditional_gpu(q, inv_freqs, block_start_pos, 1, cfg.rope_head_dim, false);

        auto kv_blk = rms_norm(decode_linear(weights, x_attn, ap + ".wkv", exact_lanes),
                               weights.get(ap + ".kv_norm.weight"), cfg.norm_eps);
        kv_blk = rope::apply_partial_traditional_gpu(kv_blk, inv_freqs, block_start_pos, 1, cfg.rope_head_dim, false);
        kv_blk = quant::act_quant_bf16_gpu(kv_blk, cfg.swa_main_group_size);

        auto kv_hist = session.dspark_rings[static_cast<size_t>(s)].read_window_gpu(session.cursor);
        auto o = dspark_block_attention(q, kv_hist, kv_blk, weights.get(ap + ".attn_sink"),
                                        cfg.head_dim, causal_block_for_test);
        o = rope::apply_partial_traditional_gpu(o, inv_freqs, block_start_pos, 1, cfg.rope_head_dim, true);

        auto attn_out = attention_output_proj_cohort(o, weights, ap, stage_cfg, exact_lanes, std::nullopt);
        h = hc_post(attn_out, h, attn_mix.post, attn_mix.comb);

        auto [h_next, pre_next] = block_ffn_cohort(h, attn_mix.pre, lane_lengths, lane_image_masks,
                                                   weights, lp, stage_cfg, exact_lanes);
        h = std::move(h_next);
        pre_mix = std::move(pre_next);
    }

    const std::string last_p = dspark_key(prefix, "mtp." + std::to_string(cfg.dspark_num_stages - 1));
    Array hidden_before_norm = hc_pre(h, pre_mix);
    Array normed = rms_norm(hidden_before_norm, weights.get(last_p + ".norm.weight"), cfg.norm_eps);
    Array base_logits = decode_linear(weights, normed, dspark_key(prefix, "head"), exact_lanes);
    if (base_logits.dtype() != mx::float32) {
        base_logits = mx::astype(base_logits, mx::float32);
    }

    const std::string markov_embed_key = last_p + ".markov_head.embed";
    const std::string markov_head_key = last_p + ".markov_head.head";
    const bool has_markov = weights.has(markov_embed_key + ".weight") &&
                            weights.has(markov_head_key + ".weight");

    proposal.draft_tokens.reserve(static_cast<size_t>(block_len));

    const std::string conf_prefix = last_p + ".confidence_head.proj";
    const std::string conf_key = conf_prefix + ".weight";
    const bool eval_confidence = (confidence_threshold > 0.0f || always_eval_confidence)
                                 && has_markov && weights.has(conf_key);

    if (has_markov) {
        int32_t anchor_i32 = static_cast<int32_t>(anchor_token);
        Array prev_tok_gpu(&anchor_i32, {1}, mx::int32);
        std::vector<Array> step_readouts;
        step_readouts.reserve(static_cast<size_t>(block_len));
        std::vector<Array> step_latents;
        if (eval_confidence) {
            step_latents.reserve(static_cast<size_t>(block_len));
        }
        for (int step = 0; step < block_len; ++step) {
            auto latent = weights.embedding(prev_tok_gpu, markov_embed_key);
            if (latent.dtype() != mx::bfloat16) {
                latent = mx::astype(latent, mx::bfloat16);
            }
            if (eval_confidence) {
                step_latents.push_back(latent);
            }
            auto bias = decode_linear(weights, latent, markov_head_key, false);
            if (bias.dtype() != mx::float32) {
                bias = mx::astype(bias, mx::float32);
            }
            auto row_base = mx::slice(base_logits, {step, 0}, {step + 1, cfg.vocab_size});
            auto step_logits = mx::add(row_base, bias);
            auto readout = vf::verify_readout(step_logits);
            step_readouts.push_back(readout);
            if (step + 1 < block_len) {
                auto ok = mx::greater(mx::slice(readout, {0, 0}, {1, 1}), Array(0u, mx::uint32));
                auto raw_next = mx::astype(mx::slice(readout, {0, 1}, {1, 2}), mx::int32);
                prev_tok_gpu = mx::reshape(mx::where(ok, raw_next, Array(0, mx::int32)), {1});
            }
        }
        Array all_readouts = (step_readouts.size() == 1)
            ? step_readouts[0]
            : mx::concatenate(std::move(step_readouts), 0);

        Array conf_logits(0.0f);
        if (eval_confidence) {
            Array markov_latents = (step_latents.size() == 1)
                ? step_latents[0]
                : mx::concatenate(std::move(step_latents), 0);
            if (markov_latents.dtype() != hidden_before_norm.dtype()) {
                markov_latents = mx::astype(markov_latents, hidden_before_norm.dtype());
            }
            if (weights.has(conf_prefix + ".scales")) {
                auto features = mx::concatenate({hidden_before_norm, markov_latents}, -1);
                if (features.dtype() != mx::bfloat16) {
                    features = mx::astype(features, mx::bfloat16);
                }
                conf_logits = decode_linear(weights, features, conf_prefix, exact_lanes);
                if (conf_logits.dtype() != mx::float32) {
                    conf_logits = mx::astype(conf_logits, mx::float32);
                }
                conf_logits = mx::squeeze(conf_logits, -1);
            } else {
                auto features = mx::astype(mx::concatenate({hidden_before_norm, markov_latents}, -1), mx::float32);
                const auto& conf_w = weights.get(conf_key);
                auto conf_w_f32 = conf_w.dtype() == mx::float32 ? conf_w : mx::astype(conf_w, mx::float32);
                conf_logits = mx::squeeze(mx::matmul(features, mx::transpose(conf_w_f32)), -1);
            }
            mx::eval({all_readouts, conf_logits});
        } else {
            mx::eval(all_readouts);
        }

        const uint32_t* selected = all_readouts.data<uint32_t>();
        for (int step = 0; step < block_len; ++step) {
            if (!selected[2 * step]) {
                proposal.draft_tokens.clear();
                return proposal;
            }
            proposal.draft_tokens.push_back(selected[2 * step + 1]);
        }

        if (eval_confidence && !proposal.draft_tokens.empty()) {
            const float* logits_ptr = conf_logits.data<float>();
            proposal.confidence_logits.resize(static_cast<size_t>(block_len));
            proposal.confidence_probs.resize(static_cast<size_t>(block_len));
            for (int step = 0; step < block_len; ++step) {
                const float logit = logits_ptr[step];
                proposal.confidence_logits[static_cast<size_t>(step)] = logit;
                proposal.confidence_probs[static_cast<size_t>(step)] = 1.0f / (1.0f + std::exp(-logit));
            }
            proposal.draft_tokens.resize(
                static_cast<size_t>(dspark_confident_drafts(proposal.confidence_probs, confidence_threshold)));
        }
    } else {
        auto readout = vf::verify_readout(base_logits);
        mx::eval(readout);
        const uint32_t* selected = readout.data<uint32_t>();
        for (int step = 0; step < block_len; ++step) {
            if (!selected[2 * step]) {
                proposal.draft_tokens.clear();
                return proposal;
            }
            proposal.draft_tokens.push_back(selected[2 * step + 1]);
        }
    }

    return proposal;
}

struct DsparkProposeLane {
    const Session* session = nullptr;
    uint32_t anchor_token = 0;
    int max_drafts = 0;
};

// Run the 3-stage DSpark drafter across a cohort of lanes in one weight pass
// without mutating any session.dspark_rings. Keeps 0-ULP parity with independent
// propose_dspark_block calls when exact_lanes is true.
inline std::vector<DsparkProposal> propose_dspark_block_batch(
    const Weights& weights,
    const std::string& prefix,
    const Config& cfg,
    std::span<const DsparkProposeLane> lanes,
    float confidence_threshold = 0.0f,
    bool exact_lanes = true,
    bool causal_block_for_test = false,
    bool always_eval_confidence = false) {
    std::vector<DsparkProposal> proposals(lanes.size());
    if (!cfg.has_dspark() || lanes.empty()) {
        return proposals;
    }

    std::vector<size_t> active_indices;
    std::vector<int> lane_lengths;
    std::vector<int> offsets;
    active_indices.reserve(lanes.size());
    lane_lengths.reserve(lanes.size());
    offsets.reserve(lanes.size());

    int total_rows = 0;
    int max_block = 0;
    for (size_t i = 0; i < lanes.size(); ++i) {
        const auto& lane = lanes[i];
        if (!lane.session || !lane.session->dspark_warm() || lane.max_drafts <= 0) {
            continue;
        }
        const int block_len = std::min(cfg.dspark_block_size, lane.max_drafts);
        if (block_len <= 0) {
            continue;
        }
        active_indices.push_back(i);
        lane_lengths.push_back(block_len);
        offsets.push_back(total_rows);
        proposals[i].raw_block_size = block_len;
        total_rows += block_len;
        max_block = std::max(max_block, block_len);
    }

    if (active_indices.empty()) {
        return proposals;
    }
    if (active_indices.size() == 1) {
        const size_t idx = active_indices[0];
        const auto& lane = lanes[idx];
        proposals[idx] = propose_dspark_block(weights, prefix, cfg, *lane.session,
                                              lane.anchor_token, lane.max_drafts,
                                              confidence_threshold, exact_lanes,
                                              causal_block_for_test, always_eval_confidence);
        return proposals;
    }

    const int p_count = static_cast<int>(active_indices.size());
    std::vector<int32_t> block_ids(static_cast<size_t>(total_rows), cfg.dspark_noise_token_id);
    for (int p = 0; p < p_count; ++p) {
        block_ids[static_cast<size_t>(offsets[static_cast<size_t>(p)])] =
            static_cast<int32_t>(lanes[active_indices[static_cast<size_t>(p)]].anchor_token);
    }
    Array tok_arr(block_ids.data(), {total_rows}, mx::int32);

    auto emb = weights.embedding(tok_arr, dspark_key(prefix, "embed"));
    if (emb.dtype() != mx::bfloat16) {
        emb = mx::astype(emb, mx::bfloat16);
    }
    Array h = mx::broadcast_to(mx::expand_dims(emb, 1), {total_rows, cfg.hc_mult, cfg.hidden_size});
    Array pre_mix = make_identity_pre_mix(total_rows, cfg.hc_mult);

    const Config stage_cfg = cfg.dspark_stage_config();
    const Array inv_freqs = dspark_inv_freqs_gpu(cfg);
    const std::vector<const std::vector<uint8_t>*> lane_image_masks(static_cast<size_t>(p_count), nullptr);

    for (int s = 0; s < cfg.dspark_num_stages; ++s) {
        const std::string lp = dspark_key(prefix, "mtp." + std::to_string(s));
        const std::string ap = lp + ".attn";

        auto attn_mix = hc_mixes(h, weights.get(lp + ".hc_attn_fn"),
                                 weights.get(lp + ".hc_attn_scale"),
                                 weights.get(lp + ".hc_attn_base"), stage_cfg, exact_lanes);
        auto x_attn = rms_norm(hc_pre(h, pre_mix),
                               weights.get(lp + ".attn_norm.weight"), cfg.norm_eps);

        auto qr = rms_norm(decode_linear(weights, x_attn, ap + ".wq_a", exact_lanes),
                           weights.get(ap + ".q_norm.weight"), cfg.norm_eps);
        auto q_all = mx::reshape(decode_linear(weights, qr, ap + ".wq_b", exact_lanes),
                                 {total_rows, cfg.num_heads, cfg.head_dim});
        auto kv_all = rms_norm(decode_linear(weights, x_attn, ap + ".wkv", exact_lanes),
                               weights.get(ap + ".kv_norm.weight"), cfg.norm_eps);

        const Array& attn_sink = weights.get(ap + ".attn_sink");
        std::vector<Array> o_parts;
        o_parts.reserve(static_cast<size_t>(p_count));
        for (int p = 0; p < p_count; ++p) {
            const int off = offsets[static_cast<size_t>(p)];
            const int len = lane_lengths[static_cast<size_t>(p)];
            const Session& sess = *lanes[active_indices[static_cast<size_t>(p)]].session;
            const int start_pos = sess.cursor;

            auto q_p = mx::slice(q_all, {off, 0, 0}, {off + len, cfg.num_heads, cfg.head_dim});
            q_p = rope::apply_partial_traditional_gpu(q_p, inv_freqs, start_pos, 1, cfg.rope_head_dim, false);

            auto kv_p = mx::slice(kv_all, {off, 0}, {off + len, cfg.head_dim});
            kv_p = rope::apply_partial_traditional_gpu(kv_p, inv_freqs, start_pos, 1, cfg.rope_head_dim, false);
            kv_p = quant::act_quant_bf16_gpu(kv_p, cfg.swa_main_group_size);

            auto kv_hist = sess.dspark_rings[static_cast<size_t>(s)].read_window_gpu(start_pos);
            auto o_p = dspark_block_attention(q_p, kv_hist, kv_p, attn_sink,
                                              cfg.head_dim, causal_block_for_test);
            o_p = rope::apply_partial_traditional_gpu(o_p, inv_freqs, start_pos, 1, cfg.rope_head_dim, true);
            o_parts.push_back(std::move(o_p));
        }
        Array o_all = mx::concatenate(std::move(o_parts), 0);

        auto attn_out = attention_output_proj_cohort(o_all, weights, ap, stage_cfg, exact_lanes, std::nullopt);
        h = hc_post(attn_out, h, attn_mix.post, attn_mix.comb);

        auto [h_next, pre_next] = block_ffn_cohort(h, attn_mix.pre, lane_lengths, lane_image_masks,
                                                   weights, lp, stage_cfg, exact_lanes);
        h = std::move(h_next);
        pre_mix = std::move(pre_next);
    }

    const std::string last_p = dspark_key(prefix, "mtp." + std::to_string(cfg.dspark_num_stages - 1));
    Array hidden_before_norm = hc_pre(h, pre_mix);
    Array normed = rms_norm(hidden_before_norm, weights.get(last_p + ".norm.weight"), cfg.norm_eps);
    Array base_logits = decode_linear(weights, normed, dspark_key(prefix, "head"), exact_lanes);
    if (base_logits.dtype() != mx::float32) {
        base_logits = mx::astype(base_logits, mx::float32);
    }

    const std::string markov_embed_key = last_p + ".markov_head.embed";
    const std::string markov_head_key = last_p + ".markov_head.head";
    const bool has_markov = weights.has(markov_embed_key + ".weight") &&
                            weights.has(markov_head_key + ".weight");
    const std::string conf_prefix = last_p + ".confidence_head.proj";
    const std::string conf_key = conf_prefix + ".weight";
    const bool eval_confidence = (confidence_threshold > 0.0f || always_eval_confidence)
                                 && has_markov && weights.has(conf_key);

    if (has_markov) {
        std::vector<int32_t> prev_init(static_cast<size_t>(p_count));
        for (int p = 0; p < p_count; ++p) {
            prev_init[static_cast<size_t>(p)] =
                static_cast<int32_t>(lanes[active_indices[static_cast<size_t>(p)]].anchor_token);
        }
        Array prev_tok_gpu(prev_init.data(), {p_count}, mx::int32);
        std::vector<Array> step_readouts;
        step_readouts.reserve(static_cast<size_t>(max_block));
        std::vector<Array> step_latents;
        if (eval_confidence) {
            step_latents.reserve(static_cast<size_t>(max_block));
        }

        for (int step = 0; step < max_block; ++step) {
            auto latent = weights.embedding(prev_tok_gpu, markov_embed_key);
            if (latent.dtype() != mx::bfloat16) {
                latent = mx::astype(latent, mx::bfloat16);
            }
            if (eval_confidence) {
                step_latents.push_back(latent);
            }
            auto bias = decode_linear(weights, latent, markov_head_key, exact_lanes);
            if (bias.dtype() != mx::float32) {
                bias = mx::astype(bias, mx::float32);
            }
            std::vector<int32_t> row_idxs(static_cast<size_t>(p_count));
            for (int p = 0; p < p_count; ++p) {
                const int len = lane_lengths[static_cast<size_t>(p)];
                row_idxs[static_cast<size_t>(p)] =
                    offsets[static_cast<size_t>(p)] + std::min(step, len - 1);
            }
            auto row_base = mx::take(base_logits, Array(row_idxs.data(), {p_count}, mx::int32), 0);
            auto step_logits = mx::add(row_base, bias);
            auto readout = vf::verify_readout(step_logits);
            step_readouts.push_back(readout);
            if (step + 1 < max_block) {
                auto ok = mx::greater(mx::slice(readout, {0, 0}, {p_count, 1}), Array(0u, mx::uint32));
                auto raw_next = mx::astype(mx::slice(readout, {0, 1}, {p_count, 2}), mx::int32);
                prev_tok_gpu = mx::reshape(mx::where(ok, raw_next, Array(0, mx::int32)), {p_count});
            }
        }
        Array all_readouts = (step_readouts.size() == 1)
            ? step_readouts[0]
            : mx::concatenate(std::move(step_readouts), 0);

        Array conf_logits(0.0f);
        if (eval_confidence) {
            Array stacked_latents = (step_latents.size() == 1)
                ? step_latents[0]
                : mx::concatenate(std::move(step_latents), 0);
            std::vector<int32_t> gather_idxs;
            gather_idxs.reserve(static_cast<size_t>(total_rows));
            for (int p = 0; p < p_count; ++p) {
                const int len = lane_lengths[static_cast<size_t>(p)];
                for (int step = 0; step < len; ++step) {
                    gather_idxs.push_back(step * p_count + p);
                }
            }
            Array markov_latents = mx::take(
                stacked_latents, Array(gather_idxs.data(), {total_rows}, mx::int32), 0);
            if (markov_latents.dtype() != hidden_before_norm.dtype()) {
                markov_latents = mx::astype(markov_latents, hidden_before_norm.dtype());
            }
            if (weights.has(conf_prefix + ".scales")) {
                auto features = mx::concatenate({hidden_before_norm, markov_latents}, -1);
                if (features.dtype() != mx::bfloat16) {
                    features = mx::astype(features, mx::bfloat16);
                }
                conf_logits = decode_linear(weights, features, conf_prefix, exact_lanes);
                if (conf_logits.dtype() != mx::float32) {
                    conf_logits = mx::astype(conf_logits, mx::float32);
                }
                conf_logits = mx::squeeze(conf_logits, -1);
            } else {
                auto features = mx::astype(mx::concatenate({hidden_before_norm, markov_latents}, -1), mx::float32);
                const auto& conf_w = weights.get(conf_key);
                auto conf_w_f32 = conf_w.dtype() == mx::float32 ? conf_w : mx::astype(conf_w, mx::float32);
                conf_logits = mx::squeeze(mx::matmul(features, mx::transpose(conf_w_f32)), -1);
            }
            mx::eval({all_readouts, conf_logits});
        } else {
            mx::eval(all_readouts);
        }

        const uint32_t* selected = all_readouts.data<uint32_t>();
        const float* logits_ptr = eval_confidence ? conf_logits.data<float>() : nullptr;
        for (int p = 0; p < p_count; ++p) {
            auto& proposal = proposals[active_indices[static_cast<size_t>(p)]];
            const int len = lane_lengths[static_cast<size_t>(p)];
            const int off = offsets[static_cast<size_t>(p)];
            proposal.draft_tokens.reserve(static_cast<size_t>(len));
            bool ok_lane = true;
            for (int step = 0; step < len; ++step) {
                const int idx = step * p_count + p;
                if (!selected[2 * idx]) {
                    proposal.draft_tokens.clear();
                    ok_lane = false;
                    break;
                }
                proposal.draft_tokens.push_back(selected[2 * idx + 1]);
            }
            if (ok_lane && eval_confidence && !proposal.draft_tokens.empty()) {
                proposal.confidence_logits.resize(static_cast<size_t>(len));
                proposal.confidence_probs.resize(static_cast<size_t>(len));
                for (int step = 0; step < len; ++step) {
                    const float logit = logits_ptr[off + step];
                    proposal.confidence_logits[static_cast<size_t>(step)] = logit;
                    proposal.confidence_probs[static_cast<size_t>(step)] = 1.0f / (1.0f + std::exp(-logit));
                }
                proposal.draft_tokens.resize(
                    static_cast<size_t>(dspark_confident_drafts(proposal.confidence_probs, confidence_threshold)));
            }
        }
    } else {
        auto readout = vf::verify_readout(base_logits);
        mx::eval(readout);
        const uint32_t* selected = readout.data<uint32_t>();
        for (int p = 0; p < p_count; ++p) {
            auto& proposal = proposals[active_indices[static_cast<size_t>(p)]];
            const int len = lane_lengths[static_cast<size_t>(p)];
            const int off = offsets[static_cast<size_t>(p)];
            proposal.draft_tokens.reserve(static_cast<size_t>(len));
            for (int step = 0; step < len; ++step) {
                const int idx = off + step;
                if (!selected[2 * idx]) {
                    proposal.draft_tokens.clear();
                    break;
                }
                proposal.draft_tokens.push_back(selected[2 * idx + 1]);
            }
        }
    }

    return proposals;
}

}  // namespace vf::dsv41
