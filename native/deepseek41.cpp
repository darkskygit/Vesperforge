#include "deepseek41.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <unordered_set>

namespace vf::dsv41 {

uint64_t Model::weight_bytes() const {
    std::unordered_set<uintptr_t> seen_ids;
    std::unordered_set<const void*> seen_buffers;
    uint64_t total = 0;
    for (const auto& [name, arr] : weights.tensors) {
        (void)name;
        if (!seen_ids.insert(arr.id()).second) {
            continue;
        }
        if (arr.is_available() && !arr.has_primitive()) {
            const void* raw = arr.buffer().raw_ptr();
            if (raw != nullptr && !seen_buffers.insert(raw).second) {
                continue;
            }
        }
        total += static_cast<uint64_t>(arr.nbytes());
    }
    return total;
}

namespace {

// Readout at Layer (num_layers - 1) exit:
// Uses the last layer's learned FFN pre_mix (NEVER hardcoded [1, 0, 0, 0]) -> final_norm -> head.
// Calls weights.linear directly on BF16/quantized head.weight (zero 2.46 GiB FP32 weight copy)
// and casts only the small [N, vocab_size] logits output to FP32.
Array final_readout(const Model& model,
                    const Array& h,
                    const Array& final_pre_mix,
                    bool exact_lanes) {
    const Config& cfg = model.config;
    auto collapsed = hc_pre(h, final_pre_mix);
    auto normed = rms_norm(collapsed, model.weights.get(model.key("norm.weight")), cfg.norm_eps);
    auto logits = model.weights.linear(normed, model.key("head"), exact_lanes);
    return logits.dtype() == mx::float32 ? logits : mx::astype(logits, mx::float32);
}

std::pair<Array, Array> run_layer_cohort(const Model& model,
                                         int layer,
                                         const Array& h_in,
                                         const Array& pre_mix_in,
                                         std::vector<Session*>& sessions,
                                         const std::vector<int>& start_positions,
                                         const std::vector<int>& lane_lengths,
                                         const std::vector<const std::vector<uint8_t>*>& lane_image_masks,
                                         std::vector<LaneSharedAttn>& shared_attns,
                                         const EngramBatchInput* engram_inputs,
                                         bool exact_lanes,
                                         bool skip_owner_compress,
                                         int swa_valid_start = 0) {
    const Config& cfg = model.config;
    const std::string lp = model.layer_key(layer);
    Array h = h_in;

    if (cfg.has_engram(layer) && engram_inputs != nullptr) {
        const int eng_idx = cfg.engram_layer_index(layer);
        if (auto eng_in = engram_inputs->resolve(layer, eng_idx)) {
            h = apply_engram(h, *eng_in, model.weights, lp, cfg, exact_lanes);
            if (engram_inputs->consumed) {
                engram_inputs->consumed(eng_idx);
            }
        }
    }

    auto attn_mix = hc_mixes(h, model.weights.get(lp + ".hc_attn_fn"),
                             model.weights.get(lp + ".hc_attn_scale"),
                             model.weights.get(lp + ".hc_attn_base"), cfg, exact_lanes);
    auto x_attn = rms_norm(hc_pre(h, pre_mix_in),
                           model.weights.get(lp + ".attn_norm.weight"), cfg.norm_eps);

    const std::string ap = lp + ".attn";
    const int total_n = x_attn.shape(0);
    auto qr_all = rms_norm(model.weights.linear(x_attn, ap + ".wq_a", exact_lanes),
                           model.weights.get(ap + ".q_norm.weight"), cfg.norm_eps);
    auto q_all = mx::reshape(model.weights.linear(qr_all, ap + ".wq_b", exact_lanes),
                             {total_n, cfg.num_heads, cfg.head_dim});
    auto wkv_all = rms_norm(model.weights.linear(x_attn, ap + ".wkv", exact_lanes),
                            model.weights.get(ap + ".kv_norm.weight"), cfg.norm_eps);

    const int ratio = cfg.compress_ratio(layer);
    std::optional<Array> iq_all;
    std::optional<Array> iw_all;
    if (ratio > 0 && cfg.is_index_source(layer)) {
        const std::string idx_p = ap + ".indexer";
        iq_all = mx::reshape(model.weights.linear(qr_all, idx_p + ".wq_b", exact_lanes),
                             {total_n, cfg.index_n_heads, cfg.index_head_dim});
        const float w_scale = 1.0f / std::sqrt(static_cast<float>(cfg.index_head_dim) *
                                               static_cast<float>(cfg.index_n_heads));
        iw_all = mx::astype(
            mx::multiply(model.weights.linear(x_attn, idx_p + ".weights_proj", exact_lanes),
                         Array(w_scale, mx::bfloat16)),
            mx::bfloat16);
    }

    std::vector<Array> o_parts;
    o_parts.reserve(sessions.size());
    int offset = 0;
    for (size_t i = 0; i < sessions.size(); ++i) {
        const int len = lane_lengths[i];
        if (len <= 0) continue;
        const bool single = (sessions.size() == 1 && offset == 0 && len == total_n);
        auto x_lane = single ? x_attn : mx::slice(x_attn, {offset, 0}, {offset + len, cfg.hidden_size});
        auto q_lane = single ? q_all : mx::slice(q_all, {offset, 0, 0}, {offset + len, cfg.num_heads, cfg.head_dim});
        auto wkv_lane = single ? wkv_all : mx::slice(wkv_all, {offset, 0}, {offset + len, cfg.head_dim});
        std::optional<Array> iq_lane;
        std::optional<Array> iw_lane;
        if (iq_all.has_value()) {
            iq_lane = single ? *iq_all
                             : mx::slice(*iq_all, {offset, 0, 0},
                                         {offset + len, cfg.index_n_heads, cfg.index_head_dim});
            iw_lane = single ? *iw_all : mx::slice(*iw_all, {offset, 0}, {offset + len, cfg.index_n_heads});
        }
        auto o_lane = attention_forward_lane(x_lane, q_lane, wkv_lane, iq_lane, iw_lane,
                                             start_positions[i], layer, *sessions[i],
                                             shared_attns[i], model.weights, lp,
                                             exact_lanes, skip_owner_compress, swa_valid_start);
        o_parts.push_back(std::move(o_lane));
        offset += len;
    }
    Array o_all = (o_parts.size() == 1) ? o_parts[0] : mx::concatenate(o_parts, 0);
    Array attn_out = attention_output_proj_cohort(o_all, model.weights, ap, cfg, exact_lanes);
    h = hc_post(attn_out, h, attn_mix.post, attn_mix.comb);

    return block_ffn_cohort(h, attn_mix.pre, lane_lengths, lane_image_masks,
                            model.weights, lp, cfg, exact_lanes);
}

void append_state_roots(const Session& session, std::vector<Array>& roots) {
    for (const auto& ring : session.swa_rings) {
        roots.push_back(ring.ring_array());
    }
    for (const auto& pool : session.global_pools) {
        if (const auto* slab = pool.page_ptr(0)) {
            roots.push_back(slab->main_bytes);
            roots.push_back(slab->index_bytes);
        }
    }
    for (const auto& pending : session.ratio2_pending) {
        if (pending.has_pending) {
            roots.push_back(*pending.kv_f32);
            roots.push_back(*pending.score_f32);
        }
    }
    if (session.cone.active) {
        roots.push_back(*session.cone.h_bf16);
        roots.push_back(*session.cone.pre_mix_f32);
    }
}

// Pure GPU decoder cone replay (midpoint .. num_layers - 1).
// Respects valid_start and swa_synced_at_valid_start so resuming DS_CONE after
// import_snapshot or non-cone prefill/decode never reads uninitialized midpoint rows.
Array replay_cone_decoder(const Model& model, Session& session, bool emit_logits) {
    const Config& cfg = model.config;
    const int mid = cfg.candidate_source_layer;
    const int end_pos = session.cone.head_pos;
    if (end_pos <= 0) {
        throw std::logic_error("cannot flush empty cone buffer");
    }
    const int replay_start = std::max(session.cone.valid_start, end_pos - cfg.cone_rows);
    const int replay_len = end_pos - replay_start;
    if (replay_len <= 0) {
        throw std::logic_error("cone midpoint buffer has no unflushed rows");
    }
    const bool use_synced_swa =
        (replay_start == session.cone.valid_start && session.cone.swa_synced_at_valid_start);
    const int hc = cfg.hc_mult;
    const int dim = cfg.hidden_size;

    Array h(0.0f);
    Array pre_mix(0.0f);
    std::vector<uint8_t> img_mask;
    session.cone.read_range_gpu(replay_start, replay_len, h, pre_mix, img_mask);

    if (!use_synced_swa) {
        for (int l = mid; l < cfg.num_layers; ++l) {
            session.swa_rings[static_cast<size_t>(l)].set_length_unchecked(replay_start);
        }
    }
    const int swa_valid_start = use_synced_swa ? 0 : replay_start;

    std::vector<Session*> one_sess{&session};
    std::vector<int> starts{replay_start};
    std::vector<int> lens{replay_len};
    std::vector<const std::vector<uint8_t>*> masks{&img_mask};
    std::vector<LaneSharedAttn> shared(1);

    for (int l = mid; l < cfg.num_layers; ++l) {
        const bool skip_compress = (l == mid);
        auto [h_next, pre_next] = run_layer_cohort(model, l, h, pre_mix, one_sess, starts, lens,
                                                   masks, shared, nullptr, false,
                                                   skip_compress, swa_valid_start);
        h = std::move(h_next);
        pre_mix = std::move(pre_next);
        if (((l + 1 - mid) % 8) == 0 && l + 1 < cfg.num_layers) {
            std::vector<Array> step_roots{h, pre_mix};
            append_state_roots(session, step_roots);
            mx::async_eval(step_roots);
        }
    }

    session.cone.flushed_pos = end_pos;
    session.cone.valid_start = end_pos;
    session.cone.swa_synced_at_valid_start = true;
    session.cone.active = false;

    if (!emit_logits) {
        return Array(0.0f);
    }
    auto last_h = mx::slice(h, {replay_len - 1, 0, 0}, {replay_len, hc, dim});
    auto last_pre = mx::slice(pre_mix, {replay_len - 1, 0}, {replay_len, hc});
    return final_readout(model, last_h, last_pre, false);
}

}  // namespace

void flush_cone_tail(const Model& model, Session& session, vf::precision::Plan plan) {
    vf::precision::check(plan);
    replay_cone_decoder(model, session, false);
    std::vector<Array> roots;
    append_state_roots(session, roots);
    mx::eval(roots);
}

void forward_prefill_cohort(const Model& model,
                            std::vector<Session*>& sessions,
                            const std::vector<PrefillSegment>& segments,
                            const EngramBatchInput* engram_inputs,
                            vf::precision::Plan plan,
                            bool use_cone,
                            std::vector<Array>& out_logits) {
    vf::precision::check(plan);
    if (sessions.size() != segments.size()) {
        throw std::invalid_argument("sessions and segments counts must match");
    }
    out_logits.clear();
    out_logits.resize(sessions.size(), Array(0.0f));
    if (sessions.empty()) return;

    const Config& cfg = model.config;
    constexpr bool exact_lanes = false;

    std::vector<int> start_positions(sessions.size(), 0);
    std::vector<int> lane_lengths(sessions.size(), 0);
    std::vector<const std::vector<uint8_t>*> lane_image_masks(sessions.size(), nullptr);
    std::vector<int32_t> flat_tokens;
    bool any_full_logits = false;

    for (size_t i = 0; i < sessions.size(); ++i) {
        const int len = static_cast<int>(segments[i].tokens.size());
        sessions[i]->check_capacity(len);
        start_positions[i] = sessions[i]->cursor;
        lane_lengths[i] = len;
        if (!segments[i].is_image.empty()) {
            if (static_cast<int>(segments[i].is_image.size()) != len) {
                throw std::invalid_argument("segment is_image mask length mismatch");
            }
            lane_image_masks[i] = &segments[i].is_image;
        }
        flat_tokens.insert(flat_tokens.end(), segments[i].tokens.begin(), segments[i].tokens.end());
        any_full_logits = any_full_logits || segments[i].full_logits;
    }

    const int total_n = static_cast<int>(flat_tokens.size());
    if (total_n == 0) return;

    const bool cone_enabled = use_cone && !any_full_logits &&
                              cfg.candidate_source_layer > 0 &&
                              cfg.candidate_source_layer < cfg.num_layers;

    auto tok_buf = mx::allocator::malloc(flat_tokens.size() * sizeof(int32_t));
    std::memcpy(tok_buf.buffer().raw_ptr(), flat_tokens.data(), flat_tokens.size() * sizeof(int32_t));
    Array tok_arr(std::move(tok_buf), {total_n}, mx::int32);

    auto emb = model.weights.embedding(tok_arr, model.key("embed"));
    if (emb.dtype() != mx::bfloat16) {
        emb = mx::astype(emb, mx::bfloat16);
    }
    Array h = mx::broadcast_to(mx::expand_dims(emb, 1), {total_n, cfg.hc_mult, cfg.hidden_size});
    Array pre_mix = make_identity_pre_mix(total_n, cfg.hc_mult);

    std::vector<LaneSharedAttn> shared_attns(sessions.size());
    std::vector<Array> roots;

    if (!cone_enabled) {
        for (int l = 0; l < cfg.num_layers; ++l) {
            auto [h_next, pre_next] = run_layer_cohort(model, l, h, pre_mix, sessions,
                                                       start_positions, lane_lengths,
                                                       lane_image_masks, shared_attns,
                                                       engram_inputs, exact_lanes, false);
            h = std::move(h_next);
            pre_mix = std::move(pre_next);
            if (((l + 1) % 8) == 0 && l + 1 < cfg.num_layers) {
                std::vector<Array> step_roots{h, pre_mix};
                for (const Session* s : sessions) {
                    append_state_roots(*s, step_roots);
                }
                mx::async_eval(step_roots);
            }
        }

        int offset = 0;
        for (size_t i = 0; i < sessions.size(); ++i) {
            const int len = lane_lengths[i];
            if (len <= 0) continue;
            for (int t = 0; t < len; ++t) {
                const bool img = lane_image_masks[i] != nullptr && (*lane_image_masks[i])[static_cast<size_t>(t)] != 0;
                sessions[i]->push_engram_history(segments[i].tokens[static_cast<size_t>(t)], img);
            }
            sessions[i]->cursor += len;
            sessions[i]->cone.head_pos = sessions[i]->cursor;
            sessions[i]->cone.flushed_pos = sessions[i]->cursor;
            sessions[i]->cone.valid_start = sessions[i]->cursor;
            sessions[i]->cone.swa_synced_at_valid_start = true;
            sessions[i]->cone.active = false;

            if (segments[i].emit_logits) {
                const int first = segments[i].full_logits ? offset : offset + len - 1;
                auto hi = mx::slice(h, {first, 0, 0}, {offset + len, cfg.hc_mult, cfg.hidden_size});
                auto pi = mx::slice(pre_mix, {first, 0}, {offset + len, cfg.hc_mult});
                out_logits[i] = final_readout(model, hi, pi, exact_lanes);
            } else {
                append_state_roots(*sessions[i], roots);
            }
            offset += len;
        }
        mx::eval(roots);
        return;
    }

    // DS_CONE path: encoder layers 0 .. mid - 1 + GPU cone ring push + Layer mid compress.
    const int mid = cfg.candidate_source_layer;
    for (int l = 0; l < mid; ++l) {
        auto [h_next, pre_next] = run_layer_cohort(model, l, h, pre_mix, sessions,
                                                   start_positions, lane_lengths,
                                                   lane_image_masks, shared_attns,
                                                   engram_inputs, exact_lanes, false);
        h = std::move(h_next);
        pre_mix = std::move(pre_next);
        if (((l + 1) % 8) == 0 && l + 1 < mid) {
            std::vector<Array> step_roots{h, pre_mix};
            for (const Session* s : sessions) {
                append_state_roots(*s, step_roots);
            }
            mx::async_eval(step_roots);
        }
    }

    const std::string mid_lp = model.layer_key(mid);
    auto x_mid_norm = rms_norm(hc_pre(h, pre_mix),
                               model.weights.get(mid_lp + ".attn_norm.weight"), cfg.norm_eps);

    int offset = 0;
    for (size_t i = 0; i < sessions.size(); ++i) {
        const int len = lane_lengths[i];
        if (len <= 0) continue;
        auto h_lane = (sessions.size() == 1) ? h : mx::slice(h, {offset, 0, 0}, {offset + len, cfg.hc_mult, cfg.hidden_size});
        auto p_lane = (sessions.size() == 1) ? pre_mix : mx::slice(pre_mix, {offset, 0}, {offset + len, cfg.hc_mult});
        sessions[i]->cone.push_rows_gpu(start_positions[i], h_lane, p_lane, lane_image_masks[i]);

        for (int t = 0; t < len; ++t) {
            const bool img = lane_image_masks[i] != nullptr && (*lane_image_masks[i])[static_cast<size_t>(t)] != 0;
            sessions[i]->push_engram_history(segments[i].tokens[static_cast<size_t>(t)], img);
        }

        auto x_lane = (sessions.size() == 1) ? x_mid_norm : mx::slice(x_mid_norm, {offset, 0}, {offset + len, cfg.hidden_size});
        compress_and_append_owner(x_lane, start_positions[i], mid, *sessions[i],
                                  model.weights, mid_lp + ".attn", exact_lanes);

        sessions[i]->cursor += len;
        sessions[i]->cone.active = true;
        offset += len;

        if (segments[i].flush_cone) {
            out_logits[i] = replay_cone_decoder(model, *sessions[i], segments[i].emit_logits);
        }
        if (!segments[i].flush_cone || !segments[i].emit_logits) {
            append_state_roots(*sessions[i], roots);
        }
    }
    mx::eval(roots);
}

void forward_decode_batch(const Model& model,
                          std::vector<Session*>& sessions,
                          const std::vector<int32_t>& tokens,
                          const std::vector<uint8_t>* is_image,
                          const EngramBatchInput* engram_inputs,
                          vf::precision::Plan plan,
                          Array& out_logits) {
    vf::precision::check(plan);
    if (sessions.size() != tokens.size()) {
        throw std::invalid_argument("sessions and tokens sizes must match");
    }
    const int w = static_cast<int>(sessions.size());
    if (w == 0) {
        out_logits = Array(0.0f);
        return;
    }

    const Config& cfg = model.config;
    const bool exact_lanes = (plan == vf::precision::exact) && w > 1;

    std::vector<int> start_positions(static_cast<size_t>(w), 0);
    std::vector<int> lane_lengths(static_cast<size_t>(w), 1);
    std::vector<std::vector<uint8_t>> single_masks(static_cast<size_t>(w));
    std::vector<const std::vector<uint8_t>*> lane_image_masks(static_cast<size_t>(w), nullptr);

    for (int i = 0; i < w; ++i) {
        if (sessions[static_cast<size_t>(i)]->cone.active) {
            flush_cone_tail(model, *sessions[static_cast<size_t>(i)], plan);
        }
        sessions[static_cast<size_t>(i)]->check_capacity(1);
        start_positions[static_cast<size_t>(i)] = sessions[static_cast<size_t>(i)]->cursor;
        if (is_image != nullptr && i < static_cast<int>(is_image->size())) {
            single_masks[static_cast<size_t>(i)] = {(*is_image)[static_cast<size_t>(i)]};
            lane_image_masks[static_cast<size_t>(i)] = &single_masks[static_cast<size_t>(i)];
        }
    }

    auto tok_buf = mx::allocator::malloc(tokens.size() * sizeof(int32_t));
    std::memcpy(tok_buf.buffer().raw_ptr(), tokens.data(), tokens.size() * sizeof(int32_t));
    Array tok_arr(std::move(tok_buf), {w}, mx::int32);

    auto emb = model.weights.embedding(tok_arr, model.key("embed"));
    if (emb.dtype() != mx::bfloat16) {
        emb = mx::astype(emb, mx::bfloat16);
    }
    Array h = mx::broadcast_to(mx::expand_dims(emb, 1), {w, cfg.hc_mult, cfg.hidden_size});
    Array pre_mix = make_identity_pre_mix(w, cfg.hc_mult);

    std::vector<LaneSharedAttn> shared_attns(static_cast<size_t>(w));
    for (int l = 0; l < cfg.num_layers; ++l) {
        auto [h_next, pre_next] = run_layer_cohort(model, l, h, pre_mix, sessions,
                                                   start_positions, lane_lengths,
                                                   lane_image_masks, shared_attns,
                                                   engram_inputs, exact_lanes, false);
        h = std::move(h_next);
        pre_mix = std::move(pre_next);
        if (((l + 1) % 8) == 0 && l + 1 < cfg.num_layers) {
            std::vector<Array> step_roots{h, pre_mix};
            for (const Session* s : sessions) {
                append_state_roots(*s, step_roots);
            }
            mx::async_eval(step_roots);
        }
    }

    for (int i = 0; i < w; ++i) {
        const bool img = is_image != nullptr && i < static_cast<int>(is_image->size()) &&
                         (*is_image)[static_cast<size_t>(i)] != 0;
        sessions[static_cast<size_t>(i)]->push_engram_history(tokens[static_cast<size_t>(i)], img);
        sessions[static_cast<size_t>(i)]->cursor += 1;
        sessions[static_cast<size_t>(i)]->cone.head_pos = sessions[static_cast<size_t>(i)]->cursor;
        sessions[static_cast<size_t>(i)]->cone.flushed_pos = sessions[static_cast<size_t>(i)]->cursor;
        sessions[static_cast<size_t>(i)]->cone.valid_start = sessions[static_cast<size_t>(i)]->cursor;
        sessions[static_cast<size_t>(i)]->cone.swa_synced_at_valid_start = true;
    }

    out_logits = final_readout(model, h, pre_mix, exact_lanes);
}

}  // namespace vf::dsv41
