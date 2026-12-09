#include "inkling2.hpp"

#include <mlx/config.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace vf::inkling2 {

Array block_attn_res(const std::vector<Array>& blocks,
                     const std::optional<Array>& partial,
                     const Array& query,
                     float eps) {
    std::vector<Array> stack_items;
    stack_items.reserve(blocks.size() + (partial.has_value() ? 1u : 0u));
    for (const auto& b : blocks) {
        stack_items.push_back(b.dtype() == mx::float32 ? b : mx::astype(b, mx::float32));
    }
    if (partial.has_value()) {
        stack_items.push_back(
            partial->dtype() == mx::float32 ? *partial : mx::astype(*partial, mx::float32));
    }
    if (stack_items.empty()) {
        throw std::invalid_argument("BlockAttnRes requires at least one block state");
    }

    if (stack_items.size() <= 6 && mx::default_device() == mx::Device::gpu) {
        return block_attn_res_metal(stack_items, query, eps);
    }

    // S: [T, M, D] FP32. Normalize both keys and values (attn_res_normalize_values = true).
    Array s = mx::stack(stack_items, 1);
    Array s_hat = unweighted_rms_norm_f32(s, eps);
    const int d = s_hat.shape(2);
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d));

    Array q_f = query.dtype() == mx::float32 ? query : mx::astype(query, mx::float32);
    const bool single_query = (q_f.ndim() == 1);
    if (single_query) {
        q_f = mx::reshape(q_f, {1, d});
    }
    // scores: [T, M, n_q] = (S_hat @ q^T) / sqrt(D).
    Array scores = mx::matmul(s_hat, mx::transpose(q_f)) * Array(inv_sqrt_d, mx::float32);
    Array alpha = mx::softmax(scores, 1);  // softmax over M block slots
    // y: [T, n_q, D] = alpha^T @ S_hat.
    Array y = mx::matmul(mx::transpose(alpha, {0, 2, 1}), s_hat);
    if (single_query) {
        return mx::squeeze(y, 1);
    }
    return y;
}

Array message_controller_mix(const Array& x,
                             const Array& message,
                             const MessageControllerWeights& w,
                             float eps,
                             bool exact_lanes) {
    Array x_f = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
    Array m_f = message.dtype() == mx::float32 ? message : mx::astype(message, mx::float32);
    Array u = mx::concatenate(
        {unweighted_rms_norm_f32(x_f, eps), unweighted_rms_norm_f32(m_f, eps)}, -1);
    Array z = linear_project(mx::astype(u, mx::bfloat16), w.down_weight, exact_lanes, mx::bfloat16);
    Array gates = mx::tanh(w.forget_gain
        ? linear_project(z, *w.forget_gain, exact_lanes, mx::float32)
        : mx::concatenate({linear_project(z, w.forget_weight, exact_lanes, mx::float32),
                           linear_project(z, w.gain_weight, exact_lanes, mx::float32)}, 1));
    const int d = x.shape(1);
    Array forget = mx::slice(gates, {0, 0}, {x.shape(0), d});
    Array gain = mx::slice(gates, {0, d}, {x.shape(0), 2 * d});
    return (Array(1.0f, mx::float32) - forget) * x_f + gain * m_f;
}

namespace {

struct CrossPassMessages {
    Array m_q;
    Array m_k;
    Array m_v;
    Array m_mlp;
};

struct VerifySconvInputs {
    Array k_in;
    Array v_in;
    Array attn_in;
    Array mlp_in;
};

struct TrunkResult {
    Array h_out;                           // [total_rows, D] BF16
    Array logits;                          // [rows_out, unpadded_vocab_size] F32
    std::vector<Array> target_hiddens;     // 4 tensors of [total_rows, D] BF16
    std::vector<std::optional<VerifySconvInputs>> verify_sconv_inputs;
};

inline Array embed_tokens_norm(const Inkling2Model& model, std::span<const int32_t> tokens) {
    const int vocab = model.config.unpadded_vocab_size;
    if (std::any_of(tokens.begin(), tokens.end(), [vocab](int32_t id) { return id < 0 || id >= vocab; })) {
        throw std::out_of_range("Inkling 2 token is outside the unpadded vocabulary");
    }
    Array ids(tokens.data(), {static_cast<int>(tokens.size())}, mx::int32);
    Array emb = mx::take(model.embed, ids, 0);
    return rms_norm_v2(emb, model.embed_norm, model.config.rms_norm_eps);
}

inline Array compute_softcapped_logits(const Array& h_out, const Inkling2Model& model,
                                       bool exact_lanes) {
    Array raw = linear_project(h_out, model.unembed, exact_lanes, mx::float32);
    const float cap = model.config.final_logit_softcapping;
    return Array(cap, mx::float32) * mx::tanh(raw / Array(cap, mx::float32));
}

// Run one logical visit across a ragged cohort of lanes (handles W=1 prefill,
// W>=1 ragged cohort prefill, W>=1 batched decode, and multi-token verify).
inline void run_logical_visit(const Inkling2Model& model,
                              std::span<const PrefillLane> lanes,
                              const std::vector<int>& ends,
                              const Array& lane_ends,
                              const std::optional<Array>& global_tau,
                              int visit_idx,
                              int phys_layer,
                              int pass_idx,
                              const std::optional<CrossPassMessages>& messages,
                              std::vector<Array>& blocks,
                              Array& partial,
                              std::vector<Array>& captured_targets,
                              bool exact_lanes,
                              std::vector<Array>& pending_roots,
                              std::span<std::optional<VerifySconvInputs>> verify_sconv_inputs) {
    const auto& cfg = model.config;
    const auto& lw = model.layers[static_cast<size_t>(phys_layer)];
    const int cid = cfg.cache_id(phys_layer, pass_idx);
    const bool is_global = cfg.is_global_physical_layer(phys_layer);
    const int total_rows = ends.back();
    const bool single_lane = (lanes.size() == 1);
    const int d = cfg.hidden_size;

    // DSpark target_layer_ids capture: visits 5, 23, 41 capture state.partial BEFORE the visit.
    for (int slot = 0; slot < 3; ++slot) {
        if (visit_idx == cfg.mtp_target_layer_ids[static_cast<size_t>(slot)]) {
            captured_targets[static_cast<size_t>(slot)] = mx::astype(partial, mx::bfloat16);
        }
    }

    // 1. Attention input via BlockAttnRes + optional MessageController + input norm(s).
    Array h_q(0.0f);
    Array h_k(0.0f);
    Array h_v(0.0f);
    if (is_global) {
        Array a_in = blocks.empty()
            ? mx::broadcast_to(mx::expand_dims(partial, 1), {total_rows, 3, d})
            : block_attn_res(blocks, partial,
                             model.attn_res_attn_queries[static_cast<size_t>(phys_layer - 1)],
                             cfg.rms_norm_eps);
        Array q_in = mx::squeeze(mx::slice(a_in, {0, 0, 0}, {total_rows, 1, d}), 1);
        Array k_in = mx::squeeze(mx::slice(a_in, {0, 1, 0}, {total_rows, 2, d}), 1);
        Array v_in = mx::squeeze(mx::slice(a_in, {0, 2, 0}, {total_rows, 3, d}), 1);
        if (messages.has_value()) {
            q_in = message_controller_mix(q_in, messages->m_q, lw.controllers->attn,
                                          cfg.rms_norm_eps, exact_lanes);
            k_in = message_controller_mix(k_in, messages->m_k, lw.controllers->k,
                                          cfg.rms_norm_eps, exact_lanes);
            v_in = message_controller_mix(v_in, messages->m_v, lw.controllers->v,
                                          cfg.rms_norm_eps, exact_lanes);
        }
        h_q = rms_norm_v2(q_in, *lw.q_input_norm, cfg.rms_norm_eps);
        h_k = rms_norm_v2(k_in, *lw.k_input_norm, cfg.rms_norm_eps);
        h_v = rms_norm_v2(v_in, *lw.v_input_norm, cfg.rms_norm_eps);
    } else {
        Array a_in = blocks.empty()
            ? partial
            : block_attn_res(blocks, partial,
                             model.attn_res_attn_queries[static_cast<size_t>(phys_layer - 1)],
                             cfg.rms_norm_eps);
        if (messages.has_value()) {
            Array q_in = message_controller_mix(a_in, messages->m_q, lw.controllers->attn,
                                                cfg.rms_norm_eps, exact_lanes);
            Array k_in = message_controller_mix(a_in, messages->m_k, lw.controllers->k,
                                                cfg.rms_norm_eps, exact_lanes);
            Array v_in = message_controller_mix(a_in, messages->m_v, lw.controllers->v,
                                                cfg.rms_norm_eps, exact_lanes);
            h_q = rms_norm_v2(q_in, *lw.attn_norm, cfg.rms_norm_eps);
            h_k = rms_norm_v2(k_in, *lw.attn_norm, cfg.rms_norm_eps);
            h_v = rms_norm_v2(v_in, *lw.attn_norm, cfg.rms_norm_eps);
        } else {
            Array h_shared = rms_norm_v2(a_in, *lw.attn_norm, cfg.rms_norm_eps);
            h_q = h_shared;
            h_k = h_shared;
            h_v = h_shared;
        }
    }

    // 2. Shared input projections across all lanes in the cohort/batch.
    const auto& aw = lw.attn;
    const int num_q = cfg.num_attention_heads;
    const int num_kv = cfg.num_key_value_heads;
    const int hd = cfg.head_dim;

    const auto project = [&](const Array& h, const Array& weight) {
        return linear_project(h, weight, exact_lanes, mx::bfloat16);
    };
    const bool shared_kv = aw.packed_kv && !messages;
    const int q_width = aw.wq_du.shape(0) + aw.wr_du.shape(0) + aw.gate_attn.shape(0) + aw.attn_sink_proj.shape(0);
    const auto q_weights = aw.packed_q_projection && aw.packed_kv && !shared_kv
        ? std::optional<Array>(mx::slice(*aw.packed_q_projection, {0, 0}, {q_width, d}))
        : aw.packed_q_projection;
    Array packed = q_weights ? project(h_q, *q_weights) : Array(0.f);
    int projection_offset = 0;
    const auto from_q_projection = [&](const Array& weight) -> ProjectionSlice {
        if (!q_weights) return project(h_q, weight);
        ProjectionSlice part(packed, projection_offset, weight.shape(0));
        projection_offset += part.width;
        return part;
    };
    auto q_all = from_q_projection(aw.wq_du);
    auto r_all = from_q_projection(aw.wr_du);
    auto g_all = from_q_projection(aw.gate_attn);
    auto sink_all = from_q_projection(aw.attn_sink_proj);
    auto k_all = shared_kv ? from_q_projection(aw.wk_dv) : ProjectionSlice(project(h_k, aw.wk_dv));
    auto v_all = shared_kv ? from_q_projection(aw.wv_dv) : ProjectionSlice(project(h_v, aw.wv_dv));

    const auto convolution = [&](Array SconvLayerState::*field, const auto& run) {
        std::vector<Array> states;
        states.reserve(lanes.size());
        for (const auto& lane : lanes) states.push_back(lane.session->sconv_state(cid).*field);
        SconvBatch result = run(states);
        for (size_t lane = 0; lane < lanes.size(); ++lane) {
            lanes[lane].session->sconv_state(cid).*field = result.state(static_cast<int>(lane));
        }
        return result.output;
    };
    const auto static_conv = [&](const ProjectionSlice& x, Array SconvLayerState::*field,
                                 const StaticSconvWeights& weights) {
        return convolution(field, [&](const auto& states) {
            return static_sconv_batch(x, states, lane_ends, weights);
        });
    };
    const auto kv_conv = [&](const ProjectionSlice& x, const Array& h, Array SconvLayerState::*field,
                             const auto& static_weights, const auto& dynamic_weights) {
        if (!is_global) return static_conv(x, field, *static_weights);
        return convolution(field, [&](const auto& states) {
            return dynamic_sconv_batch(x, h, states, lane_ends, *dynamic_weights, num_kv, hd, exact_lanes);
        });
    };
    Array k_conv = kv_conv(k_all, h_k, &SconvLayerState::k_conv, aw.k_sconv_static, aw.k_sconv_dynamic);
    Array v_conv = kv_conv(v_all, h_v, &SconvLayerState::v_conv, aw.v_sconv_static, aw.v_sconv_dynamic);
    const std::optional<Array> no_tau;
    auto prepared = qkv_r_prep(q_all, k_conv, v_conv, r_all, sink_all, aw.q_l2_clip_scale,
                               aw.rel_l2_clip_scale, is_global ? global_tau : no_tau, cfg);

    bool all_single_token = !single_lane && lanes.size() <= 4;
    if (all_single_token) {
        for (size_t i = 0; i < lanes.size(); ++i) {
            if (ends[i + 1] - ends[i] != 1) {
                all_single_token = false;
                break;
            }
        }
    }

    Array attention_all(0.0f);
    if (!is_global && all_single_token) {
        std::vector<const SwaRingKvCache*> rings;
        std::vector<int> start_positions;
        rings.reserve(lanes.size());
        start_positions.reserve(lanes.size());
        for (size_t i = 0; i < lanes.size(); ++i) {
            auto& sess = *lanes[i].session;
            auto& kv_slot = sess.kv_slot(cid);
            const int start_pos = sess.position();
            const int s0 = ends[i];
            const int s1 = ends[i + 1];
            Array k_h = mx::slice(prepared[1], {s0, 0, 0}, {s1, num_kv, hd});
            Array v_h = mx::slice(prepared[2], {s0, 0, 0}, {s1, num_kv, hd});
            kv_slot.append(k_h, v_h);
            kv_slot.retain_roots(start_pos, pending_roots);
            rings.push_back(&kv_slot.swa_ring);
            start_positions.push_back(start_pos);
        }
        Array attn_batch = inkling2_swa_attention_batch(
            prepared[0], prepared[3], prepared[4], aw.rel_logits_proj_t,
            rings, start_positions, cfg.sliding_window_size, cfg.rel_extent, hd, cfg.d_rel);
        attention_all = mx::reshape(attn_batch, {ends.back(), num_q * hd});
    } else {
        std::vector<Array> attention;
        attention.reserve(lanes.size());
        for (size_t i = 0; i < lanes.size(); ++i) {
            auto& sess = *lanes[i].session;
            auto& kv_slot = sess.kv_slot(cid);
            const int start_pos = sess.position();
            const int s0 = ends[i];
            const int s1 = ends[i + 1];
            const int lane_len = s1 - s0;
            const auto slice = [&](const Array& x) {
                return single_lane ? x : mx::slice(x, {s0, 0, 0}, {s1, x.shape(1), x.shape(2)});
            };
            Array q_h = slice(prepared[0]);
            Array k_h = slice(prepared[1]);
            Array v_h = slice(prepared[2]);
            Array r_h = slice(prepared[3]);
            Array sink_l = single_lane ? prepared[4] : mx::slice(prepared[4], {s0, 0}, {s1, num_q});

            Array attn_h(0.0f);
            if (!is_global && lane_len > cfg.swa_ring_slack) {
                Array k_lin = k_h;
                Array v_lin = v_h;
                int lin_base_pos = start_pos;
                if (start_pos > 0) {
                    auto [hk, hv] = kv_slot.swa_ring.read_window(start_pos);
                    lin_base_pos = start_pos - hk.shape(0);
                    k_lin = mx::concatenate({hk, k_h}, 0);
                    v_lin = mx::concatenate({hv, v_h}, 0);
                }
                attn_h = inkling2_swa_attention_linear(
                    q_h, r_h, sink_l, aw.rel_logits_proj_t, k_lin, v_lin,
                    start_pos, lin_base_pos, cfg.sliding_window_size, cfg.rel_extent,
                    hd, cfg.d_rel, exact_lanes);
                kv_slot.append(k_h, v_h);
                kv_slot.retain_roots(start_pos, pending_roots);
            } else {
                kv_slot.append(k_h, v_h);
                kv_slot.retain_roots(start_pos, pending_roots);
                const int total_len = start_pos + lane_len;

                attn_h = is_global
                    ? inkling2_global_attention_paged(q_h, r_h, sink_l, aw.rel_logits_proj_t,
                                                      kv_slot.global_pool, start_pos, total_len,
                                                      cfg.rel_extent, hd, cfg.d_rel, exact_lanes)
                    : inkling2_swa_attention_metal(q_h, r_h, sink_l, aw.rel_logits_proj_t,
                                                   kv_slot.swa_ring, start_pos, cfg.sliding_window_size,
                                                   cfg.rel_extent, hd, cfg.d_rel, exact_lanes);
            }

            attention.push_back(mx::reshape(attn_h, {lane_len, num_q * hd}));
        }
        attention_all = single_lane ? attention[0] : mx::concatenate(attention, 0);
    }
    Array attn_proj = project(gate_attn_metal(attention_all, g_all), aw.wo_ud);
    Array attn_out = static_conv(attn_proj, &SconvLayerState::attn_conv, lw.attn_sconv);

    // 4. MLP input via BlockAttnRes + optional MessageController + mlp_norm.
    const bool block_boundary = (phys_layer % cfg.n_layers_per_attn_res_block) == 0;
    Array m_in(0.0f);
    if (block_boundary) {
        std::vector<Array> tmp_blocks = blocks;
        tmp_blocks.push_back(partial);
        Array tmp_partial = mx::astype(attn_out, mx::float32);
        m_in = block_attn_res(tmp_blocks, tmp_partial,
                              model.attn_res_mlp_queries[static_cast<size_t>(phys_layer)],
                              cfg.rms_norm_eps);
    } else {
        Array tmp_partial = partial + mx::astype(attn_out, mx::float32);
        m_in = block_attn_res(blocks, tmp_partial,
                              model.attn_res_mlp_queries[static_cast<size_t>(phys_layer)],
                              cfg.rms_norm_eps);
    }
    if (messages.has_value()) {
        m_in = message_controller_mix(m_in, messages->m_mlp, lw.controllers->mlp,
                                      cfg.rms_norm_eps, exact_lanes);
    }
    Array h_mlp = rms_norm_v2(m_in, lw.mlp_norm, cfg.rms_norm_eps);

    // 5. Shared MoE forward across all lanes, then per-lane post-MLP static SConv.
    Array moe_raw = inkling2_moe_forward(h_mlp, lw.moe, cfg, exact_lanes);
    if (!verify_sconv_inputs.empty()) {
        auto k_in = k_all.view();
        auto v_in = v_all.view();
        verify_sconv_inputs[cid].emplace(VerifySconvInputs{k_in, v_in, attn_proj, moe_raw});
        pending_roots.insert(pending_roots.end(), {k_in, v_in, attn_proj, moe_raw});
    }
    Array mlp_out = static_conv(moe_raw, &SconvLayerState::mlp_conv, lw.mlp_sconv);
    for (const auto& lane : lanes) lane.session->sconv_state(cid).collect_roots(pending_roots);

    // 6. Finalize layer residual state in FP32.
    if (block_boundary) {
        blocks.push_back(partial);
        partial = mx::astype(attn_out, mx::float32) + mx::astype(mlp_out, mx::float32);
    } else {
        partial = partial + mx::astype(attn_out, mx::float32) + mx::astype(mlp_out, mx::float32);
    }
    // Pipeline every 6-visit block during large prefills so CPU graph building overlaps
    // GPU execution and transient MoE buffers recycle cleanly across the 48 visits.
    if (total_rows >= 256 && is_global && visit_idx + 1 < cfg.num_visits()) {
        std::vector<Array> stage = pending_roots;
        stage.push_back(partial);
        mx::async_eval(stage);
    }
}

// Execute the full 48-visit looped transformer trunk for one or more ragged lanes.
inline TrunkResult run_trunk_cohort(const Inkling2Model& model,
                                    std::span<const PrefillLane> lanes,
                                    bool exact_lanes,
                                    bool full_logits,
                                    bool update_positions_and_mtp,
                                    bool capture_sconv_inputs = false) {
    const auto& cfg = model.config;
    std::vector<int32_t> flat_tokens;
    std::vector<int> ends;
    ends.reserve(lanes.size() + 1);
    ends.push_back(0);
    for (const auto& lane : lanes) {
        flat_tokens.insert(flat_tokens.end(), lane.tokens.begin(), lane.tokens.end());
        ends.push_back(static_cast<int>(flat_tokens.size()));
    }
    const int total_rows = ends.back();
    if (total_rows <= 0) {
        throw std::invalid_argument("Inkling2 forward requires at least one token");
    }

    const Array lane_ends(ends.data(), {static_cast<int>(ends.size())}, mx::int32);
    std::optional<Array> global_tau;
    bool has_global_layer = false;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (cfg.is_global_physical_layer(l)) {
            has_global_layer = true;
            break;
        }
    }
    if (has_global_layer) {
        std::vector<Array> scales;
        for (const auto& lane : lanes) {
            scales.push_back(compute_log_scaling_tau(lane.session->position(), static_cast<int>(lane.tokens.size()),
                                                    cfg.log_scaling_n_floor, cfg.log_scaling_alpha));
        }
        global_tau = scales.size() == 1 ? scales.front() : mx::concatenate(scales, 0);
    }
    Array partial = mx::astype(embed_tokens_norm(model, flat_tokens), mx::float32);
    std::vector<Array> blocks;
    std::vector<Array> captured_targets(4, Array(0.0f));
    std::vector<Array> pending_roots;
    std::vector<std::optional<VerifySconvInputs>> verify_sconv_inputs(
        capture_sconv_inputs ? cfg.num_visits() : 0);

    int visit_idx = 0;

    // 1. Prelude: physical L0 .. core_start - 1 (pass_idx = 0).
    for (int l = 0; l < cfg.core_start; ++l) {
        run_logical_visit(model, lanes, ends, lane_ends, global_tau, visit_idx++, l, 0, std::nullopt,
                          blocks, partial, captured_targets, exact_lanes, pending_roots, verify_sconv_inputs);
    }

    // Save prelude snapshot for loop passes 1..num_passes-1.
    const Array prelude_partial = partial;
    const std::vector<Array> prelude_blocks = blocks;

    // 2. Core Pass 0: physical core_start .. core_end - 1 (pass_idx = 0, no messages).
    for (int l = cfg.core_start; l < cfg.core_end; ++l) {
        run_logical_visit(model, lanes, ends, lane_ends, global_tau, visit_idx++, l, 0, std::nullopt,
                          blocks, partial, captured_targets, exact_lanes, pending_roots, verify_sconv_inputs);
    }

    // 3. Core Passes 1 .. num_passes - 1.
    const int d = cfg.hidden_size;
    for (int p = 1; p < cfg.num_passes; ++p) {
        // Message bank skips prelude_blocks and the 1st block appended at core_start (prelude_partial).
        std::vector<Array> bank;
        const size_t bank_start = prelude_blocks.size() + 1;
        for (size_t bi = bank_start; bi < blocks.size(); ++bi) {
            bank.push_back(blocks[bi]);
        }
        bank.push_back(partial);

        partial = prelude_partial;
        blocks = prelude_blocks;

        for (int offset = 0; offset < cfg.core_len(); ++offset) {
            const int l = cfg.core_start + offset;
            Array q_attn = mx::slice(model.middle_cycle_cross_pass_queries,
                                     {2 * offset, 0}, {2 * offset + 1, d});
            Array q_k = mx::slice(model.middle_cycle_cross_pass_kv_queries,
                                  {2 * offset, 0}, {2 * offset + 1, d});
            Array q_v = mx::slice(model.middle_cycle_cross_pass_kv_queries,
                                  {2 * offset + 1, 0}, {2 * offset + 2, d});
            Array q_mlp = mx::slice(model.middle_cycle_cross_pass_queries,
                                    {2 * offset + 1, 0}, {2 * offset + 2, d});
            Array q_loop = mx::concatenate({q_attn, q_k, q_v, q_mlp}, 0);  // [4, D]
            Array msgs = block_attn_res(bank, std::nullopt, q_loop, cfg.rms_norm_eps);  // [T, 4, D]

            CrossPassMessages cpm{
                mx::squeeze(mx::slice(msgs, {0, 0, 0}, {total_rows, 1, d}), 1),
                mx::squeeze(mx::slice(msgs, {0, 1, 0}, {total_rows, 2, d}), 1),
                mx::squeeze(mx::slice(msgs, {0, 2, 0}, {total_rows, 3, d}), 1),
                mx::squeeze(mx::slice(msgs, {0, 3, 0}, {total_rows, 4, d}), 1),
            };
            run_logical_visit(model, lanes, ends, lane_ends, global_tau, visit_idx++, l, p, cpm,
                              blocks, partial, captured_targets, exact_lanes, pending_roots, verify_sconv_inputs);
        }
    }

    // 4. Coda: physical core_end .. num_hidden_layers - 1 (pass_idx = 0).
    for (int l = cfg.core_end; l < cfg.num_hidden_layers; ++l) {
        run_logical_visit(model, lanes, ends, lane_ends, global_tau, visit_idx++, l, 0, std::nullopt,
                          blocks, partial, captured_targets, exact_lanes, pending_roots, verify_sconv_inputs);
    }

    // 5. Final BlockAttnRes + norm + target slot 3 capture (visit == num_visits).
    Array h_final = block_attn_res(blocks, partial, model.attn_res_output_query, cfg.rms_norm_eps);
    Array h_out = rms_norm_v2(h_final, model.norm, cfg.rms_norm_eps);
    captured_targets[3] = h_out;

    // 6. Readout logits (last token per lane unless full_logits is requested).
    Array h_readout(0.0f);
    if (full_logits) {
        h_readout = h_out;
    } else if (lanes.size() == 1) {
        h_readout = mx::slice(h_out, {total_rows - 1, 0}, {total_rows, d});
    } else {
        std::vector<Array> last_rows;
        last_rows.reserve(lanes.size());
        for (size_t i = 0; i < lanes.size(); ++i) {
            last_rows.push_back(mx::slice(h_out, {ends[i + 1] - 1, 0}, {ends[i + 1], d}));
        }
        h_readout = mx::concatenate(last_rows, 0);
    }
    Array logits = compute_softcapped_logits(h_readout, model, exact_lanes);

    // 7. Update session positions, last target hidden states, and optional MTP context KV.
    if (update_positions_and_mtp) {
        for (size_t i = 0; i < lanes.size(); ++i) {
            auto& sess = *lanes[i].session;
            const int start_pos = sess.position();
            const int s0 = ends[i];
            const int s1 = ends[i + 1];

            if (model.mtp) {
                std::vector<Array> lane_targets;
                std::vector<Array> lane_last_targets;
                lane_targets.reserve(4);
                lane_last_targets.reserve(4);
                for (int t = 0; t < 4; ++t) {
                    if (captured_targets[static_cast<size_t>(t)].ndim() != 2) {
                        throw std::logic_error("missing captured target hidden state for MTP");
                    }
                    Array seg = (lanes.size() == 1)
                        ? captured_targets[static_cast<size_t>(t)]
                        : mx::slice(captured_targets[static_cast<size_t>(t)], {s0, 0}, {s1, d});
                    lane_last_targets.push_back(mx::slice(seg, {s1 - s0 - 1, 0}, {s1 - s0, d}));
                    lane_targets.push_back(std::move(seg));
                }
                inject_mtp_context_kv(model, sess, lane_targets, start_pos, exact_lanes);
                for (int ml = 0; ml < cfg.mtp_num_layers; ++ml) {
                    sess.mtp_kv(ml).retain_roots(start_pos, pending_roots);
                }
                sess.set_last_target_hiddens(std::move(lane_last_targets));
            }
            sess.collect_state_roots(pending_roots);
            sess.set_position(start_pos + (s1 - s0));
        }
    }

    pending_roots.push_back(logits);
    mx::eval(pending_roots);
    return {h_out, logits, std::move(captured_targets), std::move(verify_sconv_inputs)};
}

Array run_trunk_lanes(const Inkling2Model& model, std::span<const PrefillLane> lanes,
                         bool exact_lanes, bool full_logits) {
    constexpr size_t width = 4;
    if (lanes.size() <= width) {
        return run_trunk_cohort(model, lanes, exact_lanes, full_logits, true).logits;
    }
    std::vector<Array> outputs;
    for (size_t first = 0; first < lanes.size(); first += width) {
        const auto group = lanes.subspan(first, std::min(width, lanes.size() - first));
        outputs.push_back(run_trunk_cohort(model, group, exact_lanes, full_logits, true).logits);
    }
    return mx::concatenate(outputs, 0);
}

}  // namespace

Array forward_prefill(const Inkling2Model& model,
                      Inkling2Session& session,
                      std::span<const int32_t> tokens,
                      vf::precision::Plan plan,
                      bool full_logits) {
    PrefillLane lane{&session, tokens};
    return forward_prefill_cohort(model, std::span<const PrefillLane>(&lane, 1), plan, full_logits);
}

Array forward_prefill_cohort(const Inkling2Model& model,
                             std::span<const PrefillLane> lanes,
                             vf::precision::Plan plan,
                             bool full_logits) {
    vf::precision::check(plan);
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    return run_trunk_lanes(model, lanes, plan == vf::precision::exact, full_logits);
}

Array forward_decode_batch(const Inkling2Model& model,
                           std::vector<Inkling2Session*>& sessions,
                           std::span<const int32_t> tokens,
                           vf::precision::Plan plan) {
    vf::precision::check(plan);
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    if (sessions.empty() || sessions.size() != tokens.size()) {
        throw std::invalid_argument("Inkling2 decode_batch requires matching non-empty sessions and tokens");
    }
    std::vector<PrefillLane> lanes;
    lanes.reserve(sessions.size());
    for (size_t i = 0; i < sessions.size(); ++i) {
        lanes.push_back({sessions[i], tokens.subspan(i, 1)});
    }
    // Decode always uses row-exact kernels for 0-ULP W=1 vs W=4 parity.
    return run_trunk_lanes(model, lanes, true, false);
}

MtpVerifyResult forward_mtp_verify(const Inkling2Model& model,
                                   Inkling2Session& session,
                                   std::span<const int32_t> tokens,
                                   vf::precision::Plan plan,
                                   std::span<const uint32_t> stop_ids) {
    vf::precision::check(plan);
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    const auto& cfg = model.config;
    const int seq_len = static_cast<int>(tokens.size());
    if (seq_len < 2 || seq_len > cfg.swa_ring_slack) {
        throw std::invalid_argument("Inkling2 mtp_verify supports 2..swa_ring_slack tokens");
    }

    // Save pre-verify state (O(1) KV lengths + zero-copy SConv handles).
    const StepMark saved = session.capture_step_mark();
    const int saved_pos = saved.position;

    PrefillLane lane{&session, tokens};
    TrunkResult tr = run_trunk_cohort(
        model, std::span<const PrefillLane>(&lane, 1), true, true, false, true);

    Array argmax_arr = mx::argmax(tr.logits, -1);
    Array finite = mx::all(mx::isfinite(tr.logits));
    mx::eval({argmax_arr, finite});
    if (!finite.item<bool>()) {
        session.restore_step_mark(saved);
        throw std::runtime_error("non-finite Inkling2 verification logits");
    }

    MtpVerifyResult res;
    res.argmax.resize(static_cast<size_t>(seq_len));
    const uint32_t* arg_ptr = argmax_arr.data<uint32_t>();
    for (int i = 0; i < seq_len; ++i) {
        res.argmax[static_cast<size_t>(i)] = static_cast<int32_t>(arg_ptr[i]);
    }

    int accepted = 0;
    for (int i = 0; i + 1 < seq_len; ++i) {
        const int32_t tok = res.argmax[static_cast<size_t>(i)];
        const bool is_stop = std::find(stop_ids.begin(), stop_ids.end(),
                                       static_cast<uint32_t>(tok)) != stop_ids.end();
        if (tok == tokens[static_cast<size_t>(i + 1)] && !is_stop) {
            ++accepted;
        } else {
            break;
        }
    }
    const int kept = accepted + 1;
    res.accepted_drafts = accepted;
    res.kept_inputs = kept;
    for (int i = 0; i < kept; ++i) {
        res.emitted.push_back(res.argmax[static_cast<size_t>(i)]);
    }

    const auto prefix = [kept](const Array& input) {
        return mx::slice(input, {0, 0}, {kept, input.shape(1)});
    };
    if (kept < seq_len) {
        // Rejected rows sit inside the slack of each sliding-window ring. Keep the
        // projected KV prefix and rebuild only the short convolution histories.
        for (int cid = 0; cid < cfg.num_visits(); ++cid) {
            session.kv_slot(cid).truncate(saved_pos + kept);
            const auto& inputs = tr.verify_sconv_inputs[cid].value();
            const auto& before = saved.sconv_states[cid];
            auto& conv = session.sconv_state(cid);
            conv.k_conv = next_sconv_state(before.k_conv, prefix(inputs.k_in));
            conv.v_conv = next_sconv_state(before.v_conv, prefix(inputs.v_in));
            conv.attn_conv = next_sconv_state(before.attn_conv, prefix(inputs.attn_in));
            conv.mlp_conv = next_sconv_state(before.mlp_conv, prefix(inputs.mlp_in));
        }
    }

    std::vector<Array> pending;
    if (model.mtp) {
        if (kept < seq_len) {
            for (auto& target : tr.target_hiddens) {
                target = prefix(target);
            }
        }
        inject_mtp_context_kv(model, session, tr.target_hiddens, saved_pos, true);
        for (int ml = 0; ml < cfg.mtp_num_layers; ++ml) {
            session.mtp_kv(ml).retain_roots(saved_pos, pending);
        }
        std::vector<Array> last_h;
        last_h.reserve(4);
        for (const auto& target : tr.target_hiddens) {
            last_h.push_back(mx::slice(target, {kept - 1, 0}, {kept, cfg.hidden_size}));
        }
        session.set_last_target_hiddens(std::move(last_h));
    }
    session.collect_state_roots(pending);
    mx::eval(pending);
    session.set_position(saved_pos + kept);
    return res;
}

}  // namespace vf::inkling2

// ---------------------------------------------------------------------------
// C ABI exports for Rust FFI integration
// ---------------------------------------------------------------------------

struct VfInkling2Model {
    vf::inkling2::Inkling2Model inner;
};

struct VfInkling2Session {
    vf::inkling2::Inkling2Session inner;
};

extern "C" {

VfInkling2Model* vf_inkling2_model_create(const vf::inkling2::NativeConfig* cfg) {
    if (!cfg) return nullptr;
    try {
        return new VfInkling2Model{vf::inkling2::Inkling2Model(cfg->config())};
    } catch (...) {
        return nullptr;
    }
}

void vf_inkling2_model_destroy(VfInkling2Model* model) {
    delete model;
}

int vf_inkling2_load_tensor(VfInkling2Model* model, const char* name,
                            const vf::inkling2::TensorView* tensor) {
    if (!model || !name || !tensor) return -1;
    try {
        vf::inkling2::load_tensor(model->inner, name, *tensor);
        return 0;
    } catch (...) {
        return -1;
    }
}

int vf_inkling2_load_expert_nvfp4(VfInkling2Model* model, int32_t layer, int32_t projection,
                                  const vf::inkling2::TensorView* weight_u8,
                                  const vf::inkling2::TensorView* scales_u8,
                                  const vf::inkling2::TensorView* amax_f32,
                                  float outer_scale_denominator) {
    if (!model || !weight_u8 || !scales_u8 || !amax_f32) return -1;
    try {
        vf::inkling2::load_expert_nvfp4(
            model->inner, layer, projection, *weight_u8, *scales_u8, *amax_f32,
            outer_scale_denominator);
        return 0;
    } catch (...) {
        return -1;
    }
}

int vf_inkling2_load_expert_mxfp8(VfInkling2Model* model, int32_t layer, int32_t projection,
                                  const vf::inkling2::TensorView* weight_u8,
                                  const vf::inkling2::TensorView* scales_u8) {
    if (!model || !weight_u8 || !scales_u8) return -1;
    try {
        vf::inkling2::load_expert_mxfp8(model->inner, layer, projection, *weight_u8, *scales_u8);
        return 0;
    } catch (...) {
        return -1;
    }
}

int vf_inkling2_load_mtp_tensor(VfInkling2Model* model, const char* name,
                                const vf::inkling2::TensorView* tensor) {
    if (!model || !name || !tensor) return -1;
    try {
        vf::inkling2::load_mtp_tensor(model->inner, name, *tensor);
        return 0;
    } catch (...) {
        return -1;
    }
}

int vf_inkling2_finish_weights(VfInkling2Model* model) {
    if (!model) return -1;
    try {
        model->inner.prepare_derived_weights();
        model->inner.validate();
        return 0;
    } catch (...) {
        return -1;
    }
}

uint64_t vf_inkling2_model_weight_bytes(const VfInkling2Model* model) {
    return model ? model->inner.weight_bytes() : 0;
}

VfInkling2Session* vf_inkling2_session_create(const VfInkling2Model* model) {
    if (!model) return nullptr;
    try {
        return new VfInkling2Session{vf::inkling2::Inkling2Session(model->inner.config)};
    } catch (...) {
        return nullptr;
    }
}

void vf_inkling2_session_destroy(VfInkling2Session* session) {
    delete session;
}

void vf_inkling2_session_reset(VfInkling2Session* session) {
    if (session) session->inner.reset();
}

int32_t vf_inkling2_session_position(const VfInkling2Session* session) {
    return session ? session->inner.position() : 0;
}

uint64_t vf_inkling2_session_state_bytes(const VfInkling2Session* session) {
    return session ? static_cast<uint64_t>(session->inner.state_bytes()) : 0;
}

uint64_t vf_inkling2_session_savepoint(VfInkling2Session* session) {
    if (!session) return 0;
    try {
        return session->inner.savepoint();
    } catch (...) {
        return 0;
    }
}

int vf_inkling2_session_rollback(VfInkling2Session* session, uint64_t id) {
    if (!session) return -1;
    try {
        session->inner.rollback(id);
        return 0;
    } catch (...) {
        return -1;
    }
}

int vf_inkling2_session_commit(VfInkling2Session* session, uint64_t id) {
    if (!session) return -1;
    try {
        session->inner.commit(id);
        return 0;
    } catch (...) {
        return -1;
    }
}

int vf_inkling2_prefill_cohort(const VfInkling2Model* model,
                               const VfInkling2PrefillLane* lanes,
                               size_t lane_count,
                               uint32_t plan,
                               float* logits_out,
                               size_t logits_cap) {
    if (!model || !lanes || lane_count == 0 || !logits_out) return -1;
    try {
        std::vector<vf::inkling2::PrefillLane> vec;
        vec.reserve(lane_count);
        for (size_t i = 0; i < lane_count; ++i) {
            if (!lanes[i].session || !lanes[i].tokens || lanes[i].token_count == 0) return -1;
            vec.push_back({&lanes[i].session->inner,
                           std::span<const int32_t>(lanes[i].tokens, lanes[i].token_count)});
        }
        auto logits = vf::inkling2::forward_prefill_cohort(model->inner, vec, plan, false);
        auto cont = mlx::core::contiguous(logits);
        mlx::core::eval(cont);
        const size_t count = cont.size();
        if (count > logits_cap) return -1;
        std::memcpy(logits_out, cont.data<float>(), count * sizeof(float));
        return 0;
    } catch (...) {
        return -1;
    }
}

int vf_inkling2_decode_batch(const VfInkling2Model* model,
                             VfInkling2Session* const* sessions,
                             const int32_t* tokens,
                             size_t width,
                             uint32_t plan,
                             float* logits_out,
                             size_t logits_cap) {
    if (!model || !sessions || !tokens || width == 0 || !logits_out) return -1;
    try {
        std::vector<vf::inkling2::Inkling2Session*> vec;
        vec.reserve(width);
        for (size_t i = 0; i < width; ++i) {
            if (!sessions[i]) return -1;
            vec.push_back(&sessions[i]->inner);
        }
        auto logits = vf::inkling2::forward_decode_batch(
            model->inner, vec, std::span<const int32_t>(tokens, width), plan);
        auto cont = mlx::core::contiguous(logits);
        mlx::core::eval(cont);
        const size_t count = cont.size();
        if (count > logits_cap) return -1;
        std::memcpy(logits_out, cont.data<float>(), count * sizeof(float));
        return 0;
    } catch (...) {
        return -1;
    }
}

int vf_inkling2_mtp_propose(const VfInkling2Model* model,
                            const VfInkling2Session* session,
                            int32_t anchor_id,
                            uint32_t plan,
                            int32_t* draft_tokens_out,
                            size_t draft_cap) {
    if (!model || !session || !draft_tokens_out) return -1;
    try {
        auto res = vf::inkling2::forward_mtp_propose(model->inner, session->inner, anchor_id, plan);
        if (res.draft_tokens.size() > draft_cap) return -1;
        std::memcpy(draft_tokens_out, res.draft_tokens.data(),
                    res.draft_tokens.size() * sizeof(int32_t));
        return static_cast<int>(res.draft_tokens.size());
    } catch (...) {
        return -1;
    }
}

int vf_inkling2_mtp_verify(const VfInkling2Model* model,
                           VfInkling2Session* session,
                           const int32_t* tokens,
                           size_t token_count,
                           uint32_t plan,
                           const uint32_t* stop_ids,
                           size_t stop_count,
                           VfInkling2VerifyOut* out) {
    if (!model || !session || !tokens || token_count < 2 || !out) return -1;
    try {
        auto res = vf::inkling2::forward_mtp_verify(
            model->inner, session->inner,
            std::span<const int32_t>(tokens, token_count), plan,
            std::span<const uint32_t>(stop_ids, stop_count));
        if (res.emitted.size() > 16) return -1;
        std::memset(out, 0, sizeof(*out));
        for (size_t i = 0; i < res.emitted.size(); ++i) {
            out->emitted[i] = res.emitted[i];
        }
        out->accepted_drafts = res.accepted_drafts;
        out->kept_inputs = res.kept_inputs;
        return 0;
    } catch (...) {
        return -1;
    }
}

}  // extern "C"
