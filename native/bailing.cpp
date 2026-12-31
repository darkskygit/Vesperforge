#include "stream_sync.hpp"
#include "bailing.hpp"

#include <mlx/config.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace vf::bailing {

namespace {

// Set VESPERFORGE_BAILING_DECODE_STAGE_ASYNC=0 to disable per-group async_eval
// during decode and verify and fall back to full-model state root collection.
inline bool bailing_decode_stage_async_enabled() {
    const char* env = std::getenv("VESPERFORGE_BAILING_DECODE_STAGE_ASYNC");
    return !env || std::strcmp(env, "0") != 0;
}

// Set VESPERFORGE_BAILING_ASYNC_TAIL_COMMIT=0 to keep synchronous mx::eval at
// the end of decode and verify commits.
inline bool bailing_async_tail_commit_enabled() {
    const char* env = std::getenv("VESPERFORGE_BAILING_ASYNC_TAIL_COMMIT");
    return !env || std::strcmp(env, "0") != 0;
}

inline void collect_decode_layer_range_roots(BailingSession& sess, int start_pos,
                                             int layer_begin, int layer_end,
                                             std::vector<Array>& out) {
    const auto& cfg = sess.config();
    for (int s = layer_begin; s < layer_end; ++s) {
        if (cfg.is_mla_layer(s)) {
            sess.mla_kv(s).retain_append_roots(start_pos, out);
        } else {
            sess.kda_state(s).collect_roots(out);
        }
    }
}

inline Array bailing_dense_mlp_forward(const Array& x, const BailingLayerWeights& lw,
                                       float swiglu_limit, bool exact_lanes) {
    const auto& w = *lw.dense_mlp;
    if (lw.packed_dense_gate_up.out_dim == 0) {
        return dense_mlp_forward(x, w, swiglu_limit, exact_lanes);
    }
    auto [g, u] = project_fp8_parts(
        x, lw.packed_dense_gate_up, std::array{&w.gate_proj, &w.up_proj}, exact_lanes);
    return linear_project(clip_swiglu(g, u, swiglu_limit), w.down_proj, exact_lanes);
}

inline Array kda_layer_decode_batch(const Array& x, const KdaLayerWeights& weights,
                                    std::vector<BailingSession*>& sessions, int layer,
                                    const BailingV3Config& config, bool exact_lanes) {
    const int width = static_cast<int>(sessions.size());
    const int num_heads = config.num_heads;
    const int head_dim = config.head_dim;
    const int proj_dim = num_heads * head_dim;
    const int k_conv = config.short_conv_kernel_size;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    // Read each weight matrix once across all W lanes with row-exact reduction order.
    auto [q_raw, k_raw, v_raw, f_raw, g_raw] = kda_project_inputs(x, weights, exact_lanes);
    Array b_raw = linear_project(x, weights.b_proj, exact_lanes);

    if (k_conv == 4 && kda_cohort_eligible(width, 1, head_dim)) {
        std::array<KdaLayerState*, 4> states = {nullptr, nullptr, nullptr, nullptr};
        for (int lane = 0; lane < width; ++lane) {
            states[static_cast<size_t>(lane)] = &sessions[static_cast<size_t>(lane)]->kda_state(layer);
        }
        Array gated = vf_bailing_kda_cohort_apply_lanes(
            q_raw, k_raw, v_raw, f_raw, b_raw, g_raw,
            weights, states, width, 1, config, true, true);
        return linear_project(gated, weights.o_proj, exact_lanes);
    }

    std::vector<Array> gated_lanes;
    gated_lanes.reserve(static_cast<size_t>(width));
    for (int lane = 0; lane < width; ++lane) {
        auto& st = sessions[static_cast<size_t>(lane)]->kda_state(layer);
        Array ql = mx::slice(q_raw, {lane, 0}, {lane + 1, proj_dim});
        Array kl = mx::slice(k_raw, {lane, 0}, {lane + 1, proj_dim});
        Array vl = mx::slice(v_raw, {lane, 0}, {lane + 1, proj_dim});
        Array fl = mx::slice(f_raw, {lane, 0}, {lane + 1, proj_dim});
        Array gl = mx::slice(g_raw, {lane, 0}, {lane + 1, proj_dim});
        Array bl = mx::slice(b_raw, {lane, 0}, {lane + 1, num_heads});

        if (k_conv == 4 && kda_metal_dim_supported(head_dim)) {
            KdaFusedGatedResult fus = vf_bailing_kda_fused_gated_metal(
                ql, kl, vl, fl, bl, gl,
                st.conv_q, st.conv_k, st.conv_v,
                weights.q_conv1d, weights.k_conv1d, weights.v_conv1d,
                weights.a_log, weights.dt_bias, weights.o_norm, st.recurrent,
                num_heads, head_dim, q_scale, config.rms_norm_eps, config.kda_lower_bound,
                true, true, true);
            st.conv_q = fus.next_cq;
            st.conv_k = fus.next_ck;
            st.conv_v = fus.next_cv;
            st.recurrent = fus.state_out;
            gated_lanes.push_back(std::move(fus.gated));
            continue;
        }

        auto [qc, next_cq] = kda_causal_conv1d_silu(ql, st.conv_q, weights.q_conv1d, k_conv);
        auto [kc, next_ck] = kda_causal_conv1d_silu(kl, st.conv_k, weights.k_conv1d, k_conv);
        auto [vc, next_cv] = kda_causal_conv1d_silu(vl, st.conv_v, weights.v_conv1d, k_conv);

        Array q_h = kda_l2_norm(mx::reshape(qc, {1, num_heads, head_dim}),
                                q_scale, config.rms_norm_eps);
        Array k_h = kda_l2_norm(mx::reshape(kc, {1, num_heads, head_dim}),
                                1.0f, config.rms_norm_eps);
        Array v_h = mx::reshape(vc, {1, num_heads, head_dim});

        Array g_log = kda_safe_gate_log_decay(
            fl, weights.a_log, weights.dt_bias, num_heads, head_dim, config.kda_lower_bound);
        Array beta = mx::sigmoid(mx::astype(bl, mx::float32));

        auto [o_f32, next_rec] = kda_recurrence_scalar(q_h, k_h, v_h, g_log, beta, st.recurrent);
        st.conv_q = next_cq;
        st.conv_k = next_ck;
        st.conv_v = next_cv;
        st.recurrent = next_rec;

        gated_lanes.push_back(
            kda_output_gate(o_f32, gl, weights.o_norm, num_heads, head_dim, config.rms_norm_eps));
    }

    Array gated = width == 1 ? gated_lanes[0] : mx::concatenate(gated_lanes, 0);
    return linear_project(gated, weights.o_proj, exact_lanes);
}

inline Array mla_layer_decode_batch(const Array& x, const MlaLayerWeights& weights,
                                    std::vector<BailingSession*>& sessions, int layer,
                                    const BailingV3Config& config, bool exact_lanes) {
    const int width = static_cast<int>(sessions.size());
    const int num_heads = config.num_heads;
    const int qk_dim = config.qk_head_dim();
    const int nope_dim = config.qk_nope_dim;
    const int rope_dim = config.qk_rope_dim;
    const int r_kv = config.kv_lora_rank;

    // Shared-weight batched Q, KV_a, and gate projections across all W lanes.
    auto [q_in, kv_a] = mla_project_q_and_kv_a(x, weights, config, exact_lanes);
    Array q_flat = Array(0.0f);
    if (config.q_lora_rank.has_value()) {
        Array qa_norm = rms_norm(q_in, *weights.q_a_layernorm, config.rms_norm_eps);
        q_flat = linear_project(qa_norm, *weights.q_b_proj, exact_lanes);
    } else {
        q_flat = std::move(q_in);
    }

    std::array<MlaRopeSpan, 4> spans{};
    for (int lane = 0; lane < width; ++lane) {
        spans[static_cast<size_t>(lane)] = {lane + 1, sessions[static_cast<size_t>(lane)]->rope_pos()};
    }
    const std::span<const MlaRopeSpan> span_view(spans.data(), static_cast<size_t>(width));
    auto [c_kv_all_lanes, k_pe_rot_all_lanes] =
        mla_kv_prep_spans_fused(kv_a, weights.kv_a_layernorm, span_view, config);
    Array g_gate_all = mx::sigmoid(linear_project(x, weights.g_proj, exact_lanes, mx::float32));

    auto [w_uk, w_uv] = mla_decompose_kv_b(weights, config);
    Array w_uv_t = mla_cached_w_uv_t(weights, config);
    const float scale = mla_softmax_scale(config);
    Array q_h_all = mx::reshape(q_flat, {width, num_heads, qk_dim});
    Array q_pe_rot_all = apply_interleaved_yarn_rope_spans(
        mx::slice(q_h_all, {0, 0, nope_dim}, {width, num_heads, qk_dim}), span_view, config, false);

    bool all_paged = width > 1;
    std::array<const PagedLatentKvPool*, 4> kv_pools{nullptr, nullptr, nullptr, nullptr};
    std::array<int, 4> kv_positions{0, 0, 0, 0};
    for (int lane = 0; lane < width; ++lane) {
        auto* sess = sessions[static_cast<size_t>(lane)];
        auto& kv_pool = sess->mla_kv(layer);
        const int kv_pos = sess->position();
        Array c_kv = width == 1
            ? c_kv_all_lanes
            : mx::slice(c_kv_all_lanes, {lane, 0}, {lane + 1, r_kv});
        Array k_pe_rot = width == 1
            ? k_pe_rot_all_lanes
            : mx::slice(k_pe_rot_all_lanes, {lane, 0}, {lane + 1, rope_dim});
        kv_pool.append(c_kv, k_pe_rot);
        kv_pools[static_cast<size_t>(lane)] = &kv_pool;
        kv_positions[static_cast<size_t>(lane)] = kv_pos;
        if (!mla_decode_paged_supported(r_kv, rope_dim, kv_pool.page_rows())) {
            all_paged = false;
        }
    }

    Array attn_cat(0.0f);
    if (all_paged) {
        Array q_nope_all = mx::slice(q_h_all, {0, 0, 0}, {width, num_heads, nope_dim});
        attn_cat = mla_attention_decode_batch_fused(
            q_nope_all, q_pe_rot_all,
            std::span<const PagedLatentKvPool* const>(kv_pools.data(), static_cast<size_t>(width)),
            std::span<const int>(kv_positions.data(), static_cast<size_t>(width)),
            g_gate_all, w_uk, w_uv_t, scale, exact_lanes);
    } else {
        std::vector<Array> attn_lanes;
        attn_lanes.reserve(static_cast<size_t>(width));
        for (int lane = 0; lane < width; ++lane) {
            const auto& kv_pool = *kv_pools[static_cast<size_t>(lane)];
            const int kv_pos = kv_positions[static_cast<size_t>(lane)];

            Array q_nope = mx::slice(q_h_all, {lane, 0, 0}, {lane + 1, num_heads, nope_dim});
            Array q_pe_rot = width == 1
                ? q_pe_rot_all
                : mx::slice(q_pe_rot_all, {lane, 0, 0}, {lane + 1, num_heads, rope_dim});
            Array g_lane = mx::slice(g_gate_all, {lane, 0}, {lane + 1, num_heads});

            if (mla_decode_paged_supported(r_kv, rope_dim, kv_pool.page_rows())) {
                attn_lanes.push_back(mla_attention_decode_fused(
                    q_nope, q_pe_rot, kv_pool, g_lane, w_uk, w_uv_t, kv_pos, scale, exact_lanes));
            } else {
                attn_lanes.push_back(mla_attention_absorbed(
                    q_nope, q_pe_rot, kv_pool, g_lane, w_uk, w_uv, kv_pos, scale));
            }
        }
        attn_cat = width == 1 ? attn_lanes[0] : mx::concatenate(attn_lanes, 0);
    }

    return linear_project(attn_cat, weights.dense, exact_lanes);
}

inline Array kda_layer_prefill_cohort(const Array& x, const KdaLayerWeights& weights,
                                      std::span<const PrefillLane> lanes,
                                      const std::vector<int>& ends, int layer,
                                      const BailingV3Config& config, bool exact_lanes,
                                      std::vector<Array>& pending) {
    const int num_heads = config.num_heads;
    const int head_dim = config.head_dim;
    const int proj_dim = num_heads * head_dim;
    const int k_conv = config.short_conv_kernel_size;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const bool single = lanes.size() == 1;

    // Share all six input projections across the full ragged cohort once per layer.
    auto [q_raw, k_raw, v_raw, f_raw, g_raw] = kda_project_inputs(x, weights, exact_lanes);
    Array b_raw = linear_project(x, weights.b_proj, exact_lanes);

    const int width = static_cast<int>(lanes.size());
    bool short_cohort_lanes = (k_conv == 4 && width >= 2 && width <= 4 &&
                               ends.size() == lanes.size() + 1 && ends[0] == 0);
    int max_len = 0;
    std::array<int, 5> lane_offsets = {0, 0, 0, 0, 0};
    if (short_cohort_lanes) {
        for (int i = 0; i < width; ++i) {
            const int len_i = ends[static_cast<size_t>(i + 1)] - ends[static_cast<size_t>(i)];
            if (len_i < 1 || len_i >= 64) {
                short_cohort_lanes = false;
                break;
            }
            lane_offsets[static_cast<size_t>(i + 1)] = ends[static_cast<size_t>(i + 1)];
            max_len = std::max(max_len, len_i);
        }
    }
    if (short_cohort_lanes && kda_cohort_eligible(width, max_len, head_dim)) {
        std::array<KdaLayerState*, 4> states = {nullptr, nullptr, nullptr, nullptr};
        for (int i = 0; i < width; ++i) {
            states[static_cast<size_t>(i)] = &lanes[static_cast<size_t>(i)].session->kda_state(layer);
        }
        Array gated = vf_bailing_kda_cohort_apply_lanes(
            q_raw, k_raw, v_raw, f_raw, b_raw, g_raw,
            weights, states, width, lane_offsets, config, true, true, &pending);
        return linear_project(gated, weights.o_proj, exact_lanes);
    }

    bool long_cohort_lanes = (k_conv == 4 && width >= 1 && width <= 4 &&
                              ends.size() == lanes.size() + 1 && ends[0] == 0);
    int long_max_len = 0;
    std::array<int, 5> long_lane_offsets = {0, 0, 0, 0, 0};
    if (long_cohort_lanes) {
        for (int i = 0; i < width; ++i) {
            const int len_i = ends[static_cast<size_t>(i + 1)] - ends[static_cast<size_t>(i)];
            if (len_i < 1) {
                long_cohort_lanes = false;
                break;
            }
            long_lane_offsets[static_cast<size_t>(i + 1)] = ends[static_cast<size_t>(i + 1)];
            long_max_len = std::max(long_max_len, len_i);
        }
    }
    if (long_cohort_lanes &&
        kda_prefill_fused_cohort_eligible(width, long_max_len, num_heads, head_dim)) {
        std::array<KdaLayerState*, 4> states = {nullptr, nullptr, nullptr, nullptr};
        for (int i = 0; i < width; ++i) {
            states[static_cast<size_t>(i)] = &lanes[static_cast<size_t>(i)].session->kda_state(layer);
        }
        Array gated = vf_bailing_kda_prefill_cohort_apply_lanes(
            q_raw, k_raw, v_raw, f_raw, b_raw, g_raw,
            weights, states, width, long_lane_offsets, config, true, true, &pending);
        return linear_project(gated, weights.o_proj, exact_lanes);
    }

    std::vector<Array> gated_lanes;
    gated_lanes.reserve(lanes.size());
    for (size_t i = 0; i < lanes.size(); ++i) {
        auto& st = lanes[i].session->kda_state(layer);
        const int s0 = ends[i];
        const int s1 = ends[i + 1];
        const int seq_len = s1 - s0;
        Array ql = single ? q_raw : mx::slice(q_raw, {s0, 0}, {s1, proj_dim});
        Array kl = single ? k_raw : mx::slice(k_raw, {s0, 0}, {s1, proj_dim});
        Array vl = single ? v_raw : mx::slice(v_raw, {s0, 0}, {s1, proj_dim});
        Array fl = single ? f_raw : mx::slice(f_raw, {s0, 0}, {s1, proj_dim});
        Array gl = single ? g_raw : mx::slice(g_raw, {s0, 0}, {s1, proj_dim});
        Array bl = single ? b_raw : mx::slice(b_raw, {s0, 0}, {s1, num_heads});

        if (k_conv == 4 && kda_metal_dim_supported(head_dim)) {
            KdaFusedGatedResult fus = vf_bailing_kda_fused_gated_metal(
                ql, kl, vl, fl, bl, gl,
                st.conv_q, st.conv_k, st.conv_v,
                weights.q_conv1d, weights.k_conv1d, weights.v_conv1d,
                weights.a_log, weights.dt_bias, weights.o_norm, st.recurrent,
                num_heads, head_dim, q_scale, config.rms_norm_eps, config.kda_lower_bound,
                true, true, true);
            st.conv_q = fus.next_cq;
            st.conv_k = fus.next_ck;
            st.conv_v = fus.next_cv;
            st.recurrent = fus.state_out;
            st.collect_roots(pending);
            gated_lanes.push_back(std::move(fus.gated));
            continue;
        }

        auto [qc, next_cq] = kda_causal_conv1d_silu(ql, st.conv_q, weights.q_conv1d, k_conv);
        auto [kc, next_ck] = kda_causal_conv1d_silu(kl, st.conv_k, weights.k_conv1d, k_conv);
        auto [vc, next_cv] = kda_causal_conv1d_silu(vl, st.conv_v, weights.v_conv1d, k_conv);

        Array q_h = kda_l2_norm(mx::reshape(qc, {seq_len, num_heads, head_dim}),
                                q_scale, config.rms_norm_eps);
        Array k_h = kda_l2_norm(mx::reshape(kc, {seq_len, num_heads, head_dim}),
                                1.0f, config.rms_norm_eps);
        Array v_h = mx::reshape(vc, {seq_len, num_heads, head_dim});

        Array g_log = kda_safe_gate_log_decay(
            fl, weights.a_log, weights.dt_bias, num_heads, head_dim, config.kda_lower_bound);
        Array beta = mx::sigmoid(mx::astype(bl, mx::float32));

        auto [o_f32, next_rec] = (seq_len == 1)
            ? kda_recurrence_scalar(q_h, k_h, v_h, g_log, beta, st.recurrent)
            : kda_recurrence_chunk_wy(q_h, k_h, v_h, g_log, beta, st.recurrent,
                                      config.kda_chunk_size);
        st.conv_q = next_cq;
        st.conv_k = next_ck;
        st.conv_v = next_cv;
        st.recurrent = next_rec;
        st.collect_roots(pending);

        gated_lanes.push_back(
            kda_output_gate(o_f32, gl, weights.o_norm, num_heads, head_dim, config.rms_norm_eps));
    }

    Array gated = single ? gated_lanes[0] : mx::concatenate(gated_lanes, 0);
    return linear_project(gated, weights.o_proj, exact_lanes);
}

inline Array kda_layer_verify_batch(const Array& x, const KdaLayerWeights& weights,
                                    std::span<const PrefillLane> lanes,
                                    const std::vector<int>& ends, int layer,
                                    const BailingV3Config& config,
                                    std::vector<std::vector<KdaReplayRecord>>& records,
                                    std::vector<KdaCohortReplayRecord>& cohort_records) {
    const int num_heads = config.num_heads;
    const int head_dim = config.head_dim;
    const int proj_dim = num_heads * head_dim;
    const int k_conv = config.short_conv_kernel_size;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const bool single = lanes.size() == 1;
    const int slot = config.kda_slot(layer);

    auto [q_raw, k_raw, v_raw, f_raw, g_raw] = kda_project_inputs(x, weights, true);
    Array b_raw = linear_project(x, weights.b_proj, true);

    const int width = static_cast<int>(lanes.size());
    bool cohort_short_lanes = (k_conv == 4 && width >= 2 && width <= 4 &&
                               ends.size() == lanes.size() + 1 && ends[0] == 0);
    int max_t = 0;
    std::array<int, 5> lane_offsets = {0, 0, 0, 0, 0};
    if (cohort_short_lanes) {
        const int t_first = ends[1] - ends[0];
        bool all_equal = true;
        int min_t = t_first;
        max_t = t_first;
        lane_offsets[0] = 0;
        for (int i = 0; i < width; ++i) {
            const int ti = ends[static_cast<size_t>(i + 1)] - ends[static_cast<size_t>(i)];
            lane_offsets[static_cast<size_t>(i + 1)] = ends[static_cast<size_t>(i + 1)];
            if (ti != t_first) {
                all_equal = false;
            }
            min_t = std::min(min_t, ti);
            max_t = std::max(max_t, ti);
        }
        cohort_short_lanes = (min_t >= 1) && ((all_equal && max_t < 64) || max_t <= 2);
    }
    if (cohort_short_lanes && kda_cohort_eligible(width, max_t, head_dim)) {
        KdaCohortReplayRecord crec;
        crec.q_raw = q_raw;
        crec.k_raw = k_raw;
        crec.v_raw = v_raw;
        crec.f_raw = f_raw;
        crec.b_raw = b_raw;
        crec.width = width;
        crec.t0 = max_t;
        crec.lane_offsets = lane_offsets;
        cohort_records[static_cast<size_t>(slot)] = std::move(crec);

        std::array<KdaLayerState*, 4> states = {nullptr, nullptr, nullptr, nullptr};
        for (int i = 0; i < width; ++i) {
            states[static_cast<size_t>(i)] = &lanes[static_cast<size_t>(i)].session->kda_state(layer);
        }
        Array gated = vf_bailing_kda_cohort_apply_lanes(
            q_raw, k_raw, v_raw, f_raw, b_raw, g_raw,
            weights, states, width, lane_offsets, config, false, false);
        return linear_project(gated, weights.o_proj, true);
    }

    if (records.empty()) {
        records.assign(lanes.size(),
                       std::vector<KdaReplayRecord>(static_cast<size_t>(config.num_kda_slots())));
    }

    std::vector<Array> gated_lanes;
    gated_lanes.reserve(lanes.size());
    for (size_t i = 0; i < lanes.size(); ++i) {
        const auto& st = lanes[i].session->kda_state(layer);
        const int s0 = ends[i];
        const int s1 = ends[i + 1];
        const int seq_len = s1 - s0;
        Array ql = single ? q_raw : mx::slice(q_raw, {s0, 0}, {s1, proj_dim});
        Array kl = single ? k_raw : mx::slice(k_raw, {s0, 0}, {s1, proj_dim});
        Array vl = single ? v_raw : mx::slice(v_raw, {s0, 0}, {s1, proj_dim});
        Array fl = single ? f_raw : mx::slice(f_raw, {s0, 0}, {s1, proj_dim});
        Array gl = single ? g_raw : mx::slice(g_raw, {s0, 0}, {s1, proj_dim});
        Array bl = single ? b_raw : mx::slice(b_raw, {s0, 0}, {s1, num_heads});

        KdaReplayRecord rec;
        rec.q_raw = std::move(ql);
        rec.k_raw = std::move(kl);
        rec.v_raw = std::move(vl);
        rec.f_raw = std::move(fl);
        rec.b_raw = std::move(bl);
        if (k_conv == 4 && kda_metal_dim_supported(head_dim)) {
            KdaFusedGatedResult fus = vf_bailing_kda_fused_gated_metal(
                rec.q_raw, rec.k_raw, rec.v_raw, rec.f_raw, rec.b_raw, gl,
                st.conv_q, st.conv_k, st.conv_v,
                weights.q_conv1d, weights.k_conv1d, weights.v_conv1d,
                weights.a_log, weights.dt_bias, weights.o_norm, st.recurrent,
                num_heads, head_dim, q_scale, config.rms_norm_eps, config.kda_lower_bound,
                false, false, true);
            gated_lanes.push_back(std::move(fus.gated));
        } else {
            auto [q_conv, unused_cq] = kda_causal_conv1d_silu(rec.q_raw, st.conv_q, weights.q_conv1d, k_conv);
            auto [k_conv_out, unused_ck] = kda_causal_conv1d_silu(rec.k_raw, st.conv_k, weights.k_conv1d, k_conv);
            auto [v_conv, unused_cv] = kda_causal_conv1d_silu(rec.v_raw, st.conv_v, weights.v_conv1d, k_conv);
            (void)unused_cq;
            (void)unused_ck;
            (void)unused_cv;

            Array q_h = kda_l2_norm(mx::reshape(q_conv, {seq_len, num_heads, head_dim}),
                                    q_scale, config.rms_norm_eps);
            Array k_h = kda_l2_norm(mx::reshape(k_conv_out, {seq_len, num_heads, head_dim}),
                                    1.0f, config.rms_norm_eps);
            Array v_h = mx::reshape(v_conv, {seq_len, num_heads, head_dim});
            Array g_log = kda_safe_gate_log_decay(
                rec.f_raw, weights.a_log, weights.dt_bias, num_heads, head_dim, config.kda_lower_bound);
            Array beta = mx::sigmoid(mx::astype(rec.b_raw, mx::float32));
            auto [o_f32, unused_rec] = kda_recurrence_scalar(q_h, k_h, v_h, g_log, beta, st.recurrent);
            (void)unused_rec;
            gated_lanes.push_back(
                kda_output_gate(o_f32, gl, weights.o_norm, num_heads, head_dim, config.rms_norm_eps));
        }
        records[i][static_cast<size_t>(slot)] = std::move(rec);
    }

    Array gated = single ? gated_lanes[0] : mx::concatenate(gated_lanes, 0);
    return linear_project(gated, weights.o_proj, true);
}

inline Array mla_layer_draft_batch(const Array& x, const MlaLayerWeights& weights,
                                   std::span<const MtpDraftLane> lanes, int layer,
                                   const BailingV3Config& config) {
    const int width = static_cast<int>(lanes.size());
    const int num_heads = config.num_heads;
    const int qk_dim = config.qk_head_dim();
    const int nope_dim = config.qk_nope_dim;
    const int rope_dim = config.qk_rope_dim;
    const int r_kv = config.kv_lora_rank;

    auto [q_in, kv_a] = mla_project_q_and_kv_a(x, weights, config, true);
    Array q_flat = Array(0.0f);
    if (config.q_lora_rank.has_value()) {
        Array qa_norm = rms_norm(q_in, *weights.q_a_layernorm, config.rms_norm_eps);
        q_flat = linear_project(qa_norm, *weights.q_b_proj, true);
    } else {
        q_flat = std::move(q_in);
    }

    std::array<MlaRopeSpan, 4> spans{};
    for (int lane = 0; lane < width; ++lane) {
        spans[static_cast<size_t>(lane)] = {lane + 1, lanes[static_cast<size_t>(lane)].position};
    }
    const std::span<const MlaRopeSpan> span_view(spans.data(), static_cast<size_t>(width));
    auto [c_kv_all, k_pe_rot_all] =
        mla_kv_prep_spans_fused(kv_a, weights.kv_a_layernorm, span_view, config);
    Array g_gate_all = mx::sigmoid(linear_project(x, weights.g_proj, true, mx::float32));

    auto [w_uk, w_uv] = mla_decompose_kv_b(weights, config);
    Array w_uv_t = mla_cached_w_uv_t(weights, config);
    const float scale = mla_softmax_scale(config);
    Array q_h_all = mx::reshape(q_flat, {width, num_heads, qk_dim});
    Array q_pe_rot_all = apply_interleaved_yarn_rope_spans(
        mx::slice(q_h_all, {0, 0, nope_dim}, {width, num_heads, qk_dim}), span_view, config, false);

    bool all_paged = width > 1;
    std::array<const PagedLatentKvPool*, 4> kv_pools{nullptr, nullptr, nullptr, nullptr};
    std::array<int, 4> kv_positions{0, 0, 0, 0};
    for (int lane = 0; lane < width; ++lane) {
        auto& kv_pool = lanes[static_cast<size_t>(lane)].session->mla_kv(layer);
        const int pos = lanes[static_cast<size_t>(lane)].position;
        if (kv_pool.length() > pos) {
            kv_pool.truncate(pos);
        }
        Array c_kv = width == 1
            ? c_kv_all
            : mx::slice(c_kv_all, {lane, 0}, {lane + 1, r_kv});
        Array k_pe_rot = width == 1
            ? k_pe_rot_all
            : mx::slice(k_pe_rot_all, {lane, 0}, {lane + 1, rope_dim});
        kv_pool.append(c_kv, k_pe_rot);
        kv_pools[static_cast<size_t>(lane)] = &kv_pool;
        kv_positions[static_cast<size_t>(lane)] = pos;
        if (!mla_decode_paged_supported(r_kv, rope_dim, kv_pool.page_rows())) {
            all_paged = false;
        }
    }

    Array attn_cat(0.0f);
    if (all_paged) {
        Array q_nope_all = mx::slice(q_h_all, {0, 0, 0}, {width, num_heads, nope_dim});
        attn_cat = mla_attention_decode_batch_fused(
            q_nope_all, q_pe_rot_all,
            std::span<const PagedLatentKvPool* const>(kv_pools.data(), static_cast<size_t>(width)),
            std::span<const int>(kv_positions.data(), static_cast<size_t>(width)),
            g_gate_all, w_uk, w_uv_t, scale, true);
    } else {
        std::vector<Array> attn_lanes;
        attn_lanes.reserve(static_cast<size_t>(width));
        for (int lane = 0; lane < width; ++lane) {
            const auto& kv_pool = *kv_pools[static_cast<size_t>(lane)];
            const int pos = kv_positions[static_cast<size_t>(lane)];

            Array q_nope = mx::slice(q_h_all, {lane, 0, 0}, {lane + 1, num_heads, nope_dim});
            Array q_pe_rot = width == 1
                ? q_pe_rot_all
                : mx::slice(q_pe_rot_all, {lane, 0, 0}, {lane + 1, num_heads, rope_dim});
            Array g_lane = mx::slice(g_gate_all, {lane, 0}, {lane + 1, num_heads});

            if (mla_decode_paged_supported(r_kv, rope_dim, kv_pool.page_rows())) {
                attn_lanes.push_back(mla_attention_decode_fused(
                    q_nope, q_pe_rot, kv_pool, g_lane, w_uk, w_uv_t, pos, scale, true));
            } else {
                attn_lanes.push_back(mla_attention_absorbed(
                    q_nope, q_pe_rot, kv_pool, g_lane, w_uk, w_uv, pos, scale));
            }
        }
        attn_cat = width == 1 ? attn_lanes[0] : mx::concatenate(attn_lanes, 0);
    }

    return linear_project(attn_cat, weights.dense, true);
}

inline Array mla_layer_prefill_cohort(const Array& x, const MlaLayerWeights& weights,
                                      std::span<const PrefillLane> lanes,
                                      const std::vector<int>& ends, int layer,
                                      const BailingV3Config& config, bool exact_lanes,
                                      std::vector<Array>& pending, bool prune_queries) {
    const int total_rows = ends.back();
    const int num_heads = config.num_heads;
    const int qk_dim = config.qk_head_dim();
    const int nope_dim = config.qk_nope_dim;
    const int rope_dim = config.qk_rope_dim;
    const int r_kv = config.kv_lora_rank;
    const bool single = lanes.size() == 1;

    // Share Q, KV_a + kv_a_layernorm + RoPE, and sigmoid gate projections across the cohort.
    auto [q_in, kv_a] = mla_project_q_and_kv_a(x, weights, config, exact_lanes);
    Array q_flat = Array(0.0f);
    if (config.q_lora_rank.has_value()) {
        if (!weights.q_a_layernorm || !weights.q_b_proj) {
            throw std::invalid_argument("flash MLA requires q_a_proj, q_a_layernorm, and q_b_proj");
        }
        Array qa_norm = rms_norm(q_in, *weights.q_a_layernorm, config.rms_norm_eps);
        q_flat = linear_project(qa_norm, *weights.q_b_proj, exact_lanes);
    } else {
        q_flat = std::move(q_in);
    }

    std::array<MlaRopeSpan, 4> spans{};
    for (size_t i = 0; i < lanes.size(); ++i) {
        spans[i] = {ends[i + 1], lanes[i].session->position()};
    }
    const std::span<const MlaRopeSpan> span_view(spans.data(), lanes.size());
    auto [c_kv_all, k_pe_rot_all] =
        mla_kv_prep_spans_fused(kv_a, weights.kv_a_layernorm, span_view, config);
    Array g_gate_all = mx::sigmoid(linear_project(x, weights.g_proj, exact_lanes, mx::float32));

    const float scale = mla_softmax_scale(config);
    const bool flash_ok = !exact_lanes &&
                          mla_prefill_flash_supported(nope_dim, rope_dim, config.v_head_dim);
    std::optional<Array> kv_b_bf16;
    Array q_h_all = mx::reshape(q_flat, {total_rows, num_heads, qk_dim});
    bool any_flash = false;
    bool all_flash = flash_ok && !lanes.empty() && lanes.size() <= 4;
    if (flash_ok) {
        for (size_t i = 0; i < lanes.size(); ++i) {
            if (ends[i + 1] - ends[i] > 8) {
                any_flash = true;
            } else {
                all_flash = false;
            }
        }
    }
    if (all_flash) {
        std::array<int, 4> skips{};
        bool any_skip = false;
        const int tile_rows = mla_prefill_detail::kBlockQ;
        for (size_t i = 0; i < lanes.size(); ++i) {
            const int lane_len = ends[i + 1] - ends[i];
            skips[i] = prune_queries && !lanes[i].session->mtp_enabled
                ? ((lane_len - 1) / tile_rows) * tile_rows : 0;
            if (skips[i] > 0) {
                any_skip = true;
            }
        }
        if (lanes.size() >= 2 || any_skip) {
            kv_b_bf16 = mla_cached_kv_b_bf16(weights);
            std::array<MlaRopeSpan, 4> flash_spans{};
            std::array<int, 4> q_offsets{};
            int active_q = 0;
            size_t active_span_count = 0;
            std::optional<Array> q_pe_rot_flash_all;
            if (!any_skip) {
                for (size_t i = 0; i < lanes.size(); ++i) {
                    q_offsets[i] = ends[i];
                }
                active_q = total_rows;
                q_pe_rot_flash_all.emplace(apply_interleaved_yarn_rope_spans(
                    mx::slice(q_h_all, {0, 0, nope_dim}, {total_rows, num_heads, qk_dim}),
                    span_view, config, true));
            } else {
                std::vector<Array> q_pe_parts;
                q_pe_parts.reserve(lanes.size());
                for (size_t i = 0; i < lanes.size(); ++i) {
                    const int s0 = ends[i];
                    const int s1 = ends[i + 1];
                    const int valid_i = (s1 - s0) - skips[i];
                    q_offsets[i] = active_q;
                    if (valid_i > 0) {
                        q_pe_parts.push_back(mx::slice(
                            q_h_all, {s0 + skips[i], 0, nope_dim}, {s1, num_heads, qk_dim}));
                        active_q += valid_i;
                        flash_spans[active_span_count++] = {
                            active_q, lanes[i].session->position() + skips[i]};
                    }
                }
                if (active_q > 0) {
                    Array q_pe_active = q_pe_parts.size() == 1
                        ? std::move(q_pe_parts[0])
                        : mx::concatenate(q_pe_parts, 0);
                    q_pe_rot_flash_all.emplace(apply_interleaved_yarn_rope_spans(
                        q_pe_active,
                        std::span<const MlaRopeSpan>(flash_spans.data(), active_span_count),
                        config, true));
                }
            }

            std::array<MlaFlashPostLane, 4> post_lanes{};
            for (size_t i = 0; i < lanes.size(); ++i) {
                auto& sess = *lanes[i].session;
                auto& kv_pool = sess.mla_kv(layer);
                const int start_pos = sess.position();
                const int s0 = ends[i];
                const int s1 = ends[i + 1];
                const int lane_len = s1 - s0;
                const int skip = skips[i];
                const int valid = lane_len - skip;

                Array c_kv = single ? c_kv_all : mx::slice(c_kv_all, {s0, 0}, {s1, r_kv});
                Array k_pe_rot = single ? k_pe_rot_all : mx::slice(k_pe_rot_all, {s0, 0}, {s1, rope_dim});
                kv_pool.append(c_kv, k_pe_rot);
                kv_pool.retain_append_roots(start_pos, pending);

                post_lanes[i].lane_rows = lane_len;
                post_lanes[i].skip_rows = skip;
                if (valid > 0 && q_pe_rot_flash_all.has_value()) {
                    Array q_nope_act = mx::slice(
                        q_h_all, {s0 + skip, 0, 0}, {s1, num_heads, nope_dim});
                    Array q_pe_act = (active_q == valid)
                        ? *q_pe_rot_flash_all
                        : mx::slice(*q_pe_rot_flash_all,
                                    {0, q_offsets[i], 0},
                                    {num_heads, q_offsets[i] + valid, rope_dim});
                    auto raw = mla_prefill_flash_paged_raw(
                        q_nope_act, q_pe_act, kv_pool, *kv_b_bf16,
                        start_pos + skip, scale, nope_dim, config.v_head_dim, true);
                    if (raw.has_state) {
                        post_lanes[i].o_run = std::move(raw.o_run);
                        post_lanes[i].l_run = std::move(raw.l_run);
                        post_lanes[i].valid_rows = valid;
                    }
                }
            }

            Array attn_cat = mla_flash_post_lanes(
                std::span<const MlaFlashPostLane>(post_lanes.data(), lanes.size()),
                g_gate_all, num_heads, config.v_head_dim);
            return linear_project(attn_cat, weights.dense, exact_lanes);
        }
    }
    std::optional<Array> q_pe_rot_all;
    if (!any_flash) {
        q_pe_rot_all.emplace(apply_interleaved_yarn_rope_spans(
            mx::slice(q_h_all, {0, 0, nope_dim}, {total_rows, num_heads, qk_dim}),
            span_view, config, false));
    }

    bool all_paged = bailing_mla_cohort_hoist_enabled() &&
        lanes.size() >= 2 && !any_flash && q_pe_rot_all.has_value();
    if (all_paged) {
        for (size_t i = 0; i < lanes.size(); ++i) {
            const int lane_len = ends[i + 1] - ends[i];
            const auto& kv_pool = lanes[i].session->mla_kv(layer);
            if (lane_len < 1 || lane_len > 8 ||
                !mla_decode_paged_supported(r_kv, rope_dim, kv_pool.page_rows())) {
                all_paged = false;
                break;
            }
        }
    }

    bool absorb_lanes = false;
    if (all_paged) {
        absorb_lanes = exact_lanes && mla_absorb_lanes_supported(
            q_h_all, *q_pe_rot_all, g_gate_all, mla_decompose_kv_b(weights, config).first,
            mla_cached_w_uv_t(weights, config), ends);
        // The joined row product keeps the single-row order for up to 8 rows only.
        all_paged = absorb_lanes || total_rows <= 8;
    }

    if (absorb_lanes) {
        const auto queries = mla_absorb_uk_rows_lanes(
            q_h_all, *q_pe_rot_all, mla_decompose_kv_b(weights, config).first, ends);
        std::vector<Array> o_lanes;
        o_lanes.reserve(lanes.size());
        std::vector<Array> lane_tail;
        for (size_t i = 0; i < lanes.size(); ++i) {
            auto& sess = *lanes[i].session;
            auto& kv_pool = sess.mla_kv(layer);
            const int start_pos = sess.position();
            kv_pool.append(mx::slice(c_kv_all, {ends[i], 0}, {ends[i + 1], r_kv}),
                           mx::slice(k_pe_rot_all, {ends[i], 0}, {ends[i + 1], rope_dim}));
            kv_pool.retain_append_roots(start_pos, pending);
            o_lanes.push_back(mla_decode_paged_2pass(
                queries[i].first, queries[i].second, kv_pool, start_pos, scale, &lane_tail, i + 1 < lanes.size()));
        }
        if (!lane_tail.empty()) mx::eval(lane_tail);
        Array attn_cat = mla_absorb_uv_rows_lanes(
            o_lanes, g_gate_all, mla_cached_w_uv_t(weights, config), ends);
        return linear_project(attn_cat, weights.dense, exact_lanes);
    }

    if (all_paged) {
        auto [w_uk, w_uv] = mla_decompose_kv_b(weights, config);
        (void)w_uv;
        Array w_uv_t = mla_cached_w_uv_t(weights, config);
        Array q_nope_all = mx::slice(q_h_all, {0, 0, 0}, {total_rows, num_heads, nope_dim});
        Array qn_h_all = mx::transpose(mx::astype(q_nope_all, mx::float32), {1, 0, 2});
        Array qp_h_all = mx::transpose(mx::astype(*q_pe_rot_all, mx::float32), {1, 0, 2});
        const bool exact_rows = exact_lanes;
        Array q_abs_all = row_exact_matmul(qn_h_all, w_uk, exact_rows);

        std::vector<Array> o_lanes;
        o_lanes.reserve(lanes.size());
        std::vector<Array> lane_tail;
        for (size_t i = 0; i < lanes.size(); ++i) {
            auto& sess = *lanes[i].session;
            auto& kv_pool = sess.mla_kv(layer);
            const int start_pos = sess.position();
            const int s0 = ends[i];
            const int s1 = ends[i + 1];
            Array c_kv = mx::slice(c_kv_all, {s0, 0}, {s1, r_kv});
            Array k_pe_rot = mx::slice(k_pe_rot_all, {s0, 0}, {s1, rope_dim});
            kv_pool.append(c_kv, k_pe_rot);
            kv_pool.retain_append_roots(start_pos, pending);
            Array qa_l = mx::slice(q_abs_all, {0, s0, 0}, {num_heads, s1, r_kv});
            Array qp_l = mx::slice(qp_h_all, {0, s0, 0}, {num_heads, s1, rope_dim});
            o_lanes.push_back(mla_decode_paged_2pass(qa_l, qp_l, kv_pool, start_pos, scale, &lane_tail, i + 1 < lanes.size()));
        }

        if (!lane_tail.empty()) mx::eval(lane_tail);
        Array o_lat = mx::concatenate(o_lanes, 1);
        Array g_h = mx::transpose(
            g_gate_all.dtype() == mx::float32 ? g_gate_all : mx::astype(g_gate_all, mx::float32),
            {1, 0});
        o_lat = o_lat * mx::expand_dims(g_h, -1);
        Array y_h = row_exact_matmul(o_lat, w_uv_t, exact_rows);
        Array y = mx::transpose(y_h, {1, 0, 2});
        Array attn_cat = mx::astype(mx::reshape(y, {total_rows, num_heads * y.shape(2)}), mx::bfloat16);
        return linear_project(attn_cat, weights.dense, exact_lanes);
    }

    std::vector<Array> attn_lanes;
    attn_lanes.reserve(lanes.size());
    for (size_t i = 0; i < lanes.size(); ++i) {
        auto& sess = *lanes[i].session;
        auto& kv_pool = sess.mla_kv(layer);
        const int start_pos = sess.position();
        const int s0 = ends[i];
        const int s1 = ends[i + 1];
        const int lane_len = s1 - s0;

        Array q_nope = mx::slice(q_h_all, {s0, 0, 0}, {s1, num_heads, nope_dim});
        Array c_kv = single ? c_kv_all : mx::slice(c_kv_all, {s0, 0}, {s1, r_kv});
        Array k_pe_rot = single ? k_pe_rot_all : mx::slice(k_pe_rot_all, {s0, 0}, {s1, rope_dim});
        Array g_lane = single ? g_gate_all : mx::slice(g_gate_all, {s0, 0}, {s1, num_heads});

        const bool use_flash = flash_ok && lane_len > 8;
        const int tile_rows = mla_prefill_detail::kBlockQ;
        const int skip = use_flash && prune_queries && !sess.mtp_enabled
            ? ((lane_len - 1) / tile_rows) * tile_rows : 0;

        kv_pool.append(c_kv, k_pe_rot);
        kv_pool.retain_append_roots(start_pos, pending);
        const int total_k = kv_pool.length();

        if (use_flash) {
            Array q_pe = mx::slice(q_h_all, {s0, 0, nope_dim}, {s1, num_heads, qk_dim});
            if (!kv_b_bf16) {
                kv_b_bf16 = mla_cached_kv_b_bf16(weights);
            }
            if (skip == 0) {
                Array q_pe_rot = apply_interleaved_yarn_rope(q_pe, start_pos, config, true);
                attn_lanes.push_back(mla_prefill_flash_paged(
                    q_nope, q_pe_rot, kv_pool, g_lane, *kv_b_bf16, start_pos, scale,
                    nope_dim, config.v_head_dim, true));
            } else {
                // Keep the final query tile in its original lane order and at its original KV offset.
                Array q_pe_tail = apply_interleaved_yarn_rope(
                    mx::slice(q_pe, {skip, 0, 0}, {lane_len, num_heads, rope_dim}),
                    start_pos + skip, config, true);
                Array tail = mla_prefill_flash_paged(
                    mx::slice(q_nope, {skip, 0, 0}, {lane_len, num_heads, nope_dim}),
                    q_pe_tail,
                    kv_pool, mx::slice(g_lane, {skip, 0}, {lane_len, num_heads}),
                    *kv_b_bf16, start_pos + skip, scale, nope_dim, config.v_head_dim, true);
                // Preserve the cohort row count for the output projection and MoE kernel dispatch.
                Array prefix = mx::zeros({skip, num_heads * config.v_head_dim}, tail.dtype());
                attn_lanes.push_back(mx::concatenate({prefix, tail}, 0));
            }
        } else {
            Array q_pe_rot = q_pe_rot_all
                ? (single ? *q_pe_rot_all : mx::slice(*q_pe_rot_all, {s0, 0, 0}, {s1, num_heads, rope_dim}))
                : apply_interleaved_yarn_rope(
                    mx::slice(q_h_all, {s0, 0, nope_dim}, {s1, num_heads, qk_dim}), start_pos, config);
            if (lane_len >= 1 && lane_len <= 8 &&
                mla_decode_paged_supported(r_kv, rope_dim, kv_pool.page_rows())) {
                auto [w_uk, w_uv] = mla_decompose_kv_b(weights, config);
                (void)w_uv;
                Array w_uv_t = mla_cached_w_uv_t(weights, config);
                attn_lanes.push_back(mla_attention_decode_fused(
                    q_nope, q_pe_rot, kv_pool, g_lane, w_uk, w_uv_t, start_pos, scale, exact_lanes));
            } else {
                auto [w_uk, w_uv] = mla_decompose_kv_b(weights, config);
                const bool use_absorbed = total_k > config.absorb_prefill_threshold || lane_len <= 8;
                if (use_absorbed) {
                    attn_lanes.push_back(mla_attention_absorbed(
                        q_nope, q_pe_rot, kv_pool, g_lane, w_uk, w_uv, start_pos, scale, exact_lanes));
                } else {
                    auto [c_hist, k_hist] = kv_pool.read_latent(total_k);
                    attn_lanes.push_back(mla_attention_expanded(
                        q_nope, q_pe_rot, c_hist, k_hist, g_lane, w_uk, w_uv, start_pos, scale, exact_lanes));
                }
            }
        }
    }

    Array attn_cat = single ? attn_lanes[0] : mx::concatenate(attn_lanes, 0);
    return linear_project(attn_cat, weights.dense, exact_lanes);
}

void forward_mtp_cache_prefix_kv_batch(const BailingModel& model,
                                       std::span<const MtpPrefixKvLane> lanes,
                                       vf::precision::Plan plan,
                                       bool exact_lanes = true) {
    vf::precision::check(plan);
    if (lanes.empty()) return;
    if (!model.mtp) {
        throw std::invalid_argument("model has no NextN MTP layer");
    }
    mtp_cache_prefix_kv_batch(model.embedding_table(), *model.mtp, lanes, model.config, exact_lanes);
}

void fold_mtp_prefix_cohort(const BailingModel& model,
                            std::span<const PrefillLane> lanes,
                            const std::vector<int>& ends,
                            const Array& h_norm,
                            precision::Plan plan,
                            std::vector<Array>& pending,
                            bool exact_lanes = true) {
    const int d = model.config.hidden_size;
    struct PendingMtpLane {
        BailingSession* session = nullptr;
        int start = 0;
        int added_rows = 0;
    };
    std::vector<MtpPrefixKvLane> mtp_lanes;
    std::vector<PendingMtpLane> mtp_meta;
    mtp_lanes.reserve(lanes.size());
    mtp_meta.reserve(lanes.size());
    for (size_t i = 0; i < lanes.size(); ++i) {
        auto& session = *lanes[i].session;
        if (!session.mtp_enabled) continue;
        const int pos = session.position();
        const int rows = static_cast<int>(lanes[i].tokens.size());
        if (pos == 0 && rows == 1) continue;
        const int start = std::max(0, pos - 1);
        const int skip = pos == 0 ? 1 : 0;
        Array lane_h = lanes.size() == 1
            ? h_norm
            : mx::slice(h_norm, {ends[i], 0}, {ends[i + 1], d});
        Array prefix = rows == 1
            ? session.last_hidden()
            : mx::slice(lane_h, {0, 0}, {rows - 1, d});
        std::optional<Array> previous;
        if (pos > 0 && rows > 1) previous = session.last_hidden();
        mtp_lanes.push_back({&session.mla_kv(model.config.num_hidden_layers),
                             std::move(prefix), lanes[i].tokens.subspan(skip), start, std::move(previous)});
        mtp_meta.push_back({&session, start, rows - skip});
    }
    if (mtp_lanes.empty()) return;
    forward_mtp_cache_prefix_kv_batch(model, mtp_lanes, plan, exact_lanes);
    for (const auto& meta : mtp_meta) {
        meta.session->mla_kv(model.config.num_hidden_layers).retain_append_roots(meta.start, pending);
        meta.session->mtp_stats[4] += meta.added_rows;
    }
}

}  // namespace

Array embed_tokens(const BailingModel& model, std::span<const int32_t> tokens) {
    return lookup_embeddings(model.embedding_table(), tokens);
}

bool BailingModel::install_embedding(glm_mmap_embed::Source source, bool active) {
    if (!source || tie_word_embeddings || weights_finished || streamed_embed_standby ||
        (active && word_embeddings.ndim() == 2)) return false;
    streamed_embed_standby = source;
    if (active) streamed_embed = std::move(source);
    return true;
}

uint64_t BailingModel::evict_embedding() {
    if (tie_word_embeddings || !streamed_embed_standby || word_embeddings.ndim() != 2) return 0;
    const auto bytes = word_embeddings.nbytes();
    streamed_embed = streamed_embed_standby;
    word_embeddings = Array(0.0f);
    return bytes;
}

uint64_t BailingModel::weight_bytes() const {
    uint64_t total = (word_embeddings.ndim() == 2 ? word_embeddings.nbytes() : 0u) + final_norm.nbytes() +
        std::visit([](const auto& head) { return head.nbytes(); }, lm_head);
    if (draft_lm_head) total += draft_lm_head->nbytes();
    for (const auto& layer : layers) {
        total += layer.nbytes();
    }
    if (mtp) {
        total += mtp->nbytes();
    }
    return total;
}

void BailingModel::validate() const {
    config.validate();
    if (static_cast<int>(layers.size()) != config.num_hidden_layers) {
        throw std::invalid_argument("BailingModel layer count does not match config");
    }
    for (int l = 0; l < config.num_hidden_layers; ++l) {
        const auto& lw = layers[static_cast<size_t>(l)];
        if (config.is_mla_layer(l) && !lw.mla) {
            throw std::invalid_argument("missing MLA weights on MLA layer");
        }
        if (config.is_kda_layer(l) && !lw.kda) {
            throw std::invalid_argument("missing KDA weights on KDA layer");
        }
        if (config.is_moe_layer(l) && !lw.moe) {
            throw std::invalid_argument("missing MoE weights on MoE layer");
        }
        if (!config.is_moe_layer(l) && !lw.dense_mlp) {
            throw std::invalid_argument("missing dense MLP weights on dense layer");
        }
    }
    if (config.num_nextn_layers > 0 && !mtp) {
        throw std::invalid_argument("missing NextN MTP weights when num_nextn_layers > 0");
    }
}

void prewarm_decode(const BailingModel& model, bool geometry_prewarmed) {
    if (mx::default_device() != mx::Device::gpu || skip_bailing_decode_prewarm()) return;
    try {
        const auto& cfg = model.config;
        if (bailing_fused_ops_enabled()) {
            const Array x = mx::zeros({1, cfg.hidden_size}, mx::bfloat16);
            if (model.mtp && mtp_dual_rms_norm_concat_supported(x, model.mtp->enorm, model.mtp->hnorm)) {
                const auto& e = model.mtp->enorm;
                const auto& h = model.mtp->hnorm;
                const float eps = cfg.rms_norm_eps;
                if (mtp_dual_rms_norm_concat_launches(e.dtype(), h.dtype(), false, cfg.hidden_size)) {
                    mx::eval(mtp_dual_rms_norm_concat_kernel(x, e, x, h, eps));
                }
                if (mtp_dual_rms_norm_concat_launches(e.dtype(), h.dtype(), true, cfg.hidden_size)) {
                    const std::array<int32_t, 1> token{};
                    const std::array<MtpPrefixKvLane, 2> lanes{{{nullptr, x, token}, {nullptr, x, token}}};
                    const auto emb = mx::zeros({2, cfg.hidden_size}, mx::bfloat16);
                    mx::eval(mtp_dual_rms_norm_concat_kernel(emb, e, x, h, eps, lanes));
                }
            }
            const auto prewarm_shared = [&](const MoeLayerWeights& w) {
                if (!fp8_block_swiglu_supported(x, w.shared_gate_up)) return false;
                // All decode row counts share a pipeline. Compile it without recording a request dispatch.
                mx::eval(fp8_block_swiglu_metal(x, w.shared_gate_up, 0.0f));
                return true;
            };
            bool warmed = false;
            for (const auto& layer : model.layers) {
                if (layer.moe && prewarm_shared(*layer.moe)) {
                    warmed = true;
                    break;
                }
            }
            if (!warmed && model.mtp) prewarm_shared(model.mtp->moe);

            if (bailing_affine_decode_moe_enabled()) {
                namespace ds = dsv41::moe_fused;
                struct RestoreDownCounters {
                    uint64_t small = ds::w2_union_calls;
                    uint64_t compact = ds::w2_compact_calls;
                    ~RestoreDownCounters() {
                        ds::w2_union_calls = small;
                        ds::w2_compact_calls = compact;
                    }
                } restore_down_counters;
                std::vector<std::array<int, 3>> warmed_bits;
                const auto warm_affine = [&](const MoeLayerWeights& w) {
                    const std::array bits{w.gate_bank.bits, w.up_bank.bits, w.down_bank.bits};
                    if (std::ranges::find(warmed_bits, bits) != warmed_bits.end()) return;
                    const auto qualified = [&](int rows) {
                        return affine_decode_moe_qualified(cfg.hidden_size, w.gate_bank.out_dim, rows,
                                                           bits[0], bits[1], bits[2]);
                    };
                    const auto warm = [&](int rows) {
                        const Array input = mx::zeros({rows, cfg.hidden_size}, mx::bfloat16);
                        const Array ids = mx::reshape(
                            mx::remainder(mx::arange(rows * 8, mx::uint32), Array(512u)), {rows, 8});
                        if (auto y = affine_decode_moe(input, w.gate_bank, w.up_bank,
                                                       w.down_bank, ids, 0.0f)) {
                            mx::eval(*y);
                            return true;
                        }
                        return false;
                    };
                    // Compact row counts share a pipeline. Keep the existing warm size
                    // when it qualifies and find another compact size for tail-only widths.
                    bool warmed = qualified(128) && warm(128);
                    if (!warmed) {
                        for (int rows = 17; rows <= 255 && !warmed; ++rows) {
                            if (rows != 128 && qualified(rows)) warmed = warm(rows);
                        }
                    }
                    for (int rows = 1; rows <= 16; ++rows) {
                        if (qualified(rows)) warmed = warm(rows) || warmed;
                    }
                    if (warmed) warmed_bits.push_back(bits);
                };
                for (const auto& layer : model.layers) {
                    if (layer.moe) warm_affine(*layer.moe);
                }
                if (model.mtp) warm_affine(model.mtp->moe);
            }
        }
        if (!geometry_prewarmed) prewarm_decode_geometry(cfg);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "vesperforge: Bailing decode prewarm failed: %s\n", error.what());
    }
}

void prewarm_decode_geometry(const BailingV3Config& cfg) {
    if (mx::default_device() != mx::Device::gpu || skip_bailing_decode_prewarm()) return;
    // Several lanes normalize the latent and rotate the key as two kernels. One lane fuses them.
    const PauseMlaKvPrepDispatchCounter pause_dispatches;
    const PauseMlaDecodeBatchDispatchCounter pause_mla_batch;
    const PauseMlaAbsorbRowsDispatchCounter pause_mla_absorb;
    const PauseKvPackDispatchCounter pause_kv_pack;
    if (bailing_fused_ops_enabled() && bailing_moe_wsum_norm_fused_enabled() &&
        bailing_moe_wsum_norm_dim_supported(cfg.hidden_size) &&
        cfg.top_k > 1 && cfg.top_k <= 8) {
        const int tg = bailing_rms_norm_metal_tg(cfg.hidden_size);
        const int rows = (cfg.top_k >= 8) ? 1 : (8 + cfg.top_k - 1) / cfg.top_k;
        const Array h_z = mx::zeros({rows, cfg.hidden_size}, mx::bfloat16);
        const Array r_z = mx::zeros({rows, cfg.top_k, cfg.hidden_size}, mx::bfloat16);
        const Array w_z = mx::zeros({rows, cfg.top_k}, mx::float32);
        const Array nw_z = mx::ones({cfg.hidden_size}, mx::bfloat16);
        if (tg <= 512 || moe_wsum_add_residual_rms_norm_metal_1024_launches(false)) {
            const Array s_f32 = mx::zeros({rows, cfg.hidden_size}, mx::float32);
            auto [ho, no] = moe_wsum_add_residual_rms_norm_metal_kernel(
                h_z, r_z, w_z, s_f32, nw_z, cfg.rms_norm_eps);
            mx::eval({ho, no});
            if (cfg.num_nextn_layers > 0) {
                mx::eval(moe_weighted_sum_add_scalar_metal_kernel(r_z, w_z, s_f32));
            }
        }
        if (bailing_moe_fast_epilogue_enabled() &&
            (tg <= 512 || moe_wsum_add_residual_rms_norm_metal_1024_launches(true))) {
            auto [ho, no] = moe_wsum_add_residual_rms_norm_metal_kernel(
                h_z, r_z, w_z, h_z, nw_z, cfg.rms_norm_eps);
            mx::eval({ho, no});
            if (cfg.num_nextn_layers > 0) {
                mx::eval(moe_weighted_sum_add_scalar_metal_kernel(r_z, w_z, h_z));
            }
        }
    }

    Array kv_a = mx::zeros({1, cfg.latent_dim()}, mx::bfloat16);
    Array norm = mx::zeros({cfg.kv_lora_rank}, mx::bfloat16);
    mx::eval(kv_a, norm);
    auto [c_kv, k_pe] = mla_kv_prep_fused(kv_a, norm, 0, cfg);
    mx::eval(c_kv, k_pe);

    // Prewarm W = 1 single-lane and W = 2..4 batched paged MLA decode pipelines
    // for both BF16 and Q8_0 pools so narrowing a batch to W = 1 builds no pipelines.
    if (mla_decode_paged_supported(cfg.kv_lora_rank, cfg.qk_rope_dim, cfg.kv_page_rows)) {
        const float scale = mla_softmax_scale(cfg);
        const Array zero_c = mx::zeros({1, cfg.kv_lora_rank}, mx::bfloat16);
        const Array zero_pe = mx::zeros({1, cfg.qk_rope_dim}, mx::bfloat16);
        const Array q_nope_1 = mx::zeros({1, cfg.num_heads, cfg.qk_nope_dim}, mx::bfloat16);
        const Array q_pe_1 = mx::zeros({1, cfg.num_heads, cfg.qk_rope_dim}, mx::bfloat16);
        const Array g_1 = mx::ones({1, cfg.num_heads}, mx::float32);
        const Array w_uk = mx::zeros({cfg.num_heads, cfg.qk_nope_dim, cfg.kv_lora_rank}, mx::float32);
        const Array w_uv_t = mx::zeros({cfg.num_heads, cfg.kv_lora_rank, cfg.v_head_dim}, mx::float32);
        mx::eval(zero_c, zero_pe, q_nope_1, q_pe_1, g_1, w_uk, w_uv_t);
        for (const auto mode : {LatentKvMode::bf16, LatentKvMode::q8_0}) {
            PagedLatentKvPool pool(cfg.kv_lora_rank, cfg.qk_rope_dim, 4, 4, mode);
            pool.append(zero_c, zero_pe);
            std::vector<Array> roots;
            pool.retain_append_roots(0, roots);
            mx::eval(roots);
            mx::eval(mla_attention_decode_fused(
                q_nope_1, q_pe_1, pool, g_1, w_uk, w_uv_t, 0, scale, true));
            for (const int w : {2, 3, 4}) {
                Array q_abs = mx::zeros({cfg.num_heads, w, cfg.kv_lora_rank}, mx::float32);
                Array q_pe = mx::zeros({cfg.num_heads, w, cfg.qk_rope_dim}, mx::float32);
                std::array<const PagedLatentKvPool*, 4> pools{&pool, &pool, &pool, &pool};
                std::array<int, 4> starts{0, 0, 0, 0};
                Array out = mla_decode_paged_2pass_batch(
                    q_abs, q_pe,
                    std::span<const PagedLatentKvPool* const>(pools.data(), static_cast<size_t>(w)),
                    std::span<const int>(starts.data(), static_cast<size_t>(w)), scale);
                mx::eval(out);
            }
        }
        const Array red_o = mx::zeros({1, cfg.num_heads, 2, 512}, mx::float32);
        const Array red_stats = mx::ones({1, cfg.num_heads, 2}, mx::float32);
        mla_decode_detail::BoundDecode red(mx::reshape(red_o, {cfg.num_heads, 2, 512}), 1, 1, 1, 1);
        red.push(mla_decode_detail::bound_reduce({{red_o, red_stats, red_stats}},
                                                {cfg.num_heads, 2, 512}, false));
        mx::eval(red.finish({cfg.num_heads, 2, 512}));
        mx::eval(mla_decode_detail::launch_reduce_stage1(
            red_o, red_stats, red_stats, cfg.num_heads, 2, 1));
        // Prewarm R = 2..8 single-read FP32 w_uk / w_uv_t absorption pipelines so
        // batched decode (W = 2..4) and MTP verify cohorts (R = 2..8) incur zero cold compiles.
        for (const int r : {2, 3, 4, 5, 6, 7, 8}) {
            Array qn_r = mx::zeros({cfg.num_heads, r, cfg.qk_nope_dim}, mx::float32);
            Array ol_r = mx::zeros({cfg.num_heads, r, cfg.kv_lora_rank}, mx::float32);
            mx::eval(qn_r, ol_r);
            if (auto ok = mla_absorb_uk_rows(qn_r, w_uk)) {
                mx::eval(*ok);
            }
            if (auto ov = mla_absorb_uv_rows(ol_r, w_uv_t)) {
                mx::eval(*ov);
            }
        }
        // Cohorts of any length tile by 2..8 rows, with one pipeline per tile size.
        for (const int r : {2, 3, 4, 5, 6, 7, 8}) {
            const std::array<int, 3> lane_ends{0, r / 2, r};
            const Array q_r = mx::zeros({r, cfg.num_heads, cfg.qk_head_dim()}, mx::bfloat16);
            const Array pe_r = mx::zeros({r, cfg.num_heads, cfg.qk_rope_dim}, mx::bfloat16);
            const Array g_r = mx::ones({r, cfg.num_heads}, mx::float32);
            if (!mla_absorb_lanes_supported(q_r, pe_r, g_r, w_uk, w_uv_t, lane_ends)) continue;
            std::vector<Array> latents;
            for (const auto& lane : mla_absorb_uk_rows_lanes(q_r, pe_r, w_uk, lane_ends)) {
                latents.push_back(lane.first);
            }
            mx::eval(mla_absorb_uv_rows_lanes(latents, g_r, w_uv_t, lane_ends));
        }
    }

    prewarm_mla_flash_post_lanes(cfg.num_heads, cfg.qk_nope_dim, cfg.qk_rope_dim, cfg.v_head_dim);

    // An append copies the whole latent page when a snapshot or an unfinished step holds it.
    // MLX picks the copy pipeline by type and element count, so copy the full page and the
    // shorter last page of both KV modes. `held` must outlive the evaluation, or the update
    // runs in place.
    const int limit = cfg.max_position_embeddings;
    for (const int rows : {std::min(cfg.kv_page_rows, limit), limit % cfg.kv_page_rows}) {
        if (rows < 2) continue;
        for (const auto mode : {LatentKvMode::bf16, LatentKvMode::q8_0}) {
            const LatentKvPage page(rows, cfg.kv_lora_rank, cfg.qk_rope_dim, mode);
            const Array& held = mode == LatentKvMode::bf16 ? page.bf16_latent : page.q8_packed;
            const int width = held.shape(1);
            mx::eval(mx::slice_update(held, mx::zeros({1, width}, held.dtype()), {0, 0}, {1, width}));
        }
    }
    // Prewarm the single W=2..4 KDA cohort rs_replay commit pipeline so narrowing W=4->3->2
    // triggers zero new pipeline builds, keeping dispatch counters untouched.
    if (cfg.short_conv_kernel_size == 4 && cfg.head_dim == 128 &&
        cfg.num_kda_slots() > 0 && kda_cohort_commit_eligible(2, 2, cfg.head_dim)) {
        const uint64_t saved_commit = kda_cohort_commit_dispatch_counter();
        struct CommitCounterRestore {
            uint64_t saved;
            ~CommitCounterRestore() { kda_cohort_commit_dispatch_counter() = saved; }
        } commit_restore{saved_commit};

        const int p = cfg.kda_proj_dim();
        KdaCohortReplayRecord crec;
        crec.q_raw = mx::zeros({4, p}, mx::bfloat16);
        crec.k_raw = mx::zeros({4, p}, mx::bfloat16);
        crec.v_raw = mx::zeros({4, p}, mx::bfloat16);
        crec.f_raw = mx::zeros({4, p}, mx::bfloat16);
        crec.b_raw = mx::zeros({4, cfg.num_heads}, mx::bfloat16);
        crec.width = 2;
        crec.t0 = 2;
        KdaLayerWeights kw;
        kw.k_conv1d = mx::zeros({p, 4}, mx::bfloat16);
        kw.v_conv1d = mx::zeros({p, 4}, mx::bfloat16);
        kw.a_log = mx::zeros({cfg.num_heads}, mx::float32);
        kw.dt_bias = mx::zeros({p}, mx::float32);
        KdaLayerState st0(cfg.num_heads, cfg.head_dim, cfg.conv_history_len());
        KdaLayerState st1(cfg.num_heads, cfg.head_dim, cfg.conv_history_len());
        std::array<KdaLayerState*, 4> st_ptrs = {&st0, &st1, nullptr, nullptr};
        std::array<int, 4> kept_arr = {2, 1, 0, 0};
        std::vector<Array> roots;
        vf_bailing_kda_cohort_commit_lanes(crec, kw, st_ptrs, kept_arr, cfg, &roots);
        mx::eval(roots);
    }
    // Prewarm the W=1 single-lane KDA fused-gated pipeline so narrowing W=4->3->2->1
    // after ragged short-chunk cohort prefill triggers zero new pipeline builds.
    if (cfg.short_conv_kernel_size == 4 && cfg.num_kda_slots() > 0 &&
        kda_metal_dim_supported(cfg.head_dim)) {
        const uint64_t saved_stock = kda_stock_fused_dispatch_counter();
        struct StockCounterRestore {
            uint64_t saved;
            ~StockCounterRestore() { kda_stock_fused_dispatch_counter() = saved; }
        } stock_restore{saved_stock};

        const int p = cfg.kda_proj_dim();
        const int prewarm_t = std::max(1, (8 + cfg.num_heads - 1) / cfg.num_heads);
        const float q_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        Array q_raw = mx::zeros({prewarm_t, p}, mx::bfloat16);
        Array k_raw = mx::zeros({prewarm_t, p}, mx::bfloat16);
        Array v_raw = mx::zeros({prewarm_t, p}, mx::bfloat16);
        Array f_raw = mx::zeros({prewarm_t, p}, mx::bfloat16);
        Array g_raw = mx::zeros({prewarm_t, p}, mx::bfloat16);
        Array b_raw = mx::zeros({prewarm_t, cfg.num_heads}, mx::bfloat16);
        Array w_conv = mx::zeros({p, 4}, mx::bfloat16);
        Array a_log = mx::zeros({cfg.num_heads}, mx::float32);
        Array dt_bias = mx::zeros({p}, mx::float32);
        Array o_norm = mx::ones({cfg.head_dim}, mx::bfloat16);
        KdaLayerState st(cfg.num_heads, cfg.head_dim, cfg.conv_history_len());
        KdaFusedGatedResult fus = vf_bailing_kda_fused_gated_metal(
            q_raw, k_raw, v_raw, f_raw, b_raw, g_raw,
            st.conv_q, st.conv_k, st.conv_v,
            w_conv, w_conv, w_conv,
            a_log, dt_bias, o_norm, st.recurrent,
            cfg.num_heads, cfg.head_dim, q_scale, cfg.rms_norm_eps, cfg.kda_lower_bound,
            true, true, true);
        mx::eval(fus.gated, fus.state_out, fus.next_cq, fus.next_ck, fus.next_cv);
    }
}

Array forward_prefill(const BailingModel& model,
                      BailingSession& session,
                      std::span<const int32_t> tokens,
                      vf::precision::Plan plan,
                      bool full_logits,
                      bool want_readout) {
    const PrefillLane lane{&session, tokens, want_readout};
    return forward_prefill_cohort(model, {&lane, 1}, plan, full_logits);
}

Array forward_prefill_multimodal(const BailingModel& model,
                                 BailingSession& session,
                                 const Array& embeddings,
                                 const int32_t* positions_3d,
                                 int next_rope_pos,
                                 vf::precision::Plan plan,
                                 bool full_logits,
                                 bool want_readout) {
    vf::precision::check(plan);
    if (plan != vf::precision::exact) {
        throw std::invalid_argument("Bailing multimodal prefill requires Plan::exact");
    }
    if (!positions_3d || embeddings.ndim() != 2 ||
        embeddings.shape(0) <= 0 || embeddings.shape(1) != model.config.hidden_size) {
        throw std::invalid_argument("invalid Bailing multimodal prefill inputs");
    }
    if (session.mtp_enabled) {
        throw std::invalid_argument("Bailing multimodal prefill requires mtp_enabled == false");
    }
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    const auto& cfg = model.config;
    const int seq_len = embeddings.shape(0);
    const int kv_start_pos = session.position();
    const bool was_multimodal = session.is_multimodal();
    session.mark_multimodal();

    Array h = embeddings.dtype() == mx::bfloat16 ? embeddings : mx::astype(embeddings, mx::bfloat16);
    const PrefillLane kda_lane{&session, {}};
    const std::vector<int> kda_ends{0, seq_len};
    std::vector<Array> pending;
    Array h_norm(0.0f);
    try {
        Array u = cfg.num_hidden_layers > 0
            ? rms_norm(h, model.layers[0].input_layernorm, cfg.rms_norm_eps)
            : rms_norm(h, model.final_norm, cfg.rms_norm_eps);
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            const auto& lw = model.layers[static_cast<size_t>(l)];
            Array attn = cfg.is_mla_layer(l)
                ? mla_layer_forward_mrope(u, *lw.mla, session.mla_kv(l), kv_start_pos, positions_3d, cfg)
                : kda_layer_prefill_cohort(u, *lw.kda, {&kda_lane, 1}, kda_ends, l, cfg, true, pending);
            if (cfg.is_mla_layer(l)) {
                session.mla_kv(l).retain_append_roots(kv_start_pos, pending);
            }
            auto [h_mid, v] = residual_rms_norm(h, attn, lw.post_attention_layernorm, cfg.rms_norm_eps);
            h = std::move(h_mid);
            const Array& next_norm = (l + 1 < cfg.num_hidden_layers)
                ? model.layers[static_cast<size_t>(l + 1)].input_layernorm
                : model.final_norm;
            auto [h_next, u_next] = cfg.is_moe_layer(l)
                ? moe_layer_forward_residual_norm(v, h, *lw.moe, next_norm, cfg, l, true)
                : residual_rms_norm(h, bailing_dense_mlp_forward(v, lw, cfg.shared_swiglu_limit(l), true),
                                    next_norm, cfg.rms_norm_eps);
            h = std::move(h_next);
            u = std::move(u_next);
            if ((l + 1) % cfg.layer_group_size == 0 && l + 1 < cfg.num_hidden_layers) {
                pending.push_back(h);
                pending.push_back(u);
                vf::async_eval(std::move(pending));
                pending.clear();
            }
        }
        h_norm = std::move(u);
    } catch (...) {
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            if (cfg.is_mla_layer(l) && session.mla_kv(l).length() > kv_start_pos) {
                session.mla_kv(l).truncate(kv_start_pos);
            }
        }
        if (!was_multimodal && kv_start_pos == 0) {
            session.reset();
        }
        throw;
    }
    Array last = mx::take(h_norm, mx::arange(seq_len - 1, seq_len, mx::int32), 0);
    session.set_last_hidden(last);
    if (bailing_decode_stage_async_enabled() && cfg.num_hidden_layers > 0) {
        pending.push_back(last);
    } else {
        session.collect_state_roots(pending);
    }
    session.set_positions(kv_start_pos + seq_len, next_rope_pos);
    Array logits(0.0f);
    if (full_logits || want_readout) {
        Array head_in = full_logits ? h_norm : last;
        logits = head_project(head_in, model.lm_head, true);
        pending.push_back(logits);
    } else {
        logits = mx::zeros({0, cfg.vocab_size}, mx::float32);
    }
    mx::eval(pending);
    return logits;
}

Array forward_prefill_cohort(const BailingModel& model, std::span<const PrefillLane> lanes,
                             vf::precision::Plan plan, bool full_logits) {
    vf::precision::check(plan);
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    if (lanes.empty() || lanes.size() > 4) {
        throw std::invalid_argument("Bailing prefill needs one to four lanes");
    }
    const auto& cfg = model.config;
    const bool exact_lanes = (plan & precision::c_bailing_prefill) == 0;
    std::vector<int32_t> tokens;
    std::vector<int> ends{0};
    for (const auto& lane : lanes) {
        if (lane.tokens.empty()) throw std::invalid_argument("Bailing prefill lane is empty");
        if (lane.session->is_multimodal()) {
            throw std::invalid_argument("Bailing multimodal sessions cannot enter prefill_cohort");
        }
        tokens.insert(tokens.end(), lane.tokens.begin(), lane.tokens.end());
        ends.push_back(static_cast<int>(tokens.size()));
    }

    Array h = embed_tokens(model, tokens);
    std::vector<Array> pending;
    // Set VESPERFORGE_BAILING_PRUNE_FINAL_MLA=0 for the full-query prefill control.
    const char* prune_env = std::getenv("VESPERFORGE_BAILING_PRUNE_FINAL_MLA");
    const bool prune_final = !full_logits && (prune_env == nullptr || std::strcmp(prune_env, "0") != 0);
    Array u = cfg.num_hidden_layers > 0
        ? rms_norm(h, model.layers[0].input_layernorm, cfg.rms_norm_eps)
        : rms_norm(h, model.final_norm, cfg.rms_norm_eps);
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const auto& lw = model.layers[static_cast<size_t>(l)];
        Array attn = cfg.is_mla_layer(l)
            ? mla_layer_prefill_cohort(u, *lw.mla, lanes, ends, l, cfg, exact_lanes, pending,
                                       prune_final && l + 1 == cfg.num_hidden_layers)
            : kda_layer_prefill_cohort(u, *lw.kda, lanes, ends, l, cfg, exact_lanes, pending);
        auto [h_mid, v] = residual_rms_norm(h, attn, lw.post_attention_layernorm, cfg.rms_norm_eps);
        h = std::move(h_mid);
        const Array& next_norm = (l + 1 < cfg.num_hidden_layers)
            ? model.layers[static_cast<size_t>(l + 1)].input_layernorm
            : model.final_norm;
        auto [h_next, u_next] = cfg.is_moe_layer(l)
            ? moe_layer_forward_residual_norm(v, h, *lw.moe, next_norm, cfg, l, exact_lanes)
            : residual_rms_norm(h, bailing_dense_mlp_forward(v, lw, cfg.shared_swiglu_limit(l), exact_lanes),
                                next_norm, cfg.rms_norm_eps);
        h = std::move(h_next);
        u = std::move(u_next);
        if ((l + 1) % cfg.layer_group_size == 0 && l + 1 < cfg.num_hidden_layers) {
            pending.push_back(h);
            pending.push_back(u);
            vf::async_eval(std::move(pending));
            pending.clear();
        }
    }

    Array h_norm = std::move(u);
    fold_mtp_prefix_cohort(model, lanes, ends, h_norm, plan, pending, exact_lanes);
    const bool stage_async = bailing_decode_stage_async_enabled() && cfg.num_hidden_layers > 0;
    std::vector<Array> last;
    last.reserve(lanes.size());
    for (size_t i = 0; i < lanes.size(); ++i) {
        auto& session = *lanes[i].session;
        const int end = ends[i + 1];
        last.push_back(mx::take(h_norm, mx::arange(end - 1, end, mx::int32), 0));
        session.set_last_hidden(last.back());
        if (stage_async) {
            pending.push_back(last.back());
        } else {
            session.collect_state_roots(pending);
        }
        session.set_position(session.position() + static_cast<int>(lanes[i].tokens.size()));
    }
    Array logits(0.0f);
    if (full_logits) {
        logits = head_project(h_norm, model.lm_head, exact_lanes);
        pending.push_back(logits);
    } else {
        std::vector<size_t> emit_lanes;
        emit_lanes.reserve(lanes.size());
        for (size_t i = 0; i < lanes.size(); ++i) {
            if (lanes[i].want_readout) emit_lanes.push_back(i);
        }
        if (emit_lanes.empty()) {
            logits = mx::zeros({0, cfg.vocab_size}, mx::float32);
        } else {
            Array head_in(0.0f);
            if (emit_lanes.size() == 1) {
                head_in = last[emit_lanes[0]];
            } else {
                std::vector<Array> emitted_last;
                emitted_last.reserve(emit_lanes.size());
                for (size_t i : emit_lanes) emitted_last.push_back(last[i]);
                head_in = mx::concatenate(emitted_last, 0);
            }
            Array emitted = head_project(head_in, model.lm_head, exact_lanes);
            if (emit_lanes.size() == lanes.size()) {
                logits = emitted;
            } else {
                std::vector<Array> rows;
                rows.reserve(lanes.size());
                size_t emit_pos = 0;
                Array zero_row = mx::zeros({1, cfg.vocab_size}, mx::float32);
                for (size_t i = 0; i < lanes.size(); ++i) {
                    if (emit_pos < emit_lanes.size() && emit_lanes[emit_pos] == i) {
                        rows.push_back(mx::slice(emitted,
                                                 {static_cast<int>(emit_pos), 0},
                                                 {static_cast<int>(emit_pos + 1), cfg.vocab_size}));
                        ++emit_pos;
                    } else {
                        rows.push_back(zero_row);
                    }
                }
                logits = mx::concatenate(rows, 0);
            }
            pending.push_back(logits);
        }
    }
    mx::eval(pending);
    return logits;
}

Array forward_decode_batch(const BailingModel& model,
                           std::vector<BailingSession*>& sessions,
                           std::span<const int32_t> tokens,
                           vf::precision::Plan plan) {
    vf::precision::check(plan);
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    const int width = static_cast<int>(sessions.size());
    if (width <= 0 || width > 4 || static_cast<int>(tokens.size()) != width) {
        throw std::invalid_argument("forward_decode_batch requires 1..4 matching sessions and tokens");
    }

    const auto& cfg = model.config;
    const bool exact_lanes = true;
    const bool stage_async = bailing_decode_stage_async_enabled();
    const bool async_tail = bailing_async_tail_commit_enabled();
    int stage_start = 0;
    std::vector<Array> stage;

    Array h = embed_tokens(model, tokens);
    Array u = cfg.num_hidden_layers > 0
        ? rms_norm(h, model.layers[0].input_layernorm, cfg.rms_norm_eps)
        : rms_norm(h, model.final_norm, cfg.rms_norm_eps);
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const auto& lw = model.layers[static_cast<size_t>(l)];
        Array attn = cfg.is_mla_layer(l)
            ? mla_layer_decode_batch(u, *lw.mla, sessions, l, cfg, exact_lanes)
            : kda_layer_decode_batch(u, *lw.kda, sessions, l, cfg, exact_lanes);
        auto [h_mid, v] = residual_rms_norm(h, attn, lw.post_attention_layernorm, cfg.rms_norm_eps);
        h = std::move(h_mid);

        const Array& next_norm = (l + 1 < cfg.num_hidden_layers)
            ? model.layers[static_cast<size_t>(l + 1)].input_layernorm
            : model.final_norm;
        auto [h_next, u_next] = cfg.is_moe_layer(l)
            ? moe_layer_forward_residual_norm(v, h, *lw.moe, next_norm, cfg, l, exact_lanes)
            : residual_rms_norm(h, bailing_dense_mlp_forward(v, lw, cfg.shared_swiglu_limit(l), exact_lanes),
                                next_norm, cfg.rms_norm_eps);
        h = std::move(h_next);
        u = std::move(u_next);
        if (stage_async && (l + 1) % cfg.layer_group_size == 0 && l + 1 < cfg.num_hidden_layers) {
            for (int lane = 0; lane < width; ++lane) {
                auto* sess = sessions[static_cast<size_t>(lane)];
                collect_decode_layer_range_roots(*sess, sess->position(), stage_start, l + 1, stage);
            }
            stage.push_back(h);
            stage.push_back(u);
            vf::async_eval(std::move(stage));
            stage.clear();
            stage_start = l + 1;
        }
    }

    Array h_norm = std::move(u);
    std::vector<Array> pending;
    std::vector<MtpPrefixKvLane> mtp_lanes;
    std::vector<BailingSession*> mtp_sessions;
    std::vector<int> mtp_starts;
    mtp_lanes.reserve(static_cast<size_t>(width));
    mtp_sessions.reserve(static_cast<size_t>(width));
    mtp_starts.reserve(static_cast<size_t>(width));
    for (int lane = 0; lane < width; ++lane) {
        auto* sess = sessions[static_cast<size_t>(lane)];
        const int pos = sess->position();
        if (sess->mtp_enabled && pos > 0) {
            const int start = pos - 1;
            mtp_lanes.push_back({&sess->mla_kv(cfg.num_hidden_layers), sess->last_hidden(),
                                 tokens.subspan(static_cast<size_t>(lane), 1), start});
            mtp_sessions.push_back(sess);
            mtp_starts.push_back(start);
        }
    }
    if (!mtp_lanes.empty()) {
        forward_mtp_cache_prefix_kv_batch(model, mtp_lanes, plan, true);
        for (size_t i = 0; i < mtp_sessions.size(); ++i) {
            mtp_sessions[i]->mla_kv(cfg.num_hidden_layers).retain_append_roots(mtp_starts[i], pending);
            mtp_sessions[i]->mtp_stats[4] += 1;
        }
    }
    for (int lane = 0; lane < width; ++lane) {
        auto* sess = sessions[static_cast<size_t>(lane)];
        const int old_pos = sess->position();
        Array lane_h = (width == 1)
            ? h_norm
            : mx::slice(h_norm, {lane, 0}, {lane + 1, cfg.hidden_size});
        sess->set_last_hidden(lane_h);
        if (stage_async) {
            collect_decode_layer_range_roots(*sess, old_pos, stage_start, cfg.num_hidden_layers, pending);
            pending.push_back(std::move(lane_h));
        } else {
            sess->collect_state_roots(pending);
        }
        sess->set_positions(old_pos + 1, sess->rope_pos() + 1);
    }

    Array logits = head_project(h_norm, model.lm_head, exact_lanes);
    pending.push_back(logits);
    if (async_tail) {
        vf::async_eval(std::move(pending));
    } else {
        mx::eval(pending);
    }
    return logits;
}

MtpDraftResult forward_mtp_draft(const BailingModel& model,
                                 BailingSession& session,
                                 const Array& trunk_hidden,
                                 int32_t token_id,
                                 int position,
                                 vf::precision::Plan plan) {
    vf::precision::check(plan);
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    if (!model.mtp) {
        throw std::invalid_argument("model has no NextN MTP layer");
    }
    return mtp_draft_step(
        model.embedding_table(), model.lm_head, model.draft_lm_head, *model.mtp,
        session.mla_kv(model.config.num_hidden_layers),
        trunk_hidden, token_id, position, model.config);
}

void forward_mtp_cache_prefix_kv_only(const BailingModel& model,
                                      BailingSession& session,
                                      const Array& trunk_hiddens,
                                      std::span<const int32_t> token_ids,
                                      int start_pos,
                                      vf::precision::Plan plan,
                                      bool exact_lanes) {
    vf::precision::check(plan);
    if (!model.mtp) {
        throw std::invalid_argument("model has no NextN MTP layer");
    }
    mtp_cache_prefix_kv_only(
        model.embedding_table(), *model.mtp,
        session.mla_kv(model.config.num_hidden_layers),
        trunk_hiddens, token_ids, start_pos, model.config, exact_lanes);
}

MtpVerifyResult forward_mtp_verify(const BailingModel& model,
                                   BailingSession& session,
                                   std::span<const int32_t> tokens,
                                   vf::precision::Plan plan,
                                   std::span<const uint32_t> stop_ids) {
    vf::precision::check(plan);
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    const int seq_len = static_cast<int>(tokens.size());
    if (seq_len < 2 || seq_len > 8) {
        throw std::invalid_argument("forward_mtp_verify supports 2..8 tokens");
    }

    const auto& cfg = model.config;
    const int saved_pos = session.position();
    if (session.mtp_enabled && cfg.num_nextn_layers > 0 &&
        session.mla_kv(cfg.num_hidden_layers).length() != saved_pos) {
        throw std::invalid_argument("Bailing NextN verification needs an aligned draft");
    }
    std::vector<KdaReplayRecord> kda_records(static_cast<size_t>(cfg.num_kda_slots()));
    // A failed step drops the tentative MLA rows and keeps the drafted NextN row.
    const int saved_mtp_len = cfg.num_nextn_layers > 0 ? session.mla_kv(cfg.num_hidden_layers).length() : 0;
    struct RollbackGuard {
        BailingSession& session;
        const BailingV3Config& cfg;
        int saved_pos;
        int saved_mtp_len;
        bool committed = false;
        ~RollbackGuard() noexcept {
            if (committed) return;
            for (int l = 0; l < cfg.num_hidden_layers; ++l) {
                if (cfg.is_mla_layer(l) && session.mla_kv(l).length() > saved_pos) {
                    session.mla_kv(l).truncate(saved_pos);
                }
            }
            if (cfg.num_nextn_layers > 0 && session.mla_kv(cfg.num_hidden_layers).length() > saved_mtp_len) {
                session.mla_kv(cfg.num_hidden_layers).truncate(saved_mtp_len);
            }
        }
    } guard{session, cfg, saved_pos, saved_mtp_len};

    const bool stage_async = bailing_decode_stage_async_enabled();
    const bool async_tail = bailing_async_tail_commit_enabled();
    std::vector<Array> stage;

    // Non-mutating KDA verify (zero state snapshots) + tentative MLA KV append.
    Array h = embed_tokens(model, tokens);
    Array u = cfg.num_hidden_layers > 0
        ? rms_norm(h, model.layers[0].input_layernorm, cfg.rms_norm_eps)
        : rms_norm(h, model.final_norm, cfg.rms_norm_eps);
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const auto& lw = model.layers[static_cast<size_t>(l)];
        Array attn = Array(0.0f);
        if (cfg.is_mla_layer(l)) {
            attn = mla_layer_forward(u, *lw.mla, session.mla_kv(l), saved_pos, cfg, true);
        } else {
            auto [kda_out, rec] = kda_layer_verify_forward(u, *lw.kda, session.kda_state(l), cfg);
            kda_records[static_cast<size_t>(cfg.kda_slot(l))] = std::move(rec);
            attn = kda_out;
        }
        auto [h_mid, v] = residual_rms_norm(h, attn, lw.post_attention_layernorm, cfg.rms_norm_eps);
        h = std::move(h_mid);

        const Array& next_norm = (l + 1 < cfg.num_hidden_layers)
            ? model.layers[static_cast<size_t>(l + 1)].input_layernorm
            : model.final_norm;
        auto [h_next, u_next] = cfg.is_moe_layer(l)
            ? moe_layer_forward_residual_norm(v, h, *lw.moe, next_norm, cfg, l, true)
            : residual_rms_norm(h, bailing_dense_mlp_forward(v, lw, cfg.shared_swiglu_limit(l), true),
                                next_norm, cfg.rms_norm_eps);
        h = std::move(h_next);
        u = std::move(u_next);
        if (stage_async && (l + 1) % cfg.layer_group_size == 0 && l + 1 < cfg.num_hidden_layers) {
            if (cfg.is_mla_layer(l)) {
                session.mla_kv(l).retain_append_roots(saved_pos, stage);
            }
            stage.push_back(h);
            stage.push_back(u);
            vf::async_eval(std::move(stage));
            stage.clear();
        }
    }
    stage.clear();

    Array h_norm = std::move(u);
    Array logits = head_project(h_norm, model.lm_head, true);
    auto readout = mtp_logit_readout(logits);
    mx::eval(readout);
    if (stage_async || async_tail) {
        logits = Array(0.0f);
    }

    // Only the kept rows must be finite: a rejected row is never read.
    MtpVerifyResult res;
    res.argmax.reserve(static_cast<size_t>(seq_len));
    const auto* summary = readout.data<uint32_t>();
    int accepted = 0;
    for (int i = 0; i < seq_len; ++i) {
        if (!summary[i * 2 + 1]) throw std::runtime_error("non-finite Bailing verification logits");
        const auto token = static_cast<int32_t>(summary[i * 2]);
        res.argmax.push_back(token);
        if (i + 1 == seq_len || token != tokens[i + 1] ||
            std::find(stop_ids.begin(), stop_ids.end(), static_cast<uint32_t>(token)) != stop_ids.end()) {
            break;
        }
        ++accepted;
    }
    const int kept = accepted + 1;
    res.accepted_drafts = accepted;
    res.kept_inputs = kept;
    res.emitted = res.argmax;

    // Stage the kept prefix. The guard drops the NextN prefix rows if a step fails.
    std::vector<Array> pending;
    if (stage_async || async_tail) {
        if (session.mtp_enabled && kept > 1) {
            forward_mtp_cache_prefix_kv_only(model, session,
                mx::slice(h_norm, {0, 0}, {kept - 1, cfg.hidden_size}),
                tokens.subspan(1, kept - 1), saved_pos, plan);
            session.mla_kv(cfg.num_hidden_layers).retain_append_roots(saved_pos, pending);
        }
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            if (cfg.is_mla_layer(l)) {
                session.mla_kv(l).truncate(saved_pos + kept);
            } else {
                const auto slot = static_cast<size_t>(cfg.kda_slot(l));
                auto& st = session.kda_state(l);
                kda_commit_replay(st, *model.layers[static_cast<size_t>(l)].kda, cfg, kda_records[slot], kept);
                st.collect_roots(pending);
            }
        }
        kda_records.clear();
        if (cfg.num_nextn_layers > 0) {
            auto& mtp_kv = session.mla_kv(cfg.num_hidden_layers);
            if (mtp_kv.length() > saved_pos + kept - 1) {
                mtp_kv.truncate(saved_pos + kept - 1);
            }
        }
        if (session.mtp_enabled && kept > 1) {
            session.mtp_stats[4] += kept - 1;
        }
        Array last_hidden = mx::slice(h_norm, {kept - 1, 0}, {kept, cfg.hidden_size});
        h_norm = Array(0.0f);
        pending.push_back(last_hidden);
        session.set_last_hidden(last_hidden);
        session.set_position(saved_pos + kept);
        guard.committed = true;
        if (async_tail) {
            vf::async_eval(std::move(pending));
        } else {
            mx::eval(pending);
        }
        return res;
    }

    std::vector<KdaLayerState> kda_next(static_cast<size_t>(cfg.num_kda_slots()));
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (!cfg.is_mla_layer(l)) {
            const auto slot = static_cast<size_t>(cfg.kda_slot(l));
            kda_next[slot] = session.kda_state(l);
            kda_commit_replay(kda_next[slot], *model.layers[static_cast<size_t>(l)].kda, cfg, kda_records[slot], kept);
            kda_next[slot].collect_roots(pending);
        }
    }
    Array last_hidden = mx::slice(h_norm, {kept - 1, 0}, {kept, cfg.hidden_size});
    pending.push_back(last_hidden);
    if (session.mtp_enabled && kept > 1) {
        forward_mtp_cache_prefix_kv_only(model, session,
            mx::slice(h_norm, {0, 0}, {kept - 1, cfg.hidden_size}),
            tokens.subspan(1, kept - 1), saved_pos, plan);
        session.mla_kv(cfg.num_hidden_layers).retain_append_roots(saved_pos, pending);
    }
    mx::eval(pending);

    // Commit the prefix [0, kept): O(1) truncate on MLA KV and the evaluated KDA states.
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (cfg.is_mla_layer(l)) {
            session.mla_kv(l).truncate(saved_pos + kept);
        } else {
            session.kda_state(l) = std::move(kda_next[static_cast<size_t>(cfg.kda_slot(l))]);
        }
    }
    if (cfg.num_nextn_layers > 0) {
        auto& mtp_kv = session.mla_kv(cfg.num_hidden_layers);
        if (mtp_kv.length() > saved_pos + kept - 1) {
            mtp_kv.truncate(saved_pos + kept - 1);
        }
    }
    if (session.mtp_enabled && kept > 1) {
        session.mtp_stats[4] += kept - 1;
    }
    session.set_last_hidden(last_hidden);
    session.set_position(saved_pos + kept);
    guard.committed = true;
    return res;
}

std::vector<MtpDraftResult> forward_mtp_draft_batch(
    const BailingModel& model,
    std::span<const MtpDraftLane> lanes,
    vf::precision::Plan plan) {
    vf::precision::check(plan);
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    if (!model.mtp) {
        throw std::invalid_argument("model has no NextN MTP layer");
    }
    if (lanes.empty() || lanes.size() > 4) {
        throw std::invalid_argument("forward_mtp_draft_batch supports 1..4 lanes");
    }

    const auto& cfg = model.config;
    const int mtp_layer = cfg.num_hidden_layers;
    std::vector<int> saved_mtp_len;
    std::vector<int32_t> token_ids;
    std::vector<Array> hidden_rows;
    saved_mtp_len.reserve(lanes.size());
    token_ids.reserve(lanes.size());
    hidden_rows.reserve(lanes.size());

    for (size_t i = 0; i < lanes.size(); ++i) {
        const auto& lane = lanes[i];
        if (!lane.session || !lane.trunk_hidden || lane.position < 0 ||
            lane.token_id < 0 || lane.token_id >= cfg.vocab_size) {
            throw std::invalid_argument("invalid Bailing MTP draft batch lane");
        }
        if (lane.session->mla_kv(mtp_layer).length() < lane.position) {
            throw std::invalid_argument("Bailing MTP draft KV is behind trunk position");
        }
        for (size_t j = 0; j < i; ++j) {
            if (lanes[j].session == lane.session) {
                throw std::invalid_argument("forward_mtp_draft_batch requires distinct sessions");
            }
        }
        saved_mtp_len.push_back(lane.session->mla_kv(mtp_layer).length());
        token_ids.push_back(lane.token_id);
        Array h = lane.trunk_hidden->ndim() == 1
            ? mx::reshape(*lane.trunk_hidden, {1, cfg.hidden_size})
            : *lane.trunk_hidden;
        if (h.ndim() != 2 || h.shape(0) != 1 || h.shape(1) != cfg.hidden_size) {
            throw std::invalid_argument("Bailing MTP draft hidden shape mismatch");
        }
        hidden_rows.push_back(std::move(h));
    }

    struct DraftRollbackGuard {
        std::span<const MtpDraftLane> lanes;
        const std::vector<int>& saved_mtp_len;
        int mtp_layer;
        bool committed = false;
        ~DraftRollbackGuard() noexcept {
            if (!committed) {
                for (size_t i = 0; i < lanes.size(); ++i) {
                    auto& kv = lanes[i].session->mla_kv(mtp_layer);
                    const int target = std::min(saved_mtp_len[i], lanes[i].position);
                    if (kv.length() > target) {
                        kv.truncate(target);
                    }
                }
            }
        }
    } guard{lanes, saved_mtp_len, mtp_layer, false};

    const auto& mtp = *model.mtp;
    Array trunk_hiddens = hidden_rows.size() == 1 ? hidden_rows[0] : mx::concatenate(hidden_rows, 0);
    Array x = mtp_embed_fuse_batch(model.embedding_table(), token_ids, trunk_hiddens, mtp, cfg, true);
    Array u = rms_norm(x, mtp.input_layernorm, cfg.rms_norm_eps);
    Array attn = mla_layer_draft_batch(u, mtp.mla, lanes, mtp_layer, cfg);
    auto [h, v] = residual_rms_norm(x, attn, mtp.post_attention_layernorm, cfg.rms_norm_eps);
    auto [out, normed] = moe_layer_forward_residual_norm(
        v, h, mtp.moe, mtp.final_layernorm, cfg, mtp_layer, true);
    (void)out;
    Array logits = draft_head_project(normed, model.lm_head, model.draft_lm_head);

    auto readout = mtp_logit_readout(logits);
    mx::eval(readout);
    const auto* summary = readout.data<uint32_t>();
    std::vector<MtpDraftResult> results;
    results.reserve(lanes.size());
    for (size_t i = 0; i < lanes.size(); ++i) {
        if (!summary[i * 2 + 1]) {
            throw std::runtime_error("non-finite Bailing MTP logits");
        }
        results.push_back({static_cast<int32_t>(summary[i * 2])});
    }
    guard.committed = true;
    return results;
}

std::vector<MtpVerifyResult> forward_mtp_verify_batch(
    const BailingModel& model,
    std::span<const PrefillLane> lanes,
    vf::precision::Plan plan,
    std::span<const uint32_t> stop_ids,
    std::span<const std::span<const uint32_t>> per_lane_stop_ids) {
    vf::precision::check(plan);
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    const auto& cfg = model.config;
    if (lanes.empty() || lanes.size() > 4) {
        throw std::invalid_argument("forward_mtp_verify_batch supports 1..4 lanes");
    }
    if (!per_lane_stop_ids.empty() && per_lane_stop_ids.size() != lanes.size()) {
        throw std::invalid_argument("forward_mtp_verify_batch stop list count mismatch");
    }

    std::vector<int32_t> flat_tokens;
    std::vector<int> ends;
    std::vector<int> saved_pos;
    std::vector<int> saved_mtp_len;
    ends.reserve(lanes.size() + 1);
    saved_pos.reserve(lanes.size());
    saved_mtp_len.reserve(lanes.size());
    ends.push_back(0);

    for (size_t i = 0; i < lanes.size(); ++i) {
        const auto& lane = lanes[i];
        if (!lane.session) {
            throw std::invalid_argument("forward_mtp_verify_batch lane has null session");
        }
        for (size_t j = 0; j < i; ++j) {
            if (lanes[j].session == lane.session) {
                throw std::invalid_argument("forward_mtp_verify_batch requires distinct sessions");
            }
        }
        const int seq_len = static_cast<int>(lane.tokens.size());
        if (seq_len < 1 || seq_len > 2) {
            throw std::invalid_argument("forward_mtp_verify_batch supports 1..2 tokens per lane");
        }
        const int pos = lane.session->position();
        if (lane.session->mtp_enabled && cfg.num_nextn_layers > 0 && seq_len >= 2 &&
            lane.session->mla_kv(cfg.num_hidden_layers).length() != pos) {
            throw std::invalid_argument("Bailing NextN verification needs an aligned draft");
        }
        saved_pos.push_back(pos);
        saved_mtp_len.push_back(
            cfg.num_nextn_layers > 0 ? lane.session->mla_kv(cfg.num_hidden_layers).length() : 0);
        flat_tokens.insert(flat_tokens.end(), lane.tokens.begin(), lane.tokens.end());
        ends.push_back(static_cast<int>(flat_tokens.size()));
    }
    if (ends.back() > 8) {
        throw std::invalid_argument("forward_mtp_verify_batch supports at most 8 total rows");
    }

    struct RollbackGuard {
        std::span<const PrefillLane> lanes;
        const std::vector<int>& saved_pos;
        const std::vector<int>& saved_mtp_len;
        const BailingV3Config& cfg;
        bool committed = false;
        ~RollbackGuard() noexcept {
            if (!committed) {
                for (size_t i = 0; i < lanes.size(); ++i) {
                    auto& sess = *lanes[i].session;
                    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
                        if (cfg.is_mla_layer(l)) {
                            auto& kv = sess.mla_kv(l);
                            if (kv.length() > saved_pos[i]) {
                                kv.truncate(saved_pos[i]);
                            }
                        }
                    }
                    if (cfg.num_nextn_layers > 0) {
                        auto& mtp_kv = sess.mla_kv(cfg.num_hidden_layers);
                        if (mtp_kv.length() > saved_mtp_len[i]) {
                            mtp_kv.truncate(saved_mtp_len[i]);
                        }
                    }
                }
            }
        }
    } guard{lanes, saved_pos, saved_mtp_len, cfg, false};

    const bool stage_async = bailing_decode_stage_async_enabled();
    const bool async_tail = bailing_async_tail_commit_enabled();
    std::vector<std::vector<KdaReplayRecord>> kda_records;
    std::vector<KdaCohortReplayRecord> kda_cohort_records(static_cast<size_t>(cfg.num_kda_slots()));
    std::vector<Array> stage;

    Array h = embed_tokens(model, flat_tokens);
    Array u = cfg.num_hidden_layers > 0
        ? rms_norm(h, model.layers[0].input_layernorm, cfg.rms_norm_eps)
        : rms_norm(h, model.final_norm, cfg.rms_norm_eps);
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const auto& lw = model.layers[static_cast<size_t>(l)];
        Array attn = cfg.is_mla_layer(l)
            ? mla_layer_prefill_cohort(u, *lw.mla, lanes, ends, l, cfg, true, stage, false)
            : kda_layer_verify_batch(u, *lw.kda, lanes, ends, l, cfg, kda_records, kda_cohort_records);
        auto [h_mid, v] = residual_rms_norm(h, attn, lw.post_attention_layernorm, cfg.rms_norm_eps);
        h = std::move(h_mid);

        const Array& next_norm = (l + 1 < cfg.num_hidden_layers)
            ? model.layers[static_cast<size_t>(l + 1)].input_layernorm
            : model.final_norm;
        auto [h_next, u_next] = cfg.is_moe_layer(l)
            ? moe_layer_forward_residual_norm(v, h, *lw.moe, next_norm, cfg, l, true)
            : residual_rms_norm(h, bailing_dense_mlp_forward(v, lw, cfg.shared_swiglu_limit(l), true),
                                next_norm, cfg.rms_norm_eps);
        h = std::move(h_next);
        u = std::move(u_next);
        if (stage_async && (l + 1) % cfg.layer_group_size == 0 && l + 1 < cfg.num_hidden_layers) {
            stage.push_back(h);
            stage.push_back(u);
            vf::async_eval(std::move(stage));
            stage.clear();
        }
    }

    Array h_norm = std::move(u);
    Array logits = head_project(h_norm, model.lm_head, true);
    auto readout = mtp_logit_readout(logits);
    mx::eval(readout);
    stage.clear();
    if (stage_async || async_tail) {
        logits = Array(0.0f);
    }

    const auto* summary = readout.data<uint32_t>();
    const int total_rows = ends.back();
    for (int r = 0; r < total_rows; ++r) {
        if (!summary[r * 2 + 1]) {
            throw std::runtime_error("non-finite Bailing verification logits");
        }
    }

    std::vector<MtpVerifyResult> results(lanes.size());
    std::vector<int> kept_counts(lanes.size(), 0);
    std::vector<Array> pending;
    const int d = cfg.hidden_size;

    std::vector<MtpPrefixKvLane> mtp_lanes;
    std::vector<size_t> mtp_lane_indices;
    mtp_lanes.reserve(lanes.size());
    mtp_lane_indices.reserve(lanes.size());

    for (size_t i = 0; i < lanes.size(); ++i) {
        auto& sess = *lanes[i].session;
        const int s0 = ends[i];
        const int s1 = ends[i + 1];
        const int seq_len = s1 - s0;
        const auto lane_stops = per_lane_stop_ids.empty() ? stop_ids : per_lane_stop_ids[i];

        auto& res = results[i];
        res.argmax.reserve(static_cast<size_t>(seq_len));
        for (int k = 0; k < seq_len; ++k) {
            res.argmax.push_back(static_cast<int32_t>(summary[(s0 + k) * 2]));
        }

        int accepted = 0;
        for (int k = 0; k + 1 < seq_len; ++k) {
            const int32_t tok = res.argmax[static_cast<size_t>(k)];
            const bool is_stop = std::find(lane_stops.begin(), lane_stops.end(),
                                           static_cast<uint32_t>(tok)) != lane_stops.end();
            if (tok == lanes[i].tokens[static_cast<size_t>(k + 1)] && !is_stop) {
                ++accepted;
            } else {
                break;
            }
        }
        const int kept = accepted + 1;
        kept_counts[i] = kept;
        res.accepted_drafts = accepted;
        res.kept_inputs = kept;
        res.emitted.reserve(static_cast<size_t>(kept));
        for (int k = 0; k < kept; ++k) {
            res.emitted.push_back(res.argmax[static_cast<size_t>(k)]);
        }

        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            if (cfg.is_mla_layer(l)) {
                sess.mla_kv(l).truncate(saved_pos[i] + kept);
            }
        }
        if (sess.mtp_enabled && kept > 1) {
            mtp_lanes.push_back({&sess.mla_kv(cfg.num_hidden_layers),
                                 mx::slice(h_norm, {s0, 0}, {s0 + kept - 1, d}),
                                 lanes[i].tokens.subspan(1, static_cast<size_t>(kept - 1)),
                                 saved_pos[i]});
            mtp_lane_indices.push_back(i);
        }
    }

    if (!mtp_lanes.empty()) {
        forward_mtp_cache_prefix_kv_batch(model, mtp_lanes, plan, true);
        for (size_t idx : mtp_lane_indices) {
            auto& sess = *lanes[idx].session;
            sess.mla_kv(cfg.num_hidden_layers).retain_append_roots(saved_pos[idx], pending);
        }
    }

    const int num_lanes = static_cast<int>(lanes.size());
    const int proj_dim = cfg.kda_proj_dim();
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (cfg.is_mla_layer(l)) {
            continue;
        }
        const int slot = cfg.kda_slot(l);
        const auto& crec = kda_cohort_records[static_cast<size_t>(slot)];
        const auto& lw_kda = *model.layers[static_cast<size_t>(l)].kda;
        if (crec.width == num_lanes && cfg.short_conv_kernel_size == 4 &&
            kda_cohort_commit_eligible(num_lanes, crec.max_lane_len(), cfg.head_dim)) {
            std::array<KdaLayerState*, 4> st_ptrs = {nullptr, nullptr, nullptr, nullptr};
            std::array<int, 4> kept_arr = {0, 0, 0, 0};
            for (int i = 0; i < num_lanes; ++i) {
                st_ptrs[static_cast<size_t>(i)] = &lanes[static_cast<size_t>(i)].session->kda_state(l);
                kept_arr[static_cast<size_t>(i)] = kept_counts[static_cast<size_t>(i)];
            }
            vf_bailing_kda_cohort_commit_lanes(crec, lw_kda, st_ptrs, kept_arr, cfg);
        } else if (crec.width == num_lanes) {
            const auto offs = crec.resolved_offsets();
            for (int i = 0; i < num_lanes; ++i) {
                const int s0 = offs[static_cast<size_t>(i)];
                const int s1 = offs[static_cast<size_t>(i + 1)];
                KdaReplayRecord rec;
                rec.q_raw = mx::slice(crec.q_raw, {s0, 0}, {s1, proj_dim});
                rec.k_raw = mx::slice(crec.k_raw, {s0, 0}, {s1, proj_dim});
                rec.v_raw = mx::slice(crec.v_raw, {s0, 0}, {s1, proj_dim});
                rec.f_raw = mx::slice(crec.f_raw, {s0, 0}, {s1, proj_dim});
                rec.b_raw = mx::slice(crec.b_raw, {s0, 0}, {s1, cfg.num_heads});
                kda_commit_replay(lanes[static_cast<size_t>(i)].session->kda_state(l),
                                  lw_kda, cfg, rec, kept_counts[static_cast<size_t>(i)]);
            }
        } else {
            for (size_t i = 0; i < lanes.size(); ++i) {
                kda_commit_replay(lanes[i].session->kda_state(l), lw_kda, cfg,
                                  kda_records[i][static_cast<size_t>(slot)], kept_counts[i]);
            }
        }
    }

    for (size_t i = 0; i < lanes.size(); ++i) {
        auto& sess = *lanes[i].session;
        const int s0 = ends[i];
        const int kept = kept_counts[i];
        if (cfg.num_nextn_layers > 0) {
            auto& mtp_kv = sess.mla_kv(cfg.num_hidden_layers);
            if (mtp_kv.length() > saved_pos[i] + kept - 1) {
                mtp_kv.truncate(saved_pos[i] + kept - 1);
            }
        }

        sess.set_last_hidden(mx::slice(h_norm, {s0 + kept - 1, 0}, {s0 + kept, d}));
        sess.collect_state_roots(pending);
    }

    mtp_lanes.clear();
    kda_cohort_records.clear();
    kda_records.clear();
    h_norm = Array(0.0f);
    for (size_t idx : mtp_lane_indices) {
        lanes[idx].session->mtp_stats[4] += static_cast<uint64_t>(kept_counts[idx] - 1);
    }
    for (size_t i = 0; i < lanes.size(); ++i) {
        lanes[i].session->set_position(saved_pos[i] + kept_counts[i]);
    }
    guard.committed = true;
    if (async_tail) {
        vf::async_eval(std::move(pending));
    } else {
        mx::eval(pending);
    }
    return results;
}

}  // namespace vf::bailing
