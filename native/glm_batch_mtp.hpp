#pragma once

#include "stream_sync.hpp"
#include "metal_kernel.hpp"
#include "glm_mtp.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace vf::glm_mtp {

struct BatchVerifyLane {
    std::span<glm53::Cache> cache;
    State* state;
    uint32_t tok0;
    uint32_t draft1;
    int position;
    int context;
    std::span<const uint32_t> eos;
};

struct BatchSampledVerifyLane {
    std::span<glm53::Cache> cache;
    State* state;
    uint32_t tok0;
    uint32_t draft1;
    int position;
    int context;
    uint32_t max_rows;
    sampling::Params sample;
    std::span<const uint32_t> seen0;
    std::span<const uint32_t> eos;
};

namespace detail {

inline glm_kda_decode::Inputs batch_kda_project(
    const Array& x, const std::array<glm_kda_decode::Projection, 6>& p) {
    const int rows = x.shape(0);
    return glm_kda_decode::project(x, p, rows > 4 ? (rows == 6 ? 2 : 4) : rows);
}

inline const Array& kda_pair_constants(glm53::Parameters& params, int layer,
                                       const glm_kda_decode::Layer& desc) {
    auto& constants = params.kda_pair_constants[layer];
    if (!constants) {
        constants = glm_kda_decode::pair_constants(desc);
    }
    return *constants;
}

inline Array batch_kda_pairs(Weights& w, glm53::Parameters& params, int layer,
                             const std::string& p, const Array& input,
                             std::span<const BatchVerifyLane> lanes,
                             std::span<TrunkMark> first, const glm_schedule::Decode& schedule) {
    namespace kda = glm_kda_decode;
    const int width = static_cast<int>(lanes.size());
    const int rows = 2 * width;
    auto linear = [&](const Array& value, const std::string& name) {
        return glm53::batch_linear(w, name, value, glm53::ProjectionFamily::kda);
    };
    const bool kda_v2_ok = schedule.fused_kda() && !schedule.verify_g6() &&
        mx::default_device() == mx::Device::gpu && input.dtype() == mx::bfloat16 &&
        glm_decode_profile::kda_v2_widths() != 0 && input.shape(1) == glm53::hidden;
    if (kda_v2_ok) {
        bool lanes_ok = true;
        for (int n = 0; n < width; ++n) {
            const auto& cache = lanes[n].cache[layer];
            if (!cache.conv || !cache.recurrent ||
                !kda::lane_supported({*cache.conv, *cache.recurrent}, input.dtype())) {
                lanes_ok = false;
                break;
            }
        }
        if (lanes_ok) {
            if (const auto bound = glm53::bind_kda_decode(w, params, layer, p)) {
                const auto& desc = bound->layer;
                const auto& constants = kda_pair_constants(params, layer, desc);
                if (kda::pairs_ready(bound->inputs, desc, constants, bound->fb_mode)) {
                    std::vector<kda::Lane> states;
                    states.reserve(width);
                    for (const auto& lane : lanes) {
                        states.push_back({*lane.cache[layer].conv, *lane.cache[layer].recurrent});
                    }
                    auto out = kda::step_pairs(batch_kda_project(input, bound->inputs), states, desc,
                                               constants, bound->fb_mode);
                    for (int n = 0; n < width; ++n) {
                        auto& state = lanes[n].cache[layer];
                        first[n][layer] = transaction::capture(state);
                        first[n][layer].conv = std::move(out.first[n].conv);
                        first[n][layer].recurrent = std::move(out.first[n].state);
                        state.conv = std::move(out.second[n].conv);
                        state.recurrent = std::move(out.second[n].state);
                    }
                    glm_g6::counts[glm_g6::kda_calls] += rows;
                    return linear(out.mixed, p + "o_proj");
                }
            }
        }
    }

    const auto flat = glm53::project_kda(p, input, linear);
    std::vector<Array> parts;
    parts.reserve(rows);
    for (int n = 0; n < width; ++n) {
        auto& state = lanes[n].cache[layer];
        const auto advance = [&](int row) {
            const glm53::KdaInput step{
                glm53::row_slice(flat.combined, row, row + 1),
                glm53::row_slice(flat.forget, row, row + 1),
                glm53::row_slice(flat.beta, row, row + 1),
                glm53::row_slice(flat.gate, row, row + 1)};
            return glm53::advance_kda(w, params, layer, p, step, input.dtype(), state, &schedule);
        };
        parts.push_back(advance(2 * n));
        first[n][layer] = transaction::capture(state);
        parts.push_back(advance(2 * n + 1));
    }
    return linear(mx::concatenate(std::move(parts), 0), p + "o_proj");
}

inline Array batch_mla_pairs(Weights& w, glm53::Parameters& params, int layer,
                             const std::string& p, const Array& input,
                             std::span<const BatchVerifyLane> lanes,
                             std::span<TrunkMark> first, const glm_schedule::Decode& schedule) {
    using namespace glm53;
    const int width = static_cast<int>(lanes.size());
    const int rows = 2 * width;
    auto linear = [&](const Array& value, const std::string& name) {
        return batch_linear(w, name, value, ProjectionFamily::mla);
    };
    const auto indexer = p + "indexer";
    const auto packed = packed_kv_b(w, p);
    auto& key = params.absorb_key[layer];
    auto& value = params.absorb_value[layer];
    if (!packed) {
        prepare_mla_weights(w, key, value, p);
    }
    const MlaHoistStatus hoist_status = !packed
        ? mla_hoist_status(w, p, *key, *value)
        : MlaHoistStatus{};
    const bool hoist = !packed && glm_decode_profile::exact_fp32() && hoist_status.enabled;
    const bool absorb_rows = hoist && hoist_status.absorb_bf16_rows;
    const auto norm_rows = [&](const Array& x, const Array& weight) {
        const auto norm = [&](const Array& row) { return mx::fast::rms_norm(row, weight, eps); };
        return hoist ? norm(x) : map_rows(x, [&](int, const Array& row) { return norm(row); });
    };
    bool any_sparse = false;
    for (int n = 0; n < width; ++n) {
        if (lanes[n].cache[layer].latent.size() + 2 > 2048) {
            any_sparse = true;
            break;
        }
    }
    const std::array input_names{p + "q_a_proj", p + "kv_a_proj_with_mqa",
                                 indexer + ".wk", indexer + ".weights_proj"};
    const auto projected = mla_pair_projections(
        w, input, std::span(input_names).first(any_sparse ? 4 : 3));
    const auto projection = [&](size_t idx) {
        return projected[idx] ? *projected[idx] : linear(input, input_names[idx]);
    };
    const auto q_norm = norm_rows(projection(0), w.get(p + "q_a_layernorm.weight"));
    const std::array query_names{p + "q_b_proj", indexer + ".wq_b"};
    const auto views = any_sparse ? mla_pair_projections(w, q_norm, query_names)
                                  : std::array<std::optional<Array>, 4>{};
    const auto query = [&](size_t idx) {
        return views[idx] ? *views[idx] : linear(q_norm, query_names[idx]);
    };
    const auto q = query(0);
    const auto kv_all = norm_rows(projection(1), w.get(p + "kv_a_layernorm.weight"));
    const auto pool_keys = projection(2);
    const auto gate_weight = mx::transpose(w.get(indexer + ".index_kpool_compress_gate"));
    const auto gate_all = hoist
        ? lane_matmul(input, gate_weight)
        : map_rows(input, [&](int, const Array& row) { return mx::matmul(row, gate_weight); });

    const auto queries_all = [&] {
        if (hoist) {
            if (absorb_rows) {
                if (auto fast = mla_absorb_bf16_rows(q, *key, false)) {
                    return std::move(*fast);
                }
            }
            return mx::reshape(
                mx::matmul(mx::reshape(q, {rows, heads, 1, q_dim}), *key),
                {rows, heads, rank});
        }
        std::vector<Array> parts;
        parts.reserve(rows);
        const auto q_heads = mx::reshape(q, {rows, heads, q_dim});
        for (int r = 0; r < rows; ++r) {
            auto part = mx::reshape(
                mx::slice(q_heads, {r, 0, 0}, {r + 1, heads, q_dim}), {heads, 1, q_dim});
            parts.push_back(mx::transpose(
                mla_head_projection(packed, key, value, part, false), {1, 0, 2}));
        }
        return mx::concatenate(std::move(parts), 0);
    }();

    std::optional<Array> index_q_all, idx_w_all;
    if (any_sparse) {
        index_q_all = mx::reshape(query(1), {rows, index_heads, index_dim});
        idx_w_all = mla_index_weights(projection(3));
    }

    std::vector<Array> latents_storage;
    latents_storage.reserve(width);
    std::vector<Cache*> pool_targets(width);
    std::vector<PoolFirstSnapshot> first_snaps(width);
    std::vector<int> pasts(width);
    std::vector<int> sparse_lanes;
    sparse_lanes.reserve(width);
    for (int n = 0; n < width; ++n) {
        auto& state = lanes[n].cache[layer];
        const int past = state.latent.size();
        const int r0 = 2 * n;
        pasts[n] = past;
        state.latent.append(row_slice(kv_all, r0, r0 + 2));
        latents_storage.push_back(state.latent.active());
        pool_targets[n] = &state;
        if (past >= pool_budget * pool_width) {
            sparse_lanes.push_back(n);
        }
    }
    const int sparse_count = static_cast<int>(sparse_lanes.size());
    append_pools_lanes(w, indexer, pool_keys, gate_all, pool_targets, 2, first_snaps);
    for (int n = 0; n < width; ++n) {
        auto& state = lanes[n].cache[layer];
        first[n][layer] = transaction::capture(state);
        first[n][layer].latent.length = pasts[n] + 1;
        first[n][layer].pools = {first_snaps[n].pools_length, first_snaps[n].pools_present};
        first[n][layer].keys_tail = std::move(first_snaps[n].keys_tail);
        first[n][layer].gate_tail = std::move(first_snaps[n].gate_tail);
    }

    Array attended_all = [&] {
        if (sparse_count == width && width >= 2 && width <= static_cast<int>(sparse_batch_max_lanes)) {
            std::array<const Array*, sparse_batch_max_lanes> latents{};
            std::array<Rows*, sparse_batch_max_lanes> pool_caches{};
            for (int n = 0; n < width; ++n) {
                latents[n] = &latents_storage[n];
                pool_caches[n] = &lanes[n].cache[layer].pools;
            }
            return attend_sparse_batch(
                queries_all,
                std::span<const Array* const>(latents.data(), width),
                *index_q_all, *idx_w_all,
                std::span<Rows* const>(pool_caches.data(), width),
                std::span<const int>(pasts.data(), width),
                2, schedule.defer_sparse());
        }
        std::optional<Array> sparse_out;
        std::vector<int> sparse_slot(width, -1);
        if (sparse_subset_batch_enabled() && sparse_count >= 2 &&
            sparse_count <= static_cast<int>(sparse_batch_max_lanes)) {
            const bool contiguous = sparse_lanes.back() - sparse_lanes.front() + 1 == sparse_count;
            std::array<const Array*, sparse_batch_max_lanes> s_latents{};
            std::array<Rows*, sparse_batch_max_lanes> s_pools{};
            std::array<int, sparse_batch_max_lanes> s_pasts{};
            for (int si = 0; si < sparse_count; ++si) {
                const int n = sparse_lanes[si];
                sparse_slot[n] = si;
                s_latents[si] = &latents_storage[n];
                s_pools[si] = &lanes[n].cache[layer].pools;
                s_pasts[si] = pasts[n];
            }
            if (contiguous) {
                const int r0 = 2 * sparse_lanes.front();
                const int r1 = r0 + 2 * sparse_count;
                sparse_out = attend_sparse_batch(
                    mx::slice(queries_all, {r0, 0, 0}, {r1, heads, rank}),
                    std::span<const Array* const>(s_latents.data(), sparse_count),
                    mx::slice(*index_q_all, {r0, 0, 0}, {r1, index_heads, index_dim}),
                    row_slice(*idx_w_all, r0, r1),
                    std::span<Rows* const>(s_pools.data(), sparse_count),
                    std::span<const int>(s_pasts.data(), sparse_count),
                    2, schedule.defer_sparse());
            } else {
                std::vector<Array> sq_parts, siq_parts, siw_parts;
                sq_parts.reserve(sparse_count);
                siq_parts.reserve(sparse_count);
                siw_parts.reserve(sparse_count);
                for (int si = 0; si < sparse_count; ++si) {
                    const int n = sparse_lanes[si];
                    const int r0 = 2 * n;
                    sq_parts.push_back(mx::slice(queries_all, {r0, 0, 0}, {r0 + 2, heads, rank}));
                    siq_parts.push_back(
                        mx::slice(*index_q_all, {r0, 0, 0}, {r0 + 2, index_heads, index_dim}));
                    siw_parts.push_back(row_slice(*idx_w_all, r0, r0 + 2));
                }
                sparse_out = attend_sparse_batch(
                    mx::concatenate(std::move(sq_parts), 0),
                    std::span<const Array* const>(s_latents.data(), sparse_count),
                    mx::concatenate(std::move(siq_parts), 0),
                    mx::concatenate(std::move(siw_parts), 0),
                    std::span<Rows* const>(s_pools.data(), sparse_count),
                    std::span<const int>(s_pasts.data(), sparse_count),
                    2, schedule.defer_sparse());
            }
            ++mla_mixed_sparse_batch_calls;
        }
        std::vector<Array> attended_lanes;
        attended_lanes.reserve(width);
        for (int n = 0; n < width; ++n) {
            if (sparse_slot[n] >= 0) {
                const int sr0 = 2 * sparse_slot[n];
                attended_lanes.push_back(
                    mx::slice(*sparse_out, {sr0, 0, 0}, {sr0 + 2, heads, rank}));
                continue;
            }
            auto& state = lanes[n].cache[layer];
            const int past = pasts[n];
            const int r0 = 2 * n;
            const auto& latent_all = latents_storage[n];

            const auto query_row = [&](int row) {
                return mx::slice(queries_all, {r0 + row, 0, 0}, {r0 + row + 1, heads, rank});
            };
            const auto dense_row = [&](int row) {
                const int end = past + row + 1;
                auto emb = mx::expand_dims(query_row(row), 2);
                auto kv = mx::reshape(row_slice(latent_all, 0, end), {1, 1, end, rank});
                return mx::squeeze(mx::fast::scaled_dot_product_attention(
                    emb, kv, kv, 0.0625f, -1, ""), 2);
            };

            auto lane_attended = [&] {
                if (past + 2 <= 2048) {
                    return mx::concatenate({dense_row(0), dense_row(1)}, 0);
                }
                auto index_q = mx::slice(*index_q_all, {r0, 0, 0}, {r0 + 2, index_heads, index_dim});
                auto idx_w = row_slice(*idx_w_all, r0, r0 + 2);
                if (past >= 2048) {
                    auto queries_lane = mx::slice(queries_all, {r0, 0, 0}, {r0 + 2, heads, rank});
                    return attend_sparse(queries_lane, latent_all, index_q, idx_w, state.pools, past,
                                         schedule.defer_sparse(), 1, true);
                }
                auto out1 = attend_sparse(
                    query_row(1), latent_all,
                    mx::slice(index_q, {1, 0, 0}, {2, index_heads, index_dim}),
                    row_slice(idx_w, 1, 2), state.pools, past + 1,
                    schedule.defer_sparse(), 1, true);
                return mx::concatenate({dense_row(0), out1}, 0);
            }();
            attended_lanes.push_back(std::move(lane_attended));
        }
        return mx::concatenate(std::move(attended_lanes), 0);
    }();
    auto values = [&] {
        if (hoist) {
            if (absorb_rows) {
                if (auto fast = mla_absorb_bf16_rows(attended_all, *value, true)) {
                    return std::move(*fast);
                }
            }
            auto projected = mx::matmul(mx::expand_dims(attended_all, 2),
                                        mx::swapaxes(*value, -1, -2));
            return mx::reshape(projected, {rows, heads * q_dim});
        }
        std::vector<Array> parts;
        parts.reserve(rows);
        for (int r = 0; r < rows; ++r) {
            auto part = mx::reshape(
                mx::slice(attended_all, {r, 0, 0}, {r + 1, heads, rank}), {heads, 1, rank});
            parts.push_back(mx::transpose(
                mla_head_projection(packed, key, value, part, true), {1, 0, 2}));
        }
        return mx::reshape(mx::concatenate(std::move(parts), 0), {rows, heads * q_dim});
    }();
    return linear(values, p + "o_proj");
}

// The stream mean and final norm of every row in two dispatches.
inline std::pair<Array, Array> hoisted_readout_rows(const Array& residual, const Array& weight) {
    auto raw = mx::mean(residual, 1);
    auto normed = mx::fast::rms_norm(raw, weight, glm53::eps);
    return {std::move(raw), std::move(normed)};
}

inline std::pair<Array, Array> readout_rows(const Array& residual, const Array& weight) {
    const auto separate = [](const Array& rows, const Array& norm_weight) {
        auto raw = glm53::map_rows(rows, [](int, const Array& row) { return mx::mean(row, 1); });
        auto normed = glm53::map_rows(raw, [&](int, const Array& row) {
            return mx::fast::rms_norm(row, norm_weight, glm53::eps);
        });
        return std::pair{std::move(raw), std::move(normed)};
    };
    // One-time bitwise check of the hoisted rows against the operators of each row.
    static const bool hoisted = [&] {
        try {
            const auto stream = vf::new_stream(mx::Device::gpu);
            mx::StreamContext context(stream);
            for (int rows : {4, 6, 8}) {
                const auto x = glm_proj::random_rows({rows, glm53::streams, glm53::hidden},
                                                     0x6d747070u + rows);
                const auto [raw, normed] = hoisted_readout_rows(x, weight);
                const auto [ref_raw, ref_normed] = separate(x, weight);
                if (!glm_g6::same_bits(raw, ref_raw) || !glm_g6::same_bits(normed, ref_normed)) {
                    return false;
                }
            }
            return true;
        } catch (const std::exception&) {
            return false;
        }
    }();
    return hoisted && residual.dtype() == mx::bfloat16 ? hoisted_readout_rows(residual, weight)
                                                       : separate(residual, weight);
}

inline TrunkRows trunk_pairs_batch(Weights& w, glm53::Parameters& params,
                                   std::span<const BatchVerifyLane> lanes,
                                   const Array& embedded, glm_schedule::Decode& schedule,
                                   std::span<TrunkMark> first) {
    using namespace glm53;
    const int width = static_cast<int>(lanes.size());
    const int rows = 2 * width;
    Hidden hidden_state{mx::broadcast_to(mx::expand_dims(embedded, 1), {rows, streams, hidden})};
    auto& roots = schedule.roots();
    roots.reserve(width * layers * 6 + 2);

    std::vector<glm_decode_moe::State*> moe_states;
    moe_states.reserve(rows);
    for (int n = 0; n < width; ++n) {
        moe_states.push_back(nullptr);
        moe_states.push_back(nullptr);
    }

    for (int i = 0; i < layers; ++i) {
        const auto name = layer_name(i);
        const auto p = name + ".self_attn.";
        batch_hc_site(w, name + ".hc_attn_", hidden_state, w.get(name + ".input_layernorm.weight"),
            schedule, [&](const Array& input) {
                return sparse(i)
                    ? batch_mla_pairs(w, params, i, p, input, lanes, first, schedule)
                    : batch_kda_pairs(w, params, i, p, input, lanes, first, schedule);
            });
        for (int n = 0; n < width; ++n) {
            moe_states[2 * n] = &lanes[n].cache[i].decode_moe;
            moe_states[2 * n + 1] = &lanes[n].cache[i].decode_moe;
        }
        batch_hc_site(w, name + ".hc_ffn_", hidden_state,
            w.get(name + ".post_attention_layernorm.weight"), schedule,
            [&](const Array& input) {
                if (i < 3) {
                    const auto linear = [&](const Array& a, const char* proj) {
                        return batch_linear(w, name + ".mlp." + proj, a, ProjectionFamily::dense);
                    };
                    return linear(swiglu(linear(input, "gate_proj"), linear(input, "up_proj")),
                                  "down_proj");
                }
                return batch_moe_rows(w, name + ".mlp", input, lanes[0].cache[i].decode_moe,
                                      moe_states, i, schedule);
            });

        schedule.start_layer(i, layers);
        const auto before = roots.size();
        for (int n = 0; n < width; ++n) {
            retain_cache(lanes[n].cache[i], roots, &schedule);
        }
        glm_schedule::counts.cache_roots += roots.size() - before;
        if (schedule.grouped()) {
            schedule.submit(i + 1, layers, hidden_state.handle());
        } else {
            roots.push_back(hidden_state.handle());
            mx::eval(roots);
            schedule.check_cache(roots, before, roots.size() - 1);
            roots.clear();
            ++glm_schedule::counts.layer_sync;
        }
    }
    auto [raw, normed] = readout_rows(hidden_state.value(),
                                      w.get(std::string(trunk) + "norm.weight"));
    return {raw, batch_linear(w, "lm_head", normed, ProjectionFamily::head)};
}

inline void prime_batch(const Weights& w, std::span<const BatchVerifyLane> lanes,
                        std::span<const size_t> accepted_indices,
                        const Array& raw_all, const Array& input_all) {
    if (accepted_indices.empty()) {
        return;
    }
    if (accepted_indices.size() == 1) {
        const size_t n = accepted_indices[0];
        const int r = static_cast<int>(2 * n);
        prime(w, *lanes[n].state,
              glm53::row_slice(raw_all, r, r + 1),
              glm53::row_slice(input_all, r + 1, r + 2));
        return;
    }
    std::vector<Array> hidden_rows, embed_rows;
    hidden_rows.reserve(accepted_indices.size());
    embed_rows.reserve(accepted_indices.size());
    for (const size_t n : accepted_indices) {
        const int r = static_cast<int>(2 * n);
        hidden_rows.push_back(glm53::row_slice(raw_all, r, r + 1));
        embed_rows.push_back(glm53::row_slice(input_all, r + 1, r + 2));
    }
    const auto fused = fuse_norms(w, mx::concatenate(std::move(hidden_rows), 0),
                                  mx::concatenate(std::move(embed_rows), 0));
    const auto projected = glm53::batch_linear(
        w, prefix + "eh_proj", fused, glm53::ProjectionFamily::dense);
    const auto local = norm(w, projected, "input_layernorm");
    const auto indexer = attention + "indexer";
    const auto latent_all = mx::fast::rms_norm(
        glm53::batch_linear(w, attention + "kv_a_proj_with_mqa", local, glm53::ProjectionFamily::mla),
        w.get(attention + "kv_a_layernorm.weight"), glm53::eps);
    const auto keys_all = glm53::batch_linear(
        w, indexer + ".wk", local, glm53::ProjectionFamily::mla);
    const auto gate_all = glm53::lane_matmul(
        local, mx::transpose(w.get(indexer + ".index_kpool_compress_gate")));
    std::vector<glm53::Cache*> fold_caches;
    fold_caches.reserve(accepted_indices.size());
    for (size_t k = 0; k < accepted_indices.size(); ++k) {
        const int row = static_cast<int>(k);
        auto& st = *lanes[accepted_indices[k]].state;
        st.cache.latent.append(glm53::row_slice(latent_all, row, row + 1));
        fold_caches.push_back(&st.cache);
        ++st.stats.folded_rows;
    }
    glm53::append_pools_lanes(w, indexer, keys_all, gate_all, fold_caches, 1);
}

inline Array draft_batch_logits(const Weights& w, Parameters& params,
                                std::span<const BatchVerifyLane> lanes,
                                std::span<const size_t> draft_indices,
                                const Array& embeddings,
                                const glm_schedule::Decode& schedule) {
    using namespace glm53;
    const size_t count = draft_indices.size();
    const int d_rows = static_cast<int>(count);
    if (count == 1) {
        const size_t n = draft_indices[0];
        auto& st = *lanes[n].state;
        auto x = fuse(w, *st.pending, embeddings);
        auto branch = norm(w, x, "input_layernorm");
        x = x + mla_with_weights(w, params.absorb_key, params.absorb_value,
            attention, branch, st.cache, schedule.defer_sparse(), 1, true);
        x = x + moe(w, prefix + "mlp", norm(w, x, "post_attention_layernorm"),
                    layer, false, st.cache.decode_moe, &schedule);
        return w.linear(norm(w, x, "shared_head.norm"), "lm_head");
    }

    std::vector<Array> pending_rows;
    pending_rows.reserve(count);
    bool any_sparse = false;
    for (const size_t n : draft_indices) {
        auto& st = *lanes[n].state;
        pending_rows.push_back(*st.pending);
        if (st.cache.latent.size() + 1 > 2048) {
            any_sparse = true;
        }
    }
    auto x = batch_linear(w, prefix + "eh_proj",
                          fuse_norms_lanes(w, pending_rows, embeddings),
                          ProjectionFamily::dense);
    auto branch = norm(w, x, "input_layernorm");

    // Layers.45 MLA across D drafting lanes (one row per drafting lane).
    auto mla_linear = [&](const Array& value, const std::string& name) {
        return batch_linear(w, name, value, ProjectionFamily::mla);
    };
    const auto indexer = attention + "indexer";
    const auto packed = packed_kv_b(w, attention);
    if (!packed) {
        prepare_mla_weights(w, params.absorb_key, params.absorb_value, attention);
    }
    const MlaHoistStatus hoist_status = !packed
        ? mla_hoist_status(w, attention, *params.absorb_key, *params.absorb_value)
        : MlaHoistStatus{};
    const bool hoist = !packed && glm_decode_profile::exact_fp32() && hoist_status.enabled;
    const bool absorb_rows = hoist && hoist_status.absorb_bf16_rows;
    const auto norm_rows = [&](const Array& val, const Array& weight) {
        const auto apply = [&](const Array& row) { return mx::fast::rms_norm(row, weight, eps); };
        return hoist ? apply(val) : map_rows(val, [&](int, const Array& row) { return apply(row); });
    };
    const std::array input_names{attention + "q_a_proj", attention + "kv_a_proj_with_mqa",
                                 indexer + ".wk", indexer + ".weights_proj"};
    const auto projected = mla_pair_projections(
        w, branch, std::span(input_names).first(any_sparse ? 4 : 3));
    const auto projection = [&](size_t idx) {
        return projected[idx] ? *projected[idx] : mla_linear(branch, input_names[idx]);
    };
    const auto q_resid = norm_rows(projection(0), w.get(attention + "q_a_layernorm.weight"));
    const std::array query_names{attention + "q_b_proj", indexer + ".wq_b"};
    const auto views = any_sparse ? mla_pair_projections(w, q_resid, query_names)
                                  : std::array<std::optional<Array>, 4>{};
    const auto query = [&](size_t idx) {
        return views[idx] ? *views[idx] : mla_linear(q_resid, query_names[idx]);
    };
    const auto q = query(0);
    const auto kv_all = norm_rows(projection(1), w.get(attention + "kv_a_layernorm.weight"));
    const auto keys_all = projection(2);
    const auto gate_weight = mx::transpose(w.get(indexer + ".index_kpool_compress_gate"));
    const auto gate_all = hoist
        ? lane_matmul(branch, gate_weight)
        : map_rows(branch, [&](int, const Array& row) { return mx::matmul(row, gate_weight); });

    const auto embedded_all = [&] {
        if (hoist) {
            if (absorb_rows) {
                if (auto fast = mla_absorb_bf16_rows(q, *params.absorb_key, false)) {
                    return mx::expand_dims(std::move(*fast), 2);
                }
            }
            return mx::matmul(mx::reshape(q, {d_rows, heads, 1, q_dim}), *params.absorb_key);
        }
        std::vector<Array> parts;
        parts.reserve(count);
        const auto q_heads = mx::reshape(q, {d_rows, heads, q_dim});
        for (int r = 0; r < d_rows; ++r) {
            auto part = mx::reshape(
                mx::slice(q_heads, {r, 0, 0}, {r + 1, heads, q_dim}), {heads, 1, q_dim});
            parts.push_back(mla_head_projection(
                packed, params.absorb_key, params.absorb_value, part, false));
        }
        return mx::stack(std::move(parts), 0);
    }();

    std::optional<Array> index_q_all, idx_w_all;
    if (any_sparse) {
        index_q_all = mx::reshape(query(1), {d_rows, index_heads, index_dim});
        idx_w_all = mla_index_weights(projection(3));
    }

    std::vector<glm_decode_moe::State*> moe_states;
    moe_states.reserve(count);
    std::vector<Array> latents_storage;
    latents_storage.reserve(count);
    std::vector<Cache*> pool_targets(count);
    std::vector<int> pasts(count);
    std::vector<int> sparse_lanes;
    sparse_lanes.reserve(count);
    for (size_t d = 0; d < count; ++d) {
        const int r = static_cast<int>(d);
        auto& st = *lanes[draft_indices[d]].state;
        moe_states.push_back(&st.cache.decode_moe);
        pasts[d] = st.cache.latent.size();
        st.cache.latent.append(row_slice(kv_all, r, r + 1));
        latents_storage.push_back(st.cache.latent.active());
        pool_targets[d] = &st.cache;
        if (pasts[d] >= pool_budget * pool_width) {
            sparse_lanes.push_back(r);
        }
    }
    const int sparse_count = static_cast<int>(sparse_lanes.size());
    append_pools_lanes(w, indexer, keys_all, gate_all, pool_targets, 1);

    const Array q_all = mx::reshape(embedded_all, {d_rows, heads, rank});
    Array attended_all = [&] {
        if (sparse_count == d_rows && count >= 2 && count <= sparse_batch_max_lanes) {
            std::array<const Array*, sparse_batch_max_lanes> latents{};
            std::array<Rows*, sparse_batch_max_lanes> pool_caches{};
            for (size_t d = 0; d < count; ++d) {
                latents[d] = &latents_storage[d];
                pool_caches[d] = &lanes[draft_indices[d]].state->cache.pools;
            }
            return attend_sparse_batch(
                q_all,
                std::span<const Array* const>(latents.data(), count),
                *index_q_all, *idx_w_all,
                std::span<Rows* const>(pool_caches.data(), count),
                std::span<const int>(pasts.data(), count),
                1, schedule.defer_sparse());
        }
        std::optional<Array> sparse_out;
        std::vector<int> sparse_slot(count, -1);
        if (sparse_subset_batch_enabled() && sparse_count >= 2 &&
            sparse_count <= static_cast<int>(sparse_batch_max_lanes)) {
            const bool contiguous = sparse_lanes.back() - sparse_lanes.front() + 1 == sparse_count;
            std::array<const Array*, sparse_batch_max_lanes> s_latents{};
            std::array<Rows*, sparse_batch_max_lanes> s_pools{};
            std::array<int, sparse_batch_max_lanes> s_pasts{};
            for (int si = 0; si < sparse_count; ++si) {
                const int d = sparse_lanes[si];
                sparse_slot[d] = si;
                s_latents[si] = &latents_storage[d];
                s_pools[si] = &lanes[draft_indices[d]].state->cache.pools;
                s_pasts[si] = pasts[d];
            }
            if (contiguous) {
                const int d0 = sparse_lanes.front();
                const int d1 = d0 + sparse_count;
                sparse_out = attend_sparse_batch(
                    mx::slice(q_all, {d0, 0, 0}, {d1, heads, rank}),
                    std::span<const Array* const>(s_latents.data(), sparse_count),
                    mx::slice(*index_q_all, {d0, 0, 0}, {d1, index_heads, index_dim}),
                    row_slice(*idx_w_all, d0, d1),
                    std::span<Rows* const>(s_pools.data(), sparse_count),
                    std::span<const int>(s_pasts.data(), sparse_count),
                    1, schedule.defer_sparse());
            } else {
                std::vector<Array> sq_parts, siq_parts, siw_parts;
                sq_parts.reserve(sparse_count);
                siq_parts.reserve(sparse_count);
                siw_parts.reserve(sparse_count);
                for (int si = 0; si < sparse_count; ++si) {
                    const int d = sparse_lanes[si];
                    sq_parts.push_back(mx::slice(q_all, {d, 0, 0}, {d + 1, heads, rank}));
                    siq_parts.push_back(
                        mx::slice(*index_q_all, {d, 0, 0}, {d + 1, index_heads, index_dim}));
                    siw_parts.push_back(row_slice(*idx_w_all, d, d + 1));
                }
                sparse_out = attend_sparse_batch(
                    mx::concatenate(std::move(sq_parts), 0),
                    std::span<const Array* const>(s_latents.data(), sparse_count),
                    mx::concatenate(std::move(siq_parts), 0),
                    mx::concatenate(std::move(siw_parts), 0),
                    std::span<Rows* const>(s_pools.data(), sparse_count),
                    std::span<const int>(s_pasts.data(), sparse_count),
                    1, schedule.defer_sparse());
            }
            ++mla_mixed_sparse_batch_calls;
        }
        std::vector<Array> attended_rows;
        attended_rows.reserve(count);
        for (size_t d = 0; d < count; ++d) {
            const int r = static_cast<int>(d);
            if (sparse_slot[r] >= 0) {
                const int si = sparse_slot[r];
                attended_rows.push_back(
                    mx::slice(*sparse_out, {si, 0, 0}, {si + 1, heads, rank}));
                continue;
            }
            const int past = pasts[d];
            if (past + 1 <= 2048) {
                auto emb = mx::slice(embedded_all, {r, 0, 0, 0}, {r + 1, heads, 1, rank});
                auto kv = mx::reshape(latents_storage[d], {1, 1, past + 1, rank});
                attended_rows.push_back(mx::squeeze(mx::fast::scaled_dot_product_attention(
                    emb, kv, kv, 0.0625f, -1, ""), 2));
                continue;
            }
            auto& st = *lanes[draft_indices[d]].state;
            auto q_lane = mx::slice(q_all, {r, 0, 0}, {r + 1, heads, rank});
            attended_rows.push_back(attend_sparse(
                q_lane, latents_storage[d],
                mx::slice(*index_q_all, {r, 0, 0}, {r + 1, index_heads, index_dim}),
                row_slice(*idx_w_all, r, r + 1), st.cache.pools, past,
                schedule.defer_sparse(), 1, true));
        }
        return mx::concatenate(std::move(attended_rows), 0);
    }();
    Array mla_values = [&] {
        if (hoist) {
            if (absorb_rows) {
                if (auto fast = mla_absorb_bf16_rows(attended_all, *params.absorb_value, true)) {
                    return std::move(*fast);
                }
            }
            auto projected = mx::matmul(
                mx::expand_dims(attended_all, 2),
                mx::swapaxes(*params.absorb_value, -1, -2));
            return mx::reshape(projected, {d_rows, heads * q_dim});
        }
        std::vector<Array> parts;
        parts.reserve(count);
        for (int r = 0; r < d_rows; ++r) {
            auto part = mx::reshape(
                mx::slice(attended_all, {r, 0, 0}, {r + 1, heads, rank}), {heads, 1, rank});
            parts.push_back(mx::transpose(
                mla_head_projection(packed, params.absorb_key, params.absorb_value, part, true),
                {1, 0, 2}));
        }
        return mx::reshape(mx::concatenate(std::move(parts), 0), {d_rows, heads * q_dim});
    }();
    x = x + mla_linear(mla_values, attention + "o_proj");

    auto ffn_in = norm(w, x, "post_attention_layernorm");
    x = x + batch_moe_rows(w, prefix + "mlp", ffn_in, *moe_states[0], moe_states, layer, schedule);
    return batch_linear(
        w, "lm_head", norm(w, x, "shared_head.norm"), ProjectionFamily::head);
}

template<class Embed>
inline void draft_batch(const Weights& w, Parameters& params,
                        std::span<const BatchVerifyLane> lanes,
                        std::span<const bool> eval_state,
                        std::span<const size_t> draft_indices,
                        std::span<const uint32_t> draft_tokens,
                        const glm_schedule::Decode& schedule, Embed&& embed,
                        std::span<uint32_t> proposals) {
    using namespace glm53;
    const size_t count = draft_indices.size();
    if (count == 0) {
        std::vector<Array> roots;
        for (size_t n = 0; n < lanes.size(); ++n) {
            if (eval_state[n]) {
                retain_cache(lanes[n].state->cache, roots, nullptr);
            }
        }
        if (!roots.empty()) {
            mx::eval(std::move(roots));
        }
        return;
    }

    auto embeddings = embed(draft_tokens);
    const int d_rows = static_cast<int>(count);
    if (embeddings.shape() != mx::Shape{d_rows, hidden} || embeddings.dtype() != mx::bfloat16) {
        throw std::runtime_error("GLM NextN batch draft requires BF16 embedding rows");
    }

    auto logits = draft_batch_logits(w, params, lanes, draft_indices, embeddings, schedule);
    auto picks = mx::argmax(logits, 1);

    std::vector<Array> roots{picks};
    for (size_t n = 0; n < lanes.size(); ++n) {
        if (eval_state[n] ||
            std::find(draft_indices.begin(), draft_indices.end(), n) != draft_indices.end()) {
            retain_cache(lanes[n].state->cache, roots, nullptr);
        }
    }
    mx::eval(std::move(roots));
    const auto* picked = picks.template data<uint32_t>();
    for (size_t d = 0; d < count; ++d) {
        const size_t n = draft_indices[d];
        auto& st = *lanes[n].state;
        proposals[n] = picked[d];
        st.drafted_input = draft_tokens[d];
        st.sampled_draft.reset();
        ++st.stats.drafts;
        ++st.stats.draft_rows;
    }
}

template<class Embed>
inline void draft_sampled_batch(const Weights& w, Parameters& params,
                                std::span<const BatchVerifyLane> lanes,
                                std::span<const bool> eval_state,
                                std::span<const size_t> draft_indices,
                                std::span<const uint32_t> draft_tokens,
                                std::span<const sampling::Params> draft_params,
                                std::span<const std::span<const uint32_t>> draft_seen,
                                std::span<const Mark> head_before,
                                std::span<const Stats> committed_stats,
                                const glm_schedule::Decode& schedule, Embed&& embed,
                                std::span<uint32_t> proposals) {
    using namespace glm53;
    const size_t count = draft_indices.size();
    if (count == 0) {
        std::vector<Array> roots;
        for (size_t n = 0; n < lanes.size(); ++n) {
            if (eval_state[n]) {
                retain_cache(lanes[n].state->cache, roots, nullptr);
            }
        }
        if (!roots.empty()) {
            mx::eval(std::move(roots));
        }
        return;
    }

    auto embeddings = embed(draft_tokens);
    const int d_rows = static_cast<int>(count);
    if (embeddings.shape() != mx::Shape{d_rows, hidden} || embeddings.dtype() != mx::bfloat16) {
        throw std::runtime_error("GLM NextN batch sampled draft requires BF16 embedding rows");
    }

    auto logits = draft_batch_logits(w, params, lanes, draft_indices, embeddings, schedule);
    std::vector<sampling::SampleDraftResult> drafted;
    drafted.reserve(count);
    std::vector<Array> roots;
    roots.reserve(count * 2 + lanes.size() * 4);
    for (size_t d = 0; d < count; ++d) {
        const int r = static_cast<int>(d);
        auto row_scores = row_slice(logits, r, r + 1);
        auto res = sampling::sample_draft_probs(row_scores, draft_params[d], {}, draft_seen[d]);
        roots.push_back(res.readout);
        roots.push_back(res.q_probs);
        drafted.push_back(std::move(res));
    }
    for (size_t n = 0; n < lanes.size(); ++n) {
        if (eval_state[n] ||
            std::find(draft_indices.begin(), draft_indices.end(), n) != draft_indices.end()) {
            retain_cache(lanes[n].state->cache, roots, nullptr);
        }
    }
    mx::eval(std::move(roots));

    for (size_t d = 0; d < count; ++d) {
        const size_t n = draft_indices[d];
        auto& st = *lanes[n].state;
        const auto* out = drafted[d].readout.template data<uint32_t>();
        if (!out[0]) {
            restore(st, head_before[n]);
            st.stats = committed_stats[n];
            invalidate(st);
            proposals[n] = no_draft;
            continue;
        }
        const uint32_t picked = out[1];
        proposals[n] = picked;
        st.drafted_input = draft_tokens[d];
        st.sampled_draft = SampledDraft{
            std::move(drafted[d].q_probs), picked, draft_params[d].abs_pos};
        ++st.stats.drafts;
        ++st.stats.draft_rows;
    }
}

inline void prewarm_batch_shapes(Weights& w) {
    using namespace glm53;
    if (mx::default_device() != mx::Device::gpu) {
        return;
    }
    struct CounterGuard {
        const uint64_t fuse = fuse_kernel_calls;
        const uint64_t fuse_lanes = fuse_lanes_calls;
        const uint64_t fast_hot = fast_hot_weight_calls;
        const decltype(nax_verify_qmv::calls) nax = nax_verify_qmv::calls;
        const uint64_t nax_wide = nax_verify_qmv::wide_calls;
        const uint64_t swiglu_calls = clamped_swiglu_kernel_calls;
        const FastSelectCounts select = fast_select_counts;
        const glm_mla_decode_sdpa::Counts sdpa = glm_mla_decode_sdpa::counts;
        const AbsorbBf16RowsCounts absorb = absorb_bf16_rows_counts;
        const uint64_t pool_batch_before = append_pools_batch_hits.load(std::memory_order_relaxed);
        ~CounterGuard() {
            fuse_kernel_calls = fuse;
            fuse_lanes_calls = fuse_lanes;
            fast_hot_weight_calls = fast_hot;
            nax_verify_qmv::calls = nax;
            nax_verify_qmv::wide_calls = nax_wide;
            clamped_swiglu_kernel_calls = swiglu_calls;
            fast_select_counts = select;
            glm_mla_decode_sdpa::counts = sdpa;
            absorb_bf16_rows_counts = absorb;
            const uint64_t pool_batch_now = append_pools_batch_hits.load(std::memory_order_relaxed);
            if (pool_batch_now > pool_batch_before) {
                append_pools_batch_hits.fetch_sub(
                    pool_batch_now - pool_batch_before, std::memory_order_relaxed);
            }
        }
    } counter_guard;

    // Compile single-row decode pipelines and held-buffer append copies at load instead of
    // lazily during the first single-lane decode step.
    prewarm_decode(w);
    // Prewarm multi-row BF16 MLA key/value absorption pipelines for R in {2, 3, 4, 6, 8}.
    try {
        const auto dummy_w = glm_proj::random_rows({heads, q_dim, rank}, 0x6d7470c0u);
        mx::eval(dummy_w);
        std::vector<Array> absorb_out;
        for (int r : {2, 3, 4, 6, 8}) {
            const auto q_in = glm_proj::random_rows({r, heads, q_dim}, 0x6d7470c1u + r);
            const auto v_in = glm_proj::random_rows({r, heads, rank}, 0x6d7470d1u + r);
            mx::eval(q_in, v_in);
            if (auto ok = mla_absorb_bf16_rows(q_in, dummy_w, false)) {
                absorb_out.push_back(std::move(*ok));
            }
            if (auto ov = mla_absorb_bf16_rows(v_in, dummy_w, true)) {
                absorb_out.push_back(std::move(*ov));
            }
        }
        if (!absorb_out.empty()) {
            mx::eval(std::move(absorb_out));
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "vesperforge: GLM absorb_bf16_rows prewarm skipped: %s\n",
                     error.what());
    }
    // Prewarm cross-lane pool tail merge and compression pipelines for rpl in {1, 2}.
    try {
        Weights pool_w;
        const std::string prewarm_idx = "prewarm_idx";
        pool_w.tensors.emplace(prewarm_idx + ".k_norm.weight", mx::ones({index_dim}, mx::bfloat16));
        pool_w.tensors.emplace(prewarm_idx + ".k_norm.bias", mx::zeros({index_dim}, mx::bfloat16));
        pool_w.tensors.emplace(prewarm_idx + ".index_kpool_compress_ape",
                               glm_proj::random_rows({pool_width, index_dim}, 0x6d7470e0u));
        std::vector<Array> pool_prewarm_out;
        for (int rpl : {1, 2}) {
            std::array<Cache, 2> tmp_caches{Cache(32), Cache(32)};
            tmp_caches[0].keys_tail = glm_proj::random_rows({2, index_dim}, 0x6d7470e1u + rpl);
            tmp_caches[0].gate_tail = glm_proj::random_rows({2, index_dim}, 0x6d7470e3u + rpl);
            tmp_caches[1].keys_tail = glm_proj::random_rows({3, index_dim}, 0x6d7470e5u + rpl);
            tmp_caches[1].gate_tail = glm_proj::random_rows({3, index_dim}, 0x6d7470e7u + rpl);
            std::array<Cache*, 2> ptrs{&tmp_caches[0], &tmp_caches[1]};
            const auto rk = glm_proj::random_rows({2 * rpl, index_dim}, 0x6d7470e9u + rpl);
            const auto rg = glm_proj::random_rows({2 * rpl, index_dim}, 0x6d7470ebu + rpl);
            std::array<PoolFirstSnapshot, 2> snaps{};
            append_pools_lanes(
                pool_w, prewarm_idx, rk, rg, ptrs, rpl,
                rpl == 2 ? std::span<PoolFirstSnapshot>(snaps) : std::span<PoolFirstSnapshot>{});
            for (auto& c : tmp_caches) {
                if (c.pools.size() > 0) {
                    pool_prewarm_out.push_back(c.pools.active());
                }
                if (c.keys_tail) {
                    pool_prewarm_out.push_back(*c.keys_tail);
                }
                if (c.gate_tail) {
                    pool_prewarm_out.push_back(*c.gate_tail);
                }
            }
        }
        if (!pool_prewarm_out.empty()) {
            mx::eval(std::move(pool_prewarm_out));
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "vesperforge: GLM append_pools_lanes prewarm skipped: %s\n",
                     error.what());
    }
    // Prewarm batched multi-lane sparse pool selector (rows_per_lane 1 and 2, BF16 and FP32
    // banks) and batched sparse MLA decode SDPA so narrowing across W=4..2 builds no pipelines.
    try {
        constexpr int prewarm_pools = pool_budget + 1;
        constexpr int prewarm_past = pool_budget * pool_width;
        constexpr int prewarm_context = prewarm_pools * pool_width;
        const std::array<int, 2> pasts{prewarm_past, prewarm_past};
        const std::array<int, 2> contexts{prewarm_context, prewarm_context};
        const auto bank32 = mx::random::normal(
            {prewarm_pools, index_dim}, mx::float32, 0.f, 1.f, mx::random::key(0x6d7470b1u));
        const auto bank16 = mx::astype(bank32, mx::bfloat16);
        const auto latent = glm_proj::random_rows({prewarm_context, rank}, 0x6d7470b2u);
        mx::eval(bank32, bank16, latent);
        const std::array<const Array*, 2> banks16{&bank16, &bank16};
        const std::array<const Array*, 2> banks32{&bank32, &bank32};
        const std::array<const Array*, 2> latents{&latent, &latent};
        std::vector<Array> batch_sparse_out;
        for (int rpl : {1, 2}) {
            const int total = 2 * rpl;
            const auto iq = glm_proj::random_rows({total, index_heads, index_dim},
                                                  0x6d7470b3u + static_cast<uint64_t>(rpl));
            const auto iw = glm_proj::random_rows({total, index_heads},
                                                  0x6d7470b6u + static_cast<uint64_t>(rpl));
            mx::eval(iq, iw);
            if (auto ids16 = select_decode_batch(iq, iw, banks16, pasts, contexts, rpl)) {
                batch_sparse_out.push_back(*ids16);
                if (rpl == 1) {
                    const auto q = glm_proj::random_rows({total, heads, rank}, 0x6d7470b9u);
                    batch_sparse_out.push_back(glm_mla_decode_sdpa::run_batch(q, latents, *ids16, 1));
                }
            }
            if (auto ids32 = select_decode_batch(iq, iw, banks32, pasts, contexts, rpl)) {
                batch_sparse_out.push_back(*ids32);
            }
        }
        if (!batch_sparse_out.empty()) {
            mx::eval(std::move(batch_sparse_out));
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "vesperforge: GLM batch sparse MLA prewarm skipped: %s\n",
                     error.what());
    }
    if (w.has(prefix + "enorm.weight") && w.has(prefix + "hnorm.weight")) {
        try {
            const auto x1 = glm_proj::random_rows({1, hidden}, 0x6d74703eu);
            mx::eval(fuse_norms(w, x1, x1));
        } catch (const std::exception& error) {
            std::fprintf(stderr, "vesperforge: GLM fuse_norms prewarm skipped: %s\n", error.what());
        }
    }
    // Prewarm tiled HC mix pipelines (RTILE = 2, 3, 4 cover rows = 2, 3, 4, 6, 8).
    if (w.has(layer_name(0) + ".hc_attn_fn")) {
        const auto& fn = w.get(layer_name(0) + ".hc_attn_fn");
        if (glm_hc_mix::supports_weight(fn)) {
            std::vector<Array> out;
            for (int r : {2, 3, 4}) {
                const auto res = glm_proj::random_rows({r, streams, hidden}, 0x6d747040u + r);
                mx::eval(res);
                out.push_back(glm_hc_mix::dispatch_project(res, fn, eps));
            }
            mx::eval(std::move(out));
        }
    }

    // Deduplicate (K, N, bits, group) linear shapes across layers 0, 3, 45, and lm_head.
    // Prewarm rows = 2, 3, 4 for every shape, plus rows = 6 and 8 when row_exact_qmv builds
    // distinct pipelines at those widths (N >= 512, N % 8 == 0).
    struct LinearShape {
        std::string name;
        int k;
        int n;
        int bits;
        int group;
    };
    std::vector<LinearShape> shapes;
    auto consider = [&](const std::string& name, int k) {
        if (w.has_fast(name) || !w.has(name + ".weight") || !w.has(name + ".scales") ||
            !w.has(name + ".biases")) {
            return;
        }
        const auto quant = w.quant(name);
        const int n = w.get(name + ".weight").shape(0);
        for (const auto& s : shapes) {
            if (s.k == k && s.n == n && s.bits == quant.bits && s.group == quant.group_size) {
                return;
            }
        }
        shapes.push_back({name, k, n, quant.bits, quant.group_size});
    };
    const auto p0 = layer_name(0);
    for (const auto* sfx : {".self_attn.q_proj", ".self_attn.f_a_proj", ".self_attn.b_proj",
                            ".self_attn.o_proj", ".mlp.gate_proj", ".mlp.down_proj"}) {
        consider(p0 + sfx, std::string_view(sfx).find("o_proj") != std::string_view::npos
                     ? heads * kda_dim
                     : std::string_view(sfx).find("down_proj") != std::string_view::npos
                         ? glm_decode_moe::intermediate
                         : hidden);
    }
    const auto p3 = layer_name(3);
    consider(p3 + ".self_attn.q_a_proj", hidden);
    consider(p3 + ".self_attn.kv_a_proj_with_mqa", hidden);
    consider(p3 + ".self_attn.indexer.wk", hidden);
    consider(p3 + ".self_attn.indexer.weights_proj", hidden);
    if (w.has(p3 + ".self_attn.q_a_layernorm.weight")) {
        const int qa_k = w.get(p3 + ".self_attn.q_a_layernorm.weight").shape(0);
        consider(p3 + ".self_attn.q_b_proj", qa_k);
        consider(p3 + ".self_attn.indexer.wq_b", qa_k);
    }
    consider(p3 + ".self_attn.o_proj", heads * q_dim);
    consider(p3 + ".mlp.shared_experts.gate_proj", hidden);
    consider(p3 + ".mlp.shared_experts.down_proj", glm_decode_moe::intermediate);
    consider(prefix + "eh_proj", 2 * hidden);
    consider("lm_head", hidden);

    if (!shapes.empty()) {
        std::vector<Array> out;
        for (int r : {2, 3, 4, 6, 8}) {
            for (const auto& s : shapes) {
                if (r >= 6 && !(s.n >= 512 && s.n % 8 == 0)) {
                    continue;
                }
                const auto x = glm_proj::random_rows({r, s.k}, 0x6d747041u + r);
                mx::eval(x);
                if (auto y = row_exact_qmv::project(
                        x, w.get(s.name + ".weight"), w.get(s.name + ".scales"),
                        w.get(s.name + ".biases"), s.group, s.bits)) {
                    out.push_back(*y);
                }
            }
        }
        if (!out.empty()) {
            mx::eval(std::move(out));
        }
    }

    // Prewarm and probe the shared MLA projections for the NextN draft (2..4 rows) and the
    // trunk (4, 6 and 8 rows). Layers with the same shapes and quantization share a verdict.
    for (int i = 0; i <= layers; ++i) {
        const auto p = layer_name(i) + ".self_attn.";
        if ((i < layers && !sparse(i)) || !w.has(p + "q_a_proj.weight") ||
            !w.has(p + "q_a_layernorm.weight")) {
            continue;
        }
        const std::array input_names{p + "q_a_proj", p + "kv_a_proj_with_mqa",
                                     p + "indexer.wk", p + "indexer.weights_proj"};
        const std::array query_names{p + "q_b_proj", p + "indexer.wq_b"};
        const int qa_k = w.get(p + "q_a_layernorm.weight").shape(0);
        for (int r : {2, 3, 4, 6, 8}) {
            const auto x = glm_proj::random_rows({r, hidden}, 0x6d747080u + r);
            mla_pair_projections(w, x, input_names);
            mla_pair_projections(w, x, std::span(input_names).first(3));
            mla_pair_projections(w, glm_proj::random_rows({r, qa_k}, 0x6d747090u + r), query_names);
        }
    }
    if (w.has(std::string(trunk) + "norm.weight")) {
        readout_rows(glm_proj::random_rows({4, streams, hidden}, 0x6d7470a0u),
                     w.get(std::string(trunk) + "norm.weight"));
    }

    // Prewarm KDA project for rows = 3, 4, 6, 8 and step_pairs for 2..4 lanes (its probe runs
    // every width) across every unique KDA bit-width signature.
    glm53::Parameters scratch;
    scratch.generation = w.generation;
    std::vector<int> seen_kda_bits;
    for (int i = 0; i < layers; ++i) {
        if (sparse(i)) {
            continue;
        }
        const auto p = layer_name(i) + ".self_attn.";
        if (const auto bound = bind_kda_decode(w, scratch, i, p)) {
            glm_kda_decode::pairs_ready(bound->inputs, bound->layer,
                                        kda_pair_constants(scratch, i, bound->layer), bound->fb_mode,
                                        w.generation);
            int sig = bound->fb_mode;
            const auto add = [&](Quant q) {
                sig = (sig << 3) | (q.bits == 4 ? 0 : q.bits == 6 ? 1 : 2) |
                    (q.group_size == 32 ? 4 : 0);
            };
            for (const auto& projection : bound->inputs) add(projection.quant);
            add(bound->layer.fb.quant);
            add(bound->layer.gb.quant);
            if (std::find(seen_kda_bits.begin(), seen_kda_bits.end(), sig) != seen_kda_bits.end()) {
                continue;
            }
            seen_kda_bits.push_back(sig);
            for (int r : {3, 4}) {
                const auto x = glm_proj::random_rows({r, hidden}, 0x6d747050u + r);
                mx::eval(x);
                auto proj = glm_kda_decode::project(x, bound->inputs);
                mx::eval(proj.combined, proj.fa, proj.ga, proj.beta);
            }
            for (int r : {6, 8}) {
                const auto x = glm_proj::random_rows({r, hidden}, 0x6d747050u + r);
                mx::eval(x);
                auto proj = batch_kda_project(x, bound->inputs);
                mx::eval(proj.combined, proj.fa, proj.ga, proj.beta);
            }
        }
    }

    // Prewarm router and MoE kernels for rows = 2, 3, 4, 6, 8 using layer 45 (already stacked).
    const auto moe_name = prefix + "mlp";
    if (w.has(moe_name + ".gate.weight") &&
        w.has(moe_name + ".gate.e_score_correction_bias")) {
        const auto& gate_w = w.get(moe_name + ".gate.weight");
        const auto& bias_w = w.get(moe_name + ".gate.e_score_correction_bias");
        if (gate_w.shape() == mx::Shape{glm_router::experts, hidden} &&
            bias_w.shape() == mx::Shape{glm_router::experts} &&
            glm_router::supports_weight_dtype(gate_w.dtype()) &&
            glm_router::supports_weight_dtype(bias_w.dtype())) {
            // Prewarm stock FP32 router used by plain 3-lane batch decode fallback.
            try {
                const auto stock_route = glm_router::stock(
                    glm_proj::random_rows({1, hidden}, 0x6d747068u), gate_w, bias_w);
                mx::eval(stock_route.selected.ids, stock_route.selected.weights);
            } catch (const std::exception& error) {
                std::fprintf(stderr, "vesperforge: GLM stock router prewarm skipped: %s\n",
                             error.what());
            }
        }
    }
    if (w.has(moe_name + ".switch_mlp.gate_proj.weight") &&
        w.has(moe_name + ".gate.weight") &&
        w.has(moe_name + ".gate.e_score_correction_bias") &&
        glm_router::supports_weight_dtype(w.get(moe_name + ".gate.weight").dtype()) &&
        glm_router::supports_weight_dtype(w.get(moe_name + ".gate.e_score_correction_bias").dtype())) {
        if (const auto plan = glm_decode_moe::make_plan(w, moe_name)) {
            const auto& gate_w = w.get(moe_name + ".gate.weight");
            const auto& bias_w = w.get(moe_name + ".gate.e_score_correction_bias");
            const auto& v2 = glm_decode_moe::v2_status(
                *plan,
                [&](const Array& x) {
                    auto scores = glm_router::score(x, gate_w, bias_w, false);
                    return std::pair{scores[0], scores[1]};
                },
                [&](const Array& sigmoid, const Array& biased) {
                    auto sel = glm_router::select(sigmoid, biased);
                    return std::pair{sel.ids, sel.weights};
                });
            std::vector<Array> out;
            for (int r : {2, 3, 4, 6, 8}) {
                const auto x = glm_proj::random_rows({r, hidden}, 0x6d747060u + r);
                mx::eval(x);
                auto scores = glm_router::score(x, gate_w, bias_w, false);
                auto sel = glm_router::select(scores[0], scores[1]);
                const bool fuse_shared = plan->fuses_shared(
                    (r == 2 && glm_decode_moe::batch_shared_enabled(2)) ||
                    (r == 4 && glm_decode_moe::batch_shared_enabled(4)));
                auto act = glm_decode_moe::activate_rows(
                    *plan, x, &sel.ids, fuse_shared);
                out.push_back(glm_decode_moe::combine_rows(
                    *plan, act.out, sel.ids, sel.weights, fuse_shared, v2.down_rows));
            }
            if (!out.empty()) {
                mx::eval(std::move(out));
            }
        }
    }
}

struct PrewarmBatchRegistrar {
    PrewarmBatchRegistrar() noexcept {
        batch_prewarm_hook() = &prewarm_batch_shapes;
    }
};

inline const PrewarmBatchRegistrar prewarm_batch_registrar{};

}  // namespace detail

template<class Embed>
std::vector<Step> verify_mtp2_batch(
    Weights& w, glm53::Parameters& trunk, Parameters& params,
    std::span<const BatchVerifyLane> lanes,
    glm_schedule::Decode& schedule, Embed&& embed) {
    using namespace glm53;
    const size_t width = lanes.size();
    if (width == 0 || width > 4) {
        throw std::invalid_argument("GLM NextN batch verification needs 1 to 4 lanes");
    }
    if (width == 1) {
        if (!lanes[0].state) {
            throw std::invalid_argument("invalid GLM NextN batch lane state");
        }
        try {
            return {verify_mtp2(w, trunk, params, lanes[0].cache, *lanes[0].state,
                                lanes[0].tok0, lanes[0].draft1, lanes[0].position,
                                lanes[0].context, lanes[0].eos, schedule,
                                std::forward<Embed>(embed))};
        } catch (const NonFiniteLogits&) {
            invalidate(*lanes[0].state);
            return {{{0, 0}, 0, no_draft}};
        }
    }

    if (mx::default_device() != mx::Device::gpu) {
        throw std::invalid_argument("GLM NextN batch verification requires GPU");
    }
    if (std::any_of(trunk.experts_ready.begin() + 3, trunk.experts_ready.end(),
                    [](bool ready) { return !ready; })) {
        throw std::logic_error("GLM NextN verification requires a prefilled trunk");
    }
    for (size_t n = 0; n < width; ++n) {
        const auto& lane = lanes[n];
        if (!lane.state || lane.cache.size() != layers ||
            std::any_of(lanes.begin(), lanes.begin() + n, [&](const auto& earlier) {
                return earlier.cache.data() == lane.cache.data() || earlier.state == lane.state;
            })) {
            throw std::invalid_argument("invalid or duplicate GLM NextN batch lane");
        }
        const auto& st = *lane.state;
        if (!st.valid || !st.pending || st.drafted_input != lane.tok0 ||
            st.cache.latent.size() != lane.position ||
            lane.position < 1 || (lane.context > 0 && lane.position >= lane.context - 1) ||
            lane.tok0 >= vocabulary || lane.draft1 >= vocabulary) {
            throw std::invalid_argument("invalid GLM NextN batch verification frontier");
        }
        for (int i = 0; i < layers; ++i) {
            if (sparse(i) && (lane.cache[i].latent.size() != lane.position ||
                              lane.cache[i].pools.size() != lane.position / pool_width)) {
                throw std::logic_error("GLM NextN and trunk MLA positions disagree");
            }
        }
    }

    std::vector<uint32_t> ids;
    ids.reserve(2 * width);
    for (const auto& lane : lanes) {
        ids.push_back(lane.tok0);
        ids.push_back(lane.draft1);
    }
    auto input = embed(std::span<const uint32_t>(ids));
    const int total_rows = static_cast<int>(2 * width);
    if (input.shape() != mx::Shape{total_rows, hidden} || input.dtype() != mx::bfloat16) {
        throw std::runtime_error("GLM NextN batch verification requires 2W BF16 embedding rows");
    }

    const bool verify_donation =
        glm_mla_decode_sdpa::env_switch("VESPERFORGE_GLM_MTP_VERIFY_DONATION", false);
    struct BankProbe {
        const void* latent_ptr = nullptr;
        int latent_cap = 0;
        const void* pools_ptr = nullptr;
        int pools_cap = 0;
        mx::Dtype pools_dtype = mx::bfloat16;
    };
    std::vector<std::array<BankProbe, layers>> probes(verify_donation ? width : 0);
    std::vector<TrunkMark> before(width), first(width);
    std::vector<Mark> head_before;
    head_before.reserve(width);
    for (size_t n = 0; n < width; ++n) {
        for (int i = 0; i < layers; ++i) {
            before[n][i] = transaction::capture(lanes[n].cache[i]);
            if (verify_donation && sparse(i)) {
                if (const auto& lb = lanes[n].cache[i].latent.storage()) {
                    probes[n][i].latent_ptr = lb->buffer().raw_ptr();
                    probes[n][i].latent_cap = lb->shape(0);
                }
                if (const auto& pb = lanes[n].cache[i].pools.storage()) {
                    probes[n][i].pools_ptr = pb->buffer().raw_ptr();
                    probes[n][i].pools_cap = pb->shape(0);
                    probes[n][i].pools_dtype = pb->dtype();
                }
            }
        }
        head_before.push_back(capture(*lanes[n].state));
    }

    try {
        auto rows = detail::trunk_pairs_batch(w, trunk, lanes, input, schedule, first);
        if (rows.scores.shape() != mx::Shape{total_rows, vocabulary}) {
            throw std::runtime_error("invalid GLM NextN batch verification logits shape");
        }
        const bool use_device_readout = !host_verify_readout();
        std::optional<Array> host_scores;
        Array readout = use_device_readout
            ? verify_readout(rows.scores)
            : [&] {
                  host_scores = fp32(rows.scores);
                  return *host_scores;
              }();
        if (schedule.grouped()) {
            schedule.readout(readout, rows.raw);
        } else {
            mx::eval(readout, rows.raw);
        }
        if (verify_donation) {
            for (size_t n = 0; n < width; ++n) {
                for (int i = 0; i < layers; ++i) {
                    if (!sparse(i)) {
                        continue;
                    }
                    const auto& lb = lanes[n].cache[i].latent.storage();
                    if (probes[n][i].latent_ptr &&
                        probes[n][i].latent_cap >= lanes[n].position + 2 &&
                        (!lb || lb->buffer().raw_ptr() != probes[n][i].latent_ptr)) {
                        throw std::runtime_error(
                            "GLM NextN batch verify copied a fixed-capacity MLA latent bank");
                    }
                    const auto& pb = lanes[n].cache[i].pools.storage();
                    if (probes[n][i].pools_ptr && pb && pb->dtype() == probes[n][i].pools_dtype &&
                        probes[n][i].pools_cap >= lanes[n].cache[i].pools.size() &&
                        pb->buffer().raw_ptr() != probes[n][i].pools_ptr) {
                        throw std::runtime_error(
                            "GLM NextN batch verify copied a fixed-capacity MLA pool bank");
                    }
                }
            }
        }

        std::array<bool, 4> finite{};
        std::array<uint32_t, 4> next_tok{};
        std::array<uint32_t, 4> row1_tok{};
        if (use_device_readout) {
            const auto* words = readout.data<uint32_t>();
            for (size_t n = 0; n < width; ++n) {
                const auto* lw = words + 4 * n;
                finite[n] = lw[0] && lw[2];
                next_tok[n] = lw[1];
                row1_tok[n] = lw[3];
            }
        } else {
            const auto* values = host_scores->data<float>();
            const auto pick = [&](int row) {
                const auto* start = values + row * vocabulary;
                return static_cast<uint32_t>(std::max_element(start, start + vocabulary) - start);
            };
            for (size_t n = 0; n < width; ++n) {
                const auto* pair = values + 2 * n * vocabulary;
                finite[n] = std::all_of(pair, pair + 2 * vocabulary,
                                       [](float v) { return std::isfinite(v); });
                if (finite[n]) {
                    next_tok[n] = pick(static_cast<int>(2 * n));
                    row1_tok[n] = pick(static_cast<int>(2 * n + 1));
                }
            }
        }

        std::vector<size_t> accepted_indices;
        std::vector<size_t> draft_indices;
        std::vector<uint32_t> draft_tokens;
        std::array<bool, 4> eval_state{};
        std::array<bool, 4> lane_accepted{};
        std::array<uint32_t, 4> lane_committed{};
        std::array<uint32_t, 4> lane_current{};
        std::array<uint32_t, 4> proposals{no_draft, no_draft, no_draft, no_draft};

        for (size_t n = 0; n < width; ++n) {
            const auto& lane = lanes[n];
            if (!finite[n]) {
                for (int i = 0; i < layers; ++i) {
                    transaction::restore(lane.cache[i], before[n][i]);
                }
                restore(*lane.state, head_before[n]);
                invalidate(*lane.state);
                continue;
            }
            const auto terminal = [&](uint32_t token) {
                return std::find(lane.eos.begin(), lane.eos.end(), token) != lane.eos.end();
            };
            const uint32_t next = next_tok[n];
            const uint32_t row1_pick = row1_tok[n];
            const bool accepted = next == lane.draft1 && !terminal(next);
            const uint32_t committed = accepted ? 2u : 1u;
            const uint32_t current = accepted ? row1_pick : next;
            const bool draft_next = !terminal(current) &&
                (lane.context <= 0 || lane.position + static_cast<int>(committed) < lane.context);

            lane_accepted[n] = accepted;
            lane_committed[n] = committed;
            lane_current[n] = current;

            if (accepted) {
                accepted_indices.push_back(n);
                if (!draft_next) {
                    eval_state[n] = true;
                }
            } else {
                for (int i = 0; i < layers; ++i) {
                    transaction::restore(lane.cache[i], first[n][i]);
                }
            }

            const int last_row = static_cast<int>(2 * n + committed - 1);
            lane.state->pending = glm53::row_slice(rows.raw, last_row, last_row + 1);
            lane.state->drafted_input.reset();
            lane.state->sampled_draft.reset();
            if (draft_next) {
                draft_indices.push_back(n);
                draft_tokens.push_back(current);
            }
        }

        detail::prime_batch(w, lanes, accepted_indices, rows.raw, input);
        detail::draft_batch(
            w, params, lanes, std::span<const bool>(eval_state.data(), width),
            draft_indices, draft_tokens, schedule, std::forward<Embed>(embed),
            std::span<uint32_t>(proposals.data(), width));

        std::vector<Step> steps;
        steps.reserve(width);
        for (size_t n = 0; n < width; ++n) {
            if (!finite[n]) {
                steps.push_back({{0, 0}, 0, no_draft});
                continue;
            }
            auto& st = *lanes[n].state;
            ++st.stats.verify_steps;
            st.stats.accepted += lane_accepted[n];
            st.stats.committed += lane_committed[n];
            steps.push_back({{next_tok[n], lane_current[n]}, lane_committed[n], proposals[n]});
        }
        return steps;
    } catch (...) {
        schedule.roots().clear();
        for (size_t n = 0; n < width; ++n) {
            for (int i = 0; i < layers; ++i) {
                transaction::restore(lanes[n].cache[i], before[n][i]);
            }
            restore(*lanes[n].state, head_before[n]);
        }
        throw;
    }
}

template<class Embed>
std::vector<Step> verify_mtp2_sampled_batch(
    Weights& w, glm53::Parameters& trunk, Parameters& params,
    std::span<const BatchSampledVerifyLane> lanes,
    glm_schedule::Decode& schedule, Embed&& embed,
    size_t* active_width_out = nullptr) {
    using namespace glm53;
    const size_t width = lanes.size();
    if (width == 0 || width > 4) {
        throw std::invalid_argument("GLM NextN batch sampled verification needs 1 to 4 lanes");
    }
    if (width == 1) {
        if (!lanes[0].state) {
            throw std::invalid_argument("invalid GLM NextN batch lane state");
        }
        const auto& lane = lanes[0];
        const auto& st = *lane.state;
        const bool aligned = st.valid && st.pending && st.drafted_input == lane.tok0 &&
            st.cache.latent.size() == lane.position && st.sampled_draft &&
            st.sampled_draft->token == lane.draft1 &&
            st.sampled_draft->abs_pos == lane.sample.abs_pos;
        if (active_width_out) {
            *active_width_out = aligned ? 1u : 0u;
        }
        return {verify_mtp2_sampled(
            w, trunk, params, lane.cache, *lane.state, lane.tok0, lane.draft1,
            lane.position, lane.context, lane.max_rows, lane.sample, lane.seen0,
            lane.eos, schedule, std::forward<Embed>(embed), nullptr)};
    }

    if (mx::default_device() != mx::Device::gpu) {
        throw std::invalid_argument("GLM NextN batch sampled verification requires GPU");
    }
    if (std::any_of(trunk.experts_ready.begin() + 3, trunk.experts_ready.end(),
                    [](bool ready) { return !ready; })) {
        throw std::logic_error("GLM NextN verification requires a prefilled trunk");
    }
    const size_t word_count = (static_cast<size_t>(vocabulary) + 31u) / 32u;
    std::vector<Step> steps(width, {{0, 0}, 0, no_draft});
    std::vector<size_t> active;
    active.reserve(width);
    for (size_t n = 0; n < width; ++n) {
        const auto& lane = lanes[n];
        if (!lane.state || lane.cache.size() != layers ||
            std::any_of(lanes.begin(), lanes.begin() + n, [&](const auto& earlier) {
                return earlier.cache.data() == lane.cache.data() || earlier.state == lane.state;
            })) {
            throw std::invalid_argument("invalid or duplicate GLM NextN batch lane");
        }
        if (lane.max_rows < 2) {
            throw std::invalid_argument("GLM NextN sampled verification needs room for two rows");
        }
        if (!std::isfinite(lane.sample.temperature) || !(lane.sample.temperature > 0.0f) ||
            !std::isfinite(lane.sample.presence_penalty)) {
            throw std::invalid_argument("GLM NextN sampled verification requires finite sampling parameters");
        }
        if (lane.position < 1 || (lane.context > 0 && lane.position >= lane.context - 1) ||
            lane.tok0 >= vocabulary || lane.draft1 >= vocabulary) {
            throw std::invalid_argument("invalid GLM NextN batch sampled verification frontier");
        }
        const bool has_seen = (lane.sample.flags & sampling::flag_seen) != 0 &&
            lane.sample.presence_penalty != 0.0f;
        if (has_seen && lane.seen0.size() != word_count) {
            throw std::invalid_argument("sampling seen bitmap has the wrong number of words");
        }
        for (int i = 0; i < layers; ++i) {
            if (sparse(i) && (lane.cache[i].latent.size() != lane.position ||
                              lane.cache[i].pools.size() != lane.position / pool_width)) {
                throw std::logic_error("GLM NextN and trunk MLA positions disagree");
            }
        }
        const auto& st = *lane.state;
        if (!st.valid || !st.pending || st.drafted_input != lane.tok0 ||
            st.cache.latent.size() != lane.position || !st.sampled_draft ||
            st.sampled_draft->token != lane.draft1 ||
            st.sampled_draft->abs_pos != lane.sample.abs_pos) {
            invalidate(*lane.state);
            steps[n] = {{0, 0}, 0, no_draft};
            continue;
        }
        active.push_back(n);
    }
    if (active_width_out) {
        *active_width_out = active.size();
    }
    if (active.empty()) {
        return steps;
    }
    if (active.size() == 1) {
        const size_t n = active[0];
        const auto& lane = lanes[n];
        steps[n] = verify_mtp2_sampled(
            w, trunk, params, lane.cache, *lane.state, lane.tok0, lane.draft1,
            lane.position, lane.context, lane.max_rows, lane.sample, lane.seen0,
            lane.eos, schedule, std::forward<Embed>(embed), nullptr);
        return steps;
    }

    const size_t active_width = active.size();
    std::array<BatchVerifyLane, 4> active_views{};
    std::vector<uint32_t> ids;
    ids.reserve(2 * active_width);
    std::vector<Array> q_probs;
    q_probs.reserve(active_width);
    for (size_t a = 0; a < active_width; ++a) {
        const auto& lane = lanes[active[a]];
        active_views[a] = {lane.cache, lane.state, lane.tok0, lane.draft1,
                           lane.position, lane.context, lane.eos};
        ids.push_back(lane.tok0);
        ids.push_back(lane.draft1);
        q_probs.push_back(lane.state->sampled_draft->q_probs);
    }
    const std::span<const BatchVerifyLane> active_span(active_views.data(), active_width);

    auto input = embed(std::span<const uint32_t>(ids));
    const int total_rows = static_cast<int>(2 * active_width);
    if (input.shape() != mx::Shape{total_rows, hidden} || input.dtype() != mx::bfloat16) {
        throw std::runtime_error("GLM NextN batch verification requires 2W BF16 embedding rows");
    }

    const bool verify_donation =
        glm_mla_decode_sdpa::env_switch("VESPERFORGE_GLM_MTP_VERIFY_DONATION", false);
    struct BankProbe {
        const void* latent_ptr = nullptr;
        int latent_cap = 0;
        const void* pools_ptr = nullptr;
        int pools_cap = 0;
        mx::Dtype pools_dtype = mx::bfloat16;
    };
    std::vector<std::array<BankProbe, layers>> probes(verify_donation ? active_width : 0);
    std::vector<TrunkMark> before(active_width), first(active_width);
    std::vector<Mark> head_before;
    head_before.reserve(active_width);
    for (size_t a = 0; a < active_width; ++a) {
        for (int i = 0; i < layers; ++i) {
            before[a][i] = transaction::capture(active_views[a].cache[i]);
            if (verify_donation && sparse(i)) {
                if (const auto& lb = active_views[a].cache[i].latent.storage()) {
                    probes[a][i].latent_ptr = lb->buffer().raw_ptr();
                    probes[a][i].latent_cap = lb->shape(0);
                }
                if (const auto& pb = active_views[a].cache[i].pools.storage()) {
                    probes[a][i].pools_ptr = pb->buffer().raw_ptr();
                    probes[a][i].pools_cap = pb->shape(0);
                    probes[a][i].pools_dtype = pb->dtype();
                }
            }
        }
        head_before.push_back(capture(*active_views[a].state));
    }

    try {
        auto rows = detail::trunk_pairs_batch(w, trunk, active_span, input, schedule, first);
        if (rows.scores.shape() != mx::Shape{total_rows, vocabulary}) {
            throw std::runtime_error("invalid GLM NextN batch verification logits shape");
        }

        std::array<sampling::Params, 4> params0{};
        std::array<bool, 4> has_seen{};
        std::vector<Array> r0_list;
        r0_list.reserve(active_width);
        for (size_t a = 0; a < active_width; ++a) {
            const auto& lane = lanes[active[a]];
            has_seen[a] = (lane.sample.flags & sampling::flag_seen) != 0 &&
                lane.sample.presence_penalty != 0.0f;
            params0[a] = lane.sample;
            params0[a].flags &= ~sampling::flag_mask;
            if (!has_seen[a]) {
                params0[a].flags &= ~sampling::flag_seen;
            }
            const auto seen0_span = has_seen[a] ? lane.seen0 : std::span<const uint32_t>{};
            const int r = static_cast<int>(2 * a);
            r0_list.push_back(sampling::rejection_verify_row0(
                row_slice(rows.scores, r, r + 1), q_probs[a], lane.draft1,
                params0[a], {}, seen0_span));
        }

        if (schedule.grouped()) {
            schedule.readout_span(r0_list, rows.scores, rows.raw);
        } else {
            std::vector<Array> eval_list = r0_list;
            eval_list.push_back(rows.scores);
            eval_list.push_back(rows.raw);
            mx::eval(std::move(eval_list));
        }

        if (verify_donation) {
            for (size_t a = 0; a < active_width; ++a) {
                for (int i = 0; i < layers; ++i) {
                    if (!sparse(i)) {
                        continue;
                    }
                    const auto& lb = active_views[a].cache[i].latent.storage();
                    if (probes[a][i].latent_ptr &&
                        probes[a][i].latent_cap >= active_views[a].position + 2 &&
                        (!lb || lb->buffer().raw_ptr() != probes[a][i].latent_ptr)) {
                        throw std::runtime_error(
                            "GLM NextN batch verify copied a fixed-capacity MLA latent bank");
                    }
                    const auto& pb = active_views[a].cache[i].pools.storage();
                    if (probes[a][i].pools_ptr && pb && pb->dtype() == probes[a][i].pools_dtype &&
                        probes[a][i].pools_cap >= active_views[a].cache[i].pools.size() &&
                        pb->buffer().raw_ptr() != probes[a][i].pools_ptr) {
                        throw std::runtime_error(
                            "GLM NextN batch verify copied a fixed-capacity MLA pool bank");
                    }
                }
            }
        }

        std::array<bool, 4> lane_ok{};
        std::array<bool, 4> lane_accepted{};
        std::array<uint32_t, 4> emitted0{};
        std::array<uint32_t, 4> emitted1{};
        std::array<std::vector<uint32_t>, 4> seen1_bufs;
        std::vector<size_t> r1_lanes;
        std::vector<Array> r1_list;
        r1_lanes.reserve(active_width);
        r1_list.reserve(active_width);

        for (size_t a = 0; a < active_width; ++a) {
            const auto& lane = lanes[active[a]];
            const auto* w0 = r0_list[a].data<uint32_t>();
            lane_ok[a] = (w0[0] != 0u);
            if (!lane_ok[a]) {
                continue;
            }
            emitted0[a] = w0[2];
            emitted1[a] = emitted0[a];
            const bool is_stop = std::find(lane.eos.begin(), lane.eos.end(), emitted0[a]) != lane.eos.end();
            lane_accepted[a] = (w0[1] != 0u) && !is_stop;
            if (lane_accepted[a]) {
                sampling::Params params1 = params0[a];
                params1.abs_pos = lane.sample.abs_pos + 1u;
                std::span<const uint32_t> seen1_span;
                if (has_seen[a]) {
                    seen1_bufs[a].assign(lane.seen0.begin(), lane.seen0.end());
                    if ((lane.draft1 >> 5) < seen1_bufs[a].size()) {
                        seen1_bufs[a][lane.draft1 >> 5] |= 1u << (lane.draft1 & 31u);
                    }
                    seen1_span = seen1_bufs[a];
                }
                const int r = static_cast<int>(2 * a + 1);
                r1_lanes.push_back(a);
                r1_list.push_back(sampling::sample_readout(
                    row_slice(rows.scores, r, r + 1), {&params1, 1}, {}, seen1_span));
            }
        }
        if (!r1_list.empty()) {
            mx::eval(r1_list);
            for (size_t k = 0; k < r1_lanes.size(); ++k) {
                const size_t a = r1_lanes[k];
                const auto* w1 = r1_list[k].data<uint32_t>();
                if (!w1[0]) {
                    lane_ok[a] = false;
                    lane_accepted[a] = false;
                } else {
                    emitted1[a] = w1[1];
                }
            }
        }

        std::vector<size_t> accepted_indices;
        std::vector<size_t> draft_indices;
        std::vector<uint32_t> draft_tokens;
        std::vector<sampling::Params> draft_params;
        std::vector<std::vector<uint32_t>> draft_seen_bufs;
        std::vector<std::span<const uint32_t>> draft_seen_spans;
        std::array<bool, 4> eval_state{};
        std::array<uint32_t, 4> lane_committed{};
        std::array<uint32_t, 4> lane_current{};
        std::array<Stats, 4> committed_stats{};
        std::array<uint32_t, 4> proposals{no_draft, no_draft, no_draft, no_draft};

        draft_seen_bufs.reserve(active_width);
        for (size_t a = 0; a < active_width; ++a) {
            const auto& lane = lanes[active[a]];
            if (!lane_ok[a]) {
                for (int i = 0; i < layers; ++i) {
                    transaction::restore(active_views[a].cache[i], before[a][i]);
                }
                restore(*active_views[a].state, head_before[a]);
                invalidate(*active_views[a].state);
                steps[active[a]] = {{0, 0}, 0, no_draft};
                continue;
            }
            const bool accepted = lane_accepted[a];
            const uint32_t committed = accepted ? 2u : 1u;
            const uint32_t current = accepted ? emitted1[a] : emitted0[a];
            const bool is_stop = std::find(lane.eos.begin(), lane.eos.end(), current) != lane.eos.end();
            const bool draft_next = !is_stop && (committed + 1u < lane.max_rows) &&
                (lane.context <= 0 || lane.position + static_cast<int>(committed) < lane.context);

            lane_committed[a] = committed;
            lane_current[a] = current;

            if (accepted) {
                accepted_indices.push_back(a);
                if (!draft_next) {
                    eval_state[a] = true;
                }
            } else {
                for (int i = 0; i < layers; ++i) {
                    transaction::restore(active_views[a].cache[i], first[a][i]);
                }
            }

            auto& st = *active_views[a].state;
            const int last_row = static_cast<int>(2 * a + committed - 1u);
            st.pending = row_slice(rows.raw, last_row, last_row + 1);
            st.drafted_input.reset();
            st.sampled_draft.reset();
            ++st.stats.verify_steps;
            st.stats.accepted += accepted;
            st.stats.committed += committed;
            committed_stats[a] = st.stats;

            if (draft_next) {
                sampling::Params params_next = params0[a];
                params_next.abs_pos = lane.sample.abs_pos + static_cast<uint64_t>(committed);
                draft_indices.push_back(a);
                draft_tokens.push_back(current);
                draft_params.push_back(params_next);
                if (has_seen[a]) {
                    std::vector<uint32_t> seen_next = accepted
                        ? std::move(seen1_bufs[a])
                        : std::vector<uint32_t>(lane.seen0.begin(), lane.seen0.end());
                    if ((current >> 5) < seen_next.size()) {
                        seen_next[current >> 5] |= 1u << (current & 31u);
                    }
                    draft_seen_bufs.push_back(std::move(seen_next));
                    draft_seen_spans.push_back(draft_seen_bufs.back());
                } else {
                    draft_seen_spans.push_back({});
                }
            }
        }

        detail::prime_batch(w, active_span, accepted_indices, rows.raw, input);
        try {
            detail::draft_sampled_batch(
                w, params, active_span, std::span<const bool>(eval_state.data(), active_width),
                draft_indices, draft_tokens, draft_params, draft_seen_spans,
                head_before, std::span<const Stats>(committed_stats.data(), active_width),
                schedule, std::forward<Embed>(embed),
                std::span<uint32_t>(proposals.data(), active_width));
        } catch (...) {
            for (const size_t a : draft_indices) {
                restore(*active_views[a].state, head_before[a]);
                active_views[a].state->stats = committed_stats[a];
                invalidate(*active_views[a].state);
                proposals[a] = no_draft;
            }
            for (size_t a = 0; a < active_width; ++a) {
                if (eval_state[a]) {
                    restore(*active_views[a].state, head_before[a]);
                    active_views[a].state->stats = committed_stats[a];
                    invalidate(*active_views[a].state);
                    proposals[a] = no_draft;
                }
            }
        }

        for (size_t a = 0; a < active_width; ++a) {
            if (!lane_ok[a]) {
                continue;
            }
            steps[active[a]] = {{emitted0[a], lane_current[a]}, lane_committed[a], proposals[a]};
        }
        return steps;
    } catch (...) {
        schedule.roots().clear();
        for (size_t a = 0; a < active_width; ++a) {
            for (int i = 0; i < layers; ++i) {
                transaction::restore(active_views[a].cache[i], before[a][i]);
            }
            restore(*active_views[a].state, head_before[a]);
        }
        throw;
    }
}

}  // namespace vf::glm_mtp
