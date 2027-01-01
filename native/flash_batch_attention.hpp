#pragma once

#include "stream_sync.hpp"
#include "attention.hpp"
#include "flash_batch_qk_prep.hpp"
#include "flash_batch_qsa.hpp"
#include "ple.hpp"

#include <algorithm>
#include <span>

namespace vf::flash_batch_attention {

struct Lane {
    AttentionCache* attention;
    PleCache* ple;
    int32_t position;
};

template<class Apply>
Array concat_lanes(std::span<const Lane> lanes, Apply&& apply) {
    std::vector<Array> results;
    results.reserve(lanes.size());
    for (int n = 0; n < static_cast<int>(lanes.size()); ++n) {
        results.push_back(apply(n, lanes[n]));
    }
    return mx::concatenate(std::move(results), 0);
}

inline thread_local std::array<uint64_t, 5> sparse_lane_layers{};

// Sparse decode of W lanes whose queries all read the singleton selector: per lane the
// cache updates of `full_attention_state` (K/V append, index-key pooling, FP32 mirror)
// in the same order, then one W-lane selector and one W-lane indexed attention.
// Returns the gated outputs [W, heads * 256], or nullopt before touching any cache when a
// lane is outside the batched route (the caller then runs each lane alone).
inline std::optional<Array> sparse_lanes(const Weights& weights, const std::string& name,
                                         const attention_detail::FullInputs& projections,
                                         std::span<const Lane> lanes,
                                         const attention_detail::RotaryEmbedding& rotary, bool reuse,
                                         const std::vector<Array>& prep, int q_heads, int indexed_width) {
    using namespace attention_detail;
    const int width = static_cast<int>(lanes.size());
    // The per-lane route this replaces reads the singleton selector only with indexed lanes.
    if (!flash_batch_qsa::enabled() || !qsa_singleton::selector_enabled() || indexed_width == 0 ||
        width < 2 || width > flash_batch_qsa::max_lanes) {
        return std::nullopt;
    }
    for (const auto& lane : lanes) {
        const int end = lane.attention->kv_length + 1;
        const int blocks = end / block_size;
        // Sparse rows only: the query follows block 513's completion and every complete block
        // is in the bank (no unfinished raw tail beyond the current block).
        if (end <= (block_budget + 1) * block_size - 1 ||
            !qsa_singleton::supported(blocks, end - block_size * blocks) ||
            qsa_singleton::qualified_keep(qsa_singleton::blocks_per_thread(blocks), 3) < 0) {
            return std::nullopt;
        }
    }
    const auto index_prefix = name + ".indexer";
    std::vector<Array> queries, keys, values, banks, gates;
    std::vector<int> blocks, tails, key_tokens;
    std::vector<AttentionCache*> caches;
    std::array<int32_t, 12> position_data{};
    for (int n = 0; n < width; ++n) {
        caches.push_back(lanes[n].attention);
        std::fill_n(position_data.data() + n * 3, 3, lanes[n].position);
    }
    const Array positions_all(position_data.data(), {width, 3}, mx::int32);
    const auto index_all = mx::reshape(projections.index, {width, index_heads + 1, index_head_dim});
    const auto raw_all = mx::squeeze(mx::slice(index_all, {0, index_heads, 0},
                                             {width, index_heads + 1, index_head_dim}), 1);
    const bool indexed = append_index_keys_lanes(weights, index_prefix, raw_all, positions_all, caches,
                                                 1, rotary, qsa_singleton::bank_enabled());
    for (int n = 0; n < width; ++n) {
        const auto& lane = lanes[n];
        auto& cache = *lane.attention;
        const int past = cache.kv_length;
        auto input = projections.lane(n);
        auto q_proj = mx::reshape(input.q, {1, q_heads, 2 * full_head_dim});
        gates.push_back(mx::slice(q_proj, {0, 0, full_head_dim}, {1, q_heads, 2 * full_head_dim}));
        auto v = mx::transpose(mx::reshape(input.v, {1, kv_heads, full_head_dim}), {1, 0, 2});
        auto q = mx::slice(prep[0], {n, 0, 0}, {n + 1, q_heads, full_head_dim});
        auto k = mx::transpose(mx::slice(prep[1], {n, 0, 0}, {n + 1, kv_heads, full_head_dim}), {1, 0, 2});
        if (!cache.paged) append_attention_kv(cache, k, v, past, reuse);
        if (!indexed) {
            append_index_keys(weights, index_prefix,
                              mx::slice(raw_all, {n, 0}, {n + 1, index_head_dim}),
                              mx::slice(positions_all, {n, 0}, {n + 1, 3}), cache, rotary,
                              qsa_singleton::bank_enabled());
        }
        banks.push_back(index_score_keys(cache));
        const int end = past + 1;
        const int lane_blocks = end / block_size;
        blocks.push_back(lane_blocks);
        tails.push_back(end - block_size * lane_blocks);
        key_tokens.push_back(end);
        queries.push_back(q);
        keys.push_back(k);
        values.push_back(v);
    }
    // Score all W lanes in one fused BF16 pass when qualified; otherwise fall back to per-lane
    // head-score dispatches and the batched selector.
    std::optional<flash_batch_qsa::Tokens> selected;
    auto all_index_q = mx::slice(prep[2], {0, 0, 0}, {width, index_heads, index_head_dim});
    if (auto fused = qsa_block_keys::tokens(all_index_q, banks, blocks, tails, 1)) {
        ++flash_batch_qsa::select_calls[width];
        selected = flash_batch_qsa::Tokens{std::move(fused->rows), std::move(fused->packed)};
    } else {
        std::vector<Array> scores;
        scores.reserve(width);
        for (int n = 0; n < width; ++n) {
            auto index_q = mx::slice(prep[2], {n, 0, 0}, {n + 1, index_heads, index_head_dim});
            scores.push_back(index_head_scores(index_q, banks[n]));
        }
        selected = flash_batch_qsa::tokens(scores, key_tokens);
        if (!selected) {
            selected.emplace();
            for (int n = 0; n < width; ++n) {
                auto picks = qsa_singleton::tokens(scores[n], key_tokens[n]);
                if (!picks) {
                    throw std::runtime_error("Flash batch QSA selector declined a qualified lane");
                }
                selected->push_back(std::move(*picks));
            }
        }
    }
    const bool paged = std::any_of(caches.begin(), caches.end(), [](const auto* cache) { return bool(cache->paged); });
    if (paged) {
        std::vector<qsa_paged::Pool::Append> appends;
        appends.reserve(width);
        for (int n = 0; n < width; ++n) {
            appends.push_back(paged_append(*caches[n], keys[n], values[n], key_tokens[n] - 1));
        }
        flash_batch_qsa::remap_lanes(*selected, appends, 1);
    }
    for (int n = 0; n < width; ++n) {
        caches[n]->kv_length = key_tokens[n];
        if (auto& pool = caches[n]->paged) {
            keys[n] = pool->keys;
            values[n] = pool->values;
        }
    }
    std::vector<Array> outs;
    if (auto batched = flash_batch_qsa::attention_contiguous(
            queries, keys, values, *selected, 1, selected->packed ? &*selected->packed : nullptr, &prep[0])) {
        qsa_singleton::selected_rows += width;
        if (auto gated = flash_batch_qsa::gate_output(*batched, projections.q, q_heads)) {
            ++sparse_lane_layers[width];
            if (paged) vf::async_eval(*gated);
            return *gated;
        }
        outs.reserve(width);
        for (int n = 0; n < width; ++n) {
            outs.push_back(mx::slice(*batched, {n, 0, 0}, {n + 1, batched->shape(1), batched->shape(2)}));
        }
    } else {
        for (int n = 0; n < width; ++n) {
            outs.push_back(selected_attention(queries[n], keys[n], values[n], (*selected)[n], indexed_width));
        }
    }
    for (int n = 0; n < width; ++n) {
        outs[n] = mx::reshape(outs[n] * mx::sigmoid(gates[n]), {1, q_heads * full_head_dim});
    }
    ++sparse_lane_layers[width];
    auto out = mx::concatenate(std::move(outs), 0);
    if (paged) vf::async_eval(out);
    return out;
}

inline Array project(const Weights& weights, const std::string& prefix, bool linear, const Array& x,
                     std::span<const Lane> lanes, const attention_detail::RotaryEmbedding& rotary,
                     bool exact) {
    using namespace attention_detail;
    if (linear) {
        const auto name = prefix + ".linear_attn";
        const auto projections = delta_inputs(weights, name, x, exact);
        const bool fused = gdn::decode_enabled();
        std::array<AttentionCache*, gdn_multistep::max_split_lanes> caches{};
        if (lanes.size() <= caches.size()) {
            for (size_t n = 0; n < lanes.size(); ++n) {
                caches[n] = lanes[n].attention;
            }
            if (auto outputs = delta_state_rows(weights, name, projections,
                                                {caches.data(), lanes.size()}, 1,
                                                DeltaVariant::FlashNext, fused)) {
                return flash_gdn_out_proj(weights, *outputs, name + ".out_proj", exact);
            }
        }
        auto outputs = concat_lanes(lanes, [&](int n, const Lane& lane) {
            return delta_state(weights, name, projections.lane(n), *lane.attention,
                               DeltaVariant::FlashNext, fused);
        });
        return flash_gdn_out_proj(weights, outputs, name + ".out_proj", exact);
    }
    const auto name = prefix + ".self_attn";
    const auto projections = full_inputs(weights, name, x, exact);
    const bool reuse = flash_kv_reuse_enabled();
    const int width = static_cast<int>(lanes.size());
    const int q_heads = query_heads_of(projections.q);  // 24 (80B) or 16 (35B-A3B)
    const bool qualified_width = exact && width >= 2 && width <= 4;
    const int indexed_width = qualified_width && qsa_indexed_decode::batch_enabled() ? width : 0;
    std::optional<std::vector<Array>> prep;
    if (qualified_width && flash_batch_qk_prep::enabled()
        && std::all_of(lanes.begin(), lanes.end(), [](const Lane& lane) {
            return lane.attention->kv_length + 1 >= (block_budget + 1) * block_size;
        })) {
        std::array<int32_t, 12> positions{};
        for (int n = 0; n < width; ++n) {
            std::fill_n(positions.begin() + n * 3, 3, lanes[n].position);
        }
        prep = flash_batch_qk_prep::run(
            mx::reshape(projections.q, {width, q_heads, 2 * full_head_dim}),
            mx::reshape(projections.k, {width, kv_heads, full_head_dim}),
            mx::reshape(projections.index, {width, index_heads + 1, index_head_dim}),
            Array(positions.data(), {width, 3}, mx::int32), rotary.axes, rotary.inv_freq,
            rotary.yarn, rotary.attention_scale, weights.get(name + ".q_norm.weight"),
            weights.get(name + ".k_norm.weight"), weights.get(name + ".indexer.q_layernorm.weight"),
            lanes.front().attention->qk_scales);
    }
    if (prep) {
        if (auto outputs = sparse_lanes(weights, name, projections, lanes, rotary, reuse, *prep, q_heads,
                                        indexed_width)) {
            return weights.linear(*outputs, name + ".o_proj", exact);
        }
    }
    auto outputs = concat_lanes(lanes, [&](int n, const Lane& lane) {
        const int32_t positions[] = {lane.position, lane.position, lane.position};
        std::vector<Array> prepared_lane;
        if (prep) {
            prepared_lane = {
                mx::slice((*prep)[0], {n, 0, 0}, {n + 1, q_heads, full_head_dim}),
                mx::transpose(mx::slice((*prep)[1], {n, 0, 0}, {n + 1, kv_heads, full_head_dim}),
                              {1, 0, 2}),
                mx::slice((*prep)[2], {n, 0, 0}, {n + 1, index_heads, index_head_dim}),
            };
        }
        return full_attention_state(weights, name, projections.lane(n),
                                    Array(positions, {1, 3}, mx::int32), *lane.attention, rotary,
                                    reuse, true, false, indexed_width, prep ? &prepared_lane : nullptr);
    });
    return weights.linear(outputs, name + ".o_proj", exact);
}

inline Array ple_project(const Weights& weights, const std::string& layer_prefix, const Array& x,
                         std::span<const uint32_t> tokens, uint32_t eos,
                         std::span<const Lane> lanes, const ple_detail::MappedSource& source,
                         bool exact) {
    if (lanes.empty()) {
        return x;
    }
    const auto prefix = layer_prefix + ".ple.";
    const int width = static_cast<int>(lanes.size());
    if (width >= 2 && width <= ple_detail::max_batch_lanes && ple_detail::batch_single_pass_enabled()) {
        std::array<PleCache*, ple_detail::max_batch_lanes> caches{};
        for (int n = 0; n < width; ++n) {
            caches[n] = lanes[n].ple;
        }
        const std::span<PleCache* const> cache_span(caches.data(), width);
        std::array<std::array<uint32_t, 2>, ple_detail::max_batch_lanes> histories{};
        Array embedded(0.0f);
        if (auto batch = ple_detail::prepare_batch(weights, prefix, tokens, eos, cache_span, source)) {
            embedded = std::move(batch->embedded);
            histories = batch->token_histories;
        } else {
            embedded = concat_lanes(lanes, [&](int n, const Lane& lane) {
                auto step = ple_detail::prepare(weights, prefix, tokens.subspan(n, 1), eos,
                                                *lane.ple, source, true);
                histories[n] = step.token_history;
                return std::move(step.embedded);
            });
        }
        const auto keys = weights.linear(embedded, prefix + "key_proj", exact);
        const auto values = weights.linear(embedded, prefix + "value_proj", exact);
        if (auto fused = ple_detail::apply_batch_single_pass(
                weights, prefix, x, keys, values, cache_span,
                std::span<const std::array<uint32_t, 2>>(histories.data(), width))) {
            return std::move(*fused);
        }
        using attention_detail::projection_row;
        return concat_lanes(lanes, [&](int n, const Lane& lane) {
            return ple_detail::apply(weights, prefix, projection_row(x, n), projection_row(keys, n),
                                     projection_row(values, n), *lane.ple, histories[n]);
        });
    }
    std::vector<ple_detail::Step> steps;
    steps.reserve(lanes.size());
    auto embedded = concat_lanes(lanes, [&](int n, const Lane& lane) {
        steps.push_back(ple_detail::prepare(weights, prefix, tokens.subspan(n, 1), eos, *lane.ple, source, true));
        return steps.back().embedded;
    });
    const auto keys = weights.linear(embedded, prefix + "key_proj", exact);
    const auto values = weights.linear(embedded, prefix + "value_proj", exact);
    using attention_detail::projection_row;
    return concat_lanes(lanes, [&](int n, const Lane& lane) {
        return ple_detail::apply(weights, prefix, projection_row(x, n), projection_row(keys, n),
                                 projection_row(values, n), *lane.ple, steps[n].token_history);
    });
}

} // namespace vf::flash_batch_attention
