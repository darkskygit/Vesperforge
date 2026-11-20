#pragma once

#include "attention.hpp"
#include "flash_batch_qk_prep.hpp"
#include "ple.hpp"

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

inline Array project(const Weights& weights, const std::string& prefix, bool linear, const Array& x,
                     std::span<const Lane> lanes, const attention_detail::RotaryEmbedding& rotary,
                     bool exact) {
    using namespace attention_detail;
    if (linear) {
        const auto name = prefix + ".linear_attn";
        const auto projections = delta_inputs(weights, name, x, exact);
        const bool fused = gdn::decode_enabled();
        auto outputs = concat_lanes(lanes, [&](int n, const Lane& lane) {
            return delta_state(weights, name, projections.lane(n), *lane.attention,
                               DeltaVariant::FlashNext, fused);
        });
        return weights.linear(outputs, name + ".out_proj", exact);
    }
    const auto name = prefix + ".self_attn";
    const auto projections = full_inputs(weights, name, x, exact);
    const bool reuse = flash_kv_reuse_enabled();
    const int width = static_cast<int>(lanes.size());
    const int q_heads = query_heads_of(projections.q);  // 24 (80B) or 16 (35B-A3B)
    const bool qualified_width = exact && (width == 2 || width == 4);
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
    const auto prefix = layer_prefix + ".ple.";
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
