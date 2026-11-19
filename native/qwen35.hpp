#pragma once

#include "attention.hpp"

#include <array>
#include <span>
#include <optional>
#include <utility>

namespace vf::qwen35 {

inline constexpr int hidden_size = 5120;
inline constexpr int intermediate_size = 17408;
inline constexpr int kv_heads = 4;
inline constexpr int query_heads = attention_detail::full_heads;
inline constexpr int head_dim = attention_detail::full_head_dim;
inline constexpr int query_width = query_heads * head_dim;
inline constexpr auto norm_name = "language_model.model.norm.weight";

struct Cache {
    AttentionCache delta;
    std::optional<Array> keys;
    std::optional<Array> values;
    int length = 0;
    int max_capacity = 0;
};

// Keep native MLX head-major K/V storage and feed SDPA only the initialized prefix.
inline Array append_kv(std::optional<Array>& buffer, const Array& block, int past,
                       int max_capacity = 0) {
    const int end = past + block.shape(1);
    if (!buffer || buffer->shape(1) < end) {
        const int capacity = kv_capacity(end, max_capacity);
        auto grown = mx::zeros({kv_heads, capacity, head_dim}, block.dtype());
        if (buffer) {
            auto prefix = mx::slice(*buffer, {0, 0, 0}, {kv_heads, past, head_dim});
            grown = mx::slice_update(grown, prefix, {0, 0, 0}, prefix.shape());
        }
        buffer = std::move(grown);
    }
    buffer = mx::slice_update(*buffer, block, {0, past, 0}, {kv_heads, end, head_dim});
    return mx::slice(*buffer, {0, 0, 0}, {kv_heads, end, head_dim});
}

inline Array norm(const Weights& weights, const Array& x, const std::string& name) {
    return mx::fast::rms_norm(x, weights.get(name), attention_detail::eps);
}

struct FullInputs {
    Array qg, k, v;

    FullInputs lane(int index, int rows = 1) const {
        return segment(index * rows, rows);
    }

    FullInputs segment(int offset, int rows) const {
        auto row = [offset, rows](const Array& x) {
            return mx::slice(x, {offset, 0}, {offset + rows, x.shape(1)});
        };
        return {row(qg), row(k), row(v)};
    }
};

inline FullInputs full_inputs(const Weights& weights, const std::string& name,
                              const Array& x, bool exact_lanes = false) {
    return {weights.linear(x, name + ".q_proj", exact_lanes),
            weights.linear(x, name + ".k_proj", exact_lanes),
            weights.linear(x, name + ".v_proj", exact_lanes)};
}

inline Array full_state(const Weights& weights, const std::string& name, const FullInputs& inputs,
                        const Array& positions, Cache& cache,
                        const attention_detail::RotaryEmbedding& rotary) {
    const int rows = inputs.qg.shape(0);
    auto parts = mx::split(mx::reshape(inputs.qg, {rows, query_heads, 2 * head_dim}), 2, -1);
    auto q = attention_detail::rope(norm(weights, parts[0], name + ".q_norm.weight"),
                                    positions, rotary);
    auto k = mx::reshape(inputs.k, {rows, kv_heads, head_dim});
    k = attention_detail::rope(norm(weights, k, name + ".k_norm.weight"), positions, rotary);
    auto v = mx::reshape(inputs.v, {rows, kv_heads, head_dim});
    k = append_kv(cache.keys, mx::transpose(k, {1, 0, 2}), cache.length, cache.max_capacity);
    v = append_kv(cache.values, mx::transpose(v, {1, 0, 2}), cache.length, cache.max_capacity);
    cache.length += rows;

    const bool force_fused = rows > 1 && mx::default_device() == mx::Device::gpu;
    auto attended = mx::fast::scaled_dot_product_attention(
        mx::expand_dims(mx::transpose(q, {1, 0, 2}), 0), mx::expand_dims(k, 0),
        mx::expand_dims(v, 0), 1.0f / 16.0f, -1, rows == 1 ? "" : "causal",
        {}, {}, force_fused);
    attended = mx::transpose(mx::squeeze(attended, 0), {1, 0, 2});
    return mx::reshape(attended * mx::sigmoid(parts[1]), {rows, query_width});
}

// Two consecutive rows of one session, as the MTP verification feeds them.
// Both K/V rows enter the cache with one slice_update per buffer. By default
// each row then runs the single-query SDPA of plain decode over its own causal
// prefix, so row r reads exactly the `length + r + 1` keys a one-token step
// reads. `causal` runs one two-query causal SDPA over `length + 2` keys
// instead; tests/native_qwen27_pair_sdpa.cpp checks that it is bitwise equal
// on the target GPU. The caller sets `cache.length` once it knows how many
// rows to commit.
inline Array full_state_pair(const Weights& weights, const std::string& name,
                             const FullInputs& inputs, const Array& positions, Cache& cache,
                             const attention_detail::RotaryEmbedding& rotary,
                             bool causal = false) {
    constexpr int rows = 2;
    if (inputs.qg.shape(0) != rows || positions.shape(0) != rows) {
        throw std::invalid_argument("paired attention needs two rows");
    }
    auto parts = mx::split(mx::reshape(inputs.qg, {rows, query_heads, 2 * head_dim}), 2, -1);
    auto q = attention_detail::rope(norm(weights, parts[0], name + ".q_norm.weight"),
                                    positions, rotary);
    auto k = mx::reshape(inputs.k, {rows, kv_heads, head_dim});
    k = attention_detail::rope(norm(weights, k, name + ".k_norm.weight"), positions, rotary);
    auto v = mx::reshape(inputs.v, {rows, kv_heads, head_dim});
    const int past = cache.length;
    append_kv(cache.keys, mx::transpose(k, {1, 0, 2}), past, cache.max_capacity);
    append_kv(cache.values, mx::transpose(v, {1, 0, 2}), past, cache.max_capacity);

    const auto attend = [&](const Array& query, int end, const char* mask) {
        auto keys = mx::slice(*cache.keys, {0, 0, 0}, {kv_heads, end, head_dim});
        auto values = mx::slice(*cache.values, {0, 0, 0}, {kv_heads, end, head_dim});
        auto out = mx::fast::scaled_dot_product_attention(
            mx::expand_dims(mx::transpose(query, {1, 0, 2}), 0), mx::expand_dims(keys, 0),
            mx::expand_dims(values, 0), 1.0f / 16.0f, -1, mask);
        return mx::transpose(mx::squeeze(out, 0), {1, 0, 2});
    };
    if (causal) {
        return mx::reshape(attend(q, past + rows, "causal") * mx::sigmoid(parts[1]),
                           {rows, query_width});
    }
    std::vector<Array> attended;
    attended.reserve(rows);
    for (int row = 0; row < rows; ++row) {
        auto query = mx::slice(q, {row, 0, 0}, {row + 1, query_heads, head_dim});
        attended.push_back(attend(query, past + row + 1, ""));
    }
    auto joined = mx::concatenate(std::move(attended), 0);
    return mx::reshape(joined * mx::sigmoid(parts[1]), {rows, query_width});
}

inline Array full_attention(const Weights& weights, const std::string& name, const Array& x,
                            const Array& positions, Cache& cache,
                            const attention_detail::RotaryEmbedding& rotary) {
    auto out = full_state(weights, name, full_inputs(weights, name, x), positions, cache, rotary);
    return weights.linear(out, name + ".o_proj");
}

inline Array attention_block(const Weights& weights, const std::string& prefix, bool linear,
                             const Array& input, const Array& positions, Cache& cache,
                             const attention_detail::RotaryEmbedding& rotary) {
    return linear
        ? attention_detail::gated_delta(weights, prefix + ".linear_attn", input, cache.delta,
                                        attention_detail::DeltaVariant::DenseQwen)
        : full_attention(weights, prefix + ".self_attn", input, positions, cache, rotary);
}

struct AttentionLane {
    Cache* cache;
    int32_t position;
};

inline thread_local std::array<uint64_t, 2> shared_attention_layers{};
inline thread_local uint64_t stock_m4_layers = 0;

inline Array batch_attention(const Weights& weights, const std::string& prefix, bool linear,
                             const Array& input, std::span<const AttentionLane> lanes,
                             const attention_detail::RotaryEmbedding& rotary, bool exact_lanes) {
    std::vector<Array> states;
    states.reserve(lanes.size());
    if (linear) {
        const auto name = prefix + ".linear_attn";
        const auto projected = attention_detail::delta_inputs(weights, name, input, exact_lanes);
        for (int i = 0; i < static_cast<int>(lanes.size()); ++i) {
            states.push_back(attention_detail::delta_state(
                weights, name, projected.lane(i), lanes[i].cache->delta,
                attention_detail::DeltaVariant::DenseQwen, gdn::decode_enabled()));
        }
        ++shared_attention_layers[0];
        return weights.linear(mx::concatenate(std::move(states), 0), name + ".out_proj", exact_lanes);
    }

    const auto name = prefix + ".self_attn";
    const auto projected = full_inputs(weights, name, input, exact_lanes);
    for (int i = 0; i < static_cast<int>(lanes.size()); ++i) {
        const auto position = lanes[i].position;
        const int32_t positions[] = {position, position, position};
        states.push_back(full_state(weights, name, projected.lane(i),
                                    Array(positions, {1, 3}, mx::int32), *lanes[i].cache, rotary));
    }
    ++shared_attention_layers[1];
    return weights.linear(mx::concatenate(std::move(states), 0), name + ".o_proj", exact_lanes);
}

struct PrefillAttentionLane {
    Cache* cache;
    Array positions;
};

inline Array prefill_attention(const Weights& weights, const std::string& prefix, bool linear,
                               const Array& input, std::span<const PrefillAttentionLane> lanes,
                               const attention_detail::RotaryEmbedding& rotary) {
    int offset = 0;
    const auto name = prefix + (linear ? ".linear_attn" : ".self_attn");
    std::vector<Array> states;
    states.reserve(lanes.size());
    if (linear) {
        const auto projected = attention_detail::delta_inputs(weights, name, input);
        for (const auto& lane : lanes) {
            const int rows = lane.positions.shape(0);
            states.push_back(attention_detail::delta_state(
                weights, name, projected.segment(offset, rows), lane.cache->delta,
                attention_detail::DeltaVariant::DenseQwen, false));
            offset += rows;
        }
    } else {
        const auto projected = full_inputs(weights, name, input);
        for (const auto& lane : lanes) {
            const int rows = lane.positions.shape(0);
            states.push_back(full_state(weights, name, projected.segment(offset, rows),
                                        lane.positions, *lane.cache, rotary));
            offset += rows;
        }
    }
    return weights.linear(mx::concatenate(std::move(states), 0),
                          name + (linear ? ".out_proj" : ".o_proj"));
}

template<class Attend>
inline Array block_with_attention(const Weights& weights, const std::string& prefix,
                                  const Array& x, Attend&& attend, bool exact_lanes = false) {
    auto input = norm(weights, x, prefix + ".input_layernorm.weight");
    auto h = x + attend(input);
    auto feed = norm(weights, h, prefix + ".post_attention_layernorm.weight");
    const auto mlp = prefix + ".mlp";
    auto gate = weights.linear(feed, mlp + ".gate_proj", exact_lanes);
    auto up = weights.linear(feed, mlp + ".up_proj", exact_lanes);
    return h + weights.linear((gate * mx::sigmoid(gate)) * up, mlp + ".down_proj", exact_lanes);
}

inline Array block(const Weights& weights, const std::string& prefix, bool linear,
                   const Array& x, const Array& positions, Cache& cache,
                   const attention_detail::RotaryEmbedding& rotary) {
    return block_with_attention(weights, prefix, x, [&](const Array& input) {
        return attention_block(weights, prefix, linear, input, positions, cache, rotary);
    });
}

} // namespace vf::qwen35
