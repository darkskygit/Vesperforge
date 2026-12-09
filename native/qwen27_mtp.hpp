#pragma once

// Native multi-token prediction (MTP) head for Qwen3.8-27B.
//
// The checkpoint ships one extra full-attention decoder layer under
// `language_model.mtp.*` (Qwen3.5 PR 990 layout):
//
//   fused = fc(concat(rms(embed(token[t + 1]), pre_fc_norm_embedding),
//                     rms(hidden[t], pre_fc_norm_hidden)))         // BF16 [5120, 10240]
//   h     = fused + o_proj(attn(rms(fused, input_layernorm)))      // own K/V cache, RoPE at t
//   h     = h + mlp(rms(h, post_attention_layernorm))
//   draft = argmax(lm_head(rms(h, mtp.norm)))                      // shared lm_head
//
// The head consumes the trunk's post-norm hidden by default and only proposes tokens. Every emitted token comes from the trunk, so
// the head arithmetic never changes the output sequence.
//
// The head cache folds one (hidden[t], token[t + 1]) pair per committed trunk
// position. Prompt and plain decode rows fold K/V only: the single head layer's
// K/V depend on nothing but `fc`, `input_layernorm`, `k_proj`/`v_proj`, `k_norm`
// and RoPE, so the SDPA, MLP and lm_head of those rows are never built.

#include "qwen35.hpp"

#include <cstdint>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace vf::qwen27_mtp {

// Tensor names of one MTP head. Flash-Next keeps the same transaction contract
// (`mtp.*`, 2560 x 4 hyper-connection streams, MoE MLP, sparse attention) and
// needs its own head forward behind this layout.
struct Layout {
    std::string_view root;
    std::string_view layer;
    std::string_view embedding;
    std::string_view head;
    int hidden;
};

inline constexpr Layout qwen27{
    "language_model.mtp", "language_model.mtp.layers.0",
    "language_model.model.embed_tokens", "language_model.lm_head", qwen35::hidden_size};

inline std::string name(std::string_view prefix, std::string_view leaf) {
    std::string out(prefix);
    out += '.';
    out += leaf;
    return out;
}

struct Options {
    // Rows of lm_head used to pick drafts; 0 reads the full vocabulary.
    int draft_vocab = 0;
    // Feed the head the trunk's pre-norm hidden (PR 990) instead of post-norm.
    bool pre_norm_hidden = false;
    // Verify full attention with the single-pass-KV Split-K causal pair kernel
    // instead of two one-query calls. Verified bitwise equal to plain decode
    // by tests/native_qwen27_pair_sdpa.cpp.
    bool causal_pair_sdpa = true;

    static Options from_env() {
        Options options;
        if (const auto* value = std::getenv("VESPERFORGE_MTP_DRAFT_VOCAB")) {
            options.draft_vocab = std::max(0, std::atoi(value));
        }
        if (const auto* value = std::getenv("VESPERFORGE_MTP_HIDDEN")) {
            options.pre_norm_hidden = std::string_view(value) == "pre";
        }
        if (const auto* value = std::getenv("VESPERFORGE_MTP_PAIR_SDPA")) {
            options.causal_pair_sdpa = std::string_view(value) == "causal";
        }
        return options;
    }
};

struct Stats {
    uint64_t drafts = 0;        // Head calls that proposed a token.
    uint64_t verify_steps = 0;  // Two-row trunk verifications.
    uint64_t accepted = 0;      // Verifications whose draft matched the trunk.
    uint64_t committed = 0;     // Trunk tokens committed by verifications.
    uint64_t folded_rows = 0;   // K/V-only pairs folded from prefill and plain decode.
    uint64_t draft_rows = 0;    // Pairs folded by draft calls (full head rows).
};

struct State {
    Options options;
    qwen35::Cache kv;              // Only keys, values and length are used.
    std::optional<Array> pending;  // [1, hidden] head input of the newest trunk row.
    int32_t pending_position = 0;
    bool consumed = false;         // `pending` is already folded with its successor token.
    bool valid = true;             // False once the trunk advanced outside the MTP timeline.
    Stats stats;

    void invalidate() {
        valid = false;
        pending.reset();
    }
};

// Rows of one fold: head inputs, the following tokens and the hidden rows' positions.
struct Pairs {
    Array hidden;     // [rows, hidden]
    Array tokens;     // [rows] uint32
    Array positions;  // [rows, 3] int32
};

inline Array norm(const Weights& weights, const Array& x, std::string_view prefix,
                  std::string_view leaf) {
    return mx::fast::rms_norm(x, weights.get(name(prefix, leaf)), attention_detail::eps);
}

inline Array rows(const Array& x, int first, int end) {
    return mx::slice(x, {first, 0}, {end, x.shape(1)});
}

// Keep one row in its own buffer so a long prefill chunk can be freed.
inline Array own_row(const Array& x, int row) {
    return mx::gather(x, Array(row), 0, {1, x.shape(1)});
}

inline Array fuse(const Weights& weights, const Layout& layout, const Pairs& pairs) {
    auto embedded = weights.embedding(pairs.tokens, std::string(layout.embedding));
    auto e = norm(weights, embedded, layout.root, "pre_fc_norm_embedding.weight");
    auto h = norm(weights, mx::astype(pairs.hidden, embedded.dtype()), layout.root,
                  "pre_fc_norm_hidden.weight");
    return weights.linear(mx::concatenate({e, h}, -1), name(layout.root, "fc"));
}

struct Folded {
    Array fused;  // [rows, hidden] residual input
    Array input;  // [rows, hidden] after input_layernorm
};

// Append the projected K/V of every pair with a single slice_update per buffer.
inline void append_projected(const Weights& weights, const std::string& attn,
                             const attention_detail::RotaryEmbedding& rotary, State& state,
                             const Array& keys, const Array& values, const Array& positions) {
    using namespace qwen35;
    const int count = keys.shape(0);
    auto k = mx::reshape(keys, {count, kv_heads, head_dim});
    k = attention_detail::rope(qwen35::norm(weights, k, name(attn, "k_norm.weight")),
                               positions, rotary);
    auto v = mx::reshape(values, {count, kv_heads, head_dim});
    append_kv(state.kv.keys, mx::transpose(k, {1, 0, 2}), state.kv.length, state.kv.max_capacity);
    append_kv(state.kv.values, mx::transpose(v, {1, 0, 2}), state.kv.length, state.kv.max_capacity);
    state.kv.length += count;
}

inline Folded append(const Weights& weights, const Layout& layout,
                     const attention_detail::RotaryEmbedding& rotary, State& state,
                     const Pairs& pairs) {
    const auto attn = name(layout.layer, "self_attn");
    auto fused = fuse(weights, layout, pairs);
    auto input = norm(weights, fused, layout.layer, "input_layernorm.weight");
    append_projected(weights, attn, rotary, state, weights.linear(input, name(attn, "k_proj")),
                     weights.linear(input, name(attn, "v_proj")), pairs.positions);
    return {std::move(fused), std::move(input)};
}

inline void retain(std::vector<Array>& roots, const State& state) {
    for (const auto* root : {&state.kv.keys, &state.kv.values, &state.pending}) {
        if (*root) {
            roots.push_back(**root);
        }
    }
}

inline Array attend_projected(const Weights& weights, const std::string& attn,
                              const attention_detail::RotaryEmbedding& rotary,
                              const State& state, const Array& qg, const Array& position) {
    using namespace qwen35;
    auto parts = mx::split(mx::reshape(qg, {1, query_heads, 2 * head_dim}), 2, -1);
    auto q = attention_detail::rope(qwen35::norm(weights, parts[0], name(attn, "q_norm.weight")),
                                    position, rotary);
    const int length = state.kv.length;
    auto keys = mx::slice(*state.kv.keys, {0, 0, 0}, {kv_heads, length, head_dim});
    auto values = mx::slice(*state.kv.values, {0, 0, 0}, {kv_heads, length, head_dim});
    auto attended = mx::fast::scaled_dot_product_attention(
        mx::expand_dims(mx::transpose(q, {1, 0, 2}), 0), mx::expand_dims(keys, 0),
        mx::expand_dims(values, 0), 1.0f / 16.0f, -1, "");
    attended = mx::transpose(mx::squeeze(attended, 0), {1, 0, 2});
    return mx::reshape(attended * mx::sigmoid(parts[1]), {1, query_width});
}

// Head logits for the newest folded pair. Earlier rows only contribute K/V.
inline Array draft_scores(const Weights& weights, const Layout& layout,
                          const attention_detail::RotaryEmbedding& rotary, State& state,
                          const Pairs& pairs) {
    const auto attn = name(layout.layer, "self_attn");
    auto [fused_rows, input_rows] = append(weights, layout, rotary, state, pairs);
    const int last = fused_rows.shape(0) - 1;
    auto fused = rows(fused_rows, last, last + 1);
    auto input = rows(input_rows, last, last + 1);
    auto position = mx::slice(pairs.positions, {last, 0}, {last + 1, 3});

    auto qg = weights.linear(input, name(attn, "q_proj"));
    auto gated = attend_projected(weights, attn, rotary, state, qg, position);
    auto h = fused + weights.linear(gated, name(attn, "o_proj"));

    const auto mlp = name(layout.layer, "mlp");
    auto feed = norm(weights, h, layout.layer, "post_attention_layernorm.weight");
    auto gate = weights.linear(feed, name(mlp, "gate_proj"));
    auto up = weights.linear(feed, name(mlp, "up_proj"));
    h = h + weights.linear((gate * mx::sigmoid(gate)) * up, name(mlp, "down_proj"));
    auto out = norm(weights, h, layout.root, "norm.weight");

    const std::string head(layout.head);
    const auto& weight = weights.get(head + ".weight");
    const int vocab = weight.shape(0);
    const int keep = state.options.draft_vocab > 0 ? std::min(state.options.draft_vocab, vocab) : vocab;
    if (keep == vocab) {
        return weights.linear(out, head);
    }
    if (weights.global_scale(head)) {
        return mx::slice(weights.linear(out, head), {0, 0}, {out.shape(0), keep});
    }
    // Leading rows of the shared head. BPE vocabularies put frequent tokens first.
    auto prefix = [keep](const Array& x) { return mx::slice(x, {0, 0}, {keep, x.shape(1)}); };
    if (!weights.has(head + ".scales")) {
        return mx::matmul(out, mx::transpose(prefix(weight)));
    }
    const auto params = weights.quant(head);
    auto biases = weights.biases(head);
    if (biases) biases = prefix(*biases);
    return mx::quantized_matmul(out, prefix(weight), prefix(weights.get(head + ".scales")),
                                biases, true, params.group_size, params.bits,
                                mode_name(weights.mode(head)));
}

// Fold `pairs` and return the lazy draft token (uint32 scalar).
inline Array draft(const Weights& weights, const Layout& layout,
                   const attention_detail::RotaryEmbedding& rotary, State& state,
                   const Pairs& pairs) {
    if (!state.valid) {
        throw std::logic_error("MTP head timeline is invalid");
    }
    const int count = pairs.hidden.shape(0);
    auto scores = draft_scores(weights, layout, rotary, state, pairs);
    state.stats.draft_rows += count;
    ++state.stats.drafts;
    return mx::astype(mx::argmax(mx::reshape(scores, {-1}), 0), mx::uint32);
}

struct DraftLane {
    State* state;
    Pairs pairs;
};

inline Array draft_lanes(const Weights& weights, const Layout& layout,
                         const attention_detail::RotaryEmbedding& rotary,
                         std::span<const DraftLane> lanes) {
    using namespace qwen35;
    const auto exact = [&](const Array& input, const std::string& projection) {
        return weights.linear(input, projection, true);
    };

    std::vector<Array> hidden, tokens;
    std::vector<int> offsets(lanes.size());
    std::array<int, 2> counts{};
    int total = 0;
    for (const int height : {1, 2}) {
        for (size_t n = 0; n < lanes.size(); ++n) {
            const auto& pairs = lanes[n].pairs;
            if (pairs.hidden.shape(0) != height) {
                continue;
            }
            offsets[n] = total;
            total += height;
            ++counts[height - 1];
            hidden.push_back(pairs.hidden);
            tokens.push_back(pairs.tokens);
        }
    }

    // MLX stock affine M=2 and M=1 can round differently. Batch the accepted
    // pairs with the original matrix height so the serial head KV stays exact.
    const auto project_fold = [&](const Array& all, const std::string& projection) {
        std::vector<Array> outputs;
        const auto& weight = weights.get(projection + ".weight");
        const bool quantized = weights.has(projection + ".scales");
        const bool global = weights.global_scale(projection).has_value();
        const int width = all.shape(1);
        int offset = 0;
        for (const int height : {1, 2}) {
            const int count = counts[height - 1];
            if (!count) {
                continue;
            }
            auto packed = rows(all, offset, offset + count * height);
            offset += count * height;
            if (count == 1) {
                outputs.push_back(weights.linear(packed, projection));
                continue;
            }
            if (global) {
                for (int lane = 0; lane < count; ++lane) {
                    outputs.push_back(weights.linear(rows(packed, lane * height, (lane + 1) * height), projection));
                }
                continue;
            }
            auto input = mx::reshape(packed, {count, height, width});
            auto projected = [&] {
                if (!quantized) {
                    // A gap between otherwise contiguous matrices prevents dense
                    // matmul from flattening the batch axis into the matrix rows.
                    auto gap = mx::slice(input, {0, 0, 0}, {count, 1, width});
                    auto interleaved = mx::concatenate({input, gap}, 1);
                    auto strided = mx::slice(interleaved, {0, 0, 0}, {count, height, width});
                    return mx::matmul(strided, mx::expand_dims(mx::transpose(weight), 0));
                }
                const auto params = weights.quant(projection);
                auto biases = weights.biases(projection);
                if (biases) biases = mx::expand_dims(*biases, 0);
                return mx::quantized_matmul(input, mx::expand_dims(weight, 0),
                    mx::expand_dims(weights.get(projection + ".scales"), 0), biases, true,
                    params.group_size, params.bits, mode_name(weights.mode(projection)));
            }();
            outputs.push_back(mx::reshape(projected, {count * height, projected.shape(-1)}));
        }
        return mx::concatenate(std::move(outputs), 0);
    };

    auto embedded = weights.embedding(mx::concatenate(std::move(tokens), 0),
                                      std::string(layout.embedding));
    auto e = norm(weights, embedded, layout.root, "pre_fc_norm_embedding.weight");
    auto h = norm(weights, mx::astype(mx::concatenate(std::move(hidden), 0), embedded.dtype()),
                  layout.root, "pre_fc_norm_hidden.weight");
    auto fused = project_fold(mx::concatenate({e, h}, -1), name(layout.root, "fc"));
    auto input = norm(weights, fused, layout.layer, "input_layernorm.weight");
    const auto attn = name(layout.layer, "self_attn");
    auto k = project_fold(input, name(attn, "k_proj"));
    auto v = project_fold(input, name(attn, "v_proj"));
    std::vector<Array> last_fused, last_input;
    for (size_t n = 0; n < lanes.size(); ++n) {
        const auto& lane = lanes[n];
        const int offset = offsets[n];
        auto& state = *lane.state;
        const int count = lane.pairs.hidden.shape(0);
        const int end = offset + count;
        append_projected(weights, attn, rotary, state, rows(k, offset, end),
                         rows(v, offset, end), lane.pairs.positions);
        state.stats.draft_rows += count;
        ++state.stats.drafts;

        last_fused.push_back(rows(fused, end - 1, end));
        last_input.push_back(rows(input, end - 1, end));
    }

    auto qg = exact(mx::concatenate(std::move(last_input), 0), name(attn, "q_proj"));
    std::vector<Array> attended;
    for (int n = 0; n < static_cast<int>(lanes.size()); ++n) {
        const auto& [state, pairs] = lanes[n];
        const int last = pairs.positions.shape(0) - 1;
        auto position = mx::slice(pairs.positions, {last, 0}, {last + 1, 3});
        attended.push_back(attend_projected(weights, attn, rotary, *state, rows(qg, n, n + 1),
                                            position));
    }

    h = mx::concatenate(std::move(last_fused), 0) +
        exact(mx::concatenate(std::move(attended), 0), name(attn, "o_proj"));
    const auto mlp = name(layout.layer, "mlp");
    auto feed = norm(weights, h, layout.layer, "post_attention_layernorm.weight");
    auto gate = exact(feed, name(mlp, "gate_proj"));
    auto up = exact(feed, name(mlp, "up_proj"));
    h = h + exact((gate * mx::sigmoid(gate)) * up, name(mlp, "down_proj"));
    auto out = norm(weights, h, layout.root, "norm.weight");

    const auto head = std::string(layout.head);
    const int vocab = weights.get(head + ".weight").shape(0);
    const auto keep = [vocab](const DraftLane& lane) {
        const int limit = lane.state->options.draft_vocab;
        return limit > 0 ? std::min(limit, vocab) : vocab;
    };
    int largest = 0;
    for (const auto& lane : lanes) {
        largest = std::max(largest, keep(lane));
    }
    auto scores = [&] {
        if (largest == vocab) {
            return exact(out, head);
        }
        if (weights.global_scale(head)) {
            return mx::slice(exact(out, head), {0, 0}, {out.shape(0), largest});
        }
        const auto prefix = [largest](const Array& weight) { return rows(weight, 0, largest); };
        auto weight = prefix(weights.get(head + ".weight"));
        auto x = mx::expand_dims(out, 1);
        if (!weights.has(head + ".scales")) {
            return mx::squeeze(mx::matmul(x, mx::expand_dims(mx::transpose(weight), 0)), 1);
        }
        auto scales = prefix(weights.get(head + ".scales"));
        auto biases = weights.biases(head);
        if (biases) biases = prefix(*biases);
        const auto params = weights.quant(head);
        if (biases && row_exact_qmv::enabled()) {
            if (auto shared = row_exact_qmv::project(out, weight, scales, *biases,
                                                     params.group_size, params.bits)) {
                return *shared;
            }
        }
        if (biases) biases = mx::expand_dims(*biases, 0);
        return mx::squeeze(mx::quantized_matmul(x, mx::expand_dims(weight, 0),
            mx::expand_dims(scales, 0), biases, true,
            params.group_size, params.bits, mode_name(weights.mode(head))), 1);
    }();
    std::vector<Array> proposals;
    for (int n = 0; n < static_cast<int>(lanes.size()); ++n) {
        auto prefix = mx::slice(scores, {n, 0}, {n + 1, keep(lanes[n])});
        proposals.push_back(mx::argmax(prefix, -1));
    }
    return mx::astype(mx::concatenate(std::move(proposals), 0), mx::uint32);
}

inline Array position_rows(int32_t first, int count) {
    auto column = mx::reshape(mx::arange(first, first + count, 1, mx::int32), {count, 1});
    return mx::broadcast_to(column, {count, 3});
}

// Fold the committed rows of a plain trunk forward (prefill chunk or single
// decode). `hidden` holds the head-input variant for all `count` rows.
inline void observe(const Weights& weights, const Layout& layout,
                    const attention_detail::RotaryEmbedding& rotary, State& state,
                    const Array& hidden, const Array& tokens, const Array& positions,
                    int32_t last_position) {
    if (!state.valid) {
        return;
    }
    const int count = hidden.shape(0);
    std::optional<Pairs> pairs;
    if (state.pending && !state.consumed) {
        const int32_t first[] = {state.pending_position, state.pending_position,
                                 state.pending_position};
        auto head_rows = count > 1
            ? mx::concatenate({*state.pending, rows(hidden, 0, count - 1)}, 0) : *state.pending;
        auto head_positions = count > 1
            ? mx::concatenate({Array(first, {1, 3}, mx::int32),
                               mx::slice(positions, {0, 0}, {count - 1, 3})}, 0)
            : Array(first, {1, 3}, mx::int32);
        pairs.emplace(Pairs{std::move(head_rows), tokens, std::move(head_positions)});
    } else if (count > 1) {
        pairs.emplace(Pairs{rows(hidden, 0, count - 1), mx::slice(tokens, {1}, {count}),
                            mx::slice(positions, {0, 0}, {count - 1, 3})});
    }
    if (pairs) {
        append(weights, layout, rotary, state, *pairs);
        state.stats.folded_rows += pairs->hidden.shape(0);
    }
    state.pending = own_row(hidden, count - 1);
    state.pending_position = last_position;
    state.consumed = false;
    std::vector<Array> roots;
    retain(roots, state);
    mx::async_eval(std::move(roots));
}

// Load-time repair: legacy conversions left some head
// norms without the +1 shift of the MLX gamma convention. A stored head norm
// that sits more than 0.4 below the mean of its trunk counterparts gets +1.
inline int repair_head_norms(Weights& weights, const Layout& layout, size_t layers) {
    struct Group {
        std::string head;
        std::string trunk_suffix;
    };
    const std::vector<Group> groups{
        {name(layout.layer, "self_attn.q_norm.weight"), ".self_attn.q_norm.weight"},
        {name(layout.layer, "self_attn.k_norm.weight"), ".self_attn.k_norm.weight"},
        {name(layout.layer, "post_attention_layernorm.weight"), ".post_attention_layernorm.weight"},
        {name(layout.root, "norm.weight"), ""},
    };
    const auto mean = [](const Array& x) {
        return mx::mean(mx::astype(x, mx::float32)).item<float>();
    };
    int repaired = 0;
    for (const auto& group : groups) {
        if (!weights.has(group.head)) {
            continue;
        }
        double sum = 0;
        int count = 0;
        if (group.trunk_suffix.empty()) {
            sum = mean(weights.get(qwen35::norm_name));
            count = 1;
        } else {
            for (size_t i = 0; i < layers; ++i) {
                const auto trunk = "language_model.model.layers." + std::to_string(i) +
                                   group.trunk_suffix;
                if (weights.has(trunk)) {
                    sum += mean(weights.get(trunk));
                    ++count;
                }
            }
        }
        if (count == 0) {
            continue;
        }
        auto& head = weights.tensors.at(group.head);
        if (sum / count - mean(head) > 0.4) {
            head = mx::astype(mx::astype(head, mx::float32) + 1.0f, head.dtype());
            mx::eval(head);
            ++repaired;
        }
    }
    return repaired;
}

} // namespace vf::qwen27_mtp
