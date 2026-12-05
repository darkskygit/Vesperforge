#pragma once

// Native lossless MTP for Flash-Next (`mtp.*`, oMLX qwen4_exp Lightning MTP).
//
// The checkpoint ships one QSA decoder layer with its own 4-stream hyper connections,
// a MoE MLP and its own final mixer. oMLX (`qwen4_exp/language.py` Qwen4ExpMTPModule):
//
//   e     = fc_embedding(rms(embed(token[t + 1]), pre_fc_norm_embedding))        [2560]
//   h     = fc_hidden(rms(hidden[t], pre_fc_norm_hidden) as 4 x 2560)            [4, 2560]
//   x     = (h + e) as [10240]                                                    4 streams
//   x     = layers.0(x)                    // attn HC + QSA, mlp HC + MoE, own K/V and index
//   draft = argmax(lm_head(hyper_connection_mixer(x)))                           shared head
//
// `hidden[t]` is the trunk's residual stream after all 48 layers and before the final
// mixer. The head position is its own cache offset (oMLX `cache[0].offset`).
//
// Only the trunk emits tokens, so the head arithmetic never changes the output.
// Every committed trunk row folds one (hidden[t], token[t + 1]) pair. Prompt and plain
// decode pairs fold K/V and index keys only: the layer's attention cache depends on
// nothing but `fuse`, the attention hyper connection (norm + mix), `k_proj`, `v_proj`,
// the key part of `index_qk_proj`, `k_norm`, `k_layernorm` and RoPE. The sparse
// attention, MoE and readout of those rows are never built (~1.2% of a trunk row).
//
// Verification and rollback use the session transaction rules
// (`session_transaction.hpp`): K/V and index banks are addressed by integer length and
// never held by a second handle, so every append stays an in-place slice_update.

#include "attention.hpp"
#include "flash_batch_qk_prep.hpp"
#include "flash_batch_qsa.hpp"
#include "flash_decode_moe.hpp"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace vf::flash_mtp {

// Flash-Next 80B widths. Qwen4-35B-A3B ships the same head (`mtp.*`) at hidden 2048,
// 16 query heads, 256 experts and top-8: every width below is read from the tensors.
inline constexpr int hidden = 2560;
inline constexpr int streams = 4;
inline constexpr int width = hidden * streams;

// Tensor names of the head, resolved once from the loaded checkpoint.
struct Layout {
    std::string root;   // e.g. "mtp"
    std::string layer;  // root + ".layers.0"
    std::string mixer;  // root + ".hyper_connection_mixer"
    int top_k = 10;     // `mtp_num_experts_per_tok`, else the trunk's top-k.

    std::string attn() const { return layer + ".self_attn"; }
};

// oMLX accepts these spellings of the head root and normalizes them to "mtp.".
inline constexpr std::array<std::string_view, 4> roots{
    "mtp", "language_model.mtp", "model.mtp", "model.language_model.mtp"};

inline bool head_tensor(std::string_view name) {
    for (const auto root : roots) {
        if (name.size() > root.size() && name.starts_with(root) && name[root.size()] == '.') {
            return true;
        }
    }
    return false;
}

inline std::optional<Layout> resolve(const Weights& weights, int top_k) {
    for (const auto root : roots) {
        std::string prefix(root);
        if (weights.has(prefix + ".fc_embedding.weight")) {
            return Layout{prefix, prefix + ".layers.0", prefix + ".hyper_connection_mixer", top_k};
        }
    }
    return std::nullopt;
}

struct Stats {
    uint64_t drafts = 0;        // Head calls that proposed a token.
    uint64_t verify_steps = 0;  // Two-row trunk verifications.
    uint64_t accepted = 0;      // Verifications whose draft matched the trunk.
    uint64_t committed = 0;     // Trunk tokens committed by verifications.
    uint64_t folded_rows = 0;   // Cache-only pairs (prompt, plain decode, verify history).
    uint64_t draft_rows = 0;    // Pairs folded through the full head layer.
};

// Process totals for run summaries (sessions keep their own Stats).
inline thread_local Stats totals;
inline thread_local uint64_t checked_steps = 0;

struct State {
    AttentionCache attention;            // Head K/V, index bank (QSA layer, no GDN or PLE).
    flash_decode_moe::State decode_moe;  // Fused expert bindings of the head MLP.
    std::optional<Array> pending;        // [1, 4 x hidden] residual streams of the newest trunk row.
    int32_t pending_position = 0;        // Trunk position of `pending`.
    bool consumed = false;               // `pending` is already folded with its successor.
    bool valid = true;                   // False once the trunk advanced outside the timeline.
    Stats stats;

    explicit State(int context_len) { attention.max_capacity = context_len; }

    // Head position of the next folded pair.
    int offset() const { return attention.kv_length; }

    void invalidate() {
        valid = false;
        pending.reset();
    }
};

inline Array position_rows(int first, int count) {
    auto column = mx::reshape(mx::arange(first, first + count, 1, mx::int32), {count, 1});
    return mx::broadcast_to(column, {count, 3});
}

inline Array rows(const Array& x, int first, int end) {
    return mx::slice(x, {first, 0}, {end, x.shape(1)});
}

// Keep one row in its own buffer so a long prefill chunk can be freed.
inline Array own_row(const Array& x, int row) {
    return mx::gather(x, Array(row), 0, {1, x.shape(1)});
}

// fc_embedding(norm(embed)) broadcast over the streams + fc_hidden(norm(hidden)) per stream.
inline Array fuse(const Weights& weights, const Layout& layout, const std::string& embedding_name,
                  const Array& hidden_rows, const Array& tokens) {
    using attention_detail::centered_norm;
    const int count = hidden_rows.shape(0);
    const int hidden = hidden_rows.shape(1) / streams;
    const int width = hidden_rows.shape(1);
    auto embedded = weights.embedding(tokens, embedding_name);
    auto e = weights.linear(
        centered_norm(embedded, weights.get(layout.root + ".pre_fc_norm_embedding.weight")),
        layout.root + ".fc_embedding");
    auto h = centered_norm(mx::astype(hidden_rows, embedded.dtype()),
                           weights.get(layout.root + ".pre_fc_norm_hidden.weight"));
    auto projected = weights.linear(mx::reshape(h, {count * streams, hidden}),
                                    layout.root + ".fc_hidden");
    auto fused = mx::reshape(projected, {count, streams, hidden}) + mx::expand_dims(e, 1);
    return mx::reshape(fused, {count, width});
}

// Attention-cache inputs of folded rows, projected once for every view of a step.
struct CacheInputs {
    Array k;      // [rows, 512]
    Array v;      // [rows, 512]
    Array index;  // [rows, 640]
};

inline CacheInputs cache_inputs(const Weights& weights, const Layout& layout, const Array& mixed) {
    const auto attn = layout.attn();
    return {weights.linear(mixed, attn + ".k_proj"), weights.linear(mixed, attn + ".v_proj"),
            weights.linear(mixed, attn + ".indexer.index_qk_proj")};
}

// Append rows [offset, offset + count) of `inputs` to the head cache at its own
// positions. Same K/V and index-bank arithmetic as `full_attention_state`, without
// the queries, the sparse attention and everything after it.
inline void append_cache(const Weights& weights, const Layout& layout,
                         const attention_detail::RotaryEmbedding& rotary, State& state,
                         const CacheInputs& inputs, int offset, int count) {
    using namespace attention_detail;
    const auto attn = layout.attn();
    auto& cache = state.attention;
    const int past = cache.kv_length;
    auto segment = [offset, count](const Array& x) {
        return mx::slice(x, {offset, 0}, {offset + count, x.shape(1)});
    };
    const auto positions = position_rows(past, count);
    auto k = mx::reshape(segment(inputs.k), {count, kv_heads, full_head_dim});
    k = mx::transpose(rope(centered_norm(k, weights.get(attn + ".k_norm.weight")), positions, rotary),
                      {1, 0, 2});
    auto v = mx::transpose(mx::reshape(segment(inputs.v), {count, kv_heads, full_head_dim}), {1, 0, 2});
    const bool reuse = flash_kv_reuse_enabled() && can_reuse_kv(cache, k, v);
    append_kv(cache.keys, k, past, reuse, cache.max_capacity);
    append_kv(cache.values, v, past, reuse, cache.max_capacity);
    auto index = mx::reshape(segment(inputs.index), {count, index_heads + 1, index_head_dim});
    auto raw = mx::squeeze(mx::slice(index, {0, index_heads, 0}, {count, index_heads + 1, index_head_dim}), 1);
    append_index_keys(weights, attn + ".indexer", raw, positions, cache, rotary,
                      qsa_singleton::bank_enabled());
    cache.kv_length = past + count;
    state.stats.folded_rows += count;
    totals.folded_rows += count;
}

inline void retain(std::vector<Array>& roots, const State& state) {
    const auto& a = state.attention;
    for (const auto* root : {&a.keys, &a.values, &a.index_keys, &a.index_tail,
                             &a.index_tail_positions, &a.index_keys_f32, &state.pending}) {
        if (*root) {
            roots.push_back(**root);
        }
    }
}

// One-token query preparation exactly as `full_attention_state` builds it for a
// decode row at K/V length `past`: q [1, 24 or 16, 256], k [2, 1, 256], index q [1, 4, 128]
// (index q only when the row reads the sparse path).
struct RowQueries {
    Array q, k;
    std::optional<Array> index_q;
};

inline RowQueries row_queries(const Weights& weights, const std::string& prefix, const Array& q_proj,
                              const Array& k_proj, const Array& index_proj, const Array& position,
                              AttentionCache& cache, const attention_detail::RotaryEmbedding& rotary,
                              int past) {
    using namespace attention_detail;
    const auto index_prefix = prefix + ".indexer";
    if (past + 1 >= (block_budget + 1) * block_size && flash_qk_prep::enabled()) {
        if (auto prep = flash_qk_prep::run(q_proj, k_proj, index_proj, position, rotary.axes,
                                           rotary.inv_freq, rotary.yarn, rotary.attention_scale,
                                           weights.get(prefix + ".q_norm.weight"),
                                           weights.get(prefix + ".k_norm.weight"),
                                           weights.get(index_prefix + ".q_layernorm.weight"),
                                           cache.qk_scales)) {
            return {(*prep)[0], (*prep)[1], (*prep)[2]};
        }
    }
    auto q = mx::slice(q_proj, {0, 0, 0}, {1, q_proj.shape(1), full_head_dim});
    q = rope(centered_norm(q, weights.get(prefix + ".q_norm.weight")), position, rotary);
    auto k = mx::transpose(rope(centered_norm(k_proj, weights.get(prefix + ".k_norm.weight")),
                                position, rotary), {1, 0, 2});
    std::optional<Array> index_q;
    if (past + 1 > (block_budget + 1) * block_size - 1) {
        index_q = rope(centered_norm(mx::slice(index_proj, {0, 0, 0}, {1, index_heads, index_head_dim}),
                                     weights.get(index_prefix + ".q_layernorm.weight")),
                       position, rotary);
    }
    return {std::move(q), std::move(k), std::move(index_q)};
}

// Verify two consecutive rows of one sequence (positions p, p + 1) in one QSA layer.
// Row r reproduces the one-token decode of `full_attention_state` at K/V length
// past + r: the same query preparation, the same dense or sparse route and the same
// index rows (blocks complete at its own end). Both K/V rows land with one in-place
// slice_update; the index bank takes at most one block. `after_first` sees the cache
// exactly as one decode of row 0 leaves it, so a savepoint captured there restores a
// rejected row 1 in O(1).
// The cache updates and query preparation of one verify pair, before its attention.
struct PairStage {
    AttentionCache updated;
    std::array<std::optional<RowQueries>, 2> prepared;
    Array k, v, gate;
    int past = 0;
    int q_heads = 0;
    int first_blocks = 0;
    std::optional<Array> score_bank;
};

inline constexpr int pair_dense_limit = (attention_detail::block_budget + 1) * attention_detail::block_size - 1;

// Stage of `full_attention_pair`: takes the cache (returned with `pair_finish` /
// `pair_gate`), prepares both rows' queries, appends both K/V rows and the index rows,
// and calls `after_first` with the cache exactly as one decode of row 0 leaves it.
template<class AfterFirst>
PairStage pair_stage(const Weights& weights, const std::string& prefix,
                     const attention_detail::FullInputs& input, const Array& positions,
                     AttentionCache& cache, const attention_detail::RotaryEmbedding& rotary,
                     bool reuse_kv, AfterFirst&& after_first) {
    using namespace attention_detail;
    constexpr int rows = 2;
    if (input.q.shape(0) != rows || positions.shape() != mx::Shape{rows, 3}) {
        throw std::invalid_argument("paired attention needs two query rows");
    }
    const int past = cache.kv_length;
    const int q_heads = query_heads_of(input.q);
    auto updated = std::move(cache);

    auto q_proj = mx::reshape(input.q, {rows, q_heads, 2 * full_head_dim});
    auto gate = mx::slice(q_proj, {0, 0, full_head_dim}, {rows, q_heads, 2 * full_head_dim});
    auto k_proj = mx::reshape(input.k, {rows, kv_heads, full_head_dim});
    auto index_proj = mx::reshape(input.index, {rows, index_heads + 1, index_head_dim});
    const auto row3 = [](const Array& x, int r) {
        return mx::slice(x, {r, 0, 0}, {r + 1, x.shape(1), x.shape(2)});
    };
    const auto position = [&](int r) { return mx::slice(positions, {r, 0}, {r + 1, 3}); };

    std::array<std::optional<RowQueries>, rows> prepared;
    const bool paired_prep = past + 1 >= pair_dense_limit + 1 && flash_qk_prep::enabled() &&
                             flash_batch_qk_prep::enabled();
    if (paired_prep) {
        // The paired kernel matches the per-row preparation bit for bit.
        if (auto prep = flash_batch_qk_prep::run(
                q_proj, k_proj, index_proj, positions, rotary.axes, rotary.inv_freq, rotary.yarn,
                rotary.attention_scale, weights.get(prefix + ".q_norm.weight"),
                weights.get(prefix + ".k_norm.weight"),
                weights.get(prefix + ".indexer.q_layernorm.weight"), updated.qk_scales)) {
            for (int r = 0; r < rows; ++r) {
                prepared[r] = RowQueries{row3((*prep)[0], r), mx::transpose(row3((*prep)[1], r), {1, 0, 2}),
                                         row3((*prep)[2], r)};
            }
        }
    }
    for (int r = 0; r < rows; ++r) {
        if (!prepared[r]) {
            prepared[r] = row_queries(weights, prefix, row3(q_proj, r), row3(k_proj, r),
                                      row3(index_proj, r), position(r), updated, rotary, past + r);
        }
    }

    auto k = mx::concatenate({prepared[0]->k, prepared[1]->k}, 1);
    auto v = mx::transpose(mx::reshape(input.v, {rows, kv_heads, full_head_dim}), {1, 0, 2});
    const bool reuse = reuse_kv && can_reuse_kv(updated, k, v);
    if (reuse) {
        ++flash_kv_reuse_calls;
    }
    k = append_kv(updated.keys, k, past, reuse, updated.max_capacity);
    v = append_kv(updated.values, v, past, reuse, updated.max_capacity);

    const auto raw = mx::squeeze(mx::slice(index_proj, {0, index_heads, 0},
                                           {rows, index_heads + 1, index_head_dim}), 1);
    const auto raw_row = [&](int r) { return mx::slice(raw, {r, 0}, {r + 1, index_head_dim}); };
    const bool bank = qsa_singleton::bank_enabled();
    append_index_keys(weights, prefix + ".indexer", raw_row(0), position(0), updated, rotary, bank);
    const int first_blocks = index_prefix(updated).shape(0);
    updated.kv_length = past + 1;
    after_first(static_cast<const AttentionCache&>(updated));
    append_index_keys(weights, prefix + ".indexer", raw_row(1), position(1), updated, rotary, bank);
    updated.kv_length = past + rows;
    return PairStage{std::move(updated), std::move(prepared), std::move(k), std::move(v), std::move(gate),
                     past, q_heads, first_blocks, std::nullopt};
}

// Gated pair output [2, heads * 256]; returns the cache to `cache`.
inline Array pair_gate(PairStage& stage, AttentionCache& cache, const Array& out0, const Array& out1) {
    cache = std::move(stage.updated);
    auto out = mx::concatenate({out0, out1}, 0);
    return mx::reshape(out * mx::sigmoid(stage.gate), {2, stage.q_heads * attention_detail::full_head_dim});
}

// Attention of one staged pair: the pair selector when both rows are sparse, else each
// row's own dense or sparse decode route.
inline Array pair_finish(PairStage& stage, AttentionCache& cache) {
    using namespace attention_detail;
    constexpr float scale = 1.0f / 16.0f;
    constexpr int rows = 2;
    const int past = stage.past;
    auto& updated = stage.updated;
    const auto& k = stage.k;
    const auto& v = stage.v;
    auto& score_bank = stage.score_bank;
    std::array<Array, rows> outputs{Array(0.0f), Array(0.0f)};
    std::array<bool, rows> done{false, false};
    if (past + 1 > pair_dense_limit && qsa_singleton::selector_enabled()) {
        // Both rows sparse: score both queries in one pass over the FP32 index bank and
        // select both rows in one dispatch (row 0 reads its own block prefix).
        if (!score_bank) {
            score_bank = index_score_keys(updated);
        }
        const int last_blocks = score_bank->shape(0);
        auto queries = mx::concatenate({*stage.prepared[0]->index_q, *stage.prepared[1]->index_q}, 0);
        if (auto selected = qsa_singleton::pair_tokens(queries, *score_bank, {stage.first_blocks, last_blocks},
                                                       {past + 1, past + 2})) {
            for (int r = 0; r < rows; ++r) {
                outputs[r] = selected_attention(stage.prepared[r]->q, kv_prefix(k, past + r + 1),
                                                kv_prefix(v, past + r + 1), (*selected)[r]);
                done[r] = true;
            }
        }
    }
    for (int r = 0; r < rows; ++r) {
        if (done[r]) {
            continue;
        }
        const int end = past + r + 1;
        const auto& row = *stage.prepared[r];
        auto keys = kv_prefix(k, end);
        auto values = kv_prefix(v, end);
        if (end <= pair_dense_limit) {
            qsa_native::counts.dense_rows += 1;
            auto out = mx::fast::scaled_dot_product_attention(
                mx::expand_dims(mx::transpose(row.q, {1, 0, 2}), 0), mx::expand_dims(keys, 0),
                mx::expand_dims(values, 0), scale, -1, "");
            outputs[r] = mx::transpose(mx::squeeze(out, 0), {1, 0, 2});
            continue;
        }
        if (!score_bank) {
            // One mirror update covers both rows; row 0 reads its own block prefix.
            score_bank = index_score_keys(updated);
        }
        const int blocks = r == 0 ? stage.first_blocks : score_bank->shape(0);
        const auto index_keys = blocks == score_bank->shape(0)
            ? *score_bank : mx::slice(*score_bank, {0, 0}, {blocks, index_head_dim});
        auto singleton = qsa_singleton::selector_enabled()
            ? singleton_sparse(row.q, keys, values, *row.index_q, index_keys, end, 0)
            : std::nullopt;
        if (singleton) {
            outputs[r] = std::move(*singleton);
        } else {
            qsa_native::counts.portable_sparse_rows += 1;
            outputs[r] = sparse_rows(row.q, keys, values, *row.index_q, index_keys, end - 1, true, 0);
        }
    }
    return pair_gate(stage, cache, outputs[0], outputs[1]);
}

// Verify two consecutive rows of one sequence (positions p, p + 1) in one QSA layer.
// Row r reproduces the one-token decode of `full_attention_state` at K/V length
// past + r: the same query preparation, the same dense or sparse route and the same
// index rows (blocks complete at its own end). Both K/V rows land with one in-place
// slice_update; the index bank takes at most one block. `after_first` sees the cache
// exactly as one decode of row 0 leaves it, so a savepoint captured there restores a
// rejected row 1 in O(1).
template<class AfterFirst>
Array full_attention_pair(const Weights& weights, const std::string& prefix,
                          const attention_detail::FullInputs& input, const Array& positions,
                          AttentionCache& cache, const attention_detail::RotaryEmbedding& rotary,
                          bool reuse_kv, AfterFirst&& after_first) {
    auto stage = pair_stage(weights, prefix, input, positions, cache, rotary, reuse_kv,
                            std::forward<AfterFirst>(after_first));
    return pair_finish(stage, cache);
}

inline thread_local std::array<uint64_t, 5> pair_lane_layers{};

// W verify pairs (2W rows, lane n at rows 2n, 2n + 1) in one QSA layer: every lane stages
// exactly as `full_attention_pair`, then one 2W-row selector and one 2W-row indexed
// attention serve all lanes (each row bit-identical to its one-lane pair route). Returns
// [2W, heads * 256], or nullopt before touching any cache when a lane is not sparse in
// both rows. A lane the batched kernels decline finishes on its own pair route.
template<class AfterFirst>
std::optional<Array> full_attention_pair_lanes(const Weights& weights, const std::string& prefix,
                                               const attention_detail::FullInputs& input,
                                               const Array& positions, std::span<AttentionCache* const> caches,
                                               const attention_detail::RotaryEmbedding& rotary, bool reuse_kv,
                                               AfterFirst&& after_first) {
    using namespace attention_detail;
    const int width = static_cast<int>(caches.size());
    if (!flash_batch_qsa::enabled() || !qsa_singleton::selector_enabled() || !qsa_singleton::pair_enabled() ||
        width < 2 || width > flash_batch_qsa::max_lanes || input.q.shape(0) != 2 * width) {
        return std::nullopt;
    }
    for (const auto* cache : caches) {
        if (cache->kv_length + 1 <= pair_dense_limit) {
            return std::nullopt;
        }
    }
    std::vector<PairStage> stages;
    stages.reserve(width);
    for (int n = 0; n < width; ++n) {
        stages.push_back(pair_stage(weights, prefix, input.segment(2 * n, 2),
                                    mx::slice(positions, {2 * n, 0}, {2 * n + 2, 3}), *caches[n], rotary,
                                    reuse_kv, [&](const AttentionCache& cache) { after_first(n, cache); }));
    }
    std::vector<Array> index_queries, banks;
    std::vector<int> blocks, key_tokens;
    for (auto& stage : stages) {
        stage.score_bank = index_score_keys(stage.updated);
        index_queries.push_back(mx::concatenate({*stage.prepared[0]->index_q, *stage.prepared[1]->index_q}, 0));
        banks.push_back(*stage.score_bank);
        blocks.insert(blocks.end(), {stage.first_blocks, stage.score_bank->shape(0)});
        key_tokens.insert(key_tokens.end(), {stage.past + 1, stage.past + 2});
    }
    auto selected = flash_batch_qsa::pair_tokens(mx::concatenate(index_queries, 0), banks, blocks, key_tokens);
    if (!selected && qsa_singleton::pair_scores_qualified()) {
        std::vector<Array> scores;
        for (int n = 0; n < width; ++n) {
            scores.push_back(qsa_singleton::pair_head_scores(index_queries[n], banks[n]));
        }
        selected = flash_batch_qsa::pair_tokens(scores, blocks, key_tokens);
    }
    std::vector<Array> outputs;
    if (!selected) {
        for (int n = 0; n < width; ++n) {
            outputs.push_back(pair_finish(stages[n], *caches[n]));
        }
        return mx::concatenate(std::move(outputs), 0);
    }
    std::vector<Array> queries, keys, values, row_keys, row_values;
    for (auto& stage : stages) {
        keys.push_back(stage.k);
        values.push_back(stage.v);
        for (int r = 0; r < 2; ++r) {
            queries.push_back(stage.prepared[r]->q);
            row_keys.push_back(kv_prefix(stage.k, stage.past + r + 1));
            row_values.push_back(kv_prefix(stage.v, stage.past + r + 1));
        }
    }
    auto rows = flash_batch_qsa::attention(queries, keys, values, *selected, 2,
                                           selected->packed ? &*selected->packed : nullptr);
    if (rows) {
        qsa_singleton::selected_rows += 2 * width;
    } else {
        rows.emplace();
        for (int r = 0; r < 2 * width; ++r) {
            rows->push_back(selected_attention(queries[r], row_keys[r], row_values[r], (*selected)[r]));
        }
    }
    for (int n = 0; n < width; ++n) {
        outputs.push_back(pair_gate(stages[n], *caches[n], (*rows)[2 * n], (*rows)[2 * n + 1]));
    }
    ++pair_lane_layers[width];
    return mx::concatenate(std::move(outputs), 0);
}

}  // namespace vf::flash_mtp
