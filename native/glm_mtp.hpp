#pragma once

#include "glm_batch.hpp"
#include "session_transaction.hpp"
#include "text_readout.hpp"

namespace vf::glm_mtp {

inline constexpr int layer = glm53::layers;
inline constexpr uint32_t no_draft = std::numeric_limits<uint32_t>::max();
inline const std::string prefix = glm53::layer_name(layer) + ".";
inline const std::string attention = prefix + "self_attn.";

struct Parameters {
    std::optional<Array> absorb_key, absorb_value;
};

struct Stats {
    uint64_t drafts = 0;
    uint64_t verify_steps = 0;
    uint64_t accepted = 0;
    uint64_t committed = 0;
    uint64_t folded_rows = 0;
    uint64_t draft_rows = 0;
};

struct State {
    explicit State(int context) : cache(context) {}

    glm53::Cache cache;
    std::optional<Array> pending;
    std::optional<uint32_t> drafted_input;
    Stats stats;
    bool valid = true;
};

struct Mark {
    transaction::GlmMark cache;
    std::optional<Array> pending;
    std::optional<uint32_t> drafted_input;
    Stats stats;
    bool valid;
};

inline Mark capture(const State& state) {
    return {transaction::capture(state.cache), state.pending, state.drafted_input,
            state.stats, state.valid};
}

inline void restore(State& state, const Mark& mark) {
    transaction::restore(state.cache, mark.cache);
    state.pending = mark.pending;
    state.drafted_input = mark.drafted_input;
    state.stats = mark.stats;
    state.valid = mark.valid;
}

inline void prepare(Weights& w, Parameters& params) {
    // GLM VLM stores NextN under the canonical prefix. Also accept the two
    // NextN-only aliases oMLX recognizes, including their quant overrides.
    const auto canonicalize = [&](auto& entries, std::string_view alias) {
        std::vector<std::string> names;
        for (const auto& [name, value] : entries) {
            if (name.starts_with(alias)) {
                names.push_back(name);
            }
        }
        for (const auto& name : names) {
            auto node = entries.extract(name);
            node.key() = prefix + name.substr(alias.size());
            if (!entries.insert(std::move(node)).inserted) {
                throw std::runtime_error("duplicate GLM NextN tensor or quantization " + name);
            }
        }
    };
    for (const auto* alias : {"model.layers.45.", "language_model.model.layers.45."}) {
        canonicalize(w.tensors, alias);
        canonicalize(w.overrides, alias);
    }
    for (const auto* name : {"enorm.weight", "hnorm.weight", "input_layernorm.weight",
                             "post_attention_layernorm.weight", "shared_head.norm.weight"}) {
        if (w.get(prefix + name).shape() != mx::Shape{glm53::hidden}) {
            throw std::runtime_error(std::string("invalid GLM NextN norm ") + name);
        }
    }
    const auto& fused = w.get(prefix + "eh_proj.weight");
    const auto fusion = prefix + "eh_proj";
    const int features = w.has(fusion + ".scales")
        ? w.get(fusion + ".scales").shape(-1) * w.quant(fusion).group_size : fused.shape(-1);
    if (fused.ndim() != 2 || fused.shape(0) != glm53::hidden || features != 2 * glm53::hidden) {
        throw std::runtime_error("invalid GLM NextN eh_proj");
    }
    glm53::prepare_mla_weights(w, params.absorb_key, params.absorb_value, attention);
    glm53::stack_experts(w, layer);
    if (!host_verify_readout() && mx::default_device() == mx::Device::gpu) {
        mx::eval(verify_readout(mx::zeros({2, glm53::vocabulary}, mx::bfloat16)));
    }
}

inline Array norm(const Weights& w, const Array& x, const char* name) {
    return mx::fast::rms_norm(x, w.get(prefix + name + ".weight"), glm53::eps);
}

inline Array fuse(const Weights& w, const Array& hidden, const Array& next_embedding) {
    return w.linear(mx::concatenate({norm(w, next_embedding, "enorm"),
                                    norm(w, hidden, "hnorm")}, 1), prefix + "eh_proj");
}

inline void evaluate(glm53::Cache& cache, std::vector<Array> roots = {}) {
    glm53::retain_cache(cache, roots, nullptr);
    mx::eval(std::move(roots));
}

inline void prime(const Weights& w, State& state, const Array& hidden, const Array& next_embedding) {
    const auto local = norm(w, fuse(w, hidden, next_embedding), "input_layernorm");
    const auto indexer = attention + "indexer";
    auto latent = mx::fast::rms_norm(w.linear(local, attention + "kv_a_proj_with_mqa"),
                                   w.get(attention + "kv_a_layernorm.weight"), glm53::eps);
    state.cache.latent.append(latent);
    glm53::append_pools(w, indexer, w.linear(local, indexer + ".wk"),
        mx::matmul(local, mx::transpose(w.get(indexer + ".index_kpool_compress_gate"))),
        state.cache);
    state.stats.folded_rows += hidden.shape(0);
}

// raw[i] pairs with embedding[i+1]. The first embedding finishes the preceding
// chunk's pending row (unless draft already appended it).
inline void observe(const Weights& w, State& state, const Array& raw, const Array& embedding,
                    uint32_t first_token) {
    if (!state.valid) {
        return;
    }
    const int rows = raw.shape(0);
    if (rows < 1 || raw.shape() != embedding.shape() || raw.shape() != mx::Shape{rows, glm53::hidden}) {
        throw std::invalid_argument("GLM NextN observation needs aligned trunk and embedding rows");
    }
    if (state.drafted_input && *state.drafted_input != first_token) {
        // The caller left the speculative timeline after drafting another input.
        state.valid = false;
        state.pending.reset();
        state.drafted_input.reset();
        return;
    }
    const auto before = capture(state);
    try {
        const bool pair_pending = state.pending && !state.drafted_input;
        if (rows > 1) {
            auto hidden = glm53::row_slice(raw, 0, rows - 1);
            if (pair_pending) {
                prime(w, state, mx::concatenate({*state.pending, hidden}, 0), embedding);
            } else {
                prime(w, state, hidden, glm53::row_slice(embedding, 1, rows));
            }
        } else if (pair_pending) {
            prime(w, state, *state.pending, embedding);
        }
        auto pending = mx::copy(glm53::row_slice(raw, rows - 1, rows));
        evaluate(state.cache, {pending});
        state.pending = std::move(pending);
        state.drafted_input.reset();
    } catch (...) {
        restore(state, before);
        throw;
    }
}

inline uint32_t draft(const Weights& w, Parameters& params, State& state, uint32_t token,
                      const Array& embedding, const glm_schedule::Decode& schedule) {
    if (!state.valid || !state.pending || state.drafted_input || token >= glm53::vocabulary ||
        embedding.shape() != mx::Shape{1, glm53::hidden}) {
        throw std::logic_error("GLM NextN draft needs one undrafted trunk row");
    }
    const auto before = capture(state);
    try {
        auto x = fuse(w, *state.pending, embedding);
        auto branch = norm(w, x, "input_layernorm");
        x = x + glm53::mla_with_weights(w, params.absorb_key, params.absorb_value, false,
            attention, branch, state.cache, schedule.defer_sparse(), 1, false, true);
        x = x + glm53::moe(w, prefix + "mlp", norm(w, x, "post_attention_layernorm"),
                          layer, false, state.cache.decode_moe, &schedule);
        auto pick = mx::argmax(w.linear(norm(w, x, "shared_head.norm"), "lm_head"), 1);
        evaluate(state.cache, {pick});
        const auto result = pick.item<uint32_t>();
        state.drafted_input = token;
        ++state.stats.drafts;
        ++state.stats.draft_rows;
        return result;
    } catch (...) {
        restore(state, before);
        throw;
    }
}

using TrunkMark = std::array<transaction::GlmMark, glm53::layers>;

struct TrunkRows {
    Array raw;
    Array scores;
};

inline TrunkRows trunk_pair(Weights& w, glm53::Parameters& params, std::span<glm53::Cache> cache,
                            const Array& embedded, glm_schedule::Decode& schedule,
                            TrunkMark& first) {
    using namespace glm53;
    auto x = mx::broadcast_to(mx::expand_dims(embedded, 1), {2, streams, hidden});
    auto& roots = schedule.roots();
    roots.reserve(layers * 6 + 1);
    // Both MoE rows share the same weight-derived bindings. These views carry
    // no array handles; temporal advancement is confined to attention below.
    const std::array lanes{cache, cache};
    for (int i = 0; i < layers; ++i) {
        const auto name = layer_name(i);
        const auto p = name + ".self_attn.";
        auto& state = cache[i];
        x = batch_hyper(w, name + ".hc_attn_", x, w.get(name + ".input_layernorm.weight"),
            schedule, [&](const Array& input) {
                const auto linear = [&](const Array& a, const std::string& proj) {
                    return batch_linear(w, proj, a,
                        sparse(i) ? ProjectionFamily::mla : ProjectionFamily::kda);
                };
                if (!sparse(i)) {
                    const auto flat = project_kda(p, input, linear);
                    auto values = map_rows(flat.combined, [&](int row, const Array& combined) {
                        const KdaInput step{combined, row_slice(flat.forget, row, row + 1),
                            row_slice(flat.beta, row, row + 1), row_slice(flat.gate, row, row + 1)};
                        auto output = advance_kda(w, params, i, p, step, input.dtype(), state, &schedule);
                        if (row == 0) {
                            first[i] = transaction::capture(state);
                        }
                        return output;
                    });
                    return linear(values, p + "o_proj");
                }

                const auto indexer = p + "indexer";
                const auto kv_name = p + "kv_b_proj";
                std::optional<AffineProjection> fast;
                if (w.has_fast(kv_name)) {
                    fast.emplace(w.fast_projection(kv_name));
                } else {
                    prepare_mla_weights(w, params.absorb_key[i], params.absorb_value[i], p);
                }
                const auto project = [&](const Array& single_q, bool value) {
                    if (!fast) {
                        return value
                            ? mx::matmul(single_q, mx::swapaxes(*params.absorb_value[i], -1, -2))
                            : mx::matmul(single_q, *params.absorb_key[i]);
                    }
                    const auto slice_half = [value](const Array& array) {
                        const int columns = array.shape(-1);
                        return mx::slice(mx::reshape(array, {heads, 2 * q_dim, columns}),
                                         {0, value ? q_dim : 0, 0},
                                         {heads, value ? 2 * q_dim : q_dim, columns});
                    };
                    return mx::quantized_matmul(single_q, slice_half(fast->weight),
                                                slice_half(fast->scales), slice_half(fast->biases),
                                                value, fast->params.group_size, fast->params.bits);
                };

                auto q_a = linear(input, p + "q_a_proj");
                auto q_norm = map_rows(q_a, [&](int, const Array& row) {
                    return mx::fast::rms_norm(row, w.get(p + "q_a_layernorm.weight"), eps);
                });
                auto q = linear(q_norm, p + "q_b_proj");
                auto kv_a = linear(input, p + "kv_a_proj_with_mqa");
                auto keys = linear(input, indexer + ".wk");
                auto kv_pair = map_rows(kv_a, [&](int, const Array& row) {
                    return mx::fast::rms_norm(row, w.get(p + "kv_a_layernorm.weight"), eps);
                });
                const auto gate_weight = mx::transpose(w.get(indexer + ".index_kpool_compress_gate"));
                auto gate_pair = map_rows(input, [&](int, const Array& row) {
                    return mx::matmul(row, gate_weight);
                });

                // Single in-place append of both latent rows; at most one of (past+1, past+2)
                // completes a 4-token pool block, so both banks donate in place without mid-step eval.
                const int past = state.latent.size();
                state.latent.append(kv_pair);
                auto latent_all = state.latent.active();
                append_pools(w, indexer, row_slice(keys, 0, 1), row_slice(gate_pair, 0, 1), state);
                first[i] = transaction::capture(state);
                first[i].latent.length = past + 1;
                append_pools(w, indexer, row_slice(keys, 1, 2), row_slice(gate_pair, 1, 2), state);

                auto emb0 = project(
                    mx::transpose(mx::reshape(row_slice(q, 0, 1), {1, heads, q_dim}), {1, 0, 2}),
                    false);
                auto emb1 = project(
                    mx::transpose(mx::reshape(row_slice(q, 1, 2), {1, heads, q_dim}), {1, 0, 2}),
                    false);
                const auto finish_row = [&](const Array& attended) {
                    auto projected = project(attended, true);
                    return mx::reshape(mx::transpose(projected, {1, 0, 2}), {1, heads * q_dim});
                };
                const auto dense_row = [&](const Array& emb, int end) {
                    auto kv = mx::reshape(row_slice(latent_all, 0, end), {1, 1, end, rank});
                    return mx::squeeze(mx::fast::scaled_dot_product_attention(
                        mx::expand_dims(emb, 0), kv, kv, 0.0625f, -1, ""), 0);
                };

                Array values = [&] {
                    if (past + 2 <= 2048) {
                        return mx::concatenate({finish_row(dense_row(emb0, past + 1)),
                                                finish_row(dense_row(emb1, past + 2))}, 0);
                    }
                    auto index_q = mx::reshape(linear(q_norm, indexer + ".wq_b"),
                                               {2, index_heads, index_dim});
                    auto idx_w = mla_index_weights(linear(input, indexer + ".weights_proj"));
                    if (past >= 2048) {
                        auto q_pair = mx::concatenate(
                            {mx::transpose(emb0, {1, 0, 2}), mx::transpose(emb1, {1, 0, 2})}, 0);
                        auto out_pair = attend_sparse(
                            q_pair, latent_all, index_q, idx_w, state.pools, past,
                            schedule.defer_sparse(), 1, true);
                        auto out0 = mx::transpose(mx::slice(out_pair, {0, 0, 0}, {1, heads, rank}),
                                                  {1, 0, 2});
                        auto out1 = mx::transpose(mx::slice(out_pair, {1, 0, 0}, {2, heads, rank}),
                                                  {1, 0, 2});
                        return mx::concatenate({finish_row(out0), finish_row(out1)}, 0);
                    }
                    // Boundary step past == 2047: row 0 is dense (2048), row 1 is sparse (2049).
                    auto out1 = attend_sparse(
                        mx::transpose(emb1, {1, 0, 2}), latent_all,
                        mx::slice(index_q, {1, 0, 0}, {2, index_heads, index_dim}),
                        row_slice(idx_w, 1, 2), state.pools, past + 1,
                        schedule.defer_sparse(), 1, true);
                    return mx::concatenate({finish_row(dense_row(emb0, past + 1)),
                                            finish_row(mx::transpose(out1, {1, 0, 2}))}, 0);
                }();
                return linear(values, p + "o_proj");
            });
        x = batch_hyper(w, name + ".hc_ffn_", x, w.get(name + ".post_attention_layernorm.weight"),
            schedule, [&](const Array& input) {
                if (i < 3) {
                    const auto linear = [&](const Array& a, const char* proj) {
                        return batch_linear(w, name + ".mlp." + proj, a, ProjectionFamily::dense);
                    };
                    return linear(swiglu(linear(input, "gate_proj"), linear(input, "up_proj")),
                                  "down_proj");
                }
                return batch_moe(w, name + ".mlp", input, lanes, i, schedule);
            });

        schedule.start_layer(i, layers);
        retain_cache(state, roots, &schedule);
        // A stock/recurrent mark may still be lazy even if S2 uses a fused route.
        // S1's conv and state are read by S2, so readout also materializes them.
        if (schedule.grouped()) {
            schedule.submit(i + 1, layers, x);
        } else {
            roots.push_back(x);
            mx::eval(roots);
            schedule.check_cache(roots, 0, roots.size() - 1);
            roots.clear();
        }
    }
    auto raw = map_rows(x, [](int, const Array& row) { return mx::mean(row, 1); });
    auto normed = map_rows(raw, [&](int, const Array& row) {
        return mx::fast::rms_norm(row, w.get(std::string(trunk) + "norm.weight"), eps);
    });
    return {raw, batch_linear(w, "lm_head", normed, ProjectionFamily::head)};
}

struct Step {
    std::array<uint32_t, 2> tokens;
    uint32_t count;
    uint32_t next_draft;
};

// embed(ids) uses the trunk's lookup, including its mmap embedding option.
template<class Embed>
Step verify_mtp2(Weights& w, glm53::Parameters& trunk, Parameters& params,
                 std::span<glm53::Cache> cache, State& state,
                 uint32_t tok0, uint32_t draft1, int position, int context,
                 std::span<const uint32_t> eos, glm_schedule::Decode& schedule, Embed&& embed,
                 std::span<float> logits = {}) {
    using namespace glm53;
    if (cache.size() != layers || !state.valid || !state.pending ||
        state.drafted_input != tok0 || state.cache.latent.size() != position ||
        position < 1 || position >= context - 1 || tok0 >= vocabulary || draft1 >= vocabulary ||
        mx::default_device() != mx::Device::gpu ||
        (!logits.empty() && logits.size() != 2 * vocabulary)) {
        throw std::invalid_argument("invalid GLM NextN verification frontier");
    }
    if (std::any_of(trunk.experts_ready.begin() + 3, trunk.experts_ready.end(),
                    [](bool ready) { return !ready; })) {
        throw std::logic_error("GLM NextN verification requires a prefilled trunk");
    }
    for (int i = 0; i < layers; ++i) {
        if (sparse(i) && (cache[i].latent.size() != position ||
                          cache[i].pools.size() != position / pool_width)) {
            throw std::logic_error("GLM NextN and trunk MLA positions disagree");
        }
    }
    const std::array ids{tok0, draft1};
    auto input = embed(std::span<const uint32_t>(ids));
    if (input.shape() != mx::Shape{2, hidden} || input.dtype() != mx::bfloat16) {
        throw std::runtime_error("GLM NextN verification requires 2 BF16 embedding rows");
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
    std::array<BankProbe, layers> probes{};
    TrunkMark before, first;
    for (int i = 0; i < layers; ++i) {
        before[i] = transaction::capture(cache[i]);
        if (verify_donation && sparse(i)) {
            if (const auto& lb = cache[i].latent.storage()) {
                probes[i].latent_ptr = lb->buffer().raw_ptr();
                probes[i].latent_cap = lb->shape(0);
            }
            if (const auto& pb = cache[i].pools.storage()) {
                probes[i].pools_ptr = pb->buffer().raw_ptr();
                probes[i].pools_cap = pb->shape(0);
                probes[i].pools_dtype = pb->dtype();
            }
        }
    }
    const auto head_before = capture(state);
    try {
        auto rows = trunk_pair(w, trunk, cache, input, schedule, first);
        if (rows.scores.shape() != mx::Shape{2, vocabulary}) {
            throw std::runtime_error("invalid GLM NextN verification logits shape");
        }
        const bool use_device_readout = logits.empty() && !host_verify_readout();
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
            for (int i = 0; i < layers; ++i) {
                if (!sparse(i)) {
                    continue;
                }
                const auto& lb = cache[i].latent.storage();
                if (probes[i].latent_ptr && probes[i].latent_cap >= position + 2 &&
                    (!lb || lb->buffer().raw_ptr() != probes[i].latent_ptr)) {
                    throw std::runtime_error("GLM NextN verify copied a fixed-capacity MLA latent bank");
                }
                const auto& pb = cache[i].pools.storage();
                if (probes[i].pools_ptr && pb && pb->dtype() == probes[i].pools_dtype &&
                    probes[i].pools_cap >= cache[i].pools.size() &&
                    pb->buffer().raw_ptr() != probes[i].pools_ptr) {
                    throw std::runtime_error("GLM NextN verify copied a fixed-capacity MLA pool bank at layer " + std::to_string(i) + " pos " + std::to_string(position) + " size " + std::to_string(cache[i].pools.size()) + " cap " + std::to_string(probes[i].pools_cap));
                }
            }
        }
        uint32_t next = 0;
        uint32_t row1_pick = 0;
        if (use_device_readout) {
            const auto* words = readout.data<uint32_t>();
            if (!words[0] || !words[2]) {
                throw std::runtime_error("non-finite GLM NextN verification logits");
            }
            next = words[1];
            row1_pick = words[3];
        } else {
            const auto* values = host_scores->data<float>();
            if (!std::all_of(values, values + 2 * vocabulary, [](float v) { return std::isfinite(v); })) {
                throw std::runtime_error("non-finite GLM NextN verification logits");
            }
            const auto pick = [&](int row) {
                const auto* start = values + row * vocabulary;
                return static_cast<uint32_t>(std::max_element(start, start + vocabulary) - start);
            };
            next = pick(0);
            row1_pick = pick(1);
        }
        const auto terminal = [&](uint32_t token) {
            return std::find(eos.begin(), eos.end(), token) != eos.end();
        };
        const bool accepted = next == draft1 && !terminal(next);
        const int committed = accepted ? 2 : 1;
        const auto current = accepted ? row1_pick : next;

        if (accepted) {
            prime(w, state, row_slice(rows.raw, 0, 1), row_slice(input, 1, 2));
            evaluate(state.cache);
        } else {
            for (int i = 0; i < layers; ++i) {
                transaction::restore(cache[i], first[i]);
            }
        }

        state.pending = glm53::row_slice(rows.raw, committed - 1, committed);
        state.drafted_input.reset();
        uint32_t proposal = no_draft;
        if (!terminal(current) && position + committed < context) {
            proposal = draft(w, params, state, current,
                embed(std::span<const uint32_t>(&current, 1)), schedule);
        }
        ++state.stats.verify_steps;
        state.stats.accepted += accepted;
        state.stats.committed += committed;
        if (!logits.empty() && host_scores) {
            std::copy_n(host_scores->data<float>(), logits.size(), logits.data());
        }
        return {{next, current}, static_cast<uint32_t>(committed), proposal};
    } catch (...) {
        schedule.roots().clear();
        for (int i = 0; i < layers; ++i) {
            transaction::restore(cache[i], before[i]);
        }
        restore(state, head_before);
        throw;
    }
}

}  // namespace vf::glm_mtp
