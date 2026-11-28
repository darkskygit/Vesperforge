#pragma once

// GLM-5.3 cohort prefill: several prefill segments in one 45-layer pass.
//
// Stateless row-wise work (HC mixing and RMS norm, every linear projection,
// layers 0-2 dense MLP, layers 3-44 sorted routed MoE + shared expert) runs
// once on the flat [M_total, ...] rows of all segments (the tiny FP32 router
// GEMM stays per segment so top-8 choices match per-segment prefill), so W=1 (one session,
// 4 x 1,024-row segments) and W=4 (4 sessions x 1,024 rows) both feed 4,096
// rows to the sorted NAX MoE. Stateful work (KDA convolution tail and
// recurrence, MLA latent/pool append, selector and attention) runs per segment
// in list order on that segment's own cache, through the same advance_kda /
// advance_mla calls glm53::forward uses, so the selector score table stays
// bounded per segment. The fused KDA path (kda_cohort) merges a session's
// adjacent segments into one causal lane of up to 4,096 rows and advances
// distinct sessions in one launch; the recurrence is causal, so the cache
// order and every bit stay the same.
//
// Within one layer, segment s of a session sees the cache that segment s - 1
// of the same session has just advanced, so the result equals calling
// glm53::forward on each segment in order (same operations per row; only the
// GEMM row count of the shared projections differs).

#include "glm53.hpp"
#include "glm_q8_prefill_qmm.hpp"

#include <algorithm>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace vf::glm53 {

struct GlmSegmentView {
    std::span<Cache> states; // length == 45 layers for that segment's session
    int rows;                // 1..=2048 rows in this segment
    bool emit_seed;          // true iff caller needs normalized last-row hidden [1, hidden] for lm_head
    std::optional<Array>* raw_hidden = nullptr; // optional unnormalized [rows, hidden] for NextN observe
};

struct CohortCounts {
    uint64_t calls = 0;
    uint64_t segments = 0;
    uint64_t rows = 0;
    uint64_t max_rows = 0;
    uint64_t max_segments = 0;
    uint64_t seeds = 0;
};
inline thread_local CohortCounts cohort_counts;

inline constexpr int max_segment_rows = 2048;

namespace cohort {

struct Span {
    int offset;
    int rows;
};

inline Array leading_rows(const Array& x, int start, int end) {
    mx::Shape begin(x.ndim(), 0);
    auto stop = x.shape();
    begin[0] = start;
    stop[0] = end;
    return mx::slice(x, begin, stop);
}

inline Array join(std::vector<Array> parts) {
    return parts.size() == 1 ? std::move(parts.front()) : mx::concatenate(std::move(parts), 0);
}

// Keep the previous layer's roots alive while submitting the next layer.
class LayerPipeline {
public:
    LayerPipeline(bool paired, bool rolling, std::size_t capacity)
        : paired_(paired), rolling_(paired && rolling) {
        current_.reserve(capacity);
        if (rolling_) {
            previous_.reserve(capacity);
        }
    }

    std::vector<Array>& roots() { return current_; }

    void submit(int layer, bool last) {
        if (rolling_) {
            mx::async_eval(current_);
            ++glm_schedule::counts.layer_async;
            drain(previous_);
            previous_.swap(current_);
        } else if (paired_ && layer % 2 == 0 && !last) {
            mx::async_eval(current_);
            ++glm_schedule::counts.layer_async;
        } else {
            drain(current_);
        }
    }

    void finish() { drain(previous_); }

private:
    static void drain(std::vector<Array>& roots) {
        if (!roots.empty()) {
            mx::eval(roots);
            roots.clear();
            ++glm_schedule::counts.layer_sync;
        }
    }

    bool paired_;
    bool rolling_;
    std::vector<Array> previous_;
    std::vector<Array> current_;
};

inline Array linear_q8_or_stock(const Weights& w, const Array& x, const std::string& name,
                                bool use_q8) {
    if (use_q8 && x.ndim() == 2 && x.shape(0) >= 128 && !w.has_fast(name)) {
        const auto [group, bits] = w.quant(name);
        if (group == glm_q8_prefill_qmm::group_size && bits == glm_q8_prefill_qmm::bits &&
            w.has(name + ".scales") && w.has(name + ".biases")) {
            const auto& packed = w.get(name + ".weight");
            const auto& scales = w.get(name + ".scales");
            const auto& biases = w.get(name + ".biases");
            if (glm_q8_prefill_qmm::supports(x, packed, scales, biases) &&
                glm_q8_prefill_qmm::available()) {
                return glm_q8_prefill_qmm::run(x, packed, scales, biases);
            }
        }
    }
    return w.linear(x, name);
}

inline Array mlp_q8(const Weights& w, const std::string& name, const Array& x) {
    const auto gate = linear_q8_or_stock(w, x, name + ".gate_proj", true);
    const auto up = linear_q8_or_stock(w, x, name + ".up_proj", true);
    return linear_q8_or_stock(w, swiglu(gate, up), name + ".down_proj", true);
}

struct KdaProjections {
    std::array<Array, 3> qkv;
    Array forget;
    Array beta;
    Array gate;

    KdaInput slice(int begin, int end) const {
        return {
            mx::concatenate({row_slice(qkv[0], begin, end), row_slice(qkv[1], begin, end),
                             row_slice(qkv[2], begin, end)}, 1),
            row_slice(forget, begin, end), row_slice(beta, begin, end),
            row_slice(gate, begin, end),
        };
    }
};

// Fused KDA over the cohort (glm_kda_prefill::advance). Adjacent segments of
// one session merge into one lane of up to 4,096 rows (the recurrence is
// causal, so W=1's 4 x 1,024 rows equal one 4,096-row lane bit for bit);
// lanes of distinct sessions share one launch along grid.z. A session that
// reappears later in the list starts a new launch, so every lane still reads
// the cache its previous segment just advanced. Lanes the fused path does not
// cover run advance_kda on their own rows in list order. Returns nullopt when
// the fused path is off, leaving the per-segment loop below.
inline std::optional<Array> kda_cohort(const Weights& w, Parameters& params, int layer,
                                       const std::string& p, const KdaProjections& flat,
                                       std::span<const GlmSegmentView> segments,
                                       std::span<const Span> spans, mx::Dtype dtype) {
    if (!glm_kda_prefill::cohort_requested() || !params.kda_prefill_prework ||
        dtype != mx::bfloat16) {
        return std::nullopt;
    }
    const auto& weight = kda_conv_weight(w, params, layer, p);
    if (!glm_kda_prefill::supports_qkv(flat.qkv, flat.forget, flat.beta, flat.gate, weight)) {
        return std::nullopt;
    }
    const auto& a_log = w.get(p + "A_log");
    const auto& dt_bias = w.get(p + "dt_bias");
    const auto& norm_weight = w.get(p + "o_norm.weight");
    const auto& plan = kda_fused_plan(params, weight, a_log, dt_bias, norm_weight, dtype);
    if (!plan.enabled) {
        return std::nullopt;
    }

    const bool split = plan.split_prework && glm_kda_prefill::split_requested();
    std::optional<Array> combined;
    if (!split) {
        combined = mx::concatenate({flat.qkv[0], flat.qkv[1], flat.qkv[2]}, 1);
    }
    struct Run {
        Cache* cache;
        int offset;
        int rows;
    };
    std::vector<Run> runs;
    runs.reserve(segments.size());
    for (std::size_t s = 0; s < segments.size(); ++s) {
        auto* cache = &segments[s].states[layer];
        if (!runs.empty() && runs.back().cache == cache &&
            runs.back().offset + runs.back().rows == spans[s].offset &&
            runs.back().rows + spans[s].rows <= glm_kda_prefill::max_rows) {
            runs.back().rows += spans[s].rows;
            ++glm_kda_prefill::counts.merged_segments;
        } else {
            runs.push_back({cache, spans[s].offset, spans[s].rows});
        }
    }

    // Per-run output rows; a run is covered by its launch's flat output or by
    // advance_kda's own rows.
    std::vector<std::optional<Array>> outputs(runs.size());
    std::vector<std::size_t> batch;
    auto flush = [&] {
        if (batch.empty()) {
            return;
        }
        std::vector<glm_kda_prefill::Lane> lanes;
        lanes.reserve(batch.size());
        for (auto r : batch) {
            lanes.push_back({runs[r].cache->conv, runs[r].cache->recurrent,
                             runs[r].offset, runs[r].rows});
        }
        auto fused = split
            ? glm_kda_prefill::run_cohort_qkv(flat.qkv, flat.forget, flat.beta, flat.gate,
                                             weight, a_log, dt_bias, norm_weight, lanes, plan)
            : glm_kda_prefill::advance(*combined, flat.forget, flat.beta, flat.gate,
                                       weight, a_log, dt_bias, norm_weight, lanes, plan);
        for (std::size_t i = 0; i < batch.size(); ++i) {
            auto& run = runs[batch[i]];
            run.cache->conv = std::move(fused.conv[i]);
            run.cache->recurrent = std::move(fused.recurrent[i]);
            outputs[batch[i]] = fused.mixed;
            ++kda_prefill_counts[0];
            kda_prefill_counts[1] += run.rows;
        }
        batch.clear();
    };
    for (std::size_t r = 0; r < runs.size(); ++r) {
        const auto& run = runs[r];
        const glm_kda_prefill::Lane lane{run.cache->conv, run.cache->recurrent, run.offset, run.rows};
        if (!glm_kda_prefill::lane_supported(lane, dtype)) {
            // Its session may already sit in the pending launch: run that first.
            if (std::any_of(batch.begin(), batch.end(),
                            [&](auto b) { return runs[b].cache == run.cache; })) {
                flush();
            }
            const int end = run.offset + run.rows;
            const auto part = flat.slice(run.offset, end);
            outputs[r] = advance_kda(w, params, layer, p, part, dtype, *run.cache, nullptr);
            ++glm_kda_prefill::counts.fallback_lanes;
            continue;
        }
        if (std::any_of(batch.begin(), batch.end(),
                        [&](auto b) { return runs[b].cache == run.cache; })) {
            flush();
        }
        batch.push_back(r);
    }
    flush();

    // One launch covering every row: its flat output is already in row order.
    const auto& first = outputs.front();
    const bool shared = std::all_of(outputs.begin(), outputs.end(), [&](const auto& out) {
        return out->id() == first->id();
    });
    if (shared && first->shape(0) == flat.qkv[0].shape(0)) {
        return *first;
    }
    std::vector<Array> parts;
    parts.reserve(runs.size());
    for (std::size_t r = 0; r < runs.size(); ++r) {
        const auto& out = *outputs[r];
        parts.push_back(out.shape(0) == runs[r].rows
            ? out : row_slice(out, runs[r].offset, runs[r].offset + runs[r].rows));
    }
    return join(std::move(parts));
}

inline Array kda(const Weights& w, Parameters& params, int layer, const Array& x,
                 std::span<const GlmSegmentView> segments, std::span<const Span> spans, bool use_q8) {
    const auto p = layer_name(layer) + ".self_attn.";
    auto linear = [&](const Array& value, const std::string& name) {
        return linear_q8_or_stock(w, value, name, use_q8);
    };
    const KdaProjections input{
        {linear(x, p + "q_proj"), linear(x, p + "k_proj"), linear(x, p + "v_proj")},
        linear(linear(x, p + "f_a_proj"), p + "f_b_proj"),
        linear(x, p + "b_proj"),
        linear(linear(x, p + "g_a_proj"), p + "g_b_proj"),
    };
    if (auto mixed = kda_cohort(w, params, layer, p, input, segments, spans, x.dtype())) {
        return linear(*mixed, p + "o_proj");
    }
    std::vector<Array> parts;
    parts.reserve(segments.size());
    for (std::size_t s = 0; s < segments.size(); ++s) {
        const int begin = spans[s].offset;
        const int end = begin + spans[s].rows;
        const auto part = input.slice(begin, end);
        parts.push_back(advance_kda(w, params, layer, p, part, x.dtype(),
                                    segments[s].states[layer], nullptr));
    }
    return linear(join(std::move(parts)), p + "o_proj");
}

inline Array mla(const Weights& w, Parameters& params, int layer, const Array& x,
                 std::span<const GlmSegmentView> segments, std::span<const Span> spans, bool use_q8) {
    const auto p = layer_name(layer) + ".self_attn.";
    auto linear = [&](const Array& value, const std::string& name) {
        return linear_q8_or_stock(w, value, name, use_q8);
    };
    const auto name = p + "indexer";
    auto q_resid = mx::fast::rms_norm(linear(x, p + "q_a_proj"),
                                      w.get(p + "q_a_layernorm.weight"), eps);
    auto q = linear(q_resid, p + "q_b_proj");
    auto latent_rows = mx::fast::rms_norm(linear(x, p + "kv_a_proj_with_mqa"),
                                          w.get(p + "kv_a_layernorm.weight"), eps);
    auto pool_keys = linear(x, name + ".wk");
    auto pool_gate = mx::matmul(x, mx::transpose(w.get(name + ".index_kpool_compress_gate")));
    // Built on the first segment past 2,048 cached rows (the dense branch never
    // reads them); one flat projection then serves every segment.
    std::optional<Array> index_q, index_weights;
    std::vector<Array> parts;
    parts.reserve(segments.size());
    for (std::size_t s = 0; s < segments.size(); ++s) {
        const int begin = spans[s].offset;
        const int rows = spans[s].rows;
        const int end = begin + rows;
        auto head_query = mx::transpose(
            mx::reshape(row_slice(q, begin, end), {rows, heads, q_dim}), {1, 0, 2});
        parts.push_back(advance_mla(
            w, params, layer, p, head_query, row_slice(latent_rows, begin, end),
            row_slice(pool_keys, begin, end), row_slice(pool_gate, begin, end),
            segments[s].states[layer], false, params.sparse_prefill_tiles,
            params.indexed_prefill, false, [&] {
                if (!index_q) {
                    index_q = linear(q_resid, name + ".wq_b");
                    index_weights = mla_index_weights(linear(x, name + ".weights_proj"));
                }
                return std::pair{
                    mx::reshape(row_slice(*index_q, begin, end), {rows, index_heads, index_dim}),
                    row_slice(*index_weights, begin, end),
                };
            }));
    }
    return linear(join(std::move(parts)), p + "o_proj");
}

// The FP32 router GEMM ([rows, 4096] x [4096, 288]) reduces in a row-count-dependent
// order, and a 1-2 ULP score change can swap a boundary top-8 expert. Route each
// segment at its own row count, as glm53::forward would, then run the routed
// experts once on all rows.
inline glm_router::Selection route(const Weights& w, const std::string& name, const Array& x,
                                   std::span<const Span> spans) {
    const auto& gate = w.get(name + ".gate.weight");
    const auto& bias = w.get(name + ".gate.e_score_correction_bias");
    if (spans.size() == 1) {
        return glm_router::stock(x, gate, bias).selected;
    }
    std::vector<Array> ids, weights;
    ids.reserve(spans.size());
    weights.reserve(spans.size());
    for (const auto& span : spans) {
        auto selected = glm_router::stock(row_slice(x, span.offset, span.offset + span.rows),
                                          gate, bias).selected;
        ids.push_back(std::move(selected.ids));
        weights.push_back(std::move(selected.weights));
    }
    return {mx::concatenate(std::move(ids), 0), mx::concatenate(std::move(weights), 0)};
}

} // namespace cohort

inline std::vector<Array> forward_cohort(Weights& w, Parameters& params, const Array& embedded_all,
                                         std::span<const GlmSegmentView> segments) {
    if (segments.empty() || embedded_all.ndim() != 2 || embedded_all.shape(1) != hidden) {
        throw std::invalid_argument("GLM cohort prefill needs segments and [rows, 4096] embeddings");
    }
    std::vector<cohort::Span> spans;
    spans.reserve(segments.size());
    // Distinct sessions in first-seen order: each layer retains each cache once.
    std::vector<std::span<Cache>> sessions;
    int total = 0;
    for (const auto& segment : segments) {
        if (segment.states.size() != static_cast<std::size_t>(layers) || segment.rows < 1 ||
            segment.rows > max_segment_rows) {
            throw std::invalid_argument("GLM cohort segments need 45 layer caches and 1 to 2048 rows");
        }
        spans.push_back({total, segment.rows});
        total += segment.rows;
        if (std::none_of(sessions.begin(), sessions.end(),
                         [&](auto seen) { return seen.data() == segment.states.data(); })) {
            sessions.push_back(segment.states);
        }
    }
    if (total != embedded_all.shape(0)) {
        throw std::invalid_argument("GLM cohort segment rows must sum to the embedded rows");
    }

    const bool paired = params.pair_prefill_layers && mx::default_device() == mx::Device::gpu;
    const bool use_q8 = glm_q8_prefill_qmm::requested() && glm_q8_prefill_qmm::available();
    cohort::LayerPipeline pipeline(
        paired, glm_mla_decode_sdpa::env_switch("VESPERFORGE_GLM_PREFILL_ROLLING_PIPE", true),
        sessions.size() * 6 + 1);
    auto x = mx::broadcast_to(mx::expand_dims(embedded_all, 1), {total, streams, hidden});
    for (int i = 0; i < layers; ++i) {
        const auto prefix = layer_name(i);
        x = hyper(w, prefix + ".hc_attn_", x, w.get(prefix + ".input_layernorm.weight"), nullptr,
            [&](const Array& h) {
                return sparse(i) ? cohort::mla(w, params, i, h, segments, spans, use_q8)
                                 : cohort::kda(w, params, i, h, segments, spans, use_q8);
            });
        if (i >= 3 && !params.experts_ready[i]) {
            mx::eval(x);
            stack_experts(w, i);
            params.experts_ready[i] = true;
        }
        x = hyper(w, prefix + ".hc_ffn_", x, w.get(prefix + ".post_attention_layernorm.weight"),
            nullptr, [&](const Array& h) {
                const auto name = prefix + ".mlp";
                if (i < 3) {
                    return use_q8 ? cohort::mlp_q8(w, name, h) : mlp(w, name, h);
                }
                // Prefill never reads the decode MoE plan state; any session's slot serves.
                auto mixed = moe(w, name, h, i, params.sort_prefill,
                                 sessions.front()[i].decode_moe, nullptr, use_q8,
                                 cohort::route(w, name, h, spans));
                return use_q8 ? mixed + cohort::mlp_q8(w, name + ".shared_experts", h) : mixed;
            });

        auto& pending = pipeline.roots();
        const auto before = pending.size();
        for (const auto& states : sessions) {
            retain_cache(states[i], pending, nullptr);
        }
        glm_schedule::counts.cache_roots += pending.size() - before;
        pending.push_back(x);
        pipeline.submit(i, i + 1 == layers);
    }
    pipeline.finish();

    std::vector<Array> seeds;
    for (std::size_t s = 0; s < segments.size(); ++s) {
        if (auto* raw = segments[s].raw_hidden) {
            const int begin = spans[s].offset;
            raw->emplace(mx::mean(cohort::leading_rows(x, begin, begin + spans[s].rows), 1));
        }
        if (!segments[s].emit_seed) {
            continue;
        }
        const int last = spans[s].offset + spans[s].rows - 1;
        auto row = mx::mean(cohort::leading_rows(x, last, last + 1), 1);
        seeds.push_back(mx::fast::rms_norm(row, w.get(std::string(trunk) + "norm.weight"), eps));
    }
    ++cohort_counts.calls;
    cohort_counts.segments += segments.size();
    cohort_counts.rows += static_cast<uint64_t>(total);
    cohort_counts.max_rows = std::max<uint64_t>(cohort_counts.max_rows, total);
    cohort_counts.max_segments = std::max<uint64_t>(cohort_counts.max_segments, segments.size());
    cohort_counts.seeds += seeds.size();
    return seeds;
}

} // namespace vf::glm53
