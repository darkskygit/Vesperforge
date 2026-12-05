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
#include <chrono>
#include <cstdio>
#include <limits>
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

// VESPERFORGE_GLM_PREFILL_PHASES=1: evaluate and time each phase of every
// cohort layer, printing one line per cohort to stderr. Diagnostic only: the
// extra evaluations serialize the layer pipeline, so totals run slower than a
// normal prefill; the values are unchanged.
namespace phases {
enum Kind { hc, kda_proj, kda_scan, kda_out, mla_proj, mla_attn, mla_out, dense, router, routed, shared, count };
inline constexpr const char* names[count] = {"hc", "kda_proj", "kda_scan", "kda_out", "mla_proj",
                                            "mla_attn", "mla_out", "dense", "router", "routed",
                                            "shared"};
inline bool enabled() {
    static const bool on = [] {
        const auto* v = std::getenv("VESPERFORGE_GLM_PREFILL_PHASES");
        return v && std::string_view(v) == "1";
    }();
    return on;
}
inline thread_local std::array<double, count> ms{};
inline thread_local std::chrono::steady_clock::time_point mark;

inline void sync() {
    mx::synchronize();
}
// Ends the phase that started at the last mark: evaluates `done`, charges the
// elapsed time to `kind` and restarts the clock.
template <class... A>
inline void charge(Kind kind, const A&... done) {
    if (!enabled()) {
        return;
    }
    std::vector<Array> roots{done...};
    mx::eval(roots);
    sync();
    const auto now = std::chrono::steady_clock::now();
    ms[kind] += std::chrono::duration<double, std::milli>(now - mark).count();
    mark = now;
}
inline void charge_all(Kind kind, std::vector<Array> roots) {
    if (!enabled()) {
        return;
    }
    mx::eval(roots);
    sync();
    const auto now = std::chrono::steady_clock::now();
    ms[kind] += std::chrono::duration<double, std::milli>(now - mark).count();
    mark = now;
}
} // namespace phases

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
        : paired_(paired), rolling_(paired && rolling), group_size_(rolling_ ? effective_group_size() : 1) {
        current_.reserve(capacity * static_cast<std::size_t>(group_size_));
        if (rolling_) {
            previous_.reserve(capacity * static_cast<std::size_t>(group_size_));
        }
    }

    static int effective_group_size() {
        static const int size = [] {
            if (const auto* value = std::getenv("VESPERFORGE_GLM_PREFILL_GROUP")) {
                const int parsed = std::atoi(value);
                if (parsed >= 1 && parsed <= 45) {
                    return parsed;
                }
            }
            return 1;
        }();
        return size;
    }

    std::vector<Array>& roots() { return current_; }

    void submit(int layer, bool last) {
        if (rolling_) {
            if ((layer + 1) % group_size_ != 0 && !last) {
                return;
            }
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
    int group_size_;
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
    phases::charge(phases::kda_proj, input.qkv[0], input.qkv[1], input.qkv[2], input.forget,
                   input.beta, input.gate);
    if (auto mixed = kda_cohort(w, params, layer, p, input, segments, spans, x.dtype())) {
        phases::charge(phases::kda_scan, *mixed);
        auto out = linear(*mixed, p + "o_proj");
        phases::charge(phases::kda_out, out);
        return out;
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
    auto joined = join(std::move(parts));
    phases::charge(phases::kda_scan, joined);
    auto out = linear(joined, p + "o_proj");
    phases::charge(phases::kda_out, out);
    return out;
}

// W=1 MLA: a session's adjacent segments each append to the same latent and
// pool caches. Appended one segment at a time, every append after the first
// finds the cache buffer still referenced by the previous segment's pending
// attention, so MLX copies the whole [context, 512] latent (and the pool bank)
// instead of updating it in place: three ~200 MB copies per MLA layer at 200K.
// Past 8,192 cached rows (all segments on the indexed NAX route) the run's
// appends are issued first, chained so each update consumes the last, then
// every segment attends through leading-row views of the cache cut at its own
// end. Each kernel sees the shapes and values the per-segment calls give it.
inline constexpr int merged_mla_min_past = 8192;

struct MlaCounts {
    uint64_t merged_runs = 0;
    uint64_t merged_segments = 0;
};
inline thread_local MlaCounts mla_counts;

inline bool merged_mla_requested() {
    return glm_mla_decode_sdpa::env_switch("VESPERFORGE_GLM_PREFILL_MLA_MERGE", true);
}

// True when every segment of the run would take the indexed NAX route of
// mla_attention with the cache it sees.
inline bool merged_mla_supported(const Parameters& params, const Cache& cache, mx::Dtype dtype,
                                 std::span<const Span> run) {
    if (run.size() < 2 || !merged_mla_requested() || cache.latent.size() < merged_mla_min_past ||
        dtype != mx::bfloat16 || mx::default_device() != mx::Device::gpu ||
        !mx::metal::is_nax_available() || cache.latent.active().dtype() != dtype ||
        cache.pools.active().dtype() != dtype) {
        return false;
    }
    const bool plan_nax_long = precision::current().has(precision::c_glm_indexed_nax_long);
    if (!params.indexed_prefill && !plan_nax_long) {
        return false;
    }
    const int tail = cache.keys_tail ? cache.keys_tail->shape(0) : 0;
    if (cache.pools.size() * pool_width + tail != cache.latent.size()) {
        return false;
    }
    int context = cache.latent.size();
    for (const auto& span : run) {
        context += span.rows;
        const int pools = context / pool_width;
        if (span.rows <= 8 || span.rows > glm_sparse_nax::max_queries ||
            pools > glm_sparse_nax::max_long_pools ||
            (pools > glm_sparse_nax::max_pools && !params.long_indexed_prefill && !plan_nax_long)) {
            return false;
        }
    }
    return true;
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
    auto indices = [&](int begin, int end) {
        if (!index_q) {
            index_q = linear(q_resid, name + ".wq_b");
            index_weights = mla_index_weights(linear(x, name + ".weights_proj"));
        }
        return std::pair{
            mx::reshape(row_slice(*index_q, begin, end), {end - begin, index_heads, index_dim}),
            row_slice(*index_weights, begin, end),
        };
    };
    auto head_query = [&](int begin, int end) {
        return mx::transpose(mx::reshape(row_slice(q, begin, end), {end - begin, heads, q_dim}),
                             {1, 0, 2});
    };
    if (phases::enabled()) {
        indices(0, 1);
        phases::charge(phases::mla_proj, q, latent_rows, pool_keys, pool_gate, *index_q,
                       *index_weights);
    }
    std::vector<Array> parts;
    parts.reserve(segments.size());
    for (std::size_t s = 0; s < segments.size();) {
        auto& cache = segments[s].states[layer];
        std::size_t last = s + 1;
        while (last < segments.size() && segments[last].states.data() == segments[s].states.data() &&
               spans[last].offset == spans[last - 1].offset + spans[last - 1].rows) {
            ++last;
        }
        const std::span<const Span> run(spans.data() + s, last - s);
        if (merged_mla_supported(params, cache, x.dtype(), run)) {
            // Appends first, chained; then one attention per segment on views.
            std::vector<int> past(run.size()), pools(run.size());
            for (std::size_t r = 0; r < run.size(); ++r) {
                const int begin = run[r].offset;
                const int end = begin + run[r].rows;
                past[r] = cache.latent.size();
                cache.latent.append(row_slice(latent_rows, begin, end));
                append_pools(w, name, row_slice(pool_keys, begin, end),
                             row_slice(pool_gate, begin, end), cache);
                pools[r] = cache.pools.size();
            }
            const auto latent = cache.latent.active();
            const auto bank = cache.pools.active();
            const auto packed = packed_kv_b(w, p);
            if (!packed) {
                prepare_mla_weights(w, params.absorb_key[layer], params.absorb_value[layer], p);
            }
            for (std::size_t r = 0; r < run.size(); ++r) {
                const int begin = run[r].offset;
                const int rows = run[r].rows;
                const int end = begin + rows;
                auto embedded = mla_head_projection(packed, params.absorb_key[layer],
                                                    params.absorb_value[layer],
                                                    head_query(begin, end), false);
                auto [segment_q, segment_weights] = indices(begin, end);
                const auto latent_view = cohort::leading_rows(latent, 0, past[r] + rows);
                const auto bank_view = cohort::leading_rows(bank, 0, pools[r]);
                const bool compact = pools[r] > glm_sparse_nax::max_pools;
                if (!glm_sparse_nax::supported(embedded, latent_view) ||
                    (compact && !glm_sparse_nax::supports_long_selector(segment_q, segment_weights,
                                                                        bank_view))) {
                    throw std::logic_error("GLM merged MLA run left the indexed NAX route");
                }
                auto output = indexed_prefill(embedded, latent_view, segment_q, segment_weights,
                                              bank_view, past[r], compact);
                auto projected = mla_head_projection(packed, params.absorb_key[layer],
                                                     params.absorb_value[layer], output, true);
                parts.push_back(mx::reshape(mx::transpose(projected, {1, 0, 2}), {rows, heads * q_dim}));
            }
            ++mla_counts.merged_runs;
            mla_counts.merged_segments += run.size();
            s = last;
            continue;
        }
        for (; s < last; ++s) {
            const int begin = spans[s].offset;
            const int rows = spans[s].rows;
            const int end = begin + rows;
            parts.push_back(advance_mla(
                w, params, layer, p, head_query(begin, end), row_slice(latent_rows, begin, end),
                row_slice(pool_keys, begin, end), row_slice(pool_gate, begin, end),
                segments[s].states[layer], false, params.sparse_prefill_tiles,
                params.indexed_prefill, false, [&] { return indices(begin, end); }));
        }
    }
    auto joined = join(std::move(parts));
    if (phases::enabled()) {
        std::vector<Array> roots{joined};
        for (const auto& segment : segments) {
            retain_cache(segment.states[layer], roots, nullptr);
        }
        phases::charge_all(phases::mla_attn, std::move(roots));
    }
    auto out = linear(joined, p + "o_proj");
    phases::charge(phases::mla_out, out);
    return out;
}

// The FP32 router GEMM ([rows, 4096] x [4096, 288]) reduces in a row-count-dependent
// order, and a 1-2 ULP score change can swap a boundary top-8 expert. Route each
// segment at its own row count, as glm53::forward would, then run the routed
// experts once on all rows.
inline bool fused_select_requested() {
    return glm_mla_decode_sdpa::env_switch("VESPERFORGE_GLM_PREFILL_ROUTER_SELECT", true) &&
           mx::default_device() == mx::Device::gpu;
}

// MLX's Sigmoid functor and the bias add of glm_router::stock, elementwise
// over the [rows, 288] FP32 logits, feeding the top-8 kernel the decode router
// uses (descending biased score, ties to the lower expert, NaNs last, weights
// normalized in rank order and scaled by 2.5): the stock sigmoid, add,
// argpartition, take, sum, divide and multiply of every segment in two
// launches over the whole cohort.
inline glm_router::Selection fused_select(const Array& raw, const Array& bias) {
    static const auto select_rows = mx::fast::metal_kernel(
        "vf_glm_prefill_router_select_raw", {"raw", "bias"}, {"ids", "weights"},
        R"metal(
        #pragma clang fp contract(off)
        const uint lane = thread_index_in_simdgroup;
        const uint row = threadgroup_position_in_grid.x;
        const device float* row_raw = raw + size_t(row) * 288u;
        float sig_local[9];
        float local[9];
        bool used[9] = {false};
        for (uint j = 0; j < 9; ++j) {
            const uint e = j * 32u + lane;
            const float x = row_raw[e];
            const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
            const float s = (x < 0.0f) ? y : (1.0f - y);
            sig_local[j] = s;
            local[j] = s + static_cast<float>(bias[e]);
        }
        uint picked[8];
        for (uint rank = 0; rank < 8; ++rank) {
            float best = -INFINITY;
            uint index = 0x7fffffffu;
            for (uint j = 0; j < 9; ++j) {
                const uint e = j * 32u + lane;
                const float s = local[j];
                if (!used[j] && !isnan(s) &&
                    (index == 0x7fffffffu || s > best || (s == best && e < index))) {
                    best = s;
                    index = e;
                }
            }
            for (ushort off = 16; off >= 1; off >>= 1) {
                const float other = simd_shuffle_xor(best, off);
                const uint other_index = simd_shuffle_xor(index, off);
                if (other_index != 0x7fffffffu &&
                    (index == 0x7fffffffu || other > best ||
                     (other == best && other_index < index))) {
                    best = other;
                    index = other_index;
                }
            }
            if (index == 0x7fffffffu) {
                for (uint j = 0; j < 9; ++j) {
                    if (!used[j]) {
                        index = min(index, j * 32u + lane);
                    }
                }
                for (ushort off = 16; off >= 1; off >>= 1) {
                    index = min(index, simd_shuffle_xor(index, off));
                }
            }
            picked[rank] = index;
            if (index % 32u == lane) {
                used[index / 32u] = true;
            }
        }
        float gathered[8];
        for (uint rank = 0; rank < 8; ++rank) {
            const uint idx = picked[rank];
            const float mine = (idx % 32u == lane) ? sig_local[idx / 32u] : 0.0f;
            gathered[rank] = simd_shuffle(mine, ushort(idx % 32u));
        }
        if (lane == 0) {
            float total = 0.0f;
            for (uint rank = 0; rank < 8; ++rank) {
                total = gathered[rank] + total;
            }
            for (uint rank = 0; rank < 8; ++rank) {
                ids[row * 8 + rank] = picked[rank];
                weights[row * 8 + rank] = (gathered[rank] / total) * 2.5f;
            }
        }
        )metal");
    const int rows = raw.shape(0);
    auto out = select_rows({raw, bias}, {{rows, glm_router::top_k}, {rows, glm_router::top_k}},
                           {mx::uint32, mx::float32}, {32 * rows, 1, 1}, {32, 1, 1}, {},
                           std::nullopt, false, {});
    return {out[0], out[1]};
}

inline Array router_logits(const Array& x, const Array& gate) {
    return mx::matmul(mx::astype(x, mx::float32), mx::transpose(mx::astype(gate, mx::float32)));
}

inline bool fused_select_supported(const Array& x, const Array& gate, const Array& bias) {
    return x.ndim() == 2 && gate.shape() == mx::Shape{glm_router::experts, x.shape(1)} &&
           bias.shape() == mx::Shape{glm_router::experts};
}

// One-time bitwise check of fused_select against glm_router::stock's
// selection on logits with ties, NaNs and near-ties around the top-8 cut.
inline bool fused_select_available() {
    static const bool passed = [] {
        try {
            const auto stream = mx::new_stream(mx::Device::gpu);
            mx::StreamContext context(stream);
            constexpr int rows = 96;
            auto raw = mx::random::normal({rows, glm_router::experts}, mx::float32, 0.f, 2.f,
                                          mx::random::key(0x726f7574));
            // Quantize half the rows so many scores tie exactly.
            auto coarse = mx::round(mx::multiply(raw, Array(4.f)));
            coarse = mx::divide(coarse, Array(4.f));
            auto pick = mx::less(mx::arange(rows), Array(rows / 2));
            raw = mx::where(mx::expand_dims(pick, 1), coarse, raw);
            auto nan_rows = mx::equal(mx::remainder(mx::arange(rows), Array(17)), Array(5));
            auto nan_cols = mx::equal(mx::remainder(mx::arange(glm_router::experts), Array(41)),
                                      Array(3));
            raw = mx::where(mx::logical_and(mx::expand_dims(nan_rows, 1), mx::expand_dims(nan_cols, 0)),
                            Array(std::numeric_limits<float>::quiet_NaN()), raw);
            auto bias = mx::astype(
                mx::multiply(mx::remainder(mx::arange(glm_router::experts), Array(7)), Array(0.125f)),
                mx::bfloat16);
            mx::eval(raw, bias);
            auto sigmoid = mx::sigmoid(raw);
            auto ref = glm_router::stock_select(sigmoid, sigmoid + mx::astype(bias, mx::float32));
            auto got = fused_select(raw, bias);
            return mx::array_equal(mx::astype(got.ids, mx::uint32), mx::astype(ref.ids, mx::uint32))
                       .item<bool>() &&
                   mx::array_equal(mx::view(got.weights, mx::uint32), mx::view(ref.weights, mx::uint32))
                       .item<bool>();
        } catch (const std::exception& error) {
            std::fprintf(stderr, "vesperforge: GLM prefill router select probe failed: %s\n",
                         error.what());
            return false;
        }
    }();
    return passed;
}

inline thread_local uint64_t fused_select_calls = 0;

inline glm_router::Selection route(const Weights& w, const std::string& name, const Array& x,
                                   std::span<const Span> spans) {
    const auto& gate = w.get(name + ".gate.weight");
    const auto& bias = w.get(name + ".gate.e_score_correction_bias");
    if (fused_select_requested() && fused_select_supported(x, gate, bias) &&
        fused_select_available()) {
        std::vector<Array> logits;
        logits.reserve(spans.size());
        for (const auto& span : spans) {
            logits.push_back(spans.size() == 1
                ? router_logits(x, gate)
                : router_logits(row_slice(x, span.offset, span.offset + span.rows), gate));
        }
        ++fused_select_calls;
        return fused_select(join(std::move(logits)), bias);
    }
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

// One-time warm-up at the end of the first cohort call (the server's warm-up
// request): compiles and probes the kernels a full 4,096-row cohort uses (the
// HC chain at 4,096 and 2,048 rows, the 128-row segmented MoE, the long and
// short pool selectors and the indexed sparse attention) on synthetic inputs,
// so their JIT and probe cost lands in warm-up instead of the first timed
// cohort. Nothing here touches a cache. VESPERFORGE_GLM_PREFILL_PREWARM=0
// turns it off.
inline thread_local bool prewarmed = false;
inline thread_local double prewarm_ms = 0;

inline void prewarm(Weights& w, Parameters& params, bool use_q8, glm_decode_moe::State& state) {
    if (prewarmed) {
        return;
    }
    prewarmed = true;
    if (!glm_mla_decode_sdpa::env_switch("VESPERFORGE_GLM_PREFILL_PREWARM", true) ||
        mx::default_device() != mx::Device::gpu) {
        return;
    }
    const auto start = std::chrono::steady_clock::now();
    try {
        const auto key = [](int seed) { return mx::random::key(0x77313200 + seed); };
        auto normal = [&](mx::Shape shape, int seed, float scale, mx::Dtype dtype) {
            return mx::astype(mx::random::normal(shape, mx::float32, 0.f, scale, key(seed)), dtype);
        };
        const auto dtype = w.get(layer_name(0) + ".input_layernorm.weight").dtype();
        // HC chain.
        for (int rows : {4096, 2048}) {
            const auto mode = glm_hc_prefill::chain_scores(rows);
            const auto prefix = layer_name(0) + ".hc_attn_";
            const auto& norm = w.get(layer_name(0) + ".input_layernorm.weight");
            if (!mode || !glm_hc_prefill::weights_supported(w.get(prefix + "fn"), w.get(prefix + "scale"),
                                                           w.get(prefix + "base"))) {
                continue;
            }
            auto residual = normal({rows, streams, hidden}, 1, 1.f, mx::bfloat16);
            if (!glm_hc_prefill::eligible(residual, norm)) {
                continue;
            }
            const auto& on = glm_hc_prefill::status_slot();
            auto site = glm_hc_prefill::chain(
                residual, normal({rows, hidden}, 2, 1.f, mx::bfloat16),
                mx::full({rows, streams}, 0.5f), mx::full({rows, streams, streams}, 0.25f),
                w.get(prefix + "fn"), fp32(w.get(prefix + "scale")), fp32(w.get(prefix + "base")),
                norm, eps, mode->partitions, mode->stock_tree, on.expand_mode, on.collapse_order);
            mx::eval(site.residual, site.pre.branch, site.pre.post, site.pre.comb);
        }
        // Routed MoE (and its route maps) at a full cohort.
        if (params.experts_ready[3]) {
            constexpr int rows = 4096;
            const auto name = layer_name(3) + ".mlp";
            auto x = normal({rows, hidden}, 3, 1.f, dtype);
            const std::array<cohort::Span, 4> spans{cohort::Span{0, 1024}, cohort::Span{1024, 1024}, cohort::Span{2048, 1024},
                                            cohort::Span{3072, 1024}};
            auto mixed = moe(w, name, x, 3, params.sort_prefill, state, nullptr, use_q8,
                             cohort::route(w, name, x, spans));
            mx::eval(mixed);
        }
        // Long (compact) and short pool selectors and the indexed attention.
        {
            constexpr int rows = 1024;
            auto q = normal({rows, index_heads, index_dim}, 4, 1.f, mx::bfloat16);
            auto weights = normal({rows, index_heads}, 5, 0.1f, mx::bfloat16);
            std::vector<Array> roots;
            const int long_past = 4 * (glm_sparse_nax::max_pools + 256);
            auto long_bank = normal({(long_past + rows) / pool_width, index_dim}, 6, 1.f, mx::bfloat16);
            if (glm_sparse_nax::supports_long_selector(q, weights, long_bank)) {
                auto ids = select_long_nax(q, weights, long_bank, long_past, long_past + rows);
                auto embedded = normal({glm_sparse_nax::q_heads, rows, glm_sparse_nax::latent_width},
                                       7, 1.f, mx::bfloat16);
                auto latent = normal({long_past + rows, glm_sparse_nax::latent_width}, 8, 1.f,
                                     mx::bfloat16);
                if (glm_sparse_nax::supported(embedded, latent)) {
                    roots.push_back(glm_sparse_nax::attention(embedded, latent, ids, long_past,
                                                              0.0625f));
                } else {
                    roots.push_back(ids);
                }
            }
            if (short_select_requested()) {
                const int short_past = 6144;
                const int context = short_past + rows;
                auto short_bank = normal({context / pool_width, index_dim}, 9, 1.f, mx::float32);
                // Compile only: each real (rows, pools) shape is still verified on first use.
                roots.push_back(glm_prefill_select::radix(
                    prefill_negative_pool_scores(q, weights, short_bank), short_past, context));
            }
            mx::eval(roots);
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "vesperforge: GLM prefill prewarm skipped: %s\n", error.what());
    }
    mx::synchronize();
    prewarm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                     .count();
}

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
    PrefillHidden carry{mx::broadcast_to(mx::expand_dims(embedded_all, 1), {total, streams, hidden})};
    const bool timed = phases::enabled();
    std::chrono::steady_clock::time_point cohort_start;
    if (timed) {
        phases::charge(phases::hc, embedded_all);
        phases::ms = {};
        cohort_start = phases::mark;
    }
    for (int i = 0; i < layers; ++i) {
        const auto prefix = layer_name(i);
        hyper_prefill_carry(w, prefix + ".hc_attn_", carry, w.get(prefix + ".input_layernorm.weight"),
            [&](const Array& h) {
                phases::charge(phases::hc, h);
                return sparse(i) ? cohort::mla(w, params, i, h, segments, spans, use_q8)
                                 : cohort::kda(w, params, i, h, segments, spans, use_q8);
            });
        if (i >= 3 && !params.experts_ready[i]) {
            std::vector<Array> roots;
            carry.roots(roots);
            mx::eval(roots);
            stack_experts(w, i);
            params.experts_ready[i] = true;
            if (timed) {
                phases::sync();
                phases::mark = std::chrono::steady_clock::now();
            }
        }
        hyper_prefill_carry(w, prefix + ".hc_ffn_", carry,
            w.get(prefix + ".post_attention_layernorm.weight"), [&](const Array& h) {
                phases::charge(phases::hc, h);
                const auto name = prefix + ".mlp";
                if (i < 3) {
                    auto out = use_q8 ? cohort::mlp_q8(w, name, h) : mlp(w, name, h);
                    phases::charge(phases::dense, out);
                    return out;
                }
                if (timed) {
                    auto selection = cohort::route(w, name, h, spans);
                    phases::charge(phases::router, selection.ids, selection.weights);
                    auto mixed = moe(w, name, h, i, params.sort_prefill,
                                     sessions.front()[i].decode_moe, nullptr, use_q8,
                                     std::move(selection));
                    phases::charge(phases::routed, mixed);
                    if (!use_q8) {
                        return mixed;
                    }
                    auto shared = cohort::mlp_q8(w, name + ".shared_experts", h);
                    phases::charge(phases::shared, shared);
                    return mixed + shared;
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
        carry.roots(pending);
        if (timed) {
            phases::charge_all(phases::hc, pending);
        }
        pipeline.submit(i, i + 1 == layers);
    }
    pipeline.finish();
    prewarm(w, params, use_q8, sessions.front()[3].decode_moe);
    if (timed) {
        const double wall = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - cohort_start).count();
        const int context = segments.front().states[3].latent.size();
        std::fprintf(stderr, "glm_prefill_phases rows=%d segments=%zu sessions=%zu context0=%d wall_ms=%.2f",
                     total, segments.size(), sessions.size(), context, wall);
        for (int k = 0; k < phases::count; ++k) {
            std::fprintf(stderr, " %s=%.2f", phases::names[k], phases::ms[k]);
        }
        std::fprintf(stderr, " prewarm_ms=%.2f short_select=%llu/%llu/%llu\n", prewarm_ms,
                     static_cast<unsigned long long>(short_select_counts.calls),
                     static_cast<unsigned long long>(short_select_counts.verified),
                     static_cast<unsigned long long>(short_select_counts.mismatches));
        prewarm_ms = 0;
    }
    const auto x = carry.value();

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
