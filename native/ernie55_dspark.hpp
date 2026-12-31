#pragma once

// Native 3-stage DSpark speculative drafter for ERNIE 5.5 Flash Preview.
// Reuses vf::ernie55 mHC, Latent MoE MXFP4, grouped WO-A, MultiMax,
// VHA post-mixing, partial interleaved RoPE, and COW HcaSwaRing state.

#include "ernie55_attn.hpp"
#include "ernie55_blocks.hpp"
#include "glm_mmap_embed.hpp"
#include "row_contiguous.hpp"
#include "text_readout.hpp"

#include <mlx/mlx.h>
#include <mlx/primitives.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vf::ernie55 {

// ---------------------------------------------------------------------------
// Weight Structures
// ---------------------------------------------------------------------------

// Per-stage SWA + VHA + grouped WO-A + gated WO-B attention weights for
// model.mtp.{0,1,2}. No compressor and no indexer are used by draft stages.
struct Ernie55DsparkAttnWeights {
    LinearWeight packed_qkv;
    LinearWeight linear_q_down_proj;          // [q_lora_rank, hidden_size]
    Array q_layernorm;                        // [q_lora_rank] BF16
    LinearWeight linear_q_up_proj;            // [num_attention_heads * head_dim, q_lora_rank]
    LinearWeight linear_kv_proj;              // [head_dim, hidden_size]
    Array kv_layernorm;                       // [head_dim] BF16
    Array attn_sink;                          // [num_attention_heads] F32
    Array vha_postmix_U;                      // [num_attention_heads, vha_rank] BF16
    Array vha_postmix_V;                      // [num_attention_heads, vha_rank] BF16
    GroupedLinearWeight linear_o_group_proj;  // [o_groups, o_lora_rank, hca_o_group_in_dim]
    LinearWeight gate_proj;                   // [o_groups * o_lora_rank, q_lora_rank]
    LinearWeight o_proj;                      // [hidden_size, o_groups * o_lora_rank]

    Ernie55DsparkAttnWeights()
        : q_layernorm(Array(0.0f)),
          kv_layernorm(Array(0.0f)),
          attn_sink(Array(0.0f)),
          vha_postmix_U(Array(0.0f)),
          vha_postmix_V(Array(0.0f)) {}

    size_t nbytes() const {
        return packed_qkv.nbytes() + linear_q_down_proj.nbytes() + q_layernorm.nbytes() +
               linear_q_up_proj.nbytes() + linear_kv_proj.nbytes() +
               kv_layernorm.nbytes() + attn_sink.nbytes() +
               vha_postmix_U.nbytes() + vha_postmix_V.nbytes() +
               linear_o_group_proj.nbytes() + gate_proj.nbytes() +
               o_proj.nbytes();
    }
};

// One independent DSpark stage: mHC(SWA+VHA+gated WO) + mHC(Latent MoE MXFP4).
struct Ernie55DsparkStageWeights {
    MhcWeights attn_mhc;
    Array input_layernorm;           // [hidden_size] BF16
    Ernie55DsparkAttnWeights attn;
    MhcWeights mlp_mhc;
    Array post_attention_layernorm;  // [hidden_size] BF16
    LatentMoeWeights moe;

    Ernie55DsparkStageWeights()
        : input_layernorm(Array(0.0f)),
          post_attention_layernorm(Array(0.0f)) {}

    size_t nbytes() const {
        return attn_mhc.nbytes() + input_layernorm.nbytes() + attn.nbytes() +
               mlp_mhc.nbytes() + post_attention_layernorm.nbytes() + moe.nbytes();
    }
};

// Complete 3-stage DSpark weights (model.mtp.*).
// Checkpoint stores markov_w1 in [dspark_markov_rank, vocab_size] layout and
// markov_w2 in [vocab_size, dspark_markov_rank] layout.
struct Ernie55DsparkWeights {
    LinearWeight feature_projection;  // [hidden_size, K * hidden_size]
    Array feature_norm;               // [hidden_size] BF16
    std::vector<Ernie55DsparkStageWeights> stages;
    MhcContractWeights mhc_contract;  // model.mtp.mhc_contract
    Array norm;                       // [hidden_size] BF16
    Array markov_w1;                  // [dspark_markov_rank, vocab_size] BF16
    std::optional<Array> markov_w1_t; // [vocab_size, dspark_markov_rank] BF16 (set by finish_weights)
    LinearWeight markov_w2;           // [vocab_size, dspark_markov_rank] BF16
    LinearWeight confidence_proj;     // [1, hidden_size + dspark_markov_rank] BF16

    Ernie55DsparkWeights()
        : feature_norm(Array(0.0f)),
          norm(Array(0.0f)),
          markov_w1(Array(0.0f)) {}

    void finish_weights() {
        std::vector<Array> roots;
        roots.reserve(stages.size() * 2 + 2);
        mhc_contract.pretranspose(roots);
        if (!markov_w1_t) {
            if (markov_w1.ndim() == 2) {
                if (markov_w1.shape(0) <= 0 || markov_w1.shape(1) <= 0) {
                    throw std::invalid_argument(
                        "Ernie55DsparkWeights::finish_weights: markov_w1 dimensions must be positive");
                }
                markov_w1_t = mx::contiguous(mx::transpose(markov_w1, {1, 0}));
                roots.push_back(*markov_w1_t);
            } else if (markov_w1.ndim() != 0) {
                throw std::invalid_argument(
                    "Ernie55DsparkWeights::finish_weights: markov_w1 must be 2D [rank, vocab_size]");
            }
        }
        for (auto& stage : stages) {
            auto& attn = stage.attn;
            vf::bailing::pack_fp8_parts(attn.packed_qkv,
                                        std::array{&attn.linear_q_down_proj, &attn.linear_kv_proj}, false);
            stage.moe.pack_shared_projections();
            stage.attn_mhc.pretranspose(roots);
            stage.mlp_mhc.pretranspose(roots);
        }
        if (!roots.empty()) {
            mx::eval(roots);
            mx::synchronize();
        }
        mhc_contract.hc_head_fn = Array(0.0f);
        if (markov_w1_t) {
            markov_w1 = Array(0.0f);
        }
        for (auto& stage : stages) {
            stage.attn_mhc.mapping_proj = Array(0.0f);
            stage.mlp_mhc.mapping_proj = Array(0.0f);
        }
    }

    size_t nbytes() const {
        const size_t markov_w1_bytes = markov_w1_t ? markov_w1_t->nbytes() : markov_w1.nbytes();
        size_t total = feature_projection.nbytes() + feature_norm.nbytes() +
                       mhc_contract.nbytes() + norm.nbytes() +
                       markov_w1_bytes + markov_w2.nbytes() +
                       confidence_proj.nbytes();
        for (const auto& s : stages) {
            total += s.nbytes();
        }
        return total;
    }
};

// ---------------------------------------------------------------------------
// Per-Session Committed Context Ring State with COW Mark and Rollback
// ---------------------------------------------------------------------------

struct Ernie55DsparkMark {
    int total_tokens = 0;
    std::vector<HcaSwaMark> stage_marks;
};

struct Ernie55DsparkState {
    int num_stages = 0;
    int sliding_window = 128;
    int ring_slack = kDefaultSwaSlack;
    int head_dim = 512;
    int total_tokens = 0;
    std::vector<HcaSwaRing> stage_rings;

    Ernie55DsparkState() = default;

    explicit Ernie55DsparkState(const Ernie55Config& cfg, int slack = kDefaultSwaSlack)
        : num_stages(cfg.dspark_num_stages),
          sliding_window(cfg.sliding_window),
          ring_slack(std::max(slack, cfg.dspark_block_size + 1)),
          head_dim(cfg.head_dim) {
        if (num_stages < 0 || sliding_window <= 0 || head_dim <= 0) {
            throw std::invalid_argument("Ernie55DsparkState: invalid configuration");
        }
        stage_rings.reserve(static_cast<size_t>(num_stages));
        for (int s = 0; s < num_stages; ++s) {
            stage_rings.emplace_back(sliding_window + ring_slack, sliding_window, head_dim);
        }
    }

    int committed_length() const { return total_tokens; }
    bool is_warm() const { return total_tokens > 0; }

    Ernie55DsparkMark capture_mark() const {
        Ernie55DsparkMark mark;
        mark.total_tokens = total_tokens;
        mark.stage_marks.reserve(stage_rings.size());
        for (const auto& ring : stage_rings) {
            mark.stage_marks.push_back(ring.capture_mark());
        }
        return mark;
    }

    void restore_mark(const Ernie55DsparkMark& mark) {
        if (mark.total_tokens < 0 || mark.stage_marks.size() != stage_rings.size()) {
            throw std::logic_error("Ernie55DsparkState: invalid mark");
        }
        total_tokens = mark.total_tokens;
        for (size_t s = 0; s < stage_rings.size(); ++s) {
            stage_rings[s].restore_mark(mark.stage_marks[s]);
        }
    }

    void truncate(int new_len) {
        if (new_len < 0 || new_len > total_tokens) {
            throw std::logic_error("Ernie55DsparkState: truncate out of range");
        }
        if (new_len == total_tokens) {
            return;
        }
        for (auto& ring : stage_rings) {
            ring.truncate_zero_copy(new_len);
        }
        total_tokens = new_len;
    }

    void collect_roots(std::vector<Array>& out) const {
        for (const auto& ring : stage_rings) {
            ring.collect_roots(out);
        }
    }

    // Advance logical token length for prefill rows guaranteed to be overwritten
    // before the end of a multi-chunk prefill. Keeps COW marks intact.
    void advance_overwritten(int count) {
        if (count <= 0) {
            return;
        }
        for (auto& ring : stage_rings) {
            auto mark = ring.capture_mark();
            mark.length += count;
            ring.restore_mark(mark);
        }
        total_tokens += count;
    }

    void reset() {
        total_tokens = 0;
        for (auto& ring : stage_rings) {
            ring.reset();
        }
    }
};

// ---------------------------------------------------------------------------
// Target Hidden Capture Folding and Context Injection
// ---------------------------------------------------------------------------

// VESPERFORGE_ERNIE55_DSPARK_FUSED=0 disables fused stream-mean folding and
// fused Markov add-MultiMax-readout kernels for stock comparison.
inline bool ernie55_dspark_fused_enabled() {
    const char* value = std::getenv("VESPERFORGE_ERNIE55_DSPARK_FUSED");
    return value == nullptr || std::string_view(value) != "0";
}

// VESPERFORGE_ERNIE55_PREFILL_TAIL_DSPARK=0 disables skipping overwritten
// multi-chunk prefill DSpark captures for stock comparison.
inline bool ernie55_prefill_tail_dspark_enabled() {
    const char* value = std::getenv("VESPERFORGE_ERNIE55_PREFILL_TAIL_DSPARK");
    return value == nullptr || std::string_view(value) != "0";
}

// VESPERFORGE_ERNIE55_DSPARK_COHORT_COMMIT=0 disables multi-lane batched
// DSpark context projection for stock comparison.
inline bool ernie55_dspark_cohort_commit_enabled() {
    const char* value = std::getenv("VESPERFORGE_ERNIE55_DSPARK_COHORT_COMMIT");
    return value == nullptr || std::string_view(value) != "0";
}

// VESPERFORGE_ERNIE55_BATCH_PROPOSE=0 disables multi-lane batched DSpark
// block proposals for stock comparison.
inline bool ernie55_batch_propose_enabled() {
    const char* value = std::getenv("VESPERFORGE_ERNIE55_BATCH_PROPOSE");
    return value == nullptr || std::string_view(value) != "0";
}

// VESPERFORGE_ERNIE55_MARKOV_TOP256=0 disables the 256-group MultiMax shortlist
// and fused Markov step kernels for stock comparison.
inline bool ernie55_markov_top256_enabled() {
    const char* value = std::getenv("VESPERFORGE_ERNIE55_MARKOV_TOP256");
    return value == nullptr || std::string_view(value) != "0";
}

namespace dspark_detail {

inline std::atomic<uint64_t> fold_mean_hits{0};
inline std::atomic<uint64_t> fold_mean_spans_hits{0};
inline std::atomic<uint64_t> concat_taps_hits{0};
inline std::atomic<uint64_t> add_multimax_readout_hits{0};
inline std::atomic<uint64_t> prefill_tail_skipped_rows{0};
inline std::atomic<uint64_t> cohort_commit_hits{0};
inline std::atomic<uint64_t> cohort_shared_fp8_hits{0};
inline std::atomic<uint64_t> markov_w1_t_hits{0};
inline std::atomic<uint64_t> batch_propose_hits{0};
inline std::atomic<uint64_t> markov_shortlist_hits{0};
inline std::atomic<uint64_t> markov_step_hits{0};

inline bool& prewarm_counters_paused() noexcept {
    thread_local bool paused = false;
    return paused;
}

}  // namespace dspark_detail

struct PauseDsparkPrewarmCounters {
    bool saved = dspark_detail::prewarm_counters_paused();
    PauseDsparkPrewarmCounters() noexcept {
        dspark_detail::prewarm_counters_paused() = true;
    }
    ~PauseDsparkPrewarmCounters() noexcept {
        dspark_detail::prewarm_counters_paused() = saved;
    }
};

inline uint64_t dspark_fold_mean_hit_count() noexcept {
    return dspark_detail::fold_mean_hits.load(std::memory_order_relaxed);
}

inline uint64_t dspark_fold_mean_spans_hit_count() noexcept {
    return dspark_detail::fold_mean_spans_hits.load(std::memory_order_relaxed);
}

inline uint64_t dspark_concat_taps_hit_count() noexcept {
    return dspark_detail::concat_taps_hits.load(std::memory_order_relaxed);
}

inline uint64_t dspark_add_multimax_readout_hit_count() noexcept {
    return dspark_detail::add_multimax_readout_hits.load(std::memory_order_relaxed);
}

inline uint64_t dspark_prefill_tail_skipped_rows() noexcept {
    return dspark_detail::prefill_tail_skipped_rows.load(std::memory_order_relaxed);
}

inline uint64_t dspark_cohort_commit_hit_count() noexcept {
    return dspark_detail::cohort_commit_hits.load(std::memory_order_relaxed);
}

inline uint64_t dspark_cohort_shared_fp8_hit_count() noexcept {
    return dspark_detail::cohort_shared_fp8_hits.load(std::memory_order_relaxed);
}

inline uint64_t dspark_markov_w1_t_hit_count() noexcept {
    return dspark_detail::markov_w1_t_hits.load(std::memory_order_relaxed);
}

inline uint64_t dspark_batch_propose_hit_count() noexcept {
    return dspark_detail::batch_propose_hits.load(std::memory_order_relaxed);
}

inline uint64_t dspark_markov_shortlist_hit_count() noexcept {
    return dspark_detail::markov_shortlist_hits.load(std::memory_order_relaxed);
}

inline uint64_t dspark_markov_step_hit_count() noexcept {
    return dspark_detail::markov_step_hits.load(std::memory_order_relaxed);
}

// Fold 4-stream target hidden state [T, hc_mult, D] into [T, D] BF16 using
// left-associative FP32 arithmetic mean: (1 / hc) * (((h0 + h1) + h2) + h3).
inline Array fold_target_streams_mean(const Array& h_streams) {
    if (h_streams.ndim() != 3 || h_streams.shape(1) <= 0) {
        throw std::invalid_argument("fold_target_streams_mean: expected [T, hc_mult, D]");
    }
    const int n = h_streams.shape(0);
    const int hc = h_streams.shape(1);
    const int d = h_streams.shape(2);
    if (n == 0) {
        return mx::zeros({0, d}, mx::bfloat16);
    }
    const size_t total_q =
        (d > 0 && (d % 4) == 0) ? (static_cast<size_t>(n) * static_cast<size_t>(d / 4)) : 0u;
    const size_t grid_x = ((total_q + 255u) / 256u) * 256u;
    if (ernie55_dspark_fused_enabled() &&
        mx::default_device() == mx::Device::gpu &&
        h_streams.dtype() == mx::bfloat16 &&
        h_streams.size() >= 8 &&
        d > 0 && (d % 4) == 0 &&
        is_known_row_contiguous(h_streams) &&
        grid_x > 0 &&
        grid_x <= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        static const auto kernel = vf::metal_kernel(
            "vf_ernie55_fold_streams_mean_v4",
            {"x", "dims", "inv_hc"},
            {"out"},
            R"metal(
            #pragma clang fp reassociate(off) contract(off)
            const uint gid = thread_position_in_grid.x;
            const uint n_rows = uint(dims[0]);
            const uint hc = uint(dims[1]);
            const uint d = uint(dims[2]);
            const uint q_per_row = d / 4u;
            const size_t total_q = size_t(n_rows) * size_t(q_per_row);
            if (size_t(gid) >= total_q) return;
            const size_t row = size_t(gid) / size_t(q_per_row);
            const size_t q = size_t(gid) % size_t(q_per_row);
            const size_t base = row * size_t(hc) * size_t(d) + q * 4ul;
            const packed_bfloat4 v0 = *reinterpret_cast<const device packed_bfloat4*>(x + base);
            float4 acc = float4(float(v0.x), float(v0.y), float(v0.z), float(v0.w));
            for (uint s = 1u; s < hc; ++s) {
                const packed_bfloat4 vs =
                    *reinterpret_cast<const device packed_bfloat4*>(x + base + size_t(s) * size_t(d));
                acc = acc + float4(float(vs.x), float(vs.y), float(vs.z), float(vs.w));
            }
            const float inv = inv_hc[0];
            acc = acc * inv;
            *reinterpret_cast<device packed_bfloat4*>(out + size_t(gid) * 4ul) =
                packed_bfloat4(bfloat(acc.x), bfloat(acc.y), bfloat(acc.z), bfloat(acc.w));
            )metal",
            "",
            false);
        const int32_t dims[] = {n, hc, d};
        const float inv_hc = 1.0f / static_cast<float>(hc);
        dspark_detail::fold_mean_hits.fetch_add(1, std::memory_order_relaxed);
        return kernel(
            {h_streams, Array(dims, {3}, mx::int32), Array(&inv_hc, {1}, mx::float32)},
            {{n, d}},
            {mx::bfloat16},
            {static_cast<int>(grid_x), 1, 1},
            {256, 1, 1},
            {},
            std::nullopt,
            false,
            {})[0];
    }
    Array hf = h_streams.dtype() == mx::float32 ? h_streams : mx::astype(h_streams, mx::float32);
    Array acc = mx::squeeze(mx::slice(hf, {0, 0, 0}, {n, 1, d}), 1);
    for (int s = 1; s < hc; ++s) {
        acc = mx::add(acc, mx::squeeze(mx::slice(hf, {0, s, 0}, {n, s + 1, d}), 1));
    }
    const float inv_hc = 1.0f / static_cast<float>(hc);
    return mx::astype(mx::multiply(acc, Array(inv_hc, mx::float32)), mx::bfloat16);
}

struct DsparkRowSpan {
    int start = 0;
    int count = 0;
};

// Fold up to 4 row spans of a 4-stream target hidden state [N, hc_mult, D]
// directly into a compact [total_keep, D] BF16 tensor in one GPU pass without
// reading discarded prefix rows.
inline Array fold_target_streams_mean_spans(const Array& h_streams,
                                            std::span<const DsparkRowSpan> spans) {
    if (h_streams.ndim() != 3 || h_streams.shape(1) <= 0) {
        throw std::invalid_argument("fold_target_streams_mean_spans: expected [T, hc_mult, D]");
    }
    const int n = h_streams.shape(0);
    const int hc = h_streams.shape(1);
    const int d = h_streams.shape(2);
    std::vector<DsparkRowSpan> active;
    active.reserve(spans.size());
    int total_keep = 0;
    for (const auto& sp : spans) {
        if (sp.start < 0 || sp.count < 0 || sp.start > n || sp.count > n - sp.start) {
            throw std::out_of_range("fold_target_streams_mean_spans: span out of range");
        }
        if (sp.count > 0) {
            active.push_back(sp);
            total_keep += sp.count;
        }
    }
    if (total_keep == 0) {
        return mx::zeros({0, d}, mx::bfloat16);
    }
    const size_t total_q =
        (d > 0 && (d % 4) == 0) ? (static_cast<size_t>(total_keep) * static_cast<size_t>(d / 4)) : 0u;
    const size_t grid_x = ((total_q + 255u) / 256u) * 256u;
    const size_t out_numel = static_cast<size_t>(total_keep) * static_cast<size_t>(d);
    if (ernie55_dspark_fused_enabled() &&
        mx::default_device() == mx::Device::gpu &&
        h_streams.dtype() == mx::bfloat16 &&
        h_streams.size() >= 8 &&
        out_numel >= 8 &&
        d > 0 && (d % 4) == 0 &&
        active.size() <= 4 &&
        is_known_row_contiguous(h_streams) &&
        grid_x > 0 &&
        grid_x <= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        static const auto kernel = vf::metal_kernel(
            "vf_ernie55_fold_streams_mean_spans_v4",
            {"x", "span_meta", "inv_hc"},
            {"out"},
            R"metal(
            #pragma clang fp reassociate(off) contract(off)
            const uint gid = thread_position_in_grid.x;
            const uint total_keep = uint(span_meta[0]);
            const uint hc = uint(span_meta[1]);
            const uint d = uint(span_meta[2]);
            const uint q_per_row = d / 4u;
            const size_t total_q = size_t(total_keep) * size_t(q_per_row);
            if (size_t(gid) >= total_q) return;
            const uint out_row = uint(size_t(gid) / size_t(q_per_row));
            const size_t q = size_t(gid) % size_t(q_per_row);
            uint src_row = 0u;
            if (out_row < uint(span_meta[8])) {
                src_row = uint(span_meta[4]) + out_row;
            } else if (out_row < uint(span_meta[9])) {
                src_row = uint(span_meta[5]) + (out_row - uint(span_meta[8]));
            } else if (out_row < uint(span_meta[10])) {
                src_row = uint(span_meta[6]) + (out_row - uint(span_meta[9]));
            } else {
                src_row = uint(span_meta[7]) + (out_row - uint(span_meta[10]));
            }
            const size_t base = size_t(src_row) * size_t(hc) * size_t(d) + q * 4ul;
            const packed_bfloat4 v0 = *reinterpret_cast<const device packed_bfloat4*>(x + base);
            float4 acc = float4(float(v0.x), float(v0.y), float(v0.z), float(v0.w));
            for (uint s = 1u; s < hc; ++s) {
                const packed_bfloat4 vs =
                    *reinterpret_cast<const device packed_bfloat4*>(x + base + size_t(s) * size_t(d));
                acc = acc + float4(float(vs.x), float(vs.y), float(vs.z), float(vs.w));
            }
            const float inv = inv_hc[0];
            acc = acc * inv;
            *reinterpret_cast<device packed_bfloat4*>(out + size_t(gid) * 4ul) =
                packed_bfloat4(bfloat(acc.x), bfloat(acc.y), bfloat(acc.z), bfloat(acc.w));
            )metal",
            "",
            false);
        int32_t span_meta[12] = {
            total_keep, hc, d, static_cast<int32_t>(active.size()),
            0, 0, 0, 0,
            total_keep, total_keep, total_keep, total_keep};
        int cum = 0;
        for (size_t k = 0; k < active.size(); ++k) {
            span_meta[4 + k] = active[k].start;
            cum += active[k].count;
            span_meta[8 + k] = cum;
        }
        const float inv = 1.0f / static_cast<float>(hc);
        const float inv_buf[8] = {inv, inv, inv, inv, inv, inv, inv, inv};
        if (!dspark_detail::prewarm_counters_paused()) {
            dspark_detail::fold_mean_spans_hits.fetch_add(1, std::memory_order_relaxed);
        }
        return kernel(
            {h_streams, Array(span_meta, {12}, mx::int32), Array(inv_buf, {8}, mx::float32)},
            {{total_keep, d}},
            {mx::bfloat16},
            {static_cast<int>(grid_x), 1, 1},
            {256, 1, 1},
            {},
            std::nullopt,
            false,
            {})[0];
    }
    const float inv_hc = 1.0f / static_cast<float>(hc);
    std::vector<Array> parts;
    parts.reserve(active.size());
    for (const auto& sp : active) {
        Array sub = mx::slice(h_streams, {sp.start, 0, 0}, {sp.start + sp.count, hc, d});
        Array hf = sub.dtype() == mx::float32 ? sub : mx::astype(sub, mx::float32);
        Array acc = mx::squeeze(mx::slice(hf, {0, 0, 0}, {sp.count, 1, d}), 1);
        for (int s = 1; s < hc; ++s) {
            acc = mx::add(acc, mx::squeeze(mx::slice(hf, {0, s, 0}, {sp.count, s + 1, d}), 1));
        }
        parts.push_back(mx::astype(mx::multiply(acc, Array(inv_hc, mx::float32)), mx::bfloat16));
    }
    return parts.size() == 1 ? parts.front() : mx::concatenate(parts, 0);
}

// Concatenate 3 compact target tap tensors [N, D] BF16 horizontally into [N, 3*D] BF16
// in one coalesced GPU pass.
inline Array concat_target_taps_bf16(const Array& t0, const Array& t1, const Array& t2) {
    if (t0.ndim() != 2 || t1.ndim() != 2 || t2.ndim() != 2 ||
        t0.shape() != t1.shape() || t0.shape() != t2.shape()) {
        throw std::invalid_argument("concat_target_taps_bf16: expected 3 matching 2D tensors");
    }
    const int n = t0.shape(0);
    const int d = t0.shape(1);
    if (n == 0) {
        return mx::zeros({0, 3 * d}, mx::bfloat16);
    }
    const size_t total_q =
        (d > 0 && (d % 4) == 0) ? (static_cast<size_t>(n) * static_cast<size_t>(d / 4)) : 0u;
    const size_t grid_x = ((total_q + 255u) / 256u) * 256u;
    if (ernie55_dspark_fused_enabled() &&
        mx::default_device() == mx::Device::gpu &&
        t0.dtype() == mx::bfloat16 &&
        t1.dtype() == mx::bfloat16 &&
        t2.dtype() == mx::bfloat16 &&
        t0.size() >= 8 && t1.size() >= 8 && t2.size() >= 8 &&
        d > 0 && (d % 4) == 0 &&
        is_known_row_contiguous(t0) &&
        is_known_row_contiguous(t1) &&
        is_known_row_contiguous(t2) &&
        grid_x > 0 &&
        grid_x <= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        static const auto kernel = vf::metal_kernel(
            "vf_ernie55_concat_target_taps3_bf16_v4",
            {"t0", "t1", "t2", "dims"},
            {"out"},
            R"metal(
            const uint gid = thread_position_in_grid.x;
            const uint n_rows = uint(dims[0]);
            const uint d = uint(dims[1]);
            const uint q_per_row = d / 4u;
            const size_t total_q = size_t(n_rows) * size_t(q_per_row);
            if (size_t(gid) >= total_q) return;
            const size_t row = size_t(gid) / size_t(q_per_row);
            const size_t q = size_t(gid) % size_t(q_per_row);
            const size_t in_off = row * size_t(d) + q * 4ul;
            const size_t out_row = row * size_t(d) * 3ul + q * 4ul;
            const packed_bfloat4 v0 = *reinterpret_cast<const device packed_bfloat4*>(t0 + in_off);
            const packed_bfloat4 v1 = *reinterpret_cast<const device packed_bfloat4*>(t1 + in_off);
            const packed_bfloat4 v2 = *reinterpret_cast<const device packed_bfloat4*>(t2 + in_off);
            *reinterpret_cast<device packed_bfloat4*>(out + out_row) = v0;
            *reinterpret_cast<device packed_bfloat4*>(out + out_row + size_t(d)) = v1;
            *reinterpret_cast<device packed_bfloat4*>(out + out_row + size_t(d) * 2ul) = v2;
            )metal",
            "",
            false);
        const int32_t dims[8] = {n, d, 0, 0, 0, 0, 0, 0};
        if (!dspark_detail::prewarm_counters_paused()) {
            dspark_detail::concat_taps_hits.fetch_add(1, std::memory_order_relaxed);
        }
        return kernel(
            {t0, t1, t2, Array(dims, {8}, mx::int32)},
            {{n, 3 * d}},
            {mx::bfloat16},
            {static_cast<int>(grid_x), 1, 1},
            {256, 1, 1},
            {},
            std::nullopt,
            false,
            {})[0];
    }
    return mx::concatenate({t0, t1, t2}, 1);
}

// Fuses row_base + bias, MultiMax shaping, and finite lowest-ID argmax readout
// into one two-pass GPU reduction without writing intermediate vocab tensors.
inline Array dspark_add_multimax_readout(const Array& row_base,
                                         const Array& bias,
                                         const MultiMaxWeights& multimax) {
    auto stock = [&]() {
        return vf::verify_readout(multimax_apply(mx::add(row_base, bias), multimax));
    };
    const bool ranges_dtype_ok =
        multimax.ranges.dtype() == mx::float32 || multimax.ranges.dtype() == mx::bfloat16;
    const bool ts_dtype_ok =
        multimax.ts.dtype() == mx::float32 || multimax.ts.dtype() == mx::bfloat16;
    if (!ernie55_dspark_fused_enabled() ||
        mx::default_device() != mx::Device::gpu ||
        row_base.ndim() != 2 || bias.ndim() != 2 ||
        row_base.shape() != bias.shape() ||
        row_base.dtype() != mx::float32 || bias.dtype() != mx::float32 ||
        multimax.ranges.size() != 4 || multimax.ts.size() != 4 ||
        !ranges_dtype_ok || !ts_dtype_ok) {
        return stock();
    }
    const int lanes = row_base.shape(0);
    const int vocab = row_base.shape(1);
    if (lanes < 1 || vocab < 8 ||
        !is_known_row_contiguous(row_base) ||
        !is_known_row_contiguous(bias) ||
        !is_known_row_contiguous(multimax.ranges) ||
        !is_known_row_contiguous(multimax.ts)) {
        return stock();
    }
    constexpr int chunks = 64;
    constexpr int threads = 256;
    static const auto part_kernel = vf::metal_kernel(
        "vf_ernie55_dspark_add_mm_readout_p1",
        {"base_in", "bias_in", "ranges", "ts"},
        {"p_max", "p_idx", "p_ok"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint chunk = threadgroup_position_in_grid.x;
        const uint lane = threadgroup_position_in_grid.y;
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint sl = thread_index_in_simdgroup;
        const size_t base = size_t(lane) * size_t(V);
        const uint span = (uint(V) + CHUNKS - 1u) / CHUNKS;
        const uint begin = chunk * span;
        const uint end = metal::min(uint(V), begin + span);
        const float r0 = float(ranges[0]);
        const float r1 = float(ranges[1]);
        const float r2 = float(ranges[2]);
        const float r3 = float(ranges[3]);
        const float t0 = float(ts[0]);
        const float t1 = float(ts[1]);
        const float t2 = float(ts[2]);
        const float t3 = float(ts[3]);
        float m = 0.0f;
        uint best = 0xffffffffu;
        uint ok = 1u;
        for (uint col = begin + tid; col < end; col += TPG) {
            const float l = base_in[base + size_t(col)] + bias_in[base + size_t(col)];
            const float d0 = max(r0 - l, 0.0f);
            const float d1 = max(l - r1, 0.0f);
            const float d2 = max(r2 - l, 0.0f);
            const float d3 = max(l - r3, 0.0f);
            float v = l + t0 * d0;
            v = v + t1 * d1;
            v = v + t2 * (d2 * d2);
            v = v + t3 * (d3 * d3);
            const bool finite = (as_type<uint>(v) & 0x7f800000u) != 0x7f800000u;
            ok &= uint(finite);
            if (finite && (best == 0xffffffffu || v > m)) {
                m = v;
                best = col;
            }
        }
        for (uint offset = 16u; offset > 0u; offset >>= 1u) {
            const float om = simd_shuffle_down(m, offset);
            const uint ob = simd_shuffle_down(best, offset);
            if (ob != 0xffffffffu && (best == 0xffffffffu || om > m || (om == m && ob < best))) {
                m = om;
                best = ob;
            }
            ok &= simd_shuffle_down(ok, offset);
        }
        threadgroup float sm[8];
        threadgroup uint sb[8];
        threadgroup uint so[8];
        if (sl == 0u) {
            sm[sg] = m;
            sb[sg] = best;
            so[sg] = ok;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float bm = sm[0];
            uint bi = sb[0];
            uint bo = so[0];
            for (uint s = 1u; s < 8u; ++s) {
                bo &= so[s];
                if (sb[s] != 0xffffffffu && (bi == 0xffffffffu || sm[s] > bm || (sm[s] == bm && sb[s] < bi))) {
                    bm = sm[s];
                    bi = sb[s];
                }
            }
            const size_t out_i = size_t(lane) * size_t(CHUNKS) + size_t(chunk);
            p_max[out_i] = bm;
            p_idx[out_i] = bi;
            p_ok[out_i] = bo;
        }
        )metal",
        "",
        false);
    static const auto fin_kernel = vf::metal_kernel(
        "vf_ernie55_dspark_add_mm_readout_p2",
        {"p_max", "p_idx", "p_ok"},
        {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint lane = threadgroup_position_in_grid.y;
        const uint tid = thread_position_in_threadgroup.x;
        const size_t base = size_t(lane) * size_t(CHUNKS);
        threadgroup float sm[64];
        threadgroup uint sb[64];
        threadgroup uint so[64];
        sm[tid] = p_max[base + size_t(tid)];
        sb[tid] = p_idx[base + size_t(tid)];
        so[tid] = p_ok[base + size_t(tid)];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float bm = sm[0];
            uint bi = sb[0];
            uint bo = so[0];
            for (uint c = 1u; c < CHUNKS; ++c) {
                bo &= so[c];
                if (sb[c] != 0xffffffffu && (bi == 0xffffffffu || sm[c] > bm || (sm[c] == bm && sb[c] < bi))) {
                    bm = sm[c];
                    bi = sb[c];
                }
            }
            out[size_t(lane) * 2ul + 0ul] = bo;
            out[size_t(lane) * 2ul + 1ul] = (bi == 0xffffffffu) ? 0u : bi;
        }
        )metal",
        "",
        false);
    dspark_detail::add_multimax_readout_hits.fetch_add(1, std::memory_order_relaxed);
    auto parts = part_kernel(
        {row_base, bias, multimax.ranges, multimax.ts},
        {{lanes, chunks}, {lanes, chunks}, {lanes, chunks}},
        {mx::float32, mx::uint32, mx::uint32},
        {chunks * threads, lanes, 1},
        {threads, 1, 1},
        {{"V", vocab}, {"CHUNKS", chunks}, {"TPG", threads}},
        std::nullopt,
        false,
        {});
    return fin_kernel(
        parts,
        {{lanes, 2}},
        {mx::uint32},
        {chunks, lanes, 1},
        {chunks, 1, 1},
        {{"CHUNKS", chunks}},
        std::nullopt,
        false,
        {})[0];
}

// Shared Metal helpers for exact dense_rows-order BF16 dot products and
// piecewise-quadratic MultiMax evaluation and closed-form interval upper bounds.
inline const std::string& dspark_markov_metal_header() {
    static const std::string header = R"metal(
inline bool mm_is_finite(float x) {
    return (as_type<uint>(x) & 0x7f800000u) != 0x7f800000u;
}

inline float4 mm_read_bf16_quad(const device bfloat16_t* p) {
    const ushort4 words = ushort4(*reinterpret_cast<const device packed_ushort4*>(p));
    return as_type<float4>(uint4(words) << 16);
}

inline float mm_accumulate_quad(float acc, float4 x, float4 w) {
    acc += x.x * w.x;
    acc += x.y * w.y;
    acc += x.z * w.z;
    acc += x.w * w.w;
    return acc;
}

inline float mm_add2_exact(float a, float b) {
#pragma clang fp reassociate(off) contract(off)
    return a + b;
}

inline float mm_eval_exact(float l,
                           float r0, float r1, float r2, float r3,
                           float t0, float t1, float t2, float t3) {
#pragma clang fp reassociate(off) contract(off)
    const float d0 = max(r0 - l, 0.0f);
    const float d1 = max(l - r1, 0.0f);
    const float d2 = max(r2 - l, 0.0f);
    const float d3 = max(l - r3, 0.0f);
    float v = l + t0 * d0;
    v = v + t1 * d1;
    v = v + t2 * (d2 * d2);
    v = v + t3 * (d3 * d3);
    return v;
}

inline float mm_interval_upper_bound(float a_lo, float b_hi,
                                     float r0, float r1, float r2, float r3,
                                     float t0, float t1, float t2, float t3) {
#pragma clang fp reassociate(off) contract(off)
    if (!mm_is_finite(a_lo) || !mm_is_finite(b_hi) || !(a_lo <= b_hi)) {
        return INFINITY;
    }
    float b0 = r0, b1 = r1, b2 = r2, b3 = r3;
    if (b0 > b1) { float tmp = b0; b0 = b1; b1 = tmp; }
    if (b2 > b3) { float tmp = b2; b2 = b3; b3 = tmp; }
    if (b0 > b2) { float tmp = b0; b0 = b2; b2 = tmp; }
    if (b1 > b3) { float tmp = b1; b1 = b3; b3 = tmp; }
    if (b1 > b2) { float tmp = b1; b1 = b2; b2 = tmp; }

    float ub = max(mm_eval_exact(a_lo, r0, r1, r2, r3, t0, t1, t2, t3),
                   mm_eval_exact(b_hi, r0, r1, r2, r3, t0, t1, t2, t3));
    if (b0 > a_lo && b0 < b_hi) ub = max(ub, mm_eval_exact(b0, r0, r1, r2, r3, t0, t1, t2, t3));
    if (b1 > a_lo && b1 < b_hi) ub = max(ub, mm_eval_exact(b1, r0, r1, r2, r3, t0, t1, t2, t3));
    if (b2 > a_lo && b2 < b_hi) ub = max(ub, mm_eval_exact(b2, r0, r1, r2, r3, t0, t1, t2, t3));
    if (b3 > a_lo && b3 < b_hi) ub = max(ub, mm_eval_exact(b3, r0, r1, r2, r3, t0, t1, t2, t3));

    const float lo_arr[5] = {a_lo, b0, b1, b2, b3};
    const float hi_arr[5] = {b0, b1, b2, b3, b_hi};
    #pragma unroll
    for (int m = 0; m < 5; ++m) {
        const float seg_lo = max(a_lo, lo_arr[m]);
        const float seg_hi = min(b_hi, hi_arr[m]);
        if (seg_lo < seg_hi) {
            const bool c0 = (m == 0) ? true : (m == 4 ? false : (hi_arr[m] <= r0));
            const bool c1 = (m == 0) ? false : (m == 4 ? true : (lo_arr[m] >= r1));
            const bool c2 = (m == 0) ? true : (m == 4 ? false : (hi_arr[m] <= r2));
            const bool c3 = (m == 0) ? false : (m == 4 ? true : (lo_arr[m] >= r3));
            const float alpha = (c2 ? t2 : 0.0f) + (c3 ? t3 : 0.0f);
            if (alpha < 0.0f) {
                const float beta = 1.0f - (c0 ? t0 : 0.0f) + (c1 ? t1 : 0.0f)
                                   - (c2 ? (2.0f * t2 * r2) : 0.0f)
                                   - (c3 ? (2.0f * t3 * r3) : 0.0f);
                const float l_star = -beta / (2.0f * alpha);
                if (mm_is_finite(l_star) && l_star > seg_lo && l_star < seg_hi) {
                    ub = max(ub, mm_eval_exact(l_star, r0, r1, r2, r3, t0, t1, t2, t3));
                }
            }
        }
    }

    const float d0_max = max(r0 - a_lo, 0.0f);
    const float d1_max = max(b_hi - r1, 0.0f);
    const float d2_max = max(r2 - a_lo, 0.0f);
    const float d3_max = max(b_hi - r3, 0.0f);
    const float mag = max(fabs(a_lo), fabs(b_hi))
                    + fabs(t0) * d0_max
                    + fabs(t1) * d1_max
                    + fabs(t2) * (d2_max * d2_max)
                    + fabs(t3) * (d3_max * d3_max);
    if (!mm_is_finite(ub) || !mm_is_finite(mag)) {
        return INFINITY;
    }
    const float slack = mag * 1.0e-5f + 1.0e-6f;
    const float out_ub = ub + slack;
    return mm_is_finite(out_ub) ? out_ub : INFINITY;
}
)metal";
    return header;
}

// Cache per-group maximum L2 row norms [256] of markov_w2 [vocab, rank] BF16.
// Weak pointer ownership keeps the 1 KiB table tied to immutable weights without
// holding the weight allocation alive.
inline Array ernie55_markov_group_row_norms(const Array& markov_w2) {
    struct CacheEntry {
        std::weak_ptr<void> owner;
        int64_t offset = 0;
        int vocab = 0;
        int rank = 0;
        std::optional<Array> norms;
    };
    static std::mutex mu;
    static CacheEntry cache;

    const Array w2_c = is_known_row_contiguous(markov_w2) ? markov_w2 : mx::contiguous(markov_w2);
    const int vocab = w2_c.shape(0);
    const int rank = w2_c.shape(1);
    {
        std::lock_guard<std::mutex> lock(mu);
        if (cache.norms.has_value()) {
            if (auto owner = cache.owner.lock();
                owner && owner.get() == w2_c.data_shared_ptr().get() &&
                cache.offset == w2_c.offset() &&
                cache.vocab == vocab && cache.rank == rank) {
                return *cache.norms;
            }
        }
    }

    constexpr int groups = 256;
    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_markov_group_norms",
        {"weights", "dims"},
        {"out"},
        R"metal(
        const uint vocab = uint(dims[0]);
        const uint rank = uint(dims[1]);
        const uint group = threadgroup_position_in_grid.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint begin = uint(size_t(group) * size_t(vocab) / 256u);
        const uint end = uint(size_t(group + 1u) * size_t(vocab) / 256u);
        float hi = 0.0f;
        for (uint row = begin + sg; row < end; row += 8u) {
            const device bfloat16_t* w_row = weights + size_t(row) * size_t(rank);
            float partial = 0.0f;
            for (uint k = lane * 4u; k < rank; k += 128u) {
                const float4 q = mm_read_bf16_quad(w_row + size_t(k));
                partial += dot(q, q);
            }
            const float norm2 = simd_sum(partial);
            const bool fin = mm_is_finite(norm2);
            hi = max(hi, fin ? norm2 : INFINITY);
        }
        threadgroup float maxima[8];
        if (lane == 0u) maxima[sg] = hi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            hi = simd_max(lane < 8u ? maxima[lane] : 0.0f);
            if (lane == 0u) {
                out[group] = mm_is_finite(hi) ? (sqrt(hi) + 4.0e-18f) : INFINITY;
            }
        }
        )metal",
        dspark_markov_metal_header(),
        false);

    const int32_t dims_buf[] = {vocab, rank};
    Array norms = kernel(
        {w2_c, Array(dims_buf, {2}, mx::int32)},
        {{groups}},
        {mx::float32},
        {groups * 256, 1, 1},
        {256, 1, 1},
        {},
        std::nullopt,
        false,
        {})[0];
    mx::eval(norms);
    if (auto ptr = w2_c.data_shared_ptr()) {
        std::lock_guard<std::mutex> lock(mu);
        cache = {ptr, w2_c.offset(), vocab, rank, norms};
    }
    return norms;
}

struct Ernie55MarkovShortlist {
    Array cand_ids;       // [rows, 256] uint32
    Array g_stats;        // [rows, 256, 2] float32 {g_2nd_max_base, g_min_base}
    Array g_finite;       // [rows, 256] uint32
    Array group_w2_norm;  // [256] float32
    Array base_logits;    // [rows, base_stride] float32 (zero-copy row-contiguous view)
    Array ranges;         // [4] F32/BF16 row-contiguous
    Array ts;             // [4] F32/BF16 row-contiguous
    int vocab = 0;
    int rank = 0;
    int base_stride = 0;
};

// Build 256-group MultiMax shortlist over base_logits once before the serial Markov loop.
inline std::optional<Ernie55MarkovShortlist> ernie55_markov_shortlist_init(
    const Array& base_logits,
    const Array& markov_w2,
    const MultiMaxWeights& multimax) {
    const bool ranges_ok =
        multimax.ranges.dtype() == mx::float32 || multimax.ranges.dtype() == mx::bfloat16;
    const bool ts_ok =
        multimax.ts.dtype() == mx::float32 || multimax.ts.dtype() == mx::bfloat16;
    if (!ernie55_dspark_fused_enabled() ||
        !ernie55_markov_top256_enabled() ||
        mx::default_device() != mx::Device::gpu ||
        base_logits.ndim() != 2 || markov_w2.ndim() != 2 ||
        base_logits.dtype() != mx::float32 || markov_w2.dtype() != mx::bfloat16 ||
        multimax.ranges.size() != 4 || multimax.ts.size() != 4 ||
        !ranges_ok || !ts_ok) {
        return std::nullopt;
    }
    const int rows = base_logits.shape(0);
    const int vocab = markov_w2.shape(0);
    const int rank = markov_w2.shape(1);
    if (rows <= 0 || vocab < 256 || rank < 4 || (rank % 4) != 0 ||
        base_logits.shape(1) < vocab) {
        return std::nullopt;
    }

    Array base_c = is_known_row_contiguous(base_logits) ? base_logits : mx::contiguous(base_logits);
    Array ranges_c = is_known_row_contiguous(multimax.ranges)
        ? multimax.ranges
        : mx::contiguous(multimax.ranges);
    Array ts_c = is_known_row_contiguous(multimax.ts)
        ? multimax.ts
        : mx::contiguous(multimax.ts);
    Array group_norms = ernie55_markov_group_row_norms(markov_w2);

    static const auto init_kernel = vf::metal_kernel(
        "vf_ernie55_markov_shortlist_init",
        {"base", "ranges", "ts", "dims"},
        {"cand_ids", "g_stats", "g_finite"},
        R"metal(
        const uint vocab = uint(dims[0]);
        const uint base_stride = uint(dims[1]);
        const uint row = threadgroup_position_in_grid.y;
        const uint g = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint begin = uint(size_t(g) * size_t(vocab) / 256u);
        const uint end = uint(size_t(g + 1u) * size_t(vocab) / 256u);
        const device float* logits = base + size_t(row) * size_t(base_stride);
        const float r0 = float(ranges[0]);
        const float r1 = float(ranges[1]);
        const float r2 = float(ranges[2]);
        const float r3 = float(ranges[3]);
        const float t0 = float(ts[0]);
        const float t1 = float(ts[1]);
        const float t2 = float(ts[2]);
        const float t3 = float(ts[3]);

        float best_fv = -INFINITY;
        uint best_id = 0xffffffffu;
        float b_max1 = -INFINITY;
        uint b_max1_id = 0xffffffffu;
        float b_max2 = -INFINITY;
        float b_min1 = INFINITY;
        uint b_min1_id = 0xffffffffu;
        float b_min2 = INFINITY;
        uint fin = 1u;

        for (uint id = begin + lane; id < end; id += 32u) {
            const float b = logits[id];
            const bool b_fin = mm_is_finite(b);
            fin &= uint(b_fin);
            const float fv = mm_eval_exact(b, r0, r1, r2, r3, t0, t1, t2, t3);
            if (mm_is_finite(fv) &&
                (best_id == 0xffffffffu || fv > best_fv || (fv == best_fv && id < best_id))) {
                best_fv = fv;
                best_id = id;
            }
            if (b_fin) {
                if (b_max1_id == 0xffffffffu || b > b_max1) {
                    b_max2 = b_max1;
                    b_max1 = b;
                    b_max1_id = id;
                } else if (b > b_max2) {
                    b_max2 = b;
                }
                if (b_min1_id == 0xffffffffu || b < b_min1) {
                    b_min2 = b_min1;
                    b_min1 = b;
                    b_min1_id = id;
                } else if (b < b_min2) {
                    b_min2 = b;
                }
            }
        }

        float r_fv = best_fv;
        uint r_id = best_id;
        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float o_fv = simd_shuffle_down(r_fv, off);
            const uint o_id = simd_shuffle_down(r_id, off);
            if (o_id != 0xffffffffu &&
                (r_id == 0xffffffffu || o_fv > r_fv || (o_fv == r_fv && o_id < r_id))) {
                r_fv = o_fv;
                r_id = o_id;
            }
        }
        uint cand = simd_broadcast(r_id, 0u);
        if (cand == 0xffffffffu) {
            cand = begin;
        }
        const float om_max = (b_max1_id == cand) ? b_max2 : b_max1;
        const float om_min = (b_min1_id == cand) ? b_min2 : b_min1;
        const float g_2nd = simd_max(om_max);
        const float g_min = simd_min(om_min);
        const uint g_fin = simd_min(fin);

        if (lane == 0u) {
            const size_t idx = size_t(row) * 256ul + size_t(g);
            cand_ids[idx] = cand;
            g_stats[idx * 2ul + 0ul] = g_2nd;
            g_stats[idx * 2ul + 1ul] = g_min;
            g_finite[idx] = g_fin;
        }
        )metal",
        dspark_markov_metal_header(),
        false);

    const int base_stride = base_c.shape(1);
    const int32_t dims_buf[] = {vocab, base_stride};
    dspark_detail::markov_shortlist_hits.fetch_add(1, std::memory_order_relaxed);
    auto out = init_kernel(
        {base_c, ranges_c, ts_c, Array(dims_buf, {2}, mx::int32)},
        {{rows, 256}, {rows, 256, 2}, {rows, 256}},
        {mx::uint32, mx::float32, mx::uint32},
        {256 * 32, rows, 1},
        {128, 1, 1},
        {},
        std::nullopt,
        false,
        {});
    return Ernie55MarkovShortlist{
        std::move(out[0]),
        std::move(out[1]),
        std::move(out[2]),
        std::move(group_norms),
        std::move(base_c),
        std::move(ranges_c),
        std::move(ts_c),
        vocab,
        rank,
        base_stride};
}

struct Ernie55MarkovStepResult {
    Array readout;   // [lanes, 2] uint32 {ok, best_id}
    Array next_tok;  // [lanes] int32
};

// Run one Markov step with 256-group MultiMax interval-upper-bound certification
// and dense_rows-order fused fallback over only unpruned groups.
inline Ernie55MarkovStepResult ernie55_markov_step_fused(
    const Ernie55MarkovShortlist& shortlist,
    const Array& embed_table,
    const Array& markov_w2,
    const Array& embed_idx,
    const Array& row_idx) {
    const int lanes = embed_idx.shape(0);
    if (lanes <= 0 || lanes > 4) {
        throw std::invalid_argument("ernie55_markov_step_fused: lanes must be in [1, 4]");
    }
    Array embed_c = is_known_row_contiguous(embed_table) ? embed_table : mx::contiguous(embed_table);
    Array w2_c = is_known_row_contiguous(markov_w2) ? markov_w2 : mx::contiguous(markov_w2);
    Array eidx_c = is_known_row_contiguous(embed_idx) ? embed_idx : mx::contiguous(embed_idx);
    Array ridx_c = is_known_row_contiguous(row_idx) ? row_idx : mx::contiguous(row_idx);

    static const auto cand_kernel = vf::metal_kernel(
        "vf_ernie55_markov_candidate",
        {"base", "embed", "w2", "embed_idx", "row_idx",
         "cand_ids", "g_stats", "g_finite", "group_w2_norm",
         "ranges", "ts", "dims"},
        {"cand_winner", "unpruned_mask"},
        R"metal(
        const uint vocab = uint(dims[0]);
        const uint rank = uint(dims[1]);
        const uint base_stride = uint(dims[2]);
        const int embed_rows = dims[3];
        const uint w = threadgroup_position_in_grid.y;
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lid = thread_index_in_simdgroup;

        const uint row = uint(row_idx[w]);
        const int raw_tok = embed_idx[w];
        const bool tok_valid = (raw_tok >= 0 && raw_tok < embed_rows);
        const uint safe_tok = tok_valid ? uint(raw_tok) : 0u;
        const device bfloat16_t* e_row = embed + size_t(safe_tok) * size_t(rank);
        const device float* base_row = base + size_t(row) * size_t(base_stride);

        const float r0 = float(ranges[0]);
        const float r1 = float(ranges[1]);
        const float r2 = float(ranges[2]);
        const float r3 = float(ranges[3]);
        const float t0 = float(ts[0]);
        const float t1 = float(ts[1]);
        const float t2 = float(ts[2]);
        const float t3 = float(ts[3]);
        const bool mm_fin = mm_is_finite(r0) && mm_is_finite(r1) && mm_is_finite(r2) && mm_is_finite(r3) &&
                            mm_is_finite(t0) && mm_is_finite(t1) && mm_is_finite(t2) && mm_is_finite(t3);

        float e_norm2_part = 0.0f;
        for (uint k = lid * 4u; k < rank; k += 128u) {
            const float4 q = mm_read_bf16_quad(e_row + size_t(k));
            e_norm2_part += dot(q, q);
        }
        const float e_norm2 = simd_sum(e_norm2_part);
        const bool e_fin = mm_is_finite(e_norm2);

        float best_val = -INFINITY;
        uint best_id = 0xffffffffu;
        uint cand_ok = uint(tok_valid && e_fin && mm_fin);

        for (uint g = sg; g < 256u; g += 8u) {
            const uint id = cand_ids[size_t(row) * 256ul + size_t(g)];
            const device bfloat16_t* w_row = w2 + size_t(id) * size_t(rank);
            float acc = 0.0f;
            for (uint k = lid * 4u; k < rank; k += 128u) {
                acc = mm_accumulate_quad(
                    acc, mm_read_bf16_quad(e_row + size_t(k)), mm_read_bf16_quad(w_row + size_t(k)));
            }
            const float bias = simd_sum(acc);
            if (lid == 0u) {
                const float raw = mm_add2_exact(base_row[size_t(id)], bias);
                const float val = mm_eval_exact(raw, r0, r1, r2, r3, t0, t1, t2, t3);
                const bool v_fin = mm_is_finite(val);
                cand_ok &= uint(v_fin);
                if (v_fin &&
                    (best_id == 0xffffffffu || val > best_val || (val == best_val && id < best_id))) {
                    best_val = val;
                    best_id = id;
                }
            }
        }

        threadgroup float tg_val[8];
        threadgroup uint tg_id[8];
        threadgroup uint tg_ok[8];
        if (lid == 0u) {
            tg_val[sg] = best_val;
            tg_id[sg] = best_id;
            tg_ok[sg] = cand_ok;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float sh_best_val;
        threadgroup uint sh_best_id;
        threadgroup uint sh_cand_ok;
        if (tid == 0u) {
            float bv = tg_val[0];
            uint bi = tg_id[0];
            uint bo = tg_ok[0];
            for (uint s = 1u; s < 8u; ++s) {
                bo &= tg_ok[s];
                if (tg_id[s] != 0xffffffffu &&
                    (bi == 0xffffffffu || tg_val[s] > bv || (tg_val[s] == bv && tg_id[s] < bi))) {
                    bv = tg_val[s];
                    bi = tg_id[s];
                }
            }
            sh_best_val = bv;
            sh_best_id = bi;
            sh_cand_ok = bo;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float g_best_val = sh_best_val;
        const uint g_best_id = sh_best_id;
        const uint g_cand_ok = sh_cand_ok;

        const uint g = tid;
        const size_t g_idx = size_t(row) * 256ul + size_t(g);
        const uint gf = g_finite[g_idx];
        const float g_2nd = g_stats[g_idx * 2ul + 0ul];
        const float g_min = g_stats[g_idx * 2ul + 1ul];
        const float w_norm = group_w2_norm[g];

        bool pruned = false;
        if (gf != 0u && g_cand_ok != 0u && g_best_id != 0xffffffffu &&
            tok_valid && e_fin && mm_fin && mm_is_finite(w_norm)) {
            if (g_2nd < g_min) {
                pruned = true;
            } else {
                const float delta_g = (sqrt(e_norm2) + 4.0e-18f) * w_norm * 1.0078125f;
                if (mm_is_finite(delta_g)) {
                    float a_lo = g_min - delta_g;
                    float b_hi = g_2nd + delta_g;
                    const float ab_pad = max(fabs(a_lo), fabs(b_hi)) * 1.0e-6f + 1.0e-7f;
                    a_lo -= ab_pad;
                    b_hi += ab_pad;
                    const float ub_g = mm_interval_upper_bound(
                        a_lo, b_hi, r0, r1, r2, r3, t0, t1, t2, t3);
                    pruned = mm_is_finite(ub_g) && (g_best_val > ub_g);
                }
            }
        }
        const uint unpruned = pruned ? 0u : 1u;
        unpruned_mask[size_t(w) * 256ul + size_t(g)] = unpruned;

        const uint sg_unp = simd_sum(unpruned);
        threadgroup uint tg_unp[8];
        if (lid == 0u) tg_unp[sg] = sg_unp;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint total_unp = 0u;
            for (uint s = 0u; s < 8u; ++s) total_unp += tg_unp[s];
            const size_t dst = size_t(w) * 4ul;
            cand_winner[dst + 0u] = (g_cand_ok == 0u) ? 0u : (total_unp == 0u ? 1u : 2u);
            cand_winner[dst + 1u] = (g_best_id == 0xffffffffu) ? 0u : g_best_id;
            cand_winner[dst + 2u] = as_type<uint>(g_best_val);
            cand_winner[dst + 3u] = total_unp;
        }
        )metal",
        dspark_markov_metal_header(),
        false);

    static const auto part_kernel = vf::metal_kernel(
        "vf_ernie55_markov_step_part",
        {"base", "embed", "w2", "embed_idx", "row_idx",
         "unpruned_mask", "ranges", "ts", "dims"},
        {"p_max", "p_idx", "p_ok"},
        R"metal(
        const uint vocab = uint(dims[0]);
        const uint rank = uint(dims[1]);
        const uint base_stride = uint(dims[2]);
        const int embed_rows = dims[3];
        const uint chunk = threadgroup_position_in_grid.x;
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lid = thread_index_in_simdgroup;

        bool any_unpruned = false;
        #pragma unroll
        for (int l = 0; l < W_LANES; ++l) {
            any_unpruned |= (unpruned_mask[size_t(l) * 256ul + size_t(chunk)] != 0u);
        }
        if (!any_unpruned) {
            if (tid < uint(W_LANES)) {
                const size_t dst = size_t(tid) * 256ul + size_t(chunk);
                p_max[dst] = -INFINITY;
                p_idx[dst] = 0xffffffffu;
                p_ok[dst] = 1u;
            }
            return;
        }

        const uint begin = uint(size_t(chunk) * size_t(vocab) / 256u);
        const uint end = uint(size_t(chunk + 1u) * size_t(vocab) / 256u);
        const float r0 = float(ranges[0]);
        const float r1 = float(ranges[1]);
        const float r2 = float(ranges[2]);
        const float r3 = float(ranges[3]);
        const float t0 = float(ts[0]);
        const float t1 = float(ts[1]);
        const float t2 = float(ts[2]);
        const float t3 = float(ts[3]);

        const device bfloat16_t* e_ptrs[W_LANES];
        const device float* b_ptrs[W_LANES];
        float best_val[W_LANES];
        uint best_id[W_LANES];
        uint ok[W_LANES];
        #pragma unroll
        for (int l = 0; l < W_LANES; ++l) {
            const int raw_tok = embed_idx[l];
            const uint safe_tok = (raw_tok >= 0 && raw_tok < embed_rows) ? uint(raw_tok) : 0u;
            e_ptrs[l] = embed + size_t(safe_tok) * size_t(rank);
            b_ptrs[l] = base + size_t(uint(row_idx[l])) * size_t(base_stride);
            best_val[l] = -INFINITY;
            best_id[l] = 0xffffffffu;
            ok[l] = 1u;
        }

        for (uint v = begin + sg; v < end; v += 8u) {
            const device bfloat16_t* w_row = w2 + size_t(v) * size_t(rank);
            float acc[W_LANES];
            #pragma unroll
            for (int l = 0; l < W_LANES; ++l) acc[l] = 0.0f;
            for (uint k = lid * 4u; k < rank; k += 128u) {
                const float4 wq = mm_read_bf16_quad(w_row + size_t(k));
                #pragma unroll
                for (int l = 0; l < W_LANES; ++l) {
                    acc[l] = mm_accumulate_quad(acc[l], mm_read_bf16_quad(e_ptrs[l] + size_t(k)), wq);
                }
            }
            #pragma unroll
            for (int l = 0; l < W_LANES; ++l) {
                const float bias = simd_sum(acc[l]);
                if (lid == 0u) {
                    const float raw = mm_add2_exact(b_ptrs[l][size_t(v)], bias);
                    const float val = mm_eval_exact(raw, r0, r1, r2, r3, t0, t1, t2, t3);
                    const bool fin = mm_is_finite(val);
                    ok[l] &= uint(fin);
                    if (fin &&
                        (best_id[l] == 0xffffffffu || val > best_val[l] ||
                         (val == best_val[l] && v < best_id[l]))) {
                        best_val[l] = val;
                        best_id[l] = v;
                    }
                }
            }
        }

        threadgroup float sm[8][W_LANES];
        threadgroup uint sb[8][W_LANES];
        threadgroup uint so[8][W_LANES];
        if (lid == 0u) {
            #pragma unroll
            for (int l = 0; l < W_LANES; ++l) {
                sm[sg][l] = best_val[l];
                sb[sg][l] = best_id[l];
                so[sg][l] = ok[l];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < uint(W_LANES)) {
            const uint l = tid;
            float bm = sm[0][l];
            uint bi = sb[0][l];
            uint bo = so[0][l];
            for (uint s = 1u; s < 8u; ++s) {
                bo &= so[s][l];
                if (sb[s][l] != 0xffffffffu &&
                    (bi == 0xffffffffu || sm[s][l] > bm || (sm[s][l] == bm && sb[s][l] < bi))) {
                    bm = sm[s][l];
                    bi = sb[s][l];
                }
            }
            const size_t dst = size_t(l) * 256ul + size_t(chunk);
            p_max[dst] = bm;
            p_idx[dst] = bi;
            p_ok[dst] = bo;
        }
        )metal",
        dspark_markov_metal_header(),
        false);

    static const auto fin_kernel = vf::metal_kernel(
        "vf_ernie55_markov_step_fin",
        {"p_max", "p_idx", "p_ok", "cand_winner"},
        {"readout", "next_tok"},
        R"metal(
        const uint lane = threadgroup_position_in_grid.y;
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lid = thread_index_in_simdgroup;
        const size_t base = size_t(lane) * 256ul;

        float m = p_max[base + size_t(tid)];
        uint bi = p_idx[base + size_t(tid)];
        uint bo = p_ok[base + size_t(tid)];

        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float om = simd_shuffle_down(m, off);
            const uint ob = simd_shuffle_down(bi, off);
            if (ob != 0xffffffffu && (bi == 0xffffffffu || om > m || (om == m && ob < bi))) {
                m = om;
                bi = ob;
            }
            bo &= simd_shuffle_down(bo, off);
        }

        threadgroup float sm[8];
        threadgroup uint sb[8];
        threadgroup uint so[8];
        if (lid == 0u) {
            sm[sg] = m;
            sb[sg] = bi;
            so[sg] = bo;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float bm = sm[0];
            uint best = sb[0];
            uint ok = so[0];
            for (uint s = 1u; s < 8u; ++s) {
                ok &= so[s];
                if (sb[s] != 0xffffffffu &&
                    (best == 0xffffffffu || sm[s] > bm || (sm[s] == bm && sb[s] < best))) {
                    bm = sm[s];
                    best = sb[s];
                }
            }
            const size_t c_off = size_t(lane) * 4ul;
            const uint c_status = cand_winner[c_off + 0u];
            if (c_status != 0u) {
                const uint c_id = cand_winner[c_off + 1u];
                const float c_val = as_type<float>(cand_winner[c_off + 2u]);
                if (best == 0xffffffffu || c_val > bm || (c_val == bm && c_id < best)) {
                    bm = c_val;
                    best = c_id;
                }
            } else {
                ok = 0u;
            }
            const uint out_id = (best == 0xffffffffu) ? 0u : best;
            readout[size_t(lane) * 2ul + 0ul] = ok;
            readout[size_t(lane) * 2ul + 1ul] = out_id;
            next_tok[size_t(lane)] = (ok != 0u) ? int(out_id) : 0;
        }
        )metal",
        "",
        false);

    const int32_t dims_buf[] = {
        shortlist.vocab, shortlist.rank, shortlist.base_stride, embed_c.shape(0)};
    Array dims_arr(dims_buf, {4}, mx::int32);
    dspark_detail::markov_step_hits.fetch_add(1, std::memory_order_relaxed);

    auto cand_out = cand_kernel(
        {shortlist.base_logits, embed_c, w2_c, eidx_c, ridx_c,
         shortlist.cand_ids, shortlist.g_stats, shortlist.g_finite, shortlist.group_w2_norm,
         shortlist.ranges, shortlist.ts, dims_arr},
        {{lanes, 4}, {lanes, 256}},
        {mx::uint32, mx::uint32},
        {256, lanes, 1},
        {256, 1, 1},
        {},
        std::nullopt,
        false,
        {});

    auto parts = part_kernel(
        {shortlist.base_logits, embed_c, w2_c, eidx_c, ridx_c,
         cand_out[1], shortlist.ranges, shortlist.ts, dims_arr},
        {{lanes, 256}, {lanes, 256}, {lanes, 256}},
        {mx::float32, mx::uint32, mx::uint32},
        {256 * 256, 1, 1},
        {256, 1, 1},
        {{"W_LANES", lanes}},
        std::nullopt,
        false,
        {});

    auto fin = fin_kernel(
        {parts[0], parts[1], parts[2], cand_out[0]},
        {{lanes, 2}, {lanes}},
        {mx::uint32, mx::int32},
        {256, lanes, 1},
        {256, 1, 1},
        {},
        std::nullopt,
        false,
        {});

    return Ernie55MarkovStepResult{std::move(fin[0]), std::move(fin[1])};
}

// Concatenate target layer outputs in dspark_target_layer_ids order into [T, K * D] BF16.
// Accepts either already-folded [T, D] tensors or 4-stream [T, hc_mult, D] tensors.
inline Array concat_target_captures(const std::vector<Array>& layer_outputs,
                                    const Ernie55Config& cfg) {
    if (layer_outputs.size() != cfg.dspark_target_layer_ids.size() || layer_outputs.empty()) {
        throw std::invalid_argument("concat_target_captures: layer count mismatch");
    }
    int n_rows = -1;
    std::vector<Array> folded;
    folded.reserve(layer_outputs.size());
    for (const auto& t : layer_outputs) {
        Array f(0.0f);
        if (t.ndim() == 3) {
            if (t.shape(1) != cfg.hc_mult || t.shape(2) != cfg.hidden_size) {
                throw std::invalid_argument("concat_target_captures: 3D layer shape mismatch");
            }
            f = fold_target_streams_mean(t);
        } else if (t.ndim() == 2) {
            if (t.shape(1) != cfg.hidden_size) {
                throw std::invalid_argument("concat_target_captures: 2D layer width mismatch");
            }
            f = t.dtype() == mx::bfloat16 ? t : mx::astype(t, mx::bfloat16);
        } else {
            throw std::invalid_argument("concat_target_captures: expected 2D or 3D tensors");
        }
        if (n_rows < 0) {
            n_rows = f.shape(0);
        } else if (f.shape(0) != n_rows) {
            throw std::invalid_argument("concat_target_captures: mismatched token counts");
        }
        folded.push_back(std::move(f));
    }
    return folded.size() == 1 ? folded[0] : mx::concatenate(folded, -1);
}

// Commit concatenated target captures [T, K * D] at positions [start_pos .. start_pos + T - 1]
// into each draft stage's independent HcaSwaRing using plain interleaved RoPE (theta = 8M).
inline void commit_context(const Ernie55Config& cfg,
                           const Ernie55DsparkWeights& w,
                           Ernie55DsparkState& state,
                           const Array& captures_cat,
                           int start_pos,
                           bool exact_lanes = true) {
    if (cfg.dspark_num_stages <= 0) {
        return;
    }
    if (static_cast<int>(w.stages.size()) != cfg.dspark_num_stages ||
        static_cast<int>(state.stage_rings.size()) != cfg.dspark_num_stages) {
        throw std::logic_error("commit_context: DSpark stage count mismatch");
    }
    const int expected_in =
        static_cast<int>(cfg.dspark_target_layer_ids.size()) * cfg.hidden_size;
    if (captures_cat.ndim() != 2 || captures_cat.shape(1) != expected_in) {
        throw std::invalid_argument("commit_context: captures_cat must be [T, K * hidden_size]");
    }
    const int n_rows = captures_cat.shape(0);
    if (n_rows == 0) {
        return;
    }
    if (start_pos != state.total_tokens) {
        throw std::logic_error("commit_context: start_pos must match state.total_tokens");
    }
    if (start_pos < 0 || start_pos > cfg.max_position_embeddings ||
        n_rows > cfg.max_position_embeddings - start_pos) {
        throw std::length_error("commit_context: sequence exceeds max_position_embeddings");
    }

    // Only the trailing ring_size rows survive in HcaSwaRing, so skip projecting overwritten rows.
    const int ring_cap = state.stage_rings[0].ring_size();
    const int keep = std::min(n_rows, ring_cap);
    const int src_base = n_rows - keep;
    const int pos_base = start_pos + src_base;

    Array tail = (src_base == 0)
        ? captures_cat
        : mx::slice(captures_cat, {src_base, 0}, {n_rows, expected_in});
    Array tail_bf16 = tail.dtype() == mx::bfloat16 ? tail : mx::astype(tail, mx::bfloat16);

    Array feat_proj = ernie55_linear(tail_bf16, w.feature_projection, exact_lanes, mx::bfloat16);
    Array feat = rms_norm(feat_proj, w.feature_norm, cfg.rms_norm_eps, mx::bfloat16);

    const Array plain_freqs = detail::plain_inv_freqs_gpu(cfg.qk_rope_head_dim, cfg.rope_theta);
    std::vector<int> commit_positions(static_cast<size_t>(feat.shape(0)));
    for (int i = 0; i < feat.shape(0); ++i) {
        commit_positions[static_cast<size_t>(i)] = pos_base + i;
    }

    for (int s = 0; s < cfg.dspark_num_stages; ++s) {
        const auto& sa = w.stages[static_cast<size_t>(s)].attn;
        Array kv_proj = ernie55_project_kv(feat, sa.packed_qkv, sa.linear_kv_proj,
                                           cfg.q_lora_rank, exact_lanes);
        Array kv_rot = hca_kv_rms_norm_rope(
            kv_proj, sa.kv_layernorm, plain_freqs, commit_positions,
            cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.rope_interleave, cfg.rms_norm_eps);
        state.stage_rings[static_cast<size_t>(s)].write_rows(pos_base, kv_rot);
    }
    state.total_tokens = start_pos + n_rows;
}

// Overload accepting per-layer target captures (2D folded or 3D 4-stream).
inline void commit_context(const Ernie55Config& cfg,
                           const Ernie55DsparkWeights& w,
                           Ernie55DsparkState& state,
                           const std::vector<Array>& layer_outputs,
                           int start_pos,
                           bool exact_lanes = true) {
    Array cat = concat_target_captures(layer_outputs, cfg);
    commit_context(cfg, w, state, cat, start_pos, exact_lanes);
}

struct DsparkCommitLane {
    Ernie55DsparkState* state = nullptr;
    Array captures_cat{0.0f};
    int start_pos = 0;
};

namespace dspark_detail {

struct SharedFp8CommitLane {
    Ernie55DsparkState* state = nullptr;
    Array tail_bf16{0.0f};
    int pos_base = 0;
    int keep = 0;
    int final_total = 0;
};

// For multi-lane !exact_lanes GPU commits with >=2 lanes of >=16 rows,
// dequantize each FP8 block-128 weight once and multiply each lane separately
// to preserve per-lane GEMM tiling at 0 ULP while eliminating duplicate FP8
// dequantization buffers and bandwidth.
inline bool try_commit_context_lanes_shared_fp8(const Ernie55Config& cfg,
                                                const Ernie55DsparkWeights& w,
                                                std::span<const SharedFp8CommitLane> active) {
    if (active.size() < 2 || mx::default_device() != mx::Device::gpu ||
        !ernie55_dspark_cohort_commit_enabled()) {
        return false;
    }
    int n_ge16 = 0;
    for (const auto& item : active) {
        if (item.keep >= 16) {
            ++n_ge16;
        }
    }
    if (n_ge16 < 2) {
        return false;
    }
    auto can_share_fp8 = [](const LinearWeight& lw) -> bool {
        return lw.format == WeightFormat::fp8_block_128 &&
               static_cast<size_t>(lw.out_dim) * static_cast<size_t>(lw.in_dim) * sizeof(uint16_t) <=
                   vf::bailing::fp8_prefill_budget;
    };
    bool any_shared_fp8 = can_share_fp8(w.feature_projection);
    for (int s = 0; !any_shared_fp8 && s < cfg.dspark_num_stages; ++s) {
        const auto& sa = w.stages[static_cast<size_t>(s)].attn;
        const LinearWeight kv_w = (sa.packed_qkv.out_dim == 0)
            ? sa.linear_kv_proj
            : vf::bailing::fp8_part_view(sa.packed_qkv, cfg.q_lora_rank, sa.packed_qkv.out_dim);
        any_shared_fp8 = can_share_fp8(kv_w);
    }
    if (!any_shared_fp8) {
        return false;
    }

    auto project_lanes = [&](const std::vector<Array>& xs, const LinearWeight& lw) {
        std::vector<Array> ys;
        ys.reserve(xs.size());
        if (can_share_fp8(lw)) {
            Array wt = mx::transpose(
                vf::bailing::dequantize_fp8_block_128_bf16_metal(lw.weight, lw.scales));
            for (const auto& x : xs) {
                if (x.shape(0) >= 16) {
                    Array xb = x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16);
                    ys.push_back(mx::astype(mx::matmul(xb, wt), mx::bfloat16));
                } else {
                    ys.push_back(ernie55_linear(x, lw, false, mx::bfloat16));
                }
            }
        } else {
            for (const auto& x : xs) {
                ys.push_back(ernie55_linear(x, lw, false, mx::bfloat16));
            }
        }
        return ys;
    };

    cohort_shared_fp8_hits.fetch_add(1, std::memory_order_relaxed);
    std::vector<Array> tails;
    tails.reserve(active.size());
    for (const auto& item : active) {
        tails.push_back(item.tail_bf16);
    }
    auto feat_projs = project_lanes(tails, w.feature_projection);
    std::vector<Array> feats;
    feats.reserve(active.size());
    for (size_t i = 0; i < active.size(); ++i) {
        feats.push_back(rms_norm(feat_projs[i], w.feature_norm, cfg.rms_norm_eps, mx::bfloat16));
    }

    const Array plain_freqs = detail::plain_inv_freqs_gpu(cfg.qk_rope_head_dim, cfg.rope_theta);
    std::vector<std::vector<int>> lane_positions(active.size());
    for (size_t i = 0; i < active.size(); ++i) {
        lane_positions[i].resize(static_cast<size_t>(active[i].keep));
        for (int r = 0; r < active[i].keep; ++r) {
            lane_positions[i][static_cast<size_t>(r)] = active[i].pos_base + r;
        }
    }

    for (int s = 0; s < cfg.dspark_num_stages; ++s) {
        const auto& sa = w.stages[static_cast<size_t>(s)].attn;
        const LinearWeight kv_w = (sa.packed_qkv.out_dim == 0)
            ? sa.linear_kv_proj
            : vf::bailing::fp8_part_view(sa.packed_qkv, cfg.q_lora_rank, sa.packed_qkv.out_dim);
        auto kv_projs = project_lanes(feats, kv_w);
        for (size_t i = 0; i < active.size(); ++i) {
            Array kv_rot = hca_kv_rms_norm_rope(
                kv_projs[i], sa.kv_layernorm, plain_freqs, lane_positions[i],
                cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.rope_interleave, cfg.rms_norm_eps);
            active[i].state->stage_rings[static_cast<size_t>(s)].write_rows(
                active[i].pos_base, kv_rot);
        }
    }
    for (const auto& item : active) {
        item.state->total_tokens = item.final_total;
    }
    return true;
}

}  // namespace dspark_detail

// Commit multiple lanes' target captures in one batched feature_projection +
// rms_norm + per-stage kv_proj + hca_kv_rms_norm_rope pass, reading each weight
// once across all active lanes while preserving row-exact 0-ULP parity.
inline void commit_context_cohort(const Ernie55Config& cfg,
                                  const Ernie55DsparkWeights& w,
                                  std::span<const DsparkCommitLane> lanes,
                                  bool exact_lanes = true) {
    if (cfg.dspark_num_stages <= 0 || lanes.empty()) {
        return;
    }
    if (static_cast<int>(w.stages.size()) != cfg.dspark_num_stages) {
        throw std::logic_error("commit_context_cohort: DSpark stage count mismatch");
    }
    const int expected_in =
        static_cast<int>(cfg.dspark_target_layer_ids.size()) * cfg.hidden_size;

    struct ActiveLane {
        Ernie55DsparkState* state;
        Array tail_bf16;
        int pos_base;
        int keep;
        int final_total;
    };
    std::vector<ActiveLane> active;
    active.reserve(lanes.size());
    for (size_t i = 0; i < lanes.size(); ++i) {
        const auto& lane = lanes[i];
        if (!lane.state ||
            static_cast<int>(lane.state->stage_rings.size()) != cfg.dspark_num_stages) {
            throw std::logic_error("commit_context_cohort: DSpark stage count mismatch");
        }
        for (size_t j = 0; j < i; ++j) {
            if (lanes[j].state == lane.state) {
                throw std::invalid_argument("commit_context_cohort: duplicate DSpark state");
            }
        }
        if (lane.captures_cat.ndim() != 2 || lane.captures_cat.shape(1) != expected_in) {
            throw std::invalid_argument(
                "commit_context_cohort: captures_cat must be [T, K * hidden_size]");
        }
        const int n_rows = lane.captures_cat.shape(0);
        if (n_rows == 0) {
            continue;
        }
        if (lane.start_pos != lane.state->total_tokens) {
            throw std::logic_error(
                "commit_context_cohort: start_pos must match state.total_tokens");
        }
        if (lane.start_pos < 0 || lane.start_pos > cfg.max_position_embeddings ||
            n_rows > cfg.max_position_embeddings - lane.start_pos) {
            throw std::length_error(
                "commit_context_cohort: sequence exceeds max_position_embeddings");
        }
        const int ring_cap = lane.state->stage_rings[0].ring_size();
        const int keep = std::min(n_rows, ring_cap);
        const int src_base = n_rows - keep;
        const int pos_base = lane.start_pos + src_base;
        Array tail = (src_base == 0)
            ? lane.captures_cat
            : mx::slice(lane.captures_cat, {src_base, 0}, {n_rows, expected_in});
        Array tail_bf16 =
            tail.dtype() == mx::bfloat16 ? tail : mx::astype(tail, mx::bfloat16);
        active.push_back({lane.state, std::move(tail_bf16), pos_base, keep,
                          lane.start_pos + n_rows});
    }
    if (active.empty()) {
        return;
    }
    bool can_batch_exact = exact_lanes;
    if (!exact_lanes) {
        bool has_affine = (w.feature_projection.format == WeightFormat::affine);
        for (const auto& st : w.stages) {
            const auto& kv_w = (st.attn.packed_qkv.out_dim != 0) ? st.attn.packed_qkv
                                                                 : st.attn.linear_kv_proj;
            if (kv_w.format == WeightFormat::affine) {
                has_affine = true;
                break;
            }
        }
        bool all_sub_16 = true;
        for (const auto& item : active) {
            if (item.keep >= 16) {
                all_sub_16 = false;
                break;
            }
        }
        can_batch_exact = !has_affine && all_sub_16;
    }
    if (active.size() == 1 || !ernie55_dspark_cohort_commit_enabled() ||
        mx::default_device() != mx::Device::gpu || !can_batch_exact) {
        if (!exact_lanes && active.size() >= 2) {
            std::vector<dspark_detail::SharedFp8CommitLane> shared_lanes;
            shared_lanes.reserve(active.size());
            for (const auto& item : active) {
                shared_lanes.push_back(
                    {item.state, item.tail_bf16, item.pos_base, item.keep, item.final_total});
            }
            if (dspark_detail::try_commit_context_lanes_shared_fp8(cfg, w, shared_lanes)) {
                return;
            }
        }
        for (const auto& lane : lanes) {
            if (lane.captures_cat.shape(0) > 0) {
                commit_context(cfg, w, *lane.state, lane.captures_cat, lane.start_pos,
                               exact_lanes);
            }
        }
        return;
    }

    std::vector<Array> tails;
    tails.reserve(active.size());
    int total_keep = 0;
    for (const auto& item : active) {
        total_keep += item.keep;
    }
    std::vector<int> commit_positions;
    commit_positions.reserve(static_cast<size_t>(total_keep));
    for (const auto& item : active) {
        tails.push_back(item.tail_bf16);
        for (int r = 0; r < item.keep; ++r) {
            commit_positions.push_back(item.pos_base + r);
        }
    }

    // Either exact_lanes is true or every lane has <16 rows without affine weights,
    // so proj_exact=true matches serial commit_context at 0 ULP without FP8 dequantization.
    constexpr bool proj_exact = true;
    dspark_detail::cohort_commit_hits.fetch_add(1, std::memory_order_relaxed);
    Array all_tails = mx::concatenate(tails, 0);
    Array feat_proj = ernie55_linear(all_tails, w.feature_projection, proj_exact, mx::bfloat16);
    Array feat = rms_norm(feat_proj, w.feature_norm, cfg.rms_norm_eps, mx::bfloat16);
    const Array plain_freqs = detail::plain_inv_freqs_gpu(cfg.qk_rope_head_dim, cfg.rope_theta);

    for (int s = 0; s < cfg.dspark_num_stages; ++s) {
        const auto& sa = w.stages[static_cast<size_t>(s)].attn;
        Array kv_proj = ernie55_project_kv(feat, sa.packed_qkv, sa.linear_kv_proj,
                                           cfg.q_lora_rank, proj_exact);
        Array kv_rot = hca_kv_rms_norm_rope(
            kv_proj, sa.kv_layernorm, plain_freqs, commit_positions,
            cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.rope_interleave, cfg.rms_norm_eps);
        int row_off = 0;
        for (const auto& item : active) {
            Array lane_kv = mx::slice(kv_rot, {row_off, 0}, {row_off + item.keep, cfg.head_dim});
            item.state->stage_rings[static_cast<size_t>(s)].write_rows(item.pos_base, lane_kv);
            row_off += item.keep;
        }
    }
    for (const auto& item : active) {
        item.state->total_tokens = item.final_total;
    }
}

struct DsparkPackedCommitLane {
    Ernie55DsparkState* state = nullptr;
    int start_pos = 0;
    int keep = 0;
};

// Commit already-packed trailing rows [sum(keep), K * hidden_size] directly across
// active lanes without per-lane slicing or re-concatenation on the batched exact path.
inline void commit_context_cohort_packed(const Ernie55Config& cfg,
                                         const Ernie55DsparkWeights& w,
                                         std::span<const DsparkPackedCommitLane> lanes,
                                         const Array& all_tails,
                                         bool exact_lanes = true) {
    if (cfg.dspark_num_stages <= 0 || lanes.empty()) {
        return;
    }
    if (static_cast<int>(w.stages.size()) != cfg.dspark_num_stages) {
        throw std::logic_error("commit_context_cohort_packed: DSpark stage count mismatch");
    }
    const int expected_in =
        static_cast<int>(cfg.dspark_target_layer_ids.size()) * cfg.hidden_size;
    if (all_tails.ndim() != 2 || all_tails.shape(1) != expected_in) {
        throw std::invalid_argument(
            "commit_context_cohort_packed: all_tails must be [T, K * hidden_size]");
    }
    int total_keep = 0;
    for (size_t i = 0; i < lanes.size(); ++i) {
        const auto& lane = lanes[i];
        if (!lane.state ||
            static_cast<int>(lane.state->stage_rings.size()) != cfg.dspark_num_stages) {
            throw std::logic_error("commit_context_cohort_packed: DSpark stage count mismatch");
        }
        for (size_t j = 0; j < i; ++j) {
            if (lanes[j].state == lane.state) {
                throw std::invalid_argument(
                    "commit_context_cohort_packed: duplicate DSpark state");
            }
        }
        if (lane.keep <= 0 || lane.keep > lane.state->stage_rings[0].ring_size()) {
            throw std::invalid_argument("commit_context_cohort_packed: invalid keep count");
        }
        if (lane.start_pos != lane.state->total_tokens) {
            throw std::logic_error(
                "commit_context_cohort_packed: start_pos must match state.total_tokens");
        }
        if (lane.start_pos < 0 || lane.start_pos > cfg.max_position_embeddings ||
            lane.keep > cfg.max_position_embeddings - lane.start_pos) {
            throw std::length_error(
                "commit_context_cohort_packed: sequence exceeds max_position_embeddings");
        }
        total_keep += lane.keep;
    }
    if (all_tails.shape(0) != total_keep) {
        throw std::invalid_argument("commit_context_cohort_packed: row count mismatch");
    }
    Array all_tails_bf16 =
        all_tails.dtype() == mx::bfloat16 ? all_tails : mx::astype(all_tails, mx::bfloat16);
    if (lanes.size() == 1) {
        commit_context(cfg, w, *lanes[0].state, all_tails_bf16, lanes[0].start_pos, exact_lanes);
        return;
    }

    bool can_batch_exact = exact_lanes;
    if (!exact_lanes) {
        bool has_affine = (w.feature_projection.format == WeightFormat::affine);
        for (const auto& st : w.stages) {
            const auto& kv_w = (st.attn.packed_qkv.out_dim != 0) ? st.attn.packed_qkv
                                                                 : st.attn.linear_kv_proj;
            if (kv_w.format == WeightFormat::affine) {
                has_affine = true;
                break;
            }
        }
        bool all_sub_16 = true;
        for (const auto& lane : lanes) {
            if (lane.keep >= 16) {
                all_sub_16 = false;
                break;
            }
        }
        can_batch_exact = !has_affine && all_sub_16;
    }
    if (!ernie55_dspark_cohort_commit_enabled() ||
        mx::default_device() != mx::Device::gpu || !can_batch_exact) {
        if (!exact_lanes && lanes.size() >= 2) {
            std::vector<dspark_detail::SharedFp8CommitLane> shared_lanes;
            shared_lanes.reserve(lanes.size());
            int row_off = 0;
            for (const auto& lane : lanes) {
                Array lane_slice = mx::slice(
                    all_tails_bf16, {row_off, 0}, {row_off + lane.keep, expected_in});
                shared_lanes.push_back(
                    {lane.state, std::move(lane_slice), lane.start_pos, lane.keep,
                     lane.start_pos + lane.keep});
                row_off += lane.keep;
            }
            if (dspark_detail::try_commit_context_lanes_shared_fp8(cfg, w, shared_lanes)) {
                return;
            }
        }
        int row_off = 0;
        for (const auto& lane : lanes) {
            Array lane_slice = mx::slice(
                all_tails_bf16, {row_off, 0}, {row_off + lane.keep, expected_in});
            commit_context(cfg, w, *lane.state, lane_slice, lane.start_pos, exact_lanes);
            row_off += lane.keep;
        }
        return;
    }

    std::vector<int> commit_positions;
    commit_positions.reserve(static_cast<size_t>(total_keep));
    for (const auto& lane : lanes) {
        for (int r = 0; r < lane.keep; ++r) {
            commit_positions.push_back(lane.start_pos + r);
        }
    }

    constexpr bool proj_exact = true;
    dspark_detail::cohort_commit_hits.fetch_add(1, std::memory_order_relaxed);
    Array feat_proj = ernie55_linear(all_tails_bf16, w.feature_projection, proj_exact, mx::bfloat16);
    Array feat = rms_norm(feat_proj, w.feature_norm, cfg.rms_norm_eps, mx::bfloat16);
    const Array plain_freqs = detail::plain_inv_freqs_gpu(cfg.qk_rope_head_dim, cfg.rope_theta);

    for (int s = 0; s < cfg.dspark_num_stages; ++s) {
        const auto& sa = w.stages[static_cast<size_t>(s)].attn;
        Array kv_proj = ernie55_project_kv(feat, sa.packed_qkv, sa.linear_kv_proj,
                                           cfg.q_lora_rank, proj_exact);
        Array kv_rot = hca_kv_rms_norm_rope(
            kv_proj, sa.kv_layernorm, plain_freqs, commit_positions,
            cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.rope_interleave, cfg.rms_norm_eps);
        int row_off = 0;
        for (const auto& lane : lanes) {
            Array lane_kv = mx::slice(kv_rot, {row_off, 0}, {row_off + lane.keep, cfg.head_dim});
            lane.state->stage_rings[static_cast<size_t>(s)].write_rows(lane.start_pos, lane_kv);
            row_off += lane.keep;
        }
    }
    for (const auto& lane : lanes) {
        lane.state->total_tokens = lane.start_pos + lane.keep;
    }
}

// ---------------------------------------------------------------------------
// Bidirectional SWA Block Attention and Parallel Draft Forward
// ---------------------------------------------------------------------------

// Dense FP32 attention over [kv_hist, kv_blk] with per-head attn_sink.
// Every draft block query attends to all committed context rows and all block rows
// bidirectionally. Setting causal_block_for_test=true masks future block positions.
inline Array dspark_swa_block_attention(const Array& q,
                                        const Array& kv_hist,
                                        const Array& kv_blk,
                                        const Array& attn_sink,
                                        int head_dim,
                                        bool causal_block_for_test = false) {
    const int block_len = q.shape(0);
    const int num_heads = q.shape(1);
    const int hist_len = kv_hist.shape(0);
    const int total_k = hist_len + block_len;

    Array kv_all = (hist_len > 0) ? mx::concatenate({kv_hist, kv_blk}, 0) : kv_blk;
    Array q_f32 = mx::transpose(mx::astype(q, mx::float32), {1, 0, 2});  // [H, B, D]
    Array k_f32 = mx::astype(kv_all, mx::float32);                       // [total_k, D]
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    Array scores = mx::multiply(mx::matmul(q_f32, mx::transpose(k_f32)),
                                Array(scale, mx::float32));  // [H, B, total_k]

    if (causal_block_for_test && block_len > 1) {
        std::vector<float> mask_vals(
            static_cast<size_t>(block_len) * static_cast<size_t>(total_k), 0.0f);
        const float neg_inf = -std::numeric_limits<float>::infinity();
        for (int qi = 0; qi < block_len; ++qi) {
            for (int ki = hist_len + qi + 1; ki < total_k; ++ki) {
                mask_vals[static_cast<size_t>(qi) * static_cast<size_t>(total_k) +
                          static_cast<size_t>(ki)] = neg_inf;
            }
        }
        Array mask(mask_vals.data(), {1, block_len, total_k}, mx::float32);
        scores = mx::add(scores, mask);
    }

    Array sink = mx::broadcast_to(
        mx::reshape(mx::astype(attn_sink, mx::float32), {num_heads, 1, 1}),
        {num_heads, block_len, 1});
    Array probs_full = mx::softmax(mx::concatenate({scores, sink}, -1), -1, true);
    Array probs = mx::slice(probs_full, {0, 0, 0}, {num_heads, block_len, total_k});
    Array out = mx::transpose(mx::matmul(probs, k_f32), {1, 0, 2});  // [B, H, D]
    return mx::astype(out, mx::bfloat16);
}

struct DsparkProposeOptions {
    int gamma = 0;                     // 0 defaults to cfg.dspark_block_size
    float confidence_threshold = 0.0f; // <= 0 disables confidence early stopping
    bool exact_lanes = true;
    bool causal_block_for_test = false;
    bool return_step_logits = false;   // retain [gamma, vocab_size] F32 post-MultiMax logits
    bool eval_confidence = true;
    float temperature = 0.0f;          // <= 0 greedy readout, > 0 deterministic sampling
    uint64_t sample_seed = 0;
};

inline DsparkProposeOptions dspark_probe_options(int draft_limit, bool exact_lanes) {
    DsparkProposeOptions opts;
    opts.gamma = draft_limit;
    opts.exact_lanes = exact_lanes;
    // VESPERFORGE_ERNIE55_DSPARK_K sets the draft length up to draft_limit.
    if (const char* value = std::getenv("VESPERFORGE_ERNIE55_DSPARK_K"); value && *value) {
        char* end = nullptr;
        const long k = std::strtol(value, &end, 10);
        if (end != value && *end == '\0' && k >= 1) {
            opts.gamma = static_cast<int>(std::min<long>(k, draft_limit));
        }
    }
    // VESPERFORGE_ERNIE55_DSPARK_CONF sets the minimum draft probability.
    // A zero threshold disables the confidence head.
    if (const char* value = std::getenv("VESPERFORGE_ERNIE55_DSPARK_CONF"); value && *value) {
        char* end = nullptr;
        const float conf = std::strtof(value, &end);
        if (end != value && *end == '\0' && std::isfinite(conf) && conf >= 0.0f) {
            opts.confidence_threshold = std::clamp(conf, 0.0f, 1.0f);
        }
    }
    opts.eval_confidence = opts.confidence_threshold > 0.0f;
    return opts;
}

struct DsparkProposal {
    std::vector<uint32_t> draft_tokens;
    std::vector<float> confidence_logits;
    std::vector<float> confidence_probs;
    int raw_block_size = 0;
    std::optional<Array> step_logits;  // [raw_block_size, vocab_size] F32 when requested
};

namespace detail {

inline std::vector<double> softmax_probs_f64(const float* logits, int vocab, float temperature) {
    if (!(temperature > 0.0f)) {
        throw std::invalid_argument("softmax_probs_f64: temperature must be positive");
    }
    const double inv_t = 1.0 / static_cast<double>(temperature);
    double max_val = -std::numeric_limits<double>::infinity();
    for (int v = 0; v < vocab; ++v) {
        if (!std::isfinite(logits[v])) {
            throw std::runtime_error("non-finite logit in DSpark sampling");
        }
        const double scaled = static_cast<double>(logits[v]) * inv_t;
        if (scaled > max_val) {
            max_val = scaled;
        }
    }
    std::vector<double> probs(static_cast<size_t>(vocab));
    double sum = 0.0;
    for (int v = 0; v < vocab; ++v) {
        const double e = std::exp(static_cast<double>(logits[v]) * inv_t - max_val);
        probs[static_cast<size_t>(v)] = e;
        sum += e;
    }
    const double inv_sum = 1.0 / sum;
    for (double& p : probs) {
        p *= inv_sum;
    }
    return probs;
}

inline uint32_t sample_categorical(const std::vector<double>& probs, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const double u = uni(rng);
    double cdf = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        cdf += probs[i];
        if (u < cdf) {
            return static_cast<uint32_t>(i);
        }
    }
    return static_cast<uint32_t>(probs.size() - 1);
}

}  // namespace detail

inline Array lookup_embed_tokens(const Array& embed_tokens,
                                 const glm_mmap_embed::Source* streamed_embed,
                                 std::span<const int32_t> tokens, int vocab_size) {
    if (std::any_of(tokens.begin(), tokens.end(),
                    [vocab_size](int32_t id) { return id < 0 || id >= vocab_size; })) {
        throw std::out_of_range("ERNIE 5.5 token is outside the vocabulary");
    }
    if (streamed_embed && *streamed_embed) {
        return glm_mmap_embed::lookup(
            *streamed_embed, std::vector<uint32_t>(tokens.begin(), tokens.end()), vocab_size);
    }
    if (embed_tokens.ndim() != 2) {
        throw std::logic_error("ERNIE 5.5 embedding table is unavailable");
    }
    return mx::take(embed_tokens,
                    detail::make_int32_array(tokens.data(), {static_cast<int>(tokens.size())}), 0);
}

// Run the 3-stage DSpark drafter without mutating committed context rings.
// Draft tokens sit at [state.total_tokens .. state.total_tokens + gamma - 1]
// with input IDs [anchor_token, noise_token_id, ..., noise_token_id].
inline DsparkProposal propose_dspark_block(const Ernie55Config& cfg,
                                           const Ernie55DsparkWeights& w,
                                           const Array& embed_tokens,
                                           const LmHead& lm_head,
                                           const MultiMaxWeights* multimax,
                                           const Ernie55DsparkState& state,
                                           uint32_t anchor_token,
                                           const DsparkProposeOptions& opts = {},
                                           const glm_mmap_embed::Source* streamed_embed = nullptr) {
    DsparkProposal proposal;
    if (cfg.dspark_num_stages <= 0) {
        return proposal;
    }
    if (static_cast<int>(w.stages.size()) != cfg.dspark_num_stages ||
        static_cast<int>(state.stage_rings.size()) != cfg.dspark_num_stages) {
        throw std::logic_error("propose_dspark_block: stage count mismatch");
    }
    if (anchor_token >= static_cast<uint32_t>(cfg.vocab_size)) {
        throw std::out_of_range("propose_dspark_block: anchor_token out of vocab range");
    }
    bool has_markov_w1_t = false;
    if (w.markov_w1_t.has_value()) {
        if (w.markov_w1_t->ndim() != 2 ||
            w.markov_w1_t->shape(0) != cfg.vocab_size ||
            w.markov_w1_t->shape(1) != cfg.dspark_markov_rank) {
            throw std::invalid_argument(
                "propose_dspark_block: markov_w1_t must be [vocab_size, rank]");
        }
        has_markov_w1_t = true;
    } else if (w.markov_w1.ndim() != 2 ||
               w.markov_w1.shape(0) != cfg.dspark_markov_rank ||
               w.markov_w1.shape(1) != cfg.vocab_size) {
        throw std::invalid_argument(
            "propose_dspark_block: markov_w1 must be [rank, vocab_size]");
    }
    if (w.markov_w2.out_dim != cfg.vocab_size || w.markov_w2.in_dim != cfg.dspark_markov_rank) {
        throw std::invalid_argument("propose_dspark_block: markov_w2 must be [vocab_size, rank]");
    }

    const int gamma = (opts.gamma > 0) ? opts.gamma : cfg.dspark_block_size;
    if (gamma < 1 || gamma > cfg.dspark_block_size) {
        throw std::invalid_argument("propose_dspark_block: gamma must be in [1, dspark_block_size]");
    }
    if (state.total_tokens + gamma > cfg.max_position_embeddings) {
        throw std::length_error("propose_dspark_block: block exceeds max_position_embeddings");
    }
    proposal.raw_block_size = gamma;

    // 1. Construct draft block input [anchor, noise, ..., noise] and expand to 4 streams.
    std::vector<int32_t> block_ids(static_cast<size_t>(gamma), cfg.dspark_noise_token_id);
    block_ids[0] = static_cast<int32_t>(anchor_token);
    Array emb = lookup_embed_tokens(embed_tokens, streamed_embed, block_ids, cfg.vocab_size);
    if (emb.dtype() != mx::bfloat16) {
        emb = mx::astype(emb, mx::bfloat16);
    }
    Array x = mhc_expand_streams(emb, cfg.hc_mult);

    const int block_start_pos = state.total_tokens;
    const Array plain_freqs = detail::plain_inv_freqs_gpu(cfg.qk_rope_head_dim, cfg.rope_theta);
    std::vector<int> block_positions(static_cast<size_t>(gamma));
    for (int j = 0; j < gamma; ++j) {
        block_positions[static_cast<size_t>(j)] = block_start_pos + j;
    }

    // 2. Parallel 3-stage backbone: mHC(SWA+VHA+inv_rope+WO-A+gate+WO-B) + mHC(Latent MoE).
    for (int s = 0; s < cfg.dspark_num_stages; ++s) {
        const auto& st = w.stages[static_cast<size_t>(s)];
        const auto& sa = st.attn;

        MhcMixes attn_mix = mhc_compute_mixes(x, st.attn_mhc, cfg, opts.exact_lanes);
        Array x_attn = mhc_pre_norm(x, attn_mix.pre, st.input_layernorm, cfg.rms_norm_eps);

        auto [q_down, kv_proj] = ernie55_project_qkv(x_attn, sa.packed_qkv, sa.linear_q_down_proj,
                                                    sa.linear_kv_proj, cfg.q_lora_rank, opts.exact_lanes);
        Array qr = rms_norm(q_down, sa.q_layernorm, cfg.rms_norm_eps, mx::bfloat16);
        Array q_up = ernie55_linear(qr, sa.linear_q_up_proj, opts.exact_lanes, mx::bfloat16);
        Array q_heads = mx::reshape(q_up, {gamma, cfg.num_attention_heads, cfg.head_dim});
        Array q_rot = rms_norm_hca_q_512_rope(
            q_heads, plain_freqs, block_positions,
            cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.rope_interleave, false, cfg.rms_norm_eps);

        // Staging draft KV is never written into the committed stage ring.
        Array kv_blk = hca_kv_rms_norm_rope(
            kv_proj, sa.kv_layernorm, plain_freqs, block_positions,
            cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.rope_interleave, cfg.rms_norm_eps);

        Array kv_hist = state.stage_rings[static_cast<size_t>(s)].read_recent_chronological(
            cfg.sliding_window);
        Array attn_out = dspark_swa_block_attention(
            q_rot, kv_hist, kv_blk, sa.attn_sink, cfg.head_dim, opts.causal_block_for_test);

        Array o_inv = cfg.use_vha_attention
            ? apply_vha_coalesced_opt_rope(
                  attn_out, sa.vha_postmix_U, sa.vha_postmix_V,
                  &plain_freqs, &block_positions,
                  cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.rope_interleave, true)
            : apply_partial_rope_positions(
                  attn_out, plain_freqs, block_positions,
                  cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.rope_interleave, true);

        Array wo_a = grouped_wo_a_project(o_inv, sa.linear_o_group_proj, opts.exact_lanes, mx::bfloat16);
        Array gate_logits = ernie55_linear(qr, sa.gate_proj, opts.exact_lanes, mx::float32);
        Array gated = gate_sigmoid_bf16_mul(wo_a, gate_logits);
        Array attn_proj = ernie55_linear(gated, sa.o_proj, opts.exact_lanes, mx::bfloat16);

        x = mhc_post_combine(x, attn_proj, attn_mix.post, attn_mix.comb);

        MhcMixes mlp_mix = mhc_compute_mixes(x, st.mlp_mhc, cfg, opts.exact_lanes);
        Array x_mlp = mhc_pre_norm(x, mlp_mix.pre, st.post_attention_layernorm, cfg.rms_norm_eps);
        auto [routed_y, shared_y] = latent_moe_forward_split(x_mlp, st.moe, cfg, opts.exact_lanes);
        x = mhc_post_combine_add2(x, routed_y, shared_y, mlp_mix.post, mlp_mix.comb);
    }

    // 3. Draft contract + norm + reused target LM head.
    Array h_pre_norm = mhc_contract_collapse(x, w.mhc_contract, cfg, std::nullopt, opts.exact_lanes);
    Array h_normed = mx::fast::rms_norm(h_pre_norm, w.norm, cfg.rms_norm_eps);
    Array base_logits = ernie55_head_project(h_normed, lm_head, opts.exact_lanes);

    const bool apply_mm = cfg.use_multimax && (multimax != nullptr);
    const bool eval_conf = opts.eval_confidence || (opts.confidence_threshold > 0.0f);
    std::vector<Array> step_latents;
    if (eval_conf) {
        step_latents.reserve(static_cast<size_t>(gamma));
    }
    std::vector<Array> all_step_logits;
    const bool keep_logits = opts.return_step_logits || (opts.temperature > 0.0f);
    if (keep_logits) {
        all_step_logits.reserve(static_cast<size_t>(gamma));
    }

    // 4. Sequential Markov recursion + post-add MultiMax + confidence head.
    if (opts.temperature <= 0.0f) {
        int32_t anchor_i32 = static_cast<int32_t>(anchor_token);
        Array prev_tok_gpu = detail::make_int32_array(&anchor_i32, {1});
        std::vector<Array> step_readouts;
        step_readouts.reserve(static_cast<size_t>(gamma));

        const std::optional<Ernie55MarkovShortlist> shortlist =
            (!keep_logits && apply_mm && w.markov_w2.format == WeightFormat::dense)
                ? ernie55_markov_shortlist_init(base_logits, w.markov_w2.weight, *multimax)
                : std::nullopt;
        const bool direct_w1_t =
            shortlist.has_value() && has_markov_w1_t && w.markov_w1_t->dtype() == mx::bfloat16;

        for (int j = 0; j < gamma; ++j) {
            if (shortlist.has_value()) {
                if (direct_w1_t) {
                    dspark_detail::markov_w1_t_hits.fetch_add(1, std::memory_order_relaxed);
                    if (eval_conf) {
                        step_latents.push_back(mx::take(*w.markov_w1_t, prev_tok_gpu, 0));
                    }
                    const int32_t r_idx = j;
                    auto step_res = ernie55_markov_step_fused(
                        *shortlist, *w.markov_w1_t, w.markov_w2.weight,
                        prev_tok_gpu, detail::make_int32_array(&r_idx, {1}));
                    step_readouts.push_back(std::move(step_res.readout));
                    if (j + 1 < gamma) {
                        prev_tok_gpu = std::move(step_res.next_tok);
                    }
                } else {
                    Array e_j(0.0f);
                    if (has_markov_w1_t) {
                        dspark_detail::markov_w1_t_hits.fetch_add(1, std::memory_order_relaxed);
                        e_j = mx::take(*w.markov_w1_t, prev_tok_gpu, 0);
                    } else {
                        Array e_col = mx::take(w.markov_w1, prev_tok_gpu, 1);
                        e_j = mx::transpose(e_col, {1, 0});
                    }
                    if (e_j.dtype() != mx::bfloat16) {
                        e_j = mx::astype(e_j, mx::bfloat16);
                    }
                    if (eval_conf) {
                        step_latents.push_back(e_j);
                    }
                    const int32_t zero_idx = 0;
                    const int32_t r_idx = j;
                    auto step_res = ernie55_markov_step_fused(
                        *shortlist, e_j, w.markov_w2.weight,
                        detail::make_int32_array(&zero_idx, {1}),
                        detail::make_int32_array(&r_idx, {1}));
                    step_readouts.push_back(std::move(step_res.readout));
                    if (j + 1 < gamma) {
                        prev_tok_gpu = std::move(step_res.next_tok);
                    }
                }
                continue;
            }
            Array e_j(0.0f);
            if (has_markov_w1_t) {
                dspark_detail::markov_w1_t_hits.fetch_add(1, std::memory_order_relaxed);
                e_j = mx::take(*w.markov_w1_t, prev_tok_gpu, 0);  // [1, rank]
            } else {
                Array e_col = mx::take(w.markov_w1, prev_tok_gpu, 1);  // [rank, 1]
                e_j = mx::transpose(e_col, {1, 0});                    // [1, rank]
            }
            if (e_j.dtype() != mx::bfloat16) {
                e_j = mx::astype(e_j, mx::bfloat16);
            }
            if (eval_conf) {
                step_latents.push_back(e_j);
            }
            Array bias_j = ernie55_linear(e_j, w.markov_w2, opts.exact_lanes, mx::float32);
            Array row_base = mx::slice(base_logits, {j, 0}, {j + 1, cfg.vocab_size});
            Array readout_j(0u);
            if (!keep_logits && apply_mm) {
                readout_j = dspark_add_multimax_readout(row_base, bias_j, *multimax);
            } else {
                Array raw_j = mx::add(row_base, bias_j);
                Array logits_j = apply_mm ? multimax_apply(raw_j, *multimax) : raw_j;
                if (keep_logits) {
                    all_step_logits.push_back(logits_j);
                }
                readout_j = vf::verify_readout(logits_j);
            }
            step_readouts.push_back(readout_j);
            if (j + 1 < gamma) {
                Array ok = mx::greater(mx::slice(readout_j, {0, 0}, {1, 1}), Array(0u, mx::uint32));
                Array next_id = mx::astype(mx::slice(readout_j, {0, 1}, {1, 2}), mx::int32);
                prev_tok_gpu = mx::reshape(mx::where(ok, next_id, Array(0, mx::int32)), {1});
            }
        }

        Array readouts_cat = (step_readouts.size() == 1)
            ? step_readouts[0]
            : mx::concatenate(step_readouts, 0);

        Array conf_logits(0.0f);
        std::vector<Array> to_eval;
        to_eval.push_back(readouts_cat);
        if (eval_conf) {
            Array e_all = (step_latents.size() == 1)
                ? step_latents[0]
                : mx::concatenate(step_latents, 0);
            Array h_bf16 = h_pre_norm.dtype() == mx::bfloat16
                ? h_pre_norm
                : mx::astype(h_pre_norm, mx::bfloat16);
            Array conf_in = mx::concatenate({h_bf16, e_all}, -1);
            conf_logits = mx::squeeze(
                ernie55_linear(conf_in, w.confidence_proj, opts.exact_lanes, mx::float32), -1);
            to_eval.push_back(conf_logits);
        }
        Array logits_cat(0.0f);
        if (keep_logits) {
            logits_cat = (all_step_logits.size() == 1)
                ? all_step_logits[0]
                : mx::concatenate(all_step_logits, 0);
            to_eval.push_back(logits_cat);
        }
        mx::eval(to_eval);

        const uint32_t* sel = readouts_cat.data<uint32_t>();
        proposal.draft_tokens.reserve(static_cast<size_t>(gamma));
        for (int j = 0; j < gamma; ++j) {
            if (!sel[2 * j]) {
                proposal.draft_tokens.clear();
                return proposal;
            }
            proposal.draft_tokens.push_back(sel[2 * j + 1]);
        }

        if (keep_logits) {
            proposal.step_logits = std::move(logits_cat);
        }
        if (eval_conf) {
            const float* cptr = conf_logits.data<float>();
            proposal.confidence_logits.resize(static_cast<size_t>(gamma));
            proposal.confidence_probs.resize(static_cast<size_t>(gamma));
            int keep_count = gamma;
            bool truncated = false;
            for (int j = 0; j < gamma; ++j) {
                const float logit = cptr[j];
                const float prob = 1.0f / (1.0f + std::exp(-logit));
                proposal.confidence_logits[static_cast<size_t>(j)] = logit;
                proposal.confidence_probs[static_cast<size_t>(j)] = prob;
                if (!truncated && opts.confidence_threshold > 0.0f &&
                    (!std::isfinite(prob) || prob < opts.confidence_threshold)) {
                    keep_count = j;
                    truncated = true;
                }
            }
            proposal.draft_tokens.resize(static_cast<size_t>(keep_count));
        }
    } else {
        std::mt19937_64 rng(opts.sample_seed);
        uint32_t prev_tok = anchor_token;
        proposal.draft_tokens.reserve(static_cast<size_t>(gamma));

        for (int j = 0; j < gamma; ++j) {
            int32_t prev_i32 = static_cast<int32_t>(prev_tok);
            Array prev_arr = detail::make_int32_array(&prev_i32, {1});
            Array e_j(0.0f);
            if (has_markov_w1_t) {
                dspark_detail::markov_w1_t_hits.fetch_add(1, std::memory_order_relaxed);
                e_j = mx::take(*w.markov_w1_t, prev_arr, 0);
            } else {
                e_j = mx::transpose(mx::take(w.markov_w1, prev_arr, 1), {1, 0});
            }
            if (e_j.dtype() != mx::bfloat16) {
                e_j = mx::astype(e_j, mx::bfloat16);
            }
            if (eval_conf) {
                step_latents.push_back(e_j);
            }
            Array bias_j = ernie55_linear(e_j, w.markov_w2, opts.exact_lanes, mx::float32);
            Array row_base = mx::slice(base_logits, {j, 0}, {j + 1, cfg.vocab_size});
            Array raw_j = mx::add(row_base, bias_j);
            Array logits_j = apply_mm ? multimax_apply(raw_j, *multimax) : raw_j;
            Array logits_c = mx::contiguous(logits_j);
            mx::eval(logits_c);
            all_step_logits.push_back(logits_c);

            auto probs = detail::softmax_probs_f64(
                logits_c.data<float>(), cfg.vocab_size, opts.temperature);
            prev_tok = detail::sample_categorical(probs, rng);
            proposal.draft_tokens.push_back(prev_tok);
        }

        proposal.step_logits = (all_step_logits.size() == 1)
            ? all_step_logits[0]
            : mx::concatenate(all_step_logits, 0);

        if (eval_conf) {
            Array e_all = (step_latents.size() == 1)
                ? step_latents[0]
                : mx::concatenate(step_latents, 0);
            Array h_bf16 = h_pre_norm.dtype() == mx::bfloat16
                ? h_pre_norm
                : mx::astype(h_pre_norm, mx::bfloat16);
            Array conf_in = mx::concatenate({h_bf16, e_all}, -1);
            Array conf_logits = mx::squeeze(
                ernie55_linear(conf_in, w.confidence_proj, opts.exact_lanes, mx::float32), -1);
            mx::eval(conf_logits);

            const float* cptr = conf_logits.data<float>();
            proposal.confidence_logits.resize(static_cast<size_t>(gamma));
            proposal.confidence_probs.resize(static_cast<size_t>(gamma));
            int keep_count = gamma;
            bool truncated = false;
            for (int j = 0; j < gamma; ++j) {
                const float logit = cptr[j];
                const float prob = 1.0f / (1.0f + std::exp(-logit));
                proposal.confidence_logits[static_cast<size_t>(j)] = logit;
                proposal.confidence_probs[static_cast<size_t>(j)] = prob;
                if (!truncated && opts.confidence_threshold > 0.0f &&
                    (!std::isfinite(prob) || prob < opts.confidence_threshold)) {
                    keep_count = j;
                    truncated = true;
                }
            }
            proposal.draft_tokens.resize(static_cast<size_t>(keep_count));
        }
    }

    return proposal;
}

struct DsparkProposeLane {
    const Ernie55DsparkState* state = nullptr;
    uint32_t anchor_token = 0;
    DsparkProposeOptions opts{};
};

// Run the 3-stage DSpark drafter for multiple lanes in one batched pass,
// reading backbone, lm_head, and Markov weights once across active lanes while
// keeping each lane's SWA-128 ring attention independent and read-only.
inline std::vector<DsparkProposal> propose_dspark_block_batch(
    const Ernie55Config& cfg,
    const Ernie55DsparkWeights& w,
    const Array& embed_tokens,
    const LmHead& lm_head,
    const MultiMaxWeights* multimax,
    std::span<const DsparkProposeLane> lanes,
    const glm_mmap_embed::Source* streamed_embed = nullptr) {
    std::vector<DsparkProposal> proposals(lanes.size());
    if (lanes.empty() || cfg.dspark_num_stages <= 0) {
        return proposals;
    }
    if (static_cast<int>(w.stages.size()) != cfg.dspark_num_stages) {
        throw std::logic_error("propose_dspark_block_batch: stage count mismatch");
    }
    bool has_markov_w1_t = false;
    if (w.markov_w1_t.has_value()) {
        if (w.markov_w1_t->ndim() != 2 ||
            w.markov_w1_t->shape(0) != cfg.vocab_size ||
            w.markov_w1_t->shape(1) != cfg.dspark_markov_rank) {
            throw std::invalid_argument(
                "propose_dspark_block_batch: markov_w1_t must be [vocab_size, rank]");
        }
        has_markov_w1_t = true;
    } else if (w.markov_w1.ndim() != 2 ||
               w.markov_w1.shape(0) != cfg.dspark_markov_rank ||
               w.markov_w1.shape(1) != cfg.vocab_size) {
        throw std::invalid_argument(
            "propose_dspark_block_batch: markov_w1 must be [rank, vocab_size]");
    }
    if (w.markov_w2.out_dim != cfg.vocab_size || w.markov_w2.in_dim != cfg.dspark_markov_rank) {
        throw std::invalid_argument(
            "propose_dspark_block_batch: markov_w2 must be [vocab_size, rank]");
    }

    const size_t num_lanes = lanes.size();
    std::vector<int> gammas(num_lanes, 0);
    std::vector<int> row_offs(num_lanes, 0);
    int total_rows = 0;
    int max_gamma = 0;
    bool can_batch = (num_lanes >= 2) &&
                     ernie55_batch_propose_enabled() &&
                     (mx::default_device() == mx::Device::gpu);
    const bool exact_lanes = lanes[0].opts.exact_lanes;
    const bool causal_block = lanes[0].opts.causal_block_for_test;
    bool any_eval_conf = false;
    bool any_keep_logits = false;

    for (size_t i = 0; i < num_lanes; ++i) {
        const auto& lane = lanes[i];
        if (!lane.state ||
            static_cast<int>(lane.state->stage_rings.size()) != cfg.dspark_num_stages) {
            throw std::logic_error("propose_dspark_block_batch: stage count mismatch");
        }
        if (lane.anchor_token >= static_cast<uint32_t>(cfg.vocab_size)) {
            throw std::out_of_range("propose_dspark_block_batch: anchor_token out of vocab range");
        }
        const int g = (lane.opts.gamma > 0) ? lane.opts.gamma : cfg.dspark_block_size;
        if (g < 1 || g > cfg.dspark_block_size) {
            throw std::invalid_argument(
                "propose_dspark_block_batch: gamma must be in [1, dspark_block_size]");
        }
        if (lane.state->total_tokens + g > cfg.max_position_embeddings) {
            throw std::length_error(
                "propose_dspark_block_batch: block exceeds max_position_embeddings");
        }
        gammas[i] = g;
        row_offs[i] = total_rows;
        total_rows += g;
        max_gamma = std::max(max_gamma, g);
        proposals[i].raw_block_size = g;
        if (lane.opts.temperature > 0.0f ||
            !lane.opts.exact_lanes ||
            lane.opts.exact_lanes != exact_lanes ||
            lane.opts.causal_block_for_test != causal_block) {
            can_batch = false;
        }
        if (lane.opts.eval_confidence || lane.opts.confidence_threshold > 0.0f) {
            any_eval_conf = true;
        }
        if (lane.opts.return_step_logits) {
            any_keep_logits = true;
        }
    }

    if (!can_batch) {
        for (size_t i = 0; i < num_lanes; ++i) {
            proposals[i] = propose_dspark_block(
                cfg, w, embed_tokens, lm_head, multimax,
                *lanes[i].state, lanes[i].anchor_token, lanes[i].opts, streamed_embed);
        }
        return proposals;
    }

    dspark_detail::batch_propose_hits.fetch_add(1, std::memory_order_relaxed);

    // 1. Construct concatenated draft block inputs [total_rows] and expand to 4 streams.
    std::vector<int32_t> block_ids(static_cast<size_t>(total_rows), cfg.dspark_noise_token_id);
    std::vector<int> block_positions(static_cast<size_t>(total_rows), 0);
    for (size_t i = 0; i < num_lanes; ++i) {
        const int base_row = row_offs[i];
        const int start_pos = lanes[i].state->total_tokens;
        block_ids[static_cast<size_t>(base_row)] = static_cast<int32_t>(lanes[i].anchor_token);
        for (int j = 0; j < gammas[i]; ++j) {
            block_positions[static_cast<size_t>(base_row + j)] = start_pos + j;
        }
    }
    Array emb = lookup_embed_tokens(embed_tokens, streamed_embed, block_ids, cfg.vocab_size);
    if (emb.dtype() != mx::bfloat16) {
        emb = mx::astype(emb, mx::bfloat16);
    }
    Array x = mhc_expand_streams(emb, cfg.hc_mult);
    const Array plain_freqs = detail::plain_inv_freqs_gpu(cfg.qk_rope_head_dim, cfg.rope_theta);

    // 2. Batched 3-stage backbone with per-lane SWA-128 ring attention.
    for (int s = 0; s < cfg.dspark_num_stages; ++s) {
        const auto& st = w.stages[static_cast<size_t>(s)];
        const auto& sa = st.attn;

        MhcMixes attn_mix = mhc_compute_mixes(x, st.attn_mhc, cfg, exact_lanes);
        Array x_attn = mhc_pre_norm(x, attn_mix.pre, st.input_layernorm, cfg.rms_norm_eps);

        auto [q_down, kv_proj] = ernie55_project_qkv(
            x_attn, sa.packed_qkv, sa.linear_q_down_proj,
            sa.linear_kv_proj, cfg.q_lora_rank, exact_lanes);
        Array qr = rms_norm(q_down, sa.q_layernorm, cfg.rms_norm_eps, mx::bfloat16);
        Array q_up = ernie55_linear(qr, sa.linear_q_up_proj, exact_lanes, mx::bfloat16);
        Array q_heads = mx::reshape(q_up, {total_rows, cfg.num_attention_heads, cfg.head_dim});
        Array q_rot = rms_norm_hca_q_512_rope(
            q_heads, plain_freqs, block_positions,
            cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.rope_interleave, false, cfg.rms_norm_eps);

        Array kv_blk = hca_kv_rms_norm_rope(
            kv_proj, sa.kv_layernorm, plain_freqs, block_positions,
            cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.rope_interleave, cfg.rms_norm_eps);

        std::vector<Array> attn_parts;
        attn_parts.reserve(num_lanes);
        for (size_t i = 0; i < num_lanes; ++i) {
            const int r0 = row_offs[i];
            const int r1 = r0 + gammas[i];
            Array q_i = mx::slice(q_rot, {r0, 0, 0}, {r1, cfg.num_attention_heads, cfg.head_dim});
            Array kv_blk_i = mx::slice(kv_blk, {r0, 0}, {r1, cfg.head_dim});
            Array kv_hist_i = lanes[i].state->stage_rings[static_cast<size_t>(s)]
                                  .read_recent_chronological(cfg.sliding_window);
            attn_parts.push_back(dspark_swa_block_attention(
                q_i, kv_hist_i, kv_blk_i, sa.attn_sink, cfg.head_dim, causal_block));
        }
        Array attn_out = mx::concatenate(attn_parts, 0);

        Array o_inv = cfg.use_vha_attention
            ? apply_vha_coalesced_opt_rope(
                  attn_out, sa.vha_postmix_U, sa.vha_postmix_V,
                  &plain_freqs, &block_positions,
                  cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.rope_interleave, true)
            : apply_partial_rope_positions(
                  attn_out, plain_freqs, block_positions,
                  cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.rope_interleave, true);

        Array wo_a = grouped_wo_a_project(o_inv, sa.linear_o_group_proj, exact_lanes, mx::bfloat16);
        Array gate_logits = ernie55_linear(qr, sa.gate_proj, exact_lanes, mx::float32);
        Array gated = gate_sigmoid_bf16_mul(wo_a, gate_logits);
        Array attn_proj = ernie55_linear(gated, sa.o_proj, exact_lanes, mx::bfloat16);

        x = mhc_post_combine(x, attn_proj, attn_mix.post, attn_mix.comb);

        MhcMixes mlp_mix = mhc_compute_mixes(x, st.mlp_mhc, cfg, exact_lanes);
        Array x_mlp = mhc_pre_norm(x, mlp_mix.pre, st.post_attention_layernorm, cfg.rms_norm_eps);
        auto [routed_y, shared_y] = latent_moe_forward_split(x_mlp, st.moe, cfg, exact_lanes);
        x = mhc_post_combine_add2(x, routed_y, shared_y, mlp_mix.post, mlp_mix.comb);
    }

    // 3. Draft contract + norm + single batched LM head across all lanes.
    Array h_pre_norm = mhc_contract_collapse(x, w.mhc_contract, cfg, std::nullopt, exact_lanes);
    Array h_normed = mx::fast::rms_norm(h_pre_norm, w.norm, cfg.rms_norm_eps);
    Array base_logits = ernie55_head_project(h_normed, lm_head, exact_lanes);

    const bool apply_mm = cfg.use_multimax && (multimax != nullptr);
    std::vector<Array> step_readouts;
    step_readouts.reserve(static_cast<size_t>(max_gamma));
    std::vector<Array> step_latents;
    std::vector<int32_t> conf_row_order;
    if (any_eval_conf) {
        step_latents.reserve(static_cast<size_t>(max_gamma));
        conf_row_order.reserve(static_cast<size_t>(total_rows));
    }
    std::vector<Array> all_step_logits;
    if (any_keep_logits) {
        all_step_logits.reserve(static_cast<size_t>(max_gamma));
    }

    // 4. Batched greedy Markov recursion across draft positions j = 0 .. max_gamma - 1.
    const std::optional<Ernie55MarkovShortlist> shortlist =
        (!any_keep_logits && apply_mm && w.markov_w2.format == WeightFormat::dense)
            ? ernie55_markov_shortlist_init(base_logits, w.markov_w2.weight, *multimax)
            : std::nullopt;
    const bool direct_w1_t =
        shortlist.has_value() && has_markov_w1_t && w.markov_w1_t->dtype() == mx::bfloat16;

    std::vector<size_t> active_j(num_lanes);
    std::vector<int32_t> init_prev(num_lanes);
    for (size_t i = 0; i < num_lanes; ++i) {
        active_j[i] = i;
        init_prev[i] = static_cast<int32_t>(lanes[i].anchor_token);
    }
    Array prev_tok_gpu = detail::make_int32_array(init_prev.data(), {static_cast<int>(num_lanes)});
    std::vector<std::vector<size_t>> step_active_lanes;
    step_active_lanes.reserve(static_cast<size_t>(max_gamma));

    for (int j = 0; j < max_gamma; ++j) {
        step_active_lanes.push_back(active_j);
        const int m_j = static_cast<int>(active_j.size());

        if (shortlist.has_value() && m_j <= 4) {
            std::vector<int32_t> row_idx(static_cast<size_t>(m_j));
            for (int k = 0; k < m_j; ++k) {
                row_idx[static_cast<size_t>(k)] = row_offs[active_j[static_cast<size_t>(k)]] + j;
            }
            Array row_idx_arr = detail::make_int32_array(row_idx.data(), {m_j});
            Ernie55MarkovStepResult step_res{Array(0u), Array(0)};
            if (direct_w1_t) {
                dspark_detail::markov_w1_t_hits.fetch_add(1, std::memory_order_relaxed);
                if (any_eval_conf) {
                    step_latents.push_back(mx::take(*w.markov_w1_t, prev_tok_gpu, 0));
                    for (const size_t lane_idx : active_j) {
                        conf_row_order.push_back(row_offs[lane_idx] + j);
                    }
                }
                step_res = ernie55_markov_step_fused(
                    *shortlist, *w.markov_w1_t, w.markov_w2.weight, prev_tok_gpu, row_idx_arr);
            } else {
                Array e_j(0.0f);
                if (has_markov_w1_t) {
                    dspark_detail::markov_w1_t_hits.fetch_add(1, std::memory_order_relaxed);
                    e_j = mx::take(*w.markov_w1_t, prev_tok_gpu, 0);
                } else {
                    Array e_col = mx::take(w.markov_w1, prev_tok_gpu, 1);
                    e_j = mx::transpose(e_col, {1, 0});
                }
                if (e_j.dtype() != mx::bfloat16) {
                    e_j = mx::astype(e_j, mx::bfloat16);
                }
                if (any_eval_conf) {
                    step_latents.push_back(e_j);
                    for (const size_t lane_idx : active_j) {
                        conf_row_order.push_back(row_offs[lane_idx] + j);
                    }
                }
                std::array<int32_t, 4> seq_idx = {0, 1, 2, 3};
                step_res = ernie55_markov_step_fused(
                    *shortlist, e_j, w.markov_w2.weight,
                    detail::make_int32_array(seq_idx.data(), {m_j}), row_idx_arr);
            }
            step_readouts.push_back(std::move(step_res.readout));

            if (j + 1 < max_gamma) {
                std::vector<size_t> next_active;
                std::vector<int32_t> keep_pos;
                next_active.reserve(active_j.size());
                keep_pos.reserve(active_j.size());
                for (size_t k = 0; k < active_j.size(); ++k) {
                    if (j + 1 < gammas[active_j[k]]) {
                        next_active.push_back(active_j[k]);
                        keep_pos.push_back(static_cast<int32_t>(k));
                    }
                }
                if (next_active.size() == active_j.size()) {
                    prev_tok_gpu = std::move(step_res.next_tok);
                } else {
                    const int m_next = static_cast<int>(next_active.size());
                    prev_tok_gpu = mx::take(
                        step_res.next_tok,
                        detail::make_int32_array(keep_pos.data(), {m_next}), 0);
                }
                active_j = std::move(next_active);
            }
            continue;
        }

        Array e_j(0.0f);
        if (has_markov_w1_t) {
            dspark_detail::markov_w1_t_hits.fetch_add(1, std::memory_order_relaxed);
            e_j = mx::take(*w.markov_w1_t, prev_tok_gpu, 0);  // [m_j, rank]
        } else {
            Array e_col = mx::take(w.markov_w1, prev_tok_gpu, 1);  // [rank, m_j]
            e_j = mx::transpose(e_col, {1, 0});                    // [m_j, rank]
        }
        if (e_j.dtype() != mx::bfloat16) {
            e_j = mx::astype(e_j, mx::bfloat16);
        }
        if (any_eval_conf) {
            step_latents.push_back(e_j);
            for (const size_t lane_idx : active_j) {
                conf_row_order.push_back(row_offs[lane_idx] + j);
            }
        }

        Array bias_j = ernie55_linear(e_j, w.markov_w2, exact_lanes, mx::float32);
        Array row_base_j(0.0f);
        if (m_j == 1) {
            const int r = row_offs[active_j[0]] + j;
            row_base_j = mx::slice(base_logits, {r, 0}, {r + 1, cfg.vocab_size});
        } else {
            std::vector<int32_t> row_idx(static_cast<size_t>(m_j));
            for (int k = 0; k < m_j; ++k) {
                row_idx[static_cast<size_t>(k)] = row_offs[active_j[static_cast<size_t>(k)]] + j;
            }
            row_base_j = mx::take(base_logits, detail::make_int32_array(row_idx.data(), {m_j}), 0);
        }

        Array readout_j(0u);
        if (!any_keep_logits && apply_mm) {
            readout_j = dspark_add_multimax_readout(row_base_j, bias_j, *multimax);
        } else {
            Array raw_j = mx::add(row_base_j, bias_j);
            Array logits_j = apply_mm ? multimax_apply(raw_j, *multimax) : raw_j;
            if (any_keep_logits) {
                all_step_logits.push_back(logits_j);
            }
            readout_j = vf::verify_readout(logits_j);
        }
        step_readouts.push_back(readout_j);

        if (j + 1 < max_gamma) {
            std::vector<size_t> next_active;
            std::vector<int32_t> keep_pos;
            next_active.reserve(active_j.size());
            keep_pos.reserve(active_j.size());
            for (size_t k = 0; k < active_j.size(); ++k) {
                if (j + 1 < gammas[active_j[k]]) {
                    next_active.push_back(active_j[k]);
                    keep_pos.push_back(static_cast<int32_t>(k));
                }
            }
            const int m_next = static_cast<int>(next_active.size());
            Array readout_next = (next_active.size() == active_j.size())
                ? readout_j
                : mx::take(readout_j, detail::make_int32_array(keep_pos.data(), {m_next}), 0);
            Array ok = mx::greater(mx::slice(readout_next, {0, 0}, {m_next, 1}), Array(0u, mx::uint32));
            Array next_id = mx::astype(mx::slice(readout_next, {0, 1}, {m_next, 2}), mx::int32);
            prev_tok_gpu = mx::reshape(mx::where(ok, next_id, Array(0, mx::int32)), {m_next});
            active_j = std::move(next_active);
        }
    }

    Array readouts_cat = (step_readouts.size() == 1)
        ? step_readouts[0]
        : mx::concatenate(step_readouts, 0);

    Array conf_logits(0.0f);
    std::vector<Array> to_eval;
    to_eval.push_back(readouts_cat);
    if (any_eval_conf) {
        Array e_all = (step_latents.size() == 1)
            ? step_latents[0]
            : mx::concatenate(step_latents, 0);
        Array h_bf16 = h_pre_norm.dtype() == mx::bfloat16
            ? h_pre_norm
            : mx::astype(h_pre_norm, mx::bfloat16);
        Array h_ordered = mx::take(
            h_bf16, detail::make_int32_array(conf_row_order.data(), {total_rows}), 0);
        Array conf_in = mx::concatenate({h_ordered, e_all}, -1);
        conf_logits = mx::squeeze(
            ernie55_linear(conf_in, w.confidence_proj, exact_lanes, mx::float32), -1);
        to_eval.push_back(conf_logits);
    }
    Array logits_cat(0.0f);
    if (any_keep_logits) {
        logits_cat = (all_step_logits.size() == 1)
            ? all_step_logits[0]
            : mx::concatenate(all_step_logits, 0);
        to_eval.push_back(logits_cat);
    }
    mx::eval(to_eval);

    // 5. Unpack per-lane draft tokens, confidence scores, and optional logits with row isolation.
    const uint32_t* sel = readouts_cat.data<uint32_t>();
    const float* cptr = any_eval_conf ? conf_logits.data<float>() : nullptr;
    std::vector<bool> lane_nonfinite(num_lanes, false);
    std::vector<std::vector<int32_t>> lane_logit_rows;
    if (any_keep_logits) {
        lane_logit_rows.resize(num_lanes);
    }
    for (size_t i = 0; i < num_lanes; ++i) {
        proposals[i].draft_tokens.reserve(static_cast<size_t>(gammas[i]));
        if (lanes[i].opts.eval_confidence || lanes[i].opts.confidence_threshold > 0.0f) {
            proposals[i].confidence_logits.reserve(static_cast<size_t>(gammas[i]));
            proposals[i].confidence_probs.reserve(static_cast<size_t>(gammas[i]));
        }
    }

    int flat = 0;
    for (int j = 0; j < max_gamma; ++j) {
        for (const size_t lane_idx : step_active_lanes[static_cast<size_t>(j)]) {
            const uint32_t ok = sel[2 * flat];
            const uint32_t tok = sel[2 * flat + 1];
            if (!ok) {
                lane_nonfinite[lane_idx] = true;
            } else if (!lane_nonfinite[lane_idx]) {
                proposals[lane_idx].draft_tokens.push_back(tok);
            }
            if (any_eval_conf &&
                (lanes[lane_idx].opts.eval_confidence || lanes[lane_idx].opts.confidence_threshold > 0.0f)) {
                const float logit = cptr[flat];
                const float prob = 1.0f / (1.0f + std::exp(-logit));
                proposals[lane_idx].confidence_logits.push_back(logit);
                proposals[lane_idx].confidence_probs.push_back(prob);
            }
            if (any_keep_logits && lanes[lane_idx].opts.return_step_logits) {
                lane_logit_rows[lane_idx].push_back(flat);
            }
            ++flat;
        }
    }

    for (size_t i = 0; i < num_lanes; ++i) {
        if (lane_nonfinite[i]) {
            proposals[i].draft_tokens.clear();
            proposals[i].confidence_logits.clear();
            proposals[i].confidence_probs.clear();
            continue;
        }
        if (any_keep_logits && lanes[i].opts.return_step_logits) {
            Array idx = detail::make_int32_array(
                lane_logit_rows[i].data(), {static_cast<int>(lane_logit_rows[i].size())});
            proposals[i].step_logits = mx::take(logits_cat, idx, 0);
        }
        if (lanes[i].opts.confidence_threshold > 0.0f) {
            int keep_count = gammas[i];
            for (int j = 0; j < gammas[i]; ++j) {
                const float prob = proposals[i].confidence_probs[static_cast<size_t>(j)];
                if (!std::isfinite(prob) || prob < lanes[i].opts.confidence_threshold) {
                    keep_count = j;
                    break;
                }
            }
            proposals[i].draft_tokens.resize(static_cast<size_t>(keep_count));
        }
    }

    return proposals;
}

// ---------------------------------------------------------------------------
// Accepted-Prefix Verification and Rollback Helpers
// ---------------------------------------------------------------------------

struct DsparkVerifyResult {
    std::vector<uint32_t> emitted_tokens;
    int accepted_drafts = 0;   // number of accepted draft tokens in [0, K]
    int kept_verify_rows = 0;  // accepted_drafts + 1 (anchor + accepted drafts)
    int new_committed_len = 0; // base_pos + kept_verify_rows
    uint32_t next_anchor = 0;  // emitted_tokens.back()
};

// Greedy accepted-prefix verification from precomputed target argmax IDs.
// target_argmax must have length draft_tokens.size() + 1.
inline DsparkVerifyResult verify_dspark_greedy_ids(const std::vector<uint32_t>& draft_tokens,
                                                   const std::vector<uint32_t>& target_argmax,
                                                   int base_pos) {
    const size_t k = draft_tokens.size();
    if (target_argmax.size() != k + 1) {
        throw std::invalid_argument("verify_dspark_greedy_ids: target_argmax length must be K + 1");
    }
    DsparkVerifyResult res;
    res.emitted_tokens.reserve(k + 1);

    int accepted = 0;
    for (size_t i = 0; i < k; ++i) {
        if (target_argmax[i] == draft_tokens[i]) {
            res.emitted_tokens.push_back(draft_tokens[i]);
            ++accepted;
        } else {
            res.emitted_tokens.push_back(target_argmax[i]);
            res.accepted_drafts = accepted;
            res.kept_verify_rows = accepted + 1;
            res.new_committed_len = base_pos + res.kept_verify_rows;
            res.next_anchor = res.emitted_tokens.back();
            return res;
        }
    }

    // All K drafts matched: emit bonus token from verify row K.
    res.emitted_tokens.push_back(target_argmax[k]);
    res.accepted_drafts = static_cast<int>(k);
    res.kept_verify_rows = static_cast<int>(k) + 1;
    res.new_committed_len = base_pos + res.kept_verify_rows;
    res.next_anchor = res.emitted_tokens.back();
    return res;
}

// Read the greedy token of every verify row in one evaluation.
// Uses vf::verify_readout so lowest-ID tie-breaking and finiteness checks match the engine.
inline std::vector<uint32_t> read_verify_targets(const Array& target_logits) {
    Array readout = vf::verify_readout(target_logits);
    mx::eval(readout);
    const uint32_t* ptr = readout.data<uint32_t>();
    std::vector<uint32_t> targets(static_cast<size_t>(target_logits.shape(0)));
    for (size_t i = 0; i < targets.size(); ++i) {
        if (!ptr[2 * i]) {
            throw std::runtime_error("non-finite ERNIE 5.5 verify logits");
        }
        targets[i] = ptr[2 * i + 1];
    }
    return targets;
}

// Greedy accepted-prefix verification directly from target verify logits [K + 1, vocab_size].
inline DsparkVerifyResult verify_dspark_greedy(const std::vector<uint32_t>& draft_tokens,
                                               const Array& target_logits,
                                               int base_pos) {
    const int k = static_cast<int>(draft_tokens.size());
    if (target_logits.ndim() != 2 || target_logits.shape(0) != k + 1) {
        throw std::invalid_argument("verify_dspark_greedy: target_logits must be [K + 1, vocab]");
    }
    return verify_dspark_greedy_ids(draft_tokens, read_verify_targets(target_logits), base_pos);
}

// Lossless sampled rejection/correction verification with deterministic RNG.
// draft_logits must be [>= K, vocab_size] and target_logits must be [K + 1, vocab_size].
inline DsparkVerifyResult verify_dspark_sampled(const std::vector<uint32_t>& draft_tokens,
                                                const Array& draft_logits,
                                                const Array& target_logits,
                                                float temperature,
                                                int base_pos,
                                                std::mt19937_64& rng) {
    const int k = static_cast<int>(draft_tokens.size());
    if (!(temperature > 0.0f)) {
        throw std::invalid_argument("verify_dspark_sampled: temperature must be positive");
    }
    if (target_logits.ndim() != 2 || target_logits.shape(0) != k + 1) {
        throw std::invalid_argument("verify_dspark_sampled: target_logits must be [K + 1, vocab]");
    }
    const int vocab = target_logits.shape(1);
    if (k > 0 && (draft_logits.ndim() != 2 || draft_logits.shape(0) < k ||
                  draft_logits.shape(1) != vocab)) {
        throw std::invalid_argument("verify_dspark_sampled: draft_logits shape mismatch");
    }

    Array t_f32 = mx::contiguous(
        target_logits.dtype() == mx::float32 ? target_logits : mx::astype(target_logits, mx::float32));
    Array d_f32 = (k > 0)
        ? mx::contiguous(draft_logits.dtype() == mx::float32
                             ? draft_logits
                             : mx::astype(draft_logits, mx::float32))
        : mx::zeros({0, vocab}, mx::float32);
    if (k > 0) {
        mx::eval({t_f32, d_f32});
    } else {
        mx::eval(t_f32);
    }

    const float* t_ptr = t_f32.data<float>();
    const float* d_ptr = (k > 0) ? d_f32.data<float>() : nullptr;
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    DsparkVerifyResult res;
    res.emitted_tokens.reserve(static_cast<size_t>(k + 1));

    int accepted = 0;
    for (int i = 0; i < k; ++i) {
        const uint32_t tok = draft_tokens[static_cast<size_t>(i)];
        if (tok >= static_cast<uint32_t>(vocab)) {
            throw std::out_of_range("verify_dspark_sampled: draft token out of vocab range");
        }
        auto p = detail::softmax_probs_f64(t_ptr + static_cast<size_t>(i) * vocab, vocab, temperature);
        auto q = detail::softmax_probs_f64(d_ptr + static_cast<size_t>(i) * vocab, vocab, temperature);

        const double p_x = p[tok];
        const double q_x = q[tok];
        const double alpha = (q_x > 0.0) ? std::min(1.0, p_x / q_x) : (p_x > 0.0 ? 1.0 : 0.0);
        if (uni(rng) < alpha) {
            res.emitted_tokens.push_back(tok);
            ++accepted;
        } else {
            std::vector<double> residual(static_cast<size_t>(vocab), 0.0);
            double res_sum = 0.0;
            for (int v = 0; v < vocab; ++v) {
                const double diff = p[static_cast<size_t>(v)] - q[static_cast<size_t>(v)];
                if (diff > 0.0) {
                    residual[static_cast<size_t>(v)] = diff;
                    res_sum += diff;
                }
            }
            uint32_t corr = 0;
            if (res_sum > 0.0) {
                const double inv = 1.0 / res_sum;
                for (double& r : residual) {
                    r *= inv;
                }
                corr = detail::sample_categorical(residual, rng);
            } else {
                corr = detail::sample_categorical(p, rng);
            }
            res.emitted_tokens.push_back(corr);
            res.accepted_drafts = accepted;
            res.kept_verify_rows = accepted + 1;
            res.new_committed_len = base_pos + res.kept_verify_rows;
            res.next_anchor = corr;
            return res;
        }
    }

    // All K drafts accepted: sample bonus token from verify row K.
    auto p_bonus = detail::softmax_probs_f64(
        t_ptr + static_cast<size_t>(k) * vocab, vocab, temperature);
    const uint32_t bonus = detail::sample_categorical(p_bonus, rng);
    res.emitted_tokens.push_back(bonus);
    res.accepted_drafts = k;
    res.kept_verify_rows = k + 1;
    res.new_committed_len = base_pos + res.kept_verify_rows;
    res.next_anchor = bonus;
    return res;
}

inline DsparkVerifyResult verify_dspark_sampled(const std::vector<uint32_t>& draft_tokens,
                                                const Array& draft_logits,
                                                const Array& target_logits,
                                                float temperature,
                                                int base_pos,
                                                uint64_t seed) {
    std::mt19937_64 rng(seed);
    return verify_dspark_sampled(draft_tokens, draft_logits, target_logits,
                                 temperature, base_pos, rng);
}

}  // namespace vf::ernie55
