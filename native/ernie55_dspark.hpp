#pragma once

// Native 3-stage DSpark speculative drafter for ERNIE 5.5 Flash Preview.
// Reuses vf::ernie55 mHC, Latent MoE MXFP4, grouped WO-A, MultiMax,
// VHA post-mixing, partial interleaved RoPE, and COW HcaSwaRing state.

#include "ernie55_attn.hpp"
#include "ernie55_blocks.hpp"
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

namespace dspark_detail {

inline std::atomic<uint64_t> fold_mean_hits{0};
inline std::atomic<uint64_t> add_multimax_readout_hits{0};
inline std::atomic<uint64_t> prefill_tail_skipped_rows{0};
inline std::atomic<uint64_t> cohort_commit_hits{0};
inline std::atomic<uint64_t> markov_w1_t_hits{0};
inline std::atomic<uint64_t> batch_propose_hits{0};

}  // namespace dspark_detail

inline uint64_t dspark_fold_mean_hit_count() noexcept {
    return dspark_detail::fold_mean_hits.load(std::memory_order_relaxed);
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

inline uint64_t dspark_markov_w1_t_hit_count() noexcept {
    return dspark_detail::markov_w1_t_hits.load(std::memory_order_relaxed);
}

inline uint64_t dspark_batch_propose_hit_count() noexcept {
    return dspark_detail::batch_propose_hits.load(std::memory_order_relaxed);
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

// Run the 3-stage DSpark drafter without mutating committed context rings.
// Draft tokens sit at [state.total_tokens .. state.total_tokens + gamma - 1]
// with input IDs [anchor_token, noise_token_id, ..., noise_token_id].
inline DsparkProposal propose_dspark_block(const Ernie55Config& cfg,
                                           const Ernie55DsparkWeights& w,
                                           const Array& embed_tokens,
                                           const LinearWeight& lm_head,
                                           const MultiMaxWeights* multimax,
                                           const Ernie55DsparkState& state,
                                           uint32_t anchor_token,
                                           const DsparkProposeOptions& opts = {}) {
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
    Array tok_arr = detail::make_int32_array(block_ids.data(), {gamma});
    Array emb = mx::take(embed_tokens, tok_arr, 0);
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
    Array base_logits = ernie55_linear(h_normed, lm_head, opts.exact_lanes, mx::float32);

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

        for (int j = 0; j < gamma; ++j) {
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
    const LinearWeight& lm_head,
    const MultiMaxWeights* multimax,
    std::span<const DsparkProposeLane> lanes) {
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
                *lanes[i].state, lanes[i].anchor_token, lanes[i].opts);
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
    Array tok_arr = detail::make_int32_array(block_ids.data(), {total_rows});
    Array emb = mx::take(embed_tokens, tok_arr, 0);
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
    Array base_logits = ernie55_linear(h_normed, lm_head, exact_lanes, mx::float32);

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
