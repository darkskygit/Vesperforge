#pragma once

// Checkpoint-local 3-layer DSpark speculative draft model for DeepSeek-V4.1:
//   - Target layer tap mean folding in FP32 left-associative order
//   - Zero-overhead trailing-window kv_proj_only context injection into DR=256 BF16 rings
//   - Non-causal bidirectional block attention over [history, block] with FP32 attn_sink
//   - Sequential rank-256 Markov bigram head with lowest-ID tie breaking
//   - Optional confidence head truncation over [hidden_before_norm, markov_latent]

#include "deepseek41_block.hpp"
#include "sampling_readout.hpp"
#include "text_readout.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace vf::dsv41 {

// VESPERFORGE_DSV41_DSPARK_BATCH_K overrides the per-lane cap from 0 to 5.
inline int resolve_dspark_batch_k(const char* override_k, size_t width, bool trellis,
                                  int gpu_cores, uint64_t physical_bytes, uint64_t working_set_bytes) {
    if (override_k) {
        char* end = nullptr;
        const long value = std::strtol(override_k, &end, 10);
        return end != override_k && *end == '\0' && value >= 0 ? static_cast<int>(std::min(value, 5L)) : 0;
    }
    constexpr uint64_t gib = 1ULL << 30;
    return width >= 2 && width <= 4 && trellis && gpu_cores > 32 &&
           physical_bytes >= 192 * gib && working_set_bytes >= 160 * gib ? 3 : 0;
}

struct DsparkProposal {
    std::vector<uint32_t> draft_tokens;
    std::vector<Array> draft_q_probs;
    std::vector<float> confidence_logits;
    std::vector<float> confidence_probs;
    int raw_block_size = 0;
};

// Drafts to keep under the confidence head: draft j survives verification with probability
// S_j = prob_0 * ... * prob_j. A nonempty block always keeps the first valid token.
// A threshold of 0 or less, or NaN, keeps every draft. A NaN product stops the block.
inline int dspark_confident_drafts(const std::vector<float>& probs, float threshold) {
    if (!(threshold > 0.0f)) {
        return static_cast<int>(probs.size());
    }
    float survival = 1.0f;
    for (size_t j = 0; j < probs.size(); ++j) {
        survival *= probs[j];
        if (!(survival >= threshold)) {
            return std::max(1, static_cast<int>(j));
        }
    }
    return static_cast<int>(probs.size());
}

// Set VESPERFORGE_DSV41_MARKOV_FUSED=0 to fall back to the unfused Markov readout loop.
inline bool dspark_markov_fused_enabled() {
    const char* env = std::getenv("VESPERFORGE_DSV41_MARKOV_FUSED");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

inline thread_local uint64_t dspark_markov_fused_calls = 0;
inline thread_local uint64_t dspark_markov_shortlist_calls = 0;

inline bool supports_dspark_markov_fused(const Weights& weights,
                                         const std::string& embed_key,
                                         const std::string& head_key,
                                         int vocab,
                                         int lanes) {
    if (!dspark_markov_fused_enabled() || mx::default_device() != mx::Device::gpu) {
        return false;
    }
    if (lanes < 1 || lanes > 8 || vocab < 1024) {
        return false;
    }
    if (weights.has(embed_key + ".scales") || weights.has(head_key + ".scales")) {
        return false;
    }
    const auto& emb_w = weights.get(embed_key + ".weight");
    const auto& head_w = weights.get(head_key + ".weight");
    if (emb_w.ndim() != 2 || head_w.ndim() != 2 ||
        emb_w.dtype() != mx::bfloat16 || head_w.dtype() != mx::bfloat16 ||
        !vf::is_known_row_contiguous(emb_w) || !vf::is_known_row_contiguous(head_w)) {
        return false;
    }
    const int rank = emb_w.shape(1);
    return emb_w.shape(0) == vocab && head_w.shape(0) == vocab && head_w.shape(1) == rank &&
           rank >= 128 && rank <= 512 && (rank % 128) == 0;
}

// Cache only the norm of the largest head row. The weak buffer identity keeps
// this scalar tied to the immutable weights without holding their allocation.
inline float dspark_markov_max_row_norm(const Array& head_w) {
    struct Cache {
        std::weak_ptr<mx::array::Data> buffer;
        int64_t offset = 0;
        int vocab = 0;
        float norm = 0.0f;
    };
    static thread_local Cache cache;
    auto head_c = vf::is_known_row_contiguous(head_w) ? head_w : mx::contiguous(head_w);
    const int vocab = head_c.shape(0);
    const auto& buffer = head_c.data_shared_ptr();
    if (buffer && cache.buffer.lock() == buffer && cache.offset == head_c.offset() &&
        cache.vocab == vocab) {
        return cache.norm;
    }
    constexpr int groups = 256;
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_markov_norm", {"weights"}, {"out"}, R"metal(
        const uint group = threadgroup_position_in_grid.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint span = (uint(V) + 255) / 256;
        const uint end = min(uint(V), (group + 1) * span);
        float hi = 0.0f;
        for (uint row = group * span + sg; row < end; row += 8) {
            const device packed_bfloat4* w =
                reinterpret_cast<const device packed_bfloat4*>(weights + size_t(row) * 256u);
            const float4 a = float4(w[lane]);
            const float4 b = float4(w[lane + 32u]);
            const float partial = dot(a, a) + dot(b, b);
            const float norm2 = simd_sum(partial);
            const bool finite = (as_type<uint>(norm2) & 0x7f800000u) != 0x7f800000u;
            hi = max(hi, finite ? norm2 : INFINITY);
        }
        threadgroup float maxima[8];
        if (lane == 0) maxima[sg] = hi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            hi = simd_max(lane < 8 ? maxima[lane] : 0.0f);
            if (lane == 0) out[group] = hi;
        }
        )metal");
    auto parts = kernel({head_c}, {{groups}}, {mx::float32}, {groups * 256, 1, 1}, {256, 1, 1},
                        {{"V", vocab}}, std::nullopt, false, {})[0];
    const float squared = mx::max(parts).item<float>();
    // Cover the contribution of any squared values flushed below FLT_MIN.
    const float norm = std::sqrt(squared) + 4.0e-18f;
    cache = {head_c.data_shared_ptr(), head_c.offset(), vocab, norm};
    return norm;
}

struct DsparkMarkovShortlist {
    Array tokens;    // [draft rows, 256]
    Array limits;    // [draft rows, 2] {largest omitted base logit, largest absolute base logit}
    Array head_norm;
};

// Set VESPERFORGE_DSV41_MARKOV_TOP256=0 to scan the full head for every step.
inline std::optional<DsparkMarkovShortlist> dspark_markov_shortlist(const Array& base, const Array& head) {
    const char* control = std::getenv("VESPERFORGE_DSV41_MARKOV_TOP256");
    if (mx::default_device() != mx::Device::gpu || base.ndim() != 2 || head.ndim() != 2 ||
        base.shape(0) <= 0 || base.dtype() != mx::float32 || head.dtype() != mx::bfloat16 ||
        head.shape(1) != 256 || head.shape(0) != base.shape(1) || base.shape(1) < 256 ||
        (control && std::strcmp(control, "0") == 0)) {
        return std::nullopt;
    }
    auto base_c = vf::is_known_row_contiguous(base) ? base : mx::contiguous(base);
    auto head_c = vf::is_known_row_contiguous(head) ? head : mx::contiguous(head);
    const float norm = dspark_markov_max_row_norm(head_c);
    if (!std::isfinite(norm)) return std::nullopt;
    const int vocab = base_c.shape(1);
    const int rows = base_c.shape(0);
    // Each SIMD group keeps one candidate from a disjoint interval. Removing
    // only its winner leaves the largest omitted score, including ties.
    static const auto select = vf::metal_kernel(
        "vf_dsv41_markov_intervals", {"base"}, {"tokens", "bounds"},
        R"metal(
        const uint row = threadgroup_position_in_grid.y;
        const uint tile = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint begin = uint(size_t(tile) * V / 256u);
        const uint end = uint(size_t(tile + 1u) * V / 256u);
        const device float* logits = base + size_t(row) * V;
        uint first = 0, second = 0, index = 0xffffffffu, abs_bits = 0;
        for (uint id = begin + lane; id < end; id += 32u) {
            const uint bits = as_type<uint>(logits[id]);
            const uint key = bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
            abs_bits = max(abs_bits, bits & 0x7fffffffu);
            if (key > first || index == 0xffffffffu) {
                second = first;
                first = key;
                index = id;
            } else {
                second = max(second, key);
            }
        }
        const uint best = simd_max(first);
        const uint token = simd_min(first == best ? index : 0xffffffffu);
        const uint omitted = simd_max(index == token ? second : first);
        const uint magnitude = simd_max(abs_bits);
        if (lane == 0) {
            tokens[row * 256u + tile] = token;
            bounds[row * 512u + tile] = omitted;
            bounds[row * 512u + 256u + tile] = magnitude;
        }
        )metal");
    static const auto reduce = vf::metal_kernel(
        "vf_dsv41_markov_limits", {"bounds"}, {"limits"},
        R"metal(
        const uint row = threadgroup_position_in_grid.x;
        const uint lane = thread_index_in_simdgroup;
        // The ordered key for -infinity covers an empty complement.
        uint key = 0x007fffffu, abs_bits = 0;
        for (uint i = lane; i < 256u; i += 32u) {
            key = max(key, bounds[row * 512u + i]);
            abs_bits = max(abs_bits, bounds[row * 512u + 256u + i]);
        }
        key = simd_max(key);
        abs_bits = simd_max(abs_bits);
        if (lane == 0) {
            limits[row * 2] = as_type<float>(key ^ ((key >> 31) ? 0x80000000u : 0xffffffffu));
            limits[row * 2 + 1] = as_type<float>(abs_bits);
        }
        )metal");
    auto selected = select({base_c}, {{rows, 256}, {rows, 512}}, {mx::uint32, mx::uint32},
                           {256 * 32, rows, 1}, {128, 1, 1}, {{"V", vocab}},
                           std::nullopt, false, {});
    auto limits = reduce({selected[1]}, {{rows, 2}}, {mx::float32},
                         {rows * 32, 1, 1}, {32, 1, 1}, {}, std::nullopt, false, {});
    return DsparkMarkovShortlist{std::move(selected[0]), std::move(limits[0]), Array(norm)};
}

// A certified winner beats the upper score of every omitted row. Include the
// BF16 bias rounding, GEMV error and underflow in the Cauchy-Schwarz bound.
// Leave nonfinite inputs and unresolved ties to the full readout.
inline Array dspark_markov_shortlist_winner(const Array& base, const Array& embed, const Array& head,
                                           const Array& prev, const Array& row_idx,
                                           const DsparkMarkovShortlist& shortlist) {
    const int lanes = prev.shape(0);
    if (lanes <= 0) {
        return mx::zeros({0, 4}, mx::uint32);
    }
    auto base_c = vf::is_known_row_contiguous(base) ? base : mx::contiguous(base);
    auto embed_c = vf::is_known_row_contiguous(embed) ? embed : mx::contiguous(embed);
    auto head_c = vf::is_known_row_contiguous(head) ? head : mx::contiguous(head);
    auto prev_c = vf::is_known_row_contiguous(prev) ? prev : mx::contiguous(prev);
    auto rows_c = vf::is_known_row_contiguous(row_idx) ? row_idx : mx::contiguous(row_idx);
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_markov_candidate", {"base", "embed", "head", "prev", "row_idx", "ids", "limits", "head_norm"},
        {"winner"}, R"metal(
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint w_lane = threadgroup_position_in_grid.y;
        const uint row = uint(row_idx[w_lane]);
        const int tok = prev[w_lane];
        const device packed_bfloat4* x = reinterpret_cast<const device packed_bfloat4*>(
            embed + size_t(tok >= 0 && tok < V ? tok : 0) * 256u);
        const float4 a = float4(x[lane]);
        const float4 b = float4(x[lane + 32u]);
        const float norm2 = simd_sum(dot(a, a) + dot(b, b));
        const float bias_bound = (sqrt(norm2) + 4.0e-18f) * head_norm * 1.0078125f;
        const auto finite = [](float y) { return (as_type<uint>(y) & 0x7f800000u) != 0x7f800000u; };
        bool ok = finite(norm2) && bias_bound < 3.38953139e38f && finite(limits[row * 2u + 1u] + bias_bound);
        float best = -INFINITY;
        uint index = 0xffffffffu;
        for (uint j = sg; j < 256u; j += 8u) {
            const uint id = ids[row * 256u + j];
            const device packed_bfloat4* w =
                reinterpret_cast<const device packed_bfloat4*>(head + size_t(id) * 256u);
            const bfloat4 u = bfloat4(w[lane]);
            const bfloat4 v = bfloat4(w[lane + 32u]);
            float acc = 0.0f;
            acc += u.x * a.x; acc += u.y * a.y; acc += u.z * a.z; acc += u.w * a.w;
            acc += v.x * b.x; acc += v.y * b.y; acc += v.z * b.z; acc += v.w * b.w;
            acc += simd_shuffle_down(acc, 16); acc += simd_shuffle_down(acc, 8);
            acc += simd_shuffle_down(acc, 4); acc += simd_shuffle_down(acc, 2); acc += simd_shuffle_down(acc, 1);
            if (lane == 0u) {
                const float score = base[size_t(row) * size_t(V) + size_t(id)] + float(bfloat(acc));
                ok &= finite(score);
                if (score > best || (score == best && id < index)) {
                    best = score;
                    index = id;
                }
            }
        }
        threadgroup float scores[8];
        threadgroup uint indices[8];
        threadgroup uint valid[8];
        if (lane == 0u) {
            scores[sg] = best;
            indices[sg] = index;
            valid[sg] = uint(ok);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane == 0u) {
            for (uint i = 1u; i < 8u; ++i) {
                ok &= valid[i] != 0u;
                if (scores[i] > best || (scores[i] == best && indices[i] < index)) {
                    best = scores[i];
                    index = indices[i];
                }
            }
            const uint dst = w_lane * 4u;
            winner[dst + 0u] = !ok ? 0u : best > limits[row * 2u] + bias_bound ? 1u : 2u;
            winner[dst + 1u] = index;
            winner[dst + 2u] = as_type<uint>(best);
            winner[dst + 3u] = as_type<uint>(bias_bound);
        }
        )metal");
    return kernel({base_c, embed_c, head_c, prev_c, rows_c, shortlist.tokens, shortlist.limits, shortlist.head_norm},
                  {{lanes, 4}}, {mx::uint32}, {256, lanes, 1}, {256, 1, 1}, {{"V", head_c.shape(0)}},
                  std::nullopt, false, {})[0];
}

struct MarkovStepResult {
    Array readout;   // [lanes, 2] uint32 {ok, best}
    Array next_tok;  // [lanes] int32
};

// Fused Markov step: embed lookup + exact stock-order BF16 GEMV + add base_logits +
// finite/lowest-ID argmax reduction, eliminating intermediate [lanes, vocab] buffers.
inline MarkovStepResult dspark_markov_step_fused(const Array& base_logits,
                                                 const Array& embed_w,
                                                 const Array& head_w,
                                                 const Array& prev_tok,
                                                 const Array& row_idxs,
                                                 const DsparkMarkovShortlist* shortlist = nullptr) {
    const int vocab = head_w.shape(0);
    const int rank = head_w.shape(1);
    const int lanes = prev_tok.shape(0);
    if (lanes <= 0) {
        return {mx::zeros({0, 2}, mx::uint32), mx::zeros({0}, mx::int32)};
    }
    const bool fast_w1_r256 = (lanes == 1 && rank == 256);
    constexpr int chunks = 256;
    const int sg = fast_w1_r256 ? 4 : 8;
    const int threads = sg * 32;

    static const auto part_kernel = vf::metal_kernel(
        "vf_dsv41_markov_step_part",
        {"base_logits", "embed_w", "head_w", "prev_tok", "row_idxs", "candidate"},
        {"p_max", "p_idx", "p_ok"},
        R"metal(
        const uint chunk = threadgroup_position_in_grid.x;
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lid = thread_index_in_simdgroup;
        if (SHORTLIST) {
            bool all_cert = true;
            #pragma unroll
            for (int l = 0; l < W_LANES; ++l) {
                all_cert &= (candidate[4 * l] == 1u);
            }
            if (all_cert) {
                if (tid < uint(W_LANES)) {
                    const uint dst = tid * uint(CHUNKS) + chunk;
                    p_max[dst] = as_type<float>(candidate[4u * tid + 2u]);
                    p_idx[dst] = (chunk == 0u) ? candidate[4u * tid + 1u] : 0xffffffffu;
                    p_ok[dst] = 1u;
                }
                return;
            }
        }
        const int k4 = R / 4;
        const uint span = (uint(V) + uint(CHUNKS) - 1u) / uint(CHUNKS);
        const uint begin = chunk * span;
        const uint end = metal::min(uint(V), begin + span);

        if (W_LANES == 1 && R == 256) {
            const int raw_tok = prev_tok[0];
            const uint tok = (raw_tok >= 0 && raw_tok < V) ? uint(raw_tok) : 0u;
            const device packed_bfloat4* emb_row =
                reinterpret_cast<const device packed_bfloat4*>(embed_w + size_t(tok) * size_t(R));
            const float4 x0 = float4(emb_row[lid]);
            const float4 x1 = float4(emb_row[lid + 32u]);

            float sg_max = 0.0f;
            uint sg_best = 0xffffffffu;
            uint sg_ok = 1u;
            const device float* base_row = base_logits + size_t(row_idxs[0]) * size_t(V);

            uint row = begin + sg * 4u;
            const uint step_rows = uint(SG) * 4u;
            // A finite bound can still eliminate individual rows when the
            // cutoff alone cannot certify the winner.
            const bool prune = SHORTLIST && candidate[0] == 2u;
            for (; !prune && row + 3u < end; row += step_rows) {
                const device packed_bfloat4* w0 =
                    reinterpret_cast<const device packed_bfloat4*>(head_w + size_t(row) * size_t(R));
                const device packed_bfloat4* w1 = w0 + 64;
                const device packed_bfloat4* w2 = w0 + 128;
                const device packed_bfloat4* w3 = w0 + 192;

                const bfloat4 a0 = bfloat4(w0[lid]); const bfloat4 b0 = bfloat4(w0[lid + 32u]);
                const bfloat4 a1 = bfloat4(w1[lid]); const bfloat4 b1 = bfloat4(w1[lid + 32u]);
                const bfloat4 a2 = bfloat4(w2[lid]); const bfloat4 b2 = bfloat4(w2[lid + 32u]);
                const bfloat4 a3 = bfloat4(w3[lid]); const bfloat4 b3 = bfloat4(w3[lid + 32u]);

                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                acc0 += a0.x * x0.x; acc0 += a0.y * x0.y; acc0 += a0.z * x0.z; acc0 += a0.w * x0.w;
                acc0 += b0.x * x1.x; acc0 += b0.y * x1.y; acc0 += b0.z * x1.z; acc0 += b0.w * x1.w;

                acc1 += a1.x * x0.x; acc1 += a1.y * x0.y; acc1 += a1.z * x0.z; acc1 += a1.w * x0.w;
                acc1 += b1.x * x1.x; acc1 += b1.y * x1.y; acc1 += b1.z * x1.z; acc1 += b1.w * x1.w;

                acc2 += a2.x * x0.x; acc2 += a2.y * x0.y; acc2 += a2.z * x0.z; acc2 += a2.w * x0.w;
                acc2 += b2.x * x1.x; acc2 += b2.y * x1.y; acc2 += b2.z * x1.z; acc2 += b2.w * x1.w;

                acc3 += a3.x * x0.x; acc3 += a3.y * x0.y; acc3 += a3.z * x0.z; acc3 += a3.w * x0.w;
                acc3 += b3.x * x1.x; acc3 += b3.y * x1.y; acc3 += b3.z * x1.z; acc3 += b3.w * x1.w;

                acc0 += simd_shuffle_down(acc0, 16); acc0 += simd_shuffle_down(acc0, 8);
                acc0 += simd_shuffle_down(acc0, 4);  acc0 += simd_shuffle_down(acc0, 2); acc0 += simd_shuffle_down(acc0, 1);
                acc1 += simd_shuffle_down(acc1, 16); acc1 += simd_shuffle_down(acc1, 8);
                acc1 += simd_shuffle_down(acc1, 4);  acc1 += simd_shuffle_down(acc1, 2); acc1 += simd_shuffle_down(acc1, 1);
                acc2 += simd_shuffle_down(acc2, 16); acc2 += simd_shuffle_down(acc2, 8);
                acc2 += simd_shuffle_down(acc2, 4);  acc2 += simd_shuffle_down(acc2, 2); acc2 += simd_shuffle_down(acc2, 1);
                acc3 += simd_shuffle_down(acc3, 16); acc3 += simd_shuffle_down(acc3, 8);
                acc3 += simd_shuffle_down(acc3, 4);  acc3 += simd_shuffle_down(acc3, 2); acc3 += simd_shuffle_down(acc3, 1);

                if (lid == 0u) {
                    float vals[4] = {
                        base_row[row]      + float(bfloat(acc0)),
                        base_row[row + 1u] + float(bfloat(acc1)),
                        base_row[row + 2u] + float(bfloat(acc2)),
                        base_row[row + 3u] + float(bfloat(acc3)),
                    };
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        const float v = vals[j];
                        const bool finite = (as_type<uint>(v) & 0x7f800000u) != 0x7f800000u;
                        sg_ok &= uint(finite);
                        if (finite && (sg_best == 0xffffffffu || v > sg_max)) {
                            sg_max = v;
                            sg_best = row + j;
                        }
                    }
                }
            }
            for (; row < end; row += step_rows) {
                for (uint j = 0u; j < 4u && row + j < end; ++j) {
                    const uint r = row + j;
                    if (prune && base_row[r] + as_type<float>(candidate[3]) < as_type<float>(candidate[2])) {
                        continue;
                    }
                    const device packed_bfloat4* w0 =
                        reinterpret_cast<const device packed_bfloat4*>(head_w + size_t(r) * size_t(R));
                    const bfloat4 a0 = bfloat4(w0[lid]);
                    const bfloat4 b0 = bfloat4(w0[lid + 32u]);
                    float acc0 = 0.0f;
                    acc0 += a0.x * x0.x; acc0 += a0.y * x0.y; acc0 += a0.z * x0.z; acc0 += a0.w * x0.w;
                    acc0 += b0.x * x1.x; acc0 += b0.y * x1.y; acc0 += b0.z * x1.z; acc0 += b0.w * x1.w;
                    acc0 += simd_shuffle_down(acc0, 16); acc0 += simd_shuffle_down(acc0, 8);
                    acc0 += simd_shuffle_down(acc0, 4);  acc0 += simd_shuffle_down(acc0, 2); acc0 += simd_shuffle_down(acc0, 1);
                    if (lid == 0u) {
                        const float v = base_row[r] + float(bfloat(acc0));
                        const bool finite = (as_type<uint>(v) & 0x7f800000u) != 0x7f800000u;
                        sg_ok &= uint(finite);
                        if (finite && (sg_best == 0xffffffffu || v > sg_max)) {
                            sg_max = v;
                            sg_best = r;
                        }
                    }
                }
            }

            threadgroup float sm1[SG];
            threadgroup uint sb1[SG];
            threadgroup uint so1[SG];
            if (lid == 0u) {
                sm1[sg] = sg_max;
                sb1[sg] = sg_best;
                so1[sg] = sg_ok;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float am = sm1[0];
                uint ab = sb1[0];
                uint aok = so1[0];
                for (uint i = 1u; i < uint(SG); ++i) {
                    aok &= so1[i];
                    if (sb1[i] != 0xffffffffu && (ab == 0xffffffffu || sm1[i] > am || (sm1[i] == am && sb1[i] < ab))) {
                        am = sm1[i];
                        ab = sb1[i];
                    }
                }
                p_max[chunk] = am;
                p_idx[chunk] = ab;
                p_ok[chunk] = aok;
            }
            return;
        }

        if (W_LANES <= 4 && R == 256) {
            float4 x0[W_LANES];
            float4 x1[W_LANES];
            bool lane_cert[W_LANES];
            bool lane_prune[W_LANES];
            float lane_best[W_LANES];
            float lane_bound[W_LANES];
            size_t base_off[W_LANES];
            float sg_max[W_LANES];
            uint sg_best[W_LANES];
            uint sg_ok[W_LANES];
            #pragma unroll
            for (int l = 0; l < W_LANES; ++l) {
                lane_cert[l] = SHORTLIST && (candidate[4 * l] == 1u);
                lane_prune[l] = SHORTLIST && (candidate[4 * l] == 2u);
                lane_best[l] = SHORTLIST ? as_type<float>(candidate[4 * l + 2]) : -INFINITY;
                lane_bound[l] = SHORTLIST ? as_type<float>(candidate[4 * l + 3]) : 0.0f;
                base_off[l] = size_t(row_idxs[l]) * size_t(V);
                sg_max[l] = 0.0f;
                sg_best[l] = 0xffffffffu;
                sg_ok[l] = 1u;
                if (!lane_cert[l]) {
                    const int raw_tok = prev_tok[l];
                    const uint tok = (raw_tok >= 0 && raw_tok < V) ? uint(raw_tok) : 0u;
                    const device packed_bfloat4* emb_row =
                        reinterpret_cast<const device packed_bfloat4*>(embed_w + size_t(tok) * 256u);
                    x0[l] = float4(emb_row[lid]);
                    x1[l] = float4(emb_row[lid + 32u]);
                } else {
                    x0[l] = float4(0.0f);
                    x1[l] = float4(0.0f);
                }
            }

            for (uint row = begin + sg; row < end; row += uint(SG)) {
                uint active_mask = 0u;
                #pragma unroll
                for (int l = 0; l < W_LANES; ++l) {
                    if (!lane_cert[l]) {
                        if (!lane_prune[l] ||
                            !(base_logits[base_off[l] + size_t(row)] + lane_bound[l] < lane_best[l])) {
                            active_mask |= (1u << l);
                        }
                    }
                }
                if (active_mask == 0u) {
                    continue;
                }
                const device packed_bfloat4* w_row =
                    reinterpret_cast<const device packed_bfloat4*>(head_w + size_t(row) * 256u);
                const bfloat4 a0 = bfloat4(w_row[lid]);
                const bfloat4 b0 = bfloat4(w_row[lid + 32u]);
                #pragma unroll
                for (int l = 0; l < W_LANES; ++l) {
                    if ((active_mask & (1u << l)) == 0u) {
                        continue;
                    }
                    float acc = 0.0f;
                    acc += a0.x * x0[l].x; acc += a0.y * x0[l].y; acc += a0.z * x0[l].z; acc += a0.w * x0[l].w;
                    acc += b0.x * x1[l].x; acc += b0.y * x1[l].y; acc += b0.z * x1[l].z; acc += b0.w * x1[l].w;
                    acc += simd_shuffle_down(acc, 16); acc += simd_shuffle_down(acc, 8);
                    acc += simd_shuffle_down(acc, 4);  acc += simd_shuffle_down(acc, 2); acc += simd_shuffle_down(acc, 1);
                    if (lid == 0u) {
                        const float v = base_logits[base_off[l] + size_t(row)] + float(bfloat(acc));
                        const bool finite = (as_type<uint>(v) & 0x7f800000u) != 0x7f800000u;
                        sg_ok[l] &= uint(finite);
                        if (finite && (sg_best[l] == 0xffffffffu || v > sg_max[l])) {
                            sg_max[l] = v;
                            sg_best[l] = row;
                        }
                    }
                }
            }

            threadgroup float sm_r[W_LANES][SG];
            threadgroup uint sb_r[W_LANES][SG];
            threadgroup uint so_r[W_LANES][SG];
            if (lid == 0u) {
                #pragma unroll
                for (int l = 0; l < W_LANES; ++l) {
                    sm_r[l][sg] = sg_max[l];
                    sb_r[l][sg] = sg_best[l];
                    so_r[l][sg] = sg_ok[l];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < uint(W_LANES)) {
                const uint l = tid;
                const uint dst = l * uint(CHUNKS) + chunk;
                if (SHORTLIST && candidate[4u * l] == 1u) {
                    p_max[dst] = as_type<float>(candidate[4u * l + 2u]);
                    p_idx[dst] = (chunk == 0u) ? candidate[4u * l + 1u] : 0xffffffffu;
                    p_ok[dst] = 1u;
                } else {
                    float am = sm_r[l][0];
                    uint ab = sb_r[l][0];
                    uint aok = so_r[l][0];
                    for (uint i = 1u; i < uint(SG); ++i) {
                        aok &= so_r[l][i];
                        if (sb_r[l][i] != 0xffffffffu &&
                            (ab == 0xffffffffu || sm_r[l][i] > am || (sm_r[l][i] == am && sb_r[l][i] < ab))) {
                            am = sm_r[l][i];
                            ab = sb_r[l][i];
                        }
                    }
                    p_max[dst] = am;
                    p_idx[dst] = ab;
                    p_ok[dst] = aok;
                }
            }
            return;
        }

        threadgroup bfloat4 x_tg[W_LANES][R / 4];
        for (int l = 0; l < W_LANES; ++l) {
            const int raw_tok = prev_tok[l];
            const uint tok = (raw_tok >= 0 && raw_tok < V) ? uint(raw_tok) : 0u;
            const device packed_bfloat4* emb_row =
                reinterpret_cast<const device packed_bfloat4*>(embed_w + size_t(tok) * size_t(R));
            for (int k = int(tid); k < k4; k += SG * 32) {
                x_tg[l][k] = bfloat4(emb_row[k]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float sg_max[W_LANES];
        uint sg_best[W_LANES];
        uint sg_ok[W_LANES];
        #pragma unroll
        for (int l = 0; l < W_LANES; ++l) {
            sg_max[l] = 0.0f;
            sg_best[l] = 0xffffffffu;
            sg_ok[l] = 1u;
        }

        size_t base_off[W_LANES];
        #pragma unroll
        for (int l = 0; l < W_LANES; ++l) {
            base_off[l] = size_t(row_idxs[l]) * size_t(V);
        }

        for (uint row = begin + sg; row < end; row += uint(SG)) {
            const device packed_bfloat4* w_row =
                reinterpret_cast<const device packed_bfloat4*>(head_w + size_t(row) * size_t(R));
            float acc[W_LANES];
            #pragma unroll
            for (int l = 0; l < W_LANES; ++l) {
                acc[l] = 0.0f;
            }
            for (int k = int(lid); k < k4; k += 32) {
                const bfloat4 wv = bfloat4(w_row[k]);
                #pragma unroll
                for (int l = 0; l < W_LANES; ++l) {
                    const float4 xv = float4(x_tg[l][k]);
                    acc[l] += wv.x * xv.x;
                    acc[l] += wv.y * xv.y;
                    acc[l] += wv.z * xv.z;
                    acc[l] += wv.w * xv.w;
                }
            }
            #pragma unroll
            for (int l = 0; l < W_LANES; ++l) {
                acc[l] += simd_shuffle_down(acc[l], 16);
                acc[l] += simd_shuffle_down(acc[l], 8);
                acc[l] += simd_shuffle_down(acc[l], 4);
                acc[l] += simd_shuffle_down(acc[l], 2);
                acc[l] += simd_shuffle_down(acc[l], 1);
            }
            if (lid == 0u) {
                #pragma unroll
                for (int l = 0; l < W_LANES; ++l) {
                    const float v = base_logits[base_off[l] + size_t(row)] + float(bfloat(acc[l]));
                    const bool finite = (as_type<uint>(v) & 0x7f800000u) != 0x7f800000u;
                    sg_ok[l] &= uint(finite);
                    if (finite && (sg_best[l] == 0xffffffffu || v > sg_max[l])) {
                        sg_max[l] = v;
                        sg_best[l] = row;
                    }
                }
            }
        }

        threadgroup float sm[W_LANES][SG];
        threadgroup uint sb[W_LANES][SG];
        threadgroup uint so[W_LANES][SG];
        if (lid == 0u) {
            #pragma unroll
            for (int l = 0; l < W_LANES; ++l) {
                sm[l][sg] = sg_max[l];
                sb[l][sg] = sg_best[l];
                so[l][sg] = sg_ok[l];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < uint(W_LANES)) {
            const uint l = tid;
            float am = sm[l][0];
            uint ab = sb[l][0];
            uint aok = so[l][0];
            for (uint i = 1u; i < uint(SG); ++i) {
                aok &= so[l][i];
                if (sb[l][i] != 0xffffffffu && (ab == 0xffffffffu || sm[l][i] > am || (sm[l][i] == am && sb[l][i] < ab))) {
                    am = sm[l][i];
                    ab = sb[l][i];
                }
            }
            const uint dst = l * uint(CHUNKS) + chunk;
            p_max[dst] = am;
            p_idx[dst] = ab;
            p_ok[dst] = aok;
        }
        )metal");
    static const auto final_kernel = vf::metal_kernel(
        "vf_dsv41_markov_step_final",
        {"p_max", "p_idx", "p_ok"},
        {"readout", "next_tok"},
        R"metal(
        const uint lane = threadgroup_position_in_grid.y;
        const uint tid = thread_position_in_threadgroup.x;
        float m = 0.0f;
        uint best = 0xffffffffu;
        uint ok = 1u;
        for (uint i = tid; i < uint(CHUNKS); i += 32u) {
            const uint src = lane * uint(CHUNKS) + i;
            ok &= p_ok[src];
            const float v = p_max[src];
            const uint b = p_idx[src];
            if (b != 0xffffffffu && (best == 0xffffffffu || v > m || (v == m && b < best))) {
                m = v;
                best = b;
            }
        }
        for (uint offset = 16u; offset > 0u; offset >>= 1u) {
            const float om = simd_shuffle_down(m, offset);
            const uint ob = simd_shuffle_down(best, offset);
            if (ob != 0xffffffffu && (best == 0xffffffffu || om > m || (om == m && ob < best))) {
                m = om;
                best = ob;
            }
        }
        ok = simd_min(ok);
        if (tid == 0u) {
            const uint tok = (best == 0xffffffffu) ? 0u : best;
            readout[2u * lane] = ok;
            readout[2u * lane + 1u] = tok;
            next_tok[lane] = (ok != 0u) ? int(tok) : 0;
        }
        )metal");

    auto base_c = vf::is_known_row_contiguous(base_logits) ? base_logits : mx::contiguous(base_logits);
    auto embed_c = vf::is_known_row_contiguous(embed_w) ? embed_w : mx::contiguous(embed_w);
    auto head_c = vf::is_known_row_contiguous(head_w) ? head_w : mx::contiguous(head_w);
    auto prev_c = vf::is_known_row_contiguous(prev_tok) ? prev_tok : mx::contiguous(prev_tok);
    auto rows_c = vf::is_known_row_contiguous(row_idxs) ? row_idxs : mx::contiguous(row_idxs);

    const bool use_shortlist = shortlist != nullptr && rank == 256 && lanes >= 1 && lanes <= 4 && vocab >= 256;
    if (use_shortlist) {
        ++dspark_markov_shortlist_calls;
    }
    const auto candidate = use_shortlist
        ? dspark_markov_shortlist_winner(base_c, embed_c, head_c, prev_c, rows_c, *shortlist)
        : mx::zeros({lanes, 4}, mx::uint32);
    ++dspark_markov_fused_calls;
    auto parts = part_kernel(
        {base_c, embed_c, head_c, prev_c, rows_c, candidate},
        {{lanes, chunks}, {lanes, chunks}, {lanes, chunks}},
        {mx::float32, mx::uint32, mx::uint32},
        {chunks * threads, 1, 1},
        {threads, 1, 1},
        {{"V", vocab}, {"R", rank}, {"CHUNKS", chunks}, {"SG", sg},
         {"W_LANES", lanes}, {"SHORTLIST", use_shortlist}},
        std::nullopt,
        false,
        {});
    auto fin = final_kernel(
        parts,
        {{lanes, 2}, {lanes}},
        {mx::uint32, mx::int32},
        {32, lanes, 1},
        {32, 1, 1},
        {{"CHUNKS", chunks}},
        std::nullopt,
        false,
        {});
    return {std::move(fin[0]), std::move(fin[1])};
}

inline std::string dspark_key(const std::string& prefix, const std::string& suffix) {
    return prefix.empty() ? suffix : (prefix + "." + suffix);
}

// Set VESPERFORGE_DSV41_FOLD_TAP_FUSED=0 to fall back to the stock FP32 tap-folding graph.
inline bool dspark_fold_tap_fused_enabled() {
    const char* env = std::getenv("VESPERFORGE_DSV41_FOLD_TAP_FUSED");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

inline thread_local uint64_t dspark_fold_tap_fused_calls = 0;

// Fold 4-stream mHC residual [N, hc_mult, hidden_size] to [N, hidden_size] BF16
// using FP32 left-associative arithmetic mean: 0.25f * (((h0 + h1) + h2) + h3).
inline Array fold_tap_mean_bf16(const Array& h) {
    const int n = h.shape(0);
    const int hc = h.shape(1);
    const int dim = h.shape(2);
    if (dspark_fold_tap_fused_enabled() &&
        mx::default_device() == mx::Device::gpu &&
        mx::metal::is_available() &&
        h.ndim() == 3 && h.dtype() == mx::bfloat16 &&
        n > 0 && hc == 4 && dim > 0 &&
        vf::is_known_row_contiguous(h)) {
        ++dspark_fold_tap_fused_calls;
        if ((dim % 4) == 0) {
            static const auto vec4_kernel = vf::metal_kernel(
                "vf_dsv41_fold_tap_mean_bf16_vec4", {"h"}, {"out"},
                R"metal(
                #pragma clang fp reassociate(off) contract(off)
                const size_t col4 = size_t(thread_position_in_grid.x) * 4u;
                const size_t row = size_t(thread_position_in_grid.y);
                const size_t dim = size_t(DIM);
                const size_t i = row * 4u * dim + col4;
                const float4 v0 = float4(*(const device packed_bfloat4*)(h + i));
                const float4 v1 = float4(*(const device packed_bfloat4*)(h + i + dim));
                const float4 v2 = float4(*(const device packed_bfloat4*)(h + i + 2u * dim));
                const float4 v3 = float4(*(const device packed_bfloat4*)(h + i + 3u * dim));
                float4 sum = v0 + v1;
                sum = sum + v2;
                sum = sum + v3;
                const float4 mean = sum * 0.25f;
                *(device packed_bfloat4*)(out + row * dim + col4) = packed_bfloat4(
                    bfloat(mean.x), bfloat(mean.y), bfloat(mean.z), bfloat(mean.w));
                )metal", "", true);
            const int dim4 = dim / 4;
            return vec4_kernel({h}, {{n, dim}}, {mx::bfloat16},
                               {dim4, n, 1}, {std::min(dim4, 256), 1, 1},
                               {{"DIM", dim}}, std::nullopt, false, {})[0];
        }
        static const auto scalar_kernel = vf::metal_kernel(
            "vf_dsv41_fold_tap_mean_bf16", {"h"}, {"out"},
            R"metal(
            #pragma clang fp reassociate(off) contract(off)
            const size_t col = size_t(thread_position_in_grid.x);
            const size_t row = size_t(thread_position_in_grid.y);
            const size_t dim = size_t(DIM);
            const size_t i = row * 4u * dim + col;
            float sum = float(h[i]) + float(h[i + dim]);
            sum += float(h[i + 2u * dim]);
            sum += float(h[i + 3u * dim]);
            out[row * dim + col] = bfloat(sum * 0.25f);
            )metal", "", true);
        return scalar_kernel({h}, {{n, dim}}, {mx::bfloat16},
                             {dim, n, 1}, {std::min(dim, 256), 1, 1},
                             {{"DIM", dim}}, std::nullopt, false, {})[0];
    }
    auto hf = h.dtype() == mx::float32 ? h : mx::astype(h, mx::float32);
    Array acc = mx::squeeze(mx::slice(hf, {0, 0, 0}, {n, 1, dim}), 1);
    for (int s = 1; s < hc; ++s) {
        acc = mx::add(acc, mx::squeeze(mx::slice(hf, {0, s, 0}, {n, s + 1, dim}), 1));
    }
    const float inv_hc = 1.0f / static_cast<float>(hc);
    return mx::astype(mx::multiply(acc, Array(inv_hc, mx::float32)), mx::bfloat16);
}

inline thread_local uint64_t dspark_tap_concat_calls = 0;
inline thread_local uint64_t verify_bf16_readout_calls = 0;

// Keep the left-to-right FP32 sum of fold_tap_mean_bf16. Write each tap
// directly into its column range of the input to main_proj.
inline Array fold_tap_mean_concat3_bf16_gpu(const std::vector<Array>& taps) {
    const int rows = taps.at(0).shape(0);
    const int dim = taps[0].shape(2);
    if (taps.size() != 3 || mx::default_device() != mx::Device::gpu || rows <= 0 || dim <= 0 ||
        !std::all_of(taps.begin(), taps.end(), [&](const Array& t) {
            return t.dtype() == mx::bfloat16 && t.shape() == mx::Shape{rows, 4, dim} &&
                   vf::is_known_row_contiguous(t);
        })) {
        std::vector<Array> folded;
        for (const auto& t : taps) folded.push_back(fold_tap_mean_bf16(t));
        return folded.size() == 1 ? folded[0] : mx::concatenate(folded, -1);
    }
    ++dspark_tap_concat_calls;
    if ((dim % 4) == 0) {
        static const auto vec4_kernel = vf::metal_kernel(
            "vf_dsv41_fold_tap_mean_concat3_bf16_vec4", {"a", "b", "c"}, {"out"},
            R"metal(
            #pragma clang fp reassociate(off) contract(off)
            const size_t col4 = size_t(thread_position_in_grid.x) * 4u;
            const size_t row = size_t(thread_position_in_grid.y);
            const size_t tap = size_t(thread_position_in_grid.z);
            const device bfloat* h = tap == 0u ? a : (tap == 1u ? b : c);
            const size_t dim = size_t(DIM);
            const size_t i = row * 4u * dim + col4;
            const float4 v0 = float4(*(const device packed_bfloat4*)(h + i));
            const float4 v1 = float4(*(const device packed_bfloat4*)(h + i + dim));
            const float4 v2 = float4(*(const device packed_bfloat4*)(h + i + 2u * dim));
            const float4 v3 = float4(*(const device packed_bfloat4*)(h + i + 3u * dim));
            float4 sum = v0 + v1;
            sum = sum + v2;
            sum = sum + v3;
            const float4 mean = sum * 0.25f;
            const size_t dst = (row * 3u + tap) * dim + col4;
            *(device packed_bfloat4*)(out + dst) = packed_bfloat4(
                bfloat(mean.x), bfloat(mean.y), bfloat(mean.z), bfloat(mean.w));
            )metal", "", true);
        const int dim4 = dim / 4;
        return vec4_kernel(taps, {{rows, 3 * dim}}, {mx::bfloat16},
                           {dim4, rows, 3}, {std::min(dim4, 256), 1, 1},
                           {{"DIM", dim}}, std::nullopt, false, {})[0];
    }
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_fold_tap_mean_concat3_bf16", {"a", "b", "c"}, {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const size_t col = size_t(thread_position_in_grid.x);
        const size_t row = size_t(thread_position_in_grid.y);
        const size_t tap = size_t(thread_position_in_grid.z);
        const device bfloat* h = tap == 0u ? a : (tap == 1u ? b : c);
        const size_t dim = size_t(DIM);
        const size_t i = row * 4u * dim + col;
        float sum = float(h[i]) + float(h[i + dim]);
        sum += float(h[i + 2u * dim]);
        sum += float(h[i + 3u * dim]);
        out[(row * 3u + tap) * dim + col] = bfloat(sum * 0.25f);
        )metal", "", true);
    return kernel(taps, {{rows, 3 * dim}}, {mx::bfloat16},
                  {dim, rows, 3}, {std::min(dim, 256), 1, 1},
                  {{"DIM", dim}}, std::nullopt, false, {})[0];
}

// Pure SWA RoPE inverse frequencies (theta = rope_theta, no YaRN scaling).
inline Array dspark_inv_freqs_gpu(const Config& cfg) {
    return rope::inv_freqs_array(rope::compute_inv_freqs(
        cfg.rope_head_dim, cfg.rope_theta, cfg.original_max_position_embeddings,
        1.0f, cfg.beta_fast, cfg.beta_slow));
}

inline std::vector<Array> dspark_context_kv_siblings(
    const Weights& weights, const std::string& prefix, const Config& cfg, const Array& main_x) {
    // Above 64 rows, the shared rotation no longer pays for this KV geometry.
    if (main_x.shape(0) > 64 || cfg.dspark_num_stages < 2 ||
        !trellis::nax_sibling_stacking_enabled()) return {};
    std::vector<const TrellisLinearEntry*> siblings;
    siblings.reserve(static_cast<size_t>(cfg.dspark_num_stages));
    for (int s = 0; s < cfg.dspark_num_stages; ++s) {
        const auto* entry = weights.trellis_linear(
            dspark_key(prefix, "mtp." + std::to_string(s) + ".attn.wkv"));
        if (entry == nullptr) return {};
        siblings.push_back(entry);
    }
    return trellis::project_siblings(siblings, main_x);
}

inline std::pair<Array, Array> dspark_attention_project(
    const Weights& weights, const Array& x, const std::string& ap, float eps, bool exact_lanes) {
    const std::string qa_key = ap + ".wq_a";
    const std::string qb_key = ap + ".wq_b";
    const std::string kv_key = ap + ".wkv";
    std::vector<Array> siblings;
    // The narrow draft stack increases peak scratch. Use the wide path where
    // the fused Q normalization can also remove a dispatch and its intermediate.
    const auto* qb = weights.trellis_linear(qb_key);
    const bool enabled = x.shape(0) > trellis::nax_tile_rows && x.shape(0) <= 32 &&
        qb != nullptr && qb->k == 1536 && qb->rot_in == 512 &&
        trellis::rms_norm_rot512_enabled() && trellis::nax_sibling_stacking_enabled();
    if (enabled) {
        const auto* qa = weights.trellis_linear(qa_key);
        const auto* kv = weights.trellis_linear(kv_key);
        if (qa != nullptr && kv != nullptr) {
            const std::array<const TrellisLinearEntry*, 2> entries{qa, kv};
            siblings = trellis::project_siblings(entries, x);
        }
    }
    auto qa = siblings.empty() ? decode_linear(weights, x, qa_key, exact_lanes)
                               : std::move(siblings[0]);
    const auto& norm = weights.get(ap + ".q_norm.weight");
    auto q = [&] {
        if (enabled) {
            if (auto fused = trellis::try_rms_norm_project_512(
                    qb, nullptr, qa, norm, eps)) {
                return std::move(fused->primary);
            }
        }
        return decode_linear(weights, rms_norm(qa, norm, eps), qb_key, exact_lanes);
    }();
    auto kv = siblings.empty() ? decode_linear(weights, x, kv_key, exact_lanes)
                               : std::move(siblings[1]);
    return {std::move(q), std::move(kv)};
}

// Project trailing target taps through mtp.0.main_proj -> mtp.0.main_norm and each
// draft stage's wkv -> kv_norm -> SWA RoPE -> FP8 round-trip, writing into dspark_rings.
inline void inject_dspark_captured(const Weights& weights, const std::string& prefix,
                                  const Config& cfg, Session& session, const Array& captured,
                                  int pos_base, bool exact_lanes) {
    if (static_cast<int>(session.dspark_rings.size()) != cfg.dspark_num_stages) {
        throw std::logic_error("DSpark session rings are not initialized");
    }
    const std::string p0 = dspark_key(prefix, "mtp.0");
    auto main_proj = decode_linear(weights, captured, p0 + ".main_proj", exact_lanes);
    auto main_x = rms_norm(main_proj, weights.get(p0 + ".main_norm.weight"), cfg.norm_eps);

    const Array inv_freqs = dspark_inv_freqs_gpu(cfg);
    auto kv_siblings = dspark_context_kv_siblings(weights, prefix, cfg, main_x);
    for (int s = 0; s < cfg.dspark_num_stages; ++s) {
        const std::string ap = dspark_key(prefix, "mtp." + std::to_string(s) + ".attn");
        auto kv_raw = kv_siblings.empty() ? decode_linear(weights, main_x, ap + ".wkv", exact_lanes)
                                         : std::move(kv_siblings[static_cast<size_t>(s)]);
        auto kv = rms_norm(kv_raw,
                           weights.get(ap + ".kv_norm.weight"), cfg.norm_eps);
        kv = rope::apply_partial_traditional_gpu(kv, inv_freqs, pos_base, 1, cfg.rope_head_dim, false);
        kv = quant::act_quant_bf16_gpu(kv, cfg.swa_main_group_size);
        session.dspark_rings[static_cast<size_t>(s)].write_rows_gpu(pos_base, kv);
    }
}

inline void inject_dspark_context_kv(const Weights& weights,
                                     const std::string& prefix,
                                     const Config& cfg,
                                     Session& session,
                                     const std::vector<Array>& taps,
                                     int start_pos,
                                     bool exact_lanes) {
    if (!cfg.has_dspark() || taps.empty()) {
        return;
    }
    if (taps.size() != cfg.dspark_target_layer_ids.size()) {
        throw std::invalid_argument("DSpark tap count does not match target_layer_ids");
    }
    const int n_rows = taps[0].shape(0);
    if (n_rows <= 0) {
        return;
    }

    const int keep = std::min(n_rows, cfg.dspark_ring_size);
    const int src_base = n_rows - keep;
    const int pos_base = start_pos + src_base;

    std::vector<Array> sliced;
    sliced.reserve(taps.size());
    for (const auto& t : taps) {
        if (t.shape(0) != n_rows || t.shape(1) != cfg.hidden_size) {
            throw std::invalid_argument("DSpark tap shape mismatch");
        }
        sliced.push_back(src_base == 0 ? t : mx::slice(t, {src_base, 0}, {n_rows, cfg.hidden_size}));
    }
    Array captured = (sliced.size() == 1) ? sliced[0] : mx::concatenate(sliced, -1);

    inject_dspark_captured(weights, prefix, cfg, session, captured, pos_base, exact_lanes);
}

// Set VESPERFORGE_DSV41_DSPARK_BATCH_ATTN=0 to fall back to per-lane DSpark RoPE,
// activation quantization and block attention loops.
inline bool dspark_batch_attn_enabled() {
    const char* env = std::getenv("VESPERFORGE_DSV41_DSPARK_BATCH_ATTN");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

inline thread_local uint64_t dspark_kv_rope_quant_spans_calls = 0;
inline thread_local uint64_t dspark_q_o_rope_spans_calls = 0;
inline thread_local uint64_t dspark_batch_attn_calls = 0;
inline thread_local uint64_t dspark_batch_attn_probes = 0;

// Multi-span fused partial traditional RoPE + FP8 UE8M0 act_quant on 2D [in_rows, dim] BF16.
// row_info has shape [out_rows, 2] int32 with {src_row, pos} per output row.
// Uses 4 simdgroups (128 threads/row for dim=512) with packed_bfloat4 loads/stores
// (2-byte aligned, safe for offset() == 4u) and zero threadgroup memory.
inline Array dspark_kv_rope_act_quant_spans_gpu(const Array& kv_all,
                                                const Array& inv_freqs,
                                                const Array& row_info,
                                                int rope_dim,
                                                int gs) {
    if (kv_all.ndim() != 2 || row_info.ndim() != 2 || row_info.shape(1) != 2) {
        throw std::invalid_argument("dspark_kv_rope_act_quant_spans_gpu expects 2D kv_all and [out_rows, 2] row_info");
    }
    const int dim = kv_all.shape(1);
    const int out_rows = row_info.shape(0);
    if (out_rows <= 0 || dim <= 0) {
        return mx::zeros({std::max(0, out_rows), std::max(0, dim)}, mx::bfloat16);
    }
    auto kv_c = (kv_all.dtype() == mx::bfloat16 && vf::is_known_row_contiguous(kv_all))
        ? kv_all
        : mx::contiguous(kv_all.dtype() == mx::bfloat16 ? kv_all : mx::astype(kv_all, mx::bfloat16));
    auto inv_c = (inv_freqs.dtype() == mx::float32 && vf::is_known_row_contiguous(inv_freqs))
        ? inv_freqs
        : mx::contiguous(inv_freqs.dtype() == mx::float32 ? inv_freqs : mx::astype(inv_freqs, mx::float32));
    auto info_c = (row_info.dtype() == mx::int32 && vf::is_known_row_contiguous(row_info))
        ? row_info
        : mx::contiguous(row_info.dtype() == mx::int32 ? row_info : mx::astype(row_info, mx::int32));

    const int nope_dim = dim - rope_dim;
    const bool supported =
        dspark_batch_attn_enabled() &&
        mx::default_device() == mx::Device::gpu &&
        mx::metal::is_available() &&
        dim <= 512 && (dim % 32) == 0 &&
        rope_dim > 0 && rope_dim <= dim &&
        (rope_dim % 4) == 0 && (nope_dim % 4) == 0 &&
        (gs == 32 || gs == 128) && (dim % gs) == 0 &&
        inv_c.ndim() == 1 && inv_c.shape(0) >= rope_dim / 2;

    if (!supported) {
        auto src_idx = mx::squeeze(mx::slice(info_c, {0, 0}, {out_rows, 1}), 1);
        auto pos_idx = mx::squeeze(mx::slice(info_c, {0, 1}, {out_rows, 2}), 1);
        auto gathered = mx::take(kv_c, src_idx, 0);
        auto rotated = rope::apply_partial_traditional_gpu(gathered, inv_c, pos_idx, rope_dim, false);
        return quant::act_quant_bf16_gpu(rotated, gs);
    }

    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_dspark_kv_rope_act_quant_spans",
        {"kv", "inv_freqs", "row_info"},
        {"out"},
        R"metal(
        const uint qid = thread_position_in_threadgroup.x;
        const uint out_row = threadgroup_position_in_grid.y;
        const size_t info_base = size_t(out_row) * 2u;
        const size_t src_row = size_t(row_info[info_base]);
        const float pos = float(row_info[info_base + 1u]);
        bfloat4 r = bfloat4(bfloat(0.0f));
        if (qid < uint(QUADS)) {
            const size_t src_elem = src_row * size_t(DIM) + size_t(qid) * 4u;
            const packed_bfloat4 v = *reinterpret_cast<const device packed_bfloat4*>(kv + src_elem);
            if (qid < uint(NOPE_QUADS)) {
                r = bfloat4(v.x, v.y, v.z, v.w);
            } else {
                const uint rp0 = (qid - uint(NOPE_QUADS)) * 2u;
                const float a0 = pos * inv_freqs[rp0];
                const float c0 = cos(a0);
                const float s0 = sin(a0);
                const float a1 = pos * inv_freqs[rp0 + 1u];
                const float c1 = cos(a1);
                const float s1 = sin(a1);
                const float re0 = float(v.x);
                const float im0 = float(v.y);
                const float re1 = float(v.z);
                const float im1 = float(v.w);
                r = bfloat4(
                    bfloat(re0 * c0 - im0 * s0),
                    bfloat(re0 * s0 + im0 * c0),
                    bfloat(re1 * c1 - im1 * s1),
                    bfloat(re1 * s1 + im1 * c1));
            }
        }
        const float v0 = float(r.x);
        const float v1 = float(r.y);
        const float v2 = float(r.z);
        const float v3 = float(r.w);
        float amax = 1e-4f;
        amax = max(amax, fabs(v0));
        amax = max(amax, fabs(v1));
        amax = max(amax, fabs(v2));
        amax = max(amax, fabs(v3));
        if (GS == 32) {
            amax = max(amax, simd_shuffle_xor(amax, 1u));
            amax = max(amax, simd_shuffle_xor(amax, 2u));
            amax = max(amax, simd_shuffle_xor(amax, 4u));
        } else {
            amax = simd_max(amax);
        }
        if (qid < uint(QUADS)) {
            const uchar sc_u8 = dsv41_f32_ceil_pow2_ue8m0(amax * (1.0f / 448.0f));
            const float sc = dsv41_ue8m0_to_f32(sc_u8);
            const uchar q0 = dsv41_f32_to_e4m3fn(clamp(v0 / sc, -448.0f, 448.0f));
            const uchar q1 = dsv41_f32_to_e4m3fn(clamp(v1 / sc, -448.0f, 448.0f));
            const uchar q2 = dsv41_f32_to_e4m3fn(clamp(v2 / sc, -448.0f, 448.0f));
            const uchar q3 = dsv41_f32_to_e4m3fn(clamp(v3 / sc, -448.0f, 448.0f));
            const size_t dst_elem = size_t(out_row) * size_t(DIM) + size_t(qid) * 4u;
            *reinterpret_cast<device packed_bfloat4*>(out + dst_elem) = packed_bfloat4(
                bfloat(dsv41_e4m3fn_to_f32(q0) * sc),
                bfloat(dsv41_e4m3fn_to_f32(q1) * sc),
                bfloat(dsv41_e4m3fn_to_f32(q2) * sc),
                bfloat(dsv41_e4m3fn_to_f32(q3) * sc));
        }
        )metal",
        quant::kQuantMetalHeader);

    const int quads = dim / 4;
    const int tg_threads = ((quads + 31) / 32) * 32;
    ++dspark_kv_rope_quant_spans_calls;
    return kernel({kv_c, inv_c, info_c},
                  {{out_rows, dim}}, {mx::bfloat16},
                  {tg_threads, out_rows, 1}, {tg_threads, 1, 1},
                  {{"DIM", dim}, {"QUADS", quads}, {"NOPE_QUADS", nope_dim / 4}, {"GS", gs}},
                  std::nullopt, false, {})[0];
}

// Multi-span partial traditional RoPE (forward or conjugate inverse) on 3D [total_rows, heads, dim] BF16.
// Writes directly to a contiguous output buffer with zero per-lane slicing or concatenation.
inline Array dspark_q_o_rope_spans_gpu(const Array& x,
                                       const Array& inv_freqs,
                                       const Array& positions,
                                       int rope_dim,
                                       bool inverse) {
    if (x.ndim() != 3 || positions.ndim() != 1 || positions.shape(0) != x.shape(0)) {
        throw std::invalid_argument("dspark_q_o_rope_spans_gpu expects 3D x and matching 1D positions");
    }
    const int rows = x.shape(0);
    const int heads = x.shape(1);
    const int dim = x.shape(2);
    auto x_c = (x.dtype() == mx::bfloat16 && vf::is_known_row_contiguous(x))
        ? x
        : mx::contiguous(x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16));
    if (rows <= 0 || heads <= 0 || dim <= 0) {
        return x_c;
    }
    auto inv_c = (inv_freqs.dtype() == mx::float32 && vf::is_known_row_contiguous(inv_freqs))
        ? inv_freqs
        : mx::contiguous(inv_freqs.dtype() == mx::float32 ? inv_freqs : mx::astype(inv_freqs, mx::float32));
    auto pos_c = (positions.dtype() == mx::int32 && vf::is_known_row_contiguous(positions))
        ? positions
        : mx::contiguous(positions.dtype() == mx::int32 ? positions : mx::astype(positions, mx::int32));

    const int nope_dim = dim - rope_dim;
    const bool supported =
        dspark_batch_attn_enabled() &&
        mx::default_device() == mx::Device::gpu &&
        mx::metal::is_available() &&
        dim <= 512 && (dim % 4) == 0 &&
        rope_dim > 0 && rope_dim <= dim &&
        (rope_dim % 4) == 0 && (nope_dim % 4) == 0 &&
        inv_c.ndim() == 1 && inv_c.shape(0) >= rope_dim / 2;

    if (!supported) {
        return rope::apply_partial_traditional_gpu(x_c, inv_c, pos_c, rope_dim, inverse);
    }

    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_dspark_q_o_rope_spans",
        {"x", "inv_freqs", "positions"},
        {"out"},
        R"metal(
        const uint qid = thread_position_in_threadgroup.x;
        if (qid >= uint(QUADS)) return;
        const uint head = threadgroup_position_in_grid.y;
        const uint row = threadgroup_position_in_grid.z;
        const size_t elem = (size_t(row) * size_t(HEADS) + size_t(head)) * size_t(DIM) + size_t(qid) * 4u;
        const packed_bfloat4 v = *reinterpret_cast<const device packed_bfloat4*>(x + elem);
        if (qid < uint(NOPE_QUADS)) {
            *reinterpret_cast<device packed_bfloat4*>(out + elem) = v;
            return;
        }
        const uint rp0 = (qid - uint(NOPE_QUADS)) * 2u;
        const float pos = float(positions[row]);
        const float a0 = pos * inv_freqs[rp0];
        const float c0 = cos(a0);
        const float s0 = (INVERSE != 0) ? -sin(a0) : sin(a0);
        const float a1 = pos * inv_freqs[rp0 + 1u];
        const float c1 = cos(a1);
        const float s1 = (INVERSE != 0) ? -sin(a1) : sin(a1);
        const float re0 = float(v.x);
        const float im0 = float(v.y);
        const float re1 = float(v.z);
        const float im1 = float(v.w);
        *reinterpret_cast<device packed_bfloat4*>(out + elem) = packed_bfloat4(
            bfloat(re0 * c0 - im0 * s0),
            bfloat(re0 * s0 + im0 * c0),
            bfloat(re1 * c1 - im1 * s1),
            bfloat(re1 * s1 + im1 * c1));
        )metal");

    const int quads = dim / 4;
    const int tg_threads = ((quads + 31) / 32) * 32;
    ++dspark_q_o_rope_spans_calls;
    return kernel({x_c, inv_c, pos_c},
                  {{rows, heads, dim}}, {mx::bfloat16},
                  {tg_threads, heads, rows}, {tg_threads, 1, 1},
                  {{"DIM", dim}, {"HEADS", heads}, {"QUADS", quads},
                   {"NOPE_QUADS", nope_dim / 4}, {"INVERSE", inverse ? 1 : 0}},
                  std::nullopt, false, {})[0];
}

// Set VESPERFORGE_DSV41_COHORT_TAP_PRESLICE=0 to disable ring-window pre-slicing
// before main_proj and per-stage wkv in inject_dspark_context_kv_cohort.
inline bool dspark_cohort_tap_preslice_enabled() {
    const char* env = std::getenv("VESPERFORGE_DSV41_COHORT_TAP_PRESLICE");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

inline thread_local uint64_t dspark_cohort_tap_preslice_calls = 0;
inline thread_local uint64_t dspark_cohort_tap_preslice_probes = 0;

// Gather kept rows from three [total_rows, dim] BF16 taps directly into [kept_rows, 3 * dim]
// without allocating full-length concatenated or per-tap intermediate buffers.
inline Array dspark_gather_concat3_bf16_gpu(const std::vector<Array>& taps,
                                            const std::vector<int32_t>& src_rows) {
    const int kept_rows = static_cast<int>(src_rows.size());
    const int dim = taps[0].shape(1);
    if (taps.size() == 3 && kept_rows >= 8 && dim > 0 &&
        mx::default_device() == mx::Device::gpu && mx::metal::is_available() &&
        std::all_of(taps.begin(), taps.end(), [&](const Array& t) {
            return t.ndim() == 2 && t.dtype() == mx::bfloat16 &&
                   t.shape(0) == taps[0].shape(0) && t.shape(1) == dim &&
                   vf::is_known_row_contiguous(t);
        })) {
        Array idx_arr(src_rows.data(), {kept_rows}, mx::int32);
        if ((dim % 4) == 0) {
            static const auto vec4_kernel = vf::metal_kernel(
                "vf_dsv41_gather_concat3_bf16_vec4", {"a", "b", "c", "src_rows"}, {"out"},
                R"metal(
                const size_t col4 = size_t(thread_position_in_grid.x) * 4u;
                const size_t out_row = size_t(thread_position_in_grid.y);
                const size_t tap = size_t(thread_position_in_grid.z);
                const device bfloat* src = tap == 0u ? a : (tap == 1u ? b : c);
                const size_t dim = size_t(DIM);
                const size_t src_row = size_t(src_rows[out_row]);
                const packed_bfloat4 v = *reinterpret_cast<const device packed_bfloat4*>(
                    src + src_row * dim + col4);
                *reinterpret_cast<device packed_bfloat4*>(
                    out + (out_row * 3u + tap) * dim + col4) = v;
                )metal", "", true);
            const int dim4 = dim / 4;
            return vec4_kernel({taps[0], taps[1], taps[2], idx_arr},
                               {{kept_rows, 3 * dim}}, {mx::bfloat16},
                               {dim4, kept_rows, 3}, {std::min(dim4, 256), 1, 1},
                               {{"DIM", dim}}, std::nullopt, false, {})[0];
        }
        static const auto scalar_kernel = vf::metal_kernel(
            "vf_dsv41_gather_concat3_bf16", {"a", "b", "c", "src_rows"}, {"out"},
            R"metal(
            const size_t col = size_t(thread_position_in_grid.x);
            const size_t out_row = size_t(thread_position_in_grid.y);
            const size_t tap = size_t(thread_position_in_grid.z);
            const device bfloat* src = tap == 0u ? a : (tap == 1u ? b : c);
            const size_t dim = size_t(DIM);
            const size_t src_row = size_t(src_rows[out_row]);
            out[(out_row * 3u + tap) * dim + col] = src[src_row * dim + col];
            )metal", "", true);
        return scalar_kernel({taps[0], taps[1], taps[2], idx_arr},
                             {{kept_rows, 3 * dim}}, {mx::bfloat16},
                             {dim, kept_rows, 3}, {std::min(dim, 256), 1, 1},
                             {{"DIM", dim}}, std::nullopt, false, {})[0];
    }
    Array idx_arr(src_rows.data(), {kept_rows}, mx::int32);
    std::vector<Array> sliced;
    sliced.reserve(taps.size());
    for (const auto& t : taps) {
        sliced.push_back(mx::take(t, idx_arr, 0));
    }
    return sliced.size() == 1 ? std::move(sliced[0]) : mx::concatenate(std::move(sliced), -1);
}

// Verify on a private GPU stream that pre-slicing [total_rows -> kept_rows] preserves 0-ULP
// outputs across main_proj and every stage wkv for the active weight format, precision phase,
// and row-width regime.
inline bool dspark_cohort_tap_preslice_exact_ok(const Weights& weights,
                                                const std::string& prefix,
                                                const Config& cfg,
                                                int total_rows,
                                                int kept_rows,
                                                int tap_in,
                                                bool exact_lanes,
                                                bool aligned64) {
    if (!dspark_cohort_tap_preslice_enabled() ||
        kept_rows <= 0 || kept_rows >= total_rows ||
        mx::default_device() != mx::Device::gpu || !mx::metal::is_available()) {
        return false;
    }
    const std::string p0 = dspark_key(prefix, "mtp.0");
    const std::string mp_key = p0 + ".main_proj";
    const auto* mp = weights.trellis_linear(mp_key);
    bool any_trellis = mp != nullptr;
    const auto wide_trellis = [](const TrellisLinearEntry* entry) {
        return entry != nullptr && !entry->grouped_words && trellis::prefill_tile_aligned(*entry);
    };
    bool all_wide_trellis = aligned64 && kept_rows >= 64 &&
                            mx::metal::is_nax_available() && wide_trellis(mp);
    bool any_fast = weights.has_fast(mp_key);
    auto weight_id = [&](const std::string& key) -> uintptr_t {
        if (const auto* tr = weights.trellis_linear(key)) {
            return tr->words.id();
        }
        return weights.get(key + ".weight").id();
    };
    for (int s = 0; s < cfg.dspark_num_stages; ++s) {
        const std::string wkv_key = dspark_key(prefix, "mtp." + std::to_string(s) + ".attn.wkv");
        const auto* wkv = weights.trellis_linear(wkv_key);
        any_trellis |= wkv != nullptr;
        all_wide_trellis &= wide_trellis(wkv);
        if (weights.has_fast(wkv_key)) any_fast = true;
    }
    // Aligned wide NAX tiles retain the same per-row reduction, including preunpacked weights.
    if (all_wide_trellis) return true;

    const auto& prec = precision::current();
    const precision::Plan nax_verify_bits =
        prec.plan & precision::c_verify_nax_qmv;
    const precision::Plan plan_bits = nax_verify_bits;
    const bool crosses_nax_verify_qmv =
        prec.phase == precision::Phase::decode && nax_verify_bits != 0 &&
        kept_rows <= 8 && total_rows > 8;
    if (exact_lanes && !any_trellis && !crosses_nax_verify_qmv && (kept_rows > 4 || !any_fast)) {
        return true;
    }
    // Map row counts into discrete dispatch regimes covering nax_verify_qmv (<=8),
    // trellis nax_rows (<=16), small prefill (17..32), prefill without preunpack (33..1023),
    // ==1024 boundary, and >1024 preunpack prefill.
    auto row_regime = [](int rows) -> int {
        if (rows <= 8) return 0;
        if (rows <= 16) return 1;
        if (rows <= 32) return 2;
        if (rows <= 1023) return 3;
        if (rows == 1024) return 4;
        return 5;
    };
    auto regime_kept_rep = [](int reg) -> int {
        switch (reg) {
            case 0: return 4;
            case 1: return 12;
            case 2: return 24;
            case 3: return 64;
            case 4: return 1024;
            default: return 1088;
        }
    };
    auto regime_total_rep = [](int reg) -> int {
        switch (reg) {
            case 0: return 8;
            case 1: return 16;
            case 2: return 32;
            default: return 128;
        }
    };
    const int total_reg = row_regime(total_rows);
    const int kept_reg = row_regime(kept_rows);
    struct ProbeKey {
        int total_reg = 0;
        int kept_reg = 0;
        int stages = 0;
        bool exact_lanes = false;
        bool aligned64 = false;
        precision::Phase phase = precision::Phase::prefill;
        precision::Plan plan_bits = 0;
        uint64_t weights_generation = 0;
        uintptr_t mp_id = 0;
        uintptr_t wkv_sig = 0;
        bool operator==(const ProbeKey& o) const = default;
    };
    uintptr_t wkv_sig = 0;
    for (int stage = 0; stage < cfg.dspark_num_stages; ++stage) {
        const auto id = weight_id(dspark_key(prefix, "mtp." + std::to_string(stage) + ".attn.wkv"));
        wkv_sig ^= id + 0x9e3779b97f4a7c15ULL + (wkv_sig << 6) + (wkv_sig >> 2);
    }
    const ProbeKey key{total_reg, kept_reg, cfg.dspark_num_stages, exact_lanes, aligned64,
                       prec.phase, plan_bits, weights.generation, weight_id(mp_key), wkv_sig};
    static std::shared_mutex cache_mutex;
    static std::vector<std::pair<ProbeKey, bool>> cache;
    const auto find = [&] {
        return std::find_if(cache.begin(), cache.end(), [&](const auto& entry) { return entry.first == key; });
    };
    {
        const std::shared_lock lock(cache_mutex);
        if (const auto it = find(); it != cache.end()) return it->second;
    }
    const std::unique_lock lock(cache_mutex);
    if (const auto it = find(); it != cache.end()) return it->second;
    ++dspark_cohort_tap_preslice_probes;
    struct StreamDrainGuard {
        mx::Stream s;
        ~StreamDrainGuard() noexcept {
            try {
                mx::synchronize(s);
            } catch (...) {
            }
        }
    };
    struct RestoreProbeCounters {
        uint64_t trellis_nax_rows = trellis::nax_rows_calls;
        uint64_t trellis_nax_prefill = trellis::nax_prefill_calls;
        uint64_t trellis_nax_prefill_preunpack = trellis::nax_prefill_preunpack_calls;
        std::array<uint64_t, 33> row_exact_calls = row_exact_qmv::calls;
        uint64_t row_exact_paired_four = row_exact_qmv::paired_four_calls;
        uint64_t row_exact_register_tile = row_exact_qmv::register_tile_calls;
        uint64_t row_exact_large_vocab = row_exact_qmv::large_vocab_calls;
        uint64_t dense_stock_m4 = dense_stock_m4_projection_calls;
        uint64_t fast_hot_weight = fast_hot_weight_calls;
        uint64_t narrow_row = narrow_row_qmv::calls;
        uint64_t bf16_calls = bf16_gemv::calls;
        uint64_t bf16_wide_head = bf16_gemv::wide_head_calls;
        uint64_t bf16_woa8 = bf16_gemv::woa8_calls;
        uint64_t affine_calls = affine_gemv::calls;
        uint64_t mxfp8_calls = mxfp8_gemv::calls;
        ~RestoreProbeCounters() noexcept {
            trellis::nax_rows_calls = trellis_nax_rows;
            trellis::nax_prefill_calls = trellis_nax_prefill;
            trellis::nax_prefill_preunpack_calls = trellis_nax_prefill_preunpack;
            row_exact_qmv::calls = row_exact_calls;
            row_exact_qmv::paired_four_calls = row_exact_paired_four;
            row_exact_qmv::register_tile_calls = row_exact_register_tile;
            row_exact_qmv::large_vocab_calls = row_exact_large_vocab;
            dense_stock_m4_projection_calls = dense_stock_m4;
            fast_hot_weight_calls = fast_hot_weight;
            narrow_row_qmv::calls = narrow_row;
            bf16_gemv::calls = bf16_calls;
            bf16_gemv::wide_head_calls = bf16_wide_head;
            bf16_gemv::woa8_calls = bf16_woa8;
            affine_gemv::calls = affine_calls;
            mxfp8_gemv::calls = mxfp8_calls;
        }
    };
    const int probe_kept = regime_kept_rep(kept_reg);
    int probe_total = regime_total_rep(total_reg);
    if (probe_total <= probe_kept) {
        probe_total = probe_kept + (aligned64 ? 64 : 1);
    }
    int shift = 1;
    if (aligned64) {
        shift = ((probe_total - probe_kept) / 64) * 64;
        if (shift <= 0) {
            shift = 64;
            probe_total = probe_kept + 64;
        }
    }
    bool ok = false;
    {
        const RestoreProbeCounters restore_counters{};
        try {
            static thread_local const auto stream = vf::new_stream(mx::Device::gpu);
            const StreamDrainGuard drain{stream};
            const mx::StreamContext scope(stream);
            auto check_proj = [&](const std::string& proj_key, int in_dim, int out_dim, uint32_t seed) -> bool {
                auto x_full = mx::astype(
                    mx::random::normal({probe_total, in_dim}, mx::float32, 0.0f, 0.4f, mx::random::key(seed)),
                    mx::bfloat16);
                auto x_kept = mx::slice(x_full, {shift, 0}, {shift + probe_kept, in_dim});
                auto y_full = decode_linear(weights, x_full, proj_key, exact_lanes);
                auto y_ref = mx::contiguous(mx::astype(
                    mx::slice(y_full, {shift, 0}, {shift + probe_kept, out_dim}), mx::bfloat16));
                auto y_kept = mx::contiguous(mx::astype(
                    decode_linear(weights, x_kept, proj_key, exact_lanes), mx::bfloat16));
                mx::eval({y_ref, y_kept});
                return y_ref.shape() == y_kept.shape() &&
                       std::memcmp(y_ref.data<mx::bfloat16_t>(), y_kept.data<mx::bfloat16_t>(),
                                   y_ref.nbytes()) == 0;
            };
            ok = check_proj(mp_key, tap_in, cfg.hidden_size, 0x64733932u);
            for (int s = 0; ok && s < cfg.dspark_num_stages; ++s) {
                const std::string wkv_key = dspark_key(prefix, "mtp." + std::to_string(s) + ".attn.wkv");
                ok = check_proj(wkv_key, cfg.hidden_size, cfg.head_dim,
                                0x64733940u + static_cast<uint32_t>(s));
            }
        } catch (...) {
            ok = false;
        }
    }
    cache.push_back({key, ok});
    return ok;
}

// Batched multi-lane context KV injection across W >= 1 sessions with arbitrary
// per-lane row counts: runs main_proj + main_norm and each stage's wkv + kv_norm
// once over kept ring-window rows, then applies per-lane RoPE and FP8 round-trip.
inline void inject_dspark_context_kv_cohort(const Weights& weights,
                                            const std::string& prefix,
                                            const Config& cfg,
                                            std::vector<Session*>& sessions,
                                            const std::vector<Array>& taps,
                                            const std::vector<int>& start_positions,
                                            const std::vector<int>& lane_lengths,
                                            bool exact_lanes) {
    const int w = static_cast<int>(sessions.size());
    if (!cfg.has_dspark() || taps.empty() || w <= 0) {
        return;
    }
    if (w == 1) {
        if (lane_lengths.empty() || lane_lengths[0] <= 0) {
            return;
        }
        inject_dspark_context_kv(weights, prefix, cfg, *sessions[0], taps,
                                 start_positions[0], exact_lanes);
        return;
    }
    if (taps.size() != cfg.dspark_target_layer_ids.size()) {
        throw std::invalid_argument("DSpark tap count does not match target_layer_ids");
    }
    if (static_cast<int>(start_positions.size()) != w || static_cast<int>(lane_lengths.size()) != w) {
        throw std::invalid_argument("DSpark cohort injection metadata size mismatch");
    }
    int total_rows = 0;
    int kept_total = 0;
    bool aligned64 = true;
    std::vector<int> keep_offsets(static_cast<size_t>(w), 0);
    std::vector<int> keep_counts(static_cast<size_t>(w), 0);
    std::vector<int> keep_pos_bases(static_cast<size_t>(w), 0);
    std::vector<int32_t> keep_src_rows;
    {
        int offset = 0;
        int out_off = 0;
        for (int i = 0; i < w; ++i) {
            const int len = lane_lengths[static_cast<size_t>(i)];
            if (len <= 0) {
                continue;
            }
            const int keep = std::min(len, cfg.dspark_ring_size);
            const int src_base = offset + (len - keep);
            const int pos_base = start_positions[static_cast<size_t>(i)] + (len - keep);
            if ((src_base % 64) != (out_off % 64)) {
                aligned64 = false;
            }
            keep_offsets[static_cast<size_t>(i)] = out_off;
            keep_counts[static_cast<size_t>(i)] = keep;
            keep_pos_bases[static_cast<size_t>(i)] = pos_base;
            total_rows += len;
            kept_total += keep;
            out_off += keep;
            offset += len;
        }
    }
    if (total_rows <= 0 || kept_total <= 0) {
        return;
    }

    const int tap_in = static_cast<int>(taps.size()) * cfg.hidden_size;
    const bool presliced = kept_total < total_rows &&
                           dspark_cohort_tap_preslice_exact_ok(
                               weights, prefix, cfg, total_rows, kept_total, tap_in,
                               exact_lanes, aligned64);
    Array captured(0.0f);
    if (presliced) {
        ++dspark_cohort_tap_preslice_calls;
        keep_src_rows.reserve(static_cast<size_t>(kept_total));
        int offset = 0;
        for (int i = 0; i < w; ++i) {
            const int len = lane_lengths[static_cast<size_t>(i)];
            if (len <= 0) {
                continue;
            }
            const int keep = keep_counts[static_cast<size_t>(i)];
            const int src_base = offset + (len - keep);
            for (int r = 0; r < keep; ++r) {
                keep_src_rows.push_back(src_base + r);
            }
            offset += len;
        }
        captured = dspark_gather_concat3_bf16_gpu(taps, keep_src_rows);
    } else {
        captured = (taps.size() == 1) ? taps[0] : mx::concatenate(taps, -1);
    }

    const std::string p0 = dspark_key(prefix, "mtp.0");
    auto main_proj = decode_linear(weights, captured, p0 + ".main_proj", exact_lanes);
    auto main_x = rms_norm(main_proj, weights.get(p0 + ".main_norm.weight"), cfg.norm_eps);

    const Array inv_freqs = dspark_inv_freqs_gpu(cfg);
    const bool use_spans = dspark_batch_attn_enabled() &&
                           mx::default_device() == mx::Device::gpu &&
                           mx::metal::is_available();
    std::vector<int32_t> row_info_vals;
    if (use_spans) {
        row_info_vals.reserve(static_cast<size_t>(kept_total) * 2u);
        int offset = 0;
        for (int i = 0; i < w; ++i) {
            const int len = lane_lengths[static_cast<size_t>(i)];
            if (len <= 0) {
                continue;
            }
            const int keep = keep_counts[static_cast<size_t>(i)];
            const int src_base = presliced ? keep_offsets[static_cast<size_t>(i)] : (offset + (len - keep));
            const int pos_base = keep_pos_bases[static_cast<size_t>(i)];
            for (int r = 0; r < keep; ++r) {
                row_info_vals.push_back(src_base + r);
                row_info_vals.push_back(pos_base + r);
            }
            offset += len;
        }
    }
    Array row_info_arr = use_spans
        ? Array(row_info_vals.data(), {kept_total, 2}, mx::int32)
        : mx::zeros({0, 2}, mx::int32);

    auto kv_siblings = dspark_context_kv_siblings(weights, prefix, cfg, main_x);
    for (int s = 0; s < cfg.dspark_num_stages; ++s) {
        const std::string ap = dspark_key(prefix, "mtp." + std::to_string(s) + ".attn");
        auto kv_raw = kv_siblings.empty() ? decode_linear(weights, main_x, ap + ".wkv", exact_lanes)
                                         : std::move(kv_siblings[static_cast<size_t>(s)]);
        auto kv_all = rms_norm(kv_raw,
                               weights.get(ap + ".kv_norm.weight"), cfg.norm_eps);
        if (use_spans) {
            auto kv_quant = dspark_kv_rope_act_quant_spans_gpu(
                kv_all, inv_freqs, row_info_arr, cfg.rope_head_dim, cfg.swa_main_group_size);
            for (int i = 0; i < w; ++i) {
                const int keep = keep_counts[static_cast<size_t>(i)];
                if (keep <= 0) {
                    continue;
                }
                const int out_off = keep_offsets[static_cast<size_t>(i)];
                auto kv_i = mx::slice(kv_quant, {out_off, 0}, {out_off + keep, cfg.head_dim});
                sessions[static_cast<size_t>(i)]->dspark_rings[static_cast<size_t>(s)].write_rows_gpu(
                    keep_pos_bases[static_cast<size_t>(i)], kv_i);
            }
            continue;
        }
        int offset = 0;
        for (int i = 0; i < w; ++i) {
            const int len = lane_lengths[static_cast<size_t>(i)];
            if (len <= 0) {
                continue;
            }
            const int keep = keep_counts[static_cast<size_t>(i)];
            const int src_base = presliced ? keep_offsets[static_cast<size_t>(i)] : (offset + (len - keep));
            const int pos_base = keep_pos_bases[static_cast<size_t>(i)];
            auto kv_i = mx::slice(kv_all, {src_base, 0}, {src_base + keep, cfg.head_dim});
            kv_i = rope::apply_partial_traditional_gpu(
                kv_i, inv_freqs, pos_base, 1, cfg.rope_head_dim, false);
            kv_i = quant::act_quant_bf16_gpu(kv_i, cfg.swa_main_group_size);
            sessions[static_cast<size_t>(i)]->dspark_rings[static_cast<size_t>(s)].write_rows_gpu(
                pos_base, kv_i);
            offset += len;
        }
    }
}

// Batched single-token context KV injection across W >= 1 decode lanes.
inline void inject_dspark_context_kv_batch(const Weights& weights,
                                           const std::string& prefix,
                                           const Config& cfg,
                                           std::vector<Session*>& sessions,
                                           const std::vector<Array>& taps,
                                           const std::vector<int>& start_positions,
                                           bool exact_lanes) {
    std::vector<int> ones(sessions.size(), 1);
    inject_dspark_context_kv_cohort(weights, prefix, cfg, sessions, taps,
                                    start_positions, ones, exact_lanes);
}

// Dense attention over [kv_hist, kv_blk] with FP32 online softmax and attn_sink.
// Default causal=false gives full bidirectional visibility across all B block keys.
// Setting causal=true is only for causal-vs-bidirectional parity tests.
inline Array dspark_block_attention(const Array& q,
                                    const Array& kv_hist,
                                    const Array& kv_blk,
                                    const Array& attn_sink,
                                    int head_dim,
                                    bool causal = false) {
    const int block_len = q.shape(0);
    const int num_heads = q.shape(1);
    const int hist_len = kv_hist.shape(0);
    const int total_k = hist_len + block_len;

    Array kv_all = (hist_len > 0) ? mx::concatenate({kv_hist, kv_blk}, 0) : kv_blk;
    auto q_f32 = mx::transpose(mx::astype(q, mx::float32), {1, 0, 2});
    auto k_f32 = mx::astype(kv_all, mx::float32);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    auto scores = mx::multiply(mx::matmul(q_f32, mx::transpose(k_f32)), Array(scale, mx::float32));

    if (causal && block_len > 1) {
        std::vector<float> mask_vals(static_cast<size_t>(block_len) * static_cast<size_t>(total_k), 0.0f);
        const float neg_inf = -std::numeric_limits<float>::infinity();
        for (int qi = 0; qi < block_len; ++qi) {
            for (int ki = hist_len + qi + 1; ki < total_k; ++ki) {
                mask_vals[static_cast<size_t>(qi) * static_cast<size_t>(total_k) + static_cast<size_t>(ki)] =
                    neg_inf;
            }
        }
        auto mask = Array(mask_vals.data(), {1, block_len, total_k}, mx::float32);
        scores = mx::add(scores, mask);
    }

    auto sink = mx::broadcast_to(
        mx::reshape(mx::astype(attn_sink, mx::float32), {num_heads, 1, 1}),
        {num_heads, block_len, 1});
    auto probs_full = mx::softmax(mx::concatenate({scores, sink}, -1), -1);
    auto probs = mx::slice(probs_full, {0, 0, 0}, {num_heads, block_len, total_k});
    auto out = mx::transpose(mx::matmul(probs, k_f32), {1, 0, 2});
    return mx::astype(out, mx::bfloat16);
}

inline Array dspark_block_attention_batch_impl(const Array& q_batch,
                                               const std::vector<Array>& kv_hists,
                                               const Array& kv_blk_batch,
                                               const Array& attn_sink,
                                               int head_dim,
                                               bool causal) {
    const int g = q_batch.shape(0);
    const int block_len = q_batch.shape(1);
    const int num_heads = q_batch.shape(2);
    const int hist_len = kv_hists.empty() ? 0 : kv_hists[0].shape(0);
    const int total_k = hist_len + block_len;
    const int bh = block_len * num_heads;

    Array kv_all = (hist_len > 0)
        ? mx::concatenate({mx::stack(kv_hists, 0), kv_blk_batch}, 1)
        : kv_blk_batch;
    // Flatten [G, B, H, D] -> [G, B * H, D] so matmul runs G fat [B*H, D] x [D, T] GEMMs
    // instead of G*H tiny [B, D] x [D, T] GEMMs, and eliminates both Q and O transposes.
    auto q_f32 = mx::reshape(mx::astype(q_batch, mx::float32), {g, bh, head_dim});
    auto k_f32 = mx::astype(kv_all, mx::float32);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    auto scores = mx::reshape(
        mx::multiply(mx::matmul(q_f32, mx::transpose(k_f32, {0, 2, 1})), Array(scale, mx::float32)),
        {g, block_len, num_heads, total_k});

    if (causal && block_len > 1) {
        std::vector<float> mask_vals(static_cast<size_t>(block_len) * static_cast<size_t>(total_k), 0.0f);
        const float neg_inf = -std::numeric_limits<float>::infinity();
        for (int qi = 0; qi < block_len; ++qi) {
            for (int ki = hist_len + qi + 1; ki < total_k; ++ki) {
                mask_vals[static_cast<size_t>(qi) * static_cast<size_t>(total_k) + static_cast<size_t>(ki)] =
                    neg_inf;
            }
        }
        auto mask = Array(mask_vals.data(), {1, block_len, 1, total_k}, mx::float32);
        scores = mx::add(scores, mask);
    }

    auto sink = mx::broadcast_to(
        mx::reshape(mx::astype(attn_sink, mx::float32), {1, 1, num_heads, 1}),
        {g, block_len, num_heads, 1});
    auto probs_full = mx::softmax(mx::concatenate({scores, sink}, -1), -1);
    auto probs = mx::reshape(
        mx::slice(probs_full, {0, 0, 0, 0}, {g, block_len, num_heads, total_k}),
        {g, bh, total_k});
    auto out = mx::matmul(probs, k_f32);
    return mx::reshape(mx::astype(out, mx::bfloat16), {g, block_len, num_heads, head_dim});
}

inline bool dspark_block_attention_batch_exact_ok(int g,
                                                  int num_heads,
                                                  int head_dim,
                                                  int block_len,
                                                  int hist_len,
                                                  bool causal) {
    if (!dspark_batch_attn_enabled() || g < 2 ||
        mx::default_device() != mx::Device::gpu || !mx::metal::is_available()) {
        return false;
    }
    struct ProbeKey {
        int g = 0;
        int num_heads = 0;
        int head_dim = 0;
        int block_len = 0;
        int hist_len = 0;
        bool causal = false;
        bool operator==(const ProbeKey& o) const = default;
    };
    const ProbeKey key{g, num_heads, head_dim, block_len, hist_len, causal};
    static thread_local std::optional<std::pair<ProbeKey, bool>> last;
    if (last && last->first == key) return last->second;
    static std::shared_mutex cache_mutex;
    static std::vector<std::pair<ProbeKey, bool>> cache;
    const auto find = [&] {
        return std::find_if(cache.begin(), cache.end(), [&](const auto& entry) { return entry.first == key; });
    };
    {
        const std::shared_lock lock(cache_mutex);
        if (const auto it = find(); it != cache.end()) {
            last = *it;
            return last->second;
        }
    }
    const std::unique_lock lock(cache_mutex);
    if (const auto it = find(); it != cache.end()) {
        last = *it;
        return last->second;
    }
    ++dspark_batch_attn_probes;
    struct StreamDrainGuard {
        mx::Stream s;
        ~StreamDrainGuard() noexcept {
            try {
                mx::synchronize(s);
            } catch (...) {
            }
        }
    };
    bool ok = false;
    try {
        static thread_local const auto stream = vf::new_stream(mx::Device::gpu);
        const StreamDrainGuard drain{stream};
        const mx::StreamContext scope(stream);
        const int total_k = hist_len + block_len;
        const int bh = block_len * num_heads;
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        auto q_batch = mx::astype(
            mx::random::normal({g, block_len, num_heads, head_dim}, mx::float32, 0.0f, 0.6f,
                               mx::random::key(0x64733531u)),
            mx::bfloat16);
        auto kv_blk_batch = mx::astype(
            mx::random::normal({g, block_len, head_dim}, mx::float32, 0.0f, 0.6f,
                               mx::random::key(0x64733532u)),
            mx::bfloat16);
        std::vector<Array> kv_hists;
        kv_hists.reserve(static_cast<size_t>(g));
        for (int i = 0; i < g; ++i) {
            if (hist_len > 0) {
                kv_hists.push_back(mx::astype(
                    mx::random::normal({hist_len, head_dim}, mx::float32, 0.0f, 0.6f,
                                       mx::random::key(0x64733533u + static_cast<uint32_t>(i))),
                    mx::bfloat16));
            } else {
                kv_hists.push_back(mx::zeros({0, head_dim}, mx::bfloat16));
            }
        }
        auto sink = mx::random::normal({num_heads}, mx::float32, -0.5f, 1.0f,
                                       mx::random::key(0x64733539u));

        // Compare FP32 scores and FP32 output before BF16 rounding so any 1-ULP
        // matmul/softmax dispatch difference is caught deterministically.
        Array kv_all_b = (hist_len > 0)
            ? mx::concatenate({mx::stack(kv_hists, 0), kv_blk_batch}, 1)
            : kv_blk_batch;
        auto q_f32_b = mx::reshape(mx::astype(q_batch, mx::float32), {g, bh, head_dim});
        auto k_f32_b = mx::astype(kv_all_b, mx::float32);
        auto sc_b = mx::reshape(
            mx::multiply(mx::matmul(q_f32_b, mx::transpose(k_f32_b, {0, 2, 1})), Array(scale, mx::float32)),
            {g, block_len, num_heads, total_k});
        Array sc_b_masked = sc_b;
        if (causal && block_len > 1) {
            std::vector<float> mask_vals(static_cast<size_t>(block_len) * static_cast<size_t>(total_k), 0.0f);
            const float neg_inf = -std::numeric_limits<float>::infinity();
            for (int qi = 0; qi < block_len; ++qi) {
                for (int ki = hist_len + qi + 1; ki < total_k; ++ki) {
                    mask_vals[static_cast<size_t>(qi) * static_cast<size_t>(total_k) + static_cast<size_t>(ki)] =
                        neg_inf;
                }
            }
            sc_b_masked = mx::add(sc_b, Array(mask_vals.data(), {1, block_len, 1, total_k}, mx::float32));
        }
        auto sk_b = mx::broadcast_to(
            mx::reshape(mx::astype(sink, mx::float32), {1, 1, num_heads, 1}),
            {g, block_len, num_heads, 1});
        auto pf_b = mx::softmax(mx::concatenate({sc_b_masked, sk_b}, -1), -1);
        auto pr_b = mx::reshape(
            mx::slice(pf_b, {0, 0, 0, 0}, {g, block_len, num_heads, total_k}),
            {g, bh, total_k});
        auto got_s = mx::contiguous(sc_b);
        auto got_o = mx::contiguous(mx::reshape(mx::matmul(pr_b, k_f32_b), {g, block_len, num_heads, head_dim}));

        std::vector<Array> ref_s;
        std::vector<Array> ref_o;
        ref_s.reserve(static_cast<size_t>(g));
        ref_o.reserve(static_cast<size_t>(g));
        for (int i = 0; i < g; ++i) {
            auto q_i = mx::squeeze(mx::slice(q_batch, {i, 0, 0, 0}, {i + 1, block_len, num_heads, head_dim}), 0);
            auto kv_i = mx::squeeze(mx::slice(kv_blk_batch, {i, 0, 0}, {i + 1, block_len, head_dim}), 0);
            Array kv_all_i = (hist_len > 0) ? mx::concatenate({kv_hists[static_cast<size_t>(i)], kv_i}, 0) : kv_i;
            auto q_f32_i = mx::transpose(mx::astype(q_i, mx::float32), {1, 0, 2});
            auto k_f32_i = mx::astype(kv_all_i, mx::float32);
            auto sc_i = mx::multiply(mx::matmul(q_f32_i, mx::transpose(k_f32_i)), Array(scale, mx::float32));
            Array sc_i_masked = sc_i;
            if (causal && block_len > 1) {
                std::vector<float> mask_vals(static_cast<size_t>(block_len) * static_cast<size_t>(total_k), 0.0f);
                const float neg_inf = -std::numeric_limits<float>::infinity();
                for (int qi = 0; qi < block_len; ++qi) {
                    for (int ki = hist_len + qi + 1; ki < total_k; ++ki) {
                        mask_vals[static_cast<size_t>(qi) * static_cast<size_t>(total_k) + static_cast<size_t>(ki)] =
                            neg_inf;
                    }
                }
                sc_i_masked = mx::add(sc_i, Array(mask_vals.data(), {1, block_len, total_k}, mx::float32));
            }
            auto sk_i = mx::broadcast_to(
                mx::reshape(mx::astype(sink, mx::float32), {num_heads, 1, 1}),
                {num_heads, block_len, 1});
            auto pf_i = mx::softmax(mx::concatenate({sc_i_masked, sk_i}, -1), -1);
            auto pr_i = mx::slice(pf_i, {0, 0, 0}, {num_heads, block_len, total_k});
            ref_s.push_back(mx::transpose(sc_i, {1, 0, 2}));
            ref_o.push_back(mx::transpose(mx::matmul(pr_i, k_f32_i), {1, 0, 2}));
        }
        auto want_s = mx::contiguous(mx::stack(ref_s, 0));
        auto want_o = mx::contiguous(mx::stack(ref_o, 0));
        mx::eval({got_s, want_s, got_o, want_o});
        ok = (got_s.shape() == want_s.shape()) &&
             (got_o.shape() == want_o.shape()) &&
             (std::memcmp(got_s.data<float>(), want_s.data<float>(), got_s.size() * sizeof(float)) == 0) &&
             (std::memcmp(got_o.data<float>(), want_o.data<float>(), got_o.size() * sizeof(float)) == 0);
    } catch (...) {
        ok = false;
    }
    cache.emplace_back(key, ok);
    last = cache.back();
    return ok;
}

inline Array dspark_block_attention_batch_gpu(const Array& q_batch,
                                              const std::vector<Array>& kv_hists,
                                              const Array& kv_blk_batch,
                                              const Array& attn_sink,
                                              int head_dim,
                                              bool causal = false) {
    const int g = q_batch.shape(0);
    const int block_len = q_batch.shape(1);
    const int num_heads = q_batch.shape(2);
    const int hist_len = kv_hists.empty() ? 0 : kv_hists[0].shape(0);
    if (g >= 2 && dspark_block_attention_batch_exact_ok(g, num_heads, head_dim, block_len, hist_len, causal)) {
        ++dspark_batch_attn_calls;
        return dspark_block_attention_batch_impl(q_batch, kv_hists, kv_blk_batch, attn_sink, head_dim, causal);
    }
    std::vector<Array> parts;
    parts.reserve(static_cast<size_t>(g));
    for (int i = 0; i < g; ++i) {
        auto q_i = mx::squeeze(mx::slice(q_batch, {i, 0, 0, 0}, {i + 1, block_len, num_heads, head_dim}), 0);
        auto kv_i = mx::squeeze(mx::slice(kv_blk_batch, {i, 0, 0}, {i + 1, block_len, head_dim}), 0);
        parts.push_back(dspark_block_attention(q_i, kv_hists[static_cast<size_t>(i)], kv_i, attn_sink, head_dim, causal));
    }
    return mx::stack(std::move(parts), 0);
}

// Run the 3-stage DSpark drafter for one session without mutating session.dspark_rings.
// Draft block positions are [session.cursor .. session.cursor + B - 1] with
// ids = [anchor_token, noise_token_id, ..., noise_token_id].
inline DsparkProposal propose_dspark_block(const Weights& weights,
                                           const std::string& prefix,
                                           const Config& cfg,
                                           const Session& session,
                                           uint32_t anchor_token,
                                           int max_drafts,
                                           float confidence_threshold = 0.0f,
                                           bool exact_lanes = false,
                                           bool causal_block_for_test = false,
                                           bool always_eval_confidence = false,
                                           std::span<const std::optional<Woa8Policy>> dspark_woa8_policies = {},
                                           const sampling::Params* sample = nullptr) {
    DsparkProposal proposal;
    if (!cfg.has_dspark() || max_drafts <= 0) {
        return proposal;
    }
    if (!session.dspark_warm()) {
        return proposal;
    }

    const int block_len = std::min(cfg.dspark_block_size, max_drafts);
    if (block_len <= 0) {
        return proposal;
    }
    proposal.raw_block_size = block_len;

    std::vector<int32_t> block_ids(static_cast<size_t>(block_len), cfg.dspark_noise_token_id);
    block_ids[0] = static_cast<int32_t>(anchor_token);
    Array tok_arr(block_ids.data(), {block_len}, mx::int32);

    auto emb = weights.embedding(tok_arr, dspark_key(prefix, "embed"));
    if (emb.dtype() != mx::bfloat16) {
        emb = mx::astype(emb, mx::bfloat16);
    }
    Array h = mx::broadcast_to(mx::expand_dims(emb, 1), {block_len, cfg.hc_mult, cfg.hidden_size});
    Array pre_mix = make_identity_pre_mix(block_len, cfg.hc_mult);

    const Config stage_cfg = cfg.dspark_stage_config();
    const Array inv_freqs = dspark_inv_freqs_gpu(cfg);
    const int block_start_pos = session.cursor;
    const std::vector<int> lane_lengths{block_len};
    const std::vector<const std::vector<uint8_t>*> lane_image_masks{nullptr};

    for (int s = 0; s < cfg.dspark_num_stages; ++s) {
        const std::string lp = dspark_key(prefix, "mtp." + std::to_string(s));
        const std::string ap = lp + ".attn";

        auto [attn_mix, x_attn] = hc_mixes_and_pre_norm(
            h, weights.get(lp + ".hc_attn_fn"),
            weights.get(lp + ".hc_attn_scale"),
            weights.get(lp + ".hc_attn_base"),
            pre_mix, weights.get(lp + ".attn_norm.weight"), stage_cfg, exact_lanes);

        auto [q_flat, kv_raw] = dspark_attention_project(
            weights, x_attn, ap, cfg.norm_eps, exact_lanes);
        auto q = mx::reshape(q_flat, {block_len, cfg.num_heads, cfg.head_dim});
        q = rope::apply_partial_traditional_gpu(q, inv_freqs, block_start_pos, 1, cfg.rope_head_dim, false);

        auto kv_blk = rms_norm(kv_raw,
                               weights.get(ap + ".kv_norm.weight"), cfg.norm_eps);
        kv_blk = rope::apply_partial_traditional_gpu(kv_blk, inv_freqs, block_start_pos, 1, cfg.rope_head_dim, false);
        kv_blk = quant::act_quant_bf16_gpu(kv_blk, cfg.swa_main_group_size);

        auto kv_hist = session.dspark_rings[static_cast<size_t>(s)].read_window_gpu(session.cursor);
        auto o = dspark_block_attention(q, kv_hist, kv_blk, weights.get(ap + ".attn_sink"),
                                        cfg.head_dim, causal_block_for_test);
        o = rope::apply_partial_traditional_gpu(o, inv_freqs, block_start_pos, 1, cfg.rope_head_dim, true);

        const auto stage_woa8 = (static_cast<size_t>(s) < dspark_woa8_policies.size())
            ? dspark_woa8_policies[static_cast<size_t>(s)]
            : std::nullopt;
        auto attn_out = attention_output_proj_cohort(o, weights, ap, stage_cfg, exact_lanes, stage_woa8);
        h = hc_post(attn_out, h, attn_mix.post, attn_mix.comb);

        auto [h_next, pre_next] = block_ffn_cohort(h, attn_mix.pre, lane_lengths, lane_image_masks,
                                                   weights, lp, stage_cfg, exact_lanes);
        h = std::move(h_next);
        pre_mix = std::move(pre_next);
    }

    const std::string last_p = dspark_key(prefix, "mtp." + std::to_string(cfg.dspark_num_stages - 1));
    Array hidden_before_norm = hc_pre(h, pre_mix);
    Array normed = rms_norm(hidden_before_norm, weights.get(last_p + ".norm.weight"), cfg.norm_eps);
    Array base_logits = decode_linear(weights, normed, dspark_key(prefix, "head"),
                                     exact_lanes);
    if (base_logits.dtype() != mx::float32) {
        base_logits = mx::astype(base_logits, mx::float32);
    }

    const std::string markov_embed_key = last_p + ".markov_head.embed";
    const std::string markov_head_key = last_p + ".markov_head.head";
    const bool has_markov = weights.has(markov_embed_key + ".weight") &&
                            weights.has(markov_head_key + ".weight");

    proposal.draft_tokens.reserve(static_cast<size_t>(block_len));

    const std::string conf_prefix = last_p + ".confidence_head.proj";
    const std::string conf_key = conf_prefix + ".weight";
    const bool eval_confidence = (confidence_threshold > 0.0f || always_eval_confidence)
                                 && has_markov && weights.has(conf_key);

    if (has_markov) {
        int32_t anchor_i32 = static_cast<int32_t>(anchor_token);
        Array prev_tok_gpu(&anchor_i32, {1}, mx::int32);
        std::vector<Array> step_readouts;
        step_readouts.reserve(static_cast<size_t>(block_len));
        std::vector<Array> step_q_probs;
        if (sample) {
            step_q_probs.reserve(static_cast<size_t>(block_len));
        }
        std::vector<Array> step_latents;
        if (eval_confidence) {
            step_latents.reserve(static_cast<size_t>(block_len));
        }
        const bool use_fused_markov = !sample && supports_dspark_markov_fused(
            weights, markov_embed_key, markov_head_key, cfg.vocab_size, 1);
        const auto shortlist = use_fused_markov && block_len >= 2
            ? dspark_markov_shortlist(base_logits, weights.get(markov_head_key + ".weight"))
            : std::nullopt;
        std::vector<Array> fused_prev_toks;
        if (use_fused_markov && eval_confidence) {
            fused_prev_toks.reserve(static_cast<size_t>(block_len));
        }
        for (int step = 0; step < block_len; ++step) {
            if (use_fused_markov) {
                if (eval_confidence) {
                    fused_prev_toks.push_back(prev_tok_gpu);
                }
                int32_t row_idx = step;
                auto res = dspark_markov_step_fused(
                    base_logits,
                    weights.get(markov_embed_key + ".weight"),
                    weights.get(markov_head_key + ".weight"),
                    prev_tok_gpu,
                    Array(&row_idx, {1}, mx::int32), shortlist ? &*shortlist : nullptr);
                step_readouts.push_back(std::move(res.readout));
                if (step + 1 < block_len) {
                    prev_tok_gpu = std::move(res.next_tok);
                }
                continue;
            }
            auto latent = weights.embedding(prev_tok_gpu, markov_embed_key);
            if (latent.dtype() != mx::bfloat16) {
                latent = mx::astype(latent, mx::bfloat16);
            }
            if (eval_confidence) {
                step_latents.push_back(latent);
            }
            auto bias = decode_linear(weights, latent, markov_head_key, sample ? exact_lanes : false);
            if (bias.dtype() != mx::float32) {
                bias = mx::astype(bias, mx::float32);
            }
            auto row_base = mx::slice(base_logits, {step, 0}, {step + 1, cfg.vocab_size});
            auto step_logits = mx::add(row_base, bias);
            Array readout(0u);
            if (sample) {
                sampling::Params step_params = *sample;
                step_params.abs_pos += static_cast<uint64_t>(step);
                auto draft = sampling::sample_draft_probs(
                    step_logits, step_params, {}, {}, sampling::no_extra_seen,
                    static_cast<uint32_t>(step));
                readout = std::move(draft.readout);
                step_q_probs.push_back(std::move(draft.q_probs));
            } else {
                readout = vf::verify_readout(step_logits);
            }
            step_readouts.push_back(readout);
            if (step + 1 < block_len) {
                auto ok = mx::greater(mx::slice(readout, {0, 0}, {1, 1}), Array(0u, mx::uint32));
                auto raw_next = mx::astype(mx::slice(readout, {0, 1}, {1, 2}), mx::int32);
                prev_tok_gpu = mx::reshape(mx::where(ok, raw_next, Array(0, mx::int32)), {1});
            }
        }
        Array all_readouts = (step_readouts.size() == 1)
            ? step_readouts[0]
            : mx::concatenate(std::move(step_readouts), 0);

        Array conf_logits(0.0f);
        std::vector<Array> eval_roots{all_readouts};
        if (sample) {
            for (const auto& q : step_q_probs) {
                eval_roots.push_back(q);
            }
        }
        if (eval_confidence) {
            Array markov_latents = use_fused_markov
                ? weights.embedding(
                    fused_prev_toks.size() == 1
                        ? fused_prev_toks[0]
                        : mx::concatenate(std::move(fused_prev_toks), 0),
                    markov_embed_key)
                : (step_latents.size() == 1
                    ? step_latents[0]
                    : mx::concatenate(std::move(step_latents), 0));
            if (markov_latents.dtype() != hidden_before_norm.dtype()) {
                markov_latents = mx::astype(markov_latents, hidden_before_norm.dtype());
            }
            if (weights.has(conf_prefix + ".scales")) {
                auto features = mx::concatenate({hidden_before_norm, markov_latents}, -1);
                if (features.dtype() != mx::bfloat16) {
                    features = mx::astype(features, mx::bfloat16);
                }
                conf_logits = decode_linear(weights, features, conf_prefix, exact_lanes);
                if (conf_logits.dtype() != mx::float32) {
                    conf_logits = mx::astype(conf_logits, mx::float32);
                }
                conf_logits = mx::squeeze(conf_logits, -1);
            } else {
                auto features = mx::astype(mx::concatenate({hidden_before_norm, markov_latents}, -1), mx::float32);
                const auto& conf_w = weights.get(conf_key);
                auto conf_w_f32 = conf_w.dtype() == mx::float32 ? conf_w : mx::astype(conf_w, mx::float32);
                conf_logits = mx::squeeze(mx::matmul(features, mx::transpose(conf_w_f32)), -1);
            }
            eval_roots.push_back(conf_logits);
        }
        mx::eval(std::move(eval_roots));

        const uint32_t* selected = all_readouts.data<uint32_t>();
        for (int step = 0; step < block_len; ++step) {
            if (!selected[2 * step]) {
                proposal.draft_tokens.clear();
                proposal.draft_q_probs.clear();
                return proposal;
            }
            proposal.draft_tokens.push_back(selected[2 * step + 1]);
        }
        if (sample) {
            proposal.draft_q_probs = std::move(step_q_probs);
        }

        if (eval_confidence && !proposal.draft_tokens.empty()) {
            const float* logits_ptr = conf_logits.data<float>();
            proposal.confidence_logits.resize(static_cast<size_t>(block_len));
            proposal.confidence_probs.resize(static_cast<size_t>(block_len));
            for (int step = 0; step < block_len; ++step) {
                const float logit = logits_ptr[step];
                proposal.confidence_logits[static_cast<size_t>(step)] = logit;
                proposal.confidence_probs[static_cast<size_t>(step)] = 1.0f / (1.0f + std::exp(-logit));
            }
            const size_t kept = static_cast<size_t>(
                dspark_confident_drafts(proposal.confidence_probs, confidence_threshold));
            proposal.draft_tokens.resize(kept);
            if (proposal.draft_q_probs.size() > kept) {
                proposal.draft_q_probs.erase(
                    proposal.draft_q_probs.begin() + static_cast<std::ptrdiff_t>(kept),
                    proposal.draft_q_probs.end());
            }
        }
    } else if (sample) {
        std::vector<Array> step_readouts;
        std::vector<Array> step_q_probs;
        step_readouts.reserve(static_cast<size_t>(block_len));
        step_q_probs.reserve(static_cast<size_t>(block_len));
        for (int step = 0; step < block_len; ++step) {
            sampling::Params step_params = *sample;
            step_params.abs_pos += static_cast<uint64_t>(step);
            auto row_base = mx::slice(base_logits, {step, 0}, {step + 1, cfg.vocab_size});
            auto draft = sampling::sample_draft_probs(
                row_base, step_params, {}, {}, sampling::no_extra_seen,
                static_cast<uint32_t>(step));
            step_readouts.push_back(std::move(draft.readout));
            step_q_probs.push_back(std::move(draft.q_probs));
        }
        Array all_readouts = (step_readouts.size() == 1)
            ? step_readouts[0]
            : mx::concatenate(std::move(step_readouts), 0);
        std::vector<Array> eval_roots{all_readouts};
        for (const auto& q : step_q_probs) {
            eval_roots.push_back(q);
        }
        mx::eval(std::move(eval_roots));
        const uint32_t* selected = all_readouts.data<uint32_t>();
        for (int step = 0; step < block_len; ++step) {
            if (!selected[2 * step]) {
                proposal.draft_tokens.clear();
                proposal.draft_q_probs.clear();
                return proposal;
            }
            proposal.draft_tokens.push_back(selected[2 * step + 1]);
        }
        proposal.draft_q_probs = std::move(step_q_probs);
    } else {
        auto readout = vf::verify_readout(base_logits);
        mx::eval(readout);
        const uint32_t* selected = readout.data<uint32_t>();
        for (int step = 0; step < block_len; ++step) {
            if (!selected[2 * step]) {
                proposal.draft_tokens.clear();
                return proposal;
            }
            proposal.draft_tokens.push_back(selected[2 * step + 1]);
        }
    }

    return proposal;
}

struct DsparkProposeLane {
    const Session* session = nullptr;
    uint32_t anchor_token = 0;
    int max_drafts = 0;
    const sampling::Params* sample = nullptr;
};

// Run the 3-stage DSpark drafter across a cohort of lanes in one weight pass
// without mutating any session.dspark_rings. Keeps 0-ULP parity with independent
// propose_dspark_block calls when exact_lanes is true.
inline std::vector<DsparkProposal> propose_dspark_block_batch(
    const Weights& weights,
    const std::string& prefix,
    const Config& cfg,
    std::span<const DsparkProposeLane> lanes,
    float confidence_threshold = 0.0f,
    bool exact_lanes = true,
    bool causal_block_for_test = false,
    bool always_eval_confidence = false,
    std::span<const std::optional<Woa8Policy>> dspark_woa8_policies = {}) {
    std::vector<DsparkProposal> proposals(lanes.size());
    if (!cfg.has_dspark() || lanes.empty()) {
        return proposals;
    }

    std::vector<size_t> active_indices;
    std::vector<int> lane_lengths;
    std::vector<int> offsets;
    active_indices.reserve(lanes.size());
    lane_lengths.reserve(lanes.size());
    offsets.reserve(lanes.size());

    int total_rows = 0;
    int max_block = 0;
    for (size_t i = 0; i < lanes.size(); ++i) {
        const auto& lane = lanes[i];
        if (!lane.session || !lane.session->dspark_warm() || lane.max_drafts <= 0) {
            continue;
        }
        const int block_len = std::min(cfg.dspark_block_size, lane.max_drafts);
        if (block_len <= 0) {
            continue;
        }
        active_indices.push_back(i);
        lane_lengths.push_back(block_len);
        offsets.push_back(total_rows);
        proposals[i].raw_block_size = block_len;
        total_rows += block_len;
        max_block = std::max(max_block, block_len);
    }

    if (active_indices.empty()) {
        return proposals;
    }
    if (active_indices.size() == 1) {
        const size_t idx = active_indices[0];
        const auto& lane = lanes[idx];
        proposals[idx] = propose_dspark_block(weights, prefix, cfg, *lane.session,
                                              lane.anchor_token, lane.max_drafts,
                                              confidence_threshold, exact_lanes,
                                              causal_block_for_test, always_eval_confidence,
                                              dspark_woa8_policies, lane.sample);
        return proposals;
    }

    const int p_count = static_cast<int>(active_indices.size());
    std::vector<int32_t> block_ids(static_cast<size_t>(total_rows), cfg.dspark_noise_token_id);
    for (int p = 0; p < p_count; ++p) {
        block_ids[static_cast<size_t>(offsets[static_cast<size_t>(p)])] =
            static_cast<int32_t>(lanes[active_indices[static_cast<size_t>(p)]].anchor_token);
    }
    Array tok_arr(block_ids.data(), {total_rows}, mx::int32);

    auto emb = weights.embedding(tok_arr, dspark_key(prefix, "embed"));
    if (emb.dtype() != mx::bfloat16) {
        emb = mx::astype(emb, mx::bfloat16);
    }
    Array h = mx::broadcast_to(mx::expand_dims(emb, 1), {total_rows, cfg.hc_mult, cfg.hidden_size});
    Array pre_mix = make_identity_pre_mix(total_rows, cfg.hc_mult);

    const Config stage_cfg = cfg.dspark_stage_config();
    const Array inv_freqs = dspark_inv_freqs_gpu(cfg);
    const std::vector<const std::vector<uint8_t>*> lane_image_masks(static_cast<size_t>(p_count), nullptr);

    const bool use_batched_attn = dspark_batch_attn_enabled() &&
                                  mx::default_device() == mx::Device::gpu &&
                                  mx::metal::is_available();
    std::vector<int32_t> pos_vals;
    std::vector<int32_t> row_info_vals;
    if (use_batched_attn) {
        pos_vals.reserve(static_cast<size_t>(total_rows));
        row_info_vals.reserve(static_cast<size_t>(total_rows) * 2u);
        for (int p = 0; p < p_count; ++p) {
            const int off = offsets[static_cast<size_t>(p)];
            const int len = lane_lengths[static_cast<size_t>(p)];
            const int start_pos = lanes[active_indices[static_cast<size_t>(p)]].session->cursor;
            for (int r = 0; r < len; ++r) {
                pos_vals.push_back(start_pos + r);
                row_info_vals.push_back(off + r);
                row_info_vals.push_back(start_pos + r);
            }
        }
    }
    Array positions_arr = use_batched_attn
        ? Array(pos_vals.data(), {total_rows}, mx::int32)
        : mx::zeros({0}, mx::int32);
    Array row_info_arr = use_batched_attn
        ? Array(row_info_vals.data(), {total_rows, 2}, mx::int32)
        : mx::zeros({0, 2}, mx::int32);

    for (int s = 0; s < cfg.dspark_num_stages; ++s) {
        const std::string lp = dspark_key(prefix, "mtp." + std::to_string(s));
        const std::string ap = lp + ".attn";

        auto [attn_mix, x_attn] = hc_mixes_and_pre_norm(
            h, weights.get(lp + ".hc_attn_fn"),
            weights.get(lp + ".hc_attn_scale"),
            weights.get(lp + ".hc_attn_base"),
            pre_mix, weights.get(lp + ".attn_norm.weight"), stage_cfg, exact_lanes);

        auto [q_flat, kv_raw] = dspark_attention_project(
            weights, x_attn, ap, cfg.norm_eps, exact_lanes);
        auto q_all = mx::reshape(q_flat, {total_rows, cfg.num_heads, cfg.head_dim});
        auto kv_all = rms_norm(kv_raw,
                               weights.get(ap + ".kv_norm.weight"), cfg.norm_eps);

        const Array& attn_sink = weights.get(ap + ".attn_sink");
        Array o_all(0.0f);
        if (use_batched_attn) {
            q_all = dspark_q_o_rope_spans_gpu(q_all, inv_freqs, positions_arr, cfg.rope_head_dim, false);
            kv_all = dspark_kv_rope_act_quant_spans_gpu(
                kv_all, inv_freqs, row_info_arr, cfg.rope_head_dim, cfg.swa_main_group_size);

            std::vector<Array> kv_hists;
            kv_hists.reserve(static_cast<size_t>(p_count));
            bool all_same_shape = true;
            const int first_len = lane_lengths[0];
            int first_hist = -1;
            for (int p = 0; p < p_count; ++p) {
                const Session& sess = *lanes[active_indices[static_cast<size_t>(p)]].session;
                kv_hists.push_back(sess.dspark_rings[static_cast<size_t>(s)].read_window_gpu(sess.cursor));
                const int hlen = kv_hists.back().shape(0);
                if (p == 0) {
                    first_hist = hlen;
                } else if (lane_lengths[static_cast<size_t>(p)] != first_len || hlen != first_hist) {
                    all_same_shape = false;
                }
            }

            if (all_same_shape) {
                auto q_4d = mx::reshape(q_all, {p_count, first_len, cfg.num_heads, cfg.head_dim});
                auto kv_3d = mx::reshape(kv_all, {p_count, first_len, cfg.head_dim});
                auto o_4d = dspark_block_attention_batch_gpu(
                    q_4d, kv_hists, kv_3d, attn_sink, cfg.head_dim, causal_block_for_test);
                o_all = mx::reshape(o_4d, {total_rows, cfg.num_heads, cfg.head_dim});
            } else {
                std::vector<Array> o_parts(static_cast<size_t>(p_count), Array(0.0f));
                std::vector<bool> done(static_cast<size_t>(p_count), false);
                for (int p = 0; p < p_count; ++p) {
                    if (done[static_cast<size_t>(p)]) continue;
                    const int len_p = lane_lengths[static_cast<size_t>(p)];
                    const int hist_p = kv_hists[static_cast<size_t>(p)].shape(0);
                    std::vector<int> grp{p};
                    done[static_cast<size_t>(p)] = true;
                    for (int q = p + 1; q < p_count; ++q) {
                        if (!done[static_cast<size_t>(q)] &&
                            lane_lengths[static_cast<size_t>(q)] == len_p &&
                            kv_hists[static_cast<size_t>(q)].shape(0) == hist_p) {
                            grp.push_back(q);
                            done[static_cast<size_t>(q)] = true;
                        }
                    }
                    if (grp.size() == 1) {
                        const int off = offsets[static_cast<size_t>(p)];
                        auto q_p = mx::slice(q_all, {off, 0, 0}, {off + len_p, cfg.num_heads, cfg.head_dim});
                        auto kv_p = mx::slice(kv_all, {off, 0}, {off + len_p, cfg.head_dim});
                        o_parts[static_cast<size_t>(p)] = dspark_block_attention(
                            q_p, kv_hists[static_cast<size_t>(p)], kv_p, attn_sink,
                            cfg.head_dim, causal_block_for_test);
                    } else {
                        std::vector<Array> q_slices;
                        std::vector<Array> kv_slices;
                        std::vector<Array> hist_grp;
                        q_slices.reserve(grp.size());
                        kv_slices.reserve(grp.size());
                        hist_grp.reserve(grp.size());
                        for (int idx : grp) {
                            const int off = offsets[static_cast<size_t>(idx)];
                            q_slices.push_back(
                                mx::slice(q_all, {off, 0, 0}, {off + len_p, cfg.num_heads, cfg.head_dim}));
                            kv_slices.push_back(
                                mx::slice(kv_all, {off, 0}, {off + len_p, cfg.head_dim}));
                            hist_grp.push_back(kv_hists[static_cast<size_t>(idx)]);
                        }
                        auto o_grp = dspark_block_attention_batch_gpu(
                            mx::stack(std::move(q_slices), 0), hist_grp,
                            mx::stack(std::move(kv_slices), 0), attn_sink,
                            cfg.head_dim, causal_block_for_test);
                        for (size_t gi = 0; gi < grp.size(); ++gi) {
                            const int gi_i = static_cast<int>(gi);
                            o_parts[static_cast<size_t>(grp[gi])] = mx::squeeze(
                                mx::slice(o_grp, {gi_i, 0, 0, 0},
                                          {gi_i + 1, len_p, cfg.num_heads, cfg.head_dim}), 0);
                        }
                    }
                }
                o_all = mx::concatenate(std::move(o_parts), 0);
            }
            o_all = dspark_q_o_rope_spans_gpu(o_all, inv_freqs, positions_arr, cfg.rope_head_dim, true);
        } else {
            std::vector<Array> o_parts;
            o_parts.reserve(static_cast<size_t>(p_count));
            for (int p = 0; p < p_count; ++p) {
                const int off = offsets[static_cast<size_t>(p)];
                const int len = lane_lengths[static_cast<size_t>(p)];
                const Session& sess = *lanes[active_indices[static_cast<size_t>(p)]].session;
                const int start_pos = sess.cursor;

                auto q_p = mx::slice(q_all, {off, 0, 0}, {off + len, cfg.num_heads, cfg.head_dim});
                q_p = rope::apply_partial_traditional_gpu(q_p, inv_freqs, start_pos, 1, cfg.rope_head_dim, false);

                auto kv_p = mx::slice(kv_all, {off, 0}, {off + len, cfg.head_dim});
                kv_p = rope::apply_partial_traditional_gpu(kv_p, inv_freqs, start_pos, 1, cfg.rope_head_dim, false);
                kv_p = quant::act_quant_bf16_gpu(kv_p, cfg.swa_main_group_size);

                auto kv_hist = sess.dspark_rings[static_cast<size_t>(s)].read_window_gpu(start_pos);
                auto o_p = dspark_block_attention(q_p, kv_hist, kv_p, attn_sink,
                                                  cfg.head_dim, causal_block_for_test);
                o_p = rope::apply_partial_traditional_gpu(o_p, inv_freqs, start_pos, 1, cfg.rope_head_dim, true);
                o_parts.push_back(std::move(o_p));
            }
            o_all = mx::concatenate(std::move(o_parts), 0);
        }

        const auto stage_woa8 = (static_cast<size_t>(s) < dspark_woa8_policies.size())
            ? dspark_woa8_policies[static_cast<size_t>(s)]
            : std::nullopt;
        auto attn_out = attention_output_proj_cohort(o_all, weights, ap, stage_cfg, exact_lanes, stage_woa8);
        h = hc_post(attn_out, h, attn_mix.post, attn_mix.comb);

        auto [h_next, pre_next] = block_ffn_cohort(h, attn_mix.pre, lane_lengths, lane_image_masks,
                                                   weights, lp, stage_cfg, exact_lanes);
        h = std::move(h_next);
        pre_mix = std::move(pre_next);
    }

    const std::string last_p = dspark_key(prefix, "mtp." + std::to_string(cfg.dspark_num_stages - 1));
    Array hidden_before_norm = hc_pre(h, pre_mix);
    Array normed = rms_norm(hidden_before_norm, weights.get(last_p + ".norm.weight"), cfg.norm_eps);
    Array base_logits = decode_linear(weights, normed, dspark_key(prefix, "head"),
                                     exact_lanes);
    if (base_logits.dtype() != mx::float32) {
        base_logits = mx::astype(base_logits, mx::float32);
    }

    const std::string markov_embed_key = last_p + ".markov_head.embed";
    const std::string markov_head_key = last_p + ".markov_head.head";
    const bool has_markov = weights.has(markov_embed_key + ".weight") &&
                            weights.has(markov_head_key + ".weight");
    const std::string conf_prefix = last_p + ".confidence_head.proj";
    const std::string conf_key = conf_prefix + ".weight";
    const bool eval_confidence = (confidence_threshold > 0.0f || always_eval_confidence)
                                 && has_markov && weights.has(conf_key);

    const bool any_sampled = std::any_of(active_indices.begin(), active_indices.end(),
                                         [&](size_t idx) { return lanes[idx].sample != nullptr; });

    if (has_markov) {
        std::vector<int32_t> prev_init(static_cast<size_t>(p_count));
        for (int p = 0; p < p_count; ++p) {
            prev_init[static_cast<size_t>(p)] =
                static_cast<int32_t>(lanes[active_indices[static_cast<size_t>(p)]].anchor_token);
        }
        Array prev_tok_gpu(prev_init.data(), {p_count}, mx::int32);
        std::vector<Array> step_readouts;
        step_readouts.reserve(static_cast<size_t>(max_block));
        std::vector<std::vector<Array>> lane_q_probs(static_cast<size_t>(p_count));
        if (any_sampled) {
            for (int p = 0; p < p_count; ++p) {
                if (lanes[active_indices[static_cast<size_t>(p)]].sample != nullptr) {
                    lane_q_probs[static_cast<size_t>(p)].reserve(
                        static_cast<size_t>(lane_lengths[static_cast<size_t>(p)]));
                }
            }
        }
        std::vector<Array> step_latents;
        if (eval_confidence) {
            step_latents.reserve(static_cast<size_t>(max_block));
        }

        const bool use_fused_markov = !any_sampled && exact_lanes && supports_dspark_markov_fused(
            weights, markov_embed_key, markov_head_key, cfg.vocab_size, p_count);
        const auto shortlist = use_fused_markov && max_block >= 2 && p_count <= 4
            ? dspark_markov_shortlist(base_logits, weights.get(markov_head_key + ".weight"))
            : std::nullopt;
        std::vector<Array> fused_prev_toks;
        if (use_fused_markov && eval_confidence) {
            fused_prev_toks.reserve(static_cast<size_t>(max_block));
        }
        for (int step = 0; step < max_block; ++step) {
            std::vector<int32_t> row_idxs(static_cast<size_t>(p_count));
            for (int p = 0; p < p_count; ++p) {
                const int len = lane_lengths[static_cast<size_t>(p)];
                row_idxs[static_cast<size_t>(p)] =
                    offsets[static_cast<size_t>(p)] + std::min(step, len - 1);
            }
            if (use_fused_markov) {
                if (eval_confidence) {
                    fused_prev_toks.push_back(prev_tok_gpu);
                }
                auto res = dspark_markov_step_fused(
                    base_logits,
                    weights.get(markov_embed_key + ".weight"),
                    weights.get(markov_head_key + ".weight"),
                    prev_tok_gpu,
                    Array(row_idxs.data(), {p_count}, mx::int32),
                    shortlist ? &*shortlist : nullptr);
                step_readouts.push_back(std::move(res.readout));
                if (step + 1 < max_block) {
                    prev_tok_gpu = std::move(res.next_tok);
                }
                continue;
            }
            auto latent = weights.embedding(prev_tok_gpu, markov_embed_key);
            if (latent.dtype() != mx::bfloat16) {
                latent = mx::astype(latent, mx::bfloat16);
            }
            if (eval_confidence) {
                step_latents.push_back(latent);
            }
            auto bias = decode_linear(weights, latent, markov_head_key, exact_lanes);
            if (bias.dtype() != mx::float32) {
                bias = mx::astype(bias, mx::float32);
            }
            auto row_base = mx::take(base_logits, Array(row_idxs.data(), {p_count}, mx::int32), 0);
            auto step_logits = mx::add(row_base, bias);
            Array readout(0u);
            if (any_sampled) {
                std::vector<Array> lane_readouts;
                lane_readouts.reserve(static_cast<size_t>(p_count));
                for (int p = 0; p < p_count; ++p) {
                    auto row_p = mx::slice(step_logits, {p, 0}, {p + 1, cfg.vocab_size});
                    const auto* lane_sample = lanes[active_indices[static_cast<size_t>(p)]].sample;
                    if (lane_sample != nullptr && step < lane_lengths[static_cast<size_t>(p)]) {
                        sampling::Params step_params = *lane_sample;
                        step_params.abs_pos += static_cast<uint64_t>(step);
                        auto draft = sampling::sample_draft_probs(
                            row_p, step_params, {}, {}, sampling::no_extra_seen,
                            static_cast<uint32_t>(step));
                        lane_readouts.push_back(std::move(draft.readout));
                        lane_q_probs[static_cast<size_t>(p)].push_back(std::move(draft.q_probs));
                    } else {
                        lane_readouts.push_back(vf::verify_readout(row_p));
                    }
                }
                readout = (lane_readouts.size() == 1)
                    ? std::move(lane_readouts[0])
                    : mx::concatenate(std::move(lane_readouts), 0);
            } else {
                readout = vf::verify_readout(step_logits);
            }
            step_readouts.push_back(readout);
            if (step + 1 < max_block) {
                auto ok = mx::greater(mx::slice(readout, {0, 0}, {p_count, 1}), Array(0u, mx::uint32));
                auto raw_next = mx::astype(mx::slice(readout, {0, 1}, {p_count, 2}), mx::int32);
                prev_tok_gpu = mx::reshape(mx::where(ok, raw_next, Array(0, mx::int32)), {p_count});
            }
        }
        Array all_readouts = (step_readouts.size() == 1)
            ? step_readouts[0]
            : mx::concatenate(std::move(step_readouts), 0);

        Array conf_logits(0.0f);
        std::vector<Array> eval_roots{all_readouts};
        if (any_sampled) {
            for (const auto& qs : lane_q_probs) {
                for (const auto& q : qs) {
                    eval_roots.push_back(q);
                }
            }
        }
        if (eval_confidence) {
            Array stacked_latents = use_fused_markov
                ? weights.embedding(
                    fused_prev_toks.size() == 1
                        ? fused_prev_toks[0]
                        : mx::concatenate(std::move(fused_prev_toks), 0),
                    markov_embed_key)
                : (step_latents.size() == 1
                    ? step_latents[0]
                    : mx::concatenate(std::move(step_latents), 0));
            std::vector<int32_t> gather_idxs;
            gather_idxs.reserve(static_cast<size_t>(total_rows));
            for (int p = 0; p < p_count; ++p) {
                const int len = lane_lengths[static_cast<size_t>(p)];
                for (int step = 0; step < len; ++step) {
                    gather_idxs.push_back(step * p_count + p);
                }
            }
            Array markov_latents = mx::take(
                stacked_latents, Array(gather_idxs.data(), {total_rows}, mx::int32), 0);
            if (markov_latents.dtype() != hidden_before_norm.dtype()) {
                markov_latents = mx::astype(markov_latents, hidden_before_norm.dtype());
            }
            if (weights.has(conf_prefix + ".scales")) {
                auto features = mx::concatenate({hidden_before_norm, markov_latents}, -1);
                if (features.dtype() != mx::bfloat16) {
                    features = mx::astype(features, mx::bfloat16);
                }
                conf_logits = decode_linear(weights, features, conf_prefix, exact_lanes);
                if (conf_logits.dtype() != mx::float32) {
                    conf_logits = mx::astype(conf_logits, mx::float32);
                }
                conf_logits = mx::squeeze(conf_logits, -1);
            } else {
                auto features = mx::astype(mx::concatenate({hidden_before_norm, markov_latents}, -1), mx::float32);
                const auto& conf_w = weights.get(conf_key);
                auto conf_w_f32 = conf_w.dtype() == mx::float32 ? conf_w : mx::astype(conf_w, mx::float32);
                conf_logits = mx::squeeze(mx::matmul(features, mx::transpose(conf_w_f32)), -1);
            }
            eval_roots.push_back(conf_logits);
        }
        mx::eval(std::move(eval_roots));

        const uint32_t* selected = all_readouts.data<uint32_t>();
        const float* logits_ptr = eval_confidence ? conf_logits.data<float>() : nullptr;
        for (int p = 0; p < p_count; ++p) {
            const size_t lane_idx = active_indices[static_cast<size_t>(p)];
            auto& proposal = proposals[lane_idx];
            const int len = lane_lengths[static_cast<size_t>(p)];
            const int off = offsets[static_cast<size_t>(p)];
            proposal.draft_tokens.reserve(static_cast<size_t>(len));
            bool ok_lane = true;
            for (int step = 0; step < len; ++step) {
                const int idx = step * p_count + p;
                if (!selected[2 * idx]) {
                    proposal.draft_tokens.clear();
                    proposal.draft_q_probs.clear();
                    ok_lane = false;
                    break;
                }
                proposal.draft_tokens.push_back(selected[2 * idx + 1]);
            }
            if (ok_lane && lanes[lane_idx].sample != nullptr) {
                proposal.draft_q_probs = std::move(lane_q_probs[static_cast<size_t>(p)]);
            }
            if (ok_lane && eval_confidence && !proposal.draft_tokens.empty()) {
                proposal.confidence_logits.resize(static_cast<size_t>(len));
                proposal.confidence_probs.resize(static_cast<size_t>(len));
                for (int step = 0; step < len; ++step) {
                    const float logit = logits_ptr[off + step];
                    proposal.confidence_logits[static_cast<size_t>(step)] = logit;
                    proposal.confidence_probs[static_cast<size_t>(step)] = 1.0f / (1.0f + std::exp(-logit));
                }
                const size_t kept = static_cast<size_t>(
                    dspark_confident_drafts(proposal.confidence_probs, confidence_threshold));
                proposal.draft_tokens.resize(kept);
                if (proposal.draft_q_probs.size() > kept) {
                    proposal.draft_q_probs.erase(
                        proposal.draft_q_probs.begin() + static_cast<std::ptrdiff_t>(kept),
                        proposal.draft_q_probs.end());
                }
            }
        }
    } else if (any_sampled) {
        std::vector<Array> row_readouts;
        row_readouts.reserve(static_cast<size_t>(total_rows));
        std::vector<std::vector<Array>> lane_q_probs(static_cast<size_t>(p_count));
        for (int p = 0; p < p_count; ++p) {
            const size_t lane_idx = active_indices[static_cast<size_t>(p)];
            const int len = lane_lengths[static_cast<size_t>(p)];
            const int off = offsets[static_cast<size_t>(p)];
            const auto* lane_sample = lanes[lane_idx].sample;
            if (lane_sample != nullptr) {
                lane_q_probs[static_cast<size_t>(p)].reserve(static_cast<size_t>(len));
            }
            for (int step = 0; step < len; ++step) {
                auto row_base = mx::slice(base_logits, {off + step, 0}, {off + step + 1, cfg.vocab_size});
                if (lane_sample != nullptr) {
                    sampling::Params step_params = *lane_sample;
                    step_params.abs_pos += static_cast<uint64_t>(step);
                    auto draft = sampling::sample_draft_probs(
                        row_base, step_params, {}, {}, sampling::no_extra_seen,
                        static_cast<uint32_t>(step));
                    row_readouts.push_back(std::move(draft.readout));
                    lane_q_probs[static_cast<size_t>(p)].push_back(std::move(draft.q_probs));
                } else {
                    row_readouts.push_back(vf::verify_readout(row_base));
                }
            }
        }
        Array all_readouts = (row_readouts.size() == 1)
            ? row_readouts[0]
            : mx::concatenate(std::move(row_readouts), 0);
        std::vector<Array> eval_roots{all_readouts};
        for (const auto& qs : lane_q_probs) {
            for (const auto& q : qs) {
                eval_roots.push_back(q);
            }
        }
        mx::eval(std::move(eval_roots));
        const uint32_t* selected = all_readouts.data<uint32_t>();
        for (int p = 0; p < p_count; ++p) {
            const size_t lane_idx = active_indices[static_cast<size_t>(p)];
            auto& proposal = proposals[lane_idx];
            const int len = lane_lengths[static_cast<size_t>(p)];
            const int off = offsets[static_cast<size_t>(p)];
            proposal.draft_tokens.reserve(static_cast<size_t>(len));
            bool ok_lane = true;
            for (int step = 0; step < len; ++step) {
                const int idx = off + step;
                if (!selected[2 * idx]) {
                    proposal.draft_tokens.clear();
                    proposal.draft_q_probs.clear();
                    ok_lane = false;
                    break;
                }
                proposal.draft_tokens.push_back(selected[2 * idx + 1]);
            }
            if (ok_lane && lanes[lane_idx].sample != nullptr) {
                proposal.draft_q_probs = std::move(lane_q_probs[static_cast<size_t>(p)]);
            }
        }
    } else {
        auto readout = vf::verify_readout(base_logits);
        mx::eval(readout);
        const uint32_t* selected = readout.data<uint32_t>();
        for (int p = 0; p < p_count; ++p) {
            auto& proposal = proposals[active_indices[static_cast<size_t>(p)]];
            const int len = lane_lengths[static_cast<size_t>(p)];
            const int off = offsets[static_cast<size_t>(p)];
            proposal.draft_tokens.reserve(static_cast<size_t>(len));
            for (int step = 0; step < len; ++step) {
                const int idx = off + step;
                if (!selected[2 * idx]) {
                    proposal.draft_tokens.clear();
                    break;
                }
                proposal.draft_tokens.push_back(selected[2 * idx + 1]);
            }
        }
    }

    return proposals;
}

}  // namespace vf::dsv41
