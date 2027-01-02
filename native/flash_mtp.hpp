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

#include "stream_sync.hpp"
#include "attention.hpp"
#include "flash_batch_qk_prep.hpp"
#include "flash_batch_qsa.hpp"
#include "flash_decode_moe.hpp"
#include "glm_kda_prefill.hpp"

#include <mlx/backend/metal/utils.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <limits>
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

// Optional quantized draft-only lm_head copy for lossless greedy MTP.
struct DraftHead {
    Array weight = Array(0.0f);
    Array scales = Array(0.0f);
    Array biases = Array(0.0f);
    int group_size = 64;
    int bits = 0;
    int vocab = 0;
    uint64_t bytes = 0;
};

inline constexpr int shortlist_vocab = 248320;
inline constexpr int shortlist_a = 98304;
inline constexpr int shortlist_b = 148480;
inline constexpr int shortlist_tail = 248000;
inline constexpr int first_special = 248044;

enum class DraftTier : uint8_t { a, b, full };

class DraftShortlist {
public:
    DraftTier tier() const { return tier_; }

    void prefill(std::span<const uint32_t> tokens, int32_t first) {
        for (uint32_t token : new_tokens(tokens, first)) {
            if (token < first_special) note_tail(required(token));
        }
        tier_ = recent_b_ < recent_ ? DraftTier::full
              : recent_a_ < recent_ ? DraftTier::b : DraftTier::a;
        run_a_ = run_b_ = 0;
    }

    void commit(std::span<const uint32_t> tokens, int32_t first) {
        for (uint32_t token : new_tokens(tokens, first)) {
            if (token >= first_special) continue;
            const auto need = required(token);
            note_tail(need);
            run_a_ = streak(run_a_, need == DraftTier::a, demote_after);
            run_b_ = streak(run_b_, need != DraftTier::full, demote_after);
            if (need > tier_) tier_ = need;
            if (run_a_ == demote_after) tier_ = DraftTier::a;
            else if (tier_ == DraftTier::full && run_b_ == demote_after) tier_ = DraftTier::b;
        }
    }

private:
    static constexpr int prompt_tail = 64;
    static constexpr int demote_after = 24;

    static DraftTier required(uint32_t token) {
        return token < shortlist_a || token >= shortlist_tail ? DraftTier::a
             : token < shortlist_b ? DraftTier::b : DraftTier::full;
    }

    static uint8_t streak(int previous, bool keep, int cap) {
        return keep ? static_cast<uint8_t>(std::min(previous + 1, cap)) : 0;
    }

    void note_tail(DraftTier need) {
        recent_ = streak(recent_, true, prompt_tail);
        recent_a_ = streak(recent_a_, need == DraftTier::a, prompt_tail);
        recent_b_ = streak(recent_b_, need != DraftTier::full, prompt_tail);
    }

    std::span<const uint32_t> new_tokens(std::span<const uint32_t> tokens, int32_t first) {
        // A target token can be returned by verify before a later plain step consumes it.
        const size_t skip = static_cast<size_t>(std::max<int64_t>(next_ - first, 0));
        next_ = std::max(next_, int64_t(first) + static_cast<int64_t>(tokens.size()));
        return tokens.subspan(std::min(skip, tokens.size()));
    }

    int64_t next_ = 0;
    DraftTier tier_ = DraftTier::full;
    uint8_t recent_ = 0, recent_a_ = 0, recent_b_ = 0;
    uint8_t run_a_ = 0, run_b_ = 0;
};

// Tensor names of the head, resolved once from the loaded checkpoint.
struct Layout {
    std::string root;   // e.g. "mtp"
    std::string layer;  // root + ".layers.0"
    std::string mixer;  // root + ".hyper_connection_mixer"
    int top_k = 10;     // `mtp_num_experts_per_tok`, else the trunk's top-k.
    std::optional<DraftHead> draft_head = std::nullopt;
    bool shortlist = false;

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
inline thread_local uint64_t draft_head_calls = 0;

// Set VESPERFORGE_MTP_DRAFT_HEAD_BITS=0 to disable the 3-bit draft head or =3 to force it.
// When unset, single-stream checkpoints on non-Ultra GPUs with >4-bit lm_head enable the 3-bit draft head under host headroom.
inline std::optional<int> draft_head_bits_from_env() {
    const char* raw = std::getenv("VESPERFORGE_MTP_DRAFT_HEAD_BITS");
    if (!raw || !*raw) {
        return std::nullopt;
    }
    const std::string_view sv(raw);
    int val = 0;
    const auto [next, err] = std::from_chars(sv.data(), sv.data() + sv.size(), val);
    if (err != std::errc{} || next != sv.data() + sv.size()) {
        throw std::invalid_argument(
            std::string("invalid integer for VESPERFORGE_MTP_DRAFT_HEAD_BITS: ") + raw);
    }
    if (val != 0 && val != 2 && val != 3 && val != 4 && val != 6 && val != 8) {
        throw std::invalid_argument("VESPERFORGE_MTP_DRAFT_HEAD_BITS must be 0, 2, 3, 4, 6 or 8");
    }
    return val;
}

inline std::optional<DraftHead> build_draft_head(const Weights& weights, const std::string& head_name,
                                                 bool allow_default, int expected_hidden = 0) {
    const auto bits_opt = draft_head_bits_from_env();
    if (bits_opt && *bits_opt == 0) {
        return std::nullopt;
    }
    if (weights.is_iq4_nl(head_name)) {
        return std::nullopt;
    }
    const auto* packed_head = weights.packed_projection(head_name);
    const auto* full_w = packed_head ? nullptr : &weights.get(head_name + ".weight");
    if (full_w && (full_w->ndim() != 2 || full_w->shape(0) <= 0 || full_w->shape(1) <= 0)) {
        throw std::runtime_error("invalid lm_head weight shape for MTP draft head");
    }
    const int vocab = packed_head ? packed_head->n : full_w->shape(0);
    const bool has_scales = full_w && weights.has(head_name + ".scales");
    const auto dtype = packed_head ? mx::bfloat16 : full_w->dtype();
    if (!has_scales && dtype != mx::bfloat16 && dtype != mx::float16 && dtype != mx::float32) {
        return std::nullopt;
    }
    const int hidden_dim = packed_head ? packed_head->k : has_scales
        ? weights.get(head_name + ".scales").shape(1) * weights.quant(head_name).group_size
        : full_w->shape(1);
    if (expected_hidden > 0 && hidden_dim != expected_hidden) {
        return std::nullopt;
    }
    constexpr int group_size = 64;
    const int bits = bits_opt.value_or(3);
    const bool aligned = hidden_dim % group_size == 0 && (hidden_dim * bits) % 32 == 0;
    if (!bits_opt) {
        const int source_bits = has_scales ? weights.quant(head_name).bits
                                           : static_cast<int>(dtype.size() * 8);
        if (!allow_default || source_bits <= 4 || !aligned) {
            return std::nullopt;
        }
    } else if (!aligned) {
        throw std::invalid_argument("lm_head width does not align with 64-group draft quantization");
    }

    const int chunk_rows = packed_head ? std::min(vocab, dsv41::packed_head::kPackTileRows) : 16384;
    std::vector<Array> w_chunks;
    std::vector<Array> s_chunks;
    std::vector<Array> b_chunks;
    const auto slice_rows = [](const Array& a, int r0, int r1) {
        return mx::slice(a, {r0, 0}, {r1, a.shape(1)});
    };

    for (int r0 = 0; r0 < vocab; r0 += chunk_rows) {
        const int r1 = std::min(vocab, r0 + chunk_rows);
        Array dense(0.0f);
        if (packed_head) {
            dense = dsv41::packed_head::unpack_rows(*packed_head, r0, r1);
        } else if (!has_scales) {
            dense = slice_rows(*full_w, r0, r1);
            if (dense.dtype() != mx::bfloat16) {
                dense = mx::astype(std::move(dense), mx::bfloat16);
            }
        } else {
            const auto q = weights.quant(head_name);
            const auto& s = weights.get(head_name + ".scales");
            if (weights.affine(head_name)) {
                const auto& b = weights.get(head_name + ".biases");
                dense = mx::dequantize(slice_rows(*full_w, r0, r1), slice_rows(s, r0, r1),
                                       slice_rows(b, r0, r1), q.group_size, q.bits);
            } else {
                dense = mx::dequantize(slice_rows(*full_w, r0, r1), slice_rows(s, r0, r1),
                                       std::nullopt, q.group_size, q.bits,
                                       mode_name(weights.mode(head_name)),
                                       weights.global_scale(head_name), mx::bfloat16);
            }
            if (dense.dtype() != mx::bfloat16) {
                dense = mx::astype(std::move(dense), mx::bfloat16);
            }
        }
        auto packed = mx::quantize(dense, group_size, bits);
        mx::eval(packed);
        w_chunks.push_back(std::move(packed[0]));
        s_chunks.push_back(std::move(packed[1]));
        b_chunks.push_back(std::move(packed[2]));
    }

    Array weight = w_chunks.size() == 1 ? std::move(w_chunks[0]) : mx::concatenate(std::move(w_chunks), 0);
    Array scales = s_chunks.size() == 1 ? std::move(s_chunks[0]) : mx::concatenate(std::move(s_chunks), 0);
    Array biases = b_chunks.size() == 1 ? std::move(b_chunks[0]) : mx::concatenate(std::move(b_chunks), 0);
    mx::eval(weight, scales, biases);
    mx::synchronize();
    mx::clear_cache();
    const uint64_t bytes = static_cast<uint64_t>(weight.nbytes() + scales.nbytes() + biases.nbytes());
    return DraftHead{
        std::move(weight),
        std::move(scales),
        std::move(biases),
        group_size,
        bits,
        vocab,
        bytes,
    };
}

inline Array project_draft_head(const DraftHead& head, const Array& x, bool exact_lanes,
                                bool pair_exact_four = true) {
    if (!exact_lanes) {
        return mx::quantized_matmul(x, head.weight, head.scales, head.biases, true,
                                    head.group_size, head.bits);
    }
    if (row_exact_qmv::enabled()) {
        if (auto shared = row_exact_qmv::project(x, head.weight, head.scales, head.biases,
                                                 head.group_size, head.bits, pair_exact_four)) {
            return *shared;
        }
    }
    auto lanes = mx::quantized_matmul(mx::expand_dims(x, 1), mx::expand_dims(head.weight, 0),
                                      mx::expand_dims(head.scales, 0), mx::expand_dims(head.biases, 0),
                                      true, head.group_size, head.bits);
    return mx::squeeze(lanes, 1);
}

inline bool full_vocab_draft() {
    // Set VESPERFORGE_MTP_FULL_VOCAB=1 to compare with the stock draft readout.
    const auto* setting = std::getenv("VESPERFORGE_MTP_FULL_VOCAB");
    return setting && std::string_view(setting) == "1";
}

inline bool shortlist_weights(const Weights& weights, const std::string& name) {
    if (weights.is_iq4_nl(name) || !weights.affine(name) ||
        !weights.has(name + ".scales") || !weights.has(name + ".biases")) {
        return false;
    }
    const auto& w = weights.get(name + ".weight");
    const auto& scales = weights.get(name + ".scales");
    const auto& biases = weights.get(name + ".biases");
    return w.ndim() == 2 && w.shape(0) == shortlist_vocab && w.dtype() == mx::uint32 &&
           scales.ndim() == 2 && scales.shape(0) == shortlist_vocab &&
           scales.shape() == biases.shape() && scales.dtype() == biases.dtype() &&
           w.flags().row_contiguous && scales.flags().row_contiguous && biases.flags().row_contiguous;
}

inline AffineProjection shortlist_head(const Weights& weights, const std::string& name) {
    return {weights.get(name + ".weight"), weights.get(name + ".scales"),
            weights.get(name + ".biases"), weights.quant(name)};
}

inline Array shortlist_logits(const Array& x, const AffineProjection& head, int first, int last,
                              const Weights* weights = nullptr, bool exact_lanes = false) {
    const auto slice = [first, last](const Array& tensor) {
        return mx::slice(tensor, {first, 0}, {last, tensor.shape(1)});
    };
    auto w = slice(head.weight);
    auto s = slice(head.scales);
    auto b = slice(head.biases);
    if (weights) {
        const auto& context = precision::current();
        if (context.phase == precision::Phase::decode &&
            context.has(precision::c_verify_nax_qmv) && nax_verify_qmv::supported_group(head.params.group_size) &&
            weights->ensure_nax_verify_qmv_ready() &&
            weights->nax_finite_affine_scales.contains(head.scales.id())) {
            if (auto output = nax_verify_qmv::project(x, w, s, b, head.params.group_size,
                                                      head.params.bits, true)) {
                return *output;
            }
        }
    }
    if (!exact_lanes) {
        return mx::quantized_matmul(x, w, s, b, true, head.params.group_size, head.params.bits);
    }
    if (row_exact_qmv::enabled()) {
        const bool pair_exact = !weights || weights->pair_exact_four;
        if (auto shared = row_exact_qmv::project(x, w, s, b, head.params.group_size,
                                                 head.params.bits, pair_exact)) {
            return *shared;
        }
    }
    auto lanes = mx::quantized_matmul(mx::expand_dims(x, 1), mx::expand_dims(w, 0),
                                      mx::expand_dims(s, 0), mx::expand_dims(b, 0), true,
                                      head.params.group_size, head.params.bits);
    return mx::squeeze(lanes, 1);
}

inline std::atomic<uint64_t>& shortlist_argmax_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t shortlist_argmax_dispatch_count() {
    return shortlist_argmax_dispatch_counter().load(std::memory_order_relaxed);
}

// Set VESPERFORGE_MTP_FUSED_SHORTLIST_ARGMAX=0 to select the stock shortlist argmax path.
inline bool shortlist_argmax_fused_enabled() {
    if (mx::default_device() != mx::Device::gpu) {
        return false;
    }
    const auto* value = std::getenv("VESPERFORGE_MTP_FUSED_SHORTLIST_ARGMAX");
    return !value || std::string_view(value) != "0";
}

inline Array shortlist_argmax_rows_stock(const Array& prefix, const Array& tail,
                                         uint32_t tail_offset) {
    const auto a = mx::argmax(prefix, 1, true);
    const auto b = mx::argmax(tail, 1, true);
    const auto a_max = mx::take_along_axis(prefix, a, 1);
    const auto b_max = mx::take_along_axis(tail, b, 1);
    // All prefix IDs precede the retained tail IDs, including on equal scores.
    return mx::squeeze(mx::where(mx::greater(b_max, a_max),
                                 mx::add(b, Array(tail_offset)), a),
                       1);
}

inline Array shortlist_argmax_rows_with_offset(const Array& prefix, const Array& tail,
                                               uint32_t tail_offset) {
    const bool dtype_ok = prefix.dtype() == tail.dtype() &&
        (prefix.dtype() == mx::bfloat16 || prefix.dtype() == mx::float16 ||
         prefix.dtype() == mx::float32);
    if (shortlist_argmax_fused_enabled() && dtype_ok &&
        prefix.ndim() == 2 && tail.ndim() == 2 &&
        prefix.shape(0) == tail.shape(0) && prefix.shape(0) >= 1 &&
        prefix.shape(1) >= 8 && tail.shape(1) >= 8) {
        const uint64_t rows = static_cast<uint64_t>(prefix.shape(0));
        const uint64_t pref_v = static_cast<uint64_t>(prefix.shape(1));
        const uint64_t tail_v = static_cast<uint64_t>(tail.shape(1));
        const uint64_t tiles = (pref_v + 2047u) / 2048u;
        constexpr uint64_t max_i32 = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
        constexpr uint64_t max_u32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
        if (pref_v <= max_i32 && tail_v <= max_i32 &&
            static_cast<uint64_t>(tail_offset) + tail_v <= max_u32 &&
            tiles * 256u <= max_i32 && rows * 256u <= max_i32) {
            static const auto pass1 = vf::metal_kernel(
                "vf_mtp_shortlist_argmax_p1", {"prefix", "dims"}, {"part_val", "part_idx"},
                R"metal(
                #pragma clang fp reassociate(off) contract(off)
                const uint tile = threadgroup_position_in_grid.x;
                const uint row = threadgroup_position_in_grid.y;
                const uint tid = thread_index_in_threadgroup;
                const uint lane = thread_index_in_simdgroup;
                const uint sg = simdgroup_index_in_threadgroup;
                const uint V = dims[0];
                const uint tiles = dims[1];
                const uint start = tile * 2048u;
                const uint end = metal::min(start + 2048u, V);
                const size_t base = size_t(row) * size_t(V);
                float best = -INFINITY;
                uint id = 0xffffffffu;
                uint nan_id = 0xffffffffu;
                bool has_val = false;
                for (uint i = start + tid; i < end; i += 256u) {
                    const float v = float(prefix[base + size_t(i)]);
                    if (metal::isnan(v)) {
                        nan_id = metal::min(nan_id, i);
                        continue;
                    }
                    if (!has_val || v > best || (v == best && i < id)) {
                        best = v;
                        id = i;
                        has_val = true;
                    }
                }
                const float smax = simd_max(best);
                const uint sid = simd_min((has_val && best == smax) ? id : 0xffffffffu);
                const uint snan = simd_min(nan_id);
                threadgroup float tm[8];
                threadgroup uint ti[8];
                threadgroup uint tn[8];
                if (lane == 0u) {
                    tm[sg] = smax;
                    ti[sg] = sid;
                    tn[sg] = snan;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    const float bv = lane < 8u ? tm[lane] : -INFINITY;
                    const uint bi = lane < 8u ? ti[lane] : 0xffffffffu;
                    const uint bn = lane < 8u ? tn[lane] : 0xffffffffu;
                    const float top = simd_max(bv);
                    const uint win = simd_min((bi != 0xffffffffu && bv == top) ? bi : 0xffffffffu);
                    const uint nwin = simd_min(bn);
                    if (lane == 0u) {
                        const size_t dst = size_t(row) * size_t(tiles) + size_t(tile);
                        if (nwin != 0xffffffffu) {
                            part_val[dst] = NAN;
                            part_idx[dst] = nwin;
                        } else {
                            part_val[dst] = top;
                            part_idx[dst] = win;
                        }
                    }
                }
                )metal", "", true);
            static const auto pass2 = vf::metal_kernel(
                "vf_mtp_shortlist_argmax_p2",
                {"part_val", "part_idx", "prefix", "tail", "dims"}, {"out"},
                R"metal(
                #pragma clang fp reassociate(off) contract(off)
                const uint row = threadgroup_position_in_grid.x;
                const uint tid = thread_index_in_threadgroup;
                const uint lane = thread_index_in_simdgroup;
                const uint sg = simdgroup_index_in_threadgroup;
                const uint V = dims[0];
                const uint tiles = dims[1];
                const uint tlen = dims[2];
                const uint toff = dims[3];
                const size_t pbase = size_t(row) * size_t(tiles);
                const size_t tbase = size_t(row) * size_t(tlen);
                float p_best = -INFINITY;
                uint p_id = 0xffffffffu;
                uint p_nan = 0xffffffffu;
                bool p_has = false;
                for (uint i = tid; i < tiles; i += 256u) {
                    const uint idx = part_idx[pbase + size_t(i)];
                    if (idx == 0xffffffffu) {
                        continue;
                    }
                    const float v = part_val[pbase + size_t(i)];
                    if (metal::isnan(v)) {
                        p_nan = metal::min(p_nan, idx);
                        continue;
                    }
                    if (!p_has || v > p_best || (v == p_best && idx < p_id)) {
                        p_best = v;
                        p_id = idx;
                        p_has = true;
                    }
                }
                float t_best = -INFINITY;
                uint t_id = 0xffffffffu;
                uint t_nan = 0xffffffffu;
                bool t_has = false;
                for (uint i = tid; i < tlen; i += 256u) {
                    const float v = float(tail[tbase + size_t(i)]);
                    if (metal::isnan(v)) {
                        t_nan = metal::min(t_nan, i);
                        continue;
                    }
                    if (!t_has || v > t_best || (v == t_best && i < t_id)) {
                        t_best = v;
                        t_id = i;
                        t_has = true;
                    }
                }
                const float psmax = simd_max(p_best);
                const uint psid = simd_min((p_has && p_best == psmax) ? p_id : 0xffffffffu);
                const uint psnan = simd_min(p_nan);
                const float tsmax = simd_max(t_best);
                const uint tsid = simd_min((t_has && t_best == tsmax) ? t_id : 0xffffffffu);
                const uint tsnan = simd_min(t_nan);
                threadgroup float ptm[8];
                threadgroup uint pti[8];
                threadgroup uint ptn[8];
                threadgroup float ttm[8];
                threadgroup uint tti[8];
                threadgroup uint ttn[8];
                if (lane == 0u) {
                    ptm[sg] = psmax;
                    pti[sg] = psid;
                    ptn[sg] = psnan;
                    ttm[sg] = tsmax;
                    tti[sg] = tsid;
                    ttn[sg] = tsnan;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    const float pbv = lane < 8u ? ptm[lane] : -INFINITY;
                    const uint pbi = lane < 8u ? pti[lane] : 0xffffffffu;
                    const uint pbn = lane < 8u ? ptn[lane] : 0xffffffffu;
                    const float ptop = simd_max(pbv);
                    const uint pwin = simd_min((pbi != 0xffffffffu && pbv == ptop) ? pbi : 0xffffffffu);
                    const uint pnwin = simd_min(pbn);
                    const float tbv = lane < 8u ? ttm[lane] : -INFINITY;
                    const uint tbi = lane < 8u ? tti[lane] : 0xffffffffu;
                    const uint tbn = lane < 8u ? ttn[lane] : 0xffffffffu;
                    const float ttop = simd_max(tbv);
                    const uint twin = simd_min((tbi != 0xffffffffu && tbv == ttop) ? tbi : 0xffffffffu);
                    const uint tnwin = simd_min(tbn);
                    if (lane == 0u) {
                        const bool p_is_nan = pnwin != 0xffffffffu;
                        const bool t_is_nan = tnwin != 0xffffffffu;
                        const uint a_idx = p_is_nan ? pnwin : (pwin == 0xffffffffu ? 0u : pwin);
                        const float a_val = p_is_nan ? NAN
                            : (pwin == 0xffffffffu ? float(prefix[size_t(row) * size_t(V)]) : ptop);
                        const uint b_idx = t_is_nan ? tnwin : (twin == 0xffffffffu ? 0u : twin);
                        const float b_val = t_is_nan ? NAN
                            : (twin == 0xffffffffu ? float(tail[tbase]) : ttop);
                        out[row] = (b_val > a_val) ? (toff + b_idx) : a_idx;
                    }
                }
                )metal", "", true);
            const uint32_t d1[8] = {static_cast<uint32_t>(pref_v), static_cast<uint32_t>(tiles),
                                    0u, 0u, 0u, 0u, 0u, 0u};
            const uint32_t d2[8] = {static_cast<uint32_t>(pref_v), static_cast<uint32_t>(tiles),
                                    static_cast<uint32_t>(tail_v), tail_offset,
                                    0u, 0u, 0u, 0u};
            shortlist_argmax_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
            auto p1 = pass1({prefix, Array(d1, {8}, mx::uint32)},
                            {{static_cast<int>(rows), static_cast<int>(tiles)},
                             {static_cast<int>(rows), static_cast<int>(tiles)}},
                            {mx::float32, mx::uint32},
                            {static_cast<int>(tiles * 256u), static_cast<int>(rows), 1},
                            {256, 1, 1}, {{"T", prefix.dtype()}}, std::nullopt, false, {});
            return pass2({p1[0], p1[1], prefix, tail, Array(d2, {8}, mx::uint32)},
                         {{static_cast<int>(rows)}}, {mx::uint32},
                         {static_cast<int>(rows * 256u), 1, 1}, {256, 1, 1},
                         {{"T", tail.dtype()}}, std::nullopt, false, {})[0];
        }
    }
    return shortlist_argmax_rows_stock(prefix, tail, tail_offset);
}

inline Array shortlist_argmax_rows(const Array& prefix, const Array& tail) {
    return shortlist_argmax_rows_with_offset(prefix, tail, static_cast<uint32_t>(shortlist_tail));
}

inline Array shortlist_argmax(const Array& prefix, const Array& tail) {
    return mx::reshape(shortlist_argmax_rows(prefix, tail), {});
}

// Committed trunk inputs of one session and an n-gram index over them. A verification step
// copies the tokens that followed an earlier match of the current n-gram as extra draft rows.
// Each index slot chains its earlier entries, and a lookup takes the newest of the first
// `chain_depth` entries that passes its checks. Anchored `propose` starts only where the
// tokens after the match equal the head drafts. Unanchored `propose_unanchored` starts
// directly at the first successor token. Drafts never change the output, only how many rows
// a step commits.
class CopyHistory {
public:
    static constexpr int64_t window = int64_t{1} << 18;  // Most recent tokens kept.
    static constexpr int ngram = 6;                      // Default n-gram length for anchored copy.
    static constexpr int min_ngram = 2;
    static constexpr int max_ngram = 8;
    static constexpr int slot_bits = 19;                 // Index slots (newest match each).
    static constexpr size_t slots = size_t{1} << slot_bits;
    static constexpr int chain_depth = 8;                // Entries of one slot a lookup visits.
    static constexpr int max_splice_back = 16;           // Committed inputs a splice compares.
    // Row counts of a copy step. Fixed even widths keep every multi-row kernel shape warm.
    static constexpr std::array<int, 3> levels{4, 6, 8};

    // A history position for the current input `tok0`. The `kept` tokens after `start` equal
    // the leading drafts and the `back` tokens before it equal the newest committed inputs.
    // At least one history token follows the kept drafts.
    struct Splice {
        int64_t start = 0;
        int kept = 0;
        int back = 0;
    };

    explicit CopyHistory(int match_ngram = ngram) : ngram_(match_ngram) {
        if (ngram_ < min_ngram || ngram_ > max_ngram) {
            throw std::invalid_argument("CopyHistory ngram must be in 2..8");
        }
    }

    int match_ngram() const { return ngram_; }

    // Rows the next copy step tries (4, 6 or 8). It grows after a step accepts every row and
    // drops to 4 after any rejection or a step without copy rows.
    int level() const { return level_; }

    void reset() {
        length_ = 0;
        level_ = levels.front();
        if (!index_.empty()) {
            std::fill(index_.begin(), index_.end(), 0u);
            std::fill(prev_.begin(), prev_.end(), 0u);
        }
    }

    void rebuild(std::span<const uint32_t> tokens) {
        reset();
        append(tokens);
    }

    // Allocate storage before a caller commits the corresponding model state.
    void prepare_append() {
        // The ring goes last: a failed allocation leaves it empty, so the next call retries.
        if (ring_.empty()) {
            index_.resize(slots);
            prev_.resize(static_cast<size_t>(window));
            ring_.resize(static_cast<size_t>(window));
        }
    }

    void append(std::span<const uint32_t> tokens) {
        if (tokens.empty()) {
            return;
        }
        prepare_append();
        std::array<uint32_t, max_ngram> key{};
        for (const auto token : tokens) {
            ring_[static_cast<size_t>(length_ % window)] = token;
            ++length_;
            if (length_ >= ngram_) {
                const int64_t end = length_ - 1;
                for (int j = 0; j < ngram_; ++j) {
                    key[static_cast<size_t>(j)] = at(end - (ngram_ - 1) + j);
                }
                auto& slot = index_[slot_tokens({key.data(), static_cast<size_t>(ngram_)})];
                prev_[static_cast<size_t>(end % window)] = slot;
                slot = static_cast<uint32_t>(end + 1);
            }
        }
    }

    // Copy rows after [tok0, draft1]: tokens that followed an earlier occurrence of
    // (last ngram-1 committed inputs, tok0) when the token after it equals draft1. Writes at
    // most `limit` tokens to `out` and stops before the first token `stops` accepts.
    template<class Stops>
    int propose(uint32_t tok0, uint32_t draft1, int limit, std::span<uint32_t> out, Stops&& stops) const {
        return propose(tok0, std::span{&draft1, 1}, limit, out, std::forward<Stops>(stops));
    }

    // Extend only when every leading draft token matches the historical continuation.
    // A longer `min_prefix` confirms additional historical prefix tokens before `tok0`.
    // `depth` bounds the slot entries the lookup visits.
    template<class Stops>
    int propose(uint32_t tok0, std::span<const uint32_t> anchor, int limit,
                std::span<uint32_t> out, Stops&& stops, size_t min_prefix = 0,
                int depth = chain_depth) const {
        if (anchor.empty() || limit <= 0) {
            return 0;
        }
        const auto match = find_match(tok0, static_cast<int64_t>(anchor.size()) + 1, min_prefix, depth,
                                      [&](int64_t end) {
                                          for (size_t i = 0; i < anchor.size(); ++i) {
                                              if (at(end + 1 + static_cast<int64_t>(i)) != anchor[i]) {
                                                  return false;
                                              }
                                          }
                                          return true;
                                      });
        if (!match) {
            return 0;
        }
        return copy_from(*match + 1 + static_cast<int64_t>(anchor.size()), limit, out,
                         std::forward<Stops>(stops));
    }

    // Copy rows after [tok0] without a draft anchor: tokens that followed an earlier
    // occurrence of (last ngram-1 committed inputs, tok0). Writes at most `limit` tokens to
    // `out` and stops before the first token `stops` accepts. A longer `min_prefix`
    // confirms the remaining prefix tokens in the ring before copying a draft. `depth` bounds
    // the slot entries the lookup visits.
    template<class Stops>
    int propose_unanchored(uint32_t tok0, int limit, std::span<uint32_t> out, Stops&& stops,
                           size_t min_prefix = 0, int depth = chain_depth) const {
        if (limit <= 0) {
            return 0;
        }
        const auto match = find_match(tok0, 1, min_prefix, depth, [](int64_t) { return true; });
        if (!match) {
            return 0;
        }
        return copy_from(*match + 1, limit, out, std::forward<Stops>(stops));
    }

    // Visit each history position of `tok0` that the backward key (last ngram-1 committed
    // inputs, tok0) or the forward key (tok0, first ngram-1 drafts) finds, newest first per
    // key. A position can appear under both keys.
    template<class Visit>
    void visit_splices(uint32_t tok0, std::span<const uint32_t> drafts, Visit&& visit) const {
        if (ring_.empty()) {
            return;
        }
        const int64_t oldest = std::max<int64_t>(0, length_ - window);
        const auto measure = [&](int64_t start) {
            Splice splice{start, 0, 0};
            while (static_cast<size_t>(splice.kept) < drafts.size() && start + 1 + splice.kept < length_ &&
                   at(start + 1 + splice.kept) == drafts[static_cast<size_t>(splice.kept)]) {
                ++splice.kept;
            }
            if (start + 1 + splice.kept >= length_) {
                return false;
            }
            while (splice.back < max_splice_back && start - 1 - splice.back >= oldest &&
                   at(start - 1 - splice.back) == at(length_ - 1 - splice.back)) {
                ++splice.back;
            }
            visit(splice);
            return false;
        };
        std::array<uint32_t, max_ngram> key{};
        if (length_ >= ngram_ - 1) {
            visit_matches(suffix_key(tok0, key), measure);
        }
        if (drafts.size() >= static_cast<size_t>(ngram_ - 1)) {
            key[0] = tok0;
            std::copy_n(drafts.begin(), ngram_ - 1, key.begin() + 1);
            visit_matches({key.data(), static_cast<size_t>(ngram_)},
                          [&](int64_t end) { return measure(end - (ngram_ - 1)); });
        }
    }

    // Copy the history tokens after the kept drafts of `splice`.
    template<class Stops>
    int copy_splice(const Splice& splice, int limit, std::span<uint32_t> out, Stops&& stops) const {
        return copy_from(splice.start + 1 + splice.kept, limit, out, std::forward<Stops>(stops));
    }

    // Record how a step of `rows` rows ended with `committed` rows kept.
    void settle(int rows, int committed) {
        level_ = rows > 2 && committed == rows ? std::min(rows + 2, levels.back()) : levels.front();
    }

    int64_t length() const { return length_; }

private:
    uint32_t at(int64_t i) const { return ring_[static_cast<size_t>(i % window)]; }

    std::span<const uint32_t> suffix_key(uint32_t tok0, std::array<uint32_t, max_ngram>& key) const {
        for (int j = 0; j < ngram_ - 1; ++j) {
            key[static_cast<size_t>(j)] = at(length_ - (ngram_ - 1) + j);
        }
        key[static_cast<size_t>(ngram_ - 1)] = tok0;
        return {key.data(), static_cast<size_t>(ngram_)};
    }

    // Call `visit(end)` for each occurrence of `key` whose tokens are all in the window, where
    // `end` is the position of its last token, newest first through at most `depth` entries
    // of its slot. Stop once `visit` returns true.
    template<class Visit>
    void visit_matches(std::span<const uint32_t> key, Visit&& visit, int depth = chain_depth) const {
        const int64_t oldest = std::max<int64_t>(0, length_ - window);
        uint32_t stored = index_[slot_tokens(key)];
        for (int hop = 0; hop < depth && stored != 0; ++hop) {
            const int64_t end = static_cast<int64_t>(stored) - 1;
            if (end - (ngram_ - 1) < oldest) {
                return;
            }
            bool same = true;
            for (int j = 0; j < ngram_ && same; ++j) {
                same = at(end - (ngram_ - 1) + j) == key[static_cast<size_t>(j)];
            }
            if (same && visit(end)) {
                return;
            }
            stored = prev_[static_cast<size_t>(end % window)];
        }
    }

    // The newest occurrence of (last ngram-1 committed inputs, tok0) within `depth` slot
    // entries that is followed by at least `min_suffix` history tokens, whose newest
    // `min_prefix` tokens up to tok0 equal the committed inputs and whose position `accept`
    // takes.
    template<class Accept>
    std::optional<int64_t> find_match(uint32_t tok0, int64_t min_suffix, size_t min_prefix, int depth,
                                      Accept&& accept) const {
        if (length_ < ngram_ - 1 || ring_.empty()) {
            return std::nullopt;
        }
        const int64_t oldest = std::max<int64_t>(0, length_ - window);
        std::array<uint32_t, max_ngram> key{};
        std::optional<int64_t> found;
        visit_matches(suffix_key(tok0, key), [&](int64_t end) {
            if (end + min_suffix >= length_) {
                return false;
            }
            if (min_prefix > static_cast<size_t>(ngram_)) {
                if (min_prefix > static_cast<size_t>(end - oldest + 1)) {
                    return false;
                }
                for (int64_t p = ngram_; p < static_cast<int64_t>(min_prefix); ++p) {
                    if (at(end - p) != at(length_ - p)) {
                        return false;
                    }
                }
            }
            if (!accept(end)) {
                return false;
            }
            found = end;
            return true;
        }, depth);
        return found;
    }

    template<class Stops>
    int copy_from(int64_t start, int limit, std::span<uint32_t> out, Stops&& stops) const {
        const int available = static_cast<int>(std::min<int64_t>({length_ - start, limit,
                                                                   static_cast<int64_t>(out.size())}));
        int count = 0;
        while (count < available && !stops(at(start + count))) {
            out[static_cast<size_t>(count)] = at(start + count);
            ++count;
        }
        return count;
    }

    static size_t slot_tokens(std::span<const uint32_t> seq) {
        static constexpr std::array<uint64_t, 4> kMul{
            0x9E3779B97F4A7C15ull,
            0xC2B2AE3D27D4EB4Full,
            0x94D049BB133111EBull,
            0xD6E8FEB86659FD93ull,
        };
        uint64_t h = 0;
        for (size_t i = 0; i < seq.size(); i += 2) {
            const uint64_t hi = seq[i];
            const uint64_t lo = (i + 1 < seq.size()) ? seq[i + 1] : 0u;
            h ^= ((hi << 32) | lo) * kMul[i >> 1];
        }
        h ^= h >> 29;
        h *= 0xBF58476D1CE4E5B9ull;
        return static_cast<size_t>(h >> (64 - slot_bits));
    }

    int ngram_ = ngram;
    std::vector<uint32_t> ring_;
    std::vector<uint32_t> index_;  // Newest match end + 1 per slot, 0 for an empty slot.
    std::vector<uint32_t> prev_;   // Per ring position: the slot's previous entry, 0 at the end.
    int64_t length_ = 0;
    int level_ = levels.front();
};

struct SampledDraft {
    Array q_probs;
    uint32_t token = 0;
    uint64_t abs_pos = 0;
};

struct State {
    AttentionCache attention;            // Head K/V, index bank (QSA layer, no GDN or PLE).
    CopyHistory copy;                    // Committed trunk inputs on this head's timeline.
    DraftShortlist shortlist;
    flash_decode_moe::State decode_moe;  // Fused expert bindings of the head MLP.
    std::optional<Array> pending;        // [1, 4 x hidden] residual streams of the newest trunk row.
    int32_t pending_position = 0;        // Trunk position of `pending`.
    bool consumed = false;               // `pending` is already folded with its successor.
    bool valid = true;                   // False once the trunk advanced outside the timeline.
    std::optional<SampledDraft> sampled_draft;
    Stats stats;

    explicit State(int context_len) { attention.max_capacity = context_len; }

    // Head position of the next folded pair.
    int offset() const { return attention.kv_length; }

    void invalidate() {
        valid = false;
        pending.reset();
        shortlist = {};
        sampled_draft.reset();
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

struct ObserveRows {
    Array hidden;
    std::optional<Array> pending;

    bool include_last = false;

    int raw_count() const { return hidden.shape(0) - !include_last; }
    int count() const { return raw_count() + pending.has_value(); }
};

inline Array concatenate_observe_rows(std::span<const ObserveRows> segments,
                                      mx::StreamOrDevice stream = {}) {
    std::vector<Array> parts;
    for (const auto& segment : segments) {
        const int raw_rows = segment.raw_count();
        if (segment.pending && raw_rows > 0) {
            parts.push_back(mx::concatenate(
                {*segment.pending, mx::slice(segment.hidden, {0, 0},
                                             {raw_rows, segment.hidden.shape(1)}, stream)},
                0, stream));
        } else if (segment.pending) {
            parts.push_back(*segment.pending);
        } else {
            parts.push_back(segment.include_last ? segment.hidden :
                mx::slice(segment.hidden, {0, 0}, {raw_rows, segment.hidden.shape(1)}, stream));
        }
    }
    return parts.size() == 1 ? parts.front() : mx::concatenate(parts, 0, stream);
}

inline Array centered_norm_cohort_launch(std::span<const ObserveRows> segments,
                                        const Array& weight, mx::StreamOrDevice stream = {}) {
    static const auto kernel = vf::metal_kernel(
        "vf_flash_mtp_centered_norm_cohort",
        {"raw0", "raw1", "raw2", "raw3", "pending0", "pending1", "pending2", "pending3",
         "weight", "bounds", "constants"}, {"out"}, R"metal(
        #pragma clang fp reassociate(off)
        const uint row = threadgroup_position_in_grid.y;
        const uint segment = row >= bounds[6] ? 3 :
                             row >= bounds[4] ? 2 : row >= bounds[2] ? 1 : 0;
        const uint local = row - bounds[2 * segment];
        const bool has_pending = bounds[2 * segment + 1];
        const device bfloat* raw = segment == 0 ? raw0 : segment == 1 ? raw1 :
                                   segment == 2 ? raw2 : raw3;
        const device bfloat* pending = segment == 0 ? pending0 : segment == 1 ? pending1 :
                                       segment == 2 ? pending2 : pending3;
        const auto input = has_pending && local == 0 ? pending : raw + size_t(local - has_pending) * D;
        const uint col = thread_index_in_threadgroup * 4;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        threadgroup float partials[32];
        threadgroup float inverse;
        // Match the stock FP32 RMS norm's loop and reduction order over all four streams.
        float sum = 0;
        for (uint k = col; k < D; k += 4096) {
            const auto values = *(const device packed_vec<bfloat, 4>*)(input + k);
            for (uint j = 0; j < 4; ++j) {
                const float value = float(values[j]);
                sum += value * value;
            }
        }
        sum = simd_sum(sum);
        if (lane == 0) partials[sg] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            const float total = simd_sum(partials[lane]);
            if (lane == 0) inverse = metal::precise::rsqrt(total / float(D) + constants[0]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = col; k < D; k += 4096) {
            const auto values = *(const device packed_vec<bfloat, 4>*)(input + k);
            const auto scales = *(const device packed_vec<W, 4>*)(weight + k);
            packed_vec<bfloat, 4> result;
            for (uint j = 0; j < 4; ++j) {
                result[j] = bfloat((float(values[j]) * inverse) * (1.0f + float(scales[j])));
            }
            *(device packed_vec<bfloat, 4>*)(out + size_t(row) * D + k) = result;
        }
        )metal");
    std::vector<Array> args(8, segments.front().hidden);
    std::array<uint32_t, 8> bounds{};
    int total = 0;
    for (size_t i = 0; i < 4; ++i) {
        bounds[2 * i] = total;
        if (i < segments.size()) {
            const auto& segment = segments[i];
            args[i] = segment.hidden;
            if (segment.pending) args[4 + i] = *segment.pending;
            bounds[2 * i + 1] = segment.pending.has_value();
            total += segment.count();
        }
    }
    args.push_back(weight);
    args.emplace_back(bounds.data(), mx::Shape{8}, mx::uint32);
    args.emplace_back(std::initializer_list<float>{attention_detail::eps, 0, 0, 0, 0, 0, 0, 0});
    const int width = weight.shape(0);
    return kernel(args, {{total, width}}, {mx::bfloat16},
                  {1024, total, 1}, {1024, 1, 1},
                  {{"D", width}, {"W", weight.dtype()}}, std::nullopt, false, stream)[0];
}

inline bool centered_norm_cohort_probe(int width, mx::Dtype weight_dtype) {
    try {
        const auto stream = vf::new_stream(mx::Device::gpu);
        struct StreamDrainGuard {
            mx::Stream stream;
            ~StreamDrainGuard() {
                try { mx::synchronize(stream); } catch (...) {}
            }
        } drain{stream};
        const auto input = [&](int n, mx::Dtype type, unsigned seed) {
            return mx::astype(mx::random::normal({n, width}, mx::float32, 0, 1,
                              mx::random::key(seed), stream), type, stream);
        };
        const std::array<ObserveRows, 4> segments{{
            {input(19, mx::bfloat16, 81), input(1, mx::bfloat16, 82)},
            {input(17, mx::bfloat16, 83), std::nullopt},
            {input(1, mx::bfloat16, 84), input(1, mx::bfloat16, 85)},
            {input(43, mx::bfloat16, 86), input(1, mx::bfloat16, 87)},
        }};
        const auto weight = mx::reshape(input(1, weight_dtype, 88), {width}, stream);
        const auto stock = attention_detail::centered_norm_stock(
            concatenate_observe_rows(segments, stream), weight, stream);
        const auto fused = centered_norm_cohort_launch(segments, weight, stream);
        return mx::all(mx::equal(mx::view(stock, mx::uint16, stream),
                                mx::view(fused, mx::uint16, stream), stream),
                       false, stream).item<bool>();
    } catch (const std::exception&) {
        return false;
    }
}

inline bool centered_norm_cohort_qualified(int width, mx::Dtype dtype) {
    if (width == 8192) {
        if (dtype == mx::bfloat16) {
            static const bool ok = centered_norm_cohort_probe(8192, mx::bfloat16);
            return ok;
        }
        static const bool ok = centered_norm_cohort_probe(8192, mx::float32);
        return ok;
    }
    if (dtype == mx::bfloat16) {
        static const bool ok = centered_norm_cohort_probe(10240, mx::bfloat16);
        return ok;
    }
    static const bool ok = centered_norm_cohort_probe(10240, mx::float32);
    return ok;
}

inline bool centered_norm_cohort_enabled() {
    // VESPERFORGE_FLASH_MTP_COHORT_NORM=0 retains the concatenated reference graph.
    const auto* flag = std::getenv("VESPERFORGE_FLASH_MTP_COHORT_NORM");
    return (!flag || std::string_view(flag) != "0") && mx::default_device() == mx::Device::gpu;
}

inline Array centered_norm_cohort(std::span<const ObserveRows> segments, const Array& weight,
                                  mx::Dtype dtype, bool bulk) {
    const int width = segments.front().hidden.shape(1);
    if (bulk && centered_norm_cohort_enabled() && dtype == mx::bfloat16 && (width == 8192 || width == 10240)
        && weight.shape() == mx::Shape{width}
        && (weight.dtype() == mx::bfloat16 || weight.dtype() == mx::float32)
        && segments.size() <= 4 && (segments.size() > 1 || segments.front().pending)
        && std::all_of(segments.begin(), segments.end(), [width](const auto& segment) {
            return segment.hidden.dtype() == mx::bfloat16 && segment.hidden.shape(1) == width
                && (!segment.pending || (segment.pending->dtype() == mx::bfloat16
                    && segment.pending->shape() == mx::Shape{1, width}));
        }) && centered_norm_cohort_qualified(width, weight.dtype())) {
        return centered_norm_cohort_launch(segments, weight);
    }
    return attention_detail::centered_norm(mx::astype(concatenate_observe_rows(segments), dtype),
                                           weight);
}

inline Array project_observed_rows(const Weights& weights, const Layout& layout,
                                   const Array& embedded, const Array& normed,
                                   bool exact_lanes = false) {
    const int count = normed.shape(0);
    const int width = normed.shape(1);
    const int hidden = width / streams;
    auto e = weights.linear(
        attention_detail::centered_norm(embedded, weights.get(layout.root + ".pre_fc_norm_embedding.weight")),
        layout.root + ".fc_embedding", exact_lanes);
    auto projected = weights.linear(mx::reshape(normed, {count * streams, hidden}),
                                    layout.root + ".fc_hidden", exact_lanes);
    auto fused = mx::reshape(projected, {count, streams, hidden}) + mx::expand_dims(e, 1);
    return mx::reshape(fused, {count, width});
}

// fc_embedding(norm(embed)) broadcast over the streams + fc_hidden(norm(hidden)) per stream.
inline Array fuse(const Weights& weights, const Layout& layout, const std::string& embedding_name,
                  const Array& hidden_rows, const Array& tokens, bool exact_lanes = false) {
    using attention_detail::centered_norm;
    const int count = hidden_rows.shape(0);
    const int hidden = hidden_rows.shape(1) / streams;
    const int width = hidden_rows.shape(1);
    auto embedded = weights.embedding(tokens, embedding_name);
    auto e = weights.linear(
        centered_norm(embedded, weights.get(layout.root + ".pre_fc_norm_embedding.weight")),
        layout.root + ".fc_embedding", exact_lanes);
    auto h = centered_norm(mx::astype(hidden_rows, embedded.dtype()),
                           weights.get(layout.root + ".pre_fc_norm_hidden.weight"));
    auto projected = weights.linear(mx::reshape(h, {count * streams, hidden}),
                                    layout.root + ".fc_hidden", exact_lanes);
    auto fused = mx::reshape(projected, {count, streams, hidden}) + mx::expand_dims(e, 1);
    return mx::reshape(fused, {count, width});
}

// Batch both projections and split the fused rows back into lanes.
inline std::vector<Array> fuse_batch(const Weights& weights, const Layout& layout,
                                     const std::string& embedding_name,
                                     std::span<const Array> hidden_rows,
                                     std::span<const Array> tokens) {
    using attention_detail::centered_norm;
    const int width = static_cast<int>(hidden_rows.size());
    std::vector<Array> results;
    results.reserve(width);
    if (width <= 1) {
        for (int n = 0; n < width; ++n) {
            results.push_back(fuse(weights, layout, embedding_name, hidden_rows[n], tokens[n], true));
        }
        return results;
    }
    const auto& context = precision::current();
    // Keep the selected NAX route within its eight-row limit.
    const bool widen = row_exact_qmv::enabled() &&
        !(context.phase == precision::Phase::decode &&
          context.has(precision::c_verify_nax_qmv));
    const auto project = [&](const Array& all, const std::string& proj) {
        const int total = all.shape(0);
        if (total <= 8 || (widen && total <= 16)) {
            return weights.linear(all, proj, true);
        }
        std::vector<Array> chunks;
        chunks.reserve((total + 7) / 8);
        for (int start = 0; start < total; start += 8) {
            const int stop = std::min(start + 8, total);
            chunks.push_back(weights.linear(rows(all, start, stop), proj, true));
        }
        return mx::concatenate(std::move(chunks), 0);
    };

    const int row_width = hidden_rows[0].shape(1);
    const int hidden = row_width / streams;
    std::vector<ObserveRows> segments;
    segments.reserve(width);
    for (const auto& input : hidden_rows) {
        segments.push_back({input, std::nullopt, true});
    }
    std::vector<Array> t_vec(tokens.begin(), tokens.end());
    auto embedded = weights.embedding(mx::concatenate(std::move(t_vec), 0), embedding_name);
    auto e_norm = centered_norm(embedded, weights.get(layout.root + ".pre_fc_norm_embedding.weight"));
    auto e = project(e_norm, layout.root + ".fc_embedding");
    auto h_norm = centered_norm_cohort(segments,
        weights.get(layout.root + ".pre_fc_norm_hidden.weight"), embedded.dtype(), true);
    const int total_rows = h_norm.shape(0);
    auto projected = project(mx::reshape(h_norm, {total_rows * streams, hidden}),
                             layout.root + ".fc_hidden");
    auto fused_all = mx::reshape(
        mx::reshape(projected, {total_rows, streams, hidden}) + mx::expand_dims(e, 1),
        {total_rows, row_width});

    int offset = 0;
    for (int n = 0; n < width; ++n) {
        const int count = hidden_rows[n].shape(0);
        results.push_back(rows(fused_all, offset, offset + count));
        offset += count;
    }
    return results;
}

// Attention-cache inputs of folded rows, projected once for every view of a step.
struct CacheInputs {
    Array k;      // [rows, 512]
    Array v;      // [rows, 512]
    Array index_k;  // [rows, 128]
};

// MLX 0.32.5 chooses its NAX split-K tree using the output width. Use the
// full 640-output tree while launching only the 128 key columns.
class IndexKeyQmm : public mx::Primitive {
public:
    IndexKeyQmm(mx::Stream stream, Quant quant) : Primitive(stream), quant_(quant) {}

    void eval_cpu(const std::vector<Array>&, std::vector<Array>&) override {
        throw std::runtime_error("Flash MTP index key QMM requires Metal");
    }

    void eval_gpu(const std::vector<Array>& inputs, std::vector<Array>& outputs) override {
        const auto& [group, bits] = quant_;
        auto x = inputs[0];
        auto& out = outputs[0];
        const int m = x.shape(0), n = out.shape(1), k = x.shape(1);
        auto& d = mx::metal::device(stream().device);
        auto& encoder = mx::metal::get_command_encoder(stream());

        constexpr int bn = 64, bk = 64;
        constexpr int full_n = (attention_detail::index_heads + 1) * attention_detail::index_head_dim;
        const int full_tiles = (full_n / bn) * ((m + 63) / 64);
        const int cores = glm_kda_prefill::gpu_core_count();
        const int max_tgs = cores > 0 ? std::min(256, 6 * cores * std::max(k, 2048) / 2048) : 256;
        const int k_align = std::max(bk, group);
        int splits = 1;
        while (splits < 4 && full_tiles * splits * 2 <= max_tgs &&
               k % (splits * 2 * k_align) == 0 && k / (splits * 2) >= 256) {
            splits *= 2;
        }

        // The stock split-K entry point aligns x before choosing the staged kernel.
        if (full_tiles * 2 <= 256 && k % (2 * k_align) == 0 && x.offset() % 8 != 0) {
            Array aligned(x.shape(), x.dtype(), nullptr, {});
            aligned.set_data(mx::allocator::malloc(aligned.nbytes()));
            encoder.add_temporary(aligned);
            encoder.set_compute_pipeline_state(d.get_kernel("v_copyuint16uint16"));
            encoder.set_input_array(x, 0);
            encoder.set_output_array(aligned, 1);
            encoder.set_bytes(static_cast<int>(x.size()), 2);
            encoder.dispatch_threads(MTL::Size(x.size(), 1, 1), MTL::Size(256, 1, 1));
            x = std::move(aligned);
        }
        const bool staged = x.offset() % 8 == 0;
        constexpr int bm = 64;
        const int wm = staged ? 4 : 2, wn = staged ? 1 : 2;
        const MTL::Size group_dims = staged ? MTL::Size(128, 1, 1) : MTL::Size(32, wn, wm);
        const auto type = x.dtype() == mx::bfloat16 ? "bfloat16_t" : "float16_t";
        const std::string func = splits > 1 ? "affine_qmm_t_nax_splitk" : "affine_qmm_t_nax";
        const std::string name = func + "_" + type + "_gs_" + std::to_string(group) + "_b_" +
            std::to_string(bits) + "_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_" +
            std::to_string(wm) + "_wn_" + std::to_string(wn);
        auto* kernel = d.get_kernel(name);

        out.set_data(mx::allocator::malloc(out.nbytes()));
        Array partials({splits, m, n}, mx::float32, nullptr, {});
        if (splits > 1) {
            partials.set_data(mx::allocator::malloc(partials.nbytes()));
            encoder.add_temporary(partials);
        }
        encoder.set_compute_pipeline_state(kernel);
        for (int i = 0; i < 3; ++i) encoder.set_input_array(inputs[i + 1], i);
        encoder.set_input_array(x, 3);
        encoder.set_output_array(splits > 1 ? partials : out, 4);
        encoder.set_bytes(k, 5);
        encoder.set_bytes(n, 6);
        encoder.set_bytes(m, 7);
        if (splits > 1) {
            encoder.set_bytes(k / splits, 8);
            encoder.set_bytes(m * n, 9);
        }
        encoder.dispatch_threadgroups(MTL::Size(n / bn, (m + bm - 1) / bm, splits), group_dims);

        if (splits > 1) {
            const auto reduce_name = "steel_gemm_splitk_accum_" + mx::type_to_name(out) + "_float32";
            auto* reduce = d.get_kernel(reduce_name);
            encoder.set_compute_pipeline_state(reduce);
            encoder.set_input_array(partials, 0);
            encoder.set_output_array(out, 1);
            encoder.set_bytes(splits, 2);
            encoder.set_bytes(m * n, 3);
            encoder.set_bytes(n, 4);
            encoder.dispatch_threads(MTL::Size(n, m, 1), MTL::Size(128, 4, 1));
        }
    }

    DEFINE_NAME(FlashMTPIndexKeyQmm)
    std::vector<mx::Shape> output_shapes(const std::vector<Array>& inputs) override {
        return {{inputs[0].shape(0), attention_detail::index_head_dim}};
    }
    bool is_equivalent(const Primitive& other) const override {
        const auto& rhs = static_cast<const IndexKeyQmm&>(other);
        return quant_.group_size == rhs.quant_.group_size && quant_.bits == rhs.quant_.bits;
    }

private:
    Quant quant_;
};

inline Array project_index_k(const Weights& weights, const std::string& prefix, const Array& mixed,
                             bool exact_lanes = false) {
    using namespace attention_detail;
    constexpr int first = index_heads * index_head_dim;
    constexpr int stop = first + index_head_dim;
    const int rows = mixed.shape(0);
    const int input_width = mixed.shape(1);
    const auto fallback = [&] {
        return mx::slice(weights.linear(mixed, prefix, exact_lanes), {0, first}, {rows, stop});
    };
    if (exact_lanes || std::string_view(mx::version()) != "0.32.5" ||
        mx::default_device() != mx::Device::gpu || !mx::metal::is_nax_available() ||
        (mixed.dtype() != mx::bfloat16 && mixed.dtype() != mx::float16) ||
        (input_width != 2048 && input_width != 2560)) {
        return fallback();
    }
    const auto key_rows = [](const Array& a) {
        return mx::slice(a, {first, 0}, {stop, a.shape(1)});
    };
    const auto& full_weight = weights.get(prefix + ".weight");
    const bool quantized = weights.has(prefix + ".scales");
    if (rows <= 4 && weights.has_fast(prefix)) return fallback();
    if (!quantized) {
        return full_weight.dtype() == mixed.dtype()
            ? mx::matmul(mixed, mx::transpose(key_rows(full_weight)))
            : fallback();
    }
    const auto quant = weights.quant(prefix);
    // The stock 640-output projection uses several vector kernels on these short tails.
    // Keeping their dispatch intact avoids changing the arithmetic of cache updates.
    if (!weights.affine(prefix) || rows < 33 || (quant.group_size != 32 && quant.group_size != 64 && quant.group_size != 128) ||
        (quant.bits != 4 && quant.bits != 5 && quant.bits != 6 && quant.bits != 8)) {
        return fallback();
    }
    const auto& scales = weights.get(prefix + ".scales");
    const auto& biases = weights.get(prefix + ".biases");
    if (scales.dtype() != mixed.dtype() || biases.dtype() != mixed.dtype()) return fallback();
    const auto stream = mx::to_stream({});
    return Array({rows, index_head_dim}, mixed.dtype(), std::make_shared<IndexKeyQmm>(stream, quant),
                 {mx::contiguous(mixed, false, stream), key_rows(full_weight),
                  key_rows(scales), key_rows(biases)});
}

inline CacheInputs cache_inputs(const Weights& weights, const Layout& layout, const Array& mixed,
                                bool exact_lanes = false) {
    const auto attn = layout.attn();
    return {weights.linear(mixed, attn + ".k_proj", exact_lanes),
            weights.linear(mixed, attn + ".v_proj", exact_lanes),
            project_index_k(weights, attn + ".indexer.index_qk_proj", mixed, exact_lanes)};
}

inline std::atomic<uint64_t>& k_centered_norm_rope_transpose_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t k_centered_norm_rope_transpose_dispatch_count() {
    return k_centered_norm_rope_transpose_dispatch_counter().load(std::memory_order_relaxed);
}

// Set VESPERFORGE_FLASH_MTP_FUSED_K_ROPE=0 to select the stock centered K norm, RoPE, and transpose path.
inline bool k_centered_norm_rope_transpose_enabled() {
    if (mx::default_device() != mx::Device::gpu) {
        return false;
    }
    const auto* value = std::getenv("VESPERFORGE_FLASH_MTP_FUSED_K_ROPE");
    return !value || std::string_view(value) != "0";
}

inline Array k_centered_norm_rope_transpose_stock(const Array& keys, const Array& k_norm_w,
                                                  const Array& positions,
                                                  const attention_detail::RotaryEmbedding& rotary) {
    using namespace attention_detail;
    const int count = keys.shape(0);
    auto k = mx::reshape(keys, {count, kv_heads, full_head_dim});
    return mx::transpose(rope(centered_norm(k, k_norm_w), positions, rotary), {1, 0, 2});
}

inline Array k_centered_norm_rope_transpose_bf16_launch(
    const Array& keys, const Array& k_norm_w, const Array& positions,
    const attention_detail::RotaryEmbedding& rotary) {
    using namespace attention_detail;
    static_assert(RotaryEmbedding::dim <= full_head_dim);
    static_assert(RotaryEmbedding::half == 32);
    static const auto kernel = vf::metal_kernel(
        "vf_flash_mtp_k_centered_norm_rope_transpose_bf16",
        {"k_in", "k_weight", "positions", "axes", "inv_freq", "params", "fparams"},
        {"k_out"},
        R"metal(
        #pragma clang fp reassociate(off)
        #pragma clang fp contract(off)
        constexpr uint KH = 2u, D = 256u;
        const uint lid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint h = threadgroup_position_in_grid.y;
        const uint row = threadgroup_position_in_grid.z;
        const uint rows = uint(params[0]);
        if (row >= rows || h >= KH) return;

        const size_t k_off = (size_t(row) * KH + size_t(h)) * D;
        const uint base = lid * 4u;
        const float4 vf = float4(*(const device packed_bfloat4*)(k_in + k_off + size_t(base)));
        float sum = 0.0f;
        sum += vf.x * vf.x;
        sum += vf.y * vf.y;
        sum += vf.z * vf.z;
        sum += vf.w * vf.w;
        sum = simd_sum(sum);
        threadgroup float sg_sum[2];
        if (lane == 0u) {
            sg_sum[sg] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float total = sg_sum[0] + sg_sum[1];
        const float inv = metal::precise::rsqrt(total / float(D) + fparams[0]);

        const float w0 = 1.0f + float(k_weight[base + 0u]);
        const float w1 = 1.0f + float(k_weight[base + 1u]);
        const float w2 = 1.0f + float(k_weight[base + 2u]);
        const float w3 = 1.0f + float(k_weight[base + 3u]);
        const bfloat16_t n0 = bfloat16_t(w0 * (vf.x * inv));
        const bfloat16_t n1 = bfloat16_t(w1 * (vf.y * inv));
        const bfloat16_t n2 = bfloat16_t(w2 * (vf.z * inv));
        const bfloat16_t n3 = bfloat16_t(w3 * (vf.w * inv));

        const size_t dst_off = (size_t(h) * size_t(rows) + size_t(row)) * D + size_t(base);
        if (sg == 0u && lane < 16u) {
            const uint rot_col = (lane & 7u) * 4u;
            const size_t pos_base = size_t(row) * 3u;
            const float rope_scale = fparams[1];
            const bfloat16_t nb[4] = {n0, n1, n2, n3};
            bfloat16_t res[4];
            for (uint i = 0u; i < 4u; ++i) {
                const float self_f = float(nb[i]);
                const float mate_f = simd_shuffle_xor(self_f, 8u);
                const uint rc = rot_col + i;
                const float angle = float(positions[pos_base + uint(axes[rc])]) * inv_freq[rc];
                const float cf = metal::precise::cos(angle);
                const float sf = metal::precise::sin(angle);
                if (lane < 8u) {
                    if constexpr (YARN == 1) {
                        const bfloat16_t cv = bfloat16_t(cf * rope_scale);
                        const bfloat16_t sv = bfloat16_t(sf * rope_scale);
                        res[i] = nb[i] * cv - bfloat16_t(mate_f) * sv;
                    } else {
                        res[i] = bfloat16_t(self_f * cf - mate_f * sf);
                    }
                } else {
                    if constexpr (YARN == 1) {
                        const bfloat16_t cv = bfloat16_t(cf * rope_scale);
                        const bfloat16_t sv = bfloat16_t(sf * rope_scale);
                        res[i] = nb[i] * cv + bfloat16_t(mate_f) * sv;
                    } else {
                        res[i] = bfloat16_t(self_f * cf + mate_f * sf);
                    }
                }
            }
            *(device packed_bfloat4*)(k_out + dst_off) = packed_bfloat4(res[0], res[1], res[2], res[3]);
        } else {
            *(device packed_bfloat4*)(k_out + dst_off) = packed_bfloat4(n0, n1, n2, n3);
        }
        )metal", "", true);

    const int rows = keys.shape(0);
    const int32_t params[8] = {rows, 0, 0, 0, 0, 0, 0, 0};
    const float fparams[8] = {
        eps,
        rotary.yarn ? rotary.attention_scale : 1.0f,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
    };
    Array k_c = mx::contiguous(keys);
    Array w_c = mx::contiguous(k_norm_w);
    Array pos_c = mx::contiguous(positions);
    Array axes_c = mx::contiguous(rotary.axes);
    Array inv_c = mx::contiguous(rotary.inv_freq);
    return kernel({k_c, w_c, pos_c, axes_c, inv_c,
                   Array(params, {8}, mx::int32), Array(fparams, {8}, mx::float32)},
                  {{kv_heads, rows, full_head_dim}}, {mx::bfloat16},
                  {full_head_dim / 4, kv_heads, rows}, {full_head_dim / 4, 1, 1},
                  {{"YARN", rotary.yarn ? 1 : 0}, {"W", k_norm_w.dtype()}},
                  std::nullopt, false, {})[0];
}

inline Array k_centered_norm_rope_transpose(const Array& keys, const Array& k_norm_w,
                                            const Array& positions,
                                            const attention_detail::RotaryEmbedding& rotary) {
    using namespace attention_detail;
    const int rows = keys.ndim() == 2 ? keys.shape(0) : 0;
    const bool shape_ok = rows >= 1 &&
        static_cast<size_t>(rows) <=
            static_cast<size_t>(std::numeric_limits<int>::max()) / static_cast<size_t>(kv_heads * full_head_dim) &&
        keys.ndim() == 2 && keys.shape(1) == kv_heads * full_head_dim && keys.dtype() == mx::bfloat16 &&
        k_norm_w.ndim() == 1 && k_norm_w.shape(0) == full_head_dim &&
        (k_norm_w.dtype() == mx::bfloat16 || k_norm_w.dtype() == mx::float32) &&
        positions.ndim() == 2 && positions.shape(0) == rows && positions.shape(1) == 3 &&
        positions.dtype() == mx::int32 &&
        rotary.axes.ndim() == 1 && rotary.axes.shape(0) == RotaryEmbedding::half &&
        rotary.axes.dtype() == mx::int32 &&
        rotary.inv_freq.ndim() == 1 && rotary.inv_freq.shape(0) == RotaryEmbedding::half &&
        rotary.inv_freq.dtype() == mx::float32;
    if (shape_ok && k_centered_norm_rope_transpose_enabled()) {
        k_centered_norm_rope_transpose_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
        return k_centered_norm_rope_transpose_bf16_launch(keys, k_norm_w, positions, rotary);
    }
    return k_centered_norm_rope_transpose_stock(keys, k_norm_w, positions, rotary);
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
    auto k = k_centered_norm_rope_transpose(
        segment(inputs.k), weights.get(attn + ".k_norm.weight"), positions, rotary);
    auto v = mx::transpose(mx::reshape(segment(inputs.v), {count, kv_heads, full_head_dim}), {1, 0, 2});
    const bool reuse = flash_kv_reuse_enabled() && can_reuse_kv(cache, k, v);
    append_kv(cache.keys, k, past, reuse, cache.max_capacity);
    append_kv(cache.values, v, past, reuse, cache.max_capacity);
    append_index_keys(weights, attn + ".indexer", segment(inputs.index_k), positions, cache, rotary,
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

// Most trunk rows one verification step checks: the row-exact QMV, fused MoE, HC-v2 and
// GDN multistep kernels all serve up to eight rows of one sequence.
inline constexpr int max_verify_rows = 8;
inline constexpr int max_single_verify_rows = 16;
inline constexpr int max_trunk_batch_rows = 32;

// The cache updates and query preparation of `rows` consecutive verify rows of one
// sequence, before their attention.
struct RowStage {
    AttentionCache updated;
    std::array<std::optional<RowQueries>, max_single_verify_rows> prepared;
    Array k, v, gate;
    int rows = 0;
    int past = 0;
    int q_heads = 0;
    std::array<int, max_single_verify_rows> blocks{};  // Index blocks complete after each row.
    std::optional<Array> score_bank = std::nullopt;
    std::optional<Array> batch_index_q = std::nullopt;
    std::optional<Array> q_proj = std::nullopt;
};

inline constexpr int pair_dense_limit = (attention_detail::block_budget + 1) * attention_detail::block_size - 1;

// Stage of `full_attention_rows`: takes the cache (returned with `rows_finish` /
// `rows_gate`), prepares every row's queries and K/V projections, appends the index rows,
// and calls `after_row(r, cache)` at each intermediate logical frontier.
template<class AfterRow>
RowStage rows_stage(const Weights& weights, const std::string& prefix,
                    const attention_detail::FullInputs& input, const Array& positions,
                    AttentionCache& cache, const attention_detail::RotaryEmbedding& rotary,
                    bool reuse_kv, AfterRow&& after_row,
                    const std::vector<Array>* lane_prep = nullptr, int lane_start = 0,
                    const attention_detail::IndexFirstTail* first_tail = nullptr, int packed_prior = 0) {
    using namespace attention_detail;
    const int rows = input.q.shape(0);
    if (rows < 2 || rows > max_single_verify_rows || positions.shape() != mx::Shape{rows, 3}) {
        throw std::invalid_argument("verify attention needs 2 to 16 query rows");
    }
    const int past = cache.kv_length;
    const int q_heads = query_heads_of(input.q);
    auto updated = cache.paged ? cache : std::move(cache);
    bool stage_released = false;
    struct RestoreStageCache {
        AttentionCache& target;
        AttentionCache& staged;
        bool& released;
        ~RestoreStageCache() noexcept {
            if (!released && !staged.paged) {
                target = std::move(staged);
            }
        }
    } restore_stage_cache{cache, updated, stage_released};

    auto q_proj = mx::reshape(input.q, {rows, q_heads, 2 * full_head_dim});
    auto gate = mx::slice(q_proj, {0, 0, full_head_dim}, {rows, q_heads, 2 * full_head_dim});
    auto k_proj = mx::reshape(input.k, {rows, kv_heads, full_head_dim});
    auto index_proj = mx::reshape(input.index, {rows, index_heads + 1, index_head_dim});
    const auto row3 = [](const Array& x, int r) {
        return mx::slice(x, {r, 0, 0}, {r + 1, x.shape(1), x.shape(2)});
    };
    const auto position = [&](int r) { return mx::slice(positions, {r, 0}, {r + 1, 3}); };

    std::array<std::optional<RowQueries>, max_single_verify_rows> prepared;
    std::optional<Array> batch_k;
    std::optional<Array> batch_index_q;
    const bool batch_prep = past + 1 >= pair_dense_limit + 1 && flash_qk_prep::enabled() &&
                            flash_batch_qk_prep::enabled();
    // The batched kernel matches the per-row preparation bit for bit for 2 to 8 rows.
    std::optional<std::vector<Array>> own_prep;
    if (!lane_prep && batch_prep) {
        own_prep = flash_batch_qk_prep::run(
                q_proj, k_proj, index_proj, positions, rotary.axes, rotary.inv_freq, rotary.yarn,
                rotary.attention_scale, weights.get(prefix + ".q_norm.weight"),
                weights.get(prefix + ".k_norm.weight"),
                weights.get(prefix + ".indexer.q_layernorm.weight"), updated.qk_scales);
        if (own_prep) lane_prep = &*own_prep;
    }
    if (lane_prep) {
        const auto segment = [&](const Array& x) {
            return mx::slice(x, {lane_start, 0, 0}, {lane_start + rows, x.shape(1), x.shape(2)});
        };
        batch_k = mx::transpose(segment((*lane_prep)[1]), {1, 0, 2});
        batch_index_q = segment((*lane_prep)[2]);
        for (int r = 0; r < rows; ++r) {
            prepared[r] = RowQueries{row3((*lane_prep)[0], lane_start + r),
                                     mx::slice(*batch_k, {0, r, 0}, {kv_heads, r + 1, full_head_dim}),
                                     row3(*batch_index_q, r)};
        }
    }
    for (int r = 0; r < rows; ++r) {
        if (!prepared[r]) {
            prepared[r] = row_queries(weights, prefix, row3(q_proj, r), row3(k_proj, r),
                                      row3(index_proj, r), position(r), updated, rotary, past + r);
        }
    }

    Array k = [&] {
        if (batch_k) return std::move(*batch_k);
        std::vector<Array> row_keys;
        row_keys.reserve(rows);
        for (int r = 0; r < rows; ++r) {
            row_keys.push_back(prepared[r]->k);
        }
        return mx::concatenate(std::move(row_keys), 1);
    }();
    auto v = mx::transpose(mx::reshape(input.v, {rows, kv_heads, full_head_dim}), {1, 0, 2});
    if (!updated.paged) append_attention_kv(updated, k, v, past, reuse_kv);

    const auto raw = mx::squeeze(mx::slice(index_proj, {0, index_heads, 0},
                                           {rows, index_heads + 1, index_head_dim}), 1);
    const bool bank = qsa_singleton::bank_enabled();
    const int prior_tail_rows = first_tail ? packed_prior :
        (updated.index_tail ? updated.index_tail->shape(0) : 0);
    const int prior_blocks = (updated.index_keys ? index_prefix(updated).shape(0) : 0) -
        (first_tail ? (prior_tail_rows + rows) / block_size : 0);
    Array combined_raw = raw;
    Array combined_pos = positions;
    if (!first_tail && prior_tail_rows > 0) {
        combined_raw = mx::concatenate({*updated.index_tail, raw}, 0);
        combined_pos = mx::concatenate({*updated.index_tail_positions, positions}, 0);
        updated.index_tail.reset();
        updated.index_tail_positions.reset();
    }
    if (!first_tail) {
        append_index_keys(weights, prefix + ".indexer", combined_raw, combined_pos, updated, rotary, bank);
    }
    const int final_blocks = updated.index_keys ? index_prefix(updated).shape(0) : 0;
    const int final_bank_rows = updated.index_bank_rows;
    std::array<int, max_single_verify_rows> blocks{};
    for (int r = 0; r < rows; ++r) {
        const int n = prior_tail_rows + r + 1;
        const int b = prior_blocks + n / block_size;
        blocks[r] = b;
        if (r + 1 < rows) {
            const int rem = n % block_size;
            AttentionCache frontier = updated;
            frontier.kv_length = past + r + 1;
            if (b == 0) {
                frontier.index_keys.reset();
                frontier.index_bank_rows = 0;
            } else if (final_bank_rows != 0 || b < final_blocks) {
                frontier.index_bank_rows = b;
            } else {
                frontier.index_bank_rows = 0;
            }
            if (first_tail) {
                frontier.index_tail = first_tail->keys;
                frontier.index_tail_positions = first_tail->positions;
            } else if (rem == 0) {
                frontier.index_tail.reset();
                frontier.index_tail_positions.reset();
            } else {
                frontier.index_tail = mx::slice(combined_raw, {n - rem, 0}, {n, index_head_dim});
                frontier.index_tail_positions = mx::slice(combined_pos, {n - rem, 0}, {n, 3});
            }
            after_row(r, static_cast<const AttentionCache&>(frontier));
        }
    }
    updated.kv_length = past + rows;
    stage_released = true;
    return RowStage{std::move(updated), std::move(prepared), std::move(k), std::move(v), std::move(gate),
                    rows, past, q_heads, blocks, std::nullopt, std::move(batch_index_q), input.q};
}

// Gated output [rows, heads * 256]. Returns the cache to `cache`.
inline Array rows_gate(RowStage& stage, AttentionCache& cache, std::vector<Array> outputs) {
    cache = std::move(stage.updated);
    stage.updated.keys.reset();
    stage.updated.values.reset();
    auto out = outputs.size() == 1 ? std::move(outputs.front()) : mx::concatenate(std::move(outputs), 0);
    Array gated = [&] {
        if (stage.q_proj) {
            if (auto fused = flash_batch_qsa::gate_output(out, *stage.q_proj, stage.q_heads)) {
                return std::move(*fused);
            }
        }
        return mx::reshape(out * mx::sigmoid(stage.gate),
                           {stage.rows, stage.q_heads * attention_detail::full_head_dim});
    }();
    if (cache.paged) vf::async_eval(gated);
    return gated;
}

// Select sparse rows with their own causal prefixes, sharing bank reads across rows.
inline Array rows_finish(RowStage& stage, AttentionCache& cache) {
    using namespace attention_detail;
    constexpr float scale = 1.0f / 16.0f;
    const int rows = stage.rows;
    const int past = stage.past;
    auto& updated = stage.updated;
    const auto& k = stage.k;
    const auto& v = stage.v;
    auto& score_bank = stage.score_bank;
    auto* pool = updated.paged.get();
    auto pending = paged_append(updated, k, v, past);
    const auto appends = std::span(&pending, 1);
    std::vector<Array> outputs(rows, Array(0.0f));
    std::array<std::optional<Array>, max_single_verify_rows> selected_rows;
    const auto attend_dense = [&](const Array& q, const Array& keys, const Array& values) {
        ++qsa_native::counts.dense_rows;
        const auto out = mx::fast::scaled_dot_product_attention(
            mx::expand_dims(mx::transpose(q, {1, 0, 2}), 0), mx::expand_dims(keys, 0),
            mx::expand_dims(values, 0), scale, -1, "");
        return mx::transpose(mx::squeeze(out, 0), {1, 0, 2});
    };
    // Row r reads the blocks complete at its own end. The last row reads the whole bank.
    const auto row_blocks = [&](int r) { return r == rows - 1 ? score_bank->shape(0) : stage.blocks[r]; };
    if (past + 1 > pair_dense_limit && qsa_singleton::selector_enabled()) {
        if (!score_bank) {
            score_bank = index_score_keys(updated);
        }
        const bool wide = rows > 2 && qsa_block_keys::wide_rows_enabled() && qsa_singleton::pair_enabled();
        const bool score_four = wide && qsa_block_keys::wide_scores_available(*score_bank);
        std::vector<Array> packed_groups;
        std::optional<Array> packed_all;
        bool selected_all = false;
        if (rows >= 4 && rows % 2 == 0 && rows <= max_single_verify_rows && score_four) {
            std::vector<int> blocks(rows), tails(rows);
            for (int r = 0; r < rows; ++r) {
                blocks[r] = row_blocks(r);
                tails[r] = past + r + 1 - block_size * blocks[r];
            }
            Array q_all = [&] {
                if (stage.batch_index_q) {
                    return *stage.batch_index_q;
                }
                std::vector<Array> queries;
                queries.reserve(rows);
                for (int r = 0; r < rows; ++r) {
                    queries.push_back(*stage.prepared[r]->index_q);
                }
                return mx::concatenate(std::move(queries), 0);
            }();
            const std::array<Array, 1> banks{*score_bank};
            if (auto group = qsa_block_keys::tokens(q_all, banks, blocks, tails, rows)) {
                for (int r = 0; r < rows; ++r) {
                    selected_rows[r] = std::move(group->rows[r]);
                }
                packed_all = std::move(group->packed);
                selected_all = true;
            }
        }
        for (int r = 0; !selected_all && r + 1 < rows;) {
            if (score_four && r + 4 <= rows) {
                std::array<int, 4> blocks, tails;
                for (int j = 0; j < 4; ++j) {
                    blocks[j] = row_blocks(r + j);
                    tails[j] = past + r + j + 1 - block_size * blocks[j];
                }
                Array q4 = [&] {
                    if (stage.batch_index_q) {
                        return mx::slice(*stage.batch_index_q, {r, 0, 0}, {r + 4, index_heads, index_head_dim});
                    }
                    std::vector<Array> queries;
                    queries.reserve(4);
                    for (int j = 0; j < 4; ++j) {
                        queries.push_back(*stage.prepared[r + j]->index_q);
                    }
                    return mx::concatenate(queries, 0);
                }();
                const std::array<Array, 1> banks{*score_bank};
                if (auto group = qsa_block_keys::tokens(q4, banks, blocks, tails, 4)) {
                    for (int j = 0; j < 4; ++j) {
                        selected_rows[r + j] = std::move(group->rows[j]);
                    }
                    packed_groups.push_back(std::move(group->packed));
                    r += 4;
                    continue;
                }
            }
            auto queries = stage.batch_index_q
                ? mx::slice(*stage.batch_index_q, {r, 0, 0}, {r + 2, index_heads, index_head_dim})
                : mx::concatenate({*stage.prepared[r]->index_q, *stage.prepared[r + 1]->index_q}, 0);
            if (auto pair = qsa_singleton::pair_tokens(queries, *score_bank, {row_blocks(r), row_blocks(r + 1)},
                                                       {past + r + 1, past + r + 2})) {
                selected_rows[r] = std::move((*pair)[0]);
                selected_rows[r + 1] = std::move((*pair)[1]);
            }
            r += 2;
        }
        if (wide && std::all_of(selected_rows.begin(), selected_rows.begin() + rows,
                                [](const auto& selected) { return selected.has_value(); })) {
            std::vector<Array> queries;
            flash_batch_qsa::Tokens indices;
            for (int r = 0; r < rows; ++r) {
                queries.push_back(stage.prepared[r]->q);
                indices.push_back(*selected_rows[r]);
            }
            if (packed_all) {
                indices.packed = std::move(*packed_all);
            } else if (4 * packed_groups.size() == static_cast<size_t>(rows)) {
                indices.packed = packed_groups.size() == 1 ? packed_groups.front() : mx::concatenate(packed_groups, 0);
            }
            if (pool) flash_batch_qsa::remap_lanes(indices, appends, rows);
            const std::array<Array, 1> keys{pool ? pool->keys : k}, values{pool ? pool->values : v};
            if (auto out = flash_batch_qsa::attention_contiguous(
                    queries, keys, values, indices, rows,
                    indices.packed ? &*indices.packed : nullptr)) {
                qsa_singleton::selected_rows += rows;
                return rows_gate(stage, cache, {std::move(*out)});
            }
            if (pool) {
                for (int r = 0; r < rows; ++r) {
                    outputs[r] = selected_attention(queries[r], pool->keys, pool->values, indices[r]);
                }
                return rows_gate(stage, cache, std::move(outputs));
            }
        }
    }
    if (pool && rows == 2) {
        std::array<Array, 2> indices{Array(0), Array(0)};
        for (int r = 0; r < 2; ++r) {
            const int end = past + r + 1;
            if (end <= pair_dense_limit) {
                indices[r] = mx::arange(end);
                continue;
            }
            if (!selected_rows[r]) {
                if (!score_bank) score_bank = index_score_keys(updated);
                const int blocks = row_blocks(r);
                const auto bank = blocks == score_bank->shape(0)
                    ? *score_bank : mx::slice(*score_bank, {0, 0}, {blocks, index_head_dim});
                const auto& index_q = *stage.prepared[r]->index_q;
                if (qsa_singleton::selector_enabled()) {
                    selected_rows[r] = singleton_selection(index_q, bank, end);
                }
                if (!selected_rows[r]) {
                    ++qsa_native::counts.portable_sparse_rows;
                    indices[r] = sparse_selection(index_q, bank, end - 1, 0, 1).first;
                    continue;
                }
            }
            indices[r] = *selected_rows[r];
        }
        const auto mapped = pool->remap(std::span<const Array>(indices), past + 2, appends);
        for (int r = 0; r < 2; ++r) {
            const auto& q = stage.prepared[r]->q;
            if (past + r + 1 <= pair_dense_limit) {
                outputs[r] = attend_dense(q, mx::take(pool->keys, mapped[r], 1),
                                          mx::take(pool->values, mapped[r], 1));
            } else {
                outputs[r] = selected_attention(q, pool->keys, pool->values, mapped[r]);
            }
        }
        return rows_gate(stage, cache, std::move(outputs));
    }
    for (int r = 0; r < rows; ++r) {
        const int end = past + r + 1;
        const auto& row = *stage.prepared[r];
        auto keys = pool ? k : kv_prefix(k, end);
        auto values = pool ? v : kv_prefix(v, end);
        if (selected_rows[r]) {
            auto selected = pool ? pool->remap(*selected_rows[r], end, appends) : *selected_rows[r];
            outputs[r] = selected_attention(row.q, pool ? pool->keys : keys, pool ? pool->values : values, selected);
            if (pool) vf::async_eval(outputs[r]);
            continue;
        }
        if (end <= pair_dense_limit) {
            if (pool) std::tie(keys, values) = visible_kv(k, v, end, pool, appends);
            outputs[r] = attend_dense(row.q, keys, values);
            if (pool) vf::async_eval(outputs[r]);
            continue;
        }
        if (!score_bank) {
            // One mirror update covers every row. Each row reads its own block prefix.
            score_bank = index_score_keys(updated);
        }
        const int blocks = row_blocks(r);
        const auto index_keys = blocks == score_bank->shape(0)
            ? *score_bank : mx::slice(*score_bank, {0, 0}, {blocks, index_head_dim});
        auto singleton = qsa_singleton::selector_enabled()
            ? singleton_sparse(row.q, keys, values, *row.index_q, index_keys, end, 0, pool, appends)
            : std::nullopt;
        if (singleton) {
            outputs[r] = std::move(*singleton);
        } else {
            qsa_native::counts.portable_sparse_rows += 1;
            outputs[r] = sparse_rows(row.q, keys, values, *row.index_q, index_keys, end - 1, true, 0, pool, appends);
        }
    }
    return rows_gate(stage, cache, std::move(outputs));
}

// Verify 2 to 8 consecutive rows of one sequence (positions p .. p + rows - 1) in one QSA
// layer. Row r reproduces the one-token decode of `full_attention_state` at K/V length
// past + r: the same query preparation, the same dense or sparse route and the same index
// rows (blocks complete at its own end). `after_row(r, cache)` exposes the logical
// frontier for a savepoint. Paged K/V materializes when the selection is evaluated.
template<class AfterRow>
Array full_attention_rows(const Weights& weights, const std::string& prefix,
                          const attention_detail::FullInputs& input, const Array& positions,
                          AttentionCache& cache, const attention_detail::RotaryEmbedding& rotary,
                          bool reuse_kv, AfterRow&& after_row) {
    auto stage = rows_stage(weights, prefix, input, positions, cache, rotary, reuse_kv,
                            std::forward<AfterRow>(after_row));
    return rows_finish(stage, cache);
}

inline thread_local std::array<uint64_t, 5> pair_lane_layers{};
inline thread_local std::array<uint64_t, 5> wide_lane_layers{};

// W multi-row lanes (W * rows_per_lane rows, lane n at rows n * rows_per_lane .. (n + 1) * rows_per_lane - 1)
// in one QSA layer: every lane stages as `full_attention_rows`, then one batched selector and one batched
// indexed attention serve all lanes (each row bit-identical to its one-lane route). Returns
// [W * rows_per_lane, heads * 256], or nullopt before touching any cache when a lane is ineligible or not
// sparse in all rows.
template<class AfterRow>
std::optional<Array> full_attention_rows_lanes(const Weights& weights, const std::string& prefix,
                                               const attention_detail::FullInputs& input,
                                               const Array& positions, std::span<AttentionCache* const> caches,
                                               int rows_per_lane,
                                               const attention_detail::RotaryEmbedding& rotary, bool reuse_kv,
                                               AfterRow&& after_row) {
    using namespace attention_detail;
    const int width = static_cast<int>(caches.size());
    if (!flash_batch_qsa::enabled() || !qsa_singleton::selector_enabled() || !qsa_singleton::pair_enabled() ||
        width < 2 || width > flash_batch_qsa::max_lanes ||
        rows_per_lane < 2 || rows_per_lane > max_verify_rows || rows_per_lane % 2 != 0 ||
        width * rows_per_lane > max_trunk_batch_rows ||
        (rows_per_lane > 2 && !qsa_block_keys::wide_rows_enabled()) ||
        input.q.shape(0) != width * rows_per_lane ||
        positions.shape() != mx::Shape{width * rows_per_lane, 3}) {
        return std::nullopt;
    }
    for (const auto* cache : caches) {
        if (cache->kv_length + 1 <= pair_dense_limit) {
            return std::nullopt;
        }
    }
    const int total_rows = width * rows_per_lane;
    const int heads = query_heads_of(input.q);
    const auto index_proj = mx::reshape(input.index, {total_rows, index_heads + 1, index_head_dim});
    std::optional<std::vector<Array>> prep;
    if ((rows_per_lane > 2 || index_keys_lanes_enabled()) &&
        flash_qk_prep::enabled() && flash_batch_qk_prep::enabled()) {
        prep = flash_batch_qk_prep::run(
            mx::reshape(input.q, {total_rows, heads, 2 * full_head_dim}),
            mx::reshape(input.k, {total_rows, kv_heads, full_head_dim}), index_proj,
            positions, rotary.axes, rotary.inv_freq, rotary.yarn, rotary.attention_scale,
            weights.get(prefix + ".q_norm.weight"), weights.get(prefix + ".k_norm.weight"),
            weights.get(prefix + ".indexer.q_layernorm.weight"), caches.front()->qk_scales);
    }
    std::array<IndexFirstTail, 4> first_tails;
    std::array<int, 4> prior{};
    bool indexed = false;
    if (rows_per_lane == 2) {
        const auto raw = mx::squeeze(mx::slice(index_proj, {0, index_heads, 0},
                                               {total_rows, index_heads + 1, index_head_dim}), 1);
        for (int n = 0; n < width; ++n) {
            if (caches[n]->index_tail) prior[n] = caches[n]->index_tail->shape(0);
        }
        indexed = append_index_keys_lanes(weights, prefix + ".indexer", raw, positions,
                                          caches, 2, rotary, qsa_singleton::bank_enabled(),
                                          std::span(first_tails).first(width));
    }
    std::vector<RowStage> stages;
    stages.reserve(width);
    std::array<bool, flash_batch_qsa::max_lanes> committed{};
    struct RestoreCaches {
        std::span<AttentionCache* const> caches;
        std::vector<RowStage>& stages;
        std::array<bool, flash_batch_qsa::max_lanes>& committed;
        ~RestoreCaches() noexcept {
            for (size_t n = 0; n < stages.size(); ++n) {
                if (!committed[n] && !stages[n].updated.paged && stages[n].updated.keys) {
                    *caches[n] = std::move(stages[n].updated);
                }
            }
        }
    } restore_caches{caches, stages, committed};
    for (int n = 0; n < width; ++n) {
        const int first = n * rows_per_lane;
        stages.push_back(rows_stage(weights, prefix, input.segment(first, rows_per_lane),
                                    mx::slice(positions, {first, 0}, {first + rows_per_lane, 3}), *caches[n], rotary,
                                    reuse_kv, [&](int r, const AttentionCache& cache) { after_row(n, r, cache); },
                                    prep ? &*prep : nullptr, prep ? first : 0,
                                    indexed ? &first_tails[n] : nullptr, prior[n]));
    }
    std::vector<Array> index_queries, banks;
    std::vector<int> blocks, key_tokens;
    index_queries.reserve(width);
    banks.reserve(width);
    blocks.reserve(total_rows);
    key_tokens.reserve(total_rows);
    for (auto& stage : stages) {
        stage.score_bank = index_score_keys(stage.updated);
        if (stage.batch_index_q) {
            index_queries.push_back(*stage.batch_index_q);
        } else {
            std::vector<Array> row_iq;
            row_iq.reserve(rows_per_lane);
            for (int r = 0; r < rows_per_lane; ++r) {
                row_iq.push_back(*stage.prepared[r]->index_q);
            }
            index_queries.push_back(mx::concatenate(std::move(row_iq), 0));
        }
        banks.push_back(*stage.score_bank);
        for (int r = 0; r < rows_per_lane; ++r) {
            blocks.push_back(r == rows_per_lane - 1 ? stage.score_bank->shape(0) : stage.blocks[r]);
            key_tokens.push_back(stage.past + r + 1);
        }
    }
    auto selected = flash_batch_qsa::rows_tokens(
        prep ? (*prep)[2] : mx::concatenate(index_queries, 0),
        banks, blocks, key_tokens, rows_per_lane);
    if (!selected && qsa_singleton::pair_scores_qualified()) {
        std::vector<Array> scores;
        scores.reserve(width);
        for (int n = 0; n < width; ++n) {
            if (rows_per_lane == 2) {
                scores.push_back(qsa_singleton::pair_head_scores(index_queries[n], banks[n]));
            } else {
                const int full_bank_blocks = banks[n].shape(0);
                std::vector<Array> pair_chunks;
                pair_chunks.reserve(rows_per_lane / 2);
                for (int off = 0; off < rows_per_lane; off += 2) {
                    const int pair_max_blocks = std::max(
                        blocks[n * rows_per_lane + off], blocks[n * rows_per_lane + off + 1]);
                    auto q2 = mx::slice(index_queries[n], {off, 0, 0}, {off + 2, index_heads, index_head_dim});
                    auto pair_bank = pair_max_blocks == full_bank_blocks
                        ? banks[n]
                        : mx::slice(banks[n], {0, 0}, {pair_max_blocks, index_head_dim});
                    auto pair_scores = qsa_singleton::pair_head_scores(q2, pair_bank);
                    if (pair_max_blocks < full_bank_blocks) {
                        pair_scores = mx::concatenate(
                            {std::move(pair_scores),
                             mx::zeros({8, 1, full_bank_blocks - pair_max_blocks}, mx::float32)},
                            2);
                    }
                    pair_chunks.push_back(std::move(pair_scores));
                }
                scores.push_back(mx::concatenate(std::move(pair_chunks), 0));
            }
        }
        selected = flash_batch_qsa::rows_tokens(scores, blocks, key_tokens, rows_per_lane);
    }
    std::vector<Array> outputs;
    if (!selected) {
        outputs.reserve(width);
        for (int n = 0; n < width; ++n) {
            auto out = rows_finish(stages[n], *caches[n]);
            committed[n] = true;
            outputs.push_back(std::move(out));
        }
        return mx::concatenate(std::move(outputs), 0);
    }
    std::vector<Array> queries, keys, values;
    queries.reserve(total_rows);
    keys.reserve(width);
    values.reserve(width);
    for (auto& stage : stages) {
        keys.push_back(stage.k);
        values.push_back(stage.v);
        for (int r = 0; r < rows_per_lane; ++r) {
            queries.push_back(stage.prepared[r]->q);
        }
    }
    if (std::any_of(stages.begin(), stages.end(), [](const auto& stage) { return bool(stage.updated.paged); })) {
        std::vector<qsa_paged::Pool::Append> appends;
        appends.reserve(width);
        for (auto& stage : stages) {
            appends.push_back(paged_append(stage.updated, stage.k, stage.v, stage.past));
        }
        flash_batch_qsa::remap_lanes(*selected, appends, rows_per_lane);
    }
    for (int n = 0; n < width; ++n) {
        if (auto& pool = stages[n].updated.paged) {
            keys[n] = pool->keys;
            values[n] = pool->values;
        }
    }
    const auto record_layer = [&] {
        ++pair_lane_layers[width];
        if (rows_per_lane > 2) {
            ++wide_lane_layers[width];
        }
    };
    if (auto batched = flash_batch_qsa::attention_contiguous(
            queries, keys, values, *selected, rows_per_lane,
            selected->packed ? &*selected->packed : nullptr, prep ? &(*prep)[0] : nullptr)) {
        qsa_singleton::selected_rows += total_rows;
        if (auto gated = flash_batch_qsa::gate_output(*batched, input.q, stages.front().q_heads)) {
            bool any_paged = false;
            for (int n = 0; n < width; ++n) {
                *caches[n] = std::move(stages[n].updated);
                stages[n].updated.keys.reset();
                stages[n].updated.values.reset();
                committed[n] = true;
                any_paged = any_paged || bool(caches[n]->paged);
            }
            record_layer();
            if (any_paged) vf::async_eval(*gated);
            return *gated;
        }
        std::vector<Array> rows;
        rows.reserve(total_rows);
        for (int r = 0; r < total_rows; ++r) {
            rows.push_back(mx::slice(*batched, {r, 0, 0}, {r + 1, batched->shape(1), batched->shape(2)}));
        }
        outputs.reserve(width);
        for (int n = 0; n < width; ++n) {
            std::vector<Array> lane_rows(rows.begin() + n * rows_per_lane,
                                         rows.begin() + (n + 1) * rows_per_lane);
            auto out = rows_gate(stages[n], *caches[n], std::move(lane_rows));
            committed[n] = true;
            outputs.push_back(std::move(out));
        }
        record_layer();
        return mx::concatenate(std::move(outputs), 0);
    }
    std::vector<Array> rows;
    rows.reserve(total_rows);
    for (int r = 0; r < total_rows; ++r) {
        const int lane = r / rows_per_lane;
        const auto& stage = stages[lane];
        const int end = stage.past + r % rows_per_lane + 1;
        auto k = stage.updated.paged ? keys[lane] : kv_prefix(keys[lane], end);
        auto v = stage.updated.paged ? values[lane] : kv_prefix(values[lane], end);
        rows.push_back(selected_attention(queries[r], k, v, (*selected)[r]));
    }
    outputs.reserve(width);
    for (int n = 0; n < width; ++n) {
        std::vector<Array> lane_rows(rows.begin() + n * rows_per_lane,
                                     rows.begin() + (n + 1) * rows_per_lane);
        auto out = rows_gate(stages[n], *caches[n], std::move(lane_rows));
        committed[n] = true;
        outputs.push_back(std::move(out));
    }
    record_layer();
    return mx::concatenate(std::move(outputs), 0);
}

// W verify pairs (2W rows, lane n at rows 2n, 2n + 1) in one QSA layer.
template<class AfterFirst>
std::optional<Array> full_attention_pair_lanes(const Weights& weights, const std::string& prefix,
                                               const attention_detail::FullInputs& input,
                                               const Array& positions, std::span<AttentionCache* const> caches,
                                               const attention_detail::RotaryEmbedding& rotary, bool reuse_kv,
                                               AfterFirst&& after_first) {
    return full_attention_rows_lanes(
        weights, prefix, input, positions, caches, 2, rotary, reuse_kv,
        [&](int lane, int, const AttentionCache& cache) { after_first(lane, cache); });
}

}  // namespace vf::flash_mtp
