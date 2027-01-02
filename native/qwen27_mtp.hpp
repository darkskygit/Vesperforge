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

#include "flash_mtp.hpp"
#include "row_contiguous.hpp"
#include "stream_sync.hpp"
#include "qwen35.hpp"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <limits>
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

inline constexpr int shortlist_vocab = 248320;
inline constexpr int shortlist_a = 98304;
inline constexpr int shortlist_b = 148480;
// 248320 - 247936 = 384 (3 x 128) keeps all special tokens [248044, 248320) and 128-row alignment.
inline constexpr int shortlist_tail = 247936;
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
        const size_t skip = static_cast<size_t>(std::max<int64_t>(next_ - first, 0));
        next_ = std::max(next_, int64_t(first) + static_cast<int64_t>(tokens.size()));
        return tokens.subspan(std::min(skip, tokens.size()));
    }

    int64_t next_ = 0;
    DraftTier tier_ = DraftTier::full;
    uint8_t recent_ = 0, recent_a_ = 0, recent_b_ = 0;
    uint8_t run_a_ = 0, run_b_ = 0;
};

inline bool full_vocab_draft() {
    // Set VESPERFORGE_MTP_FULL_VOCAB=1 to bypass the shortlist and read the full vocabulary.
    const auto* setting = std::getenv("VESPERFORGE_MTP_FULL_VOCAB");
    return setting && std::string_view(setting) == "1";
}

inline bool shortlist_weights(const Weights& weights, const std::string& head) {
    if (full_vocab_draft() || weights.is_iq4_nl(head) || weights.has_fast(head) ||
        !weights.affine(head) || !weights.has(head + ".scales") || !weights.has(head + ".biases")) {
        return false;
    }
    const auto& w = weights.get(head + ".weight");
    const auto& s = weights.get(head + ".scales");
    const auto& b = weights.get(head + ".biases");
    return w.ndim() == 2 && w.shape(0) == shortlist_vocab && w.dtype() == mx::uint32 &&
           s.ndim() == 2 && s.shape(0) == shortlist_vocab &&
           s.shape() == b.shape() && s.dtype() == b.dtype() &&
           w.flags().row_contiguous && s.flags().row_contiguous && b.flags().row_contiguous;
}

inline Array shortlist_slice_project(const Weights& weights, const std::string& head,
                                     const Array& x, int first, int last,
                                     bool exact_lanes, bool allow_nax) {
    const auto slice = [first, last](const Array& tensor) {
        return mx::slice(tensor, {first, 0}, {last, tensor.shape(1)});
    };
    const auto& full_scales = weights.get(head + ".scales");
    auto w = slice(weights.get(head + ".weight"));
    auto s = slice(full_scales);
    auto b = slice(weights.get(head + ".biases"));
    const auto params = weights.quant(head);
    if (allow_nax) {
        const auto& context = precision::current();
        if (context.phase == precision::Phase::decode &&
            context.has(precision::c_verify_nax_qmv) && nax_verify_qmv::supported_group(params.group_size) &&
            weights.ensure_nax_verify_qmv_ready() &&
            weights.nax_finite_affine_scales.contains(full_scales.id())) {
            if (auto output = nax_verify_qmv::project(x, w, s, b, params.group_size,
                                                      params.bits, true)) {
                return *output;
            }
        }
    }
    if (!exact_lanes) {
        return mx::quantized_matmul(x, w, s, b, true, params.group_size, params.bits);
    }
    if (row_exact_qmv::enabled()) {
        if (auto shared = row_exact_qmv::project(x, w, s, b, params.group_size,
                                                 params.bits, weights.pair_exact_four)) {
            return *shared;
        }
    }
    auto lanes = mx::quantized_matmul(mx::expand_dims(x, 1), mx::expand_dims(w, 0),
                                      mx::expand_dims(s, 0), mx::expand_dims(b, 0), true,
                                      params.group_size, params.bits);
    return mx::squeeze(lanes, 1);
}

inline Array shortlist_argmax_rows(const Array& prefix, const Array& tail) {
    return flash_mtp::shortlist_argmax_rows_with_offset(
        prefix, tail, static_cast<uint32_t>(shortlist_tail));
}

inline Array shortlist_argmax(const Array& prefix, const Array& tail) {
    return mx::reshape(shortlist_argmax_rows(prefix, tail), {});
}

struct SampledDraft {
    Array q_probs;
    uint32_t token = 0;
    uint64_t abs_pos = 0;
};

struct State {
    Options options;
    qwen35::Cache kv;              // Only keys, values and length are used.
    DraftShortlist shortlist;
    std::optional<Array> pending;  // [1, hidden] head input of the newest trunk row.
    int32_t pending_position = 0;
    bool consumed = false;         // `pending` is already folded with its successor token.
    bool valid = true;             // False once the trunk advanced outside the MTP timeline.
    std::optional<SampledDraft> sampled_draft;
    Stats stats;

    void invalidate() {
        valid = false;
        pending.reset();
        shortlist = {};
        sampled_draft.reset();
    }
};

// Rows of one fold: head inputs, the following tokens and the hidden rows' positions.
struct Pairs {
    Array hidden;     // [rows, hidden] (or [rows - 1, hidden] when pending_hidden is set)
    Array tokens;     // [rows] uint32
    Array positions;  // [rows, 3] int32
    std::optional<Array> pending_hidden = std::nullopt;  // Optional [1, hidden] prefix row.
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

inline std::atomic<uint64_t>& fuse_norms_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t fuse_norms_dispatch_count() {
    return fuse_norms_dispatch_counter().load(std::memory_order_relaxed);
}

inline std::atomic<uint64_t>& fuse_norms_lanes_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t fuse_norms_lanes_dispatch_count() {
    return fuse_norms_lanes_dispatch_counter().load(std::memory_order_relaxed);
}

// Set VESPERFORGE_QWEN27_MTP_FUSED_FUSE_NORMS=0 to select the stock norm and concat path.
inline bool fuse_norms_enabled() {
    if (mx::default_device() != mx::Device::gpu) {
        return false;
    }
    const auto* value = std::getenv("VESPERFORGE_QWEN27_MTP_FUSED_FUSE_NORMS");
    return !value || std::string_view(value) != "0";
}

inline Array fuse_norms_stock(const Array& embedded, const Array& hidden,
                              const Array& enorm, const Array& hnorm, float eps) {
    return mx::concatenate({mx::fast::rms_norm(embedded, enorm, eps),
                            mx::fast::rms_norm(hidden, hnorm, eps)},
                           -1);
}

inline Array fuse_norms_bf16_launch(const Array& embedded, const Array& hidden,
                                    const Array& enorm, const Array& hnorm,
                                    float eps, int rows, int d, int tg) {
    static const auto kernel = vf::metal_kernel(
        "vf_qwen27_mtp_fuse_norms_bf16",
        {"embed", "hidden", "enorm", "hnorm", "params", "eps_buf"}, {"out"},
        R"metal(
        #pragma clang fp contract(off)
        const uint row = threadgroup_position_in_grid.x;
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint rows = uint(params[0]);
        const uint D = uint(params[1]);
        const uint TG = threads_per_threadgroup.x;
        if (row >= rows) return;

        const size_t base = size_t(row) * size_t(D);
        float4 ve[2];
        float4 vh[2];
        float acc_e = 0.0f;
        float acc_h = 0.0f;
        uint it = 0u;
        for (uint col = tid * 4u; col < D; col += TG * 4u, ++it) {
            const float4 ev = float4(*(const device packed_bfloat4*)(embed + base + size_t(col)));
            const float4 hv = float4(*(const device packed_bfloat4*)(hidden + base + size_t(col)));
            ve[it] = ev;
            vh[it] = hv;
            acc_e = metal::fma(ev.x, ev.x, acc_e);
            acc_e = metal::fma(ev.y, ev.y, acc_e);
            acc_e = metal::fma(ev.z, ev.z, acc_e);
            acc_e = metal::fma(ev.w, ev.w, acc_e);
            acc_h = metal::fma(hv.x, hv.x, acc_h);
            acc_h = metal::fma(hv.y, hv.y, acc_h);
            acc_h = metal::fma(hv.z, hv.z, acc_h);
            acc_h = metal::fma(hv.w, hv.w, acc_h);
        }
        acc_e = simd_sum(acc_e);
        acc_h = simd_sum(acc_h);
        threadgroup float sums_e[32];
        threadgroup float sums_h[32];
        threadgroup float inv_s[2];
        if (lane == 0u) {
            sums_e[sg] = acc_e;
            sums_h[sg] = acc_h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint num_sg = TG / 32u;
        if (sg == 0u) {
            const float te = simd_sum(lane < num_sg ? sums_e[lane] : 0.0f);
            const float th = simd_sum(lane < num_sg ? sums_h[lane] : 0.0f);
            if (lane == 0u) {
                inv_s[0] = metal::precise::rsqrt(te / float(D) + eps_buf[0]);
                inv_s[1] = metal::precise::rsqrt(th / float(D) + eps_buf[0]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_e = inv_s[0];
        const float inv_h = inv_s[1];
        const size_t obase = size_t(row) * size_t(2u * D);
        it = 0u;
        for (uint col = tid * 4u; col < D; col += TG * 4u, ++it) {
            const packed_bfloat4 we_bf = *(const device packed_bfloat4*)(enorm + size_t(col));
            const packed_bfloat4 wh_bf = *(const device packed_bfloat4*)(hnorm + size_t(col));
            const float4 ev = ve[it];
            const float4 hv = vh[it];
            packed_bfloat4 oe;
            packed_bfloat4 oh;
            oe.x = we_bf.x * bfloat16_t(ev.x * inv_e);
            oe.y = we_bf.y * bfloat16_t(ev.y * inv_e);
            oe.z = we_bf.z * bfloat16_t(ev.z * inv_e);
            oe.w = we_bf.w * bfloat16_t(ev.w * inv_e);
            oh.x = wh_bf.x * bfloat16_t(hv.x * inv_h);
            oh.y = wh_bf.y * bfloat16_t(hv.y * inv_h);
            oh.z = wh_bf.z * bfloat16_t(hv.z * inv_h);
            oh.w = wh_bf.w * bfloat16_t(hv.w * inv_h);
            *(device packed_bfloat4*)(out + obase + size_t(col)) = oe;
            *(device packed_bfloat4*)(out + obase + size_t(D) + size_t(col)) = oh;
        }
        )metal", "", true);
    const int32_t params[8] = {rows, d, 0, 0, 0, 0, 0, 0};
    const float eps_buf[8] = {eps, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    return kernel({embedded, hidden, enorm, hnorm,
                   Array(params, {8}, mx::int32), Array(eps_buf, {8}, mx::float32)},
                  {{rows, 2 * d}}, {mx::bfloat16},
                  {rows * tg, 1, 1}, {tg, 1, 1},
                  {}, std::nullopt, false, {})[0];
}

inline bool fuse_norms_1024_launches() {
    static const bool launched = vf::launches("Qwen27 MTP fuse norms 1024-thread", [] {
        Array z = mx::zeros({1, 4096}, mx::bfloat16);
        Array w = mx::ones({4096}, mx::bfloat16);
        Array out = fuse_norms_bf16_launch(z, z, w, w, attention_detail::eps, 1, 4096, 1024);
        mx::eval(out);
    });
    return launched;
}

inline Array fuse_norms_bf16(const Array& embedded, const Array& hidden,
                             const Array& enorm, const Array& hnorm, float eps) {
    if (fuse_norms_enabled() &&
        embedded.ndim() == 2 && hidden.ndim() == 2 &&
        embedded.shape() == hidden.shape() &&
        embedded.dtype() == mx::bfloat16 && hidden.dtype() == mx::bfloat16 &&
        enorm.dtype() == mx::bfloat16 && hnorm.dtype() == mx::bfloat16) {
        const int rows = embedded.shape(0);
        const int d = embedded.shape(1);
        const bool weight_ok = enorm.ndim() == 1 && hnorm.ndim() == 1 &&
            enorm.shape(0) == d && hnorm.shape(0) == d;
        if (rows >= 1 && weight_ok && d >= 8 && (d % 4) == 0 && d <= 8192) {
            const int tg = qwen35::residual_rms_norm_tg(d);
            const bool tg_ok = static_cast<size_t>(rows) * static_cast<size_t>(tg) <=
                static_cast<size_t>(std::numeric_limits<int>::max());
            const bool launch_ok = (tg <= 512 || fuse_norms_1024_launches()) &&
                (d <= 4096 || qwen35::residual_rms_norm_wide_qualified(d));
            if (tg_ok && launch_ok) {
                fuse_norms_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
                return fuse_norms_bf16_launch(embedded, hidden, enorm, hnorm, eps, rows, d, tg);
            }
        }
    }
    return fuse_norms_stock(embedded, hidden, enorm, hnorm, eps);
}

inline Array fuse_norms_bf16_lanes_launch(const Array& embedded,
                                          std::span<const Array> hiddens,
                                          const Array& enorm, const Array& hnorm,
                                          float eps, int rows, int d, int tg) {
    static const auto kernel = vf::metal_kernel(
        "vf_qwen27_mtp_fuse_norms_lanes_bf16",
        {"embed", "h0", "h1", "h2", "h3", "enorm", "hnorm", "params", "eps_buf", "bounds"},
        {"out"},
        R"metal(
        #pragma clang fp contract(off)
        const uint row = threadgroup_position_in_grid.y;
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint rows = uint(params[0]);
        const uint D = uint(params[1]);
        const uint TG = threads_per_threadgroup.x;
        if (row >= rows) return;

        const uint seg = row >= bounds[3] ? 3u
                       : row >= bounds[2] ? 2u
                       : row >= bounds[1] ? 1u : 0u;
        const size_t h_base = size_t(row - bounds[seg]) * size_t(D);
        const device bfloat16_t* h_src = seg == 0u ? h0
                                       : seg == 1u ? h1
                                       : seg == 2u ? h2 : h3;
        const size_t e_base = size_t(row) * size_t(D);
        float4 ve[2];
        float4 vh[2];
        float acc_e = 0.0f;
        float acc_h = 0.0f;
        uint it = 0u;
        for (uint col = tid * 4u; col < D; col += TG * 4u, ++it) {
            const float4 ev = float4(*(const device packed_bfloat4*)(embed + e_base + size_t(col)));
            const float4 hv = float4(*(const device packed_bfloat4*)(h_src + h_base + size_t(col)));
            ve[it] = ev;
            vh[it] = hv;
            acc_e = metal::fma(ev.x, ev.x, acc_e);
            acc_e = metal::fma(ev.y, ev.y, acc_e);
            acc_e = metal::fma(ev.z, ev.z, acc_e);
            acc_e = metal::fma(ev.w, ev.w, acc_e);
            acc_h = metal::fma(hv.x, hv.x, acc_h);
            acc_h = metal::fma(hv.y, hv.y, acc_h);
            acc_h = metal::fma(hv.z, hv.z, acc_h);
            acc_h = metal::fma(hv.w, hv.w, acc_h);
        }
        acc_e = simd_sum(acc_e);
        acc_h = simd_sum(acc_h);
        threadgroup float sums_e[32];
        threadgroup float sums_h[32];
        threadgroup float inv_s[2];
        if (lane == 0u) {
            sums_e[sg] = acc_e;
            sums_h[sg] = acc_h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint num_sg = TG / 32u;
        if (sg == 0u) {
            const float te = simd_sum(lane < num_sg ? sums_e[lane] : 0.0f);
            const float th = simd_sum(lane < num_sg ? sums_h[lane] : 0.0f);
            if (lane == 0u) {
                inv_s[0] = metal::precise::rsqrt(te / float(D) + eps_buf[0]);
                inv_s[1] = metal::precise::rsqrt(th / float(D) + eps_buf[0]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_e = inv_s[0];
        const float inv_h = inv_s[1];
        const size_t obase = size_t(row) * size_t(2u * D);
        it = 0u;
        for (uint col = tid * 4u; col < D; col += TG * 4u, ++it) {
            const packed_bfloat4 we_bf = *(const device packed_bfloat4*)(enorm + size_t(col));
            const packed_bfloat4 wh_bf = *(const device packed_bfloat4*)(hnorm + size_t(col));
            const float4 ev = ve[it];
            const float4 hv = vh[it];
            packed_bfloat4 oe;
            packed_bfloat4 oh;
            oe.x = we_bf.x * bfloat16_t(ev.x * inv_e);
            oe.y = we_bf.y * bfloat16_t(ev.y * inv_e);
            oe.z = we_bf.z * bfloat16_t(ev.z * inv_e);
            oe.w = we_bf.w * bfloat16_t(ev.w * inv_e);
            oh.x = wh_bf.x * bfloat16_t(hv.x * inv_h);
            oh.y = wh_bf.y * bfloat16_t(hv.y * inv_h);
            oh.z = wh_bf.z * bfloat16_t(hv.z * inv_h);
            oh.w = wh_bf.w * bfloat16_t(hv.w * inv_h);
            *(device packed_bfloat4*)(out + obase + size_t(col)) = oe;
            *(device packed_bfloat4*)(out + obase + size_t(D) + size_t(col)) = oh;
        }
        )metal", "", true);
    const int32_t params[8] = {rows, d, 0, 0, 0, 0, 0, 0};
    const float eps_buf[8] = {eps, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t bounds[8] = {0u, static_cast<uint32_t>(rows), static_cast<uint32_t>(rows),
                          static_cast<uint32_t>(rows), 0u, 0u, 0u, 0u};
    uint32_t cursor = 0u;
    for (size_t i = 0; i < hiddens.size(); ++i) {
        bounds[i] = cursor;
        cursor += static_cast<uint32_t>(hiddens[i].shape(0));
    }
    const Array& h0 = hiddens[0];
    const Array& h1 = hiddens.size() > 1 ? hiddens[1] : h0;
    const Array& h2 = hiddens.size() > 2 ? hiddens[2] : h0;
    const Array& h3 = hiddens.size() > 3 ? hiddens[3] : h0;
    return kernel({embedded, h0, h1, h2, h3, enorm, hnorm,
                   Array(params, {8}, mx::int32), Array(eps_buf, {8}, mx::float32),
                   Array(bounds, {8}, mx::uint32)},
                  {{rows, 2 * d}}, {mx::bfloat16},
                  {tg, rows, 1}, {tg, 1, 1},
                  {}, std::nullopt, false, {})[0];
}

inline bool fuse_norms_lanes_1024_launches() {
    static const bool launched = vf::launches("Qwen27 MTP fuse norms lanes 1024-thread", [] {
        Array z = mx::zeros({2, 4096}, mx::bfloat16);
        Array h = mx::zeros({1, 4096}, mx::bfloat16);
        Array w = mx::ones({4096}, mx::bfloat16);
        const std::array<Array, 2> segs{h, h};
        Array out = fuse_norms_bf16_lanes_launch(z, segs, w, w, attention_detail::eps, 2, 4096, 1024);
        mx::eval(out);
    });
    return launched;
}

inline Array fuse_norms_bf16_lanes(const Array& embedded, std::span<const Array> hiddens,
                                   const Array& enorm, const Array& hnorm, float eps) {
    if (hiddens.size() == 1) {
        return fuse_norms_bf16(embedded, hiddens[0], enorm, hnorm, eps);
    }
    if (fuse_norms_enabled() &&
        hiddens.size() >= 2 && hiddens.size() <= 4 &&
        embedded.ndim() == 2 && embedded.dtype() == mx::bfloat16 &&
        enorm.dtype() == mx::bfloat16 && hnorm.dtype() == mx::bfloat16) {
        const int rows = embedded.shape(0);
        const int d = embedded.shape(1);
        const bool weight_ok = enorm.ndim() == 1 && hnorm.ndim() == 1 &&
            enorm.shape(0) == d && hnorm.shape(0) == d;
        size_t total_rows = 0;
        bool segs_ok = rows >= 1 && weight_ok && d >= 8 && (d % 4) == 0 && d <= 8192;
        for (const auto& h : hiddens) {
            if (!segs_ok) break;
            if (h.ndim() != 2 || h.dtype() != mx::bfloat16 ||
                h.shape(0) < 1 || h.shape(1) != d) {
                segs_ok = false;
                break;
            }
            total_rows += static_cast<size_t>(h.shape(0));
        }
        if (segs_ok && total_rows == static_cast<size_t>(rows) &&
            total_rows <= static_cast<size_t>(std::numeric_limits<int>::max())) {
            const int tg = qwen35::residual_rms_norm_tg(d);
            const bool launch_ok = (tg <= 512 || fuse_norms_lanes_1024_launches()) &&
                (d <= 4096 || qwen35::residual_rms_norm_wide_qualified(d));
            if (launch_ok) {
                fuse_norms_lanes_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
                return fuse_norms_bf16_lanes_launch(embedded, hiddens, enorm, hnorm, eps, rows, d, tg);
            }
        }
    }
    std::vector<Array> owned(hiddens.begin(), hiddens.end());
    Array h_all = mx::concatenate(std::move(owned), 0);
    return fuse_norms_bf16(embedded, h_all, enorm, hnorm, eps);
}

inline Array fuse(const Weights& weights, const Layout& layout, const Pairs& pairs) {
    auto embedded = weights.embedding(pairs.tokens, std::string(layout.embedding));
    const auto& enorm = weights.get(name(layout.root, "pre_fc_norm_embedding.weight"));
    const auto& hnorm = weights.get(name(layout.root, "pre_fc_norm_hidden.weight"));
    Array joined = [&] {
        if (pairs.pending_hidden) {
            auto p = pairs.pending_hidden->dtype() == embedded.dtype()
                ? *pairs.pending_hidden : mx::astype(*pairs.pending_hidden, embedded.dtype());
            auto h = pairs.hidden.dtype() == embedded.dtype()
                ? pairs.hidden : mx::astype(pairs.hidden, embedded.dtype());
            const std::array<Array, 2> segs{std::move(p), std::move(h)};
            return fuse_norms_bf16_lanes(embedded, segs, enorm, hnorm, attention_detail::eps);
        }
        auto hidden = pairs.hidden.dtype() == embedded.dtype()
            ? pairs.hidden : mx::astype(pairs.hidden, embedded.dtype());
        return fuse_norms_bf16(embedded, hidden, enorm, hnorm, attention_detail::eps);
    }();
    return weights.linear(joined, name(layout.root, "fc"));
}

struct Folded {
    Array fused;  // [rows, hidden] residual input
    Array input;  // [rows, hidden] after input_layernorm
};

inline std::atomic<uint64_t>& k_norm_rope_transpose_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t k_norm_rope_transpose_dispatch_count() {
    return k_norm_rope_transpose_dispatch_counter().load(std::memory_order_relaxed);
}

// Set VESPERFORGE_QWEN27_MTP_FUSED_K_ROPE=0 to select the stock K norm, RoPE, and transpose path.
inline bool k_norm_rope_transpose_enabled() {
    if (mx::default_device() != mx::Device::gpu) {
        return false;
    }
    const auto* value = std::getenv("VESPERFORGE_QWEN27_MTP_FUSED_K_ROPE");
    return !value || std::string_view(value) != "0";
}

inline Array k_norm_rope_transpose_stock(const Array& keys, const Array& k_norm_w,
                                         const Array& positions,
                                         const attention_detail::RotaryEmbedding& rotary) {
    using namespace qwen35;
    const int count = keys.shape(0);
    auto k = mx::reshape(keys, {count, kv_heads, head_dim});
    k = attention_detail::rope(mx::fast::rms_norm(k, k_norm_w, attention_detail::eps),
                               positions, rotary);
    return mx::transpose(k, {1, 0, 2});
}

inline Array k_norm_rope_transpose_bf16_launch(const Array& keys, const Array& k_norm_w,
                                               const Array& positions,
                                               const attention_detail::RotaryEmbedding& rotary) {
    using namespace qwen35;
    static_assert(attention_detail::RotaryEmbedding::dim <= head_dim);
    static_assert(attention_detail::RotaryEmbedding::half == 32);
    static const auto kernel = vf::metal_kernel(
        "vf_qwen27_mtp_k_norm_rope_transpose_bf16",
        {"k_in", "k_weight", "positions", "axes", "inv_freq", "params", "fparams"},
        {"k_out"},
        R"metal(
        #pragma clang fp reassociate(off)
        #pragma clang fp contract(off)
        constexpr uint KH = 4u, D = 256u;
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

        const packed_bfloat4 wb = *(const device packed_bfloat4*)(k_weight + size_t(base));
        const bfloat16_t n0 = wb.x * bfloat16_t(vf.x * inv);
        const bfloat16_t n1 = wb.y * bfloat16_t(vf.y * inv);
        const bfloat16_t n2 = wb.z * bfloat16_t(vf.z * inv);
        const bfloat16_t n3 = wb.w * bfloat16_t(vf.w * inv);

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
        attention_detail::eps,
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
                  {{kv_heads, rows, head_dim}}, {mx::bfloat16},
                  {head_dim / 4, kv_heads, rows}, {head_dim / 4, 1, 1},
                  {{"YARN", rotary.yarn ? 1 : 0}}, std::nullopt, false, {})[0];
}

inline Array k_norm_rope_transpose(const Array& keys, const Array& k_norm_w,
                                   const Array& positions,
                                   const attention_detail::RotaryEmbedding& rotary) {
    using namespace qwen35;
    const int rows = keys.ndim() == 2 ? keys.shape(0) : 0;
    const bool shape_ok = rows >= 1 &&
        static_cast<size_t>(rows) <=
            static_cast<size_t>(std::numeric_limits<int>::max()) / static_cast<size_t>(kv_heads * head_dim) &&
        keys.ndim() == 2 && keys.shape(1) == kv_heads * head_dim && keys.dtype() == mx::bfloat16 &&
        k_norm_w.ndim() == 1 && k_norm_w.shape(0) == head_dim && k_norm_w.dtype() == mx::bfloat16 &&
        positions.ndim() == 2 && positions.shape(0) == rows && positions.shape(1) == 3 &&
        positions.dtype() == mx::int32 &&
        rotary.axes.ndim() == 1 && rotary.axes.shape(0) == attention_detail::RotaryEmbedding::half &&
        rotary.axes.dtype() == mx::int32 &&
        rotary.inv_freq.ndim() == 1 && rotary.inv_freq.shape(0) == attention_detail::RotaryEmbedding::half &&
        rotary.inv_freq.dtype() == mx::float32;
    if (shape_ok && k_norm_rope_transpose_enabled()) {
        k_norm_rope_transpose_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
        return k_norm_rope_transpose_bf16_launch(keys, k_norm_w, positions, rotary);
    }
    return k_norm_rope_transpose_stock(keys, k_norm_w, positions, rotary);
}

// Append the projected K/V of every pair with a single slice_update per buffer.
inline void append_projected(const Weights& weights, const std::string& attn,
                             const attention_detail::RotaryEmbedding& rotary, State& state,
                             const Array& keys, const Array& values, const Array& positions) {
    using namespace qwen35;
    const int count = keys.shape(0);
    auto k_hm = k_norm_rope_transpose(keys, weights.get(name(attn, "k_norm.weight")),
                                      positions, rotary);
    auto v = mx::reshape(values, {count, kv_heads, head_dim});
    append_kv(state.kv.keys, k_hm, state.kv.length, state.kv.max_capacity);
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

inline std::atomic<uint64_t>& q_norm_rope_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t q_norm_rope_dispatch_count() {
    return q_norm_rope_dispatch_counter().load(std::memory_order_relaxed);
}

// Set VESPERFORGE_QWEN27_MTP_FUSED_Q_ROPE=0 to select the stock Q split, norm, and RoPE path.
inline bool q_norm_rope_enabled() {
    if (mx::default_device() != mx::Device::gpu) {
        return false;
    }
    const auto* value = std::getenv("VESPERFORGE_QWEN27_MTP_FUSED_Q_ROPE");
    return !value || std::string_view(value) != "0";
}

inline Array q_norm_rope_stock(const Array& qg, const Array& q_norm_w,
                               const Array& positions,
                               const attention_detail::RotaryEmbedding& rotary) {
    using namespace qwen35;
    const int rows = qg.shape(0);
    auto parts = mx::split(mx::reshape(qg, {rows, query_heads, 2 * head_dim}), 2, -1);
    auto q = attention_detail::rope(mx::fast::rms_norm(parts[0], q_norm_w, attention_detail::eps),
                                    positions, rotary);
    return mx::expand_dims(q, 2);
}

inline Array q_norm_rope_bf16_launch(const Array& qg, const Array& q_norm_w,
                                     const Array& positions,
                                     const attention_detail::RotaryEmbedding& rotary) {
    using namespace qwen35;
    static_assert(attention_detail::RotaryEmbedding::dim <= head_dim);
    static_assert(attention_detail::RotaryEmbedding::half == 32);
    static const auto kernel = vf::metal_kernel(
        "vf_qwen27_mtp_q_norm_rope_bf16",
        {"qg_in", "q_weight", "positions", "axes", "inv_freq", "params", "fparams"},
        {"q_out"},
        R"metal(
        #pragma clang fp reassociate(off)
        #pragma clang fp contract(off)
        constexpr uint QH = 24u, D = 256u;
        const uint lid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint h = threadgroup_position_in_grid.y;
        const uint row = threadgroup_position_in_grid.z;
        const uint rows = uint(params[0]);
        if (row >= rows || h >= QH) return;

        const size_t q_off = (size_t(row) * QH + size_t(h)) * (2u * D);
        const uint base = lid * 4u;
        const float4 vf = float4(*(const device packed_bfloat4*)(qg_in + q_off + size_t(base)));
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

        const packed_bfloat4 wb = *(const device packed_bfloat4*)(q_weight + size_t(base));
        const bfloat16_t n0 = wb.x * bfloat16_t(vf.x * inv);
        const bfloat16_t n1 = wb.y * bfloat16_t(vf.y * inv);
        const bfloat16_t n2 = wb.z * bfloat16_t(vf.z * inv);
        const bfloat16_t n3 = wb.w * bfloat16_t(vf.w * inv);

        const size_t dst_off = (size_t(row) * QH + size_t(h)) * D + size_t(base);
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
            *(device packed_bfloat4*)(q_out + dst_off) = packed_bfloat4(res[0], res[1], res[2], res[3]);
        } else {
            *(device packed_bfloat4*)(q_out + dst_off) = packed_bfloat4(n0, n1, n2, n3);
        }
        )metal", "", true);

    const int rows = qg.shape(0);
    const int32_t params[8] = {rows, 0, 0, 0, 0, 0, 0, 0};
    const float fparams[8] = {
        attention_detail::eps,
        rotary.yarn ? rotary.attention_scale : 1.0f,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
    };
    return kernel({qg, q_norm_w, positions, rotary.axes, rotary.inv_freq,
                   Array(params, {8}, mx::int32), Array(fparams, {8}, mx::float32)},
                  {{rows, query_heads, 1, head_dim}}, {mx::bfloat16},
                  {head_dim / 4, query_heads, rows}, {head_dim / 4, 1, 1},
                  {{"YARN", rotary.yarn ? 1 : 0}}, std::nullopt, false, {})[0];
}

inline Array q_norm_rope(const Array& qg, const Array& q_norm_w,
                         const Array& positions,
                         const attention_detail::RotaryEmbedding& rotary) {
    using namespace qwen35;
    const int rows = qg.ndim() == 2 ? qg.shape(0) : 0;
    const bool shape_ok = rows >= 1 &&
        static_cast<size_t>(rows) <=
            static_cast<size_t>(std::numeric_limits<int>::max()) / static_cast<size_t>(2 * query_width) &&
        qg.ndim() == 2 && qg.shape(1) == 2 * query_width && qg.dtype() == mx::bfloat16 &&
        q_norm_w.ndim() == 1 && q_norm_w.shape(0) == head_dim && q_norm_w.dtype() == mx::bfloat16 &&
        positions.ndim() == 2 && positions.shape(0) == rows && positions.shape(1) == 3 &&
        positions.dtype() == mx::int32 &&
        rotary.axes.ndim() == 1 && rotary.axes.shape(0) == attention_detail::RotaryEmbedding::half &&
        rotary.axes.dtype() == mx::int32 &&
        rotary.inv_freq.ndim() == 1 && rotary.inv_freq.shape(0) == attention_detail::RotaryEmbedding::half &&
        rotary.inv_freq.dtype() == mx::float32 &&
        is_known_row_contiguous(qg) && is_known_row_contiguous(q_norm_w);
    if (shape_ok && q_norm_rope_enabled()) {
        q_norm_rope_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
        return q_norm_rope_bf16_launch(qg, q_norm_w, positions, rotary);
    }
    return q_norm_rope_stock(qg, q_norm_w, positions, rotary);
}

inline Array attend_projected(const Weights& weights, const std::string& attn,
                              const attention_detail::RotaryEmbedding& rotary,
                              const State& state, const Array& qg, const Array& position) {
    using namespace qwen35;
    auto q = q_norm_rope(qg, weights.get(name(attn, "q_norm.weight")), position, rotary);
    const int length = state.kv.length;
    auto keys = mx::slice(*state.kv.keys, {0, 0, 0}, {kv_heads, length, head_dim});
    auto values = mx::slice(*state.kv.values, {0, 0, 0}, {kv_heads, length, head_dim});
    auto attended = mx::fast::scaled_dot_product_attention(
        q, mx::expand_dims(keys, 0), mx::expand_dims(values, 0), 1.0f / 16.0f, -1, "");
    return full_gate_output(sdpa_to_blhd(attended, 1), qg, /*head_major=*/false);
}

// Head post-norm hidden state for the newest folded pair. Earlier rows only contribute K/V.
inline Array draft_hidden(const Weights& weights, const Layout& layout,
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
    auto [h, feed] = qwen35::residual_rms_norm_bf16(
        fused, weights.linear(gated, name(attn, "o_proj")),
        weights.get(name(layout.layer, "post_attention_layernorm.weight")),
        attention_detail::eps);

    const auto mlp = name(layout.layer, "mlp");
    auto gate = weights.linear(feed, name(mlp, "gate_proj"));
    auto up = weights.linear(feed, name(mlp, "up_proj"));
    auto [final_h, out] = qwen35::residual_rms_norm_bf16(
        h, weights.linear(qwen35::swiglu_exact(gate, up), name(mlp, "down_proj")),
        weights.get(name(layout.root, "norm.weight")),
        attention_detail::eps);
    (void)final_h;
    return out;
}

// Head logits for the newest folded pair. Earlier rows only contribute K/V.
inline Array draft_scores(const Weights& weights, const Layout& layout,
                          const attention_detail::RotaryEmbedding& rotary, State& state,
                          const Pairs& pairs) {
    auto out = draft_hidden(weights, layout, rotary, state, pairs);

    const std::string head(layout.head);
    const int vocab = weights.projection_rows(head);
    const int keep = state.options.draft_vocab > 0 ? std::min(state.options.draft_vocab, vocab) : vocab;
    if (keep == vocab) {
        return weights.linear(out, head);
    }
    if (weights.packed_projection(head) || weights.global_scale(head)) {
        return mx::slice(weights.linear(out, head), {0, 0}, {out.shape(0), keep});
    }
    const auto& weight = weights.get(head + ".weight");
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
                   const Pairs& pairs, DraftTier tier = DraftTier::full) {
    if (!state.valid) {
        throw std::logic_error("MTP head timeline is invalid");
    }
    const int count = pairs.hidden.shape(0);
    const std::string head(layout.head);
    if (state.options.draft_vocab == 0 && tier != DraftTier::full &&
        shortlist_weights(weights, head)) {
        auto out = draft_hidden(weights, layout, rotary, state, pairs);
        if (out.dtype() == weights.get(head + ".scales").dtype()) {
            const int end = tier == DraftTier::a ? shortlist_a : shortlist_b;
            // Prefix uses NAX when active. The 384-row tail stays on scalar/row_exact_qmv to avoid split-K tax.
            auto prefix = shortlist_slice_project(weights, head, out, 0, end, false, true);
            auto tail = shortlist_slice_project(weights, head, out, shortlist_tail,
                                                shortlist_vocab, false, false);
            state.stats.draft_rows += count;
            ++state.stats.drafts;
            return shortlist_argmax(prefix, tail);
        }
        auto scores = weights.linear(out, head);
        state.stats.draft_rows += count;
        ++state.stats.drafts;
        return mx::astype(mx::argmax(mx::reshape(scores, {-1}), 0), mx::uint32);
    }
    auto scores = draft_scores(weights, layout, rotary, state, pairs);
    state.stats.draft_rows += count;
    ++state.stats.drafts;
    return mx::astype(mx::argmax(mx::reshape(scores, {-1}), 0), mx::uint32);
}

// Fold `pairs` and return full-vocabulary draft logits [1, V] for sampled drafting.
inline Array draft_full_scores(const Weights& weights, const Layout& layout,
                               const attention_detail::RotaryEmbedding& rotary, State& state,
                               const Pairs& pairs) {
    if (!state.valid) {
        throw std::logic_error("MTP head timeline is invalid");
    }
    const int count = pairs.hidden.shape(0);
    auto out = draft_hidden(weights, layout, rotary, state, pairs);
    auto scores = weights.linear(out, std::string(layout.head));
    state.stats.draft_rows += count;
    ++state.stats.drafts;
    return scores;
}

struct DraftLane {
    State* state;
    Pairs pairs;
    DraftTier tier = DraftTier::full;
};

// Gated attention output [lanes, query_width] for the newest row of each lane. `qg` holds one
// projected query and gate row per lane, and each lane attends over its own K/V length.
inline Array attend_draft_lanes(const Weights& weights, const std::string& attn,
                                const attention_detail::RotaryEmbedding& rotary,
                                std::span<const DraftLane> lanes, const Array& qg) {
    using namespace qwen35;
    std::vector<Array> last_positions;
    last_positions.reserve(lanes.size());
    for (const auto& lane : lanes) {
        const int last = lane.pairs.positions.shape(0) - 1;
        last_positions.push_back(mx::slice(lane.pairs.positions, {last, 0}, {last + 1, 3}));
    }
    auto q_all = q_norm_rope(
        qg, weights.get(name(attn, "q_norm.weight")),
        last_positions.size() == 1 ? std::move(last_positions[0])
                                   : mx::concatenate(std::move(last_positions), 0),
        rotary);
    const auto& context = precision::current();
    const auto width = lanes.size();
    if (context.phase == precision::Phase::decode && context.has(precision::c_verify_nax_sdpa) &&
        width > 0 && width <= qwen27_pair_sdpa::max_lanes) {
        std::array<const Array*, qwen27_pair_sdpa::max_lanes> ks{}, vs{};
        std::array<int, qwen27_pair_sdpa::max_lanes> pasts{};
        for (size_t n = 0; n < width; ++n) {
            const auto& kv = lanes[n].state->kv;
            ks[n] = kv.keys ? &*kv.keys : nullptr;
            vs[n] = kv.values ? &*kv.values : nullptr;
            pasts[n] = kv.length - 1;
        }
        if (auto gated = qwen27_pair_sdpa::attend_gated_rows_batch(
                mx::squeeze(q_all, 2), qg, {ks.data(), width}, {vs.data(), width},
                {pasts.data(), width}, 1)) {
            return std::move(*gated);
        }
    }
    std::vector<Array> sdpa_outs;
    sdpa_outs.reserve(lanes.size());
    for (int n = 0; n < static_cast<int>(lanes.size()); ++n) {
        const auto& state = *lanes[n].state;
        const int length = state.kv.length;
        auto q_lane = lanes.size() == 1
            ? q_all
            : mx::slice(q_all, {n, 0, 0, 0}, {n + 1, query_heads, 1, head_dim});
        auto keys = mx::slice(*state.kv.keys, {0, 0, 0}, {kv_heads, length, head_dim});
        auto values = mx::slice(*state.kv.values, {0, 0, 0}, {kv_heads, length, head_dim});
        auto attended = mx::fast::scaled_dot_product_attention(
            q_lane, mx::expand_dims(keys, 0), mx::expand_dims(values, 0), 1.0f / 16.0f, -1, "");
        sdpa_outs.push_back(sdpa_to_blhd(attended, 1));
    }
    if (sdpa_outs.size() == 1) {
        return full_gate_output(sdpa_outs[0], qg, /*head_major=*/false);
    }
    if (sdpa_outs.size() <= qwen27_pair_sdpa::max_lanes && full_gate_lanes_available()) {
        return full_gate_output_lanes(sdpa_outs, qg, /*head_major=*/false);
    }
    return full_gate_output(mx::concatenate(std::move(sdpa_outs), 0), qg, /*head_major=*/false);
}

// Set VESPERFORGE_QWEN27_MTP_FOLD_BATCH=0 to fall back to 3D quantized_matmul
// and per-lane k_norm_rope_transpose in draft_lanes for A/B checks.
inline bool fold_batch_enabled() {
    const auto* value = std::getenv("VESPERFORGE_QWEN27_MTP_FOLD_BATCH");
    return !value || std::string_view(value) != "0";
}

inline Array draft_hidden_lanes(const Weights& weights, const Layout& layout,
                                const attention_detail::RotaryEmbedding& rotary,
                                std::span<const DraftLane> lanes) {
    using namespace qwen35;
    const auto exact = [&](const Array& input, const std::string& projection) {
        return weights.linear(input, projection, true);
    };

    std::vector<Array> hidden, tokens, all_positions;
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
            all_positions.push_back(pairs.positions);
        }
    }

    const bool fold_batch = fold_batch_enabled();
    // MLX stock affine M=2 and M=1 can round differently. Batch the accepted
    // pairs with the original matrix height so the serial head KV stays exact.
    // Single-row groups read quantized weights once via row_exact_qmv.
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
            if (fold_batch && height == 1 && quantized && !global) {
                outputs.push_back(exact(packed, projection));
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
        return outputs.size() == 1 ? std::move(outputs[0])
                                   : mx::concatenate(std::move(outputs), 0);
    };

    auto embedded = weights.embedding(tokens.size() == 1
                                          ? std::move(tokens[0])
                                          : mx::concatenate(std::move(tokens), 0),
                                      std::string(layout.embedding));
    for (auto& h : hidden) {
        if (h.dtype() != embedded.dtype()) {
            h = mx::astype(std::move(h), embedded.dtype());
        }
    }
    auto joined = fuse_norms_bf16_lanes(
        embedded, hidden,
        weights.get(name(layout.root, "pre_fc_norm_embedding.weight")),
        weights.get(name(layout.root, "pre_fc_norm_hidden.weight")),
        attention_detail::eps);
    auto fused = project_fold(joined, name(layout.root, "fc"));
    auto input = norm(weights, fused, layout.layer, "input_layernorm.weight");
    const auto attn = name(layout.layer, "self_attn");
    auto k = project_fold(input, name(attn, "k_proj"));
    auto v = project_fold(input, name(attn, "v_proj"));
    std::vector<Array> last_fused, last_input;
    last_fused.reserve(lanes.size());
    last_input.reserve(lanes.size());
    if (fold_batch) {
        auto pos_cat = all_positions.size() == 1
            ? std::move(all_positions[0])
            : mx::concatenate(std::move(all_positions), 0);
        auto k_hm_all = k_norm_rope_transpose(
            k, weights.get(name(attn, "k_norm.weight")), pos_cat, rotary);
        for (size_t n = 0; n < lanes.size(); ++n) {
            const auto& lane = lanes[n];
            const int offset = offsets[n];
            auto& state = *lane.state;
            const int count = lane.pairs.hidden.shape(0);
            const int end = offset + count;
            append_kv(state.kv.keys,
                      mx::slice(k_hm_all, {0, offset, 0}, {kv_heads, end, head_dim}),
                      state.kv.length, state.kv.max_capacity);
            // Keep V as a zero-copy strided transpose view directly into append_kv.
            auto v_lane = mx::reshape(rows(v, offset, end), {count, kv_heads, head_dim});
            append_kv(state.kv.values, mx::transpose(v_lane, {1, 0, 2}),
                      state.kv.length, state.kv.max_capacity);
            state.kv.length += count;
            state.stats.draft_rows += count;
            ++state.stats.drafts;

            last_fused.push_back(rows(fused, end - 1, end));
            last_input.push_back(rows(input, end - 1, end));
        }
    } else {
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
    }

    const auto& context = precision::current();
    const bool use_packed = context.phase == precision::Phase::decode &&
        context.has(precision::c_verify_nax_sdpa) &&
        counts[0] == static_cast<int>(lanes.size());
    const auto newest = [use_packed](const Array& packed, std::vector<Array>& last) {
        return use_packed ? packed : mx::concatenate(std::move(last), 0);
    };
    auto qg = exact(newest(input, last_input), name(attn, "q_proj"));
    auto gated_all = attend_draft_lanes(weights, attn, rotary, lanes, qg);

    auto [h_attn, feed] = qwen35::residual_rms_norm_bf16(
        newest(fused, last_fused),
        exact(gated_all, name(attn, "o_proj")),
        weights.get(name(layout.layer, "post_attention_layernorm.weight")),
        attention_detail::eps);
    const auto mlp = name(layout.layer, "mlp");
    auto gate = exact(feed, name(mlp, "gate_proj"));
    auto up = exact(feed, name(mlp, "up_proj"));
    auto [h_mlp, out] = qwen35::residual_rms_norm_bf16(
        h_attn, exact(qwen35::swiglu_exact(gate, up), name(mlp, "down_proj")),
        weights.get(name(layout.root, "norm.weight")),
        attention_detail::eps);
    (void)h_mlp;
    return out;
}

// Fold batched pairs and return full-vocabulary draft logits [W, V] for sampled drafting.
inline Array draft_full_scores_lanes(const Weights& weights, const Layout& layout,
                                     const attention_detail::RotaryEmbedding& rotary,
                                     std::span<const DraftLane> lanes) {
    auto out = draft_hidden_lanes(weights, layout, rotary, lanes);
    return weights.linear(out, std::string(layout.head), true);
}

inline Array draft_lanes(const Weights& weights, const Layout& layout,
                         const attention_detail::RotaryEmbedding& rotary,
                         std::span<const DraftLane> lanes) {
    const auto exact = [&](const Array& input, const std::string& projection) {
        return weights.linear(input, projection, true);
    };
    auto out = draft_hidden_lanes(weights, layout, rotary, lanes);

    const auto head = std::string(layout.head);
    const int vocab = weights.projection_rows(head);
    const bool any_draft_vocab = std::any_of(lanes.begin(), lanes.end(), [](const DraftLane& lane) {
        return lane.state->options.draft_vocab > 0;
    });
    if (!any_draft_vocab && shortlist_weights(weights, head) &&
        out.dtype() == weights.get(head + ".scales").dtype()) {
        auto min_tier = DraftTier::full;
        auto max_tier = DraftTier::a;
        for (const auto& lane : lanes) {
            if (lane.tier < min_tier) min_tier = lane.tier;
            if (lane.tier > max_tier) max_tier = lane.tier;
        }
        if (max_tier != DraftTier::full) {
            const int max_end = max_tier == DraftTier::a ? shortlist_a : shortlist_b;
            auto prefix = shortlist_slice_project(weights, head, out, 0, max_end, true, true);
            auto tail = shortlist_slice_project(weights, head, out, shortlist_tail,
                                                shortlist_vocab, true, false);
            if (min_tier == max_tier) {
                return shortlist_argmax_rows(prefix, tail);
            }
            std::vector<Array> proposals;
            proposals.reserve(lanes.size());
            for (int n = 0; n < static_cast<int>(lanes.size()); ++n) {
                const int end = lanes[n].tier == DraftTier::a ? shortlist_a : shortlist_b;
                proposals.push_back(shortlist_argmax_rows(
                    mx::slice(prefix, {n, 0}, {n + 1, end}),
                    mx::slice(tail, {n, 0}, {n + 1, tail.shape(1)})));
            }
            return mx::concatenate(std::move(proposals), 0);
        }
        if (min_tier != DraftTier::full) {
            auto scores = exact(out, head);
            auto tail = shortlist_slice_project(weights, head, out, shortlist_tail,
                                                shortlist_vocab, true, false);
            std::vector<Array> proposals;
            proposals.reserve(lanes.size());
            for (int n = 0; n < static_cast<int>(lanes.size()); ++n) {
                if (lanes[n].tier == DraftTier::full) {
                    proposals.push_back(mx::astype(
                        mx::argmax(mx::slice(scores, {n, 0}, {n + 1, vocab}), 1), mx::uint32));
                } else {
                    const int end = lanes[n].tier == DraftTier::a ? shortlist_a : shortlist_b;
                    proposals.push_back(shortlist_argmax_rows(
                        mx::slice(scores, {n, 0}, {n + 1, end}),
                        mx::slice(tail, {n, 0}, {n + 1, tail.shape(1)})));
                }
            }
            return mx::concatenate(std::move(proposals), 0);
        }
    }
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
        if (weights.packed_projection(head) || weights.global_scale(head)) {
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
        auto head_positions = count > 1
            ? mx::concatenate({Array(first, {1, 3}, mx::int32),
                               mx::slice(positions, {0, 0}, {count - 1, 3})}, 0)
            : Array(first, {1, 3}, mx::int32);
        if (count > 1) {
            pairs.emplace(Pairs{rows(hidden, 0, count - 1), tokens, std::move(head_positions),
                                *state.pending});
        } else {
            pairs.emplace(Pairs{*state.pending, tokens, std::move(head_positions)});
        }
    } else if (count > 1) {
        pairs.emplace(Pairs{rows(hidden, 0, count - 1), mx::slice(tokens, {1}, {count}),
                            mx::slice(positions, {0, 0}, {count - 1, 3})});
    }
    if (pairs) {
        append(weights, layout, rotary, state, *pairs);
        state.stats.folded_rows += pairs->tokens.shape(0);
    }
    state.pending = own_row(hidden, count - 1);
    state.pending_position = last_position;
    state.consumed = false;
    std::vector<Array> roots;
    retain(roots, state);
    vf::async_eval(std::move(roots));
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
