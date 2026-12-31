#pragma once

// Built-in NextN Multi-Token Prediction (MTP, layer L = num_hidden_layers):
// - eh_proj fusion of RMSNorm(emb) and RMSNorm(trunk_hidden)
// - Shifted token embeddings paired with the preceding trunk hidden row
// - Gated-MLA (with FP8 tail-block g_proj support) + 512-expert MoE
// - Shared trunk word_embeddings and lm_head
// - cache_prefix KV-only alignment, 0-ULP greedy verify, and rs_replay rollback

#include "bailing_head.hpp"
#include "bailing_kda.hpp"
#include "bailing_mla.hpp"
#include "bailing_moe.hpp"
#include "bailing_quant.hpp"
#include "bailing_state.hpp"
#include "glm_mmap_embed.hpp"
#include "row_contiguous.hpp"

#include <mlx/mlx.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace vf::bailing {

struct EmbeddingTable {
    const Array* resident;
    const glm_mmap_embed::Source* streamed;
    int vocab_size;
};

inline Array lookup_embeddings(EmbeddingTable table, std::span<const int32_t> tokens) {
    for (auto id : tokens) {
        if (id < 0 || id >= table.vocab_size) {
            throw std::out_of_range("token ID exceeds Bailing embedding vocabulary");
        }
    }
    if (table.streamed) {
        return glm_mmap_embed::lookup(*table.streamed,
            {reinterpret_cast<const uint32_t*>(tokens.data()), tokens.size()}, table.vocab_size);
    }
    Array ids(tokens.data(), {static_cast<int>(tokens.size())}, mx::int32);
    return mx::take(*table.resident, ids, 0);
}

struct MtpLayerWeights {
    Array enorm;                    // [D] BF16
    Array hnorm;                    // [D] BF16
    Array final_layernorm;          // [D] BF16
    LinearWeight eh_proj;           // [D, 2 * D] BF16 spine
    Array input_layernorm;          // [D] BF16
    Array post_attention_layernorm; // [D] BF16
    MlaLayerWeights mla;            // Gated-MLA (g_proj may be FP8 single tail block)
    MoeLayerWeights moe;            // 512 routed experts + 1 shared expert

    MtpLayerWeights()
        : enorm(Array(0.0f)),
          hnorm(Array(0.0f)),
          final_layernorm(Array(0.0f)),
          input_layernorm(Array(0.0f)),
          post_attention_layernorm(Array(0.0f)) {}

    size_t nbytes() const {
        return enorm.nbytes() + hnorm.nbytes() + final_layernorm.nbytes() +
               eh_proj.nbytes() + input_layernorm.nbytes() +
               post_attention_layernorm.nbytes() + mla.nbytes() + moe.nbytes();
    }
};

struct MtpDraftResult {
    int32_t draft_token = 0;
};

// Each group reduces a vocabulary tile. Long rows then reduce only the tile
// summaries. The result contains the argmax and finite flag for each row.
inline Array mtp_logit_readout(const Array& logits) {
    static const auto kernel = vf::metal_kernel(
        "vf_bailing_mtp_logit_readout", {"input", "params"}, {"result"},
        R"metal(
        const uint count = params[0];
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint tid = thread_index_in_threadgroup;
        const uint row = threadgroup_position_in_grid.x;
        const uint tile = threadgroup_position_in_grid.y;
        threadgroup float maxima[8];
        threadgroup uint indices[8];
        threadgroup uint errors[8];
        float best = -INFINITY;
        uint id = UINT_MAX;
        uint invalid = 0;
        const uint start = tile * TILE;
        const uint end = min(start + TILE, count);
        for (uint i = start + tid; i < end; i += 256) {
            float value;
            uint index = i;
            if constexpr (PARTIALS) {
                const size_t src = (size_t(row) * count + i) * 3;
                value = as_type<float>(input[src]);
                index = input[src + 1];
                invalid |= uint(input[src + 2]);
            } else {
                value = input[size_t(row) * count + i];
                if ((as_type<uint>(value) & 0x7f800000u) == 0x7f800000u) {
                    invalid = 1;
                    continue;
                }
            }
            if (value > best || (value == best && index < id)) {
                best = value;
                id = index;
            }
        }
        const float maximum = simd_max(best);
        const uint index = simd_min(best == maximum ? id : UINT_MAX);
        const uint any_invalid = simd_max(invalid);
        if (lane == 0) {
            maxima[sg] = maximum;
            indices[sg] = index;
            errors[sg] = any_invalid;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            best = lane < 8 ? maxima[lane] : -INFINITY;
            const float top = simd_max(best);
            const uint winner = simd_min(lane < 8 && best == top ? indices[lane] : UINT_MAX);
            const uint bad = simd_max(lane < 8 ? errors[lane] : 0u);
            if (lane == 0) {
                if constexpr (FINAL) {
                    result[row * 2] = winner;
                    result[row * 2 + 1] = bad == 0;
                } else {
                    const uint tiles = threadgroups_per_grid.y;
                    const size_t dst = (size_t(row) * tiles + tile) * 3;
                    result[dst] = as_type<uint>(top);
                    result[dst + 1] = winner;
                    result[dst + 2] = bad;
                }
            }
        }
        )metal");
    constexpr int tile_width = 2048;
    const int rows = logits.shape(0);
    const int width = logits.shape(1);
    const int tiles = (width - 1) / tile_width + 1;
    const auto reduce = [&](const Array& input, int count, int tile, int groups, bool partials, bool final) {
        const auto shape = final ? mx::Shape{rows, 2} : mx::Shape{rows, groups, 3};
        const std::array<uint32_t, 8> params{static_cast<uint32_t>(count), 0, 0, 0, 0, 0, 0, 0};
        return kernel({input, Array(params.data(), {8}, mx::uint32)},
                      {shape}, {mx::uint32}, {rows * 256, groups, 1}, {256, 1, 1},
                      {{"TILE", tile}, {"PARTIALS", partials}, {"FINAL", final}},
                      std::nullopt, false, {})[0];
    };
    auto out = reduce(logits, width, tile_width, tiles, false, tiles == 1);
    return tiles == 1 ? out : reduce(out, tiles, tiles, 1, true, true);
}

struct MtpVerifyResult {
    int accepted_drafts = 0;
    int kept_inputs = 0;
    std::vector<int32_t> argmax;
    std::vector<int32_t> emitted;
};

inline std::atomic<uint64_t>& bailing_mtp_dual_norm_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t bailing_mtp_dual_norm_dispatch_count() {
    return bailing_mtp_dual_norm_dispatch_counter().load(std::memory_order_relaxed);
}

// Set VESPERFORGE_BAILING_MTP_DUAL_NORM=0 to select stock separate RMSNorm and concat.
inline bool bailing_mtp_dual_norm_enabled() {
    const char* env = std::getenv("VESPERFORGE_BAILING_MTP_DUAL_NORM");
    return !(env && std::string_view(env) == "0");
}

struct MtpPrefixKvLane {
    PagedLatentKvPool* mtp_kv = nullptr;
    Array trunk_hiddens{0.0f};
    std::span<const int32_t> token_ids;
    int start_pos = 0;
    std::optional<Array> previous_hidden = std::nullopt;

    Array joined_hiddens() const {
        return previous_hidden ? mx::concatenate({*previous_hidden, trunk_hiddens}, 0) : trunk_hiddens;
    }
};

inline Array mtp_dual_rms_norm_concat_kernel(const Array& emb, const Array& enorm,
                                             const Array& h, const Array& hnorm, float eps,
                                             std::span<const MtpPrefixKvLane> lanes = {},
                                             mx::StreamOrDevice stream = {}) {
    const auto make_kernel = [](bool cohort) {
        std::vector<std::string> inputs{"emb", "enorm", "h", "hnorm", "eps_buf"};
        if (cohort) {
            inputs.insert(inputs.end(), {"h1", "h2", "h3", "prev0", "prev1", "prev2", "prev3", "bounds"});
        }
        return vf::metal_kernel(
            cohort ? "vf_bailing_mtp_dual_rms_norm_cohort" : "vf_bailing_mtp_dual_rms_norm_concat",
            inputs, {"out"}, R"metal(
        #pragma clang fp reassociate(off)
        #pragma clang fp contract(off)
        const uint row = threadgroup_position_in_grid.y;
        const uint half_id = threadgroup_position_in_grid.x;
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint D = uint(emb_shape[1]);
        const uint TG = threads_per_threadgroup.x;
        const device bfloat16_t* src = emb + size_t(row) * D;
        )metal" + (cohort ? std::string(R"metal(
        if (half_id == 1u) {
            const uint segment = row >= bounds[6] ? 3 : row >= bounds[4] ? 2 : row >= bounds[2] ? 1 : 0;
            const uint local = row - bounds[2 * segment];
            const uint has_previous = bounds[2 * segment + 1];
            if (has_previous && local == 0u) {
                src = segment == 0 ? prev0 : segment == 1 ? prev1 : segment == 2 ? prev2 : prev3;
            } else {
                const device bfloat16_t* raw = segment == 0 ? h : segment == 1 ? h1 : segment == 2 ? h2 : h3;
                src = raw + size_t(local - has_previous) * D;
            }
        }
        )metal") : std::string(R"metal(
        if (half_id == 1u) src = h + size_t(row) * D;
        )metal")) + R"metal(
        const size_t dst_base = (size_t(row) * 2ul + half_id) * D;

        float4 vals[4];
        float acc = 0.0f;
        uint it = 0u;
        for (uint col = tid * 4u; col < D; col += TG * 4u, ++it) {
            const float4 v = float4(*(const device packed_bfloat4*)(src + col));
            vals[it] = v;
            const float4 sq = v * v;
            acc = (((acc + sq.x) + sq.y) + sq.z) + sq.w;
        }

        acc = simd_sum(acc);
        threadgroup float sg_sums[32];
        if (lane == 0u) {
            sg_sums[sg] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint num_sg = TG / 32u;
        if (sg == 0u) {
            float s = (lane < num_sg) ? sg_sums[lane] : 0.0f;
            s = simd_sum(s);
            if (lane == 0u) {
                sg_sums[0] = metal::precise::rsqrt(s * (1.0f / float(D)) + eps_buf[0]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv = sg_sums[0];
        it = 0u;
        for (uint col = tid * 4u; col < D; col += TG * 4u, ++it) {
            float4 wv;
            if (half_id == 0u) {
                if constexpr (E_F32) wv = float4(*(const device packed_float4*)(enorm + col));
                else wv = float4(*(const device packed_bfloat4*)(enorm + col));
            } else {
                if constexpr (H_F32) wv = float4(*(const device packed_float4*)(hnorm + col));
                else wv = float4(*(const device packed_bfloat4*)(hnorm + col));
            }
            const float4 o = (vals[it] * inv) * wv;
            *(device packed_bfloat4*)(out + dst_base + col) =
                packed_bfloat4(bfloat16_t(o.x), bfloat16_t(o.y), bfloat16_t(o.z), bfloat16_t(o.w));
        }
        )metal", "", false);
    };
    static const auto single_kernel = make_kernel(false);
    static const auto cohort_kernel = make_kernel(true);
    const bool cohort = !lanes.empty();
    const auto& kernel = cohort ? cohort_kernel : single_kernel;
    const int rows = emb.shape(0);
    const int d = emb.shape(1);
    const int tg = bailing_rms_norm_metal_tg(d);
    const std::array<float, 8> epsilon{eps};
    std::vector<Array> inputs{emb, enorm, h, hnorm, Array(epsilon.data(), {8}, mx::float32)};
    if (cohort) {
        for (size_t i = 1; i < 4; ++i) {
            inputs.push_back(i < lanes.size() && lanes[i].trunk_hiddens.size() ? lanes[i].trunk_hiddens : emb);
        }
        std::array<uint32_t, 8> bounds{};
        uint32_t start = 0;
        for (size_t i = 0; i < 4; ++i) {
            bounds[2 * i] = start;
            if (i < lanes.size()) {
                bounds[2 * i + 1] = lanes[i].previous_hidden.has_value();
                inputs.push_back(lanes[i].previous_hidden.value_or(emb));
                start += static_cast<uint32_t>(lanes[i].token_ids.size());
            } else {
                inputs.push_back(emb);
            }
        }
        inputs.emplace_back(bounds.data(), mx::Shape{8}, mx::uint32);
    }
    return kernel(inputs, {{rows, 2 * d}}, {mx::bfloat16}, {2 * tg, rows, 1}, {tg, 1, 1},
                  {{"E_F32", enorm.dtype() == mx::float32}, {"H_F32", hnorm.dtype() == mx::float32}},
                  std::nullopt, false, stream)[0];
}

inline bool mtp_dual_rms_norm_concat_supported(const Array& emb, const Array& enorm,
                                               const Array& hnorm) {
    const auto valid_weight = [&](const Array& weight) {
        return (weight.dtype() == mx::bfloat16 || weight.dtype() == mx::float32) &&
               weight.ndim() == 1 && weight.shape(0) == emb.shape(1) &&
               vf::is_known_row_contiguous(weight);
    };
    return bailing_fused_ops_enabled() && bailing_mtp_dual_norm_enabled() &&
           mx::default_device() == mx::Device::gpu && emb.dtype() == mx::bfloat16 &&
           emb.ndim() == 2 && emb.shape(0) > 0 && bailing_rms_norm_metal_dim_supported(emb.shape(1)) &&
           vf::is_known_row_contiguous(emb) && valid_weight(enorm) && valid_weight(hnorm);
}

inline bool mtp_dual_rms_norm_concat_launches(mx::Dtype e_dtype, mx::Dtype h_dtype,
                                              bool cohort, int d) {
    if (bailing_rms_norm_metal_tg(d) <= 512) return true;
    const auto probe = [](mx::Dtype e_type, mx::Dtype h_type, bool batched) {
        return vf::launches("Bailing MTP dual RMSNorm 1024-thread", [=] {
            const auto stream = vf::new_stream(mx::Device::gpu);
            struct Drain {
                mx::Stream stream;
                ~Drain() {
                    try { mx::synchronize(stream); } catch (...) {}
                }
            } drain{stream};
            const auto z = mx::zeros({2, 4096}, mx::bfloat16, stream);
            const auto raw = mx::zeros({1, 4096}, mx::bfloat16, stream);
            const auto e = mx::ones({4096}, e_type, stream);
            const auto h = mx::ones({4096}, h_type, stream);
            const std::array<int32_t, 1> token{};
            const std::array<MtpPrefixKvLane, 2> lanes{{{nullptr, raw, token}, {nullptr, raw, token}}};
            mx::eval(mtp_dual_rms_norm_concat_kernel(z, e, batched ? raw : z, h, 1e-6f,
                batched ? std::span<const MtpPrefixKvLane>(lanes) : std::span<const MtpPrefixKvLane>{},
                stream));
        });
    };
    const size_t slot = (e_dtype == mx::float32 ? 2u : 0u) + (h_dtype == mx::float32 ? 1u : 0u) +
                        (cohort ? 4u : 0u);
    static std::array<std::once_flag, 8> flags;
    static std::array<bool, 8> supported{};
    std::call_once(flags[slot], [&] { supported[slot] = probe(e_dtype, h_dtype, cohort); });
    return supported[slot];
}

inline Array mtp_dual_rms_norm_concat(const Array& emb, const Array& enorm,
                                      const Array& h, const Array& hnorm, float eps) {
    if (mtp_dual_rms_norm_concat_supported(emb, enorm, hnorm) &&
        h.dtype() == mx::bfloat16 && emb.shape() == h.shape() &&
        vf::is_known_row_contiguous(h) &&
        mtp_dual_rms_norm_concat_launches(enorm.dtype(), hnorm.dtype(), false, emb.shape(1))) {
        bailing_mtp_dual_norm_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
        return mtp_dual_rms_norm_concat_kernel(emb, enorm, h, hnorm, eps);
    }
    Array e_n = rms_norm(emb, enorm, eps);
    Array h_n = rms_norm(h, hnorm, eps);
    return mx::concatenate({e_n, h_n}, -1);
}

inline Array mtp_dual_rms_norm_concat_cohort(const Array& emb, const Array& enorm, const Array& hnorm,
                                             float eps, std::span<const MtpPrefixKvLane> lanes) {
    const auto valid_hidden = [](const Array& h) {
        return h.dtype() == mx::bfloat16 && vf::is_known_row_contiguous(h);
    };
    if (mtp_dual_rms_norm_concat_supported(emb, enorm, hnorm) &&
        mtp_dual_rms_norm_concat_launches(enorm.dtype(), hnorm.dtype(), true, emb.shape(1)) &&
        std::all_of(lanes.begin(), lanes.end(), [&](const auto& lane) {
            return (!lane.trunk_hiddens.size() || valid_hidden(lane.trunk_hiddens)) &&
                   (!lane.previous_hidden || valid_hidden(*lane.previous_hidden));
        })) {
        const auto& h = lanes.front().trunk_hiddens;
        bailing_mtp_dual_norm_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
        return mtp_dual_rms_norm_concat_kernel(emb, enorm, h.size() ? h : emb, hnorm, eps, lanes);
    }
    std::vector<Array> hidden_parts;
    hidden_parts.reserve(lanes.size());
    for (const auto& lane : lanes) hidden_parts.push_back(lane.joined_hiddens());
    return mtp_dual_rms_norm_concat(emb, enorm, mx::concatenate(hidden_parts, 0), hnorm, eps);
}

// Fuse token embedding and trunk hidden state via eh_proj.
inline Array mtp_embed_fuse(EmbeddingTable word_embeddings, int32_t token_id,
                            const Array& trunk_hidden,
                            const MtpLayerWeights& mtp,
                            const BailingV3Config& config) {
    const int hidden_size = config.hidden_size;
    Array emb = lookup_embeddings(word_embeddings, {&token_id, 1});
    Array h = trunk_hidden.ndim() == 1
        ? mx::reshape(trunk_hidden, {1, hidden_size})
        : trunk_hidden;

    Array cat = mtp_dual_rms_norm_concat(emb, mtp.enorm, h, mtp.hnorm, config.rms_norm_eps);
    return linear_project(cat, mtp.eh_proj, true);
}

// Each prefix row pairs a trunk hidden state with the next input token.
inline Array mtp_embed_fuse_batch(EmbeddingTable word_embeddings,
                                  std::span<const int32_t> token_ids,
                                  const Array& trunk_hiddens,
                                  const MtpLayerWeights& mtp,
                                  const BailingV3Config& config,
                                  bool exact_lanes = true) {
    const int seq_len = static_cast<int>(token_ids.size());
    if (seq_len <= 0 || trunk_hiddens.shape(0) != seq_len) {
        throw std::invalid_argument("mtp_embed_fuse_batch token and hidden count mismatch");
    }
    Array emb = lookup_embeddings(word_embeddings, token_ids);

    Array cat = mtp_dual_rms_norm_concat(emb, mtp.enorm, trunk_hiddens, mtp.hnorm, config.rms_norm_eps);
    return linear_project(cat, mtp.eh_proj, exact_lanes);
}

// KV-only prefix catch-up for the NextN MTP layer:
// computes eh_proj -> input_layernorm -> kv_a_proj_with_mqa -> kv_a_layernorm + RoPE
// and appends [c_kv, k_pe] to mtp_kv, skipping Q, attention, dense, and 512-expert MoE.
inline void mtp_cache_prefix_kv_only(EmbeddingTable word_embeddings,
                                     const MtpLayerWeights& mtp,
                                     PagedLatentKvPool& mtp_kv,
                                     const Array& trunk_hiddens,
                                     std::span<const int32_t> token_ids,
                                     int start_pos,
                                     const BailingV3Config& config,
                                     bool exact_lanes = true) {
    const int seq_len = static_cast<int>(token_ids.size());
    if (seq_len <= 0) {
        return;
    }
    if (mtp_kv.length() > start_pos) {
        mtp_kv.truncate(start_pos);
    }

    Array x = mtp_embed_fuse_batch(word_embeddings, token_ids, trunk_hiddens, mtp, config, exact_lanes);
    Array u = rms_norm(x, mtp.input_layernorm, config.rms_norm_eps);
    Array kv_a = linear_project(u, mtp.mla.kv_a_proj_with_mqa, exact_lanes);
    auto [c_kv, k_pe_rot] = mla_kv_prep_fused(kv_a, mtp.mla.kv_a_layernorm, start_pos, config);
    mtp_kv.append(c_kv, k_pe_rot);
}

inline std::atomic<uint64_t>& bailing_mtp_prefix_kv_batch_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t bailing_mtp_prefix_kv_batch_dispatch_count() {
    return bailing_mtp_prefix_kv_batch_dispatch_counter().load(std::memory_order_relaxed);
}

// Set VESPERFORGE_BAILING_MTP_PREFIX_KV_BATCH=0 to select per-lane NextN prefix KV updates.
inline bool bailing_mtp_prefix_kv_batch_enabled() {
    const char* env = std::getenv("VESPERFORGE_BAILING_MTP_PREFIX_KV_BATCH");
    return !(env && std::string_view(env) == "0");
}

// Batched KV-only prefix catch-up across 2..4 active lanes: reads eh_proj and
// kv_a_proj_with_mqa once across all active lanes, prepares latent KV with
// multi-span RoPE, and appends each lane's slice into its own MTP KV pool.
inline void mtp_cache_prefix_kv_batch(EmbeddingTable word_embeddings,
                                      const MtpLayerWeights& mtp,
                                      std::span<const MtpPrefixKvLane> lanes,
                                      const BailingV3Config& config,
                                      bool exact_lanes = true) {
    if (lanes.empty()) {
        return;
    }
    int total_rows = 0;
    for (const auto& lane : lanes) {
        if (!lane.mtp_kv) {
            throw std::invalid_argument("mtp_cache_prefix_kv_batch lane has null KV pool");
        }
        const int seq_len = static_cast<int>(lane.token_ids.size());
        if (seq_len <= 0 || lane.trunk_hiddens.ndim() != 2 ||
            lane.trunk_hiddens.shape(0) != seq_len - lane.previous_hidden.has_value() ||
            (lane.previous_hidden && lane.previous_hidden->shape() != mx::Shape{1, config.hidden_size}) ||
            lane.trunk_hiddens.shape(1) != config.hidden_size) {
            throw std::invalid_argument("mtp_cache_prefix_kv_batch lane shape mismatch");
        }
        total_rows += seq_len;
    }

    if (lanes.size() == 1 || lanes.size() > 4 || !bailing_mtp_prefix_kv_batch_enabled()) {
        for (const auto& lane : lanes) {
            mtp_cache_prefix_kv_only(word_embeddings, mtp, *lane.mtp_kv, lane.joined_hiddens(),
                                     lane.token_ids, lane.start_pos, config, exact_lanes);
        }
        return;
    }

    std::vector<int32_t> flat_tokens;
    std::array<MlaRopeSpan, 4> spans{};
    flat_tokens.reserve(static_cast<size_t>(total_rows));
    int end_row = 0;
    for (size_t i = 0; i < lanes.size(); ++i) {
        if (lanes[i].mtp_kv->length() > lanes[i].start_pos) {
            lanes[i].mtp_kv->truncate(lanes[i].start_pos);
        }
        flat_tokens.insert(flat_tokens.end(), lanes[i].token_ids.begin(), lanes[i].token_ids.end());
        end_row += static_cast<int>(lanes[i].token_ids.size());
        spans[i] = {end_row, lanes[i].start_pos};
    }

    bailing_mtp_prefix_kv_batch_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
    Array emb = lookup_embeddings(word_embeddings, flat_tokens);
    Array cat = mtp_dual_rms_norm_concat_cohort(emb, mtp.enorm, mtp.hnorm, config.rms_norm_eps, lanes);
    Array x = linear_project(cat, mtp.eh_proj, exact_lanes);
    Array u = rms_norm(x, mtp.input_layernorm, config.rms_norm_eps);
    Array kv_a = linear_project(u, mtp.mla.kv_a_proj_with_mqa, exact_lanes);
    const std::span<const MlaRopeSpan> span_view(spans.data(), lanes.size());
    auto [c_kv_all, k_pe_rot_all] =
        mla_kv_prep_spans_fused(kv_a, mtp.mla.kv_a_layernorm, span_view, config);

    const int r_kv = config.kv_lora_rank;
    const int rope_dim = config.qk_rope_dim;
    int begin = 0;
    for (size_t i = 0; i < lanes.size(); ++i) {
        const int end = spans[i].end_row;
        Array c_kv = mx::slice(c_kv_all, {begin, 0}, {end, r_kv});
        Array k_pe = mx::slice(k_pe_rot_all, {begin, 0}, {end, rope_dim});
        lanes[i].mtp_kv->append(c_kv, k_pe);
        begin = end;
    }
}

// Run one NextN MTP draft step aligned to trunk cache_prefix at `position`.
// Uses the MTP layer's own paged latent KV pool and the selected draft head.
inline MtpDraftResult mtp_draft_step(EmbeddingTable word_embeddings,
                                     const LmHead& lm_head,
                                     const std::optional<LinearWeight>& draft_head,
                                     const MtpLayerWeights& mtp,
                                     PagedLatentKvPool& mtp_kv,
                                     const Array& trunk_hidden,
                                     int32_t token_id,
                                     int position,
                                     const BailingV3Config& config) {
    // Keep MTP KV cache prefix aligned with trunk position.
    if (mtp_kv.length() > position) {
        mtp_kv.truncate(position);
    }

    Array x = mtp_embed_fuse(word_embeddings, token_id, trunk_hidden, mtp, config);

    Array u = rms_norm(x, mtp.input_layernorm, config.rms_norm_eps);
    Array attn = mla_layer_forward(u, mtp.mla, mtp_kv, position, config, true);
    auto [h, v] = residual_rms_norm(x, attn, mtp.post_attention_layernorm, config.rms_norm_eps);

    Array ffn = moe_layer_forward(v, mtp.moe, config, config.num_hidden_layers, true);
    auto [out, normed] = residual_rms_norm(h, ffn, mtp.final_layernorm, config.rms_norm_eps);
    (void)out;
    Array logits = draft_head_project(normed, lm_head, draft_head);

    auto readout = mtp_logit_readout(logits);
    mx::eval(readout);
    const auto* result = readout.data<uint32_t>();
    if (!result[1]) throw std::runtime_error("non-finite Bailing MTP logits");
    return {static_cast<int32_t>(result[0])};
}

}  // namespace vf::bailing
