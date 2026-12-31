#pragma once

// Public C++ interface for the parameterized Ling-3.2 (Bailing V3) family
// covering both Ling-3.2-air and Ling-3.2-flash with zero operator duplication.

#include "bailing_head.hpp"
#include "bailing_kda.hpp"
#include "bailing_mla.hpp"
#include "bailing_moe.hpp"
#include "bailing_mtp.hpp"
#include "bailing_quant.hpp"
#include "bailing_state.hpp"
#include "glm_mmap_embed.hpp"
#include "precision.hpp"

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace vf::bailing {

struct BailingLayerWeights {
    Array input_layernorm;
    Array post_attention_layernorm;
    std::optional<KdaLayerWeights> kda;
    std::optional<MlaLayerWeights> mla;
    std::optional<DenseMlpWeights> dense_mlp;
    LinearWeight packed_dense_gate_up;
    std::optional<MoeLayerWeights> moe;

    BailingLayerWeights()
        : input_layernorm(Array(0.0f)), post_attention_layernorm(Array(0.0f)) {}

    size_t nbytes() const {
        size_t total = input_layernorm.nbytes() + post_attention_layernorm.nbytes();
        if (kda) total += kda->nbytes();
        if (mla) total += mla->nbytes();
        if (dense_mlp) total += dense_mlp->nbytes();
        total += packed_dense_gate_up.nbytes();
        if (moe) total += moe->nbytes();
        return total;
    }
};

struct BailingModel {
    BailingV3Config config;
    Array word_embeddings;  // [vocab_size, hidden_size] BF16
    glm_mmap_embed::Source streamed_embed;
    glm_mmap_embed::Source streamed_embed_standby;
    Array final_norm;       // [hidden_size] BF16
    LmHead lm_head;          // [vocab_size, hidden_size]
    std::vector<BailingLayerWeights> layers;
    std::optional<MtpLayerWeights> mtp;
    std::optional<LinearWeight> draft_lm_head;
    bool build_q3_draft_head = false;
    bool tie_word_embeddings = false;
    bool weights_finished = false;

    struct LoadConfig {
        BailingV3Config geometry;
        bool q3_draft_head;
        bool tie_word_embeddings;
    };

    BailingModel() : word_embeddings(Array(0.0f)), final_norm(Array(0.0f)) {}
    explicit BailingModel(BailingV3Config cfg)
        : config(std::move(cfg)),
          word_embeddings(Array(0.0f)),
          final_norm(Array(0.0f)) {
        config.validate();
        layers.resize(static_cast<size_t>(config.num_hidden_layers));
    }

    explicit BailingModel(LoadConfig load) : BailingModel(std::move(load.geometry)) {
        build_q3_draft_head = load.q3_draft_head;
        tie_word_embeddings = load.tie_word_embeddings;
    }

    uint64_t weight_bytes() const;
    uint64_t evict_embedding();
    bool install_embedding(glm_mmap_embed::Source source, bool active);
    EmbeddingTable embedding_table() const {
        return {&word_embeddings, streamed_embed ? &streamed_embed : nullptr, config.vocab_size};
    }
    void validate() const;
};

Array embed_tokens(const BailingModel& model, std::span<const int32_t> tokens);

// Compile at load the decode pipeline that only a single lane needs and the copies of held KV
// pages, so a batch that narrows to one lane builds none.
void prewarm_decode_geometry(const BailingV3Config& cfg);
// Prewarm kernels selected by the loaded weights and any remaining geometry kernels.
void prewarm_decode(const BailingModel& model, bool geometry_prewarmed = false);

// Prefill a single session over tokens[0..S-1].
// Returns [1, vocab_size] FP32 logits (or [S, vocab_size] when full_logits is true).
Array forward_prefill(const BailingModel& model,
                      BailingSession& session,
                      std::span<const int32_t> tokens,
                      vf::precision::Plan plan = vf::precision::exact,
                      bool full_logits = false,
                      bool want_readout = true);

// Exact reference multimodal prefill over pre-embedded [S, D] BF16 inputs and
// [S, 3] (T, H, W) 3D M-RoPE positions. Disables MTP and decouples rope_pos from KV length.
Array forward_prefill_multimodal(const BailingModel& model,
                                 BailingSession& session,
                                 const Array& embeddings,
                                 const int32_t* positions_3d,
                                 int next_rope_pos,
                                 vf::precision::Plan plan = vf::precision::exact,
                                 bool full_logits = false,
                                 bool want_readout = true);

struct PrefillLane {
    BailingSession* session;
    std::span<const int32_t> tokens;
    bool want_readout = true;
};

// Share the embedding, normalization, MLP and readout across ragged segments.
Array forward_prefill_cohort(const BailingModel& model, std::span<const PrefillLane> lanes,
                             vf::precision::Plan plan = vf::precision::exact,
                             bool full_logits = false);

// Batched decode across W = 1..4 active sessions sharing weights in one pass.
// Preserves 0-ULP parity against W = 1 when plan is exact.
// Returns [W, vocab_size] FP32 logits.
Array forward_decode_batch(const BailingModel& model,
                           std::vector<BailingSession*>& sessions,
                           std::span<const int32_t> tokens,
                           vf::precision::Plan plan = vf::precision::exact);

// Run one NextN MTP draft step using the built-in L=N MTP layer.
MtpDraftResult forward_mtp_draft(const BailingModel& model,
                                 BailingSession& session,
                                 const Array& trunk_hidden,
                                 int32_t token_id,
                                 int position,
                                 vf::precision::Plan plan = vf::precision::exact);

struct MtpDraftLane {
    BailingSession* session;
    const Array* trunk_hidden;
    int32_t token_id;
    int position;
};

// Batched NextN MTP draft across W = 1..4 distinct sessions in one pass (0-ULP vs W = 1).
std::vector<MtpDraftResult> forward_mtp_draft_batch(
    const BailingModel& model,
    std::span<const MtpDraftLane> lanes,
    vf::precision::Plan plan = vf::precision::exact);

// KV-only prefix catch-up for the NextN MTP layer (skips Q, attention, and MoE).
void forward_mtp_cache_prefix_kv_only(const BailingModel& model,
                                      BailingSession& session,
                                      const Array& trunk_hiddens,
                                      std::span<const int32_t> token_ids,
                                      int start_pos,
                                      vf::precision::Plan plan = vf::precision::exact,
                                      bool exact_lanes = true);

// Speculative multi-step verification over tokens = [t0, d1, ..., dK] (2 <= T <= 8).
// Uses zero-snapshot rs_replay for KDA layers and O(1) truncate for MLA KV pools,
// guaranteeing 0-ULP state parity at every accept/reject point.
MtpVerifyResult forward_mtp_verify(const BailingModel& model,
                                   BailingSession& session,
                                   std::span<const int32_t> tokens,
                                   vf::precision::Plan plan = vf::precision::exact,
                                   std::span<const uint32_t> stop_ids = {});

// Batched speculative verification across 1..4 distinct sessions (1..2 tokens per lane,
// at most 8 total rows) preserving 0-ULP parity with W = 1 verification.
std::vector<MtpVerifyResult> forward_mtp_verify_batch(
    const BailingModel& model,
    std::span<const PrefillLane> lanes,
    vf::precision::Plan plan = vf::precision::exact,
    std::span<const uint32_t> stop_ids = {},
    std::span<const std::span<const uint32_t>> per_lane_stop_ids = {});

}  // namespace vf::bailing
