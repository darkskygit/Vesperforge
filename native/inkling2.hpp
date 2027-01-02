#pragma once

// Public C++ and C ABI interface for Inkling-2 looped transformer inference.

#include "inkling2_attention.hpp"
#include "inkling2_load.hpp"
#include "inkling2_moe.hpp"
#include "inkling2_mtp.hpp"
#include "inkling2_state.hpp"
#include "precision.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace vf::inkling2 {

inline constexpr int kInkling2DsparkLongContextPos = 262144;

// At 256K context and above, cap SIMT DSpark drafts at R = 2 for every cohort width.
// Keep full R = 7 below 256K.
// The NAX remote attention reads each remote row once for up to 16 query rows, so it keeps
// every lane's T = R + 1 within one 16-row tile and the cohort within 16 rows (R = 4, or 3 at W = 4).
// The rotated 4-bit NAX path uses a 32-row tile, so W = 1 runs full R = 7 and cohorts cap at 16 rows.
inline constexpr int inkling2_dspark_pos_cap(int position, int active_lanes,
                                             bool nax_sdpa = false,
                                             bool rot4_nax = false) noexcept {
    if (position < kInkling2DsparkLongContextPos) {
        return 7;
    }
    if (rot4_nax) {
        return std::min(7, 16 / std::max(1, active_lanes) - 1);
    }
    if (nax_sdpa) {
        return std::min(4, 16 / std::max(1, active_lanes) - 1);
    }
    return 2;
}

// Drafts one lane can copy from its history. Attention reads the global pages once per eight
// query rows, so a ninth row would add a full pass, and a cohort shares 16 rows. Above 256K
// context the fourth draft needs over three times the pass rate of the first two to pay for its row.
inline constexpr int inkling2_copy_cap(int position, int active_lanes) noexcept {
    const int cap = std::min(7, 16 / std::max(1, active_lanes) - 1);
    return position < kInkling2DsparkLongContextPos ? cap : std::min(3, cap);
}

// BlockAttnRes in FP32 with normalize_values = true.
// When partial is present, stacks [*blocks, *partial]. Otherwise stacks blocks alone.
Array block_attn_res(const std::vector<Array>& blocks,
                     const std::optional<Array>& partial,
                     const Array& query,
                     float eps);

// MessageController mixing in FP32 (gate_rank = 64).
Array message_controller_mix(const Array& x,
                             const Array& message,
                             const MessageControllerWeights& w,
                             float eps,
                             bool exact_lanes);

struct PrefillLane {
    Inkling2Session* session;
    std::span<const int32_t> tokens;
    int remaining_after = 0;
    bool want_readout = true;
};

// Lookup token embeddings and apply embed_norm (BF16 [S, hidden_size]).
Array embed_tokens_norm(const Inkling2Model& model, std::span<const int32_t> tokens);

// Compute raw unpadded FP32 logits [S, unpadded_vocab_size] without final softcapping.
Array compute_raw_logits(const Array& h_out, const Inkling2Model& model, bool exact_lanes);

// Prefill a single session over tokens[0..S-1].
// Returns [1, unpadded_vocab_size] FP32 logits (or [S, unpadded_vocab_size] when full_logits=true).
Array forward_prefill(const Inkling2Model& model,
                      Inkling2Session& session,
                      std::span<const int32_t> tokens,
                      vf::precision::Plan plan = vf::precision::exact,
                      bool full_logits = false,
                      int remaining_after = 0,
                      bool want_readout = true);

// Prefill a single multimodal session with pre-embedded post-embed_norm hidden states.
// Disables DSpark on this session, marks it multimodal, and rolls back atomically on error.
Array forward_prefill_multimodal(const Inkling2Model& model,
                                 Inkling2Session& session,
                                 std::span<const int32_t> tokens,
                                 const Array& embeddings,
                                 vf::precision::Plan plan = vf::precision::exact,
                                 bool full_logits = false,
                                 int remaining_after = 0,
                                 bool want_readout = true);

// Compile the decode kernels whose choice depends on the lane, row or page count, and the copies of
// held KV buffers, so a batch that narrows after load builds no Metal pipeline.
void prewarm_decode(const Inkling2Model& model);

// Share embedding, norms, BlockAttnRes, MessageController, MoE and readout across ragged lanes.
Array forward_prefill_cohort(const Inkling2Model& model,
                             std::span<const PrefillLane> lanes,
                             vf::precision::Plan plan = vf::precision::exact,
                             bool full_logits = false);

// Batched decode across W >= 1 active sessions sharing weights in one 48-visit pass.
// Preserves 0-ULP parity against W = 1. Returns [W, unpadded_vocab_size] FP32 logits.
Array forward_decode_batch(const Inkling2Model& model,
                           std::vector<Inkling2Session*>& sessions,
                           std::span<const int32_t> tokens,
                           vf::precision::Plan plan = vf::precision::exact);

// Speculative multi-step verification over tokens = [t0, d1, ..., dK] (2 <= T <= block_size).
// Uses StepMark savepoint + O(1) KV rollback (1040-slot SWA ring + 4096-row paged global)
// and SConv handle replay for 0-ULP state parity at every accept/reject boundary.
MtpVerifyResult forward_mtp_verify(const Inkling2Model& model,
                                   Inkling2Session& session,
                                   std::span<const int32_t> tokens,
                                   vf::precision::Plan plan = vf::precision::exact,
                                   std::span<const uint32_t> stop_ids = {});

// Batched speculative verification across 1..4 distinct sessions in one trunk cohort pass.
// Each lane supplies 1..swa_ring_slack tokens with at most 16 total rows across the cohort
// so MoE stays on the exact unsorted path and keeps 0-ULP parity with W = 1 verification.
std::vector<MtpVerifyResult> forward_mtp_verify_batch(
    const Inkling2Model& model,
    std::span<const PrefillLane> lanes,
    vf::precision::Plan plan = vf::precision::exact,
    std::span<const uint32_t> stop_ids = {},
    std::span<const std::span<const uint32_t>> per_lane_stop_ids = {});

struct MtpSampledVerifyLane {
    Inkling2Session* session = nullptr;
    std::span<const int32_t> tokens;
    std::span<const Array> draft_q_probs;
    vf::sampling::Params sample{};
    int max_emit = 0;
    std::span<const uint32_t> stop_ids;
};

// Lossless rejection-sampling verification for one lane over tokens = [t0, d1, ..., dK].
// Requires Plan::exact and rolls back atomically when any checked row is non-finite.
MtpVerifyResult forward_mtp_verify_sampled(const Inkling2Model& model,
                                           Inkling2Session& session,
                                           std::span<const int32_t> tokens,
                                           std::span<const Array> draft_q_probs,
                                           const vf::sampling::Params& sample,
                                           int max_emit,
                                           vf::precision::Plan plan = vf::precision::exact,
                                           std::span<const uint32_t> stop_ids = {});

// Batched lossless rejection-sampling verification across 1..4 distinct sessions.
// Requires Plan::exact and rolls back the entire batch atomically on any non-finite checked row.
std::vector<MtpVerifyResult> forward_mtp_verify_sampled_batch(
    const Inkling2Model& model,
    std::span<const MtpSampledVerifyLane> lanes,
    vf::precision::Plan plan = vf::precision::exact);

}  // namespace vf::inkling2

extern "C" {

void vf_inkling2_set_prefill_remaining(const int32_t* remaining, size_t count);

}  // extern "C"
