#pragma once

// Public C++ and C ABI interface for Inkling-2 looped transformer inference.

#include "inkling2_attention.hpp"
#include "inkling2_load.hpp"
#include "inkling2_moe.hpp"
#include "inkling2_mtp.hpp"
#include "inkling2_state.hpp"
#include "precision.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace vf::inkling2 {

inline constexpr int kInkling2DsparkMaxPromptPos = 262144;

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
};

// Prefill a single session over tokens[0..S-1].
// Returns [1, unpadded_vocab_size] FP32 logits (or [S, unpadded_vocab_size] when full_logits=true).
Array forward_prefill(const Inkling2Model& model,
                      Inkling2Session& session,
                      std::span<const int32_t> tokens,
                      vf::precision::Plan plan = vf::precision::exact,
                      bool full_logits = false,
                      int remaining_after = 0);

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

}  // namespace vf::inkling2

extern "C" {

struct VfInkling2Model;
struct VfInkling2Session;

struct VfInkling2PrefillLane {
    VfInkling2Session* session;
    const int32_t* tokens;
    size_t token_count;
};

struct VfInkling2VerifyOut {
    int32_t emitted[16];
    int32_t accepted_drafts;
    int32_t kept_inputs;
};

VfInkling2Model* vf_inkling2_model_create(const vf::inkling2::NativeConfig* cfg);
void vf_inkling2_model_destroy(VfInkling2Model* model);

int vf_inkling2_load_tensor(VfInkling2Model* model, const char* name,
                            const vf::inkling2::TensorView* tensor);
int vf_inkling2_load_expert_nvfp4(VfInkling2Model* model, int32_t layer, int32_t projection,
                                  const vf::inkling2::TensorView* weight_u8,
                                  const vf::inkling2::TensorView* scales_u8,
                                  const vf::inkling2::TensorView* amax_f32,
                                  float outer_scale_denominator);
int vf_inkling2_load_expert_mxfp8(VfInkling2Model* model, int32_t layer, int32_t projection,
                                  const vf::inkling2::TensorView* weight_u8,
                                  const vf::inkling2::TensorView* scales_u8);
int vf_inkling2_load_mtp_tensor(VfInkling2Model* model, const char* name,
                                const vf::inkling2::TensorView* tensor);
int vf_inkling2_finish_weights(VfInkling2Model* model);
uint64_t vf_inkling2_model_weight_bytes(const VfInkling2Model* model);

VfInkling2Session* vf_inkling2_session_create(const VfInkling2Model* model);
void vf_inkling2_session_destroy(VfInkling2Session* session);
void vf_inkling2_session_reset(VfInkling2Session* session);
int32_t vf_inkling2_session_position(const VfInkling2Session* session);
uint64_t vf_inkling2_session_state_bytes(const VfInkling2Session* session);
uint64_t vf_inkling2_session_savepoint(VfInkling2Session* session);
int vf_inkling2_session_rollback(VfInkling2Session* session, uint64_t id);
int vf_inkling2_session_commit(VfInkling2Session* session, uint64_t id);

int vf_inkling2_prefill_cohort(const VfInkling2Model* model,
                               const VfInkling2PrefillLane* lanes,
                               size_t lane_count,
                               uint32_t plan,
                               float* logits_out,
                               size_t logits_cap);

void vf_inkling2_set_prefill_remaining(const int32_t* remaining, size_t count);

int vf_inkling2_decode_batch(const VfInkling2Model* model,
                             VfInkling2Session* const* sessions,
                             const int32_t* tokens,
                             size_t width,
                             uint32_t plan,
                             float* logits_out,
                             size_t logits_cap);

int vf_inkling2_mtp_propose(const VfInkling2Model* model,
                            const VfInkling2Session* session,
                            int32_t anchor_id,
                            uint32_t plan,
                            int32_t* draft_tokens_out,
                            size_t draft_cap);

int vf_inkling2_mtp_verify(const VfInkling2Model* model,
                           VfInkling2Session* session,
                           const int32_t* tokens,
                           size_t token_count,
                           uint32_t plan,
                           const uint32_t* stop_ids,
                           size_t stop_count,
                           VfInkling2VerifyOut* out);

}  // extern "C"
