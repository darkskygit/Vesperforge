#pragma once

// Public C++ interface for the DeepSeek-V4.1 native model graph, paged state,
// versioned snapshots, ragged cohort prefill and batched decode.

#include "deepseek41_block.hpp"
#include "deepseek41_dspark.hpp"
#include "deepseek41_snapshot.hpp"
#include "precision.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace vf::sampling { struct Params; }

namespace vf::dsv41 {

template <class Read>
decltype(auto) profile_decode_readout(const Session& session, Read&& read) {
    if (!session.generation_profile) return std::forward<Read>(read)();
    ProfileScope scope(session.generation_profile, false);
    ProfileTimer timer(&scope.totals.phase(ProfilePhase::sync_eval));
    return std::forward<Read>(read)();
}

inline constexpr size_t MAX_PREFILL_LANES = 4;
inline constexpr size_t MAX_DECODE_LANES = 32;
inline constexpr int MAX_COHORT_VERIFY_ROWS = 128;
inline constexpr int MAX_VERIFY_ROWS_PER_LANE = 6;

struct Model {
    Config config;
    Weights weights;
    std::string prefix = "language_model";
    std::vector<std::optional<Woa8Policy>> woa8_policies;
    std::vector<std::optional<Woa8Policy>> dspark_woa8_policies;
    // Lanes own their deferred state. The model tracks live cohorts to cap the
    // number of midpoint rings when the prefill scheduler switches cohorts.
    mutable std::array<std::weak_ptr<ConeCohort>, MAX_PREFILL_LANES> prefill_cones;

    Model() = default;
    Model(Config cfg, Weights w, std::string pfx = "language_model")
        : config(std::move(cfg)), weights(std::move(w)), prefix(std::move(pfx)) {
        config.validate();
        woa8_policies.resize(static_cast<size_t>(config.num_layers));
        dspark_woa8_policies.resize(static_cast<size_t>(std::max(0, config.dspark_num_stages)));
    }

    // Deduplicated total resident byte size of all loaded model tensors.
    uint64_t weight_bytes() const;

    void set_woa8_policy(int layer, Woa8Policy policy) {
        if (layer < 0) {
            return;
        }
        const auto idx = static_cast<size_t>(layer);
        if (woa8_policies.size() <= idx) {
            woa8_policies.resize(idx + 1);
        }
        woa8_policies[idx] = policy;
    }

    std::optional<Woa8Policy> woa8_policy(int layer) const {
        if (layer < 0) {
            return std::nullopt;
        }
        const auto idx = static_cast<size_t>(layer);
        if (idx >= woa8_policies.size()) {
            return std::nullopt;
        }
        return woa8_policies[idx];
    }

    void set_dspark_woa8_policy(int stage, Woa8Policy policy) {
        if (stage < 0) {
            return;
        }
        const auto idx = static_cast<size_t>(stage);
        if (dspark_woa8_policies.size() <= idx) {
            dspark_woa8_policies.resize(idx + 1);
        }
        dspark_woa8_policies[idx] = policy;
    }

    std::optional<Woa8Policy> dspark_woa8_policy(int stage) const {
        if (stage < 0) {
            return std::nullopt;
        }
        const auto idx = static_cast<size_t>(stage);
        if (idx >= dspark_woa8_policies.size()) {
            return std::nullopt;
        }
        return dspark_woa8_policies[idx];
    }

    std::string key(const std::string& suffix) const {
        return prefix.empty() ? suffix : (prefix + "." + suffix);
    }

    std::string layer_key(int layer) const {
        return key("layers." + std::to_string(layer));
    }

    std::string dspark_stage_key(int stage) const {
        return key("mtp." + std::to_string(stage));
    }
};

// One prefill segment for a single session lane in a ragged cohort.
struct PrefillSegment {
    std::vector<int32_t> tokens;
    std::vector<uint8_t> is_image;  // empty means all text (non-image)
    // Complete the decoder cone when the caller needs logits or materialized state.
    bool flush_cone = true;
    // When true, returns logits for every token in the segment (forces full 0..L-1 path).
    bool full_logits = false;
    bool emit_logits = true;
};

// One layer of a one-lane text prefill without DS_CONE: the rows of `h` and `pre_mix`
// start at `session.cursor`, which the caller advances. `shared` carries the indexer top-k
// and candidate mask of this chunk from the layers before. This is what
// forward_prefill_cohort runs per layer, so running the layers in another order over the
// chunks of a window gives the same bytes when the cross-layer state matches. `tap`
// captures the routed expert inputs (deepseek41_block.hpp).
std::pair<Array, Array> forward_prefill_layer(const Model& model,
                                              int layer,
                                              const Array& h,
                                              const Array& pre_mix,
                                              Session& session,
                                              LaneSharedAttn& shared,
                                              const EngramBatchInput* engram_inputs,
                                              vf::precision::Plan plan,
                                              HessianTap* tap = nullptr);

// Logits of the last layer's output: its learned pre_mix, the final norm and the head (FP32).
Array forward_readout(const Model& model, const Array& h, const Array& pre_mix, bool exact_trellis = false);

// Token embedding lookup without norm (BF16 [tokens.size(), hidden_size]).
Array embed_tokens(const Model& model, std::span<const int32_t> tokens);

// Single-lane exact prefill for multimodal sessions with pre-substituted embeddings.
// Runs without DS_CONE or DSpark state injection and rolls back on failure.
Array forward_prefill_multimodal(const Model& model,
                                 Session& session,
                                 std::span<const int32_t> tokens,
                                 const Array& embeddings,
                                 const std::vector<uint8_t>* image_mask,
                                 const EngramBatchInput* engram_inputs,
                                 vf::precision::Plan plan,
                                 bool emit_logits);

// Prefill a ragged cohort of W >= 1 sessions sharing weights in one pass.
// `out_logits` receives one [1, vocab_size] (or [len, vocab_size] if full_logits)
// FP32 array per session that emits logits. Other entries hold a scalar placeholder.
void forward_prefill_cohort(const Model& model,
                            std::vector<Session*>& sessions,
                            const std::vector<PrefillSegment>& segments,
                            const EngramBatchInput* engram_inputs,
                            vf::precision::Plan plan,
                            bool use_cone,
                            std::vector<Array>& out_logits);

// Decode one token per session across W >= 1 active sessions sharing weights.
// Preserves 0-ULP parity against W = 1 when plan is exact. Greedy decode can opt into
// C_DS41_TRELLIS_NAX or C_DS41_VERIFY_NAX for eligible Trellis projections.
void forward_decode_batch(const Model& model,
                          std::vector<Session*>& sessions,
                          const std::vector<int32_t>& tokens,
                          const std::vector<uint8_t>* is_image,
                          const EngramBatchInput* engram_inputs,
                          vf::precision::Plan plan,
                          Array& out_logits,
                          bool maintain_dspark = true);

// Result of a single-session speculative verification step over [tok0, d1, ..., dK].
struct VerifyStepResult {
    int accepted_drafts = 0;        // Consecutive emitted tokens that matched the drafts.
    int kept_inputs = 0;            // Input rows retained in session state after rollback.
    std::vector<uint32_t> argmax;   // Device argmax for each row in greedy verification.
    std::vector<uint32_t> emitted;  // Committed output tokens after stop and budget truncation.
};

// Verify one committed token plus K draft tokens (at most MAX_SINGLE_VERIFY_ROWS total)
// for one session at 0-ULP parity against sequential single-row decode. Flushes any active cone tail before
// saving the step mark, runs causal multi-row forward with exact_lanes enabled, reads back
// the greedy or sampled tokens once, and rolls back rejected suffix rows through save_step_mark, rollback_step
// and commit_step. Rolls back to zero kept rows if an exception occurs.
VerifyStepResult forward_verify_step(const Model& model,
                                     Session& session,
                                     const std::vector<int32_t>& tokens,
                                     const std::vector<uint8_t>* is_image,
                                     const EngramBatchInput* engram_inputs,
                                     vf::precision::Plan plan,
                                     int max_emit = 0,
                                     std::span<const uint32_t> stop_tokens = {},
                                     Array* out_logits = nullptr,
                                     bool maintain_dspark = true,
                                     const sampling::Params* sample = nullptr);

class CopyDraftWindow {
public:
    int drafts() const { return drafts_; }

    std::optional<size_t> unanchored_prefix(int dspark_limit) const {
        if (dspark_limit <= 0) return 0;
        if (cooldown_ > 0) return std::nullopt;
        return 12;
    }

    void settle(int proposed, int accepted, bool preempted_dspark = false) {
        if (cooldown_ > 0) {
            --cooldown_;
        } else if (preempted_dspark) {
            first_draft_misses_ = accepted > 0 ? 0 : first_draft_misses_ + 1;
            if (first_draft_misses_ == 4) {
                first_draft_misses_ = 0;
                cooldown_ = 8;
            }
        }
        if (proposed == 0 || accepted < proposed) {
            drafts_ = 4;
        } else if (proposed == drafts_) {
            drafts_ = std::min(drafts_ * 2, MAX_SINGLE_VERIFY_ROWS - 1);
        }
    }

private:
    int drafts_ = 4;
    int first_draft_misses_ = 0;
    int cooldown_ = 0;
};

static_assert(MAX_SINGLE_VERIFY_ROWS <= moe_fused::kMaxRows);
static_assert(MAX_COHORT_VERIFY_ROWS <= moe_fused::kMaxRows);
inline constexpr int MAX_COPY_BATCH_EMIT = 8;

struct VerifyCohortLane {
    Session* session = nullptr;
    std::span<const int32_t> tokens;
    std::span<const uint8_t> is_image;
    int max_emit = 1;
    std::span<const uint32_t> stop_tokens;
};

struct CopyBatchStep {
    std::array<uint32_t, MAX_COPY_BATCH_EMIT> emitted{};
    uint32_t count = 0;
    uint32_t drafted = 0;
    uint32_t accepted = 0;
    bool nonfinite = false;
};

// Verify up to 128 causal rows from two to 32 independent sessions.
// An exception or a non-finite retained row rolls every lane back to its input frontier.
std::array<CopyBatchStep, MAX_DECODE_LANES> forward_verify_cohort(
    const Model& model,
    std::span<const VerifyCohortLane> lanes,
    const EngramBatchInput* engram_inputs,
    vf::precision::Plan plan,
    Array* out_logits = nullptr,
    bool maintain_dspark = true);

// Propose up to max_drafts speculative tokens from the checkpoint-local DSpark drafter
// without mutating session state.
DsparkProposal forward_dspark_propose(const Model& model,
                                      Session& session,
                                      uint32_t anchor_token,
                                      int max_drafts,
                                      float confidence_threshold = 0.0f,
                                      bool exact_lanes = false,
                                      bool causal_block_for_test = false,
                                      bool always_eval_confidence = false);

// Propose speculative tokens across a cohort of sessions in one DSpark weight pass
// without mutating any session state.
std::vector<DsparkProposal> forward_dspark_propose_batch(
    const Model& model,
    std::span<const DsparkProposeLane> lanes,
    float confidence_threshold = 0.0f,
    bool exact_lanes = true,
    bool causal_block_for_test = false,
    bool always_eval_confidence = false);

// Flush any pending DS_CONE midpoint tail on a session (for example at a canonical
// anchor boundary before exporting a snapshot).
void flush_cone_tail(const Model& model,
                      Session& session,
                      vf::precision::Plan plan);

// The id of the DS_CONE cohort whose deferred state this session still shares, or 0.
// The cohort lives while any session holds it, so open sessions reporting one id
// pin exactly the memory of that cohort.
uint64_t cone_cohort_id(const Session& session);
bool cone_midpoint_resident(const Session& session);

struct DecodePrewarmStats {
    size_t affine_shapes = 0;
    size_t shared_shapes = 0;
    size_t dispatches = 0;
};

// Compile deduplicated multi-row affine decode and shared FFN kernels at load time.
DecodePrewarmStats prewarm_decode(const Model& model);

}  // namespace vf::dsv41
