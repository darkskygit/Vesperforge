#pragma once

// Public C++ interface for the DeepSeek-V4.1 native model graph, paged state,
// versioned snapshots, ragged cohort prefill and batched decode.

#include "deepseek41_block.hpp"
#include "deepseek41_dspark.hpp"
#include "deepseek41_snapshot.hpp"
#include "precision.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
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
inline constexpr int MAX_VERIFY_ROWS_PER_LANE = MAX_SINGLE_VERIFY_ROWS;
inline constexpr int MAX_WIDE_VERIFY_ROWS_PER_LANE = 6;

// Layer and expert pair masked for non-BOS tokens when a checkpoint matches the
// BOS sink gate-bias fingerprint. Table adapted from Apache-2.0 upstream analysis.
struct BosSinkExpertEntry {
    int layer;
    int expert;
};

inline constexpr std::array<BosSinkExpertEntry, 22> kBosSinkExperts{{
    {15, 355}, {16, 3},   {18, 147}, {20, 180}, {21, 320}, {22, 121},
    {23, 268}, {24, 339}, {25, 244}, {26, 170}, {27, 223}, {28, 7},
    {29, 18},  {29, 243}, {30, 50},  {31, 370}, {33, 332}, {34, 344},
    {35, 282}, {35, 316}, {35, 364}, {37, 290},
}};
inline constexpr float kBosSinkBiasPenalty = 1e4f;
// SHA-256 of layers.0..39.ffn.gate.bias normalized to 16-bit LE BF16 (30,720 bytes).
inline constexpr std::array<uint8_t, 32> kBosSinkGateBiasSha256{{
    0x1f, 0xf6, 0x67, 0xd1, 0x9f, 0x4f, 0x76, 0x7d,
    0x97, 0x1f, 0xca, 0xd0, 0xa1, 0xaf, 0x7b, 0x64,
    0x9f, 0x1a, 0xd5, 0xc6, 0x98, 0x7e, 0x3f, 0xe5,
    0x8f, 0xc6, 0x76, 0x32, 0xec, 0xa2, 0x70, 0xbe,
}};

std::optional<std::array<uint8_t, 32>> compute_gate_bias_bf16_sha256(
    const Weights& weights, const std::string& prefix, int num_layers, int moe_experts);

struct Model {
    Config config;
    Weights weights;
    std::string prefix = "language_model";
    std::vector<std::optional<Woa8Policy>> woa8_policies;
    std::vector<std::optional<Woa8Policy>> dspark_woa8_policies;
    bool has_bos_sink_guard = false;
    std::vector<std::optional<Array>> bos_sink_bias;
    // Lanes own their deferred state. The model tracks live cohorts to cap the
    // number of midpoint rings when the prefill scheduler switches cohorts.
    mutable std::array<std::weak_ptr<ConeCohort>, MAX_PREFILL_LANES> prefill_cones;

    Model() = default;
    Model(Config cfg, Weights w, std::string pfx = "language_model")
        : config(std::move(cfg)), weights(std::move(w)), prefix(std::move(pfx)) {
        config.validate();
        woa8_policies.resize(static_cast<size_t>(config.num_layers));
        dspark_woa8_policies.resize(static_cast<size_t>(std::max(0, config.dspark_num_stages)));
        refresh_bos_sink_guard();
    }

    // Recompute the gate-bias SHA-256 fingerprint and precompute penalized FP32 biases
    // for the 19 affected layers when the checkpoint matches.
    bool refresh_bos_sink_guard();
    bool refresh_bos_sink_guard_with_spec(const std::array<uint8_t, 32>& expected_sha256,
                                          int required_layers,
                                          int required_experts,
                                          std::span<const BosSinkExpertEntry> entries);
    void enable_bos_sink_guard_for_test(std::span<const BosSinkExpertEntry> entries);

    const Array* bos_sink_bias_for_layer(int layer) const {
        if (!has_bos_sink_guard || layer < 0 || static_cast<size_t>(layer) >= bos_sink_bias.size()) {
            return nullptr;
        }
        return bos_sink_bias[static_cast<size_t>(layer)] ? &*bos_sink_bias[static_cast<size_t>(layer)] : nullptr;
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
    // Let a new cone replay the deferred work of other sessions when every cone lane is taken.
    // A step runs its whole trunk instead when no segment allows it.
    bool replay_others = true;

    bool operator==(const PrefillSegment&) const = default;
};

// The trunk of one forward_prefill_cohort call, held at a layer boundary.
struct PrefillTrunk;

// Lets a caller run other sessions in the middle of a prefill chunk. The trunk calls `yield`
// after each layer except its last. When `yield` returns true, the call submits the work so
// far, stores the trunk here and returns false. To resume, repeat the call with equal
// arguments. Each call runs at least one layer. A false `yield` adds no evaluation.
// Between the calls, other sessions can prefill, decode and verify. The paused sessions reject
// every use except the resume and a rollback to an active savepoint. The pause owns no
// session, so to cancel, drop it and then reset, destroy or roll back its sessions.
struct PrefillPause {
    std::function<bool(int next_layer)> yield;
    std::shared_ptr<PrefillTrunk> trunk;

    bool active() const { return trunk != nullptr; }
    // The first layer that has not run, or zero without a trunk.
    int next_layer() const;
    // The first Engram table that the chunk has not read, or the table count after the last read.
    size_t next_engram_table(const Config& config) const;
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
Array forward_readout(const Model& model, const Array& h, const Array& pre_mix);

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
// Returns false when `pause` stopped the trunk before the chunk finished.
bool forward_prefill_cohort(const Model& model,
                            std::vector<Session*>& sessions,
                            const std::vector<PrefillSegment>& segments,
                            const EngramBatchInput* engram_inputs,
                            vf::precision::Plan plan,
                            bool use_cone,
                            std::vector<Array>& out_logits,
                            PrefillPause* pause = nullptr);

// Decode one token per session across W >= 1 active sessions sharing weights.
// Preserves 0-ULP parity against W = 1 when plan is exact. Greedy decode can opt into
// NAX candidates for eligible affine and sparse attention routes.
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

// Exact cohorts of two to four lanes share sixteen rows, including anchors.
// Exact Trellis cohorts can lend unused rows to longer copy and DSpark drafts.
// The narrow copy policy keeps its per-lane cap and gives explicit decode
// candidates six rows.
inline constexpr int MIN_COPY_BATCH_ROWS = 6;
inline constexpr int COPY_BATCH_ROWS = 16;

struct CopyBatchBudget {
    int rows;
    int lane_drafts;
};

constexpr CopyBatchBudget copy_batch_budget(int lanes, bool narrow, vf::precision::Plan target_plan) {
    if (narrow || target_plan != vf::precision::exact) {
        return {MIN_COPY_BATCH_ROWS, lanes == 2 ? 3 : 2};
    }
    return {COPY_BATCH_ROWS, 4};
}

// Give ready lanes one draft apiece before lending spare rows to longer
// proposals. The caller reserves one anchor per lane before this pass.
inline void distribute_copy_batch_drafts(std::span<const int> caps, std::span<int> grants,
                                         int remaining, size_t first, int rounds) {
    for (int round = 0; round < rounds && remaining > 0; ++round) {
        bool granted = false;
        for (size_t j = 0; j < caps.size() && remaining > 0; ++j) {
            const size_t i = (first + j) % caps.size();
            if (caps[i] > round) {
                ++grants[i];
                --remaining;
                granted = true;
            }
        }
        if (!granted) break;
    }
}

enum class BatchAllocMode {
    stock,
    priority,
};

// VESPERFORGE_DSV41_BATCH_ALLOC=priority enables marginal expected-acceptance
// draft allocation within the fixed row budget. Default stock keeps round-robin.
inline BatchAllocMode resolve_batch_alloc_mode(const char* env) {
    if (env && std::strcmp(env, "priority") == 0) {
        return BatchAllocMode::priority;
    }
    return BatchAllocMode::stock;
}

// Set VESPERFORGE_DSV41_BATCH_ALLOC_STATS=1 to collect batch draft truncation
// and unused budget counters and print a summary line to stderr on exit.
inline bool batch_alloc_stats_enabled(const char* env) {
    return env && std::strcmp(env, "1") == 0;
}

struct BatchAllocStats {
    uint64_t steps = 0;
    uint64_t proposed_sum = 0;
    uint64_t kept_sum = 0;
    uint64_t copy_chopped_rows = 0;
    uint64_t splice_chopped_rows = 0;
    uint64_t neural_chopped_rows = 0;
    uint64_t unused_budget_rows = 0;
    uint64_t sum_rows_le_16_violations = 0;

    void record(std::span<const int> proposed,
                std::span<const int> kept,
                std::span<const int> neural_drafts,
                int row_budget,
                bool check_le_16) {
        const size_t n = proposed.size();
        const int extra_budget = std::max(0, row_budget - static_cast<int>(n));
        int step_proposed = 0;
        int step_kept = 0;
        for (size_t i = 0; i < n; ++i) {
            const int p = std::max(0, proposed[i]);
            const int k = std::clamp(kept[i], 0, p);
            const int neu = std::clamp(neural_drafts[i], 0, p);
            step_proposed += p;
            step_kept += k;
            const int chopped = p - k;
            if (chopped > 0) {
                if (neu == 0) {
                    copy_chopped_rows += static_cast<uint64_t>(chopped);
                } else if (p > neu) {
                    const int splice_part = std::min(p - neu, chopped);
                    splice_chopped_rows += static_cast<uint64_t>(splice_part);
                    neural_chopped_rows += static_cast<uint64_t>(chopped - splice_part);
                } else {
                    neural_chopped_rows += static_cast<uint64_t>(chopped);
                }
            }
        }
        ++steps;
        proposed_sum += static_cast<uint64_t>(step_proposed);
        kept_sum += static_cast<uint64_t>(step_kept);
        if (extra_budget > step_kept) {
            unused_budget_rows += static_cast<uint64_t>(extra_budget - step_kept);
        }
        const int total_rows = static_cast<int>(n) + step_kept;
        if (total_rows > row_budget || (check_le_16 && total_rows > COPY_BATCH_ROWS)) {
            ++sum_rows_le_16_violations;
        }
    }
};

class CopyDraftWindow {
public:
    int drafts() const { return drafts_; }

    std::optional<size_t> unanchored_prefix(int dspark_limit) const {
        if (dspark_limit <= 0) return 0;
        if (cooldown_ > 0) return std::nullopt;
        return CONFIRMED_PREFIX;
    }

    // Draft limit of an unanchored copy that needs `min_prefix` confirmed tokens. A match
    // confirmed over twelve tokens raises the adaptive limit to at least eight drafts. A fixed
    // limit or the stock control keeps `draft_limit`.
    static int unanchored_limit(size_t min_prefix, int draft_limit, int single_draft_cap, bool keep) {
        if (keep || min_prefix < CONFIRMED_PREFIX) return draft_limit;
        return std::min(std::max(draft_limit, CONFIRMED_DRAFTS), single_draft_cap);
    }

    // `keep_partial` keeps the accepted width after a partial hit of at least four drafts.
    // The stock control passes false and resets to four after any rejection.
    void settle(int proposed, int accepted, bool preempted_dspark = false, bool keep_partial = true) {
        if (cooldown_ > 0) {
            --cooldown_;
        } else if (preempted_dspark) {
            first_draft_misses_ = accepted > 0 ? 0 : first_draft_misses_ + 1;
            if (first_draft_misses_ == 4) {
                first_draft_misses_ = 0;
                cooldown_ = 8;
            }
        }
        if (proposed == 0 || (accepted < proposed && (accepted < 4 || !keep_partial))) {
            drafts_ = 4;
        } else if (accepted < proposed) {
            // A copy that held for at least four drafts keeps the accepted width.
            drafts_ = std::min(accepted, MAX_SINGLE_VERIFY_ROWS - 1);
        } else if (proposed >= drafts_) {
            drafts_ = std::min(std::max(drafts_ * 2, proposed), MAX_SINGLE_VERIFY_ROWS - 1);
        }
    }

private:
    static constexpr size_t CONFIRMED_PREFIX = 12;
    static constexpr int CONFIRMED_DRAFTS = 8;

    int drafts_ = 4;
    int first_draft_misses_ = 0;
    int cooldown_ = 0;
};

class DsparkDraftBudget {
public:
    int limit() const {
        if (acceptance_ < 0.15f) return 2;
        if (acceptance_ < 0.30f) return 3;
        return 5;
    }

    float acceptance() const { return acceptance_; }

    // Calibrated conditional pass probability for neural draft position `pos`.
    float calibrated_pass_prob(int pos, float conf) const {
        if (!std::isfinite(conf) || conf <= 0.0f) return 0.0f;
        const float clamped = std::clamp(conf, 0.0f, 1.0f);
        if (pos < 0 || pos >= MAX_TRIM_DRAFTS) return clamped;
        return std::clamp(clamped * pass_scale(pos), 0.0f, 1.0f);
    }

    // Drafts to verify from a proposal of `drafts` tokens with per-draft confidence `confidence`.
    // Each draft position scales its confidence by the observed pass rate over the mean
    // confidence at that position. The result maximizes expected emitted tokens per verify
    // cost, where each draft row adds `DRAFT_ROW_COST` of a one-row step. It keeps at least
    // one draft and keeps every draft when the proposal carries no confidence.
    int verify_drafts(std::span<const float> confidence, int drafts) const {
        const int n = std::min({drafts, static_cast<int>(confidence.size()), MAX_TRIM_DRAFTS});
        if (n < drafts || n <= 1) return drafts;
        float survival = 1.0f;
        float expected = 1.0f;
        float best = 0.0f;
        int keep = 1;
        for (int k = 1; k <= n; ++k) {
            survival *= std::min(1.0f, confidence[static_cast<size_t>(k - 1)] * pass_scale(k - 1));
            expected += survival;
            const float rate = expected / (1.0f + DRAFT_ROW_COST * static_cast<float>(k));
            if (rate > best) {
                best = rate;
                keep = k;
            }
        }
        return keep;
    }

    // Record a verified neural proposal. Positions the verifier reached update their pass rate.
    // When every verified draft passes, each trimmed position moves its pass rate a quarter of
    // the way back to its mean confidence, so a trimmed tail recovers without being verified.
    void observe(std::span<const float> confidence, int proposed, int accepted) {
        if (proposed == 0) return;
        const float ratio = static_cast<float>(std::min(proposed, accepted)) / proposed;
        acceptance_ += (ratio - acceptance_) * 0.25f;
        const int block = std::min(static_cast<int>(confidence.size()), MAX_TRIM_DRAFTS);
        if (accepted >= proposed) {
            for (int i = proposed; i < block; ++i) {
                const auto at = static_cast<size_t>(i);
                pass_[at] += (mean_confidence_[at] - pass_[at]) * 0.25f;
            }
        }
        const int n = std::min(proposed, block);
        for (int i = 0; i < n; ++i) {
            const auto at = static_cast<size_t>(i);
            const float passed = i < accepted ? 1.0f : 0.0f;
            pass_[at] += (passed - pass_[at]) * 0.25f;
            mean_confidence_[at] += (confidence[at] - mean_confidence_[at]) * 0.25f;
            if (i >= accepted) break;
        }
    }

private:
    static constexpr int MAX_TRIM_DRAFTS = 5;
    // A draft row adds from under a tenth of a one-row step on large GPUs to about two fifths
    // on smaller GPUs with affine weights. The trim prices it at the low end of that range, so
    // it cuts only drafts with a very low calibrated pass chance. A trimmed position decays
    // back toward its mean confidence and is verified again once later drafts are confident.
    static constexpr float DRAFT_ROW_COST = 0.04f;

    float pass_scale(int i) const {
        const auto at = static_cast<size_t>(i);
        return mean_confidence_[at] > 0.0f ? pass_[at] / mean_confidence_[at] : 1.0f;
    }

    float acceptance_ = 1.0f;
    std::array<float, MAX_TRIM_DRAFTS> pass_{1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    std::array<float, MAX_TRIM_DRAFTS> mean_confidence_{1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
};

struct BatchDraftLane {
    int proposed = 0;
    int neural_drafts = 0;
    std::span<const float> confidence{};
    const DsparkDraftBudget* budget = nullptr;
};

// Monotone marginal decay for copy and splice continuation slots. Copy tokens
// do not inherit neural tail confidence.
inline float copy_batch_marginal_score(int pos) {
    return 0.90f * std::pow(0.88f, static_cast<float>(std::max(0, pos)));
}

// Prefix-monotone marginal expected acceptance gain for slot `pos` of `lane`.
inline float batch_draft_marginal_score(const BatchDraftLane& lane, int pos) {
    const int neural = std::clamp(lane.neural_drafts, 0, std::max(0, lane.proposed));
    const bool has_copy = lane.proposed > neural;
    if (pos >= neural) {
        return copy_batch_marginal_score(pos);
    }
    float survival = 1.0f;
    for (int k = 0; k <= pos; ++k) {
        float prob = 0.5f;
        if (static_cast<size_t>(k) < lane.confidence.size()) {
            const float raw = lane.confidence[static_cast<size_t>(k)];
            prob = lane.budget ? lane.budget->calibrated_pass_prob(k, raw)
                               : (std::isfinite(raw) ? std::clamp(raw, 0.0f, 1.0f) : 0.0f);
        } else if (lane.budget) {
            prob = std::clamp(lane.budget->acceptance(), 0.1f, 0.85f);
        }
        survival *= prob;
    }
    if (has_copy) {
        return std::max(survival, copy_batch_marginal_score(pos));
    }
    return survival;
}

// Allocate `remaining` draft slots across `lanes` within a fixed row budget.
// Round one grants one slot per lane with a legal proposal in rotating order to
// prevent starvation. Remaining slots greedily pick the highest marginal gain.
inline void distribute_priority_batch_drafts(std::span<const BatchDraftLane> lanes,
                                             std::span<int> grants,
                                             int remaining,
                                             size_t first) {
    const size_t n = std::min(lanes.size(), grants.size());
    std::fill(grants.begin(), grants.begin() + static_cast<std::ptrdiff_t>(n), 0);
    if (n == 0 || remaining <= 0) {
        return;
    }
    for (size_t j = 0; j < n && remaining > 0; ++j) {
        const size_t i = (first + j) % n;
        if (lanes[i].proposed > 0) {
            grants[i] = 1;
            --remaining;
        }
    }
    while (remaining > 0) {
        size_t best_lane = n;
        float best_score = -1.0f;
        for (size_t j = 0; j < n; ++j) {
            const size_t i = (first + j) % n;
            if (grants[i] >= lanes[i].proposed) {
                continue;
            }
            const float score = batch_draft_marginal_score(lanes[i], grants[i]);
            if (score > best_score) {
                best_score = score;
                best_lane = i;
            }
        }
        if (best_lane == n) {
            break;
        }
        ++grants[best_lane];
        --remaining;
    }
}

struct DsparkCopyExtConfig {
    int single_draft_cap = 0;   // min(MAX_SINGLE_VERIFY_ROWS - 1, max_emit - 1, cap_left - 1, ring_slack - 1)
    int draft_limit = 0;        // min(copy_k, single_draft_cap)
    int dspark_limit = 0;       // The adaptive or fixed neural budget after block and row caps.
    bool fixed_copy_k = false;  // true when VESPERFORGE_DSV41_COPY_DRAFT_K is explicitly set
    int ext_max = MAX_SINGLE_VERIFY_ROWS - 1;  // 0 selects stock control; 1..15 caps total drafts
};

inline bool dspark_copy_ext_is_stock(const DsparkCopyExtConfig& cfg) {
    return cfg.ext_max == 0;
}

inline int dspark_copy_ext_ceiling(const DsparkCopyExtConfig& cfg) {
    if (dspark_copy_ext_is_stock(cfg)) {
        return std::min(cfg.draft_limit, cfg.dspark_limit);
    }
    const int base = cfg.fixed_copy_k ? cfg.draft_limit : cfg.single_draft_cap;
    return std::min(base, cfg.ext_max);
}

struct DsparkCopySplice {
    int kept = 0;    // Leading neural drafts kept in place.
    int copied = 0;  // History tokens written after them.
};

// Continue a neural DSpark block with history tokens. The stock control appends copy rows
// only when every neural draft continues the newest slot entry of the committed suffix. Otherwise
// each history position of the current input found by the backward key (committed suffix,
// input) or the forward key (input, leading drafts) scores the `kept` drafts it repeats plus
// the `back` committed inputs before it. A position qualifies when it repeats the whole block
// over at least six tokens, at least two drafts over at least seven tokens, or at least four
// drafts. The highest score wins, then the most kept drafts, then the newest position. The
// drafts after the kept prefix are replaced by history tokens up to the copy ceiling.
template <class CopyIndex, class Stops>
inline DsparkCopySplice splice_and_extend(const CopyIndex& copy,
                                          uint32_t anchor_token,
                                          std::span<uint32_t> drafts,
                                          int dspark_count,
                                          size_t proposal_size,
                                          const DsparkCopyExtConfig& cfg,
                                          Stops&& stops) {
    const DsparkCopySplice none{dspark_count, 0};
    const int ceiling = dspark_copy_ext_ceiling(cfg);
    if (dspark_count <= 0 || static_cast<size_t>(dspark_count) != proposal_size) {
        return none;
    }
    const auto block = drafts.first(static_cast<size_t>(dspark_count));
    if (dspark_copy_ext_is_stock(cfg)) {
        const int extension = ceiling - dspark_count;
        if (extension <= 0) return none;
        return {dspark_count, copy.propose(anchor_token, block, extension,
                                           drafts.subspan(static_cast<size_t>(dspark_count)),
                                           std::forward<Stops>(stops), 0, 1)};
    }
    std::optional<typename CopyIndex::Splice> best;
    int best_span = 0;
    copy.visit_splices(anchor_token, block, [&](const typename CopyIndex::Splice& at) {
        const int span = at.back + 1 + at.kept;
        const bool qualifies = (at.kept == dspark_count && span >= 6) ||
                               (at.kept >= 2 && span >= 7) || at.kept >= 4;
        if (!qualifies || at.kept >= ceiling) return;
        if (!best || span > best_span || (span == best_span && at.kept > best->kept)) {
            best = at;
            best_span = span;
        }
    });
    if (!best) return none;
    const int copied = copy.copy_splice(*best, ceiling - best->kept,
                                        drafts.subspan(static_cast<size_t>(best->kept)),
                                        std::forward<Stops>(stops));
    return copied > 0 ? DsparkCopySplice{best->kept, copied} : none;
}

inline void settle_dspark_copy_window(CopyDraftWindow& window,
                                      int draft_count,
                                      int dspark_count,
                                      int accepted_drafts,
                                      const DsparkCopyExtConfig& cfg) {
    if (draft_count > dspark_count && !dspark_copy_ext_is_stock(cfg)) {
        window.settle(draft_count, accepted_drafts, false);
    } else {
        window.settle(0, 0);
    }
}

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
    std::array<uint32_t, MAX_VERIFY_ROWS_PER_LANE> emitted{};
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

// Row format of the Engram tables. Zero bits select FP8.
struct EngramTableFormat {
    int affine_bits = 0;
    int affine_group_size = 0;
};

struct DecodePrewarmStats {
    size_t affine_shapes = 0;
    size_t shared_shapes = 0;
    size_t dispatches = 0;
};

// Compile deduplicated multi-row affine decode and shared FFN kernels at load time.
DecodePrewarmStats prewarm_decode(const Model& model);

// Compile the length and row dependent kernels of a single-lane request at load time: run a
// scratch session past the attention window and the indexer thresholds, then propose every
// DSpark block size, decode one row and verify 1 to MAX_SINGLE_VERIFY_ROWS rows. Include
// synthetic Engram inputs in the format of `engram_table`. A positive `dspark_batch_k` also
// proposes for two to four lanes with up to that many drafts each. Returns the decode steps
// run and frees the scratch session without changing dispatch counters.
size_t prewarm_request(const Model& model, bool use_cone, std::optional<EngramTableFormat> engram_table,
                       int dspark_batch_k = 0);

// Compile the narrow sparse attention variants when a session installs the candidate plan.
size_t prewarm_decode(const Config& cfg, vf::precision::Plan plan);

}  // namespace vf::dsv41
