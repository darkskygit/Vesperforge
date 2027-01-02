#pragma once

// External DFlash2 draft session and orthogonal HistoryCopyDraft chaining for Inkling-2.
// Binds target embed_norm and unpadded unembed, commits unrolled tap hidden states, and
// advances draft context KV across both HistoryCopyDraft hits and DFlash2 verify steps.

#include "dflash2.hpp"
#include "flash_dflash2.hpp"
#include "history_copy.hpp"
#include "inkling2.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vf {

// Set VESPERFORGE_INKLING2_DFLASH2_BATCH=0 to select the per-lane Inkling-2 DFlash2 verify path.
inline bool inkling2_dflash2_batch_enabled() noexcept {
    const char* v = std::getenv("VESPERFORGE_INKLING2_DFLASH2_BATCH");
    return !(v && v[0] == '0' && v[1] == '\0');
}

struct Inkling2DFlash2Session {
    using Stats = flash_dflash2::FlashDFlash2Session::Stats;

    std::shared_ptr<const dflash2::DFlash2Model> model;
    dflash2::DFlash2State state;
    flash_dflash2::FlashDFlash2Sentinel sentinel;
    dflash2::DFlash2Proposal pending_draft;
    int32_t pending_position = -1;
    Stats stats{};
    bool valid = true;
    int expected_prompt_tokens = 0;

    Inkling2DFlash2Session(std::shared_ptr<const dflash2::DFlash2Model> dflash_model,
                           const inkling2::Inkling2Config& ink_cfg)
        : model(std::move(dflash_model)),
          state([&] {
              if (!model) {
                  throw std::invalid_argument("Inkling2DFlash2Session: null DFlash2Model");
              }
              model->config.validate();
              if (model->config.tap_adapter != dflash2::TapAdapter::InklingUnrolled) {
                  throw std::invalid_argument("Inkling2DFlash2Session: requires TapAdapter::InklingUnrolled");
              }
              if (model->config.hidden_size != ink_cfg.hidden_size ||
                  model->config.vocab_size != ink_cfg.vocab_size) {
                  throw std::invalid_argument("Inkling2DFlash2Session: target geometry mismatch");
              }
              const int eff_valid = model->config.effective_valid_vocab_size();
              if (eff_valid != ink_cfg.unpadded_vocab_size) {
                  throw std::invalid_argument(
                      "Inkling2DFlash2Session: valid_vocab_size must match target unpadded vocab");
              }
              const int tap_limit = ink_cfg.num_visits() + 1;
              for (size_t idx = 0; idx < model->config.target_layer_ids.size(); ++idx) {
                  const int lid = model->config.target_layer_ids[idx];
                  if (lid < 0 || lid >= tap_limit) {
                      throw std::invalid_argument("Inkling2DFlash2Session: target_layer_id exceeds unrolled visits");
                  }
                  if (idx > 0 && lid <= model->config.target_layer_ids[idx - 1]) {
                      throw std::invalid_argument(
                          "Inkling2DFlash2Session: target_layer_ids must be strictly increasing");
                  }
              }
              return model->create_state();
          }()) {}

    inkling2::ExternalTapSpec tap_spec() const {
        return {model->config.target_layer_ids, model->config.sliding_window};
    }

    void clear_pending() noexcept {
        pending_draft.draft_tokens.clear();
        pending_position = -1;
    }

    void reset() {
        state.reset();
        sentinel.reset();
        clear_pending();
        stats = {};
        valid = true;
        expected_prompt_tokens = 0;
    }

    void invalidate() noexcept {
        valid = false;
        clear_pending();
    }

    bool has_pending_draft(int32_t position) const noexcept {
        return valid && !pending_draft.draft_tokens.empty() && pending_position == position;
    }

    void set_expected_prompt_tokens(int total_tokens) noexcept {
        expected_prompt_tokens = total_tokens > 0 ? total_tokens : 0;
    }

    void commit_taps(std::vector<dflash2::Array> taps, int start_pos, int chunk_len, bool is_prefill,
                     int valid_tail_start = 0) {
        if (!valid || !model || chunk_len <= 0 || taps.empty()) {
            return;
        }
        const auto& cfg = model->config;
        if (start_pos < 0 || start_pos + chunk_len > cfg.max_position_embeddings) {
            invalidate();
            return;
        }
        if (taps.size() != cfg.target_layer_ids.size()) {
            throw std::runtime_error("Inkling2DFlash2Session: captured tap slot count mismatch");
        }
        const int prev_expected = expected_prompt_tokens;
        if (is_prefill && expected_prompt_tokens > 0 &&
            (start_pos >= expected_prompt_tokens || start_pos + chunk_len >= expected_prompt_tokens)) {
            expected_prompt_tokens = 0;
        }
        int take_begin = 0;
        if (is_prefill && prev_expected > 0) {
            const int win_start = std::max(0, prev_expected - cfg.sliding_window);
            take_begin = std::clamp(win_start - start_pos, 0, chunk_len);
        } else {
            take_begin = std::max(0, chunk_len - cfg.sliding_window);
        }
        take_begin = std::max(take_begin, std::clamp(valid_tail_start, 0, chunk_len));
        if (take_begin >= chunk_len) {
            return;
        }
        std::vector<dflash2::Array> per_slot;
        per_slot.reserve(taps.size());
        for (auto& arr : taps) {
            if (arr.ndim() != 2 || arr.shape(0) != chunk_len || arr.shape(1) != cfg.hidden_size) {
                throw std::runtime_error("Inkling2DFlash2Session: captured tap tensor shape mismatch");
            }
            dflash2::Array slice = (take_begin > 0)
                ? dflash2::mx::slice(arr, {take_begin, 0}, {chunk_len, cfg.hidden_size})
                : std::move(arr);
            if (slice.dtype() != dflash2::mx::bfloat16) {
                slice = dflash2::mx::astype(std::move(slice), dflash2::mx::bfloat16);
            }
            if (!slice.flags().row_contiguous) {
                slice = dflash2::mx::contiguous(std::move(slice));
            }
            per_slot.push_back(std::move(slice));
        }
        dflash2::Array tap_concat = (per_slot.size() == 1)
            ? std::move(per_slot[0])
            : dflash2::mx::concatenate(std::move(per_slot), -1);
        model->commit_context(state, tap_concat, start_pos + take_begin, nullptr, /*exact_lanes=*/!is_prefill);
    }

    bool propose(const inkling2::Inkling2Model& ink_model, uint32_t anchor_token, int32_t position,
                 std::span<const uint32_t> stop_ids) {
        if (!valid || !model) {
            return false;
        }
        const auto& cfg = model->config;
        const int block_size = cfg.block_size;
        const auto valid_vocab = static_cast<uint32_t>(cfg.effective_valid_vocab_size());
        const bool stopped = std::find(stop_ids.begin(), stop_ids.end(), anchor_token) != stop_ids.end();
        if (!sentinel.should_use_draft() || stopped || position < 0 ||
            position + block_size > cfg.max_position_embeddings || anchor_token >= valid_vocab) {
            clear_pending();
            return false;
        }
        std::vector<int32_t> blk_ids(static_cast<size_t>(block_size), cfg.mask_token_id);
        blk_ids[0] = static_cast<int32_t>(anchor_token);
        dflash2::Array blk_embeds = inkling2::embed_tokens_norm(ink_model, blk_ids);
        auto exact_ctx = precision::current();
        exact_ctx.plan = precision::exact;
        const precision::Scope exact_scope(exact_ctx);
        auto proposal = model->propose_block_with_embeddings(
            state, anchor_token, blk_embeds,
            [&](const dflash2::Array& h_prop) {
                return inkling2::compute_raw_logits(h_prop, ink_model, true);
            },
            {}, position, {}, /*exact_lanes=*/true);
        ++stats.propose_calls;
        pending_draft = std::move(proposal);
        pending_position = position;
        return !pending_draft.draft_tokens.empty();
    }

    // Defer post-prefill drafting when HistoryCopyDraft is enabled so a first-step copy hit
    // skips DFlash2 drafting completely.
    bool maybe_prepropose(const inkling2::Inkling2Model& ink_model,
                          const std::optional<HistoryCopyDraft>& history_copy,
                          uint32_t anchor_token, int32_t position,
                          std::span<const uint32_t> stop_ids) {
        if (!valid || !model) {
            return false;
        }
        if (history_copy.has_value()) {
            clear_pending();
            return false;
        }
        return propose(ink_model, anchor_token, position, stop_ids);
    }

    void verify_step(const inkling2::Inkling2Model& ink_model,
                     inkling2::Inkling2Session& ink_session,
                     std::optional<HistoryCopyDraft>& history_copy,
                     uint32_t tok0,
                     int32_t position,
                     int remaining_budget,
                     int context_len,
                     std::span<const uint32_t> stop_ids,
                     std::vector<uint32_t>& committed_out,
                     bool* out_next_armed = nullptr,
                     precision::Plan plan = precision::exact) {
        committed_out.clear();
        if (out_next_armed) {
            *out_next_armed = false;
        }
        if (!valid || !model) {
            throw std::logic_error("Inkling2 DFlash2 verification needs an active session");
        }
        if (ink_session.position() != position) {
            throw std::invalid_argument("Inkling2 DFlash2 position mismatch");
        }
        const auto& cfg = model->config;
        const auto valid_vocab = static_cast<uint32_t>(cfg.effective_valid_vocab_size());
        if (tok0 >= valid_vocab) {
            throw std::invalid_argument("Inkling2 DFlash2 verification token exceeds valid vocabulary");
        }
        if ((plan & ~(precision::c_verify_nax_sdpa | precision::k_inkling2_rot4_kv)) != precision::exact) {
            throw std::invalid_argument("unsupported precision plan for Inkling2 DFlash2 verification");
        }
        const bool nax_sdpa =
            (plan & precision::c_verify_nax_sdpa) != 0 && inkling2::nax_sdpa_available();
        const bool rot4_nax =
            (plan & precision::k_inkling2_rot4_kv) != 0 &&
            inkling2::rot4_kv_available() &&
            dflash2::mx::metal::is_nax_available() &&
            ink_session.has_rot4_pages();
        const precision::Plan effective_plan =
            (nax_sdpa ? precision::c_verify_nax_sdpa : precision::exact) |
            (plan & precision::k_inkling2_rot4_kv);
        if (remaining_budget <= 0) {
            return;
        }
        const auto is_stop = [&](uint32_t tok) {
            return std::find(stop_ids.begin(), stop_ids.end(), tok) != stop_ids.end();
        };

        auto run_plain_row = [&](bool sentinel_allowed, bool keep_draft_active) {
            const auto saved = ink_session.capture_step_mark();
            std::vector<inkling2::Inkling2Session*> lanes{&ink_session};
            const int32_t tok_i32 = static_cast<int32_t>(tok0);
            dflash2::Array argmax(0.0f);
            bool is_finite = false;
            auto eval_plain = [&](precision::Plan step_plan) {
                dflash2::Array logits = inkling2::forward_decode_batch(
                    ink_model, lanes, {&tok_i32, 1}, step_plan);
                argmax = dflash2::mx::argmax(logits, -1);
                dflash2::Array finite = dflash2::mx::all(dflash2::mx::isfinite(logits));
                dflash2::mx::eval({argmax, finite});
                is_finite = finite.item<bool>();
            };
            try {
                eval_plain(effective_plan);
                if (!is_finite && (nax_sdpa || (effective_plan != precision::exact && ink_session.has_rot4_pages()))) {
                    ink_session.restore_step_mark(saved);
                    eval_plain(precision::exact);
                }
            } catch (...) {
                ink_session.restore_step_mark(saved);
                clear_pending();
                throw;
            }
            if (!is_finite) {
                ink_session.restore_step_mark(saved);
                clear_pending();
                throw std::runtime_error("non-finite Inkling2 DFlash2 decode logits");
            }
            const uint32_t next_tok = argmax.data<uint32_t>()[0];
            if (keep_draft_active) {
                commit_taps(ink_session.take_external_taps(), position, 1, false);
                if (!valid) {
                    ink_session.clear_external_taps();
                }
            } else {
                invalidate();
                ink_session.clear_external_taps();
            }
            if (history_copy) {
                history_copy->append({&tok0, 1});
            }
            clear_pending();
            if (!sentinel_allowed) {
                ++stats.sentinel_disabled_steps;
                if (sentinel.disabled) {
                    sentinel.observe_plain_decode(1);
                }
            }
            committed_out.push_back(next_tok);
            ++stats.committed;
            if (valid && !history_copy && remaining_budget > 1 && !is_stop(next_tok) &&
                sentinel.should_use_draft()) {
                const bool armed = propose(ink_model, next_tok, position + 1, stop_ids);
                if (out_next_armed) {
                    *out_next_armed = armed;
                }
            }
        };

        // Exit DFlash2 cleanly before exceeding the draft model context limit.
        if (position + 1 > cfg.max_position_embeddings) {
            run_plain_row(true, false);
            return;
        }

        const int capacity_rows = context_len > 0 ? context_len : ink_model.config.max_position_embeddings;
        const int row_limit = std::min({
            remaining_budget - 1,
            capacity_rows - position - 1,
            ink_model.config.swa_ring_slack - 1,
            dsv41::MAX_COPY_BATCH_EMIT - 1,
        });

        // 1. Orthogonal HistoryCopyDraft path: skip DFlash2 drafting on hit and keep DFlash2 KV aligned.
        std::array<int32_t, 8> copy_tokens{static_cast<int32_t>(tok0)};
        int copied = 0;
        if (history_copy && row_limit > 0) {
            copied = history_copy->propose(
                tok0, position,
                std::min(row_limit, inkling2::inkling2_copy_cap(position, 1)),
                std::span{copy_tokens}.subspan(1),
                is_stop);
        }
        if (copied > 0) {
            const size_t rows = 1 + static_cast<size_t>(copied);
            inkling2::MtpVerifyResult result;
            try {
                result = inkling2::forward_mtp_verify(
                    ink_model, ink_session, {copy_tokens.data(), rows}, effective_plan, stop_ids);
            } catch (...) {
                clear_pending();
                throw;
            }
            int valid_tail = 0;
            auto ext_taps = ink_session.take_external_taps(&valid_tail);
            commit_taps(std::move(ext_taps), position, result.kept_inputs, false, valid_tail);
            if (!valid) {
                ink_session.clear_external_taps();
            }
            clear_pending();
            history_copy->settle(copied, copied, result.accepted_drafts);
            std::array<uint32_t, dsv41::MAX_COPY_BATCH_EMIT> kept_inputs{};
            for (int i = 0; i < result.kept_inputs; ++i) {
                kept_inputs[static_cast<size_t>(i)] = static_cast<uint32_t>(copy_tokens[static_cast<size_t>(i)]);
            }
            history_copy->append({kept_inputs.data(), static_cast<size_t>(result.kept_inputs)});
            history_copy->stats.committed += static_cast<uint64_t>(result.kept_inputs);
            committed_out.reserve(result.emitted.size());
            for (int32_t tok : result.emitted) {
                committed_out.push_back(static_cast<uint32_t>(tok));
            }
            return;
        }

        // 2. DFlash2 draft and greedy verification path.
        const bool sentinel_allowed = sentinel.should_use_draft();
        const int draft_pos_limit = std::max(0, cfg.max_position_embeddings - position - 1);
        // Apply the long-context draft cap matching the active remote attention route.
        const int effective_row_limit =
            std::min({row_limit, draft_pos_limit,
                      inkling2::inkling2_dspark_pos_cap(position, 1, nax_sdpa, rot4_nax)});
        if (sentinel_allowed && !has_pending_draft(position) && effective_row_limit > 0 && !is_stop(tok0)) {
            propose(ink_model, tok0, position, stop_ids);
        }
        int valid_drafts = 0;
        if (sentinel_allowed && pending_position == position) {
            while (valid_drafts < static_cast<int>(pending_draft.draft_tokens.size()) &&
                   pending_draft.draft_tokens[static_cast<size_t>(valid_drafts)] < valid_vocab) {
                ++valid_drafts;
            }
        }
        const int rows = (sentinel_allowed && pending_position == position &&
                          valid_drafts > 0 && effective_row_limit > 0)
            ? std::min({cfg.block_size, valid_drafts + 1, effective_row_limit + 1})
            : 0;
        if (rows < 2) {
            run_plain_row(sentinel_allowed, position + cfg.block_size <= cfg.max_position_embeddings);
            return;
        }

        std::array<int32_t, dsv41::MAX_COPY_BATCH_EMIT> tokens{};
        tokens[0] = static_cast<int32_t>(tok0);
        for (int i = 1; i < rows; ++i) {
            tokens[static_cast<size_t>(i)] = static_cast<int32_t>(
                pending_draft.draft_tokens[static_cast<size_t>(i - 1)]);
        }
        inkling2::MtpVerifyResult result;
        try {
            result = inkling2::forward_mtp_verify(
                ink_model, ink_session, {tokens.data(), static_cast<size_t>(rows)}, effective_plan, stop_ids);
        } catch (...) {
            clear_pending();
            throw;
        }
        int valid_tail = 0;
        auto ext_taps = ink_session.take_external_taps(&valid_tail);
        commit_taps(std::move(ext_taps), position, result.kept_inputs, false, valid_tail);
        if (!valid) {
            ink_session.clear_external_taps();
        }
        const int drafted = rows - 1;
        ++stats.verify_steps;
        stats.draft_tokens += static_cast<uint64_t>(drafted);
        stats.accepted += static_cast<uint64_t>(result.accepted_drafts);
        stats.committed += static_cast<uint64_t>(result.kept_inputs);
        sentinel.observe_step(result.kept_inputs);
        if (history_copy) {
            history_copy->settle(0, drafted, result.accepted_drafts);
            std::array<uint32_t, dsv41::MAX_COPY_BATCH_EMIT> kept_inputs{};
            for (int i = 0; i < result.kept_inputs; ++i) {
                kept_inputs[static_cast<size_t>(i)] = static_cast<uint32_t>(tokens[static_cast<size_t>(i)]);
            }
            history_copy->append({kept_inputs.data(), static_cast<size_t>(result.kept_inputs)});
        }
        committed_out.reserve(result.emitted.size());
        for (int32_t tok : result.emitted) {
            committed_out.push_back(static_cast<uint32_t>(tok));
        }
        clear_pending();
        if (valid && !history_copy && remaining_budget > result.kept_inputs && !committed_out.empty() &&
            !is_stop(committed_out.back()) && sentinel.should_use_draft()) {
            const bool armed = propose(
                ink_model, committed_out.back(), position + result.kept_inputs, stop_ids);
            if (out_next_armed) {
                *out_next_armed = armed;
            }
        }
    }
};

// Cross-lane batch driver for Inkling-2 external DFlash2 commit and proposal.
// Reuses DFlash2Model::commit_context_batch and propose_blocks_with_embeddings_batch
// with full cursor-level transactional rollback on any exception.
class Inkling2DFlash2BatchDriver {
public:
    struct PreProposeItem {
        dflash2::DFlash2State* state = nullptr;
        uint32_t anchor_token = 0;
        int32_t position = 0;
    };

    struct LaneInput {
        dflash2::DFlash2State* state = nullptr;
        std::span<const dflash2::Array> captured_taps{};
        int committed_count = 0;
        int valid_tail_start = 0;
        int32_t position = 0;
        uint32_t next_anchor = 0;
        int remaining_budget = 0;
        bool stopped = false;
        bool nonfinite = false;
        bool commit_taps = true;
        bool allow_draft = false;
    };

    struct LaneOutcome {
        std::vector<uint32_t> next_draft;
        bool proposed_by_dflash = false;
        bool invalidated = false;
    };

    struct BatchStats {
        uint64_t commit_batch_calls = 0;
        uint64_t propose_batch_calls = 0;
        uint64_t lm_head_calls = 0;
    };

    explicit Inkling2DFlash2BatchDriver(const dflash2::DFlash2Model& draft) : draft_(draft) {}

    template <class EmbedFn, class LmHeadFn>
    std::vector<dflash2::DFlash2Proposal> propose_batch(
        std::span<const PreProposeItem> items,
        EmbedFn&& embed_fn,
        LmHeadFn&& lm_head_fn,
        bool exact_lanes = true,
        BatchStats* stats = nullptr) const {
        using namespace dflash2;
        const size_t width = items.size();
        std::vector<DFlash2Proposal> out(width);
        if (width == 0) {
            return out;
        }
        const auto& cfg = draft_.config;
        const int D = cfg.hidden_size;
        const int B = cfg.block_size;
        const auto valid_vocab = static_cast<uint32_t>(cfg.effective_valid_vocab_size());
        for (size_t i = 0; i < width; ++i) {
            if (!items[i].state) {
                throw std::invalid_argument("Inkling2DFlash2BatchDriver: null DFlash2State");
            }
            for (size_t j = 0; j < i; ++j) {
                if (items[j].state == items[i].state) {
                    throw std::invalid_argument("Inkling2DFlash2BatchDriver: duplicate DFlash2State");
                }
            }
            if (items[i].position < 0 || items[i].position + B > cfg.max_position_embeddings ||
                items[i].anchor_token >= valid_vocab) {
                throw std::invalid_argument("Inkling2DFlash2BatchDriver: invalid pre-propose item");
            }
        }
        auto wrapped_lm_head = [&](const Array& h_prop) {
            if (stats) ++stats->lm_head_calls;
            return lm_head_fn(h_prop);
        };
        std::vector<Array> deferred_eval;
        if (width >= 2 && batch_propose_enabled()) {
            std::vector<int32_t> all_blk_ids(width * static_cast<size_t>(B), cfg.mask_token_id);
            for (size_t w = 0; w < width; ++w) {
                all_blk_ids[w * static_cast<size_t>(B)] = static_cast<int32_t>(items[w].anchor_token);
            }
            Array all_blk_embeds = embed_fn(std::span<const int32_t>(all_blk_ids));
            std::vector<DFlash2Model::ProposeItem> propose_items;
            propose_items.reserve(width);
            for (size_t w = 0; w < width; ++w) {
                Array emb_w = mx::slice(all_blk_embeds,
                                        {static_cast<int>(w) * B, 0},
                                        {static_cast<int>(w + 1) * B, D});
                propose_items.push_back(DFlash2Model::ProposeItem{
                    items[w].state, items[w].anchor_token, std::move(emb_w), {}, items[w].position});
            }
            if (stats) ++stats->propose_batch_calls;
            out = draft_.propose_blocks_with_embeddings_batch(
                propose_items, wrapped_lm_head, deferred_eval, exact_lanes);
        } else {
            for (size_t w = 0; w < width; ++w) {
                std::vector<int32_t> blk_ids(static_cast<size_t>(B), cfg.mask_token_id);
                blk_ids[0] = static_cast<int32_t>(items[w].anchor_token);
                Array blk_embeds = embed_fn(std::span<const int32_t>(blk_ids));
                out[w] = draft_.propose_block_with_embeddings(
                    *items[w].state, items[w].anchor_token, blk_embeds, wrapped_lm_head,
                    {}, items[w].position, deferred_eval, exact_lanes);
            }
        }
        if (!deferred_eval.empty()) {
            mx::eval(std::move(deferred_eval));
        }
        return out;
    }

    template <class EmbedFn, class LmHeadFn>
    std::vector<LaneOutcome> commit_and_propose(
        std::span<const LaneInput> lanes,
        EmbedFn&& embed_fn,
        LmHeadFn&& lm_head_fn,
        std::vector<dflash2::Array>& deferred_eval,
        bool exact_lanes = true,
        BatchStats* stats = nullptr) const {
        using namespace dflash2;
        const size_t width = lanes.size();
        std::vector<LaneOutcome> outcomes(width);
        if (width == 0) {
            return outcomes;
        }
        const auto& cfg = draft_.config;
        const int D = cfg.hidden_size;
        const int B = cfg.block_size;
        const auto valid_vocab = static_cast<uint32_t>(cfg.effective_valid_vocab_size());
        const size_t expected_taps = cfg.target_layer_ids.size();

        struct DraftCursor {
            int write_cursor;
            int valid_count;
            int next_pos;
            std::vector<int> ring_positions;
        };
        std::vector<std::optional<DFlash2State>> drafts(width);
        std::vector<std::optional<DraftCursor>> cursors(width);
        std::vector<size_t> finite_lanes;
        finite_lanes.reserve(width);

        for (size_t n = 0; n < width; ++n) {
            const auto& lane = lanes[n];
            if (lane.nonfinite) {
                continue;
            }
            if (!lane.state) {
                throw std::invalid_argument("Inkling2DFlash2BatchDriver: null DFlash2State");
            }
            for (size_t prev : finite_lanes) {
                if (lanes[prev].state == lane.state) {
                    throw std::invalid_argument("Inkling2DFlash2BatchDriver: duplicate DFlash2State");
                }
            }
            if (lane.committed_count < 1) {
                throw std::invalid_argument("Inkling2DFlash2BatchDriver: invalid committed_count");
            }
            if (lane.commit_taps && !lane.captured_taps.empty() &&
                lane.captured_taps.size() != expected_taps) {
                throw std::invalid_argument("Inkling2DFlash2BatchDriver: captured tap slot count mismatch");
            }
            finite_lanes.push_back(n);
        }

        for (size_t n : finite_lanes) {
            auto& st = *lanes[n].state;
            cursors[n] = DraftCursor{st.write_cursor, st.valid_count, st.next_pos, st.ring_positions};
            drafts[n].emplace(std::move(st));
        }

        try {
            // 1. Build per-lane committed tap slices and batch commit_context.
            std::vector<DFlash2Model::CommitItem> commit_items;
            commit_items.reserve(finite_lanes.size());
            for (size_t n : finite_lanes) {
                const auto& lane = lanes[n];
                const int count = lane.committed_count;
                if (!lane.commit_taps) {
                    outcomes[n].invalidated = true;
                    continue;
                }
                if (lane.position < 0 || lane.position + count > cfg.max_position_embeddings) {
                    outcomes[n].invalidated = true;
                    continue;
                }
                if (lane.captured_taps.empty()) {
                    continue;
                }
                int take_begin = std::max(0, count - cfg.sliding_window);
                take_begin = std::max(take_begin, std::clamp(lane.valid_tail_start, 0, count));
                if (take_begin >= count) {
                    continue;
                }
                std::vector<Array> per_slot;
                per_slot.reserve(expected_taps);
                for (const auto& arr : lane.captured_taps) {
                    if (arr.ndim() != 2 || arr.shape(0) < count || arr.shape(1) != D) {
                        throw std::runtime_error(
                            "Inkling2DFlash2BatchDriver: captured tap tensor shape mismatch");
                    }
                    Array slice = (take_begin > 0 || arr.shape(0) != count)
                        ? mx::slice(arr, {take_begin, 0}, {count, D})
                        : arr;
                    if (slice.dtype() != mx::bfloat16) {
                        slice = mx::astype(std::move(slice), mx::bfloat16);
                    }
                    if (!slice.flags().row_contiguous) {
                        slice = mx::contiguous(std::move(slice));
                    }
                    per_slot.push_back(std::move(slice));
                }
                Array tap_concat = (per_slot.size() == 1)
                    ? std::move(per_slot[0])
                    : mx::concatenate(std::move(per_slot), -1);
                const int kept_taps = count - take_begin;
                std::vector<int> tap_positions(static_cast<size_t>(kept_taps));
                for (int r = 0; r < kept_taps; ++r) {
                    tap_positions[static_cast<size_t>(r)] = lane.position + take_begin + r;
                }
                commit_items.push_back(DFlash2Model::CommitItem{
                    &*drafts[n], std::move(tap_concat), std::move(tap_positions)});
            }

            if (commit_items.size() >= 2 && batch_propose_enabled()) {
                if (stats) ++stats->commit_batch_calls;
                draft_.commit_context_batch(commit_items, &deferred_eval, exact_lanes);
            } else {
                for (const auto& item : commit_items) {
                    draft_.commit_context(*item.state, item.tap_concat, item.positions, &deferred_eval, exact_lanes);
                }
            }
            commit_items.clear();

            // 2. Collect lanes eligible for next-step DFlash2 proposal.
            std::vector<size_t> propose_lanes;
            propose_lanes.reserve(finite_lanes.size());
            for (size_t n : finite_lanes) {
                const auto& lane = lanes[n];
                if (outcomes[n].invalidated || !lane.allow_draft || lane.stopped) {
                    continue;
                }
                const int count = lane.committed_count;
                const int next_rem = lane.remaining_budget - count;
                if (next_rem <= 0 || lane.next_anchor >= valid_vocab) {
                    continue;
                }
                if (lane.position + count + B <= cfg.max_position_embeddings) {
                    propose_lanes.push_back(n);
                }
            }

            // 3. Propose next draft blocks (batched when >= 2 lanes propose).
            auto wrapped_lm_head = [&](const Array& h_prop) {
                if (stats) ++stats->lm_head_calls;
                return lm_head_fn(h_prop);
            };
            if (propose_lanes.size() >= 2 && batch_propose_enabled()) {
                const int W_p = static_cast<int>(propose_lanes.size());
                std::vector<int32_t> all_blk_ids(static_cast<size_t>(W_p) * static_cast<size_t>(B),
                                                 cfg.mask_token_id);
                for (int w = 0; w < W_p; ++w) {
                    all_blk_ids[static_cast<size_t>(w) * static_cast<size_t>(B)] =
                        static_cast<int32_t>(lanes[propose_lanes[static_cast<size_t>(w)]].next_anchor);
                }
                Array all_blk_embeds = embed_fn(std::span<const int32_t>(all_blk_ids));
                std::vector<DFlash2Model::ProposeItem> propose_items;
                propose_items.reserve(static_cast<size_t>(W_p));
                for (int w = 0; w < W_p; ++w) {
                    const size_t n = propose_lanes[static_cast<size_t>(w)];
                    const auto& lane = lanes[n];
                    Array emb_w = mx::slice(all_blk_embeds, {w * B, 0}, {(w + 1) * B, D});
                    propose_items.push_back(DFlash2Model::ProposeItem{
                        &*drafts[n], lane.next_anchor, std::move(emb_w),
                        {}, lane.position + lane.committed_count});
                }
                if (stats) ++stats->propose_batch_calls;
                auto proposals = draft_.propose_blocks_with_embeddings_batch(
                    propose_items, wrapped_lm_head, deferred_eval, exact_lanes);
                deferred_eval.clear();
                for (int w = 0; w < W_p; ++w) {
                    const size_t n = propose_lanes[static_cast<size_t>(w)];
                    outcomes[n].next_draft = std::move(proposals[static_cast<size_t>(w)].draft_tokens);
                    outcomes[n].proposed_by_dflash = true;
                }
            } else {
                for (size_t n : propose_lanes) {
                    const auto& lane = lanes[n];
                    std::vector<int32_t> blk_ids(static_cast<size_t>(B), cfg.mask_token_id);
                    blk_ids[0] = static_cast<int32_t>(lane.next_anchor);
                    Array blk_embeds = embed_fn(std::span<const int32_t>(blk_ids));
                    auto proposal = draft_.propose_block_with_embeddings(
                        *drafts[n], lane.next_anchor, blk_embeds, wrapped_lm_head,
                        {}, lane.position + lane.committed_count, deferred_eval, exact_lanes);
                    deferred_eval.clear();
                    outcomes[n].next_draft = std::move(proposal.draft_tokens);
                    outcomes[n].proposed_by_dflash = true;
                }
            }

            if (!deferred_eval.empty()) {
                mx::eval(std::move(deferred_eval));
                deferred_eval.clear();
            }
        } catch (...) {
            for (size_t n : finite_lanes) {
                if (!cursors[n] || !drafts[n]) continue;
                auto& state = *lanes[n].state;
                state = std::move(*drafts[n]);
                state.write_cursor = cursors[n]->write_cursor;
                state.valid_count = cursors[n]->valid_count;
                state.next_pos = cursors[n]->next_pos;
                state.ring_positions = std::move(cursors[n]->ring_positions);
            }
            throw;
        }

        for (size_t n : finite_lanes) {
            *lanes[n].state = std::move(*drafts[n]);
        }
        return outcomes;
    }

private:
    const dflash2::DFlash2Model& draft_;
};

}  // namespace vf
