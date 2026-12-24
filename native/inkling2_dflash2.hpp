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
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace vf {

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
        model->commit_context(state, tap_concat, start_pos + take_begin);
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
        auto proposal = model->propose_block_with_embeddings(
            state, anchor_token, blk_embeds,
            [&](const dflash2::Array& h_prop) {
                return inkling2::compute_raw_logits(h_prop, ink_model, true);
            },
            {}, position);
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
                     bool* out_next_armed = nullptr) {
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
            try {
                dflash2::Array logits = inkling2::forward_decode_batch(
                    ink_model, lanes, {&tok_i32, 1}, precision::exact);
                argmax = dflash2::mx::argmax(logits, -1);
                dflash2::Array finite = dflash2::mx::all(dflash2::mx::isfinite(logits));
                dflash2::mx::eval({argmax, finite});
                is_finite = finite.item<bool>();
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
                    ink_model, ink_session, {copy_tokens.data(), rows}, precision::exact, stop_ids);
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

        // 2. DFlash2 draft and greedy exact verification path.
        const bool sentinel_allowed = sentinel.should_use_draft();
        const int draft_pos_limit = std::max(0, cfg.max_position_embeddings - position - 1);
        // The exact plan never takes the NAX attention route, so the exact cap applies here.
        const int effective_row_limit =
            std::min({row_limit, draft_pos_limit, inkling2::inkling2_dspark_pos_cap(position, 1)});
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
                ink_model, ink_session, {tokens.data(), static_cast<size_t>(rows)}, precision::exact, stop_ids);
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

}  // namespace vf
