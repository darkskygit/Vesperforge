#pragma once

// Clean-room Flash-Next / Qwen4 runtime integration for external DFlash2 drafting.

#include "dflash2.hpp"
#include "metal_kernel.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vf::flash_dflash2 {

inline int clamp_even_verify_rows(int block_size, int remaining_budget, int max_rows = 8) noexcept {
    if (remaining_budget <= 1 || block_size < 2 || max_rows < 2) {
        return 0;
    }
    return std::min({block_size, remaining_budget, max_rows}) & ~1;
}

struct FlashDFlash2Sentinel {
    double ema_accept_len = 2.0;
    double alpha = 0.15;
    int min_warmup_steps = 8;
    double disable_threshold = 1.35;
    int low_streak_limit = 4;
    int probe_cooldown_tokens = 64;
    int rearm_min_committed = 3;

    int steps_observed = 0;
    int low_streak = 0;
    int cooldown_tokens = 0;
    bool disabled = false;
    bool bypass = false;

    void reset() noexcept {
        ema_accept_len = 2.0;
        steps_observed = 0;
        low_streak = 0;
        cooldown_tokens = 0;
        disabled = false;
    }

    bool should_use_draft() const noexcept {
        return bypass || !disabled || cooldown_tokens >= probe_cooldown_tokens;
    }

    void observe_plain_decode(int tokens = 1) noexcept {
        if (disabled && tokens > 0) {
            cooldown_tokens += tokens;
        }
    }

    void observe_step(int committed_tokens) noexcept {
        ++steps_observed;
        ema_accept_len = (1.0 - alpha) * ema_accept_len + alpha * static_cast<double>(committed_tokens);
        if (disabled) {
            cooldown_tokens = 0;
            if (committed_tokens >= rearm_min_committed) {
                disabled = false;
                low_streak = 0;
                ema_accept_len = disable_threshold;
            }
            return;
        }
        if (steps_observed >= min_warmup_steps && ema_accept_len < disable_threshold) {
            ++low_streak;
            if (!bypass && low_streak >= low_streak_limit) {
                disabled = true;
                cooldown_tokens = 0;
            }
        } else {
            low_streak = 0;
        }
    }
};

// VESPERFORGE_FLASH_DFLASH2_HC_MEAN4_FUSED=0 disables the fused
// PostLayerHcMean4 Metal kernel and falls back to stock MLX ops.
inline bool hc_mean4_fused_enabled() noexcept {
    const char* v = std::getenv("VESPERFORGE_FLASH_DFLASH2_HC_MEAN4_FUSED");
    return !(v && v[0] == '0' && v[1] == '\0');
}

inline std::atomic<uint64_t> hc_mean4_fused_hits{0};

inline uint64_t hc_mean4_fused_hit_count() noexcept {
    return hc_mean4_fused_hits.load(std::memory_order_relaxed);
}

inline dflash2::Array post_layer_hc_mean4_metal(const dflash2::Array& input, int hidden_size) {
    static const auto kernel = vf::metal_kernel(
        "vf_flash_dflash2_hc_mean4_bf16",
        {"x", "dims"},
        {"out"},
        R"metal(
        #pragma clang fp contract(off)
        const uint rows = uint(dims[0]);
        const uint H = uint(dims[1]);
        const uint row = thread_position_in_grid.y;
        const uint col4 = thread_position_in_grid.x * 4u;
        if (row >= rows || col4 >= H) return;
        const size_t row_in = size_t(row) * size_t(4u * H);
        const size_t row_out = size_t(row) * size_t(H);
        if (col4 + 4u <= H) {
            const packed_bfloat4 s0 = *(const device packed_bfloat4*)(x + row_in + col4);
            const packed_bfloat4 s1 = *(const device packed_bfloat4*)(x + row_in + size_t(H) + col4);
            const packed_bfloat4 s2 = *(const device packed_bfloat4*)(x + row_in + size_t(2u * H) + col4);
            const packed_bfloat4 s3 = *(const device packed_bfloat4*)(x + row_in + size_t(3u * H) + col4);
            packed_bfloat4 r;
            for (uint j = 0; j < 4u; ++j) {
                float sum = ((float(s0[j]) + float(s1[j])) + float(s2[j])) + float(s3[j]);
                r[j] = bfloat16_t(sum * 0.25f);
            }
            *(device packed_bfloat4*)(out + row_out + col4) = r;
        } else {
            for (uint c = col4; c < H; ++c) {
                float sum = ((float(x[row_in + c]) + float(x[row_in + size_t(H) + c])) +
                             float(x[row_in + size_t(2u * H) + c])) +
                            float(x[row_in + size_t(3u * H) + c]);
                out[row_out + c] = bfloat16_t(sum * 0.25f);
            }
        }
        )metal",
        "",
        true,
        false);
    const int rows = input.shape(0);
    const int32_t d[] = {rows, hidden_size};
    dflash2::Array dims(d, {2}, dflash2::mx::int32);
    const int64_t cols4 = (static_cast<int64_t>(hidden_size) + 3LL) / 4LL;
    const int tg_x = static_cast<int>(std::min<int64_t>(cols4, 256LL));
    const int grid_x = static_cast<int>(((cols4 + tg_x - 1LL) / tg_x) * tg_x);
    hc_mean4_fused_hits.fetch_add(1, std::memory_order_relaxed);
    return kernel({input, dims}, {{rows, hidden_size}}, {dflash2::mx::bfloat16},
                  {grid_x, rows, 1}, {tg_x, 1, 1}, {}, std::nullopt, false, {})[0];
}

struct FlashDFlash2TapBuffer {
    int hidden_size = 0;
    int sliding_window = 2048;
    int num_taps = 0;
    dflash2::TapAdapter adapter = dflash2::TapAdapter::NextLayerHcAttnMixed;
    std::unordered_map<int, int> layer_to_slot;
    std::vector<std::vector<dflash2::Array>> slot_chunks;
    std::vector<std::vector<int>> slot_positions;

    FlashDFlash2TapBuffer() = default;

    FlashDFlash2TapBuffer(const dflash2::DFlash2Config& cfg, int num_model_layers)
        : hidden_size(cfg.hidden_size),
          sliding_window(cfg.sliding_window),
          num_taps(static_cast<int>(cfg.target_layer_ids.size())),
          adapter(cfg.tap_adapter),
          slot_chunks(static_cast<size_t>(num_taps)),
          slot_positions(static_cast<size_t>(num_taps)) {
        cfg.validate();
        if (num_model_layers <= 0) {
            throw std::invalid_argument("FlashDFlash2TapBuffer: invalid model layer count");
        }
        const bool next_layer = adapter == dflash2::TapAdapter::NextLayerHcAttnMixed;
        if ((!next_layer && adapter != dflash2::TapAdapter::PostLayerHcMean4) ||
            cfg.is_causal != next_layer) {
            throw std::invalid_argument("Flash DFlash2 tap adapter and draft causality do not match");
        }
        for (int slot = 0; slot < num_taps; ++slot) {
            const int lid = cfg.target_layer_ids[static_cast<size_t>(slot)];
            if (lid < 0 || lid >= num_model_layers - static_cast<int>(next_layer)) {
                throw std::invalid_argument("Flash DFlash2 tap capture layer exceeds model layers");
            }
            if (!layer_to_slot.emplace(lid + static_cast<int>(next_layer), slot).second) {
                throw std::invalid_argument("FlashDFlash2TapBuffer: duplicate target layer id");
            }
        }
    }

    std::optional<int> slot_for(int layer, dflash2::TapAdapter source) const {
        if (source != adapter) return std::nullopt;
        const auto it = layer_to_slot.find(layer);
        return it == layer_to_slot.end() ? std::nullopt : std::optional<int>(it->second);
    }

    int input_width() const {
        if (adapter == dflash2::TapAdapter::PostLayerHcMean4) {
            if (hidden_size > std::numeric_limits<int>::max() / 4) {
                throw std::invalid_argument("FlashDFlash2TapBuffer: hidden_size overflows 4x stream width");
            }
            return 4 * hidden_size;
        }
        return hidden_size;
    }

    dflash2::Array feature(const dflash2::Array& input) const {
        using namespace dflash2;
        if (input.ndim() != 2 || input.shape(1) != input_width()) {
            throw std::invalid_argument("Flash DFlash2 tap input shape mismatch");
        }
        if (adapter == TapAdapter::PostLayerHcMean4) {
            const int rows = input.shape(0);
            const int64_t total_elems = static_cast<int64_t>(rows) * 4LL * static_cast<int64_t>(hidden_size);
            const int64_t cols4 = (static_cast<int64_t>(hidden_size) + 3LL) / 4LL;
            const int64_t tg_x = std::min<int64_t>(cols4, 256LL);
            const int64_t grid_x = tg_x > 0 ? ((cols4 + tg_x - 1LL) / tg_x) * tg_x : 0;
            if (hc_mean4_fused_enabled() &&
                mx::default_device() == mx::Device::gpu &&
                input.dtype() == mx::bfloat16 &&
                rows > 0 && hidden_size > 0 &&
                hidden_size <= std::numeric_limits<int>::max() / 4 &&
                total_elems >= 8LL &&
                grid_x > 0 && grid_x <= std::numeric_limits<int>::max()) {
                return post_layer_hc_mean4_metal(input, hidden_size);
            }
            const auto fp32 = mx::astype(input, mx::float32);
            const auto stream = [&](int i) {
                return mx::slice(fp32, {0, i * hidden_size}, {rows, (i + 1) * hidden_size});
            };
            // Use the same FP32 addition order for one row and grouped rows.
            auto sum = ((stream(0) + stream(1)) + stream(2)) + stream(3);
            return mx::astype(sum * Array(0.25f), mx::bfloat16);
        }
        return input;
    }

    void clear() noexcept {
        for (auto& chunks : slot_chunks) {
            chunks.clear();
        }
        for (auto& pos : slot_positions) {
            pos.clear();
        }
    }

    bool empty() const noexcept {
        for (const auto& chunks : slot_chunks) {
            if (!chunks.empty()) {
                return false;
            }
        }
        return true;
    }

    size_t buffered_rows(int slot = 0) const {
        if (slot < 0 || slot >= num_taps) {
            throw std::out_of_range("FlashDFlash2TapBuffer: slot out of range");
        }
        return slot_positions[static_cast<size_t>(slot)].size();
    }

    const dflash2::Array* observe(int layer_idx, dflash2::TapAdapter source, const dflash2::Array& input,
                                int chunk_start_pos, int total_prompt_tokens, bool eager_eval = false) {
        const auto selected = slot_for(layer_idx, source);
        if (!selected) {
            return nullptr;
        }
        if (chunk_start_pos < 0 || total_prompt_tokens <= 0) {
            throw std::invalid_argument("FlashDFlash2TapBuffer: invalid prompt position bounds");
        }
        if (input.ndim() != 2 || input.shape(1) != input_width()) {
            throw std::invalid_argument("Flash DFlash2 tap input shape mismatch");
        }
        const int rows = input.shape(0);
        if (rows <= 0) {
            return nullptr;
        }
        const int win_start = std::max(0, total_prompt_tokens - sliding_window);
        const int chunk_end = chunk_start_pos + rows;
        if (chunk_end <= win_start || chunk_start_pos >= total_prompt_tokens) {
            return nullptr;
        }
        const int take_begin = std::max(0, win_start - chunk_start_pos);
        const int take_end = std::min(rows, total_prompt_tokens - chunk_start_pos);
        if (take_end <= take_begin) {
            return nullptr;
        }
        const bool sliced = (take_begin > 0 || take_end < rows);
        dflash2::Array tail = feature(sliced
            ? dflash2::mx::slice(input, {take_begin, 0}, {take_end, input_width()})
            : input);
        if (tail.dtype() != dflash2::mx::bfloat16) {
            tail = dflash2::mx::astype(std::move(tail), dflash2::mx::bfloat16);
        } else if (sliced && source == dflash2::TapAdapter::NextLayerHcAttnMixed) {
            tail = dflash2::mx::copy(std::move(tail));
        }
        if (!tail.flags().row_contiguous) {
            tail = dflash2::mx::contiguous(std::move(tail));
        }
        if (eager_eval) {
            // Sever lazy graph references to large prefill intermediates immediately.
            dflash2::mx::eval(tail);
        }

        const size_t slot = static_cast<size_t>(*selected);
        auto& pos_vec = slot_positions[slot];
        pos_vec.reserve(pos_vec.size() + static_cast<size_t>(take_end - take_begin));
        for (int r = take_begin; r < take_end; ++r) {
            pos_vec.push_back(chunk_start_pos + r);
        }
        slot_chunks[slot].push_back(std::move(tail));
        return &slot_chunks[slot].back();
    }

    void flush_to_state(const dflash2::DFlash2Model& model, dflash2::DFlash2State& state) {
        if (num_taps <= 0 || slot_chunks.size() != static_cast<size_t>(num_taps) ||
            slot_positions.size() != static_cast<size_t>(num_taps)) {
            clear();
            throw std::logic_error("FlashDFlash2TapBuffer: uninitialized tap buffer");
        }
        bool any_nonempty = false;
        bool all_nonempty = true;
        for (int s = 0; s < num_taps; ++s) {
            const bool has = !slot_chunks[static_cast<size_t>(s)].empty();
            any_nonempty |= has;
            all_nonempty &= has;
        }
        if (!any_nonempty) {
            clear();
            return;
        }
        if (!all_nonempty) {
            clear();
            throw std::runtime_error("FlashDFlash2TapBuffer: missing tap slot data during flush");
        }
        const auto& positions = slot_positions[0];
        const int tail_rows = static_cast<int>(positions.size());
        for (int i = 1; i < tail_rows; ++i) {
            if (positions[static_cast<size_t>(i)] <= positions[static_cast<size_t>(i - 1)]) {
                clear();
                throw std::runtime_error("FlashDFlash2TapBuffer: tap positions must strictly increase");
            }
        }
        std::vector<dflash2::Array> per_slot;
        per_slot.reserve(static_cast<size_t>(num_taps));
        for (int s = 0; s < num_taps; ++s) {
            const size_t idx = static_cast<size_t>(s);
            if (slot_positions[idx] != positions) {
                clear();
                throw std::runtime_error("FlashDFlash2TapBuffer: tap slot position mismatch");
            }
            int chunk_rows = 0;
            for (const auto& c : slot_chunks[idx]) {
                chunk_rows += c.shape(0);
            }
            if (chunk_rows != tail_rows) {
                clear();
                throw std::runtime_error("FlashDFlash2TapBuffer: tap slot row count mismatch");
            }
            dflash2::Array joined = (slot_chunks[idx].size() == 1)
                ? slot_chunks[idx][0]
                : dflash2::mx::concatenate(slot_chunks[idx], 0);
            per_slot.push_back(std::move(joined));
        }
        dflash2::Array tap_concat = (per_slot.size() == 1)
            ? std::move(per_slot[0])
            : dflash2::mx::concatenate(std::move(per_slot), -1);
        std::vector<int> commit_positions = positions;
        clear();
        model.commit_context(state, tap_concat, commit_positions);
    }
};

struct FlashDFlash2Mark {
    dflash2::DFlash2State state;
    FlashDFlash2Sentinel sentinel;
    int expected_prompt_tokens;
    bool valid;
};

struct FlashDFlash2Session {
    struct Stats {
        uint64_t verify_steps = 0;
        uint64_t draft_tokens = 0;
        uint64_t accepted = 0;
        uint64_t committed = 0;
        uint64_t sentinel_disabled_steps = 0;
        uint64_t propose_calls = 0;
    };

    std::shared_ptr<const dflash2::DFlash2Model> model;
    dflash2::DFlash2State state;
    FlashDFlash2TapBuffer tap_buffer;
    FlashDFlash2Sentinel sentinel;
    std::vector<uint32_t> pending_draft;
    int32_t pending_position = -1;
    bool pending_from_copy = false;
    Stats stats{};
    bool valid = true;
    int expected_prompt_tokens = 0;

    FlashDFlash2Session(std::shared_ptr<const dflash2::DFlash2Model> dflash_model, int num_model_layers)
        : model(std::move(dflash_model)),
          state([&] {
              if (!model) {
                  throw std::invalid_argument("FlashDFlash2Session: null DFlash2Model");
              }
              model->config.validate();
              return model->create_state();
          }()),
          tap_buffer(model->config, num_model_layers) {}

    void clear_pending() noexcept {
        pending_draft.clear();
        pending_position = -1;
        pending_from_copy = false;
    }

    std::optional<FlashDFlash2Mark> capture(bool preserve) {
        if (!preserve) return std::nullopt;
        tap_buffer.flush_to_state(*model, state);
        return FlashDFlash2Mark{state, sentinel, expected_prompt_tokens, valid};
    }

    void restore(const FlashDFlash2Mark& mark) {
        state = mark.state;
        sentinel = mark.sentinel;
        expected_prompt_tokens = mark.expected_prompt_tokens;
        valid = mark.valid;
        tap_buffer.clear();
        clear_pending();
    }

    void reset() {
        state.reset();
        tap_buffer.clear();
        sentinel.reset();
        clear_pending();
        stats = {};
        valid = true;
        expected_prompt_tokens = 0;
    }

    void invalidate() noexcept {
        valid = false;
        clear_pending();
        tap_buffer.clear();
    }

    bool has_pending_draft(int32_t position) const noexcept {
        return valid && !pending_draft.empty() && pending_position == position;
    }

    void set_expected_prompt_tokens(int total_tokens) noexcept {
        expected_prompt_tokens = total_tokens > 0 ? total_tokens : 0;
    }
};

// Cross-lane batch driver for Flash-Next / Qwen4 external DFlash2 commit + proposal.
// Reuses `DFlash2Model::commit_context_batch` and `propose_blocks_with_embeddings_batch`
// with full cursor-level transactional rollback on any exception.
class FlashDFlash2BatchDriver {
public:
    struct LaneInput {
        dflash2::DFlash2State* state = nullptr;
        std::span<const dflash2::Array> captured_taps{};
        int verified_rows = 0;
        int committed_count = 0;
        int32_t position = 0;
        uint32_t next_anchor = 0;
        int remaining_budget = 0;
        bool stopped = false;
        bool nonfinite = false;
        bool allow_draft = false;
        sampling::Params next_sample{};
        std::function<std::optional<std::vector<uint32_t>>(int committed, uint32_t anchor,
                                                           int32_t next_pos)> try_copy_next_fn{};
    };

    struct LaneOutcome {
        std::vector<uint32_t> next_draft;
        bool next_from_copy = false;
        bool proposed_by_dflash = false;
    };

    struct BatchStats {
        uint64_t commit_batch_calls = 0;
        uint64_t propose_batch_calls = 0;
        uint64_t lm_head_calls = 0;
    };

    explicit FlashDFlash2BatchDriver(const dflash2::DFlash2Model& draft) : draft_(draft) {}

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
        const int D = draft_.config.hidden_size;
        const int B = draft_.config.block_size;
        const size_t expected_taps = draft_.config.target_layer_ids.size();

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
                throw std::invalid_argument("FlashDFlash2BatchDriver: null DFlash2State");
            }
            for (size_t prev : finite_lanes) {
                if (lanes[prev].state == lane.state) {
                    throw std::invalid_argument("FlashDFlash2BatchDriver: duplicate DFlash2State");
                }
            }
            if (lane.committed_count < 1 || lane.committed_count > lane.verified_rows ||
                lane.captured_taps.size() != expected_taps) {
                throw std::invalid_argument("FlashDFlash2BatchDriver: invalid lane tap or count");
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
                const int rows = lane.verified_rows;
                std::vector<Array> tap_slices;
                tap_slices.reserve(expected_taps);
                for (const auto& t : lane.captured_taps) {
                    if (t.ndim() != 2 || t.shape(0) != rows || t.shape(1) != D) {
                        throw std::runtime_error("FlashDFlash2BatchDriver: captured tap shape mismatch");
                    }
                    Array sl = (count == rows) ? t : mx::slice(t, {0, 0}, {count, D});
                    if (sl.dtype() != mx::bfloat16) {
                        sl = mx::astype(std::move(sl), mx::bfloat16);
                    }
                    tap_slices.push_back(std::move(sl));
                }
                Array tap_concat = (tap_slices.size() == 1)
                    ? std::move(tap_slices[0])
                    : mx::concatenate(std::move(tap_slices), -1);
                std::vector<int> tap_positions(static_cast<size_t>(count));
                for (int r = 0; r < count; ++r) {
                    tap_positions[static_cast<size_t>(r)] = lane.position + r;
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

            // 2. Partition finite lanes into copy-drafted, DFlash2-proposing, or done.
            std::vector<size_t> propose_lanes;
            propose_lanes.reserve(finite_lanes.size());
            for (size_t n : finite_lanes) {
                const auto& lane = lanes[n];
                const int count = lane.committed_count;
                const int next_rem = lane.remaining_budget - count;
                if (lane.stopped || next_rem <= 1 ||
                    lane.next_anchor >= static_cast<uint32_t>(draft_.config.vocab_size)) {
                    continue;
                }
                if (lane.try_copy_next_fn) {
                    if (auto copied = lane.try_copy_next_fn(count, lane.next_anchor, lane.position + count)) {
                        if (!copied->empty()) {
                            outcomes[n].next_draft = std::move(*copied);
                            outcomes[n].next_from_copy = true;
                            continue;
                        }
                    }
                }
                if (lane.allow_draft &&
                    lane.position + count + B <= draft_.config.max_position_embeddings) {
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
                std::vector<uint32_t> all_blk_ids(static_cast<size_t>(W_p) * static_cast<size_t>(B),
                                                  static_cast<uint32_t>(draft_.config.mask_token_id));
                for (int w = 0; w < W_p; ++w) {
                    all_blk_ids[static_cast<size_t>(w) * static_cast<size_t>(B)] =
                        lanes[propose_lanes[static_cast<size_t>(w)]].next_anchor;
                }
                Array all_blk_embeds = embed_fn(std::span<const uint32_t>(all_blk_ids));
                std::vector<DFlash2Model::ProposeItem> propose_items;
                propose_items.reserve(static_cast<size_t>(W_p));
                for (int w = 0; w < W_p; ++w) {
                    const size_t n = propose_lanes[static_cast<size_t>(w)];
                    const auto& lane = lanes[n];
                    Array emb_w = mx::slice(all_blk_embeds, {w * B, 0}, {(w + 1) * B, D});
                    propose_items.push_back(DFlash2Model::ProposeItem{
                        &*drafts[n], lane.next_anchor, std::move(emb_w),
                        lane.next_sample, lane.position + lane.committed_count});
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
                    std::vector<uint32_t> blk_ids(static_cast<size_t>(B),
                                                  static_cast<uint32_t>(draft_.config.mask_token_id));
                    blk_ids[0] = lane.next_anchor;
                    Array blk_embeds = embed_fn(std::span<const uint32_t>(blk_ids));
                    auto proposal = draft_.propose_block_with_embeddings(
                        *drafts[n], lane.next_anchor, blk_embeds, wrapped_lm_head,
                        lane.next_sample, lane.position + lane.committed_count, deferred_eval, exact_lanes);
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

}  // namespace vf::flash_dflash2
