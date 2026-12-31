#pragma once

#include "plan_compare.hpp"
#include "dflash2.hpp"
#include "flash_dflash2.hpp"
#include "qwen35_decode_eval.hpp"
#include "sampling_readout.hpp"
#include "session_transaction.hpp"
#include "text_readout.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace vf {

inline bool qwen27_verify_fence(size_t layers, size_t width, int rows, int max_past) {
    constexpr int block_k = qwen27_pair_sdpa::nax_block_k;
    const auto blocks = (int64_t{max_past} + rows + block_k - 1) / block_k;
    const auto partial_bytes = (layers / 4) * width * rows * qwen35::query_heads *
        blocks * (qwen35::head_dim * sizeof(uint16_t) + 2 * sizeof(float));
    if (max_past <= 32 * 1024 || partial_bytes < (64ULL << 20) ||
        !precision::current().has(precision::c_verify_nax_sdpa)) {
        return false;
    }
    // Set VESPERFORGE_QWEN27_VERIFY_FENCE=0 to use unfenced verification for A/B runs.
    const auto* setting = std::getenv("VESPERFORGE_QWEN27_VERIFY_FENCE");
    return !setting || std::string_view(setting) != "0";
}

struct Qwen27DFlash2TapBuffer {
    int hidden_size = 0;
    int sliding_window = 2048;
    int num_taps = 0;
    std::unordered_map<int, int> layer_to_slot;
    std::vector<std::vector<dflash2::Array>> slot_chunks;
    std::vector<std::vector<int>> slot_positions;

    Qwen27DFlash2TapBuffer() = default;

    Qwen27DFlash2TapBuffer(const dflash2::DFlash2Config& cfg, int num_model_layers)
        : hidden_size(cfg.hidden_size),
          sliding_window(cfg.sliding_window),
          num_taps(static_cast<int>(cfg.target_layer_ids.size())),
          slot_chunks(static_cast<size_t>(num_taps)),
          slot_positions(static_cast<size_t>(num_taps)) {
        cfg.validate();
        if (num_model_layers <= 0) {
            throw std::invalid_argument("Qwen27DFlash2TapBuffer: invalid model layer count");
        }
        for (int slot = 0; slot < num_taps; ++slot) {
            const int lid = cfg.target_layer_ids[static_cast<size_t>(slot)];
            if (lid < 0 || lid >= num_model_layers) {
                throw std::invalid_argument("Qwen27DFlash2TapBuffer: tap target layer exceeds model layers");
            }
            if (!layer_to_slot.emplace(lid, slot).second) {
                throw std::invalid_argument("Qwen27DFlash2TapBuffer: duplicate target layer id");
            }
        }
    }

    void clear() noexcept {
        for (auto& chunks : slot_chunks) chunks.clear();
        for (auto& pos : slot_positions) pos.clear();
    }

    bool empty() const noexcept {
        for (const auto& chunks : slot_chunks) {
            if (!chunks.empty()) return false;
        }
        return true;
    }

    size_t buffered_rows(int slot = 0) const {
        if (slot < 0 || slot >= num_taps) {
            throw std::out_of_range("Qwen27DFlash2TapBuffer: slot out of range");
        }
        return slot_positions[static_cast<size_t>(slot)].size();
    }

    const dflash2::Array* observe(int layer_idx, const dflash2::Array& hidden,
                                  int chunk_start_pos, int total_prompt_tokens,
                                  bool eager_eval = false) {
        const auto it = layer_to_slot.find(layer_idx);
        if (it == layer_to_slot.end()) {
            return nullptr;
        }
        if (chunk_start_pos < 0 || total_prompt_tokens <= 0) {
            throw std::invalid_argument("Qwen27DFlash2TapBuffer: invalid prompt position bounds");
        }
        if (hidden.ndim() != 2 || hidden.shape(1) != hidden_size) {
            throw std::invalid_argument("Qwen27DFlash2TapBuffer: hidden tensor shape mismatch");
        }
        const int rows = hidden.shape(0);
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
        dflash2::Array tail = sliced
            ? dflash2::mx::slice(hidden, {take_begin, 0}, {take_end, hidden_size})
            : hidden;
        if (tail.dtype() != dflash2::mx::bfloat16) {
            tail = dflash2::mx::astype(std::move(tail), dflash2::mx::bfloat16);
        } else if (sliced) {
            tail = dflash2::mx::copy(std::move(tail));
        }
        if (!tail.flags().row_contiguous) {
            tail = dflash2::mx::contiguous(std::move(tail));
        }
        if (eager_eval) {
            dflash2::mx::eval(tail);
        }

        const size_t slot = static_cast<size_t>(it->second);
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
            throw std::logic_error("Qwen27DFlash2TapBuffer: uninitialized tap buffer");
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
            throw std::runtime_error("Qwen27DFlash2TapBuffer: missing tap slot data during flush");
        }
        const auto& positions = slot_positions[0];
        const int tail_rows = static_cast<int>(positions.size());
        for (int i = 1; i < tail_rows; ++i) {
            if (positions[static_cast<size_t>(i)] <= positions[static_cast<size_t>(i - 1)]) {
                clear();
                throw std::runtime_error("Qwen27DFlash2TapBuffer: tap positions must strictly increase");
            }
        }
        std::vector<dflash2::Array> per_slot;
        per_slot.reserve(static_cast<size_t>(num_taps));
        for (int s = 0; s < num_taps; ++s) {
            const size_t idx = static_cast<size_t>(s);
            if (slot_positions[idx] != positions) {
                clear();
                throw std::runtime_error("Qwen27DFlash2TapBuffer: tap slot position mismatch");
            }
            int chunk_rows = 0;
            for (const auto& c : slot_chunks[idx]) {
                chunk_rows += c.shape(0);
            }
            if (chunk_rows != tail_rows) {
                clear();
                throw std::runtime_error("Qwen27DFlash2TapBuffer: tap slot row count mismatch");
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

struct Qwen27DFlash2Mark {
    dflash2::DFlash2State state;
    flash_dflash2::FlashDFlash2Sentinel sentinel;
    int expected_prompt_tokens;
    bool valid;
};

struct Qwen27DFlash2Session {
    using Stats = flash_dflash2::FlashDFlash2Session::Stats;

    std::shared_ptr<const dflash2::DFlash2Model> model;
    dflash2::DFlash2State state;
    Qwen27DFlash2TapBuffer tap_buffer;
    flash_dflash2::FlashDFlash2Sentinel sentinel;
    dflash2::DFlash2Proposal pending_draft;
    int32_t pending_position = -1;
    bool pending_from_copy = false;
    Stats stats{};
    bool valid = true;
    int expected_prompt_tokens = 0;

    Qwen27DFlash2Session(std::shared_ptr<const dflash2::DFlash2Model> dflash_model, int num_model_layers)
        : model(std::move(dflash_model)),
          state([&] {
              if (!model) {
                  throw std::invalid_argument("Qwen27DFlash2Session: null DFlash2Model");
              }
              model->config.validate();
              if (model->config.tap_adapter != dflash2::TapAdapter::SingleStreamPostLayer) {
                  throw std::invalid_argument("Qwen27DFlash2Session: requires TapAdapter::SingleStreamPostLayer");
              }
              return model->create_state();
          }()),
          tap_buffer(model->config, num_model_layers) {}

    void clear_pending() noexcept {
        pending_draft.draft_tokens.clear();
        pending_position = -1;
        pending_from_copy = false;
    }

    std::optional<Qwen27DFlash2Mark> capture(bool preserve) {
        if (!preserve) return std::nullopt;
        tap_buffer.flush_to_state(*model, state);
        return Qwen27DFlash2Mark{state, sentinel, expected_prompt_tokens, valid};
    }

    void restore(const Qwen27DFlash2Mark& mark) {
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
        return valid && !pending_draft.draft_tokens.empty() && pending_position == position;
    }

    void set_expected_prompt_tokens(int total_tokens) noexcept {
        expected_prompt_tokens = total_tokens > 0 ? total_tokens : 0;
    }
};

inline bool valid_qwen27_vocab_hidden(const Weights& weights, const std::string& prefix,
                                      int vocab_size, int hidden_size, bool allow_iq4_nl) {
    if (weights.has_streamed_embedding(prefix)) {
        return weights.streamed_embed.vocab_size == vocab_size &&
               weights.streamed_embed.hidden_size == hidden_size;
    }
    if (const auto* head = weights.packed_projection(prefix)) {
        return head->n == vocab_size && head->k == hidden_size;
    }
    const auto& w = weights.get(prefix + ".weight");
    if (w.ndim() != 2 || w.shape(0) != vocab_size) return false;
    if (weights.is_iq4_nl(prefix)) {
        return allow_iq4_nl && !weights.has(prefix + ".scales") &&
               w.dtype() == mx::uint8 && w.shape(1) > 0 &&
               (w.shape(1) % iq4_nl::block_bytes) == 0 &&
               (w.shape(1) / iq4_nl::block_bytes) * iq4_nl::block_elements == hidden_size;
    }
    if (weights.has(prefix + ".scales")) {
        const auto& scales = weights.get(prefix + ".scales");
        const int group_size = weights.quant(prefix).group_size;
        return group_size > 0 && scales.ndim() == 2 && scales.shape(0) == vocab_size &&
               scales.shape(1) * group_size == hidden_size;
    }
    return w.shape(1) == hidden_size;
}

inline constexpr auto dflash2_nax_verify = precision::c_verify_nax_qmv | precision::c_verify_nax_sdpa;

class Qwen27DFlash2Driver {
public:
    using DenseLayerCaches = std::span<qwen35::Cache>;
    using RotaryEmbedding = attention_detail::RotaryEmbedding;

    struct Layer {
        std::string prefix;
        bool linear;
    };

    static bool has_affine_nax_projections(const Weights& weights, std::span<const Layer> layers,
                                           const std::string& head_name) {
        if (layers.empty() || !weights.ensure_nax_verify_qmv_ready()) return false;
        bool eligible = false;
        const auto accepts = [&](const std::string& prefix) {
            if (!weights.has(prefix + ".scales")) return true;
            const auto params = weights.quant(prefix);
            if (!nax_verify_qmv::supported_bits(params.bits) || weights.mode(prefix) != QuantMode::affine) return false;
            const auto& weight = weights.get(prefix + ".weight");
            const auto& scales = weights.get(prefix + ".scales");
            eligible |= weights.has(prefix + ".biases") &&
                nax_verify_qmv::supported_weights(weight, scales, weights.get(prefix + ".biases"),
                                                  params.group_size, params.bits) &&
                weights.nax_finite_affine_scales.contains(scales.id());
            return true;
        };
        if (!accepts(head_name)) return false;
        for (const auto& layer : layers) {
            for (const char* suffix : {".mlp.gate_proj", ".mlp.up_proj", ".mlp.down_proj"}) {
                if (!accepts(layer.prefix + suffix)) return false;
            }
            if (layer.linear) {
                const auto name = layer.prefix + ".linear_attn";
                for (const char* suffix : {".in_proj_qkv", ".in_proj_z", ".in_proj_a", ".in_proj_b", ".out_proj"}) {
                    if (!accepts(name + suffix)) return false;
                }
            } else {
                const auto name = layer.prefix + ".self_attn";
                for (const char* suffix : {".q_proj", ".k_proj", ".v_proj", ".o_proj"}) {
                    if (!accepts(name + suffix)) return false;
                }
            }
        }
        return eligible;
    }

    struct Lane {
        DenseLayerCaches caches;
        uint32_t tok0;
        const dflash2::DFlash2Proposal& draft;
        int position;
        std::function<bool(uint32_t)> stop_fn;
        dflash2::DFlash2State& dflash_state;
        // Temperature 0 verifies greedily and may carry a lazy `grammar` oracle. Otherwise
        // row r draws its token with the sampling readout at `sample.abs_pos + r`, so the
        // block emits exactly the tokens a plain sampled decode draws (unconstrained only).
        sampling::Params sample{};
        std::function<bool(int committed)> propose_next_fn = {};
        // Optional callback invoked after `commit_context` and before DFlash2 head proposal.
        // Returns a non-empty copy proposal to skip the DFlash2 head pass, or `std::nullopt`.
        std::function<std::optional<dflash2::DFlash2Proposal>(int committed, uint32_t anchor,
                                                              int32_t next_pos)> try_copy_next_fn = {};
        // Optional greedy grammar oracle for lazy unconstrained argmax + single-row masked fallback.
        GreedyGrammarOracle grammar{};
    };

    struct Result {
        // Each emitted token is the prediction from one committed input row.
        // The final prediction is the anchor of the next block.
        std::vector<uint32_t> tokens;
        std::optional<dflash2::DFlash2Proposal> next_draft;
        bool next_from_copy = false;
        bool stopped = false;
        bool nonfinite = false;
    };

    struct Stats {
        uint64_t verify_steps = 0;
        uint64_t draft_tokens = 0;
        uint64_t accepted = 0;
        uint64_t committed = 0;
        uint64_t lm_head_calls = 0;
    };

    Qwen27DFlash2Driver(const Weights& weights, std::span<const Layer> layers,
                        const RotaryEmbedding& rotary, const dflash2::DFlash2Model& draft,
                        std::string embedding_name = "language_model.model.embed_tokens",
                        std::string head_name = "language_model.lm_head")
        : weights_(weights), layers_(layers), rotary_(rotary), draft_(draft),
          embedding_name_(std::move(embedding_name)), head_name_(std::move(head_name)) {
        draft_.config.validate();
        const auto& config = draft_.config;
        if (!valid_qwen27_vocab_hidden(weights_, embedding_name_, config.vocab_size, config.hidden_size, true) ||
            !valid_qwen27_vocab_hidden(weights_, head_name_, config.vocab_size, config.hidden_size, false)) {
            throw std::invalid_argument("Qwen27 DFlash2 target and draft projection shapes differ");
        }
        if (draft_.config.tap_adapter != dflash2::TapAdapter::SingleStreamPostLayer ||
            std::any_of(draft_.config.target_layer_ids.begin(), draft_.config.target_layer_ids.end(),
                        [&](int id) { return id < 0 || static_cast<size_t>(id) >= layers_.size(); })) {
            throw std::invalid_argument("Qwen27 DFlash2 requires valid single-stream post-layer taps");
        }
    }

    const Stats& stats() const { return stats_; }

    std::vector<Result> verify(std::span<const Lane> lanes, int rows_per_lane) {
        validate(lanes, rows_per_lane);
        const int total_rows = static_cast<int>(lanes.size()) * rows_per_lane;
        std::array<uint32_t, 32> ids{};
        std::array<int32_t, 32 * 3> positions{};
        std::vector<transaction::DenseMark> before;
        before.reserve(lanes.size() * layers_.size());
        for (const auto& lane : lanes) {
            for (const auto& cache : lane.caches) {
                before.push_back(transaction::capture(cache));
            }
        }
        for (size_t n = 0; n < lanes.size(); ++n) {
            const auto& lane = lanes[n];
            const int first = static_cast<int>(n) * rows_per_lane;
            ids[first] = lane.tok0;
            std::copy_n(lane.draft.draft_tokens.begin(), rows_per_lane - 1, ids.begin() + first + 1);
            for (int r = 0; r < rows_per_lane; ++r) {
                std::fill_n(positions.begin() + (first + r) * 3, 3, lane.position + r);
            }
        }
        const auto restore = [&](size_t lane) {
            for (size_t layer = 0; layer < layers_.size(); ++layer) {
                auto& cache = lanes[lane].caches[layer];
                const auto& mark = before[lane * layers_.size() + layer];
                transaction::restore(cache, mark);
                if (!mark.kv.present) {
                    cache.keys.reset();
                    cache.values.reset();
                }
            }
        };

        try {
            return run(lanes, rows_per_lane, Array(ids.data(), {total_rows}, mx::uint32),
                       Array(positions.data(), {total_rows, 3}, mx::int32), restore);
        } catch (...) {
            for (size_t n = 0; n < lanes.size(); ++n) {
                restore(n);
            }
            throw;
        }
    }

private:
    struct DeltaMark {
        std::optional<Array> conv_tail, recurrent;
    };

    void validate(std::span<const Lane> lanes, int rows) const {
        if (lanes.empty() || lanes.size() > qwen27_pair_sdpa::max_lanes ||
            rows < 2 || rows > 8 || rows > draft_.config.block_size) {
            throw std::invalid_argument("Qwen27 DFlash2 requires 1 to 4 lanes of 2 to 8 rows");
        }
        const auto vocab = static_cast<uint32_t>(weights_.embedding_vocab(embedding_name_));
        const bool batch_greedy = std::all_of(lanes.begin(), lanes.end(), [](const Lane& lane) {
            return std::isfinite(lane.sample.temperature) && lane.sample.temperature == 0.0f;
        });
        for (size_t n = 0; n < lanes.size(); ++n) {
            const auto& lane = lanes[n];
            const bool has_grammar = static_cast<bool>(lane.grammar);
            const uint32_t allowed_flags = (batch_greedy && has_grammar) ? sampling::flag_mask : 0u;
            if (lane.position < 0 || lane.position > draft_.config.max_position_embeddings - rows ||
                lane.position != lane.dflash_state.committed_length() ||
                lane.caches.size() != layers_.size() || lane.tok0 >= vocab ||
                lane.draft.draft_tokens.size() < static_cast<size_t>(rows - 1) ||
                !std::isfinite(lane.sample.temperature) || lane.sample.temperature < 0.0f ||
                !std::isfinite(lane.sample.presence_penalty) || lane.sample.presence_penalty != 0.0f ||
                (has_grammar && !batch_greedy) ||
                (lane.sample.flags & ~allowed_flags) != 0) {
                throw std::invalid_argument("invalid Qwen27 DFlash2 lane");
            }
            for (int r = 0; r + 1 < rows; ++r) {
                if (lane.draft.draft_tokens[r] >= vocab) {
                    throw std::invalid_argument("invalid Qwen27 DFlash2 proposal");
                }
            }
            for (size_t layer = 0; layer < layers_.size(); ++layer) {
                if (!layers_[layer].linear && lane.caches[layer].length != lane.position) {
                    throw std::invalid_argument("Qwen27 DFlash2 cache length differs from position");
                }
            }
            for (const auto& earlier : lanes.first(n)) {
                if (&lane.dflash_state == &earlier.dflash_state ||
                    (std::less<const qwen35::Cache*>{}(lane.caches.data(), earlier.caches.data() + layers_.size()) &&
                     std::less<const qwen35::Cache*>{}(earlier.caches.data(), lane.caches.data() + layers_.size()))) {
                    throw std::invalid_argument("Qwen27 DFlash2 lanes must own independent state");
                }
            }
        }
    }

    static Array take_rows(const Array& array, int first, int count) {
        return mx::slice(array, {first, 0}, {first + count, array.shape(1)});
    }

    Array delta_rows(const std::string& name, const Array& input, std::span<const Lane> lanes,
                     size_t layer, int rows, std::span<DeltaMark> saved, bool exact_lanes) const {
        auto projected = attention_detail::delta_inputs(weights_, name, input, exact_lanes);
        std::array<AttentionCache*, qwen27_pair_sdpa::max_lanes> caches{};
        for (size_t n = 0; n < lanes.size(); ++n) {
            caches[n] = &lanes[n].caches[layer].delta;
        }
        const auto save = [&](int lane, int row, const AttentionCache& cache) {
            if (!saved.empty()) {
                saved[static_cast<size_t>(lane) * (rows - 1) + row] = {cache.conv_tail, cache.recurrent};
            }
        };
        constexpr auto variant = attention_detail::DeltaVariant::DenseQwen;
        const bool fused = gdn::decode_enabled();
        if (auto out = attention_detail::delta_state_rows(
                weights_, name, projected, {caches.data(), lanes.size()}, rows, variant, fused, save)) {
            return *out;
        }
        std::vector<Array> out;
        out.reserve(lanes.size() * rows);
        for (size_t n = 0; n < lanes.size(); ++n) {
            auto& cache = *caches[n];
            for (int r = 0; r < rows; ++r) {
                out.push_back(attention_detail::delta_state(
                    weights_, name, projected.segment(static_cast<int>(n) * rows + r, 1),
                    cache, variant, fused));
                if (r + 1 < rows) {
                    save(static_cast<int>(n), r, cache);
                }
            }
        }
        return mx::concatenate(std::move(out), 0);
    }

    // `readout` holds {ok, token} per row: the greedy verify readout or the sampling readout.
    static Result decide(const Lane& lane, const uint32_t* readout, int rows, Stats& stats,
                         const Array* scores = nullptr, int row_offset = 0) {
        Result result;
        if (lane.grammar) {
            std::vector<uint32_t> mask_scratch;
            uint64_t accepted_here = 0;
            for (int r = 0; r < rows; ++r) {
                const bool row_finite = readout[2 * r] != 0;
                const uint32_t unconstrained_tok = readout[2 * r + 1];
                const auto resolved = resolve_greedy_constrained_row(
                    *scores, row_offset, r, row_finite, unconstrained_tok, lane.grammar, mask_scratch,
                    [&](const Array& row_scores, std::span<const uint32_t> mask_words) -> std::pair<bool, uint32_t> {
                        sampling::Params p = lane.sample;
                        p.temperature = 0.0f;
                        p.flags = sampling::flag_mask;
                        auto out = sampling::sample_readout(row_scores, {&p, 1}, mask_words);
                        mx::eval(out);
                        const auto* w = out.data<uint32_t>();
                        return {w[0] != 0u, w[1]};
                    });
                if (!resolved.ok) {
                    result.tokens.clear();
                    result.nonfinite = true;
                    return result;
                }
                const uint32_t token = resolved.token;
                const bool accepted = r + 1 < rows && token == lane.draft.draft_tokens[r];
                result.tokens.push_back(token);
                if (lane.stop_fn && lane.stop_fn(token)) {
                    result.stopped = true;
                    break;
                }
                accepted_here += accepted;
                if (!accepted) break;
            }
            ++stats.verify_steps;
            stats.draft_tokens += rows - 1;
            stats.accepted += accepted_here;
            stats.committed += result.tokens.size();
            return result;
        }
        bool finite = true;
        for (int r = 0; r < rows; ++r) finite &= readout[2 * r] != 0;
        if (!finite) {
            result.nonfinite = true;
            return result;
        }
        ++stats.verify_steps;
        stats.draft_tokens += rows - 1;
        for (int r = 0; r < rows; ++r) {
            const uint32_t token = readout[2 * r + 1];
            const bool accepted = r + 1 < rows && token == lane.draft.draft_tokens[r];
            result.tokens.push_back(token);
            if (lane.stop_fn && lane.stop_fn(token)) {
                result.stopped = true;
                break;
            }
            stats.accepted += accepted;
            if (!accepted) break;
        }
        stats.committed += result.tokens.size();
        return result;
    }

    // One sampling readout row per verified row: lane n row r draws at abs_pos + r.
    static Array sampled_readout(const Array& scores, std::span<const Lane> lanes, int rows) {
        std::vector<sampling::Params> params;
        params.reserve(lanes.size() * static_cast<size_t>(rows));
        for (const auto& lane : lanes) {
            for (int r = 0; r < rows; ++r) {
                auto p = lane.sample;
                p.flags &= ~sampling::flag_mask;
                p.abs_pos += static_cast<uint64_t>(r);
                params.push_back(p);
            }
        }
        return sampling::sample_readout(scores, params, {});
    }

    template<class Finish>
    auto forward_trunk_scores(std::span<const Lane> lanes, int rows, const Array& ids,
                              const Array& positions, std::span<DeltaMark> saved,
                              std::span<std::optional<Array>> taps, Finish&& finish) {
        const size_t marks_per_layer = lanes.size() * (rows - 1);
        const bool exact_lanes = !precision::current().has(precision::c_qwen_dflash_qmm);
        auto context = precision::current();
        const int total_rows = static_cast<int>(lanes.size()) * rows;
        if (lanes.empty() || lanes.size() > qwen27_pair_sdpa::max_lanes || rows != 8 || total_rows > 32) {
            context.plan &= ~precision::c_verify_nax_qmv;
        }
        const auto read_nax_counter = [&]() -> uint64_t {
            return total_rows <= 8 ? nax_verify_qmv::calls[static_cast<size_t>(total_rows)]
                                   : nax_verify_qmv::wide_calls;
        };
        const bool nax = context.has(precision::c_verify_nax_qmv);
        const auto nax_before = nax ? read_nax_counter() : 0;
        context.default_row_exact_qmv = exact_lanes;
        const precision::Scope scope(context);

        auto x = weights_.embedding(ids, embedding_name_);
        if (x.dtype() != mx::bfloat16 || x.ndim() != 2 || x.shape(1) != draft_.config.hidden_size) {
            throw std::invalid_argument("Qwen27 DFlash2 target embeddings must match the BF16 trunk");
        }
        constexpr int eval_group = 8;
        const int max_past = std::ranges::max_element(lanes, {}, &Lane::position)->position;
        qwen35::DecodeEvaluation pending(eval_group, layers_.size(), lanes.size(),
                                        qwen27_verify_fence(layers_.size(), lanes.size(), rows, max_past));
        const bool fuse_cross = qwen35::decode_cross_norm_enabled();
        std::optional<Array> pre_norm;
        for (size_t layer = 0; layer < layers_.size(); ++layer) {
            const auto& [prefix, linear] = layers_[layer];
            const Array* next_norm_w = fuse_cross
                ? &weights_.get(layer + 1 < layers_.size()
                                    ? layers_[layer + 1].prefix + ".input_layernorm.weight"
                                    : qwen35::norm_name)
                : nullptr;
            auto step_out = qwen35::block_with_attention_fused(weights_, prefix, x, [&](const Array& input) {
                if (linear) {
                    const auto name = prefix + ".linear_attn";
                    auto out = delta_rows(name, input, lanes, layer, rows,
                        saved.empty() ? saved : saved.subspan(layer * marks_per_layer, marks_per_layer), exact_lanes);
                    return weights_.linear(out, name + ".out_proj", exact_lanes);
                }
                const auto name = prefix + ".self_attn";
                std::array<qwen35::Cache*, qwen27_pair_sdpa::max_lanes> caches{};
                for (size_t n = 0; n < lanes.size(); ++n) {
                    caches[n] = &lanes[n].caches[layer];
                }
                auto inputs = qwen35::full_inputs(weights_, name, input, exact_lanes);
                auto state = rows == 1
                    ? qwen35::full_state(weights_, name, inputs, positions, *caches[0], rotary_)
                    : qwen35::full_state_rows_batch(weights_, name, inputs, positions,
                                                   {caches.data(), lanes.size()}, rows, rotary_);
                return weights_.linear(state, name + ".o_proj", exact_lanes);
            }, pre_norm ? &*pre_norm : nullptr, next_norm_w, exact_lanes, 1);
            x = std::move(step_out.hidden);
            pre_norm = std::move(step_out.next_norm);
            for (size_t n = 0; n < taps.size(); ++n) {
                if (draft_.config.target_layer_ids[n] == static_cast<int>(layer)) {
                    taps[n] = x;
                    pending.keep(x);
                }
            }
            if (pre_norm && layers_.size() > eval_group &&
                layer + 1 < layers_.size() && (layer + 1) % eval_group == 0) {
                pending.keep(*pre_norm);
            }
            for (const auto& lane : lanes) pending.keep(lane.caches[layer]);
            if (layers_.size() > eval_group) pending.submit(layer + 1, x);
        }
        auto normed = pre_norm ? std::move(*pre_norm)
                               : qwen35::norm(weights_, x, qwen35::norm_name);
        auto scores = weights_.linear(normed, head_name_, exact_lanes);
        auto result = finish(pending, scores);
        if (nax && read_nax_counter() <= nax_before) {
            throw std::runtime_error(total_rows <= 8
                ? "DFlash2 target did not use an eight-row NAX projection"
                : "DFlash2 target did not use a wide NAX projection");
        }
        return result;
    }

public:
    void dual_block(const Lane& lane, std::span<const uint32_t> ids, std::span<const uint32_t> targets,
                    precision::Context candidate, std::span<plan_compare::DualStats> stats,
                    std::span<uint32_t> exact_tokens) {
        if (ids.size() < 2 || ids.size() > 8 || stats.empty() || stats.size() > ids.size() ||
            targets.size() < stats.size() || exact_tokens.size() < stats.size() || lane.caches.size() != layers_.size()) {
            throw std::invalid_argument("invalid Qwen27 DFlash2 dual block dimensions");
        }
        std::vector<transaction::DenseMark> before;
        before.reserve(lane.caches.size());
        for (const auto& cache : lane.caches) before.push_back(transaction::capture(cache));
        const auto restore = [&] {
            for (size_t i = 0; i < before.size(); ++i) transaction::restore(lane.caches[i], before[i]);
        };
        const auto forward = [&](int rows, precision::Context context) {
            const precision::Scope scope(context);
            std::array<int32_t, 24> positions{};
            for (int i = 0; i < rows; ++i) std::fill_n(positions.data() + i * 3, 3, lane.position + i);
            auto scores = forward_trunk_scores({&lane, 1}, rows, Array(ids.data(), {rows}, mx::uint32),
                Array(positions.data(), {rows, 3}, mx::int32), {}, {},
                [](auto& pending, const Array& scores) {
                    pending.finish(scores);
                    return scores;
                });
            for (size_t i = 0; i < layers_.size(); ++i) {
                if (rows > 1 && !layers_[i].linear) lane.caches[i].length += rows;
            }
            return scores;
        };
        auto exact = candidate;
        exact.plan = precision::exact;
        const int rows = static_cast<int>(ids.size());
        const int committed = static_cast<int>(stats.size());
        try {
            auto cand_scores = forward(rows, candidate);
            restore();
            auto exact_scores = forward(rows, exact);
            std::array<size_t, 9> offsets{};
            std::vector<Array> outputs;
            for (int r = 0; r < committed; ++r) {
                plan_compare::compare_graph(take_rows(exact_scores, r, 1), take_rows(cand_scores, r, 1),
                                            targets[r], outputs);
                offsets[r + 1] = outputs.size();
            }
            mx::eval(outputs);
            for (int r = 0; r < committed; ++r) {
                stats[r] = plan_compare::read_comparison(std::span(outputs).subspan(offsets[r], offsets[r+1] - offsets[r]));
                exact_tokens[r] = stats[r].exact_top1;
            }
            if (committed < rows) {
                restore();
                forward(committed, exact);
            }
        } catch (...) {
            restore();
            throw;
        }
    }

private:
    template<class Restore>
    std::vector<Result> run(std::span<const Lane> lanes, int rows, const Array& ids,
                            const Array& positions, Restore&& restore) {
        const size_t marks_per_layer = lanes.size() * (rows - 1);
        std::vector<DeltaMark> saved(layers_.size() * marks_per_layer);
        std::vector<std::optional<Array>> taps(draft_.config.target_layer_ids.size());
        const bool greedy = std::all_of(lanes.begin(), lanes.end(),
                                        [](const Lane& lane) { return !(lane.sample.temperature > 0.0f); });
        const bool any_grammar = std::any_of(lanes.begin(), lanes.end(),
                                             [](const Lane& lane) { return static_cast<bool>(lane.grammar); });
        const std::tuple<Array, Array, std::optional<Array>> trunk = forward_trunk_scores(lanes, rows, ids, positions, saved, taps,
            [&](auto& pending, const Array& scores) {
                auto readout = greedy ? verify_readout(scores) : sampled_readout(scores, lanes, rows);
                std::vector<Array> features;
                for (const auto& tap : taps) features.push_back(*tap);
                auto tap_concat = mx::concatenate(std::move(features), 1);
                if (any_grammar) {
                    pending.finish(readout, tap_concat, scores);
                    return std::tuple{std::move(readout), std::move(tap_concat), std::optional<Array>(scores)};
                }
                pending.finish(readout, tap_concat);
                return std::tuple{std::move(readout), std::move(tap_concat), std::optional<Array>{}};
            });

        const auto& [readout, tap_concat, kept_scores] = trunk;
        std::vector<Result> results;
        results.reserve(lanes.size());
        std::vector<std::optional<dflash2::DFlash2State>> drafts(lanes.size());
        Stats stats = stats_;
        ++stats.lm_head_calls;
        for (size_t n = 0; n < lanes.size(); ++n) {
            results.push_back(decide(lanes[n], readout.data<uint32_t>() + 2 * n * rows, rows, stats,
                                     kept_scores ? &*kept_scores : nullptr, static_cast<int>(n) * rows));
            if (results.back().nonfinite && (precision::current().effective() & dflash2_nax_verify)) {
                throw NonFiniteMtpLogits();
            }
        }

        // Keep only the selected recurrent states as evaluation roots.
        std::vector<DeltaMark> selected(layers_.size() * lanes.size());
        std::vector<Array> deferred_eval;
        for (size_t layer = 0; layer < layers_.size(); ++layer) {
            if (!layers_[layer].linear) continue;
            for (size_t n = 0; n < lanes.size(); ++n) {
                const size_t count = results[n].tokens.size();
                if (results[n].nonfinite || count == static_cast<size_t>(rows)) continue;
                auto& mark = selected[layer * lanes.size() + n];
                mark = std::move(saved[layer * marks_per_layer + n * (rows - 1) + count - 1]);
                if (mark.conv_tail) deferred_eval.push_back(*mark.conv_tail);
                if (mark.recurrent) deferred_eval.push_back(*mark.recurrent);
            }
        }
        saved.clear();

        // The draft state moves into `drafts`, so its ring keeps one reference and the commit
        // writes the new rows in place instead of copying the whole ring. On an error the
        // state moves back with its cursors restored. The rows written land in the ring slots
        // past the sliding window (the ring holds at least block_size of them), which no
        // attention reads.
        struct DraftCursor {
            int write_cursor, valid_count, next_pos;
            std::vector<int> ring_positions;
        };
        std::vector<std::optional<DraftCursor>> cursors(lanes.size());
        try {
            std::vector<size_t> finite_lanes;
            finite_lanes.reserve(lanes.size());
            for (size_t n = 0; n < lanes.size(); ++n) {
                auto& result = results[n];
                if (result.nonfinite) continue;
                const auto& lane = lanes[n];
                const auto& before = lane.dflash_state;
                DraftCursor cursor{before.write_cursor, before.valid_count, before.next_pos, before.ring_positions};
                drafts[n].emplace(std::move(lane.dflash_state));
                cursors[n] = std::move(cursor);
                finite_lanes.push_back(n);
            }
            if (finite_lanes.size() >= 2 && dflash2::batch_propose_enabled()) {
                std::vector<dflash2::DFlash2Model::CommitItem> commit_items;
                commit_items.reserve(finite_lanes.size());
                for (size_t n : finite_lanes) {
                    const auto& lane = lanes[n];
                    const int count = static_cast<int>(results[n].tokens.size());
                    std::vector<int> pos(static_cast<size_t>(count));
                    for (int i = 0; i < count; ++i) pos[static_cast<size_t>(i)] = lane.position + i;
                    commit_items.push_back(dflash2::DFlash2Model::CommitItem{
                        &*drafts[n], take_rows(tap_concat, static_cast<int>(n) * rows, count), std::move(pos)});
                }
                draft_.commit_context_batch(commit_items, &deferred_eval);
            } else {
                for (size_t n : finite_lanes) {
                    const auto& lane = lanes[n];
                    const int count = static_cast<int>(results[n].tokens.size());
                    draft_.commit_context(*drafts[n], take_rows(tap_concat, static_cast<int>(n) * rows, count),
                                          lane.position, &deferred_eval);
                }
            }

            std::vector<size_t> propose_lanes;
            propose_lanes.reserve(finite_lanes.size());
            for (size_t n : finite_lanes) {
                auto& result = results[n];
                const auto& lane = lanes[n];
                const auto& draft_state = *drafts[n];
                const uint32_t anchor = result.tokens.back();
                const int committed = static_cast<int>(result.tokens.size());
                if (!result.stopped &&
                    anchor < static_cast<uint32_t>(draft_.config.vocab_size)) {
                    if (lane.try_copy_next_fn) {
                        if (auto copied = lane.try_copy_next_fn(committed, anchor, lane.position + committed)) {
                            if (!copied->draft_tokens.empty()) {
                                result.next_draft = std::move(*copied);
                                result.next_from_copy = true;
                                continue;
                            }
                        }
                    }
                    if (draft_state.next_pos <= draft_.config.max_position_embeddings - draft_.config.block_size &&
                        (!lane.propose_next_fn || lane.propose_next_fn(committed))) {
                        propose_lanes.push_back(n);
                    }
                }
            }

            if (propose_lanes.size() >= 2 && dflash2::batch_propose_enabled()) {
                const int B = draft_.config.block_size;
                const int W_p = static_cast<int>(propose_lanes.size());
                std::vector<uint32_t> all_blk_ids(static_cast<size_t>(W_p) * static_cast<size_t>(B),
                                                  static_cast<uint32_t>(draft_.config.mask_token_id));
                for (int w = 0; w < W_p; ++w) {
                    all_blk_ids[static_cast<size_t>(w) * static_cast<size_t>(B)] =
                        results[propose_lanes[static_cast<size_t>(w)]].tokens.back();
                }
                Array all_blk_embeds = weights_.embedding(
                    Array(all_blk_ids.data(), {W_p * B}, mx::uint32), embedding_name_);
                std::vector<dflash2::DFlash2Model::ProposeItem> propose_items;
                propose_items.reserve(static_cast<size_t>(W_p));
                for (int w = 0; w < W_p; ++w) {
                    const size_t n = propose_lanes[static_cast<size_t>(w)];
                    const auto& lane = lanes[n];
                    auto sample = lane.sample;
                    sample.flags &= ~sampling::flag_mask;
                    sample.abs_pos += results[n].tokens.size();
                    propose_items.push_back(dflash2::DFlash2Model::ProposeItem{
                        &*drafts[n], results[n].tokens.back(),
                        take_rows(all_blk_embeds, w * B, B), sample, -1});
                }
                auto context = precision::current();
                context.plan = precision::exact;
                const precision::Scope exact(context);
                auto proposals = draft_.propose_blocks_with_embeddings_batch(
                    propose_items,
                    [&](const Array& hidden) {
                        ++stats.lm_head_calls;
                        return weights_.linear(hidden, head_name_, false);
                    },
                    deferred_eval);
                deferred_eval.clear();
                for (int w = 0; w < W_p; ++w) {
                    results[propose_lanes[static_cast<size_t>(w)]].next_draft =
                        std::move(proposals[static_cast<size_t>(w)]);
                }
            } else {
                for (size_t n : propose_lanes) {
                    auto& result = results[n];
                    const auto& lane = lanes[n];
                    const auto& draft_state = *drafts[n];
                    const uint32_t anchor = result.tokens.back();
                    const int B = draft_.config.block_size;
                    std::vector<uint32_t> blk_ids(static_cast<size_t>(B),
                                                  static_cast<uint32_t>(draft_.config.mask_token_id));
                    blk_ids[0] = anchor;
                    Array blk_embeds = weights_.embedding(Array(blk_ids.data(), {B}, mx::uint32), embedding_name_);
                    auto sample = lane.sample;
                    sample.flags &= ~sampling::flag_mask;
                    sample.abs_pos += result.tokens.size();
                    auto context = precision::current();
                    context.plan = precision::exact;
                    const precision::Scope exact(context);
                    result.next_draft = draft_.propose_block_with_embeddings(
                        draft_state, anchor, blk_embeds,
                        [&](const Array& hidden) {
                            ++stats.lm_head_calls;
                            return weights_.linear(hidden, head_name_, false);
                        },
                        sample, -1, deferred_eval);
                    deferred_eval.clear();
                }
            }

            if (!deferred_eval.empty()) mx::eval(std::move(deferred_eval));
        } catch (...) {
            for (size_t n = 0; n < lanes.size(); ++n) {
                if (!cursors[n]) continue;
                auto& state = lanes[n].dflash_state;
                state = std::move(*drafts[n]);
                state.write_cursor = cursors[n]->write_cursor;
                state.valid_count = cursors[n]->valid_count;
                state.next_pos = cursors[n]->next_pos;
                state.ring_positions = std::move(cursors[n]->ring_positions);
            }
            throw;
        }

        for (size_t n = 0; n < lanes.size(); ++n) {
            const auto& lane = lanes[n];
            if (results[n].nonfinite) {
                restore(n);
                continue;
            }
            const int count = static_cast<int>(results[n].tokens.size());
            for (size_t layer = 0; layer < layers_.size(); ++layer) {
                auto& cache = lane.caches[layer];
                if (!layers_[layer].linear) {
                    cache.length += count;
                } else if (count < rows) {
                    auto& mark = selected[layer * lanes.size() + n];
                    cache.delta.conv_tail = std::move(mark.conv_tail);
                    cache.delta.recurrent = std::move(mark.recurrent);
                }
            }
            lane.dflash_state = std::move(*drafts[n]);
        }
        stats_ = stats;
        return results;
    }

    const Weights& weights_;
    std::span<const Layer> layers_;
    const RotaryEmbedding& rotary_;
    const dflash2::DFlash2Model& draft_;
    std::string embedding_name_, head_name_;
    Stats stats_;
};

} // namespace vf
