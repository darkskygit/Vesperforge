#pragma once

#include "dflash2.hpp"
#include "qwen35_decode_eval.hpp"
#include "session_transaction.hpp"
#include "text_readout.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace vf {

class Qwen27DFlash2Driver {
public:
    using DenseLayerCaches = std::span<qwen35::Cache>;
    using RotaryEmbedding = attention_detail::RotaryEmbedding;

    struct Layer {
        std::string prefix;
        bool linear;
    };

    struct Lane {
        DenseLayerCaches caches;
        uint32_t tok0;
        const dflash2::DFlash2Proposal& draft;
        int position;
        std::function<bool(uint32_t)> stop_fn;
        dflash2::DFlash2State& dflash_state;
        float temperature = 0.0f;
        std::mt19937_64* rng = nullptr;
    };

    struct Result {
        // Each emitted token is the prediction from one committed input row.
        // The final prediction is the anchor of the next block.
        std::vector<uint32_t> tokens;
        std::optional<dflash2::DFlash2Proposal> next_draft;
        bool stopped = false;
        bool nonfinite = false;
    };

    struct Stats {
        uint64_t verify_steps = 0;
        uint64_t draft_tokens = 0;
        uint64_t accepted = 0;
        uint64_t committed = 0;
    };

    Qwen27DFlash2Driver(const Weights& weights, std::span<const Layer> layers,
                        const RotaryEmbedding& rotary, const dflash2::DFlash2Model& draft,
                        Array draft_embeddings,
                        std::string embedding_name = "language_model.model.embed_tokens",
                        std::string head_name = "language_model.lm_head")
        : weights_(weights), layers_(layers), rotary_(rotary), draft_(draft),
          draft_embeddings_(std::move(draft_embeddings)), embedding_name_(std::move(embedding_name)),
          head_name_(std::move(head_name)) {
        draft_.config.validate();
        const auto& config = draft_.config;
        if (draft_embeddings_.ndim() != 2 || draft_embeddings_.shape(1) != config.hidden_size ||
            draft_embeddings_.shape(0) <= config.mask_token_id) {
            throw std::invalid_argument("invalid Qwen27 DFlash2 draft embeddings");
        }
        if (weights_.get(embedding_name_ + ".weight").shape(0) != config.vocab_size ||
            weights_.get(head_name_ + ".weight").shape(0) != config.vocab_size) {
            throw std::invalid_argument("Qwen27 DFlash2 target and draft vocabularies differ");
        }
        if (draft_.config.tap_adapter != dflash2::TapAdapter::SingleStreamPostLayer ||
            std::any_of(draft_.config.target_layer_ids.begin(), draft_.config.target_layer_ids.end(),
                        [&](int id) { return static_cast<size_t>(id) >= layers_.size(); })) {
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
        const auto vocab = static_cast<uint32_t>(weights_.get(embedding_name_ + ".weight").shape(0));
        for (size_t n = 0; n < lanes.size(); ++n) {
            const auto& lane = lanes[n];
            if (lane.position < 0 || lane.position > draft_.config.max_position_embeddings - rows ||
                lane.position != lane.dflash_state.committed_length() ||
                lane.caches.size() != layers_.size() || lane.tok0 >= vocab ||
                lane.draft.draft_tokens.size() < static_cast<size_t>(rows - 1) ||
                !std::isfinite(lane.temperature) || lane.temperature < 0.0f) {
                throw std::invalid_argument("invalid Qwen27 DFlash2 lane");
            }
            for (int r = 0; r + 1 < rows; ++r) {
                if (lane.draft.draft_tokens[r] >= vocab ||
                    (lane.temperature > 0.0f &&
                     (!lane.rng || lane.draft.candidate_ids.size() <= static_cast<size_t>(r) ||
                      lane.draft.candidate_probs.size() <= static_cast<size_t>(r)))) {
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
                     std::less<const qwen35::Cache*>{}(earlier.caches.data(), lane.caches.data() + layers_.size())) ||
                    (lane.temperature > 0.0f && earlier.temperature > 0.0f && lane.rng == earlier.rng)) {
                    throw std::invalid_argument("Qwen27 DFlash2 lanes must own independent state");
                }
            }
        }
    }

    static Array take_rows(const Array& array, int first, int count) {
        return mx::slice(array, {first, 0}, {first + count, array.shape(1)});
    }

    Array delta_rows(const std::string& name, const Array& input, std::span<const Lane> lanes,
                     size_t layer, int rows, std::span<DeltaMark> saved) const {
        auto projected = attention_detail::delta_inputs(weights_, name, input, true);
        std::array<AttentionCache*, qwen27_pair_sdpa::max_lanes> caches{};
        for (size_t n = 0; n < lanes.size(); ++n) {
            caches[n] = &lanes[n].caches[layer].delta;
        }
        const auto save = [&](int lane, int row, const AttentionCache& cache) {
            saved[static_cast<size_t>(lane) * (rows - 1) + row] = {cache.conv_tail, cache.recurrent};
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

    static std::vector<float> probabilities(std::span<const float> logits, float temperature) {
        const float peak = *std::max_element(logits.begin(), logits.end());
        std::vector<double> weights;
        weights.reserve(logits.size());
        double sum = 0.0;
        for (float logit : logits) {
            const double weight = std::exp((static_cast<double>(logit) - peak) / temperature);
            weights.push_back(weight);
            sum += weight;
        }
        std::vector<float> probs;
        probs.reserve(logits.size());
        for (double weight : weights) {
            probs.push_back(static_cast<float>(weight / sum));
        }
        return probs;
    }

    static Result decide(const Lane& lane, const float* logits, const uint32_t* readout,
                         int vocab, int rows, std::mt19937_64& rng, Stats& stats) {
        Result result;
        bool finite = true;
        if (readout) {
            for (int r = 0; r < rows; ++r) finite &= readout[2 * r] != 0;
        } else {
            finite = std::all_of(logits, logits + static_cast<size_t>(vocab) * rows,
                                 [](float value) { return std::isfinite(value); });
        }
        if (!finite) {
            result.nonfinite = true;
            return result;
        }
        ++stats.verify_steps;
        stats.draft_tokens += rows - 1;
        for (int r = 0; r < rows; ++r) {
            std::span<const float> scores;
            if (logits) {
                scores = {logits + static_cast<size_t>(r) * vocab, static_cast<size_t>(vocab)};
            }
            const bool has_draft = r + 1 < rows;
            const uint32_t candidate = has_draft ? lane.draft.draft_tokens[r] : 0;
            uint32_t token;
            bool accepted;
            if (lane.temperature == 0.0f) {
                token = readout ? readout[2 * r + 1]
                    : static_cast<uint32_t>(std::max_element(scores.begin(), scores.end()) - scores.begin());
                accepted = has_draft && token == candidate;
            } else {
                const auto target = probabilities(scores, lane.temperature);
                if (has_draft) {
                    const auto verified = dflash2::verify_stochastic_step(
                        candidate, lane.draft.candidate_ids[r], lane.draft.candidate_probs[r], target, rng);
                    token = verified.token;
                    accepted = verified.accepted;
                } else {
                    token = static_cast<uint32_t>(std::discrete_distribution<int>(target.begin(), target.end())(rng));
                    accepted = false;
                }
            }
            result.tokens.push_back(token);
            stats.accepted += accepted;
            if (lane.stop_fn && lane.stop_fn(token)) {
                result.stopped = true;
                break;
            }
            if (!accepted) break;
        }
        stats.committed += result.tokens.size();
        return result;
    }

    template<class Restore>
    std::vector<Result> run(std::span<const Lane> lanes, int rows, const Array& ids,
                            const Array& positions, Restore&& restore) {
        const size_t marks_per_layer = lanes.size() * (rows - 1);
        std::vector<DeltaMark> saved(layers_.size() * marks_per_layer);
        std::vector<std::optional<Array>> taps(draft_.config.target_layer_ids.size());
        auto scope = precision::current();
        scope.default_row_exact_qmv = true;
        const precision::Scope exact(scope);

        auto x = weights_.embedding(ids, embedding_name_);
        if (x.dtype() != mx::bfloat16 || x.ndim() != 2 || x.shape(1) != draft_.config.hidden_size) {
            throw std::invalid_argument("Qwen27 DFlash2 target embeddings must match the BF16 trunk");
        }
        constexpr int eval_group = 8;
        qwen35::DecodeEvaluation pending(eval_group, layers_.size(), lanes.size());
        for (size_t layer = 0; layer < layers_.size(); ++layer) {
            const auto& [prefix, linear] = layers_[layer];
            x = qwen35::block_with_attention(weights_, prefix, x, [&](const Array& input) {
                if (linear) {
                    const auto name = prefix + ".linear_attn";
                    auto out = delta_rows(name, input, lanes, layer, rows,
                        std::span(saved).subspan(layer * marks_per_layer, marks_per_layer));
                    return weights_.linear(out, name + ".out_proj", true);
                }
                const auto name = prefix + ".self_attn";
                std::array<qwen35::Cache*, qwen27_pair_sdpa::max_lanes> caches{};
                for (size_t n = 0; n < lanes.size(); ++n) {
                    caches[n] = &lanes[n].caches[layer];
                }
                auto state = qwen35::full_state_rows_batch(weights_, name,
                    qwen35::full_inputs(weights_, name, input, true), positions,
                    {caches.data(), lanes.size()}, rows, rotary_);
                return weights_.linear(state, name + ".o_proj", true);
            }, true);
            for (size_t n = 0; n < taps.size(); ++n) {
                if (draft_.config.target_layer_ids[n] == static_cast<int>(layer)) {
                    taps[n] = x;
                    pending.keep(x);
                }
            }
            for (const auto& lane : lanes) pending.keep(lane.caches[layer]);
            if (layers_.size() > eval_group) pending.submit(layer + 1, x);
        }
        const int vocab = draft_.config.vocab_size;
        const bool greedy = std::all_of(lanes.begin(), lanes.end(),
                                        [](const Lane& lane) { return lane.temperature == 0.0f; });
        const Array readout = [&] {
            auto scores = weights_.linear(qwen35::norm(weights_, x, qwen35::norm_name), head_name_, true);
            return greedy ? verify_readout(scores) : mx::contiguous(mx::astype(scores, mx::float32));
        }();
        std::vector<Array> features;
        for (const auto& tap : taps) features.push_back(*tap);
        auto tap_concat = mx::concatenate(std::move(features), 1);
        pending.finish(readout, tap_concat);

        std::vector<Result> results;
        results.reserve(lanes.size());
        std::vector<std::optional<dflash2::DFlash2State>> drafts(lanes.size());
        std::vector<std::mt19937_64> rngs(lanes.size());
        Stats stats = stats_;
        for (size_t n = 0; n < lanes.size(); ++n) {
            const auto& lane = lanes[n];
            if (lane.temperature > 0.0f) rngs[n] = *lane.rng;
            const size_t first = n * rows;
            const auto* logits = greedy ? nullptr : readout.data<float>() + first * vocab;
            const auto* words = greedy ? readout.data<uint32_t>() + 2 * first : nullptr;
            results.push_back(decide(lane, logits, words, vocab, rows, rngs[n], stats));
        }

        // Materialize only the selected recurrent states before drafting. Drop the other
        // marks so they do not retain the replay graph or its projected inputs.
        std::vector<DeltaMark> selected(layers_.size() * lanes.size());
        std::vector<Array> replay_roots;
        for (size_t layer = 0; layer < layers_.size(); ++layer) {
            if (!layers_[layer].linear) continue;
            for (size_t n = 0; n < lanes.size(); ++n) {
                const size_t count = results[n].tokens.size();
                if (results[n].nonfinite || count == static_cast<size_t>(rows)) continue;
                auto& mark = selected[layer * lanes.size() + n];
                mark = std::move(saved[layer * marks_per_layer + n * (rows - 1) + count - 1]);
                if (mark.conv_tail) replay_roots.push_back(*mark.conv_tail);
                if (mark.recurrent) replay_roots.push_back(*mark.recurrent);
            }
        }
        saved.clear();
        if (!replay_roots.empty()) mx::eval(std::move(replay_roots));

        for (size_t n = 0; n < lanes.size(); ++n) {
            auto& result = results[n];
            if (result.nonfinite) continue;
            const auto& lane = lanes[n];
            const int count = static_cast<int>(result.tokens.size());
            auto& draft_state = drafts[n].emplace(lane.dflash_state);
            draft_.commit_context(draft_state, take_rows(tap_concat, static_cast<int>(n) * rows, count), lane.position);
            const uint32_t anchor = result.tokens.back();
            if (!result.stopped &&
                draft_state.next_pos <= draft_.config.max_position_embeddings - draft_.config.block_size &&
                anchor < static_cast<uint32_t>(draft_.config.vocab_size) &&
                static_cast<int64_t>(anchor) < draft_embeddings_.shape(0)) {
                result.next_draft = draft_.propose_block(draft_state, anchor, draft_embeddings_,
                    [&](const Array& hidden) { return weights_.linear(hidden, head_name_, true); },
                    lane.temperature, lane.temperature > 0.0f ? rngs[n]() : 0);
            }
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
            if (lane.temperature > 0.0f) *lane.rng = rngs[n];
        }
        stats_ = stats;
        return results;
    }

    const Weights& weights_;
    std::span<const Layer> layers_;
    const RotaryEmbedding& rotary_;
    const dflash2::DFlash2Model& draft_;
    Array draft_embeddings_;
    std::string embedding_name_, head_name_;
    Stats stats_;
};

} // namespace vf
