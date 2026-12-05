#pragma once

#include "kv_capacity.hpp"

#include "flash_qk_prep.hpp"
#include "gdn_native.hpp"
#include "qsa_native.hpp"
#include "qsa_singleton.hpp"
#include "qsa_indexed_decode.hpp"
#include "text_weights.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numbers>
#include <optional>
#include <string_view>
#include <vector>

namespace vf {

// Each cache belongs to one layer of one unpadded request.
struct AttentionCache {
    std::optional<Array> conv_tail;  // [3, conv channels]: 10240 (80B) or 8192 (35B-A3B)
    std::optional<Array> recurrent;  // [1, value heads (48 or 32), 128, 128], float32
    std::optional<Array> keys;       // [2, capacity, 256], after RoPE
    std::optional<Array> values;     // [2, capacity, 256]
    int kv_length = 0;               // Initialized rows in each buffer.
    std::optional<Array> index_keys; // [complete blocks or capacity, 128], after RoPE
    int index_bank_rows = 0;         // Active rows, or zero for unpadded storage.
    std::optional<Array> index_tail;
    std::optional<Array> index_tail_positions;
    std::optional<flash_qk_prep::Scales> qk_scales;
    int max_capacity = 0;
    std::optional<Array> index_keys_f32; // Decode-only FP32 mirror of the index bank.
    int index_f32_rows = 0;              // Leading bank rows the mirror holds.
};

namespace attention_detail {

// Flash-Next 80B defaults. Qwen4-35B-A3B (H 2048, 16 query heads, 32 GDN value heads)
// shares every kernel below; the actual geometry is read from the projection shapes.
inline constexpr int hidden_size = 2560;
inline constexpr int gdn_key_heads = gdn::key_heads;
inline constexpr int gdn_value_heads = gdn::value_heads;
inline constexpr int gdn_head_dim = gdn::dim;
inline constexpr int conv_width = gdn::conv_width;
inline constexpr int full_heads = 24;
inline constexpr int kv_heads = 2;
inline constexpr int full_head_dim = 256;
inline constexpr int index_heads = 4;
inline constexpr int index_head_dim = 128;
inline constexpr int block_size = 4;
inline constexpr int block_budget = 512;
inline constexpr float eps = 1e-6f;

// Qwen4 full attention and the indexer store RMS norm scales centered at zero.
inline Array centered_norm(const Array& x, const Array& weight) {
    return mx::astype(mx::fast::rms_norm(x, 1.0f + mx::astype(weight, mx::float32), eps),
                      x.dtype());
}

struct RotaryEmbedding {
    static constexpr int dim = 64;
    static constexpr int half = dim / 2;
    static constexpr float base = 10000000.0f;

    Array axes;
    Array inv_freq;
    bool yarn;
    float attention_scale;

    explicit RotaryEmbedding(bool yarn_4x = false)
        : axes(mx::arange(half) % 3), inv_freq(frequencies(yarn_4x)), yarn(yarn_4x),
          attention_scale(yarn_4x ? static_cast<float>(1.0 + 0.1 * std::log(4.0)) : 1.0f) {}

private:
    static Array frequencies(bool yarn) {
        auto freq = mx::arange(half, mx::float32);
        auto wavelengths = mx::power(Array(base), freq / static_cast<double>(half));
        auto extrapolated = mx::reciprocal(wavelengths);
        if (!yarn) {
            return extrapolated;
        }

        // The 1M checkpoint extends the 262144-token base with YaRN factor 4.
        const auto correction_dim = [](double turns) {
            constexpr double original_context = 262144.0;
            return dim * std::log(original_context / (turns * 2.0 * std::numbers::pi)) /
                   (2.0 * std::log(base));
        };
        const float low = std::floor(correction_dim(32.0));
        const float high = std::ceil(correction_dim(1.0));
        auto ramp = mx::clip((freq - low) / static_cast<double>(high - low),
                             Array(0.0f), Array(1.0f));
        auto extrapolation = 1.0f - ramp;
        auto interpolated = mx::reciprocal(4.0f * wavelengths);
        return interpolated * (1.0f - extrapolation) + extrapolated * extrapolation;
    }
};

// The interleaved MRoPE selector applies to frequencies. The data still uses
// half-split pairs. Both attention and the indexer rotate the first 64 channels.
inline Array rope(const Array& x, const Array& positions,
                  const RotaryEmbedding& embedding = RotaryEmbedding{}) {
    constexpr int half = RotaryEmbedding::half;
    constexpr int rotary_dim = RotaryEmbedding::dim;
    const int rows = x.shape(0), heads = x.shape(1), dim = x.shape(2);
    auto angles = mx::expand_dims(
        mx::astype(mx::take(positions, embedding.axes, 1), mx::float32) * embedding.inv_freq, 1);
    auto cosine = mx::cos(angles);
    auto sine = mx::sin(angles);
    auto first = mx::slice(x, {0, 0, 0}, {rows, heads, half});
    auto second = mx::slice(x, {0, 0, half}, {rows, heads, rotary_dim});
    auto pass = mx::slice(x, {0, 0, rotary_dim}, {rows, heads, dim});
    if (embedding.yarn) {
        // oMLX's YaRN path rounds the scaled trigonometric factors before rotation.
        cosine = mx::astype(cosine * embedding.attention_scale, x.dtype());
        sine = mx::astype(sine * embedding.attention_scale, x.dtype());
    } else {
        first = mx::astype(first, mx::float32);
        second = mx::astype(second, mx::float32);
    }
    return mx::concatenate(
        {mx::astype(first * cosine - second * sine, x.dtype()),
         mx::astype(second * cosine + first * sine, x.dtype()), pass}, -1);
}

// The value-head count is read from `v` ([1, T, Hv, 128]); the template argument is kept
// for callers that name it.
template<int declared_value_heads = gdn_value_heads>
inline std::vector<Array> delta_scan(const Array& q, const Array& k, const Array& v,
                                     const Array& decay, const Array& beta,
                                     const std::optional<Array>& previous, bool tb12 = false) {
    const int value_heads = v.shape(2);
    if (mx::default_device() != mx::Device::gpu) {
        return mx::fast::gated_delta_update(q, k, v, decay, beta, previous);
    }

    // Assign one SIMD group to each value channel. This preserves the oMLX
    // recurrence and reduction for the checkpoint's full range of FP32 decays.
    static const auto kernel = mx::fast::metal_kernel(
        "vesperforge_gated_delta_scan",
        {"q", "k", "v", "decay", "beta", "initial", "steps"}, {"output", "next"},
        R"metal(
        const uint value_head = thread_position_in_grid.z;
        const uint value_channel = thread_position_in_grid.y;
        const uint key_head = value_head / (ValueHeads / KeyHeads);
        constexpr uint columns_per_lane = HeadDim / 32;
        const uint column = columns_per_lane * thread_position_in_threadgroup.x;
        const uint state_offset = (value_head * HeadDim + value_channel) * HeadDim + column;

        float state[columns_per_lane];
        for (uint d = 0; d < columns_per_lane; ++d) {
            state[d] = initial[state_offset + d];
        }
        for (int t = 0; t < steps; ++t) {
            const uint key_offset = (t * KeyHeads + key_head) * HeadDim + column;
            const uint head_offset = t * ValueHeads + value_head;
            const uint value_offset = head_offset * HeadDim + value_channel;
            float prediction = 0.0f;
            for (uint d = 0; d < columns_per_lane; ++d) {
                state[d] *= decay[head_offset];
                prediction += state[d] * float(k[key_offset + d]);
            }
            prediction = simd_sum(prediction);
            const float update = (float(v[value_offset]) - prediction) * float(beta[head_offset]);
            float readout = 0.0f;
            for (uint d = 0; d < columns_per_lane; ++d) {
                state[d] += float(k[key_offset + d]) * update;
                readout += state[d] * float(q[key_offset + d]);
            }
            readout = simd_sum(readout);
            if (thread_index_in_simdgroup == 0) {
                output[value_offset] = static_cast<InType>(readout);
            }
        }
        for (uint d = 0; d < columns_per_lane; ++d) {
            next[state_offset + d] = state[d];
        }
        )metal");
    auto initial = previous ? *previous
                            : mx::zeros({1, value_heads, gdn_head_dim, gdn_head_dim},
                                        mx::float32);
    const auto reference = [&] {
        return kernel({q, k, v, decay, beta, initial, Array(q.shape(1))},
                      {v.shape(), initial.shape()}, {q.dtype(), mx::float32},
                      {32, gdn_head_dim, value_heads}, {32, 4, 1},
                      {{"HeadDim", gdn_head_dim}, {"KeyHeads", gdn_key_heads},
                       {"ValueHeads", value_heads}, {"InType", q.dtype()}},
                      std::nullopt, false, {});
    };
    if (!tb12 || !gdn::tb12_eligible(q, k, v, decay, beta, initial)) {
        return reference();
    }
    auto candidate = gdn::tb12(q, k, v, decay, beta, initial);
    if (gdn::tb12_verify()) {
        auto stock = reference();
        if (!gdn::check_tb12(stock, candidate)) {
            return stock;
        }
    }
    return candidate;
}

inline bool own_prefill_tails() {
    static const bool enabled = [] {
        const auto* value = std::getenv("VESPERFORGE_OWN_PREFILL_TAIL");
        return !value || std::string_view(value) != "0";
    }();
    return enabled;
}

// A persistent tail from a prefill window needs its own backing storage.
inline Array prefill_tail_rows(const Array& input, int first, bool own) {
    const int rows = input.shape(0);
    const int channels = input.shape(1);
    if (own) {
        // Gather allocates its output in MLX 0.32.5. Copy shares the input buffer.
        return mx::gather(input, Array(first), 0, {rows - first, channels});
    }
    return mx::slice(input, {first, 0}, {rows, channels});
}

enum class DeltaVariant { FlashNext, DenseQwen };

inline Array projection_row(const Array& x, int lane) {
    return mx::slice(x, {lane, 0}, {lane + 1, x.shape(1)});
}

struct DeltaInputs {
    Array qkv, z, a, b;

    DeltaInputs lane(int index, int rows = 1) const {
        return segment(index * rows, rows);
    }

    DeltaInputs segment(int offset, int rows) const {
        auto row = [offset, rows](const Array& x) {
            return mx::slice(x, {offset, 0}, {offset + rows, x.shape(1)});
        };
        return {row(qkv), row(z), row(a), row(b)};
    }
};

inline DeltaInputs delta_inputs(const Weights& weights, const std::string& prefix, const Array& x,
                                bool exact_lanes = false) {
    return {weights.linear(x, prefix + ".in_proj_qkv", exact_lanes),
            weights.linear(x, prefix + ".in_proj_z", exact_lanes),
            weights.linear(x, prefix + ".in_proj_a", exact_lanes),
            weights.linear(x, prefix + ".in_proj_b", exact_lanes)};
}

inline gdn::Prework delta_prework_stock(const Array& qkv, const Array& history,
                                          const Array& conv_weight, DeltaVariant variant,
                                          bool own_tail) {
    constexpr int key_dim = gdn_key_heads * gdn_head_dim;
    const int channels = qkv.shape(1);
    const int value_heads = channels / gdn_head_dim - 2 * gdn_key_heads;
    const int rows = qkv.shape(0);
    auto conv_input = mx::concatenate({history, qkv}, 0);
    auto next_tail = prefill_tail_rows(conv_input, rows, own_tail);
    auto convolved = [&] {
        if (rows == 1 && (conv_weight.dtype() == mx::bfloat16 ||
                          conv_weight.dtype() == mx::float16)) {
            // oMLX decode accumulates the four depthwise taps in float32.
            auto taps = mx::transpose(mx::squeeze(conv_weight, -1));
            return mx::astype(mx::sum(mx::astype(taps, mx::float32) *
                                     mx::astype(conv_input, mx::float32), 0, true),
                              qkv.dtype());
        }
        return mx::squeeze(mx::conv1d(mx::expand_dims(conv_input, 0),
                                     conv_weight, 1, 0, 1, channels), 0);
    }();
    auto activated = convolved * mx::sigmoid(convolved);
    auto q = mx::reshape(mx::slice(activated, {0, 0}, {rows, key_dim}),
                         {1, rows, gdn_key_heads, gdn_head_dim});
    auto k = mx::reshape(mx::slice(activated, {0, key_dim}, {rows, 2 * key_dim}),
                         q.shape());
    auto v = mx::reshape(mx::slice(activated, {0, 2 * key_dim}, {rows, channels}),
                         {1, rows, value_heads, gdn_head_dim});

    const float scale = 1.0f / std::sqrt(gdn_head_dim);
    if (variant == DeltaVariant::DenseQwen) {
        // The Qwen3.5 reference implements L2 through RMSNorm in the input dtype.
        q = Array(scale * scale, q.dtype()) *
            mx::fast::rms_norm(q, std::nullopt, eps / gdn_head_dim);
        k = Array(scale, k.dtype()) *
            mx::fast::rms_norm(k, std::nullopt, eps / gdn_head_dim);
    } else {
        auto l2_normalize = [](const Array& input) {
            return input * mx::rsqrt(mx::sum(mx::square(input), -1, true) +
                                     Array(eps, input.dtype()));
        };
        q = l2_normalize(q) * Array(scale, q.dtype());
        k = l2_normalize(k);
    }
    return {std::move(q), std::move(k), std::move(v), std::move(next_tail)};
}

// Each sequence owns its convolution history and recurrent state.
inline Array delta_state(const Weights& weights, const std::string& prefix,
                         const DeltaInputs& input, AttentionCache& cache,
                         DeltaVariant variant, bool fused_decode) {
    constexpr int tail = conv_width - 1;
    const auto& [qkv, z_rows, a, b] = input;
    const int rows = qkv.shape(0);
    // 48 value heads (80B, dense 27B) or 32 (35B-A3B); 16 key heads in both.
    const int value_heads = z_rows.shape(1) / gdn_head_dim;
    const int value_dim = value_heads * gdn_head_dim;
    const int channels = qkv.shape(1);
    auto z = mx::reshape(z_rows, {1, rows, value_heads, gdn_head_dim});

    auto history = cache.conv_tail ? *cache.conv_tail : mx::zeros({tail, channels}, qkv.dtype());
    const auto& conv_weight = weights.get(prefix + ".conv1d.weight");
    const auto dtype = qkv.dtype();
    const bool dense_variant = variant == DeltaVariant::DenseQwen;
    if (fused_decode && rows == 1 &&
        mx::default_device() == mx::Device::gpu &&
        dtype == mx::bfloat16 &&
        cache.conv_tail && cache.recurrent && cache.recurrent->dtype() == mx::float32 &&
        gdn::supported_value_heads(value_heads) && channels == gdn::channels_for(value_heads) &&
        cache.recurrent->shape() == gdn::recurrent_shape(value_heads) &&
        dtype == conv_weight.dtype() && dtype == history.dtype() &&
        dtype == z.dtype() && dtype == a.dtype() && dtype == b.dtype() &&
        (!dense_variant || gdn::dense_available())) {
        const auto& norm = weights.get(prefix + ".norm.weight");
        const auto& rate_log = weights.get(prefix + ".A_log");
        const auto& step_bias = weights.get(prefix + ".dt_bias");
        if (dtype == norm.dtype() && dtype == step_bias.dtype() &&
            (dtype == rate_log.dtype() || rate_log.dtype() == mx::float32)) {
            auto result = dense_variant
                ? gdn::decode<true>(qkv, z, b, a, history, conv_weight, rate_log, step_bias,
                                    *cache.recurrent, norm, eps)
                : gdn::decode<false>(qkv, z, b, a, history, conv_weight, rate_log, step_bias,
                                     *cache.recurrent, norm, eps);
            cache.conv_tail = std::move(result[0]);
            cache.recurrent = std::move(result[1]);
            return result[2];
        }
    }

    const bool own_tail = rows > 1 && own_prefill_tails();
    auto [q, k, v, next_tail] = own_tail &&
            gdn::prefill_prework_enabled() &&
            (!dense_variant || gdn::dense_available()) &&
            gdn::prefill_prework_eligible(qkv, history, conv_weight)
        ? (dense_variant
               ? gdn::prefill_prework<true>(qkv, history, conv_weight, eps)
               : gdn::prefill_prework<false>(qkv, history, conv_weight, eps))
        : delta_prework_stock(qkv, history, conv_weight, variant, own_tail);
    auto step = a + weights.get(prefix + ".dt_bias");
    auto rate = mx::exp(mx::astype(weights.get(prefix + ".A_log"), mx::float32));
    auto decay = mx::exp(-rate * mx::logaddexp(step, Array(0, step.dtype())));
    auto result = delta_scan(
        q, k, v, mx::expand_dims(decay, 0), mx::expand_dims(mx::sigmoid(b), 0),
        cache.recurrent, rows >= 64 && gdn::tb12_enabled());
    auto out = mx::fast::rms_norm(result[0], weights.get(prefix + ".norm.weight"), eps);
    auto z_float = mx::astype(z, mx::float32);
    auto gate = mx::sigmoid(z_float);
    if (variant == DeltaVariant::DenseQwen) {
        gate = z_float * gate;
    }
    out = mx::astype(mx::astype(out, mx::float32) * gate, result[0].dtype());

    cache.conv_tail = std::move(next_tail);
    cache.recurrent = std::move(result[1]);
    auto flat = mx::reshape(out, {rows, value_dim});
    return variant == DeltaVariant::DenseQwen && own_tail
        ? mx::depends({flat}, {*cache.conv_tail})[0] : flat;
}

inline Array gated_delta(const Weights& weights, const std::string& prefix,
                         const Array& x, AttentionCache& cache,
                         DeltaVariant variant = DeltaVariant::FlashNext,
                         bool fused_decode = gdn::decode_enabled()) {
    auto out = delta_state(weights, prefix, delta_inputs(weights, prefix, x), cache, variant, fused_decode);
    auto projected = weights.linear(out, prefix + ".out_proj");
    // The existing chunk evaluation also materializes the independent tail.
    return variant == DeltaVariant::FlashNext && x.shape(0) > 1 && own_prefill_tails()
        ? mx::depends({projected}, {*cache.conv_tail})[0] : projected;
}

inline Array index_prefix(const AttentionCache& cache) {
    const auto& bank = *cache.index_keys;
    if (!cache.index_bank_rows || cache.index_bank_rows == bank.shape(0)) {
        return bank;
    }
    return mx::slice(bank, {0, 0}, {cache.index_bank_rows, index_head_dim});
}

inline void append_pooled_index(AttentionCache& cache, const Array& pooled, bool bank) {
    const auto block = cache.index_keys ? mx::astype(pooled, cache.index_keys->dtype()) : pooled;
    const int start = cache.index_keys ? index_prefix(cache).shape(0) : 0;
    // Rows from `start` on are rewritten (after a rollback they may differ from the mirror).
    cache.index_f32_rows = std::min(cache.index_f32_rows, start);
    if (!bank) {
        cache.index_keys = cache.index_keys ? mx::concatenate({index_prefix(cache), block}, 0) : block;
        cache.index_bank_rows = 0;
        return;
    }
    const int end = start + pooled.shape(0);
    if (!cache.index_keys || !cache.index_bank_rows || cache.index_keys->shape(0) < end) {
        constexpr int growth_blocks = 256;
        const int capacity = cache.max_capacity > 0
            ? std::max(end, (cache.max_capacity - 1) / block_size + 1)
            : ((end + growth_blocks - 1) / growth_blocks) * growth_blocks;
        auto grown = mx::zeros({capacity, index_head_dim}, block.dtype());
        if (start) {
            grown = mx::slice_update(grown, index_prefix(cache), {0, 0}, {start, index_head_dim});
        }
        cache.index_keys = std::move(grown);
        ++qsa_singleton::bank_grows;
    }
    cache.index_keys = mx::slice_update(*cache.index_keys, block, {start, 0}, {end, index_head_dim});
    cache.index_bank_rows = end;
    ++qsa_singleton::bank_updates;
}

// Pool raw keys before normalization and use the first token's MRoPE position
// for each complete block. Keep the unfinished raw block across calls.
inline void append_index_keys(const Weights& weights, const std::string& prefix,
                              Array raw, Array positions, AttentionCache& cache,
                              const RotaryEmbedding& rotary, bool bank = false) {
    if (cache.index_tail) {
        raw = mx::concatenate({*cache.index_tail, raw}, 0);
        positions = mx::concatenate({*cache.index_tail_positions, positions}, 0);
    }
    const int rows = raw.shape(0);
    const int blocks = rows / block_size;
    const int complete = blocks * block_size;
    if (blocks > 0) {
        auto packed = mx::reshape(mx::slice(raw, {0, 0}, {complete, index_head_dim}),
                                  {blocks, block_size, index_head_dim});
        auto means = mx::astype(mx::mean(mx::astype(packed, mx::float32), 1), raw.dtype());
        auto normed = centered_norm(means, weights.get(prefix + ".k_layernorm.weight"));
        auto start_positions = mx::slice(positions, {0, 0}, {complete, 3}, {block_size, 1});
        auto pooled = mx::squeeze(rope(mx::expand_dims(normed, 1), start_positions, rotary), 1);
        append_pooled_index(cache, pooled, bank);
    }
    if (complete == rows) {
        cache.index_tail.reset();
        cache.index_tail_positions.reset();
    } else {
        // A singleton can hold only its current row and the unfinished block.
        const bool from_prefill = rows > block_size && own_prefill_tails();
        cache.index_tail = prefill_tail_rows(raw, complete, from_prefill);
        cache.index_tail_positions = prefill_tail_rows(positions, complete, from_prefill);
    }
}

// Sparse batch decode accepts either the FP32 dots or one order key per block.
inline Array index_head_scores(const Array& queries, const Array& keys) {
    const int blocks = keys.shape(0);
    if (queries.shape(0) == 1 && qsa_singleton::supported(blocks, 0) &&
        qsa_block_keys::usable(queries, keys) &&
        qsa_block_keys::qualified_keep(qsa_block_keys::blocks_per_thread(blocks)) >= 0) {
        const std::array<Array, 1> bank{keys};
        const std::array<int, 1> count{blocks};
        return qsa_block_keys::launch(queries, bank, count, 1, 0);
    }
    return qsa_singleton::row_head_scores(queries, keys);
}

inline bool index_f32_enabled() {
    static const bool enabled = [] {
        const auto* value = std::getenv("VESPERFORGE_FLASH_QSA_F32_BANK");
        return !value || std::string_view(value) != "0";
    }();
    return enabled && mx::default_device() == mx::Device::gpu;
}

inline thread_local uint64_t index_f32_builds = 0;
inline thread_local uint64_t index_f32_rows_converted = 0;

// Index keys for decode scoring: the first `rows` bank rows (all active rows when
// negative). A BF16 bank is read in place by the fused scorer (no mirror). Otherwise
// decode keeps an FP32 mirror of the padded bank and converts only the
// rows appended since the last read, instead of casting the whole bank per token.
// The mirror is a pure function of the bank rows, so scores stay bit identical.
// Append-only rules match the bank: rollback only lowers `index_bank_rows`, every
// append clamps `index_f32_rows` to its first row, and reads slice a prefix.
inline Array index_score_keys(AttentionCache& cache, int rows = -1) {
    const auto bank = index_prefix(cache);
    const int active = bank.shape(0);
    rows = rows < 0 ? active : rows;
    const bool fused = bank.dtype() == mx::bfloat16 && qsa_singleton::selector_enabled() &&
                       qsa_singleton::supported(rows, 0) && qsa_block_keys::enabled() &&
                       qsa_block_keys::qualified() &&
                       qsa_block_keys::qualified_keep(qsa_block_keys::blocks_per_thread(rows)) >= 0;
    if (!cache.index_bank_rows || rows > active || !index_f32_enabled() || fused) {
        if (fused) {
            cache.index_keys_f32.reset();
            cache.index_f32_rows = 0;
        }
        return rows == active ? bank : mx::slice(bank, {0, 0}, {rows, index_head_dim});
    }
    const int capacity = cache.index_keys->shape(0);
    if (!cache.index_keys_f32 || cache.index_keys_f32->shape(0) < active) {
        // Allocated once per bank capacity (the bounded bank never regrows).
        cache.index_keys_f32 = mx::zeros({capacity, index_head_dim}, mx::float32);
        cache.index_f32_rows = 0;
        ++index_f32_builds;
    }
    const int start = std::min(cache.index_f32_rows, active);
    if (start < active) {
        auto fresh = mx::astype(mx::slice(bank, {start, 0}, {active, index_head_dim}), mx::float32);
        cache.index_keys_f32 = mx::slice_update(*cache.index_keys_f32, fresh, {start, 0},
                                                {active, index_head_dim});
        index_f32_rows_converted += active - start;
    }
    cache.index_f32_rows = active;
    return mx::slice(*cache.index_keys_f32, {0, 0}, {rows, index_head_dim});
}

inline Array select_blocks(const Array& queries, const Array& keys, const Array& ends) {
    auto scores = qsa_singleton::row_head_scores(queries, keys);
    auto score = mx::sum(mx::maximum(scores, Array(0.0f)), 0) / std::sqrt(index_head_dim);
    if (queries.shape(0) == 1) {
        // One query sees every complete block it is given, so no visibility mask applies.
        if (auto picks = qsa_singleton::top_blocks(score)) {
            return *picks;
        }
    }
    auto complete = mx::floor_divide(ends, Array(block_size));
    auto visible = mx::arange(keys.shape(0)) < mx::expand_dims(complete, 1);
    score = mx::where(visible, score, Array(-std::numeric_limits<float>::infinity()));
    auto picks = mx::argpartition(score, -block_budget, -1);
    return mx::sort(mx::astype(mx::slice(picks, {0, keys.shape(0) - block_budget},
                                        {queries.shape(0), keys.shape(0)}), mx::int32), -1);
}

inline Array sparse_rows(const Array& queries, const Array& keys, const Array& values,
                         const Array& index_queries, const Array& index_keys, int past,
                         bool indexed_singleton = false, int indexed_batch_width = 0) {
    constexpr float scale = 1.0f / 16.0f;
    constexpr int chunk_size = 8; // Bound the number of gathered KV copies.
    const int rows = queries.shape(0);
    // Bound gathered K/V to 256 rows. Wide prefill also bounds the live FP32 scores.
    constexpr int gather_rows = 256;
    const int score_rows = qsa_native::max_score_entries / (index_heads * index_keys.shape(0));
    const int score_group = std::max(chunk_size, score_rows / chunk_size * chunk_size);
    const int eval_rows = rows > qsa_native::narrow_prefill_rows
        ? std::min(gather_rows, score_group) : gather_rows;
    std::vector<Array> completed;
    std::vector<Array> outputs;
    for (int start = 0; start < rows; start += chunk_size) {
        const int stop = std::min(rows, start + chunk_size);
        const int count = stop - start;
        const int complete = (past + stop) / block_size;
        auto ends = mx::arange(past + start + 1, past + stop + 1);
        auto picks = select_blocks(
            mx::slice(index_queries, {start, 0, 0}, {stop, index_heads, index_head_dim}),
            mx::slice(index_keys, {0, 0}, {complete, index_head_dim}), ends);
        auto tokens = mx::reshape(mx::expand_dims(picks, -1) * block_size +
                                  mx::arange(block_size), {count, block_budget * block_size});
        // Keep the causal tokens in the unfinished block, outside the budget.
        const int tail_width = count == 1 ? (past + stop) % block_size : block_size - 1;
        std::optional<Array> mask;
        if (tail_width != 0) {
            auto tail = mx::expand_dims(mx::floor_divide(ends, Array(block_size)) * block_size, 1)
                        + mx::arange(tail_width);
            if (count > 1) {
                auto valid = tail < mx::expand_dims(ends, 1);
                tail = mx::where(valid, tail, Array(0));
                mask = mx::reshape(
                    mx::concatenate({mx::ones(tokens.shape(), mx::bool_), valid}, 1),
                    {count, 1, 1, block_budget * block_size + tail_width});
            }
            tokens = mx::concatenate({tokens, tail}, 1);
        }
        if (rows == 1 && (indexed_batch_width != 0 ||
                          (indexed_singleton && qsa_indexed_decode::enabled()))) {
            if (auto out = qsa_indexed_decode::attention(queries, keys, values, tokens,
                                                         indexed_batch_width)) {
                return *out;
            }
        }
        auto q = mx::expand_dims(
            mx::slice(queries, {start, 0, 0}, {stop, queries.shape(1), full_head_dim}), 2);
        auto k = mx::transpose(mx::take(keys, tokens, 1), {1, 0, 2, 3});
        auto v = mx::transpose(mx::take(values, tokens, 1), {1, 0, 2, 3});
        outputs.push_back(mx::squeeze(
            mx::fast::scaled_dot_product_attention(q, k, v, scale, -1, "", mask), 2));
        if (stop < rows && stop % eval_rows == 0) {
            auto group = mx::concatenate(outputs, 0);
            mx::eval(group);
            completed.push_back(std::move(group));
            outputs.clear();
        }
    }
    auto last = outputs.size() == 1 ? outputs.front() : mx::concatenate(outputs, 0);
    if (completed.empty()) {
        return last;
    }
    completed.push_back(std::move(last));
    return mx::concatenate(completed, 0);
}

// Attention of one decode query over the token list of the singleton selector.
inline Array selected_attention(const Array& q, const Array& k, const Array& v, const Array& selected,
                                int indexed_batch_width = 0) {
    ++qsa_singleton::selected_rows;
    if (indexed_batch_width != 0 || qsa_indexed_decode::enabled()) {
        if (auto out = qsa_indexed_decode::attention(q, k, v, selected, indexed_batch_width)) {
            return *out;
        }
    }
    auto keys = mx::transpose(mx::take(k, selected, 1), {1, 0, 2, 3});
    auto values = mx::transpose(mx::take(v, selected, 1), {1, 0, 2, 3});
    auto out = mx::fast::scaled_dot_product_attention(mx::expand_dims(q, 2), keys, values, 1.0f / 16.0f);
    return mx::squeeze(out, 2);
}

inline std::optional<Array> singleton_sparse(const Array& q, const Array& k, const Array& v,
                                              const Array& index_q, const Array& index_k, int end,
                                              int indexed_batch_width) {
    std::optional<Array> selected;
    if (index_k.dtype() == mx::bfloat16 && index_q.shape(0) == 1) {
        // Fused keys: the same token list as the head-score selector below.
        const int blocks = index_k.shape(0);
        const std::array<Array, 1> bank{index_k};
        const std::array<int, 1> count{blocks}, tail{end - block_size * blocks};
        if (auto fused = qsa_block_keys::tokens(index_q, bank, count, tail, 1)) {
            selected = std::move(fused->rows[0]);
        }
    }
    if (!selected) {
        selected = qsa_singleton::tokens(qsa_singleton::row_head_scores(index_q, index_k), end);
    }
    if (!selected) {
        return std::nullopt;
    }
    return selected_attention(q, k, v, *selected, indexed_batch_width);
}

inline bool flash_kv_reuse_enabled() {
    static const bool enabled = [] {
        const auto* flag = std::getenv("VESPERFORGE_FLASH_KV_REUSE");
        return !flag || std::string_view(flag) == "1";
    }();
    return enabled && mx::default_device() == mx::Device::gpu;
}

inline thread_local std::uint64_t flash_kv_reuse_calls = 0;
inline bool can_reuse_kv(const AttentionCache& cache, const Array& k, const Array& v) {
    return (!cache.max_capacity || k.shape(1) <= cache.max_capacity - cache.kv_length) &&
           k.dtype() == mx::bfloat16 && v.dtype() == mx::bfloat16 &&
           (!cache.keys || (cache.keys->dtype() == k.dtype() && cache.values->dtype() == v.dtype()));
}

inline Array kv_prefix(const Array& buffer, int length) {
    if (buffer.shape(1) == length) {
        return buffer;
    }
    return mx::slice(buffer, {0, 0, 0}, {buffer.shape(0), length, buffer.shape(2)});
}

// Keep head-major storage and give attention only the initialized prefix.
inline Array append_kv(std::optional<Array>& buffer, const Array& block, int past, bool reuse,
                       int max_capacity = 0) {
    if (!reuse) {
        buffer = buffer ? mx::concatenate({kv_prefix(*buffer, past), block}, 1) : block;
        return *buffer;
    }
    const int end = past + block.shape(1);
    if (!buffer || buffer->shape(1) < end) {
        const int capacity = kv_capacity(end, max_capacity);
        auto grown = mx::zeros({block.shape(0), capacity, block.shape(2)}, block.dtype());
        if (buffer) {
            auto prefix = kv_prefix(*buffer, past);
            grown = mx::slice_update(grown, prefix, {0, 0, 0}, prefix.shape());
        }
        buffer = std::move(grown);
    }
    buffer = mx::slice_update(*buffer, block, {0, past, 0}, {block.shape(0), end, block.shape(2)});
    return kv_prefix(*buffer, end);
}

struct FullInputs {
    Array q, k, v, index;

    FullInputs lane(int n) const {
        return segment(n, 1);
    }

    FullInputs segment(int offset, int rows) const {
        auto slice = [offset, rows](const Array& x) {
            return mx::slice(x, {offset, 0}, {offset + rows, x.shape(1)});
        };
        return {slice(q), slice(k), slice(v), slice(index)};
    }
};

// Query heads of a gated `q_proj` output [rows, 2 * heads * 256]: 24 (80B) or 16 (35B-A3B).
inline int query_heads_of(const Array& q_proj) {
    const int width = q_proj.shape(-1);
    if (width % (2 * full_head_dim) != 0 || width / (2 * full_head_dim) < kv_heads ||
        (width / (2 * full_head_dim)) % kv_heads != 0) {
        throw std::invalid_argument("invalid Flash attention query projection width");
    }
    return width / (2 * full_head_dim);
}

inline FullInputs full_inputs(const Weights& weights, const std::string& prefix, const Array& x,
                              bool exact_lanes = false) {
    return {weights.linear(x, prefix + ".q_proj", exact_lanes),
            weights.linear(x, prefix + ".k_proj", exact_lanes),
            weights.linear(x, prefix + ".v_proj", exact_lanes),
            weights.linear(x, prefix + ".indexer.index_qk_proj", exact_lanes)};
}

inline Array full_attention_state(const Weights& weights, const std::string& prefix,
                                  const FullInputs& input, const Array& positions,
                                  AttentionCache& cache, const RotaryEmbedding& rotary,
                                  bool reuse_kv, bool decoding = false, bool singleton_selector = false,
                                  int indexed_batch_width = 0,
                                  const std::vector<Array>* batch_prep = nullptr) {
    constexpr float scale = 1.0f / 16.0f;
    const int rows = input.q.shape(0);
    // 24 query heads (80B) or 16 (35B-A3B); the projection carries the sigmoid gate.
    const int q_heads = query_heads_of(input.q);
    const int past = cache.kv_length;
    auto updated = std::move(cache);

    auto q_proj = mx::reshape(input.q,
                              {rows, q_heads, 2 * full_head_dim});
    auto q = mx::slice(q_proj, {0, 0, 0}, {rows, q_heads, full_head_dim});
    auto gate = mx::slice(q_proj, {0, 0, full_head_dim}, {rows, q_heads, 2 * full_head_dim});
    auto k = mx::reshape(input.k, {rows, kv_heads, full_head_dim});
    auto v = mx::reshape(input.v, {rows, kv_heads, full_head_dim});
    const auto index_prefix = prefix + ".indexer";
    auto index_proj = mx::reshape(input.index, {rows, index_heads + 1, index_head_dim});
    std::optional<std::vector<Array>> prep;
    if (!batch_prep && decoding && rows == 1 && past + rows >= (block_budget + 1) * block_size
        && flash_qk_prep::enabled()) {
        prep = flash_qk_prep::run(q_proj, k, index_proj, positions, rotary.axes,
                                 rotary.inv_freq, rotary.yarn, rotary.attention_scale,
                                 weights.get(prefix + ".q_norm.weight"),
                                 weights.get(prefix + ".k_norm.weight"),
                                 weights.get(index_prefix + ".q_layernorm.weight"),
                                 updated.qk_scales);
    }
    const auto* prepared = batch_prep ? batch_prep : prep ? &*prep : nullptr;
    if (prepared) {
        q = (*prepared)[0];
        k = (*prepared)[1];
    } else {
        q = rope(centered_norm(q, weights.get(prefix + ".q_norm.weight")), positions, rotary);
        k = mx::transpose(rope(centered_norm(k, weights.get(prefix + ".k_norm.weight")),
                               positions, rotary), {1, 0, 2});
    }
    v = mx::transpose(v, {1, 0, 2});
    const bool reuse = reuse_kv && can_reuse_kv(updated, k, v);
    if (reuse) {
        ++flash_kv_reuse_calls;
    }
    k = append_kv(updated.keys, k, past, reuse, updated.max_capacity);
    v = append_kv(updated.values, v, past, reuse, updated.max_capacity);
    // QSA reads the active prefix and uses the underlying head strides.

    auto raw_keys = mx::squeeze(mx::slice(index_proj, {0, index_heads, 0},
                                          {rows, index_heads + 1, index_head_dim}), 1);
    append_index_keys(weights, index_prefix, raw_keys, positions, updated, rotary,
                      qsa_singleton::bank_enabled());
    // Coverage is complete up to the query immediately before block 513 closes.
    const int dense_rows = std::clamp((block_budget + 1) * block_size - 1 - past, 0, rows);
    std::vector<Array> outputs;
    if (dense_rows > 0) {
        qsa_native::counts.dense_rows += dense_rows;
        auto dense_q = mx::transpose(mx::slice(q, {0, 0, 0}, {dense_rows, q_heads, full_head_dim}),
                                     {1, 0, 2});
        auto dense_k = mx::slice(k, {0, 0, 0}, {kv_heads, past + dense_rows, full_head_dim});
        auto dense_v = mx::slice(v, {0, 0, 0}, {kv_heads, past + dense_rows, full_head_dim});
        auto out = mx::fast::scaled_dot_product_attention(
            mx::expand_dims(dense_q, 0), mx::expand_dims(dense_k, 0),
            mx::expand_dims(dense_v, 0), scale, -1, dense_rows == 1 ? "" : "causal");
        outputs.push_back(mx::transpose(mx::squeeze(out, 0), {1, 0, 2}));
    }
    if (dense_rows < rows) {
        auto index_q = mx::slice(index_proj, {dense_rows, 0, 0}, {rows, index_heads, index_head_dim});
        auto index_positions = mx::slice(positions, {dense_rows, 0}, {rows, 3});
        index_q = prepared ? (*prepared)[2]
            : rope(centered_norm(index_q, weights.get(index_prefix + ".q_layernorm.weight")),
                   index_positions, rotary);
        auto sparse_q = mx::slice(q, {dense_rows, 0, 0}, {rows, q_heads, full_head_dim});
        const int offset = past + dense_rows;
        const auto bank = attention_detail::index_prefix(updated);
        // Decode scores against the BF16 bank when fused scoring qualifies.
        const auto score_bank = decoding && rows == 1 ? index_score_keys(updated) : bank;
        auto singleton = (singleton_selector || indexed_batch_width != 0) &&
                qsa_singleton::selector_enabled()
            ? singleton_sparse(sparse_q, k, v, index_q, score_bank, past + rows, indexed_batch_width)
            : std::nullopt;
        const auto route = qsa_native::route(sparse_q, k, v, index_q, bank);
        if (singleton) {
            outputs.push_back(std::move(*singleton));
        } else if (route != qsa_native::Route::portable) {
            outputs.push_back(qsa_native::rows(sparse_q, k, v, index_q, bank, offset,
                                               route));
        } else {
            qsa_native::counts.portable_sparse_rows += sparse_q.shape(0);
            outputs.push_back(sparse_rows(sparse_q, k, v, index_q, score_bank, offset,
                                          singleton_selector, indexed_batch_width));
        }
    }
    auto out = outputs.size() == 1 ? outputs.front() : mx::concatenate(outputs, 0);
    updated.kv_length = past + rows;
    cache = std::move(updated);
    return mx::reshape(out * mx::sigmoid(gate), {rows, q_heads * full_head_dim});
}

inline Array full_attention(const Weights& weights, const std::string& prefix, const Array& x,
                            const Array& positions, AttentionCache& cache,
                            const RotaryEmbedding& rotary,
                            bool reuse_kv = flash_kv_reuse_enabled(), bool singleton_decode = false,
                            bool batch_decode = false) {
    auto out = full_attention_state(weights, prefix, full_inputs(weights, prefix, x),
                                    positions, cache, rotary, reuse_kv, singleton_decode || batch_decode, singleton_decode);
    auto projected = weights.linear(out, prefix + ".o_proj");
    if (x.shape(0) > 1 && own_prefill_tails() && cache.index_tail) {
        return mx::depends({projected}, {*cache.index_tail, *cache.index_tail_positions})[0];
    }
    return projected;
}

} // namespace attention_detail

// The caller supplies temporal, height, and width positions as int32 [T, 3].
// Position values affect RoPE. The cache cursor defines causal token order.
inline Array attention(const Weights& weights, const std::string& layer_prefix, bool linear,
                       const Array& x, const Array& positions, AttentionCache& cache,
                       const attention_detail::RotaryEmbedding& rotary =
                           attention_detail::RotaryEmbedding{}, bool singleton_decode = false,
                       bool batch_decode = false) {
    if (x.ndim() != 2 || x.shape(0) == 0 ||
        (x.shape(1) != attention_detail::hidden_size && x.shape(1) != 2048) ||
        positions.shape() != mx::Shape{x.shape(0), 3} || positions.dtype() != mx::int32) {
        throw std::invalid_argument("Flash attention requires hidden rows [T,2560] (Flash-Next) "
                                    "or [T,2048] (Qwen4-35B-A3B) and int32 positions [T,3]");
    }
    if (linear) {
        return attention_detail::gated_delta(weights, layer_prefix + ".linear_attn", x, cache);
    }
    return attention_detail::full_attention(weights, layer_prefix + ".self_attn", x, positions, cache, rotary,
                                            attention_detail::flash_kv_reuse_enabled(), singleton_decode, batch_decode);
}

} // namespace vf
