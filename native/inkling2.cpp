#include "stream_sync.hpp"
#include "inkling2.hpp"
#include "text_readout.hpp"

#include <mlx/config.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace vf::inkling2 {

Array block_attn_res(const std::vector<Array>& blocks,
                     const std::optional<Array>& partial,
                     const Array& query,
                     float eps) {
    std::vector<Array> stack_items;
    stack_items.reserve(blocks.size() + (partial.has_value() ? 1u : 0u));
    for (const auto& b : blocks) {
        stack_items.push_back(b.dtype() == mx::float32 ? b : mx::astype(b, mx::float32));
    }
    if (partial.has_value()) {
        stack_items.push_back(
            partial->dtype() == mx::float32 ? *partial : mx::astype(*partial, mx::float32));
    }
    if (stack_items.empty()) {
        throw std::invalid_argument("BlockAttnRes requires at least one block state");
    }

    if (stack_items.size() <= 6 && mx::default_device() == mx::Device::gpu) {
        return block_attn_res_metal(stack_items, query, eps);
    }

    // S: [T, M, D] FP32. Normalize both keys and values (attn_res_normalize_values = true).
    Array s = mx::stack(stack_items, 1);
    Array s_hat = unweighted_rms_norm_f32(s, eps);
    const int d = s_hat.shape(2);
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d));

    Array q_f = query.dtype() == mx::float32 ? query : mx::astype(query, mx::float32);
    const bool single_query = (q_f.ndim() == 1);
    if (single_query) {
        q_f = mx::reshape(q_f, {1, d});
    }
    // scores: [T, M, n_q] = (S_hat @ q^T) / sqrt(D).
    Array scores = mx::matmul(s_hat, mx::transpose(q_f)) * Array(inv_sqrt_d, mx::float32);
    Array alpha = mx::softmax(scores, 1);  // softmax over M block slots
    // y: [T, n_q, D] = alpha^T @ S_hat.
    Array y = mx::matmul(mx::transpose(alpha, {0, 2, 1}), s_hat);
    if (single_query) {
        return mx::squeeze(y, 1);
    }
    return y;
}

namespace {

Array block_attn_res_rms_norm_bf16(const std::vector<Array>& blocks,
                                   const std::optional<Array>& partial,
                                   const Array& query,
                                   const Array& norm_weight,
                                   float eps) {
    std::vector<Array> stack_items;
    stack_items.reserve(blocks.size() + (partial.has_value() ? 1u : 0u));
    for (const auto& b : blocks) {
        stack_items.push_back(b.dtype() == mx::float32 ? b : mx::astype(b, mx::float32));
    }
    if (partial.has_value()) {
        stack_items.push_back(
            partial->dtype() == mx::float32 ? *partial : mx::astype(*partial, mx::float32));
    }
    if (stack_items.empty()) {
        throw std::invalid_argument("BlockAttnRes requires at least one block state");
    }
    if (stack_items.size() <= 6 && mx::default_device() == mx::Device::gpu) {
        return block_attn_res_rms_norm_bf16_metal(stack_items, query, norm_weight, eps);
    }
    return rms_norm_v2(block_attn_res(blocks, partial, query, eps), norm_weight, eps);
}

std::vector<Array> block_attn_res_split(const std::vector<Array>& blocks,
                                        const std::optional<Array>& partial,
                                        const Array& query,
                                        float eps) {
    std::vector<Array> stack_items;
    stack_items.reserve(blocks.size() + (partial.has_value() ? 1u : 0u));
    for (const auto& b : blocks) {
        stack_items.push_back(b.dtype() == mx::float32 ? b : mx::astype(b, mx::float32));
    }
    if (partial.has_value()) {
        stack_items.push_back(
            partial->dtype() == mx::float32 ? *partial : mx::astype(*partial, mx::float32));
    }
    if (stack_items.empty()) {
        throw std::invalid_argument("BlockAttnRes requires at least one block state");
    }
    const int rows = stack_items.front().shape(0);
    const int d = stack_items.front().shape(1);
    const int nq = query.ndim() == 1 ? 1 : query.shape(0);
    if (fused_mixing_enabled() && mx::default_device() == mx::Device::gpu &&
        stack_items.size() <= 6 && rows > 0 && d > 0 && (d % 128) == 0 && nq >= 1 && nq <= 4) {
        return block_attn_res_multi_metal(stack_items, query, eps);
    }
    Array combined = block_attn_res(blocks, partial, query, eps);
    if (query.ndim() == 1) {
        return {combined};
    }
    std::vector<Array> parts;
    parts.reserve(static_cast<size_t>(nq));
    for (int qi = 0; qi < nq; ++qi) {
        parts.push_back(mx::squeeze(mx::slice(combined, {0, qi, 0}, {rows, qi + 1, d}), 1));
    }
    return parts;
}

// block_attn_res_split plus one weighted RMSNorm v2 per query.
std::vector<Array> block_attn_res_split_rms_norm_bf16(const std::vector<Array>& blocks,
                                                      const Array& partial,
                                                      const Array& query,
                                                      std::span<const Array> norm_weights,
                                                      float eps) {
    if (blocks.size() < 6 && mx::default_device() == mx::Device::gpu) {
        std::vector<Array> states = blocks;
        states.push_back(partial);
        return block_attn_res_multi_rms_norm_bf16_metal(states, query, norm_weights, eps);
    }
    auto parts = block_attn_res_split(blocks, partial, query, eps);
    for (size_t i = 0; i < parts.size(); ++i) parts[i] = rms_norm_v2(parts[i], norm_weights[i], eps);
    return parts;
}

Array message_controller_mix_with_inv(const Array& x_f,
                                      const Array& x_inv,
                                      const Array& message,
                                      const MessageControllerWeights& w,
                                      float eps,
                                      bool exact_lanes,
                                      bool x_contiguous = false,
                                      bool m_contiguous = false) {
    Array m_f = message.dtype() == mx::float32 ? message : mx::astype(message, mx::float32);
    Array m_inv = unweighted_rms_inv_f32(m_f, eps);
    const bool on_gpu = mx::default_device() == mx::Device::gpu;
    // Keep the original RMS inputs and share row-major buffers across the two kernels.
    // MLX only knows a lazy view's layout after evaluation.
    const auto row_major = [](const Array& input, bool known_contiguous) {
        // Leave single rows or caller-guaranteed contiguous arrays untouched.
        return known_contiguous || input.shape(0) == 1 ||
               (input.is_available() && input.flags().row_contiguous)
            ? input : mx::contiguous(input);
    };
    const Array x_kernel = on_gpu ? row_major(x_f, x_contiguous) : x_f;
    const Array m_kernel = on_gpu ? row_major(m_f, m_contiguous) : m_f;
    Array u_bf16 = on_gpu
        ? mc_scale_concat_bf16_metal(x_kernel, x_inv, m_kernel, m_inv)
        : mx::astype(mx::concatenate({x_f * x_inv, m_f * m_inv}, -1), mx::bfloat16);
    Array z = linear_project(u_bf16, w.down_weight, exact_lanes, mx::bfloat16);
    Array raw_gates = w.forget_gain
        ? linear_project(z, *w.forget_gain, exact_lanes, mx::float32)
        : mx::concatenate({linear_project(z, w.forget_weight, exact_lanes, mx::float32),
                           linear_project(z, w.gain_weight, exact_lanes, mx::float32)}, 1);
    if (on_gpu) {
        return message_controller_gate_mix_metal(raw_gates, x_kernel, m_kernel);
    }
    Array gates = mx::tanh(raw_gates);
    const int d = x_f.shape(1);
    Array forget = mx::slice(gates, {0, 0}, {x_f.shape(0), d});
    Array gain = mx::slice(gates, {0, d}, {x_f.shape(0), 2 * d});
    return (Array(1.0f, mx::float32) - forget) * x_f + gain * m_f;
}

Array message_controller_finish_rms_norm(const Array& u_bf16,
                                         const Array& x_kernel,
                                         const Array& m_kernel,
                                         const MessageControllerWeights& w,
                                         const Array& norm_weight,
                                         float eps,
                                         bool exact_lanes) {
    Array z = linear_project(u_bf16, w.down_weight, exact_lanes, mx::bfloat16);
    Array raw_gates = w.forget_gain
        ? linear_project(z, *w.forget_gain, exact_lanes, mx::float32)
        : mx::concatenate({linear_project(z, w.forget_weight, exact_lanes, mx::float32),
                           linear_project(z, w.gain_weight, exact_lanes, mx::float32)}, 1);
    return mc_gate_mix_rms_norm_bf16_metal(raw_gates, x_kernel, m_kernel, norm_weight, eps);
}

Array message_controller_mix_rms_norm_with_inv(const Array& x_f,
                                               const Array& x_inv,
                                               const Array& message,
                                               const MessageControllerWeights& w,
                                               const Array& norm_weight,
                                               float eps,
                                               bool exact_lanes,
                                               bool x_contiguous,
                                               bool m_contiguous) {
    const bool on_gpu = mx::default_device() == mx::Device::gpu;
    const bool use_fused = fused_mixing_enabled() && on_gpu &&
                           x_f.dtype() == mx::float32 && norm_weight.dtype() == mx::bfloat16 &&
                           x_f.ndim() == 2 && x_f.shape(0) > 0 && x_f.shape(1) >= 8 &&
                           (x_f.shape(1) % 4) == 0 && x_f.shape(1) <= 4096 &&
                           norm_weight.ndim() == 1 && norm_weight.shape(0) == x_f.shape(1);
    if (!use_fused) {
        Array mixed = message_controller_mix_with_inv(
            x_f, x_inv, message, w, eps, exact_lanes, x_contiguous, m_contiguous);
        return rms_norm_v2(mixed, norm_weight, eps);
    }
    Array m_f = message.dtype() == mx::float32 ? message : mx::astype(message, mx::float32);
    Array m_inv = unweighted_rms_inv_f32(m_f, eps);
    const auto row_major = [](const Array& input, bool known_contiguous) {
        return known_contiguous || input.shape(0) == 1 ||
               (input.is_available() && input.flags().row_contiguous)
            ? input : mx::contiguous(input);
    };
    const Array x_kernel = row_major(x_f, x_contiguous);
    const Array m_kernel = row_major(m_f, m_contiguous);
    Array u_bf16 = mc_scale_concat_bf16_metal(x_kernel, x_inv, m_kernel, m_inv);
    return message_controller_finish_rms_norm(
        u_bf16, x_kernel, m_kernel, w, norm_weight, eps, exact_lanes);
}

// Mix the residual states, one controller per message and its norm. One query serves every message
// or each message has its own. Returns no value when the visit needs the separate kernels.
std::optional<std::vector<Array>> joined_message_mix(const std::vector<Array>& blocks,
                                                     const Array& partial,
                                                     const Array& query,
                                                     std::vector<Array> messages,
                                                     bool m_contiguous,
                                                     std::span<const MessageControllerWeights* const> controllers,
                                                     std::span<const Array> norms,
                                                     float eps,
                                                     bool exact_lanes) {
    if (blocks.empty() || !block_attn_res_mc_supported(blocks.size() + 1, partial.shape())) return std::nullopt;
    std::vector<Array> states = blocks;
    states.push_back(partial);
    for (auto& m : messages) {
        if (m.dtype() != mx::float32) m = mx::astype(m, mx::float32);
        if (!m_contiguous && m.shape(0) != 1) m = mx::contiguous(m);
    }
    const auto joined = block_attn_res_mc_rms_scale_concat_bf16_metal(states, query, messages, eps);
    std::vector<Array> out;
    out.reserve(messages.size());
    for (size_t i = 0; i < messages.size(); ++i) {
        out.push_back(message_controller_finish_rms_norm(
            joined.inputs[i], joined.mixed[joined.mixed.size() == 1 ? 0 : i], messages[i],
            *controllers[i], norms[i], eps, exact_lanes));
    }
    return out;
}

inline bool use_fused_mc_rms_scale_concat(const Array& x, const Array& m,
                                          const Array& norm_weight) {
    return fused_mixing_enabled() && mx::default_device() == mx::Device::gpu &&
           x.ndim() == 2 && x.shape(0) >= 1 &&
           mc_rms_scale_concat_supported_width(x.shape(1)) &&
           m.shape() == x.shape() && norm_weight.dtype() == mx::bfloat16 &&
           norm_weight.ndim() == 1 && norm_weight.shape(0) == x.shape(1);
}

Array message_controller_mix_rms_norm(const Array& x,
                                      const Array& message,
                                      const MessageControllerWeights& w,
                                      const Array& norm_weight,
                                      float eps,
                                      bool exact_lanes,
                                      bool x_contiguous,
                                      bool m_contiguous) {
    Array x_f = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
    if (use_fused_mc_rms_scale_concat(x_f, message, norm_weight)) {
        Array m_f = message.dtype() == mx::float32 ? message : mx::astype(message, mx::float32);
        const auto row_major = [](const Array& input, bool known_contiguous) {
            return known_contiguous || input.shape(0) == 1 ||
                   (input.is_available() && input.flags().row_contiguous)
                ? input : mx::contiguous(input);
        };
        const Array x_kernel = row_major(x_f, x_contiguous);
        const Array m_kernel = row_major(m_f, m_contiguous);
        Array u_bf16 = mc_rms_scale_concat_bf16_metal(x_kernel, m_kernel, eps);
        return message_controller_finish_rms_norm(
            u_bf16, x_kernel, m_kernel, w, norm_weight, eps, exact_lanes);
    }
    Array x_inv = unweighted_rms_inv_f32(x_f, eps);
    return message_controller_mix_rms_norm_with_inv(
        x_f, x_inv, message, w, norm_weight, eps, exact_lanes, x_contiguous, m_contiguous);
}

}  // namespace

Array message_controller_mix(const Array& x,
                             const Array& message,
                             const MessageControllerWeights& w,
                             float eps,
                             bool exact_lanes) {
    Array x_f = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
    Array x_inv = unweighted_rms_inv_f32(x_f, eps);
    return message_controller_mix_with_inv(x_f, x_inv, message, w, eps, exact_lanes);
}

namespace {

// Set VESPERFORGE_INKLING2_PRUNE_LAST_VISIT=0 to disable Visit 47 light-cone pruning in A/B runs.
inline bool prune_last_visit_enabled() {
    const char* env = std::getenv("VESPERFORGE_INKLING2_PRUNE_LAST_VISIT");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

// Set VESPERFORGE_INKLING2_MTP_PRUNE=0 to disable MTP prefill tail-window pruning in A/B runs.
inline bool mtp_prune_enabled() {
    const char* env = std::getenv("VESPERFORGE_INKLING2_MTP_PRUNE");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

// Set VESPERFORGE_INKLING2_VERIFY_PIPE=0 to disable fused verify readout,
// async post-verify commits, and mid-trunk async_eval pipelining in A/B runs.
inline bool verify_pipe_enabled() {
    const char* env = std::getenv("VESPERFORGE_INKLING2_VERIFY_PIPE");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

// Cache pre-sliced [4, D] cross-pass query tensors per model to avoid per-step slice+concat.
// Retaining q and kv pins their ArrayDesc addresses so a destroyed model's id() cannot alias a new one.
inline std::vector<Array> get_cross_pass_q_loops(const Inkling2Model& model) {
    const auto& q = model.middle_cycle_cross_pass_queries;
    const auto& kv = model.middle_cycle_cross_pass_kv_queries;
    if (q.ndim() != 2 || kv.ndim() != 2) {
        if (model.config.num_passes > 1) {
            throw std::invalid_argument(
                "Inkling2 cross-pass queries must be 2D when num_passes > 1");
        }
        return {};
    }
    const int core_len = model.config.core_len();
    const int d = model.config.hidden_size;
    const auto dev = mx::default_device().type;
    using Key = std::tuple<uintptr_t, uintptr_t, int, int, mx::Device::DeviceType>;
    const Key key{q.id(), kv.id(), core_len, d, dev};

    static std::mutex mu;
    static std::optional<Key> cached_key;
    static std::optional<Array> cached_q;
    static std::optional<Array> cached_kv;
    static std::vector<Array> cached_loops;

    {
        std::lock_guard<std::mutex> lock(mu);
        if (cached_key.has_value() && *cached_key == key) {
            ++cross_pass_q_cache_hits;
            return cached_loops;
        }
    }

    std::vector<Array> loops;
    loops.reserve(static_cast<size_t>(core_len));
    for (int offset = 0; offset < core_len; ++offset) {
        Array q_attn = mx::slice(q, {2 * offset, 0}, {2 * offset + 1, d});
        Array q_k = mx::slice(kv, {2 * offset, 0}, {2 * offset + 1, d});
        Array q_v = mx::slice(kv, {2 * offset + 1, 0}, {2 * offset + 2, d});
        Array q_mlp = mx::slice(q, {2 * offset + 1, 0}, {2 * offset + 2, d});
        loops.push_back(mx::concatenate({q_attn, q_k, q_v, q_mlp}, 0));
    }
    mx::eval(loops);

    std::lock_guard<std::mutex> lock(mu);
    cached_key = key;
    cached_q = q;
    cached_kv = kv;
    cached_loops = loops;
    return loops;
}

thread_local std::vector<int> g_prefill_remaining_hint;

struct CrossPassMessages {
    Array m_q;
    Array m_k;
    Array m_v;
    Array m_mlp;
    bool contiguous = false;
};

struct VerifySconvInputs {
    Array k_in;
    Array v_in;
    Array attn_in;
    Array mlp_in;
};

struct TrunkResult {
    Array h_out;                           // [total_rows, D] BF16
    Array logits;                          // [rows_out, unpadded_vocab_size] F32
    Array verify_readout{0.0f};            // [rows_out, 2] U32 (finite, argmax)
    std::vector<Array> target_hiddens;     // 4 tensors of [total_rows, D] BF16
    std::vector<Array> external_taps;      // N tensors of [total_rows, D] BF16
    std::vector<std::optional<VerifySconvInputs>> verify_sconv_inputs;
};

inline Array embed_tokens_norm_impl(const Inkling2Model& model, std::span<const int32_t> tokens) {
    const int vocab = model.config.unpadded_vocab_size;
    if (std::any_of(tokens.begin(), tokens.end(), [vocab](int32_t id) { return id < 0 || id >= vocab; })) {
        throw std::out_of_range("Inkling 2 token is outside the unpadded vocabulary");
    }
    auto emb = model.streamed_embed
        ? glm_mmap_embed::lookup(model.streamed_embed,
              std::vector<uint32_t>(tokens.begin(), tokens.end()), vocab)
        : mx::take(model.embed, Array(tokens.data(), {static_cast<int>(tokens.size())}, mx::int32), 0);
    return rms_norm_v2(emb, model.embed_norm, model.config.rms_norm_eps);
}

inline Array compute_raw_logits_impl(const Array& h_out, const Inkling2Model& model,
                                     bool exact_lanes) {
    return project_unembed(h_out, model, exact_lanes);
}

inline Array compute_softcapped_logits(const Array& h_out, const Inkling2Model& model,
                                       bool exact_lanes) {
    Array raw = compute_raw_logits_impl(h_out, model, exact_lanes);
    return softcap_logits_metal(raw, model.config.final_logit_softcapping);
}

// Run one logical visit across a ragged cohort of lanes (handles W=1 prefill,
// W>=1 ragged cohort prefill, W>=1 batched decode, and multi-token verify).
inline void run_logical_visit(const Inkling2Model& model,
                              std::span<const PrefillLane> lanes,
                              const std::vector<int>& ends,
                              const Array& lane_ends,
                              const std::optional<Array>& global_tau,
                              int visit_idx,
                              int phys_layer,
                              int pass_idx,
                              const std::optional<CrossPassMessages>& messages,
                              std::vector<Array>& blocks,
                              Array& partial,
                              std::vector<Array>& captured_targets,
                              const ExternalTapSpec* external_tap_spec,
                              std::vector<Array>& captured_external,
                              bool exact_lanes,
                              std::vector<Array>& pending_roots,
                              std::span<std::optional<VerifySconvInputs>> verify_sconv_inputs,
                              bool single_stream_decode,
                              bool nax_sdpa,
                              const std::vector<int>* mtp_capture_starts = nullptr,
                              bool* flushed_mid_trunk = nullptr) {
    const auto& cfg = model.config;
    const auto& lw = model.layers[static_cast<size_t>(phys_layer)];
    const int cid = cfg.cache_id(phys_layer, pass_idx);
    const bool is_global = cfg.is_global_physical_layer(phys_layer);
    const int total_rows = ends.back();
    const bool single_lane = (lanes.size() == 1);
    const int d = cfg.hidden_size;

    // DSpark target_layer_ids capture: visits 5, 23, 41 capture state.partial BEFORE the visit.
    for (int slot = 0; !captured_targets.empty() && slot < 3; ++slot) {
        if (visit_idx == cfg.mtp_target_layer_ids[static_cast<size_t>(slot)]) {
            if (mtp_capture_starts == nullptr) {
                captured_targets[static_cast<size_t>(slot)] = mx::astype(partial, mx::bfloat16);
            } else {
                std::vector<std::pair<int, int>> spans;
                spans.reserve(lanes.size());
                for (size_t i = 0; i < lanes.size(); ++i) {
                    const int a = ends[i] + (*mtp_capture_starts)[i];
                    const int b = ends[i + 1];
                    if (a < b) {
                        spans.emplace_back(a, b - a);
                    }
                }
                captured_targets[static_cast<size_t>(slot)] =
                    mtp_cast_bf16_spans_metal(partial, spans);
            }
        }
    }
    if (external_tap_spec && !captured_external.empty()) {
        for (size_t slot = 0; slot < external_tap_spec->layer_ids.size(); ++slot) {
            if (visit_idx == external_tap_spec->layer_ids[slot]) {
                captured_external[slot] = mx::astype(partial, mx::bfloat16);
            }
        }
    }

    // 1. Attention input via BlockAttnRes + optional MessageController + input norm(s).
    Array h_q(0.0f);
    Array h_k(0.0f);
    Array h_v(0.0f);
    std::optional<std::vector<Array>> joined;
    if (messages && !blocks.empty()) {
        const std::array<const MessageControllerWeights*, 3> controllers{
            &lw.controllers->attn, &lw.controllers->k, &lw.controllers->v};
        const auto norms = is_global
            ? std::array<Array, 3>{*lw.q_input_norm, *lw.k_input_norm, *lw.v_input_norm}
            : std::array<Array, 3>{*lw.attn_norm, *lw.attn_norm, *lw.attn_norm};
        joined = joined_message_mix(
            blocks, partial, model.attn_res_attn_queries[static_cast<size_t>(phys_layer - 1)],
            {messages->m_q, messages->m_k, messages->m_v}, messages->contiguous,
            controllers, norms, cfg.rms_norm_eps, exact_lanes);
    }
    if (joined) {
        h_q = std::move((*joined)[0]);
        h_k = std::move((*joined)[1]);
        h_v = std::move((*joined)[2]);
    } else if (is_global && !messages && !blocks.empty()) {
        const std::array<Array, 3> norms{*lw.q_input_norm, *lw.k_input_norm, *lw.v_input_norm};
        auto parts = block_attn_res_split_rms_norm_bf16(
            blocks, partial, model.attn_res_attn_queries[static_cast<size_t>(phys_layer - 1)],
            norms, cfg.rms_norm_eps);
        h_q = std::move(parts[0]);
        h_k = std::move(parts[1]);
        h_v = std::move(parts[2]);
    } else if (is_global) {
        Array q_in(0.0f);
        Array k_in(0.0f);
        Array v_in(0.0f);
        bool qkv_contiguous = false;
        if (blocks.empty()) {
            q_in = partial;
            k_in = partial;
            v_in = partial;
            qkv_contiguous = true;
        } else {
            auto parts = block_attn_res_split(
                blocks, partial,
                model.attn_res_attn_queries[static_cast<size_t>(phys_layer - 1)],
                cfg.rms_norm_eps);
            q_in = std::move(parts[0]);
            k_in = std::move(parts[1]);
            v_in = std::move(parts[2]);
            qkv_contiguous = fused_mixing_enabled() && mx::default_device() == mx::Device::gpu &&
                             (d % 128) == 0 && (blocks.size() + 1) <= 6;
        }
        if (messages.has_value()) {
            h_q = message_controller_mix_rms_norm(
                q_in, messages->m_q, lw.controllers->attn, *lw.q_input_norm,
                cfg.rms_norm_eps, exact_lanes, qkv_contiguous, messages->contiguous);
            h_k = message_controller_mix_rms_norm(
                k_in, messages->m_k, lw.controllers->k, *lw.k_input_norm,
                cfg.rms_norm_eps, exact_lanes, qkv_contiguous, messages->contiguous);
            h_v = message_controller_mix_rms_norm(
                v_in, messages->m_v, lw.controllers->v, *lw.v_input_norm,
                cfg.rms_norm_eps, exact_lanes, qkv_contiguous, messages->contiguous);
        } else {
            h_q = rms_norm_v2(q_in, *lw.q_input_norm, cfg.rms_norm_eps);
            h_k = rms_norm_v2(k_in, *lw.k_input_norm, cfg.rms_norm_eps);
            h_v = rms_norm_v2(v_in, *lw.v_input_norm, cfg.rms_norm_eps);
        }
    } else {
        if (messages.has_value()) {
            Array a_in = blocks.empty()
                ? partial
                : block_attn_res(blocks, partial,
                                 model.attn_res_attn_queries[static_cast<size_t>(phys_layer - 1)],
                                 cfg.rms_norm_eps);
            Array a_f = a_in.dtype() == mx::float32 ? a_in : mx::astype(a_in, mx::float32);
            const bool a_contiguous = true;
            if (use_fused_mc_rms_scale_concat(a_f, messages->m_q, *lw.attn_norm) &&
                messages->m_k.shape() == a_f.shape() && messages->m_v.shape() == a_f.shape()) {
                const auto row_major = [](const Array& input, bool known_contiguous) {
                    return known_contiguous || input.shape(0) == 1 ||
                           (input.is_available() && input.flags().row_contiguous)
                        ? input : mx::contiguous(input);
                };
                Array mq_f = messages->m_q.dtype() == mx::float32
                    ? messages->m_q : mx::astype(messages->m_q, mx::float32);
                Array mk_f = messages->m_k.dtype() == mx::float32
                    ? messages->m_k : mx::astype(messages->m_k, mx::float32);
                Array mv_f = messages->m_v.dtype() == mx::float32
                    ? messages->m_v : mx::astype(messages->m_v, mx::float32);
                const Array x_k = row_major(a_f, a_contiguous);
                const Array mq_k = row_major(mq_f, messages->contiguous);
                const Array mk_k = row_major(mk_f, messages->contiguous);
                const Array mv_k = row_major(mv_f, messages->contiguous);
                auto u_triple = mc_rms_scale_concat_triple_bf16_metal(
                    x_k, mq_k, mk_k, mv_k, cfg.rms_norm_eps);
                h_q = message_controller_finish_rms_norm(
                    u_triple[0], x_k, mq_k, lw.controllers->attn, *lw.attn_norm,
                    cfg.rms_norm_eps, exact_lanes);
                h_k = message_controller_finish_rms_norm(
                    u_triple[1], x_k, mk_k, lw.controllers->k, *lw.attn_norm,
                    cfg.rms_norm_eps, exact_lanes);
                h_v = message_controller_finish_rms_norm(
                    u_triple[2], x_k, mv_k, lw.controllers->v, *lw.attn_norm,
                    cfg.rms_norm_eps, exact_lanes);
            } else {
                Array a_inv = unweighted_rms_inv_f32(a_f, cfg.rms_norm_eps);
                h_q = message_controller_mix_rms_norm_with_inv(
                    a_f, a_inv, messages->m_q, lw.controllers->attn, *lw.attn_norm,
                    cfg.rms_norm_eps, exact_lanes, a_contiguous, messages->contiguous);
                h_k = message_controller_mix_rms_norm_with_inv(
                    a_f, a_inv, messages->m_k, lw.controllers->k, *lw.attn_norm,
                    cfg.rms_norm_eps, exact_lanes, a_contiguous, messages->contiguous);
                h_v = message_controller_mix_rms_norm_with_inv(
                    a_f, a_inv, messages->m_v, lw.controllers->v, *lw.attn_norm,
                    cfg.rms_norm_eps, exact_lanes, a_contiguous, messages->contiguous);
            }
        } else {
            Array h_shared = blocks.empty()
                ? rms_norm_v2(partial, *lw.attn_norm, cfg.rms_norm_eps)
                : block_attn_res_rms_norm_bf16(
                      blocks, partial,
                      model.attn_res_attn_queries[static_cast<size_t>(phys_layer - 1)],
                      *lw.attn_norm, cfg.rms_norm_eps);
            h_q = h_shared;
            h_k = h_shared;
            h_v = h_shared;
        }
    }

    // 2. Shared input projections across all lanes in the cohort/batch.
    const auto& aw = lw.attn;
    const int num_q = cfg.num_attention_heads;
    const int num_kv = cfg.num_key_value_heads;
    const int hd = cfg.head_dim;

    const auto project = [&](const Array& h, const Array& weight) {
        return linear_project(h, weight, exact_lanes, mx::bfloat16);
    };
    const bool shared_kv = aw.packed_kv && !messages;
    const int q_width = aw.wq_du.shape(0) + aw.wr_du.shape(0) + aw.gate_attn.shape(0) + aw.attn_sink_proj.shape(0);
    const auto q_weights = aw.packed_q_projection && aw.packed_kv && !shared_kv
        ? std::optional<Array>(mx::slice(*aw.packed_q_projection, {0, 0}, {q_width, d}))
        : aw.packed_q_projection;
    Array packed = q_weights ? project(h_q, *q_weights) : Array(0.f);
    int projection_offset = 0;
    const auto from_q_projection = [&](const Array& weight) -> ProjectionSlice {
        if (!q_weights) return project(h_q, weight);
        ProjectionSlice part(packed, projection_offset, weight.shape(0));
        projection_offset += part.width;
        return part;
    };
    auto q_all = from_q_projection(aw.wq_du);
    auto r_all = from_q_projection(aw.wr_du);
    auto g_all = from_q_projection(aw.gate_attn);
    auto sink_all = from_q_projection(aw.attn_sink_proj);
    std::optional<ProjectionSlice> k_dyn;
    std::optional<ProjectionSlice> v_dyn;
    const auto project_kv = [&](const Array& h, const Array& weight,
                                const std::optional<DynamicSconvWeights>& dynamic,
                                const std::optional<Array>& packed_dynamic,
                                std::optional<ProjectionSlice>& dyn) -> ProjectionSlice {
        if (shared_kv) return from_q_projection(weight);
        if (!is_global) return project(h, weight);
        auto joined = project_dynamic(h, weight, dynamic->weight_proj, packed_dynamic, exact_lanes);
        dyn = std::move(joined.dynamic);
        return std::move(joined.kv);
    };
    auto k_all = project_kv(h_k, aw.wk_dv, aw.k_sconv_dynamic, aw.packed_k_dynamic, k_dyn);
    auto v_all = project_kv(h_v, aw.wv_dv, aw.v_sconv_dynamic, aw.packed_v_dynamic, v_dyn);

    const auto convolution = [&](Array SconvLayerState::*field, const auto& run) {
        std::vector<Array> states;
        states.reserve(lanes.size());
        for (const auto& lane : lanes) states.push_back(lane.session->sconv_state(cid).*field);
        SconvBatch result = run(states);
        for (size_t lane = 0; lane < lanes.size(); ++lane) {
            lanes[lane].session->sconv_state(cid).*field = result.state(static_cast<int>(lane));
        }
        return result.output;
    };
    std::vector<Array> k_states;
    std::vector<Array> v_states;
    k_states.reserve(lanes.size());
    v_states.reserve(lanes.size());
    for (const auto& lane : lanes) {
        const auto& sc = lane.session->sconv_state(cid);
        k_states.push_back(sc.k_conv);
        v_states.push_back(sc.v_conv);
    }
    const Array& k_w = is_global ? aw.k_sconv_dynamic->static_w : aw.k_sconv_static->weight;
    const Array& v_w = is_global ? aw.v_sconv_dynamic->static_w : aw.v_sconv_static->weight;
    const std::optional<Array> no_tau;
    auto fused_prep = sconv_qkv_r_prep(
        q_all, k_all, v_all, r_all, sink_all, k_states, v_states, lane_ends,
        k_w, v_w, k_dyn, v_dyn, aw.q_l2_clip_scale, aw.rel_l2_clip_scale,
        is_global ? global_tau : no_tau, cfg);
    for (size_t lane = 0; lane < lanes.size(); ++lane) {
        auto& sc = lanes[lane].session->sconv_state(cid);
        sc.k_conv = fused_prep.k_state(static_cast<int>(lane));
        sc.v_conv = fused_prep.v_state(static_cast<int>(lane));
    }
    const std::array<Array, 5> prepared{
        std::move(fused_prep.q), std::move(fused_prep.k), std::move(fused_prep.v),
        std::move(fused_prep.r), std::move(fused_prep.sink)};

    bool all_single_token = !single_lane && lanes.size() <= 4;
    if (all_single_token) {
        for (size_t i = 0; i < lanes.size(); ++i) {
            if (ends[i + 1] - ends[i] != 1) {
                all_single_token = false;
                break;
            }
        }
    }

    bool can_swa_verify_batch = false;
    if (!is_global && !single_lane && !all_single_token && lanes.size() <= 4 &&
        ends.back() <= 16 && swa_verify_batch_enabled()) {
        const int max_lane_len = exact_lanes
            ? std::min(16, cfg.swa_ring_slack)
            : std::min(8, cfg.swa_ring_slack);
        can_swa_verify_batch = true;
        for (size_t i = 0; i < lanes.size(); ++i) {
            const int lane_len = ends[i + 1] - ends[i];
            if (lane_len < 1 || lane_len > max_lane_len) {
                can_swa_verify_batch = false;
                break;
            }
        }
    }

    Array attention_all(0.0f);
    if (!is_global && all_single_token) {
        std::vector<const SwaRingKvCache*> rings;
        std::vector<int> start_positions;
        rings.reserve(lanes.size());
        start_positions.reserve(lanes.size());
        for (size_t i = 0; i < lanes.size(); ++i) {
            auto& sess = *lanes[i].session;
            auto& kv_slot = sess.kv_slot(cid);
            const int start_pos = sess.position();
            const int s0 = ends[i];
            const int s1 = ends[i + 1];
            Array k_h = mx::slice(prepared[1], {s0, 0, 0}, {s1, num_kv, hd});
            Array v_h = mx::slice(prepared[2], {s0, 0, 0}, {s1, num_kv, hd});
            kv_slot.append(k_h, v_h);
            kv_slot.retain_roots(start_pos, pending_roots);
            rings.push_back(&kv_slot.swa_ring);
            start_positions.push_back(start_pos);
        }
        Array attn_batch = inkling2_swa_attention_batch(
            prepared[0], prepared[3], prepared[4], aw.rel_logits_proj_t,
            rings, start_positions, cfg.sliding_window_size, cfg.rel_extent, hd, cfg.d_rel);
        attention_all = gate_attn_metal(mx::reshape(attn_batch, {ends.back(), num_q * hd}), g_all);
    } else if (can_swa_verify_batch) {
        std::vector<const SwaRingKvCache*> rings;
        std::vector<int> start_positions;
        rings.reserve(lanes.size());
        start_positions.reserve(lanes.size());
        for (size_t i = 0; i < lanes.size(); ++i) {
            auto& sess = *lanes[i].session;
            auto& kv_slot = sess.kv_slot(cid);
            const int start_pos = sess.position();
            const int s0 = ends[i];
            const int s1 = ends[i + 1];
            Array k_h = mx::slice(prepared[1], {s0, 0, 0}, {s1, num_kv, hd});
            Array v_h = mx::slice(prepared[2], {s0, 0, 0}, {s1, num_kv, hd});
            kv_slot.append(k_h, v_h);
            kv_slot.retain_roots(start_pos, pending_roots);
            rings.push_back(&kv_slot.swa_ring);
            start_positions.push_back(start_pos);
        }
        Array attn_batch = inkling2_swa_attention_verify_batch(
            prepared[0], prepared[3], prepared[4], aw.rel_logits_proj_t,
            rings, start_positions, ends, cfg.sliding_window_size, cfg.rel_extent, hd, cfg.d_rel);
        attention_all = gate_attn_metal(mx::reshape(attn_batch, {ends.back(), num_q * hd}), g_all);
    } else if (is_global && all_single_token) {
        std::vector<const PagedKvPool*> pools;
        std::vector<int> start_positions;
        std::vector<int> total_lens;
        pools.reserve(lanes.size());
        start_positions.reserve(lanes.size());
        total_lens.reserve(lanes.size());
        for (size_t i = 0; i < lanes.size(); ++i) {
            auto& sess = *lanes[i].session;
            auto& kv_slot = sess.kv_slot(cid);
            const int start_pos = sess.position();
            const int s0 = ends[i];
            const int s1 = ends[i + 1];
            Array k_h = mx::slice(prepared[1], {s0, 0, 0}, {s1, num_kv, hd});
            Array v_h = mx::slice(prepared[2], {s0, 0, 0}, {s1, num_kv, hd});
            kv_slot.append(k_h, v_h);
            kv_slot.retain_roots(start_pos, pending_roots);
            pools.push_back(&kv_slot.global_pool);
            start_positions.push_back(start_pos);
            total_lens.push_back(start_pos + (s1 - s0));
        }
        Array attn_batch = inkling2_global_attention_batch(
            prepared[0], prepared[3], prepared[4], aw.rel_logits_proj_t,
            pools, start_positions, total_lens, cfg.rel_extent, hd, cfg.d_rel, nax_sdpa);
        attention_all = gate_attn_metal(mx::reshape(attn_batch, {ends.back(), num_q * hd}), g_all);
    } else {
        std::vector<Array> attention;
        attention.reserve(lanes.size());
        for (size_t i = 0; i < lanes.size(); ++i) {
            auto& sess = *lanes[i].session;
            auto& kv_slot = sess.kv_slot(cid);
            const int start_pos = sess.position();
            const int s0 = ends[i];
            const int s1 = ends[i + 1];
            const int lane_len = s1 - s0;
            const auto slice = [&](const Array& x) {
                return single_lane ? x : mx::slice(x, {s0, 0, 0}, {s1, x.shape(1), x.shape(2)});
            };
            Array q_h = slice(prepared[0]);
            Array k_h = slice(prepared[1]);
            Array v_h = slice(prepared[2]);
            Array r_h = slice(prepared[3]);
            Array sink_l = single_lane ? prepared[4] : mx::slice(prepared[4], {s0, 0}, {s1, num_q});

            Array attn_h(0.0f);
            if (!is_global && lane_len > cfg.swa_ring_slack) {
                Array k_lin = k_h;
                Array v_lin = v_h;
                int lin_base_pos = start_pos;
                if (start_pos > 0) {
                    auto [hk, hv] = kv_slot.swa_ring.read_window(start_pos);
                    lin_base_pos = start_pos - hk.shape(0);
                    k_lin = mx::concatenate({hk, k_h}, 0);
                    v_lin = mx::concatenate({hv, v_h}, 0);
                }
                attn_h = inkling2_swa_attention_linear(
                    q_h, r_h, sink_l, aw.rel_logits_proj_t, k_lin, v_lin,
                    start_pos, lin_base_pos, cfg.sliding_window_size, cfg.rel_extent,
                    hd, cfg.d_rel, exact_lanes);
                kv_slot.append(k_h, v_h);
                kv_slot.retain_roots(start_pos, pending_roots);
            } else {
                kv_slot.append(k_h, v_h);
                kv_slot.retain_roots(start_pos, pending_roots);
                const int total_len = start_pos + lane_len;

                if (is_global && single_stream_decode) {
                    attn_h = inkling2_global_attention_decode<true>(
                        q_h, r_h, sink_l, aw.rel_logits_proj_t, kv_slot.global_pool,
                        start_pos, total_len, cfg.rel_extent, hd, cfg.d_rel, nax_sdpa);
                } else {
                    attn_h = is_global
                        ? inkling2_global_attention_paged(q_h, r_h, sink_l, aw.rel_logits_proj_t,
                                                          kv_slot.global_pool, start_pos, total_len,
                                                          cfg.rel_extent, hd, cfg.d_rel, exact_lanes, nax_sdpa)
                        : inkling2_swa_attention_metal(q_h, r_h, sink_l, aw.rel_logits_proj_t,
                                                       kv_slot.swa_ring, start_pos, cfg.sliding_window_size,
                                                       cfg.rel_extent, hd, cfg.d_rel, exact_lanes);
                }
            }

            attention.push_back(mx::reshape(attn_h, {lane_len, num_q * hd}));
        }
        attention_all = single_lane
            ? gate_attn_metal(attention[0], g_all)
            : gate_attn_lanes_metal(attention, g_all);
    }
    Array attn_proj = project(attention_all, aw.wo_ud);

    // 4. MLP input via BlockAttnRes + optional MessageController + mlp_norm.
    const bool block_boundary = (phys_layer % cfg.n_layers_per_attn_res_block) == 0;
    Array h_mlp(0.0f);
    Array attn_residual(0.0f);
    const auto mix_mlp_message = [&](const std::vector<Array>& states) {
        const Array& query = model.attn_res_mlp_queries[static_cast<size_t>(phys_layer)];
        const std::array<const MessageControllerWeights*, 1> controllers{&lw.controllers->mlp};
        if (auto mixed = joined_message_mix(
                states, attn_residual, query, {messages->m_mlp}, messages->contiguous,
                controllers, std::span<const Array>(&lw.mlp_norm, 1), cfg.rms_norm_eps, exact_lanes)) {
            return std::move(mixed->front());
        }
        return message_controller_mix_rms_norm(
            block_attn_res(states, attn_residual, query, cfg.rms_norm_eps),
            messages->m_mlp, lw.controllers->mlp, lw.mlp_norm,
            cfg.rms_norm_eps, exact_lanes, /*x_contiguous=*/true, messages->contiguous);
    };
    if (block_boundary) {
        attn_residual = convolution(&SconvLayerState::attn_conv, [&](const auto& states) {
            return static_sconv_batch_f32(attn_proj, states, lane_ends, lw.attn_sconv);
        });
        std::vector<Array> tmp_blocks = blocks;
        tmp_blocks.push_back(partial);
        if (messages.has_value()) {
            h_mlp = mix_mlp_message(tmp_blocks);
        } else {
            h_mlp = block_attn_res_rms_norm_bf16(
                tmp_blocks, attn_residual,
                model.attn_res_mlp_queries[static_cast<size_t>(phys_layer)],
                lw.mlp_norm, cfg.rms_norm_eps);
        }
    } else {
        attn_residual = convolution(&SconvLayerState::attn_conv, [&](const auto& states) {
            return static_sconv_batch_add_residual(
                attn_proj, states, lane_ends, lw.attn_sconv, partial);
        });
        if (messages.has_value()) {
            h_mlp = mix_mlp_message(blocks);
        } else {
            h_mlp = block_attn_res_rms_norm_bf16(
                blocks, attn_residual,
                model.attn_res_mlp_queries[static_cast<size_t>(phys_layer)],
                lw.mlp_norm, cfg.rms_norm_eps);
        }
    }

    // 5. Shared MoE forward across all lanes, then fused post-MLP static SConv + FP32 residual.
    Array moe_raw = inkling2_moe_forward(h_mlp, lw.moe, cfg, exact_lanes);
    if (!verify_sconv_inputs.empty()) {
        auto k_in = k_all.view();
        auto v_in = v_all.view();
        verify_sconv_inputs[cid].emplace(VerifySconvInputs{k_in, v_in, attn_proj, moe_raw});
        pending_roots.insert(pending_roots.end(), {k_in, v_in, attn_proj, moe_raw});
    }
    if (block_boundary) {
        blocks.push_back(partial);
    }
    partial = convolution(&SconvLayerState::mlp_conv, [&](const auto& states) {
        return static_sconv_batch_add_residual(
            moe_raw, states, lane_ends, lw.mlp_sconv, attn_residual);
    });
    for (const auto& lane : lanes) lane.session->sconv_state(cid).collect_roots(pending_roots);
    // Pipeline every 6-visit block so CPU graph building overlaps GPU execution and
    // transient buffers recycle cleanly across the 48 visits.
    const bool verify_pipe = verify_pipe_enabled();
    if (is_global && visit_idx + 1 < cfg.num_visits() && (verify_pipe || total_rows >= 256)) {
        if (verify_pipe) {
            std::vector<Array> stage = std::move(pending_roots);
            pending_roots.clear();
            stage.push_back(partial);
            vf::async_eval(std::move(stage));
            if (flushed_mid_trunk) *flushed_mid_trunk = true;
        } else {
            std::vector<Array> stage = pending_roots;
            stage.push_back(partial);
            vf::async_eval(stage);
        }
    }
}

struct PrunedFinalResult {
    Array h_out_tail;         // [out_ends.back(), D] BF16 (or empty if out_ends.back() == 0)
    std::vector<int> out_ends;
    std::vector<int> out_starts;
};

// Pruned final global visit (Visit 47 in Inkling-2-Mini):
// - K, V and k_conv, v_conv always run over all [0, S) rows for exact future attention.
// - Q, Global Attention, gate_attn, wo_ud, attn_sconv run only over the last R_out + 6 rows
//   (accounting for remaining_after tokens in subsequent chunks).
// - MoE and mlp_sconv run only over the last R_out + 3 rows.
// - Final BlockAttnRes + norm runs only over the last R_out rows.
inline PrunedFinalResult run_pruned_last_visit(
    const Inkling2Model& model,
    std::span<const PrefillLane> lanes,
    const std::vector<int>& ends,
    const Array& lane_ends,
    const std::optional<Array>& global_tau,
    int phys_layer,
    const std::vector<int>& attn_starts,
    const std::vector<int>& mlp_starts,
    const std::vector<int>& out_starts,
    std::vector<Array>& blocks,
    const Array& partial,
    bool exact_lanes,
    std::vector<Array>& pending_roots) {
    const auto& cfg = model.config;
    const auto& lw = model.layers[static_cast<size_t>(phys_layer)];
    const auto& aw = lw.attn;
    const int cid = cfg.cache_id(phys_layer, 0);
    const int total_rows = ends.back();
    const bool single_lane = (lanes.size() == 1);
    const int d = cfg.hidden_size;
    const int num_q = cfg.num_attention_heads;
    const int num_kv = cfg.num_key_value_heads;
    const int hd = cfg.head_dim;

    auto build_ends = [&](const std::vector<int>& starts) {
        std::vector<int> sub_ends;
        sub_ends.reserve(lanes.size() + 1);
        sub_ends.push_back(0);
        for (size_t i = 0; i < lanes.size(); ++i) {
            const int s_len = ends[i + 1] - ends[i];
            sub_ends.push_back(sub_ends.back() + (s_len - starts[i]));
        }
        return sub_ends;
    };
    const std::vector<int> attn_ends = build_ends(attn_starts);
    const std::vector<int> mlp_ends = build_ends(mlp_starts);
    const std::vector<int> out_ends = build_ends(out_starts);

    // 1. Attention input norms for K, V (full length) and Q (sliced to active tail below).
    // Chunks without a Q tail skip the Q mix.
    const bool has_tail = attn_ends.back() > 0;
    const Array& queries = model.attn_res_attn_queries[static_cast<size_t>(phys_layer - 1)];
    std::vector<Array> norms{*lw.k_input_norm, *lw.v_input_norm};
    if (has_tail) norms.insert(norms.begin(), *lw.q_input_norm);
    const auto h_parts = block_attn_res_split_rms_norm_bf16(
        blocks, partial, has_tail ? queries : mx::slice(queries, {1, 0}, {3, d}), norms, cfg.rms_norm_eps);
    const Array& h_k = h_parts[h_parts.size() - 2];
    const Array& h_v = h_parts.back();

    const auto project = [&](const Array& h, const Array& weight) {
        return linear_project(h, weight, exact_lanes, mx::bfloat16);
    };
    const auto convolution = [&](Array SconvLayerState::*field, const auto& run) {
        std::vector<Array> states;
        states.reserve(lanes.size());
        for (const auto& lane : lanes) states.push_back(lane.session->sconv_state(cid).*field);
        SconvBatch result = run(states);
        for (size_t lane = 0; lane < lanes.size(); ++lane) {
            lanes[lane].session->sconv_state(cid).*field = result.state(static_cast<int>(lane));
        }
        return result.output;
    };

    // 2. Always compute full-length K, V projections, dynamic SConv, and KV cache append.
    const auto k_all = project_dynamic(h_k, aw.wk_dv, aw.k_sconv_dynamic->weight_proj,
                                       aw.packed_k_dynamic, exact_lanes);
    const auto v_all = project_dynamic(h_v, aw.wv_dv, aw.v_sconv_dynamic->weight_proj,
                                       aw.packed_v_dynamic, exact_lanes);
    std::vector<Array> k_states;
    std::vector<Array> v_states;
    for (const auto& lane : lanes) {
        const auto& sc = lane.session->sconv_state(cid);
        k_states.push_back(sc.k_conv);
        v_states.push_back(sc.v_conv);
    }
    const auto kv = sconv_kv_prep(
        k_all.kv, v_all.kv, k_states, v_states, lane_ends,
        aw.k_sconv_dynamic->static_w, aw.v_sconv_dynamic->static_w, k_all.dynamic, v_all.dynamic, cfg);
    for (size_t lane = 0; lane < lanes.size(); ++lane) {
        auto& sc = lanes[lane].session->sconv_state(cid);
        sc.k_conv = kv.k_state(static_cast<int>(lane));
        sc.v_conv = kv.v_state(static_cast<int>(lane));
    }
    for (size_t i = 0; i < lanes.size(); ++i) {
        auto& sess = *lanes[i].session;
        auto& kv_slot = sess.kv_slot(cid);
        const int start_pos = sess.position();
        const int s0 = ends[i];
        const int s1 = ends[i + 1];
        Array k_h = single_lane ? kv.k : mx::slice(kv.k, {s0, 0, 0}, {s1, num_kv, hd});
        Array v_h = single_lane ? kv.v : mx::slice(kv.v, {s0, 0, 0}, {s1, num_kv, hd});
        kv_slot.append(k_h, v_h);
        kv_slot.retain_roots(start_pos, pending_roots);
    }

    if (!has_tail) {
        for (const auto& lane : lanes) lane.session->sconv_state(cid).collect_roots(pending_roots);
        return {mx::zeros({0, d}, mx::bfloat16), out_ends, out_starts};
    }

    const auto gather_rows = [&](const Array& arr, const std::vector<int>& starts) -> Array {
        if (single_lane) {
            const int s = starts[0];
            if (s == 0) return arr;
            if (arr.ndim() == 2) return mx::slice(arr, {s, 0}, {total_rows, arr.shape(1)});
            return mx::slice(arr, {s, 0, 0}, {total_rows, arr.shape(1), arr.shape(2)});
        }
        std::vector<Array> parts;
        parts.reserve(lanes.size());
        for (size_t i = 0; i < lanes.size(); ++i) {
            const int a = ends[i] + starts[i];
            const int b = ends[i + 1];
            if (a < b) {
                if (arr.ndim() == 2) parts.push_back(mx::slice(arr, {a, 0}, {b, arr.shape(1)}));
                else parts.push_back(mx::slice(arr, {a, 0, 0}, {b, arr.shape(1), arr.shape(2)}));
            }
        }
        return parts.size() == 1 ? parts[0] : mx::concatenate(parts, 0);
    };

    // 3. Tail Q/R/gate/sink projection + Global Attention + wo_ud + attn_sconv.
    Array h_q_tail = gather_rows(h_parts[0], attn_starts);
    const int q_width = aw.wq_du.shape(0) + aw.wr_du.shape(0) + aw.gate_attn.shape(0) + aw.attn_sink_proj.shape(0);
    const auto q_weights = aw.packed_q_projection
        ? std::optional<Array>(aw.packed_kv
              ? mx::slice(*aw.packed_q_projection, {0, 0}, {q_width, d})
              : *aw.packed_q_projection)
        : std::nullopt;
    Array packed_q = q_weights ? project(h_q_tail, *q_weights) : Array(0.0f);
    int proj_off = 0;
    const auto from_q = [&](const Array& weight) -> ProjectionSlice {
        if (!q_weights) return project(h_q_tail, weight);
        ProjectionSlice part(packed_q, proj_off, weight.shape(0));
        proj_off += part.width;
        return part;
    };
    auto q_tail = from_q(aw.wq_du);
    auto r_tail = from_q(aw.wr_du);
    auto g_tail = from_q(aw.gate_attn);
    auto sink_tail = from_q(aw.attn_sink_proj);

    std::optional<Array> tau_tail;
    if (global_tau.has_value()) {
        tau_tail = gather_rows(*global_tau, attn_starts);
    }
    auto qr_prep = qr_sink_prep_metal(
        q_tail, r_tail, sink_tail, aw.q_l2_clip_scale, aw.rel_l2_clip_scale, tau_tail, cfg);

    std::vector<Array> attn_parts;
    attn_parts.reserve(lanes.size());
    for (size_t i = 0; i < lanes.size(); ++i) {
        const int a0 = attn_ends[i];
        const int a1 = attn_ends[i + 1];
        const int n_attn = a1 - a0;
        if (n_attn <= 0) continue;
        auto& sess = *lanes[i].session;
        auto& kv_slot = sess.kv_slot(cid);
        const int start_pos = sess.position();
        const int s_len = ends[i + 1] - ends[i];
        const int total_len = start_pos + s_len;
        const int q_start_pos = start_pos + attn_starts[i];
        const bool all_this_lane = (a0 == 0 && a1 == attn_ends.back());
        Array q_h = all_this_lane ? qr_prep[0] : mx::slice(qr_prep[0], {a0, 0, 0}, {a1, num_q, hd});
        Array r_h = all_this_lane ? qr_prep[1] : mx::slice(qr_prep[1], {a0, 0, 0}, {a1, num_q, cfg.d_rel});
        Array sink_l = all_this_lane ? qr_prep[2] : mx::slice(qr_prep[2], {a0, 0}, {a1, num_q});
        Array attn_h = inkling2_global_attention_paged(
            q_h, r_h, sink_l, aw.rel_logits_proj_t,
            kv_slot.global_pool, q_start_pos, total_len,
            cfg.rel_extent, hd, cfg.d_rel, exact_lanes);
        attn_parts.push_back(mx::reshape(attn_h, {n_attn, num_q * hd}));
    }
    Array gated_tail = attn_parts.size() == 1
        ? gate_attn_metal(attn_parts[0], g_tail)
        : gate_attn_lanes_metal(attn_parts, g_tail);
    Array attn_proj_tail = project(gated_tail, aw.wo_ud);

    const bool block_boundary = (phys_layer % cfg.n_layers_per_attn_res_block) == 0;
    const Array attn_ends_arr(attn_ends.data(), {static_cast<int>(attn_ends.size())}, mx::int32);
    Array tmp_partial_attn(0.0f);
    if (block_boundary) {
        tmp_partial_attn = convolution(&SconvLayerState::attn_conv, [&](const auto& states) {
            return static_sconv_batch_f32(attn_proj_tail, states, attn_ends_arr, lw.attn_sconv);
        });
    } else {
        Array partial_tail = gather_rows(partial, attn_starts);
        tmp_partial_attn = convolution(&SconvLayerState::attn_conv, [&](const auto& states) {
            return static_sconv_batch_add_residual(
                attn_proj_tail, states, attn_ends_arr, lw.attn_sconv, partial_tail);
        });
    }

    if (mlp_ends.back() == 0) {
        for (const auto& lane : lanes) lane.session->sconv_state(cid).collect_roots(pending_roots);
        return {mx::zeros({0, d}, mx::bfloat16), out_ends, out_starts};
    }

    // 4. Tail MoE + mlp_sconv over [mlp_starts[i], S_i) (suffix of attn rows).
    auto gather_from_sub = [&](const Array& arr, const std::vector<int>& base_ends,
                               const std::vector<int>& base_starts,
                               const std::vector<int>& target_starts) -> Array {
        std::vector<Array> parts;
        parts.reserve(lanes.size());
        for (size_t i = 0; i < lanes.size(); ++i) {
            const int s_len = ends[i + 1] - ends[i];
            const int n_target = s_len - target_starts[i];
            if (n_target <= 0) continue;
            const int rel = target_starts[i] - base_starts[i];
            const int a = base_ends[i] + rel;
            const int b = base_ends[i + 1];
            parts.push_back(mx::slice(arr, {a, 0}, {b, arr.shape(1)}));
        }
        return parts.size() == 1 ? parts[0] : mx::concatenate(parts, 0);
    };

    Array tmp_partial_mlp = gather_from_sub(tmp_partial_attn, attn_ends, attn_starts, mlp_starts);
    std::vector<Array> mlp_blocks_tail;
    mlp_blocks_tail.reserve(blocks.size() + (block_boundary ? 1u : 0u));
    for (const auto& b : blocks) {
        mlp_blocks_tail.push_back(gather_rows(b, mlp_starts));
    }
    if (block_boundary) {
        mlp_blocks_tail.push_back(gather_rows(partial, mlp_starts));
    }
    Array h_mlp_tail = block_attn_res_rms_norm_bf16(
        mlp_blocks_tail, tmp_partial_mlp,
        model.attn_res_mlp_queries[static_cast<size_t>(phys_layer)],
        lw.mlp_norm, cfg.rms_norm_eps);
    Array moe_raw_tail = inkling2_moe_forward(h_mlp_tail, lw.moe, cfg, exact_lanes);

    const Array mlp_ends_arr(mlp_ends.data(), {static_cast<int>(mlp_ends.size())}, mx::int32);
    Array next_partial_mlp = convolution(&SconvLayerState::mlp_conv, [&](const auto& states) {
        return static_sconv_batch_add_residual(
            moe_raw_tail, states, mlp_ends_arr, lw.mlp_sconv, tmp_partial_mlp);
    });
    for (const auto& lane : lanes) lane.session->sconv_state(cid).collect_roots(pending_roots);

    if (out_ends.back() == 0) {
        return {mx::zeros({0, d}, mx::bfloat16), out_ends, out_starts};
    }

    // 5. Final BlockAttnRes + norm over [out_starts[i], S_i) (suffix of mlp rows).
    Array next_partial_out = gather_from_sub(next_partial_mlp, mlp_ends, mlp_starts, out_starts);
    std::vector<Array> out_blocks_tail;
    out_blocks_tail.reserve(blocks.size() + (block_boundary ? 1u : 0u));
    for (const auto& b : blocks) {
        out_blocks_tail.push_back(gather_rows(b, out_starts));
    }
    if (block_boundary) {
        out_blocks_tail.push_back(gather_rows(partial, out_starts));
    }
    Array h_out_tail = block_attn_res_rms_norm_bf16(
        out_blocks_tail, next_partial_out,
        model.attn_res_output_query, model.norm, cfg.rms_norm_eps);
    return {h_out_tail, out_ends, out_starts};
}

// Execute the full 48-visit looped transformer trunk for one or more ragged lanes.
inline TrunkResult run_trunk_cohort(const Inkling2Model& model,
                                    std::span<const PrefillLane> lanes,
                                    bool exact_lanes,
                                    bool full_logits,
                                    bool update_positions_and_mtp,
                                    bool capture_sconv_inputs = false,
                                    bool single_stream_decode = false,
                                    const std::optional<Array>& pre_embedded = std::nullopt,
                                    bool nax_sdpa = false,
                                    bool verify_readout_only = false) {
    const auto& cfg = model.config;
    std::vector<int32_t> flat_tokens;
    std::vector<int> ends;
    ends.reserve(lanes.size() + 1);
    ends.push_back(0);
    for (const auto& lane : lanes) {
        flat_tokens.insert(flat_tokens.end(), lane.tokens.begin(), lane.tokens.end());
        ends.push_back(static_cast<int>(flat_tokens.size()));
    }
    const int total_rows = ends.back();
    if (total_rows <= 0) {
        throw std::invalid_argument("Inkling2 forward requires at least one token");
    }

    const Array lane_ends(ends.data(), {static_cast<int>(ends.size())}, mx::int32);
    std::optional<Array> global_tau;
    bool has_global_layer = false;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (cfg.is_global_physical_layer(l)) {
            has_global_layer = true;
            break;
        }
    }
    if (has_global_layer) {
        std::vector<float> scales;
        for (const auto& lane : lanes) {
            append_log_scaling_tau(scales, lane.session->position(), static_cast<int>(lane.tokens.size()),
                                   cfg.log_scaling_n_floor, cfg.log_scaling_alpha);
        }
        // MLX binds arrays below eight elements as constants, which needs its own pipeline. The
        // kernels read one entry per row, so spare entries keep one pipeline for every row count.
        scales.resize(std::max<size_t>(scales.size(), 8), 1.0f);
        global_tau = Array(scales.data(), {static_cast<int>(scales.size()), 1, 1}, mx::float32);
    }
    Array partial = pre_embedded
        ? mx::astype(*pre_embedded, mx::float32)
        : mx::astype(embed_tokens_norm_impl(model, flat_tokens), mx::float32);
    std::vector<Array> blocks;
    const bool capture_targets = model.mtp && std::any_of(lanes.begin(), lanes.end(), [](const auto& lane) {
        return !lane.session->dspark_disabled();
    });
    const bool prune_mtp = capture_targets && update_positions_and_mtp && !full_logits &&
                           mtp_prune_enabled();
    std::vector<int> mtp_rem(lanes.size(), 0);
    for (size_t i = 0; i < lanes.size(); ++i) {
        const int s_len = ends[i + 1] - ends[i];
        const int end_pos = lanes[i].session->position() + s_len;
        int rem_i = std::max(0, lanes[i].remaining_after);
        // Never prune MTP state across shared prefix snapshot boundaries (2048, 4096) where
        // ContextStore may export a reusable anchor mid-prefill.
        for (const int anchor : {2048, 4096}) {
            if (end_pos <= anchor && end_pos + rem_i > anchor) {
                rem_i = anchor - end_pos;
                break;
            }
        }
        mtp_rem[i] = rem_i;
    }
    std::vector<std::array<int, 3>> mtp_skip(lanes.size(), {0, 0, 0});
    std::vector<std::array<int, 3>> mtp_keep(lanes.size(), {0, 0, 0});
    std::vector<int> lane_max_keep(lanes.size(), 0);
    std::vector<int> mtp_capture_starts(lanes.size(), 0);
    std::vector<int> capture_ends(lanes.size() + 1, 0);
    bool any_mtp_keep = false;
    bool any_mtp_pruned = false;
    bool any_capture_pruned = false;
    if (capture_targets) {
        for (size_t i = 0; i < lanes.size(); ++i) {
            const int s_len = ends[i + 1] - ends[i];
            if (lanes[i].session->dspark_disabled()) {
                mtp_capture_starts[i] = s_len;
                capture_ends[i + 1] = capture_ends[i];
                if (prune_mtp) {
                    any_mtp_pruned = true;
                    if (s_len > 0) any_capture_pruned = true;
                }
                continue;
            }
            const int rem_i = mtp_rem[i];
            int max_keep = 0;
            for (int ml = 0; ml < cfg.mtp_num_layers; ++ml) {
                const int cap_l = cfg.mtp_window_size(ml) + cfg.swa_ring_slack;
                int skip = prune_mtp ? std::clamp(s_len + rem_i - cap_l, 0, s_len) : 0;
                int keep = s_len - skip;
                // Keep large-chunk partial tails >= 1088 (17 * 64, 64-aligned and >= 1040)
                // so mx::matmul avoids small-M split-K and align_M=false boundary tiles (0-ULP).
                if (prune_mtp && s_len > 32 && keep > 0 && keep < 1088) {
                    keep = std::min(s_len, 1088);
                    skip = s_len - keep;
                }
                mtp_skip[i][static_cast<size_t>(ml)] = skip;
                mtp_keep[i][static_cast<size_t>(ml)] = keep;
                max_keep = std::max(max_keep, keep);
                if (skip > 0) any_mtp_pruned = true;
            }
            lane_max_keep[i] = max_keep;
            mtp_capture_starts[i] = s_len - max_keep;
            capture_ends[i + 1] = capture_ends[i] + max_keep;
            if (max_keep > 0) any_mtp_keep = true;
            if (mtp_capture_starts[i] > 0) any_capture_pruned = true;
        }
    }
    const bool need_capture_targets = capture_targets && (!prune_mtp || any_mtp_keep);
    const std::vector<int>* capture_starts_ptr =
        (need_capture_targets && any_capture_pruned) ? &mtp_capture_starts : nullptr;
    std::vector<Array> captured_targets(need_capture_targets ? 4 : 0, Array(0.0f));
    const ExternalTapSpec* external_tap_spec = nullptr;
    for (const auto& lane : lanes) {
        if (const auto& spec = lane.session->external_taps()) {
            if (!external_tap_spec) {
                external_tap_spec = &*spec;
            } else if (!(*external_tap_spec == *spec)) {
                throw std::invalid_argument("Inkling2 cohort lanes have mismatched external tap specs");
            }
        }
    }
    std::vector<Array> captured_external(
        external_tap_spec ? external_tap_spec->layer_ids.size() : 0, Array(0.0f));
    std::vector<Array> pending_roots;
    bool flushed_mid_trunk = false;
    std::vector<std::optional<VerifySconvInputs>> verify_sconv_inputs(
        capture_sconv_inputs ? cfg.num_visits() : 0);

    int visit_idx = 0;

    // 1. Prelude: physical L0 .. core_start - 1 (pass_idx = 0).
    for (int l = 0; l < cfg.core_start; ++l) {
        run_logical_visit(model, lanes, ends, lane_ends, global_tau, visit_idx++, l, 0, std::nullopt,
                          blocks, partial, captured_targets, external_tap_spec, captured_external,
                          exact_lanes, pending_roots, verify_sconv_inputs, single_stream_decode, nax_sdpa,
                          capture_starts_ptr, &flushed_mid_trunk);
    }

    // Save prelude snapshot for loop passes 1..num_passes-1.
    const Array prelude_partial = partial;
    const std::vector<Array> prelude_blocks = blocks;

    // 2. Core Pass 0: physical core_start .. core_end - 1 (pass_idx = 0, no messages).
    for (int l = cfg.core_start; l < cfg.core_end; ++l) {
        run_logical_visit(model, lanes, ends, lane_ends, global_tau, visit_idx++, l, 0, std::nullopt,
                          blocks, partial, captured_targets, external_tap_spec, captured_external,
                          exact_lanes, pending_roots, verify_sconv_inputs, single_stream_decode, nax_sdpa,
                          capture_starts_ptr, &flushed_mid_trunk);
    }

    // 3. Core Passes 1 .. num_passes - 1.
    const int d = cfg.hidden_size;
    const std::vector<Array> cross_pass_q_loops =
        cfg.num_passes > 1 ? get_cross_pass_q_loops(model) : std::vector<Array>{};
    for (int p = 1; p < cfg.num_passes; ++p) {
        // Message bank skips prelude_blocks and the 1st block appended at core_start (prelude_partial).
        std::vector<Array> bank;
        const size_t bank_start = prelude_blocks.size() + 1;
        for (size_t bi = bank_start; bi < blocks.size(); ++bi) {
            bank.push_back(blocks[bi]);
        }
        bank.push_back(partial);

        partial = prelude_partial;
        blocks = prelude_blocks;

        for (int offset = 0; offset < cfg.core_len(); ++offset) {
            const int l = cfg.core_start + offset;
            const Array& q_loop = cross_pass_q_loops[static_cast<size_t>(offset)];
            auto msg_parts = block_attn_res_split(bank, std::nullopt, q_loop, cfg.rms_norm_eps);
            const bool msg_contiguous = fused_mixing_enabled() &&
                                        mx::default_device() == mx::Device::gpu &&
                                        (d % 128) == 0 && bank.size() <= 6;
            CrossPassMessages cpm{
                std::move(msg_parts[0]),
                std::move(msg_parts[1]),
                std::move(msg_parts[2]),
                std::move(msg_parts[3]),
                msg_contiguous,
            };
            run_logical_visit(model, lanes, ends, lane_ends, global_tau, visit_idx++, l, p, cpm,
                              blocks, partial, captured_targets, external_tap_spec, captured_external,
                              exact_lanes, pending_roots, verify_sconv_inputs, single_stream_decode, nax_sdpa,
                              capture_starts_ptr, &flushed_mid_trunk);
        }
    }

    // 4. Coda: physical core_end .. num_hidden_layers - 1 (pass_idx = 0).
    Array h_out(0.0f);
    std::optional<PrunedFinalResult> pruned_final;
    if (cfg.core_end < cfg.num_hidden_layers) {
        const int last_layer = cfg.num_hidden_layers - 1;
        for (int l = cfg.core_end; l < last_layer; ++l) {
            run_logical_visit(model, lanes, ends, lane_ends, global_tau, visit_idx++, l, 0, std::nullopt,
                              blocks, partial, captured_targets, external_tap_spec, captured_external,
                              exact_lanes, pending_roots, verify_sconv_inputs, single_stream_decode, nax_sdpa,
                              capture_starts_ptr, &flushed_mid_trunk);
        }

        // Check Visit 47 (final global visit) double-FIR-4 light-cone pruning.
        const bool visit_captured_by_mtp = need_capture_targets && (
            visit_idx == cfg.mtp_target_layer_ids[0] ||
            visit_idx == cfg.mtp_target_layer_ids[1] ||
            visit_idx == cfg.mtp_target_layer_ids[2]);
        const bool visit_captured_by_ext = external_tap_spec &&
            std::find(external_tap_spec->layer_ids.begin(),
                      external_tap_spec->layer_ids.end(), visit_idx) != external_tap_spec->layer_ids.end();
        const bool can_prune = cfg.is_global_physical_layer(last_layer) && !blocks.empty() &&
                               !full_logits && !capture_sconv_inputs && update_positions_and_mtp &&
                               !visit_captured_by_mtp && !visit_captured_by_ext && prune_last_visit_enabled();
        int r_out = 1;
        if (model.mtp) {
            r_out = std::max(cfg.mtp_window_size(1), cfg.sliding_window_size) + cfg.swa_ring_slack;
        }
        if (external_tap_spec && external_tap_spec->window_size > 0) {
            r_out = std::max(r_out, external_tap_spec->window_size);
        }
        const int r_mlp_need = r_out + 3;
        const int r_attn_need = r_out + 6;
        std::vector<int> attn_starts(lanes.size(), 0);
        std::vector<int> mlp_starts(lanes.size(), 0);
        std::vector<int> out_starts(lanes.size(), 0);
        bool any_pruned = false;
        if (can_prune) {
            for (size_t i = 0; i < lanes.size(); ++i) {
                const int s_len = ends[i + 1] - ends[i];
                const int rem = mtp_rem[i];
                attn_starts[i] = std::clamp(s_len + rem - r_attn_need, 0, s_len);
                mlp_starts[i] = std::clamp(s_len + rem - r_mlp_need, 0, s_len);
                out_starts[i] = std::clamp(s_len + rem - r_out, 0, s_len);
                if (attn_starts[i] > 0) any_pruned = true;
            }
        }

        const auto store_final_external = [&](const Array& full_h_out) {
            if (!external_tap_spec) return;
            for (size_t slot = 0; slot < external_tap_spec->layer_ids.size(); ++slot) {
                if (external_tap_spec->layer_ids[slot] == cfg.num_visits()) {
                    captured_external[slot] = full_h_out;
                }
            }
        };

        const auto capture_final_mtp = [&](const Array& src_h, bool from_pruned_tail) {
            if (!need_capture_targets) return;
            if (!from_pruned_tail) {
                if (capture_starts_ptr == nullptr) {
                    captured_targets[3] = src_h;
                    return;
                }
                std::vector<std::pair<int, int>> spans;
                spans.reserve(lanes.size());
                for (size_t i = 0; i < lanes.size(); ++i) {
                    const int a = ends[i] + mtp_capture_starts[i];
                    const int b = ends[i + 1];
                    if (a < b) spans.emplace_back(a, b - a);
                }
                captured_targets[3] = mtp_cast_bf16_spans_metal(src_h, spans);
                return;
            }
            // Slice surviving tail rows directly from pruned_final->h_out_tail without zero padding
            // whenever MTP tail-window pruning guarantees out_starts[i] <= mtp_capture_starts[i].
            std::vector<Array> parts;
            parts.reserve(lanes.size() * 2);
            for (size_t i = 0; i < lanes.size(); ++i) {
                const int s_len = ends[i + 1] - ends[i];
                const int cap_start = capture_starts_ptr ? mtp_capture_starts[i] : 0;
                if (cap_start >= s_len) continue;
                const int out_start = pruned_final->out_starts[i];
                const int o0 = pruned_final->out_ends[i];
                const int o1 = pruned_final->out_ends[i + 1];
                if (out_start > cap_start) {
                    parts.push_back(mx::zeros({out_start - cap_start, d}, mx::bfloat16));
                }
                const int tail_off = std::max(0, cap_start - out_start);
                if (o0 + tail_off < o1) {
                    parts.push_back(mx::slice(src_h, {o0 + tail_off, 0}, {o1, d}));
                }
            }
            captured_targets[3] = parts.size() == 1 ? parts[0] : mx::concatenate(parts, 0);
        };

        if (any_pruned) {
            pruned_final = run_pruned_last_visit(
                model, lanes, ends, lane_ends, global_tau, last_layer,
                attn_starts, mlp_starts, out_starts, blocks, partial, exact_lanes, pending_roots);
            h_out = pruned_final->h_out_tail;
            const bool need_final_ext = external_tap_spec &&
                std::find(external_tap_spec->layer_ids.begin(),
                          external_tap_spec->layer_ids.end(), cfg.num_visits()) != external_tap_spec->layer_ids.end();
            capture_final_mtp(pruned_final->h_out_tail, true);
            if (need_final_ext) {
                std::vector<Array> full_parts;
                full_parts.reserve(lanes.size() * 2);
                for (size_t i = 0; i < lanes.size(); ++i) {
                    const int o0 = pruned_final->out_ends[i];
                    const int o1 = pruned_final->out_ends[i + 1];
                    if (pruned_final->out_starts[i] > 0) {
                        full_parts.push_back(mx::zeros({pruned_final->out_starts[i], d}, mx::bfloat16));
                    }
                    if (o1 > o0) {
                        full_parts.push_back(mx::slice(pruned_final->h_out_tail, {o0, 0}, {o1, d}));
                    }
                }
                Array full_h = full_parts.size() == 1 ? full_parts[0] : mx::concatenate(full_parts, 0);
                store_final_external(full_h);
            }
        } else {
            run_logical_visit(model, lanes, ends, lane_ends, global_tau, visit_idx++, last_layer, 0, std::nullopt,
                              blocks, partial, captured_targets, external_tap_spec, captured_external,
                              exact_lanes, pending_roots, verify_sconv_inputs, single_stream_decode, nax_sdpa,
                              capture_starts_ptr, &flushed_mid_trunk);
            // 5. Final BlockAttnRes + norm + target slot 3 capture (visit == num_visits).
            h_out = block_attn_res_rms_norm_bf16(
                blocks, partial, model.attn_res_output_query, model.norm, cfg.rms_norm_eps);
            capture_final_mtp(h_out, false);
            store_final_external(h_out);
        }
    } else {
        // 5. Final BlockAttnRes + norm + target slot 3 capture (visit == num_visits).
        h_out = block_attn_res_rms_norm_bf16(
            blocks, partial, model.attn_res_output_query, model.norm, cfg.rms_norm_eps);
        if (need_capture_targets) {
            if (capture_starts_ptr == nullptr) {
                captured_targets[3] = h_out;
            } else {
                std::vector<std::pair<int, int>> spans;
                spans.reserve(lanes.size());
                for (size_t i = 0; i < lanes.size(); ++i) {
                    const int a = ends[i] + mtp_capture_starts[i];
                    const int b = ends[i + 1];
                    if (a < b) spans.emplace_back(a, b - a);
                }
                captured_targets[3] = mtp_cast_bf16_spans_metal(h_out, spans);
            }
        }
        if (external_tap_spec) {
            for (size_t slot = 0; slot < external_tap_spec->layer_ids.size(); ++slot) {
                if (external_tap_spec->layer_ids[slot] == cfg.num_visits()) {
                    captured_external[slot] = h_out;
                }
            }
        }
    }

    // 6. Readout logits (last token per lane unless full_logits is requested).
    // Skip the vocabulary projection on intermediate prefill chunks (remaining_after > 0).
    Array logits(0.0f);
    if (full_logits) {
        logits = compute_softcapped_logits(h_out, model, exact_lanes);
    } else {
        std::vector<size_t> emit_lanes;
        emit_lanes.reserve(lanes.size());
        for (size_t i = 0; i < lanes.size(); ++i) {
            if (lanes[i].want_readout && lanes[i].remaining_after <= 0) emit_lanes.push_back(i);
        }
        if (emit_lanes.empty()) {
            logits = mx::zeros({0, cfg.unpadded_vocab_size}, mx::float32);
        } else {
            const auto last_row_for = [&](size_t i) {
                if (pruned_final.has_value()) {
                    const int o1 = pruned_final->out_ends[i + 1];
                    return mx::slice(pruned_final->h_out_tail, {o1 - 1, 0}, {o1, d});
                }
                return mx::slice(h_out, {ends[i + 1] - 1, 0}, {ends[i + 1], d});
            };
            Array h_readout(0.0f);
            if (emit_lanes.size() == 1) {
                h_readout = last_row_for(emit_lanes[0]);
            } else {
                std::vector<Array> last_rows;
                last_rows.reserve(emit_lanes.size());
                for (size_t i : emit_lanes) last_rows.push_back(last_row_for(i));
                h_readout = mx::concatenate(last_rows, 0);
            }
            Array emitted_logits = compute_softcapped_logits(h_readout, model, exact_lanes);
            if (emit_lanes.size() == lanes.size()) {
                logits = emitted_logits;
            } else {
                std::vector<Array> rows;
                rows.reserve(lanes.size());
                size_t emit_pos = 0;
                Array zero_row = mx::zeros({1, cfg.unpadded_vocab_size}, mx::float32);
                for (size_t i = 0; i < lanes.size(); ++i) {
                    if (emit_pos < emit_lanes.size() && emit_lanes[emit_pos] == i) {
                        rows.push_back(mx::slice(emitted_logits,
                                                 {static_cast<int>(emit_pos), 0},
                                                 {static_cast<int>(emit_pos + 1), cfg.unpadded_vocab_size}));
                        ++emit_pos;
                    } else {
                        rows.push_back(zero_row);
                    }
                }
                logits = mx::concatenate(rows, 0);
            }
        }
    }

    // 7. Update session positions, last target hidden states, and optional MTP context KV.
    if (update_positions_and_mtp) {
        const bool can_batch_mtp =
            need_capture_targets && !any_mtp_pruned &&
            ((exact_lanes && capture_ends.back() <= 32) || capture_ends.back() <= 8);
        if (can_batch_mtp) {
            for (int t = 0; t < 4; ++t) {
                if (captured_targets[static_cast<size_t>(t)].ndim() != 2) {
                    throw std::logic_error("missing captured target hidden state for MTP");
                }
            }
            std::vector<Inkling2Session*> mtp_sessions;
            std::vector<int> mtp_offsets;
            mtp_sessions.reserve(lanes.size());
            mtp_offsets.reserve(lanes.size() + 1);
            mtp_offsets.push_back(0);
            bool all_active = true;
            for (size_t i = 0; i < lanes.size(); ++i) {
                if (lanes[i].session->dspark_disabled()) {
                    all_active = false;
                } else {
                    mtp_sessions.push_back(lanes[i].session);
                    mtp_offsets.push_back(mtp_offsets.back() + (ends[i + 1] - ends[i]));
                }
            }
            if (all_active) {
                inject_mtp_context_kv_batch(model, mtp_sessions, captured_targets, mtp_offsets, exact_lanes);
            } else {
                std::vector<Array> active_targets(4, Array(0.0f));
                for (int t = 0; t < 4; ++t) {
                    std::vector<Array> parts;
                    parts.reserve(mtp_sessions.size());
                    for (size_t i = 0; i < lanes.size(); ++i) {
                        if (!lanes[i].session->dspark_disabled()) {
                            parts.push_back(mx::slice(captured_targets[static_cast<size_t>(t)],
                                                      {ends[i], 0}, {ends[i + 1], d}));
                        }
                    }
                    active_targets[static_cast<size_t>(t)] =
                        parts.size() == 1 ? parts[0] : mx::concatenate(parts, 0);
                }
                inject_mtp_context_kv_batch(model, mtp_sessions, active_targets, mtp_offsets, exact_lanes);
            }
            for (size_t i = 0; i < lanes.size(); ++i) {
                auto& sess = *lanes[i].session;
                if (sess.dspark_disabled()) continue;
                const int start_pos = sess.position();
                const int s1 = ends[i + 1];
                for (int ml = 0; ml < cfg.mtp_num_layers; ++ml) {
                    sess.mtp_kv(ml).retain_roots(start_pos, pending_roots);
                }
                if (!prune_mtp || mtp_rem[i] <= 0) {
                    std::vector<Array> lane_last_targets;
                    lane_last_targets.reserve(4);
                    for (int t = 0; t < 4; ++t) {
                        lane_last_targets.push_back(
                            mx::slice(captured_targets[static_cast<size_t>(t)], {s1 - 1, 0}, {s1, d}));
                    }
                    sess.set_last_target_hiddens(std::move(lane_last_targets));
                } else {
                    sess.set_last_target_hiddens({});
                }
            }
        } else if (capture_targets) {
            std::array<std::vector<MtpCohortLayerSpan>, 3> cohort_layer_spans;
            bool use_cohort_batch = false;
            if (lanes.size() >= 2 && need_capture_targets &&
                cohort_mtp_spans_enabled() && mtp_fuse_enabled() &&
                mx::default_device() == mx::Device::gpu) {
                for (size_t i = 0; i < lanes.size(); ++i) {
                    auto& sess = *lanes[i].session;
                    if (sess.dspark_disabled() || lane_max_keep[i] <= 0) continue;
                    const int c1 = capture_starts_ptr ? capture_ends[i + 1] : ends[i + 1];
                    for (int ml = 0; ml < cfg.mtp_num_layers; ++ml) {
                        const int keep_l = mtp_keep[i][static_cast<size_t>(ml)];
                        if (keep_l > 0) {
                            cohort_layer_spans[static_cast<size_t>(ml)].push_back(
                                MtpCohortLayerSpan{&sess, c1 - keep_l, keep_l});
                        }
                    }
                }
                for (int ml = 0; ml < cfg.mtp_num_layers; ++ml) {
                    const auto& active = cohort_layer_spans[static_cast<size_t>(ml)];
                    if (active.size() < 2) continue;
                    bool all_aligned = true;
                    for (const auto& sp : active) {
                        if (sp.len < 1088 || (sp.len % 64) != 0) {
                            all_aligned = false;
                            break;
                        }
                    }
                    if (all_aligned) {
                        use_cohort_batch = true;
                        break;
                    }
                }
            }

            if (use_cohort_batch) {
                for (int t = 0; t < 4; ++t) {
                    if (captured_targets[static_cast<size_t>(t)].ndim() != 2) {
                        throw std::logic_error("missing captured target hidden state for MTP");
                    }
                }
                for (size_t i = 0; i < lanes.size(); ++i) {
                    auto& sess = *lanes[i].session;
                    if (sess.dspark_disabled()) continue;
                    const int s_len = ends[i + 1] - ends[i];
                    if (lane_max_keep[i] == 0) {
                        for (int ml = 0; ml < cfg.mtp_num_layers; ++ml) {
                            sess.mtp_kv(ml).advance_overwritten(s_len);
                        }
                        ++mtp_prefill_pruned_chunks;
                        continue;
                    }
                    bool any_layer_skipped = false;
                    for (int ml = 0; ml < cfg.mtp_num_layers; ++ml) {
                        const int skip_l = mtp_skip[i][static_cast<size_t>(ml)];
                        if (skip_l > 0) {
                            any_layer_skipped = true;
                            sess.mtp_kv(ml).advance_overwritten(skip_l);
                        }
                    }
                    if (any_layer_skipped) {
                        ++mtp_prefill_pruned_chunks;
                    }
                }
                inject_mtp_context_kv_cohort(model, captured_targets, cohort_layer_spans, exact_lanes);
                for (size_t i = 0; i < lanes.size(); ++i) {
                    auto& sess = *lanes[i].session;
                    if (sess.dspark_disabled()) continue;
                    const int start_pos = sess.position();
                    for (int ml = 0; ml < cfg.mtp_num_layers; ++ml) {
                        sess.mtp_kv(ml).retain_roots(start_pos, pending_roots);
                    }
                    if (lane_max_keep[i] > 0 && (!prune_mtp || mtp_rem[i] <= 0)) {
                        const int c1 = capture_starts_ptr ? capture_ends[i + 1] : ends[i + 1];
                        std::vector<Array> lane_last_targets;
                        lane_last_targets.reserve(4);
                        for (int t = 0; t < 4; ++t) {
                            lane_last_targets.push_back(
                                mx::slice(captured_targets[static_cast<size_t>(t)], {c1 - 1, 0}, {c1, d}));
                        }
                        sess.set_last_target_hiddens(std::move(lane_last_targets));
                    } else {
                        sess.set_last_target_hiddens({});
                    }
                }
            } else {
            for (size_t i = 0; i < lanes.size(); ++i) {
                auto& sess = *lanes[i].session;
                if (sess.dspark_disabled()) continue;
                const int start_pos = sess.position();
                const int s_len = ends[i + 1] - ends[i];
                const int max_keep = lane_max_keep[i];

                if (max_keep == 0) {
                    for (int ml = 0; ml < cfg.mtp_num_layers; ++ml) {
                        sess.mtp_kv(ml).advance_overwritten(s_len);
                        sess.mtp_kv(ml).retain_roots(start_pos, pending_roots);
                    }
                    sess.set_last_target_hiddens({});
                    ++mtp_prefill_pruned_chunks;
                    continue;
                }

                const int c0 = capture_starts_ptr ? capture_ends[i] : ends[i];
                const int c1 = capture_starts_ptr ? capture_ends[i + 1] : ends[i + 1];
                const int total_cap = capture_starts_ptr ? capture_ends.back() : ends.back();
                std::vector<Array> lane_targets;
                lane_targets.reserve(4);
                for (int t = 0; t < 4; ++t) {
                    if (captured_targets[static_cast<size_t>(t)].ndim() != 2) {
                        throw std::logic_error("missing captured target hidden state for MTP");
                    }
                    Array seg = (c0 == 0 && c1 == total_cap)
                        ? captured_targets[static_cast<size_t>(t)]
                        : mx::slice(captured_targets[static_cast<size_t>(t)], {c0, 0}, {c1, d});
                    lane_targets.push_back(std::move(seg));
                }

                bool any_layer_skipped = false;
                bool all_layers_same = true;
                for (int ml = 0; ml < cfg.mtp_num_layers; ++ml) {
                    if (mtp_skip[i][static_cast<size_t>(ml)] > 0) any_layer_skipped = true;
                    if (mtp_keep[i][static_cast<size_t>(ml)] != max_keep) all_layers_same = false;
                }
                if (any_layer_skipped) {
                    ++mtp_prefill_pruned_chunks;
                }

                if (all_layers_same) {
                    for (int ml = 0; ml < cfg.mtp_num_layers; ++ml) {
                        if (mtp_skip[i][static_cast<size_t>(ml)] > 0) {
                            sess.mtp_kv(ml).advance_overwritten(mtp_skip[i][static_cast<size_t>(ml)]);
                        }
                    }
                    inject_mtp_context_kv(model, sess, lane_targets, start_pos, exact_lanes);
                } else {
                    for (int ml = 0; ml < cfg.mtp_num_layers; ++ml) {
                        const int skip_l = mtp_skip[i][static_cast<size_t>(ml)];
                        const int keep_l = mtp_keep[i][static_cast<size_t>(ml)];
                        if (skip_l > 0) {
                            sess.mtp_kv(ml).advance_overwritten(skip_l);
                        }
                        if (keep_l <= 0) continue;
                        if (keep_l == max_keep) {
                            inject_mtp_context_kv_layer(model, sess, ml, lane_targets, exact_lanes);
                        } else {
                            const int off = max_keep - keep_l;
                            std::vector<Array> layer_targets;
                            layer_targets.reserve(4);
                            for (int t = 0; t < 4; ++t) {
                                layer_targets.push_back(
                                    mx::slice(lane_targets[static_cast<size_t>(t)], {off, 0}, {max_keep, d}));
                            }
                            inject_mtp_context_kv_layer(model, sess, ml, layer_targets, exact_lanes);
                        }
                    }
                }
                for (int ml = 0; ml < cfg.mtp_num_layers; ++ml) {
                    sess.mtp_kv(ml).retain_roots(start_pos, pending_roots);
                }
                if (!prune_mtp || mtp_rem[i] <= 0) {
                    std::vector<Array> lane_last_targets;
                    lane_last_targets.reserve(4);
                    for (int t = 0; t < 4; ++t) {
                        lane_last_targets.push_back(
                            mx::slice(lane_targets[static_cast<size_t>(t)], {max_keep - 1, 0}, {max_keep, d}));
                    }
                    sess.set_last_target_hiddens(std::move(lane_last_targets));
                } else {
                    sess.set_last_target_hiddens({});
                }
            }
            }
        }

        for (size_t i = 0; i < lanes.size(); ++i) {
            auto& sess = *lanes[i].session;
            const int start_pos = sess.position();
            const int s0 = ends[i];
            const int s1 = ends[i + 1];

            if (external_tap_spec && sess.has_external_taps()) {
                std::vector<Array> lane_ext;
                lane_ext.reserve(captured_external.size());
                for (size_t t = 0; t < captured_external.size(); ++t) {
                    if (captured_external[t].ndim() != 2) {
                        throw std::logic_error("missing captured external tap hidden state");
                    }
                    Array seg = (lanes.size() == 1)
                        ? captured_external[t]
                        : mx::slice(captured_external[t], {s0, 0}, {s1, d});
                    lane_ext.push_back(std::move(seg));
                }
                const int valid_tail_start = pruned_final.has_value() ? pruned_final->out_starts[i] : 0;
                if (flushed_mid_trunk) {
                    for (const auto& h : lane_ext) pending_roots.push_back(h);
                }
                sess.set_last_external_taps(std::move(lane_ext), valid_tail_start);
            }
            if (flushed_mid_trunk) {
                for (const auto& h : sess.last_target_hiddens()) {
                    pending_roots.push_back(h);
                }
            } else {
                sess.collect_state_roots(pending_roots);
            }
            sess.set_position(start_pos + (s1 - s0));
        }
    }

    Array verify_readout(0.0f);
    if (verify_readout_only && verify_pipe_enabled()) {
        verify_readout = vf::verify_readout(logits);
        pending_roots.push_back(verify_readout);
        mx::eval(pending_roots);
        logits = Array(0.0f);
    } else {
        pending_roots.push_back(logits);
        mx::eval(pending_roots);
    }
    return {h_out, logits, std::move(verify_readout), std::move(captured_targets),
            std::move(captured_external), std::move(verify_sconv_inputs)};
}

// Decode and verify take the NAX remote attention only under the candidate bit on a GPU
// that passed its self check. Every other operator stays on its exact kernel.
bool nax_decode_plan(vf::precision::Plan plan) {
    return (plan & vf::precision::c_verify_nax_sdpa) != 0 && nax_sdpa_available();
}

bool rot4_seal_plan(vf::precision::Plan plan) {
    return (plan & vf::precision::k_inkling2_rot4_kv) != 0 && rot4_kv_available();
}

// Count one NAX step by its total query rows when any global visit launched the NAX pass.
void record_nax_step(uint64_t launches_before, int rows) {
    if (attn_decode_detail::nax_remote_launches != launches_before) {
        ++nax_sdpa_calls[static_cast<size_t>(std::clamp(rows, 0, 32))];
    }
}

Array run_trunk_lanes(const Inkling2Model& model, std::span<const PrefillLane> lanes,
                         bool exact_lanes, bool full_logits, bool nax_sdpa = false) {
    constexpr size_t width = 4;
    if (lanes.size() <= width) {
        return run_trunk_cohort(model, lanes, exact_lanes, full_logits, true, false, false, std::nullopt,
                                nax_sdpa).logits;
    }
    std::vector<Array> outputs;
    std::vector<size_t> group_sizes;
    bool any_non_empty = false;
    for (size_t first = 0; first < lanes.size(); first += width) {
        const auto group = lanes.subspan(first, std::min(width, lanes.size() - first));
        Array out = run_trunk_cohort(model, group, exact_lanes, full_logits, true, false, false, std::nullopt,
                                     nax_sdpa).logits;
        if (out.shape(0) > 0) any_non_empty = true;
        outputs.push_back(std::move(out));
        group_sizes.push_back(group.size());
    }
    if (!any_non_empty) {
        return mx::zeros({0, model.config.unpadded_vocab_size}, mx::float32);
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
        if (outputs[i].shape(0) == 0) {
            outputs[i] = mx::zeros(
                {static_cast<int>(group_sizes[i]), model.config.unpadded_vocab_size}, mx::float32);
        }
    }
    return mx::concatenate(outputs, 0);
}

}  // namespace

void prewarm_decode(const Inkling2Model& model) {
    if (mx::default_device() != mx::Device::gpu) {
        return;
    }
    // Set VESPERFORGE_SKIP_DECODE_PREWARM=1 to skip Inkling 2 load-time decode prewarm.
    const char* skip_env = std::getenv("VESPERFORGE_SKIP_DECODE_PREWARM");
    if (skip_env && std::string_view(skip_env) == "1") {
        return;
    }
    struct RestoreCalls {
        uint64_t wide = dense_linear_wide_calls;
        uint64_t fuse4 = mtp_fuse4_rms_norm_calls;
        uint64_t dual_kv = mtp_dual_kv_proj_calls;
        uint64_t pruned = mtp_prefill_pruned_chunks;
        uint64_t cast_spans = mtp_cast_bf16_spans_calls;
        uint64_t fuse4_spans = mtp_fuse4_spans_calls;
        uint64_t cohort_batch = mtp_cohort_layer_batch_calls;
        uint64_t q_hits = cross_pass_q_cache_hits;
        uint64_t shortlist = markov_shortlist_calls;
        uint64_t rnn_fused = markov_rnn_fused_calls;
        uint64_t sconv_prep = sconv_qkv_r_prep_calls.load(std::memory_order_relaxed);
        uint64_t qkv_prep = qkv_r_prep_1p_calls.load(std::memory_order_relaxed);
        uint64_t swa_verify_batch = swa_verify_batch_dispatch_counter().load(std::memory_order_relaxed);
        uint64_t gate_vec = gate_attn_vec_calls;
        uint64_t gate_lanes = gate_attn_lanes_calls;
        uint64_t sconv_vec = sconv_vec_calls;
        uint64_t sconv_f32 = sconv_f32_calls;
        uint64_t multi_norm = block_attn_res_multi_rms_norm_calls;
        uint64_t message_mix = block_attn_res_mc_calls;
        uint64_t moe_wsum = inkling2_moe_wsum_decode_calls.load(std::memory_order_relaxed);
        uint64_t rot4_simt = rot4_decode_simt_calls;
        uint64_t rot4_nax = rot4_decode_nax_calls;
        uint64_t rot4_seal = rot4_seal_pages;
        uint64_t rot4_deq = rot4_prefill_dequant_pages;
        ~RestoreCalls() {
            dense_linear_wide_calls = wide;
            mtp_fuse4_rms_norm_calls = fuse4;
            mtp_dual_kv_proj_calls = dual_kv;
            mtp_prefill_pruned_chunks = pruned;
            mtp_cast_bf16_spans_calls = cast_spans;
            mtp_fuse4_spans_calls = fuse4_spans;
            mtp_cohort_layer_batch_calls = cohort_batch;
            cross_pass_q_cache_hits = q_hits;
            markov_shortlist_calls = shortlist;
            markov_rnn_fused_calls = rnn_fused;
            sconv_qkv_r_prep_calls.store(sconv_prep, std::memory_order_relaxed);
            qkv_r_prep_1p_calls.store(qkv_prep, std::memory_order_relaxed);
            swa_verify_batch_dispatch_counter().store(swa_verify_batch, std::memory_order_relaxed);
            gate_attn_vec_calls = gate_vec;
            gate_attn_lanes_calls = gate_lanes;
            sconv_vec_calls = sconv_vec;
            sconv_f32_calls = sconv_f32;
            block_attn_res_multi_rms_norm_calls = multi_norm;
            block_attn_res_mc_calls = message_mix;
            inkling2_moe_wsum_decode_calls.store(moe_wsum, std::memory_order_relaxed);
            rot4_decode_simt_calls = rot4_simt;
            rot4_decode_nax_calls = rot4_nax;
            rot4_seal_pages = rot4_seal;
            rot4_prefill_dequant_pages = rot4_deq;
        }
    } const restore;
    try {
        namespace detail = attn_decode_detail;
        const auto& cfg = model.config;
        const int heads = cfg.num_attention_heads, kv_heads = cfg.num_key_value_heads;
        const int hd = cfg.head_dim, dr = cfg.d_rel, gqa = cfg.gqa_ratio(), extent = cfg.rel_extent;
        std::vector<Array> roots;

        // Both projections specialize on the bank dimensions and format, independent of row count.
        bool nvfp4_warmed = false, mxfp8_warmed = false;
        for (const auto& layer : model.layers) {
            const auto& moe = layer.moe;
            constexpr int rows = 2;
            const int top_k = cfg.num_experts_per_tok;
            const bool nvfp4 = !nvfp4_warmed && inkling2_nvfp4_decode_union_eligible(moe, rows, top_k);
            const bool mxfp8 = !mxfp8_warmed && inkling2_mxfp8_decode_union_eligible(moe, rows, top_k);
            if (!nvfp4 && !mxfp8) continue;

            const Array x = mx::zeros({rows, cfg.hidden_size}, mx::bfloat16);
            const RouterOutput route{mx::zeros({rows, top_k}, mx::uint32),
                                     mx::ones({rows, top_k}, mx::float32)};
            const auto y2 = nvfp4 ? inkling2_nvfp4_decode_union(x, moe, cfg, route)
                                 : inkling2_mxfp8_decode_union(x, moe, cfg, route);
            const auto alpha = nvfp4 ? std::optional<Array>(moe.w2.alpha) : std::nullopt;
            roots.push_back(inkling2_moe_wsum_decode_metal(y2, route.weights, route.expert_ids, alpha));
            nvfp4_warmed |= nvfp4;
            mxfp8_warmed |= mxfp8;
            if (nvfp4_warmed && mxfp8_warmed) break;
        }

        // One pipeline serves 1 to 8 rows. Drafts take 9 to 16 rows, with a pipeline for each count.
        const Array weight = mx::zeros({8, cfg.hidden_size}, mx::bfloat16);
        for (int rows = 8; rows <= 16; ++rows) {
            const Array x = mx::zeros({rows, cfg.hidden_size}, mx::bfloat16);
            roots.push_back(dense_linear_exact_metal(x, weight, mx::bfloat16));
            roots.push_back(dense_linear_exact_metal(x, weight, mx::float32));
            if (model.mtp) {
                auto [dk, dv] = dense_linear_exact_dual_metal(x, weight, weight, mx::bfloat16);
                roots.push_back(std::move(dk));
                roots.push_back(std::move(dv));
            }
        }
        if (model.mtp) {
            const Array h = mx::zeros({1, cfg.hidden_size}, mx::bfloat16);
            const Array w = mx::zeros({cfg.hidden_size}, mx::bfloat16);
            const float alpha12[12] = {0.25f, 0.25f, 0.25f, 0.25f,
                                       0.25f, 0.25f, 0.25f, 0.25f,
                                       0.25f, 0.25f, 0.25f, 0.25f};
            roots.push_back(mtp_fuse4_rms_norm_metal(h, h, h, h, alpha12, w, cfg.rms_norm_eps));
            auto c3 = mtp_fuse4_rms_norm_3l_metal(h, h, h, h, alpha12, w, w, w, cfg.rms_norm_eps);
            roots.push_back(std::move(c3[0]));
            roots.push_back(std::move(c3[1]));
            roots.push_back(std::move(c3[2]));
            const std::array<std::pair<int, int>, 1> prewarm_span = {{{0, 1}}};
            roots.push_back(mtp_cast_bf16_spans_metal(mx::zeros({1, cfg.hidden_size}, mx::float32), prewarm_span));
            roots.push_back(mtp_cast_bf16_spans_metal(h, prewarm_span));
            roots.push_back(mtp_fuse4_rms_norm_spans_metal(
                h, h, h, h, prewarm_span, alpha12, w, cfg.rms_norm_eps));
            constexpr int vocab = 32;
            const int rank = cfg.mtp_markov_rank;
            roots.push_back(inkling2_markov_fused_argmax_metal(
                mx::zeros({1, vocab}, mx::float32), mx::zeros({vocab}, mx::float32),
                mx::zeros({1, rank}, mx::bfloat16), mx::zeros({vocab, rank}, mx::bfloat16)));
            const Array s_rnn = mx::zeros({1, rank}, mx::float32);
            const Array prev_tok = mx::zeros({1}, mx::int32);
            const Array w1_small = mx::zeros({vocab, rank}, mx::bfloat16);
            const Array rnn_pw = mx::zeros({3 * rank, 2 * rank + 2 * cfg.hidden_size}, mx::bfloat16);
            const Array rnn_b = mx::zeros({3 * rank}, mx::float32);
            const Array rnn_proj = inkling2_markov_rnn_pack_proj_metal(
                s_rnn, w1_small, prev_tok, h, 0, h, rnn_pw);
            auto [s_next, lat_out] = inkling2_markov_rnn_step_metal(rnn_proj, rnn_b, s_rnn);
            roots.push_back(std::move(s_next));
            roots.push_back(std::move(lat_out));
            if (rank == 256) {
                constexpr int sl_vocab = 512;
                const Array sl_base = mx::zeros({1, sl_vocab}, mx::float32);
                const Array sl_fb = mx::zeros({sl_vocab}, mx::float32);
                const Array sl_fw = mx::zeros({sl_vocab, 256}, mx::bfloat16);
                if (const auto sl = inkling2_markov_shortlist(sl_base, sl_fb, sl_fw, sl_vocab)) {
                    auto [sn, lo, cand] = inkling2_markov_rnn_step_shortlist_winner_metal(
                        rnn_proj, rnn_b, s_rnn, sl_fb, sl_fw, *sl, 0);
                    roots.push_back(std::move(sn));
                    roots.push_back(std::move(lo));
                    roots.push_back(inkling2_markov_fused_argmax_metal(
                        sl->base_logits, sl_fb, mx::zeros({1, 256}, mx::bfloat16), sl_fw, &*sl, 0, &cand));
                }
            }
            // MLX takes a dense loop for the gate slices of one lane and a strided loop for more lanes.
            const Array gate = mx::zeros({1, rank}, mx::float32);
            roots.push_back(mx::sigmoid(gate));
            roots.push_back(mx::tanh(gate));
        }

        // Prewarm fused K/V SConv + Q/K/V/R/sink prep pipelines for single-lane, multi-lane, and
        // Global (device-address-space tau/sink) decode paths.
        {
            const int q_dim = heads * hd;
            const int kv_dim = kv_heads * hd;
            const int r_dim = heads * dr;
            const int packed_width = 2 * q_dim + r_dim + heads + 2 * kv_dim;
            auto make_slices = [&](const Array& packed) {
                return std::tuple<ProjectionSlice, ProjectionSlice, ProjectionSlice,
                                  ProjectionSlice, ProjectionSlice>{
                    ProjectionSlice(packed, 0, q_dim),
                    ProjectionSlice(packed, 2 * q_dim + r_dim + heads, kv_dim),
                    ProjectionSlice(packed, 2 * q_dim + r_dim + heads + kv_dim, kv_dim),
                    ProjectionSlice(packed, q_dim, r_dim),
                    ProjectionSlice(packed, 2 * q_dim + r_dim, heads),
                };
            };
            const Array packed1 = mx::zeros({1, packed_width}, mx::bfloat16);
            const Array packed2 = mx::zeros({2, packed_width}, mx::bfloat16);
            const Array packed8 = mx::zeros({8, packed_width}, mx::bfloat16);
            const auto [pq1, pk1, pv1, pr1, ps1] = make_slices(packed1);
            const auto [pq2, pk2, pv2, pr2, ps2] = make_slices(packed2);
            const auto [pq8, pk8, pv8, pr8, ps8] = make_slices(packed8);
            const Array pqs = mx::zeros({heads, hd}, mx::bfloat16);
            const Array prs = mx::zeros({heads, dr}, mx::bfloat16);
            const Array pst = mx::zeros({3, kv_dim}, mx::bfloat16);
            const Array psw = mx::zeros({kv_dim, 1, 4}, mx::bfloat16);
            const Array pdw = mx::zeros({4, kv_dim}, mx::bfloat16);
            const Array pdyn1 = mx::zeros({1, kv_heads * 4}, mx::bfloat16);
            const Array pdyn8 = mx::zeros({8, kv_heads * 4}, mx::bfloat16);
            const Array ptau1 = mx::ones({1}, mx::float32);
            const Array ptau8 = mx::ones({8}, mx::float32);
            const int32_t e1_data[] = {0, 1};
            const int32_t e2_data[] = {0, 1, 2};
            const int32_t e8_data[] = {0, 4, 8};
            const Array e1(e1_data, {2}, mx::int32);
            const Array e2(e2_data, {3}, mx::int32);
            const Array e8(e8_data, {3}, mx::int32);
            const std::array<Array, 1> st1{pst};
            const std::array<Array, 2> st2{pst, pst};
            auto p1 = sconv_qkv_r_prep(
                pq1, pk1, pv1, pr1, ps1, st1, st1, e1, psw, psw,
                std::nullopt, std::nullopt, pqs, prs, std::nullopt, cfg);
            roots.push_back(std::move(p1.q));
            auto p2 = sconv_qkv_r_prep(
                pq2, pk2, pv2, pr2, ps2, st2, st2, e2, psw, psw,
                std::nullopt, std::nullopt, pqs, prs, std::nullopt, cfg);
            roots.push_back(std::move(p2.q));
            for (bool with_tau : {false, true}) {
                auto pd1 = sconv_qkv_r_prep(
                    pq1, pk1, pv1, pr1, ps1, st1, st1, e1, pdw, pdw,
                    pdyn1, pdyn1, pqs, prs,
                    with_tau ? std::optional<Array>(ptau1) : std::nullopt, cfg);
                roots.push_back(std::move(pd1.q));
                auto pd8 = sconv_qkv_r_prep(
                    pq8, pk8, pv8, pr8, ps8, st2, st2, e8, pdw, pdw,
                    pdyn8, pdyn8, pqs, prs,
                    with_tau ? std::optional<Array>(ptau8) : std::nullopt, cfg);
                roots.push_back(std::move(pd8.q));
            }
            // Prewarm 7-slot gate_attn_lanes_metal and OUT_F32 static_sconv_batch_f32
            // (scalar decode and vectorized prefill PSOs) with numel >= 8 device buffers.
            const Array ga0 = mx::zeros({2, 8}, mx::bfloat16);
            const Array ga1 = mx::zeros({2, 8}, mx::bfloat16);
            const Array gg4 = mx::zeros({4, 8}, mx::bfloat16);
            const std::array<Array, 2> ga_lanes{ga0, ga1};
            roots.push_back(gate_attn_lanes_metal(ga_lanes, ProjectionSlice(gg4)));

            StaticSconvWeights sw8;
            sw8.weight = mx::zeros({8, 1, 4}, mx::bfloat16);
            const Array st8 = mx::zeros({3, 8}, mx::bfloat16);
            const std::array<Array, 2> st8_pair{st8, st8};
            const Array sx2 = mx::zeros({2, 8}, mx::bfloat16);
            auto sf2 = static_sconv_batch_f32(ProjectionSlice(sx2), st8_pair, e2, sw8);
            roots.push_back(std::move(sf2.output));
            const Array sx64 = mx::zeros({64, 8}, mx::bfloat16);
            const int32_t e64_data[] = {0, 32, 64};
            const Array e64(e64_data, {3}, mx::int32);
            auto sf64 = static_sconv_batch_f32(ProjectionSlice(sx64), st8_pair, e64, sw8);
            roots.push_back(std::move(sf64.output));
        }

        // Global visits without messages mix one more block state for each residual block before them.
        {
            const int d = cfg.hidden_size;
            const Array state = mx::zeros({1, d}, mx::float32);
            const Array queries = mx::zeros({3, d}, mx::float32);
            const Array norm = mx::zeros({d}, mx::bfloat16);
            const std::array<Array, 3> norms{norm, norm, norm};
            std::set<int> counts;
            for (int l = 1; l < cfg.num_hidden_layers; ++l) {
                if (cfg.is_global_physical_layer(l)) counts.insert((l - 1) / cfg.n_layers_per_attn_res_block + 2);
            }
            for (const int m : counts) {
                if (m > 6) continue;
                const std::vector<Array> states(static_cast<size_t>(m), state);
                roots.push_back(block_attn_res_multi_rms_norm_bf16_metal(
                    states, queries, norms, cfg.rms_norm_eps)[0]);
            }

            // Later core passes mix three attention messages and one MLP message in every layer.
            std::set<std::array<int, 3>> joins;
            for (int l = cfg.core_start; cfg.num_passes > 1 && l < cfg.core_end; ++l) {
                if (l > 0) {
                    joins.insert({(l - 1) / cfg.n_layers_per_attn_res_block + 2,
                                  cfg.is_global_physical_layer(l) ? 3 : 1, 3});
                }
                joins.insert({l / cfg.n_layers_per_attn_res_block + 2, 1, 1});
            }
            const std::array<Array, 3> messages{state, state, state};
            for (const auto [m, nq, nm] : joins) {
                if (!block_attn_res_mc_supported(static_cast<size_t>(m), state.shape())) continue;
                const std::vector<Array> states(static_cast<size_t>(m), state);
                roots.push_back(block_attn_res_mc_rms_scale_concat_bf16_metal(
                    states, mx::zeros({nq, d}, mx::float32),
                    std::span<const Array>(messages).first(static_cast<size_t>(nm)), cfg.rms_norm_eps).inputs[0]);
            }
        }

        // One lane, several lanes, and one or more splits and pages each take their own attention
        // route, with or without the relative bias.
        const Array q = mx::zeros({1, heads, hd}, mx::bfloat16);
        const Array r = mx::zeros({1, heads, dr}, mx::bfloat16);
        const Array sink = mx::zeros({1, heads}, mx::bfloat16);
        const Array rel = mx::zeros({8, dr}, mx::bfloat16);
        const Array kv = mx::zeros({1, kv_heads, hd}, mx::bfloat16);
        PagedKvPool pool(kv_heads, hd, kDecodeSplitBlockK, kDecodeSplitBlockK);
        pool.append(kv, kv);
        const auto single = [&](bool ring, bool relative, bool finalize) {
            return detail::decode_split_pass1_metal(q, r, sink, rel, kv, kv, 0, 0, 0, 1, ring ? 1 : 0, ring ? 1 : 0,
                                                    extent, 1, hd, dr, gqa, ring, true, relative, true, finalize);
        };
        for (const bool ring : {true, false}) {
            roots.push_back(single(ring, true, true)[3]);
            const auto part = single(ring, true, false);
            roots.push_back(detail::decode_split_pass2_metal<false>(part[0], part[1], part[2], sink, 1, 1,
                                                                     heads, hd, true));
            roots.push_back(detail::decode_split_pass2_metal<true>(part[0], part[1], part[2], sink, 1, 1,
                                                                    heads, hd, true));
        }
        roots.push_back(single(false, false, false)[0]);
        const std::array<Array, 4> rings{kv, kv, kv, kv};
        // Keep row_meta (4*vq >= 8) and sink (vq*heads >= 8) in device address space to match production verify PSOs.
        const int vq = std::max(2, (8 + heads - 1) / heads);
        const Array qv = mx::zeros({vq, heads, hd}, mx::bfloat16);
        const Array rv = mx::zeros({vq, heads, dr}, mx::bfloat16);
        const Array sinkv = mx::zeros({vq, heads}, mx::bfloat16);
        std::vector<int32_t> verify_meta_data(static_cast<size_t>(vq) * 4, 0);
        for (int row = 0; row < vq; ++row) {
            verify_meta_data[static_cast<size_t>(row) * 4 + 3] = 1;
        }
        const Array verify_meta(verify_meta_data.data(), {vq * 4}, mx::int32);
        for (const bool finalize : {true, false}) {
            roots.push_back(detail::decode_swa_batch_pass1_metal(
                q, r, sink, rel, rings, rings, {}, {}, {1, 1, 1, 1}, 1, 1, 1, extent, 1, hd, dr, gqa, finalize)[0]);
            const int verify_splits = finalize ? 1 : 2;
            const auto verify_out = detail::decode_swa_verify_batch_pass1_metal(
                qv, rv, sinkv, rel, rings, rings, verify_meta, vq, 1, 1, extent, verify_splits,
                hd, dr, gqa, finalize);
            roots.push_back(verify_out[finalize ? 3 : 0]);
        }
        const PagedKvPool* pools[] = {&pool};
        const int length[] = {1};
        for (const bool relative : {true, false}) {
            const int start[] = {relative ? 0 : extent + 1};
            const auto paged = detail::paged_decode_split_pass1(q, r, rel, pool, 0, 1, 1, start[0], extent, 1,
                                                                hd, dr, gqa, relative);
            const auto batch = detail::global_batch_partials(q, r, rel, pools, start, length, extent, hd, dr);
            roots.push_back(detail::merge_bound_partials({paged, batch[0]}, sink, 1, heads, hd));
        }
        roots.push_back(vf::verify_readout(mx::zeros({2, cfg.unpadded_vocab_size}, mx::float32)));
        mx::eval(roots);

        // An append copies the whole page or ring when a snapshot or an unfinished step holds it.
        // MLX copies buffers below 65536 elements with another pipeline, so cap the rows of each
        // capacity that a session allocates at the first count that reaches 65536. `held` must
        // outlive the evaluation, or the update runs in place.
        const int limit = cfg.max_position_embeddings;
        const int cap = 65535 / (kv_heads * hd) + 1;
        const std::set<int> held_rows{
            std::min({cfg.kv_page_rows, limit, cap}), std::min(limit % cfg.kv_page_rows, cap),
            std::min(cfg.swa_ring_capacity(), cap), std::min(kMtpLongWindow + cfg.swa_ring_slack, cap)};
        for (const int rows : held_rows) {
            if (rows < 2) continue;
            const Array held = mx::zeros({rows, kv_heads, hd}, mx::bfloat16);
            mx::eval(mx::slice_update(held, kv, {0, 0, 0}, {1, kv_heads, hd}));
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "vesperforge: Inkling2 decode prewarm failed: %s\n", error.what());
    }
}

Array embed_tokens_norm(const Inkling2Model& model, std::span<const int32_t> tokens) {
    return embed_tokens_norm_impl(model, tokens);
}

Array compute_raw_logits(const Array& h_out, const Inkling2Model& model, bool exact_lanes) {
    return compute_raw_logits_impl(h_out, model, exact_lanes);
}

Array forward_prefill(const Inkling2Model& model,
                      Inkling2Session& session,
                      std::span<const int32_t> tokens,
                      vf::precision::Plan plan,
                      bool full_logits,
                      int remaining_after,
                      bool want_readout) {
    PrefillLane lane{&session, tokens, remaining_after, want_readout};
    return forward_prefill_cohort(model, std::span<const PrefillLane>(&lane, 1), plan, full_logits);
}

Array forward_prefill_multimodal(const Inkling2Model& model,
                                 Inkling2Session& session,
                                 std::span<const int32_t> tokens,
                                 const Array& embeddings,
                                 vf::precision::Plan plan,
                                 bool full_logits,
                                 int remaining_after,
                                 bool want_readout) {
    vf::precision::check(plan);
    if (plan != vf::precision::exact) {
        throw std::invalid_argument("Inkling2 multimodal prefill requires exact precision plan");
    }
    if (tokens.empty() || embeddings.ndim() != 2 ||
        embeddings.shape(0) != static_cast<int>(tokens.size()) ||
        embeddings.shape(1) != model.config.hidden_size) {
        throw std::invalid_argument("Inkling2 multimodal prefill embeddings shape mismatch");
    }
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    if (!g_prefill_remaining_hint.empty()) {
        if (g_prefill_remaining_hint.size() == 1 && remaining_after == 0) {
            remaining_after = std::max(0, g_prefill_remaining_hint[0]);
        }
        g_prefill_remaining_hint.clear();
    }
    const StepMark saved = session.capture_step_mark(/*retain_rings=*/true);
    try {
        session.disable_dspark();
        session.mark_multimodal();
        PrefillLane lane{&session, tokens, remaining_after, want_readout};
        return run_trunk_cohort(model, std::span<const PrefillLane>(&lane, 1),
                                /*exact_lanes=*/true, full_logits,
                                /*update_positions_and_mtp=*/true,
                                /*capture_sconv_inputs=*/false,
                                /*single_stream_decode=*/false,
                                embeddings).logits;
    } catch (...) {
        session.restore_step_mark(saved);
        throw;
    }
}

Array forward_prefill_cohort(const Inkling2Model& model,
                             std::span<const PrefillLane> lanes,
                             vf::precision::Plan plan,
                             bool full_logits) {
    vf::precision::check(plan);
    for (const auto& lane : lanes) {
        if (lane.session && lane.session->is_multimodal()) {
            throw std::invalid_argument("Inkling2 multimodal sessions cannot join text prefill cohorts");
        }
    }
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    std::vector<PrefillLane> patched;
    std::span<const PrefillLane> active_lanes = lanes;
    if (!g_prefill_remaining_hint.empty()) {
        if (g_prefill_remaining_hint.size() == lanes.size()) {
            patched.assign(lanes.begin(), lanes.end());
            for (size_t i = 0; i < patched.size(); ++i) {
                if (patched[i].remaining_after == 0) {
                    patched[i].remaining_after = std::max(0, g_prefill_remaining_hint[i]);
                }
            }
            active_lanes = patched;
        }
        g_prefill_remaining_hint.clear();
    }
    const bool exact_lanes = (plan & ~vf::precision::k_inkling2_rot4_kv) == vf::precision::exact;
    Array logits = run_trunk_lanes(model, active_lanes, exact_lanes, full_logits);
    if (rot4_seal_plan(plan)) {
        for (const auto& lane : active_lanes) {
            if (lane.session && !lane.session->is_multimodal() &&
                lane.want_readout && lane.remaining_after == 0) {
                lane.session->seal_eligible_remote_pages();
            }
        }
    }
    return logits;
}

Array forward_decode_batch(const Inkling2Model& model,
                           std::vector<Inkling2Session*>& sessions,
                           std::span<const int32_t> tokens,
                           vf::precision::Plan plan) {
    vf::precision::check(plan);
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    if (sessions.empty() || sessions.size() != tokens.size()) {
        throw std::invalid_argument("Inkling2 decode_batch requires matching non-empty sessions and tokens");
    }
    const bool seal = rot4_seal_plan(plan);
    if (seal) {
        for (auto* sess : sessions) {
            if (sess && !sess->is_multimodal()) {
                sess->seal_eligible_remote_pages();
            }
        }
    }
    std::vector<PrefillLane> lanes;
    lanes.reserve(sessions.size());
    for (size_t i = 0; i < sessions.size(); ++i) {
        lanes.push_back({sessions[i], tokens.subspan(i, 1)});
    }
    // Decode uses row-exact kernels for 0-ULP W=1 vs W=4 parity. The NAX candidate swaps only
    // the remote global attention.
    const bool nax = nax_decode_plan(plan);
    const ScopedRot4Nax rot4_nax_guard(plan != vf::precision::exact);
    const uint64_t launches = attn_decode_detail::nax_remote_launches;
    Array logits = lanes.size() == 1
        ? run_trunk_cohort(model, lanes, true, false, true,
                           /*capture_sconv_inputs=*/false, /*single_stream_decode=*/true, std::nullopt, nax).logits
        : run_trunk_lanes(model, lanes, true, false, nax);
    if (nax) record_nax_step(launches, static_cast<int>(lanes.size()));
    if (seal) {
        for (auto* sess : sessions) {
            if (sess && !sess->is_multimodal()) {
                sess->seal_eligible_remote_pages();
            }
        }
    }
    return logits;
}

MtpVerifyResult forward_mtp_verify(const Inkling2Model& model,
                                   Inkling2Session& session,
                                   std::span<const int32_t> tokens,
                                   vf::precision::Plan plan,
                                   std::span<const uint32_t> stop_ids) {
    vf::precision::check(plan);
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    const auto& cfg = model.config;
    const int seq_len = static_cast<int>(tokens.size());
    if (seq_len < 2 || seq_len > cfg.swa_ring_slack) {
        throw std::invalid_argument("Inkling2 mtp_verify supports 2..swa_ring_slack tokens");
    }
    const bool seal = rot4_seal_plan(plan);
    if (seal && !session.is_multimodal()) {
        session.seal_eligible_remote_pages();
    }

    // Save pre-verify state (O(1) KV lengths + zero-copy SConv handles).
    const StepMark saved = session.capture_step_mark();
    const int saved_pos = saved.position;

    const bool verify_pipe = verify_pipe_enabled();
    PrefillLane lane{&session, tokens};
    const auto run = [&](bool nax, bool allow_rot4_nax) {
        const ScopedRot4Nax rot4_nax_guard(allow_rot4_nax);
        const uint64_t launches = attn_decode_detail::nax_remote_launches;
        TrunkResult out = run_trunk_cohort(
            model, std::span<const PrefillLane>(&lane, 1), true, true, false, true, false, std::nullopt, nax,
            verify_pipe);
        if (nax) record_nax_step(launches, seq_len);
        return out;
    };
    const auto check = [&](const TrunkResult& result) {
        if (verify_pipe) {
            const uint32_t* words = result.verify_readout.data<uint32_t>();
            bool all_finite = true;
            for (int r = 0; r < seq_len; ++r) {
                if (words[2 * r] == 0u) {
                    all_finite = false;
                    break;
                }
            }
            return std::pair{result.verify_readout, all_finite};
        }
        Array argmax = mx::argmax(result.logits, -1);
        Array finite = mx::all(mx::isfinite(result.logits));
        mx::eval({argmax, finite});
        return std::pair{argmax, finite.item<bool>()};
    };
    const bool nax = nax_decode_plan(plan);
    const bool allow_rot4_nax = plan != vf::precision::exact;
    TrunkResult tr = run(nax, allow_rot4_nax);
    auto [argmax_arr, finite] = check(tr);
    if (!finite && (nax || (allow_rot4_nax && session.has_rot4_pages()))) {
        // Replay this step in place without NAX.
        session.restore_step_mark(saved);
        tr = run(false, false);
        std::tie(argmax_arr, finite) = check(tr);
    }
    if (!finite) {
        session.restore_step_mark(saved);
        throw std::runtime_error("non-finite Inkling2 verification logits");
    }

    MtpVerifyResult res;
    res.argmax.resize(static_cast<size_t>(seq_len));
    const uint32_t* arg_ptr = argmax_arr.data<uint32_t>();
    if (verify_pipe) {
        for (int i = 0; i < seq_len; ++i) {
            res.argmax[static_cast<size_t>(i)] = static_cast<int32_t>(arg_ptr[2 * i + 1]);
        }
    } else {
        for (int i = 0; i < seq_len; ++i) {
            res.argmax[static_cast<size_t>(i)] = static_cast<int32_t>(arg_ptr[i]);
        }
    }

    int accepted = 0;
    for (int i = 0; i + 1 < seq_len; ++i) {
        const int32_t tok = res.argmax[static_cast<size_t>(i)];
        const bool is_stop = std::find(stop_ids.begin(), stop_ids.end(),
                                       static_cast<uint32_t>(tok)) != stop_ids.end();
        if (tok == tokens[static_cast<size_t>(i + 1)] && !is_stop) {
            ++accepted;
        } else {
            break;
        }
    }
    const int kept = accepted + 1;
    res.accepted_drafts = accepted;
    res.kept_inputs = kept;
    for (int i = 0; i < kept; ++i) {
        res.emitted.push_back(res.argmax[static_cast<size_t>(i)]);
    }

    std::vector<Array> pending;
    const auto prefix = [kept](const Array& input) {
        return mx::slice(input, {0, 0}, {kept, input.shape(1)});
    };
    if (kept < seq_len) {
        // Rejected rows sit inside the slack of each sliding-window ring. Keep the
        // projected KV prefix and rebuild only the short convolution histories.
        for (int cid = 0; cid < cfg.num_visits(); ++cid) {
            session.kv_slot(cid).truncate(saved_pos + kept);
            const auto& inputs = tr.verify_sconv_inputs[cid].value();
            const auto& before = saved.sconv_states[cid];
            auto& conv = session.sconv_state(cid);
            conv.k_conv = next_sconv_state(before.k_conv, prefix(inputs.k_in));
            conv.v_conv = next_sconv_state(before.v_conv, prefix(inputs.v_in));
            conv.attn_conv = next_sconv_state(before.attn_conv, prefix(inputs.attn_in));
            conv.mlp_conv = next_sconv_state(before.mlp_conv, prefix(inputs.mlp_in));
            if (verify_pipe) {
                conv.collect_roots(pending);
            }
        }
    }

    if (!tr.target_hiddens.empty()) {
        if (kept < seq_len) {
            for (auto& target : tr.target_hiddens) {
                target = prefix(target);
            }
        }
        inject_mtp_context_kv(model, session, tr.target_hiddens, saved_pos, true);
        for (int ml = 0; ml < cfg.mtp_num_layers; ++ml) {
            session.mtp_kv(ml).retain_roots(saved_pos, pending);
        }
        std::vector<Array> last_h;
        last_h.reserve(4);
        for (const auto& target : tr.target_hiddens) {
            last_h.push_back(mx::slice(target, {kept - 1, 0}, {kept, cfg.hidden_size}));
        }
        if (verify_pipe) {
            for (const auto& h : last_h) pending.push_back(h);
        }
        session.set_last_target_hiddens(std::move(last_h));
    }
    const bool any_external_taps = !tr.external_taps.empty();
    if (any_external_taps) {
        if (kept < seq_len) {
            for (auto& target : tr.external_taps) {
                target = prefix(target);
            }
        }
        if (verify_pipe) {
            for (const auto& h : tr.external_taps) pending.push_back(h);
        }
        session.set_last_external_taps(std::move(tr.external_taps));
    }
    if (verify_pipe) {
        if (!pending.empty()) {
            if (any_external_taps) {
                mx::eval(pending);
            } else {
                vf::async_eval(std::move(pending));
            }
        }
    } else {
        session.collect_state_roots(pending);
        mx::eval(pending);
    }
    session.set_position(saved_pos + kept);
    if (seal && !session.is_multimodal()) {
        session.seal_eligible_remote_pages();
    }
    return res;
}

std::vector<MtpVerifyResult> forward_mtp_verify_batch(
    const Inkling2Model& model,
    std::span<const PrefillLane> lanes,
    vf::precision::Plan plan,
    std::span<const uint32_t> stop_ids,
    std::span<const std::span<const uint32_t>> per_lane_stop_ids) {
    vf::precision::check(plan);
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    const auto& cfg = model.config;
    if (lanes.empty() || lanes.size() > 4) {
        throw std::invalid_argument("Inkling2 mtp_verify_batch supports 1..4 lanes");
    }
    if (!per_lane_stop_ids.empty() && per_lane_stop_ids.size() != lanes.size()) {
        throw std::invalid_argument("Inkling2 mtp_verify_batch stop list count mismatch");
    }

    std::vector<StepMark> saved;
    std::vector<int> ends;
    saved.reserve(lanes.size());
    ends.reserve(lanes.size() + 1);
    ends.push_back(0);
    for (size_t i = 0; i < lanes.size(); ++i) {
        const auto& lane = lanes[i];
        if (!lane.session) {
            throw std::invalid_argument("Inkling2 mtp_verify_batch lane has null session");
        }
        for (size_t j = 0; j < i; ++j) {
            if (lanes[j].session == lane.session) {
                throw std::invalid_argument("Inkling2 mtp_verify_batch requires distinct sessions");
            }
        }
        const int seq_len = static_cast<int>(lane.tokens.size());
        if (seq_len < 1 || seq_len > cfg.swa_ring_slack) {
            throw std::invalid_argument("Inkling2 mtp_verify_batch supports 1..swa_ring_slack tokens per lane");
        }
        ends.push_back(ends.back() + seq_len);
    }
    if (ends.back() > 16) {
        throw std::invalid_argument("Inkling2 mtp_verify_batch supports at most 16 total rows");
    }
    const bool seal = rot4_seal_plan(plan);
    if (seal) {
        for (const auto& lane : lanes) {
            if (!lane.session->is_multimodal()) {
                lane.session->seal_eligible_remote_pages();
            }
        }
    }
    for (const auto& lane : lanes) {
        saved.push_back(lane.session->capture_step_mark());
    }
    struct RollbackGuard {
        std::span<const PrefillLane> lanes;
        const std::vector<StepMark>& saved;
        bool committed = false;
        ~RollbackGuard() {
            if (!committed) {
                for (size_t i = 0; i < saved.size(); ++i) {
                    lanes[i].session->restore_step_mark(saved[i]);
                }
            }
        }
    } guard{lanes, saved, false};

    const bool verify_pipe = verify_pipe_enabled();
    const int total_rows = ends.back();
    const auto run = [&](bool nax, bool allow_rot4_nax) {
        const ScopedRot4Nax rot4_nax_guard(allow_rot4_nax);
        const uint64_t launches = attn_decode_detail::nax_remote_launches;
        TrunkResult out = run_trunk_cohort(
            model, lanes, /*exact_lanes=*/true, /*full_logits=*/true,
            /*update_positions_and_mtp=*/false, /*capture_sconv_inputs=*/true,
            /*single_stream_decode=*/false, std::nullopt, nax, verify_pipe);
        if (nax) record_nax_step(launches, total_rows);
        return out;
    };
    const auto check = [&](const TrunkResult& result) {
        if (verify_pipe) {
            const uint32_t* words = result.verify_readout.data<uint32_t>();
            bool all_finite = true;
            for (int r = 0; r < total_rows; ++r) {
                if (words[2 * r] == 0u) {
                    all_finite = false;
                    break;
                }
            }
            return std::pair{result.verify_readout, all_finite};
        }
        Array argmax = mx::argmax(result.logits, -1);
        Array finite = mx::all(mx::isfinite(result.logits));
        mx::eval({argmax, finite});
        return std::pair{argmax, finite.item<bool>()};
    };
    const bool nax = nax_decode_plan(plan);
    const bool allow_rot4_nax = plan != vf::precision::exact;
    const bool any_rot4 = std::any_of(lanes.begin(), lanes.end(), [](const auto& lane) {
        return lane.session->has_rot4_pages();
    });
    TrunkResult tr = run(nax, allow_rot4_nax);
    auto [argmax_arr, finite] = check(tr);
    if (!finite && (nax || (allow_rot4_nax && any_rot4))) {
        // Replay this step in place without NAX.
        for (size_t i = 0; i < saved.size(); ++i) {
            lanes[i].session->restore_step_mark(saved[i]);
        }
        tr = run(false, false);
        std::tie(argmax_arr, finite) = check(tr);
    }
    if (!finite) {
        throw std::runtime_error("non-finite Inkling2 verification logits");
    }

    const uint32_t* arg_ptr = argmax_arr.data<uint32_t>();
    std::vector<MtpVerifyResult> results(lanes.size());
    std::vector<int> kept_counts(lanes.size(), 0);
    std::vector<Array> pending;
    bool any_external_taps = false;

    std::vector<Inkling2Session*> mtp_sessions;
    std::vector<int> mtp_offsets;
    std::vector<std::vector<Array>> mtp_parts(4);
    mtp_sessions.reserve(lanes.size());
    mtp_offsets.reserve(lanes.size() + 1);
    mtp_offsets.push_back(0);
    std::vector<size_t> mtp_lane_indices;
    mtp_lane_indices.reserve(lanes.size());

    for (size_t i = 0; i < lanes.size(); ++i) {
        auto& sess = *lanes[i].session;
        const int saved_pos = saved[i].position;
        const int s0 = ends[i];
        const int s1 = ends[i + 1];
        const int seq_len = s1 - s0;
        const auto lane_stops = per_lane_stop_ids.empty() ? stop_ids : per_lane_stop_ids[i];

        auto& res = results[i];
        res.argmax.resize(static_cast<size_t>(seq_len));
        if (verify_pipe) {
            for (int k = 0; k < seq_len; ++k) {
                res.argmax[static_cast<size_t>(k)] = static_cast<int32_t>(arg_ptr[2 * (s0 + k) + 1]);
            }
        } else {
            for (int k = 0; k < seq_len; ++k) {
                res.argmax[static_cast<size_t>(k)] = static_cast<int32_t>(arg_ptr[s0 + k]);
            }
        }

        int accepted = 0;
        for (int k = 0; k + 1 < seq_len; ++k) {
            const int32_t tok = res.argmax[static_cast<size_t>(k)];
            const bool is_stop = std::find(lane_stops.begin(), lane_stops.end(),
                                           static_cast<uint32_t>(tok)) != lane_stops.end();
            if (tok == lanes[i].tokens[static_cast<size_t>(k + 1)] && !is_stop) {
                ++accepted;
            } else {
                break;
            }
        }
        const int kept = accepted + 1;
        kept_counts[i] = kept;
        res.accepted_drafts = accepted;
        res.kept_inputs = kept;
        res.emitted.reserve(static_cast<size_t>(kept));
        for (int k = 0; k < kept; ++k) {
            res.emitted.push_back(res.argmax[static_cast<size_t>(k)]);
        }

        const auto lane_prefix = [s0, kept](const Array& input) {
            return mx::slice(input, {s0, 0}, {s0 + kept, input.shape(1)});
        };
        if (kept < seq_len) {
            for (int cid = 0; cid < cfg.num_visits(); ++cid) {
                sess.kv_slot(cid).truncate(saved_pos + kept);
                const auto& inputs = tr.verify_sconv_inputs[cid].value();
                const auto& before = saved[i].sconv_states[cid];
                auto& conv = sess.sconv_state(cid);
                conv.k_conv = next_sconv_state(before.k_conv, lane_prefix(inputs.k_in));
                conv.v_conv = next_sconv_state(before.v_conv, lane_prefix(inputs.v_in));
                conv.attn_conv = next_sconv_state(before.attn_conv, lane_prefix(inputs.attn_in));
                conv.mlp_conv = next_sconv_state(before.mlp_conv, lane_prefix(inputs.mlp_in));
                if (verify_pipe) {
                    conv.collect_roots(pending);
                }
            }
        }

        if (!sess.dspark_disabled() && !tr.target_hiddens.empty()) {
            std::vector<Array> last_h;
            last_h.reserve(4);
            for (int t = 0; t < 4; ++t) {
                Array seg = lane_prefix(tr.target_hiddens[static_cast<size_t>(t)]);
                last_h.push_back(mx::slice(seg, {kept - 1, 0}, {kept, cfg.hidden_size}));
                mtp_parts[static_cast<size_t>(t)].push_back(std::move(seg));
            }
            mtp_sessions.push_back(&sess);
            mtp_offsets.push_back(mtp_offsets.back() + kept);
            mtp_lane_indices.push_back(i);
            if (verify_pipe) {
                for (const auto& h : last_h) pending.push_back(h);
            }
            sess.set_last_target_hiddens(std::move(last_h));
        }

        if (!tr.external_taps.empty() && sess.has_external_taps()) {
            any_external_taps = true;
            std::vector<Array> lane_ext;
            lane_ext.reserve(tr.external_taps.size());
            for (const auto& target : tr.external_taps) {
                if (target.ndim() != 2) {
                    throw std::logic_error("missing captured external tap hidden state");
                }
                lane_ext.push_back(lane_prefix(target));
            }
            if (verify_pipe) {
                for (const auto& h : lane_ext) pending.push_back(h);
            }
            sess.set_last_external_taps(std::move(lane_ext));
        }
    }

    if (!mtp_sessions.empty()) {
        std::vector<Array> batch_targets;
        batch_targets.reserve(4);
        for (int t = 0; t < 4; ++t) {
            auto& parts = mtp_parts[static_cast<size_t>(t)];
            batch_targets.push_back(parts.size() == 1 ? std::move(parts[0]) : mx::concatenate(parts, 0));
        }
        inject_mtp_context_kv_batch(model, mtp_sessions, batch_targets, mtp_offsets, true);
        for (size_t idx : mtp_lane_indices) {
            auto& sess = *lanes[idx].session;
            const int saved_pos = saved[idx].position;
            for (int ml = 0; ml < cfg.mtp_num_layers; ++ml) {
                sess.mtp_kv(ml).retain_roots(saved_pos, pending);
            }
        }
    }
    if (verify_pipe) {
        if (!pending.empty()) {
            if (any_external_taps) {
                mx::eval(pending);
            } else {
                vf::async_eval(std::move(pending));
            }
        }
    } else {
        for (size_t i = 0; i < lanes.size(); ++i) {
            lanes[i].session->collect_state_roots(pending);
        }
        mx::eval(pending);
    }
    for (size_t i = 0; i < lanes.size(); ++i) {
        lanes[i].session->set_position(saved[i].position + kept_counts[i]);
    }
    guard.committed = true;
    if (seal) {
        for (const auto& lane : lanes) {
            if (!lane.session->is_multimodal()) {
                lane.session->seal_eligible_remote_pages();
            }
        }
    }
    return results;
}

MtpVerifyResult forward_mtp_verify_sampled(const Inkling2Model& model,
                                           Inkling2Session& session,
                                           std::span<const int32_t> tokens,
                                           std::span<const Array> draft_q_probs,
                                           const vf::sampling::Params& sample,
                                           int max_emit,
                                           vf::precision::Plan plan,
                                           std::span<const uint32_t> stop_ids) {
    MtpSampledVerifyLane lane{&session, tokens, draft_q_probs, sample, max_emit, stop_ids};
    return forward_mtp_verify_sampled_batch(model, std::span<const MtpSampledVerifyLane>(&lane, 1), plan)[0];
}

std::vector<MtpVerifyResult> forward_mtp_verify_sampled_batch(
    const Inkling2Model& model,
    std::span<const MtpSampledVerifyLane> lanes,
    vf::precision::Plan plan) {
    vf::precision::check(plan);
    if (plan != vf::precision::exact) {
        throw std::invalid_argument("Inkling2 sampled MTP verify requires exact plan");
    }
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    const auto& cfg = model.config;
    if (lanes.empty() || lanes.size() > 4) {
        throw std::invalid_argument("Inkling2 mtp_verify_sampled_batch supports 1..4 lanes");
    }

    std::vector<PrefillLane> prefill_lanes;
    std::vector<StepMark> saved;
    std::vector<int> ends;
    prefill_lanes.reserve(lanes.size());
    saved.reserve(lanes.size());
    ends.reserve(lanes.size() + 1);
    ends.push_back(0);

    for (size_t i = 0; i < lanes.size(); ++i) {
        const auto& lane = lanes[i];
        if (!lane.session) {
            throw std::invalid_argument("Inkling2 mtp_verify_sampled_batch lane has null session");
        }
        for (size_t j = 0; j < i; ++j) {
            if (lanes[j].session == lane.session) {
                throw std::invalid_argument("Inkling2 mtp_verify_sampled_batch requires distinct sessions");
            }
        }
        const int seq_len = static_cast<int>(lane.tokens.size());
        if (seq_len < 1 || seq_len > cfg.swa_ring_slack) {
            throw std::invalid_argument("Inkling2 mtp_verify_sampled_batch supports 1..swa_ring_slack tokens per lane");
        }
        if (lane.max_emit < 1) {
            throw std::invalid_argument("Inkling2 mtp_verify_sampled_batch requires max_emit >= 1");
        }
        if (lane.draft_q_probs.size() != static_cast<size_t>(seq_len - 1)) {
            throw std::invalid_argument("Inkling2 sampled MTP verify needs matching draft distributions");
        }
        if (!std::isfinite(lane.sample.temperature) || !(lane.sample.temperature > 0.0f)) {
            throw std::invalid_argument("Inkling2 sampled MTP verify requires finite positive temperature");
        }
        if ((lane.sample.flags & vf::sampling::flag_mask) != 0) {
            throw std::invalid_argument("Inkling2 sampled MTP verify does not support grammar masks");
        }
        if ((lane.sample.flags & vf::sampling::flag_seen) != 0 ||
            !std::isfinite(lane.sample.presence_penalty) || lane.sample.presence_penalty != 0.0f) {
            throw std::invalid_argument("Inkling2 sampled MTP verify does not support presence penalty");
        }
        ends.push_back(ends.back() + seq_len);
        prefill_lanes.push_back({lane.session, lane.tokens});
    }
    if (ends.back() > 16) {
        throw std::invalid_argument("Inkling2 mtp_verify_sampled_batch supports at most 16 total rows");
    }

    for (const auto& lane : lanes) {
        saved.push_back(lane.session->capture_step_mark());
    }
    struct RollbackGuard {
        std::span<const MtpSampledVerifyLane> lanes;
        const std::vector<StepMark>& saved;
        bool committed = false;
        ~RollbackGuard() {
            if (!committed) {
                for (size_t i = 0; i < saved.size(); ++i) {
                    lanes[i].session->restore_step_mark(saved[i]);
                }
            }
        }
    } guard{lanes, saved, false};

    const ScopedRot4Nax rot4_nax_guard(false);
    TrunkResult tr = run_trunk_cohort(
        model, prefill_lanes, /*exact_lanes=*/true, /*full_logits=*/true,
        /*update_positions_and_mtp=*/false, /*capture_sconv_inputs=*/true,
        /*single_stream_decode=*/false, std::nullopt, /*nax_sdpa=*/false,
        /*verify_pipe=*/false);

    std::vector<std::vector<Array>> lane_rej(lanes.size());
    std::vector<std::optional<Array>> lane_bonus(lanes.size());
    std::vector<Array> eval_roots;
    eval_roots.reserve(static_cast<size_t>(ends.back()));

    for (size_t i = 0; i < lanes.size(); ++i) {
        const auto& lane = lanes[i];
        const int s0 = ends[i];
        const int seq_len = ends[i + 1] - s0;
        const int k = seq_len - 1;
        lane_rej[i].reserve(static_cast<size_t>(k));
        for (int r = 0; r < k; ++r) {
            vf::sampling::Params rp = lane.sample;
            rp.abs_pos += static_cast<uint64_t>(r);
            Array row_logits = mx::slice(tr.logits, {s0 + r, 0}, {s0 + r + 1, cfg.unpadded_vocab_size});
            lane_rej[i].push_back(vf::sampling::rejection_verify_row0(
                row_logits, lane.draft_q_probs[static_cast<size_t>(r)],
                static_cast<uint32_t>(lane.tokens[static_cast<size_t>(r + 1)]), rp, {}, {},
                vf::sampling::no_extra_seen, static_cast<uint32_t>(r)));
            eval_roots.push_back(lane_rej[i].back());
        }
        vf::sampling::Params bp = lane.sample;
        bp.abs_pos += static_cast<uint64_t>(k);
        Array bonus_logits = mx::slice(tr.logits, {s0 + k, 0}, {s0 + k + 1, cfg.unpadded_vocab_size});
        lane_bonus[i] = vf::sampling::sample_readout(bonus_logits, {&bp, 1}, {});
        eval_roots.push_back(*lane_bonus[i]);
    }
    mx::eval(std::move(eval_roots));

    std::vector<MtpVerifyResult> results(lanes.size());
    bool any_nonfinite = false;

    for (size_t i = 0; i < lanes.size(); ++i) {
        const auto& lane = lanes[i];
        auto& res = results[i];
        const int seq_len = ends[i + 1] - ends[i];
        const int k = seq_len - 1;
        const int emit_limit = std::min(seq_len, lane.max_emit);
        const int draft_check = std::min(k, emit_limit);
        const auto is_stop = [&](uint32_t tok) {
            return std::find(lane.stop_ids.begin(), lane.stop_ids.end(), tok) != lane.stop_ids.end();
        };

        res.emitted.reserve(static_cast<size_t>(emit_limit));
        bool rejected = false;
        bool stopped = false;
        for (int r = 0; r < draft_check; ++r) {
            const uint32_t* w = lane_rej[i][static_cast<size_t>(r)].data<uint32_t>();
            if (!w[0]) {
                res.nonfinite = true;
                any_nonfinite = true;
                rejected = true;
                break;
            }
            const uint32_t tok = w[2];
            res.emitted.push_back(static_cast<int32_t>(tok));
            if (!w[1]) {
                rejected = true;
                break;
            }
            ++res.accepted_drafts;
            if (is_stop(tok)) {
                stopped = true;
                break;
            }
        }
        if (!res.nonfinite && !rejected && !stopped &&
            res.accepted_drafts == k && static_cast<int>(res.emitted.size()) < emit_limit) {
            const uint32_t* bw = lane_bonus[i]->data<uint32_t>();
            if (!bw[0]) {
                res.nonfinite = true;
                any_nonfinite = true;
            } else {
                res.emitted.push_back(static_cast<int32_t>(bw[1]));
            }
        }
    }

    if (any_nonfinite) {
        for (auto& res : results) {
            res.emitted.clear();
            res.accepted_drafts = 0;
            res.kept_inputs = 0;
        }
        return results;
    }

    std::vector<int> kept_counts(lanes.size(), 0);
    std::vector<Array> pending;
    std::vector<Inkling2Session*> mtp_sessions;
    std::vector<int> mtp_offsets;
    std::vector<std::vector<Array>> mtp_parts(4);
    mtp_sessions.reserve(lanes.size());
    mtp_offsets.reserve(lanes.size() + 1);
    mtp_offsets.push_back(0);
    std::vector<size_t> mtp_lane_indices;
    mtp_lane_indices.reserve(lanes.size());

    for (size_t i = 0; i < lanes.size(); ++i) {
        auto& sess = *lanes[i].session;
        const int saved_pos = saved[i].position;
        const int s0 = ends[i];
        const int seq_len = ends[i + 1] - s0;
        const int kept = static_cast<int>(results[i].emitted.size());
        kept_counts[i] = kept;
        results[i].kept_inputs = kept;

        const auto lane_prefix = [s0, kept](const Array& input) {
            return mx::slice(input, {s0, 0}, {s0 + kept, input.shape(1)});
        };
        if (kept < seq_len) {
            for (int cid = 0; cid < cfg.num_visits(); ++cid) {
                sess.kv_slot(cid).truncate(saved_pos + kept);
                const auto& inputs = tr.verify_sconv_inputs[cid].value();
                const auto& before = saved[i].sconv_states[cid];
                auto& conv = sess.sconv_state(cid);
                conv.k_conv = next_sconv_state(before.k_conv, lane_prefix(inputs.k_in));
                conv.v_conv = next_sconv_state(before.v_conv, lane_prefix(inputs.v_in));
                conv.attn_conv = next_sconv_state(before.attn_conv, lane_prefix(inputs.attn_in));
                conv.mlp_conv = next_sconv_state(before.mlp_conv, lane_prefix(inputs.mlp_in));
            }
        }

        if (!sess.dspark_disabled() && !tr.target_hiddens.empty()) {
            std::vector<Array> last_h;
            last_h.reserve(4);
            for (int t = 0; t < 4; ++t) {
                Array seg = lane_prefix(tr.target_hiddens[static_cast<size_t>(t)]);
                last_h.push_back(mx::slice(seg, {kept - 1, 0}, {kept, cfg.hidden_size}));
                mtp_parts[static_cast<size_t>(t)].push_back(std::move(seg));
            }
            mtp_sessions.push_back(&sess);
            mtp_offsets.push_back(mtp_offsets.back() + kept);
            mtp_lane_indices.push_back(i);
            sess.set_last_target_hiddens(std::move(last_h));
        }

        if (!tr.external_taps.empty() && sess.has_external_taps()) {
            std::vector<Array> lane_ext;
            lane_ext.reserve(tr.external_taps.size());
            for (const auto& target : tr.external_taps) {
                if (target.ndim() != 2) {
                    throw std::logic_error("missing captured external tap hidden state");
                }
                lane_ext.push_back(lane_prefix(target));
            }
            sess.set_last_external_taps(std::move(lane_ext));
        }
    }

    if (!mtp_sessions.empty()) {
        std::vector<Array> batch_targets;
        batch_targets.reserve(4);
        for (int t = 0; t < 4; ++t) {
            auto& parts = mtp_parts[static_cast<size_t>(t)];
            batch_targets.push_back(parts.size() == 1 ? std::move(parts[0]) : mx::concatenate(parts, 0));
        }
        inject_mtp_context_kv_batch(model, mtp_sessions, batch_targets, mtp_offsets, true);
        for (size_t idx : mtp_lane_indices) {
            auto& sess = *lanes[idx].session;
            const int saved_pos = saved[idx].position;
            for (int ml = 0; ml < cfg.mtp_num_layers; ++ml) {
                sess.mtp_kv(ml).retain_roots(saved_pos, pending);
            }
        }
    }
    for (size_t i = 0; i < lanes.size(); ++i) {
        lanes[i].session->collect_state_roots(pending);
    }
    mx::eval(pending);
    for (size_t i = 0; i < lanes.size(); ++i) {
        lanes[i].session->set_position(saved[i].position + kept_counts[i]);
    }
    guard.committed = true;
    return results;
}

}  // namespace vf::inkling2

// ---------------------------------------------------------------------------
// C ABI exports for Rust FFI integration
// ---------------------------------------------------------------------------

extern "C" {

void vf_inkling2_set_prefill_remaining(const int32_t* remaining, size_t count) {
    if (!remaining || count == 0) {
        vf::inkling2::g_prefill_remaining_hint.clear();
        return;
    }
    vf::inkling2::g_prefill_remaining_hint.assign(remaining, remaining + count);
}

}  // extern "C"
