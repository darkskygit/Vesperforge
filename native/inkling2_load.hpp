#pragma once

#include "glm_mmap_embed.hpp"

// Zero-copy NVFP4 / MXFP8 weight structures and checkpoint loader for Inkling-2.
// Skips model.visual.* for text-only serving, crops unembed to unpadded_vocab_size,
// transposes rel_logits_proj to [rel_extent, d_rel] for contiguous Metal reads,
// and precomputes DSpark Markov RNN folded readout matrices.

#include "inkling2_head.hpp"
#include "inkling2_state.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace vf::inkling2 {

enum class ExpertQuantFormat : uint8_t {
    none = 0,
    nvfp4 = 1,
    mxfp8 = 2,
};

struct ExpertBank {
    ExpertQuantFormat format = ExpertQuantFormat::none;
    Array weight_u32;   // [E, out, in/8] u32 (nvfp4) or [E, out, in/4] u32 (mxfp8)
    Array scales_u8;    // [E, out, in/16] u8 E4M3 (nvfp4) or [E, out, in/32] u8 UE8M0 (mxfp8)
    Array alpha;        // [E] f32 = amax / outer_scale_denominator (nvfp4 only)
    int num_experts = 0;
    int out_dim = 0;
    int in_dim = 0;

    ExpertBank() : weight_u32(Array(0.0f)), scales_u8(Array(0.0f)), alpha(Array(0.0f)) {}

    bool loaded() const { return format != ExpertQuantFormat::none && num_experts > 0; }

    size_t nbytes() const {
        if (!loaded()) {
            return 0;
        }
        size_t total = weight_u32.nbytes() + scales_u8.nbytes();
        if (format == ExpertQuantFormat::nvfp4) {
            total += alpha.nbytes();
        }
        return total;
    }

    // Zero-copy NVFP4 view from raw checkpoint uint8 weights [E, out, in/2],
    // uint8 E4M3 scales [E, out, in/16], f32 amax [E], and scalar denominator.
    static ExpertBank make_nvfp4(const Array& w_u8, const Array& s_u8,
                                 const Array& amax_f32, float outer_scale_denominator) {
        if (w_u8.ndim() != 3 || w_u8.dtype() != mx::uint8 ||
            s_u8.ndim() != 3 || s_u8.dtype() != mx::uint8 ||
            amax_f32.ndim() != 1 || amax_f32.dtype() != mx::float32) {
            throw std::invalid_argument("invalid NVFP4 expert bank tensor rank or dtype");
        }
        const int e = w_u8.shape(0);
        const int out = w_u8.shape(1);
        const int in_half = w_u8.shape(2);
        const int in = in_half * 2;
        if ((in_half % 4) != 0 || (in % 16) != 0 ||
            s_u8.shape() != mx::Shape{e, out, in / 16} ||
            amax_f32.shape(0) != e || outer_scale_denominator <= 0.0f) {
            throw std::invalid_argument("invalid NVFP4 expert bank dimensions");
        }
        Array wc = w_u8.flags().row_contiguous ? w_u8 : mx::contiguous(w_u8);
        Array sc = s_u8.flags().row_contiguous ? s_u8 : mx::contiguous(s_u8);
        ExpertBank bank;
        bank.format = ExpertQuantFormat::nvfp4;
        bank.weight_u32 = mx::view(wc, mx::uint32);
        bank.scales_u8 = mx::view(sc, mx::uint8);
        bank.alpha = mx::astype(amax_f32, mx::float32) / Array(outer_scale_denominator, mx::float32);
        mx::eval(bank.alpha);
        bank.num_experts = e;
        bank.out_dim = out;
        bank.in_dim = in;
        return bank;
    }

    // Zero-copy MXFP8 view from raw checkpoint uint8/F8_E4M3 weights [E, out, in]
    // and uint8 UE8M0 scales [E, out, in/32].
    static ExpertBank make_mxfp8(const Array& w_u8, const Array& s_u8) {
        if (w_u8.ndim() != 3 || w_u8.dtype() != mx::uint8 ||
            s_u8.ndim() != 3 || s_u8.dtype() != mx::uint8) {
            throw std::invalid_argument("invalid MXFP8 expert bank tensor rank or dtype");
        }
        const int e = w_u8.shape(0);
        const int out = w_u8.shape(1);
        const int in = w_u8.shape(2);
        if ((in % 32) != 0 || s_u8.shape() != mx::Shape{e, out, in / 32}) {
            throw std::invalid_argument("invalid MXFP8 expert bank dimensions");
        }
        Array wc = w_u8.flags().row_contiguous ? w_u8 : mx::contiguous(w_u8);
        Array sc = s_u8.flags().row_contiguous ? s_u8 : mx::contiguous(s_u8);
        ExpertBank bank;
        bank.format = ExpertQuantFormat::mxfp8;
        bank.weight_u32 = mx::view(wc, mx::uint32);
        bank.scales_u8 = mx::view(sc, mx::uint8);
        bank.num_experts = e;
        bank.out_dim = out;
        bank.in_dim = in;
        return bank;
    }
};

struct StaticSconvWeights {
    Array weight;  // [C, 1, 4] BF16

    StaticSconvWeights() : weight(Array(0.0f)) {}
    size_t nbytes() const { return weight.ndim() ? weight.nbytes() : 0; }
};

struct DynamicSconvWeights {
    Array static_w;     // [4, kv_dim] BF16
    Array weight_proj;  // [num_kv_heads * 4, hidden_size] BF16

    DynamicSconvWeights() : static_w(Array(0.0f)), weight_proj(Array(0.0f)) {}
    size_t nbytes() const {
        return (static_w.ndim() ? static_w.nbytes() : 0) +
               (weight_proj.ndim() ? weight_proj.nbytes() : 0);
    }
};

// Replace each component with a contiguous view of the packed allocation.
inline Array pack_projection_rows(std::span<Array* const> components) {
    std::vector<Array> weights;
    weights.reserve(components.size());
    for (const auto* weight : components) weights.push_back(*weight);
    Array packed = mx::concatenate(weights, 0);
    mx::eval(packed);
    int start = 0;
    for (auto* weight : components) {
        const int end = start + weight->shape(0);
        *weight = mx::slice(packed, {start, 0}, {end, packed.shape(1)});
        start = end;
    }
    return packed;
}

struct MessageControllerWeights {
    Array down_weight;    // [gate_rank, 2 * hidden_size] BF16
    Array gain_weight;    // [hidden_size, gate_rank] BF16
    Array forget_weight;  // [hidden_size, gate_rank] BF16
    std::optional<Array> forget_gain;

    MessageControllerWeights()
        : down_weight(Array(0.0f)), gain_weight(Array(0.0f)), forget_weight(Array(0.0f)) {}

    void pack() {
        if (!forget_gain && forget_weight.ndim() == 2 && gain_weight.ndim() == 2) {
            const std::array<Array*, 2> parts{&forget_weight, &gain_weight};
            forget_gain = pack_projection_rows(parts);
        }
    }

    size_t nbytes() const {
        const size_t gates = forget_gain ? forget_gain->nbytes() : gain_weight.nbytes() + forget_weight.nbytes();
        return down_weight.nbytes() + gates;
    }
};

struct LayerControllers {
    MessageControllerWeights attn;
    MessageControllerWeights k;
    MessageControllerWeights v;
    MessageControllerWeights mlp;

    size_t nbytes() const {
        return attn.nbytes() + k.nbytes() + v.nbytes() + mlp.nbytes();
    }
};

struct Inkling2AttentionWeights {
    Array wq_du;             // [q_dim, D] BF16
    Array wk_dv;             // [kv_dim, D] BF16
    Array wv_dv;             // [kv_dim, D] BF16
    Array wr_du;             // [H * d_rel, D] BF16
    Array gate_attn;         // [q_dim, D] BF16
    Array attn_sink_proj;    // [H, D] BF16
    Array wo_ud;             // [D, q_dim] BF16
    Array q_l2_clip_scale;   // [H, head_dim] BF16
    Array rel_l2_clip_scale; // [H, d_rel] BF16
    Array rel_logits_proj;   // [d_rel, rel_extent] BF16
    Array rel_logits_proj_t; // [rel_extent, d_rel] BF16 (contiguous transpose for Metal)
    std::optional<Array> packed_q_projection;
    bool packed_kv = false;
    std::optional<Array> packed_k_dynamic;  // [kv_dim + 4 * num_kv_heads, D] BF16 (global layers)
    std::optional<Array> packed_v_dynamic;

    std::optional<StaticSconvWeights> k_sconv_static;
    std::optional<StaticSconvWeights> v_sconv_static;
    std::optional<DynamicSconvWeights> k_sconv_dynamic;
    std::optional<DynamicSconvWeights> v_sconv_dynamic;

    Inkling2AttentionWeights()
        : wq_du(Array(0.0f)),
          wk_dv(Array(0.0f)),
          wv_dv(Array(0.0f)),
          wr_du(Array(0.0f)),
          gate_attn(Array(0.0f)),
          attn_sink_proj(Array(0.0f)),
          wo_ud(Array(0.0f)),
          q_l2_clip_scale(Array(0.0f)),
          rel_l2_clip_scale(Array(0.0f)),
          rel_logits_proj(Array(0.0f)),
          rel_logits_proj_t(Array(0.0f)) {}

    void clear_pack() {
        packed_q_projection.reset();
        packed_kv = false;
        packed_k_dynamic.reset();
        packed_v_dynamic.reset();
    }

    void pack(bool shared_input) {
        if (packed_q_projection || wq_du.ndim() != 2 || wr_du.ndim() != 2 ||
            gate_attn.ndim() != 2 || attn_sink_proj.ndim() != 2) return;
        const std::array<Array*, 6> parts{&wq_du, &wr_du, &gate_attn, &attn_sink_proj, &wk_dv, &wv_dv};
        const bool combine_kv = shared_input && wk_dv.ndim() == 2 && wv_dv.ndim() == 2;
        packed_q_projection = pack_projection_rows(std::span(parts).first(combine_kv ? 6 : 4));
        packed_kv = combine_kv;
        const auto pack_dynamic = [](Array& weight, std::optional<DynamicSconvWeights>& sconv,
                                     std::optional<Array>& packed) {
            if (!sconv || weight.ndim() != 2 || sconv->weight_proj.ndim() != 2) return;
            const std::array<Array*, 2> rows{&weight, &sconv->weight_proj};
            packed = pack_projection_rows(rows);
        };
        if (!combine_kv) {
            pack_dynamic(wk_dv, k_sconv_dynamic, packed_k_dynamic);
            pack_dynamic(wv_dv, v_sconv_dynamic, packed_v_dynamic);
        }
    }

    size_t nbytes() const {
        size_t q = packed_q_projection ? packed_q_projection->nbytes()
            : wq_du.nbytes() + wr_du.nbytes() + gate_attn.nbytes() + attn_sink_proj.nbytes();
        if (!packed_kv) q += wk_dv.nbytes() + wv_dv.nbytes();
        size_t total = q + wo_ud.nbytes() +
                       q_l2_clip_scale.nbytes() + rel_l2_clip_scale.nbytes() +
                       rel_logits_proj.nbytes() + (rel_logits_proj_t.ndim() ? rel_logits_proj_t.nbytes() : 0);
        if (k_sconv_static) total += k_sconv_static->nbytes();
        if (v_sconv_static) total += v_sconv_static->nbytes();
        if (k_sconv_dynamic) total += k_sconv_dynamic->nbytes();
        if (v_sconv_dynamic) total += v_sconv_dynamic->nbytes();
        return total;
    }
};

struct Inkling2MoeWeights {
    Array gate_weight;  // [E, D] BF16
    Array gate_bias;    // [E] F32
    ExpertBank w13;     // [E, 2 * I, D] interleaved (gate, up)
    ExpertBank w2;      // [E, D, I]

    Inkling2MoeWeights() : gate_weight(Array(0.0f)), gate_bias(Array(0.0f)) {}

    size_t nbytes() const {
        return gate_weight.nbytes() + gate_bias.nbytes() + w13.nbytes() + w2.nbytes();
    }
};

struct Inkling2LayerWeights {
    std::optional<Array> attn_norm;     // [D] BF16 (local layers)
    std::optional<Array> q_input_norm;  // [D] BF16 (global layers)
    std::optional<Array> k_input_norm;  // [D] BF16 (global layers)
    std::optional<Array> v_input_norm;  // [D] BF16 (global layers)
    Array mlp_norm;                     // [D] BF16
    StaticSconvWeights attn_sconv;      // [D, 1, 4] BF16
    StaticSconvWeights mlp_sconv;       // [D, 1, 4] BF16
    std::optional<LayerControllers> controllers;  // core layers L6..L17
    Inkling2AttentionWeights attn;
    Inkling2MoeWeights moe;

    Inkling2LayerWeights() : mlp_norm(Array(0.0f)) {}

    size_t nbytes() const {
        size_t total = mlp_norm.nbytes() + attn_sconv.nbytes() + mlp_sconv.nbytes() +
                       attn.nbytes() + moe.nbytes();
        if (attn_norm) total += attn_norm->nbytes();
        if (q_input_norm) total += q_input_norm->nbytes();
        if (k_input_norm) total += k_input_norm->nbytes();
        if (v_input_norm) total += v_input_norm->nbytes();
        if (controllers) total += controllers->nbytes();
        return total;
    }
};

struct Inkling2MtpLayerWeights {
    Array dflare_norm;              // [D] BF16
    Array input_layernorm;          // [D] BF16
    Array post_attention_layernorm; // [D] BF16
    Array q_proj;                   // [q_dim, D] BF16
    Array k_proj;                   // [kv_dim, D] BF16
    Array v_proj;                   // [kv_dim, D] BF16
    Array k_proj_ctx;               // [kv_dim, D] BF16
    Array v_proj_ctx;               // [kv_dim, D] BF16
    Array o_proj;                   // [D, q_dim] BF16
    Array q_norm;                   // [head_dim] BF16
    Array k_norm;                   // [head_dim] BF16
    Array k_norm_ctx;               // [head_dim] BF16
    Array gate_proj;                // [mtp_inter, D] BF16
    Array up_proj;                  // [mtp_inter, D] BF16
    Array down_proj;                // [D, mtp_inter] BF16

    Inkling2MtpLayerWeights()
        : dflare_norm(Array(0.0f)),
          input_layernorm(Array(0.0f)),
          post_attention_layernorm(Array(0.0f)),
          q_proj(Array(0.0f)),
          k_proj(Array(0.0f)),
          v_proj(Array(0.0f)),
          k_proj_ctx(Array(0.0f)),
          v_proj_ctx(Array(0.0f)),
          o_proj(Array(0.0f)),
          q_norm(Array(0.0f)),
          k_norm(Array(0.0f)),
          k_norm_ctx(Array(0.0f)),
          gate_proj(Array(0.0f)),
          up_proj(Array(0.0f)),
          down_proj(Array(0.0f)) {}

    size_t nbytes() const {
        return dflare_norm.nbytes() + input_layernorm.nbytes() + post_attention_layernorm.nbytes() +
               q_proj.nbytes() + k_proj.nbytes() + v_proj.nbytes() +
               k_proj_ctx.nbytes() + v_proj_ctx.nbytes() + o_proj.nbytes() +
               q_norm.nbytes() + k_norm.nbytes() + k_norm_ctx.nbytes() +
               gate_proj.nbytes() + up_proj.nbytes() + down_proj.nbytes();
    }
};

struct Inkling2MtpWeights {
    Array fuse_weight;       // [4, 4] BF16
    std::array<float, 16> fuse_alpha{};
    Array mask_embed;        // [D] BF16
    Array norm;              // [D] BF16
    std::vector<Inkling2MtpLayerWeights> layers;

    Array markov_dflare_norm;      // [D] BF16
    Array markov_w1;               // [vocab_size or unpadded_vocab_size, markov_rank] BF16
    Array markov_rnn_proj_weight;  // [3 * markov_rank, 2 * markov_rank + 2 * D] BF16
    Array markov_rnn_proj_bias;    // [3 * markov_rank] BF16
    Array markov_hidden_out_weight;// [D, markov_rank] BF16
    Array markov_hidden_out_bias;  // [D] BF16

    // Precomputed folded readout head: fold_w = unembed[:unpadded] @ hidden_out.weight,
    // fold_b = unembed[:unpadded] @ hidden_out.bias.
    Array fold_w;  // [unpadded_vocab_size, markov_rank] BF16
    Array fold_b;  // [unpadded_vocab_size] F32

    Inkling2MtpWeights()
        : fuse_weight(Array(0.0f)),
          mask_embed(Array(0.0f)),
          norm(Array(0.0f)),
          markov_dflare_norm(Array(0.0f)),
          markov_w1(Array(0.0f)),
          markov_rnn_proj_weight(Array(0.0f)),
          markov_rnn_proj_bias(Array(0.0f)),
          markov_hidden_out_weight(Array(0.0f)),
          markov_hidden_out_bias(Array(0.0f)),
          fold_w(Array(0.0f)),
          fold_b(Array(0.0f)) {}

    size_t nbytes() const {
        size_t total = fuse_weight.nbytes() + mask_embed.nbytes() + norm.nbytes() +
                       markov_dflare_norm.nbytes() + markov_w1.nbytes() +
                       markov_rnn_proj_weight.nbytes() + markov_rnn_proj_bias.nbytes() +
                       markov_hidden_out_weight.nbytes() + markov_hidden_out_bias.nbytes();
        if (fold_w.ndim()) total += fold_w.nbytes();
        if (fold_b.ndim()) total += fold_b.nbytes();
        for (const auto& l : layers) {
            total += l.nbytes();
        }
        return total;
    }
};

inline constexpr int kMtpFoldChunkRows = 8192;

// Fold unembed [vocab, hidden] BF16 with the Markov readout projection in fixed
// row chunks so large vocabularies avoid materializing a full FP32 copy of unembed.
// Tail chunks are zero-padded to chunk_rows before matmul and sliced back so every
// chunk uses the same MLX kernel dispatch and matches unchunked matmul at 0 ULP.
template <class ReadChunk>
inline std::pair<Array, Array> fold_mtp_readout_chunks(
    int vocab, ReadChunk read_chunk,
    const Array& markov_hidden_out_weight,
    const Array& markov_hidden_out_bias,
    int chunk_rows) {
    Array w_f32 = mx::astype(markov_hidden_out_weight, mx::float32);
    Array b_f32 = mx::astype(markov_hidden_out_bias, mx::float32);
    const int rank = markov_hidden_out_weight.shape(1);
    if (chunk_rows <= 0 || vocab <= chunk_rows) {
        Array u_f32 = mx::astype(read_chunk(0, vocab), mx::float32);
        Array fold_w = mx::astype(mx::matmul(u_f32, w_f32), mx::bfloat16);
        Array fold_b = mx::matmul(u_f32, b_f32);
        mx::eval({fold_w, fold_b});
        return {std::move(fold_w), std::move(fold_b)};
    }
    mx::eval({w_f32, b_f32});
    std::vector<Array> w_chunks;
    std::vector<Array> b_chunks;
    w_chunks.reserve(static_cast<size_t>(1 + (vocab - 1) / chunk_rows));
    b_chunks.reserve(w_chunks.capacity());
    for (int start = 0; start < vocab;) {
        const int rows = std::min(chunk_rows, vocab - start);
        {
            Array u_chunk = read_chunk(start, rows);
            if (rows < chunk_rows) {
                u_chunk = mx::pad(u_chunk, {{0, chunk_rows - rows}, {0, 0}});
            }
            Array u_chunk_f32 = mx::astype(u_chunk, mx::float32);
            Array w_chunk = mx::astype(mx::matmul(u_chunk_f32, w_f32), mx::bfloat16);
            Array b_chunk = mx::matmul(u_chunk_f32, b_f32);
            if (rows < chunk_rows) {
                w_chunk = mx::slice(w_chunk, {0, 0}, {rows, rank});
                b_chunk = mx::slice(b_chunk, {0}, {rows});
            }
            mx::eval({w_chunk, b_chunk});
            w_chunks.push_back(std::move(w_chunk));
            b_chunks.push_back(std::move(b_chunk));
        }
        mx::synchronize();
        mx::clear_cache();
        start += rows;
    }
    w_f32 = Array(0.0f);
    b_f32 = Array(0.0f);
    Array fold_w = mx::concatenate(w_chunks, 0);
    Array fold_b = mx::concatenate(b_chunks, 0);
    mx::eval({fold_w, fold_b});
    w_chunks.clear();
    b_chunks.clear();
    mx::synchronize();
    mx::clear_cache();
    return {std::move(fold_w), std::move(fold_b)};
}

inline std::pair<Array, Array> fold_mtp_readout(
    const Array& unembed, const Array& weight, const Array& bias, int chunk_rows = kMtpFoldChunkRows) {
    return fold_mtp_readout_chunks(unembed.shape(0), [&](int start, int rows) {
        if (rows == unembed.shape(0)) return unembed;
        return mx::slice(unembed, {start, 0}, {start + rows, unembed.shape(1)});
    }, weight, bias, chunk_rows);
}

inline std::pair<Array, Array> fold_mtp_readout_from_fd(
    int fd, uint64_t byte_offset, int vocab, int hidden, const Array& weight, const Array& bias,
    int chunk_rows = kMtpFoldChunkRows) {
    unembed_fd_nbytes(byte_offset, vocab, hidden);
    PinnedFdReader reader(fd, "model.llm.unembed.weight", /*force_nocache=*/true);
    const int tile_rows = chunk_rows > 0 ? std::min(vocab, chunk_rows) : vocab;
    std::vector<uint16_t> tile(size_t(tile_rows) * hidden);
    const size_t row_bytes = size_t(hidden) * sizeof(uint16_t);
    return fold_mtp_readout_chunks(vocab, [&](int start, int rows) {
        reader.read(reinterpret_cast<char*>(tile.data()), size_t(rows) * row_bytes,
                    byte_offset + size_t(start) * row_bytes);
        return mx::view(Array(tile.data(), {rows, hidden}, mx::uint16), mx::bfloat16);
    }, weight, bias, chunk_rows);
}

struct Inkling2Model {
    Inkling2Config config;
    glm_mmap_embed::Source streamed_embed, streamed_embed_standby;
    Array embed;       // [vocab_size, D] BF16
    Array embed_norm;  // [D] BF16
    Array norm;        // [D] BF16
    Array unembed;     // [unpadded_vocab_size, D] BF16 (cropped at load time)
    std::optional<PackedUnembed> packed_unembed;
    bool pack_unembed_on_finish = false;
    bool prewarm_packed_unembed_on_finish = false;

    // attn_res.attn_queries.{0..num_hidden_layers-2} for physical layers 1..L-1.
    // Local layers have shape [D] F32. Global layers have shape [3, D] F32.
    std::vector<Array> attn_res_attn_queries;
    std::vector<Array> attn_res_mlp_queries;  // [num_hidden_layers] each [D] F32
    Array attn_res_output_query;              // [D] F32

    Array middle_cycle_cross_pass_queries;     // [2 * core_len, D] F32
    Array middle_cycle_cross_pass_kv_queries;  // [2 * core_len, D] F32

    std::vector<Inkling2LayerWeights> layers;
    std::optional<Inkling2MtpWeights> mtp;

    Inkling2Model()
        : embed(Array(0.0f)),
          embed_norm(Array(0.0f)),
          norm(Array(0.0f)),
          unembed(Array(0.0f)),
          attn_res_output_query(Array(0.0f)),
          middle_cycle_cross_pass_queries(Array(0.0f)),
          middle_cycle_cross_pass_kv_queries(Array(0.0f)) {}

    explicit Inkling2Model(Inkling2Config cfg)
        : config(std::move(cfg)),
          embed(Array(0.0f)),
          embed_norm(Array(0.0f)),
          norm(Array(0.0f)),
          unembed(Array(0.0f)),
          attn_res_output_query(Array(0.0f)),
          middle_cycle_cross_pass_queries(Array(0.0f)),
          middle_cycle_cross_pass_kv_queries(Array(0.0f)) {
        config.validate();
        attn_res_attn_queries.assign(static_cast<size_t>(config.num_hidden_layers - 1), Array(0.0f));
        attn_res_mlp_queries.assign(static_cast<size_t>(config.num_hidden_layers), Array(0.0f));
        layers.resize(static_cast<size_t>(config.num_hidden_layers));
        for (int l = 0; l < config.num_hidden_layers; ++l) {
            auto& lw = layers[static_cast<size_t>(l)];
            if (config.is_global_physical_layer(l)) {
                lw.attn.k_sconv_dynamic.emplace();
                lw.attn.v_sconv_dynamic.emplace();
            } else {
                lw.attn.k_sconv_static.emplace();
                lw.attn.v_sconv_static.emplace();
            }
            if (config.is_core_physical_layer(l)) {
                lw.controllers.emplace();
            }
        }
        if (config.has_mtp) {
            mtp.emplace();
            mtp->layers.resize(static_cast<size_t>(config.mtp_num_layers));
        }
    }

    uint64_t weight_bytes() const {
        uint64_t total = (embed.ndim() == 2 ? embed.nbytes() : 0) + embed_norm.nbytes() + norm.nbytes() +
                         (packed_unembed ? packed_unembed->nbytes() : unembed.nbytes()) +
                         attn_res_output_query.nbytes() +
                         middle_cycle_cross_pass_queries.nbytes() +
                         middle_cycle_cross_pass_kv_queries.nbytes();
        for (const auto& q : attn_res_attn_queries) total += q.nbytes();
        for (const auto& q : attn_res_mlp_queries) total += q.nbytes();
        for (const auto& l : layers) total += l.nbytes();
        if (mtp) total += mtp->nbytes();
        return total;
    }

    void prepare_derived_weights() {
        for (int layer = 0; layer < config.num_hidden_layers; ++layer) {
            auto& lw = layers[layer];
            lw.attn.pack(!config.is_global_physical_layer(layer));
            if (lw.controllers) {
                auto& mc = *lw.controllers;
                for (auto* branch : {&mc.attn, &mc.k, &mc.v, &mc.mlp}) branch->pack();
            }
            if (lw.attn.rel_logits_proj.ndim() == 2) {
                lw.attn.rel_logits_proj_t = mx::contiguous(mx::transpose(lw.attn.rel_logits_proj));
                mx::eval(lw.attn.rel_logits_proj_t);
            }
        }
        if (mtp && mtp->markov_hidden_out_weight.ndim() == 2) {
            if (mtp->fuse_weight.shape() != mx::Shape{4, 4}) {
                throw std::invalid_argument("Inkling 2 MTP fuse weight must be 4 by 4");
            }
            Array fuse_alpha = mx::softmax(mx::astype(mtp->fuse_weight, mx::float32), -1);
            if (mtp->fold_w.ndim() == 0 && unembed.ndim() == 2) {
                std::tie(mtp->fold_w, mtp->fold_b) = fold_mtp_readout(
                    unembed, mtp->markov_hidden_out_weight, mtp->markov_hidden_out_bias);
            }
            mx::eval(fuse_alpha);
            std::copy_n(fuse_alpha.data<float>(), mtp->fuse_alpha.size(), mtp->fuse_alpha.begin());
        }
        if (std::exchange(pack_unembed_on_finish, false)) {
            if (auto packed = pack_unembed(unembed)) {
                packed_unembed = std::move(packed);
                unembed = Array(0.0f);
                prewarm_packed_unembed_on_finish = true;
            }
        }
        if (std::exchange(prewarm_packed_unembed_on_finish, false) && packed_unembed) {
            prewarm_packed_unembed(*packed_unembed);
        }
    }

    void validate() const {
        config.validate();
        const int d = config.hidden_size;
        if ((streamed_embed
                ? streamed_embed.vocab_size != config.vocab_size || streamed_embed.hidden_size != d
                : embed.shape() != mx::Shape{config.vocab_size, d}) ||
            embed_norm.shape() != mx::Shape{d} ||
            norm.shape() != mx::Shape{d} ||
            (packed_unembed
                ? packed_unembed->rows() != config.unpadded_vocab_size || packed_unembed->weights.k != d
                : unembed.shape() != mx::Shape{config.unpadded_vocab_size, d})) {
            throw std::invalid_argument("missing or mismatched Inkling2 top-level weights");
        }
        if (attn_res_output_query.shape() != mx::Shape{d} ||
            middle_cycle_cross_pass_queries.shape() != mx::Shape{2 * config.core_len(), d} ||
            middle_cycle_cross_pass_kv_queries.shape() != mx::Shape{2 * config.core_len(), d}) {
            throw std::invalid_argument("missing or mismatched Inkling2 residual query weights");
        }
        for (int l = 0; l < config.num_hidden_layers; ++l) {
            const auto& lw = layers[static_cast<size_t>(l)];
            const bool is_global = config.is_global_physical_layer(l);
            if (l > 0) {
                const auto& aq = attn_res_attn_queries[static_cast<size_t>(l - 1)];
                const mx::Shape expected = is_global ? mx::Shape{3, d} : mx::Shape{d};
                if (aq.shape() != expected) {
                    throw std::invalid_argument("mismatched Inkling2 attn_res.attn_queries shape");
                }
            }
            if (attn_res_mlp_queries[static_cast<size_t>(l)].shape() != mx::Shape{d}) {
                throw std::invalid_argument("mismatched Inkling2 attn_res.mlp_queries shape");
            }
            if (is_global) {
                if (!lw.q_input_norm || lw.q_input_norm->shape() != mx::Shape{d} ||
                    !lw.k_input_norm || lw.k_input_norm->shape() != mx::Shape{d} ||
                    !lw.v_input_norm || lw.v_input_norm->shape() != mx::Shape{d} ||
                    !lw.attn.k_sconv_dynamic ||
                    lw.attn.k_sconv_dynamic->static_w.shape() != mx::Shape{config.sconv_kernel_size, config.kv_dim()} ||
                    lw.attn.k_sconv_dynamic->weight_proj.shape() != mx::Shape{config.num_key_value_heads * config.sconv_kernel_size, d} ||
                    !lw.attn.v_sconv_dynamic ||
                    lw.attn.v_sconv_dynamic->static_w.shape() != mx::Shape{config.sconv_kernel_size, config.kv_dim()} ||
                    lw.attn.v_sconv_dynamic->weight_proj.shape() != mx::Shape{config.num_key_value_heads * config.sconv_kernel_size, d}) {
                    throw std::invalid_argument("missing or mismatched Inkling2 global layer norms or dynamic sconv");
                }
            } else {
                if (!lw.attn_norm || lw.attn_norm->shape() != mx::Shape{d} ||
                    !lw.attn.k_sconv_static ||
                    lw.attn.k_sconv_static->weight.shape() != mx::Shape{config.kv_dim(), 1, config.sconv_kernel_size} ||
                    !lw.attn.v_sconv_static ||
                    lw.attn.v_sconv_static->weight.shape() != mx::Shape{config.kv_dim(), 1, config.sconv_kernel_size}) {
                    throw std::invalid_argument("missing or mismatched Inkling2 local layer attn_norm or static sconv");
                }
            }
            if (lw.mlp_norm.shape() != mx::Shape{d} ||
                lw.attn_sconv.weight.shape() != mx::Shape{d, 1, config.sconv_kernel_size} ||
                lw.mlp_sconv.weight.shape() != mx::Shape{d, 1, config.sconv_kernel_size}) {
                throw std::invalid_argument("missing or mismatched Inkling2 mlp_norm or post-layer sconv");
            }
            const mx::Shape dynamic_shape{
                config.kv_dim() + config.num_key_value_heads * config.sconv_kernel_size, d};
            if (lw.attn.wq_du.shape() != mx::Shape{config.q_dim(), d} ||
                lw.attn.wk_dv.shape() != mx::Shape{config.kv_dim(), d} ||
                lw.attn.wv_dv.shape() != mx::Shape{config.kv_dim(), d} ||
                lw.attn.wr_du.shape() != mx::Shape{config.rel_proj_in_dim(), d} ||
                lw.attn.gate_attn.shape() != mx::Shape{config.q_dim(), d} ||
                lw.attn.attn_sink_proj.shape() != mx::Shape{config.num_attention_heads, d} ||
                lw.attn.wo_ud.shape() != mx::Shape{d, config.q_dim()} ||
                lw.attn.q_l2_clip_scale.shape() != mx::Shape{config.num_attention_heads, config.head_dim} ||
                lw.attn.rel_l2_clip_scale.shape() != mx::Shape{config.num_attention_heads, config.d_rel} ||
                lw.attn.rel_logits_proj.shape() != mx::Shape{config.d_rel, config.rel_extent} ||
                lw.attn.rel_logits_proj_t.shape() != mx::Shape{config.rel_extent, config.d_rel} ||
                (lw.attn.packed_q_projection && lw.attn.packed_q_projection->shape() != mx::Shape{
                    2 * config.q_dim() + config.rel_proj_in_dim() + config.num_attention_heads +
                        (lw.attn.packed_kv ? 2 * config.kv_dim() : 0), d}) ||
                (lw.attn.packed_k_dynamic && lw.attn.packed_k_dynamic->shape() != dynamic_shape) ||
                (lw.attn.packed_v_dynamic && lw.attn.packed_v_dynamic->shape() != dynamic_shape)) {
                throw std::invalid_argument("missing or mismatched Inkling2 attention weights");
            }
            if (config.is_core_physical_layer(l)) {
                auto valid_mc = [&](const MessageControllerWeights& mc) {
                    return mc.down_weight.shape() == mx::Shape{config.gate_rank, 2 * d} &&
                           mc.gain_weight.shape() == mx::Shape{d, config.gate_rank} &&
                           mc.forget_weight.shape() == mx::Shape{d, config.gate_rank} &&
                           (!mc.forget_gain || mc.forget_gain->shape() == mx::Shape{2 * d, config.gate_rank});
                };
                if (!lw.controllers || !valid_mc(lw.controllers->attn) ||
                    !valid_mc(lw.controllers->k) || !valid_mc(lw.controllers->v) ||
                    !valid_mc(lw.controllers->mlp)) {
                    throw std::invalid_argument("missing or mismatched Inkling2 core layer controllers");
                }
            }
            if (lw.moe.gate_weight.shape() != mx::Shape{config.n_routed_experts, d} ||
                lw.moe.gate_bias.shape() != mx::Shape{config.n_routed_experts} ||
                !lw.moe.w13.loaded() || !lw.moe.w2.loaded()) {
                throw std::invalid_argument("missing or mismatched Inkling2 MoE weights");
            }
        }
        if (config.has_mtp) {
            if (!mtp || mtp->layers.size() != static_cast<size_t>(config.mtp_num_layers) ||
                mtp->fuse_weight.shape() != mx::Shape{4, 4} ||
                mtp->mask_embed.shape() != mx::Shape{d} ||
                mtp->norm.shape() != mx::Shape{d} ||
                mtp->markov_dflare_norm.shape() != mx::Shape{d} ||
                mtp->markov_w1.ndim() != 2 || mtp->markov_w1.shape(1) != config.mtp_markov_rank ||
                mtp->markov_rnn_proj_weight.shape() != mx::Shape{3 * config.mtp_markov_rank, 2 * config.mtp_markov_rank + 2 * d} ||
                mtp->markov_rnn_proj_bias.shape() != mx::Shape{3 * config.mtp_markov_rank} ||
                mtp->markov_hidden_out_weight.shape() != mx::Shape{d, config.mtp_markov_rank} ||
                mtp->markov_hidden_out_bias.shape() != mx::Shape{d} ||
                mtp->fold_w.shape() != mx::Shape{config.unpadded_vocab_size, config.mtp_markov_rank} ||
                mtp->fold_b.shape() != mx::Shape{config.unpadded_vocab_size}) {
                throw std::invalid_argument("missing or mismatched Inkling2 MTP top-level or Markov weights");
            }
            for (const auto& ml : mtp->layers) {
                if (ml.dflare_norm.shape() != mx::Shape{d} ||
                    ml.input_layernorm.shape() != mx::Shape{d} ||
                    ml.post_attention_layernorm.shape() != mx::Shape{d} ||
                    ml.q_proj.shape() != mx::Shape{config.q_dim(), d} ||
                    ml.k_proj.shape() != mx::Shape{config.kv_dim(), d} ||
                    ml.v_proj.shape() != mx::Shape{config.kv_dim(), d} ||
                    ml.k_proj_ctx.shape() != mx::Shape{config.kv_dim(), d} ||
                    ml.v_proj_ctx.shape() != mx::Shape{config.kv_dim(), d} ||
                    ml.o_proj.shape() != mx::Shape{d, config.q_dim()} ||
                    ml.q_norm.shape() != mx::Shape{config.head_dim} ||
                    ml.k_norm.shape() != mx::Shape{config.head_dim} ||
                    ml.k_norm_ctx.shape() != mx::Shape{config.head_dim} ||
                    ml.gate_proj.shape() != mx::Shape{config.mtp_intermediate_size, d} ||
                    ml.up_proj.shape() != mx::Shape{config.mtp_intermediate_size, d} ||
                    ml.down_proj.shape() != mx::Shape{d, config.mtp_intermediate_size}) {
                    throw std::invalid_argument("missing or mismatched Inkling2 MTP layer weights");
                }
            }
        }
    }
};

// C ABI tensor descriptor mirroring native/bailing_load.hpp.
struct TensorView {
    const void* data;
    size_t bytes;
    const int32_t* dims;
    size_t rank;
    uint32_t dtype;  // 0=bf16, 1=f32, 2=u8/f8_e4m3, 3=u32, 4=f16

    Array copy() const {
        mx::Dtype type = mx::float32;
        switch (dtype) {
            case 0: type = mx::bfloat16; break;
            case 1: type = mx::float32; break;
            case 2: type = mx::uint8; break;
            case 3: type = mx::uint32; break;
            case 4: type = mx::float16; break;
            default: throw std::invalid_argument("invalid Inkling2 tensor dtype");
        }
        if (!data || !dims || rank == 0 || rank > 4) {
            throw std::invalid_argument("invalid Inkling2 tensor descriptor");
        }
        size_t size = type.size();
        for (size_t i = 0; i < rank; ++i) {
            if (dims[i] <= 0 || size > bytes / static_cast<size_t>(dims[i])) {
                throw std::invalid_argument("invalid Inkling2 tensor shape");
            }
            size *= static_cast<size_t>(dims[i]);
        }
        if (size != bytes) {
            throw std::invalid_argument("invalid Inkling2 tensor byte size");
        }
        Array out(mx::allocator::malloc(bytes), mx::Shape(dims, dims + rank), type);
        std::memcpy(out.data<uint8_t>(), data, bytes);
        return out;
    }
};

struct NativeConfig {
    int32_t vocab_size;
    int32_t unpadded_vocab_size;
    int32_t hidden_size;
    int32_t num_hidden_layers;
    int32_t max_position_embeddings;
    int32_t num_attention_heads;
    int32_t num_key_value_heads;
    int32_t head_dim;
    int32_t sliding_window_size;
    int32_t swa_ring_slack;
    int32_t sconv_kernel_size;
    int32_t d_rel;
    int32_t rel_extent;
    int32_t log_scaling_n_floor;
    int32_t n_layers_per_attn_res_block;
    int32_t core_start;
    int32_t core_end;
    int32_t num_passes;
    int32_t gate_rank;
    int32_t n_routed_experts;
    int32_t num_experts_per_tok;
    int32_t intermediate_size;
    int32_t nvfp4_layer_count;
    int32_t kv_page_rows;
    int32_t has_mtp;
    int32_t mtp_num_layers;
    int32_t mtp_intermediate_size;
    int32_t mtp_block_size;
    int32_t mtp_markov_rank;
    int32_t mtp_target_layer_ids[4];
    float rms_norm_eps;
    float final_logit_softcapping;
    float qk_l2_clip_threshold;
    float rel_l2_clip_threshold;
    float log_scaling_alpha;
    float route_scale;
    float mlp_gate_softcap;
    float mlp_up_softcap;
    float mtp_rope_theta;

    Inkling2Config config() const {
        Inkling2Config c;
        c.vocab_size = vocab_size;
        c.unpadded_vocab_size = unpadded_vocab_size;
        c.hidden_size = hidden_size;
        c.num_hidden_layers = num_hidden_layers;
        c.max_position_embeddings = max_position_embeddings;
        c.num_attention_heads = num_attention_heads;
        c.num_key_value_heads = num_key_value_heads;
        c.head_dim = head_dim;
        c.sliding_window_size = sliding_window_size;
        c.swa_ring_slack = swa_ring_slack > 0 ? swa_ring_slack : kDefaultSwaRingSlack;
        c.sconv_kernel_size = sconv_kernel_size;
        c.d_rel = d_rel;
        c.rel_extent = rel_extent;
        c.log_scaling_n_floor = log_scaling_n_floor;
        c.n_layers_per_attn_res_block = n_layers_per_attn_res_block;
        c.core_start = core_start;
        c.core_end = core_end;
        c.num_passes = num_passes;
        c.gate_rank = gate_rank;
        c.n_routed_experts = n_routed_experts;
        c.num_experts_per_tok = num_experts_per_tok;
        c.intermediate_size = intermediate_size;
        c.nvfp4_layer_count = nvfp4_layer_count;
        c.kv_page_rows = kv_page_rows > 0 ? kv_page_rows : kDefaultKvPageRows;
        c.has_mtp = has_mtp != 0;
        c.mtp_num_layers = mtp_num_layers;
        c.mtp_intermediate_size = mtp_intermediate_size;
        c.mtp_block_size = mtp_block_size;
        c.mtp_markov_rank = mtp_markov_rank;
        for (int i = 0; i < 4; ++i) {
            c.mtp_target_layer_ids[static_cast<size_t>(i)] = mtp_target_layer_ids[i];
        }
        c.rms_norm_eps = rms_norm_eps;
        c.final_logit_softcapping = final_logit_softcapping;
        c.qk_l2_clip_threshold = qk_l2_clip_threshold;
        c.rel_l2_clip_threshold = rel_l2_clip_threshold;
        c.log_scaling_alpha = log_scaling_alpha;
        c.route_scale = route_scale;
        c.mlp_gate_softcap = mlp_gate_softcap;
        c.mlp_up_softcap = mlp_up_softcap;
        c.mtp_rope_theta = mtp_rope_theta;
        return c;
    }
};

// Returns false if a visual tensor was intentionally skipped.
inline bool load_tensor(Inkling2Model& model, std::string_view full_name, const TensorView& tv) {
    if (full_name.starts_with("model.visual.")) {
        return false;
    }
    constexpr std::string_view kLlmPrefix = "model.llm.";
    std::string_view name = full_name.starts_with(kLlmPrefix)
        ? full_name.substr(kLlmPrefix.size())
        : full_name;

    const auto& c = model.config;
    auto expect = [&](Array& dst, const mx::Shape& shape, mx::Dtype dtype) {
        Array arr = tv.copy();
        if (arr.shape() != shape || arr.dtype() != dtype) {
            throw std::invalid_argument("Inkling2 tensor shape or dtype mismatch: " +
                                        std::string(full_name));
        }
        dst = std::move(arr);
    };

    if (name == "embed.weight") {
        expect(model.embed, {c.vocab_size, c.hidden_size}, mx::bfloat16);
        return true;
    }
    if (name == "embed_norm.weight") {
        expect(model.embed_norm, {c.hidden_size}, mx::bfloat16);
        return true;
    }
    if (name == "norm.weight") {
        expect(model.norm, {c.hidden_size}, mx::bfloat16);
        return true;
    }
    if (name == "unembed.weight") {
        Array arr = tv.copy();
        if (arr.dtype() != mx::bfloat16 ||
            (arr.shape() != mx::Shape{c.vocab_size, c.hidden_size} &&
             arr.shape() != mx::Shape{c.unpadded_vocab_size, c.hidden_size})) {
            throw std::invalid_argument("invalid Inkling2 unembed.weight");
        }
        if (arr.shape(0) > c.unpadded_vocab_size) {
            arr = mx::contiguous(mx::slice(arr, {0, 0}, {c.unpadded_vocab_size, c.hidden_size}));
            mx::eval(arr);
        }
        model.unembed = std::move(arr);
        model.pack_unembed_on_finish = true;
        return true;
    }
    if (name == "attn_res.output_query") {
        expect(model.attn_res_output_query, {c.hidden_size}, mx::float32);
        return true;
    }
    if (name == "middle_cycle_cross_pass_queries") {
        expect(model.middle_cycle_cross_pass_queries, {2 * c.core_len(), c.hidden_size}, mx::float32);
        return true;
    }
    if (name == "middle_cycle_cross_pass_kv_queries") {
        expect(model.middle_cycle_cross_pass_kv_queries, {2 * c.core_len(), c.hidden_size}, mx::float32);
        return true;
    }
    if (name.starts_with("attn_res.attn_queries.")) {
        const int idx = std::stoi(std::string(name.substr(22)));
        const int phys_layer = idx + 1;
        const mx::Shape expected = c.is_global_physical_layer(phys_layer)
            ? mx::Shape{3, c.hidden_size} : mx::Shape{c.hidden_size};
        expect(model.attn_res_attn_queries.at(static_cast<size_t>(idx)), expected, mx::float32);
        return true;
    }
    if (name.starts_with("attn_res.mlp_queries.")) {
        const int idx = std::stoi(std::string(name.substr(21)));
        expect(model.attn_res_mlp_queries.at(static_cast<size_t>(idx)), {c.hidden_size}, mx::float32);
        return true;
    }
    if (name.starts_with("layers.")) {
        const auto rest = name.substr(7);
        const size_t dot = rest.find('.');
        if (dot == std::string_view::npos) {
            throw std::invalid_argument("malformed Inkling2 layer tensor: " + std::string(full_name));
        }
        const int l = std::stoi(std::string(rest.substr(0, dot)));
        const std::string_view sub = rest.substr(dot + 1);
        auto& lw = model.layers.at(static_cast<size_t>(l));
        const bool global = c.is_global_physical_layer(l);

        if (sub == "attn_norm.weight") {
            Array tmp(0.0f);
            expect(tmp, {c.hidden_size}, mx::bfloat16);
            lw.attn_norm = std::move(tmp);
            return true;
        }
        if (sub == "q_input_norm.weight") {
            Array tmp(0.0f);
            expect(tmp, {c.hidden_size}, mx::bfloat16);
            lw.q_input_norm = std::move(tmp);
            return true;
        }
        if (sub == "k_input_norm.weight") {
            Array tmp(0.0f);
            expect(tmp, {c.hidden_size}, mx::bfloat16);
            lw.k_input_norm = std::move(tmp);
            return true;
        }
        if (sub == "v_input_norm.weight") {
            Array tmp(0.0f);
            expect(tmp, {c.hidden_size}, mx::bfloat16);
            lw.v_input_norm = std::move(tmp);
            return true;
        }
        if (sub == "mlp_norm.weight") {
            expect(lw.mlp_norm, {c.hidden_size}, mx::bfloat16);
            return true;
        }
        if (sub == "attn_sconv.weight") {
            expect(lw.attn_sconv.weight, {c.hidden_size, 1, c.sconv_kernel_size}, mx::bfloat16);
            return true;
        }
        if (sub == "mlp_sconv.weight") {
            expect(lw.mlp_sconv.weight, {c.hidden_size, 1, c.sconv_kernel_size}, mx::bfloat16);
            return true;
        }
        if (sub == "attn.wq_du.weight") {
            expect(lw.attn.wq_du, {c.q_dim(), c.hidden_size}, mx::bfloat16);
            lw.attn.clear_pack();
            return true;
        }
        if (sub == "attn.wk_dv.weight") {
            expect(lw.attn.wk_dv, {c.kv_dim(), c.hidden_size}, mx::bfloat16);
            lw.attn.clear_pack();
            return true;
        }
        if (sub == "attn.wv_dv.weight") {
            expect(lw.attn.wv_dv, {c.kv_dim(), c.hidden_size}, mx::bfloat16);
            lw.attn.clear_pack();
            return true;
        }
        if (sub == "attn.wr_du.weight") {
            expect(lw.attn.wr_du, {c.rel_proj_in_dim(), c.hidden_size}, mx::bfloat16);
            lw.attn.clear_pack();
            return true;
        }
        if (sub == "attn.gate_attn.weight") {
            expect(lw.attn.gate_attn, {c.q_dim(), c.hidden_size}, mx::bfloat16);
            lw.attn.clear_pack();
            return true;
        }
        if (sub == "attn.attn_sink_proj.weight") {
            expect(lw.attn.attn_sink_proj, {c.num_attention_heads, c.hidden_size}, mx::bfloat16);
            lw.attn.clear_pack();
            return true;
        }
        if (sub == "attn.wo_ud.weight") {
            expect(lw.attn.wo_ud, {c.hidden_size, c.q_dim()}, mx::bfloat16);
            return true;
        }
        if (sub == "attn.q_l2_clip.scale") {
            expect(lw.attn.q_l2_clip_scale, {c.num_attention_heads, c.head_dim}, mx::bfloat16);
            return true;
        }
        if (sub == "attn.rel_l2_clip.scale") {
            expect(lw.attn.rel_l2_clip_scale, {c.num_attention_heads, c.d_rel}, mx::bfloat16);
            return true;
        }
        if (sub == "attn.rel_logits_proj.proj") {
            expect(lw.attn.rel_logits_proj, {c.d_rel, c.rel_extent}, mx::bfloat16);
            return true;
        }
        if (!global && sub == "attn.k_sconv.weight") {
            expect(lw.attn.k_sconv_static->weight, {c.kv_dim(), 1, c.sconv_kernel_size}, mx::bfloat16);
            return true;
        }
        if (!global && sub == "attn.v_sconv.weight") {
            expect(lw.attn.v_sconv_static->weight, {c.kv_dim(), 1, c.sconv_kernel_size}, mx::bfloat16);
            return true;
        }
        if (global && sub == "attn.k_sconv.static_w") {
            expect(lw.attn.k_sconv_dynamic->static_w, {c.sconv_kernel_size, c.kv_dim()}, mx::bfloat16);
            return true;
        }
        if (global && sub == "attn.k_sconv.weight_proj") {
            expect(lw.attn.k_sconv_dynamic->weight_proj,
                   {c.num_key_value_heads * c.sconv_kernel_size, c.hidden_size}, mx::bfloat16);
            lw.attn.clear_pack();
            return true;
        }
        if (global && sub == "attn.v_sconv.static_w") {
            expect(lw.attn.v_sconv_dynamic->static_w, {c.sconv_kernel_size, c.kv_dim()}, mx::bfloat16);
            return true;
        }
        if (global && sub == "attn.v_sconv.weight_proj") {
            expect(lw.attn.v_sconv_dynamic->weight_proj,
                   {c.num_key_value_heads * c.sconv_kernel_size, c.hidden_size}, mx::bfloat16);
            lw.attn.clear_pack();
            return true;
        }
        if (sub == "mlp.gate.weight") {
            expect(lw.moe.gate_weight, {c.n_routed_experts, c.hidden_size}, mx::bfloat16);
            return true;
        }
        if (sub == "mlp.gate.bias") {
            expect(lw.moe.gate_bias, {c.n_routed_experts}, mx::float32);
            return true;
        }
        if (sub.starts_with("controllers.") && lw.controllers) {
            const auto crest = sub.substr(12);
            const size_t cdot = crest.find('.');
            if (cdot == std::string_view::npos) {
                throw std::invalid_argument("malformed Inkling2 controller tensor: " + std::string(full_name));
            }
            const auto which = crest.substr(0, cdot);
            const auto field = crest.substr(cdot + 1);
            MessageControllerWeights* mc = nullptr;
            if (which == "attn") mc = &lw.controllers->attn;
            else if (which == "k") mc = &lw.controllers->k;
            else if (which == "v") mc = &lw.controllers->v;
            else if (which == "mlp") mc = &lw.controllers->mlp;
            if (mc) {
                if (field == "down_weight") {
                    expect(mc->down_weight, {c.gate_rank, 2 * c.hidden_size}, mx::bfloat16);
                    return true;
                }
                if (field == "gain_weight") {
                    expect(mc->gain_weight, {c.hidden_size, c.gate_rank}, mx::bfloat16);
                    mc->forget_gain.reset();
                    return true;
                }
                if (field == "forget_weight") {
                    expect(mc->forget_weight, {c.hidden_size, c.gate_rank}, mx::bfloat16);
                    mc->forget_gain.reset();
                    return true;
                }
            }
        }
    }
    throw std::invalid_argument("unknown Inkling2 tensor: " + std::string(full_name));
}

inline void load_expert_nvfp4(Inkling2Model& model, int layer, int projection,
                              const TensorView& weight_u8, const TensorView& scales_u8,
                              const TensorView& amax_f32, float outer_scale_denominator) {
    auto& moe = model.layers.at(static_cast<size_t>(layer)).moe;
    ExpertBank bank = ExpertBank::make_nvfp4(
        weight_u8.copy(), scales_u8.copy(), amax_f32.copy(), outer_scale_denominator);
    if (projection == 0) {
        moe.w13 = std::move(bank);
    } else if (projection == 1) {
        moe.w2 = std::move(bank);
    } else {
        throw std::invalid_argument("invalid Inkling2 expert projection index");
    }
}

inline void load_expert_mxfp8(Inkling2Model& model, int layer, int projection,
                              const TensorView& weight_u8, const TensorView& scales_u8) {
    auto& moe = model.layers.at(static_cast<size_t>(layer)).moe;
    ExpertBank bank = ExpertBank::make_mxfp8(weight_u8.copy(), scales_u8.copy());
    if (projection == 0) {
        moe.w13 = std::move(bank);
    } else if (projection == 1) {
        moe.w2 = std::move(bank);
    } else {
        throw std::invalid_argument("invalid Inkling2 expert projection index");
    }
}

inline void load_mtp_tensor(Inkling2Model& model, std::string_view name, const TensorView& tv) {
    if (!model.mtp) {
        throw std::invalid_argument("Inkling2 model has MTP disabled");
    }
    auto& m = *model.mtp;
    const auto& c = model.config;
    auto expect = [&](Array& dst, const mx::Shape& shape) {
        Array arr = tv.copy();
        if (arr.shape() != shape || arr.dtype() != mx::bfloat16) {
            throw std::invalid_argument("Inkling2 MTP tensor mismatch: " + std::string(name));
        }
        dst = std::move(arr);
    };
    if (name == "fuse_weight") { expect(m.fuse_weight, {4, 4}); return; }
    if (name == "mask_embed") { expect(m.mask_embed, {c.hidden_size}); return; }
    if (name == "norm.weight") { expect(m.norm, {c.hidden_size}); return; }
    if (name == "markov_head.dflare_norm.weight") { expect(m.markov_dflare_norm, {c.hidden_size}); return; }
    if (name == "markov_head.markov_w1.weight") {
        Array arr = tv.copy();
        if (arr.dtype() != mx::bfloat16 || arr.ndim() != 2 || arr.shape(1) != c.mtp_markov_rank ||
            (arr.shape(0) != c.vocab_size && arr.shape(0) != c.unpadded_vocab_size)) {
            throw std::invalid_argument("invalid Inkling2 markov_w1.weight");
        }
        m.markov_w1 = std::move(arr);
        return;
    }
    if (name == "markov_head.rnn_proj.weight") {
        expect(m.markov_rnn_proj_weight, {3 * c.mtp_markov_rank, 2 * c.mtp_markov_rank + 2 * c.hidden_size});
        return;
    }
    if (name == "markov_head.rnn_proj.bias") {
        expect(m.markov_rnn_proj_bias, {3 * c.mtp_markov_rank});
        return;
    }
    if (name == "markov_head.hidden_out.weight") {
        expect(m.markov_hidden_out_weight, {c.hidden_size, c.mtp_markov_rank});
        return;
    }
    if (name == "markov_head.hidden_out.bias") {
        expect(m.markov_hidden_out_bias, {c.hidden_size});
        return;
    }
    if (name.starts_with("layers.")) {
        const auto rest = name.substr(7);
        const size_t dot = rest.find('.');
        if (dot == std::string_view::npos) {
            throw std::invalid_argument("malformed Inkling2 MTP layer tensor: " + std::string(name));
        }
        const int idx = std::stoi(std::string(rest.substr(0, dot)));
        const auto sub = rest.substr(dot + 1);
        auto& ml = m.layers.at(static_cast<size_t>(idx));
        if (sub == "dflare_norm.weight") { expect(ml.dflare_norm, {c.hidden_size}); return; }
        if (sub == "input_layernorm.weight") { expect(ml.input_layernorm, {c.hidden_size}); return; }
        if (sub == "post_attention_layernorm.weight") { expect(ml.post_attention_layernorm, {c.hidden_size}); return; }
        if (sub == "self_attn.q_proj.weight") { expect(ml.q_proj, {c.q_dim(), c.hidden_size}); return; }
        if (sub == "self_attn.k_proj.weight") { expect(ml.k_proj, {c.kv_dim(), c.hidden_size}); return; }
        if (sub == "self_attn.v_proj.weight") { expect(ml.v_proj, {c.kv_dim(), c.hidden_size}); return; }
        if (sub == "self_attn.k_proj_ctx.weight") { expect(ml.k_proj_ctx, {c.kv_dim(), c.hidden_size}); return; }
        if (sub == "self_attn.v_proj_ctx.weight") { expect(ml.v_proj_ctx, {c.kv_dim(), c.hidden_size}); return; }
        if (sub == "self_attn.o_proj.weight") { expect(ml.o_proj, {c.hidden_size, c.q_dim()}); return; }
        if (sub == "self_attn.q_norm.weight") { expect(ml.q_norm, {c.head_dim}); return; }
        if (sub == "self_attn.k_norm.weight") { expect(ml.k_norm, {c.head_dim}); return; }
        if (sub == "self_attn.k_norm_ctx.weight") { expect(ml.k_norm_ctx, {c.head_dim}); return; }
        if (sub == "mlp.gate_proj.weight") { expect(ml.gate_proj, {c.mtp_intermediate_size, c.hidden_size}); return; }
        if (sub == "mlp.up_proj.weight") { expect(ml.up_proj, {c.mtp_intermediate_size, c.hidden_size}); return; }
        if (sub == "mlp.down_proj.weight") { expect(ml.down_proj, {c.hidden_size, c.mtp_intermediate_size}); return; }
    }
    throw std::invalid_argument("unknown Inkling2 MTP tensor: " + std::string(name));
}

inline void load_unembed_from_fd(Inkling2Model& model, int fd, uint64_t byte_offset) {
    if (model.packed_unembed || model.unembed.ndim() != 0) {
        throw std::invalid_argument("Inkling2 model cannot accept another unembed.weight");
    }
    constexpr const char* label = "model.llm.unembed.weight";
    const int n = model.config.unpadded_vocab_size;
    const int k = model.config.hidden_size;
    const size_t dense_bytes = unembed_fd_nbytes(byte_offset, n, k);
    const size_t row_bytes = size_t(k) * sizeof(uint16_t);
    std::optional<std::pair<Array, Array>> fold;
    if (model.mtp && model.mtp->markov_hidden_out_weight.ndim() == 2) {
        const auto& mtp = *model.mtp;
        if (mtp.markov_hidden_out_bias.ndim() != 1) {
            throw std::invalid_argument("missing Inkling2 MTP hidden_out.bias");
        }
        fold = fold_mtp_readout_from_fd(
            fd, byte_offset, n, k, mtp.markov_hidden_out_weight, mtp.markov_hidden_out_bias);
        mx::synchronize();
        mx::clear_cache();
    }
    if (auto packed = pack_unembed_from_fd(fd, byte_offset, n, k, label)) {
        model.packed_unembed = std::move(packed);
        model.prewarm_packed_unembed_on_finish = true;
    } else {
        mx::clear_cache();
        PinnedFdReader reader(fd, label, /*force_nocache=*/true);
        Array dense(mx::allocator::malloc(dense_bytes), {n, k}, mx::bfloat16);
        for (int start = 0; start < n;) {
            const int rows = std::min(packed_head::kPackTileRows, n - start);
            const size_t offset = size_t(start) * row_bytes;
            reader.read(dense.data<char>() + offset, size_t(rows) * row_bytes, byte_offset + offset);
            start += rows;
        }
        model.unembed = std::move(dense);
    }
    if (fold) std::tie(model.mtp->fold_w, model.mtp->fold_b) = std::move(*fold);
}

}  // namespace vf::inkling2
