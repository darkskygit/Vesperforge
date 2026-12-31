#pragma once

// Clean-room generic 5-layer DFlash2 block-diffusion speculative draft runtime.
//
// On the GPU the draft step reads its context in place: all layers share one KV ring
// [layers, 2, kv_heads, ring_capacity, head_dim], a commit writes new rows with one fused
// k_norm + RoPE + layout kernel and one slice_update per contiguous ring span, attention
// reads the ring slots and the block keys directly with the sliding-window and causal
// predicates on integer positions, and the top-k candidates come straight from the
// lm_head logits in two passes. The stock MLX graph stays as the CPU path and as the test
// reference. A sampled draft (temperature > 0) draws each candidate with the same
// position-keyed Gumbel noise as the target readout (`sampling_readout.hpp`), so a
// verifier that samples each row with that readout emits exactly the tokens of a plain
// sampled decode.

#include "metal_kernel.hpp"
#include "sampling_readout.hpp"
#include "stream_sync.hpp"
#include <mlx/mlx.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>
namespace vf::dflash2 {
namespace mx = mlx::core;
using Array = mx::array;
enum class TapAdapter : uint8_t { SingleStreamPostLayer = 0, NextLayerHcAttnMixed = 1, PostLayerHcMean4 = 2, InklingUnrolled = 3 };
enum class DraftQuant : uint8_t { Bf16 = 0, Q8 = 1, Q4 = 2 };

struct DFlash2Config {
    int num_hidden_layers = 5, block_size = 8, hidden_size = 0, intermediate_size = 0;
    int num_attention_heads = 0, num_key_value_heads = 0, head_dim = 128, sliding_window = 2048;
    int conv_kernel_size = 2, conv_group_size = 16, selector_rank = 256, selector_top_k = 16;
    int vocab_size = 0, valid_vocab_size = 0, mask_token_id = 0, max_position_embeddings = 1048576;
    float rope_theta = 10000.0f, rms_norm_eps = 1e-6f, final_logit_softcapping = 0.0f;
    bool is_causal = false;
    std::vector<int> target_layer_ids;
    TapAdapter tap_adapter = TapAdapter::SingleStreamPostLayer;

    int q_dim() const { return num_attention_heads * head_dim; }
    int kv_dim() const { return num_key_value_heads * head_dim; }
    int conv_groups() const { return hidden_size / conv_group_size; }
    int conv_proj_dim() const { return 2 * conv_kernel_size * conv_groups(); }
    int tap_in_dim() const { return static_cast<int>(target_layer_ids.size()) * hidden_size; }
    int effective_valid_vocab_size() const { return valid_vocab_size > 0 ? valid_vocab_size : vocab_size; }

    void validate() const {
        const bool ok = num_hidden_layers > 0 && block_size >= 2 && hidden_size > 0 && intermediate_size > 0 &&
            num_attention_heads > 0 && num_key_value_heads > 0 && (num_attention_heads % num_key_value_heads) == 0 &&
            head_dim > 0 && (head_dim % 2) == 0 && sliding_window > 0 && max_position_embeddings > 0 &&
            conv_kernel_size == 2 && conv_group_size > 0 && (hidden_size % conv_group_size) == 0 &&
            selector_rank > 0 && selector_top_k > 0 && vocab_size > 0 && valid_vocab_size >= 0 && valid_vocab_size <= vocab_size &&
            mask_token_id >= 0 && mask_token_id < effective_valid_vocab_size() && std::isfinite(rope_theta) && rope_theta > 0.0f &&
            std::isfinite(rms_norm_eps) && rms_norm_eps > 0.0f && std::isfinite(final_logit_softcapping) && final_logit_softcapping >= 0.0f &&
            !target_layer_ids.empty() && std::all_of(target_layer_ids.begin(), target_layer_ids.end(), [](int lid) { return lid >= 0; });
        if (!ok) throw std::invalid_argument("DFlash2Config: invalid configuration");
    }
};

struct LinearProj {
    Array weight{0.0f}, scales{0.0f}, biases{0.0f};
    int bits = 16, group_size = 64, out_dim = 0, in_dim = 0;

    static LinearProj from_bf16(const Array& w, DraftQuant quant) {
        LinearProj p;
        p.out_dim = w.shape(0); p.in_dim = w.shape(1);
        if (quant == DraftQuant::Bf16) { p.weight = w; return p; }
        const int b = (quant == DraftQuant::Q4) ? 4 : 8;
        if ((p.in_dim % 64) != 0 || ((p.in_dim * b) % 32) != 0)
            throw std::invalid_argument("DFlash2 LinearProj: in_dim must align with 64-group quantization");
        auto q = mx::quantize(w, 64, b, "affine");
        mx::eval(q);
        p.bits = b; p.weight = std::move(q[0]); p.scales = std::move(q[1]); p.biases = std::move(q[2]);
        return p;
    }

    size_t nbytes() const { return out_dim == 0 ? 0 : (bits == 16 ? weight.nbytes() : weight.nbytes() + scales.nbytes() + biases.nbytes()); }

    Array project(const Array& x, bool exact_lanes = false) const {
        if (bits == 16) {
            Array xb = x.dtype() == weight.dtype() ? x : mx::astype(x, weight.dtype());
            Array y = exact_lanes
                ? mx::squeeze(mx::matmul(mx::expand_dims(xb, 1), mx::expand_dims(mx::transpose(weight), 0)), 1)
                : mx::matmul(xb, mx::transpose(weight));
            return y.dtype() == x.dtype() ? y : mx::astype(y, x.dtype());
        }
        Array xi = x.dtype() == scales.dtype() ? x : mx::astype(x, scales.dtype());
        Array y = exact_lanes
            ? mx::squeeze(mx::quantized_matmul(mx::expand_dims(xi, 1), mx::expand_dims(weight, 0),
                                               mx::expand_dims(scales, 0), mx::expand_dims(biases, 0),
                                               true, group_size, bits, "affine"), 1)
            : mx::quantized_matmul(xi, weight, scales, biases, true, group_size, bits, "affine");
        return y.dtype() == x.dtype() ? y : mx::astype(y, x.dtype());
    }
};

struct DFlash2LayerWeights {
    Array input_layernorm{0.0f}, attn_conv_base{0.0f}, attn_conv_kproj{0.0f};
    LinearProj q_proj, k_proj, v_proj, o_proj;
    Array q_norm{0.0f}, k_norm{0.0f}, post_attention_layernorm{0.0f};
    Array mlp_conv_base{0.0f}, mlp_conv_kproj{0.0f};
    LinearProj gate_proj, up_proj, down_proj;

    size_t nbytes() const {
        return input_layernorm.nbytes() + attn_conv_base.nbytes() + attn_conv_kproj.nbytes() +
               q_proj.nbytes() + k_proj.nbytes() + v_proj.nbytes() + o_proj.nbytes() +
               q_norm.nbytes() + k_norm.nbytes() + post_attention_layernorm.nbytes() +
               mlp_conv_base.nbytes() + mlp_conv_kproj.nbytes() +
               gate_proj.nbytes() + up_proj.nbytes() + down_proj.nbytes();
    }
};

struct DFlash2Weights {
    LinearProj fc;
    Array hidden_norm{0.0f}, norm{0.0f}, selector_hidden_proj{0.0f};
    Array predecessor_codebook{0.0f}, successor_codebook{0.0f};
    std::vector<DFlash2LayerWeights> layers;

    size_t resident_bytes() const {
        size_t total = fc.nbytes() + hidden_norm.nbytes() + norm.nbytes() +
                       selector_hidden_proj.nbytes() + predecessor_codebook.nbytes() + successor_codebook.nbytes();
        for (const auto& layer : layers) total += layer.nbytes();
        return total;
    }

    static DFlash2Weights load(const DFlash2Config& cfg, std::unordered_map<std::string, Array> tensors,
                               DraftQuant quant = DraftQuant::Bf16) {
        cfg.validate();
        if (tensors.size() != 6u + 15u * static_cast<size_t>(cfg.num_hidden_layers))
            throw std::invalid_argument("DFlash2Weights: unexpected tensor count");
        auto take = [&](const std::string& name, const mx::Shape& shape, bool materialize = true) -> Array {
            auto it = tensors.find(name);
            if (it == tensors.end()) throw std::invalid_argument("DFlash2Weights: missing " + name);
            Array a = std::move(it->second);
            tensors.erase(it);
            if (a.shape() != shape || (a.dtype() != mx::bfloat16 && a.dtype() != mx::float16 && a.dtype() != mx::float32))
                throw std::invalid_argument("DFlash2Weights: invalid shape or dtype for " + name);
            Array out = (a.dtype() == mx::bfloat16) ? a : mx::astype(a, mx::bfloat16);
            if (!out.flags().row_contiguous) out = mx::contiguous(out);
            if (materialize) mx::eval(out);
            return out;
        };
        auto lin = [&](const std::string& name, const mx::Shape& shape) {
            return LinearProj::from_bf16(take(name, shape, quant == DraftQuant::Bf16), quant);
        };
        const int D = cfg.hidden_size, I = cfg.intermediate_size;
        DFlash2Weights w;
        w.fc = lin("fc.weight", {D, cfg.tap_in_dim()});
        w.hidden_norm = take("hidden_norm.weight", {D});
        w.norm = take("norm.weight", {D});
        w.selector_hidden_proj = take("candidate_selector.hidden_projection.weight", {cfg.selector_rank, D});
        w.predecessor_codebook = take("candidate_selector.predecessor_codebook", {cfg.vocab_size, cfg.selector_rank});
        w.successor_codebook = take("candidate_selector.successor_codebook", {cfg.vocab_size, cfg.selector_rank});
        w.layers.resize(static_cast<size_t>(cfg.num_hidden_layers));
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            auto& lw = w.layers[static_cast<size_t>(l)];
            lw.input_layernorm = take(p + "input_layernorm.weight", {D});
            lw.attn_conv_base = take(p + "attention_conv.base_kernel", {2, cfg.conv_kernel_size, D});
            lw.attn_conv_kproj = take(p + "attention_conv.kernel_projection.weight", {cfg.conv_proj_dim(), D});
            lw.q_proj = lin(p + "self_attn.q_proj.weight", {cfg.q_dim(), D});
            lw.k_proj = lin(p + "self_attn.k_proj.weight", {cfg.kv_dim(), D});
            lw.v_proj = lin(p + "self_attn.v_proj.weight", {cfg.kv_dim(), D});
            lw.o_proj = lin(p + "self_attn.o_proj.weight", {D, cfg.q_dim()});
            lw.q_norm = take(p + "self_attn.q_norm.weight", {cfg.head_dim});
            lw.k_norm = take(p + "self_attn.k_norm.weight", {cfg.head_dim});
            lw.post_attention_layernorm = take(p + "post_attention_layernorm.weight", {D});
            lw.mlp_conv_base = take(p + "mlp_conv.base_kernel", {2, cfg.conv_kernel_size, D});
            lw.mlp_conv_kproj = take(p + "mlp_conv.kernel_projection.weight", {cfg.conv_proj_dim(), D});
            lw.gate_proj = lin(p + "mlp.gate_proj.weight", {I, D});
            lw.up_proj = lin(p + "mlp.up_proj.weight", {I, D});
            lw.down_proj = lin(p + "mlp.down_proj.weight", {D, I});
        }
        return w;
    }
};

inline Array grouped_conv_delta(const Array& u, const Array& kproj_bf16, const DFlash2Config& cfg,
                                bool exact_lanes = false) {
    Array ub = u.dtype() == kproj_bf16.dtype() ? u : mx::astype(u, kproj_bf16.dtype());
    Array y = exact_lanes
        ? mx::squeeze(mx::matmul(mx::expand_dims(ub, 1), mx::expand_dims(mx::transpose(kproj_bf16), 0)), 1)
        : mx::matmul(ub, mx::transpose(kproj_bf16));
    return mx::reshape(y, {u.shape(0), 2, cfg.conv_kernel_size, cfg.conv_groups()});
}

inline Array grouped_conv_apply(const Array& x, const Array& base_kernel, const Array& delta,
                                int branch, const DFlash2Config& cfg,
                                const std::optional<Array>& residual = std::nullopt,
                                int block_len = 0) {
    const int B = x.shape(0), D = cfg.hidden_size, G = cfg.conv_groups();
    if (B == 0) {
        return mx::zeros({0, D}, x.dtype());
    }
    const int eff_bl = (block_len > 0) ? block_len : B;
    if (mx::default_device() == mx::Device::gpu) {
        static const auto kernel = vf::metal_kernel(
            "vf_dflash2_grouped_conv", {"x", "base", "delta", "res", "dims"}, {"out"},
            R"metal(
            #pragma clang fp contract(off)
            const int B = dims[0], D = dims[1], G = dims[2], CGS = dims[3], branch = dims[4], has_res = dims[5], BL = dims[6];
            const int d = int(thread_position_in_grid.x), t = int(thread_position_in_grid.y);
            if (t >= B || d >= D) return;
            const size_t idx = size_t(t) * size_t(D) + size_t(d), kb = size_t(branch * 2) * size_t(D) + size_t(d);
            const size_t db = size_t(t * 2 + branch) * 2u * size_t(G) + size_t(d / CGS);
            float acc = (float(base[kb]) + float(delta[db])) * float(x[idx]);
            if ((t % BL) > 0) acc += (float(base[kb + size_t(D)]) + float(delta[db + size_t(G)])) * float(x[size_t(t - 1) * size_t(D) + size_t(d)]);
            if (has_res) acc += float(res[idx]);
            out[idx] = T(acc);
            )metal");
        const int32_t dims_buf[7] = {B, D, G, cfg.conv_group_size, branch, residual.has_value() ? 1 : 0, eff_bl};
        const int tg_x = std::min(256, D), gx = ((D + tg_x - 1) / tg_x) * tg_x;
        return kernel({x, base_kernel, delta, residual.value_or(x), Array(dims_buf, {7}, mx::int32)}, {{B, D}}, {x.dtype()},
                      {gx, B, 1}, {tg_x, 1, 1}, {{"T", x.dtype()}}, std::nullopt, false, {})[0];
    }
    if (eff_bl < B) {
        if ((B % eff_bl) != 0) {
            throw std::invalid_argument("grouped_conv_apply: rows must be a multiple of block_len");
        }
        const int lanes = B / eff_bl;
        std::vector<Array> parts;
        parts.reserve(static_cast<size_t>(lanes));
        for (int w = 0; w < lanes; ++w) {
            const int r0 = w * eff_bl, r1 = r0 + eff_bl;
            Array xw = mx::slice(x, {r0, 0}, {r1, D});
            Array dw = mx::slice(delta, {r0, 0, 0, 0}, {r1, 2, cfg.conv_kernel_size, G});
            std::optional<Array> rw = residual
                ? std::optional<Array>(mx::slice(*residual, {r0, 0}, {r1, D}))
                : std::nullopt;
            parts.push_back(grouped_conv_apply(xw, base_kernel, dw, branch, cfg, rw, 0));
        }
        return mx::concatenate(std::move(parts), 0);
    }
    Array xf = mx::astype(x, mx::float32), bf = mx::astype(base_kernel, mx::float32), df = mx::astype(delta, mx::float32);
    auto tap_w = [&](int tap) {
        Array bs = mx::reshape(mx::slice(bf, {branch, tap, 0}, {branch + 1, tap + 1, D}), {1, D});
        Array ds = mx::slice(df, {0, branch, tap, 0}, {B, branch + 1, tap + 1, G});
        return mx::add(bs, mx::reshape(mx::broadcast_to(mx::reshape(ds, {B, G, 1}), {B, G, cfg.conv_group_size}), {B, D}));
    };
    Array out = mx::multiply(tap_w(0), xf);
    if (B > 1) {
        Array prev = mx::concatenate({mx::zeros({1, D}, mx::float32), mx::slice(xf, {0, 0}, {B - 1, D})}, 0);
        out = mx::add(out, mx::multiply(tap_w(1), prev));
    }
    if (residual) out = mx::add(out, mx::astype(*residual, mx::float32));
    return mx::astype(out, x.dtype());
}

struct NeoXRoPE {
    std::vector<double> inv_d;
    Array inv_hi{0.0f}, inv_lo{0.0f};

    NeoXRoPE(float theta, int head_dim) : inv_d(static_cast<size_t>(head_dim / 2)) {
        const int half = head_dim / 2;
        std::vector<float> hi(half), lo(half);
        for (int i = 0; i < half; ++i) {
            const double v = 1.0 / std::pow(static_cast<double>(theta), static_cast<double>(2 * i) / head_dim);
            inv_d[i] = v;
            hi[i] = static_cast<float>(v);
            lo[i] = static_cast<float>(v - static_cast<double>(hi[i]));
        }
        inv_hi = Array(hi.data(), {half}, mx::float32);
        inv_lo = Array(lo.data(), {half}, mx::float32);
    }
};

inline Array apply_neox_rope_precise(const Array& x, const Array& positions_i32, const NeoXRoPE& rope) {
    const int rows = x.shape(0), heads = x.shape(1), head_dim = x.shape(2), half = head_dim / 2;
    if (mx::default_device() == mx::Device::gpu) {
        static const auto kernel = vf::metal_kernel(
            "vf_dflash2_neox_rope_precise", {"inp", "pos", "inv_hi", "inv_lo", "dims"}, {"out"},
            R"metal(
            #pragma clang fp contract(off)
            const int H = dims[0], D = dims[1], HALF = dims[2];
            const int idx = int(thread_position_in_grid.x), head = int(thread_position_in_grid.y), row = int(thread_position_in_grid.z);
            if (idx >= HALF) return;
            const float p = float(pos[row]), ih = inv_hi[idx], il = inv_lo[idx];
            const float p_hi = p * ih, p_lo = metal::fma(p, ih, -p_hi) + p * il;
            const float turns = metal::rint(p_hi * 0.15915494309189535f);
            const float angle = metal::fma(-turns, 6.2831854820251465f, p_hi) + (p_lo - turns * -1.7484555314695377e-7f);
            const float c = metal::precise::cos(angle), s = metal::precise::sin(angle);
            const size_t base = (size_t(row) * size_t(H) + size_t(head)) * size_t(D);
            const float x0 = float(inp[base + size_t(idx)]), x1 = float(inp[base + size_t(idx + HALF)]);
            out[base + size_t(idx)] = T(x0 * c - x1 * s);
            out[base + size_t(idx + HALF)] = T(x0 * s + x1 * c);
            )metal");
        const int32_t dims_buf[3] = {heads, head_dim, half};
        const int tg_x = std::min(128, half), gx = ((half + tg_x - 1) / tg_x) * tg_x;
        return kernel({x, positions_i32, rope.inv_hi, rope.inv_lo, Array(dims_buf, {3}, mx::int32)},
                      {x.shape()}, {x.dtype()}, {gx, heads, rows}, {tg_x, 1, 1},
                      {{"T", x.dtype()}}, std::nullopt, false, {})[0];
    }
    Array pos_c = mx::contiguous(positions_i32.dtype() == mx::int32 ? positions_i32 : mx::astype(positions_i32, mx::int32));
    mx::eval(pos_c);
    const int32_t* p_ptr = pos_c.data<int32_t>();
    std::vector<float> cv(static_cast<size_t>(rows) * half), sv(static_cast<size_t>(rows) * half);
    for (int r = 0; r < rows; ++r) {
        const double p = static_cast<double>(p_ptr[r]);
        for (int i = 0; i < half; ++i) {
            const double ang = p * rope.inv_d[static_cast<size_t>(i)];
            cv[static_cast<size_t>(r) * half + i] = static_cast<float>(std::cos(ang));
            sv[static_cast<size_t>(r) * half + i] = static_cast<float>(std::sin(ang));
        }
    }
    Array c(cv.data(), {rows, 1, half}, mx::float32), s(sv.data(), {rows, 1, half}, mx::float32), xf = mx::astype(x, mx::float32);
    Array x0 = mx::slice(xf, {0, 0, 0}, {rows, heads, half}), x1 = mx::slice(xf, {0, 0, half}, {rows, heads, head_dim});
    return mx::astype(mx::concatenate({mx::subtract(mx::multiply(x0, c), mx::multiply(x1, s)),
                                       mx::add(mx::multiply(x0, s), mx::multiply(x1, c))}, -1), x.dtype());
}

struct DFlash2Proposal { std::vector<uint32_t> draft_tokens; };

// Chooses one token per draft step among the top-k candidates. Greedy (temperature 0) takes
// the highest finite score with ties to the lower token ID. A sampled draft takes the
// argmax of (score - max) / T - log(-log u(seed, abs_pos + step, token)), the Gumbel key of
// `vf::sampling::reference_sample`, so it lands on the target draw whenever the draft and
// target orders agree.
inline DFlash2Proposal select_candidates(
    const Array& h_prop, const Array& cand_ids, const Array& cand_logits,
    uint32_t anchor_id, const DFlash2Config& cfg, const DFlash2Weights& weights,
    const sampling::Params& sample = {}, std::span<const Array> extra_eval = {},
    bool exact_lanes = false) {
    const float temperature = sample.temperature;
    if (!std::isfinite(temperature) || temperature < 0.0f) throw std::invalid_argument("select_candidates: invalid temperature");
    const int steps = h_prop.shape(0), top_k = cand_ids.shape(1), rank = cfg.selector_rank,
              valid_vocab = cfg.effective_valid_vocab_size();
    if (steps != cfg.block_size - 1 || cand_logits.shape() != cand_ids.shape() ||
        cand_ids.shape(0) != steps || h_prop.shape(1) != cfg.hidden_size) {
        throw std::invalid_argument("select_candidates: input shape mismatch");
    }
    Array hf = mx::astype(h_prop, mx::float32);
    Array proj_t = mx::transpose(mx::astype(weights.selector_hidden_proj, mx::float32));
    Array g_raw = exact_lanes
        ? mx::squeeze(mx::matmul(mx::expand_dims(hf, 1), mx::expand_dims(proj_t, 0)), 1)
        : mx::matmul(hf, proj_t);
    Array g_arr = mx::contiguous(std::move(g_raw));
    Array ids_i32 = mx::contiguous(cand_ids.dtype() == mx::int32 ? cand_ids : mx::astype(cand_ids, mx::int32));
    Array safe_ids = mx::clip(ids_i32, Array(0, mx::int32), Array(cfg.vocab_size - 1, mx::int32));
    Array logits_f32 = mx::contiguous(cand_logits.dtype() == mx::float32 ? cand_logits : mx::astype(cand_logits, mx::float32));
    Array b_all = mx::contiguous(mx::take(weights.successor_codebook, mx::reshape(safe_ids, {steps * top_k}), 0));
    std::vector<Array> roots{g_arr, ids_i32, logits_f32, b_all};
    roots.insert(roots.end(), extra_eval.begin(), extra_eval.end());
    mx::eval(std::move(roots));
    const float *g_ptr = g_arr.data<float>(), *u_ptr = logits_f32.data<float>(), cap = cfg.final_logit_softcapping;
    const int32_t* id_ptr = ids_i32.data<int32_t>();
    const mx::bfloat16_t *a_ptr = weights.predecessor_codebook.data<mx::bfloat16_t>(), *b_ptr = b_all.data<mx::bfloat16_t>();
    const bool stochastic = temperature > 0.0f;
    DFlash2Proposal prop;
    prop.draft_tokens.reserve(static_cast<size_t>(steps));
    std::vector<float> ag(static_cast<size_t>(rank)), scores(static_cast<size_t>(top_k));
    uint32_t prev_id = anchor_id;
    for (int e = 0; e < steps; ++e) {
        if (prev_id >= static_cast<uint32_t>(cfg.vocab_size)) throw std::out_of_range("select_candidates: id out of range");
        const mx::bfloat16_t* a_row = a_ptr + static_cast<size_t>(prev_id) * static_cast<size_t>(rank);
        const float* g_e = g_ptr + static_cast<size_t>(e) * static_cast<size_t>(rank);
        for (int r = 0; r < rank; ++r) ag[static_cast<size_t>(r)] = static_cast<float>(a_row[r]) * g_e[r];
        const int32_t* step_ids = id_ptr + static_cast<size_t>(e) * static_cast<size_t>(top_k);
        float max_s = -std::numeric_limits<float>::infinity();
        int best_j = -1;
        for (int j = 0; j < top_k; ++j) {
            const int flat = e * top_k + j;
            const int32_t cid = step_ids[j];
            if (cid < 0 || cid >= valid_vocab) { scores[static_cast<size_t>(j)] = -std::numeric_limits<float>::infinity(); continue; }
            const mx::bfloat16_t* b_row = b_ptr + static_cast<size_t>(flat) * static_cast<size_t>(rank);
            float dot = 0.0f;
            for (int r = 0; r < rank; ++r) dot += ag[static_cast<size_t>(r)] * static_cast<float>(b_row[r]);
            float s = u_ptr[flat] + dot;
            if (cap > 0.0f) s = cap * std::tanh(s / cap);
            scores[static_cast<size_t>(j)] = s;
            if (std::isfinite(s) && (best_j < 0 || s > max_s || (s == max_s && cid < step_ids[best_j]))) {
                max_s = s; best_j = j;
            }
        }
        if (best_j < 0) throw std::runtime_error("select_candidates: no finite valid candidate token in top_k");
        int chosen_j = best_j;
        if (stochastic) {
            const uint64_t abs_pos = sample.abs_pos + static_cast<uint64_t>(e);
            float best_g = 0.0f;
            chosen_j = -1;
            for (int j = 0; j < top_k; ++j) {
                const float s = scores[static_cast<size_t>(j)];
                if (!std::isfinite(s)) continue;
                const float g = sampling::gumbel_score(
                    s, max_s, temperature, sampling::uniform(sample.seed, abs_pos, static_cast<uint32_t>(step_ids[j])));
                if (chosen_j < 0 || g > best_g || (g == best_g && step_ids[j] < step_ids[chosen_j])) {
                    best_g = g; chosen_j = j;
                }
            }
        }
        prev_id = static_cast<uint32_t>(step_ids[chosen_j]);
        prop.draft_tokens.push_back(prev_id);
    }
    return prop;
}

inline std::vector<DFlash2Proposal> select_candidates_batch(
    const Array& h_prop, const Array& cand_ids, const Array& cand_logits,
    std::span<const uint32_t> anchor_ids, const DFlash2Config& cfg, const DFlash2Weights& weights,
    std::span<const sampling::Params> samples, std::span<const Array> extra_eval = {},
    bool exact_lanes = false) {
    const int W = static_cast<int>(anchor_ids.size());
    if (W == 0) return {};
    if (static_cast<int>(samples.size()) != W) {
        throw std::invalid_argument("select_candidates_batch: samples count mismatch");
    }
    for (int w = 0; w < W; ++w) {
        const float t = samples[static_cast<size_t>(w)].temperature;
        if (!std::isfinite(t) || t < 0.0f) {
            throw std::invalid_argument("select_candidates_batch: invalid temperature");
        }
    }
    const int steps = cfg.block_size - 1;
    const int total_steps = W * steps;
    const int top_k = cand_ids.shape(1), rank = cfg.selector_rank,
              valid_vocab = cfg.effective_valid_vocab_size();
    if (h_prop.ndim() != 2 || h_prop.shape(0) != total_steps || h_prop.shape(1) != cfg.hidden_size ||
        cand_ids.ndim() != 2 || cand_ids.shape(0) != total_steps || cand_logits.shape() != cand_ids.shape()) {
        throw std::invalid_argument("select_candidates_batch: input shape mismatch");
    }
    Array hf = mx::astype(h_prop, mx::float32);
    Array proj_t = mx::transpose(mx::astype(weights.selector_hidden_proj, mx::float32));
    Array g_raw = exact_lanes
        ? mx::squeeze(mx::matmul(mx::expand_dims(hf, 1), mx::expand_dims(proj_t, 0)), 1)
        : mx::matmul(hf, proj_t);
    Array g_arr = mx::contiguous(std::move(g_raw));
    Array ids_i32 = mx::contiguous(cand_ids.dtype() == mx::int32 ? cand_ids : mx::astype(cand_ids, mx::int32));
    Array safe_ids = mx::clip(ids_i32, Array(0, mx::int32), Array(cfg.vocab_size - 1, mx::int32));
    Array logits_f32 = mx::contiguous(cand_logits.dtype() == mx::float32 ? cand_logits : mx::astype(cand_logits, mx::float32));
    Array b_all = mx::contiguous(mx::take(weights.successor_codebook, mx::reshape(safe_ids, {total_steps * top_k}), 0));
    std::vector<Array> roots{g_arr, ids_i32, logits_f32, b_all};
    roots.insert(roots.end(), extra_eval.begin(), extra_eval.end());
    mx::eval(std::move(roots));
    const float *g_ptr = g_arr.data<float>(), *u_ptr = logits_f32.data<float>(), cap = cfg.final_logit_softcapping;
    const int32_t* id_ptr = ids_i32.data<int32_t>();
    const mx::bfloat16_t *a_ptr = weights.predecessor_codebook.data<mx::bfloat16_t>(), *b_ptr = b_all.data<mx::bfloat16_t>();
    std::vector<DFlash2Proposal> out(static_cast<size_t>(W));
    std::vector<float> ag(static_cast<size_t>(rank)), scores(static_cast<size_t>(top_k));
    for (int w = 0; w < W; ++w) {
        const auto& sample = samples[static_cast<size_t>(w)];
        const float temperature = sample.temperature;
        const bool stochastic = temperature > 0.0f;
        auto& prop = out[static_cast<size_t>(w)];
        prop.draft_tokens.reserve(static_cast<size_t>(steps));
        uint32_t prev_id = anchor_ids[static_cast<size_t>(w)];
        const int row_base = w * steps;
        for (int e = 0; e < steps; ++e) {
            if (prev_id >= static_cast<uint32_t>(cfg.vocab_size)) {
                throw std::out_of_range("select_candidates_batch: id out of range");
            }
            const int row = row_base + e;
            const mx::bfloat16_t* a_row = a_ptr + static_cast<size_t>(prev_id) * static_cast<size_t>(rank);
            const float* g_e = g_ptr + static_cast<size_t>(row) * static_cast<size_t>(rank);
            for (int r = 0; r < rank; ++r) ag[static_cast<size_t>(r)] = static_cast<float>(a_row[r]) * g_e[r];
            const int32_t* step_ids = id_ptr + static_cast<size_t>(row) * static_cast<size_t>(top_k);
            float max_s = -std::numeric_limits<float>::infinity();
            int best_j = -1;
            for (int j = 0; j < top_k; ++j) {
                const int flat = row * top_k + j;
                const int32_t cid = step_ids[j];
                if (cid < 0 || cid >= valid_vocab) {
                    scores[static_cast<size_t>(j)] = -std::numeric_limits<float>::infinity();
                    continue;
                }
                const mx::bfloat16_t* b_row = b_ptr + static_cast<size_t>(flat) * static_cast<size_t>(rank);
                float dot = 0.0f;
                for (int r = 0; r < rank; ++r) dot += ag[static_cast<size_t>(r)] * static_cast<float>(b_row[r]);
                float s = u_ptr[flat] + dot;
                if (cap > 0.0f) s = cap * std::tanh(s / cap);
                scores[static_cast<size_t>(j)] = s;
                if (std::isfinite(s) && (best_j < 0 || s > max_s || (s == max_s && cid < step_ids[best_j]))) {
                    max_s = s;
                    best_j = j;
                }
            }
            if (best_j < 0) {
                throw std::runtime_error("select_candidates_batch: no finite valid candidate token in top_k");
            }
            int chosen_j = best_j;
            if (stochastic) {
                const uint64_t abs_pos = sample.abs_pos + static_cast<uint64_t>(e);
                float best_g = 0.0f;
                chosen_j = -1;
                for (int j = 0; j < top_k; ++j) {
                    const float s = scores[static_cast<size_t>(j)];
                    if (!std::isfinite(s)) continue;
                    const float g = sampling::gumbel_score(
                        s, max_s, temperature,
                        sampling::uniform(sample.seed, abs_pos, static_cast<uint32_t>(step_ids[j])));
                    if (chosen_j < 0 || g > best_g || (g == best_g && step_ids[j] < step_ids[chosen_j])) {
                        best_g = g;
                        chosen_j = j;
                    }
                }
            }
            prev_id = static_cast<uint32_t>(step_ids[chosen_j]);
            prop.draft_tokens.push_back(prev_id);
        }
    }
    return out;
}

// Top-k candidates of each logits row over the first `valid_vocab` columns: [rows, k] token
// IDs and their FP32 logits. Stock MLX graph (argpartition over the FP32 row).
inline std::pair<Array, Array> top_candidates_reference(const Array& logits, int valid_vocab, int k) {
    const int rows = logits.shape(0);
    Array lf = logits.dtype() == mx::float32 ? logits : mx::astype(logits, mx::float32);
    if (valid_vocab < lf.shape(1)) lf = mx::slice(lf, {0, 0}, {rows, valid_vocab});
    Array ids = (k == valid_vocab)
        ? mx::broadcast_to(mx::reshape(mx::arange(valid_vocab, mx::int32), {1, k}), {rows, k})
        : mx::slice(mx::argpartition(mx::negative(lf), k - 1, -1), {0, 0}, {rows, k});
    return {ids, mx::take_along_axis(lf, ids, -1)};
}

namespace detail {
constexpr int topk_spans = 64;
constexpr int topk_threads = 256;
constexpr int topk_max_k = 64;

// Order: larger FP32 value first, ties to the lower token ID, NaN last. Each pass keeps a
// sorted list of K per thread and emits the K best of the threadgroup in K argmax rounds.
inline const char* topk_header() {
    return R"metal(
constant constexpr uint VF_DF2_TPG = 256;
constant constexpr uint VF_DF2_SPANS = 64;

inline bool vf_df2_better(uint ak, uint ai, uint bk, uint bi) {
    return ak > bk || (ak == bk && ai < bi);
}

inline uint vf_df2_key(float v) {
    const uint raw = as_type<uint>(v);
    const uint b = raw == 0x80000000u ? 0u : raw;
    if ((b & 0x7fffffffu) > 0x7f800000u) {
        return 0u;
    }
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

inline float vf_df2_value(uint k) {
    if (k == 0u) {
        return as_type<float>(0x7fc00000u);
    }
    return as_type<float>((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

template <int K>
struct VfDf2List {
    uint key[K];
    uint idx[K];
};

template <int K>
inline void vf_df2_clear(thread VfDf2List<K>& l) {
    for (int j = 0; j < K; ++j) {
        l.key[j] = 0u;
        l.idx[j] = 0xffffffffu;
    }
}

template <int K>
inline void vf_df2_insert(thread VfDf2List<K>& l, uint k, uint i) {
    if (!vf_df2_better(k, i, l.key[K - 1], l.idx[K - 1])) {
        return;
    }
    for (int j = 0; j < K; ++j) {
        if (vf_df2_better(k, i, l.key[j], l.idx[j])) {
            const uint tk = l.key[j];
            const uint ti = l.idx[j];
            l.key[j] = k;
            l.idx[j] = i;
            k = tk;
            i = ti;
        }
    }
}

template <int K>
inline void vf_df2_merge(thread VfDf2List<K>& l, threadgroup uint* sk, threadgroup uint* si,
                         threadgroup uint* rk, threadgroup uint* ri, uint tid) {
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    for (int r = 0; r < K; ++r) {
        uint bk = l.key[0];
        uint bi = l.idx[0];
        for (ushort o = 16; o > 0; o >>= 1) {
            const uint ok = simd_shuffle_xor(bk, o);
            const uint oi = simd_shuffle_xor(bi, o);
            if (vf_df2_better(ok, oi, bk, bi)) {
                bk = ok;
                bi = oi;
            }
        }
        if (lane == 0u) {
            sk[sg] = bk;
            si[sg] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            uint ck = lane < VF_DF2_TPG / 32u ? sk[lane] : 0u;
            uint ci = lane < VF_DF2_TPG / 32u ? si[lane] : 0xffffffffu;
            for (ushort o = 16; o > 0; o >>= 1) {
                const uint ok = simd_shuffle_xor(ck, o);
                const uint oi = simd_shuffle_xor(ci, o);
                if (vf_df2_better(ok, oi, ck, ci)) {
                    ck = ok;
                    ci = oi;
                }
            }
            if (lane == 0u) {
                rk[r] = ck;
                ri[r] = ci;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (l.key[0] == rk[r] && l.idx[0] == ri[r]) {
            for (int j = 0; j + 1 < K; ++j) {
                l.key[j] = l.key[j + 1];
                l.idx[j] = l.idx[j + 1];
            }
            l.key[K - 1] = 0u;
            l.idx[K - 1] = 0xffffffffu;
        }
    }
}
)metal";
}

inline const char* topk_span_source() {
    return R"metal(
    const uint span_id = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint V = uint(dims[0]);
    const size_t base = size_t(row) * size_t(dims[1]);
    const uint span = (V + VF_DF2_SPANS - 1u) / VF_DF2_SPANS;
    const uint begin = metal::min(V, span_id * span);
    const uint end = metal::min(V, begin + span);
    VfDf2List<K> list;
    vf_df2_clear(list);
    for (uint col = begin + tid; col < end; col += VF_DF2_TPG) {
        vf_df2_insert(list, vf_df2_key(float(inp[base + col])), col);
    }
    threadgroup uint sk[VF_DF2_TPG / 32u];
    threadgroup uint si[VF_DF2_TPG / 32u];
    threadgroup uint rk[K];
    threadgroup uint ri[K];
    vf_df2_merge(list, sk, si, rk, ri, tid);
    const size_t out = (size_t(row) * VF_DF2_SPANS + span_id) * uint(K);
    for (uint j = tid; j < uint(K); j += VF_DF2_TPG) {
        part_key[out + j] = rk[j];
        part_idx[out + j] = ri[j];
    }
    )metal";
}

inline const char* topk_merge_source() {
    return R"metal(
    const uint row = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const size_t src = size_t(row) * VF_DF2_SPANS * uint(K);
    VfDf2List<K> list;
    vf_df2_clear(list);
    for (uint c = tid; c < VF_DF2_SPANS * uint(K); c += VF_DF2_TPG) {
        vf_df2_insert(list, part_key[src + c], part_idx[src + c]);
    }
    threadgroup uint sk[VF_DF2_TPG / 32u];
    threadgroup uint si[VF_DF2_TPG / 32u];
    threadgroup uint rk[K];
    threadgroup uint ri[K];
    vf_df2_merge(list, sk, si, rk, ri, tid);
    for (uint j = tid; j < uint(K); j += VF_DF2_TPG) {
        ids[size_t(row) * uint(K) + j] = as_type<int>(ri[j]);
        // The ranking key merges both zeros. Read the chosen token's signed zero.
        vals[size_t(row) * uint(K) + j] = rk[j] == 0x80000000u
            ? float(inp[size_t(row) * size_t(dims[1]) + ri[j]])
            : vf_df2_value(rk[j]);
    }
    )metal";
}

constexpr int attend_simdgroups = 8;
constexpr int attend_sub = 64;
constexpr int attend_span = attend_simdgroups * attend_sub;

// Split-KV pass over the ring slots and the block keys of one layer. Key j counts back
// from the newest key, so a key keeps its split, simdgroup and order whatever the history
// length, and masked keys are skipped without touching the running sums.
inline const char* attend_source() {
    return R"metal(
    const int B = dims[0], HQ = dims[1], HKV = dims[2], CAP = dims[3], layer = dims[4];
    const int wc = dims[5], hist = dims[6], P = dims[7], window = dims[8], causal = dims[9], NS = dims[10];
    const int v_row_stride = dims[11], v_col_offset = dims[12];
    const int s = int(threadgroup_position_in_grid.x);
    const int h = int(threadgroup_position_in_grid.y);
    const int r = int(threadgroup_position_in_grid.z);
    const int tid = int(thread_position_in_threadgroup.x);
    const int lane = tid & 31;
    const int sg = tid >> 5;
    constexpr int PER = (D + 31) / 32;
    constexpr int SG = 8;
    constexpr int SUB = 64;
    const int total = hist + B;
    const int qp = P + r;
    const int kvh = h / (HQ / HKV);
    const float scale = fs[0];
    float qv[PER];
    float acc[PER];
    const size_t qb = (size_t(r) * size_t(HQ) + size_t(h)) * size_t(D);
    for (int i = 0; i < PER; ++i) {
        const int e = lane + 32 * i;
        qv[i] = e < D ? float(q[qb + size_t(e)]) * scale : 0.0f;
        acc[i] = 0.0f;
    }
    // The running max starts at the first unmasked key, so no infinity enters the fast-math
    // exp. An empty partial keeps l = 0 and m = 0 and the merges skip it.
    float m = 0.0f;
    float l = 0.0f;
    const size_t plane = size_t(CAP) * size_t(D);
    const size_t kbase = (size_t(layer) * 2 * size_t(HKV) + size_t(kvh)) * plane;
    const size_t vbase = kbase + size_t(HKV) * plane;
    const int first = (s * SG + sg) * SUB;
    const int last = metal::min(total, first + SUB);
    for (int jp = first; jp < last; ++jp) {
        const int j = total - 1 - jp;
        const bool from_ring = j < hist;
        int kp;
        size_t koff;
        size_t voff;
        if (from_ring) {
            int slot = wc - hist + j;
            if (slot < 0) {
                slot += CAP;
            }
            kp = rpos[slot];
            koff = kbase + size_t(slot) * size_t(D);
            voff = vbase + size_t(slot) * size_t(D);
        } else {
            const int b = j - hist;
            kp = P + b;
            koff = (size_t(b) * size_t(HKV) + size_t(kvh)) * size_t(D);
            voff = size_t(b) * size_t(v_row_stride) + size_t(v_col_offset) + size_t(kvh) * size_t(D);
        }
        const bool ok = kp >= 0 && (!from_ring || kp < P) && (qp - kp) < window &&
                        (causal != 0 ? kp <= qp : kp <= P + B - 1);
        if (!ok) {
            continue;
        }
        float dot = 0.0f;
        for (int i = 0; i < PER; ++i) {
            const int e = lane + 32 * i;
            if (e < D) {
                dot += qv[i] * (from_ring ? float(ring[koff + size_t(e)]) : float(kb[koff + size_t(e)]));
            }
        }
        dot = simd_sum(dot);
        const bool first_key = l == 0.0f;
        const float mn = first_key ? dot : metal::max(m, dot);
        const float a = first_key ? 0.0f : metal::exp(m - mn);
        const float w = first_key ? 1.0f : metal::exp(dot - mn);
        l = l * a + w;
        for (int i = 0; i < PER; ++i) {
            const int e = lane + 32 * i;
            if (e < D) {
                const float v = from_ring ? float(ring[voff + size_t(e)]) : float(vb[voff + size_t(e)]);
                acc[i] = acc[i] * a + w * v;
            }
        }
        m = mn;
    }
    threadgroup float tm[SG];
    threadgroup float tl[SG];
    threadgroup float ta[SG * D];
    if (lane == 0) {
        tm[sg] = m;
        tl[sg] = l;
    }
    for (int i = 0; i < PER; ++i) {
        const int e = lane + 32 * i;
        if (e < D) {
            ta[sg * D + e] = acc[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) {
        return;
    }
    float M = 0.0f;
    bool any = false;
    for (int u = 0; u < SG; ++u) {
        if (tl[u] > 0.0f) {
            M = any ? metal::max(M, tm[u]) : tm[u];
            any = true;
        }
    }
    float L = 0.0f;
    float sum[PER];
    for (int i = 0; i < PER; ++i) {
        sum[i] = 0.0f;
    }
    for (int u = 0; u < SG; ++u) {
        if (!(tl[u] > 0.0f)) {
            continue;
        }
        const float w = metal::exp(tm[u] - M);
        L += tl[u] * w;
        for (int i = 0; i < PER; ++i) {
            const int e = lane + 32 * i;
            if (e < D) {
                sum[i] += ta[u * D + e] * w;
            }
        }
    }
    const size_t pb = (size_t(r) * size_t(HQ) + size_t(h)) * size_t(NS) + size_t(s);
    for (int i = 0; i < PER; ++i) {
        const int e = lane + 32 * i;
        if (e < D) {
            part_o[pb * size_t(D) + size_t(e)] = sum[i];
        }
    }
    if (lane == 0) {
        part_ml[pb * 2] = M;
        part_ml[pb * 2 + 1] = L;
    }
    )metal";
}

// Row-parallel Split-KV pass: one threadgroup handles all B <= 8 query rows and GQA_TILE query
// heads sharing one KV head of one split, with simdgroup sg owning query row r = sg. All 8
// simdgroups cooperatively load tiles of 16 K/V vectors into threadgroup memory with packed_bfloat4
// loads so each ring K/V vector is read once and reused across all B * GQA_TILE queries.
inline const char* attend_tiled_source() {
    return R"metal(
    const int B = dims[0], HQ = dims[1], HKV = dims[2], CAP = dims[3], layer = dims[4];
    const int wc = dims[5], hist = dims[6], P = dims[7], window = dims[8], causal = dims[9], NS = dims[10];
    const int v_row_stride = dims[11], v_col_offset = dims[12], split_keys = dims[13];
    const int s = int(threadgroup_position_in_grid.x);
    const int h_group = int(threadgroup_position_in_grid.y);
    const int h0 = h_group * GQA_TILE;
    const int tid = int(thread_position_in_threadgroup.x);
    const int lane = tid & 31;
    const int sg = tid >> 5;
    constexpr int TK = 16;
    const int total = hist + B;
    const int kvh = h0 / (HQ / HKV);
    const float scale = fs[0];

    const bool active_row = sg < B;
    const int qp = P + sg;
    const int e4 = lane * 4;
    const bool valid_e = e4 < D;
    float4 qv[GQA_TILE];
    float4 acc[GQA_TILE];
    float m[GQA_TILE];
    float l[GQA_TILE];
    for (int g = 0; g < GQA_TILE; ++g) {
        if (active_row && valid_e) {
            const size_t qb = (size_t(sg) * size_t(HQ) + size_t(h0 + g)) * size_t(D) + size_t(e4);
            qv[g] = float4(*(const device packed_bfloat4*)(q + qb)) * scale;
        } else {
            qv[g] = float4(0.0f);
        }
        acc[g] = float4(0.0f);
        m[g] = 0.0f;
        l[g] = 0.0f;
    }

    const size_t plane = size_t(CAP) * size_t(D);
    const size_t kbase = (size_t(layer) * 2 * size_t(HKV) + size_t(kvh)) * plane;
    const size_t vbase = kbase + size_t(HKV) * plane;
    const int first = s * split_keys;
    const int last = metal::min(total, first + split_keys);

    threadgroup bfloat16_t sk[TK * D];
    threadgroup bfloat16_t sv[TK * D];
    threadgroup int skp[TK];
    threadgroup uchar sfrom[TK];

    for (int tile_base = first; tile_base < last; tile_base += TK) {
        const int tile_len = metal::min(TK, last - tile_base);
        for (int pass = 0; pass < 2; ++pass) {
            const int t = sg + pass * 8;
            if (t < tile_len) {
                const int jp = tile_base + t;
                const int j = total - 1 - jp;
                const bool from_ring = j < hist;
                int kp;
                size_t koff;
                size_t voff;
                if (from_ring) {
                    int slot = wc - hist + j;
                    if (slot < 0) {
                        slot += CAP;
                    }
                    kp = rpos[slot];
                    koff = kbase + size_t(slot) * size_t(D);
                    voff = vbase + size_t(slot) * size_t(D);
                } else {
                    const int b = j - hist;
                    kp = P + b;
                    koff = (size_t(b) * size_t(HKV) + size_t(kvh)) * size_t(D);
                    voff = size_t(b) * size_t(v_row_stride) + size_t(v_col_offset) + size_t(kvh) * size_t(D);
                }
                if (lane == 0) {
                    skp[t] = kp;
                    sfrom[t] = from_ring ? 1 : 0;
                }
                const bool any_ok = kp >= 0 && (!from_ring || kp < P) && (P - kp) < window && kp <= P + B - 1;
                if (any_ok && valid_e) {
                    *(threadgroup packed_bfloat4*)(sk + t * D + e4) = from_ring
                        ? *(const device packed_bfloat4*)(ring + koff + size_t(e4))
                        : *(const device packed_bfloat4*)(kb + koff + size_t(e4));
                    *(threadgroup packed_bfloat4*)(sv + t * D + e4) = from_ring
                        ? *(const device packed_bfloat4*)(ring + voff + size_t(e4))
                        : *(const device packed_bfloat4*)(vb + voff + size_t(e4));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active_row) {
            for (int t = 0; t < tile_len; ++t) {
                const int kp = skp[t];
                const bool from_ring = sfrom[t] != 0;
                const bool ok = kp >= 0 && (!from_ring || kp < P) && (qp - kp) < window &&
                                (causal != 0 ? kp <= qp : kp <= P + B - 1);
                if (!ok) {
                    continue;
                }
                const float4 kv = valid_e ? float4(*(const threadgroup packed_bfloat4*)(sk + t * D + e4)) : float4(0.0f);
                const float4 vv = valid_e ? float4(*(const threadgroup packed_bfloat4*)(sv + t * D + e4)) : float4(0.0f);
                for (int g = 0; g < GQA_TILE; ++g) {
                    const float dot = simd_sum(valid_e ? metal::dot(qv[g], kv) : 0.0f);
                    const bool first_key = l[g] == 0.0f;
                    const float mn = first_key ? dot : metal::max(m[g], dot);
                    const float a = first_key ? 0.0f : metal::exp(m[g] - mn);
                    const float w = first_key ? 1.0f : metal::exp(dot - mn);
                    l[g] = l[g] * a + w;
                    if (valid_e) {
                        acc[g] = acc[g] * a + w * vv;
                    }
                    m[g] = mn;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active_row) {
        return;
    }
    for (int g = 0; g < GQA_TILE; ++g) {
        const size_t pb = (size_t(sg) * size_t(HQ) + size_t(h0 + g)) * size_t(NS) + size_t(s);
        if (valid_e) {
            part_o[pb * size_t(D) + size_t(e4 + 0)] = acc[g].x;
            part_o[pb * size_t(D) + size_t(e4 + 1)] = acc[g].y;
            part_o[pb * size_t(D) + size_t(e4 + 2)] = acc[g].z;
            part_o[pb * size_t(D) + size_t(e4 + 3)] = acc[g].w;
        }
        if (lane == 0) {
            part_ml[pb * 2] = m[g];
            part_ml[pb * 2 + 1] = l[g];
        }
    }
    )metal";
}

inline const char* attend_merge_source() {
    return R"metal(
    const int HQ = dims[0], NS = dims[1];
    const int h = int(threadgroup_position_in_grid.y);
    const int r = int(threadgroup_position_in_grid.z);
    const int lane = int(thread_position_in_threadgroup.x);
    constexpr int PER = (D + 31) / 32;
    const size_t pb = (size_t(r) * size_t(HQ) + size_t(h)) * size_t(NS);
    float M = 0.0f;
    bool any = false;
    for (int s = 0; s < NS; ++s) {
        if (part_ml[(pb + size_t(s)) * 2 + 1] > 0.0f) {
            const float ms = part_ml[(pb + size_t(s)) * 2];
            M = any ? metal::max(M, ms) : ms;
            any = true;
        }
    }
    float L = 0.0f;
    float sum[PER];
    for (int i = 0; i < PER; ++i) {
        sum[i] = 0.0f;
    }
    for (int s = 0; s < NS; ++s) {
        const float ls = part_ml[(pb + size_t(s)) * 2 + 1];
        if (!(ls > 0.0f)) {
            continue;
        }
        const float w = metal::exp(part_ml[(pb + size_t(s)) * 2] - M);
        L += ls * w;
        for (int i = 0; i < PER; ++i) {
            const int e = lane + 32 * i;
            if (e < D) {
                sum[i] += part_o[(pb + size_t(s)) * size_t(D) + size_t(e)] * w;
            }
        }
    }
    const size_t ob = (size_t(r) * size_t(HQ) + size_t(h)) * size_t(D);
    for (int i = 0; i < PER; ++i) {
        const int e = lane + 32 * i;
        if (e < D) {
            out[ob + size_t(e)] = T(sum[i] / L);
        }
    }
    )metal";
}

// Batched Split-KV pass across W in {2, 3, 4} independent lanes with grid.z = W * B.
inline const char* attend_batch_source() {
    return R"metal(
    const int B = dims[0], HQ = dims[1], HKV = dims[2], layer = dims[3];
    const int window = dims[4], causal = dims[5], max_splits = dims[6];
    const int v_row_stride = dims[7], v_col_offset = dims[8];
    const int s = int(threadgroup_position_in_grid.x);
    const int h = int(threadgroup_position_in_grid.y);
    const int wb = int(threadgroup_position_in_grid.z);
    const int w = wb / B;
    const int r = wb - w * B;
    const int lbase = 11 + w * 4;
    const int CAP = dims[lbase + 0], wc = dims[lbase + 1], hist = dims[lbase + 2], P = dims[lbase + 3];
    constexpr int PER = (D + 31) / 32;
    constexpr int SG = 8;
    constexpr int SUB = 64;
    const int total = hist + B;
    if (s * SG * SUB >= total) {
        return;
    }
    const device T* ring = (w == 0) ? ring0 : ((w == 1) ? ring1 : ((w == 2) ? ring2 : ring3));
    const device int* rpos = (w == 0) ? rpos0 : ((w == 1) ? rpos1 : ((w == 2) ? rpos2 : rpos3));
    const int tid = int(thread_position_in_threadgroup.x);
    const int lane = tid & 31;
    const int sg = tid >> 5;
    const int qp = P + r;
    const int kvh = h / (HQ / HKV);
    const float scale = fs[0];
    float qv[PER];
    float acc[PER];
    const size_t qb = (size_t(wb) * size_t(HQ) + size_t(h)) * size_t(D);
    for (int i = 0; i < PER; ++i) {
        const int e = lane + 32 * i;
        qv[i] = e < D ? float(q[qb + size_t(e)]) * scale : 0.0f;
        acc[i] = 0.0f;
    }
    float m = 0.0f;
    float l = 0.0f;
    const size_t plane = size_t(CAP) * size_t(D);
    const size_t kbase = (size_t(layer) * 2 * size_t(HKV) + size_t(kvh)) * plane;
    const size_t vbase = kbase + size_t(HKV) * plane;
    const int first = (s * SG + sg) * SUB;
    const int last = metal::min(total, first + SUB);
    for (int jp = first; jp < last; ++jp) {
        const int j = total - 1 - jp;
        const bool from_ring = j < hist;
        int kp;
        size_t koff;
        size_t voff;
        if (from_ring) {
            int slot = wc - hist + j;
            if (slot < 0) {
                slot += CAP;
            }
            kp = rpos[slot];
            koff = kbase + size_t(slot) * size_t(D);
            voff = vbase + size_t(slot) * size_t(D);
        } else {
            const int b = j - hist;
            const int wb_b = w * B + b;
            kp = P + b;
            koff = (size_t(wb_b) * size_t(HKV) + size_t(kvh)) * size_t(D);
            voff = size_t(wb_b) * size_t(v_row_stride) + size_t(v_col_offset) + size_t(kvh) * size_t(D);
        }
        const bool ok = kp >= 0 && (!from_ring || kp < P) && (qp - kp) < window &&
                        (causal != 0 ? kp <= qp : kp <= P + B - 1);
        if (!ok) {
            continue;
        }
        float dot = 0.0f;
        for (int i = 0; i < PER; ++i) {
            const int e = lane + 32 * i;
            if (e < D) {
                dot += qv[i] * (from_ring ? float(ring[koff + size_t(e)]) : float(kb[koff + size_t(e)]));
            }
        }
        dot = simd_sum(dot);
        const bool first_key = l == 0.0f;
        const float mn = first_key ? dot : metal::max(m, dot);
        const float a = first_key ? 0.0f : metal::exp(m - mn);
        const float wgt = first_key ? 1.0f : metal::exp(dot - mn);
        l = l * a + wgt;
        for (int i = 0; i < PER; ++i) {
            const int e = lane + 32 * i;
            if (e < D) {
                const float v = from_ring ? float(ring[voff + size_t(e)]) : float(vb[voff + size_t(e)]);
                acc[i] = acc[i] * a + wgt * v;
            }
        }
        m = mn;
    }
    threadgroup float tm[SG];
    threadgroup float tl[SG];
    threadgroup float ta[SG * D];
    if (lane == 0) {
        tm[sg] = m;
        tl[sg] = l;
    }
    for (int i = 0; i < PER; ++i) {
        const int e = lane + 32 * i;
        if (e < D) {
            ta[sg * D + e] = acc[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) {
        return;
    }
    float M = 0.0f;
    bool any = false;
    for (int u = 0; u < SG; ++u) {
        if (tl[u] > 0.0f) {
            M = any ? metal::max(M, tm[u]) : tm[u];
            any = true;
        }
    }
    float L = 0.0f;
    float sum[PER];
    for (int i = 0; i < PER; ++i) {
        sum[i] = 0.0f;
    }
    for (int u = 0; u < SG; ++u) {
        if (!(tl[u] > 0.0f)) {
            continue;
        }
        const float wgt = metal::exp(tm[u] - M);
        L += tl[u] * wgt;
        for (int i = 0; i < PER; ++i) {
            const int e = lane + 32 * i;
            if (e < D) {
                sum[i] += ta[u * D + e] * wgt;
            }
        }
    }
    const size_t pb = (size_t(wb) * size_t(HQ) + size_t(h)) * size_t(max_splits) + size_t(s);
    for (int i = 0; i < PER; ++i) {
        const int e = lane + 32 * i;
        if (e < D) {
            part_o[pb * size_t(D) + size_t(e)] = sum[i];
        }
    }
    if (lane == 0) {
        part_ml[pb * 2] = M;
        part_ml[pb * 2 + 1] = L;
    }
    )metal";
}

// Batched row-parallel Split-KV pass across W in {2, 3, 4} independent lanes with grid.z = W.
inline const char* attend_tiled_batch_source() {
    return R"metal(
    const int B = dims[0], HQ = dims[1], HKV = dims[2], layer = dims[3];
    const int window = dims[4], causal = dims[5], max_splits = dims[6];
    const int v_row_stride = dims[7], v_col_offset = dims[8], split_keys = dims[9];
    const int s = int(threadgroup_position_in_grid.x);
    const int h_group = int(threadgroup_position_in_grid.y);
    const int w = int(threadgroup_position_in_grid.z);
    const int lbase = 11 + w * 4;
    const int CAP = dims[lbase + 0], wc = dims[lbase + 1], hist = dims[lbase + 2], P = dims[lbase + 3];
    const int total = hist + B;
    const int first = s * split_keys;
    if (first >= total) {
        return;
    }
    const device bfloat16_t* ring = (w == 0) ? ring0 : ((w == 1) ? ring1 : ((w == 2) ? ring2 : ring3));
    const device int* rpos = (w == 0) ? rpos0 : ((w == 1) ? rpos1 : ((w == 2) ? rpos2 : rpos3));
    const int h0 = h_group * GQA_TILE;
    const int tid = int(thread_position_in_threadgroup.x);
    const int lane = tid & 31;
    const int sg = tid >> 5;
    constexpr int TK = 16;
    const int kvh = h0 / (HQ / HKV);
    const float scale = fs[0];

    const bool active_row = sg < B;
    const int wb_row = w * B + sg;
    const int qp = P + sg;
    const int e4 = lane * 4;
    const bool valid_e = e4 < D;
    float4 qv[GQA_TILE];
    float4 acc[GQA_TILE];
    float m[GQA_TILE];
    float l[GQA_TILE];
    for (int g = 0; g < GQA_TILE; ++g) {
        if (active_row && valid_e) {
            const size_t qb = (size_t(wb_row) * size_t(HQ) + size_t(h0 + g)) * size_t(D) + size_t(e4);
            qv[g] = float4(*(const device packed_bfloat4*)(q + qb)) * scale;
        } else {
            qv[g] = float4(0.0f);
        }
        acc[g] = float4(0.0f);
        m[g] = 0.0f;
        l[g] = 0.0f;
    }

    const size_t plane = size_t(CAP) * size_t(D);
    const size_t kbase = (size_t(layer) * 2 * size_t(HKV) + size_t(kvh)) * plane;
    const size_t vbase = kbase + size_t(HKV) * plane;
    const int last = metal::min(total, first + split_keys);

    threadgroup bfloat16_t sk[TK * D];
    threadgroup bfloat16_t sv[TK * D];
    threadgroup int skp[TK];
    threadgroup uchar sfrom[TK];

    for (int tile_base = first; tile_base < last; tile_base += TK) {
        const int tile_len = metal::min(TK, last - tile_base);
        for (int pass = 0; pass < 2; ++pass) {
            const int t = sg + pass * 8;
            if (t < tile_len) {
                const int jp = tile_base + t;
                const int j = total - 1 - jp;
                const bool from_ring = j < hist;
                int kp;
                size_t koff;
                size_t voff;
                if (from_ring) {
                    int slot = wc - hist + j;
                    if (slot < 0) {
                        slot += CAP;
                    }
                    kp = rpos[slot];
                    koff = kbase + size_t(slot) * size_t(D);
                    voff = vbase + size_t(slot) * size_t(D);
                } else {
                    const int b = j - hist;
                    const int wb_b = w * B + b;
                    kp = P + b;
                    koff = (size_t(wb_b) * size_t(HKV) + size_t(kvh)) * size_t(D);
                    voff = size_t(wb_b) * size_t(v_row_stride) + size_t(v_col_offset) + size_t(kvh) * size_t(D);
                }
                if (lane == 0) {
                    skp[t] = kp;
                    sfrom[t] = from_ring ? 1 : 0;
                }
                const bool any_ok = kp >= 0 && (!from_ring || kp < P) && (P - kp) < window && kp <= P + B - 1;
                if (any_ok && valid_e) {
                    *(threadgroup packed_bfloat4*)(sk + t * D + e4) = from_ring
                        ? *(const device packed_bfloat4*)(ring + koff + size_t(e4))
                        : *(const device packed_bfloat4*)(kb + koff + size_t(e4));
                    *(threadgroup packed_bfloat4*)(sv + t * D + e4) = from_ring
                        ? *(const device packed_bfloat4*)(ring + voff + size_t(e4))
                        : *(const device packed_bfloat4*)(vb + voff + size_t(e4));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active_row) {
            for (int t = 0; t < tile_len; ++t) {
                const int kp = skp[t];
                const bool from_ring = sfrom[t] != 0;
                const bool ok = kp >= 0 && (!from_ring || kp < P) && (qp - kp) < window &&
                                (causal != 0 ? kp <= qp : kp <= P + B - 1);
                if (!ok) {
                    continue;
                }
                const float4 kv = valid_e ? float4(*(const threadgroup packed_bfloat4*)(sk + t * D + e4)) : float4(0.0f);
                const float4 vv = valid_e ? float4(*(const threadgroup packed_bfloat4*)(sv + t * D + e4)) : float4(0.0f);
                for (int g = 0; g < GQA_TILE; ++g) {
                    const float dot = simd_sum(valid_e ? metal::dot(qv[g], kv) : 0.0f);
                    const bool first_key = l[g] == 0.0f;
                    const float mn = first_key ? dot : metal::max(m[g], dot);
                    const float a = first_key ? 0.0f : metal::exp(m[g] - mn);
                    const float wgt = first_key ? 1.0f : metal::exp(dot - mn);
                    l[g] = l[g] * a + wgt;
                    if (valid_e) {
                        acc[g] = acc[g] * a + wgt * vv;
                    }
                    m[g] = mn;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active_row) {
        return;
    }
    for (int g = 0; g < GQA_TILE; ++g) {
        const size_t pb = (size_t(wb_row) * size_t(HQ) + size_t(h0 + g)) * size_t(max_splits) + size_t(s);
        if (valid_e) {
            part_o[pb * size_t(D) + size_t(e4 + 0)] = acc[g].x;
            part_o[pb * size_t(D) + size_t(e4 + 1)] = acc[g].y;
            part_o[pb * size_t(D) + size_t(e4 + 2)] = acc[g].z;
            part_o[pb * size_t(D) + size_t(e4 + 3)] = acc[g].w;
        }
        if (lane == 0) {
            part_ml[pb * 2] = m[g];
            part_ml[pb * 2 + 1] = l[g];
        }
    }
    )metal";
}

// Batched merge pass across W in {2, 3, 4} independent lanes writing contiguous [W * B, HQ * D].
inline const char* attend_merge_batch_source() {
    return R"metal(
    const int B = dims[0], HQ = dims[1], max_splits = dims[2];
    const int h = int(threadgroup_position_in_grid.y);
    const int wb = int(threadgroup_position_in_grid.z);
    const int w = wb / B;
    const int NS = dims[3 + w];
    const int lane = int(thread_position_in_threadgroup.x);
    constexpr int PER = (D + 31) / 32;
    const size_t pb = (size_t(wb) * size_t(HQ) + size_t(h)) * size_t(max_splits);
    float M = 0.0f;
    bool any = false;
    for (int s = 0; s < NS; ++s) {
        if (part_ml[(pb + size_t(s)) * 2 + 1] > 0.0f) {
            const float ms = part_ml[(pb + size_t(s)) * 2];
            M = any ? metal::max(M, ms) : ms;
            any = true;
        }
    }
    float L = 0.0f;
    float sum[PER];
    for (int i = 0; i < PER; ++i) {
        sum[i] = 0.0f;
    }
    for (int s = 0; s < NS; ++s) {
        const float ls = part_ml[(pb + size_t(s)) * 2 + 1];
        if (!(ls > 0.0f)) {
            continue;
        }
        const float wgt = metal::exp(part_ml[(pb + size_t(s)) * 2] - M);
        L += ls * wgt;
        for (int i = 0; i < PER; ++i) {
            const int e = lane + 32 * i;
            if (e < D) {
                sum[i] += part_o[(pb + size_t(s)) * size_t(D) + size_t(e)] * wgt;
            }
        }
    }
    const size_t ob = (size_t(wb) * size_t(HQ) + size_t(h)) * size_t(D);
    for (int i = 0; i < PER; ++i) {
        const int e = lane + 32 * i;
        if (e < D) {
            out[ob + size_t(e)] = T(sum[i] / L);
        }
    }
    )metal";
}

// One simdgroup per (row, layer, K or V, kv head). K rows get the k_norm RMSNorm (BF16
// rounding as `mx::fast::rms_norm`) and the precise NeoX RoPE of `apply_neox_rope_precise`.
// The output is the ring layout [layers, 2, kv_heads, rows, head_dim].
inline const char* absorb_source() {
    return R"metal(
    #pragma clang fp contract(off)
    const int n = dims[0], LAYERS = dims[1], HKV = dims[2];
    const int lane = int(thread_position_in_threadgroup.x);
    const int slot = int(threadgroup_position_in_grid.y);
    const int t = int(threadgroup_position_in_grid.z);
    const int lk = slot / HKV;
    const int kind = lk & 1;
    const int layer = lk >> 1;
    const size_t src = size_t(t) * size_t(2 * LAYERS * HKV) * size_t(D) + size_t(slot) * size_t(D);
    const size_t dst = (size_t(slot) * size_t(n) + size_t(t)) * size_t(D);
    if (kind == 1) {
        for (int e = lane; e < D; e += 32) {
            out[dst + size_t(e)] = kv[src + size_t(e)];
        }
        return;
    }
    float ss = 0.0f;
    for (int e = lane; e < D; e += 32) {
        const float x = float(kv[src + size_t(e)]);
        ss += x * x;
    }
    ss = simd_sum(ss);
    const float inv = metal::precise::rsqrt(ss / float(D) + fs[0]);
    threadgroup float yb[D];
    for (int e = lane; e < D; e += 32) {
        const T xn = T(float(kv[src + size_t(e)]) * inv);
        yb[e] = float(T(float(xn) * float(kn[size_t(layer) * size_t(D) + size_t(e)])));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int HALF = D / 2;
    const float p = float(pos[t]);
    for (int idx = lane; idx < HALF; idx += 32) {
        const float ih = inv_hi[idx], il = inv_lo[idx];
        const float p_hi = p * ih, p_lo = metal::fma(p, ih, -p_hi) + p * il;
        const float turns = metal::rint(p_hi * 0.15915494309189535f);
        const float angle = metal::fma(-turns, 6.2831854820251465f, p_hi) + (p_lo - turns * -1.7484555314695377e-7f);
        const float c = metal::precise::cos(angle), sn = metal::precise::sin(angle);
        const float x0 = yb[idx], x1 = yb[idx + HALF];
        out[dst + size_t(idx)] = T(x0 * c - x1 * sn);
        out[dst + size_t(idx + HALF)] = T(x0 * sn + x1 * c);
    }
    )metal";
}

// One or two simdgroups per (row, head) across Q and K heads: fuses BF16 RMSNorm and precise NeoX RoPE.
inline const char* prep_qk_rope_source() {
    return R"metal(
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    const int Hq = dims[0], Hkv = dims[1];
    const int q_row_stride = dims[2], k_row_stride = dims[3], k_col_offset = dims[4];
    const int tid = int(thread_position_in_threadgroup.x);
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int tg = int(threads_per_threadgroup.x);
    const int h_idx = int(threadgroup_position_in_grid.y);
    const int row = int(threadgroup_position_in_grid.z);
    const bool is_k = h_idx >= Hq;
    const int head = is_k ? (h_idx - Hq) : h_idx;
    const int H = is_k ? Hkv : Hq;
    const device T* inp = is_k ? k_in : q_in;
    const device T* nw = is_k ? kn : qn;
    device T* out = is_k ? k_out : q_out;
    const size_t base_out = (size_t(row) * size_t(H) + size_t(head)) * size_t(D);
    const size_t base_in = is_k
        ? (size_t(row) * size_t(k_row_stride) + size_t(k_col_offset) + size_t(head) * size_t(D))
        : (size_t(row) * size_t(q_row_stride) + size_t(head) * size_t(D));
    const int col = tid * 4;
    float ss = 0.0f;
    float4 xv = float4(0.0f);
    if (col < D) {
        const packed_bfloat4 raw = *(const device packed_bfloat4*)(inp + base_in + size_t(col));
        xv = float4(raw);
        ss = metal::fma(xv.x, xv.x, ss);
        ss = metal::fma(xv.y, xv.y, ss);
        ss = metal::fma(xv.z, xv.z, ss);
        ss = metal::fma(xv.w, xv.w, ss);
    }
    ss = simd_sum(ss);
    float total = ss;
    if constexpr (D > 128) {
        threadgroup float sg_sum[2];
        if (lane == 0u) {
            sg_sum[sg] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        total = sg_sum[0] + sg_sum[1];
    }
    const float inv = metal::precise::rsqrt(total / float(D) + fs[0]);
    threadgroup float yb[D];
    if (col < D) {
        const packed_bfloat4 wv = *(const device packed_bfloat4*)(nw + size_t(col));
        yb[col + 0] = float(wv[0] * T(xv.x * inv));
        yb[col + 1] = float(wv[1] * T(xv.y * inv));
        yb[col + 2] = float(wv[2] * T(xv.z * inv));
        yb[col + 3] = float(wv[3] * T(xv.w * inv));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int HALF = D / 2;
    const float p = float(pos[row]);
    for (int idx = tid; idx < HALF; idx += tg) {
        const float ih = inv_hi[idx], il = inv_lo[idx];
        const float p_hi = p * ih, p_lo = metal::fma(p, ih, -p_hi) + p * il;
        const float turns = metal::rint(p_hi * 0.15915494309189535f);
        const float angle = metal::fma(-turns, 6.2831854820251465f, p_hi) + (p_lo - turns * -1.7484555314695377e-7f);
        const float c = metal::precise::cos(angle), sn = metal::precise::sin(angle);
        const float x0 = yb[idx], x1 = yb[idx + HALF];
        out[base_out + size_t(idx)] = T(x0 * c - x1 * sn);
        out[base_out + size_t(idx + HALF)] = T(x0 * sn + x1 * c);
    }
    )metal";
}

// Fused FP32-compute SwiGLU on BF16 gate and up activations, matching stock MLX at 0 ULP.
inline const char* swiglu_f32_bf16_source() {
    return R"metal(
    #pragma clang fp reassociate(off) contract(off)
    const size_t n = (size_t(dims[1]) << 32) | size_t(dims[0]);
    const size_t gid = size_t(thread_position_in_grid.x);
    const size_t base = gid * 4u;
    if (base + 4u <= n) {
        const packed_bfloat4 g_in = *(const device packed_bfloat4*)(gate + base);
        const packed_bfloat4 u_in = *(const device packed_bfloat4*)(up + base);
        packed_bfloat4 res;
        for (uint i = 0; i < 4u; ++i) {
            const float g = float(g_in[i]);
            const float sy = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
            const float s = (g < 0.0f) ? sy : (1.0f - sy);
            res[i] = bfloat16_t((g * s) * float(u_in[i]));
        }
        *(device packed_bfloat4*)(out + base) = res;
    } else {
        for (size_t i = 0; i < 4u && base + i < n; ++i) {
            const size_t idx = base + i;
            const float g = float(gate[idx]);
            const float sy = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
            const float s = (g < 0.0f) ? sy : (1.0f - sy);
            out[idx] = bfloat16_t((g * s) * float(up[idx]));
        }
    }
    )metal";
}

// Fused FP32-compute SwiGLU directly on stacked [B, 2*I] BF16 gate|up activations (2D grid).
inline const char* swiglu_f32_bf16_stacked_source() {
    return R"metal(
    #pragma clang fp reassociate(off) contract(off)
    const uint I = dims[0];
    const uint B = dims[1];
    const uint col = uint(thread_position_in_grid.x) * 4u;
    const uint row = uint(thread_position_in_grid.y);
    if (row >= B || col >= I) {
        return;
    }
    const size_t g_base = size_t(row) * size_t(I) * 2u + size_t(col);
    const size_t u_base = g_base + size_t(I);
    const size_t o_base = size_t(row) * size_t(I) + size_t(col);
    if (col + 4u <= I) {
        const packed_bfloat4 g_in = *(const device packed_bfloat4*)(gu + g_base);
        const packed_bfloat4 u_in = *(const device packed_bfloat4*)(gu + u_base);
        packed_bfloat4 res;
        for (uint i = 0; i < 4u; ++i) {
            const float g = float(g_in[i]);
            const float sy = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
            const float s = (g < 0.0f) ? sy : (1.0f - sy);
            res[i] = bfloat16_t((g * s) * float(u_in[i]));
        }
        *(device packed_bfloat4*)(out + o_base) = res;
    } else {
        for (uint i = 0; i < 4u && col + i < I; ++i) {
            const float g = float(gu[g_base + size_t(i)]);
            const float sy = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
            const float s = (g < 0.0f) ? sy : (1.0f - sy);
            out[o_base + size_t(i)] = bfloat16_t((g * s) * float(gu[u_base + size_t(i)]));
        }
    }
    )metal";
}

inline bool compatible_for_stack(const LinearProj& a, const LinearProj& b) {
    if (a.out_dim <= 0 || b.out_dim <= 0 || a.in_dim != b.in_dim ||
        a.bits != b.bits || a.group_size != b.group_size ||
        a.weight.dtype() != b.weight.dtype() ||
        a.weight.ndim() != 2 || b.weight.ndim() != 2 ||
        a.weight.shape(0) != a.out_dim || b.weight.shape(0) != b.out_dim ||
        a.weight.shape(1) != b.weight.shape(1)) {
        return false;
    }
    if (a.bits != 16) {
        if (a.scales.dtype() != b.scales.dtype() || a.biases.dtype() != b.biases.dtype() ||
            a.scales.ndim() != 2 || b.scales.ndim() != 2 ||
            a.biases.ndim() != 2 || b.biases.ndim() != 2 ||
            a.scales.shape(0) != a.out_dim || b.scales.shape(0) != b.out_dim ||
            a.biases.shape(0) != a.out_dim || b.biases.shape(0) != b.out_dim ||
            a.scales.shape(1) != b.scales.shape(1) || a.biases.shape(1) != b.biases.shape(1)) {
            return false;
        }
    }
    return true;
}

inline LinearProj stack_linear_projs(std::span<const LinearProj* const> projs) {
    LinearProj out;
    out.bits = projs[0]->bits;
    out.group_size = projs[0]->group_size;
    out.in_dim = projs[0]->in_dim;
    std::vector<Array> ws, ss, bs;
    ws.reserve(projs.size());
    if (out.bits != 16) {
        ss.reserve(projs.size());
        bs.reserve(projs.size());
    }
    for (const auto* p : projs) {
        out.out_dim += p->out_dim;
        ws.push_back(p->weight);
        if (out.bits != 16) {
            ss.push_back(p->scales);
            bs.push_back(p->biases);
        }
    }
    out.weight = mx::concatenate(std::move(ws), 0);
    if (out.bits != 16) {
        out.scales = mx::concatenate(std::move(ss), 0);
        out.biases = mx::concatenate(std::move(bs), 0);
        mx::eval(out.weight, out.scales, out.biases);
    } else {
        out.scales = projs[0]->scales;
        out.biases = projs[0]->biases;
        mx::eval(out.weight);
    }
    return out;
}

inline LinearProj slice_linear_proj(const LinearProj& stacked, int row_begin, int row_end) {
    LinearProj out;
    out.bits = stacked.bits;
    out.group_size = stacked.group_size;
    out.in_dim = stacked.in_dim;
    out.out_dim = row_end - row_begin;
    out.weight = mx::slice(stacked.weight, {row_begin, 0}, {row_end, stacked.weight.shape(1)});
    if (out.bits != 16) {
        out.scales = mx::slice(stacked.scales, {row_begin, 0}, {row_end, stacked.scales.shape(1)});
        out.biases = mx::slice(stacked.biases, {row_begin, 0}, {row_end, stacked.biases.shape(1)});
        mx::eval(out.weight, out.scales, out.biases);
    } else {
        out.scales = stacked.scales;
        out.biases = stacked.biases;
        mx::eval(out.weight);
    }
    return out;
}

inline bool same_bits(const Array& a, const Array& b) {
    if (a.shape() != b.shape() || a.dtype() != b.dtype()) {
        return false;
    }
    const auto bits = a.itemsize() == 2 ? mx::uint16 : mx::uint32;
    return mx::array_equal(mx::view(mx::contiguous(a), bits), mx::view(mx::contiguous(b), bits)).item<bool>();
}
} // namespace detail

inline std::atomic<uint64_t>& prep_qk_rope_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t prep_qk_rope_dispatch_count() {
    return prep_qk_rope_dispatch_counter().load(std::memory_order_relaxed);
}

inline std::atomic<uint64_t>& swiglu_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t swiglu_dispatch_count() {
    return swiglu_dispatch_counter().load(std::memory_order_relaxed);
}

inline std::atomic<uint64_t>& stacked_absorb_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t stacked_absorb_dispatch_count() {
    return stacked_absorb_dispatch_counter().load(std::memory_order_relaxed);
}

inline std::atomic<uint64_t>& stacked_kv_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t stacked_kv_dispatch_count() {
    return stacked_kv_dispatch_counter().load(std::memory_order_relaxed);
}

inline std::atomic<uint64_t>& stacked_gate_up_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t stacked_gate_up_dispatch_count() {
    return stacked_gate_up_dispatch_counter().load(std::memory_order_relaxed);
}

inline std::atomic<uint64_t>& batch_commit_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t batch_commit_dispatch_count() {
    return batch_commit_dispatch_counter().load(std::memory_order_relaxed);
}

inline std::atomic<uint64_t>& batch_propose_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t batch_propose_dispatch_count() {
    return batch_propose_dispatch_counter().load(std::memory_order_relaxed);
}

inline std::atomic<uint64_t>& batch_swa_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t batch_swa_dispatch_count() {
    return batch_swa_dispatch_counter().load(std::memory_order_relaxed);
}

// Set VESPERFORGE_DFLASH2_BATCH_PROPOSE=0 to select the per-lane commit and proposal path.
inline bool batch_propose_enabled() {
    const auto* value = std::getenv("VESPERFORGE_DFLASH2_BATCH_PROPOSE");
    return !value || std::string_view(value) != "0";
}

// Set VESPERFORGE_DFLASH2_BATCH_SWA=0 to select the per-lane ring attention path.
inline bool batch_swa_enabled() {
    const auto* value = std::getenv("VESPERFORGE_DFLASH2_BATCH_SWA");
    return !value || std::string_view(value) != "0";
}

// Set VESPERFORGE_DFLASH2_STACKED_PROJ=0 to select the unstacked per-matrix projection path.
inline bool stacked_proj_enabled() {
    if (mx::default_device() != mx::Device::gpu) {
        return false;
    }
    const auto* value = std::getenv("VESPERFORGE_DFLASH2_STACKED_PROJ");
    return !value || std::string_view(value) != "0";
}

// Set VESPERFORGE_DFLASH2_FUSED_DRAFT=0 to select the stock Q/K norm, RoPE, and SwiGLU path.
inline bool fused_draft_enabled() {
    if (mx::default_device() != mx::Device::gpu) {
        return false;
    }
    const auto* value = std::getenv("VESPERFORGE_DFLASH2_FUSED_DRAFT");
    return !value || std::string_view(value) != "0";
}

inline std::pair<Array, Array> prep_qk_rope_stock(const Array& q_proj, const Array& k_proj,
                                                  const Array& q_norm, const Array& k_norm,
                                                  const Array& blk_pos, const NeoXRoPE& rope,
                                                  int B, int H_q, int H_kv, int d_h, float eps) {
    Array q = apply_neox_rope_precise(
        mx::fast::rms_norm(mx::reshape(q_proj, {B, H_q, d_h}), q_norm, eps), blk_pos, rope);
    Array k = apply_neox_rope_precise(
        mx::fast::rms_norm(mx::reshape(k_proj, {B, H_kv, d_h}), k_norm, eps), blk_pos, rope);
    return {std::move(q), std::move(k)};
}

inline std::pair<Array, Array> prep_qk_rope_impl(const Array& q_proj, const Array& k_proj,
                                                 int q_row_stride, int k_row_stride, int k_col_offset,
                                                 const Array& q_norm, const Array& k_norm,
                                                 const Array& blk_pos, const NeoXRoPE& rope,
                                                 int B, int H_q, int H_kv, int d_h, float eps) {
    if (B == 0) {
        return {mx::zeros({0, H_q, d_h}, q_proj.dtype()), mx::zeros({0, H_kv, d_h}, k_proj.dtype())};
    }
    const int64_t q_cols = static_cast<int64_t>(H_q) * static_cast<int64_t>(d_h);
    const int64_t kv_cols = static_cast<int64_t>(H_kv) * static_cast<int64_t>(d_h);
    const int64_t total_heads = static_cast<int64_t>(H_q) + static_cast<int64_t>(H_kv);
    if (fused_draft_enabled() &&
        B >= 1 && H_q >= 1 && H_kv >= 1 &&
        d_h >= 16 && (d_h % 4) == 0 && d_h <= 256 &&
        q_cols <= std::numeric_limits<int>::max() &&
        kv_cols <= std::numeric_limits<int>::max() &&
        total_heads <= std::numeric_limits<int>::max() &&
        q_proj.ndim() == 2 && k_proj.ndim() == 2 &&
        q_proj.shape(0) == B && k_proj.shape(0) == B &&
        q_proj.shape(1) == q_row_stride && q_row_stride >= static_cast<int>(q_cols) &&
        k_proj.shape(1) == k_row_stride && k_col_offset >= 0 &&
        static_cast<int64_t>(k_col_offset) + kv_cols <= k_row_stride &&
        q_norm.ndim() == 1 && q_norm.shape(0) == d_h &&
        k_norm.ndim() == 1 && k_norm.shape(0) == d_h &&
        blk_pos.ndim() == 1 && blk_pos.shape(0) == B && blk_pos.dtype() == mx::int32 &&
        rope.inv_hi.ndim() == 1 && rope.inv_hi.shape(0) == d_h / 2 &&
        rope.inv_hi.dtype() == mx::float32 &&
        rope.inv_lo.ndim() == 1 && rope.inv_lo.shape(0) == d_h / 2 &&
        rope.inv_lo.dtype() == mx::float32 &&
        q_proj.dtype() == mx::bfloat16 && k_proj.dtype() == mx::bfloat16 &&
        q_norm.dtype() == mx::bfloat16 && k_norm.dtype() == mx::bfloat16) {
        static const auto kernel = vf::metal_kernel(
            "vf_dflash2_prep_qk_rope",
            {"q_in", "k_in", "qn", "kn", "pos", "inv_hi", "inv_lo", "dims", "fs"},
            {"q_out", "k_out"}, detail::prep_qk_rope_source(), "", true);
        const int tg = (d_h > 128) ? 64 : 32;
        const int32_t dims[8] = {H_q, H_kv, q_row_stride, k_row_stride, k_col_offset, 0, 0, 0};
        const float fs[8] = {eps, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        prep_qk_rope_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
        auto out = kernel({q_proj, k_proj, q_norm, k_norm, blk_pos, rope.inv_hi, rope.inv_lo,
                           Array(dims, {8}, mx::int32), Array(fs, {8}, mx::float32)},
                          {{B, H_q, d_h}, {B, H_kv, d_h}}, {mx::bfloat16, mx::bfloat16},
                          {tg, static_cast<int>(total_heads), B}, {tg, 1, 1},
                          {{"T", mx::bfloat16}, {"D", d_h}}, std::nullopt, false, {});
        return {std::move(out[0]), std::move(out[1])};
    }
    Array q_in = (q_proj.ndim() == 2 && q_proj.shape(1) != static_cast<int>(q_cols))
        ? mx::slice(q_proj, {0, 0}, {B, static_cast<int>(q_cols)})
        : q_proj;
    Array k_in = (k_proj.ndim() == 2 && (k_col_offset != 0 || k_proj.shape(1) != static_cast<int>(kv_cols)))
        ? mx::slice(k_proj, {0, k_col_offset}, {B, k_col_offset + static_cast<int>(kv_cols)})
        : k_proj;
    return prep_qk_rope_stock(q_in, k_in, q_norm, k_norm, blk_pos, rope, B, H_q, H_kv, d_h, eps);
}

inline std::pair<Array, Array> prep_qk_rope(const Array& q_proj, const Array& k_proj,
                                            const Array& q_norm, const Array& k_norm,
                                            const Array& blk_pos, const NeoXRoPE& rope,
                                            int B, int H_q, int H_kv, int d_h, float eps) {
    return prep_qk_rope_impl(q_proj, k_proj, H_q * d_h, H_kv * d_h, 0,
                             q_norm, k_norm, blk_pos, rope, B, H_q, H_kv, d_h, eps);
}

inline std::pair<Array, Array> prep_qk_rope_strided(const Array& q_proj, const Array& kv_proj,
                                                    const Array& q_norm, const Array& k_norm,
                                                    const Array& blk_pos, const NeoXRoPE& rope,
                                                    int B, int H_q, int H_kv, int d_h, float eps) {
    return prep_qk_rope_impl(q_proj, kv_proj, H_q * d_h, 2 * H_kv * d_h, 0,
                             q_norm, k_norm, blk_pos, rope, B, H_q, H_kv, d_h, eps);
}

inline Array swiglu_f32_bf16_stock(const Array& gate, const Array& up) {
    Array gf = mx::astype(gate, mx::float32);
    Array uf = mx::astype(up, mx::float32);
    return mx::astype(mx::multiply(mx::multiply(gf, mx::sigmoid(gf)), uf), mx::bfloat16);
}

inline Array swiglu_f32_bf16(const Array& gate, const Array& up) {
    const size_t total = gate.size();
    if (fused_draft_enabled() &&
        gate.dtype() == mx::bfloat16 && up.dtype() == mx::bfloat16 &&
        gate.shape() == up.shape() && total >= 8) {
        const size_t groups = (total + 3u) / 4u;
        const size_t tg = std::min<size_t>(groups, 256u);
        const size_t grid = ((groups + tg - 1u) / tg) * tg;
        if (grid <= static_cast<size_t>(std::numeric_limits<int>::max())) {
            static const auto kernel = vf::metal_kernel(
                "vf_dflash2_swiglu_f32_bf16", {"gate", "up", "dims"}, {"out"},
                detail::swiglu_f32_bf16_source(), "", true);
            const uint32_t dims[8] = {
                static_cast<uint32_t>(total & 0xffffffffu),
                static_cast<uint32_t>((total >> 32) & 0xffffffffu),
                0u, 0u, 0u, 0u, 0u, 0u};
            swiglu_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
            return kernel({gate, up, Array(dims, {8}, mx::uint32)},
                          {gate.shape()}, {mx::bfloat16},
                          {static_cast<int>(grid), 1, 1}, {static_cast<int>(tg), 1, 1},
                          {}, std::nullopt, false, {})[0];
        }
    }
    return swiglu_f32_bf16_stock(gate, up);
}

inline Array swiglu_f32_bf16_stacked(const Array& gu) {
    if (gu.ndim() != 2 || (gu.shape(1) % 2) != 0) {
        throw std::invalid_argument("swiglu_f32_bf16_stacked: expected 2D [B, 2*I]");
    }
    const int B = gu.shape(0);
    const int I = gu.shape(1) / 2;
    if (B == 0 || I == 0) {
        return mx::zeros({B, I}, mx::bfloat16);
    }
    const size_t total = static_cast<size_t>(B) * static_cast<size_t>(I);
    if (fused_draft_enabled() && gu.dtype() == mx::bfloat16 && total >= 8) {
        const size_t groups_x = (static_cast<size_t>(I) + 3u) / 4u;
        const size_t tg_x = std::min<size_t>(groups_x, 256u);
        const size_t gx = ((groups_x + tg_x - 1u) / tg_x) * tg_x;
        if (gx <= static_cast<size_t>(std::numeric_limits<int>::max())) {
            static const auto kernel = vf::metal_kernel(
                "vf_dflash2_swiglu_f32_bf16_stacked", {"gu", "dims"}, {"out"},
                detail::swiglu_f32_bf16_stacked_source(), "", true);
            const uint32_t dims[8] = {
                static_cast<uint32_t>(I), static_cast<uint32_t>(B), 0u, 0u, 0u, 0u, 0u, 0u};
            swiglu_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
            return kernel({gu, Array(dims, {8}, mx::uint32)},
                          {{B, I}}, {mx::bfloat16},
                          {static_cast<int>(gx), B, 1}, {static_cast<int>(tg_x), 1, 1},
                          {}, std::nullopt, false, {})[0];
        }
    }
    return swiglu_f32_bf16_stock(mx::slice(gu, {0, 0}, {B, I}), mx::slice(gu, {0, I}, {B, 2 * I}));
}

// GPU top-k over BF16, FP16 or FP32 logits without an FP32 copy of the vocabulary. The
// result is the k best under (larger value, lower token ID), best first, with the FP32
// value of each logit bit for bit.
inline std::pair<Array, Array> top_candidates_device(const Array& logits, int valid_vocab, int k) {
    static const auto span_kernel = vf::metal_kernel(
        "vf_dflash2_topk_bf16_span64", {"inp", "dims"}, {"part_key", "part_idx"},
        detail::topk_span_source(), detail::topk_header());
    static const auto merge_kernel = vf::metal_kernel(
        "vf_dflash2_topk_merge64", {"part_key", "part_idx", "inp", "dims"}, {"ids", "vals"},
        detail::topk_merge_source(), detail::topk_header());
    const int rows = logits.shape(0);
    const int32_t dims[2] = {valid_vocab, logits.shape(1)};
    const Array shape(dims, {2}, mx::int32);
    auto parts = span_kernel({logits, shape},
                             {{rows, detail::topk_spans, k}, {rows, detail::topk_spans, k}}, {mx::uint32, mx::uint32},
                             {detail::topk_spans * detail::topk_threads, rows, 1}, {detail::topk_threads, 1, 1},
                             {{"T", logits.dtype()}, {"K", k}}, std::nullopt, false, {});
    auto out = merge_kernel({parts[0], parts[1], logits, shape},
                            {{rows, k}, {rows, k}}, {mx::int32, mx::float32},
                            {detail::topk_threads, rows, 1}, {detail::topk_threads, 1, 1},
                            {{"T", logits.dtype()}, {"K", k}}, std::nullopt, false, {});
    return {out[0], out[1]};
}

inline std::pair<Array, Array> top_candidates(const Array& logits, int valid_vocab, int k) {
    const auto dtype = logits.dtype();
    if (mx::default_device() == mx::Device::gpu && k < valid_vocab && k <= detail::topk_max_k &&
        (dtype == mx::bfloat16 || dtype == mx::float16 || dtype == mx::float32)) {
        return top_candidates_device(logits, valid_vocab, k);
    }
    return top_candidates_reference(logits, valid_vocab, k);
}

class DFlash2Model;

struct DFlash2State {
    int num_layers = 0, num_kv_heads = 0, head_dim = 0, sliding_window = 2048, ring_capacity = 2064;
    int write_cursor = 0, valid_count = 0, next_pos = 0;
    // [num_layers, 2 (K, V), num_kv_heads, ring_capacity, head_dim] BF16.
    Array ring{0.0f};
    std::vector<int> ring_positions;

    DFlash2State() = default;
    explicit DFlash2State(const DFlash2Config& cfg)
        : num_layers(cfg.num_hidden_layers), num_kv_heads(cfg.num_key_value_heads),
          head_dim(cfg.head_dim), sliding_window(cfg.sliding_window),
          ring_capacity(cfg.sliding_window + std::max(cfg.block_size, 16)),
          ring(mx::zeros({num_layers, 2, num_kv_heads, ring_capacity, head_dim}, mx::bfloat16)),
          ring_positions(static_cast<size_t>(ring_capacity), -1) {}

    int committed_length() const { return next_pos; }
    void reset() { write_cursor = valid_count = next_pos = 0; std::fill(ring_positions.begin(), ring_positions.end(), -1); }

    // The `take` newest rows of one layer's K (kind 0) or V (kind 1), oldest first:
    // [1, num_kv_heads, take, head_dim].
    Array history(int layer, int kind, int take) const {
        if (take <= 0) return mx::zeros({1, num_kv_heads, 0, head_dim}, mx::bfloat16);
        const int s0 = (write_cursor - take + ring_capacity) % ring_capacity;
        auto part = [&](int begin, int end) {
            return mx::slice(ring, {layer, kind, 0, begin, 0}, {layer + 1, kind + 1, num_kv_heads, end, head_dim});
        };
        Array sl = (s0 + take <= ring_capacity)
            ? part(s0, s0 + take)
            : mx::concatenate({part(s0, ring_capacity), part(0, s0 + take - ring_capacity)}, 3);
        return mx::reshape(sl, {1, num_kv_heads, take, head_dim});
    }

    std::vector<int> recent_positions(int take) const {
        std::vector<int> out(static_cast<size_t>(take));
        const int s0 = (write_cursor - take + ring_capacity) % ring_capacity;
        for (int i = 0; i < take; ++i) out[static_cast<size_t>(i)] = ring_positions[static_cast<size_t>((s0 + i) % ring_capacity)];
        return out;
    }

    inline void commit_context(const DFlash2Model& model, const Array& tap_concat, const std::vector<int>& positions);
    template <class LmHeadFn>
    DFlash2Proposal propose_block(const DFlash2Model& model, uint32_t anchor_token_id, const Array& embed_tokens,
                                  LmHeadFn&& lm_head_fn, const sampling::Params& sample = {},
                                  int query_pos_override = -1) const;
};

// Block attention of one draft layer over the newest `hist_len` ring rows and the block
// keys: q [B, H_q, d], k_blk and v_blk [B, H_kv, d], result [B, H_q * d]. Stock MLX graph
// (ring copy, concatenation, boolean mask and fused SDPA).
inline Array attend_ring_reference(const Array& q, const Array& k_blk, const Array& v_blk, const DFlash2State& st,
                                   int layer, int P, int hist_len, const DFlash2Config& cfg) {
    const int B = q.shape(0), H_q = q.shape(1), d_h = q.shape(2), total_k = hist_len + B;
    const auto hist_pos = st.recent_positions(hist_len);
    std::vector<uint8_t> mask_vals(static_cast<size_t>(B) * static_cast<size_t>(total_k), 0);
    for (int r = 0; r < B; ++r) {
        const int qp = P + r;
        for (int j = 0; j < total_k; ++j) {
            const int kp = (j < hist_len) ? hist_pos[static_cast<size_t>(j)] : (P + j - hist_len);
            const bool ok = kp >= 0 && (j >= hist_len || kp < P) && (qp - kp) < cfg.sliding_window &&
                            (cfg.is_causal ? (kp <= qp) : (kp <= P + B - 1));
            mask_vals[static_cast<size_t>(r) * static_cast<size_t>(total_k) + static_cast<size_t>(j)] = ok ? 1 : 0;
        }
    }
    Array attn_mask(reinterpret_cast<const bool*>(mask_vals.data()), {1, 1, B, total_k}, mx::bool_);
    Array k4 = mx::expand_dims(mx::transpose(k_blk, {1, 0, 2}), 0);
    Array v4 = mx::expand_dims(mx::transpose(v_blk, {1, 0, 2}), 0);
    Array k_all = hist_len > 0 ? mx::concatenate({st.history(layer, 0, hist_len), k4}, 2) : k4;
    Array v_all = hist_len > 0 ? mx::concatenate({st.history(layer, 1, hist_len), v4}, 2) : v4;
    Array attn_out = mx::fast::scaled_dot_product_attention(
        mx::expand_dims(mx::transpose(q, {1, 0, 2}), 0), k_all, v_all,
        1.0f / std::sqrt(static_cast<float>(d_h)), -1, "", attn_mask);
    return mx::reshape(mx::transpose(mx::squeeze(attn_out, 0), {1, 0, 2}), {B, H_q * d_h});
}

// The same attention read in place on the GPU. `ring_pos` is `st.ring_positions` on the
// device.
inline Array attend_ring_swa(const Array& q, const Array& k_blk, const Array& v_blk, const DFlash2State& st,
                             const Array& ring_pos, int layer, int P, int hist_len, const DFlash2Config& cfg,
                             int v_row_stride = 0, int v_col_offset = 0, bool row_tiled = false) {
    if (q.ndim() != 3 || k_blk.ndim() != 3) {
        throw std::invalid_argument("attend_ring_swa: q and k_blk must be 3D");
    }
    const int B = q.shape(0), H_q = q.shape(1), d_h = q.shape(2), H_kv = k_blk.shape(1);
    if (B == 0) {
        return mx::zeros({0, H_q * d_h}, q.dtype());
    }
    const int64_t kv_cols = static_cast<int64_t>(H_kv) * static_cast<int64_t>(d_h);
    if (v_row_stride < 0 || v_col_offset < 0) {
        throw std::invalid_argument("attend_ring_swa: negative v_row_stride or v_col_offset");
    }
    const int64_t eff_v_stride = (v_row_stride > 0) ? static_cast<int64_t>(v_row_stride) : kv_cols;
    if (eff_v_stride > std::numeric_limits<int>::max() ||
        static_cast<int64_t>(v_col_offset) + kv_cols > eff_v_stride) {
        throw std::invalid_argument("attend_ring_swa: v_col_offset and kv width exceed v_row_stride");
    }
    if (v_blk.ndim() == 3) {
        if (v_blk.shape(0) != B || v_blk.shape(1) != H_kv || v_blk.shape(2) != d_h ||
            v_row_stride > 0 || v_col_offset != 0) {
            throw std::invalid_argument("attend_ring_swa: 3D v_blk shape or stride mismatch");
        }
    } else if (v_blk.ndim() == 2) {
        if (v_blk.shape(0) != B || static_cast<int64_t>(v_blk.shape(1)) != eff_v_stride) {
            throw std::invalid_argument("attend_ring_swa: 2D v_blk shape does not match v_row_stride");
        }
    } else {
        throw std::invalid_argument("attend_ring_swa: v_blk must be 2D or 3D");
    }
    if (static_cast<int64_t>(B) * eff_v_stride > static_cast<int64_t>(v_blk.size())) {
        throw std::invalid_argument("attend_ring_swa: v_blk too small for B * v_row_stride");
    }
    static const auto kernel = vf::metal_kernel(
        "vf_dflash2_attend_ring_swa", {"q", "kb", "vb", "ring", "rpos", "dims", "fs"}, {"part_o", "part_ml"},
        detail::attend_source());
    static const auto tiled_kernel = vf::metal_kernel(
        "vf_dflash2_attend_ring_swa_tiled", {"q", "kb", "vb", "ring", "rpos", "dims", "fs"}, {"part_o", "part_ml"},
        detail::attend_tiled_source());
    static const auto merge = vf::metal_kernel(
        "vf_dflash2_attend_merge", {"part_o", "part_ml", "dims"}, {"out"}, detail::attend_merge_source());
    const bool use_tiled = row_tiled && B >= 2 && B <= 8 && (d_h % 4) == 0 && d_h <= 128 &&
                           q.dtype() == mx::bfloat16 && k_blk.dtype() == mx::bfloat16 &&
                           v_blk.dtype() == mx::bfloat16 && st.ring.dtype() == mx::bfloat16;
    const int gqa = H_q / H_kv;
    const int gqa_tile = (gqa % 4 == 0) ? 4 : ((gqa % 3 == 0) ? 3 : ((gqa % 2 == 0) ? 2 : 1));
    const int split_keys = use_tiled ? 256 : detail::attend_span;
    const int splits = (hist_len + B + split_keys - 1) / split_keys;
    const int32_t dims[14] = {B, H_q, H_kv, st.ring_capacity, layer, st.write_cursor, hist_len, P,
                              cfg.sliding_window, cfg.is_causal ? 1 : 0, splits,
                              static_cast<int32_t>(eff_v_stride), v_col_offset, split_keys};
    const float scale = 1.0f / std::sqrt(static_cast<float>(d_h));
    auto parts = use_tiled
        ? tiled_kernel({q, k_blk, v_blk, st.ring, ring_pos, Array(dims, {14}, mx::int32), Array(&scale, {1}, mx::float32)},
                       {{B * H_q * splits * d_h}, {B * H_q * splits * 2}}, {mx::float32, mx::float32},
                       {32 * detail::attend_simdgroups * splits, H_q / gqa_tile, 1}, {32 * detail::attend_simdgroups, 1, 1},
                       {{"D", d_h}, {"GQA_TILE", gqa_tile}}, std::nullopt, false, {})
        : kernel({q, k_blk, v_blk, st.ring, ring_pos, Array(dims, {14}, mx::int32), Array(&scale, {1}, mx::float32)},
                 {{B * H_q * splits * d_h}, {B * H_q * splits * 2}}, {mx::float32, mx::float32},
                 {32 * detail::attend_simdgroups * splits, H_q, B}, {32 * detail::attend_simdgroups, 1, 1},
                 {{"D", d_h}}, std::nullopt, false, {});
    const int32_t merge_dims[2] = {H_q, splits};
    return merge({parts[0], parts[1], Array(merge_dims, {2}, mx::int32)}, {{B, H_q * d_h}}, {q.dtype()},
                 {32, H_q, B}, {32, 1, 1}, {{"T", q.dtype()}, {"D", d_h}}, std::nullopt, false, {})[0];
}

// Batched GPU ring attention across W in {2, 3, 4} independent lanes.
// Reads un-sliced q [W*B, H_q, d_h], k_blk [W*B, H_kv, d_h], v_blk [W*B, ...] and each
// lane's ring/rpos in two z-grid launches, matching per-lane attend_ring_swa at 0 ULP.
inline Array attend_ring_swa_batch(
    const Array& q, const Array& k_blk, const Array& v_blk,
    std::span<const DFlash2State* const> states, std::span<const Array> ring_pos_list,
    int layer, std::span<const int> Ps, std::span<const int> hist_lens, const DFlash2Config& cfg,
    int v_row_stride = 0, int v_col_offset = 0, bool row_tiled = false) {
    const int W = static_cast<int>(states.size());
    if (W < 2 || W > 4) {
        throw std::invalid_argument("attend_ring_swa_batch: W must be in {2, 3, 4}");
    }
    if (static_cast<int>(ring_pos_list.size()) != W || static_cast<int>(Ps.size()) != W ||
        static_cast<int>(hist_lens.size()) != W) {
        throw std::invalid_argument("attend_ring_swa_batch: lane metadata size mismatch");
    }
    for (int w = 0; w < W; ++w) {
        if (!states[static_cast<size_t>(w)]) {
            throw std::invalid_argument("attend_ring_swa_batch: null state");
        }
        if (ring_pos_list[static_cast<size_t>(w)].dtype() != mx::int32) {
            throw std::invalid_argument("attend_ring_swa_batch: rpos must be int32");
        }
    }
    if (q.ndim() != 3 || k_blk.ndim() != 3) {
        throw std::invalid_argument("attend_ring_swa_batch: q and k_blk must be 3D");
    }
    const int WB = q.shape(0), H_q = q.shape(1), d_h = q.shape(2), H_kv = k_blk.shape(1);
    if (H_q <= 0 || H_kv <= 0 || (H_q % H_kv) != 0 || d_h <= 0) {
        throw std::invalid_argument("attend_ring_swa_batch: invalid head geometry");
    }
    if ((WB % W) != 0 || k_blk.shape(0) != WB || k_blk.shape(2) != d_h) {
        throw std::invalid_argument("attend_ring_swa_batch: q/k_blk shape mismatch");
    }
    if (layer < 0) {
        throw std::invalid_argument("attend_ring_swa_batch: negative layer");
    }
    for (int w = 0; w < W; ++w) {
        const auto& st = *states[static_cast<size_t>(w)];
        if (st.ring.ndim() != 5 || st.ring_capacity <= 0 || layer >= st.ring.shape(0) ||
            st.ring.shape(1) != 2 || st.ring.shape(2) != H_kv ||
            st.ring.shape(3) != st.ring_capacity || st.ring.shape(4) != d_h) {
            throw std::invalid_argument("attend_ring_swa_batch: ring shape or layer mismatch");
        }
        if (st.write_cursor < 0 || st.write_cursor >= st.ring_capacity) {
            throw std::invalid_argument("attend_ring_swa_batch: write_cursor out of range");
        }
        if (ring_pos_list[static_cast<size_t>(w)].ndim() != 1 ||
            ring_pos_list[static_cast<size_t>(w)].shape(0) < st.ring_capacity) {
            throw std::invalid_argument("attend_ring_swa_batch: rpos shape mismatch");
        }
        const int hlen = hist_lens[static_cast<size_t>(w)];
        if (hlen < 0 || hlen > st.ring_capacity) {
            throw std::invalid_argument("attend_ring_swa_batch: hist_len out of range");
        }
    }
    const int B = WB / W;
    if (B == 0) {
        return mx::zeros({0, H_q * d_h}, q.dtype());
    }
    const int64_t kv_cols = static_cast<int64_t>(H_kv) * static_cast<int64_t>(d_h);
    if (v_row_stride < 0 || v_col_offset < 0) {
        throw std::invalid_argument("attend_ring_swa_batch: negative v_row_stride or v_col_offset");
    }
    const int64_t eff_v_stride = (v_row_stride > 0) ? static_cast<int64_t>(v_row_stride) : kv_cols;
    if (eff_v_stride > std::numeric_limits<int>::max() ||
        static_cast<int64_t>(v_col_offset) + kv_cols > eff_v_stride) {
        throw std::invalid_argument("attend_ring_swa_batch: v_col_offset and kv width exceed v_row_stride");
    }
    if (v_blk.ndim() == 3) {
        if (v_blk.shape(0) != WB || v_blk.shape(1) != H_kv || v_blk.shape(2) != d_h ||
            v_row_stride > 0 || v_col_offset != 0) {
            throw std::invalid_argument("attend_ring_swa_batch: 3D v_blk shape or stride mismatch");
        }
    } else if (v_blk.ndim() == 2) {
        if (v_blk.shape(0) != WB || static_cast<int64_t>(v_blk.shape(1)) != eff_v_stride) {
            throw std::invalid_argument("attend_ring_swa_batch: 2D v_blk shape does not match v_row_stride");
        }
    } else {
        throw std::invalid_argument("attend_ring_swa_batch: v_blk must be 2D or 3D");
    }
    if (static_cast<int64_t>(WB) * eff_v_stride > static_cast<int64_t>(v_blk.size())) {
        throw std::invalid_argument("attend_ring_swa_batch: v_blk too small for W * B * v_row_stride");
    }
    const auto ring_dtype = states[0]->ring.dtype();
    for (int w = 1; w < W; ++w) {
        if (states[static_cast<size_t>(w)]->ring.dtype() != ring_dtype) {
            throw std::invalid_argument("attend_ring_swa_batch: mismatched ring dtypes across lanes");
        }
    }
    static const auto batch_kernel = vf::metal_kernel(
        "vf_dflash2_attend_ring_swa_batch",
        {"q", "kb", "vb", "ring0", "ring1", "ring2", "ring3", "rpos0", "rpos1", "rpos2", "rpos3", "dims", "fs"},
        {"part_o", "part_ml"}, detail::attend_batch_source());
    static const auto tiled_batch_kernel = vf::metal_kernel(
        "vf_dflash2_attend_ring_swa_tiled_batch",
        {"q", "kb", "vb", "ring0", "ring1", "ring2", "ring3", "rpos0", "rpos1", "rpos2", "rpos3", "dims", "fs"},
        {"part_o", "part_ml"}, detail::attend_tiled_batch_source());
    static const auto merge_batch = vf::metal_kernel(
        "vf_dflash2_attend_merge_batch", {"part_o", "part_ml", "dims"}, {"out"},
        detail::attend_merge_batch_source());
    const bool use_tiled = row_tiled && B >= 2 && B <= 8 && (d_h % 4) == 0 && d_h <= 128 &&
                           q.dtype() == mx::bfloat16 && k_blk.dtype() == mx::bfloat16 &&
                           v_blk.dtype() == mx::bfloat16 && ring_dtype == mx::bfloat16;
    const int gqa = H_q / H_kv;
    const int gqa_tile = (gqa % 4 == 0) ? 4 : ((gqa % 3 == 0) ? 3 : ((gqa % 2 == 0) ? 2 : 1));
    const int split_keys = use_tiled ? 256 : detail::attend_span;
    int32_t lane_splits[4] = {1, 1, 1, 1};
    int max_splits = 1;
    int32_t dims[27] = {};
    for (int w = 0; w < W; ++w) {
        const int hlen = hist_lens[static_cast<size_t>(w)];
        const int sw = (hlen + B + split_keys - 1) / split_keys;
        lane_splits[w] = sw;
        if (sw > max_splits) {
            max_splits = sw;
        }
        dims[11 + w * 4 + 0] = states[static_cast<size_t>(w)]->ring_capacity;
        dims[11 + w * 4 + 1] = states[static_cast<size_t>(w)]->write_cursor;
        dims[11 + w * 4 + 2] = hlen;
        dims[11 + w * 4 + 3] = Ps[static_cast<size_t>(w)];
    }
    dims[0] = B;
    dims[1] = H_q;
    dims[2] = H_kv;
    dims[3] = layer;
    dims[4] = cfg.sliding_window;
    dims[5] = cfg.is_causal ? 1 : 0;
    dims[6] = max_splits;
    dims[7] = static_cast<int32_t>(eff_v_stride);
    dims[8] = v_col_offset;
    dims[9] = split_keys;
    dims[10] = W;
    const float scale = 1.0f / std::sqrt(static_cast<float>(d_h));
    const Array& r0 = states[0]->ring;
    const Array& r1 = states[1]->ring;
    const Array& r2 = (W > 2) ? states[2]->ring : r0;
    const Array& r3 = (W > 3) ? states[3]->ring : r0;
    const Array& p0 = ring_pos_list[0];
    const Array& p1 = ring_pos_list[1];
    const Array& p2 = (W > 2) ? ring_pos_list[2] : p0;
    const Array& p3 = (W > 3) ? ring_pos_list[3] : p0;
    batch_swa_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
    auto parts = use_tiled
        ? tiled_batch_kernel(
              {q, k_blk, v_blk, r0, r1, r2, r3, p0, p1, p2, p3, Array(dims, {27}, mx::int32),
               Array(&scale, {1}, mx::float32)},
              {{WB * H_q * max_splits * d_h}, {WB * H_q * max_splits * 2}}, {mx::float32, mx::float32},
              {32 * detail::attend_simdgroups * max_splits, H_q / gqa_tile, W},
              {32 * detail::attend_simdgroups, 1, 1}, {{"D", d_h}, {"GQA_TILE", gqa_tile}},
              std::nullopt, false, {})
        : batch_kernel(
              {q, k_blk, v_blk, r0, r1, r2, r3, p0, p1, p2, p3, Array(dims, {27}, mx::int32),
               Array(&scale, {1}, mx::float32)},
              {{WB * H_q * max_splits * d_h}, {WB * H_q * max_splits * 2}}, {mx::float32, mx::float32},
              {32 * detail::attend_simdgroups * max_splits, H_q, WB},
              {32 * detail::attend_simdgroups, 1, 1}, {{"T", ring_dtype}, {"D", d_h}},
              std::nullopt, false, {});
    const int32_t merge_dims[7] = {B, H_q, max_splits, lane_splits[0], lane_splits[1], lane_splits[2], lane_splits[3]};
    return merge_batch({parts[0], parts[1], Array(merge_dims, {7}, mx::int32)}, {{WB, H_q * d_h}}, {q.dtype()},
                       {32, H_q, WB}, {32, 1, 1}, {{"T", q.dtype()}, {"D", d_h}}, std::nullopt, false, {})[0];
}

class DFlash2Model {
    NeoXRoPE rope_;

public:
    DFlash2Config config;
    DFlash2Weights weights;

private:
    // Every layer's k_norm weight, [num_layers, head_dim], for the fused commit kernel.
    Array k_norms_;
    // Stacked projections gated by a private-stream 0-ULP probe. Per-layer LinearProj
    // members become zero-copy axis-0 views so resident memory does not grow.
    int probed_block_size_ = 0;
    std::optional<LinearProj> absorb_kv_proj_;
    std::vector<LinearProj> layer_kv_projs_;
    std::vector<std::optional<LinearProj>> layer_gate_up_projs_;

    static Array stack_k_norms(const DFlash2Weights& w) {
        std::vector<Array> norms;
        norms.reserve(w.layers.size());
        for (const auto& layer : w.layers) norms.push_back(layer.k_norm);
        Array stacked = mx::stack(norms, 0);
        mx::eval(stacked);
        return stacked;
    }

    void init_stacked_projections() {
        const size_t L = weights.layers.size();
        probed_block_size_ = 0;
        absorb_kv_proj_.reset();
        layer_kv_projs_.clear();
        layer_gate_up_projs_.assign(L, std::nullopt);
        if (L == 0 || mx::default_device() != mx::Device::gpu) {
            return;
        }
        const int D = config.hidden_size;
        const int kv_dim = config.kv_dim();
        const int I = config.intermediate_size;
        const int B = config.block_size;
        if (D <= 0 || kv_dim <= 0 || I <= 0 || B <= 0) {
            return;
        }
        struct StreamDrainGuard {
            mx::Stream s;
            ~StreamDrainGuard() noexcept {
                try {
                    mx::synchronize(s);
                } catch (...) {
                }
            }
        };
        try {
            // Drain default stream so prior weight loads finish before the private stream reads them.
            mx::synchronize();
            static thread_local const auto stream = vf::new_stream(mx::Device::gpu);
            const StreamDrainGuard drain{stream};
            const mx::StreamContext scope(stream);

            Array xb = mx::astype(
                mx::random::normal({B, D}, mx::float32, 0.0f, 1.0f, mx::random::key(0x64663238u)),
                mx::bfloat16);
            mx::eval(xb);

            // Build all stacked candidates and zero-copy views in locals before mutating members.
            std::optional<LinearProj> next_absorb_kv;
            std::vector<LinearProj> next_layer_kvs;
            std::vector<LinearProj> next_k_views;
            std::vector<LinearProj> next_v_views;
            std::vector<std::optional<LinearProj>> next_gate_ups(L, std::nullopt);
            std::vector<std::optional<LinearProj>> next_gate_views(L, std::nullopt);
            std::vector<std::optional<LinearProj>> next_up_views(L, std::nullopt);

            // 1. Stack all layers' {k_proj, v_proj} into absorb_kv_proj_ ([2*L*kv_dim, D]).
            std::vector<const LinearProj*> kv_ptrs;
            kv_ptrs.reserve(2 * L);
            bool kv_ok = true;
            for (size_t l = 0; l < L; ++l) {
                const auto& lw = weights.layers[l];
                if (lw.k_proj.out_dim != kv_dim || lw.v_proj.out_dim != kv_dim ||
                    lw.k_proj.in_dim != D || lw.v_proj.in_dim != D) {
                    kv_ok = false;
                    break;
                }
                if (l > 0 && !detail::compatible_for_stack(weights.layers[0].k_proj, lw.k_proj)) {
                    kv_ok = false;
                    break;
                }
                if (!detail::compatible_for_stack(weights.layers[0].k_proj, lw.v_proj)) {
                    kv_ok = false;
                    break;
                }
                kv_ptrs.push_back(&lw.k_proj);
                kv_ptrs.push_back(&lw.v_proj);
            }
            if (kv_ok && !kv_ptrs.empty()) {
                LinearProj cand = detail::stack_linear_projs(kv_ptrs);
                std::vector<LinearProj> cand_layer_kvs;
                cand_layer_kvs.reserve(L);
                for (size_t l = 0; l < L; ++l) {
                    const int row0 = static_cast<int>(2 * l) * kv_dim;
                    cand_layer_kvs.push_back(detail::slice_linear_proj(cand, row0, row0 + 2 * kv_dim));
                }
                bool bit_exact = true;
                for (int m = 1; m <= B && bit_exact; ++m) {
                    Array xm = (m == B) ? xb : mx::slice(xb, {0, 0}, {m, D});
                    Array y_all = cand.project(xm);
                    for (size_t l = 0; l < L && bit_exact; ++l) {
                        const auto& lw = weights.layers[l];
                        const int col_k = static_cast<int>(2 * l) * kv_dim;
                        const int col_v = col_k + kv_dim;
                        Array yk_ref = lw.k_proj.project(xm);
                        Array yv_ref = lw.v_proj.project(xm);
                        if (!detail::same_bits(mx::slice(y_all, {0, col_k}, {m, col_v}), yk_ref) ||
                            !detail::same_bits(mx::slice(y_all, {0, col_v}, {m, col_v + kv_dim}), yv_ref)) {
                            bit_exact = false;
                            break;
                        }
                        if (m == B) {
                            Array y_lkv = cand_layer_kvs[l].project(xm);
                            if (!detail::same_bits(mx::slice(y_lkv, {0, 0}, {m, kv_dim}), yk_ref) ||
                                !detail::same_bits(mx::slice(y_lkv, {0, kv_dim}, {m, 2 * kv_dim}), yv_ref)) {
                                bit_exact = false;
                                break;
                            }
                        }
                    }
                }
                if (bit_exact) {
                    Array y_all_exact = cand.project(xb, true);
                    for (size_t l = 0; l < L && bit_exact; ++l) {
                        const auto& lw = weights.layers[l];
                        const int col_k = static_cast<int>(2 * l) * kv_dim;
                        const int col_v = col_k + kv_dim;
                        Array yk_ref = lw.k_proj.project(xb, true);
                        Array yv_ref = lw.v_proj.project(xb, true);
                        Array y_lkv_exact = cand_layer_kvs[l].project(xb, true);
                        if (!detail::same_bits(mx::slice(y_all_exact, {0, col_k}, {B, col_v}), yk_ref) ||
                            !detail::same_bits(mx::slice(y_all_exact, {0, col_v}, {B, col_v + kv_dim}), yv_ref) ||
                            !detail::same_bits(mx::slice(y_lkv_exact, {0, 0}, {B, kv_dim}), yk_ref) ||
                            !detail::same_bits(mx::slice(y_lkv_exact, {0, kv_dim}, {B, 2 * kv_dim}), yv_ref)) {
                            bit_exact = false;
                            break;
                        }
                    }
                }
                if (bit_exact) {
                    next_k_views.reserve(L);
                    next_v_views.reserve(L);
                    for (size_t l = 0; l < L; ++l) {
                        const int row0 = static_cast<int>(2 * l) * kv_dim;
                        next_k_views.push_back(detail::slice_linear_proj(cand, row0, row0 + kv_dim));
                        next_v_views.push_back(detail::slice_linear_proj(cand, row0 + kv_dim, row0 + 2 * kv_dim));
                    }
                    next_absorb_kv = std::move(cand);
                    next_layer_kvs = std::move(cand_layer_kvs);
                }
            }

            // 2. Stack each layer's {gate_proj, up_proj} into layer_gate_up_projs_[l] ([2*I, D]).
            for (size_t l = 0; l < L; ++l) {
                const auto& lw = weights.layers[l];
                if (lw.gate_proj.out_dim != I || lw.up_proj.out_dim != I ||
                    lw.gate_proj.in_dim != D || lw.up_proj.in_dim != D ||
                    !detail::compatible_for_stack(lw.gate_proj, lw.up_proj)) {
                    continue;
                }
                const std::array<const LinearProj*, 2> gu_ptrs{&lw.gate_proj, &lw.up_proj};
                LinearProj cand = detail::stack_linear_projs(gu_ptrs);
                Array y_gu = cand.project(xb);
                Array yg_ref = lw.gate_proj.project(xb);
                Array yu_ref = lw.up_proj.project(xb);
                bool gu_exact = detail::same_bits(mx::slice(y_gu, {0, 0}, {B, I}), yg_ref) &&
                                detail::same_bits(mx::slice(y_gu, {0, I}, {B, 2 * I}), yu_ref);
                if (gu_exact) {
                    Array y_gu_exact = cand.project(xb, true);
                    Array yg_ref_exact = lw.gate_proj.project(xb, true);
                    Array yu_ref_exact = lw.up_proj.project(xb, true);
                    gu_exact = detail::same_bits(mx::slice(y_gu_exact, {0, 0}, {B, I}), yg_ref_exact) &&
                               detail::same_bits(mx::slice(y_gu_exact, {0, I}, {B, 2 * I}), yu_ref_exact);
                }
                if (gu_exact) {
                    next_gate_views[l] = detail::slice_linear_proj(cand, 0, I);
                    next_up_views[l] = detail::slice_linear_proj(cand, I, 2 * I);
                    next_gate_ups[l] = std::move(cand);
                }
            }

            // Commit all validated stacked weights and zero-copy views atomically.
            if (next_absorb_kv.has_value()) {
                absorb_kv_proj_ = std::move(next_absorb_kv);
                layer_kv_projs_ = std::move(next_layer_kvs);
                for (size_t l = 0; l < L; ++l) {
                    weights.layers[l].k_proj = std::move(next_k_views[l]);
                    weights.layers[l].v_proj = std::move(next_v_views[l]);
                }
            }
            for (size_t l = 0; l < L; ++l) {
                if (next_gate_ups[l].has_value()) {
                    layer_gate_up_projs_[l] = std::move(next_gate_ups[l]);
                    weights.layers[l].gate_proj = std::move(*next_gate_views[l]);
                    weights.layers[l].up_proj = std::move(*next_up_views[l]);
                }
            }
            probed_block_size_ = B;
        } catch (const std::exception&) {
            probed_block_size_ = 0;
            absorb_kv_proj_.reset();
            layer_kv_projs_.clear();
            layer_gate_up_projs_.assign(L, std::nullopt);
        }
    }

public:
    DFlash2Model(const DFlash2Config& cfg, DFlash2Weights w)
        : rope_(cfg.rope_theta, cfg.head_dim), config(cfg), weights(std::move(w)), k_norms_(stack_k_norms(weights)) {
        init_stacked_projections();
    }

    bool has_stacked_absorb_kv() const { return absorb_kv_proj_.has_value(); }
    bool has_stacked_layer_kv(int layer) const {
        return layer >= 0 && static_cast<size_t>(layer) < layer_kv_projs_.size();
    }
    bool has_stacked_gate_up(int layer) const {
        return layer >= 0 && static_cast<size_t>(layer) < layer_gate_up_projs_.size() &&
               layer_gate_up_projs_[static_cast<size_t>(layer)].has_value();
    }
    int probed_block_size() const { return probed_block_size_; }
    const LinearProj* stacked_absorb_kv_proj() const {
        return absorb_kv_proj_.has_value() ? &(*absorb_kv_proj_) : nullptr;
    }
    const LinearProj* stacked_layer_kv_proj(int layer) const {
        return has_stacked_layer_kv(layer) ? &layer_kv_projs_[static_cast<size_t>(layer)] : nullptr;
    }
    const LinearProj* stacked_gate_up_proj(int layer) const {
        return has_stacked_gate_up(layer) ? &(*layer_gate_up_projs_[static_cast<size_t>(layer)]) : nullptr;
    }

    static DFlash2Model load(const DFlash2Config& cfg, std::unordered_map<std::string, Array> tensors,
                             DraftQuant quant = DraftQuant::Bf16) { return {cfg, DFlash2Weights::load(cfg, std::move(tensors), quant)}; }
    DFlash2State create_state() const { return DFlash2State(config); }

    // Ring rows [num_layers, 2, num_kv_heads, rows, head_dim] of the normalized context
    // h_ctx [rows, hidden_size] at `positions` [rows]. Stock MLX graph.
    Array absorb_rows_reference(const Array& h_ctx, const Array& positions, bool exact_lanes = false) const {
        const int rows = h_ctx.shape(0), H_kv = config.num_key_value_heads, d_h = config.head_dim;
        if (rows == 0) {
            return mx::zeros({config.num_hidden_layers, 2, H_kv, 0, d_h}, h_ctx.dtype());
        }
        std::vector<Array> layers;
        layers.reserve(static_cast<size_t>(config.num_hidden_layers));
        for (const auto& lw : weights.layers) {
            Array k = mx::fast::rms_norm(mx::reshape(lw.k_proj.project(h_ctx, exact_lanes), {rows, H_kv, d_h}), lw.k_norm, config.rms_norm_eps);
            Array k_hm = mx::transpose(apply_neox_rope_precise(k, positions, rope_), {1, 0, 2});
            Array v_hm = mx::transpose(mx::reshape(lw.v_proj.project(h_ctx, exact_lanes), {rows, H_kv, d_h}), {1, 0, 2});
            layers.push_back(mx::stack({k_hm, v_hm}, 0));
        }
        return mx::stack(layers, 0);
    }

    // The same rows from one fused GPU kernel over the stacked K and V projections.
    Array absorb_rows(const Array& h_ctx, const Array& positions, bool exact_lanes = false,
                      bool allow_batch_stacked = false) const {
        static const auto kernel = vf::metal_kernel(
            "vf_dflash2_absorb_scatter_all5", {"kv", "kn", "pos", "inv_hi", "inv_lo", "dims", "fs"}, {"out"},
            detail::absorb_source());
        const int rows = h_ctx.shape(0), L = config.num_hidden_layers, H_kv = config.num_key_value_heads,
                  d_h = config.head_dim;
        if (rows == 0) {
            return mx::zeros({L, 2, H_kv, 0, d_h}, h_ctx.dtype());
        }
        Array kv(0.0f);
        if (stacked_proj_enabled() && absorb_kv_proj_.has_value() &&
            (rows <= probed_block_size_ || allow_batch_stacked)) {
            stacked_absorb_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
            kv = absorb_kv_proj_->project(h_ctx, exact_lanes);
        } else {
            std::vector<Array> proj;
            proj.reserve(static_cast<size_t>(L) * 2u);
            for (const auto& lw : weights.layers) {
                proj.push_back(lw.k_proj.project(h_ctx, exact_lanes));
                proj.push_back(lw.v_proj.project(h_ctx, exact_lanes));
            }
            kv = mx::concatenate(std::move(proj), 1);
        }
        const int32_t dims[3] = {rows, L, H_kv};
        const float eps = config.rms_norm_eps;
        return kernel({kv, k_norms_, positions, rope_.inv_hi, rope_.inv_lo, Array(dims, {3}, mx::int32),
                       Array(&eps, {1}, mx::float32)},
                      {{L, 2, H_kv, rows, d_h}}, {kv.dtype()}, {32, 2 * L * H_kv, rows}, {32, 1, 1},
                      {{"T", kv.dtype()}, {"D", d_h}}, std::nullopt, false, {})[0];
    }

    void commit_context(DFlash2State& state, const Array& tap_concat, const std::vector<int>& positions,
                        std::vector<Array>* deferred_eval = nullptr, bool exact_lanes = false) const {
        const int n_rows = tap_concat.shape(0);
        const int L = config.num_hidden_layers, H_kv = config.num_key_value_heads, d_h = config.head_dim;
        if (state.num_layers != L || state.ring.ndim() != 5 || tap_concat.ndim() != 2 ||
            tap_concat.shape(1) != config.tap_in_dim() || n_rows != static_cast<int>(positions.size()))
            throw std::invalid_argument("DFlash2Model::commit_context: state or input shape mismatch");
        if (n_rows == 0) return;
        for (size_t i = 0; i < positions.size(); ++i) {
            if (positions[i] < 0 || positions[i] >= config.max_position_embeddings) throw std::out_of_range("commit_context: pos out of range");
            if (i > 0 && positions[i] <= positions[i - 1]) throw std::invalid_argument("commit_context: positions must strictly increase");
        }
        if (state.valid_count > 0 && positions.front() < state.next_pos)
            throw std::invalid_argument("commit_context: positions precede committed next_pos");
        const int keep = std::min(n_rows, state.ring_capacity), base = n_rows - keep;
        Array tail = base == 0 ? tap_concat : mx::slice(tap_concat, {base, 0}, {n_rows, config.tap_in_dim()});
        if (tail.dtype() != mx::bfloat16) tail = mx::astype(tail, mx::bfloat16);
        std::vector<int32_t> pos_tail(static_cast<size_t>(keep));
        for (int i = 0; i < keep; ++i) {
            pos_tail[static_cast<size_t>(i)] = positions[static_cast<size_t>(base + i)];
            state.ring_positions[static_cast<size_t>((state.write_cursor + i) % state.ring_capacity)] = pos_tail[static_cast<size_t>(i)];
        }
        Array pos_arr(pos_tail.data(), {keep}, mx::int32);
        Array h_ctx = mx::fast::rms_norm(weights.fc.project(tail, exact_lanes), weights.hidden_norm, config.rms_norm_eps);
        Array rows = mx::default_device() == mx::Device::gpu ? absorb_rows(h_ctx, pos_arr, exact_lanes)
                                                              : absorb_rows_reference(h_ctx, pos_arr, exact_lanes);
        for (int written = 0; written < keep;) {
            const int slot = (state.write_cursor + written) % state.ring_capacity;
            const int chunk = std::min(keep - written, state.ring_capacity - slot);
            Array src = chunk == keep ? rows : mx::slice(rows, {0, 0, 0, written, 0}, {L, 2, H_kv, written + chunk, d_h});
            state.ring = mx::slice_update(state.ring, src, {0, 0, 0, slot, 0}, {L, 2, H_kv, slot + chunk, d_h});
            written += chunk;
        }
        if (deferred_eval && keep <= config.block_size) {
            deferred_eval->push_back(state.ring);
        } else {
            mx::eval(state.ring);
        }
        state.write_cursor = (state.write_cursor + keep) % state.ring_capacity;
        state.valid_count = std::min(state.valid_count + keep, state.ring_capacity);
        state.next_pos = positions.back() + 1;
    }

    void commit_context(DFlash2State& state, const Array& tap_concat, int start_pos,
                        std::vector<Array>* deferred_eval = nullptr, bool exact_lanes = false) const {
        std::vector<int> pos(static_cast<size_t>(tap_concat.shape(0)));
        for (size_t i = 0; i < pos.size(); ++i) pos[i] = start_pos + static_cast<int>(i);
        commit_context(state, tap_concat, pos, deferred_eval, exact_lanes);
    }

    struct CommitItem {
        DFlash2State* state = nullptr;
        Array tap_concat{0.0f};
        std::vector<int> positions;
    };

    void commit_context_batch(std::span<const CommitItem> items,
                              std::vector<Array>* deferred_eval = nullptr,
                              bool exact_lanes = false) const {
        if (items.empty()) return;
        if (items.size() == 1 || !batch_propose_enabled()) {
            for (const auto& item : items) {
                if (!item.state) {
                    throw std::invalid_argument("DFlash2Model::commit_context_batch: null state");
                }
                commit_context(*item.state, item.tap_concat, item.positions, deferred_eval, exact_lanes);
            }
            return;
        }
        const int L = config.num_hidden_layers, H_kv = config.num_key_value_heads, d_h = config.head_dim;
        struct ActiveItem {
            size_t item_idx;
            int keep;
            int offset;
            std::vector<int32_t> pos_tail;
        };
        std::vector<ActiveItem> active;
        active.reserve(items.size());
        std::vector<Array> tails;
        tails.reserve(items.size());
        std::vector<int32_t> joined_pos;
        int total_keep = 0;
        for (size_t idx = 0; idx < items.size(); ++idx) {
            const auto& item = items[idx];
            if (!item.state) {
                throw std::invalid_argument("DFlash2Model::commit_context_batch: null state");
            }
            for (size_t prev = 0; prev < idx; ++prev) {
                if (items[prev].state == item.state) {
                    throw std::invalid_argument("DFlash2Model::commit_context_batch: duplicate state pointer");
                }
            }
            const auto& state = *item.state;
            const int n_rows = item.tap_concat.ndim() == 2 ? item.tap_concat.shape(0) : -1;
            if (state.num_layers != L || state.ring.ndim() != 5 || item.tap_concat.ndim() != 2 ||
                item.tap_concat.shape(1) != config.tap_in_dim() ||
                n_rows != static_cast<int>(item.positions.size())) {
                throw std::invalid_argument("DFlash2Model::commit_context_batch: state or input shape mismatch");
            }
            if (n_rows == 0) continue;
            for (size_t i = 0; i < item.positions.size(); ++i) {
                if (item.positions[i] < 0 || item.positions[i] >= config.max_position_embeddings) {
                    throw std::out_of_range("commit_context_batch: pos out of range");
                }
                if (i > 0 && item.positions[i] <= item.positions[i - 1]) {
                    throw std::invalid_argument("commit_context_batch: positions must strictly increase");
                }
            }
            if (state.valid_count > 0 && item.positions.front() < state.next_pos) {
                throw std::invalid_argument("commit_context_batch: positions precede committed next_pos");
            }
            const int keep = std::min(n_rows, state.ring_capacity);
            const int base = n_rows - keep;
            Array tail = base == 0 ? item.tap_concat
                                   : mx::slice(item.tap_concat, {base, 0}, {n_rows, config.tap_in_dim()});
            if (tail.dtype() != mx::bfloat16) tail = mx::astype(std::move(tail), mx::bfloat16);
            std::vector<int32_t> pos_tail(static_cast<size_t>(keep));
            for (int i = 0; i < keep; ++i) {
                pos_tail[static_cast<size_t>(i)] = item.positions[static_cast<size_t>(base + i)];
            }
            joined_pos.insert(joined_pos.end(), pos_tail.begin(), pos_tail.end());
            tails.push_back(std::move(tail));
            active.push_back(ActiveItem{idx, keep, total_keep, std::move(pos_tail)});
            total_keep += keep;
        }
        if (active.empty()) return;
        if (active.size() == 1) {
            const auto& item = items[active[0].item_idx];
            commit_context(*item.state, item.tap_concat, item.positions, deferred_eval, exact_lanes);
            return;
        }
        batch_commit_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
        Array joined_tail = mx::concatenate(std::move(tails), 0);
        Array pos_arr(joined_pos.data(), {total_keep}, mx::int32);
        Array h_ctx = mx::fast::rms_norm(weights.fc.project(joined_tail, exact_lanes),
                                         weights.hidden_norm, config.rms_norm_eps);
        Array all_rows = mx::default_device() == mx::Device::gpu
            ? absorb_rows(h_ctx, pos_arr, exact_lanes, /*allow_batch_stacked=*/true)
            : absorb_rows_reference(h_ctx, pos_arr, exact_lanes);
        std::vector<Array> eager_rings;
        for (const auto& act : active) {
            const auto& item = items[act.item_idx];
            auto& state = *item.state;
            for (int i = 0; i < act.keep; ++i) {
                state.ring_positions[static_cast<size_t>((state.write_cursor + i) % state.ring_capacity)] =
                    act.pos_tail[static_cast<size_t>(i)];
            }
            for (int written = 0; written < act.keep;) {
                const int slot = (state.write_cursor + written) % state.ring_capacity;
                const int chunk = std::min(act.keep - written, state.ring_capacity - slot);
                Array src = mx::slice(all_rows, {0, 0, 0, act.offset + written, 0},
                                      {L, 2, H_kv, act.offset + written + chunk, d_h});
                state.ring = mx::slice_update(state.ring, src, {0, 0, 0, slot, 0},
                                              {L, 2, H_kv, slot + chunk, d_h});
                written += chunk;
            }
            if (deferred_eval && act.keep <= config.block_size) {
                deferred_eval->push_back(state.ring);
            } else {
                eager_rings.push_back(state.ring);
            }
            state.write_cursor = (state.write_cursor + act.keep) % state.ring_capacity;
            state.valid_count = std::min(state.valid_count + act.keep, state.ring_capacity);
            state.next_pos = item.positions.back() + 1;
        }
        if (!eager_rings.empty()) {
            mx::eval(std::move(eager_rings));
        }
    }

    struct ProposeItem {
        const DFlash2State* state = nullptr;
        uint32_t anchor_token_id = 0;
        Array blk_embeds{0.0f};
        sampling::Params sample{};
        int query_pos_override = -1;
    };

    template <class LmHeadFn>
    std::vector<DFlash2Proposal> propose_blocks_with_embeddings_batch(
        std::span<const ProposeItem> items, LmHeadFn&& lm_head_fn,
        std::span<const Array> extra_eval = {}, bool exact_lanes = false) const {
        if (items.empty()) return {};
        if (items.size() == 1 || !batch_propose_enabled()) {
            std::vector<DFlash2Proposal> out;
            out.reserve(items.size());
            for (size_t i = 0; i < items.size(); ++i) {
                if (!items[i].state) {
                    throw std::invalid_argument("DFlash2Model::propose_blocks_with_embeddings_batch: null state");
                }
                out.push_back(propose_block_with_embeddings(
                    *items[i].state, items[i].anchor_token_id, items[i].blk_embeds, lm_head_fn,
                    items[i].sample, items[i].query_pos_override, i == 0 ? extra_eval : std::span<const Array>{},
                    exact_lanes));
            }
            return out;
        }
        const int W = static_cast<int>(items.size());
        const int B = config.block_size, D = config.hidden_size;
        std::vector<int> Ps(static_cast<size_t>(W));
        std::vector<int> hist_lens(static_cast<size_t>(W));
        std::vector<uint32_t> anchor_ids(static_cast<size_t>(W));
        std::vector<sampling::Params> samples(static_cast<size_t>(W));
        std::vector<Array> embed_list;
        embed_list.reserve(static_cast<size_t>(W));
        std::vector<int32_t> q_pos_vec(static_cast<size_t>(W) * static_cast<size_t>(B));
        const bool gpu = mx::default_device() == mx::Device::gpu;
        std::vector<Array> ring_pos_list;
        if (gpu) ring_pos_list.reserve(static_cast<size_t>(W));
        for (int w = 0; w < W; ++w) {
            const auto& item = items[static_cast<size_t>(w)];
            if (!item.state) {
                throw std::invalid_argument("DFlash2Model::propose_blocks_with_embeddings_batch: null state");
            }
            const auto& state = *item.state;
            const int P = (item.query_pos_override >= 0) ? item.query_pos_override : state.next_pos;
            if (item.anchor_token_id >= static_cast<uint32_t>(config.vocab_size) || P < 0 ||
                P + B > config.max_position_embeddings) {
                throw std::out_of_range("DFlash2Model::propose_blocks_with_embeddings_batch: token or position out of range");
            }
            if (item.blk_embeds.ndim() != 2 || item.blk_embeds.shape(0) != B || item.blk_embeds.shape(1) != D) {
                throw std::invalid_argument("DFlash2Model::propose_blocks_with_embeddings_batch: invalid blk_embeds shape");
            }
            if (!std::isfinite(item.sample.temperature) || item.sample.temperature < 0.0f) {
                throw std::invalid_argument("DFlash2Model::propose_blocks_with_embeddings_batch: invalid temperature");
            }
            Ps[static_cast<size_t>(w)] = P;
            hist_lens[static_cast<size_t>(w)] = std::min(state.valid_count, config.sliding_window);
            anchor_ids[static_cast<size_t>(w)] = item.anchor_token_id;
            samples[static_cast<size_t>(w)] = item.sample;
            Array emb = item.blk_embeds.dtype() == mx::bfloat16
                ? item.blk_embeds
                : mx::astype(item.blk_embeds, mx::bfloat16);
            embed_list.push_back(std::move(emb));
            for (int r = 0; r < B; ++r) {
                q_pos_vec[static_cast<size_t>(w) * static_cast<size_t>(B) + static_cast<size_t>(r)] = P + r;
            }
            if (gpu) {
                ring_pos_list.emplace_back(state.ring_positions.data(), mx::Shape{state.ring_capacity}, mx::int32);
            }
        }

        batch_propose_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
        Array x = mx::concatenate(std::move(embed_list), 0);
        const int WB = W * B;
        Array blk_pos(q_pos_vec.data(), {WB}, mx::int32);
        const int H_q = config.num_attention_heads, H_kv = config.num_key_value_heads, d_h = config.head_dim;
        const bool use_stacked = gpu && stacked_proj_enabled() && B == probed_block_size_;
        const bool use_batch_swa = gpu && batch_swa_enabled() && W >= 2 && W <= 4;
        std::array<const DFlash2State*, 4> state_ptrs{};
        if (use_batch_swa) {
            for (int w = 0; w < W; ++w) {
                state_ptrs[static_cast<size_t>(w)] = items[static_cast<size_t>(w)].state;
            }
        }
        for (int l = 0; l < config.num_hidden_layers; ++l) {
            const auto& lw = weights.layers[static_cast<size_t>(l)];
            Array u_attn = mx::fast::rms_norm(x, lw.input_layernorm, config.rms_norm_eps);
            Array d_attn = grouped_conv_delta(u_attn, lw.attn_conv_kproj, config, exact_lanes);
            Array u_t = grouped_conv_apply(u_attn, lw.attn_conv_base, d_attn, 0, config, std::nullopt, B);
            Array attn_flat(0.0f);
            if (use_stacked && static_cast<size_t>(l) < layer_kv_projs_.size()) {
                stacked_kv_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
                Array q_raw = lw.q_proj.project(u_t, exact_lanes);
                Array kv_raw = layer_kv_projs_[static_cast<size_t>(l)].project(u_t, exact_lanes);
                auto [q, k_blk] = prep_qk_rope_strided(q_raw, kv_raw, lw.q_norm, lw.k_norm, blk_pos, rope_,
                                                       WB, H_q, H_kv, d_h, config.rms_norm_eps);
                if (use_batch_swa) {
                    attn_flat = attend_ring_swa_batch(
                        q, k_blk, kv_raw, std::span<const DFlash2State* const>(state_ptrs.data(), static_cast<size_t>(W)),
                        ring_pos_list, l, Ps, hist_lens, config,
                        2 * H_kv * d_h, H_kv * d_h, /*row_tiled=*/!exact_lanes);
                } else {
                    std::vector<Array> attn_lanes;
                    attn_lanes.reserve(static_cast<size_t>(W));
                    for (int w = 0; w < W; ++w) {
                        const int r0 = w * B, r1 = r0 + B;
                        Array qw = mx::slice(q, {r0, 0, 0}, {r1, H_q, d_h});
                        Array kw = mx::slice(k_blk, {r0, 0, 0}, {r1, H_kv, d_h});
                        Array kvw = mx::slice(kv_raw, {r0, 0}, {r1, 2 * H_kv * d_h});
                        attn_lanes.push_back(attend_ring_swa(
                            qw, kw, kvw, *items[static_cast<size_t>(w)].state, ring_pos_list[static_cast<size_t>(w)],
                            l, Ps[static_cast<size_t>(w)], hist_lens[static_cast<size_t>(w)], config,
                            2 * H_kv * d_h, H_kv * d_h, /*row_tiled=*/!exact_lanes));
                    }
                    attn_flat = mx::concatenate(std::move(attn_lanes), 0);
                }
            } else {
                auto [q, k_blk] = prep_qk_rope(lw.q_proj.project(u_t, exact_lanes),
                                               lw.k_proj.project(u_t, exact_lanes),
                                               lw.q_norm, lw.k_norm, blk_pos, rope_, WB, H_q, H_kv, d_h,
                                               config.rms_norm_eps);
                Array v_blk = mx::reshape(lw.v_proj.project(u_t, exact_lanes), {WB, H_kv, d_h});
                if (use_batch_swa) {
                    attn_flat = attend_ring_swa_batch(
                        q, k_blk, v_blk, std::span<const DFlash2State* const>(state_ptrs.data(), static_cast<size_t>(W)),
                        ring_pos_list, l, Ps, hist_lens, config,
                        0, 0, /*row_tiled=*/!exact_lanes);
                } else {
                    std::vector<Array> attn_lanes;
                    attn_lanes.reserve(static_cast<size_t>(W));
                    for (int w = 0; w < W; ++w) {
                        const int r0 = w * B, r1 = r0 + B;
                        Array qw = mx::slice(q, {r0, 0, 0}, {r1, H_q, d_h});
                        Array kw = mx::slice(k_blk, {r0, 0, 0}, {r1, H_kv, d_h});
                        Array vw = mx::slice(v_blk, {r0, 0, 0}, {r1, H_kv, d_h});
                        attn_lanes.push_back(gpu
                            ? attend_ring_swa(qw, kw, vw, *items[static_cast<size_t>(w)].state,
                                              ring_pos_list[static_cast<size_t>(w)], l,
                                              Ps[static_cast<size_t>(w)], hist_lens[static_cast<size_t>(w)], config,
                                              0, 0, /*row_tiled=*/!exact_lanes)
                            : attend_ring_reference(qw, kw, vw, *items[static_cast<size_t>(w)].state, l,
                                                    Ps[static_cast<size_t>(w)], hist_lens[static_cast<size_t>(w)], config));
                    }
                    attn_flat = mx::concatenate(std::move(attn_lanes), 0);
                }
            }
            x = grouped_conv_apply(lw.o_proj.project(attn_flat, exact_lanes), lw.attn_conv_base, d_attn, 1, config, x, B);

            Array u_mlp = mx::fast::rms_norm(x, lw.post_attention_layernorm, config.rms_norm_eps);
            Array d_mlp = grouped_conv_delta(u_mlp, lw.mlp_conv_kproj, config, exact_lanes);
            Array m_in = grouped_conv_apply(u_mlp, lw.mlp_conv_base, d_mlp, 0, config, std::nullopt, B);
            Array mlp_in(0.0f);
            if (use_stacked && static_cast<size_t>(l) < layer_gate_up_projs_.size() &&
                layer_gate_up_projs_[static_cast<size_t>(l)].has_value()) {
                stacked_gate_up_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
                Array gu = layer_gate_up_projs_[static_cast<size_t>(l)]->project(m_in, exact_lanes);
                mlp_in = swiglu_f32_bf16_stacked(gu);
            } else {
                mlp_in = swiglu_f32_bf16(lw.gate_proj.project(m_in, exact_lanes),
                                         lw.up_proj.project(m_in, exact_lanes));
            }
            x = grouped_conv_apply(lw.down_proj.project(mlp_in, exact_lanes), lw.mlp_conv_base, d_mlp, 1, config, x, B);
            if (use_batch_swa && (l + 1) < config.num_hidden_layers) {
                vf::async_eval(x);
            }
        }

        const int steps = B - 1;
        Array h_prop = mx::reshape(
            mx::fast::rms_norm(mx::slice(mx::reshape(x, {W, B, D}), {0, 1, 0}, {W, B, D}),
                               weights.norm, config.rms_norm_eps),
            {W * steps, D});
        Array logits = lm_head_fn(h_prop);
        if (logits.ndim() != 2 || logits.shape(0) != W * steps || logits.shape(1) <= 0) {
            throw std::invalid_argument("DFlash2Model::propose_blocks_with_embeddings_batch: invalid lm_head logits shape");
        }
        const int valid_vocab = std::min(config.effective_valid_vocab_size(), logits.shape(1));
        const int k = std::min(config.selector_top_k, valid_vocab);
        const auto [cand_ids, cand_logits] = top_candidates(logits, valid_vocab, k);
        return select_candidates_batch(h_prop, cand_ids, cand_logits, anchor_ids, config, weights, samples,
                                       extra_eval, exact_lanes);
    }

    // `sample` keys a sampled draft: token e of the block is drawn at `sample.abs_pos + e`,
    // the position the target readout uses for the same token.
    template <class LmHeadFn>
    DFlash2Proposal propose_block_with_embeddings(const DFlash2State& state, uint32_t anchor_token_id, const Array& blk_embeds,
                                                  LmHeadFn&& lm_head_fn, const sampling::Params& sample = {},
                                                  int query_pos_override = -1, std::span<const Array> extra_eval = {},
                                                  bool exact_lanes = false) const {
        const int B = config.block_size, D = config.hidden_size, P = (query_pos_override >= 0) ? query_pos_override : state.next_pos;
        if (anchor_token_id >= static_cast<uint32_t>(config.vocab_size) || P < 0 || P + B > config.max_position_embeddings)
            throw std::out_of_range("DFlash2Model::propose_block: token or position out of range");
        if (blk_embeds.ndim() != 2 || blk_embeds.shape(0) != B || blk_embeds.shape(1) != D)
            throw std::invalid_argument("DFlash2Model::propose_block_with_embeddings: invalid blk_embeds shape");
        Array x = blk_embeds.dtype() == mx::bfloat16 ? blk_embeds : mx::astype(blk_embeds, mx::bfloat16);
        std::vector<int32_t> q_pos_vec(static_cast<size_t>(B));
        for (int r = 0; r < B; ++r) q_pos_vec[static_cast<size_t>(r)] = P + r;
        Array blk_pos(q_pos_vec.data(), {B}, mx::int32);
        const int hist_len = std::min(state.valid_count, config.sliding_window);
        const bool gpu = mx::default_device() == mx::Device::gpu;
        const std::optional<Array> ring_pos = gpu
            ? std::optional<Array>(Array(state.ring_positions.data(), {state.ring_capacity}, mx::int32))
            : std::nullopt;

        const int H_q = config.num_attention_heads, H_kv = config.num_key_value_heads, d_h = config.head_dim;
        const bool use_stacked = gpu && stacked_proj_enabled() && B == probed_block_size_;
        for (int l = 0; l < config.num_hidden_layers; ++l) {
            const auto& lw = weights.layers[static_cast<size_t>(l)];
            Array u_attn = mx::fast::rms_norm(x, lw.input_layernorm, config.rms_norm_eps);
            Array d_attn = grouped_conv_delta(u_attn, lw.attn_conv_kproj, config, exact_lanes);
            Array u_t = grouped_conv_apply(u_attn, lw.attn_conv_base, d_attn, 0, config);
            Array attn_flat(0.0f);
            if (use_stacked && static_cast<size_t>(l) < layer_kv_projs_.size()) {
                stacked_kv_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
                Array q_raw = lw.q_proj.project(u_t, exact_lanes);
                Array kv_raw = layer_kv_projs_[static_cast<size_t>(l)].project(u_t, exact_lanes);
                auto [q, k_blk] = prep_qk_rope_strided(q_raw, kv_raw, lw.q_norm, lw.k_norm, blk_pos, rope_,
                                                       B, H_q, H_kv, d_h, config.rms_norm_eps);
                attn_flat = attend_ring_swa(q, k_blk, kv_raw, state, *ring_pos, l, P, hist_len, config,
                                            2 * H_kv * d_h, H_kv * d_h);
            } else {
                auto [q, k_blk] = prep_qk_rope(lw.q_proj.project(u_t, exact_lanes), lw.k_proj.project(u_t, exact_lanes),
                                               lw.q_norm, lw.k_norm, blk_pos, rope_, B, H_q, H_kv, d_h,
                                               config.rms_norm_eps);
                Array v_blk = mx::reshape(lw.v_proj.project(u_t, exact_lanes), {B, H_kv, d_h});
                attn_flat = gpu ? attend_ring_swa(q, k_blk, v_blk, state, *ring_pos, l, P, hist_len, config)
                                : attend_ring_reference(q, k_blk, v_blk, state, l, P, hist_len, config);
            }
            x = grouped_conv_apply(lw.o_proj.project(attn_flat, exact_lanes), lw.attn_conv_base, d_attn, 1, config, x);

            Array u_mlp = mx::fast::rms_norm(x, lw.post_attention_layernorm, config.rms_norm_eps);
            Array d_mlp = grouped_conv_delta(u_mlp, lw.mlp_conv_kproj, config, exact_lanes);
            Array m_in = grouped_conv_apply(u_mlp, lw.mlp_conv_base, d_mlp, 0, config);
            Array mlp_in(0.0f);
            if (use_stacked && static_cast<size_t>(l) < layer_gate_up_projs_.size() &&
                layer_gate_up_projs_[static_cast<size_t>(l)].has_value()) {
                stacked_gate_up_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
                Array gu = layer_gate_up_projs_[static_cast<size_t>(l)]->project(m_in, exact_lanes);
                mlp_in = swiglu_f32_bf16_stacked(gu);
            } else {
                mlp_in = swiglu_f32_bf16(lw.gate_proj.project(m_in, exact_lanes),
                                         lw.up_proj.project(m_in, exact_lanes));
            }
            x = grouped_conv_apply(lw.down_proj.project(mlp_in, exact_lanes), lw.mlp_conv_base, d_mlp, 1, config, x);
        }

        Array h_prop = mx::fast::rms_norm(mx::slice(x, {1, 0}, {B, D}), weights.norm, config.rms_norm_eps);
        Array logits = lm_head_fn(h_prop);
        if (logits.ndim() != 2 || logits.shape(0) != B - 1 || logits.shape(1) <= 0) {
            throw std::invalid_argument("DFlash2Model::propose_block: invalid lm_head logits shape");
        }
        const int valid_vocab = std::min(config.effective_valid_vocab_size(), logits.shape(1));
        const int k = std::min(config.selector_top_k, valid_vocab);
        const auto [cand_ids, cand_logits] = top_candidates(logits, valid_vocab, k);
        return select_candidates(h_prop, cand_ids, cand_logits, anchor_token_id, config, weights, sample,
                                 extra_eval, exact_lanes);
    }
    template <class LmHeadFn>
    DFlash2Proposal propose_block(const DFlash2State& state, uint32_t anchor_token_id, const Array& embed_tokens,
                                  LmHeadFn&& lm_head_fn, const sampling::Params& sample = {},
                                  int query_pos_override = -1) const {
        const int B = config.block_size, D = config.hidden_size;
        if (anchor_token_id >= static_cast<uint32_t>(config.vocab_size))
            throw std::out_of_range("DFlash2Model::propose_block: token or position out of range");
        if (embed_tokens.ndim() != 2 || embed_tokens.shape(1) != D ||
            embed_tokens.shape(0) <= std::max(static_cast<int>(anchor_token_id), config.mask_token_id))
            throw std::invalid_argument("DFlash2Model::propose_block: invalid embed_tokens shape");
        std::vector<int32_t> blk_ids(static_cast<size_t>(B), config.mask_token_id);
        blk_ids[0] = static_cast<int32_t>(anchor_token_id);
        Array x = mx::take(embed_tokens, Array(blk_ids.data(), {B}, mx::int32), 0);
        return propose_block_with_embeddings(state, anchor_token_id, x, std::forward<LmHeadFn>(lm_head_fn),
                                             sample, query_pos_override);
    }
    DFlash2Proposal propose_block_with_weight(const DFlash2State& state, uint32_t anchor_token_id, const Array& embed_tokens,
                                              const Array& lm_head_weight, const sampling::Params& sample = {},
                                              int query_pos_override = -1) const {
        return propose_block(state, anchor_token_id, embed_tokens, [&](const Array& h_prop) {
            return mx::matmul(mx::astype(h_prop, mx::float32), mx::transpose(mx::astype(lm_head_weight, mx::float32)));
        }, sample, query_pos_override);
    }
};
inline void DFlash2State::commit_context(const DFlash2Model& model, const Array& tap_concat,
                                         const std::vector<int>& positions) { model.commit_context(*this, tap_concat, positions); }
template <class LmHeadFn>
DFlash2Proposal DFlash2State::propose_block(const DFlash2Model& model, uint32_t anchor_token_id, const Array& embed_tokens,
                                            LmHeadFn&& lm_head_fn, const sampling::Params& sample, int query_pos_override) const {
    return model.propose_block(*this, anchor_token_id, embed_tokens, std::forward<LmHeadFn>(lm_head_fn),
                               sample, query_pos_override);
}
}  // namespace vf::dflash2
