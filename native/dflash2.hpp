#pragma once

// Clean-room generic 5-layer DFlash2 block-diffusion speculative draft runtime.

#include "metal_kernel.hpp"
#include <mlx/mlx.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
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
            Array y = mx::matmul(xb, mx::transpose(weight));
            return y.dtype() == x.dtype() ? y : mx::astype(y, x.dtype());
        }
        Array xi = x.dtype() == scales.dtype() ? x : mx::astype(x, scales.dtype());
        Array y = exact_lanes
            ? mx::squeeze(mx::quantized_matmul(mx::expand_dims(xi, 1), weight, scales, biases,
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

inline Array grouped_conv_delta(const Array& u, const Array& kproj_bf16, const DFlash2Config& cfg) {
    Array ub = u.dtype() == kproj_bf16.dtype() ? u : mx::astype(u, kproj_bf16.dtype());
    return mx::reshape(mx::matmul(ub, mx::transpose(kproj_bf16)),
                       {u.shape(0), 2, cfg.conv_kernel_size, cfg.conv_groups()});
}

inline Array grouped_conv_apply(const Array& x, const Array& base_kernel, const Array& delta,
                                int branch, const DFlash2Config& cfg, const std::optional<Array>& residual = std::nullopt) {
    const int B = x.shape(0), D = cfg.hidden_size, G = cfg.conv_groups();
    if (mx::default_device() == mx::Device::gpu) {
        static const auto kernel = vf::metal_kernel(
            "vf_dflash2_grouped_conv", {"x", "base", "delta", "res", "dims"}, {"out"},
            R"metal(
            #pragma clang fp contract(off)
            const int B = dims[0], D = dims[1], G = dims[2], CGS = dims[3], branch = dims[4], has_res = dims[5];
            const int d = int(thread_position_in_grid.x), t = int(thread_position_in_grid.y);
            if (t >= B || d >= D) return;
            const size_t idx = size_t(t) * size_t(D) + size_t(d), kb = size_t(branch * 2) * size_t(D) + size_t(d);
            const size_t db = size_t(t * 2 + branch) * 2u * size_t(G) + size_t(d / CGS);
            float acc = (float(base[kb]) + float(delta[db])) * float(x[idx]);
            if (t > 0) acc += (float(base[kb + size_t(D)]) + float(delta[db + size_t(G)])) * float(x[size_t(t - 1) * size_t(D) + size_t(d)]);
            if (has_res) acc += float(res[idx]);
            out[idx] = T(acc);
            )metal");
        const int32_t dims_buf[6] = {B, D, G, cfg.conv_group_size, branch, residual.has_value() ? 1 : 0};
        const int tg_x = std::min(256, D), gx = ((D + tg_x - 1) / tg_x) * tg_x;
        return kernel({x, base_kernel, delta, residual.value_or(x), Array(dims_buf, {6}, mx::int32)}, {{B, D}}, {x.dtype()},
                      {gx, B, 1}, {tg_x, 1, 1}, {{"T", x.dtype()}}, std::nullopt, false, {})[0];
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

struct DFlash2Proposal { std::vector<uint32_t> draft_tokens; std::vector<std::vector<int32_t>> candidate_ids; std::vector<std::vector<float>> candidate_probs; };
struct StochasticVerifyResult { bool accepted = false; uint32_t token = 0; };

inline StochasticVerifyResult verify_stochastic_step(
    uint32_t draft_token, std::span<const int32_t> draft_cand_ids,
    std::span<const float> draft_cand_probs, std::span<const float> target_probs, std::mt19937_64& rng) {
    if (draft_cand_ids.size() != draft_cand_probs.size() || target_probs.empty() || draft_token >= target_probs.size())
        throw std::invalid_argument("verify_stochastic_step: invalid input dimensions");
    for (float p : draft_cand_probs) if (!std::isfinite(p) || p < 0.0f) throw std::invalid_argument("verify_stochastic_step: invalid draft prob");
    for (float p : target_probs) if (!std::isfinite(p) || p < 0.0f) throw std::invalid_argument("verify_stochastic_step: invalid target prob");
    double q_d = 0.0;
    for (size_t i = 0; i < draft_cand_ids.size(); ++i) if (draft_cand_ids[i] == static_cast<int32_t>(draft_token)) q_d += draft_cand_probs[i];
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    if (uni(rng) < (q_d > 0.0 ? std::min(1.0, double(target_probs[draft_token]) / q_d) : 0.0)) return {true, draft_token};
    std::vector<double> res(target_probs.size());
    for (size_t v = 0; v < target_probs.size(); ++v) res[v] = double(target_probs[v]);
    for (size_t i = 0; i < draft_cand_ids.size(); ++i)
        if (draft_cand_ids[i] >= 0 && static_cast<size_t>(draft_cand_ids[i]) < res.size()) res[static_cast<size_t>(draft_cand_ids[i])] -= draft_cand_probs[i];
    double sum = 0.0;
    uint32_t last = 0;
    for (size_t v = 0; v < res.size(); ++v) { res[v] = std::max(0.0, res[v]); if (res[v] > 0.0) { sum += res[v]; last = static_cast<uint32_t>(v); } }
    if (sum <= 0.0) for (size_t v = 0; v < target_probs.size(); ++v) { res[v] = double(target_probs[v]); if (res[v] > 0.0) { sum += res[v]; last = static_cast<uint32_t>(v); } }
    const double target = uni(rng) * sum;
    double cdf = 0.0;
    for (size_t v = 0; v < res.size(); ++v) { cdf += res[v]; if (target < cdf && res[v] > 0.0) return {false, static_cast<uint32_t>(v)}; }
    return {false, last};
}

inline DFlash2Proposal select_candidates(
    const Array& h_prop, const Array& cand_ids, const Array& cand_logits,
    uint32_t anchor_id, const DFlash2Config& cfg, const DFlash2Weights& weights,
    float temperature = 0.0f, uint64_t sample_seed = 0, std::span<const Array> extra_eval = {}) {
    if (!std::isfinite(temperature) || temperature < 0.0f) throw std::invalid_argument("select_candidates: invalid temperature");
    const int steps = h_prop.shape(0), top_k = cand_ids.shape(1), rank = cfg.selector_rank,
              valid_vocab = cfg.effective_valid_vocab_size();
    if (steps != cfg.block_size - 1 || cand_logits.shape() != cand_ids.shape() ||
        cand_ids.shape(0) != steps || h_prop.shape(1) != cfg.hidden_size) {
        throw std::invalid_argument("select_candidates: input shape mismatch");
    }
    Array g_arr = mx::contiguous(mx::matmul(mx::astype(h_prop, mx::float32),
        mx::transpose(mx::astype(weights.selector_hidden_proj, mx::float32))));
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
    prop.candidate_ids.resize(static_cast<size_t>(steps));
    if (stochastic) prop.candidate_probs.resize(static_cast<size_t>(steps));
    std::mt19937_64 rng(sample_seed);
    std::vector<float> ag(static_cast<size_t>(rank)), scores(static_cast<size_t>(top_k));
    std::vector<int> order(static_cast<size_t>(top_k));
    uint32_t prev_id = anchor_id;
    for (int e = 0; e < steps; ++e) {
        if (prev_id >= static_cast<uint32_t>(cfg.vocab_size)) throw std::out_of_range("select_candidates: id out of range");
        const mx::bfloat16_t* a_row = a_ptr + static_cast<size_t>(prev_id) * static_cast<size_t>(rank);
        const float* g_e = g_ptr + static_cast<size_t>(e) * static_cast<size_t>(rank);
        for (int r = 0; r < rank; ++r) ag[static_cast<size_t>(r)] = static_cast<float>(a_row[r]) * g_e[r];
        auto& step_ids = prop.candidate_ids[static_cast<size_t>(e)];
        step_ids.resize(static_cast<size_t>(top_k));
        float max_s = -std::numeric_limits<float>::infinity();
        int best_j = -1;
        for (int j = 0; j < top_k; ++j) {
            const int flat = e * top_k + j;
            const int32_t cid = id_ptr[flat];
            step_ids[static_cast<size_t>(j)] = cid;
            if (cid < 0 || cid >= valid_vocab) { scores[static_cast<size_t>(j)] = -std::numeric_limits<float>::infinity(); continue; }
            const mx::bfloat16_t* b_row = b_ptr + static_cast<size_t>(flat) * static_cast<size_t>(rank);
            float dot = 0.0f;
            for (int r = 0; r < rank; ++r) dot += ag[static_cast<size_t>(r)] * static_cast<float>(b_row[r]);
            float s = u_ptr[flat] + dot;
            if (cap > 0.0f) s = cap * std::tanh(s / cap);
            scores[static_cast<size_t>(j)] = s;
            if (std::isfinite(s) && (best_j < 0 || s > max_s || (s == max_s && cid < step_ids[static_cast<size_t>(best_j)]))) {
                max_s = s; best_j = j;
            }
        }
        if (best_j < 0) throw std::runtime_error("select_candidates: no finite valid candidate token in top_k");
        int chosen_j = best_j;
        if (stochastic) {
            for (int j = 0; j < top_k; ++j) order[static_cast<size_t>(j)] = j;
            std::sort(order.begin(), order.end(), [&](int a, int b) { return step_ids[static_cast<size_t>(a)] < step_ids[static_cast<size_t>(b)]; });
            auto& probs = prop.candidate_probs[static_cast<size_t>(e)];
            probs.resize(static_cast<size_t>(top_k), 0.0f);
            double sum = 0.0, inv_t = 1.0 / static_cast<double>(temperature);
            std::vector<double> p64(static_cast<size_t>(top_k), 0.0);
            for (int j : order) if (std::isfinite(scores[static_cast<size_t>(j)])) {
                p64[static_cast<size_t>(j)] = std::exp((double(scores[static_cast<size_t>(j)]) - double(max_s)) * inv_t);
                sum += p64[static_cast<size_t>(j)];
            }
            if (!(sum > 0.0 && std::isfinite(sum))) throw std::runtime_error("select_candidates: non-finite proposal sum");
            for (int j = 0; j < top_k; ++j) probs[static_cast<size_t>(j)] = static_cast<float>(p64[static_cast<size_t>(j)] / sum);
            const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng) * sum;
            double cdf = 0.0;
            for (int j : order) { cdf += p64[static_cast<size_t>(j)]; if (u < cdf && p64[static_cast<size_t>(j)] > 0.0) { chosen_j = j; break; } }
        }
        prev_id = static_cast<uint32_t>(step_ids[static_cast<size_t>(chosen_j)]);
        prop.draft_tokens.push_back(prev_id);
    }
    return prop;
}

class DFlash2Model;

struct DFlash2State {
    int num_layers = 0, num_kv_heads = 0, head_dim = 0, sliding_window = 2048, ring_capacity = 2064;
    int write_cursor = 0, valid_count = 0, next_pos = 0;
    std::vector<Array> ring_k, ring_v;
    std::vector<int> ring_positions;

    DFlash2State() = default;
    explicit DFlash2State(const DFlash2Config& cfg)
        : num_layers(cfg.num_hidden_layers), num_kv_heads(cfg.num_key_value_heads),
          head_dim(cfg.head_dim), sliding_window(cfg.sliding_window),
          ring_capacity(cfg.sliding_window + std::max(cfg.block_size, 16)),
          ring_positions(static_cast<size_t>(ring_capacity), -1) {
        for (int l = 0; l < num_layers; ++l) {
            ring_k.push_back(mx::zeros({num_kv_heads, ring_capacity, head_dim}, mx::bfloat16));
            ring_v.push_back(mx::zeros({num_kv_heads, ring_capacity, head_dim}, mx::bfloat16));
        }
    }

    int committed_length() const { return next_pos; }
    void reset() { write_cursor = valid_count = next_pos = 0; std::fill(ring_positions.begin(), ring_positions.end(), -1); }

    Array slice_ring(const Array& buf, int take) const {
        if (take <= 0) return mx::zeros({1, num_kv_heads, 0, head_dim}, mx::bfloat16);
        const int s0 = (write_cursor - take + ring_capacity) % ring_capacity;
        Array sl = (s0 + take <= ring_capacity)
            ? mx::slice(buf, {0, s0, 0}, {num_kv_heads, s0 + take, head_dim})
            : mx::concatenate({mx::slice(buf, {0, s0, 0}, {num_kv_heads, ring_capacity, head_dim}),
                               mx::slice(buf, {0, 0, 0}, {num_kv_heads, s0 + take - ring_capacity, head_dim})}, 1);
        return mx::expand_dims(sl, 0);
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
                                  LmHeadFn&& lm_head_fn, float temperature = 0.0f, uint64_t sample_seed = 0,
                                  int query_pos_override = -1) const;
};

class DFlash2Model {
    NeoXRoPE rope_;

public:
    DFlash2Config config;
    DFlash2Weights weights;

    DFlash2Model(const DFlash2Config& cfg, DFlash2Weights w)
        : rope_(cfg.rope_theta, cfg.head_dim), config(cfg), weights(std::move(w)) {}

    static DFlash2Model load(const DFlash2Config& cfg, std::unordered_map<std::string, Array> tensors,
                             DraftQuant quant = DraftQuant::Bf16) { return {cfg, DFlash2Weights::load(cfg, std::move(tensors), quant)}; }
    DFlash2State create_state() const { return DFlash2State(config); }

    void commit_context(DFlash2State& state, const Array& tap_concat, const std::vector<int>& positions,
                        std::vector<Array>* deferred_eval = nullptr) const {
        const int n_rows = tap_concat.shape(0);
        if (static_cast<int>(state.ring_k.size()) != config.num_hidden_layers || tap_concat.ndim() != 2 ||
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
        Array h_ctx = mx::fast::rms_norm(weights.fc.project(tail), weights.hidden_norm, config.rms_norm_eps);
        const int H_kv = config.num_key_value_heads, d_h = config.head_dim;
        std::vector<Array> ring_eval;
        ring_eval.reserve(static_cast<size_t>(config.num_hidden_layers) * 2u);
        for (int l = 0; l < config.num_hidden_layers; ++l) {
            const auto& lw = weights.layers[static_cast<size_t>(l)];
            Array k = mx::fast::rms_norm(mx::reshape(lw.k_proj.project(h_ctx), {keep, H_kv, d_h}), lw.k_norm, config.rms_norm_eps);
            Array k_hm = mx::transpose(apply_neox_rope_precise(k, pos_arr, rope_), {1, 0, 2});
            Array v_hm = mx::transpose(mx::reshape(lw.v_proj.project(h_ctx), {keep, H_kv, d_h}), {1, 0, 2});
            for (int written = 0; written < keep;) {
                const int slot = (state.write_cursor + written) % state.ring_capacity;
                const int chunk = std::min(keep - written, state.ring_capacity - slot);
                auto put = [&](Array& ring, const Array& src) {
                    ring = mx::slice_update(ring, mx::slice(src, {0, written, 0}, {H_kv, written + chunk, d_h}), {0, slot, 0}, {H_kv, slot + chunk, d_h});
                };
                put(state.ring_k[static_cast<size_t>(l)], k_hm); put(state.ring_v[static_cast<size_t>(l)], v_hm);
                written += chunk;
            }
            ring_eval.push_back(state.ring_k[static_cast<size_t>(l)]); ring_eval.push_back(state.ring_v[static_cast<size_t>(l)]);
        }
        if (deferred_eval && keep <= config.block_size) {
            deferred_eval->insert(deferred_eval->end(), ring_eval.begin(), ring_eval.end());
        } else {
            mx::eval(std::move(ring_eval));
        }
        state.write_cursor = (state.write_cursor + keep) % state.ring_capacity;
        state.valid_count = std::min(state.valid_count + keep, state.ring_capacity);
        state.next_pos = positions.back() + 1;
    }

    void commit_context(DFlash2State& state, const Array& tap_concat, int start_pos,
                        std::vector<Array>* deferred_eval = nullptr) const {
        std::vector<int> pos(static_cast<size_t>(tap_concat.shape(0)));
        for (size_t i = 0; i < pos.size(); ++i) pos[i] = start_pos + static_cast<int>(i);
        commit_context(state, tap_concat, pos, deferred_eval);
    }

    template <class LmHeadFn>
    DFlash2Proposal propose_block_with_embeddings(const DFlash2State& state, uint32_t anchor_token_id, const Array& blk_embeds,
                                                  LmHeadFn&& lm_head_fn, float temperature = 0.0f, uint64_t sample_seed = 0,
                                                  int query_pos_override = -1, std::span<const Array> extra_eval = {}) const {
        const int B = config.block_size, D = config.hidden_size, P = (query_pos_override >= 0) ? query_pos_override : state.next_pos;
        if (anchor_token_id >= static_cast<uint32_t>(config.vocab_size) || P < 0 || P + B > config.max_position_embeddings)
            throw std::out_of_range("DFlash2Model::propose_block: token or position out of range");
        if (blk_embeds.ndim() != 2 || blk_embeds.shape(0) != B || blk_embeds.shape(1) != D)
            throw std::invalid_argument("DFlash2Model::propose_block_with_embeddings: invalid blk_embeds shape");
        Array x = blk_embeds.dtype() == mx::bfloat16 ? blk_embeds : mx::astype(blk_embeds, mx::bfloat16);
        std::vector<int32_t> q_pos_vec(static_cast<size_t>(B));
        for (int r = 0; r < B; ++r) q_pos_vec[static_cast<size_t>(r)] = P + r;
        Array blk_pos(q_pos_vec.data(), {B}, mx::int32);
        const int hist_len = std::min(state.valid_count, config.sliding_window), total_k = hist_len + B;
        const auto hist_pos = state.recent_positions(hist_len);
        std::vector<uint8_t> mask_vals(static_cast<size_t>(B) * static_cast<size_t>(total_k), 0);
        for (int r = 0; r < B; ++r) {
            const int qp = P + r;
            for (int j = 0; j < total_k; ++j) {
                const int kp = (j < hist_len) ? hist_pos[static_cast<size_t>(j)] : (P + j - hist_len);
                const bool ok = kp >= 0 && (j >= hist_len || kp < P) && (qp - kp) < config.sliding_window &&
                                (config.is_causal ? (kp <= qp) : (kp <= P + B - 1));
                mask_vals[static_cast<size_t>(r) * static_cast<size_t>(total_k) + static_cast<size_t>(j)] = ok ? 1 : 0;
            }
        }
        Array attn_mask(reinterpret_cast<const bool*>(mask_vals.data()), {1, 1, B, total_k}, mx::bool_);

        const int H_q = config.num_attention_heads, H_kv = config.num_key_value_heads, d_h = config.head_dim;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(d_h));
        auto prep_qk = [&](const Array& proj, const Array& norm_w, int heads) {
            return apply_neox_rope_precise(mx::fast::rms_norm(mx::reshape(proj, {B, heads, d_h}), norm_w, config.rms_norm_eps),
                                           blk_pos, rope_);
        };
        for (int l = 0; l < config.num_hidden_layers; ++l) {
            const auto& lw = weights.layers[static_cast<size_t>(l)];
            Array u_attn = mx::fast::rms_norm(x, lw.input_layernorm, config.rms_norm_eps);
            Array d_attn = grouped_conv_delta(u_attn, lw.attn_conv_kproj, config);
            Array u_t = grouped_conv_apply(u_attn, lw.attn_conv_base, d_attn, 0, config);
            Array q = prep_qk(lw.q_proj.project(u_t), lw.q_norm, H_q);
            Array k_blk = mx::expand_dims(mx::transpose(prep_qk(lw.k_proj.project(u_t), lw.k_norm, H_kv), {1, 0, 2}), 0);
            Array v_blk = mx::expand_dims(mx::transpose(mx::reshape(lw.v_proj.project(u_t), {B, H_kv, d_h}), {1, 0, 2}), 0);
            Array k_all = hist_len > 0 ? mx::concatenate({state.slice_ring(state.ring_k[static_cast<size_t>(l)], hist_len), k_blk}, 2) : k_blk;
            Array v_all = hist_len > 0 ? mx::concatenate({state.slice_ring(state.ring_v[static_cast<size_t>(l)], hist_len), v_blk}, 2) : v_blk;
            Array attn_out = mx::fast::scaled_dot_product_attention(
                mx::expand_dims(mx::transpose(q, {1, 0, 2}), 0), k_all, v_all, attn_scale, -1, "", attn_mask);
            Array attn_flat = mx::reshape(mx::transpose(mx::squeeze(attn_out, 0), {1, 0, 2}), {B, config.q_dim()});
            x = grouped_conv_apply(lw.o_proj.project(attn_flat), lw.attn_conv_base, d_attn, 1, config, x);

            Array u_mlp = mx::fast::rms_norm(x, lw.post_attention_layernorm, config.rms_norm_eps);
            Array d_mlp = grouped_conv_delta(u_mlp, lw.mlp_conv_kproj, config);
            Array m_in = grouped_conv_apply(u_mlp, lw.mlp_conv_base, d_mlp, 0, config);
            Array gf = mx::astype(lw.gate_proj.project(m_in), mx::float32);
            Array uf = mx::astype(lw.up_proj.project(m_in), mx::float32);
            Array mlp_in = mx::astype(mx::multiply(mx::multiply(gf, mx::sigmoid(gf)), uf), mx::bfloat16);
            x = grouped_conv_apply(lw.down_proj.project(mlp_in), lw.mlp_conv_base, d_mlp, 1, config, x);
        }

        Array h_prop = mx::fast::rms_norm(mx::slice(x, {1, 0}, {B, D}), weights.norm, config.rms_norm_eps);
        Array logits = lm_head_fn(h_prop);
        if (logits.ndim() != 2 || logits.shape(0) != B - 1 || logits.shape(1) <= 0) {
            throw std::invalid_argument("DFlash2Model::propose_block: invalid lm_head logits shape");
        }
        if (logits.dtype() != mx::float32) logits = mx::astype(logits, mx::float32);
        const int valid_vocab = std::min(config.effective_valid_vocab_size(), logits.shape(1));
        if (valid_vocab < logits.shape(1)) logits = mx::slice(logits, {0, 0}, {B - 1, valid_vocab});
        const int k = std::min(config.selector_top_k, valid_vocab);
        Array cand_ids = (k == valid_vocab)
            ? mx::broadcast_to(mx::reshape(mx::arange(valid_vocab, mx::int32), {1, k}), {B - 1, k})
            : mx::slice(mx::argpartition(mx::negative(logits), k - 1, -1), {0, 0}, {B - 1, k});
        return select_candidates(h_prop, cand_ids, mx::take_along_axis(logits, cand_ids, -1),
                                 anchor_token_id, config, weights, temperature, sample_seed, extra_eval);
    }
    template <class LmHeadFn>
    DFlash2Proposal propose_block(const DFlash2State& state, uint32_t anchor_token_id, const Array& embed_tokens,
                                  LmHeadFn&& lm_head_fn, float temperature = 0.0f, uint64_t sample_seed = 0,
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
                                             temperature, sample_seed, query_pos_override);
    }
    DFlash2Proposal propose_block_with_weight(const DFlash2State& state, uint32_t anchor_token_id, const Array& embed_tokens,
                                              const Array& lm_head_weight, float temperature = 0.0f, uint64_t sample_seed = 0,
                                              int query_pos_override = -1) const {
        return propose_block(state, anchor_token_id, embed_tokens, [&](const Array& h_prop) {
            return mx::matmul(mx::astype(h_prop, mx::float32), mx::transpose(mx::astype(lm_head_weight, mx::float32)));
        }, temperature, sample_seed, query_pos_override);
    }
};
inline void DFlash2State::commit_context(const DFlash2Model& model, const Array& tap_concat,
                                         const std::vector<int>& positions) { model.commit_context(*this, tap_concat, positions); }
template <class LmHeadFn>
DFlash2Proposal DFlash2State::propose_block(const DFlash2Model& model, uint32_t anchor_token_id, const Array& embed_tokens,
                                            LmHeadFn&& lm_head_fn, float temperature, uint64_t sample_seed, int query_pos_override) const {
    return model.propose_block(*this, anchor_token_id, embed_tokens, std::forward<LmHeadFn>(lm_head_fn),
                               temperature, sample_seed, query_pos_override);
}
}  // namespace vf::dflash2
