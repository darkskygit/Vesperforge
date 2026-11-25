#include "moss.hpp"
#include "attention.hpp"

#include <cmath>

namespace vf::moss {
namespace {

constexpr int key_heads = 16;
constexpr int value_heads = 32;
constexpr int head_dim = 128;
constexpr int key_width = key_heads * head_dim;
constexpr int value_width = value_heads * head_dim;
constexpr int conv_width = 2 * key_width + value_width;

Array centered_norm(const Weights& w, const Array& x, const std::string& name) {
    return attention_detail::centered_norm(x, w.get(name + ".weight"));
}

Array unit_keys(const Array& x) {
    const auto f = mx::astype(x, mx::float32);
    const auto norm = mx::maximum(mx::sqrt(mx::sum(mx::square(f), -1, true)), Array(1e-12f));
    return mx::astype(mx::astype(f / norm, x.dtype()), mx::float32);
}

Array delta(const Weights& w, const Array& x, const std::string& name) {
    const int rows = x.shape(0);
    const auto qkv = linear(w, x, name + ".in_proj_qkv");
    const auto z = linear(w, x, name + ".in_proj_z");
    auto input = mx::concatenate({mx::zeros({3, conv_width}, x.dtype()), qkv}, 0);
    auto filter = mx::transpose(w.get(name + ".conv1d.weight"), {0, 2, 1});
    const auto projected = silu(mx::squeeze(mx::conv1d(mx::expand_dims(input, 0), filter, 1, 0, 1, conv_width), 0));
    const auto qshape = mx::Shape{1, rows, key_heads, head_dim};
    const auto q = unit_keys(mx::reshape(mx::slice(projected, {0, 0}, {rows, key_width}), qshape))
        / std::sqrt(static_cast<float>(head_dim));
    const auto k = unit_keys(mx::reshape(mx::slice(projected, {0, key_width}, {rows, 2 * key_width}), qshape));
    const auto v = mx::reshape(mx::slice(projected, {0, 2 * key_width}, {rows, conv_width}),
                               {1, rows, value_heads, head_dim});
    const auto a = mx::astype(linear(w, x, name + ".in_proj_a"), mx::float32);
    const auto log_decay = -mx::exp(mx::astype(w.get(name + ".A_log"), mx::float32))
        * mx::logaddexp(a + mx::astype(w.get(name + ".dt_bias"), mx::float32), Array(0.0f));
    const auto beta = mx::sigmoid(linear(w, x, name + ".in_proj_b"));
    const auto scanned = attention_detail::delta_scan<value_heads>(
        q, k, v, mx::expand_dims(mx::exp(log_decay), 0), mx::expand_dims(beta, 0), std::nullopt);
    const auto out = mx::reshape(mx::astype(scanned[0], x.dtype()), {rows, value_heads, head_dim});
    const auto gated = rms(w, out, name + ".norm") * silu(mx::reshape(z, out.shape()));
    return linear(w, mx::reshape(gated, {rows, value_width}), name + ".out_proj");
}

Array gated_attention(const Weights& w, const Array& x, const std::string& name,
                      const Array& positions, const attention_detail::RotaryEmbedding& rotary) {
    constexpr int heads = 16, kv_heads = 4, dimension = 256;
    const int rows = x.shape(0);
    const auto qg = mx::reshape(linear(w, x, name + ".q_proj"), {rows, heads, 2 * dimension});
    const auto q = mx::slice(qg, {0, 0, 0}, {rows, heads, dimension});
    const auto gate = mx::slice(qg, {0, 0, dimension}, {rows, heads, 2 * dimension});
    const auto k = mx::reshape(linear(w, x, name + ".k_proj"), {rows, kv_heads, dimension});
    const auto v = mx::reshape(linear(w, x, name + ".v_proj"), k.shape());
    const auto qr = attention_detail::rope(centered_norm(w, q, name + ".q_norm"), positions, rotary);
    const auto kr = attention_detail::rope(centered_norm(w, k, name + ".k_norm"), positions, rotary);
    const auto attended = attention_heads(qr, kr, v, 1.0f / 16.0f, "causal");
    return linear(w, attended * mx::sigmoid(mx::reshape(gate, attended.shape())), name + ".o_proj");
}

} // namespace

Array encode(const Weights& w, std::span<const uint32_t> ids) {
    const std::string root = "model.language_model.";
    const auto rows = static_cast<int>(ids.size());
    auto x = w.embedding(Array(ids.data(), {rows}, mx::uint32), root + "embed_tokens");
    const auto p = mx::arange(rows, mx::int32);
    const auto positions = mx::stack({p, p, p}, 1);
    const attention_detail::RotaryEmbedding rotary(false);
    for (int i = 0; i < 32; ++i) {
        const auto name = root + "layers." + std::to_string(i);
        const auto normed = centered_norm(w, x, name + ".input_layernorm");
        x = x + (i % 4 == 3
            ? gated_attention(w, normed, name + ".self_attn", positions, rotary)
            : delta(w, normed, name + ".linear_attn"));
        const auto y = centered_norm(w, x, name + ".post_attention_layernorm");
        x = x + linear(w, silu(linear(w, y, name + ".mlp.gate_proj"))
                           * linear(w, y, name + ".mlp.up_proj"), name + ".mlp.down_proj");
        mx::eval(x);
    }
    return centered_norm(w, x, root + "norm");
}

} // namespace vf::moss
