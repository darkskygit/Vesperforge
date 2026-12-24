#pragma once

#include <mlx/mlx.h>

#include <string>
#include <unordered_map>

namespace vf::test {

namespace mx = mlx::core;

inline mx::array moss_text_bf16(const mx::Shape& shape, int& seed, float scale = 0.02f, float offset = 0.0f) {
    return mx::astype(offset + scale * mx::random::normal(shape, mx::float32, mx::random::key(seed++)),
                      mx::bfloat16);
}

// Synthetic MOSS text encoder: 32 tokens, hidden size 64 and the stock 32 layers.
inline std::unordered_map<std::string, mx::array> make_moss_text_tensors() {
    constexpr int vocab = 32;
    constexpr int hidden = 64;
    constexpr int mlp_dim = 64;
    constexpr int key_width = 16 * 128;
    constexpr int value_width = 32 * 128;
    constexpr int conv_width = 2 * key_width + value_width;
    constexpr int attn_q_out = 16 * 2 * 256;
    constexpr int attn_kv_out = 4 * 256;
    constexpr int attn_o_in = 16 * 256;

    int seed = 101;
    std::unordered_map<std::string, mx::array> tensors;
    const std::string root = "model.language_model.";
    tensors.emplace(root + "embed_tokens.weight", moss_text_bf16({vocab, hidden}, seed, 0.1f));
    tensors.emplace(root + "norm.weight", moss_text_bf16({hidden}, seed, 0.05f));
    // Decoy non-language-model tensor that must be ignored by both paths.
    tensors.emplace("lm_head.weight", moss_text_bf16({vocab, hidden}, seed, 0.05f));

    for (int i = 0; i < 32; ++i) {
        const std::string p = root + "layers." + std::to_string(i) + ".";
        tensors.emplace(p + "input_layernorm.weight", moss_text_bf16({hidden}, seed, 0.05f));
        tensors.emplace(p + "post_attention_layernorm.weight", moss_text_bf16({hidden}, seed, 0.05f));
        if (i % 4 == 3) {
            const std::string a = p + "self_attn.";
            tensors.emplace(a + "q_proj.weight", moss_text_bf16({attn_q_out, hidden}, seed));
            tensors.emplace(a + "k_proj.weight", moss_text_bf16({attn_kv_out, hidden}, seed));
            tensors.emplace(a + "v_proj.weight", moss_text_bf16({attn_kv_out, hidden}, seed));
            tensors.emplace(a + "o_proj.weight", moss_text_bf16({hidden, attn_o_in}, seed));
            tensors.emplace(a + "q_norm.weight", moss_text_bf16({256}, seed, 0.05f));
            tensors.emplace(a + "k_norm.weight", moss_text_bf16({256}, seed, 0.05f));
        } else {
            const std::string l = p + "linear_attn.";
            tensors.emplace(l + "in_proj_qkv.weight", moss_text_bf16({conv_width, hidden}, seed));
            tensors.emplace(l + "in_proj_z.weight", moss_text_bf16({value_width, hidden}, seed));
            tensors.emplace(l + "in_proj_a.weight", moss_text_bf16({32, hidden}, seed));
            tensors.emplace(l + "in_proj_b.weight", moss_text_bf16({32, hidden}, seed));
            tensors.emplace(l + "out_proj.weight", moss_text_bf16({hidden, value_width}, seed));
            tensors.emplace(l + "conv1d.weight", moss_text_bf16({conv_width, 1, 4}, seed));
            tensors.emplace(l + "A_log", moss_text_bf16({32}, seed, 0.1f, -2.0f));
            tensors.emplace(l + "dt_bias", moss_text_bf16({32}, seed, 0.1f));
            tensors.emplace(l + "norm.weight", moss_text_bf16({128}, seed, 0.05f, 1.0f));
        }
        tensors.emplace(p + "mlp.gate_proj.weight", moss_text_bf16({mlp_dim, hidden}, seed));
        tensors.emplace(p + "mlp.up_proj.weight", moss_text_bf16({mlp_dim, hidden}, seed));
        tensors.emplace(p + "mlp.down_proj.weight", moss_text_bf16({hidden, mlp_dim}, seed));
    }
    return tensors;
}

} // namespace vf::test
