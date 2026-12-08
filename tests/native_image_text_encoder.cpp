// Synthetic parity suite for the shared Qwen3 image text encoder.
//
//   c++ -std=c++20 -O2 -Wall -Wextra -Werror -Inative -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" tests/native_image_text_encoder.cpp \
//     native/image_text_encoder.cpp -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" \
//     -lmlx -lobjc -o target/native_image_text_encoder
//   target/native_image_text_encoder

#include "image_text_encoder.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

using namespace vf;
using namespace vf::image_text;

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what);
    } else {
        std::printf("PASS %s\n", what);
    }
}

Array synth_bf16(mx::Shape shape, uint32_t seed, float scale = 0.08f) {
    return mx::astype(
        mx::random::normal(shape, mx::float32, 0.0f, scale, mx::random::key(seed)),
        mx::bfloat16);
}

Array synth_norm(int dim, uint32_t seed, float base = 1.0f) {
    return mx::astype(
        base + mx::random::normal({dim}, mx::float32, 0.0f, 0.1f, mx::random::key(seed)),
        mx::bfloat16);
}

Array stock_1d_rope(const Array& x, float rope_theta) {
    const int rows = x.shape(0);
    const int heads = x.shape(1);
    const int dim = x.shape(2);
    const int half = dim / 2;
    std::vector<float> inv_freq_host(static_cast<size_t>(half));
    for (int k = 0; k < half; ++k) {
        const double exponent = static_cast<double>(2 * k) / static_cast<double>(dim);
        inv_freq_host[static_cast<size_t>(k)] = static_cast<float>(
            1.0 / std::pow(static_cast<double>(rope_theta), exponent));
    }
    const Array inv_freq(inv_freq_host.data(), {1, half}, mx::float32);
    const Array pos = mx::reshape(mx::astype(mx::arange(rows, mx::int32), mx::float32), {rows, 1});
    const Array angles = mx::expand_dims(pos * inv_freq, 1);
    const Array cosine = mx::cos(angles);
    const Array sine = mx::sin(angles);
    const auto x1 = mx::astype(mx::slice(x, {0, 0, 0}, {rows, heads, half}), mx::float32);
    const auto x2 = mx::astype(mx::slice(x, {0, 0, half}, {rows, heads, dim}), mx::float32);
    const auto r1 = mx::astype(x1 * cosine - x2 * sine, x.dtype());
    const auto r2 = mx::astype(x2 * cosine + x1 * sine, x.dtype());
    return mx::concatenate({r1, r2}, -1);
}

Array stock_forward_ref(const Weights& w, std::string_view root, std::span<const uint32_t> token_ids,
                        const Qwen3TextConfig& cfg) {
    const std::string p(root);
    const int rows = static_cast<int>(token_ids.size());
    auto x = w.embedding(Array(token_ids.data(), {rows}, mx::uint32), p + "embed_tokens");
    const float scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
    const auto pack = [](const Array& a) {
        return mx::transpose(mx::expand_dims(a, 0), {0, 2, 1, 3});
    };
    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string l = p + "layers." + std::to_string(i);
        const auto h = mx::fast::rms_norm(x, w.get(l + ".input_layernorm.weight"), cfg.rms_eps);
        const std::string a = l + ".self_attn";
        auto q = mx::reshape(w.linear(h, a + ".q_proj"), {rows, cfg.num_heads, cfg.head_dim});
        auto k = mx::reshape(w.linear(h, a + ".k_proj"), {rows, cfg.num_kv_heads, cfg.head_dim});
        const auto v = mx::reshape(w.linear(h, a + ".v_proj"), {rows, cfg.num_kv_heads, cfg.head_dim});
        q = stock_1d_rope(mx::fast::rms_norm(q, w.get(a + ".q_norm.weight"), cfg.rms_eps), cfg.rope_theta);
        k = stock_1d_rope(mx::fast::rms_norm(k, w.get(a + ".k_norm.weight"), cfg.rms_eps), cfg.rope_theta);
        const auto att = mx::fast::scaled_dot_product_attention(
            pack(q), pack(k), pack(v), scale, -1, "causal");
        const auto att2d = mx::reshape(mx::transpose(att, {0, 2, 1, 3}),
                                       {rows, cfg.num_heads * cfg.head_dim});
        x = x + w.linear(att2d, a + ".o_proj");
        const auto h2 = mx::fast::rms_norm(x, w.get(l + ".post_attention_layernorm.weight"), cfg.rms_eps);
        const std::string m = l + ".mlp";
        const auto gate_in = w.linear(h2, m + ".gate_proj");
        const auto gate = gate_in * mx::sigmoid(gate_in);
        const auto up = w.linear(h2, m + ".up_proj");
        x = x + w.linear(gate * up, m + ".down_proj");
        mx::eval(x);
    }
    if (cfg.apply_final_norm) {
        x = mx::fast::rms_norm(x, w.get(p + "norm.weight"), cfg.rms_eps);
        mx::eval(x);
    }
    return x;
}

void build_sentinel_checkpoint(const std::string& root, int layers, const Qwen3TextConfig& cfg,
                               std::unordered_map<std::string, Array>& map) {
    const int vocab = 24;
    uint32_t seed = 42;
    map.emplace(root + "embed_tokens.weight", synth_bf16({vocab, cfg.hidden_size}, seed++, 0.15f));
    for (int i = 0; i < layers; ++i) {
        const std::string l = root + "layers." + std::to_string(i);
        map.emplace(l + ".input_layernorm.weight", synth_norm(cfg.hidden_size, seed++));
        map.emplace(l + ".self_attn.q_proj.weight",
                    synth_bf16({cfg.num_heads * cfg.head_dim, cfg.hidden_size}, seed++));
        map.emplace(l + ".self_attn.k_proj.weight",
                    synth_bf16({cfg.num_kv_heads * cfg.head_dim, cfg.hidden_size}, seed++));
        map.emplace(l + ".self_attn.v_proj.weight",
                    synth_bf16({cfg.num_kv_heads * cfg.head_dim, cfg.hidden_size}, seed++));
        map.emplace(l + ".self_attn.o_proj.weight",
                    synth_bf16({cfg.hidden_size, cfg.num_heads * cfg.head_dim}, seed++));
        map.emplace(l + ".self_attn.q_norm.weight", synth_norm(cfg.head_dim, seed++));
        map.emplace(l + ".self_attn.k_norm.weight", synth_norm(cfg.head_dim, seed++));
        map.emplace(l + ".post_attention_layernorm.weight", synth_norm(cfg.hidden_size, seed++));
        map.emplace(l + ".mlp.gate_proj.weight", synth_bf16({cfg.ffn_size, cfg.hidden_size}, seed++));
        map.emplace(l + ".mlp.up_proj.weight", synth_bf16({cfg.ffn_size, cfg.hidden_size}, seed++));
        map.emplace(l + ".mlp.down_proj.weight", synth_bf16({cfg.hidden_size, cfg.ffn_size}, seed++));
    }
    // Use base=2.0f so final norm output strictly differs from unnormed hidden state.
    map.emplace(root + "norm.weight", synth_norm(cfg.hidden_size, seed++, 2.0f));
    map.emplace("lm_head.weight", synth_bf16({vocab, cfg.hidden_size}, seed++));
    map.emplace("visual.patch_embed.weight", synth_bf16({8, 8}, seed++));
    map.emplace("model.visual.blocks.0.weight", synth_bf16({8, 8}, seed++));
}

void test_prefix_and_final_norm_parity() {
    const Qwen3TextConfig tiny_pre{
        .num_layers = 3,
        .hidden_size = 32,
        .num_heads = 4,
        .num_kv_heads = 2,
        .head_dim = 8,
        .ffn_size = 64,
        .rms_eps = 1e-6f,
        .rope_theta = 1000000.0f,
        .mrope_section = {2, 1, 1},
        .apply_final_norm = false,
    };
    auto tiny_post = tiny_pre;
    tiny_post.apply_final_norm = true;

    const std::vector<uint32_t> tokens = {2, 11, 7, 19, 4};

    for (const std::string& root : {std::string("model."), std::string(""), std::string("model.language_model.")}) {
        std::unordered_map<std::string, Array> full_map;
        build_sentinel_checkpoint(root, 4, tiny_post, full_map);

        const auto tmp_file = std::filesystem::temp_directory_path() /
            ("vf_test_image_text_" + std::to_string(static_cast<long>(getpid())) + ".safetensors");
        mx::save_safetensors(tmp_file.string(), full_map);

        const Weights w_pre = load_qwen3_weights(tmp_file, 3, false);
        const Weights w_post = load_qwen3_weights(tmp_file, 3, true);
        std::filesystem::remove(tmp_file);

        check(!w_pre.has(root + "layers.3.input_layernorm.weight"), "pre_skips_layer_3");
        check(!w_pre.has(root + "norm.weight"), "pre_skips_final_norm");
        check(!w_pre.has("lm_head.weight"), "pre_skips_lm_head");
        check(!w_pre.has("visual.patch_embed.weight"), "pre_skips_visual");
        check(!w_pre.has("model.visual.blocks.0.weight"), "pre_skips_model_visual");

        check(!w_post.has(root + "layers.3.input_layernorm.weight"), "post_skips_layer_3");
        check(w_post.has(root + "norm.weight"), "post_keeps_final_norm");
        check(!w_post.has("lm_head.weight"), "post_skips_lm_head");

        Weights full_weights;
        full_weights.tensors = std::move(full_map);

        const auto actual_pre = encode_qwen3_text(w_pre, tokens, tiny_pre);
        const auto ref_pre = stock_forward_ref(full_weights, root, tokens, tiny_pre);
        const auto actual_post = encode_qwen3_text(w_post, tokens, tiny_post);
        const auto ref_post = stock_forward_ref(full_weights, root, tokens, tiny_post);
        mx::eval(actual_pre, ref_pre, actual_post, ref_post);

        const bool pre_zero_ulp = mx::array_equal(
            mx::view(actual_pre, mx::uint16), mx::view(ref_pre, mx::uint16)).item<bool>();
        const bool post_zero_ulp = mx::array_equal(
            mx::view(actual_post, mx::uint16), mx::view(ref_post, mx::uint16)).item<bool>();
        const bool pre_ne_post = !mx::array_equal(
            mx::view(actual_pre, mx::uint16), mx::view(actual_post, mx::uint16)).item<bool>();

        check(pre_zero_ulp, "apply_final_norm_false_0_ulp_vs_stock");
        check(post_zero_ulp, "apply_final_norm_true_0_ulp_vs_stock");
        check(pre_ne_post, "pre_norm_strictly_differs_from_post_norm");
    }
}

void test_1d_and_mrope_0_ulp() {
    constexpr int L = 6;
    constexpr int H = 4;
    constexpr int D = 128;
    constexpr float theta = 1000000.0f;
    const std::array<int, 3> section = {24, 20, 20};

    const auto x_f32 = mx::random::normal({L, H, D}, mx::float32, 0.0f, 1.0f, mx::random::key(777));
    const auto x_bf16 = mx::astype(x_f32, mx::bfloat16);

    const auto p = mx::arange(L, mx::int32);
    const auto pos_1d = mx::stack({p, p, p}, 1);

    const auto mrope_f32 = apply_interleaved_mrope(x_f32, pos_1d, section, theta);
    const auto ref1d_f32 = stock_1d_rope(x_f32, theta);
    const auto mrope_bf16 = apply_interleaved_mrope(x_bf16, pos_1d, section, theta);
    const auto ref1d_bf16 = stock_1d_rope(x_bf16, theta);
    mx::eval(mrope_f32, ref1d_f32, mrope_bf16, ref1d_bf16);

    check(mx::array_equal(mx::view(mrope_f32, mx::uint32), mx::view(ref1d_f32, mx::uint32)).item<bool>(),
          "1d_rope_degeneration_f32_0_ulp");
    check(mx::array_equal(mx::view(mrope_bf16, mx::uint16), mx::view(ref1d_bf16, mx::uint16)).item<bool>(),
          "1d_rope_degeneration_bf16_0_ulp");

    // Non-degenerate 3D M-RoPE parity vs explicit stock axis gather.
    const std::vector<int32_t> pos3d_host = {
        0, 1, 2,
        1, 3, 5,
        2, 4, 6,
        3, 7, 9,
        4, 2, 8,
        5, 6, 1,
    };
    const Array pos3d(pos3d_host.data(), {L, 3}, mx::int32);
    const auto mrope_3d = apply_interleaved_mrope(x_f32, pos3d, section, theta);
    const auto axes = build_interleaved_mrope_axes(section);
    std::vector<float> inv_freq_host(64);
    for (int k = 0; k < 64; ++k) {
        inv_freq_host[static_cast<size_t>(k)] = static_cast<float>(
            1.0 / std::pow(static_cast<double>(theta), static_cast<double>(2 * k) / 128.0));
    }
    const Array inv_freq(inv_freq_host.data(), {64}, mx::float32);
    const auto ang = mx::expand_dims(mx::astype(mx::take(pos3d, axes, 1), mx::float32) * inv_freq, 1);
    const auto x1 = mx::slice(x_f32, {0, 0, 0}, {L, H, 64});
    const auto x2 = mx::slice(x_f32, {0, 0, 64}, {L, H, D});
    const auto ref_3d = mx::concatenate({x1 * mx::cos(ang) - x2 * mx::sin(ang),
                                         x2 * mx::cos(ang) + x1 * mx::sin(ang)}, -1);
    mx::eval(mrope_3d, ref_3d);
    check(mx::array_equal(mx::view(mrope_3d, mx::uint32), mx::view(ref_3d, mx::uint32)).item<bool>(),
          "3d_interleaved_mrope_0_ulp_vs_stock");
}

void test_sharded_index_and_traversal_guard() {
    const auto dir = std::filesystem::temp_directory_path() /
        ("vf_image_text_shards_" + std::to_string(static_cast<long>(getpid())));
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);

    const Qwen3TextConfig tiny{
        .num_layers = 2,
        .hidden_size = 32,
        .num_heads = 4,
        .num_kv_heads = 2,
        .head_dim = 8,
        .ffn_size = 64,
        .apply_final_norm = true,
    };
    std::unordered_map<std::string, Array> full_map;
    build_sentinel_checkpoint("model.", 3, tiny, full_map);

    std::unordered_map<std::string, Array> shard1;
    std::unordered_map<std::string, Array> shard2;
    for (auto& [k, v] : full_map) {
        if (k == "model.norm.weight") {
            shard2.emplace(k, v);
        } else {
            shard1.emplace(k, v);
        }
    }
    mx::save_safetensors((dir / "model-00001-of-00002.safetensors").string(), shard1);
    mx::save_safetensors((dir / "model-00002-of-00002.safetensors").string(), shard2);
    {
        std::ofstream idx(dir / "model.safetensors.index.json");
        idx << "{\"weight_map\": {";
        bool first = true;
        for (const auto& [k, _] : shard1) {
            if (!first) idx << ", ";
            idx << "\"" << k << "\": \"model-00001-of-00002.safetensors\"";
            first = false;
        }
        idx << ", \"model.norm.weight\": \"model-00002-of-00002.safetensors\"}}";
    }

    const Weights w_no_norm = load_qwen3_weights(dir, 2, false);
    const Weights w_with_norm = load_qwen3_weights(dir, 2, true);
    check(!w_no_norm.has("model.norm.weight"), "sharded_keep_final_norm_false");
    check(w_with_norm.has("model.norm.weight"), "sharded_keep_final_norm_true");

    {
        std::ofstream idx(dir / "model.safetensors.index.json");
        idx << R"({"weight_map": {"model.embed_tokens.weight": "../escape.safetensors"}})";
    }
    bool threw = false;
    try {
        (void)load_qwen3_weights(dir, 2, true);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    std::filesystem::remove_all(dir);
    check(threw, "sharded_traversal_rejected");
}

} // namespace

int main() {
    test_prefix_and_final_norm_parity();
    test_1d_and_mrope_0_ulp();
    test_sharded_index_and_traversal_guard();
    return failures == 0 ? 0 : 1;
}
