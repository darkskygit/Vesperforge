// Synthetic parity suite for the shared Qwen3 image text encoder.
//
//   c++ -std=c++20 -O2 -Wall -Wextra -Werror -Inative -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" tests/native_image_text_encoder.cpp \
//     native/image_text_encoder.cpp native/image_projection.cpp -L"$MLX_ROOT/lib" \
//     -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o target/native_image_text_encoder
//   target/native_image_text_encoder

#include "image_text_encoder.hpp"
#include "image_projection.hpp"

#include <mlx/primitives.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <set>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace vf::image_text {
Array silu_mul(const Array& gate, const Array& up);
uint64_t image_text_pipe_step_count() noexcept;
} // namespace vf::image_text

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

    for (const std::string& root : {
             std::string("model."),
             std::string(""),
             std::string("model.language_model."),
             std::string("language_model."),
         }) {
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

void test_multitap_and_expanded_q_0_ulp() {
    const Qwen3TextConfig cfg{
        .num_layers = 4,
        .hidden_size = 32,
        .num_heads = 4,
        .num_kv_heads = 2,
        .head_dim = 16, // q_dim = 64 != hidden_size = 32
        .ffn_size = 64,
        .rms_eps = 1e-6f,
        .rope_theta = 5000000.0f,
        .mrope_section = {4, 2, 2},
        .apply_final_norm = false,
    };
    const std::string root = "language_model.";
    std::unordered_map<std::string, Array> full_map;
    build_sentinel_checkpoint(root, 5, cfg, full_map);

    const auto tmp_file = std::filesystem::temp_directory_path() /
        ("vf_test_image_text_taps_" + std::to_string(static_cast<long>(getpid())) + ".safetensors");
    mx::save_safetensors(tmp_file.string(), full_map);
    const Weights truncated = load_qwen3_weights(tmp_file, 4, false);
    std::filesystem::remove(tmp_file);

    check(truncated.has("language_model.embed_tokens.weight"), "lm_prefix_keeps_embed");
    check(truncated.has("language_model.layers.3.self_attn.q_proj.weight"), "lm_prefix_keeps_layer_3");
    check(!truncated.has("language_model.layers.4.input_layernorm.weight"), "lm_prefix_skips_layer_4");
    check(!truncated.has("language_model.norm.weight"), "lm_prefix_skips_norm");

    const std::vector<uint32_t> tokens = {1, 5, 13, 9, 2};
    const int rows = static_cast<int>(tokens.size());
    const auto p = mx::arange(rows, mx::int32);
    const auto pos = mx::stack({p, p, p}, 1);

    const std::vector<int> tap_indices = {0, 2, 4};
    const auto taps = encode_qwen3_taps(truncated, tokens, pos, tap_indices, cfg);
    check(taps.size() == 3, "multitap_count_3");

    Weights full_weights;
    full_weights.tensors = std::move(full_map);
    const auto ref0 = full_weights.embedding(Array(tokens.data(), {rows}, mx::uint32), root + "embed_tokens");
    auto cfg2 = cfg;
    cfg2.num_layers = 2;
    const auto ref2 = stock_forward_ref(full_weights, root, tokens, cfg2);
    const auto ref4 = stock_forward_ref(full_weights, root, tokens, cfg);
    mx::eval(taps[0], taps[1], taps[2], ref0, ref2, ref4);

    check(mx::array_equal(mx::view(taps[0], mx::uint16), mx::view(ref0, mx::uint16)).item<bool>(),
          "multitap_0_embed_0_ulp");
    check(mx::array_equal(mx::view(taps[1], mx::uint16), mx::view(ref2, mx::uint16)).item<bool>(),
          "multitap_2_expanded_q64_0_ulp");
    check(mx::array_equal(mx::view(taps[2], mx::uint16), mx::view(ref4, mx::uint16)).item<bool>(),
          "multitap_4_expanded_q64_0_ulp");
}

void add_int8_convrot(std::unordered_map<std::string, Array>& m, const std::string& prefix,
                      int n, int k, uint32_t& seed) {
    const auto raw = mx::random::normal({n, k}, mx::float32, 0.0f, 30.0f, mx::random::key(seed++));
    const auto q = mx::astype(mx::clip(mx::round(raw), Array(-127.0f), Array(127.0f)), mx::int8);
    const auto sc = mx::abs(mx::random::normal({n, 1}, mx::float32, 0.02f, 0.005f, mx::random::key(seed++))) + 0.002f;
    static constexpr char kComfyJson[] =
        "{\"format\": \"int8_tensorwise\", \"convrot\": true, \"convrot_groupsize\": 256}";
    std::vector<uint8_t> meta(std::begin(kComfyJson), std::end(kComfyJson) - 1);
    m.emplace(prefix + ".weight", q);
    m.emplace(prefix + ".weight_scale", sc);
    m.emplace(prefix + ".comfy_quant", Array(meta.data(), {static_cast<int>(meta.size())}, mx::uint8));
}

void test_int8_convrot_embed_and_layers_parity() {
    const Qwen3TextConfig cfg{
        .num_layers = 2,
        .hidden_size = 256,
        .num_heads = 4,
        .num_kv_heads = 2,
        .head_dim = 128,
        .ffn_size = 512,
        .rms_eps = 1e-6f,
        .rope_theta = 5000000.0f,
        .mrope_section = {24, 20, 20},
        .apply_final_norm = false,
    };
    const int vocab = 16;
    const std::string root = "language_model.";
    uint32_t seed = 900;
    std::unordered_map<std::string, Array> full_map;
    add_int8_convrot(full_map, root + "embed_tokens", vocab, cfg.hidden_size, seed);
    for (int i = 0; i < 3; ++i) {
        const std::string l = root + "layers." + std::to_string(i);
        full_map.emplace(l + ".input_layernorm.weight", synth_norm(cfg.hidden_size, seed++));
        add_int8_convrot(full_map, l + ".self_attn.q_proj", cfg.num_heads * cfg.head_dim, cfg.hidden_size, seed);
        add_int8_convrot(full_map, l + ".self_attn.k_proj", cfg.num_kv_heads * cfg.head_dim, cfg.hidden_size, seed);
        add_int8_convrot(full_map, l + ".self_attn.v_proj", cfg.num_kv_heads * cfg.head_dim, cfg.hidden_size, seed);
        add_int8_convrot(full_map, l + ".self_attn.o_proj", cfg.hidden_size, cfg.num_heads * cfg.head_dim, seed);
        full_map.emplace(l + ".self_attn.q_norm.weight", synth_norm(cfg.head_dim, seed++));
        full_map.emplace(l + ".self_attn.k_norm.weight", synth_norm(cfg.head_dim, seed++));
        full_map.emplace(l + ".post_attention_layernorm.weight", synth_norm(cfg.hidden_size, seed++));
        add_int8_convrot(full_map, l + ".mlp.gate_proj", cfg.ffn_size, cfg.hidden_size, seed);
        add_int8_convrot(full_map, l + ".mlp.up_proj", cfg.ffn_size, cfg.hidden_size, seed);
        add_int8_convrot(full_map, l + ".mlp.down_proj", cfg.hidden_size, cfg.ffn_size, seed);
    }
    full_map.emplace(root + "norm.weight", synth_norm(cfg.hidden_size, seed++));
    full_map.emplace("lm_head.weight", synth_bf16({vocab, cfg.hidden_size}, seed++));
    full_map.emplace("visual.patch_embed.weight", synth_bf16({8, 8}, seed++));

    const auto tmp_file = std::filesystem::temp_directory_path() /
        ("vf_test_image_text_i8_" + std::to_string(static_cast<long>(getpid())) + ".safetensors");
    mx::save_safetensors(tmp_file.string(), full_map);
    const Weights w = load_qwen3_weights(tmp_file, 2, false);
    std::filesystem::remove(tmp_file);

    check(w.has(root + "embed_tokens.weight_scale") && w.has(root + "embed_tokens.comfy_quant"),
          "i8_keeps_embed_quant_meta");
    check(w.has(root + "layers.1.mlp.down_proj.weight_scale") &&
              w.has(root + "layers.1.mlp.down_proj.comfy_quant"),
          "i8_keeps_layer_quant_meta");
    check(!w.has(root + "layers.2.self_attn.q_proj.weight_scale"), "i8_skips_layer2_quant_meta");
    check(!w.has(root + "norm.weight") && !w.has("lm_head.weight") && !w.has("visual.patch_embed.weight"),
          "i8_skips_norm_lm_head_visual");

    const std::vector<uint32_t> tokens = {3, 11, 2, 14};
    const int rows = static_cast<int>(tokens.size());
    const auto p = mx::arange(rows, mx::int32);
    const auto pos = mx::stack({p, p, p}, 1);
    const std::vector<int> tap_indices = {0, 1, 2};
    const auto taps = encode_qwen3_taps(w, tokens, pos, tap_indices, cfg);

    // Independent unshared reference using inverse H_256 embed dequant and linear_auto.
    const Array tok_arr(tokens.data(), {rows}, mx::uint32);
    const auto emb_rows = mx::take(w.get(root + "embed_tokens.weight"), tok_arr, 0);
    const auto emb_sc = mx::take(
        mx::reshape(w.get(root + "embed_tokens.weight_scale"), {vocab}), tok_arr, 0);
    const auto emb_ref = mx::astype(
        vf::image_proj::apply_conference_h256(
            mx::astype(emb_rows, mx::float32) * mx::expand_dims(emb_sc, -1)),
        mx::bfloat16);
    auto x = emb_ref;
    const float scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
    const auto pack = [](const Array& a) {
        return mx::transpose(mx::expand_dims(a, 0), {0, 2, 1, 3});
    };
    std::vector<Array> refs = {emb_ref};
    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string l = root + "layers." + std::to_string(i);
        const auto h = mx::fast::rms_norm(x, w.get(l + ".input_layernorm.weight"), cfg.rms_eps);
        const std::string a = l + ".self_attn";
        auto q = mx::reshape(vf::image_proj::linear_auto(h, w, a + ".q_proj"),
                             {rows, cfg.num_heads, cfg.head_dim});
        auto k = mx::reshape(vf::image_proj::linear_auto(h, w, a + ".k_proj"),
                             {rows, cfg.num_kv_heads, cfg.head_dim});
        const auto v = mx::reshape(vf::image_proj::linear_auto(h, w, a + ".v_proj"),
                                   {rows, cfg.num_kv_heads, cfg.head_dim});
        q = apply_interleaved_mrope(
            mx::fast::rms_norm(q, w.get(a + ".q_norm.weight"), cfg.rms_eps),
            pos, cfg.mrope_section, cfg.rope_theta);
        k = apply_interleaved_mrope(
            mx::fast::rms_norm(k, w.get(a + ".k_norm.weight"), cfg.rms_eps),
            pos, cfg.mrope_section, cfg.rope_theta);
        const auto att = mx::fast::scaled_dot_product_attention(
            pack(q), pack(k), pack(v), scale, -1, "causal");
        const auto att2d = mx::reshape(mx::transpose(att, {0, 2, 1, 3}),
                                       {rows, cfg.num_heads * cfg.head_dim});
        x = x + vf::image_proj::linear_auto(att2d, w, a + ".o_proj");

        const auto h2 = mx::fast::rms_norm(x, w.get(l + ".post_attention_layernorm.weight"), cfg.rms_eps);
        const std::string m = l + ".mlp";
        const auto gate_in = vf::image_proj::linear_auto(h2, w, m + ".gate_proj");
        const auto gate = gate_in * mx::sigmoid(gate_in);
        const auto up = vf::image_proj::linear_auto(h2, w, m + ".up_proj");
        x = x + vf::image_proj::linear_auto(gate * up, w, m + ".down_proj");
        mx::eval(x);
        refs.push_back(x);
    }

    mx::eval(taps[0], taps[1], taps[2], refs[0], refs[1], refs[2]);
    check(mx::array_equal(mx::view(taps[0], mx::uint16), mx::view(refs[0], mx::uint16)).item<bool>(),
          "i8_embed_inverse_h256_0_ulp");
    check(mx::array_equal(mx::view(taps[1], mx::uint16), mx::view(refs[1], mx::uint16)).item<bool>(),
          "i8_layer0_convrot_shared_0_ulp");
    check(mx::array_equal(mx::view(taps[2], mx::uint16), mx::view(refs[2], mx::uint16)).item<bool>(),
          "i8_layer1_convrot_shared_0_ulp");

    // Out-of-range Qwen3 token ID must fail closed on CPU before GPU embedding lookup.
    bool oob_qwen_rejected = false;
    try {
        const std::vector<uint32_t> bad_tokens{0u, static_cast<uint32_t>(vocab)};
        const Array bad_pos = mx::zeros({2, 3}, mx::int32);
        const std::vector<int> bad_taps{0};
        (void)encode_qwen3_taps(w, bad_tokens, bad_pos, bad_taps, cfg);
    } catch (const std::runtime_error&) {
        oob_qwen_rejected = true;
    }
    check(oob_qwen_rejected, "qwen3_token_id_oob_fail_closed");
}

void check_text_compile_device(const Array& output, mx::Device device, const char* label) {
    bool compiled = false;
    std::vector<Array> stack{output};
    while (!stack.empty()) {
        auto node = std::move(stack.back());
        stack.pop_back();
        if (!node.has_primitive()) {
            continue;
        }
        if (std::string_view(node.primitive().name()).starts_with("Compiled")) {
            check(node.primitive().stream().device == device, label);
            compiled = true;
        }
        stack.insert(stack.end(), node.inputs().begin(), node.inputs().end());
    }
    check(compiled == (device == mx::Device::gpu), label);
}

template <typename Bits>
std::vector<const void*> poison_text_pool(const Array& proto, mx::Dtype uint_dtype, Bits qnan) {
    mx::synchronize();
    mx::clear_cache();
    std::vector<Array> buffers;
    std::vector<const void*> addresses;
    for (int i = 0; i < 8; ++i) {
        Array bits(mx::allocator::malloc(proto.nbytes()), proto.shape(), uint_dtype);
        std::fill_n(bits.data<Bits>(), proto.size(), qnan);
        auto raw = mx::view(mx::view(bits, proto.dtype()), uint_dtype);
        mx::eval(raw);
        check(raw.data<Bits>()[0] == qnan && raw.data<Bits>()[proto.size() - 1] == qnan,
              "text encoder pool requires raw qNaN bits");
        addresses.push_back(raw.data<Bits>());
        buffers.push_back(std::move(raw));
    }
    mx::synchronize();
    return addresses;
}

template <typename Bits>
void check_text_fusions(mx::Dtype dtype, mx::Dtype uint_dtype, Bits negative_zero, Bits qnan,
                        Bits positive, Bits negative) {
    // 1. silu_mul with production [L, ffn_size] shape.
    {
        const mx::Shape shape{64, 512};
        const size_t n = 64 * 512;
        std::vector<Bits> gate_before(n), up_before(n);
        for (size_t i = 0; i < n; ++i) {
            gate_before[i] = i % 3 == 0 ? positive : negative;
            up_before[i] = i % 2 == 0 ? negative : positive;
        }
        gate_before[0] = negative_zero;
        up_before[0] = positive;
        gate_before[1] = 0;
        up_before[1] = negative_zero;
        const Array gate = mx::view(Array(gate_before.data(), shape, uint_dtype), dtype);
        const Array up = mx::view(Array(up_before.data(), shape, uint_dtype), dtype);
        const Array gate_snap = mx::view(Array(gate_before.data(), shape, uint_dtype), dtype);
        const Array up_snap = mx::view(Array(up_before.data(), shape, uint_dtype), dtype);
        mx::eval(gate, up, gate_snap, up_snap);

        for (auto device : {mx::Device::gpu, mx::Device::cpu, mx::Device::gpu}) {
            mx::set_default_device(device);
            auto ref = (gate_snap * mx::sigmoid(gate_snap)) * up_snap;
            auto sibling_ref = mx::negative(gate_snap);
            mx::eval(ref, sibling_ref);
            mx::synchronize();
            auto addresses = device == mx::Device::gpu ? poison_text_pool(gate, uint_dtype, qnan)
                                                       : std::vector<const void*>{};

            auto result = silu_mul(gate, up);
            auto sibling = mx::negative(gate);
            check_text_compile_device(result, device, "silu_mul must compile only on the GPU");
            mx::eval(result, sibling);
            mx::synchronize();
            check(result.flags().row_contiguous && sibling.flags().row_contiguous,
                  "silu_mul shared consumers must produce contiguous results");
            check(std::memcmp(gate.data<Bits>(), gate_before.data(), gate.nbytes()) == 0 &&
                      std::memcmp(up.data<Bits>(), up_before.data(), up.nbytes()) == 0,
                  "silu_mul must preserve shared input bits");
            check(std::memcmp(result.data<Bits>(), ref.data<Bits>(), ref.nbytes()) == 0 &&
                      std::memcmp(sibling.data<Bits>(), sibling_ref.data<Bits>(), sibling_ref.nbytes()) == 0,
                  "silu_mul must match stock bitwise");
            if (device == mx::Device::gpu) {
                check(std::find(addresses.begin(), addresses.end(), result.data<Bits>()) != addresses.end(),
                      "silu_mul output must reuse a poisoned pool address");
            }
        }
    }

    // 2. apply_interleaved_mrope with production [L, H, head_dim] broadcast shape.
    {
        const int rows = 32;
        const int heads = 16;
        const int dim = 128;
        const int half = dim / 2;
        const mx::Shape shape{rows, heads, dim};
        const mx::Shape half_shape{rows, heads, half};
        const size_t n = static_cast<size_t>(rows) * heads * dim;
        std::vector<Bits> x_before(n);
        for (size_t i = 0; i < n; ++i) {
            x_before[i] = i % 3 == 0 ? positive : negative;
        }
        x_before[0] = negative_zero;
        x_before[1] = 0;
        const Array x = mx::view(Array(x_before.data(), shape, uint_dtype), dtype);
        const Array x_snap = mx::view(Array(x_before.data(), shape, uint_dtype), dtype);
        const Array half_proto = mx::contiguous(mx::slice(x_snap, {0, 0, 0}, {rows, heads, half}));
        const auto p = mx::arange(rows, mx::int32);
        const auto pos = mx::stack({p, p, p}, 1);
        mx::eval(x, x_snap, half_proto, pos);

        const std::array<int, 3> section{24, 20, 20};
        constexpr float theta = 1000000.0f;
        for (auto device : {mx::Device::gpu, mx::Device::cpu, mx::Device::gpu}) {
            mx::set_default_device(device);
            auto ref = stock_1d_rope(x_snap, theta);
            auto ref_rot1 = mx::contiguous(mx::slice(ref, {0, 0, 0}, {rows, heads, half}));
            auto ref_rot2 = mx::contiguous(mx::slice(ref, {0, 0, half}, {rows, heads, dim}));
            auto sibling_ref = mx::negative(x_snap);
            mx::eval(ref, ref_rot1, ref_rot2, sibling_ref);
            mx::synchronize();
            auto half_addresses = device == mx::Device::gpu ? poison_text_pool(half_proto, uint_dtype, qnan)
                                                            : std::vector<const void*>{};

            auto result = apply_interleaved_mrope(x, pos, section, theta);
            auto sibling = mx::negative(x);
            check(result.inputs().size() == 2, "mrope concatenate must take two half-width rotated tensors");
            auto rot1 = result.inputs()[0];
            auto rot2 = result.inputs()[1];
            check(rot1.shape() == half_shape && rot2.shape() == half_shape,
                  "mrope compiled outputs must have half-width shape");
            check_text_compile_device(result, device, "mrope rotation must compile only on the GPU");
            mx::eval(rot1, rot2, result, sibling);
            mx::synchronize();
            check(rot1.flags().row_contiguous && rot2.flags().row_contiguous &&
                      result.flags().row_contiguous && sibling.flags().row_contiguous,
                  "mrope shared consumers must produce contiguous results");
            check(std::memcmp(x.data<Bits>(), x_before.data(), x.nbytes()) == 0,
                  "mrope fusion must preserve shared input bits");
            check(std::memcmp(rot1.data<Bits>(), ref_rot1.data<Bits>(), ref_rot1.nbytes()) == 0 &&
                      std::memcmp(rot2.data<Bits>(), ref_rot2.data<Bits>(), ref_rot2.nbytes()) == 0,
                  "mrope half-width compiled outputs must match stock bitwise");
            check(std::memcmp(result.data<Bits>(), ref.data<Bits>(), ref.nbytes()) == 0 &&
                      std::memcmp(sibling.data<Bits>(), sibling_ref.data<Bits>(), sibling_ref.nbytes()) == 0,
                  "mrope full-width output must match stock bitwise");
            if (device == mx::Device::gpu) {
                check(std::find(half_addresses.begin(), half_addresses.end(), rot1.data<Bits>()) !=
                              half_addresses.end() &&
                          std::find(half_addresses.begin(), half_addresses.end(), rot2.data<Bits>()) !=
                              half_addresses.end() &&
                          rot1.data<Bits>() != rot2.data<Bits>(),
                      "mrope half-width compiled outputs must reuse distinct poisoned pool addresses");
            }
        }
    }
    mx::set_default_device(mx::Device::gpu);
}

struct ScopedEnvVar {
    std::string name;
    std::optional<std::string> prev;

    ScopedEnvVar(const char* key, const char* value) : name(key) {
        if (const char* cur = std::getenv(key)) {
            prev = std::string(cur);
        }
        if (value) {
            setenv(name.c_str(), value, 1);
        } else {
            unsetenv(name.c_str());
        }
    }

    ~ScopedEnvVar() {
        if (prev) {
            setenv(name.c_str(), prev->c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }

    ScopedEnvVar(const ScopedEnvVar&) = delete;
    ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;
};

void test_fusion_dispatch_and_peak() {
    if (!mx::is_available(mx::Device::gpu)) {
        check(false, "image text encoder fusion tests require a GPU");
        return;
    }
    mx::set_default_device(mx::Device::gpu);
    check_text_fusions<uint16_t>(mx::float16, mx::uint16, 0x8000, 0x7e05, 0x3400, 0xb400);
    check_text_fusions<uint16_t>(mx::bfloat16, mx::uint16, 0x8000, 0x7fc5, 0x3e80, 0xbe80);
    check_text_fusions<uint32_t>(mx::float32, mx::uint32, 0x80000000, 0x7fc51234, 0x3e800000, 0xbe800000);

    // Full encoder peak and bitwise parity at production max prompt length (L=512).
    Qwen3TextConfig cfg{};
    cfg.num_layers = 28;
    cfg.hidden_size = 1024;
    cfg.num_heads = 16;
    cfg.num_kv_heads = 8;
    cfg.head_dim = 128;
    cfg.ffn_size = 3072;
    cfg.apply_final_norm = true;

    constexpr int vocab = 128;
    constexpr int seq_len = 512;
    Weights w;
    const std::string root = "model.";
    w.tensors.emplace(root + "embed_tokens.weight", synth_bf16({vocab, cfg.hidden_size}, 101));
    const int q_dim = cfg.num_heads * cfg.head_dim;
    const int kv_dim = cfg.num_kv_heads * cfg.head_dim;
    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string l = root + "layers." + std::to_string(i);
        const uint32_t s = 200u + static_cast<uint32_t>(i) * 16u;
        w.tensors.emplace(l + ".input_layernorm.weight", synth_norm(cfg.hidden_size, s + 0));
        w.tensors.emplace(l + ".post_attention_layernorm.weight", synth_norm(cfg.hidden_size, s + 1));
        w.tensors.emplace(l + ".self_attn.q_proj.weight", synth_bf16({q_dim, cfg.hidden_size}, s + 2));
        w.tensors.emplace(l + ".self_attn.k_proj.weight", synth_bf16({kv_dim, cfg.hidden_size}, s + 3));
        w.tensors.emplace(l + ".self_attn.v_proj.weight", synth_bf16({kv_dim, cfg.hidden_size}, s + 4));
        w.tensors.emplace(l + ".self_attn.o_proj.weight", synth_bf16({cfg.hidden_size, q_dim}, s + 5));
        w.tensors.emplace(l + ".self_attn.q_norm.weight", synth_norm(cfg.head_dim, s + 6));
        w.tensors.emplace(l + ".self_attn.k_norm.weight", synth_norm(cfg.head_dim, s + 7));
        w.tensors.emplace(l + ".mlp.gate_proj.weight", synth_bf16({cfg.ffn_size, cfg.hidden_size}, s + 8));
        w.tensors.emplace(l + ".mlp.up_proj.weight", synth_bf16({cfg.ffn_size, cfg.hidden_size}, s + 9));
        w.tensors.emplace(l + ".mlp.down_proj.weight", synth_bf16({cfg.hidden_size, cfg.ffn_size}, s + 10));
    }
    w.tensors.emplace(root + "norm.weight", synth_norm(cfg.hidden_size, 999));
    for (auto& [k, v] : w.tensors) {
        mx::eval(v);
    }
    mx::synchronize();

    std::vector<uint32_t> tokens(seq_len);
    for (int i = 0; i < seq_len; ++i) {
        tokens[static_cast<size_t>(i)] = static_cast<uint32_t>((i * 17 + 3) % vocab);
    }

    auto run_enc = [&](bool fused) {
        // Keep per-layer sync eval so this fusion peak check compares apples-to-apples
        // against stock_forward_ref without 1-lag overlap jitter.
        ScopedEnvVar sync_pipe("VESPERFORGE_IMAGE_TEXT_PIPE", "0");
        auto out = fused ? encode_qwen3_text(w, tokens, cfg) : stock_forward_ref(w, root, tokens, cfg);
        mx::eval(out);
        mx::synchronize();
        return out;
    };
    (void)run_enc(false);
    (void)run_enc(true);

    auto measure = [&](bool fused) {
        mx::synchronize();
        mx::clear_cache();
        const size_t active = mx::get_active_memory();
        mx::reset_peak_memory();
        auto out = run_enc(fused);
        const size_t peak = mx::get_peak_memory();
        check(peak >= active, "text encoder MLX peak fell below active bytes");
        return std::pair{std::move(out), peak - active};
    };
    const auto [stock, stock_peak] = measure(false);
    const auto [fused, fused_peak] = measure(true);
    auto finite = mx::all(mx::isfinite(fused));
    mx::eval(finite);
    check(finite.item<bool>() && stock.shape() == fused.shape() &&
              std::memcmp(stock.data<uint16_t>(), fused.data<uint16_t>(), stock.nbytes()) == 0,
          "full text encoder must be finite and match stock bitwise");
    std::printf("text encoder L=512 stock peak=%zu fused peak=%zu bytes\n", stock_peak, fused_peak);
    constexpr size_t mib = 1024 * 1024;
    check(stock_peak >= fused_peak + 8 * mib, "full text encoder must save at least 8 MiB");

    auto run_piped = [&]() {
        ScopedEnvVar default_pipe("VESPERFORGE_IMAGE_TEXT_PIPE", nullptr);
        auto out = encode_qwen3_text(w, tokens, cfg);
        mx::eval(out);
        mx::synchronize();
        return out;
    };
    (void)run_piped();

    mx::synchronize();
    mx::clear_cache();
    const size_t piped_active = mx::get_active_memory();
    mx::reset_peak_memory();
    const uint64_t steps_before = vf::image_text::image_text_pipe_step_count();
    const auto piped = run_piped();
    const uint64_t steps_delta = vf::image_text::image_text_pipe_step_count() - steps_before;
    const size_t piped_peak_raw = mx::get_peak_memory();
    check(piped_peak_raw >= piped_active, "piped text encoder MLX peak fell below active bytes");
    const size_t piped_peak = piped_peak_raw - piped_active;
    check(steps_delta == static_cast<uint64_t>(cfg.num_layers),
          "full text encoder default pipeline must hit all 28 layers");
    auto piped_finite = mx::all(mx::isfinite(piped));
    mx::eval(piped_finite);
    check(piped_finite.item<bool>() && stock.shape() == piped.shape() &&
              std::memcmp(stock.data<uint16_t>(), piped.data<uint16_t>(), stock.nbytes()) == 0,
          "full text encoder default pipeline must be finite and match stock bitwise");
    const long long peak_delta =
        static_cast<long long>(piped_peak) - static_cast<long long>(fused_peak);
    std::printf("text encoder L=512 piped peak=%zu bytes (delta=%+lld bytes vs sync), steps=%llu\n",
                piped_peak, peak_delta, static_cast<unsigned long long>(steps_delta));
}

struct ScopedDefaultDevice {
    mx::Device prev;

    explicit ScopedDefaultDevice(mx::Device target) : prev(mx::default_device()) {
        mx::set_default_device(target);
    }

    ~ScopedDefaultDevice() {
        mx::set_default_device(prev);
    }

    ScopedDefaultDevice(const ScopedDefaultDevice&) = delete;
    ScopedDefaultDevice& operator=(const ScopedDefaultDevice&) = delete;
};

bool poison_metal_pool_qnan_bf16(const mx::Shape& shape, int count = 4) {
    mx::synchronize();
    mx::clear_cache();

    size_t nelems = 1;
    for (int d : shape) {
        nelems *= static_cast<size_t>(d);
    }
    const size_t nbytes = nelems * sizeof(uint16_t);

    std::set<const void*> addrs;
    {
        std::vector<Array> junk;
        junk.reserve(static_cast<size_t>(count));
        for (int k = 0; k < count; ++k) {
            auto buffer = mx::allocator::malloc(nbytes);
            void* raw = buffer.buffer().raw_ptr();
            Array a(std::move(buffer), shape, mx::bfloat16);
            const uint16_t pattern = static_cast<uint16_t>(0x7fc1U + static_cast<uint16_t>(k));
            auto* dst = static_cast<uint16_t*>(raw);
            std::fill_n(dst, nelems, pattern);
            if (dst[0] != pattern || dst[nelems - 1] != pattern) {
                return false;
            }
            addrs.insert(raw);
            junk.push_back(std::move(a));
        }
        mx::synchronize();
    }
    if (addrs.size() != static_cast<size_t>(count)) {
        return false;
    }

    bool reused = false;
    {
        auto probe = mx::allocator::malloc(nbytes);
        void* raw = probe.buffer().raw_ptr();
        Array a(std::move(probe), shape, mx::bfloat16);
        reused = addrs.contains(raw);
        auto* dst = static_cast<uint16_t*>(raw);
        std::fill_n(dst, nelems, 0x7fc1U);
    }
    return reused;
}

void test_image_text_pipeline_modes() {
    const Qwen3TextConfig cfg_pre{
        .num_layers = 4,
        .hidden_size = 64,
        .num_heads = 4,
        .num_kv_heads = 2,
        .head_dim = 16,
        .ffn_size = 128,
        .rms_eps = 1e-6f,
        .rope_theta = 5000000.0f,
        .mrope_section = {4, 2, 2},
        .apply_final_norm = false,
    };
    auto cfg_post = cfg_pre;
    cfg_post.apply_final_norm = true;

    std::unordered_map<std::string, Array> map;
    build_sentinel_checkpoint("model.language_model.", cfg_pre.num_layers, cfg_post, map);
    Weights w;
    w.tensors = std::move(map);
    for (auto& [k, v] : w.tensors) {
        mx::eval(v);
    }
    mx::synchronize();

    const std::vector<uint32_t> tokens = {1, 5, 9, 13, 17, 21, 3, 7};
    const auto p = mx::arange(static_cast<int>(tokens.size()), mx::int32);
    const auto positions = mx::stack({p, p, p}, 1);
    mx::eval(positions);

    const std::vector<int> tap_last = {cfg_pre.num_layers};
    const std::vector<int> tap_multi = {0, 2, cfg_pre.num_layers};

    auto run_sync_ref = [&](const Qwen3TextConfig& cfg, const std::vector<int>& taps) {
        ScopedEnvVar off("VESPERFORGE_IMAGE_TEXT_PIPE", "0");
        auto outs = encode_qwen3_taps(w, tokens, positions, taps, cfg);
        for (auto& t : outs) {
            t = mx::contiguous(t);
            mx::eval(t);
        }
        mx::synchronize();
        return outs;
    };

    const auto ref_pre = run_sync_ref(cfg_pre, tap_last);
    const auto ref_post_multi = run_sync_ref(cfg_post, tap_multi);

    struct Case {
        const char* name;
        mx::Device device;
        const char* env_value;
        const Qwen3TextConfig* cfg;
        const std::vector<int>* taps;
        const std::vector<Array>* ref;
        uint64_t expected_steps;
        bool poison;
    };
    const Case cases[] = {
        {"gpu_pre_norm_4L", mx::Device::gpu, nullptr, &cfg_pre, &tap_last, &ref_pre, 4, true},
        {"gpu_post_norm_multi_tap_4L", mx::Device::gpu, nullptr, &cfg_post, &tap_multi, &ref_post_multi, 4, true},
        {"gpu_pre_norm_off", mx::Device::gpu, "0", &cfg_pre, &tap_last, &ref_pre, 0, false},
        {"gpu_post_norm_off", mx::Device::gpu, "0", &cfg_post, &tap_multi, &ref_post_multi, 0, false},
        {"cpu_pre_norm_default", mx::Device::cpu, nullptr, &cfg_pre, &tap_last, nullptr, 0, false},
    };

    for (const auto& c : cases) {
        ScopedDefaultDevice dev(c.device);
        ScopedEnvVar env("VESPERFORGE_IMAGE_TEXT_PIPE", c.env_value);
        if (c.poison && c.ref && !c.ref->empty()) {
            check(poison_metal_pool_qnan_bf16(c.ref->back().shape()),
                  (std::string(c.name) + "_poison_reuse").c_str());
        }
        const uint64_t before = image_text_pipe_step_count();
        auto outs = encode_qwen3_taps(w, tokens, positions, *c.taps, *c.cfg);
        for (auto& t : outs) {
            t = mx::contiguous(t);
            mx::eval(t);
        }
        mx::synchronize();
        const uint64_t delta = image_text_pipe_step_count() - before;
        check(delta == c.expected_steps, (std::string(c.name) + "_step_count").c_str());
        bool all_finite = true;
        bool all_eq = !c.ref || outs.size() == c.ref->size();
        for (size_t i = 0; i < outs.size(); ++i) {
            if (!mx::all(mx::isfinite(outs[i])).item<bool>()) {
                all_finite = false;
            }
            if (c.ref && i < c.ref->size()) {
                const auto& r = (*c.ref)[i];
                if (outs[i].shape() != r.shape() || outs[i].dtype() != r.dtype() ||
                    std::memcmp(outs[i].data<void>(), r.data<void>(), r.nbytes()) != 0) {
                    all_eq = false;
                }
            }
        }
        check(all_finite, (std::string(c.name) + "_finite").c_str());
        if (c.ref) {
            check(all_eq, (std::string(c.name) + "_0ulp_memcmp").c_str());
        }
        std::printf("Image text encoder pipeline case %s: steps=%llu\n",
                    c.name, static_cast<unsigned long long>(delta));
    }
}

} // namespace

int main() {
    test_fusion_dispatch_and_peak();
    test_image_text_pipeline_modes();
    test_prefix_and_final_norm_parity();
    test_1d_and_mrope_0_ulp();
    test_sharded_index_and_traversal_guard();
    test_multitap_and_expanded_q_0_ulp();
    test_int8_convrot_embed_and_layers_parity();
    return failures == 0 ? 0 : 1;
}
