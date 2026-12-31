// Synthetic parity suite for the shared Qwen3 image text encoder.
//
//   c++ -std=c++20 -O2 -Wall -Wextra -Werror -Inative -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" tests/native_image_text_encoder.cpp \
//     native/image_text_encoder.cpp native/image_projection.cpp -L"$MLX_ROOT/lib" \
//     -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o target/native_image_text_encoder
//   target/native_image_text_encoder

#include "image_text_encoder.hpp"
#include "image_projection.hpp"
#include "metal41_nax.hpp"
#include "pinned_fd_reader.hpp"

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
#include <limits>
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
    const uint64_t sync_hits_before = qk_norm_mrope_pack_hit_count();
    const auto [fused, fused_peak] = measure(true);
    const uint64_t sync_hits_delta = qk_norm_mrope_pack_hit_count() - sync_hits_before;
    check(sync_hits_delta == static_cast<uint64_t>(2 * cfg.num_layers),
          "qk_norm_mrope_pack_sync_hits_all_layers");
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
    const uint64_t piped_hits_before = qk_norm_mrope_pack_hit_count();
    const auto piped = run_piped();
    const uint64_t steps_delta = vf::image_text::image_text_pipe_step_count() - steps_before;
    const uint64_t piped_hits_delta = qk_norm_mrope_pack_hit_count() - piped_hits_before;
    check(piped_hits_delta == static_cast<uint64_t>(2 * cfg.num_layers),
          "qk_norm_mrope_pack_piped_hits_all_layers");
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

void test_qk_norm_mrope_pack_0_ulp_and_guards() {
    ScopedDefaultDevice gpu(mx::Device::gpu);
    auto stock_ref = [](const Array& x, const Array& nw, const Array& c, const Array& s, float eps) {
        const auto y = mx::fast::rms_norm(x, nw, eps);
        const int rows = y.shape(0);
        const int heads = y.shape(1);
        const int dim = y.shape(2);
        const int half = dim / 2;
        const auto x1 = mx::astype(mx::slice(y, {0, 0, 0}, {rows, heads, half}), mx::float32);
        const auto x2 = mx::astype(mx::slice(y, {0, 0, half}, {rows, heads, dim}), mx::float32);
        const auto r1 = mx::astype(x1 * c - x2 * s, x.dtype());
        const auto r2 = mx::astype(x2 * c + x1 * s, x.dtype());
        return mx::transpose(mx::expand_dims(mx::concatenate({r1, r2}, -1), 0), {0, 2, 1, 3});
    };
    auto memcmp_eq = [](const Array& a, const Array& b) {
        if (a.shape() != b.shape() || a.dtype() != b.dtype()) {
            return false;
        }
        auto ac = mx::contiguous(a);
        auto bc = mx::contiguous(b);
        mx::eval(ac, bc);
        mx::synchronize();
        return std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
    };

    const mx::Dtype dtypes[] = {mx::bfloat16, mx::float16, mx::float32};
    for (mx::Dtype dt : dtypes) {
        for (int dim : {16, 64, 96, 128}) {
            const int rows = 13;
            const int heads = 8;
            const int half = dim / 2;
            const auto x = mx::astype(
                mx::random::normal({rows, heads, dim}, mx::float32, 0.0f, 0.75f, mx::random::key(300 + dim)), dt);
            const auto nw = mx::astype(
                mx::abs(mx::random::normal({dim}, mx::float32, 0.0f, 0.5f, mx::random::key(400 + dim))) +
                    Array(0.25f, mx::float32),
                dt);
            const auto ang = mx::random::normal({rows, 1, half}, mx::float32, 0.0f, 1.2f, mx::random::key(500 + dim));
            const auto c = mx::cos(ang);
            const auto s = mx::sin(ang);
            mx::eval(x, nw, c, s);

            Array fused_out(0.0f);
            {
                ScopedEnvVar on("VESPERFORGE_IMAGE_TEXT_FUSED", "1");
                reset_qk_norm_mrope_pack_hit_count();
                fused_out = qk_norm_mrope_pack(x, nw, c, s, 1e-6f);
                mx::eval(fused_out);
                check(qk_norm_mrope_pack_hit_count() == 1, "qk_norm_mrope_pack_hit_plus_1");
            }
            const auto ref_out = stock_ref(x, nw, c, s, 1e-6f);
            check(memcmp_eq(fused_out, ref_out), "qk_norm_mrope_pack_0_ulp_vs_stock");

            {
                ScopedEnvVar off("VESPERFORGE_IMAGE_TEXT_FUSED", "0");
                reset_qk_norm_mrope_pack_hit_count();
                const auto off_out = qk_norm_mrope_pack(x, nw, c, s, 1e-6f);
                mx::eval(off_out);
                check(qk_norm_mrope_pack_hit_count() == 0 && memcmp_eq(off_out, ref_out),
                      "qk_norm_mrope_pack_env_off_zero_hits_and_0_ulp");
            }
        }
    }

    // Single-row single-head D=16 (8-element trig boundary) and qNaN sample parity.
    {
        ScopedEnvVar on("VESPERFORGE_IMAGE_TEXT_FUSED", "1");
        const auto x1 = synth_bf16({1, 1, 16}, 601);
        const auto nw1 = synth_norm(16, 602);
        const auto ang1 = mx::random::normal({1, 1, 8}, mx::float32, 0.0f, 1.0f, mx::random::key(603));
        const auto c1 = mx::cos(ang1);
        const auto s1 = mx::sin(ang1);
        mx::eval(x1, nw1, c1, s1);
        reset_qk_norm_mrope_pack_hit_count();
        const auto out1 = qk_norm_mrope_pack(x1, nw1, c1, s1, 1e-6f);
        const auto ref1 = stock_ref(x1, nw1, c1, s1, 1e-6f);
        check(qk_norm_mrope_pack_hit_count() == 1 && memcmp_eq(out1, ref1),
              "qk_norm_mrope_pack_1x1x16_boundary_0_ulp");

        std::vector<uint16_t> qnan_bits(static_cast<size_t>(2 * 2 * 64), 0x3f80u);
        qnan_bits[3] = 0x7fc1u;
        qnan_bits[70] = 0x7fc1u;
        const auto x_qnan = mx::view(Array(qnan_bits.data(), {2, 2, 64}, mx::uint16), mx::bfloat16);
        const auto nw_q = synth_norm(64, 604);
        const auto ang_q = mx::random::normal({2, 1, 32}, mx::float32, 0.0f, 1.0f, mx::random::key(605));
        const auto c_q = mx::cos(ang_q);
        const auto s_q = mx::sin(ang_q);
        mx::eval(x_qnan, nw_q, c_q, s_q);
        reset_qk_norm_mrope_pack_hit_count();
        const auto out_q = qk_norm_mrope_pack(x_qnan, nw_q, c_q, s_q, 1e-6f);
        const auto ref_q = stock_ref(x_qnan, nw_q, c_q, s_q, 1e-6f);
        check(qk_norm_mrope_pack_hit_count() == 1 && memcmp_eq(out_q, ref_q),
              "qk_norm_mrope_pack_qnan_0_ulp");
    }

    // Positive weight with -0.0 input and cos=1, sin=0 must preserve exact -0.0 sign bit.
    {
        const int rows = 4, heads = 4, dim = 128, half = 64;
        std::vector<uint16_t> neg0_bits(static_cast<size_t>(rows * heads * dim), 0x8000u);
        const auto x_neg0 = mx::view(Array(neg0_bits.data(), {rows, heads, dim}, mx::uint16), mx::bfloat16);
        const auto pos_w = mx::full({dim}, 1.5f, mx::bfloat16);
        const auto ones_c = mx::ones({rows, 1, half}, mx::float32);
        const auto zeros_s = mx::zeros({rows, 1, half}, mx::float32);
        mx::eval(x_neg0, pos_w, ones_c, zeros_s);

        ScopedEnvVar on("VESPERFORGE_IMAGE_TEXT_FUSED", "1");
        reset_qk_norm_mrope_pack_hit_count();
        const auto fused_n0 = qk_norm_mrope_pack(x_neg0, pos_w, ones_c, zeros_s, 1e-6f);
        const auto ref_n0 = stock_ref(x_neg0, pos_w, ones_c, zeros_s, 1e-6f);
        auto fc = mx::contiguous(mx::view(fused_n0, mx::uint16));
        mx::eval(fc);
        mx::synchronize();
        bool has_neg0 = false;
        const auto* p = fc.data<uint16_t>();
        for (size_t i = 0; i < fc.size(); ++i) {
            if (p[i] == 0x8000u) {
                has_neg0 = true;
                break;
            }
        }
        check(qk_norm_mrope_pack_hit_count() == 1 && memcmp_eq(fused_n0, ref_n0) && has_neg0,
              "qk_norm_mrope_pack_neg0_sign_and_0_ulp");
    }

    // Lazy non-contiguous views, lazy cos(transpose), negative shape, and CPU guards inside env=1.
    {
        ScopedEnvVar on("VESPERFORGE_IMAGE_TEXT_FUSED", "1");
        const int rows = 6, heads = 4, dim = 64, half = 32;
        const auto x_ctl = synth_bf16({rows, heads, dim}, 700);
        const auto x_src = synth_bf16({heads, rows, dim}, 701);
        const auto nw = synth_norm(dim, 702);
        const auto ang = mx::random::normal({rows, 1, half}, mx::float32, 0.0f, 1.0f, mx::random::key(703));
        const auto c = mx::cos(ang);
        const auto s = mx::sin(ang);
        const auto ang_t_src = mx::random::normal({half, 1, rows}, mx::float32, 0.0f, 1.0f, mx::random::key(706));
        mx::eval(x_ctl, x_src, nw, c, s, ang_t_src);
        mx::synchronize();

        // Contiguous control hits +1.
        reset_qk_norm_mrope_pack_hit_count();
        const auto ctl_out = qk_norm_mrope_pack(x_ctl, nw, c, s, 1e-6f);
        const auto ctl_ref = stock_ref(x_ctl, nw, c, s, 1e-6f);
        check(qk_norm_mrope_pack_hit_count() == 1 && memcmp_eq(ctl_out, ctl_ref),
              "qk_norm_mrope_pack_ctl_hit_plus_1");

        // Lazy non-contiguous transpose of x hits +0 and matches stock.
        const auto x_lazy_nc = mx::transpose(x_src, {1, 0, 2});
        reset_qk_norm_mrope_pack_hit_count();
        const auto nc_out = qk_norm_mrope_pack(x_lazy_nc, nw, c, s, 1e-6f);
        const auto nc_ref = stock_ref(x_lazy_nc, nw, c, s, 1e-6f);
        mx::eval(x_lazy_nc);
        check(qk_norm_mrope_pack_hit_count() == 0 && !x_lazy_nc.flags().row_contiguous &&
                  memcmp_eq(nc_out, nc_ref),
              "qk_norm_mrope_pack_lazy_nc_zero_hits_and_0_ulp");

        // Lazy cos(transpose(...)) inherits non-contiguous strides and hits +0.
        const auto c_lazy_nc = mx::cos(mx::transpose(ang_t_src, {2, 1, 0}));
        reset_qk_norm_mrope_pack_hit_count();
        const auto cnc_out = qk_norm_mrope_pack(x_ctl, nw, c_lazy_nc, s, 1e-6f);
        const auto cnc_ref = stock_ref(x_ctl, nw, c_lazy_nc, s, 1e-6f);
        mx::eval(c_lazy_nc);
        check(qk_norm_mrope_pack_hit_count() == 0 && !c_lazy_nc.flags().row_contiguous &&
                  memcmp_eq(cnc_out, cnc_ref),
              "qk_norm_mrope_pack_lazy_cos_transpose_zero_hits_and_0_ulp");

        // Real mx::compile elementwise graph: contiguous input hits +1, transposed input hits +0.
        static const auto compiled_scale_add = mx::compile([](const std::vector<Array>& in) {
            const Array scale(0.5f, in[0].dtype());
            return std::vector{in[0] + in[0] * scale};
        });
        const auto comp_ok = compiled_scale_add({x_ctl})[0];
        check(comp_ok.has_primitive() &&
                  std::string_view(comp_ok.primitive().name()).starts_with("Compiled"),
              "qk_norm_mrope_pack_compiled_ok_primitive_prefix");
        reset_qk_norm_mrope_pack_hit_count();
        const auto comp_ok_out = qk_norm_mrope_pack(comp_ok, nw, c, s, 1e-6f);
        const auto comp_ok_ref = stock_ref(comp_ok, nw, c, s, 1e-6f);
        check(qk_norm_mrope_pack_hit_count() == 1 && memcmp_eq(comp_ok_out, comp_ok_ref),
              "qk_norm_mrope_pack_compiled_contiguous_hit_plus_1");

        const auto comp_nc = compiled_scale_add({mx::transpose(x_src, {1, 0, 2})})[0];
        check(comp_nc.has_primitive() &&
                  std::string_view(comp_nc.primitive().name()).starts_with("Compiled"),
              "qk_norm_mrope_pack_compiled_nc_primitive_prefix");
        reset_qk_norm_mrope_pack_hit_count();
        const auto comp_nc_out = qk_norm_mrope_pack(comp_nc, nw, c, s, 1e-6f);
        const auto comp_nc_ref = stock_ref(comp_nc, nw, c, s, 1e-6f);
        check(qk_norm_mrope_pack_hit_count() == 0 && memcmp_eq(comp_nc_out, comp_nc_ref),
              "qk_norm_mrope_pack_compiled_transposed_zero_hits_and_0_ulp");

        // Unsupported head_dim=8 (< 16) falls back with +0 hits.
        const auto x_small = synth_bf16({rows, heads, 8}, 704);
        const auto nw_small = synth_norm(8, 705);
        const auto c_small = mx::ones({rows, 1, 4}, mx::float32);
        const auto s_small = mx::zeros({rows, 1, 4}, mx::float32);
        mx::eval(x_small, nw_small, c_small, s_small);
        reset_qk_norm_mrope_pack_hit_count();
        const auto small_out = qk_norm_mrope_pack(x_small, nw_small, c_small, s_small, 1e-6f);
        const auto small_ref = stock_ref(x_small, nw_small, c_small, s_small, 1e-6f);
        check(qk_norm_mrope_pack_hit_count() == 0 && memcmp_eq(small_out, small_ref),
              "qk_norm_mrope_pack_small_dim_zero_hits_and_0_ulp");

        // Direct CPU negative cases (BF16 and FP32) inside env=1.
        const auto x_f32 = mx::astype(x_ctl, mx::float32);
        const auto nw_f32 = mx::astype(nw, mx::float32);
        mx::eval(x_f32, nw_f32);
        mx::synchronize();
        {
            ScopedDefaultDevice cpu(mx::Device::cpu);
            reset_qk_norm_mrope_pack_hit_count();
            const auto cpu_bf16 = qk_norm_mrope_pack(x_ctl, nw, c, s, 1e-6f);
            const auto ref_bf16 = stock_ref(x_ctl, nw, c, s, 1e-6f);
            check(qk_norm_mrope_pack_hit_count() == 0 && memcmp_eq(cpu_bf16, ref_bf16),
                  "qk_norm_mrope_pack_cpu_bf16_zero_hits_and_0_ulp");

            reset_qk_norm_mrope_pack_hit_count();
            const auto cpu_f32 = qk_norm_mrope_pack(x_f32, nw_f32, c, s, 1e-6f);
            const auto ref_f32 = stock_ref(x_f32, nw_f32, c, s, 1e-6f);
            check(qk_norm_mrope_pack_hit_count() == 0 && memcmp_eq(cpu_f32, ref_f32),
                  "qk_norm_mrope_pack_cpu_f32_zero_hits_and_0_ulp");
        }
    }
}

void test_nvfp4_awq_and_int8_tensorwise_embed_safetensors() {
    const Qwen3TextConfig cfg{
        .num_layers = 2,
        .hidden_size = 64,
        .num_heads = 2,
        .num_kv_heads = 1,
        .head_dim = 32,
        .rms_eps = 1e-6f,
        .rope_theta = 1000000.0f,
        .mrope_section = {6, 5, 5},
        .apply_final_norm = true,
    };
    const int vocab = 24;
    const int d = cfg.hidden_size;
    const int ffn = 128;
    const std::string root = "model.";

    auto make_cq = [](std::string_view json) {
        std::vector<uint8_t> bytes(json.size());
        std::memcpy(bytes.data(), json.data(), json.size());
        return Array(bytes.data(), {static_cast<int>(bytes.size())}, mx::uint8);
    };
    auto to_blocked = [](const std::vector<uint8_t>& logical, int n, int k_blocks) {
        const int n_pad = ((n + 127) / 128) * 128;
        const int k_pad = ((k_blocks + 3) / 4) * 4;
        std::vector<uint8_t> blocked(static_cast<size_t>(n_pad) * static_cast<size_t>(k_pad), 0u);
        const int n_col_blocks = k_pad / 4;
        for (int r = 0; r < n; ++r) {
            const int rb = r / 128;
            const int in_rb = r % 128;
            const int d3 = in_rb / 32;
            const int d2 = in_rb % 32;
            for (int c = 0; c < k_blocks; ++c) {
                const int cb = c / 4;
                const int d4 = c % 4;
                const size_t dst = ((((static_cast<size_t>(rb) * static_cast<size_t>(n_col_blocks) +
                                       static_cast<size_t>(cb)) * 32u + static_cast<size_t>(d2)) * 4u +
                                     static_cast<size_t>(d3)) * 4u + static_cast<size_t>(d4));
                blocked[dst] = logical[static_cast<size_t>(r) * static_cast<size_t>(k_blocks) + static_cast<size_t>(c)];
            }
        }
        return blocked;
    };

    uint32_t seed = 9100;
    std::unordered_map<std::string, Array> tensors;
    Weights ref_w;

    auto add_nvfp4_layer = [&](const std::string& prefix, int n, int k, bool with_pqs) {
        const Array wf_arr = mx::random::normal({n, k}, mx::float32, 0.0f, 0.08f, mx::random::key(seed++));
        mx::eval(wf_arr);
        std::vector<float> wf(static_cast<size_t>(n) * static_cast<size_t>(k));
        std::memcpy(wf.data(), wf_arr.data<float>(), wf.size() * sizeof(float));
        const int k_blocks = k / 16;
        const int n_pad = ((n + 127) / 128) * 128;
        const int k_pad = ((k_blocks + 3) / 4) * 4;
        const float s2 = 0.002f;
        std::vector<uint8_t> packed(static_cast<size_t>(n) * static_cast<size_t>(k / 2), 0u);
        std::vector<uint8_t> logical_s(static_cast<size_t>(n) * static_cast<size_t>(k_blocks), 0u);
        std::vector<float> deq(static_cast<size_t>(n) * static_cast<size_t>(k), 0.0f);
        for (int r = 0; r < n; ++r) {
            for (int kb = 0; kb < k_blocks; ++kb) {
                float amax = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    amax = std::fmax(amax, std::fabs(wf[static_cast<size_t>(r) * static_cast<size_t>(k) + static_cast<size_t>(kb * 16 + j)]));
                }
                uint8_t sb = 1u;
                float s_f32 = 0.0f;
                if (amax > 0.0f) {
                    const float target = std::fmin(amax / (6.0f * s2), 448.0f);
                    sb = vf::metal41::encode_fp8_e4m3fn(target);
                    if (sb == 0u) sb = 1u;
                    if (sb > 0x7Eu) sb = 0x7Eu;
                    s_f32 = vf::metal41::decode_fp8_e4m3fn(sb);
                }
                logical_s[static_cast<size_t>(r) * static_cast<size_t>(k_blocks) + static_cast<size_t>(kb)] = sb;
                const float inv = (s_f32 > 0.0f) ? (1.0f / (s_f32 * s2)) : 0.0f;
                for (int j = 0; j < 16; j += 2) {
                    const size_t i0 = static_cast<size_t>(r) * static_cast<size_t>(k) + static_cast<size_t>(kb * 16 + j);
                    const uint8_t n0 = (s_f32 > 0.0f) ? vf::metal41::encode_fp4_e2m1fn(wf[i0] * inv) : 0u;
                    const uint8_t n1 = (s_f32 > 0.0f) ? vf::metal41::encode_fp4_e2m1fn(wf[i0 + 1] * inv) : 0u;
                    packed[static_cast<size_t>(r) * static_cast<size_t>(k / 2) + static_cast<size_t>(kb * 8 + j / 2)] =
                        static_cast<uint8_t>(((n0 & 0x0Fu) << 4) | (n1 & 0x0Fu));
                    deq[i0] = vf::metal41::decode_fp4_e2m1fn(n0) * s_f32 * s2;
                    deq[i0 + 1] = vf::metal41::decode_fp4_e2m1fn(n1) * s_f32 * s2;
                }
            }
        }
        const auto blocked = to_blocked(logical_s, n, k_blocks);
        tensors.emplace(prefix + ".weight", Array(packed.data(), {n, k / 2}, mx::uint8));
        tensors.emplace(prefix + ".weight_scale", Array(blocked.data(), {n_pad, k_pad}, mx::uint8));
        tensors.emplace(prefix + ".weight_scale_2", Array(s2, mx::float32));
        tensors.emplace(prefix + ".comfy_quant", make_cq(R"({"format": "nvfp4", "group_size": 16})"));
        Array w_deq(deq.data(), {n, k}, mx::float32);
        if (with_pqs) {
            const Array pqs = mx::astype(
                0.5f + mx::abs(mx::random::normal({k}, mx::float32, 0.0f, 0.4f, mx::random::key(seed++))),
                mx::bfloat16);
            tensors.emplace(prefix + ".pre_quant_scale", pqs);
            ref_w.tensors.emplace(prefix + ".weight", w_deq * mx::astype(pqs, mx::float32));
        } else {
            ref_w.tensors.emplace(prefix + ".weight", w_deq);
        }
    };

    // Plain int8_tensorwise embed_tokens (no convrot).
    const Array emb_i8 = mx::astype(
        mx::random::randint(-127, 128, {vocab, d}, mx::int32, mx::random::key(seed++)), mx::int8);
    const Array emb_sc = 0.01f + mx::abs(mx::random::normal({vocab}, mx::float32, 0.0f, 0.01f, mx::random::key(seed++)));
    tensors.emplace(root + "embed_tokens.weight", emb_i8);
    tensors.emplace(root + "embed_tokens.weight_scale", emb_sc);
    tensors.emplace(root + "embed_tokens.comfy_quant", make_cq(R"({"format": "int8_tensorwise"})"));
    ref_w.tensors.emplace(root + "embed_tokens.weight",
                          mx::astype(emb_i8, mx::float32) * mx::expand_dims(emb_sc, -1));

    // Use float32 layernorms so activation dtype is float32 for tight <1e-3 parity check.
    auto synth_norm_f32 = [&](int dim) {
        return 1.0f + mx::random::normal({dim}, mx::float32, 0.0f, 0.05f, mx::random::key(seed++));
    };
    const Array final_norm = synth_norm_f32(d);
    tensors.emplace(root + "norm.weight", final_norm);
    ref_w.tensors.emplace(root + "norm.weight", final_norm);

    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string l = root + "layers." + std::to_string(i);
        const Array ln1 = synth_norm_f32(d);
        const Array ln2 = synth_norm_f32(d);
        const Array qn = synth_norm_f32(cfg.head_dim);
        const Array kn = synth_norm_f32(cfg.head_dim);
        tensors.emplace(l + ".input_layernorm.weight", ln1);
        tensors.emplace(l + ".post_attention_layernorm.weight", ln2);
        tensors.emplace(l + ".self_attn.q_norm.weight", qn);
        tensors.emplace(l + ".self_attn.k_norm.weight", kn);
        ref_w.tensors.emplace(l + ".input_layernorm.weight", ln1);
        ref_w.tensors.emplace(l + ".post_attention_layernorm.weight", ln2);
        ref_w.tensors.emplace(l + ".self_attn.q_norm.weight", qn);
        ref_w.tensors.emplace(l + ".self_attn.k_norm.weight", kn);

        add_nvfp4_layer(l + ".self_attn.q_proj", cfg.num_heads * cfg.head_dim, d, false);
        add_nvfp4_layer(l + ".self_attn.k_proj", cfg.num_kv_heads * cfg.head_dim, d, false);
        add_nvfp4_layer(l + ".self_attn.v_proj", cfg.num_kv_heads * cfg.head_dim, d, false);
        add_nvfp4_layer(l + ".self_attn.o_proj", d, cfg.num_heads * cfg.head_dim, true);
        add_nvfp4_layer(l + ".mlp.gate_proj", ffn, d, false);
        add_nvfp4_layer(l + ".mlp.up_proj", ffn, d, false);
        add_nvfp4_layer(l + ".mlp.down_proj", d, ffn, true);
    }

    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / ("vf_qwen3_nvfp4_awq_" + std::to_string(getpid()));
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);
    const std::filesystem::path sf_path = tmp_dir / "model.safetensors";
    mx::save_safetensors(sf_path.string(), tensors, {});

    const Weights loaded = load_qwen3_weights(sf_path, cfg.num_layers, true);
    const std::vector<uint32_t> tokens{1u, 7u, 13u, 4u, 20u};
    const int rows = static_cast<int>(tokens.size());
    const Array p = mx::arange(rows, mx::int32);
    const Array pos = mx::stack({p, p, p}, 1);
    const std::vector<int> tap_ids{0, 1, 2};
    const auto got_taps = encode_qwen3_taps(loaded, tokens, pos, tap_ids, cfg);
    const auto ref_taps = encode_qwen3_taps(ref_w, tokens, pos, tap_ids, cfg);
    for (size_t i = 0; i < tap_ids.size(); ++i) {
        mx::eval(got_taps[i], ref_taps[i]);
    }
    const float emb_diff = mx::max(mx::abs(got_taps[0] - ref_taps[0])).item<float>();
    const float l1_diff = mx::max(mx::abs(got_taps[1] - ref_taps[1])).item<float>();
    const float l2_diff = mx::max(mx::abs(got_taps[2] - ref_taps[2])).item<float>();

    std::vector<Array> got_ref_taps;
    {
        const char* prev = std::getenv("VESPERFORGE_FP4_REF");
        std::optional<std::string> saved = prev ? std::optional<std::string>(prev) : std::nullopt;
        setenv("VESPERFORGE_FP4_REF", "1", 1);
        got_ref_taps = encode_qwen3_taps(loaded, tokens, pos, tap_ids, cfg);
        for (auto& t : got_ref_taps) {
            mx::eval(t);
        }
        if (saved.has_value()) {
            setenv("VESPERFORGE_FP4_REF", saved->c_str(), 1);
        } else {
            unsetenv("VESPERFORGE_FP4_REF");
        }
    }
    const float ref_emb_diff = mx::max(mx::abs(got_ref_taps[0] - ref_taps[0])).item<float>();
    const float ref_l1_diff = mx::max(mx::abs(got_ref_taps[1] - ref_taps[1])).item<float>();
    const float ref_l2_diff = mx::max(mx::abs(got_ref_taps[2] - ref_taps[2])).item<float>();
    if (!(emb_diff == 0.0f && l1_diff < 5e-3f && l2_diff < 5e-3f &&
          ref_emb_diff == 0.0f && ref_l1_diff < 1e-3f && ref_l2_diff < 1e-3f)) {
        std::printf("  [qwen3 nvfp4 awq] gpu=(%g,%g,%g) ref=(%g,%g,%g)\n",
                    emb_diff, l1_diff, l2_diff, ref_emb_diff, ref_l1_diff, ref_l2_diff);
    }
    check(emb_diff == 0.0f && l1_diff < 5e-3f && l2_diff < 5e-3f &&
              ref_emb_diff == 0.0f && ref_l1_diff < 1e-3f && ref_l2_diff < 1e-3f,
          "qwen3_2l_nvfp4_awq_pqs_and_int8_tensorwise_embed_safetensors_parity");

    // Fail-closed checks via load_qwen3_weights: bad pre_quant_scale (shape/NaN/Inf)
    // and plain int8_tensorwise on a non-embedding linear layer.
    auto load_rejects = [&](const std::string& fname, std::unordered_map<std::string, Array> bad_tensors) {
        const auto bad_path = tmp_dir / fname;
        mx::save_safetensors(bad_path.string(), bad_tensors, {});
        try {
            (void)load_qwen3_weights(bad_path, cfg.num_layers, true);
            return false;
        } catch (const std::runtime_error&) {
            return true;
        }
    };
    {
        auto bad_shape = tensors;
        bad_shape.insert_or_assign(root + "layers.0.self_attn.o_proj.pre_quant_scale",
                                   mx::ones({d - 1}, mx::float32));
        auto bad_nan = tensors;
        std::vector<float> nan_v(static_cast<size_t>(ffn), 1.0f);
        nan_v[0] = std::numeric_limits<float>::quiet_NaN();
        bad_nan.insert_or_assign(root + "layers.0.mlp.down_proj.pre_quant_scale",
                                 Array(nan_v.data(), {ffn}, mx::float32));
        auto bad_inf = tensors;
        std::vector<float> inf_v(static_cast<size_t>(ffn), 1.0f);
        inf_v[1] = std::numeric_limits<float>::infinity();
        bad_inf.insert_or_assign(root + "layers.0.mlp.down_proj.pre_quant_scale",
                                 Array(inf_v.data(), {ffn}, mx::float32));
        auto bad_plain_linear = tensors;
        bad_plain_linear.erase(root + "layers.0.self_attn.q_proj.weight_scale_2");
        bad_plain_linear.insert_or_assign(root + "layers.0.self_attn.q_proj.weight",
                                          mx::zeros({d, d}, mx::int8));
        bad_plain_linear.insert_or_assign(root + "layers.0.self_attn.q_proj.weight_scale",
                                          mx::ones({d}, mx::float32));
        bad_plain_linear.insert_or_assign(root + "layers.0.self_attn.q_proj.comfy_quant",
                                          make_cq(R"({"format": "int8_tensorwise"})"));
        auto bad_trunc_cq = tensors;
        bad_trunc_cq.insert_or_assign(root + "embed_tokens.comfy_quant",
                                      make_cq(R"json({"format":"int8_tensorwise")json"));
        check(load_rejects("bad_pqs_shape.safetensors", std::move(bad_shape)) &&
                  load_rejects("bad_pqs_nan.safetensors", std::move(bad_nan)) &&
                  load_rejects("bad_pqs_inf.safetensors", std::move(bad_inf)) &&
                  load_rejects("bad_plain_linear.safetensors", std::move(bad_plain_linear)) &&
                  load_rejects("bad_trunc_cq.safetensors", std::move(bad_trunc_cq)),
              "qwen3_load_rejects_bad_pqs_trunc_cq_and_non_embed_plain_int8_tensorwise");

        // Plain int8_tensorwise embed_tokens with [V, 1] weight_scale and BF16 layernorm activation.
        auto bf16_tensors = tensors;
        bf16_tensors.insert_or_assign(root + "embed_tokens.weight_scale", mx::reshape(emb_sc, {vocab, 1}));
        bf16_tensors.insert_or_assign(root + "layers.0.input_layernorm.weight",
                                      mx::astype(tensors.at(root + "layers.0.input_layernorm.weight"), mx::bfloat16));
        const auto bf16_path = tmp_dir / "bf16_col_scale.safetensors";
        mx::save_safetensors(bf16_path.string(), bf16_tensors, {});
        const Weights loaded_bf16 = load_qwen3_weights(bf16_path, cfg.num_layers, true);
        const std::vector<int> tap0{0};
        const Array emb_bf16 = encode_qwen3_taps(loaded_bf16, tokens, pos, tap0, cfg).front();
        const Array emb_bf16_ref = mx::astype(ref_taps[0], mx::bfloat16);
        mx::eval(emb_bf16, emb_bf16_ref);
        check(emb_bf16.dtype() == mx::bfloat16 &&
                  mx::array_equal(mx::view(emb_bf16, mx::uint16), mx::view(emb_bf16_ref, mx::uint16)).item<bool>(),
              "qwen3_plain_int8_embed_col_scale_bf16_0_ulp");
    }

    std::filesystem::remove_all(tmp_dir);
}

void test_streaming_0_ulp_and_budget_table() {
    auto memcmp_eq = [](const Array& a, const Array& b) {
        auto ac = mx::contiguous(a);
        auto bc = mx::contiguous(b);
        mx::eval(ac, bc);
        mx::synchronize();
        return ac.shape() == bc.shape() && ac.dtype() == bc.dtype() &&
               ac.nbytes() == bc.nbytes() &&
               std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
    };

    // 1. Table-driven budget threshold checks across 16G / 32G / 64G device tiers.
    {
        ScopedEnvVar clear_override("VESPERFORGE_IMAGE_TEXT_STREAM", nullptr);
        constexpr size_t kGiB = 1024ULL * 1024ULL * 1024ULL;
        struct BudgetCase {
            const char* name;
            size_t kept_bytes;
            size_t ws_bytes;
            uint64_t host_bytes;
            size_t resident_bytes;
            bool expected;
        };
        const BudgetCase cases[] = {
            {"16g_small_resident", 5ULL * kGiB, 10922ULL << 20, 16ULL * kGiB, 0, false},
            {"16g_nvfp4_stream", 13ULL * kGiB, 10922ULL << 20, 16ULL * kGiB, 0, true},
            {"32g_nvfp4_resident", 14ULL * kGiB, 21845ULL << 20, 32ULL * kGiB, 0, false},
            {"32g_i8_stream", 20ULL * kGiB, 21845ULL << 20, 32ULL * kGiB, 0, true},
            {"64g_i8_resident", 21ULL * kGiB, 48ULL * kGiB, 64ULL * kGiB, 0, false},
            {"64g_bf16_stream", 49ULL * kGiB, 48ULL * kGiB, 64ULL * kGiB, 0, true},
            {"64g_with_resident_stream", 20ULL * kGiB, 48ULL * kGiB, 64ULL * kGiB, 25ULL * kGiB, true},
        };
        for (const auto& c : cases) {
            const bool got = should_stream_qwen3_text_encoder(
                c.kept_bytes, c.ws_bytes, c.host_bytes, c.resident_bytes);
            check(got == c.expected, c.name);
        }
    }
    {
        ScopedEnvVar force_on("VESPERFORGE_IMAGE_TEXT_STREAM", "1");
        check(should_stream_qwen3_text_encoder(1024, 64ULL << 30, 128ULL << 30, 0),
              "stream_env_force_1");
    }
    {
        ScopedEnvVar force_off("VESPERFORGE_IMAGE_TEXT_STREAM", "0");
        check(!should_stream_qwen3_text_encoder(64ULL << 30, 8ULL << 30, 16ULL << 30, 0),
              "stream_env_force_0");
    }

    const auto tmp_dir = std::filesystem::temp_directory_path() /
        ("vf_qwen3_stream_0ulp_" + std::to_string(getpid()));
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);
    struct CleanupDir {
        std::filesystem::path p;
        ~CleanupDir() {
            std::error_code ec;
            std::filesystem::remove_all(p, ec);
        }
    } cleanup{tmp_dir};

    auto save_2shard_dir = [&](const std::filesystem::path& dir,
                               const std::unordered_map<std::string, Array>& tensors) {
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        std::unordered_map<std::string, Array> s1;
        std::unordered_map<std::string, Array> s2;
        std::ostringstream idx;
        idx << "{\"metadata\":{},\"weight_map\":{";
        bool first = true;
        for (const auto& [k, v] : tensors) {
            const bool in_s2 = (k.find("layers.2.") != std::string::npos ||
                                k.find("layers.3.") != std::string::npos ||
                                k.ends_with("norm.weight"));
            if (in_s2) {
                s2.emplace(k, v);
            } else {
                s1.emplace(k, v);
            }
            if (!first) idx << ",";
            first = false;
            idx << "\"" << k << "\":\"" << (in_s2 ? "model-00002-of-00002.safetensors"
                                                  : "model-00001-of-00002.safetensors")
                << "\"";
        }
        idx << "}}";
        mx::save_safetensors((dir / "model-00001-of-00002.safetensors").string(), s1, {});
        mx::save_safetensors((dir / "model-00002-of-00002.safetensors").string(), s2, {});
        std::ofstream out(dir / "model.safetensors.index.json");
        out << idx.str();
    };

    const std::vector<uint32_t> tokens{1u, 7u, 13u, 4u, 20u};
    const int rows = static_cast<int>(tokens.size());
    const Array p = mx::arange(rows, mx::int32);
    const Array pos = mx::stack({p, p, p}, 1);
    const std::vector<int> tap_ids{0, 2, 4};

    auto verify_stream_vs_resident = [&](const char* tag,
                                         const std::filesystem::path& single_path,
                                         const std::filesystem::path& shard_dir,
                                         const Qwen3TextConfig& cfg) {
        for (const auto& [layout, path] : std::vector<std::pair<const char*, std::filesystem::path>>{
                 {"single", single_path}, {"2shard", shard_dir}}) {
            reset_image_text_stream_run_count();
            std::vector<Array> res_taps;
            {
                ScopedEnvVar off("VESPERFORGE_IMAGE_TEXT_STREAM", "0");
                res_taps = encode_qwen3_taps_from_path(path, tokens, pos, tap_ids, cfg);
            }
            const uint64_t count_after_res = image_text_stream_run_count();
            std::vector<Array> str_taps;
            {
                ScopedEnvVar on("VESPERFORGE_IMAGE_TEXT_STREAM", "1");
                str_taps = encode_qwen3_taps_from_path(path, tokens, pos, tap_ids, cfg);
            }
            const uint64_t count_after_str = image_text_stream_run_count();
            bool all_eq = (res_taps.size() == str_taps.size());
            for (size_t i = 0; all_eq && i < res_taps.size(); ++i) {
                if (!memcmp_eq(res_taps[i], str_taps[i])) {
                    all_eq = false;
                }
            }
            const std::string label = std::string("stream_0_ulp_") + tag + "_" + layout;
            check(all_eq && count_after_res == 0 && count_after_str == 1, label.c_str());
        }
    };

    // 2. 4-layer BF16 (both apply_final_norm=true and false).
    {
        const Qwen3TextConfig cfg{
            .num_layers = 4,
            .hidden_size = 64,
            .num_heads = 4,
            .num_kv_heads = 2,
            .head_dim = 16,
            .ffn_size = 128,
            .rms_eps = 1e-6f,
            .rope_theta = 1000000.0f,
            .mrope_section = {4, 2, 2},
            .apply_final_norm = true,
        };
        std::unordered_map<std::string, Array> bf16_map;
        build_sentinel_checkpoint("model.", 4, cfg, bf16_map);
        const auto single_path = tmp_dir / "bf16_4l.safetensors";
        const auto shard_dir = tmp_dir / "bf16_4l_shards";
        mx::save_safetensors(single_path.string(), bf16_map, {});
        save_2shard_dir(shard_dir, bf16_map);
        verify_stream_vs_resident("bf16_4l_norm", single_path, shard_dir, cfg);
        auto cfg_no_norm = cfg;
        cfg_no_norm.apply_final_norm = false;
        verify_stream_vs_resident("bf16_4l_nonorm", single_path, shard_dir, cfg_no_norm);
    }

    // 3. 4-layer int8_convrot (embed + all layers).
    {
        const Qwen3TextConfig cfg{
            .num_layers = 4,
            .hidden_size = 256,
            .num_heads = 4,
            .num_kv_heads = 2,
            .head_dim = 64,
            .ffn_size = 512,
            .rms_eps = 1e-6f,
            .rope_theta = 1000000.0f,
            .mrope_section = {12, 10, 10},
            .apply_final_norm = false,
        };
        std::unordered_map<std::string, Array> i8_map;
        uint32_t seed = 7700;
        const std::string root = "model.language_model.";
        add_int8_convrot(i8_map, root + "embed_tokens", 24, cfg.hidden_size, seed);
        for (int i = 0; i < cfg.num_layers; ++i) {
            const std::string l = root + "layers." + std::to_string(i);
            i8_map.emplace(l + ".input_layernorm.weight", synth_norm(cfg.hidden_size, seed++));
            add_int8_convrot(i8_map, l + ".self_attn.q_proj", cfg.num_heads * cfg.head_dim, cfg.hidden_size, seed);
            add_int8_convrot(i8_map, l + ".self_attn.k_proj", cfg.num_kv_heads * cfg.head_dim, cfg.hidden_size, seed);
            add_int8_convrot(i8_map, l + ".self_attn.v_proj", cfg.num_kv_heads * cfg.head_dim, cfg.hidden_size, seed);
            add_int8_convrot(i8_map, l + ".self_attn.o_proj", cfg.hidden_size, cfg.num_heads * cfg.head_dim, seed);
            i8_map.emplace(l + ".self_attn.q_norm.weight", synth_norm(cfg.head_dim, seed++));
            i8_map.emplace(l + ".self_attn.k_norm.weight", synth_norm(cfg.head_dim, seed++));
            i8_map.emplace(l + ".post_attention_layernorm.weight", synth_norm(cfg.hidden_size, seed++));
            add_int8_convrot(i8_map, l + ".mlp.gate_proj", cfg.ffn_size, cfg.hidden_size, seed);
            add_int8_convrot(i8_map, l + ".mlp.up_proj", cfg.ffn_size, cfg.hidden_size, seed);
            add_int8_convrot(i8_map, l + ".mlp.down_proj", cfg.hidden_size, cfg.ffn_size, seed);
        }
        const auto single_path = tmp_dir / "i8_4l.safetensors";
        const auto shard_dir = tmp_dir / "i8_4l_shards";
        mx::save_safetensors(single_path.string(), i8_map, {});
        save_2shard_dir(shard_dir, i8_map);
        verify_stream_vs_resident("int8_convrot_4l", single_path, shard_dir, cfg);
    }

    // 4. 4-layer nvfp4_awq (with pre_quant_scale + int8_tensorwise embed).
    {
        const Qwen3TextConfig cfg{
            .num_layers = 4,
            .hidden_size = 64,
            .num_heads = 2,
            .num_kv_heads = 1,
            .head_dim = 32,
            .ffn_size = 128,
            .rms_eps = 1e-6f,
            .rope_theta = 1000000.0f,
            .mrope_section = {6, 5, 5},
            .apply_final_norm = true,
        };
        const int d = cfg.hidden_size;
        const int ffn = cfg.ffn_size;
        const std::string root = "model.";
        auto make_cq = [](std::string_view json) {
            std::vector<uint8_t> bytes(json.size());
            std::memcpy(bytes.data(), json.data(), json.size());
            return Array(bytes.data(), {static_cast<int>(bytes.size())}, mx::uint8);
        };
        auto to_blocked = [](const std::vector<uint8_t>& logical, int n, int k_blocks) {
            const int n_pad = ((n + 127) / 128) * 128;
            const int k_pad = ((k_blocks + 3) / 4) * 4;
            std::vector<uint8_t> blocked(static_cast<size_t>(n_pad) * static_cast<size_t>(k_pad), 0u);
            const int n_col_blocks = k_pad / 4;
            for (int r = 0; r < n; ++r) {
                const int rb = r / 128;
                const int in_rb = r % 128;
                const int d3 = in_rb / 32;
                const int d2 = in_rb % 32;
                for (int c = 0; c < k_blocks; ++c) {
                    const int cb = c / 4;
                    const int d4 = c % 4;
                    const size_t dst = ((((static_cast<size_t>(rb) * static_cast<size_t>(n_col_blocks) +
                                           static_cast<size_t>(cb)) * 32u + static_cast<size_t>(d2)) * 4u +
                                         static_cast<size_t>(d3)) * 4u + static_cast<size_t>(d4));
                    blocked[dst] = logical[static_cast<size_t>(r) * static_cast<size_t>(k_blocks) + static_cast<size_t>(c)];
                }
            }
            return blocked;
        };
        uint32_t seed = 8800;
        std::unordered_map<std::string, Array> fp4_map;
        auto add_nvfp4 = [&](const std::string& prefix, int n, int k, bool with_pqs) {
            const Array wf_arr = mx::random::normal({n, k}, mx::float32, 0.0f, 0.08f, mx::random::key(seed++));
            mx::eval(wf_arr);
            std::vector<float> wf(static_cast<size_t>(n) * static_cast<size_t>(k));
            std::memcpy(wf.data(), wf_arr.data<float>(), wf.size() * sizeof(float));
            const int k_blocks = k / 16;
            const int n_pad = ((n + 127) / 128) * 128;
            const int k_pad = ((k_blocks + 3) / 4) * 4;
            const float s2 = 0.002f;
            std::vector<uint8_t> packed(static_cast<size_t>(n) * static_cast<size_t>(k / 2), 0u);
            std::vector<uint8_t> logical_s(static_cast<size_t>(n) * static_cast<size_t>(k_blocks), 0u);
            for (int r = 0; r < n; ++r) {
                for (int kb = 0; kb < k_blocks; ++kb) {
                    float amax = 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        amax = std::fmax(amax, std::fabs(wf[static_cast<size_t>(r) * static_cast<size_t>(k) + static_cast<size_t>(kb * 16 + j)]));
                    }
                    uint8_t sb = 1u;
                    float s_f32 = 0.0f;
                    if (amax > 0.0f) {
                        sb = vf::metal41::encode_fp8_e4m3fn(std::fmin(amax / (6.0f * s2), 448.0f));
                        if (sb == 0u) sb = 1u;
                        if (sb > 0x7Eu) sb = 0x7Eu;
                        s_f32 = vf::metal41::decode_fp8_e4m3fn(sb);
                    }
                    logical_s[static_cast<size_t>(r) * static_cast<size_t>(k_blocks) + static_cast<size_t>(kb)] = sb;
                    const float inv = (s_f32 > 0.0f) ? (1.0f / (s_f32 * s2)) : 0.0f;
                    for (int j = 0; j < 16; j += 2) {
                        const size_t i0 = static_cast<size_t>(r) * static_cast<size_t>(k) + static_cast<size_t>(kb * 16 + j);
                        const uint8_t n0 = (s_f32 > 0.0f) ? vf::metal41::encode_fp4_e2m1fn(wf[i0] * inv) : 0u;
                        const uint8_t n1 = (s_f32 > 0.0f) ? vf::metal41::encode_fp4_e2m1fn(wf[i0 + 1] * inv) : 0u;
                        packed[static_cast<size_t>(r) * static_cast<size_t>(k / 2) + static_cast<size_t>(kb * 8 + j / 2)] =
                            static_cast<uint8_t>(((n0 & 0x0Fu) << 4) | (n1 & 0x0Fu));
                    }
                }
            }
            const auto blocked = to_blocked(logical_s, n, k_blocks);
            fp4_map.emplace(prefix + ".weight", Array(packed.data(), {n, k / 2}, mx::uint8));
            fp4_map.emplace(prefix + ".weight_scale", Array(blocked.data(), {n_pad, k_pad}, mx::uint8));
            fp4_map.emplace(prefix + ".weight_scale_2", Array(s2, mx::float32));
            fp4_map.emplace(prefix + ".comfy_quant", make_cq(R"({"format": "nvfp4", "group_size": 16})"));
            if (with_pqs) {
                fp4_map.emplace(prefix + ".pre_quant_scale",
                                mx::astype(0.5f + mx::abs(mx::random::normal({k}, mx::float32, 0.0f, 0.4f, mx::random::key(seed++))), mx::bfloat16));
            }
        };
        fp4_map.emplace(root + "embed_tokens.weight",
                        mx::astype(mx::random::randint(-127, 128, {24, d}, mx::int32, mx::random::key(seed++)), mx::int8));
        fp4_map.emplace(root + "embed_tokens.weight_scale",
                        0.01f + mx::abs(mx::random::normal({24}, mx::float32, 0.0f, 0.01f, mx::random::key(seed++))));
        fp4_map.emplace(root + "embed_tokens.comfy_quant", make_cq(R"({"format": "int8_tensorwise"})"));
        fp4_map.emplace(root + "norm.weight", synth_norm(d, seed++, 1.2f));
        for (int i = 0; i < cfg.num_layers; ++i) {
            const std::string l = root + "layers." + std::to_string(i);
            fp4_map.emplace(l + ".input_layernorm.weight", synth_norm(d, seed++));
            fp4_map.emplace(l + ".post_attention_layernorm.weight", synth_norm(d, seed++));
            fp4_map.emplace(l + ".self_attn.q_norm.weight", synth_norm(cfg.head_dim, seed++));
            fp4_map.emplace(l + ".self_attn.k_norm.weight", synth_norm(cfg.head_dim, seed++));
            add_nvfp4(l + ".self_attn.q_proj", cfg.num_heads * cfg.head_dim, d, false);
            add_nvfp4(l + ".self_attn.k_proj", cfg.num_kv_heads * cfg.head_dim, d, false);
            add_nvfp4(l + ".self_attn.v_proj", cfg.num_kv_heads * cfg.head_dim, d, false);
            add_nvfp4(l + ".self_attn.o_proj", d, cfg.num_heads * cfg.head_dim, true);
            add_nvfp4(l + ".mlp.gate_proj", ffn, d, false);
            add_nvfp4(l + ".mlp.up_proj", ffn, d, false);
            add_nvfp4(l + ".mlp.down_proj", d, ffn, true);
        }
        const auto single_path = tmp_dir / "nvfp4_4l.safetensors";
        const auto shard_dir = tmp_dir / "nvfp4_4l_shards";
        mx::save_safetensors(single_path.string(), fp4_map, {});
        save_2shard_dir(shard_dir, fp4_map);
        verify_stream_vs_resident("nvfp4_awq_4l", single_path, shard_dir, cfg);
    }

    // 5. Reject malformed embed_tokens and final_norm identically on STREAM=0 and STREAM=1.
    {
        const Qwen3TextConfig cfg{
            .num_layers = 2,
            .hidden_size = 64,
            .num_heads = 4,
            .num_kv_heads = 2,
            .head_dim = 16,
            .ffn_size = 128,
            .rms_eps = 1e-6f,
            .rope_theta = 1000000.0f,
            .mrope_section = {4, 2, 2},
            .apply_final_norm = true,
        };
        std::unordered_map<std::string, Array> base_map;
        build_sentinel_checkpoint("model.", 2, cfg, base_map);

        auto rejects_both_modes = [&](const std::string& fname,
                                      std::unordered_map<std::string, Array> bad_map) {
            const auto bad_path = tmp_dir / fname;
            mx::save_safetensors(bad_path.string(), bad_map, {});
            bool rej0 = false;
            bool rej1 = false;
            {
                ScopedEnvVar off("VESPERFORGE_IMAGE_TEXT_STREAM", "0");
                try {
                    (void)encode_qwen3_text_from_path(bad_path, tokens, cfg);
                } catch (const std::runtime_error&) {
                    rej0 = true;
                }
            }
            {
                ScopedEnvVar on("VESPERFORGE_IMAGE_TEXT_STREAM", "1");
                try {
                    (void)encode_qwen3_text_from_path(bad_path, tokens, cfg);
                } catch (const std::runtime_error&) {
                    rej1 = true;
                }
            }
            return rej0 && rej1;
        };

        auto bad_norm_i8 = base_map;
        bad_norm_i8.insert_or_assign("model.norm.weight", mx::zeros({cfg.hidden_size}, mx::int8));
        check(rejects_both_modes("bad_norm_i8.safetensors", std::move(bad_norm_i8)),
              "stream_and_resident_reject_i8_final_norm");

        auto bad_embed_u8 = base_map;
        bad_embed_u8.insert_or_assign("model.embed_tokens.weight", mx::zeros({24, cfg.hidden_size}, mx::uint8));
        check(rejects_both_modes("bad_embed_u8.safetensors", std::move(bad_embed_u8)),
              "stream_and_resident_reject_unscaled_u8_embed");
    }
}

void test_batch_cfg_streaming_and_nocache() {
    const auto tmp_dir = std::filesystem::temp_directory_path() /
        ("vf_test_image_text_batch_" + std::to_string(static_cast<long>(getpid())));
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);
    struct CleanupDir {
        std::filesystem::path dir;
        ~CleanupDir() { std::filesystem::remove_all(dir); }
    } cleanup{tmp_dir};

    auto bitwise_equal = [](const Array& a, const Array& b) {
        if (a.shape() != b.shape() || a.dtype() != b.dtype()) {
            return false;
        }
        auto ac = mx::contiguous(a);
        auto bc = mx::contiguous(b);
        mx::eval(ac, bc);
        return std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
    };

    // 1. CFG dual-prompt variable-length (len=7 & len=4), multi-tap {0, 1, 2}, STREAM=0/1.
    // Also covers apply_final_norm=false and apply_final_norm=true with positions=nullopt.
    {
        const Qwen3TextConfig base_cfg{
            .num_layers = 2,
            .hidden_size = 64,
            .num_heads = 4,
            .num_kv_heads = 2,
            .head_dim = 16,
            .ffn_size = 128,
            .rms_eps = 1e-6f,
            .rope_theta = 1000000.0f,
            .mrope_section = {4, 2, 2},
            .apply_final_norm = false,
        };
        std::unordered_map<std::string, Array> map;
        build_sentinel_checkpoint("model.", 2, base_cfg, map);
        const auto ckpt_path = tmp_dir / "cfg_varlen.safetensors";
        mx::save_safetensors(ckpt_path.string(), map, {});

        const std::vector<uint32_t> pos_tokens = {1, 5, 13, 9, 2, 17, 4};  // len=7
        const std::vector<uint32_t> neg_tokens = {3, 8, 12, 6};            // len=4
        const std::array<int, 3> taps = {0, 1, 2};

        const auto p_pos = mx::arange(static_cast<int>(pos_tokens.size()), mx::int32);
        const auto pos_3d = mx::stack({p_pos, p_pos, p_pos}, 1);
        const auto p_neg = mx::arange(static_cast<int>(neg_tokens.size()), mx::int32);
        const auto neg_3d = mx::stack({p_neg, p_neg, p_neg}, 1);

        for (bool apply_final_norm : {false, true}) {
            auto cfg = base_cfg;
            cfg.apply_final_norm = apply_final_norm;
            const Weights w = load_qwen3_weights(ckpt_path, cfg.num_layers, cfg.apply_final_norm);
            const auto ref_pos = encode_qwen3_taps(w, pos_tokens, pos_3d, taps, cfg);
            const auto ref_neg = encode_qwen3_taps(w, neg_tokens, neg_3d, taps, cfg);

            // Explicit positions vs nullopt auto-constructed positions.
            const std::array<Qwen3EncodeRequest, 2> reqs_nullopt{{
                Qwen3EncodeRequest{.token_ids = pos_tokens, .positions = std::nullopt},
                Qwen3EncodeRequest{.token_ids = neg_tokens, .positions = std::nullopt},
            }};

            for (int mode = 0; mode <= 1; ++mode) {
                ScopedEnvVar env("VESPERFORGE_IMAGE_TEXT_STREAM", mode == 1 ? "1" : "0");
                const uint64_t before_runs = image_text_stream_run_count();
                Qwen3EncodeStats stats{};
                const auto batch = encode_qwen3_taps_batch_from_path(
                    ckpt_path, reqs_nullopt, taps, cfg, /*resident_bytes=*/0, &stats);
                const uint64_t delta_runs = image_text_stream_run_count() - before_runs;

                check(batch.size() == 2 && batch[0].size() == 3 && batch[1].size() == 3,
                      "batch_cfg_output_counts");
                check(stats.streamed == (mode == 1), "batch_cfg_stats_streamed");
                check(stats.quantized_layers == 0, "batch_cfg_bf16_quantized_layers_0");
                check(delta_runs == static_cast<uint64_t>(mode),
                      mode == 1 ? "batch_cfg_stream_run_count_plus_1" : "batch_cfg_resident_run_count_0");
                for (size_t t = 0; t < taps.size(); ++t) {
                    check(bitwise_equal(batch[0][t], ref_pos[t]),
                          "batch_cfg_pos_0_ulp_vs_single");
                    check(bitwise_equal(batch[1][t], ref_neg[t]),
                          "batch_cfg_neg_0_ulp_vs_single");
                }
            }
        }
    }

    // 2. int8_convrot mixed-layer checkpoint: layer 0 quantized, layer 1 BF16 -> quantized_layers == 1.
    {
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
        const int vocab = 24;
        const std::string root = "language_model.";
        uint32_t seed = 4200;
        std::unordered_map<std::string, Array> mixed_map;
        mixed_map.emplace(root + "embed_tokens.weight", synth_bf16({vocab, cfg.hidden_size}, seed++, 0.15f));
        // Layer 0: int8_convrot.
        {
            const std::string l = root + "layers.0";
            mixed_map.emplace(l + ".input_layernorm.weight", synth_norm(cfg.hidden_size, seed++));
            add_int8_convrot(mixed_map, l + ".self_attn.q_proj", cfg.num_heads * cfg.head_dim, cfg.hidden_size, seed);
            add_int8_convrot(mixed_map, l + ".self_attn.k_proj", cfg.num_kv_heads * cfg.head_dim, cfg.hidden_size, seed);
            add_int8_convrot(mixed_map, l + ".self_attn.v_proj", cfg.num_kv_heads * cfg.head_dim, cfg.hidden_size, seed);
            add_int8_convrot(mixed_map, l + ".self_attn.o_proj", cfg.hidden_size, cfg.num_heads * cfg.head_dim, seed);
            mixed_map.emplace(l + ".self_attn.q_norm.weight", synth_norm(cfg.head_dim, seed++));
            mixed_map.emplace(l + ".self_attn.k_norm.weight", synth_norm(cfg.head_dim, seed++));
            mixed_map.emplace(l + ".post_attention_layernorm.weight", synth_norm(cfg.hidden_size, seed++));
            add_int8_convrot(mixed_map, l + ".mlp.gate_proj", cfg.ffn_size, cfg.hidden_size, seed);
            add_int8_convrot(mixed_map, l + ".mlp.up_proj", cfg.ffn_size, cfg.hidden_size, seed);
            add_int8_convrot(mixed_map, l + ".mlp.down_proj", cfg.hidden_size, cfg.ffn_size, seed);
        }
        // Layer 1: BF16.
        {
            const std::string l = root + "layers.1";
            mixed_map.emplace(l + ".input_layernorm.weight", synth_norm(cfg.hidden_size, seed++));
            mixed_map.emplace(l + ".self_attn.q_proj.weight",
                              synth_bf16({cfg.num_heads * cfg.head_dim, cfg.hidden_size}, seed++));
            mixed_map.emplace(l + ".self_attn.k_proj.weight",
                              synth_bf16({cfg.num_kv_heads * cfg.head_dim, cfg.hidden_size}, seed++));
            mixed_map.emplace(l + ".self_attn.v_proj.weight",
                              synth_bf16({cfg.num_kv_heads * cfg.head_dim, cfg.hidden_size}, seed++));
            mixed_map.emplace(l + ".self_attn.o_proj.weight",
                              synth_bf16({cfg.hidden_size, cfg.num_heads * cfg.head_dim}, seed++));
            mixed_map.emplace(l + ".self_attn.q_norm.weight", synth_norm(cfg.head_dim, seed++));
            mixed_map.emplace(l + ".self_attn.k_norm.weight", synth_norm(cfg.head_dim, seed++));
            mixed_map.emplace(l + ".post_attention_layernorm.weight", synth_norm(cfg.hidden_size, seed++));
            mixed_map.emplace(l + ".mlp.gate_proj.weight", synth_bf16({cfg.ffn_size, cfg.hidden_size}, seed++));
            mixed_map.emplace(l + ".mlp.up_proj.weight", synth_bf16({cfg.ffn_size, cfg.hidden_size}, seed++));
            mixed_map.emplace(l + ".mlp.down_proj.weight", synth_bf16({cfg.hidden_size, cfg.ffn_size}, seed++));
        }

        const auto mixed_path = tmp_dir / "mixed_convrot.safetensors";
        mx::save_safetensors(mixed_path.string(), mixed_map, {});

        const std::vector<uint32_t> pos_tokens = {2, 7, 15, 3, 9, 11, 1};
        const std::vector<uint32_t> neg_tokens = {4, 10, 6, 12};
        const std::array<int, 3> taps = {0, 1, 2};
        const Weights w_ref = load_qwen3_weights(mixed_path, cfg.num_layers, cfg.apply_final_norm);
        const auto p_pos = mx::arange(static_cast<int>(pos_tokens.size()), mx::int32);
        const auto p_neg = mx::arange(static_cast<int>(neg_tokens.size()), mx::int32);
        const auto ref_pos = encode_qwen3_taps(w_ref, pos_tokens, mx::stack({p_pos, p_pos, p_pos}, 1), taps, cfg);
        const auto ref_neg = encode_qwen3_taps(w_ref, neg_tokens, mx::stack({p_neg, p_neg, p_neg}, 1), taps, cfg);

        const std::array<Qwen3EncodeRequest, 2> reqs{{
            Qwen3EncodeRequest{.token_ids = pos_tokens, .positions = std::nullopt},
            Qwen3EncodeRequest{.token_ids = neg_tokens, .positions = std::nullopt},
        }};

        for (int mode = 0; mode <= 1; ++mode) {
            ScopedEnvVar env("VESPERFORGE_IMAGE_TEXT_STREAM", mode == 1 ? "1" : "0");
            Qwen3EncodeStats stats{};
            const auto batch = encode_qwen3_taps_batch_from_path(
                mixed_path, reqs, taps, cfg, /*resident_bytes=*/0, &stats);
            check(stats.quantized_layers == 1, "mixed_convrot_quantized_layers_eq_1");
            check(stats.streamed == (mode == 1), "mixed_convrot_streamed_flag");
            for (size_t t = 0; t < taps.size(); ++t) {
                check(bitwise_equal(batch[0][t], ref_pos[t]), "mixed_convrot_pos_0_ulp");
                check(bitwise_equal(batch[1][t], ref_neg[t]), "mixed_convrot_neg_0_ulp");
            }
        }
    }

    // 3. load_safetensors_nocache negative (missing file with context label) and positive (bitwise parity).
    {
        const auto missing_path = tmp_dir / "does_not_exist.safetensors";
        bool threw_with_label = false;
        try {
            (void)vf::load_safetensors_nocache(missing_path, "custom test shard");
        } catch (const std::runtime_error& e) {
            threw_with_label = std::string_view(e.what()).find("custom test shard") != std::string_view::npos;
        }
        check(threw_with_label, "load_safetensors_nocache_missing_file_contains_label");

        std::unordered_map<std::string, Array> sample;
        sample.emplace("a", synth_bf16({17, 33}, 5101));
        sample.emplace("b", mx::random::normal({9, 13}, mx::float32, 0.0f, 1.0f, mx::random::key(5102)));
        const auto sample_path = tmp_dir / "nocache_sample.safetensors";
        mx::save_safetensors(sample_path.string(), sample, {});

        auto [got_tensors, got_meta] = vf::load_safetensors_nocache(sample_path, "sample shard");
        auto [ref_tensors, ref_meta] = mx::load_safetensors(sample_path.string());
        (void)got_meta;
        (void)ref_meta;
        check(got_tensors.size() == ref_tensors.size(), "load_safetensors_nocache_count_match");
        for (const auto& [k, ref_v] : ref_tensors) {
            const auto it = got_tensors.find(k);
            check(it != got_tensors.end() && bitwise_equal(it->second, ref_v),
                  "load_safetensors_nocache_bitwise_match");
        }
    }
}

bool embed_memcmp_equal(Array a, Array b) {
    if (a.shape() != b.shape() || a.dtype() != b.dtype()) {
        return false;
    }
    a = mx::contiguous(a);
    b = mx::contiguous(b);
    mx::eval(a, b);
    return std::memcmp(a.data<void>(), b.data<void>(), a.nbytes()) == 0;
}

bool embed_rejects(auto&& run, std::string_view message) {
    if (message.empty()) {
        throw std::logic_error("Expected a specific embedding error");
    }
    try {
        run();
    } catch (const std::exception& error) {
        if (std::string_view(error.what()).find(message) != std::string_view::npos) {
            return true;
        }
        std::printf("Expected error containing %.*s, got %s\n",
                    static_cast<int>(message.size()), message.data(), error.what());
    }
    return false;
}

void test_qwen3_disk_embed_streaming() {
    const auto dir = std::filesystem::temp_directory_path() /
        ("vf_qwen3_disk_embed_" + std::to_string(getpid()));
    std::filesystem::create_directory(dir);
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() {
            std::error_code error;
            std::filesystem::remove_all(path, error);
        }
    } cleanup{dir};

    constexpr int vocab = 9;
    constexpr int hidden = 2051;
    const Qwen3TextConfig cfg{.num_layers = 0, .hidden_size = hidden, .apply_final_norm = false};
    const std::array taps{0};
    const std::array<uint32_t, 5> positive{8, 3, 4, 3, 0};
    const std::array<uint32_t, 3> negative{5, 4, 1};
    const std::array requests{
        Qwen3EncodeRequest{.token_ids = positive, .positions = std::nullopt},
        Qwen3EncodeRequest{.token_ids = negative, .positions = std::nullopt},
    };
    const auto single = dir / "dense.safetensors";
    const auto shards = dir / "shards";
    std::filesystem::create_directory(shards);
    const auto table_shard = shards / "01.safetensors";
    const auto companion_shard = shards / "02.safetensors";
    const std::unordered_map<std::string, std::string> metadata{
        {"quoted\"}\\\"", R"meta({\"embed_tokens.weight\": {"dtype": "F32"}, "escaped": "\\\"}"})meta"},
        {"embed_tokens.weight", "metadata only"},
    };

    for (const auto type : {mx::bfloat16, mx::float16, mx::float32}) {
        std::vector<float> values(vocab * hidden);
        for (size_t i = 0; i < values.size(); ++i) {
            values[i] = static_cast<float>(static_cast<int>(i % 257) - 128) / 128.0f;
        }
        Array table(values.data(), {vocab, hidden}, type);
        if (type == mx::float32) {
            const std::array<uint32_t, 2> bits{0x80000000u, 1u};
            std::memcpy(table.data<void>(), bits.data(), sizeof(bits));
        } else {
            const std::array<uint16_t, 2> bits{0x8000u, 1u};
            std::memcpy(table.data<void>(), bits.data(), sizeof(bits));
        }
        for (const std::string prefix :
             {"model.language_model.", "language_model.model.", "language_model.", "model.", ""}) {
            const std::string key = prefix + "embed_tokens.weight";
            Weights oracle;
            oracle.tensors.emplace(key, table);
            mx::save_safetensors(single.string(), oracle.tensors, metadata);
            mx::save_safetensors(table_shard.string(), oracle.tensors, metadata);
            mx::save_safetensors(companion_shard.string(), {{"visual.weight", table}}, {});
            for (const auto& path : {single, shards}) {
                for (const char* mode : {"0", "1"}) {
                    ScopedEnvVar stream("VESPERFORGE_IMAGE_TEXT_STREAM", mode);
                    for (const char* embed_mode : {"0", "1"}) {
                        ScopedEnvVar disk("VESPERFORGE_IMAGE_TEXT_EMBED_STREAM", embed_mode);
                        reset_image_text_embed_disk_hit_count();
                        const auto actual = encode_qwen3_taps_batch_from_path(path, requests, taps, cfg);
                        check(image_text_embed_disk_hit_count() == static_cast<uint64_t>(embed_mode[0] == '1'),
                              "disk_embed_dense_dispatch");
                        for (size_t i = 0; i < requests.size(); ++i) {
                            check(embed_memcmp_equal(actual[i].front(),
                                                     encode_qwen3_text(oracle, requests[i].token_ids, cfg)),
                                  "disk_embed_dense_cfg_memcmp");
                        }
                    }
                }
            }
        }
    }

    const std::string embed = "model.language_model.embed_tokens";
    const auto dense = mx::ones({vocab, 256}, mx::bfloat16);
    const auto u8 = mx::zeros({vocab, 256}, mx::uint8);
    constexpr std::string_view missing_scale =
        "Missing .weight_scale or .weight_scale_inv for quantized uint8 layer ";
    const std::string lower_embed = "model.embed_tokens";
    const auto invalid_prefixes = dir / "invalid-prefixes.safetensors";
    const auto valid_prefixes = dir / "valid-prefixes.safetensors";
    mx::save_safetensors(invalid_prefixes.string(),
                         {{embed + ".weight", dense}, {lower_embed + ".weight", u8}}, {});
    mx::save_safetensors(valid_prefixes.string(),
                         {{embed + ".weight", dense},
                          {lower_embed + ".weight", mx::zeros(dense.shape(), dense.dtype())}}, {});

    Weights prefix_oracle;
    prefix_oracle.tensors.emplace(embed + ".weight", dense);
    const auto expected = encode_qwen3_text(prefix_oracle, positive, cfg);
    for (const char* mode : {"0", "1"}) {
        ScopedEnvVar stream("VESPERFORGE_IMAGE_TEXT_STREAM", mode);
        for (const char* embed_mode : {"0", "1"}) {
            ScopedEnvVar disk("VESPERFORGE_IMAGE_TEXT_EMBED_STREAM", embed_mode);
            check(embed_rejects([&] { encode_qwen3_text_from_path(invalid_prefixes, positive, cfg); },
                          std::string(missing_scale) + lower_embed),
                  "disk_embed_checks_unused_prefix_quantization");
            reset_image_text_embed_disk_hit_count();
            check(embed_memcmp_equal(encode_qwen3_text_from_path(valid_prefixes, positive, cfg), expected),
                  "disk_embed_uses_high_priority_prefix_memcmp");
            check(image_text_embed_disk_hit_count() == static_cast<uint64_t>(embed_mode[0] == '1'),
                  "disk_embed_high_priority_prefix_dispatch");
        }
    }

    const auto truncated = dir / "truncated.safetensors";
    mx::save_safetensors(truncated.string(), {{embed + ".weight", dense}}, {});
    std::filesystem::resize_file(truncated, std::filesystem::file_size(truncated) - 16);
    const auto short_file = dir / "short.safetensors";
    std::ofstream(short_file, std::ios::binary).put('\0');
    const auto large_header = dir / "large-header.safetensors";
    {
        std::ifstream in(truncated, std::ios::binary);
        uint64_t original_size = 0;
        in.read(reinterpret_cast<char*>(&original_size), sizeof(original_size));
        std::string header(static_cast<size_t>(original_size), ' ');
        in.read(header.data(), header.size());
        const uint64_t header_bytes = (64ULL << 20) + 1;
        header.resize(static_cast<size_t>(header_bytes), ' ');
        std::ofstream out(large_header, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&header_bytes), sizeof(header_bytes));
        out.write(header.data(), header.size());
        // Supply the full payload so the length cap alone can reject this file.
        const std::vector<char> payload(dense.nbytes(), 0);
        out.write(payload.data(), payload.size());
    }

    ScopedEnvVar disk("VESPERFORGE_IMAGE_TEXT_EMBED_STREAM", "1");
    const std::array<uint32_t, 1> first{0};
    for (const char* mode : {"0", "1"}) {
        ScopedEnvVar stream("VESPERFORGE_IMAGE_TEXT_STREAM", mode);
        reset_image_text_embed_disk_hit_count();
        for (uint32_t id : {static_cast<uint32_t>(vocab), UINT32_MAX}) {
            const std::array invalid{id};
            check(embed_rejects([&] { encode_qwen3_text_from_path(single, invalid, cfg); },
                          "Qwen3 token id out of range"),
                  "disk_embed_rejects_out_of_range");
        }
        check(embed_rejects([&] { encode_qwen3_text_from_path(single, {}, cfg); }, "at least one token"),
              "disk_embed_rejects_empty_prompt");
        check(embed_rejects([&] { encode_qwen3_text_from_path(short_file, first, cfg); },
                            "Truncated Qwen3 SafeTensors file"),
              "disk_embed_rejects_short_file");
        check(embed_rejects([&] { encode_qwen3_text_from_path(large_header, first, cfg); },
                            "Invalid Qwen3 SafeTensors header length"),
              "disk_embed_rejects_oversized_header");
        check(image_text_embed_disk_hit_count() == 0, "disk_embed_rejected_requests_have_no_hit");

        for (const char* embed_mode : {"0", "1"}) {
            ScopedEnvVar truncated_disk("VESPERFORGE_IMAGE_TEXT_EMBED_STREAM", embed_mode);
            const auto label = std::string("disk_embed_dense_truncated_stream_") + mode + "_embed_" + embed_mode;
            reset_image_text_embed_disk_hit_count();
            check(embed_rejects([&] { encode_qwen3_text_from_path(truncated, first, cfg); },
                                "Invalid Qwen3 dense embed_tokens.weight bounds"),
                  label.c_str());
            check(image_text_embed_disk_hit_count() == 0, (label + "_no_hit").c_str());
        }

        for (const auto format : {"unscaled_u8", "dense_companion", "mlx_affine"}) {
            std::unordered_map<std::string, Array> tensors{{embed + ".weight", dense}};
            const std::string_view name(format);
            if (name == "unscaled_u8") {
                tensors.insert_or_assign(embed + ".weight", u8);
            } else if (name == "dense_companion") {
                tensors.emplace(embed + ".weight_scale", mx::ones({vocab}, mx::float32));
            } else {
                const auto affine = mx::quantize(synth_bf16({vocab, 256}, 791), 64, 4);
                tensors.insert_or_assign(embed + ".weight", affine[0]);
                tensors.emplace(embed + ".scales", affine[1]);
                tensors.emplace(embed + ".biases", affine[2]);
            }
            const auto weight = tensors.extract(embed + ".weight");
            mx::save_safetensors(table_shard.string(), {{weight.key(), weight.mapped()}}, {});
            mx::save_safetensors(companion_shard.string(), tensors.empty()
                ? std::unordered_map<std::string, Array>{{"visual.weight", dense}} : tensors, {});
            if (name == "unscaled_u8") {
                check(embed_rejects([&] { encode_qwen3_text_from_path(shards, positive, cfg); },
                              std::string(missing_scale) + embed),
                      "disk_embed_rejects_unscaled_u8");
            } else {
                const auto actual = encode_qwen3_text_from_path(shards, positive, cfg);
                ScopedEnvVar off("VESPERFORGE_IMAGE_TEXT_EMBED_STREAM", "0");
                check(embed_memcmp_equal(actual, encode_qwen3_text_from_path(shards, positive, cfg)),
                      "disk_embed_companion_fallback_memcmp");
            }
            check(image_text_embed_disk_hit_count() == 0, "disk_embed_companion_fallback_has_no_hit");
        }
    }
}

void test_qwen3_disk_int8_embed_streaming() {
    namespace fs = std::filesystem;
    using Tensors = std::unordered_map<std::string, Array>;
    const auto dir = fs::temp_directory_path() /
        ("vf_qwen3_disk_int8_embed_" + std::to_string(getpid()));
    fs::create_directory(dir);
    struct Cleanup {
        fs::path path;
        ~Cleanup() {
            std::error_code error;
            fs::remove_all(path, error);
        }
    } cleanup{dir};
    const auto path = dir / "model.safetensors";
    const auto shards = dir / "shards";
    fs::create_directory(shards);
    const auto index = shards / "model.safetensors.index.json";

    constexpr int vocab = 9;
    const std::array<uint32_t, 5> positive{8, 3, 4, 3, 0};
    const std::array<uint32_t, 3> negative{5, 4, 1};
    const std::array requests{
        Qwen3EncodeRequest{.token_ids = positive, .positions = std::nullopt},
        Qwen3EncodeRequest{.token_ids = negative, .positions = std::nullopt},
    };
    const std::array embed_tap{0};
    const std::array layer_taps{0, 1};
    const auto quant_tag = [](std::string_view json) {
        const std::vector<uint8_t> bytes(json.begin(), json.end());
        return Array(bytes.data(), {static_cast<int>(bytes.size())}, mx::uint8);
    };
    const auto tensorwise = quant_tag(R"({"format":"int8_tensorwise"})");
    const auto convrot = quant_tag(
        R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256})");
    const auto unsupported = quant_tag(R"({"format":"unsupported"})");
    const std::string root = "model.language_model.";
    const auto embed = root + "embed_tokens";

    auto make_table = [&](const std::string& prefix, int width, bool rotated) {
        Tensors tensors;
        uint32_t seed = 791;
        add_int8_convrot(tensors, prefix, vocab, width, seed);
        if (!rotated) {
            tensors.insert_or_assign(prefix + ".comfy_quant", tensorwise);
        }
        return tensors;
    };

    auto verify = [&](const fs::path& checkpoint, const Tensors& tensors, const Qwen3TextConfig& cfg,
                      std::span<const int> taps, mx::Dtype dtype, const std::string& name) {
        Weights oracle;
        oracle.tensors = tensors;
        image_proj::prepare_convrot_weights(oracle);
        std::vector<std::vector<Array>> expected;
        for (const auto& request : requests) {
            const auto p = mx::arange(static_cast<int>(request.token_ids.size()), mx::int32);
            expected.push_back(encode_qwen3_taps(
                oracle, request.token_ids, mx::stack({p, p, p}, 1), taps, cfg));
        }
        for (const char* mode : {"0", "1"}) {
            ScopedEnvVar stream("VESPERFORGE_IMAGE_TEXT_STREAM", mode);
            std::vector<std::vector<Array>> resident;
            for (const char* embed_mode : {"0", "1"}) {
                const std::string context = name + "_stream_" + mode + "_embed_" + embed_mode;
                const bool disk_on = embed_mode[0] == '1';
                ScopedEnvVar disk("VESPERFORGE_IMAGE_TEXT_EMBED_STREAM", embed_mode);
                reset_image_text_embed_disk_hit_count();
                Qwen3EncodeStats stats;
                auto actual = encode_qwen3_taps_batch_from_path(checkpoint, requests, taps, cfg, 0, &stats);
                check(image_text_embed_disk_hit_count() == static_cast<uint64_t>(disk_on) &&
                          stats.streamed == (mode[0] == '1'),
                      (context + "_dispatch").c_str());
                bool same = true;
                for (size_t r = 0; r < requests.size(); ++r) {
                    same &= actual[r].front().dtype() == dtype;
                    for (size_t t = 0; t < taps.size(); ++t) {
                        same &= embed_memcmp_equal(actual[r][t], expected[r][t]);
                        if (disk_on) {
                            same &= embed_memcmp_equal(actual[r][t], resident[r][t]);
                        }
                    }
                }
                check(same, (context + "_memcmp").c_str());
                if (!disk_on) {
                    resident = std::move(actual);
                }
            }
        }
    };

    for (bool rotated : {false, true}) {
        const int hidden = rotated ? 256 : 2051;
        const std::string format = rotated ? "int8_convrot" : "int8_tensorwise";
        const auto tensors = make_table(embed, hidden, rotated);
        const Qwen3TextConfig cfg{.num_layers = 0, .hidden_size = hidden, .apply_final_norm = false};
        mx::save_safetensors(path.string(), tensors, {});
        verify(path, tensors, cfg, embed_tap, mx::bfloat16, format + "_single");

        // The three winning tensors are in different shards. Later duplicate
        // weights and scales must not override the tensors from earlier shards.
        const auto weight_key = embed + ".weight";
        const auto scale_key = embed + ".weight_scale";
        const auto cq_key = embed + ".comfy_quant";
        const std::string lower_key = "model.embed_tokens.weight";
        const auto last_shard = shards / "03.safetensors";
        mx::save_safetensors((shards / "01.safetensors").string(),
                             {{weight_key, tensors.at(weight_key)}}, {});
        mx::save_safetensors((shards / "02.safetensors").string(),
                             {{scale_key, tensors.at(scale_key)}}, {});
        Tensors last{{cq_key, tensors.at(cq_key)}, {weight_key, mx::zeros({vocab, hidden}, mx::int8)},
                     {scale_key, mx::zeros({vocab}, mx::float32)},
                     {lower_key, mx::zeros({vocab, hidden}, mx::bfloat16)}};
        mx::save_safetensors(last_shard.string(), last, {});
        fs::remove(index);
        verify(shards, tensors, cfg, embed_tap, mx::bfloat16, format + "_shards");
        {
            std::ofstream out(index);
            out << "{\"weight_map\":{\"" << weight_key << "\":\"01.safetensors\",\""
                << scale_key << "\":\"02.safetensors\",\"" << cq_key << "\":\"03.safetensors\",\""
                << lower_key << "\":\"03.safetensors\"}}";
        }
        verify(shards, tensors, cfg, embed_tap, mx::bfloat16, format + "_indexed_shards");
        mx::save_safetensors((shards / "02.safetensors").string(),
                             {{scale_key, tensors.at(scale_key)}, {cq_key, tensors.at(cq_key)}}, {});
        last.insert_or_assign(cq_key, unsupported);
        mx::save_safetensors(last_shard.string(), last, {});
        verify(shards, tensors, cfg, embed_tap, mx::bfloat16, format + "_duplicate_quant_tag");

        const Qwen3TextConfig layer_cfg{
            .num_layers = 1, .hidden_size = hidden, .num_heads = 2, .num_kv_heads = 1,
            .head_dim = 16, .ffn_size = 32, .mrope_section = {4, 2, 2}, .apply_final_norm = false,
        };
        Tensors layer;
        build_sentinel_checkpoint(root, 1, layer_cfg, layer);
        for (const auto dtype : {mx::bfloat16, mx::float16, mx::float32}) {
            auto layered = tensors;
            for (const auto& [key, value] : layer) {
                if (key.starts_with(root + "layers.0.")) {
                    layered.emplace(key, mx::astype(value, dtype));
                }
            }
            for (const auto scale_dtype : {mx::float32, mx::float16, mx::bfloat16}) {
                const std::array<mx::Shape, 4> scale_shapes{{{}, {1}, {vocab}, {vocab, 1}}};
                for (size_t s = 0; s < scale_shapes.size(); ++s) {
                    const std::array<float, vocab> scales{
                        rotated ? -0.03f : 0.03f, 0.02f, 0.0f, 0.012f, 0.0125f,
                        0.013f, 0.015f, 0.01f, 0.005f,
                    };
                    // Row 0 is requested, so convrot parity covers a negative scale.
                    layered.insert_or_assign(scale_key, Array(scales.data(), scale_shapes[s], scale_dtype));
                    mx::save_safetensors(path.string(), layered, {});
                    const auto tag = format + "_scale_shape_" + std::to_string(s) +
                        "_scale_" + std::to_string(static_cast<int>(scale_dtype.val())) +
                        "_out_" + std::to_string(static_cast<int>(dtype.val()));
                    verify(path, layered, layer_cfg, layer_taps, dtype, tag);
                }
            }
        }
    }

    // Compare each winning prefix against a checkpoint with every lower prefix present.
    const std::array<std::string, 5> prefixes{
        "model.language_model.", "language_model.model.", "language_model.", "model.", "",
    };
    const Qwen3TextConfig cfg{.num_layers = 0, .hidden_size = 2051, .apply_final_norm = false};
    for (size_t i = 0; i < prefixes.size(); ++i) {
        const auto winner = make_table(prefixes[i] + "embed_tokens", cfg.hidden_size, false);
        auto mixed = winner;
        for (size_t j = i + 1; j < prefixes.size(); ++j) {
            mixed.emplace(prefixes[j] + "embed_tokens.weight", mx::zeros({vocab, cfg.hidden_size}, mx::bfloat16));
        }
        mx::save_safetensors(path.string(), mixed, {});
        verify(path, winner, cfg, embed_tap, mx::bfloat16, "int8_embed_prefix_" + std::to_string(i));
    }
    const auto good = make_table(embed, cfg.hidden_size, false);
    const auto weight_key = embed + ".weight";
    const auto scale_key = embed + ".weight_scale";
    const auto cq_key = embed + ".comfy_quant";
    const std::string lower = "model.embed_tokens";
    for (const bool orphan : {false, true}) {
        auto mixed = good;
        if (orphan) {
            mixed.emplace(lower + ".comfy_quant", tensorwise);
        } else {
            mixed.emplace(lower + ".weight", mx::zeros({vocab, cfg.hidden_size}, mx::uint8));
        }
        mx::save_safetensors(path.string(), mixed, {});
        const auto expected = (orphan ? "Orphan or non-int8 .comfy_quant tensor for "
                                      : "Missing .weight_scale or .weight_scale_inv for quantized uint8 layer ") + lower;
        for (const char* mode : {"0", "1"}) {
            ScopedEnvVar stream("VESPERFORGE_IMAGE_TEXT_STREAM", mode);
            for (const char* embed_mode : {"0", "1"}) {
                ScopedEnvVar disk("VESPERFORGE_IMAGE_TEXT_EMBED_STREAM", embed_mode);
                const std::string label = std::string(orphan ? "int8_embed_lower_prefix_orphan"
                                                           : "int8_embed_lower_prefix_unscaled_u8") +
                    "_stream_" + mode + "_embed_" + embed_mode;
                reset_image_text_embed_disk_hit_count();
                check(embed_rejects([&] { encode_qwen3_taps_batch_from_path(path, requests, embed_tap, cfg); },
                                    expected),
                      label.c_str());
                check(image_text_embed_disk_hit_count() == static_cast<uint64_t>(embed_mode[0] == '1'),
                      (label + "_winner_dispatch").c_str());
            }
        }
    }

    auto require_rejection = [&](const fs::path& checkpoint, std::span<const Qwen3EncodeRequest> batch,
                                 const char* name, const std::string& message, const char* embed_mode = "1") {
        ScopedEnvVar disk("VESPERFORGE_IMAGE_TEXT_EMBED_STREAM", embed_mode);
        for (const char* mode : {"0", "1"}) {
            ScopedEnvVar stream("VESPERFORGE_IMAGE_TEXT_STREAM", mode);
            const std::string label = std::string(name) + "_stream_" + mode + "_embed_" + embed_mode;
            reset_image_text_embed_disk_hit_count();
            check(embed_rejects([&] { encode_qwen3_taps_batch_from_path(checkpoint, batch, embed_tap, cfg); },
                                message),
                  label.c_str());
            check(image_text_embed_disk_hit_count() == 0, (label + "_no_hit").c_str());
        }
    };
    auto reject_one = [&](const std::string& key, std::optional<Array> value, const char* name,
                          const std::string& message) {
        auto bad = good;
        if (value) {
            bad.insert_or_assign(key, *value);
        } else {
            bad.erase(key);
        }
        mx::save_safetensors(path.string(), bad, {});
        require_rejection(path, requests, name, message);
    };

    const auto truncated = dir / "truncated";
    fs::create_directory(truncated);
    const auto truncated_weight = truncated / "01.safetensors";
    mx::save_safetensors(truncated_weight.string(), {{weight_key, good.at(weight_key)}}, {});
    mx::save_safetensors((truncated / "02.safetensors").string(),
                         {{scale_key, good.at(scale_key)}, {cq_key, good.at(cq_key)}}, {});
    fs::resize_file(truncated_weight, fs::file_size(truncated_weight) - 16);
    const std::array<uint32_t, 1> first{0};
    const std::array first_request{Qwen3EncodeRequest{.token_ids = first, .positions = std::nullopt}};
    const std::string bounds_error = "Invalid Qwen3 int8 embed_tokens.weight bounds";
    for (const char* embed_mode : {"0", "1"}) {
        require_rejection(truncated, first_request, "int8_embed_truncated_weight", bounds_error, embed_mode);
    }
    reject_one(weight_key, mx::reshape(good.at(weight_key), {-1}), "int8_embed_rank_one", bounds_error);
    reject_one(cq_key, quant_tag("invalid JSON"), "int8_embed_malformed_json",
               "Malformed .comfy_quant JSON for " + embed);
    reject_one(cq_key, unsupported, "int8_embed_unsupported_spec", "Unsupported .comfy_quant spec for " + embed);
    reject_one(cq_key, convrot, "int8_embed_invalid_convrot_width", "Invalid int8_convrot weight shape for " + embed);
    reject_one(scale_key, mx::astype(good.at(scale_key), mx::int32), "int8_embed_scale_dtype",
               "Unsupported .weight_scale dtype for " + embed);
    reject_one(scale_key, mx::ones({vocab, 2}, mx::float32), "int8_embed_scale_shape",
               "Unsupported .weight_scale shape for " + embed);
    constexpr uint32_t unrequested = 2;
    check(std::find(positive.begin(), positive.end(), unrequested) == positive.end() &&
              std::find(negative.begin(), negative.end(), unrequested) == negative.end(),
          "int8_embed_invalid_scale_row_is_unrequested");
    for (const auto& [name, value] : std::array{
             std::pair{"int8_embed_unrequested_nan_scale", std::numeric_limits<float>::quiet_NaN()},
             std::pair{"int8_embed_unrequested_inf_scale", std::numeric_limits<float>::infinity()},
             std::pair{"int8_embed_unrequested_negative_scale", -0.02f},
         }) {
        std::array<float, vocab> scale;
        scale.fill(0.02f);
        scale[unrequested] = value;
        reject_one(scale_key, Array(scale.data(), {vocab}, mx::float32), name,
                   "int8_tensorwise embed weight_scale must be finite and non-negative for " + embed);
    }
    reject_one(scale_key, std::nullopt, "int8_embed_missing_scale", ".weight_scale for int8 layer " + embed);
    reject_one(cq_key, std::nullopt, "int8_embed_missing_quant_tag",
               "Missing .comfy_quant or .weight_scale for int8 layer " + embed);
    mx::save_safetensors(path.string(), good, {});
    const std::array<uint32_t, 3> invalid_negative{5, 4, vocab};
    auto invalid_requests = requests;
    invalid_requests[1].token_ids = invalid_negative;
    require_rejection(path, invalid_requests, "int8_embed_out_of_range",
                      "Qwen3 token id out of range (check --tokenizer): 9 >= 9");
}

} // namespace

int main() {
    test_qk_norm_mrope_pack_0_ulp_and_guards();
    reset_qk_norm_mrope_pack_hit_count();
    test_fusion_dispatch_and_peak();
    check(qk_norm_mrope_pack_hit_count() == 4u * 2u * 28u,
          "qk_norm_mrope_pack_production_path_hits");
    test_image_text_pipeline_modes();
    test_prefix_and_final_norm_parity();
    test_1d_and_mrope_0_ulp();
    test_sharded_index_and_traversal_guard();
    test_multitap_and_expanded_q_0_ulp();
    test_int8_convrot_embed_and_layers_parity();
    test_nvfp4_awq_and_int8_tensorwise_embed_safetensors();
    test_streaming_0_ulp_and_budget_table();
    test_batch_cfg_streaming_and_nocache();
    test_qwen3_disk_embed_streaming();
    test_qwen3_disk_int8_embed_streaming();
    return failures == 0 ? 0 : 1;
}
