// Synthetic parity suite for the truncated 50-layer Qwen3-VL language encoder.
//
//   c++ -std=c++20 -O2 -Wall -Wextra -Werror -Inative -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" tests/native_h3_qwen3vl.cpp \
//     native/h3_qwen3vl.cpp native/image_projection.cpp native/image_text_encoder.cpp \
//     -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" \
//     -lmlx -lobjc -o target/native_h3_qwen3vl
//   target/native_h3_qwen3vl
//
// 1. Verifies that loading a 4-layer checkpoint truncated to 3 layers skips
//    layers[3], final norm, lm_head and visual.* and matches a full 4-layer
//    run stopped at hidden_states[3] at 0 ULP bit-for-bit.
// 2. Verifies full 128-dim interleaved 3D M-RoPE (mrope_section=[24,20,20],
//    theta=5000000) against an independent double-precision scalar reference.

#include "h3_qwen3vl.hpp"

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
using namespace vf::h3;

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what);
    } else {
        std::printf("PASS %s\n", what);
    }
}

Array synth_bf16(mx::Shape shape, uint32_t seed, float scale = 0.05f) {
    return mx::astype(
        mx::random::normal(shape, mx::float32, 0.0f, scale, mx::random::key(seed)),
        mx::bfloat16);
}

Array synth_norm(int dim, uint32_t seed) {
    return mx::astype(
        1.0f + mx::random::normal({dim}, mx::float32, 0.0f, 0.05f, mx::random::key(seed)),
        mx::bfloat16);
}

void test_truncation_bit_exact() {
    const Qwen3VlConfig tiny{
        .num_layers = 3,
        .hidden_size = 64,
        .num_heads = 4,
        .num_kv_heads = 2,
        .head_dim = 16,
        .ffn_size = 128,
        .rms_eps = 1e-6f,
        .rope_theta = 5000000.0f,
        .mrope_section = {4, 2, 2},
    };
    const int total_layers = 4;
    const int vocab = 32;
    const std::string root = "model.language_model.";

    std::unordered_map<std::string, Array> full_map;
    uint32_t seed = 100;
    full_map.emplace(root + "embed_tokens.weight", synth_bf16({vocab, tiny.hidden_size}, seed++, 0.1f));
    for (int i = 0; i < total_layers; ++i) {
        const std::string l = root + "layers." + std::to_string(i);
        full_map.emplace(l + ".input_layernorm.weight", synth_norm(tiny.hidden_size, seed++));
        full_map.emplace(l + ".self_attn.q_proj.weight",
                         synth_bf16({tiny.num_heads * tiny.head_dim, tiny.hidden_size}, seed++));
        full_map.emplace(l + ".self_attn.k_proj.weight",
                         synth_bf16({tiny.num_kv_heads * tiny.head_dim, tiny.hidden_size}, seed++));
        full_map.emplace(l + ".self_attn.v_proj.weight",
                         synth_bf16({tiny.num_kv_heads * tiny.head_dim, tiny.hidden_size}, seed++));
        full_map.emplace(l + ".self_attn.o_proj.weight",
                         synth_bf16({tiny.hidden_size, tiny.num_heads * tiny.head_dim}, seed++));
        full_map.emplace(l + ".self_attn.q_norm.weight", synth_norm(tiny.head_dim, seed++));
        full_map.emplace(l + ".self_attn.k_norm.weight", synth_norm(tiny.head_dim, seed++));
        full_map.emplace(l + ".post_attention_layernorm.weight", synth_norm(tiny.hidden_size, seed++));
        full_map.emplace(l + ".mlp.gate_proj.weight", synth_bf16({tiny.ffn_size, tiny.hidden_size}, seed++));
        full_map.emplace(l + ".mlp.up_proj.weight", synth_bf16({tiny.ffn_size, tiny.hidden_size}, seed++));
        full_map.emplace(l + ".mlp.down_proj.weight", synth_bf16({tiny.hidden_size, tiny.ffn_size}, seed++));
    }
    full_map.emplace(root + "norm.weight", synth_norm(tiny.hidden_size, seed++));
    full_map.emplace("lm_head.weight", synth_bf16({vocab, tiny.hidden_size}, seed++));
    full_map.emplace("model.visual.patch_embed.weight", synth_bf16({16, 16}, seed++));

    const auto tmp_file = std::filesystem::temp_directory_path() / "vf_test_h3_qwen3vl.safetensors";
    mx::save_safetensors(tmp_file.string(), full_map);

    // Load truncated to 3 layers.
    Weights truncated = load_qwen3vl_weights(tmp_file, tiny.num_layers);
    std::filesystem::remove(tmp_file);

    check(!truncated.has(root + "layers.3.input_layernorm.weight"), "skip_layer_3");
    check(!truncated.has(root + "norm.weight"), "skip_final_norm");
    check(!truncated.has("lm_head.weight"), "skip_lm_head");
    check(!truncated.has("model.visual.patch_embed.weight"), "skip_visual_tower");

    // Full weights loaded without filtering.
    Weights full_weights;
    full_weights.tensors = std::move(full_map);

    const std::vector<uint32_t> tokens = {1, 5, 12, 23, 7};
    const auto out_truncated = encode_qwen3vl_text(truncated, tokens, tiny);
    const auto out_full_stop3 = encode_qwen3vl_text(full_weights, tokens, tiny);
    mx::eval(out_truncated, out_full_stop3);

    const bool exact = mx::array_equal(
        mx::view(out_truncated, mx::uint16),
        mx::view(out_full_stop3, mx::uint16)).item<bool>();
    check(exact, "truncated_3L_matches_full_hidden_states_3_at_0_ulp");

    // Confirm final RMSNorm is NOT applied.
    const auto normed = mx::fast::rms_norm(out_truncated, full_weights.get(root + "norm.weight"), tiny.rms_eps);
    mx::eval(normed);
    const bool differs_from_normed = !mx::array_equal(
        mx::view(out_truncated, mx::uint16),
        mx::view(normed, mx::uint16)).item<bool>();
    check(differs_from_normed, "raw_hidden_state_omits_final_rmsnorm");
}

void test_interleaved_mrope_128() {
    constexpr int L = 3;
    constexpr int H = 2;
    constexpr int D = 128;
    constexpr int half = 64;
    const std::array<int, 3> section = {24, 20, 20};
    constexpr float theta = 5000000.0f;

    const auto x = mx::random::normal({L, H, D}, mx::float32, 0.0f, 1.0f, mx::random::key(999));
    const std::vector<int32_t> pos_host = {
        0, 3, 7,
        2, 5, 11,
        4, 9, 13,
    };
    const Array positions(pos_host.data(), {L, 3}, mx::int32);
    const auto actual = mx::contiguous(apply_interleaved_mrope(x, positions, section, theta));
    const auto x_host_arr = mx::contiguous(x);
    mx::eval(actual, x_host_arr);

    // Independent double-precision scalar reference.
    std::vector<int> axes(half, 0);
    for (int i = 0; i < section[1]; ++i) axes[1 + 3 * i] = 1;
    for (int i = 0; i < section[2]; ++i) axes[2 + 3 * i] = 2;

    int count0 = 0, count1 = 0, count2 = 0;
    for (int a : axes) {
        if (a == 0) ++count0;
        if (a == 1) ++count1;
        if (a == 2) ++count2;
    }
    check(count0 == 24 && count1 == 20 && count2 == 20, "mrope_section_counts_24_20_20");

    const float* x_ptr = x_host_arr.data<float>();
    const float* a_ptr = actual.data<float>();
    double max_err = 0.0;
    for (int r = 0; r < L; ++r) {
        for (int h = 0; h < H; ++h) {
            for (int k = 0; k < half; ++k) {
                const double inv_f = 1.0 / std::pow(static_cast<double>(theta),
                                                    static_cast<double>(2 * k) / static_cast<double>(D));
                const double p = static_cast<double>(pos_host[r * 3 + axes[k]]);
                const double ang = p * inv_f;
                const double c = std::cos(ang);
                const double s = std::sin(ang);
                const size_t base = static_cast<size_t>((r * H + h) * D);
                const double v1 = x_ptr[base + k];
                const double v2 = x_ptr[base + half + k];
                const double ref1 = v1 * c - v2 * s;
                const double ref2 = v2 * c + v1 * s;
                max_err = std::max(max_err, std::abs(static_cast<double>(a_ptr[base + k]) - ref1));
                max_err = std::max(max_err, std::abs(static_cast<double>(a_ptr[base + half + k]) - ref2));
            }
        }
    }
    std::printf("interleaved_mrope_128 max_err=%.3e\n", max_err);
    check(max_err < 1e-5, "interleaved_mrope_128_matches_scalar_reference");
}

void test_index_shard_traversal_rejected() {
    const auto dir = std::filesystem::temp_directory_path() /
        ("vf_h3_qwen3vl_traversal_" + std::to_string(static_cast<long>(getpid())));
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream out(dir / "model.safetensors.index.json");
        out << R"({"weight_map": {"model.language_model.embed_tokens.weight": "../escape.safetensors"}})";
    }
    bool threw = false;
    try {
        (void)load_qwen3vl_weights(dir, 50);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    std::filesystem::remove_all(dir);
    check(threw, "index_shard_traversal_rejected");
}

} // namespace

int main() {
    test_truncation_bit_exact();
    test_interleaved_mrope_128();
    test_index_shard_traversal_rejected();
    return failures == 0 ? 0 : 1;
}
