// clang++ -std=c++20 -Werror tests/native_moss_text.cpp native/moss_text.cpp
#include "moss.hpp"

#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace mx = mlx::core;
using vf::Array;
using vf::Weights;

namespace {

int failures = 0;

void check(bool ok, const char* name) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", name);
        ++failures;
    } else {
        std::printf("PASS: %s\n", name);
    }
}

bool bit_equal(const Array& a, const Array& b) {
    if (a.shape() != b.shape() || a.dtype() != b.dtype()) {
        return false;
    }
    const auto ac = mx::contiguous(a);
    const auto bc = mx::contiguous(b);
    const mx::Dtype view_dt = a.dtype() == mx::float32 ? mx::uint32 : mx::uint16;
    const auto eq = mx::array_equal(mx::view(ac, view_dt), mx::view(bc, view_dt));
    mx::eval(eq);
    return eq.item<bool>();
}

Array synth_bf16(const mx::Shape& shape, int& seed, float scale = 0.02f, float offset = 0.0f) {
    return mx::astype(offset + scale * mx::random::normal(shape, mx::float32, mx::random::key(seed++)),
                      mx::bfloat16);
}

void test_should_stream_budget() {
    constexpr size_t gib = 1024ULL * 1024 * 1024;
    const size_t moss_te_bytes = static_cast<size_t>(15.63 * static_cast<double>(gib));

    check(vf::moss::should_stream_text_encoder(moss_te_bytes, 12 * gib, 16 * gib),
          "moss_te_streams_on_16g_host");
    check(vf::moss::should_stream_text_encoder(moss_te_bytes, 17 * gib, 24 * gib),
          "moss_te_streams_on_24g_host");
    check(!vf::moss::should_stream_text_encoder(moss_te_bytes, 24 * gib, 32 * gib),
          "moss_te_resident_on_32g_host");
    check(!vf::moss::should_stream_text_encoder(moss_te_bytes, 48 * gib, 64 * gib),
          "moss_te_resident_on_64g_host");
    check(!vf::moss::should_stream_text_encoder(moss_te_bytes, 0, 0),
          "moss_te_resident_when_budget_unknown");
}

void test_streaming_vs_resident_0_ulp() {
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
    std::unordered_map<std::string, Array> tensors;
    const std::string root = "model.language_model.";
    tensors.emplace(root + "embed_tokens.weight", synth_bf16({vocab, hidden}, seed, 0.1f));
    tensors.emplace(root + "norm.weight", synth_bf16({hidden}, seed, 0.05f));
    // Decoy non-language-model tensor that must be ignored by both paths.
    tensors.emplace("lm_head.weight", synth_bf16({vocab, hidden}, seed, 0.05f));

    for (int i = 0; i < 32; ++i) {
        const std::string p = root + "layers." + std::to_string(i) + ".";
        tensors.emplace(p + "input_layernorm.weight", synth_bf16({hidden}, seed, 0.05f));
        tensors.emplace(p + "post_attention_layernorm.weight", synth_bf16({hidden}, seed, 0.05f));
        if (i % 4 == 3) {
            const std::string a = p + "self_attn.";
            tensors.emplace(a + "q_proj.weight", synth_bf16({attn_q_out, hidden}, seed));
            tensors.emplace(a + "k_proj.weight", synth_bf16({attn_kv_out, hidden}, seed));
            tensors.emplace(a + "v_proj.weight", synth_bf16({attn_kv_out, hidden}, seed));
            tensors.emplace(a + "o_proj.weight", synth_bf16({hidden, attn_o_in}, seed));
            tensors.emplace(a + "q_norm.weight", synth_bf16({256}, seed, 0.05f));
            tensors.emplace(a + "k_norm.weight", synth_bf16({256}, seed, 0.05f));
        } else {
            const std::string l = p + "linear_attn.";
            tensors.emplace(l + "in_proj_qkv.weight", synth_bf16({conv_width, hidden}, seed));
            tensors.emplace(l + "in_proj_z.weight", synth_bf16({value_width, hidden}, seed));
            tensors.emplace(l + "in_proj_a.weight", synth_bf16({32, hidden}, seed));
            tensors.emplace(l + "in_proj_b.weight", synth_bf16({32, hidden}, seed));
            tensors.emplace(l + "out_proj.weight", synth_bf16({hidden, value_width}, seed));
            tensors.emplace(l + "conv1d.weight", synth_bf16({conv_width, 1, 4}, seed));
            tensors.emplace(l + "A_log", synth_bf16({32}, seed, 0.1f, -2.0f));
            tensors.emplace(l + "dt_bias", synth_bf16({32}, seed, 0.1f));
            tensors.emplace(l + "norm.weight", synth_bf16({128}, seed, 0.05f, 1.0f));
        }
        tensors.emplace(p + "mlp.gate_proj.weight", synth_bf16({mlp_dim, hidden}, seed));
        tensors.emplace(p + "mlp.up_proj.weight", synth_bf16({mlp_dim, hidden}, seed));
        tensors.emplace(p + "mlp.down_proj.weight", synth_bf16({hidden, mlp_dim}, seed));
    }

    const auto dir = std::filesystem::temp_directory_path() /
        ("vf_moss_text_stream_" + std::to_string(static_cast<long>(getpid())));
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const auto path = dir / "qwen35_9b_synth.safetensors";
    const std::unordered_map<std::string, std::string> meta = {
        {"note", "{\"model.language_model.embed_tokens.weight\":{\"dtype\":\"F32\",\"shape\":[1,1],\"data_offsets\":[0,4]}}"},
    };
    mx::save_safetensors(path.string(), tensors, meta);
    tensors.clear();
    mx::synchronize();
    mx::clear_cache();

    const std::vector<uint32_t> pos_ids = {1, 5, 12, 3, 27};
    const std::vector<uint32_t> neg_ids = {2, 8, 19};

    // Full-resident reference
    Array ref_pos(0.0f);
    Array ref_neg(0.0f);
    {
        auto [raw, meta] = mx::load_safetensors(path.string());
        (void)meta;
        Weights w;
        for (auto& [k, v] : raw) {
            if (k.starts_with(root)) {
                w.tensors.emplace(k, std::move(v));
            }
        }
        ref_pos = vf::moss::encode(w, pos_ids);
        ref_neg = vf::moss::encode(w, neg_ids);
        mx::eval(ref_pos, ref_neg);
    }
    mx::synchronize();
    mx::clear_cache();

    // 1. Single-prompt streaming
    {
        auto streamed = vf::moss::encode_streaming(path.c_str(), pos_ids);
        check(!streamed.negative.has_value() && bit_equal(streamed.positive, ref_pos),
              "moss_text_streaming_single_0_ulp");
    }

    // 2. Distinct positive + negative streaming (shared per-layer weights)
    {
        auto streamed = vf::moss::encode_streaming(path.c_str(), pos_ids, std::span<const uint32_t>(neg_ids));
        check(streamed.negative.has_value() &&
                  bit_equal(streamed.positive, ref_pos) &&
                  bit_equal(*streamed.negative, ref_neg),
              "moss_text_streaming_pair_0_ulp");
        const size_t active = mx::get_active_memory();
        // Only ref_pos, ref_neg, streamed.positive, streamed.negative should be live (< 1 MiB).
        check(active < (1u << 20), "moss_text_streaming_releases_layer_weights");
    }

    // 3. Identical positive + negative streaming
    {
        auto streamed = vf::moss::encode_streaming(path.c_str(), pos_ids, std::span<const uint32_t>(pos_ids));
        check(streamed.negative.has_value() &&
                  bit_equal(streamed.positive, ref_pos) &&
                  bit_equal(*streamed.negative, ref_pos),
              "moss_text_streaming_identical_pair_0_ulp");
    }

    // 4. Auto-selected encode_text_file (resident on 64G+ hosts, streaming on tight hosts)
    {
        auto auto_enc = vf::moss::encode_text_file(path.c_str(), pos_ids, std::span<const uint32_t>(neg_ids));
        check(auto_enc.negative.has_value() &&
                  bit_equal(auto_enc.positive, ref_pos) &&
                  bit_equal(*auto_enc.negative, ref_neg),
              "moss_text_encode_file_pair_0_ulp");
    }

    std::filesystem::remove_all(dir);
}

} // namespace

int main() {
    mx::set_default_device(mx::Device::gpu);
    test_should_stream_budget();
    test_streaming_vs_resident_0_ulp();
    mx::synchronize();
    if (failures != 0) {
        std::fprintf(stderr, "FAILED %d checks\n", failures);
        return 1;
    }
    std::printf("ALL CHECKS PASSED\n");
    return 0;
}
