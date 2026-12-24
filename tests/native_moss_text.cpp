// clang++ -std=c++20 -Werror tests/native_moss_text.cpp native/moss_text.cpp
#include "moss.hpp"

#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <optional>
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

struct ScopedEnv {
    std::string name;
    std::optional<std::string> prev;

    ScopedEnv(const char* key, const char* value) : name(key) {
        if (const char* cur = std::getenv(key)) {
            prev = std::string(cur);
        }
        if (value) {
            setenv(name.c_str(), value, 1);
        } else {
            unsetenv(name.c_str());
        }
    }

    ~ScopedEnv() {
        if (prev) {
            setenv(name.c_str(), prev->c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }

    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;
};

struct ScopedDevice {
    mx::Device prev;
    explicit ScopedDevice(mx::Device dev) : prev(mx::default_device()) {
        mx::set_default_device(dev);
    }
    ~ScopedDevice() {
        mx::set_default_device(prev);
    }
    ScopedDevice(const ScopedDevice&) = delete;
    ScopedDevice& operator=(const ScopedDevice&) = delete;
};

bool memcmp_eq(const Array& a, const Array& b) {
    if (a.shape() != b.shape() || a.dtype() != b.dtype()) {
        return false;
    }
    auto ac = mx::contiguous(a);
    auto bc = mx::contiguous(b);
    mx::eval(ac, bc);
    mx::synchronize();
    return std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
}

void test_deltanet_rms_norm_silu_gate_0_ulp_and_guards() {
    ScopedDevice gpu(mx::Device::gpu);
    auto stock_ref = [](const Array& x, const Array& z, const Array& nw, float eps) {
        return mx::fast::rms_norm(x, nw, eps) * (z * mx::sigmoid(z));
    };

    const mx::Dtype dtypes[] = {mx::bfloat16, mx::float16, mx::float32};
    for (mx::Dtype dt : dtypes) {
        for (int dim : {16, 64, 96, 128}) {
            const int rows = 11, heads = 32;
            const auto x = mx::astype(
                mx::random::normal({rows, heads, dim}, mx::float32, 0.0f, 0.8f, mx::random::key(2100 + dim)), dt);
            const auto z = mx::astype(
                mx::random::normal({rows, heads, dim}, mx::float32, 0.0f, 3.0f, mx::random::key(2200 + dim)), dt);
            const auto nw = mx::astype(
                mx::abs(mx::random::normal({dim}, mx::float32, 0.0f, 0.4f, mx::random::key(2300 + dim))) +
                    Array(0.25f, mx::float32),
                dt);
            mx::eval(x, z, nw);
            const auto ref = stock_ref(x, z, nw, 1e-6f);

            Array fused_out(0.0f);
            {
                ScopedEnv on("VESPERFORGE_MOSS_TEXT_FUSED", "1");
                vf::moss::reset_deltanet_rms_norm_silu_gate_hit_count();
                fused_out = vf::moss::deltanet_rms_norm_silu_gate(x, z, nw, 1e-6f);
                mx::eval(fused_out);
                check(vf::moss::deltanet_rms_norm_silu_gate_hit_count() == 1,
                      "moss_deltanet_rms_norm_silu_hit_plus_1");
            }
            check(memcmp_eq(fused_out, ref), "moss_deltanet_rms_norm_silu_0_ulp_vs_stock");

            {
                ScopedEnv off("VESPERFORGE_MOSS_TEXT_FUSED", "0");
                vf::moss::reset_deltanet_rms_norm_silu_gate_hit_count();
                const auto off_out = vf::moss::deltanet_rms_norm_silu_gate(x, z, nw, 1e-6f);
                mx::eval(off_out);
                check(vf::moss::deltanet_rms_norm_silu_gate_hit_count() == 0 && memcmp_eq(off_out, ref),
                      "moss_deltanet_rms_norm_silu_env_off_zero_hits_and_0_ulp");
            }
        }
    }

    // Single-row single-head D=16 boundary and qNaN sample parity.
    {
        ScopedEnv on("VESPERFORGE_MOSS_TEXT_FUSED", "1");
        const auto x1 = mx::astype(
            mx::random::normal({1, 1, 16}, mx::float32, 0.0f, 0.8f, mx::random::key(2351)), mx::bfloat16);
        const auto z1 = mx::astype(
            mx::random::normal({1, 1, 16}, mx::float32, 0.0f, 2.0f, mx::random::key(2352)), mx::bfloat16);
        const auto nw1 = mx::full({16}, 1.25f, mx::bfloat16);
        mx::eval(x1, z1, nw1);
        vf::moss::reset_deltanet_rms_norm_silu_gate_hit_count();
        const auto out1 = vf::moss::deltanet_rms_norm_silu_gate(x1, z1, nw1, 1e-6f);
        const auto ref1 = stock_ref(x1, z1, nw1, 1e-6f);
        check(vf::moss::deltanet_rms_norm_silu_gate_hit_count() == 1 && memcmp_eq(out1, ref1),
              "moss_deltanet_rms_norm_silu_1x1x16_boundary_0_ulp");

        std::vector<uint16_t> qnan_bits(static_cast<size_t>(2 * 2 * 64), 0x3f80u);
        qnan_bits[5] = 0x7fc1u;
        const auto x_qnan = mx::view(Array(qnan_bits.data(), {2, 2, 64}, mx::uint16), mx::bfloat16);
        const auto z_qnan = mx::full({2, 2, 64}, 1.0f, mx::bfloat16);
        const auto nw_q = mx::full({64}, 1.25f, mx::bfloat16);
        mx::eval(x_qnan, z_qnan, nw_q);
        vf::moss::reset_deltanet_rms_norm_silu_gate_hit_count();
        const auto out_q = vf::moss::deltanet_rms_norm_silu_gate(x_qnan, z_qnan, nw_q, 1e-6f);
        const auto ref_q = stock_ref(x_qnan, z_qnan, nw_q, 1e-6f);
        check(vf::moss::deltanet_rms_norm_silu_gate_hit_count() == 1 && memcmp_eq(out_q, ref_q),
              "moss_deltanet_rms_norm_silu_qnan_0_ulp");
    }

    // Positive weight with -0.0 input and positive z preserves exact -0.0 sign bit.
    {
        const int rows = 4, heads = 8, dim = 128;
        std::vector<uint16_t> n0(static_cast<size_t>(rows * heads * dim), 0x8000u);
        const auto x_n0 = mx::view(Array(n0.data(), {rows, heads, dim}, mx::uint16), mx::bfloat16);
        const auto z_pos = mx::full({rows, heads, dim}, 2.0f, mx::bfloat16);
        const auto pos_w = mx::full({dim}, 1.5f, mx::bfloat16);
        mx::eval(x_n0, z_pos, pos_w);

        ScopedEnv on("VESPERFORGE_MOSS_TEXT_FUSED", "1");
        vf::moss::reset_deltanet_rms_norm_silu_gate_hit_count();
        const auto fused_n0 = vf::moss::deltanet_rms_norm_silu_gate(x_n0, z_pos, pos_w, 1e-6f);
        const auto ref_n0 = stock_ref(x_n0, z_pos, pos_w, 1e-6f);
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
        check(vf::moss::deltanet_rms_norm_silu_gate_hit_count() == 1 &&
                  memcmp_eq(fused_n0, ref_n0) && has_neg0,
              "moss_deltanet_rms_norm_silu_neg0_sign_and_0_ulp");
    }

    // Lazy non-contiguous view, unsupported dim, and direct CPU negative cases inside env=1.
    {
        ScopedEnv on("VESPERFORGE_MOSS_TEXT_FUSED", "1");
        const int rows = 6, heads = 8, dim = 64;
        const auto x_ctl = mx::astype(
            mx::random::normal({rows, heads, dim}, mx::float32, 0.0f, 0.5f, mx::random::key(2400)),
            mx::bfloat16);
        const auto x_src = mx::astype(
            mx::random::normal({heads, rows, dim}, mx::float32, 0.0f, 0.5f, mx::random::key(2401)),
            mx::bfloat16);
        const auto z_ok = mx::astype(
            mx::random::normal({rows, heads, dim}, mx::float32, 0.0f, 1.0f, mx::random::key(2402)),
            mx::bfloat16);
        const auto nw = mx::ones({dim}, mx::bfloat16);
        const auto x_f32 = mx::astype(x_ctl, mx::float32);
        const auto z_f32 = mx::astype(z_ok, mx::float32);
        const auto nw_f32 = mx::ones({dim}, mx::float32);
        mx::eval(x_ctl, x_src, z_ok, nw, x_f32, z_f32, nw_f32);
        mx::synchronize();

        vf::moss::reset_deltanet_rms_norm_silu_gate_hit_count();
        const auto ctl_out = vf::moss::deltanet_rms_norm_silu_gate(x_ctl, z_ok, nw, 1e-6f);
        const auto ctl_ref = stock_ref(x_ctl, z_ok, nw, 1e-6f);
        check(vf::moss::deltanet_rms_norm_silu_gate_hit_count() == 1 && memcmp_eq(ctl_out, ctl_ref),
              "moss_deltanet_rms_norm_silu_ctl_hit_plus_1");

        const auto x_nc = mx::transpose(x_src, {1, 0, 2});
        vf::moss::reset_deltanet_rms_norm_silu_gate_hit_count();
        const auto nc_out = vf::moss::deltanet_rms_norm_silu_gate(x_nc, z_ok, nw, 1e-6f);
        const auto nc_ref = stock_ref(x_nc, z_ok, nw, 1e-6f);
        mx::eval(x_nc);
        check(vf::moss::deltanet_rms_norm_silu_gate_hit_count() == 0 && !x_nc.flags().row_contiguous &&
                  memcmp_eq(nc_out, nc_ref),
              "moss_deltanet_rms_norm_silu_lazy_nc_zero_hits_and_0_ulp");

        const auto x_small = mx::ones({rows, heads, 8}, mx::bfloat16);
        const auto z_small = mx::ones({rows, heads, 8}, mx::bfloat16);
        const auto nw_small = mx::ones({8}, mx::bfloat16);
        mx::eval(x_small, z_small, nw_small);
        vf::moss::reset_deltanet_rms_norm_silu_gate_hit_count();
        const auto small_out = vf::moss::deltanet_rms_norm_silu_gate(x_small, z_small, nw_small, 1e-6f);
        const auto small_ref = stock_ref(x_small, z_small, nw_small, 1e-6f);
        check(vf::moss::deltanet_rms_norm_silu_gate_hit_count() == 0 && memcmp_eq(small_out, small_ref),
              "moss_deltanet_rms_norm_silu_small_dim_zero_hits_and_0_ulp");

        {
            ScopedDevice cpu(mx::Device::cpu);
            vf::moss::reset_deltanet_rms_norm_silu_gate_hit_count();
            const auto cpu_bf16 = vf::moss::deltanet_rms_norm_silu_gate(x_ctl, z_ok, nw, 1e-6f);
            const auto ref_bf16 = stock_ref(x_ctl, z_ok, nw, 1e-6f);
            check(vf::moss::deltanet_rms_norm_silu_gate_hit_count() == 0 && memcmp_eq(cpu_bf16, ref_bf16),
                  "moss_deltanet_rms_norm_silu_cpu_bf16_zero_hits_and_0_ulp");

            vf::moss::reset_deltanet_rms_norm_silu_gate_hit_count();
            const auto cpu_f32 = vf::moss::deltanet_rms_norm_silu_gate(x_f32, z_f32, nw_f32, 1e-6f);
            const auto ref_f32 = stock_ref(x_f32, z_f32, nw_f32, 1e-6f);
            check(vf::moss::deltanet_rms_norm_silu_gate_hit_count() == 0 && memcmp_eq(cpu_f32, ref_f32),
                  "moss_deltanet_rms_norm_silu_cpu_f32_zero_hits_and_0_ulp");
        }
    }
}

} // namespace

int main() {
    mx::set_default_device(mx::Device::gpu);
    test_deltanet_rms_norm_silu_gate_0_ulp_and_guards();
    vf::moss::reset_deltanet_rms_norm_silu_gate_hit_count();
    test_should_stream_budget();
    test_streaming_vs_resident_0_ulp();
    check(vf::moss::deltanet_rms_norm_silu_gate_hit_count() > 0,
          "moss_deltanet_rms_norm_silu_production_path_hits");
    mx::synchronize();
    if (failures != 0) {
        std::fprintf(stderr, "FAILED %d checks\n", failures);
        return 1;
    }
    std::printf("ALL CHECKS PASSED\n");
    return 0;
}
