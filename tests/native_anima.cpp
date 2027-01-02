// Synthetic parity suite for the Anima engine (AnimaTextConditioner,
// CosmosTransformer3DModel, native MLX softmax-sink cross-attention,
// three-schema weight loader, dual-domain FP32 LoRA, and Euler / ER-SDE-3).
//
// The runner builds with -Werror and links native/image_projection.cpp,
// native/image_text_encoder.cpp and native/image_vae_qwen16.cpp.
//   python3 -B tools/run_native_tests.py --suite native_anima

#include "anima.cpp"
#include "weights_fixture.hpp"

#include <mlx/primitives.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

using namespace vf;
using namespace vf::anima;

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what);
    } else {
        std::printf("PASS %s\n", what);
    }
}

bool bit_equal_f32(const Array& a, const Array& b) {
    if (a.shape() != b.shape()) {
        return false;
    }
    const auto ac = mx::contiguous(mx::astype(a, mx::float32));
    const auto bc = mx::contiguous(mx::astype(b, mx::float32));
    mx::eval(ac, bc);
    const size_t n = ac.size();
    return std::memcmp(ac.data<float>(), bc.data<float>(), n * sizeof(float)) == 0;
}

bool bit_equal_raw(const Array& a, const Array& b) {
    if (a.shape() != b.shape() || a.dtype() != b.dtype()) {
        return false;
    }
    const auto ac = mx::contiguous(a);
    const auto bc = mx::contiguous(b);
    mx::eval(ac, bc);
    return std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
}

struct ScopedEnvVar {
    std::string name;
    bool had_prev = false;
    std::string prev;

    ScopedEnvVar(std::string key, const char* value) : name(std::move(key)) {
        if (const char* cur = std::getenv(name.c_str())) {
            had_prev = true;
            prev = cur;
        }
        if (value) {
            setenv(name.c_str(), value, 1);
        } else {
            unsetenv(name.c_str());
        }
    }

    ~ScopedEnvVar() {
        if (had_prev) {
            setenv(name.c_str(), prev.c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }
};

float max_abs_diff_f32(const Array& a, const Array& b) {
    const auto diff = mx::abs(mx::astype(a, mx::float32) - mx::astype(b, mx::float32));
    const auto m = mx::max(diff);
    mx::eval(m);
    return m.item<float>();
}

Array synth_f32(mx::Shape shape, uint32_t seed, float scale = 0.08f) {
    return mx::random::normal(shape, mx::float32, 0.0f, scale, mx::random::key(seed));
}

Array synth_bf16(mx::Shape shape, uint32_t seed, float scale = 0.08f) {
    return mx::astype(synth_f32(shape, seed, scale), mx::bfloat16);
}

Array synth_norm_f32(int dim, uint32_t seed) {
    return 1.0f + synth_f32({dim}, seed, 0.1f);
}

Array synth_norm_bf16(int dim, uint32_t seed) {
    return mx::astype(synth_norm_f32(dim, seed), mx::bfloat16);
}

std::unordered_map<std::string, Array> build_raw_conditioner(
    const ConditionerConfig& cfg, const std::string& prefix, uint32_t seed_base) {
    std::unordered_map<std::string, Array> m;
    uint32_t s = seed_base;
    const int d = cfg.hidden_size;
    const int dh = cfg.head_dim;
    const int ff = cfg.ffn_size;

    m.emplace(prefix + "embed.weight", synth_f32({cfg.vocab_size, d}, s++));
    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string b = prefix + "blocks." + std::to_string(i) + ".";
        m.emplace(b + "norm_self_attn.weight", synth_norm_f32(d, s++));
        m.emplace(b + "self_attn.q_proj.weight", synth_f32({d, d}, s++));
        m.emplace(b + "self_attn.k_proj.weight", synth_f32({d, d}, s++));
        m.emplace(b + "self_attn.v_proj.weight", synth_f32({d, d}, s++));
        m.emplace(b + "self_attn.o_proj.weight", synth_f32({d, d}, s++));
        m.emplace(b + "self_attn.q_norm.weight", synth_norm_f32(dh, s++));
        m.emplace(b + "self_attn.k_norm.weight", synth_norm_f32(dh, s++));

        m.emplace(b + "norm_cross_attn.weight", synth_norm_f32(d, s++));
        m.emplace(b + "cross_attn.q_proj.weight", synth_f32({d, d}, s++));
        m.emplace(b + "cross_attn.k_proj.weight", synth_f32({d, d}, s++));
        m.emplace(b + "cross_attn.v_proj.weight", synth_f32({d, d}, s++));
        m.emplace(b + "cross_attn.o_proj.weight", synth_f32({d, d}, s++));
        m.emplace(b + "cross_attn.q_norm.weight", synth_norm_f32(dh, s++));
        m.emplace(b + "cross_attn.k_norm.weight", synth_norm_f32(dh, s++));

        m.emplace(b + "norm_mlp.weight", synth_norm_f32(d, s++));
        m.emplace(b + "mlp.0.weight", synth_f32({ff, d}, s++));
        m.emplace(b + "mlp.0.bias", synth_f32({ff}, s++, 0.02f));
        m.emplace(b + "mlp.2.weight", synth_f32({d, ff}, s++));
        m.emplace(b + "mlp.2.bias", synth_f32({d}, s++, 0.02f));
    }
    m.emplace(prefix + "out_proj.weight", synth_f32({d, d}, s++));
    m.emplace(prefix + "out_proj.bias", synth_f32({d}, s++, 0.02f));
    m.emplace(prefix + "norm.weight", synth_norm_f32(d, s++));
    return m;
}

std::unordered_map<std::string, Array> build_raw_dit_single(
    const DitConfig& cfg, const std::string& prefix, bool bf16, bool include_pos_embedder,
    uint32_t seed_base) {
    std::unordered_map<std::string, Array> m;
    uint32_t s = seed_base;
    const int d = cfg.hidden_size;
    const int inner = cfg.num_heads * cfg.head_dim;
    const int dh = cfg.head_dim;
    const int ff = cfg.ffn_size;
    const int r = cfg.adaln_rank;
    const int patch_in = cfg.latent_channels * cfg.patch_h * cfg.patch_w + 4; // 68 cols
    const int patch_out = cfg.latent_channels * cfg.patch_h * cfg.patch_w;    // 64 cols

    auto mk = [&](mx::Shape sh) { return bf16 ? synth_bf16(sh, s++) : synth_f32(sh, s++); };
    auto mkn = [&](int n) { return bf16 ? synth_norm_bf16(n, s++) : synth_norm_f32(n, s++); };

    m.emplace(prefix + "x_embedder.proj.1.weight", mk({d, patch_in}));
    m.emplace(prefix + "t_embedder.1.linear_1.weight", mk({d, d}));
    m.emplace(prefix + "t_embedder.1.linear_2.weight", mk({3 * d, d}));
    m.emplace(prefix + "t_embedding_norm.weight", mkn(d));

    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string b = prefix + "blocks." + std::to_string(i) + ".";
        m.emplace(b + "self_attn.q_proj.weight", mk({inner, d}));
        m.emplace(b + "self_attn.k_proj.weight", mk({inner, d}));
        m.emplace(b + "self_attn.v_proj.weight", mk({inner, d}));
        m.emplace(b + "self_attn.output_proj.weight", mk({d, inner}));
        m.emplace(b + "self_attn.q_norm.weight", mkn(dh));
        m.emplace(b + "self_attn.k_norm.weight", mkn(dh));

        m.emplace(b + "cross_attn.q_proj.weight", mk({inner, d}));
        m.emplace(b + "cross_attn.k_proj.weight", mk({inner, cfg.text_dim}));
        m.emplace(b + "cross_attn.v_proj.weight", mk({inner, cfg.text_dim}));
        m.emplace(b + "cross_attn.output_proj.weight", mk({d, inner}));
        m.emplace(b + "cross_attn.q_norm.weight", mkn(dh));
        m.emplace(b + "cross_attn.k_norm.weight", mkn(dh));

        m.emplace(b + "mlp.layer1.weight", mk({ff, d}));
        m.emplace(b + "mlp.layer2.weight", mk({d, ff}));

        m.emplace(b + "adaln_modulation_self_attn.1.weight", mk({r, d}));
        m.emplace(b + "adaln_modulation_self_attn.2.weight", mk({3 * d, r}));
        m.emplace(b + "adaln_modulation_cross_attn.1.weight", mk({r, d}));
        m.emplace(b + "adaln_modulation_cross_attn.2.weight", mk({3 * d, r}));
        m.emplace(b + "adaln_modulation_mlp.1.weight", mk({r, d}));
        m.emplace(b + "adaln_modulation_mlp.2.weight", mk({3 * d, r}));
    }

    m.emplace(prefix + "final_layer.adaln_modulation.1.weight", mk({r, d}));
    m.emplace(prefix + "final_layer.adaln_modulation.2.weight", mk({2 * d, r}));
    m.emplace(prefix + "final_layer.linear.weight", mk({patch_out, d}));

    if (include_pos_embedder) {
        m.emplace(prefix + "pos_embedder.dim_spatial_range", synth_f32({21}, s++));
        m.emplace(prefix + "pos_embedder.dim_temporal_range", synth_f32({22}, s++));
        m.emplace(prefix + "pos_embedder.seq", synth_f32({256}, s++));
    }
    return m;
}

std::unordered_map<std::string, Array> remap_single_to_diffusers_dit(
    const std::unordered_map<std::string, Array>& single, const std::string& prefix, int num_layers) {
    std::unordered_map<std::string, Array> d;
    auto mv = [&](const std::string& src, const std::string& dst) {
        d.emplace(dst, single.at(prefix + src));
    };
    mv("x_embedder.proj.1.weight", "patch_embed.proj.weight");
    mv("t_embedder.1.linear_1.weight", "time_embed.t_embedder.linear_1.weight");
    mv("t_embedder.1.linear_2.weight", "time_embed.t_embedder.linear_2.weight");
    mv("t_embedding_norm.weight", "time_embed.norm.weight");
    mv("final_layer.adaln_modulation.1.weight", "norm_out.linear_1.weight");
    mv("final_layer.adaln_modulation.2.weight", "norm_out.linear_2.weight");
    mv("final_layer.linear.weight", "proj_out.weight");
    for (int i = 0; i < num_layers; ++i) {
        const std::string sb = "blocks." + std::to_string(i) + ".";
        const std::string db = "transformer_blocks." + std::to_string(i) + ".";
        mv(sb + "self_attn.q_proj.weight", db + "attn1.to_q.weight");
        mv(sb + "self_attn.k_proj.weight", db + "attn1.to_k.weight");
        mv(sb + "self_attn.v_proj.weight", db + "attn1.to_v.weight");
        mv(sb + "self_attn.output_proj.weight", db + "attn1.to_out.0.weight");
        mv(sb + "self_attn.q_norm.weight", db + "attn1.norm_q.weight");
        mv(sb + "self_attn.k_norm.weight", db + "attn1.norm_k.weight");

        mv(sb + "cross_attn.q_proj.weight", db + "attn2.to_q.weight");
        mv(sb + "cross_attn.k_proj.weight", db + "attn2.to_k.weight");
        mv(sb + "cross_attn.v_proj.weight", db + "attn2.to_v.weight");
        mv(sb + "cross_attn.output_proj.weight", db + "attn2.to_out.0.weight");
        mv(sb + "cross_attn.q_norm.weight", db + "attn2.norm_q.weight");
        mv(sb + "cross_attn.k_norm.weight", db + "attn2.norm_k.weight");

        mv(sb + "mlp.layer1.weight", db + "ff.net.0.proj.weight");
        mv(sb + "mlp.layer2.weight", db + "ff.net.2.weight");

        mv(sb + "adaln_modulation_self_attn.1.weight", db + "norm1.linear_1.weight");
        mv(sb + "adaln_modulation_self_attn.2.weight", db + "norm1.linear_2.weight");
        mv(sb + "adaln_modulation_cross_attn.1.weight", db + "norm2.linear_1.weight");
        mv(sb + "adaln_modulation_cross_attn.2.weight", db + "norm2.linear_2.weight");
        mv(sb + "adaln_modulation_mlp.1.weight", db + "norm3.linear_1.weight");
        mv(sb + "adaln_modulation_mlp.2.weight", db + "norm3.linear_2.weight");
    }
    return d;
}

void test_conditioner_dual_rope_exact_gelu_and_empty_prompt() {
    ConditionerConfig cfg;
    cfg.num_layers = 2;
    cfg.hidden_size = 64;
    cfg.num_heads = 2;
    cfg.head_dim = 32;
    cfg.ffn_size = 128;
    cfg.vocab_size = 64;

    auto raw = build_raw_conditioner(cfg, "net.llm_adapter.", 100);
    Weights w;
    ConditionerConfig inferred{};
    normalize_anima_tensors(raw, nullptr, &w, nullptr, &inferred);
    check(inferred.num_layers == 2 && inferred.hidden_size == 64 &&
              inferred.num_heads == 2 && inferred.head_dim == 32 &&
              inferred.ffn_size == 128 && inferred.vocab_size == 64,
          "conditioner_dynamic_config_inference_2L");

    // Verify exact erf GELU against scalar std::erf
    const Array gx({-2.0f, -0.5f, 0.0f, 0.75f, 1.5f});
    const Array gy = exact_gelu(gx);
    mx::eval(gy);
    bool gelu_ok = true;
    const float* gp = gy.data<float>();
    const float xs[5] = {-2.0f, -0.5f, 0.0f, 0.75f, 1.5f};
    for (int i = 0; i < 5; ++i) {
        const float ref = 0.5f * xs[i] * (1.0f + std::erff(xs[i] * 0.70710678118654752440f));
        if (std::fabs(gp[i] - ref) > 1e-6f) {
            gelu_ok = false;
        }
    }
    check(gelu_ok, "exact_erf_gelu_matches_scalar_erf");

    // Verify 1D RoPE changes K positions (reversing Qwen hidden rows changes conditioner output)
    const Array qwen_h = synth_f32({4, 64}, 199, 0.5f);
    const std::vector<int32_t> qmask = {1, 1, 1, 1};
    const std::vector<uint32_t> t5_ids = {5, 9, 1};
    const std::vector<int32_t> t5_mask = {1, 1, 1};
    const Array out_fwd = run_conditioner(w, qwen_h, qmask, t5_ids, t5_mask, inferred);

    // Reverse Qwen sequence rows: if K had no 1D RoPE, cross-attention would be
    // permutation-invariant in K/V! With K 1D RoPE, reversing K/V must change output.
    const Array rev_idx({3, 2, 1, 0}, {4}, mx::int32);
    const Array qwen_rev = mx::take(qwen_h, rev_idx, 0);
    const Array out_rev = run_conditioner(w, qwen_rev, qmask, t5_ids, t5_mask, inferred);
    mx::eval(out_fwd, out_rev);
    check(max_abs_diff_f32(out_fwd, out_rev) > 1e-4f,
          "conditioner_cross_attn_applies_1d_rope_to_k");

    // Empty prompt boundary: qwen_ids=[0], qwen_mask=[0], t5_ids=[1], t5_mask=[1]
    const Array qwen_empty = synth_f32({1, 64}, 205, 0.5f);
    const std::vector<int32_t> qmask_empty = {0};
    const std::vector<uint32_t> t5_empty = {1};
    const std::vector<int32_t> t5_mask_empty = {1};
    const Array out_empty = run_conditioner(w, qwen_empty, qmask_empty, t5_empty, t5_mask_empty, inferred);
    const auto fin = mx::all(mx::isfinite(out_empty));
    mx::eval(out_empty, fin);
    check(fin.item<bool>() && out_empty.shape(0) == 1 && out_empty.shape(1) == 64,
          "conditioner_empty_prompt_finite_no_nan");
}

void test_patchify_68_to_64_and_asymmetric_unpatchify() {
    // 1. 68->64 patchify slicing 0-ULP vs explicit 17th zero channel
    const Array lat = synth_f32({1, 16, 6, 10}, 300, 0.4f); // 3x5 patch grid
    const Array w68 = synth_f32({64, 68}, 301, 0.2f);
    const Array w64 = mx::slice(w68, {0, 0}, {64, 64});

    const Array p64 = patchify_latent_64(lat, 2, 2);
    const Array y_sliced = mx::matmul(p64, mx::transpose(w64));

    const Array zero_ch = mx::zeros({1, 1, 6, 10}, mx::float32);
    const Array lat17 = mx::concatenate({lat, zero_ch}, 1);
    const Array p68 = patchify_latent_64(lat17, 2, 2);
    const Array y_full = mx::matmul(p68, mx::transpose(w68));
    check(max_abs_diff_f32(y_sliced, y_full) <= 1e-6f, "patchify_68_to_64_matches_full_17ch");

    // 2. Asymmetric unpatchify (p_h, p_w, p_t, c) on non-square 3x5 grid
    const int c = 16;
    const int hp = 3;
    const int wp = 5;
    const int lat_h = hp * 2;
    const int lat_w = wp * 2;
    std::vector<float> tok_data(static_cast<size_t>(hp * wp * 4 * c));
    for (int py = 0; py < hp; ++py) {
        for (int px = 0; px < wp; ++px) {
            const int row = py * wp + px;
            for (int ph = 0; ph < 2; ++ph) {
                for (int pw = 0; pw < 2; ++pw) {
                    for (int ch = 0; ch < c; ++ch) {
                        const int col = ((ph * 2 + pw) * c) + ch;
                        const float sentinel = static_cast<float>(
                            ch * 10000 + (py * 2 + ph) * 100 + (px * 2 + pw));
                        tok_data[static_cast<size_t>(row * 64 + col)] = sentinel;
                    }
                }
            }
        }
    }
    const Array tokens(tok_data.data(), {hp * wp, 64}, mx::float32);
    const Array unp = unpatchify_latent_asymmetric(tokens, c, lat_h, lat_w, 2, 2);
    mx::eval(unp);
    const float* up = unp.data<float>();
    bool exact_ok = true;
    for (int ch = 0; ch < c; ++ch) {
        for (int y = 0; y < lat_h; ++y) {
            for (int x = 0; x < lat_w; ++x) {
                const float expected = static_cast<float>(ch * 10000 + y * 100 + x);
                const float got = up[static_cast<size_t>((ch * lat_h + y) * lat_w + x)];
                if (got != expected) {
                    exact_ok = false;
                }
            }
        }
    }
    check(exact_ok, "asymmetric_unpatchify_3x5_exact_0ulp");

    // Verify symmetric (c, p_h, p_w) unpacking disagrees on the same tokens
    auto sym = mx::reshape(tokens, {hp, wp, c, 2, 2});
    sym = mx::reshape(mx::transpose(sym, {2, 0, 3, 1, 4}), {1, c, lat_h, lat_w});
    check(max_abs_diff_f32(unp, sym) > 100.0f, "asymmetric_unpatchify_differs_from_symmetric");
}

void test_3d_ntk_rope_fp32_and_temporal_skip() {
    DitConfig cfg;
    cfg.head_dim = 128; // d_t=44, d_h=42, d_w=42
    cfg.num_heads = 2;
    const int hp = 3;
    const int wp = 5;
    const auto rope = build_3d_ntk_rope(hp, wp, cfg);
    check(rope.half_t == 22 && rope.half_spatial == 42, "rope_3d_ntk_splits_44_42_42");

    const Array x = synth_f32({hp * wp, 2, 128}, 400, 0.5f);
    const Array y = apply_3d_ntk_rope_fp32(x, rope);
    mx::eval(x, y);

    const float* xp = x.data<float>();
    const float* yp = y.data<float>();
    const double theta_h = 10000.0 * std::pow(4.0, 42.0 / 40.0);
    bool temporal_identity = true;
    float max_spatial_err = 0.0f;

    for (int ph = 0; ph < hp; ++ph) {
        for (int pw = 0; pw < wp; ++pw) {
            const int tok = ph * wp + pw;
            for (int hd = 0; hd < 2; ++hd) {
                const size_t base = static_cast<size_t>((tok * 2 + hd) * 128);
                // First 22 channels in each half (44/128 total) must be bit-identical
                for (int k = 0; k < 22; ++k) {
                    if (yp[base + k] != xp[base + k] || yp[base + 64 + k] != xp[base + 64 + k]) {
                        temporal_identity = false;
                    }
                }
                for (int m = 0; m < 21; ++m) {
                    const double omega = std::pow(theta_h, -2.0 * m / 42.0);
                    const double ah = ph * omega;
                    const float ch = static_cast<float>(std::cos(ah));
                    const float sh = static_cast<float>(std::sin(ah));
                    const float u1 = xp[base + 22 + m];
                    const float u2 = xp[base + 64 + 22 + m];
                    max_spatial_err = std::max(max_spatial_err, std::fabs(yp[base + 22 + m] - (u1 * ch - u2 * sh)));
                    max_spatial_err = std::max(max_spatial_err, std::fabs(yp[base + 64 + 22 + m] - (u2 * ch + u1 * sh)));

                    const double aw = pw * omega;
                    const float cw = static_cast<float>(std::cos(aw));
                    const float sw = static_cast<float>(std::sin(aw));
                    const float v1 = xp[base + 43 + m];
                    const float v2 = xp[base + 64 + 43 + m];
                    max_spatial_err = std::max(max_spatial_err, std::fabs(yp[base + 43 + m] - (v1 * cw - v2 * sw)));
                    max_spatial_err = std::max(max_spatial_err, std::fabs(yp[base + 64 + 43 + m] - (v2 * cw + v1 * sw)));
                }
            }
        }
    }
    check(temporal_identity, "rope_3d_ntk_temporal_44_dims_0ulp_identity");
    check(max_spatial_err <= 1e-6f, "rope_3d_ntk_spatial_84_dims_matches_fp64_ref");
}

void test_three_schemas_dynamic_layers_and_pos_embedder_whitelist() {
    // Test 2L and 3L dynamic inference + pos_embedder.* whitelist + unknown key fail-closed
    for (int layers : {2, 3}) {
        DitConfig cfg;
        cfg.num_layers = layers;
        cfg.hidden_size = 64;
        cfg.num_heads = 2;
        cfg.head_dim = 32;
        cfg.text_dim = 32;
        cfg.ffn_size = 128;
        cfg.adaln_rank = 16;
        cfg.context_pad_len = 64;

        auto raw_net = build_raw_dit_single(cfg, "net.", false, true, 500 + static_cast<uint32_t>(layers * 100));
        auto raw_mdm = build_raw_dit_single(cfg, "model.diffusion_model.", false, true,
                                            500 + static_cast<uint32_t>(layers * 100));
        auto raw_diff = remap_single_to_diffusers_dit(raw_net, "net.", layers);

        Weights w_net, w_mdm, w_diff;
        DitConfig c_net{}, c_mdm{}, c_diff{};
        c_net.context_pad_len = 64;
        c_mdm.context_pad_len = 64;
        c_diff.context_pad_len = 64;

        normalize_anima_tensors(raw_net, &w_net, nullptr, &c_net, nullptr);
        normalize_anima_tensors(raw_mdm, &w_mdm, nullptr, &c_mdm, nullptr);
        normalize_anima_tensors(raw_diff, &w_diff, nullptr, &c_diff, nullptr);

        check(c_net.num_layers == layers && c_mdm.num_layers == layers && c_diff.num_layers == layers,
              layers == 2 ? "dit_dynamic_layers_2L_pos_embedder_whitelist"
                          : "dit_dynamic_layers_3L_pos_embedder_whitelist");

        const Array lat = synth_f32({1, 16, 4, 6}, 600, 0.3f);
        const Array ctx = synth_f32({7, 32}, 601, 0.3f);
        const auto rope = build_3d_ntk_rope(2, 3, c_net);

        const auto kv_net = precompute_cross_kv(w_net, ctx, c_net, true);
        const auto kv_mdm = precompute_cross_kv(w_mdm, ctx, c_mdm, true);
        const auto kv_diff = precompute_cross_kv(w_diff, ctx, c_diff, true);

        const auto v_net = dit_forward_step(w_net, lat, kv_net, rope, 0.75f, c_net);
        const auto v_mdm = dit_forward_step(w_mdm, lat, kv_mdm, rope, 0.75f, c_mdm);
        const auto v_diff = dit_forward_step(w_diff, lat, kv_diff, rope, 0.75f, c_diff);

        check(bit_equal_f32(v_net, v_mdm) && bit_equal_f32(v_net, v_diff),
              layers == 2 ? "three_schemas_equivalence_0ulp_2L"
                          : "three_schemas_equivalence_0ulp_3L");

        if (layers == 2) {
            // Cross-KV reuse and paired CFG shared t_lora/e_t 0-ULP
            const Array ctx2 = synth_f32({1, 32}, 602, 0.3f);
            const auto kv2 = precompute_cross_kv(w_net, ctx2, c_net, true);
            const auto v_uncond = dit_forward_step(w_net, lat, kv2, rope, 0.75f, c_net);
            const auto [p_cond, p_uncond] = dit_forward_pair(w_net, lat, kv_net, kv2, rope, 0.75f, c_net);
            check(bit_equal_f32(v_net, p_cond) && bit_equal_f32(v_uncond, p_uncond),
                  "paired_cfg_shared_timestep_0ulp");

            // Non-affine LayerNorm vs RMSNorm check: adding a large constant offset
            // to LayerNorm input is invariant after mean subtraction, whereas RMSNorm is not.
            const Array probe = synth_f32({4, 64}, 603, 0.2f);
            const Array ln0 = mx::fast::layer_norm(probe, std::nullopt, std::nullopt, 1e-6f);
            const Array ln_shift = mx::fast::layer_norm(probe + Array(50.0f), std::nullopt, std::nullopt, 1e-6f);
            const Array rms0 = mx::fast::rms_norm(probe, mx::ones({64}, mx::float32), 1e-6f);
            const Array rms_shift = mx::fast::rms_norm(probe + Array(50.0f), mx::ones({64}, mx::float32), 1e-6f);
            check(max_abs_diff_f32(ln0, ln_shift) < 1e-4f && max_abs_diff_f32(rms0, rms_shift) > 0.5f,
                  "layernorm_mean_subtraction_vs_rmsnorm");

            // Fail-closed on unknown key
            raw_net.emplace("net.unexpected_tensor.weight", synth_f32({4, 4}, 604));
            bool rejected = false;
            try {
                Weights bad;
                normalize_anima_tensors(raw_net, &bad, nullptr, nullptr, nullptr);
            } catch (const std::runtime_error&) {
                rejected = true;
            }
            check(rejected, "unknown_tensor_key_fail_closed");
        }
    }
}

void test_mlx_sinks_vs_explicit_zero_pad() {
    auto run_case = [](bool bf16, int t_valid, bool adversarial_neg, const char* label) {
        DitConfig cfg;
        cfg.num_layers = 2;
        cfg.hidden_size = 64;
        cfg.num_heads = 2;
        cfg.head_dim = 32;
        cfg.text_dim = 32;
        cfg.ffn_size = 128;
        cfg.adaln_rank = 16;
        cfg.context_pad_len = 512;

        auto raw = build_raw_dit_single(cfg, "net.", bf16, false, 700 + static_cast<uint32_t>(t_valid));
        Weights w;
        DitConfig inferred{};
        inferred.context_pad_len = 512;
        normalize_anima_tensors(raw, &w, nullptr, &inferred, nullptr);

        const Array lat = synth_f32({1, 16, 4, 4}, 750, 0.3f);
        Array ctx = synth_f32({t_valid, 32}, 751, 0.4f);
        if (adversarial_neg) {
            ctx = -mx::abs(ctx) - Array(2.0f, mx::float32);
        }
        const auto rope = build_3d_ntk_rope(2, 2, inferred);

        const auto kv_sink = precompute_cross_kv(w, ctx, inferred, true);
        const auto kv_full = precompute_cross_kv(w, ctx, inferred, false);

        const auto v_sink = dit_forward_step(w, lat, kv_sink, rope, 0.5f, inferred);
        const auto v_full = dit_forward_step(w, lat, kv_full, rope, 0.5f, inferred);

        const float diff = max_abs_diff_f32(v_sink, v_full);
        // On M5 NAX GPUs with default MLX_ENABLE_TF32=1, L_kv=1 dispatches to
        // FP32 sdpa_vector while L_kv=512 dispatches to TF32 NAX FlashAttention
        // (~2.5e-4 cross-precision delta). Under MLX_ENABLE_TF32=0 both paths
        // stay IEEE FP32 within 1e-5.
        const char* tf32_env = std::getenv("MLX_ENABLE_TF32");
        const bool tf32_disabled = tf32_env && std::strcmp(tf32_env, "0") == 0;
        const float tol = bf16 ? 1e-2f : ((t_valid < 16 && !tf32_disabled) ? 5e-4f : 1e-5f);
        const bool ok = std::isfinite(diff) && diff <= tol;
        if (!ok) {
            std::printf("  [detail] %s diff=%.6e tol=%.6e\n", label, diff, tol);
        }
        check(ok, label);
    };

    run_case(false, 1, false, "mlx_sinks_fp32_T1_Npad511");
    run_case(false, 37, false, "mlx_sinks_fp32_T37_Npad475");
    run_case(false, 511, false, "mlx_sinks_fp32_T511_Npad1");
    run_case(false, 512, true, "mlx_sinks_fp32_T512_Npad0_adversarial_neg");
    run_case(true, 1, false, "mlx_sinks_bf16_T1_Npad511");
    run_case(true, 37, false, "mlx_sinks_bf16_T37_Npad475");
    run_case(true, 512, true, "mlx_sinks_bf16_T512_Npad0_adversarial_neg");
}

void test_dual_domain_lora_and_fail_closed() {
    DitConfig dcfg;
    dcfg.num_layers = 2;
    dcfg.hidden_size = 64;
    dcfg.num_heads = 2;
    dcfg.head_dim = 32;
    dcfg.text_dim = 32;
    dcfg.ffn_size = 128;
    dcfg.adaln_rank = 16;

    ConditionerConfig ccfg;
    ccfg.num_layers = 2;
    ccfg.hidden_size = 32;
    ccfg.num_heads = 2;
    ccfg.head_dim = 16;
    ccfg.ffn_size = 64;
    ccfg.vocab_size = 32;

    auto raw_dit = build_raw_dit_single(dcfg, "net.", false, false, 800);
    auto raw_cond = build_raw_conditioner(ccfg, "net.llm_adapter.", 850);

    Weights w_dit, w_cond;
    normalize_anima_tensors(raw_dit, &w_dit, nullptr, &dcfg, nullptr);
    normalize_anima_tensors(raw_cond, nullptr, &w_cond, nullptr, &ccfg);

    const Array orig_q = w_dit.get("blocks.0.self_attn.q_proj.weight");
    const Array orig_adaln = w_dit.get("blocks.0.adaln_modulation_self_attn.1.weight");
    const Array orig_patch = w_dit.get("x_embedder.proj.1.weight");
    const Array orig_cond_q = w_cond.get("llm_adapter.blocks.0.self_attn.q_proj.weight");

    // Dual-domain LoRA: DiT q_proj (lora_A/B, no .alpha -> alpha=rank=4),
    // DiT adaln (lora_down/up, explicit .alpha=8.0),
    // DiT patch 68->64 slicing, and llm_adapter q_proj (lora_A/B, no .alpha -> alpha=rank=4).
    const Array a_q = synth_f32({4, 64}, 900);
    const Array b_q = synth_f32({64, 4}, 901);
    const Array a_adaln = synth_f32({4, 64}, 902);
    const Array b_adaln = synth_f32({16, 4}, 903);
    const Array a_patch68 = synth_f32({4, 68}, 904);
    const Array b_patch = synth_f32({64, 4}, 905);
    const Array a_cq = synth_f32({4, 32}, 906);
    const Array b_cq = synth_f32({32, 4}, 907);

    std::unordered_map<std::string, Array> lora;
    lora.emplace("diffusion_model.blocks.0.self_attn.q_proj.lora_A.weight", a_q);
    lora.emplace("diffusion_model.blocks.0.self_attn.q_proj.lora_B.weight", b_q);
    lora.emplace("diffusion_model.blocks.0.adaln_modulation_self_attn.1.lora_down.weight", a_adaln);
    lora.emplace("diffusion_model.blocks.0.adaln_modulation_self_attn.1.lora_up.weight", b_adaln);
    lora.emplace("diffusion_model.blocks.0.adaln_modulation_self_attn.1.alpha", Array(8.0f));
    lora.emplace("diffusion_model.x_embedder.proj.1.lora_A.weight", a_patch68);
    lora.emplace("diffusion_model.x_embedder.proj.1.lora_B.weight", b_patch);
    lora.emplace("diffusion_model.llm_adapter.blocks.0.self_attn.q_proj.lora_A.weight", a_cq);
    lora.emplace("diffusion_model.llm_adapter.blocks.0.self_attn.q_proj.lora_B.weight", b_cq);

    const float scale = 0.75f;
    apply_lora_tensors(w_dit, lora, scale, LoraDomain::Dit);
    apply_lora_tensors(w_cond, lora, scale, LoraDomain::LlmAdapter);

    // Default alpha = rank -> scale * (4 / 4) = 0.75
    const Array ref_q = orig_q + Array(scale) * mx::matmul(b_q, a_q);
    // Explicit alpha = 8, rank = 4 -> scale * (8 / 4) = 1.5
    const Array ref_adaln = orig_adaln + Array(scale * 2.0f) * mx::matmul(b_adaln, a_adaln);
    const Array ref_patch = orig_patch + Array(scale) * mx::matmul(b_patch, mx::slice(a_patch68, {0, 0}, {4, 64}));
    const Array ref_cq = orig_cond_q + Array(scale) * mx::matmul(b_cq, a_cq);

    check(max_abs_diff_f32(w_dit.get("blocks.0.self_attn.q_proj.weight"), ref_q) <= 1e-6f,
          "lora_dit_default_alpha_equals_rank");
    check(max_abs_diff_f32(w_dit.get("blocks.0.adaln_modulation_self_attn.1.weight"), ref_adaln) <= 1e-6f,
          "lora_dit_explicit_alpha_down_up");
    check(max_abs_diff_f32(w_dit.get("x_embedder.proj.1.weight"), ref_patch) <= 1e-6f,
          "lora_dit_patchify_68_to_64_slice");
    check(max_abs_diff_f32(w_cond.get("llm_adapter.blocks.0.self_attn.q_proj.weight"), ref_cq) <= 1e-6f,
          "lora_llm_adapter_domain_merge");

    // Fail-closed on unknown key and LyCORIS LoKr
    bool rejected_unknown = false;
    try {
        std::unordered_map<std::string, Array> bad = lora;
        bad.emplace("diffusion_model.blocks.0.nonexistent.lora_A.weight", a_q);
        apply_lora_tensors(w_dit, bad, 1.0f, LoraDomain::Dit);
    } catch (const std::runtime_error&) {
        rejected_unknown = true;
    }
    check(rejected_unknown, "lora_unknown_key_fail_closed");

    bool rejected_lokr = false;
    try {
        std::unordered_map<std::string, Array> bad;
        bad.emplace("diffusion_model.blocks.0.self_attn.q_proj.lokr_w1", synth_f32({8, 8}, 908));
        apply_lora_tensors(w_dit, bad, 1.0f, LoraDomain::Dit);
    } catch (const std::runtime_error&) {
        rejected_lokr = true;
    }
    check(rejected_lokr, "lora_lokr_fail_closed");
}

void test_euler_and_er_sde3_samplers() {
    const Array x = synth_f32({1, 16, 4, 4}, 950, 1.0f);
    const Array v = synth_f32({1, 16, 4, 4}, 951, 0.5f);
    const Array e1 = euler_step(x, v, 0.8f, 0.6f);
    const Array e2 = euler_step(x, v, 0.8f, 0.6f);
    const Array e_ref = x + Array(-0.2f, mx::float32) * v;
    check(bit_equal_f32(e1, e2) && max_abs_diff_f32(e1, e_ref) <= 1e-6f,
          "euler_step_deterministic_and_exact");

    const Array d0 = x - Array(0.8f, mx::float32) * v;
    const Array d1 = synth_f32({1, 16, 4, 4}, 952, 0.4f);
    const Array d2 = synth_f32({1, 16, 4, 4}, 953, 0.3f);
    const ErSde3StepCoeffs coeffs{0.75f, 0.35f, -0.15f, 0.05f, 0.0f};
    const Array s1 = er_sde3_step(x, d0, d1, d2, coeffs);
    const Array s2 = er_sde3_step(x, d0, d1, d2, coeffs);
    const Array s_ref = Array(0.75f) * x + Array(0.35f) * d0 + Array(-0.15f) * d1 + Array(0.05f) * d2;
    check(bit_equal_f32(s1, s2) && max_abs_diff_f32(s1, s_ref) <= 1e-6f,
          "er_sde3_step_deterministic_and_exact");

    const Array z = synth_f32({1, 16, 4, 4}, 954, 1.0f);
    const ErSde3StepCoeffs stoch{0.75f, 0.35f, -0.15f, 0.05f, 0.42f};
    const Array st1 = er_sde3_step(x, d0, d1, d2, stoch, z);
    const Array st2 = er_sde3_step(x, d0, d1, d2, stoch, z);
    const Array st_ref = s_ref + Array(0.42f) * z;
    check(bit_equal_f32(st1, st2) && max_abs_diff_f32(st1, st_ref) <= 1e-6f,
          "er_sde3_step_with_stochastic_noise_deterministic_and_exact");
}

void test_standalone_diffusers_text_conditioner_without_prefix() {
    ConditionerConfig cfg{};
    cfg.num_layers = 2;
    cfg.vocab_size = 128;
    cfg.hidden_size = 32;
    cfg.num_heads = 4;
    cfg.head_dim = 8;
    cfg.ffn_size = 64;

    const auto prefixed_raw = build_raw_conditioner(cfg, "llm_adapter.", 1200);
    const auto bare_raw = build_raw_conditioner(cfg, "", 1200);

    Weights w_prefixed, w_bare;
    ConditionerConfig c_prefixed{}, c_bare{};
    normalize_anima_tensors(prefixed_raw, nullptr, &w_prefixed, nullptr, &c_prefixed);
    normalize_anima_tensors(bare_raw, nullptr, &w_bare, nullptr, &c_bare);

    check(w_bare.tensors.size() == w_prefixed.tensors.size() &&
              w_bare.has("llm_adapter.blocks.0.self_attn.q_proj.weight") &&
              c_bare.num_layers == 2 && c_bare.hidden_size == 32,
          "standalone_diffusers_conditioner_preserves_blocks_without_dit_collision");

    const Array qwen_h = synth_f32({5, 32}, 1250);
    const std::vector<int32_t> q_mask{1, 1, 1, 1, 1};
    const std::vector<uint32_t> t_ids{7, 19, 1};
    const std::vector<int32_t> t_mask{1, 1, 1};
    const Array y_prefixed = run_conditioner(w_prefixed, qwen_h, q_mask, t_ids, t_mask, c_prefixed);
    const Array y_bare = run_conditioner(w_bare, qwen_h, q_mask, t_ids, t_mask, c_bare);
    check(bit_equal_f32(y_prefixed, y_bare),
          "standalone_diffusers_conditioner_0ulp_matches_prefixed");

    bool dit_rejected = false;
    try {
        Weights dit_only;
        DitConfig dc{};
        normalize_anima_tensors(bare_raw, &dit_only, nullptr, &dc, nullptr);
    } catch (const std::runtime_error&) {
        dit_rejected = true;
    }
    check(dit_rejected, "standalone_diffusers_conditioner_rejected_as_dit");
}

void quantize_convrot_entry(std::unordered_map<std::string, Array>& raw,
                            const std::string& weight_key, bool with_per_row) {
    const Array wf = mx::astype(raw.at(weight_key), mx::float32);
    const Array w_rot = vf::image_proj::apply_conference_h256(wf);
    const Array amax = mx::max(mx::abs(w_rot), -1, true);
    const Array scale = mx::maximum(amax / Array(127.0f, mx::float32), Array(1e-12f, mx::float32));
    const Array q = mx::astype(
        mx::clip(mx::round(w_rot / scale), Array(-127.0f, mx::float32), Array(127.0f, mx::float32)),
        mx::int8);
    mx::eval(q, scale);

    const std::string prefix = weight_key.substr(0, weight_key.size() - 7);
    const std::string json = with_per_row
        ? R"({"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256, "per_row": true})"
        : R"({"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256})";
    std::vector<uint8_t> bytes(json.begin(), json.end());
    Array cq(bytes.data(), {static_cast<int>(bytes.size())}, mx::uint8);
    mx::eval(cq);

    raw.insert_or_assign(weight_key, q);
    raw.insert_or_assign(prefix + ".weight_scale", scale);
    raw.insert_or_assign(prefix + ".comfy_quant", cq);
}

size_t weight_bytes(const Weights& w) {
    size_t bytes = 0;
    for (const auto& [name, tensor] : w.tensors) {
        bytes += tensor.nbytes();
    }
    return bytes;
}

bool is_timestep_tensor(const std::string& name) {
    return name.starts_with("t_embed") || name.find("adaln_modulation") != std::string::npos;
}

// Precomputed step modulation must match per-step evaluation bit for bit, drop every timestep and
// AdaLN tensor, and lower the memory held between steps by the size of those tensors less the table.
void test_precomputed_step_modulation() {
    const std::vector<float> sigmas{1.0f, 0.83f, 0.6f, 0.37f, 0.11f};
    for (const bool bf16 : {true, false}) {
        DitConfig cfg;
        cfg.num_layers = 4;
        cfg.hidden_size = 512;
        cfg.num_heads = 4;
        cfg.head_dim = 128;
        cfg.text_dim = 256;
        cfg.ffn_size = 1024;
        cfg.adaln_rank = 256;
        cfg.context_pad_len = 16;
        auto raw = build_raw_dit_single(cfg, "net.", bf16, false, 7100);
        Weights w;
        DitConfig inferred{};
        normalize_anima_tensors(raw, &w, nullptr, &inferred, nullptr);
        raw.clear();
        inferred.context_pad_len = cfg.context_pad_len;
        for (auto& [name, tensor] : w.tensors) {
            mx::eval(tensor);
        }
        const Array latent = synth_f32({1, 16, 16, 24}, 7200, 0.35f);
        const auto rope = build_3d_ntk_rope(8, 12, inferred);
        const auto cond_kv = precompute_cross_kv(w, synth_f32({6, cfg.text_dim}, 7201, 0.25f), inferred, true);
        const auto uncond_kv = precompute_cross_kv(w, synth_f32({3, cfg.text_dim}, 7202, 0.25f), inferred, true);
        mx::eval(latent, rope.cos, rope.sin);

        auto step_outputs = [&](size_t k, const std::vector<StepModulation>* table) {
            auto [cond, uncond] = table
                ? dit_forward_pair_modulated(w, latent, cond_kv, uncond_kv, rope, (*table)[k], inferred)
                : dit_forward_pair(w, latent, cond_kv, uncond_kv, rope, sigmas[k], inferred);
            mx::eval(cond, uncond);
            mx::synchronize();
            return std::pair{cond, uncond};
        };
        auto all_steps = [&](const std::vector<StepModulation>* table) {
            std::vector<std::pair<Array, Array>> out;
            for (size_t k = 0; k < sigmas.size(); ++k) {
                out.push_back(step_outputs(k, table));
            }
            return out;
        };
        auto memory_of = [&](const std::vector<StepModulation>* table) {
            (void)step_outputs(0, table);
            mx::synchronize();
            mx::clear_cache();
            const size_t held = mx::get_active_memory();
            mx::reset_peak_memory();
            (void)step_outputs(1, table);
            return std::pair{held, mx::get_peak_memory()};
        };

        const auto reference = all_steps(nullptr);
        const auto [reference_held, reference_peak] = memory_of(nullptr);
        const size_t full_bytes = weight_bytes(w);
        AnimaLoraBypasses no_bypasses;

        // The first step count whose table is not smaller than the projections keeps the per-step route.
        {
            const auto dtype = bf16 ? mx::bfloat16 : mx::float32;
            const size_t projections = adaln_projection_bytes(w);
            const size_t per_step = step_modulation_bytes(1, inferred, dtype);
            const size_t limit = (projections + per_step - 1) / per_step;
            auto kept = vf::test::make_weights_variant(w);
            auto dropped = vf::test::make_weights_variant(w);
            const std::vector<float> many(limit, 0.5f);
            check(limit > 50 && precompute_step_modulations(kept, many, inferred, no_bypasses).empty() &&
                      kept.tensors.size() == w.tensors.size() &&
                      precompute_step_modulations(dropped, std::span(many).first(limit - 1), inferred, no_bypasses)
                              .size() == limit - 1 &&
                      dropped.tensors.size() < w.tensors.size(),
                  "anima_step_modulation_keeps_projections_when_table_is_not_smaller");
        }
        mx::clear_cache();

        const auto table = precompute_step_modulations(w, sigmas, inferred, no_bypasses);
        const size_t dropped = full_bytes - weight_bytes(w);
        const bool none_left = std::none_of(w.tensors.begin(), w.tensors.end(), [](const auto& entry) {
            return is_timestep_tensor(entry.first);
        });
        check(table.size() == sigmas.size() && dropped > 0 && none_left,
              "anima_step_modulation_drops_timestep_and_adaln_weights");

        const uint64_t hits = gated_residual_layernorm_adaln_fused_hit_count();
        const auto precomputed = all_steps(&table);
        const uint64_t expected_hits = bf16 ? sigmas.size() * 2 * 3 * static_cast<size_t>(cfg.num_layers) : 0;
        check(gated_residual_layernorm_adaln_fused_hit_count() - hits == expected_hits,
              "anima_step_modulation_keeps_fused_norm_route");
        bool equal = true;
        for (size_t k = 0; k < sigmas.size(); ++k) {
            equal = equal && bit_equal_raw(precomputed[k].first, reference[k].first) &&
                    bit_equal_raw(precomputed[k].second, reference[k].second);
        }
        check(equal, bf16 ? "anima_step_modulation_bf16_0ulp" : "anima_step_modulation_fp32_0ulp");

        size_t table_bytes = 0;
        for (const auto& step : table) {
            table_bytes += step.final_scale.nbytes() + step.final_shift.nbytes();
            for (const auto& block : step.blocks) {
                for (const auto* triple : {&block.self_attn, &block.cross_attn, &block.mlp}) {
                    table_bytes += triple->shift.nbytes() + triple->scale.nbytes() + triple->gate.nbytes();
                }
            }
        }
        check(table_bytes == step_modulation_bytes(sigmas.size(), inferred, bf16 ? mx::bfloat16 : mx::float32),
              "anima_step_modulation_table_matches_estimate");
        const auto [precomputed_held, precomputed_peak] = memory_of(&table);
        std::printf("anima step modulation %s: held %zu to %zu, peak %zu to %zu bytes, dropped %zu, table %zu\n",
                    bf16 ? "bf16" : "fp32", reference_held, precomputed_held, reference_peak, precomputed_peak,
                    dropped, table_bytes);
        check(precomputed_held + (dropped - table_bytes) / 10 * 9 <= reference_held,
              "anima_step_modulation_held_memory_drops_by_projection_weights");
        // Blocks evaluate asynchronously, so the peak varies by a few buffers between runs.
        check(precomputed_peak + (dropped - table_bytes) / 2 <= reference_peak,
              "anima_step_modulation_lowers_step_peak");
    }
}

float cosine_sim_f32(const Array& a, const Array& b) {
    const auto af = mx::reshape(mx::astype(a, mx::float32), {-1});
    const auto bf = mx::reshape(mx::astype(b, mx::float32), {-1});
    const auto dot = mx::sum(af * bf);
    const auto na = mx::sqrt(mx::sum(af * af));
    const auto nb = mx::sqrt(mx::sum(bf * bf));
    mx::eval(dot, na, nb);
    return dot.item<float>() / std::max(1e-12f, na.item<float>() * nb.item<float>());
}

void test_mixed_bf16_and_int8_convrot_dit_adaln_and_lora_bypass() {
    DitConfig cfg{};
    cfg.num_layers = 2;
    cfg.hidden_size = 256;
    cfg.num_heads = 4;
    cfg.head_dim = 64;
    cfg.text_dim = 256;
    cfg.ffn_size = 512;
    cfg.adaln_rank = 256;
    cfg.context_pad_len = 64;

    auto raw_bf16 = build_raw_dit_single(cfg, "net.", true, true, 1500);
    auto raw_mixed = raw_bf16;

    // Quantize all 16 linear layers in block 0 (including all 6 M=1 adaln_modulation_* layers)
    // and a subset of block 1 (testing mixed BF16 + I8 convrot and shared self_attn QKV).
    const std::vector<std::string> blk0_layers = {
        "net.blocks.0.self_attn.q_proj.weight",
        "net.blocks.0.self_attn.k_proj.weight",
        "net.blocks.0.self_attn.v_proj.weight",
        "net.blocks.0.self_attn.output_proj.weight",
        "net.blocks.0.cross_attn.q_proj.weight",
        "net.blocks.0.cross_attn.k_proj.weight",
        "net.blocks.0.cross_attn.v_proj.weight",
        "net.blocks.0.cross_attn.output_proj.weight",
        "net.blocks.0.mlp.layer1.weight",
        "net.blocks.0.mlp.layer2.weight",
        "net.blocks.0.adaln_modulation_self_attn.1.weight",
        "net.blocks.0.adaln_modulation_self_attn.2.weight",
        "net.blocks.0.adaln_modulation_cross_attn.1.weight",
        "net.blocks.0.adaln_modulation_cross_attn.2.weight",
        "net.blocks.0.adaln_modulation_mlp.1.weight",
        "net.blocks.0.adaln_modulation_mlp.2.weight",
    };
    for (size_t idx = 0; idx < blk0_layers.size(); ++idx) {
        quantize_convrot_entry(raw_mixed, blk0_layers[idx], (idx % 2) == 1);
    }
    quantize_convrot_entry(raw_mixed, "net.blocks.1.self_attn.q_proj.weight", false);
    quantize_convrot_entry(raw_mixed, "net.blocks.1.mlp.layer1.weight", true);

    Weights w_bf16, w_mixed;
    DitConfig c_bf16{}, c_mixed{};
    c_bf16.context_pad_len = 64;
    c_mixed.context_pad_len = 64;
    normalize_anima_tensors(raw_bf16, &w_bf16, nullptr, &c_bf16, nullptr);
    normalize_anima_tensors(raw_mixed, &w_mixed, nullptr, &c_mixed, nullptr);

    check(vf::image_proj::is_int8_convrot_layer(w_mixed, "blocks.0.adaln_modulation_self_attn.1") &&
              vf::image_proj::is_int8_convrot_layer(w_mixed, "blocks.0.self_attn.q_proj") &&
              !vf::image_proj::is_int8_convrot_layer(w_mixed, "blocks.1.self_attn.k_proj") &&
              vf::image_proj::infer_activation_dtype(w_mixed.get("blocks.0.self_attn.q_proj.weight")) == mx::bfloat16,
          "anima_mixed_i8_convrot_normalize_and_infer_dtype");

    const Array lat = synth_f32({1, 16, 4, 4}, 1600, 0.3f);
    const Array ctx1 = synth_f32({9, 256}, 1601, 0.3f);
    const Array ctx2 = synth_f32({3, 256}, 1602, 0.3f);
    const auto rope = build_3d_ntk_rope(2, 2, c_mixed);

    const auto kv_bf16 = precompute_cross_kv(w_bf16, ctx1, c_bf16, true);
    const auto kv_m1 = precompute_cross_kv(w_mixed, ctx1, c_mixed, true);
    const auto kv_m2 = precompute_cross_kv(w_mixed, ctx2, c_mixed, true);

    const Array v_bf16 = dit_forward_step(w_bf16, lat, kv_bf16, rope, 0.6f, c_bf16);
    const Array v_m1 = dit_forward_step(w_mixed, lat, kv_m1, rope, 0.6f, c_mixed);
    const Array v_m2 = dit_forward_step(w_mixed, lat, kv_m2, rope, 0.6f, c_mixed);
    const auto [p_cond, p_uncond] = dit_forward_pair(w_mixed, lat, kv_m1, kv_m2, rope, 0.6f, c_mixed);

    const auto fin = mx::all(mx::isfinite(v_m1));
    mx::eval(v_bf16, v_m1, v_m2, p_cond, p_uncond, fin);
    const float cos_sim = cosine_sim_f32(v_bf16, v_m1);
    check(fin.item<bool>() && cos_sim >= 0.99f,
          "anima_mixed_i8_convrot_matches_bf16_high_cosine");
    check(bit_equal_f32(v_m1, p_cond) && bit_equal_f32(v_m2, p_uncond),
          "anima_mixed_i8_convrot_paired_cfg_0ulp");

    // Unrotated LoRA bypass on I8 layers (q_proj + M=1 adaln_modulation_self_attn.1)
    // alongside static FP32 merge on dense BF16 layer (blocks.1.self_attn.k_proj).
    const Array a_q0 = synth_f32({8, 256}, 1650, 0.15f);
    const Array b_q0 = synth_f32({256, 8}, 1651, 0.15f);
    const Array a_ad0 = synth_f32({8, 256}, 1652, 0.15f);
    const Array b_ad0 = synth_f32({256, 8}, 1653, 0.15f);
    const Array a_k1 = synth_f32({8, 256}, 1654, 0.15f);
    const Array b_k1 = synth_f32({256, 8}, 1655, 0.15f);

    std::unordered_map<std::string, Array> lora;
    lora.emplace("diffusion_model.blocks.0.self_attn.q_proj.lora_A.weight", a_q0);
    lora.emplace("diffusion_model.blocks.0.self_attn.q_proj.lora_B.weight", b_q0);
    lora.emplace("diffusion_model.blocks.0.adaln_modulation_self_attn.1.lora_down.weight", a_ad0);
    lora.emplace("diffusion_model.blocks.0.adaln_modulation_self_attn.1.lora_up.weight", b_ad0);
    lora.emplace("diffusion_model.blocks.1.self_attn.k_proj.lora_A.weight", a_k1);
    lora.emplace("diffusion_model.blocks.1.self_attn.k_proj.lora_B.weight", b_k1);

    // Calling apply_lora_tensors on I8 layer without bypass table must fail closed.
    bool missing_bypass_rejected = false;
    try {
        auto w_copy = vf::test::make_weights_variant(w_mixed);
        apply_lora_tensors(w_copy, lora, 1.0f, LoraDomain::Dit, nullptr);
    } catch (const std::runtime_error&) {
        missing_bypass_rejected = true;
    }
    check(missing_bypass_rejected, "anima_i8_lora_without_bypasses_fail_closed");

    auto w_bf16_lora = vf::test::make_weights_variant(w_bf16);
    apply_lora_tensors(w_bf16_lora, lora, 1.0f, LoraDomain::Dit);

    AnimaLoraBypasses bypasses;
    apply_lora_tensors(w_mixed, lora, 1.0f, LoraDomain::Dit, &bypasses);
    check(w_mixed.get("blocks.0.self_attn.q_proj.weight").dtype() == mx::int8 &&
              w_mixed.get("blocks.0.adaln_modulation_self_attn.1.weight").dtype() == mx::int8 &&
              bypasses.find("blocks.0.self_attn.q_proj").size() == 1 &&
              bypasses.find("blocks.0.adaln_modulation_self_attn.1").size() == 1 &&
              bypasses.find("blocks.1.self_attn.k_proj").empty(),
          "anima_i8_lora_keeps_int8_and_records_unrotated_bypass");

    const auto kv_bf16_l = precompute_cross_kv(w_bf16_lora, ctx1, c_bf16, true);
    const auto kv_m_l = precompute_cross_kv(w_mixed, ctx1, c_mixed, true, &bypasses);
    const Array v_bf16_l = dit_forward_step(w_bf16_lora, lat, kv_bf16_l, rope, 0.6f, c_bf16);
    const Array v_m_l = dit_forward_step(w_mixed, lat, kv_m_l, rope, 0.6f, c_mixed, &bypasses);
    mx::eval(v_bf16_l, v_m_l);
    const float lora_cos = cosine_sim_f32(v_bf16_l, v_m_l);
    const float lora_shift = max_abs_diff_f32(v_m1, v_m_l);
    check(lora_cos >= 0.99f && lora_shift > 1e-3f,
          "anima_i8_unrotated_lora_bypass_matches_bf16_lora");

    // Precomputed modulation keeps the int8 and LoRA bypass route and drops its scales and bypasses.
    {
        const std::vector<float> sigmas{0.9f, 0.6f, 0.2f};
        std::vector<Array> reference;
        for (const float sigma : sigmas) {
            reference.push_back(dit_forward_step(w_mixed, lat, kv_m_l, rope, sigma, c_mixed, &bypasses));
        }
        mx::eval(reference);
        const auto table = precompute_step_modulations(w_mixed, sigmas, c_mixed, bypasses);
        bool equal = table.size() == sigmas.size();
        for (size_t k = 0; equal && k < sigmas.size(); ++k) {
            equal = bit_equal_raw(
                dit_forward_modulated(w_mixed, lat, kv_m_l, rope, table[k], c_mixed, &bypasses), reference[k]);
        }
        check(equal, "anima_step_modulation_i8_lora_0ulp");
        check(std::none_of(w_mixed.tensors.begin(), w_mixed.tensors.end(),
                           [](const auto& entry) { return is_timestep_tensor(entry.first); }) &&
                  bypasses.find("blocks.0.adaln_modulation_self_attn.1").empty() &&
                  bypasses.find("blocks.0.self_attn.q_proj").size() == 1,
              "anima_step_modulation_drops_i8_scales_and_bypasses");
    }

    // Fail-closed on norm .weight_scale or orphan .comfy_quant
    bool bad_norm_scale_rejected = false;
    try {
        auto bad = raw_mixed;
        bad.emplace("net.blocks.0.self_attn.q_norm.weight_scale", mx::ones({64, 1}, mx::float32));
        Weights bw;
        normalize_anima_tensors(bad, &bw, nullptr, nullptr, nullptr);
    } catch (const std::runtime_error&) {
        bad_norm_scale_rejected = true;
    }
    check(bad_norm_scale_rejected, "anima_norm_weight_scale_fail_closed");

    // Verify llm_adapter int8_convrot normalization, forward, and LoRA bypass
    ConditionerConfig ccfg{};
    ccfg.num_layers = 1;
    ccfg.hidden_size = 256;
    ccfg.num_heads = 4;
    ccfg.head_dim = 64;
    ccfg.ffn_size = 512;
    ccfg.vocab_size = 64;
    auto raw_cond_f32 = build_raw_conditioner(ccfg, "net.llm_adapter.", 1700);
    auto raw_cond_i8 = raw_cond_f32;
    quantize_convrot_entry(raw_cond_i8, "net.llm_adapter.blocks.0.self_attn.q_proj.weight", false);
    quantize_convrot_entry(raw_cond_i8, "net.llm_adapter.blocks.0.mlp.0.weight", true);
    Weights wc_f32, wc_i8;
    ConditionerConfig c_cf{}, c_ci{};
    normalize_anima_tensors(raw_cond_f32, nullptr, &wc_f32, nullptr, &c_cf);
    normalize_anima_tensors(raw_cond_i8, nullptr, &wc_i8, nullptr, &c_ci);
    const Array qh = synth_f32({4, 256}, 1750, 0.4f);
    const std::vector<int32_t> qm{1, 1, 1, 1};
    const std::vector<uint32_t> tids{3, 7, 1};
    const std::vector<int32_t> tmask{1, 1, 1};
    const Array co_f32 = run_conditioner(wc_f32, qh, qm, tids, tmask, c_cf);
    const Array co_i8 = run_conditioner(wc_i8, qh, qm, tids, tmask, c_ci);
    check(cosine_sim_f32(co_f32, co_i8) >= 0.99f, "anima_conditioner_i8_convrot_matches_fp32");

    // Out-of-range T5 token ID must fail closed on CPU before GPU mx::take.
    bool oob_t5_rejected = false;
    try {
        const std::vector<uint32_t> bad_tids{3, static_cast<uint32_t>(c_cf.vocab_size), 1};
        (void)run_conditioner(wc_f32, qh, qm, bad_tids, tmask, c_cf);
    } catch (const std::runtime_error&) {
        oob_t5_rejected = true;
    }
    check(oob_t5_rejected, "anima_t5_token_id_oob_fail_closed");
}

void build_minimal_qwen16_vae_file(const std::filesystem::path& path, uint32_t seed_base) {
    std::unordered_map<std::string, Array> m;
    uint32_t s = seed_base;
    const int base_dim = 8;
    const int z_dim = 16;
    const std::array<int, 4> chs = {32, 32, 16, 8};

    auto add_conv3d = [&](const std::string& p, int oc, int ic, int kh, int kw) {
        m.emplace(p + ".weight", synth_f32({oc, ic, 1, kh, kw}, s++, 0.02f));
        m.emplace(p + ".bias", synth_f32({oc}, s++, 0.01f));
    };
    auto add_res = [&](const std::string& p, int ic, int oc) {
        m.emplace(p + ".norm1.gamma", 1.0f + synth_f32({ic, 1, 1, 1}, s++, 0.05f));
        add_conv3d(p + ".conv1", oc, ic, 3, 3);
        m.emplace(p + ".norm2.gamma", 1.0f + synth_f32({oc, 1, 1, 1}, s++, 0.05f));
        add_conv3d(p + ".conv2", oc, oc, 3, 3);
        if (ic != oc) {
            add_conv3d(p + ".conv_shortcut", oc, ic, 1, 1);
        }
    };

    add_conv3d("post_quant_conv", z_dim, z_dim, 1, 1);
    add_conv3d("decoder.conv_in", chs[0], z_dim, 3, 3);
    add_res("decoder.mid_block.resnets.0", chs[0], chs[0]);
    m.emplace("decoder.mid_block.attentions.0.norm.gamma", 1.0f + synth_f32({chs[0], 1, 1}, s++, 0.05f));
    m.emplace("decoder.mid_block.attentions.0.to_qkv.weight", synth_f32({3 * chs[0], chs[0], 1, 1}, s++, 0.02f));
    m.emplace("decoder.mid_block.attentions.0.to_qkv.bias", synth_f32({3 * chs[0]}, s++, 0.01f));
    m.emplace("decoder.mid_block.attentions.0.proj.weight", synth_f32({chs[0], chs[0], 1, 1}, s++, 0.02f));
    m.emplace("decoder.mid_block.attentions.0.proj.bias", synth_f32({chs[0]}, s++, 0.01f));
    add_res("decoder.mid_block.resnets.1", chs[0], chs[0]);

    int cur = chs[0];
    for (int st = 0; st < 4; ++st) {
        const int target = chs[static_cast<size_t>(st)];
        for (int r = 0; r < 3; ++r) {
            add_res("decoder.up_blocks." + std::to_string(st) + ".resnets." + std::to_string(r),
                    cur, target);
            cur = target;
        }
        if (st < 3) {
            const std::string up = "decoder.up_blocks." + std::to_string(st) + ".upsamplers.0.resample.1";
            m.emplace(up + ".weight", synth_f32({cur / 2, cur, 3, 3}, s++, 0.02f));
            m.emplace(up + ".bias", synth_f32({cur / 2}, s++, 0.01f));
            cur = cur / 2;
        }
    }
    m.emplace("decoder.norm_out.gamma", 1.0f + synth_f32({base_dim, 1, 1, 1}, s++, 0.05f));
    add_conv3d("decoder.conv_out", 3, base_dim, 3, 3);
    mx::save_safetensors(path.string(), m);
}

struct SynthAnimaFixture {
    std::filesystem::path dir;
    std::filesystem::path text_encoder;
    std::filesystem::path transformer;
    std::filesystem::path vae;
    std::filesystem::path lora;
    std::vector<uint32_t> pos_qwen_ids{2, 3};
    std::vector<int32_t> pos_qwen_mask{1, 1};
    std::vector<uint32_t> pos_t5_ids{4, 5, 1};
    std::vector<int32_t> pos_t5_mask{1, 1, 1};
    std::vector<uint32_t> neg_qwen_ids{0};
    std::vector<int32_t> neg_qwen_mask{0};
    std::vector<uint32_t> neg_t5_ids{1};
    std::vector<int32_t> neg_t5_mask{1};
};

SynthAnimaFixture create_synth_anima_fixture() {
    SynthAnimaFixture f;
    f.dir = std::filesystem::temp_directory_path() /
            ("vf_anima_run_test_" + std::to_string(static_cast<long>(getpid())));
    std::filesystem::remove_all(f.dir);
    f.text_encoder = f.dir / "text_encoder";
    f.transformer = f.dir / "transformer.safetensors";
    f.vae = f.dir / "vae.safetensors";
    f.lora = f.dir / "lora.safetensors";
    std::filesystem::create_directories(f.text_encoder);

    // 1. Minimal 2-layer Qwen3 encoder with head_dim=128 matching mrope_section {24, 20, 20}.
    {
        std::ofstream cfg(f.text_encoder / "config.json");
        cfg << R"({"num_hidden_layers": 2, "hidden_size": 256, "intermediate_size": 256, )"
            << R"("num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 128})";
    }
    {
        std::unordered_map<std::string, Array> qmap;
        uint32_t s = 2100;
        const int h = 256;
        const std::string r = "model.language_model.";
        qmap.emplace(r + "embed_tokens.weight", synth_bf16({16, h}, s++));
        for (int i = 0; i < 2; ++i) {
            const std::string l = r + "layers." + std::to_string(i);
            qmap.emplace(l + ".input_layernorm.weight", synth_norm_bf16(h, s++));
            qmap.emplace(l + ".self_attn.q_proj.weight", synth_bf16({256, h}, s++));
            qmap.emplace(l + ".self_attn.k_proj.weight", synth_bf16({128, h}, s++));
            qmap.emplace(l + ".self_attn.v_proj.weight", synth_bf16({128, h}, s++));
            qmap.emplace(l + ".self_attn.o_proj.weight", synth_bf16({h, 256}, s++));
            qmap.emplace(l + ".self_attn.q_norm.weight", synth_norm_bf16(128, s++));
            qmap.emplace(l + ".self_attn.k_norm.weight", synth_norm_bf16(128, s++));
            qmap.emplace(l + ".post_attention_layernorm.weight", synth_norm_bf16(h, s++));
            qmap.emplace(l + ".mlp.gate_proj.weight", synth_bf16({h, h}, s++));
            qmap.emplace(l + ".mlp.up_proj.weight", synth_bf16({h, h}, s++));
            qmap.emplace(l + ".mlp.down_proj.weight", synth_bf16({h, h}, s++));
        }
        qmap.emplace(r + "norm.weight", synth_norm_bf16(h, s++));
        mx::save_safetensors((f.text_encoder / "model.safetensors").string(), qmap);
    }

    // 2. Single-file DiT + embedded llm_adapter.
    ConditionerConfig ccfg{};
    ccfg.num_layers = 2;
    ccfg.hidden_size = 256;
    ccfg.num_heads = 4;
    ccfg.head_dim = 64;
    ccfg.ffn_size = 512;
    ccfg.vocab_size = 64;

    DitConfig dcfg{};
    dcfg.num_layers = 2;
    dcfg.hidden_size = 256;
    dcfg.num_heads = 4;
    dcfg.head_dim = 64;
    dcfg.text_dim = 256;
    dcfg.ffn_size = 512;
    dcfg.adaln_rank = 256;
    dcfg.context_pad_len = 64;

    auto combined = build_raw_dit_single(dcfg, "net.", true, true, 2400);
    auto cond = build_raw_conditioner(ccfg, "net.llm_adapter.", 2700);
    for (auto& [k, v] : cond) {
        combined.emplace(k, std::move(v));
    }
    mx::save_safetensors(f.transformer.string(), combined);

    // 3. Minimal VAE.
    build_minimal_qwen16_vae_file(f.vae, 3000);

    // 4. Dual-domain LoRA (llm_adapter + DiT).
    {
        std::unordered_map<std::string, Array> lmap;
        uint32_t s = 3300;
        lmap.emplace("llm_adapter.blocks.0.self_attn.q_proj.lora_A.weight", synth_f32({4, 256}, s++, 0.1f));
        lmap.emplace("llm_adapter.blocks.0.self_attn.q_proj.lora_B.weight", synth_f32({256, 4}, s++, 0.1f));
        lmap.emplace("llm_adapter.blocks.0.self_attn.q_proj.alpha", Array(6.0f, mx::float32));
        lmap.emplace("diffusion_model.blocks.0.self_attn.q_proj.lora_A.weight", synth_bf16({4, 256}, s++, 0.1f));
        lmap.emplace("diffusion_model.blocks.0.self_attn.q_proj.lora_B.weight", synth_bf16({256, 4}, s++, 0.1f));
        lmap.emplace("diffusion_model.blocks.0.mlp.layer1.lora_down.weight", synth_bf16({4, 256}, s++, 0.1f));
        lmap.emplace("diffusion_model.blocks.0.mlp.layer1.lora_up.weight", synth_bf16({512, 4}, s++, 0.1f));
        mx::save_safetensors(f.lora.string(), lmap);
    }

    return f;
}

std::vector<uint8_t> run_sync_reference_rgb8(
    const SynthAnimaFixture& f,
    const std::vector<float>& sigmas,
    const std::vector<ErSde3StepCoeffs>& er_coeffs,
    int32_t sampler_kind,
    float cfg_scale,
    float lora_scale,
    int32_t width,
    int32_t height,
    uint64_t seed) {
    const bool use_cfg = std::fabs(cfg_scale - 1.0f) > 1e-6f;
    Array pos_cond(0.0f);
    Array neg_cond(0.0f);
    {
        Array pos_qwen(0.0f);
        Array neg_qwen(0.0f);
        {
            const auto qcfg = vf::anima::load_qwen3_text_config(f.text_encoder);
            Weights qw = vf::image_text::load_qwen3_weights(
                f.text_encoder, qcfg.num_layers, qcfg.apply_final_norm);
            pos_qwen = vf::image_text::encode_qwen3_text(qw, f.pos_qwen_ids, qcfg);
            if (use_cfg) {
                neg_qwen = vf::image_text::encode_qwen3_text(qw, f.neg_qwen_ids, qcfg);
                mx::eval(pos_qwen, neg_qwen);
            } else {
                mx::eval(pos_qwen);
            }
        }
        vf::sync_current_thread_streams();
        mx::clear_cache();

        ConditionerConfig ccfg{};
        Weights cw = load_conditioner_weights(f.transformer, ccfg);
        AnimaLoraBypasses cond_bypasses;
        if (lora_scale != 0.0f) {
            apply_lora_file(cw, f.lora, lora_scale, LoraDomain::LlmAdapter, &cond_bypasses);
        }
        const auto* cond_bp = cond_bypasses.empty() ? nullptr : &cond_bypasses;
        pos_cond = run_conditioner(cw, pos_qwen, f.pos_qwen_mask, f.pos_t5_ids, f.pos_t5_mask, ccfg, cond_bp);
        if (use_cfg) {
            neg_cond = run_conditioner(cw, neg_qwen, f.neg_qwen_mask, f.neg_t5_ids, f.neg_t5_mask, ccfg, cond_bp);
            mx::eval(pos_cond, neg_cond);
        } else {
            mx::eval(pos_cond);
        }
    }
    vf::sync_current_thread_streams();
    mx::clear_cache();

    const int lat_h = height / 8;
    const int lat_w = width / 8;
    Array latents = mx::random::normal({1, 16, lat_h, lat_w}, mx::float32, mx::random::key(seed));
    mx::eval(latents);
    {
        DitConfig dcfg{};
        Weights dw = load_dit_weights(f.transformer, dcfg);
        AnimaLoraBypasses dit_bypasses;
        if (lora_scale != 0.0f) {
            apply_lora_file(dw, f.lora, lora_scale, LoraDomain::Dit, &dit_bypasses);
        }
        const auto* dit_bp = dit_bypasses.empty() ? nullptr : &dit_bypasses;
        const bool use_sink = anima_sink_enabled();
        const auto pos_kv = precompute_cross_kv(dw, pos_cond, dcfg, use_sink, dit_bp);
        std::optional<CrossKvCache> neg_kv;
        if (use_cfg) {
            neg_kv = precompute_cross_kv(dw, neg_cond, dcfg, use_sink, dit_bp);
        }
        const auto rope = build_3d_ntk_rope(lat_h / dcfg.patch_h, lat_w / dcfg.patch_w, dcfg);
        std::optional<Array> prev_d1;
        std::optional<Array> prev_d2;
        const size_t num_steps = sigmas.size() - 1;
        for (size_t k = 0; k < num_steps; ++k) {
            const float sigma = sigmas[k];
            const float sigma_next = sigmas[k + 1];
            Array vel(0.0f);
            if (use_cfg) {
                auto [vc, vu] = dit_forward_pair(dw, latents, pos_kv, *neg_kv, rope, sigma, dcfg, dit_bp);
                vel = vu + Array(cfg_scale, mx::float32) * (vc - vu);
            } else {
                vel = dit_forward_step(dw, latents, pos_kv, rope, sigma, dcfg, dit_bp);
            }
            if (sampler_kind == 1) {
                const auto& c = er_coeffs[k];
                const Array d0 = latents - Array(sigma, mx::float32) * vel;
                std::optional<Array> noise;
                if (c.noise_scale > 0.0f) {
                    uint64_t z_seed = seed ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(k + 1));
                    z_seed = (z_seed ^ (z_seed >> 30)) * 0xbf58476d1ce4e5b9ULL;
                    z_seed = (z_seed ^ (z_seed >> 27)) * 0x94d049bb133111ebULL;
                    z_seed ^= (z_seed >> 31);
                    noise.emplace(mx::random::normal(latents.shape(), mx::float32, mx::random::key(z_seed)));
                }
                latents = er_sde3_step(latents, d0, prev_d1, prev_d2, c, noise);
                mx::eval(vel, d0, latents);
                prev_d2 = std::move(prev_d1);
                prev_d1 = d0;
            } else {
                latents = euler_step(latents, vel, sigma, sigma_next);
                mx::eval(vel, latents);
            }
        }
    }
    vf::sync_current_thread_streams();
    mx::clear_cache();

    std::vector<uint8_t> out;
    {
        vf::image_vae16::Qwen16VaeConfig vcfg{};
        vcfg.tile_size = 0;
        vcfg.latents_mean = {
            -0.7571f, -0.7089f, -0.9113f, 0.1075f,
            -0.1745f,  0.9653f, -0.1517f, 1.5508f,
             0.4134f, -0.0715f,  0.5517f, -0.3632f,
            -0.1922f, -0.9497f,  0.2503f, -0.2921f,
        };
        vcfg.latents_std = {
            2.8184f, 1.4541f, 2.3275f, 2.6558f,
            1.2196f, 1.7708f, 2.6052f, 2.0743f,
            3.2687f, 2.1526f, 2.8652f, 1.5579f,
            1.6382f, 1.1253f, 2.8251f, 1.9160f,
        };
        auto vae = vf::image_vae16::load_qwen16_vae(f.vae, vcfg);
        const auto decoded = vf::image_vae16::decode_qwen16_latent(vae, latents);
        const auto x32 = decoded.dtype() == mx::float32 ? decoded : mx::astype(decoded, mx::float32);
        const auto rgb_hwc = mx::clip(
            (mx::transpose(mx::squeeze(x32, 0), {1, 2, 0}) + 1.0f) * 0.5f,
            Array(0.0f), Array(1.0f));
        const Array rgb8 = mx::contiguous(mx::astype(rgb_hwc * 255.0f + 0.5f, mx::uint8));
        mx::eval(rgb8);
        const uint8_t* p = rgb8.data<uint8_t>();
        out.assign(p, p + static_cast<size_t>(width) * static_cast<size_t>(height) * 3);
    }
    vf::sync_current_thread_streams();
    mx::clear_cache();
    return out;
}

int max_abs_diff_u8(const std::vector<uint8_t>& a, const uint8_t* b, size_t n) {
    if (a.size() != n) {
        return 255;
    }
    int worst = 0;
    for (size_t i = 0; i < n; ++i) {
        const int d = std::abs(static_cast<int>(a[i]) - static_cast<int>(b[i]));
        if (d > worst) {
            worst = d;
        }
    }
    return worst;
}

VfAnimaRequest make_run_request(
    const SynthAnimaFixture& f,
    const char* te,
    const char* tf,
    const char* vae,
    const char* const* lora_paths,
    const float* lora_scales,
    size_t lora_count,
    const std::vector<float>& sigmas,
    const std::vector<ErSde3StepCoeffs>& er_coeffs,
    int32_t sampler_kind,
    float cfg_scale,
    int32_t width,
    int32_t height,
    uint64_t seed) {
    VfAnimaRequest req{};
    req.text_encoder = te;
    req.conditioner = nullptr;
    req.transformer = tf;
    req.vae = vae;
    req.output = nullptr;
    req.noise_file = nullptr;
    req.dump_stages_dir = nullptr;
    req.lora_paths = lora_paths;
    req.lora_scales = lora_scales;
    req.lora_count = lora_count;
    req.pos_qwen_ids = f.pos_qwen_ids.data();
    req.pos_qwen_mask = f.pos_qwen_mask.data();
    req.pos_qwen_len = f.pos_qwen_ids.size();
    req.pos_t5_ids = f.pos_t5_ids.data();
    req.pos_t5_mask = f.pos_t5_mask.data();
    req.pos_t5_len = f.pos_t5_ids.size();
    req.neg_qwen_ids = f.neg_qwen_ids.data();
    req.neg_qwen_mask = f.neg_qwen_mask.data();
    req.neg_qwen_len = f.neg_qwen_ids.size();
    req.neg_t5_ids = f.neg_t5_ids.data();
    req.neg_t5_mask = f.neg_t5_mask.data();
    req.neg_t5_len = f.neg_t5_ids.size();
    req.sigmas = sigmas.data();
    req.sigma_count = sigmas.size();
    req.er_sde_coeffs = er_coeffs.empty() ? nullptr : er_coeffs.data();
    req.sampler_kind = sampler_kind;
    req.cfg_scale = cfg_scale;
    req.width = width;
    req.height = height;
    req.seed = seed;
    return req;
}

void test_run_handle_parity_and_cancellation() {
    const SynthAnimaFixture f = create_synth_anima_fixture();
    const std::string te_s = f.text_encoder.string();
    const std::string tf_s = f.transformer.string();
    const std::string vae_s = f.vae.string();
    const std::string lora_s = f.lora.string();
    const char* lora_paths[1] = {lora_s.c_str()};
    const float lora_scales[1] = {0.75f};

    constexpr int32_t kWidth = 32;
    constexpr int32_t kHeight = 32;
    constexpr float kCfg = 3.5f;
    constexpr uint64_t kSeed = 12345ULL;

    // Drain any prior test allocations before checking zero-residual invariants.
    vf::sync_current_thread_streams();
    mx::clear_cache();

    // 1. Default Euler sampler + CFG + LoRA: 0-pixel-diff and cache_limit isolation.
    {
        const std::vector<float> sigmas{1.0f, 0.65f, 0.30f, 0.0f};
        const std::vector<ErSde3StepCoeffs> no_coeffs;
        const auto ref = run_sync_reference_rgb8(
            f, sigmas, no_coeffs, 0, kCfg, lora_scales[0], kWidth, kHeight, kSeed);
        const size_t baseline_active = mx::get_active_memory();
        std::printf("AnimaRun baseline active MLX memory (compiled graph constants): %zu B\n",
                    baseline_active);

        constexpr size_t kCallerCap = size_t{768} << 20;
        const size_t saved_cap = mx::set_cache_limit(kCallerCap);

        const VfAnimaRequest req = make_run_request(
            f, te_s.c_str(), tf_s.c_str(), vae_s.c_str(),
            lora_paths, lora_scales, 1, sigmas, no_coeffs,
            0, kCfg, kWidth, kHeight, kSeed);

        void* run = nullptr;
        char err[512] = {};
        check(vf_anima_run_new(&req, &run, err, sizeof(err)) == 0 && run != nullptr,
              "anima_run_new_euler_succeeds");
        check(mx::get_active_memory() == baseline_active, "anima_run_new_idle_zero_active_memory");

        const std::vector<std::pair<int32_t, bool>> expected_stages = {
            {VF_ANIMA_STAGE_ENCODE_TEXT, false},
            {VF_ANIMA_STAGE_ENCODE_CONDITIONER, false},
            {VF_ANIMA_STAGE_PREPARE_DIT, false},
            {VF_ANIMA_STAGE_PREPARE_DIT, false},
            {VF_ANIMA_STAGE_PREPARE_DIT, false},
            {VF_ANIMA_STAGE_WARM_RESIDENT_DIT, false},
            {VF_ANIMA_STAGE_WARM_RESIDENT_DIT, false},
            {VF_ANIMA_STAGE_DENOISE_STEP, false},
            {VF_ANIMA_STAGE_DENOISE_STEP, false},
            {VF_ANIMA_STAGE_DENOISE_STEP, false},
            {VF_ANIMA_STAGE_DECODE_VAE, true},
        };
        std::vector<std::pair<int32_t, bool>> seen_stages;
        std::vector<size_t> seen_steps;
        VfAnimaRunStep step{};
        while (!step.done) {
            check(vf_anima_run_step(run, &step, err, sizeof(err)) == 0, "anima_run_step_euler_ok");
            seen_stages.emplace_back(step.stage, step.done);
            if (step.stage == VF_ANIMA_STAGE_DENOISE_STEP) {
                seen_steps.push_back(step.step_index);
            }
        }
        check(seen_stages == expected_stages, "anima_run_euler_exact_stage_yield_sequence");
        check(seen_steps == (std::vector<size_t>{0, 1, 2}), "anima_run_euler_denoise_step_indices");

        // The native run leaves the caller's cache limit in place.
        check(mx::set_cache_limit(saved_cap) == kCallerCap, "anima_run_does_not_trample_cache_limit");

        uint32_t w = 0;
        uint32_t h = 0;
        size_t len = 0;
        uint8_t* rgb = vf_anima_run_take_rgb8(run, &w, &h, &len, err, sizeof(err));
        check(rgb != nullptr && w == kWidth && h == kHeight && len == ref.size(),
              "anima_run_take_rgb8_euler_dimensions");
        const int diff = rgb ? max_abs_diff_u8(ref, rgb, len) : 255;
        vf_anima_free_u8_buf(rgb);
        check(diff == 0, "anima_run_euler_lora_0_pixel_diff");

        // Second take_rgb8 fails closed after buffer is consumed.
        check(vf_anima_run_take_rgb8(run, &w, &h, &len, err, sizeof(err)) == nullptr,
              "anima_run_take_rgb8_twice_fails_closed");

        VfAnimaReceipt receipt{};
        check(vf_anima_run_receipt(run, &receipt, err, sizeof(err)) == 0 &&
                  receipt.steps == 3 && receipt.dit_layers == 2 && receipt.conditioner_layers == 2,
              "anima_run_receipt_euler_valid");

        vf_anima_run_free(run);
        check(mx::get_active_memory() == baseline_active && mx::get_cache_memory() == 0,
              "anima_run_euler_free_zero_memory");
    }

    // 2. ER-SDE-3 sampler (multi-step history d1/d2 + stochastic noise) + CFG + LoRA: 0-pixel-diff.
    {
        const std::vector<float> sigmas{1.0f, 0.78f, 0.52f, 0.25f, 0.0f};
        const std::vector<ErSde3StepCoeffs> coeffs = {
            {1.0f, 0.22f, 0.0f, 0.0f, 0.0f},
            {0.88f, 0.30f, -0.18f, 0.0f, 0.04f},
            {0.82f, 0.35f, -0.21f, 0.04f, 0.03f},
            {0.0f, 1.0f, 0.0f, 0.0f, 0.0f},
        };
        const auto ref = run_sync_reference_rgb8(
            f, sigmas, coeffs, 1, kCfg, lora_scales[0], kWidth, kHeight, kSeed + 7);
        const size_t baseline_active = mx::get_active_memory();

        const VfAnimaRequest req = make_run_request(
            f, te_s.c_str(), tf_s.c_str(), vae_s.c_str(),
            lora_paths, lora_scales, 1, sigmas, coeffs,
            1, kCfg, kWidth, kHeight, kSeed + 7);

        void* run = nullptr;
        char err[512] = {};
        check(vf_anima_run_new(&req, &run, err, sizeof(err)) == 0 && run != nullptr,
              "anima_run_new_ersde3_succeeds");

        VfAnimaRunStep step{};
        while (!step.done) {
            check(vf_anima_run_step(run, &step, err, sizeof(err)) == 0, "anima_run_step_ersde3_ok");
        }
        uint32_t w = 0;
        uint32_t h = 0;
        size_t len = 0;
        uint8_t* rgb = vf_anima_run_take_rgb8(run, &w, &h, &len, err, sizeof(err));
        const int diff = rgb ? max_abs_diff_u8(ref, rgb, len) : 255;
        vf_anima_free_u8_buf(rgb);
        check(diff == 0, "anima_run_ersde3_lora_0_pixel_diff");

        // Synchronous vf_anima_generate wrapper produces valid PNG and receipt.
        const auto png_path = f.dir / "sync_out.png";
        VfAnimaRequest sync_req = req;
        const std::string png_str = png_path.string();
        sync_req.output = png_str.c_str();
        VfAnimaReceipt sync_receipt{};
        check(vf_anima_generate(&sync_req, &sync_receipt, err, sizeof(err)) == 0 &&
                  std::filesystem::is_regular_file(png_path) &&
                  std::filesystem::file_size(png_path) > 0 &&
                  sync_receipt.steps == 4,
              "anima_sync_generate_dogfoods_run_handle");

        vf_anima_run_free(run);
        check(mx::get_active_memory() == baseline_active && mx::get_cache_memory() == 0,
              "anima_run_ersde3_free_zero_memory");
    }

    // A schedule too long for the modulation table keeps the per-step route: 0-pixel-diff.
    {
        constexpr size_t kSteps = 400;
        DitConfig dcfg{};
        const Weights dw = load_dit_weights(f.transformer, dcfg);
        check(step_modulation_bytes(kSteps, dcfg, mx::bfloat16) >= adaln_projection_bytes(dw),
              "anima_long_schedule_exceeds_projection_bytes");
        std::vector<float> sigmas;
        for (size_t k = 0; k <= kSteps; ++k) {
            sigmas.push_back(1.0f - static_cast<float>(k) / kSteps);
        }
        const std::vector<ErSde3StepCoeffs> no_coeffs;
        const auto ref = run_sync_reference_rgb8(
            f, sigmas, no_coeffs, 0, kCfg, lora_scales[0], kWidth, kHeight, kSeed);
        const VfAnimaRequest req = make_run_request(
            f, te_s.c_str(), tf_s.c_str(), vae_s.c_str(),
            lora_paths, lora_scales, 1, sigmas, no_coeffs,
            0, kCfg, kWidth, kHeight, kSeed);
        void* run = nullptr;
        char err[512] = {};
        bool ok = vf_anima_run_new(&req, &run, err, sizeof(err)) == 0;
        VfAnimaRunStep step{};
        while (ok && !step.done) {
            ok = vf_anima_run_step(run, &step, err, sizeof(err)) == 0;
        }
        uint32_t w = 0;
        uint32_t h = 0;
        size_t len = 0;
        uint8_t* rgb = ok ? vf_anima_run_take_rgb8(run, &w, &h, &len, err, sizeof(err)) : nullptr;
        check(rgb != nullptr && len == ref.size() && max_abs_diff_u8(ref, rgb, len) == 0,
              "anima_run_long_schedule_0_pixel_diff");
        vf_anima_free_u8_buf(rgb);
        vf_anima_run_free(run);
        vf::sync_current_thread_streams();
        mx::clear_cache();
    }

    // 3. Mid-run cancellation after EncodeText, DenoiseStep(0), and DenoiseStep(1).
    {
        const size_t baseline_active = mx::get_active_memory();
        const std::vector<float> sigmas{1.0f, 0.7f, 0.35f, 0.0f};
        const std::vector<ErSde3StepCoeffs> coeffs = {
            {1.0f, 0.3f, 0.0f, 0.0f, 0.0f},
            {0.85f, 0.35f, -0.2f, 0.0f, 0.03f},
            {0.0f, 1.0f, 0.0f, 0.0f, 0.0f},
        };
        const VfAnimaRequest req = make_run_request(
            f, te_s.c_str(), tf_s.c_str(), vae_s.c_str(),
            lora_paths, lora_scales, 1, sigmas, coeffs,
            1, kCfg, kWidth, kHeight, kSeed + 19);

        struct CancelTarget {
            int steps_before_free;
            int32_t expected_stage;
            size_t expected_step_index;
            const char* label;
        };
        const CancelTarget targets[] = {
            {1, VF_ANIMA_STAGE_ENCODE_TEXT, 2, "anima_cancel_after_encode_text_zero_mem"},
            {8, VF_ANIMA_STAGE_DENOISE_STEP, 0, "anima_cancel_after_denoise_step0_zero_mem"},
            {9, VF_ANIMA_STAGE_DENOISE_STEP, 1, "anima_cancel_after_denoise_step1_zero_mem"},
        };

        for (const auto& t : targets) {
            void* run = nullptr;
            char err[512] = {};
            check(vf_anima_run_new(&req, &run, err, sizeof(err)) == 0 && run != nullptr, t.label);
            VfAnimaRunStep step{};
            for (int i = 0; i < t.steps_before_free; ++i) {
                check(vf_anima_run_step(run, &step, err, sizeof(err)) == 0, t.label);
            }
            check(step.stage == t.expected_stage && step.step_index == t.expected_step_index && !step.done,
                  t.label);
            vf_anima_run_free(run);
            check(mx::get_active_memory() == baseline_active && mx::get_cache_memory() == 0, t.label);
        }
    }

    const std::vector<float> sigmas{1.0f, 0.0f};
    const std::vector<ErSde3StepCoeffs> no_coeffs;
    const VfAnimaRequest req = make_run_request(
        f, te_s.c_str(), tf_s.c_str(), vae_s.c_str(),
        lora_paths, lora_scales, 1, sigmas, no_coeffs,
        0, kCfg, kWidth, kHeight, kSeed);
    for (const auto& [steps, path] : {
             std::pair{1, f.transformer},
             std::pair{2, f.transformer},
             std::pair{2, f.lora},
             std::pair{6, f.transformer},
             std::pair{6, f.lora},
             std::pair{7, f.transformer},
             std::pair{7, f.lora},
             std::pair{8, f.vae},
         }) {
        void* run = nullptr;
        char err[512] = {};
        check(vf_anima_run_new(&req, &run, err, sizeof(err)) == 0 && run != nullptr,
              "anima_run_new_before_checkpoint_swap");
        VfAnimaRunStep step{};
        for (int i = 0; i < steps; ++i) {
            check(vf_anima_run_step(run, &step, err, sizeof(err)) == 0, "anima_step_before_checkpoint_swap");
        }
        const auto replacement = f.dir / "replacement.safetensors";
        std::filesystem::copy_file(path, replacement);
        std::filesystem::rename(replacement, path);
        check(vf_anima_run_step(run, &step, err, sizeof(err)) != 0 &&
              std::string(err) == "Staged checkpoint changed: " + path.string(),
              "anima_rejects_atomic_checkpoint_replacement");
        vf_anima_run_free(run);
    }

    std::filesystem::remove_all(f.dir);
}

void test_fused_qk_norm_3d_ntk_rope_0ulp() {
    // 1. Operator-level 0-ULP parity across BF16/FP16/FP32, head_dims, and
    //    non-aligned plus 512^2 / 768^2 / 1024^2 patch token counts.
    struct Case {
        int hp;
        int wp;
        int heads;
        int head_dim;
        mx::Dtype dtype;
        const char* label;
    };
    const Case cases[] = {
        {3, 5, 4, 128, mx::bfloat16, "fused_qk_rope_bf16_3x5_d128_0ulp"},
        {3, 5, 4, 128, mx::float16, "fused_qk_rope_fp16_3x5_d128_0ulp"},
        {3, 5, 4, 128, mx::float32, "fused_qk_rope_fp32_3x5_d128_0ulp"},
        {7, 11, 2, 64, mx::bfloat16, "fused_qk_rope_bf16_7x11_d64_0ulp"},
        {7, 11, 2, 32, mx::float16, "fused_qk_rope_fp16_7x11_d32_0ulp"},
        {32, 32, 4, 128, mx::bfloat16, "fused_qk_rope_bf16_512sq_1024tok_0ulp"},
        {48, 48, 4, 128, mx::float16, "fused_qk_rope_fp16_768sq_2304tok_0ulp"},
        {64, 64, 4, 128, mx::bfloat16, "fused_qk_rope_bf16_1024sq_4096tok_0ulp"},
        {64, 64, 2, 128, mx::float32, "fused_qk_rope_fp32_1024sq_4096tok_0ulp"},
    };

    uint32_t seed = 9100;
    for (const auto& c : cases) {
        DitConfig cfg;
        cfg.num_heads = c.heads;
        cfg.head_dim = c.head_dim;
        const auto rope = build_3d_ntk_rope(c.hp, c.wp, cfg);
        const int l_img = c.hp * c.wp;

        const Array q = mx::astype(synth_f32({l_img, c.heads, c.head_dim}, seed++, 0.6f), c.dtype);
        const Array k = mx::astype(synth_f32({l_img, c.heads, c.head_dim}, seed++, 0.6f), c.dtype);
        const Array qw = mx::astype(synth_norm_f32(c.head_dim, seed++), c.dtype);
        const Array kw = mx::astype(synth_norm_f32(c.head_dim, seed++), c.dtype);

        const Array q_ref = apply_3d_ntk_rope_fp32(mx::fast::rms_norm(q, qw, cfg.norm_eps), rope);
        const Array k_ref = apply_3d_ntk_rope_fp32(mx::fast::rms_norm(k, kw, cfg.norm_eps), rope);
        const Array q_ref_bhld = mx::transpose(mx::expand_dims(q_ref, 0), {0, 2, 1, 3});
        const Array k_ref_bhld = mx::transpose(mx::expand_dims(k_ref, 0), {0, 2, 1, 3});

        const auto [q_lhd, k_lhd] =
            qk_norm_3d_ntk_rope_fused(q, k, qw, kw, rope, cfg.norm_eps, false);
        const auto [q_bhld, k_bhld] =
            qk_norm_3d_ntk_rope_fused(q, k, qw, kw, rope, cfg.norm_eps, true);

        const bool ok = bit_equal_raw(q_lhd, q_ref) && bit_equal_raw(k_lhd, k_ref) &&
                        bit_equal_raw(q_bhld, q_ref_bhld) && bit_equal_raw(k_bhld, k_ref_bhld);
        check(ok, c.label);

        // Also check cross-attention Q norm + FP32 [1, H, L, D] pack path at 0-ULP.
        const Array cq_ref = mx::astype(
            mx::transpose(mx::expand_dims(mx::fast::rms_norm(q, qw, cfg.norm_eps), 0), {0, 2, 1, 3}),
            mx::float32);
        const Array cq_fused = q_norm_pack_fp32_fused(q, qw, cfg.norm_eps);
        const std::string cross_label = std::string(c.label) + "_cross_q_pack";
        check(bit_equal_raw(cq_fused, cq_ref), cross_label.c_str());
    }

    // 2. Non-contiguous views: non-zero offset, x_step != 1 transpose/stride,
    //    strided weights/cos/sin, and negative-stride reversed slices at 0-ULP.
    {
        DitConfig cfg;
        cfg.num_heads = 3;
        cfg.head_dim = 128;
        const int hp = 3;
        const int wp = 5;
        const int l_img = hp * wp;
        const auto base_rope = build_3d_ntk_rope(hp, wp, cfg);

        // Non-zero offset + strided last dim (x_step != 1) via transpose + slice.
        const Array q_parent = synth_bf16({l_img + 2, cfg.head_dim * 2 + 2, cfg.num_heads + 1}, seed++, 0.6f);
        const Array k_parent = synth_bf16({l_img + 2, cfg.head_dim * 2 + 2, cfg.num_heads + 1}, seed++, 0.6f);
        const Array q_strided = mx::transpose(
            mx::slice(q_parent, {1, 2, 1}, {1 + l_img, 2 + cfg.head_dim * 2, 1 + cfg.num_heads}, {1, 2, 1}),
            {0, 2, 1});
        const Array k_strided = mx::transpose(
            mx::slice(k_parent, {1, 2, 1}, {1 + l_img, 2 + cfg.head_dim * 2, 1 + cfg.num_heads}, {1, 2, 1}),
            {0, 2, 1});
        const Array qw_parent = synth_norm_bf16(cfg.head_dim * 2 + 3, seed++);
        const Array kw_parent = synth_norm_bf16(cfg.head_dim * 2 + 3, seed++);
        const Array qw_strided = mx::slice(qw_parent, {1}, {1 + cfg.head_dim * 2}, {2});
        const Array kw_strided = mx::slice(kw_parent, {2}, {2 + cfg.head_dim * 2}, {2});

        const Array cos_parent = mx::concatenate({base_rope.cos, base_rope.cos}, 2);
        const Array sin_parent = mx::concatenate({base_rope.sin, base_rope.sin}, 2);
        Rope3DTable strided_rope;
        strided_rope.half_t = base_rope.half_t;
        strided_rope.half_spatial = base_rope.half_spatial;
        strided_rope.cos = mx::slice(cos_parent, {0, 0, 1}, {l_img, 1, 1 + base_rope.half_spatial * 2}, {1, 1, 2});
        strided_rope.sin = mx::slice(sin_parent, {0, 0, 1}, {l_img, 1, 1 + base_rope.half_spatial * 2}, {1, 1, 2});

        const Array q_ref = apply_3d_ntk_rope_fp32(mx::fast::rms_norm(q_strided, qw_strided, cfg.norm_eps), strided_rope);
        const Array k_ref = apply_3d_ntk_rope_fp32(mx::fast::rms_norm(k_strided, kw_strided, cfg.norm_eps), strided_rope);
        const auto [q_got, k_got] =
            qk_norm_3d_ntk_rope_fused(q_strided, k_strided, qw_strided, kw_strided, strided_rope, cfg.norm_eps, false);
        check(bit_equal_raw(q_got, q_ref) && bit_equal_raw(k_got, k_ref),
              "fused_qk_rope_noncontiguous_offset_strided_0ulp");

        const Array cq_ref = mx::astype(
            mx::transpose(mx::expand_dims(mx::fast::rms_norm(q_strided, qw_strided, cfg.norm_eps), 0), {0, 2, 1, 3}),
            mx::float32);
        const Array cq_got = q_norm_pack_fp32_fused(q_strided, qw_strided, cfg.norm_eps);
        check(bit_equal_raw(cq_got, cq_ref), "fused_cross_q_pack_noncontiguous_offset_strided_0ulp");

        // Negative-stride reversed slices on rows, last dim, weights, and cos/sin.
        // Materialize contiguous copies for the stock rms_norm reference so the
        // reference itself is unaffected by negative weight strides.
        const Array q_rev = mx::slice(q_strided, {l_img - 1, cfg.num_heads - 1, cfg.head_dim - 1},
                                      {-l_img - 1, -cfg.num_heads - 1, -cfg.head_dim - 1}, {-1, -1, -1});
        const Array k_rev = mx::slice(k_strided, {l_img - 1, cfg.num_heads - 1, cfg.head_dim - 1},
                                      {-l_img - 1, -cfg.num_heads - 1, -cfg.head_dim - 1}, {-1, -1, -1});
        const Array qw_rev = mx::slice(qw_strided, {cfg.head_dim - 1}, {-cfg.head_dim - 1}, {-1});
        const Array kw_rev = mx::slice(kw_strided, {cfg.head_dim - 1}, {-cfg.head_dim - 1}, {-1});
        Rope3DTable rev_rope;
        rev_rope.half_t = base_rope.half_t;
        rev_rope.half_spatial = base_rope.half_spatial;
        rev_rope.cos = mx::slice(base_rope.cos, {l_img - 1, 0, base_rope.half_spatial - 1},
                                 {-l_img - 1, 1, -base_rope.half_spatial - 1}, {-1, 1, -1});
        rev_rope.sin = mx::slice(base_rope.sin, {l_img - 1, 0, base_rope.half_spatial - 1},
                                 {-l_img - 1, 1, -base_rope.half_spatial - 1}, {-1, 1, -1});
        Rope3DTable rev_rope_c = rev_rope;
        rev_rope_c.cos = mx::contiguous(rev_rope.cos);
        rev_rope_c.sin = mx::contiguous(rev_rope.sin);

        const Array q_rev_c = mx::contiguous(q_rev);
        const Array k_rev_c = mx::contiguous(k_rev);
        const Array qw_rev_c = mx::contiguous(qw_rev);
        const Array kw_rev_c = mx::contiguous(kw_rev);
        const Array q_rev_ref = apply_3d_ntk_rope_fp32(mx::fast::rms_norm(q_rev_c, qw_rev_c, cfg.norm_eps), rev_rope_c);
        const Array k_rev_ref = apply_3d_ntk_rope_fp32(mx::fast::rms_norm(k_rev_c, kw_rev_c, cfg.norm_eps), rev_rope_c);
        const auto [q_rev_got, k_rev_got] =
            qk_norm_3d_ntk_rope_fused(q_rev, k_rev, qw_rev, kw_rev, rev_rope, cfg.norm_eps, false);
        check(bit_equal_raw(q_rev_got, q_rev_ref) && bit_equal_raw(k_rev_got, k_rev_ref),
              "fused_qk_rope_negative_stride_reversed_0ulp");

        const Array cq_rev_ref = mx::astype(
            mx::transpose(mx::expand_dims(mx::fast::rms_norm(q_rev_c, qw_rev_c, cfg.norm_eps), 0), {0, 2, 1, 3}),
            mx::float32);
        const Array cq_rev_got = q_norm_pack_fp32_fused(q_rev, qw_rev, cfg.norm_eps);
        check(bit_equal_raw(cq_rev_got, cq_rev_ref), "fused_cross_q_pack_negative_stride_reversed_0ulp");
    }

    // 3. Boundary cases: empty l_img == 0, invalid arguments, and unsupported head_dim fallback.
    {
        const Array q0 = mx::zeros({0, 4, 128}, mx::bfloat16);
        const Array k0 = mx::zeros({0, 4, 128}, mx::bfloat16);
        const Array w0 = mx::ones({128}, mx::bfloat16);
        Rope3DTable rope0;
        rope0.half_t = 22;
        rope0.half_spatial = 42;
        rope0.cos = mx::zeros({0, 1, 42}, mx::float32);
        rope0.sin = mx::zeros({0, 1, 42}, mx::float32);
        const auto [qo0, ko0] = qk_norm_3d_ntk_rope_fused(q0, k0, w0, w0, rope0, 1e-6f, false);
        const auto [qo1, ko1] = qk_norm_3d_ntk_rope_fused(q0, k0, w0, w0, rope0, 1e-6f, true);
        const Array cqo0 = q_norm_pack_fp32_fused(q0, w0, 1e-6f);
        check(qo0.shape() == mx::Shape{0, 4, 128} && ko0.shape() == mx::Shape{0, 4, 128} &&
                  qo1.shape() == mx::Shape{1, 4, 0, 128} && ko1.shape() == mx::Shape{1, 4, 0, 128} &&
                  cqo0.shape() == mx::Shape{1, 4, 0, 128} && cqo0.dtype() == mx::float32,
              "fused_qk_rope_empty_l0_shapes_and_dtypes");

        auto expect_invalid = [](auto&& fn, const char* label) {
            bool threw = false;
            try {
                fn();
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            check(threw, label);
        };

        // Unsupported head_dim = 96
        {
            DitConfig bad_cfg;
            bad_cfg.head_dim = 96;
            const auto bad_rope = build_3d_ntk_rope(2, 2, bad_cfg);
            const Array q96 = synth_bf16({4, 2, 96}, seed++);
            const Array k96 = synth_bf16({4, 2, 96}, seed++);
            const Array w96 = synth_norm_bf16(96, seed++);
            expect_invalid(
                [&] { (void)qk_norm_3d_ntk_rope_fused(q96, k96, w96, w96, bad_rope, 1e-6f, false); },
                "fused_qk_rope_rejects_head_dim_96");
        }
        // Dtype mismatch (q BF16 vs k FP32, and q BF16 vs q_w FP32)
        {
            DitConfig ok_cfg;
            ok_cfg.head_dim = 128;
            const auto ok_rope = build_3d_ntk_rope(2, 2, ok_cfg);
            const Array qb = synth_bf16({4, 2, 128}, seed++);
            const Array kf = synth_f32({4, 2, 128}, seed++);
            const Array wb = synth_norm_bf16(128, seed++);
            const Array wf = synth_norm_f32(128, seed++);
            expect_invalid(
                [&] { (void)qk_norm_3d_ntk_rope_fused(qb, kf, wb, wb, ok_rope, 1e-6f, false); },
                "fused_qk_rope_rejects_qk_dtype_mismatch");
            expect_invalid(
                [&] { (void)qk_norm_3d_ntk_rope_fused(qb, qb, wf, wb, ok_rope, 1e-6f, false); },
                "fused_qk_rope_rejects_weight_dtype_mismatch");
            // Non-float32 rope cos/sin
            Rope3DTable bf16_rope = ok_rope;
            bf16_rope.cos = mx::astype(ok_rope.cos, mx::bfloat16);
            expect_invalid(
                [&] { (void)qk_norm_3d_ntk_rope_fused(qb, qb, wb, wb, bf16_rope, 1e-6f, false); },
                "fused_qk_rope_rejects_non_fp32_rope");
            // Invalid rope half split
            Rope3DTable bad_split = ok_rope;
            bad_split.half_t = 20;
            expect_invalid(
                [&] { (void)qk_norm_3d_ntk_rope_fused(qb, qb, wb, wb, bad_split, 1e-6f, false); },
                "fused_qk_rope_rejects_invalid_rope_split");
        }
        // Unsupported head_dim = 24 in dit_forward_step falls back to stock path at 0-ULP
        {
            DitConfig fb_cfg;
            fb_cfg.num_layers = 1;
            fb_cfg.hidden_size = 48;
            fb_cfg.num_heads = 2;
            fb_cfg.head_dim = 24;
            fb_cfg.text_dim = 32;
            fb_cfg.ffn_size = 96;
            fb_cfg.adaln_rank = 16;
            fb_cfg.context_pad_len = 8;

            auto raw = build_raw_dit_single(fb_cfg, "net.", true, false, seed++);
            Weights w;
            DitConfig inferred{};
            normalize_anima_tensors(raw, &w, nullptr, &inferred, nullptr);
            inferred.context_pad_len = fb_cfg.context_pad_len;

            const Array latent = synth_f32({1, 16, 4, 6}, seed++, 0.35f);
            const Array ctx = synth_f32({4, fb_cfg.text_dim}, seed++, 0.25f);
            const auto rope = build_3d_ntk_rope(2, 3, inferred);
            const auto kv = precompute_cross_kv(w, ctx, inferred, true);

            Array v_default(0.0f);
            {
                ScopedEnvVar env("VESPERFORGE_ANIMA_FUSED_ROPE", nullptr);
                v_default = dit_forward_step(w, latent, kv, rope, 0.5f, inferred);
                mx::eval(v_default);
            }
            Array v_stock(0.0f);
            {
                ScopedEnvVar env("VESPERFORGE_ANIMA_FUSED_ROPE", "0");
                v_stock = dit_forward_step(w, latent, kv, rope, 0.5f, inferred);
                mx::eval(v_stock);
            }
            check(bit_equal_raw(v_default, v_stock), "dit_forward_step_unsupported_head_dim_24_fallback_0ulp");
        }
    }

    // 4. End-to-end synthetic DiT forward step: fused (default) vs VESPERFORGE_ANIMA_FUSED_ROPE=0.
    struct DitCase {
        mx::Dtype dtype;
        const char* label;
    };
    const DitCase dit_cases[] = {
        {mx::bfloat16, "dit_forward_step_fused_vs_env0_bf16_0ulp"},
        {mx::float16, "dit_forward_step_fused_vs_env0_fp16_0ulp"},
        {mx::float32, "dit_forward_step_fused_vs_env0_fp32_0ulp"},
    };
    for (const auto& dc : dit_cases) {
        DitConfig cfg;
        cfg.num_layers = 2;
        cfg.hidden_size = 512;
        cfg.num_heads = 4;
        cfg.head_dim = 128;
        cfg.text_dim = 256;
        cfg.ffn_size = 1024;
        cfg.adaln_rank = 64;
        cfg.context_pad_len = 16;

        auto raw = build_raw_dit_single(cfg, "net.", false, false, seed++);
        for (auto& [key, arr] : raw) {
            if (arr.dtype() != dc.dtype) {
                arr = mx::astype(arr, dc.dtype);
            }
        }
        Weights w;
        DitConfig inferred{};
        normalize_anima_tensors(raw, &w, nullptr, &inferred, nullptr);
        inferred.context_pad_len = cfg.context_pad_len;

        const int lat_h = 10; // 5 patches
        const int lat_w = 14; // 7 patches -> non-aligned 35 tokens
        const Array latent = synth_f32({1, 16, lat_h, lat_w}, seed++, 0.35f);
        const Array ctx = synth_f32({6, cfg.text_dim}, seed++, 0.25f);
        const auto rope = build_3d_ntk_rope(lat_h / 2, lat_w / 2, inferred);
        const auto kv = precompute_cross_kv(w, ctx, inferred, true);

        Array v_fused(0.0f);
        {
            ScopedEnvVar env("VESPERFORGE_ANIMA_FUSED_ROPE", nullptr);
            check(anima_fused_rope_enabled(), "anima_fused_rope_enabled_default_true");
            v_fused = dit_forward_step(w, latent, kv, rope, 0.5f, inferred);
            mx::eval(v_fused);
        }
        Array v_stock(0.0f);
        {
            ScopedEnvVar env("VESPERFORGE_ANIMA_FUSED_ROPE", "0");
            check(!anima_fused_rope_enabled(), "anima_fused_rope_enabled_env0_false");
            v_stock = dit_forward_step(w, latent, kv, rope, 0.5f, inferred);
            mx::eval(v_stock);
        }
        check(bit_equal_raw(v_fused, v_stock), dc.label);
    }
}

void check_anima_compile_device(const Array& output, mx::Device device, const char* label) {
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
std::vector<const void*> poison_anima_pool(const Array& proto, mx::Dtype uint_dtype, Bits qnan) {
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
              "anima pool requires raw qNaN bits");
        addresses.push_back(raw.data<Bits>());
        buffers.push_back(std::move(raw));
    }
    mx::synchronize();
    return addresses;
}

Array stock_1d_rope_ref(const Array& x, double theta) {
    const int seq = x.shape(0);
    const int dh = x.shape(2);
    const int half = dh / 2;
    std::vector<float> cos_buf(static_cast<size_t>(seq * half));
    std::vector<float> sin_buf(static_cast<size_t>(seq * half));
    for (int p = 0; p < seq; ++p) {
        for (int i = 0; i < half; ++i) {
            const double omega = std::pow(theta, -2.0 * static_cast<double>(i) / static_cast<double>(dh));
            const double angle = static_cast<double>(p) * omega;
            const size_t idx = static_cast<size_t>(p * half + i);
            cos_buf[idx] = static_cast<float>(std::cos(angle));
            sin_buf[idx] = static_cast<float>(std::sin(angle));
        }
    }
    const Array cos_arr(cos_buf.data(), {seq, 1, half}, mx::float32);
    const Array sin_arr(sin_buf.data(), {seq, 1, half}, mx::float32);
    const auto x32 = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
    const auto u1 = mx::slice(x32, {0, 0, 0}, {seq, x.shape(1), half});
    const auto u2 = mx::slice(x32, {0, 0, half}, {seq, x.shape(1), dh});
    const auto out = mx::concatenate({u1 * cos_arr - u2 * sin_arr, u2 * cos_arr + u1 * sin_arr}, -1);
    return x.dtype() == mx::float32 ? out : mx::astype(out, x.dtype());
}

template <typename Bits>
void check_conditioner_1d_rope_fusion(mx::Dtype dtype, mx::Dtype uint_dtype,
                                      Bits negative_zero, Bits qnan,
                                      Bits positive, Bits negative) {
    const int seq = 32;
    const int heads = 16;
    const int dim = 64;
    const int half = dim / 2;
    const mx::Shape shape{seq, heads, dim};
    const mx::Shape half_shape{seq, heads, half};
    const size_t n = static_cast<size_t>(seq) * heads * dim;
    std::vector<Bits> x_before(n);
    for (size_t i = 0; i < n; ++i) {
        x_before[i] = i % 3 == 0 ? positive : negative;
    }
    // At p=0, cos=1 and sin=0, so setting x[half] positive gives (-0.0)*1 - (+val)*0 = -0.0
    // and (+0.0)*1 - (+val)*0 = +0.0 without sign cancellation.
    x_before[0] = negative_zero;
    x_before[static_cast<size_t>(half)] = positive;
    x_before[1] = 0;
    x_before[static_cast<size_t>(half + 1)] = positive;
    if constexpr (std::is_same_v<Bits, uint32_t>) {
        auto pack_f32 = [](float v) {
            uint32_t bits = 0;
            std::memcpy(&bits, &v, sizeof(bits));
            return bits;
        };
        // At p=1, i=0 (angle=1.0), exact product cancellation catches one-sided FMA contraction
        // on both r1 (head 0) and r2 (head 1).
        const float s1 = static_cast<float>(std::sin(1.0));
        const float c1 = static_cast<float>(std::cos(1.0));
        const size_t row1_h0 = static_cast<size_t>(heads) * static_cast<size_t>(dim);
        const size_t row1_h1 = row1_h0 + static_cast<size_t>(dim);
        x_before[row1_h0] = pack_f32(s1);
        x_before[row1_h0 + static_cast<size_t>(half)] = pack_f32(c1);
        x_before[row1_h1] = pack_f32(c1);
        x_before[row1_h1 + static_cast<size_t>(half)] = pack_f32(-s1);
    }
    const Array x = mx::view(Array(x_before.data(), shape, uint_dtype), dtype);
    const Array x_snap = mx::view(Array(x_before.data(), shape, uint_dtype), dtype);
    const Array half_proto = mx::contiguous(mx::slice(x_snap, {0, 0, 0}, {seq, heads, half}));
    mx::eval(x, x_snap, half_proto);

    constexpr double theta = 10000.0;
    for (auto device : {mx::Device::gpu, mx::Device::cpu, mx::Device::gpu}) {
        mx::set_default_device(device);
        auto ref = stock_1d_rope_ref(x_snap, theta);
        auto ref_rot1 = mx::contiguous(mx::slice(ref, {0, 0, 0}, {seq, heads, half}));
        auto ref_rot2 = mx::contiguous(mx::slice(ref, {0, 0, half}, {seq, heads, dim}));
        auto sibling_ref = mx::negative(x_snap);
        mx::eval(ref, ref_rot1, ref_rot2, sibling_ref);
        mx::synchronize();
        check(ref_rot1.data<Bits>()[0] == negative_zero && ref_rot1.data<Bits>()[1] == 0,
              "anima 1d rope reference must preserve signed zeros at p=0");
        auto half_addresses = device == mx::Device::gpu ? poison_anima_pool(half_proto, uint_dtype, qnan)
                                                        : std::vector<const void*>{};

        auto result = apply_1d_rope_fp32(x, theta);
        auto sibling = mx::negative(x);
        const bool has_two_inputs = result.inputs().size() == 2;
        check(has_two_inputs, "anima 1d rope concatenate must take two half-width tensors");
        if (!has_two_inputs) {
            mx::set_default_device(mx::Device::gpu);
            return;
        }
        auto rot1 = result.inputs()[0];
        auto rot2 = result.inputs()[1];
        check(rot1.shape() == half_shape && rot2.shape() == half_shape,
              "anima 1d rope compiled outputs must have half-width shape");
        if (device == mx::Device::gpu) {
            check_anima_compile_device(rot1, device, "anima 1d rope rot1 must compile on the GPU");
            check_anima_compile_device(rot2, device, "anima 1d rope rot2 must compile on the GPU");
        } else {
            check_anima_compile_device(result, device, "anima 1d rope must not compile on the CPU");
        }
        mx::eval(rot1, rot2, result, sibling);
        mx::synchronize();
        check(rot1.flags().row_contiguous && rot2.flags().row_contiguous &&
                  result.flags().row_contiguous && sibling.flags().row_contiguous,
              "anima 1d rope shared consumers must produce contiguous results");
        check(std::memcmp(x.data<Bits>(), x_before.data(), x.nbytes()) == 0,
              "anima 1d rope must preserve shared input bits");
        check(std::memcmp(rot1.data<Bits>(), ref_rot1.data<Bits>(), ref_rot1.nbytes()) == 0 &&
                  std::memcmp(rot2.data<Bits>(), ref_rot2.data<Bits>(), ref_rot2.nbytes()) == 0,
              "anima 1d rope half-width outputs must match stock bitwise");
        check(std::memcmp(result.data<Bits>(), ref.data<Bits>(), ref.nbytes()) == 0 &&
                  std::memcmp(sibling.data<Bits>(), sibling_ref.data<Bits>(), sibling_ref.nbytes()) == 0,
              "anima 1d rope full-width output must match stock bitwise");
        if (device == mx::Device::gpu) {
            check(std::find(half_addresses.begin(), half_addresses.end(), rot1.data<Bits>()) !=
                          half_addresses.end() &&
                      std::find(half_addresses.begin(), half_addresses.end(), rot2.data<Bits>()) !=
                          half_addresses.end() &&
                      rot1.data<Bits>() != rot2.data<Bits>(),
                  "anima 1d rope half-width compiled outputs must reuse distinct poisoned pool addresses");
        }
    }
    mx::set_default_device(mx::Device::gpu);
}

Array dit_forward_stock_async4_ref(const Weights& w, const Array& latent_nchw,
                                   const CrossKvCache& cross_kv, const Rope3DTable& rope,
                                   const TimestepCond& tc, const DitConfig& cfg) {
    const int lat_h = latent_nchw.shape(2);
    const int lat_w = latent_nchw.shape(3);
    const int d = cfg.hidden_size;
    const int h = cfg.num_heads;
    const int dh = cfg.head_dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
    const auto trunk_dtype = vf::image_proj::infer_activation_dtype(
        w.get("blocks.0.self_attn.q_proj.weight"));
    const auto patches = patchify_latent_64(latent_nchw, cfg.patch_h, cfg.patch_w);
    const auto patches_typed = patches.dtype() == trunk_dtype ? patches : mx::astype(patches, trunk_dtype);
    Array x = vf::image_proj::linear_auto(patches_typed, w, "x_embedder.proj.1", {});
    const int l_img = x.shape(0);

    std::optional<Array> sinks;
    if (cross_kv.use_sink && cross_kv.pad_tokens > 0) {
        sinks = mx::full({h}, std::log(static_cast<float>(cross_kv.pad_tokens)), mx::float32);
    }
    const auto pack = [](const Array& a) {
        return mx::transpose(mx::expand_dims(a, 0), {0, 2, 1, 3});
    };

    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string blk = "blocks." + std::to_string(i);
        {
            const auto [shift, sc, gate] =
                compute_adaln_triple(w, tc, blk + ".adaln_modulation_self_attn", d, nullptr);
            const auto h1 = modulate_norm(
                mx::fast::layer_norm(x, std::nullopt, std::nullopt, cfg.norm_eps), sc, shift, trunk_dtype);
            auto q = mx::reshape(vf::image_proj::linear_auto(h1, w, blk + ".self_attn.q_proj", {}), {l_img, h, dh});
            auto k = mx::reshape(vf::image_proj::linear_auto(h1, w, blk + ".self_attn.k_proj", {}), {l_img, h, dh});
            const auto v = mx::reshape(vf::image_proj::linear_auto(h1, w, blk + ".self_attn.v_proj", {}), {l_img, h, dh});
            auto [qp, kp] = qk_norm_3d_ntk_rope_fused(
                q, k, w.get(blk + ".self_attn.q_norm.weight"), w.get(blk + ".self_attn.k_norm.weight"),
                rope, cfg.norm_eps, true);
            const auto attn = mx::fast::scaled_dot_product_attention(
                qp, kp, pack(v), scale, -1, "", std::nullopt, std::nullopt);
            const auto attn_flat = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {l_img, h * dh});
            x = add_gated(x, gate, vf::image_proj::linear_auto(attn_flat, w, blk + ".self_attn.output_proj", {}));
        }
        {
            const auto [shift, sc, gate] =
                compute_adaln_triple(w, tc, blk + ".adaln_modulation_cross_attn", d, nullptr);
            const auto h2 = modulate_norm(
                mx::fast::layer_norm(x, std::nullopt, std::nullopt, cfg.norm_eps), sc, shift, trunk_dtype);
            auto q = mx::reshape(vf::image_proj::linear_auto(h2, w, blk + ".cross_attn.q_proj", {}), {l_img, h, dh});
            auto q32 = q_norm_pack_fp32_fused(q, w.get(blk + ".cross_attn.q_norm.weight"), cfg.norm_eps);
            const auto& kv = cross_kv.layers[static_cast<size_t>(i)];
            auto attn = mx::fast::scaled_dot_product_attention(q32, kv.k, kv.v, scale, -1, "", std::nullopt, sinks);
            if (attn.dtype() != trunk_dtype) {
                attn = mx::astype(attn, trunk_dtype);
            }
            const auto attn_flat = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {l_img, h * dh});
            x = add_gated(x, gate, vf::image_proj::linear_auto(attn_flat, w, blk + ".cross_attn.output_proj", {}));
        }
        {
            const auto [shift, sc, gate] =
                compute_adaln_triple(w, tc, blk + ".adaln_modulation_mlp", d, nullptr);
            const auto h3 = modulate_norm(
                mx::fast::layer_norm(x, std::nullopt, std::nullopt, cfg.norm_eps), sc, shift, trunk_dtype);
            const auto ff_mid = exact_gelu(vf::image_proj::linear_auto(h3, w, blk + ".mlp.layer1", {}));
            const auto ff = vf::image_proj::linear_auto(ff_mid, w, blk + ".mlp.layer2", {});
            x = add_gated(x, gate, ff);
        }
        if ((i + 1) % 4 == 0 && (i + 1) < cfg.num_layers) {
            vf::async_eval(x);
        }
    }

    const auto final_mid = vf::image_proj::linear_auto(tc.silu_et, w, "final_layer.adaln_modulation.1", {});
    const auto final_delta = vf::image_proj::linear_auto(final_mid, w, "final_layer.adaln_modulation.2", {});
    const auto final_mod = final_delta + mx::slice(tc.t_lora, {0, 0}, {1, 2 * d});
    const auto shift_f = mx::slice(final_mod, {0, 0}, {1, d});
    const auto scale_f = mx::slice(final_mod, {0, d}, {1, 2 * d});
    const auto h_final = mx::fast::layer_norm(x, std::nullopt, std::nullopt, cfg.norm_eps) *
                             (Array(1.0f, trunk_dtype) + scale_f) +
                         shift_f;
    const auto out_tokens = vf::image_proj::linear_auto(h_final, w, "final_layer.linear", {});
    const auto out_f32 = out_tokens.dtype() == mx::float32 ? out_tokens : mx::astype(out_tokens, mx::float32);
    return unpatchify_latent_asymmetric(out_f32, cfg.latent_channels, lat_h, lat_w, cfg.patch_h, cfg.patch_w);
}

void test_fusion_dispatch_and_pipelined_eval() {
    if (!mx::is_available(mx::Device::gpu)) {
        check(false, "anima fusion and pipelined eval tests require a GPU");
        return;
    }
    mx::set_default_device(mx::Device::gpu);

    check_conditioner_1d_rope_fusion<uint16_t>(mx::float16, mx::uint16, 0x8000, 0x7e05, 0x3d4d, 0xbdab);
    check_conditioner_1d_rope_fusion<uint16_t>(mx::bfloat16, mx::uint16, 0x8000, 0x7fc5, 0x3fa7, 0xbfb5);
    check_conditioner_1d_rope_fusion<uint32_t>(mx::float32, mx::uint32, 0x80000000, 0x7fc51234, 0x3fa7ae14, 0xbfb4cccd);

    // Verify 0-layer, 1-layer, and 8-layer DiT pipelined eval parity (0-ULP + finite)
    // with matched local tensor lifetimes for stock vs pipelined peak comparison.
    ScopedEnvVar fused_rope_env("VESPERFORGE_ANIMA_FUSED_ROPE", nullptr);
    uint32_t seed = 91000;
    for (int num_layers : {0, 1, 8}) {
        DitConfig cfg;
        cfg.num_layers = num_layers > 0 ? num_layers : 1;
        cfg.hidden_size = 512;
        cfg.num_heads = 4;
        cfg.head_dim = 128;
        cfg.text_dim = 256;
        cfg.ffn_size = 1024;
        cfg.adaln_rank = 64;
        cfg.context_pad_len = 16;

        auto raw = build_raw_dit_single(cfg, "net.", false, false, seed++);
        for (auto& [key, arr] : raw) {
            if (arr.dtype() != mx::bfloat16) {
                arr = mx::astype(arr, mx::bfloat16);
            }
        }
        Weights w;
        DitConfig inferred{};
        normalize_anima_tensors(raw, &w, nullptr, &inferred, nullptr);
        inferred.context_pad_len = cfg.context_pad_len;
        inferred.num_layers = num_layers;

        const int lat_h = (num_layers == 8) ? 32 : 8;
        const int lat_w = (num_layers == 8) ? 32 : 8;
        const Array latent = synth_f32({1, 16, lat_h, lat_w}, seed++, 0.35f);
        const Array ctx = synth_f32({6, cfg.text_dim}, seed++, 0.25f);
        const auto rope = build_3d_ntk_rope(lat_h / 2, lat_w / 2, inferred);
        const auto kv = precompute_cross_kv(w, ctx, inferred, true);
        const auto tc = compute_timestep_cond(w, 0.5f, inferred, mx::bfloat16, nullptr);
        mx::eval(latent, rope.cos, rope.sin, tc.t_lora, tc.silu_et);
        mx::synchronize();

        auto run_stock = [&]() {
            auto out = dit_forward_stock_async4_ref(w, latent, kv, rope, tc, inferred);
            mx::eval(out);
            mx::synchronize();
            return out;
        };
        auto run_pipelined = [&]() {
            auto out = dit_forward_modulated(
                w, latent, kv, rope, compute_step_modulation(w, tc, inferred), inferred);
            mx::eval(out);
            mx::synchronize();
            return out;
        };

        // Warmup both paths before measuring.
        (void)run_stock();
        (void)run_pipelined();

        auto measure = [&](auto&& fn) {
            mx::synchronize();
            mx::clear_cache();
            const size_t active = mx::get_active_memory();
            mx::reset_peak_memory();
            auto out = fn();
            const size_t peak = mx::get_peak_memory();
            check(peak >= active, "anima dit peak fell below active bytes");
            return std::pair{std::move(out), peak - active};
        };

        size_t stock_peak = 0;
        mx::Shape ref_shape;
        mx::Dtype ref_dtype = mx::float32;
        std::vector<uint8_t> ref_bytes;
        {
            const auto [ref_out, peak] = measure(run_stock);
            stock_peak = peak;
            auto ref_c = mx::contiguous(ref_out);
            mx::eval(ref_c);
            mx::synchronize();
            ref_shape = ref_c.shape();
            ref_dtype = ref_c.dtype();
            ref_bytes.resize(ref_c.nbytes());
            std::memcpy(ref_bytes.data(), ref_c.data<void>(), ref_bytes.size());
        }
        const auto [pipe_out, pipe_peak] = measure(run_pipelined);
        auto pipe_c = mx::contiguous(pipe_out);
        auto finite = mx::all(mx::isfinite(pipe_c));
        mx::eval(pipe_c, finite);
        mx::synchronize();
        const bool exact = pipe_c.shape() == ref_shape && pipe_c.dtype() == ref_dtype &&
                           pipe_c.nbytes() == ref_bytes.size() &&
                           std::memcmp(pipe_c.data<void>(), ref_bytes.data(), ref_bytes.size()) == 0;
        const std::string tag = "dit_pipelined_eval_layers_" + std::to_string(num_layers) + "_0ulp_finite";
        check(finite.item<bool>() && exact, tag.c_str());
        if (num_layers == 8) {
            std::printf("anima dit 8L stock peak=%zu pipelined peak=%zu bytes\n", stock_peak, pipe_peak);
            check(pipe_peak <= stock_peak, "anima dit 8L pipelined peak must not exceed stock");
        }
    }
}

void test_anima_fused_layernorm_adaln_0ulp_and_guards() {
    auto make_bf16_u16 = [](const std::vector<uint16_t>& bits, const mx::Shape& shape) {
        auto buf = mx::allocator::malloc(bits.size() * sizeof(uint16_t));
        std::memcpy(buf.buffer().raw_ptr(), bits.data(), bits.size() * sizeof(uint16_t));
        return Array(std::move(buf), shape, mx::bfloat16);
    };
    struct ScopedDeviceAnima {
        mx::Device prev;
        explicit ScopedDeviceAnima(mx::Device next) : prev(mx::default_device()) {
            mx::set_default_device(next);
        }
        ~ScopedDeviceAnima() { mx::set_default_device(prev); }
    };
    constexpr float eps = 1e-6f;

    // (a) Bounded finite rows, row-isolated extreme rows, and isolated qNaN rows across widths.
    for (int d : {256, 2048, 3072, 4096}) {
        constexpr int rows = 17;
        static constexpr uint16_t kBounded[] = {0x3f80, 0xbf80, 0x3f00, 0xbf00, 0x4040, 0xc040, 0x3d80, 0xbd80};
        uint32_t s = 20261224u + static_cast<uint32_t>(d);
        auto fill_bits = [&](const uint16_t* tbl, size_t n) {
            std::vector<uint16_t> out(n);
            for (auto& v : out) {
                s = s * 1664525u + 1013904223u;
                v = tbl[(s >> 16) % 8];
            }
            return out;
        };
        const size_t mat_n = static_cast<size_t>(rows) * static_cast<size_t>(d);
        const size_t vec_n = static_cast<size_t>(d);
        auto b_bits = fill_bits(kBounded, mat_n);
        Array xb = make_bf16_u16(b_bits, {rows, d});
        Array ub = make_bf16_u16(fill_bits(kBounded, mat_n), {rows, d});
        Array gb = make_bf16_u16(fill_bits(kBounded, vec_n), {1, d});
        Array scb = make_bf16_u16(fill_bits(kBounded, vec_n), {1, d});
        Array shb = make_bf16_u16(fill_bits(kBounded, vec_n), {1, d});

        // Row-isolated extremes so +/-BF16_MAX never mix in one row.
        auto ext_bits = b_bits;
        auto set_row = [&](int r, uint16_t val) {
            for (int c = 0; c < d; ++c) {
                ext_bits[static_cast<size_t>(r) * static_cast<size_t>(d) + static_cast<size_t>(c)] = val;
            }
        };
        set_row(0, 0x8000); // -0.0 constant row
        set_row(1, 0x0000); // +0.0 constant row
        set_row(2, 0x0001); // +min subnormal
        set_row(3, 0x8001); // -min subnormal
        set_row(4, 0x7f7f); // +BF16_MAX only
        set_row(5, 0xff7f); // -BF16_MAX only
        Array xe = make_bf16_u16(ext_bits, {rows, d});
        Array ue = mx::zeros({rows, d}, mx::bfloat16);
        auto nan_bits = b_bits;
        nan_bits[3 * static_cast<size_t>(d) + 7] = 0x7fc0;
        nan_bits[9 * static_cast<size_t>(d) + 19] = 0xffc0;
        Array xn = make_bf16_u16(nan_bits, {rows, d});
        mx::eval(xb, ub, gb, scb, shb, xe, ue, xn);
        mx::synchronize();

        {
            ScopedEnvVar en("VESPERFORGE_ANIMA_FUSED_NORM", "1");
            const uint64_t r0 = gated_residual_layernorm_adaln_fused_hit_count();
            const uint64_t l0 = layernorm_adaln_fused_hit_count();
            auto [gy, gh] = gated_residual_layernorm_adaln_fused(xb, gb, ub, scb, shb, eps, mx::bfloat16);
            Array gl = layernorm_adaln_fused(xb, scb, shb, eps, mx::bfloat16);
            const uint64_t rh = gated_residual_layernorm_adaln_fused_hit_count() - r0;
            const uint64_t lh = layernorm_adaln_fused_hit_count() - l0;
            Array ry(0.0f), rh_ref(0.0f), rl(0.0f);
            {
                ScopedEnvVar dis("VESPERFORGE_ANIMA_FUSED_NORM", "0");
                std::tie(ry, rh_ref) = gated_residual_layernorm_adaln_fused(xb, gb, ub, scb, shb, eps, mx::bfloat16);
                rl = layernorm_adaln_fused(xb, scb, shb, eps, mx::bfloat16);
            }
            Array gh32 = mx::astype(gh, mx::float32);
            Array fin = mx::all(mx::isfinite(gh32));
            Array nz = mx::any(mx::not_equal(gh32, Array(0.0f, mx::float32)));
            mx::eval(fin, nz);
            check(rh == 1 && lh == 1 && fin.item<bool>() && nz.item<bool>() &&
                      bit_equal_raw(gy, ry) && bit_equal_raw(gh, rh_ref) && bit_equal_raw(gl, rl),
                  "anima_fused_ln_adaln_bounded_finite_0ulp");
        }
        {
            ScopedEnvVar en("VESPERFORGE_ANIMA_FUSED_NORM", "1");
            const uint64_t r0 = gated_residual_layernorm_adaln_fused_hit_count();
            const uint64_t l0 = layernorm_adaln_fused_hit_count();
            auto [gy, gh] = gated_residual_layernorm_adaln_fused(xe, gb, ue, scb, shb, eps, mx::bfloat16);
            Array gl = layernorm_adaln_fused(xe, scb, shb, eps, mx::bfloat16);
            const uint64_t rh = gated_residual_layernorm_adaln_fused_hit_count() - r0;
            const uint64_t lh = layernorm_adaln_fused_hit_count() - l0;
            Array ry(0.0f), rh_ref(0.0f), rl(0.0f);
            {
                ScopedEnvVar dis("VESPERFORGE_ANIMA_FUSED_NORM", "0");
                std::tie(ry, rh_ref) = gated_residual_layernorm_adaln_fused(xe, gb, ue, scb, shb, eps, mx::bfloat16);
                rl = layernorm_adaln_fused(xe, scb, shb, eps, mx::bfloat16);
            }
            check(rh == 1 && lh == 1 && bit_equal_raw(gy, ry) && bit_equal_raw(gh, rh_ref) && bit_equal_raw(gl, rl),
                  "anima_fused_ln_adaln_extreme_finite_0ulp");
        }
        {
            ScopedEnvVar en("VESPERFORGE_ANIMA_FUSED_NORM", "1");
            const uint64_t r0 = gated_residual_layernorm_adaln_fused_hit_count();
            const uint64_t l0 = layernorm_adaln_fused_hit_count();
            auto [gy, gh] = gated_residual_layernorm_adaln_fused(xn, gb, ub, scb, shb, eps, mx::bfloat16);
            Array gl = layernorm_adaln_fused(xn, scb, shb, eps, mx::bfloat16);
            const uint64_t rh = gated_residual_layernorm_adaln_fused_hit_count() - r0;
            const uint64_t lh = layernorm_adaln_fused_hit_count() - l0;
            Array ry(0.0f), rh_ref(0.0f), rl(0.0f);
            {
                ScopedEnvVar dis("VESPERFORGE_ANIMA_FUSED_NORM", "0");
                std::tie(ry, rh_ref) = gated_residual_layernorm_adaln_fused(xn, gb, ub, scb, shb, eps, mx::bfloat16);
                rl = layernorm_adaln_fused(xn, scb, shb, eps, mx::bfloat16);
            }
            check(rh == 1 && lh == 1 && bit_equal_raw(gy, ry) && bit_equal_raw(gh, rh_ref) && bit_equal_raw(gl, rl),
                  "anima_fused_ln_adaln_isolated_qnan_0ulp");
        }
    }

    // (b) 1D {1 + n} offset slice for both gated_residual_layernorm_adaln_fused and layernorm_adaln_fused.
    {
        constexpr int rows = 4;
        constexpr int d = 256;
        const int total = rows * d;
        Array base_x = mx::random::normal({1 + total}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(9301));
        Array base_u = mx::random::normal({1 + total}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(9302));
        Array g = mx::random::normal({1, d}, mx::bfloat16, 0.0f, 0.5f, mx::random::key(9303));
        Array sc = mx::random::normal({1, d}, mx::bfloat16, 0.0f, 0.25f, mx::random::key(9304));
        Array sh = mx::random::normal({1, d}, mx::bfloat16, 0.0f, 0.25f, mx::random::key(9305));
        mx::eval(base_x, base_u, g, sc, sh);
        mx::synchronize();
        Array xs = mx::reshape(mx::slice(base_x, {1}, {1 + total}), {rows, d});
        Array us = mx::reshape(mx::slice(base_u, {1}, {1 + total}), {rows, d});
        mx::eval(xs, us);
        mx::synchronize();
        const uintptr_t px = reinterpret_cast<uintptr_t>(xs.data<void>());
        check(xs.flags().row_contiguous && (px % 8u) == 2u,
              "anima_offset_slice_row_contiguous_ptr_mod8_eq2");
        ScopedEnvVar en("VESPERFORGE_ANIMA_FUSED_NORM", "1");
        const uint64_t r0 = gated_residual_layernorm_adaln_fused_hit_count();
        const uint64_t l0 = layernorm_adaln_fused_hit_count();
        auto [gy, gh] = gated_residual_layernorm_adaln_fused(xs, g, us, sc, sh, eps, mx::bfloat16);
        Array gl = layernorm_adaln_fused(xs, sc, sh, eps, mx::bfloat16);
        const uint64_t rhits = gated_residual_layernorm_adaln_fused_hit_count() - r0;
        const uint64_t lhits = layernorm_adaln_fused_hit_count() - l0;
        Array ry(0.0f), rh(0.0f), rl(0.0f);
        {
            ScopedEnvVar dis("VESPERFORGE_ANIMA_FUSED_NORM", "0");
            std::tie(ry, rh) = gated_residual_layernorm_adaln_fused(xs, g, us, sc, sh, eps, mx::bfloat16);
            rl = layernorm_adaln_fused(xs, sc, sh, eps, mx::bfloat16);
        }
        check(rhits == 1 && lhits == 1 && bit_equal_raw(gy, ry) && bit_equal_raw(gh, rh) && bit_equal_raw(gl, rl),
              "anima_offset_slice_fused_0ulp");
    }

    // (c) 8-block qNaN poison pool reuse for both kernels.
    {
        constexpr int rows = 8;
        constexpr int d = 2048;
        Array x = mx::random::normal({rows, d}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(9306));
        Array u = mx::random::normal({rows, d}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(9307));
        Array g = mx::random::normal({1, d}, mx::bfloat16, 0.0f, 0.5f, mx::random::key(9308));
        Array sc = mx::random::normal({1, d}, mx::bfloat16, 0.0f, 0.25f, mx::random::key(9309));
        Array sh = mx::random::normal({1, d}, mx::bfloat16, 0.0f, 0.25f, mx::random::key(9310));
        mx::eval(x, u, g, sc, sh);
        mx::synchronize();
        mx::clear_cache();
        std::vector<uintptr_t> poisoned;
        {
            std::vector<Array> blocks;
            for (int i = 0; i < 8; ++i) {
                blocks.push_back(mx::full({rows, d}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16));
            }
            mx::eval(blocks);
            mx::synchronize();
            for (const auto& b : blocks) {
                poisoned.push_back(reinterpret_cast<uintptr_t>(b.data<void>()));
            }
        }
        mx::synchronize();
        ScopedEnvVar en("VESPERFORGE_ANIMA_FUSED_NORM", "1");
        const uint64_t r0 = gated_residual_layernorm_adaln_fused_hit_count();
        const uint64_t l0 = layernorm_adaln_fused_hit_count();
        auto [gy, gh] = gated_residual_layernorm_adaln_fused(x, g, u, sc, sh, eps, mx::bfloat16);
        Array gl = layernorm_adaln_fused(x, sc, sh, eps, mx::bfloat16);
        const uint64_t rhits = gated_residual_layernorm_adaln_fused_hit_count() - r0;
        const uint64_t lhits = layernorm_adaln_fused_hit_count() - l0;
        mx::eval(gy, gh, gl);
        mx::synchronize();
        const uintptr_t ay = reinterpret_cast<uintptr_t>(gy.data<void>());
        const uintptr_t ah = reinterpret_cast<uintptr_t>(gh.data<void>());
        const uintptr_t al = reinterpret_cast<uintptr_t>(gl.data<void>());
        const bool reused = (std::find(poisoned.begin(), poisoned.end(), ay) != poisoned.end()) &&
                            (std::find(poisoned.begin(), poisoned.end(), ah) != poisoned.end()) &&
                            (std::find(poisoned.begin(), poisoned.end(), al) != poisoned.end());
        Array ry(0.0f), rh(0.0f), rl(0.0f);
        {
            ScopedEnvVar dis("VESPERFORGE_ANIMA_FUSED_NORM", "0");
            std::tie(ry, rh) = gated_residual_layernorm_adaln_fused(x, g, u, sc, sh, eps, mx::bfloat16);
            rl = layernorm_adaln_fused(x, sc, sh, eps, mx::bfloat16);
        }
        check(rhits == 1 && lhits == 1 && reused &&
                  bit_equal_raw(gy, ry) && bit_equal_raw(gh, rh) && bit_equal_raw(gl, rl),
              "anima_fused_ln_adaln_qnan_pool_reuse_0ulp");
    }

    // (d) Unevaluated lazy positive Slice (hits==1) and lazy negative views (0 hits) for both kernels.
    {
        constexpr int d = 256;
        Array src = mx::random::normal({8, d * 2}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(9311));
        Array src_d = mx::random::normal({8, d}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(9321));
        Array g = mx::random::normal({1, d}, mx::bfloat16, 0.0f, 0.5f, mx::random::key(9312));
        Array sc = mx::random::normal({1, d}, mx::bfloat16, 0.0f, 0.25f, mx::random::key(9313));
        Array sh = mx::random::normal({1, d}, mx::bfloat16, 0.0f, 0.25f, mx::random::key(9314));
        mx::eval(src, src_d, g, sc, sh);
        mx::synchronize();
        {
            auto make_pos = [&]() { return mx::slice(src_d, {2, 0}, {6, d}); };
            ScopedEnvVar en("VESPERFORGE_ANIMA_FUSED_NORM", "1");
            Array lx = make_pos();
            Array lu = make_pos();
            Array lx2 = make_pos();
            check(!lx.is_available() && lx.status() == Array::Status::unscheduled,
                  "anima_lazy_pos_slice_unscheduled");
            const uint64_t r0 = gated_residual_layernorm_adaln_fused_hit_count();
            const uint64_t l0 = layernorm_adaln_fused_hit_count();
            auto [gy, gh] = gated_residual_layernorm_adaln_fused(lx, g, lu, sc, sh, eps, mx::bfloat16);
            Array gl = layernorm_adaln_fused(lx2, sc, sh, eps, mx::bfloat16);
            const uint64_t rh = gated_residual_layernorm_adaln_fused_hit_count() - r0;
            const uint64_t lh = layernorm_adaln_fused_hit_count() - l0;
            Array ry(0.0f), rh_ref(0.0f), rl(0.0f);
            {
                ScopedEnvVar dis("VESPERFORGE_ANIMA_FUSED_NORM", "0");
                std::tie(ry, rh_ref) = gated_residual_layernorm_adaln_fused(make_pos(), g, make_pos(), sc, sh, eps, mx::bfloat16);
                rl = layernorm_adaln_fused(make_pos(), sc, sh, eps, mx::bfloat16);
            }
            check(rh == 1 && lh == 1 && bit_equal_raw(gy, ry) && bit_equal_raw(gh, rh_ref) && bit_equal_raw(gl, rl),
                  "anima_lazy_pos_slice_hits_0ulp");
        }
        auto check_lazy_neg = [&](auto factory, const char* msg) {
            ScopedEnvVar en("VESPERFORGE_ANIMA_FUSED_NORM", "1");
            Array lx = factory();
            Array lu = factory();
            Array lx2 = factory();
            check(!lx.is_available() && lx.status() == Array::Status::unscheduled,
                  "anima_lazy_neg_must_be_unscheduled");
            const uint64_t r0 = gated_residual_layernorm_adaln_fused_hit_count();
            const uint64_t l0 = layernorm_adaln_fused_hit_count();
            auto [gy, gh] = gated_residual_layernorm_adaln_fused(lx, g, lu, sc, sh, eps, mx::bfloat16);
            Array gl = layernorm_adaln_fused(lx2, sc, sh, eps, mx::bfloat16);
            const uint64_t rh = gated_residual_layernorm_adaln_fused_hit_count() - r0;
            const uint64_t lh = layernorm_adaln_fused_hit_count() - l0;
            Array ry(0.0f), rh_ref(0.0f), rl(0.0f);
            {
                ScopedEnvVar dis("VESPERFORGE_ANIMA_FUSED_NORM", "0");
                std::tie(ry, rh_ref) = gated_residual_layernorm_adaln_fused(factory(), g, factory(), sc, sh, eps, mx::bfloat16);
                rl = layernorm_adaln_fused(factory(), sc, sh, eps, mx::bfloat16);
            }
            check(rh == 0 && lh == 0 && bit_equal_raw(gy, ry) && bit_equal_raw(gh, rh_ref) && bit_equal_raw(gl, rl), msg);
        };
        check_lazy_neg([&]() { return mx::slice(src, {7, 0}, {0, d * 2}, {-1, 2}); },
                       "anima_lazy_strided_fallback_0hits_0ulp");
        check_lazy_neg([&]() { return mx::copy(mx::slice(src, {0, 0}, {8, d * 2}, {1, 2})); },
                       "anima_lazy_copy_strided_0hits_0ulp");
        check_lazy_neg([&]() { return mx::full({4, d}, mx::slice(src_d, {0, 0}, {1, d}), mx::bfloat16); },
                       "anima_lazy_full_row_0hits_0ulp");
        check_lazy_neg([&]() { return mx::split(src, 2, 1)[0]; },
                       "anima_lazy_split_0hits_0ulp");
        check_lazy_neg([&]() {
            return mx::astype(mx::transpose(mx::random::normal({d, 4}, mx::float32, 0.0f, 1.0f, mx::random::key(9322)), {1, 0}), mx::bfloat16);
        }, "anima_lazy_astype_transpose_0hits_0ulp");
    }

    // (e) Single-factor negative guards: env=0, CPU, unsupported width (128), FP32 dtype, ndim==3 [1,1,D].
    {
        Array x_ok = mx::random::normal({4, 256}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(9315));
        Array g_ok = mx::random::normal({1, 256}, mx::bfloat16, 0.0f, 0.5f, mx::random::key(9316));
        Array g_3d = mx::reshape(g_ok, {1, 1, 256});
        Array x_128 = mx::random::normal({4, 128}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(9317));
        Array g_128 = mx::random::normal({1, 128}, mx::bfloat16, 0.0f, 0.5f, mx::random::key(9318));
        Array x_f32 = mx::astype(x_ok, mx::float32);
        Array g_f32 = mx::astype(g_ok, mx::float32);
        mx::eval(x_ok, g_ok, g_3d, x_128, g_128, x_f32, g_f32);
        mx::synchronize();
        {
            ScopedEnvVar dis("VESPERFORGE_ANIMA_FUSED_NORM", "0");
            const uint64_t r0 = gated_residual_layernorm_adaln_fused_hit_count();
            const uint64_t l0 = layernorm_adaln_fused_hit_count();
            auto [gy, gh] = gated_residual_layernorm_adaln_fused(x_ok, g_ok, x_ok, g_ok, g_ok, eps, mx::bfloat16);
            mx::eval(gy, gh);
            check(gated_residual_layernorm_adaln_fused_hit_count() == r0 &&
                      layernorm_adaln_fused_hit_count() == l0,
                  "anima_fused_norm_env0_zero_hits");
        }
        {
            ScopedDeviceAnima cpu(mx::Device::cpu);
            const uint64_t r0 = gated_residual_layernorm_adaln_fused_hit_count();
            const uint64_t l0 = layernorm_adaln_fused_hit_count();
            auto [gy, gh] = gated_residual_layernorm_adaln_fused(x_ok, g_ok, x_ok, g_ok, g_ok, eps, mx::bfloat16);
            mx::eval(gy, gh);
            check(gated_residual_layernorm_adaln_fused_hit_count() == r0 &&
                      layernorm_adaln_fused_hit_count() == l0,
                  "anima_fused_norm_cpu_zero_hits");
        }
        {
            ScopedEnvVar en("VESPERFORGE_ANIMA_FUSED_NORM", "1");
            const uint64_t r0 = gated_residual_layernorm_adaln_fused_hit_count();
            const uint64_t l0 = layernorm_adaln_fused_hit_count();
            auto [g1, h1] = gated_residual_layernorm_adaln_fused(x_128, g_128, x_128, g_128, g_128, eps, mx::bfloat16);
            auto [g2, h2] = gated_residual_layernorm_adaln_fused(x_f32, g_f32, x_f32, g_f32, g_f32, eps, mx::float32);
            auto [g3, h3] = gated_residual_layernorm_adaln_fused(x_ok, g_3d, x_ok, g_ok, g_ok, eps, mx::bfloat16);
            Array g4 = layernorm_adaln_fused(x_ok, g_3d, g_ok, eps, mx::bfloat16);
            mx::eval(g1, h1, g2, h2, g3, h3, g4);
            check(gated_residual_layernorm_adaln_fused_hit_count() == r0 &&
                      layernorm_adaln_fused_hit_count() == l0,
                  "anima_fused_norm_invalid_width_dtype_or_ndim3_zero_hits");
        }
    }
}

void test_anima_fused_exact_gelu_0ulp_and_guards() {
    auto stock_gelu = [](const Array& x) {
        constexpr float kInvSqrt2 = 0.70710678118654752440f;
        const auto x32 = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
        const auto y32 = Array(0.5f, mx::float32) * x32 *
                         (Array(1.0f, mx::float32) + mx::erf(x32 * Array(kInvSqrt2, mx::float32)));
        return x.dtype() == mx::float32 ? y32 : mx::astype(y32, x.dtype());
    };

    // 1. Bytewise 0-ULP parity across <8-element, odd, non-multiple-of-4, and aligned shapes,
    // including -0.0, qNaN, and large magnitude entries, plus env=1 / env=0 hit-count checks.
    for (auto [rows, cols, expect_hit] : std::vector<std::tuple<int, int, bool>>{
             {1, 5, false}, {3, 7, true}, {5, 13, true}, {17, 256, true}}) {
        std::vector<float> vals(static_cast<size_t>(rows * cols));
        for (size_t i = 0; i < vals.size(); ++i) {
            if (i % 17 == 0) {
                vals[i] = -0.0f;
            } else if (i % 23 == 0) {
                vals[i] = std::numeric_limits<float>::quiet_NaN();
            } else if (i % 31 == 0) {
                vals[i] = -14.5f;
            } else if (i % 37 == 0) {
                vals[i] = 14.5f;
            } else {
                vals[i] = static_cast<float>(static_cast<int>((i * 41 + 7) % 257) - 128) * 0.0625f;
            }
        }
        Array x = mx::astype(Array(vals.data(), {rows, cols}, mx::float32), mx::bfloat16);
        mx::eval(x);
        Array ref = stock_gelu(x);
        {
            ScopedEnvVar en("VESPERFORGE_ANIMA_FUSED_GELU", "1");
            const uint64_t h0 = exact_gelu_fused_hit_count();
            Array got = exact_gelu(x);
            const uint64_t dh = exact_gelu_fused_hit_count() - h0;
            check(dh == (expect_hit ? 1ULL : 0ULL) && bit_equal_raw(got, ref),
                  "anima_fused_gelu_env1_0ulp_and_hits");
        }
        {
            ScopedEnvVar dis("VESPERFORGE_ANIMA_FUSED_GELU", "0");
            const uint64_t h0 = exact_gelu_fused_hit_count();
            Array got = exact_gelu(x);
            const uint64_t dh = exact_gelu_fused_hit_count() - h0;
            check(dh == 0ULL && bit_equal_raw(got, ref),
                  "anima_fused_gelu_env0_zero_hits_and_0ulp");
        }
    }

    // 1b. Exhaustive 65,536 BF16 bit-pattern parity sweep (includes +-0, +-Inf, subnormals, qNaN).
    {
        std::vector<uint16_t> all_bits(65536u);
        for (uint32_t b = 0; b < 65536u; ++b) {
            all_bits[b] = static_cast<uint16_t>(b);
        }
        Array x_all = mx::view(Array(all_bits.data(), {256, 256}, mx::uint16), mx::bfloat16);
        mx::eval(x_all);
        Array ref_all = stock_gelu(x_all);
        ScopedEnvVar en("VESPERFORGE_ANIMA_FUSED_GELU", "1");
        const uint64_t h0 = exact_gelu_fused_hit_count();
        Array got_all = exact_gelu(x_all);
        const uint64_t dh = exact_gelu_fused_hit_count() - h0;
        check(dh == 1ULL && bit_equal_raw(got_all, ref_all),
              "anima_fused_gelu_exhaustive_65536_bf16_0ulp");
    }

    // 1c. Real DiT block path hit assertion (env=1 hits once per block, env=0 hits 0, bytewise 0-ULP).
    {
        DitConfig cfg;
        cfg.num_layers = 2;
        cfg.hidden_size = 512;
        cfg.num_heads = 4;
        cfg.head_dim = 128;
        cfg.text_dim = 256;
        cfg.ffn_size = 1024;
        cfg.adaln_rank = 64;
        cfg.context_pad_len = 16;
        auto raw = build_raw_dit_single(cfg, "net.", false, false, 9451u);
        for (auto& [key, arr] : raw) {
            if (arr.dtype() != mx::bfloat16) {
                arr = mx::astype(arr, mx::bfloat16);
            }
        }
        Weights w;
        DitConfig inferred{};
        normalize_anima_tensors(raw, &w, nullptr, &inferred, nullptr);
        inferred.context_pad_len = cfg.context_pad_len;
        const Array latent = synth_f32({1, 16, 10, 14}, 9452u, 0.35f);
        const Array ctx = synth_f32({6, cfg.text_dim}, 9453u, 0.25f);
        const auto rope = build_3d_ntk_rope(5, 7, inferred);
        const auto kv = precompute_cross_kv(w, ctx, inferred, true);

        Array v_fused(0.0f);
        {
            ScopedEnvVar en("VESPERFORGE_ANIMA_FUSED_GELU", "1");
            const uint64_t h0 = exact_gelu_fused_hit_count();
            v_fused = dit_forward_step(w, latent, kv, rope, 0.5f, inferred);
            mx::eval(v_fused);
            const uint64_t dh = exact_gelu_fused_hit_count() - h0;
            check(dh == static_cast<uint64_t>(inferred.num_layers),
                  "anima_fused_gelu_dit_block_env1_hits_every_block");
        }
        Array v_stock(0.0f);
        {
            ScopedEnvVar dis("VESPERFORGE_ANIMA_FUSED_GELU", "0");
            const uint64_t h0 = exact_gelu_fused_hit_count();
            v_stock = dit_forward_step(w, latent, kv, rope, 0.5f, inferred);
            mx::eval(v_stock);
            const uint64_t dh = exact_gelu_fused_hit_count() - h0;
            check(dh == 0ULL && bit_equal_raw(v_fused, v_stock),
                  "anima_fused_gelu_dit_block_env0_zero_hits_and_0ulp");
        }
    }

    // 2. True non-contiguous lazy transpose negative test (no length-1 axes), preceded by
    // a contiguous positive witness of identical shape.
    {
        constexpr int rows = 7;
        constexpr int cols = 11;
        Array base = mx::astype(
            mx::random::normal({cols, rows}, mx::float32, 0.0f, 1.5f, mx::random::key(9401)),
            mx::bfloat16);
        Array contig = mx::astype(
            mx::random::normal({rows, cols}, mx::float32, 0.0f, 1.5f, mx::random::key(9402)),
            mx::bfloat16);
        mx::eval(base, contig);
        ScopedEnvVar en("VESPERFORGE_ANIMA_FUSED_GELU", "1");

        const uint64_t h0 = exact_gelu_fused_hit_count();
        Array pos = exact_gelu(contig);
        check(exact_gelu_fused_hit_count() - h0 == 1ULL && bit_equal_raw(pos, stock_gelu(contig)),
              "anima_fused_gelu_contiguous_positive_witness");

        Array lazy_t = mx::transpose(base, {1, 0});
        const uint64_t h1 = exact_gelu_fused_hit_count();
        Array neg = exact_gelu(lazy_t);
        check(exact_gelu_fused_hit_count() - h1 == 0ULL && bit_equal_raw(neg, stock_gelu(lazy_t)),
              "anima_fused_gelu_lazy_transpose_negative");

        Array lazy_cos_t = mx::astype(mx::cos(mx::astype(mx::transpose(base, {1, 0}), mx::float32)), mx::bfloat16);
        const uint64_t h2 = exact_gelu_fused_hit_count();
        Array neg_cos = exact_gelu(lazy_cos_t);
        check(exact_gelu_fused_hit_count() - h2 == 0ULL && bit_equal_raw(neg_cos, stock_gelu(lazy_cos_t)),
              "anima_fused_gelu_lazy_cos_transpose_negative");
    }

    // 3. Direct CPU negative test under env=1.
    {
        struct ScopedDev {
            mx::Device prev;
            explicit ScopedDev(mx::Device d) : prev(mx::default_device()) { mx::set_default_device(d); }
            ~ScopedDev() { mx::set_default_device(prev); }
        };
        ScopedDev cpu(mx::Device::cpu);
        ScopedEnvVar en("VESPERFORGE_ANIMA_FUSED_GELU", "1");
        Array x_cpu = mx::astype(
            mx::random::normal({5, 13}, mx::float32, 0.0f, 1.5f, mx::random::key(9403)),
            mx::bfloat16);
        mx::eval(x_cpu);
        const uint64_t h0 = exact_gelu_fused_hit_count();
        Array got = exact_gelu(x_cpu);
        const uint64_t dh = exact_gelu_fused_hit_count() - h0;
        Array ref = stock_gelu(x_cpu);
        check(dh == 0ULL && bit_equal_raw(got, ref),
              "anima_fused_gelu_cpu_negative_zero_hits_and_0ulp");
    }
}

void test_anima_fused_quant_h256_0ulp_and_guards() {
    auto make_w8a8 = [](Weights& w, const std::string& prefix, int out_n, int in_k, uint32_t seed) {
        Array wt = mx::random::randint(-120, 121, {out_n, in_k}, mx::int8, mx::random::key(seed));
        Array ws = mx::random::uniform(0.005f, 0.02f, {out_n}, mx::float32, mx::random::key(seed + 1));
        const std::string cq = R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256})";
        std::vector<uint8_t> cq_bytes(cq.begin(), cq.end());
        Array cqa(cq_bytes.data(), {static_cast<int>(cq_bytes.size())}, mx::uint8);
        mx::eval(wt, ws, cqa);
        w.tensors.emplace(prefix + ".weight", std::move(wt));
        w.tensors.emplace(prefix + ".weight_scale", std::move(ws));
        w.tensors.emplace(prefix + ".comfy_quant", std::move(cqa));
    };
    auto check_qx_equal = [&](const vf::image_proj::RotatedQuantActivation& a,
                              const vf::image_proj::RotatedQuantActivation& b) -> bool {
        if (!bit_equal_raw(a.x_q, b.x_q)) {
            return false;
        }
        if (a.x_scale.shape() != b.x_scale.shape() || a.x_scale.dtype() != b.x_scale.dtype()) {
            return false;
        }
        auto ac = mx::contiguous(a.x_scale);
        auto bc = mx::contiguous(b.x_scale);
        mx::eval(ac, bc);
        const float* pa = ac.data<float>();
        const float* pb = bc.data<float>();
        for (size_t i = 0; i < ac.size(); ++i) {
            if (std::isnan(pa[i]) && std::isnan(pb[i])) {
                continue;
            }
            uint32_t ua = 0, ub = 0;
            std::memcpy(&ua, pa + i, sizeof(uint32_t));
            std::memcpy(&ub, pb + i, sizeof(uint32_t));
            if (ua != ub) {
                return false;
            }
        }
        return true;
    };
    struct ScopedDev {
        mx::Device prev;
        explicit ScopedDev(mx::Device d) : prev(mx::default_device()) { mx::set_default_device(d); }
        ~ScopedDev() { mx::set_default_device(prev); }
    };

    // 1. Exhaustive 65,536 BF16 bit-pattern 0-ULP sweep for exact_gelu_rotate_quantize_h256
    //    and cross_attn_cast_rotate_quantize_h256.
    {
        std::vector<uint16_t> all_bits(65536u);
        for (uint32_t b = 0; b < 65536u; ++b) {
            all_bits[b] = static_cast<uint16_t>(b);
        }
        Array x_bf16 = mx::view(Array(all_bits.data(), {256, 256}, mx::uint16), mx::bfloat16);
        Array x_f32 = mx::astype(x_bf16, mx::float32);
        mx::eval(x_bf16, x_f32);

        ScopedEnvVar en("VESPERFORGE_ANIMA_FUSED_QUANT", "1");
        const uint64_t g0 = exact_gelu_rotate_quantize_h256_hit_count();
        const auto got_gelu = exact_gelu_rotate_quantize_h256(x_bf16);
        const uint64_t dg = exact_gelu_rotate_quantize_h256_hit_count() - g0;

        const uint64_t c0 = cross_attn_cast_rotate_quantize_h256_hit_count();
        const auto got_cast = cross_attn_cast_rotate_quantize_h256(x_f32, mx::bfloat16);
        const uint64_t dc = cross_attn_cast_rotate_quantize_h256_hit_count() - c0;

        vf::image_proj::RotatedQuantActivation ref_gelu;
        vf::image_proj::RotatedQuantActivation ref_cast;
        {
            ScopedEnvVar dis("VESPERFORGE_ANIMA_FUSED_QUANT", "0");
            ref_gelu = exact_gelu_rotate_quantize_h256(x_bf16);
            ref_cast = cross_attn_cast_rotate_quantize_h256(x_f32, mx::bfloat16);
        }
        check(dg == 1ULL && check_qx_equal(got_gelu, ref_gelu),
              "anima_fused_quant_exact_gelu_exhaustive_65536_bf16_0ulp");
        check(dc == 1ULL && check_qx_equal(got_cast, ref_cast),
              "anima_fused_quant_cross_cast_exhaustive_65536_bf16_0ulp");
    }

    // 2. Multi-width parity including 2-pass wide path (groups > 48: K = 12800).
    {
        ScopedEnvVar en("VESPERFORGE_ANIMA_FUSED_QUANT", "1");
        for (int k : {256, 2048, 8192, 12288, 12800}) {
            Array xb = synth_bf16({4, k}, 9600u + static_cast<uint32_t>(k), 1.5f);
            Array xf = synth_f32({4, k}, 9700u + static_cast<uint32_t>(k), 1.5f);
            mx::eval(xb, xf);

            const uint64_t g0 = exact_gelu_rotate_quantize_h256_hit_count();
            const auto gg = exact_gelu_rotate_quantize_h256(xb);
            const uint64_t dg = exact_gelu_rotate_quantize_h256_hit_count() - g0;

            const uint64_t c0 = cross_attn_cast_rotate_quantize_h256_hit_count();
            const auto gc = cross_attn_cast_rotate_quantize_h256(xf, mx::bfloat16);
            const uint64_t dc = cross_attn_cast_rotate_quantize_h256_hit_count() - c0;

            vf::image_proj::RotatedQuantActivation rg, rc;
            {
                ScopedEnvVar dis("VESPERFORGE_ANIMA_FUSED_QUANT", "0");
                rg = exact_gelu_rotate_quantize_h256(xb);
                rc = cross_attn_cast_rotate_quantize_h256(xf, mx::bfloat16);
            }
            check(dg == 1ULL && check_qx_equal(gg, rg) && dc == 1ULL && check_qx_equal(gc, rc),
                  "anima_fused_quant_multi_width_including_2p_0ulp");
        }
        for (int d : {256, 2048, 3072, 4096}) {
            Array x = synth_bf16({5, d}, 9800u + static_cast<uint32_t>(d), 1.0f);
            Array u = synth_bf16({5, d}, 9850u + static_cast<uint32_t>(d), 1.0f);
            Array g = synth_bf16({1, d}, 9900u + static_cast<uint32_t>(d), 0.5f);
            Array sc = synth_bf16({1, d}, 9950u + static_cast<uint32_t>(d), 0.25f);
            Array sh = synth_bf16({1, d}, 9980u + static_cast<uint32_t>(d), 0.25f);
            mx::eval(x, u, g, sc, sh);

            const uint64_t l0 = layernorm_adaln_rotate_quantize_h256_hit_count();
            const auto gl = layernorm_adaln_rotate_quantize_h256(x, sc, sh, 1e-6f, mx::bfloat16);
            const uint64_t dl = layernorm_adaln_rotate_quantize_h256_hit_count() - l0;

            const uint64_t r0 = gated_residual_layernorm_adaln_rotate_quantize_h256_hit_count();
            const auto [gy, gr] = gated_residual_layernorm_adaln_rotate_quantize_h256(
                x, g, u, sc, sh, 1e-6f, mx::bfloat16);
            const uint64_t dr = gated_residual_layernorm_adaln_rotate_quantize_h256_hit_count() - r0;

            vf::image_proj::RotatedQuantActivation rl, rr;
            Array ry(0.0f);
            {
                ScopedEnvVar dis("VESPERFORGE_ANIMA_FUSED_QUANT", "0");
                rl = layernorm_adaln_rotate_quantize_h256(x, sc, sh, 1e-6f, mx::bfloat16);
                std::tie(ry, rr) = gated_residual_layernorm_adaln_rotate_quantize_h256(
                    x, g, u, sc, sh, 1e-6f, mx::bfloat16);
            }
            check(dl == 1ULL && dr == 1ULL && check_qx_equal(gl, rl) &&
                      bit_equal_raw(gy, ry) && check_qx_equal(gr, rr),
                  "anima_fused_quant_ln_adaln_multi_width_0ulp");
        }
    }

    // 3. True 1D 4B offset slice (offset == 4u && ptr % 16 == 4) for all 4 kernels.
    {
        constexpr int rows = 4;
        constexpr int d = 256;
        const int total = rows * d;
        Array base_xb = synth_bf16({2 + total}, 9501u, 1.2f);
        Array base_ub = synth_bf16({2 + total}, 9502u, 1.2f);
        Array base_xf = synth_f32({1 + total}, 9503u, 1.2f);
        Array g = synth_bf16({1, d}, 9504u, 0.5f);
        Array sc = synth_bf16({1, d}, 9505u, 0.25f);
        Array sh = synth_bf16({1, d}, 9506u, 0.25f);
        mx::eval(base_xb, base_ub, base_xf, g, sc, sh);
        mx::synchronize();

        Array xs_b = mx::reshape(mx::slice(base_xb, {2}, {2 + total}), {rows, d});
        Array us_b = mx::reshape(mx::slice(base_ub, {2}, {2 + total}), {rows, d});
        Array xs_f = mx::reshape(mx::slice(base_xf, {1}, {1 + total}), {rows, d});
        mx::eval(xs_b, us_b, xs_f);
        mx::synchronize();

        const uintptr_t b_base = reinterpret_cast<uintptr_t>(base_xb.data<void>());
        const uintptr_t b_ptr = reinterpret_cast<uintptr_t>(xs_b.data<void>());
        const uintptr_t f_base = reinterpret_cast<uintptr_t>(base_xf.data<void>());
        const uintptr_t f_ptr = reinterpret_cast<uintptr_t>(xs_f.data<void>());
        check(xs_b.flags().row_contiguous && (b_ptr - b_base) == 4u && (b_ptr % 16u) == 4u &&
                  xs_f.flags().row_contiguous && (f_ptr - f_base) == 4u && (f_ptr % 16u) == 4u,
              "anima_fused_quant_1d_4b_offset_slice_geometry");

        ScopedEnvVar en("VESPERFORGE_ANIMA_FUSED_QUANT", "1");
        const uint64_t g0 = exact_gelu_rotate_quantize_h256_hit_count();
        const uint64_t c0 = cross_attn_cast_rotate_quantize_h256_hit_count();
        const uint64_t l0 = layernorm_adaln_rotate_quantize_h256_hit_count();
        const uint64_t r0 = gated_residual_layernorm_adaln_rotate_quantize_h256_hit_count();
        const auto gg = exact_gelu_rotate_quantize_h256(xs_b);
        const auto gc = cross_attn_cast_rotate_quantize_h256(xs_f, mx::bfloat16);
        const auto gl = layernorm_adaln_rotate_quantize_h256(xs_b, sc, sh, 1e-6f, mx::bfloat16);
        const auto [gy, gr] = gated_residual_layernorm_adaln_rotate_quantize_h256(
            xs_b, g, us_b, sc, sh, 1e-6f, mx::bfloat16);
        const bool all_hit =
            (exact_gelu_rotate_quantize_h256_hit_count() - g0 == 1ULL) &&
            (cross_attn_cast_rotate_quantize_h256_hit_count() - c0 == 1ULL) &&
            (layernorm_adaln_rotate_quantize_h256_hit_count() - l0 == 1ULL) &&
            (gated_residual_layernorm_adaln_rotate_quantize_h256_hit_count() - r0 == 1ULL);

        vf::image_proj::RotatedQuantActivation rg, rc, rl, rr;
        Array ry(0.0f);
        {
            ScopedEnvVar dis("VESPERFORGE_ANIMA_FUSED_QUANT", "0");
            rg = exact_gelu_rotate_quantize_h256(xs_b);
            rc = cross_attn_cast_rotate_quantize_h256(xs_f, mx::bfloat16);
            rl = layernorm_adaln_rotate_quantize_h256(xs_b, sc, sh, 1e-6f, mx::bfloat16);
            std::tie(ry, rr) = gated_residual_layernorm_adaln_rotate_quantize_h256(
                xs_b, g, us_b, sc, sh, 1e-6f, mx::bfloat16);
        }
        check(all_hit && check_qx_equal(gg, rg) && check_qx_equal(gc, rc) &&
                  check_qx_equal(gl, rl) && bit_equal_raw(gy, ry) && check_qx_equal(gr, rr),
              "anima_fused_quant_1d_4b_offset_slice_0ulp");
    }

    // 4. Row-isolated qNaN / +Inf / -Inf isolation across all 4 kernels.
    {
        constexpr int rows = 7;
        constexpr int d = 256;
        std::vector<float> vf_data(static_cast<size_t>(rows * d));
        uint32_t s = 9555u;
        for (float& v : vf_data) {
            s = s * 1664525u + 1013904223u;
            v = (static_cast<float>((s >> 16) & 0xFF) / 128.0f) - 1.0f;
        }
        vf_data[1 * d + 5] = std::numeric_limits<float>::quiet_NaN();
        vf_data[3 * d + 17] = std::numeric_limits<float>::infinity();
        vf_data[5 * d + 200] = -std::numeric_limits<float>::infinity();
        Array xf(vf_data.data(), {rows, d}, mx::float32);
        Array xb = mx::astype(xf, mx::bfloat16);
        Array ub = mx::zeros({rows, d}, mx::bfloat16);
        Array g = synth_bf16({1, d}, 9556u, 0.5f);
        Array sc = synth_bf16({1, d}, 9557u, 0.25f);
        Array sh = synth_bf16({1, d}, 9558u, 0.25f);
        mx::eval(xf, xb, ub, g, sc, sh);

        ScopedEnvVar en("VESPERFORGE_ANIMA_FUSED_QUANT", "1");
        const auto gg = exact_gelu_rotate_quantize_h256(xb);
        const auto gc = cross_attn_cast_rotate_quantize_h256(xf, mx::bfloat16);
        const auto gl = layernorm_adaln_rotate_quantize_h256(xb, sc, sh, 1e-6f, mx::bfloat16);
        const auto [gy, gr] = gated_residual_layernorm_adaln_rotate_quantize_h256(
            xb, g, ub, sc, sh, 1e-6f, mx::bfloat16);

        vf::image_proj::RotatedQuantActivation rg, rc, rl, rr;
        Array ry(0.0f);
        {
            ScopedEnvVar dis("VESPERFORGE_ANIMA_FUSED_QUANT", "0");
            rg = exact_gelu_rotate_quantize_h256(xb);
            rc = cross_attn_cast_rotate_quantize_h256(xf, mx::bfloat16);
            rl = layernorm_adaln_rotate_quantize_h256(xb, sc, sh, 1e-6f, mx::bfloat16);
            std::tie(ry, rr) = gated_residual_layernorm_adaln_rotate_quantize_h256(
                xb, g, ub, sc, sh, 1e-6f, mx::bfloat16);
        }
        auto check_isolation = [](const Array& scale_arr) -> bool {
            auto sc_c = mx::contiguous(scale_arr);
            mx::eval(sc_c);
            const float* p = sc_c.data<float>();
            for (int r = 0; r < rows; ++r) {
                const bool expect_nan = (r == 1 || r == 3 || r == 5);
                if (expect_nan != std::isnan(p[r])) {
                    return false;
                }
            }
            return true;
        };
        check(check_qx_equal(gg, rg) && check_qx_equal(gc, rc) &&
                  check_qx_equal(gl, rl) && bit_equal_raw(gy, ry) && check_qx_equal(gr, rr) &&
                  check_isolation(gg.x_scale) && check_isolation(gc.x_scale) &&
                  check_isolation(gl.x_scale) && check_isolation(gr.x_scale),
              "anima_fused_quant_row_isolated_qnan_inf_0ulp");
    }

    // 5. CPU fail-closed negative test under env=1 (0 hits, 0-ULP).
    {
        ScopedDev cpu(mx::Device::cpu);
        ScopedEnvVar en("VESPERFORGE_ANIMA_FUSED_QUANT", "1");
        Array xb = synth_bf16({3, 256}, 9561u, 1.0f);
        Array ub = synth_bf16({3, 256}, 9562u, 1.0f);
        Array xf = synth_f32({3, 256}, 9563u, 1.0f);
        Array g = synth_bf16({1, 256}, 9564u, 0.5f);
        Array sc = synth_bf16({1, 256}, 9565u, 0.25f);
        Array sh = synth_bf16({1, 256}, 9566u, 0.25f);
        mx::eval(xb, ub, xf, g, sc, sh);

        const uint64_t g0 = exact_gelu_rotate_quantize_h256_hit_count();
        const uint64_t c0 = cross_attn_cast_rotate_quantize_h256_hit_count();
        const uint64_t l0 = layernorm_adaln_rotate_quantize_h256_hit_count();
        const uint64_t r0 = gated_residual_layernorm_adaln_rotate_quantize_h256_hit_count();
        const auto gg = exact_gelu_rotate_quantize_h256(xb);
        const auto gc = cross_attn_cast_rotate_quantize_h256(xf, mx::bfloat16);
        const auto gl = layernorm_adaln_rotate_quantize_h256(xb, sc, sh, 1e-6f, mx::bfloat16);
        const auto [gy, gr] = gated_residual_layernorm_adaln_rotate_quantize_h256(
            xb, g, ub, sc, sh, 1e-6f, mx::bfloat16);
        const bool zero_hits =
            (exact_gelu_rotate_quantize_h256_hit_count() - g0 == 0ULL) &&
            (cross_attn_cast_rotate_quantize_h256_hit_count() - c0 == 0ULL) &&
            (layernorm_adaln_rotate_quantize_h256_hit_count() - l0 == 0ULL) &&
            (gated_residual_layernorm_adaln_rotate_quantize_h256_hit_count() - r0 == 0ULL);

        vf::image_proj::RotatedQuantActivation rg, rc, rl, rr;
        Array ry(0.0f);
        {
            ScopedEnvVar dis("VESPERFORGE_ANIMA_FUSED_QUANT", "0");
            rg = exact_gelu_rotate_quantize_h256(xb);
            rc = cross_attn_cast_rotate_quantize_h256(xf, mx::bfloat16);
            rl = layernorm_adaln_rotate_quantize_h256(xb, sc, sh, 1e-6f, mx::bfloat16);
            std::tie(ry, rr) = gated_residual_layernorm_adaln_rotate_quantize_h256(
                xb, g, ub, sc, sh, 1e-6f, mx::bfloat16);
        }
        check(zero_hits && check_qx_equal(gg, rg) && check_qx_equal(gc, rc) &&
                  check_qx_equal(gl, rl) && bit_equal_raw(gy, ry) && check_qx_equal(gr, rr),
              "anima_fused_quant_cpu_fail_closed_zero_hits_0ulp");
    }

    // 6. Full 2-layer W8A8 DiT block parity + hit accounting + LoRA fail-closed guard.
    {
        DitConfig cfg;
        cfg.num_layers = 2;
        cfg.hidden_size = 512;
        cfg.num_heads = 4;
        cfg.head_dim = 128;
        cfg.text_dim = 256;
        cfg.ffn_size = 1024;
        cfg.adaln_rank = 64;
        cfg.context_pad_len = 16;

        Weights w;
        uint32_t s = 96000u;
        w.tensors.emplace("x_embedder.proj.1.weight", synth_bf16({cfg.hidden_size, 64}, s++));
        w.tensors.emplace("final_layer.linear.weight", synth_bf16({64, cfg.hidden_size}, s++));
        for (int i = 0; i < cfg.num_layers; ++i) {
            const std::string blk = "blocks." + std::to_string(i);
            make_w8a8(w, blk + ".self_attn.q_proj", cfg.hidden_size, cfg.hidden_size, s += 3);
            make_w8a8(w, blk + ".self_attn.k_proj", cfg.hidden_size, cfg.hidden_size, s += 3);
            make_w8a8(w, blk + ".self_attn.v_proj", cfg.hidden_size, cfg.hidden_size, s += 3);
            make_w8a8(w, blk + ".self_attn.output_proj", cfg.hidden_size, cfg.hidden_size, s += 3);
            w.tensors.emplace(blk + ".self_attn.q_norm.weight", synth_norm_bf16(cfg.head_dim, s++));
            w.tensors.emplace(blk + ".self_attn.k_norm.weight", synth_norm_bf16(cfg.head_dim, s++));

            make_w8a8(w, blk + ".cross_attn.q_proj", cfg.hidden_size, cfg.hidden_size, s += 3);
            make_w8a8(w, blk + ".cross_attn.output_proj", cfg.hidden_size, cfg.hidden_size, s += 3);
            w.tensors.emplace(blk + ".cross_attn.q_norm.weight", synth_norm_bf16(cfg.head_dim, s++));

            make_w8a8(w, blk + ".mlp.layer1", cfg.ffn_size, cfg.hidden_size, s += 3);
            make_w8a8(w, blk + ".mlp.layer2", cfg.hidden_size, cfg.ffn_size, s += 3);
        }
        vf::image_proj::prepare_convrot_weights(w);

        CrossKvCache kv;
        kv.valid_tokens = 6;
        kv.pad_tokens = 10;
        kv.use_sink = true;
        for (int i = 0; i < cfg.num_layers; ++i) {
            CrossKvLayer l;
            l.k = synth_f32({1, cfg.num_heads, 6, cfg.head_dim}, s++, 0.25f);
            l.v = synth_f32({1, cfg.num_heads, 6, cfg.head_dim}, s++, 0.25f);
            mx::eval(l.k, l.v);
            kv.layers.push_back(std::move(l));
        }
        StepModulation mod;
        auto mk_vec = [&]() {
            Array v = synth_bf16({1, cfg.hidden_size}, s++, 0.15f);
            mx::eval(v);
            return v;
        };
        for (int i = 0; i < cfg.num_layers; ++i) {
            mod.blocks.push_back({{mk_vec(), mk_vec(), mk_vec()},
                                  {mk_vec(), mk_vec(), mk_vec()},
                                  {mk_vec(), mk_vec(), mk_vec()}});
        }
        mod.final_scale = mk_vec();
        mod.final_shift = mk_vec();

        Array latent = synth_f32({1, 16, 10, 14}, s++, 0.35f);
        auto rope = build_3d_ntk_rope(5, 7, cfg);
        mx::eval(latent, rope.cos, rope.sin);

        Array v_fused(0.0f), v_stock(0.0f);
        {
            ScopedEnvVar en("VESPERFORGE_ANIMA_FUSED_QUANT", "1");
            const uint64_t l0 = layernorm_adaln_rotate_quantize_h256_hit_count();
            const uint64_t r0 = gated_residual_layernorm_adaln_rotate_quantize_h256_hit_count();
            const uint64_t c0 = cross_attn_cast_rotate_quantize_h256_hit_count();
            const uint64_t g0 = exact_gelu_rotate_quantize_h256_hit_count();
            v_fused = dit_forward_modulated(w, latent, kv, rope, mod, cfg, nullptr);
            mx::eval(v_fused);
            check((layernorm_adaln_rotate_quantize_h256_hit_count() - l0 == 1ULL) &&
                      (gated_residual_layernorm_adaln_rotate_quantize_h256_hit_count() - r0 == 5ULL) &&
                      (cross_attn_cast_rotate_quantize_h256_hit_count() - c0 == 2ULL) &&
                      (exact_gelu_rotate_quantize_h256_hit_count() - g0 == 2ULL),
                  "anima_fused_quant_2l_w8a8_dit_exact_hit_counts");
        }
        {
            ScopedEnvVar dis("VESPERFORGE_ANIMA_FUSED_QUANT", "0");
            const uint64_t l0 = layernorm_adaln_rotate_quantize_h256_hit_count();
            const uint64_t r0 = gated_residual_layernorm_adaln_rotate_quantize_h256_hit_count();
            const uint64_t c0 = cross_attn_cast_rotate_quantize_h256_hit_count();
            const uint64_t g0 = exact_gelu_rotate_quantize_h256_hit_count();
            v_stock = dit_forward_modulated(w, latent, kv, rope, mod, cfg, nullptr);
            mx::eval(v_stock);
            check((layernorm_adaln_rotate_quantize_h256_hit_count() - l0 == 0ULL) &&
                      (gated_residual_layernorm_adaln_rotate_quantize_h256_hit_count() - r0 == 0ULL) &&
                      (cross_attn_cast_rotate_quantize_h256_hit_count() - c0 == 0ULL) &&
                      (exact_gelu_rotate_quantize_h256_hit_count() - g0 == 0ULL) &&
                      bit_equal_raw(v_fused, v_stock),
                  "anima_fused_quant_2l_w8a8_dit_env0_zero_hits_and_0ulp");
        }

        // LoRA bypass on block 0 sites forces fail-closed unfused paths on those sites at 0-ULP.
        AnimaLoraBypasses bypasses;
        auto add_lora = [&](const std::string& key, int out_n, int in_k) {
            const uint32_t s_down = s++;
            const uint32_t s_up = s++;
            bypasses.layers[key].emplace_back(
                synth_bf16({4, in_k}, s_down, 0.05f),
                synth_bf16({out_n, 4}, s_up, 0.05f),
                0.5f);
        };
        add_lora("blocks.0.self_attn.q_proj", cfg.hidden_size, cfg.hidden_size);
        add_lora("blocks.0.cross_attn.q_proj", cfg.hidden_size, cfg.hidden_size);
        add_lora("blocks.0.cross_attn.output_proj", cfg.hidden_size, cfg.hidden_size);
        add_lora("blocks.0.mlp.layer1", cfg.ffn_size, cfg.hidden_size);
        add_lora("blocks.0.mlp.layer2", cfg.hidden_size, cfg.ffn_size);

        Array v_lora_fused(0.0f), v_lora_stock(0.0f);
        {
            ScopedEnvVar en("VESPERFORGE_ANIMA_FUSED_QUANT", "1");
            const uint64_t l0 = layernorm_adaln_rotate_quantize_h256_hit_count();
            const uint64_t r0 = gated_residual_layernorm_adaln_rotate_quantize_h256_hit_count();
            const uint64_t c0 = cross_attn_cast_rotate_quantize_h256_hit_count();
            const uint64_t g0 = exact_gelu_rotate_quantize_h256_hit_count();
            v_lora_fused = dit_forward_modulated(w, latent, kv, rope, mod, cfg, &bypasses);
            mx::eval(v_lora_fused);
            check((layernorm_adaln_rotate_quantize_h256_hit_count() - l0 == 0ULL) &&
                      (gated_residual_layernorm_adaln_rotate_quantize_h256_hit_count() - r0 == 3ULL) &&
                      (cross_attn_cast_rotate_quantize_h256_hit_count() - c0 == 1ULL) &&
                      (exact_gelu_rotate_quantize_h256_hit_count() - g0 == 1ULL),
                  "anima_fused_quant_lora_fail_closed_hit_counts");
        }
        {
            ScopedEnvVar dis("VESPERFORGE_ANIMA_FUSED_QUANT", "0");
            v_lora_stock = dit_forward_modulated(w, latent, kv, rope, mod, cfg, &bypasses);
            mx::eval(v_lora_stock);
            check(bit_equal_raw(v_lora_fused, v_lora_stock),
                  "anima_fused_quant_lora_fail_closed_0ulp");
        }
    }
}

void test_anima_dit_streaming_0ulp_and_guards() {
    const auto tmp_dir = std::filesystem::temp_directory_path() /
                         ("vf_anima_stream_test_" + std::to_string(getpid()));
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);
    struct DirCleanup {
        std::filesystem::path dir;
        ~DirCleanup() {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    } cleanup{tmp_dir};

    auto assert_throws_substr = [&](auto&& fn, const char* expected_substr, const char* label) {
        bool caught = false;
        std::string msg;
        try {
            fn();
        } catch (const std::exception& ex) {
            caught = true;
            msg = ex.what();
        }
        check(caught && msg.find(expected_substr) != std::string::npos, label);
    };

    // Key parser strictness: 8 streamable weights only, strict decimal without leading zeros.
    {
        check(parse_streamable_anima_block_weight("blocks.0.self_attn.q_proj.weight", 4) == 0 &&
                  parse_streamable_anima_block_weight("blocks.3.self_attn.k_proj.weight", 4) == 3 &&
                  parse_streamable_anima_block_weight("blocks.1.self_attn.v_proj.weight", 4) == 1 &&
                  parse_streamable_anima_block_weight("blocks.2.self_attn.output_proj.weight", 4) == 2 &&
                  parse_streamable_anima_block_weight("blocks.0.cross_attn.q_proj.weight", 4) == 0 &&
                  parse_streamable_anima_block_weight("blocks.0.cross_attn.output_proj.weight", 4) == 0 &&
                  parse_streamable_anima_block_weight("blocks.1.mlp.layer1.weight", 4) == 1 &&
                  parse_streamable_anima_block_weight("blocks.2.mlp.layer2.weight", 4) == 2,
              "anima_stream_key_parser_accepts_8_block_weights");
        check(parse_streamable_anima_block_weight("blocks.00.self_attn.q_proj.weight", 4) == -1 &&
                  parse_streamable_anima_block_weight("blocks.01.self_attn.q_proj.weight", 4) == -1 &&
                  parse_streamable_anima_block_weight("blocks.4.self_attn.q_proj.weight", 4) == -1 &&
                  parse_streamable_anima_block_weight("blocks.-1.self_attn.q_proj.weight", 4) == -1 &&
                  parse_streamable_anima_block_weight("blocks.0.adaln_modulation_self_attn.1.weight", 4) == -1 &&
                  parse_streamable_anima_block_weight("blocks.0.cross_attn.k_proj.weight", 4) == -1 &&
                  parse_streamable_anima_block_weight("blocks.0.cross_attn.v_proj.weight", 4) == -1 &&
                  parse_streamable_anima_block_weight("blocks.0.self_attn.q_norm.weight", 4) == -1 &&
                  parse_streamable_anima_block_weight("blocks.0.self_attn.q_proj.weight_scale", 4) == -1 &&
                  parse_streamable_anima_block_weight("blocks.0.self_attn.q_proj.comfy_quant", 4) == -1 &&
                  parse_streamable_anima_block_weight("x_embedder.proj.1.weight", 4) == -1,
              "anima_stream_key_parser_rejects_excluded_and_malformed_keys");
    }

    auto save_eval_safetensors = [&](const std::filesystem::path& path,
                                     std::unordered_map<std::string, Array> raw) {
        std::vector<Array> vals;
        vals.reserve(raw.size());
        for (auto& [k, v] : raw) {
            (void)k;
            vals.push_back(v);
        }
        mx::eval(vals);
        mx::save_safetensors(path.string(), raw);
    };

    // 1. BF16 streaming 0-ULP: resident=0 / partial / full, single + CFG + empty step_modulations fallback.
    {
        DitConfig cfg{};
        cfg.num_layers = 3;
        cfg.hidden_size = 256;
        cfg.num_heads = 4;
        cfg.head_dim = 64;
        cfg.text_dim = 256;
        cfg.ffn_size = 512;
        cfg.adaln_rank = 256;
        cfg.context_pad_len = 32;

        const auto st_path = tmp_dir / "dit_bf16_3l.safetensors";
        save_eval_safetensors(st_path, build_raw_dit_single(cfg, "net.", true, false, 8100));

        const Array latent = synth_f32({1, 16, 4, 4}, 8150, 0.3f);
        const Array pos_ctx = synth_f32({7, 256}, 8151, 0.25f);
        const Array neg_ctx = synth_f32({4, 256}, 8152, 0.25f);
        const auto rope = build_3d_ntk_rope(2, 2, cfg);
        mx::eval(latent, pos_ctx, neg_ctx, rope.cos, rope.sin);

        DitConfig ref_cfg{};
        ref_cfg.context_pad_len = cfg.context_pad_len;
        Weights w_ref = load_dit_weights(st_path, ref_cfg);
        check(is_unevaluated_load(w_ref.get("blocks.0.self_attn.q_proj.weight")),
              "anima_stream_bf16_load_dit_weights_produces_real_load_primitive");

        const auto kv_pos = precompute_cross_kv(w_ref, pos_ctx, ref_cfg, true);
        const auto kv_neg = precompute_cross_kv(w_ref, neg_ctx, ref_cfg, true);
        AnimaLoraBypasses ref_bp;
        const std::vector<float> sigmas{0.75f, 0.35f};
        Weights w_ref_mod = vf::test::make_weights_variant(w_ref);
        const auto mods = precompute_step_modulations(w_ref_mod, sigmas, ref_cfg, ref_bp);
        check(mods.size() == sigmas.size(), "anima_stream_bf16_precomputed_mods_nonempty");

        const Array ref_single_mod =
            dit_forward_modulated(w_ref_mod, latent, kv_pos, rope, mods[0], ref_cfg, nullptr, nullptr);
        const auto [ref_pair_c_mod, ref_pair_u_mod] = dit_forward_pair_modulated(
            w_ref_mod, latent, kv_pos, kv_neg, rope, mods[0], ref_cfg, nullptr, nullptr);
        const Array ref_single_fb =
            dit_forward_step(w_ref, latent, kv_pos, rope, 0.75f, ref_cfg, nullptr, nullptr);
        const auto [ref_pair_c_fb, ref_pair_u_fb] =
            dit_forward_pair(w_ref, latent, kv_pos, kv_neg, rope, 0.75f, ref_cfg, nullptr, nullptr);
        mx::eval(ref_single_mod, ref_pair_c_mod, ref_pair_u_mod,
                 ref_single_fb, ref_pair_c_fb, ref_pair_u_fb);

        for (int resident : {0, 1, 2, 3}) {
            DitConfig c{};
            c.context_pad_len = cfg.context_pad_len;
            Weights w = load_dit_weights(st_path, c);
            AnimaLoraBypasses bp;
            auto [p_kv, n_kv] = precompute_cross_kv_and_release(w, bp, pos_ctx, &neg_ctx, c, true);
            const auto stream = split_anima_streamed_layers(w, c, resident);

            // Verify fallback path (no precomputed step_modulations_).
            const Array s_fb = dit_forward_step(w, latent, p_kv, rope, 0.75f, c, nullptr, &stream);
            const auto [pc_fb, pu_fb] =
                dit_forward_pair(w, latent, p_kv, *n_kv, rope, 0.75f, c, nullptr, &stream);
            mx::eval(s_fb, pc_fb, pu_fb);

            // Verify precomputed modulation path.
            const Array s_mod = dit_forward_modulated(w, latent, p_kv, rope, mods[0], c, nullptr, &stream);
            const auto [pc_mod, pu_mod] =
                dit_forward_pair_modulated(w, latent, p_kv, *n_kv, rope, mods[0], c, nullptr, &stream);
            mx::eval(s_mod, pc_mod, pu_mod);

            const bool ok = bit_equal_raw(s_fb, ref_single_fb) &&
                            bit_equal_raw(pc_fb, ref_pair_c_fb) &&
                            bit_equal_raw(pu_fb, ref_pair_u_fb) &&
                            bit_equal_raw(s_mod, ref_single_mod) &&
                            bit_equal_raw(pc_mod, ref_pair_c_mod) &&
                            bit_equal_raw(pu_mod, ref_pair_u_mod);
            const std::string label = "anima_stream_bf16_0ulp_resident_" + std::to_string(resident);
            check(ok, label.c_str());
        }
    }

    // 2. int8_convrot streaming 0-ULP: covers can_skip_h1(0), can_skip_h1(i+1), and all 7 sites.
    {
        DitConfig cfg{};
        cfg.num_layers = 3;
        cfg.hidden_size = 256;
        cfg.num_heads = 4;
        cfg.head_dim = 64;
        cfg.text_dim = 256;
        cfg.ffn_size = 512;
        cfg.adaln_rank = 256;
        cfg.context_pad_len = 32;

        auto raw = build_raw_dit_single(cfg, "net.", true, false, 8200);
        const char* block_projs[] = {
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.output_proj.weight",
            "cross_attn.q_proj.weight",
            "cross_attn.k_proj.weight",
            "cross_attn.v_proj.weight",
            "cross_attn.output_proj.weight",
            "mlp.layer1.weight",
            "mlp.layer2.weight",
        };
        for (int i = 0; i < cfg.num_layers; ++i) {
            for (const char* proj : block_projs) {
                quantize_convrot_entry(
                    raw, "net.blocks." + std::to_string(i) + "." + proj, (i % 2) == 1);
            }
        }
        const auto st_path = tmp_dir / "dit_i8_convrot_3l.safetensors";
        save_eval_safetensors(st_path, std::move(raw));

        const Array latent = synth_f32({1, 16, 4, 4}, 8250, 0.3f);
        const Array pos_ctx = synth_f32({6, 256}, 8251, 0.25f);
        const Array neg_ctx = synth_f32({5, 256}, 8252, 0.25f);
        const auto rope = build_3d_ntk_rope(2, 2, cfg);
        mx::eval(latent, pos_ctx, neg_ctx, rope.cos, rope.sin);

        DitConfig ref_cfg{};
        ref_cfg.context_pad_len = cfg.context_pad_len;
        Weights w_ref = load_dit_weights(st_path, ref_cfg);
        const auto kv_pos = precompute_cross_kv(w_ref, pos_ctx, ref_cfg, true);
        const auto kv_neg = precompute_cross_kv(w_ref, neg_ctx, ref_cfg, true);

        ScopedEnvVar en("VESPERFORGE_ANIMA_FUSED_QUANT", "1");
        const uint64_t ref_l0 = layernorm_adaln_rotate_quantize_h256_hit_count();
        const uint64_t ref_r0 = gated_residual_layernorm_adaln_rotate_quantize_h256_hit_count();
        const uint64_t ref_c0 = cross_attn_cast_rotate_quantize_h256_hit_count();
        const uint64_t ref_g0 = exact_gelu_rotate_quantize_h256_hit_count();
        const Array ref_v = dit_forward_step(w_ref, latent, kv_pos, rope, 0.6f, ref_cfg);
        mx::eval(ref_v);
        const uint64_t exp_l = layernorm_adaln_rotate_quantize_h256_hit_count() - ref_l0;
        const uint64_t exp_r = gated_residual_layernorm_adaln_rotate_quantize_h256_hit_count() - ref_r0;
        const uint64_t exp_c = cross_attn_cast_rotate_quantize_h256_hit_count() - ref_c0;
        const uint64_t exp_g = exact_gelu_rotate_quantize_h256_hit_count() - ref_g0;
        check(exp_l == 1ULL && exp_r == 8ULL && exp_c == 3ULL && exp_g == 3ULL,
              "anima_stream_i8_convrot_ref_fused_hit_counts");

        const auto [ref_pc, ref_pu] =
            dit_forward_pair(w_ref, latent, kv_pos, kv_neg, rope, 0.6f, ref_cfg);
        mx::eval(ref_pc, ref_pu);

        for (int resident : {0, 1, 3}) {
            DitConfig c{};
            c.context_pad_len = cfg.context_pad_len;
            Weights w = load_dit_weights(st_path, c);
            AnimaLoraBypasses bp;
            auto [p_kv, n_kv] = precompute_cross_kv_and_release(w, bp, pos_ctx, &neg_ctx, c, true);
            const auto stream = split_anima_streamed_layers(w, c, resident);

            const uint64_t l0 = layernorm_adaln_rotate_quantize_h256_hit_count();
            const uint64_t r0 = gated_residual_layernorm_adaln_rotate_quantize_h256_hit_count();
            const uint64_t c0 = cross_attn_cast_rotate_quantize_h256_hit_count();
            const uint64_t g0 = exact_gelu_rotate_quantize_h256_hit_count();
            const Array v = dit_forward_step(w, latent, p_kv, rope, 0.6f, c, nullptr, &stream);
            mx::eval(v);
            const bool hits_ok =
                (layernorm_adaln_rotate_quantize_h256_hit_count() - l0 == exp_l) &&
                (gated_residual_layernorm_adaln_rotate_quantize_h256_hit_count() - r0 == exp_r) &&
                (cross_attn_cast_rotate_quantize_h256_hit_count() - c0 == exp_c) &&
                (exact_gelu_rotate_quantize_h256_hit_count() - g0 == exp_g);

            const auto [pc, pu] =
                dit_forward_pair(w, latent, p_kv, *n_kv, rope, 0.6f, c, nullptr, &stream);
            mx::eval(pc, pu);

            const std::string label =
                "anima_stream_i8_convrot_0ulp_and_hits_resident_" + std::to_string(resident);
            check(hits_ok && bit_equal_raw(v, ref_v) &&
                      bit_equal_raw(pc, ref_pc) && bit_equal_raw(pu, ref_pu),
                  label.c_str());
        }
    }

    // 3. LoRA streaming 0-ULP: 2-chain deferred dense LoRA order + non-block target + bypass LoRA.
    {
        DitConfig cfg{};
        cfg.num_layers = 3;
        cfg.hidden_size = 256;
        cfg.num_heads = 4;
        cfg.head_dim = 64;
        cfg.text_dim = 256;
        cfg.ffn_size = 512;
        cfg.adaln_rank = 256;
        cfg.context_pad_len = 32;

        auto raw = build_raw_dit_single(cfg, "net.", true, false, 8300);
        // Quantize one projection in block 0 (resident in partial) and block 2 (streamed) for bypass LoRA.
        quantize_convrot_entry(raw, "net.blocks.0.self_attn.v_proj.weight", false);
        quantize_convrot_entry(raw, "net.blocks.2.mlp.layer1.weight", true);
        quantize_convrot_entry(raw, "net.blocks.1.cross_attn.k_proj.weight", false);
        const auto st_path = tmp_dir / "dit_mixed_lora_3l.safetensors";
        save_eval_safetensors(st_path, std::move(raw));

        auto build_lora_map = [&](uint32_t seed_base, int rank) {
            uint32_t s = seed_base;
            std::unordered_map<std::string, Array> m;
            auto add = [&](const std::string& target, int out_n, int in_k) {
                m.emplace(target + ".lora_A.weight", synth_bf16({rank, in_k}, s++, 0.08f));
                m.emplace(target + ".lora_B.weight", synth_bf16({out_n, rank}, s++, 0.08f));
                m.emplace(target + ".alpha", Array(static_cast<float>(rank) * 0.5f, mx::float32));
            };
            // Streamable dense block targets (resident + streamed).
            add("diffusion_model.blocks.0.self_attn.q_proj", 256, 256);
            add("diffusion_model.blocks.1.self_attn.q_proj", 256, 256);
            add("diffusion_model.blocks.1.mlp.layer2", 256, 512);
            add("diffusion_model.blocks.2.cross_attn.output_proj", 256, 256);
            // Non-block and cross_kv targets (must merge immediately, never deferred).
            add("diffusion_model.x_embedder.proj.1", 256, 64);
            add("diffusion_model.final_layer.linear", 64, 256);
            add("diffusion_model.blocks.0.cross_attn.k_proj", 256, 256);
            // int8_convrot bypass targets (both resident and streamed, plus cross_kv bypass).
            add("diffusion_model.blocks.0.self_attn.v_proj", 256, 256);
            add("diffusion_model.blocks.2.mlp.layer1", 512, 256);
            add("diffusion_model.blocks.1.cross_attn.k_proj", 256, 256);
            return m;
        };

        const auto lora1_path = tmp_dir / "lora_chain_1.safetensors";
        const auto lora2_path = tmp_dir / "lora_chain_2.safetensors";
        save_eval_safetensors(lora1_path, build_lora_map(8320, 4));
        save_eval_safetensors(lora2_path, build_lora_map(8360, 8));

        const Array latent = synth_f32({1, 16, 4, 4}, 8390, 0.3f);
        const Array pos_ctx = synth_f32({6, 256}, 8391, 0.25f);
        const Array neg_ctx = synth_f32({4, 256}, 8392, 0.25f);
        const auto rope = build_3d_ntk_rope(2, 2, cfg);
        mx::eval(latent, pos_ctx, neg_ctx, rope.cos, rope.sin);

        // Eager reference (no deferred_dense).
        DitConfig ref_cfg{};
        ref_cfg.context_pad_len = cfg.context_pad_len;
        Weights w_ref = load_dit_weights(st_path, ref_cfg);
        AnimaLoraBypasses ref_bp;
        apply_lora_file(w_ref, lora1_path, 0.8f, LoraDomain::Dit, &ref_bp, nullptr);
        apply_lora_file(w_ref, lora2_path, 0.45f, LoraDomain::Dit, &ref_bp, nullptr);
        const auto ref_kv_p = precompute_cross_kv(w_ref, pos_ctx, ref_cfg, true, &ref_bp);
        const auto ref_kv_n = precompute_cross_kv(w_ref, neg_ctx, ref_cfg, true, &ref_bp);
        const Array ref_single = dit_forward_step(w_ref, latent, ref_kv_p, rope, 0.55f, ref_cfg, &ref_bp);
        const auto [ref_pc, ref_pu] =
            dit_forward_pair(w_ref, latent, ref_kv_p, ref_kv_n, rope, 0.55f, ref_cfg, &ref_bp);
        mx::eval(ref_single, ref_pc, ref_pu);

        for (int resident : {0, 1, 3}) {
            DitConfig c{};
            c.context_pad_len = cfg.context_pad_len;
            Weights w = load_dit_weights(st_path, c);
            AnimaLoraBypasses bp;
            AnimaDeferredDenseLoraMap deferred;
            apply_lora_file(w, lora1_path, 0.8f, LoraDomain::Dit, &bp, &deferred);
            apply_lora_file(w, lora2_path, 0.45f, LoraDomain::Dit, &bp, &deferred);

            // Streamable dense block targets stayed unevaluated Load with 2-entry chain.
            const bool deferred_ok =
                is_unevaluated_load(w.get("blocks.1.self_attn.q_proj.weight")) &&
                deferred.count("blocks.1.self_attn.q_proj.weight") == 1 &&
                deferred.at("blocks.1.self_attn.q_proj.weight").size() == 2 &&
                deferred.count("x_embedder.proj.1.weight") == 0 &&
                deferred.count("blocks.0.cross_attn.k_proj.weight") == 0 &&
                bp.find("blocks.0.self_attn.v_proj").size() == 2 &&
                bp.find("blocks.2.mlp.layer1").size() == 2 &&
                bp.find("blocks.1.cross_attn.k_proj").size() == 2;

            auto [p_kv, n_kv] = precompute_cross_kv_and_release(w, bp, pos_ctx, &neg_ctx, c, true);
            const bool cross_kv_erased =
                !w.has("blocks.1.cross_attn.k_proj.weight") &&
                !w.has("blocks.1.cross_attn.v_proj.weight") &&
                !w.has("blocks.1.cross_attn.k_norm.weight") &&
                w.validated_convrot_prefixes.count("blocks.1.cross_attn.k_proj") == 0 &&
                bp.find("blocks.1.cross_attn.k_proj").empty();

            const auto stream = split_anima_streamed_layers(w, c, resident, &deferred);
            const bool split_ok = deferred.empty();

            const Array single =
                dit_forward_step(w, latent, p_kv, rope, 0.55f, c, &bp, &stream);
            const auto [pc, pu] =
                dit_forward_pair(w, latent, p_kv, *n_kv, rope, 0.55f, c, &bp, &stream);
            mx::eval(single, pc, pu);

            const std::string label =
                "anima_stream_lora_chain_and_bypass_0ulp_resident_" + std::to_string(resident);
            check(deferred_ok && cross_kv_erased && split_ok &&
                      bit_equal_raw(single, ref_single) &&
                      bit_equal_raw(pc, ref_pc) && bit_equal_raw(pu, ref_pu),
                  label.c_str());
        }
    }

    // 4. AnimaRun end-to-end CFG + LoRA 0-ULP + cross_kv release + final-step dit_stream_ release.
    {
        const SynthAnimaFixture f = create_synth_anima_fixture();
        DirCleanup fixture_cleanup{f.dir};
        const std::string te_s = f.text_encoder.string();
        const std::string tf_s = f.transformer.string();
        const std::string vae_s = f.vae.string();
        const std::string lora_s = f.lora.string();
        const char* lora_paths[1] = {lora_s.c_str()};
        const float lora_scales[1] = {0.75f};
        const std::vector<float> sigmas{1.0f, 0.6f, 0.25f, 0.0f};
        const std::vector<ErSde3StepCoeffs> no_coeffs;

        auto run_with_resident = [&](const char* env_val, bool expect_stream) -> std::vector<uint8_t> {
            ScopedEnvVar env("VESPERFORGE_ANIMA_RESIDENT_LAYERS", env_val);
            const VfAnimaRequest req = make_run_request(
                f, te_s.c_str(), tf_s.c_str(), vae_s.c_str(),
                lora_paths, lora_scales, 1, sigmas, no_coeffs,
                0, 3.5f, 32, 32, 54321ULL);
            void* raw_run = nullptr;
            char err[512] = {};
            const int new_rc = vf_anima_run_new(&req, &raw_run, err, sizeof(err));
            if (new_rc != 0 || raw_run == nullptr) {
                std::printf("anima_stream_run_new error: %s\n", err);
                check(false, "anima_stream_run_new_ok");
                return {};
            }
            check(true, "anima_stream_run_new_ok");
            std::unique_ptr<void, decltype(&vf_anima_run_free)> run_guard(
                raw_run, &vf_anima_run_free);
            void* run = run_guard.get();
            const auto* r = static_cast<const AnimaRun*>(run);
            VfAnimaRunStep step{};
            bool checked_prepare = false;
            bool checked_final_denoise = false;
            bool step_failed = false;
            while (!step.done) {
                const int step_rc = vf_anima_run_step(run, &step, err, sizeof(err));
                if (step_rc != 0) {
                    std::printf("anima_stream_run_step error: %s\n", err);
                    check(false, "anima_stream_run_step_ok");
                    step_failed = true;
                    break;
                }
                check(true, "anima_stream_run_step_ok");
                if (step.stage == VF_ANIMA_STAGE_PREPARE_DIT &&
                    step.step_index == step.total_steps) {
                    checked_prepare = true;
                    const bool weights_present = r->dit_weights().has_value();
                    bool no_cross_kv_left = weights_present;
                    if (weights_present) {
                        for (const auto& [k, _] : r->dit_weights()->tensors) {
                            if (k.find(".cross_attn.k_proj") != std::string::npos ||
                                k.find(".cross_attn.v_proj") != std::string::npos ||
                                k.find(".cross_attn.k_norm") != std::string::npos) {
                                no_cross_kv_left = false;
                            }
                        }
                    }
                    const bool stream_state_ok = expect_stream
                        ? (r->dit_stream().has_value() && r->dit_stream()->resident_layers == 0)
                        : !r->dit_stream().has_value();
                    check(no_cross_kv_left && stream_state_ok,
                          expect_stream
                              ? "anima_stream_run_prepare_dit_erased_cross_kv_and_armed_stream"
                              : "anima_stream_run_prepare_dit_erased_cross_kv_full_resident");
                }
                if (step.stage == VF_ANIMA_STAGE_DENOISE_STEP &&
                    step.step_index + 1 == step.total_steps) {
                    checked_final_denoise = true;
                    check(!r->dit_stream().has_value() && !r->dit_weights().has_value(),
                          "anima_stream_run_final_denoise_releases_dit_stream_and_weights");
                }
            }
            check(!step_failed && checked_prepare && checked_final_denoise,
                  "anima_stream_run_observed_stages");
            if (step_failed) {
                return {};
            }
            uint32_t w = 0, h = 0;
            size_t len = 0;
            uint8_t* rgb = vf_anima_run_take_rgb8(run, &w, &h, &len, err, sizeof(err));
            std::vector<uint8_t> out;
            if (rgb) {
                out.assign(rgb, rgb + len);
                vf_anima_free_u8_buf(rgb);
            }
            return out;
        };

        const auto rgb_full = run_with_resident("2", false);
        const auto rgb_stream0 = run_with_resident("0", true);
        check(!rgb_full.empty() && rgb_full.size() == rgb_stream0.size() &&
                  max_abs_diff_u8(rgb_full, rgb_stream0.data(), rgb_stream0.size()) == 0,
              "anima_stream_run_e2e_cfg_lora_0_pixel_diff");
    }

    // 5. Budget curve, high-rank deferred_dense transient scratch, env & stream metadata fail-closed.
    {
        constexpr size_t kGiB = 1024ULL * 1024ULL * 1024ULL;
        auto pct128 = [](size_t x, size_t num, size_t den) -> size_t {
            return static_cast<size_t>((static_cast<__uint128_t>(x) * num) / den);
        };
        const size_t b10 = anima_dit_resident_budget_bytes(10ULL * kGiB);
        const size_t b12 = anima_dit_resident_budget_bytes(12ULL * kGiB);
        const size_t b16 = anima_dit_resident_budget_bytes(16ULL * kGiB);
        const size_t b21 = anima_dit_resident_budget_bytes(21ULL * kGiB);
        check(anima_dit_resident_budget_bytes(0) == 0 &&
                  anima_dit_resident_budget_bytes(8ULL * kGiB) == 6ULL * kGiB &&
                  b10 == pct128(10ULL * kGiB, 75u, 100u) &&
                  b12 == pct128(12ULL * kGiB, 7u, 10u) &&
                  b16 == 12ULL * kGiB &&
                  b21 == pct128(21ULL * kGiB, 88u, 100u) &&
                  anima_dit_resident_budget_bytes(32ULL * kGiB) == pct128(32ULL * kGiB, 88u, 100u) &&
                  anima_dit_resident_budget_bytes(10ULL * kGiB + 1) >= b10 &&
                  anima_dit_resident_budget_bytes(12ULL * kGiB + 1) >= b12 &&
                  anima_dit_resident_budget_bytes(16ULL * kGiB + 1) >= b16 &&
                  anima_dit_resident_budget_bytes(21ULL * kGiB - 1) <= b21 &&
                  anima_dit_resident_budget_bytes(std::numeric_limits<size_t>::max()) ==
                      pct128(std::numeric_limits<size_t>::max(), 88u, 100u),
              "anima_stream_budget_curve_exact_piecewise_and_no_overflow");

        DitConfig cfg{};
        cfg.num_layers = 4;
        cfg.hidden_size = 256;
        cfg.num_heads = 4;
        cfg.head_dim = 64;
        cfg.text_dim = 256;
        cfg.ffn_size = 512;
        cfg.adaln_rank = 256;

        check(anima_dit_activation_bytes(-10, cfg) == (512ULL << 20) &&
                  anima_dit_activation_bytes(std::numeric_limits<int>::max(), cfg) > (512ULL << 20),
              "anima_stream_activation_bytes_saturates");

        const auto st_path = tmp_dir / "dit_budget_4l.safetensors";
        save_eval_safetensors(st_path, build_raw_dit_single(cfg, "net.", true, false, 8400));
        DitConfig loaded_cfg{};
        Weights w = load_dit_weights(st_path, loaded_cfg);

        check(!anima_dit_resident_layers(w, loaded_cfg, 0, 0).has_value(),
              "anima_stream_zero_budget_returns_nullopt");
        {
            ScopedEnvVar e_empty("VESPERFORGE_ANIMA_RESIDENT_LAYERS", "");
            assert_throws_substr(
                [&]() {
                    (void)resolve_anima_resident_layers(
                        w, loaded_cfg, std::numeric_limits<size_t>::max(), nullptr, nullptr, 0);
                },
                "does not fit within resident memory budget",
                "anima_stream_resolve_infeasible_throws");
        }

        // Measure per-layer streamable bytes and non-streamable bytes.
        size_t non_streamable = 0;
        size_t layer_bytes = 0;
        for (const auto& [k, t] : w.tensors) {
            const int layer = parse_streamable_anima_block_weight(k, loaded_cfg.num_layers);
            if (layer == 0 && t.ndim() == 2 && is_unevaluated_load(t)) {
                layer_bytes += t.nbytes();
            } else if (layer < 0) {
                non_streamable += t.nbytes();
            }
        }

        // Non-streamable (already evaluated) weights still enforce budget_bytes via std::nullopt.
        {
            DitConfig eval_cfg{};
            Weights w_eval = load_dit_weights(st_path, eval_cfg);
            std::vector<Array> all_vals;
            all_vals.reserve(w_eval.tensors.size());
            size_t total_eval_bytes = 0;
            for (auto& [k, v] : w_eval.tensors) {
                (void)k;
                all_vals.push_back(v);
                total_eval_bytes += v.nbytes();
            }
            mx::eval(all_vals);
            check(!anima_dit_resident_layers(w_eval, eval_cfg, 0, total_eval_bytes - 1).has_value() &&
                      anima_dit_resident_layers(w_eval, eval_cfg, 0, total_eval_bytes) ==
                          std::optional<int>(eval_cfg.num_layers),
                  "anima_stream_non_streamable_enforces_budget_nullopt");
        }

        // 5a. Single-layer full-resident prepare-time merge peak + extra_resident_bytes exact boundary:
        // raw weight + raw BF16 rank-256 A/B + extra_resident_bytes fit without scratch,
        // so only FP32 merge scratch pushes prepare_peak over budget (returns nullopt when infeasible).
        {
            DitConfig cfg1 = cfg;
            cfg1.num_layers = 1;
            const auto st1_path = tmp_dir / "dit_budget_1l.safetensors";
            save_eval_safetensors(st1_path, build_raw_dit_single(cfg1, "net.", true, false, 8410));
            DitConfig c1{};
            Weights w1 = load_dit_weights(st1_path, c1);
            size_t non_stream_1 = 0;
            size_t layer0_bytes = 0;
            for (const auto& [k, t] : w1.tensors) {
                const int layer = parse_streamable_anima_block_weight(k, c1.num_layers);
                if (layer == 0 && t.ndim() == 2 && is_unevaluated_load(t)) {
                    layer0_bytes += t.nbytes();
                } else {
                    non_stream_1 += t.nbytes();
                }
            }
            AnimaDeferredDenseLoraMap d1;
            constexpr int kRank = 256;
            Array down = synth_bf16({kRank, 256}, 8420, 0.05f);
            Array up = synth_bf16({256, kRank}, 8421, 0.05f);
            mx::eval(down, up);
            const size_t raw_lora_bytes = down.nbytes() + up.nbytes();
            const size_t down_f32 = down.size() * sizeof(float);
            const size_t up_f32 = up.size() * sizeof(float);
            const size_t q_base_bytes = 256u * 256u * sizeof(uint16_t);
            const size_t q_f32_bytes = 256u * 256u * sizeof(float);
            const size_t expected_merge_scratch =
                down_f32 + up_f32 + 3u * q_f32_bytes + q_base_bytes;
            d1["blocks.0.self_attn.q_proj.weight"].emplace_back(
                std::move(down), std::move(up), 1.0f);

            constexpr size_t kExtraResident = 256ULL << 20; // 256 MiB precomputed KV/mod/rope
            const size_t raw_total = non_stream_1 + kExtraResident + layer0_bytes + raw_lora_bytes;
            const size_t exact_prepare_peak = raw_total + expected_merge_scratch;
            // With activation_bytes = 0, prepare_peak (raw_total + scratch) > denoise_peak (W).
            check(!anima_dit_resident_layers(w1, c1, 0, raw_total, &d1, nullptr, kExtraResident).has_value() &&
                      !anima_dit_resident_layers(w1, c1, 0, exact_prepare_peak - 1, &d1, nullptr, kExtraResident).has_value() &&
                      anima_dit_resident_layers(w1, c1, 0, exact_prepare_peak, &d1, nullptr, kExtraResident) ==
                          std::optional<int>(1),
                  "anima_stream_single_layer_resident_prepare_peak_with_extra_resident_exact_boundary");

            // When activation_bytes dominates (512 MiB), denoise_peak for full-resident r=1 excludes
            // merged-and-cleared resident LoRA A/B: budget == W + 512 MiB fits r=1, -1B is nullopt.
            constexpr size_t kAct512M = 512ULL << 20;
            const size_t w_plus_extra = non_stream_1 + kExtraResident + layer0_bytes;
            const size_t full_res_denoise_budget = w_plus_extra + kAct512M;
            check(anima_dit_resident_layers(w1, c1, kAct512M, full_res_denoise_budget, &d1, nullptr, kExtraResident) ==
                          std::optional<int>(1) &&
                      !anima_dit_resident_layers(w1, c1, kAct512M, full_res_denoise_budget - 1, &d1, nullptr, kExtraResident).has_value(),
                  "anima_stream_full_resident_denoise_excludes_cleared_resident_lora_ab");
        }

        // 5c. Unequal block sizes (S, S, 2S via int8_convrot on blocks 0..1 and BF16 on block 2):
        // adjacent 2-block window is S + 2S = 3S (not 2 * 2S = 4S); budget 3S picks r=0, 3S-1 is nullopt.
        {
            DitConfig cfg3 = cfg;
            cfg3.num_layers = 3;
            auto raw3 = build_raw_dit_single(cfg3, "net.", true, false, 8430);
            const char* stream_projs[] = {
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
                "self_attn.output_proj.weight",
                "cross_attn.q_proj.weight",
                "cross_attn.output_proj.weight",
                "mlp.layer1.weight",
                "mlp.layer2.weight",
            };
            for (int b = 0; b < 2; ++b) {
                for (const char* proj : stream_projs) {
                    quantize_convrot_entry(
                        raw3, "net.blocks." + std::to_string(b) + "." + proj, false);
                }
            }
            const auto st3_path = tmp_dir / "dit_budget_unequal_3l.safetensors";
            save_eval_safetensors(st3_path, std::move(raw3));
            DitConfig c3{};
            Weights w3 = load_dit_weights(st3_path, c3);
            size_t non_stream_3 = 0;
            size_t s_bytes[3] = {0, 0, 0};
            for (const auto& [k, t] : w3.tensors) {
                const int layer = parse_streamable_anima_block_weight(k, c3.num_layers);
                if (layer >= 0 && t.ndim() == 2 && is_unevaluated_load(t)) {
                    s_bytes[layer] += t.nbytes();
                } else {
                    non_stream_3 += t.nbytes();
                }
            }
            const size_t adj_window_3s = s_bytes[1] + s_bytes[2];
            check(s_bytes[0] == s_bytes[1] && s_bytes[2] == 2u * s_bytes[0] &&
                      anima_dit_resident_layers(w3, c3, 0, non_stream_3 + adj_window_3s) ==
                          std::optional<int>(0) &&
                      !anima_dit_resident_layers(w3, c3, 0, non_stream_3 + adj_window_3s - 1).has_value(),
                  "anima_stream_unequal_block_adjacent_window_3s_exact_boundary");
        }

        // 5b. Multi-layer mixed resident/streamed exact boundary:
        // (i) High-rank LoRA on streamed layer 3 only: distinguishes feasible r=0, feasible r=1,
        //     and infeasible std::nullopt, with only FP32 merge scratch crossing the r=1 threshold.
        // (ii) High-rank LoRA on resident layer 1 only + extra_resident_bytes > 0:
        //      prepare_peak > denoise_peak governs exact r=2 vs infeasible/downgrade boundary.
        {
            constexpr int kHighRank = 256;
            const size_t m1_base_bytes = 512u * 256u * sizeof(uint16_t);
            const size_t m1_f32_bytes = 512u * 256u * sizeof(float);
            const size_t down_f32 = static_cast<size_t>(kHighRank) * 256u * sizeof(float);
            const size_t up_f32 = 512u * static_cast<size_t>(kHighRank) * sizeof(float);
            const size_t expected_m1_scratch =
                down_f32 + up_f32 + 3u * m1_f32_bytes + m1_base_bytes;

            // (i) Streamed suffix FP32 merge scratch boundary (layer 3 only).
            AnimaDeferredDenseLoraMap d_stream;
            Array ds_down = synth_bf16({kHighRank, 256}, 8450, 0.05f);
            Array ds_up = synth_bf16({512, kHighRank}, 8451, 0.05f);
            mx::eval(ds_down, ds_up);
            const size_t raw_ab = ds_down.nbytes() + ds_up.nbytes();
            d_stream["blocks.3.mlp.layer1.weight"].emplace_back(
                std::move(ds_down), std::move(ds_up), 1.0f);

            const size_t act_bytes = 64u * 1024u;
            const size_t raw_r1_no_scratch =
                non_streamable + raw_ab + 1u * layer_bytes + 2u * layer_bytes + act_bytes;
            const size_t exact_r0_denoise_peak =
                non_streamable + raw_ab + 2u * layer_bytes + act_bytes + expected_m1_scratch;
            const size_t exact_r1_denoise_peak = raw_r1_no_scratch + expected_m1_scratch;
            check(!anima_dit_resident_layers(w, loaded_cfg, act_bytes, exact_r0_denoise_peak - 1, &d_stream, nullptr).has_value() &&
                      anima_dit_resident_layers(w, loaded_cfg, act_bytes, exact_r0_denoise_peak, &d_stream, nullptr) ==
                          std::optional<int>(0) &&
                      !anima_dit_resident_layers(w, loaded_cfg, act_bytes, raw_r1_no_scratch, &d_stream, nullptr).has_value() &&
                      anima_dit_resident_layers(w, loaded_cfg, act_bytes, exact_r1_denoise_peak - 1, &d_stream, nullptr) ==
                          std::optional<int>(0) &&
                      anima_dit_resident_layers(w, loaded_cfg, act_bytes, exact_r1_denoise_peak, &d_stream, nullptr) ==
                          std::optional<int>(1),
                  "anima_stream_high_rank_deferred_dense_denoise_peak_exact_boundary");

            // (ii) Mixed resident-prefix prepare_peak boundary with extra_resident_bytes (layer 1 only).
            constexpr int kPrefixRank = 384;
            constexpr size_t kExtraRes = 256ULL << 20;
            const size_t p_down_f32 = static_cast<size_t>(kPrefixRank) * 256u * sizeof(float);
            const size_t p_up_f32 = 512u * static_cast<size_t>(kPrefixRank) * sizeof(float);
            const size_t expected_prefix_scratch =
                p_down_f32 + p_up_f32 + 3u * m1_f32_bytes + m1_base_bytes;
            AnimaDeferredDenseLoraMap d_prefix;
            Array dp_down = synth_bf16({kPrefixRank, 256}, 8452, 0.05f);
            Array dp_up = synth_bf16({512, kPrefixRank}, 8453, 0.05f);
            mx::eval(dp_down, dp_up);
            const size_t p_raw_ab = dp_down.nbytes() + dp_up.nbytes();
            d_prefix["blocks.1.mlp.layer1.weight"].emplace_back(
                std::move(dp_down), std::move(dp_up), 1.0f);

            const size_t r2_prepare_peak =
                non_streamable + kExtraRes + p_raw_ab + 2u * layer_bytes + expected_prefix_scratch;
            const size_t r2_denoise_peak =
                non_streamable + kExtraRes + p_raw_ab + 2u * layer_bytes + 2u * layer_bytes;
            const size_t exact_r2_mixed_peak = std::max(r2_prepare_peak, r2_denoise_peak);
            check(r2_prepare_peak > r2_denoise_peak &&
                      !anima_dit_resident_layers(w, loaded_cfg, 0, exact_r2_mixed_peak - 1, &d_prefix, nullptr, kExtraRes).has_value() &&
                      anima_dit_resident_layers(w, loaded_cfg, 0, exact_r2_mixed_peak, &d_prefix, nullptr, kExtraRes) ==
                          std::optional<int>(2),
                  "anima_stream_mixed_resident_prefix_prepare_peak_exact_boundary");
        }

        // VESPERFORGE_ANIMA_RESIDENT_LAYERS valid & fail-closed invalid cases.
        {
            ScopedEnvVar e_empty("VESPERFORGE_ANIMA_RESIDENT_LAYERS", "");
            const int auto_r = resolve_anima_resident_layers(w, loaded_cfg, 0);
            check(auto_r >= 0 && auto_r <= loaded_cfg.num_layers,
                  "anima_stream_env_empty_uses_auto_plan");
        }
        {
            ScopedEnvVar e0("VESPERFORGE_ANIMA_RESIDENT_LAYERS", "0");
            check(resolve_anima_resident_layers(w, loaded_cfg, 0) == 0,
                  "anima_stream_env_valid_zero");
        }
        {
            ScopedEnvVar e2("VESPERFORGE_ANIMA_RESIDENT_LAYERS", "2");
            check(resolve_anima_resident_layers(w, loaded_cfg, 0) == 2,
                  "anima_stream_env_valid_partial");
        }
        for (const char* bad_val : {"-1", " 1", "1 ", "1a", "1234567", "5"}) {
            ScopedEnvVar eb("VESPERFORGE_ANIMA_RESIDENT_LAYERS", bad_val);
            assert_throws_substr(
                [&]() { (void)resolve_anima_resident_layers(w, loaded_cfg, 0); },
                "VESPERFORGE_ANIMA_RESIDENT_LAYERS",
                "anima_stream_env_invalid_fail_closed");
        }

        // split_anima_streamed_layers out-of-range fail-closed.
        assert_throws_substr(
            [&]() { (void)split_anima_streamed_layers(w, loaded_cfg, -1); },
            "out of range",
            "anima_stream_split_negative_fail_closed");
        assert_throws_substr(
            [&]() { (void)split_anima_streamed_layers(w, loaded_cfg, loaded_cfg.num_layers + 1); },
            "out of range",
            "anima_stream_split_exceeds_layers_fail_closed");

        // Invalid AnimaDitLayerStream metadata fail-closed on forward entry.
        const Array lat = synth_f32({1, 16, 4, 4}, 8490, 0.2f);
        const Array ctx = synth_f32({4, 256}, 8491, 0.2f);
        const auto kv = precompute_cross_kv(w, ctx, loaded_cfg, true);
        const auto rope = build_3d_ntk_rope(2, 2, loaded_cfg);

        AnimaDitLayerStream bad_neg;
        bad_neg.resident_layers = -1;
        bad_neg.sources.resize(4);
        bad_neg.block_dense_loras.resize(4);
        assert_throws_substr(
            [&]() { (void)dit_forward_step(w, lat, kv, rope, 0.5f, loaded_cfg, nullptr, &bad_neg); },
            "layer stream metadata",
            "anima_stream_invalid_resident_neg_fail_closed");

        AnimaDitLayerStream bad_sources;
        bad_sources.resident_layers = 0;
        bad_sources.sources.resize(2);
        bad_sources.block_dense_loras.resize(4);
        assert_throws_substr(
            [&]() { (void)dit_forward_pair(w, lat, kv, kv, rope, 0.5f, loaded_cfg, nullptr, &bad_sources); },
            "layer stream metadata",
            "anima_stream_invalid_sources_size_fail_closed");

        AnimaDitLayerStream bad_loras;
        bad_loras.resident_layers = 0;
        bad_loras.sources.resize(4);
        bad_loras.block_dense_loras.resize(1);
        assert_throws_substr(
            [&]() { (void)dit_forward_step(w, lat, kv, rope, 0.5f, loaded_cfg, nullptr, &bad_loras); },
            "layer stream metadata",
            "anima_stream_invalid_loras_size_fail_closed");

        // Cross-layer misplaced deferred dense LoRA, resident-layer LoRA, and duplicate source key fail closed.
        {
            DitConfig c_dup{};
            Weights w_dup = load_dit_weights(st_path, c_dup);
            auto valid_stream = split_anima_streamed_layers(w_dup, c_dup, 0);

            AnimaDitLayerStream misplaced = valid_stream;
            misplaced.block_dense_loras[0]["blocks.1.self_attn.q_proj.weight"].emplace_back(
                synth_bf16({4, 256}, 8495, 0.05f), synth_bf16({256, 4}, 8496, 0.05f), 1.0f);
            assert_throws_substr(
                [&]() { (void)dit_forward_step(w_dup, lat, kv, rope, 0.5f, c_dup, nullptr, &misplaced); },
                "missing from layer 0 sources",
                "anima_stream_misplaced_cross_layer_lora_fail_closed");

            AnimaDitLayerStream dup_src = valid_stream;
            dup_src.sources[0].push_back(dup_src.sources[0].front());
            assert_throws_substr(
                [&]() { (void)dit_forward_step(w_dup, lat, kv, rope, 0.5f, c_dup, nullptr, &dup_src); },
                "duplicate source key",
                "anima_stream_duplicate_source_key_fail_closed");

            AnimaDitLayerStream resident_lora = valid_stream;
            resident_lora.resident_layers = 1;
            resident_lora.block_dense_loras[0]["blocks.0.self_attn.q_proj.weight"].emplace_back(
                synth_bf16({4, 256}, 8497, 0.05f), synth_bf16({256, 4}, 8498, 0.05f), 1.0f);
            assert_throws_substr(
                [&]() { (void)dit_forward_step(w_dup, lat, kv, rope, 0.5f, c_dup, nullptr, &resident_lora); },
                "resident layer 0",
                "anima_stream_deferred_lora_on_resident_layer_fail_closed");

            // Copy block 1 source into sources[0] and move its LoRA to bucket 0 -> must fail closed.
            AnimaDitLayerStream cross_bucket_src = valid_stream;
            auto blk1_q = std::find_if(
                cross_bucket_src.sources[1].begin(), cross_bucket_src.sources[1].end(),
                [](const auto& kv_pair) { return kv_pair.first == "blocks.1.self_attn.q_proj.weight"; });
            check(blk1_q != cross_bucket_src.sources[1].end(),
                  "anima_stream_found_block1_q_proj_source");
            if (blk1_q != cross_bucket_src.sources[1].end()) {
                cross_bucket_src.sources[0].push_back(*blk1_q);
                cross_bucket_src.block_dense_loras[0]["blocks.1.self_attn.q_proj.weight"].emplace_back(
                    synth_bf16({4, 256}, 8499, 0.05f), synth_bf16({256, 4}, 8500, 0.05f), 1.0f);
                assert_throws_substr(
                    [&]() { (void)dit_forward_step(w_dup, lat, kv, rope, 0.5f, c_dup, nullptr, &cross_bucket_src); },
                    "misplaced source key on layer 0",
                    "anima_stream_cross_bucket_source_and_lora_fail_closed");
            }
        }
    }
}

void test_anima_streamed_shared_block_cfg_0_ulp_and_halving() {
    const auto tmp_dir = std::filesystem::temp_directory_path() /
        ("vf_anima_shared_block_" + std::to_string(getpid()));
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);

    auto max_abs_diff_f32 = [](const Array& a, const Array& b) -> float {
        const auto diff = mx::abs(mx::astype(a, mx::float32) - mx::astype(b, mx::float32));
        const auto m = mx::max(diff);
        mx::eval(m);
        return m.item<float>();
    };

    DitConfig cfg{};
    cfg.num_layers = 4;
    cfg.hidden_size = 256;
    cfg.num_heads = 4;
    cfg.head_dim = 64;
    cfg.text_dim = 256;
    cfg.ffn_size = 512;
    cfg.adaln_rank = 256;
    cfg.context_pad_len = 32;

    const Array latent = synth_f32({1, 16, 4, 4}, 9100, 0.3f);
    const Array pos_ctx = synth_f32({7, 256}, 9101, 0.25f);
    const Array neg_ctx = synth_f32({3, 256}, 9102, 0.25f);
    const auto rope = build_3d_ntk_rope(2, 2, cfg);
    mx::eval(latent, pos_ctx, neg_ctx, rope.cos, rope.sin);

    // Build a deferred dense LoRA file covering resident and streamed blocks.
    const auto lora_path = tmp_dir / "lora_shared.safetensors";
    {
        uint32_t s = 9110;
        std::unordered_map<std::string, Array> m;
        auto add = [&](const std::string& target, int out_n, int in_k) {
            m.emplace(target + ".lora_A.weight", synth_bf16({4, in_k}, s++, 0.08f));
            m.emplace(target + ".lora_B.weight", synth_bf16({out_n, 4}, s++, 0.08f));
            m.emplace(target + ".alpha", Array(2.0f, mx::float32));
        };
        add("diffusion_model.blocks.0.self_attn.q_proj", 256, 256);
        add("diffusion_model.blocks.2.mlp.layer1", 512, 256);
        add("diffusion_model.blocks.3.cross_attn.output_proj", 256, 256);
        mx::save_safetensors(lora_path.string(), m);
    }

    struct Variant {
        const char* name;
        bool quantize_blocks;
        bool with_deferred_lora;
        uint32_t seed;
    };
    const Variant variants[] = {
        {"bf16", false, false, 9200},
        {"i8_convrot", true, false, 9300},
        {"bf16_deferred_lora", false, true, 9400},
    };

    for (const auto& v : variants) {
        auto raw = build_raw_dit_single(cfg, "net.", true, false, v.seed);
        if (v.quantize_blocks) {
            for (int i = 0; i < cfg.num_layers; ++i) {
                const std::string p = "net.blocks." + std::to_string(i) + ".";
                for (const char* leaf : {
                         "self_attn.q_proj.weight",
                         "self_attn.k_proj.weight",
                         "self_attn.v_proj.weight",
                         "self_attn.output_proj.weight",
                         "cross_attn.q_proj.weight",
                         "cross_attn.output_proj.weight",
                         "mlp.layer1.weight",
                         "mlp.layer2.weight",
                     }) {
                    quantize_convrot_entry(raw, p + leaf, false);
                }
            }
        }
        const auto st_path = tmp_dir / (std::string("dit_") + v.name + ".safetensors");
        mx::save_safetensors(st_path.string(), raw);

        for (const int resident : {0, cfg.num_layers / 2}) {
            DitConfig c{};
            c.context_pad_len = cfg.context_pad_len;
            Weights w = load_dit_weights(st_path, c);
            AnimaLoraBypasses bp;
            AnimaDeferredDenseLoraMap deferred;
            if (v.with_deferred_lora) {
                apply_lora_file(w, lora_path, 0.7f, LoraDomain::Dit, &bp, &deferred);
            }
            auto [p_kv, n_kv] = precompute_cross_kv_and_release(w, bp, pos_ctx, &neg_ctx, c, true);
            const std::vector<float> sigmas = {0.65f};
            const auto mods = precompute_step_modulations(w, sigmas, c, bp);
            const auto stream = split_anima_streamed_layers(
                w, c, resident, v.with_deferred_lora ? &deferred : nullptr);

            const uint64_t expected_streamed = static_cast<uint64_t>(c.num_layers - resident);
            Array pc_off(0.0f), pu_off(0.0f);
            uint64_t mat_off = 0;
            {
                ScopedEnvVar off("VESPERFORGE_ANIMA_STREAM_SHARED_BLOCK", "0");
                const uint64_t before = anima_stream_block_materialization_count();
                std::tie(pc_off, pu_off) = dit_forward_pair_modulated(
                    w, latent, p_kv, *n_kv, rope, mods[0], c, &bp, &stream);
                mx::eval(pc_off, pu_off);
                mat_off = anima_stream_block_materialization_count() - before;
            }

            Array pc_on(0.0f), pu_on(0.0f);
            uint64_t mat_on = 0;
            {
                ScopedEnvVar on("VESPERFORGE_ANIMA_STREAM_SHARED_BLOCK", "1");
                const uint64_t before = anima_stream_block_materialization_count();
                std::tie(pc_on, pu_on) = dit_forward_pair_modulated(
                    w, latent, p_kv, *n_kv, rope, mods[0], c, &bp, &stream);
                mx::eval(pc_on, pu_on);
                mat_on = anima_stream_block_materialization_count() - before;
            }

            const bool exact =
                max_abs_diff_f32(pc_on, pc_off) == 0.0f &&
                max_abs_diff_f32(pu_on, pu_off) == 0.0f &&
                bit_equal_raw(pc_on, pc_off) &&
                bit_equal_raw(pu_on, pu_off);
            const bool halved =
                mat_off == 2ULL * expected_streamed &&
                mat_on == expected_streamed;
            const std::string label = std::string("anima_stream_shared_block_") + v.name +
                "_r" + std::to_string(resident) + "_0_ulp_and_halved";
            check(exact && halved, label.c_str());
        }
    }

    std::filesystem::remove_all(tmp_dir);
}

void test_anima_cooperative_staged_loading_and_abort() {
    const auto tmp_dir = std::filesystem::temp_directory_path() /
        ("vf_anima_coop_staged_" + std::to_string(getpid()));
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);

    // Build a 6-layer Qwen3 and 6-layer DiT fixture so EncodeText, PrepareDit,
    // and WarmResidentDit each span multiple ticks deterministically.
    SynthAnimaFixture f{};
    f.dir = tmp_dir;
    f.text_encoder = tmp_dir / "qwen3_6l";
    f.transformer = tmp_dir / "anima_dit_6l.safetensors";
    f.vae = tmp_dir / "vae.safetensors";
    f.lora = tmp_dir / "lora_dense.safetensors";
    f.pos_qwen_ids = {2, 5, 7, 11};
    f.pos_qwen_mask = {1, 1, 1, 1};
    f.pos_t5_ids = {4, 9, 1};
    f.pos_t5_mask = {1, 1, 1};
    f.neg_qwen_ids = {0};
    f.neg_qwen_mask = {0};
    f.neg_t5_ids = {1};
    f.neg_t5_mask = {1};

    std::filesystem::create_directories(f.text_encoder);
    {
        std::ofstream cfg_out(f.text_encoder / "config.json");
        cfg_out << R"({
            "num_hidden_layers": 6,
            "hidden_size": 256,
            "intermediate_size": 256,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 128,
            "rope_theta": 1000000.0,
            "rms_norm_eps": 1e-6
        })";
        uint32_t s = 9500;
        const int h = 256;
        std::unordered_map<std::string, Array> qmap;
        const std::string r = "model.language_model.";
        qmap.emplace(r + "embed_tokens.weight", synth_bf16({16, h}, s++));
        for (int i = 0; i < 6; ++i) {
            const std::string l = r + "layers." + std::to_string(i);
            qmap.emplace(l + ".input_layernorm.weight", synth_norm_bf16(h, s++));
            qmap.emplace(l + ".self_attn.q_proj.weight", synth_bf16({256, h}, s++));
            qmap.emplace(l + ".self_attn.k_proj.weight", synth_bf16({128, h}, s++));
            qmap.emplace(l + ".self_attn.v_proj.weight", synth_bf16({128, h}, s++));
            qmap.emplace(l + ".self_attn.o_proj.weight", synth_bf16({h, 256}, s++));
            qmap.emplace(l + ".self_attn.q_norm.weight", synth_norm_bf16(128, s++));
            qmap.emplace(l + ".self_attn.k_norm.weight", synth_norm_bf16(128, s++));
            qmap.emplace(l + ".post_attention_layernorm.weight", synth_norm_bf16(h, s++));
            qmap.emplace(l + ".mlp.gate_proj.weight", synth_bf16({h, h}, s++));
            qmap.emplace(l + ".mlp.up_proj.weight", synth_bf16({h, h}, s++));
            qmap.emplace(l + ".mlp.down_proj.weight", synth_bf16({h, h}, s++));
        }
        qmap.emplace(r + "norm.weight", synth_norm_bf16(h, s++));
        mx::save_safetensors((f.text_encoder / "model.safetensors").string(), qmap);
    }

    ConditionerConfig ccfg{};
    ccfg.num_layers = 2;
    ccfg.hidden_size = 256;
    ccfg.num_heads = 4;
    ccfg.head_dim = 64;
    ccfg.ffn_size = 512;
    ccfg.vocab_size = 64;

    DitConfig dcfg{};
    dcfg.num_layers = 6;
    dcfg.hidden_size = 256;
    dcfg.num_heads = 4;
    dcfg.head_dim = 64;
    dcfg.text_dim = 256;
    dcfg.ffn_size = 512;
    dcfg.adaln_rank = 256;
    dcfg.context_pad_len = 32;

    const auto cond_raw = build_raw_conditioner(ccfg, "net.llm_adapter.", 9600);
    auto bf16_dit_raw = build_raw_dit_single(dcfg, "net.", true, true, 9700);
    auto convrot_dit_raw = bf16_dit_raw;
    for (int i = 0; i < dcfg.num_layers; ++i) {
        const std::string p = "net.blocks." + std::to_string(i) + ".";
        for (const char* leaf : {
                 "self_attn.q_proj.weight",
                 "self_attn.k_proj.weight",
                 "self_attn.v_proj.weight",
                 "self_attn.output_proj.weight",
                 "cross_attn.q_proj.weight",
                 "cross_attn.output_proj.weight",
                 "mlp.layer1.weight",
                 "mlp.layer2.weight",
             }) {
            quantize_convrot_entry(convrot_dit_raw, p + leaf, false);
        }
    }
    for (const auto& [k, v] : cond_raw) {
        bf16_dit_raw.emplace(k, v);
        convrot_dit_raw.emplace(k, v);
    }
    mx::save_safetensors(f.transformer.string(), bf16_dit_raw);
    const auto convrot_tf = tmp_dir / "anima_dit_6l_convrot.safetensors";
    mx::save_safetensors(convrot_tf.string(), convrot_dit_raw);

    build_minimal_qwen16_vae_file(f.vae, 9800);

    {
        uint32_t s = 9900;
        std::unordered_map<std::string, Array> lmap;
        auto add = [&](const std::string& target, int out_n, int in_k) {
            lmap.emplace(target + ".lora_A.weight", synth_bf16({4, in_k}, s++, 0.08f));
            lmap.emplace(target + ".lora_B.weight", synth_bf16({out_n, 4}, s++, 0.08f));
            lmap.emplace(target + ".alpha", Array(2.0f, mx::float32));
        };
        add("diffusion_model.blocks.0.self_attn.q_proj", 256, 256);
        add("diffusion_model.blocks.1.mlp.layer1", 512, 256);
        add("diffusion_model.blocks.3.self_attn.output_proj", 256, 256);
        add("diffusion_model.blocks.5.mlp.layer2", 256, 512);
        mx::save_safetensors(f.lora.string(), lmap);
    }

    const std::string te_s = f.text_encoder.string();
    const std::string bf16_tf_s = f.transformer.string();
    const std::string convrot_tf_s = convrot_tf.string();
    const std::string vae_s = f.vae.string();
    const std::string lora_s = f.lora.string();
    const char* lora_paths[1] = {lora_s.c_str()};
    const float lora_scales[1] = {0.7f};
    const std::vector<float> sigmas{1.0f, 0.55f, 0.0f};
    const std::vector<ErSde3StepCoeffs> no_coeffs;

    vf::sync_current_thread_streams();
    mx::clear_cache();

    // 1. Stepped vs one-shot 0-ULP parity across no-LoRA, dense LoRA, convrot LoRA,
    //    and resident/streamed modes.
    struct ParityCase {
        const char* name;
        const char* tf_path;
        bool use_lora;
        const char* resident_env;
        const char* te_stream_env;
        int expected_te_ticks;
        int expected_prepare_ticks;
        int expected_warm_ticks;
    };
    const ParityCase cases[] = {
        {"no_lora_resident", bf16_tf_s.c_str(), false, "6", "0", 2, 5, 6},
        {"dense_lora_resident", bf16_tf_s.c_str(), true, "6", "0", 2, 5, 6},
        {"dense_lora_streamed_r2", bf16_tf_s.c_str(), true, "2", "1", 6, 5, 2},
        {"dense_lora_streamed_r0", bf16_tf_s.c_str(), true, "0", "0", 2, 5, 1},
        {"convrot_lora_resident", convrot_tf_s.c_str(), true, "6", "0", 2, 5, 6},
        {"convrot_lora_streamed_r2", convrot_tf_s.c_str(), true, "2", "0", 2, 5, 2},
    };

    for (const auto& tc : cases) {
        SynthAnimaFixture ref_f = f;
        ref_f.transformer = tc.tf_path;
        const float ref_lora_scale = tc.use_lora ? lora_scales[0] : 0.0f;
        const auto ref = run_sync_reference_rgb8(
            ref_f, sigmas, no_coeffs, 0, 3.0f, ref_lora_scale, 32, 32, 4242ULL);

        ScopedEnvVar res_env("VESPERFORGE_ANIMA_RESIDENT_LAYERS", tc.resident_env);
        ScopedEnvVar te_env("VESPERFORGE_IMAGE_TEXT_STREAM", tc.te_stream_env);

        const VfAnimaRequest req = make_run_request(
            ref_f, te_s.c_str(), tc.tf_path, vae_s.c_str(),
            tc.use_lora ? lora_paths : nullptr,
            tc.use_lora ? lora_scales : nullptr,
            tc.use_lora ? 1u : 0u,
            sigmas, no_coeffs, 0, 3.0f, 32, 32, 4242ULL);

        void* raw_run = nullptr;
        char err[512] = {};
        check(vf_anima_run_new(&req, &raw_run, err, sizeof(err)) == 0 && raw_run != nullptr,
              tc.name);
        std::unique_ptr<void, decltype(&vf_anima_run_free)> guard(raw_run, &vf_anima_run_free);

        int te_ticks = 0;
        int prep_ticks = 0;
        int warm_ticks = 0;
        VfAnimaRunStep step{};
        while (!step.done) {
            check(vf_anima_run_step(guard.get(), &step, err, sizeof(err)) == 0, tc.name);
            if (step.stage == VF_ANIMA_STAGE_ENCODE_TEXT) ++te_ticks;
            if (step.stage == VF_ANIMA_STAGE_PREPARE_DIT) ++prep_ticks;
            if (step.stage == VF_ANIMA_STAGE_WARM_RESIDENT_DIT) ++warm_ticks;
        }
        uint32_t w = 0, h = 0;
        size_t len = 0;
        uint8_t* rgb = vf_anima_run_take_rgb8(guard.get(), &w, &h, &len, err, sizeof(err));
        const int diff = rgb ? max_abs_diff_u8(ref, rgb, len) : 255;
        vf_anima_free_u8_buf(rgb);
        const std::string label = std::string("anima_coop_parity_") + tc.name;
        check(te_ticks == tc.expected_te_ticks &&
                  prep_ticks == tc.expected_prepare_ticks &&
                  warm_ticks == tc.expected_warm_ticks &&
                  diff == 0,
              label.c_str());
    }

    // 2. WarmResidentDit boundary assertions: 0..R-1 is_available()==true, R..N-1 !is_available().
    {
        ScopedEnvVar res_env("VESPERFORGE_ANIMA_RESIDENT_LAYERS", "2");
        ScopedEnvVar te_env("VESPERFORGE_IMAGE_TEXT_STREAM", "0");
        const VfAnimaRequest req = make_run_request(
            f, te_s.c_str(), bf16_tf_s.c_str(), vae_s.c_str(),
            lora_paths, lora_scales, 1, sigmas, no_coeffs, 0, 3.0f, 32, 32, 4242ULL);

        void* raw_run = nullptr;
        char err[512] = {};
        check(vf_anima_run_new(&req, &raw_run, err, sizeof(err)) == 0 && raw_run != nullptr,
              "anima_warm_boundary_new_ok");
        std::unique_ptr<void, decltype(&vf_anima_run_free)> guard(raw_run, &vf_anima_run_free);
        const auto* r = static_cast<const AnimaRun*>(guard.get());

        auto check_stream_sources_unevaluated = [&](int r_layers, int n_layers) -> bool {
            if (!r->dit_stream().has_value() || r->dit_stream()->resident_layers != r_layers) {
                return false;
            }
            for (int l = r_layers; l < n_layers; ++l) {
                const auto& srcs = r->dit_stream()->sources[static_cast<size_t>(l)];
                if (srcs.empty()) {
                    return false;
                }
                for (const auto& [key, arr] : srcs) {
                    (void)key;
                    if (arr.is_available()) {
                        return false;
                    }
                }
            }
            return true;
        };

        auto check_resident_layer_available = [&](int layer) -> bool {
            if (!r->dit_weights().has_value()) {
                return false;
            }
            const std::string pfx = "blocks." + std::to_string(layer) + ".";
            bool found = false;
            for (const auto& [key, arr] : r->dit_weights()->tensors) {
                if (starts_with(key, pfx)) {
                    found = true;
                    if (!arr.is_available()) {
                        return false;
                    }
                }
            }
            return found;
        };

        VfAnimaRunStep step{};
        // Advance through PrepareDit completion.
        while (true) {
            check(vf_anima_run_step(guard.get(), &step, err, sizeof(err)) == 0,
                  "anima_warm_boundary_step_ok");
            if (step.stage == VF_ANIMA_STAGE_PREPARE_DIT &&
                step.step_index == step.total_steps) {
                break;
            }
        }
        check(r->resident_dit_layers() == 2 &&
                  r->deferred_dense().count("blocks.0.self_attn.q_proj.weight") == 1 &&
                  r->deferred_dense().count("blocks.1.mlp.layer1.weight") == 1 &&
                  r->deferred_dense().size() == 2 &&
                  check_stream_sources_unevaluated(2, 6),
              "anima_warm_boundary_after_prepare_dit");

        // Warm layer 0.
        check(vf_anima_run_step(guard.get(), &step, err, sizeof(err)) == 0 &&
                  step.stage == VF_ANIMA_STAGE_WARM_RESIDENT_DIT &&
                  step.step_index == 1 && step.total_steps == 2,
              "anima_warm_boundary_tick_1");
        check(check_resident_layer_available(0) &&
                  r->deferred_dense().count("blocks.0.self_attn.q_proj.weight") == 0 &&
                  r->deferred_dense().count("blocks.1.mlp.layer1.weight") == 1 &&
                  check_stream_sources_unevaluated(2, 6),
              "anima_warm_boundary_after_layer_0");

        // Warm layer 1 (completes WarmResidentDit).
        check(vf_anima_run_step(guard.get(), &step, err, sizeof(err)) == 0 &&
                  step.stage == VF_ANIMA_STAGE_WARM_RESIDENT_DIT &&
                  step.step_index == 2 && step.total_steps == 2,
              "anima_warm_boundary_tick_2");
        check(check_resident_layer_available(0) &&
                  check_resident_layer_available(1) &&
                  r->deferred_dense().empty() &&
                  check_stream_sources_unevaluated(2, 6),
              "anima_warm_boundary_after_all_resident_layers");
    }

    // 3. Mid-stage abort at every stage returns mx::get_active_memory() to baseline.
    {
        vf::sync_current_thread_streams();
        mx::clear_cache();
        const size_t baseline_active = mx::get_active_memory();

        ScopedEnvVar res_env("VESPERFORGE_ANIMA_RESIDENT_LAYERS", "2");
        ScopedEnvVar te_env("VESPERFORGE_IMAGE_TEXT_STREAM", "0");
        const VfAnimaRequest req = make_run_request(
            f, te_s.c_str(), bf16_tf_s.c_str(), vae_s.c_str(),
            lora_paths, lora_scales, 1, sigmas, no_coeffs, 0, 3.0f, 32, 32, 4242ULL);

        // Total ticks before Done:
        // EncodeText: 2 (ticks 1..2)
        // EncodeConditioner: 1 (tick 3)
        // PrepareDit: 5 (ticks 4..8)
        // WarmResidentDit: 2 (ticks 9..10)
        // DenoiseStep: 2 (ticks 11..12)
        for (int abort_after = 1; abort_after <= 12; ++abort_after) {
            void* run = nullptr;
            char err[512] = {};
            check(vf_anima_run_new(&req, &run, err, sizeof(err)) == 0 && run != nullptr,
                  "anima_stage_abort_new_ok");
            VfAnimaRunStep step{};
            for (int t = 0; t < abort_after; ++t) {
                check(vf_anima_run_step(run, &step, err, sizeof(err)) == 0 && !step.done,
                      "anima_stage_abort_step_ok");
            }
            vf_anima_run_free(run);
            const std::string label =
                "anima_stage_abort_tick_" + std::to_string(abort_after) + "_memory_baseline";
            check(mx::get_active_memory() == baseline_active && mx::get_cache_memory() == 0,
                  label.c_str());
        }
    }

    std::filesystem::remove_all(tmp_dir);
}

} // namespace

int main() {
    test_fusion_dispatch_and_pipelined_eval();
    if (!mx::is_available(mx::Device::gpu)) {
        return 1;
    }
    mx::set_default_device(mx::Device::gpu);
    test_conditioner_dual_rope_exact_gelu_and_empty_prompt();
    test_standalone_diffusers_text_conditioner_without_prefix();
    test_patchify_68_to_64_and_asymmetric_unpatchify();
    test_3d_ntk_rope_fp32_and_temporal_skip();
    test_fused_qk_norm_3d_ntk_rope_0ulp();
    test_three_schemas_dynamic_layers_and_pos_embedder_whitelist();
    test_mlx_sinks_vs_explicit_zero_pad();
    test_dual_domain_lora_and_fail_closed();
    test_euler_and_er_sde3_samplers();
    test_mixed_bf16_and_int8_convrot_dit_adaln_and_lora_bypass();
    test_precomputed_step_modulation();
    test_run_handle_parity_and_cancellation();
    test_anima_fused_layernorm_adaln_0ulp_and_guards();
    test_anima_fused_exact_gelu_0ulp_and_guards();
    test_anima_fused_quant_h256_0ulp_and_guards();
    test_anima_dit_streaming_0ulp_and_guards();
    test_anima_streamed_shared_block_cfg_0_ulp_and_halving();
    test_anima_cooperative_staged_loading_and_abort();

    mx::synchronize();
    const size_t peak_bytes = mx::get_peak_memory();
    std::printf("Peak MLX memory: %.2f MiB\n", static_cast<double>(peak_bytes) / (1024.0 * 1024.0));
    if (failures != 0) {
        std::printf("FAILED %d checks\n", failures);
        return 1;
    }
    std::printf("ALL CHECKS PASSED\n");
    return 0;
}
