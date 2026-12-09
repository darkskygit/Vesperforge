// Synthetic parity suite for the Anima engine (AnimaTextConditioner,
// CosmosTransformer3DModel, native MLX softmax-sink cross-attention,
// three-schema weight loader, dual-domain FP32 LoRA, and Euler / ER-SDE-3).
//
//   c++ -std=c++20 -O2 -Wall -Wextra -Werror -Inative -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" tests/native_anima.cpp \
//     native/image_projection.cpp native/image_text_encoder.cpp \
//     native/image_vae_qwen16.cpp -L"$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" \
//     -lmlx -lobjc -o target/native_anima
//   target/native_anima

#include "anima.cpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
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

void test_scoped_cache_limit() {
    constexpr size_t limit = size_t{512} << 20;
    const size_t saved = mx::set_cache_limit(0);
    for (const size_t caller_limit : {limit * 2, limit, limit / 2, size_t{0}}) {
        mx::set_cache_limit(caller_limit);
        const size_t expected = std::min(caller_limit, limit);
        {
            const vf::moss::MossCacheLimit cap(limit);
            check(mx::set_cache_limit(expected) == expected, "anima_vae_cache_limit_respects_caller");
        }
        check(mx::set_cache_limit(caller_limit) == caller_limit, "anima_vae_cache_limit_restores_caller");
    }
    mx::set_cache_limit(saved);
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
        Weights w_copy = w_mixed;
        apply_lora_tensors(w_copy, lora, 1.0f, LoraDomain::Dit, nullptr);
    } catch (const std::runtime_error&) {
        missing_bypass_rejected = true;
    }
    check(missing_bypass_rejected, "anima_i8_lora_without_bypasses_fail_closed");

    Weights w_bf16_lora = w_bf16;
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

} // namespace

int main() {
    mx::set_default_device(mx::Device::gpu);
    test_scoped_cache_limit();
    test_conditioner_dual_rope_exact_gelu_and_empty_prompt();
    test_standalone_diffusers_text_conditioner_without_prefix();
    test_patchify_68_to_64_and_asymmetric_unpatchify();
    test_3d_ntk_rope_fp32_and_temporal_skip();
    test_three_schemas_dynamic_layers_and_pos_embedder_whitelist();
    test_mlx_sinks_vs_explicit_zero_pad();
    test_dual_domain_lora_and_fail_closed();
    test_euler_and_er_sde3_samplers();
    test_mixed_bf16_and_int8_convrot_dit_adaln_and_lora_bypass();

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
