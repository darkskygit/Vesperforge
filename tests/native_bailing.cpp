// Parameterized Ling-3.2 (Bailing V3) air + flash native kernel and synthetic
// end-to-end parity suite.
//
// Standalone build and run command (macOS Apple silicon, MLX_ROOT set):
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" \
//     native/bailing.cpp tests/native_bailing.cpp \
//     -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -framework Metal -o /tmp/native_bailing
//   /tmp/native_bailing [narrow-decode | narrow-draft]

#include "bailing_load.hpp"
#include "bailing_snapshot.hpp"
#include "metal_pipeline_counter.hpp"

#include <mlx/config.h>
#include <mlx/memory.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {

using namespace vf;
using namespace vf::bailing;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

Array rand_f32(const mx::Shape& shape, std::mt19937& rng, float scale = 0.25f) {
    size_t count = 1;
    for (int d : shape) {
        count *= static_cast<size_t>(d);
    }
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> buf(count);
    for (size_t i = 0; i < count; ++i) {
        buf[i] = dist(rng);
    }
    return Array(buf.data(), shape, mx::float32);
}

Array rand_bf16(const mx::Shape& shape, std::mt19937& rng, float scale = 0.25f) {
    return mx::astype(rand_f32(shape, rng, scale), mx::bfloat16);
}

bool bits_equal(const Array& a, const Array& b) {
    Array ac = mx::contiguous(a);
    Array bc = mx::contiguous(b);
    mx::eval({ac, bc});
    if (ac.shape() != bc.shape() || ac.dtype() != bc.dtype()) {
        return false;
    }
    if (ac.dtype() == mx::float32) {
        return mx::array_equal(mx::view(ac, mx::uint32), mx::view(bc, mx::uint32)).item<bool>();
    }
    if (ac.dtype() == mx::bfloat16) {
        return mx::array_equal(mx::view(ac, mx::uint16), mx::view(bc, mx::uint16)).item<bool>();
    }
    return mx::array_equal(ac, bc).item<bool>();
}

float max_abs_diff(const Array& a, const Array& b) {
    Array diff = mx::max(mx::abs(mx::astype(a, mx::float32) - mx::astype(b, mx::float32)));
    mx::eval(diff);
    return diff.item<float>();
}

LinearWeight make_fp8_linear(int out_dim, int in_dim, std::mt19937& rng, float scale = 0.15f) {
    auto [w_u8, s_inv] = quantize_fp8_block_128(rand_f32({out_dim, in_dim}, rng, scale));
    return LinearWeight::make_fp8_block(w_u8, s_inv);
}

LinearWeight make_dense_linear(int out_dim, int in_dim, std::mt19937& rng, float scale = 0.15f) {
    return LinearWeight::make_dense(rand_bf16({out_dim, in_dim}, rng, scale));
}

MlaLayerWeights build_synth_mla(const BailingV3Config& cfg, std::mt19937& rng, bool fp8_g_proj) {
    MlaLayerWeights mla;
    const int d = cfg.hidden_size;
    const int h = cfg.num_heads;
    const int qk = cfg.qk_head_dim();
    if (cfg.q_lora_rank.has_value()) {
        const int rq = *cfg.q_lora_rank;
        mla.q_a_proj = make_fp8_linear(rq, d, rng);
        mla.q_a_layernorm = mx::ones({rq}, mx::bfloat16);
        mla.q_b_proj = make_fp8_linear(h * qk, rq, rng);
    } else {
        mla.q_proj = make_fp8_linear(h * qk, d, rng);
    }
    mla.kv_a_proj_with_mqa = make_fp8_linear(cfg.latent_dim(), d, rng);
    mla.kv_a_layernorm = mx::ones({cfg.kv_lora_rank}, mx::bfloat16);
    mla.kv_b_proj = make_fp8_linear(h * (cfg.qk_nope_dim + cfg.v_head_dim), cfg.kv_lora_rank, rng);
    mla.g_proj = fp8_g_proj ? make_fp8_linear(h, d, rng) : make_dense_linear(h, d, rng);
    mla.dense = make_fp8_linear(d, h * cfg.v_head_dim, rng);
    return mla;
}

KdaLayerWeights build_synth_kda(const BailingV3Config& cfg, std::mt19937& rng) {
    KdaLayerWeights kda;
    const int d = cfg.hidden_size;
    const int p = cfg.kda_proj_dim();
    const int h = cfg.num_heads;
    kda.q_proj = make_fp8_linear(p, d, rng);
    kda.k_proj = make_fp8_linear(p, d, rng);
    kda.v_proj = make_fp8_linear(p, d, rng);
    kda.f_proj = make_fp8_linear(p, d, rng);
    kda.g_proj = make_fp8_linear(p, d, rng);
    kda.b_proj = make_dense_linear(h, d, rng);
    kda.o_proj = make_fp8_linear(d, p, rng);
    kda.q_conv1d = rand_bf16({p, 1, cfg.short_conv_kernel_size}, rng, 0.3f);
    kda.k_conv1d = rand_bf16({p, 1, cfg.short_conv_kernel_size}, rng, 0.3f);
    kda.v_conv1d = rand_bf16({p, 1, cfg.short_conv_kernel_size}, rng, 0.3f);
    kda.a_log = rand_f32({h}, rng, 0.2f);
    kda.dt_bias = rand_f32({p}, rng, 0.2f);
    kda.o_norm = mx::ones({cfg.head_dim}, mx::bfloat16);
    return kda;
}

MoeLayerWeights build_synth_moe(const BailingV3Config& cfg, std::mt19937& rng,
                                bool use_affine_experts, int affine_bits = 4) {
    MoeLayerWeights moe;
    const int d = cfg.hidden_size;
    const int inter = cfg.moe_inter_size;
    const int e = cfg.num_experts;
    moe.gate = make_dense_linear(e, d, rng, 0.2f);
    moe.expert_bias = rand_f32({e}, rng, 0.1f);

    Array wg = rand_f32({e, inter, d}, rng, 0.15f);
    Array wu = rand_f32({e, inter, d}, rng, 0.15f);
    Array wd = rand_f32({e, d, inter}, rng, 0.15f);
    if (use_affine_experts) {
        moe.gate_bank = quantize_expert_bank_affine(wg, affine_bits, 64);
        moe.up_bank = quantize_expert_bank_affine(wu, affine_bits, 64);
        moe.down_bank = quantize_expert_bank_affine(wd, affine_bits, 64);
    } else {
        auto [gw, gs] = quantize_fp8_block_128_3d(wg);
        auto [uw, us] = quantize_fp8_block_128_3d(wu);
        auto [dw, ds] = quantize_fp8_block_128_3d(wd);
        moe.gate_bank = ExpertBank3D::make_fp8_block(gw, gs);
        moe.up_bank = ExpertBank3D::make_fp8_block(uw, us);
        moe.down_bank = ExpertBank3D::make_fp8_block(dw, ds);
    }

    moe.shared_gate = make_fp8_linear(inter, d, rng);
    moe.shared_up = make_fp8_linear(inter, d, rng);
    moe.shared_down = make_fp8_linear(d, inter, rng);
    return moe;
}

BailingModel build_synth_model(const BailingV3Config& cfg, uint32_t seed,
                               bool use_affine_experts, int affine_bits = 4) {
    std::mt19937 rng(seed);
    BailingModel model(cfg);
    const int d = cfg.hidden_size;
    model.word_embeddings = rand_bf16({cfg.vocab_size, d}, rng, 0.25f);
    model.final_norm = mx::ones({d}, mx::bfloat16);
    model.lm_head = make_dense_linear(cfg.vocab_size, d, rng, 0.15f);

    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        auto& lw = model.layers[static_cast<size_t>(l)];
        lw.input_layernorm = mx::ones({d}, mx::bfloat16);
        lw.post_attention_layernorm = mx::ones({d}, mx::bfloat16);
        if (cfg.is_mla_layer(l)) {
            lw.mla = build_synth_mla(cfg, rng, false);
        } else {
            lw.kda = build_synth_kda(cfg, rng);
        }
        if (cfg.is_moe_layer(l)) {
            lw.moe = build_synth_moe(cfg, rng, use_affine_experts, affine_bits);
        } else {
            DenseMlpWeights dm;
            dm.gate_proj = make_fp8_linear(cfg.dense_inter_size, d, rng);
            dm.up_proj = make_fp8_linear(cfg.dense_inter_size, d, rng);
            dm.down_proj = make_fp8_linear(d, cfg.dense_inter_size, rng);
            lw.dense_mlp = std::move(dm);
        }
    }

    if (cfg.num_nextn_layers > 0) {
        MtpLayerWeights mtp;
        mtp.enorm = mx::ones({d}, mx::bfloat16);
        mtp.hnorm = mx::ones({d}, mx::bfloat16);
        mtp.final_layernorm = mx::ones({d}, mx::bfloat16);
        mtp.eh_proj = make_dense_linear(d, 2 * d, rng, 0.15f);
        mtp.input_layernorm = mx::ones({d}, mx::bfloat16);
        mtp.post_attention_layernorm = mx::ones({d}, mx::bfloat16);
        // MTP attention.g_proj is FP8 single tail block in both air and flash.
        mtp.mla = build_synth_mla(cfg, rng, true);
        mtp.moe = build_synth_moe(cfg, rng, use_affine_experts, affine_bits);
        model.mtp = std::move(mtp);
    }

    model.validate();
    return model;
}

void test_production_configs() {
    auto air = BailingV3Config::ling32_air();
    air.validate();
    check(!air.q_lora_rank.has_value(), "air q_lora_rank must be nullopt");
    check(air.layer_group_size == 6 && air.first_k_dense_replace == 2, "air topology mismatch");
    check(air.num_hidden_layers == 42 && air.num_experts == 512 && air.top_k == 8, "air sizes");
    check(air.num_kda_slots() == 35 && air.num_mla_slots() == 8, "air KDA/MLA slot counts");
    check(air.routed_swiglu_limit(34) == 0.0f && air.shared_swiglu_limit(34) == 5.0f,
          "air L=34 asymmetric swiglu limits");
    check(air.routed_swiglu_limit(35) == 4.0f && air.shared_swiglu_limit(40) == 7.0f,
          "air L=35/40 swiglu limits");

    auto flash = BailingV3Config::ling32_flash();
    flash.validate();
    check(flash.q_lora_rank.has_value() && *flash.q_lora_rank == 1536, "flash q_lora_rank=1536");
    check(flash.layer_group_size == 8 && flash.first_k_dense_replace == 4, "flash topology");
    check(flash.num_hidden_layers == 72 && flash.num_kda_slots() == 63 &&
              flash.num_mla_slots() == 10,
          "flash KDA/MLA slot counts");
    check(flash.routed_swiglu_limit(63) == 0.0f && flash.routed_swiglu_limit(64) == 10.0f &&
              flash.shared_swiglu_limit(71) == 10.0f,
          "flash L=64..71 swiglu limits");
    std::cout << "PASS test_production_configs\n";
}

void test_fp8_tail_blocks_and_expert_banks() {
    std::mt19937 rng(101);
    // Test kv_a_proj_with_mqa [576, 256] (64-row tail block 4) and MTP g_proj [64, 512], [32, 256].
    struct Case {
        int m_out;
        int k_in;
    };
    const std::vector<Case> cases = {{576, 256}, {64, 512}, {32, 256}, {130, 192}};
    for (const auto& tc : cases) {
        Array wf = rand_f32({tc.m_out, tc.k_in}, rng, 0.5f);
        auto [w_u8, s_inv] = quantize_fp8_block_128(wf);
        LinearWeight lw = LinearWeight::make_fp8_block(w_u8, s_inv);
        Array w_ref = dequantize_fp8_block_128_metal(w_u8, s_inv);

        Array x4 = rand_bf16({4, tc.k_in}, rng, 0.5f);
        Array y4 = linear_project(x4, lw, true, mx::bfloat16);
        Array ref4 = mx::astype(
            mx::matmul(mx::astype(x4, mx::float32), mx::transpose(w_ref)), mx::bfloat16);
        check(max_abs_diff(y4, ref4) < 0.05f, "FP8 tail-block linear vs reference mismatch");

        // Verify W=4 matches W=1 at 0 ULP for every row.
        for (int lane = 0; lane < 4; ++lane) {
            Array x1 = mx::slice(x4, {lane, 0}, {lane + 1, tc.k_in});
            Array y1 = linear_project(x1, lw, true, mx::bfloat16);
            Array y4_row = mx::slice(y4, {lane, 0}, {lane + 1, tc.m_out});
            check(bits_equal(y1, y4_row), "FP8 tail-block W=4 vs W=1 must be 0 ULP");
        }
    }

    // Verify 3D expert bank in FP8 and affine Q2, Q3, Q4, Q8.
    Array w3d = rand_f32({8, 128, 256}, rng, 0.25f);
    Array x = rand_bf16({2, 256}, rng, 0.5f);
    Array ids = Array({0u, 3u, 5u, 7u, 1u, 2u, 4u, 6u}, {2, 4}, mx::uint32);

    auto [ew_u8, es_inv] = quantize_fp8_block_128_3d(w3d);
    ExpertBank3D fp8_bank = ExpertBank3D::make_fp8_block(ew_u8, es_inv);
    Array fp8_out = expert_bank_project(x, fp8_bank, ids);
    mx::eval(fp8_out);
    check(fp8_out.shape() == mx::Shape{2, 4, 128}, "FP8 3D expert bank output shape");

    for (int bits : {2, 3, 4, 8}) {
        ExpertBank3D aff_bank = quantize_expert_bank_affine(w3d, bits, 64);
        Array aff_out = expert_bank_project(x, aff_bank, ids);
        mx::eval(aff_out);
        check(aff_out.shape() == mx::Shape{2, 4, 128}, "Affine 3D expert bank output shape");
        check(mx::all(mx::isfinite(mx::astype(aff_out, mx::float32))).item<bool>(),
              "Affine 3D expert bank must be finite");
    }
    std::cout << "PASS test_fp8_tail_blocks_and_expert_banks\n";
}

void test_asymmetric_clip_swiglu() {
    Array g = Array({20.0f, -20.0f, 3.0f, 12.0f}, {1, 4}, mx::float32);
    Array u = Array({15.0f, -15.0f, 2.0f, -12.0f}, {1, 4}, mx::float32);

    Array unclamped = clip_swiglu(g, u, 0.0f, mx::float32);
    Array clamped = clip_swiglu(g, u, 5.0f, mx::float32);
    mx::eval({unclamped, clamped});

    const float* uc = unclamped.data<float>();
    const float* cl = clamped.data<float>();
    // g=20 -> silu(20)~=20, u=15 -> unclamped ~= 300, clamped = min(20, 5) * clamp(15, -5, 5) = 25.
    check(uc[0] > 290.0f, "unclamped ClipSwiGLU must not clip");
    check(std::fabs(cl[0] - 25.0f) < 1e-4f, "clamped ClipSwiGLU upper bound mismatch");
    // g=12 -> min(silu(12), 5) = 5, u=-12 -> clamp(-12, -5, 5) = -5 -> -25.
    check(std::fabs(cl[3] - (-25.0f)) < 1e-4f, "clamped ClipSwiGLU negative up clamp mismatch");
    // Negative silu(g) is NOT lower-clamped (asymmetric min(silu(g), L)).
    const float expected_g_neg = (-20.0f / (1.0f + std::exp(20.0f))) * (-5.0f);
    check(std::fabs(cl[1] - expected_g_neg) < 1e-5f, "asymmetric ClipSwiGLU negative gate");

    // Verify independent routed vs shared limits on air L=34 (routed=0, shared=5).
    auto cfg = BailingV3Config::mini_air();
    cfg.routed_swiglu_limits[1] = 0.0f;
    cfg.shared_swiglu_limits[1] = 5.0f;
    std::mt19937 rng(202);
    auto moe = build_synth_moe(cfg, rng, false);
    Array x = rand_bf16({2, cfg.hidden_size}, rng, 4.0f);
    Array out_asym = moe_layer_forward(x, moe, cfg, 1, true);
    cfg.shared_swiglu_limits[1] = 0.0f;
    Array out_unclamped = moe_layer_forward(x, moe, cfg, 1, true);
    check(max_abs_diff(out_asym, out_unclamped) > 1e-4f,
          "shared expert must read independent shared_swiglu_limit");
    std::cout << "PASS test_asymmetric_clip_swiglu\n";
}

void test_alf_lb_unbiased_router() {
    BailingV3Config cfg = BailingV3Config::ling32_air();
    cfg.hidden_size = 16;
    std::mt19937 rng(303);

    Array gate_w = rand_bf16({512, 16}, rng, 0.2f);
    LinearWeight gate = LinearWeight::make_dense(gate_w);
    // Construct large expert_bias on groups 1, 3, 5, 7 to steer selection while
    // verifying aggregation weights use UNBIASED sigmoid(logits).
    std::vector<float> bias_v(512, -10.0f);
    for (int g : {1, 3, 5, 7}) {
        for (int i = 0; i < 64; ++i) {
            bias_v[static_cast<size_t>(g * 64 + i)] = 10.0f + 0.01f * static_cast<float>(i);
        }
    }
    Array bias(bias_v.data(), {512}, mx::float32);
    Array x = rand_bf16({2, 16}, rng, 0.5f);

    RouterOutput out = alf_lb_route(x, gate, bias, cfg, true);
    mx::eval({out.expert_ids, out.weights, out.raw_p});

    const uint32_t* ids = out.expert_ids.data<uint32_t>();
    const float* wts = out.weights.data<float>();
    const float* raw_p = out.raw_p.data<float>();

    for (int m = 0; m < 2; ++m) {
        float p_sum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            const uint32_t eid = ids[m * 8 + k];
            const int grp = static_cast<int>(eid) / 64;
            check(grp == 1 || grp == 3 || grp == 5 || grp == 7,
                  "ALF-LB selected expert outside top-4 groups");
            p_sum += raw_p[m * 512 + eid];
        }
        float w_sum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            const uint32_t eid = ids[m * 8 + k];
            const float expected_w = raw_p[m * 512 + eid] * 2.5f / (p_sum + 1e-20f);
            check(std::fabs(wts[m * 8 + k] - expected_w) < 1e-5f,
                  "ALF-LB weight must use unbiased sigmoid p, not p + expert_bias");
            w_sum += wts[m * 8 + k];
        }
        check(std::fabs(w_sum - 2.5f) < 1e-4f, "ALF-LB weight sum must equal 2.5");
    }
    std::cout << "PASS test_alf_lb_unbiased_router\n";
}

void test_alf_lb_fused_parity() {
    auto cfg = BailingV3Config::ling32_air();
    std::mt19937 rng(304);
    const auto compare = [&](const Array& logits, const Array& bias) {
        auto fused = alf_lb_route_metal(logits, bias, cfg.routed_scaling_factor);
        auto ref = alf_lb_route_ref(logits, bias, cfg);
        check(bits_equal(fused.raw_p, ref.raw_p), "ALF-LB sigmoid 0 ULP");
        check(bits_equal(fused.expert_ids, ref.expert_ids), "ALF-LB expert order parity");
        check(bits_equal(fused.weights, ref.weights), "ALF-LB normalized weights 0 ULP");
        return fused.expert_ids;
    };
    (void)compare(rand_f32({1024, 512}, rng, 18.0f), rand_f32({512}, rng, 0.5f));

    auto zero_logits = mx::zeros({2, 512}, mx::float32);
    std::vector<float> bias(512, 0.0f);
    // Equal group scores force group 0 through group 3 to win. The best expert
    // in each group ties, with two equal second-place experts from each group.
    for (int g = 0; g < 8; ++g) {
        bias[g * 64 + 62] = 1.0f;
        bias[g * 64 + 63] = 1.0f;
        bias[g * 64 + 61] = 2.0f;
    }
    auto ids = compare(zero_logits, Array(bias.data(), {512}, mx::float32));
    const uint32_t expected[] = {61, 125, 189, 253, 62, 63, 126, 127};
    mx::eval(ids);
    check(std::equal(std::begin(expected), std::end(expected), ids.data<uint32_t>()),
          "ALF-LB descending score and lower-index tie break");
    auto poisoned = alf_lb_route_metal(
        mx::full({1, 512}, std::numeric_limits<float>::quiet_NaN(), mx::float32),
        mx::zeros({512}, mx::float32), cfg.routed_scaling_factor);
    check(bits_equal(poisoned.expert_ids, mx::reshape(mx::arange(8, mx::uint32), {1, 8})),
          "non-finite router rows still write valid expert IDs");
    std::cout << "PASS test_alf_lb_fused_parity (0 ULP)\n";
}

void test_mtp_logit_readout() {
    constexpr int vocab = 157184;
    std::vector<float> values(2 * vocab, -17.0f);
    values[13] = 42.0f;
    values[vocab - 1] = 42.0f;
    values[2 * vocab - 1] = -0.0f;
    Array logits(values.data(), {2, vocab}, mx::float32);
    auto summary = mtp_logit_readout(logits);
    mx::eval(summary);
    const uint32_t expected[] = {13, 1, vocab - 1, 1};
    check(summary.nbytes() == 16 && std::equal(std::begin(expected), std::end(expected),
                                               summary.data<uint32_t>()),
          "NextN 16-byte argmax and finite flags");
    check(bits_equal(mx::reshape(mx::slice(summary, {0, 0}, {2, 1}), {2}),
                     mx::argmax(logits, -1)), "NextN matches MLX argmax");

    values[511] = std::numeric_limits<float>::quiet_NaN();
    values[vocab + 3] = std::numeric_limits<float>::infinity();
    values[vocab + 4] = -std::numeric_limits<float>::infinity();
    auto bad = mtp_logit_readout(Array(values.data(), {2, vocab}, mx::float32));
    mx::eval(bad);
    check(bad.data<uint32_t>()[1] == 0 && bad.data<uint32_t>()[3] == 0,
          "NextN detects NaN and infinities");
    std::cout << "PASS test_mtp_logit_readout (0 ULP)\n";
}

void test_q3_draft_head() {
    std::mt19937 rng(305);
    auto dense = LinearWeight::make_dense(rand_bf16({2101, 2560}, rng));
    auto q3 = make_q3_draft_head(dense);
    auto ref = mx::quantize(dense.weight, 64, 3, "affine");
    check(bits_equal(q3.weight, ref[0]) && bits_equal(q3.scales, ref[1]) &&
          bits_equal(q3.biases, ref[2]), "tiled Q3-g64 draft head 0 ULP vs MLX quantize");
    auto x = rand_bf16({1, 2560}, rng);
    auto proposal = linear_project(x, q3, true, mx::float32);
    auto summary = mtp_logit_readout(proposal);
    mx::eval(summary);
    check(summary.data<uint32_t>()[1] == 1 &&
          summary.data<uint32_t>()[0] == mx::argmax(proposal, -1).item<uint32_t>(),
          "full-vocabulary Q3 draft agrees with stock argmax");
    std::cout << "PASS test_q3_draft_head (0 ULP)\n";
}

void test_kda_c16_wy_and_rs_replay() {
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    auto cfg = BailingV3Config::mini_air();
    std::mt19937 rng(404);
    auto kda = build_synth_kda(cfg, rng);

    // 1. Worst-case Safe-Gate (-5.0 per step) over T=40 tokens: C=16 WY vs scalar reference.
    // Worst cumulative log decay in C=16 is -80.0 > ln(FLT_MIN) = -87.34 (zero underflow).
    const int seq = 40;
    Array q = kda_l2_norm(rand_f32({seq, cfg.num_heads, cfg.head_dim}, rng, 1.0f),
                          1.0f / std::sqrt(static_cast<float>(cfg.head_dim)), cfg.rms_norm_eps);
    Array k = kda_l2_norm(rand_f32({seq, cfg.num_heads, cfg.head_dim}, rng, 1.0f),
                          1.0f, cfg.rms_norm_eps);
    Array v = rand_f32({seq, cfg.num_heads, cfg.head_dim}, rng, 0.5f);
    Array f_extreme = mx::full({seq, cfg.kda_proj_dim()}, 50.0f, mx::float32);
    Array g_log = kda_safe_gate_log_decay(
        f_extreme, kda.a_log, kda.dt_bias, cfg.num_heads, cfg.head_dim, cfg.kda_lower_bound);
    Array beta = mx::sigmoid(rand_f32({seq, cfg.num_heads}, rng, 1.0f));
    Array s0 = rand_f32({cfg.num_heads, cfg.head_dim, cfg.head_dim}, rng, 0.1f);

    auto [o_ref, s_ref] = kda_recurrence_scalar(q, k, v, g_log, beta, s0);
    auto [o_wy, s_wy] = kda_recurrence_chunk_wy(q, k, v, g_log, beta, s0, 16);
    check(mx::all(mx::isfinite(o_wy)).item<bool>() && mx::all(mx::isfinite(s_wy)).item<bool>(),
          "KDA C=16 WY must remain finite under worst-case -5.0 gate");
    check(max_abs_diff(o_ref, o_wy) < 1e-5f, "KDA C=16 WY output must match scalar reference");
    check(max_abs_diff(s_ref, s_wy) < 1e-5f, "KDA C=16 WY state must match scalar reference");

    // 2. Verify rs_replay zero-snapshot rollback at EVERY acceptance point kept = 0..5.
    Array x_ver = rand_bf16({5, cfg.hidden_size}, rng, 0.5f);
    KdaLayerState base_state(cfg.num_heads, cfg.head_dim, cfg.conv_history_len());
    Array warm = rand_bf16({3, cfg.hidden_size}, rng, 0.5f);
    (void)kda_layer_forward(warm, kda, base_state, cfg, true, true);
    mx::eval({base_state.conv_q, base_state.conv_k, base_state.conv_v, base_state.recurrent});

    auto [ver_out, rec] = kda_layer_verify_forward(x_ver, kda, base_state, cfg);
    mx::eval(ver_out);

    for (int kept = 0; kept <= 5; ++kept) {
        KdaLayerState replay_state = base_state;
        kda_commit_replay(replay_state, kda, cfg, rec, kept);

        KdaLayerState seq_state = base_state;
        for (int t = 0; t < kept; ++t) {
            Array xt = mx::slice(x_ver, {t, 0}, {t + 1, cfg.hidden_size});
            Array ot = kda_layer_forward(xt, kda, seq_state, cfg, true, true);
            Array vt = mx::slice(ver_out, {t, 0}, {t + 1, cfg.hidden_size});
            check(bits_equal(ot, vt), "KDA verify output must match sequential decode at 0 ULP");
        }
        check(bits_equal(replay_state.conv_q, seq_state.conv_q), "rs_replay conv_q 0-ULP");
        check(bits_equal(replay_state.conv_k, seq_state.conv_k), "rs_replay conv_k 0-ULP");
        check(bits_equal(replay_state.conv_v, seq_state.conv_v), "rs_replay conv_v 0-ULP");
        check(bits_equal(replay_state.recurrent, seq_state.recurrent), "rs_replay recurrent 0-ULP");
    }
    std::cout << "PASS test_kda_c16_wy_and_rs_replay\n";
}

void test_mla_yarn_and_absorbed_prefill() {
    auto prod = BailingV3Config::ling32_flash();
    const float expected_scale = 1.0f / std::sqrt(192.0f);
    check(std::fabs(mla_softmax_scale(prod) - expected_scale) < 1e-7f,
          "YaRN mscale_all_dim=0 must keep softmax scale 1/sqrt(192)");
    auto [inv_f, cos_scale] = yarn_inv_freq_and_scale(prod);
    (void)inv_f;
    const float expected_cos_scale = 1.0f + 0.1f * std::log(4.0f);
    check(std::fabs(cos_scale - expected_cos_scale) < 1e-6f,
          "YaRN mscale_all_dim=0 must scale cos/sin by 1 + 0.1*ln(4)");

    // Test S = 2056 > 2048: auto_select must force absorbed latent prefill, and
    // absorbed output must match expanded reference tightly.
    auto cfg = BailingV3Config::mini_flash();
    cfg.num_heads = 2;
    cfg.kv_lora_rank = 64;
    cfg.qk_nope_dim = 16;
    cfg.qk_rope_dim = 8;
    cfg.v_head_dim = 16;
    cfg.hidden_size = 64;
    cfg.q_lora_rank = 32;

    std::mt19937 rng(505);
    auto mla = build_synth_mla(cfg, rng, false);

    const int s_long = 2056;
    Array x_long = rand_bf16({s_long, cfg.hidden_size}, rng, 0.2f);
    PagedLatentKvPool pool_auto(cfg.kv_lora_rank, cfg.qk_rope_dim, cfg.kv_page_rows,
                                cfg.max_position_embeddings, LatentKvMode::bf16);
    bool used_absorbed = false;
    Array out_auto = mla_layer_forward(x_long, mla, pool_auto, 0, cfg, false,
                                       MlaExecPath::auto_select, &used_absorbed);
    check(used_absorbed, "S > 2048 must force absorbed latent MLA prefill");
    check(pool_auto.capacity_rows() == 4096 && pool_auto.page_count() == 1,
          "S=2056 must allocate exactly 1 page of 4096 rows");

    // Compare absorbed vs expanded on S = 2056 (last 16 rows check to keep test fast).
    PagedLatentKvPool pool_exp(cfg.kv_lora_rank, cfg.qk_rope_dim, cfg.kv_page_rows,
                               cfg.max_position_embeddings, LatentKvMode::bf16);
    Array out_exp = mla_layer_forward(x_long, mla, pool_exp, 0, cfg, false,
                                      MlaExecPath::force_expanded);
    check(max_abs_diff(out_auto, out_exp) < 0.05f,
          "Absorbed vs expanded MLA at S > 2048 must agree closely");
    check(mla.cached_w_uk.has_value() && mla.cached_w_uv.has_value(),
          "MlaLayerWeights must lazily cache decomposed W_uk and W_uv");
    std::cout << "PASS test_mla_yarn_and_absorbed_prefill\n";
}

void test_mla_multipage_streaming_online_softmax() {
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    auto cfg = BailingV3Config::mini_flash();
    cfg.num_heads = 4;
    cfg.kv_lora_rank = 64;
    cfg.qk_nope_dim = 16;
    cfg.qk_rope_dim = 8;
    cfg.v_head_dim = 16;
    cfg.hidden_size = 64;
    cfg.q_lora_rank = 32;
    cfg.kv_page_rows = 32;

    std::mt19937 rng(555);
    auto mla = build_synth_mla(cfg, rng, false);
    auto [w_uk, w_uv] = mla_decompose_kv_b(mla, cfg);
    const float scale = mla_softmax_scale(cfg);

    // 100 tokens across 4 pages (32 + 32 + 32 + 4) in both BF16 and Q8_0 modes.
    const int total_k = 100;
    Array c_all = rand_bf16({total_k, cfg.kv_lora_rank}, rng, 0.4f);
    Array k_all = rand_bf16({total_k, cfg.qk_rope_dim}, rng, 0.4f);
    Array q_nope = rand_bf16({4, cfg.num_heads, cfg.qk_nope_dim}, rng, 0.4f);
    Array q_pe = rand_bf16({4, cfg.num_heads, cfg.qk_rope_dim}, rng, 0.4f);
    Array g_gate = mx::sigmoid(rand_f32({4, cfg.num_heads}, rng, 0.5f));

    for (LatentKvMode mode : {LatentKvMode::bf16, LatentKvMode::q8_0}) {
        PagedLatentKvPool pool(cfg.kv_lora_rank, cfg.qk_rope_dim, 32, 1024, mode);
        pool.append(c_all, k_all);
        check(pool.page_count() == 4 && pool.length() == total_k,
              "multipage pool must span 4 pages of 32 rows");

        // Compare streaming paged absorbed attention against full contiguous reference
        // read from the same pool (isolating online softmax vs full-table softmax).
        Array streamed = mla_attention_absorbed(
            q_nope, q_pe, pool, g_gate, w_uk, w_uv, total_k - 4, scale);
        auto [c_full, k_full] = pool.read_latent(total_k);
        Array ref_exp = mla_attention_expanded(
            q_nope, q_pe, c_full, k_full, g_gate, w_uk, w_uv, total_k - 4, scale);

        // Also compare FP32 absorbed single-shot reference against streamed (strict < 1e-5).
        Array qn_h = mx::transpose(mx::astype(q_nope, mx::float32), {1, 0, 2});
        Array qp_h = mx::transpose(mx::astype(q_pe, mx::float32), {1, 0, 2});
        Array q_abs = mx::matmul(qn_h, w_uk);
        Array cf = mx::astype(c_full, mx::float32);
        Array kf = mx::astype(k_full, mx::float32);
        Array scores = (mx::matmul(q_abs, mx::transpose(cf)) +
                        mx::matmul(qp_h, mx::transpose(kf))) * Array(scale);
        Array q_pos = mx::arange(total_k - 4, total_k, mx::int32);
        Array k_pos = mx::arange(total_k, mx::int32);
        Array mask = mx::greater(mx::expand_dims(k_pos, 0), mx::expand_dims(q_pos, 1));
        scores = mx::where(mx::expand_dims(mask, 0),
                           Array(-std::numeric_limits<float>::infinity()), scores);
        Array probs = mx::softmax(scores, -1, true);
        Array o_lat = mx::matmul(probs, cf) *
                      mx::expand_dims(mx::transpose(g_gate, {1, 0}), -1);
        Array ref_abs = mx::astype(
            mx::reshape(mx::transpose(mx::matmul(o_lat, mx::transpose(w_uv, {0, 2, 1})), {1, 0, 2}),
                        {4, cfg.num_heads * cfg.v_head_dim}),
            mx::bfloat16);

        check(max_abs_diff(streamed, ref_abs) < 1e-5f,
              "streaming paged online softmax must match contiguous absorbed within 1e-5");
        check(max_abs_diff(streamed, ref_exp) < 0.02f,
              "streaming paged absorbed must match expanded reference");
    }

    // Verify 0-ULP bit-exact parity between multi-row MTP verify (seq_q = 2..4) and
    // sequential single-row decode across SIMD/page boundaries (31, 63, 64, 127, 128).
    for (int start_pos : {31, 63, 64, 127, 128}) {
        constexpr int seq_q = 3;
        PagedLatentKvPool pool_ver(cfg.kv_lora_rank, cfg.qk_rope_dim, 32, 1024, LatentKvMode::bf16);
        PagedLatentKvPool pool_seq(cfg.kv_lora_rank, cfg.qk_rope_dim, 32, 1024, LatentKvMode::bf16);
        Array c_hist = rand_bf16({start_pos, cfg.kv_lora_rank}, rng, 0.3f);
        Array k_hist = rand_bf16({start_pos, cfg.qk_rope_dim}, rng, 0.3f);
        pool_ver.append(c_hist, k_hist);
        pool_seq.append(c_hist, k_hist);

        Array x_ver = rand_bf16({seq_q, cfg.hidden_size}, rng, 0.3f);
        Array out_ver = mla_layer_forward(x_ver, mla, pool_ver, start_pos, cfg, true,
                                          MlaExecPath::force_absorbed);
        std::vector<Array> seq_rows;
        for (int q = 0; q < seq_q; ++q) {
            Array xq = mx::slice(x_ver, {q, 0}, {q + 1, cfg.hidden_size});
            seq_rows.push_back(mla_layer_forward(xq, mla, pool_seq, start_pos + q, cfg, true,
                                                 MlaExecPath::force_absorbed));
        }
        Array out_seq = mx::concatenate(seq_rows, 0);
        check(bits_equal(out_ver, out_seq),
              "MLA absorbed verify rows must match sequential single-row decode at 0 ULP");
    }
    std::cout << "PASS test_mla_multipage_streaming_online_softmax\n";
}

void test_paged_latent_kv_pools() {
    std::mt19937 rng(606);
    // Verify 4096-row demand paging for both BF16 and Q8_0 three-plane pools.
    for (LatentKvMode mode : {LatentKvMode::bf16, LatentKvMode::q8_0}) {
        PagedLatentKvPool pool(512, 64, 4096, 1048576, mode);
        check(pool.page_count() == 0 && pool.capacity_rows() == 0, "pool must start empty");

        Array c1 = rand_bf16({100, 512}, rng, 0.5f);
        Array k1 = rand_bf16({100, 64}, rng, 0.5f);
        pool.append(c1, k1);
        check(pool.length() == 100 && pool.page_count() == 1 && pool.capacity_rows() == 4096,
              "first append must allocate exactly 1 page of 4096 rows");

        Array c2 = rand_bf16({4000, 512}, rng, 0.5f);
        Array k2 = rand_bf16({4000, 64}, rng, 0.5f);
        pool.append(c2, k2);
        check(pool.length() == 4100 && pool.page_count() == 2 && pool.capacity_rows() == 8192,
              "crossing 4096 must allocate page 2 (8192 rows, never 1M)");

        const size_t expected_b_per_row = (mode == LatentKvMode::bf16) ? (576u * 2u) : 672u;
        check(pool.allocated_bytes() == 8192u * expected_b_per_row,
              "allocated bytes must match exact BF16/Q8_0 three-plane layout");

        auto [rc, rk] = pool.read_latent(100);
        check(bits_equal(rk, k1), "k_pe must be lossless 0-ULP in both BF16 and Q8_0 modes");
        if (mode == LatentKvMode::bf16) {
            check(bits_equal(rc, c1), "BF16 c_kv must be lossless 0-ULP");
        } else {
            check(max_abs_diff(rc, c1) < 0.02f, "Q8_0 c_kv block-32 roundtrip error too large");
        }

        pool.truncate(100);
        check(pool.length() == 100, "O(1) truncate length mismatch");
    }
    std::cout << "PASS test_paged_latent_kv_pools\n";
}

void test_mtp_shifted_embeddings_and_verify_rollback() {
    auto cfg = BailingV3Config::mini_air();
    cfg.layer_group_size = 2;
    auto model = build_synth_model(cfg, 707, false);
    model.draft_lm_head = make_q3_draft_head(std::get<LinearWeight>(model.lm_head));
    std::mt19937 rng(708);
    const int mtp_layer = cfg.num_hidden_layers;

    BailingSession single(cfg);
    single.mtp_enabled = true;
    const int32_t first = 1;
    (void)forward_prefill(model, single, {&first, 1});
    check(single.mla_kv(mtp_layer).length() == 0, "one-token prompt has no NextN pairs");
    Array emb_a = mtp_embed_fuse(model.embedding_table(), 5, single.last_hidden(), *model.mtp, cfg);
    Array emb_b = mtp_embed_fuse(model.embedding_table(), 42, single.last_hidden(), *model.mtp, cfg);
    check(!bits_equal(emb_a, emb_b), "first NextN pair must use the real next-token embedding");
    const int32_t next = 5;
    BailingSession expected_kv(cfg);
    forward_mtp_cache_prefix_kv_only(model, expected_kv, single.last_hidden(), {&next, 1}, 0);
    (void)forward_mtp_draft(model, single, single.last_hidden(), next, single.position() - 1);
    check(single.mla_kv(mtp_layer).length() == 1, "first draft must write slot zero");
    auto [first_c, first_k] = single.mla_kv(mtp_layer).read_latent(1);
    auto [expected_c, expected_k] = expected_kv.mla_kv(mtp_layer).read_latent(1);
    check(bits_equal(first_c, expected_c) && bits_equal(first_k, expected_k), "first draft KV differs from the real embedding pair");

    BailingSession sess_ver(cfg, LatentKvMode::bf16);
    BailingSession sess_ref(cfg, LatentKvMode::bf16);
    sess_ver.mtp_enabled = true;
    const std::vector<int32_t> prompt = {1, 7, 19, 33, 51};
    Array p_ver = forward_prefill(model, sess_ver, prompt, vf::precision::exact);
    Array p_ref = forward_prefill(model, sess_ref, prompt, vf::precision::exact);
    check(bits_equal(p_ver, p_ref), "prefill parity");
    check(sess_ver.mla_kv(mtp_layer).length() == sess_ver.position() - 1, "shifted prefill length");

    const int32_t t0 = static_cast<int32_t>(mx::argmax(p_ver, -1).item<uint32_t>());
    auto draft = forward_mtp_draft(model, sess_ver, sess_ver.last_hidden(), t0,
                                   sess_ver.position() - 1, vf::precision::exact);
    // Construct a 4-token verify window with an intentionally wrong tail token to
    // exercise partial/zero-accept rollback.
    const std::vector<int32_t> verify_toks = {t0, draft.draft_token, (draft.draft_token + 1) % 256,
                                              (draft.draft_token + 2) % 256};
    check(sess_ver.mla_kv(mtp_layer).length() == sess_ver.position(), "draft KV length");
    auto vres = forward_mtp_verify(model, sess_ver, verify_toks, vf::precision::exact);
    check(sess_ver.mla_kv(mtp_layer).length() == sess_ver.position() - 1, "verify commit KV length");

    // Run sequential single-token decode on sess_ref for the exact kept prefix.
    for (int i = 0; i < vres.kept_inputs; ++i) {
        std::vector<BailingSession*> one = {&sess_ref};
        std::vector<int32_t> tok = {verify_toks[static_cast<size_t>(i)]};
        Array l_ref = forward_decode_batch(model, one, tok, vf::precision::exact);
        const int32_t arg_ref = static_cast<int32_t>(mx::argmax(l_ref, -1).item<uint32_t>());
        check(arg_ref == vres.argmax[static_cast<size_t>(i)],
              "MTP verify argmax must match sequential decode");
    }

    check(sess_ver.position() == sess_ref.position(), "post-rollback position mismatch");
    // Next decode step after rollback must match at 0 ULP!
    const int32_t next_tok = vres.emitted.back();
    std::vector<BailingSession*> sv = {&sess_ver};
    std::vector<BailingSession*> sr = {&sess_ref};
    std::vector<int32_t> nt = {next_tok};
    Array post_ver = forward_decode_batch(model, sv, nt, vf::precision::exact);
    Array post_ref = forward_decode_batch(model, sr, nt, vf::precision::exact);
    check(bits_equal(post_ver, post_ref), "post-MTP-rollback next logits must be 0-ULP");

    // 3. KV-only prefix catch-up must populate mtp_kv at 0-ULP parity vs full MTP steps.
    BailingSession sess_kv_only(cfg, LatentKvMode::bf16);
    BailingSession sess_full_mtp(cfg, LatentKvMode::bf16);
    const std::vector<int32_t> prefix_toks = {4, 12, 23, 37, 55};
    Array h_prefix = rand_bf16({5, cfg.hidden_size}, rng, 0.4f);

    forward_mtp_cache_prefix_kv_only(model, sess_kv_only, h_prefix, prefix_toks, 0,
                                     vf::precision::exact);
    for (int pos = 0; pos < 5; ++pos) {
        Array h_row = mx::slice(h_prefix, {pos, 0}, {pos + 1, cfg.hidden_size});
        (void)forward_mtp_draft(model, sess_full_mtp, h_row, prefix_toks[static_cast<size_t>(pos)],
                                pos, vf::precision::exact);
    }

    auto& kv_fast = sess_kv_only.mla_kv(mtp_layer);
    auto& kv_full = sess_full_mtp.mla_kv(mtp_layer);
    check(kv_fast.length() == 5 && kv_full.length() == 5, "MTP prefix KV length mismatch");
    auto [c_fast, k_fast] = kv_fast.read_latent(5);
    auto [c_full, k_full] = kv_full.read_latent(5);
    check(bits_equal(c_fast, c_full), "MTP KV-only prefix c_kv must be 0-ULP vs full MTP");
    check(bits_equal(k_fast, k_full), "MTP KV-only prefix k_pe must be 0-ULP vs full MTP");
    std::cout << "PASS test_mtp_shifted_embeddings_and_verify_rollback\n";
}

// Copy rows widen single-lane NextN verification to 4, 6 or 8 rows. Each width and each
// rejection point must leave the session exactly as sequential decode of the kept inputs does.
void test_mtp_verify_wide_rows_match_sequential_decode() {
    auto cfg = BailingV3Config::mini_air();
    auto model = build_synth_model(cfg, 1201, false);
    const int mtp_layer = cfg.num_hidden_layers;
    const std::vector<int32_t> prompt = {3, 17, 29, 41, 53, 67, 79, 91};
    const auto argmax_of = [](const Array& logits) {
        return static_cast<int32_t>(mx::argmax(logits, -1).item<uint32_t>());
    };
    const auto decode = [&](BailingSession& s, int32_t token) {
        std::vector<BailingSession*> one{&s};
        return forward_decode_batch(model, one, {&token, 1}, vf::precision::exact);
    };
    std::vector<int32_t> oracle;
    {
        BailingSession s(cfg);
        oracle.push_back(argmax_of(forward_prefill(model, s, prompt, vf::precision::exact)));
        while (oracle.size() < 10) oracle.push_back(argmax_of(decode(s, oracle.back())));
    }
    const auto same_state = [&](BailingSession& a, BailingSession& b, const std::string& label) {
        check(a.position() == b.position(), label + ": position");
        check(bits_equal(a.last_hidden(), b.last_hidden()), label + ": last hidden");
        for (int l = 0; l <= mtp_layer; ++l) {
            if (cfg.is_mla_layer(l)) {
                auto& ka = a.mla_kv(l);
                auto& kb = b.mla_kv(l);
                check(ka.length() == kb.length(), label + ": MLA KV length at layer " + std::to_string(l));
                auto [ca, pa] = ka.read_latent(ka.length());
                auto [cb, pb] = kb.read_latent(kb.length());
                check(bits_equal(ca, cb) && bits_equal(pa, pb), label + ": MLA KV at layer " + std::to_string(l));
            } else {
                const auto& sa = a.kda_state(l);
                const auto& sb = b.kda_state(l);
                check(bits_equal(sa.recurrent, sb.recurrent) && bits_equal(sa.conv_q, sb.conv_q) &&
                          bits_equal(sa.conv_k, sb.conv_k) && bits_equal(sa.conv_v, sb.conv_v),
                      label + ": KDA state at layer " + std::to_string(l));
            }
        }
    };

    struct Case {
        int rows;
        int wrong;  // First wrong row, or rows when every row is right.
        bool stop;  // Mark the last right row's prediction as a stop token instead.
    };
    std::vector<Case> cases;
    for (int rows : {2, 4, 6, 8}) {
        for (int wrong = 1; wrong <= rows; ++wrong) cases.push_back({rows, wrong, false});
        cases.push_back({rows, rows, true});
    }
    for (const auto& c : cases) {
        const std::string label = "rows " + std::to_string(c.rows) + " wrong " + std::to_string(c.wrong) +
                                  (c.stop ? " stop" : "");
        BailingSession ver(cfg), ref(cfg);
        ver.mtp_enabled = true;
        ref.mtp_enabled = true;
        (void)forward_prefill(model, ver, prompt, vf::precision::exact);
        (void)forward_prefill(model, ref, prompt, vf::precision::exact);
        (void)forward_mtp_draft(model, ver, ver.last_hidden(), oracle[0], ver.position() - 1);
        std::vector<int32_t> tokens(oracle.begin(), oracle.begin() + c.rows);
        if (c.wrong < c.rows) tokens[static_cast<size_t>(c.wrong)] = (tokens[static_cast<size_t>(c.wrong)] + 1) % cfg.vocab_size;
        std::vector<uint32_t> stops;
        int kept = c.wrong;
        if (c.stop) {
            const int32_t stop = oracle[static_cast<size_t>(c.rows / 2)];
            stops.push_back(static_cast<uint32_t>(stop));
            kept = static_cast<int>(std::find(oracle.begin() + 1, oracle.end(), stop) - oracle.begin());
        }
        const auto res = forward_mtp_verify(model, ver, tokens, vf::precision::exact, stops);
        check(res.kept_inputs == kept && res.accepted_drafts == kept - 1, label + ": kept rows");
        for (int i = 0; i < kept; ++i) {
            const int32_t next = argmax_of(decode(ref, tokens[static_cast<size_t>(i)]));
            check(next == res.emitted[static_cast<size_t>(i)], label + ": emitted token");
        }
        same_state(ver, ref, label);
        const int32_t follow = res.emitted.back();
        check(bits_equal(decode(ver, follow), decode(ref, follow)), label + ": next logits");
        same_state(ver, ref, label + " after decode");
    }

    // A non-finite eight-row step keeps the trunk and the drafted NextN row.
    auto bad_model = build_synth_model(cfg, 1201, false);
    bad_model.final_norm = mx::full(bad_model.final_norm.shape(), std::numeric_limits<float>::quiet_NaN(),
                                    bad_model.final_norm.dtype());
    BailingSession s(cfg);
    s.mtp_enabled = true;
    (void)forward_prefill(model, s, prompt, vf::precision::exact);
    (void)forward_mtp_draft(model, s, s.last_hidden(), oracle[0], s.position() - 1);
    const int pos = s.position();
    const int mtp_len = s.mla_kv(mtp_layer).length();
    bool threw = false;
    try {
        (void)forward_mtp_verify(bad_model, s, {oracle.data(), 8}, vf::precision::exact);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check(threw, "non-finite eight-row verify must throw");
    check(s.position() == pos && s.mla_kv(mtp_layer).length() == mtp_len, "non-finite verify keeps positions");
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (cfg.is_mla_layer(l)) check(s.mla_kv(l).length() == pos, "non-finite verify drops tentative MLA rows");
    }

    // A failure after the readout (here the NextN prefix rows) leaves every trunk state as it was.
    std::mt19937 late_rng(1202);
    auto late_model = build_synth_model(cfg, 1201, false);
    late_model.mtp->eh_proj = make_dense_linear(cfg.hidden_size, cfg.hidden_size, late_rng);
    BailingSession late(cfg);
    late.mtp_enabled = true;
    (void)forward_prefill(model, late, prompt, vf::precision::exact);
    (void)forward_mtp_draft(model, late, late.last_hidden(), oracle[0], late.position() - 1);
    BailingSession before = late;
    const auto stats_before = std::vector<uint64_t>(late.mtp_stats, late.mtp_stats + 6);
    bool late_threw = false;
    try {
        (void)forward_mtp_verify(late_model, late, {oracle.data(), 8}, vf::precision::exact);
    } catch (const std::exception&) {
        late_threw = true;
    }
    check(late_threw, "late NextN prefix failure must throw");
    same_state(late, before, "late failure");
    check(std::equal(stats_before.begin(), stats_before.end(), late.mtp_stats), "late failure keeps stats");
    std::cout << "PASS test_mtp_verify_wide_rows_match_sequential_decode\n";
}

void test_packed_kda_prefill_and_decode() {
    auto cfg = BailingV3Config::mini_air();
    cfg.num_hidden_layers = 1;
    cfg.first_k_dense_replace = 0;
    cfg.num_nextn_layers = 0;
    auto model = build_synth_model(cfg, 803, false);
    const std::vector<std::vector<int32_t>> prompts = {
        {3, 11, 27, 9, 4, 21, 6, 7, 12, 2, 41, 35, 19, 8, 15, 1, 5},
        {5, 13, 29, 41, 59}, {2, 8}, {9, 17, 25, 33},
    };

    // Both widths reach the 16-row MLX prefill path in auto. Save all logits
    // and each lane's FP32 recurrence, convolution tails and last hidden row.
    const auto run = [&](precision::Plan plan, size_t width) {
        std::vector<BailingSession> sessions;
        sessions.reserve(width);
        std::vector<PrefillLane> lanes;
        std::vector<BailingSession*> batch;
        std::vector<int32_t> tokens;
        for (size_t i = 0; i < width; ++i) {
            auto* session = &sessions.emplace_back(cfg);
            lanes.push_back({session, prompts[i]});
            batch.push_back(session);
            tokens.push_back(static_cast<int32_t>(10 + i));
        }
        std::vector<Array> results;
        results.push_back(width == 1
            ? forward_prefill(model, sessions.front(), prompts.front(), plan, true)
            : forward_prefill_cohort(model, lanes, plan, true));
        check(results.front().shape(0) >= 16 && mx::default_device() == mx::Device::gpu,
              "exercise the wide GPU prefill path in auto");
        for (const auto& session : sessions) session.collect_state_roots(results);
        results.push_back(forward_decode_batch(model, batch, tokens, plan));
        for (const auto& session : sessions) session.collect_state_roots(results);
        for (size_t i = 0; i < width; ++i) {
            check(sessions[i].position() == static_cast<int>(prompts[i].size()) + 1,
                  "packed KDA must advance each lane by its own length and one decode row");
        }
        return results;
    };

    struct Case {
        precision::Plan plan;
        size_t width;
        std::vector<Array> reference;
    };
    Case cases[] = {
        {precision::exact, 1, {}}, {precision::exact, 4, {}},
        {precision::c_bailing_prefill, 1, {}}, {precision::c_bailing_prefill, 4, {}},
    };
    for (auto& c : cases) c.reference = run(c.plan, c.width);

    const auto bytes = model.weight_bytes();
    finish_weights(model, cfg.moe_inter_size);
    const auto& kda = *model.layers.front().kda;
    const auto& moe = *model.layers.front().moe;
    check(kda.qkvfg_proj.out_dim == 5 * cfg.kda_proj_dim() && kda.b_proj.out_dim == cfg.num_heads,
          "finish_weights must pack Q/K/V/F/G and keep beta separate");
    check(moe.shared_gate_up.out_dim == 2 * cfg.moe_inter_size, "shared gate and up must pack");
    for (const auto* part : {&kda.q_proj, &kda.k_proj, &kda.v_proj, &kda.f_proj, &kda.g_proj,
                             &moe.shared_gate, &moe.shared_up}) {
        check(part->nbytes() == 0 && part->weight.ndim() == 0, "packed source must be empty");
    }
    check(model.weight_bytes() == bytes, "packing must preserve model weight bytes");
    for (const auto& c : cases) {
        auto packed = run(c.plan, c.width);
        check(packed.size() == c.reference.size(), "packed KDA result count");
        for (size_t i = 0; i < packed.size(); ++i) {
            check(bits_equal(packed[i], c.reference[i]),
                  "packed KDA must match unpacked at 0 ULP, plan " + std::to_string(c.plan) +
                  " width " + std::to_string(c.width) + " result " + std::to_string(i));
        }
    }
    std::cout << "PASS test_packed_kda_prefill_and_decode\n";
}

void test_full_graph_w1_vs_w4_parity(const std::string& label, const BailingV3Config& cfg,
                                     uint32_t seed, bool use_affine_experts) {
    auto model = build_synth_model(cfg, seed, use_affine_experts, 4);

    const std::vector<std::vector<int32_t>> prompts = {
        {3, 11, 27},
        {5, 13, 29, 41, 59},
        {2, 8},
        {9, 17, 25, 33},
    };

    std::vector<BailingSession> s_w1;
    std::vector<BailingSession> s_w4;
    for (int w = 0; w < 4; ++w) {
        s_w1.emplace_back(cfg, LatentKvMode::bf16);
        s_w4.emplace_back(cfg, LatentKvMode::bf16);
        (void)forward_prefill(model, s_w1[static_cast<size_t>(w)],
                              prompts[static_cast<size_t>(w)], vf::precision::exact);
        (void)forward_prefill(model, s_w4[static_cast<size_t>(w)],
                              prompts[static_cast<size_t>(w)], vf::precision::exact);
    }

    std::vector<BailingSession*> ptrs_w4 = {&s_w4[0], &s_w4[1], &s_w4[2], &s_w4[3]};
    for (int step = 0; step < 3; ++step) {
        std::vector<int32_t> step_toks = {
            10 + step, 20 + step, 30 + step, 40 + step,
        };
        Array logits_w4 = forward_decode_batch(model, ptrs_w4, step_toks, vf::precision::exact);

        for (int w = 0; w < 4; ++w) {
            std::vector<BailingSession*> ptr_one = {&s_w1[static_cast<size_t>(w)]};
            std::vector<int32_t> tok_one = {step_toks[static_cast<size_t>(w)]};
            Array logits_w1 = forward_decode_batch(model, ptr_one, tok_one, vf::precision::exact);
            Array lane_row = mx::slice(logits_w4, {w, 0}, {w + 1, cfg.vocab_size});
            check(bits_equal(logits_w1, lane_row),
                  label + " W=4 vs W=1 full-graph decode must be 0 ULP");
        }
    }
    std::cout << "PASS test_full_graph_w1_vs_w4_parity(" << label << ")\n";
}

void test_mla_bf16_nax_prefill_and_cohort_parity() {
    auto cfg = BailingV3Config::mini_flash();
    cfg.num_heads = 4;
    cfg.kv_lora_rank = 64;
    cfg.qk_nope_dim = 16;
    cfg.qk_rope_dim = 8;
    cfg.v_head_dim = 16;
    cfg.hidden_size = 64;
    cfg.q_lora_rank = 32;
    cfg.kv_page_rows = 32;

    std::mt19937 rng(909);
    auto mla = build_synth_mla(cfg, rng, false);
    auto [w_uk, w_uv] = mla_decompose_kv_b(mla, cfg);
    const float scale = mla_softmax_scale(cfg);

    // 1. Multi-page absorbed BF16 NAX prefill (outer page loop, single packed GEMM) vs FP32 exact.
    const int total_k = 112;
    const int seq_q = 48;
    const int start_pos = total_k - seq_q;
    Array c_all = rand_bf16({total_k, cfg.kv_lora_rank}, rng, 0.35f);
    Array k_all = rand_bf16({total_k, cfg.qk_rope_dim}, rng, 0.35f);
    Array q_nope = rand_bf16({seq_q, cfg.num_heads, cfg.qk_nope_dim}, rng, 0.35f);
    Array q_pe = rand_bf16({seq_q, cfg.num_heads, cfg.qk_rope_dim}, rng, 0.35f);
    Array g_gate = mx::sigmoid(rand_f32({seq_q, cfg.num_heads}, rng, 0.5f));

    for (LatentKvMode mode : {LatentKvMode::bf16, LatentKvMode::q8_0}) {
        PagedLatentKvPool pool(cfg.kv_lora_rank, cfg.qk_rope_dim, 32, 1024, mode);
        pool.append(c_all, k_all);
        Array fast_abs = mla_attention_absorbed(
            q_nope, q_pe, pool, g_gate, w_uk, w_uv, start_pos, scale, false);
        Array exact_abs = mla_attention_absorbed(
            q_nope, q_pe, pool, g_gate, w_uk, w_uv, start_pos, scale, true);
        check(max_abs_diff(fast_abs, exact_abs) < 0.03f,
              "BF16 NAX absorbed MLA prefill must closely match FP32 exact across pages");

        auto [c_full, k_full] = pool.read_latent(total_k);
        Array fast_exp = mla_attention_expanded(
            q_nope, q_pe, c_full, k_full, g_gate, w_uk, w_uv, start_pos, scale, false);
        Array exact_exp = mla_attention_expanded(
            q_nope, q_pe, c_full, k_full, g_gate, w_uk, w_uv, start_pos, scale, true);
        check(max_abs_diff(fast_exp, exact_exp) < 0.03f,
              "BF16 NAX expanded MLA prefill must closely match FP32 exact");
    }

    // 2. Multi-lane ragged hoisted prefill cohort (air FP8 + flash Q-LoRA) vs single-lane prefill.
    for (bool is_flash : {false, true}) {
        auto mcfg = is_flash ? BailingV3Config::mini_flash() : BailingV3Config::mini_air();
        auto model = build_synth_model(mcfg, is_flash ? 912 : 911, is_flash, 4);
        std::vector<std::vector<int32_t>> ragged = {
            std::vector<int32_t>(20),
            std::vector<int32_t>(32),
            std::vector<int32_t>(16),
        };
        for (size_t i = 0; i < ragged.size(); ++i) {
            for (size_t j = 0; j < ragged[i].size(); ++j) {
                ragged[i][j] = static_cast<int32_t>((i * 37 + j * 13 + 5) % mcfg.vocab_size);
            }
        }
        std::vector<BailingSession> s_single;
        std::vector<BailingSession> s_cohort;
        std::vector<Array> single_logits;
        for (size_t i = 0; i < ragged.size(); ++i) {
            s_single.emplace_back(mcfg, LatentKvMode::bf16);
            s_cohort.emplace_back(mcfg, LatentKvMode::bf16);
            if (i == 0) {
                s_single[i].mtp_enabled = true;
                s_cohort[i].mtp_enabled = true;
            }
            single_logits.push_back(
                forward_prefill(model, s_single[i], ragged[i], vf::precision::exact));
        }
        std::vector<PrefillLane> lanes;
        for (size_t i = 0; i < ragged.size(); ++i) {
            lanes.push_back(PrefillLane{&s_cohort[i], ragged[i]});
        }
        Array cohort_logits = forward_prefill_cohort(model, lanes, vf::precision::exact);
        for (size_t i = 0; i < ragged.size(); ++i) {
            check(s_cohort[i].position() == static_cast<int>(ragged[i].size()),
                  "hoisted cohort lane position mismatch");
            Array row = mx::slice(cohort_logits, {static_cast<int>(i), 0},
                                  {static_cast<int>(i) + 1, mcfg.vocab_size});
            check(max_abs_diff(row, single_logits[i]) < 0.08f,
                  "hoisted prefill cohort logits must closely match single-lane prefill");
        }
        check(s_cohort[0].mla_kv(mcfg.num_hidden_layers).length() ==
                  static_cast<int>(ragged[0].size()) - 1,
              "hoisted prefill cohort MTP KV length mismatch");
    }
    std::cout << "PASS test_mla_bf16_nax_prefill_and_cohort_parity\n";
}

void test_mla_prefill_precision_plan() {
    auto cfg = BailingV3Config::mini_air();
    cfg.num_hidden_layers = 1;
    cfg.num_nextn_layers = 0;
    cfg.layer_group_size = 1;
    cfg.qk_nope_dim = 128;
    cfg.qk_rope_dim = 64;
    cfg.v_head_dim = 128;
    cfg.kv_lora_rank = 512;
    cfg.kv_page_rows = 32;
    const bool flash_supported = mla_prefill_flash_supported(cfg.qk_nope_dim, cfg.qk_rope_dim, cfg.v_head_dim);
    const auto model = build_synth_model(cfg, 916, false);
    std::vector<int32_t> tokens(35);
    for (size_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = static_cast<int32_t>(i * 13 % cfg.vocab_size);
    }
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    const auto reference = [&](bool exact, MlaExecPath path) {
        const auto add = [](const Array& a, const Array& b) {
            return mx::astype(mx::astype(a, mx::float32) + mx::astype(b, mx::float32), mx::bfloat16);
        };
        BailingSession session(cfg, LatentKvMode::bf16);
        const auto& layer = model.layers[0];
        Array ids(tokens.data(), {static_cast<int>(tokens.size())}, mx::int32);
        Array h = mx::take(model.word_embeddings, ids, 0);
        Array u = rms_norm(h, layer.input_layernorm, cfg.rms_norm_eps);
        h = add(h, mla_layer_forward(u, *layer.mla, session.mla_kv(0), 0, cfg, exact, path));
        Array v = rms_norm(h, layer.post_attention_layernorm, cfg.rms_norm_eps);
        h = add(h, dense_mlp_forward(v, *layer.dense_mlp, cfg.shared_swiglu_limit(0), exact));
        Array logits = head_project(rms_norm(h, model.final_norm, cfg.rms_norm_eps), model.lm_head, exact);
        mx::eval(logits);
        return logits;
    };
    BailingSession exact(cfg, LatentKvMode::bf16);
    BailingSession automatic(cfg, LatentKvMode::bf16);
    Array exact_logits = forward_prefill(model, exact, tokens, precision::exact, true);
    Array auto_logits = forward_prefill(model, automatic, tokens, precision::c_bailing_prefill, true);
    check(bits_equal(exact_logits, reference(true, MlaExecPath::force_expanded)),
          "exact prefill must match expanded reference attention at 0 ULP");
    check(bits_equal(auto_logits, reference(false, MlaExecPath::auto_select)),
          "auto prefill must match the selected attention route at 0 ULP");
    if (flash_supported) {
        check(!bits_equal(auto_logits, reference(false, MlaExecPath::force_expanded)),
              "auto prefill must use paged Flash-MLA for a supported long chunk");
    }
    std::cout << "PASS test_mla_prefill_precision_plan ("
              << (flash_supported ? "paged Flash-MLA" : "reference only") << ")\n";
}

void test_final_mla_query_pruning() {
    if (!mla_prefill_flash_supported(128, 64, 128)) {
        std::cout << "SKIP test_final_mla_query_pruning (no Flash-MLA)\n";
        return;
    }
    auto cfg = BailingV3Config::mini_air();
    cfg.num_experts = 512;
    cfg.top_k = 8;
    cfg.n_group = 8;
    cfg.topk_group = 4;
    cfg.qk_nope_dim = 128;
    cfg.qk_rope_dim = 64;
    cfg.v_head_dim = 128;
    cfg.kv_lora_rank = 512;
    cfg.kv_page_rows = 73;
    const int last_layer = cfg.num_hidden_layers - 1;
    const auto model = build_synth_model(cfg, 917, false);
    const char* prune_env = "VESPERFORGE_BAILING_PRUNE_FINAL_MLA";
    const char* original_env = std::getenv(prune_env);
    const auto saved_env = original_env ? std::optional<std::string>(original_env) : std::nullopt;
    using enum LatentKvMode;
    struct Case {
        int width;
        LatentKvMode mode;
        unsigned mtp_mask;
        bool full_logits;
        precision::Plan plan = precision::c_bailing_prefill;
    };
    const Case cases[] = {
        {1, bf16, 0, false}, {1, q8_0, 1, false},
        {4, q8_0, 0, false}, {4, bf16, 0b0101, false}, {4, bf16, 0b1111, false},
        {1, q8_0, 0, true}, {4, bf16, 0, true},
        {1, bf16, 0, false, precision::exact},
    };
    for (const auto& tc : cases) {
        const auto identity = compute_identity(model, tc.mode);
        const std::string tag = "W=" + std::to_string(tc.width) +
            " mode=" + std::to_string(static_cast<int>(tc.mode)) +
            " NextN mask=" + std::to_string(tc.mtp_mask) +
            " full_logits=" + std::to_string(tc.full_logits) +
            " plan=" + std::to_string(tc.plan);
        std::vector<BailingSession> ref, candidate;
        std::array<std::vector<int32_t>, 4> ids;
        for (int i = 0; i < tc.width; ++i) {
            ref.emplace_back(cfg, tc.mode);
            candidate.emplace_back(cfg, tc.mode);
            ref.back().mtp_enabled = candidate.back().mtp_enabled = (tc.mtp_mask & (1u << i)) != 0;
            ids[i].resize(389 + 3 * i);
            for (size_t p = 0; p < ids[i].size(); ++p) {
                ids[i][p] = static_cast<int32_t>((13 * p + 29 * i + 5) % cfg.vocab_size);
            }
        }
        const auto check_cache = [&](int layer, int lane) {
            const auto& a = ref[lane].mla_kv(layer);
            const auto& b = candidate[lane].mla_kv(layer);
            check(a.length() == b.length() && a.capacity_rows() == b.capacity_rows() &&
                      a.page_count() == b.page_count(), tag + " KV geometry");
            for (size_t p = 0; p < a.page_count(); ++p) {
                const int rows = a.page_valid_rows(p, a.capacity_rows());
                const auto raw_page = [&](const PagedLatentKvPool& pool) {
                    return tc.mode == q8_0 ? pool.read_page_q8_packed(p, rows)
                                          : pool.read_page_packed_bf16(p, rows);
                };
                check(bits_equal(raw_page(a), raw_page(b)), tag + " physical KV page");
            }
        };
        const auto check_state = [&](int lane) {
            check(bits_equal(ref[lane].last_hidden(), candidate[lane].last_hidden()), tag + " last_hidden");
            check_cache(last_layer, lane);
            if (ref[lane].mtp_enabled) check_cache(cfg.num_hidden_layers, lane);
        };
        for (int chunk = 0; chunk < 2; ++chunk) {
            std::vector<PrefillLane> ref_lanes, candidate_lanes;
            for (int i = 0; i < tc.width; ++i) {
                const int offset = ref[i].position();
                const int len = chunk == 0 ? 257 + 15 * i : i == 3 ? 7 : 97 - 5 * i;
                const std::span<const int32_t> tokens(ids[i].data() + offset, len);
                const bool readout = chunk != 0 && (tc.width == 1 || i != 1);
                ref_lanes.push_back({&ref[i], tokens, readout});
                candidate_lanes.push_back({&candidate[i], tokens, readout});
            }
            ::setenv(prune_env, "0", 1);
            const auto a = forward_prefill_cohort(model, ref_lanes, tc.plan, tc.full_logits);
            ::setenv(prune_env, "1", 1);
            const auto b = forward_prefill_cohort(model, candidate_lanes, tc.plan, tc.full_logits);
            check(bits_equal(a, b), tag + " prefill logits");
            for (int i = 0; i < tc.width; ++i) {
                check_state(i);
                check(export_anchor(ref[i], identity) == export_anchor(candidate[i], identity),
                      tag + " snapshot anchor");
                check(export_block(ref[i], identity, kSnapshotBlockTokens) ==
                          export_block(candidate[i], identity, kSnapshotBlockTokens),
                      tag + " snapshot block");
            }
        }
        std::vector<BailingSession*> ref_sessions, candidate_sessions;
        for (int i = 0; i < tc.width; ++i) {
            ref_sessions.push_back(&ref[i]);
            candidate_sessions.push_back(&candidate[i]);
        }
        for (int step = 0; step < 4; ++step) {
            std::array<int32_t, 4> next;
            for (int i = 0; i < tc.width; ++i) next[i] = (17 * step + 7 * i + 3) % cfg.vocab_size;
            const auto token_batch = std::span(next).first(static_cast<size_t>(tc.width));
            const auto a = forward_decode_batch(model, ref_sessions, token_batch);
            const auto b = forward_decode_batch(model, candidate_sessions, token_batch);
            check(bits_equal(a, b), tag + " decode logits");
            for (int i = 0; i < tc.width; ++i) check_state(i);
        }
    }
    if (saved_env) ::setenv(prune_env, saved_env->c_str(), 1);
    else ::unsetenv(prune_env);
    std::cout << "PASS test_final_mla_query_pruning (0 ULP logits, state and snapshot bytes)\n";
}

void test_mtp_draft_and_verify_batch_parity() {
    auto cfg = BailingV3Config::mini_air();
    cfg.num_nextn_layers = 1;
    auto model = build_synth_model(cfg, 912, false, 4);
    const int vocab = cfg.vocab_size;
    const int mtp_layer = cfg.num_hidden_layers;

    const auto make_prompt = [vocab](int seed, int len) {
        std::vector<int32_t> out(static_cast<size_t>(len));
        for (int i = 0; i < len; ++i) {
            out[static_cast<size_t>(i)] = (seed + i * 7) % vocab;
        }
        return out;
    };

    const std::array<std::vector<int32_t>, 4> prompts = {{
        make_prompt(3, 4),
        make_prompt(5, 7),
        make_prompt(2, 9),
        make_prompt(9, 11),
    }};
    std::vector<BailingSession> b_sess;
    std::vector<BailingSession> s_sess;
    std::array<int32_t, 4> cur_tok{};
    for (int i = 0; i < 4; ++i) {
        b_sess.emplace_back(cfg, LatentKvMode::bf16);
        s_sess.emplace_back(cfg, LatentKvMode::bf16);
        b_sess.back().mtp_enabled = true;
        s_sess.back().mtp_enabled = true;
        Array lb = forward_prefill(model, b_sess.back(), prompts[static_cast<size_t>(i)], vf::precision::exact);
        Array ls = forward_prefill(model, s_sess.back(), prompts[static_cast<size_t>(i)], vf::precision::exact);
        check(bits_equal(lb, ls), "bailing prefill parity before mtp batch");
        cur_tok[static_cast<size_t>(i)] = static_cast<int32_t>(mx::argmax(ls, -1).item<uint32_t>());
    }

    // 1. Batched W=4 NextN draft must match serial W=1 forward_mtp_draft at 0 ULP.
    std::array<MtpDraftLane, 4> draft_lanes{};
    std::array<int32_t, 4> serial_drafts{};
    for (int i = 0; i < 4; ++i) {
        auto& bs = b_sess[static_cast<size_t>(i)];
        auto& ss = s_sess[static_cast<size_t>(i)];
        draft_lanes[static_cast<size_t>(i)] = {&bs, &bs.last_hidden(), cur_tok[static_cast<size_t>(i)], bs.position() - 1};
        serial_drafts[static_cast<size_t>(i)] = forward_mtp_draft(
            model, ss, ss.last_hidden(), cur_tok[static_cast<size_t>(i)], ss.position() - 1, vf::precision::exact).draft_token;
    }
    const auto batch_drafts = forward_mtp_draft_batch(model, draft_lanes, vf::precision::exact);
    check(batch_drafts.size() == 4, "batch draft must return 4 results");
    for (int i = 0; i < 4; ++i) {
        check(batch_drafts[static_cast<size_t>(i)].draft_token == serial_drafts[static_cast<size_t>(i)],
              "W=4 draft token must match W=1 at 0 ULP");
        auto& bkv = b_sess[static_cast<size_t>(i)].mla_kv(mtp_layer);
        auto& skv = s_sess[static_cast<size_t>(i)].mla_kv(mtp_layer);
        check(bkv.length() == skv.length(), "post-draft mtp_kv length mismatch");
        auto [bc, bk] = bkv.read_latent(bkv.length());
        auto [sc, sk] = skv.read_latent(skv.length());
        check(bits_equal(bc, sc) && bits_equal(bk, sk), "post-draft mtp_kv must match W=1 at 0 ULP");
    }

    // Determine exact ground-truth next token for each lane to construct accept/reject/stop cases.
    std::array<int32_t, 4> truth_next{};
    for (int i = 0; i < 4; ++i) {
        BailingSession probe(cfg, LatentKvMode::bf16);
        (void)forward_prefill(model, probe, prompts[static_cast<size_t>(i)], vf::precision::exact);
        std::vector<BailingSession*> one{&probe};
        Array l = forward_decode_batch(model, one, {&cur_tok[static_cast<size_t>(i)], 1}, vf::precision::exact);
        truth_next[static_cast<size_t>(i)] = static_cast<int32_t>(mx::argmax(l, -1).item<uint32_t>());
    }

    // 2. W=4 mixed verify: lane 0 = 1 token (plain), lane 1 = 2 tokens (accepted),
    // lane 2 = 2 tokens (rejected), lane 3 = 2 tokens (stop token hit).
    const std::vector<int32_t> lane0_toks{cur_tok[0]};
    const std::vector<int32_t> lane1_toks{cur_tok[1], truth_next[1]};
    const std::vector<int32_t> lane2_toks{cur_tok[2], (truth_next[2] + 1) % vocab};
    const std::vector<int32_t> lane3_toks{cur_tok[3], truth_next[3]};
    const std::vector<uint32_t> empty_stops;
    const std::vector<uint32_t> lane3_stops{static_cast<uint32_t>(truth_next[3])};
    const std::array<std::span<const uint32_t>, 4> per_lane_stops = {
        empty_stops, empty_stops, empty_stops, lane3_stops,
    };
    const std::array<PrefillLane, 4> verify_lanes = {{
        {&b_sess[0], lane0_toks},
        {&b_sess[1], lane1_toks},
        {&b_sess[2], lane2_toks},
        {&b_sess[3], lane3_toks},
    }};
    const auto bres = forward_mtp_verify_batch(
        model, verify_lanes, vf::precision::exact, {}, per_lane_stops);
    check(bres.size() == 4, "batch verify must return 4 results");

    {
        // Lane 0 single-token matches forward_decode_batch.
        s_sess[0].mtp_enabled = false;
        std::vector<BailingSession*> one{&s_sess[0]};
        Array l0 = forward_decode_batch(model, one, lane0_toks, vf::precision::exact);
        const int32_t a0 = static_cast<int32_t>(mx::argmax(l0, -1).item<uint32_t>());
        check(bres[0].emitted.size() == 1 && bres[0].emitted[0] == a0, "lane 0 single-token mismatch");
        s_sess[0].mtp_enabled = true;
    }
    const auto s1 = forward_mtp_verify(model, s_sess[1], lane1_toks, vf::precision::exact);
    const auto s2 = forward_mtp_verify(model, s_sess[2], lane2_toks, vf::precision::exact);
    const auto s3 = forward_mtp_verify(model, s_sess[3], lane3_toks, vf::precision::exact, lane3_stops);
    check(bres[1].emitted == s1.emitted && bres[1].accepted_drafts == 1, "lane 1 accept mismatch");
    check(bres[2].emitted == s2.emitted && bres[2].accepted_drafts == 0, "lane 2 reject mismatch");
    check(bres[3].emitted == s3.emitted && bres[3].accepted_drafts == 0, "lane 3 stop mismatch");

    for (int i = 0; i < 4; ++i) {
        auto& bs = b_sess[static_cast<size_t>(i)];
        auto& ss = s_sess[static_cast<size_t>(i)];
        check(bs.position() == ss.position(), "post-verify position mismatch");
        check(bits_equal(bs.last_hidden(), ss.last_hidden()), "post-verify last_hidden mismatch");
        if (i > 0) {
            auto& bkv = bs.mla_kv(mtp_layer);
            auto& skv = ss.mla_kv(mtp_layer);
            check(bkv.length() == skv.length(), "post-verify mtp_kv length mismatch");
            auto [bc, bk] = bkv.read_latent(bkv.length());
            auto [sc, sk] = skv.read_latent(skv.length());
            check(bits_equal(bc, sc) && bits_equal(bk, sk), "post-verify mtp_kv mismatch");
        }
        int32_t tok = bres[static_cast<size_t>(i)].emitted.back();
        for (int step = 0; step < 4; ++step) {
            std::vector<BailingSession*> lb{&bs};
            std::vector<BailingSession*> ls{&ss};
            Array ob = forward_decode_batch(model, lb, {&tok, 1}, vf::precision::exact);
            Array os = forward_decode_batch(model, ls, {&tok, 1}, vf::precision::exact);
            check(bits_equal(ob, os), "post-verify 4-step decode must match W=1 at 0 ULP");
            tok = static_cast<int32_t>(mx::argmax(os, -1).item<uint32_t>());
        }
    }

    // 3. Reject >2 tokens per lane and duplicate sessions.
    bool wide_threw = false;
    try {
        const std::vector<int32_t> three{1, 2, 3};
        const std::array<PrefillLane, 1> bad = {{{&b_sess[0], three}}};
        (void)forward_mtp_verify_batch(model, bad);
    } catch (const std::invalid_argument&) {
        wide_threw = true;
    }
    check(wide_threw, ">2 tokens per lane in bailing mtp_verify_batch must throw");

    bool dup_threw = false;
    try {
        const std::array<PrefillLane, 2> dup = {{{&b_sess[0], lane0_toks}, {&b_sess[0], lane0_toks}}};
        (void)forward_mtp_verify_batch(model, dup);
    } catch (const std::invalid_argument&) {
        dup_threw = true;
    }
    check(dup_threw, "duplicate session in bailing mtp_verify_batch must throw");

    // 4. Non-finite logits roll back every lane's MLA KV and MTP KV via RAII guards.
    {
        auto bad_model = build_synth_model(cfg, 913, false, 4);
        bad_model.final_norm = mx::full(
            bad_model.final_norm.shape(), std::numeric_limits<float>::quiet_NaN(),
            bad_model.final_norm.dtype());
        bad_model.mtp->final_layernorm = mx::full(
            bad_model.mtp->final_layernorm.shape(), std::numeric_limits<float>::quiet_NaN(),
            bad_model.mtp->final_layernorm.dtype());
        mx::eval({bad_model.final_norm, bad_model.mtp->final_layernorm});

        BailingSession l0(cfg, LatentKvMode::bf16), l1(cfg, LatentKvMode::bf16);
        l0.mtp_enabled = true;
        l1.mtp_enabled = true;
        (void)forward_prefill(model, l0, make_prompt(4, 5), vf::precision::exact);
        (void)forward_prefill(model, l1, make_prompt(8, 6), vf::precision::exact);
        const int pos0 = l0.position();
        const int pos1 = l1.position();
        const int mtp0 = l0.mla_kv(mtp_layer).length();
        const int mtp1 = l1.mla_kv(mtp_layer).length();

        bool draft_nan_threw = false;
        try {
            const std::array<MtpDraftLane, 2> dl = {{
                {&l0, &l0.last_hidden(), 1, pos0 - 1},
                {&l1, &l1.last_hidden(), 2, pos1 - 1},
            }};
            (void)forward_mtp_draft_batch(bad_model, dl, vf::precision::exact);
        } catch (const std::runtime_error&) {
            draft_nan_threw = true;
        }
        check(draft_nan_threw, "non-finite draft batch must throw");
        check(l0.mla_kv(mtp_layer).length() == mtp0 && l1.mla_kv(mtp_layer).length() == mtp1,
              "non-finite draft batch must roll back mtp_kv");

        // Align mtp_kv with valid draft before testing verify rollback.
        (void)forward_mtp_draft(model, l0, l0.last_hidden(), 1, pos0 - 1, vf::precision::exact);
        (void)forward_mtp_draft(model, l1, l1.last_hidden(), 2, pos1 - 1, vf::precision::exact);
        const int aligned0 = l0.mla_kv(mtp_layer).length();
        const int aligned1 = l1.mla_kv(mtp_layer).length();

        bool verify_nan_threw = false;
        try {
            const std::vector<int32_t> t0{1, 2};
            const std::vector<int32_t> t1{3, 4};
            const std::array<PrefillLane, 2> vl = {{{&l0, t0}, {&l1, t1}}};
            (void)forward_mtp_verify_batch(bad_model, vl, vf::precision::exact);
        } catch (const std::runtime_error&) {
            verify_nan_threw = true;
        }
        check(verify_nan_threw, "non-finite verify batch must throw");
        check(l0.position() == pos0 && l1.position() == pos1, "non-finite verify rollback must keep positions");
        check(l0.mla_kv(mtp_layer).length() == aligned0 && l1.mla_kv(mtp_layer).length() == aligned1,
              "non-finite verify rollback must keep mtp_kv lengths");
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            if (cfg.is_mla_layer(l)) {
                check(l0.mla_kv(l).length() == pos0 && l1.mla_kv(l).length() == pos1,
                      "non-finite verify rollback must truncate trunk MLA KV");
            }
        }
    }

    // 5. Full 8-row ceiling (W=4 x 2 tokens, ends.back() == 8) on mini_flash + Q8 latent KV + affine MoE.
    {
        auto flash_cfg = BailingV3Config::mini_flash();
        flash_cfg.num_nextn_layers = 1;
        auto flash_model = build_synth_model(flash_cfg, 914, true, 4);
        const int f_vocab = flash_cfg.vocab_size;
        const int f_mtp_layer = flash_cfg.num_hidden_layers;
        const std::array<std::vector<int32_t>, 4> f_prompts = {{
            {1, 5, 9, 13},
            {2, 6, 10, 14, 18},
            {3, 7, 11},
            {4, 8, 12, 16, 20, 24},
        }};
        std::vector<BailingSession> fb, fs;
        std::array<int32_t, 4> fcur{};
        for (int i = 0; i < 4; ++i) {
            fb.emplace_back(flash_cfg, LatentKvMode::q8_0);
            fs.emplace_back(flash_cfg, LatentKvMode::q8_0);
            fb.back().mtp_enabled = true;
            fs.back().mtp_enabled = true;
            Array lb = forward_prefill(flash_model, fb.back(), f_prompts[static_cast<size_t>(i)], vf::precision::exact);
            Array ls = forward_prefill(flash_model, fs.back(), f_prompts[static_cast<size_t>(i)], vf::precision::exact);
            check(bits_equal(lb, ls), "mini_flash q8 prefill parity");
            fcur[static_cast<size_t>(i)] = static_cast<int32_t>(mx::argmax(ls, -1).item<uint32_t>());
        }
        std::array<MtpDraftLane, 4> fdl{};
        std::array<int32_t, 4> fsd{};
        for (int i = 0; i < 4; ++i) {
            fdl[static_cast<size_t>(i)] = {&fb[static_cast<size_t>(i)], &fb[static_cast<size_t>(i)].last_hidden(),
                                           fcur[static_cast<size_t>(i)], fb[static_cast<size_t>(i)].position() - 1};
            fsd[static_cast<size_t>(i)] = forward_mtp_draft(
                flash_model, fs[static_cast<size_t>(i)], fs[static_cast<size_t>(i)].last_hidden(),
                fcur[static_cast<size_t>(i)], fs[static_cast<size_t>(i)].position() - 1, vf::precision::exact).draft_token;
        }
        const auto fbd = forward_mtp_draft_batch(flash_model, fdl, vf::precision::exact);
        std::array<std::vector<int32_t>, 4> fpair{};
        std::array<PrefillLane, 4> fvl{};
        for (int i = 0; i < 4; ++i) {
            check(fbd[static_cast<size_t>(i)].draft_token == fsd[static_cast<size_t>(i)],
                  "mini_flash q8 W=4 draft mismatch vs W=1");
            const int32_t d = (i == 2) ? (fsd[static_cast<size_t>(i)] + 1) % f_vocab : fsd[static_cast<size_t>(i)];
            fpair[static_cast<size_t>(i)] = {fcur[static_cast<size_t>(i)], d};
            fvl[static_cast<size_t>(i)] = {&fb[static_cast<size_t>(i)], fpair[static_cast<size_t>(i)]};
        }
        const auto fbres = forward_mtp_verify_batch(flash_model, fvl, vf::precision::exact);
        for (int i = 0; i < 4; ++i) {
            const auto fsres = forward_mtp_verify(
                flash_model, fs[static_cast<size_t>(i)], fpair[static_cast<size_t>(i)], vf::precision::exact);
            check(fbres[static_cast<size_t>(i)].emitted == fsres.emitted &&
                  fbres[static_cast<size_t>(i)].accepted_drafts == fsres.accepted_drafts,
                  "mini_flash q8 W=4 8-row verify mismatch vs W=1");
            check(fb[static_cast<size_t>(i)].position() == fs[static_cast<size_t>(i)].position(),
                  "mini_flash q8 post-verify position mismatch");
            check(bits_equal(fb[static_cast<size_t>(i)].last_hidden(), fs[static_cast<size_t>(i)].last_hidden()),
                  "mini_flash q8 post-verify last_hidden mismatch");
            check(fb[static_cast<size_t>(i)].mla_kv(f_mtp_layer).length() ==
                  fs[static_cast<size_t>(i)].mla_kv(f_mtp_layer).length(),
                  "mini_flash q8 post-verify mtp_kv length mismatch");
        }
    }

    std::cout << "PASS test_mtp_draft_and_verify_batch_parity\n";
}

void test_multimodal_3d_mrope_and_rope_pos_decoupling() {
    const BailingV3Config cfg = BailingV3Config::mini_air();
    BailingModel model = build_synth_model(cfg, 909u, false);

    // 1. 3D M-RoPE on 1D linear text positions [p, p, p] must match 1D YaRN RoPE at 0 ULP.
    {
        const std::vector<int32_t> prompt = {3, 7, 11, 15, 19, 23};
        std::vector<int32_t> pos3d;
        pos3d.reserve(prompt.size() * 3);
        for (int i = 0; i < static_cast<int>(prompt.size()); ++i) {
            pos3d.push_back(i);
            pos3d.push_back(i);
            pos3d.push_back(i);
        }
        BailingSession s_text(cfg);
        BailingSession s_mm(cfg);
        Array l_text = forward_prefill(model, s_text, prompt, vf::precision::exact);
        Array ids(prompt.data(), {static_cast<int>(prompt.size())}, mx::int32);
        Array emb = mx::take(model.word_embeddings, ids, 0);
        Array l_mm = forward_prefill_multimodal(
            model, s_mm, emb, pos3d.data(), static_cast<int>(prompt.size()), vf::precision::exact);
        check(bits_equal(l_text, l_mm), "1D multimodal prefill must match text prefill 0-ULP");
        check(s_text.position() == s_mm.position() && s_mm.rope_pos() == s_mm.position(),
              "1D multimodal positions must match text");
        check(s_mm.is_multimodal() && !s_mm.mtp_enabled, "multimodal session must disable MTP");

        // Subsequent decode step must also match pure text at 0 ULP.
        const int32_t next_tok = static_cast<int32_t>(mx::argmax(l_text, -1).item<uint32_t>());
        std::vector<BailingSession*> lanes_text{&s_text};
        std::vector<BailingSession*> lanes_mm{&s_mm};
        const int32_t dec_arr[1] = {next_tok};
        Array d_text = forward_decode_batch(model, lanes_text, dec_arr, vf::precision::exact);
        Array d_mm = forward_decode_batch(model, lanes_mm, dec_arr, vf::precision::exact);
        check(bits_equal(d_text, d_mm), "post-1D-multimodal decode must match text decode 0-ULP");
    }

    // 2. 3D M-RoPE [H+W, T] interleaving check against independent reference on non-trivial 3D coords.
    {
        const int T = 4;
        const int H = cfg.num_heads;
        const int R = cfg.qk_rope_dim;
        const int half = R / 2;
        std::vector<float> x_vals(static_cast<size_t>(T * H * R));
        for (size_t i = 0; i < x_vals.size(); ++i) {
            x_vals[i] = std::sin(static_cast<float>(i) * 0.13f);
        }
        Array x = mx::astype(Array(x_vals.data(), {T, H, R}, mx::float32), mx::bfloat16);
        // 2x2 visual block starting at rope_pos = 5: (5,5,5), (5,5,6), (5,6,5), (5,6,6).
        const int32_t pos3d[12] = {
            5, 5, 5,
            5, 5, 6,
            5, 6, 5,
            5, 6, 6,
        };
        Array got = apply_interleaved_yarn_mrope(x, pos3d, cfg);
        auto [inv_freq, cos_sin_scale] = yarn_inv_freq_and_scale(cfg);
        mx::eval({got, inv_freq});

        // Verify [0..H+W) alternates H(1)/W(2) and [H+W..half) copies T(0) using GPU trig.
        const int hw = cfg.mrope_section[1] + cfg.mrope_section[2];
        std::vector<float> ref_pos(static_cast<size_t>(T * half));
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < half; ++k) {
                const int axis = (k < hw) ? ((k % 2 == 0) ? 1 : 2) : 0;
                ref_pos[static_cast<size_t>(t * half + k)] = static_cast<float>(pos3d[t * 3 + axis]);
            }
        }
        Array ref_angles = Array(ref_pos.data(), {T, half}, mx::float32) * mx::expand_dims(inv_freq, 0);
        Array ref_c = mx::reshape(mx::cos(ref_angles) * Array(cos_sin_scale), {T, 1, half});
        Array ref_s = mx::reshape(mx::sin(ref_angles) * Array(cos_sin_scale), {T, 1, half});
        Array xf = mx::astype(x, mx::float32);
        Array pairs = mx::reshape(xf, {T, H, half, 2});
        Array xe = mx::squeeze(mx::slice(pairs, {0, 0, 0, 0}, {T, H, half, 1}), -1);
        Array xo = mx::squeeze(mx::slice(pairs, {0, 0, 0, 1}, {T, H, half, 2}), -1);
        Array ref = mx::astype(
            mx::reshape(mx::stack({xe * ref_c - xo * ref_s, xo * ref_c + xe * ref_s}, -1), {T, H, R}),
            mx::bfloat16);
        check(bits_equal(got, ref), "3D M-RoPE must match [H+W, T] reference at 0-ULP");
    }

    // 3. Multimodal prefill decouples kv_length (position) from rope_pos and rejects MTP / non-exact.
    {
        // 3 text tokens + 2x2 visual block (4 tokens, rope delta=2) + 3 text tokens = 10 KV rows, rope_pos=8.
        const std::vector<int32_t> prompt = {1, 2, 3, 10, 10, 10, 10, 4, 5, 6};
        const int32_t pos3d[30] = {
            0, 0, 0,
            1, 1, 1,
            2, 2, 2,
            3, 3, 3,
            3, 3, 4,
            3, 4, 3,
            3, 4, 4,
            5, 5, 5,
            6, 6, 6,
            7, 7, 7,
        };
        Array ids(prompt.data(), {static_cast<int>(prompt.size())}, mx::int32);
        Array emb = mx::take(model.word_embeddings, ids, 0);

        // MTP enabled must be rejected.
        {
            BailingSession bad_mtp(cfg);
            bad_mtp.mtp_enabled = true;
            bool threw = false;
            try {
                (void)forward_prefill_multimodal(model, bad_mtp, emb, pos3d, 8, vf::precision::exact);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            check(threw, "multimodal prefill must reject mtp_enabled == true");
        }
        // Non-exact plan must be rejected.
        {
            BailingSession bad_plan(cfg);
            bool threw = false;
            try {
                (void)forward_prefill_multimodal(
                    model, bad_plan, emb, pos3d, 8, vf::precision::c_bailing_prefill);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            check(threw, "multimodal prefill must reject non-exact precision plan");
        }

        BailingSession sess(cfg);
        Array logits = forward_prefill_multimodal(model, sess, emb, pos3d, 8, vf::precision::exact);
        mx::eval(logits);
        check(sess.position() == 10 && sess.rope_pos() == 8,
              "multimodal prefill must decouple position (10) from rope_pos (8)");
        check(sess.is_multimodal() && !sess.mtp_enabled, "multimodal session flags");

        // forward_prefill_cohort must reject multimodal sessions.
        {
            const int32_t extra_tok[1] = {7};
            const PrefillLane bad_lane{&sess, extra_tok};
            bool threw = false;
            try {
                (void)forward_prefill_cohort(model, {&bad_lane, 1}, vf::precision::exact);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            check(threw, "forward_prefill_cohort must reject multimodal session");
        }

        int32_t cur = static_cast<int32_t>(mx::argmax(logits, -1).item<uint32_t>());
        for (int step = 0; step < 3; ++step) {
            std::vector<BailingSession*> lanes{&sess};
            const int32_t tok_arr[1] = {cur};
            Array dec = forward_decode_batch(model, lanes, tok_arr, vf::precision::exact);
            mx::eval(dec);
            check(sess.position() == 10 + step + 1 && sess.rope_pos() == 8 + step + 1,
                  "decode after multimodal prefill must advance kv_pos and rope_pos in lockstep");
            cur = static_cast<int32_t>(mx::argmax(dec, -1).item<uint32_t>());
        }
    }

    // 4. seq_len > 8 (20 tokens, expanded MLA path) chunked vs oneshot multimodal prefill + decode 0-ULP.
    {
        // 6 text + 2x4 visual block (8 tokens, rope delta=4) + 6 text = 20 KV rows, rope_pos = 16.
        const std::vector<int32_t> prompt = {
            1, 2, 3, 4, 5, 6,
            20, 21, 22, 23, 24, 25, 26, 27,
            7, 8, 9, 10, 11, 12,
        };
        std::vector<int32_t> pos3d;
        pos3d.reserve(prompt.size() * 3);
        for (int i = 0; i < 6; ++i) {
            pos3d.push_back(i);
            pos3d.push_back(i);
            pos3d.push_back(i);
        }
        for (int y = 0; y < 2; ++y) {
            for (int x = 0; x < 4; ++x) {
                pos3d.push_back(6);
                pos3d.push_back(6 + y);
                pos3d.push_back(6 + x);
            }
        }
        for (int i = 0; i < 6; ++i) {
            pos3d.push_back(10 + i);
            pos3d.push_back(10 + i);
            pos3d.push_back(10 + i);
        }
        Array ids(prompt.data(), {static_cast<int>(prompt.size())}, mx::int32);
        Array emb = mx::take(model.word_embeddings, ids, 0);

        BailingSession oneshot(cfg);
        Array l_one = forward_prefill_multimodal(
            model, oneshot, emb, pos3d.data(), 16, vf::precision::exact);

        // Chunk 1: pure text (0..6), Chunk 2: cuts across visual block (6..12), Chunk 3: remainder (12..20).
        BailingSession chunked(cfg);
        (void)forward_prefill(model, chunked, std::span<const int32_t>(prompt.data(), 6), vf::precision::exact);
        (void)forward_prefill_multimodal(
            model, chunked, mx::slice(emb, {6, 0}, {12, cfg.hidden_size}),
            pos3d.data() + 6 * 3, 10, vf::precision::exact);
        Array l_chk = forward_prefill_multimodal(
            model, chunked, mx::slice(emb, {12, 0}, {20, cfg.hidden_size}),
            pos3d.data() + 12 * 3, 16, vf::precision::exact);

        check(oneshot.position() == 20 && oneshot.rope_pos() == 16, "oneshot positions");
        check(chunked.position() == 20 && chunked.rope_pos() == 16, "chunked positions");
        check(bits_equal(l_one, l_chk), "seq_len>8 chunked multimodal prefill must match oneshot 0-ULP");

        int32_t cur = static_cast<int32_t>(mx::argmax(l_one, -1).item<uint32_t>());
        for (int step = 0; step < 2; ++step) {
            std::vector<BailingSession*> lo{&oneshot};
            std::vector<BailingSession*> lc{&chunked};
            const int32_t tok[1] = {cur};
            Array do_l = forward_decode_batch(model, lo, tok, vf::precision::exact);
            Array dc_l = forward_decode_batch(model, lc, tok, vf::precision::exact);
            check(bits_equal(do_l, dc_l), "seq_len>8 post-chunked decode must match oneshot 0-ULP");
            cur = static_cast<int32_t>(mx::argmax(do_l, -1).item<uint32_t>());
        }
    }

    std::cout << "PASS test_multimodal_3d_mrope_and_rope_pos_decoupling\n";
}

void test_want_readout_parity() {
    auto cfg = BailingV3Config::mini_air();
    BailingModel model = build_synth_model(cfg, 888, false);
    std::vector<int32_t> p0(20), p1(20);
    for (int i = 0; i < 20; ++i) {
        p0[static_cast<size_t>(i)] = (3 * i + 1) % cfg.vocab_size;
        p1[static_cast<size_t>(i)] = (5 * i + 2) % cfg.vocab_size;
    }

    // 1. Single-lane want_readout = false returns 0 rows, retains last_hidden, and keeps 0-ULP state.
    BailingSession ref0(cfg, LatentKvMode::bf16);
    (void)forward_prefill(model, ref0, {p0.data(), 16}, vf::precision::exact, false, true);
    Array ref0_h16 = ref0.last_hidden();
    Array ref0_cont = forward_prefill(model, ref0, {p0.data() + 16, 4}, vf::precision::exact, false, true);

    BailingSession skip0(cfg, LatentKvMode::bf16);
    Array empty0 = forward_prefill(model, skip0, {p0.data(), 16}, vf::precision::exact, false, false);
    check(empty0.shape(0) == 0, "bailing single-lane want_readout=false must return 0 rows");
    check(skip0.has_last_hidden(), "bailing want_readout=false must still populate last_hidden");
    check(bits_equal(skip0.last_hidden(), ref0_h16),
          "bailing want_readout=false last_hidden must match 0-ULP");
    Array got0_cont = forward_prefill(model, skip0, {p0.data() + 16, 4}, vf::precision::exact, false, true);
    check(bits_equal(got0_cont, ref0_cont), "bailing want_readout=false continuation must match 0-ULP");

    // 2. Cohort all-skip returns 0 rows, and mixed {false, true} keeps lane-indexed rows with 0-ULP parity.
    BailingSession all_a(cfg, LatentKvMode::bf16), all_b(cfg, LatentKvMode::bf16);
    std::array<PrefillLane, 2> all_skip{{{&all_a, {p0.data(), 16}, false}, {&all_b, {p1.data(), 16}, false}}};
    Array all_empty = forward_prefill_cohort(model, all_skip, vf::precision::exact, false);
    check(all_empty.shape(0) == 0, "bailing all-skip cohort must return 0 rows");

    BailingSession ref1(cfg, LatentKvMode::bf16);
    Array ref1_logits = forward_prefill(model, ref1, {p1.data(), 16}, vf::precision::exact, false, true);
    BailingSession mix_a(cfg, LatentKvMode::bf16), mix_b(cfg, LatentKvMode::bf16);
    std::array<PrefillLane, 2> mixed{{{&mix_a, {p0.data(), 16}, false}, {&mix_b, {p1.data(), 16}, true}}};
    Array mixed_logits = forward_prefill_cohort(model, mixed, vf::precision::exact, false);
    check(mixed_logits.shape(0) == 2, "bailing mixed cohort must keep lane-indexed rows");
    Array mix_row1 = mx::slice(mixed_logits, {1, 0}, {2, cfg.vocab_size});
    check(bits_equal(mix_row1, ref1_logits), "bailing mixed cohort emitted lane must match 0-ULP");
    Array mix_a_cont = forward_prefill(model, mix_a, {p0.data() + 16, 4}, vf::precision::exact, false, true);
    check(bits_equal(mix_a_cont, ref0_cont), "bailing mixed cohort skipped lane continuation must match 0-ULP");

    std::cout << "PASS test_want_readout_parity\n";
}

void test_kda_percore_prefill_parity() {
    if (!kda_metal_dim_supported(128)) {
        std::cout << "SKIP test_kda_percore_prefill_parity (no GPU)\n";
        return;
    }

    std::mt19937 rng(20261214);
    // 1. Direct kernel 0-ULP parity at T=64 (threshold), T=72 (multiple of 12),
    // and T=253 (non-12-multiple) for H=32 (CB=32) and H=64 (CB=128).
    for (int heads : {32, 64}) {
        const int head_dim = 128;
        const int expected_cb = (heads >= 64) ? 128 : 32;
        for (int seq_len : {64, 72, 253}) {
            Array q = kda_l2_norm(rand_f32({seq_len, heads, head_dim}, rng, 1.0f),
                                  1.0f / std::sqrt(static_cast<float>(head_dim)), 1e-6f);
            Array k = kda_l2_norm(rand_f32({seq_len, heads, head_dim}, rng, 1.0f), 1.0f, 1e-6f);
            Array v = rand_f32({seq_len, heads, head_dim}, rng, 1.0f);
            Array g_log = mx::clip(rand_f32({seq_len, heads, head_dim}, rng, 2.5f) - Array(2.5f),
                                   Array(-5.0f), Array(0.0f));
            Array beta = mx::sigmoid(rand_f32({seq_len, heads}, rng, 2.0f));
            Array state_in = rand_f32({heads, head_dim, head_dim}, rng, 0.1f);

            check(kda_percore_cb_rows(seq_len, heads, head_dim, k, v, state_in) == expected_cb,
                  "kda_percore_cb_rows must select CB=32 for H=32 and CB=128 for H=64");
            check(kda_percore_cb_rows(63, heads, head_dim, k, v, state_in) == 0,
                  "kda_percore_cb_rows must stay on stock kernel for T < 64");

            auto [y_got, s_got] = vf_bailing_kda_recurrence_metal(
                q, k, v, g_log, beta, state_in, true, true);
            auto [y_ref, s_ref] = vf_bailing_kda_recurrence_stock_metal(
                q, k, v, g_log, beta, state_in, true, true);
            check(bits_equal(y_got, y_ref),
                  "KDA percore y must match stock 0-ULP for H=" + std::to_string(heads) +
                      " T=" + std::to_string(seq_len));
            check(bits_equal(s_got, s_ref),
                  "KDA percore state must match stock 0-ULP for H=" + std::to_string(heads) +
                      " T=" + std::to_string(seq_len));
        }
    }

    check(kda_percore_probe_once(32), "KDA percore runtime parity probe must pass for CB=32");
    check(kda_percore_probe_once(128), "KDA percore runtime parity probe must pass for CB=128");

    // 2. Verify write_state=false and write_y=false modes at non-12-multiple T=73 (H=32, D=128).
    {
        const int seq_len = 73;
        const int heads = 32;
        const int head_dim = 128;
        Array q = kda_l2_norm(rand_f32({seq_len, heads, head_dim}, rng, 1.0f),
                              1.0f / std::sqrt(static_cast<float>(head_dim)), 1e-6f);
        Array k = kda_l2_norm(rand_f32({seq_len, heads, head_dim}, rng, 1.0f), 1.0f, 1e-6f);
        Array v = rand_f32({seq_len, heads, head_dim}, rng, 1.0f);
        Array g_log = mx::clip(rand_f32({seq_len, heads, head_dim}, rng, 2.5f) - Array(2.5f),
                               Array(-5.0f), Array(0.0f));
        Array beta = mx::sigmoid(rand_f32({seq_len, heads}, rng, 2.0f));
        Array state_in = rand_f32({heads, head_dim, head_dim}, rng, 0.1f);

        auto [y_got, unused_s1] = vf_bailing_kda_recurrence_metal(
            q, k, v, g_log, beta, state_in, false, true);
        auto [y_ref, unused_s2] = vf_bailing_kda_recurrence_stock_metal(
            q, k, v, g_log, beta, state_in, false, true);
        (void)unused_s1;
        (void)unused_s2;
        check(bits_equal(y_got, y_ref), "KDA percore write_state=false must match stock 0-ULP");

        auto [unused_y1, s_got] = vf_bailing_kda_recurrence_metal(
            q, k, v, g_log, beta, state_in, true, false);
        auto [unused_y2, s_ref] = vf_bailing_kda_recurrence_stock_metal(
            q, k, v, g_log, beta, state_in, true, false);
        (void)unused_y1;
        (void)unused_y2;
        check(bits_equal(s_got, s_ref), "KDA percore write_y=false must match stock 0-ULP");
    }

    // 3. Multi-lane cohort prefill (T=73 and T=67, D=128) in exact and auto modes.
    {
        auto cfg = BailingV3Config::mini_air();
        cfg.num_heads = 4;
        cfg.head_dim = 128;

        BailingModel model = build_synth_model(cfg, 912, false);
        std::vector<int32_t> p0(73), p1(67);
        for (size_t i = 0; i < p0.size(); ++i) {
            p0[i] = static_cast<int32_t>((3 * i + 7) % static_cast<size_t>(cfg.vocab_size));
        }
        for (size_t i = 0; i < p1.size(); ++i) {
            p1[i] = static_cast<int32_t>((5 * i + 11) % static_cast<size_t>(cfg.vocab_size));
        }

        // Exact mode: cohort vs single-lane is strictly 0-ULP end-to-end.
        {
            BailingSession s0_single(cfg, LatentKvMode::bf16);
            BailingSession s1_single(cfg, LatentKvMode::bf16);
            Array l0 = forward_prefill(model, s0_single, p0, precision::exact, false, true);
            Array l1 = forward_prefill(model, s1_single, p1, precision::exact, false, true);

            BailingSession s0_cohort(cfg, LatentKvMode::bf16);
            BailingSession s1_cohort(cfg, LatentKvMode::bf16);
            std::array<PrefillLane, 2> lanes{{{&s0_cohort, p0, true}, {&s1_cohort, p1, true}}};
            Array lc = forward_prefill_cohort(model, lanes, precision::exact, false);
            check(bits_equal(mx::slice(lc, {0, 0}, {1, cfg.vocab_size}), l0),
                  "D=128 KDA percore cohort lane 0 logits must match single-lane 0-ULP");
            check(bits_equal(mx::slice(lc, {1, 0}, {2, cfg.vocab_size}), l1),
                  "D=128 KDA percore cohort lane 1 logits must match single-lane 0-ULP");
            check(bits_equal(s0_cohort.kda_state(0).recurrent, s0_single.kda_state(0).recurrent),
                  "D=128 KDA percore cohort lane 0 state must match single-lane 0-ULP");
            check(bits_equal(s1_cohort.kda_state(0).recurrent, s1_single.kda_state(0).recurrent),
                  "D=128 KDA percore cohort lane 1 state must match single-lane 0-ULP");
        }

        // Auto mode (c_bailing_prefill): verify percore path executes cleanly on single and cohort.
        {
            BailingSession s0_auto(cfg, LatentKvMode::bf16);
            BailingSession s1_auto(cfg, LatentKvMode::bf16);
            std::array<PrefillLane, 2> lanes{{{&s0_auto, p0, true}, {&s1_auto, p1, true}}};
            Array lc = forward_prefill_cohort(model, lanes, precision::c_bailing_prefill, false);
            mx::eval(lc);
            check(lc.shape(0) == 2 && lc.shape(1) == cfg.vocab_size,
                  "D=128 KDA percore auto cohort shape mismatch");
            check(mx::all(mx::isfinite(lc)).item<bool>(),
                  "D=128 KDA percore auto cohort logits must be finite");
        }
    }

    std::cout << "PASS test_kda_percore_prefill_parity\n";
}

void test_moe_weighted_sum_fused_parity() {
    if (mx::default_device() != mx::Device::gpu) {
        return;
    }
    std::mt19937 rng(901);

    // 1. Dispatch count gate: non-target shapes must not dispatch the fused kernel.
    {
        const uint64_t before = moe_weighted_sum_dispatch_count();
        Array r_f32 = rand_f32({4, 8, 64}, rng);
        Array w_f32 = rand_f32({4, 8}, rng);
        mx::eval({r_f32, w_f32});
        Array got = moe_weighted_sum(r_f32, w_f32);
        Array ref = moe_weighted_sum_ref(r_f32, w_f32);
        check(moe_weighted_sum_dispatch_count() == before,
              "FP32 r_down must not dispatch fused moe_weighted_sum");
        check(bits_equal(got, ref), "FP32 fallback must match reference at 0 ULP");

        Array empty_r = mx::zeros({0, 8, 64}, mx::bfloat16);
        Array empty_w = mx::zeros({0, 8}, mx::float32);
        Array empty_out = moe_weighted_sum(empty_r, empty_w);
        mx::eval(empty_out);
        check(moe_weighted_sum_dispatch_count() == before,
              "M=0 must not dispatch fused moe_weighted_sum");
        check(empty_out.shape(0) == 0 && empty_out.shape(1) == 64,
              "M=0 moe_weighted_sum output shape mismatch");

        Array wide_k_r = rand_bf16({19, 9, 131}, rng);
        Array wide_k_w = rand_f32({19, 9}, rng);
        mx::eval({wide_k_r, wide_k_w});
        Array wide_k_out = moe_weighted_sum(wide_k_r, wide_k_w);
        Array wide_k_ref = moe_weighted_sum_ref(wide_k_r, wide_k_w);
        check(moe_weighted_sum_dispatch_count() == before,
              "K>8 must not dispatch fused moe_weighted_sum");
        check(bits_equal(wide_k_out, wide_k_ref),
              "K>8 fallback must match reference at 0 ULP");

        const float neg_zero = -0.0f;
        const float one = 1.0f;
        Array k1_r = mx::astype(Array(&neg_zero, {1, 1, 1}, mx::float32), mx::bfloat16);
        Array k1_w(&one, {1, 1}, mx::float32);
        mx::eval({k1_r, k1_w});
        Array k1_out = moe_weighted_sum(k1_r, k1_w);
        Array k1_ref = moe_weighted_sum_ref(k1_r, k1_w);
        mx::eval({k1_out, k1_ref});
        check(moe_weighted_sum_dispatch_count() == before,
              "K=1 must not dispatch fused moe_weighted_sum");
        check(bits_equal(k1_out, k1_ref),
              "K=1 fallback must match reference at 0 ULP");
        check(k1_out.data<uint32_t>()[0] == 0x80000000u,
              "K=1 fallback must preserve -0.0");
    }

    // 2. Target shapes across M={1, 4, 8, 17, 33, 64, 128}, K={2..8}, D=1, Air 2560 and Flash 4096.
    struct Case {
        int m;
        int k;
        int d;
    };
    const std::vector<Case> cases = {
        {1, 8, 2560},   {4, 8, 2560},   {8, 8, 2560},   {17, 8, 2560},
        {33, 8, 2560},  {64, 8, 2560},  {128, 8, 2560}, {4, 8, 4096},
        {5, 2, 1},      {5, 3, 17},     {7, 4, 31},     {9, 5, 47},
        {17, 6, 63},    {11, 7, 129},   {33, 8, 257},
    };
    for (const auto& c : cases) {
        Array r_down = rand_bf16({c.m, c.k, c.d}, rng);
        Array weights = rand_f32({c.m, c.k}, rng);
        mx::eval({r_down, weights});
        const uint64_t before = moe_weighted_sum_dispatch_count();
        Array got = moe_weighted_sum(r_down, weights);
        Array ref = moe_weighted_sum_ref(r_down, weights);
        mx::eval({got, ref});
        check(moe_weighted_sum_dispatch_count() == before + 1,
              "target shape must dispatch fused moe_weighted_sum exactly once");
        check(mx::all(mx::isfinite(got)).item<bool>(),
              "fused moe_weighted_sum output must be finite");
        check(bits_equal(got, ref),
              "fused moe_weighted_sum 0-ULP mismatch for M=" + std::to_string(c.m) +
                  " K=" + std::to_string(c.k) + " D=" + std::to_string(c.d));
    }

    // 3. Offset views: contiguous row-offset slice and strided column-offset slice.
    {
        Array big_r = rand_bf16({25, 8, 300}, rng);
        Array big_w = rand_f32({25, 8}, rng);
        mx::eval({big_r, big_w});

        Array row_r = mx::slice(big_r, {3, 0, 0}, {20, 8, 300});
        Array row_w = mx::slice(big_w, {3, 0}, {20, 8});
        const uint64_t before_row = moe_weighted_sum_dispatch_count();
        Array got_row = moe_weighted_sum(row_r, row_w);
        Array ref_row = moe_weighted_sum_ref(row_r, row_w);
        mx::eval({got_row, ref_row});
        check(moe_weighted_sum_dispatch_count() == before_row + 1,
              "row-offset slice must dispatch fused moe_weighted_sum");
        check(mx::all(mx::isfinite(got_row)).item<bool>(), "row-offset output must be finite");
        check(bits_equal(got_row, ref_row), "row-offset slice 0-ULP mismatch");

        Array col_r = mx::slice(big_r, {3, 0, 13}, {20, 8, 270});
        const uint64_t before_col = moe_weighted_sum_dispatch_count();
        Array got_col = moe_weighted_sum(col_r, row_w);
        Array ref_col = moe_weighted_sum_ref(col_r, row_w);
        mx::eval({got_col, ref_col});
        check(moe_weighted_sum_dispatch_count() == before_col + 1,
              "column-offset slice must dispatch fused moe_weighted_sum");
        check(mx::all(mx::isfinite(got_col)).item<bool>(), "column-offset output must be finite");
        check(bits_equal(got_col, ref_col), "column-offset slice 0-ULP mismatch");
    }

    // 4. Recycled qNaN buffer pool reuse: output must reuse a poisoned buffer and stay 0-ULP finite.
    {
        const int m = 33;
        const int k = 8;
        const int d = 257;
        Array r_down = rand_bf16({m, k, d}, rng);
        Array weights = rand_f32({m, k}, rng);
        Array ref = moe_weighted_sum_ref(r_down, weights);
        mx::eval({r_down, weights, ref});
        mx::synchronize();

        std::set<const void*> poisoned;
        mx::clear_cache();
        {
            const std::vector<float> nan_host(static_cast<size_t>(m) * static_cast<size_t>(d),
                                              std::numeric_limits<float>::quiet_NaN());
            std::vector<Array> junk;
            junk.reserve(8);
            for (int i = 0; i < 8; ++i) {
                junk.push_back(Array(nan_host.data(), {m, d}, mx::float32));
            }
            mx::eval(junk);
            mx::synchronize();
            for (const auto& arr : junk) {
                poisoned.insert(arr.data<void>());
            }
        }

        const uint64_t before = moe_weighted_sum_dispatch_count();
        Array got = moe_weighted_sum(r_down, weights);
        mx::eval(got);
        mx::synchronize();
        check(moe_weighted_sum_dispatch_count() == before + 1,
              "qNaN pool test must dispatch fused moe_weighted_sum");
        check(poisoned.contains(got.data<void>()),
              "qNaN pool test output did not reuse a freed poisoned buffer");
        check(mx::all(mx::isfinite(got)).item<bool>(),
              "qNaN pool test output must be finite");
        check(bits_equal(got, ref),
              "qNaN pool test output must match reference at 0 ULP");
    }

    // 5. Special values: cancellation, signed zeros, infinities, 0*Inf and distinct-payload qNaNs.
    {
        auto f32_from_bits = [](uint32_t bits) {
            return std::bit_cast<float>(bits);
        };
        const float p_inf = std::numeric_limits<float>::infinity();
        const float n_inf = -std::numeric_limits<float>::infinity();
        const float nan_a = f32_from_bits(0x7fc10000u);
        const float nan_b = f32_from_bits(0x7fc20000u);

        // Finite cancellation and signed zeros: K = 4, D = 3, M = 3.
        const std::vector<float> fin_r = {
            // Row 0: exact cancellation [2^25, 1, -2^25, 1] across D=3.
            33554432.0f, -0.0f, -0.0f,
            1.0f,        -0.0f,  0.0f,
            -33554432.0f,-0.0f, -0.0f,
            1.0f,        -0.0f,  0.0f,
            // Row 1: all -0.0 and mixed +-0.0.
            -0.0f, -0.0f,  0.0f,
            -0.0f,  0.0f, -0.0f,
            -0.0f, -0.0f,  0.0f,
            -0.0f, -0.0f, -0.0f,
            // Row 2: negative cancellation [-2^25, -1, 2^25, -1].
            -33554432.0f, 1.0f, -1.0f,
            -1.0f,       -1.0f,  1.0f,
            33554432.0f,  1.0f, -1.0f,
            -1.0f,       -1.0f,  1.0f,
        };
        const std::vector<float> fin_w = {
            1.0f, 1.0f, 1.0f, 1.0f,
            1.0f, 1.0f, 1.0f, 1.0f,
            1.0f, 1.0f, 1.0f, 1.0f,
        };
        Array fin_r_arr = mx::astype(Array(fin_r.data(), {3, 4, 3}, mx::float32), mx::bfloat16);
        Array fin_w_arr(fin_w.data(), {3, 4}, mx::float32);
        mx::eval({fin_r_arr, fin_w_arr});
        const uint64_t before_fin = moe_weighted_sum_dispatch_count();
        Array fin_got = moe_weighted_sum(fin_r_arr, fin_w_arr);
        Array fin_ref = moe_weighted_sum_ref(fin_r_arr, fin_w_arr);
        mx::eval({fin_got, fin_ref});
        check(moe_weighted_sum_dispatch_count() == before_fin + 1,
              "finite special values must dispatch fused moe_weighted_sum");
        check(mx::all(mx::isfinite(fin_got)).item<bool>(),
              "finite special values output must be finite");
        check(bits_equal(fin_got, fin_ref),
              "finite special values (cancellation and signed zero) 0-ULP mismatch");

        // Non-finite group (+-Inf, 0*Inf, distinct-payload qNaNs): bit-exact without isfinite.
        const std::vector<float> nf_r = {
            // Row 0: +Inf, -Inf, 0*Inf, +Inf + (-Inf).
            p_inf, n_inf, 0.0f,  p_inf,
            1.0f,  1.0f,  p_inf, n_inf,
            0.0f,  0.0f,  1.0f,  0.0f,
            1.0f,  1.0f,  0.0f,  1.0f,
            // Row 1: distinct-payload qNaN ordering (nan_a then nan_b, and nan_b then nan_a).
            nan_a, nan_b, 1.0f,  1.0f,
            nan_b, nan_a, nan_a, nan_b,
            1.0f,  1.0f,  nan_b, nan_a,
            1.0f,  1.0f,  1.0f,  1.0f,
        };
        const std::vector<float> nf_w = {
            1.0f, 1.0f, p_inf, 0.0f,
            1.0f, 1.0f, 1.0f,  1.0f,
        };
        Array nf_r_arr = mx::astype(Array(nf_r.data(), {2, 4, 4}, mx::float32), mx::bfloat16);
        Array nf_w_arr(nf_w.data(), {2, 4}, mx::float32);
        mx::eval({nf_r_arr, nf_w_arr});
        const uint64_t before_nf = moe_weighted_sum_dispatch_count();
        Array nf_got = moe_weighted_sum(nf_r_arr, nf_w_arr);
        Array nf_ref = moe_weighted_sum_ref(nf_r_arr, nf_w_arr);
        mx::eval({nf_got, nf_ref});
        check(moe_weighted_sum_dispatch_count() == before_nf + 1,
              "non-finite special values must dispatch fused moe_weighted_sum");
        check(bits_equal(nf_got, nf_ref),
              "non-finite special values (+-Inf, 0*Inf, qNaN payload) 0-ULP mismatch");
    }

    std::cout << "PASS test_moe_weighted_sum_fused_parity\n";
}

void test_kda_fused_prework_recurrence_parity() {
    check(mx::default_device() == mx::Device::gpu,
          "test_kda_fused_prework_recurrence_parity requires GPU");
    check(kda_fused_env_enabled(),
          "VESPERFORGE_BAILING_KDA_FUSED must be enabled for fused KDA parity test");

    constexpr int D = 128;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(D));
    constexpr float eps = 1e-6f;
    constexpr float lb = -5.0f;
    std::mt19937 rng(20261223);

    struct KdaCaseInputs {
        Array q_raw, k_raw, v_raw, f_raw, b_raw;
        Array conv_q, conv_k, conv_v;
        Array w_q, w_k, w_v;
        Array a_log, dt_bias, state_in;
        KdaCaseInputs()
            : q_raw(0.0f), k_raw(0.0f), v_raw(0.0f), f_raw(0.0f), b_raw(0.0f),
              conv_q(0.0f), conv_k(0.0f), conv_v(0.0f),
              w_q(0.0f), w_k(0.0f), w_v(0.0f),
              a_log(0.0f), dt_bias(0.0f), state_in(0.0f) {}
    };

    auto make_case = [&](int T, int H) -> KdaCaseInputs {
        const int P = H * D;
        KdaCaseInputs in;
        in.q_raw = rand_bf16({T, P}, rng, 0.5f);
        in.k_raw = rand_bf16({T, P}, rng, 0.5f);
        in.v_raw = rand_bf16({T, P}, rng, 0.5f);
        in.f_raw = rand_bf16({T, P}, rng, 1.0f);
        in.b_raw = rand_bf16({T, H}, rng, 1.0f);
        in.conv_q = rand_bf16({3, P}, rng, 0.5f);
        in.conv_k = rand_bf16({3, P}, rng, 0.5f);
        in.conv_v = rand_bf16({3, P}, rng, 0.5f);
        in.w_q = rand_bf16({P, 4}, rng, 0.5f);
        in.w_k = rand_bf16({P, 4}, rng, 0.5f);
        in.w_v = rand_bf16({P, 4}, rng, 0.5f);
        in.a_log = rand_f32({H}, rng, 1.0f);
        in.dt_bias = rand_f32({P}, rng, 1.0f);
        in.state_in = rand_f32({H, D, D}, rng, 0.2f);
        mx::eval({in.q_raw, in.k_raw, in.v_raw, in.f_raw, in.b_raw,
                  in.conv_q, in.conv_k, in.conv_v, in.w_q, in.w_k, in.w_v,
                  in.a_log, in.dt_bias, in.state_in});
        return in;
    };

    auto check_against_stock = [&](const KdaCaseInputs& in, int H,
                                   bool write_conv, bool write_s, bool write_y,
                                   bool expect_qkd_vfuse, bool expect_stock_fused,
                                   const std::string& label, bool require_finite = true) {
        const uint64_t qkd_before = kda_qkd_vfuse_dispatch_count();
        const uint64_t stock_before = kda_stock_fused_dispatch_count();
        KdaFusedResult fus = vf_bailing_kda_fused_metal(
            in.q_raw, in.k_raw, in.v_raw, in.f_raw, in.b_raw,
            in.conv_q, in.conv_k, in.conv_v,
            in.w_q, in.w_k, in.w_v, in.a_log, in.dt_bias, in.state_in,
            H, D, q_scale, eps, lb, write_conv, write_s, write_y);
        check(kda_qkd_vfuse_dispatch_count() == qkd_before + (expect_qkd_vfuse ? 1u : 0u),
              label + " qkd_vfuse dispatch count mismatch");
        check(kda_stock_fused_dispatch_count() == stock_before + (expect_stock_fused ? 1u : 0u),
              label + " stock_fused dispatch count mismatch");

        KdaPreworkResult pre = vf_bailing_kda_prework_metal(
            in.q_raw, in.k_raw, in.v_raw, in.f_raw, in.b_raw,
            in.conv_q, in.conv_k, in.conv_v,
            in.w_q, in.w_k, in.w_v, in.a_log, in.dt_bias,
            H, D, q_scale, eps, lb, write_conv);
        auto [y_ref, s_ref] = vf_bailing_kda_recurrence_metal(
            pre.q_h, pre.k_h, pre.v_h, pre.g_log, pre.beta, in.state_in, write_s, write_y);

        if (write_y) {
            if (require_finite) {
                check(mx::all(mx::isfinite(fus.o_f32)).item<bool>(), label + " o_f32 must be finite");
            }
            check(bits_equal(fus.o_f32, y_ref), label + " o_f32 0-ULP mismatch");
        }
        if (write_s) {
            if (require_finite) {
                check(mx::all(mx::isfinite(fus.state_out)).item<bool>(), label + " state_out must be finite");
            }
            check(bits_equal(fus.state_out, s_ref), label + " state_out 0-ULP mismatch");
        }
        if (write_conv) {
            check(bits_equal(fus.next_cq, pre.next_cq), label + " next_cq 0-ULP mismatch");
            check(bits_equal(fus.next_ck, pre.next_ck), label + " next_ck 0-ULP mismatch");
            check(bits_equal(fus.next_cv, pre.next_cv), label + " next_cv 0-ULP mismatch");
        }
    };

    // 1. T=0 empty guard and fail-closed shape/dtype validation.
    {
        auto in0 = make_case(0, 32);
        const uint64_t qkd_before = kda_qkd_vfuse_dispatch_count();
        const uint64_t stock_before = kda_stock_fused_dispatch_count();
        KdaFusedResult r0 = vf_bailing_kda_fused_metal(
            in0.q_raw, in0.k_raw, in0.v_raw, in0.f_raw, in0.b_raw,
            in0.conv_q, in0.conv_k, in0.conv_v,
            in0.w_q, in0.w_k, in0.w_v, in0.a_log, in0.dt_bias, in0.state_in,
            32, D, q_scale, eps, lb, true, true, true);
        check(kda_qkd_vfuse_dispatch_count() == qkd_before, "T=0 must not dispatch qkd_vfuse");
        check(kda_stock_fused_dispatch_count() == stock_before, "T=0 must not dispatch stock_fused");
        check(r0.o_f32.shape(0) == 0 && r0.o_f32.shape(1) == 32 && r0.o_f32.shape(2) == D,
              "T=0 o_f32 shape mismatch");
        check(bits_equal(r0.state_out, in0.state_in), "T=0 must preserve state_in");
        check(bits_equal(r0.next_cq, in0.conv_q), "T=0 must preserve conv_q");
        check(bits_equal(r0.next_ck, in0.conv_k), "T=0 must preserve conv_k");
        check(bits_equal(r0.next_cv, in0.conv_v), "T=0 must preserve conv_v");

        auto bad_shape = make_case(4, 32);
        bool threw_shape = false;
        try {
            (void)vf_bailing_kda_fused_metal(
                bad_shape.q_raw, bad_shape.k_raw, bad_shape.v_raw, bad_shape.f_raw,
                mx::zeros({4, 16}, mx::bfloat16),
                bad_shape.conv_q, bad_shape.conv_k, bad_shape.conv_v,
                bad_shape.w_q, bad_shape.w_k, bad_shape.w_v,
                bad_shape.a_log, bad_shape.dt_bias, bad_shape.state_in,
                32, D, q_scale, eps, lb, true, true, true);
        } catch (const std::invalid_argument&) {
            threw_shape = true;
        }
        check(threw_shape, "invalid b_raw shape must throw std::invalid_argument");

        bool threw_dtype = false;
        try {
            (void)vf_bailing_kda_fused_metal(
                mx::zeros({4, 32 * D}, mx::int32),
                bad_shape.k_raw, bad_shape.v_raw, bad_shape.f_raw, bad_shape.b_raw,
                bad_shape.conv_q, bad_shape.conv_k, bad_shape.conv_v,
                bad_shape.w_q, bad_shape.w_k, bad_shape.w_v,
                bad_shape.a_log, bad_shape.dt_bias, bad_shape.state_in,
                32, D, q_scale, eps, lb, true, true, true);
        } catch (const std::invalid_argument&) {
            threw_dtype = true;
        }
        check(threw_dtype, "non-floating q_raw dtype must throw std::invalid_argument");
    }

    // 2. Full parity across T in {1, 4, 63, 64, 77, 129} (H=32) plus H=64 (CB=128) at T=64.
    check(kda_qkd_vfuse_probe_once(32), "QKD+percore_v runtime probe must pass for CB=32");
    check(kda_qkd_vfuse_probe_once(128), "QKD+percore_v runtime probe must pass for CB=128");
    for (int T : {1, 4, 63, 64, 77, 129}) {
        auto in = make_case(T, 32);
        const bool is_prefill = (T >= 64);
        check_against_stock(in, 32, true, true, true, is_prefill, !is_prefill,
                            "H=32 T=" + std::to_string(T));
    }
    {
        auto in64 = make_case(64, 64);
        check_against_stock(in64, 64, true, true, true, true, false, "H=64 T=64 CB=128");
    }

    // 2b. Chunked 64 + 13 prefill (percore_v then stock_fused) matches one-shot 77 at 0 ULP.
    {
        constexpr int H = 32;
        constexpr int P = H * D;
        auto in77 = make_case(77, H);
        KdaFusedResult oneshot = vf_bailing_kda_fused_metal(
            in77.q_raw, in77.k_raw, in77.v_raw, in77.f_raw, in77.b_raw,
            in77.conv_q, in77.conv_k, in77.conv_v,
            in77.w_q, in77.w_k, in77.w_v, in77.a_log, in77.dt_bias, in77.state_in,
            H, D, q_scale, eps, lb, true, true, true);

        const uint64_t qkd_before = kda_qkd_vfuse_dispatch_count();
        const uint64_t stock_before = kda_stock_fused_dispatch_count();
        KdaFusedResult chunk0 = vf_bailing_kda_fused_metal(
            mx::slice(in77.q_raw, {0, 0}, {64, P}),
            mx::slice(in77.k_raw, {0, 0}, {64, P}),
            mx::slice(in77.v_raw, {0, 0}, {64, P}),
            mx::slice(in77.f_raw, {0, 0}, {64, P}),
            mx::slice(in77.b_raw, {0, 0}, {64, H}),
            in77.conv_q, in77.conv_k, in77.conv_v,
            in77.w_q, in77.w_k, in77.w_v, in77.a_log, in77.dt_bias, in77.state_in,
            H, D, q_scale, eps, lb, true, true, true);
        KdaFusedResult chunk1 = vf_bailing_kda_fused_metal(
            mx::slice(in77.q_raw, {64, 0}, {77, P}),
            mx::slice(in77.k_raw, {64, 0}, {77, P}),
            mx::slice(in77.v_raw, {64, 0}, {77, P}),
            mx::slice(in77.f_raw, {64, 0}, {77, P}),
            mx::slice(in77.b_raw, {64, 0}, {77, H}),
            chunk0.next_cq, chunk0.next_ck, chunk0.next_cv,
            in77.w_q, in77.w_k, in77.w_v, in77.a_log, in77.dt_bias, chunk0.state_out,
            H, D, q_scale, eps, lb, true, true, true);
        check(kda_qkd_vfuse_dispatch_count() == qkd_before + 1u,
              "chunk0 T=64 must dispatch qkd_vfuse");
        check(kda_stock_fused_dispatch_count() == stock_before + 1u,
              "chunk1 T=13 must dispatch stock_fused");
        Array chunked_y = mx::concatenate({chunk0.o_f32, chunk1.o_f32}, 0);
        check(bits_equal(chunked_y, oneshot.o_f32), "64+13 vs 77 o_f32 0-ULP mismatch");
        check(bits_equal(chunk1.state_out, oneshot.state_out), "64+13 vs 77 state_out 0-ULP mismatch");
        check(bits_equal(chunk1.next_cq, oneshot.next_cq), "64+13 vs 77 next_cq 0-ULP mismatch");
        check(bits_equal(chunk1.next_ck, oneshot.next_ck), "64+13 vs 77 next_ck 0-ULP mismatch");
        check(bits_equal(chunk1.next_cv, oneshot.next_cv), "64+13 vs 77 next_cv 0-ULP mismatch");
    }

    // 3. Verify (write_state=0, write_conv=0) and replay (write_y=0) for stock-fused and percore-v paths.
    {
        auto in4 = make_case(4, 32);
        check_against_stock(in4, 32, false, false, true, false, true, "T=4 verify");
        check_against_stock(in4, 32, true, true, false, false, true, "T=4 replay");

        auto in77 = make_case(77, 32);
        check_against_stock(in77, 32, false, false, true, true, false, "T=77 verify");
        check_against_stock(in77, 32, true, true, false, true, false, "T=77 replay");
    }

    // 4. Offset slice views (row and column offsets) for stock-fused (T=4) and percore-v (T=77) paths.
    for (int T : {4, 77}) {
        constexpr int H = 32;
        constexpr int P = H * D;
        const bool is_prefill = (T >= 64);
        auto base = make_case(T + 9, H);
        Array big_q = rand_bf16({T + 9, P + 19}, rng, 0.5f);
        Array big_k = rand_bf16({T + 9, P + 19}, rng, 0.5f);
        Array big_v = rand_bf16({T + 9, P + 19}, rng, 0.5f);
        Array big_f = rand_bf16({T + 9, P + 19}, rng, 1.0f);
        Array big_b = rand_bf16({T + 9, H + 7}, rng, 1.0f);
        mx::eval({big_q, big_k, big_v, big_f, big_b});

        KdaCaseInputs sliced = base;
        sliced.q_raw = mx::slice(big_q, {5, 7}, {5 + T, 7 + P});
        sliced.k_raw = mx::slice(big_k, {5, 7}, {5 + T, 7 + P});
        sliced.v_raw = mx::slice(big_v, {5, 7}, {5 + T, 7 + P});
        sliced.f_raw = mx::slice(big_f, {5, 7}, {5 + T, 7 + P});
        sliced.b_raw = mx::slice(big_b, {5, 3}, {5 + T, 3 + H});
        check_against_stock(sliced, H, true, true, true, is_prefill, !is_prefill,
                            "offset slice T=" + std::to_string(T));
    }

    // 5. Special values: finite zeros, -0.0f, and qNaN propagation parity.
    for (int T : {4, 64}) {
        constexpr int H = 4;
        constexpr int P = H * D;
        const bool is_prefill = (T >= 64);
        auto in = make_case(T, H);
        std::vector<float> z_buf(static_cast<size_t>(T) * static_cast<size_t>(P), -0.0f);
        in.q_raw = mx::astype(Array(z_buf.data(), {T, P}, mx::float32), mx::bfloat16);
        in.v_raw = mx::astype(Array(z_buf.data(), {T, P}, mx::float32), mx::bfloat16);
        mx::eval({in.q_raw, in.v_raw});
        check_against_stock(in, H, true, true, true, is_prefill, !is_prefill,
                            "signed-zero T=" + std::to_string(T), true);

        std::vector<float> nan_buf(static_cast<size_t>(T) * static_cast<size_t>(P), 0.25f);
        nan_buf[0] = std::numeric_limits<float>::quiet_NaN();
        nan_buf[static_cast<size_t>(P) + 17] = std::numeric_limits<float>::quiet_NaN();
        in.v_raw = mx::astype(Array(nan_buf.data(), {T, P}, mx::float32), mx::bfloat16);
        mx::eval(in.v_raw);
        check_against_stock(in, H, true, true, true, is_prefill, !is_prefill,
                            "qNaN T=" + std::to_string(T), false);
    }

    // 6. Recycled qNaN buffer pool reuse with uintptr_t address hit verification.
    for (int T : {4, 64}) {
        constexpr int H = 32;
        const bool is_prefill = (T >= 64);
        auto in = make_case(T, H);
        KdaPreworkResult pre = vf_bailing_kda_prework_metal(
            in.q_raw, in.k_raw, in.v_raw, in.f_raw, in.b_raw,
            in.conv_q, in.conv_k, in.conv_v,
            in.w_q, in.w_k, in.w_v, in.a_log, in.dt_bias,
            H, D, q_scale, eps, lb, true);
        auto [y_ref, s_ref] = vf_bailing_kda_recurrence_metal(
            pre.q_h, pre.k_h, pre.v_h, pre.g_log, pre.beta, in.state_in, true, true);
        mx::eval({y_ref, s_ref, pre.next_cq, pre.next_ck, pre.next_cv});
        mx::synchronize();

        std::set<uintptr_t> poisoned;
        mx::clear_cache();
        {
            const std::vector<float> nan_host(
                static_cast<size_t>(T) * static_cast<size_t>(H) * static_cast<size_t>(D),
                std::numeric_limits<float>::quiet_NaN());
            std::vector<Array> junk;
            junk.reserve(8);
            for (int i = 0; i < 8; ++i) {
                junk.push_back(Array(nan_host.data(), {T, H, D}, mx::float32));
            }
            mx::eval(junk);
            mx::synchronize();
            for (const auto& arr : junk) {
                poisoned.insert(reinterpret_cast<uintptr_t>(arr.data<void>()));
            }
        }

        const uint64_t qkd_before = kda_qkd_vfuse_dispatch_count();
        const uint64_t stock_before = kda_stock_fused_dispatch_count();
        KdaFusedResult fus = vf_bailing_kda_fused_metal(
            in.q_raw, in.k_raw, in.v_raw, in.f_raw, in.b_raw,
            in.conv_q, in.conv_k, in.conv_v,
            in.w_q, in.w_k, in.w_v, in.a_log, in.dt_bias, in.state_in,
            H, D, q_scale, eps, lb, true, true, true);
        mx::eval({fus.o_f32, fus.state_out, fus.next_cq, fus.next_ck, fus.next_cv});
        mx::synchronize();
        check(kda_qkd_vfuse_dispatch_count() == qkd_before + (is_prefill ? 1u : 0u),
              "qNaN pool qkd_vfuse dispatch mismatch T=" + std::to_string(T));
        check(kda_stock_fused_dispatch_count() == stock_before + (!is_prefill ? 1u : 0u),
              "qNaN pool stock_fused dispatch mismatch T=" + std::to_string(T));
        check(poisoned.contains(reinterpret_cast<uintptr_t>(fus.o_f32.data<void>())),
              "qNaN pool test o_f32 did not reuse a freed poisoned buffer T=" + std::to_string(T));
        check(mx::all(mx::isfinite(fus.o_f32)).item<bool>(),
              "qNaN pool test o_f32 must be finite T=" + std::to_string(T));
        check(bits_equal(fus.o_f32, y_ref),
              "qNaN pool test o_f32 0-ULP mismatch T=" + std::to_string(T));
        check(bits_equal(fus.state_out, s_ref),
              "qNaN pool test state_out 0-ULP mismatch T=" + std::to_string(T));
    }

    // 7. Deterministic single-CB MLX peak memory reduction assertion (T=64, H=32, 2 layers in 1 CB).
    {
        constexpr int T = 64;
        constexpr int H = 32;
        constexpr int layers = 2;
        auto in = make_case(T, H);
        Array g_raw = rand_bf16({T, H * D}, rng, 1.0f);
        Array o_norm = rand_bf16({D}, rng, 1.0f);
        mx::eval({g_raw, o_norm});
        mx::synchronize();

        auto run_stock_cb = [&]() {
            std::vector<Array> roots;
            roots.reserve(layers * 4 + 1);
            Array cur_q = in.q_raw;
            for (int l = 0; l < layers; ++l) {
                KdaPreworkResult pre = vf_bailing_kda_prework_metal(
                    cur_q, in.k_raw, in.v_raw, in.f_raw, in.b_raw,
                    in.conv_q, in.conv_k, in.conv_v,
                    in.w_q, in.w_k, in.w_v, in.a_log, in.dt_bias,
                    H, D, q_scale, eps, lb, true);
                auto [o_f32, next_rec] = vf_bailing_kda_recurrence_metal(
                    pre.q_h, pre.k_h, pre.v_h, pre.g_log, pre.beta, in.state_in, true, true);
                cur_q = vf_bailing_kda_output_gate_metal(o_f32, g_raw, o_norm, H, D, eps);
                roots.push_back(next_rec);
                roots.push_back(pre.next_cq);
                roots.push_back(pre.next_ck);
                roots.push_back(pre.next_cv);
            }
            roots.push_back(cur_q);
            mx::eval(roots);
        };

        auto run_fused_cb = [&]() {
            std::vector<Array> roots;
            roots.reserve(layers * 4 + 1);
            Array cur_q = in.q_raw;
            for (int l = 0; l < layers; ++l) {
                KdaFusedResult fus = vf_bailing_kda_fused_metal(
                    cur_q, in.k_raw, in.v_raw, in.f_raw, in.b_raw,
                    in.conv_q, in.conv_k, in.conv_v,
                    in.w_q, in.w_k, in.w_v, in.a_log, in.dt_bias, in.state_in,
                    H, D, q_scale, eps, lb, true, true, true);
                cur_q = vf_bailing_kda_output_gate_metal(fus.o_f32, g_raw, o_norm, H, D, eps);
                roots.push_back(fus.state_out);
                roots.push_back(fus.next_cq);
                roots.push_back(fus.next_ck);
                roots.push_back(fus.next_cv);
            }
            roots.push_back(cur_q);
            mx::eval(roots);
        };

        // Warmup once so shader compilation does not affect peak readings.
        run_stock_cb();
        mx::synchronize();
        run_fused_cb();
        mx::synchronize();

        auto measure_delta = [](auto&& fn) -> size_t {
            mx::synchronize();
            mx::clear_cache();
            const size_t active = mx::get_active_memory();
            mx::reset_peak_memory();
            fn();
            mx::synchronize();
            const size_t peak = mx::get_peak_memory();
            return peak > active ? (peak - active) : 0;
        };

        const size_t stock_delta = measure_delta(run_stock_cb);
        const size_t fused_delta = measure_delta(run_fused_cb);
        // Each layer drops 1 MiB of FP32 v_out at T=64 (2 MiB total across 2 layers).
        check(stock_delta > fused_delta && (stock_delta - fused_delta) >= 1536u * 1024u,
              "single-CB peak reduction below expected floor: stock=" +
                  std::to_string(stock_delta) + " fused=" + std::to_string(fused_delta));
    }

    std::cout << "PASS test_kda_fused_prework_recurrence_parity\n";
}

void test_bailing_fused_ops_parity() {
    if (mx::default_device() != mx::Device::gpu) {
        std::cout << "SKIP test_bailing_fused_ops_parity (CPU device)\n";
        return;
    }

    struct ScopedFusedOpsEnv {
        bool had_env = false;
        std::string prev_val;
        mx::Device prev_dev = mx::default_device();

        ScopedFusedOpsEnv() {
            if (const char* v = std::getenv("VESPERFORGE_BAILING_FUSED_OPS")) {
                had_env = true;
                prev_val = v;
            }
        }
        ~ScopedFusedOpsEnv() {
            if (had_env) {
                setenv("VESPERFORGE_BAILING_FUSED_OPS", prev_val.c_str(), 1);
            } else {
                unsetenv("VESPERFORGE_BAILING_FUSED_OPS");
            }
            mx::set_default_device(prev_dev);
        }
        void set(const char* val) {
            if (val == nullptr) {
                unsetenv("VESPERFORGE_BAILING_FUSED_OPS");
            } else {
                setenv("VESPERFORGE_BAILING_FUSED_OPS", val, 1);
            }
        }
    } env_guard;

    auto exact_memcmp = [](const Array& a, const Array& b) -> bool {
        Array ac = mx::contiguous(a);
        Array bc = mx::contiguous(b);
        mx::eval({ac, bc});
        if (ac.shape() != bc.shape() || ac.dtype() != bc.dtype() || ac.nbytes() != bc.nbytes()) {
            return false;
        }
        if (ac.nbytes() == 0) {
            return true;
        }
        return std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
    };

    std::mt19937 rng(1024);

    // 1. RMSNorm and fused residual + RMSNorm across production widths, partial SG,
    //    unaligned/mid-band fallbacks, decode rows < 4, empty rows, and signed zero.
    {
        constexpr float eps = 1e-6f;
        const std::array<std::pair<int, uint64_t>, 11> dim_cases = {{
            {64, 0u}, {128, 2u}, {130, 0u}, {132, 2u}, {512, 2u},
            {768, 0u}, {1028, 2u}, {1536, 2u}, {2560, 2u}, {2564, 2u}, {4096, 2u},
        }};
        for (const auto& [d, expected_dispatches] : dim_cases) {
            Array a = rand_bf16({17, d}, rng, 1.5f);
            Array b = rand_bf16({17, d}, rng, 1.5f);
            Array w = rand_bf16({d}, rng, 1.0f);
            mx::eval({a, b, w});

            env_guard.set("0");
            const uint64_t off_before = bailing_fused_norm_dispatch_count();
            Array r_ref = rms_norm(a, w, eps);
            auto [h_ref, n_ref] = residual_rms_norm(a, b, w, eps);
            mx::eval({r_ref, h_ref, n_ref});
            check(bailing_fused_norm_dispatch_count() == off_before,
                  "VESPERFORGE_BAILING_FUSED_OPS=0 must not dispatch fused norm D=" + std::to_string(d));

            env_guard.set("1");
            const uint64_t on_before = bailing_fused_norm_dispatch_count();
            Array r_fus = rms_norm(a, w, eps);
            auto [h_fus, n_fus] = residual_rms_norm(a, b, w, eps);
            mx::eval({r_fus, h_fus, n_fus});
            const uint64_t on_delta = bailing_fused_norm_dispatch_count() - on_before;
            check(on_delta == expected_dispatches,
                  "fused norm dispatch count mismatch D=" + std::to_string(d));
            check(mx::all(mx::isfinite(r_fus)).item<bool>() &&
                  mx::all(mx::isfinite(h_fus)).item<bool>() &&
                  mx::all(mx::isfinite(n_fus)).item<bool>(),
                  "fused norm outputs must be finite D=" + std::to_string(d));
            check(exact_memcmp(r_fus, r_ref), "rms_norm 0-ULP mismatch D=" + std::to_string(d));
            check(exact_memcmp(h_fus, h_ref), "residual_rms_norm h_out 0-ULP mismatch D=" + std::to_string(d));
            check(exact_memcmp(n_fus, n_ref), "residual_rms_norm norm_out 0-ULP mismatch D=" + std::to_string(d));
        }

        // Production decode shapes with rows < 4 (and 5) across multi-SG widths.
        for (int rows : std::array<int, 4>{1, 2, 3, 5}) {
            for (int d : std::array<int, 3>{1536, 2560, 4096}) {
                Array a = rand_bf16({rows, d}, rng, 1.5f);
                Array b = rand_bf16({rows, d}, rng, 1.5f);
                Array w = rand_bf16({d}, rng, 1.0f);
                mx::eval({a, b, w});

                env_guard.set("0");
                Array r_ref = rms_norm(a, w, eps);
                auto [h_ref, n_ref] = residual_rms_norm(a, b, w, eps);
                mx::eval({r_ref, h_ref, n_ref});

                env_guard.set("1");
                const uint64_t on_before = bailing_fused_norm_dispatch_count();
                Array r_fus = rms_norm(a, w, eps);
                auto [h_fus, n_fus] = residual_rms_norm(a, b, w, eps);
                mx::eval({r_fus, h_fus, n_fus});
                check(bailing_fused_norm_dispatch_count() - on_before == 2u,
                      "decode fused norm dispatch mismatch rows=" + std::to_string(rows) +
                          " D=" + std::to_string(d));
                check(exact_memcmp(r_fus, r_ref) && exact_memcmp(h_fus, h_ref) &&
                      exact_memcmp(n_fus, n_ref),
                      "decode fused norm 0-ULP mismatch rows=" + std::to_string(rows) +
                          " D=" + std::to_string(d));
            }
        }

        // Empty rows and signed zero edge cases.
        env_guard.set("1");
        Array empty_x = mx::zeros({0, 512}, mx::bfloat16);
        Array w512 = rand_bf16({512}, rng, 1.0f);
        const uint64_t empty_before = bailing_fused_norm_dispatch_count();
        Array empty_r = rms_norm(empty_x, w512, eps);
        auto [empty_h, empty_n] = residual_rms_norm(empty_x, empty_x, w512, eps);
        mx::eval({empty_r, empty_h, empty_n});
        check(bailing_fused_norm_dispatch_count() == empty_before,
              "rows==0 must not dispatch fused norm");
        check(empty_r.shape(0) == 0 && empty_h.shape(0) == 0 && empty_n.shape(0) == 0,
              "rows==0 must keep empty shape");

        std::vector<float> sz_a(4 * 132, 0.0f);
        std::vector<float> sz_b(4 * 132, -0.0f);
        for (size_t i = 0; i < sz_a.size(); i += 2) {
            sz_a[i] = -0.0f;
            sz_b[i] = -0.0f;
        }
        Array za = mx::astype(Array(sz_a.data(), {4, 132}, mx::float32), mx::bfloat16);
        Array zb = mx::astype(Array(sz_b.data(), {4, 132}, mx::float32), mx::bfloat16);
        Array zw = rand_bf16({132}, rng, 1.0f);
        env_guard.set("0");
        auto [zh_ref, zn_ref] = residual_rms_norm(za, zb, zw, eps);
        env_guard.set("1");
        auto [zh_fus, zn_fus] = residual_rms_norm(za, zb, zw, eps);
        check(exact_memcmp(zh_fus, zh_ref) && exact_memcmp(zn_fus, zn_ref),
              "residual_rms_norm signed-zero 0-ULP mismatch");
    }

    // 2. ClipSwiGLU across L = 0, 4, 5, 7, 10, unaligned fallback, signed zero,
    //    and Inf/qNaN/non-finite limit propagation.
    {
        const std::array<float, 5> limits = {0.0f, 4.0f, 5.0f, 7.0f, 10.0f};
        const std::array<std::pair<int, uint64_t>, 3> col_cases = {{
            {130, 0u}, {768, 1u}, {6144, 1u},
        }};
        for (float lim : limits) {
            for (const auto& [cols, expected_dispatches] : col_cases) {
                Array g = rand_bf16({11, cols}, rng, 8.0f);
                Array u = rand_bf16({11, cols}, rng, 8.0f);
                mx::eval({g, u});

                env_guard.set("0");
                const uint64_t off_before = bailing_clip_swiglu_dispatch_count();
                Array ref = clip_swiglu(g, u, lim);
                mx::eval(ref);
                check(bailing_clip_swiglu_dispatch_count() == off_before,
                      "VESPERFORGE_BAILING_FUSED_OPS=0 must not dispatch clip_swiglu");

                env_guard.set("1");
                const uint64_t on_before = bailing_clip_swiglu_dispatch_count();
                Array fus = clip_swiglu(g, u, lim);
                mx::eval(fus);
                check(bailing_clip_swiglu_dispatch_count() - on_before == expected_dispatches,
                      "clip_swiglu dispatch count mismatch cols=" + std::to_string(cols));
                check(mx::all(mx::isfinite(fus)).item<bool>(), "clip_swiglu must be finite");
                check(exact_memcmp(fus, ref),
                      "clip_swiglu 0-ULP mismatch L=" + std::to_string(lim));
            }
        }
        std::vector<float> zg_f(8 * 16, -0.0f);
        std::vector<float> zu_f(8 * 16, 0.0f);
        Array zg = mx::astype(Array(zg_f.data(), {8, 16}, mx::float32), mx::bfloat16);
        Array zu = mx::astype(Array(zu_f.data(), {8, 16}, mx::float32), mx::bfloat16);
        env_guard.set("0");
        Array z_ref = clip_swiglu(zg, zu, 7.0f);
        env_guard.set("1");
        Array z_fus = clip_swiglu(zg, zu, 7.0f);
        check(exact_memcmp(z_fus, z_ref), "clip_swiglu signed-zero 0-ULP mismatch");

        // NaN, +/-Inf, boundary values, and non-finite limits must match MLX propagation.
        const float inf = std::numeric_limits<float>::infinity();
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const std::array<float, 8> g_edge = {-inf, inf, qnan, -4.0f, 0.0f, 4.0f, 10.0f, -10.0f};
        const std::array<float, 8> u_edge = {1.0f, 1.0f, 1.0f, qnan, -inf, inf, 4.0f, -4.0f};
        Array ge = mx::astype(Array(g_edge.data(), {1, 8}, mx::float32), mx::bfloat16);
        Array ue = mx::astype(Array(u_edge.data(), {1, 8}, mx::float32), mx::bfloat16);
        for (float lim : std::array<float, 4>{4.0f, inf, -inf, qnan}) {
            env_guard.set("0");
            Array e_ref = clip_swiglu(ge, ue, lim);
            env_guard.set("1");
            const uint64_t on_before = bailing_clip_swiglu_dispatch_count();
            Array e_fus = clip_swiglu(ge, ue, lim);
            mx::eval({e_ref, e_fus});
            check(bailing_clip_swiglu_dispatch_count() == on_before + 1u,
                  "clip_swiglu edge case must dispatch fused kernel");
            check(exact_memcmp(e_fus, e_ref), "clip_swiglu NaN/Inf/limit propagation mismatch");
        }
    }

    // 3. Interleaved YaRN RoPE (both layouts, including 1M start_pos) and Flash-MLA
    //    post-op (including broadcast fallback guard).
    {
        auto air_cfg = BailingV3Config::ling32_air();
        Array q_pe = rand_bf16({19, 8, 64}, rng, 2.0f);
        Array k_pe = rand_bf16({19, 64}, rng, 2.0f);
        mx::eval({q_pe, k_pe});

        for (int start_pos : std::array<int, 2>{137, 1000000}) {
            env_guard.set("0");
            const uint64_t off_before = bailing_yarn_rope_dispatch_count();
            Array q_ref = apply_interleaved_yarn_rope(q_pe, start_pos, air_cfg, false);
            Array qt_ref = apply_interleaved_yarn_rope(q_pe, start_pos, air_cfg, true);
            Array k_ref = apply_interleaved_yarn_rope(k_pe, start_pos, air_cfg, false);
            mx::eval({q_ref, qt_ref, k_ref});
            check(bailing_yarn_rope_dispatch_count() == off_before,
                  "VESPERFORGE_BAILING_FUSED_OPS=0 must not dispatch yarn_rope");

            env_guard.set("1");
            const uint64_t on_before = bailing_yarn_rope_dispatch_count();
            Array q_fus = apply_interleaved_yarn_rope(q_pe, start_pos, air_cfg, false);
            Array qt_fus = apply_interleaved_yarn_rope(q_pe, start_pos, air_cfg, true);
            Array k_fus = apply_interleaved_yarn_rope(k_pe, start_pos, air_cfg, false);
            mx::eval({q_fus, qt_fus, k_fus});
            check(bailing_yarn_rope_dispatch_count() - on_before == 3u,
                  "yarn_rope dispatch count mismatch start_pos=" + std::to_string(start_pos));
            check(exact_memcmp(q_fus, q_ref) && exact_memcmp(qt_fus, qt_ref) &&
                  exact_memcmp(k_fus, k_ref),
                  "yarn_rope 0-ULP mismatch start_pos=" + std::to_string(start_pos));
        }

        // Flash-MLA post-op including l == 0.0f guard and broadcast shape fallback.
        Array o_run = rand_f32({8, 17, 128}, rng, 2.0f);
        std::vector<float> l_vals(8 * 17, 1.75f);
        l_vals[0] = 0.0f;
        l_vals[33] = -0.0f;
        Array l_run(l_vals.data(), {8, 17}, mx::float32);
        Array g_gate = rand_f32({17, 8}, rng, 1.0f);
        mx::eval({o_run, l_run, g_gate});

        env_guard.set("0");
        const uint64_t post_off_before = bailing_mla_flash_post_dispatch_count();
        Array post_ref = mla_flash_post(o_run, l_run, g_gate);
        mx::eval(post_ref);
        check(bailing_mla_flash_post_dispatch_count() == post_off_before,
              "VESPERFORGE_BAILING_FUSED_OPS=0 must not dispatch mla_flash_post");

        env_guard.set("1");
        const uint64_t post_before = bailing_mla_flash_post_dispatch_count();
        Array post_fus = mla_flash_post(o_run, l_run, g_gate);
        mx::eval(post_fus);
        check(bailing_mla_flash_post_dispatch_count() == post_before + 1u,
              "mla_flash_post dispatch count mismatch");
        check(mx::all(mx::isfinite(post_fus)).item<bool>(), "mla_flash_post must be finite");
        check(exact_memcmp(post_fus, post_ref), "mla_flash_post 0-ULP mismatch");

        // Broadcast g_gate [1, H] and broadcast l_run [1, M] must fall back to stock.
        Array g_bcast = rand_f32({1, 8}, rng, 1.0f);
        Array l_bcast = rand_f32({1, 17}, rng, 1.0f) + Array(2.0f);
        env_guard.set("0");
        Array gb_ref = mla_flash_post(o_run, l_run, g_bcast);
        Array lb_ref = mla_flash_post(o_run, l_bcast, g_gate);
        env_guard.set("1");
        const uint64_t bc_before = bailing_mla_flash_post_dispatch_count();
        Array gb_fus = mla_flash_post(o_run, l_run, g_bcast);
        Array lb_fus = mla_flash_post(o_run, l_bcast, g_gate);
        mx::eval({gb_ref, lb_ref, gb_fus, lb_fus});
        check(bailing_mla_flash_post_dispatch_count() == bc_before,
              "mla_flash_post broadcast shapes must fall back to stock");
        check(exact_memcmp(gb_fus, gb_ref) && exact_memcmp(lb_fus, lb_ref),
              "mla_flash_post broadcast fallback 0-ULP mismatch");
    }

    // 4. MoE weighted sum + shared expert add + BF16 cast, plus small fallback.
    {
        Array r_down = rand_bf16({13, 8, 2560}, rng, 1.5f);
        Array weights = rand_f32({13, 8}, rng, 0.5f);
        Array s_down = rand_f32({13, 2560}, rng, 1.5f);
        mx::eval({r_down, weights, s_down});

        env_guard.set("0");
        const uint64_t off_before = bailing_moe_wsum_add_dispatch_count();
        Array ref = moe_weighted_sum_add(r_down, weights, s_down);
        mx::eval(ref);
        check(bailing_moe_wsum_add_dispatch_count() == off_before,
              "VESPERFORGE_BAILING_FUSED_OPS=0 must not dispatch moe_wsum_add");

        env_guard.set("1");
        const uint64_t on_before = bailing_moe_wsum_add_dispatch_count();
        Array fus = moe_weighted_sum_add(r_down, weights, s_down);
        mx::eval(fus);
        check(bailing_moe_wsum_add_dispatch_count() == on_before + 1u,
              "moe_wsum_add dispatch count mismatch");
        check(mx::all(mx::isfinite(fus)).item<bool>(), "moe_wsum_add must be finite");
        check(exact_memcmp(fus, ref), "moe_wsum_add 0-ULP mismatch");

        // Small w_elems < 8 must safely fall back.
        Array r_sm = rand_bf16({1, 2, 16}, rng, 1.0f);
        Array w_sm = rand_f32({1, 2}, rng, 0.5f);
        Array s_sm = rand_f32({1, 16}, rng, 1.0f);
        const uint64_t sm_before = bailing_moe_wsum_add_dispatch_count();
        Array sm_out = moe_weighted_sum_add(r_sm, w_sm, s_sm);
        mx::eval(sm_out);
        check(bailing_moe_wsum_add_dispatch_count() == sm_before,
              "moe_wsum_add small w_elems < 8 must fall back");
    }

    // 5. qNaN-poisoned recycled Metal buffer pool reuse check (zero reinterpret_cast).
    {
        env_guard.set("1");
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        Array a = rand_bf16({32, 2560}, rng, 1.0f);
        Array b = rand_bf16({32, 2560}, rng, 1.0f);
        Array w = rand_bf16({2560}, rng, 1.0f);
        Array g = rand_bf16({32, 768}, rng, 3.0f);
        Array u = rand_bf16({32, 768}, rng, 3.0f);
        Array r_d = rand_bf16({32, 8, 2560}, rng, 1.0f);
        Array r_w = rand_f32({32, 8}, rng, 0.5f);
        Array s_d = rand_f32({32, 2560}, rng, 1.0f);
        mx::eval({a, b, w, g, u, r_d, r_w, s_d});

        env_guard.set("0");
        auto [h_ref, n_ref] = residual_rms_norm(a, b, w, 1e-6f);
        Array sw_ref = clip_swiglu(g, u, 7.0f);
        Array moe_ref = moe_weighted_sum_add(r_d, r_w, s_d);
        mx::eval({h_ref, n_ref, sw_ref, moe_ref});

        // Drop cached buffers from earlier tests before seeding the poisoned pool.
        mx::synchronize();
        mx::clear_cache();
        std::set<const void*> poisoned;
        {
            std::vector<Array> trash;
            for (int i = 0; i < 6; ++i) {
                trash.push_back(mx::full({32, 2560}, qnan, mx::bfloat16));
                trash.push_back(mx::full({32, 768}, qnan, mx::bfloat16));
            }
            mx::eval(trash);
            mx::synchronize();
            for (const auto& t : trash) {
                poisoned.insert(t.data<void>());
            }
        }

        env_guard.set("1");
        auto [h_fus, n_fus] = residual_rms_norm(a, b, w, 1e-6f);
        Array sw_fus = clip_swiglu(g, u, 7.0f);
        Array moe_fus = moe_weighted_sum_add(r_d, r_w, s_d);
        mx::eval({h_fus, n_fus, sw_fus, moe_fus});
        mx::synchronize();
        check(poisoned.contains(h_fus.data<void>()) || poisoned.contains(n_fus.data<void>()),
              "qNaN pool residual_rms_norm did not reuse a freed poisoned buffer");
        check(poisoned.contains(sw_fus.data<void>()),
              "qNaN pool clip_swiglu did not reuse a freed poisoned buffer");
        check(poisoned.contains(moe_fus.data<void>()),
              "qNaN pool moe_wsum_add did not reuse a freed poisoned buffer");
        check(mx::all(mx::isfinite(h_fus)).item<bool>() &&
              mx::all(mx::isfinite(n_fus)).item<bool>() &&
              mx::all(mx::isfinite(sw_fus)).item<bool>() &&
              mx::all(mx::isfinite(moe_fus)).item<bool>(),
              "qNaN pool fused outputs must be finite");
        check(exact_memcmp(h_fus, h_ref) && exact_memcmp(n_fus, n_ref) &&
              exact_memcmp(sw_fus, sw_ref) && exact_memcmp(moe_fus, moe_ref),
              "qNaN pool fused outputs 0-ULP mismatch");
    }

    // 6. Full synthetic Ling-3.2-air and Ling-3.2-flash trunk + MTP parity
    //    (prefill + decode + MTP draft + MTP verify), verifying all 5 dispatch counters.
    for (int variant = 0; variant < 2; ++variant) {
        auto cfg = (variant == 0) ? BailingV3Config::mini_air() : BailingV3Config::mini_flash();
        cfg.num_nextn_layers = 1;
        cfg.qk_nope_dim = 128;
        cfg.qk_rope_dim = 64;
        cfg.v_head_dim = 128;
        cfg.head_dim = 128;
        cfg.kv_lora_rank = 64;
        cfg.num_heads = 4;
        cfg.hidden_size = 512;
        cfg.dense_inter_size = 512;
        cfg.moe_inter_size = 128;
        cfg.num_experts = 16;
        cfg.n_group = 4;
        cfg.topk_group = 2;
        cfg.top_k = 4;
        if (variant == 1) {
            cfg.q_lora_rank = 128;
        }
        auto model = build_synth_model(cfg, 1025u + static_cast<uint32_t>(variant), false);
        std::vector<int32_t> prompt(16);
        for (int i = 0; i < 16; ++i) {
            prompt[static_cast<size_t>(i)] = (i * 7 + 3 + variant) % cfg.vocab_size;
        }

        auto run_full = [&](const char* env_val, bool expect_dispatches) {
            env_guard.set(env_val);
            const uint64_t n0 = bailing_fused_norm_dispatch_count();
            const uint64_t c0 = bailing_clip_swiglu_dispatch_count();
            const uint64_t r0 = bailing_yarn_rope_dispatch_count();
            const uint64_t p0 = bailing_mla_flash_post_dispatch_count();
            const uint64_t e0 = bailing_moe_wsum_add_dispatch_count();
            const uint64_t f0 = bailing_moe_wsum_add_res_rms_norm_dispatch_count();

            BailingSession sess(cfg, LatentKvMode::bf16);
            sess.mtp_enabled = true;
            Array pre_logits = forward_prefill(model, sess, prompt, vf::precision::c_bailing_prefill, true);
            const int32_t tok0 = static_cast<int32_t>(
                mx::argmax(mx::slice(pre_logits, {15, 0}, {16, cfg.vocab_size}), -1).item<uint32_t>());
            std::vector<BailingSession*> one_lane{&sess};
            const std::array<int32_t, 1> dec_tok{tok0};
            Array dec_logits = forward_decode_batch(model, one_lane, dec_tok, vf::precision::exact);
            const int32_t tok1 = static_cast<int32_t>(mx::argmax(dec_logits, -1).item<uint32_t>());
            auto draft = forward_mtp_draft(model, sess, sess.last_hidden(), tok1, sess.position() - 1,
                                           vf::precision::exact);
            const std::array<int32_t, 2> pair = {tok1, draft.draft_token};
            auto verify = forward_mtp_verify(model, sess, pair, vf::precision::exact);

            const uint64_t dn = bailing_fused_norm_dispatch_count() - n0;
            const uint64_t dc = bailing_clip_swiglu_dispatch_count() - c0;
            const uint64_t dr = bailing_yarn_rope_dispatch_count() - r0;
            const uint64_t dp = bailing_mla_flash_post_dispatch_count() - p0;
            const uint64_t de = bailing_moe_wsum_add_dispatch_count() - e0;
            const uint64_t df = bailing_moe_wsum_add_res_rms_norm_dispatch_count() - f0;
            if (expect_dispatches) {
                check(dn > 0 && dc > 0 && dr > 0 && dp > 0 && df > 0,
                      "full trunk fused run must dispatch all fused kernel counters");
            } else {
                check(dn == 0 && dc == 0 && dr == 0 && dp == 0 && de == 0 && df == 0,
                      "full trunk disabled run must dispatch 0 fused kernels");
            }
            return std::tuple{pre_logits, dec_logits, draft.draft_token, verify.emitted, sess.last_hidden()};
        };

        auto [pre_ref, dec_ref, dr_ref, em_ref, lh_ref] = run_full("0", false);
        auto [pre_fus, dec_fus, dr_fus, em_fus, lh_fus] = run_full("1", true);

        check(mx::all(mx::isfinite(pre_fus)).item<bool>() &&
              mx::all(mx::isfinite(dec_fus)).item<bool>() &&
              mx::all(mx::isfinite(lh_fus)).item<bool>(),
              "full trunk fused outputs must be finite");
        check(exact_memcmp(pre_fus, pre_ref),
              "full trunk prefill logits 0-ULP mismatch variant=" + std::to_string(variant));
        check(exact_memcmp(dec_fus, dec_ref), "full trunk decode logits 0-ULP mismatch");
        check(exact_memcmp(lh_fus, lh_ref), "full trunk last_hidden 0-ULP mismatch");
        check(dr_fus == dr_ref && em_fus == em_ref, "full trunk MTP draft/verify mismatch");
    }

    // 7. CPU default device must fall back cleanly with 0 fused Metal dispatches.
    {
        env_guard.set("1");
        mx::set_default_device(mx::Device::cpu);
        const uint64_t n0 = bailing_fused_norm_dispatch_count();
        const uint64_t c0 = bailing_clip_swiglu_dispatch_count();
        const uint64_t r0 = bailing_yarn_rope_dispatch_count();
        const uint64_t p0 = bailing_mla_flash_post_dispatch_count();
        const uint64_t e0 = bailing_moe_wsum_add_dispatch_count();
        const uint64_t f0 = bailing_moe_wsum_add_res_rms_norm_dispatch_count();

        Array x = rand_bf16({4, 512}, rng, 1.0f);
        Array w = rand_bf16({512}, rng, 1.0f);
        Array rn = rms_norm(x, w, 1e-6f);
        auto [rh, rno] = residual_rms_norm(x, x, w, 1e-6f);
        Array sw = clip_swiglu(x, x, 7.0f);
        Array qp = rand_bf16({4, 4, 64}, rng, 1.0f);
        Array qr = apply_interleaved_yarn_rope(qp, 10, BailingV3Config::ling32_air(), true);
        Array o_c = rand_f32({4, 4, 128}, rng, 1.0f);
        Array l_c = mx::full({4, 4}, 2.0f, mx::float32);
        Array g_c = rand_f32({4, 4}, rng, 1.0f);
        Array po = mla_flash_post(o_c, l_c, g_c);
        Array rd = rand_bf16({4, 4, 512}, rng, 1.0f);
        Array rw = rand_f32({4, 4}, rng, 0.5f);
        Array sd = rand_f32({4, 512}, rng, 1.0f);
        Array mo = moe_weighted_sum_add(rd, rw, sd);
        auto [mh, mn] = moe_wsum_add_residual_rms_norm(x, rd, rw, sd, w, 1e-6f);
        mx::eval({rn, rh, rno, sw, qr, po, mo, mh, mn});

        check(bailing_fused_norm_dispatch_count() == n0 &&
              bailing_clip_swiglu_dispatch_count() == c0 &&
              bailing_yarn_rope_dispatch_count() == r0 &&
              bailing_mla_flash_post_dispatch_count() == p0 &&
              bailing_moe_wsum_add_dispatch_count() == e0 &&
              bailing_moe_wsum_add_res_rms_norm_dispatch_count() == f0,
              "CPU device must dispatch 0 fused Metal kernels");
        check(mx::all(mx::isfinite(rn)).item<bool>() &&
              mx::all(mx::isfinite(rno)).item<bool>() &&
              mx::all(mx::isfinite(sw)).item<bool>() &&
              mx::all(mx::isfinite(qr)).item<bool>() &&
              mx::all(mx::isfinite(po)).item<bool>() &&
              mx::all(mx::isfinite(mo)).item<bool>(),
              "CPU fallback outputs must be finite");
        mx::set_default_device(env_guard.prev_dev);
    }

    std::cout << "PASS test_bailing_fused_ops_parity\n";
}

struct ScopedEnv {
    const char* name;
    bool had = false;
    std::string old_val;
    mx::Device prev_dev;
    explicit ScopedEnv(const char* k) : name(k), prev_dev(mx::default_device()) {
        if (const char* v = std::getenv(name)) {
            had = true;
            old_val = v;
        }
    }
    void set(const char* v) { setenv(name, v, 1); }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;
    ~ScopedEnv() {
        mx::set_default_device(prev_dev);
        if (had) {
            setenv(name, old_val.c_str(), 1);
        } else {
            unsetenv(name);
        }
    }
};

void test_packed_lm_head() {
    if (mx::default_device() != mx::Device::gpu) return;
    ScopedEnv env("VESPERFORGE_PACKED_HEAD");
    ScopedEnv shared_env("VESPERFORGE_DSV41_PACKED_HEAD");
    shared_env.set("1");
    auto cfg = BailingV3Config::mini_air();
    cfg.vocab_size = 96;
    cfg.hidden_size = 128;
    const int32_t dims[]{cfg.vocab_size, cfg.hidden_size};
    std::vector<uint16_t> weights(size_t(dims[0]) * dims[1]);
    for (size_t i = 0; i < weights.size(); ++i) {
        weights[i] = uint16_t(0x3e00u | (i % 127) | (i % 3 == 0 ? 0x8000u : 0u));
    }
    weights[129] = 0x0001;
    weights[983] = 0x8000;
    const TensorView view{weights.data(), weights.size() * sizeof(uint16_t), dims, 2, 0};
    const auto load = [&](BailingModel& model) {
        load_tensor(model, -1, 0, "lm_head.weight", view, nullptr);
    };
    BailingModel stock(cfg), packed(cfg), tied(cfg), cpu(cfg);
    env.set("0");
    load(stock);
    check(std::holds_alternative<LinearWeight>(stock.lm_head), "ENV=0 keeps the stock head");
    env.set("1");
    load(packed);
    check(std::holds_alternative<PackedLmHead>(packed.lm_head), "eligible BF16 head packs at load");
    tied.tie_word_embeddings = true;
    load(tied);
    check(std::holds_alternative<LinearWeight>(tied.lm_head), "tied head stays stock");

    BailingModel q3(cfg);
    q3.mtp.emplace();
    q3.build_q3_draft_head = true;
    load(q3);
    const auto ref_q3 = make_q3_draft_head(std::get<LinearWeight>(stock.lm_head));
    check(std::holds_alternative<PackedLmHead>(q3.lm_head) && q3.draft_lm_head &&
          bits_equal(q3.draft_lm_head->weight, ref_q3.weight) &&
          bits_equal(q3.draft_lm_head->scales, ref_q3.scales) &&
          bits_equal(q3.draft_lm_head->biases, ref_q3.biases), "Q3 draft still derives from the original BF16 head");

    check(packed.weight_bytes() < stock.weight_bytes(), "packed head lowers resident bytes");
    check(compute_identity(packed, LatentKvMode::bf16).weight_digest ==
          compute_identity(stock, LatentKvMode::bf16).weight_digest, "packed and stock snapshots share identity");
    bool rejected = false;
    try {
        load(packed);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "duplicate packed head rejected");

    const auto& packed_weights = std::get<PackedLmHead>(packed.lm_head).weights;
    const auto& stock_weights = std::get<LinearWeight>(stock.lm_head).weight;
    check(bits_equal(dsv41::packed_head::unpack(packed_weights), stock_weights), "packed weights round trip bitwise");
    std::mt19937 rng(21812);
    for (int rows : {1, 2, 4, 5, 8, 12, 16, 24, 32}) {
        auto x = rand_bf16({rows, dims[1]}, rng);
        auto padded = mx::concatenate({mx::zeros({2}, mx::bfloat16), mx::reshape(x, {-1})});
        auto offset = mx::reshape(mx::slice(padded, {2}, {rows * dims[1] + 2}), x.shape());
        mx::eval(offset, padded);
        check(offset.offset() == 4, "packed head test uses a four-byte input offset");
        const auto ref = head_project(x, stock.lm_head, true);
        check(bits_equal(head_project(offset, packed.lm_head, true), ref),
              "offset packed exact head is FP32 and 0 ULP");
        if (rows >= 16 && mx::metal::is_nax_available()) {
            const auto auto_logits = head_project(offset, packed.lm_head, false);
            check(auto_logits.dtype() == mx::float32 &&
                  bits_equal(auto_logits, dsv41::packed_head::nax(packed_weights, x)),
                  "wide auto head uses NAX with FP32 output");
        }
    }
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    auto good = rand_bf16({16, dims[1]}, rng);
    auto poisoned = mx::concatenate({mx::full({1, dims[1]}, nan, mx::bfloat16),
                                      mx::full({1, dims[1]}, inf, mx::bfloat16),
                                      mx::full({1, dims[1]}, -inf, mx::bfloat16), good}, 0);
    for (const bool exact : {true, false}) {
        const auto logits = head_project(poisoned, packed.lm_head, exact);
        auto bad = mx::slice(logits, {0, 0}, {3, dims[0]});
        auto good_rows = mx::slice(logits, {3, 0}, {19, dims[0]});
        check(mx::all(mx::logical_not(mx::isfinite(bad))).item<bool>() &&
              bits_equal(good_rows, head_project(good, packed.lm_head, exact)),
              "packed head isolates qNaN and infinities by row");
    }

    mx::synchronize();
    mx::set_default_device(mx::Device::cpu);
    load(cpu);
    check(std::holds_alternative<LinearWeight>(cpu.lm_head), "CPU load keeps stock head");
    check(bits_equal(head_project(good, packed.lm_head, true), head_project(good, cpu.lm_head, true)),
          "packed head CPU fallback matches stock CPU projection");
    std::cout << "PASS test_packed_lm_head\n";
}

void test_streamed_packed_lm_head() {
    if (mx::default_device() != mx::Device::gpu) return;
    ScopedEnv pack("VESPERFORGE_PACKED_HEAD");
    ScopedEnv shared("VESPERFORGE_DSV41_PACKED_HEAD");
    pack.set("1");
    shared.set("1");

    auto cfg = BailingV3Config::mini_air();
    cfg.vocab_size = 8224;
    cfg.hidden_size = 384;
    const int32_t dims[]{cfg.vocab_size, cfg.hidden_size};
    std::vector<uint16_t> weights(size_t(dims[0]) * dims[1]);
    for (size_t i = 0; i < weights.size(); ++i) {
        weights[i] = uint16_t(0x3e00u | (i % 127) | (i % 3 == 0 ? 0x8000u : 0u));
    }
    weights[129] = 1;
    const std::unique_ptr<FILE, decltype(&std::fclose)> file(std::tmpfile(), std::fclose);
    check(bool(file), "create Bailing head fixture file");
    constexpr off_t offset = 37;
    const int fd = fileno(file.get());
    const auto bytes = weights.size() * sizeof(uint16_t);
    check(pwrite(fd, weights.data(), bytes, offset) == static_cast<ssize_t>(bytes), "write Bailing head");

    auto fixture = build_synth_model(cfg, 20619, false);
    fixture.lm_head = LinearWeight{};
    fixture.build_q3_draft_head = true;
    auto streamed = fixture;
    auto stock = fixture;
    pack.set("0");
    check(!try_load_packed_lm_head(stock, fd, offset), "Bailing control disables streamed packing");
    const TensorView view{weights.data(), bytes, dims, 2, 0};
    load_tensor(stock, -1, 0, "lm_head.weight", view, nullptr);
    finish_weights(stock, cfg.moe_inter_size);
    pack.set("1");
    check(try_load_packed_lm_head(streamed, fd, offset), "Bailing stream must pack head");
    finish_weights(streamed, cfg.moe_inter_size);
    check(streamed.draft_lm_head && stock.draft_lm_head &&
          bits_equal(streamed.draft_lm_head->weight, stock.draft_lm_head->weight) &&
          bits_equal(streamed.draft_lm_head->scales, stock.draft_lm_head->scales) &&
          bits_equal(streamed.draft_lm_head->biases, stock.draft_lm_head->biases),
          "streamed Q3 must match stock across both I/O and quantize tile boundaries");
    check(compute_identity(streamed, LatentKvMode::bf16).weight_digest ==
          compute_identity(stock, LatentKvMode::bf16).weight_digest, "streamed head snapshot digest");

    BailingSession live(cfg), control(cfg);
    live.mtp_enabled = control.mtp_enabled = true;
    const int32_t prompt[]{1, 7, 19, 33, 51};
    check(bits_equal(forward_prefill(streamed, live, prompt), forward_prefill(stock, control, prompt)),
          "streamed Bailing prefill logits");
    const int32_t next[]{42};
    std::vector<BailingSession*> live_lanes{&live}, control_lanes{&control};
    check(bits_equal(forward_decode_batch(streamed, live_lanes, next),
                     forward_decode_batch(stock, control_lanes, next)), "streamed Bailing decode logits");
    const auto draft_logits = [&](const BailingModel& model, const BailingSession& session) {
        const auto& mtp = *model.mtp;
        auto kv = session.mla_kv(cfg.num_hidden_layers);
        const int pos = session.position() - 1;
        if (kv.length() > pos) kv.truncate(pos);
        const auto x = mtp_embed_fuse(model.embedding_table(), next[0], session.last_hidden(), mtp, cfg);
        const auto u = rms_norm(x, mtp.input_layernorm, cfg.rms_norm_eps);
        const auto attn = mla_layer_forward(u, mtp.mla, kv, pos, cfg, true);
        const auto [h, v] = residual_rms_norm(x, attn, mtp.post_attention_layernorm, cfg.rms_norm_eps);
        const auto ff = moe_layer_forward(v, mtp.moe, cfg, cfg.num_hidden_layers, true);
        const auto normed = residual_rms_norm(h, ff, mtp.final_layernorm, cfg.rms_norm_eps).second;
        return draft_head_project(normed, model.lm_head, model.draft_lm_head);
    };
    check(bits_equal(draft_logits(streamed, live), draft_logits(stock, control)), "streamed Bailing MTP logits");
    const auto draft = forward_mtp_draft(streamed, live, live.last_hidden(), next[0], live.position() - 1);
    const auto ref = forward_mtp_draft(stock, control, control.last_hidden(), next[0], control.position() - 1);
    check(draft.draft_token == ref.draft_token, "streamed Bailing MTP token");

    const auto untouched = [](const BailingModel& model) {
        const auto* head = std::get_if<LinearWeight>(&model.lm_head);
        return head && head->weight.ndim() == 0 && !model.draft_lm_head;
    };
    shared.set("0");
    check(!try_load_packed_lm_head(fixture, fd, offset) && untouched(fixture), "shared control falls back");
    shared.set("1");
    fixture.tie_word_embeddings = true;
    check(!try_load_packed_lm_head(fixture, fd, offset) && untouched(fixture), "tied head falls back");
    fixture.tie_word_embeddings = false;
    const auto dense_fallback = [&](const std::vector<uint16_t>& expected, const char* label) {
        auto model = fixture;
        check(pwrite(fd, expected.data(), bytes, offset) == static_cast<ssize_t>(bytes), label);
        check(try_load_packed_lm_head(model, fd, offset), label);
        const auto* dense = std::get_if<LinearWeight>(&model.lm_head);
        check(dense && dense->weight.dtype() == mx::bfloat16 &&
              dense->weight.shape() == mx::Shape{dims[0], dims[1]} &&
              std::memcmp(dense->weight.data<uint16_t>(), expected.data(), bytes) == 0 &&
              !model.draft_lm_head, label);
        finish_weights(model, cfg.moe_inter_size);
        check(model.draft_lm_head.has_value(), "finish builds the draft from the dense head");
    };
    dense_fallback(std::vector<uint16_t>(weights.size(), 0), "zero head streams directly into dense storage");
    // A complete first tile produces Q3 rows before the second tile exceeds the rare limit.
    const auto later = size_t(dsv41::packed_head::kPackTileRows) * cfg.hidden_size;
    std::fill_n(weights.begin() + later, weights.size() / 1000 + 1, 0);
    dense_fallback(weights, "rare limit discards partial draft and streams exact dense weights");
    weights[later] = 0x7fc0;
    dense_fallback(weights, "nonfinite head streams its original BF16 bits");
    bool rejected = false;
    try {
        try_load_packed_lm_head(stock, fd, offset);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "finished Bailing model rejects another head");
    std::puts("PASS test_streamed_packed_lm_head (snapshot, Q3, prefill, decode and MTP bit-exact)");
}

void test_fp8_shared_swiglu() {
    if (mx::default_device() != mx::Device::gpu) return;
    ScopedEnv fused("VESPERFORGE_BAILING_FUSED_OPS");
    fused.set("1");
    std::mt19937 rng(147);
    constexpr int d = 2560;
    const float inf = std::numeric_limits<float>::infinity();
    const auto dispatched = [] { return bailing_fp8_swiglu_dispatches.load(std::memory_order_relaxed); };
    const auto same_bits = [](const Array& a, const Array& b) {
        mx::eval(a, b);
        return a.shape() == b.shape() && a.dtype() == b.dtype() &&
               std::memcmp(a.data<void>(), b.data<void>(), a.nbytes()) == 0;
    };
    const auto make_packed = [](int width, int input) {
        const int blocks = (input + kFp8BlockSize - 1) / kFp8BlockSize;
        std::vector<uint8_t> bytes(static_cast<size_t>(2 * width) * input);
        for (size_t i = 0; i < bytes.size(); ++i) {
            bytes[i] = static_cast<uint8_t>(0x30u + (i * 17u + i / 127u) % 16u);
        }
        return LinearWeight::make_fp8_block(
            Array(bytes.data(), {2 * width, input}),
            mx::full({2 * width / kFp8BlockSize, blocks}, 0.125f));
    };
    const LinearWeight empty;
    const std::array<const LinearWeight*, 2> parts{&empty, &empty};
    const auto baseline = [&](const Array& x, const LinearWeight& packed, float limit) {
        auto [gate, up] = project_fp8_parts(x, packed, parts, true);
        return clip_swiglu(gate, up, limit);
    };
    for (const int width : {768, 1280, 2048}) {
        const auto packed = make_packed(width, d);
        for (const int rows : {1, 2, 4, 8}) {
            const Array input = rand_bf16({rows, d}, rng, 1.0f);
            const Array storage = mx::concatenate(
                {mx::zeros({2}, mx::bfloat16), mx::reshape(input, {rows * d})});
            mx::eval(storage);
            const Array x = mx::reshape(mx::slice(storage, {2}, {2 + rows * d}), {rows, d});
            mx::eval(x);
            check(x.flags().row_contiguous && x.offset() == 4 &&
                      (reinterpret_cast<uintptr_t>(x.data<void>()) % 16) == 4,
                  "FP8 SwiGLU input must be a row-contiguous 4-byte offset view");
            for (const float limit : {0.0f, 5.0f, 7.0f, 10.0f}) {
                const auto before = dispatched();
                const Array actual = project_fp8_swiglu(x, packed, parts, limit, true);
                check(dispatched() == before + 1, "packed SwiGLU must dispatch");
                check(same_bits(actual, baseline(x, packed, limit)), "packed SwiGLU must be bit-exact");
            }
        }
    }

    const auto packed = make_packed(1280, d);
    const Array clean = rand_bf16({4, d}, rng, 1.0f);
    const float special[] = {std::numeric_limits<float>::quiet_NaN(), inf, -inf};
    const Array poisoned = mx::slice_update(clean, mx::astype(Array(special, {3, 1}), mx::bfloat16),
                                            {0, 0}, {3, 1});
    for (const float limit : {0.0f, 10.0f}) {
        const Array actual = project_fp8_swiglu(poisoned, packed, parts, limit, true);
        check(same_bits(actual, baseline(poisoned, packed, limit)),
              "packed SwiGLU must preserve NaN and signed infinity behavior");
        check(same_bits(mx::slice(actual, {3, 0}, {4, 1280}),
                        project_fp8_swiglu(mx::slice(clean, {3, 0}, {4, d}), packed, parts, limit, true)),
              "packed SwiGLU must isolate the clean row");
    }

    const auto before = dispatched();
    const auto too_wide = make_packed(2176, d);
    check(same_bits(project_fp8_swiglu(clean, too_wide, parts, 10.0f, true),
                    baseline(clean, too_wide, 10.0f)) && dispatched() == before,
          "packed SwiGLU must fall back above width 2048");
    fused.set("0");
    check(same_bits(project_fp8_swiglu(clean, packed, parts, 10.0f, true),
                    baseline(clean, packed, 10.0f)) && dispatched() == before,
          "packed SwiGLU must fall back with fused ops disabled");
    fused.set("1");
    mx::set_default_device(mx::Device::cpu);
    check(same_bits(project_fp8_swiglu(clean, packed, parts, 10.0f, true),
                    baseline(clean, packed, 10.0f)) && dispatched() == before,
          "packed SwiGLU must fall back on CPU");
    mx::set_default_device(mx::Device::gpu);

    BailingModel model(BailingV3Config::mini_air());
    model.layers.back().moe.emplace();
    model.layers.back().moe->shared_gate_up = make_packed(1280, model.config.hidden_size);
    const Array warm_input = mx::zeros({1, model.config.hidden_size}, mx::bfloat16);
    check(fp8_block_swiglu_supported(warm_input, model.layers.back().moe->shared_gate_up),
          "prewarm fixture must exercise the packed SwiGLU kernel");
    prewarm_decode(model);
    mx::synchronize();
    check(dispatched() == before, "prewarm must preserve the packed SwiGLU dispatch count");
    std::cout << "PASS test_fp8_shared_swiglu\n";
}

void test_yarn_rope_strided_zero_copy_parity() {
    if (mx::default_device() != mx::Device::gpu) {
        std::cout << "SKIP test_yarn_rope_strided_zero_copy_parity (non-GPU default device)\n";
        return;
    }
    std::mt19937 rng(20261224u);
    auto cfg = BailingV3Config::ling32_air();

    auto exact_memcmp = [](const Array& a_in, const Array& b_in) -> bool {
        Array a = mx::contiguous(a_in);
        Array b = mx::contiguous(b_in);
        mx::eval({a, b});
        if (a.shape() != b.shape() || a.dtype() != b.dtype() || a.nbytes() != b.nbytes()) {
            return false;
        }
        return a.nbytes() == 0 ||
               std::memcmp(a.data<void>(), b.data<void>(), a.nbytes()) == 0;
    };

    ScopedEnv env_guard("VESPERFORGE_BAILING_FUSED_OPS");

    // (a) Raw uint16_t bit-pattern extremes on non-contiguous q_pe [T, H, 64] from [T, H, 192].
    {
        constexpr int T = 4;
        constexpr int H = 4;
        constexpr int W = 192;
        std::vector<uint16_t> raw_bits(static_cast<size_t>(T * H * W), 0x3f80u);
        const std::array<uint16_t, 6> extremes{0x7f7fu, 0x8000u, 0x0001u, 0xff7fu, 0x7f80u, 0x7fc0u};
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < H; ++h) {
                const size_t base = (static_cast<size_t>(t) * H + h) * W + 128u;
                for (size_t i = 0; i < extremes.size(); ++i) {
                    raw_bits[base + i] = extremes[i];
                }
            }
        }
        Array full = mx::view(Array(raw_bits.data(), {T, H, W}, mx::uint16), mx::bfloat16);
        Array q_pe = mx::slice(full, {0, 0, 128}, {T, H, W});
        mx::eval(q_pe);
        check(!q_pe.flags().row_contiguous, "evaluated q_pe slice must remain non-contiguous");

        Array q_pe_u16 = mx::contiguous(mx::view(q_pe, mx::uint16));
        mx::eval(q_pe_u16);
        const uint16_t* u16_ptr = q_pe_u16.data<uint16_t>();
        check(u16_ptr[0] == 0x7f7fu && u16_ptr[1] == 0x8000u && u16_ptr[2] == 0x0001u,
              "raw uint16_t extremes readback must preserve 0x7f7f, -0.0, and 0x0001");

        Array q_pe_contig = mx::contiguous(q_pe);
        mx::eval(q_pe_contig);
        for (bool tr : std::array<bool, 2>{false, true}) {
            env_guard.set("0");
            Array ref = apply_interleaved_yarn_rope(q_pe_contig, 17, cfg, tr);
            env_guard.set("1");
            const uint64_t s0 = bailing_yarn_rope_strided_dispatch_count();
            Array got = apply_interleaved_yarn_rope(q_pe, 17, cfg, tr);
            mx::eval({ref, got});
            check(bailing_yarn_rope_strided_dispatch_count() == s0 + 1u,
                  "evaluated non-contiguous q_pe must hit strided yarn_rope kernel");
            check(exact_memcmp(got, ref), "strided yarn_rope extremes 0-ULP mismatch");
        }
    }

    // (b) 8-block qNaN physical poison pool address reuse verification.
    {
        constexpr int T = 64;
        constexpr int H = 8;
        constexpr int D = 64;
        Array full = rand_bf16({T, H, 192}, rng, 2.0f);
        Array q_pe = mx::slice(full, {0, 0, 128}, {T, H, 192});
        mx::eval(q_pe);

        env_guard.set("0");
        Array ref_tr = apply_interleaved_yarn_rope(q_pe, 128, cfg, true);
        mx::eval(ref_tr);

        mx::synchronize();
        mx::clear_cache();
        std::set<const void*> poisoned;
        {
            std::vector<Array> trash;
            trash.reserve(8);
            for (int i = 0; i < 8; ++i) {
                Array t = mx::view(mx::full({H, T, D}, uint16_t(0x7fc0u), mx::uint16), mx::bfloat16);
                mx::eval(t);
                poisoned.insert(t.data<void>());
                trash.push_back(std::move(t));
            }
        }
        mx::synchronize();

        env_guard.set("1");
        const uint64_t s0 = bailing_yarn_rope_strided_dispatch_count();
        Array got_tr = apply_interleaved_yarn_rope(q_pe, 128, cfg, true);
        mx::eval(got_tr);
        mx::synchronize();
        check(bailing_yarn_rope_strided_dispatch_count() == s0 + 1u,
              "qNaN pool strided yarn_rope must hit strided kernel");
        check(poisoned.contains(got_tr.data<void>()),
              "qNaN pool strided yarn_rope output must reuse a poisoned pool buffer");
        check(exact_memcmp(got_tr, ref_tr), "qNaN pool strided yarn_rope 0-ULP mismatch");
    }

    // (c) Lazy non-contiguous slices: q_pe [T, H, 64] from [T, H, 192] and stride {1, 2}.
    {
        constexpr int T = 32;
        constexpr int H = 8;
        Array q_full = rand_bf16({T, H, 192}, rng, 2.0f);
        Array k_wide = rand_bf16({T, 128}, rng, 2.0f);
        mx::eval({q_full, k_wide});

        Array q_pe_lazy = mx::slice(q_full, {0, 0, 128}, {T, H, 192});
        Array k_s2_lazy = mx::slice(k_wide, {0, 0}, {T, 128}, {1, 2});
        check(!q_pe_lazy.is_available(), "q_pe_lazy must be unevaluated before dispatch");
        check(!k_s2_lazy.is_available(), "k_s2_lazy must be unevaluated before dispatch");

        env_guard.set("1");
        const uint64_t s0 = bailing_yarn_rope_strided_dispatch_count();
        Array q_got = apply_interleaved_yarn_rope(q_pe_lazy, 512, cfg, true);
        check(bailing_yarn_rope_strided_dispatch_count() == s0 + 1u,
              "lazy q_pe slice with unit last stride must hit strided yarn_rope kernel");
        const uint64_t s1 = bailing_yarn_rope_strided_dispatch_count();
        Array k_got = apply_interleaved_yarn_rope(k_s2_lazy, 512, cfg, false);
        check(bailing_yarn_rope_strided_dispatch_count() == s1,
              "lazy stride {1, 2} slice must fall back to contiguous with 0 strided hits");
        mx::eval({q_got, k_got, q_pe_lazy, k_s2_lazy});

        check(!q_pe_lazy.flags().row_contiguous, "evaluated q_pe_lazy must be non-contiguous");
        check(q_pe_lazy.strides().size() == 3u &&
                  q_pe_lazy.strides()[0] == H * 192 &&
                  q_pe_lazy.strides()[1] == 192 &&
                  q_pe_lazy.strides()[2] == 1,
              "q_pe_lazy strides must match {H*192, 192, 1}");
        check(!k_s2_lazy.flags().row_contiguous, "evaluated k_s2_lazy must be non-contiguous");
        check(k_s2_lazy.strides().size() == 2u &&
                  k_s2_lazy.strides()[0] == 128 &&
                  k_s2_lazy.strides()[1] == 2,
              "k_s2_lazy strides must match {128, 2}");

        Array q_ref_in = mx::contiguous(q_pe_lazy);
        Array k_ref_in = mx::contiguous(k_s2_lazy);
        env_guard.set("0");
        Array q_ref = apply_interleaved_yarn_rope(q_ref_in, 512, cfg, true);
        Array k_ref = apply_interleaved_yarn_rope(k_ref_in, 512, cfg, false);
        mx::eval({q_ref, k_ref});
        check(exact_memcmp(q_got, q_ref), "lazy q_pe strided yarn_rope 0-ULP mismatch");
        check(exact_memcmp(k_got, k_ref), "lazy stride {1, 2} yarn_rope 0-ULP mismatch");
    }

    // (d) Negative guards, disabled env, CPU fallback, and 0-stride broadcast hit.
    {
        constexpr int T = 8;
        constexpr int H = 4;
        Array q_base = rand_bf16({T, H, 64}, rng, 1.5f);
        Array k_wide = rand_bf16({T, 128}, rng, 1.5f);
        Array k_row = rand_bf16({1, 64}, rng, 1.5f);
        mx::eval({q_base, k_wide, k_row});

        // Unevaluated lazy negative stride must fall back to contiguous (0 strided hits).
        Array q_neg_lazy = mx::slice(q_base, {T - 1, 0, 0}, {-T - 1, H, 64}, {-1, 1, 1});
        check(!q_neg_lazy.is_available(), "q_neg_lazy must be unevaluated before dispatch");

        // Negative stride on evaluated tensor must fall back to contiguous (0 strided hits).
        Array q_neg = mx::slice(q_base, {T - 1, 0, 0}, {-T - 1, H, 64}, {-1, 1, 1});
        mx::eval(q_neg);
        check(!q_neg.flags().row_contiguous && q_neg.strides()[0] < 0,
              "q_neg must have a negative leading stride");

        // Evaluated non-unit last stride must fall back to contiguous (0 strided hits).
        Array k_s2_eval = mx::slice(k_wide, {0, 0}, {T, 128}, {1, 2});
        mx::eval(k_s2_eval);
        check(!k_s2_eval.flags().row_contiguous && k_s2_eval.strides().back() == 2,
              "k_s2_eval must have last stride 2");

        // Broadcast 0-stride must hit strided kernel.
        Array k_bcast = mx::broadcast_to(k_row, {T, 64});
        mx::eval(k_bcast);
        check(!k_bcast.flags().row_contiguous && k_bcast.strides()[0] == 0 &&
                  k_bcast.strides()[1] == 1,
              "k_bcast must have strides {0, 1}");

        env_guard.set("0");
        const uint64_t off_tot = bailing_yarn_rope_dispatch_count();
        const uint64_t off_str = bailing_yarn_rope_strided_dispatch_count();
        Array neg_ref = apply_interleaved_yarn_rope(q_neg, 5, cfg, true);
        Array s2_ref = apply_interleaved_yarn_rope(k_s2_eval, 5, cfg, false);
        Array bc_ref = apply_interleaved_yarn_rope(k_bcast, 5, cfg, false);
        mx::eval({neg_ref, s2_ref, bc_ref});
        check(bailing_yarn_rope_dispatch_count() == off_tot &&
                  bailing_yarn_rope_strided_dispatch_count() == off_str,
              "disabled env must dispatch 0 yarn_rope kernels");

        env_guard.set("1");
        const uint64_t neg_str0 = bailing_yarn_rope_strided_dispatch_count();
        Array neg_lazy_got = apply_interleaved_yarn_rope(q_neg_lazy, 5, cfg, true);
        Array neg_got = apply_interleaved_yarn_rope(q_neg, 5, cfg, true);
        Array s2_got = apply_interleaved_yarn_rope(k_s2_eval, 5, cfg, false);
        mx::eval({neg_lazy_got, neg_got, s2_got});
        check(bailing_yarn_rope_strided_dispatch_count() == neg_str0,
              "lazy/evaluated negative stride and last-stride!=1 must dispatch 0 strided kernels");
        check(exact_memcmp(neg_lazy_got, neg_ref), "lazy negative stride fallback 0-ULP mismatch");
        check(exact_memcmp(neg_got, neg_ref), "negative stride fallback 0-ULP mismatch");
        check(exact_memcmp(s2_got, s2_ref), "evaluated stride {1, 2} fallback 0-ULP mismatch");

        const uint64_t bc_str0 = bailing_yarn_rope_strided_dispatch_count();
        Array bc_got = apply_interleaved_yarn_rope(k_bcast, 5, cfg, false);
        mx::eval(bc_got);
        check(bailing_yarn_rope_strided_dispatch_count() == bc_str0 + 1u,
              "0-stride broadcast must hit strided yarn_rope kernel");
        check(exact_memcmp(bc_got, bc_ref), "0-stride broadcast 0-ULP mismatch");

        // Lazy singleton-leading slice [1, 576] -> [1, 64] is row-contiguous under MLX rules,
        // so it must route to contig_kernel (total + 1, strided + 0).
        Array kv_single = rand_bf16({1, 576}, rng, 1.5f);
        mx::eval(kv_single);
        Array k_single_lazy = mx::slice(kv_single, {0, 512}, {1, 576});
        check(!k_single_lazy.is_available(), "k_single_lazy must be unevaluated before dispatch");
        env_guard.set("1");
        const uint64_t sg_tot0 = bailing_yarn_rope_dispatch_count();
        const uint64_t sg_str0 = bailing_yarn_rope_strided_dispatch_count();
        Array k_single_got = apply_interleaved_yarn_rope(k_single_lazy, 23, cfg, false);
        check(bailing_yarn_rope_dispatch_count() == sg_tot0 + 1u &&
                  bailing_yarn_rope_strided_dispatch_count() == sg_str0,
              "lazy singleton [1, 64] slice must hit contig_kernel with 0 strided dispatches");
        mx::eval({k_single_got, k_single_lazy});
        check(k_single_lazy.flags().row_contiguous,
              "evaluated singleton [1, 64] slice must be row-contiguous");
        env_guard.set("0");
        Array k_single_ref = apply_interleaved_yarn_rope(k_single_lazy, 23, cfg, false);
        mx::eval(k_single_ref);
        check(exact_memcmp(k_single_got, k_single_ref),
              "lazy singleton [1, 64] slice 0-ULP mismatch");

        // Lazy AsType over transposed FP32 [128, 8] -> [8, 128] sliced to [8, 64] preserves
        // transposed strides, so it must route to contig_kernel (total + 1, strided + 0).
        Array f32_src = rand_f32({128, 8}, rng, 1.5f);
        mx::eval(f32_src);
        Array tr_cast_slice = mx::slice(
            mx::astype(mx::transpose(f32_src, {1, 0}), mx::bfloat16), {0, 0}, {8, 64});
        check(!tr_cast_slice.is_available(), "tr_cast_slice must be unevaluated before dispatch");
        env_guard.set("1");
        const uint64_t tc_tot0 = bailing_yarn_rope_dispatch_count();
        const uint64_t tc_str0 = bailing_yarn_rope_strided_dispatch_count();
        Array tr_got = apply_interleaved_yarn_rope(tr_cast_slice, 23, cfg, false);
        check(bailing_yarn_rope_dispatch_count() == tc_tot0 + 1u &&
                  bailing_yarn_rope_strided_dispatch_count() == tc_str0,
              "lazy transposed AsType slice must hit contig_kernel with 0 strided dispatches");
        mx::eval({tr_got, tr_cast_slice});
        check(!tr_cast_slice.flags().row_contiguous && tr_cast_slice.strides().back() != 1,
              "evaluated transposed AsType slice must keep non-unit trailing stride");
        env_guard.set("0");
        Array tr_ref = apply_interleaved_yarn_rope(tr_cast_slice, 23, cfg, false);
        mx::eval(tr_ref);
        check(exact_memcmp(tr_got, tr_ref), "lazy transposed AsType slice 0-ULP mismatch");

        // CPU fallback must dispatch 0 strided and 0 total kernels, matching CPU stock.
        mx::set_default_device(mx::Device::cpu);
        env_guard.set("0");
        Array cpu_ref = apply_interleaved_yarn_rope(k_bcast, 5, cfg, false);
        env_guard.set("1");
        const uint64_t cpu_tot = bailing_yarn_rope_dispatch_count();
        const uint64_t cpu_str = bailing_yarn_rope_strided_dispatch_count();
        Array cpu_out = apply_interleaved_yarn_rope(k_bcast, 5, cfg, false);
        mx::eval({cpu_ref, cpu_out});
        check(bailing_yarn_rope_dispatch_count() == cpu_tot &&
                  bailing_yarn_rope_strided_dispatch_count() == cpu_str,
              "CPU device must dispatch 0 yarn_rope kernels");
        check(exact_memcmp(cpu_out, cpu_ref), "CPU fallback 0-ULP mismatch");
        mx::set_default_device(env_guard.prev_dev);
    }

    std::cout << "PASS test_yarn_rope_strided_zero_copy_parity\n";
}

void test_moe_weighted_sum_vec4_guards() {
    if (!mx::metal::is_available()) {
        return;
    }
    const mx::Device prev_dev = mx::default_device();
    mx::set_default_device(mx::Device::gpu);
    auto set_env = [](const char* k, const char* v) {
        if (v) setenv(k, v, 1);
        else unsetenv(k);
    };
    auto exact_memcmp = [](const Array& a, const Array& b) -> bool {
        Array ac = mx::contiguous(a);
        Array bc = mx::contiguous(b);
        mx::eval({ac, bc});
        mx::synchronize();
        return ac.shape() == bc.shape() && ac.dtype() == bc.dtype() &&
               ac.nbytes() == bc.nbytes() &&
               std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
    };
    const char* prev_vec = std::getenv("VESPERFORGE_BAILING_MOE_WSUM_VEC");
    const std::string prev_vec_str = prev_vec ? prev_vec : "";
    const bool had_prev_vec = prev_vec != nullptr;
    const char* prev_fused = std::getenv("VESPERFORGE_BAILING_FUSED_OPS");
    const std::string prev_fused_str = prev_fused ? prev_fused : "";
    const bool had_prev_fused = prev_fused != nullptr;

    struct Guard {
        mx::Device dev;
        bool had_vec;
        std::string val_vec;
        bool had_fused;
        std::string val_fused;
        ~Guard() {
            mx::set_default_device(dev);
            if (had_vec) setenv("VESPERFORGE_BAILING_MOE_WSUM_VEC", val_vec.c_str(), 1);
            else unsetenv("VESPERFORGE_BAILING_MOE_WSUM_VEC");
            if (had_fused) setenv("VESPERFORGE_BAILING_FUSED_OPS", val_fused.c_str(), 1);
            else unsetenv("VESPERFORGE_BAILING_FUSED_OPS");
        }
    } guard{prev_dev, had_prev_vec, prev_vec_str, had_prev_fused, prev_fused_str};

    set_env("VESPERFORGE_BAILING_FUSED_OPS", "1");
    set_env("VESPERFORGE_BAILING_MOE_WSUM_VEC", "1");

    // 1. M < 16 decode widths (M = 1, 8, 15) and unsupported D (4, 10) must record 0 vec4 hits.
    for (const int m : {1, 8, 15}) {
        Array r = mx::ones({m, 8, 64}, mx::bfloat16);
        Array w = mx::ones({m, 8}, mx::float32);
        Array s = mx::ones({m, 64}, mx::float32);
        mx::eval({r, w, s});
        const uint64_t bs0 = bailing_moe_wsum_vec_dispatch_count();
        const uint64_t ba0 = bailing_moe_wsum_add_vec_dispatch_count();
        Array o1 = moe_weighted_sum(r, w);
        Array o2 = moe_weighted_sum_add(r, w, s);
        mx::eval({o1, o2});
        check(bailing_moe_wsum_vec_dispatch_count() == bs0 &&
                  bailing_moe_wsum_add_vec_dispatch_count() == ba0,
              "moe_weighted_sum M<16 must record 0 vec4 hits");
    }
    for (const int bad_d : {4, 10}) {
        Array r = mx::ones({16, 8, bad_d}, mx::bfloat16);
        Array w = mx::ones({16, 8}, mx::float32);
        Array s = mx::ones({16, bad_d}, mx::float32);
        mx::eval({r, w, s});
        const uint64_t bs0 = bailing_moe_wsum_vec_dispatch_count();
        const uint64_t ba0 = bailing_moe_wsum_add_vec_dispatch_count();
        Array o1 = moe_weighted_sum(r, w);
        Array o2 = moe_weighted_sum_add(r, w, s);
        mx::eval({o1, o2});
        check(bailing_moe_wsum_vec_dispatch_count() == bs0 &&
                  bailing_moe_wsum_add_vec_dispatch_count() == ba0,
              "moe_weighted_sum D=4/10 must record 0 vec4 hits");
    }
    {
        // Minimum supported width D = 8 must hit both decoupled vec4 counters (+1 each).
        Array r = mx::ones({16, 8, 8}, mx::bfloat16);
        Array w = mx::ones({16, 8}, mx::float32);
        Array s = mx::ones({16, 8}, mx::float32);
        mx::eval({r, w, s});
        const uint64_t bs0 = bailing_moe_wsum_vec_dispatch_count();
        const uint64_t ba0 = bailing_moe_wsum_add_vec_dispatch_count();
        Array o1 = moe_weighted_sum(r, w);
        check(bailing_moe_wsum_vec_dispatch_count() == bs0 + 1u &&
                  bailing_moe_wsum_add_vec_dispatch_count() == ba0,
              "moe_weighted_sum D=8 must hit sum vec4 counter only");
        Array o2 = moe_weighted_sum_add(r, w, s);
        check(bailing_moe_wsum_vec_dispatch_count() == bs0 + 1u &&
                  bailing_moe_wsum_add_vec_dispatch_count() == ba0 + 1u,
              "moe_weighted_sum_add D=8 must hit add vec4 counter only");
        mx::eval({o1, o2});
    }

    // 2. M = 16, K = 8, D = 64: separate finite extreme rows, -0.0 with positive weights (outputs +0.0),
    //    isolated qNaN rows, offset-by-1 unaligned reshape, lazy strided slice, env=0 (+0), CPU (+0).
    constexpr int M = 16, K = 8, D = 64;
    std::vector<float> rh(static_cast<size_t>(M * K * D), 0.0f);
    std::vector<float> wh(static_cast<size_t>(M * K), 0.125f);
    std::vector<float> sh(static_cast<size_t>(M * D), 0.0f);
    const float ext_vals[6] = {1024.0f, -1024.0f, 1e-4f, -1e-4f, 0.0f, -0.0f};
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            wh[static_cast<size_t>(m * K + k)] =
                0.05f * static_cast<float>((m + k) % 7 + 1);
            for (int d = 0; d < D; ++d) {
                const size_t idx = static_cast<size_t>((m * K + k) * D + d);
                if (m == 0) {
                    rh[idx] = ext_vals[(k * D + d) % 6];
                } else if (m == 1) {
                    rh[idx] = -0.0f;
                } else if (m == 2 && k == 3 && d == 5) {
                    rh[idx] = std::numeric_limits<float>::quiet_NaN();
                } else {
                    rh[idx] = static_cast<float>(static_cast<int>((idx * 17u) % 29u) - 14) * 0.125f;
                }
            }
        }
        for (int d = 0; d < D; ++d) {
            const size_t idx = static_cast<size_t>(m * D + d);
            if (m == 0) sh[idx] = ext_vals[d % 6];
            else if (m == 1) sh[idx] = -0.0f;
            else if (m == 3 && d == 9) sh[idx] = std::numeric_limits<float>::quiet_NaN();
            else sh[idx] = static_cast<float>(static_cast<int>((idx * 11u) % 19u) - 9) * 0.1f;
        }
    }
    Array r_down = mx::astype(Array(rh.data(), {M, K, D}, mx::float32), mx::bfloat16);
    Array weights(wh.data(), {M, K}, mx::float32);
    Array s_down(sh.data(), {M, D}, mx::float32);
    mx::eval({r_down, weights, s_down});

    set_env("VESPERFORGE_BAILING_MOE_WSUM_VEC", "0");
    const uint64_t off_s = bailing_moe_wsum_vec_dispatch_count();
    const uint64_t off_a = bailing_moe_wsum_add_vec_dispatch_count();
    Array ref_sum = moe_weighted_sum(r_down, weights);
    Array ref_add = moe_weighted_sum_add(r_down, weights, s_down);
    mx::eval({ref_sum, ref_add});
    check(bailing_moe_wsum_vec_dispatch_count() == off_s &&
              bailing_moe_wsum_add_vec_dispatch_count() == off_a,
          "moe_wsum env=0 must record 0 vec4 hits");

    set_env("VESPERFORGE_BAILING_MOE_WSUM_VEC", "1");
    const uint64_t on_s = bailing_moe_wsum_vec_dispatch_count();
    const uint64_t on_a = bailing_moe_wsum_add_vec_dispatch_count();
    Array got_sum = moe_weighted_sum(r_down, weights);
    check(bailing_moe_wsum_vec_dispatch_count() == on_s + 1u &&
              bailing_moe_wsum_add_vec_dispatch_count() == on_a,
          "moe_weighted_sum env=1 must increment sum vec4 counter only");
    Array got_add = moe_weighted_sum_add(r_down, weights, s_down);
    check(bailing_moe_wsum_vec_dispatch_count() == on_s + 1u &&
              bailing_moe_wsum_add_vec_dispatch_count() == on_a + 1u,
          "moe_weighted_sum_add env=1 must increment add vec4 counter only");
    mx::eval({got_sum, got_add});
    check(exact_memcmp(got_sum, ref_sum), "moe_weighted_sum vec4 0-ULP mismatch");
    check(exact_memcmp(got_add, ref_add), "moe_weighted_sum_add vec4 0-ULP mismatch");
    Array fin_sum = mx::slice(got_sum, {0, 0}, {2, D});
    Array fin_add = mx::slice(got_add, {0, 0}, {2, D});
    mx::eval({fin_sum, fin_add});
    check(mx::all(mx::isfinite(fin_sum)).item<bool>() &&
              mx::all(mx::isfinite(fin_add)).item<bool>(),
          "moe_wsum vec4 finite extreme and -0.0 rows must stay finite");
    // Row 1 has r_down=-0.0, s_down=-0.0, positive weights: starting from +0.0f yields exact +0.0 bits.
    Array row1_sum_u32 = mx::view(mx::contiguous(mx::slice(got_sum, {1, 0}, {2, D})), mx::uint32);
    Array row1_add_u16 = mx::view(mx::contiguous(mx::slice(got_add, {1, 0}, {2, D})), mx::uint16);
    mx::eval({row1_sum_u32, row1_add_u16});
    for (int d = 0; d < D; ++d) {
        check(row1_sum_u32.data<uint32_t>()[d] == 0u && row1_add_u16.data<uint16_t>()[d] == 0u,
              "moe_wsum vec4 -0.0 input with positive weights must produce +0.0 sign bit");
    }

    // 1D offset-by-1 unaligned reshape.
    const int rn = static_cast<int>(r_down.size());
    const int sn = static_cast<int>(s_down.size());
    Array r_cat = mx::concatenate({mx::zeros({1}, mx::bfloat16), mx::reshape(r_down, {rn})}, 0);
    Array s_cat = mx::concatenate({mx::zeros({1}, mx::float32), mx::reshape(s_down, {sn})}, 0);
    mx::eval({r_cat, s_cat});
    Array r_un = mx::reshape(mx::slice(r_cat, {1}, {1 + rn}), {M, K, D});
    Array s_un = mx::reshape(mx::slice(s_cat, {1}, {1 + sn}), {M, D});
    mx::eval({r_un, s_un});
    check(r_un.flags().row_contiguous && (reinterpret_cast<uintptr_t>(r_un.data<void>()) % 8u) != 0u,
          "r_down offset-by-1 must be row_contiguous and unaligned");
    check(s_un.flags().row_contiguous && (reinterpret_cast<uintptr_t>(s_un.data<void>()) % 16u) != 0u,
          "s_down offset-by-1 must be row_contiguous and unaligned");
    const uint64_t un_a = bailing_moe_wsum_add_vec_dispatch_count();
    Array got_add_un = moe_weighted_sum_add(r_un, weights, s_un);
    mx::eval(got_add_un);
    check(bailing_moe_wsum_add_vec_dispatch_count() == un_a + 1u,
          "moe_weighted_sum_add unaligned must increment add vec4 counter");
    check(exact_memcmp(got_add_un, ref_add), "moe_weighted_sum_add vec4 unaligned 0-ULP mismatch");

    // True lazy strided slice for both sum and add with decoupled hit assertions.
    Array r_wide = mx::concatenate({r_down, r_down}, 2);
    Array s_wide = mx::concatenate({s_down, s_down}, 1);
    mx::eval({r_wide, s_wide});
    Array r_lazy_s = mx::slice(r_wide, {0, 0, 0}, {M, K, D});
    Array r_lazy_a = mx::slice(r_wide, {0, 0, 0}, {M, K, D});
    Array s_lazy_a = mx::slice(s_wide, {0, 0}, {M, D});
    check(!r_lazy_s.is_available() && !r_lazy_a.is_available() && !s_lazy_a.is_available(),
          "lazy slices must be unevaluated");
    const uint64_t lz_s = bailing_moe_wsum_vec_dispatch_count();
    const uint64_t lz_a = bailing_moe_wsum_add_vec_dispatch_count();
    Array got_sum_lazy = moe_weighted_sum(r_lazy_s, weights);
    Array got_add_lazy = moe_weighted_sum_add(r_lazy_a, weights, s_lazy_a);
    mx::eval({got_sum_lazy, got_add_lazy});
    check(bailing_moe_wsum_vec_dispatch_count() == lz_s + 1u &&
              bailing_moe_wsum_add_vec_dispatch_count() == lz_a + 1u,
          "moe_wsum lazy strided views must hit both vec4 counters");
    check(exact_memcmp(got_sum_lazy, ref_sum), "moe_weighted_sum vec4 lazy strided 0-ULP mismatch");
    check(exact_memcmp(got_add_lazy, ref_add), "moe_weighted_sum_add vec4 lazy strided 0-ULP mismatch");

    // CPU negative guard.
    mx::set_default_device(mx::Device::cpu);
    const uint64_t cpu_s = bailing_moe_wsum_vec_dispatch_count();
    const uint64_t cpu_a = bailing_moe_wsum_add_vec_dispatch_count();
    Array cpu_sum = moe_weighted_sum(r_down, weights);
    Array cpu_add = moe_weighted_sum_add(r_down, weights, s_down);
    mx::eval({cpu_sum, cpu_add});
    check(bailing_moe_wsum_vec_dispatch_count() == cpu_s &&
              bailing_moe_wsum_add_vec_dispatch_count() == cpu_a,
          "moe_wsum CPU must record 0 vec4 hits");

    std::cout << "PASS test_moe_weighted_sum_vec4_guards\n";
}

void test_mtp_dual_rmsnorm_concat_and_kv_prep() {
    if (!mx::metal::is_available()) {
        return;
    }
    ScopedEnv fused_ops("VESPERFORGE_BAILING_FUSED_OPS");
    ScopedEnv dual_norm("VESPERFORGE_BAILING_MTP_DUAL_NORM");
    ScopedEnv kv_prep("VESPERFORGE_BAILING_FUSED_MLA_KV_PREP");
    fused_ops.set("1");
    dual_norm.set("1");
    kv_prep.set("1");
    mx::set_default_device(mx::Device::gpu);
    auto exact_memcmp = [](const Array& a_in, const Array& b_in) {
        if (a_in.shape() != b_in.shape() || a_in.dtype() != b_in.dtype()) {
            return false;
        }
        Array a = mx::contiguous(a_in);
        Array b = mx::contiguous(b_in);
        mx::eval({a, b});
        mx::synchronize();
        return std::memcmp(a.data<void>(), b.data<void>(), a.nbytes()) == 0;
    };

    // 1. Direct operator parity across threadgroup sizes 32, 512, 640, and 1024.
    // D=512 fills all four vector slots per thread, and D=2560 is not a power of two.
    // Includes finite extremes, -0.0 with positive weights preserving 0x8000, and isolated qNaN row.
    const float eps = 1e-6f;
    for (int d : {256, 512, 2048, 2560, 4096}) {
        const int rows = 4;
        std::mt19937 rng(9100 + d);
        Array emb_base = rand_bf16({rows, d}, rng, 0.7f);
        Array h_base = rand_bf16({rows, d}, rng, 0.7f);
        Array enorm = mx::astype(mx::abs(rand_bf16({d}, rng, 0.4f)) + Array(0.5f, mx::float32), mx::bfloat16);
        Array hnorm = mx::astype(mx::abs(rand_bf16({d}, rng, 0.4f)) + Array(0.5f, mx::float32), mx::bfloat16);
        mx::eval({emb_base, h_base, enorm, hnorm});

        std::vector<uint16_t> emb_bits(static_cast<size_t>(rows * d));
        std::vector<uint16_t> h_bits(static_cast<size_t>(rows * d));
        std::memcpy(emb_bits.data(), emb_base.data<void>(), emb_base.nbytes());
        std::memcpy(h_bits.data(), h_base.data<void>(), h_base.nbytes());
        // Row 0: finite extremes.
        emb_bits[0] = 0x57f0u;
        emb_bits[1] = 0xd7f0u;
        h_bits[0] = 0x57f0u;
        h_bits[1] = 0xd7f0u;
        // Row 1: all -0.0f with positive weights must preserve 0x8000u.
        for (int c = 0; c < d; ++c) {
            emb_bits[static_cast<size_t>(d + c)] = 0x8000u;
            h_bits[static_cast<size_t>(d + c)] = 0x8000u;
        }
        // Row 3: isolated qNaN.
        emb_bits[static_cast<size_t>(3 * d)] = 0x7fc1u;
        h_bits[static_cast<size_t>(3 * d + 1)] = 0x7fc1u;

        Array emb = mx::view(Array(emb_bits.data(), {rows, d}, mx::uint16), mx::bfloat16);
        Array h = mx::view(Array(h_bits.data(), {rows, d}, mx::uint16), mx::bfloat16);
        mx::eval({emb, h});

        // Independent inline stock MLX reference matching bailing rms_norm_f32.
        auto inline_stock_rms = [&](const Array& x, const Array& w) {
            Array xf = mx::astype(x, mx::float32);
            Array wf = mx::astype(w, mx::float32);
            Array inv = mx::rsqrt(mx::mean(mx::square(xf), -1, true) + Array(eps));
            return mx::astype(xf * inv * wf, mx::bfloat16);
        };
        Array stock_ref = mx::concatenate({inline_stock_rms(emb, enorm), inline_stock_rms(h, hnorm)}, -1);
        mx::eval(stock_ref);

        dual_norm.set("0");
        const uint64_t c0 = bailing_mtp_dual_norm_dispatch_count();
        Array out_off = mtp_dual_rms_norm_concat(emb, enorm, h, hnorm, eps);
        mx::eval(out_off);
        check(bailing_mtp_dual_norm_dispatch_count() == c0, "mtp_dual_norm env=0 must record 0 hits");
        check(exact_memcmp(out_off, stock_ref), "mtp_dual_norm env=0 must match inline stock at 0 ULP");

        dual_norm.set("1");
        const uint64_t c1 = bailing_mtp_dual_norm_dispatch_count();
        Array out_on = mtp_dual_rms_norm_concat(emb, enorm, h, hnorm, eps);
        mx::eval(out_on);
        check(bailing_mtp_dual_norm_dispatch_count() == c1 + 1u, "mtp_dual_norm env=1 must increment hits");
        check(exact_memcmp(out_on, stock_ref), "mtp_dual_norm env=1 must match inline stock at 0 ULP");
        check(exact_memcmp(out_on, out_off), "mtp_dual_norm env=1 must match env=0 at 0 ULP");

        // Verify -0.0 preservation on row 1 and finiteness on rows 0..2.
        Array out_u16 = mx::view(mx::contiguous(out_on), mx::uint16);
        mx::eval(out_u16);
        const auto* ptr = out_u16.data<uint16_t>();
        check(ptr[static_cast<size_t>(2 * d)] == 0x8000u &&
                  ptr[static_cast<size_t>(2 * d + d)] == 0x8000u,
              "mtp_dual_norm must preserve -0.0 sign bit 0x8000");
        Array finite_rows = mx::slice(out_on, {0, 0}, {3, 2 * d});
        check(mx::all(mx::isfinite(finite_rows)).item<bool>(), "mtp_dual_norm finite rows must stay finite");
    }

    // 2. Real lazy upstream (take + matmul), lazy non-contiguous transpose negative, and CPU negative.
    {
        const int rows = 5;
        const int d = 256;
        std::mt19937 rng(9201);
        Array vocab = rand_bf16({64, d}, rng, 0.6f);
        Array x_src = rand_bf16({rows, d}, rng, 0.5f);
        Array w_up = rand_bf16({d, d}, rng, 0.05f);
        Array enorm = rand_bf16({d}, rng, 0.3f) + Array(1.0f, mx::bfloat16);
        Array hnorm = rand_bf16({d}, rng, 0.3f) + Array(1.0f, mx::bfloat16);
        const int32_t ids_raw[] = {1, 7, 13, 29, 41};
        Array ids(ids_raw, {rows}, mx::int32);
        mx::eval({vocab, x_src, w_up, enorm, hnorm, ids});

        auto inline_stock_rms = [&](const Array& x, const Array& w) {
            Array xf = mx::astype(x, mx::float32);
            Array wf = mx::astype(w, mx::float32);
            Array inv = mx::rsqrt(mx::mean(mx::square(xf), -1, true) + Array(eps));
            return mx::astype(xf * inv * wf, mx::bfloat16);
        };
        Array emb_lazy = mx::take(vocab, ids, 0);
        Array h_lazy = mx::matmul(x_src, w_up);
        check(emb_lazy.status() == Array::unscheduled && h_lazy.status() == Array::unscheduled,
              "mtp_dual_norm lazy upstream inputs must be unscheduled");
        Array ref_lazy = mx::concatenate({inline_stock_rms(emb_lazy, enorm), inline_stock_rms(h_lazy, hnorm)}, -1);
        const uint64_t cl = bailing_mtp_dual_norm_dispatch_count();
        Array got_lazy = mtp_dual_rms_norm_concat(emb_lazy, enorm, h_lazy, hnorm, eps);
        mx::eval({ref_lazy, got_lazy});
        check(bailing_mtp_dual_norm_dispatch_count() == cl + 1u,
              "mtp_dual_norm real lazy take+matmul must increment hits");
        check(exact_memcmp(got_lazy, ref_lazy), "mtp_dual_norm lazy upstream 0-ULP mismatch");

        // True non-contiguous lazy transpose negative guard must record 0 hits.
        Array h_base_t = rand_bf16({d, rows}, rng, 0.5f);
        mx::eval(h_base_t);
        Array h_lazy_t = mx::transpose(h_base_t);
        check(h_lazy_t.status() == Array::unscheduled, "mtp_dual_norm lazy transpose must be unscheduled");
        Array ref_t = mx::concatenate({inline_stock_rms(emb_lazy, enorm), inline_stock_rms(h_lazy_t, hnorm)}, -1);
        const uint64_t ct = bailing_mtp_dual_norm_dispatch_count();
        Array got_t = mtp_dual_rms_norm_concat(emb_lazy, enorm, h_lazy_t, hnorm, eps);
        mx::eval({ref_t, got_t});
        check(bailing_mtp_dual_norm_dispatch_count() == ct,
              "mtp_dual_norm lazy non-contiguous transpose must record 0 hits");
        check(exact_memcmp(got_t, ref_t), "mtp_dual_norm lazy transpose fallback 0-ULP mismatch");

        // Direct CPU negative guard must record 0 hits.
        mx::set_default_device(mx::Device::cpu);
        Array emb_c = mx::take(vocab, ids, 0);
        Array h_c = mx::matmul(x_src, w_up);
        Array ref_cpu = mx::concatenate({inline_stock_rms(emb_c, enorm), inline_stock_rms(h_c, hnorm)}, -1);
        const uint64_t cc = bailing_mtp_dual_norm_dispatch_count();
        Array got_cpu = mtp_dual_rms_norm_concat(emb_c, enorm, h_c, hnorm, eps);
        mx::eval({ref_cpu, got_cpu});
        check(bailing_mtp_dual_norm_dispatch_count() == cc, "mtp_dual_norm CPU must record 0 hits");
        check(exact_memcmp(got_cpu, ref_cpu), "mtp_dual_norm CPU fallback 0-ULP mismatch");
        mx::set_default_device(mx::Device::gpu);
    }

    // 3. End-to-end mtp_cache_prefix_kv_only exercises both dual norm and mla_kv_prep_fused at 0 ULP.
    {
        auto cfg = BailingV3Config::mini_air();
        cfg.hidden_size = 256;
        cfg.kv_lora_rank = 128;
        cfg.qk_rope_dim = 64;
        auto model = build_synth_model(cfg, 9301, false);
        const int mtp_layer = cfg.num_hidden_layers;
        const std::vector<int32_t> prefix_toks = {3, 11, 19, 27, 43};
        std::mt19937 rng(9302);
        Array h_prefix = rand_bf16({5, cfg.hidden_size}, rng, 0.4f);
        mx::eval(h_prefix);

        BailingSession sess_off(cfg, LatentKvMode::bf16);
        dual_norm.set("0");
        kv_prep.set("0");
        const uint64_t dn0 = bailing_mtp_dual_norm_dispatch_count();
        const uint64_t kv0 = bailing_mla_kv_prep_dispatch_count();
        forward_mtp_cache_prefix_kv_only(model, sess_off, h_prefix, prefix_toks, 0, vf::precision::exact);
        check(bailing_mtp_dual_norm_dispatch_count() == dn0 &&
                  bailing_mla_kv_prep_dispatch_count() == kv0,
              "mtp_cache_prefix_kv_only env=0 must record 0 fused hits");

        BailingSession sess_on(cfg, LatentKvMode::bf16);
        dual_norm.set("1");
        kv_prep.set("1");
        const uint64_t dn1 = bailing_mtp_dual_norm_dispatch_count();
        const uint64_t kv1 = bailing_mla_kv_prep_dispatch_count();
        forward_mtp_cache_prefix_kv_only(model, sess_on, h_prefix, prefix_toks, 0, vf::precision::exact);
        check(bailing_mtp_dual_norm_dispatch_count() == dn1 + 1u &&
                  bailing_mla_kv_prep_dispatch_count() == kv1 + 1u,
              "mtp_cache_prefix_kv_only env=1 must hit both dual norm and mla_kv_prep_fused");

        auto [c_off, k_off] = sess_off.mla_kv(mtp_layer).read_latent(5);
        auto [c_on, k_on] = sess_on.mla_kv(mtp_layer).read_latent(5);
        check(exact_memcmp(c_on, c_off), "mtp_cache_prefix_kv_only c_kv 0-ULP mismatch");
        check(exact_memcmp(k_on, k_off), "mtp_cache_prefix_kv_only k_pe 0-ULP mismatch");
    }

    std::cout << "PASS test_mtp_dual_rmsnorm_concat_and_kv_prep\n";
}

void test_mtp_dual_norm_ragged_f32() {
    ScopedEnv fused("VESPERFORGE_BAILING_FUSED_OPS");
    ScopedEnv dual("VESPERFORGE_BAILING_MTP_DUAL_NORM");
    fused.set("1");
    dual.set("1");
    std::mt19937 rng(156);
    const auto equal = [](const Array& actual, const Array& expected) {
        return mx::array_equal(mx::view(actual, mx::uint16), mx::view(expected, mx::uint16)).item<bool>();
    };
    constexpr int d = 4096;
    constexpr int rows = 37;
    constexpr float eps = 1e-6f;
    auto emb = rand_bf16({rows, d}, rng, 0.7f);
    auto raw = rand_bf16({rows - 2, d}, rng, 0.7f);
    const auto make_weight = [&](mx::Dtype dtype) {
        auto w = mx::random::normal({d + 8}, dtype, 1.0f, 0.25f, mx::random::key(91));
        mx::eval(w);
        const int offset = 4 / w.itemsize();
        return mx::slice(w, {offset}, {offset + d});
    };
    const std::array<int32_t, rows> ids{};
    auto nan = mx::full({1, d}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16);
    auto inf = mx::full({1, d}, -std::numeric_limits<float>::infinity(), mx::bfloat16);
    mx::eval(emb, raw, nan, inf);
    const auto tokens = std::span<const int32_t>(ids);
    const std::array<MtpPrefixKvLane, 4> lanes{{
        {nullptr, mx::slice(raw, {0, 0}, {15, d}), tokens.first(16), 4, nan},
        {nullptr, mx::slice(raw, {15, 0}, {16, d}), tokens.subspan(16, 1), 0},
        {nullptr, mx::slice(raw, {16, 0}, {30, d}), tokens.subspan(17, 15), 99, inf},
        {nullptr, mx::slice(raw, {30, 0}, {35, d}), tokens.last(5), 0}
    }};
    std::vector<Array> parts;
    for (const auto& lane : lanes) parts.push_back(lane.joined_hiddens());
    const auto joined = mx::concatenate(parts, 0);
    for (auto [e_type, h_type] : {std::pair{mx::float32, mx::float32}, {mx::bfloat16, mx::float32},
                                 {mx::float32, mx::bfloat16}, {mx::bfloat16, mx::bfloat16}}) {
        const auto ew = make_weight(e_type);
        const auto hw = make_weight(h_type);
        dual.set("0");
        const auto reference = mtp_dual_rms_norm_concat_cohort(emb, ew, hw, eps, lanes);
        dual.set("1");
        const auto before = bailing_mtp_dual_norm_dispatch_count();
        const auto got = mtp_dual_rms_norm_concat_cohort(emb, ew, hw, eps, lanes);
        check(bailing_mtp_dual_norm_dispatch_count() == before + 1, "ragged NextN must fuse");
        check(equal(got, reference), "ragged NextN mixed weights and lane boundaries must match at 0 ULP");
        const auto single = mtp_dual_rms_norm_concat(emb, ew, joined, hw, eps);
        check(equal(single, reference), "single NextN mixed weights must match at 0 ULP");
        const auto healthy = mx::slice(got, {18, 0}, {rows, 2 * d});
        check(mx::all(mx::isfinite(healthy)).item<bool>(), "nonfinite previous hidden must stay in its row");
    }
    std::cout << "PASS test_mtp_dual_norm_ragged_f32\n";
}

// Lanes that finish at different times shrink the batch. After load and full-width steps, the
// narrower steps must not build a Metal pipeline. Each mode runs in its own process, because
// pipelines stay cached for the life of the process.
void test_narrowing_batch_builds_no_pipeline(bool draft) {
    pipeline_counter::install();
    // Small layers with the head, latent and router geometry that selects the production kernels.
    BailingV3Config cfg = BailingV3Config::mini_flash();
    cfg.num_hidden_layers = 2;
    cfg.layer_group_size = 2;
    cfg.num_heads = 32;
    cfg.head_dim = 128;
    cfg.num_experts = 512;
    cfg.top_k = 8;
    cfg.n_group = 8;
    cfg.topk_group = 4;
    cfg.q_lora_rank = 256;
    cfg.kv_lora_rank = 512;
    cfg.qk_nope_dim = 128;
    cfg.qk_rope_dim = 64;
    cfg.v_head_dim = 128;
    cfg.mrope_section = {8, 12, 12};
    // The context ends in a 32-row page, which MLX copies with its small-array pipeline.
    constexpr int short_page_rows = 32;
    cfg.kv_page_rows = kDefaultKvPageRows;
    cfg.max_position_embeddings = kDefaultKvPageRows + short_page_rows;
    cfg.num_nextn_layers = draft ? 1 : 0;
    std::vector<BailingModel> models;
    for (const bool affine_experts : {false, true}) {
        models.push_back(build_synth_model(cfg, 2101, affine_experts));
        finish_weights(models.back(), cfg.moe_inter_size);
    }
    const auto statistics = [] {
        return std::tuple{bailing_mla_kv_prep_dispatch_count(), bailing_fused_norm_dispatch_count(),
                          bailing_moe_wsum_add_res_rms_norm_dispatch_count(),
                          bailing_mla_decode_batch_dispatch_count(),
                          bailing_mla_absorb_rows_dispatch_count(),
                          bailing_mla_absorb_lanes_dispatch_count(), bailing_kv_pack_dispatch_count(),
                          bailing_mtp_prefix_kv_batch_dispatch_count(),
                          fp8_linear_two_row_hits.load()};
    };
    const auto before = statistics();
    prewarm_decode(models.front());
    check(statistics() == before, "the decode prewarm changed request statistics");

    std::vector<std::string> built;
    const auto collect = [&](const std::string& step) {
        for (const auto& name : pipeline_counter::take()) built.push_back(step + " built " + name);
    };
    // A snapshot or an unfinished step can hold a latent page, so the next append copies it.
    const auto append_to_held = [&](const std::string& label, PagedLatentKvPool pool) {
        const Array c_kv = mx::ones({1, cfg.kv_lora_rank}, mx::bfloat16);
        const Array k_pe = mx::ones({1, cfg.qk_rope_dim}, mx::bfloat16);
        const auto append = [&] {
            std::vector<Array> roots;
            const int start = pool.length();
            pool.append(c_kv, k_pe);
            pool.retain_append_roots(start, roots);
            mx::eval(roots);
            return roots.at(0);
        };
        append();
        (void)pipeline_counter::take();
        const PagedLatentKvPool held = pool;
        std::vector<Array> shared;
        held.retain_append_roots(held.length() - 1, shared);
        const Array copied = append();
        check(copied.data<void>() != shared.at(0).data<void>(), "an append to a held page must copy it");
        collect("append to a held " + label);
    };
    for (const int rows : {kDefaultKvPageRows, short_page_rows}) {
        for (const auto mode : {LatentKvMode::bf16, LatentKvMode::q8_0}) {
            append_to_held(std::to_string(rows) + "-row page " + (mode == LatentKvMode::bf16 ? "bf16" : "q8"),
                           PagedLatentKvPool(cfg.kv_lora_rank, cfg.qk_rope_dim, rows, rows, mode));
        }
    }

    bool counted = false;
    // One page, several pages, more pages than one dispatch binds, and mixed lengths where the
    // longest lane finishes first.
    const std::vector<std::array<int, 4>> contexts{
        {40, 35, 30, 25}, {130, 120, 110, 100}, {760, 750, 740, 730}, {40, 100, 300, 760}};
    // Production pages run first, because short pages split a context over several pages.
    struct Case {
        LatentKvMode mode;
        int page_rows;
        vf::precision::Plan plan;
    };
    std::vector<Case> cases;
    for (const int page_rows : {kDefaultKvPageRows, short_page_rows}) {
        for (const auto mode : {LatentKvMode::bf16, LatentKvMode::q8_0}) {
            for (const auto plan : {vf::precision::c_bailing_prefill, vf::precision::exact}) {
                cases.push_back({mode, page_rows, plan});
            }
        }
    }
    for (const auto& [mode, page_rows, plan] : cases) {
        cfg.kv_page_rows = page_rows;
        for (auto& model : models) model.config.kv_page_rows = page_rows;
        for (size_t run = 0; run < 2 * contexts.size(); ++run) {
            const auto& model = models[run / contexts.size()];
            const auto& lengths = contexts[run % contexts.size()];
            std::vector<BailingSession> sessions;
            std::vector<std::vector<int32_t>> prompts;
            std::array<int32_t, 4> token{};
            for (size_t i = 0; i < lengths.size(); ++i) {
                std::vector<int32_t> prompt(static_cast<size_t>(lengths[i]));
                for (size_t j = 0; j < prompt.size(); ++j) {
                    prompt[j] = static_cast<int32_t>((11 * i + 5 * j) % static_cast<size_t>(cfg.vocab_size));
                }
                prompts.push_back(std::move(prompt));
                sessions.emplace_back(cfg, mode);
                sessions.back().mtp_enabled = draft;
            }
            // One shared prefill builds none of the pipelines that only a single lane needs.
            std::vector<PrefillLane> prefill;
            for (size_t i = 0; i < prompts.size(); ++i) prefill.push_back({&sessions[i], prompts[i]});
            const Array first = mx::argmax(forward_prefill_cohort(model, prefill, plan), -1);
            mx::eval(first);
            for (size_t i = 0; i < token.size(); ++i) token[i] = static_cast<int32_t>(first.data<uint32_t>()[i]);
            const auto decode = [&](size_t width) {
                std::vector<BailingSession*> lanes;
                for (size_t i = 0; i < width; ++i) lanes.push_back(&sessions[i]);
                const Array next = mx::argmax(
                    forward_decode_batch(model, lanes, std::span(token).first(width)), -1);
                mx::eval(next);
                for (size_t i = 0; i < width; ++i) token[i] = static_cast<int32_t>(next.data<uint32_t>()[i]);
            };
            const auto verify = [&](std::vector<BailingSession>& lanes, const std::vector<std::vector<int32_t>>& rows) {
                if (rows.size() == 1) {
                    return std::vector<MtpVerifyResult>{forward_mtp_verify(model, lanes[0], rows[0])};
                }
                std::vector<PrefillLane> batch;
                for (size_t i = 0; i < rows.size(); ++i) batch.push_back({&lanes[i], rows[i]});
                return forward_mtp_verify_batch(model, batch);
            };
            // One lane follows its draft with copied rows. Several lanes verify one draft each.
            const auto speculate = [&](size_t width, int row_count, bool accept) {
                std::vector<int32_t> drafts;
                if (width == 1) {
                    drafts.push_back(forward_mtp_draft(model, sessions[0], sessions[0].last_hidden(), token[0],
                                                       sessions[0].position() - 1).draft_token);
                } else {
                    std::vector<MtpDraftLane> lanes;
                    for (size_t i = 0; i < width; ++i) {
                        lanes.push_back({&sessions[i], &sessions[i].last_hidden(), token[i], sessions[i].position() - 1});
                    }
                    for (const auto& result : forward_mtp_draft_batch(model, lanes)) drafts.push_back(result.draft_token);
                }
                std::vector<std::vector<int32_t>> rows;
                for (size_t i = 0; i < width; ++i) {
                    rows.push_back({token[i], drafts[i]});
                    rows[i].resize(static_cast<size_t>(row_count), 7);
                }
                if (accept) {
                    // The first token that a step on copies emits is the draft that this step accepts.
                    std::vector<BailingSession> copies(sessions.begin(), sessions.begin() + static_cast<std::ptrdiff_t>(width));
                    const auto truth = verify(copies, rows);
                    for (size_t i = 0; i < width; ++i) rows[i][1] = truth[i].emitted.front();
                }
                const auto steps = verify(sessions, rows);
                for (size_t i = 0; i < width; ++i) {
                    check(!accept || steps[i].kept_inputs > 1, "the step must accept its first draft");
                    token[i] = steps[i].emitted.back();
                }
            };
            // Every lane drafts at full width, so a plain step there would hide what narrowing builds.
            const auto steps = [&](size_t width) {
                if (!draft) {
                    decode(width);
                    return;
                }
                speculate(width, 2, false);
                speculate(width, 2, true);
            };
            steps(4);
            steps(4);
            counted = !pipeline_counter::take().empty() || counted;
            const std::string label = std::string(plan == vf::precision::exact ? " exact" : " auto") +
                (run < contexts.size() ? " fp8" : " affine") + (mode == LatentKvMode::bf16 ? " bf16" : " q8") +
                " KV in " + std::to_string(page_rows) + "-row pages at " + std::to_string(lengths[0]) + " rows";
            for (const size_t width : {3, 2, 1}) {
                steps(width);
                collect("W=" + std::to_string(width) + label);
                {
                    const std::vector<BailingSession> held(sessions.begin(), sessions.begin() + static_cast<std::ptrdiff_t>(width));
                    steps(width);
                    collect("W=" + std::to_string(width) + " with held KV" + label);
                }
                if (draft) {
                    // A lane near its token limit makes the whole batch decode plain rows.
                    decode(width);
                    collect("W=" + std::to_string(width) + " plain" + label);
                }
            }
            for (const int rows : draft ? std::vector<int>{8, 6, 4, 2} : std::vector<int>{}) {
                speculate(1, rows, false);
                speculate(1, rows, true);
                collect("W=1 with " + std::to_string(rows) + " rows" + label);
            }
        }
    }
    check(counted, "the pipeline counter saw no pipeline");
    for (const auto& line : built) std::cerr << line << "\n";
    check(built.empty(), "a narrower step built " + std::to_string(built.size()) + " Metal pipelines");

    mx::synchronize();
    const auto after = statistics();
    const auto active = mx::get_active_memory();
    for (int pass = 0; pass < 3; ++pass) prewarm_decode(models.front());
    mx::synchronize();
    check(statistics() == after, "a repeated decode prewarm changed request statistics");
    check(pipeline_counter::take().empty(), "a repeated decode prewarm built a pipeline");
    check(mx::get_active_memory() == active, "a repeated decode prewarm kept memory");
    std::cout << "PASS: narrowing_batch_builds_no_pipeline " << (draft ? "draft" : "decode") << "\n";
}

void test_kda_head128_cohort_and_epilogue_production_entrypoints() {
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    struct ScopedEnv {
        std::string key;
        std::string prev;
        bool had = false;
        ScopedEnv(const char* k, const char* v) : key(k) {
            if (const char* old = std::getenv(k)) {
                had = true;
                prev = old;
            }
            setenv(k, v, 1);
        }
        ~ScopedEnv() {
            if (had) {
                setenv(key.c_str(), prev.c_str(), 1);
            } else {
                unsetenv(key.c_str());
            }
        }
    };

    // Synthetic head_dim=128 model (L_kda=2, L_mla=1, MTP=1) for W=2..4 cohort entrypoints.
    BailingV3Config cfg = BailingV3Config::mini_air();
    cfg.head_dim = 128;
    cfg.validate();
    const uint64_t l_kda = static_cast<uint64_t>(cfg.num_kda_slots());
    check(l_kda == 2, "head128 mini_air must have 2 KDA layers");
    BailingModel model = build_synth_model(cfg, 9128, false);

    // 1. forward_prefill_cohort (equal-length short T=5 hits +L_kda, ragged [3,5] falls back +0)
    //    and forward_decode_batch (W=2..4 T=1 hits +L_kda), 0-ULP vs ENV=0 and vs W=1.
    for (int width : {2, 3, 4}) {
        std::vector<std::vector<int32_t>> prompts(static_cast<size_t>(width));
        for (int w = 0; w < width; ++w) {
            prompts[static_cast<size_t>(w)] = {
                static_cast<int32_t>(10 + w * 7),
                static_cast<int32_t>(21 + w * 5),
                static_cast<int32_t>(33 + w * 3),
                static_cast<int32_t>(45 + w * 2),
                static_cast<int32_t>(57 + w),
            };
        }

        std::vector<BailingSession> s_on, s_off, s_w1;
        s_on.reserve(static_cast<size_t>(width));
        s_off.reserve(static_cast<size_t>(width));
        s_w1.reserve(static_cast<size_t>(width));
        for (int w = 0; w < width; ++w) {
            s_on.emplace_back(cfg, LatentKvMode::bf16);
            s_off.emplace_back(cfg, LatentKvMode::bf16);
            s_w1.emplace_back(cfg, LatentKvMode::bf16);
        }

        std::vector<PrefillLane> lanes_on, lanes_off;
        for (int w = 0; w < width; ++w) {
            lanes_on.push_back({&s_on[static_cast<size_t>(w)], prompts[static_cast<size_t>(w)]});
            lanes_off.push_back({&s_off[static_cast<size_t>(w)], prompts[static_cast<size_t>(w)]});
        }

        const uint64_t c0 = kda_cohort_dispatch_count();
        Array pf_on = forward_prefill_cohort(model, lanes_on, vf::precision::exact);
        check(kda_cohort_dispatch_count() == c0 + l_kda,
              "forward_prefill_cohort equal short W=" + std::to_string(width) + " must dispatch +L_kda");

        Array pf_off(0.0f);
        {
            ScopedEnv disable("VESPERFORGE_BAILING_KDA_COHORT", "0");
            const uint64_t c_off = kda_cohort_dispatch_count();
            pf_off = forward_prefill_cohort(model, lanes_off, vf::precision::exact);
            check(kda_cohort_dispatch_count() == c_off,
                  "forward_prefill_cohort ENV=0 must not dispatch cohort");
        }
        check(bits_equal(pf_on, pf_off),
              "forward_prefill_cohort W=" + std::to_string(width) + " must match ENV=0 at 0 ULP");

        std::vector<Array> pf_w1_parts;
        for (int w = 0; w < width; ++w) {
            pf_w1_parts.push_back(
                forward_prefill(model, s_w1[static_cast<size_t>(w)], prompts[static_cast<size_t>(w)], vf::precision::exact));
        }
        Array pf_w1 = mx::concatenate(pf_w1_parts, 0);
        check(bits_equal(pf_on, pf_w1),
              "forward_prefill_cohort W=" + std::to_string(width) + " must match W=1 at 0 ULP");

        // forward_decode_batch (T=1, 2 steps) for W=2..4.
        std::vector<BailingSession*> ptrs_on, ptrs_off;
        for (int w = 0; w < width; ++w) {
            ptrs_on.push_back(&s_on[static_cast<size_t>(w)]);
            ptrs_off.push_back(&s_off[static_cast<size_t>(w)]);
        }
        for (int step = 0; step < 2; ++step) {
            std::vector<int32_t> toks(static_cast<size_t>(width));
            for (int w = 0; w < width; ++w) toks[static_cast<size_t>(w)] = 70 + step * 11 + w * 3;

            const uint64_t d0 = kda_cohort_dispatch_count();
            Array dec_on = forward_decode_batch(model, ptrs_on, toks, vf::precision::exact);
            check(kda_cohort_dispatch_count() == d0 + l_kda,
                  "forward_decode_batch W=" + std::to_string(width) + " must dispatch +L_kda");

            Array dec_off(0.0f);
            {
                ScopedEnv disable("VESPERFORGE_BAILING_KDA_COHORT", "0");
                const uint64_t d_off = kda_cohort_dispatch_count();
                dec_off = forward_decode_batch(model, ptrs_off, toks, vf::precision::exact);
                check(kda_cohort_dispatch_count() == d_off,
                      "forward_decode_batch ENV=0 must not dispatch cohort");
            }
            check(bits_equal(dec_on, dec_off),
                  "forward_decode_batch W=" + std::to_string(width) + " must match ENV=0 at 0 ULP");

            std::vector<Array> dec_w1_parts;
            for (int w = 0; w < width; ++w) {
                std::vector<BailingSession*> one{&s_w1[static_cast<size_t>(w)]};
                dec_w1_parts.push_back(forward_decode_batch(model, one, {&toks[static_cast<size_t>(w)], 1}, vf::precision::exact));
            }
            check(bits_equal(dec_on, mx::concatenate(dec_w1_parts, 0)),
                  "forward_decode_batch W=" + std::to_string(width) + " must match W=1 at 0 ULP");
        }
    }

    // 2. Ragged short prefill_cohort ([3, 5]) hits +L_kda at 0 ULP vs ENV=0 and W=1,
    //    while ragged cohort with any lane >= 64 ([3, 64]) falls back (+0) at 0 ULP.
    {
        BailingSession r_on0(cfg, LatentKvMode::bf16), r_on1(cfg, LatentKvMode::bf16);
        BailingSession r_off0(cfg, LatentKvMode::bf16), r_off1(cfg, LatentKvMode::bf16);
        BailingSession r_w10(cfg, LatentKvMode::bf16), r_w11(cfg, LatentKvMode::bf16);
        const std::vector<int32_t> p0{5, 11, 17};
        const std::vector<int32_t> p1{6, 12, 18, 24, 30};
        const std::array<PrefillLane, 2> rlanes = {{{&r_on0, p0}, {&r_on1, p1}}};
        const std::array<PrefillLane, 2> rlanes_off = {{{&r_off0, p0}, {&r_off1, p1}}};
        const uint64_t c0 = kda_cohort_dispatch_count();
        Array r_on = forward_prefill_cohort(model, rlanes, vf::precision::exact);
        check(kda_cohort_dispatch_count() == c0 + l_kda,
              "ragged short forward_prefill_cohort [3,5] must dispatch +L_kda");
        Array r_off(0.0f);
        {
            ScopedEnv disable("VESPERFORGE_BAILING_KDA_COHORT", "0");
            const uint64_t c_off = kda_cohort_dispatch_count();
            r_off = forward_prefill_cohort(model, rlanes_off, vf::precision::exact);
            check(kda_cohort_dispatch_count() == c_off,
                  "ragged short forward_prefill_cohort ENV=0 must not dispatch cohort");
        }
        Array r_ref = mx::concatenate({
            forward_prefill(model, r_w10, p0, vf::precision::exact),
            forward_prefill(model, r_w11, p1, vf::precision::exact),
        }, 0);
        check(bits_equal(r_on, r_off) && bits_equal(r_on, r_ref),
              "ragged short forward_prefill_cohort [3,5] must match ENV=0 and W=1 at 0 ULP");

        // Any lane >= 64 falls back cleanly (+0 cohort dispatches) at 0 ULP.
        BailingSession l_on0(cfg, LatentKvMode::bf16), l_on1(cfg, LatentKvMode::bf16);
        BailingSession l_w10(cfg, LatentKvMode::bf16), l_w11(cfg, LatentKvMode::bf16);
        std::vector<int32_t> p64(64);
        for (int i = 0; i < 64; ++i) p64[static_cast<size_t>(i)] = (i * 7 + 3) % cfg.vocab_size;
        const std::array<PrefillLane, 2> long_lanes = {{{&l_on0, p0}, {&l_on1, p64}}};
        const uint64_t cl0 = kda_cohort_dispatch_count();
        Array l_on = forward_prefill_cohort(model, long_lanes, vf::precision::exact);
        check(kda_cohort_dispatch_count() == cl0,
              "ragged forward_prefill_cohort [3,64] must fall back with +0 cohort dispatches");
        Array l_ref = mx::concatenate({
            forward_prefill(model, l_w10, p0, vf::precision::exact),
            forward_prefill(model, l_w11, p64, vf::precision::exact),
        }, 0);
        check(bits_equal(l_on, l_ref),
              "ragged forward_prefill_cohort [3,64] must match W=1 at 0 ULP");
    }

    // 3. forward_mtp_verify_batch:
    //    3a. Equal-length T=2 across W=3 (accept, reject, stop) hits +L_kda + kda_commit_replay + next-step decode 0-ULP.
    //    3b. Ragged [1, 2] falls back (+0 cohort dispatches) at 0-ULP.
    {
        const std::array<std::vector<int32_t>, 3> prompts = {{
            {4, 15, 26, 37},
            {9, 20, 31, 42},
            {13, 24, 35, 46},
        }};
        std::vector<BailingSession> b_sess, s_sess;
        std::array<int32_t, 3> cur_tok{};
        std::array<int32_t, 3> truth_next{};
        for (int i = 0; i < 3; ++i) {
            b_sess.emplace_back(cfg, LatentKvMode::bf16);
            s_sess.emplace_back(cfg, LatentKvMode::bf16);
            Array l_b = forward_prefill(model, b_sess.back(), prompts[static_cast<size_t>(i)], vf::precision::exact);
            Array l_s = forward_prefill(model, s_sess.back(), prompts[static_cast<size_t>(i)], vf::precision::exact);
            check(bits_equal(l_b, l_s), "mtp head128 prefill mismatch");
            cur_tok[static_cast<size_t>(i)] = static_cast<int32_t>(mx::argmax(l_b, -1).item<uint32_t>());

            BailingSession probe(cfg, LatentKvMode::bf16);
            (void)forward_prefill(model, probe, prompts[static_cast<size_t>(i)], vf::precision::exact);
            std::vector<BailingSession*> one{&probe};
            Array ln = forward_decode_batch(model, one, {&cur_tok[static_cast<size_t>(i)], 1}, vf::precision::exact);
            truth_next[static_cast<size_t>(i)] = static_cast<int32_t>(mx::argmax(ln, -1).item<uint32_t>());
        }

        const std::vector<int32_t> t_acc{cur_tok[0], truth_next[0]};
        const std::vector<int32_t> t_rej{cur_tok[1], (truth_next[1] + 1) % cfg.vocab_size};
        const std::vector<int32_t> t_stp{cur_tok[2], truth_next[2]};
        const std::vector<uint32_t> no_stop;
        const std::vector<uint32_t> stop2{static_cast<uint32_t>(truth_next[2])};
        const std::array<std::span<const uint32_t>, 3> stops = {no_stop, no_stop, stop2};
        const std::array<PrefillLane, 3> vlanes = {{
            {&b_sess[0], t_acc},
            {&b_sess[1], t_rej},
            {&b_sess[2], t_stp},
        }};

        const uint64_t v0 = kda_cohort_dispatch_count();
        const auto bres = forward_mtp_verify_batch(model, vlanes, vf::precision::exact, {}, stops);
        check(kda_cohort_dispatch_count() == v0 + l_kda,
              "equal-length T=2 forward_mtp_verify_batch must dispatch +L_kda");

        const auto s0 = forward_mtp_verify(model, s_sess[0], t_acc, vf::precision::exact);
        const auto s1 = forward_mtp_verify(model, s_sess[1], t_rej, vf::precision::exact);
        const auto s2 = forward_mtp_verify(model, s_sess[2], t_stp, vf::precision::exact, stop2);
        check(bres[0].emitted == s0.emitted && bres[0].accepted_drafts == 1, "head128 verify accept mismatch");
        check(bres[1].emitted == s1.emitted && bres[1].accepted_drafts == 0, "head128 verify reject mismatch");
        check(bres[2].emitted == s2.emitted && bres[2].accepted_drafts == 0, "head128 verify stop mismatch");

        for (int i = 0; i < 3; ++i) {
            int32_t tok = bres[static_cast<size_t>(i)].emitted.back();
            std::vector<BailingSession*> lb{&b_sess[static_cast<size_t>(i)]};
            std::vector<BailingSession*> ls{&s_sess[static_cast<size_t>(i)]};
            Array ob = forward_decode_batch(model, lb, {&tok, 1}, vf::precision::exact);
            Array os = forward_decode_batch(model, ls, {&tok, 1}, vf::precision::exact);
            check(bits_equal(ob, os),
                  "head128 post-verify next-step decode must match W=1 at 0 ULP");
        }

        // 3b. Ragged [1, 2] verify hits batched cohort verify + commit (+L_kda each) at 0 ULP.
        const std::vector<int32_t> r_one{bres[0].emitted.back()};
        const std::vector<int32_t> r_two{bres[1].emitted.back(), (bres[1].emitted.back() + 3) % cfg.vocab_size};
        const std::array<PrefillLane, 2> r_vlanes = {{{&b_sess[0], r_one}, {&b_sess[1], r_two}}};
        const uint64_t rv0 = kda_cohort_dispatch_count();
        const uint64_t rc0 = kda_cohort_commit_dispatch_count();
        const auto r_bres = forward_mtp_verify_batch(model, r_vlanes, vf::precision::exact);
        check(kda_cohort_dispatch_count() == rv0 + l_kda,
              "ragged [1,2] forward_mtp_verify_batch must dispatch +L_kda cohort verify");
        check(kda_cohort_commit_dispatch_count() == rc0 + l_kda,
              "ragged [1,2] forward_mtp_verify_batch must dispatch +L_kda cohort commit");
        s_sess[0].mtp_enabled = false;
        std::vector<BailingSession*> one0{&s_sess[0]};
        Array rl0 = forward_decode_batch(model, one0, r_one, vf::precision::exact);
        s_sess[0].mtp_enabled = true;
        const int32_t ra0 = static_cast<int32_t>(mx::argmax(rl0, -1).item<uint32_t>());
        const auto rs1 = forward_mtp_verify(model, s_sess[1], r_two, vf::precision::exact);
        check(r_bres[0].emitted.size() == 1 && r_bres[0].emitted[0] == ra0 &&
                  r_bres[1].emitted == rs1.emitted,
              "ragged [1,2] forward_mtp_verify_batch must match W=1");
    }

    // 4. H=64, head_dim=128, T=64 through forward_prefill_cohort must hit percore_v_epilogue (+L_kda) at 0 ULP.
    {
        BailingV3Config cfg64 = BailingV3Config::mini_air();
        cfg64.num_hidden_layers = 1;
        cfg64.layer_group_size = 2;
        cfg64.first_k_dense_replace = 1;
        cfg64.num_nextn_layers = 0;
        cfg64.num_heads = 64;
        cfg64.head_dim = 128;
        cfg64.hidden_size = 128;
        cfg64.dense_inter_size = 128;
        cfg64.routed_swiglu_limits = {0.0f};
        cfg64.shared_swiglu_limits = {0.0f};
        cfg64.validate();
        BailingModel m64 = build_synth_model(cfg64, 9164, false);

        std::vector<int32_t> p64(64);
        for (int i = 0; i < 64; ++i) p64[static_cast<size_t>(i)] = (i * 7 + 3) % cfg64.vocab_size;

        BailingSession s64_on(cfg64, LatentKvMode::bf16);
        BailingSession s64_off(cfg64, LatentKvMode::bf16);
        const std::array<PrefillLane, 1> lane_on = {{{&s64_on, p64}}};
        const std::array<PrefillLane, 1> lane_off = {{{&s64_off, p64}}};

        const uint64_t e0 = kda_percore_v_epilogue_dispatch_count();
        Array out_on = forward_prefill_cohort(m64, lane_on, vf::precision::exact);
        check(kda_percore_v_epilogue_dispatch_count() == e0 + 1,
              "forward_prefill_cohort H=64 T=64 must dispatch percore_v_epilogue (+L_kda)");

        Array out_off(0.0f);
        {
            ScopedEnv disable("VESPERFORGE_BAILING_KDA_FUSED_EPILOGUE", "0");
            const uint64_t e_off = kda_percore_v_epilogue_dispatch_count();
            out_off = forward_prefill_cohort(m64, lane_off, vf::precision::exact);
            check(kda_percore_v_epilogue_dispatch_count() == e_off,
                  "forward_prefill_cohort H=64 T=64 ENV=0 must not dispatch percore_v_epilogue");
        }
        check(bits_equal(out_on, out_off),
              "forward_prefill_cohort H=64 T=64 epilogue must match ENV=0 at 0 ULP");
    }

    std::cout << "PASS test_kda_head128_cohort_and_epilogue_production_entrypoints\n";
}

void test_mla_decode_batch_and_mtp_prefix_kv_batch_0ulp() {
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    struct ScopedEnv {
        std::string key;
        std::string prev;
        bool had = false;
        ScopedEnv(const char* k, const char* v) : key(k) {
            if (const char* old = std::getenv(k)) {
                had = true;
                prev = old;
            }
            setenv(k, v, 1);
        }
        ~ScopedEnv() {
            if (had) setenv(key.c_str(), prev.c_str(), 1);
            else unsetenv(key.c_str());
        }
    };

    BailingV3Config cfg = BailingV3Config::mini_flash();
    cfg.num_heads = 32;
    cfg.kv_lora_rank = 512;
    cfg.qk_nope_dim = 128;
    cfg.qk_rope_dim = 64;
    cfg.v_head_dim = 128;
    cfg.kv_page_rows = 256;
    cfg.num_nextn_layers = 1;
    cfg.validate();
    BailingModel model = build_synth_model(cfg, 9527, false);

    // 1. W=4 decode + MTP draft + MTP verify with mixed kept={1,2,2,1} across BF16 and q8_0 pools.
    for (auto mode : {LatentKvMode::bf16, LatentKvMode::q8_0}) {
        const std::array<std::vector<int32_t>, 4> prompts = {{
            {3, 7, 11},
            {5, 13, 19, 23, 29},
            {2, 4, 6, 8, 10, 12, 14},
            {9, 18, 27, 36},
        }};
        std::vector<BailingSession> b_sess, s_sess, off_sess;
        std::array<int32_t, 4> cur_tok{};
        std::array<int32_t, 4> truth_next{};
        for (int i = 0; i < 4; ++i) {
            b_sess.emplace_back(cfg, mode);
            s_sess.emplace_back(cfg, mode);
            off_sess.emplace_back(cfg, mode);
            b_sess.back().mtp_enabled = true;
            s_sess.back().mtp_enabled = true;
            off_sess.back().mtp_enabled = true;
            Array lb = forward_prefill(model, b_sess.back(), prompts[static_cast<size_t>(i)], vf::precision::exact);
            Array ls = forward_prefill(model, s_sess.back(), prompts[static_cast<size_t>(i)], vf::precision::exact);
            Array lo = forward_prefill(model, off_sess.back(), prompts[static_cast<size_t>(i)], vf::precision::exact);
            check(bits_equal(lb, ls) && bits_equal(lb, lo), "batched MLA prefill parity");
            cur_tok[static_cast<size_t>(i)] = static_cast<int32_t>(mx::argmax(lb, -1).item<uint32_t>());
        }

        // Plain batched decode step: hits mla_decode_paged_2pass_batch (+L_mla) and mtp_prefix_kv_batch (+1).
        std::vector<BailingSession*> b_ptrs{&b_sess[0], &b_sess[1], &b_sess[2], &b_sess[3]};
        std::vector<BailingSession*> off_ptrs{&off_sess[0], &off_sess[1], &off_sess[2], &off_sess[3]};
        const uint64_t mla_d0 = bailing_mla_decode_batch_dispatch_count();
        const uint64_t mtp_d0 = bailing_mtp_prefix_kv_batch_dispatch_count();
        Array dec_b = forward_decode_batch(model, b_ptrs, cur_tok, vf::precision::exact);
        check(bailing_mla_decode_batch_dispatch_count() == mla_d0 + static_cast<uint64_t>(cfg.num_mla_slots() - 1),
              "forward_decode_batch W=4 must dispatch mla_decode_paged_2pass_batch");
        check(bailing_mtp_prefix_kv_batch_dispatch_count() == mtp_d0 + 1u,
              "forward_decode_batch W=4 must dispatch mtp_prefix_kv_batch");

        Array dec_off(0.0f);
        {
            ScopedEnv dis_mla("VESPERFORGE_BAILING_MLA_DECODE_BATCH", "0");
            ScopedEnv dis_mtp("VESPERFORGE_BAILING_MTP_PREFIX_KV_BATCH", "0");
            const uint64_t mla_off0 = bailing_mla_decode_batch_dispatch_count();
            const uint64_t mtp_off0 = bailing_mtp_prefix_kv_batch_dispatch_count();
            dec_off = forward_decode_batch(model, off_ptrs, cur_tok, vf::precision::exact);
            check(bailing_mla_decode_batch_dispatch_count() == mla_off0, "ENV=0 mla decode batch 0 hits");
            check(bailing_mtp_prefix_kv_batch_dispatch_count() == mtp_off0, "ENV=0 mtp prefix kv batch 0 hits");
        }
        std::vector<Array> dec_w1;
        for (int i = 0; i < 4; ++i) {
            std::vector<BailingSession*> one{&s_sess[static_cast<size_t>(i)]};
            dec_w1.push_back(forward_decode_batch(model, one, {&cur_tok[static_cast<size_t>(i)], 1}, vf::precision::exact));
            cur_tok[static_cast<size_t>(i)] = static_cast<int32_t>(mx::argmax(dec_w1.back(), -1).item<uint32_t>());
        }
        check(bits_equal(dec_b, mx::concatenate(dec_w1, 0)) && bits_equal(dec_b, dec_off),
              "W=4 decode batch must match W=1 and ENV=0 at 0-ULP");

        // MTP draft batch: hits mla_decode_paged_2pass_batch (+1) at 0-ULP vs single-lane draft.
        std::array<MtpDraftLane, 4> dlanes = {{
            {&b_sess[0], &b_sess[0].last_hidden(), cur_tok[0], b_sess[0].position() - 1},
            {&b_sess[1], &b_sess[1].last_hidden(), cur_tok[1], b_sess[1].position() - 1},
            {&b_sess[2], &b_sess[2].last_hidden(), cur_tok[2], b_sess[2].position() - 1},
            {&b_sess[3], &b_sess[3].last_hidden(), cur_tok[3], b_sess[3].position() - 1},
        }};
        const uint64_t draft_m0 = bailing_mla_decode_batch_dispatch_count();
        const auto d_got = forward_mtp_draft_batch(model, dlanes, vf::precision::exact);
        check(bailing_mla_decode_batch_dispatch_count() == draft_m0 + 1u,
              "forward_mtp_draft_batch W=4 must dispatch mla_decode_paged_2pass_batch");
        for (int i = 0; i < 4; ++i) {
            const auto d_ref = forward_mtp_draft(
                model, s_sess[static_cast<size_t>(i)], s_sess[static_cast<size_t>(i)].last_hidden(),
                cur_tok[static_cast<size_t>(i)], s_sess[static_cast<size_t>(i)].position() - 1, vf::precision::exact);
            check(d_got[static_cast<size_t>(i)].draft_token == d_ref.draft_token,
                  "forward_mtp_draft_batch must match single-lane draft");
            BailingSession probe = s_sess[static_cast<size_t>(i)];
            std::vector<BailingSession*> one{&probe};
            Array ln = forward_decode_batch(model, one, {&cur_tok[static_cast<size_t>(i)], 1}, vf::precision::exact);
            truth_next[static_cast<size_t>(i)] = static_cast<int32_t>(mx::argmax(ln, -1).item<uint32_t>());
        }

        // MTP verify batch with mixed kept = {1, 2, 2, 1}: lanes 1 and 2 accept -> mtp_prefix_kv_batch (+1).
        const std::array<std::vector<int32_t>, 4> vtoks = {{
            {cur_tok[0], (truth_next[0] + 1) % cfg.vocab_size},  // reject -> kept = 1
            {cur_tok[1], truth_next[1]},                         // accept -> kept = 2
            {cur_tok[2], truth_next[2]},                         // accept -> kept = 2
            {cur_tok[3], (truth_next[3] + 1) % cfg.vocab_size},  // reject -> kept = 1
        }};
        const std::array<PrefillLane, 4> vlanes = {{
            {&b_sess[0], vtoks[0]},
            {&b_sess[1], vtoks[1]},
            {&b_sess[2], vtoks[2]},
            {&b_sess[3], vtoks[3]},
        }};
        const uint64_t mv0 = bailing_mtp_prefix_kv_batch_dispatch_count();
        const auto v_got = forward_mtp_verify_batch(model, vlanes, vf::precision::exact);
        check(bailing_mtp_prefix_kv_batch_dispatch_count() == mv0 + 1u,
              "forward_mtp_verify_batch with kept={1,2,2,1} must dispatch mtp_prefix_kv_batch +1");
        const std::array<int, 4> expected_kept{1, 2, 2, 1};
        for (int i = 0; i < 4; ++i) {
            const auto v_ref = forward_mtp_verify(
                model, s_sess[static_cast<size_t>(i)], vtoks[static_cast<size_t>(i)], vf::precision::exact);
            check(v_got[static_cast<size_t>(i)].kept_inputs == expected_kept[static_cast<size_t>(i)],
                  "verify batch kept count mismatch");
            check(v_got[static_cast<size_t>(i)].emitted == v_ref.emitted,
                  "verify batch emitted tokens mismatch vs single-lane");
            // Next-step draft after verify confirms MTP KV pool parity at 0-ULP.
            const int32_t next_tok = v_got[static_cast<size_t>(i)].emitted.back();
            const auto db = forward_mtp_draft(
                model, b_sess[static_cast<size_t>(i)], b_sess[static_cast<size_t>(i)].last_hidden(),
                next_tok, b_sess[static_cast<size_t>(i)].position() - 1, vf::precision::exact);
            const auto ds = forward_mtp_draft(
                model, s_sess[static_cast<size_t>(i)], s_sess[static_cast<size_t>(i)].last_hidden(),
                next_tok, s_sess[static_cast<size_t>(i)].position() - 1, vf::precision::exact);
            check(db.draft_token == ds.draft_token,
                  "post-verify MTP draft must match single-lane after batched prefix KV update");
        }
    }

    std::cout << "PASS test_mla_decode_batch_and_mtp_prefix_kv_batch_0ulp\n";
}

void test_moe_fast_epilogue_and_no_raw_p_0ulp() {
    if (!mx::metal::is_available()) {
        return;
    }
    const mx::Device prev_dev = mx::default_device();
    struct ScopedEnv {
        std::string key;
        std::string prev;
        bool had = false;
        explicit ScopedEnv(const char* k) : key(k) {
            if (const char* old = std::getenv(k)) {
                had = true;
                prev = old;
            }
        }
        void set(const char* v) const { setenv(key.c_str(), v, 1); }
        ~ScopedEnv() {
            if (had) setenv(key.c_str(), prev.c_str(), 1);
            else unsetenv(key.c_str());
        }
    };
    struct DevGuard {
        mx::Device dev;
        ~DevGuard() { mx::set_default_device(dev); }
    } dev_guard{prev_dev};

    ScopedEnv env_fast("VESPERFORGE_BAILING_MOE_FAST_EPILOGUE");
    ScopedEnv env_fused("VESPERFORGE_BAILING_FUSED_OPS");
    ScopedEnv env_vec("VESPERFORGE_BAILING_MOE_WSUM_VEC");
    env_fast.set("1");
    env_fused.set("1");
    env_vec.set("1");
    mx::set_default_device(mx::Device::gpu);

    auto exact_memcmp = [](const Array& a_in, const Array& b_in) {
        if (a_in.shape() != b_in.shape() || a_in.dtype() != b_in.dtype()) {
            return false;
        }
        Array a = mx::contiguous(a_in);
        Array b = mx::contiguous(b_in);
        mx::eval({a, b});
        mx::synchronize();
        return a.nbytes() == b.nbytes() &&
               (a.nbytes() == 0 || std::memcmp(a.data<void>(), b.data<void>(), a.nbytes()) == 0);
    };

    // (b) rows == 0 guards on both alf_lb_route_metal and moe_weighted_sum_add (BF16 & FP32).
    {
        Array empty_logits = mx::zeros({0, 512}, mx::float32);
        Array bias = mx::zeros({512}, mx::float32);
        const uint64_t r0 = bailing_moe_route_no_raw_p_dispatch_count();
        auto r_no_p = alf_lb_route_metal(empty_logits, bias, 2.5f, false);
        auto r_with_p = alf_lb_route_metal(empty_logits, bias, 2.5f, true);
        mx::eval({r_no_p.expert_ids, r_no_p.weights, r_with_p.expert_ids, r_with_p.weights, r_with_p.raw_p});
        check(bailing_moe_route_no_raw_p_dispatch_count() == r0,
              "alf_lb_route_metal rows==0 must record 0 dispatches");
        check(r_no_p.expert_ids.shape() == mx::Shape{0, 8} &&
                  r_no_p.weights.shape() == mx::Shape{0, 8} &&
                  r_with_p.raw_p.shape() == mx::Shape{0, 512},
              "alf_lb_route_metal rows==0 output shape mismatch");

        Array empty_r = mx::zeros({0, 8, 64}, mx::bfloat16);
        Array empty_w = mx::zeros({0, 8}, mx::float32);
        Array empty_s_bf16 = mx::zeros({0, 64}, mx::bfloat16);
        Array empty_s_f32 = mx::zeros({0, 64}, mx::float32);
        const uint64_t b0 = bailing_moe_wsum_add_bf16_dispatch_count();
        Array o_bf16 = moe_weighted_sum_add(empty_r, empty_w, empty_s_bf16);
        Array o_f32 = moe_weighted_sum_add(empty_r, empty_w, empty_s_f32);
        Array o_direct = moe_weighted_sum_add_vec4_metal(empty_r, empty_w, empty_s_bf16);
        mx::eval({o_bf16, o_f32, o_direct});
        check(bailing_moe_wsum_add_bf16_dispatch_count() == b0,
              "moe_weighted_sum_add rows==0 must record 0 BF16 dispatches");
        check(o_bf16.shape() == mx::Shape{0, 64} && o_bf16.dtype() == mx::bfloat16 &&
                  o_f32.shape() == mx::Shape{0, 64} && o_direct.shape() == mx::Shape{0, 64},
              "moe_weighted_sum_add rows==0 output shape mismatch");
    }

    // (a) 1D flat slice mx::eval with hard assertion row_contiguous && offset()==4u &&
    //     uintptr_t%16u==4u + dispatch counter +1 + ENV=0 0-ULP parity.
    {
        constexpr int M = 16, K = 8, D = 2048;  // D/4 = 512 > tg(256) exercises multi-TG 2D grid.x
        std::mt19937 rng(9801);
        Array logits_base = rand_f32({M, 512}, rng, 6.0f);
        Array bias = rand_f32({512}, rng, 0.5f);
        Array r_base = rand_bf16({M, K, D}, rng, 0.7f);
        Array w_base = rand_f32({M, K}, rng, 0.3f);
        Array s_bf16_base = rand_bf16({M, D}, rng, 0.7f);
        mx::eval({logits_base, bias, r_base, w_base, s_bf16_base});

        // 1D flat slice for FP32 logits (shift by 1 float = 4 bytes) and BF16 r/s (shift by 2 bf16 = 4 bytes).
        const int ln = static_cast<int>(logits_base.size());
        const int rn = static_cast<int>(r_base.size());
        const int sn = static_cast<int>(s_bf16_base.size());
        Array l_cat = mx::concatenate({mx::zeros({1}, mx::float32), mx::reshape(logits_base, {ln})}, 0);
        Array r_cat = mx::concatenate({mx::zeros({2}, mx::bfloat16), mx::reshape(r_base, {rn})}, 0);
        Array s_cat = mx::concatenate({mx::zeros({2}, mx::bfloat16), mx::reshape(s_bf16_base, {sn})}, 0);
        mx::eval({l_cat, r_cat, s_cat});
        Array l_off4 = mx::reshape(mx::slice(l_cat, {1}, {1 + ln}), {M, 512});
        Array r_off4 = mx::reshape(mx::slice(r_cat, {2}, {2 + rn}), {M, K, D});
        Array s_off4 = mx::reshape(mx::slice(s_cat, {2}, {2 + sn}), {M, D});
        mx::eval({l_off4, r_off4, s_off4});

        check(l_off4.flags().row_contiguous && l_off4.offset() == 4u &&
                  (reinterpret_cast<uintptr_t>(l_off4.data<void>()) % 16u) == 4u,
              "logits 1D flat slice must satisfy row_contiguous && offset()==4u && uintptr_t%16u==4u");
        check(r_off4.flags().row_contiguous && r_off4.offset() == 4u &&
                  (reinterpret_cast<uintptr_t>(r_off4.data<void>()) % 16u) == 4u,
              "r_down 1D flat slice must satisfy row_contiguous && offset()==4u && uintptr_t%16u==4u");
        check(s_off4.flags().row_contiguous && s_off4.offset() == 4u &&
                  (reinterpret_cast<uintptr_t>(s_off4.data<void>()) % 16u) == 4u,
              "s_down bf16 1D flat slice must satisfy row_contiguous && offset()==4u && uintptr_t%16u==4u");

        // Route no_raw_p offset=4u + counter +1 + 0-ULP vs emit_raw_p=true.
        const uint64_t r0 = bailing_moe_route_no_raw_p_dispatch_count();
        auto r_fast = alf_lb_route_metal(l_off4, bias, 2.5f, false);
        check(bailing_moe_route_no_raw_p_dispatch_count() == r0 + 1u,
              "alf_lb_route_metal(emit_raw_p=false) must increment route_no_raw_p counter +1");
        auto r_ref = alf_lb_route_metal(l_off4, bias, 2.5f, true);
        check(exact_memcmp(r_fast.expert_ids, r_ref.expert_ids) &&
                  exact_memcmp(r_fast.weights, r_ref.weights),
              "alf_lb_route_metal no_raw_p offset=4u 0-ULP mismatch");

        // wsum_add BF16 offset=4u + counter +1 + ENV=0 0-ULP.
        env_fast.set("1");
        const uint64_t b0 = bailing_moe_wsum_add_bf16_dispatch_count();
        const uint64_t v0 = bailing_moe_wsum_add_vec_dispatch_count();
        Array got_bf16 = moe_weighted_sum_add(r_off4, w_base, s_off4);
        check(bailing_moe_wsum_add_bf16_dispatch_count() == b0 + 1u &&
                  bailing_moe_wsum_add_vec_dispatch_count() == v0 + 1u,
              "moe_weighted_sum_add BF16 offset=4u must increment bf16 and vec4 counters +1");

        env_fast.set("0");
        const uint64_t b_off = bailing_moe_wsum_add_bf16_dispatch_count();
        Array ref_env0 = moe_weighted_sum_add(r_off4, w_base, s_off4);
        check(bailing_moe_wsum_add_bf16_dispatch_count() == b_off,
              "moe_weighted_sum_add BF16 ENV=0 must record 0 bf16 hits");
        Array ref_f32 = moe_weighted_sum_add(r_off4, w_base, mx::astype(s_off4, mx::float32));
        check(exact_memcmp(got_bf16, ref_env0) && exact_memcmp(got_bf16, ref_f32),
              "moe_weighted_sum_add BF16 offset=4u must match ENV=0 and FP32 at 0-ULP");

        // Also verify scalar BF16 path (M < 16 and non-multiple-of-4 D=10) via 2D grid.
        env_fast.set("1");
        for (const auto [sm, sd] : std::array<std::pair<int, int>, 2>{{{4, 64}, {16, 10}}}) {
            Array rs = rand_bf16({sm, K, sd}, rng, 0.5f);
            Array ws = rand_f32({sm, K}, rng, 0.3f);
            Array ss = rand_bf16({sm, sd}, rng, 0.5f);
            mx::eval({rs, ws, ss});
            const uint64_t bs0 = bailing_moe_wsum_add_bf16_dispatch_count();
            Array os_got = moe_weighted_sum_add(rs, ws, ss);
            check(bailing_moe_wsum_add_bf16_dispatch_count() == bs0 + 1u,
                  "scalar BF16 moe_weighted_sum_add must increment bf16 counter +1");
            Array os_ref = moe_weighted_sum_add(rs, ws, mx::astype(ss, mx::float32));
            check(exact_memcmp(os_got, os_ref), "scalar BF16 moe_weighted_sum_add 0-ULP mismatch");
        }
    }

    // (c) Row isolation for qNaN / +Inf / -Inf / 0x0001 subnormal / -0.0.
    {
        constexpr int M = 16, K = 8, D = 64;
        std::vector<uint16_t> r_u16(static_cast<size_t>(M * K * D), 0u);
        std::vector<float> w_f32(static_cast<size_t>(M * K), 0.125f);
        std::vector<uint16_t> s_u16(static_cast<size_t>(M * D), 0u);
        auto f32_to_bf16_bits = [](float v) -> uint16_t {
            const uint32_t u = std::bit_cast<uint32_t>(v);
            return static_cast<uint16_t>(u >> 16);
        };
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < K; ++k) {
                w_f32[static_cast<size_t>(m * K + k)] =
                    (m == 5) ? 0.0f : (0.05f * static_cast<float>((m + k) % 7 + 1));
                for (int d = 0; d < D; ++d) {
                    const size_t idx = static_cast<size_t>((m * K + k) * D + d);
                    if (m == 1) r_u16[idx] = 0x8000u;              // -0.0
                    else if (m == 2 && k == 3 && d == 5) r_u16[idx] = 0x7fc0u;  // qNaN
                    else if (m == 3 && k == 1 && d == 7) r_u16[idx] = 0x7f80u;  // +Inf
                    else if (m == 4 && k == 2 && d == 9) r_u16[idx] = 0xff80u;  // -Inf
                    else if (m == 5) r_u16[idx] = 0x0000u;         // +0.0 so s_down 0x0001 survives
                    else r_u16[idx] = f32_to_bf16_bits(static_cast<float>((idx % 17u) - 8) * 0.25f);
                }
            }
            for (int d = 0; d < D; ++d) {
                const size_t idx = static_cast<size_t>(m * D + d);
                if (m == 1) s_u16[idx] = 0x8000u;                  // -0.0
                else if (m == 2 && d == 11) s_u16[idx] = 0x7fc0u;  // qNaN
                else if (m == 3 && d == 13) s_u16[idx] = 0x7f80u;  // +Inf
                else if (m == 4 && d == 15) s_u16[idx] = 0xff80u;  // -Inf
                else if (m == 5) s_u16[idx] = 0x0001u;             // smallest positive BF16 subnormal
                else s_u16[idx] = f32_to_bf16_bits(static_cast<float>((idx % 13u) - 6) * 0.25f);
            }
        }
        Array r_arr = mx::view(Array(r_u16.data(), {M, K, D}, mx::uint16), mx::bfloat16);
        Array w_arr(w_f32.data(), {M, K}, mx::float32);
        Array s_arr = mx::view(Array(s_u16.data(), {M, D}, mx::uint16), mx::bfloat16);
        mx::eval({r_arr, w_arr, s_arr});

        env_fast.set("1");
        Array got = moe_weighted_sum_add(r_arr, w_arr, s_arr);
        Array ref_f32 = moe_weighted_sum_add(r_arr, w_arr, mx::astype(s_arr, mx::float32));
        check(exact_memcmp(got, ref_f32), "row isolation BF16 wsum_add must match FP32 at 0-ULP");

        // Verify -0.0 row yields +0.0, 0x0001 subnormal row matches FP32 ref bit-for-bit and stays finite,
        // and finite rows remain unpoisoned by qNaN/Inf rows.
        Array row1_u16 = mx::view(mx::contiguous(mx::slice(got, {1, 0}, {2, D})), mx::uint16);
        Array row5_u16 = mx::view(mx::contiguous(mx::slice(got, {5, 0}, {6, D})), mx::uint16);
        Array row5_ref_u16 = mx::view(mx::contiguous(mx::slice(ref_f32, {5, 0}, {6, D})), mx::uint16);
        Array fin_rows = mx::slice(got, {5, 0}, {M, D});
        mx::eval({row1_u16, row5_u16, row5_ref_u16, fin_rows});
        for (int d = 0; d < D; ++d) {
            check(row1_u16.data<uint16_t>()[d] == 0x0000u,
                  "row 1 (-0.0 with positive weights) must produce +0.0");
            check(row5_u16.data<uint16_t>()[d] == row5_ref_u16.data<uint16_t>()[d],
                  "row 5 (0x0001 subnormal) must match FP32 ref bit-for-bit");
        }
        check(mx::all(mx::isfinite(mx::astype(fin_rows, mx::float32))).item<bool>(),
              "finite and subnormal rows must remain unpoisoned by qNaN/Inf rows");

        // Router row isolation with qNaN, +Inf, -Inf, subnormal, -0.0.
        std::vector<float> l_iso(static_cast<size_t>(M * 512), 0.1f);
        for (int e = 0; e < 512; ++e) {
            l_iso[static_cast<size_t>(1 * 512 + e)] = -0.0f;
            l_iso[static_cast<size_t>(2 * 512 + e)] = std::numeric_limits<float>::quiet_NaN();
            l_iso[static_cast<size_t>(3 * 512 + e)] = std::numeric_limits<float>::infinity();
            l_iso[static_cast<size_t>(4 * 512 + e)] = -std::numeric_limits<float>::infinity();
            l_iso[static_cast<size_t>(5 * 512 + e)] = std::bit_cast<float>(0x00010000u);
        }
        Array l_iso_arr(l_iso.data(), {M, 512}, mx::float32);
        Array b_zero = mx::zeros({512}, mx::float32);
        auto rt_no_p = alf_lb_route_metal(l_iso_arr, b_zero, 2.5f, false);
        auto rt_with_p = alf_lb_route_metal(l_iso_arr, b_zero, 2.5f, true);
        check(exact_memcmp(rt_no_p.expert_ids, rt_with_p.expert_ids) &&
                  exact_memcmp(rt_no_p.weights, rt_with_p.weights),
              "router row isolation no_raw_p vs with_raw_p 0-ULP mismatch");
        Array r2_ids = mx::slice(rt_no_p.expert_ids, {2, 0}, {3, 8});
        Array r_fin_w = mx::slice(rt_no_p.weights, {6, 0}, {M, 8});
        mx::eval({r2_ids, r_fin_w});
        check(bits_equal(r2_ids, mx::reshape(mx::arange(8, mx::uint32), {1, 8})),
              "router qNaN row must still emit valid expert IDs [0..7]");
        check(mx::all(mx::isfinite(r_fin_w)).item<bool>(),
              "router finite rows must stay unpoisoned");
    }

    // (d) FP32 vs BF16 shared_down 0-ULP through moe_layer_forward + CPU negative guard.
    {
        BailingV3Config cfg = BailingV3Config::ling32_air();
        cfg.hidden_size = 128;
        cfg.moe_inter_size = 128;
        cfg.num_hidden_layers = 2;
        cfg.first_k_dense_replace = 0;
        cfg.routed_swiglu_limits = {5.0f, 5.0f};
        cfg.shared_swiglu_limits = {5.0f, 5.0f};

        std::mt19937 rng(9802);
        MoeLayerWeights moe;
        moe.gate = make_dense_linear(cfg.num_experts, cfg.hidden_size, rng, 0.2f);
        moe.expert_bias = rand_f32({cfg.num_experts}, rng, 0.1f);
        // Use small affine expert bank to keep 512-expert synthetic test fast.
        Array wg = rand_f32({cfg.num_experts, cfg.moe_inter_size, cfg.hidden_size}, rng, 0.1f);
        Array wu = rand_f32({cfg.num_experts, cfg.moe_inter_size, cfg.hidden_size}, rng, 0.1f);
        Array wd = rand_f32({cfg.num_experts, cfg.hidden_size, cfg.moe_inter_size}, rng, 0.1f);
        moe.gate_bank = quantize_expert_bank_affine(wg, 4, 64);
        moe.up_bank = quantize_expert_bank_affine(wu, 4, 64);
        moe.down_bank = quantize_expert_bank_affine(wd, 4, 64);
        moe.shared_gate = make_fp8_linear(cfg.moe_inter_size, cfg.hidden_size, rng);
        moe.shared_up = make_fp8_linear(cfg.moe_inter_size, cfg.hidden_size, rng);
        moe.shared_down = make_fp8_linear(cfg.hidden_size, cfg.moe_inter_size, rng);

        Array x = rand_bf16({16, cfg.hidden_size}, rng, 0.4f);
        mx::eval(x);

        // 1. FP8 shared_down in prefill (exact_lanes=false, rows=16): hits both counters +1, 0-ULP vs ENV=0.
        env_fast.set("1");
        const uint64_t r0 = bailing_moe_route_no_raw_p_dispatch_count();
        const uint64_t b0 = bailing_moe_wsum_add_bf16_dispatch_count();
        Array out_fp8_on = moe_layer_forward(x, moe, cfg, 0, /*exact_lanes=*/false);
        check(bailing_moe_route_no_raw_p_dispatch_count() == r0 + 1u &&
                  bailing_moe_wsum_add_bf16_dispatch_count() == b0 + 1u,
              "moe_layer_forward FP8 shared_down prefill must hit route_no_raw_p and bf16 epilogue");
        env_fast.set("0");
        const uint64_t r_off = bailing_moe_route_no_raw_p_dispatch_count();
        const uint64_t b_off = bailing_moe_wsum_add_bf16_dispatch_count();
        Array out_fp8_off = moe_layer_forward(x, moe, cfg, 0, /*exact_lanes=*/false);
        check(bailing_moe_route_no_raw_p_dispatch_count() == r_off &&
                  bailing_moe_wsum_add_bf16_dispatch_count() == b_off,
              "moe_layer_forward ENV=0 must record 0 fast hits");
        check(exact_memcmp(out_fp8_on, out_fp8_off),
              "moe_layer_forward FP8 shared_down BF16 vs FP32 must be 0-ULP");

        // 2. Affine BF16-scale shared_down: hits both counters +1, 0-ULP vs ENV=0.
        auto q_aff = mx::quantize(rand_bf16({cfg.hidden_size, cfg.moe_inter_size}, rng, 0.15f),
                                  64, 4, "affine");
        moe.shared_down = LinearWeight::make_affine(q_aff[0], q_aff[1], q_aff[2], 4, 64);
        env_fast.set("1");
        const uint64_t ra0 = bailing_moe_route_no_raw_p_dispatch_count();
        const uint64_t ba0 = bailing_moe_wsum_add_bf16_dispatch_count();
        Array out_aff_on = moe_layer_forward(x, moe, cfg, 0, /*exact_lanes=*/false);
        check(bailing_moe_route_no_raw_p_dispatch_count() == ra0 + 1u &&
                  bailing_moe_wsum_add_bf16_dispatch_count() == ba0 + 1u,
              "moe_layer_forward affine BF16 shared_down must hit both fast counters");
        env_fast.set("0");
        Array out_aff_off = moe_layer_forward(x, moe, cfg, 0, /*exact_lanes=*/false);
        check(exact_memcmp(out_aff_on, out_aff_off),
              "moe_layer_forward affine shared_down BF16 vs FP32 must be 0-ULP");

        // 3. Dense FP32 shared_down: retains FP32 epilogue branch (+0 bf16 hits), 0-ULP vs ENV=0.
        moe.shared_down = LinearWeight::make_dense(
            rand_f32({cfg.hidden_size, cfg.moe_inter_size}, rng, 0.15f));
        env_fast.set("1");
        const uint64_t rf0 = bailing_moe_route_no_raw_p_dispatch_count();
        const uint64_t bf0 = bailing_moe_wsum_add_bf16_dispatch_count();
        Array out_f32w_on = moe_layer_forward(x, moe, cfg, 0, /*exact_lanes=*/false);
        check(bailing_moe_route_no_raw_p_dispatch_count() == rf0 + 1u &&
                  bailing_moe_wsum_add_bf16_dispatch_count() == bf0,
              "moe_layer_forward FP32 dense shared_down must keep FP32 epilogue (+0 bf16 hits)");
        env_fast.set("0");
        Array out_f32w_off = moe_layer_forward(x, moe, cfg, 0, /*exact_lanes=*/false);
        check(exact_memcmp(out_f32w_on, out_f32w_off),
              "moe_layer_forward FP32 dense shared_down must be 0-ULP vs ENV=0");

        // 4. CPU negative guard: 0 fast hits on both route_no_raw_p and bf16 epilogue, 0-ULP vs FP32.
        env_fast.set("1");
        mx::set_default_device(mx::Device::cpu);
        Array r_cpu = rand_bf16({16, 8, 64}, rng, 0.4f);
        Array w_cpu = rand_f32({16, 8}, rng, 0.2f);
        Array s_cpu_bf16 = rand_bf16({16, 64}, rng, 0.4f);
        Array x_cpu = rand_bf16({4, cfg.hidden_size}, rng, 0.4f);
        mx::eval({r_cpu, w_cpu, s_cpu_bf16, x_cpu});
        const uint64_t cr0 = bailing_moe_route_no_raw_p_dispatch_count();
        const uint64_t cb0 = bailing_moe_wsum_add_bf16_dispatch_count();
        auto cpu_route = alf_lb_route(x_cpu, moe.gate, moe.expert_bias, cfg, true, false);
        Array cpu_add_bf16 = moe_weighted_sum_add(r_cpu, w_cpu, s_cpu_bf16);
        Array cpu_add_f32 = moe_weighted_sum_add(r_cpu, w_cpu, mx::astype(s_cpu_bf16, mx::float32));
        mx::eval({cpu_route.expert_ids, cpu_route.weights, cpu_add_bf16, cpu_add_f32});
        check(bailing_moe_route_no_raw_p_dispatch_count() == cr0 &&
                  bailing_moe_wsum_add_bf16_dispatch_count() == cb0,
              "CPU negative guard must record 0 fast hits");
        check(exact_memcmp(cpu_add_bf16, cpu_add_f32),
              "CPU fallback BF16 vs FP32 s_down must be 0-ULP");
    }

    std::cout << "PASS test_moe_fast_epilogue_and_no_raw_p_0ulp\n";
}

void test_verify_cohort_hoist_0ulp_and_counts() {
    if (mx::default_device() != mx::Device::gpu) {
        return;
    }
    struct ScopedEnv {
        const char* name;
        std::string prev;
        bool had = false;
        explicit ScopedEnv(const char* n) : name(n) {
            if (const char* cur = std::getenv(n)) {
                had = true;
                prev = cur;
            }
        }
        void set(const char* v) { setenv(name, v, 1); }
        ~ScopedEnv() {
            if (had) setenv(name, prev.c_str(), 1);
            else unsetenv(name);
        }
    };

    auto cfg = BailingV3Config::mini_air();
    cfg.num_heads = 16;
    cfg.head_dim = 128;
    cfg.kv_lora_rank = 512;
    cfg.qk_nope_dim = 128;
    cfg.qk_rope_dim = 64;
    cfg.v_head_dim = 128;
    cfg.num_hidden_layers = 4;
    cfg.layer_group_size = 4;
    cfg.num_nextn_layers = 1;
    cfg.kv_page_rows = 256;

    uint64_t l_mla = 0;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (cfg.is_mla_layer(l)) ++l_mla;
    }
    check(l_mla > 0, "verify cohort hoist test requires >= 1 MLA layer");

    BailingModel model = build_synth_model(cfg, 28601, false);
    finish_weights(model, cfg.moe_inter_size);

    constexpr int W = 4;
    const std::array<std::vector<int32_t>, W> prompts{{
        {1, 5, 9, 13, 17},
        {2, 6, 10, 14, 18, 22, 26},
        {3, 7, 11, 15, 19, 23, 27, 31, 35},
        {4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44},
    }};
    std::vector<BailingSession> base_sessions;
    base_sessions.reserve(W);
    std::vector<PrefillLane> prefill_lanes;
    prefill_lanes.reserve(W);
    for (int i = 0; i < W; ++i) {
        base_sessions.emplace_back(cfg, LatentKvMode::bf16);
        base_sessions.back().mtp_enabled = true;
    }
    for (int i = 0; i < W; ++i) {
        prefill_lanes.push_back({&base_sessions[static_cast<size_t>(i)], prompts[static_cast<size_t>(i)]});
    }
    Array pf = mx::argmax(forward_prefill_cohort(model, prefill_lanes, vf::precision::exact), -1);
    mx::eval(pf);

    std::vector<MtpDraftLane> draft_lanes;
    draft_lanes.reserve(W);
    std::array<int32_t, W> first_tokens{};
    for (int i = 0; i < W; ++i) {
        first_tokens[static_cast<size_t>(i)] = static_cast<int32_t>(pf.data<uint32_t>()[i]);
        draft_lanes.push_back({&base_sessions[static_cast<size_t>(i)],
                               &base_sessions[static_cast<size_t>(i)].last_hidden(),
                               first_tokens[static_cast<size_t>(i)],
                               base_sessions[static_cast<size_t>(i)].position() - 1});
    }
    const auto drafts = forward_mtp_draft_batch(model, draft_lanes);

    std::array<std::vector<int32_t>, W> verify_tokens{};
    for (int i = 0; i < W; ++i) {
        verify_tokens[static_cast<size_t>(i)] = {
            first_tokens[static_cast<size_t>(i)],
            drafts[static_cast<size_t>(i)].draft_token,
        };
    }

    std::vector<BailingSession> sess_on = base_sessions;
    std::vector<BailingSession> sess_off = base_sessions;
    std::vector<PrefillLane> lanes_on, lanes_off;
    for (int i = 0; i < W; ++i) {
        lanes_on.push_back({&sess_on[static_cast<size_t>(i)], verify_tokens[static_cast<size_t>(i)]});
        lanes_off.push_back({&sess_off[static_cast<size_t>(i)], verify_tokens[static_cast<size_t>(i)]});
    }

    ScopedEnv hoist_env("VESPERFORGE_BAILING_MLA_COHORT_HOIST");
    hoist_env.set("1");
    const uint64_t lanes_on0 = bailing_mla_absorb_lanes_dispatch_count();
    const uint64_t rows_on0 = bailing_mla_absorb_rows_dispatch_count();
    const auto res_on = forward_mtp_verify_batch(model, lanes_on);
    check(bailing_mla_absorb_lanes_dispatch_count() == lanes_on0 + 2 * l_mla &&
              bailing_mla_absorb_rows_dispatch_count() == rows_on0,
          "HOIST=1 W=4 (lane_len=2, H=16) must absorb each MLA layer with two lane kernels");

    {
        // Joined lanes keep one uk and one uv row kernel per layer.
        ScopedEnv lanes_env("VESPERFORGE_BAILING_MLA_ABSORB_LANES");
        lanes_env.set("0");
        std::vector<BailingSession> sess_joined = base_sessions;
        std::vector<PrefillLane> lanes_joined;
        for (int i = 0; i < W; ++i) {
            lanes_joined.push_back({&sess_joined[static_cast<size_t>(i)], verify_tokens[static_cast<size_t>(i)]});
        }
        const uint64_t uk_on0 = bailing_mla_absorb_rows_uk_dispatch_count();
        const uint64_t uv_on0 = bailing_mla_absorb_rows_uv_dispatch_count();
        const auto res_joined = forward_mtp_verify_batch(model, lanes_joined);
        check(bailing_mla_absorb_rows_uk_dispatch_count() == uk_on0 + l_mla &&
                  bailing_mla_absorb_rows_uv_dispatch_count() == uv_on0 + l_mla,
              "LANES=0 W=4 (lane_len=2, R=8, H=16) must dispatch one uk and one uv kernel per layer");
        for (size_t i = 0; i < W; ++i) {
            check(res_joined[i].argmax == res_on[i].argmax &&
                      bits_equal(sess_joined[i].last_hidden(), sess_on[i].last_hidden()),
                  "LANES=1 vs LANES=0 verify must be 0-ULP bit-exact");
        }
    }

    hoist_env.set("0");
    const uint64_t uk_off0 = bailing_mla_absorb_rows_uk_dispatch_count();
    const uint64_t uv_off0 = bailing_mla_absorb_rows_uv_dispatch_count();
    const auto res_off = forward_mtp_verify_batch(model, lanes_off);
    check(bailing_mla_absorb_rows_uk_dispatch_count() == uk_off0 + W * l_mla,
          "HOIST=0 W=4 (lane_len=2) must dispatch per-lane R=2 uk W*L_mla times");
    check(bailing_mla_absorb_rows_uv_dispatch_count() == uv_off0 + W * l_mla,
          "HOIST=0 W=4 (lane_len=2) must dispatch per-lane R=2 uv W*L_mla times");

    const auto exact_memcmp = [](const Array& a, const Array& b) {
        Array ac = mx::contiguous(a);
        Array bc = mx::contiguous(b);
        mx::eval(ac, bc);
        return ac.dtype() == bc.dtype() && ac.shape() == bc.shape() &&
            ac.nbytes() == bc.nbytes() &&
            std::memcmp(ac.data<uint8_t>(), bc.data<uint8_t>(), ac.nbytes()) == 0;
    };
    for (size_t i = 0; i < W; ++i) {
        check(res_on[i].argmax == res_off[i].argmax &&
                  res_on[i].emitted == res_off[i].emitted &&
                  res_on[i].accepted_drafts == res_off[i].accepted_drafts &&
                  res_on[i].kept_inputs == res_off[i].kept_inputs,
              "HOIST=1 vs HOIST=0 verify outputs must match exactly");
        check(exact_memcmp(sess_on[i].last_hidden(), sess_off[i].last_hidden()),
              "HOIST=1 vs HOIST=0 last_hidden must be 0-ULP bit-exact");
    }

    // Exact cohorts of up to 32 rows match the per-lane path in both KV modes.
    for (const auto mode : {LatentKvMode::bf16, LatentKvMode::q8_0}) {
        for (const auto& rows : {std::array<int, W>{3, 3, 3, 3}, std::array<int, W>{1, 8, 2, 5},
                                 std::array<int, W>{8, 8, 8, 8}}) {
            std::array<std::vector<int32_t>, W> chunk;
            std::array<Array, 2> logits{Array(0.0f), Array(0.0f)};
            std::vector<BailingSession> sessions[2];
            for (size_t i = 0; i < W; ++i) {
                for (int t = 0; t < rows[i]; ++t) chunk[i].push_back((7 * t + 3 * static_cast<int>(i)) % cfg.vocab_size);
            }
            for (const int on : {0, 1}) {
                ScopedEnv lanes_env("VESPERFORGE_BAILING_MLA_ABSORB_LANES");
                ScopedEnv pack_env("VESPERFORGE_BAILING_KV_PACK");
                hoist_env.set(on ? "1" : "0");
                lanes_env.set(on ? "1" : "0");
                pack_env.set(on ? "1" : "0");
                for (int i = 0; i < W; ++i) sessions[on].emplace_back(cfg, mode);
                for (const auto* tokens : {&prompts, static_cast<const decltype(prompts)*>(&chunk)}) {
                    std::vector<PrefillLane> lanes;
                    for (size_t i = 0; i < W; ++i) lanes.push_back({&sessions[on][i], (*tokens)[i]});
                    const uint64_t before = bailing_mla_absorb_lanes_dispatch_count();
                    logits[static_cast<size_t>(on)] = forward_prefill_cohort(model, lanes, vf::precision::exact);
                    mx::eval(logits[static_cast<size_t>(on)]);
                    check(tokens == &prompts ||
                              bailing_mla_absorb_lanes_dispatch_count() == before + (on ? 2 * l_mla : 0),
                          "a cohort of short lanes must absorb each MLA layer with two lane kernels");
                }
            }
            check(exact_memcmp(logits[0], logits[1]), "short-lane cohort logits must be 0-ULP bit-exact");
            for (size_t i = 0; i < W; ++i) {
                check(exact_memcmp(sessions[0][i].last_hidden(), sessions[1][i].last_hidden()),
                      "short-lane cohort last_hidden must be 0-ULP bit-exact");
            }
        }
    }

    std::cout << "PASS test_verify_cohort_hoist_0ulp_and_counts\n";
}

void test_cohort_prefill_mtp_batch_and_ragged_kda_checks() {
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    struct ScopedEnv {
        std::string key;
        std::string prev;
        bool had = false;
        ScopedEnv(const char* k, const char* v) : key(k) {
            if (const char* old = std::getenv(k)) {
                had = true;
                prev = old;
            }
            setenv(k, v, 1);
        }
        ~ScopedEnv() {
            if (had) setenv(key.c_str(), prev.c_str(), 1);
            else unsetenv(key.c_str());
        }
    };
    const auto exact_memcmp = [](const Array& a, const Array& b) {
        Array ac = mx::contiguous(a);
        Array bc = mx::contiguous(b);
        mx::eval(ac, bc);
        return ac.dtype() == bc.dtype() && ac.shape() == bc.shape() &&
               ac.nbytes() == bc.nbytes() &&
               std::memcmp(ac.data<uint8_t>(), bc.data<uint8_t>(), ac.nbytes()) == 0;
    };
    const auto all_finite = [](const Array& a) {
        Array af = mx::astype(mx::contiguous(a), mx::float32);
        mx::eval(af);
        const float* p = af.data<float>();
        for (size_t i = 0; i < af.size(); ++i) {
            if (!std::isfinite(p[i])) return false;
        }
        return true;
    };

    BailingV3Config cfg = BailingV3Config::mini_flash();
    cfg.num_heads = 4;
    cfg.head_dim = 128;
    cfg.kv_lora_rank = 64;
    cfg.qk_nope_dim = 64;
    cfg.qk_rope_dim = 32;
    cfg.v_head_dim = 64;
    cfg.kv_page_rows = 256;
    cfg.num_nextn_layers = 1;
    cfg.validate();
    const uint64_t l_kda = static_cast<uint64_t>(cfg.num_kda_slots());
    check(l_kda > 0, "cohort prefill test requires >= 1 KDA layer");
    BailingModel model = build_synth_model(cfg, 29085, false);

    auto make_tokens = [&](int len, int seed) {
        std::vector<int32_t> out(static_cast<size_t>(len));
        for (int i = 0; i < len; ++i) {
            out[static_cast<size_t>(i)] = (seed + i * 17) % cfg.vocab_size;
        }
        return out;
    };

    // 1. pos==0 (rows==1 skip + rows>1 skip=1) and pos>0 continuation across W=4 ragged
    //    lengths (total_rows > 8), exact_lanes=true (0-ULP) and exact_lanes=false (c_bailing_prefill).
    {
        const std::array<std::vector<int32_t>, 4> chunk0{{
            make_tokens(1, 3),
            make_tokens(12, 11),
            make_tokens(37, 29),
            make_tokens(5, 47),
        }};
        const std::array<std::vector<int32_t>, 4> chunk1{{
            make_tokens(1, 61),
            make_tokens(12, 73),
            make_tokens(5, 89),
            make_tokens(63, 101),
        }};

        std::vector<BailingSession> s_on, s_off, s_w1;
        for (int i = 0; i < 4; ++i) {
            s_on.emplace_back(cfg, LatentKvMode::bf16);
            s_off.emplace_back(cfg, LatentKvMode::bf16);
            s_w1.emplace_back(cfg, LatentKvMode::bf16);
            s_on.back().mtp_enabled = true;
            s_off.back().mtp_enabled = true;
            s_w1.back().mtp_enabled = true;
        }

        for (int pass = 0; pass < 2; ++pass) {
            const auto& toks = (pass == 0) ? chunk0 : chunk1;
            std::array<PrefillLane, 4> lanes_on{{
                {&s_on[0], toks[0]}, {&s_on[1], toks[1]},
                {&s_on[2], toks[2]}, {&s_on[3], toks[3]},
            }};
            std::array<PrefillLane, 4> lanes_off{{
                {&s_off[0], toks[0]}, {&s_off[1], toks[1]},
                {&s_off[2], toks[2]}, {&s_off[3], toks[3]},
            }};

            const uint64_t mtp0 = bailing_mtp_prefix_kv_batch_dispatch_count();
            const uint64_t kda0 = kda_cohort_dispatch_count();
            Array out_on = forward_prefill_cohort(model, lanes_on, vf::precision::exact);
            check(bailing_mtp_prefix_kv_batch_dispatch_count() == mtp0 + 1u,
                  "forward_prefill_cohort MTP batch must dispatch +1 on pass " + std::to_string(pass));
            check(kda_cohort_dispatch_count() == kda0 + l_kda,
                  "forward_prefill_cohort ragged short KDA must dispatch +L_kda on pass " + std::to_string(pass));

            Array out_off(0.0f);
            {
                ScopedEnv dis_mtp("VESPERFORGE_BAILING_MTP_PREFIX_KV_BATCH", "0");
                ScopedEnv dis_kda("VESPERFORGE_BAILING_KDA_COHORT", "0");
                const uint64_t mtp_off0 = bailing_mtp_prefix_kv_batch_dispatch_count();
                const uint64_t kda_off0 = kda_cohort_dispatch_count();
                out_off = forward_prefill_cohort(model, lanes_off, vf::precision::exact);
                check(bailing_mtp_prefix_kv_batch_dispatch_count() == mtp_off0,
                      "ENV=0 must keep mtp prefix kv batch count +0");
                check(kda_cohort_dispatch_count() == kda_off0,
                      "ENV=0 must keep kda cohort count +0");
            }

            std::vector<Array> w1_parts;
            for (int i = 0; i < 4; ++i) {
                w1_parts.push_back(forward_prefill(model, s_w1[static_cast<size_t>(i)],
                                                   toks[static_cast<size_t>(i)], vf::precision::exact));
            }
            Array out_w1 = mx::concatenate(w1_parts, 0);
            check(bits_equal(out_on, out_off) && bits_equal(out_on, out_w1),
                  "forward_prefill_cohort exact logits must match ENV=0 and W=1 at 0 ULP");

            for (int i = 0; i < 4; ++i) {
                const auto& kv_on = s_on[static_cast<size_t>(i)].mla_kv(cfg.num_hidden_layers);
                const auto& kv_off = s_off[static_cast<size_t>(i)].mla_kv(cfg.num_hidden_layers);
                const auto& kv_w1 = s_w1[static_cast<size_t>(i)].mla_kv(cfg.num_hidden_layers);
                check(kv_on.length() == kv_off.length() && kv_on.length() == kv_w1.length(),
                      "MTP KV pool length mismatch after cohort prefill");
                check(s_on[static_cast<size_t>(i)].mtp_stats[4] == s_w1[static_cast<size_t>(i)].mtp_stats[4],
                      "MTP prefix row counter mismatch after cohort prefill");
                if (kv_on.length() > 0) {
                    auto [c_on, p_on] = kv_on.read_latent(kv_on.length());
                    auto [c_off, p_off] = kv_off.read_latent(kv_off.length());
                    auto [c_w1, p_w1] = kv_w1.read_latent(kv_w1.length());
                    check(exact_memcmp(c_on, c_off) && exact_memcmp(p_on, p_off) &&
                              exact_memcmp(c_on, c_w1) && exact_memcmp(p_on, p_w1),
                          "MTP KV pool must match ENV=0 and W=1 at 0 ULP");
                }
            }
        }

        // Post-prefill MTP draft confirms downstream parity.
        for (int i = 0; i < 4; ++i) {
            const int32_t tok = (19 + i * 7) % cfg.vocab_size;
            const auto d_on = forward_mtp_draft(model, s_on[static_cast<size_t>(i)],
                                                s_on[static_cast<size_t>(i)].last_hidden(),
                                                tok, s_on[static_cast<size_t>(i)].position() - 1,
                                                vf::precision::exact);
            const auto d_w1 = forward_mtp_draft(model, s_w1[static_cast<size_t>(i)],
                                                s_w1[static_cast<size_t>(i)].last_hidden(),
                                                tok, s_w1[static_cast<size_t>(i)].position() - 1,
                                                vf::precision::exact);
            check(d_on.draft_token == d_w1.draft_token,
                  "post-prefill MTP draft token mismatch");
        }

        // exact_lanes=false (c_bailing_prefill) dispatches batched NextN prefix KV and stays finite.
        const std::array<std::vector<int32_t>, 4> auto_toks{{
            make_tokens(18, 5), make_tokens(22, 13), make_tokens(16, 27), make_tokens(24, 39),
        }};
        std::vector<BailingSession> sa_on, sa_off;
        for (int i = 0; i < 4; ++i) {
            sa_on.emplace_back(cfg, LatentKvMode::bf16);
            sa_off.emplace_back(cfg, LatentKvMode::bf16);
            sa_on.back().mtp_enabled = true;
            sa_off.back().mtp_enabled = true;
        }
        std::array<PrefillLane, 4> la_on{{
            {&sa_on[0], auto_toks[0]}, {&sa_on[1], auto_toks[1]},
            {&sa_on[2], auto_toks[2]}, {&sa_on[3], auto_toks[3]},
        }};
        std::array<PrefillLane, 4> la_off{{
            {&sa_off[0], auto_toks[0]}, {&sa_off[1], auto_toks[1]},
            {&sa_off[2], auto_toks[2]}, {&sa_off[3], auto_toks[3]},
        }};
        const uint64_t ma0 = bailing_mtp_prefix_kv_batch_dispatch_count();
        Array auto_on = forward_prefill_cohort(model, la_on, vf::precision::c_bailing_prefill);
        check(bailing_mtp_prefix_kv_batch_dispatch_count() == ma0 + 1u,
              "c_bailing_prefill cohort must dispatch mtp prefix kv batch +1");
        Array auto_off(0.0f);
        {
            ScopedEnv dis_mtp("VESPERFORGE_BAILING_MTP_PREFIX_KV_BATCH", "0");
            auto_off = forward_prefill_cohort(model, la_off, vf::precision::c_bailing_prefill);
        }
        check(all_finite(auto_on) && all_finite(auto_off), "c_bailing_prefill logits must be finite");
        for (int i = 0; i < 4; ++i) {
            auto [c_on, p_on] = sa_on[static_cast<size_t>(i)].mla_kv(cfg.num_hidden_layers)
                .read_latent(sa_on[static_cast<size_t>(i)].mla_kv(cfg.num_hidden_layers).length());
            auto [c_off, p_off] = sa_off[static_cast<size_t>(i)].mla_kv(cfg.num_hidden_layers)
                .read_latent(sa_off[static_cast<size_t>(i)].mla_kv(cfg.num_hidden_layers).length());
            check(all_finite(c_on) && all_finite(p_on), "c_bailing_prefill MTP KV must be finite");
            const float c_err = mx::max(mx::abs(mx::astype(c_on, mx::float32) - mx::astype(c_off, mx::float32))).item<float>();
            const float p_err = mx::max(mx::abs(mx::astype(p_on, mx::float32) - mx::astype(p_off, mx::float32))).item<float>();
            check(c_err < 1e-1f && p_err < 1e-1f, "c_bailing_prefill batched MTP KV diverged from serial");
        }
    }

    // 2. 4B 1D slice (offset == 4u && %16 == 4) on enorm/hnorm/input_layernorm/kv_a_layernorm.
    {
        auto slice_4b_bf16 = [](const Array& src) {
            const int n = src.shape(0);
            Array padded = mx::concatenate({mx::zeros({2}, mx::bfloat16), src, mx::zeros({4}, mx::bfloat16)}, 0);
            mx::eval(padded);
            Array sliced = mx::slice(padded, {2}, {2 + n});
            mx::eval(sliced);
            return sliced;
        };
        MtpLayerWeights sliced_mtp = *model.mtp;
        sliced_mtp.enorm = slice_4b_bf16(model.mtp->enorm);
        sliced_mtp.hnorm = slice_4b_bf16(model.mtp->hnorm);
        sliced_mtp.input_layernorm = slice_4b_bf16(model.mtp->input_layernorm);
        sliced_mtp.mla.kv_a_layernorm = slice_4b_bf16(model.mtp->mla.kv_a_layernorm);

        std::mt19937 rng(29086);
        const std::array<int, 4> lens{12, 37, 5, 63};
        const std::array<int, 4> starts{0, 10, 20, 30};
        std::array<Array, 4> hs{Array(0.0f), Array(0.0f), Array(0.0f), Array(0.0f)};
        std::array<std::vector<int32_t>, 4> ts;
        for (int i = 0; i < 4; ++i) {
            hs[static_cast<size_t>(i)] = mx::astype(rand_f32({lens[static_cast<size_t>(i)], cfg.hidden_size}, rng), mx::bfloat16);
            mx::eval(hs[static_cast<size_t>(i)]);
            ts[static_cast<size_t>(i)] = make_tokens(lens[static_cast<size_t>(i)], 7 + i * 19);
        }

        auto run_slice = [&](bool enable_batch) {
            ScopedEnv env("VESPERFORGE_BAILING_MTP_PREFIX_KV_BATCH", enable_batch ? "1" : "0");
            std::vector<PagedLatentKvPool> pools;
            pools.reserve(4);
            for (int i = 0; i < 4; ++i) {
                pools.emplace_back(cfg.kv_lora_rank, cfg.qk_rope_dim, cfg.kv_page_rows, 256, LatentKvMode::bf16);
            }
            std::array<MtpPrefixKvLane, 4> lanes{{
                {&pools[0], hs[0], ts[0], starts[0]},
                {&pools[1], hs[1], ts[1], starts[1]},
                {&pools[2], hs[2], ts[2], starts[2]},
                {&pools[3], hs[3], ts[3], starts[3]},
            }};
            mtp_cache_prefix_kv_batch(model.embedding_table(), sliced_mtp, lanes, cfg, true);
            std::vector<std::pair<Array, Array>> res;
            for (int i = 0; i < 4; ++i) res.push_back(pools[static_cast<size_t>(i)].read_latent(pools[static_cast<size_t>(i)].length()));
            return res;
        };
        const uint64_t ms0 = bailing_mtp_prefix_kv_batch_dispatch_count();
        auto res_on = run_slice(true);
        check(bailing_mtp_prefix_kv_batch_dispatch_count() == ms0 + 1u,
              "4B 1D slice mtp_cache_prefix_kv_batch must dispatch +1");
        auto res_off = run_slice(false);
        for (int i = 0; i < 4; ++i) {
            check(exact_memcmp(res_on[static_cast<size_t>(i)].first, res_off[static_cast<size_t>(i)].first) &&
                      exact_memcmp(res_on[static_cast<size_t>(i)].second, res_off[static_cast<size_t>(i)].second),
                  "4B 1D slice mtp_cache_prefix_kv_batch must match ENV=0 at 0 ULP");
        }
    }

    // 3. Cross-lane qNaN isolation for mtp_cache_prefix_kv_batch and ragged vf_bailing_kda_cohort_apply_lanes.
    {
        std::mt19937 rng(29087);
        const std::array<int, 4> lens{12, 37, 5, 63};
        const std::array<int, 5> offsets{0, 12, 49, 54, 117};
        std::array<Array, 4> hs{Array(0.0f), Array(0.0f), Array(0.0f), Array(0.0f)};
        std::array<std::vector<int32_t>, 4> ts;
        for (int i = 0; i < 4; ++i) {
            hs[static_cast<size_t>(i)] = mx::astype(rand_f32({lens[static_cast<size_t>(i)], cfg.hidden_size}, rng), mx::bfloat16);
            mx::eval(hs[static_cast<size_t>(i)]);
            ts[static_cast<size_t>(i)] = make_tokens(lens[static_cast<size_t>(i)], 31 + i * 23);
        }
        std::array<Array, 4> hs_nan = hs;
        hs_nan[1] = mx::full({lens[1], cfg.hidden_size}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16);
        mx::eval(hs_nan[1]);

        auto run_mtp_nan = [&](const std::array<Array, 4>& in_h) {
            std::vector<PagedLatentKvPool> pools;
            pools.reserve(4);
            for (int i = 0; i < 4; ++i) {
                pools.emplace_back(cfg.kv_lora_rank, cfg.qk_rope_dim, cfg.kv_page_rows, 256, LatentKvMode::bf16);
            }
            std::array<MtpPrefixKvLane, 4> lanes{{
                {&pools[0], in_h[0], ts[0], 0},
                {&pools[1], in_h[1], ts[1], 16},
                {&pools[2], in_h[2], ts[2], 32},
                {&pools[3], in_h[3], ts[3], 48},
            }};
            mtp_cache_prefix_kv_batch(model.embedding_table(), *model.mtp, lanes, cfg, true);
            std::vector<std::pair<Array, Array>> res;
            for (int i = 0; i < 4; ++i) res.push_back(pools[static_cast<size_t>(i)].read_latent(pools[static_cast<size_t>(i)].length()));
            return res;
        };
        auto clean_mtp = run_mtp_nan(hs);
        auto poisoned_mtp = run_mtp_nan(hs_nan);
        for (int i : {0, 2, 3}) {
            check(all_finite(poisoned_mtp[static_cast<size_t>(i)].first) &&
                      all_finite(poisoned_mtp[static_cast<size_t>(i)].second) &&
                      exact_memcmp(clean_mtp[static_cast<size_t>(i)].first, poisoned_mtp[static_cast<size_t>(i)].first) &&
                      exact_memcmp(clean_mtp[static_cast<size_t>(i)].second, poisoned_mtp[static_cast<size_t>(i)].second),
                  "mtp_cache_prefix_kv_batch qNaN on lane 1 must not leak to healthy lanes");
        }

        const int H = cfg.num_heads;
        const int D = cfg.head_dim;
        const int P = H * D;
        const int total_t = offsets[4];
        Array q_raw = mx::astype(rand_f32({total_t, P}, rng), mx::bfloat16);
        Array k_raw = mx::astype(rand_f32({total_t, P}, rng), mx::bfloat16);
        Array v_raw = mx::astype(rand_f32({total_t, P}, rng), mx::bfloat16);
        Array f_raw = mx::astype(rand_f32({total_t, P}, rng), mx::bfloat16);
        Array g_raw = mx::astype(rand_f32({total_t, P}, rng), mx::bfloat16);
        Array b_raw = mx::astype(rand_f32({total_t, H}, rng), mx::bfloat16);
        Array q_nan = mx::concatenate({
            mx::slice(q_raw, {0, 0}, {offsets[1], P}),
            mx::full({lens[1], P}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16),
            mx::slice(q_raw, {offsets[2], 0}, {total_t, P}),
        }, 0);
        mx::eval(q_raw, k_raw, v_raw, f_raw, g_raw, b_raw, q_nan);

        const KdaLayerWeights* kw = nullptr;
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            if (!cfg.is_mla_layer(l)) { kw = &*model.layers[static_cast<size_t>(l)].kda; break; }
        }
        check(kw != nullptr, "expected KDA layer weights");

        auto run_kda_nan = [&](const Array& q_in) {
            std::vector<KdaLayerState> st;
            st.reserve(4);
            std::array<KdaLayerState*, 4> ptrs{nullptr, nullptr, nullptr, nullptr};
            for (int i = 0; i < 4; ++i) {
                st.emplace_back(H, D, 3);
                ptrs[static_cast<size_t>(i)] = &st[static_cast<size_t>(i)];
            }
            Array gated = vf_bailing_kda_cohort_apply_lanes(
                q_in, k_raw, v_raw, f_raw, b_raw, g_raw, *kw, ptrs, 4, offsets, cfg, true, true);
            mx::eval(gated);
            return std::make_pair(gated, std::move(st));
        };
        auto [g_clean, st_clean] = run_kda_nan(q_raw);
        auto [g_nan, st_nan] = run_kda_nan(q_nan);
        for (int i : {0, 2, 3}) {
            Array sl_c = mx::slice(g_clean, {offsets[static_cast<size_t>(i)], 0},
                                   {offsets[static_cast<size_t>(i + 1)], P});
            Array sl_n = mx::slice(g_nan, {offsets[static_cast<size_t>(i)], 0},
                                   {offsets[static_cast<size_t>(i + 1)], P});
            check(all_finite(sl_n) && exact_memcmp(sl_c, sl_n) &&
                      exact_memcmp(st_clean[static_cast<size_t>(i)].recurrent, st_nan[static_cast<size_t>(i)].recurrent) &&
                      exact_memcmp(st_clean[static_cast<size_t>(i)].conv_q, st_nan[static_cast<size_t>(i)].conv_q),
                  "ragged KDA cohort qNaN on lane 1 must not leak to healthy lanes");
        }
    }

    // 4. CPU fallback (no GPU cohort dispatch, matches W=1) and prewarm counter stability.
    {
        struct DeviceGuard {
            mx::Device prev;
            explicit DeviceGuard(mx::Device d) : prev(mx::default_device()) { mx::set_default_device(d); }
            ~DeviceGuard() { mx::set_default_device(prev); }
        };
        {
            DeviceGuard cpu_guard(mx::Device::cpu);
            BailingSession c0(cfg, LatentKvMode::bf16), c1(cfg, LatentKvMode::bf16);
            BailingSession w0(cfg, LatentKvMode::bf16), w1(cfg, LatentKvMode::bf16);
            c0.mtp_enabled = c1.mtp_enabled = w0.mtp_enabled = w1.mtp_enabled = true;
            const auto t0 = make_tokens(5, 11);
            const auto t1 = make_tokens(9, 23);
            const std::array<PrefillLane, 2> clanes{{{&c0, t0}, {&c1, t1}}};
            const uint64_t kd0 = kda_cohort_dispatch_count();
            Array out_c = forward_prefill_cohort(model, clanes, vf::precision::exact);
            check(kda_cohort_dispatch_count() == kd0, "CPU fallback must not dispatch GPU KDA cohort");
            Array out_w = mx::concatenate({
                forward_prefill(model, w0, t0, vf::precision::exact),
                forward_prefill(model, w1, t1, vf::precision::exact),
            }, 0);
            check(all_finite(out_c) && all_finite(out_w), "CPU fallback logits must be finite");
            const float diff = mx::max(mx::abs(out_c - out_w)).item<float>();
            check(diff < 1e-4f, "CPU fallback cohort prefill must match W=1");
        }
        const uint64_t commit_before = kda_cohort_commit_dispatch_count();
        const uint64_t stock_before = kda_stock_fused_dispatch_count();
        const auto routes_before = glm_prefill_moe::usage.route_sort_calls;
        prewarm_decode(model);
        check(glm_prefill_moe::usage.route_sort_calls == routes_before,
              "prewarm_decode must not dispatch segmented MoE route sorting");
        check(kda_cohort_commit_dispatch_count() == commit_before,
              "prewarm_decode must not perturb KDA cohort commit dispatch counter");
        check(kda_stock_fused_dispatch_count() == stock_before,
              "prewarm_decode must not perturb KDA stock fused dispatch counter");
    }

    std::cout << "PASS test_cohort_prefill_mtp_batch_and_ragged_kda_checks\n";
}

void test_affine_decode_moe() {
    if (mx::default_device() != mx::Device::gpu) return;
    ScopedEnv decode("VESPERFORGE_BAILING_AFFINE_DECODE_MOE");
    ScopedEnv fused("VESPERFORGE_BAILING_FUSED_OPS");
    ScopedEnv prewarm("VESPERFORGE_SKIP_DECODE_PREWARM");
    decode.set("1");
    fused.set("1");
    prewarm.set("0");
    constexpr int d = 2560, i = 768;
    const auto bank = [](int out, int in, int bits, unsigned seed) {
        auto w = mx::random::bits({512, out, in * bits / 32}, mx::random::key(seed));
        auto s = mx::random::uniform(0.0078125f, 0.03125f, {512, out, in / 64},
                                     mx::bfloat16, mx::random::key(seed + 1));
        auto b = mx::astype(s * (-0.5f * ((1 << bits) - 1)), mx::bfloat16);
        mx::eval(w, s, b);
        mx::synchronize();
        return ExpertBank3D::make_affine(w, s, b, bits, 64);
    };
    const auto count = [] {
        return bailing_affine_decode_moe_dispatches.load(std::memory_order_relaxed);
    };
    for (int bits : {2, 3}) {
        MoeLayerWeights w;
        w.gate_bank = bank(i, d, bits, 11);
        w.up_bank = bank(i, d, bits, 13);
        w.down_bank = bank(d, i, bits, 15);
        if (bits == 3) {
            namespace ds = dsv41::moe_fused;
            BailingModel model;
            model.config = BailingV3Config::ling32_air();
            model.layers.resize(2);
            model.layers[0].moe = w;
            model.layers[1].moe = w;
            pipeline_counter::install();
            (void)pipeline_counter::take();
            const auto dispatches = count();
            const auto small = ds::w2_union_calls, compact = ds::w2_compact_calls;
            prewarm_decode(model);
            mx::synchronize();
            const auto pipes = pipeline_counter::take();
            check(std::ranges::any_of(pipes, [](const auto& name) {
                return name.find("vf_bailing_affine_decode_gate_up") != std::string::npos;
            }), "load-time prewarm must build affine decode pipelines");
            prewarm_decode(model);
            mx::synchronize();
            check(pipeline_counter::take().empty(), "affine decode prewarm must reuse pipelines");
            check(count() == dispatches && ds::w2_union_calls == small && ds::w2_compact_calls == compact,
                  "affine decode prewarm must leave request counters unchanged");
        }

        const std::vector<int> row_counts = bits == 2 ? std::vector<int>{2, 17, 32}
                                                       : std::vector<int>{1, 3, 7, 128};
        for (int rows : row_counts) {
            std::mt19937 rng(172);
            const Array packed = rand_bf16({2 + rows * d}, rng, 6.0f);
            const Array offset = mx::reshape(mx::slice(packed, {2}, {2 + rows * d}), {rows, d});
            const Array ids = mx::remainder(mx::reshape(mx::arange(rows * 8, mx::uint32), {rows, 8}),
                                            Array(9u));
            mx::eval(offset, ids);
            check(offset.offset() == 4 && offset.flags().row_contiguous,
                  "affine decode test requires a real four-byte offset");
            for (float limit : {0.0f, 4.0f}) {
                const auto before = count();
                decode.set("0");
                const Array stock = moe_expert_project(offset, w, ids, limit);
                mx::eval(stock);
                check(count() == before, "ENV=0 must bypass affine decode");
                decode.set("1");
                for (bool exact : {false, true}) {
                    std::optional<Array> inverse;
                    const auto actual = moe_expert_project(offset, w, ids, limit, exact, &inverse);
                    check(!inverse && bits_equal(actual, stock),
                          "affine decode projection must match stock at 0 ULP");
                }
                check(count() == before + 2, "both precision lanes must dispatch affine decode");
            }
            if (rows == 2) {
                const auto before = count();
                mx::set_default_device(mx::Device::cpu);
                decode.set("0");
                const Array stock = moe_expert_project(offset, w, ids, 4.0f);
                decode.set("1");
                const Array actual = moe_expert_project(offset, w, ids, 4.0f);
                check(bits_equal(actual, stock) && count() == before, "CPU must use stock affine decode");
                mx::set_default_device(mx::Device::gpu);
            }
        }
        mx::synchronize();
        mx::clear_cache();
    }
    namespace ds = dsv41::moe_fused;
    const auto clip = vf::metal_kernel(
        "vf_test_bailing_affine_decode_clip", {"gate", "up", "lim"}, {"out"}, R"metal(
        const uint lane = thread_position_in_grid.x;
        out[lane] = vf_bailing_affine_clip(float(gate[lane]), float(up[lane]), lim[0]);
        )metal", std::string(ds::kMoeQuantHeader) + ds::kPackedQuantHeader +
                 bailing_sigmoid_source + bailing_affine_decode_header);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const std::array<float, 8> gate{nan, -nan, inf, -inf, 1.0f, -1.0f, 0.0f, -0.0f};
    const std::array<float, 8> up{1.0f, nan, inf, -inf, -inf, -nan, inf, -inf};
    const auto g = mx::astype(Array(gate.data(), {1, 8}, mx::float32), mx::bfloat16);
    const auto u = mx::astype(Array(up.data(), {1, 8}, mx::float32), mx::bfloat16);
    for (float limit : {0.0f, 4.0f}) {
        const std::array<float, 8> limits{limit};
        const auto y = clip({g, u, Array(limits.data(), {8}, mx::float32)}, {{1, 8}},
                            {mx::bfloat16}, {8, 1, 1}, {8, 1, 1}, {}, std::nullopt, false, {})[0];
        check(bits_equal(y, clip_swiglu_metal(g, u, limit)),
              "affine decode clip must preserve NaN and infinity bits");
    }
    std::cout << "PASS test_affine_decode_moe\n";
}

void test_affine_decode_moe_qualification() {
    if (glm_prefill_moe::gpu_cores() != 20) return;
    constexpr std::array banks{
        std::array{2, 2, 2}, std::array{2, 2, 3}, std::array{3, 2, 3},
        std::array{3, 3, 3}, std::array{4, 4, 4}, std::array{6, 6, 6}, std::array{8, 8, 8},
    };
    for (const auto& [d, i] : {std::pair{2560, 768}, std::pair{4096, 1280}}) {
        const bool air = d == 2560;
        for (const auto& [gate, up, down] : banks) {
            for (int rows = 0; rows <= 256; ++rows) {
                bool expected = rows >= 129 && rows <= 255;
                if (rows <= 128) {
                    if (gate == 2 && down == 3) {
                        expected = rows >= 17 || (air ? rows == 1 || rows == 4 || rows == 8 : rows == 16);
                    } else if (gate == 3 && up == 2) {
                        expected = rows >= 18;
                    } else if (gate == 6) {
                        expected = rows == 8 || rows == 16 || rows >= (air ? 24 : 17);
                    } else {
                        switch (gate) {
                            case 2: expected = rows >= 2; break;
                            case 3:
                                expected = air ? (rows >= 1 && (rows <= 8 || rows == 128))
                                               : (rows == 1 || rows >= 32);
                                break;
                            case 4: expected = rows >= (air ? 16 : 2); break;
                            case 8: expected = rows >= (air ? 64 : 16); break;
                        }
                    }
                }
                check(affine_decode_moe_qualified(d, i, rows, gate, up, down) == expected,
                      "affine decode changed a row qualification D=" + std::to_string(d) +
                      " M=" + std::to_string(rows) + " bits=" + std::to_string(gate) +
                      "/" + std::to_string(up) + "/" + std::to_string(down));
                if (expected) {
                    check(affine_decode_bank_qualified(d, i, rows, 64, gate, up, down),
                          "request dispatch must retain every qualified group-64 width");
                }
            }
        }
    }
    std::cout << "PASS test_affine_decode_moe_qualification\n";
}

ExpertBank3D measured_affine_bank(int out, int in, int bits, int group, unsigned seed) {
    constexpr int experts = 512;
    auto w = mx::random::bits({experts, out, in * bits / 32}, mx::random::key(seed));
    const float levels = (1 << bits) - 1;
    const float scale = 13.0f / (std::sqrt(float(in)) * levels);
    auto s = mx::random::uniform(0.5f * scale, 1.5f * scale, {experts, out, in / group},
                                 mx::bfloat16, mx::random::key(seed + 1));
    auto b = mx::astype(s * (-0.5f * levels), mx::bfloat16);
    mx::eval(w, s, b);
    return ExpertBank3D::make_affine(w, s, b, bits, group);
}

Array measured_affine_ids(int rows) {
    constexpr int experts = 512, topk = 8;
    std::vector<uint32_t> routes(rows * topk);
    for (int row = 0; row < rows; ++row) {
        for (int pick = 0; pick < topk; ++pick) {
            routes[row * topk + pick] = (7 * row + 13 * pick + row / 17) % experts;
        }
    }
    return Array(routes.data(), {rows, topk}, mx::uint32);
}

void test_affine_decode_measured_banks() {
    // Keep the exact bank keys and row counts covered by the decode parity loop.
    constexpr size_t original_banks = 37;
    constexpr auto anchor_fingerprint = [=] {
        uint64_t hash = 14695981039346656037ull;
        for (size_t index = 0; index < original_banks; ++index) {
            const auto& [d, group, bits, down_bits, rows] = affine_decode_measured_banks[index];
            for (const int value : {d, group, bits, down_bits}) {
                hash = (hash ^ value) * 1099511628211ull;
            }
            for (const int row : rows) {
                hash = (hash ^ row) * 1099511628211ull;
            }
            hash *= 1099511628211ull;
        }
        return hash;
    };
    static_assert(anchor_fingerprint() == 2111645558995490174ull);
    if (mx::default_device() != mx::Device::gpu || glm_prefill_moe::gpu_cores() != 20) return;
    check(!affine_decode_bank_qualified(2560, 768, 3, 32, 4, 4, 6) &&
          !affine_decode_bank_qualified(2560, 768, 1, 32, 4, 3, 6) &&
          !affine_decode_bank_qualified(2560, 768, 1, 16, 4, 4, 6),
          "affine decode must reject unmeasured rows and bank layouts");
    check(!affine_decode_bank_qualified(4096, 1280, 4, 32, 3, 3, 4) &&
          !affine_decode_bank_qualified(2560, 768, 16, 64, 5, 5, 5) &&
          !affine_decode_bank_qualified(2560, 768, 255, 128, 2, 2, 4),
          "affine decode must reject widths that failed timing qualification");
    ScopedEnv decode("VESPERFORGE_BAILING_AFFINE_DECODE_MOE");
    ScopedEnv fused("VESPERFORGE_BAILING_FUSED_OPS");
    fused.set("1");
    constexpr int topk = 8;
    const auto dispatches = [] {
        return bailing_affine_decode_moe_dispatches.load(std::memory_order_relaxed);
    };

    constexpr size_t original_anchors = [=] {
        size_t count = 0;
        for (size_t index = 0; index < original_banks; ++index) {
            count += affine_decode_measured_banks[index].rows.size();
        }
        return count;
    }();
    static_assert(original_anchors == 267);

    constexpr int tested_widths[] = {1, 2, 3, 4, 6, 8, 12, 16, 17, 24, 32, 48, 64, 65, 96, 128, 129, 192, 255};
    constexpr std::tuple<int, int, int, int, unsigned> bank_masks[] = {
        {2560, 128, 2, 2, 0x7ffff},
        {2560, 128, 3, 3, 0x7e00b},
        {2560, 128, 4, 4, 0x7fffb},
        {2560, 128, 5, 5, 0x7fefa},
        {2560, 128, 6, 6, 0x7f603},
        {2560, 128, 8, 8, 0x7fe63},
        {2560, 128, 2, 3, 0x7ffff},
        {2560, 128, 5, 6, 0x7fffe},
        {4096, 128, 2, 2, 0x7ffff},
        {4096, 128, 3, 3, 0x7e200},
        {4096, 128, 4, 4, 0x7fc0b},
        {4096, 128, 5, 5, 0x7fca3},
        {4096, 128, 6, 6, 0x7ef89},
        {4096, 128, 8, 8, 0x7f625},
        {4096, 128, 2, 3, 0x6f377},
        {4096, 128, 5, 6, 0x7dd00},
        {4096, 128, 2, 4, 0x7ffff},
        {2560, 32, 2, 3, 0x7fd78},
        {2560, 32, 5, 6, 0x7f9f2},
        {2560, 32, 8, 8, 0x7ffb9},
        {4096, 32, 2, 3, 0x7fd3f},
        {4096, 32, 5, 6, 0x7ff82},
        {4096, 32, 8, 8, 0x7fe91},
    };
    for (const auto& [d, group, bits, down_bits, mask] : bank_masks) {
        const int i = d == 2560 ? 768 : 1280;
        for (int rows = 1; rows <= 255; ++rows) {
            const auto* width = std::ranges::find(tested_widths, rows);
            const bool expected = width != std::end(tested_widths) &&
                ((mask >> (width - std::begin(tested_widths))) & 1u) != 0;
            if (affine_decode_bank_qualified(d, i, rows, group, bits, bits, down_bits) != expected) {
                check(false, "unexpected affine decode admission for D=" + std::to_string(d) +
                      " M=" + std::to_string(rows) + " group=" + std::to_string(group) +
                      " bits=" + std::to_string(bits) + "/" + std::to_string(down_bits));
            }
        }
    }

    for (const auto& [d, group, bits, down_bits, widths] : affine_decode_measured_banks) {
        const int i = d == 2560 ? 768 : 1280;
        MoeLayerWeights w;
        w.gate_bank = measured_affine_bank(i, d, bits, group, 17);
        w.up_bank = measured_affine_bank(i, d, bits, group, 21);
        w.down_bank = measured_affine_bank(d, i, down_bits, group, 25);
        mx::synchronize();
        for (const int rows : widths) {
            const auto shape = " D=" + std::to_string(d) + " M=" + std::to_string(rows) +
                " group=" + std::to_string(group) + " bits=" + std::to_string(bits) +
                "/" + std::to_string(down_bits);
            const auto padded = mx::random::uniform(-1.0f, 1.0f, {2 + rows * d},
                                                    mx::bfloat16, mx::random::key(172));
            const auto x = mx::reshape(mx::slice(padded, {2}, {2 + rows * d}), {rows, d});
            const Array ids = measured_affine_ids(rows);
            mx::eval(x, ids);
            check(x.offset() == 4 && x.flags().row_contiguous,
                  "affine decode requires a four-byte-offset input" + shape);
            const auto before = dispatches();
            decode.set("0");
            const auto stock = moe_expert_project(x, w, ids, 4.0f);
            decode.set("1");
            const auto actual = moe_expert_project(x, w, ids, 4.0f);
            check(bits_equal(actual, stock) && dispatches() == before + 1,
                  "qualified affine decode must dispatch and match stock at 0 ULP" + shape);
            check(!affine_decode_moe(x, w.gate_bank, w.up_bank, w.down_bank, ids, 4.0f),
                  "new affine decode widths must stay out of prewarm" + shape);

            if (rows >= 4) {
                const float nan = std::numeric_limits<float>::quiet_NaN();
                const float inf = std::numeric_limits<float>::infinity();
                const auto poisoned = mx::concatenate(
                    {mx::full({1, d}, nan, mx::bfloat16), mx::full({1, d}, inf, mx::bfloat16),
                     mx::full({1, d}, -inf, mx::bfloat16), mx::slice(x, {3, 0}, {rows, d})}, 0);
                const auto result = moe_expert_project(poisoned, w, ids, 4.0f);
                check(mx::all(mx::logical_not(mx::isfinite(mx::slice(result, {0, 0, 0}, {3, topk, d})))).item<bool>() &&
                      bits_equal(mx::slice(result, {3, 0, 0}, {rows, topk, d}),
                                 mx::slice(actual, {3, 0, 0}, {rows, topk, d})),
                      "affine decode must isolate non-finite input rows" + shape);
            }

            if (rows == *widths.begin()) {
                auto mismatch = w;
                mismatch.down_bank = measured_affine_bank(d, i, down_bits, group == 64 ? 32 : 64, 25);
                const auto mismatch_before = dispatches();
                const auto fallback = moe_expert_project(x, mismatch, ids, 4.0f);
                decode.set("0");
                const auto reference = moe_expert_project(x, mismatch, ids, 4.0f);
                check(bits_equal(fallback, reference) && dispatches() == mismatch_before,
                      "different affine group sizes must use stock projection" + shape);
            }
        }
        mx::synchronize();
        mx::clear_cache();
    }
    std::cout << "PASS test_affine_decode_measured_banks\n";
}

void test_grouped_affine_seg_moe() {
    // Each mask bit represents one of the five consecutive measured row bands.
    constexpr int bounds[] = {256, 512, 1024, 2048, 4096, 8192};
    constexpr std::tuple<int, int, int, int, unsigned> bank_masks[] = {
        {2560, 32, 2, 2, 0b11111},
        {2560, 32, 2, 3, 0b11111},
        {2560, 32, 2, 4, 0b11111},
        {2560, 32, 3, 3, 0b11111},
        {2560, 32, 3, 4, 0b01111},
        {2560, 32, 3, 6, 0b11111},
        {2560, 32, 4, 4, 0b11111},
        {2560, 32, 4, 6, 0b11111},
        {2560, 32, 5, 5, 0b11111},
        {2560, 32, 6, 6, 0b11110},
        {2560, 32, 8, 8, 0b11111},
        {2560, 128, 2, 2, 0b11111},
        {2560, 128, 2, 3, 0b11111},
        {2560, 128, 2, 4, 0b11111},
        {2560, 128, 3, 3, 0b11111},
        {2560, 128, 3, 4, 0b11111},
        {2560, 128, 3, 6, 0b11111},
        {2560, 128, 4, 4, 0b11111},
        {2560, 128, 4, 6, 0b11111},
        {2560, 128, 5, 5, 0b11111},
        {2560, 128, 6, 6, 0b11111},
        {2560, 128, 8, 8, 0b11111},
        {4096, 32, 2, 2, 0b11111},
        {4096, 32, 2, 3, 0b11111},
        {4096, 32, 2, 4, 0b11110},
        {4096, 32, 3, 3, 0b11111},
        {4096, 32, 3, 4, 0b11111},
        {4096, 32, 3, 6, 0b11111},
        {4096, 32, 4, 4, 0b11111},
        {4096, 32, 4, 6, 0b11111},
        {4096, 32, 5, 5, 0b11111},
        {4096, 32, 6, 6, 0b11110},
        {4096, 32, 8, 8, 0b00000},
        {4096, 128, 2, 2, 0b11111},
        {4096, 128, 2, 3, 0b11111},
        {4096, 128, 2, 4, 0b11111},
        {4096, 128, 3, 3, 0b11111},
        {4096, 128, 3, 4, 0b11111},
        {4096, 128, 3, 6, 0b11111},
        {4096, 128, 4, 4, 0b11111},
        {4096, 128, 4, 6, 0b11111},
        {4096, 128, 5, 5, 0b11111},
        {4096, 128, 6, 6, 0b11111},
        {4096, 128, 8, 8, 0b11111},
    };
    for (const auto& [d, group, bits, down_bits, mask] : bank_masks) {
        const int i = d == 2560 ? 768 : 1280;
        for (int rows = 255; rows <= 8193; ++rows) {
            bool expected = false;
            for (unsigned band = 0; band + 1 < std::size(bounds); ++band) {
                expected |= (mask & (1u << band)) && rows >= bounds[band] && rows <= bounds[band + 1];
            }
            if (affine_seg_moe_qualified(d, i, rows, group, bits, down_bits) != expected) {
                check(false, "unexpected grouped segmentation admission for D=" + std::to_string(d) +
                      " M=" + std::to_string(rows) + " group=" + std::to_string(group) +
                      " bits=" + std::to_string(bits) + "/" + std::to_string(down_bits));
            }
        }
    }
    if (mx::default_device() != mx::Device::gpu || !mx::metal::is_nax_available() ||
        glm_prefill_moe::gpu_cores() != 20) return;
    ScopedEnv seg("VESPERFORGE_BAILING_AFFINE_SEG_MOE");
    ScopedEnv sorted("VESPERFORGE_BAILING_AFFINE_SORTED_MOE");
    ScopedEnv fused("VESPERFORGE_BAILING_FUSED_OPS");
    sorted.set("1");
    fused.set("1");
    check(!affine_seg_moe_qualified(2560, 768, 8192, 32, 3, 4),
          "grouped segmentation must preserve sorted gather at the failed high-row anchor");
    constexpr int topk = 8;
    for (const auto& [d, group, bits, down_bits, bands] : affine_seg_measured_bands) {
        const int i = d == 2560 ? 768 : 1280;
        MoeLayerWeights w;
        w.gate_bank = measured_affine_bank(i, d, bits, group, 17);
        w.up_bank = measured_affine_bank(i, d, bits, group, 21);
        w.down_bank = measured_affine_bank(d, i, down_bits, group, 25);
        std::set<int> tested;
        for (const auto& [lo, hi] : bands) tested.insert({lo, (lo + hi) / 2, hi});
        check(!affine_seg_moe_qualified(d, i, 255, group, bits, down_bits) &&
              !affine_seg_moe_qualified(d, i, 8193, group, bits, down_bits),
              "grouped segmentation must reject rows outside the measured envelope");
        for (const int rows : tested) {
            const auto shape = " D=" + std::to_string(d) + " M=" + std::to_string(rows) +
                " group=" + std::to_string(group) + " bits=" + std::to_string(bits) +
                "/" + std::to_string(down_bits);
            const auto padded = mx::random::uniform(-1.0f, 1.0f, {2 + rows * d},
                                                    mx::bfloat16, mx::random::key(172));
            const auto x = mx::reshape(mx::slice(padded, {2}, {2 + rows * d}), {rows, d});
            const Array ids = measured_affine_ids(rows);
            const auto weights = mx::softmax(mx::random::uniform(-1.0f, 1.0f, {rows, topk},
                                                                 mx::float32, mx::random::key(173)));
            const auto shared = mx::zeros({rows, d}, mx::float32);
            mx::eval(x, ids, weights, shared);
            check(x.offset() == 4 && x.flags().row_contiguous,
                  "grouped segmentation requires a four-byte-offset input" + shape);
            const auto reduce = [&](const Array& input, const MoeLayerWeights& banks, bool segmented) {
                const auto before = glm_prefill_moe::usage.route_sort_calls;
                std::optional<Array> inverse;
                const auto y = moe_expert_project(input, banks, ids, 4.0f, false, &inverse);
                check(inverse && glm_prefill_moe::usage.route_sort_calls == before + segmented,
                      "grouped segmentation must select the expected route sort" + shape);
                return moe_weighted_sum_add(y, weights, shared, &*inverse);
            };
            seg.set("0");
            const auto reference = reduce(x, w, false);
            seg.set("1");
            const auto actual = reduce(x, w, true);
            check(bits_equal(actual, reference), "grouped segmentation must match sorted gather at 0 ULP" + shape);
            if (rows == *tested.begin()) {
                const float nan = std::numeric_limits<float>::quiet_NaN();
                const float inf = std::numeric_limits<float>::infinity();
                const auto poisoned = mx::concatenate(
                    {mx::full({1, d}, nan, mx::bfloat16), mx::full({1, d}, inf, mx::bfloat16),
                     mx::full({1, d}, -inf, mx::bfloat16), mx::slice(x, {3, 0}, {rows, d})}, 0);
                const auto bad = reduce(poisoned, w, true);
                check(mx::all(mx::isnan(mx::slice(bad, {0, 0}, {3, d}))).item<bool>() &&
                      bits_equal(mx::slice(bad, {3, 0}, {rows, d}),
                                 mx::slice(actual, {3, 0}, {rows, d})),
                      "grouped segmentation must isolate non-finite input rows" + shape);

                auto mismatched = w;
                mismatched.down_bank = measured_affine_bank(d, i, down_bits, 64, 25);
                const auto fallback = reduce(x, mismatched, false);
                seg.set("0");
                check(bits_equal(fallback, reduce(x, mismatched, false)),
                      "mixed group sizes must fall back to sorted gather" + shape);
            }
        }
        mx::synchronize();
        mx::clear_cache();
    }
    std::cout << "PASS test_grouped_affine_seg_moe\n";
}

void test_affine_seg_moe_qualification() {
    constexpr std::array anchors{256, 512, 1024, 2048, 4096};
    constexpr std::array widths{2, 3, 4, 8};
    constexpr std::array air{0b11111u, 0b11111u, 0b11100u, 0b11110u};
    constexpr std::array flash{0b11111u, 0b11111u, 0b01100u, 0b11100u};
    for (const auto& [d, i] : {std::pair{2560, 768}, std::pair{4096, 1280}}) {
        const auto& expected = d == 2560 ? air : flash;
        for (size_t b = 0; b < widths.size(); ++b) {
            for (size_t r = 0; r < anchors.size(); ++r) {
                const std::string shape = " D=" + std::to_string(d) +
                    " bits=" + std::to_string(widths[b]) + " M=" + std::to_string(anchors[r]);
                check(affine_seg_moe_qualified(d, i, anchors[r], widths[b]) ==
                          ((expected[b] >> r) & 1u),
                      "affine segmented MoE changed an established row anchor" + shape);
            }
            check(!affine_seg_moe_qualified(d, i, 255, widths[b]) &&
                  !affine_seg_moe_qualified(d, i, 8193, widths[b]),
                  "affine segmented MoE must reject rows outside the measured envelope");
        }
    }
    check(!affine_seg_moe_qualified(2560, 1280, 384, 2) &&
          !affine_seg_moe_qualified(2560, 768, 384, 5),
          "affine segmented MoE must reject unmeasured shapes and widths");
    constexpr std::array mixed_anchors{256, 512, 1024, 2048, 4096, 8192};
    constexpr std::array mixed_widths{
        std::pair{2, 3}, std::pair{2, 4}, std::pair{3, 4}, std::pair{4, 6}, std::pair{6, 6},
    };
    for (const auto& [d, i] : {std::pair{2560, 768}, std::pair{4096, 1280}}) {
        for (const auto& [gate, down] : mixed_widths) {
            for (int rows : mixed_anchors) {
                const bool expected = d != 4096 || down != 6 || rows != 512;
                check(affine_seg_moe_qualified(d, i, rows, gate, down) == expected,
                      "mixed affine prefill changed an established row anchor D=" + std::to_string(d) +
                      " M=" + std::to_string(rows) + " bits=" + std::to_string(gate) +
                      "/" + std::to_string(down));
            }
            check(!affine_seg_moe_qualified(d, i, 255, gate, down) &&
                  !affine_seg_moe_qualified(d, i, 8193, gate, down),
                  "mixed affine prefill must reject rows outside the measured envelope");
        }
    }
    check(affine_seg_moe_qualified(2560, 768, 257, 6, 6) &&
          !affine_seg_moe_qualified(2560, 768, 258, 6, 6) &&
          !affine_seg_moe_qualified(2560, 768, 384, 6, 6) &&
          !affine_seg_moe_qualified(2560, 768, 511, 6, 6) &&
          affine_seg_moe_qualified(2560, 768, 513, 6, 6),
          "Air 6-bit prefill must preserve its gap below the 512-row anchor");
    std::cout << "PASS test_affine_seg_moe_qualification\n";
}

void test_affine_seg_moe() {
    if (mx::default_device() != mx::Device::gpu || !mx::metal::is_nax_available() ||
        glm_prefill_moe::gpu_cores() != 20) return;
    ScopedEnv seg("VESPERFORGE_BAILING_AFFINE_SEG_MOE");
    ScopedEnv sorted("VESPERFORGE_BAILING_AFFINE_SORTED_MOE");
    ScopedEnv fused("VESPERFORGE_BAILING_FUSED_OPS");
    sorted.set("1");
    fused.set("1");
    struct Chunk {
        int hidden;
        int bits;
        int rows;
        float limit;
        bool segmented;
    };
    constexpr Chunk chunks[] = {
        {2560, 2, 257, 0.0f, true},
        {2560, 3, 1536, 4.0f, true},
        {2560, 4, 1536, 4.0f, false},
        {2560, 4, 3072, 10.0f, true},
        {2560, 4, 8191, 4.0f, true},
        {2560, 8, 8192, 0.0f, true},
        {4096, 2, 384, 4.0f, true},
        {4096, 2, 6144, 10.0f, true},
        {4096, 2, 8192, 4.0f, true},
        {4096, 3, 6144, 0.0f, false},
        {4096, 3, 7168, 10.0f, true},
        {4096, 4, 384, 0.0f, false},
        {4096, 4, 1537, 10.0f, true},
        {4096, 8, 768, 10.0f, true},
        {4096, 8, 8192, 4.0f, false},
    };
    constexpr int e = 512, k = 8, m = 2048;
    std::mt19937 rng(172);
    std::vector<uint32_t> route(m * k);
    for (int row = 0; row < m; ++row) {
        for (int pick = 0; pick < k; ++pick) route[row * k + pick] = (7 * row + 13 * pick) % e;
    }
    const Array ids(route.data(), {m, k}, mx::uint32);
    const Array weights = rand_f32({m, k}, rng, 0.25f);
    auto bank = [](int out, int in, int bits, unsigned seed) {
        auto w = mx::random::bits({e, out, in * bits / 32}, mx::random::key(seed));
        const float levels = (1 << bits) - 1;
        const float scale = 13.0f / (std::sqrt(float(in)) * levels);
        auto s = mx::random::uniform(0.5f * scale, 1.5f * scale, {e, out, in / 64},
                                     mx::bfloat16, mx::random::key(seed + 1));
        auto b = mx::astype(s * (-0.5f * levels), mx::bfloat16);
        mx::eval(w, s, b);
        return ExpertBank3D::make_affine(w, s, b, bits, 64);
    };
    for (const auto& [d, i] : {std::pair{2560, 768}, std::pair{4096, 1280}}) {
        const Array x = mx::concatenate({rand_bf16({1, d}, rng, 16.0f),
                                         rand_bf16({m - 1, d}, rng, 1.0f)}, 0);
        const Array shared = rand_f32({m, d}, rng);
        const Array padded = mx::concatenate({mx::zeros({2}, mx::bfloat16), mx::reshape(x, {-1})});
        const Array offset = mx::reshape(mx::slice(padded, {2}, {2 + m * d}), {m, d});
        mx::eval(offset);
        check(offset.flags().row_contiguous && offset.offset() == 4,
              "affine segmented MoE requires a four-byte-offset test input");
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        const Array poisoned = mx::concatenate(
            {mx::full({1, d}, nan, mx::bfloat16), mx::full({1, d}, inf, mx::bfloat16),
             mx::full({1, d}, -inf, mx::bfloat16), mx::slice(x, {3, 0}, {m, d})}, 0);
        for (int bits : {2, 3, 4, 8}) {
            MoeLayerWeights w;
            w.gate_bank = bank(i, d, bits, 17);
            w.up_bank = bank(i, d, bits, 21);
            w.down_bank = bank(d, i, bits, 25);
            const auto bank_bytes = [&] {
                return w.gate_bank.nbytes() + w.up_bank.nbytes() + w.down_bank.nbytes();
            };
            const size_t bytes_before = bank_bytes();
            auto reduce = [&](const Array& input, float limit, bool exact = false) {
                std::optional<Array> inverse;
                auto y = moe_expert_project(input, w, ids, limit, exact, &inverse);
                check(inverse.has_value() != exact, "affine prefill inverse must follow exact mode");
                return moe_weighted_sum_add(y, weights, shared, inverse ? &*inverse : nullptr);
            };
            const std::string shape = " D=" + std::to_string(d) + " bits=" + std::to_string(bits);
            for (float limit : {0.0f, 4.0f, 10.0f}) {
                seg.set("0");
                const auto start = glm_prefill_moe::usage.route_sort_calls;
                const Array reference = reduce(x, limit);
                check(glm_prefill_moe::usage.route_sort_calls == start,
                      "segmented ENV=0 must bypass counting route sort" + shape);
                seg.set("1");
                const Array actual = reduce(x, limit);
                check(glm_prefill_moe::usage.route_sort_calls == start + 1,
                      "segmented gate/up must use counting route sort" + shape);
                check(bits_equal(actual, reference), "segmented MoE must match sorted gather at 0 ULP" + shape);
                if (limit == 4.0f) {
                    check(bits_equal(reduce(offset, limit), reference),
                          "segmented MoE four-byte-offset input must match at 0 ULP" + shape);
                    const auto bad = reduce(poisoned, limit);
                    check(mx::all(mx::isnan(mx::slice(bad, {0, 0}, {3, d}))).item<bool>() &&
                          bits_equal(mx::slice(bad, {3, 0}, {m, d}),
                                     mx::slice(actual, {3, 0}, {m, d})),
                          "non-finite token rows must stay isolated" + shape);
                }
            }
            check(bank_bytes() == bytes_before, "segmented MoE must reuse packed weights" + shape);
            seg.set("0");
            const auto guarded_routes = glm_prefill_moe::usage.route_sort_calls;
            const Array exact = reduce(x, 4.0f, true);
            seg.set("1");
            check(bits_equal(exact, reduce(x, 4.0f, true)), "exact lanes must bypass segmentation" + shape);
            mx::set_default_device(mx::Device::cpu);
            std::optional<Array> inverse;
            (void)moe_expert_project(x, w, ids, 4.0f, false, &inverse);
            mx::set_default_device(mx::Device::gpu);
            check(!inverse, "CPU affine projection must bypass segmentation" + shape);
            check(glm_prefill_moe::usage.route_sort_calls == guarded_routes,
                  "exact lanes and CPU must leave the route sort count untouched" + shape);
            for (const auto& chunk : chunks) {
                if (chunk.hidden != d || chunk.bits != bits) continue;
                const int rows = chunk.rows;
                const auto chunk_shape = shape + " M=" + std::to_string(rows);
                std::vector<uint32_t> routes(rows * k);
                for (int row = 0; row < rows; ++row) {
                    for (int pick = 0; pick < k; ++pick) {
                        routes[row * k + pick] = (7 * row + 13 * pick + row / 17) % e;
                    }
                }
                const Array input = rand_bf16({rows, d}, rng, 1.0f);
                const Array picks(routes.data(), {rows, k}, mx::uint32);
                const Array scores = rand_f32({rows, k}, rng, 0.25f);
                const Array residual = rand_f32({rows, d}, rng);
                mx::eval(input, picks, scores, residual);
                auto run_chunk = [&] {
                    std::optional<Array> inverse;
                    const auto projected = moe_expert_project(input, w, picks, chunk.limit, false, &inverse);
                    check(inverse.has_value(), "affine prefill must return inverse routes" + chunk_shape);
                    return moe_weighted_sum_add(projected, scores, residual, &*inverse);
                };
                seg.set("0");
                const auto before = glm_prefill_moe::usage.route_sort_calls;
                const Array reference = run_chunk();
                check(glm_prefill_moe::usage.route_sort_calls == before,
                      "ENV=0 must bypass segmentation" + chunk_shape);
                seg.set("1");
                const Array actual = run_chunk();
                check(glm_prefill_moe::usage.route_sort_calls == before + chunk.segmented,
                      "affine prefill selected the wrong route" + chunk_shape);
                check(bits_equal(actual, reference), "affine prefill must match at 0 ULP" + chunk_shape);
            }
            mx::synchronize();
            mx::clear_cache();
        }
    }
    std::cout << "PASS test_affine_seg_moe\n";
}

void test_affine_mixed_moe() {
    namespace ds = dsv41::moe_fused;
    namespace gp = glm_prefill_moe;
    if (mx::default_device() != mx::Device::gpu || !mx::metal::is_nax_available() ||
        gp::gpu_cores() != 20) return;

    ScopedEnv decode("VESPERFORGE_BAILING_AFFINE_DECODE_MOE");
    ScopedEnv seg("VESPERFORGE_BAILING_AFFINE_SEG_MOE");
    ScopedEnv sorted("VESPERFORGE_BAILING_AFFINE_SORTED_MOE");
    ScopedEnv fused("VESPERFORGE_BAILING_FUSED_OPS");
    ScopedEnv prewarm("VESPERFORGE_SKIP_DECODE_PREWARM");
    sorted.set("1");
    fused.set("1");
    prewarm.set("0");

    constexpr int experts = 512, topk = 8, group = 64;
    const auto bank = [](int out, int in, int bits, unsigned seed) {
        const auto w = mx::random::bits({experts, out, in * bits / 32}, mx::random::key(seed));
        const float levels = (1 << bits) - 1;
        const float scale = 13.0f / (std::sqrt(float(in)) * levels);
        const auto s = mx::random::uniform(0.5f * scale, 1.5f * scale, {experts, out, in / group},
                                           mx::bfloat16, mx::random::key(seed + 1));
        const auto b = mx::astype(s * (-0.5f * levels), mx::bfloat16);
        mx::eval(w, s, b);
        mx::synchronize();
        mx::clear_cache();
        return ExpertBank3D::make_affine(w, s, b, bits, group);
    };
    const auto dispatches = [] {
        return bailing_affine_decode_moe_dispatches.load(std::memory_order_relaxed);
    };
    struct Fixture {
        int d, i, gate, up, down;
        std::vector<int> rows;
    };
    const Fixture fixtures[] = {
        {2560, 768, 2, 2, 3, {17, 65, 127, 130, 160, 176, 253, 257, 384, 1024, 8191}},
        {4096, 1280, 3, 2, 3, {18, 65, 127, 145, 192, 253}},
        {2560, 768, 6, 6, 6, {24, 65, 127, 130, 224, 255, 257, 512, 513, 768}},
        {4096, 1280, 4, 4, 6, {257, 384, 511, 513, 768, 1023}},
        {4096, 1280, 6, 6, 6, {17, 65, 127, 130, 224, 253, 257, 384, 511, 513, 768, 1023}},
    };

    for (const auto& [d, i, gate, up, down, row_counts] : fixtures) {
        const MoeLayerWeights w = [&] {
            MoeLayerWeights weights;
            weights.gate_bank = bank(i, d, gate, 17);
            weights.up_bank = bank(i, d, up, 21);
            weights.down_bank = bank(d, i, down, 25);
            return weights;
        }();
        const auto bank_bytes = [&] {
            return w.gate_bank.nbytes() + w.up_bank.nbytes() + w.down_bank.nbytes();
        };
        const auto bytes_before = bank_bytes();
        if (gate == 2 && down == 3) {
            decode.set("1");
            BailingModel model;
            model.config = BailingV3Config::ling32_air();
            model.layers.resize(3);
            model.layers[0].moe = w;
            model.layers[0].moe->down_bank = bank(d, i, 2, 31);
            model.layers[1].moe = w;
            model.layers[2].moe = w;
            pipeline_counter::install();
            (void)pipeline_counter::take();
            const auto count = dispatches();
            const auto sorts = gp::usage.route_sort_calls;
            const auto small = ds::w2_union_calls, compact = ds::w2_compact_calls;
            prewarm_decode(model);
            mx::synchronize();
            const auto pipes = pipeline_counter::take();
            check(std::ranges::any_of(pipes, [](const auto& name) {
                return name.find("vf_dsv41_moe_w2_union_compact") != std::string::npos;
            }), "prewarm must build the second down width for the same gate and up widths");
            prewarm_decode(model);
            mx::synchronize();
            check(pipeline_counter::take().empty(), "repeated mixed-bit prewarm must reuse pipelines");
            check(dispatches() == count && ds::w2_union_calls == small &&
                  ds::w2_compact_calls == compact && gp::usage.route_sort_calls == sorts &&
                  bank_bytes() == bytes_before, "mixed-bit prewarm must preserve request counters and packed weights");
        }

        for (int rows : row_counts) {
            const bool segmented = rows >= 256;
            const auto shape = " D=" + std::to_string(d) + " M=" + std::to_string(rows) +
                " bits=" + std::to_string(gate) + "/" + std::to_string(up) + "/" + std::to_string(down);
            std::mt19937 rng(172);
            const auto padded = rand_bf16({2 + rows * d}, rng, 1.0f);
            const auto x = mx::reshape(mx::slice(padded, {2}, {2 + rows * d}), {rows, d});
            std::vector<uint32_t> routes(rows * topk);
            for (int row = 0; row < rows; ++row) {
                for (int pick = 0; pick < topk; ++pick) {
                    routes[row * topk + pick] = (7 * row + 13 * pick + row / 17) % experts;
                }
            }
            const Array ids(routes.data(), {rows, topk}, mx::uint32);
            mx::eval(x, ids);
            check(x.offset() == 4 && x.flags().row_contiguous,
                  "mixed MoE requires a real four-byte input offset");

            const auto project = [&](const Array& input, bool gpu_sorted) {
                std::optional<Array> inverse;
                auto y = moe_expert_project(input, w, ids, 4.0f, !segmented, &inverse);
                check(inverse.has_value() == gpu_sorted, "mixed MoE must preserve the route layout contract");
                if (inverse) {
                    y = mx::take(mx::reshape(y, {rows * topk, d}), mx::reshape(*inverse, {-1}), 0);
                    y = mx::reshape(y, {rows, topk, d});
                }
                return y;
            };
            const auto count = dispatches();
            const auto sorts = gp::usage.route_sort_calls;
            const auto compact = ds::w2_compact_calls;
            decode.set("0");
            seg.set("0");
            const auto stock = project(x, segmented);
            mx::eval(stock);
            check(dispatches() == count && gp::usage.route_sort_calls == sorts &&
                  ds::w2_compact_calls == compact, "ENV=0 must use the stock mixed MoE path");

            decode.set("1");
            seg.set("1");
            const auto actual = project(x, segmented);
            check(bits_equal(actual, stock), "mixed MoE four-byte-offset projection must match at 0 ULP" + shape);
            check(dispatches() == count + !segmented && gp::usage.route_sort_calls == sorts + segmented &&
                  ds::w2_compact_calls == compact + !segmented, "mixed MoE must use its qualified path" + shape);

            if (rows == 384 && gate == 2 && down == 3) {
                seg.set("0");
                const auto reference = moe_expert_project(x, w, ids, 4.0f, true);
                seg.set("1");
                std::optional<Array> inverse;
                const auto exact = moe_expert_project(x, w, ids, 4.0f, true, &inverse);
                check(!inverse && bits_equal(exact, reference) && gp::usage.route_sort_calls == sorts + 1,
                      "exact lanes must bypass the mixed segmented MoE interval");
            }

            const float nan = std::numeric_limits<float>::quiet_NaN();
            const float inf = std::numeric_limits<float>::infinity();
            const auto tail = mx::slice(x, {3, 0}, {rows, d});
            const auto poisoned = mx::concatenate(
                {mx::full({1, d}, nan, mx::bfloat16), mx::full({1, d}, inf, mx::bfloat16),
                 mx::full({1, d}, -inf, mx::bfloat16), tail}, 0);
            const auto bad = project(poisoned, segmented);
            const auto poisoned_rows = mx::slice(bad, {0, 0, 0}, {3, topk, d});
            check(mx::all(mx::logical_not(mx::isfinite(poisoned_rows))).item<bool>() &&
                  bits_equal(mx::slice(bad, {3, 0, 0}, {rows, topk, d}),
                             mx::slice(actual, {3, 0, 0}, {rows, topk, d})),
                  "NaN and infinity must stay within their own mixed MoE token rows");

            const auto before_cpu = dispatches();
            const auto sorts_before_cpu = gp::usage.route_sort_calls;
            const auto compact_before_cpu = ds::w2_compact_calls;
            mx::set_default_device(mx::Device::cpu);
            (void)project(x, false);
            mx::set_default_device(mx::Device::gpu);
            check(dispatches() == before_cpu && gp::usage.route_sort_calls == sorts_before_cpu &&
                  ds::w2_compact_calls == compact_before_cpu, "CPU must fall back from mixed MoE kernels");
        }
        check(bank_bytes() == bytes_before, "mixed MoE must reuse packed weights");
        mx::synchronize();
        mx::clear_cache();
    }
    std::cout << "PASS test_affine_mixed_moe\n";
}

void test_affine_sorted_moe() {
    if (mx::default_device() != mx::Device::gpu) return;
    ScopedEnv sorted("VESPERFORGE_BAILING_AFFINE_SORTED_MOE");
    ScopedEnv fused("VESPERFORGE_BAILING_FUSED_OPS");
    ScopedEnv epilogue("VESPERFORGE_BAILING_MOE_FAST_EPILOGUE");
    ScopedEnv fused_norm("VESPERFORGE_BAILING_MOE_WSUM_NORM_FUSED");
    ScopedEnv vec("VESPERFORGE_BAILING_MOE_WSUM_VEC");
    fused.set("1");
    epilogue.set("1");
    fused_norm.set("1");
    std::mt19937 rng(408);
    constexpr int m = 32, k = 8, d = 128, i = 64, e = 32;
    Array x = rand_bf16({m, d}, rng, 0.5f);
    std::array<uint32_t, m * k> routes{};
    for (int row = 0; row < m; ++row) {
        for (int lane = 0; lane < k; ++lane) {
            routes[row * k + lane] = (row * 7 + lane * 3) % e;
        }
    }
    Array ids(routes.data(), {m, k}, mx::uint32);
    Array weights = rand_f32({m, k}, rng, 0.25f);
    Array shared = rand_f32({m, d}, rng, 0.25f);
    for (int bits : {2, 3, 4, 6, 8}) {
        MoeLayerWeights w;
        w.gate_bank = quantize_expert_bank_affine(rand_f32({e, i, d}, rng), bits, 64);
        w.up_bank = quantize_expert_bank_affine(rand_f32({e, i, d}, rng), bits, 64);
        w.down_bank = quantize_expert_bank_affine(rand_f32({e, d, i}, rng), bits, 64);
        std::optional<Array> inverse;
        sorted.set("0");
        Array stock = moe_expert_project(x, w, ids, 7.0f, false, &inverse);
        check(!inverse, "ENV=0 must disable sorted affine projection");
        sorted.set("1");
        Array exact = moe_expert_project(x, w, ids, 7.0f, true, &inverse);
        check(!inverse && bits_equal(exact, stock), "exact affine projection must stay at 0 ULP");

        Array projected = moe_expert_project(x, w, ids, 7.0f, false, &inverse);
        check(inverse.has_value() && inverse->dtype() == mx::uint32 &&
              inverse->shape() == ids.shape(), "GPU affine prefill must return inverse routes");
        Array reordered = moe_down_route_order(projected, &*inverse);
        Array ref = moe_weighted_sum_add(stock, weights, shared);
        Array got = moe_weighted_sum_add(projected, weights, shared, &*inverse);
        check(bits_equal(got, moe_weighted_sum_add(reordered, weights, shared)),
              "sorted affine reduction must match explicit take at 0 ULP");
        check(mx::all(mx::isfinite(got)).item<bool>() && max_abs_diff(got, ref) < 0.05f &&
              mx::max(mx::abs(mx::astype(got, mx::float32) - mx::astype(ref, mx::float32)) /
                      (0.1f + mx::abs(mx::astype(ref, mx::float32)))).item<float>() < 0.15f,
              "sorted affine prefill must stay finite and close to stock");

        if (bits == 4) {
            Array small = mx::slice(ids, {0, 0}, {e * 4 / k - 1, k});
            Array small_x = mx::slice(x, {0, 0}, {small.shape(0), d});
            (void)moe_expert_project(small_x, w, small, 7.0f, false, &inverse);
            check(!inverse, "affine batches below four routes per expert must stay unsorted");
            mx::set_default_device(mx::Device::cpu);
            Array cpu = moe_expert_project(x, w, ids, 7.0f, false, &inverse);
            check(!inverse && bits_equal(cpu, moe_expert_project(x, w, ids, 7.0f, true)),
                  "CPU affine projection must use stock gather");
            mx::set_default_device(mx::Device::gpu);
        }
    }

    // Reverse the routed rows. Slice the inverse at a four-byte offset, and
    // keep non-finite routes in separate token rows.
    for (int width : {128, 4096}) {
        const float inf = std::numeric_limits<float>::infinity();
        const float nan = std::numeric_limits<float>::quiet_NaN();
        std::vector<uint32_t> offset_ids(m * k + 1);
        for (int j = 0; j < m * k; ++j) offset_ids[j + 1] = m * k - 1 - j;
        Array padded(offset_ids.data(), {m * k + 1}, mx::uint32);
        Array inverse = mx::reshape(mx::slice(padded, {1}, {m * k + 1}), {m, k});
        Array poison = mx::concatenate({mx::full({1, width}, nan, mx::bfloat16),
                                       mx::full({1, width}, inf, mx::bfloat16),
                                       mx::full({1, width}, -inf, mx::bfloat16)}, 0);
        Array data = rand_bf16({m * k - 3, width}, rng, 0.4f);
        Array ordered = mx::reshape(mx::concatenate({poison, data}, 0), {m, k, width});
        Array original = moe_down_route_order(ordered, &inverse);
        Array h = rand_bf16({m, width}, rng);
        Array norm = mx::ones({width}, mx::bfloat16);
        for (auto dtype : {mx::float32, mx::bfloat16}) {
            Array s = mx::astype(rand_f32({m, width}, rng), dtype);
            for (const char* use_vec : {"0", "1"}) {
                vec.set(use_vec);
                auto start = bailing_moe_wsum_add_dispatch_count();
                Array actual = moe_weighted_sum_add(ordered, weights, s, &inverse);
                check(bailing_moe_wsum_add_dispatch_count() == start + 1 &&
                      bits_equal(actual, moe_weighted_sum_add(original, weights, s)),
                      "scalar and vec4 inverse weighted sum must match explicit take at 0 ULP");
            }
            auto start = bailing_moe_wsum_add_res_rms_norm_dispatch_count();
            auto [actual_h, actual_n] = moe_wsum_add_residual_rms_norm(
                h, ordered, weights, s, norm, 1e-6f, &inverse);
            check(bailing_moe_wsum_add_res_rms_norm_dispatch_count() == start + 1,
                  "inverse residual RMSNorm must dispatch the fused kernel");
            auto [ref_h, ref_n] = moe_wsum_add_residual_rms_norm(h, original, weights, s, norm, 1e-6f);
            check(bits_equal(actual_h, ref_h) && bits_equal(actual_n, ref_n),
                  "inverse residual RMSNorm must match explicit take at 0 ULP");
            check(mx::all(mx::isfinite(mx::slice(actual_n, {0, 0}, {m - 1, width}))).item<bool>(),
                  "inverse residual RMSNorm must isolate non-finite routes");
        }
    }

    Array small = rand_bf16({2, 2, d}, rng);
    Array small_w = rand_f32({2, 2}, rng);
    Array small_s = rand_f32({2, d}, rng);
    Array small_h = rand_bf16({2, d}, rng);
    Array small_n = mx::ones({d}, mx::bfloat16);
    Array small_inverse = mx::reshape(mx::arange(3, -1, -1, mx::int32), {2, 2});
    small_inverse = mx::astype(small_inverse, mx::uint32);
    Array original = moe_down_route_order(small, &small_inverse);
    auto reduce = [&](bool gpu) {
        mx::set_default_device(gpu ? mx::Device::gpu : mx::Device::cpu);
        auto start = bailing_moe_wsum_add_dispatch_count();
        auto start_norm = bailing_moe_wsum_add_res_rms_norm_dispatch_count();
        check(bits_equal(moe_weighted_sum_add(small, small_w, small_s, &small_inverse),
                         moe_weighted_sum_add(original, small_w, small_s)),
              "small or CPU inverse weighted sum must match explicit take");
        auto [ah, an] = moe_wsum_add_residual_rms_norm(
            small_h, small, small_w, small_s, small_n, 1e-6f, &small_inverse);
        auto [rh, rn] = moe_wsum_add_residual_rms_norm(small_h, original, small_w, small_s, small_n, 1e-6f);
        check(bits_equal(ah, rh) && bits_equal(an, rn) &&
              bailing_moe_wsum_add_dispatch_count() == start &&
              bailing_moe_wsum_add_res_rms_norm_dispatch_count() == start_norm,
              "small or CPU inverse inputs must avoid custom device loads");
    };
    reduce(true);
    reduce(false);
    mx::set_default_device(mx::Device::gpu);
    std::cout << "PASS test_affine_sorted_moe\n";
}

void test_moe_wsum_add_residual_rms_norm_0ulp() {
    if (mx::default_device() != mx::Device::gpu) {
        std::cout << "SKIP test_moe_wsum_add_residual_rms_norm_0ulp (no GPU)\n";
        return;
    }

    ScopedEnv env_fused("VESPERFORGE_BAILING_FUSED_OPS");
    ScopedEnv env_wsum_norm("VESPERFORGE_BAILING_MOE_WSUM_NORM_FUSED");
    ScopedEnv env_fast("VESPERFORGE_BAILING_MOE_FAST_EPILOGUE");
    env_fused.set("1");
    env_wsum_norm.set("1");
    env_fast.set("1");

    auto exact_memcmp = [](const Array& a, const Array& b) {
        Array ac = mx::contiguous(a);
        Array bc = mx::contiguous(b);
        mx::eval({ac, bc});
        if (ac.shape() != bc.shape() || ac.dtype() != bc.dtype() || ac.nbytes() != bc.nbytes()) {
            return false;
        }
        return std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
    };

    std::mt19937 rng(403162);
    constexpr float eps = 1e-6f;
    constexpr int k_top = 8;

    // 1. Matrix sweep: M in {1, 2, 4, 8, 16, 33, 256} x D in {64, 2560, 4096, 8192} x s_down in {BF16, F32}.
    const std::array<int, 7> m_cases = {1, 2, 4, 8, 16, 33, 256};
    const std::array<int, 4> d_cases = {64, 2560, 4096, 8192};
    for (int d : d_cases) {
        Array nw = rand_bf16({d}, rng, 1.0f);
        mx::eval(nw);
        const bool expect_hit = bailing_moe_wsum_norm_dim_supported(d);
        for (int m : m_cases) {
            Array h = rand_bf16({m, d}, rng, 1.5f);
            Array r_down = rand_bf16({m, k_top, d}, rng, 1.5f);
            Array weights = rand_f32({m, k_top}, rng, 0.5f);
            Array s_f32 = rand_f32({m, d}, rng, 1.5f);
            Array s_bf16 = rand_bf16({m, d}, rng, 1.5f);
            mx::eval({h, r_down, weights, s_f32, s_bf16});

            for (int s_mode = 0; s_mode < 2; ++s_mode) {
                const bool is_bf16 = (s_mode == 1);
                const Array& s_in = is_bf16 ? s_bf16 : s_f32;

                // Stock reference (VESPERFORGE_BAILING_FUSED_OPS=0).
                env_fused.set("0");
                env_wsum_norm.set("1");
                const uint64_t stock_c0 = bailing_moe_wsum_add_res_rms_norm_dispatch_count();
                auto [h_stock, n_stock] = moe_wsum_add_residual_rms_norm(h, r_down, weights, s_in, nw, eps);
                mx::eval({h_stock, n_stock});
                check(bailing_moe_wsum_add_res_rms_norm_dispatch_count() == stock_c0,
                      "FUSED_OPS=0 must dispatch 0 moe_wsum_add_res_rms_norm kernels");

                // Unfused two-kernel reference (VESPERFORGE_BAILING_MOE_WSUM_NORM_FUSED=0).
                env_fused.set("1");
                env_wsum_norm.set("0");
                const uint64_t unf_c0 = bailing_moe_wsum_add_res_rms_norm_dispatch_count();
                auto [h_unf, n_unf] = moe_wsum_add_residual_rms_norm(h, r_down, weights, s_in, nw, eps);
                mx::eval({h_unf, n_unf});
                check(bailing_moe_wsum_add_res_rms_norm_dispatch_count() == unf_c0,
                      "WSUM_NORM_FUSED=0 must dispatch 0 moe_wsum_add_res_rms_norm kernels");

                // Fused kernel.
                env_wsum_norm.set("1");
                const uint64_t c0 = bailing_moe_wsum_add_res_rms_norm_dispatch_count();
                const uint64_t b0 = bailing_moe_wsum_add_res_rms_norm_bf16_dispatch_count();
                auto [h_fus, n_fus] = moe_wsum_add_residual_rms_norm(h, r_down, weights, s_in, nw, eps);
                mx::eval({h_fus, n_fus});
                const uint64_t dc = bailing_moe_wsum_add_res_rms_norm_dispatch_count() - c0;
                const uint64_t db = bailing_moe_wsum_add_res_rms_norm_bf16_dispatch_count() - b0;
                const std::string tag = "M=" + std::to_string(m) + " D=" + std::to_string(d) +
                                        (is_bf16 ? " s=BF16" : " s=F32");
                check(dc == (expect_hit ? 1u : 0u), "dispatch count mismatch " + tag);
                check(db == ((expect_hit && is_bf16) ? 1u : 0u), "bf16 dispatch count mismatch " + tag);
                check(mx::all(mx::isfinite(h_fus)).item<bool>() &&
                      mx::all(mx::isfinite(n_fus)).item<bool>(),
                      "fused outputs must be finite " + tag);
                check(exact_memcmp(h_fus, h_unf) && exact_memcmp(n_fus, n_unf),
                      "0-ULP mismatch vs unfused " + tag);
                check(exact_memcmp(h_fus, h_stock) && exact_memcmp(n_fus, n_stock),
                      "0-ULP mismatch vs stock FUSED_OPS=0 " + tag);
            }
        }
    }

    // 2. Row isolation under qNaN / +/-Inf in h, r_down, and s_down (both BF16 and F32).
    {
        constexpr int m = 4;
        constexpr int d = 4096;
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();

        std::vector<float> h_v(m * d, 0.25f);
        std::vector<float> r_v(m * k_top * d, 0.125f);
        std::vector<float> w_v(m * k_top, 0.25f);
        std::vector<float> s_v(m * d, 0.5f);
        // Poison row 1 with qNaN, +Inf, -Inf; keep rows 0, 2, 3 clean.
        h_v[1 * d + 0] = qnan;
        h_v[1 * d + 7] = inf;
        r_v[(1 * k_top + 3) * d + 12] = -inf;
        s_v[1 * d + 4095] = qnan;

        Array h = mx::astype(Array(h_v.data(), {m, d}, mx::float32), mx::bfloat16);
        Array r = mx::astype(Array(r_v.data(), {m, k_top, d}, mx::float32), mx::bfloat16);
        Array w(w_v.data(), {m, k_top}, mx::float32);
        Array s_f32(s_v.data(), {m, d}, mx::float32);
        Array s_bf16 = mx::astype(s_f32, mx::bfloat16);
        Array nw = rand_bf16({d}, rng, 1.0f);
        mx::eval({h, r, w, s_f32, s_bf16, nw});

        for (int s_mode = 0; s_mode < 2; ++s_mode) {
            const Array& s_in = (s_mode == 1) ? s_bf16 : s_f32;
            env_fused.set("1");
            env_wsum_norm.set("0");
            auto [h_ref, n_ref] = moe_wsum_add_residual_rms_norm(h, r, w, s_in, nw, eps);
            env_wsum_norm.set("1");
            const uint64_t c0 = bailing_moe_wsum_add_res_rms_norm_dispatch_count();
            auto [h_fus, n_fus] = moe_wsum_add_residual_rms_norm(h, r, w, s_in, nw, eps);
            mx::eval({h_ref, n_ref, h_fus, n_fus});
            check(bailing_moe_wsum_add_res_rms_norm_dispatch_count() == c0 + 1u,
                  "NaN/Inf row isolation must dispatch fused kernel");
            check(exact_memcmp(h_fus, h_ref) && exact_memcmp(n_fus, n_ref),
                  "NaN/Inf row isolation 0-ULP mismatch");
            for (int clean_row : std::array<int, 3>{0, 2, 3}) {
                Array hr = mx::slice(h_fus, {clean_row, 0}, {clean_row + 1, d});
                Array nr = mx::slice(n_fus, {clean_row, 0}, {clean_row + 1, d});
                check(mx::all(mx::isfinite(hr)).item<bool>() &&
                      mx::all(mx::isfinite(nr)).item<bool>(),
                      "clean row must remain finite under adjacent NaN/Inf row");
            }
        }
    }

    // 3. Recycled qNaN-poisoned Metal buffer pool reuse and lazy non-contiguous views.
    {
        constexpr int m = 16;
        constexpr int d = 4096;
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        Array h = rand_bf16({m, d}, rng, 1.0f);
        Array r = rand_bf16({m, k_top, d}, rng, 1.0f);
        Array w = rand_f32({m, k_top}, rng, 0.4f);
        Array s = rand_bf16({m, d}, rng, 1.0f);
        Array nw = rand_bf16({d}, rng, 1.0f);
        mx::eval({h, r, w, s, nw});

        env_fused.set("1");
        env_wsum_norm.set("0");
        auto [h_ref, n_ref] = moe_wsum_add_residual_rms_norm(h, r, w, s, nw, eps);
        mx::eval({h_ref, n_ref});

        std::set<const void*> poisoned;
        {
            mx::synchronize();
            mx::clear_cache();
            std::vector<Array> trash;
            for (int i = 0; i < 6; ++i) {
                trash.push_back(mx::full({m, d}, qnan, mx::bfloat16));
            }
            mx::eval(trash);
            mx::synchronize();
            for (const auto& t : trash) poisoned.insert(t.data<void>());
        }

        env_wsum_norm.set("1");
        auto [h_fus, n_fus] = moe_wsum_add_residual_rms_norm(h, r, w, s, nw, eps);
        mx::eval({h_fus, n_fus});
        mx::synchronize();
        check(poisoned.contains(h_fus.data<void>()) || poisoned.contains(n_fus.data<void>()),
              "qNaN pool moe_wsum_add_res_rms_norm did not reuse a poisoned buffer");
        check(exact_memcmp(h_fus, h_ref) && exact_memcmp(n_fus, n_ref),
              "qNaN pool moe_wsum_add_res_rms_norm 0-ULP mismatch");

        // Non-contiguous sliced inputs.
        Array h_pad = mx::concatenate({mx::zeros({2, d}, mx::bfloat16), h}, 0);
        Array h_sl = mx::slice(h_pad, {2, 0}, {2 + m, d});
        auto [h_sl_out, n_sl_out] = moe_wsum_add_residual_rms_norm(h_sl, r, w, s, nw, eps);
        check(exact_memcmp(h_sl_out, h_ref) && exact_memcmp(n_sl_out, n_ref),
              "sliced input moe_wsum_add_res_rms_norm 0-ULP mismatch");
    }

    // 4. End-to-end dispatch increments & 0-ULP across prefill, decode, verify, verify_batch, draft_batch.
    {
        auto cfg = BailingV3Config::mini_flash();
        cfg.num_nextn_layers = 1;
        cfg.qk_nope_dim = 128;
        cfg.qk_rope_dim = 64;
        cfg.v_head_dim = 128;
        cfg.head_dim = 128;
        cfg.kv_lora_rank = 64;
        cfg.num_heads = 4;
        cfg.hidden_size = 512;
        cfg.dense_inter_size = 512;
        cfg.moe_inter_size = 128;
        cfg.num_experts = 16;
        cfg.n_group = 4;
        cfg.topk_group = 2;
        cfg.top_k = 8;
        cfg.q_lora_rank = 128;
        auto model = build_synth_model(cfg, 403999u, false);
        std::vector<int32_t> prompt(16);
        for (int i = 0; i < 16; ++i) prompt[static_cast<size_t>(i)] = (i * 5 + 1) % cfg.vocab_size;

        auto run_all_paths = [&](const char* wsum_env, bool expect_inc) {
            env_fused.set("1");
            env_wsum_norm.set(wsum_env);
            BailingSession s0(cfg, LatentKvMode::bf16);
            BailingSession s1(cfg, LatentKvMode::bf16);
            s0.mtp_enabled = true;
            s1.mtp_enabled = true;

            const uint64_t c_pre0 = bailing_moe_wsum_add_res_rms_norm_dispatch_count();
            const std::array<PrefillLane, 2> pre_lanes{{{&s0, prompt}, {&s1, prompt}}};
            Array pre_logits = forward_prefill_cohort(model, pre_lanes, vf::precision::c_bailing_prefill, true);
            const uint64_t d_pre = bailing_moe_wsum_add_res_rms_norm_dispatch_count() - c_pre0;

            const uint64_t c_dec0 = bailing_moe_wsum_add_res_rms_norm_dispatch_count();
            std::vector<BailingSession*> dec_sess{&s0, &s1};
            const std::array<int32_t, 2> dec_toks{3, 5};
            Array dec_logits = forward_decode_batch(model, dec_sess, dec_toks, vf::precision::exact);
            const uint64_t d_dec = bailing_moe_wsum_add_res_rms_norm_dispatch_count() - c_dec0;

            const uint64_t c_dr0 = bailing_moe_wsum_add_res_rms_norm_dispatch_count();
            const Array lh0 = s0.last_hidden();
            const Array lh1 = s1.last_hidden();
            const std::array<MtpDraftLane, 2> dr_lanes{{
                {&s0, &lh0, 7, s0.position() - 1},
                {&s1, &lh1, 9, s1.position() - 1},
            }};
            auto dr_res = forward_mtp_draft_batch(model, dr_lanes, vf::precision::exact);
            const uint64_t d_dr = bailing_moe_wsum_add_res_rms_norm_dispatch_count() - c_dr0;

            const uint64_t c_vb0 = bailing_moe_wsum_add_res_rms_norm_dispatch_count();
            const std::array<int32_t, 2> v0{7, dr_res[0].draft_token};
            const std::array<int32_t, 2> v1{9, dr_res[1].draft_token};
            const std::array<PrefillLane, 2> vb_lanes{{{&s0, v0}, {&s1, v1}}};
            auto vb_res = forward_mtp_verify_batch(model, vb_lanes, vf::precision::exact);
            const uint64_t d_vb = bailing_moe_wsum_add_res_rms_norm_dispatch_count() - c_vb0;

            // Single-lane forward_mtp_verify.
            BailingSession s2(cfg, LatentKvMode::bf16);
            s2.mtp_enabled = true;
            (void)forward_prefill(model, s2, prompt, vf::precision::exact, false);
            auto dr2 = forward_mtp_draft(model, s2, s2.last_hidden(), 11, s2.position() - 1, vf::precision::exact);
            const uint64_t c_v0 = bailing_moe_wsum_add_res_rms_norm_dispatch_count();
            const std::array<int32_t, 2> v2{11, dr2.draft_token};
            auto v_res = forward_mtp_verify(model, s2, v2, vf::precision::exact);
            const uint64_t d_v = bailing_moe_wsum_add_res_rms_norm_dispatch_count() - c_v0;

            if (expect_inc) {
                check(d_pre > 0 && d_dec > 0 && d_dr > 0 && d_vb > 0 && d_v > 0,
                      "fused moe_wsum_add_res_rms_norm must increment across prefill/decode/draft/verify");
            } else {
                check(d_pre == 0 && d_dec == 0 && d_dr == 0 && d_vb == 0 && d_v == 0,
                      "WSUM_NORM_FUSED=0 must dispatch 0 fused moe_wsum_add_res_rms_norm kernels");
            }
            return std::tuple{pre_logits, dec_logits, dr_res[0].draft_token, dr_res[1].draft_token,
                              vb_res[0].emitted, vb_res[1].emitted, v_res.emitted, s0.last_hidden()};
        };

        auto [pre0, dec0, dr0a, dr0b, vb0a, vb0b, v0e, lh0] = run_all_paths("0", false);
        auto [pre1, dec1, dr1a, dr1b, vb1a, vb1b, v1e, lh1] = run_all_paths("1", true);
        check(exact_memcmp(pre1, pre0), "all-path prefill 0-ULP mismatch");
        check(exact_memcmp(dec1, dec0), "all-path decode 0-ULP mismatch");
        check(exact_memcmp(lh1, lh0), "all-path last_hidden 0-ULP mismatch");
        check(dr1a == dr0a && dr1b == dr0b && vb1a == vb0a && vb1b == vb0b && v1e == v0e,
              "all-path MTP draft/verify token mismatch");
    }

    std::cout << "PASS test_moe_wsum_add_residual_rms_norm_0ulp\n";
}

void test_paged_latent_kv_single_pass_page_init() {
    ScopedEnv env_init("VESPERFORGE_BAILING_FUSED_PAGE_INIT");
    ScopedEnv env_pack("VESPERFORGE_BAILING_KV_PACK");
    env_init.set("1");
    env_pack.set("1");

    auto exact_memcmp = [](const Array& a, const Array& b) {
        Array ac = mx::contiguous(a);
        Array bc = mx::contiguous(b);
        mx::eval({ac, bc});
        if (ac.shape() != bc.shape() || ac.dtype() != bc.dtype() || ac.nbytes() != bc.nbytes()) {
            return false;
        }
        return std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
    };
    auto raw_page = [](const PagedLatentKvPool& pool, int page_idx) {
        std::vector<Array> roots;
        pool.retain_append_roots(page_idx * pool.page_rows(), roots);
        check(!roots.empty(), "retain_append_roots returned empty");
        return roots[0];
    };

    std::mt19937 rng(598001);
    constexpr int rank = 512;
    constexpr int rope = 64;
    constexpr int page_rows = 4096;

    // 1. 0-ULP parity across {bf16, q8_0} x take in {1, 37, 1024, 4096}, exact 0x0000 zero tail,
    //    q8 dispatch counter invariance, and recycled qNaN-poisoned Metal buffer reuse.
    for (LatentKvMode mode : {LatentKvMode::bf16, LatentKvMode::q8_0}) {
        for (int take : {1, 37, 1024, 4096}) {
            Array c = rand_bf16({take, rank}, rng, 1.5f);
            Array k = rand_bf16({take, rope}, rng, 1.5f);
            mx::eval({c, k});

            env_init.set("0");
            const uint64_t c0_before = bailing_kv_pack_dispatch_count();
            PagedLatentKvPool pool0(rank, rope, page_rows, 1048576, mode);
            pool0.append(c, k);
            Array p0 = raw_page(pool0, 0);
            mx::eval(p0);
            const uint64_t dc0 = bailing_kv_pack_dispatch_count() - c0_before;

            std::set<const void*> poisoned;
            {
                mx::synchronize();
                mx::clear_cache();
                std::vector<Array> trash;
                for (int i = 0; i < 4; ++i) {
                    if (mode == LatentKvMode::bf16) {
                        trash.push_back(mx::full({page_rows, rank + rope},
                                                 std::numeric_limits<float>::quiet_NaN(), mx::bfloat16));
                    } else {
                        trash.push_back(mx::full({page_rows, LatentKvPage::q8_row_bytes(rank, rope)},
                                                 uint8_t(0x7f), mx::uint8));
                    }
                }
                mx::eval(trash);
                mx::synchronize();
                for (const auto& t : trash) poisoned.insert(t.data<void>());
            }

            env_init.set("1");
            const uint64_t c1_before = bailing_kv_pack_dispatch_count();
            PagedLatentKvPool pool1(rank, rope, page_rows, 1048576, mode);
            pool1.append(c, k);
            Array p1 = raw_page(pool1, 0);
            mx::eval(p1);
            mx::synchronize();
            const uint64_t dc1 = bailing_kv_pack_dispatch_count() - c1_before;

            check(dc0 == dc1, "q8 pack dispatch count delta must match ENV=0");
            check(poisoned.contains(p1.data<void>()),
                  "single-pass page init did not reuse a poisoned Metal buffer");
            check(exact_memcmp(p0, p1), "single-pass page init 0-ULP mismatch");
            if (take < page_rows) {
                Array tail = mx::slice(p1, {take, 0}, {page_rows, p1.shape(1)});
                check(exact_memcmp(tail, mx::zeros(tail.shape(), tail.dtype())),
                      "single-pass page init tail must be exact 0x0000");
            }
        }
    }

    // 2. Special float bits: qNaN, +Inf, -Inf, -0.0, +0.0, subnormals.
    {
        const uint16_t special_bits[8] = {
            0x7fc0, 0x7fc1, 0x7f80, 0xff80, 0x8000, 0x0000, 0x0001, 0xbf80,
        };
        std::vector<uint16_t> c_bits(4 * rank, 0x3f80);
        std::vector<uint16_t> k_bits(4 * rope, 0x3f80);
        for (int i = 0; i < 8; ++i) {
            c_bits[static_cast<size_t>(i)] = special_bits[i];
            c_bits[static_cast<size_t>(rank + 31 + i)] = special_bits[i];
            k_bits[static_cast<size_t>(i)] = special_bits[i];
            k_bits[static_cast<size_t>(rope + i)] = special_bits[i];
        }
        Array c = mx::view(Array(c_bits.data(), {4, rank}, mx::uint16), mx::bfloat16);
        Array k = mx::view(Array(k_bits.data(), {4, rope}, mx::uint16), mx::bfloat16);
        mx::eval({c, k});
        for (LatentKvMode mode : {LatentKvMode::bf16, LatentKvMode::q8_0}) {
            env_init.set("0");
            PagedLatentKvPool p0(rank, rope, 16, 1024, mode);
            p0.append(c, k);
            Array s0 = raw_page(p0, 0);
            env_init.set("1");
            PagedLatentKvPool p1(rank, rope, 16, 1024, mode);
            p1.append(c, k);
            Array s1 = raw_page(p1, 0);
            check(exact_memcmp(s0, s1), "special float bits 0-ULP mismatch");
        }
    }

    // 3. +2B/+4B/+6B byte-offset slices, transposed non-contiguous views, and non-8-aligned dims.
    {
        Array c_big = rand_bf16({10, rank + 7}, rng, 1.0f);
        Array k_big = rand_bf16({10, rope + 7}, rng, 1.0f);
        mx::eval({c_big, k_big});
        for (int col_off : {1, 2, 3}) {
            Array c_sl = mx::slice(c_big, {1, col_off}, {6, col_off + rank});
            Array k_sl = mx::slice(k_big, {1, col_off}, {6, col_off + rope});
            for (LatentKvMode mode : {LatentKvMode::bf16, LatentKvMode::q8_0}) {
                env_init.set("0");
                PagedLatentKvPool p0(rank, rope, 16, 1024, mode);
                p0.append(c_sl, k_sl);
                Array s0 = raw_page(p0, 0);
                env_init.set("1");
                PagedLatentKvPool p1(rank, rope, 16, 1024, mode);
                p1.append(c_sl, k_sl);
                Array s1 = raw_page(p1, 0);
                check(exact_memcmp(s0, s1), "offset slice 0-ULP mismatch");
            }
        }

        Array c_t = mx::transpose(rand_bf16({rank, 5}, rng, 1.0f));
        Array k_t = mx::transpose(rand_bf16({rope, 5}, rng, 1.0f));
        mx::eval({c_t, k_t});
        for (LatentKvMode mode : {LatentKvMode::bf16, LatentKvMode::q8_0}) {
            env_init.set("0");
            PagedLatentKvPool p0(rank, rope, 16, 1024, mode);
            p0.append(c_t, k_t);
            Array s0 = raw_page(p0, 0);
            env_init.set("1");
            PagedLatentKvPool p1(rank, rope, 16, 1024, mode);
            p1.append(c_t, k_t);
            Array s1 = raw_page(p1, 0);
            check(exact_memcmp(s0, s1), "transposed non-contiguous view 0-ULP mismatch");
        }

        // Non-multiple-of-8 latent_dim (32 + 6 = 38) and row_bytes % 4 == 2 (32 + 2 + 12 = 46).
        Array c_odd = rand_bf16({3, 32}, rng, 1.0f);
        Array k_odd = rand_bf16({3, 6}, rng, 1.0f);
        mx::eval({c_odd, k_odd});
        for (LatentKvMode mode : {LatentKvMode::bf16, LatentKvMode::q8_0}) {
            env_init.set("0");
            PagedLatentKvPool p0(32, 6, 11, 64, mode);
            p0.append(c_odd, k_odd);
            Array s0 = raw_page(p0, 0);
            env_init.set("1");
            PagedLatentKvPool p1(32, 6, 11, 64, mode);
            p1.append(c_odd, k_odd);
            Array s1 = raw_page(p1, 0);
            check(exact_memcmp(s0, s1), "non-8-aligned dim 0-ULP mismatch");
        }
    }

    // 4. <8 elements fallback, KV_PACK=0 fallback, and CPU device fallback.
    {
        Array c_small = rand_bf16({1, 32}, rng, 1.0f);
        Array k_small = rand_bf16({1, 4}, rng, 1.0f);
        mx::eval({c_small, k_small});
        for (LatentKvMode mode : {LatentKvMode::bf16, LatentKvMode::q8_0}) {
            env_init.set("0");
            PagedLatentKvPool p0(32, 4, 8, 64, mode);
            p0.append(c_small, k_small);
            Array s0 = raw_page(p0, 0);
            env_init.set("1");
            PagedLatentKvPool p1(32, 4, 8, 64, mode);
            p1.append(c_small, k_small);
            Array s1 = raw_page(p1, 0);
            check(exact_memcmp(s0, s1), "<8 elements fallback 0-ULP mismatch");
        }

        // KV_PACK=0 fallback with FUSED_PAGE_INIT=1.
        Array c_fb = rand_bf16({3, 64}, rng, 1.0f);
        Array k_fb = rand_bf16({3, 16}, rng, 1.0f);
        mx::eval({c_fb, k_fb});
        env_pack.set("0");
        env_init.set("0");
        PagedLatentKvPool qp0(64, 16, 16, 64, LatentKvMode::q8_0);
        qp0.append(c_fb, k_fb);
        Array qs0 = raw_page(qp0, 0);
        env_init.set("1");
        PagedLatentKvPool qp1(64, 16, 16, 64, LatentKvMode::q8_0);
        qp1.append(c_fb, k_fb);
        Array qs1 = raw_page(qp1, 0);
        check(exact_memcmp(qs0, qs1), "KV_PACK=0 fallback 0-ULP mismatch");
        env_pack.set("1");

        // CPU device fallback.
        mx::set_default_device(mx::Device::cpu);
        Array c_cpu = rand_bf16({2, 64}, rng, 1.0f);
        Array k_cpu = rand_bf16({2, 16}, rng, 1.0f);
        mx::eval({c_cpu, k_cpu});
        for (LatentKvMode mode : {LatentKvMode::bf16, LatentKvMode::q8_0}) {
            env_init.set("0");
            PagedLatentKvPool p0(64, 16, 8, 64, mode);
            p0.append(c_cpu, k_cpu);
            Array s0 = raw_page(p0, 0);
            env_init.set("1");
            PagedLatentKvPool p1(64, 16, 8, 64, mode);
            p1.append(c_cpu, k_cpu);
            Array s1 = raw_page(p1, 0);
            check(exact_memcmp(s0, s1), "CPU fallback 0-ULP mismatch");
        }
        mx::set_default_device(mx::Device::gpu);
    }

    // 5. Cross-page append (page_off > 0 spilling into fresh page 1), max_rows clamp,
    //    and truncate rollback at page boundary preserving held copy.
    {
        Array c_head = rand_bf16({10, 64}, rng, 1.0f);
        Array k_head = rand_bf16({10, 16}, rng, 1.0f);
        Array c_span = rand_bf16({12, 64}, rng, 1.0f);
        Array k_span = rand_bf16({12, 16}, rng, 1.0f);
        Array c_re = rand_bf16({5, 64}, rng, 1.0f);
        Array k_re = rand_bf16({5, 16}, rng, 1.0f);
        mx::eval({c_head, k_head, c_span, k_span, c_re, k_re});

        for (LatentKvMode mode : {LatentKvMode::bf16, LatentKvMode::q8_0}) {
            // Cross-page spill with max_rows=26 clamping page 1 capacity to 10.
            env_init.set("0");
            PagedLatentKvPool p0(64, 16, 16, 26, mode);
            p0.append(c_head, k_head);
            p0.append(c_span, k_span);
            Array p0_s0 = raw_page(p0, 0);
            Array p0_s1 = raw_page(p0, 1);

            env_init.set("1");
            PagedLatentKvPool p1(64, 16, 16, 26, mode);
            p1.append(c_head, k_head);
            p1.append(c_span, k_span);
            Array p1_s0 = raw_page(p1, 0);
            Array p1_s1 = raw_page(p1, 1);

            check(p1.capacity_rows() == 26 && p1_s1.shape(0) == 10,
                  "max_rows clamp on fresh page 1");
            check(exact_memcmp(p0_s0, p1_s0) && exact_memcmp(p0_s1, p1_s1),
                  "cross-page spill 0-ULP mismatch");

            // Truncate to page boundary and re-append without mutating held snapshot copy.
            const PagedLatentKvPool held = p1;
            Array held_s1 = raw_page(held, 1);
            mx::eval(held_s1);

            p1.truncate(16);
            p1.append(c_re, k_re);
            check(p1.length() == 21 && p1.page_count() == 2, "truncate re-append length");
            Array new_s1 = raw_page(p1, 1);
            mx::eval(new_s1);
            check(new_s1.data<void>() != held_s1.data<void>(),
                  "truncate re-append must not mutate held page copy");
            Array tail = mx::slice(new_s1, {5, 0}, {10, new_s1.shape(1)});
            check(exact_memcmp(tail, mx::zeros(tail.shape(), tail.dtype())),
                  "truncate re-append tail must be exact 0x0000");

            auto [rc1, rk1] = p1.read_latent(21);
            env_init.set("0");
            PagedLatentKvPool pref(64, 16, 16, 26, mode);
            pref.append(c_head, k_head);
            pref.append(mx::slice(c_span, {0, 0}, {6, 64}), mx::slice(k_span, {0, 0}, {6, 16}));
            pref.append(c_re, k_re);
            auto [rc0, rk0] = pref.read_latent(21);
            check(exact_memcmp(rc1, rc0) && exact_memcmp(rk1, rk0),
                  "truncate re-append valid rows 0-ULP mismatch");
        }
    }

    std::cout << "PASS test_paged_latent_kv_single_pass_page_init (0 ULP)\n";
}

void test_decode_verify_stage_async_and_tail_commit() {
    struct ScopedEnv {
        std::string name;
        std::optional<std::string> saved;
        explicit ScopedEnv(const char* key) : name(key) {
            if (const char* v = std::getenv(key)) saved = v;
        }
        ~ScopedEnv() {
            if (saved) ::setenv(name.c_str(), saved->c_str(), 1);
            else ::unsetenv(name.c_str());
        }
        void set(const char* val) const { ::setenv(name.c_str(), val, 1); }
    };

    ScopedEnv env_stage("VESPERFORGE_BAILING_DECODE_STAGE_ASYNC");
    ScopedEnv env_tail("VESPERFORGE_BAILING_ASYNC_TAIL_COMMIT");

    auto cfg = BailingV3Config::mini_air();
    cfg.num_hidden_layers = 12;
    cfg.layer_group_size = 4;  // 3 groups -> 2 mid-pass stage flushes
    cfg.first_k_dense_replace = 2;
    cfg.num_nextn_layers = 1;
    cfg.kv_page_rows = 8;
    const int mtp_layer = cfg.num_hidden_layers;
    auto model = build_synth_model(cfg, 1264, false, 4);

    auto same_session_state = [&](const BailingSession& a, const BailingSession& b, const std::string& label) {
        check(a.position() == b.position() && a.rope_pos() == b.rope_pos(), label + ": position");
        check(a.has_last_hidden() == b.has_last_hidden(), label + ": has_last_hidden");
        if (a.has_last_hidden()) {
            check(bits_equal(a.last_hidden(), b.last_hidden()), label + ": last_hidden");
        }
        for (int l = 0; l < cfg.total_layers(); ++l) {
            if (cfg.is_mla_layer(l)) {
                const auto& ka = a.mla_kv(l);
                const auto& kb = b.mla_kv(l);
                check(ka.length() == kb.length(), label + ": MLA KV len layer " + std::to_string(l));
                if (ka.length() > 0) {
                    auto [ca, pa] = ka.read_latent(ka.length());
                    auto [cb, pb] = kb.read_latent(kb.length());
                    check(bits_equal(ca, cb) && bits_equal(pa, pb),
                          label + ": MLA KV bits layer " + std::to_string(l));
                }
            } else {
                const auto& sa = a.kda_state(l);
                const auto& sb = b.kda_state(l);
                check(bits_equal(sa.recurrent, sb.recurrent) &&
                          bits_equal(sa.conv_q, sb.conv_q) &&
                          bits_equal(sa.conv_k, sb.conv_k) &&
                          bits_equal(sa.conv_v, sb.conv_v),
                      label + ": KDA state layer " + std::to_string(l));
            }
        }
    };

    const std::array<std::pair<const char*, const char*>, 3> modes = {{
        {"1", "1"},
        {"1", "0"},
        {"0", "1"},
    }};

    // 1. forward_prefill_cohort + forward_decode_batch (W=1 and W=4, MTP on/off, bf16 and q8_0).
    for (LatentKvMode kv_mode : {LatentKvMode::bf16, LatentKvMode::q8_0}) {
        for (bool mtp_on : {false, true}) {
            for (int width : {1, 4}) {
                const std::string tag = "decode W=" + std::to_string(width) +
                    " mtp=" + std::to_string(mtp_on) +
                    " q8=" + std::to_string(kv_mode == LatentKvMode::q8_0);
                std::vector<std::vector<int32_t>> prompts(static_cast<size_t>(width));
                for (int w = 0; w < width; ++w) {
                    prompts[static_cast<size_t>(w)].resize(static_cast<size_t>(6 + w));
                    for (size_t j = 0; j < prompts[static_cast<size_t>(w)].size(); ++j) {
                        prompts[static_cast<size_t>(w)][j] = static_cast<int32_t>((w * 19 + j * 7 + 3) % cfg.vocab_size);
                    }
                }

                auto run_decode = [&](const char* stage_v, const char* tail_v,
                                      std::vector<BailingSession>& sessions,
                                      std::vector<Array>& logits_out) {
                    env_stage.set(stage_v);
                    env_tail.set(tail_v);
                    sessions.clear();
                    logits_out.clear();
                    sessions.reserve(static_cast<size_t>(width));
                    std::vector<PrefillLane> pf_lanes;
                    for (int w = 0; w < width; ++w) {
                        sessions.emplace_back(cfg, kv_mode);
                        sessions.back().mtp_enabled = mtp_on;
                        pf_lanes.push_back({&sessions.back(), prompts[static_cast<size_t>(w)], true});
                    }
                    Array pf_logits = forward_prefill_cohort(model, pf_lanes, vf::precision::exact, false);
                    logits_out.push_back(pf_logits);

                    std::vector<BailingSession*> ptrs;
                    std::vector<int32_t> toks(static_cast<size_t>(width));
                    Array ids = mx::argmax(pf_logits, -1);
                    mx::eval(ids);
                    const auto* p = ids.data<uint32_t>();
                    for (int w = 0; w < width; ++w) {
                        ptrs.push_back(&sessions[static_cast<size_t>(w)]);
                        toks[static_cast<size_t>(w)] = static_cast<int32_t>(p[w]);
                    }
                    for (int step = 0; step < 3; ++step) {
                        Array dec = forward_decode_batch(model, ptrs, toks, vf::precision::exact);
                        logits_out.push_back(dec);
                        Array next_ids = mx::argmax(dec, -1);
                        mx::eval(next_ids);
                        const auto* np = next_ids.data<uint32_t>();
                        for (int w = 0; w < width; ++w) {
                            toks[static_cast<size_t>(w)] = static_cast<int32_t>(np[w]);
                        }
                    }
                };

                std::vector<BailingSession> ref_s;
                std::vector<Array> ref_logits;
                run_decode("0", "0", ref_s, ref_logits);
                for (const auto& [sv, tv] : modes) {
                    std::vector<BailingSession> cand_s;
                    std::vector<Array> cand_logits;
                    run_decode(sv, tv, cand_s, cand_logits);
                    const std::string mtag = tag + " (" + sv + "," + tv + ")";
                    check(cand_logits.size() == ref_logits.size(), mtag + ": logits count");
                    for (size_t i = 0; i < ref_logits.size(); ++i) {
                        check(bits_equal(ref_logits[i], cand_logits[i]), mtag + ": logits " + std::to_string(i));
                    }
                    for (int w = 0; w < width; ++w) {
                        same_session_state(ref_s[static_cast<size_t>(w)], cand_s[static_cast<size_t>(w)],
                                           mtag + " lane " + std::to_string(w));
                    }
                }
            }
        }
    }

    // 2. forward_mtp_verify -> forward_mtp_draft multi-step chain
    //    (kept=1 full reject, kept=seq_len full accept, crossing kv_page_rows=8 boundary).
    {
        const std::vector<int32_t> prompt = {2, 5, 9, 14, 21, 30};  // pos=6, verify seq=4 crosses page_rows=8
        std::vector<int32_t> oracle;
        {
            env_stage.set("0");
            env_tail.set("0");
            BailingSession o(cfg);
            Array lg = forward_prefill(model, o, prompt, vf::precision::exact);
            int32_t tok = static_cast<int32_t>(mx::argmax(lg, -1).item<uint32_t>());
            oracle.push_back(tok);
            for (int k = 0; k < 10; ++k) {
                std::vector<BailingSession*> one{&o};
                Array d = forward_decode_batch(model, one, {&tok, 1}, vf::precision::exact);
                tok = static_cast<int32_t>(mx::argmax(d, -1).item<uint32_t>());
                oracle.push_back(tok);
            }
        }

        auto run_verify_chain = [&](const char* stage_v, const char* tail_v,
                                    BailingSession& sess, std::vector<int32_t>& emitted_all) {
            env_stage.set(stage_v);
            env_tail.set(tail_v);
            sess.reset();
            sess.mtp_enabled = true;
            emitted_all.clear();
            (void)forward_prefill(model, sess, prompt, vf::precision::exact);
            (void)forward_mtp_draft(model, sess, sess.last_hidden(), oracle[0], sess.position() - 1, vf::precision::exact);

            // Step A: kept=1 (full reject) crossing kv_page_rows=8 (tentative 6+4=10 -> truncate to 7).
            std::vector<int32_t> s1 = {oracle[0], (oracle[1] + 1) % cfg.vocab_size,
                                       (oracle[2] + 2) % cfg.vocab_size, (oracle[3] + 3) % cfg.vocab_size};
            auto r1 = forward_mtp_verify(model, sess, s1, vf::precision::exact);
            check(r1.kept_inputs == 1 && r1.accepted_drafts == 0, "stage async verify full-reject kept");
            emitted_all.insert(emitted_all.end(), r1.emitted.begin(), r1.emitted.end());
            auto d1 = forward_mtp_draft(model, sess, sess.last_hidden(), r1.emitted.back(),
                                        sess.position() - 1, vf::precision::exact);
            emitted_all.push_back(d1.draft_token);

            // Step B: kept=4 (full accept, crosses page boundary 7+4=11).
            std::vector<int32_t> s2 = {oracle[1], oracle[2], oracle[3], oracle[4]};
            auto r2 = forward_mtp_verify(model, sess, s2, vf::precision::exact);
            check(r2.kept_inputs == 4 && r2.accepted_drafts == 3, "stage async verify full-accept kept");
            emitted_all.insert(emitted_all.end(), r2.emitted.begin(), r2.emitted.end());
            auto d2 = forward_mtp_draft(model, sess, sess.last_hidden(), r2.emitted.back(),
                                        sess.position() - 1, vf::precision::exact);
            emitted_all.push_back(d2.draft_token);
        };

        BailingSession ref_v(cfg);
        std::vector<int32_t> ref_em;
        run_verify_chain("0", "0", ref_v, ref_em);
        for (const auto& [sv, tv] : modes) {
            BailingSession cand_v(cfg);
            std::vector<int32_t> cand_em;
            run_verify_chain(sv, tv, cand_v, cand_em);
            const std::string tag = std::string("verify_chain (") + sv + "," + tv + ")";
            check(cand_em == ref_em, tag + ": emitted tokens");
            same_session_state(ref_v, cand_v, tag);
        }
    }

    // 3. forward_mtp_verify_batch -> forward_mtp_draft_batch multi-step chain
    //    (heterogeneous lengths [1,2,2,2] and mixed kept={1,2,2,1}).
    {
        const std::array<std::vector<int32_t>, 4> prompts = {{
            {3, 7, 11, 15, 19},
            {4, 8, 12, 16, 20, 24},
            {5, 9, 13, 17, 21, 25, 29},
            {6, 10, 14, 18, 22, 26},
        }};
        std::array<std::vector<int32_t>, 4> oracles;
        {
            env_stage.set("0");
            env_tail.set("0");
            for (int i = 0; i < 4; ++i) {
                BailingSession o(cfg);
                Array lg = forward_prefill(model, o, prompts[static_cast<size_t>(i)], vf::precision::exact);
                int32_t tok = static_cast<int32_t>(mx::argmax(lg, -1).item<uint32_t>());
                oracles[static_cast<size_t>(i)].push_back(tok);
                for (int k = 0; k < 6; ++k) {
                    std::vector<BailingSession*> one{&o};
                    Array d = forward_decode_batch(model, one, {&tok, 1}, vf::precision::exact);
                    tok = static_cast<int32_t>(mx::argmax(d, -1).item<uint32_t>());
                    oracles[static_cast<size_t>(i)].push_back(tok);
                }
            }
        }

        auto run_batch_chain = [&](const char* stage_v, const char* tail_v,
                                   std::vector<BailingSession>& sessions,
                                   std::vector<int32_t>& emitted_all) {
            env_stage.set(stage_v);
            env_tail.set(tail_v);
            sessions.clear();
            emitted_all.clear();
            sessions.reserve(4);
            for (int i = 0; i < 4; ++i) {
                sessions.emplace_back(cfg);
                sessions.back().mtp_enabled = true;
                (void)forward_prefill(model, sessions.back(), prompts[static_cast<size_t>(i)], vf::precision::exact);
            }
            std::array<MtpDraftLane, 4> init_dl{};
            for (int i = 0; i < 4; ++i) {
                init_dl[static_cast<size_t>(i)] = {&sessions[static_cast<size_t>(i)],
                                                   &sessions[static_cast<size_t>(i)].last_hidden(),
                                                   oracles[static_cast<size_t>(i)][0],
                                                   sessions[static_cast<size_t>(i)].position() - 1};
            }
            (void)forward_mtp_draft_batch(model, init_dl, vf::precision::exact);

            // Step 1: heterogeneous [1, 2, 2, 2] with kept = {1, 2, 2, 1}.
            const std::vector<int32_t> l0 = {oracles[0][0]};
            const std::vector<int32_t> l1 = {oracles[1][0], oracles[1][1]};
            const std::vector<int32_t> l2 = {oracles[2][0], oracles[2][1]};
            const std::vector<int32_t> l3 = {oracles[3][0], (oracles[3][1] + 1) % cfg.vocab_size};
            const std::array<PrefillLane, 4> vl1 = {{
                {&sessions[0], l0}, {&sessions[1], l1}, {&sessions[2], l2}, {&sessions[3], l3},
            }};
            auto r1 = forward_mtp_verify_batch(model, vl1, vf::precision::exact);
            check(r1[0].kept_inputs == 1 && r1[1].kept_inputs == 2 &&
                      r1[2].kept_inputs == 2 && r1[3].kept_inputs == 1,
                  "batch verify step 1 mixed kept");
            std::array<MtpDraftLane, 4> dl1{};
            for (int i = 0; i < 4; ++i) {
                emitted_all.insert(emitted_all.end(), r1[static_cast<size_t>(i)].emitted.begin(),
                                   r1[static_cast<size_t>(i)].emitted.end());
                dl1[static_cast<size_t>(i)] = {&sessions[static_cast<size_t>(i)],
                                               &sessions[static_cast<size_t>(i)].last_hidden(),
                                               r1[static_cast<size_t>(i)].emitted.back(),
                                               sessions[static_cast<size_t>(i)].position() - 1};
            }
            auto dr1 = forward_mtp_draft_batch(model, dl1, vf::precision::exact);
            for (int i = 0; i < 4; ++i) emitted_all.push_back(dr1[static_cast<size_t>(i)].draft_token);

            // Step 2: all 2-row verify with mixed kept = {2, 1, 2, 2}.
            const std::vector<int32_t> m0 = {oracles[0][1], oracles[0][2]};
            const std::vector<int32_t> m1 = {oracles[1][2], (oracles[1][3] + 1) % cfg.vocab_size};
            const std::vector<int32_t> m2 = {oracles[2][2], oracles[2][3]};
            const std::vector<int32_t> m3 = {oracles[3][1], oracles[3][2]};
            const std::array<PrefillLane, 4> vl2 = {{
                {&sessions[0], m0}, {&sessions[1], m1}, {&sessions[2], m2}, {&sessions[3], m3},
            }};
            auto r2 = forward_mtp_verify_batch(model, vl2, vf::precision::exact);
            check(r2[0].kept_inputs == 2 && r2[1].kept_inputs == 1 &&
                      r2[2].kept_inputs == 2 && r2[3].kept_inputs == 2,
                  "batch verify step 2 mixed kept");
            for (int i = 0; i < 4; ++i) {
                emitted_all.insert(emitted_all.end(), r2[static_cast<size_t>(i)].emitted.begin(),
                                   r2[static_cast<size_t>(i)].emitted.end());
            }
        };

        std::vector<BailingSession> ref_b;
        std::vector<int32_t> ref_em;
        run_batch_chain("0", "0", ref_b, ref_em);
        for (const auto& [sv, tv] : modes) {
            std::vector<BailingSession> cand_b;
            std::vector<int32_t> cand_em;
            run_batch_chain(sv, tv, cand_b, cand_em);
            const std::string tag = std::string("verify_batch_chain (") + sv + "," + tv + ")";
            check(cand_em == ref_em, tag + ": emitted tokens");
            for (int i = 0; i < 4; ++i) {
                same_session_state(ref_b[static_cast<size_t>(i)], cand_b[static_cast<size_t>(i)],
                                   tag + " lane " + std::to_string(i));
            }
        }
    }

    // 4. forward_mtp_verify_batch late_model rollback (corrupt eh_proj triggers exception in
    //    forward_mtp_cache_prefix_kv_batch before any KDA mutation).
    {
        env_stage.set("1");
        env_tail.set("1");
        std::mt19937 late_rng(1265);
        auto late_model = build_synth_model(cfg, 1264, false, 4);
        late_model.mtp->eh_proj = make_dense_linear(cfg.hidden_size, cfg.hidden_size, late_rng);

        const std::vector<int32_t> p0 = {1, 4, 7, 10, 13};
        const std::vector<int32_t> p1 = {2, 5, 8, 11, 14, 17};
        BailingSession s0(cfg), s1(cfg);
        s0.mtp_enabled = true;
        s1.mtp_enabled = true;
        Array l0 = forward_prefill(model, s0, p0, vf::precision::exact);
        Array l1 = forward_prefill(model, s1, p1, vf::precision::exact);
        int32_t t0 = static_cast<int32_t>(mx::argmax(l0, -1).item<uint32_t>());
        int32_t t1 = static_cast<int32_t>(mx::argmax(l1, -1).item<uint32_t>());

        // Compute true next token for lane 0 so kept == 2 enters forward_mtp_cache_prefix_kv_batch.
        int32_t next0 = 0;
        {
            BailingSession probe = s0;
            std::vector<BailingSession*> one{&probe};
            Array d = forward_decode_batch(model, one, {&t0, 1}, vf::precision::exact);
            next0 = static_cast<int32_t>(mx::argmax(d, -1).item<uint32_t>());
        }
        (void)forward_mtp_draft(model, s0, s0.last_hidden(), t0, s0.position() - 1, vf::precision::exact);
        (void)forward_mtp_draft(model, s1, s1.last_hidden(), t1, s1.position() - 1, vf::precision::exact);

        BailingSession before0 = s0;
        BailingSession before1 = s1;
        const std::vector<uint64_t> stats0(s0.mtp_stats, s0.mtp_stats + 6);
        const std::vector<uint64_t> stats1(s1.mtp_stats, s1.mtp_stats + 6);

        const std::vector<int32_t> v0 = {t0, next0};
        const std::vector<int32_t> v1 = {t1, (t1 + 1) % cfg.vocab_size};
        const std::array<PrefillLane, 2> vl = {{{&s0, v0}, {&s1, v1}}};
        bool threw = false;
        try {
            (void)forward_mtp_verify_batch(late_model, vl, vf::precision::exact);
        } catch (const std::exception&) {
            threw = true;
        }
        check(threw, "verify_batch late NextN failure must throw");
        same_session_state(s0, before0, "verify_batch late rollback lane 0");
        same_session_state(s1, before1, "verify_batch late rollback lane 1");
        check(std::equal(stats0.begin(), stats0.end(), s0.mtp_stats) &&
                  std::equal(stats1.begin(), stats1.end(), s1.mtp_stats),
              "verify_batch late rollback keeps mtp_stats");

        // Continuing on valid model must match clean reference at 0-ULP.
        const std::array<PrefillLane, 2> vl_ref = {{{&before0, v0}, {&before1, v1}}};
        auto res_after = forward_mtp_verify_batch(model, vl, vf::precision::exact);
        auto res_clean = forward_mtp_verify_batch(model, vl_ref, vf::precision::exact);
        check(res_after[0].emitted == res_clean[0].emitted &&
                  res_after[1].emitted == res_clean[1].emitted,
              "verify_batch post-rollback recovery emitted mismatch");
        same_session_state(s0, before0, "verify_batch post-rollback lane 0");
        same_session_state(s1, before1, "verify_batch post-rollback lane 1");
    }

    // 5. Snapshot export/import directly after async tail commit (no manual mx::eval).
    {
        env_stage.set("1");
        env_tail.set("1");
        const auto identity = compute_identity(model, LatentKvMode::bf16);
        std::vector<int32_t> long_prompt(static_cast<size_t>(kSnapshotBlockTokens + 4));
        for (size_t i = 0; i < long_prompt.size(); ++i) {
            long_prompt[i] = static_cast<int32_t>((i * 11 + 5) % cfg.vocab_size);
        }
        BailingSession live(cfg, LatentKvMode::bf16);
        live.mtp_enabled = true;
        Array pf = forward_prefill(model, live, long_prompt, vf::precision::exact);
        int32_t tok = static_cast<int32_t>(mx::argmax(pf, -1).item<uint32_t>());
        std::vector<BailingSession*> one{&live};
        // Async tail commit without manual mx::eval before snapshot export.
        Array dec1 = forward_decode_batch(model, one, {&tok, 1}, vf::precision::exact);
        auto blk0 = export_block(live, identity, kSnapshotBlockTokens);
        auto anc = export_anchor(live, identity);

        BailingSession restored(cfg, LatentKvMode::bf16);
        restored.mtp_enabled = true;
        SnapshotImporter imp(restored, anc, identity, live.position());
        imp.stage_block(0, blk0);
        imp.finish();

        same_session_state(live, restored, "snapshot restore after async decode");
        int32_t next_tok = static_cast<int32_t>(mx::argmax(dec1, -1).item<uint32_t>());
        std::vector<BailingSession*> live_one{&live};
        std::vector<BailingSession*> rest_one{&restored};
        Array dec_live = forward_decode_batch(model, live_one, {&next_tok, 1}, vf::precision::exact);
        Array dec_rest = forward_decode_batch(model, rest_one, {&next_tok, 1}, vf::precision::exact);
        check(bits_equal(dec_live, dec_rest), "post-snapshot decode 0-ULP mismatch");

        // Also test snapshot export directly after async forward_mtp_verify (no manual mx::eval).
        int32_t vtok = static_cast<int32_t>(mx::argmax(dec_live, -1).item<uint32_t>());
        (void)forward_mtp_draft(model, live, live.last_hidden(), vtok, live.position() - 1, vf::precision::exact);
        std::vector<int32_t> vpair = {vtok, (vtok + 1) % cfg.vocab_size};
        (void)forward_mtp_verify(model, live, vpair, vf::precision::exact);
        auto blk0_v = export_block(live, identity, kSnapshotBlockTokens);
        auto anc_v = export_anchor(live, identity);
        BailingSession restored_v(cfg, LatentKvMode::bf16);
        restored_v.mtp_enabled = true;
        SnapshotImporter imp_v(restored_v, anc_v, identity, live.position());
        imp_v.stage_block(0, blk0_v);
        imp_v.finish();
        same_session_state(live, restored_v, "snapshot restore after async verify");
        int32_t follow = (vtok + 3) % cfg.vocab_size;
        std::vector<BailingSession*> lv2{&live};
        std::vector<BailingSession*> rv2{&restored_v};
        check(bits_equal(forward_decode_batch(model, lv2, {&follow, 1}, vf::precision::exact),
                         forward_decode_batch(model, rv2, {&follow, 1}, vf::precision::exact)),
              "post-verify-snapshot decode 0-ULP mismatch");
    }

    (void)mtp_layer;
    std::cout << "PASS test_decode_verify_stage_async_and_tail_commit (0 ULP)\n";
}

}  // namespace

static void test_streamed_embedding_identity_and_bounds() {
    auto cfg = BailingV3Config::mini_air();
    cfg.vocab_size = 3;
    BailingModel model(cfg);
    const size_t width = cfg.hidden_size;
    std::vector<uint16_t> rows(cfg.vocab_size * width, 0x3e00);
    rows[width] = 0x8000;
    rows[width * 2] = 0x0001;
    const int32_t dims[]{cfg.vocab_size, cfg.hidden_size};
    const TensorView embedding{rows.data(), rows.size() * sizeof(uint16_t), dims, 2, 0};
    load_tensor(model, -1, 0, "word_embeddings.weight", embedding, nullptr);
    const auto resident = compute_identity(model, LatentKvMode::bf16).weight_digest;
    const int32_t tokens[]{2, 0, 2, 1};
    auto expected = embed_tokens(model, tokens);
    mx::eval(expected);
    const std::pair<const uint16_t*, size_t> table{rows.data(), width};
    vf::glm_mmap_embed::Source src;
    src.vocab_size = cfg.vocab_size;
    src.hidden_size = cfg.hidden_size;
    src.bits = 0;
    src.stream_tables = &table;
    src.stream_lookup = [](const void* state, const uint32_t* ids, size_t count,
                           uint8_t* out, uint8_t*, uint8_t*) {
        const auto& [rows, width] = *static_cast<const std::pair<const uint16_t*, size_t>*>(state);
        for (size_t i = 0; i < count; ++i) {
            std::memcpy(out + i * width * 2, rows + ids[i] * width, width * 2);
        }
        return true;
    };
    check(!model.install_embedding(src, true), "active stream rejected after loading resident embedding");
    check(model.install_embedding(src, false), "standby is allowed with resident embedding");
    check(!model.install_embedding(src, false), "a second standby source is rejected");
    BailingModel active(cfg);
    check(active.install_embedding(src, true), "active embedding accepted before weights");
    bool duplicate = false;
    try {
        load_tensor(active, -1, 0, "word_embeddings.weight", embedding, nullptr);
    } catch (const std::invalid_argument&) {
        duplicate = true;
    }
    check(duplicate, "resident embedding rejected after installing active stream");
    BailingModel finished(cfg);
    finished.weights_finished = true;
    check(!finished.install_embedding(src, false), "finished weights reject standby installation");
    check(!finished.install_embedding(src, true), "finished weights reject active installation");

    const auto check_bounds = [&] {
        for (int32_t token : {-1, cfg.vocab_size}) {
            bool rejected = false;
            try {
                embed_tokens(model, {&token, 1});
            } catch (const std::out_of_range&) {
                rejected = true;
            }
            check(rejected, "signed token range checked before embedding lookup");
        }
    };
    check_bounds();
    check(model.evict_embedding() == embedding.bytes, "eviction releases only table bytes");
    check(model.evict_embedding() == 0, "eviction is idempotent");
    check(bits_equal(expected, embed_tokens(model, tokens)), "streamed BF16 rows are bit exact");
    check(compute_identity(model, LatentKvMode::bf16).weight_digest == resident,
          "recomputed snapshot digest is identical after eviction");
    check_bounds();
    std::cout << "PASS test_streamed_embedding_identity_and_bounds\n";
}

void test_finish_weights_cache_cleanup_and_0ulp() {
    auto cfg = BailingV3Config::mini_air();
    cfg.vocab_size = 256;
    cfg.hidden_size = 512;
    cfg.num_hidden_layers = 12;
    cfg.layer_group_size = 4;
    cfg.first_k_dense_replace = 2;
    cfg.num_heads = 8;
    cfg.head_dim = 64;
    cfg.dense_inter_size = 512;
    cfg.moe_inter_size = 256;
    cfg.num_experts = 4;
    cfg.top_k = 2;
    cfg.n_group = 1;
    cfg.topk_group = 1;
    cfg.kv_lora_rank = 256;
    cfg.qk_nope_dim = 32;
    cfg.qk_rope_dim = 32;
    cfg.v_head_dim = 32;
    cfg.num_nextn_layers = 1;
    cfg.validate();

    const size_t saved_cache_limit = mx::set_cache_limit(size_t{1} << 30);
    struct CacheLimitGuard {
        size_t limit;
        ~CacheLimitGuard() { mx::set_cache_limit(limit); }
    } guard{saved_cache_limit};

    auto ref = build_synth_model(cfg, 4242, false);
    mx::synchronize();
    mx::clear_cache();
    const size_t ref_before = mx::get_active_memory();
    const auto pack_mla_ref = [](MlaLayerWeights& m, bool keep_kv_view) {
        LinearWeight* q_ptr = m.q_a_proj ? &*m.q_a_proj : (m.q_proj ? &*m.q_proj : nullptr);
        if (!q_ptr) return;
        const int q_dim = q_ptr->out_dim;
        const int kv_dim = m.kv_a_proj_with_mqa.out_dim;
        pack_fp8_parts(m.packed_qkv, std::array{q_ptr, &m.kv_a_proj_with_mqa}, false);
        if (keep_kv_view && m.packed_qkv.out_dim == q_dim + kv_dim && q_dim % kFp8BlockSize == 0) {
            m.kv_a_proj_with_mqa = fp8_part_view(m.packed_qkv, q_dim, q_dim + kv_dim);
            mx::eval(m.kv_a_proj_with_mqa.weight, m.kv_a_proj_with_mqa.scales);
        }
    };
    for (auto& layer : ref.layers) {
        if (layer.kda) {
            auto& w = *layer.kda;
            pack_fp8_parts(w.qkvfg_proj, std::array{&w.q_proj, &w.k_proj, &w.v_proj, &w.f_proj, &w.g_proj});
        }
        if (layer.mla) pack_mla_ref(*layer.mla, false);
        if (layer.dense_mlp) {
            auto& w = *layer.dense_mlp;
            pack_fp8_parts(layer.packed_dense_gate_up, std::array{&w.gate_proj, &w.up_proj});
        }
        if (layer.moe) {
            auto& w = *layer.moe;
            pack_fp8_parts(w.shared_gate_up, std::array{&w.shared_gate, &w.shared_up});
        }
    }
    if (ref.mtp) {
        pack_mla_ref(ref.mtp->mla, true);
        pack_fp8_parts(ref.mtp->moe.shared_gate_up,
                       std::array{&ref.mtp->moe.shared_gate, &ref.mtp->moe.shared_up});
    }
    mx::synchronize();
    const size_t ref_cache = mx::get_cache_memory();
    const size_t ref_total = mx::get_active_memory() + ref_cache;
    const size_t ref_overhead = ref_total > ref_before ? ref_total - ref_before : 0;

    auto model = build_synth_model(cfg, 4242, false);
    mx::synchronize();
    mx::clear_cache();
    const size_t opt_before = mx::get_active_memory();
    finish_weights(model, cfg.moe_inter_size);
    const size_t opt_cache = mx::get_cache_memory();
    const size_t opt_total = mx::get_active_memory() + opt_cache;
    const size_t opt_overhead = opt_total > opt_before ? opt_total - opt_before : 0;

    std::cout << "  finish_weights cache: baseline_cache=" << (double(ref_cache) / (1024.0 * 1024.0))
              << " MiB, baseline_overhead=" << (double(ref_overhead) / (1024.0 * 1024.0))
              << " MiB, opt_cache=" << opt_cache
              << " B, opt_overhead=" << (double(opt_overhead) / (1024.0 * 1024.0)) << " MiB\n";

    check(opt_cache == 0, "finish_weights must leave MLX cache memory at 0");
    check(ref_cache >= (10u << 20), "baseline packing must accumulate at least 10 MiB in MLX cache");
    check(opt_overhead * 2 < ref_overhead, "finish_weights memory overhead must be well below un-cleared baseline");

    const auto check_linear_exact = [](const LinearWeight& a, const LinearWeight& b, const std::string& name) {
        check(a.format == b.format && a.out_dim == b.out_dim && a.in_dim == b.in_dim,
              name + " metadata mismatch");
        check(bits_equal(a.weight, b.weight), name + " weight must match at 0 ULP");
        if (a.format == WeightFormat::fp8_block_128) {
            check(bits_equal(a.scales, b.scales), name + " scales must match at 0 ULP");
        }
    };
    for (size_t i = 0; i < model.layers.size(); ++i) {
        const auto tag = "layer " + std::to_string(i);
        if (model.layers[i].kda) {
            check_linear_exact(model.layers[i].kda->qkvfg_proj, ref.layers[i].kda->qkvfg_proj, tag + " qkvfg");
        }
        if (model.layers[i].mla) {
            check_linear_exact(model.layers[i].mla->packed_qkv, ref.layers[i].mla->packed_qkv, tag + " packed_qkv");
        }
        if (model.layers[i].dense_mlp) {
            check_linear_exact(model.layers[i].packed_dense_gate_up, ref.layers[i].packed_dense_gate_up,
                               tag + " dense_gate_up");
        }
        if (model.layers[i].moe) {
            check_linear_exact(model.layers[i].moe->shared_gate_up, ref.layers[i].moe->shared_gate_up,
                               tag + " shared_gate_up");
        }
    }
    check(model.mtp && ref.mtp, "MTP layer must exist");
    check_linear_exact(model.mtp->mla.packed_qkv, ref.mtp->mla.packed_qkv, "mtp packed_qkv");
    check_linear_exact(model.mtp->moe.shared_gate_up, ref.mtp->moe.shared_gate_up, "mtp shared_gate_up");
    std::cout << "PASS test_finish_weights_cache_cleanup_and_0ulp\n";
}

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "narrow-decode" || mode == "narrow-draft") {
        test_narrowing_batch_builds_no_pipeline(mode == "narrow-draft");
        return 0;
    }
    test_production_configs();
    test_fp8_tail_blocks_and_expert_banks();
    test_asymmetric_clip_swiglu();
    test_alf_lb_unbiased_router();
    test_alf_lb_fused_parity();
    test_mtp_logit_readout();
    test_q3_draft_head();
    test_packed_lm_head();
    test_streamed_packed_lm_head();
    test_streamed_embedding_identity_and_bounds();
    test_kda_c16_wy_and_rs_replay();
    test_mla_yarn_and_absorbed_prefill();
    test_mla_multipage_streaming_online_softmax();
    test_paged_latent_kv_pools();
    test_paged_latent_kv_single_pass_page_init();
    test_mtp_shifted_embeddings_and_verify_rollback();
    test_mtp_verify_wide_rows_match_sequential_decode();
    test_packed_kda_prefill_and_decode();
    test_full_graph_w1_vs_w4_parity("air-fp8", BailingV3Config::mini_air(), 801, false);
    test_full_graph_w1_vs_w4_parity("flash-qlora-affine4", BailingV3Config::mini_flash(), 802, true);
    test_mla_bf16_nax_prefill_and_cohort_parity();
    test_mla_prefill_precision_plan();
    test_final_mla_query_pruning();
    test_mtp_draft_and_verify_batch_parity();
    test_decode_verify_stage_async_and_tail_commit();
    test_multimodal_3d_mrope_and_rope_pos_decoupling();
    test_want_readout_parity();
    test_kda_percore_prefill_parity();
    test_moe_weighted_sum_fused_parity();
    test_kda_fused_prework_recurrence_parity();
    test_bailing_fused_ops_parity();
    test_fp8_shared_swiglu();
    test_yarn_rope_strided_zero_copy_parity();
    test_moe_weighted_sum_vec4_guards();
    test_mtp_dual_rmsnorm_concat_and_kv_prep();
    test_mtp_dual_norm_ragged_f32();
    test_kda_head128_cohort_and_epilogue_production_entrypoints();
    test_mla_decode_batch_and_mtp_prefix_kv_batch_0ulp();
    test_moe_fast_epilogue_and_no_raw_p_0ulp();
    test_verify_cohort_hoist_0ulp_and_counts();
    test_cohort_prefill_mtp_batch_and_ragged_kda_checks();
    test_moe_wsum_add_residual_rms_norm_0ulp();
    test_affine_sorted_moe();
    test_affine_mixed_moe();
    test_affine_decode_moe();
    test_affine_decode_moe_qualification();
    test_affine_decode_measured_banks();
    test_affine_seg_moe_qualification();
    test_affine_seg_moe();
    test_grouped_affine_seg_moe();
    test_finish_weights_cache_cleanup_and_0ulp();
    std::cout << "ALL native_bailing TESTS PASSED\n";
    return 0;
}
