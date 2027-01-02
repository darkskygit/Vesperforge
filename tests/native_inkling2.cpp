// Inkling-2 native kernel and synthetic end-to-end 0-ULP parity suite.
//
// Standalone build and run command (macOS Apple silicon, MLX_ROOT set):
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native -I tests -isystem "$MLX_ROOT/include" \
//     -isystem "$MLX_ROOT/include/metal_cpp" \
//     native/inkling2.cpp tests/native_inkling2.cpp \
//     -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o /tmp/native_inkling2
//   /tmp/native_inkling2 [narrow-decode | narrow-draft]

#include "inkling2.hpp"
#include "inkling2_dflash2.hpp"
#include "history_copy.hpp"
#include "history_copy_fixture.hpp"
#include "inkling2_snapshot.hpp"
#include "metal_pipeline_counter.hpp"

#include <mlx/config.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {

using namespace vf;
using namespace vf::inkling2;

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

uint32_t max_bf16_ulp(const Array& a, const Array& b) {
    Array ac = mx::contiguous(mx::astype(a, mx::bfloat16));
    Array bc = mx::contiguous(mx::astype(b, mx::bfloat16));
    mx::eval({ac, bc});
    check(ac.shape() == bc.shape(), "max_bf16_ulp shape mismatch");
    const uint16_t* pa = reinterpret_cast<const uint16_t*>(ac.data<uint16_t>());
    const uint16_t* pb = reinterpret_cast<const uint16_t*>(bc.data<uint16_t>());
    auto ordered = [](uint16_t bits) -> int32_t {
        return (bits & 0x8000u) ? -static_cast<int32_t>(bits & 0x7FFFu)
                                : static_cast<int32_t>(bits);
    };
    uint32_t worst = 0;
    for (size_t i = 0; i < ac.size(); ++i) {
        const uint32_t d = static_cast<uint32_t>(std::abs(ordered(pa[i]) - ordered(pb[i])));
        worst = std::max(worst, d);
    }
    return worst;
}

// Build a synthetic NVFP4 ExpertBank using MLX mx::quantize(..., "nvfp4") + explicit amax.
ExpertBank make_nvfp4_bank(int e, int out_dim, int in_dim, std::mt19937& rng,
                           bool power_of_two_alpha = true, float scale = 0.2f) {
    std::vector<Array> w_list;
    std::vector<Array> s_list;
    std::vector<float> amax_vec(static_cast<size_t>(e));
    std::uniform_real_distribution<float> amax_dist(100.0f, 900.0f);
    for (int i = 0; i < e; ++i) {
        Array wf = rand_bf16({out_dim, in_dim}, rng, scale);
        auto q = mx::quantize(wf, 16, 4, "nvfp4");
        w_list.push_back(mx::view(mx::contiguous(q[0]), mx::uint8));
        s_list.push_back(mx::view(mx::contiguous(q[1]), mx::uint8));
        // 2688.0 * 0.25 = 672.0 (power-of-two alpha = 0.25f) or 2688.0 * 0.5 = 1344.0.
        amax_vec[static_cast<size_t>(i)] = power_of_two_alpha
            ? (2688.0f * ((i % 2 == 0) ? 0.25f : 0.5f))
            : amax_dist(rng);
    }
    Array w_u8 = mx::stack(w_list, 0);
    Array s_u8 = mx::stack(s_list, 0);
    Array amax(amax_vec.data(), {e}, mx::float32);
    mx::eval({w_u8, s_u8, amax});
    return ExpertBank::make_nvfp4(w_u8, s_u8, amax, 2688.0f);
}

ExpertBank make_mxfp8_bank(int e, int out_dim, int in_dim, std::mt19937& rng, float scale = 0.2f) {
    std::vector<Array> w_list;
    std::vector<Array> s_list;
    for (int i = 0; i < e; ++i) {
        Array wf = rand_bf16({out_dim, in_dim}, rng, scale);
        auto q = mx::quantize(wf, 32, 8, "mxfp8");
        w_list.push_back(mx::view(mx::contiguous(q[0]), mx::uint8));
        s_list.push_back(mx::view(mx::contiguous(q[1]), mx::uint8));
    }
    Array w_u8 = mx::stack(w_list, 0);
    Array s_u8 = mx::stack(s_list, 0);
    mx::eval({w_u8, s_u8});
    return ExpertBank::make_mxfp8(w_u8, s_u8);
}

Inkling2Model build_synthetic_model(const Inkling2Config& cfg, uint32_t seed) {
    std::mt19937 rng(seed);
    Inkling2Model m(cfg);
    const int d = cfg.hidden_size;

    m.embed = rand_bf16({cfg.vocab_size, d}, rng, 0.25f);
    m.embed_norm = rand_bf16({d}, rng, 0.5f) + Array(1.0f, mx::bfloat16);
    m.norm = rand_bf16({d}, rng, 0.5f) + Array(1.0f, mx::bfloat16);
    m.unembed = rand_bf16({cfg.unpadded_vocab_size, d}, rng, 0.15f);

    for (int l = 1; l < cfg.num_hidden_layers; ++l) {
        const mx::Shape sh = cfg.is_global_physical_layer(l) ? mx::Shape{3, d} : mx::Shape{d};
        m.attn_res_attn_queries[static_cast<size_t>(l - 1)] = rand_f32(sh, rng, 0.2f);
    }
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        m.attn_res_mlp_queries[static_cast<size_t>(l)] = rand_f32({d}, rng, 0.2f);
    }
    m.attn_res_output_query = rand_f32({d}, rng, 0.2f);
    m.middle_cycle_cross_pass_queries = rand_f32({2 * cfg.core_len(), d}, rng, 0.2f);
    m.middle_cycle_cross_pass_kv_queries = rand_f32({2 * cfg.core_len(), d}, rng, 0.2f);

    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        auto& lw = m.layers[static_cast<size_t>(l)];
        const bool is_global = cfg.is_global_physical_layer(l);
        if (is_global) {
            lw.q_input_norm = rand_bf16({d}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
            lw.k_input_norm = rand_bf16({d}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
            lw.v_input_norm = rand_bf16({d}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
        } else {
            lw.attn_norm = rand_bf16({d}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
        }
        lw.mlp_norm = rand_bf16({d}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
        lw.attn_sconv.weight = rand_bf16({d, 1, cfg.sconv_kernel_size}, rng, 0.2f);
        lw.mlp_sconv.weight = rand_bf16({d, 1, cfg.sconv_kernel_size}, rng, 0.2f);

        lw.attn.wq_du = rand_bf16({cfg.q_dim(), d}, rng, 0.15f);
        lw.attn.wk_dv = rand_bf16({cfg.kv_dim(), d}, rng, 0.15f);
        lw.attn.wv_dv = rand_bf16({cfg.kv_dim(), d}, rng, 0.15f);
        lw.attn.wr_du = rand_bf16({cfg.rel_proj_in_dim(), d}, rng, 0.15f);
        lw.attn.gate_attn = rand_bf16({cfg.q_dim(), d}, rng, 0.15f);
        lw.attn.attn_sink_proj = rand_bf16({cfg.num_attention_heads, d}, rng, 0.2f);
        lw.attn.wo_ud = rand_bf16({d, cfg.q_dim()}, rng, 0.15f);
        lw.attn.q_l2_clip_scale = rand_bf16({cfg.num_attention_heads, cfg.head_dim}, rng, 0.3f) +
                                  Array(1.0f, mx::bfloat16);
        lw.attn.rel_l2_clip_scale = rand_bf16({cfg.num_attention_heads, cfg.d_rel}, rng, 0.3f) +
                                    Array(1.0f, mx::bfloat16);
        lw.attn.rel_logits_proj = rand_bf16({cfg.d_rel, cfg.rel_extent}, rng, 0.15f);

        if (is_global) {
            lw.attn.k_sconv_dynamic->static_w = rand_bf16({cfg.sconv_kernel_size, cfg.kv_dim()}, rng, 0.2f);
            lw.attn.k_sconv_dynamic->weight_proj = rand_bf16(
                {cfg.num_key_value_heads * cfg.sconv_kernel_size, d}, rng, 0.15f);
            lw.attn.v_sconv_dynamic->static_w = rand_bf16({cfg.sconv_kernel_size, cfg.kv_dim()}, rng, 0.2f);
            lw.attn.v_sconv_dynamic->weight_proj = rand_bf16(
                {cfg.num_key_value_heads * cfg.sconv_kernel_size, d}, rng, 0.15f);
        } else {
            lw.attn.k_sconv_static->weight = rand_bf16({cfg.kv_dim(), 1, cfg.sconv_kernel_size}, rng, 0.2f);
            lw.attn.v_sconv_static->weight = rand_bf16({cfg.kv_dim(), 1, cfg.sconv_kernel_size}, rng, 0.2f);
        }

        if (lw.controllers) {
            auto fill_mc = [&](MessageControllerWeights& mc) {
                mc.down_weight = rand_bf16({cfg.gate_rank, 2 * d}, rng, 0.15f);
                mc.gain_weight = rand_bf16({d, cfg.gate_rank}, rng, 0.15f);
                mc.forget_weight = rand_bf16({d, cfg.gate_rank}, rng, 0.15f);
            };
            fill_mc(lw.controllers->attn);
            fill_mc(lw.controllers->k);
            fill_mc(lw.controllers->v);
            fill_mc(lw.controllers->mlp);
        }

        lw.moe.gate_weight = rand_bf16({cfg.n_routed_experts, d}, rng, 0.2f);
        lw.moe.gate_bias = rand_f32({cfg.n_routed_experts}, rng, 0.1f);
        if (cfg.is_nvfp4_layer(l)) {
            lw.moe.w13 = make_nvfp4_bank(cfg.n_routed_experts, 2 * cfg.intermediate_size, d, rng);
            lw.moe.w2 = make_nvfp4_bank(cfg.n_routed_experts, d, cfg.intermediate_size, rng);
        } else {
            lw.moe.w13 = make_mxfp8_bank(cfg.n_routed_experts, 2 * cfg.intermediate_size, d, rng);
            lw.moe.w2 = make_mxfp8_bank(cfg.n_routed_experts, d, cfg.intermediate_size, rng);
        }
    }

    if (m.mtp) {
        auto& mtp = *m.mtp;
        mtp.fuse_weight = rand_bf16({4, 4}, rng, 0.3f);
        mtp.mask_embed = rand_bf16({d}, rng, 0.2f);
        mtp.norm = rand_bf16({d}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
        for (int i = 0; i < cfg.mtp_num_layers; ++i) {
            auto& ml = mtp.layers[static_cast<size_t>(i)];
            ml.dflare_norm = rand_bf16({d}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
            ml.input_layernorm = rand_bf16({d}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
            ml.post_attention_layernorm = rand_bf16({d}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
            ml.q_proj = rand_bf16({cfg.q_dim(), d}, rng, 0.15f);
            ml.k_proj = rand_bf16({cfg.kv_dim(), d}, rng, 0.15f);
            ml.v_proj = rand_bf16({cfg.kv_dim(), d}, rng, 0.15f);
            ml.k_proj_ctx = rand_bf16({cfg.kv_dim(), d}, rng, 0.15f);
            ml.v_proj_ctx = rand_bf16({cfg.kv_dim(), d}, rng, 0.15f);
            ml.o_proj = rand_bf16({d, cfg.q_dim()}, rng, 0.15f);
            ml.q_norm = rand_bf16({cfg.head_dim}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
            ml.k_norm = rand_bf16({cfg.head_dim}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
            ml.k_norm_ctx = rand_bf16({cfg.head_dim}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
            ml.gate_proj = rand_bf16({cfg.mtp_intermediate_size, d}, rng, 0.15f);
            ml.up_proj = rand_bf16({cfg.mtp_intermediate_size, d}, rng, 0.15f);
            ml.down_proj = rand_bf16({d, cfg.mtp_intermediate_size}, rng, 0.15f);
        }
        mtp.markov_dflare_norm = rand_bf16({d}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
        mtp.markov_w1 = rand_bf16({cfg.vocab_size, cfg.mtp_markov_rank}, rng, 0.2f);
        mtp.markov_rnn_proj_weight = rand_bf16(
            {3 * cfg.mtp_markov_rank, 2 * cfg.mtp_markov_rank + 2 * d}, rng, 0.1f);
        mtp.markov_rnn_proj_bias = rand_bf16({3 * cfg.mtp_markov_rank}, rng, 0.1f);
        mtp.markov_hidden_out_weight = rand_bf16({d, cfg.mtp_markov_rank}, rng, 0.15f);
        mtp.markov_hidden_out_bias = rand_bf16({d}, rng, 0.1f);
    }

    m.prepare_derived_weights();
    m.validate();
    return m;
}

// 1. NVFP4 gather_qmm(nullopt) * alpha vs gather_qmm(alpha) & MXFP8 vs dequantize.
void test_nvfp4_mxfp8_gather_qmm_parity() {
    std::mt19937 rng(101);
    const int e = 8;
    const int out_dim = 64;
    const int in_dim = 128;
    const int t = 4;
    const int k = 2;

    Array x = rand_bf16({t, 1, 1, in_dim}, rng, 0.5f);
    const uint32_t ids_buf[] = {0, 3, 1, 4, 2, 5, 6, 7};
    Array ids(ids_buf, {t, k}, mx::uint32);

    // 1a. Power-of-two alpha: strict 0-ULP vs gather_qmm(..., global_scale=amax) & dequantize.
    // Note: MLX NVFP4 global_scale is the tensor amplitude (alpha * 2688.0 = amax).
    {
        ExpertBank bank = make_nvfp4_bank(e, out_dim, in_dim, rng, true);
        Array fast_raw = inkling2_gather_qmm_bank(x, bank, ids, false);
        Array alpha_sel = mx::reshape(mx::take(bank.alpha, ids, 0), {t, k, 1, 1});
        Array fast_scaled = mx::astype(mx::astype(fast_raw, mx::float32) * alpha_sel, mx::bfloat16);

        Array amax_gs = bank.alpha * Array(2688.0f, mx::float32);
        Array ref = mx::gather_qmm(x, bank.weight_u32, bank.scales_u8, std::nullopt,
                                   std::nullopt, ids, true, 16, 4, "nvfp4", amax_gs, false);
        Array w0 = mx::squeeze(mx::slice(bank.weight_u32, {0, 0, 0}, {1, out_dim, in_dim / 8}), 0);
        Array s0 = mx::squeeze(mx::slice(bank.scales_u8, {0, 0, 0}, {1, out_dim, in_dim / 16}), 0);
        Array a0 = mx::slice(bank.alpha, {0}, {1});
        Array gs0 = mx::slice(amax_gs, {0}, {1});
        Array deq_s = mx::dequantize(w0, s0, std::nullopt, 16, 4, "nvfp4", gs0, mx::bfloat16);
        Array deq_u = mx::dequantize(w0, s0, std::nullopt, 16, 4, "nvfp4", std::nullopt, mx::bfloat16);
        Array deq_u_scaled = mx::astype(mx::astype(deq_u, mx::float32) * a0, mx::bfloat16);
        check(bits_equal(deq_s, deq_u_scaled),
              "NVFP4 power-of-two alpha dequantize must match at 0 ULP");
        check(bits_equal(fast_scaled, ref),
              "NVFP4 power-of-two alpha epilogue must match gather_qmm(global_scale=amax) at 0 ULP");
    }

    // 1b. General (non-power-of-two) alpha: <= 1 BF16 ULP.
    {
        ExpertBank bank = make_nvfp4_bank(e, out_dim, in_dim, rng, false);
        Array fast_raw = inkling2_gather_qmm_bank(x, bank, ids, false);
        Array alpha_sel = mx::reshape(mx::take(bank.alpha, ids, 0), {t, k, 1, 1});
        Array fast_scaled = mx::astype(mx::astype(fast_raw, mx::float32) * alpha_sel, mx::bfloat16);

        Array amax_gs = bank.alpha * Array(2688.0f, mx::float32);
        Array ref = mx::gather_qmm(x, bank.weight_u32, bank.scales_u8, std::nullopt,
                                   std::nullopt, ids, true, 16, 4, "nvfp4", amax_gs, false);
        const uint32_t ulp = max_bf16_ulp(fast_scaled, ref);
        check(ulp <= 1, "NVFP4 general alpha ULP exceeded 1: " + std::to_string(ulp));
    }

    // 1c. MXFP8 gather_qmm vs dequantize matmul reference.
    {
        ExpertBank bank = make_mxfp8_bank(e, out_dim, in_dim, rng);
        Array out = mx::squeeze(inkling2_gather_qmm_bank(x, bank, ids, false), 2);
        Array deq = mx::dequantize(bank.weight_u32, bank.scales_u8, std::nullopt,
                                   32, 8, "mxfp8", std::nullopt, mx::bfloat16);
        Array w_sel = mx::take(deq, ids, 0);  // [T, K, out, in]
        Array ref = mx::squeeze(
            mx::matmul(mx::broadcast_to(x, {t, k, 1, in_dim}),
                       mx::transpose(w_sel, {0, 1, 3, 2})),
            2);
        const uint32_t ulp = max_bf16_ulp(out, ref);
        check(ulp <= 1, "MXFP8 gather_qmm ULP vs dequantize exceeded 1: " + std::to_string(ulp));
    }

    // 1d. BF16-only activation guard must reject float16.
    {
        ExpertBank bank = make_nvfp4_bank(e, out_dim, in_dim, rng, true);
        Array x_fp16 = mx::astype(x, mx::float16);
        bool threw = false;
        try {
            (void)inkling2_gather_qmm_bank(x_fp16, bank, ids, false);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "NVFP4 gather_qmm must reject float16 activations");
    }

    std::cout << "PASS: nvfp4_mxfp8_gather_qmm_parity\n";
}

// 2. Interleaved w13 + uncapped-g Softcapped SwiGLU fused Metal kernel vs FP32 reference.
void test_interleaved_swiglu_parity() {
    std::mt19937 rng(202);
    const int t = 5;
    const int k = 4;
    const int inter = 64;
    const int e = 16;

    // Large range [-12, 12] specifically stresses gate_softcap=4.0 and uncapped sigmoid(g).
    Array gate_up = rand_bf16({t, k, 2 * inter}, rng, 12.0f);
    std::vector<uint32_t> ids_vec(static_cast<size_t>(t * k));
    for (size_t i = 0; i < ids_vec.size(); ++i) {
        ids_vec[i] = static_cast<uint32_t>(i % e);
    }
    Array ids(ids_vec.data(), {t, k}, mx::uint32);
    Array alpha = rand_f32({e}, rng, 0.5f) + Array(1.0f, mx::float32);

    for (bool has_alpha : {true, false}) {
        Array fused = inkling2_interleaved_swiglu_metal(
            gate_up, ids, alpha, has_alpha, 4.0f, 25.0f);

        Array gu_f = mx::reshape(mx::astype(gate_up, mx::float32), {t, k, inter, 2});
        Array g = mx::squeeze(mx::slice(gu_f, {0, 0, 0, 0}, {t, k, inter, 1}), -1);
        Array u = mx::squeeze(mx::slice(gu_f, {0, 0, 0, 1}, {t, k, inter, 2}), -1);
        if (has_alpha) {
            Array a_sel = mx::expand_dims(mx::take(alpha, ids, 0), -1);
            g = g * a_sel;
            u = u * a_sel;
        }
        Array g_cap = Array(4.0f, mx::float32) * mx::tanh(mx::clip(g / Array(4.0f), Array(-20.0f), Array(20.0f)));
        Array u_cap = Array(25.0f, mx::float32) * mx::tanh(mx::clip(u / Array(25.0f), Array(-20.0f), Array(20.0f)));
        Array ref = mx::astype(g_cap * mx::sigmoid(g) * u_cap, mx::bfloat16);
        check(bits_equal(fused, ref), "interleaved Softcapped SwiGLU must match FP32 ref at 0 ULP");
    }

    std::cout << "PASS: interleaved_swiglu_parity\n";
}

// 3. Static (lag=3-tap, /sqrt(5)) & Dynamic (lag=tap, /3) SConv chunk vs token-by-token 0-ULP.
void test_sconv_static_and_dynamic_parity() {
    std::mt19937 rng(303);
    const int t = 12;
    const int c = 64;
    const int num_kv = 2;
    const int hd = 32;
    const int d = 128;

    // 3a. Static SConv chunk vs step-by-step + explicit tap-order check.
    {
        StaticSconvWeights sw;
        sw.weight = rand_bf16({c, 1, 4}, rng, 0.3f);
        Array x = rand_bf16({t, c}, rng, 0.5f);
        Array st0 = rand_bf16({3, c}, rng, 0.5f);

        auto [y_chunk, st_chunk] = static_sconv_forward(x, st0, sw);

        Array st_step = st0;
        std::vector<Array> y_steps;
        for (int i = 0; i < t; ++i) {
            auto [yi, nst] = static_sconv_forward(mx::slice(x, {i, 0}, {i + 1, c}), st_step, sw);
            y_steps.push_back(yi);
            st_step = nst;
        }
        Array y_cat = mx::concatenate(y_steps, 0);
        check(bits_equal(y_chunk, y_cat), "static SConv chunk vs step-by-step output 0 ULP");
        check(bits_equal(st_chunk, st_step), "static SConv chunk vs step-by-step state 0 ULP");

        // Verify tap=3 multiplies current token (lag=0) and divisor is sqrt(5).
        Array full = mx::astype(mx::concatenate({st0, x}, 0), mx::float32);
        Array wf = mx::astype(mx::reshape(sw.weight, {c, 4}), mx::float32);
        Array acc = mx::zeros({t, c}, mx::float32);
        for (int tap = 0; tap < 4; ++tap) {
            const int lag = 3 - tap;
            Array slice_lag = mx::slice(full, {3 - lag, 0}, {3 - lag + t, c});
            Array w_tap = mx::reshape(mx::slice(wf, {0, tap}, {c, tap + 1}), {1, c});
            acc = acc + slice_lag * w_tap;
        }
        Array ref = mx::astype((mx::astype(x, mx::float32) + acc) / Array(std::sqrt(5.0f), mx::float32),
                               mx::bfloat16);
        check(bits_equal(y_chunk, ref), "static SConv lag=3-tap / sqrt(5) exact ref 0 ULP");
    }

    // 3b. Dynamic SConv chunk vs step-by-step + explicit lag=tap / 3.0 check.
    {
        DynamicSconvWeights dw;
        dw.static_w = rand_bf16({4, c}, rng, 0.3f);
        dw.weight_proj = rand_bf16({num_kv * 4, d}, rng, 0.2f);
        Array x = rand_bf16({t, c}, rng, 0.5f);
        Array h_in = rand_bf16({t, d}, rng, 0.5f);
        Array st0 = rand_bf16({3, c}, rng, 0.5f);

        auto [y_chunk, st_chunk] = dynamic_sconv_forward(x, h_in, st0, dw, num_kv, hd, true);

        Array st_step = st0;
        std::vector<Array> y_steps;
        for (int i = 0; i < t; ++i) {
            auto [yi, nst] = dynamic_sconv_forward(
                mx::slice(x, {i, 0}, {i + 1, c}),
                mx::slice(h_in, {i, 0}, {i + 1, d}),
                st_step, dw, num_kv, hd, true);
            y_steps.push_back(yi);
            st_step = nst;
        }
        Array y_cat = mx::concatenate(y_steps, 0);
        check(bits_equal(y_chunk, y_cat), "dynamic SConv chunk vs step-by-step output 0 ULP");
        check(bits_equal(st_chunk, st_step), "dynamic SConv chunk vs step-by-step state 0 ULP");

        // Verify tap=0 multiplies current token (lag=0) and divisor is 3.0.
        Array full = mx::astype(mx::concatenate({st0, x}, 0), mx::float32);
        Array dyn = mx::reshape(
            mx::astype(linear_project(h_in, dw.weight_proj, true, mx::bfloat16), mx::float32),
            {t, num_kv, 1, 4});
        Array dyn_b = mx::reshape(mx::broadcast_to(dyn, {t, num_kv, hd, 4}), {t, c, 4});
        Array sw_f = mx::astype(dw.static_w, mx::float32);
        Array acc = mx::zeros({t, c}, mx::float32);
        for (int tap = 0; tap < 4; ++tap) {
            Array slice_lag = mx::slice(full, {3 - tap, 0}, {3 - tap + t, c});
            Array w_stat = mx::slice(sw_f, {tap, 0}, {tap + 1, c});
            Array w_dyn = mx::squeeze(mx::slice(dyn_b, {0, 0, tap}, {t, c, tap + 1}), -1);
            acc = acc + (w_stat + w_dyn) * slice_lag;
        }
        Array ref = mx::astype((mx::astype(x, mx::float32) + acc) * Array(1.0f / 3.0f, mx::float32),
                               mx::bfloat16);
        check(bits_equal(y_chunk, ref), "dynamic SConv lag=tap / 3.0 exact ref 0 ULP");
    }

    std::cout << "PASS: sconv_static_and_dynamic_parity\n";
}

// 4. BlockAttnRes + MessageController + full looped trunk Prefill vs Decode 0-ULP
//    plus 48-visit Inkling-2-Mini topology invariant checks.
void test_looped_trunk_prefill_vs_decode() {
    // 4a. Verify 48-visit production topology mapping.
    {
        const Inkling2Config prod = Inkling2Config::inkling2_mini();
        prod.validate();
        check(prod.num_visits() == 48, "Inkling-2-Mini must have 48 logical visits");
        check(prod.swa_ring_capacity() == 1040, "SWA ring capacity must be 1040 (1024 + 16)");
        std::vector<int> global_slots;
        for (int cid = 0; cid < prod.num_visits(); ++cid) {
            if (prod.is_global_cache_slot(cid)) {
                global_slots.push_back(cid);
            }
        }
        const std::vector<int> expected = {5, 11, 17, 23, 29, 35, 41, 47};
        check(global_slots == expected, "global cache_id slots must match {5,11,17,23,29,35,41,47}");
        check(prod.mtp_target_layer_ids == std::array<int, 4>{5, 23, 41, 48},
              "MTP target_layer_ids must be {5, 23, 41, 48}");
    }

    // 4b. Prefill vs step-by-step Decode 0-ULP on full looped synthetic model.
    const Inkling2Config cfg = Inkling2Config::mini_synthetic();
    Inkling2Model model = build_synthetic_model(cfg, 404);
    const std::vector<int32_t> prompt = {3, 17, 42, 9, 88, 12, 55, 7, 101, 24};

    Inkling2Session sess_prefill(cfg);
    Array logits_prefill = forward_prefill(model, sess_prefill, prompt, vf::precision::exact, true);

    Inkling2Session sess_decode(cfg);
    std::vector<Array> decode_rows;
    for (size_t i = 0; i < prompt.size(); ++i) {
        std::vector<Inkling2Session*> svec = {&sess_decode};
        decode_rows.push_back(forward_decode_batch(
            model, svec, std::span<const int32_t>(&prompt[i], 1), vf::precision::exact));
    }
    Array logits_decode = mx::concatenate(decode_rows, 0);

    check(bits_equal(logits_prefill, logits_decode),
          "Looped trunk Prefill vs token-by-token Decode must match at 0 ULP");
    check(sess_prefill.position() == static_cast<int>(prompt.size()) &&
          sess_decode.position() == static_cast<int>(prompt.size()),
          "Session positions must match after prefill and decode");

    // Verify next decode token after prefill matches next decode token after step-by-step.
    const int32_t next_tok = 63;
    std::vector<Inkling2Session*> sp = {&sess_prefill};
    std::vector<Inkling2Session*> sd = {&sess_decode};
    Array lp_next = forward_decode_batch(model, sp, std::span<const int32_t>(&next_tok, 1));
    Array ld_next = forward_decode_batch(model, sd, std::span<const int32_t>(&next_tok, 1));
    check(bits_equal(lp_next, ld_next),
          "Post-prefill vs post-decode next-token logits must match at 0 ULP");

    std::cout << "PASS: looped_trunk_prefill_vs_decode\n";
}

// 5. No-RoPE rel_logits + per-token sink + SWA-1024 boundary + Global remote/near d=1023/1024.
void test_attention_rel_bias_sink_and_boundaries() {
    std::mt19937 rng(505);
    const int num_q = 6;
    const int num_kv = 2;
    const int hd = 32;
    const int d_rel = 8;
    const int rel_extent = 1024;
    const int window = 1024;
    const int seq = 1030;

    Array q = rand_bf16({seq, num_q, hd}, rng, 0.3f);
    Array k = rand_bf16({seq, num_kv, hd}, rng, 0.3f);
    Array v = rand_bf16({seq, num_kv, hd}, rng, 0.3f);
    Array r = rand_bf16({seq, num_q, d_rel}, rng, 0.3f);
    Array sink = rand_bf16({seq, num_q}, rng, 0.4f);
    Array rel_proj_t = rand_bf16({rel_extent, d_rel}, rng, 0.2f);

    // 5a. SWA-1024 ring attention across pos = 1025 (distance 1024 excluded, 0..1023 included).
    {
        SwaRingKvCache ring(num_kv, hd, window, 16);
        ring.append(k, v);
        // Query last 6 positions (1024..1029) in one prefill call vs 6 single-token decode calls.
        const int q_start = 1024;
        const int q_len = 6;
        Array q_sub = mx::slice(q, {q_start, 0, 0}, {q_start + q_len, num_q, hd});
        Array r_sub = mx::slice(r, {q_start, 0, 0}, {q_start + q_len, num_q, d_rel});
        Array s_sub = mx::slice(sink, {q_start, 0}, {q_start + q_len, num_q});

        Array out_chunk = inkling2_swa_attention_metal(
            q_sub, r_sub, s_sub, rel_proj_t, ring, q_start, window, rel_extent, hd, d_rel);

        std::vector<Array> out_steps;
        for (int i = 0; i < q_len; ++i) {
            out_steps.push_back(inkling2_swa_attention_metal(
                mx::slice(q_sub, {i, 0, 0}, {i + 1, num_q, hd}),
                mx::slice(r_sub, {i, 0, 0}, {i + 1, num_q, d_rel}),
                mx::slice(s_sub, {i, 0}, {i + 1, num_q}),
                rel_proj_t, ring, q_start + i, window, rel_extent, hd, d_rel));
        }
        check(bits_equal(out_chunk, mx::concatenate(out_steps, 0)),
              "SWA-1024 attention chunk vs single-token decode 0 ULP");

        // Reference check at pos = 1025 against explicit FP32 softmax([scores, sink]).
        const int p_q = 1025;
        const int k_begin = p_q - window + 1;  // 2
        Array q_row = mx::astype(mx::slice(q, {p_q, 0, 0}, {p_q + 1, num_q, hd}), mx::float32);
        Array r_row = mx::astype(mx::slice(r, {p_q, 0, 0}, {p_q + 1, num_q, d_rel}), mx::float32);
        Array s_row = mx::astype(mx::slice(sink, {p_q, 0}, {p_q + 1, num_q}), mx::float32);
        Array k_win = mx::astype(mx::slice(k, {k_begin, 0, 0}, {p_q + 1, num_kv, hd}), mx::float32);
        Array v_win = mx::astype(mx::slice(v, {k_begin, 0, 0}, {p_q + 1, num_kv, hd}), mx::float32);
        // Repeat KV heads for GQA 3:1.
        Array k_rep = mx::reshape(
            mx::broadcast_to(mx::expand_dims(mx::transpose(k_win, {1, 0, 2}), 1),
                             {num_kv, num_q / num_kv, window, hd}),
            {num_q, window, hd});
        Array v_rep = mx::reshape(
            mx::broadcast_to(mx::expand_dims(mx::transpose(v_win, {1, 0, 2}), 1),
                             {num_kv, num_q / num_kv, window, hd}),
            {num_q, window, hd});
        Array q_h = mx::transpose(q_row, {1, 0, 2});  // [H, 1, D]
        Array scores = mx::matmul(q_h, mx::transpose(k_rep, {0, 2, 1})) *
                       Array(1.0f / std::sqrt(static_cast<float>(hd)), mx::float32);  // [H, 1, W]
        // Distance d = p_q - p_k goes from window-1 down to 0.
        std::vector<int32_t> dists(static_cast<size_t>(window));
        for (int j = 0; j < window; ++j) dists[static_cast<size_t>(j)] = (window - 1) - j;
        Array dist_idx(dists.data(), {window}, mx::int32);
        Array rp_ordered = mx::take(mx::astype(rel_proj_t, mx::float32), dist_idx, 0);  // [W, d_rel]
        Array bias = mx::matmul(mx::transpose(r_row, {1, 0, 2}), mx::transpose(rp_ordered));  // [H, 1, W]
        Array logits_full = mx::concatenate({scores + bias, mx::reshape(s_row, {num_q, 1, 1})}, -1);
        Array probs = mx::slice(mx::softmax(logits_full, -1), {0, 0, 0}, {num_q, 1, window});
        Array ref_out = mx::astype(mx::transpose(mx::matmul(probs, v_rep), {1, 0, 2}), mx::bfloat16);
        Array got = mx::slice(out_chunk, {1, 0, 0}, {2, num_q, hd});
        const uint32_t ulp = max_bf16_ulp(got, ref_out);
        check(ulp <= 1, "SWA-1024 attention vs FP32 sink softmax ref ULP > 1: " + std::to_string(ulp));
    }

    // 5b. Global paged attention with page_rows = 512: page 0 (0..511) is fully remote for q=1540,
    //     page 1 (512..1023) crosses the d=1023/1024 boundary, page 2+ is near.
    {
        const int g_seq = 1550;
        Array gq = rand_bf16({g_seq, num_q, hd}, rng, 0.25f);
        Array gk = rand_bf16({g_seq, num_kv, hd}, rng, 0.25f);
        Array gv = rand_bf16({g_seq, num_kv, hd}, rng, 0.25f);
        Array gr = rand_bf16({g_seq, num_q, d_rel}, rng, 0.25f);
        Array gs = rand_bf16({g_seq, num_q}, rng, 0.3f);

        PagedKvPool paged_small(num_kv, hd, 512, 8192);
        paged_small.append(gk, gv);
        check(paged_small.page_count() == 4, "expected 4 pages of 512 rows");

        PagedKvPool single_page(num_kv, hd, 4096, 8192);
        single_page.append(gk, gv);
        check(single_page.page_count() == 1, "expected 1 page of 4096 rows");

        const int q_start = 1540;
        const int q_len = 10;
        Array out_multi = inkling2_global_attention_paged(
            mx::slice(gq, {q_start, 0, 0}, {q_start + q_len, num_q, hd}),
            mx::slice(gr, {q_start, 0, 0}, {q_start + q_len, num_q, d_rel}),
            mx::slice(gs, {q_start, 0}, {q_start + q_len, num_q}),
            rel_proj_t, paged_small, q_start, g_seq, rel_extent, hd, d_rel);
        Array out_single = inkling2_global_attention_paged(
            mx::slice(gq, {q_start, 0, 0}, {q_start + q_len, num_q, hd}),
            mx::slice(gr, {q_start, 0, 0}, {q_start + q_len, num_q, d_rel}),
            mx::slice(gs, {q_start, 0}, {q_start + q_len, num_q}),
            rel_proj_t, single_page, q_start, g_seq, rel_extent, hd, d_rel);
        check(bits_equal(out_multi, out_single),
              "Global multi-page remote/near split must match single-page at 0 ULP");
    }

    std::cout << "PASS: attention_rel_bias_sink_and_boundaries\n";
}

// 6. SWA-1040 wraparound (pos = 1022..1030) verify-reject-rollback 0-ULP
//    and 4096-row paged global KV cross-page boundary 0-ULP.
void test_swa_1040_wraparound_and_4096_paging_rollback() {
    // 6a. Real 4096-row paged global KV cross-page boundary + rollback 0-ULP.
    {
        std::mt19937 rng(606);
        const int num_q = 6;
        const int num_kv = 2;
        const int hd = 32;
        const int d_rel = 8;
        const int rel_extent = 1024;
        const int total = 4100;

        Array k = rand_bf16({total, num_kv, hd}, rng, 0.2f);
        Array v = rand_bf16({total, num_kv, hd}, rng, 0.2f);
        Array q = rand_bf16({4, num_q, hd}, rng, 0.2f);
        Array r = rand_bf16({4, num_q, d_rel}, rng, 0.2f);
        Array sink = rand_bf16({4, num_q}, rng, 0.2f);
        Array rel_proj_t = rand_bf16({rel_extent, d_rel}, rng, 0.2f);

        PagedKvPool pool(num_kv, hd, 4096, 1048576);
        pool.append(mx::slice(k, {0, 0, 0}, {4094, num_kv, hd}),
                    mx::slice(v, {0, 0, 0}, {4094, num_kv, hd}));
        check(pool.page_count() == 1, "4094 rows must allocate exactly 1 page");

        // Tentative verify append crossing 4096 -> allocates page 2, then rollback to 4094.
        pool.append(mx::slice(k, {4094, 0, 0}, {4100, num_kv, hd}),
                    mx::slice(v, {4094, 0, 0}, {4100, num_kv, hd}));
        check(pool.page_count() == 2 && pool.length() == 4100, "crossing 4096 must allocate page 2");
        pool.truncate(4094);
        check(pool.length() == 4094, "truncate must restore length to 4094");

        // Re-append the real 6 rows and compare with a clean pool that never rolled back.
        pool.append(mx::slice(k, {4094, 0, 0}, {4100, num_kv, hd}),
                    mx::slice(v, {4094, 0, 0}, {4100, num_kv, hd}));

        PagedKvPool clean(num_kv, hd, 4096, 1048576);
        clean.append(k, v);

        Array out_rb = inkling2_global_attention_paged(
            q, r, sink, rel_proj_t, pool, 4096, 4100, rel_extent, hd, d_rel);
        Array out_clean = inkling2_global_attention_paged(
            q, r, sink, rel_proj_t, clean, 4096, 4100, rel_extent, hd, d_rel);
        check(bits_equal(out_rb, out_clean),
              "4096-row paged global KV rollback across page boundary must be 0 ULP");
    }

    // 6b. SWA-1040 ring wraparound (pos = 1022..1030) verify-reject-rollback 0-ULP.
    {
        Inkling2Config cfg = Inkling2Config::mini_synthetic();
        cfg.sliding_window_size = 1024;
        cfg.swa_ring_slack = 16;
        cfg.rel_extent = 1024;
        cfg.kv_page_rows = 4096;
        cfg.num_hidden_layers = 4;
        cfg.n_layers_per_attn_res_block = 2;
        cfg.core_start = 2;
        cfg.core_end = 4;
        cfg.num_passes = 2;  // 6 logical visits (4 SWA-1040 + 2 Global-4096)
        cfg.nvfp4_layer_count = 2;
        cfg.has_mtp = false;

        Inkling2Model model = build_synthetic_model(cfg, 607);
        std::mt19937 tok_rng(608);
        std::uniform_int_distribution<int32_t> tok_dist(0, cfg.unpadded_vocab_size - 1);
        std::vector<int32_t> prefix(1022);
        for (int i = 0; i < 1022; ++i) {
            prefix[static_cast<size_t>(i)] = tok_dist(tok_rng);
        }

        // Prefill both sessions identically to pos = 1022.
        Inkling2Session sess_verify(cfg);
        Inkling2Session sess_golden(cfg);
        (void)forward_prefill(model, sess_verify, prefix, vf::precision::exact, false);
        (void)forward_prefill(model, sess_golden, prefix, vf::precision::exact, false);
        check(sess_verify.position() == 1022, "expected position 1022 before wraparound verify");

        // Build 8-token verify block spanning pos = 1022..1029 (crosses 1024 ring boundary).
        // Inject wrong draft tokens so verify rejects after kept_inputs < 8 and rolls back.
        std::vector<int32_t> draft_block = {11, 22, 33, 44, 55, 66, 77, 88};
        MtpVerifyResult vr = forward_mtp_verify(model, sess_verify, draft_block, vf::precision::exact);
        check(vr.kept_inputs >= 1 && vr.kept_inputs < 8,
              "expected partial rejection in wraparound verify test");

        // Replay only the kept prefix on golden session (never saw rejected drafts).
        for (int i = 0; i < vr.kept_inputs; ++i) {
            std::vector<Inkling2Session*> gvec = {&sess_golden};
            (void)forward_decode_batch(
                model, gvec, std::span<const int32_t>(&draft_block[static_cast<size_t>(i)], 1));
        }

        // Advance both sessions past pos = 1024..1030 and assert 0-ULP logits at every step.
        for (int step = 0; step < 8; ++step) {
            const int32_t tok = (step + 5) % cfg.unpadded_vocab_size;
            std::vector<Inkling2Session*> sv = {&sess_verify};
            std::vector<Inkling2Session*> sg = {&sess_golden};
            Array lv = forward_decode_batch(model, sv, std::span<const int32_t>(&tok, 1));
            Array lg = forward_decode_batch(model, sg, std::span<const int32_t>(&tok, 1));
            check(bits_equal(lv, lg),
                  "SWA-1040 wraparound verify-reject-rollback must match golden at 0 ULP");
        }
    }

    std::cout << "PASS: swa_1040_wraparound_and_4096_paging_rollback\n";
}

// 7. W=1 vs W=4 batched decode 0-ULP + DSpark MTP propose/verify + C ABI smoke test.
void test_batch_w4_mtp_and_c_abi() {
    const Inkling2Config cfg = Inkling2Config::mini_synthetic();
    Inkling2Model model = build_synthetic_model(cfg, 707);

    // 7a. W=4 batched decode vs 4 independent W=1 decodes (heterogeneous prefix lengths).
    const std::vector<std::vector<int32_t>> prefixes = {
        {1, 2, 3},
        {4, 5, 6, 7, 8},
        {9, 10, 11, 12, 13, 14, 15},
        {16, 17, 18, 19, 20, 21, 22, 23, 24},
    };
    const std::vector<int32_t> step_tokens = {30, 31, 32, 33};

    std::vector<Inkling2Session> batch_sessions;
    std::vector<Inkling2Session> single_sessions;
    batch_sessions.reserve(4);
    single_sessions.reserve(4);
    for (int i = 0; i < 4; ++i) {
        batch_sessions.emplace_back(cfg);
        single_sessions.emplace_back(cfg);
        (void)forward_prefill(model, batch_sessions.back(), prefixes[static_cast<size_t>(i)]);
        (void)forward_prefill(model, single_sessions.back(), prefixes[static_cast<size_t>(i)]);
    }

    std::vector<Inkling2Session*> ptrs = {
        &batch_sessions[0], &batch_sessions[1], &batch_sessions[2], &batch_sessions[3]
    };
    Array batch_logits = forward_decode_batch(model, ptrs, step_tokens, vf::precision::exact);

    std::vector<Array> single_rows;
    for (int i = 0; i < 4; ++i) {
        std::vector<Inkling2Session*> one = {&single_sessions[static_cast<size_t>(i)]};
        single_rows.push_back(forward_decode_batch(
            model, one, std::span<const int32_t>(&step_tokens[static_cast<size_t>(i)], 1),
            vf::precision::exact));
    }
    Array single_logits = mx::concatenate(single_rows, 0);
    check(bits_equal(batch_logits, single_logits),
          "W=4 batched decode must match W=1 at 0 ULP across all 4 lanes");

    // 7b. DSpark 3-layer + Markov RNN propose and verify parity.
    {
        Inkling2Session sess_mtp(cfg);
        Inkling2Session sess_ref(cfg);
        const std::vector<int32_t> prompt = {5, 19, 44, 71, 88};
        Array l0 = forward_prefill(model, sess_mtp, prompt, vf::precision::exact, false);
        (void)forward_prefill(model, sess_ref, prompt, vf::precision::exact, false);
        Array arg0 = mx::argmax(l0, -1);
        mx::eval(arg0);
        const int32_t anchor = static_cast<int32_t>(arg0.item<uint32_t>());

        MtpDraftResult draft = forward_mtp_propose(model, sess_mtp, anchor, vf::precision::exact);
        check(static_cast<int>(draft.draft_tokens.size()) == cfg.mtp_block_size - 1,
              "MTP propose must return block_size - 1 draft tokens");
        for (int32_t dt : draft.draft_tokens) {
            check(dt >= 0 && dt < cfg.unpadded_vocab_size,
                  "MTP draft token must lie within [0, unpadded_vocab_size)");
        }

        std::vector<int32_t> verify_seq;
        verify_seq.push_back(anchor);
        verify_seq.insert(verify_seq.end(), draft.draft_tokens.begin(), draft.draft_tokens.end());

        MtpVerifyResult vr = forward_mtp_verify(model, sess_mtp, verify_seq, vf::precision::exact);
        check(vr.kept_inputs >= 1 && vr.kept_inputs <= cfg.mtp_block_size,
              "MTP verify kept_inputs out of range");

        // Replay kept_inputs on reference session and verify next decode step is 0 ULP.
        for (int i = 0; i < vr.kept_inputs; ++i) {
            std::vector<Inkling2Session*> rv = {&sess_ref};
            (void)forward_decode_batch(
                model, rv, std::span<const int32_t>(&verify_seq[static_cast<size_t>(i)], 1));
        }
        const int32_t follow = vr.emitted.back();
        std::vector<Inkling2Session*> sm = {&sess_mtp};
        std::vector<Inkling2Session*> sr = {&sess_ref};
        Array lm = forward_decode_batch(model, sm, std::span<const int32_t>(&follow, 1));
        Array lr = forward_decode_batch(model, sr, std::span<const int32_t>(&follow, 1));
        check(bits_equal(lm, lr), "Post-MTP-verify next decode logits must match reference at 0 ULP");
    }

    // 7c. Loader and session smoke test: visual skip, unembed crop, savepoint/rollback/commit.
    {
        NativeConfig nc{};
        nc.vocab_size = cfg.vocab_size;
        nc.unpadded_vocab_size = cfg.unpadded_vocab_size;
        nc.hidden_size = cfg.hidden_size;
        nc.num_hidden_layers = cfg.num_hidden_layers;
        nc.max_position_embeddings = cfg.max_position_embeddings;
        nc.num_attention_heads = cfg.num_attention_heads;
        nc.num_key_value_heads = cfg.num_key_value_heads;
        nc.head_dim = cfg.head_dim;
        nc.sliding_window_size = cfg.sliding_window_size;
        nc.swa_ring_slack = cfg.swa_ring_slack;
        nc.sconv_kernel_size = cfg.sconv_kernel_size;
        nc.d_rel = cfg.d_rel;
        nc.rel_extent = cfg.rel_extent;
        nc.log_scaling_n_floor = cfg.log_scaling_n_floor;
        nc.n_layers_per_attn_res_block = cfg.n_layers_per_attn_res_block;
        nc.core_start = cfg.core_start;
        nc.core_end = cfg.core_end;
        nc.num_passes = cfg.num_passes;
        nc.gate_rank = cfg.gate_rank;
        nc.n_routed_experts = cfg.n_routed_experts;
        nc.num_experts_per_tok = cfg.num_experts_per_tok;
        nc.intermediate_size = cfg.intermediate_size;
        nc.nvfp4_layer_count = cfg.nvfp4_layer_count;
        nc.kv_page_rows = cfg.kv_page_rows;
        nc.has_mtp = 0;
        nc.rms_norm_eps = cfg.rms_norm_eps;
        nc.final_logit_softcapping = cfg.final_logit_softcapping;
        nc.qk_l2_clip_threshold = cfg.qk_l2_clip_threshold;
        nc.rel_l2_clip_threshold = cfg.rel_l2_clip_threshold;
        nc.log_scaling_alpha = cfg.log_scaling_alpha;
        nc.route_scale = cfg.route_scale;
        nc.mlp_gate_softcap = cfg.mlp_gate_softcap;
        nc.mlp_up_softcap = cfg.mlp_up_softcap;

        Inkling2Model cm(nc.config());

        // Visual tensor must be skipped cleanly.
        std::vector<uint16_t> vis_buf(16, 0);
        const int32_t vis_dims[] = {4, 4};
        TensorView vis_tv{vis_buf.data(), vis_buf.size() * 2, vis_dims, 2, 0};
        check(!load_tensor(cm, "model.visual.patch_embed.weight", vis_tv),
              "model.visual.* must be skipped cleanly");

        // Padded unembed [vocab_size, D] must crop to [unpadded_vocab_size, D].
        std::vector<uint16_t> unemb_buf(static_cast<size_t>(cfg.vocab_size * cfg.hidden_size), 0);
        const int32_t unemb_dims[] = {cfg.vocab_size, cfg.hidden_size};
        TensorView unemb_tv{unemb_buf.data(), unemb_buf.size() * 2, unemb_dims, 2, 0};
        check(load_tensor(cm, "model.llm.unembed.weight", unemb_tv),
              "unembed.weight load failed");
        check(cm.unembed.shape() == mx::Shape{cfg.unpadded_vocab_size, cfg.hidden_size},
              "unembed.weight must crop to [unpadded_vocab_size, hidden_size]");

        Inkling2Session cs(cm.config);
        const uint64_t sp = cs.savepoint();
        check(sp != 0 && cs.savepoint_depth() == 1, "savepoint failed");
        cs.rollback(sp);
        check(cs.savepoint_depth() == 1, "rollback must retain active savepoint");
        cs.commit(sp);
        check(cs.savepoint_depth() == 0, "commit must release active savepoint");
    }

    std::cout << "PASS: batch_w4_mtp_and_c_abi\n";
}

// 8. Non-exact prefill (t_len = 16 -> sorted_indices = true) parity against exact path
//    at both MoE layer level (NVFP4 + MXFP8) and full looped trunk level.
void test_sorted_indices_prefill_parity() {
    const Inkling2Config cfg = Inkling2Config::mini_synthetic();
    Inkling2Model model = build_synthetic_model(cfg, 808);
    std::mt19937 rng(809);

    // 8a. MoE layer level: t_len = 16 triggers sorted_indices=true on exact_lanes=false.
    Array h_mlp = rand_bf16({16, cfg.hidden_size}, rng, 0.35f);
    for (int layer : {0, cfg.nvfp4_layer_count}) {
        const auto& moe = model.layers[static_cast<size_t>(layer)].moe;
        Array out_exact = inkling2_moe_forward(h_mlp, moe, cfg, true);
        Array out_sorted = inkling2_moe_forward(h_mlp, moe, cfg, false);
        Array finite = mx::all(mx::isfinite(out_sorted));
        Array nonzero = mx::any(mx::not_equal(out_sorted, Array(0.0f, mx::bfloat16)));
        mx::eval({finite, nonzero});
        check(finite.item<bool>() && nonzero.item<bool>(),
              "sorted_indices MoE output must be finite and non-zero");
        const uint32_t ulp = max_bf16_ulp(out_exact, out_sorted);
        check(ulp <= 1, "sorted_indices MoE ULP vs exact exceeded 1: " + std::to_string(ulp));
    }

    // 8b. Full trunk prefill: t_len = 16 with non-exact plan vs exact plan.
    // Note: non-exact uses BF16 matmul (vs FP32 exact_metal) across 16 visits, so verify
    // finite, non-zero, tight mean_abs_diff, and high argmax agreement.
    std::vector<int32_t> prompt(16);
    for (int i = 0; i < 16; ++i) {
        prompt[static_cast<size_t>(i)] = (i * 7 + 3) % cfg.unpadded_vocab_size;
    }
    Inkling2Session sess_exact(cfg);
    Inkling2Session sess_fast(cfg);
    Array logits_exact = forward_prefill(model, sess_exact, prompt, vf::precision::exact, true);
    Array logits_fast = forward_prefill(
        model, sess_fast, prompt, vf::precision::c_verify_nax_sdpa, true);
    Array finite = mx::all(mx::isfinite(logits_fast));
    Array nonzero = mx::any(mx::not_equal(logits_fast, Array(0.0f, mx::float32)));
    Array abs_diff = mx::abs(logits_exact - logits_fast);
    Array mean_diff = mx::mean(abs_diff);
    Array max_diff = mx::max(abs_diff);
    mx::eval({finite, nonzero, mean_diff, max_diff});
    check(finite.item<bool>() && nonzero.item<bool>(),
          "non-exact sorted_indices prefill logits must be finite and non-zero");
    check(mean_diff.item<float>() < 5e-2f,
          "non-exact sorted_indices prefill mean_abs_diff too large: " +
              std::to_string(mean_diff.item<float>()));
    check(max_diff.item<float>() < 1.5f,
          "non-exact sorted_indices prefill max_abs_diff too large: " +
              std::to_string(max_diff.item<float>()));

    std::vector<int32_t> wide_tokens(40, prompt.front());
    Inkling2Session sess_wide(cfg);
    Array logits_wide = forward_prefill(model, sess_wide, wide_tokens, vf::precision::exact);
    Array wide_finite = mx::all(mx::isfinite(logits_wide));
    mx::eval(wide_finite);
    check(sess_wide.position() == 40 && wide_finite.item<bool>(),
          "exact prefill above the row-exact cutoff must produce finite logits");

    std::cout << "PASS: sorted_indices_prefill_parity\n";
}

void test_w1_page_binding_in_trunk() {
    Inkling2Config cfg = Inkling2Config::mini_synthetic();
    cfg.kv_page_rows = 256;
    cfg.has_mtp = false;
    const auto model = build_synthetic_model(cfg, 912);
    const int prefix_len = 2 * cfg.kv_page_rows + cfg.rel_extent;
    std::vector<int32_t> prefix(prefix_len);
    for (int i = 0; i < prefix_len; ++i) prefix[i] = (13 * i + 5) % cfg.unpadded_vocab_size;
    Inkling2Session base(cfg);
    (void)forward_prefill(model, base, prefix, vf::precision::exact);
    auto decode = base;
    auto prefill = base;
    // Repack control global KV to 512-row pages (2 pages <= 2, unbound per-page path) while
    // keeping identical 256-row split boundaries (256 + 256 + 17) against the 3-page bound path.
    int global_slots = 0;
    for (int cid = 0; cid < cfg.num_visits(); ++cid) {
        auto& slot = prefill.kv_slot(cid);
        if (!slot.is_global) continue;
        ++global_slots;
        auto [k_all, v_all] = slot.global_pool.read_all(prefix_len);
        PagedKvPool repacked(slot.global_pool.num_kv_heads(), slot.global_pool.head_dim(),
                             2 * cfg.kv_page_rows, cfg.max_position_embeddings);
        repacked.append(k_all, v_all);
        slot.global_pool = std::move(repacked);
    }
    check(global_slots > 0, "expected at least one global KV slot");
    std::vector<Inkling2Session*> lanes{&decode};
    constexpr int32_t token = 11;
    const auto control = forward_prefill(model, prefill, {&token, 1}, vf::precision::exact);
    const auto actual = forward_decode_batch(model, lanes, {&token, 1}, vf::precision::exact);
    for (int cid = 0; cid < cfg.num_visits(); ++cid) {
        if (!decode.kv_slot(cid).is_global) continue;
        check(decode.kv_slot(cid).global_pool.page_count() == 3 &&
                  prefill.kv_slot(cid).global_pool.page_count() == 2,
              "expected 3 bound pages vs 2 unbound control pages");
    }
    check(bits_equal(actual, control), "W1 page binding changed trunk logits");
    check(decode.position() == prefix_len + 1 && prefill.position() == decode.position(),
          "W1 page binding changed session position");
    std::cout << "PASS: w1_page_binding_in_trunk (max_ulp=0)\n";
}

void check_same_state(const Inkling2Config& cfg, const Inkling2Session& actual,
                      const Inkling2Session& expected, int length) {
    const auto compare_kv = [length](const HybridKvSlot& a, const HybridKvSlot& b) {
        check(a.length() == length && b.length() == length, "incorrect kept KV length");
        const auto view = [length](const HybridKvSlot& kv) {
            return kv.is_global ? kv.global_pool.read_all(length) : kv.swa_ring.read_window(length);
        };
        const auto [a_k, a_v] = view(a);
        const auto [b_k, b_v] = view(b);
        check(bits_equal(a_k, b_k) && bits_equal(a_v, b_v), "kept KV differs from single-row decode");
    };
    check(actual.position() == length && expected.position() == length, "incorrect verification position");
    for (int cid = 0; cid < cfg.num_visits(); ++cid) {
        compare_kv(actual.kv_slot(cid), expected.kv_slot(cid));
        const auto& a = actual.sconv_state(cid);
        const auto& b = expected.sconv_state(cid);
        check(bits_equal(a.k_conv, b.k_conv) && bits_equal(a.v_conv, b.v_conv) &&
              bits_equal(a.attn_conv, b.attn_conv) && bits_equal(a.mlp_conv, b.mlp_conv),
              "kept convolution history differs from single-row decode");
    }
    for (int layer = 0; layer < cfg.mtp_num_layers; ++layer) {
        compare_kv(actual.mtp_kv(layer), expected.mtp_kv(layer));
    }
    for (size_t tap = 0; tap < 4; ++tap) {
        check(bits_equal(actual.last_target_hiddens()[tap], expected.last_target_hiddens()[tap]),
              "kept MTP target differs from single-row decode");
    }
}

void test_verify_retains_exact_prefix_across_ring_and_page_boundaries() {
    Inkling2Config cfg = Inkling2Config::mini_synthetic();
    cfg.sliding_window_size = 1024;
    cfg.kv_page_rows = 4096;
    cfg.num_hidden_layers = 4;
    cfg.core_start = 2;
    cfg.core_end = 4;
    cfg.num_passes = 2;
    cfg.nvfp4_layer_count = 2;
    cfg.mtp_target_layer_ids = {1, 3, 5, 6};
    const auto model = build_synthetic_model(cfg, 910);
    const auto decode = [&](Inkling2Session& session, int32_t token) {
        std::vector<Inkling2Session*> lanes{&session};
        return forward_decode_batch(model, lanes, {&token, 1});
    };

    Inkling2Session base(cfg);
    for (int boundary : {cfg.swa_ring_capacity(), cfg.kv_page_rows}) {
        const int start = boundary - 2;
        while (base.position() < start) {
            std::vector<int32_t> chunk(std::min(512, start - base.position()));
            for (size_t i = 0; i < chunk.size(); ++i) {
                chunk[i] = (base.position() + static_cast<int>(i)) % cfg.unpadded_vocab_size;
            }
            (void)forward_prefill(model, base, chunk);
        }
        auto golden = base;
        std::array<int32_t, 9> greedy{11};
        for (size_t i = 0; i < 8; ++i) {
            auto logits = decode(golden, greedy[i]);
            auto next = mx::argmax(logits, -1);
            mx::eval(next);
            greedy[i + 1] = static_cast<int32_t>(next.item<uint32_t>());
        }
        for (int kept : {1, 3, 8}) {
            auto reference = base;
            auto speculative = base;
            auto inputs = greedy;
            if (kept < 8) inputs[kept] = (inputs[kept] + 1) % cfg.unpadded_vocab_size;
            const auto result = forward_mtp_verify(model, speculative, {inputs.data(), 8});
            check(result.kept_inputs == kept && result.accepted_drafts == kept - 1 &&
                  result.emitted.size() == static_cast<size_t>(kept) &&
                  std::equal(result.emitted.begin(), result.emitted.end(), greedy.begin() + 1),
                  "verification did not keep the requested greedy prefix");
            for (int i = 0; i < kept; ++i) (void)decode(reference, greedy[i]);
            check_same_state(cfg, speculative, reference, start + kept);
            check(bits_equal(decode(speculative, greedy[kept]), decode(reference, greedy[kept])),
                  "logits after partial or full acceptance differ from single-row decode");
        }
    }
    std::cout << "PASS: verify_retains_exact_prefix_across_ring_and_page_boundaries\n";
}

struct CopyLane {
    Inkling2Session session;
    std::vector<int32_t> greedy;  // greedy[0] is the current input.
    int corrupt = 0;              // Index of the history token that differs from `greedy`, or 0.
    uint32_t stop = UINT32_MAX;   // The copy must end before this token.
    HistoryCopyDraft copy{};
    size_t done = 0;
    int first_copy = -1;          // Tokens the first step copied.
};

// Decode every lane to the end of its `greedy` chain with copy drafts, and compare the emitted
// tokens, the final state and the next logits with single-row decode.
void check_copy_lanes(const Inkling2Model& model, std::vector<CopyLane>& lanes) {
    const auto& cfg = model.config;
    std::vector<Inkling2Session> reference;
    for (auto& lane : lanes) {
        reference.push_back(lane.session);
        auto past = lane.greedy;
        if (lane.corrupt) {
            auto& token = past[static_cast<size_t>(lane.corrupt)];
            token = (token + 1) % cfg.unpadded_vocab_size;
        }
        lane.copy.restore(repeated_history(past), lane.session.position());
    }
    const int width = static_cast<int>(lanes.size());
    const auto unfinished = [&] {
        return std::all_of(lanes.begin(), lanes.end(), [](const auto& lane) { return lane.done + 1 < lane.greedy.size(); });
    };
    while (unfinished()) {
        std::vector<std::array<int32_t, 8>> inputs(lanes.size());
        std::vector<PrefillLane> verify;
        std::vector<int> copied;
        for (size_t i = 0; i < lanes.size(); ++i) {
            auto& lane = lanes[i];
            inputs[i][0] = lane.greedy[lane.done];
            const int left = static_cast<int>(lane.greedy.size() - lane.done) - 2;
            const int limit = std::min(left, inkling2_copy_cap(lane.session.position(), width));
            copied.push_back(lane.copy.propose(static_cast<uint32_t>(inputs[i][0]), lane.session.position(), limit,
                                               std::span{inputs[i]}.subspan(1), [&](uint32_t t) { return t == lane.stop; }));
            if (lane.first_copy < 0) lane.first_copy = copied[i];
            verify.push_back({&lane.session, {inputs[i].data(), static_cast<size_t>(copied[i]) + 1}});
        }
        const auto results = width == 1 && copied[0] > 0
            ? std::vector{forward_mtp_verify(model, *verify[0].session, verify[0].tokens)}
            : forward_mtp_verify_batch(model, verify);
        for (size_t i = 0; i < lanes.size(); ++i) {
            auto& lane = lanes[i];
            const auto& result = results[i];
            check(std::equal(result.emitted.begin(), result.emitted.end(),
                             lane.greedy.begin() + static_cast<std::ptrdiff_t>(lane.done) + 1),
                  "copy step must emit the greedy tokens");
            lane.copy.settle(copied[i], copied[i], result.accepted_drafts);
            const std::vector<uint32_t> kept(inputs[i].begin(), inputs[i].begin() + result.kept_inputs);
            lane.copy.append(kept);
            lane.done += static_cast<size_t>(result.kept_inputs);
        }
    }
    for (size_t i = 0; i < lanes.size(); ++i) {
        auto& lane = lanes[i];
        const auto decode = [&](Inkling2Session& session, int32_t token) {
            std::vector<Inkling2Session*> one{&session};
            return forward_decode_batch(model, one, {&token, 1});
        };
        for (size_t k = 0; k < lane.done; ++k) (void)decode(reference[i], lane.greedy[k]);
        check_same_state(cfg, lane.session, reference[i], lane.session.position());
        check(bits_equal(decode(lane.session, lane.greedy[lane.done]), decode(reference[i], lane.greedy[lane.done])),
              "logits after copy steps differ from single-row decode");
    }
}

std::vector<int32_t> greedy_chain(const Inkling2Model& model, Inkling2Session session, int32_t first, int count) {
    std::vector<int32_t> chain{first};
    for (int i = 0; i < count; ++i) {
        std::vector<Inkling2Session*> one{&session};
        auto next = mx::argmax(forward_decode_batch(model, one, {&chain.back(), 1}), -1);
        mx::eval(next);
        chain.push_back(static_cast<int32_t>(next.item<uint32_t>()));
    }
    return chain;
}

void test_copy_drafts_match_single_row_decode() {
    const auto cfg = Inkling2Config::mini_synthetic();
    const auto model = build_synthetic_model(cfg, 912);
    for (int width = 1; width <= 4; ++width) {
        const int cap = inkling2_copy_cap(0, width);
        // Full acceptance, a rejection after two drafts, a rejected first draft and a stop token.
        for (int first = 0; first < 4; ++first) {
            std::vector<CopyLane> lanes;
            for (int i = 0; i < width; ++i) {
                Inkling2Session session(cfg);
                std::vector<int32_t> prompt(static_cast<size_t>(7 + 6 * i));
                for (size_t k = 0; k < prompt.size(); ++k) {
                    prompt[k] = (i * 11 + static_cast<int>(k) * 5) % cfg.unpadded_vocab_size;
                }
                (void)forward_prefill(model, session, prompt);
                auto greedy = greedy_chain(model, session, 30 + i, 18);
                CopyLane lane{std::move(session), std::move(greedy)};
                const int kind = (first + i) % 4;
                if (kind == 1) lane.corrupt = 3;
                if (kind == 2) lane.corrupt = 1;
                if (kind == 3) lane.stop = static_cast<uint32_t>(lane.greedy[3]);
                lanes.push_back(std::move(lane));
            }
            check_copy_lanes(model, lanes);
            for (int i = 0; i < width; ++i) {
                const auto& lane = lanes[static_cast<size_t>(i)];
                const auto& stats = lane.copy.stats;
                const int kind = (first + i) % 4;
                const auto stop = std::find(lane.greedy.begin() + 1, lane.greedy.end(), static_cast<int32_t>(lane.stop));
                const int until_stop = static_cast<int>(stop - lane.greedy.begin()) - 1;
                check(lane.first_copy == std::min(cap, kind == 3 ? until_stop : cap),
                      "the first step must copy up to the cap or the stop token");
                if (kind == 0) {
                    check(stats.steps >= 2 && stats.accepted == stats.draft_tokens,
                          "a true continuation must keep every copied token");
                } else if (kind == 1) {
                    check(stats.accepted >= 2 && stats.accepted < stats.draft_tokens,
                          "a wrong third token must keep two copied tokens");
                } else if (kind == 2) {
                    check(stats.steps >= 1 && stats.accepted < stats.draft_tokens,
                          "a wrong first token must reject the copy");
                }
            }
        }
    }
    std::cout << "PASS: copy_drafts_match_single_row_decode\n";
}

void test_copy_rejection_across_ring_and_page_boundaries() {
    Inkling2Config cfg = Inkling2Config::mini_synthetic();
    cfg.sliding_window_size = 1024;
    cfg.swa_ring_slack = 16;
    cfg.kv_page_rows = 4096;
    cfg.num_hidden_layers = 4;
    cfg.core_start = 2;
    cfg.core_end = 4;
    cfg.num_passes = 2;
    cfg.nvfp4_layer_count = 2;
    cfg.mtp_target_layer_ids = {1, 3, 5, 6};
    const auto model = build_synthetic_model(cfg, 913);
    Inkling2Session base(cfg);
    for (int boundary : {cfg.swa_ring_capacity(), cfg.kv_page_rows}) {
        const int start = boundary - 3;
        while (base.position() < start) {
            std::vector<int32_t> chunk(static_cast<size_t>(std::min(512, start - base.position())));
            for (size_t i = 0; i < chunk.size(); ++i) {
                chunk[i] = (base.position() + static_cast<int>(i)) % cfg.unpadded_vocab_size;
            }
            (void)forward_prefill(model, base, chunk);
        }
        const auto greedy = greedy_chain(model, base, 11, 12);
        for (int corrupt : {0, 1, 2, 3, 6}) {
            std::vector<CopyLane> lanes;
            lanes.push_back({base, greedy, corrupt});
            check_copy_lanes(model, lanes);
            const auto& stats = lanes[0].copy.stats;
            check(stats.steps > 0 && (corrupt == 0) == (stats.accepted == stats.draft_tokens),
                  "the copy must cross the boundary with the requested rejection");
        }
    }
    std::cout << "PASS: copy_rejection_across_ring_and_page_boundaries\n";
}

void test_copy_cap_by_position_and_width() {
    constexpr std::array below{7, 7, 4, 3};
    for (int width = 1; width <= 4; ++width) {
        for (int position : {0, kInkling2DsparkLongContextPos - 1}) {
            check(inkling2_copy_cap(position, width) == below[static_cast<size_t>(width - 1)], "copy cap below 256K");
        }
        for (int position : {kInkling2DsparkLongContextPos, 1000000}) {
            check(inkling2_copy_cap(position, width) == 3, "copy cap from 256K");
        }
        check(width * (inkling2_copy_cap(0, width) + 1) <= 16, "a copy cohort must stay within 16 rows");
    }
    std::cout << "PASS: copy_cap_by_position_and_width\n";
}

void test_copy_match_threshold_and_pause() {
    const std::array<int32_t, 8> next{1, 2, 3, 4, 5, 6, 7, 8};
    const auto never = [](uint32_t) { return false; };
    // Copy after `matched` tokens, counting the current one, repeat an earlier span.
    const auto propose = [&](HistoryCopyDraft& copy, size_t matched) {
        auto history = repeated_history(next);
        history[history.size() - matched] = 3000;
        copy.append(history);
        std::array<int32_t, 7> out{};
        return copy.propose(1, 100, 7, out, never);
    };
    // The history ends at trunk position 100.
    const auto fresh = [&](int dspark_steps, int accepted) {
        HistoryCopyDraft copy;
        copy.restart(100 - static_cast<int64_t>(repeated_history(next).size()));
        for (int i = 0; i < dspark_steps; ++i) copy.settle(0, 7, accepted);
        return copy;
    };
    struct Case { int steps, accepted; size_t matched; int drafts; };
    for (const auto& c : {Case{0, 0, 11, 0}, Case{0, 0, 12, 7}, Case{4, 7, 12, 7}, Case{5, 7, 12, 0},
                          Case{5, 7, 19, 0}, Case{5, 7, 20, 7}, Case{20, 4, 12, 7}}) {
        auto copy = fresh(c.steps, c.accepted);
        check(propose(copy, c.matched) == c.drafts,
              "copy after " + std::to_string(c.steps) + " DSpark steps with " + std::to_string(c.matched) + " matched tokens");
    }

    auto copy = fresh(5, 7);
    check(copy.confirmed_prefix() == 20, "a strong head must raise the threshold");
    copy.settle(7, 7, 0);
    check(copy.confirmed_prefix() == 20, "a copy step must not change the DSpark pass rate");
    for (int i = 0; i < 2; ++i) copy.settle(0, 7, 0);
    check(copy.confirmed_prefix() == 12, "a weak head must lower the threshold");
    for (int i = 0; i < 9; ++i) copy.settle(0, 7, 7);
    copy.restart(0);
    check(copy.confirmed_prefix() == 12, "a restart must clear the pass rate");
    for (int i = 0; i < 9; ++i) copy.settle(0, 7, 7);
    const auto history = repeated_history(next);
    copy.restore(history, 100);
    check(copy.confirmed_prefix() == 12, "a restore must clear the pass rate");

    std::array<int32_t, 7> out{};
    const auto ready = [&] { return copy.propose(1, 100, 7, out, never) == 7; };
    check(ready() && std::equal(out.begin(), out.end(), next.begin() + 1), "a restored history must copy");
    check(copy.propose(1, 101, 7, out, never) == 0, "a history that misses trunk inputs must not copy");
    check(copy.propose(1, 100, 7, out, [](uint32_t t) { return t == 4; }) == 2, "a copy must end before a stop token");
    check(copy.propose(1, 100, 0, out, never) == 0, "a zero limit must not copy");
    check(copy.propose(9, 100, 7, out, never) == 0, "a new token must not copy");
    for (int i = 0; i < 3; ++i) copy.settle(7, 7, 0);
    copy.settle(7, 7, 1);
    for (int i = 0; i < 4; ++i) {
        check(ready(), "three rejected copies must not pause");
        copy.settle(7, 7, 0);
    }
    for (int i = 0; i < 8; ++i) {
        check(!ready(), "four rejected copies must pause for eight steps");
        copy.settle(0, 7, 0);
    }
    check(ready(), "copying must resume after eight steps");
    std::cout << "PASS: copy_match_threshold_and_pause\n";
}

void test_copy_restore_past_the_history_window() {
    constexpr int window = static_cast<int>(flash_mtp::CopyHistory::window);
    constexpr int length = window + 64;
    const std::array<int32_t, 8> next{1, 2, 3, 4, 5, 6, 7, 8};
    const auto never = [](uint32_t) { return false; };
    const auto repeat = repeated_history(next);
    // The span and its continuation start at `offset`, and the span ends the restored tokens.
    struct Case { int offset, drafts; };
    for (const auto& c : {Case{0, 0}, Case{64, 3}, Case{length / 2, 3}}) {
        const auto label = " with a span at " + std::to_string(c.offset);
        std::vector<uint32_t> tokens(static_cast<size_t>(length));
        for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = 10000 + static_cast<uint32_t>(i);
        std::copy_n(repeat.begin(), 24 + next.size(), tokens.begin() + c.offset);
        std::copy_n(repeat.begin(), 24, tokens.end() - 24);
        HistoryCopyDraft copy;
        copy.restore(tokens, length);
        std::array<int32_t, 7> out{};
        const auto propose = [&](uint32_t token, int position) {
            return copy.propose(token, position, inkling2_copy_cap(position, 1), out, never);
        };
        // A copy needs the history to end at the trunk position.
        for (int position : {64, window, length - 1, length + 1}) {
            check(propose(1, position) == 0, "a restored history must end at the trunk position" + label);
        }
        check(propose(1, length) == c.drafts, "a restore must keep only the last window of tokens" + label);
        if (c.drafts == 0) continue;
        check(std::equal(out.begin(), out.begin() + 3, next.begin() + 1), "wrong copy after a restore" + label);
        copy.append(std::vector<uint32_t>{1, 2, 3, 4});
        check(propose(5, length) == 0 && propose(5, length + 4) == 3 &&
              std::equal(out.begin(), out.begin() + 3, next.begin() + 5),
              "committed tokens must continue the restored history" + label);
    }
    std::cout << "PASS: copy_restore_past_the_history_window\n";
}

void test_copy_history_isolated_by_session_reset() {
    const auto cfg = Inkling2Config::mini_synthetic();
    const auto model = build_synthetic_model(cfg, 914);
    const std::array<int32_t, 8> old_next{1, 2, 3, 4, 5, 6, 7, 8};
    const std::array<int32_t, 8> new_next{1, 12, 13, 14, 15, 16, 17, 18};
    const auto never = [](uint32_t) { return false; };
    Inkling2Session session(cfg);
    HistoryCopyDraft copy;
    std::array<int32_t, 7> out{};
    const auto commit = [&](Inkling2Session& target, const std::vector<uint32_t>& tokens) {
        std::vector<int32_t> ids;
        for (const auto token : tokens) ids.push_back(static_cast<int32_t>(token) % cfg.unpadded_vocab_size);
        (void)forward_prefill(model, target, ids);
    };
    const auto propose = [&] { return copy.propose(1, session.position(), 7, out, never); };

    const auto before = repeated_history(old_next);
    commit(session, before);
    copy.append(before);
    check(propose() == 7 && std::equal(out.begin(), out.end(), old_next.begin() + 1), "the first history must copy");
    for (int i = 0; i < 5; ++i) copy.settle(0, 7, 7);

    session.reset();
    copy.restart(session.position());
    check(session.position() == 0 && propose() == 0, "a reset session must not copy");
    // Only the history before the reset continues this span.
    const std::vector<uint32_t> span(before.begin(), before.begin() + 24);
    commit(session, span);
    copy.append(span);
    check(propose() == 0, "a reset must drop the earlier history");

    std::vector<uint32_t> rest;
    for (const auto token : new_next) rest.push_back(static_cast<uint32_t>(token));
    rest.push_back(2000);
    rest.insert(rest.end(), span.begin(), span.end());
    commit(session, rest);
    copy.append(rest);
    check(propose() == 7 && std::equal(out.begin(), out.end(), new_next.begin() + 1),
          "a reset session must copy only its own history");
    Inkling2Session fresh(cfg);
    commit(fresh, span);
    commit(fresh, rest);
    check_same_state(cfg, session, fresh, session.position());
    std::cout << "PASS: copy_history_isolated_by_session_reset\n";
}

void test_rejects_tokens_outside_unpadded_vocab() {
    const auto cfg = Inkling2Config::mini_synthetic();
    const auto model = build_synthetic_model(cfg, 911);
    Inkling2Session session(cfg);
    for (int32_t bad : {-1, cfg.unpadded_vocab_size}) {
        bool rejected = false;
        try {
            (void)forward_prefill(model, session, {&bad, 1});
        } catch (const std::out_of_range&) {
            rejected = true;
        }
        check(rejected && session.position() == 0, "out-of-range text token must not advance the session");
    }
    const int32_t token = 5;
    (void)forward_prefill(model, session, {&token, 1});
    for (int32_t bad : {-1, cfg.unpadded_vocab_size}) {
        bool rejected = false;
        try {
            (void)forward_mtp_propose(model, session, bad);
        } catch (const std::out_of_range&) {
            rejected = true;
        }
        check(rejected && session.position() == 1, "out-of-range MTP anchor must not advance the session");
    }
    std::cout << "PASS: rejects_tokens_outside_unpadded_vocab\n";
}

void test_turn_savepoint_restores_swa_after_wrap() {
    const Inkling2Config cfg = Inkling2Config::mini_synthetic();
    Inkling2Session session(cfg);
    auto& kv = session.kv_slot(0);
    check(!kv.is_global, "first visit must use the sliding window");
    const int rows = cfg.swa_ring_capacity();
    const int width = cfg.num_key_value_heads;
    const int head = cfg.head_dim;
    Array original = mx::ones({rows, width, head}, mx::bfloat16);
    kv.append(original, original);
    session.set_position(rows);
    const uint64_t mark = session.savepoint();
    const int extension = 2 * cfg.swa_ring_slack;
    Array zeros = mx::zeros({extension, width, head}, mx::bfloat16);
    kv.append(zeros, zeros);
    mx::eval({kv.swa_ring.raw_k(), kv.swa_ring.raw_v()});
    session.set_position(rows + extension);
    session.rollback(mark);
    check(session.position() == rows && kv.length() == rows, "turn rollback must restore length");
    check(bits_equal(kv.swa_ring.raw_k(), original) && bits_equal(kv.swa_ring.raw_v(), original),
          "turn rollback must restore overwritten sliding-window rows");
    session.commit(mark);
    std::cout << "PASS: turn_savepoint_restores_swa_after_wrap\n";
}

// 12. Chunked prefill exceeding SWA ring slack (16 + 16 > slack=8, ring_cap=24)
//     must match token-by-token decode at 0 ULP (no future-token overwrite).
void test_chunked_prefill_exceeding_swa_slack_matches_decode() {
    Inkling2Config cfg = Inkling2Config::mini_synthetic();
    cfg.swa_ring_slack = 8;  // ring_cap = 24; 16-token chunks exceed slack and wrap ring_cap.
    const Inkling2Model model = build_synthetic_model(cfg, 1212);
    std::vector<int32_t> tokens(32);
    for (size_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = static_cast<int32_t>((i * 17 + 5) % cfg.unpadded_vocab_size);
    }

    Inkling2Session sess_chunked(cfg);
    Array c1 = forward_prefill(
        model, sess_chunked, std::span<const int32_t>(tokens.data(), 16), vf::precision::exact, true);
    Array c2 = forward_prefill(
        model, sess_chunked, std::span<const int32_t>(tokens.data() + 16, 16), vf::precision::exact, true);
    Array logits_chunked = mx::concatenate({c1, c2}, 0);

    Inkling2Session sess_decode(cfg);
    std::vector<Array> dec_rows;
    dec_rows.reserve(tokens.size());
    for (size_t i = 0; i < tokens.size(); ++i) {
        std::vector<Inkling2Session*> sv = {&sess_decode};
        dec_rows.push_back(forward_decode_batch(
            model, sv, std::span<const int32_t>(&tokens[i], 1), vf::precision::exact));
    }
    Array logits_decode = mx::concatenate(dec_rows, 0);

    check(bits_equal(logits_chunked, logits_decode),
          "Chunked prefill exceeding SWA ring slack must match token-by-token decode at 0 ULP");
    const int32_t next_tok = 41;
    std::vector<Inkling2Session*> sc = {&sess_chunked};
    std::vector<Inkling2Session*> sd = {&sess_decode};
    check(bits_equal(forward_decode_batch(model, sc, {&next_tok, 1}, vf::precision::exact),
                     forward_decode_batch(model, sd, {&next_tok, 1}, vf::precision::exact)),
          "Next-token logits after chunked SWA wraparound prefill must match decode at 0 ULP");
    std::cout << "PASS: chunked_prefill_exceeding_swa_slack_matches_decode\n";
}

// 13. Visit 47 double-FIR-4 (R_out+6 / R_out+3) light-cone pruning + intermediate unembed skip:
//     single-chunk, boundary-straddling multi-chunk, 1024-chunked, MTP, full_logits bypass,
//     multi-lane cohort, and 16 subsequent decode steps must all match unpruned baseline at 0 ULP.
void test_visit47_light_cone_pruning_and_unembed_skip() {
    struct ScopedPruneEnv {
        explicit ScopedPruneEnv(const char* val) { ::setenv("VESPERFORGE_INKLING2_PRUNE_LAST_VISIT", val, 1); }
        ~ScopedPruneEnv() { ::unsetenv("VESPERFORGE_INKLING2_PRUNE_LAST_VISIT"); }
    };

    auto check_sconv_equal = [](const Inkling2Session& a, const Inkling2Session& b, int cid, const char* tag) {
        const auto& sa = a.sconv_state(cid);
        const auto& sb = b.sconv_state(cid);
        check(bits_equal(sa.k_conv, sb.k_conv), std::string(tag) + ": k_conv mismatch");
        check(bits_equal(sa.v_conv, sb.v_conv), std::string(tag) + ": v_conv mismatch");
        check(bits_equal(sa.attn_conv, sb.attn_conv), std::string(tag) + ": attn_conv mismatch");
        check(bits_equal(sa.mlp_conv, sb.mlp_conv), std::string(tag) + ": mlp_conv mismatch");
    };

    auto check_decode16 = [](const Inkling2Model& model, Inkling2Session& sa, Inkling2Session& sb,
                             int vocab, const char* tag) {
        for (int step = 0; step < 16; ++step) {
            const int32_t tok = (step * 13 + 7) % vocab;
            std::vector<Inkling2Session*> va = {&sa};
            std::vector<Inkling2Session*> vb = {&sb};
            Array la = forward_decode_batch(model, va, {&tok, 1}, vf::precision::exact);
            Array lb = forward_decode_batch(model, vb, {&tok, 1}, vf::precision::exact);
            check(bits_equal(la, lb), std::string(tag) + ": decode step " + std::to_string(step) + " mismatch");
        }
    };

    // 13a. No-MTP single-chunk (16 tokens -> 7/4 tail) + boundary sweep (tail = 1..7) + 1024-chunked.
    {
        Inkling2Config cfg = Inkling2Config::mini_synthetic();
        cfg.has_mtp = false;
        const Inkling2Model model = build_synthetic_model(cfg, 1301);
        const int last_cid = cfg.cache_id(cfg.num_hidden_layers - 1, 0);

        // Single-chunk S=16 pruned vs unpruned vs token-by-token decode.
        std::vector<int32_t> p16(16);
        for (size_t i = 0; i < p16.size(); ++i) p16[i] = static_cast<int32_t>((i * 19 + 3) % cfg.unpadded_vocab_size);
        Inkling2Session sp(cfg), su(cfg);
        Array lp(0.0f), lu(0.0f);
        {
            ScopedPruneEnv on("1");
            lp = forward_prefill(model, sp, p16, vf::precision::exact, false, 0);
        }
        {
            ScopedPruneEnv off("0");
            lu = forward_prefill(model, su, p16, vf::precision::exact, false, 0);
        }
        check(bits_equal(lp, lu), "Visit 47 single-chunk S=16 logits must match unpruned at 0 ULP");
        check_sconv_equal(sp, su, last_cid, "Visit 47 single-chunk S=16");
        check_decode16(model, sp, su, cfg.unpadded_vocab_size, "Visit 47 single-chunk S=16");

        // Boundary sweep: 12 + 12 + tail for tail in {1, 2, 3, 4, 5, 6, 7}.
        for (int tail : {1, 2, 3, 4, 5, 6, 7}) {
            std::vector<int32_t> tok(static_cast<size_t>(24 + tail));
            for (size_t i = 0; i < tok.size(); ++i) {
                tok[i] = static_cast<int32_t>((i * 23 + tail * 5 + 1) % cfg.unpadded_vocab_size);
            }
            Inkling2Session s_pruned(cfg), s_ref(cfg);
            Array l_pruned(0.0f), l_ref(0.0f);
            {
                ScopedPruneEnv on("1");
                Array i1 = forward_prefill(model, s_pruned, {tok.data(), 12}, vf::precision::exact, false, 12 + tail);
                Array i2 = forward_prefill(model, s_pruned, {tok.data() + 12, 12}, vf::precision::exact, false, tail);
                check(i1.shape(0) == 0 && i2.shape(0) == 0, "Intermediate chunks must skip unembed");
                l_pruned = forward_prefill(model, s_pruned, {tok.data() + 24, static_cast<size_t>(tail)},
                                           vf::precision::exact, false, 0);
            }
            {
                ScopedPruneEnv off("0");
                (void)forward_prefill(model, s_ref, {tok.data(), 12}, vf::precision::exact, false, 0);
                (void)forward_prefill(model, s_ref, {tok.data() + 12, 12}, vf::precision::exact, false, 0);
                l_ref = forward_prefill(model, s_ref, {tok.data() + 24, static_cast<size_t>(tail)},
                                        vf::precision::exact, false, 0);
            }
            check(bits_equal(l_pruned, l_ref), "Boundary-straddling multi-chunk logits must match at 0 ULP");
            check_sconv_equal(s_pruned, s_ref, last_cid, "Boundary-straddling multi-chunk");
            if (tail == 2 || tail == 4 || tail == 7) {
                check_decode16(model, s_pruned, s_ref, cfg.unpadded_vocab_size, "Boundary-straddling multi-chunk");
            }
        }

        // 1024-chunked multi-chunk prefill: 1024 + 1024 + 7 = 2055 tokens.
        std::vector<int32_t> p2055(2055);
        for (size_t i = 0; i < p2055.size(); ++i) {
            p2055[i] = static_cast<int32_t>((i * 29 + 11) % cfg.unpadded_vocab_size);
        }
        Inkling2Session s1024_p(cfg), s1024_u(cfg);
        Array l1024_p(0.0f), l1024_u(0.0f);
        {
            ScopedPruneEnv on("1");
            Array c1 = forward_prefill(model, s1024_p, {p2055.data(), 1024}, vf::precision::exact, false, 1031);
            Array c2 = forward_prefill(model, s1024_p, {p2055.data() + 1024, 1024}, vf::precision::exact, false, 7);
            check(c1.shape(0) == 0 && c2.shape(0) == 0, "1024-chunk intermediate chunks must skip unembed");
            l1024_p = forward_prefill(model, s1024_p, {p2055.data() + 2048, 7}, vf::precision::exact, false, 0);
        }
        {
            ScopedPruneEnv off("0");
            (void)forward_prefill(model, s1024_u, {p2055.data(), 1024}, vf::precision::exact, false, 0);
            (void)forward_prefill(model, s1024_u, {p2055.data() + 1024, 1024}, vf::precision::exact, false, 0);
            l1024_u = forward_prefill(model, s1024_u, {p2055.data() + 2048, 7}, vf::precision::exact, false, 0);
        }
        check(bits_equal(l1024_p, l1024_u), "1024-chunked pruned prefill logits must match unpruned at 0 ULP");
        check_sconv_equal(s1024_p, s1024_u, last_cid, "1024-chunked pruned prefill");
        check_decode16(model, s1024_p, s1024_u, cfg.unpadded_vocab_size, "1024-chunked pruned prefill");

        // full_logits=true bypasses pruning and unembed skip even when remaining_after > 0.
        Inkling2Session sf_p(cfg), sf_u(cfg);
        Array lf_p(0.0f), lf_u(0.0f);
        {
            ScopedPruneEnv on("1");
            lf_p = forward_prefill(model, sf_p, p16, vf::precision::exact, true, 100);
        }
        {
            ScopedPruneEnv off("0");
            lf_u = forward_prefill(model, sf_u, p16, vf::precision::exact, true, 0);
        }
        check(lf_p.shape(0) == 16 && bits_equal(lf_p, lf_u),
              "full_logits=true must bypass Visit 47 pruning and match unpruned at 0 ULP");

        // Multi-lane ragged cohort: lane 0 finishes (S=10, rem=0 -> 7/4 tail),
        // lane 1 continues (S=6, rem=10 -> 100% skipped), total_rows = 16 <= 16 for exact parity.
        Inkling2Session sc0(cfg), sc1(cfg), sr0(cfg), sr1(cfg);
        std::vector<int32_t> lane0_tok(p16.begin(), p16.begin() + 10);
        std::vector<int32_t> lane1_full(16);
        for (size_t i = 0; i < lane1_full.size(); ++i) {
            lane1_full[i] = static_cast<int32_t>((i * 31 + 2) % cfg.unpadded_vocab_size);
        }
        Array lc_batch(0.0f), lc1_end(0.0f), lr0(0.0f), lr1(0.0f);
        {
            ScopedPruneEnv on("1");
            std::vector<PrefillLane> lanes = {
                {&sc0, lane0_tok, 0},
                {&sc1, std::span<const int32_t>(lane1_full.data(), 6), 10},
            };
            lc_batch = forward_prefill_cohort(model, lanes, vf::precision::exact, false);
            lc1_end = forward_prefill(model, sc1, {lane1_full.data() + 6, 10}, vf::precision::exact, false, 0);
        }
        {
            ScopedPruneEnv off("0");
            lr0 = forward_prefill(model, sr0, lane0_tok, vf::precision::exact, false, 0);
            (void)forward_prefill(model, sr1, {lane1_full.data(), 6}, vf::precision::exact, false, 0);
            lr1 = forward_prefill(model, sr1, {lane1_full.data() + 6, 10}, vf::precision::exact, false, 0);
        }
        check(bits_equal(mx::slice(lc_batch, {0, 0}, {1, cfg.unpadded_vocab_size}), lr0),
              "Ragged cohort finished lane logits must match at 0 ULP");
        check(bits_equal(lc1_end, lr1), "Ragged cohort continued lane logits must match at 0 ULP");
        check_sconv_equal(sc0, sr0, last_cid, "Ragged cohort lane 0");
        check_sconv_equal(sc1, sr1, last_cid, "Ragged cohort lane 1");
    }

    // 13b. With MTP enabled: 1024 + 7 chunked prefill preserves 0-ULP logits, sconv, mtp_kv, and 16-step decode.
    {
        Inkling2Config cfg = Inkling2Config::mini_synthetic();
        cfg.has_mtp = true;
        const Inkling2Model model = build_synthetic_model(cfg, 1302);
        const int last_cid = cfg.cache_id(cfg.num_hidden_layers - 1, 0);
        std::vector<int32_t> p1031(1031);
        for (size_t i = 0; i < p1031.size(); ++i) {
            p1031[i] = static_cast<int32_t>((i * 37 + 9) % cfg.unpadded_vocab_size);
        }
        Inkling2Session sm_p(cfg), sm_u(cfg);
        Array lm_p(0.0f), lm_u(0.0f);
        {
            ScopedPruneEnv on("1");
            Array c1 = forward_prefill(model, sm_p, {p1031.data(), 1024}, vf::precision::exact, false, 7);
            check(c1.shape(0) == 0, "MTP intermediate chunk must skip unembed");
            lm_p = forward_prefill(model, sm_p, {p1031.data() + 1024, 7}, vf::precision::exact, false, 0);
        }
        {
            ScopedPruneEnv off("0");
            (void)forward_prefill(model, sm_u, {p1031.data(), 1024}, vf::precision::exact, false, 0);
            lm_u = forward_prefill(model, sm_u, {p1031.data() + 1024, 7}, vf::precision::exact, false, 0);
        }
        check(bits_equal(lm_p, lm_u), "MTP 1024-chunked logits must match unpruned at 0 ULP");
        check_sconv_equal(sm_p, sm_u, last_cid, "MTP 1024-chunked");
        for (int ml = 0; ml < cfg.mtp_num_layers; ++ml) {
            const auto& ka = sm_p.mtp_kv(ml);
            const auto& kb = sm_u.mtp_kv(ml);
            check(ka.length() == kb.length(), "MTP KV length mismatch");
            if (ka.is_global) {
                auto [k_a, v_a] = ka.global_pool.read_all(ka.length());
                auto [k_b, v_b] = kb.global_pool.read_all(kb.length());
                check(bits_equal(k_a, k_b) && bits_equal(v_a, v_b), "MTP global KV mismatch");
            } else {
                check(bits_equal(ka.swa_ring.raw_k(), kb.swa_ring.raw_k()) &&
                      bits_equal(ka.swa_ring.raw_v(), kb.swa_ring.raw_v()),
                      "MTP SWA KV ring mismatch");
            }
        }
        auto dp = forward_mtp_propose(model, sm_p, 17, vf::precision::exact);
        auto du = forward_mtp_propose(model, sm_u, 17, vf::precision::exact);
        check(dp.draft_tokens == du.draft_tokens, "MTP draft tokens must match at 0 ULP");
        check_decode16(model, sm_p, sm_u, cfg.unpadded_vocab_size, "MTP 1024-chunked");
    }

    std::cout << "PASS: visit47_light_cone_pruning_and_unembed_skip\n";
}

void test_dspark_long_context_cap_and_explicit_disable() {
    for (int width : {1, 2, 3, 4}) {
        check(inkling2_dspark_pos_cap(0, width) == 7, "short context must keep full R=7");
        check(inkling2_dspark_pos_cap(kInkling2DsparkLongContextPos - 1, width) == 7,
              "position below 256K must keep full R=7");
        check(inkling2_dspark_pos_cap(kInkling2DsparkLongContextPos, width) == 2,
              "256K threshold must cap SIMT drafts at R=2");
        check(inkling2_dspark_pos_cap(1000000, width) == 2,
              "1M position must cap SIMT drafts at R=2");
        // The NAX remote attention keeps T = R + 1 in one 16-row tile and the cohort in 16 rows.
        const int expected_nax = width == 4 ? 3 : 4;
        for (int position : {0, kInkling2DsparkLongContextPos - 1}) {
            check(inkling2_dspark_pos_cap(position, width, true) == 7, "NAX must keep full R=7 below 256K");
            check(inkling2_dspark_pos_cap(position, width, false) == 7, "SIMT must keep full R=7 below 256K");
        }
        for (int position : {kInkling2DsparkLongContextPos, 1000000}) {
            check(inkling2_dspark_pos_cap(position, width, true) == expected_nax,
                  "NAX long-context draft cap must be 4 rows, or 3 at four lanes");
            check(inkling2_dspark_pos_cap(position, width, false) == 2,
                  "SIMT long-context draft cap must be R=2");
            check(width * (inkling2_dspark_pos_cap(position, width, true) + 1) <= 16,
                  "NAX verify cohort must stay within 16 rows");
            const int expected_rot4 = std::min(7, 16 / width - 1);
            check(inkling2_dspark_pos_cap(position, width, false, true) == expected_rot4,
                  "rot4 NAX long-context draft cap must unlock R=7 at W=1,2 and R=3 at W=4");
            check(inkling2_dspark_pos_cap(position, width, true, true) == expected_rot4,
                  "rot4 NAX long-context draft cap must take precedence over BF16 NAX cap");
        }
    }
    check(inkling2_dspark_pos_cap(kInkling2DsparkLongContextPos, 1, false, true) == 7,
          "rot4 NAX W=1 at 256K must allow R=7");
    check(inkling2_dspark_pos_cap(kInkling2DsparkLongContextPos, 2, false, true) == 7,
          "rot4 NAX W=2 at 256K must allow R=7");
    check(inkling2_dspark_pos_cap(kInkling2DsparkLongContextPos, 4, false, true) == 3,
          "rot4 NAX W=4 at 256K must cap at R=3");

    auto cfg = Inkling2Config::mini_synthetic();
    cfg.max_position_embeddings = kInkling2DsparkLongContextPos + 16;
    const auto model = build_synthetic_model(cfg, 177);
    check(model.mtp.has_value(), "synthetic fixture requires a DSpark head");

    Inkling2Session active(cfg);
    Inkling2Session long_prompt(cfg);
    Inkling2Session disabled(cfg);
    const int32_t prefix[] = {4, 9};
    const int32_t last[] = {16};
    const int remaining = kInkling2DsparkLongContextPos - static_cast<int>(std::size(prefix));
    const auto saved = disabled.capture_step_mark();
    disabled.disable_dspark();
    const std::array prefill{
        PrefillLane{&active, prefix, remaining - 1},
        PrefillLane{&long_prompt, prefix, remaining},
        PrefillLane{&disabled, prefix, remaining},
    };
    (void)forward_prefill_cohort(model, prefill);
    check(!active.dspark_disabled() && !active.has_last_target_hiddens() && active.mtp_kv(0).length() == 2,
          "intermediate pruned chunk skips last_target_hiddens while advancing DSpark KV length");
    check(!long_prompt.dspark_disabled() && !long_prompt.has_last_target_hiddens() &&
              long_prompt.mtp_kv(0).length() == 2,
          "long prompt keeps DSpark enabled across pruned intermediate chunk");
    check(disabled.dspark_disabled() && !disabled.has_last_target_hiddens(),
          "explicit disable_dspark skips DSpark context");
    check(disabled.mtp_kv(0).length() == 0, "explicit disable_dspark adds no DSpark KV");

    const auto active_logits = forward_prefill(model, active, last);
    const auto long_logits = forward_prefill(model, long_prompt, last);
    const auto disabled_logits = forward_prefill(model, disabled, last);
    check(active.has_last_target_hiddens() && long_prompt.has_last_target_hiddens() &&
              !disabled.has_last_target_hiddens(),
          "final prefill chunk populates last_target_hiddens for DSpark-enabled lanes");
    check(bits_equal(active_logits, long_logits) && bits_equal(active_logits, disabled_logits),
          "DSpark eligibility must preserve target logits at 0 ULP");
    std::vector<Inkling2Session*> short_lane{&active};
    std::vector<Inkling2Session*> disabled_lane{&disabled};
    const auto short_decode = forward_decode_batch(model, short_lane, last);
    const auto disabled_decode = forward_decode_batch(model, disabled_lane, last);
    check(bits_equal(short_decode, disabled_decode) && !disabled.has_last_target_hiddens(),
          "ordinary decode preserves target logits without capturing DSpark state");

    disabled.restore_step_mark(saved);
    check(!disabled.dspark_disabled() && disabled.position() == 0, "rollback restores DSpark state");
    disabled.disable_dspark();
    disabled.reset();
    (void)forward_prefill(model, disabled, prefix);
    check(!disabled.dspark_disabled() && disabled.has_last_target_hiddens(), "reset restores DSpark eligibility");
}

void test_mtp_verify_batch_mixed_widths_and_parity() {
    Inkling2Config cfg = Inkling2Config::mini_synthetic();
    cfg.has_mtp = true;
    const Inkling2Model model = build_synthetic_model(cfg, 1401);
    const int vocab = cfg.unpadded_vocab_size;

    const auto make_prompt = [vocab](int seed, int len) {
        std::vector<int32_t> out(static_cast<size_t>(len));
        for (int i = 0; i < len; ++i) {
            out[static_cast<size_t>(i)] = (seed + i * 5) % vocab;
        }
        return out;
    };
    const auto truth_chain = [&](const std::vector<int32_t>& prompt, int32_t first_tok, int steps) {
        std::vector<int32_t> seq{first_tok};
        Inkling2Session probe(cfg);
        (void)forward_prefill(model, probe, prompt);
        int32_t cur = first_tok;
        for (int s = 0; s < steps; ++s) {
            std::vector<Inkling2Session*> one{&probe};
            Array logits = forward_decode_batch(model, one, {&cur, 1});
            Array arg = mx::argmax(logits, -1);
            mx::eval(arg);
            cur = static_cast<int32_t>(arg.data<uint32_t>()[0]);
            seq.push_back(cur);
        }
        return seq;
    };
    const auto check_mtp_parity = [&](const Inkling2Session& a, const Inkling2Session& b,
                                      int32_t cur, const char* tag) {
        check(a.has_last_target_hiddens() == b.has_last_target_hiddens(),
              std::string(tag) + " has_last_target_hiddens mismatch");
        if (a.has_last_target_hiddens()) {
            const auto& ha = a.last_target_hiddens();
            const auto& hb = b.last_target_hiddens();
            check(ha.size() == hb.size(), std::string(tag) + " last_target_hiddens count mismatch");
            for (size_t t = 0; t < ha.size(); ++t) {
                check(bits_equal(ha[t], hb[t]), std::string(tag) + " last_target_hiddens mismatch");
            }
            for (int ml = 0; ml < cfg.mtp_num_layers; ++ml) {
                const auto& ka = a.mtp_kv(ml);
                const auto& kb = b.mtp_kv(ml);
                check(ka.length() == kb.length(), std::string(tag) + " mtp_kv length mismatch");
                if (ka.is_global) {
                    auto [k_a, v_a] = ka.global_pool.read_all(ka.length());
                    auto [k_b, v_b] = kb.global_pool.read_all(kb.length());
                    check(bits_equal(k_a, k_b) && bits_equal(v_a, v_b),
                          std::string(tag) + " mtp global KV mismatch");
                } else {
                    check(bits_equal(ka.swa_ring.raw_k(), kb.swa_ring.raw_k()) &&
                          bits_equal(ka.swa_ring.raw_v(), kb.swa_ring.raw_v()),
                          std::string(tag) + " mtp SWA KV mismatch");
                }
            }
            auto da = forward_mtp_propose(model, a, cur, vf::precision::exact);
            auto db = forward_mtp_propose(model, b, cur, vf::precision::exact);
            check(da.draft_tokens == db.draft_tokens, std::string(tag) + " post-verify propose mismatch");
        }
    };

    // 1. W=4 mixed widths: lane 0 = 1 token (plain), lane 1 = 4 tokens with kept == 2 (< hist=3),
    // lane 2 = 4 tokens with kept == 3 (3 <= kept < seq_len), lane 3 = 3 tokens with stop token hit.
    {
        const std::array<std::vector<int32_t>, 4> prompts = {{
            make_prompt(3, 7),
            make_prompt(5, 13),
            make_prompt(2, 19),
            make_prompt(1, 25),
        }};
        std::vector<Inkling2Session> batch_sess;
        std::vector<Inkling2Session> serial_sess;
        std::array<int32_t, 4> next_tok{};
        for (int i = 0; i < 4; ++i) {
            batch_sess.emplace_back(cfg);
            serial_sess.emplace_back(cfg);
            Array lb = forward_prefill(model, batch_sess.back(), prompts[static_cast<size_t>(i)]);
            Array ls = forward_prefill(model, serial_sess.back(), prompts[static_cast<size_t>(i)]);
            check(bits_equal(lb, ls), "prefill parity before mtp_verify_batch");
            Array arg = mx::argmax(ls, -1);
            mx::eval(arg);
            next_tok[static_cast<size_t>(i)] = static_cast<int32_t>(arg.data<uint32_t>()[0]);
        }

        const auto lane0_tokens = std::vector<int32_t>{next_tok[0]};
        auto lane1_tokens = truth_chain(prompts[1], next_tok[1], 3);
        lane1_tokens[2] = (lane1_tokens[2] + 1) % vocab;  // accepts draft 0 -> kept == 2 (< hist=3)
        auto lane2_tokens = truth_chain(prompts[2], next_tok[2], 3);
        lane2_tokens[3] = (lane2_tokens[3] + 1) % vocab;  // accepts drafts 0..1 -> kept == 3 (< seq_len=4)
        const auto lane3_truth = truth_chain(prompts[3], next_tok[3], 2);
        const std::vector<int32_t> lane3_tokens{
            next_tok[3],
            lane3_truth[1],
            (lane3_truth[2] + 1) % vocab,
        };
        const std::vector<uint32_t> empty_stops;
        const std::vector<uint32_t> lane3_stops{static_cast<uint32_t>(lane3_truth[1])};
        const std::array<std::span<const uint32_t>, 4> per_lane_stops = {
            empty_stops, empty_stops, empty_stops, lane3_stops,
        };

        const std::array<PrefillLane, 4> batch_lanes = {{
            {&batch_sess[0], lane0_tokens},
            {&batch_sess[1], lane1_tokens},
            {&batch_sess[2], lane2_tokens},
            {&batch_sess[3], lane3_tokens},
        }};
        const auto batch_res = forward_mtp_verify_batch(
            model, batch_lanes, vf::precision::exact, {}, per_lane_stops);
        check(batch_res.size() == 4, "batch verify must return 4 results");

        {
            std::vector<Inkling2Session*> one{&serial_sess[0]};
            Array l0 = forward_decode_batch(model, one, lane0_tokens);
            Array a0 = mx::argmax(l0, -1);
            mx::eval(a0);
            check(batch_res[0].emitted.size() == 1 &&
                  batch_res[0].emitted[0] == static_cast<int32_t>(a0.data<uint32_t>()[0]),
                  "lane 0 single-token emitted mismatch");
        }
        const auto s1 = forward_mtp_verify(model, serial_sess[1], lane1_tokens);
        const auto s2 = forward_mtp_verify(model, serial_sess[2], lane2_tokens);
        const auto s3 = forward_mtp_verify(model, serial_sess[3], lane3_tokens, vf::precision::exact, lane3_stops);
        check(batch_res[1].emitted == s1.emitted && batch_res[1].kept_inputs == 2,
              "lane 1 partial-accept kept==2 mismatch vs W=1");
        check(batch_res[2].emitted == s2.emitted && batch_res[2].kept_inputs == 3,
              "lane 2 partial-accept kept==3 mismatch vs W=1");
        check(batch_res[3].emitted == s3.emitted && batch_res[3].accepted_drafts == 0,
              "lane 3 stop-token verify mismatch vs W=1");

        for (int i = 0; i < 4; ++i) {
            check(batch_sess[static_cast<size_t>(i)].position() == serial_sess[static_cast<size_t>(i)].position(),
                  "post-verify position mismatch");
            int32_t cur = batch_res[static_cast<size_t>(i)].emitted.back();
            check_mtp_parity(batch_sess[static_cast<size_t>(i)], serial_sess[static_cast<size_t>(i)], cur, "w4");
            for (int step = 0; step < 4; ++step) {
                std::vector<Inkling2Session*> lb{&batch_sess[static_cast<size_t>(i)]};
                std::vector<Inkling2Session*> ls{&serial_sess[static_cast<size_t>(i)]};
                Array out_b = forward_decode_batch(model, lb, {&cur, 1});
                Array out_s = forward_decode_batch(model, ls, {&cur, 1});
                check(bits_equal(out_b, out_s), "post-verify decode logits must match W=1 at 0 ULP");
                Array arg = mx::argmax(out_s, -1);
                mx::eval(arg);
                cur = static_cast<int32_t>(arg.data<uint32_t>()[0]);
            }
        }
    }

    // 2. W=2 upper bound (8 + 8 = 16 rows) + >16 rejection + duplicate session rejection.
    {
        const auto p0 = make_prompt(7, 11);
        const auto p1 = make_prompt(13, 15);
        Inkling2Session b0(cfg), b1(cfg), s0(cfg), s1(cfg);
        Array l0 = forward_prefill(model, b0, p0);
        (void)forward_prefill(model, s0, p0);
        Array l1 = forward_prefill(model, b1, p1);
        (void)forward_prefill(model, s1, p1);
        Array a0 = mx::argmax(l0, -1);
        Array a1 = mx::argmax(l1, -1);
        mx::eval({a0, a1});
        auto t0 = truth_chain(p0, static_cast<int32_t>(a0.data<uint32_t>()[0]), 7);
        auto t1 = truth_chain(p1, static_cast<int32_t>(a1.data<uint32_t>()[0]), 7);
        t1[5] = (t1[5] + 1) % vocab;  // partial reject at kept == 5 out of 8

        const std::array<PrefillLane, 2> w2_lanes = {{{&b0, t0}, {&b1, t1}}};
        const auto bres = forward_mtp_verify_batch(model, w2_lanes);
        const auto r0 = forward_mtp_verify(model, s0, t0);
        const auto r1 = forward_mtp_verify(model, s1, t1);
        check(bres[0].emitted == r0.emitted && bres[0].kept_inputs == 8, "W=2 8+8 full accept mismatch");
        check(bres[1].emitted == r1.emitted && bres[1].kept_inputs == 5, "W=2 8+8 partial accept mismatch");
        check_mtp_parity(b0, s0, bres[0].emitted.back(), "w2-0");
        check_mtp_parity(b1, s1, bres[1].emitted.back(), "w2-1");

        std::vector<int32_t> nine(9, 1);
        bool over16_threw = false;
        try {
            const std::array<PrefillLane, 2> over16 = {{{&b0, nine}, {&b1, t1}}};
            (void)forward_mtp_verify_batch(model, over16);
        } catch (const std::invalid_argument&) {
            over16_threw = true;
        }
        check(over16_threw, "total_rows > 16 in mtp_verify_batch must throw");

        bool dup_threw = false;
        try {
            const std::array<PrefillLane, 2> dup = {{{&b0, {t0.data(), 1}}, {&b0, {t0.data(), 1}}}};
            (void)forward_mtp_verify_batch(model, dup);
        } catch (const std::invalid_argument&) {
            dup_threw = true;
        }
        check(dup_threw, "duplicate session in mtp_verify_batch must throw");
    }

    // 3. Mixed batch with one explicitly dspark_disabled() lane preserves 0-ULP and keeps MTP untouched.
    {
        auto long_cfg = cfg;
        long_cfg.max_position_embeddings = kInkling2DsparkLongContextPos + 16;
        const auto long_model = build_synthetic_model(long_cfg, 1402);
        Inkling2Session enabled_b(long_cfg), disabled_b(long_cfg);
        Inkling2Session enabled_s(long_cfg), disabled_s(long_cfg);
        disabled_b.disable_dspark();
        disabled_s.disable_dspark();
        const int32_t prefix[] = {4, 9};
        (void)forward_prefill(long_model, enabled_b, prefix);
        (void)forward_prefill(long_model, enabled_s, prefix);
        (void)forward_prefill(long_model, disabled_b, prefix);
        (void)forward_prefill(long_model, disabled_s, prefix);
        check(!enabled_b.dspark_disabled() && disabled_b.dspark_disabled(), "expected mixed DSpark eligibility");

        const int32_t e_toks[] = {11, 12, 13};
        const int32_t d_toks[] = {14};
        const std::array<PrefillLane, 2> mixed = {{{&enabled_b, e_toks}, {&disabled_b, d_toks}}};
        const auto bres = forward_mtp_verify_batch(long_model, mixed);
        const auto s_en = forward_mtp_verify(long_model, enabled_s, e_toks);
        std::vector<Inkling2Session*> s_dis_one{&disabled_s};
        Array dis_logits = forward_decode_batch(long_model, s_dis_one, d_toks);
        Array dis_arg = mx::argmax(dis_logits, -1);
        mx::eval(dis_arg);
        check(bres[0].emitted == s_en.emitted, "mixed-disabled enabled lane mismatch");
        check(bres[1].emitted.size() == 1 &&
              bres[1].emitted[0] == static_cast<int32_t>(dis_arg.data<uint32_t>()[0]),
              "mixed-disabled disabled lane mismatch");
        check(disabled_b.dspark_disabled() && !disabled_b.has_last_target_hiddens() &&
              disabled_b.mtp_kv(0).length() == 0,
              "disabled lane must not populate MTP state during batch verify");
    }

    // 4. Non-finite logits roll back every lane's StepMark (position, KV lengths, SConv states).
    {
        Inkling2Model bad_model = build_synthetic_model(cfg, 1403);
        bad_model.norm = mx::full(
            bad_model.norm.shape(), std::numeric_limits<float>::quiet_NaN(), bad_model.norm.dtype());
        mx::eval(bad_model.norm);
        Inkling2Session l0(cfg), l1(cfg);
        (void)forward_prefill(model, l0, make_prompt(4, 9));
        (void)forward_prefill(model, l1, make_prompt(8, 12));
        const int pos0 = l0.position();
        const int pos1 = l1.position();
        const auto snap0 = l0.capture_step_mark();
        const auto snap1 = l1.capture_step_mark();
        const int32_t t0[] = {1, 2, 3};
        const int32_t t1[] = {4, 5, 6};
        bool nonfinite_threw = false;
        try {
            const std::array<PrefillLane, 2> lanes = {{{&l0, t0}, {&l1, t1}}};
            (void)forward_mtp_verify_batch(bad_model, lanes);
        } catch (const std::runtime_error&) {
            nonfinite_threw = true;
        }
        check(nonfinite_threw, "non-finite batch verify logits must throw");
        check(l0.position() == pos0 && l1.position() == pos1, "non-finite rollback must restore positions");
        for (int cid = 0; cid < cfg.num_visits(); ++cid) {
            check(l0.kv_slot(cid).length() == pos0 && l1.kv_slot(cid).length() == pos1,
                  "non-finite rollback must restore KV lengths");
            check(bits_equal(l0.sconv_state(cid).k_conv, snap0.sconv_states[cid].k_conv) &&
                  bits_equal(l1.sconv_state(cid).mlp_conv, snap1.sconv_states[cid].mlp_conv),
                  "non-finite rollback must restore SConv states");
        }
    }

    std::cout << "PASS: mtp_verify_batch_mixed_widths_and_parity\n";
}

// 17. dense_linear_exact_metal dispatch, 0-ULP parity across K/dtype/offset views, and qNaN pool reuse.
void test_dense_linear_exact_9_to_32_zero_ulp() {
    // True odd N=97 locks the RPS=2 r=1 tail guard across ragged and production K reduction chains.
    constexpr int odd_n = 97;
    const struct Case {
        int m_rows;
        uint64_t expected_wide_calls;
    } cases[] = {
        {4, 0},
        {7, 0},
        {8, 0},
        {9, 1},
        {16, 1},
        {17, 1},
        {28, 2},
        {32, 2},
        {36, 2},
    };
    for (int k_in : {128, 644, 2304}) {
        Array w = mx::astype(
            mx::random::normal({odd_n, k_in}, mx::float32, 0.0f, 0.25f, mx::random::key(1701 + k_in)),
            mx::bfloat16);
        mx::eval(w);
        for (const auto& c : cases) {
            Array x = mx::astype(
                mx::random::normal({c.m_rows, k_in}, mx::float32, 0.0f, 0.25f,
                                   mx::random::key(1710 + k_in + c.m_rows)),
                mx::bfloat16);
            mx::eval(x);
            for (mx::Dtype out_dt : {mx::bfloat16, mx::float32}) {
                const uint64_t before = dense_linear_wide_calls;
                Array batched = c.m_rows <= 32
                    ? linear_project(x, w, true, out_dt)
                    : dense_linear_exact_metal(x, w, out_dt);
                const uint64_t delta = dense_linear_wide_calls - before;
                check(delta == c.expected_wide_calls,
                      "dense_linear_wide_calls mismatch for k_in=" + std::to_string(k_in) +
                          " m_rows=" + std::to_string(c.m_rows) +
                          ": expected " + std::to_string(c.expected_wide_calls) +
                          ", got " + std::to_string(delta));
                std::vector<Array> rows;
                rows.reserve(static_cast<size_t>(c.m_rows));
                for (int r = 0; r < c.m_rows; ++r) {
                    rows.push_back(dense_linear_exact_metal(mx::slice(x, {r, 0}, {r + 1, k_in}), w, out_dt));
                }
                Array serial = mx::concatenate(std::move(rows), 0);
                check(bits_equal(batched, serial),
                      "dense_linear_exact_metal k_in=" + std::to_string(k_in) +
                          " m_rows=" + std::to_string(c.m_rows) + " must match m_rows=1 at 0 ULP");
            }
        }
    }

    // Non-vector K=130 (K % 4 != 0) must stay on the scalar fallback with zero wide calls.
    {
        constexpr int k_scalar = 130;
        Array w_scalar = mx::astype(
            mx::random::normal({odd_n, k_scalar}, mx::float32, 0.0f, 0.25f, mx::random::key(1730)),
            mx::bfloat16);
        mx::eval(w_scalar);
        for (int m_rows : {16, 28}) {
            Array x_scalar = mx::astype(
                mx::random::normal({m_rows, k_scalar}, mx::float32, 0.0f, 0.25f, mx::random::key(1731 + m_rows)),
                mx::bfloat16);
            mx::eval(x_scalar);
            const uint64_t before = dense_linear_wide_calls;
            Array batched = dense_linear_exact_metal(x_scalar, w_scalar, mx::float32);
            check(dense_linear_wide_calls - before == 0,
                  "non-vector K=130 must not dispatch to wide kernel");
            std::vector<Array> rows;
            rows.reserve(static_cast<size_t>(m_rows));
            for (int r = 0; r < m_rows; ++r) {
                rows.push_back(dense_linear_exact_metal(
                    mx::slice(x_scalar, {r, 0}, {r + 1, k_scalar}), w_scalar, mx::float32));
            }
            Array serial = mx::concatenate(std::move(rows), 0);
            check(bits_equal(batched, serial),
                  "non-vector K=130 m_rows=" + std::to_string(m_rows) + " must match m_rows=1 at 0 ULP");
        }
    }

    // FP32 and mixed BF16/FP32 input and weight dtypes at ragged K=644 and odd N=97.
    {
        constexpr int k_mix = 644;
        const std::pair<mx::Dtype, mx::Dtype> dtype_pairs[] = {
            {mx::float32, mx::float32},
            {mx::bfloat16, mx::float32},
            {mx::float32, mx::bfloat16},
        };
        for (const auto& [x_dt, w_dt] : dtype_pairs) {
            Array x_mix = mx::astype(
                mx::random::normal({16, k_mix}, mx::float32, 0.0f, 0.25f, mx::random::key(1740)),
                x_dt);
            Array w_mix = mx::astype(
                mx::random::normal({odd_n, k_mix}, mx::float32, 0.0f, 0.25f, mx::random::key(1741)),
                w_dt);
            mx::eval(x_mix, w_mix);
            for (mx::Dtype out_dt : {mx::bfloat16, mx::float32}) {
                const uint64_t before = dense_linear_wide_calls;
                Array batched = dense_linear_exact_metal(x_mix, w_mix, out_dt);
                check(dense_linear_wide_calls - before == 1,
                      "mixed dtype R=16 must hit wide kernel once");
                std::vector<Array> rows;
                rows.reserve(16);
                for (int r = 0; r < 16; ++r) {
                    rows.push_back(dense_linear_exact_metal(
                        mx::slice(x_mix, {r, 0}, {r + 1, k_mix}), w_mix, out_dt));
                }
                Array serial = mx::concatenate(std::move(rows), 0);
                check(bits_equal(batched, serial),
                      "mixed dtype R=16 must match m_rows=1 at 0 ULP");
            }
        }
    }

    // Element-offset 1..3 row-contiguous views (eager and lazy) for both x and w.
    {
        constexpr int m_off = 12;
        constexpr int k_off = 132;
        for (mx::Dtype dt : {mx::bfloat16, mx::float32}) {
            Array x_pool = mx::astype(
                mx::random::normal({m_off * k_off + 3}, mx::float32, 0.0f, 0.25f, mx::random::key(1745)),
                dt);
            Array w_pool = mx::astype(
                mx::random::normal({odd_n * k_off + 3}, mx::float32, 0.0f, 0.25f, mx::random::key(1746)),
                dt);
            mx::eval(x_pool, w_pool);
            for (int off : {1, 2, 3}) {
                for (bool eager : {true, false}) {
                    Array x_view = mx::reshape(
                        mx::slice(x_pool, {off}, {off + m_off * k_off}), {m_off, k_off});
                    Array w_view = mx::reshape(
                        mx::slice(w_pool, {off}, {off + odd_n * k_off}), {odd_n, k_off});
                    if (eager) {
                        mx::eval(x_view, w_view);
                    }
                    check(x_view.flags().row_contiguous && w_view.flags().row_contiguous,
                          "element-offset slice view must stay row-contiguous");
                    const uint64_t before = dense_linear_wide_calls;
                    Array batched = dense_linear_exact_metal(x_view, w_view, mx::float32);
                    check(dense_linear_wide_calls - before == 1,
                          "element-offset view R=12 must hit wide kernel once");
                    std::vector<Array> rows;
                    rows.reserve(m_off);
                    for (int r = 0; r < m_off; ++r) {
                        rows.push_back(dense_linear_exact_metal(
                            mx::slice(x_view, {r, 0}, {r + 1, k_off}), w_view, mx::float32));
                    }
                    Array serial = mx::concatenate(std::move(rows), 0);
                    check(bits_equal(batched, serial),
                          "element-offset view off=" + std::to_string(off) + " must match m_rows=1 at 0 ULP");
                }
            }
        }
    }

    // Tail vocabulary N=200058 (N % 8 == 2) with verified qNaN buffer pool reuse.
    constexpr int tail_vocab = 200058;
    constexpr int k_vocab = 128;
    Array w_vocab = mx::astype(
        mx::random::normal({tail_vocab, k_vocab}, mx::float32, 0.0f, 0.1f, mx::random::key(1750)),
        mx::bfloat16);
    Array x16 = mx::astype(
        mx::random::normal({16, k_vocab}, mx::float32, 0.0f, 0.25f, mx::random::key(1751)),
        mx::bfloat16);
    mx::eval(w_vocab, x16);
    mx::synchronize();

    for (mx::Dtype out_dt : {mx::bfloat16, mx::float32}) {
        std::vector<uintptr_t> poisoned_addrs;
        {
            std::vector<Array> poison;
            poison.reserve(4);
            for (int i = 0; i < 4; ++i) {
                Array buf = mx::full({16, tail_vocab}, std::numeric_limits<float>::quiet_NaN(), out_dt);
                mx::eval(buf);
                poisoned_addrs.push_back(reinterpret_cast<uintptr_t>(buf.data<void>()));
                poison.push_back(std::move(buf));
            }
            mx::synchronize();
        }
        const uint64_t before = dense_linear_wide_calls;
        Array out = dense_linear_exact_metal(x16, w_vocab, out_dt);
        mx::eval(out);
        mx::synchronize();
        check(dense_linear_wide_calls - before == 1,
              "tail_vocab R=16 must hit wide kernel once");
        const uintptr_t out_addr = reinterpret_cast<uintptr_t>(out.data<void>());
        const bool reused = std::find(poisoned_addrs.begin(), poisoned_addrs.end(), out_addr) !=
                            poisoned_addrs.end();
        check(reused, "tail_vocab qNaN test must reuse a poisoned allocator buffer");
        Array finite = mx::all(mx::isfinite(out));
        mx::eval(finite);
        check(finite.item<bool>(), "tail_vocab wide output must remain finite on recycled qNaN buffer");

        std::vector<Array> serial_rows;
        serial_rows.reserve(16);
        for (int r = 0; r < 16; ++r) {
            serial_rows.push_back(dense_linear_exact_metal(mx::slice(x16, {r, 0}, {r + 1, k_vocab}), w_vocab, out_dt));
        }
        Array serial = mx::concatenate(std::move(serial_rows), 0);
        check(bits_equal(out, serial),
              "tail_vocab N=200058 R=16 wide output must match m_rows=1 at 0 ULP");
    }
    std::cout << "PASS: dense_linear_exact_9_to_32_zero_ulp\n";
}

// 18. Batched DSpark proposal (W = 2..4, mixed draft_limit, distinct positions) and
//     batched Markov fused argmax (vector + scalar rank, tie-breaking) must match serial at 0 ULP.
void test_mtp_propose_batch_zero_ulp() {
    // 18a. Direct batched Markov fused argmax parity (vector rank=32 and scalar rank=30, ties).
    for (int rank : {32, 30}) {
        const int vocab = 520;
        Array fold_w = mx::astype(
            mx::random::normal({vocab, rank}, mx::float32, 0.0f, 0.2f, mx::random::key(1800 + rank)),
            mx::bfloat16);
        Array fold_b = mx::random::normal({vocab}, mx::float32, 0.0f, 0.2f, mx::random::key(1810 + rank));
        mx::eval({fold_w, fold_b});
        for (int w_lanes : {2, 3, 4}) {
            Array base_k = mx::random::normal(
                {w_lanes, vocab}, mx::float32, 0.0f, 0.5f, mx::random::key(1820 + rank + w_lanes));
            Array latent = mx::astype(
                mx::random::normal({w_lanes, rank}, mx::float32, 0.0f, 0.5f,
                                   mx::random::key(1830 + rank + w_lanes)),
                mx::bfloat16);
            mx::eval({base_k, latent});
            Array batched = inkling2_markov_fused_argmax_metal(base_k, fold_b, latent, fold_w);
            mx::eval(batched);
            const int32_t* bp = batched.data<int32_t>();
            for (int i = 0; i < w_lanes; ++i) {
                Array b1 = mx::slice(base_k, {i, 0}, {i + 1, vocab});
                Array l1 = mx::slice(latent, {i, 0}, {i + 1, rank});
                Array single = inkling2_markov_fused_argmax_metal(b1, fold_b, l1, fold_w);
                mx::eval(single);
                check(bp[i] == single.data<int32_t>()[0],
                      "batched Markov fused argmax mismatch for rank=" + std::to_string(rank) +
                          " W=" + std::to_string(w_lanes) + " lane=" + std::to_string(i));
            }
        }
    }

    // Deterministic tie-breaking across simdgroups, blocks, and pass2 reduction: lowest ID wins.
    {
        const int vocab = 1280;
        const int rank = 32;
        Array fold_w = mx::zeros({vocab, rank}, mx::bfloat16);
        Array fold_b = mx::zeros({vocab}, mx::float32);
        Array latent = mx::zeros({4, rank}, mx::bfloat16);
        std::vector<float> base_host(static_cast<size_t>(4 * vocab), -1.0f);
        // Lane 0: tie within the same block across simdgroups (sg=0 vs sg=3) and later block.
        base_host[0 * vocab + 0] = 7.5f;
        base_host[0 * vocab + 3] = 7.5f;
        base_host[0 * vocab + 1024] = 7.5f;
        // Lane 1: tie across multiple blocks in pass2 (block 1 vs block 255 vs wrapped v).
        base_host[1 * vocab + 7] = 9.25f;
        base_host[1 * vocab + 511] = 9.25f;
        base_host[1 * vocab + 1023] = 9.25f;
        // Lane 2: tie across loop iterations within the same (block, sg) stride (step = 1024).
        base_host[2 * vocab + 13] = 4.0f;
        base_host[2 * vocab + 1037] = 4.0f;
        // Lane 3: tie between two high blocks with lowest winner at 259.
        base_host[3 * vocab + 259] = 6.0f;
        base_host[3 * vocab + 260] = 6.0f;
        base_host[3 * vocab + 1279] = 6.0f;
        const std::array<int32_t, 4> expected = {0, 7, 13, 259};
        Array base_k(base_host.data(), {4, vocab}, mx::float32);
        Array batched = inkling2_markov_fused_argmax_metal(base_k, fold_b, latent, fold_w);
        mx::eval(batched);
        const int32_t* bp = batched.data<int32_t>();
        for (int i = 0; i < 4; ++i) {
            Array b1 = mx::slice(base_k, {i, 0}, {i + 1, vocab});
            Array l1 = mx::slice(latent, {i, 0}, {i + 1, rank});
            Array single = inkling2_markov_fused_argmax_metal(b1, fold_b, l1, fold_w);
            mx::eval(single);
            check(bp[i] == expected[static_cast<size_t>(i)] && bp[i] == single.data<int32_t>()[0],
                  "batched Markov tie-breaking mismatch lane=" + std::to_string(i));
        }
    }

    // 18b. End-to-end forward_mtp_propose_batch vs serial forward_mtp_propose for W=2, 3, 4.
    const Inkling2Config cfg = Inkling2Config::mini_synthetic();
    const Inkling2Model model = build_synthetic_model(cfg, 1850);
    auto make_prompt = [&](int len, int seed) {
        std::vector<int32_t> out(static_cast<size_t>(len));
        for (int i = 0; i < len; ++i) {
            out[static_cast<size_t>(i)] = (i * 11 + seed * 7 + 3) % cfg.unpadded_vocab_size;
        }
        return out;
    };

    Inkling2Session s0(cfg), s1(cfg), s2(cfg), s3(cfg);
    (void)forward_prefill(model, s0, make_prompt(5, 1));
    (void)forward_prefill(model, s1, make_prompt(9, 2));
    (void)forward_prefill(model, s2, make_prompt(13, 3));
    (void)forward_prefill(model, s3, make_prompt(17, 4));

    const std::array<const Inkling2Session*, 4> sessions = {&s0, &s1, &s2, &s3};
    const std::array<int32_t, 4> anchors = {
        3 % cfg.unpadded_vocab_size,
        19 % cfg.unpadded_vocab_size,
        47 % cfg.unpadded_vocab_size,
        83 % cfg.unpadded_vocab_size,
    };
    const std::array<int, 4> limits = {3, 1, 5, 3};

    // Precompute serial reference once for each session.
    std::array<MtpDraftResult, 4> serial_ref;
    for (int i = 0; i < 4; ++i) {
        serial_ref[static_cast<size_t>(i)] = forward_mtp_propose(model, *sessions[i], anchors[i]);
    }

    for (int w_lanes : {2, 3, 4}) {
        std::vector<MtpProposeLane> batch_lanes;
        batch_lanes.reserve(static_cast<size_t>(w_lanes));
        for (int i = 0; i < w_lanes; ++i) {
            batch_lanes.push_back({sessions[static_cast<size_t>(i)], anchors[static_cast<size_t>(i)],
                                   limits[static_cast<size_t>(i)]});
        }
        const auto res = forward_mtp_propose_batch(model, batch_lanes);
        check(static_cast<int>(res.size()) == w_lanes, "propose batch size mismatch");
        for (int i = 0; i < w_lanes; ++i) {
            const int req_k = std::min(cfg.mtp_block_size - 1, limits[static_cast<size_t>(i)]);
            const auto& ref = serial_ref[static_cast<size_t>(i)];
            check(static_cast<int>(res[static_cast<size_t>(i)].draft_tokens.size()) == req_k,
                  "propose batch draft token count mismatch");
            for (int k = 0; k < req_k; ++k) {
                check(res[static_cast<size_t>(i)].draft_tokens[static_cast<size_t>(k)] ==
                          ref.draft_tokens[static_cast<size_t>(k)],
                      "propose batch draft token mismatch W=" + std::to_string(w_lanes) +
                          " lane=" + std::to_string(i) + " k=" + std::to_string(k));
            }
            Array ref_logits = mx::slice(ref.base_logits, {0, 0}, {req_k, cfg.unpadded_vocab_size});
            check(bits_equal(res[static_cast<size_t>(i)].base_logits, ref_logits),
                  "propose batch base_logits 0-ULP mismatch W=" + std::to_string(w_lanes) +
                      " lane=" + std::to_string(i));
        }
    }

    // 18c. Single-lane max_drafts truncation matches full proposal prefix at 0 ULP.
    {
        const auto trimmed = forward_mtp_propose(model, s0, anchors[0], vf::precision::exact, 3);
        check(trimmed.draft_tokens.size() == 3, "trimmed single propose count mismatch");
        for (int k = 0; k < 3; ++k) {
            check(trimmed.draft_tokens[static_cast<size_t>(k)] ==
                      serial_ref[0].draft_tokens[static_cast<size_t>(k)],
                  "trimmed single propose draft token mismatch");
        }
        check(bits_equal(trimmed.base_logits,
                         mx::slice(serial_ref[0].base_logits, {0, 0}, {3, cfg.unpadded_vocab_size})),
              "trimmed single propose base_logits mismatch");
    }

    // 18d. Full W=4 x max_drafts=7 (32 rows through 3L MTP, 28 rows through unembed).
    {
        std::array<MtpProposeLane, 4> full_lanes = {{
            {&s0, anchors[0], cfg.mtp_block_size - 1},
            {&s1, anchors[1], cfg.mtp_block_size - 1},
            {&s2, anchors[2], cfg.mtp_block_size - 1},
            {&s3, anchors[3], cfg.mtp_block_size - 1},
        }};
        const auto res = forward_mtp_propose_batch(model, full_lanes);
        for (int i = 0; i < 4; ++i) {
            check(res[static_cast<size_t>(i)].draft_tokens == serial_ref[static_cast<size_t>(i)].draft_tokens,
                  "W=4 full-7 propose batch draft tokens mismatch lane=" + std::to_string(i));
            check(bits_equal(res[static_cast<size_t>(i)].base_logits,
                             serial_ref[static_cast<size_t>(i)].base_logits),
                  "W=4 full-7 propose batch base_logits mismatch lane=" + std::to_string(i));
        }
    }
    std::cout << "PASS: mtp_propose_batch_zero_ulp\n";
}

void test_multimodal_prefill_chunked_zero_ulp() {
    const Inkling2Config cfg = Inkling2Config::mini_synthetic();
    Inkling2Model model = build_synthetic_model(cfg, 2026);
    // Use strongly non-identity embed_norm weights to verify vision embeddings bypass embed_norm (C4).
    std::vector<float> norm_w(static_cast<size_t>(cfg.hidden_size));
    for (int i = 0; i < cfg.hidden_size; ++i) {
        norm_w[static_cast<size_t>(i)] = 2.5f + 0.5f * std::sin(static_cast<float>(i) * 0.17f);
    }
    model.embed_norm = mx::astype(Array(norm_w.data(), {cfg.hidden_size}, mx::float32), mx::bfloat16);
    mx::eval(model.embed_norm);

    const int prompt_len = 28;
    const int vis_offset = 5;
    const int vis_rows = 10; // spans across chunk boundary at 8 and 16!
    std::vector<int32_t> prompt(static_cast<size_t>(prompt_len));
    for (int i = 0; i < prompt_len; ++i) {
        prompt[static_cast<size_t>(i)] = (i * 13 + 7) % cfg.unpadded_vocab_size;
    }
    std::mt19937 rng(4242);
    Array vision_emb = rand_bf16({vis_rows, cfg.hidden_size}, rng, 0.35f);
    mx::eval(vision_emb);

    auto make_chunk_emb = [&](int start, int len) {
        std::span<const int32_t> slice(prompt.data() + start, static_cast<size_t>(len));
        Array h = embed_tokens_norm(model, slice);
        const int seg_lo = std::max(start, vis_offset);
        const int seg_hi = std::min(start + len, vis_offset + vis_rows);
        if (seg_lo < seg_hi) {
            const int v_lo = seg_lo - vis_offset;
            const int v_hi = seg_hi - vis_offset;
            const int dst_lo = seg_lo - start;
            const int dst_hi = seg_hi - start;
            Array piece = mx::slice(vision_emb, {v_lo, 0}, {v_hi, cfg.hidden_size});
            h = mx::slice_update(h, piece, {dst_lo, 0}, {dst_hi, cfg.hidden_size});
        }
        return h;
    };

    // 1. Verify C4: scaling embed_norm changes text rows but leaves vision rows bit-identical.
    {
        Array full_emb = make_chunk_emb(0, prompt_len);
        Array vis_slice = mx::slice(full_emb, {vis_offset, 0}, {vis_offset + vis_rows, cfg.hidden_size});
        check(bits_equal(vis_slice, vision_emb),
              "Vision rows must bypass embed_norm without modification");
    }

    // 2. Oneshot multimodal prefill + 2 decode steps.
    Inkling2Session s_one(cfg);
    Array one_prefill_logits = forward_prefill_multimodal(
        model, s_one, prompt, make_chunk_emb(0, prompt_len), vf::precision::exact);
    check(s_one.position() == prompt_len, "Oneshot multimodal position mismatch");
    check(s_one.is_multimodal(), "Oneshot session must be marked multimodal");
    check(s_one.dspark_disabled(), "Oneshot multimodal session must disable DSpark");

    // 3. 4-chunk prefill (chunk size 8, splitting across vision span seam) + 2 decode steps.
    Inkling2Session s_chunk(cfg);
    Array chunk_prefill_logits(0.0f);
    for (int start = 0; start < prompt_len; start += 8) {
        const int len = std::min(8, prompt_len - start);
        std::span<const int32_t> slice(prompt.data() + start, static_cast<size_t>(len));
        chunk_prefill_logits = forward_prefill_multimodal(
            model, s_chunk, slice, make_chunk_emb(start, len), vf::precision::exact, false,
            prompt_len - (start + len));
    }
    check(s_chunk.position() == prompt_len, "Chunked multimodal position mismatch");
    check(s_chunk.is_multimodal() && s_chunk.dspark_disabled(),
          "Chunked multimodal session flags mismatch");
    check(bits_equal(one_prefill_logits, chunk_prefill_logits),
          "Multimodal 4-chunk prefill logits diverged from oneshot (0-ULP)");

    // 4. Two decode steps after prefill must stay 0-ULP identical.
    for (int step = 0; step < 2; ++step) {
        const int32_t tok = (19 + step * 7) % cfg.unpadded_vocab_size;
        std::vector<Inkling2Session*> one_vec{&s_one};
        std::vector<Inkling2Session*> chk_vec{&s_chunk};
        Array l_one = forward_decode_batch(model, one_vec, std::span<const int32_t>(&tok, 1));
        Array l_chk = forward_decode_batch(model, chk_vec, std::span<const int32_t>(&tok, 1));
        check(bits_equal(l_one, l_chk),
              "Multimodal decode step " + std::to_string(step) + " diverged (0-ULP)");
    }

    // 5. Cohort prefill and snapshot export must reject multimodal sessions.
    {
        bool cohort_rejected = false;
        try {
            const int32_t tok = 3;
            PrefillLane lane{&s_one, std::span<const int32_t>(&tok, 1), 0};
            (void)forward_prefill_cohort(model, std::span<const PrefillLane>(&lane, 1));
        } catch (const std::invalid_argument&) {
            cohort_rejected = true;
        }
        check(cohort_rejected, "forward_prefill_cohort must reject multimodal sessions");

        SnapshotIdentity id{};
        bool block_rejected = false;
        try {
            (void)export_block(s_one, id, kSnapshotBlockTokens);
        } catch (const std::invalid_argument&) {
            block_rejected = true;
        }
        check(block_rejected, "export_block must reject multimodal sessions");

        bool anchor_rejected = false;
        try {
            (void)export_anchor(s_one, id);
        } catch (const std::invalid_argument&) {
            anchor_rejected = true;
        }
        check(anchor_rejected, "export_anchor must reject multimodal sessions");
    }

    // 6. Error in forward_prefill_multimodal leaves a fresh session untouched.
    {
        Inkling2Session s_err(cfg);
        bool rejected = false;
        try {
            Array bad_emb = rand_bf16({2, cfg.hidden_size}, rng, 0.1f);
            (void)forward_prefill_multimodal(model, s_err, prompt, bad_emb, vf::precision::exact);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected && s_err.position() == 0 && !s_err.is_multimodal() && !s_err.dspark_disabled(),
              "Failed multimodal prefill must not mutate session state");
    }
    std::cout << "PASS: multimodal_prefill_chunked_zero_ulp\n";
}

void test_snapshot_zerocopy_and_want_readout() {
    // 1. Unevaluated page fallback + cross-page (kv_page_rows = 16) raw copy parity.
    {
        PagedKvPool eval_pool(2, 32, 16, 512);
        PagedKvPool lazy_pool(2, 32, 16, 512);
        std::mt19937 rng(20261214u);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        const int rows = 53;
        std::vector<float> k_vals(static_cast<size_t>(rows) * 2 * 32);
        std::vector<float> v_vals(static_cast<size_t>(rows) * 2 * 32);
        for (float& x : k_vals) x = dist(rng);
        for (float& x : v_vals) x = dist(rng);
        Array k_base = mx::astype(mx::array(k_vals.data(), {rows, 2, 32}, mx::float32), mx::bfloat16);
        Array v_base = mx::astype(mx::array(v_vals.data(), {rows, 2, 32}, mx::float32), mx::bfloat16);
        mx::eval({k_base, v_base});
        eval_pool.append(k_base, v_base);
        std::vector<Array> eval_roots;
        eval_pool.retain_append_roots(0, eval_roots);
        mx::eval(eval_roots);

        // Append unevaluated lazy expressions into lazy_pool without calling mx::eval.
        Array k_lazy = k_base + Array(0.0f, mx::bfloat16);
        Array v_lazy = v_base + Array(0.0f, mx::bfloat16);
        lazy_pool.append(k_lazy, v_lazy);
        check(!lazy_pool.raw_page(0).k.is_available(), "lazy_pool page 0 K should start unevaluated");

        snap_detail::Writer w_eval;
        snap_detail::Writer w_lazy;
        eval_pool.copy_raw_rows_into(7, 37, w_eval);
        lazy_pool.copy_raw_rows_into(7, 37, w_lazy);
        check(w_eval.finish() == w_lazy.finish(),
              "unevaluated cross-page copy_raw_rows_into must match evaluated bytes");
    }

    // 2. kv_page_rows = 16 cross-page export/restore with non-zero tail + want_readout = false
    // stop-point export + continuation lengths {1, 3, 6, 7} (no MTP) and short continuation (MTP).
    auto run_case = [&](bool with_mtp, const std::vector<int>& cont_lens, uint32_t seed) {
        Inkling2Config cfg = Inkling2Config::mini_synthetic();
        cfg.has_mtp = with_mtp;
        cfg.kv_page_rows = 16;
        const Inkling2Model model = build_synthetic_model(cfg, seed);
        const SnapshotIdentity id = compute_identity(model);

        const int stop_pos = 275;  // 1 full 256-token block (16 pages) + 19 tail rows (2 pages).
        const int max_cont = *std::max_element(cont_lens.begin(), cont_lens.end());
        std::vector<int32_t> prompt(static_cast<size_t>(stop_pos + max_cont));
        for (size_t i = 0; i < prompt.size(); ++i) {
            prompt[i] = static_cast<int32_t>((i * 17 + 3) % static_cast<size_t>(cfg.unpadded_vocab_size));
        }

        // Prefill to stop_pos with want_readout = false (skipping unembed GEMV, remaining_after = 0).
        Inkling2Session src(cfg);
        Array skipped = forward_prefill(
            model, src, std::span<const int32_t>(prompt.data(), static_cast<size_t>(stop_pos)),
            vf::precision::exact, /*full_logits=*/false, /*remaining_after=*/0, /*want_readout=*/false);
        check(skipped.shape(0) == 0, "want_readout = false must skip unembed and return 0 rows");

        const auto blk0 = export_block(src, id, kSnapshotBlockTokens);
        const auto anchor = export_anchor(src, id);
        check(blk0.size() >= 4 && blk0[0] == 'V' && blk0[1] == 'F' && blk0[2] == 'B' && blk0[3] == '5',
              "export_block must emit VFB5 magic");
        check(anchor.size() >= 4 && anchor[0] == 'V' && anchor[1] == 'F' && anchor[2] == 'A' && anchor[3] == '5',
              "export_anchor must emit VFA5 magic");

        for (int cont : cont_lens) {
            Inkling2Session restored(cfg);
            SnapshotImporter imp(restored, anchor, id, stop_pos);
            imp.stage_block(0, blk0);
            imp.finish();

            // Re-export must match byte-for-byte.
            check(export_block(restored, id, kSnapshotBlockTokens) == blk0,
                  "re-exported VFB5 block must match original");
            check(export_anchor(restored, id) == anchor,
                  "re-exported VFA5 anchor must match original");

            Array got_logits = forward_prefill(
                model, restored,
                std::span<const int32_t>(prompt.data() + stop_pos, static_cast<size_t>(cont)),
                vf::precision::exact);

            // Live reference session prefilled with want_readout = true on the same chunk boundary.
            Inkling2Session ref_sess(cfg);
            (void)forward_prefill(
                model, ref_sess,
                std::span<const int32_t>(prompt.data(), static_cast<size_t>(stop_pos)),
                vf::precision::exact, /*full_logits=*/false, /*remaining_after=*/0, /*want_readout=*/true);
            Array ref_logits = forward_prefill(
                model, ref_sess,
                std::span<const int32_t>(prompt.data() + stop_pos, static_cast<size_t>(cont)),
                vf::precision::exact);

            mx::eval({got_logits, ref_logits});
            check(mx::array_equal(mx::view(got_logits, mx::uint32),
                                  mx::view(ref_logits, mx::uint32)).item<bool>(),
                  "restored continuation logits must match reference prefill 0-ULP");

            if (with_mtp) {
                const int32_t tok = mx::argmax(ref_logits, -1).item<int32_t>();
                auto p_got = forward_mtp_propose(model, restored, tok, vf::precision::exact);
                auto p_ref = forward_mtp_propose(model, ref_sess, tok, vf::precision::exact);
                check(p_got.draft_tokens == p_ref.draft_tokens,
                      "restored DSpark draft tokens must match reference prefill");
            }
        }
    };

    run_case(/*with_mtp=*/false, {1, 3, 6, 7}, 20261215u);
    run_case(/*with_mtp=*/true, {3}, 20261216u);
    std::cout << "PASS: snapshot_zerocopy_and_want_readout\n";
}

// The NAX candidate bit keeps every Inkling-2 decode and verify call bit exact when the NAX
// route is off (`VESPERFORGE_INKLING2_NAX_SDPA=0` or a GPU without NAX).
void test_nax_candidate_plan_without_nax_is_exact() {
    setenv("VESPERFORGE_INKLING2_NAX_SDPA", "0", 1);
    check(!nax_sdpa_available(), "VESPERFORGE_INKLING2_NAX_SDPA=0 must disable the NAX candidate");
    Inkling2Config cfg = Inkling2Config::mini_synthetic();
    cfg.has_mtp = true;
    const Inkling2Model model = build_synthetic_model(cfg, 2101);
    const auto plan = vf::precision::c_verify_nax_sdpa;
    const std::vector<int32_t> prompt{3, 14, 15, 92, 65, 35, 89, 79, 32, 38};
    const std::vector<int32_t> block{46, 26, 43, 38, 32};

    Inkling2Session exact_a(cfg), nax_a(cfg), exact_b(cfg), nax_b(cfg);
    for (auto* session : {&exact_a, &nax_a, &exact_b, &nax_b}) {
        (void)forward_prefill(model, *session, prompt);
    }
    std::vector<Inkling2Session*> exact_lanes{&exact_a, &exact_b};
    std::vector<Inkling2Session*> nax_lanes{&nax_a, &nax_b};
    const int32_t next[] = {7, 11};
    check(bits_equal(forward_decode_batch(model, exact_lanes, next, vf::precision::exact),
                     forward_decode_batch(model, nax_lanes, next, plan)),
          "W=2 decode under the NAX candidate bit must match exact at 0 ULP");

    const auto exact_verify = forward_mtp_verify(model, exact_a, block, vf::precision::exact);
    const auto nax_verify = forward_mtp_verify(model, nax_a, block, plan);
    check(exact_verify.argmax == nax_verify.argmax && exact_verify.emitted == nax_verify.emitted &&
              exact_verify.kept_inputs == nax_verify.kept_inputs && exact_a.position() == nax_a.position(),
          "W=1 verify under the NAX candidate bit must match exact");

    const std::array exact_batch{PrefillLane{&exact_a, block}, PrefillLane{&exact_b, block}};
    const std::array nax_batch{PrefillLane{&nax_a, block}, PrefillLane{&nax_b, block}};
    const auto exact_results = forward_mtp_verify_batch(model, exact_batch, vf::precision::exact);
    const auto nax_results = forward_mtp_verify_batch(model, nax_batch, plan);
    for (size_t i = 0; i < exact_results.size(); ++i) {
        check(exact_results[i].argmax == nax_results[i].argmax &&
                  exact_results[i].emitted == nax_results[i].emitted,
              "W=2 verify under the NAX candidate bit must match exact");
    }
    check(exact_a.position() == nax_a.position() && exact_b.position() == nax_b.position(),
          "verify under the NAX candidate bit must commit the same rows");
    unsetenv("VESPERFORGE_INKLING2_NAX_SDPA");
    std::cout << "PASS: nax_candidate_plan_without_nax_is_exact\n";
}

void test_message_controller_scale_concat_bf16_zero_ulp() {
    check(mx::default_device() == mx::Device::gpu, "test requires Metal GPU default device");
    const float eps = 1e-6f;
    std::mt19937 rng(20261223u);

    auto memcmp_equal = [](const Array& a, const Array& b, const std::string& label) {
        Array ac = mx::contiguous(a);
        Array bc = mx::contiguous(b);
        mx::eval({ac, bc});
        check(ac.shape() == bc.shape() && ac.dtype() == bc.dtype() && ac.nbytes() == bc.nbytes(),
              label + " shape/dtype/nbytes mismatch");
        if (ac.nbytes() == 0) {
            return;
        }
        const void* pa = ac.data<void>();
        const void* pb = bc.data<void>();
        check(std::memcmp(pa, pb, ac.nbytes()) == 0, label + " memcmp != 0");
    };

    auto stock_prep = [&](const Array& x, const Array& m) {
        Array xf = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
        Array mf = m.dtype() == mx::float32 ? m : mx::astype(m, mx::float32);
        return mx::astype(
            mx::concatenate({unweighted_rms_norm_f32(xf, eps), unweighted_rms_norm_f32(mf, eps)}, -1),
            mx::bfloat16);
    };

    // 1. Dispatch count + shape sweep M in {1, 4, 17, 65, 257} at production D=2304,
    //    plus non-multiple-of-4 scalar D=130 and empty M=0 guard.
    for (int d : {2304, 130}) {
        const std::vector<int> rows_list = (d == 2304) ? std::vector<int>{1, 4, 17, 65, 257}
                                                       : std::vector<int>{1, 17};
        for (int rows : rows_list) {
            Array x = rand_f32({rows, d}, rng, 1.5f);
            Array m = rand_f32({rows, d}, rng, 1.5f);
            mx::eval({x, m});
            const uint64_t before = mc_scale_concat_bf16_calls;
            Array got = mc_scale_concat_bf16_metal(
                x, unweighted_rms_inv_f32(x, eps), m, unweighted_rms_inv_f32(m, eps));
            const uint64_t after = mc_scale_concat_bf16_calls;
            check(after == before + 1, "mc_scale_concat_bf16_metal must increment dispatch counter");
            Array ref = stock_prep(x, m);
            memcmp_equal(got, ref, "mc_scale_concat M=" + std::to_string(rows) + " D=" + std::to_string(d));
        }
    }
    {
        const uint64_t before0 = mc_scale_concat_bf16_calls;
        Array x0 = mx::zeros({0, 2304}, mx::float32);
        Array m0 = mx::zeros({0, 2304}, mx::float32);
        Array i0 = mx::zeros({0, 1}, mx::float32);
        Array got0 = mc_scale_concat_bf16_metal(x0, i0, m0, i0);
        mx::eval(got0);
        check(got0.shape(0) == 0 && got0.shape(1) == 4608 && got0.dtype() == mx::bfloat16,
              "mc_scale_concat empty M=0 guard failed");
        check(mc_scale_concat_bf16_calls == before0,
              "mc_scale_concat empty M=0 must not increment dispatch counter");

        Array xd0 = mx::zeros({5, 0}, mx::float32);
        Array md0 = mx::zeros({5, 0}, mx::float32);
        Array id0 = mx::ones({5, 1}, mx::float32);
        Array got_d0 = mc_scale_concat_bf16_metal(xd0, id0, md0, id0);
        mx::eval(got_d0);
        check(got_d0.shape(0) == 5 && got_d0.shape(1) == 0 && got_d0.dtype() == mx::bfloat16,
              "mc_scale_concat empty D=0 guard failed");
        check(mc_scale_concat_bf16_calls == before0,
              "mc_scale_concat empty D=0 must not increment dispatch counter");
    }

    // 2. Row- and column-offset sliced views (non-contiguous & unaligned element offsets).
    for (int d : {2304, 130}) {
        const int rows = 17;
        Array big_x = rand_f32({rows + 7, d + 9}, rng, 1.25f);
        Array big_m = rand_f32({rows + 9, d + 11}, rng, 1.25f);
        mx::eval({big_x, big_m});
        // Row-offset (contiguous with non-zero byte offset) and col-offset (strided).
        Array xv_row = mx::slice(big_x, {3, 0}, {3 + rows, d + 9});
        Array xv_rc = mx::slice(big_x, {3, 1}, {3 + rows, 1 + d});
        Array mv_rc = mx::slice(big_m, {2, 3}, {2 + rows, 3 + d});
        // Element-offset contiguous 1D->2D view (offset +1 float, not 16-byte aligned).
        Array flat_x = mx::reshape(big_x, {-1});
        Array flat_m = mx::reshape(big_m, {-1});
        Array xv_off = mx::reshape(mx::slice(flat_x, {1}, {1 + rows * d}), {rows, d});
        Array mv_off = mx::reshape(mx::slice(flat_m, {3}, {3 + rows * d}), {rows, d});

        for (const auto& [name, xs, ms] : std::vector<std::tuple<std::string, Array, Array>>{
                 {"row_col_offset", xv_rc, mv_rc},
                 {"elem_offset_unaligned", xv_off, mv_off},
                 {"row_offset_wide", mx::slice(xv_row, {0, 0}, {rows, d}), mv_rc},
             }) {
            const uint64_t before = mc_scale_concat_bf16_calls;
            Array got = mc_scale_concat_bf16_metal(
                xs, unweighted_rms_inv_f32(xs, eps), ms, unweighted_rms_inv_f32(ms, eps));
            check(mc_scale_concat_bf16_calls == before + 1, name + " dispatch counter");
            memcmp_equal(got, stock_prep(xs, ms), "mc_scale_concat " + name + " D=" + std::to_string(d));
        }
    }

    // 3. Finite values, -0.0f, and qNaN inputs with varied BF16-visible payloads (both direct scale and full RMS).
    for (int d : {2304, 130}) {
        const int rows = 5;
        std::vector<float> x_buf(static_cast<size_t>(rows * d), 0.0f);
        std::vector<float> m_buf(static_cast<size_t>(rows * d), 0.0f);
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        for (size_t i = 0; i < x_buf.size(); ++i) {
            x_buf[i] = dist(rng);
            m_buf[i] = dist(rng);
        }
        const float neg_zero = -0.0f;
        // Varied BF16-visible qNaN payloads (bits[21:16] differ -> 0x7fc1, 0x7fe2, 0xffd5).
        const float qnan_a = std::bit_cast<float>(uint32_t{0x7fc11234u});
        const float qnan_b = std::bit_cast<float>(uint32_t{0x7fe25678u});
        const float neg_qnan = std::bit_cast<float>(uint32_t{0xffd5abcdu});
        // Row 0: pure -0.0f; Row 1: finite with embedded -0.0f; Row 2/3: qNaN inputs.
        for (int c = 0; c < d; ++c) {
            x_buf[static_cast<size_t>(0 * d + c)] = neg_zero;
            m_buf[static_cast<size_t>(0 * d + c)] = neg_zero;
        }
        x_buf[static_cast<size_t>(1 * d + 0)] = neg_zero;
        x_buf[static_cast<size_t>(1 * d + 3)] = neg_zero;
        m_buf[static_cast<size_t>(1 * d + d - 1)] = neg_zero;
        x_buf[static_cast<size_t>(2 * d + 0)] = qnan_a;
        x_buf[static_cast<size_t>(2 * d + 1)] = qnan_b;
        x_buf[static_cast<size_t>(2 * d + 2)] = neg_qnan;
        m_buf[static_cast<size_t>(2 * d + 0)] = qnan_b;
        m_buf[static_cast<size_t>(2 * d + d - 1)] = qnan_a;
        x_buf[static_cast<size_t>(3 * d + d - 1)] = qnan_b;
        m_buf[static_cast<size_t>(3 * d + 1)] = neg_qnan;

        Array x(x_buf.data(), {rows, d}, mx::float32);
        Array m(m_buf.data(), {rows, d}, mx::float32);
        std::vector<float> inv_x_buf = {1.0f, 0.75f, 1.25f, -0.5f, 0.5f};
        std::vector<float> inv_m_buf = {0.5f, 1.5f, 0.875f, 1.0f, -0.25f};
        Array xi(inv_x_buf.data(), {rows, 1}, mx::float32);
        Array mi(inv_m_buf.data(), {rows, 1}, mx::float32);
        mx::eval({x, m, xi, mi});

        // Direct scale+concat+cast (matches stock fmul + bf16 cast on finite, -0.0f, and qNaNs).
        Array got_direct = mc_scale_concat_bf16_metal(x, xi, m, mi);
        Array ref_direct = mx::astype(mx::concatenate({x * xi, m * mi}, -1), mx::bfloat16);
        memcmp_equal(got_direct, ref_direct, "mc_scale_concat special direct D=" + std::to_string(d));

        // Full RMS inverse path (including NaN-row propagation and -0.0f preservation).
        Array got_rms = mc_scale_concat_bf16_metal(
            x, unweighted_rms_inv_f32(x, eps), m, unweighted_rms_inv_f32(m, eps));
        Array ref_rms = stock_prep(x, m);
        memcmp_equal(got_rms, ref_rms, "mc_scale_concat special rms D=" + std::to_string(d));
    }

    // 4. Poisoned qNaN buffer pool reuse with explicit address-hit verification.
    {
        const int rows = 65;
        const int d = 2304;
        Array x = rand_f32({rows, d}, rng, 1.0f);
        Array m = rand_f32({rows, d}, rng, 1.0f);
        Array xi = unweighted_rms_inv_f32(x, eps);
        Array mi = unweighted_rms_inv_f32(m, eps);
        mx::eval({x, m, xi, mi});
        mx::synchronize();
        // Give the poisoned buffers an empty cache to populate.
        mx::clear_cache();

        std::vector<uintptr_t> poisoned_addrs;
        {
            std::vector<Array> poison;
            poison.reserve(4);
            for (int i = 0; i < 4; ++i) {
                Array buf = mx::full({rows, d * 2}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16);
                mx::eval(buf);
                poisoned_addrs.push_back(reinterpret_cast<uintptr_t>(buf.data<void>()));
                poison.push_back(std::move(buf));
            }
            mx::synchronize();
        }
        const uint64_t before = mc_scale_concat_bf16_calls;
        Array got = mc_scale_concat_bf16_metal(x, xi, m, mi);
        mx::eval(got);
        mx::synchronize();
        check(mc_scale_concat_bf16_calls == before + 1,
              "poisoned pool reuse must hit mc_scale_concat_bf16_metal once");
        const uintptr_t got_addr = reinterpret_cast<uintptr_t>(got.data<void>());
        const bool reused = std::find(poisoned_addrs.begin(), poisoned_addrs.end(), got_addr) !=
                            poisoned_addrs.end();
        check(reused,
              "mc_scale_concat_bf16_metal output must reuse poisoned buffer pool address");
        memcmp_equal(got, stock_prep(x, m), "mc_scale_concat poisoned pool reuse");
    }

    // 5. End-to-end message_controller_mix dispatch count + 0-ULP parity vs stock GPU reference
    //    (both FP32 and BF16 inputs).
    {
        const int rows = 17;
        const int d = 256;
        const int rank = 32;
        MessageControllerWeights w;
        w.down_weight = rand_bf16({rank, 2 * d}, rng, 0.25f);
        w.forget_weight = rand_bf16({d, rank}, rng, 0.25f);
        w.gain_weight = rand_bf16({d, rank}, rng, 0.25f);
        w.forget_gain = mx::concatenate({w.forget_weight, w.gain_weight}, 0);
        Array x_f32 = rand_f32({rows, d}, rng, 1.0f);
        Array m_f32 = rand_f32({rows, d}, rng, 1.0f);
        Array x_bf16 = mx::astype(x_f32, mx::bfloat16);
        Array m_bf16 = mx::astype(m_f32, mx::bfloat16);
        mx::eval({w.down_weight, w.forget_weight, w.gain_weight, *w.forget_gain,
                  x_f32, m_f32, x_bf16, m_bf16});

        for (const auto& [label, x, m] : std::vector<std::tuple<std::string, Array, Array>>{
                 {"f32", x_f32, m_f32},
                 {"bf16", x_bf16, m_bf16},
             }) {
            const uint64_t before = mc_scale_concat_bf16_calls;
            Array got = message_controller_mix(x, m, w, eps, /*exact_lanes=*/true);
            check(mc_scale_concat_bf16_calls == before + 1,
                  "message_controller_mix (" + label + ") must dispatch mc_scale_concat_bf16_metal");

            Array xf = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
            Array mf = m.dtype() == mx::float32 ? m : mx::astype(m, mx::float32);
            Array u_ref = stock_prep(xf, mf);
            Array z_ref = linear_project(u_ref, w.down_weight, true, mx::bfloat16);
            Array raw_ref = linear_project(z_ref, *w.forget_gain, true, mx::float32);
            Array ref = message_controller_gate_mix_metal(raw_ref, xf, mf);
            memcmp_equal(got, ref, "message_controller_mix end-to-end " + label);

            // Also verify direct mc_scale_concat_bf16_metal with BF16/FP32 inputs.
            const uint64_t before_k = mc_scale_concat_bf16_calls;
            Array got_k = mc_scale_concat_bf16_metal(
                x, unweighted_rms_inv_f32(xf, eps), m, unweighted_rms_inv_f32(mf, eps));
            check(mc_scale_concat_bf16_calls == before_k + 1,
                  "mc_scale_concat_bf16_metal (" + label + ") dispatch counter");
            memcmp_equal(got_k, u_ref, "mc_scale_concat_bf16_metal direct " + label);
        }
    }

    // 6. Deterministic single-CB MLX peak-memory reduction assertion (single controller, M=64, D=2304).
    {
        const int rows = 64;
        const int d = 2304;
        Array a = rand_f32({rows, d}, rng, 0.5f);
        Array mq = rand_f32({rows, d}, rng, 0.5f);
        mx::eval({a, mq});

        mx::synchronize();
        mx::clear_cache();
        const size_t stock_active = mx::get_active_memory();
        mx::reset_peak_memory();
        {
            Array u = mx::astype(
                mx::concatenate({unweighted_rms_norm_f32(a, eps), unweighted_rms_norm_f32(mq, eps)}, -1),
                mx::bfloat16);
            mx::eval(u);
            mx::synchronize();
        }
        const size_t stock_extra = mx::get_peak_memory() - stock_active;

        mx::synchronize();
        mx::clear_cache();
        const size_t fused_active = mx::get_active_memory();
        mx::reset_peak_memory();
        {
            Array u = mc_scale_concat_bf16_metal(
                a, unweighted_rms_inv_f32(a, eps), mq, unweighted_rms_inv_f32(mq, eps));
            mx::eval(u);
            mx::synchronize();
        }
        const size_t fused_extra = mx::get_peak_memory() - fused_active;

        const size_t min_drop = 2ull * static_cast<size_t>(rows) * static_cast<size_t>(d) * sizeof(float);
        check(stock_extra >= fused_extra && (stock_extra - fused_extra) >= min_drop,
              "single-controller peak MLX extra memory must drop by >= 2*M*D*4 bytes (stock_extra=" +
                  std::to_string(stock_extra) + ", fused_extra=" + std::to_string(fused_extra) +
                  ", min_drop=" + std::to_string(min_drop) + ")");
    }

    std::cout << "PASS: message_controller_scale_concat_bf16_zero_ulp\n";
}

void test_message_controller_strided_inputs() {
    check(mx::default_device() == mx::Device::gpu, "strided controller test requires Metal");
    constexpr int d = 2304;
    constexpr int rank = 64;
    constexpr float eps = 1e-6f;
    std::mt19937 rng(3517);
    std::array<MessageControllerWeights, 4> weights;
    for (auto& w : weights) {
        w.down_weight = rand_bf16({rank, 2 * d}, rng);
        w.forget_gain = rand_bf16({2 * d, rank}, rng);
        mx::eval({w.down_weight, *w.forget_gain});
    }

    const auto slice = [](const Array& bank, int slot) {
        return mx::squeeze(mx::slice(bank, {0, slot, 0}, {bank.shape(0), slot + 1, d}), 1);
    };
    const auto stock = [](const Array& x, const Array& m, const MessageControllerWeights& w) {
        // Keep each Metal kernel's own copy, as in the separate input paths.
        const auto u = mc_scale_concat_bf16_metal(
            x, unweighted_rms_inv_f32(x, eps), m, unweighted_rms_inv_f32(m, eps));
        const auto z = linear_project(u, w.down_weight, true, mx::bfloat16);
        const auto gates = linear_project(z, *w.forget_gain, true, mx::float32);
        return message_controller_gate_mix_metal(gates, x, m);
    };
    const auto compare = [](const Array& expected, const Array& actual) {
        check(expected.shape() == actual.shape() && expected.dtype() == actual.dtype() &&
                  expected.flags().row_contiguous && actual.flags().row_contiguous,
              "controller output layout mismatch");
        check(std::memcmp(expected.data<void>(), actual.data<void>(), expected.nbytes()) == 0,
              "strided controller output must match stock byte for byte");
    };

    constexpr int rows = 64;
    const Array messages = rand_f32({rows, 4, d}, rng);
    const Array qkv = rand_f32({rows, 3, d}, rng);
    const Array local = rand_f32({rows, d}, rng);
    auto msg_view = slice(messages, 3);
    auto qkv_view = slice(qkv, 2);
    mx::eval({msg_view, qkv_view});
    check(!msg_view.flags().row_contiguous && msg_view.strides()[0] == 4 * d &&
              !qkv_view.flags().row_contiguous && qkv_view.strides()[0] == 3 * d,
          "controller fixture must have the production row strides");

    for (bool global : {false, true}) {
        std::vector<Array> expected;
        for (int i = 0; i < 4; ++i) {
            expected.push_back(stock(global && i < 3 ? slice(qkv, i) : local,
                                     slice(messages, i), weights[i]));
        }
        mx::eval(expected);
        mx::synchronize();
        mx::clear_cache();
        std::vector<const void*> poisoned;
        {
            // Construct dense host arrays so each donor owns a distinct allocation.
            const std::vector<float> nan_data(rows * d, std::numeric_limits<float>::quiet_NaN());
            std::vector<Array> donors;
            for (int i = 0; i < 32; ++i) {
                donors.emplace_back(nan_data.data(), mx::Shape{rows, d}, mx::float32);
                const auto ptr = donors.back().data<float>();
                check(std::isnan(ptr[0]) && std::isnan(ptr[rows * d - 1]) &&
                          std::find(poisoned.begin(), poisoned.end(), ptr) == poisoned.end(),
                      "controller poison must fill distinct dense buffers");
                poisoned.push_back(ptr);
            }
        }
        std::vector<Array> actual;
        for (int i = 0; i < 4; ++i) {
            actual.push_back(message_controller_mix(global && i < 3 ? slice(qkv, i) : local,
                                                     slice(messages, i), weights[i], eps, true));
        }
        mx::eval(actual);
        mx::synchronize();
        for (size_t i = 0; i < actual.size(); ++i) {
            compare(expected[i], actual[i]);
            const auto ptr = actual[i].data<void>();
            check(std::find(poisoned.begin(), poisoned.end(), ptr) != poisoned.end(),
                  "each controller output must reuse a poisoned buffer");
        }
    }

    const auto peak = [&](const Array& x, const Array& m, bool shared) {
        mx::synchronize();
        mx::clear_cache();
        const size_t active = mx::get_active_memory();
        mx::reset_peak_memory();
        const Array out = shared ? message_controller_mix(x, m, weights[0], eps, true)
                                 : stock(x, m, weights[0]);
        mx::eval(out);
        mx::synchronize();
        return mx::get_peak_memory() - active;
    };
    const size_t stock_peak = peak(slice(qkv, 1), slice(messages, 2), false);
    const size_t shared_peak = peak(slice(qkv, 1), slice(messages, 2), true);
    const size_t two_copies = 2 * rows * d * sizeof(float);
    check(stock_peak >= shared_peak && stock_peak - shared_peak >= two_copies,
          "sharing strided inputs must save two full input copies at the single-controller peak (" +
              std::to_string(stock_peak) + " -> " + std::to_string(shared_peak) + " bytes)");

    for (int width : {1, 4}) {
        const Array decode_messages = rand_f32({width, 4, d}, rng);
        const Array decode_qkv = rand_f32({width, 3, d}, rng);
        const auto expected = stock(slice(decode_qkv, 1), slice(decode_messages, 2), weights[0]);
        const auto actual = message_controller_mix(slice(decode_qkv, 1), slice(decode_messages, 2),
                                                   weights[0], eps, true);
        mx::eval({expected, actual});
        mx::synchronize();
        compare(expected, actual);
        const size_t decode_shared = peak(slice(decode_qkv, 1), slice(decode_messages, 2), true);
        const size_t decode_stock = peak(slice(decode_qkv, 1), slice(decode_messages, 2), false);
        check(width == 1 ? decode_shared == decode_stock : decode_shared < decode_stock,
              "unexpected allocation peak for decode width " + std::to_string(width) + " (" +
                  std::to_string(decode_stock) + " -> " + std::to_string(decode_shared) + " bytes)");
        std::cout << "PASS: message_controller_decode_peak W=" << width << " ("
                  << decode_stock << " -> " << decode_shared << " bytes)\n";
    }
    std::cout << "PASS: message_controller_strided_inputs (single controller peak "
              << stock_peak << " -> " << shared_peak << " bytes)\n";
}

void test_fused_mixing_norm_sconv_zero_ulp() {
    check(mx::default_device() == mx::Device::gpu, "fused mixing/norm/sconv test requires Metal");

    struct ScopedFusedMixingEnv {
        const char* key;
        bool had_prev = false;
        std::string prev;
        explicit ScopedFusedMixingEnv(const char* val, const char* name = "VESPERFORGE_INKLING2_FUSED_MIXING")
            : key(name) {
            if (const char* cur = std::getenv(key)) {
                had_prev = true;
                prev = cur;
            }
            if (val != nullptr) {
                ::setenv(key, val, 1);
            } else {
                ::unsetenv(key);
            }
        }
        ~ScopedFusedMixingEnv() {
            if (had_prev) {
                ::setenv(key, prev.c_str(), 1);
            } else {
                ::unsetenv(key);
            }
        }
    };

    const auto check_memcmp = [](const Array& actual, const Array& expected, const std::string& label) {
        Array ac = mx::contiguous(actual);
        Array ex = mx::contiguous(expected);
        mx::eval({ac, ex});
        mx::synchronize();
        check(ac.shape() == ex.shape() && ac.dtype() == ex.dtype() && ac.nbytes() == ex.nbytes(),
              label + ": shape/dtype/nbytes mismatch");
        check(std::memcmp(ac.data<void>(), ex.data<void>(), ac.nbytes()) == 0,
              label + ": 0-ULP memcmp mismatch");
    };

    std::mt19937 rng(9101);
    constexpr float eps = 1e-6f;

    // 1. C1: block_attn_res_multi_metal (nq = 1, 3, 4) with +-0.0f, qNaN poison pool reuse,
    //    and non-multiple-of-128 fallback.
    {
        constexpr int rows = 64;
        constexpr int d = 2304;
        std::vector<Array> blocks = {
            rand_f32({rows, d}, rng, 0.5f),
            rand_f32({rows, d}, rng, 0.5f),
            rand_f32({rows, d}, rng, 0.5f),
        };
        // Inject +-0.0f and tiny values on row 0.
        std::vector<float> edge(d, 0.0f);
        for (int i = 0; i < d; ++i) {
            if (i % 7 == 0) edge[i] = -0.0f;
            else if (i % 11 == 0) edge[i] = 1e-20f;
            else if (i % 13 == 0) edge[i] = -1e-20f;
            else edge[i] = static_cast<float>((i % 17) - 8) * 0.25f;
        }
        Array edge_row(edge.data(), {1, d}, mx::float32);
        blocks[0] = mx::concatenate({edge_row, mx::slice(blocks[0], {1, 0}, {rows, d})}, 0);
        Array q1 = rand_f32({d}, rng, 0.5f);
        Array q3 = rand_f32({3, d}, rng, 0.5f);
        Array q4 = rand_f32({4, d}, rng, 0.5f);
        mx::eval({blocks[0], blocks[1], blocks[2], q1, q3, q4});

        Array ref1(0.0f), ref3(0.0f), ref4(0.0f);
        {
            ScopedFusedMixingEnv off("0");
            check(!fused_mixing_enabled(), "VESPERFORGE_INKLING2_FUSED_MIXING=0 must disable fused path");
            const uint64_t b0 = block_attn_res_fused_calls;
            ref1 = block_attn_res_metal(blocks, q1, eps);
            ref3 = block_attn_res_metal(blocks, q3, eps);
            ref4 = block_attn_res_metal(blocks, q4, eps);
            mx::eval({ref1, ref3, ref4});
            mx::synchronize();
            check(block_attn_res_fused_calls == b0, "stock control must not hit fused block_attn_res");
        }

        // Poison allocator pool with distinct dense qNaN buffers of [rows, d] FP32.
        mx::synchronize();
        mx::clear_cache();
        std::vector<const void*> poisoned;
        {
            const std::vector<float> nan_buf(static_cast<size_t>(rows) * d,
                                             std::numeric_limits<float>::quiet_NaN());
            std::vector<Array> donors;
            for (int i = 0; i < 16; ++i) {
                donors.emplace_back(nan_buf.data(), mx::Shape{rows, d}, mx::float32);
                const void* ptr = donors.back().data<void>();
                check(std::find(poisoned.begin(), poisoned.end(), ptr) == poisoned.end(),
                      "C1 poison donors must occupy distinct buffers");
                poisoned.push_back(ptr);
            }
        }
        {
            ScopedFusedMixingEnv on(nullptr);
            const uint64_t b0 = block_attn_res_fused_calls;
            auto got1 = block_attn_res_multi_metal(blocks, q1, eps);
            auto got3 = block_attn_res_multi_metal(blocks, q3, eps);
            auto got4 = block_attn_res_multi_metal(blocks, q4, eps);
            mx::eval({got1[0], got3[0], got3[1], got3[2], got4[0], got4[1], got4[2], got4[3]});
            mx::synchronize();
            check(block_attn_res_fused_calls == b0 + 3, "C1 must dispatch fused block_attn_res 3 times");
            bool any_reused = false;
            for (const auto& arr : {got1[0], got3[0], got4[0]}) {
                if (std::find(poisoned.begin(), poisoned.end(), arr.data<void>()) != poisoned.end()) {
                    any_reused = true;
                }
            }
            check(any_reused, "C1 output must reuse poisoned qNaN buffer pool address");
            check_memcmp(got1[0], ref1, "C1 block_attn_res nq=1");
            for (int qi = 0; qi < 3; ++qi) {
                check_memcmp(got3[static_cast<size_t>(qi)],
                             mx::squeeze(mx::slice(ref3, {0, qi, 0}, {rows, qi + 1, d}), 1),
                             "C1 block_attn_res nq=3");
            }
            for (int qi = 0; qi < 4; ++qi) {
                check_memcmp(got4[static_cast<size_t>(qi)],
                             mx::squeeze(mx::slice(ref4, {0, qi, 0}, {rows, qi + 1, d}), 1),
                             "C1 block_attn_res nq=4");
            }

            // Non-multiple-of-128 fallback stays on stock without incrementing fused counter.
            std::vector<Array> odd_blocks = {rand_f32({8, 132}, rng, 0.5f), rand_f32({8, 132}, rng, 0.5f)};
            Array odd_q = rand_f32({132}, rng, 0.5f);
            mx::eval({odd_blocks[0], odd_blocks[1], odd_q});
            const uint64_t bf = block_attn_res_fused_calls;
            Array odd_out = block_attn_res_metal(odd_blocks, odd_q, eps);
            mx::eval(odd_out);
            check(block_attn_res_fused_calls == bf, "C1 non-128-multiple must fall back to stock");
        }
    }

    // 2. C2: mc_gate_mix_rms_norm_bf16_metal & rms_norm_v2 (F32->BF16), +-0.0f, qNaN poison reuse,
    //    explicit qNaN propagation, and non-multiple-of-4 fallback.
    {
        constexpr int rows = 64;
        constexpr int d = 2304;
        Array rg = rand_f32({rows, 2 * d}, rng, 0.5f);
        Array xf = rand_f32({rows, d}, rng, 0.5f);
        Array mf = rand_f32({rows, d}, rng, 0.5f);
        Array nw = rand_bf16({d}, rng, 0.5f);
        std::vector<float> zrow(d, -0.0f);
        for (int i = 0; i < d; i += 2) zrow[static_cast<size_t>(i)] = 0.0f;
        xf = mx::concatenate({Array(zrow.data(), {1, d}, mx::float32), mx::slice(xf, {1, 0}, {rows, d})}, 0);
        mx::eval({rg, xf, mf, nw});

        Array ref_mix_norm(0.0f), ref_rn(0.0f);
        {
            ScopedFusedMixingEnv off("0");
            const uint64_t m0 = mc_gate_mix_rms_norm_calls;
            const uint64_t r0 = rms_norm_v2_fused_calls;
            ref_mix_norm = rms_norm_v2(message_controller_gate_mix_metal(rg, xf, mf), nw, eps);
            ref_rn = rms_norm_v2(xf, nw, eps);
            mx::eval({ref_mix_norm, ref_rn});
            mx::synchronize();
            check(mc_gate_mix_rms_norm_calls == m0 && rms_norm_v2_fused_calls == r0,
                  "stock control must not hit fused C2 norm kernels");
        }

        mx::synchronize();
        mx::clear_cache();
        std::vector<const void*> poisoned;
        {
            const std::vector<mx::bfloat16_t> nan_buf(
                static_cast<size_t>(rows) * d,
                mx::bfloat16_t(std::numeric_limits<float>::quiet_NaN()));
            std::vector<Array> donors;
            for (int i = 0; i < 16; ++i) {
                donors.emplace_back(nan_buf.data(), mx::Shape{rows, d}, mx::bfloat16);
                const void* ptr = donors.back().data<void>();
                check(std::find(poisoned.begin(), poisoned.end(), ptr) == poisoned.end(),
                      "C2 poison donors must occupy distinct buffers");
                poisoned.push_back(ptr);
            }
        }
        {
            ScopedFusedMixingEnv on(nullptr);
            const uint64_t m0 = mc_gate_mix_rms_norm_calls;
            const uint64_t r0 = rms_norm_v2_fused_calls;
            Array got_mix = mc_gate_mix_rms_norm_bf16_metal(rg, xf, mf, nw, eps);
            Array got_rn = rms_norm_v2(xf, nw, eps);
            mx::eval({got_mix, got_rn});
            mx::synchronize();
            check(mc_gate_mix_rms_norm_calls == m0 + 1 && rms_norm_v2_fused_calls == r0 + 1,
                  "C2 must dispatch fused gate_mix_rms_norm and rms_norm_v2");
            check(std::find(poisoned.begin(), poisoned.end(), got_mix.data<void>()) != poisoned.end(),
                  "C2 mc_gate_mix_rms_norm output must reuse poisoned qNaN buffer pool address");
            check_memcmp(got_mix, ref_mix_norm, "C2 mc_gate_mix_rms_norm_bf16");
            check_memcmp(got_rn, ref_rn, "C2 rms_norm_v2");

            // Explicit qNaN propagation parity.
            Array nan_x = mx::full({4, d}, std::numeric_limits<float>::quiet_NaN(), mx::float32);
            Array ones_m = mx::ones({4, d}, mx::float32);
            Array zeros_g = mx::zeros({4, 2 * d}, mx::float32);
            Array ref_nan = mx::astype(mx::fast::rms_norm(message_controller_gate_mix_metal(zeros_g, nan_x, ones_m), nw, eps),
                                       mx::bfloat16);
            Array got_nan = mc_gate_mix_rms_norm_bf16_metal(zeros_g, nan_x, ones_m, nw, eps);
            check_memcmp(got_nan, ref_nan, "C2 qNaN propagation");

            // Non-128-multiple partial simdgroup width (D=132) 0-ULP parity.
            {
                constexpr int p_rows = 32;
                constexpr int p_d = 132;
                Array p_rg = rand_f32({p_rows, 2 * p_d}, rng, 0.5f);
                Array p_xf = rand_f32({p_rows, p_d}, rng, 0.5f);
                Array p_mf = rand_f32({p_rows, p_d}, rng, 0.5f);
                Array p_nw = rand_bf16({p_d}, rng, 0.5f);
                mx::eval({p_rg, p_xf, p_mf, p_nw});

                Array p_ref_mix(0.0f), p_ref_rn(0.0f);
                {
                    ScopedFusedMixingEnv off("0");
                    p_ref_mix = rms_norm_v2(message_controller_gate_mix_metal(p_rg, p_xf, p_mf), p_nw, eps);
                    p_ref_rn = rms_norm_v2(p_xf, p_nw, eps);
                    mx::eval({p_ref_mix, p_ref_rn});
                }
                const uint64_t pm0 = mc_gate_mix_rms_norm_calls;
                const uint64_t pr0 = rms_norm_v2_fused_calls;
                Array p_got_mix = mc_gate_mix_rms_norm_bf16_metal(p_rg, p_xf, p_mf, p_nw, eps);
                Array p_got_rn = rms_norm_v2(p_xf, p_nw, eps);
                mx::eval({p_got_mix, p_got_rn});
                check(mc_gate_mix_rms_norm_calls == pm0 + 1 && rms_norm_v2_fused_calls == pr0 + 1,
                      "C2 D=132 partial simdgroup must dispatch fused kernels");
                check_memcmp(p_got_mix, p_ref_mix, "C2 mc_gate_mix_rms_norm_bf16 D=132");
                check_memcmp(p_got_rn, p_ref_rn, "C2 rms_norm_v2 D=132");
            }

            // Non-multiple-of-4 fallback.
            Array odd_x = rand_f32({8, 130}, rng, 0.5f);
            Array odd_w = rand_bf16({130}, rng, 0.5f);
            mx::eval({odd_x, odd_w});
            const uint64_t rf = rms_norm_v2_fused_calls;
            Array odd_rn = rms_norm_v2(odd_x, odd_w, eps);
            mx::eval(odd_rn);
            check(rms_norm_v2_fused_calls == rf, "C2 non-4-multiple rms_norm_v2 must fall back to stock");
        }
    }

    // 3. C3: sconv_batch (static & dynamic, rows < 64 scalar vs rows >= 64 vectorized),
    //    static_sconv_batch_add_residual, and gate_attn_metal (+ non-4-multiple fallback).
    {
        for (int rows : {16, 73}) {
            const int cols = 1024;
            const int d = 2304;
            std::vector<int> ev = {0, rows / 2, rows};
            Array ends(ev.data(), {3}, mx::int32);
            std::vector<Array> st_kv = {rand_bf16({3, cols}, rng, 0.5f), rand_bf16({3, cols}, rng, 0.5f)};
            std::vector<Array> st_d = {rand_bf16({3, d}, rng, 0.5f), rand_bf16({3, d}, rng, 0.5f)};
            Array xkv = rand_bf16({rows, cols}, rng, 0.5f);
            Array xd = rand_bf16({rows, d}, rng, 0.5f);
            Array res = rand_f32({rows, d}, rng, 0.5f);
            StaticSconvWeights sw_kv;
            sw_kv.weight = rand_bf16({cols, 1, 4}, rng, 0.5f);
            StaticSconvWeights sw_d;
            sw_d.weight = rand_bf16({d, 1, 4}, rng, 0.5f);
            Array dyn_sw = rand_bf16({4, cols}, rng, 0.5f);
            Array dyn_w = rand_bf16({rows, 8, 4}, rng, 0.5f);
            Array attn_out = rand_bf16({rows, 3072}, rng, 0.5f);
            Array gate_src = rand_bf16({rows, 3072}, rng, 0.5f);
            mx::eval({ends, st_kv[0], st_kv[1], st_d[0], st_d[1], xkv, xd, res,
                      sw_kv.weight, sw_d.weight, dyn_sw, dyn_w, attn_out, gate_src});

            SconvBatch ref_st{Array(0.0f), Array(0.0f)};
            SconvBatch ref_dyn{Array(0.0f), Array(0.0f)};
            SconvBatch ref_res{Array(0.0f), Array(0.0f)};
            Array ref_ga(0.0f);
            {
                ScopedFusedMixingEnv off("0");
                const uint64_t s0 = sconv_vec_calls;
                const uint64_t g0 = gate_attn_vec_calls;
                ref_st = static_sconv_batch(ProjectionSlice(xkv), st_kv, ends, sw_kv);
                ref_dyn = sconv_batch(ProjectionSlice(xkv), st_kv, ends, dyn_sw, dyn_w, 128, 8);
                ref_res = static_sconv_batch_add_residual(ProjectionSlice(xd), st_d, ends, sw_d, res);
                ref_ga = gate_attn_metal(attn_out, ProjectionSlice(gate_src));
                mx::eval({ref_st.output, ref_st.history, ref_dyn.output, ref_dyn.history,
                          ref_res.output, ref_res.history, ref_ga});
                mx::synchronize();
                check(sconv_vec_calls == s0 && gate_attn_vec_calls == g0,
                      "stock control must not hit vectorized C3 SConv/gate_attn kernels");
            }
            {
                ScopedFusedMixingEnv on(nullptr);
                const uint64_t s0 = sconv_vec_calls;
                const uint64_t g0 = gate_attn_vec_calls;
                auto got_st = static_sconv_batch(ProjectionSlice(xkv), st_kv, ends, sw_kv);
                auto got_dyn = sconv_batch(ProjectionSlice(xkv), st_kv, ends, dyn_sw, dyn_w, 128, 8);
                auto got_res = static_sconv_batch_add_residual(ProjectionSlice(xd), st_d, ends, sw_d, res);
                auto got_ga = gate_attn_metal(attn_out, ProjectionSlice(gate_src));
                mx::eval({got_st.output, got_st.history, got_dyn.output, got_dyn.history,
                          got_res.output, got_res.history, got_ga});
                mx::synchronize();
                const uint64_t expect_sconv_hits = (rows >= 64) ? 3u : 0u;
                check(sconv_vec_calls == s0 + expect_sconv_hits,
                      "C3 SConv vector dispatch must gate strictly on rows >= 64");
                check(gate_attn_vec_calls == g0 + 1, "C3 gate_attn must dispatch vectorized kernel");
                check_memcmp(got_st.output, ref_st.output, "C3 static_sconv out rows=" + std::to_string(rows));
                check_memcmp(got_st.history, ref_st.history, "C3 static_sconv hist rows=" + std::to_string(rows));
                check_memcmp(got_dyn.output, ref_dyn.output, "C3 dynamic_sconv out rows=" + std::to_string(rows));
                check_memcmp(got_dyn.history, ref_dyn.history, "C3 dynamic_sconv hist rows=" + std::to_string(rows));
                check_memcmp(got_res.output, ref_res.output, "C3 sconv_add_res out rows=" + std::to_string(rows));
                check_memcmp(got_res.history, ref_res.history, "C3 sconv_add_res hist rows=" + std::to_string(rows));
                check_memcmp(got_ga, ref_ga, "C3 gate_attn rows=" + std::to_string(rows));
            }
        }
        // Empty-lane boundary crossing inside TILE_Y=8 tiles across all three C3 SConv kernels.
        {
            const std::vector<std::vector<int>> empty_lane_cases = {
                {0, 65, 65, 66},
                {0, 37, 37, 73},
                {0, 37, 37, 37, 73},
            };
            constexpr int cols = 64;
            constexpr int d = 128;
            for (const auto& ev : empty_lane_cases) {
                const int rows = ev.back();
                const int n_lanes = static_cast<int>(ev.size()) - 1;
                Array ends(ev.data(), {static_cast<int>(ev.size())}, mx::int32);
                std::vector<Array> st_kv;
                std::vector<Array> st_d;
                st_kv.reserve(static_cast<size_t>(n_lanes));
                st_d.reserve(static_cast<size_t>(n_lanes));
                for (int ln = 0; ln < n_lanes; ++ln) {
                    const float bias = static_cast<float>(ln + 1) * 0.37f;
                    st_kv.push_back(mx::astype(
                        mx::astype(rand_bf16({3, cols}, rng, 0.25f), mx::float32) + Array(bias, mx::float32),
                        mx::bfloat16));
                    st_d.push_back(mx::astype(
                        mx::astype(rand_bf16({3, d}, rng, 0.25f), mx::float32) + Array(-bias, mx::float32),
                        mx::bfloat16));
                }
                Array xkv = rand_bf16({rows, cols}, rng, 0.5f);
                Array xd = rand_bf16({rows, d}, rng, 0.5f);
                Array res = rand_f32({rows, d}, rng, 0.5f);
                StaticSconvWeights sw_kv;
                sw_kv.weight = rand_bf16({cols, 1, 4}, rng, 0.5f);
                StaticSconvWeights sw_d;
                sw_d.weight = rand_bf16({d, 1, 4}, rng, 0.5f);
                Array dyn_sw = rand_bf16({4, cols}, rng, 0.5f);
                Array dyn_w = rand_bf16({rows, 4, 4}, rng, 0.5f);
                mx::eval({ends, xkv, xd, res, sw_kv.weight, sw_d.weight, dyn_sw, dyn_w});
                for (int ln = 0; ln < n_lanes; ++ln) {
                    mx::eval({st_kv[static_cast<size_t>(ln)], st_d[static_cast<size_t>(ln)]});
                }

                SconvBatch ref_st{Array(0.0f), Array(0.0f)};
                SconvBatch ref_dyn{Array(0.0f), Array(0.0f)};
                SconvBatch ref_res{Array(0.0f), Array(0.0f)};
                {
                    ScopedFusedMixingEnv off("0");
                    const uint64_t s0 = sconv_vec_calls;
                    ref_st = static_sconv_batch(ProjectionSlice(xkv), st_kv, ends, sw_kv);
                    ref_dyn = sconv_batch(ProjectionSlice(xkv), st_kv, ends, dyn_sw, dyn_w, 16, 4);
                    ref_res = static_sconv_batch_add_residual(ProjectionSlice(xd), st_d, ends, sw_d, res);
                    mx::eval({ref_st.output, ref_st.history, ref_dyn.output, ref_dyn.history,
                              ref_res.output, ref_res.history});
                    mx::synchronize();
                    check(sconv_vec_calls == s0, "empty-lane stock control must not hit vectorized SConv");
                }
                {
                    ScopedFusedMixingEnv on(nullptr);
                    const uint64_t s0 = sconv_vec_calls;
                    auto got_st = static_sconv_batch(ProjectionSlice(xkv), st_kv, ends, sw_kv);
                    auto got_dyn = sconv_batch(ProjectionSlice(xkv), st_kv, ends, dyn_sw, dyn_w, 16, 4);
                    auto got_res = static_sconv_batch_add_residual(ProjectionSlice(xd), st_d, ends, sw_d, res);
                    mx::eval({got_st.output, got_st.history, got_dyn.output, got_dyn.history,
                              got_res.output, got_res.history});
                    mx::synchronize();
                    check(sconv_vec_calls == s0 + 3,
                          "empty-lane SConv cases must dispatch vectorized kernels");
                    const std::string tag = "lanes=" + std::to_string(n_lanes) + " rows=" + std::to_string(rows);
                    check_memcmp(got_st.output, ref_st.output, "C3 empty-lane static_sconv out " + tag);
                    check_memcmp(got_st.history, ref_st.history, "C3 empty-lane static_sconv hist " + tag);
                    check_memcmp(got_dyn.output, ref_dyn.output, "C3 empty-lane dynamic_sconv out " + tag);
                    check_memcmp(got_dyn.history, ref_dyn.history, "C3 empty-lane dynamic_sconv hist " + tag);
                    check_memcmp(got_res.output, ref_res.output, "C3 empty-lane sconv_add_res out " + tag);
                    check_memcmp(got_res.history, ref_res.history, "C3 empty-lane sconv_add_res hist " + tag);
                }
            }
        }
        // Odd-width SConv fallback check (cols=13, rows=73).
        {
            constexpr int odd_rows = 73;
            constexpr int odd_cols = 13;
            const int ev[] = {0, 37, odd_rows};
            Array ends(ev, {3}, mx::int32);
            std::vector<Array> st = {rand_bf16({3, odd_cols}, rng, 0.5f), rand_bf16({3, odd_cols}, rng, 0.5f)};
            Array xo = rand_bf16({odd_rows, odd_cols}, rng, 0.5f);
            Array res_o = rand_f32({odd_rows, odd_cols}, rng, 0.5f);
            StaticSconvWeights sw_o;
            sw_o.weight = rand_bf16({odd_cols, 1, 4}, rng, 0.5f);
            mx::eval({ends, st[0], st[1], xo, res_o, sw_o.weight});

            SconvBatch ref_st{Array(0.0f), Array(0.0f)};
            SconvBatch ref_res{Array(0.0f), Array(0.0f)};
            {
                ScopedFusedMixingEnv off("0");
                ref_st = static_sconv_batch(ProjectionSlice(xo), st, ends, sw_o);
                ref_res = static_sconv_batch_add_residual(ProjectionSlice(xo), st, ends, sw_o, res_o);
                mx::eval({ref_st.output, ref_st.history, ref_res.output, ref_res.history});
            }
            {
                ScopedFusedMixingEnv on(nullptr);
                const uint64_t s0 = sconv_vec_calls;
                auto got_st = static_sconv_batch(ProjectionSlice(xo), st, ends, sw_o);
                auto got_res = static_sconv_batch_add_residual(ProjectionSlice(xo), st, ends, sw_o, res_o);
                mx::eval({got_st.output, got_st.history, got_res.output, got_res.history});
                check(sconv_vec_calls == s0, "C3 odd-width SConv cols=13 must fall back to stock");
                check_memcmp(got_st.output, ref_st.output, "C3 odd-width static_sconv out cols=13");
                check_memcmp(got_st.history, ref_st.history, "C3 odd-width static_sconv hist cols=13");
                check_memcmp(got_res.output, ref_res.output, "C3 odd-width sconv_add_res out cols=13");
                check_memcmp(got_res.history, ref_res.history, "C3 odd-width sconv_add_res hist cols=13");
            }
        }
        // Non-multiple-of-4 fallback for gate_attn_metal.
        {
            ScopedFusedMixingEnv on(nullptr);
            Array odd_a = rand_bf16({8, 130}, rng, 0.5f);
            Array odd_g = rand_bf16({8, 130}, rng, 0.5f);
            mx::eval({odd_a, odd_g});
            const uint64_t g0 = gate_attn_vec_calls;
            Array odd_out = gate_attn_metal(odd_a, ProjectionSlice(odd_g));
            mx::eval(odd_out);
            check(gate_attn_vec_calls == g0, "C3 non-4-multiple gate_attn must fall back to stock");
        }
    }

    // 4. Full trunk 0-ULP + isfinite parity (prefill rows=72 >= 64 + W=4 decode).
    {
        auto cfg = Inkling2Config::mini_synthetic();
        auto model = build_synthetic_model(cfg, 9102);
        std::vector<int32_t> prompt(72);
        for (size_t i = 0; i < prompt.size(); ++i) {
            prompt[i] = static_cast<int32_t>((i * 19 + 7) % cfg.unpadded_vocab_size);
        }
        std::vector<int32_t> dec_toks = {3, 11, 29, 47};

        Array stock_pf(0.0f), stock_dec(0.0f);
        {
            ScopedFusedMixingEnv off("0");
            const uint64_t c_bar = block_attn_res_fused_calls;
            const uint64_t c_mc = mc_gate_mix_rms_norm_calls;
            const uint64_t c_rc = mc_rms_scale_concat_bf16_calls;
            const uint64_t c_rn = rms_norm_v2_fused_calls;
            const uint64_t c_sc = sconv_vec_calls;
            const uint64_t c_ga = gate_attn_vec_calls;

            Inkling2Session s0(cfg), s1(cfg), s2(cfg), s3(cfg);
            stock_pf = forward_prefill(model, s0, prompt, vf::precision::exact, /*full_logits=*/true);
            for (auto* sp : {&s1, &s2, &s3}) {
                forward_prefill(model, *sp, std::span<const int32_t>(prompt).subspan(0, 8), vf::precision::exact);
            }
            std::vector<Inkling2Session*> batch = {&s0, &s1, &s2, &s3};
            stock_dec = forward_decode_batch(model, batch, dec_toks, vf::precision::exact);
            mx::eval({stock_pf, stock_dec});
            mx::synchronize();
            check(block_attn_res_fused_calls == c_bar && mc_gate_mix_rms_norm_calls == c_mc &&
                      mc_rms_scale_concat_bf16_calls == c_rc && rms_norm_v2_fused_calls == c_rn &&
                      sconv_vec_calls == c_sc && gate_attn_vec_calls == c_ga,
                  "full trunk stock control must not hit any fused kernel");
        }

        Array fused_pf(0.0f), fused_dec(0.0f);
        {
            ScopedFusedMixingEnv on(nullptr);
            ScopedFusedMixingEnv separate("0", "VESPERFORGE_INKLING2_FUSED_BAR_MC");
            const uint64_t c_bar = block_attn_res_fused_calls;
            const uint64_t c_mc = mc_gate_mix_rms_norm_calls;
            const uint64_t c_rc = mc_rms_scale_concat_bf16_calls;
            const uint64_t c_rn = rms_norm_v2_fused_calls;
            const uint64_t c_sc = sconv_vec_calls;
            const uint64_t c_ga = gate_attn_vec_calls;

            Inkling2Session s0(cfg), s1(cfg), s2(cfg), s3(cfg);
            fused_pf = forward_prefill(model, s0, prompt, vf::precision::exact, /*full_logits=*/true);
            const uint64_t c_rc_after_pf = mc_rms_scale_concat_bf16_calls;
            for (auto* sp : {&s1, &s2, &s3}) {
                Array sp_out = forward_prefill(
                    model, *sp, std::span<const int32_t>(prompt).subspan(0, 8), vf::precision::exact);
                mx::eval(sp_out);
            }
            mx::synchronize();
            const uint64_t c_rc_after_short_pf = mc_rms_scale_concat_bf16_calls;
            std::vector<Inkling2Session*> batch = {&s0, &s1, &s2, &s3};
            fused_dec = forward_decode_batch(model, batch, dec_toks, vf::precision::exact);
            mx::eval({fused_pf, fused_dec});
            mx::synchronize();
            check(c_rc_after_pf > c_rc,
                  "full trunk prefill rows=72 must dispatch mc_rms_scale_concat_bf16_metal");
            check(c_rc_after_short_pf > c_rc_after_pf,
                  "short prefill rows=8 must dispatch mc_rms_scale_concat_bf16_metal");
            check(mc_rms_scale_concat_bf16_calls > c_rc_after_short_pf,
                  "W=4 decode must dispatch mc_rms_scale_concat_bf16_metal");
            check(block_attn_res_fused_calls > c_bar && mc_gate_mix_rms_norm_calls > c_mc &&
                      rms_norm_v2_fused_calls > c_rn && sconv_vec_calls > c_sc &&
                      gate_attn_vec_calls > c_ga,
                  "full trunk fused run must exercise all fused kernels");
        }

        Array pf_fin = mx::all(mx::isfinite(fused_pf));
        Array dec_fin = mx::all(mx::isfinite(fused_dec));
        mx::eval({pf_fin, dec_fin});
        check(pf_fin.item<bool>() && dec_fin.item<bool>(), "full trunk fused logits must be finite");
        check_memcmp(fused_pf, stock_pf, "full trunk prefill 72 rows fused vs stock");
        check_memcmp(fused_dec, stock_dec, "full trunk decode W=4 fused vs stock");
    }

    std::cout << "PASS: fused_mixing_norm_sconv_zero_ulp\n";
}

void test_mc_rms_scale_concat_bf16_zero_ulp() {
    check(mx::default_device() == mx::Device::gpu, "test requires Metal GPU default device");
    const float eps = 1e-6f;
    std::mt19937 rng(20261224u);

    struct ScopedFusedEnv {
        bool had_prev = false;
        std::string prev;
        explicit ScopedFusedEnv(const char* val) {
            if (const char* cur = std::getenv("VESPERFORGE_INKLING2_FUSED_MIXING")) {
                had_prev = true;
                prev = cur;
            }
            if (val == nullptr) {
                unsetenv("VESPERFORGE_INKLING2_FUSED_MIXING");
            } else {
                setenv("VESPERFORGE_INKLING2_FUSED_MIXING", val, 1);
            }
        }
        ~ScopedFusedEnv() {
            if (had_prev) {
                setenv("VESPERFORGE_INKLING2_FUSED_MIXING", prev.c_str(), 1);
            } else {
                unsetenv("VESPERFORGE_INKLING2_FUSED_MIXING");
            }
        }
    };

    struct ScopedDefaultDevice {
        mx::Device prev;
        explicit ScopedDefaultDevice(mx::Device next) : prev(mx::default_device()) {
            mx::set_default_device(next);
        }
        ~ScopedDefaultDevice() {
            mx::set_default_device(prev);
        }
    };

    auto check_memcmp = [](const Array& a, const Array& b, const std::string& label) {
        Array ac = mx::contiguous(a);
        Array bc = mx::contiguous(b);
        mx::eval({ac, bc});
        check(ac.shape() == bc.shape() && ac.dtype() == bc.dtype() && ac.nbytes() == bc.nbytes(),
              label + " shape/dtype/nbytes mismatch");
        if (ac.nbytes() == 0) return;
        check(std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0,
              label + " memcmp != 0");
    };

    auto stock_prep = [&](const Array& x, const Array& m) {
        Array xf = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
        Array mf = m.dtype() == mx::float32 ? m : mx::astype(m, mx::float32);
        Array xi = unweighted_rms_inv_f32(xf, eps);
        Array mi = unweighted_rms_inv_f32(mf, eps);
        if (mx::default_device() == mx::Device::gpu) {
            return mc_scale_concat_bf16_metal(xf, xi, mf, mi);
        }
        return mx::astype(mx::concatenate({xf * xi, mf * mi}, -1), mx::bfloat16);
    };

    // 1. Hit counters across eligible widths, env toggle off, unsupported widths, and CPU device.
    for (int d : {128, 1028, 2304, 4096}) {
        const std::vector<int> rows_list = (d == 2304) ? std::vector<int>{1, 17, 65}
                                                       : std::vector<int>{1, 17};
        for (int rows : rows_list) {
            Array x = rand_f32({rows, d}, rng, 1.5f);
            Array m = rand_f32({rows, d}, rng, 1.5f);
            mx::eval({x, m});
            {
                ScopedFusedEnv on(nullptr);
                const uint64_t before = mc_rms_scale_concat_bf16_calls;
                Array got = mc_rms_scale_concat_bf16_metal(x, m, eps);
                check(mc_rms_scale_concat_bf16_calls == before + 1,
                      "mc_rms_scale_concat_bf16_metal must increment hit counter on GPU");
                check_memcmp(got, stock_prep(x, m),
                             "mc_rms_scale_concat GPU M=" + std::to_string(rows) +
                                 " D=" + std::to_string(d));
            }
            {
                ScopedFusedEnv off("0");
                const uint64_t before = mc_rms_scale_concat_bf16_calls;
                Array got = mc_rms_scale_concat_bf16_metal(x, m, eps);
                check(mc_rms_scale_concat_bf16_calls == before,
                      "env toggle 0 must not hit mc_rms_scale_concat_bf16_metal");
                check_memcmp(got, stock_prep(x, m),
                             "mc_rms_scale_concat env=0 M=" + std::to_string(rows) +
                                 " D=" + std::to_string(d));
            }
        }
    }
    for (int d : {8, 64, 130, 132, 256, 512, 1024, 4100}) {
        Array x = rand_f32({8, d}, rng, 1.0f);
        Array m = rand_f32({8, d}, rng, 1.0f);
        mx::eval({x, m});
        ScopedFusedEnv on(nullptr);
        const uint64_t before = mc_rms_scale_concat_bf16_calls;
        Array got = mc_rms_scale_concat_bf16_metal(x, m, eps);
        check(mc_rms_scale_concat_bf16_calls == before,
              "unsupported width must fall back without incrementing counter");
        check_memcmp(got, stock_prep(x, m),
                     "mc_rms_scale_concat unsupported D=" + std::to_string(d));
    }
    // Critical D=256 reduction-order counterexample must stay on stock fallback at 0 ULP.
    {
        constexpr int rows = 64;
        constexpr int d = 256;
        std::vector<float> x_buf(static_cast<size_t>(rows) * d, 0.0f);
        for (int r = 0; r < rows; ++r) {
            const size_t base = static_cast<size_t>(r) * d;
            x_buf[base + 0] = 0x1.fffffep63f;
            for (int c = 128; c <= 131; ++c) {
                x_buf[base + static_cast<size_t>(c)] = 0x1.6p51f;
            }
        }
        Array x_crit(x_buf.data(), {rows, d}, mx::float32);
        Array m_ones = mx::ones({rows, d}, mx::float32);
        mx::eval({x_crit, m_ones});
        ScopedFusedEnv on(nullptr);
        const uint64_t before = mc_rms_scale_concat_bf16_calls;
        Array got = mc_rms_scale_concat_bf16_metal(x_crit, m_ones, eps);
        check(mc_rms_scale_concat_bf16_calls == before,
              "D=256 counterexample must fall back to stock without incrementing counter");
        check_memcmp(got, stock_prep(x_crit, m_ones), "mc_rms_scale_concat D=256 counterexample");
    }
    {
        ScopedFusedEnv on(nullptr);
        ScopedDefaultDevice cpu_dev(mx::Device::cpu);
        Array x = rand_f32({16, 128}, rng, 1.0f);
        Array m = rand_f32({16, 128}, rng, 1.0f);
        mx::eval({x, m});
        const uint64_t before = mc_rms_scale_concat_bf16_calls;
        Array got = mc_rms_scale_concat_bf16_metal(x, m, eps);
        check(mc_rms_scale_concat_bf16_calls == before,
              "CPU device must not hit mc_rms_scale_concat_bf16_metal");
        check_memcmp(got, stock_prep(x, m), "mc_rms_scale_concat CPU fallback");
    }

    // 2. Single-input, single-row isolated extreme values (x_f and m_f isolated separately).
    {
        constexpr int d = 2304;
        const float qnan_val = std::bit_cast<float>(uint32_t{0x7fc11234u});
        const std::vector<std::pair<std::string, float>> extremes = {
            {"pos_zero", 0.0f},
            {"neg_zero", -0.0f},
            {"pos_inf", std::numeric_limits<float>::infinity()},
            {"neg_inf", -std::numeric_limits<float>::infinity()},
            {"qnan", qnan_val},
            {"subnormal", 1e-40f},
            {"max_fin", std::numeric_limits<float>::max()},
            {"bf16_max_bits", std::bit_cast<float>(uint32_t{0x7f7f0000u})},
            {"bf16_max_fin", 65000.0f},
        };
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        std::vector<float> base_a(d), base_b(d);
        for (int i = 0; i < d; ++i) {
            base_a[static_cast<size_t>(i)] = dist(rng);
            base_b[static_cast<size_t>(i)] = dist(rng);
        }
        ScopedFusedEnv on(nullptr);
        for (const auto& [name, val] : extremes) {
            const bool fill_all = (name == "pos_zero" || name == "neg_zero" || name == "subnormal");
            std::vector<float> ext_row = fill_all ? std::vector<float>(d, val) : base_a;
            if (!fill_all) {
                ext_row[7] = val;
            }
            Array ext_arr(ext_row.data(), {1, d}, mx::float32);
            Array fin_arr(base_b.data(), {1, d}, mx::float32);
            mx::eval({ext_arr, fin_arr});

            // Isolate extreme in x_f only.
            const uint64_t b1 = mc_rms_scale_concat_bf16_calls;
            Array got_x = mc_rms_scale_concat_bf16_metal(ext_arr, fin_arr, eps);
            check(mc_rms_scale_concat_bf16_calls == b1 + 1, "isolated x extreme must hit kernel");
            check_memcmp(got_x, stock_prep(ext_arr, fin_arr), "isolated x extreme " + name);

            // Isolate extreme in m_f only.
            const uint64_t b2 = mc_rms_scale_concat_bf16_calls;
            Array got_m = mc_rms_scale_concat_bf16_metal(fin_arr, ext_arr, eps);
            check(mc_rms_scale_concat_bf16_calls == b2 + 1, "isolated m extreme must hit kernel");
            check_memcmp(got_m, stock_prep(fin_arr, ext_arr), "isolated m extreme " + name);
        }
    }

    // 3. Real qNaN buffer pool poison reuse with direct address-hit assertion.
    {
        constexpr int rows = 65;
        constexpr int d = 2304;
        Array x = rand_f32({rows, d}, rng, 1.0f);
        Array m = rand_f32({rows, d}, rng, 1.0f);
        mx::eval({x, m});
        Array ref = stock_prep(x, m);
        mx::eval(ref);
        mx::synchronize();
        mx::clear_cache();

        std::vector<const void*> poisoned;
        {
            const std::vector<mx::bfloat16_t> nan_buf(
                static_cast<size_t>(rows) * (static_cast<size_t>(d) * 2u),
                mx::bfloat16_t(std::numeric_limits<float>::quiet_NaN()));
            std::vector<Array> donors;
            donors.reserve(16);
            for (int i = 0; i < 16; ++i) {
                donors.emplace_back(nan_buf.data(), mx::Shape{rows, d * 2}, mx::bfloat16);
                const void* ptr = donors.back().data<void>();
                check(std::find(poisoned.begin(), poisoned.end(), ptr) == poisoned.end(),
                      "poison donors must occupy distinct buffers");
                poisoned.push_back(ptr);
            }
        }
        ScopedFusedEnv on(nullptr);
        const uint64_t before = mc_rms_scale_concat_bf16_calls;
        Array got = mc_rms_scale_concat_bf16_metal(x, m, eps);
        mx::eval(got);
        mx::synchronize();
        check(mc_rms_scale_concat_bf16_calls == before + 1,
              "poisoned reuse must dispatch mc_rms_scale_concat_bf16_metal");
        check(std::find(poisoned.begin(), poisoned.end(), got.data<void>()) != poisoned.end(),
              "output must reuse poisoned qNaN buffer pool address");
        check_memcmp(got, ref, "mc_rms_scale_concat poisoned pool reuse");
    }

    // 4. Lazy unevaluated mx::slice, raw mx::transpose, and 4-byte offset contiguous views.
    {
        constexpr int rows = 64;
        constexpr int d = 2304;
        Array big_x = rand_f32({rows + 7, d + 9}, rng, 1.25f);
        Array big_m_t = rand_f32({d, rows}, rng, 1.25f);
        Array big_m_t_pad = rand_f32({d + 3, rows + 5}, rng, 1.25f);
        Array flat_x = rand_f32({rows * d + 1}, rng, 1.25f);
        Array flat_m = rand_f32({rows * d + 1}, rng, 1.25f);
        mx::eval({big_x, big_m_t, big_m_t_pad, flat_x, flat_m});

        // Raw col-contiguous transpose matches row-contiguous stock reference (MLX col_reduce differs).
        Array lazy_slice = mx::slice(big_x, {3, 1}, {3 + rows, 1 + d});
        Array lazy_trans = mx::transpose(big_m_t);
        check(!lazy_slice.is_available() && !lazy_trans.is_available(),
              "lazy slice and transpose inputs must be unscheduled before dispatch");

        ScopedFusedEnv on(nullptr);
        const uint64_t before = mc_rms_scale_concat_bf16_calls;
        Array got = mc_rms_scale_concat_bf16_metal(lazy_slice, lazy_trans, eps);
        check(mc_rms_scale_concat_bf16_calls == before + 1,
              "lazy slice and transpose inputs must hit fused kernel");
        check_memcmp(got, stock_prep(mx::contiguous(lazy_slice), mx::contiguous(lazy_trans)),
                     "mc_rms_scale_concat lazy slice and col-contiguous transpose");

        // Raw unevaluated strided transpose graph compared directly without mx::contiguous on ref.
        Array lazy_slice2 = mx::slice(big_x, {2, 3}, {2 + rows, 3 + d});
        Array lazy_strided_trans = mx::transpose(mx::slice(big_m_t_pad, {1, 1}, {1 + d, 1 + rows}));
        check(!lazy_slice2.is_available() && !lazy_strided_trans.is_available(),
              "lazy slice and strided transpose must be unscheduled before dispatch");
        const uint64_t before2 = mc_rms_scale_concat_bf16_calls;
        Array got2 = mc_rms_scale_concat_bf16_metal(lazy_slice2, lazy_strided_trans, eps);
        check(mc_rms_scale_concat_bf16_calls == before2 + 1,
              "lazy slice and strided transpose must hit fused kernel");
        check_memcmp(got2, stock_prep(lazy_slice2, lazy_strided_trans),
                     "mc_rms_scale_concat raw lazy strided transpose");

        Array off4_x = mx::reshape(mx::slice(flat_x, {1}, {1 + rows * d}), {rows, d});
        Array off4_m = mx::reshape(mx::slice(flat_m, {1}, {1 + rows * d}), {rows, d});
        check(!off4_x.is_available() && !off4_m.is_available(),
              "4-byte offset reshaped views must be unscheduled before dispatch");
        const uint64_t before3 = mc_rms_scale_concat_bf16_calls;
        Array got3 = mc_rms_scale_concat_bf16_metal(off4_x, off4_m, eps);
        check(mc_rms_scale_concat_bf16_calls == before3 + 1,
              "4-byte offset reshaped views must hit fused kernel");
        check_memcmp(got3, stock_prep(off4_x, off4_m),
                     "mc_rms_scale_concat 4-byte offset contiguous view");
    }

    // 5. M=2048 3x SWA transient peak-memory reduction, hit count, and 0-ULP output assertions.
    {
        constexpr int rows = 2048;
        constexpr int d = 2304;
        Array a = rand_f32({rows, d}, rng, 0.5f);
        Array mq = rand_f32({rows, d}, rng, 0.5f);
        Array mk = rand_f32({rows, d}, rng, 0.5f);
        Array mv = rand_f32({rows, d}, rng, 0.5f);
        mx::eval({a, mq, mk, mv});

        mx::synchronize();
        mx::clear_cache();
        const size_t stock_active = mx::get_active_memory();
        mx::reset_peak_memory();
        {
            Array a_inv = unweighted_rms_inv_f32(a, eps);
            Array uq = mc_scale_concat_bf16_metal(a, a_inv, mq, unweighted_rms_inv_f32(mq, eps));
            Array uk = mc_scale_concat_bf16_metal(a, a_inv, mk, unweighted_rms_inv_f32(mk, eps));
            Array uv = mc_scale_concat_bf16_metal(a, a_inv, mv, unweighted_rms_inv_f32(mv, eps));
            mx::eval({uq, uk, uv});
            mx::synchronize();
        }
        const size_t stock_extra = mx::get_peak_memory() - stock_active;

        mx::synchronize();
        mx::clear_cache();
        const size_t fused_active = mx::get_active_memory();
        mx::reset_peak_memory();
        Array uq_f(0.0f), uk_f(0.0f), uv_f(0.0f);
        const uint64_t calls_before = mc_rms_scale_concat_bf16_calls;
        {
            ScopedFusedEnv on(nullptr);
            uq_f = mc_rms_scale_concat_bf16_metal(a, mq, eps);
            uk_f = mc_rms_scale_concat_bf16_metal(a, mk, eps);
            uv_f = mc_rms_scale_concat_bf16_metal(a, mv, eps);
            mx::eval({uq_f, uk_f, uv_f});
            mx::synchronize();
        }
        const size_t fused_extra = mx::get_peak_memory() - fused_active;

        const size_t min_drop = 64ull * 1024ull * 1024ull;
        check(stock_extra >= fused_extra && (stock_extra - fused_extra) >= min_drop,
              "M=2048 3x SWA peak memory must drop by at least 64 MiB (stock_extra=" +
                  std::to_string(stock_extra) + ", fused_extra=" + std::to_string(fused_extra) + ")");
        check(mc_rms_scale_concat_bf16_calls == calls_before + 3,
              "M=2048 3x SWA must increment mc_rms_scale_concat_bf16_calls by 3");
        Array a_inv_ref = unweighted_rms_inv_f32(a, eps);
        check_memcmp(uq_f, mc_scale_concat_bf16_metal(a, a_inv_ref, mq, unweighted_rms_inv_f32(mq, eps)),
                     "M=2048 3x SWA uq output parity");
        check_memcmp(uk_f, mc_scale_concat_bf16_metal(a, a_inv_ref, mk, unweighted_rms_inv_f32(mk, eps)),
                     "M=2048 3x SWA uk output parity");
        check_memcmp(uv_f, mc_scale_concat_bf16_metal(a, a_inv_ref, mv, unweighted_rms_inv_f32(mv, eps)),
                     "M=2048 3x SWA uv output parity");
    }

    std::cout << "PASS: mc_rms_scale_concat_bf16_zero_ulp\n";
}

void test_mc_rms_scale_concat_and_moe_wsum_decode_zero_ulp() {
    check(mx::default_device() == mx::Device::gpu, "test requires Metal GPU default device");
    const float eps = 1e-6f;
    std::mt19937 rng(20261225u);

    struct ScopedEnv {
        std::string name;
        bool had_prev = false;
        std::string prev;
        ScopedEnv(const char* env_name, const char* val) : name(env_name) {
            if (const char* cur = std::getenv(name.c_str())) {
                had_prev = true;
                prev = cur;
            }
            if (val == nullptr) {
                unsetenv(name.c_str());
            } else {
                setenv(name.c_str(), val, 1);
            }
        }
        ~ScopedEnv() {
            if (had_prev) {
                setenv(name.c_str(), prev.c_str(), 1);
            } else {
                unsetenv(name.c_str());
            }
        }
    };

    struct ScopedDefaultDevice {
        mx::Device prev;
        explicit ScopedDefaultDevice(mx::Device next) : prev(mx::default_device()) {
            mx::set_default_device(next);
        }
        ~ScopedDefaultDevice() {
            mx::set_default_device(prev);
        }
    };

    auto check_memcmp = [](const Array& a, const Array& b, const std::string& label) {
        Array ac = mx::contiguous(a);
        Array bc = mx::contiguous(b);
        mx::eval({ac, bc});
        check(ac.shape() == bc.shape() && ac.dtype() == bc.dtype() && ac.nbytes() == bc.nbytes(),
              label + " shape/dtype/nbytes mismatch");
        if (ac.nbytes() == 0) return;
        check(std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0,
              label + " memcmp != 0");
    };

    auto stock_mc_rms = [&](const Array& x, const Array& m) {
        Array xf = x.dtype() == mx::float32 ? x : mx::astype(x, mx::float32);
        Array mf = m.dtype() == mx::float32 ? m : mx::astype(m, mx::float32);
        Array xi = unweighted_rms_inv_f32(xf, eps);
        Array mi = unweighted_rms_inv_f32(mf, eps);
        if (mx::default_device() == mx::Device::gpu) {
            return mc_scale_concat_bf16_metal(xf, xi, mf, mi);
        }
        return mx::astype(mx::concatenate({xf * xi, mf * mi}, -1), mx::bfloat16);
    };

    auto stock_moe_wsum = [](const Array& y2, const Array& weights, const Array& ids,
                             const std::optional<Array>& alpha) {
        Array eff_weights = weights;
        if (alpha.has_value()) {
            eff_weights = eff_weights * mx::take(*alpha, ids, 0);
        }
        Array weighted = mx::astype(y2, mx::float32) * mx::expand_dims(eff_weights, -1);
        return mx::astype(mx::sum(weighted, 1), mx::bfloat16);
    };

    auto make_ids = [&](int rows, int k, int n_exp) {
        std::vector<uint32_t> data(static_cast<size_t>(rows) * k);
        std::uniform_int_distribution<uint32_t> dist(0u, static_cast<uint32_t>(n_exp - 1));
        for (auto& v : data) v = dist(rng);
        return Array(data.data(), {rows, k}, mx::uint32);
    };

    // 1. uint16_t raw bit-pattern extreme value readback assertion for mc_rms_scale_concat
    // (M=1,4) and moe_wsum_decode (T=1,4,16), plus dual qNaN payload order and K=2,4,7.
    {
        constexpr int d = 2304;
        const std::vector<uint16_t> raw_bits = {0x7f7fu, 0x8000u, 0x0001u};
        for (int rows : {1, 4}) {
            std::vector<uint16_t> xb(static_cast<size_t>(rows) * d, 0x3f80u);
            std::vector<uint16_t> mb(static_cast<size_t>(rows) * d, 0xbf00u);
            for (int r = 0; r < rows; ++r) {
                const size_t base = static_cast<size_t>(r) * d;
                xb[base + 0] = raw_bits[0];
                xb[base + 1] = raw_bits[1];
                xb[base + 2] = raw_bits[2];
                mb[base + 3] = raw_bits[0];
                mb[base + 4] = raw_bits[1];
                mb[base + 5] = raw_bits[2];
            }
            Array x_bf16(reinterpret_cast<const mx::bfloat16_t*>(xb.data()), {rows, d}, mx::bfloat16);
            Array m_bf16(reinterpret_cast<const mx::bfloat16_t*>(mb.data()), {rows, d}, mx::bfloat16);
            mx::eval({x_bf16, m_bf16});
            const auto* x_raw = reinterpret_cast<const uint16_t*>(x_bf16.data<mx::bfloat16_t>());
            const auto* m_raw = reinterpret_cast<const uint16_t*>(m_bf16.data<mx::bfloat16_t>());
            check(x_raw[0] == 0x7f7fu && x_raw[1] == 0x8000u && x_raw[2] == 0x0001u,
                  "mc_rms_scale_concat x raw uint16_t extreme bit patterns must round-trip");
            check(m_raw[3] == 0x7f7fu && m_raw[4] == 0x8000u && m_raw[5] == 0x0001u,
                  "mc_rms_scale_concat m raw uint16_t extreme bit patterns must round-trip");

            ScopedEnv on("VESPERFORGE_INKLING2_FUSED_MIXING", nullptr);
            const uint64_t before = mc_rms_scale_concat_bf16_calls;
            Array got = mc_rms_scale_concat_bf16_metal(
                mx::astype(x_bf16, mx::float32), mx::astype(m_bf16, mx::float32), eps);
            check(mc_rms_scale_concat_bf16_calls == before + 1,
                  "mc_rms_scale_concat extreme M=" + std::to_string(rows) + " must hit fused kernel");
            check_memcmp(got, stock_mc_rms(mx::astype(x_bf16, mx::float32), mx::astype(m_bf16, mx::float32)),
                         "mc_rms_scale_concat extreme raw bits M=" + std::to_string(rows));
        }

        constexpr int top_k = 8;
        constexpr int n_exp = 128;
        Array alpha = rand_f32({n_exp}, rng, 0.5f) + Array(0.5f, mx::float32);
        mx::eval(alpha);
        for (int t_len : {1, 4, 16}) {
            std::vector<uint16_t> yb(static_cast<size_t>(t_len) * top_k * d, 0x3e00u);
            for (int r = 0; r < t_len; ++r) {
                const size_t base = static_cast<size_t>(r) * top_k * d;
                yb[base + 0] = raw_bits[0];
                yb[base + 1] = raw_bits[1];
                yb[base + 2] = raw_bits[2];
                yb[base + d + 1] = raw_bits[1];
                // Distinct qNaN payloads in both orders to verify op(val, total) parity.
                yb[base + 3] = 0x7fc1u;
                yb[base + d + 3] = 0x7fe2u;
                yb[base + 4] = 0x7fe2u;
                yb[base + d + 4] = 0x7fc1u;
            }
            Array y2(reinterpret_cast<const mx::bfloat16_t*>(yb.data()), {t_len, top_k, d}, mx::bfloat16);
            Array w = rand_f32({t_len, top_k}, rng, 0.25f);
            Array ids = make_ids(t_len, top_k, n_exp);
            mx::eval({y2, w, ids});
            const auto* y_raw = reinterpret_cast<const uint16_t*>(y2.data<mx::bfloat16_t>());
            check(y_raw[0] == 0x7f7fu && y_raw[1] == 0x8000u && y_raw[2] == 0x0001u &&
                      y_raw[3] == 0x7fc1u && y_raw[d + 3] == 0x7fe2u &&
                      y_raw[4] == 0x7fe2u && y_raw[d + 4] == 0x7fc1u,
                  "moe_wsum_decode y2 raw uint16_t extreme and dual qNaN bits must round-trip");

            ScopedEnv on("VESPERFORGE_INKLING2_MOE_WSUM_DECODE", nullptr);
            for (bool with_alpha : {true, false}) {
                const std::optional<Array> opt_a = with_alpha ? std::optional<Array>(alpha) : std::nullopt;
                const uint64_t before = inkling2_moe_wsum_decode_calls.load(std::memory_order_relaxed);
                Array got = inkling2_moe_wsum_decode_metal(y2, w, ids, opt_a);
                check(inkling2_moe_wsum_decode_calls.load(std::memory_order_relaxed) == before + 1,
                      "moe_wsum_decode extreme T=" + std::to_string(t_len) + " must hit fused kernel");
                check_memcmp(got, stock_moe_wsum(y2, w, ids, opt_a),
                             "moe_wsum_decode extreme and dual qNaN T=" + std::to_string(t_len) +
                                 (with_alpha ? " alpha" : " no_alpha"));
            }
        }

        // Positive boundary cases for T=1 with K=2, 4, 7 (<8 elements constant address space).
        for (int k_small : {2, 4, 7}) {
            Array y2_s = mx::astype(rand_f32({1, k_small, d}, rng, 1.0f), mx::bfloat16);
            Array w_s = rand_f32({1, k_small}, rng, 0.5f);
            Array ids_s = make_ids(1, k_small, n_exp);
            mx::eval({y2_s, w_s, ids_s});
            ScopedEnv on("VESPERFORGE_INKLING2_MOE_WSUM_DECODE", nullptr);
            for (bool with_alpha : {true, false}) {
                const std::optional<Array> opt_a = with_alpha ? std::optional<Array>(alpha) : std::nullopt;
                const uint64_t before = inkling2_moe_wsum_decode_calls.load(std::memory_order_relaxed);
                Array got = inkling2_moe_wsum_decode_metal(y2_s, w_s, ids_s, opt_a);
                check(inkling2_moe_wsum_decode_calls.load(std::memory_order_relaxed) == before + 1,
                      "moe_wsum_decode T=1 K=" + std::to_string(k_small) + " must hit fused kernel");
                check_memcmp(got, stock_moe_wsum(y2_s, w_s, ids_s, opt_a),
                             "moe_wsum_decode T=1 K=" + std::to_string(k_small) +
                                 (with_alpha ? " alpha" : " no_alpha"));
            }
        }
    }

    // 2. qNaN physical poison pool hard reuse for mc_rms_scale_concat (M=4) and moe_wsum_decode (T=4).
    {
        constexpr int rows = 4;
        constexpr int d = 2304;
        Array x = rand_f32({rows, d}, rng, 1.0f);
        Array m = rand_f32({rows, d}, rng, 1.0f);
        mx::eval({x, m});
        Array ref_mc = stock_mc_rms(x, m);
        mx::eval(ref_mc);
        mx::synchronize();
        mx::clear_cache();

        std::vector<const void*> mc_poison;
        {
            const std::vector<mx::bfloat16_t> nan_buf(
                static_cast<size_t>(rows) * (static_cast<size_t>(d) * 2u),
                mx::bfloat16_t(std::numeric_limits<float>::quiet_NaN()));
            std::vector<Array> donors;
            donors.reserve(8);
            for (int i = 0; i < 8; ++i) {
                donors.emplace_back(nan_buf.data(), mx::Shape{rows, d * 2}, mx::bfloat16);
                mc_poison.push_back(donors.back().data<void>());
            }
        }
        ScopedEnv on_mc("VESPERFORGE_INKLING2_FUSED_MIXING", nullptr);
        const uint64_t mc_before = mc_rms_scale_concat_bf16_calls;
        Array got_mc = mc_rms_scale_concat_bf16_metal(x, m, eps);
        mx::eval(got_mc);
        mx::synchronize();
        check(mc_rms_scale_concat_bf16_calls == mc_before + 1,
              "mc_rms_scale_concat M=4 poisoned pool test must hit fused kernel");
        check(std::find(mc_poison.begin(), mc_poison.end(), got_mc.data<void>()) != mc_poison.end(),
              "mc_rms_scale_concat M=4 output must reuse poisoned qNaN buffer pool address");
        check_memcmp(got_mc, ref_mc, "mc_rms_scale_concat M=4 poisoned pool reuse");

        constexpr int top_k = 8;
        constexpr int n_exp = 128;
        Array y2 = mx::astype(rand_f32({rows, top_k, d}, rng, 1.0f), mx::bfloat16);
        Array w = rand_f32({rows, top_k}, rng, 0.5f);
        Array ids = make_ids(rows, top_k, n_exp);
        Array alpha = rand_f32({n_exp}, rng, 0.5f) + Array(0.5f, mx::float32);
        mx::eval({y2, w, ids, alpha});
        Array ref_moe = stock_moe_wsum(y2, w, ids, alpha);
        mx::eval(ref_moe);
        mx::synchronize();
        mx::clear_cache();

        std::vector<const void*> moe_poison;
        {
            const std::vector<mx::bfloat16_t> nan_buf(
                static_cast<size_t>(rows) * static_cast<size_t>(d),
                mx::bfloat16_t(std::numeric_limits<float>::quiet_NaN()));
            std::vector<Array> donors;
            donors.reserve(8);
            for (int i = 0; i < 8; ++i) {
                donors.emplace_back(nan_buf.data(), mx::Shape{rows, d}, mx::bfloat16);
                moe_poison.push_back(donors.back().data<void>());
            }
        }
        ScopedEnv on_moe("VESPERFORGE_INKLING2_MOE_WSUM_DECODE", nullptr);
        const uint64_t moe_before = inkling2_moe_wsum_decode_calls.load(std::memory_order_relaxed);
        Array got_moe = inkling2_moe_wsum_decode_metal(y2, w, ids, alpha);
        mx::eval(got_moe);
        mx::synchronize();
        check(inkling2_moe_wsum_decode_calls.load(std::memory_order_relaxed) == moe_before + 1,
              "moe_wsum_decode poisoned pool test must hit fused kernel");
        check(std::find(moe_poison.begin(), moe_poison.end(), got_moe.data<void>()) != moe_poison.end(),
              "moe_wsum_decode T=4 output must reuse poisoned qNaN buffer pool address");
        check_memcmp(got_moe, ref_moe, "moe_wsum_decode T=4 poisoned pool reuse");
    }

    // 3. Non-contiguous lazy slice with stride {1, 2} (strides()[1] == 2) for both operators.
    {
        constexpr int rows = 4;
        constexpr int d = 2304;
        Array base_x = rand_f32({rows, d * 2}, rng, 1.2f);
        Array base_m = rand_f32({rows, d * 2}, rng, 1.2f);
        mx::eval({base_x, base_m});
        Array x_lazy = mx::slice(base_x, {0, 0}, {rows, d * 2}, {1, 2});
        Array m_lazy = mx::slice(base_m, {0, 0}, {rows, d * 2}, {1, 2});
        check(!x_lazy.is_available() && !m_lazy.is_available(),
              "mc_rms_scale_concat stride-2 lazy slices must be unscheduled before dispatch");

        ScopedEnv on_mc("VESPERFORGE_INKLING2_FUSED_MIXING", nullptr);
        const uint64_t mc_before = mc_rms_scale_concat_bf16_calls;
        Array got_mc = mc_rms_scale_concat_bf16_metal(x_lazy, m_lazy, eps);
        mx::eval({got_mc, x_lazy, m_lazy});
        check(mc_rms_scale_concat_bf16_calls == mc_before + 1,
              "mc_rms_scale_concat stride-2 lazy slice must hit fused kernel");
        check(!x_lazy.flags().row_contiguous && x_lazy.strides()[1] == 2 &&
                  !m_lazy.flags().row_contiguous && m_lazy.strides()[1] == 2,
              "mc_rms_scale_concat stride-2 lazy slices must preserve strides()[1] == 2");
        check_memcmp(got_mc, stock_mc_rms(mx::contiguous(x_lazy), mx::contiguous(m_lazy)),
                     "mc_rms_scale_concat stride-2 lazy slice parity");

        constexpr int top_k = 8;
        constexpr int n_exp = 128;
        Array base_y2 = mx::astype(rand_f32({rows, top_k, d * 2}, rng, 1.2f), mx::bfloat16);
        Array base_w = rand_f32({rows, top_k * 2}, rng, 0.5f);
        Array base_ids = make_ids(rows, top_k * 2, n_exp);
        Array base_alpha = rand_f32({n_exp * 2}, rng, 0.5f) + Array(0.5f, mx::float32);
        mx::eval({base_y2, base_w, base_ids, base_alpha});

        Array y2_lazy = mx::slice(base_y2, {0, 0, 0}, {rows, top_k, d * 2}, {1, 1, 2});
        Array w_lazy = mx::slice(base_w, {0, 0}, {rows, top_k * 2}, {1, 2});
        Array ids_lazy = mx::slice(base_ids, {0, 0}, {rows, top_k * 2}, {1, 2});
        Array alpha_lazy = mx::slice(base_alpha, {0}, {n_exp * 2}, {2});
        check(!y2_lazy.is_available() && !w_lazy.is_available() &&
                  !ids_lazy.is_available() && !alpha_lazy.is_available(),
              "moe_wsum_decode stride-2 lazy slices must be unscheduled before dispatch");

        ScopedEnv on_moe("VESPERFORGE_INKLING2_MOE_WSUM_DECODE", nullptr);
        const uint64_t moe_before = inkling2_moe_wsum_decode_calls.load(std::memory_order_relaxed);
        Array got_moe = inkling2_moe_wsum_decode_metal(y2_lazy, w_lazy, ids_lazy, alpha_lazy);
        mx::eval({got_moe, y2_lazy, w_lazy, ids_lazy, alpha_lazy});
        check(inkling2_moe_wsum_decode_calls.load(std::memory_order_relaxed) == moe_before + 1,
              "moe_wsum_decode stride-2 lazy slice must hit fused kernel");
        check(!y2_lazy.flags().row_contiguous && y2_lazy.strides()[2] == 2 &&
                  !w_lazy.flags().row_contiguous && w_lazy.strides()[1] == 2 &&
                  !ids_lazy.flags().row_contiguous && ids_lazy.strides()[1] == 2 &&
                  !alpha_lazy.flags().row_contiguous && alpha_lazy.strides()[0] == 2,
              "moe_wsum_decode stride-2 lazy slices must preserve stride 2");
        check_memcmp(got_moe,
                     stock_moe_wsum(mx::contiguous(y2_lazy), mx::contiguous(w_lazy),
                                    mx::contiguous(ids_lazy), mx::contiguous(alpha_lazy)),
                     "moe_wsum_decode stride-2 lazy slice parity");
    }

    // 4. Single-factor negative cases (0 hits + memcmp == 0) with RAII ScopedEnv.
    {
        constexpr int rows = 4;
        constexpr int top_k = 8;
        constexpr int d = 2304;
        constexpr int n_exp = 128;
        Array y2 = mx::astype(rand_f32({rows, top_k, d}, rng, 1.0f), mx::bfloat16);
        Array w = rand_f32({rows, top_k}, rng, 0.5f);
        Array ids = make_ids(rows, top_k, n_exp);
        Array alpha = rand_f32({n_exp}, rng, 0.5f) + Array(0.5f, mx::float32);
        mx::eval({y2, w, ids, alpha});

        // Env toggle off -> 0 hits.
        {
            ScopedEnv off("VESPERFORGE_INKLING2_MOE_WSUM_DECODE", "0");
            const uint64_t before = inkling2_moe_wsum_decode_calls.load(std::memory_order_relaxed);
            Array got = inkling2_moe_wsum_decode_metal(y2, w, ids, alpha);
            check(inkling2_moe_wsum_decode_calls.load(std::memory_order_relaxed) == before,
                  "moe_wsum_decode env=0 must not hit fused kernel");
            check_memcmp(got, stock_moe_wsum(y2, w, ids, alpha), "moe_wsum_decode env=0 fallback parity");
        }

        // CPU device -> 0 hits.
        {
            ScopedEnv on("VESPERFORGE_INKLING2_MOE_WSUM_DECODE", nullptr);
            ScopedDefaultDevice cpu_dev(mx::Device::cpu);
            const uint64_t before = inkling2_moe_wsum_decode_calls.load(std::memory_order_relaxed);
            Array got = inkling2_moe_wsum_decode_metal(y2, w, ids, alpha);
            check(inkling2_moe_wsum_decode_calls.load(std::memory_order_relaxed) == before,
                  "moe_wsum_decode CPU device must not hit fused kernel");
            check_memcmp(got, stock_moe_wsum(y2, w, ids, alpha), "moe_wsum_decode CPU fallback parity");
        }

        // Unsupported K=1 with -0.0_bf16 (0x8000) -> 0 hits and signed-zero parity.
        {
            ScopedEnv on("VESPERFORGE_INKLING2_MOE_WSUM_DECODE", nullptr);
            std::vector<uint16_t> yb_k1(static_cast<size_t>(rows) * 128u, 0x8000u);
            Array y2_k1(reinterpret_cast<const mx::bfloat16_t*>(yb_k1.data()), {rows, 1, 128}, mx::bfloat16);
            Array w_k1 = mx::ones({rows, 1}, mx::float32);
            Array ids_k1 = make_ids(rows, 1, n_exp);
            mx::eval({y2_k1, w_k1, ids_k1});
            const auto* raw_k1 = reinterpret_cast<const uint16_t*>(y2_k1.data<mx::bfloat16_t>());
            check(raw_k1[0] == 0x8000u, "moe_wsum_decode K=1 -0.0_bf16 bit pattern must round-trip");
            const uint64_t before = inkling2_moe_wsum_decode_calls.load(std::memory_order_relaxed);
            Array got = inkling2_moe_wsum_decode_metal(y2_k1, w_k1, ids_k1, alpha);
            check(inkling2_moe_wsum_decode_calls.load(std::memory_order_relaxed) == before,
                  "moe_wsum_decode K=1 must fall back without hitting fused kernel");
            check_memcmp(got, stock_moe_wsum(y2_k1, w_k1, ids_k1, alpha),
                         "moe_wsum_decode K=1 -0.0_bf16 fallback parity");
        }

        // Unsupported K=9 (> 8) -> 0 hits.
        {
            ScopedEnv on("VESPERFORGE_INKLING2_MOE_WSUM_DECODE", nullptr);
            Array y2_k9 = mx::astype(rand_f32({rows, 9, 128}, rng, 1.0f), mx::bfloat16);
            Array w_k9 = rand_f32({rows, 9}, rng, 0.5f);
            Array ids_k9 = make_ids(rows, 9, n_exp);
            mx::eval({y2_k9, w_k9, ids_k9});
            const uint64_t before = inkling2_moe_wsum_decode_calls.load(std::memory_order_relaxed);
            Array got = inkling2_moe_wsum_decode_metal(y2_k9, w_k9, ids_k9, alpha);
            check(inkling2_moe_wsum_decode_calls.load(std::memory_order_relaxed) == before,
                  "moe_wsum_decode K=9 must fall back without hitting fused kernel");
            check_memcmp(got, stock_moe_wsum(y2_k9, w_k9, ids_k9, alpha),
                         "moe_wsum_decode K=9 fallback parity");
        }

        // Unsupported y2 dtype (float32) -> 0 hits.
        {
            ScopedEnv on("VESPERFORGE_INKLING2_MOE_WSUM_DECODE", nullptr);
            Array y2_f32 = rand_f32({rows, top_k, 128}, rng, 1.0f);
            mx::eval(y2_f32);
            const uint64_t before = inkling2_moe_wsum_decode_calls.load(std::memory_order_relaxed);
            Array got = inkling2_moe_wsum_decode_metal(y2_f32, w, ids, alpha);
            check(inkling2_moe_wsum_decode_calls.load(std::memory_order_relaxed) == before,
                  "moe_wsum_decode float32 y2 must fall back without hitting fused kernel");
            check_memcmp(got, stock_moe_wsum(y2_f32, w, ids, alpha),
                         "moe_wsum_decode float32 fallback parity");
        }

        // Full trunk short prefill and W=4 decode dispatch hit counts (sampled separately) and env=0 parity.
        {
            auto cfg = Inkling2Config::mini_synthetic();
            auto model = build_synthetic_model(cfg, 9103);
            std::vector<int32_t> prompt = {1, 5, 9, 13, 17, 21, 25, 29};
            std::vector<int32_t> dec_toks = {2, 6, 10, 14};
            Array stock_dec(0.0f), fused_dec(0.0f);
            {
                ScopedEnv off("VESPERFORGE_INKLING2_MOE_WSUM_DECODE", "0");
                const uint64_t before_pf = inkling2_moe_wsum_decode_calls.load(std::memory_order_relaxed);
                Inkling2Session s0(cfg), s1(cfg), s2(cfg), s3(cfg);
                for (auto* sp : {&s0, &s1, &s2, &s3}) {
                    Array sp_out = forward_prefill(model, *sp, prompt, vf::precision::exact);
                    mx::eval(sp_out);
                }
                mx::synchronize();
                const uint64_t before_dec = inkling2_moe_wsum_decode_calls.load(std::memory_order_relaxed);
                check(before_dec == before_pf,
                      "full trunk short prefill with env=0 must not hit moe_wsum_decode");
                std::vector<Inkling2Session*> batch = {&s0, &s1, &s2, &s3};
                stock_dec = forward_decode_batch(model, batch, dec_toks, vf::precision::exact);
                mx::eval(stock_dec);
                mx::synchronize();
                check(inkling2_moe_wsum_decode_calls.load(std::memory_order_relaxed) == before_dec,
                      "full trunk W=4 decode with env=0 must not hit moe_wsum_decode");
            }
            {
                ScopedEnv on("VESPERFORGE_INKLING2_MOE_WSUM_DECODE", nullptr);
                const uint64_t before_pf = inkling2_moe_wsum_decode_calls.load(std::memory_order_relaxed);
                Inkling2Session s0(cfg), s1(cfg), s2(cfg), s3(cfg);
                for (auto* sp : {&s0, &s1, &s2, &s3}) {
                    Array sp_out = forward_prefill(model, *sp, prompt, vf::precision::exact);
                    mx::eval(sp_out);
                }
                mx::synchronize();
                const uint64_t before_dec = inkling2_moe_wsum_decode_calls.load(std::memory_order_relaxed);
                check(before_dec > before_pf,
                      "full trunk short prefill rows=8 must hit moe_wsum_decode");
                std::vector<Inkling2Session*> batch = {&s0, &s1, &s2, &s3};
                fused_dec = forward_decode_batch(model, batch, dec_toks, vf::precision::exact);
                mx::eval(fused_dec);
                mx::synchronize();
                check(inkling2_moe_wsum_decode_calls.load(std::memory_order_relaxed) > before_dec,
                      "full trunk W=4 decode must hit moe_wsum_decode");
            }
            check_memcmp(fused_dec, stock_dec, "full trunk W=4 decode moe_wsum_decode fused vs stock");
        }
    }

    std::cout << "PASS: mc_rms_scale_concat_and_moe_wsum_decode_zero_ulp\n";
}

// Synthetic Inkling-2 (no DSpark) + external DFlash2 + HistoryCopyDraft end-to-end 0-ULP parity.
void test_external_dflash2_and_copy_history_zero_ulp() {
    auto cfg = Inkling2Config::mini_synthetic();
    cfg.has_mtp = false;  // Prove zero dependency on built-in DSpark weights.
    auto model = build_synthetic_model(cfg, 9401);
    check(!model.mtp.has_value(), "external DFlash2 fixture must not load DSpark");

    auto greedy_argmax = [](const Array& logits) -> uint32_t {
        Array idx = mx::argmax(logits, -1);
        mx::eval(idx);
        return idx.data<uint32_t>()[0];
    };

    auto check_memcmp = [](const Array& a, const Array& b, const std::string& label) {
        Array ca = mx::contiguous(a);
        Array cb = mx::contiguous(b);
        mx::eval({ca, cb});
        check(ca.shape() == cb.shape() && ca.dtype() == cb.dtype() && ca.nbytes() == cb.nbytes(),
              label + ": shape/dtype mismatch");
        check(std::memcmp(ca.data<uint8_t>(), cb.data<uint8_t>(), ca.nbytes()) == 0,
              label + ": bit mismatch");
    };

    auto run_plain_baseline = [&](const std::vector<int32_t>& prompt, int steps) -> std::vector<uint32_t> {
        Inkling2Session sess(cfg);
        Array pre_logits = forward_prefill(model, sess, prompt, vf::precision::exact);
        uint32_t tok = greedy_argmax(pre_logits);
        std::vector<uint32_t> out;
        out.reserve(static_cast<size_t>(steps));
        for (int s = 0; s < steps; ++s) {
            out.push_back(tok);
            if (s + 1 < steps) {
                std::vector<Inkling2Session*> lanes{&sess};
                int32_t tok_i32 = static_cast<int32_t>(tok);
                Array dec = forward_decode_batch(model, lanes, {&tok_i32, 1}, vf::precision::exact);
                tok = greedy_argmax(dec);
            }
        }
        return out;
    };

    std::vector<int32_t> long_prompt;
    for (int i = 0; i < 24; ++i) {
        long_prompt.push_back((i * 7 + 3) % (cfg.unpadded_vocab_size - 4));
    }
    constexpr int gen_steps = 16;
    const auto baseline_long = run_plain_baseline(long_prompt, gen_steps);

    // Build a matching synthetic DFlash2 model targeting visits {1, 7, 13, 16} with softcap after
    // correction. Align norm.weight with unembed[favored_tok] / sign(mask_embed) and keep layer
    // residual weights small so favored_tok is deterministically proposed and accepted.
    auto make_dflash_model = [&](uint32_t favored_tok, int valid_vocab, int max_pos, int block_size = 4) {
        vf::dflash2::DFlash2Config dcfg;
        dcfg.num_hidden_layers = 2;
        dcfg.block_size = block_size;
        dcfg.hidden_size = cfg.hidden_size;
        dcfg.intermediate_size = 128;
        dcfg.num_attention_heads = 4;
        dcfg.num_key_value_heads = 2;
        dcfg.head_dim = 32;
        dcfg.sliding_window = 16;
        dcfg.conv_kernel_size = 2;
        dcfg.conv_group_size = 16;
        dcfg.selector_rank = 16;
        dcfg.selector_top_k = 8;
        dcfg.vocab_size = cfg.vocab_size;
        dcfg.valid_vocab_size = valid_vocab;
        dcfg.mask_token_id = std::min(valid_vocab - 1, cfg.unpadded_vocab_size - 2);
        dcfg.max_position_embeddings = max_pos;
        dcfg.rope_theta = 10000.0f;
        dcfg.rms_norm_eps = cfg.rms_norm_eps;
        dcfg.final_logit_softcapping = cfg.final_logit_softcapping;
        dcfg.is_causal = false;
        dcfg.tap_adapter = vf::dflash2::TapAdapter::InklingUnrolled;
        dcfg.target_layer_ids = {1, 7, 13, cfg.num_visits()};

        std::mt19937 rng(9402);
        auto bf16_t = [&](const mx::Shape& shape, float scale) {
            return mx::astype(rand_f32(shape, rng, scale), mx::bfloat16);
        };
        auto gamma_t = [&](int dim) {
            std::uniform_real_distribution<float> dist(0.9f, 1.1f);
            std::vector<float> vals(static_cast<size_t>(dim));
            for (float& v : vals) v = dist(rng);
            return mx::astype(Array(vals.data(), {dim}, mx::float32), mx::bfloat16);
        };

        const int D = dcfg.hidden_size;
        const int I = dcfg.intermediate_size;
        const int32_t mask_id = dcfg.mask_token_id;
        Array mask_emb = mx::astype(embed_tokens_norm(model, {&mask_id, 1}), mx::float32);
        Array u_row = mx::astype(
            mx::slice(model.unembed, {static_cast<int>(favored_tok), 0},
                      {static_cast<int>(favored_tok) + 1, D}),
            mx::float32);
        mx::eval({mask_emb, u_row});
        const float* m_ptr = mask_emb.data<float>();
        const float* u_ptr = u_row.data<float>();
        std::vector<float> norm_w(static_cast<size_t>(D));
        for (int i = 0; i < D; ++i) {
            const float sgn = m_ptr[i] >= 0.0f ? 1.0f : -1.0f;
            norm_w[static_cast<size_t>(i)] = sgn * u_ptr[i] * 8.0f;
        }

        std::unordered_map<std::string, Array> dtensors;
        dtensors.emplace("fc.weight", bf16_t({D, dcfg.tap_in_dim()}, 0.02f));
        dtensors.emplace("hidden_norm.weight", gamma_t(D));
        dtensors.emplace("norm.weight", mx::astype(Array(norm_w.data(), {D}, mx::float32), mx::bfloat16));
        dtensors.emplace("candidate_selector.hidden_projection.weight",
                         mx::zeros({dcfg.selector_rank, D}, mx::bfloat16));
        dtensors.emplace("candidate_selector.predecessor_codebook",
                         mx::zeros({dcfg.vocab_size, dcfg.selector_rank}, mx::bfloat16));
        dtensors.emplace("candidate_selector.successor_codebook",
                         mx::zeros({dcfg.vocab_size, dcfg.selector_rank}, mx::bfloat16));
        for (int l = 0; l < dcfg.num_hidden_layers; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            dtensors.emplace(p + "input_layernorm.weight", gamma_t(D));
            dtensors.emplace(p + "attention_conv.base_kernel", bf16_t({2, dcfg.conv_kernel_size, D}, 0.01f));
            dtensors.emplace(p + "attention_conv.kernel_projection.weight", bf16_t({dcfg.conv_proj_dim(), D}, 0.01f));
            dtensors.emplace(p + "self_attn.q_proj.weight", bf16_t({dcfg.q_dim(), D}, 0.02f));
            dtensors.emplace(p + "self_attn.k_proj.weight", bf16_t({dcfg.kv_dim(), D}, 0.02f));
            dtensors.emplace(p + "self_attn.v_proj.weight", bf16_t({dcfg.kv_dim(), D}, 0.02f));
            dtensors.emplace(p + "self_attn.o_proj.weight", bf16_t({D, dcfg.q_dim()}, 0.002f));
            dtensors.emplace(p + "self_attn.q_norm.weight", gamma_t(dcfg.head_dim));
            dtensors.emplace(p + "self_attn.k_norm.weight", gamma_t(dcfg.head_dim));
            dtensors.emplace(p + "post_attention_layernorm.weight", gamma_t(D));
            dtensors.emplace(p + "mlp_conv.base_kernel", bf16_t({2, dcfg.conv_kernel_size, D}, 0.01f));
            dtensors.emplace(p + "mlp_conv.kernel_projection.weight", bf16_t({dcfg.conv_proj_dim(), D}, 0.01f));
            dtensors.emplace(p + "mlp.gate_proj.weight", bf16_t({I, D}, 0.02f));
            dtensors.emplace(p + "mlp.up_proj.weight", bf16_t({I, D}, 0.02f));
            dtensors.emplace(p + "mlp.down_proj.weight", bf16_t({D, I}, 0.002f));
        }
        return std::make_shared<const vf::dflash2::DFlash2Model>(
            vf::dflash2::DFlash2Model::load(dcfg, std::move(dtensors), vf::dflash2::DraftQuant::Bf16));
    };

    auto dmodel = make_dflash_model(baseline_long[1], cfg.unpadded_vocab_size, cfg.max_position_embeddings);

    // 1. Pruned prefill (> sliding_window) with VESPERFORGE_INKLING2_PRUNE_LAST_VISIT skips the
    // first 8 rows of final output while matching the unpruned tail taps, logits, and DFlash2 KV.
    {
        struct ScopedPruneVisitEnv {
            std::string prev;
            bool had = false;
            explicit ScopedPruneVisitEnv(const char* val) {
                if (const char* cur = std::getenv("VESPERFORGE_INKLING2_PRUNE_LAST_VISIT")) {
                    had = true;
                    prev = cur;
                }
                if (val) setenv("VESPERFORGE_INKLING2_PRUNE_LAST_VISIT", val, 1);
                else unsetenv("VESPERFORGE_INKLING2_PRUNE_LAST_VISIT");
            }
            ~ScopedPruneVisitEnv() {
                if (had) setenv("VESPERFORGE_INKLING2_PRUNE_LAST_VISIT", prev.c_str(), 1);
                else unsetenv("VESPERFORGE_INKLING2_PRUNE_LAST_VISIT");
            }
        };

        Array logits_pruned(0.0f), logits_unpruned(0.0f);
        Array tail_pruned(0.0f), tail_unpruned(0.0f);
        Array ring_pruned(0.0f), ring_unpruned(0.0f);
        std::vector<uint32_t> prop_pruned, prop_unpruned;

        for (int unpruned = 0; unpruned <= 1; ++unpruned) {
            ScopedPruneVisitEnv env(unpruned ? "0" : "1");
            Inkling2Session sess(cfg);
            vf::Inkling2DFlash2Session df(dmodel, cfg);
            sess.set_external_taps(df.tap_spec());
            df.set_expected_prompt_tokens(static_cast<int>(long_prompt.size()));
            Array pre = forward_prefill(model, sess, long_prompt, vf::precision::exact);
            uint32_t first = greedy_argmax(pre);
            auto taps = sess.take_external_taps();
            check(taps.size() == 4, "expected four captured external taps");
            Array final_tap = taps[3];
            Array head_part = mx::slice(final_tap, {0, 0}, {8, cfg.hidden_size});
            Array tail_part = mx::slice(final_tap, {8, 0}, {24, cfg.hidden_size});
            Array head_max = mx::max(mx::abs(mx::astype(head_part, mx::float32)));
            mx::eval({head_max, tail_part});
            if (!unpruned) {
                check(head_max.item<float>() == 0.0f,
                      "pruned Visit 47 must skip the first 8 rows of final output");
                logits_pruned = pre;
                tail_pruned = tail_part;
            } else {
                check(head_max.item<float>() > 0.0f,
                      "unpruned Visit 47 must compute non-zero prefix rows");
                logits_unpruned = pre;
                tail_unpruned = tail_part;
            }
            df.commit_taps(std::move(taps), 0, static_cast<int>(long_prompt.size()), true);
            check(df.state.next_pos == static_cast<int>(long_prompt.size()),
                  "prefill tap commit must advance DFlash2 next_pos to prompt length");
            check(df.propose(model, first, static_cast<int32_t>(long_prompt.size()), {}),
                  "initial DFlash2 proposal must arm");
            for (uint32_t dt : df.pending_draft.draft_tokens) {
                check(dt < static_cast<uint32_t>(cfg.unpadded_vocab_size),
                      "DFlash2 draft token must stay inside unpadded vocabulary");
            }
            if (!unpruned) {
                ring_pruned = df.state.ring;
                prop_pruned = df.pending_draft.draft_tokens;
            } else {
                ring_unpruned = df.state.ring;
                prop_unpruned = df.pending_draft.draft_tokens;
            }
        }
        check_memcmp(logits_pruned, logits_unpruned, "pruned vs unpruned prefill logits");
        check_memcmp(tail_pruned, tail_unpruned, "pruned vs unpruned retained 16-row final tap");
        check_memcmp(ring_pruned, ring_unpruned, "pruned vs unpruned committed DFlash2 KV ring");
        check(prop_pruned == prop_unpruned,
              "pruned Visit 47 r_out tap capture must match unpruned prefill draft proposal");
    }

    // 2. DFlash2 alone (CopyHistory disabled) achieves 0-ULP parity and deterministic acceptance.
    {
        Inkling2Session sess(cfg);
        vf::Inkling2DFlash2Session df(dmodel, cfg);
        sess.set_external_taps(df.tap_spec());
        df.set_expected_prompt_tokens(static_cast<int>(long_prompt.size()));
        Array pre = forward_prefill(model, sess, long_prompt, vf::precision::exact);
        uint32_t next_tok = greedy_argmax(pre);
        df.commit_taps(sess.take_external_taps(), 0, static_cast<int>(long_prompt.size()), true);

        std::optional<vf::HistoryCopyDraft> no_copy;
        check(df.maybe_prepropose(model, no_copy, next_tok, static_cast<int32_t>(long_prompt.size()), {}),
              "pre-proposal must arm when CopyHistory is disabled");
        check(df.stats.propose_calls == 1, "disabled CopyHistory must run one post-prefill propose");

        std::vector<uint32_t> got;
        got.push_back(next_tok);
        std::vector<uint32_t> step_out;
        while (static_cast<int>(got.size()) < gen_steps) {
            const int remaining = gen_steps - static_cast<int>(got.size());
            const int32_t pos = sess.position();
            df.verify_step(model, sess, no_copy, next_tok, pos, remaining,
                           cfg.max_position_embeddings, {}, step_out);
            check(df.state.next_pos == sess.position(),
                  "DFlash2 KV next_pos must track trunk position on every step");
            for (uint32_t t : step_out) {
                got.push_back(t);
            }
            next_tok = got.back();
        }
        check(got == baseline_long, "Inkling-2 external DFlash2 W=1 greedy must match baseline at 0-ULP");
        check(df.stats.verify_steps > 0 && df.stats.draft_tokens > 0 && df.stats.accepted > 0 &&
              df.stats.propose_calls > 0,
              "Inkling-2 external DFlash2 must execute draft, verify, and accept > 0 tokens");
    }

    // 3. Orthogonal HistoryCopyDraft + external DFlash2 chaining:
    // Verify post-prefill maybe_prepropose defers (propose_calls == 0), step 0 hits CopyHistory
    // with accepted == 2 and kept == 3 while keeping propose_calls == 0, then divergence resumes
    // DFlash2 with accepted > 0 and bit-identical DFlash2 KV ring vs DFlash2-only run.
    std::vector<int32_t> copy_prompt(28);
    for (size_t i = 0; i < copy_prompt.size(); ++i) {
        copy_prompt[i] = static_cast<int32_t>((i * 5 + 7) % (cfg.unpadded_vocab_size - 4));
    }
    const auto baseline_copy = run_plain_baseline(copy_prompt, gen_steps);
    auto dmodel_copy = make_dflash_model(baseline_copy[4], cfg.unpadded_vocab_size, cfg.max_position_embeddings);

    std::vector<uint32_t> seeded_history;
    seeded_history.reserve(copy_prompt.size());
    for (uint32_t i = 0; i < 12; ++i) seeded_history.push_back(10u + i);
    seeded_history.push_back(baseline_copy[0]);
    seeded_history.push_back(baseline_copy[1]);
    seeded_history.push_back(baseline_copy[2]);
    seeded_history.push_back((baseline_copy[3] + 1u) % static_cast<uint32_t>(cfg.unpadded_vocab_size - 4));
    for (uint32_t i = 0; i < 12; ++i) seeded_history.push_back(10u + i);

    // Reference DFlash2-only run on copy_prompt for bit-exact KV ring parity check.
    Array ref_copy_ring(0.0f);
    {
        Inkling2Session ref_sess(cfg);
        vf::Inkling2DFlash2Session ref_df(dmodel_copy, cfg);
        ref_sess.set_external_taps(ref_df.tap_spec());
        ref_df.set_expected_prompt_tokens(static_cast<int>(copy_prompt.size()));
        Array pre = forward_prefill(model, ref_sess, copy_prompt, vf::precision::exact);
        uint32_t tok = greedy_argmax(pre);
        ref_df.commit_taps(ref_sess.take_external_taps(), 0, static_cast<int>(copy_prompt.size()), true);
        std::optional<vf::HistoryCopyDraft> no_copy;
        std::vector<uint32_t> out{tok};
        std::vector<uint32_t> step_out;
        while (static_cast<int>(out.size()) < gen_steps) {
            const int rem = gen_steps - static_cast<int>(out.size());
            ref_df.verify_step(model, ref_sess, no_copy, tok, ref_sess.position(), rem,
                               cfg.max_position_embeddings, {}, step_out);
            for (uint32_t t : step_out) out.push_back(t);
            tok = out.back();
        }
        check(out == baseline_copy, "DFlash2-only reference on copy_prompt must match baseline at 0-ULP");
        ref_copy_ring = ref_df.state.ring;
    }

    {
        Inkling2Session chained_sess(cfg);
        vf::Inkling2DFlash2Session chained_df(dmodel_copy, cfg);
        chained_sess.set_external_taps(chained_df.tap_spec());
        std::optional<vf::HistoryCopyDraft> chained_copy;
        chained_copy.emplace();
        chained_copy->restart(0);

        chained_df.set_expected_prompt_tokens(static_cast<int>(copy_prompt.size()));
        Array pre = forward_prefill(model, chained_sess, copy_prompt, vf::precision::exact);
        uint32_t next_tok = greedy_argmax(pre);
        chained_df.commit_taps(chained_sess.take_external_taps(), 0, static_cast<int>(copy_prompt.size()), true);
        chained_copy->restore(seeded_history, chained_sess.position());

        check(!chained_df.maybe_prepropose(model, chained_copy, next_tok, chained_sess.position(), {}),
              "post-prefill prepropose must defer when CopyHistory is enabled");
        check(chained_df.stats.propose_calls == 0,
              "deferred prepropose must record zero DFlash2 propose calls");

        std::vector<uint32_t> got{next_tok};
        std::vector<uint32_t> step_out;

        // Step 0: CopyHistory hits (2 accepted drafts, 3 kept tokens) with zero DFlash2 propose.
        chained_df.verify_step(model, chained_sess, chained_copy, next_tok, chained_sess.position(),
                               gen_steps - 1, cfg.max_position_embeddings, {}, step_out);
        check(chained_copy->stats.steps == 1 && chained_copy->stats.accepted == 2 &&
              step_out.size() == 3 && chained_df.stats.propose_calls == 0,
              "step 0 CopyHistory hit must accept 2 drafts, keep 3 rows, and skip DFlash2 propose");
        check(chained_df.state.next_pos == chained_sess.position(),
              "CopyHistory hit must advance DFlash2 KV next_pos");
        for (uint32_t t : step_out) got.push_back(t);
        next_tok = got.back();

        // Remaining steps: history diverges so DFlash2 takes over and accepts favored token.
        while (static_cast<int>(got.size()) < gen_steps) {
            const int rem = gen_steps - static_cast<int>(got.size());
            chained_df.verify_step(model, chained_sess, chained_copy, next_tok, chained_sess.position(),
                                   rem, cfg.max_position_embeddings, {}, step_out);
            check(chained_df.state.next_pos == chained_sess.position(),
                  "chained CopyHistory and DFlash2 KV next_pos must stay aligned");
            for (uint32_t t : step_out) got.push_back(t);
            next_tok = got.back();
        }
        check(got == baseline_copy, "chained CopyHistory + DFlash2 must match baseline at 0-ULP");
        check(chained_df.stats.verify_steps > 0 && chained_df.stats.propose_calls > 0 &&
              chained_df.stats.accepted > 0,
              "chained run must resume DFlash2 drafting and accept tokens after divergence");
        check_memcmp(chained_df.state.ring, ref_copy_ring,
                     "chained CopyHistory + DFlash2 KV ring must match DFlash2-only ring bit for bit");
    }

    // 4. Single-row non-finite logits rollback preserves trunk position, KV, SConv, DFlash2, and history_copy.
    {
        Inkling2Session nan_sess(cfg);
        vf::Inkling2DFlash2Session nan_df(dmodel, cfg);
        nan_sess.set_external_taps(nan_df.tap_spec());
        std::optional<vf::HistoryCopyDraft> nan_copy;
        nan_copy.emplace();
        nan_copy->restart(0);

        Array pre = forward_prefill(model, nan_sess, long_prompt, vf::precision::exact);
        uint32_t tok = greedy_argmax(pre);
        nan_df.commit_taps(nan_sess.take_external_taps(), 0, static_cast<int>(long_prompt.size()), true);
        std::vector<uint32_t> prompt_u32(long_prompt.begin(), long_prompt.end());
        nan_copy->append(prompt_u32);

        const int pos_before = nan_sess.position();
        const auto mark_before = nan_sess.capture_step_mark(true);
        const int df_next_before = nan_df.state.next_pos;
        const auto df_stats_before = nan_df.stats;
        const auto copy_stats_before = nan_copy->stats;

        Inkling2Model nan_model = model;
        nan_model.unembed = mx::full(model.unembed.shape(), std::numeric_limits<float>::quiet_NaN(), mx::bfloat16);
        mx::eval(nan_model.unembed);

        bool threw = false;
        std::vector<uint32_t> step_out;
        try {
            nan_df.verify_step(nan_model, nan_sess, nan_copy, tok, pos_before, 1,
                               cfg.max_position_embeddings, {}, step_out);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        check(threw, "single-row NaN logits must throw");
        check(nan_sess.position() == pos_before, "NaN single-row rollback must preserve trunk position");
        check(nan_df.state.next_pos == df_next_before, "NaN single-row rollback must preserve DFlash2 next_pos");
        check(nan_df.stats.committed == df_stats_before.committed &&
              nan_df.stats.verify_steps == df_stats_before.verify_steps,
              "NaN single-row rollback must preserve DFlash2 stats");
        check(nan_copy->stats.steps == copy_stats_before.steps &&
              nan_copy->stats.committed == copy_stats_before.committed,
              "NaN single-row rollback must preserve HistoryCopyDraft stats");
        for (int cid = 0; cid < cfg.num_visits(); ++cid) {
            check(nan_sess.kv_slot(cid).length() == mark_before.kv_lengths[static_cast<size_t>(cid)],
                  "NaN single-row rollback must restore KV lengths");
            check_memcmp(nan_sess.sconv_state(cid).k_conv, mark_before.sconv_states[static_cast<size_t>(cid)].k_conv,
                         "NaN single-row rollback must restore k_conv");
            check_memcmp(nan_sess.sconv_state(cid).mlp_conv, mark_before.sconv_states[static_cast<size_t>(cid)].mlp_conv,
                         "NaN single-row rollback must restore mlp_conv");
        }
        // Verify history_copy base + length stayed aligned with pos_before by running a valid step next.
        nan_df.verify_step(model, nan_sess, nan_copy, tok, pos_before, 1,
                           cfg.max_position_embeddings, {}, step_out);
        check(step_out.size() == 1 && step_out[0] == baseline_long[1],
              "session after NaN single-row rollback must continue matching baseline at 0-ULP");
    }

    // 5. Short valid_vocab_size is rejected, and short draft max_position_embeddings exits cleanly.
    {
        auto short_vocab_model = make_dflash_model(baseline_long[1], cfg.unpadded_vocab_size - 1,
                                                   cfg.max_position_embeddings);
        bool rejected = false;
        try {
            vf::Inkling2DFlash2Session bad(short_vocab_model, cfg);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected, "Inkling2DFlash2Session must reject valid_vocab_size smaller than unpadded vocab");

        const int short_ctx = static_cast<int>(long_prompt.size()) + 2;
        auto short_ctx_model = make_dflash_model(baseline_long[1], cfg.unpadded_vocab_size, short_ctx);
        Inkling2Session ctx_sess(cfg);
        vf::Inkling2DFlash2Session ctx_df(short_ctx_model, cfg);
        ctx_sess.set_external_taps(ctx_df.tap_spec());
        Array pre = forward_prefill(model, ctx_sess, long_prompt, vf::precision::exact);
        uint32_t tok = greedy_argmax(pre);
        ctx_df.commit_taps(ctx_sess.take_external_taps(), 0, static_cast<int>(long_prompt.size()), true);
        std::optional<vf::HistoryCopyDraft> no_copy;
        std::vector<uint32_t> got{tok};
        std::vector<uint32_t> step_out;
        for (int step = 0; step < 5; ++step) {
            if (ctx_df.valid) {
                ctx_df.verify_step(model, ctx_sess, no_copy, tok, ctx_sess.position(),
                                   5 - step, cfg.max_position_embeddings, {}, step_out);
                for (uint32_t t : step_out) got.push_back(t);
            } else {
                std::vector<Inkling2Session*> lanes{&ctx_sess};
                int32_t tok_i32 = static_cast<int32_t>(tok);
                Array dec = forward_decode_batch(model, lanes, {&tok_i32, 1}, vf::precision::exact);
                got.push_back(greedy_argmax(dec));
            }
            tok = got.back();
        }
        check(!ctx_df.valid && !ctx_sess.has_external_taps(),
              "short draft max_position_embeddings must cleanly exit DFlash2 without throwing");
        for (size_t i = 0; i < got.size(); ++i) {
            check(got[i] == baseline_long[i], "short-context DFlash2 exit must preserve 0-ULP parity");
        }
    }

    // 6. Multi-chunk prefill with remaining_after > 0 skips Visit 47 pruned zero rows via
    // valid_tail_start, auto-clears expected_prompt_tokens, matches oneshot DFlash2 KV ring
    // bit for bit, and preserves 0-ULP multi-step decode parity.
    {
        Inkling2Session chunk_sess(cfg);
        vf::Inkling2DFlash2Session chunk_df(dmodel_copy, cfg);
        chunk_sess.set_external_taps(chunk_df.tap_spec());
        chunk_df.set_expected_prompt_tokens(static_cast<int>(copy_prompt.size()));

        const int split = 16;
        const int rem1 = static_cast<int>(copy_prompt.size()) - split;
        (void)forward_prefill(model, chunk_sess,
                              std::span<const int32_t>(copy_prompt).first(split),
                              vf::precision::exact, false, rem1, false);
        int tail1 = 0;
        auto taps1 = chunk_sess.take_external_taps(&tail1);
        check(tail1 == 12, "chunk 1 with remaining_after=12 and window=16 must report valid_tail_start=12");
        chunk_df.commit_taps(std::move(taps1), 0, split, true, tail1);
        check(chunk_df.state.valid_count == 4 && chunk_df.state.next_pos == split,
              "chunk 1 commit must keep only the 4 unpruned tail rows without zero placeholders");

        Array pre2 = forward_prefill(model, chunk_sess,
                                     std::span<const int32_t>(copy_prompt).subspan(split),
                                     vf::precision::exact, false, 0, true);
        int tail2 = 0;
        auto taps2 = chunk_sess.take_external_taps(&tail2);
        check(tail2 == 0, "final chunk inside window must have valid_tail_start=0");
        chunk_df.commit_taps(std::move(taps2), split, rem1, true, tail2);
        check(chunk_df.expected_prompt_tokens == 0,
              "final prefill chunk must clear expected_prompt_tokens");
        check(chunk_df.state.valid_count == 16 && chunk_df.state.next_pos == static_cast<int>(copy_prompt.size()),
              "multi-chunk prefill must fill the 16-row DFlash2 ring cleanly");

        uint32_t tok = greedy_argmax(pre2);
        std::optional<vf::HistoryCopyDraft> no_copy;
        std::vector<uint32_t> got{tok};
        std::vector<uint32_t> step_out;
        while (static_cast<int>(got.size()) < gen_steps) {
            const int rem = gen_steps - static_cast<int>(got.size());
            chunk_df.verify_step(model, chunk_sess, no_copy, tok, chunk_sess.position(), rem,
                                 cfg.max_position_embeddings, {}, step_out);
            for (uint32_t t : step_out) got.push_back(t);
            tok = got.back();
        }
        check(got == baseline_copy, "multi-chunk prefill + DFlash2 must match baseline at 0-ULP");
        check_memcmp(chunk_df.state.ring, ref_copy_ring,
                     "multi-chunk prefill + DFlash2 KV ring must match oneshot ring bit for bit");
    }

    // 7. From 256K context the verified draft rows follow the DSpark cap and copies follow the copy
    // cap. Below it an eight-row block stays whole. Every step matches single-row decode at 0 ULP.
    {
        constexpr int threshold = kInkling2DsparkLongContextPos;
        constexpr int far = 1000000;
        constexpr int block = 8;
        constexpr int steps = 11;
        auto long_model = model;
        long_model.config.max_position_embeddings = 1048576;
        long_model.config.kv_page_rows = kDefaultKvPageRows;
        const auto& long_cfg = long_model.config;
        std::mt19937 rng(9403);

        // Every global visit shares these random pages and copies a page before it writes to it.
        PagedKvPool pool(long_cfg.num_key_value_heads, long_cfg.head_dim, long_cfg.kv_page_rows,
                         long_cfg.max_position_embeddings);
        const mx::Shape page_shape{long_cfg.kv_page_rows, long_cfg.num_key_value_heads, long_cfg.head_dim};
        const auto page = std::make_shared<KvPage>(long_cfg.kv_page_rows, rand_bf16(page_shape, rng, 1.0f),
                                                   rand_bf16(page_shape, rng, 1.0f));
        mx::eval({page->k, page->v});
        const int page_count = far / long_cfg.kv_page_rows + 1;
        for (int i = 0; i < page_count; ++i) pool.install_page(static_cast<size_t>(i), page);
        pool.set_length(far);
        const mx::Shape ring_shape{long_cfg.swa_ring_capacity(), long_cfg.num_key_value_heads, long_cfg.head_dim};
        const Array ring_k = rand_bf16(ring_shape, rng, 1.0f);
        const Array ring_v = rand_bf16(ring_shape, rng, 1.0f);
        std::vector<Array> context_taps;
        for (int i = 0; i < 4; ++i) context_taps.push_back(rand_bf16({16, long_cfg.hidden_size}, rng, 1.0f));

        const auto decode = [&](Inkling2Session& session, uint32_t token) {
            const int32_t input = static_cast<int32_t>(token);
            std::vector<Inkling2Session*> lanes{&session};
            return forward_decode_batch(long_model, lanes, {&input, 1}, vf::precision::exact);
        };
        for (const int start : {threshold - 12, threshold - 1, threshold, far}) {
            const std::string at = " from position " + std::to_string(start);
            Inkling2Session base(long_cfg);
            for (int cid = 0; cid < long_cfg.num_visits(); ++cid) {
                auto& slot = base.kv_slot(cid);
                if (slot.is_global) {
                    slot.global_pool = pool;
                    slot.global_pool.truncate(start);
                } else {
                    slot.swa_ring.restore_raw(start, ring_k, ring_v);
                }
            }
            base.set_position(start);

            Inkling2Session reference = base;
            std::vector<uint32_t> greedy{11};
            for (int i = 0; i < steps; ++i) greedy.push_back(greedy_argmax(decode(reference, greedy.back())));
            const Array reference_logits = decode(reference, greedy.back());
            const auto draft = make_dflash_model(greedy[1], long_cfg.unpadded_vocab_size,
                                                 long_cfg.max_position_embeddings, block);

            for (const bool copy_enabled : {false, true}) {
                const std::string label = (copy_enabled ? " with copies" : " without copies") + at;
                Inkling2Session session = base;
                vf::Inkling2DFlash2Session df(draft, long_cfg);
                session.set_external_taps(df.tap_spec());
                df.commit_taps(context_taps, start - 16, 16, true);
                std::optional<vf::HistoryCopyDraft> copy;
                if (copy_enabled) {
                    const std::vector<int32_t> past(greedy.begin(), greedy.end());
                    copy.emplace();
                    copy->restore(repeated_history(past), start);
                }
                std::vector<uint32_t> got{greedy[0]};
                std::vector<uint32_t> step_out;
                while (static_cast<int>(got.size()) <= steps) {
                    const int position = session.position();
                    const int remaining = steps + 1 - static_cast<int>(got.size());
                    const auto drafted_before = df.stats.draft_tokens;
                    const auto verified_before = df.stats.verify_steps;
                    const auto copied_before = copy ? copy->stats.draft_tokens : 0;
                    df.verify_step(long_model, session, copy, got.back(), position, remaining,
                                   long_cfg.max_position_embeddings, {}, step_out);
                    const int drafted = static_cast<int>(df.stats.draft_tokens - drafted_before);
                    const int copied = copy ? static_cast<int>(copy->stats.draft_tokens - copied_before) : 0;
                    const int draft_cap = std::min(remaining - 1, position < threshold ? block - 1 : 2);
                    const int copy_cap = std::min(remaining - 1, position < threshold ? block - 1 : 3);
                    if (copied > 0) {
                        check(drafted == 0 && copied <= copy_cap, "copied rows must follow the copy cap" + label);
                    } else {
                        const bool verified = df.stats.verify_steps == verified_before + 1;
                        check(drafted == draft_cap && verified == (draft_cap > 0),
                              "drafted rows must equal the position cap" + label);
                    }
                    if (copy_enabled && position == start) {
                        check(copied == copy_cap, "the first copy must fill the copy cap" + label);
                    }
                    check(df.state.next_pos == session.position(), "draft KV must track the trunk position" + label);
                    got.insert(got.end(), step_out.begin(), step_out.end());
                }
                check(got == greedy, "tokens must match single-row decode" + label);
                check(copy_enabled || df.stats.accepted > 0, "the target must accept a drafted token" + label);
                check_memcmp(decode(session, got.back()), reference_logits, "logits after the last step" + label);
            }
        }
    }

    std::cout << "PASS: external_dflash2_and_copy_history_zero_ulp\n";
}

// Lanes that finish at different times shrink the batch. After load and full-width steps, the
// narrower steps must not build a Metal pipeline. Each mode runs in its own process, because
// pipelines stay cached for the life of the process.
void test_narrowing_batch_builds_no_pipeline(bool draft) {
    pipeline_counter::install();
    // Small layers with the head, route and page geometry that selects the production kernels.
    Inkling2Config cfg = Inkling2Config::mini_synthetic();
    cfg.num_attention_heads = 24;
    cfg.num_key_value_heads = 8;
    cfg.head_dim = 128;
    cfg.d_rel = 16;
    cfg.num_experts_per_tok = 8;
    cfg.sliding_window_size = 300;
    cfg.rel_extent = 64;
    cfg.kv_page_rows = 256;
    cfg.has_mtp = draft;
    // The last page of the context keeps 32 rows, which MLX copies with its small-array pipeline.
    cfg.max_position_embeddings = 16384 + 32;
    const Inkling2Model model = build_synthetic_model(cfg, 2101);
    const auto statistics = [] {
        return std::tuple{dense_linear_wide_calls, qkv_r_prep_1p_calls.load(), kv_prep_1p_calls.load(),
                          qr_sink_prep_1p_calls.load(), attn_decode_detail::nax_remote_launches};
    };
    const auto before = statistics();
    {
        const char* prior = std::getenv("VESPERFORGE_SKIP_DECODE_PREWARM");
        const std::optional<std::string> saved = prior ? std::optional<std::string>(prior) : std::nullopt;
        struct RestoreSkipEnv {
            std::optional<std::string> saved;
            ~RestoreSkipEnv() {
                if (saved) setenv("VESPERFORGE_SKIP_DECODE_PREWARM", saved->c_str(), 1);
                else unsetenv("VESPERFORGE_SKIP_DECODE_PREWARM");
            }
        } const env_guard{saved};
        setenv("VESPERFORGE_SKIP_DECODE_PREWARM", "1", 1);
        (void)pipeline_counter::take();
        prewarm_decode(model);
        check(pipeline_counter::take().empty(), "VESPERFORGE_SKIP_DECODE_PREWARM=1 built a pipeline");
        check(statistics() == before, "VESPERFORGE_SKIP_DECODE_PREWARM=1 changed request statistics");
    }
    prewarm_decode(model);
    check(statistics() == before, "the decode prewarm changed request statistics");

    std::vector<std::string> built;
    const auto collect = [&](const std::string& step) {
        for (const auto& name : pipeline_counter::take()) built.push_back(step + " built " + name);
    };
    // A snapshot or an unfinished step can hold a page or a ring, so the next append copies it.
    const auto append_to_held = [&](const std::string& label, HybridKvSlot slot) {
        const Array row = mx::ones({1, cfg.num_key_value_heads, cfg.head_dim}, mx::bfloat16);
        const auto append = [&] {
            std::vector<Array> roots;
            const int start = slot.length();
            slot.append(row, row);
            slot.retain_roots(start, roots);
            mx::eval(roots);
            return roots;
        };
        append();
        (void)pipeline_counter::take();
        const HybridKvSlot held = slot;
        std::vector<Array> shared;
        held.retain_roots(held.length() - 1, shared);
        const auto copied = append();
        for (size_t i = 0; i < copied.size(); ++i) {
            check(copied[i].data<void>() != shared[i].data<void>(), "an append to a held buffer must copy it");
        }
        collect("append to a held " + label);
    };
    for (const int rows : {cfg.kv_page_rows, kDefaultKvPageRows}) {
        HybridKvSlot page{.is_global = true, .global_pool = {}, .swa_ring = {}};
        page.global_pool = PagedKvPool(cfg.num_key_value_heads, cfg.head_dim, rows, rows + 32);
        append_to_held(std::to_string(rows) + "-row page", page);
        page.global_pool.ensure_capacity(rows + 1);
        page.global_pool.set_length(rows);
        append_to_held("32-row last page", std::move(page));
    }
    for (const int window : {cfg.sliding_window_size, kDefaultSwaWindow, kMtpLongWindow}) {
        HybridKvSlot ring;
        ring.swa_ring = SwaRingKvCache(cfg.num_key_value_heads, cfg.head_dim, window, cfg.swa_ring_slack);
        append_to_held(std::to_string(window) + "-row window ring", ring);
    }

    // One split, two pages, many pages, and mixed lengths where the longest lane finishes first.
    const std::vector<std::array<int, 4>> contexts{
        {40, 45, 50, 55}, {290, 300, 310, 320}, {900, 910, 920, 930}, {40, 300, 700, 1200}};
    for (const auto& lengths : contexts) {
        std::vector<Inkling2Session> sessions;
        std::array<int32_t, 4> token{};
        for (size_t i = 0; i < lengths.size(); ++i) {
            std::vector<int32_t> prompt(static_cast<size_t>(lengths[i]));
            for (size_t j = 0; j < prompt.size(); ++j) {
                prompt[j] = static_cast<int32_t>((11 * i + 5 * j) % static_cast<size_t>(cfg.unpadded_vocab_size));
            }
            sessions.emplace_back(cfg);
            const Array logits = forward_prefill(model, sessions.back(), prompt);
            token[i] = static_cast<int32_t>(mx::argmax(logits, -1).item<uint32_t>());
        }
        const auto decode = [&](size_t width) {
            std::vector<Inkling2Session*> lanes;
            for (size_t i = 0; i < width; ++i) lanes.push_back(&sessions[i]);
            const Array next = mx::argmax(forward_decode_batch(model, lanes, std::span(token).first(width)), -1);
            mx::eval(next);
            for (size_t i = 0; i < width; ++i) token[i] = static_cast<int32_t>(next.data<uint32_t>()[i]);
        };
        const auto verify = [&](std::vector<Inkling2Session>& lanes, const std::vector<std::vector<int32_t>>& rows) {
            if (rows.size() == 1) {
                return std::vector<MtpVerifyResult>{forward_mtp_verify(model, lanes[0], rows[0])};
            }
            std::vector<PrefillLane> batch;
            for (size_t i = 0; i < rows.size(); ++i) batch.push_back({&lanes[i], rows[i]});
            return forward_mtp_verify_batch(model, batch);
        };
        const auto speculate = [&](size_t width, int drafts, bool accept) {
            std::vector<MtpProposeLane> lanes;
            for (size_t i = 0; i < width; ++i) lanes.push_back({&sessions[i], token[i], drafts});
            const auto proposed = forward_mtp_propose_batch(model, lanes);
            std::vector<std::vector<int32_t>> rows;
            for (size_t i = 0; i < width; ++i) {
                rows.push_back({token[i]});
                rows[i].insert(rows[i].end(), proposed[i].draft_tokens.begin(), proposed[i].draft_tokens.end());
            }
            if (accept) {
                // The first token that a step on copies emits is the draft that this step accepts.
                std::vector<Inkling2Session> copies(sessions.begin(), sessions.begin() + static_cast<std::ptrdiff_t>(width));
                const auto truth = verify(copies, rows);
                for (size_t i = 0; i < width; ++i) rows[i][1] = truth[i].emitted.front();
            }
            const auto steps = verify(sessions, rows);
            for (size_t i = 0; i < width; ++i) {
                check(!accept || steps[i].kept_inputs > 1, "the step must accept its first draft");
                token[i] = steps[i].emitted.back();
            }
        };
        const auto steps = [&](size_t width) {
            decode(width);
            if (!draft) return;
            const int drafts = std::min(7, 16 / static_cast<int>(width) - 1);
            speculate(width, drafts, false);
            speculate(width, drafts, true);
        };
        steps(4);
        steps(4);
        const auto wide = pipeline_counter::take();
        check(&lengths != &contexts.front() || !wide.empty(), "the pipeline counter saw no pipeline");
        const std::string label = " at " + std::to_string(lengths[0]) + " rows";
        for (const size_t width : {3, 2, 1}) {
            steps(width);
            collect("W=" + std::to_string(width) + label);
            const std::vector<Inkling2Session> held(sessions.begin(), sessions.begin() + static_cast<std::ptrdiff_t>(width));
            steps(width);
            collect("W=" + std::to_string(width) + " with held KV" + label);
        }
        // The last lane drafts fewer rows as it nears its token limit.
        for (int drafts = draft ? 6 : 0; drafts > 0; --drafts) {
            speculate(1, drafts, false);
            speculate(1, drafts, true);
            collect("W=1 with " + std::to_string(drafts) + " drafts" + label);
        }
    }
    for (const auto& line : built) std::cerr << line << "\n";
    check(built.empty(), "a narrower step built " + std::to_string(built.size()) + " Metal pipelines");

    mx::synchronize();
    const auto after = statistics();
    const auto active = mx::get_active_memory();
    for (int pass = 0; pass < 3; ++pass) prewarm_decode(model);
    mx::synchronize();
    check(statistics() == after, "a repeated decode prewarm changed request statistics");
    check(pipeline_counter::take().empty(), "a repeated decode prewarm built a pipeline");
    check(mx::get_active_memory() == active, "a repeated decode prewarm kept memory");
    std::cout << "PASS: narrowing_batch_builds_no_pipeline " << (draft ? "draft" : "decode") << "\n";
}

// 34. MTP prefill tail-window pruning: L < ring_cap, cross-last-two-chunks boundary,
//     full skip (rem >= cap), live COW savepoint + rollback + truncate, ragged W=3 cohort
//     (exact_lanes=true/false), and VESPERFORGE_INKLING2_MTP_PRUNE=0 bit-for-bit parity.
void test_mtp_prefill_tail_window_pruning_and_boundaries() {
    struct ScopedEnv {
        const char* name;
        ScopedEnv(const char* n, const char* v) : name(n) { ::setenv(name, v, 1); }
        ~ScopedEnv() { ::unsetenv(name); }
    };

    const Inkling2Config cfg = Inkling2Config::mini_synthetic();
    // mini_synthetic: sliding_window_size=16, swa_ring_slack=16 => L0/L2 ring_cap=32, L1 ring_cap=16400.
    const Inkling2Model model = build_synthetic_model(cfg, 3401);

    auto assert_mtp_equal = [&](const Inkling2Session& a, const Inkling2Session& b, const char* tag) {
        check(a.position() == b.position(), std::string(tag) + ": position mismatch");
        check(a.has_last_target_hiddens() == b.has_last_target_hiddens(),
              std::string(tag) + ": has_last_target_hiddens mismatch");
        if (a.has_last_target_hiddens()) {
            for (size_t t = 0; t < 4; ++t) {
                check(bits_equal(a.last_target_hiddens()[t], b.last_target_hiddens()[t]),
                      std::string(tag) + ": last_target_hiddens mismatch");
            }
        }
        for (int ml = 0; ml < cfg.mtp_num_layers; ++ml) {
            check(a.mtp_kv(ml).length() == b.mtp_kv(ml).length(),
                  std::string(tag) + ": mtp_kv length mismatch");
            check(a.mtp_kv(ml).swa_ring.allocated() == b.mtp_kv(ml).swa_ring.allocated(),
                  std::string(tag) + ": mtp_kv allocated mismatch");
            if (a.mtp_kv(ml).swa_ring.allocated()) {
                check(bits_equal(a.mtp_kv(ml).swa_ring.raw_k(), b.mtp_kv(ml).swa_ring.raw_k()),
                      std::string(tag) + ": mtp_kv raw_k mismatch at layer " + std::to_string(ml));
                check(bits_equal(a.mtp_kv(ml).swa_ring.raw_v(), b.mtp_kv(ml).swa_ring.raw_v()),
                      std::string(tag) + ": mtp_kv raw_v mismatch at layer " + std::to_string(ml));
            }
        }
    };

    // 34a. L < ring_cap (L=20 < 32, split 12 + 8): zero skipped rows, unused slots stay zero.
    {
        std::vector<int32_t> prompt(20);
        for (int i = 0; i < 20; ++i) prompt[static_cast<size_t>(i)] = (i * 11 + 3) % cfg.unpadded_vocab_size;
        Inkling2Session sp(cfg), su(cfg);
        Array lp(0.0f), lu(0.0f);
        {
            ScopedEnv on("VESPERFORGE_INKLING2_MTP_PRUNE", "1");
            const uint64_t before = mtp_prefill_pruned_chunks;
            (void)forward_prefill(model, sp, {prompt.data(), 12}, vf::precision::exact, false, 8);
            lp = forward_prefill(model, sp, {prompt.data() + 12, 8}, vf::precision::exact, false, 0);
            check(mtp_prefill_pruned_chunks == before, "L < ring_cap must not prune any MTP rows");
        }
        {
            ScopedEnv off("VESPERFORGE_INKLING2_MTP_PRUNE", "0");
            (void)forward_prefill(model, su, {prompt.data(), 12}, vf::precision::exact, false, 8);
            lu = forward_prefill(model, su, {prompt.data() + 12, 8}, vf::precision::exact, false, 0);
        }
        check(bits_equal(lp, lu), "L < ring_cap logits mismatch");
        assert_mtp_equal(sp, su, "L < ring_cap");
    }

    // 34b. Cross-last-two-chunks boundary (L=70 > cap0=32, split 20 + 20 + 20 + 10):
    //      Chunk 0 skips all 20 on L0/L2; chunk 1 skips 18 and keeps 2 on L0/L2 (straddles cap=32);
    //      chunks 2..3 keep 20 + 10 = 30 => total 32 slots filled identically to unpruned.
    {
        std::vector<int32_t> prompt(70);
        for (int i = 0; i < 70; ++i) prompt[static_cast<size_t>(i)] = (i * 17 + 5) % cfg.unpadded_vocab_size;
        const std::array<int, 4> lens = {20, 20, 20, 10};
        Inkling2Session sp(cfg), su(cfg);
        Array lp(0.0f), lu(0.0f);
        {
            ScopedEnv on("VESPERFORGE_INKLING2_MTP_PRUNE", "1");
            const uint64_t before = mtp_prefill_pruned_chunks;
            int off = 0;
            for (int len : lens) {
                const int rem = 70 - (off + len);
                lp = forward_prefill(model, sp, {prompt.data() + off, static_cast<size_t>(len)},
                                     vf::precision::exact, false, rem);
                off += len;
            }
            check(mtp_prefill_pruned_chunks == before + 2,
                  "expected exactly 2 chunks with MTP row pruning on L=70 split 20+20+20+10");
        }
        {
            ScopedEnv off_env("VESPERFORGE_INKLING2_MTP_PRUNE", "0");
            int off = 0;
            for (int len : lens) {
                const int rem = 70 - (off + len);
                lu = forward_prefill(model, su, {prompt.data() + off, static_cast<size_t>(len)},
                                     vf::precision::exact, false, rem);
                off += len;
            }
        }
        check(bits_equal(lp, lu), "cross-last-two-chunks logits mismatch");
        assert_mtp_equal(sp, su, "cross-last-two-chunks");

        // Subsequent MTP propose and truncate rollback must match at 0 ULP.
        Array arg = mx::argmax(lp, -1);
        mx::eval(arg);
        const int32_t anchor = static_cast<int32_t>(arg.item<uint32_t>());
        const MtpDraftResult dp = forward_mtp_propose(model, sp, anchor, vf::precision::exact);
        const MtpDraftResult du = forward_mtp_propose(model, su, anchor, vf::precision::exact);
        check(dp.draft_tokens == du.draft_tokens, "MTP propose draft tokens after pruned prefill mismatch");
        check(bits_equal(dp.base_logits, du.base_logits), "MTP propose base_logits after pruned prefill mismatch");

        // Truncate within slack after pruned prefill must match unpruned.
        for (int ml = 0; ml < cfg.mtp_num_layers; ++ml) {
            sp.mtp_kv(ml).truncate(70 - 5);
            su.mtp_kv(ml).truncate(70 - 5);
            auto [kp, vp] = sp.mtp_kv(ml).swa_ring.read_window(65);
            auto [ku, vu] = su.mtp_kv(ml).swa_ring.read_window(65);
            check(bits_equal(kp, ku) && bits_equal(vp, vu),
                  "MTP ring read_window after truncate must match at 0 ULP");
        }
    }

    // 34c. Live COW savepoint + rollback across pruned multi-chunk prefill (including full-skip rem=20000).
    {
        std::vector<int32_t> prefix(10);
        std::vector<int32_t> turn2(48);
        for (int i = 0; i < 10; ++i) prefix[static_cast<size_t>(i)] = (i * 7 + 1) % cfg.unpadded_vocab_size;
        for (int i = 0; i < 48; ++i) turn2[static_cast<size_t>(i)] = (i * 13 + 9) % cfg.unpadded_vocab_size;

        Inkling2Session s(cfg);
        (void)forward_prefill(model, s, prefix, vf::precision::exact, false, 0);
        const Inkling2Session baseline = s;
        const uint64_t sp_id = s.savepoint();
        check(s.savepoint_depth() == 1, "expected live savepoint depth 1");

        {
            ScopedEnv on("VESPERFORGE_INKLING2_MTP_PRUNE", "1");
            const uint64_t before = mtp_prefill_pruned_chunks;
            (void)forward_prefill(model, s, {turn2.data(), 16}, vf::precision::exact, false, 20000);
            check(mtp_prefill_pruned_chunks == before + 1, "full-skip chunk (rem=20000) must increment pruned count");
            (void)forward_prefill(model, s, {turn2.data() + 16, 16}, vf::precision::exact, false, 16);
            (void)forward_prefill(model, s, {turn2.data() + 32, 16}, vf::precision::exact, false, 0);
        }
        check(s.position() == 58, "position after turn2 must be 58");
        s.rollback(sp_id);
        s.commit(sp_id);
        assert_mtp_equal(s, baseline, "live COW savepoint rollback");
    }

    // 34d. Ragged W=3 cohort with mixed remaining_after (exact_lanes=true and false).
    for (const vf::precision::Plan plan : {vf::precision::exact, vf::precision::c_verify_nax_sdpa}) {
        std::vector<int32_t> t0(16), t1(20), t2(12);
        for (int i = 0; i < 16; ++i) t0[static_cast<size_t>(i)] = (i * 5 + 2) % cfg.unpadded_vocab_size;
        for (int i = 0; i < 20; ++i) t1[static_cast<size_t>(i)] = (i * 9 + 4) % cfg.unpadded_vocab_size;
        for (int i = 0; i < 12; ++i) t2[static_cast<size_t>(i)] = (i * 3 + 6) % cfg.unpadded_vocab_size;

        Inkling2Session p0(cfg), p1(cfg), p2(cfg);
        Inkling2Session u0(cfg), u1(cfg), u2(cfg);
        const std::array<PrefillLane, 3> lp_lanes = {
            PrefillLane{&p0, t0, 20000, false},  // full skip all 3 MTP layers
            PrefillLane{&p1, t1, 24, false},     // L0/L2 skip 12, keep 8; L1 keep 20
            PrefillLane{&p2, t2, 0, true},       // keep all 12 + last_target_hiddens
        };
        const std::array<PrefillLane, 3> lu_lanes = {
            PrefillLane{&u0, t0, 20000, false},
            PrefillLane{&u1, t1, 24, false},
            PrefillLane{&u2, t2, 0, true},
        };
        Array out_p(0.0f), out_u(0.0f);
        {
            ScopedEnv on("VESPERFORGE_INKLING2_MTP_PRUNE", "1");
            const uint64_t before = mtp_prefill_pruned_chunks;
            out_p = forward_prefill_cohort(model, lp_lanes, plan, false);
            check(mtp_prefill_pruned_chunks == before + 2,
                  "ragged W=3 cohort must count 2 pruned lanes");
        }
        {
            ScopedEnv off("VESPERFORGE_INKLING2_MTP_PRUNE", "0");
            out_u = forward_prefill_cohort(model, lu_lanes, plan, false);
        }
        check(bits_equal(out_p, out_u), "ragged W=3 cohort logits mismatch");
        check(p0.mtp_kv(0).length() == 16 && p0.mtp_kv(1).length() == 16 && !p0.mtp_kv(0).swa_ring.allocated(),
              "fully pruned lane must advance length without allocating ring");
        check(bits_equal(p1.mtp_kv(1).swa_ring.raw_k(), u1.mtp_kv(1).swa_ring.raw_k()),
              "ragged W=3 lane 1 L1 ring mismatch");
        // Verify L0 and L2 surviving 8 tail rows [12..20) match unpruned reference at 0 ULP.
        for (const int ml : {0, 2}) {
            Array pk = mx::slice(p1.mtp_kv(ml).swa_ring.raw_k(), {12, 0, 0}, {20, cfg.num_key_value_heads, cfg.head_dim});
            Array uk = mx::slice(u1.mtp_kv(ml).swa_ring.raw_k(), {12, 0, 0}, {20, cfg.num_key_value_heads, cfg.head_dim});
            Array pv = mx::slice(p1.mtp_kv(ml).swa_ring.raw_v(), {12, 0, 0}, {20, cfg.num_key_value_heads, cfg.head_dim});
            Array uv = mx::slice(u1.mtp_kv(ml).swa_ring.raw_v(), {12, 0, 0}, {20, cfg.num_key_value_heads, cfg.head_dim});
            check(bits_equal(pk, uk) && bits_equal(pv, uv),
                  "ragged W=3 lane 1 L0/L2 surviving tail rows mismatch at 0 ULP");
        }
        assert_mtp_equal(p2, u2, "ragged W=3 lane 2");
    }

    // 34e. Large chunk (s_len = 2048 > 32) partial tail clamp (>= 1088, 64-aligned) 0-ULP
    //      under both exact and non-exact plans.
    for (const vf::precision::Plan plan : {vf::precision::exact, vf::precision::c_verify_nax_sdpa}) {
        std::vector<int32_t> chunk2048(2048);
        for (int i = 0; i < 2048; ++i) {
            chunk2048[static_cast<size_t>(i)] = (i * 11 + 5) % cfg.unpadded_vocab_size;
        }
        Inkling2Session s_pruned(cfg), s_unpruned(cfg);
        Array l_pruned(0.0f), l_unpruned(0.0f);
        {
            ScopedEnv on("VESPERFORGE_INKLING2_MTP_PRUNE", "1");
            const uint64_t before = mtp_prefill_pruned_chunks;
            l_pruned = forward_prefill(model, s_pruned, chunk2048, plan, false, 0);
            check(mtp_prefill_pruned_chunks == before + 1,
                  "s_len=2048 L0/L2 partial tail clamp must count pruned chunk");
        }
        {
            ScopedEnv off("VESPERFORGE_INKLING2_MTP_PRUNE", "0");
            l_unpruned = forward_prefill(model, s_unpruned, chunk2048, plan, false, 0);
        }
        check(bits_equal(l_pruned, l_unpruned), "s_len=2048 partial tail clamp logits mismatch");
        assert_mtp_equal(s_pruned, s_unpruned, "s_len=2048 partial tail clamp");
    }

    // 34f & 34g. Shared prefix anchor boundaries (2048, 4096), snapshot round-trip +1 token
    //            draft 0-ULP, defensive export_anchor throw on pruned mid-prefill, and
    //            capture_final_mtp out_start > cap_start zero-padding branch.
    {
        const auto id = compute_identity(model);
        std::vector<int32_t> tok4112(4112);
        for (int i = 0; i < 4112; ++i) {
            tok4112[static_cast<size_t>(i)] = (i * 13 + 7) % cfg.unpadded_vocab_size;
        }
        const int32_t extra_tok = 9 % cfg.unpadded_vocab_size;

        // Baseline: unpruned prefill [0..2048) + [extra_tok].
        Inkling2Session base_2049(cfg);
        {
            ScopedEnv off("VESPERFORGE_INKLING2_MTP_PRUNE", "0");
            (void)forward_prefill(model, base_2049,
                                  std::span<const int32_t>(tok4112.data(), 2048),
                                  vf::precision::exact, false, 0);
            (void)forward_prefill(model, base_2049, std::array<int32_t, 1>{extra_tok},
                                  vf::precision::exact, false, 0);
        }

        // Pruned long prefill passing remaining_after > 0 across 2048 & 4096 boundaries.
        Inkling2Session s_long(cfg);
        std::vector<std::vector<uint8_t>> blocks_2048;
        std::vector<uint8_t> anchor_2048;
        {
            ScopedEnv on("VESPERFORGE_INKLING2_MTP_PRUNE", "1");
            // Chunk 0 [0..2048) with remaining_after = 6144: anchor cap at 2048 forces mtp_rem = 0.
            (void)forward_prefill(model, s_long,
                                  std::span<const int32_t>(tok4112.data(), 2048),
                                  vf::precision::exact, false, 6144);
            check(s_long.has_last_target_hiddens(),
                  "2048 shared prefix boundary must populate last_target_hiddens");
            for (int end = kSnapshotBlockTokens; end <= 2048; end += kSnapshotBlockTokens) {
                blocks_2048.push_back(export_block(s_long, id, end));
            }
            anchor_2048 = export_anchor(s_long, id);

            // Chunk 1 [2048..4096) with remaining_after = 4096: anchor cap at 4096 forces mtp_rem = 0.
            (void)forward_prefill(model, s_long,
                                  std::span<const int32_t>(tok4112.data() + 2048, 2048),
                                  vf::precision::exact, false, 4096);
            check(s_long.has_last_target_hiddens(),
                  "4096 shared prefix boundary must populate last_target_hiddens");
            (void)export_anchor(s_long, id);
        }

        // Restore 2048 anchor into a fresh session, append +1 token, and verify 0-ULP MTP propose.
        Inkling2Session restored(cfg);
        {
            SnapshotImporter imp(restored, anchor_2048, id, 2048);
            for (size_t bi = 0; bi < blocks_2048.size(); ++bi) {
                imp.stage_block(static_cast<int>(bi), blocks_2048[bi]);
            }
            imp.finish();
        }
        {
            ScopedEnv on("VESPERFORGE_INKLING2_MTP_PRUNE", "1");
            (void)forward_prefill(model, restored, std::array<int32_t, 1>{extra_tok},
                                  vf::precision::exact, false, 0);
        }
        assert_mtp_equal(restored, base_2049, "2048 anchor restore +1 token draft 0-ULP");

        // Chunk 2 [4096..4112) past 4096 with remaining_after = 20000:
        // (1) With MTP_PRUNE=1, rings are pruned mid-prefill -> export_anchor MUST throw
        //     even though rings & last_target_hiddens were previously populated at 4096.
        {
            ScopedEnv on("VESPERFORGE_INKLING2_MTP_PRUNE", "1");
            const uint64_t sp4096 = s_long.savepoint();
            (void)forward_prefill(model, s_long,
                                  std::span<const int32_t>(tok4112.data() + 4096, 16),
                                  vf::precision::exact, false, 20000);
            bool threw = false;
            try {
                (void)export_anchor(s_long, id);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            check(threw, "export_anchor must reject stale 4096 MTP state after pruned chunk [4096..4112)");
            s_long.rollback(sp4096);
            s_long.commit(sp4096);
        }
        // (2) Pos = 6144 (> 4096) anchor export after pruned chunk -> restore +1 token draft 0-ULP.
        {
            std::vector<int32_t> tok6144(6144);
            for (int i = 0; i < 6144; ++i) {
                tok6144[static_cast<size_t>(i)] = (i < 4112)
                    ? tok4112[static_cast<size_t>(i)]
                    : ((i * 13 + 7) % cfg.unpadded_vocab_size);
            }
            // Baseline: unpruned prefill [0..6144) + [extra_tok].
            Inkling2Session base_6145(cfg);
            {
                ScopedEnv off("VESPERFORGE_INKLING2_MTP_PRUNE", "0");
                (void)forward_prefill(model, base_6145,
                                      std::span<const int32_t>(tok6144.data(), 2048),
                                      vf::precision::exact, false, 0);
                (void)forward_prefill(model, base_6145,
                                      std::span<const int32_t>(tok6144.data() + 2048, 2048),
                                      vf::precision::exact, false, 0);
                (void)forward_prefill(model, base_6145,
                                      std::span<const int32_t>(tok6144.data() + 4096, 2048),
                                      vf::precision::exact, false, 0);
                (void)forward_prefill(model, base_6145, std::array<int32_t, 1>{extra_tok},
                                      vf::precision::exact, false, 0);
            }
            // Pruned prefill reaching anchor_at = 6144 (mtp_rem == 0 on [4096..6144)),
            // export blocks + anchor, restore into fresh session, append +1 token -> 0-ULP.
            Inkling2Session s6144(cfg);
            std::vector<std::vector<uint8_t>> blocks_6144;
            std::vector<uint8_t> anchor_6144;
            {
                ScopedEnv on("VESPERFORGE_INKLING2_MTP_PRUNE", "1");
                const uint64_t sp4096_2 = s_long.savepoint();
                // Advance s_long from 4096 to 6144 with remaining_after = 0 (anchor_at = 6144).
                (void)forward_prefill(model, s_long,
                                      std::span<const int32_t>(tok6144.data() + 4096, 2048),
                                      vf::precision::exact, false, 0);
                for (int end = kSnapshotBlockTokens; end <= 6144; end += kSnapshotBlockTokens) {
                    blocks_6144.push_back(export_block(s_long, id, end));
                }
                anchor_6144 = export_anchor(s_long, id);
                s_long.rollback(sp4096_2);
                s_long.commit(sp4096_2);
            }
            {
                SnapshotImporter imp(s6144, anchor_6144, id, 6144);
                for (size_t bi = 0; bi < blocks_6144.size(); ++bi) {
                    imp.stage_block(static_cast<int>(bi), blocks_6144[bi]);
                }
                imp.finish();
            }
            {
                ScopedEnv on("VESPERFORGE_INKLING2_MTP_PRUNE", "1");
                (void)forward_prefill(model, s6144, std::array<int32_t, 1>{extra_tok},
                                      vf::precision::exact, false, 0);
            }
            assert_mtp_equal(s6144, base_6145, "6144 (>4096) anchor restore +1 token draft 0-ULP");
        }
        Inkling2Session s_mid(cfg);
        {
            ScopedEnv on("VESPERFORGE_INKLING2_MTP_PRUNE", "1");
            (void)forward_prefill(model, s_mid,
                                  std::span<const int32_t>(tok4112.data(), 16),
                                  vf::precision::exact, false, 20000);
            bool rejected = false;
            try {
                (void)export_anchor(s_mid, id);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            check(rejected, "export_anchor must reject pruned mid-prefill session with unallocated MTP ring");
        }
        // (2) With MTP_PRUNE=0 and PRUNE_LAST_VISIT=1 at pos=4096, rem=20000 (> r_out=16400):
        //     out_start (16) > cap_start (0) exercises capture_final_mtp zero-padding cleanly.
        {
            ScopedEnv off_mtp("VESPERFORGE_INKLING2_MTP_PRUNE", "0");
            ScopedEnv on_lv("VESPERFORGE_INKLING2_PRUNE_LAST_VISIT", "1");
            (void)forward_prefill(model, s_long,
                                  std::span<const int32_t>(tok4112.data() + 4096, 16),
                                  vf::precision::exact, false, 20000);
            check(s_long.position() == 4112 && s_long.mtp_kv(1).length() == 4112,
                  "out_start > cap_start zero-padding path must complete cleanly");
        }
    }

    std::cout << "PASS: mtp_prefill_tail_window_pruning_and_boundaries\n";
}

// 35. MTP fused context norm, dual KV projection and cross-pass query cache edge cases:
//     row-isolated qNaN / +/-Inf / subnormal / +/-0.0f special values, and real call-chain
//     counters + ENV=0 memcmp parity for fuse4_rms_norm, dual_kv_proj and cross_pass_q cache.
void test_mtp_fuse4_dual_kv_and_cross_pass_q_mechanical_gates() {
    struct ScopedEnv {
        const char* name;
        ScopedEnv(const char* n, const char* v) : name(n) { ::setenv(name, v, 1); }
        ~ScopedEnv() { ::unsetenv(name); }
    };

    std::mt19937 rng(3501);
    const int d = 128;
    const int kv = 64;
    const float eps = 1e-6f;
    const float alpha12[12] = {0.1f, 0.2f, 0.3f, 0.4f,
                               0.4f, 0.1f, 0.2f, 0.3f,
                               0.25f, 0.25f, 0.25f, 0.25f};
    const Array w0 = rand_bf16({d}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
    const Array w1 = rand_bf16({d}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
    const Array w2 = rand_bf16({d}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
    const Array wk = rand_bf16({kv, d}, rng, 0.15f);
    const Array wv = rand_bf16({kv, d}, rng, 0.15f);

    // 35a. Empty (rows == 0) guard on fuse4_rms_norm, fuse4_rms_norm_3l and dual_kv_proj.
    {
        const Array empty_h = mx::zeros({0, d}, mx::bfloat16);
        const uint64_t f0 = mtp_fuse4_rms_norm_calls;
        const uint64_t d0 = mtp_dual_kv_proj_calls;
        Array o1 = mtp_fuse4_rms_norm_metal(empty_h, empty_h, empty_h, empty_h, alpha12, w0, eps);
        auto o3 = mtp_fuse4_rms_norm_3l_metal(empty_h, empty_h, empty_h, empty_h, alpha12, w0, w1, w2, eps);
        auto [ek, ev] = dense_linear_exact_dual_metal(empty_h, wk, wv, mx::bfloat16);
        check(o1.shape() == mx::Shape{0, d} && o3[0].shape() == mx::Shape{0, d} &&
              ek.shape() == mx::Shape{0, kv} && ev.shape() == mx::Shape{0, kv},
              "rows == 0 guard must return empty tensors of exact output shape");
        check(mtp_fuse4_rms_norm_calls == f0 && mtp_dual_kv_proj_calls == d0,
              "rows == 0 guard must not increment fused MTP kernel counters");
    }

    // 35b. Row-isolated special values (row 0 = qNaN, row 1 = +/-Inf, row 2 = subnormal, row 3 = +/-0.0f + finite).
    {
        std::vector<float> b0(4 * d, 0.0f), b1(4 * d, 0.0f), b2(4 * d, 0.0f), b3(4 * d, 0.0f);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        for (int i = 0; i < 4 * d; ++i) {
            b0[static_cast<size_t>(i)] = dist(rng);
            b1[static_cast<size_t>(i)] = dist(rng);
            b2[static_cast<size_t>(i)] = dist(rng);
            b3[static_cast<size_t>(i)] = dist(rng);
        }
        // Row 0: inject qNaN at col 3 (isolated from rows 1..3).
        b0[3] = std::numeric_limits<float>::quiet_NaN();
        // Row 1: inject +Inf and -Inf.
        b0[d + 0] = std::numeric_limits<float>::infinity();
        b1[d + 1] = -std::numeric_limits<float>::infinity();
        // Row 2: subnormals (smallest positive BF16 subnormal ~ 9.18e-41).
        for (int c = 0; c < d; ++c) {
            b0[2 * d + c] = 1e-40f;
            b1[2 * d + c] = -1e-40f;
            b2[2 * d + c] = 1e-40f;
            b3[2 * d + c] = 0.0f;
        }
        // Row 3: +0.0f and -0.0f mixed with finite values.
        b0[3 * d + 0] = 0.0f;
        b0[3 * d + 1] = -0.0f;
        b1[3 * d + 0] = -0.0f;
        b2[3 * d + 1] = 0.0f;

        Array h0 = mx::astype(Array(b0.data(), {4, d}, mx::float32), mx::bfloat16);
        Array h1 = mx::astype(Array(b1.data(), {4, d}, mx::float32), mx::bfloat16);
        Array h2 = mx::astype(Array(b2.data(), {4, d}, mx::float32), mx::bfloat16);
        Array h3 = mx::astype(Array(b3.data(), {4, d}, mx::float32), mx::bfloat16);

        std::array<Array, 3> fused_3l{Array(0.0f), Array(0.0f), Array(0.0f)};
        std::array<Array, 3> stock_3l{Array(0.0f), Array(0.0f), Array(0.0f)};
        {
            ScopedEnv on("VESPERFORGE_INKLING2_MTP_FUSE", "1");
            fused_3l = mtp_fuse4_rms_norm_3l_metal(h0, h1, h2, h3, alpha12, w0, w1, w2, eps);
        }
        {
            ScopedEnv off("VESPERFORGE_INKLING2_MTP_FUSE", "0");
            stock_3l = mtp_fuse4_rms_norm_3l_metal(h0, h1, h2, h3, alpha12, w0, w1, w2, eps);
        }
        for (int l = 0; l < 3; ++l) {
            // Row 0 must be NaN; rows 2 and 3 must be 100% finite and bit-identical to stock.
            Array r0 = mx::slice(fused_3l[static_cast<size_t>(l)], {0, 0}, {1, d});
            Array r23_f = mx::slice(fused_3l[static_cast<size_t>(l)], {2, 0}, {4, d});
            Array r23_s = mx::slice(stock_3l[static_cast<size_t>(l)], {2, 0}, {4, d});
            Array r0_nan = mx::all(mx::isnan(r0));
            Array r23_fin = mx::all(mx::isfinite(r23_f));
            mx::eval({r0_nan, r23_fin});
            check(r0_nan.item<bool>(), "row 0 qNaN must stay NaN");
            check(r23_fin.item<bool>(), "row 0 qNaN must not contaminate finite rows 2..3");
            check(bits_equal(r23_f, r23_s), "subnormal and +/-0.0f rows must match stock at 0 ULP");
        }
        // Dual KV projection on row-isolated special inputs (rows 2..3 exact 0-ULP).
        auto [dk, dv] = dense_linear_exact_dual_metal(h0, wk, wv, mx::bfloat16);
        Array rk = dense_linear_exact_metal(h0, wk, mx::bfloat16);
        Array rv = dense_linear_exact_metal(h0, wv, mx::bfloat16);
        check(bits_equal(mx::slice(dk, {2, 0}, {4, kv}), mx::slice(rk, {2, 0}, {4, kv})) &&
              bits_equal(mx::slice(dv, {2, 0}, {4, kv}), mx::slice(rv, {2, 0}, {4, kv})),
              "dual KV projection must match single projection on special finite rows at 0 ULP");
    }

    // 35c. Negative fallbacks: non-default dtype (float32), strided (transposed), and CPU device.
    {
        Array h_f32 = rand_f32({4, d}, rng, 0.25f);
        const uint64_t calls_before = mtp_fuse4_rms_norm_calls;
        Array out_f32 = mtp_fuse4_rms_norm_metal(h_f32, h_f32, h_f32, h_f32, alpha12, w0, eps);
        check(mtp_fuse4_rms_norm_calls == calls_before, "float32 input must fall back without GPU kernel");
        check(out_f32.shape() == mx::Shape{4, d} && out_f32.dtype() == mx::bfloat16,
              "float32 fallback must preserve shape and BF16 dtype");

        // Strided (transposed) BF16 input must match contiguous at 0 ULP.
        Array h_t = mx::transpose(rand_bf16({d, 4}, rng, 0.25f));
        Array h_c = mx::contiguous(h_t);
        Array out_t = mtp_fuse4_rms_norm_metal(h_t, h_t, h_t, h_t, alpha12, w0, eps);
        Array out_c = mtp_fuse4_rms_norm_metal(h_c, h_c, h_c, h_c, alpha12, w0, eps);
        check(bits_equal(out_t, out_c), "strided BF16 input must match contiguous at 0 ULP");
        auto [dtk, dtv] = dense_linear_exact_dual_metal(h_t, wk, wv, mx::bfloat16);
        auto [dck, dcv] = dense_linear_exact_dual_metal(h_c, wk, wv, mx::bfloat16);
        check(bits_equal(dtk, dck) && bits_equal(dtv, dcv), "strided dual KV proj must match contiguous at 0 ULP");

        // CPU device fallback must not launch GPU kernels and must stay finite.
        mx::eval({h_c, w0, w1, w2, wk, wv});
        {
            struct ScopedDevice {
                mx::Device prev = mx::default_device();
                explicit ScopedDevice(mx::Device next) { mx::set_default_device(next); }
                ~ScopedDevice() { mx::set_default_device(prev); }
            };
            const ScopedDevice cpu_guard(mx::Device::cpu);
            const uint64_t f_before = mtp_fuse4_rms_norm_calls;
            const uint64_t d_before = mtp_dual_kv_proj_calls;
            Array c1 = mtp_fuse4_rms_norm_metal(h_c, h_c, h_c, h_c, alpha12, w0, eps);
            auto c3 = mtp_fuse4_rms_norm_3l_metal(h_c, h_c, h_c, h_c, alpha12, w0, w1, w2, eps);
            auto [ck, cv] = dense_linear_exact_dual_metal(h_c, wk, wv, mx::bfloat16);
            Array ok = mx::all(mx::isfinite(c1)) && mx::all(mx::isfinite(c3[0])) &&
                       mx::all(mx::isfinite(ck)) && mx::all(mx::isfinite(cv));
            mx::eval(ok);
            check(ok.item<bool>() && mtp_fuse4_rms_norm_calls == f_before &&
                  mtp_dual_kv_proj_calls == d_before,
                  "CPU default device must bypass Metal kernels and run mx::matmul cleanly");
        }
    }

    // 35e. rows = {9, 12, 16, 17, 25, 32} dual_wide & recursive split + single-layer
    //      mtp_fuse4_rms_norm vs FUSE=0 strict 0-ULP.
    for (const int rows : {9, 12, 16, 17, 25, 32}) {
        Array x = rand_bf16({rows, d}, rng, 0.25f);
        Array h1 = rand_bf16({rows, d}, rng, 0.25f);
        Array h2 = rand_bf16({rows, d}, rng, 0.25f);
        Array h3 = rand_bf16({rows, d}, rng, 0.25f);
        std::pair<Array, Array> dual_on{Array(0.0f), Array(0.0f)};
        std::pair<Array, Array> dual_off{Array(0.0f), Array(0.0f)};
        Array norm_on(0.0f), norm_off(0.0f);
        {
            ScopedEnv on("VESPERFORGE_INKLING2_MTP_FUSE", "1");
            const uint64_t f0 = mtp_fuse4_rms_norm_calls;
            const uint64_t d0 = mtp_dual_kv_proj_calls;
            norm_on = mtp_fuse4_rms_norm_metal(x, h1, h2, h3, alpha12, w0, eps);
            dual_on = dense_linear_exact_dual_metal(x, wk, wv, mx::bfloat16);
            check(mtp_fuse4_rms_norm_calls == f0 + 1, "single-layer fuse4_rms_norm must launch kernel");
            check(mtp_dual_kv_proj_calls > d0, "dual_wide / recursive split must launch dual kernel");
        }
        {
            ScopedEnv off("VESPERFORGE_INKLING2_MTP_FUSE", "0");
            norm_off = mtp_fuse4_rms_norm_metal(x, h1, h2, h3, alpha12, w0, eps);
            dual_off = dense_linear_exact_dual_metal(x, wk, wv, mx::bfloat16);
        }
        check(bits_equal(norm_on, norm_off),
              "single-layer mtp_fuse4_rms_norm must match FUSE=0 at 0 ULP");
        check(bits_equal(dual_on.first, dual_off.first) && bits_equal(dual_on.second, dual_off.second),
              "dense_linear_exact_dual_metal (9..32 rows) must match FUSE=0 at 0 ULP");
    }

    // 35f. True non-8B-aligned row-contiguous BF16 slice views (byte offset == 2 and offset == 4).
    for (const int rows : {4, 12}) {
        for (const int elem_off : {1, 2}) {
            Array flat = rand_bf16({rows * d + 4}, rng, 0.25f);
            mx::eval(flat);
            Array view = mx::reshape(mx::slice(flat, {elem_off}, {elem_off + rows * d}), {rows, d});
            mx::eval(view);
            check(view.flags().row_contiguous && view.offset() == static_cast<int64_t>(elem_off) * 2,
                  "expected row-contiguous BF16 view with exact byte offset");
            Array copy = mx::astype(mx::astype(view, mx::float32), mx::bfloat16);
            mx::eval(copy);
            check(copy.offset() == 0 && bits_equal(view, copy),
                  "expected 0-offset bit-identical copy for alignment parity");
            Array n_view = mtp_fuse4_rms_norm_metal(view, view, view, view, alpha12, w0, eps);
            Array n_copy = mtp_fuse4_rms_norm_metal(copy, copy, copy, copy, alpha12, w0, eps);
            check(bits_equal(n_view, n_copy), "non-8B-aligned slice view fuse4_rms_norm 0-ULP mismatch");
            auto n3_view = mtp_fuse4_rms_norm_3l_metal(view, view, view, view, alpha12, w0, w1, w2, eps);
            auto n3_copy = mtp_fuse4_rms_norm_3l_metal(copy, copy, copy, copy, alpha12, w0, w1, w2, eps);
            for (int l = 0; l < 3; ++l) {
                check(bits_equal(n3_view[static_cast<size_t>(l)], n3_copy[static_cast<size_t>(l)]),
                      "non-8B-aligned slice view fuse4_rms_norm_3l 0-ULP mismatch");
            }
            auto [vk, vv] = dense_linear_exact_dual_metal(view, wk, wv, mx::bfloat16);
            auto [ck, cv] = dense_linear_exact_dual_metal(copy, wk, wv, mx::bfloat16);
            check(bits_equal(vk, ck) && bits_equal(vv, cv),
                  "non-8B-aligned slice view dual KV proj 0-ULP mismatch");
        }
    }

    // 35g. exact_lanes = false threshold == 8: rows=8 uses dual kernel, rows=9 falls back.
    {
        const Inkling2Config cfg_t = Inkling2Config::mini_synthetic();
        const Inkling2Model model_t = build_synthetic_model(cfg_t, 3503);
        const Array ctx8 = rand_bf16({8, cfg_t.hidden_size}, rng, 0.2f);
        const Array ctx9 = rand_bf16({9, cfg_t.hidden_size}, rng, 0.2f);
        ScopedEnv on("VESPERFORGE_INKLING2_MTP_FUSE", "1");
        const uint64_t d0 = mtp_dual_kv_proj_calls;
        (void)project_mtp_context_kv_layer(model_t, 0, ctx8, /*exact_lanes=*/false);
        check(mtp_dual_kv_proj_calls == d0 + 1,
              "exact_lanes=false with 8 rows must use dual KV kernel");
        const uint64_t d1 = mtp_dual_kv_proj_calls;
        (void)project_mtp_context_kv_layer(model_t, 0, ctx9, /*exact_lanes=*/false);
        check(mtp_dual_kv_proj_calls == d1,
              "exact_lanes=false with 9 rows must fall back to matmul");
    }

    // 35d. Real production call-chain (W=4 forward_mtp_verify_batch + forward_decode_batch):
    //      exact counter increments, cross_pass_q cache hit, and FUSE=1 vs FUSE=0 0-ULP parity.
    {
        const Inkling2Config cfg = Inkling2Config::mini_synthetic();
        const Inkling2Model model = build_synthetic_model(cfg, 3502);
        std::vector<Inkling2Session> sa, sb;
        for (int i = 0; i < 4; ++i) {
            sa.emplace_back(cfg);
            sb.emplace_back(cfg);
            std::vector<int32_t> p = {i + 1, i + 5, i + 9, i + 13};
            (void)forward_prefill(model, sa.back(), p, vf::precision::exact, false, 0);
            (void)forward_prefill(model, sb.back(), p, vf::precision::exact, false, 0);
        }

        const std::vector<std::vector<int32_t>> verify_toks = {
            {20, 21, 22},
            {30, 31, 32, 33},
            {40, 41},
            {50, 51, 52, 53},
        };
        std::vector<PrefillLane> la, lb;
        for (int i = 0; i < 4; ++i) {
            la.push_back({&sa[static_cast<size_t>(i)], verify_toks[static_cast<size_t>(i)]});
            lb.push_back({&sb[static_cast<size_t>(i)], verify_toks[static_cast<size_t>(i)]});
        }

        std::vector<MtpVerifyResult> va, vb;
        {
            ScopedEnv on("VESPERFORGE_INKLING2_MTP_FUSE", "1");
            const uint64_t f0 = mtp_fuse4_rms_norm_calls;
            const uint64_t d0 = mtp_dual_kv_proj_calls;
            const uint64_t q0 = cross_pass_q_cache_hits;
            va = forward_mtp_verify_batch(model, la, vf::precision::exact);
            check(mtp_fuse4_rms_norm_calls == f0 + 1,
                  "W=4 verify_batch must fuse 3-layer MTP norm into 1 launch");
            check(mtp_dual_kv_proj_calls == d0 + 3,
                  "W=4 verify_batch must batch dual KV projection into 3 launches");
            check(cross_pass_q_cache_hits > q0,
                  "verify_batch must hit pre-sliced cross_pass_q cache");
        }
        {
            ScopedEnv off("VESPERFORGE_INKLING2_MTP_FUSE", "0");
            const uint64_t f0 = mtp_fuse4_rms_norm_calls;
            const uint64_t d0 = mtp_dual_kv_proj_calls;
            vb = forward_mtp_verify_batch(model, lb, vf::precision::exact);
            check(mtp_fuse4_rms_norm_calls == f0 && mtp_dual_kv_proj_calls == d0,
                  "VESPERFORGE_INKLING2_MTP_FUSE=0 must bypass fused MTP kernels");
        }
        for (int i = 0; i < 4; ++i) {
            check(va[static_cast<size_t>(i)].emitted == vb[static_cast<size_t>(i)].emitted,
                  "W=4 verify_batch emitted tokens FUSE=1 vs 0 mismatch");
            for (int ml = 0; ml < cfg.mtp_num_layers; ++ml) {
                check(bits_equal(sa[static_cast<size_t>(i)].mtp_kv(ml).swa_ring.raw_k(),
                                 sb[static_cast<size_t>(i)].mtp_kv(ml).swa_ring.raw_k()) &&
                      bits_equal(sa[static_cast<size_t>(i)].mtp_kv(ml).swa_ring.raw_v(),
                                 sb[static_cast<size_t>(i)].mtp_kv(ml).swa_ring.raw_v()),
                      "W=4 verify_batch MTP rings FUSE=1 vs 0 mismatch at 0 ULP");
            }
        }
    }

    std::cout << "PASS: mtp_fuse4_dual_kv_and_cross_pass_q_mechanical_gates\n";
}

// 36. Single-pass stable counting sort for MoE route tables:
//     (a) 1D non-16B-aligned slice (offset==4, uintptr_t%16==4) + counter +1 + ENV=0 bit parity & MoE 0-ULP;
//     (b) empty (t_len==0), small (t_len<=16), oversized (n_routes>65536 / E>512) and eid>=num_experts fallbacks;
//     (c) row-isolated qNaN / +/-Inf / 0x0001 subnormal / -0.0f special values in MoE prefill;
//     (d) real looped-trunk prefill call chain and CPU fallback.
void test_moe_fast_route_sort_mechanical_gates() {
    struct ScopedEnv {
        const char* name;
        ScopedEnv(const char* n, const char* v) : name(n) { ::setenv(name, v, 1); }
        ~ScopedEnv() { ::unsetenv(name); }
    };
    struct ScopedDevice {
        mx::Device prev = mx::default_device();
        explicit ScopedDevice(mx::Device next) { mx::set_default_device(next); }
        ~ScopedDevice() { mx::set_default_device(prev); }
    };

    std::mt19937 rng(3601);

    // 36a. 1D flat slice with offset()==4 and uintptr_t%16==4, counter +1, ENV=0 bit parity, and MoE 0-ULP.
    for (const int n_exp : {128, 256, 512}) {
        const int t_len = 24;
        const int top_k = 8;
        const int n_routes = t_len * top_k;
        std::vector<uint32_t> backing(static_cast<size_t>(n_routes + 4));
        std::uniform_int_distribution<uint32_t> edist(0u, static_cast<uint32_t>(n_exp - 1));
        for (size_t i = 0; i < backing.size(); ++i) {
            backing[i] = edist(rng);
        }
        // Force duplicate expert IDs across adjacent indices to stress strict stability.
        backing[1] = 7u;
        backing[2] = 7u;
        backing[3] = 7u;
        backing[1 + static_cast<size_t>(n_routes - 1)] = 0u;

        Array ids_full(backing.data(), {n_routes + 4}, mx::uint32);
        mx::eval(ids_full);
        Array ids_view = mx::slice(ids_full, {1}, {1 + n_routes});
        mx::eval(ids_view);
        const uintptr_t ptr = reinterpret_cast<uintptr_t>(ids_view.data<void>());
        check(ids_view.flags().row_contiguous && ids_view.offset() == 4u && (ptr % 16u) == 4u,
              "expected row-contiguous 1D uint32 view with offset==4u and uintptr_t%16u==4u");

        SortedRoutes fast{Array(0.0f), Array(0.0f), Array(0.0f)};
        SortedRoutes stock{Array(0.0f), Array(0.0f), Array(0.0f)};
        {
            ScopedEnv on("VESPERFORGE_INKLING2_FAST_ROUTE_SORT", "1");
            const uint64_t c0 = inkling2_fast_route_sort_calls.load(std::memory_order_relaxed);
            fast = inkling2_sort_routes_metal(ids_view, n_exp, top_k);
            check(inkling2_fast_route_sort_calls.load(std::memory_order_relaxed) == c0 + 1,
                  "fast route sort must increment call counter by 1");
        }
        {
            ScopedEnv off("VESPERFORGE_INKLING2_FAST_ROUTE_SORT", "0");
            const uint64_t c0 = inkling2_fast_route_sort_calls.load(std::memory_order_relaxed);
            stock = inkling2_sort_routes_metal(ids_view, n_exp, top_k);
            check(inkling2_fast_route_sort_calls.load(std::memory_order_relaxed) == c0,
                  "ENV=0 must bypass fast route sort kernel");
        }
        check(bits_equal(fast.sorted_rhs, stock.sorted_rhs) &&
              bits_equal(fast.lhs_w13, stock.lhs_w13) &&
              bits_equal(fast.inverse, stock.inverse),
              "fast route sort outputs must be bit-identical to stock on 4B-offset view");
    }

    // Multi-tile non-multiple-of-256 (t_len=65, top_k=8 -> n_routes=520) with heavy duplicate
    // expert IDs across tile seams, and full upper-bound (t_len=8192, top_k=8 -> n_routes=65536).
    {
        struct MultiTileCase {
            int t_len;
            int top_k;
            int n_exp;
            const char* label;
        };
        const MultiTileCase cases[] = {
            {65, 8, 128, "multi-tile n_routes=520 (E=128)"},
            {65, 8, 512, "multi-tile n_routes=520 (E=512)"},
            {8192, 8, 256, "upper-bound n_routes=65536 (E=256)"},
        };
        for (const auto& tc : cases) {
            const int n_routes = tc.t_len * tc.top_k;
            std::vector<uint32_t> ids_buf(static_cast<size_t>(n_routes));
            std::uniform_int_distribution<uint32_t> edist(0u, static_cast<uint32_t>(tc.n_exp - 1));
            for (int i = 0; i < n_routes; ++i) {
                // Concentrate half of the routes into 4 hot experts to stress cross-tile duplicate stability.
                ids_buf[static_cast<size_t>(i)] =
                    (i % 2 == 0) ? static_cast<uint32_t>((i / 2) % 4) : edist(rng);
            }
            // Pin identical expert IDs directly across 256-route tile boundaries.
            ids_buf[254] = 11u;
            ids_buf[255] = 11u;
            ids_buf[256] = 11u;
            ids_buf[257] = 11u;
            if (n_routes > 513) {
                ids_buf[511] = static_cast<uint32_t>(tc.n_exp - 1);
                ids_buf[512] = static_cast<uint32_t>(tc.n_exp - 1);
            }

            Array ids(ids_buf.data(), {n_routes}, mx::uint32);
            mx::eval(ids);
            SortedRoutes fast{Array(0.0f), Array(0.0f), Array(0.0f)};
            SortedRoutes stock{Array(0.0f), Array(0.0f), Array(0.0f)};
            {
                ScopedEnv on("VESPERFORGE_INKLING2_FAST_ROUTE_SORT", "1");
                const uint64_t c0 = inkling2_fast_route_sort_calls.load(std::memory_order_relaxed);
                fast = inkling2_sort_routes_metal(ids, tc.n_exp, tc.top_k);
                check(inkling2_fast_route_sort_calls.load(std::memory_order_relaxed) == c0 + 1,
                      std::string(tc.label) + " must increment fast route sort counter by 1");
            }
            {
                ScopedEnv off("VESPERFORGE_INKLING2_FAST_ROUTE_SORT", "0");
                const uint64_t c0 = inkling2_fast_route_sort_calls.load(std::memory_order_relaxed);
                stock = inkling2_sort_routes_metal(ids, tc.n_exp, tc.top_k);
                check(inkling2_fast_route_sort_calls.load(std::memory_order_relaxed) == c0,
                      std::string(tc.label) + " ENV=0 must bypass fast route sort kernel");
            }
            check(bits_equal(fast.sorted_rhs, stock.sorted_rhs) &&
                  bits_equal(fast.lhs_w13, stock.lhs_w13) &&
                  bits_equal(fast.inverse, stock.inverse),
                  std::string(tc.label) + " outputs must match stock at 0 ULP");
        }
    }

    // Full MoE forward 0-ULP sort parity (NVFP4 and MXFP8) at 64 rows.
    {
        Inkling2Config cfg = Inkling2Config::mini_synthetic();
        cfg.hidden_size = 64;
        cfg.intermediate_size = 64;
        cfg.n_routed_experts = 16;
        cfg.num_experts_per_tok = 4;
        Array h = rand_bf16({64, cfg.hidden_size}, rng, 0.25f);
        for (const bool use_nvfp4 : {true, false}) {
            Inkling2MoeWeights moe;
            moe.gate_weight = rand_bf16({cfg.n_routed_experts, cfg.hidden_size}, rng, 0.2f);
            moe.gate_bias = rand_f32({cfg.n_routed_experts}, rng, 0.1f);
            if (use_nvfp4) {
                moe.w13 = make_nvfp4_bank(cfg.n_routed_experts, 2 * cfg.intermediate_size, cfg.hidden_size, rng);
                moe.w2 = make_nvfp4_bank(cfg.n_routed_experts, cfg.hidden_size, cfg.intermediate_size, rng);
            } else {
                moe.w13 = make_mxfp8_bank(cfg.n_routed_experts, 2 * cfg.intermediate_size, cfg.hidden_size, rng);
                moe.w2 = make_mxfp8_bank(cfg.n_routed_experts, cfg.hidden_size, cfg.intermediate_size, rng);
            }
            Array out_fast(0.0f), out_stock(0.0f);
            {
                ScopedEnv on("VESPERFORGE_INKLING2_FAST_ROUTE_SORT", "1");
                const uint64_t c0 = inkling2_fast_route_sort_calls.load(std::memory_order_relaxed);
                out_fast = inkling2_moe_forward(h, moe, cfg, false);
                check(inkling2_fast_route_sort_calls.load(std::memory_order_relaxed) == c0 + 1,
                      "inkling2_moe_forward must dispatch fast route sort at 64 rows");
            }
            {
                ScopedEnv off("VESPERFORGE_INKLING2_FAST_ROUTE_SORT", "0");
                const uint64_t c0 = inkling2_fast_route_sort_calls.load(std::memory_order_relaxed);
                out_stock = inkling2_moe_forward(h, moe, cfg, false);
                check(inkling2_fast_route_sort_calls.load(std::memory_order_relaxed) == c0,
                      "ENV=0 must disable fast route sort in inkling2_moe_forward");
            }
            check(bits_equal(out_fast, out_stock),
                  "inkling2_moe_forward fast route sort must match stock at 0 ULP");
        }
    }

    // 36b. Negative fallbacks: t_len == 0, t_len <= 16, n_routes > 65536, num_experts > 512, eid >= num_experts.
    {
        ScopedEnv on("VESPERFORGE_INKLING2_FAST_ROUTE_SORT", "1");

        // Empty (t_len == 0).
        {
            const uint64_t c0 = inkling2_fast_route_sort_calls.load(std::memory_order_relaxed);
            SortedRoutes sr = inkling2_sort_routes_metal(mx::zeros({0}, mx::uint32), 128, 8);
            check(inkling2_fast_route_sort_calls.load(std::memory_order_relaxed) == c0 &&
                  sr.sorted_rhs.shape() == mx::Shape{0} && sr.lhs_w13.shape() == mx::Shape{0} &&
                  sr.inverse.shape() == mx::Shape{0},
                  "t_len==0 must return empty uint32 routes without launching kernel");

            Inkling2Config cfg = Inkling2Config::mini_synthetic();
            Inkling2MoeWeights moe;
            Array empty_h = mx::zeros({0, cfg.hidden_size}, mx::bfloat16);
            Array empty_out = inkling2_moe_forward(empty_h, moe, cfg, false);
            check(empty_out.shape() == mx::Shape{0, cfg.hidden_size} && empty_out.dtype() == mx::bfloat16 &&
                  inkling2_fast_route_sort_calls.load(std::memory_order_relaxed) == c0,
                  "inkling2_moe_forward with t_len==0 must return empty BF16 output");
        }

        // Small t_len == 16 guard.
        {
            std::vector<uint32_t> small_v(16 * 8);
            for (size_t i = 0; i < small_v.size(); ++i) small_v[i] = static_cast<uint32_t>(i % 32);
            Array small_ids(small_v.data(), {16 * 8}, mx::uint32);
            const uint64_t c0 = inkling2_fast_route_sort_calls.load(std::memory_order_relaxed);
            SortedRoutes sr = inkling2_sort_routes_metal(small_ids, 128, 8);
            SortedRoutes ref = inkling2_sort_routes_stock(small_ids, 8);
            check(inkling2_fast_route_sort_calls.load(std::memory_order_relaxed) == c0 &&
                  bits_equal(sr.sorted_rhs, ref.sorted_rhs) &&
                  bits_equal(sr.lhs_w13, ref.lhs_w13) &&
                  bits_equal(sr.inverse, ref.inverse),
                  "t_len<=16 must fall back to stock");
        }

        // Oversized n_routes > 65536 guard (8193 * 8 = 65544).
        {
            const int big_n = 8193 * 8;
            std::vector<uint32_t> big_v(static_cast<size_t>(big_n));
            for (int i = 0; i < big_n; ++i) big_v[static_cast<size_t>(i)] = static_cast<uint32_t>((i * 37) % 128);
            Array big_ids(big_v.data(), {big_n}, mx::uint32);
            const uint64_t c0 = inkling2_fast_route_sort_calls.load(std::memory_order_relaxed);
            SortedRoutes sr = inkling2_sort_routes_metal(big_ids, 128, 8);
            SortedRoutes ref = inkling2_sort_routes_stock(big_ids, 8);
            check(inkling2_fast_route_sort_calls.load(std::memory_order_relaxed) == c0 &&
                  bits_equal(sr.sorted_rhs, ref.sorted_rhs) &&
                  bits_equal(sr.lhs_w13, ref.lhs_w13) &&
                  bits_equal(sr.inverse, ref.inverse),
                  "n_routes > 65536 must fall back to stock");
        }

        // Oversized num_experts > 512 guard.
        {
            std::vector<uint32_t> ex_v(20 * 8);
            for (size_t i = 0; i < ex_v.size(); ++i) ex_v[i] = static_cast<uint32_t>(i % 513);
            Array ex_ids(ex_v.data(), {20 * 8}, mx::uint32);
            const uint64_t c0 = inkling2_fast_route_sort_calls.load(std::memory_order_relaxed);
            SortedRoutes sr = inkling2_sort_routes_metal(ex_ids, 513, 8);
            SortedRoutes ref = inkling2_sort_routes_stock(ex_ids, 8);
            check(inkling2_fast_route_sort_calls.load(std::memory_order_relaxed) == c0 &&
                  bits_equal(sr.sorted_rhs, ref.sorted_rhs) &&
                  bits_equal(sr.lhs_w13, ref.lhs_w13) &&
                  bits_equal(sr.inverse, ref.inverse),
                  "num_experts > 512 must fall back to stock");
        }

        // Out-of-bounds eid >= num_experts guard.
        {
            std::vector<uint32_t> oob_v(20 * 8);
            for (size_t i = 0; i < oob_v.size(); ++i) oob_v[i] = static_cast<uint32_t>(i % 128);
            oob_v[17] = 128u;
            oob_v[99] = 999999u;
            Array oob_ids(oob_v.data(), {20 * 8}, mx::uint32);
            const uint64_t c0 = inkling2_fast_route_sort_calls.load(std::memory_order_relaxed);
            SortedRoutes sr = inkling2_sort_routes_metal(oob_ids, 128, 8);
            SortedRoutes ref = inkling2_sort_routes_stock(oob_ids, 8);
            check(inkling2_fast_route_sort_calls.load(std::memory_order_relaxed) == c0 &&
                  bits_equal(sr.sorted_rhs, ref.sorted_rhs) &&
                  bits_equal(sr.lhs_w13, ref.lhs_w13) &&
                  bits_equal(sr.inverse, ref.inverse),
                  "eid >= num_experts must safely fall back to stock");
        }
    }

    // 36c. Row-isolated special values (qNaN, +/-Inf, 0x0001 subnormal, -0.0f) in MoE prefill (t_len = 24).
    {
        Inkling2Config cfg = Inkling2Config::mini_synthetic();
        cfg.hidden_size = 64;
        cfg.intermediate_size = 64;
        cfg.n_routed_experts = 16;
        cfg.num_experts_per_tok = 4;
        const int t_len = 24;
        const int d = cfg.hidden_size;

        Inkling2MoeWeights moe;
        moe.gate_weight = rand_bf16({cfg.n_routed_experts, d}, rng, 0.2f);
        moe.gate_bias = rand_f32({cfg.n_routed_experts}, rng, 0.1f);
        moe.w13 = make_nvfp4_bank(cfg.n_routed_experts, 2 * cfg.intermediate_size, d, rng);
        moe.w2 = make_nvfp4_bank(cfg.n_routed_experts, d, cfg.intermediate_size, rng);

        Array base_bf16 = rand_bf16({t_len, d}, rng, 0.25f);
        mx::eval(base_bf16);
        std::vector<uint16_t> bits(static_cast<size_t>(t_len * d));
        std::memcpy(bits.data(), base_bf16.data<uint16_t>(), bits.size() * sizeof(uint16_t));

        // Row 0: qNaN (0x7FC0).
        bits[0 * d + 3] = 0x7FC0u;
        // Row 1: +Inf (0x7F80) and -Inf (0xFF80).
        bits[1 * d + 0] = 0x7F80u;
        bits[1 * d + 1] = 0xFF80u;
        // Row 2: smallest positive BF16 subnormal (0x0001) across all lanes.
        for (int c = 0; c < d; ++c) {
            bits[2 * d + c] = 0x0001u;
        }
        // Row 3: -0.0f (0x8000) and +0.0f (0x0000).
        for (int c = 0; c < d; ++c) {
            bits[3 * d + c] = (c % 2 == 0) ? 0x8000u : 0x0000u;
        }

        Array h_special = mx::view(Array(bits.data(), {t_len, d}, mx::uint16), mx::bfloat16);
        mx::eval(h_special);

        Array out_fast(0.0f), out_stock(0.0f);
        {
            ScopedEnv on("VESPERFORGE_INKLING2_FAST_ROUTE_SORT", "1");
            const uint64_t c0 = inkling2_fast_route_sort_calls.load(std::memory_order_relaxed);
            out_fast = inkling2_moe_forward(h_special, moe, cfg, false);
            check(inkling2_fast_route_sort_calls.load(std::memory_order_relaxed) == c0 + 1,
                  "special-value MoE prefill must invoke fast route sort");
        }
        {
            ScopedEnv off("VESPERFORGE_INKLING2_FAST_ROUTE_SORT", "0");
            out_stock = inkling2_moe_forward(h_special, moe, cfg, false);
        }
        Array finite_fast = mx::slice(out_fast, {2, 0}, {t_len, d});
        Array finite_stock = mx::slice(out_stock, {2, 0}, {t_len, d});
        Array all_fin = mx::all(mx::isfinite(finite_fast));
        mx::eval(all_fin);
        check(all_fin.item<bool>(), "row 0 qNaN and row 1 +/-Inf must not contaminate rows 2..23");
        check(bits_equal(finite_fast, finite_stock),
              "subnormal 0x0001, -0.0f and finite rows must match stock at 0 ULP");
    }

    // 36d. Real production call chain (looped trunk prefill, t_len = 24) and CPU negative fallback.
    {
        const Inkling2Config cfg = Inkling2Config::mini_synthetic();
        const Inkling2Model model = build_synthetic_model(cfg, 3604);
        std::vector<int32_t> prompt(24);
        for (int i = 0; i < 24; ++i) {
            prompt[static_cast<size_t>(i)] = (i * 7 + 3) % cfg.unpadded_vocab_size;
        }

        Inkling2Session sess_fast(cfg);
        Inkling2Session sess_stock(cfg);
        Array logits_fast(0.0f), logits_stock(0.0f);
        {
            ScopedEnv on("VESPERFORGE_INKLING2_FAST_ROUTE_SORT", "1");
            const uint64_t c0 = inkling2_fast_route_sort_calls.load(std::memory_order_relaxed);
            logits_fast = forward_prefill(model, sess_fast, prompt, vf::precision::exact, true);
            const uint64_t delta = inkling2_fast_route_sort_calls.load(std::memory_order_relaxed) - c0;
            check(delta == static_cast<uint64_t>(cfg.num_visits()),
                  "production prefill (t_len=24) must dispatch fast route sort once per visit");
        }
        {
            ScopedEnv off("VESPERFORGE_INKLING2_FAST_ROUTE_SORT", "0");
            const uint64_t c0 = inkling2_fast_route_sort_calls.load(std::memory_order_relaxed);
            logits_stock = forward_prefill(model, sess_stock, prompt, vf::precision::exact, true);
            check(inkling2_fast_route_sort_calls.load(std::memory_order_relaxed) == c0,
                  "ENV=0 must bypass fast route sort across production prefill");
        }
        check(bits_equal(logits_fast, logits_stock),
              "production looped-trunk prefill logits must match stock at 0 ULP");

        // CPU device fallback must bypass GPU kernel and match stock bit-identically.
        std::vector<uint32_t> cpu_v(24 * 8);
        for (size_t i = 0; i < cpu_v.size(); ++i) cpu_v[i] = static_cast<uint32_t>((i * 13) % 64);
        Array cpu_ids(cpu_v.data(), {24 * 8}, mx::uint32);
        mx::eval(cpu_ids);
        {
            ScopedEnv on("VESPERFORGE_INKLING2_FAST_ROUTE_SORT", "1");
            const ScopedDevice cpu_guard(mx::Device::cpu);
            const uint64_t c0 = inkling2_fast_route_sort_calls.load(std::memory_order_relaxed);
            SortedRoutes sr = inkling2_sort_routes_metal(cpu_ids, 64, 8);
            SortedRoutes ref = inkling2_sort_routes_stock(cpu_ids, 8);
            check(inkling2_fast_route_sort_calls.load(std::memory_order_relaxed) == c0 &&
                  bits_equal(sr.sorted_rhs, ref.sorted_rhs) &&
                  bits_equal(sr.lhs_w13, ref.lhs_w13) &&
                  bits_equal(sr.inverse, ref.inverse),
                  "CPU default device must bypass Metal sort kernel and match stock");
        }
    }

    std::cout << "PASS: moe_fast_route_sort_mechanical_gates\n";
}

// 37. 32-lane register parallel MoE router mechanical gates:
//     (1) 1D offset==4u + mx::eval + call counter +1 + ENV=0 0-ULP parity;
//     (2) exact tied-score lowest-index tie-breaking (finite and +/-Inf);
//     (3) qNaN / +/-Inf / subnormal 0x0001 / -0.0f row isolation;
//     (4) non-multiple-of-32 E, T=0, CPU fallback, and BF16 + FP32 gate_bias.
void test_moe_fast_route_mechanical_gates() {
    struct ScopedEnv {
        const char* name;
        ScopedEnv(const char* n, const char* v) : name(n) { ::setenv(name, v, 1); }
        ~ScopedEnv() { ::unsetenv(name); }
    };
    struct ScopedDevice {
        mx::Device prev = mx::default_device();
        explicit ScopedDevice(mx::Device next) { mx::set_default_device(next); }
        ~ScopedDevice() { mx::set_default_device(prev); }
    };

    std::mt19937 rng(3701);

    // 37a. 1D offset() == 4u slice + mx::eval + call counter +1 + ENV=0 parity.
    {
        const int t_len = 5;
        const int d = 64;
        const int n_exp = 128;
        const int top_k = 8;

        Array h_flat = rand_bf16({2 + t_len * d}, rng, 0.3f);
        Array h_off = mx::reshape(mx::slice(h_flat, {2}, {2 + t_len * d}), {t_len, d});
        mx::eval(h_off);
        check(h_off.flags().row_contiguous && h_off.offset() == 4u,
              "h_off must be row_contiguous with byte offset == 4u");

        Array w_gate = rand_bf16({n_exp, d}, rng, 0.2f);
        Array b_f32_flat = rand_f32({1 + n_exp}, rng, 0.15f);
        Array b_f32_off = mx::slice(b_f32_flat, {1}, {1 + n_exp});
        mx::eval(b_f32_off);
        check(b_f32_off.flags().row_contiguous && b_f32_off.offset() == 4u,
              "b_f32_off must be row_contiguous with byte offset == 4u");

        Array b_bf16_flat = rand_bf16({2 + n_exp}, rng, 0.15f);
        Array b_bf16_off = mx::slice(b_bf16_flat, {2}, {2 + n_exp});
        mx::eval(b_bf16_off);
        check(b_bf16_off.flags().row_contiguous && b_bf16_off.offset() == 4u,
              "b_bf16_off must be row_contiguous with byte offset == 4u");

        for (const bool bf16_bias : {false, true}) {
            const Array& bias_arr = bf16_bias ? b_bf16_off : b_f32_off;
            RouterOutput fast{Array(0u), Array(0.0f)};
            RouterOutput stock{Array(0u), Array(0.0f)};
            {
                ScopedEnv on("VESPERFORGE_INKLING2_FAST_ROUTE", "1");
                const uint64_t c0 = inkling2_fast_route_calls.load(std::memory_order_relaxed);
                fast = inkling2_route_metal(h_off, w_gate, bias_arr, top_k, 8.0f, true);
                check(inkling2_fast_route_calls.load(std::memory_order_relaxed) == c0 + 1,
                      "offset==4u route must dispatch 32-lane fast router (+1)");
            }
            {
                ScopedEnv off("VESPERFORGE_INKLING2_FAST_ROUTE", "0");
                const uint64_t c0 = inkling2_fast_route_calls.load(std::memory_order_relaxed);
                stock = inkling2_route_metal(h_off, w_gate, bias_arr, top_k, 8.0f, true);
                check(inkling2_fast_route_calls.load(std::memory_order_relaxed) == c0,
                      "ENV=0 must bypass 32-lane fast router (+0)");
            }
            check(bits_equal(fast.expert_ids, stock.expert_ids) &&
                  bits_equal(fast.weights, stock.weights),
                  "offset==4u 32-lane router must match stock at 0 ULP");
        }
    }

    // 37b. Tied-score lowest-index tie-break (all-equal, intra/cross-lane partial ties, +/-Inf ties).
    {
        const int d = 32;
        const int n_exp = 256;
        const int top_k = 8;
        Array h_zero = mx::zeros({3, d}, mx::bfloat16);
        Array w_zero = mx::zeros({n_exp, d}, mx::bfloat16);
        mx::eval({h_zero, w_zero});

        auto run_tie_case = [&](const std::vector<float>& bias_vec,
                                const std::vector<uint32_t>& expected_ids,
                                const char* label) {
            Array bias(bias_vec.data(), {n_exp}, mx::float32);
            mx::eval(bias);
            RouterOutput fast{Array(0u), Array(0.0f)};
            RouterOutput stock{Array(0u), Array(0.0f)};
            {
                ScopedEnv on("VESPERFORGE_INKLING2_FAST_ROUTE", "1");
                fast = inkling2_route_metal(h_zero, w_zero, bias, top_k, 8.0f, true);
            }
            {
                ScopedEnv off("VESPERFORGE_INKLING2_FAST_ROUTE", "0");
                stock = inkling2_route_metal(h_zero, w_zero, bias, top_k, 8.0f, true);
            }
            check(bits_equal(fast.expert_ids, stock.expert_ids) &&
                  bits_equal(fast.weights, stock.weights),
                  std::string(label) + " must match stock at 0 ULP");
            Array ids_c = mx::contiguous(fast.expert_ids);
            mx::eval(ids_c);
            const uint32_t* p = ids_c.data<uint32_t>();
            for (int r = 0; r < 3; ++r) {
                for (int k = 0; k < top_k; ++k) {
                    check(p[r * top_k + k] == expected_ids[static_cast<size_t>(k)],
                          std::string(label) + " lowest-index tie-break mismatch");
                }
            }
        };

        // All 256 experts tied at 0.0.
        run_tie_case(std::vector<float>(n_exp, 0.0f), {0, 1, 2, 3, 4, 5, 6, 7}, "all-equal-zero");

        // Intra-lane (3, 35, 67) and cross-lane (5, 37, 100) ties at +10.0, plus (1, 2, 33) at +5.0.
        {
            std::vector<float> b(n_exp, 0.0f);
            for (int idx : {3, 35, 67, 5, 37, 100}) b[static_cast<size_t>(idx)] = 10.0f;
            for (int idx : {1, 33, 2}) b[static_cast<size_t>(idx)] = 5.0f;
            run_tie_case(b, {3, 5, 35, 37, 67, 100, 1, 2}, "partial-ties");
        }

        // All -Inf ties.
        run_tie_case(std::vector<float>(n_exp, -std::numeric_limits<float>::infinity()),
                     {0, 1, 2, 3, 4, 5, 6, 7}, "all-neg-inf");

        // Multiple +Inf ties across lanes.
        {
            std::vector<float> b(n_exp, 0.0f);
            for (int idx : {9, 41, 2, 34}) b[static_cast<size_t>(idx)] = std::numeric_limits<float>::infinity();
            run_tie_case(b, {2, 9, 34, 41, 0, 1, 3, 4}, "pos-inf-ties");
        }
    }

    // 37c. qNaN / +/-Inf / subnormal 0x0001 / -0.0f row isolation.
    {
        const int t_len = 8;
        const int d = 64;
        const int n_exp = 100;
        const int top_k = 8;

        Array w_gate = rand_bf16({n_exp, d}, rng, 0.2f);
        Array bias = rand_f32({n_exp}, rng, 0.1f);
        Array base_bf16 = rand_bf16({t_len, d}, rng, 0.25f);
        mx::eval({w_gate, bias, base_bf16});

        std::vector<uint16_t> bits(static_cast<size_t>(t_len * d));
        std::memcpy(bits.data(), base_bf16.data<uint16_t>(), bits.size() * sizeof(uint16_t));
        bits[0 * d + 5] = 0x7FC0u;  // row 0: qNaN
        bits[1 * d + 0] = 0x7F80u;  // row 1: +Inf
        bits[1 * d + 1] = 0xFF80u;  // row 1: -Inf
        for (int c = 0; c < d; ++c) {
            bits[2 * d + c] = 0x0001u;                       // row 2: BF16 subnormal
            bits[3 * d + c] = (c % 2 == 0) ? 0x8000u : 0u;   // row 3: -0.0f / +0.0f
        }
        Array h_special = mx::view(Array(bits.data(), {t_len, d}, mx::uint16), mx::bfloat16);
        mx::eval(h_special);

        RouterOutput fast{Array(0u), Array(0.0f)};
        RouterOutput stock{Array(0u), Array(0.0f)};
        {
            ScopedEnv on("VESPERFORGE_INKLING2_FAST_ROUTE", "1");
            fast = inkling2_route_metal(h_special, w_gate, bias, top_k, 8.0f, true);
        }
        {
            ScopedEnv off("VESPERFORGE_INKLING2_FAST_ROUTE", "0");
            stock = inkling2_route_metal(h_special, w_gate, bias, top_k, 8.0f, true);
        }

        // Row 0 qNaN must stay in-bounds [0, n_exp).
        Array row0_ids = mx::contiguous(mx::slice(fast.expert_ids, {0, 0}, {1, top_k}));
        mx::eval(row0_ids);
        const uint32_t* r0 = row0_ids.data<uint32_t>();
        for (int k = 0; k < top_k; ++k) {
            check(r0[k] < static_cast<uint32_t>(n_exp), "qNaN row expert_id must stay in bounds");
        }

        // Rows 2..7 must be finite and 0-ULP identical to stock.
        Array fin_ids_fast = mx::slice(fast.expert_ids, {2, 0}, {t_len, top_k});
        Array fin_ids_stock = mx::slice(stock.expert_ids, {2, 0}, {t_len, top_k});
        Array fin_w_fast = mx::slice(fast.weights, {2, 0}, {t_len, top_k});
        Array fin_w_stock = mx::slice(stock.weights, {2, 0}, {t_len, top_k});
        Array all_fin = mx::all(mx::isfinite(fin_w_fast));
        mx::eval(all_fin);
        check(all_fin.item<bool>(), "qNaN and +/-Inf rows must not contaminate rows 2..7");
        check(bits_equal(fin_ids_fast, fin_ids_stock) && bits_equal(fin_w_fast, fin_w_stock),
              "subnormal, -0.0f and finite rows must match stock at 0 ULP");
    }

    // 37d. Non-multiple-of-32 E, T=0, CPU fallback, and BF16 + FP32 gate_bias.
    {
        struct Case {
            int t_len;
            int n_exp;
            int top_k;
            bool bf16_bias;
        };
        const Case cases[] = {
            {1, 16, 4, false},
            {4, 33, 8, true},
            {7, 100, 8, false},
            {17, 128, 8, true},
            {4, 255, 8, false},
            {33, 256, 8, true},
        };
        const int d = 64;
        for (const auto& tc : cases) {
            Array h = rand_bf16({tc.t_len, d}, rng, 0.25f);
            Array w_gate = rand_bf16({tc.n_exp, d}, rng, 0.2f);
            Array bias = tc.bf16_bias ? rand_bf16({tc.n_exp}, rng, 0.15f)
                                      : rand_f32({tc.n_exp}, rng, 0.15f);
            mx::eval({h, w_gate, bias});

            RouterOutput fast{Array(0u), Array(0.0f)};
            RouterOutput stock{Array(0u), Array(0.0f)};
            {
                ScopedEnv on("VESPERFORGE_INKLING2_FAST_ROUTE", "1");
                const uint64_t c0 = inkling2_fast_route_calls.load(std::memory_order_relaxed);
                fast = inkling2_route_metal(h, w_gate, bias, tc.top_k, 8.0f, true);
                check(inkling2_fast_route_calls.load(std::memory_order_relaxed) == c0 + 1,
                      "non-32/BF16/FP32 case must dispatch 32-lane router (+1)");
            }
            {
                ScopedEnv off("VESPERFORGE_INKLING2_FAST_ROUTE", "0");
                stock = inkling2_route_metal(h, w_gate, bias, tc.top_k, 8.0f, true);
            }
            check(bits_equal(fast.expert_ids, stock.expert_ids) &&
                  bits_equal(fast.weights, stock.weights),
                  "non-32/BF16/FP32 router must match stock at 0 ULP");
        }

        // T=0 guard.
        {
            ScopedEnv on("VESPERFORGE_INKLING2_FAST_ROUTE", "1");
            Array h_empty = mx::zeros({0, d}, mx::bfloat16);
            Array w_gate = rand_bf16({33, d}, rng, 0.2f);
            Array bias = rand_f32({33}, rng, 0.1f);
            const uint64_t c0 = inkling2_fast_route_calls.load(std::memory_order_relaxed);
            RouterOutput out = inkling2_route_metal(h_empty, w_gate, bias, 8, 8.0f, true);
            check(inkling2_fast_route_calls.load(std::memory_order_relaxed) == c0 &&
                  out.expert_ids.shape() == mx::Shape{0, 8} && out.expert_ids.dtype() == mx::uint32 &&
                  out.weights.shape() == mx::Shape{0, 8} && out.weights.dtype() == mx::float32,
                  "T=0 must return empty router outputs without launching GPU kernel");
        }

        // CPU device fallback.
        {
            Array h = rand_bf16({4, d}, rng, 0.25f);
            Array w_gate = rand_bf16({33, d}, rng, 0.2f);
            Array bias_bf16 = rand_bf16({33}, rng, 0.15f);
            mx::eval({h, w_gate, bias_bf16});

            RouterOutput gpu_out{Array(0u), Array(0.0f)};
            {
                ScopedEnv on("VESPERFORGE_INKLING2_FAST_ROUTE", "1");
                gpu_out = inkling2_route_metal(h, w_gate, bias_bf16, 8, 8.0f, true);
                mx::eval({gpu_out.expert_ids, gpu_out.weights});
            }
            RouterOutput cpu_out{Array(0u), Array(0.0f)};
            {
                ScopedEnv on("VESPERFORGE_INKLING2_FAST_ROUTE", "1");
                const ScopedDevice cpu_guard(mx::Device::cpu);
                const uint64_t c0 = inkling2_fast_route_calls.load(std::memory_order_relaxed);
                cpu_out = inkling2_route_metal(h, w_gate, bias_bf16, 8, 8.0f, true);
                check(inkling2_fast_route_calls.load(std::memory_order_relaxed) == c0,
                      "CPU default device must bypass Metal router (+0)");
            }
            check(bits_equal(cpu_out.expert_ids, gpu_out.expert_ids),
                  "CPU fallback expert_ids must match GPU 32-lane router");
            Array w_diff = mx::max(mx::abs(cpu_out.weights - gpu_out.weights));
            mx::eval(w_diff);
            check(w_diff.item<float>() <= 1e-6f,
                  "CPU fallback weights must match GPU 32-lane router");
        }
    }

    std::cout << "PASS: moe_fast_route_mechanical_gates\n";
}

// 38. Cohort MTP multi-span BF16 capture and per-layer cross-lane batched KV projection gates:
//     1D 4B-offset slices (offset == 4u && %16 == 4), pruned-prefix qNaN/±Inf isolation,
//     prewarm_decode counter restoration, ENV=0 and CPU fallbacks, and heterogeneous
//     keep=0 / keep=1088 / keep=2048 / non-64-aligned keep=37 / dspark_disabled 0-ULP parity.
void test_cohort_mtp_spans_and_batch_mechanical_gates() {
    struct ScopedEnv {
        const char* name;
        ScopedEnv(const char* n, const char* v) : name(n) { ::setenv(name, v, 1); }
        ~ScopedEnv() { ::unsetenv(name); }
    };
    struct ScopedDevice {
        mx::Device prev;
        explicit ScopedDevice(mx::Device d) : prev(mx::default_device()) { mx::set_default_device(d); }
        ~ScopedDevice() { mx::set_default_device(prev); }
    };

    std::mt19937 rng(3801);
    const int d = 128;
    const float eps = 1e-6f;
    const float alpha4[4] = {0.15f, 0.25f, 0.30f, 0.30f};
    const Array w = rand_bf16({d}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
    mx::eval(w);

    // 38a. True 1D 4B-offset slices (byte offset == 4u && %16 == 4) for FP32 and BF16 inputs.
    {
        constexpr int total_rows = 20;
        const std::array<std::pair<int, int>, 3> spans = {{{2, 3}, {9, 4}, {15, 5}}};

        Array flat_f32 = rand_f32({1 + total_rows * d}, rng, 0.5f);
        mx::eval(flat_f32);
        Array slice_f32 = mx::reshape(mx::slice(flat_f32, {1}, {1 + total_rows * d}), {total_rows, d});
        mx::eval(slice_f32);
        check(slice_f32.offset() == 4u && (slice_f32.offset() % 16u) == 4u &&
              slice_f32.flags().row_contiguous,
              "FP32 1D slice must have true 4B offset (offset==4u && %16==4)");

        Array flat_bf16 = rand_bf16({2 + total_rows * d}, rng, 0.5f);
        mx::eval(flat_bf16);
        Array slice_bf16 = mx::reshape(mx::slice(flat_bf16, {2}, {2 + total_rows * d}), {total_rows, d});
        mx::eval(slice_bf16);
        check(slice_bf16.offset() == 4u && (slice_bf16.offset() % 16u) == 4u &&
              slice_bf16.flags().row_contiguous,
              "BF16 1D slice must have true 4B offset (offset==4u && %16==4)");

        Array gpu_f32(0.0f), stock_f32(0.0f), gpu_bf16(0.0f), stock_bf16(0.0f);
        {
            ScopedEnv on("VESPERFORGE_INKLING2_COHORT_MTP_SPANS", "1");
            const uint64_t c0 = mtp_cast_bf16_spans_calls;
            gpu_f32 = mtp_cast_bf16_spans_metal(slice_f32, spans);
            gpu_bf16 = mtp_cast_bf16_spans_metal(slice_bf16, spans);
            check(mtp_cast_bf16_spans_calls == c0 + 2,
                  "mtp_cast_bf16_spans_metal must dispatch GPU kernel for 4B-offset FP32 and BF16");
        }
        {
            ScopedEnv off("VESPERFORGE_INKLING2_COHORT_MTP_SPANS", "0");
            const uint64_t c0 = mtp_cast_bf16_spans_calls;
            stock_f32 = mtp_cast_bf16_spans_metal(slice_f32, spans);
            stock_bf16 = mtp_cast_bf16_spans_metal(slice_bf16, spans);
            check(mtp_cast_bf16_spans_calls == c0,
                  "ENV=0 must bypass mtp_cast_bf16_spans_metal (+0)");
        }
        check(bits_equal(gpu_f32, stock_f32) && bits_equal(gpu_bf16, stock_bf16),
              "4B-offset mtp_cast_bf16_spans_metal must match stock at 0 ULP");

        // 4B-offset BF16 inputs to 7-slot mtp_fuse4_rms_norm_spans_metal.
        std::array<Array, 4> hs = {Array(0.0f), Array(0.0f), Array(0.0f), Array(0.0f)};
        for (int t = 0; t < 4; ++t) {
            Array fb = rand_bf16({2 + total_rows * d}, rng, 0.4f);
            mx::eval(fb);
            hs[static_cast<size_t>(t)] =
                mx::reshape(mx::slice(fb, {2}, {2 + total_rows * d}), {total_rows, d});
        }
        mx::eval({hs[0], hs[1], hs[2], hs[3]});
        check(hs[0].offset() == 4u && (hs[0].offset() % 16u) == 4u,
              "BF16 1D h0 slice must have true 4B offset (offset==4u && %16==4)");
        Array f_gpu(0.0f), f_stock(0.0f);
        {
            ScopedEnv on("VESPERFORGE_INKLING2_COHORT_MTP_SPANS", "1");
            const uint64_t c0 = mtp_fuse4_spans_calls;
            f_gpu = mtp_fuse4_rms_norm_spans_metal(hs[0], hs[1], hs[2], hs[3], spans, alpha4, w, eps);
            check(mtp_fuse4_spans_calls == c0 + 1,
                  "mtp_fuse4_rms_norm_spans_metal must dispatch 7-slot GPU kernel (+1)");
        }
        {
            ScopedEnv off("VESPERFORGE_INKLING2_COHORT_MTP_SPANS", "0");
            const uint64_t c0 = mtp_fuse4_spans_calls;
            f_stock = mtp_fuse4_rms_norm_spans_metal(hs[0], hs[1], hs[2], hs[3], spans, alpha4, w, eps);
            check(mtp_fuse4_spans_calls == c0,
                  "ENV=0 must bypass mtp_fuse4_rms_norm_spans_metal (+0)");
        }
        check(bits_equal(f_gpu, f_stock),
              "4B-offset mtp_fuse4_rms_norm_spans_metal must match stock at 0 ULP");
    }

    // 38b. Pruned prefix poisoned with qNaN / +Inf / -Inf must not contaminate active spans.
    {
        constexpr int total_rows = 16;
        const std::array<std::pair<int, int>, 2> spans = {{{4, 4}, {12, 4}}};
        std::vector<float> buf(static_cast<size_t>(total_rows * d), 0.0f);
        std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
        for (int r = 0; r < total_rows; ++r) {
            const bool active = (r >= 4 && r < 8) || (r >= 12 && r < 16);
            for (int c = 0; c < d; ++c) {
                if (active) {
                    buf[static_cast<size_t>(r * d + c)] = dist(rng);
                } else if (c % 3 == 0) {
                    buf[static_cast<size_t>(r * d + c)] = std::numeric_limits<float>::quiet_NaN();
                } else if (c % 3 == 1) {
                    buf[static_cast<size_t>(r * d + c)] = std::numeric_limits<float>::infinity();
                } else {
                    buf[static_cast<size_t>(r * d + c)] = -std::numeric_limits<float>::infinity();
                }
            }
        }
        Array poisoned_f32(buf.data(), {total_rows, d}, mx::float32);
        Array poisoned_bf16 = mx::astype(poisoned_f32, mx::bfloat16);
        mx::eval({poisoned_f32, poisoned_bf16});

        Array cast_gpu(0.0f), cast_stock(0.0f), fuse_gpu(0.0f), fuse_stock(0.0f);
        {
            ScopedEnv on("VESPERFORGE_INKLING2_COHORT_MTP_SPANS", "1");
            cast_gpu = mtp_cast_bf16_spans_metal(poisoned_f32, spans);
            fuse_gpu = mtp_fuse4_rms_norm_spans_metal(
                poisoned_bf16, poisoned_bf16, poisoned_bf16, poisoned_bf16, spans, alpha4, w, eps);
        }
        {
            ScopedEnv off("VESPERFORGE_INKLING2_COHORT_MTP_SPANS", "0");
            cast_stock = mtp_cast_bf16_spans_metal(poisoned_f32, spans);
            fuse_stock = mtp_fuse4_rms_norm_spans_metal(
                poisoned_bf16, poisoned_bf16, poisoned_bf16, poisoned_bf16, spans, alpha4, w, eps);
        }
        Array cast_fin = mx::all(mx::isfinite(cast_gpu));
        Array fuse_fin = mx::all(mx::isfinite(fuse_gpu));
        mx::eval({cast_fin, fuse_fin});
        check(cast_fin.item<bool>() && fuse_fin.item<bool>(),
              "pruned prefix qNaN/±Inf must not contaminate active span outputs");
        check(bits_equal(cast_gpu, cast_stock) && bits_equal(fuse_gpu, fuse_stock),
              "poisoned-prefix span outputs must match stock at 0 ULP");
    }

    // 38c. Empty spans guard and CPU fallback.
    {
        Array src_f32 = rand_f32({8, d}, rng, 0.3f);
        Array src_bf16 = mx::astype(src_f32, mx::bfloat16);
        mx::eval({src_f32, src_bf16});
        const std::vector<std::pair<int, int>> empty_spans;
        const uint64_t c0 = mtp_cast_bf16_spans_calls;
        const uint64_t f0 = mtp_fuse4_spans_calls;
        Array e_cast = mtp_cast_bf16_spans_metal(src_f32, empty_spans);
        Array e_fuse = mtp_fuse4_rms_norm_spans_metal(
            src_bf16, src_bf16, src_bf16, src_bf16, empty_spans, alpha4, w, eps);
        check(e_cast.shape() == mx::Shape{0, d} && e_fuse.shape() == mx::Shape{0, d} &&
              mtp_cast_bf16_spans_calls == c0 && mtp_fuse4_spans_calls == f0,
              "empty spans must return {0, d} without launching GPU kernels");

        const std::array<std::pair<int, int>, 2> spans = {{{1, 3}, {5, 2}}};
        Array gpu_cast = mtp_cast_bf16_spans_metal(src_f32, spans);
        Array gpu_fuse = mtp_fuse4_rms_norm_spans_metal(
            src_bf16, src_bf16, src_bf16, src_bf16, spans, alpha4, w, eps);
        mx::eval({gpu_cast, gpu_fuse});
        Array cpu_cast(0.0f), cpu_fuse(0.0f);
        {
            const ScopedDevice cpu_guard(mx::Device::cpu);
            const uint64_t cc0 = mtp_cast_bf16_spans_calls;
            const uint64_t cf0 = mtp_fuse4_spans_calls;
            cpu_cast = mtp_cast_bf16_spans_metal(src_f32, spans);
            cpu_fuse = mtp_fuse4_rms_norm_spans_metal(
                src_bf16, src_bf16, src_bf16, src_bf16, spans, alpha4, w, eps);
            check(mtp_cast_bf16_spans_calls == cc0 && mtp_fuse4_spans_calls == cf0,
                  "CPU default device must bypass Metal span kernels (+0)");
        }
        check(bits_equal(gpu_cast, cpu_cast), "CPU fallback cast_bf16_spans must match GPU at 0 ULP");
        Array fuse_diff = mx::max(mx::abs(mx::astype(gpu_fuse, mx::float32) -
                                          mx::astype(cpu_fuse, mx::float32)));
        mx::eval(fuse_diff);
        check(fuse_diff.item<float>() <= 1e-2f, "CPU fallback fuse4_rms_norm_spans must match GPU");
    }

    // 38d. prewarm_decode isomorphic prewarm and counter restoration.
    {
        const Inkling2Config cfg = Inkling2Config::mini_synthetic();
        const Inkling2Model model = build_synthetic_model(cfg, 3802);
        const uint64_t c_cast = mtp_cast_bf16_spans_calls;
        const uint64_t c_fuse = mtp_fuse4_spans_calls;
        const uint64_t c_batch = mtp_cohort_layer_batch_calls;
        prewarm_decode(model);
        check(mtp_cast_bf16_spans_calls == c_cast &&
              mtp_fuse4_spans_calls == c_fuse &&
              mtp_cohort_layer_batch_calls == c_batch,
              "prewarm_decode must restore all cohort MTP thread-local counters");
    }

    // 38e. inject_mtp_context_kv_cohort: BM=64 probe, heterogeneous lanes (keep=0, 1088, 2048,
    //      non-64-aligned 37 fallback, dspark_disabled), and ENV=0 strict 0-ULP parity.
    {
        Inkling2Config cfg;
        cfg.hidden_size = 256;
        cfg.num_attention_heads = 4;
        cfg.num_key_value_heads = 2;
        cfg.head_dim = 64;
        cfg.mtp_num_layers = 3;
        Inkling2Model model(cfg);
        model.mtp.emplace();
        model.mtp->fuse_alpha = {
            0.15f, 0.25f, 0.30f, 0.30f,
            0.10f, 0.20f, 0.35f, 0.35f,
            0.20f, 0.20f, 0.25f, 0.35f,
        };
        const int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        model.mtp->layers.resize(3);
        for (int l = 0; l < 3; ++l) {
            auto& ml = model.mtp->layers[static_cast<size_t>(l)];
            ml.dflare_norm = rand_bf16({cfg.hidden_size}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
            ml.k_proj_ctx = rand_bf16({kv_dim, cfg.hidden_size}, rng, 0.1f);
            ml.v_proj_ctx = rand_bf16({kv_dim, cfg.hidden_size}, rng, 0.1f);
            ml.k_norm_ctx = rand_bf16({cfg.head_dim}, rng, 0.2f) + Array(1.0f, mx::bfloat16);
            mx::eval({ml.dflare_norm, ml.k_proj_ctx, ml.v_proj_ctx, ml.k_norm_ctx});
        }
        check(inkling2_mtp_bm64_batch_is_exact(model, true),
              "BM=64 private-stream 0-ULP probe must pass for dense BF16 MTP KV projection");

        // 4 lanes: lane 0 keep=1088/2048/37, lane 1 keep=1088/2048/37, lane 2 keep=0/0/0, lane 3 dspark_disabled.
        // ml=0 (1088, 1088) -> batched (+1); ml=1 (2048, 2048) -> batched (+1); ml=2 (37, 37) -> non-64 fallback (+0).
        constexpr int total_rows = 4096;
        std::vector<Array> captured;
        captured.reserve(4);
        for (int t = 0; t < 4; ++t) {
            captured.push_back(rand_bf16({total_rows, cfg.hidden_size}, rng, 0.35f));
        }
        mx::eval(captured);

        Inkling2Session fa0(cfg), fa1(cfg), fa2(cfg), fa3(cfg);
        Inkling2Session fb0(cfg), fb1(cfg), fb2(cfg), fb3(cfg);
        fa3.disable_dspark();
        fb3.disable_dspark();

        std::array<std::vector<MtpCohortLayerSpan>, 3> spans_a = {{
            {MtpCohortLayerSpan{&fa0, 960, 1088}, MtpCohortLayerSpan{&fa1, 3008, 1088}},
            {MtpCohortLayerSpan{&fa0, 0, 2048}, MtpCohortLayerSpan{&fa1, 2048, 2048}},
            {MtpCohortLayerSpan{&fa0, 2011, 37}, MtpCohortLayerSpan{&fa1, 4059, 37}},
        }};
        std::array<std::vector<MtpCohortLayerSpan>, 3> spans_b = {{
            {MtpCohortLayerSpan{&fb0, 960, 1088}, MtpCohortLayerSpan{&fb1, 3008, 1088}},
            {MtpCohortLayerSpan{&fb0, 0, 2048}, MtpCohortLayerSpan{&fb1, 2048, 2048}},
            {MtpCohortLayerSpan{&fb0, 2011, 37}, MtpCohortLayerSpan{&fb1, 4059, 37}},
        }};

        {
            ScopedEnv on("VESPERFORGE_INKLING2_COHORT_MTP_SPANS", "1");
            const uint64_t b0 = mtp_cohort_layer_batch_calls;
            const uint64_t f0 = mtp_fuse4_spans_calls;
            inject_mtp_context_kv_cohort(model, captured, spans_a, true);
            check(mtp_cohort_layer_batch_calls == b0 + 2 && mtp_fuse4_spans_calls == f0 + 2,
                  "cohort injection must batch only 64-aligned layers ml=0,1 and fall back on ml=2 (keep=37)");
        }
        {
            ScopedEnv off("VESPERFORGE_INKLING2_COHORT_MTP_SPANS", "0");
            const uint64_t b0 = mtp_cohort_layer_batch_calls;
            inject_mtp_context_kv_cohort(model, captured, spans_b, true);
            check(mtp_cohort_layer_batch_calls == b0,
                  "ENV=0 must disable cohort layer batching (+0)");
        }

        for (int ml = 0; ml < 3; ++ml) {
            check(bits_equal(fa0.mtp_kv(ml).swa_ring.raw_k(), fb0.mtp_kv(ml).swa_ring.raw_k()) &&
                  bits_equal(fa0.mtp_kv(ml).swa_ring.raw_v(), fb0.mtp_kv(ml).swa_ring.raw_v()) &&
                  bits_equal(fa1.mtp_kv(ml).swa_ring.raw_k(), fb1.mtp_kv(ml).swa_ring.raw_k()) &&
                  bits_equal(fa1.mtp_kv(ml).swa_ring.raw_v(), fb1.mtp_kv(ml).swa_ring.raw_v()),
                  "heterogeneous cohort MTP KV injection must match ENV=0 at 0 ULP");
            check(!fa2.mtp_kv(ml).swa_ring.allocated() && !fa3.mtp_kv(ml).swa_ring.allocated(),
                  "keep=0 and dspark_disabled lanes must remain unallocated");
        }
    }

    // 38f. End-to-end forward_prefill_cohort W=2 s_len=2048 tail chunk (any_mtp_pruned=true,
    //      any_capture_pruned=false): verifies zero-concat capture + cohort batching at 0 ULP.
    {
        const Inkling2Config cfg = Inkling2Config::mini_synthetic();
        const Inkling2Model model = build_synthetic_model(cfg, 3803);
        std::vector<int32_t> tok0(2048), tok1(2048);
        for (int i = 0; i < 2048; ++i) {
            tok0[static_cast<size_t>(i)] = (i * 7 + 1) % cfg.unpadded_vocab_size;
            tok1[static_cast<size_t>(i)] = (i * 11 + 3) % cfg.unpadded_vocab_size;
        }
        Inkling2Session sa0(cfg), sa1(cfg), sb0(cfg), sb1(cfg);
        const std::array<PrefillLane, 2> lanes_a = {
            PrefillLane{&sa0, tok0, 0, true},
            PrefillLane{&sa1, tok1, 0, true},
        };
        const std::array<PrefillLane, 2> lanes_b = {
            PrefillLane{&sb0, tok0, 0, true},
            PrefillLane{&sb1, tok1, 0, true},
        };
        Array la(0.0f), lb(0.0f);
        {
            ScopedEnv prune_on("VESPERFORGE_INKLING2_MTP_PRUNE", "1");
            ScopedEnv spans_on("VESPERFORGE_INKLING2_COHORT_MTP_SPANS", "1");
            const uint64_t b0 = mtp_cohort_layer_batch_calls;
            const uint64_t c0 = mtp_cast_bf16_spans_calls;
            la = forward_prefill_cohort(model, lanes_a, vf::precision::exact, false);
            check(mtp_cohort_layer_batch_calls > b0,
                  "W=2 s_len=2048 tail chunk must dispatch cohort MTP layer batching");
            check(mtp_cast_bf16_spans_calls == c0,
                  "all-retained tail chunk (any_capture_pruned=false) must skip span capture kernel");
        }
        {
            ScopedEnv prune_on("VESPERFORGE_INKLING2_MTP_PRUNE", "1");
            ScopedEnv spans_off("VESPERFORGE_INKLING2_COHORT_MTP_SPANS", "0");
            lb = forward_prefill_cohort(model, lanes_b, vf::precision::exact, false);
        }
        check(bits_equal(la, lb), "W=2 s_len=2048 cohort prefill logits must match ENV=0 at 0 ULP");
        for (int ml = 0; ml < cfg.mtp_num_layers; ++ml) {
            check(bits_equal(sa0.mtp_kv(ml).swa_ring.raw_k(), sb0.mtp_kv(ml).swa_ring.raw_k()) &&
                  bits_equal(sa0.mtp_kv(ml).swa_ring.raw_v(), sb0.mtp_kv(ml).swa_ring.raw_v()) &&
                  bits_equal(sa1.mtp_kv(ml).swa_ring.raw_k(), sb1.mtp_kv(ml).swa_ring.raw_k()) &&
                  bits_equal(sa1.mtp_kv(ml).swa_ring.raw_v(), sb1.mtp_kv(ml).swa_ring.raw_v()),
                  "W=2 s_len=2048 cohort prefill MTP KV rings must match ENV=0 at 0 ULP");
        }
    }

    std::cout << "PASS: cohort_mtp_spans_and_batch_mechanical_gates\n";
}

struct ScopedUnionEnv {
    const char* name;
    std::optional<std::string> previous;

    ScopedUnionEnv(const char* key, const char* value) : name(key) {
        if (const char* current = std::getenv(name)) previous = current;
        ::setenv(name, value, 1);
    }

    ~ScopedUnionEnv() {
        if (previous) ::setenv(name, previous->c_str(), 1);
        else ::unsetenv(name);
    }
};

void check_union_prewarm(const Inkling2MoeWeights& moe, const char* kernel) {
    Inkling2Config cfg = Inkling2Config::mini_synthetic();
    cfg.hidden_size = 2304;
    cfg.n_routed_experts = 128;
    cfg.num_experts_per_tok = 8;
    Inkling2Model model(cfg);
    for (auto& layer : model.layers) layer.moe = moe;

    pipeline_counter::install();
    pipeline_counter::take();
    const auto before = inkling2_moe_wsum_decode_calls.load(std::memory_order_relaxed);
    ScopedUnionEnv prewarm_on("VESPERFORGE_SKIP_DECODE_PREWARM", "0");
    ScopedUnionEnv wsum_on("VESPERFORGE_INKLING2_MOE_WSUM_DECODE", "1");
    prewarm_decode(model);
    mx::synchronize();
    const auto built = pipeline_counter::take();
    const auto projections = std::count_if(built.begin(), built.end(), [&](const std::string& name) {
        return name.find(kernel) != std::string::npos;
    });
    check(projections == 2, "prewarm must build W13 and W2 once each despite repeated expert banks");
    check(inkling2_moe_wsum_decode_calls.load(std::memory_order_relaxed) == before,
          "prewarm must restore the MoE reduction counter");
}

void check_union_sorted_dispatch(const Inkling2MoeWeights& moe, const Inkling2Config& cfg,
                                 const char* env, std::initializer_list<int> widths, std::mt19937& rng) {
    ScopedUnionEnv sort_on("VESPERFORGE_INKLING2_FAST_ROUTE_SORT", "1");
    ScopedUnionEnv wsum_on("VESPERFORGE_INKLING2_MOE_WSUM_DECODE", "1");
    const int d = cfg.hidden_size;
    for (int rows : widths) {
        const auto backing = rand_bf16({rows * d + 2}, rng);
        const auto x = mx::reshape(mx::slice(backing, {2}, {rows * d + 2}), {rows, d});
        mx::eval(x);
        check(x.offset() == 4, "union dispatch fixture must have a true 4B offset");
        for (bool exact : {false, true}) {
            const auto reductions = inkling2_moe_wsum_decode_calls.load(std::memory_order_relaxed);
            const auto sorts = inkling2_fast_route_sort_calls.load(std::memory_order_relaxed);
            const auto sorted_reductions = reduce_expert_routes_vec_calls;
            const auto fused = inkling2_moe_forward(x, moe, cfg, exact);
            check(inkling2_fast_route_sort_calls.load(std::memory_order_relaxed) == sorts &&
                  reduce_expert_routes_vec_calls == sorted_reductions &&
                  inkling2_moe_wsum_decode_calls.load(std::memory_order_relaxed) == reductions + 1,
                  "qualified union width must bypass sorting and reduce in route order");

            ScopedUnionEnv union_off(env, "0");
            const auto stock = inkling2_moe_forward(x, moe, cfg, exact);
            check(reduce_expert_routes_vec_calls == sorted_reductions + (!exact || rows > 16) &&
                  inkling2_fast_route_sort_calls.load(std::memory_order_relaxed) == sorts + (rows > 16),
                  "disabled union must restore the previous dispatch");
            check(bits_equal(fused, stock), "union must match previous dispatch at 0 ULP at width " + std::to_string(rows));

            if (exact) {
                // Reuse the batch router result so the reference only changes the expert computation.
                const int top_k = cfg.num_experts_per_tok;
                const auto route = inkling2_route_metal(
                    x, moe.gate_weight, moe.gate_bias, top_k, cfg.route_scale, true);
                const bool uses_alpha = moe.w13.format == ExpertQuantFormat::nvfp4;
                const auto w2_alpha = uses_alpha ? std::optional<Array>(moe.w2.alpha) : std::nullopt;
                std::vector<Array> lanes;
                for (int row = 0; row < rows; ++row) {
                    const auto ids = mx::slice(route.expert_ids, {row, 0}, {row + 1, top_k});
                    const auto weights = mx::slice(route.weights, {row, 0}, {row + 1, top_k});
                    const auto lane = mx::reshape(mx::slice(x, {row, 0}, {row + 1, d}), {1, 1, 1, d});
                    const auto gate_up = mx::squeeze(inkling2_gather_qmm_bank(
                        lane, moe.w13, std::nullopt, ids, false), 2);
                    const auto act = inkling2_interleaved_swiglu_metal(
                        gate_up, ids, moe.w13.alpha, uses_alpha, cfg.mlp_gate_softcap, cfg.mlp_up_softcap);
                    const auto y2 = mx::squeeze(inkling2_gather_qmm_bank(
                        mx::expand_dims(act, 2), moe.w2, std::nullopt, ids, false), 2);
                    lanes.push_back(inkling2_moe_wsum_decode_metal(y2, weights, ids, w2_alpha));
                }
                check(bits_equal(fused, mx::concatenate(lanes, 0)),
                      "exact union must match single-row stock at 0 ULP at width " + std::to_string(rows));
            }
        }
    }

    for (bool exact : {false, true}) {
        const auto sorts = inkling2_fast_route_sort_calls.load(std::memory_order_relaxed);
        const auto x = mx::zeros({64, d}, mx::bfloat16);
        (void)inkling2_moe_forward(x, moe, cfg, exact);
        check(inkling2_fast_route_sort_calls.load(std::memory_order_relaxed) == sorts + 1,
              "64-row production expert banks must still sort");
    }

    constexpr int rows = 63;
    const auto x = rand_bf16({rows, d}, rng);
    const float inf = std::numeric_limits<float>::infinity();
    for (bool exact : {false, true}) {
        const auto clean = inkling2_moe_forward(x, moe, cfg, exact);
        for (float value : {std::numeric_limits<float>::quiet_NaN(), inf, -inf}) {
            const auto poisoned = mx::slice_update(x, mx::full({1, 1}, value, mx::bfloat16),
                                                   {0, d - 1}, {1, d});
            const auto fused = inkling2_moe_forward(poisoned, moe, cfg, exact);
            check(bits_equal(mx::slice(fused, {1, 0}, {rows, d}),
                             mx::slice(clean, {1, 0}, {rows, d})),
                  "union must isolate nonfinite values to the poisoned row");
        }
    }
}

void test_nvfp4_decode_union_mechanical_gates() {
    if (mx::default_device() != mx::Device::gpu) return;
    constexpr const char* env = "VESPERFORGE_INKLING2_NVFP4_DECODE_UNION";
    const char* previous_env = std::getenv(env);
    const std::optional<std::string> saved = previous_env
        ? std::optional<std::string>(previous_env) : std::nullopt;
    ::unsetenv(env);
    const auto gpu = mx::default_device();
    std::mt19937 rng(184);
    Inkling2MoeWeights moe;
    auto tile_bank = [&](int in) {
        auto b = make_nvfp4_bank(2, 2304, in, rng, false);
        b.weight_u32 = mx::contiguous(mx::tile(b.weight_u32, {64, 1, 1}));
        b.scales_u8 = mx::contiguous(mx::tile(b.scales_u8, {64, 1, 1}));
        b.alpha = mx::contiguous(mx::tile(b.alpha, {64}));
        b.num_experts = 128;
        mx::eval({b.weight_u32, b.scales_u8, b.alpha});
        return b;
    };
    moe.w13 = tile_bank(2304);
    moe.w2 = tile_bank(1152);
    moe.gate_weight = rand_bf16({128, 2304}, rng, 0.1f);
    moe.gate_bias = rand_f32({128}, rng, 0.1f);
    Inkling2Config cfg{};
    cfg.n_routed_experts = 128;
    cfg.hidden_size = 2304;
    cfg.num_experts_per_tok = 8;
    cfg.route_scale = 8.0f;
    cfg.mlp_gate_softcap = 7.0f;
    cfg.mlp_up_softcap = 9.0f;

    const auto bytes = moe.nbytes();
    for (int rows = 0; rows <= 65; ++rows) {
        const bool unsorted = rows == 1 || rows == 2 || rows == 5 || rows == 8 ||
            (rows >= 10 && rows <= 16);
        const bool sorted = rows == 10 || (rows >= 18 && rows <= 63);
        check(inkling2_nvfp4_decode_union_eligible(moe, rows, 8) == unsorted,
              "NVFP4 unsorted union gate at width " + std::to_string(rows));
        check(inkling2_nvfp4_decode_union_eligible(moe, rows, 8, true) == sorted,
              "NVFP4 sorted union gate at width " + std::to_string(rows));
    }
    mx::set_default_device(mx::Device::cpu);
    check(!inkling2_nvfp4_decode_union_eligible(moe, 1, 8), "NVFP4 union must use stock on CPU");
    mx::set_default_device(gpu);

    check_union_prewarm(moe, "vf_inkling2_nvfp4_union");
    check_union_sorted_dispatch(moe, cfg, env, {10, 18, 20, 24, 28, 32, 39, 40, 48, 56, 63}, rng);
    for (const int rows : {1, 2, 5, 8, 10, 11, 12, 13, 14, 15, 16}) {
        auto backing = rand_bf16({rows * 2304 + 2}, rng);
        auto sliced = mx::slice(backing, {2}, {rows * 2304 + 2});
        mx::eval(sliced);
        check(sliced.offset() == 4, "NVFP4 fixture must have a true 4B offset");
        auto x = mx::reshape(sliced, {rows, 2304});
        check(inkling2_nvfp4_decode_union_eligible(moe, rows, 8), "qualified NVFP4 width did not dispatch");
        for (const bool exact_lanes : {true, false}) {
            auto fused = inkling2_moe_forward(x, moe, cfg, exact_lanes);
            ::setenv(env, "0", 1);
            check(!inkling2_nvfp4_decode_union_eligible(moe, rows, 8), "NVFP4 union ENV=0 must use stock");
            auto stock = inkling2_moe_forward(x, moe, cfg, exact_lanes);
            ::unsetenv(env);
            check(bits_equal(fused, stock), "NVFP4 union changed BF16 bits at width " + std::to_string(rows) +
                  (exact_lanes ? " in exact mode" : " in non-exact mode"));
        }

        auto route = inkling2_route_metal(x, moe.gate_weight, moe.gate_bias, 8, cfg.route_scale, true);
        auto table = dsv41::moe_fused::expert_union_compact(mx::reshape(route.expert_ids, {-1}), 128);
        check(table.hits.size() >= 8 && table.meta.size() >= 8, "NVFP4 device buffers must hold at least eight values");
        pipeline_counter::take();
        mx::eval(inkling2_moe_forward(x, moe, cfg, true));
        mx::synchronize();
        check(pipeline_counter::take().empty(), "repeated NVFP4 decode rebuilt Metal pipelines");
    }

    std::vector<float> boundary(2304, 0.25f);
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const uint32_t ids[] = {0, 1, 2, 3, 4, 5, 6, 7};
    const Array expert_ids(ids, {1, 8}, mx::uint32);
    const auto table = dsv41::moe_fused::expert_union_compact(mx::reshape(expert_ids, {-1}), 128);
    for (const float value : {nan, inf, -inf}) {
        boundary.back() = value;
        const auto x = mx::astype(Array(boundary.data(), {1, 2304}, mx::float32), mx::bfloat16);
        const auto gu = mx::squeeze(inkling2_gather_qmm_bank(mx::reshape(x, {1, 1, 1, 2304}),
                                         moe.w13, std::nullopt, expert_ids, false), 2);
        const auto stock = inkling2_interleaved_swiglu_metal(gu, expert_ids, moe.w13.alpha, true, 7, 9);
        const auto fused = inkling2_nvfp4_union_projection(x, moe.w13, table, 1, true, 7, 9);
        check(bits_equal(mx::isnan(fused), mx::isnan(stock)), "NVFP4 union changed the NaN mask");
        check(bits_equal(mx::where(mx::isnan(fused), mx::zeros_like(fused), fused),
                         mx::where(mx::isnan(stock), mx::zeros_like(stock), stock)),
              "NVFP4 union changed a non-NaN boundary value");
    }
    check(moe.nbytes() == bytes, "NVFP4 union increased resident weight bytes");
    if (saved) ::setenv(env, saved->c_str(), 1);
    else ::unsetenv(env);
    std::cout << "PASS: nvfp4_decode_union_mechanical_gates\n";
}

void test_mxfp8_decode_union_mechanical_gates() {
    if (mx::default_device() != mx::Device::gpu) return;
    constexpr const char* env = "VESPERFORGE_INKLING2_MXFP8_DECODE_UNION";
    const char* previous = std::getenv(env);
    const std::optional<std::string> saved = previous ? std::optional<std::string>(previous) : std::nullopt;
    ::unsetenv(env);
    const auto gpu = mx::default_device();
    pipeline_counter::install();

    std::mt19937 rng(189);
    auto tile_bank = [&](int in) {
        auto bank = make_mxfp8_bank(2, 2304, in, rng);
        bank.weight_u32 = mx::contiguous(mx::tile(bank.weight_u32, {64, 1, 1}));
        bank.scales_u8 = mx::contiguous(mx::tile(bank.scales_u8, {64, 1, 1}));
        bank.num_experts = 128;
        mx::eval({bank.weight_u32, bank.scales_u8});
        return bank;
    };
    Inkling2MoeWeights moe;
    moe.w13 = tile_bank(2304);
    moe.w2 = tile_bank(1152);
    moe.gate_weight = rand_bf16({128, 2304}, rng, 0.1f);
    moe.gate_bias = rand_f32({128}, rng, 0.1f);
    const auto bytes = moe.nbytes();

    Inkling2Config cfg{};
    cfg.n_routed_experts = 128;
    cfg.hidden_size = 2304;
    cfg.num_experts_per_tok = 8;
    cfg.route_scale = 8.0f;
    cfg.mlp_gate_softcap = 7.0f;
    cfg.mlp_up_softcap = 9.0f;

    for (int rows = 0; rows <= 65; ++rows) {
        const bool unsorted = rows == 2 || rows == 4 || rows == 6 || (rows >= 8 && rows <= 16);
        const bool sorted = rows == 10 || (rows >= 17 && rows <= 63);
        check(inkling2_mxfp8_decode_union_eligible(moe, rows, 8) == unsorted,
              "MXFP8 unsorted union gate at width " + std::to_string(rows));
        check(inkling2_mxfp8_decode_union_eligible(moe, rows, 8, true) == sorted,
              "MXFP8 sorted union gate at width " + std::to_string(rows));
    }
    mx::set_default_device(mx::Device::cpu);
    check(!inkling2_mxfp8_decode_union_eligible(moe, 2, 8), "MXFP8 union must use stock on CPU");
    mx::set_default_device(gpu);

    check_union_prewarm(moe, "vf_inkling2_mxfp8_union");
    check_union_sorted_dispatch(moe, cfg, env, {10, 17, 24, 28, 32, 39, 40, 48, 56, 63}, rng);

    auto project = [&](const Array& x, const Array& ids) {
        const int rows = x.shape(0);
        auto table = dsv41::moe_fused::expert_union_compact(mx::reshape(ids, {-1}), 128);
        auto fused_act = inkling2_mxfp8_union_projection(x, moe.w13, table, rows, true, 7, 9);
        auto fused_y2 = inkling2_mxfp8_union_projection(fused_act, moe.w2, table, rows, false);
        for (const auto& out : {fused_act, fused_y2}) {
            check(out.inputs().size() == 6, "MXFP8 projection must bind six inputs");
            for (const auto& input : out.inputs()) {
                check(input.size() >= 8, "MXFP8 projection input must bind a device buffer");
            }
        }

        auto gate_up = mx::squeeze(inkling2_gather_qmm_bank(mx::reshape(x, {rows, 1, 1, 2304}),
            moe.w13, std::nullopt, ids, false), 2);
        auto stock_act = inkling2_interleaved_swiglu_metal(gate_up, ids, moe.w13.alpha, false, 7, 9);
        auto stock_y2 = mx::squeeze(inkling2_gather_qmm_bank(mx::expand_dims(stock_act, 2),
            moe.w2, std::nullopt, ids, false), 2);
        return std::array<Array, 4>{fused_act, stock_act, fused_y2, stock_y2};
    };

    for (const int rows : {2, 4, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16}) {
        auto backing = rand_bf16({rows * 2304 + 2}, rng);
        auto x = mx::reshape(mx::slice(backing, {2}, {rows * 2304 + 2}), {rows, 2304});
        mx::eval(x);
        check(x.offset() == 4, "MXFP8 projection fixture must have a true 4B offset");
        check(inkling2_mxfp8_decode_union_eligible(moe, rows, 8), "qualified MXFP8 width must dispatch");
        auto route = inkling2_route_metal(x, moe.gate_weight, moe.gate_bias, 8, cfg.route_scale, true);
        const auto [fused_act, stock_act, fused_y2, stock_y2] = project(x, route.expert_ids);
        check(bits_equal(fused_act, stock_act), "MXFP8 union changed the W13 activation bits");
        check(bits_equal(fused_y2, stock_y2), "MXFP8 union changed the W2 projection bits");

        for (const bool exact_lanes : {true, false}) {
            auto fused = inkling2_moe_forward(x, moe, cfg, exact_lanes);
            ::setenv(env, "0", 1);
            check(!inkling2_mxfp8_decode_union_eligible(moe, rows, 8), "MXFP8 union ENV=0 must use stock");
            auto stock = inkling2_moe_forward(x, moe, cfg, exact_lanes);
            ::unsetenv(env);
            check(bits_equal(fused, stock), "MXFP8 union changed final bits at width " + std::to_string(rows) +
                  (exact_lanes ? " in exact mode" : " in non-exact mode"));
        }
        pipeline_counter::take();
        mx::eval(inkling2_moe_forward(x, moe, cfg, true));
        mx::synchronize();
        check(pipeline_counter::take().empty(), "repeated MXFP8 decode rebuilt Metal pipelines");
    }

    // Both rows hit the same experts, so each projection processes them in one pair.
    const uint32_t ids[] = {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7};
    const Array expert_ids(ids, {2, 8}, mx::uint32);
    std::vector<float> data(2 * 2304, 0.25f);
    const auto clean = project(mx::astype(Array(data.data(), {2, 2304}, mx::float32), mx::bfloat16),
                               expert_ids);
    const float inf = std::numeric_limits<float>::infinity();
    for (const float value : {std::numeric_limits<float>::quiet_NaN(), inf, -inf}) {
        for (const int poison_row : {0, 1}) {
            const auto index = (poison_row + 1) * 2304 - 1;
            data[index] = value;
            const auto x = mx::astype(Array(data.data(), {2, 2304}, mx::float32), mx::bfloat16);
            data[index] = 0.25f;
            const auto results = project(x, expert_ids);
            for (const int i : {0, 2}) {
                const auto& fused = results[i];
                const auto& stock = results[i + 1];
                check(bits_equal(mx::isnan(fused), mx::isnan(stock)), "MXFP8 changed the NaN mask");
                check(bits_equal(mx::where(mx::isnan(fused), mx::zeros_like(fused), fused),
                                 mx::where(mx::isnan(stock), mx::zeros_like(stock), stock)),
                      "MXFP8 changed an unmasked boundary value");
                const int row = 1 - poison_row;
                const int width = fused.shape(2);
                check(bits_equal(mx::slice(fused, {row, 0, 0}, {row + 1, 8, width}),
                                 mx::slice(clean[i], {row, 0, 0}, {row + 1, 8, width})),
                      "MXFP8 union propagated a nonfinite value to a neighboring row");
            }
        }
    }
    check(moe.nbytes() == bytes, "MXFP8 union increased resident weight bytes");
    if (saved) ::setenv(env, saved->c_str(), 1);
    else ::unsetenv(env);
    std::cout << "PASS: mxfp8_decode_union_mechanical_gates\n";
}

struct RestoreEnv {
    const char* name;
    std::optional<std::string> previous;
    explicit RestoreEnv(const char* key) : name(key) {
        if (const char* value = std::getenv(key)) previous = value;
    }
    ~RestoreEnv() {
        if (previous) ::setenv(name, previous->c_str(), 1);
        else ::unsetenv(name);
    }
};

void test_packed_unembed_projection_and_snapshot_identity() {
    constexpr int vocab = 70, padded = 96, hidden = 256;
    std::mt19937 rng(536);
    std::uniform_real_distribution<float> dist(0.0625f, 0.25f);
    std::vector<mx::bfloat16_t> weights(padded * hidden);
    for (size_t i = 0; i < weights.size(); ++i) weights[i] = (i % 2 ? -1.0f : 1.0f) * dist(rng);
    weights[0] = 0.0f;  // Exercise the packed exception table.
    const int32_t shape[] = {padded, hidden};
    const TensorView view{weights.data(), weights.size() * sizeof(weights[0]), shape, 2, 0};

    auto load_head = [&] {
        Inkling2Model model;
        model.config.vocab_size = padded;
        model.config.unpadded_vocab_size = vocab;
        model.config.hidden_size = hidden;
        model.config.num_hidden_layers = 0;
        check(load_tensor(model, "model.llm.unembed.weight", view), "load packed unembed fixture");
        model.prepare_derived_weights();
        return model;
    };
    RestoreEnv packed_env("VESPERFORGE_PACKED_HEAD"), shared_env("VESPERFORGE_DSV41_PACKED_HEAD"),
        prewarm_env("VESPERFORGE_SKIP_DECODE_PREWARM");
    ::setenv(prewarm_env.name, "1", 1);
    ::setenv(packed_env.name, "0", 1);
    auto stock = load_head();
    check(!stock.packed_unembed, "ENV=0 keeps the BF16 head");
    ::unsetenv(packed_env.name);
    ::unsetenv(shared_env.name);
    auto packed = load_head();
    check(packed.packed_unembed && packed.unembed.ndim() == 0, "packed load releases dense head");
    check(packed.weight_bytes() < stock.weight_bytes(), "packed head saves resident weight bytes");
    check(compute_identity(packed) == compute_identity(stock), "packed load preserves snapshot identity");

    for (int rows : {1, 2, 4, 5, 8, 12, 16, 24, 28, 32, 33}) {
        const auto x = rand_bf16({rows, hidden}, rng);
        check(bits_equal(project_unembed(x, packed, true), project_unembed(x, stock, true)),
              "packed Exact logits differ at width " + std::to_string(rows));
    }
    const auto x = rand_bf16({16, hidden}, rng);
    auto shift = [](const Array& input) {
        auto flat = mx::concatenate({mx::zeros({2}, mx::bfloat16), mx::flatten(input)}, 0);
        return mx::reshape(mx::slice(flat, {2}, {static_cast<int>(flat.size())}), input.shape());
    };
    for (bool exact : {true, false}) {
        auto clean = project_unembed(x, packed, exact);
        check(bits_equal(clean, project_unembed(shift(x), packed, exact)), "packed +4-byte view differs");
        for (float value : {std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::infinity(),
                            -std::numeric_limits<float>::infinity()}) {
            auto bad = mx::concatenate({mx::full({1, hidden}, value, mx::bfloat16),
                                        mx::slice(x, {1, 0}, {16, hidden})}, 0);
            auto output = project_unembed(shift(bad), packed, exact);
            check(!mx::any(mx::isfinite(mx::slice(output, {0, 0}, {1, vocab}))).item<bool>(),
                  "packed nonfinite row produced finite logits");
            check(bits_equal(mx::slice(clean, {1, 0}, {16, vocab}),
                             mx::slice(output, {1, 0}, {16, vocab})),
                  "packed unembed changed a neighboring finite row");
        }
    }
    const auto gpu = mx::default_device();
    mx::synchronize();
    mx::set_default_device(mx::Device::cpu);
    auto cpu = load_head();
    check(!cpu.packed_unembed, "CPU load keeps the BF16 head");
    check(bits_equal(project_unembed(x, packed, true), project_unembed(x, cpu, true)),
          "packed CPU fallback differs from stock CPU");
    mx::set_default_device(gpu);
    std::cout << "PASS: packed_unembed_projection_and_snapshot_identity\n";
}

using HeadFixtureFile = std::unique_ptr<FILE, decltype(&std::fclose)>;

HeadFixtureFile unembed_file(size_t offset) {
    HeadFixtureFile file(std::tmpfile(), &std::fclose);
    check(bool(file), "create unembed fixture");
    check(fseeko(file.get(), static_cast<off_t>(offset), SEEK_SET) == 0, "seek unembed fixture");
    return file;
}

void write_unembed(FILE* file, const uint16_t* bits, size_t count) {
    check(std::fwrite(bits, sizeof(uint16_t), count, file) == count && std::fflush(file) == 0,
          "write unembed fixture");
}

Inkling2Model unembed_model(int vocab, int hidden) {
    Inkling2Model model;
    model.config.unpadded_vocab_size = vocab;
    model.config.vocab_size = vocab + (32 - vocab % 32) % 32;
    model.config.hidden_size = hidden;
    model.config.num_hidden_layers = 0;
    return model;
}

void test_fold_mtp_readout_from_fd_zero_ulp() {
    struct Case { int vocab; int hidden; size_t offset; };
    std::mt19937 rng(780);
    for (const auto& [vocab, hidden, offset] : {
             Case{58, 128, 0}, Case{8192, 256, PinnedFdReader::kPage}, Case{8192 + 26, 128, 117}}) {
        auto dense = rand_bf16({vocab, hidden}, rng);
        auto w = rand_bf16({hidden, 16}, rng);
        auto b = rand_bf16({hidden}, rng);
        mx::eval(dense);
        auto file = unembed_file(offset);
        write_unembed(file.get(), dense.data<uint16_t>(), dense.size());
        auto [ref_w, ref_b] = fold_mtp_readout(dense, w, b);
        auto [got_w, got_b] = fold_mtp_readout_from_fd(fileno(file.get()), offset, vocab, hidden, w, b);
        check(bits_equal(ref_w, got_w) && bits_equal(ref_b, got_b),
              "streamed MTP fold must match dense fold at 0 ULP (vocab=" + std::to_string(vocab) + ")");
    }
    std::cout << "PASS: fold_mtp_readout_from_fd_zero_ulp\n";
}

void test_load_unembed_from_fd_tail_and_mtp_0ulp() {
    RestoreEnv packed_env("VESPERFORGE_PACKED_HEAD"), shared_env("VESPERFORGE_DSV41_PACKED_HEAD"),
        prewarm_env("VESPERFORGE_SKIP_DECODE_PREWARM");
    ::unsetenv(packed_env.name);
    ::unsetenv(shared_env.name);
    ::setenv(prewarm_env.name, "1", 1);
    constexpr int vocab = 8192 + 26, hidden = 128;
    constexpr size_t offset = 121;
    std::mt19937 rng(781);
    std::vector<uint16_t> bits(size_t(vocab + 6) * hidden);
    for (auto& value : bits) value = uint16_t(0x3c00 | (rng() & 0x83ff));
    bits[42] = 0;
    // Padding in the checkpoint must be ignored even when it would prevent packing.
    std::fill_n(bits.begin() + size_t(vocab) * hidden, size_t(6) * hidden, uint16_t(0x7fc0));
    auto file = unembed_file(offset);
    write_unembed(file.get(), bits.data(), bits.size());
    for (bool mtp : {false, true}) {
        auto legacy = unembed_model(vocab, hidden);
        auto streamed = unembed_model(vocab, hidden);
        if (mtp) {
            legacy.mtp.emplace();
            legacy.mtp->markov_hidden_out_weight = rand_bf16({hidden, 16}, rng);
            legacy.mtp->markov_hidden_out_bias = rand_bf16({hidden}, rng);
            legacy.mtp->fuse_weight = rand_bf16({4, 4}, rng);
            streamed.mtp = legacy.mtp;
        }
        auto dense = mx::view(Array(bits.data(), {vocab, hidden}, mx::uint16), mx::bfloat16);
        legacy.unembed = dense;
        legacy.pack_unembed_on_finish = true;
        legacy.prepare_derived_weights();
        load_unembed_from_fd(streamed, fileno(file.get()), offset);
        streamed.prepare_derived_weights();
        check(legacy.packed_unembed && streamed.packed_unembed && streamed.unembed.ndim() == 0,
              "aligned prefix must pack without retaining dense weights");
        check(streamed.packed_unembed->tail->shape() == mx::Shape{26, hidden}, "26 tail rows");
        const auto& a = *legacy.packed_unembed;
        const auto& b = *streamed.packed_unembed;
        check(bits_equal(a.weights.blocks, b.weights.blocks) &&
                  bits_equal(a.weights.rare_at, b.weights.rare_at) &&
                  bits_equal(a.weights.rare_col, b.weights.rare_col) &&
                  bits_equal(a.weights.rare_bits, b.weights.rare_bits) &&
                  bits_equal(a.weights.params, b.weights.params) &&
                  bits_equal(*a.tail, *b.tail) && a.snapshot_sample == b.snapshot_sample,
              "streamed packed arrays and snapshot prefix must be bit-identical");
        check(legacy.weight_bytes() == streamed.weight_bytes(), "packed resident bytes must agree");
        check(compute_identity(legacy) == compute_identity(streamed), "packed identities must agree");
        if (mtp) {
            check(bits_equal(legacy.mtp->fold_w, streamed.mtp->fold_w) &&
                      bits_equal(legacy.mtp->fold_b, streamed.mtp->fold_b), "MTP fold arrays must agree");
            check(std::memcmp(legacy.mtp->fuse_alpha.data(), streamed.mtp->fuse_alpha.data(),
                              sizeof(legacy.mtp->fuse_alpha)) == 0 && streamed.mtp->fuse_alpha[0] > 0,
                  "packed MTP fuse alpha must be populated and bit-identical");
        }
        auto stock = unembed_model(vocab, hidden);
        stock.unembed = dense;
        for (int rows : {1, 4, 8, 16, 28, 32}) {
            auto x = rand_bf16({rows, hidden}, rng);
            check(bits_equal(project_unembed(x, stock, true), project_unembed(x, streamed, true)),
                  "streamed packed logits must match dense at width " + std::to_string(rows));
        }
    }
    auto cfg = Inkling2Config::mini_synthetic();
    cfg.vocab_size = 128;
    cfg.unpadded_vocab_size = 122;
    auto target = build_synthetic_model(cfg, 782);
    auto candidate = target;
    target.unembed = mx::view(Array(bits.data(), {cfg.unpadded_vocab_size, hidden}, mx::uint16), mx::bfloat16);
    target.mtp->fold_w = Array(0.0f);
    target.prepare_derived_weights();
    candidate.unembed = Array(0.0f);
    load_unembed_from_fd(candidate, fileno(file.get()), offset);
    candidate.prepare_derived_weights();
    check(candidate.packed_unembed.has_value(), "MTP proposal fixture must use the packed head");
    constexpr int32_t prompt[] = {2, 19, 31, 67, 107, 53};
    Inkling2Session a(cfg), b(cfg);
    check(bits_equal(forward_prefill(target, a, prompt), forward_prefill(candidate, b, prompt)),
          "streamed MTP prefill logits must agree");
    const auto draft_a = forward_mtp_propose(target, a, 41);
    const auto draft_b = forward_mtp_propose(candidate, b, 41);
    check(bits_equal(draft_a.base_logits, draft_b.base_logits) && draft_a.draft_tokens == draft_b.draft_tokens,
          "streamed MTP draft logits and Markov tokens must agree");
    std::cout << "PASS: load_unembed_from_fd_tail_and_mtp_0ulp\n";
}

void test_load_unembed_from_fd_env_and_refusal_fallback() {
    RestoreEnv packed_env("VESPERFORGE_PACKED_HEAD"), shared_env("VESPERFORGE_DSV41_PACKED_HEAD");
    constexpr int vocab = 58, hidden = 128;
    constexpr size_t offset = 19;
    const auto gpu = mx::default_device();
    struct Case { const char* env; bool cpu; uint16_t bits; size_t count; };
    for (const auto& [env, cpu, bits, count] : {
             Case{packed_env.name, false, 0x3e81, 1}, Case{shared_env.name, false, 0x3e81, 1},
             Case{nullptr, true, 0x3e81, 1}, Case{nullptr, false, 0, size_t(vocab) * hidden},
             Case{nullptr, false, 0x7fc0, 1}, Case{nullptr, false, 0x7f80, 1},
             Case{nullptr, false, 0, 5}}) {
        ::unsetenv(packed_env.name);
        ::unsetenv(shared_env.name);
        if (env) ::setenv(env, "0", 1);
        if (cpu) mx::set_default_device(mx::Device::cpu);
        std::vector<uint16_t> raw(size_t(vocab) * hidden, 0x3e80);
        std::fill_n(raw.begin(), count, bits);
        auto file = unembed_file(offset);
        write_unembed(file.get(), raw.data(), raw.size());
        auto model = unembed_model(vocab, hidden);
        load_unembed_from_fd(model, fileno(file.get()), offset);
        check(!model.packed_unembed && model.unembed.shape() == mx::Shape{vocab, hidden} &&
                  model.unembed.dtype() == mx::bfloat16 &&
                  std::memcmp(model.unembed.data<uint16_t>(), raw.data(), model.unembed.nbytes()) == 0,
              "dense fallback must preserve the raw BF16 bits");
        bool rejected = false;
        try {
            load_unembed_from_fd(model, fileno(file.get()), offset);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected, "duplicate stream load must be rejected");
        if (cpu) mx::set_default_device(gpu);
    }
    std::cout << "PASS: load_unembed_from_fd_env_and_refusal_fallback\n";
}

void test_load_unembed_from_fd_peak_memory_guard() {
    RestoreEnv packed_env("VESPERFORGE_PACKED_HEAD"), shared_env("VESPERFORGE_DSV41_PACKED_HEAD");
    ::unsetenv(shared_env.name);
    constexpr int vocab = 65562, hidden = 1024;
    constexpr size_t offset = 137;
    for (const std::string mode : {"packed", "rare refusal", "disabled"}) {
        if (mode == "disabled") ::setenv(packed_env.name, "0", 1);
        else ::unsetenv(packed_env.name);
        auto file = unembed_file(offset);
        std::vector<uint16_t> tile(size_t(packed_head::kPackTileRows) * hidden, 0x3e80);
        for (int start = 0; start < vocab; start += packed_head::kPackTileRows) {
            if (mode == "rare refusal" && start == 57344) {
                std::fill_n(tile.begin(), size_t(65536) * hidden / 1000 + 1, 0);
            }
            const int rows = std::min(packed_head::kPackTileRows, vocab - start);
            write_unembed(file.get(), tile.data(), size_t(rows) * hidden);
        }
        auto model = unembed_model(vocab, hidden);
        mx::synchronize();
        mx::clear_cache();
        const size_t active = mx::get_active_memory();
        mx::reset_peak_memory();
        load_unembed_from_fd(model, fileno(file.get()), offset);
        const size_t delta = mx::get_peak_memory() - active;
        const size_t resident = model.packed_unembed ? model.packed_unembed->nbytes() : model.unembed.nbytes();
        check(model.packed_unembed.has_value() == (mode == "packed"), "load peak fixture route: " + mode);
        check(delta < resident + (24u << 20), "streamed unembed exceeds Metal peak budget: " + mode);
        std::cout << "PASS: load_unembed_from_fd_peak_memory_guard [65562, 1024] "
                  << mode << " resident=" << resident << " peak_delta=" << delta << " bytes\n";
    }
}

void test_paged_kv_single_pass_page_init() {
    struct ScopedPageInitEnv {
        bool had = false;
        std::string prev;
        ScopedPageInitEnv() {
            if (const char* v = std::getenv("VESPERFORGE_INKLING2_FUSED_PAGE_INIT")) {
                had = true;
                prev = v;
            }
        }
        void set(const char* v) const {
            if (v) {
                ::setenv("VESPERFORGE_INKLING2_FUSED_PAGE_INIT", v, 1);
            } else {
                ::unsetenv("VESPERFORGE_INKLING2_FUSED_PAGE_INIT");
            }
        }
        ~ScopedPageInitEnv() {
            if (had) {
                ::setenv("VESPERFORGE_INKLING2_FUSED_PAGE_INIT", prev.c_str(), 1);
            } else {
                ::unsetenv("VESPERFORGE_INKLING2_FUSED_PAGE_INIT");
            }
        }
    } env_init;

    auto exact_memcmp = [](const Array& a, const Array& b) {
        Array ac = mx::contiguous(a);
        Array bc = mx::contiguous(b);
        mx::eval({ac, bc});
        if (ac.shape() != bc.shape() || ac.dtype() != bc.dtype() || ac.nbytes() != bc.nbytes()) {
            return false;
        }
        return std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
    };

    std::mt19937 rng(600358);
    constexpr int kH = 8;
    constexpr int kD = 128;
    constexpr int kPageRows = 4096;

    // 1. 0-ULP parity across take in {1, 37, 1024, 4096}, exact 0x0000 zero tail,
    //    and recycled qNaN-poisoned Metal buffer reuse.
    for (int take : {1, 37, 1024, 4096}) {
        Array k = rand_bf16({take, kH, kD}, rng, 1.5f);
        Array v = rand_bf16({take, kH, kD}, rng, 1.5f);
        mx::eval({k, v});

        env_init.set("0");
        PagedKvPool pool0(kH, kD, kPageRows, 1048576);
        pool0.append(k, v);
        Array k0 = pool0.raw_page(0).k;
        Array v0 = pool0.raw_page(0).v;
        mx::eval({k0, v0});

        std::vector<const void*> poisoned;
        if (take < kPageRows) {
            mx::synchronize();
            mx::clear_cache();
            std::vector<Array> trash;
            for (int i = 0; i < 4; ++i) {
                trash.push_back(mx::full({kPageRows, kH, kD},
                                         std::numeric_limits<float>::quiet_NaN(), mx::bfloat16));
            }
            mx::eval(trash);
            mx::synchronize();
            for (const auto& t : trash) {
                poisoned.push_back(t.data<void>());
            }
        }

        env_init.set("1");
        PagedKvPool pool1(kH, kD, kPageRows, 1048576);
        pool1.append(k, v);
        Array k1 = pool1.raw_page(0).k;
        Array v1 = pool1.raw_page(0).v;
        mx::eval({k1, v1});
        mx::synchronize();

        if (take < kPageRows) {
            const bool reused_k =
                std::find(poisoned.begin(), poisoned.end(), k1.data<void>()) != poisoned.end();
            const bool reused_v =
                std::find(poisoned.begin(), poisoned.end(), v1.data<void>()) != poisoned.end();
            check(reused_k && reused_v,
                  "single-pass page init did not reuse poisoned Metal buffers");
            Array k_tail = mx::slice(k1, {take, 0, 0}, {kPageRows, kH, kD});
            Array v_tail = mx::slice(v1, {take, 0, 0}, {kPageRows, kH, kD});
            Array zero_tail = mx::zeros({kPageRows - take, kH, kD}, mx::bfloat16);
            check(exact_memcmp(k_tail, zero_tail) && exact_memcmp(v_tail, zero_tail),
                  "single-pass page init tail must be exact 0x0000");
        }
        check(exact_memcmp(k0, k1) && exact_memcmp(v0, v1),
              "single-pass page init 0-ULP mismatch at take=" + std::to_string(take));
    }

    // 2. Special float bits: qNaN payloads, +Inf, -Inf, -0.0, +0.0, subnormals.
    {
        const uint16_t special_bits[8] = {
            0x7fc0, 0x7fc1, 0x7f80, 0xff80, 0x8000, 0x0000, 0x0001, 0xbf80,
        };
        std::vector<uint16_t> k_bits(static_cast<size_t>(4 * kH * kD), 0x3f80);
        std::vector<uint16_t> v_bits(static_cast<size_t>(4 * kH * kD), 0xbf00);
        for (int i = 0; i < 8; ++i) {
            k_bits[static_cast<size_t>(i)] = special_bits[i];
            k_bits[static_cast<size_t>(kH * kD + 31 + i)] = special_bits[7 - i];
            v_bits[static_cast<size_t>(i)] = special_bits[7 - i];
            v_bits[static_cast<size_t>(2 * kH * kD + 13 + i)] = special_bits[i];
        }
        Array k = mx::view(Array(k_bits.data(), {4, kH, kD}, mx::uint16), mx::bfloat16);
        Array v = mx::view(Array(v_bits.data(), {4, kH, kD}, mx::uint16), mx::bfloat16);
        mx::eval({k, v});

        env_init.set("0");
        PagedKvPool p0(kH, kD, 16, 1024);
        p0.append(k, v);
        env_init.set("1");
        PagedKvPool p1(kH, kD, 16, 1024);
        p1.append(k, v);
        check(exact_memcmp(p0.raw_page(0).k, p1.raw_page(0).k) &&
                  exact_memcmp(p0.raw_page(0).v, p1.raw_page(0).v),
              "special float bits 0-ULP mismatch");
    }

    // 3. +2B/+4B/+6B byte-offset slices and transposed non-contiguous views (including s2 != 1).
    {
        Array k_big = rand_bf16({10, kH + 2, kD + 7}, rng, 1.0f);
        Array v_big = rand_bf16({10, kH + 2, kD + 7}, rng, 1.0f);
        mx::eval({k_big, v_big});
        for (int col_off : {1, 2, 3}) {
            Array k_sl = mx::slice(k_big, {1, 1, col_off}, {6, 1 + kH, col_off + kD});
            Array v_sl = mx::slice(v_big, {1, 1, col_off}, {6, 1 + kH, col_off + kD});
            env_init.set("0");
            PagedKvPool p0(kH, kD, 16, 1024);
            p0.append(k_sl, v_sl);
            env_init.set("1");
            PagedKvPool p1(kH, kD, 16, 1024);
            p1.append(k_sl, v_sl);
            check(exact_memcmp(p0.raw_page(0).k, p1.raw_page(0).k) &&
                      exact_memcmp(p0.raw_page(0).v, p1.raw_page(0).v),
                  "unaligned slice offset 0-ULP mismatch at col_off=" + std::to_string(col_off));
        }

        // Transpose [H, T, D] -> [T, H, D] (s2 == 1, non-contiguous rows)
        Array k_htd = rand_bf16({kH, 7, kD}, rng, 1.0f);
        Array v_htd = rand_bf16({kH, 7, kD}, rng, 1.0f);
        Array k_t1 = mx::transpose(k_htd, {1, 0, 2});
        Array v_t1 = mx::transpose(v_htd, {1, 0, 2});
        // Transpose [D, H, T] -> [T, H, D] (s2 != 1)
        Array k_dht = rand_bf16({kD, kH, 7}, rng, 1.0f);
        Array v_dht = rand_bf16({kD, kH, 7}, rng, 1.0f);
        Array k_t2 = mx::transpose(k_dht, {2, 1, 0});
        Array v_t2 = mx::transpose(v_dht, {2, 1, 0});
        for (const auto& [kt, vt] : std::vector<std::pair<Array, Array>>{{k_t1, v_t1}, {k_t2, v_t2}}) {
            env_init.set("0");
            PagedKvPool p0(kH, kD, 16, 1024);
            p0.append(kt, vt);
            env_init.set("1");
            PagedKvPool p1(kH, kD, 16, 1024);
            p1.append(kt, vt);
            check(exact_memcmp(p0.raw_page(0).k, p1.raw_page(0).k) &&
                      exact_memcmp(p0.raw_page(0).v, p1.raw_page(0).v),
                  "transposed non-contiguous view 0-ULP mismatch");
        }
    }

    // 4. Non-8-aligned head_dim.
    {
        constexpr int h_odd = 3;
        constexpr int d_odd = 13;
        for (int take : {1, 5, 16}) {
            Array k = rand_bf16({take, h_odd, d_odd}, rng, 1.0f);
            Array v = rand_bf16({take, h_odd, d_odd}, rng, 1.0f);
            mx::eval({k, v});
            env_init.set("0");
            PagedKvPool p0(h_odd, d_odd, 16, 256);
            p0.append(k, v);
            env_init.set("1");
            PagedKvPool p1(h_odd, d_odd, 16, 256);
            p1.append(k, v);
            check(exact_memcmp(p0.raw_page(0).k, p1.raw_page(0).k) &&
                      exact_memcmp(p0.raw_page(0).v, p1.raw_page(0).v),
                  "non-8-aligned head_dim 0-ULP mismatch");
        }
    }

    // 5. <8 elements, CPU fallback, and ENV=0 fallback.
    {
        Array k_tiny = rand_bf16({1, 1, 4}, rng, 1.0f);
        Array v_tiny = rand_bf16({1, 1, 4}, rng, 1.0f);
        mx::eval({k_tiny, v_tiny});
        env_init.set("0");
        PagedKvPool pt0(1, 4, 8, 64);
        pt0.append(k_tiny, v_tiny);
        env_init.set("1");
        PagedKvPool pt1(1, 4, 8, 64);
        pt1.append(k_tiny, v_tiny);
        check(exact_memcmp(pt0.raw_page(0).k, pt1.raw_page(0).k) &&
                  exact_memcmp(pt0.raw_page(0).v, pt1.raw_page(0).v),
              "<8 elements fallback 0-ULP mismatch");

        Array k_cpu = rand_bf16({5, 2, 16}, rng, 1.0f);
        Array v_cpu = rand_bf16({5, 2, 16}, rng, 1.0f);
        mx::eval({k_cpu, v_cpu});
        env_init.set("0");
        PagedKvPool pg0(2, 16, 16, 64);
        pg0.append(k_cpu, v_cpu);
        Array gk = pg0.raw_page(0).k;
        Array gv = pg0.raw_page(0).v;
        mx::eval({gk, gv});

        const auto prev_dev = mx::default_device();
        mx::synchronize();
        mx::set_default_device(mx::Device::cpu);
        env_init.set("1");
        PagedKvPool pc1(2, 16, 16, 64);
        pc1.append(k_cpu, v_cpu);
        Array ck = pc1.raw_page(0).k;
        Array cv = pc1.raw_page(0).v;
        mx::eval({ck, cv});
        mx::set_default_device(prev_dev);
        check(exact_memcmp(gk, ck) && exact_memcmp(gv, cv),
              "CPU fallback 0-ULP mismatch");
    }

    // 6. Cross-page overflow, max_rows truncation, and truncate rollback snapshot COW isolation.
    {
        Array k_all = rand_bf16({22, 4, 32}, rng, 1.0f);
        Array v_all = rand_bf16({22, 4, 32}, rng, 1.0f);
        mx::eval({k_all, v_all});
        Array k_a = mx::slice(k_all, {0, 0, 0}, {10, 4, 32});
        Array v_a = mx::slice(v_all, {0, 0, 0}, {10, 4, 32});
        Array k_b = mx::slice(k_all, {10, 0, 0}, {22, 4, 32});
        Array v_b = mx::slice(v_all, {10, 0, 0}, {22, 4, 32});

        env_init.set("0");
        PagedKvPool p0(4, 32, 16, 22);
        p0.append(k_a, v_a);
        p0.append(k_b, v_b);

        env_init.set("1");
        PagedKvPool p1(4, 32, 16, 22);
        p1.append(k_a, v_a);
        p1.append(k_b, v_b);

        check(p1.page_count() == 2 && p1.capacity_rows() == 22 && p1.length() == 22,
              "max_rows truncated final page geometry mismatch");
        check(exact_memcmp(p0.raw_page(0).k, p1.raw_page(0).k) &&
                  exact_memcmp(p0.raw_page(0).v, p1.raw_page(0).v) &&
                  exact_memcmp(p0.raw_page(1).k, p1.raw_page(1).k) &&
                  exact_memcmp(p0.raw_page(1).v, p1.raw_page(1).v),
              "cross-page overflow + max_rows truncation 0-ULP mismatch");

        bool threw = false;
        try {
            p1.append(mx::slice(k_all, {0, 0, 0}, {1, 4, 32}),
                      mx::slice(v_all, {0, 0, 0}, {1, 4, 32}));
        } catch (const std::length_error&) {
            threw = true;
        }
        check(threw, "append beyond max_rows must throw std::length_error");

        // Snapshot COW isolation across truncate + fresh-page re-append on an existing page slot.
        env_init.set("1");
        PagedKvPool live(4, 32, 16, 64);
        live.append(mx::slice(k_all, {0, 0, 0}, {20, 4, 32}),
                    mx::slice(v_all, {0, 0, 0}, {20, 4, 32}));
        PagedKvPool snap = live;
        Array snap_k1_before = mx::contiguous(snap.raw_page(1).k);
        Array snap_v1_before = mx::contiguous(snap.raw_page(1).v);
        mx::eval({snap_k1_before, snap_v1_before});

        live.truncate(16);
        Array k_new = rand_bf16({5, 4, 32}, rng, 2.0f);
        Array v_new = rand_bf16({5, 4, 32}, rng, 2.0f);
        live.append(k_new, v_new);

        check(exact_memcmp(snap.raw_page(1).k, snap_k1_before) &&
                  exact_memcmp(snap.raw_page(1).v, snap_v1_before),
              "truncate + single-pass re-init violated snapshot COW isolation");
        check(exact_memcmp(mx::slice(live.raw_page(1).k, {0, 0, 0}, {5, 4, 32}), k_new) &&
                  exact_memcmp(mx::slice(live.raw_page(1).v, {0, 0, 0}, {5, 4, 32}), v_new),
              "re-initialized page data mismatch after truncate");
        Array zero11 = mx::zeros({11, 4, 32}, mx::bfloat16);
        check(exact_memcmp(mx::slice(live.raw_page(1).k, {5, 0, 0}, {16, 4, 32}), zero11) &&
                  exact_memcmp(mx::slice(live.raw_page(1).v, {5, 0, 0}, {16, 4, 32}), zero11),
              "re-initialized page zero tail mismatch after truncate");
    }

    std::cout << "PASS: paged_kv_single_pass_page_init\n";
}

struct ScopedVerifyPipeEnv {
    std::optional<std::string> saved;
    explicit ScopedVerifyPipeEnv(const char* value) {
        const char* prior = std::getenv("VESPERFORGE_INKLING2_VERIFY_PIPE");
        if (prior) saved = prior;
        if (value) {
            setenv("VESPERFORGE_INKLING2_VERIFY_PIPE", value, 1);
        } else {
            unsetenv("VESPERFORGE_INKLING2_VERIFY_PIPE");
        }
    }
    ~ScopedVerifyPipeEnv() {
        if (saved) {
            setenv("VESPERFORGE_INKLING2_VERIFY_PIPE", saved->c_str(), 1);
        } else {
            unsetenv("VESPERFORGE_INKLING2_VERIFY_PIPE");
        }
    }
};

void check_full_session_zero_ulp(const Inkling2Config& cfg,
                                 const Inkling2Session& a,
                                 const Inkling2Session& b,
                                 const std::string& tag) {
    check(a.position() == b.position(), tag + " position mismatch");
    for (int cid = 0; cid < cfg.num_visits(); ++cid) {
        const auto& sa = a.sconv_state(cid);
        const auto& sb = b.sconv_state(cid);
        check(bits_equal(sa.k_conv, sb.k_conv) && bits_equal(sa.v_conv, sb.v_conv) &&
                  bits_equal(sa.attn_conv, sb.attn_conv) && bits_equal(sa.mlp_conv, sb.mlp_conv),
              tag + " sconv_state mismatch at visit " + std::to_string(cid));
        const auto& ka = a.kv_slot(cid);
        const auto& kb = b.kv_slot(cid);
        check(ka.length() == kb.length(), tag + " kv_slot length mismatch at visit " + std::to_string(cid));
        if (ka.is_global) {
            auto [k_a, v_a] = ka.global_pool.read_all(ka.length());
            auto [k_b, v_b] = kb.global_pool.read_all(kb.length());
            check(bits_equal(k_a, k_b) && bits_equal(v_a, v_b),
                  tag + " global KV mismatch at visit " + std::to_string(cid));
        } else {
            auto [k_a, v_a] = ka.swa_ring.read_window(ka.length());
            auto [k_b, v_b] = kb.swa_ring.read_window(kb.length());
            check(bits_equal(k_a, k_b) && bits_equal(v_a, v_b),
                  tag + " SWA KV mismatch at visit " + std::to_string(cid));
        }
    }
    check(a.has_last_target_hiddens() == b.has_last_target_hiddens(),
          tag + " has_last_target_hiddens mismatch");
    if (a.has_last_target_hiddens()) {
        const auto& ha = a.last_target_hiddens();
        const auto& hb = b.last_target_hiddens();
        check(ha.size() == hb.size(), tag + " last_target_hiddens size mismatch");
        for (size_t t = 0; t < ha.size(); ++t) {
            check(bits_equal(ha[t], hb[t]), tag + " last_target_hiddens mismatch");
        }
        for (int ml = 0; ml < cfg.mtp_num_layers; ++ml) {
            const auto& ma = a.mtp_kv(ml);
            const auto& mb = b.mtp_kv(ml);
            check(ma.length() == mb.length(), tag + " mtp_kv length mismatch");
            if (ma.is_global) {
                auto [k_a, v_a] = ma.global_pool.read_all(ma.length());
                auto [k_b, v_b] = mb.global_pool.read_all(mb.length());
                check(bits_equal(k_a, k_b) && bits_equal(v_a, v_b),
                      tag + " mtp global KV mismatch");
            } else {
                auto [k_a, v_a] = ma.swa_ring.read_window(ma.length());
                auto [k_b, v_b] = mb.swa_ring.read_window(mb.length());
                check(bits_equal(k_a, k_b) && bits_equal(v_a, v_b),
                      tag + " mtp SWA KV mismatch");
            }
        }
    }
}

void test_verify_pipe_zero_ulp_and_gates() {
    Inkling2Config cfg = Inkling2Config::mini_synthetic();
    cfg.has_mtp = true;
    const Inkling2Model model = build_synthetic_model(cfg, 6631);
    const int vocab = cfg.unpadded_vocab_size;

    const auto make_prompt = [vocab](int seed, int len) {
        std::vector<int32_t> out(static_cast<size_t>(len));
        for (int i = 0; i < len; ++i) {
            out[static_cast<size_t>(i)] = (seed + i * 7) % vocab;
        }
        return out;
    };

    const auto truth_chain = [&](const std::vector<int32_t>& prompt, int32_t first_tok, int steps) {
        ScopedVerifyPipeEnv off("0");
        std::vector<int32_t> seq{first_tok};
        Inkling2Session probe(cfg);
        (void)forward_prefill(model, probe, prompt);
        int32_t cur = first_tok;
        for (int s = 0; s < steps; ++s) {
            std::vector<Inkling2Session*> one{&probe};
            Array logits = forward_decode_batch(model, one, {&cur, 1});
            Array arg = mx::argmax(logits, -1);
            mx::eval(arg);
            cur = static_cast<int32_t>(arg.data<uint32_t>()[0]);
            seq.push_back(cur);
        }
        return seq;
    };

    // 1. W=1 full accept, partial reject (kept=2 and kept=3), and stop_ids hit: =1 vs =0.
    {
        const auto prompt = make_prompt(11, 25);
        Inkling2Session base_on(cfg), base_off(cfg);
        Array l_on(0.0f), l_off(0.0f);
        {
            ScopedVerifyPipeEnv on("1");
            l_on = forward_prefill(model, base_on, prompt);
        }
        {
            ScopedVerifyPipeEnv off("0");
            l_off = forward_prefill(model, base_off, prompt);
        }
        check(bits_equal(l_on, l_off), "verify_pipe W=1 prefill logits mismatch");
        check_full_session_zero_ulp(cfg, base_on, base_off, "verify_pipe W=1 prefill");

        Array arg = mx::argmax(l_off, -1);
        mx::eval(arg);
        const int32_t first_tok = static_cast<int32_t>(arg.data<uint32_t>()[0]);
        const auto truth = truth_chain(prompt, first_tok, 3);

        struct Case {
            const char* name;
            std::vector<int32_t> tokens;
            std::vector<uint32_t> stops;
            int expected_kept;
        };
        std::vector<int32_t> reject_k2 = truth;
        reject_k2[2] = (reject_k2[2] + 1) % vocab;
        std::vector<int32_t> reject_k3 = truth;
        reject_k3[3] = (reject_k3[3] + 1) % vocab;
        const std::vector<Case> cases = {
            {"w1_full_accept", truth, {}, 4},
            {"w1_partial_k2", reject_k2, {}, 2},
            {"w1_partial_k3", reject_k3, {}, 3},
            {"w1_stop_hit", truth, {static_cast<uint32_t>(truth[1])}, 1},
        };
        for (const auto& c : cases) {
            Inkling2Session s_on = base_on;
            Inkling2Session s_off = base_off;
            MtpVerifyResult r_on, r_off;
            {
                ScopedVerifyPipeEnv on("1");
                r_on = forward_mtp_verify(model, s_on, c.tokens, vf::precision::exact, c.stops);
            }
            {
                ScopedVerifyPipeEnv off("0");
                r_off = forward_mtp_verify(model, s_off, c.tokens, vf::precision::exact, c.stops);
            }
            check(r_on.argmax == r_off.argmax && r_on.emitted == r_off.emitted &&
                      r_on.accepted_drafts == r_off.accepted_drafts &&
                      r_on.kept_inputs == r_off.kept_inputs &&
                      r_on.kept_inputs == c.expected_kept,
                  std::string(c.name) + " verify result mismatch");
            check_full_session_zero_ulp(cfg, s_on, s_off, c.name);
        }
    }

    // 2. W=4 mixed accept/partial/stop + continuous multi-step Verify->Propose async chain.
    {
        const std::array<std::vector<int32_t>, 4> prompts = {{
            make_prompt(3, 19),
            make_prompt(9, 23),
            make_prompt(15, 29),
            make_prompt(21, 31),
        }};
        std::vector<Inkling2Session> s_on, s_off;
        std::array<int32_t, 4> cur_on{}, cur_off{};
        for (int i = 0; i < 4; ++i) {
            s_on.emplace_back(cfg);
            s_off.emplace_back(cfg);
            Array lo(0.0f), lf(0.0f);
            {
                ScopedVerifyPipeEnv on("1");
                lo = forward_prefill(model, s_on.back(), prompts[static_cast<size_t>(i)]);
            }
            {
                ScopedVerifyPipeEnv off("0");
                lf = forward_prefill(model, s_off.back(), prompts[static_cast<size_t>(i)]);
            }
            check(bits_equal(lo, lf), "W=4 prefill logits mismatch");
            Array a = mx::argmax(lf, -1);
            mx::eval(a);
            cur_on[static_cast<size_t>(i)] = static_cast<int32_t>(a.data<uint32_t>()[0]);
            cur_off[static_cast<size_t>(i)] = cur_on[static_cast<size_t>(i)];
        }

        const auto t0 = truth_chain(prompts[0], cur_off[0], 3);
        auto t1 = truth_chain(prompts[1], cur_off[1], 3);
        t1[2] = (t1[2] + 1) % vocab;
        auto t2 = truth_chain(prompts[2], cur_off[2], 3);
        t2[3] = (t2[3] + 1) % vocab;
        const auto t3 = truth_chain(prompts[3], cur_off[3], 2);
        const std::vector<uint32_t> empty_stops;
        const std::vector<uint32_t> lane3_stops{static_cast<uint32_t>(t3[1])};
        const std::array<std::span<const uint32_t>, 4> stops = {
            empty_stops, empty_stops, empty_stops, lane3_stops};
        const std::array<PrefillLane, 4> lanes_on = {{
            {&s_on[0], t0}, {&s_on[1], t1}, {&s_on[2], t2}, {&s_on[3], t3},
        }};
        const std::array<PrefillLane, 4> lanes_off = {{
            {&s_off[0], t0}, {&s_off[1], t1}, {&s_off[2], t2}, {&s_off[3], t3},
        }};
        std::vector<MtpVerifyResult> r_on, r_off;
        {
            ScopedVerifyPipeEnv on("1");
            r_on = forward_mtp_verify_batch(model, lanes_on, vf::precision::exact, {}, stops);
        }
        {
            ScopedVerifyPipeEnv off("0");
            r_off = forward_mtp_verify_batch(model, lanes_off, vf::precision::exact, {}, stops);
        }
        for (size_t i = 0; i < 4; ++i) {
            check(r_on[i].argmax == r_off[i].argmax && r_on[i].emitted == r_off[i].emitted &&
                      r_on[i].kept_inputs == r_off[i].kept_inputs,
                  "W=4 mixed verify result mismatch");
            check_full_session_zero_ulp(cfg, s_on[i], s_off[i], "w4_mixed_lane_" + std::to_string(i));
            cur_on[i] = r_on[i].emitted.back();
            cur_off[i] = r_off[i].emitted.back();
        }

        // Continuous multi-step Propose -> Verify async chain (no manual sync between steps).
        for (int step = 0; step < 5; ++step) {
            std::vector<MtpProposeLane> p_on, p_off;
            for (size_t i = 0; i < 4; ++i) {
                p_on.push_back({&s_on[i], cur_on[i], 3});
                p_off.push_back({&s_off[i], cur_off[i], 3});
            }
            std::vector<MtpDraftResult> prop_on, prop_off;
            std::vector<std::vector<int32_t>> rows_on(4), rows_off(4);
            std::vector<MtpVerifyResult> vr_on, vr_off;
            {
                ScopedVerifyPipeEnv on("1");
                prop_on = forward_mtp_propose_batch(model, p_on);
                for (size_t i = 0; i < 4; ++i) {
                    rows_on[i].push_back(cur_on[i]);
                    rows_on[i].insert(rows_on[i].end(), prop_on[i].draft_tokens.begin(),
                                      prop_on[i].draft_tokens.end());
                }
                const std::array<PrefillLane, 4> vl = {{
                    {&s_on[0], rows_on[0]}, {&s_on[1], rows_on[1]},
                    {&s_on[2], rows_on[2]}, {&s_on[3], rows_on[3]},
                }};
                vr_on = forward_mtp_verify_batch(model, vl);
            }
            {
                ScopedVerifyPipeEnv off("0");
                prop_off = forward_mtp_propose_batch(model, p_off);
                for (size_t i = 0; i < 4; ++i) {
                    rows_off[i].push_back(cur_off[i]);
                    rows_off[i].insert(rows_off[i].end(), prop_off[i].draft_tokens.begin(),
                                       prop_off[i].draft_tokens.end());
                }
                const std::array<PrefillLane, 4> vl = {{
                    {&s_off[0], rows_off[0]}, {&s_off[1], rows_off[1]},
                    {&s_off[2], rows_off[2]}, {&s_off[3], rows_off[3]},
                }};
                vr_off = forward_mtp_verify_batch(model, vl);
            }
            for (size_t i = 0; i < 4; ++i) {
                check(prop_on[i].draft_tokens == prop_off[i].draft_tokens,
                      "async chain propose draft mismatch at step " + std::to_string(step));
                check(vr_on[i].argmax == vr_off[i].argmax && vr_on[i].emitted == vr_off[i].emitted,
                      "async chain verify mismatch at step " + std::to_string(step));
                cur_on[i] = vr_on[i].emitted.back();
                cur_off[i] = vr_off[i].emitted.back();
            }
        }
        for (size_t i = 0; i < 4; ++i) {
            check_full_session_zero_ulp(cfg, s_on[i], s_off[i], "async_chain_final_" + std::to_string(i));
        }

        // Also test W=1 continuous async Propose -> Verify chain.
        Inkling2Session w1_on = s_on[0];
        Inkling2Session w1_off = s_off[0];
        int32_t w1_cur_on = cur_on[0];
        int32_t w1_cur_off = cur_off[0];
        for (int step = 0; step < 4; ++step) {
            MtpDraftResult po, pf;
            MtpVerifyResult vo, vf_res;
            {
                ScopedVerifyPipeEnv on("1");
                po = forward_mtp_propose(model, w1_on, w1_cur_on);
                std::vector<int32_t> seq{w1_cur_on};
                seq.insert(seq.end(), po.draft_tokens.begin(), po.draft_tokens.end());
                vo = forward_mtp_verify(model, w1_on, seq);
            }
            {
                ScopedVerifyPipeEnv off("0");
                pf = forward_mtp_propose(model, w1_off, w1_cur_off);
                std::vector<int32_t> seq{w1_cur_off};
                seq.insert(seq.end(), pf.draft_tokens.begin(), pf.draft_tokens.end());
                vf_res = forward_mtp_verify(model, w1_off, seq);
            }
            check(po.draft_tokens == pf.draft_tokens && vo.emitted == vf_res.emitted &&
                      vo.argmax == vf_res.argmax,
                  "W=1 async chain mismatch");
            w1_cur_on = vo.emitted.back();
            w1_cur_off = vf_res.emitted.back();
        }
        check_full_session_zero_ulp(cfg, w1_on, w1_off, "w1_async_chain_final");
    }

    // 3. NaN/Inf non-finite detection + rollback + NAX->exact replay path.
    {
        const auto prompt = make_prompt(5, 17);
        Inkling2Session clean_s(cfg);
        (void)forward_prefill(model, clean_s, prompt);
        const std::vector<int32_t> block{1, 2, 3, 4};

        for (const float bad_val : {std::numeric_limits<float>::quiet_NaN(),
                                    std::numeric_limits<float>::infinity()}) {
            Inkling2Model bad_model = model;
            Array bad_row = mx::full({1, cfg.hidden_size}, bad_val, mx::bfloat16);
            bad_model.unembed = mx::slice_update(bad_model.unembed, bad_row, {0, 0}, {1, cfg.hidden_size});
            mx::eval(bad_model.unembed);

            for (const char* flag : {"1", "0"}) {
                ScopedVerifyPipeEnv env(flag);
                for (const auto plan : {vf::precision::exact, vf::precision::c_verify_nax_sdpa}) {
                    Inkling2Session s1 = clean_s;
                    bool threw_w1 = false;
                    try {
                        (void)forward_mtp_verify(bad_model, s1, block, plan);
                    } catch (const std::runtime_error&) {
                        threw_w1 = true;
                    }
                    check(threw_w1, "non-finite W=1 verify must throw");
                    check_full_session_zero_ulp(cfg, s1, clean_s, "non-finite W=1 rollback");

                    Inkling2Session b0 = clean_s;
                    Inkling2Session b1 = clean_s;
                    const std::array<PrefillLane, 2> blanes = {{{&b0, block}, {&b1, block}}};
                    bool threw_w2 = false;
                    try {
                        (void)forward_mtp_verify_batch(bad_model, blanes, plan);
                    } catch (const std::runtime_error&) {
                        threw_w2 = true;
                    }
                    check(threw_w2, "non-finite W=2 verify_batch must throw");
                    check_full_session_zero_ulp(cfg, b0, clean_s, "non-finite W=2 rollback lane0");
                    check_full_session_zero_ulp(cfg, b1, clean_s, "non-finite W=2 rollback lane1");
                }
            }
        }
    }

    // 4. Prefill total_rows >= 256 (root dedup) and W=1/W=4 decode parity: =1 vs =0.
    {
        const auto p0 = make_prompt(13, 160);
        const auto p1 = make_prompt(29, 140);
        Inkling2Session on0(cfg), on1(cfg), off0(cfg), off1(cfg);
        Array lo(0.0f), lf(0.0f);
        {
            ScopedVerifyPipeEnv on("1");
            const std::array<PrefillLane, 2> lanes = {{{&on0, p0}, {&on1, p1}}};
            lo = forward_prefill_cohort(model, lanes);
        }
        {
            ScopedVerifyPipeEnv off("0");
            const std::array<PrefillLane, 2> lanes = {{{&off0, p0}, {&off1, p1}}};
            lf = forward_prefill_cohort(model, lanes);
        }
        check(bits_equal(lo, lf), "prefill >=256 root-dedup logits mismatch");
        check_full_session_zero_ulp(cfg, on0, off0, "prefill >=256 lane0");
        check_full_session_zero_ulp(cfg, on1, off1, "prefill >=256 lane1");

        const int32_t dtoks[2] = {7, 13};
        Array do_l(0.0f), df_l(0.0f);
        {
            ScopedVerifyPipeEnv on("1");
            std::vector<Inkling2Session*> ds = {&on0, &on1};
            do_l = forward_decode_batch(model, ds, dtoks);
        }
        {
            ScopedVerifyPipeEnv off("0");
            std::vector<Inkling2Session*> ds = {&off0, &off1};
            df_l = forward_decode_batch(model, ds, dtoks);
        }
        check(bits_equal(do_l, df_l), "decode mid-trunk async_eval logits mismatch");
        check_full_session_zero_ulp(cfg, on0, off0, "decode lane0");
        check_full_session_zero_ulp(cfg, on1, off1, "decode lane1");
    }

    std::cout << "PASS: verify_pipe_zero_ulp_and_gates\n";
}

// Build a real-geometry Inkling-2-Mini model (V=151936, 48 visits, 3L DSpark MTP)
// directly in quantized uint8 buffers for Stage 1 ABBA timing with zero swap.
Inkling2Model build_stage1_real_geometry_model() {
    Inkling2Config cfg = Inkling2Config::inkling2_mini();
    cfg.vocab_size = 151936;
    cfg.unpadded_vocab_size = 151936;
    cfg.has_mtp = true;
    const int d = cfg.hidden_size;

    Inkling2Model m(cfg);
    auto u_bf16 = [](const mx::Shape& shape, float val) {
        return mx::full(shape, val, mx::bfloat16);
    };
    auto u_f32 = [](const mx::Shape& shape, float val) {
        return mx::full(shape, val, mx::float32);
    };

    // Varied small BF16 rows for embed/unembed so argmax is deterministic and well-conditioned.
    {
        mx::random::seed(66301);
        m.embed = mx::astype(mx::random::uniform(-0.08f, 0.08f, {cfg.vocab_size, d}, mx::float32),
                             mx::bfloat16);
        m.unembed = mx::astype(
            mx::random::uniform(-0.08f, 0.08f, {cfg.unpadded_vocab_size, d}, mx::float32),
            mx::bfloat16);
        m.embed_norm = u_bf16({d}, 1.0f);
        m.norm = u_bf16({d}, 1.0f);
        mx::eval({m.embed, m.unembed, m.embed_norm, m.norm});
    }

    for (int l = 1; l < cfg.num_hidden_layers; ++l) {
        const mx::Shape sh = cfg.is_global_physical_layer(l) ? mx::Shape{3, d} : mx::Shape{d};
        m.attn_res_attn_queries[static_cast<size_t>(l - 1)] = u_f32(sh, 0.02f);
    }
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        m.attn_res_mlp_queries[static_cast<size_t>(l)] = u_f32({d}, 0.02f);
    }
    m.attn_res_output_query = u_f32({d}, 0.02f);
    m.middle_cycle_cross_pass_queries = u_f32({2 * cfg.core_len(), d}, 0.02f);
    m.middle_cycle_cross_pass_kv_queries = u_f32({2 * cfg.core_len(), d}, 0.02f);

    // Safe finite quantized expert banks (E2M1 0x11 = 0.5; E4M3 0x30 = 0.25; E8M0 124 = 0.125).
    auto make_fast_nvfp4 = [](int e, int out_dim, int in_dim) {
        Array w = mx::full({e, out_dim, in_dim / 2}, static_cast<uint8_t>(0x11), mx::uint8);
        Array s = mx::full({e, out_dim, in_dim / 16}, static_cast<uint8_t>(0x30), mx::uint8);
        Array amax = mx::full({e}, 672.0f, mx::float32);
        mx::eval({w, s, amax});
        return ExpertBank::make_nvfp4(w, s, amax, 2688.0f);
    };
    auto make_fast_mxfp8 = [](int e, int out_dim, int in_dim) {
        Array w = mx::full({e, out_dim, in_dim}, static_cast<uint8_t>(0x30), mx::uint8);
        Array s = mx::full({e, out_dim, in_dim / 32}, static_cast<uint8_t>(124), mx::uint8);
        mx::eval({w, s});
        return ExpertBank::make_mxfp8(w, s);
    };

    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        auto& lw = m.layers[static_cast<size_t>(l)];
        const bool is_global = cfg.is_global_physical_layer(l);
        if (is_global) {
            lw.q_input_norm = u_bf16({d}, 1.0f);
            lw.k_input_norm = u_bf16({d}, 1.0f);
            lw.v_input_norm = u_bf16({d}, 1.0f);
        } else {
            lw.attn_norm = u_bf16({d}, 1.0f);
        }
        lw.mlp_norm = u_bf16({d}, 1.0f);
        lw.attn_sconv.weight = u_bf16({d, 1, cfg.sconv_kernel_size}, 0.05f);
        lw.mlp_sconv.weight = u_bf16({d, 1, cfg.sconv_kernel_size}, 0.05f);

        lw.attn.wq_du = u_bf16({cfg.q_dim(), d}, 0.01f);
        lw.attn.wk_dv = u_bf16({cfg.kv_dim(), d}, 0.01f);
        lw.attn.wv_dv = u_bf16({cfg.kv_dim(), d}, 0.01f);
        lw.attn.wr_du = u_bf16({cfg.rel_proj_in_dim(), d}, 0.01f);
        lw.attn.gate_attn = u_bf16({cfg.q_dim(), d}, 0.01f);
        lw.attn.attn_sink_proj = u_bf16({cfg.num_attention_heads, d}, 0.01f);
        lw.attn.wo_ud = u_bf16({d, cfg.q_dim()}, 0.01f);
        lw.attn.q_l2_clip_scale = u_bf16({cfg.num_attention_heads, cfg.head_dim}, 1.0f);
        lw.attn.rel_l2_clip_scale = u_bf16({cfg.num_attention_heads, cfg.d_rel}, 1.0f);
        lw.attn.rel_logits_proj = u_bf16({cfg.d_rel, cfg.rel_extent}, 0.01f);

        if (is_global) {
            lw.attn.k_sconv_dynamic->static_w = u_bf16({cfg.sconv_kernel_size, cfg.kv_dim()}, 0.05f);
            lw.attn.k_sconv_dynamic->weight_proj =
                u_bf16({cfg.num_key_value_heads * cfg.sconv_kernel_size, d}, 0.01f);
            lw.attn.v_sconv_dynamic->static_w = u_bf16({cfg.sconv_kernel_size, cfg.kv_dim()}, 0.05f);
            lw.attn.v_sconv_dynamic->weight_proj =
                u_bf16({cfg.num_key_value_heads * cfg.sconv_kernel_size, d}, 0.01f);
        } else {
            lw.attn.k_sconv_static->weight = u_bf16({cfg.kv_dim(), 1, cfg.sconv_kernel_size}, 0.05f);
            lw.attn.v_sconv_static->weight = u_bf16({cfg.kv_dim(), 1, cfg.sconv_kernel_size}, 0.05f);
        }

        if (lw.controllers) {
            auto fill_mc = [&](MessageControllerWeights& mc) {
                mc.down_weight = u_bf16({cfg.gate_rank, 2 * d}, 0.01f);
                mc.gain_weight = u_bf16({d, cfg.gate_rank}, 0.01f);
                mc.forget_weight = u_bf16({d, cfg.gate_rank}, 0.01f);
            };
            fill_mc(lw.controllers->attn);
            fill_mc(lw.controllers->k);
            fill_mc(lw.controllers->v);
            fill_mc(lw.controllers->mlp);
        }

        lw.moe.gate_weight = mx::astype(
            mx::random::uniform(-0.05f, 0.05f, {cfg.n_routed_experts, d}, mx::float32), mx::bfloat16);
        lw.moe.gate_bias = u_f32({cfg.n_routed_experts}, 0.0f);
        if (cfg.is_nvfp4_layer(l)) {
            lw.moe.w13 = make_fast_nvfp4(cfg.n_routed_experts, 2 * cfg.intermediate_size, d);
            lw.moe.w2 = make_fast_nvfp4(cfg.n_routed_experts, d, cfg.intermediate_size);
        } else {
            lw.moe.w13 = make_fast_mxfp8(cfg.n_routed_experts, 2 * cfg.intermediate_size, d);
            lw.moe.w2 = make_fast_mxfp8(cfg.n_routed_experts, d, cfg.intermediate_size);
        }
    }

    auto& mtp = *m.mtp;
    mtp.fuse_weight = u_bf16({4, 4}, 0.25f);
    mtp.mask_embed = u_bf16({d}, 0.02f);
    mtp.norm = u_bf16({d}, 1.0f);
    for (int i = 0; i < cfg.mtp_num_layers; ++i) {
        auto& ml = mtp.layers[static_cast<size_t>(i)];
        ml.dflare_norm = u_bf16({d}, 1.0f);
        ml.input_layernorm = u_bf16({d}, 1.0f);
        ml.post_attention_layernorm = u_bf16({d}, 1.0f);
        ml.q_proj = u_bf16({cfg.q_dim(), d}, 0.01f);
        ml.k_proj = u_bf16({cfg.kv_dim(), d}, 0.01f);
        ml.v_proj = u_bf16({cfg.kv_dim(), d}, 0.01f);
        ml.k_proj_ctx = u_bf16({cfg.kv_dim(), d}, 0.01f);
        ml.v_proj_ctx = u_bf16({cfg.kv_dim(), d}, 0.01f);
        ml.o_proj = u_bf16({d, cfg.q_dim()}, 0.01f);
        ml.q_norm = u_bf16({cfg.head_dim}, 1.0f);
        ml.k_norm = u_bf16({cfg.head_dim}, 1.0f);
        ml.k_norm_ctx = u_bf16({cfg.head_dim}, 1.0f);
        ml.gate_proj = u_bf16({cfg.mtp_intermediate_size, d}, 0.01f);
        ml.up_proj = u_bf16({cfg.mtp_intermediate_size, d}, 0.01f);
        ml.down_proj = u_bf16({d, cfg.mtp_intermediate_size}, 0.01f);
    }
    mtp.markov_dflare_norm = u_bf16({d}, 1.0f);
    mtp.markov_w1 = u_bf16({cfg.vocab_size, cfg.mtp_markov_rank}, 0.01f);
    mtp.markov_rnn_proj_weight = u_bf16({3 * cfg.mtp_markov_rank, 2 * cfg.mtp_markov_rank + 2 * d}, 0.01f);
    mtp.markov_rnn_proj_bias = u_bf16({3 * cfg.mtp_markov_rank}, 0.0f);
    mtp.markov_hidden_out_weight = u_bf16({d, cfg.mtp_markov_rank}, 0.01f);
    mtp.markov_hidden_out_bias = u_bf16({d}, 0.0f);

    m.prepare_derived_weights();
    m.validate();
    mx::synchronize();
    return m;
}

Inkling2Session make_populated_session(const Inkling2Model& model, int target_ctx,
                                       const Array& shared_page_k, const Array& shared_page_v) {
    const auto& cfg = model.config;
    Inkling2Session sess(cfg);
    std::vector<int32_t> seed_prompt(16);
    for (int i = 0; i < 16; ++i) seed_prompt[static_cast<size_t>(i)] = (i * 17 + 3) % cfg.unpadded_vocab_size;
    (void)forward_prefill(model, sess, seed_prompt);
    mx::synchronize();

    const int full_pages = target_ctx / cfg.kv_page_rows;
    const int rem_rows = target_ctx % cfg.kv_page_rows;
    const auto shared_page = std::make_shared<KvPage>(cfg.kv_page_rows, shared_page_k, shared_page_v);
    for (int cid = 0; cid < cfg.num_visits(); ++cid) {
        if (cfg.is_global_cache_slot(cid)) {
            auto& pool = sess.kv_slot(cid).global_pool;
            pool.reset();
            for (int p = 0; p < full_pages; ++p) {
                pool.install_page(static_cast<size_t>(p), shared_page);
            }
            if (rem_rows > 0 || (target_ctx + 32) > full_pages * cfg.kv_page_rows) {
                Array lk = mx::full({cfg.kv_page_rows, cfg.num_key_value_heads, cfg.head_dim}, 0.01f, mx::bfloat16);
                Array lv = mx::full({cfg.kv_page_rows, cfg.num_key_value_heads, cfg.head_dim}, 0.01f, mx::bfloat16);
                mx::eval({lk, lv});
                pool.install_page(static_cast<size_t>(full_pages),
                                  std::make_shared<KvPage>(cfg.kv_page_rows, std::move(lk), std::move(lv)));
            }
            pool.set_length(target_ctx);
        } else {
            auto& ring = sess.kv_slot(cid).swa_ring;
            ring.restore_raw(target_ctx, ring.raw_k(), ring.raw_v());
        }
    }
    for (int ml = 0; ml < cfg.mtp_num_layers; ++ml) {
        auto& ring = sess.mtp_kv(ml).swa_ring;
        ring.restore_raw(target_ctx, ring.raw_k(), ring.raw_v());
    }
    sess.set_position(target_ctx);
    mx::synchronize();
    return sess;
}

void run_verify_pipe_stage1_bench(const std::string& csv_path) {
    const Inkling2Model model = build_stage1_real_geometry_model();
    const auto& cfg = model.config;
    prewarm_decode(model);
    mx::synchronize();

    Array shared_page_k = mx::full({cfg.kv_page_rows, cfg.num_key_value_heads, cfg.head_dim},
                                   0.01f, mx::bfloat16);
    Array shared_page_v = mx::full({cfg.kv_page_rows, cfg.num_key_value_heads, cfg.head_dim},
                                   0.01f, mx::bfloat16);
    mx::eval({shared_page_k, shared_page_v});

    std::ofstream csv;
    if (!csv_path.empty()) {
        csv.open(csv_path, std::ios::out | std::ios::trunc);
        check(csv.is_open(), "failed to open csv_path: " + csv_path);
        csv << "cell,baseline_ms,candidate_ms,speedup_pct,peak_a_bytes,peak_b_bytes,delta_peak_bytes,zero_ulp\n";
    }
    std::cout << "cell,baseline_ms,candidate_ms,speedup_pct,peak_a_bytes,peak_b_bytes,delta_peak_bytes,zero_ulp\n";

    auto median_of = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        const size_t n = v.size();
        return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    };

    auto record_cell = [&](const std::string& name, auto&& run_one, int sub_steps) {
        // Warmup both A and B and verify 0-ULP equivalence.
        std::vector<int32_t> out_a, out_b;
        {
            ScopedVerifyPipeEnv off("0");
            out_a = run_one();
            mx::synchronize();
        }
        {
            ScopedVerifyPipeEnv on("1");
            out_b = run_one();
            mx::synchronize();
        }
        const bool zero_ulp = (out_a == out_b);
        check(zero_ulp, "Stage 1 cell " + name + " failed 0-ULP token check");

        // Measure peak memory on A and B.
        mx::clear_cache();
        mx::synchronize();
        mx::reset_peak_memory();
        {
            ScopedVerifyPipeEnv off("0");
            (void)run_one();
            mx::synchronize();
        }
        const size_t peak_a = mx::get_peak_memory();

        mx::clear_cache();
        mx::synchronize();
        mx::reset_peak_memory();
        {
            ScopedVerifyPipeEnv on("1");
            (void)run_one();
            mx::synchronize();
        }
        const size_t peak_b = mx::get_peak_memory();

        // 8 x ABBA timing (16 samples per variant).
        std::vector<double> samples_a, samples_b;
        samples_a.reserve(16);
        samples_b.reserve(16);
        for (int round = 0; round < 8; ++round) {
            const char order[4] = {'0', '1', '1', '0'};
            for (const char flag : order) {
                const char flag_str[2] = {flag, '\0'};
                ScopedVerifyPipeEnv env(flag_str);
                mx::synchronize();
                const auto t0 = std::chrono::steady_clock::now();
                (void)run_one();
                mx::synchronize();
                const auto t1 = std::chrono::steady_clock::now();
                const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() /
                                  static_cast<double>(sub_steps);
                if (flag == '0') samples_a.push_back(ms);
                else samples_b.push_back(ms);
            }
        }
        const double med_a = median_of(samples_a);
        const double med_b = median_of(samples_b);
        const double speedup = (med_a - med_b) / med_a * 100.0;
        const int64_t delta_peak = static_cast<int64_t>(peak_b) - static_cast<int64_t>(peak_a);

        std::ostringstream line;
        line << name << "," << std::fixed << std::setprecision(4) << med_a << "," << med_b << ","
             << std::setprecision(2) << speedup << "," << peak_a << "," << peak_b << ","
             << delta_peak << "," << (zero_ulp ? "true" : "false");
        std::cout << line.str() << "\n" << std::flush;
        if (csv.is_open()) {
            csv << line.str() << "\n" << std::flush;
        }
    };

    auto run_w1_verify_propose = [&](const std::string& cell_name, int ctx, bool accept_all) {
        Inkling2Session base = make_populated_session(model, ctx, shared_page_k, shared_page_v);
        const StepMark mark = base.capture_step_mark(/*retain_rings=*/true);
        // Compute exact 4-token verify inputs for accept vs reject.
        std::vector<int32_t> tokens(4, 1);
        {
            Inkling2Session probe = base;
            int32_t cur = 1;
            tokens[0] = cur;
            for (int k = 1; k < 4; ++k) {
                std::vector<Inkling2Session*> one{&probe};
                Array l = forward_decode_batch(model, one, {&cur, 1});
                Array a = mx::argmax(l, -1);
                mx::eval(a);
                cur = static_cast<int32_t>(a.data<uint32_t>()[0]);
                tokens[static_cast<size_t>(k)] = accept_all ? cur : ((cur + 17) % cfg.unpadded_vocab_size);
            }
            mx::synchronize();
        }
        constexpr int kSteps = 4;
        record_cell(cell_name, [&]() {
            base.restore_step_mark(mark);
            std::vector<int32_t> emitted;
            int32_t cur = tokens[0];
            for (int s = 0; s < kSteps; ++s) {
                std::vector<int32_t> step_toks = (s == 0) ? tokens : std::vector<int32_t>{cur, (cur + 3) % cfg.unpadded_vocab_size, (cur + 7) % cfg.unpadded_vocab_size, (cur + 11) % cfg.unpadded_vocab_size};
                if (accept_all && s > 0) {
                    base.restore_step_mark(mark);
                    step_toks = tokens;
                }
                const auto vr = forward_mtp_verify(model, base, step_toks);
                cur = vr.emitted.back();
                const auto pr = forward_mtp_propose(model, base, cur);
                emitted.push_back(cur);
                emitted.push_back(pr.draft_tokens.front());
            }
            return emitted;
        }, kSteps);
    };

    auto run_w4_verify_propose_mixed = [&](const std::string& cell_name, int ctx) {
        Inkling2Session base = make_populated_session(model, ctx, shared_page_k, shared_page_v);
        std::vector<Inkling2Session> lanes;
        std::vector<StepMark> marks;
        for (int i = 0; i < 4; ++i) {
            lanes.push_back(base);
            marks.push_back(lanes.back().capture_step_mark(/*retain_rings=*/true));
        }
        std::array<std::vector<int32_t>, 4> lane_toks;
        {
            Inkling2Session probe = base;
            std::vector<int32_t> truth(4, 1);
            int32_t cur = 1;
            for (int k = 1; k < 4; ++k) {
                std::vector<Inkling2Session*> one{&probe};
                Array l = forward_decode_batch(model, one, {&cur, 1});
                Array a = mx::argmax(l, -1);
                mx::eval(a);
                cur = static_cast<int32_t>(a.data<uint32_t>()[0]);
                truth[static_cast<size_t>(k)] = cur;
            }
            lane_toks[0] = truth;  // full accept (kept=4)
            lane_toks[1] = truth;
            lane_toks[1][2] = (lane_toks[1][2] + 1) % cfg.unpadded_vocab_size;  // kept=2
            lane_toks[2] = truth;
            lane_toks[2][3] = (lane_toks[2][3] + 1) % cfg.unpadded_vocab_size;  // kept=3
            lane_toks[3] = truth;
            lane_toks[3][1] = (lane_toks[3][1] + 1) % cfg.unpadded_vocab_size;  // kept=1
            mx::synchronize();
        }
        constexpr int kSteps = 4;
        record_cell(cell_name, [&]() {
            std::vector<int32_t> emitted;
            for (int s = 0; s < kSteps; ++s) {
                for (size_t i = 0; i < 4; ++i) lanes[i].restore_step_mark(marks[i]);
                const std::array<PrefillLane, 4> batch = {{
                    {&lanes[0], lane_toks[0]}, {&lanes[1], lane_toks[1]},
                    {&lanes[2], lane_toks[2]}, {&lanes[3], lane_toks[3]},
                }};
                const auto vr = forward_mtp_verify_batch(model, batch);
                std::vector<MtpProposeLane> pl;
                for (size_t i = 0; i < 4; ++i) pl.push_back({&lanes[i], vr[i].emitted.back(), 3});
                const auto pr = forward_mtp_propose_batch(model, pl);
                for (size_t i = 0; i < 4; ++i) {
                    emitted.push_back(vr[i].emitted.back());
                    emitted.push_back(pr[i].draft_tokens.front());
                }
            }
            return emitted;
        }, kSteps);
    };

    auto run_decode_1row = [&](const std::string& cell_name, int ctx, int width) {
        Inkling2Session base = make_populated_session(model, ctx, shared_page_k, shared_page_v);
        std::vector<Inkling2Session> lanes;
        std::vector<StepMark> marks;
        for (int i = 0; i < width; ++i) {
            lanes.push_back(base);
            marks.push_back(lanes.back().capture_step_mark(/*retain_rings=*/true));
        }
        std::vector<int32_t> toks(static_cast<size_t>(width), 5);
        constexpr int kSteps = 4;
        record_cell(cell_name, [&]() {
            for (int i = 0; i < width; ++i) lanes[static_cast<size_t>(i)].restore_step_mark(marks[static_cast<size_t>(i)]);
            std::vector<int32_t> emitted;
            std::vector<Inkling2Session*> ptrs(static_cast<size_t>(width));
            for (int i = 0; i < width; ++i) ptrs[static_cast<size_t>(i)] = &lanes[static_cast<size_t>(i)];
            for (int s = 0; s < kSteps; ++s) {
                Array l = forward_decode_batch(model, ptrs, toks);
                Array a = mx::argmax(l, -1);
                mx::eval(a);
                emitted.push_back(static_cast<int32_t>(a.data<uint32_t>()[0]));
            }
            return emitted;
        }, kSteps);
    };

    // 32K cells first, then 200K cells, then W=4 prefill 2048 root dedup.
    run_w1_verify_propose("W1_32K_verify_propose_accept", 32768, true);
    run_w1_verify_propose("W1_32K_verify_propose_reject", 32768, false);
    run_w4_verify_propose_mixed("W4_32K_verify_propose_mixed", 32768);
    run_w1_verify_propose("W1_200K_verify_propose_accept", 200000, true);
    run_w1_verify_propose("W1_200K_verify_propose_reject", 200000, false);
    run_w4_verify_propose_mixed("W4_200K_verify_propose_mixed", 200000);
    run_decode_1row("W1_200K_decode_1row", 200000, 1);
    run_decode_1row("W4_200K_decode_1row", 200000, 4);

    // W4_prefill_2048_root_dedup: 4 lanes x 512 tokens = 2048 total rows.
    {
        std::array<std::vector<int32_t>, 4> prompts;
        for (int i = 0; i < 4; ++i) {
            prompts[static_cast<size_t>(i)].resize(512);
            for (int j = 0; j < 512; ++j) {
                prompts[static_cast<size_t>(i)][static_cast<size_t>(j)] =
                    (i * 131 + j * 17 + 5) % cfg.unpadded_vocab_size;
            }
        }
        record_cell("W4_prefill_2048_root_dedup", [&]() {
            std::vector<Inkling2Session> lanes;
            lanes.reserve(4);
            for (int i = 0; i < 4; ++i) lanes.emplace_back(cfg);
            const std::array<PrefillLane, 4> batch = {{
                {&lanes[0], prompts[0]}, {&lanes[1], prompts[1]},
                {&lanes[2], prompts[2]}, {&lanes[3], prompts[3]},
            }};
            Array l = forward_prefill_cohort(model, batch);
            Array a = mx::argmax(l, -1);
            mx::eval(a);
            std::vector<int32_t> out(4);
            for (int i = 0; i < 4; ++i) out[static_cast<size_t>(i)] = static_cast<int32_t>(a.data<uint32_t>()[i]);
            return out;
        }, 1);
    }
}

void test_rot4_kv_lifecycle_dspark_rollback_and_multiturn() {
    Inkling2Config cfg = Inkling2Config::mini_synthetic();
    cfg.head_dim = 128;
    cfg.num_key_value_heads = 2;
    cfg.num_attention_heads = 6;
    cfg.d_rel = 16;
    cfg.rel_extent = 64;
    cfg.sliding_window_size = 64;
    cfg.kv_page_rows = 256;
    cfg.max_position_embeddings = 4096;
    cfg.has_mtp = true;
    Inkling2Model model = build_synthetic_model(cfg, 87102);

    std::mt19937 rng(87103);
    std::uniform_int_distribution<int32_t> tok_dist(0, cfg.unpadded_vocab_size - 1);
    std::vector<int32_t> prompt(1280);
    for (auto& t : prompt) t = tok_dist(rng);

    Inkling2Session exact_sess(cfg);
    Inkling2Session rot4_sess(cfg);

    // Turn-1 chunk 0 (intermediate): remaining_after > 0, want_readout = false must NOT seal.
    (void)forward_prefill(model, exact_sess, {prompt.data(), 512}, vf::precision::exact, false, 512, false);
    (void)forward_prefill(model, rot4_sess, {prompt.data(), 512}, vf::precision::k_inkling2_rot4_kv, false, 512, false);
    check(!rot4_sess.has_rot4_pages(), "intermediate Turn-1 prefill chunk must not seal pages");

    // Turn-1 chunk 1 (final): logits must match exact at 0 ULP, then remote pages seal immediately.
    const Array exact_t1 = forward_prefill(model, exact_sess, {prompt.data() + 512, 512}, vf::precision::exact, false, 0, true);
    const Array rot4_t1 = forward_prefill(model, rot4_sess, {prompt.data() + 512, 512}, vf::precision::k_inkling2_rot4_kv, false, 0, true);
    check(bits_equal(exact_t1, rot4_t1), "Turn-1 prefill logits must match Plan::EXACT at 0 ULP");
    check(rot4_sess.has_rot4_pages(), "final Turn-1 prefill chunk must seal eligible remote pages");

    size_t exact_global_bytes = 0;
    size_t rot4_global_bytes = 0;
    for (int cid = 0; cid < cfg.num_visits(); ++cid) {
        if (cfg.is_global_cache_slot(cid)) {
            exact_global_bytes += exact_sess.kv_slot(cid).global_pool.allocated_bytes();
            rot4_global_bytes += rot4_sess.kv_slot(cid).global_pool.allocated_bytes();
            check(!rot4_sess.kv_slot(cid).global_pool.raw_page(0).is_rot4(), "Page 0 must never seal");
            check(rot4_sess.kv_slot(cid).global_pool.raw_page(1).is_rot4(), "Page 1 must be sealed");
            check(rot4_sess.kv_slot(cid).global_pool.raw_page(2).is_rot4(), "Page 2 must be sealed");
            check(!rot4_sess.kv_slot(cid).global_pool.raw_page(3).is_rot4(), "tail Page 3 must remain BF16");
        }
    }
    check(rot4_global_bytes < exact_global_bytes, "sealing must drop allocated global KV bytes");

    // Savepoint pinning prevents sealing beyond min_pinned_position() - rel_extent.
    const uint64_t sp = rot4_sess.savepoint();
    check(rot4_sess.min_pinned_position() == 1024, "min_pinned_position must track active savepoint");
    const Array t2_follow = forward_prefill(
        model, rot4_sess, {prompt.data() + 1024, 256}, vf::precision::k_inkling2_rot4_kv, false, 0, true);
    mx::eval(t2_follow);
    check(mx::all(mx::isfinite(t2_follow)).item<bool>(), "Turn-2 follow-up prefill logits must be finite");
    for (int cid = 0; cid < cfg.num_visits(); ++cid) {
        if (cfg.is_global_cache_slot(cid)) {
            check(!rot4_sess.kv_slot(cid).global_pool.raw_page(3).is_rot4(),
                  "active savepoint must pin Page 3 from sealing");
        }
    }
    rot4_sess.rollback(sp);
    rot4_sess.commit(sp);
    check(rot4_sess.position() == 1024, "savepoint rollback must restore position");

    // DSpark W=1 verify, W=2 batch verify, W=2 batch decode, and precision::exact fallback safety.
    int32_t tok0 = tok_dist(rng);
    auto prop = forward_mtp_propose(model, rot4_sess, tok0, vf::precision::exact);
    std::vector<int32_t> verify_ids{tok0};
    verify_ids.insert(verify_ids.end(), prop.draft_tokens.begin(), prop.draft_tokens.end());
    auto v1 = forward_mtp_verify(model, rot4_sess, verify_ids, vf::precision::k_inkling2_rot4_kv);
    check(v1.kept_inputs >= 1, "DSpark W=1 verify over sealed rot4 must commit");

    // Representation-driven read under precision::exact fallback on a sealed session.
    {
        std::vector<Inkling2Session*> lanes{&rot4_sess};
        const int32_t next_tok = v1.emitted.back();
        const Array exact_fb = forward_decode_batch(model, lanes, {&next_tok, 1}, vf::precision::exact);
        mx::eval(exact_fb);
        check(mx::all(mx::isfinite(exact_fb)).item<bool>(),
              "precision::exact fallback on sealed rot4 session must remain finite");
    }

    // W=2 batch decode and W=2 DSpark verify over sealed rot4 sessions.
    Inkling2Session rot4_sess2(cfg);
    (void)forward_prefill(model, rot4_sess2, {prompt.data(), 1024}, vf::precision::k_inkling2_rot4_kv, false, 0, true);
    check(rot4_sess2.has_rot4_pages(), "second session must seal remote pages");
    {
        std::vector<Inkling2Session*> lanes{&rot4_sess, &rot4_sess2};
        const std::array<int32_t, 2> dtoks{tok_dist(rng), tok_dist(rng)};
        const Array b_logits = forward_decode_batch(model, lanes, dtoks, vf::precision::k_inkling2_rot4_kv);
        mx::eval(b_logits);
        check(mx::all(mx::isfinite(b_logits)).item<bool>(), "W=2 batched rot4 decode must be finite");
    }
    {
        const std::array<int32_t, 4> t_a{tok_dist(rng), tok_dist(rng), tok_dist(rng), tok_dist(rng)};
        const std::array<int32_t, 4> t_b{tok_dist(rng), tok_dist(rng), tok_dist(rng), tok_dist(rng)};
        const std::array<PrefillLane, 2> vlanes{{{&rot4_sess, t_a}, {&rot4_sess2, t_b}}};
        auto vres = forward_mtp_verify_batch(model, vlanes, vf::precision::k_inkling2_rot4_kv);
        check(vres.size() == 2 && vres[0].kept_inputs >= 1 && vres[1].kept_inputs >= 1,
              "W=2 DSpark batch verify over sealed rot4 must succeed");
    }

    // Defensive unseal via truncate() when restoring inside a sealed page boundary.
    const StepMark mark_mid = rot4_sess2.capture_step_mark(true);
    (void)forward_prefill(model, rot4_sess2, {prompt.data() + 1024, 256}, vf::precision::k_inkling2_rot4_kv, false, 0, true);
    for (int cid = 0; cid < cfg.num_visits(); ++cid) {
        if (cfg.is_global_cache_slot(cid)) {
            rot4_sess2.kv_slot(cid).global_pool.truncate(400, cfg.rel_extent);
            const auto& pool = rot4_sess2.kv_slot(cid).global_pool;
            check(!pool.has_rot4_pages(), "truncating into Page 1 must unseal Page 1 back to BF16");
            check(pool.rot4_chunks().empty(), "compaction must release all empty rot4 chunks");
        }
    }
    (void)mark_mid;
    std::cout << "PASS: rot4_kv_lifecycle_dspark_rollback_and_multiturn\n";
}

void test_mtp_fold_chunked_zero_ulp() {
    struct Case {
        int vocab;
        int hidden;
        int rank;
        uint32_t seed;
    };
    const std::array<Case, 5> cases = {{
        {512, 256, 64, 7640},
        {8192, 256, 64, 7641},
        {8193, 256, 64, 7642},
        {16500, 256, 64, 7643},
        {16500, 2304, 256, 7644},
    }};
    for (const auto& c : cases) {
        std::mt19937 rng(c.seed);
        Array u = rand_bf16({c.vocab, c.hidden}, rng, 0.5f);
        Array w = rand_bf16({c.hidden, c.rank}, rng, 0.5f);
        Array b = rand_bf16({c.hidden}, rng, 0.5f);
        mx::eval({u, w, b});

        Array u_f32 = mx::astype(u, mx::float32);
        Array w_f32 = mx::astype(w, mx::float32);
        Array b_f32 = mx::astype(b, mx::float32);
        Array ref_w = mx::astype(mx::matmul(u_f32, w_f32), mx::bfloat16);
        Array ref_b = mx::matmul(u_f32, b_f32);
        mx::eval({ref_w, ref_b});
        u_f32 = Array(0.0f);
        w_f32 = Array(0.0f);
        b_f32 = Array(0.0f);
        mx::synchronize();
        mx::clear_cache();

        auto [got_w, got_b] = fold_mtp_readout(u, w, b, kMtpFoldChunkRows);
        check(got_w.shape() == mx::Shape{c.vocab, c.rank} && got_w.dtype() == mx::bfloat16,
              "fold_mtp_readout fold_w shape or dtype mismatch");
        check(got_b.shape() == mx::Shape{c.vocab} && got_b.dtype() == mx::float32,
              "fold_mtp_readout fold_b shape or dtype mismatch");
        check(bits_equal(ref_w, got_w),
              "fold_mtp_readout fold_w must match unchunked matmul at 0 ULP");
        check(bits_equal(ref_b, got_b),
              "fold_mtp_readout fold_b must match unchunked matmul at 0 ULP");
    }
    std::cout << "PASS: mtp_fold_chunked_zero_ulp\n";
}

// Lossless rejection-sampling DSpark GPU suite for Inkling-2 (W = 1..4).
void test_dspark_sampled_rejection_gpu_suite() {
    const Inkling2Config cfg = Inkling2Config::mini_synthetic();
    const Inkling2Model model = build_synthetic_model(cfg, 8720);
    const int V = cfg.unpadded_vocab_size;

    auto make_prefilled = [&](const std::vector<int32_t>& prompt) {
        Inkling2Session sess(cfg);
        (void)forward_prefill(model, sess, prompt, vf::precision::exact);
        return sess;
    };
    auto make_params = [](uint64_t seed, uint64_t abs_pos, float temp, float top_p, uint32_t top_k) {
        vf::sampling::Params p{};
        p.seed = seed;
        p.abs_pos = abs_pos;
        p.temperature = temp;
        p.top_p_q20 = static_cast<uint32_t>(std::lround(top_p * static_cast<float>(vf::sampling::top_p_one)));
        p.top_k = top_k;
        p.flags = 0;
        p.presence_penalty = 0.0f;
        return p;
    };

    // 1. W=1 vs W=2..4 bit-exact parity for sampled propose + verify + post-verify decode.
    for (int width : {2, 3, 4}) {
        std::vector<Inkling2Session> batch_s;
        std::vector<Inkling2Session> single_s;
        std::vector<int32_t> anchors(static_cast<size_t>(width));
        std::vector<vf::sampling::Params> params(static_cast<size_t>(width));
        batch_s.reserve(static_cast<size_t>(width));
        single_s.reserve(static_cast<size_t>(width));
        for (int i = 0; i < width; ++i) {
            std::vector<int32_t> prompt;
            const int plen = 7 + i * 3;
            for (int t = 0; t < plen; ++t) {
                prompt.push_back((t * 5 + i * 3 + 1) % (V - 2));
            }
            batch_s.push_back(make_prefilled(prompt));
            single_s.push_back(make_prefilled(prompt));
            anchors[static_cast<size_t>(i)] = (i * 7 + 3) % (V - 2);
            params[static_cast<size_t>(i)] = make_params(
                0x1000u + static_cast<uint64_t>(i * 997),
                static_cast<uint64_t>(plen + 1),
                0.7f + 0.15f * static_cast<float>(i),
                0.85f + 0.03f * static_cast<float>(i),
                static_cast<uint32_t>(8 + i * 2));
        }

        std::vector<MtpProposeLane> planes(static_cast<size_t>(width));
        std::vector<MtpDraftResult> single_props(static_cast<size_t>(width));
        for (int i = 0; i < width; ++i) {
            planes[static_cast<size_t>(i)] = {
                &batch_s[static_cast<size_t>(i)], anchors[static_cast<size_t>(i)], 3,
                &params[static_cast<size_t>(i)]};
            single_props[static_cast<size_t>(i)] = forward_mtp_propose(
                model, single_s[static_cast<size_t>(i)], anchors[static_cast<size_t>(i)],
                vf::precision::exact, 3, &params[static_cast<size_t>(i)]);
        }
        auto batch_props = forward_mtp_propose_batch(model, planes, vf::precision::exact);
        for (int i = 0; i < width; ++i) {
            const auto& bp = batch_props[static_cast<size_t>(i)];
            const auto& sp = single_props[static_cast<size_t>(i)];
            check(bp.draft_tokens == sp.draft_tokens && bp.draft_tokens.size() == 3,
                  "sampled Inkling2 batch vs single draft_tokens mismatch");
            check(bp.draft_q_probs.size() == 3 && sp.draft_q_probs.size() == 3,
                  "sampled Inkling2 batch vs single draft_q_probs count mismatch");
            for (size_t r = 0; r < 3; ++r) {
                check(bits_equal(bp.draft_q_probs[r], sp.draft_q_probs[r]),
                      "sampled Inkling2 q_probs W=" + std::to_string(width) + " lane=" + std::to_string(i));
            }
        }

        std::vector<std::vector<int32_t>> lane_tokens(static_cast<size_t>(width));
        std::vector<MtpSampledVerifyLane> vlanes(static_cast<size_t>(width));
        std::vector<MtpVerifyResult> single_res(static_cast<size_t>(width));
        for (int i = 0; i < width; ++i) {
            lane_tokens[static_cast<size_t>(i)].push_back(anchors[static_cast<size_t>(i)]);
            for (int32_t dt : batch_props[static_cast<size_t>(i)].draft_tokens) {
                lane_tokens[static_cast<size_t>(i)].push_back(dt);
            }
            vlanes[static_cast<size_t>(i)] = {
                &batch_s[static_cast<size_t>(i)], lane_tokens[static_cast<size_t>(i)],
                batch_props[static_cast<size_t>(i)].draft_q_probs,
                params[static_cast<size_t>(i)], 4, {}};
            single_res[static_cast<size_t>(i)] = forward_mtp_verify_sampled(
                model, single_s[static_cast<size_t>(i)], lane_tokens[static_cast<size_t>(i)],
                single_props[static_cast<size_t>(i)].draft_q_probs,
                params[static_cast<size_t>(i)], 4, vf::precision::exact, {});
        }
        auto batch_res = forward_mtp_verify_sampled_batch(model, vlanes, vf::precision::exact);
        for (int i = 0; i < width; ++i) {
            const auto& br = batch_res[static_cast<size_t>(i)];
            const auto& sr = single_res[static_cast<size_t>(i)];
            check(!br.nonfinite && !sr.nonfinite && br.emitted == sr.emitted &&
                      br.accepted_drafts == sr.accepted_drafts && br.kept_inputs == sr.kept_inputs,
                  "sampled Inkling2 verify batch vs single mismatch");
            const int32_t next_tok = sr.emitted.back();
            std::vector<Inkling2Session*> bv{&batch_s[static_cast<size_t>(i)]};
            std::vector<Inkling2Session*> sv{&single_s[static_cast<size_t>(i)]};
            Array blg = forward_decode_batch(model, bv, {&next_tok, 1}, vf::precision::exact);
            Array slg = forward_decode_batch(model, sv, {&next_tok, 1}, vf::precision::exact);
            check(bits_equal(blg, slg),
                  "sampled Inkling2 post-verify decode mismatch W=" + std::to_string(width));
        }
    }

    // 2. Rollback parity across reject0, partial accept, full accept+bonus, stop truncation,
    //    max_emit truncation, unreached NaN short-circuit, active NaN atomic rollback, and non-exact plan rejection.
    {
        const std::vector<int32_t> prompt{1, 2, 3, 4, 5, 6, 7, 8, 9};
        const int32_t anchor = 4;
        Inkling2Session base = make_prefilled(prompt);
        const auto p0 = make_params(0x5555u, static_cast<uint64_t>(prompt.size() + 1), 0.9f, 0.95f, 16);
        auto prop = forward_mtp_propose(model, base, anchor, vf::precision::exact, 3, &p0);
        check(prop.draft_tokens.size() == 3 && prop.draft_q_probs.size() == 3,
              "sampled Inkling2 rollback test requires 3 drafts");

        std::vector<int32_t> verify_ids{anchor};
        for (int32_t dt : prop.draft_tokens) verify_ids.push_back(dt);

        auto check_rollback_case = [&](const char* label,
                                       const vf::sampling::Params& sp,
                                       int max_emit,
                                       std::span<const uint32_t> stops,
                                       const std::vector<Array>& qs) {
            Inkling2Session sv = make_prefilled(prompt);
            auto res = forward_mtp_verify_sampled(
                model, sv, verify_ids, qs, sp, max_emit, vf::precision::exact, stops);
            check(!res.nonfinite && res.kept_inputs == static_cast<int>(res.emitted.size()) &&
                      res.kept_inputs >= 1,
                  std::string(label) + ": invalid kept_inputs");
            Inkling2Session sref = make_prefilled(prompt);
            std::vector<Inkling2Session*> rv{&sref};
            for (int r = 0; r < res.kept_inputs; ++r) {
                (void)forward_decode_batch(model, rv, {&verify_ids[static_cast<size_t>(r)], 1},
                                           vf::precision::exact);
            }
            const int32_t next_tok = res.emitted.back();
            std::vector<Inkling2Session*> vv{&sv};
            Array lg_v = forward_decode_batch(model, vv, {&next_tok, 1}, vf::precision::exact);
            Array lg_r = forward_decode_batch(model, rv, {&next_tok, 1}, vf::precision::exact);
            check(bits_equal(lg_v, lg_r), std::string(label) + ": post-rollback decode mismatch");
            return res;
        };

        std::vector<float> zero_match(static_cast<size_t>(V), 0.0f);
        zero_match[(prop.draft_tokens[0] + 1) % V] = 1.0f;
        std::vector<Array> reject0_q{
            Array(zero_match.data(), {V}, mx::float32),
            prop.draft_q_probs[1], prop.draft_q_probs[2]};
        auto r0 = check_rollback_case("inkling2_reject0", p0, 4, {}, reject0_q);
        check(r0.accepted_drafts == 0 && r0.kept_inputs == 1, "expected accepted=0");

        std::vector<float> nan_q(static_cast<size_t>(V), std::numeric_limits<float>::quiet_NaN());
        std::vector<Array> unreached_nan_q{
            Array(zero_match.data(), {V}, mx::float32),
            prop.draft_q_probs[1],
            Array(nan_q.data(), {V}, mx::float32)};
        auto r_short = check_rollback_case("inkling2_prefix_short_circuit_nan", p0, 4, {}, unreached_nan_q);
        check(r_short.accepted_drafts == 0 && r_short.emitted == r0.emitted,
              "unreached NaN row must be ignored after earlier rejection");

        const auto p_full = make_params(0x5555u, static_cast<uint64_t>(prompt.size() + 1), 0.9f, 1.0f, 0);
        std::vector<float> tiny_q(static_cast<size_t>(V), 1e-12f);
        std::vector<Array> all_acc_q{
            Array(tiny_q.data(), {V}, mx::float32),
            Array(tiny_q.data(), {V}, mx::float32),
            Array(tiny_q.data(), {V}, mx::float32)};
        auto r_all = check_rollback_case("inkling2_full_accept_bonus", p_full, 4, {}, all_acc_q);
        check(r_all.accepted_drafts == 3 && r_all.kept_inputs == 4, "expected full accept + bonus");

        std::vector<Array> partial_q{
            Array(tiny_q.data(), {V}, mx::float32),
            Array(zero_match.data(), {V}, mx::float32),
            prop.draft_q_probs[2]};
        auto r_part = check_rollback_case("inkling2_partial_accept", p_full, 4, {}, partial_q);
        check(r_part.accepted_drafts == 1 && r_part.kept_inputs == 2, "expected accepted=1");

        const std::array<uint32_t, 1> stop_r1{static_cast<uint32_t>(prop.draft_tokens[1])};
        auto r_stop = check_rollback_case("inkling2_stop_trunc_r1", p_full, 4, stop_r1, all_acc_q);
        check(r_stop.kept_inputs == 2 && r_stop.emitted.size() == 2, "expected stop truncation at 2");

        auto r_max = check_rollback_case("inkling2_max_emit_2", p_full, 2, {}, all_acc_q);
        check(r_max.kept_inputs == 2 && r_max.emitted.size() == 2, "expected max_emit truncation at 2");

        // Active NaN row atomic rollback for single-lane and W=3 batch.
        std::vector<Array> active_nan_q{
            Array(nan_q.data(), {V}, mx::float32),
            prop.draft_q_probs[1], prop.draft_q_probs[2]};
        {
            Inkling2Session sn = make_prefilled(prompt);
            Inkling2Session sclean = make_prefilled(prompt);
            auto rn = forward_mtp_verify_sampled(
                model, sn, verify_ids, active_nan_q, p0, 4, vf::precision::exact, {});
            check(rn.nonfinite && rn.emitted.empty() && rn.kept_inputs == 0,
                  "active NaN row must report nonfinite and empty emission");
            check(sn.position() == sclean.position(), "single-lane nonfinite must restore position");
            std::vector<Inkling2Session*> vn{&sn}, vc{&sclean};
            Array ln = forward_decode_batch(model, vn, {&anchor, 1}, vf::precision::exact);
            Array lc = forward_decode_batch(model, vc, {&anchor, 1}, vf::precision::exact);
            check(bits_equal(ln, lc), "single-lane nonfinite atomic rollback mismatch");
        }
        {
            std::vector<Inkling2Session> cs, clean;
            cs.reserve(3);
            clean.reserve(3);
            for (int i = 0; i < 3; ++i) {
                cs.push_back(make_prefilled(prompt));
                clean.push_back(make_prefilled(prompt));
            }
            std::array<MtpSampledVerifyLane, 3> clanes{{
                {&cs[0], verify_ids, prop.draft_q_probs, p0, 4, {}},
                {&cs[1], verify_ids, active_nan_q, p0, 4, {}},
                {&cs[2], verify_ids, prop.draft_q_probs, p0, 4, {}},
            }};
            auto cres = forward_mtp_verify_sampled_batch(model, clanes, vf::precision::exact);
            check(cres[1].nonfinite && cres[0].emitted.empty() && cres[1].emitted.empty() &&
                      cres[2].emitted.empty(),
                  "batch nonfinite must clear all lane emissions");
            for (int i = 0; i < 3; ++i) {
                check(cs[static_cast<size_t>(i)].position() == clean[static_cast<size_t>(i)].position(),
                      "batch nonfinite must restore every lane position");
                std::vector<Inkling2Session*> va{&cs[static_cast<size_t>(i)]};
                std::vector<Inkling2Session*> vb{&clean[static_cast<size_t>(i)]};
                Array la = forward_decode_batch(model, va, {&anchor, 1}, vf::precision::exact);
                Array lb = forward_decode_batch(model, vb, {&anchor, 1}, vf::precision::exact);
                check(bits_equal(la, lb), "batch nonfinite rollback mismatch lane " + std::to_string(i));
            }
        }

        // Non-exact plan rejection.
        {
            Inkling2Session sp = make_prefilled(prompt);
            bool rejected_single = false;
            try {
                (void)forward_mtp_verify_sampled(
                    model, sp, verify_ids, prop.draft_q_probs, p0, 4, vf::precision::c_verify_nax_sdpa, {});
            } catch (const std::invalid_argument&) {
                rejected_single = true;
            }
            check(rejected_single, "forward_mtp_verify_sampled must reject non-exact plan");

            MtpSampledVerifyLane lane{&sp, verify_ids, prop.draft_q_probs, p0, 4, {}};
            bool rejected_batch = false;
            try {
                (void)forward_mtp_verify_sampled_batch(
                    model, std::span<const MtpSampledVerifyLane>(&lane, 1), vf::precision::c_verify_nax_qmv);
            } catch (const std::invalid_argument&) {
                rejected_batch = true;
            }
            check(rejected_batch, "forward_mtp_verify_sampled_batch must reject non-exact plan");
        }
    }

    // 3. GPU chi-squared / TVD statistical equivalence and high-probability EOS 0-KL regression.
    {
        const std::vector<int32_t> prompt{1, 3, 5, 7, 9, 11};
        const int32_t anchor = 6;
        const auto base_p = make_params(1u, static_cast<uint64_t>(prompt.size() + 1), 0.85f, 0.9f, 4);

        Array lg0(0.0f);
        {
            Inkling2Session st = make_prefilled(prompt);
            std::vector<Inkling2Session*> sv{&st};
            lg0 = forward_decode_batch(model, sv, {&anchor, 1}, vf::precision::exact);
            mx::eval(lg0);
        }
        Array lg0_f32 = mx::astype(mx::reshape(lg0, {V}), mx::float32);
        mx::eval(lg0_f32);
        std::vector<float> p0_exact;
        check(vf::sampling::reference_distribution(
                  {lg0_f32.data<float>(), static_cast<size_t>(V)}, base_p, {}, {}, p0_exact),
              "reference_distribution p0 failed");

        std::vector<std::vector<float>> p1_given_y0(static_cast<size_t>(V));
        std::vector<Array> trunk_lg1(static_cast<size_t>(V), Array(0.0f));
        for (int y0 = 0; y0 < V; ++y0) {
            if (!(p0_exact[static_cast<size_t>(y0)] > 0.0f)) continue;
            Inkling2Session st = make_prefilled(prompt);
            std::vector<Inkling2Session*> sv{&st};
            (void)forward_decode_batch(model, sv, {&anchor, 1}, vf::precision::exact);
            const int32_t y0_i32 = y0;
            Array lg1 = forward_decode_batch(model, sv, {&y0_i32, 1}, vf::precision::exact);
            Array lg1_f32 = mx::astype(mx::reshape(lg1, {V}), mx::float32);
            mx::eval(lg1_f32);
            auto p1_params = base_p;
            p1_params.abs_pos += 1;
            check(vf::sampling::reference_distribution(
                      {lg1_f32.data<float>(), static_cast<size_t>(V)}, p1_params, {}, {},
                      p1_given_y0[static_cast<size_t>(y0)]),
                  "reference_distribution p1 failed");
            trunk_lg1[static_cast<size_t>(y0)] = mx::reshape(lg1_f32, {1, V});
        }

        const auto full_p = make_params(1u, static_cast<uint64_t>(prompt.size() + 1), 1.0f, 1.0f, 0);
        uint64_t e2e_accepted = 0;
        for (uint64_t seed = 1; seed <= 64; ++seed) {
            Inkling2Session sv = make_prefilled(prompt);
            auto sp = full_p;
            sp.seed = 0x777000u + seed;
            auto prop = forward_mtp_propose(model, sv, anchor, vf::precision::exact, 2, &sp);
            std::vector<int32_t> vids{anchor};
            for (int32_t dt : prop.draft_tokens) vids.push_back(dt);
            auto vr = forward_mtp_verify_sampled(
                model, sv, vids, prop.draft_q_probs, sp, 3, vf::precision::exact, {});
            e2e_accepted += static_cast<uint64_t>(vr.accepted_drafts);
        }
        check(e2e_accepted > 0, "expected positive accepted_drafts on synthetic Inkling2 DSpark");

        Inkling2Session s_base = make_prefilled(prompt);
        auto probe_prop = forward_mtp_propose(model, s_base, anchor, vf::precision::exact, 2, &full_p);
        check(probe_prop.draft_q_probs.size() == 2, "probe proposal needs 2 draft distributions");
        Array q0_host = mx::contiguous(probe_prop.draft_q_probs[0]);
        mx::eval(q0_host);
        std::vector<float> draft_lg0_vec(static_cast<size_t>(V), -1e9f);
        for (int i = 0; i < V; ++i) {
            const float qi = q0_host.data<float>()[i];
            const float q_logit = qi > 0.0f ? std::log(qi) : -20.0f;
            draft_lg0_vec[static_cast<size_t>(i)] = 0.5f * lg0_f32.data<float>()[i] + 0.5f * q_logit;
        }
        const Array draft_lg0(draft_lg0_vec.data(), {1, V}, mx::float32);
        const Array trunk_lg0 = mx::reshape(lg0_f32, {1, V});

        constexpr uint64_t N = 12000;
        constexpr uint64_t B = 400;
        std::vector<uint64_t> y0_counts(static_cast<size_t>(V), 0);
        std::vector<uint64_t> y01_counts(static_cast<size_t>(V * V), 0);
        uint64_t stat_accepted = 0;
        for (uint64_t start = 0; start < N; start += B) {
            const uint64_t cur = std::min(B, N - start);
            std::vector<vf::sampling::SampleDraftResult> d0s;
            d0s.reserve(cur);
            std::vector<Array> roots;
            roots.reserve(cur * 2);
            for (uint64_t b = 0; b < cur; ++b) {
                auto dp = base_p;
                dp.seed = 0x12340000ull + start + b;
                d0s.push_back(vf::sampling::sample_draft_probs(
                    draft_lg0, dp, {}, {}, vf::sampling::no_extra_seen, 0u));
                roots.push_back(d0s.back().readout);
                roots.push_back(d0s.back().q_probs);
            }
            mx::eval(roots);

            std::vector<Array> v0s;
            v0s.reserve(cur);
            for (uint64_t b = 0; b < cur; ++b) {
                const uint32_t* dw = d0s[b].readout.data<uint32_t>();
                check(dw[0] == 1u, "stat draft 0 failed");
                auto vp = base_p;
                vp.seed = 0x12340000ull + start + b;
                v0s.push_back(vf::sampling::rejection_verify_row0(
                    trunk_lg0, d0s[b].q_probs, dw[1], vp, {}, {}, vf::sampling::no_extra_seen, 0u));
            }
            mx::eval(v0s);

            std::vector<Array> y1s;
            y1s.reserve(cur);
            std::vector<uint32_t> y0_batch(cur);
            for (uint64_t b = 0; b < cur; ++b) {
                const uint32_t* vw = v0s[b].data<uint32_t>();
                check(vw[0] == 1u, "stat verify 0 failed");
                const uint32_t y0 = vw[2];
                y0_batch[b] = y0;
                y0_counts[y0]++;
                if (vw[1]) ++stat_accepted;
                auto p1 = base_p;
                p1.seed = 0x12340000ull + start + b;
                p1.abs_pos += 1;
                y1s.push_back(vf::sampling::sample_readout(trunk_lg1[y0], {&p1, 1}, {}));
            }
            mx::eval(y1s);
            for (uint64_t b = 0; b < cur; ++b) {
                const uint32_t* w1 = y1s[b].data<uint32_t>();
                check(w1[0] == 1u, "stat step 1 readout failed");
                y01_counts[static_cast<size_t>(y0_batch[b] * static_cast<uint32_t>(V) + w1[1])]++;
            }
        }
        check(stat_accepted > 0, "stat suite must have positive accepted drafts");

        auto check_chi2_tvd = [&](const char* label, const std::vector<uint64_t>& counts,
                                  const std::vector<float>& expected) {
            const uint64_t total = std::accumulate(counts.begin(), counts.end(), uint64_t{0});
            double l1 = 0.0;
            double chi2 = 0.0;
            double tail_obs = 0.0;
            double tail_exp = 0.0;
            int bins = 0;
            for (size_t i = 0; i < counts.size(); ++i) {
                const double p = static_cast<double>(expected[i]);
                if (p <= 0.0) {
                    check(counts[i] == 0, std::string(label) + ": illegal token emitted");
                    continue;
                }
                l1 += std::fabs(static_cast<double>(counts[i]) / static_cast<double>(total) - p);
                const double exp_c = p * static_cast<double>(total);
                if (exp_c >= 5.0) {
                    const double diff = static_cast<double>(counts[i]) - exp_c;
                    chi2 += (diff * diff) / exp_c;
                    ++bins;
                } else {
                    tail_obs += static_cast<double>(counts[i]);
                    tail_exp += exp_c;
                }
            }
            if (tail_exp >= 5.0) {
                const double diff = tail_obs - tail_exp;
                chi2 += (diff * diff) / tail_exp;
                ++bins;
            }
            const double tvd = 0.5 * l1;
            const int df = std::max(1, bins - 1);
            const double d = static_cast<double>(df);
            const double term = 1.0 - 2.0 / (9.0 * d) + 3.0902323 * std::sqrt(2.0 / (9.0 * d));
            const double limit = df == 1 ? 10.8276 : (df == 2 ? 13.8155 : d * term * term * term);
            check(tvd < 0.025, std::string(label) + ": TVD too large " + std::to_string(tvd));
            check(chi2 < limit, std::string(label) + ": chi2 " + std::to_string(chi2) +
                                    " exceeded p=0.001 limit " + std::to_string(limit));
        };

        check_chi2_tvd("inkling2_dspark_y0_marginal", y0_counts, p0_exact);
        std::vector<float> p01_exact(static_cast<size_t>(V * V), 0.0f);
        for (int a = 0; a < V; ++a) {
            if (!(p0_exact[static_cast<size_t>(a)] > 0.0f)) continue;
            for (int b = 0; b < V; ++b) {
                p01_exact[static_cast<size_t>(a * V + b)] =
                    p0_exact[static_cast<size_t>(a)] * p1_given_y0[static_cast<size_t>(a)][static_cast<size_t>(b)];
            }
        }
        check_chi2_tvd("inkling2_dspark_y01_joint", y01_counts, p01_exact);

        // High-probability stop_ids / EOS 0-KL marginal regression for W=1 and W=4.
        {
            const auto eos_base = make_params(1u, static_cast<uint64_t>(prompt.size() + 1), 1.0f, 1.0f, 0);
            std::vector<float> p0_eos;
            check(vf::sampling::reference_distribution(
                      {lg0_f32.data<float>(), static_cast<size_t>(V)}, eos_base, {}, {}, p0_eos),
                  "reference_distribution eos_base failed");
            Inkling2Session s_eos_probe = make_prefilled(prompt);
            auto eos_probe = forward_mtp_propose(
                model, s_eos_probe, anchor, vf::precision::exact, 2, &eos_base);
            Array q0_eos_arr = mx::contiguous(eos_probe.draft_q_probs[0]);
            mx::eval(q0_eos_arr);
            const float* q0_eos = q0_eos_arr.data<float>();

            std::vector<uint32_t> order(static_cast<size_t>(V));
            std::iota(order.begin(), order.end(), 0u);
            std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                return std::min(p0_eos[a], q0_eos[a]) > std::min(p0_eos[b], q0_eos[b]);
            });
            std::vector<uint32_t> stop_ids;
            double p_stop = 0.0;
            double q_stop = 0.0;
            for (uint32_t tok : order) {
                stop_ids.push_back(tok);
                p_stop += static_cast<double>(p0_eos[tok]);
                q_stop += static_cast<double>(q0_eos[tok]);
                if (p_stop >= 0.25) break;
            }
            check(p_stop >= 0.25 && p_stop <= 0.45 && q_stop >= 0.15,
                  "EOS regression requires high-probability stop set in both target and draft");
            auto is_stop = [&](uint32_t tok) {
                return std::find(stop_ids.begin(), stop_ids.end(), tok) != stop_ids.end();
            };
            auto filter_sampled_drafts = [&](const MtpDraftResult& prop, int limit,
                                             std::vector<int32_t>& verify_ids,
                                             std::vector<Array>& kept_q) {
                verify_ids.clear();
                kept_q.clear();
                verify_ids.push_back(anchor);
                int kept = 0;
                for (size_t idx = 0; idx < prop.draft_tokens.size() && idx < prop.draft_q_probs.size(); ++idx) {
                    if (kept >= limit) break;
                    const int32_t dt = prop.draft_tokens[idx];
                    verify_ids.push_back(dt);
                    kept_q.push_back(prop.draft_q_probs[idx]);
                    ++kept;
                    if (is_stop(static_cast<uint32_t>(dt))) break;
                }
                return kept;
            };
            auto check_eos_rate = [&](const char* label, uint64_t stop_emitted, uint64_t total) {
                const double rate = static_cast<double>(stop_emitted) / static_cast<double>(total);
                const double se = std::sqrt(p_stop * (1.0 - p_stop) / static_cast<double>(total));
                const double z = std::fabs(rate - p_stop) / se;
                check(z < 3.5, std::string(label) + ": EOS rate " + std::to_string(rate) +
                                   " diverged from p_stop " + std::to_string(p_stop) +
                                   " (z=" + std::to_string(z) + ")");
                check(rate > p_stop * p_stop + 0.08,
                      std::string(label) + ": EOS rate collapsed toward p_stop^2");
            };

            constexpr uint64_t N_W1 = 400;
            uint64_t w1_stop_drafted = 0;
            uint64_t w1_stop_emitted = 0;
            for (uint64_t s = 0; s < N_W1; ++s) {
                Inkling2Session sv = make_prefilled(prompt);
                auto sp = eos_base;
                sp.seed = 0xE0510000ull + s;
                auto prop = forward_mtp_propose(model, sv, anchor, vf::precision::exact, 3, &sp);
                std::vector<int32_t> vids;
                std::vector<Array> qs;
                const int kept = filter_sampled_drafts(prop, 3, vids, qs);
                if (!prop.draft_tokens.empty() && is_stop(static_cast<uint32_t>(prop.draft_tokens[0]))) {
                    check(kept == 1, "W=1 sampled stop draft at step 0 must be retained as final draft");
                    ++w1_stop_drafted;
                }
                auto vr = forward_mtp_verify_sampled(
                    model, sv, vids, qs, sp, 4, vf::precision::exact, stop_ids);
                check(!vr.nonfinite && !vr.emitted.empty(), "W=1 EOS verify emitted empty");
                if (is_stop(static_cast<uint32_t>(vr.emitted[0]))) {
                    check(vr.emitted.size() == 1, "W=1 EOS emission must truncate subsequent tokens");
                    ++w1_stop_emitted;
                }
            }
            check(w1_stop_drafted >= 30, "W=1 EOS regression did not draft enough stop tokens");
            check_eos_rate("inkling2_dspark_eos_w1", w1_stop_emitted, N_W1);

            constexpr uint64_t N_BATCHES = 100;
            uint64_t w4_stop_drafted = 0;
            uint64_t w4_stop_emitted = 0;
            bool checked_stop_parity = false;
            for (uint64_t b = 0; b < N_BATCHES; ++b) {
                std::vector<Inkling2Session> bs;
                bs.reserve(4);
                std::array<vf::sampling::Params, 4> sps{};
                std::vector<MtpProposeLane> planes(4);
                for (size_t i = 0; i < 4; ++i) {
                    bs.push_back(make_prefilled(prompt));
                    sps[i] = eos_base;
                    sps[i].seed = 0xE0540000ull + b * 4 + i;
                    planes[i] = {&bs[i], anchor, 3, &sps[i]};
                }
                auto props = forward_mtp_propose_batch(model, planes, vf::precision::exact);
                std::array<std::vector<int32_t>, 4> vids{};
                std::array<std::vector<Array>, 4> qs{};
                std::array<MtpSampledVerifyLane, 4> vlanes{};
                bool batch_has_stop_draft = false;
                for (size_t i = 0; i < 4; ++i) {
                    const int kept = filter_sampled_drafts(props[i], 3, vids[i], qs[i]);
                    if (!props[i].draft_tokens.empty() &&
                        is_stop(static_cast<uint32_t>(props[i].draft_tokens[0]))) {
                        check(kept == 1, "W=4 sampled stop draft at step 0 must be retained as final draft");
                        ++w4_stop_drafted;
                        batch_has_stop_draft = true;
                    }
                    vlanes[i] = {&bs[i], vids[i], qs[i], sps[i], 4, stop_ids};
                }
                auto cres = forward_mtp_verify_sampled_batch(model, vlanes, vf::precision::exact);
                for (size_t i = 0; i < 4; ++i) {
                    check(!cres[i].nonfinite && !cres[i].emitted.empty(), "W=4 EOS verify failed");
                    if (is_stop(static_cast<uint32_t>(cres[i].emitted[0]))) {
                        check(cres[i].emitted.size() == 1, "W=4 EOS emission must truncate subsequent tokens");
                        ++w4_stop_emitted;
                    }
                }
                if (batch_has_stop_draft && !checked_stop_parity) {
                    for (size_t i = 0; i < 4; ++i) {
                        Inkling2Session ss = make_prefilled(prompt);
                        auto sp_prop = forward_mtp_propose(
                            model, ss, anchor, vf::precision::exact, 3, &sps[i]);
                        std::vector<int32_t> svids;
                        std::vector<Array> sqs;
                        (void)filter_sampled_drafts(sp_prop, 3, svids, sqs);
                        auto sr = forward_mtp_verify_sampled(
                            model, ss, svids, sqs, sps[i], 4, vf::precision::exact, stop_ids);
                        check(cres[i].emitted == sr.emitted, "W=4 vs W=1 EOS emitted mismatch");
                    }
                    checked_stop_parity = true;
                }
            }
            check(w4_stop_drafted >= 30 && checked_stop_parity,
                  "W=4 EOS regression did not draft enough stop tokens");
            check_eos_rate("inkling2_dspark_eos_w4", w4_stop_emitted, N_BATCHES * 4);
        }
    }
    std::cout << "PASS: dspark_sampled_rejection_gpu_suite\n";
}

}  // namespace

int main(int argc, char** argv) {
    const mx::config::ScopedUpdate tf32(mx::config::ConfigDict{{"MLX_ENABLE_TF32", 0}});
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "narrow-decode" || mode == "narrow-draft") {
        test_narrowing_batch_builds_no_pipeline(mode == "narrow-draft");
        return 0;
    }
    if (mode == "--bench-verify-pipe") {
        const std::string csv_path = argc > 2 ? argv[2] : "";
        run_verify_pipe_stage1_bench(csv_path);
        return 0;
    }
    test_verify_pipe_zero_ulp_and_gates();
    test_paged_kv_single_pass_page_init();
    test_fold_mtp_readout_from_fd_zero_ulp();
    test_load_unembed_from_fd_tail_and_mtp_0ulp();
    test_load_unembed_from_fd_env_and_refusal_fallback();
    test_load_unembed_from_fd_peak_memory_guard();
    test_packed_unembed_projection_and_snapshot_identity();
    test_mxfp8_decode_union_mechanical_gates();
    test_nvfp4_decode_union_mechanical_gates();
    test_nvfp4_mxfp8_gather_qmm_parity();
    test_interleaved_swiglu_parity();
    test_sconv_static_and_dynamic_parity();
    test_looped_trunk_prefill_vs_decode();
    test_attention_rel_bias_sink_and_boundaries();
    test_swa_1040_wraparound_and_4096_paging_rollback();
    test_batch_w4_mtp_and_c_abi();
    test_sorted_indices_prefill_parity();
    test_w1_page_binding_in_trunk();
    test_nax_candidate_plan_without_nax_is_exact();
    test_verify_retains_exact_prefix_across_ring_and_page_boundaries();
    test_copy_drafts_match_single_row_decode();
    test_copy_rejection_across_ring_and_page_boundaries();
    test_copy_cap_by_position_and_width();
    test_copy_match_threshold_and_pause();
    test_copy_restore_past_the_history_window();
    test_copy_history_isolated_by_session_reset();
    test_rejects_tokens_outside_unpadded_vocab();
    test_turn_savepoint_restores_swa_after_wrap();
    test_chunked_prefill_exceeding_swa_slack_matches_decode();
    test_visit47_light_cone_pruning_and_unembed_skip();
    test_dspark_long_context_cap_and_explicit_disable();
    test_mtp_verify_batch_mixed_widths_and_parity();
    test_dense_linear_exact_9_to_32_zero_ulp();
    test_message_controller_scale_concat_bf16_zero_ulp();
    test_message_controller_strided_inputs();
    test_mtp_propose_batch_zero_ulp();
    test_multimodal_prefill_chunked_zero_ulp();
    test_snapshot_zerocopy_and_want_readout();
    test_fused_mixing_norm_sconv_zero_ulp();
    test_mc_rms_scale_concat_bf16_zero_ulp();
    test_mc_rms_scale_concat_and_moe_wsum_decode_zero_ulp();
    test_external_dflash2_and_copy_history_zero_ulp();
    test_mtp_prefill_tail_window_pruning_and_boundaries();
    test_mtp_fuse4_dual_kv_and_cross_pass_q_mechanical_gates();
    test_moe_fast_route_sort_mechanical_gates();
    test_moe_fast_route_mechanical_gates();
    test_cohort_mtp_spans_and_batch_mechanical_gates();
    test_mtp_fold_chunked_zero_ulp();
    test_rot4_kv_lifecycle_dspark_rollback_and_multiturn();
    test_dspark_sampled_rejection_gpu_suite();
    std::cout << "ALL INKLING2 NATIVE PARITY TESTS PASSED\n";
    return 0;
}
