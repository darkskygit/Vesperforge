// Build on Apple silicon with MLX_ROOT set.
// clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native -isystem "$MLX_ROOT/include" \
//   -isystem "$MLX_ROOT/include/metal_cpp" tests/native_dflash2.cpp \
//   -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o /tmp/native_dflash2

#include "dflash2.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace vf::dflash2;

void check(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

template <typename Fn>
void check_throws_invalid(Fn&& fn, const char* msg) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    if (!threw) {
        throw std::runtime_error(msg);
    }
}

template <typename Fn>
void expect_throws(Fn&& fn, const char* msg) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    if (!threw) {
        throw std::runtime_error(msg);
    }
}

vf::sampling::Params sampled(float temperature, uint64_t seed = 0, uint64_t abs_pos = 0) {
    return {seed, abs_pos, temperature, vf::sampling::top_p_one, 0, 0};
}

Array make_f32(const mx::Shape& shape, uint32_t seed, float amp = 0.25f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-amp, amp);
    const size_t n = mx::zeros(shape).size();
    std::vector<float> buf(n);
    for (float& v : buf) v = dist(rng);
    return Array(buf.data(), shape, mx::float32);
}

Array make_bf16(const mx::Shape& shape, uint32_t seed, float amp = 0.25f) {
    return mx::astype(make_f32(shape, seed, amp), mx::bfloat16);
}

Array make_pos_bf16(const mx::Shape& shape, uint32_t seed, float base = 0.9f, float span = 0.2f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(base, base + span);
    const size_t n = mx::zeros(shape).size();
    std::vector<float> buf(n);
    for (float& v : buf) v = dist(rng);
    return mx::astype(Array(buf.data(), shape, mx::float32), mx::bfloat16);
}

DFlash2Config make_synthetic_config(bool is_causal, int hidden_size, int num_q_heads,
                                    int num_kv_heads, int head_dim, int swa = 2048,
                                    int vocab = 128, int valid_vocab = 0, float softcap = 0.0f) {
    DFlash2Config cfg;
    cfg.num_hidden_layers = 5;
    cfg.block_size = 8;
    cfg.hidden_size = hidden_size;
    cfg.intermediate_size = hidden_size * 2;
    cfg.num_attention_heads = num_q_heads;
    cfg.num_key_value_heads = num_kv_heads;
    cfg.head_dim = head_dim;
    cfg.sliding_window = swa;
    cfg.conv_kernel_size = 2;
    cfg.conv_group_size = 16;
    cfg.selector_rank = 32;
    cfg.selector_top_k = 16;
    cfg.vocab_size = vocab;
    cfg.valid_vocab_size = valid_vocab;
    cfg.mask_token_id = 1;
    cfg.rope_theta = 10000000.0f;
    cfg.rms_norm_eps = 1e-6f;
    cfg.max_position_embeddings = 1048576;
    cfg.is_causal = is_causal;
    cfg.final_logit_softcapping = softcap;
    cfg.target_layer_ids = {2, 6, 10, 14, 18};
    cfg.tap_adapter = is_causal ? TapAdapter::NextLayerHcAttnMixed : TapAdapter::SingleStreamPostLayer;
    cfg.validate();
    return cfg;
}

std::unordered_map<std::string, Array> make_81_tensors(const DFlash2Config& cfg, uint32_t seed) {
    std::unordered_map<std::string, Array> t;
    const int D = cfg.hidden_size;
    const int I = cfg.intermediate_size;
    t.emplace("fc.weight", make_bf16({D, cfg.tap_in_dim()}, seed + 1, 0.12f));
    t.emplace("hidden_norm.weight", make_pos_bf16({D}, seed + 2));
    t.emplace("norm.weight", make_pos_bf16({D}, seed + 3));
    t.emplace("candidate_selector.hidden_projection.weight", make_bf16({cfg.selector_rank, D}, seed + 4, 0.15f));
    t.emplace("candidate_selector.predecessor_codebook", make_bf16({cfg.vocab_size, cfg.selector_rank}, seed + 5, 0.2f));
    t.emplace("candidate_selector.successor_codebook", make_bf16({cfg.vocab_size, cfg.selector_rank}, seed + 6, 0.2f));
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        const uint32_t sb = seed + 100u * static_cast<uint32_t>(l + 1);
        t.emplace(p + "input_layernorm.weight", make_pos_bf16({D}, sb + 1));
        t.emplace(p + "attention_conv.base_kernel", make_bf16({2, cfg.conv_kernel_size, D}, sb + 2, 0.2f));
        t.emplace(p + "attention_conv.kernel_projection.weight", make_bf16({cfg.conv_proj_dim(), D}, sb + 3, 0.15f));
        t.emplace(p + "self_attn.q_proj.weight", make_bf16({cfg.q_dim(), D}, sb + 4, 0.15f));
        t.emplace(p + "self_attn.k_proj.weight", make_bf16({cfg.kv_dim(), D}, sb + 5, 0.15f));
        t.emplace(p + "self_attn.v_proj.weight", make_bf16({cfg.kv_dim(), D}, sb + 6, 0.15f));
        t.emplace(p + "self_attn.o_proj.weight", make_bf16({D, cfg.q_dim()}, sb + 7, 0.15f));
        t.emplace(p + "self_attn.q_norm.weight", make_pos_bf16({cfg.head_dim}, sb + 8));
        t.emplace(p + "self_attn.k_norm.weight", make_pos_bf16({cfg.head_dim}, sb + 9));
        t.emplace(p + "post_attention_layernorm.weight", make_pos_bf16({D}, sb + 10));
        t.emplace(p + "mlp_conv.base_kernel", make_bf16({2, cfg.conv_kernel_size, D}, sb + 11, 0.2f));
        t.emplace(p + "mlp_conv.kernel_projection.weight", make_bf16({cfg.conv_proj_dim(), D}, sb + 12, 0.15f));
        t.emplace(p + "mlp.gate_proj.weight", make_bf16({I, D}, sb + 13, 0.12f));
        t.emplace(p + "mlp.up_proj.weight", make_bf16({I, D}, sb + 14, 0.12f));
        t.emplace(p + "mlp.down_proj.weight", make_bf16({D, I}, sb + 15, 0.12f));
    }
    return t;
}

std::vector<double> to_f64_vec(const Array& arr) {
    Array f = mx::contiguous(arr.dtype() == mx::float32 ? arr : mx::astype(arr, mx::float32));
    mx::eval(f);
    const float* p = f.data<float>();
    std::vector<double> out(f.size());
    for (size_t i = 0; i < out.size(); ++i) out[i] = static_cast<double>(p[i]);
    return out;
}

void test_config_and_81_tensor_validation() {
    auto base = make_synthetic_config(false, 64, 4, 2, 32);
    auto tensors = make_81_tensors(base, 42);
    check(tensors.size() == 81, "expected exactly 81 tensors");

    auto model = DFlash2Model::load(base, tensors, DraftQuant::Bf16);
    check(model.weights.layers.size() == 5, "expected 5 layers");
    check(model.weights.resident_bytes() > 0, "resident bytes must be positive");

    // Reject missing tensor.
    {
        auto bad = tensors;
        bad.erase("layers.3.mlp_conv.base_kernel");
        check_throws_invalid([&] { DFlash2Weights::load(base, bad); },
                             "missing tensor must be rejected");
    }

    // Reject wrong shape.
    {
        auto bad = tensors;
        bad.at("layers.2.self_attn.q_proj.weight") = make_bf16({base.q_dim(), base.hidden_size - 16}, 99);
        check_throws_invalid([&] { DFlash2Weights::load(base, bad); },
                             "wrong shape must be rejected");
    }

    // Reject extra unexpected tensor.
    {
        auto bad = tensors;
        bad.emplace("embed_tokens.weight", make_bf16({base.vocab_size, base.hidden_size}, 7));
        check_throws_invalid([&] { DFlash2Weights::load(base, bad); },
                             "unexpected extra tensor must be rejected");
    }

    // Reject invalid DFlash2Config dimensions.
    {
        auto c = base; c.head_dim = 33;
        check_throws_invalid([&] { c.validate(); }, "odd head_dim must fail");
    }
    {
        auto c = base; c.conv_group_size = 24;
        check_throws_invalid([&] { c.validate(); }, "indivisible conv_group_size must fail");
    }
    {
        auto c = base; c.num_attention_heads = 5;
        check_throws_invalid([&] { c.validate(); }, "H_q % H_kv != 0 must fail");
    }
    {
        auto c = base; c.block_size = 1;
        check_throws_invalid([&] { c.validate(); }, "block_size < 2 must fail");
    }
    {
        auto c = base; c.target_layer_ids.clear();
        check_throws_invalid([&] { c.validate(); }, "empty target_layer_ids must fail");
    }

    std::cout << "[PASS] test_config_and_81_tensor_validation\n";
}

void test_grouped_dynamic_causal_conv_parity() {
    auto cfg = make_synthetic_config(false, 64, 4, 2, 32);
    const int B = cfg.block_size;
    const int D = cfg.hidden_size;
    const int G = cfg.conv_groups();
    const int CGS = cfg.conv_group_size;

    Array x_in = make_bf16({B, D}, 101, 0.25f);
    Array u = make_bf16({B, D}, 102, 0.25f);
    Array y_sub = make_bf16({B, D}, 103, 0.25f);
    Array base_k = make_bf16({2, 2, D}, 104, 0.25f);
    Array kproj = make_bf16({cfg.conv_proj_dim(), D}, 105, 0.15f);

    Array delta = grouped_conv_delta(u, kproj, cfg);
    Array u_tilde = grouped_conv_apply(u, base_k, delta, 0, cfg);
    Array x_next = grouped_conv_apply(y_sub, base_k, delta, 1, cfg, x_in);

    auto u_f64 = to_f64_vec(u);
    auto x_f64 = to_f64_vec(x_in);
    auto y_f64 = to_f64_vec(y_sub);
    auto base_f64 = to_f64_vec(base_k);
    auto kproj_f64 = to_f64_vec(kproj);
    auto u_out_f64 = to_f64_vec(u_tilde);
    auto x_next_f64 = to_f64_vec(x_next);

    // FP64 reference for delta[B, 2, 2, G]
    std::vector<double> delta_ref(static_cast<size_t>(B) * 4u * static_cast<size_t>(G), 0.0);
    for (int t = 0; t < B; ++t) {
        for (int row = 0; row < 4 * G; ++row) {
            double acc = 0.0;
            for (int d = 0; d < D; ++d) {
                acc += u_f64[static_cast<size_t>(t) * D + d] * kproj_f64[static_cast<size_t>(row) * D + d];
            }
            delta_ref[static_cast<size_t>(t) * 4u * G + row] = acc;
        }
    }

    double max_err_prep = 0.0;
    double max_err_fin = 0.0;
    for (int t = 0; t < B; ++t) {
        for (int d = 0; d < D; ++d) {
            const int g = d / CGS;
            auto apply_ref = [&](int branch, const std::vector<double>& inp) {
                const double w0 = base_f64[(branch * 2 + 0) * D + d] +
                                  delta_ref[((t * 2 + branch) * 2 + 0) * G + g];
                double acc = w0 * inp[static_cast<size_t>(t) * D + d];
                if (t > 0) {
                    const double w1 = base_f64[(branch * 2 + 1) * D + d] +
                                      delta_ref[((t * 2 + branch) * 2 + 1) * G + g];
                    acc += w1 * inp[static_cast<size_t>(t - 1) * D + d];
                }
                return acc;
            };
            const double ref_u = apply_ref(0, u_f64);
            const double ref_x = x_f64[static_cast<size_t>(t) * D + d] + apply_ref(1, y_f64);
            max_err_prep = std::max(max_err_prep, std::abs(u_out_f64[static_cast<size_t>(t) * D + d] - ref_u));
            max_err_fin = std::max(max_err_fin, std::abs(x_next_f64[static_cast<size_t>(t) * D + d] - ref_x));
        }
    }
    check(max_err_prep < 1e-3, "prepare grouped dynamic causal conv error >= 1e-3");
    check(max_err_fin < 1e-3, "finish grouped dynamic causal conv error >= 1e-3");

    // Verify asymmetric lag orientation explicitly on both GPU and CPU:
    // tap 0 acts on the current token x[t] (identity), tap 1 acts on lagged x[t - 1].
    std::vector<float> id_base(static_cast<size_t>(4 * D), 0.0f);
    std::vector<float> lag_base(static_cast<size_t>(4 * D), 0.0f);
    for (int b = 0; b < 2; ++b) {
        for (int d = 0; d < D; ++d) {
            id_base[static_cast<size_t>((b * 2 + 0) * D + d)] = 1.0f;
            lag_base[static_cast<size_t>((b * 2 + 1) * D + d)] = 1.0f;
        }
    }
    Array id_k = mx::astype(Array(id_base.data(), {2, 2, D}, mx::float32), mx::bfloat16);
    Array lag_k = mx::astype(Array(lag_base.data(), {2, 2, D}, mx::float32), mx::bfloat16);
    Array zero_delta = mx::zeros({B, 2, 2, G}, mx::float32);
    auto check_lag_orientation = [&]() {
        auto got_id = to_f64_vec(grouped_conv_apply(u, id_k, zero_delta, 0, cfg));
        auto got_lag = to_f64_vec(grouped_conv_apply(u, lag_k, zero_delta, 1, cfg));
        for (int t = 0; t < B; ++t) {
            for (int d = 0; d < D; ++d) {
                const size_t idx = static_cast<size_t>(t) * D + d;
                check(std::abs(got_id[idx] - u_f64[idx]) < 1e-6, "tap 0 must select current token x[t]");
                const double expect_lag = (t > 0) ? u_f64[static_cast<size_t>(t - 1) * D + d] : 0.0;
                check(std::abs(got_lag[idx] - expect_lag) < 1e-6, "tap 1 must select lagged token x[t - 1]");
            }
        }
    };
    check_lag_orientation();
    mx::Device prev_dev = mx::default_device();
    try {
        mx::set_default_device(mx::Device::cpu);
        check_lag_orientation();
        mx::set_default_device(prev_dev);
    } catch (...) {
        mx::set_default_device(prev_dev);
        throw;
    }
    std::cout << "[PASS] test_grouped_dynamic_causal_conv_parity (prep=" << max_err_prep
              << ", fin=" << max_err_fin << ")\n";
}

void test_rope_1m_precision() {
    const int rows = 4;
    const int heads = 2;
    const int head_dim = 128;
    const int half = head_dim / 2;
    const float theta = 10000000.0f;

    Array x = make_bf16({rows, heads, head_dim}, 201, 0.5f);
    const int32_t pos_vals[4] = {0, 2048, 1048500, 1048575};
    Array pos_arr(pos_vals, {rows}, mx::int32);

    const NeoXRoPE rope(theta, head_dim);
    Array rot = apply_neox_rope_precise(x, pos_arr, rope);
    auto check_rope = [&](const Array& got, double tol, const char* msg) {
        auto x_f64 = to_f64_vec(x);
        auto rot_f64 = to_f64_vec(got);
        double max_err = 0.0;
        for (int r = 0; r < rows; ++r) {
            const double p = static_cast<double>(pos_vals[r]);
            for (int h = 0; h < heads; ++h) {
                for (int i = 0; i < half; ++i) {
                    const double inv = 1.0 / std::pow(static_cast<double>(theta),
                                                      static_cast<double>(2 * i) / static_cast<double>(head_dim));
                    const double ang = p * inv;
                    const double c = std::cos(ang);
                    const double s = std::sin(ang);
                    const size_t base = (static_cast<size_t>(r) * heads + h) * head_dim;
                    const double x0 = x_f64[base + i];
                    const double x1 = x_f64[base + i + half];
                    const double r0 = x0 * c - x1 * s;
                    const double r1 = x0 * s + x1 * c;
                    max_err = std::max(max_err, std::abs(rot_f64[base + i] - r0));
                    max_err = std::max(max_err, std::abs(rot_f64[base + i + half] - r1));
                }
            }
        }
        check(max_err < tol, msg);
        return max_err;
    };
    double max_err = check_rope(rot, 3e-3, "1M NeoX RoPE BF16 error exceeded tolerance vs FP64 reference");

    mx::Device prev_dev = mx::default_device();
    double cpu_err = 0.0;
    try {
        mx::set_default_device(mx::Device::cpu);
        Array rot_cpu = apply_neox_rope_precise(x, pos_arr, rope);
        cpu_err = check_rope(rot_cpu, 3e-3, "CPU fallback 1M NeoX RoPE BF16 error exceeded tolerance");
        mx::set_default_device(prev_dev);
    } catch (...) {
        mx::set_default_device(prev_dev);
        throw;
    }
    std::cout << "[PASS] test_rope_1m_precision (max_err=" << max_err << ", cpu_err=" << cpu_err << ")\n";
}

void test_swa_2048_eviction_and_zero_rollback() {
    auto cfg = make_synthetic_config(false, 64, 4, 2, 32, 2048);
    auto tensors = make_81_tensors(cfg, 301);
    auto model = DFlash2Model::load(cfg, tensors, DraftQuant::Bf16);
    Array embed = make_bf16({cfg.vocab_size, cfg.hidden_size}, 302, 0.25f);
    Array lm_w = make_bf16({cfg.vocab_size, cfg.hidden_size}, 303, 0.25f);

    // 1) Partial rejection zero-rollback equivalence.
    auto s_a = model.create_state();
    auto s_b = model.create_state();
    Array tap0 = make_bf16({40, cfg.tap_in_dim()}, 304, 0.2f);
    model.commit_context(s_a, tap0, 0);
    model.commit_context(s_b, tap0, 0);
    check(s_a.committed_length() == 40, "committed_length mismatch");

    // Propose block on s_a (const), simulating rejection after 3 accepted tokens.
    auto prop1 = s_a.propose_block(model, 5u, embed, [&](const Array& h) {
        return mx::matmul(mx::astype(h, mx::float32), mx::transpose(mx::astype(lm_w, mx::float32)));
    });
    check(prop1.draft_tokens.size() == 7, "expected B-1 = 7 draft tokens");
    check(s_a.committed_length() == 40, "propose_block must not advance committed pointer");

    // Commit only the 3 accepted tokens on s_a, and directly on untouched s_b.
    Array tap_acc = make_bf16({3, cfg.tap_in_dim()}, 305, 0.2f);
    model.commit_context(s_a, tap_acc, 40);
    model.commit_context(s_b, tap_acc, 40);
    auto p_a = model.propose_block_with_weight(s_a, 7u, embed, lm_w);
    auto p_b = model.propose_block_with_weight(s_b, 7u, embed, lm_w);
    check(p_a.draft_tokens == p_b.draft_tokens, "zero-rollback state diverged from fresh state");

    // 2) Cross 2048 sliding window eviction:
    // Committing 2060 tokens must evict tokens < P - 2047 cleanly and produce identical
    // results to committing only the surviving window [2060 - 2047 .. 2059].
    auto s_full = model.create_state();
    auto s_win = model.create_state();
    Array tap_long = make_bf16({2060, cfg.tap_in_dim()}, 306, 0.2f);
    std::vector<Array> deferred;
    model.commit_context(s_full, tap_long, 0, &deferred);
    check(deferred.empty(), "long prefill must evaluate its ring before returning");

    Array tap_tail = mx::slice(tap_long, {13, 0}, {2060, cfg.tap_in_dim()});
    model.commit_context(s_win, tap_tail, 13);

    auto p_full = model.propose_block_with_weight(s_full, 9u, embed, lm_w);
    auto p_win = model.propose_block_with_weight(s_win, 9u, embed, lm_w);
    check(p_full.draft_tokens == p_win.draft_tokens,
          "SWA=2048 eviction did not match surviving window state");

    // Verify slot boundary: at P=2060, slot r=0 (q_pos=2060) drops k_pos=12 (diff=2048)
    // and keeps k_pos=13 (diff=2047).
    auto s_edge = model.create_state();
    Array tap_edge = mx::slice(tap_long, {12, 0}, {2060, cfg.tap_in_dim()});
    model.commit_context(s_edge, tap_edge, 12);
    auto p_edge = model.propose_block_with_weight(s_edge, 9u, embed, lm_w);
    check(p_edge.draft_tokens == p_win.draft_tokens,
          "SWA=2048 exact boundary (q_pos - k_pos == 2048) failed to mask oldest slot");

    std::cout << "[PASS] test_swa_2048_eviction_and_zero_rollback\n";
}

void test_causal_vs_bidirectional_and_qdim_mismatch() {
    // q_dim = 4 * 32 = 128 != hidden_size (64), plus smaller q_dim = 2 * 32 = 64 != 96.
    auto cfg_bidir = make_synthetic_config(false, 64, 4, 2, 32, 2048, 128);
    auto cfg_causal = make_synthetic_config(true, 96, 2, 1, 32, 2048, 128);
    check(cfg_bidir.q_dim() != cfg_bidir.hidden_size, "expected q_dim > hidden_size");
    check(cfg_causal.q_dim() != cfg_causal.hidden_size, "expected q_dim < hidden_size");

    // Test both with identical weights except is_causal flag to prove causal vs bidirectional differ.
    auto cfg_c_same = cfg_bidir;
    cfg_c_same.is_causal = true;
    auto tensors = make_81_tensors(cfg_bidir, 401);
    auto m_bidir = DFlash2Model::load(cfg_bidir, tensors, DraftQuant::Bf16);
    auto m_causal = DFlash2Model::load(cfg_c_same, tensors, DraftQuant::Bf16);
    Array embed = make_bf16({128, 64}, 402, 0.4f);
    Array lm_w = make_bf16({128, 64}, 403, 0.4f);

    auto sb = m_bidir.create_state();
    auto sc = m_causal.create_state();
    Array tap = make_bf16({12, cfg_bidir.tap_in_dim()}, 404, 0.3f);
    m_bidir.commit_context(sb, tap, 0);
    m_causal.commit_context(sc, tap, 0);

    auto pb = m_bidir.propose_block_with_weight(sb, 10u, embed, lm_w);
    auto pc = m_causal.propose_block_with_weight(sc, 10u, embed, lm_w);
    check(pb.draft_tokens.size() == 7 && pc.draft_tokens.size() == 7, "proposal length mismatch");
    check(pb.draft_tokens != pc.draft_tokens,
          "causal and bidirectional block masks unexpectedly produced identical drafts");

    // Verify q_dim < hidden_size config executes cleanly.
    auto t_q96 = make_81_tensors(cfg_causal, 405);
    auto m_q96 = DFlash2Model::load(cfg_causal, t_q96, DraftQuant::Bf16);
    auto sq = m_q96.create_state();
    m_q96.commit_context(sq, make_bf16({6, cfg_causal.tap_in_dim()}, 406, 0.25f), 0);
    auto pq = m_q96.propose_block_with_weight(sq, 3u, make_bf16({128, 96}, 407, 0.2f),
                                              make_bf16({128, 96}, 408, 0.2f));
    check(pq.draft_tokens.size() == 7, "q_dim < hidden_size proposal failed");

    // Independent 1-layer FP64 end-to-end parity check for both is_causal=true and is_causal=false
    // with q_dim != hidden_size and sliding-window eviction active.
    for (bool causal : {false, true}) {
        auto cfg1 = make_synthetic_config(causal, 64, 4, 2, 32, 6, 32);
        cfg1.num_hidden_layers = 1;
        cfg1.block_size = 4;
        cfg1.selector_top_k = 8;
        std::unordered_map<std::string, Array> t1;
        const int D = cfg1.hidden_size, I = cfg1.intermediate_size;
        t1.emplace("fc.weight", make_bf16({D, cfg1.tap_in_dim()}, 701, 0.12f));
        t1.emplace("hidden_norm.weight", make_pos_bf16({D}, 702));
        t1.emplace("norm.weight", make_pos_bf16({D}, 703));
        t1.emplace("candidate_selector.hidden_projection.weight", make_bf16({cfg1.selector_rank, D}, 704, 0.1f));
        t1.emplace("candidate_selector.predecessor_codebook", make_bf16({cfg1.vocab_size, cfg1.selector_rank}, 705, 0.15f));
        t1.emplace("candidate_selector.successor_codebook", make_bf16({cfg1.vocab_size, cfg1.selector_rank}, 706, 0.15f));
        const std::string p = "layers.0.";
        t1.emplace(p + "input_layernorm.weight", make_pos_bf16({D}, 707));
        t1.emplace(p + "attention_conv.base_kernel", make_bf16({2, 2, D}, 708, 0.15f));
        t1.emplace(p + "attention_conv.kernel_projection.weight", make_bf16({cfg1.conv_proj_dim(), D}, 709, 0.1f));
        t1.emplace(p + "self_attn.q_proj.weight", make_bf16({cfg1.q_dim(), D}, 710, 0.12f));
        t1.emplace(p + "self_attn.k_proj.weight", make_bf16({cfg1.kv_dim(), D}, 711, 0.12f));
        t1.emplace(p + "self_attn.v_proj.weight", make_bf16({cfg1.kv_dim(), D}, 712, 0.12f));
        t1.emplace(p + "self_attn.o_proj.weight", make_bf16({D, cfg1.q_dim()}, 713, 0.12f));
        t1.emplace(p + "self_attn.q_norm.weight", make_pos_bf16({cfg1.head_dim}, 714));
        t1.emplace(p + "self_attn.k_norm.weight", make_pos_bf16({cfg1.head_dim}, 715));
        t1.emplace(p + "post_attention_layernorm.weight", make_pos_bf16({D}, 716));
        t1.emplace(p + "mlp_conv.base_kernel", make_bf16({2, 2, D}, 717, 0.15f));
        t1.emplace(p + "mlp_conv.kernel_projection.weight", make_bf16({cfg1.conv_proj_dim(), D}, 718, 0.1f));
        t1.emplace(p + "mlp.gate_proj.weight", make_bf16({I, D}, 719, 0.1f));
        t1.emplace(p + "mlp.up_proj.weight", make_bf16({I, D}, 720, 0.1f));
        t1.emplace(p + "mlp.down_proj.weight", make_bf16({D, I}, 721, 0.1f));

        auto m1 = DFlash2Model::load(cfg1, t1, DraftQuant::Bf16);
        auto st1 = m1.create_state();
        Array emb1 = make_bf16({cfg1.vocab_size, D}, 722, 0.25f);
        Array lm1 = make_bf16({cfg1.vocab_size, D}, 723, 0.25f);
        Array tap1 = make_bf16({8, cfg1.tap_in_dim()}, 724, 0.25f);
        m1.commit_context(st1, tap1, 0);

        Array captured_h(0.0f);
        auto prop1 = m1.propose_block(st1, 2u, emb1, [&](const Array& h_prop) {
            captured_h = h_prop;
            return mx::matmul(mx::astype(h_prop, mx::float32), mx::transpose(mx::astype(lm1, mx::float32)));
        });

        // Compute FP64 reference for the full 1-layer forward on the GPU tensors.
        auto rms_row = [&](const std::vector<double>& row, const std::vector<double>& w, int dim) {
            double ss = 0.0;
            for (int i = 0; i < dim; ++i) ss += row[static_cast<size_t>(i)] * row[static_cast<size_t>(i)];
            const double inv = 1.0 / std::sqrt(ss / dim + static_cast<double>(cfg1.rms_norm_eps));
            std::vector<double> out(static_cast<size_t>(dim));
            for (int i = 0; i < dim; ++i) out[static_cast<size_t>(i)] = row[static_cast<size_t>(i)] * inv * w[static_cast<size_t>(i)];
            return out;
        };
        auto matvec = [](const std::vector<double>& x, const std::vector<double>& w, int out_d, int in_d) {
            std::vector<double> y(static_cast<size_t>(out_d), 0.0);
            for (int o = 0; o < out_d; ++o) {
                for (int i = 0; i < in_d; ++i) y[static_cast<size_t>(o)] += x[static_cast<size_t>(i)] * w[static_cast<size_t>(o) * in_d + i];
            }
            return y;
        };
        auto rope_vec = [&](std::vector<double>& v, int pos, int dh) {
            for (int i = 0; i < dh / 2; ++i) {
                const double inv = 1.0 / std::pow(static_cast<double>(cfg1.rope_theta), static_cast<double>(2 * i) / dh);
                const double c = std::cos(pos * inv), s = std::sin(pos * inv);
                const double a = v[static_cast<size_t>(i)], b = v[static_cast<size_t>(i + dh / 2)];
                v[static_cast<size_t>(i)] = a * c - b * s;
                v[static_cast<size_t>(i + dh / 2)] = a * s + b * c;
            }
        };

        auto tap_f = to_f64_vec(tap1);
        auto fc_f = to_f64_vec(t1.at("fc.weight"));
        auto hn_f = to_f64_vec(t1.at("hidden_norm.weight"));
        auto kp_f = to_f64_vec(t1.at(p + "self_attn.k_proj.weight"));
        auto vp_f = to_f64_vec(t1.at(p + "self_attn.v_proj.weight"));
        auto kn_f = to_f64_vec(t1.at(p + "self_attn.k_norm.weight"));
        const int H_q = cfg1.num_attention_heads, H_kv = cfg1.num_key_value_heads, d_h = cfg1.head_dim;
        std::vector<std::vector<std::vector<double>>> k_hist(8, std::vector<std::vector<double>>(H_kv)),
                                                      v_hist(8, std::vector<std::vector<double>>(H_kv));
        for (int pos = 0; pos < 8; ++pos) {
            std::vector<double> tr(tap_f.begin() + pos * cfg1.tap_in_dim(), tap_f.begin() + (pos + 1) * cfg1.tap_in_dim());
            auto hctx = rms_row(matvec(tr, fc_f, D, cfg1.tap_in_dim()), hn_f, D);
            auto kr = matvec(hctx, kp_f, cfg1.kv_dim(), D);
            auto vr = matvec(hctx, vp_f, cfg1.kv_dim(), D);
            for (int h = 0; h < H_kv; ++h) {
                std::vector<double> kh(kr.begin() + h * d_h, kr.begin() + (h + 1) * d_h);
                kh = rms_row(kh, kn_f, d_h);
                rope_vec(kh, pos, d_h);
                k_hist[static_cast<size_t>(pos)][static_cast<size_t>(h)] = std::move(kh);
                v_hist[static_cast<size_t>(pos)][static_cast<size_t>(h)] =
                    std::vector<double>(vr.begin() + h * d_h, vr.begin() + (h + 1) * d_h);
            }
        }

        const int B = cfg1.block_size, P = 8;
        auto emb_f = to_f64_vec(emb1);
        std::vector<std::vector<double>> x(static_cast<size_t>(B), std::vector<double>(D));
        for (int r = 0; r < B; ++r) {
            const int tid = (r == 0) ? 2 : cfg1.mask_token_id;
            std::copy(emb_f.begin() + tid * D, emb_f.begin() + (tid + 1) * D, x[static_cast<size_t>(r)].begin());
        }
        auto in_norm_f = to_f64_vec(t1.at(p + "input_layernorm.weight"));
        auto ab_f = to_f64_vec(t1.at(p + "attention_conv.base_kernel"));
        auto ak_f = to_f64_vec(t1.at(p + "attention_conv.kernel_projection.weight"));
        auto qp_f = to_f64_vec(t1.at(p + "self_attn.q_proj.weight"));
        auto op_f = to_f64_vec(t1.at(p + "self_attn.o_proj.weight"));
        auto qn_f = to_f64_vec(t1.at(p + "self_attn.q_norm.weight"));
        const int G = cfg1.conv_groups();
        std::vector<std::vector<double>> u_a(B), d_a(B), u_t(B);
        for (int r = 0; r < B; ++r) {
            u_a[r] = rms_row(x[r], in_norm_f, D);
            d_a[r] = matvec(u_a[r], ak_f, cfg1.conv_proj_dim(), D);
            u_t[r].assign(D, 0.0);
            for (int d = 0; d < D; ++d) {
                double w0 = ab_f[d] + d_a[r][d / cfg1.conv_group_size];
                double acc = w0 * u_a[r][d];
                if (r > 0) acc += (ab_f[D + d] + d_a[r][G + d / cfg1.conv_group_size]) * u_a[r - 1][d];
                u_t[r][d] = acc;
            }
        }
        std::vector<std::vector<std::vector<double>>> q_blk(B, std::vector<std::vector<double>>(H_q)),
                                                      k_blk(B, std::vector<std::vector<double>>(H_kv)),
                                                      v_blk(B, std::vector<std::vector<double>>(H_kv));
        for (int r = 0; r < B; ++r) {
            auto qr = matvec(u_t[r], qp_f, cfg1.q_dim(), D);
            auto kr = matvec(u_t[r], kp_f, cfg1.kv_dim(), D);
            auto vr = matvec(u_t[r], vp_f, cfg1.kv_dim(), D);
            for (int h = 0; h < H_q; ++h) {
                std::vector<double> qh(qr.begin() + h * d_h, qr.begin() + (h + 1) * d_h);
                qh = rms_row(qh, qn_f, d_h);
                rope_vec(qh, P + r, d_h);
                q_blk[r][h] = std::move(qh);
            }
            for (int h = 0; h < H_kv; ++h) {
                std::vector<double> kh(kr.begin() + h * d_h, kr.begin() + (h + 1) * d_h);
                kh = rms_row(kh, kn_f, d_h);
                rope_vec(kh, P + r, d_h);
                k_blk[r][h] = std::move(kh);
                v_blk[r][h] = std::vector<double>(vr.begin() + h * d_h, vr.begin() + (h + 1) * d_h);
            }
        }
        std::vector<std::vector<double>> y_a(B);
        for (int r = 0; r < B; ++r) {
            const int qp = P + r;
            std::vector<double> a_flat(cfg1.q_dim(), 0.0);
            for (int h = 0; h < H_q; ++h) {
                const int kvh = h / (H_q / H_kv);
                std::vector<double> logits_k(8 + B, -std::numeric_limits<double>::infinity());
                double mx_l = -std::numeric_limits<double>::infinity();
                for (int kp = 0; kp < 8 + B; ++kp) {
                    const bool ok = (qp - kp) < cfg1.sliding_window && (causal ? (kp <= qp) : (kp <= P + B - 1));
                    if (!ok) continue;
                    const auto& kv = (kp < 8) ? k_hist[kp][kvh] : k_blk[kp - 8][kvh];
                    double dot = 0.0;
                    for (int i = 0; i < d_h; ++i) dot += q_blk[r][h][i] * kv[i];
                    logits_k[kp] = dot / std::sqrt(static_cast<double>(d_h));
                    mx_l = std::max(mx_l, logits_k[kp]);
                }
                double sum_e = 0.0;
                for (int kp = 0; kp < 8 + B; ++kp) {
                    if (std::isfinite(logits_k[kp])) { logits_k[kp] = std::exp(logits_k[kp] - mx_l); sum_e += logits_k[kp]; }
                    else logits_k[kp] = 0.0;
                }
                for (int kp = 0; kp < 8 + B; ++kp) {
                    if (logits_k[kp] == 0.0) continue;
                    const double w_att = logits_k[kp] / sum_e;
                    const auto& vv = (kp < 8) ? v_hist[kp][kvh] : v_blk[kp - 8][kvh];
                    for (int i = 0; i < d_h; ++i) a_flat[h * d_h + i] += w_att * vv[i];
                }
            }
            y_a[r] = matvec(a_flat, op_f, D, cfg1.q_dim());
        }
        for (int r = 0; r < B; ++r) {
            for (int d = 0; d < D; ++d) {
                double acc = (ab_f[2 * D + d] + d_a[r][2 * G + d / cfg1.conv_group_size]) * y_a[r][d];
                if (r > 0) acc += (ab_f[3 * D + d] + d_a[r][3 * G + d / cfg1.conv_group_size]) * y_a[r - 1][d];
                x[r][d] += acc;
            }
        }
        auto post_n_f = to_f64_vec(t1.at(p + "post_attention_layernorm.weight"));
        auto mb_f = to_f64_vec(t1.at(p + "mlp_conv.base_kernel"));
        auto mk_f = to_f64_vec(t1.at(p + "mlp_conv.kernel_projection.weight"));
        auto gp_f = to_f64_vec(t1.at(p + "mlp.gate_proj.weight"));
        auto up_f = to_f64_vec(t1.at(p + "mlp.up_proj.weight"));
        auto dp_f = to_f64_vec(t1.at(p + "mlp.down_proj.weight"));
        std::vector<std::vector<double>> u_m(B), d_m(B), y_m(B);
        for (int r = 0; r < B; ++r) {
            u_m[r] = rms_row(x[r], post_n_f, D);
            d_m[r] = matvec(u_m[r], mk_f, cfg1.conv_proj_dim(), D);
            std::vector<double> m_in(D, 0.0);
            for (int d = 0; d < D; ++d) {
                double acc = (mb_f[d] + d_m[r][d / cfg1.conv_group_size]) * u_m[r][d];
                if (r > 0) acc += (mb_f[D + d] + d_m[r][G + d / cfg1.conv_group_size]) * u_m[r - 1][d];
                m_in[d] = acc;
            }
            auto gv = matvec(m_in, gp_f, I, D), uv = matvec(m_in, up_f, I, D);
            std::vector<double> act(I);
            for (int i = 0; i < I; ++i) act[i] = (gv[i] / (1.0 + std::exp(-gv[i]))) * uv[i];
            y_m[r] = matvec(act, dp_f, D, I);
        }
        for (int r = 0; r < B; ++r) {
            for (int d = 0; d < D; ++d) {
                double acc = (mb_f[2 * D + d] + d_m[r][2 * G + d / cfg1.conv_group_size]) * y_m[r][d];
                if (r > 0) acc += (mb_f[3 * D + d] + d_m[r][3 * G + d / cfg1.conv_group_size]) * y_m[r - 1][d];
                x[r][d] += acc;
            }
        }
        auto fn_f = to_f64_vec(t1.at("norm.weight"));
        auto got_h = to_f64_vec(captured_h);
        double max_h_err = 0.0, sq_err = 0.0, sq_ref = 0.0;
        for (int r = 1; r < B; ++r) {
            auto ref_h = rms_row(x[r], fn_f, D);
            for (int d = 0; d < D; ++d) {
                const double g = got_h[(r - 1) * D + d], rf = ref_h[d];
                max_h_err = std::max(max_h_err, std::abs(g - rf));
                sq_err += (g - rf) * (g - rf);
                sq_ref += rf * rf;
            }
        }
        const double rel_l2 = std::sqrt(sq_err / sq_ref);
        std::cout << "  [1-layer causal=" << causal << "] max_h_err=" << max_h_err
                  << " rel_l2=" << rel_l2 << "\n";
        check(max_h_err < 3e-2 && rel_l2 < 6e-3,
              "1-layer FP64 end-to-end parity exceeded BF16 tolerance");
    }

    std::cout << "[PASS] test_causal_vs_bidirectional_and_qdim_mismatch\n";
}

void test_candidate_selector_greedy_and_keyed_gumbel() {
    const int V = 32;
    const int valid_V = 28;
    const float cap = 30.0f;
    auto cfg = make_synthetic_config(false, 64, 4, 2, 32, 2048, V, valid_V, cap);
    auto tensors = make_81_tensors(cfg, 501);
    auto model = DFlash2Model::load(cfg, tensors, DraftQuant::Bf16);

    const int steps = cfg.block_size - 1;
    const int K = cfg.selector_top_k;
    Array h_prop = make_bf16({steps, cfg.hidden_size}, 502, 0.3f);

    // Include out-of-valid-vocab token IDs (29, 30) with huge logits to test valid_vocab_size mask.
    std::vector<int32_t> cids(static_cast<size_t>(steps) * K);
    std::vector<float> clogits(static_cast<size_t>(steps) * K);
    std::mt19937 rng(503);
    std::uniform_real_distribution<float> udist(-2.0f, 2.0f);
    for (int e = 0; e < steps; ++e) {
        for (int j = 0; j < K; ++j) {
            if (j == 0) {
                cids[static_cast<size_t>(e) * K + j] = 29;
                clogits[static_cast<size_t>(e) * K + j] = 999.0f;
            } else {
                cids[static_cast<size_t>(e) * K + j] = (e * 3 + j) % valid_V;
                clogits[static_cast<size_t>(e) * K + j] = udist(rng);
            }
        }
    }
    Array cand_ids(cids.data(), {steps, K}, mx::int32);
    Array cand_logits(clogits.data(), {steps, K}, mx::float32);

    const uint32_t anchor = 4u;
    auto prop = select_candidates(h_prop, cand_ids, cand_logits, anchor, cfg, model.weights);

    // Exact FP64 reference check.
    auto h_f64 = to_f64_vec(h_prop);
    auto hp_f64 = to_f64_vec(model.weights.selector_hidden_proj);
    auto a_f64 = to_f64_vec(model.weights.predecessor_codebook);
    auto b_f64 = to_f64_vec(model.weights.successor_codebook);

    uint32_t prev = anchor;
    for (int e = 0; e < steps; ++e) {
        std::vector<double> g(static_cast<size_t>(cfg.selector_rank), 0.0);
        for (int r = 0; r < cfg.selector_rank; ++r) {
            for (int d = 0; d < cfg.hidden_size; ++d) {
                g[static_cast<size_t>(r)] += h_f64[static_cast<size_t>(e) * cfg.hidden_size + d] *
                                             hp_f64[static_cast<size_t>(r) * cfg.hidden_size + d];
            }
        }
        double best_s = -std::numeric_limits<double>::infinity();
        uint32_t best_id = 0;
        for (int j = 0; j < K; ++j) {
            const int32_t cid = cids[static_cast<size_t>(e) * K + j];
            if (cid < 0 || cid >= valid_V) continue;
            double dot = 0.0;
            for (int r = 0; r < cfg.selector_rank; ++r) {
                const double av = a_f64[static_cast<size_t>(prev) * cfg.selector_rank + r];
                const double bv = b_f64[static_cast<size_t>(cid) * cfg.selector_rank + r];
                dot += (av * g[static_cast<size_t>(r)]) * bv;
            }
            double s = static_cast<double>(clogits[static_cast<size_t>(e) * K + j]) + dot;
            s = static_cast<double>(cap) * std::tanh(s / static_cast<double>(cap));
            if (s > best_s) {
                best_s = s;
                best_id = static_cast<uint32_t>(cid);
            }
        }
        check(prop.draft_tokens[static_cast<size_t>(e)] == best_id,
              "greedy CandidateSelector mismatch vs FP64 reference");
        check(best_id < static_cast<uint32_t>(valid_V), "masked vocab token leaked through");
        prev = best_id;
    }

    // Sampled mode: keyed Gumbel-max over the candidates. With a zero selector projection the
    // score of a candidate is its logit, so each draw must equal the host reference draw of
    // `vf::sampling` bit for bit, and the draws over many seeds must follow softmax(logit / T).
    const float temp = 0.7f;
    auto zero_sel = make_81_tensors(cfg, 505);
    zero_sel.at("candidate_selector.hidden_projection.weight") =
        mx::zeros({cfg.selector_rank, cfg.hidden_size}, mx::bfloat16);
    auto plain = make_synthetic_config(false, 64, 4, 2, 32, 2048, V, valid_V, 0.0f);
    auto mzero = DFlash2Model::load(plain, zero_sel, DraftQuant::Bf16);
    std::vector<int32_t> mc_ids(static_cast<size_t>(steps) * K);
    std::vector<float> mc_logits(static_cast<size_t>(steps) * K);
    for (int e = 0; e < steps; ++e) {
        for (int j = 0; j < K; ++j) {
            mc_ids[static_cast<size_t>(e) * K + j] = (e * 5 + j) % valid_V;
            mc_logits[static_cast<size_t>(e) * K + j] = 0.35f * static_cast<float>((j * 7 + e) % 9) - 1.0f;
        }
    }
    Array mc_id_arr(mc_ids.data(), {steps, K}, mx::int32);
    Array mc_logit_arr(mc_logits.data(), {steps, K}, mx::float32);
    constexpr int kTrials = 4000;
    std::vector<int> counts(static_cast<size_t>(K), 0);
    for (int t = 0; t < kTrials; ++t) {
        const uint64_t seed = 1000ULL + static_cast<uint64_t>(t);
        const uint64_t abs_pos = 77ULL + static_cast<uint64_t>(t % 5);
        auto drawn = select_candidates(h_prop, mc_id_arr, mc_logit_arr, anchor, plain, mzero.weights,
                                       sampled(temp, seed, abs_pos));
        for (int e = 0; e < steps; ++e) {
            const float* row = mc_logits.data() + static_cast<size_t>(e) * K;
            const int32_t* row_ids = mc_ids.data() + static_cast<size_t>(e) * K;
            const float z_max = *std::max_element(row, row + K);
            int pick = -1;
            float best = 0.0f;
            for (int j = 0; j < K; ++j) {
                const float g = vf::sampling::gumbel_score(
                    row[j], z_max, temp, vf::sampling::uniform(seed, abs_pos + static_cast<uint64_t>(e),
                                                               static_cast<uint32_t>(row_ids[j])));
                if (pick < 0 || g > best || (g == best && row_ids[j] < row_ids[pick])) {
                    pick = j;
                    best = g;
                }
            }
            check(drawn.draft_tokens[static_cast<size_t>(e)] == static_cast<uint32_t>(row_ids[pick]),
                  "sampled CandidateSelector differs from the keyed Gumbel reference draw");
            if (e == 0) counts[static_cast<size_t>(pick)]++;
        }
    }
    double chi2 = 0.0, z_sum = 0.0;
    const float z0_max = *std::max_element(mc_logits.begin(), mc_logits.begin() + K);
    for (int j = 0; j < K; ++j) z_sum += std::exp((mc_logits[static_cast<size_t>(j)] - z0_max) / temp);
    for (int j = 0; j < K; ++j) {
        const double expected = kTrials * std::exp((mc_logits[static_cast<size_t>(j)] - z0_max) / temp) / z_sum;
        const double diff = counts[static_cast<size_t>(j)] - expected;
        chi2 += diff * diff / expected;
    }
    // df = 15, critical value at p = 0.001 is 37.697.
    check(chi2 < 37.697, "keyed Gumbel draws do not follow softmax(logit / T)");
    auto again = select_candidates(h_prop, mc_id_arr, mc_logit_arr, anchor, plain, mzero.weights, sampled(temp, 1000, 77));
    auto first = select_candidates(h_prop, mc_id_arr, mc_logit_arr, anchor, plain, mzero.weights, sampled(temp, 1000, 77));
    check(again.draft_tokens == first.draft_tokens, "sampled draft must be a pure function of (seed, abs_pos)");

    // Verify tie-breaking chooses the smallest token_id regardless of input order.
    {
        auto zero_t = make_81_tensors(cfg, 504);
        zero_t.at("candidate_selector.hidden_projection.weight") = mx::zeros({cfg.selector_rank, cfg.hidden_size}, mx::bfloat16);
        auto mz = DFlash2Model::load(cfg, zero_t, DraftQuant::Bf16);
        std::vector<int32_t> tie_ids(static_cast<size_t>(steps) * K, 10);
        std::vector<int32_t> tie_ids_rev(static_cast<size_t>(steps) * K, 10);
        std::vector<float> tie_logits(static_cast<size_t>(steps) * K, 1.5f);
        for (int e = 0; e < steps; ++e) {
            tie_ids[static_cast<size_t>(e) * K + 0] = 21;
            tie_ids[static_cast<size_t>(e) * K + 1] = 17;
            tie_ids_rev[static_cast<size_t>(e) * K + 0] = 17;
            tie_ids_rev[static_cast<size_t>(e) * K + 1] = 21;
            tie_logits[static_cast<size_t>(e) * K + 0] = 5.0f;
            tie_logits[static_cast<size_t>(e) * K + 1] = 5.0f;
        }
        auto tie_prop = select_candidates(h_prop, Array(tie_ids.data(), {steps, K}, mx::int32),
                                          Array(tie_logits.data(), {steps, K}, mx::float32),
                                          anchor, cfg, mz.weights);
        auto tie_prop_rev = select_candidates(h_prop, Array(tie_ids_rev.data(), {steps, K}, mx::int32),
                                              Array(tie_logits.data(), {steps, K}, mx::float32),
                                              anchor, cfg, mz.weights);
        for (uint32_t tok : tie_prop.draft_tokens) {
            check(tok == 17u, "tie-breaking must select smallest token_id");
        }
        check(tie_prop.draft_tokens == tie_prop_rev.draft_tokens,
              "tie-breaking must be independent of candidate order");
    }

    std::cout << "[PASS] test_candidate_selector_greedy_and_keyed_gumbel (chi2=" << chi2 << ")\n";
}

void test_quant_modes_bf16_q8_q4() {
    auto cfg = make_synthetic_config(false, 64, 4, 2, 32, 2048, 128);
    auto tensors = make_81_tensors(cfg, 601);
    Array embed = make_bf16({cfg.vocab_size, cfg.hidden_size}, 602, 0.25f);
    Array lm_w = make_bf16({cfg.vocab_size, cfg.hidden_size}, 603, 0.25f);
    Array tap = make_bf16({10, cfg.tap_in_dim()}, 604, 0.25f);

    size_t prev_bytes = std::numeric_limits<size_t>::max();
    for (DraftQuant q : {DraftQuant::Bf16, DraftQuant::Q8, DraftQuant::Q4}) {
        auto m = DFlash2Model::load(cfg, tensors, q);
        check(m.weights.predecessor_codebook.dtype() == mx::bfloat16, "codebook must stay BF16");
        check(m.weights.successor_codebook.dtype() == mx::bfloat16, "codebook must stay BF16");
        check(m.weights.selector_hidden_proj.dtype() == mx::bfloat16, "hidden_projection must stay BF16");
        check(m.weights.layers[0].attn_conv_base.dtype() == mx::bfloat16, "base_kernel must stay BF16");
        check(m.weights.layers[0].attn_conv_kproj.dtype() == mx::bfloat16, "kernel_projection must stay BF16");
        check(m.weights.layers[0].input_layernorm.dtype() == mx::bfloat16, "RMSNorm must stay BF16");
        const size_t bytes = m.weights.resident_bytes();
        check(bytes < prev_bytes, "quantization must strictly reduce resident_bytes from Bf16 -> Q8 -> Q4");
        prev_bytes = bytes;

        auto st = m.create_state();
        m.commit_context(st, tap, 0);
        auto prop = m.propose_block_with_weight(st, 12u, embed, lm_w);
        check(prop.draft_tokens.size() == 7, "quantized forward proposal length mismatch");
        for (uint32_t tok : prop.draft_tokens) {
            check(tok < static_cast<uint32_t>(cfg.vocab_size), "draft token out of vocab");
        }
    }
    std::cout << "[PASS] test_quant_modes_bf16_q8_q4\n";
}

void test_runtime_guards() {
    auto cfg = make_synthetic_config(false, 64, 4, 2, 32, 2048, 128);
    auto tensors = make_81_tensors(cfg, 701);
    auto m = DFlash2Model::load(cfg, tensors, DraftQuant::Bf16);
    const int steps = cfg.block_size - 1;
    const int K = cfg.selector_top_k;
    Array h_prop = make_bf16({steps, cfg.hidden_size}, 702, 0.25f);

    // 1) Negative and NaN temperature rejection.
    std::vector<int32_t> ids(static_cast<size_t>(steps) * K, 1);
    std::vector<float> logits(static_cast<size_t>(steps) * K, 1.0f);
    for (int e = 0; e < steps; ++e) {
        for (int j = 0; j < K; ++j) ids[static_cast<size_t>(e) * K + j] = j + 2;
    }
    Array id_arr(ids.data(), {steps, K}, mx::int32);
    Array logit_arr(logits.data(), {steps, K}, mx::float32);
    expect_throws([&] {
        select_candidates(h_prop, id_arr, logit_arr, 1u, cfg, m.weights, sampled(-0.1f));
    }, "negative temperature must throw");
    expect_throws([&] {
        select_candidates(h_prop, id_arr, logit_arr, 1u, cfg, m.weights, sampled(std::numeric_limits<float>::quiet_NaN()));
    }, "NaN temperature must throw");

    // 2) NaN candidate logits skipped, all-NaN throws.
    {
        auto nan_logits = logits;
        nan_logits[0] = std::numeric_limits<float>::quiet_NaN();
        auto prop = select_candidates(h_prop, id_arr, Array(nan_logits.data(), {steps, K}, mx::float32),
                                      1u, cfg, m.weights);
        check(prop.draft_tokens[0] != 2u, "NaN candidate logit must be skipped");

        std::vector<float> all_nan(static_cast<size_t>(steps) * K, std::numeric_limits<float>::quiet_NaN());
        expect_throws([&] {
            select_candidates(h_prop, id_arr, Array(all_nan.data(), {steps, K}, mx::float32),
                              1u, cfg, m.weights);
        }, "all-NaN candidates must throw");
    }

    // 3) Out-of-range cand_ids clipped safely and ignored when finite valid token exists.
    {
        auto bad_ids = ids;
        bad_ids[0] = -5;
        bad_ids[1] = cfg.vocab_size + 50;
        auto bad_logits = logits;
        bad_logits[0] = 999.0f;
        bad_logits[1] = 999.0f;
        auto prop = select_candidates(h_prop, Array(bad_ids.data(), {steps, K}, mx::int32),
                                      Array(bad_logits.data(), {steps, K}, mx::float32),
                                      1u, cfg, m.weights);
        check(prop.draft_tokens[0] >= 4u && prop.draft_tokens[0] < static_cast<uint32_t>(cfg.vocab_size),
              "out-of-range cand_ids must be safely ignored");

        std::vector<int32_t> all_bad(static_cast<size_t>(steps) * K, -3);
        expect_throws([&] {
            select_candidates(h_prop, Array(all_bad.data(), {steps, K}, mx::int32),
                              logit_arr, 1u, cfg, m.weights);
        }, "all out-of-range cand_ids must throw");
    }

    // 4) Non-monotonic and overlapping commit_context positions rejected.
    {
        auto st = m.create_state();
        Array tap3 = make_bf16({3, cfg.tap_in_dim()}, 703, 0.2f);
        std::vector<int> bad_mono = {0, 2, 1};
        expect_throws([&] {
            m.commit_context(st, tap3, bad_mono);
        }, "non-monotonic positions must throw");

        std::vector<int> ok_pos = {0, 1, 2};
        m.commit_context(st, tap3, ok_pos);
        std::vector<int> overlap_pos = {2, 3, 4};
        expect_throws([&] {
            m.commit_context(st, tap3, overlap_pos);
        }, "overlapping commit positions < state.next_pos must throw");
    }

    // 5) query_pos_override isolates future history keys (kp >= P).
    {
        Array tap4 = make_bf16({4, cfg.tap_in_dim()}, 704, 0.2f);
        Array embed = make_bf16({cfg.vocab_size, cfg.hidden_size}, 705, 0.2f);
        Array lm_w = make_bf16({cfg.vocab_size, cfg.hidden_size}, 706, 0.2f);
        auto st_prefix = m.create_state();
        m.commit_context(st_prefix, mx::slice(tap4, {0, 0}, {2, cfg.tap_in_dim()}), 0);
        auto st_full = m.create_state();
        m.commit_context(st_full, tap4, 0);

        auto lm_fn = [&](const Array& h) {
            return mx::matmul(mx::astype(h, mx::float32), mx::transpose(mx::astype(lm_w, mx::float32)));
        };
        auto p_pref = m.propose_block(st_prefix, 4u, embed, lm_fn, {}, 2);
        auto p_over = m.propose_block(st_full, 4u, embed, lm_fn, {}, 2);
        check(p_pref.draft_tokens == p_over.draft_tokens,
              "query_pos_override must isolate future history keys");

        Array bad_embed = make_bf16({cfg.vocab_size, cfg.hidden_size - 2}, 707, 0.2f);
        expect_throws([&] {
            m.propose_block(st_prefix, 4u, bad_embed, lm_fn);
        }, "bad embed_tokens shape must throw");
        expect_throws([&] {
            m.propose_block(st_prefix, 4u, embed, [&](const Array& h) {
                return mx::zeros({h.shape(0) - 1, cfg.vocab_size}, mx::float32);
            });
        }, "bad lm_head_fn rows must throw");
    }

    std::cout << "[PASS] test_runtime_guards\n";
}

bool arrays_bit_equal(const Array& a, const Array& b) {
    if (a.shape() != b.shape() || a.dtype() != b.dtype()) {
        return false;
    }
    Array ac = mx::contiguous(a);
    Array bc = mx::contiguous(b);
    mx::eval({ac, bc});
    mx::synchronize();
    return std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
}

struct ScopedEnv {
    std::string name;
    bool had_prev = false;
    std::string prev;

    ScopedEnv(const char* key, const char* val) : name(key) {
        if (const char* old = std::getenv(key)) {
            had_prev = true;
            prev = old;
        }
        setenv(name.c_str(), val, 1);
    }
    ~ScopedEnv() {
        if (had_prev) {
            setenv(name.c_str(), prev.c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;
};

struct ScopedDevice {
    mx::Device prev;
    explicit ScopedDevice(mx::Device dev) : prev(mx::default_device()) { mx::set_default_device(dev); }
    ~ScopedDevice() { mx::set_default_device(prev); }
    ScopedDevice(const ScopedDevice&) = delete;
    ScopedDevice& operator=(const ScopedDevice&) = delete;
};

Array slice_flat_offset4_bf16(const mx::Shape& shape, uint32_t seed, float amp = 0.25f) {
    const size_t n = mx::zeros(shape).size();
    Array flat = make_bf16({static_cast<int>(n + 4u)}, seed, amp);
    mx::eval(flat);
    Array view = mx::reshape(mx::slice(flat, {2}, {static_cast<int>(2u + n)}), shape);
    mx::eval(view);
    const auto addr = reinterpret_cast<uintptr_t>(view.data<mx::bfloat16_t>());
    check(view.flags().row_contiguous && view.offset() == 4u && (addr % 16u) == 4u,
          "1D sliced BF16 view must be row_contiguous with offset()==4u and uintptr_t%16u==4u");
    return view;
}

Array slice_flat_offset4_i32(const std::vector<int>& vals) {
    std::vector<int32_t> padded(vals.size() + 4u, -7);
    for (size_t i = 0; i < vals.size(); ++i) {
        padded[1u + i] = static_cast<int32_t>(vals[i]);
    }
    Array flat(padded.data(), {static_cast<int>(padded.size())}, mx::int32);
    mx::eval(flat);
    Array view = mx::slice(flat, {1}, {static_cast<int>(1u + vals.size())});
    mx::eval(view);
    const auto addr = reinterpret_cast<uintptr_t>(view.data<int32_t>());
    check(view.flags().row_contiguous && view.offset() == 4u && (addr % 16u) == 4u,
          "1D sliced int32 view must be row_contiguous with offset()==4u and uintptr_t%16u==4u");
    return view;
}

void test_attend_ring_swa_batch_and_propose_batch() {
    if (mx::default_device() != mx::Device::gpu) {
        std::cout << "[SKIP] test_attend_ring_swa_batch_and_propose_batch (non-GPU)\n";
        return;
    }

    // 1) Heterogeneous valid_count {0, 129, 1024, 2048} + 1D flat offset==4u + mx::eval,
    //    strict 0-ULP across W in {2, 3, 4}, row_tiled in {false, true}, causal in {false, true},
    //    and both 3D v_blk and 2D strided kv_raw.
    const std::array<int, 4> het_valid = {0, 129, 1024, 2048};
    const std::array<int, 4> het_wc = {0, 2000, 512, 17};
    const std::array<int, 4> het_P = {16, 4096, 8192, 20000};
    for (bool causal : {false, true}) {
        auto cfg = make_synthetic_config(causal, 64, 4, 2, 32, 2048, 128);
        cfg.num_hidden_layers = 2;
        const int L = cfg.num_hidden_layers;
        const int B = cfg.block_size;
        const int H_q = cfg.num_attention_heads;
        const int H_kv = cfg.num_key_value_heads;
        const int d_h = cfg.head_dim;

        for (int W : {2, 3, 4}) {
            const int WB = W * B;
            std::vector<DFlash2State> states;
            states.reserve(static_cast<size_t>(W));
            std::vector<const DFlash2State*> ptrs(static_cast<size_t>(W));
            std::vector<Array> rpos_list;
            std::vector<int> Ps(static_cast<size_t>(W));
            std::vector<int> hists(static_cast<size_t>(W));
            for (int w = 0; w < W; ++w) {
                states.emplace_back(cfg);
                auto& st = states.back();
                st.ring = slice_flat_offset4_bf16({L, 2, H_kv, st.ring_capacity, d_h},
                                                  8100u + static_cast<uint32_t>(w) * 19u);
                st.valid_count = het_valid[static_cast<size_t>(w)];
                st.write_cursor = het_wc[static_cast<size_t>(w)] % st.ring_capacity;
                st.next_pos = het_P[static_cast<size_t>(w)];
                const int hlen = std::min(st.valid_count, cfg.sliding_window);
                const int s0 = (st.write_cursor - hlen + st.ring_capacity) % st.ring_capacity;
                for (int i = 0; i < hlen; ++i) {
                    st.ring_positions[static_cast<size_t>((s0 + i) % st.ring_capacity)] = st.next_pos - hlen + i;
                }
                Ps[static_cast<size_t>(w)] = st.next_pos;
                hists[static_cast<size_t>(w)] = hlen;
                rpos_list.push_back(slice_flat_offset4_i32(st.ring_positions));
            }
            for (int w = 0; w < W; ++w) {
                ptrs[static_cast<size_t>(w)] = &states[static_cast<size_t>(w)];
            }

            Array q = slice_flat_offset4_bf16({WB, H_q, d_h}, 8201u + static_cast<uint32_t>(W));
            Array kb = slice_flat_offset4_bf16({WB, H_kv, d_h}, 8211u + static_cast<uint32_t>(W));
            Array vb3 = slice_flat_offset4_bf16({WB, H_kv, d_h}, 8221u + static_cast<uint32_t>(W));
            Array kv2 = slice_flat_offset4_bf16({WB, 2 * H_kv * d_h}, 8231u + static_cast<uint32_t>(W));

            for (bool row_tiled : {false, true}) {
                // 3D v_blk parity
                Array got3 = attend_ring_swa_batch(q, kb, vb3, ptrs, rpos_list, 1, Ps, hists, cfg, 0, 0, row_tiled);
                std::vector<Array> ref3_parts;
                for (int w = 0; w < W; ++w) {
                    const int r0 = w * B, r1 = r0 + B;
                    ref3_parts.push_back(attend_ring_swa(
                        mx::slice(q, {r0, 0, 0}, {r1, H_q, d_h}),
                        mx::slice(kb, {r0, 0, 0}, {r1, H_kv, d_h}),
                        mx::slice(vb3, {r0, 0, 0}, {r1, H_kv, d_h}),
                        states[static_cast<size_t>(w)], rpos_list[static_cast<size_t>(w)],
                        1, Ps[static_cast<size_t>(w)], hists[static_cast<size_t>(w)], cfg, 0, 0, row_tiled));
                }
                check(arrays_bit_equal(got3, mx::concatenate(std::move(ref3_parts), 0)),
                      "attend_ring_swa_batch 3D v_blk offset4 heterogenous valid_count failed 0-ULP");

                // 2D strided kv_raw parity
                Array got2 = attend_ring_swa_batch(q, kb, kv2, ptrs, rpos_list, 1, Ps, hists, cfg,
                                                   2 * H_kv * d_h, H_kv * d_h, row_tiled);
                std::vector<Array> ref2_parts;
                for (int w = 0; w < W; ++w) {
                    const int r0 = w * B, r1 = r0 + B;
                    ref2_parts.push_back(attend_ring_swa(
                        mx::slice(q, {r0, 0, 0}, {r1, H_q, d_h}),
                        mx::slice(kb, {r0, 0, 0}, {r1, H_kv, d_h}),
                        mx::slice(kv2, {r0, 0}, {r1, 2 * H_kv * d_h}),
                        states[static_cast<size_t>(w)], rpos_list[static_cast<size_t>(w)],
                        1, Ps[static_cast<size_t>(w)], hists[static_cast<size_t>(w)], cfg,
                        2 * H_kv * d_h, H_kv * d_h, row_tiled));
                }
                check(arrays_bit_equal(got2, mx::concatenate(std::move(ref2_parts), 0)),
                      "attend_ring_swa_batch 2D strided offset4 heterogenous valid_count failed 0-ULP");
            }
        }
    }

    // 2) Cross-lane qNaN / +/-Inf isolation on attend_ring_swa_batch (row_tiled false & true).
    {
        auto cfg = make_synthetic_config(false, 64, 4, 2, 32, 2048, 128);
        cfg.num_hidden_layers = 1;
        const int W = 4, B = cfg.block_size, H_q = cfg.num_attention_heads, H_kv = cfg.num_key_value_heads, d_h = cfg.head_dim;
        std::vector<DFlash2State> clean_states;
        std::vector<Array> rpos_list;
        std::vector<int> Ps(4), hists(4);
        for (int w = 0; w < W; ++w) {
            clean_states.emplace_back(cfg);
            auto& st = clean_states.back();
            st.ring = make_bf16({1, 2, H_kv, st.ring_capacity, d_h}, 8300u + static_cast<uint32_t>(w) * 13u);
            st.valid_count = het_valid[static_cast<size_t>(w)];
            st.write_cursor = het_wc[static_cast<size_t>(w)] % st.ring_capacity;
            st.next_pos = het_P[static_cast<size_t>(w)];
            const int hlen = std::min(st.valid_count, cfg.sliding_window);
            const int s0 = (st.write_cursor - hlen + st.ring_capacity) % st.ring_capacity;
            for (int i = 0; i < hlen; ++i) {
                st.ring_positions[static_cast<size_t>((s0 + i) % st.ring_capacity)] = st.next_pos - hlen + i;
            }
            Ps[static_cast<size_t>(w)] = st.next_pos;
            hists[static_cast<size_t>(w)] = hlen;
            rpos_list.emplace_back(st.ring_positions.data(), mx::Shape{st.ring_capacity}, mx::int32);
            mx::eval(rpos_list.back());
        }
        std::vector<DFlash2State> poison_states = clean_states;
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float pinf = std::numeric_limits<float>::infinity();
        const float ninf = -std::numeric_limits<float>::infinity();
        std::vector<float> pvals(static_cast<size_t>(2 * H_kv * clean_states[1].ring_capacity * d_h), qnan);
        for (size_t i = 0; i < pvals.size(); i += 3) pvals[i] = (i % 2 == 0) ? pinf : ninf;
        poison_states[1].ring = mx::astype(
            Array(pvals.data(), {1, 2, H_kv, clean_states[1].ring_capacity, d_h}, mx::float32), mx::bfloat16);
        mx::eval(poison_states[1].ring);

        Array q_clean = make_bf16({W * B, H_q, d_h}, 8401u);
        Array k_clean = make_bf16({W * B, H_kv, d_h}, 8402u);
        Array v_clean = make_bf16({W * B, H_kv, d_h}, 8403u);
        Array q_poison = mx::slice_update(
            q_clean, mx::full({B, H_q, d_h}, qnan, mx::bfloat16), {B, 0, 0}, {2 * B, H_q, d_h});
        Array k_poison = mx::slice_update(
            k_clean, mx::full({B, H_kv, d_h}, pinf, mx::bfloat16), {B, 0, 0}, {2 * B, H_kv, d_h});
        Array v_poison = mx::slice_update(
            v_clean, mx::full({B, H_kv, d_h}, ninf, mx::bfloat16), {B, 0, 0}, {2 * B, H_kv, d_h});
        mx::eval({q_clean, k_clean, v_clean, q_poison, k_poison, v_poison});

        std::array<const DFlash2State*, 4> clean_ptrs = {
            &clean_states[0], &clean_states[1], &clean_states[2], &clean_states[3]};
        std::array<const DFlash2State*, 4> poison_ptrs = {
            &poison_states[0], &poison_states[1], &poison_states[2], &poison_states[3]};
        for (bool row_tiled : {false, true}) {
            Array out_c = attend_ring_swa_batch(q_clean, k_clean, v_clean, clean_ptrs, rpos_list,
                                                0, Ps, hists, cfg, 0, 0, row_tiled);
            Array out_p = attend_ring_swa_batch(q_poison, k_poison, v_poison, poison_ptrs, rpos_list,
                                                0, Ps, hists, cfg, 0, 0, row_tiled);
            for (int w : {0, 2, 3}) {
                Array sl_c = mx::slice(out_c, {w * B, 0}, {(w + 1) * B, H_q * d_h});
                Array sl_p = mx::slice(out_p, {w * B, 0}, {(w + 1) * B, H_q * d_h});
                check(arrays_bit_equal(sl_c, sl_p),
                      "qNaN/Inf in lane 1 leaked into another lane in attend_ring_swa_batch");
                for (double val : to_f64_vec(sl_p)) {
                    check(std::isfinite(val), "clean lane produced non-finite value under lane 1 poisoning");
                }
            }
        }
    }

    // 3) Full propose_blocks_with_embeddings_batch 0-ULP parity (VESPERFORGE_DFLASH2_BATCH_SWA=0 vs 1),
    //    W=1 zero dispatch, and invalid-argument guards.
    {
        auto cfg = make_synthetic_config(false, 64, 4, 2, 32, 2048, 128);
        auto tensors = make_81_tensors(cfg, 8501u);
        auto model = DFlash2Model::load(cfg, tensors, DraftQuant::Bf16);
        Array embed = make_bf16({cfg.vocab_size, cfg.hidden_size}, 8502u, 0.25f);
        Array lm_w = make_bf16({cfg.vocab_size, cfg.hidden_size}, 8503u, 0.25f);

        std::vector<DFlash2State> states;
        for (int w = 0; w < 4; ++w) {
            states.push_back(model.create_state());
            const int n_ctx = (w == 0) ? 0 : (w == 1 ? 15 : (w == 2 ? 64 : 140));
            if (n_ctx > 0) {
                model.commit_context(states.back(), make_bf16({n_ctx, cfg.tap_in_dim()}, 8510u + w), 0);
            }
        }
        std::vector<DFlash2Model::ProposeItem> items(4);
        for (int w = 0; w < 4; ++w) {
            items[static_cast<size_t>(w)].state = &states[static_cast<size_t>(w)];
            items[static_cast<size_t>(w)].anchor_token_id = static_cast<uint32_t>(5 + w);
            items[static_cast<size_t>(w)].blk_embeds = make_bf16({cfg.block_size, cfg.hidden_size}, 8520u + w);
        }
        Array captured_h(0.0f);
        auto lm_fn = [&](const Array& h) {
            captured_h = h;
            return mx::matmul(mx::astype(h, mx::float32), mx::transpose(mx::astype(lm_w, mx::float32)));
        };

        // W=1 must not touch batch SWA path.
        const uint64_t before_w1 = batch_swa_dispatch_count();
        (void)model.propose_blocks_with_embeddings_batch(std::span<const DFlash2Model::ProposeItem>(items.data(), 1), lm_fn);
        check(batch_swa_dispatch_count() == before_w1, "W=1 must not dispatch attend_ring_swa_batch");

        // W=4: exact_lanes in {false, true} must match per-lane SWA at 0 ULP.
        for (bool exact_lanes : {false, true}) {
            Array h_ref(0.0f);
            std::vector<DFlash2Proposal> p_ref;
            {
                ScopedEnv guard("VESPERFORGE_DFLASH2_BATCH_SWA", "0");
                const uint64_t c0 = batch_swa_dispatch_count();
                p_ref = model.propose_blocks_with_embeddings_batch(items, lm_fn, {}, exact_lanes);
                h_ref = captured_h;
                check(batch_swa_dispatch_count() == c0, "VESPERFORGE_DFLASH2_BATCH_SWA=0 must disable batch SWA");
            }
            Array h_bat(0.0f);
            std::vector<DFlash2Proposal> p_bat;
            {
                ScopedEnv guard("VESPERFORGE_DFLASH2_BATCH_SWA", "1");
                const uint64_t c1 = batch_swa_dispatch_count();
                p_bat = model.propose_blocks_with_embeddings_batch(items, lm_fn, {}, exact_lanes);
                h_bat = captured_h;
                check(batch_swa_dispatch_count() == c1 + static_cast<uint64_t>(cfg.num_hidden_layers),
                      "VESPERFORGE_DFLASH2_BATCH_SWA=1 must dispatch batch SWA once per layer");
            }
            check(arrays_bit_equal(h_ref, h_bat),
                  "propose_blocks_with_embeddings_batch h_prop diverged from per-lane SWA");
            for (int w = 0; w < 4; ++w) {
                check(p_ref[static_cast<size_t>(w)].draft_tokens == p_bat[static_cast<size_t>(w)].draft_tokens,
                      "propose_blocks_with_embeddings_batch draft_tokens diverged");
            }
        }

        // CPU fallback negative check: must not dispatch batch SWA.
        {
            ScopedDevice cpu_guard(mx::Device::cpu);
            const uint64_t before_cpu = batch_swa_dispatch_count();
            auto p_cpu = model.propose_blocks_with_embeddings_batch(
                std::span<const DFlash2Model::ProposeItem>(items.data(), 2), lm_fn);
            check(batch_swa_dispatch_count() == before_cpu,
                  "CPU fallback must not dispatch attend_ring_swa_batch");
            check(p_cpu.size() == 2 && p_cpu[0].draft_tokens.size() == static_cast<size_t>(cfg.block_size - 1),
                  "CPU fallback propose_blocks_with_embeddings_batch failed");
        }

        // Invalid-argument guards (W=1, W=5, layer/H_kv/write_cursor/hist_len/rpos) and B==0 empty input.
        Array q1 = make_bf16({cfg.block_size, cfg.num_attention_heads, cfg.head_dim}, 8601u);
        Array k1 = make_bf16({cfg.block_size, cfg.num_key_value_heads, cfg.head_dim}, 8602u);
        Array v1 = make_bf16({cfg.block_size, cfg.num_key_value_heads, cfg.head_dim}, 8603u);
        Array rpos0(states[0].ring_positions.data(), {states[0].ring_capacity}, mx::int32);
        const DFlash2State* one_ptr[1] = {&states[0]};
        const int one_p[1] = {0};
        check_throws_invalid([&] {
            (void)attend_ring_swa_batch(q1, k1, v1, one_ptr, std::span<const Array>(&rpos0, 1), 0, one_p, one_p, cfg);
        }, "W=1 must be rejected by attend_ring_swa_batch");

        const DFlash2State* five_ptrs[5] = {&states[0], &states[1], &states[2], &states[3], &states[0]};
        const std::array<Array, 5> five_rpos = {rpos0, rpos0, rpos0, rpos0, rpos0};
        const std::array<int, 5> five_p = {0, 0, 0, 0, 0};
        Array q5 = make_bf16({5 * cfg.block_size, cfg.num_attention_heads, cfg.head_dim}, 8604u);
        Array k5 = make_bf16({5 * cfg.block_size, cfg.num_key_value_heads, cfg.head_dim}, 8605u);
        Array v5 = make_bf16({5 * cfg.block_size, cfg.num_key_value_heads, cfg.head_dim}, 8606u);
        check_throws_invalid([&] {
            (void)attend_ring_swa_batch(q5, k5, v5, five_ptrs, five_rpos, 0, five_p, five_p, cfg);
        }, "W=5 must be rejected by attend_ring_swa_batch");

        // B==0 empty input must return empty {0, H_q * d_h} with zero batch SWA dispatch.
        const DFlash2State* two_ptrs[2] = {&states[0], &states[1]};
        const std::array<Array, 2> two_rpos = {rpos0, rpos0};
        const std::array<int, 2> two_p = {0, 0};
        Array q0 = mx::zeros({0, cfg.num_attention_heads, cfg.head_dim}, mx::bfloat16);
        Array k0 = mx::zeros({0, cfg.num_key_value_heads, cfg.head_dim}, mx::bfloat16);
        Array v0 = mx::zeros({0, cfg.num_key_value_heads, cfg.head_dim}, mx::bfloat16);
        const uint64_t before_empty = batch_swa_dispatch_count();
        Array empty_out = attend_ring_swa_batch(q0, k0, v0, two_ptrs, two_rpos, 0, two_p, two_p, cfg);
        check(batch_swa_dispatch_count() == before_empty, "B==0 must not dispatch batch SWA");
        check(empty_out.ndim() == 2 && empty_out.shape(0) == 0 &&
                  empty_out.shape(1) == cfg.num_attention_heads * cfg.head_dim && empty_out.dtype() == mx::bfloat16,
              "B==0 output shape or dtype mismatch");

        // Boundary guards: layer, H_kv, write_cursor, hist_len.
        Array q2 = make_bf16({2 * cfg.block_size, cfg.num_attention_heads, cfg.head_dim}, 8607u);
        Array k2 = make_bf16({2 * cfg.block_size, cfg.num_key_value_heads, cfg.head_dim}, 8608u);
        Array v2 = make_bf16({2 * cfg.block_size, cfg.num_key_value_heads, cfg.head_dim}, 8609u);
        check_throws_invalid([&] {
            (void)attend_ring_swa_batch(q2, k2, v2, two_ptrs, two_rpos, -1, two_p, two_p, cfg);
        }, "negative layer must be rejected");
        check_throws_invalid([&] {
            (void)attend_ring_swa_batch(q2, k2, v2, two_ptrs, two_rpos, cfg.num_hidden_layers, two_p, two_p, cfg);
        }, "out-of-range layer must be rejected");
        const std::array<int, 2> bad_hist_neg = {-1, 0};
        check_throws_invalid([&] {
            (void)attend_ring_swa_batch(q2, k2, v2, two_ptrs, two_rpos, 0, two_p, bad_hist_neg, cfg);
        }, "negative hist_len must be rejected");
        const std::array<int, 2> bad_hist_hi = {0, states[1].ring_capacity + 1};
        check_throws_invalid([&] {
            (void)attend_ring_swa_batch(q2, k2, v2, two_ptrs, two_rpos, 0, two_p, bad_hist_hi, cfg);
        }, "hist_len > ring_capacity must be rejected");
        DFlash2State bad_wc = states[1];
        bad_wc.write_cursor = bad_wc.ring_capacity;
        const DFlash2State* bad_wc_ptrs[2] = {&states[0], &bad_wc};
        check_throws_invalid([&] {
            (void)attend_ring_swa_batch(q2, k2, v2, bad_wc_ptrs, two_rpos, 0, two_p, two_p, cfg);
        }, "write_cursor >= ring_capacity must be rejected");
        Array bad_k2 = make_bf16({2 * cfg.block_size, cfg.num_key_value_heads + 1, cfg.head_dim}, 8610u);
        Array bad_v2 = make_bf16({2 * cfg.block_size, cfg.num_key_value_heads + 1, cfg.head_dim}, 8611u);
        check_throws_invalid([&] {
            (void)attend_ring_swa_batch(q2, bad_k2, bad_v2, two_ptrs, two_rpos, 0, two_p, two_p, cfg);
        }, "H_kv mismatch must be rejected");
    }

    std::cout << "[PASS] test_attend_ring_swa_batch_and_propose_batch\n";
}

void test_exact_lanes_width_and_fallback_parity() {
    if (mx::default_device() != mx::Device::gpu) {
        std::cout << "[SKIP] test_exact_lanes_width_and_fallback_parity (non-GPU)\n";
        return;
    }

    auto cfg = make_synthetic_config(false, 64, 4, 2, 32, 2048, 128);
    auto tensors = make_81_tensors(cfg, 9101u);
    Array lm_w = make_bf16({cfg.vocab_size, cfg.hidden_size}, 9102u, 0.25f);
    Array lm_t = mx::transpose(mx::astype(lm_w, mx::float32));
    mx::eval(lm_t);

    const std::array<int, 4> init_hist = {0, 5, 19, 41};
    const std::array<int, 4> commit_lens = {1, 3, 5, 8};
    const std::array<uint32_t, 4> anchors = {7u, 11u, 19u, 23u};
    const int B = cfg.block_size;
    const int D = cfg.hidden_size;

    std::array<Array, 4> init_taps{Array(0.0f), Array(0.0f), Array(0.0f), Array(0.0f)};
    std::array<Array, 4> step_taps{Array(0.0f), Array(0.0f), Array(0.0f), Array(0.0f)};
    std::array<Array, 4> blk_embeds{Array(0.0f), Array(0.0f), Array(0.0f), Array(0.0f)};
    std::array<std::vector<int>, 4> step_pos;
    for (int w = 0; w < 4; ++w) {
        if (init_hist[static_cast<size_t>(w)] > 0) {
            init_taps[static_cast<size_t>(w)] = make_bf16(
                {init_hist[static_cast<size_t>(w)], cfg.tap_in_dim()}, 9200u + static_cast<uint32_t>(w));
        }
        step_taps[static_cast<size_t>(w)] = make_bf16(
            {commit_lens[static_cast<size_t>(w)], cfg.tap_in_dim()}, 9300u + static_cast<uint32_t>(w));
        blk_embeds[static_cast<size_t>(w)] = make_bf16({B, D}, 9400u + static_cast<uint32_t>(w));
        step_pos[static_cast<size_t>(w)].resize(static_cast<size_t>(commit_lens[static_cast<size_t>(w)]));
        for (int i = 0; i < commit_lens[static_cast<size_t>(w)]; ++i) {
            step_pos[static_cast<size_t>(w)][static_cast<size_t>(i)] = init_hist[static_cast<size_t>(w)] + i;
        }
    }

    auto check_state_equal = [](const DFlash2State& a, const DFlash2State& b, const char* msg) {
        check(a.write_cursor == b.write_cursor && a.valid_count == b.valid_count &&
                  a.next_pos == b.next_pos && a.ring_positions == b.ring_positions &&
                  arrays_bit_equal(a.ring, b.ring),
              msg);
    };

    for (DraftQuant quant : {DraftQuant::Bf16, DraftQuant::Q4}) {
        auto model = DFlash2Model::load(cfg, tensors, quant);
        Array captured_h(0.0f);
        auto lm_fn = [&](const Array& h) {
            captured_h = h;
            Array hf = mx::astype(h, mx::float32);
            return mx::squeeze(mx::matmul(mx::expand_dims(hf, 1), mx::expand_dims(lm_t, 0)), 1);
        };

        auto make_initial_states = [&] {
            std::vector<DFlash2State> st;
            st.reserve(4);
            for (int w = 0; w < 4; ++w) {
                st.push_back(model.create_state());
                if (init_hist[static_cast<size_t>(w)] > 0) {
                    model.commit_context(st.back(), init_taps[static_cast<size_t>(w)], 0,
                                         nullptr, /*exact_lanes=*/true);
                }
            }
            return st;
        };

        // W=1 reference with stacked projections disabled and exact_lanes=true.
        std::vector<DFlash2State> ref_states = make_initial_states();
        std::array<Array, 4> ref_h{Array(0.0f), Array(0.0f), Array(0.0f), Array(0.0f)};
        std::vector<DFlash2Proposal> ref_props(4);
        {
            ScopedEnv unstacked("VESPERFORGE_DFLASH2_STACKED_PROJ", "0");
            for (int w = 0; w < 4; ++w) {
                model.commit_context(ref_states[static_cast<size_t>(w)], step_taps[static_cast<size_t>(w)],
                                     step_pos[static_cast<size_t>(w)], nullptr, /*exact_lanes=*/true);
                ref_props[static_cast<size_t>(w)] = model.propose_block_with_embeddings(
                    ref_states[static_cast<size_t>(w)], anchors[static_cast<size_t>(w)],
                    blk_embeds[static_cast<size_t>(w)], lm_fn, {}, -1, {}, /*exact_lanes=*/true);
                ref_h[static_cast<size_t>(w)] = captured_h;
            }
        }

        // Compare W=1 stacked vs unstacked.
        {
            ScopedEnv stacked("VESPERFORGE_DFLASH2_STACKED_PROJ", "1");
            std::vector<DFlash2State> st = make_initial_states();
            for (int w = 0; w < 4; ++w) {
                model.commit_context(st[static_cast<size_t>(w)], step_taps[static_cast<size_t>(w)],
                                     step_pos[static_cast<size_t>(w)], nullptr, /*exact_lanes=*/true);
                check_state_equal(st[static_cast<size_t>(w)], ref_states[static_cast<size_t>(w)],
                                  "W=1 stacked exact_lanes commit diverged from unstacked reference");
                auto prop = model.propose_block_with_embeddings(
                    st[static_cast<size_t>(w)], anchors[static_cast<size_t>(w)],
                    blk_embeds[static_cast<size_t>(w)], lm_fn, {}, -1, {}, /*exact_lanes=*/true);
                check(arrays_bit_equal(captured_h, ref_h[static_cast<size_t>(w)]),
                      "W=1 stacked exact_lanes h_prop diverged from unstacked reference");
                check(prop.draft_tokens == ref_props[static_cast<size_t>(w)].draft_tokens,
                      "W=1 stacked exact_lanes draft_tokens diverged from unstacked reference");
            }
        }

        // Matrix across STACKED_PROJ in {0, 1}, BATCH_PROPOSE in {0, 1}, and W in {2, 3, 4}.
        for (const char* stacked_val : {"0", "1"}) {
            ScopedEnv stacked_guard("VESPERFORGE_DFLASH2_STACKED_PROJ", stacked_val);
            for (const char* batch_val : {"0", "1"}) {
                ScopedEnv batch_guard("VESPERFORGE_DFLASH2_BATCH_PROPOSE", batch_val);
                for (int W : {2, 3, 4}) {
                    std::vector<DFlash2State> st = make_initial_states();
                    std::vector<DFlash2Model::CommitItem> c_items;
                    c_items.reserve(static_cast<size_t>(W));
                    for (int w = 0; w < W; ++w) {
                        c_items.push_back(DFlash2Model::CommitItem{
                            &st[static_cast<size_t>(w)], step_taps[static_cast<size_t>(w)],
                            step_pos[static_cast<size_t>(w)]});
                    }
                    model.commit_context_batch(c_items, nullptr, /*exact_lanes=*/true);

                    std::vector<DFlash2Model::ProposeItem> p_items;
                    p_items.reserve(static_cast<size_t>(W));
                    for (int w = 0; w < W; ++w) {
                        p_items.push_back(DFlash2Model::ProposeItem{
                            &st[static_cast<size_t>(w)], anchors[static_cast<size_t>(w)],
                            blk_embeds[static_cast<size_t>(w)], {}, -1});
                    }
                    auto props = model.propose_blocks_with_embeddings_batch(
                        p_items, lm_fn, {}, /*exact_lanes=*/true);
                    check(props.size() == static_cast<size_t>(W), "batch proposal count mismatch");
                    const int steps = B - 1;
                    for (int w = 0; w < W; ++w) {
                        check_state_equal(st[static_cast<size_t>(w)], ref_states[static_cast<size_t>(w)],
                                          "W=2..4 exact_lanes commit ring diverged from W=1 reference");
                        if (std::string_view(batch_val) == "1") {
                            Array h_lane = mx::slice(captured_h, {w * steps, 0}, {(w + 1) * steps, D});
                            check(arrays_bit_equal(h_lane, ref_h[static_cast<size_t>(w)]),
                                  "W=2..4 exact_lanes h_prop diverged from W=1 reference");
                        }
                        check(props[static_cast<size_t>(w)].draft_tokens ==
                                  ref_props[static_cast<size_t>(w)].draft_tokens,
                              "W=2..4 exact_lanes draft_tokens diverged from W=1 reference");
                    }
                }
            }
        }

        // Single-active fallback in commit_context_batch (2 items, 1 empty) and items.size()==1 in propose batch.
        {
            ScopedEnv stacked_guard("VESPERFORGE_DFLASH2_STACKED_PROJ", "1");
            ScopedEnv batch_guard("VESPERFORGE_DFLASH2_BATCH_PROPOSE", "1");
            std::vector<DFlash2State> st = make_initial_states();
            DFlash2State empty_ref = st[0];
            Array zero_taps = mx::zeros({0, cfg.tap_in_dim()}, mx::bfloat16);
            const std::array<DFlash2Model::CommitItem, 2> active1_items{{
                {&st[0], zero_taps, {}},
                {&st[3], step_taps[3], step_pos[3]},
            }};
            model.commit_context_batch(active1_items, nullptr, /*exact_lanes=*/true);
            check_state_equal(st[0], empty_ref, "0-row item in active.size()==1 batch must stay unchanged");
            check_state_equal(st[3], ref_states[3],
                              "active.size()==1 commit_context_batch fallback dropped exact_lanes");

            const std::array<DFlash2Model::ProposeItem, 1> single_p{{
                {&st[3], anchors[3], blk_embeds[3], {}, -1},
            }};
            auto single_props = model.propose_blocks_with_embeddings_batch(
                single_p, lm_fn, {}, /*exact_lanes=*/true);
            check(single_props.size() == 1, "items.size()==1 propose batch must return 1 proposal");
            check(arrays_bit_equal(captured_h, ref_h[3]),
                  "items.size()==1 propose_blocks_with_embeddings_batch fallback dropped exact_lanes");
            check(single_props[0].draft_tokens == ref_props[3].draft_tokens,
                  "items.size()==1 propose_blocks_with_embeddings_batch draft_tokens diverged");
        }
    }

    std::cout << "[PASS] test_exact_lanes_width_and_fallback_parity\n";
}

}  // namespace

int main() {
    try {
        test_config_and_81_tensor_validation();
        test_grouped_dynamic_causal_conv_parity();
        test_rope_1m_precision();
        test_swa_2048_eviction_and_zero_rollback();
        test_causal_vs_bidirectional_and_qdim_mismatch();
        test_candidate_selector_greedy_and_keyed_gumbel();
        test_quant_modes_bf16_q8_q4();
        test_runtime_guards();
        test_attend_ring_swa_batch_and_propose_batch();
        test_exact_lanes_width_and_fallback_parity();
        std::cout << "ALL DFLASH2 TESTS PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
