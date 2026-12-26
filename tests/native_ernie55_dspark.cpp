// Build on Apple silicon with MLX_ROOT set.
// clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I native -isystem "$MLX_ROOT/include" \
//   -isystem "$MLX_ROOT/include/metal_cpp" tests/native_ernie55_dspark.cpp native/ernie55.cpp \
//   -L "$MLX_ROOT/lib" -Wl,-rpath,"$MLX_ROOT/lib" -lmlx -lobjc -o /tmp/native_ernie55_dspark

#include "ernie55.hpp"
#include "ernie55_dspark.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace vf::ernie55;

void check(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

template <typename Fn>
void check_throws_logic(Fn&& fn, const char* msg) {
    bool threw = false;
    try {
        fn();
    } catch (const std::logic_error&) {
        threw = true;
    }
    if (!threw) {
        throw std::runtime_error(msg);
    }
}

// ---------------------------------------------------------------------------
// Deterministic Synthetic Builders
// ---------------------------------------------------------------------------

Array make_f32(const mx::Shape& shape, uint32_t seed, float amplitude = 0.5f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-amplitude, amplitude);
    const size_t n = mx::zeros(shape).size();
    std::vector<float> buf(n);
    for (float& v : buf) {
        v = dist(rng);
    }
    return Array(buf.data(), shape, mx::float32);
}

Array make_bf16(const mx::Shape& shape, uint32_t seed, float amplitude = 0.5f) {
    return mx::astype(make_f32(shape, seed, amplitude), mx::bfloat16);
}

Array make_pos_bf16(const mx::Shape& shape, uint32_t seed, float base = 0.9f, float span = 0.2f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(base, base + span);
    const size_t n = mx::zeros(shape).size();
    std::vector<float> buf(n);
    for (float& v : buf) {
        v = dist(rng);
    }
    return mx::astype(Array(buf.data(), shape, mx::float32), mx::bfloat16);
}

LinearWeight make_dense_linear(int out_dim, int in_dim, uint32_t seed, float amp = 0.15f) {
    return LinearWeight::make_dense(make_bf16({out_dim, in_dim}, seed, amp));
}

Mxfp4ExpertBank3D make_mxfp4_bank(int num_experts, int out_dim, int in_dim, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> u32_dist(0u, 0xFFFFFFFFu);
    std::uniform_int_distribution<int> exp_dist(121, 124);  // 2^-6 .. 2^-3

    const int packed_k = in_dim / kMxfp4ValsPerU32;
    const int scale_k = in_dim / kMxfp4GroupSize;

    std::vector<uint32_t> packed(static_cast<size_t>(num_experts) * out_dim * packed_k);
    std::vector<uint8_t> scales(static_cast<size_t>(num_experts) * out_dim * scale_k);
    for (auto& v : packed) {
        v = u32_dist(rng);
    }
    for (auto& s : scales) {
        s = static_cast<uint8_t>(exp_dist(rng));
    }
    Array p_arr(packed.data(), {num_experts, out_dim, packed_k}, mx::uint32);
    Array s_arr(scales.data(), {num_experts, out_dim, scale_k}, mx::uint8);
    return Mxfp4ExpertBank3D::make(p_arr, s_arr);
}

MhcWeights make_mhc_weights(const Ernie55Config& cfg, uint32_t seed) {
    MhcWeights w;
    w.mapping_proj = make_f32({cfg.mhc_flat_dim(), cfg.mhc_proj_dim()}, seed + 1, 0.12f);
    float ap = 0.25f;
    float aq = 0.20f;
    float ar = 0.30f;
    w.alpha_pre = Array(&ap, {1}, mx::float32);
    w.alpha_post = Array(&aq, {1}, mx::float32);
    w.alpha_res = Array(&ar, {1}, mx::float32);
    w.bias = make_f32({cfg.mhc_proj_dim()}, seed + 2, 0.15f);
    return w;
}

MhcContractWeights make_mhc_contract(const Ernie55Config& cfg, uint32_t seed) {
    MhcContractWeights w;
    w.hc_head_fn = make_f32({cfg.mhc_flat_dim(), cfg.hc_mult}, seed + 1, 0.12f);
    w.hc_head_base = make_f32({cfg.hc_mult}, seed + 2, 0.15f);
    float sc = 0.35f;
    w.hc_head_scale = Array(&sc, {1}, mx::float32);
    return w;
}

LatentMoeWeights make_latent_moe(const Ernie55Config& cfg, uint32_t seed) {
    LatentMoeWeights w;
    w.gate = make_dense_linear(cfg.n_routed_experts, cfg.hidden_size, seed + 1, 0.2f);
    w.gate_1 = make_dense_linear(cfg.n_routed_experts, cfg.hidden_size, seed + 2, 0.2f);
    w.e_score_correction_bias = make_f32({cfg.n_routed_experts}, seed + 3, 0.1f);
    w.routed_scaling_factor_param = make_f32({cfg.n_routed_experts}, seed + 4, 0.5f);
    w.fc1_latent_proj = make_dense_linear(cfg.moe_latent_size, cfg.hidden_size, seed + 5, 0.12f);
    w.fc2_latent_proj = make_dense_linear(cfg.hidden_size, cfg.moe_latent_size, seed + 6, 0.12f);
    w.latent_norm = make_pos_bf16({cfg.moe_latent_size}, seed + 7);
    w.w1_bank = make_mxfp4_bank(cfg.n_routed_experts, cfg.moe_intermediate_size, cfg.moe_latent_size, seed + 8);
    w.w2_bank = make_mxfp4_bank(cfg.n_routed_experts, cfg.moe_latent_size, cfg.moe_intermediate_size, seed + 9);
    w.w3_bank = make_mxfp4_bank(cfg.n_routed_experts, cfg.moe_intermediate_size, cfg.moe_latent_size, seed + 10);
    w.shared_w1 = make_dense_linear(cfg.moe_intermediate_size, cfg.hidden_size, seed + 11, 0.1f);
    w.shared_w2 = make_dense_linear(cfg.hidden_size, cfg.moe_intermediate_size, seed + 12, 0.1f);
    w.shared_w3 = make_dense_linear(cfg.moe_intermediate_size, cfg.hidden_size, seed + 13, 0.1f);
    return w;
}

Ernie55Config make_mini_dspark_config() {
    Ernie55Config cfg;
    cfg.vocab_size = 64;
    cfg.hidden_size = 64;
    cfg.num_hidden_layers = 4;
    cfg.first_k_dense_replace = 1;
    cfg.intermediate_size = 128;
    cfg.max_position_embeddings = 1048576;
    cfg.rms_norm_eps = 1e-6f;
    cfg.compress_ratios = {128, 128, 128, -2};

    cfg.num_attention_heads = 8;
    cfg.num_key_value_heads = 1;
    cfg.head_dim = 64;
    cfg.v_head_dim = 64;
    cfg.q_lora_rank = 32;
    cfg.kv_lora_rank = 64;
    cfg.qk_nope_head_dim = 32;
    cfg.qk_rope_head_dim = 32;
    cfg.sliding_window = 128;
    cfg.o_groups = 4;
    cfg.o_lora_rank = 32;
    cfg.vha_rank = 4;
    cfg.use_vha_attention = true;
    cfg.use_gated_attn = true;
    cfg.rope_interleave = true;
    cfg.rope_theta = 8000000.0f;

    cfg.hc_mult = 4;
    cfg.hc_eps = 1e-6f;
    cfg.hc_sinkhorn_iters = 20;

    cfg.moe_latent_size = 32;
    cfg.moe_intermediate_size = 32;
    cfg.n_routed_experts = 8;
    cfg.num_experts_per_tok = 2;

    cfg.use_multimax = true;
    cfg.dspark_num_stages = 3;
    cfg.dspark_block_size = 7;
    cfg.dspark_markov_rank = 16;
    cfg.dspark_noise_token_id = 7;
    cfg.dspark_target_layer_ids = {1, 2, 3};
    cfg.validate();
    return cfg;
}

struct SyntheticDsparkFixture {
    Ernie55Config cfg;
    Ernie55DsparkWeights dspark;
    Array embed_tokens;
    LinearWeight lm_head;
    MultiMaxWeights multimax;

    SyntheticDsparkFixture() : embed_tokens(Array(0.0f)) {}
};

SyntheticDsparkFixture make_fixture(uint32_t seed, bool fp8 = false) {
    SyntheticDsparkFixture f;
    f.cfg = make_mini_dspark_config();
    if (fp8) {
        f.cfg.q_lora_rank = 128;
        f.cfg.o_lora_rank = 128;
        f.cfg.moe_latent_size = f.cfg.moe_intermediate_size = 128;
        f.cfg.validate();
    }
    const auto& cfg = f.cfg;

    f.embed_tokens = make_bf16({cfg.vocab_size, cfg.hidden_size}, seed + 100, 0.4f);
    f.lm_head = make_dense_linear(cfg.vocab_size, cfg.hidden_size, seed + 101, 0.25f);

    // Real ERNIE 5.5 MultiMax checkpoint constants.
    const float r_vals[4] = {15.625f, 15.9375f, 8.75f, 0.3671875f};
    const float t_vals[4] = {-0.1337890625f, 0.279296875f, -0.09765625f, -0.0301513671875f};
    f.multimax.ranges = mx::astype(Array(r_vals, {4}, mx::float32), mx::bfloat16);
    f.multimax.ts = mx::astype(Array(t_vals, {4}, mx::float32), mx::bfloat16);

    const int cap_in = static_cast<int>(cfg.dspark_target_layer_ids.size()) * cfg.hidden_size;
    f.dspark.feature_projection = make_dense_linear(cfg.hidden_size, cap_in, seed + 200, 0.12f);
    f.dspark.feature_norm = make_pos_bf16({cfg.hidden_size}, seed + 201);

    f.dspark.stages.resize(static_cast<size_t>(cfg.dspark_num_stages));
    for (int s = 0; s < cfg.dspark_num_stages; ++s) {
        const uint32_t sb = seed + 1000u * static_cast<uint32_t>(s + 1);
        auto& st = f.dspark.stages[static_cast<size_t>(s)];
        st.attn_mhc = make_mhc_weights(cfg, sb + 10);
        st.input_layernorm = make_pos_bf16({cfg.hidden_size}, sb + 20);

        auto& sa = st.attn;
        sa.linear_q_down_proj = make_dense_linear(cfg.q_lora_rank, cfg.hidden_size, sb + 30, 0.15f);
        sa.q_layernorm = make_pos_bf16({cfg.q_lora_rank}, sb + 31);
        sa.linear_q_up_proj = make_dense_linear(
            cfg.num_attention_heads * cfg.head_dim, cfg.q_lora_rank, sb + 32, 0.15f);
        sa.linear_kv_proj = make_dense_linear(cfg.head_dim, cfg.hidden_size, sb + 33, 0.15f);
        sa.kv_layernorm = make_pos_bf16({cfg.head_dim}, sb + 34);
        sa.attn_sink = make_f32({cfg.num_attention_heads}, sb + 35, 0.8f);
        sa.vha_postmix_U = make_bf16({cfg.num_attention_heads, cfg.vha_rank}, sb + 36, 0.2f);
        sa.vha_postmix_V = make_bf16({cfg.num_attention_heads, cfg.vha_rank}, sb + 37, 0.2f);
        sa.linear_o_group_proj = GroupedLinearWeight::make_dense_grouped(
            make_bf16({cfg.o_groups, cfg.o_lora_rank, cfg.hca_o_group_in_dim()}, sb + 38, 0.12f));
        sa.gate_proj = make_dense_linear(
            cfg.hca_o_group_total_out_dim(), cfg.q_lora_rank, sb + 39, 0.2f);
        sa.o_proj = make_dense_linear(
            cfg.hidden_size, cfg.hca_o_group_total_out_dim(), sb + 40, 0.12f);

        st.mlp_mhc = make_mhc_weights(cfg, sb + 50);
        st.post_attention_layernorm = make_pos_bf16({cfg.hidden_size}, sb + 60);
        st.moe = make_latent_moe(cfg, sb + 70);
        if (fp8) {
            for (auto* w : {&sa.linear_q_down_proj, &sa.linear_kv_proj, &st.moe.fc1_latent_proj,
                            &st.moe.shared_w1, &st.moe.shared_w3}) {
                const auto [weight, scale] = vf::bailing::quantize_fp8_block_128(w->dequantize_f32());
                *w = LinearWeight::make_fp8_block(weight, scale);
            }
            const auto [weight, scale] = vf::bailing::quantize_fp8_block_128(
                make_f32({cfg.hca_o_group_total_out_dim(), cfg.hca_o_group_in_dim()}, sb + 38, 0.12f));
            sa.linear_o_group_proj = GroupedLinearWeight::make_from_stacked(
                LinearWeight::make_fp8_block(weight, scale), cfg.o_groups);
        }
    }

    f.dspark.mhc_contract = make_mhc_contract(cfg, seed + 5000);
    f.dspark.norm = make_pos_bf16({cfg.hidden_size}, seed + 5010);
    f.dspark.markov_w1 = make_bf16({cfg.dspark_markov_rank, cfg.vocab_size}, seed + 5020, 0.35f);
    f.dspark.markov_w2 = make_dense_linear(cfg.vocab_size, cfg.dspark_markov_rank, seed + 5030, 0.35f);
    f.dspark.confidence_proj = make_dense_linear(
        1, cfg.hidden_size + cfg.dspark_markov_rank, seed + 5040, 0.2f);
    return f;
}

// ---------------------------------------------------------------------------
// Host FP32 Reference Implementation
// ---------------------------------------------------------------------------

std::vector<float> to_host_f32(const Array& a) {
    Array f = mx::contiguous(a.dtype() == mx::float32 ? a : mx::astype(a, mx::float32));
    mx::eval(f);
    const float* p = f.data<float>();
    return std::vector<float>(p, p + f.size());
}

std::vector<uint16_t> to_host_bf16_bits(const Array& a) {
    Array c = mx::contiguous(a.dtype() == mx::bfloat16 ? a : mx::astype(a, mx::bfloat16));
    mx::eval(c);
    std::vector<uint16_t> out(c.size());
    std::memcpy(out.data(), c.data<uint16_t>(), out.size() * sizeof(uint16_t));
    return out;
}

std::vector<float> host_linear(const std::vector<float>& x, int rows, int in_dim,
                               const LinearWeight& w) {
    auto wf = to_host_f32(w.weight);
    const int out_dim = w.out_dim;
    std::vector<float> y(static_cast<size_t>(rows) * out_dim, 0.0f);
    for (int r = 0; r < rows; ++r) {
        for (int o = 0; o < out_dim; ++o) {
            double acc = 0.0;
            for (int k = 0; k < in_dim; ++k) {
                acc += static_cast<double>(x[static_cast<size_t>(r) * in_dim + k]) *
                       static_cast<double>(wf[static_cast<size_t>(o) * in_dim + k]);
            }
            y[static_cast<size_t>(r) * out_dim + o] = static_cast<float>(acc);
        }
    }
    return y;
}

std::vector<float> host_rms_norm(const std::vector<float>& x, int rows, int dim,
                                 const std::vector<float>* weight, float eps) {
    std::vector<float> y(static_cast<size_t>(rows) * dim);
    for (int r = 0; r < rows; ++r) {
        double sq = 0.0;
        for (int d = 0; d < dim; ++d) {
            const double v = x[static_cast<size_t>(r) * dim + d];
            sq += v * v;
        }
        const double inv = 1.0 / std::sqrt(sq / static_cast<double>(dim) + static_cast<double>(eps));
        for (int d = 0; d < dim; ++d) {
            double v = static_cast<double>(x[static_cast<size_t>(r) * dim + d]) * inv;
            if (weight != nullptr) {
                v *= static_cast<double>((*weight)[static_cast<size_t>(d)]);
            }
            y[static_cast<size_t>(r) * dim + d] = static_cast<float>(v);
        }
    }
    return y;
}

std::vector<float> host_plain_interleaved_rope(const std::vector<float>& x,
                                               int seq, int heads, int dim,
                                               int start_pos, int rope_offset, int rope_dim,
                                               float theta, bool inverse) {
    std::vector<float> out = x;
    const int half = rope_dim / 2;
    std::vector<double> inv_freqs(static_cast<size_t>(half));
    for (int i = 0; i < half; ++i) {
        inv_freqs[static_cast<size_t>(i)] =
            1.0 / std::pow(static_cast<double>(theta),
                           static_cast<double>(2 * i) / static_cast<double>(rope_dim));
    }
    for (int t = 0; t < seq; ++t) {
        const double pos = static_cast<double>(start_pos + t);
        for (int h = 0; h < heads; ++h) {
            const size_t base = (static_cast<size_t>(t) * heads + h) * dim + rope_offset;
            for (int i = 0; i < half; ++i) {
                const double ang = pos * inv_freqs[static_cast<size_t>(i)];
                const double c = std::cos(ang);
                const double s = inverse ? -std::sin(ang) : std::sin(ang);
                const double re = x[base + 2 * i];
                const double im = x[base + 2 * i + 1];
                out[base + 2 * i] = static_cast<float>(re * c - im * s);
                out[base + 2 * i + 1] = static_cast<float>(re * s + im * c);
            }
        }
    }
    return out;
}

std::vector<float> host_vha_postmix(const std::vector<float>& o,
                                    const std::vector<float>& u,
                                    const std::vector<float>& v,
                                    int seq, int heads, int dim, int rank) {
    std::vector<float> out = o;
    for (int t = 0; t < seq; ++t) {
        for (int d = 0; d < dim; ++d) {
            std::vector<double> dot_r(static_cast<size_t>(rank), 0.0);
            for (int r = 0; r < rank; ++r) {
                for (int h = 0; h < heads; ++h) {
                    const double ov = o[(static_cast<size_t>(t) * heads + h) * dim + d];
                    dot_r[static_cast<size_t>(r)] +=
                        static_cast<double>(u[static_cast<size_t>(h) * rank + r]) * ov;
                }
            }
            for (int h = 0; h < heads; ++h) {
                double acc = o[(static_cast<size_t>(t) * heads + h) * dim + d];
                for (int r = 0; r < rank; ++r) {
                    acc += static_cast<double>(v[static_cast<size_t>(h) * rank + r]) *
                           dot_r[static_cast<size_t>(r)];
                }
                out[(static_cast<size_t>(t) * heads + h) * dim + d] = static_cast<float>(acc);
            }
        }
    }
    return out;
}

std::vector<float> host_swa_block_attn(const std::vector<float>& q,
                                       const std::vector<float>& kv_hist,
                                       const std::vector<float>& kv_blk,
                                       const std::vector<float>& sink,
                                       int gamma, int heads, int dim, int hist_len) {
    const int total_k = hist_len + gamma;
    std::vector<float> kv_all;
    kv_all.reserve(static_cast<size_t>(total_k) * dim);
    kv_all.insert(kv_all.end(), kv_hist.begin(), kv_hist.end());
    kv_all.insert(kv_all.end(), kv_blk.begin(), kv_blk.end());

    const double scale = 1.0 / std::sqrt(static_cast<double>(dim));
    std::vector<float> out(static_cast<size_t>(gamma) * heads * dim, 0.0f);
    for (int h = 0; h < heads; ++h) {
        for (int qi = 0; qi < gamma; ++qi) {
            std::vector<double> sc(static_cast<size_t>(total_k));
            double m = static_cast<double>(sink[static_cast<size_t>(h)]);
            for (int ki = 0; ki < total_k; ++ki) {
                double dot = 0.0;
                for (int d = 0; d < dim; ++d) {
                    dot += static_cast<double>(q[(static_cast<size_t>(qi) * heads + h) * dim + d]) *
                           static_cast<double>(kv_all[static_cast<size_t>(ki) * dim + d]);
                }
                sc[static_cast<size_t>(ki)] = dot * scale;
                m = std::max(m, sc[static_cast<size_t>(ki)]);
            }
            double denom = std::exp(static_cast<double>(sink[static_cast<size_t>(h)]) - m);
            std::vector<double> w(static_cast<size_t>(total_k));
            for (int ki = 0; ki < total_k; ++ki) {
                w[static_cast<size_t>(ki)] = std::exp(sc[static_cast<size_t>(ki)] - m);
                denom += w[static_cast<size_t>(ki)];
            }
            for (int d = 0; d < dim; ++d) {
                double acc = 0.0;
                for (int ki = 0; ki < total_k; ++ki) {
                    acc += (w[static_cast<size_t>(ki)] / denom) *
                           static_cast<double>(kv_all[static_cast<size_t>(ki) * dim + d]);
                }
                out[(static_cast<size_t>(qi) * heads + h) * dim + d] = static_cast<float>(acc);
            }
        }
    }
    return out;
}

float host_multimax_scalar(float l, const float r[4], const float t[4]) {
    const float d0 = std::max(r[0] - l, 0.0f);
    const float d1 = std::max(l - r[1], 0.0f);
    const float d2 = std::max(r[2] - l, 0.0f);
    const float d3 = std::max(l - r[3], 0.0f);
    float y = l + t[0] * d0;
    y += t[1] * d1;
    y += t[2] * (d2 * d2);
    y += t[3] * (d3 * d3);
    return y;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    check(a.size() == b.size(), "max_abs_diff: size mismatch");
    float mx_d = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        mx_d = std::max(mx_d, std::abs(a[i] - b[i]));
    }
    return mx_d;
}

// ---------------------------------------------------------------------------
// Test 1: 3-Stage SWA-128 + Bidirectional Draft Block vs Host FP32 Reference
// ---------------------------------------------------------------------------

void test_3stage_swa_bidirectional_parity() {
    auto f = make_fixture(1001);
    const auto& cfg = f.cfg;
    const int gamma = cfg.dspark_block_size;
    const int ctx_len = 140;  // exceeds sliding_window = 128

    // Build 3 target layer 4-stream captures [140, 4, D].
    std::vector<Array> layer_streams;
    for (int k = 0; k < 3; ++k) {
        layer_streams.push_back(
            make_bf16({ctx_len, cfg.hc_mult, cfg.hidden_size}, 3000 + k * 17, 0.35f));
    }
    Array cap_cat = concat_target_captures(layer_streams, cfg);

    Ernie55DsparkState state(cfg);
    commit_context(cfg, f.dspark, state, cap_cat, 0, true);
    check(state.committed_length() == ctx_len, "test1: committed length mismatch");

    // Host FP32 reference for committed context KV across all 3 stages (last 128 rows).
    const int win = cfg.sliding_window;
    const int win_start = ctx_len - win;
    auto cap_host_all = to_host_f32(cap_cat);
    const int cap_dim = 3 * cfg.hidden_size;
    std::vector<float> cap_tail(
        cap_host_all.begin() + static_cast<size_t>(win_start) * cap_dim, cap_host_all.end());
    auto feat_proj_h = host_linear(cap_tail, win, cap_dim, f.dspark.feature_projection);
    auto feat_norm_w = to_host_f32(f.dspark.feature_norm);
    auto feat_h = host_rms_norm(feat_proj_h, win, cfg.hidden_size, &feat_norm_w, cfg.rms_norm_eps);

    std::vector<std::vector<float>> stage_hist_kv(static_cast<size_t>(cfg.dspark_num_stages));
    for (int s = 0; s < cfg.dspark_num_stages; ++s) {
        const auto& sa = f.dspark.stages[static_cast<size_t>(s)].attn;
        auto kv_p = host_linear(feat_h, win, cfg.hidden_size, sa.linear_kv_proj);
        auto kv_nw = to_host_f32(sa.kv_layernorm);
        auto kv_n = host_rms_norm(kv_p, win, cfg.head_dim, &kv_nw, cfg.rms_norm_eps);
        stage_hist_kv[static_cast<size_t>(s)] = host_plain_interleaved_rope(
            kv_n, win, 1, cfg.head_dim, win_start,
            cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.rope_theta, false);

        auto gpu_hist = to_host_f32(state.stage_rings[static_cast<size_t>(s)]
                                        .read_recent_chronological(cfg.sliding_window));
        const float kv_err = max_abs_diff(gpu_hist, stage_hist_kv[static_cast<size_t>(s)]);
        check(kv_err < 0.03f, "test1: committed context KV exceeds tolerance vs host FP32");
    }

    // Verify full 3-stage attention block parity by stepping through each stage's
    // attention sub-branch (SWA-128 + bidirectional block + attn_sink + VHA + inv_rope)
    // against host FP32 on the exact same inputs.
    const uint32_t anchor = 13;
    std::vector<int32_t> blk_ids(static_cast<size_t>(gamma), cfg.dspark_noise_token_id);
    blk_ids[0] = static_cast<int32_t>(anchor);
    Array x_gpu = mhc_expand_streams(
        mx::take(f.embed_tokens, Array(blk_ids.data(), {gamma}, mx::int32), 0), cfg.hc_mult);

    const Array plain_freqs = detail::plain_inv_freqs_gpu(cfg.qk_rope_head_dim, cfg.rope_theta);
    for (int s = 0; s < cfg.dspark_num_stages; ++s) {
        const auto& st = f.dspark.stages[static_cast<size_t>(s)];
        const auto& sa = st.attn;

        MhcMixes amix = mhc_compute_mixes(x_gpu, st.attn_mhc, cfg, true);
        Array x_attn = mhc_pre_norm(x_gpu, amix.pre, st.input_layernorm, cfg.rms_norm_eps);

        // GPU attention path.
        Array qr = rms_norm(ernie55_linear(x_attn, sa.linear_q_down_proj, true, mx::bfloat16),
                            sa.q_layernorm, cfg.rms_norm_eps, mx::bfloat16);
        Array q_heads = mx::reshape(
            ernie55_linear(qr, sa.linear_q_up_proj, true, mx::bfloat16),
            {gamma, cfg.num_attention_heads, cfg.head_dim});
        Array q_norm = rms_norm(q_heads, std::nullopt, cfg.rms_norm_eps, mx::bfloat16);
        Array q_rot = apply_partial_rope_range(
            q_norm, plain_freqs, ctx_len, 1,
            cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, true, false);

        Array kv_blk = apply_partial_rope_range(
            rms_norm(ernie55_linear(x_attn, sa.linear_kv_proj, true, mx::bfloat16),
                     sa.kv_layernorm, cfg.rms_norm_eps, mx::bfloat16),
            plain_freqs, ctx_len, 1,
            cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, true, false);
        Array kv_hist = state.stage_rings[static_cast<size_t>(s)].read_recent_chronological(win);

        Array attn_bidir = dspark_swa_block_attention(
            q_rot, kv_hist, kv_blk, sa.attn_sink, cfg.head_dim, false);
        Array attn_causal = dspark_swa_block_attention(
            q_rot, kv_hist, kv_blk, sa.attn_sink, cfg.head_dim, true);
        Array o_vha = apply_vha_postmix(attn_bidir, sa.vha_postmix_U, sa.vha_postmix_V);
        Array o_inv = apply_partial_rope_range(
            o_vha, plain_freqs, ctx_len, 1,
            cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, true, true);

        // Host FP32 attention path on same x_attn.
        auto x_h = to_host_f32(x_attn);
        auto q_nw = to_host_f32(sa.q_layernorm);
        auto qr_h = host_rms_norm(
            host_linear(x_h, gamma, cfg.hidden_size, sa.linear_q_down_proj),
            gamma, cfg.q_lora_rank, &q_nw, cfg.rms_norm_eps);
        auto q_up_h = host_linear(qr_h, gamma, cfg.q_lora_rank, sa.linear_q_up_proj);
        auto q_norm_h = host_rms_norm(
            q_up_h, gamma * cfg.num_attention_heads, cfg.head_dim, nullptr, cfg.rms_norm_eps);
        auto q_rot_h = host_plain_interleaved_rope(
            q_norm_h, gamma, cfg.num_attention_heads, cfg.head_dim, ctx_len,
            cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.rope_theta, false);

        auto kv_nw = to_host_f32(sa.kv_layernorm);
        auto kv_blk_h = host_plain_interleaved_rope(
            host_rms_norm(host_linear(x_h, gamma, cfg.hidden_size, sa.linear_kv_proj),
                          gamma, cfg.head_dim, &kv_nw, cfg.rms_norm_eps),
            gamma, 1, cfg.head_dim, ctx_len,
            cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.rope_theta, false);

        auto sink_h = to_host_f32(sa.attn_sink);
        auto attn_h = host_swa_block_attn(
            q_rot_h, stage_hist_kv[static_cast<size_t>(s)], kv_blk_h, sink_h,
            gamma, cfg.num_attention_heads, cfg.head_dim, win);
        auto u_h = to_host_f32(sa.vha_postmix_U);
        auto v_h = to_host_f32(sa.vha_postmix_V);
        auto vha_h = host_vha_postmix(
            attn_h, u_h, v_h, gamma, cfg.num_attention_heads, cfg.head_dim, cfg.vha_rank);
        auto inv_h = host_plain_interleaved_rope(
            vha_h, gamma, cfg.num_attention_heads, cfg.head_dim, ctx_len,
            cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.rope_theta, true);

        const float err = max_abs_diff(to_host_f32(o_inv), inv_h);
        check(err < 0.04f, "test1: stage SWA+VHA+inv_rope output exceeds tolerance vs host FP32");

        // Bidirectional block visibility must differ from causal mask on non-final positions.
        const float bidir_vs_causal = max_abs_diff(to_host_f32(attn_bidir), to_host_f32(attn_causal));
        check(bidir_vs_causal > 1e-3f, "test1: bidirectional attention did not attend to future block slots");

        // Verify attn_sink sensitivity.
        Array bumped_sink = mx::add(sa.attn_sink, Array(4.0f, mx::float32));
        Array attn_sink_shifted = dspark_swa_block_attention(
            q_rot, kv_hist, kv_blk, bumped_sink, cfg.head_dim, false);
        check(max_abs_diff(to_host_f32(attn_bidir), to_host_f32(attn_sink_shifted)) > 1e-2f,
              "test1: attn_sink had no effect");

        // Advance x_gpu through rest of stage so all 3 stages are exercised on realistic states.
        Array wo_a = grouped_wo_a_project(o_inv, sa.linear_o_group_proj, true, mx::bfloat16);
        Array gate = mx::astype(
            mx::sigmoid(ernie55_linear(qr, sa.gate_proj, true, mx::float32)), mx::bfloat16);
        Array attn_proj = ernie55_linear(mx::multiply(wo_a, gate), sa.o_proj, true, mx::bfloat16);
        x_gpu = mhc_post_combine(x_gpu, attn_proj, amix.post, amix.comb);

        MhcMixes mmix = mhc_compute_mixes(x_gpu, st.mlp_mhc, cfg, true);
        Array x_mlp = mhc_pre_norm(x_gpu, mmix.pre, st.post_attention_layernorm, cfg.rms_norm_eps);
        Array mlp_out = latent_moe_forward(x_mlp, st.moe, cfg, true);
        x_gpu = mhc_post_combine(x_gpu, mlp_out, mmix.post, mmix.comb);
    }

    // Also verify end-to-end propose_dspark_block differs between bidirectional and causal.
    DsparkProposeOptions opt_bidir;
    opt_bidir.return_step_logits = true;
    auto prop_bidir = propose_dspark_block(
        cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax, state, anchor, opt_bidir);

    DsparkProposeOptions opt_causal = opt_bidir;
    opt_causal.causal_block_for_test = true;
    auto prop_causal = propose_dspark_block(
        cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax, state, anchor, opt_causal);

    check(prop_bidir.step_logits.has_value() && prop_causal.step_logits.has_value(),
          "test1: missing step_logits");
    check(max_abs_diff(to_host_f32(*prop_bidir.step_logits), to_host_f32(*prop_causal.step_logits)) > 1e-4f,
          "test1: full 3-stage bidirectional and causal logits unexpectedly identical");

    // Also verify gamma = 1 and empty-context (hist_len = 0) edge cases.
    {
        Ernie55DsparkState empty_state(cfg);
        DsparkProposeOptions opt_g1;
        opt_g1.gamma = 1;
        opt_g1.return_step_logits = true;
        auto p_empty = propose_dspark_block(
            cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax, empty_state, anchor, opt_g1);
        check(p_empty.draft_tokens.size() == 1 && p_empty.confidence_probs.size() == 1,
              "test1: gamma=1 empty context proposal shape mismatch");
        check(empty_state.committed_length() == 0, "test1: empty state mutated");
    }

    std::cout << "[PASS] test_3stage_swa_bidirectional_parity\n";
}

// ---------------------------------------------------------------------------
// Test 2: Markov Recursion + Post-Add MultiMax + Confidence Head vs Host FP32
// ---------------------------------------------------------------------------

void test_markov_multimax_confidence_parity() {
    auto f = make_fixture(2002);
    const auto& cfg = f.cfg;
    const int gamma = cfg.dspark_block_size;

    // Amplify lm_head and markov_w2 so raw logits span MultiMax breakpoints (0.37 .. 16).
    f.lm_head = make_dense_linear(cfg.vocab_size, cfg.hidden_size, 9101, 2.5f);
    f.dspark.markov_w2 = make_dense_linear(cfg.vocab_size, cfg.dspark_markov_rank, 9102, 2.5f);

    Ernie55DsparkState state(cfg);
    Array cap = make_bf16({20, 3 * cfg.hidden_size}, 2050, 0.35f);
    commit_context(cfg, f.dspark, state, cap, 0, true);

    const uint32_t anchor = 5;
    DsparkProposeOptions opts;
    opts.return_step_logits = true;
    opts.eval_confidence = true;
    auto prop = propose_dspark_block(
        cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax, state, anchor, opts);
    check(static_cast<int>(prop.draft_tokens.size()) == gamma, "test2: expected full gamma drafts");
    check(prop.step_logits.has_value(), "test2: missing step_logits");

    // Recompute backbone final x up to h_pre_norm and base_logits to isolate Markov + MultiMax + conf.
    std::vector<int32_t> blk_ids(static_cast<size_t>(gamma), cfg.dspark_noise_token_id);
    blk_ids[0] = static_cast<int32_t>(anchor);
    Array x = mhc_expand_streams(
        mx::take(f.embed_tokens, Array(blk_ids.data(), {gamma}, mx::int32), 0), cfg.hc_mult);
    const Array plain_freqs = detail::plain_inv_freqs_gpu(cfg.qk_rope_head_dim, cfg.rope_theta);
    for (int s = 0; s < cfg.dspark_num_stages; ++s) {
        const auto& st = f.dspark.stages[static_cast<size_t>(s)];
        const auto& sa = st.attn;
        MhcMixes amix = mhc_compute_mixes(x, st.attn_mhc, cfg, true);
        Array x_attn = mhc_pre_norm(x, amix.pre, st.input_layernorm, cfg.rms_norm_eps);
        Array qr = rms_norm(ernie55_linear(x_attn, sa.linear_q_down_proj, true, mx::bfloat16),
                            sa.q_layernorm, cfg.rms_norm_eps, mx::bfloat16);
        Array q_heads = mx::reshape(
            ernie55_linear(qr, sa.linear_q_up_proj, true, mx::bfloat16),
            {gamma, cfg.num_attention_heads, cfg.head_dim});
        Array q_rot = apply_partial_rope_range(
            rms_norm(q_heads, std::nullopt, cfg.rms_norm_eps, mx::bfloat16),
            plain_freqs, 20, 1, cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, true, false);
        Array kv_blk = apply_partial_rope_range(
            rms_norm(ernie55_linear(x_attn, sa.linear_kv_proj, true, mx::bfloat16),
                     sa.kv_layernorm, cfg.rms_norm_eps, mx::bfloat16),
            plain_freqs, 20, 1, cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, true, false);
        Array kv_hist = state.stage_rings[static_cast<size_t>(s)].read_recent_chronological(cfg.sliding_window);
        Array attn_out = dspark_swa_block_attention(q_rot, kv_hist, kv_blk, sa.attn_sink, cfg.head_dim, false);
        Array o_inv = apply_partial_rope_range(
            apply_vha_postmix(attn_out, sa.vha_postmix_U, sa.vha_postmix_V),
            plain_freqs, 20, 1, cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, true, true);
        Array wo_a = grouped_wo_a_project(o_inv, sa.linear_o_group_proj, true, mx::bfloat16);
        Array gate = mx::astype(
            mx::sigmoid(ernie55_linear(qr, sa.gate_proj, true, mx::float32)), mx::bfloat16);
        Array attn_proj = ernie55_linear(mx::multiply(wo_a, gate), sa.o_proj, true, mx::bfloat16);
        x = mhc_post_combine(x, attn_proj, amix.post, amix.comb);
        MhcMixes mmix = mhc_compute_mixes(x, st.mlp_mhc, cfg, true);
        Array x_mlp = mhc_pre_norm(x, mmix.pre, st.post_attention_layernorm, cfg.rms_norm_eps);
        x = mhc_post_combine(x, latent_moe_forward(x_mlp, st.moe, cfg, true), mmix.post, mmix.comb);
    }

    Array h_pre_norm = mhc_contract_collapse(x, f.dspark.mhc_contract, cfg, std::nullopt, true);
    Array h_normed = mx::fast::rms_norm(h_pre_norm, f.dspark.norm, cfg.rms_norm_eps);
    Array base_logits = ernie55_linear(h_normed, f.lm_head, true, mx::float32);

    auto h_pre_h = to_host_f32(h_pre_norm);
    auto base_h = to_host_f32(base_logits);
    auto w1_h = to_host_f32(f.dspark.markov_w1);  // [rank, vocab]
    auto w2_h = to_host_f32(f.dspark.markov_w2.weight);  // [vocab, rank]
    auto conf_w_h = to_host_f32(f.dspark.confidence_proj.weight);  // [1, D + rank]
    auto ranges_h = to_host_f32(f.multimax.ranges);
    auto ts_h = to_host_f32(f.multimax.ts);

    const float r_arr[4] = {ranges_h[0], ranges_h[1], ranges_h[2], ranges_h[3]};
    const float t_arr[4] = {ts_h[0], ts_h[1], ts_h[2], ts_h[3]};

    auto gpu_logits_h = to_host_f32(*prop.step_logits);
    uint32_t prev = anchor;
    float max_logit_err = 0.0f;
    float max_pre_add_diff = 0.0f;
    float max_conf_err = 0.0f;

    for (int j = 0; j < gamma; ++j) {
        std::vector<float> e_j(static_cast<size_t>(cfg.dspark_markov_rank));
        for (int r = 0; r < cfg.dspark_markov_rank; ++r) {
            e_j[static_cast<size_t>(r)] =
                w1_h[static_cast<size_t>(r) * cfg.vocab_size + prev];
        }

        uint32_t best_id = 0;
        float best_val = -std::numeric_limits<float>::infinity();
        for (int v = 0; v < cfg.vocab_size; ++v) {
            double bias = 0.0;
            for (int r = 0; r < cfg.dspark_markov_rank; ++r) {
                bias += static_cast<double>(w2_h[static_cast<size_t>(v) * cfg.dspark_markov_rank + r]) *
                        static_cast<double>(e_j[static_cast<size_t>(r)]);
            }
            const float b_val = base_h[static_cast<size_t>(j) * cfg.vocab_size + v];
            const float raw = b_val + static_cast<float>(bias);
            const float post_mm = host_multimax_scalar(raw, r_arr, t_arr);
            const float pre_mm = host_multimax_scalar(b_val, r_arr, t_arr) + static_cast<float>(bias);

            const float gpu_v = gpu_logits_h[static_cast<size_t>(j) * cfg.vocab_size + v];
            max_logit_err = std::max(max_logit_err, std::abs(gpu_v - post_mm));
            max_pre_add_diff = std::max(max_pre_add_diff, std::abs(gpu_v - pre_mm));

            if (post_mm > best_val) {
                best_val = post_mm;
                best_id = static_cast<uint32_t>(v);
            }
        }
        check(prop.draft_tokens[static_cast<size_t>(j)] == best_id,
              "test2: greedy Markov token mismatch vs host FP32");

        // Confidence head: sigmoid(w_conf . concat(h_pre_norm[j], e_j)).
        double clogit = 0.0;
        for (int d = 0; d < cfg.hidden_size; ++d) {
            clogit += static_cast<double>(conf_w_h[static_cast<size_t>(d)]) *
                      static_cast<double>(h_pre_h[static_cast<size_t>(j) * cfg.hidden_size + d]);
        }
        for (int r = 0; r < cfg.dspark_markov_rank; ++r) {
            clogit += static_cast<double>(conf_w_h[static_cast<size_t>(cfg.hidden_size + r)]) *
                      static_cast<double>(e_j[static_cast<size_t>(r)]);
        }
        const float cprob = static_cast<float>(1.0 / (1.0 + std::exp(-clogit)));
        max_conf_err = std::max(max_conf_err, std::abs(prop.confidence_probs[static_cast<size_t>(j)] - cprob));

        prev = best_id;
    }

    check(max_logit_err < 1e-3f, "test2: post-add MultiMax logits exceed tolerance vs host FP32");
    check(max_pre_add_diff > 1e-2f, "test2: MultiMax was not distinguishable from pre-add MultiMax");
    check(max_conf_err < 1e-3f, "test2: confidence_head probs exceed tolerance vs host FP32");

    // Verify optional confidence early-stop threshold truncates at first step below threshold.
    const float min_prob = *std::min_element(prop.confidence_probs.begin(), prop.confidence_probs.end());
    const float max_prob = *std::max_element(prop.confidence_probs.begin(), prop.confidence_probs.end());
    if (max_prob > min_prob + 1e-4f) {
        const float mid_thresh = 0.5f * (min_prob + max_prob);
        int expected_keep = gamma;
        for (int j = 0; j < gamma; ++j) {
            if (prop.confidence_probs[static_cast<size_t>(j)] < mid_thresh) {
                expected_keep = j;
                break;
            }
        }
        DsparkProposeOptions opts_t = opts;
        opts_t.confidence_threshold = mid_thresh;
        auto prop_t = propose_dspark_block(
            cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax, state, anchor, opts_t);
        check(static_cast<int>(prop_t.draft_tokens.size()) == expected_keep,
              "test2: confidence_threshold truncation length mismatch");
        check(prop_t.raw_block_size == gamma, "test2: raw_block_size changed under threshold");
        for (int j = 0; j < expected_keep; ++j) {
            check(prop_t.draft_tokens[static_cast<size_t>(j)] == prop.draft_tokens[static_cast<size_t>(j)],
                  "test2: truncated prefix tokens mismatch");
        }
    }

    f.dspark.confidence_proj = LinearWeight::make_dense(mx::full(
        {1, cfg.hidden_size + cfg.dspark_markov_rank}, std::numeric_limits<float>::quiet_NaN()));
    for (float temperature : {0.0f, 0.8f}) {
        auto nan_opts = opts;
        nan_opts.temperature = temperature;
        nan_opts.confidence_threshold = 0.01f;
        const auto nan_prop = propose_dspark_block(
            cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax, state, anchor, nan_opts);
        check(nan_prop.raw_block_size == gamma && nan_prop.draft_tokens.empty() &&
              !nan_prop.confidence_probs.empty() && std::isnan(nan_prop.confidence_probs.front()),
              "NaN confidence truncates both greedy and sampled drafts");
    }

    std::cout << "[PASS] test_markov_multimax_confidence_parity\n";
}

// ---------------------------------------------------------------------------
// Test 3: Ring Isolation and 0-ULP Truncate / COW Restore Reversibility
// ---------------------------------------------------------------------------

void test_ring_isolation_and_rollback() {
    auto f = make_fixture(3003);
    const auto& cfg = f.cfg;

    Ernie55DsparkState state(cfg, 16);
    const int base_len = 135;  // crosses sliding_window = 128
    Array cap_init = make_bf16({base_len, 3 * cfg.hidden_size}, 3100, 0.3f);
    commit_context(cfg, f.dspark, state, cap_init, 0, true);
    check(state.committed_length() == base_len, "test3: base length mismatch");

    auto snapshot_rings = [&](const Ernie55DsparkState& st) {
        std::vector<std::vector<uint16_t>> snaps;
        for (int s = 0; s < cfg.dspark_num_stages; ++s) {
            snaps.push_back(to_host_bf16_bits(
                st.stage_rings[static_cast<size_t>(s)].read_recent_chronological(cfg.sliding_window)));
        }
        return snaps;
    };

    const auto snap_base = snapshot_rings(state);

    // Run greedy and sampled draft proposals: committed rings must stay 0-bit-diff identical.
    DsparkProposeOptions opt_g;
    opt_g.return_step_logits = true;
    auto prop_base = propose_dspark_block(
        cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax, state, 11, opt_g);

    DsparkProposeOptions opt_s = opt_g;
    opt_s.temperature = 0.75f;
    opt_s.sample_seed = 777;
    (void)propose_dspark_block(
        cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax, state, 29, opt_s);

    check(state.committed_length() == base_len, "test3: draft mutated committed length");
    check(snapshot_rings(state) == snap_base, "test3: draft polluted committed context rings");

    // Capture COW mark at 135, commit 10 rows (within slack=16), then zero-copy truncate back.
    Ernie55DsparkMark mark_135 = state.capture_mark();
    Array cap_extra10 = make_bf16({10, 3 * cfg.hidden_size}, 3200, 0.3f);
    commit_context(cfg, f.dspark, state, cap_extra10, base_len, true);
    check(state.committed_length() == base_len + 10, "test3: extra10 commit length mismatch");
    check(snapshot_rings(state) != snap_base, "test3: ring did not change after commit");

    state.truncate(base_len);
    check(state.committed_length() == base_len, "test3: length mismatch after truncate");
    check(snapshot_rings(state) == snap_base, "test3: truncate was not 0-ULP reversible");

    auto prop_after_trunc = propose_dspark_block(
        cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax, state, 11, opt_g);
    check(prop_after_trunc.draft_tokens == prop_base.draft_tokens,
          "test3: draft tokens differed after truncate");
    check(to_host_f32(*prop_after_trunc.step_logits) == to_host_f32(*prop_base.step_logits),
          "test3: draft logits differed after truncate");

    // Commit 40 rows (beyond slack=16): truncate must refuse and restore_mark must recover 0-ULP.
    Array cap_extra40 = make_bf16({40, 3 * cfg.hidden_size}, 3300, 0.3f);
    commit_context(cfg, f.dspark, state, cap_extra40, base_len, true);
    check(state.committed_length() == base_len + 40, "test3: extra40 commit length mismatch");
    check_throws_logic([&] { state.truncate(base_len); },
                       "test3: truncate beyond slack should throw");

    state.restore_mark(mark_135);
    check(state.committed_length() == base_len, "test3: length mismatch after restore_mark");
    check(snapshot_rings(state) == snap_base, "test3: restore_mark was not 0-ULP reversible");

    auto prop_after_restore = propose_dspark_block(
        cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax, state, 11, opt_g);
    check(prop_after_restore.draft_tokens == prop_base.draft_tokens,
          "test3: draft tokens differed after restore_mark");
    check(to_host_f32(*prop_after_restore.step_logits) == to_host_f32(*prop_base.step_logits),
          "test3: draft logits differed after restore_mark");

    // Verify large single-shot commit (T = 200 > ring_size = 144) matches chunked commits 0-ULP.
    {
        const int long_t = 200;
        Array cap_long = make_bf16({long_t, 3 * cfg.hidden_size}, 3400, 0.3f);
        Ernie55DsparkState st_one(cfg, 16);
        Ernie55DsparkState st_chunk(cfg, 16);
        commit_context(cfg, f.dspark, st_one, cap_long, 0, true);
        for (int off = 0; off < long_t; off += 50) {
            Array sub = mx::slice(cap_long, {off, 0}, {off + 50, 3 * cfg.hidden_size});
            commit_context(cfg, f.dspark, st_chunk, sub, off, true);
        }
        check(st_one.committed_length() == long_t && st_chunk.committed_length() == long_t,
              "test3: long commit length mismatch");
        check(snapshot_rings(st_one) == snapshot_rings(st_chunk),
              "test3: T > ring_size single commit differed from chunked commits");
    }

    std::cout << "[PASS] test_ring_isolation_and_rollback\n";
}

// ---------------------------------------------------------------------------
// Test 4: Greedy 0-Bit-Diff Verify Loop and Sampled Rejection/Bonus Verification
// ---------------------------------------------------------------------------

// Deterministic synthetic target oracle producing per-position logits and captures.
struct SyntheticTargetOracle {
    int vocab = 64;
    int cap_dim = 192;

    Array capture_row(int pos, uint32_t tok) const {
        return make_bf16({1, cap_dim},
                         700001u + static_cast<uint32_t>(pos) * 131u + tok * 17u, 0.3f);
    }

    Array captures_for(int start_pos, const std::vector<uint32_t>& toks) const {
        std::vector<Array> rows;
        rows.reserve(toks.size());
        for (size_t i = 0; i < toks.size(); ++i) {
            rows.push_back(capture_row(start_pos + static_cast<int>(i), toks[i]));
        }
        return rows.size() == 1 ? rows[0] : mx::concatenate(rows, 0);
    }

    // Build [N, vocab] logits whose argmax at row i is forced_argmax[i].
    Array logits_with_argmax(const std::vector<uint32_t>& forced_argmax, uint32_t seed) const {
        const int n = static_cast<int>(forced_argmax.size());
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-2.0f, 1.0f);
        std::vector<float> buf(static_cast<size_t>(n) * vocab);
        for (int i = 0; i < n; ++i) {
            for (int v = 0; v < vocab; ++v) {
                buf[static_cast<size_t>(i) * vocab + v] = dist(rng);
            }
            buf[static_cast<size_t>(i) * vocab + forced_argmax[static_cast<size_t>(i)]] = 8.0f;
        }
        return Array(buf.data(), {n, vocab}, mx::float32);
    }
};

void test_greedy_and_sampled_verify() {
    auto f = make_fixture(4004);
    const auto& cfg = f.cfg;
    SyntheticTargetOracle oracle{cfg.vocab_size, 3 * cfg.hidden_size};

    // Start at pos 124 so the greedy loop crosses the 128-token SWA boundary.
    const int init_len = 124;
    std::vector<uint32_t> init_toks(static_cast<size_t>(init_len));
    for (int i = 0; i < init_len; ++i) {
        init_toks[static_cast<size_t>(i)] = static_cast<uint32_t>((i * 5 + 3) % cfg.vocab_size);
    }
    Array init_caps = oracle.captures_for(0, init_toks);

    Ernie55DsparkState spec_state(cfg);
    Ernie55DsparkState ref_state(cfg);
    commit_context(cfg, f.dspark, spec_state, init_caps, 0, true);
    commit_context(cfg, f.dspark, ref_state, init_caps, 0, true);

    uint32_t anchor = 9;
    std::vector<uint32_t> spec_emitted;
    std::vector<uint32_t> ref_emitted;

    // 4 greedy verify rounds: first reject (0), partial accept (3), full accept (7), partial (2).
    const std::array<int, 4> target_accepts = {0, 3, cfg.dspark_block_size, 2};
    for (size_t round = 0; round < target_accepts.size(); ++round) {
        const int base_pos = spec_state.committed_length();
        auto prop = propose_dspark_block(
            cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax, spec_state, anchor);
        const int k = static_cast<int>(prop.draft_tokens.size());
        check(k == cfg.dspark_block_size, "test4: expected full draft block");

        const int want_acc = target_accepts[round];
        std::vector<uint32_t> verify_inputs;
        verify_inputs.reserve(static_cast<size_t>(k + 1));
        verify_inputs.push_back(anchor);
        verify_inputs.insert(verify_inputs.end(), prop.draft_tokens.begin(), prop.draft_tokens.end());

        std::vector<uint32_t> target_argmax(static_cast<size_t>(k + 1));
        for (int i = 0; i < k; ++i) {
            if (i < want_acc) {
                target_argmax[static_cast<size_t>(i)] = prop.draft_tokens[static_cast<size_t>(i)];
            } else {
                target_argmax[static_cast<size_t>(i)] =
                    (prop.draft_tokens[static_cast<size_t>(i)] + 1u + static_cast<uint32_t>(round)) %
                    static_cast<uint32_t>(cfg.vocab_size);
            }
        }
        target_argmax[static_cast<size_t>(k)] =
            static_cast<uint32_t>((anchor + 17u + round) % static_cast<uint32_t>(cfg.vocab_size));

        Array target_logits = oracle.logits_with_argmax(target_argmax, 8000u + static_cast<uint32_t>(round));
        Array verify_caps = oracle.captures_for(base_pos, verify_inputs);

        auto vres = verify_dspark_greedy(prop.draft_tokens, target_logits, base_pos);
        check(vres.accepted_drafts == want_acc, "test4: accepted_drafts mismatch");
        check(vres.kept_verify_rows == want_acc + 1, "test4: kept_verify_rows mismatch");
        check(vres.new_committed_len == base_pos + want_acc + 1, "test4: new_committed_len mismatch");
        check(static_cast<int>(vres.emitted_tokens.size()) == want_acc + 1, "test4: emitted count mismatch");

        // Zero-rerun commit of accepted prefix [anchor, accepted_0 .. accepted_{want_acc-1}].
        Array accepted_caps = mx::slice(
            verify_caps, {0, 0}, {vres.kept_verify_rows, verify_caps.shape(1)});
        commit_context(cfg, f.dspark, spec_state, accepted_caps, base_pos, true);
        check(spec_state.committed_length() == vres.new_committed_len,
              "test4: spec_state length mismatch after accepted prefix commit");

        // Non-speculative ground-truth reference: step token by token.
        uint32_t cur_tok = anchor;
        for (int step = 0; step < vres.kept_verify_rows; ++step) {
            Array one_cap = oracle.capture_row(base_pos + step, cur_tok);
            commit_context(cfg, f.dspark, ref_state, one_cap, base_pos + step, true);
            const uint32_t next_tok = target_argmax[static_cast<size_t>(step)];
            ref_emitted.push_back(next_tok);
            cur_tok = next_tok;
        }
        spec_emitted.insert(spec_emitted.end(),
                            vres.emitted_tokens.begin(), vres.emitted_tokens.end());
        anchor = vres.next_anchor;
    }

    // 0-bit-diff token sequence and 0-bit-diff committed rings across 128 boundary.
    check(spec_emitted == ref_emitted, "test4: greedy speculative tokens differed from reference");
    check(spec_state.committed_length() == ref_state.committed_length(),
          "test4: committed length differed from reference");
    check(spec_state.committed_length() > 128, "test4: did not cross 128 SWA boundary");
    for (int s = 0; s < cfg.dspark_num_stages; ++s) {
        auto a_bits = to_host_bf16_bits(
            spec_state.stage_rings[static_cast<size_t>(s)].read_recent_chronological(cfg.sliding_window));
        auto b_bits = to_host_bf16_bits(
            ref_state.stage_rings[static_cast<size_t>(s)].read_recent_chronological(cfg.sliding_window));
        check(a_bits == b_bits, "test4: speculative committed ring bits differed from token-by-token reference");
    }

    // Verify lowest-ID tie-breaking in greedy readout.
    {
        std::vector<float> tie_logits(static_cast<size_t>(2) * cfg.vocab_size, 0.0f);
        tie_logits[4] = 5.0f;
        tie_logits[12] = 5.0f;  // tie at row 0 -> lowest ID 4 must win
        tie_logits[cfg.vocab_size + 2] = 3.0f;
        tie_logits[cfg.vocab_size + 10] = 3.0f;  // tie at row 1 -> lowest ID 2 must win
        Array tie_arr(tie_logits.data(), {2, cfg.vocab_size}, mx::float32);
        auto tres = verify_dspark_greedy({4u}, tie_arr, 100);
        check(tres.accepted_drafts == 1 && tres.emitted_tokens == std::vector<uint32_t>({4u, 2u}),
              "test4: greedy lowest-ID tie-breaking failed");
    }

    // Sampled draft + verify deterministic replay and boundary checks.
    DsparkProposeOptions sopt;
    sopt.temperature = 0.8f;
    sopt.sample_seed = 20261210ULL;
    auto sp1 = propose_dspark_block(
        cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax, spec_state, anchor, sopt);
    auto sp2 = propose_dspark_block(
        cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax, spec_state, anchor, sopt);
    check(sp1.draft_tokens == sp2.draft_tokens, "test4: sampled propose not deterministic for same seed");
    check(sp1.step_logits.has_value(), "test4: sampled propose missing step_logits");

    // Case A: identical distribution p == q must accept all K drafts and emit a bonus token.
    {
        Array bonus_row = make_f32({1, cfg.vocab_size}, 9901, 1.0f);
        Array target_same = mx::concatenate({*sp1.step_logits, bonus_row}, 0);
        auto sv1 = verify_dspark_sampled(
            sp1.draft_tokens, *sp1.step_logits, target_same, 0.8f, 200, 12345ULL);
        auto sv2 = verify_dspark_sampled(
            sp1.draft_tokens, *sp1.step_logits, target_same, 0.8f, 200, 12345ULL);
        check(sv1.accepted_drafts == cfg.dspark_block_size,
              "test4: identical p==q must accept all K drafts");
        check(sv1.kept_verify_rows == cfg.dspark_block_size + 1,
              "test4: identical p==q kept_verify_rows mismatch");
        check(sv1.emitted_tokens == sv2.emitted_tokens,
              "test4: sampled verify not deterministic for same seed");
    }

    // Case B: disjoint support must reject draft 0 and emit the target support token.
    {
        const uint32_t forced_v = (sp1.draft_tokens[0] + 1u) % static_cast<uint32_t>(cfg.vocab_size);
        std::vector<float> t_disjoint(
            static_cast<size_t>(cfg.dspark_block_size + 1) * cfg.vocab_size, -40.0f);
        for (int i = 0; i <= cfg.dspark_block_size; ++i) {
            t_disjoint[static_cast<size_t>(i) * cfg.vocab_size + forced_v] = 20.0f;
        }
        Array t_arr(t_disjoint.data(), {cfg.dspark_block_size + 1, cfg.vocab_size}, mx::float32);
        auto sv_rej = verify_dspark_sampled(
            sp1.draft_tokens, *sp1.step_logits, t_arr, 1.0f, 200, 54321ULL);
        check(sv_rej.accepted_drafts == 0, "test4: disjoint support must reject first draft");
        check(sv_rej.kept_verify_rows == 1, "test4: disjoint support kept_verify_rows must be 1");
        check(sv_rej.emitted_tokens.size() == 1 && sv_rej.emitted_tokens[0] == forced_v,
              "test4: disjoint support residual correction emitted wrong token");
    }

    // Case C: Monte Carlo unbiasedness check (marginal of rejection+residual equals target p).
    {
        const float q_raw[4] = {1.2f, 0.4f, -0.5f, 0.1f};
        const float p_raw[8] = {0.2f, 1.1f, 0.8f, -0.4f, 0.0f, 0.0f, 0.0f, 0.0f};
        Array q_arr(q_raw, {1, 4}, mx::float32);
        Array p_arr(p_raw, {2, 4}, mx::float32);
        auto q_probs = detail::softmax_probs_f64(q_raw, 4, 1.0f);
        auto p_probs = detail::softmax_probs_f64(p_raw, 4, 1.0f);

        std::mt19937_64 draft_rng(11111ULL);
        std::mt19937_64 ver_rng(22222ULL);
        std::array<int, 4> counts = {0, 0, 0, 0};
        constexpr int kTrials = 4000;
        for (int t = 0; t < kTrials; ++t) {
            uint32_t d_tok = detail::sample_categorical(q_probs, draft_rng);
            auto r = verify_dspark_sampled({d_tok}, q_arr, p_arr, 1.0f, 0, ver_rng);
            counts[r.emitted_tokens[0]]++;
        }
        for (int v = 0; v < 4; ++v) {
            const double emp = static_cast<double>(counts[static_cast<size_t>(v)]) / kTrials;
            check(std::abs(emp - p_probs[static_cast<size_t>(v)]) < 0.025,
                  "test4: sampled rejection+residual marginal deviates from target distribution");
        }
    }

    // Case D: K == 0 (empty draft list, e.g. early-stopped by confidence threshold).
    {
        Array one_row = oracle.logits_with_argmax({23u}, 9955);
        auto gv0 = verify_dspark_greedy({}, one_row, 50);
        check(gv0.accepted_drafts == 0 && gv0.kept_verify_rows == 1 &&
              gv0.new_committed_len == 51 && gv0.emitted_tokens == std::vector<uint32_t>({23u}),
              "test4: greedy K==0 verify failed");
        Array empty_d = mx::zeros({0, cfg.vocab_size}, mx::float32);
        auto sv0 = verify_dspark_sampled({}, empty_d, one_row, 0.8f, 50, 99ULL);
        check(sv0.accepted_drafts == 0 && sv0.kept_verify_rows == 1 &&
              sv0.new_committed_len == 51 && sv0.emitted_tokens.size() == 1,
              "test4: sampled K==0 verify failed");
    }

    std::cout << "[PASS] test_greedy_and_sampled_verify\n";
}

void test_finish_weights_parity() {
    auto f = make_fixture(2026, true);
    auto packed = f.dspark;
    for (auto& stage : f.dspark.stages) {
        stage.attn.linear_o_group_proj.stacked = LinearWeight{};
    }
    packed.finish_weights();
    check(packed.nbytes() == f.dspark.nbytes(), "DSpark packing preserves resident bytes");
    for (const auto& stage : packed.stages) {
        check(stage.attn.packed_qkv.out_dim == f.cfg.q_lora_rank + f.cfg.head_dim &&
              stage.moe.packed_latent_shared.out_dim == 3 * f.cfg.moe_latent_size &&
              stage.attn_mhc.mapping_proj_t && stage.mlp_mhc.mapping_proj_t &&
              stage.attn_mhc.mapping_proj.ndim() == 0 && stage.mlp_mhc.mapping_proj.ndim() == 0,
              "DSpark finish packs the three stages and releases original mHC weights");
    }

    Ernie55DsparkState raw_state(f.cfg);
    Ernie55DsparkState packed_state(f.cfg);
    auto captures = make_bf16({16, 3 * f.cfg.hidden_size}, 2027, 0.35f);
    commit_context(f.cfg, f.dspark, raw_state, captures, 0, true);
    commit_context(f.cfg, packed, packed_state, captures, 0, true);
    for (int stage = 0; stage < f.cfg.dspark_num_stages; ++stage) {
        const auto index = static_cast<size_t>(stage);
        check(to_host_bf16_bits(raw_state.stage_rings[index].read_recent_chronological(16)) ==
              to_host_bf16_bits(packed_state.stage_rings[index].read_recent_chronological(16)),
              "DSpark packed KV commit is 0 ULP");
    }
    DsparkProposeOptions opts;
    opts.return_step_logits = true;
    auto raw = propose_dspark_block(
        f.cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax, raw_state, 9u, opts);
    auto fused = propose_dspark_block(
        f.cfg, packed, f.embed_tokens, f.lm_head, &f.multimax, packed_state, 9u, opts);
    check(raw.draft_tokens.size() == static_cast<size_t>(f.cfg.dspark_block_size) &&
          raw.draft_tokens == fused.draft_tokens && raw.step_logits && fused.step_logits,
          "DSpark packed draft tokens match across all Markov steps");
    const auto raw_logits = to_host_f32(*raw.step_logits);
    const auto fused_logits = to_host_f32(*fused.step_logits);
    check(raw_logits.size() == fused_logits.size() &&
          std::memcmp(raw_logits.data(), fused_logits.data(), raw_logits.size() * sizeof(float)) == 0,
          "DSpark packed FP32 step logits match at 0 ULP");
    check(raw.confidence_logits.size() == fused.confidence_logits.size() &&
          std::memcmp(raw.confidence_logits.data(), fused.confidence_logits.data(),
                      raw.confidence_logits.size() * sizeof(float)) == 0,
          "DSpark packed FP32 confidence matches at 0 ULP");
    std::cout << "[PASS] test_finish_weights_parity\n";
}

struct ScopedEnv {
    const char* name;
    bool had_prev = false;
    std::string prev;

    ScopedEnv(const char* key, const char* value) : name(key) {
        if (const char* cur = std::getenv(key); cur != nullptr) {
            had_prev = true;
            prev = cur;
        }
        if (value != nullptr) {
            setenv(key, value, 1);
        } else {
            unsetenv(key);
        }
    }

    ~ScopedEnv() {
        if (had_prev) {
            setenv(name, prev.c_str(), 1);
        } else {
            unsetenv(name);
        }
    }
};

void test_fused_ops_dspark_e2e_parity() {
    // Build a DSpark fixture with production attention head geometry (H=64, D=512,
    // nope=448, rope=64) so all four DSpark fused kernels dispatch on every stage.
    SyntheticDsparkFixture f;
    f.cfg = make_mini_dspark_config();
    f.cfg.hidden_size = 64;
    f.cfg.num_attention_heads = 64;
    f.cfg.head_dim = 512;
    f.cfg.v_head_dim = 512;
    f.cfg.qk_nope_head_dim = 448;
    f.cfg.qk_rope_head_dim = 64;
    f.cfg.q_lora_rank = 32;
    f.cfg.vha_rank = 16;
    f.cfg.o_groups = 8;
    f.cfg.o_lora_rank = 8;
    f.cfg.moe_latent_size = 64;
    f.cfg.moe_intermediate_size = 64;
    f.cfg.validate();
    const auto& cfg = f.cfg;

    const uint32_t seed = 202612u;
    f.embed_tokens = make_bf16({cfg.vocab_size, cfg.hidden_size}, seed + 100, 0.4f);
    f.lm_head = make_dense_linear(cfg.vocab_size, cfg.hidden_size, seed + 101, 0.25f);
    const float r_vals[4] = {15.625f, 15.9375f, 8.75f, 0.3671875f};
    const float t_vals[4] = {-0.1337890625f, 0.279296875f, -0.09765625f, -0.0301513671875f};
    f.multimax.ranges = mx::astype(Array(r_vals, {4}, mx::float32), mx::bfloat16);
    f.multimax.ts = mx::astype(Array(t_vals, {4}, mx::float32), mx::bfloat16);
    const int cap_in = static_cast<int>(cfg.dspark_target_layer_ids.size()) * cfg.hidden_size;
    f.dspark.feature_projection = make_dense_linear(cfg.hidden_size, cap_in, seed + 200, 0.12f);
    f.dspark.feature_norm = make_pos_bf16({cfg.hidden_size}, seed + 201);
    f.dspark.stages.resize(static_cast<size_t>(cfg.dspark_num_stages));
    for (int s = 0; s < cfg.dspark_num_stages; ++s) {
        const uint32_t sb = seed + 1000u * static_cast<uint32_t>(s + 1);
        auto& st = f.dspark.stages[static_cast<size_t>(s)];
        st.attn_mhc = make_mhc_weights(cfg, sb + 10);
        st.input_layernorm = make_pos_bf16({cfg.hidden_size}, sb + 20);
        auto& sa = st.attn;
        sa.linear_q_down_proj = make_dense_linear(cfg.q_lora_rank, cfg.hidden_size, sb + 30, 0.15f);
        sa.q_layernorm = make_pos_bf16({cfg.q_lora_rank}, sb + 31);
        sa.linear_q_up_proj = make_dense_linear(
            cfg.num_attention_heads * cfg.head_dim, cfg.q_lora_rank, sb + 32, 0.08f);
        sa.linear_kv_proj = make_dense_linear(cfg.head_dim, cfg.hidden_size, sb + 33, 0.15f);
        sa.kv_layernorm = make_pos_bf16({cfg.head_dim}, sb + 34);
        sa.attn_sink = make_f32({cfg.num_attention_heads}, sb + 35, 0.8f);
        sa.vha_postmix_U = make_bf16({cfg.num_attention_heads, cfg.vha_rank}, sb + 36, 0.2f);
        sa.vha_postmix_V = make_bf16({cfg.num_attention_heads, cfg.vha_rank}, sb + 37, 0.2f);
        sa.linear_o_group_proj = GroupedLinearWeight::make_dense_grouped(
            make_bf16({cfg.o_groups, cfg.o_lora_rank, cfg.hca_o_group_in_dim()}, sb + 38, 0.08f));
        sa.gate_proj = make_dense_linear(
            cfg.hca_o_group_total_out_dim(), cfg.q_lora_rank, sb + 39, 0.2f);
        sa.o_proj = make_dense_linear(
            cfg.hidden_size, cfg.hca_o_group_total_out_dim(), sb + 40, 0.12f);
        st.mlp_mhc = make_mhc_weights(cfg, sb + 50);
        st.post_attention_layernorm = make_pos_bf16({cfg.hidden_size}, sb + 60);
        st.moe = make_latent_moe(cfg, sb + 70);
    }
    f.dspark.mhc_contract = make_mhc_contract(cfg, seed + 5000);
    f.dspark.norm = make_pos_bf16({cfg.hidden_size}, seed + 5010);
    f.dspark.markov_w1 = make_bf16({cfg.dspark_markov_rank, cfg.vocab_size}, seed + 5020, 0.25f);
    f.dspark.markov_w2 = make_dense_linear(cfg.vocab_size, cfg.dspark_markov_rank, seed + 5030, 0.2f);
    f.dspark.confidence_proj = make_dense_linear(
        1, cfg.hidden_size + cfg.dspark_markov_rank, seed + 5040, 0.2f);

    Ernie55DsparkState state(cfg);
    auto captures = make_bf16({8, cap_in}, seed + 6000, 0.35f);
    commit_context(cfg, f.dspark, state, captures, 0, true);
    state.total_tokens = 1000000;

    DsparkProposeOptions opts;
    opts.return_step_logits = true;
    opts.eval_confidence = true;

    DsparkProposal unfused;
    {
        ScopedEnv env_off("VESPERFORGE_ERNIE55_FUSED_OPS", "0");
        const uint64_t b_vha = vha_fused_dispatches;
        const uint64_t b_q = hca_q_rms_rope_dispatches;
        const uint64_t b_gate = gate_sigmoid_mul_dispatches;
        const uint64_t b_add2 = mhc_post_combine_add2_dispatches;
        unfused = propose_dspark_block(
            cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax, state, 7u, opts);
        check(vha_fused_dispatches == b_vha &&
              hca_q_rms_rope_dispatches == b_q &&
              gate_sigmoid_mul_dispatches == b_gate &&
              mhc_post_combine_add2_dispatches == b_add2,
              "DSpark with VESPERFORGE_ERNIE55_FUSED_OPS=0 must not dispatch fused ops");
    }

    DsparkProposal fused;
    {
        ScopedEnv env_on("VESPERFORGE_ERNIE55_FUSED_OPS", "1");
        const uint64_t b_vha = vha_fused_dispatches;
        const uint64_t b_q = hca_q_rms_rope_dispatches;
        const uint64_t b_gate = gate_sigmoid_mul_dispatches;
        const uint64_t b_add2 = mhc_post_combine_add2_dispatches;
        fused = propose_dspark_block(
            cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax, state, 7u, opts);
        const uint64_t stages = static_cast<uint64_t>(cfg.dspark_num_stages);
        check(vha_fused_dispatches == b_vha + stages,
              "DSpark fused must dispatch VHA+invRoPE once per stage");
        check(hca_q_rms_rope_dispatches == b_q + stages,
              "DSpark fused must dispatch HCA Q RMS+RoPE once per stage");
        check(gate_sigmoid_mul_dispatches == b_gate + stages,
              "DSpark fused must dispatch gate_sigmoid_bf16_mul once per stage");
        check(mhc_post_combine_add2_dispatches == b_add2 + stages,
              "DSpark fused must dispatch mhc_post_combine_add2 once per stage");
    }

    check(fused.draft_tokens == unfused.draft_tokens,
          "DSpark fused vs unfused draft tokens mismatch at 1M pos");
    check(fused.step_logits.has_value() && unfused.step_logits.has_value(),
          "DSpark step_logits missing");
    const auto fused_logits = to_host_f32(*fused.step_logits);
    const auto unfused_logits = to_host_f32(*unfused.step_logits);
    check(fused_logits.size() == unfused_logits.size() &&
          std::memcmp(fused_logits.data(), unfused_logits.data(),
                      fused_logits.size() * sizeof(float)) == 0,
          "DSpark fused vs unfused FP32 step logits must match at 0 ULP");
    check(fused.confidence_logits.size() == unfused.confidence_logits.size() &&
          std::memcmp(fused.confidence_logits.data(), unfused.confidence_logits.data(),
                      fused.confidence_logits.size() * sizeof(float)) == 0,
          "DSpark fused vs unfused confidence logits must match at 0 ULP");
    std::cout << "[PASS] test_fused_ops_dspark_e2e_parity\n";
}

struct ScopedEnvVarDspark {
    std::string name;
    std::optional<std::string> prev;
    ScopedEnvVarDspark(const char* key, const char* value) : name(key) {
        if (const char* old = std::getenv(key)) {
            prev = std::string(old);
        }
        if (value) {
            setenv(key, value, 1);
        } else {
            unsetenv(key);
        }
    }
    ~ScopedEnvVarDspark() {
        if (prev) {
            setenv(name.c_str(), prev->c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }
};

struct ScopedDeviceDspark {
    mx::Device prev;
    explicit ScopedDeviceDspark(mx::Device next) : prev(mx::default_device()) {
        mx::set_default_device(next);
    }
    ~ScopedDeviceDspark() { mx::set_default_device(prev); }
};

Array make_bf16_u16_dspark(const std::vector<uint16_t>& bits, const mx::Shape& shape) {
    auto buf = mx::allocator::malloc(bits.size() * sizeof(uint16_t));
    std::memcpy(buf.buffer().raw_ptr(), bits.data(), bits.size() * sizeof(uint16_t));
    return Array(std::move(buf), shape, mx::bfloat16);
}

bool bytes_equal_dspark(const Array& a, const Array& b) {
    Array ac = mx::contiguous(a);
    Array bc = mx::contiguous(b);
    mx::eval(ac, bc);
    mx::synchronize();
    return ac.shape() == bc.shape() && ac.dtype() == bc.dtype() && ac.nbytes() == bc.nbytes() &&
           std::memcmp(ac.data<void>(), bc.data<void>(), ac.nbytes()) == 0;
}

void test_dspark_fused_fold_and_readout_0ulp_and_guards() {
    if (mx::default_device() != mx::Device::gpu) {
        return;
    }

    // (a) Bounded finite rows, separate extreme rows, and isolated qNaN rows.
    {
        constexpr int n = 17;
        constexpr int hc = 4;
        constexpr int d = 132;
        std::vector<uint16_t> fin_bits(static_cast<size_t>(n) * hc * d);
        uint32_t s = 20261224u;
        static constexpr uint16_t kBounded[] = {0x3f80, 0xbf80, 0x3f00, 0xbf00, 0x4040, 0xc040, 0x3d80, 0xbd80};
        for (auto& v : fin_bits) {
            s = s * 1664525u + 1013904223u;
            v = kBounded[(s >> 16) % 8];
        }
        Array x_bounded = make_bf16_u16_dspark(fin_bits, {n, hc, d});

        // Row-isolated extremes: subnormals, +/-0.0, +BF16_MAX, -BF16_MAX, +/-Inf.
        std::vector<uint16_t> ext_bits = fin_bits;
        auto fill_row = [&](int r, uint16_t val) {
            for (int c = 0; c < hc * d; ++c) {
                ext_bits[static_cast<size_t>(r) * hc * d + static_cast<size_t>(c)] = val;
            }
        };
        fill_row(0, 0x0001); // +min subnormal
        fill_row(1, 0x8001); // -min subnormal
        fill_row(2, 0x8000); // -0.0
        fill_row(3, 0x0000); // +0.0
        fill_row(4, 0x7f7f); // +BF16_MAX
        fill_row(5, 0xff7f); // -BF16_MAX
        fill_row(6, 0x7f80); // +Inf
        fill_row(7, 0xff80); // -Inf
        Array x_ext = make_bf16_u16_dspark(ext_bits, {n, hc, d});

        // Non-power-of-2 hc=3 verifies host IEEE-754 inv_hc exactness.
        Array x_hc3 = mx::random::normal({5, 3, 64}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(9115));

        std::vector<uint16_t> nan_bits = fin_bits;
        nan_bits[3 * hc * d + 5] = 0x7fc0;
        nan_bits[7 * hc * d + d + 11] = 0x7fc1;
        nan_bits[11 * hc * d + 2 * d + 19] = 0xffc0;
        Array x_nan = make_bf16_u16_dspark(nan_bits, {n, hc, d});
        mx::eval(x_bounded, x_ext, x_hc3, x_nan);
        mx::synchronize();

        auto run_pair = [](const Array& x, uint64_t& fused_hits) {
            Array got(0.0f), ref(0.0f);
            {
                ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_DSPARK_FUSED", "1");
                const uint64_t h0 = dspark_fold_mean_hit_count();
                got = fold_target_streams_mean(x);
                fused_hits = dspark_fold_mean_hit_count() - h0;
            }
            {
                ScopedEnvVarDspark dis("VESPERFORGE_ERNIE55_DSPARK_FUSED", "0");
                ref = fold_target_streams_mean(x);
            }
            return std::pair{got, ref};
        };

        uint64_t hits_b = 0, hits_e = 0, hits_3 = 0, hits_n = 0;
        auto [gb, rb] = run_pair(x_bounded, hits_b);
        Array gb_f32 = mx::astype(gb, mx::float32);
        Array fin_ok = mx::all(mx::isfinite(gb_f32));
        Array nz_ok = mx::any(mx::not_equal(gb_f32, Array(0.0f, mx::float32)));
        mx::eval(fin_ok, nz_ok);
        check(hits_b == 1 && fin_ok.item<bool>() && nz_ok.item<bool>() && bytes_equal_dspark(gb, rb),
              "fold_target_streams_mean bounded finite must be finite nonzero and 0-ULP");

        auto [ge, re] = run_pair(x_ext, hits_e);
        check(hits_e == 1 && bytes_equal_dspark(ge, re),
              "fold_target_streams_mean row-isolated extremes must match stock at 0-ULP");

        auto [g3, r3] = run_pair(x_hc3, hits_3);
        check(hits_3 == 1 && bytes_equal_dspark(g3, r3),
              "fold_target_streams_mean hc=3 must match host inv_hc at 0-ULP");

        auto [gn, rn] = run_pair(x_nan, hits_n);
        check(hits_n == 1 && bytes_equal_dspark(gn, rn),
              "fold_target_streams_mean isolated qNaN must match stock at 0-ULP");
    }

    // (b) 1D {1 + n} offset slice reshaped to verify packed_bfloat4 on 2B-aligned pointer.
    {
        constexpr int n = 4;
        constexpr int hc = 4;
        constexpr int d = 64;
        const int total = n * hc * d;
        Array base = mx::random::normal({1 + total}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(9101));
        mx::eval(base);
        mx::synchronize();
        Array shifted = mx::reshape(mx::slice(base, {1}, {1 + total}), {n, hc, d});
        mx::eval(shifted);
        mx::synchronize();
        const uintptr_t ptr = reinterpret_cast<uintptr_t>(shifted.data<void>());
        check(shifted.flags().row_contiguous && (ptr % 8u) == 2u,
              "fold_target_streams_mean 1D offset slice must be row_contiguous with ptr%8==2");
        ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_DSPARK_FUSED", "1");
        const uint64_t h0 = dspark_fold_mean_hit_count();
        Array got = fold_target_streams_mean(shifted);
        const uint64_t hits = dspark_fold_mean_hit_count() - h0;
        Array ref(0.0f);
        {
            ScopedEnvVarDspark dis("VESPERFORGE_ERNIE55_DSPARK_FUSED", "0");
            ref = fold_target_streams_mean(shifted);
        }
        check(hits == 1 && bytes_equal_dspark(got, ref),
              "fold_target_streams_mean 2B-offset slice must hit fused path at 0-ULP");
    }

    // (c) 8-block qNaN poison pool reuse address hit check.
    {
        constexpr int n = 8;
        constexpr int hc = 4;
        constexpr int d = 128;
        Array x = mx::random::normal({n, hc, d}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(9102));
        mx::eval(x);
        mx::synchronize();
        mx::clear_cache();
        std::vector<uintptr_t> poisoned;
        {
            std::vector<Array> blocks;
            for (int i = 0; i < 8; ++i) {
                blocks.push_back(mx::full({n, d}, std::numeric_limits<float>::quiet_NaN(), mx::bfloat16));
            }
            mx::eval(blocks);
            mx::synchronize();
            for (const auto& b : blocks) {
                poisoned.push_back(reinterpret_cast<uintptr_t>(b.data<void>()));
            }
        }
        mx::synchronize();
        ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_DSPARK_FUSED", "1");
        const uint64_t h0 = dspark_fold_mean_hit_count();
        Array got = fold_target_streams_mean(x);
        const uint64_t hits = dspark_fold_mean_hit_count() - h0;
        mx::eval(got);
        mx::synchronize();
        const uintptr_t got_addr = reinterpret_cast<uintptr_t>(got.data<void>());
        const bool reused = std::find(poisoned.begin(), poisoned.end(), got_addr) != poisoned.end();
        Array ref(0.0f);
        {
            ScopedEnvVarDspark dis("VESPERFORGE_ERNIE55_DSPARK_FUSED", "0");
            ref = fold_target_streams_mean(x);
        }
        check(hits == 1 && reused && bytes_equal_dspark(got, ref),
              "fold_target_streams_mean must reuse poisoned qNaN pool address at 0-ULP");
    }

    // (d) Unevaluated lazy positive Slice (hits==1) and lazy negative views (0 hits).
    {
        Array src = mx::random::normal({8, 4, 128}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(9103));
        mx::eval(src);
        mx::synchronize();
        auto make_lazy_pos = [&]() { return mx::slice(src, {2, 0, 0}, {6, 4, 128}); };
        {
            ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_DSPARK_FUSED", "1");
            Array lp = make_lazy_pos();
            check(!lp.is_available() && lp.status() == Array::Status::unscheduled,
                  "fold lazy positive slice must be unscheduled before call");
            const uint64_t h0 = dspark_fold_mean_hit_count();
            Array got = fold_target_streams_mean(lp);
            const uint64_t hits = dspark_fold_mean_hit_count() - h0;
            Array ref(0.0f);
            {
                ScopedEnvVarDspark dis("VESPERFORGE_ERNIE55_DSPARK_FUSED", "0");
                ref = fold_target_streams_mean(make_lazy_pos());
            }
            check(hits == 1 && bytes_equal_dspark(got, ref),
                  "fold lazy positive slice must hit fused path at 0-ULP");
        }
        auto check_lazy_neg = [&](auto factory, const char* msg) {
            ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_DSPARK_FUSED", "1");
            Array lazy_in = factory();
            check(!lazy_in.is_available() && lazy_in.status() == Array::Status::unscheduled,
                  "fold lazy negative view must be unscheduled before call");
            const uint64_t h0 = dspark_fold_mean_hit_count();
            Array got = fold_target_streams_mean(lazy_in);
            const uint64_t hits = dspark_fold_mean_hit_count() - h0;
            Array ref(0.0f);
            {
                ScopedEnvVarDspark dis("VESPERFORGE_ERNIE55_DSPARK_FUSED", "0");
                ref = fold_target_streams_mean(factory());
            }
            check(hits == 0 && bytes_equal_dspark(got, ref), msg);
        };
        check_lazy_neg([&]() { return mx::slice(src, {7, 0, 0}, {0, 4, 64}, {-1, 1, 2}); },
                       "fold lazy strided negative-step slice must fall back with 0 hits");
        check_lazy_neg([&]() { return mx::copy(mx::slice(src, {0, 0, 0}, {8, 4, 64}, {1, 1, 2})); },
                       "fold lazy copy(strided) must fall back with 0 hits");
        check_lazy_neg([&]() { return mx::full({4, 4, 64}, mx::slice(src, {0, 0, 0}, {1, 1, 64}), mx::bfloat16); },
                       "fold lazy full of one row must fall back with 0 hits");
        check_lazy_neg([&]() { return mx::split(src, 2, 2)[0]; },
                       "fold lazy split view must fall back with 0 hits");
        // AddMM with an empty inner axis scales its third input and keeps that layout.
        auto make_empty_addmm = [&]() {
            const Array bias = mx::transpose(mx::slice(src, {0, 0, 0}, {4, 4, 128}), {1, 0, 2});
            return mx::addmm(bias, mx::zeros({4, 4, 0}, mx::bfloat16), mx::zeros({4, 0, 128}, mx::bfloat16), 1.0f, 2.0f);
        };
        Array empty_addmm = make_empty_addmm();
        mx::eval(empty_addmm);
        check(empty_addmm.flags().contiguous && !empty_addmm.flags().row_contiguous,
              "addmm with an empty inner axis must keep the transposed layout of its third input");
        check_lazy_neg(make_empty_addmm, "fold lazy addmm with an empty inner axis must fall back with 0 hits");
        check_lazy_neg([&]() {
            return mx::astype(mx::transpose(mx::random::normal({4, 8, 64}, mx::float32, 0.0f, 1.0f, mx::random::key(9116)), {1, 0, 2}), mx::bfloat16);
        }, "fold lazy astype(transpose) must fall back with 0 hits");
    }

    // (e) Single-factor negative cases (=0, CPU, non-multiple-of-4 width) and readout tests.
    {
        Array x_odd = mx::random::normal({4, 4, 10}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(9104));
        Array x_ok = mx::random::normal({4, 4, 64}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(9105));
        mx::eval(x_odd, x_ok);
        mx::synchronize();
        {
            ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_DSPARK_FUSED", "1");
            const uint64_t h0 = dspark_fold_mean_hit_count();
            Array go = fold_target_streams_mean(x_odd);
            check(dspark_fold_mean_hit_count() == h0, "non-multiple-of-4 width must fall back with 0 hits");
            mx::eval(go);
        }
        {
            ScopedEnvVarDspark dis("VESPERFORGE_ERNIE55_DSPARK_FUSED", "0");
            const uint64_t h0 = dspark_fold_mean_hit_count();
            Array gd = fold_target_streams_mean(x_ok);
            check(dspark_fold_mean_hit_count() == h0, "env=0 must fall back with 0 hits");
            mx::eval(gd);
        }
        {
            ScopedDeviceDspark cpu(mx::Device::cpu);
            const uint64_t h0 = dspark_fold_mean_hit_count();
            Array gc = fold_target_streams_mean(x_ok);
            check(dspark_fold_mean_hit_count() == h0, "CPU device must fall back with 0 hits");
            mx::eval(gc);
        }
    }

    // Fused add-MultiMax-readout: BF16/FP32 weights, 4-tier tie-break, extremes, pool reuse, lazy guards.
    {
        const float r_vals[] = {-10.0f, 10.0f, -20.0f, 20.0f};
        const float t_vals[] = {0.1f, -0.1f, 0.01f, -0.01f};
        MultiMaxWeights mm_f32;
        mm_f32.ranges = Array(r_vals, {4}, mx::float32);
        mm_f32.ts = Array(t_vals, {4}, mx::float32);
        MultiMaxWeights mm_bf16;
        mm_bf16.ranges = mx::astype(mm_f32.ranges, mx::bfloat16);
        mm_bf16.ts = mx::astype(mm_f32.ts, mx::bfloat16);

        constexpr int big_v = 65537;
        Array rb = mx::random::normal({2, big_v}, mx::float32, 0.0f, 5.0f, mx::random::key(9106));
        Array bi = mx::random::normal({2, big_v}, mx::float32, 0.0f, 5.0f, mx::random::key(9107));
        // 4-tier tie-break: same thread, cross-thread same SG, cross-SG same chunk, cross-chunk.
        std::vector<float> tie_v(static_cast<size_t>(big_v), -5.0f);
        const int span = (big_v + 63) / 64;
        tie_v[17] = 14.0f;
        tie_v[17 + 256] = 14.0f;
        tie_v[19] = 14.0f;
        tie_v[17 + 64] = 14.0f;
        tie_v[static_cast<size_t>(span) * 3 + 17] = 14.0f;
        Array tie_a(tie_v.data(), {1, big_v}, mx::float32);
        Array tie_b = mx::zeros({1, big_v}, mx::float32);
        // +/-0.0, +/-Inf, isolated qNaN, and all-non-finite row -> {0, 0}.
        std::vector<float> spec_v(512, -0.0f);
        spec_v[7] = 0.0f;
        Array zero_a(spec_v.data(), {1, 512}, mx::float32);
        Array zero_b = mx::zeros({1, 512}, mx::float32);
        std::vector<float> inf_v(512, 1.0f);
        inf_v[123] = std::numeric_limits<float>::infinity();
        inf_v[234] = -std::numeric_limits<float>::infinity();
        Array inf_a(inf_v.data(), {1, 512}, mx::float32);
        std::vector<float> all_nf_v(512, std::numeric_limits<float>::quiet_NaN());
        Array all_nf_a(all_nf_v.data(), {1, 512}, mx::float32);
        Array tiny_a = mx::random::normal({1, 7}, mx::float32, 0.0f, 1.0f, mx::random::key(9108));
        Array tiny_b = mx::random::normal({1, 7}, mx::float32, 0.0f, 1.0f, mx::random::key(9109));
        mx::eval(mm_f32.ranges, mm_f32.ts, mm_bf16.ranges, mm_bf16.ts, rb, bi, tie_a, tie_b,
                 zero_a, zero_b, inf_a, all_nf_a, tiny_a, tiny_b);
        mx::synchronize();

        auto check_mm = [&](const Array& a, const Array& b, const MultiMaxWeights& mm,
                            uint64_t expected_hits, const char* msg) {
            Array got(0u), ref(0u);
            uint64_t hits = 0;
            {
                ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_DSPARK_FUSED", "1");
                const uint64_t h0 = dspark_add_multimax_readout_hit_count();
                got = dspark_add_multimax_readout(a, b, mm);
                hits = dspark_add_multimax_readout_hit_count() - h0;
            }
            {
                ScopedEnvVarDspark dis("VESPERFORGE_ERNIE55_DSPARK_FUSED", "0");
                const uint64_t h0 = dspark_add_multimax_readout_hit_count();
                ref = dspark_add_multimax_readout(a, b, mm);
                check(dspark_add_multimax_readout_hit_count() == h0, "readout env=0 must record 0 hits");
            }
            check(hits == expected_hits && bytes_equal_dspark(got, ref), msg);
        };
        check_mm(rb, bi, mm_f32, 1, "readout FP32 multimax non-aligned vocab must match at 0-ULP");
        check_mm(rb, bi, mm_bf16, 1, "readout BF16 multimax non-aligned vocab must hit and match at 0-ULP");
        check_mm(tie_a, tie_b, mm_bf16, 1, "readout 4-tier tie-break must match at 0-ULP");
        check_mm(zero_a, zero_b, mm_bf16, 1, "readout +/-0.0 must match at 0-ULP");
        check_mm(inf_a, zero_b, mm_bf16, 1, "readout +/-Inf must match at 0-ULP");
        check_mm(all_nf_a, zero_b, mm_bf16, 1, "readout all-non-finite row must return {0,0} at 0-ULP");
        check_mm(tiny_a, tiny_b, mm_bf16, 0, "readout vocab<8 must fall back with 0 hits");

        // CPU negative guard.
        {
            ScopedDeviceDspark cpu(mx::Device::cpu);
            const uint64_t h0 = dspark_add_multimax_readout_hit_count();
            Array gc = dspark_add_multimax_readout(zero_a, zero_b, mm_bf16);
            mx::eval(gc);
            check(dspark_add_multimax_readout_hit_count() == h0, "readout CPU must record 0 hits");
        }

        // 1D offset slice (4B aligned FP32).
        {
            Array base_rb = mx::random::normal({1 + 512}, mx::float32, 0.0f, 3.0f, mx::random::key(9117));
            Array base_bi = mx::random::normal({1 + 512}, mx::float32, 0.0f, 3.0f, mx::random::key(9118));
            mx::eval(base_rb, base_bi);
            mx::synchronize();
            Array s_rb = mx::reshape(mx::slice(base_rb, {1}, {1 + 512}), {1, 512});
            Array s_bi = mx::reshape(mx::slice(base_bi, {1}, {1 + 512}), {1, 512});
            mx::eval(s_rb, s_bi);
            mx::synchronize();
            check_mm(s_rb, s_bi, mm_bf16, 1, "readout 1D offset slice must hit and match at 0-ULP");
        }

        // 8-block poison pool reuse for readout output [2, 2] uint32.
        {
            mx::synchronize();
            mx::clear_cache();
            std::vector<uintptr_t> poisoned;
            {
                std::vector<Array> blocks;
                for (int i = 0; i < 8; ++i) {
                    blocks.push_back(mx::full({2, 2}, 0xdeadbeefu, mx::uint32));
                }
                mx::eval(blocks);
                mx::synchronize();
                for (const auto& b : blocks) {
                    poisoned.push_back(reinterpret_cast<uintptr_t>(b.data<void>()));
                }
            }
            mx::synchronize();
            ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_DSPARK_FUSED", "1");
            const uint64_t h0 = dspark_add_multimax_readout_hit_count();
            Array got = dspark_add_multimax_readout(rb, bi, mm_bf16);
            const uint64_t hits = dspark_add_multimax_readout_hit_count() - h0;
            mx::eval(got);
            mx::synchronize();
            const uintptr_t addr = reinterpret_cast<uintptr_t>(got.data<void>());
            const bool reused = std::find(poisoned.begin(), poisoned.end(), addr) != poisoned.end();
            Array ref(0u);
            {
                ScopedEnvVarDspark dis("VESPERFORGE_ERNIE55_DSPARK_FUSED", "0");
                ref = dspark_add_multimax_readout(rb, bi, mm_bf16);
            }
            check(hits == 1 && reused && bytes_equal_dspark(got, ref),
                  "readout must reuse poisoned pool address at 0-ULP");
        }

        // Unevaluated lazy positive Slice (hits==1) and non-Slice lazy negative views (0 hits).
        {
            auto make_pos_rb = [&]() { return mx::slice(rb, {0, 0}, {1, big_v}); };
            auto make_pos_bi = [&]() { return mx::slice(bi, {0, 0}, {1, big_v}); };
            ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_DSPARK_FUSED", "1");
            Array prb = make_pos_rb();
            Array pbi = make_pos_bi();
            check(!prb.is_available() && prb.status() == Array::Status::unscheduled,
                  "readout lazy positive slice must be unscheduled");
            const uint64_t h0 = dspark_add_multimax_readout_hit_count();
            Array gp = dspark_add_multimax_readout(prb, pbi, mm_bf16);
            const uint64_t phits = dspark_add_multimax_readout_hit_count() - h0;
            Array rp(0u);
            {
                ScopedEnvVarDspark dis("VESPERFORGE_ERNIE55_DSPARK_FUSED", "0");
                rp = dspark_add_multimax_readout(make_pos_rb(), make_pos_bi(), mm_bf16);
            }
            check(phits == 1 && bytes_equal_dspark(gp, rp),
                  "readout lazy positive slice must hit at 0-ULP");
        }
        auto check_readout_lazy_neg = [&](auto make_a, auto make_b, const char* msg) {
            ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_DSPARK_FUSED", "1");
            Array la = make_a();
            Array lb = make_b();
            check(!la.is_available() && la.status() == Array::Status::unscheduled,
                  "readout lazy negative view must be unscheduled");
            const uint64_t h0 = dspark_add_multimax_readout_hit_count();
            Array gl = dspark_add_multimax_readout(la, lb, mm_bf16);
            const uint64_t lhits = dspark_add_multimax_readout_hit_count() - h0;
            Array rl(0u);
            {
                ScopedEnvVarDspark dis("VESPERFORGE_ERNIE55_DSPARK_FUSED", "0");
                rl = dspark_add_multimax_readout(make_a(), make_b(), mm_bf16);
            }
            check(lhits == 0 && bytes_equal_dspark(gl, rl), msg);
        };
        check_readout_lazy_neg([&]() { return mx::slice(rb, {0, 0}, {2, 2048}, {1, 2}); },
                               [&]() { return mx::slice(bi, {0, 0}, {2, 2048}, {1, 2}); },
                               "readout lazy strided slice must fall back with 0 hits");
        check_readout_lazy_neg([&]() { return mx::copy(mx::slice(rb, {0, 0}, {2, 2048}, {1, 2})); },
                               [&]() { return mx::copy(mx::slice(bi, {0, 0}, {2, 2048}, {1, 2})); },
                               "readout lazy copy(strided) must fall back with 0 hits");
        check_readout_lazy_neg([&]() { return mx::full({2, 512}, mx::slice(rb, {0, 0}, {1, 512}), mx::float32); },
                               [&]() { return mx::full({2, 512}, mx::slice(bi, {0, 0}, {1, 512}), mx::float32); },
                               "readout lazy full of one row must fall back with 0 hits");
        check_readout_lazy_neg([&]() { return mx::split(mx::slice(rb, {0, 0}, {2, 1024}), 2, 1)[0]; },
                               [&]() { return mx::split(mx::slice(bi, {0, 0}, {2, 1024}), 2, 1)[0]; },
                               "readout lazy split must fall back with 0 hits");
        check_readout_lazy_neg([&]() {
            return mx::astype(mx::transpose(mx::random::normal({512, 2}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(9119)), {1, 0}), mx::float32);
        }, [&]() { return zero_b; }, "readout lazy astype(transpose) must fall back with 0 hits");

        // End-to-end propose_dspark_block greedy parity with BF16[4] MultiMax weights.
        {
            SyntheticDsparkFixture fx = make_fixture(9120u);
            fx.multimax.ranges = mx::astype(Array(r_vals, {4}, mx::float32), mx::bfloat16);
            fx.multimax.ts = mx::astype(Array(t_vals, {4}, mx::float32), mx::bfloat16);
            Ernie55DsparkState st(fx.cfg);
            const int cap_in = static_cast<int>(fx.cfg.dspark_target_layer_ids.size()) *
                               fx.cfg.hidden_size;
            Array caps = make_bf16({4, cap_in}, 9121u, 0.2f);
            commit_context(fx.cfg, fx.dspark, st, caps, 0, true);
            DsparkProposeOptions opts;
            opts.eval_confidence = false;
            opts.return_step_logits = false;
            DsparkProposal p_fused, p_stock;
            uint64_t step_hits = 0;
            {
                ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_DSPARK_FUSED", "1");
                const uint64_t h0 = dspark_add_multimax_readout_hit_count();
                p_fused = propose_dspark_block(
                    fx.cfg, fx.dspark, fx.embed_tokens, fx.lm_head, &fx.multimax, st, 1u, opts);
                step_hits = dspark_add_multimax_readout_hit_count() - h0;
            }
            {
                ScopedEnvVarDspark dis("VESPERFORGE_ERNIE55_DSPARK_FUSED", "0");
                p_stock = propose_dspark_block(
                    fx.cfg, fx.dspark, fx.embed_tokens, fx.lm_head, &fx.multimax, st, 1u, opts);
            }
            check(step_hits == static_cast<uint64_t>(fx.cfg.dspark_block_size) &&
                      p_fused.draft_tokens == p_stock.draft_tokens,
                  "propose_dspark_block greedy BF16 MultiMax must hit every step and match tokens");
        }
    }

    std::cout << "[PASS] test_dspark_fused_fold_and_readout_0ulp_and_guards\n";
}

Ernie55Model make_mini_e2e_dspark_model(int max_pos = 4096) {
    Ernie55Config cfg = make_mini_dspark_config();
    cfg.max_position_embeddings = max_pos;
    cfg.hybrid_mla_num_attention_heads = 4;
    cfg.hybrid_mla_num_key_value_heads = 4;
    cfg.hybrid_mla_q_lora_rank = 64;
    cfg.hybrid_mla_kv_lora_rank = 64;
    cfg.hybrid_mla_qk_nope_head_dim = 32;
    cfg.hybrid_mla_qk_rope_head_dim = 32;
    cfg.hybrid_mla_v_head_dim = 32;
    cfg.index_n_heads = 4;
    cfg.index_head_dim = 64;
    cfg.index_topk = 4;
    cfg.validate();

    Ernie55Model model(cfg, true);
    uint32_t seed = 4242u;
    auto load = [&](const std::string& name, const mx::Shape& shape,
                    mx::Dtype dtype = mx::bfloat16, float amp = 0.2f) {
        Array t = (dtype == mx::float32) ? make_f32(shape, seed++, amp)
                                         : make_bf16(shape, seed++, amp);
        model.load_tensor(name, std::move(t));
    };
    auto load_pos = [&](const std::string& name, const mx::Shape& shape) {
        model.load_tensor(name, make_pos_bf16(shape, seed++));
    };
    auto load_mix = [&](const std::string& prefix) {
        load(prefix + "mapping_proj.weight", {cfg.mhc_flat_dim(), cfg.mhc_proj_dim()}, mx::float32, 0.1f);
        load(prefix + "alpha_pre", {1}, mx::float32, 0.2f);
        load(prefix + "alpha_post", {1}, mx::float32, 0.2f);
        load(prefix + "alpha_res", {1}, mx::float32, 0.2f);
        load(prefix + "bias", {cfg.mhc_proj_dim()}, mx::float32, 0.1f);
    };
    auto load_moe = [&](const std::string& prefix, int layer_idx, bool draft) {
        const std::string p = prefix + "block_sparse_moe.";
        load(p + "gate.weight", {cfg.n_routed_experts, cfg.hidden_size});
        load(p + "gate.weight_1", {cfg.n_routed_experts, cfg.hidden_size});
        load(p + "e_score_correction_bias", {cfg.n_routed_experts}, mx::float32, 0.1f);
        load(p + "gate.routed_scaling_factor_param", {cfg.n_routed_experts}, mx::float32, 0.3f);
        load(p + "fc1_latent_proj.weight", {cfg.moe_latent_size, cfg.hidden_size});
        load(p + "fc2_latent_proj.weight", {cfg.hidden_size, cfg.moe_latent_size});
        load_pos(p + "latent_norm.weight", {cfg.moe_latent_size});
        load(p + "shared_experts.w1.weight", {cfg.moe_intermediate_size, cfg.hidden_size});
        load(p + "shared_experts.w2.weight", {cfg.hidden_size, cfg.moe_intermediate_size});
        load(p + "shared_experts.w3.weight", {cfg.moe_intermediate_size, cfg.hidden_size});
        auto b1 = make_mxfp4_bank(cfg.n_routed_experts, cfg.moe_intermediate_size, cfg.moe_latent_size, seed++);
        auto b2 = make_mxfp4_bank(cfg.n_routed_experts, cfg.moe_latent_size, cfg.moe_intermediate_size, seed++);
        auto b3 = make_mxfp4_bank(cfg.n_routed_experts, cfg.moe_intermediate_size, cfg.moe_latent_size, seed++);
        model.load_expert_bank(layer_idx, 0, b1.packed, b1.scales, draft);
        model.load_expert_bank(layer_idx, 1, b2.packed, b2.scales, draft);
        model.load_expert_bank(layer_idx, 2, b3.packed, b3.scales, draft);
    };

    const int d = cfg.hidden_size;
    load("model.embed_tokens.weight", {cfg.vocab_size, d});
    load("model.mhc_contract.hc_head_fn", {cfg.mhc_flat_dim(), cfg.hc_mult}, mx::float32, 0.1f);
    load("model.mhc_contract.hc_head_base", {cfg.hc_mult}, mx::float32, 0.1f);
    load("model.mhc_contract.hc_head_scale", {1}, mx::float32, 0.3f);
    load_pos("model.norm.weight", {d});
    load("lm_head.weight", {cfg.vocab_size, d});
    const float r_vals[4] = {15.625f, 15.9375f, 8.75f, 0.3671875f};
    const float t_vals[4] = {-0.1337890625f, 0.279296875f, -0.09765625f, -0.0301513671875f};
    model.load_tensor("model.lm_head.multimax_ranges", mx::astype(Array(r_vals, {4}, mx::float32), mx::bfloat16));
    model.load_tensor("model.lm_head.multimax_ts", mx::astype(Array(t_vals, {4}, mx::float32), mx::bfloat16));

    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        const std::string a = p + "self_attn.";
        const std::string c = a + "core_attention.";
        load_mix(p + "self_attention_hyper_connection.");
        load_mix(p + "mlp_hyper_connection.");
        load_pos(p + "input_layernorm.weight", {d});
        load_pos(p + "post_attention_layernorm.weight", {d});
        if (cfg.is_mla_layer(l)) {
            const int mh = cfg.hybrid_mla_num_attention_heads;
            const int mql = cfg.hybrid_mla_q_lora_rank;
            const int mkvl = cfg.hybrid_mla_kv_lora_rank;
            const int mnope = cfg.hybrid_mla_qk_nope_head_dim;
            const int mrope = cfg.hybrid_mla_qk_rope_head_dim;
            const int mv = cfg.hybrid_mla_v_head_dim;
            load(a + "vha_postmix_U", {mh, cfg.vha_rank});
            load(a + "vha_postmix_V", {mh, cfg.vha_rank});
            load(a + "gate_proj.weight", {mh * mv, mql});
            load(a + "o_proj.weight", {d, mh * mv});
            load(a + "q_a_proj.weight", {mql, d});
            load_pos(a + "q_a_layernorm.weight", {mql});
            load(a + "q_b_proj.weight", {mh * (mnope + mrope), mql});
            load(a + "kv_a_proj_with_mqa.weight", {mkvl + mrope, d});
            load_pos(a + "kv_a_layernorm.weight", {mkvl});
            load(a + "kv_b_proj.weight", {mh * (mnope + mv), mkvl});
            load(c + "softmax_offset", {mh}, mx::float32, 0.3f);
            load(c + "indexer.wq_b.weight", {cfg.index_n_heads * cfg.index_head_dim, mql});
            load(c + "indexer.wk.weight", {cfg.index_head_dim, d});
            load_pos(c + "indexer.k_norm.weight", {cfg.index_head_dim});
            load(c + "indexer.k_norm.bias", {cfg.index_head_dim});
            load(c + "indexer.weights_proj.weight", {cfg.index_n_heads, d});
        } else {
            load(a + "vha_postmix_U", {cfg.num_attention_heads, cfg.vha_rank});
            load(a + "vha_postmix_V", {cfg.num_attention_heads, cfg.vha_rank});
            load(a + "gate_proj.weight", {cfg.hca_o_group_total_out_dim(), cfg.q_lora_rank});
            load(a + "o_proj.weight", {d, cfg.hca_o_group_total_out_dim()});
            load(a + "linear_q_down_proj.weight", {cfg.q_lora_rank, d});
            load_pos(a + "q_layernorm.weight", {cfg.q_lora_rank});
            load(a + "linear_q_up_proj.weight", {cfg.num_attention_heads * cfg.head_dim, cfg.q_lora_rank});
            load(a + "linear_kv_proj.weight", {cfg.head_dim, d});
            load_pos(a + "kv_layernorm.weight", {cfg.head_dim});
            load(c + "attn_sink", {cfg.num_attention_heads}, mx::float32, 0.5f);
            load(c + "compressor.ape", {cfg.compress_ratios[static_cast<size_t>(l)], cfg.head_dim});
            load(c + "compressor.linear_wgate.weight", {cfg.head_dim, cfg.head_dim});
            load(c + "compressor.linear_wkv.weight", {cfg.head_dim, cfg.head_dim});
            load_pos(c + "compressor.norm.weight", {cfg.head_dim});
            load(a + "linear_o_group_proj", {cfg.hca_o_group_total_out_dim(), cfg.hca_o_group_in_dim()});
        }
        if (cfg.is_moe_layer(l)) {
            load_moe(p, l, false);
        } else {
            load(p + "mlp.gate_proj.weight", {cfg.intermediate_size, d});
            load(p + "mlp.up_proj.weight", {cfg.intermediate_size, d});
            load(p + "mlp.down_proj.weight", {d, cfg.intermediate_size});
        }
    }

    const int cap_dim = static_cast<int>(cfg.dspark_target_layer_ids.size()) * d;
    load("model.mtp.feature_projection.weight", {d, cap_dim});
    load_pos("model.mtp.feature_norm.weight", {d});
    load("model.mtp.mhc_contract.hc_head_fn", {cfg.mhc_flat_dim(), cfg.hc_mult}, mx::float32, 0.1f);
    load("model.mtp.mhc_contract.hc_head_base", {cfg.hc_mult}, mx::float32, 0.1f);
    load("model.mtp.mhc_contract.hc_head_scale", {1}, mx::float32, 0.3f);
    load_pos("model.mtp.norm.weight", {d});
    load("model.mtp.markov_head.markov_w1.weight", {cfg.dspark_markov_rank, cfg.vocab_size});
    load("model.mtp.markov_head.markov_w2.weight", {cfg.vocab_size, cfg.dspark_markov_rank});
    load("model.mtp.confidence_head.projection.weight", {1, d + cfg.dspark_markov_rank});
    for (int s = 0; s < cfg.dspark_num_stages; ++s) {
        const std::string p = "model.mtp." + std::to_string(s) + ".";
        const std::string a = p + "self_attn.";
        const std::string c = a + "core_attention.";
        load_mix(p + "self_attention_hyper_connection.");
        load_mix(p + "mlp_hyper_connection.");
        load_pos(p + "input_layernorm.weight", {d});
        load_pos(p + "post_attention_layernorm.weight", {d});
        load(a + "linear_q_down_proj.weight", {cfg.q_lora_rank, d});
        load_pos(a + "q_layernorm.weight", {cfg.q_lora_rank});
        load(a + "linear_q_up_proj.weight", {cfg.num_attention_heads * cfg.head_dim, cfg.q_lora_rank});
        load(a + "linear_kv_proj.weight", {cfg.head_dim, d});
        load_pos(a + "kv_layernorm.weight", {cfg.head_dim});
        load(c + "attn_sink", {cfg.num_attention_heads}, mx::float32, 0.5f);
        load(a + "vha_postmix_U", {cfg.num_attention_heads, cfg.vha_rank});
        load(a + "vha_postmix_V", {cfg.num_attention_heads, cfg.vha_rank});
        load(a + "linear_o_group_proj", {cfg.hca_o_group_total_out_dim(), cfg.hca_o_group_in_dim()});
        load(a + "gate_proj.weight", {cfg.hca_o_group_total_out_dim(), cfg.q_lora_rank});
        load(a + "o_proj.weight", {d, cfg.hca_o_group_total_out_dim()});
        load_moe(p, s, true);
    }
    model.finish_weights();
    return model;
}

std::vector<int32_t> make_token_seq(int len, int vocab, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int32_t> dist(0, vocab - 1);
    std::vector<int32_t> out(static_cast<size_t>(len));
    for (int32_t& t : out) t = dist(rng);
    return out;
}

void test_prefill_tail_trim_and_capture_targets_0ulp() {
    auto model = make_mini_e2e_dspark_model(4096);
    check(model.dspark.has_value() && model.dspark->markov_w1_t.has_value() &&
              model.dspark->markov_w1.ndim() == 0,
          "tail_trim: finish_weights must pretranspose markov_w1 and release original");

    // 1. Single-lane multi-chunk prefill across all ring_cap boundary lengths.
    for (int len : {1, 143, 144, 145, 256, 300, 1100, 2048}) {
        const auto toks = make_token_seq(len, model.config.vocab_size, 7000u + static_cast<uint32_t>(len));
        Ernie55Session sess_opt(model);
        Ernie55Session sess_ref(model);
        Array logits_opt(0.0f), logits_ref(0.0f);
        uint64_t skipped_opt = 0, skipped_ref = 0;
        {
            ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_PREFILL_TAIL_DSPARK", "1");
            const uint64_t s0 = dspark_prefill_tail_skipped_rows();
            logits_opt = forward_prefill(model, sess_opt, toks, vf::precision::exact, false, true);
            skipped_opt = dspark_prefill_tail_skipped_rows() - s0;
        }
        {
            ScopedEnvVarDspark dis("VESPERFORGE_ERNIE55_PREFILL_TAIL_DSPARK", "0");
            const uint64_t s0 = dspark_prefill_tail_skipped_rows();
            logits_ref = forward_prefill(model, sess_ref, toks, vf::precision::exact, false, true);
            skipped_ref = dspark_prefill_tail_skipped_rows() - s0;
        }
        check(skipped_ref == 0, "tail_trim: ENV=0 must skip 0 rows");
        const uint64_t expected_skip = (len <= 144) ? 0u : static_cast<uint64_t>(len - 144);
        check(skipped_opt == expected_skip,
              "tail_trim: single-lane prefill must skip exact overwritten + tail-excess rows");
        check(bytes_equal_dspark(logits_opt, logits_ref), "tail_trim: single-lane logits 0-ULP");
        check(sess_opt.dspark_state->committed_length() == len &&
                  sess_ref.dspark_state->committed_length() == len,
              "tail_trim: committed_length mismatch");
        for (int s = 0; s < model.config.dspark_num_stages; ++s) {
            const auto idx = static_cast<size_t>(s);
            check(sess_opt.dspark_state->stage_rings[idx].length() ==
                      sess_ref.dspark_state->stage_rings[idx].length(),
                  "tail_trim: ring length mismatch");
            check(bytes_equal_dspark(sess_opt.dspark_state->stage_rings[idx].ring_array(),
                                     sess_ref.dspark_state->stage_rings[idx].ring_array()),
                  "tail_trim: ring_array must match stock at 0-ULP");
        }
        if (len == 1100) {
            // Full slack rollback (len - 16) after partial cross-chunk trim must match baseline at 0 ULP.
            sess_opt.truncate(len - 16);
            sess_ref.truncate(len - 16);
            for (int s = 0; s < model.config.dspark_num_stages; ++s) {
                const auto idx = static_cast<size_t>(s);
                check(bytes_equal_dspark(
                          sess_opt.dspark_state->stage_rings[idx].read_recent_chronological(128),
                          sess_ref.dspark_state->stage_rings[idx].read_recent_chronological(128)),
                      "tail_trim: L=1100 full-slack truncate(len-16) must match at 0-ULP");
            }
        }
        if (len == 2048) {
            DsparkProposeOptions opts;
            opts.return_step_logits = true;
            auto p_opt = propose_dspark_block(
                model.config, *model.dspark, model.embed_tokens, model.lm_head, &model.multimax,
                *sess_opt.dspark_state, static_cast<uint32_t>(toks.back()), opts);
            auto p_ref = propose_dspark_block(
                model.config, *model.dspark, model.embed_tokens, model.lm_head, &model.multimax,
                *sess_ref.dspark_state, static_cast<uint32_t>(toks.back()), opts);
            check(p_opt.draft_tokens == p_ref.draft_tokens &&
                      bytes_equal_dspark(*p_opt.step_logits, *p_ref.step_logits),
                  "tail_trim: post-prefill propose_dspark_block must match at 0-ULP");

            // Check capture_mark -> advance -> restore_mark -> truncate consistency after tail-trimmed prefill.
            const auto mark_opt = sess_opt.capture_mark();
            const auto mark_ref = sess_ref.capture_mark();
            const auto extra = make_token_seq(5, model.config.vocab_size, 7999u);
            (void)forward_prefill(model, sess_opt, extra, vf::precision::exact, false, true);
            (void)forward_prefill(model, sess_ref, extra, vf::precision::exact, false, true);
            sess_opt.restore_mark(mark_opt);
            sess_ref.restore_mark(mark_ref);
            check(sess_opt.dspark_state->committed_length() == len &&
                      sess_ref.dspark_state->committed_length() == len,
                  "tail_trim: restore_mark length mismatch");
            sess_opt.truncate(len - 5);
            sess_ref.truncate(len - 5);
            for (int s = 0; s < model.config.dspark_num_stages; ++s) {
                const auto idx = static_cast<size_t>(s);
                check(bytes_equal_dspark(
                          sess_opt.dspark_state->stage_rings[idx].read_recent_chronological(128),
                          sess_ref.dspark_state->stage_rings[idx].read_recent_chronological(128)),
                      "tail_trim: post-truncate chronological window must match at 0-ULP");
            }
        }
    }

    // 1b. Live COW savepoint spanning advance_overwritten with position > 0 continuation.
    {
        const auto prefix = make_token_seq(50, model.config.vocab_size, 8050u);
        const auto cont = make_token_seq(2048, model.config.vocab_size, 8051u);
        Ernie55Session sess_opt(model);
        Ernie55Session sess_ref(model);
        (void)forward_prefill(model, sess_opt, prefix, vf::precision::exact, false, true);
        (void)forward_prefill(model, sess_ref, prefix, vf::precision::exact, false, true);

        const auto live_mark_opt = sess_opt.capture_mark();
        const auto live_mark_ref = sess_ref.capture_mark();
        std::vector<Array> snap_rings;
        for (int s = 0; s < model.config.dspark_num_stages; ++s) {
            snap_rings.push_back(mx::copy(sess_opt.dspark_state->stage_rings[static_cast<size_t>(s)].ring_array()));
        }
        mx::eval(snap_rings);

        uint64_t skipped_cont = 0;
        {
            ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_PREFILL_TAIL_DSPARK", "1");
            const uint64_t s0 = dspark_prefill_tail_skipped_rows();
            (void)forward_prefill(model, sess_opt, cont, vf::precision::exact, false, true);
            skipped_cont = dspark_prefill_tail_skipped_rows() - s0;
        }
        {
            ScopedEnvVarDspark dis("VESPERFORGE_ERNIE55_PREFILL_TAIL_DSPARK", "0");
            (void)forward_prefill(model, sess_ref, cont, vf::precision::exact, false, true);
        }
        check(skipped_cont == 1904u,
              "tail_trim: position>0 continuation must skip exact 1904 rows (1024 + 880)");
        check(sess_opt.dspark_state->committed_length() == 2098 &&
                  sess_ref.dspark_state->committed_length() == 2098,
              "tail_trim: position>0 continuation committed length mismatch");
        for (int s = 0; s < model.config.dspark_num_stages; ++s) {
            const auto idx = static_cast<size_t>(s);
            check(bytes_equal_dspark(sess_opt.dspark_state->stage_rings[idx].ring_array(),
                                     sess_ref.dspark_state->stage_rings[idx].ring_array()),
                  "tail_trim: position>0 continuation ring_array must match stock at 0-ULP");
        }
        sess_opt.restore_mark(live_mark_opt);
        sess_ref.restore_mark(live_mark_ref);
        check(sess_opt.dspark_state->committed_length() == 50,
              "tail_trim: live COW restore_mark length mismatch");
        for (int s = 0; s < model.config.dspark_num_stages; ++s) {
            const auto idx = static_cast<size_t>(s);
            check(bytes_equal_dspark(sess_opt.dspark_state->stage_rings[idx].ring_array(), snap_rings[idx]),
                  "tail_trim: live COW savepoint ring must be untouched after advance_overwritten");
        }
    }

    // 1c. Non-exact prefill (exact_prefill=false) keeps M=stock_keep on partial chunks so GEMM tiling matches stock at 0 ULP.
    for (int len : {1160, 1150}) {
        // L=1160 yields keep=8 and L=1150 yields keep=18, both align to stock_keep=144 and skip 1024-144=880 rows.
        const auto toks = make_token_seq(len, model.config.vocab_size, 8075u + static_cast<uint32_t>(len));
        Ernie55Session sess_opt(model);
        Ernie55Session sess_ref(model);
        uint64_t skipped_non_exact = 0;
        {
            ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_PREFILL_TAIL_DSPARK", "1");
            const uint64_t s0 = dspark_prefill_tail_skipped_rows();
            (void)forward_prefill(model, sess_opt, toks, vf::precision::exact, false, false);
            skipped_non_exact = dspark_prefill_tail_skipped_rows() - s0;
        }
        {
            ScopedEnvVarDspark dis("VESPERFORGE_ERNIE55_PREFILL_TAIL_DSPARK", "0");
            (void)forward_prefill(model, sess_ref, toks, vf::precision::exact, false, false);
        }
        check(skipped_non_exact == 880u,
              "tail_trim: exact_prefill=false partial chunk must keep stock_keep=144 and skip 880 rows");
        for (int s = 0; s < model.config.dspark_num_stages; ++s) {
            const auto idx = static_cast<size_t>(s);
            check(bytes_equal_dspark(sess_opt.dspark_state->stage_rings[idx].ring_array(),
                                     sess_ref.dspark_state->stage_rings[idx].ring_array()),
                  "tail_trim: exact_prefill=false partial chunk guard must match stock at 0-ULP");
        }
    }

    // 2. Ragged W=4 cohort prefill [2048, 300, 145, 50].
    {
        const std::array<int, 4> lens = {2048, 300, 145, 50};
        std::array<std::vector<int32_t>, 4> seqs;
        for (size_t i = 0; i < 4; ++i) {
            seqs[i] = make_token_seq(lens[i], model.config.vocab_size, 8100u + static_cast<uint32_t>(i));
        }
        std::vector<Ernie55Session> s_opt, s_ref;
        s_opt.reserve(4);
        s_ref.reserve(4);
        for (size_t i = 0; i < 4; ++i) {
            s_opt.emplace_back(model);
            s_ref.emplace_back(model);
        }
        std::vector<PrefillLane> l_opt, l_ref;
        for (size_t i = 0; i < 4; ++i) {
            l_opt.push_back({&s_opt[i], seqs[i], true});
            l_ref.push_back({&s_ref[i], seqs[i], true});
        }
        Array out_opt(0.0f), out_ref(0.0f);
        uint64_t skipped_opt = 0, cohort_hits_opt = 0;
        {
            ScopedEnvVarDspark e1("VESPERFORGE_ERNIE55_PREFILL_TAIL_DSPARK", "1");
            ScopedEnvVarDspark e2("VESPERFORGE_ERNIE55_DSPARK_COHORT_COMMIT", "1");
            const uint64_t sk0 = dspark_prefill_tail_skipped_rows();
            const uint64_t ch0 = dspark_cohort_commit_hit_count();
            out_opt = forward_prefill_cohort(model, l_opt, vf::precision::exact, false, true);
            skipped_opt = dspark_prefill_tail_skipped_rows() - sk0;
            cohort_hits_opt = dspark_cohort_commit_hit_count() - ch0;
        }
        {
            ScopedEnvVarDspark e1("VESPERFORGE_ERNIE55_PREFILL_TAIL_DSPARK", "0");
            ScopedEnvVarDspark e2("VESPERFORGE_ERNIE55_DSPARK_COHORT_COMMIT", "0");
            const uint64_t sk0 = dspark_prefill_tail_skipped_rows();
            const uint64_t ch0 = dspark_cohort_commit_hit_count();
            out_ref = forward_prefill_cohort(model, l_ref, vf::precision::exact, false, true);
            check(dspark_prefill_tail_skipped_rows() == sk0 &&
                      dspark_cohort_commit_hit_count() == ch0,
                  "tail_trim: ragged ENV=0 must record 0 skips and 0 cohort hits");
        }
        // Lane 0 skips 7*256 + (256-144) = 1904 rows, Lane 1 skips 256-(144-44)=156 rows in chunk 0,
        // Lane 2 skips 145-144=1 row, Lane 3 skips 0.
        check(skipped_opt == 2061u, "tail_trim: ragged W=4 must skip exact 2061 overwritten/excess rows");
        check(cohort_hits_opt == 1u, "tail_trim: ragged W=4 chunk 0 must hit cohort commit once");
        check(bytes_equal_dspark(out_opt, out_ref), "tail_trim: ragged W=4 logits must match at 0-ULP");
        for (size_t i = 0; i < 4; ++i) {
            check(s_opt[i].dspark_state->committed_length() == lens[i] &&
                      s_ref[i].dspark_state->committed_length() == lens[i],
                  "tail_trim: ragged W=4 committed length mismatch");
            for (int s = 0; s < model.config.dspark_num_stages; ++s) {
                const auto idx = static_cast<size_t>(s);
                check(bytes_equal_dspark(s_opt[i].dspark_state->stage_rings[idx].ring_array(),
                                         s_ref[i].dspark_state->stage_rings[idx].ring_array()),
                      "tail_trim: ragged W=4 ring_array must match stock at 0-ULP");
            }
        }
    }

    // 3. capture_targets=true debug session must retain full chunk capture.
    {
        const auto toks = make_token_seq(1200, model.config.vocab_size, 8200u);
        Ernie55Session dbg_opt(model, true);
        Ernie55Session dbg_ref(model, true);
        {
            ScopedEnvVarDspark e1("VESPERFORGE_ERNIE55_PREFILL_TAIL_DSPARK", "1");
            (void)forward_prefill(model, dbg_opt, toks, vf::precision::exact, false, true);
        }
        {
            ScopedEnvVarDspark e1("VESPERFORGE_ERNIE55_PREFILL_TAIL_DSPARK", "0");
            (void)forward_prefill(model, dbg_ref, toks, vf::precision::exact, false, true);
        }
        check(dbg_opt.capture.has_value() && dbg_ref.capture.has_value() &&
                  dbg_opt.capture->start == dbg_ref.capture->start &&
                  bytes_equal_dspark(dbg_opt.capture->rows, dbg_ref.capture->rows),
              "tail_trim: capture_targets=true must preserve full capture at 0-ULP");
    }

    std::cout << "[PASS] test_prefill_tail_trim_and_capture_targets_0ulp\n";
}

void test_cohort_commit_verify_0ulp_and_guards() {
    auto model = make_mini_e2e_dspark_model(4096);
    const auto& cfg = model.config;

    // 1. Real W=4 forward_dspark_verify batched cohort commit vs ENV=0 serial commit.
    {
        std::vector<Ernie55Session> s_opt, s_ref;
        s_opt.reserve(4);
        s_ref.reserve(4);
        std::array<std::vector<int32_t>, 4> prompts;
        std::array<std::vector<int32_t>, 4> verify_toks;
        for (size_t i = 0; i < 4; ++i) {
            s_opt.emplace_back(model);
            s_ref.emplace_back(model);
            prompts[i] = make_token_seq(20 + static_cast<int>(i) * 7, cfg.vocab_size, 8300u + static_cast<uint32_t>(i));
            (void)forward_prefill(model, s_opt[i], prompts[i], vf::precision::exact, false, true);
            (void)forward_prefill(model, s_ref[i], prompts[i], vf::precision::exact, false, true);
            auto prop = propose_dspark_block(
                cfg, *model.dspark, model.embed_tokens, model.lm_head, &model.multimax,
                *s_opt[i].dspark_state, static_cast<uint32_t>(prompts[i].back()));
            verify_toks[i].push_back(prompts[i].back());
            for (size_t j = 0; j < std::min<size_t>(prop.draft_tokens.size(), 2 + i); ++j) {
                verify_toks[i].push_back(static_cast<int32_t>(prop.draft_tokens[j]));
            }
        }
        std::vector<VerifyLane> v_opt, v_ref;
        for (size_t i = 0; i < 4; ++i) {
            v_opt.push_back({&s_opt[i], verify_toks[i]});
            v_ref.push_back({&s_ref[i], verify_toks[i]});
        }
        std::vector<DsparkVerifyResult> r_opt, r_ref;
        uint64_t hits_opt = 0, hits_ref = 0;
        {
            ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_DSPARK_COHORT_COMMIT", "1");
            const uint64_t h0 = dspark_cohort_commit_hit_count();
            r_opt = forward_dspark_verify(model, v_opt, vf::precision::exact, true);
            hits_opt = dspark_cohort_commit_hit_count() - h0;
        }
        {
            ScopedEnvVarDspark dis("VESPERFORGE_ERNIE55_DSPARK_COHORT_COMMIT", "0");
            const uint64_t h0 = dspark_cohort_commit_hit_count();
            r_ref = forward_dspark_verify(model, v_ref, vf::precision::exact, true);
            hits_ref = dspark_cohort_commit_hit_count() - h0;
        }
        check(hits_opt == 1u && hits_ref == 0u,
              "cohort_verify: W=4 verify must record 1 cohort hit (0 when ENV=0)");
        for (size_t i = 0; i < 4; ++i) {
            check(r_opt[i].emitted_tokens == r_ref[i].emitted_tokens &&
                      r_opt[i].new_committed_len == r_ref[i].new_committed_len,
                  "cohort_verify: verify results mismatch");
            for (int s = 0; s < cfg.dspark_num_stages; ++s) {
                const auto idx = static_cast<size_t>(s);
                check(bytes_equal_dspark(s_opt[i].dspark_state->stage_rings[idx].ring_array(),
                                         s_ref[i].dspark_state->stage_rings[idx].ring_array()),
                      "cohort_verify: W=4 verify ring_array must match serial at 0-ULP");
            }
        }
    }

    // 2. Guards: empty lanes (rows==0), single lane (W=1), CPU fallback, FP32 dtype, strided view.
    {
        const int cap_dim = static_cast<int>(cfg.dspark_target_layer_ids.size()) * cfg.hidden_size;
        Ernie55DsparkState st0(cfg), st1(cfg), st0_ref(cfg), st1_ref(cfg);
        Array empty_cap = mx::zeros({0, cap_dim}, mx::bfloat16);
        {
            ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_DSPARK_COHORT_COMMIT", "1");
            const uint64_t h0 = dspark_cohort_commit_hit_count();
            std::array<DsparkCommitLane, 2> empty_lanes = {
                DsparkCommitLane{&st0, empty_cap, 0},
                DsparkCommitLane{&st1, empty_cap, 0}
            };
            commit_context_cohort(cfg, *model.dspark, empty_lanes, true);
            check(dspark_cohort_commit_hit_count() == h0 && st0.committed_length() == 0,
                  "cohort_guards: rows==0 must no-op with 0 hits");
        }
        // Single active lane (W=1) must record 0 cohort hits.
        Array one_cap = make_bf16({3, cap_dim}, 8400u, 0.25f);
        {
            ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_DSPARK_COHORT_COMMIT", "1");
            const uint64_t h0 = dspark_cohort_commit_hit_count();
            std::array<DsparkCommitLane, 1> single = {DsparkCommitLane{&st0, one_cap, 0}};
            commit_context_cohort(cfg, *model.dspark, single, true);
            check(dspark_cohort_commit_hit_count() == h0 && st0.committed_length() == 3,
                  "cohort_guards: W=1 must use single-lane path with 0 cohort hits");
        }
        st0.reset();

        // CPU device negative guard must fall back with 0 hits and match stock at 0 ULP.
        Array c0_f32 = make_f32({4, cap_dim}, 8401u, 0.25f);
        Array c1_src = make_bf16({8, cap_dim}, 8402u, 0.25f);
        Array c1_strided = mx::slice(c1_src, {0, 0}, {8, cap_dim}, {2, 1});  // non-contiguous [4, cap_dim]
        {
            ScopedDeviceDspark cpu(mx::Device::cpu);
            {
                ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_DSPARK_COHORT_COMMIT", "1");
                const uint64_t h0 = dspark_cohort_commit_hit_count();
                std::array<DsparkCommitLane, 2> cl = {
                    DsparkCommitLane{&st0, c0_f32, 0},
                    DsparkCommitLane{&st1, c1_strided, 0}
                };
                commit_context_cohort(cfg, *model.dspark, cl, true);
                check(dspark_cohort_commit_hit_count() == h0,
                      "cohort_guards: CPU device must fall back with 0 cohort hits");
            }
            {
                ScopedEnvVarDspark dis("VESPERFORGE_ERNIE55_DSPARK_COHORT_COMMIT", "0");
                commit_context(cfg, *model.dspark, st0_ref, c0_f32, 0, true);
                commit_context(cfg, *model.dspark, st1_ref, c1_strided, 0, true);
            }
            for (int s = 0; s < cfg.dspark_num_stages; ++s) {
                const auto idx = static_cast<size_t>(s);
                check(bytes_equal_dspark(st0.stage_rings[idx].ring_array(), st0_ref.stage_rings[idx].ring_array()) &&
                          bytes_equal_dspark(st1.stage_rings[idx].ring_array(), st1_ref.stage_rings[idx].ring_array()),
                      "cohort_guards: CPU fallback must match stock at 0-ULP");
            }
        }
        st0.reset();
        st1.reset();
        st0_ref.reset();
        st1_ref.reset();

        // GPU with non-default FP32 dtype + strided slice matches serial commit_context at 0-ULP.
        {
            ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_DSPARK_COHORT_COMMIT", "1");
            const uint64_t h0 = dspark_cohort_commit_hit_count();
            std::array<DsparkCommitLane, 2> cl = {
                DsparkCommitLane{&st0, c0_f32, 0},
                DsparkCommitLane{&st1, c1_strided, 0}
            };
            commit_context_cohort(cfg, *model.dspark, cl, true);
            check(dspark_cohort_commit_hit_count() == h0 + 1u,
                  "cohort_guards: GPU FP32+strided cohort must record 1 hit");
        }
        {
            ScopedEnvVarDspark dis("VESPERFORGE_ERNIE55_DSPARK_COHORT_COMMIT", "0");
            commit_context(cfg, *model.dspark, st0_ref, c0_f32, 0, true);
            commit_context(cfg, *model.dspark, st1_ref, c1_strided, 0, true);
        }
        for (int s = 0; s < cfg.dspark_num_stages; ++s) {
            const auto idx = static_cast<size_t>(s);
            check(bytes_equal_dspark(st0.stage_rings[idx].ring_array(), st0_ref.stage_rings[idx].ring_array()) &&
                      bytes_equal_dspark(st1.stage_rings[idx].ring_array(), st1_ref.stage_rings[idx].ring_array()),
                  "cohort_guards: FP32 + strided cohort commit must match serial at 0-ULP");
        }

        // 2B-offset slice (ptr % 8 == 2) + mixed empty and over-ring_cap lanes at high start_pos.
        {
            Ernie55Config hi_cfg = cfg;
            hi_cfg.max_position_embeddings = 1048576;
            const int total_elems = 5 * cap_dim;
            Array base_1d = make_bf16({1 + total_elems}, 8410u, 0.25f);
            mx::eval(base_1d);
            mx::synchronize();
            Array off2_cap = mx::reshape(mx::slice(base_1d, {1}, {1 + total_elems}), {5, cap_dim});
            mx::eval(off2_cap);
            mx::synchronize();
            const uintptr_t off2_ptr = reinterpret_cast<uintptr_t>(off2_cap.data<void>());
            check(off2_cap.flags().row_contiguous && (off2_ptr % 8u) == 2u,
                  "cohort_guards: 2B-offset slice must be row_contiguous with ptr%8==2");
            Array over_cap = make_bf16({200, cap_dim}, 8411u, 0.25f);

            std::vector<Ernie55DsparkState> m_opt, m_ref;
            for (int i = 0; i < 4; ++i) {
                m_opt.emplace_back(hi_cfg);
                m_ref.emplace_back(hi_cfg);
                m_opt[i].advance_overwritten(100000 + i * 17);
                m_ref[i].advance_overwritten(100000 + i * 17);
            }
            std::array<DsparkCommitLane, 4> mix_lanes = {
                DsparkCommitLane{&m_opt[0], empty_cap, 100000},
                DsparkCommitLane{&m_opt[1], off2_cap, 100017},
                DsparkCommitLane{&m_opt[2], empty_cap, 100034},
                DsparkCommitLane{&m_opt[3], over_cap, 100051}
            };
            {
                ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_DSPARK_COHORT_COMMIT", "1");
                const uint64_t h0 = dspark_cohort_commit_hit_count();
                commit_context_cohort(hi_cfg, *model.dspark, mix_lanes, true);
                check(dspark_cohort_commit_hit_count() == h0 + 1u,
                      "cohort_guards: mixed {0,5,0,200} must hit cohort path once");
            }
            {
                ScopedEnvVarDspark dis("VESPERFORGE_ERNIE55_DSPARK_COHORT_COMMIT", "0");
                commit_context(hi_cfg, *model.dspark, m_ref[1], off2_cap, 100017, true);
                commit_context(hi_cfg, *model.dspark, m_ref[3], over_cap, 100051, true);
            }
            for (size_t i = 0; i < 4; ++i) {
                check(m_opt[i].committed_length() == m_ref[i].committed_length(),
                      "cohort_guards: mixed {0,5,0,200} length mismatch");
                for (int s = 0; s < hi_cfg.dspark_num_stages; ++s) {
                    const auto idx = static_cast<size_t>(s);
                    check(bytes_equal_dspark(m_opt[i].stage_rings[idx].ring_array(),
                                             m_ref[i].stage_rings[idx].ring_array()),
                          "cohort_guards: mixed {0,5,0,200} + 2B offset must match serial at 0-ULP");
                }
            }
        }

        // Parameter and bounds exception guards for commit_context_cohort.
        {
            auto check_throws_any = [](auto&& fn, const char* msg) {
                bool threw = false;
                try {
                    fn();
                } catch (const std::exception&) {
                    threw = true;
                }
                check(threw, msg);
            };
            Ernie55DsparkState ex0(cfg), ex1(cfg);
            Array ok_cap = make_bf16({2, cap_dim}, 8420u, 0.1f);
            Array bad_width = make_bf16({2, cap_dim - 1}, 8421u, 0.1f);
            check_throws_any([&]() {
                std::array<DsparkCommitLane, 1> l = {DsparkCommitLane{nullptr, ok_cap, 0}};
                commit_context_cohort(cfg, *model.dspark, l, true);
            }, "cohort_guards: null state must throw");
            check_throws_any([&]() {
                std::array<DsparkCommitLane, 2> l = {
                    DsparkCommitLane{&ex0, ok_cap, 0},
                    DsparkCommitLane{&ex0, ok_cap, 0}
                };
                commit_context_cohort(cfg, *model.dspark, l, true);
            }, "cohort_guards: duplicate state must throw");
            check_throws_any([&]() {
                std::array<DsparkCommitLane, 1> l = {DsparkCommitLane{&ex0, bad_width, 0}};
                commit_context_cohort(cfg, *model.dspark, l, true);
            }, "cohort_guards: bad capture width must throw");
            check_throws_any([&]() {
                std::array<DsparkCommitLane, 1> l = {DsparkCommitLane{&ex0, ok_cap, 5}};
                commit_context_cohort(cfg, *model.dspark, l, true);
            }, "cohort_guards: mismatched start_pos must throw");
            ex1.advance_overwritten(cfg.max_position_embeddings - 1);
            check_throws_any([&]() {
                std::array<DsparkCommitLane, 1> l = {
                    DsparkCommitLane{&ex1, ok_cap, cfg.max_position_embeddings - 1}
                };
                commit_context_cohort(cfg, *model.dspark, l, true);
            }, "cohort_guards: exceeding max_position_embeddings must throw");
        }
    }

    std::cout << "[PASS] test_cohort_commit_verify_0ulp_and_guards\n";
}

void test_cohort_commit_fp8_hd512_non_exact_0ulp() {
    // Production head_dim=512 (rope_offset=448, rope_dim=64) with FP8 block-128 weights.
    Ernie55Config cfg = make_mini_dspark_config();
    cfg.hidden_size = 128;
    cfg.num_attention_heads = 8;
    cfg.head_dim = 512;
    cfg.v_head_dim = 512;
    cfg.q_lora_rank = 128;
    cfg.kv_lora_rank = 512;
    cfg.qk_nope_head_dim = 448;
    cfg.qk_rope_head_dim = 64;
    cfg.o_groups = 4;
    cfg.o_lora_rank = 128;
    cfg.moe_latent_size = 128;
    cfg.moe_intermediate_size = 128;
    cfg.validate();

    auto make_fp8_w = [](int out_dim, int in_dim, uint32_t seed) {
        auto [weight, scale] = vf::bailing::quantize_fp8_block_128(
            make_f32({out_dim, in_dim}, seed, 0.15f));
        return LinearWeight::make_fp8_block(weight, scale);
    };

    Ernie55DsparkWeights w;
    const int cap_dim = static_cast<int>(cfg.dspark_target_layer_ids.size()) * cfg.hidden_size;
    w.feature_projection = make_fp8_w(cfg.hidden_size, cap_dim, 8450u);
    w.feature_norm = make_pos_bf16({cfg.hidden_size}, 8451u);
    w.mhc_contract = make_mhc_contract(cfg, 8452u);
    w.norm = make_pos_bf16({cfg.hidden_size}, 8453u);
    w.markov_w1 = make_bf16({cfg.dspark_markov_rank, cfg.vocab_size}, 8454u, 0.25f);
    w.markov_w2 = make_dense_linear(cfg.vocab_size, cfg.dspark_markov_rank, 8455u, 0.25f);
    w.confidence_proj = make_dense_linear(1, cfg.hidden_size + cfg.dspark_markov_rank, 8456u, 0.2f);
    w.stages.resize(static_cast<size_t>(cfg.dspark_num_stages));
    for (int s = 0; s < cfg.dspark_num_stages; ++s) {
        const uint32_t sb = 8460u + static_cast<uint32_t>(s) * 20u;
        auto& st = w.stages[static_cast<size_t>(s)];
        st.attn_mhc = make_mhc_weights(cfg, sb + 1u);
        st.mlp_mhc = make_mhc_weights(cfg, sb + 2u);
        st.attn.linear_q_down_proj = make_fp8_w(cfg.q_lora_rank, cfg.hidden_size, sb + 3u);
        st.attn.linear_kv_proj = make_fp8_w(cfg.head_dim, cfg.hidden_size, sb + 4u);
        st.attn.kv_layernorm = make_pos_bf16({cfg.head_dim}, sb + 5u);
        st.moe = make_latent_moe(cfg, sb + 6u);
    }
    w.finish_weights();
    for (const auto& st : w.stages) {
        check(st.attn.packed_qkv.out_dim == cfg.q_lora_rank + cfg.head_dim,
              "fp8_hd512: packed_qkv must be active for fp8_part_view");
    }

    // Case A: exact_lanes=false with all lanes < 16 rows (sum = 20 >= 16) batches at 0 ULP.
    {
        std::vector<Ernie55DsparkState> opt, ref;
        std::vector<Array> caps;
        std::vector<DsparkCommitLane> lanes;
        for (int i = 0; i < 4; ++i) {
            opt.emplace_back(cfg);
            ref.emplace_back(cfg);
            opt[i].advance_overwritten(50 + i * 29);
            ref[i].advance_overwritten(50 + i * 29);
            caps.push_back(make_bf16({5, cap_dim}, 8480u + static_cast<uint32_t>(i), 0.3f));
        }
        for (int i = 0; i < 4; ++i) {
            lanes.push_back({&opt[i], caps[i], 50 + i * 29});
        }
        uint64_t ch_hits = 0, rope_hits = 0;
        {
            ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_DSPARK_COHORT_COMMIT", "1");
            const uint64_t c0 = dspark_cohort_commit_hit_count();
            const uint64_t r0 = hca_kv_rms_norm_rope_dispatch_count();
            commit_context_cohort(cfg, w, lanes, false);
            ch_hits = dspark_cohort_commit_hit_count() - c0;
            rope_hits = hca_kv_rms_norm_rope_dispatch_count() - r0;
        }
        {
            ScopedEnvVarDspark dis("VESPERFORGE_ERNIE55_DSPARK_COHORT_COMMIT", "0");
            for (int i = 0; i < 4; ++i) {
                commit_context(cfg, w, ref[i], caps[i], 50 + i * 29, false);
            }
        }
        check(ch_hits == 1u && rope_hits >= static_cast<uint64_t>(cfg.dspark_num_stages),
              "fp8_hd512: exact_lanes=false sub-16 lanes must hit cohort + fused KV RoPE");
        for (int i = 0; i < 4; ++i) {
            for (int s = 0; s < cfg.dspark_num_stages; ++s) {
                const auto idx = static_cast<size_t>(s);
                check(bytes_equal_dspark(opt[i].stage_rings[idx].ring_array(),
                                         ref[i].stage_rings[idx].ring_array()),
                      "fp8_hd512: exact_lanes=false sub-16 cohort must match serial at 0-ULP");
            }
        }
    }

    // Case B: exact_lanes=false with any lane >= 16 rows falls back to serial at 0 ULP.
    {
        Ernie55DsparkState o0(cfg), o1(cfg), r0(cfg), r1(cfg);
        Array c0 = make_bf16({20, cap_dim}, 8490u, 0.3f);
        Array c1 = make_bf16({4, cap_dim}, 8491u, 0.3f);
        std::array<DsparkCommitLane, 2> lanes = {
            DsparkCommitLane{&o0, c0, 0},
            DsparkCommitLane{&o1, c1, 0}
        };
        uint64_t ch_hits = 0;
        {
            ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_DSPARK_COHORT_COMMIT", "1");
            const uint64_t h0 = dspark_cohort_commit_hit_count();
            commit_context_cohort(cfg, w, lanes, false);
            ch_hits = dspark_cohort_commit_hit_count() - h0;
        }
        {
            ScopedEnvVarDspark dis("VESPERFORGE_ERNIE55_DSPARK_COHORT_COMMIT", "0");
            commit_context(cfg, w, r0, c0, 0, false);
            commit_context(cfg, w, r1, c1, 0, false);
        }
        check(ch_hits == 0u, "fp8_hd512: exact_lanes=false with lane>=16 must fall back to serial");
        for (int s = 0; s < cfg.dspark_num_stages; ++s) {
            const auto idx = static_cast<size_t>(s);
            check(bytes_equal_dspark(o0.stage_rings[idx].ring_array(), r0.stage_rings[idx].ring_array()) &&
                      bytes_equal_dspark(o1.stage_rings[idx].ring_array(), r1.stage_rings[idx].ring_array()),
                  "fp8_hd512: exact_lanes=false lane>=16 fallback must match serial at 0-ULP");
        }
    }

    std::cout << "[PASS] test_cohort_commit_fp8_hd512_non_exact_0ulp\n";
}

void test_cohort_commit_row_isolated_special_values() {
    auto f = make_fixture(8500u);
    f.dspark.finish_weights();
    const auto& cfg = f.cfg;
    const int cap_dim = static_cast<int>(cfg.dspark_target_layer_ids.size()) * cfg.hidden_size;

    // 4 lanes: Lane 0 finite extremes (subnormals, +/-0.0, +/-BF16_MAX), Lane 1 normal finite,
    // Lane 2 isolated qNaN row, Lane 3 +/-Inf + normal row.
    auto make_row_bf16 = [&](uint16_t bits, int rows) {
        std::vector<uint16_t> buf(static_cast<size_t>(rows) * static_cast<size_t>(cap_dim), bits);
        return make_bf16_u16_dspark(buf, {rows, cap_dim});
    };
    Array l0 = mx::concatenate({make_row_bf16(0x0001u, 1), make_row_bf16(0x8001u, 1),
                                make_row_bf16(0x0000u, 1), make_row_bf16(0x8000u, 1),
                                make_row_bf16(0x7f7fu, 1), make_row_bf16(0xff7fu, 1)}, 0);
    Array l1 = make_bf16({3, cap_dim}, 8501u, 0.35f);
    Array l2 = make_row_bf16(0x7fc0u, 2);  // isolated qNaN lane
    Array l3 = mx::concatenate({make_row_bf16(0x7f80u, 1), make_row_bf16(0xff80u, 1),
                                make_bf16({1, cap_dim}, 8502u, 0.25f)}, 0);
    mx::eval(l0, l1, l2, l3);
    mx::synchronize();

    std::vector<Ernie55DsparkState> opt, ref;
    for (int i = 0; i < 4; ++i) {
        opt.emplace_back(cfg);
        ref.emplace_back(cfg);
        opt[i].advance_overwritten(i * 19);
        ref[i].advance_overwritten(i * 19);
    }
    std::array<DsparkCommitLane, 4> lanes_opt = {
        DsparkCommitLane{&opt[0], l0, 0},
        DsparkCommitLane{&opt[1], l1, 19},
        DsparkCommitLane{&opt[2], l2, 38},
        DsparkCommitLane{&opt[3], l3, 57}
    };
    {
        ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_DSPARK_COHORT_COMMIT", "1");
        const uint64_t h0 = dspark_cohort_commit_hit_count();
        commit_context_cohort(cfg, f.dspark, lanes_opt, true);
        check(dspark_cohort_commit_hit_count() == h0 + 1u,
              "special_values: cohort commit must hit batched path");
    }
    {
        ScopedEnvVarDspark dis("VESPERFORGE_ERNIE55_DSPARK_COHORT_COMMIT", "0");
        commit_context(cfg, f.dspark, ref[0], l0, 0, true);
        commit_context(cfg, f.dspark, ref[1], l1, 19, true);
        commit_context(cfg, f.dspark, ref[2], l2, 38, true);
        commit_context(cfg, f.dspark, ref[3], l3, 57, true);
    }
    for (size_t i = 0; i < 4; ++i) {
        for (int s = 0; s < cfg.dspark_num_stages; ++s) {
            const auto idx = static_cast<size_t>(s);
            check(bytes_equal_dspark(opt[i].stage_rings[idx].ring_array(),
                                     ref[i].stage_rings[idx].ring_array()),
                  "special_values: cohort ring_array must match serial at 0-ULP");
        }
    }
    // Confirm Lane 1 (finite normal) has all-finite output with no NaN bleed from Lane 2.
    Array l1_f32 = mx::astype(opt[1].stage_rings[0].read_recent_chronological(3), mx::float32);
    Array l1_fin = mx::all(mx::isfinite(l1_f32));
    mx::eval(l1_fin);
    check(l1_fin.item<bool>(), "special_values: qNaN from Lane 2 must not bleed into Lane 1");

    std::cout << "[PASS] test_cohort_commit_row_isolated_special_values\n";
}

void test_markov_w1_t_0ulp_and_zero_vram() {
    auto f = make_fixture(8600u, true);
    auto packed = f.dspark;
    for (auto& stage : f.dspark.stages) {
        stage.attn.linear_o_group_proj.stacked = LinearWeight{};
    }
    const size_t raw_bytes = f.dspark.nbytes();
    packed.finish_weights();
    check(packed.markov_w1_t.has_value() && packed.markov_w1_t->ndim() == 2 &&
              packed.markov_w1_t->shape(0) == f.cfg.vocab_size &&
              packed.markov_w1_t->shape(1) == f.cfg.dspark_markov_rank &&
              packed.markov_w1_t->flags().row_contiguous &&
              packed.markov_w1.ndim() == 0,
          "markov_w1_t: finish_weights must produce row-contiguous [vocab, rank] and release original");
    check(packed.nbytes() == raw_bytes, "markov_w1_t: finish_weights must preserve exact VRAM bytes");

    // Idempotence check: calling finish_weights() a second time keeps markov_w1_t and VRAM intact.
    packed.finish_weights();
    check(packed.markov_w1_t.has_value() && packed.nbytes() == raw_bytes,
          "markov_w1_t: repeated finish_weights must be idempotent");

    Ernie55DsparkState st_raw(f.cfg), st_packed(f.cfg);
    Array caps = make_bf16({16, 3 * f.cfg.hidden_size}, 8601u, 0.3f);
    commit_context(f.cfg, f.dspark, st_raw, caps, 0, true);
    commit_context(f.cfg, packed, st_packed, caps, 0, true);

    for (float temperature : {0.0f, 0.8f}) {
        DsparkProposeOptions opts;
        opts.return_step_logits = true;
        opts.eval_confidence = true;
        opts.temperature = temperature;
        opts.sample_seed = 7777ULL;

        const uint64_t h0_raw = dspark_markov_w1_t_hit_count();
        auto p_raw = propose_dspark_block(
            f.cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax, st_raw, 11u, opts);
        const uint64_t raw_hits = dspark_markov_w1_t_hit_count() - h0_raw;

        const uint64_t h0_packed = dspark_markov_w1_t_hit_count();
        auto p_packed = propose_dspark_block(
            f.cfg, packed, f.embed_tokens, f.lm_head, &f.multimax, st_packed, 11u, opts);
        const uint64_t packed_hits = dspark_markov_w1_t_hit_count() - h0_packed;

        check(raw_hits == 0u && packed_hits == static_cast<uint64_t>(f.cfg.dspark_block_size),
              "markov_w1_t: hit count must equal gamma on packed and 0 on raw");
        check(p_raw.draft_tokens == p_packed.draft_tokens &&
                  bytes_equal_dspark(*p_raw.step_logits, *p_packed.step_logits) &&
                  p_raw.confidence_logits.size() == p_packed.confidence_logits.size() &&
                  std::memcmp(p_raw.confidence_logits.data(), p_packed.confidence_logits.data(),
                              p_raw.confidence_logits.size() * sizeof(float)) == 0,
              "markov_w1_t: greedy and sampled proposals must match raw markov_w1 at 0-ULP");
    }

    // Malformed markov_w1_t must throw std::invalid_argument rather than silently falling back.
    {
        auto bad = f.dspark;
        bad.markov_w1_t = make_bf16({f.cfg.vocab_size, f.cfg.dspark_markov_rank + 1}, 8602u, 0.1f);
        bool threw = false;
        try {
            (void)propose_dspark_block(
                f.cfg, bad, f.embed_tokens, f.lm_head, &f.multimax, st_packed, 11u);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "markov_w1_t: malformed markov_w1_t must throw std::invalid_argument");

        auto bad_w1 = f.dspark;
        bad_w1.markov_w1 = make_bf16({f.cfg.vocab_size}, 8603u, 0.1f);
        bool threw_fw = false;
        try {
            bad_w1.finish_weights();
        } catch (const std::invalid_argument&) {
            threw_fw = true;
        }
        check(threw_fw, "markov_w1_t: non-2D markov_w1 in finish_weights must throw std::invalid_argument");
    }

    std::cout << "[PASS] test_markov_w1_t_0ulp_and_zero_vram\n";
}

// ---------------------------------------------------------------------------
// Test 13: Batched DSpark Propose 0-ULP Parity & 1D offset()==4u Views
// ---------------------------------------------------------------------------

void test_batch_propose_0ulp_and_offset_4u_view() {
    auto f = make_fixture(8700u, true);
    f.dspark.finish_weights();
    const auto& cfg = f.cfg;
    const int cap_dim = static_cast<int>(cfg.dspark_target_layer_ids.size()) * cfg.hidden_size;

    // Build 4 independent DSpark states at distinct committed lengths.
    std::vector<Ernie55DsparkState> states;
    std::vector<std::vector<Array>> snap_rings(4);
    for (int i = 0; i < 4; ++i) {
        states.emplace_back(cfg);
        Array cap = make_bf16({16 + i * 7, cap_dim}, 8710u + static_cast<uint32_t>(i), 0.3f);
        commit_context(cfg, f.dspark, states[static_cast<size_t>(i)], cap, 0, true);
        for (int s = 0; s < cfg.dspark_num_stages; ++s) {
            snap_rings[static_cast<size_t>(i)].push_back(
                mx::copy(states[static_cast<size_t>(i)].stage_rings[static_cast<size_t>(s)].ring_array()));
        }
    }
    for (auto& v : snap_rings) mx::eval(v);

    // 1. Uniform and ragged gamma_i across W=2, 3, 4 with confidence + logits enabled and disabled.
    for (int W : {2, 3, 4}) {
        for (bool ragged : {false, true}) {
            for (bool with_meta : {false, true}) {
                std::vector<DsparkProposeLane> lanes;
                for (int i = 0; i < W; ++i) {
                    DsparkProposeOptions opts;
                    opts.gamma = ragged ? std::min(cfg.dspark_block_size, 1 + i * 2) : 4;
                    opts.exact_lanes = true;
                    opts.eval_confidence = with_meta;
                    opts.return_step_logits = with_meta;
                    if (with_meta && i == 1) {
                        opts.confidence_threshold = 0.5f;
                    }
                    lanes.push_back({&states[static_cast<size_t>(i)],
                                     static_cast<uint32_t>(3 + i * 11), opts});
                }
                uint64_t hits = 0;
                std::vector<DsparkProposal> got;
                {
                    ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_BATCH_PROPOSE", "1");
                    const uint64_t h0 = dspark_batch_propose_hit_count();
                    got = propose_dspark_block_batch(
                        cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax, lanes);
                    hits = dspark_batch_propose_hit_count() - h0;
                }
                check(hits == 1u, "batch_propose: expected batch_propose_hits +1");
                for (int i = 0; i < W; ++i) {
                    auto ref = propose_dspark_block(
                        cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax,
                        *lanes[static_cast<size_t>(i)].state,
                        lanes[static_cast<size_t>(i)].anchor_token,
                        lanes[static_cast<size_t>(i)].opts);
                    check(got[static_cast<size_t>(i)].draft_tokens == ref.draft_tokens,
                          "batch_propose: draft_tokens must match serial at 0-ULP");
                    check(got[static_cast<size_t>(i)].raw_block_size == ref.raw_block_size,
                          "batch_propose: raw_block_size mismatch");
                    if (with_meta) {
                        check(got[static_cast<size_t>(i)].confidence_logits.size() ==
                                  ref.confidence_logits.size() &&
                                  std::memcmp(got[static_cast<size_t>(i)].confidence_logits.data(),
                                              ref.confidence_logits.data(),
                                              ref.confidence_logits.size() * sizeof(float)) == 0,
                              "batch_propose: confidence_logits must match serial at 0-ULP");
                        check(got[static_cast<size_t>(i)].step_logits.has_value() &&
                                  ref.step_logits.has_value() &&
                                  bytes_equal_dspark(*got[static_cast<size_t>(i)].step_logits,
                                                     *ref.step_logits),
                              "batch_propose: step_logits must match serial at 0-ULP");
                    }
                }
            }
        }
    }
    // Verify committed SWA rings are never mutated by propose_dspark_block_batch.
    for (int i = 0; i < 4; ++i) {
        for (int s = 0; s < cfg.dspark_num_stages; ++s) {
            check(bytes_equal_dspark(
                      states[static_cast<size_t>(i)].stage_rings[static_cast<size_t>(s)].ring_array(),
                      snap_rings[static_cast<size_t>(i)][static_cast<size_t>(s)]),
                  "batch_propose: committed SWA ring must remain read-only");
        }
    }

    // 2. Mechanical Check 1: 1D offset() == 4u views on batched dspark_add_multimax_readout
    // and batched stage projections (embed_tokens / markov_w1_t).
    {
        const int lanes_n = 4;
        const int vocab = cfg.vocab_size;
        const int total = lanes_n * vocab;
        Array flat_base = make_f32({total + 2}, 8750u, 8.0f);
        Array flat_bias = make_f32({total + 2}, 8751u, 4.0f);
        Array base_off = mx::reshape(mx::slice(flat_base, {1}, {1 + total}), {lanes_n, vocab});
        Array bias_off = mx::reshape(mx::slice(flat_bias, {1}, {1 + total}), {lanes_n, vocab});
        mx::eval(base_off, bias_off);
        check(base_off.flags().row_contiguous && base_off.offset() == 4u &&
                  bias_off.flags().row_contiguous && bias_off.offset() == 4u,
              "offset4u: expected row_contiguous float32 views with offset()==4u");

        uint64_t ro_hits = 0;
        Array got_ro(0u), ref_ro(0u);
        {
            ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_DSPARK_FUSED", "1");
            const uint64_t h0 = dspark_add_multimax_readout_hit_count();
            got_ro = dspark_add_multimax_readout(base_off, bias_off, f.multimax);
            ro_hits = dspark_add_multimax_readout_hit_count() - h0;
        }
        {
            ScopedEnvVarDspark dis("VESPERFORGE_ERNIE55_DSPARK_FUSED", "0");
            ref_ro = dspark_add_multimax_readout(base_off, bias_off, f.multimax);
        }
        check(ro_hits == 1u && bytes_equal_dspark(got_ro, ref_ro),
              "offset4u: batched dspark_add_multimax_readout must hit fused kernel at 0-ULP");

        // 4-byte offset (2 BF16 elements) embed_tokens and markov_w1_t into propose_dspark_block_batch.
        const int emb_elems = cfg.vocab_size * cfg.hidden_size;
        Array emb_flat = mx::concatenate({mx::zeros({2}, mx::bfloat16),
                                          mx::reshape(f.embed_tokens, {emb_elems})}, 0);
        Array emb_off = mx::reshape(mx::slice(emb_flat, {2}, {2 + emb_elems}),
                                    {cfg.vocab_size, cfg.hidden_size});
        const int w1_elems = cfg.vocab_size * cfg.dspark_markov_rank;
        Array w1_flat = mx::concatenate({mx::zeros({2}, mx::bfloat16),
                                         mx::reshape(*f.dspark.markov_w1_t, {w1_elems})}, 0);
        Array w1_off = mx::reshape(mx::slice(w1_flat, {2}, {2 + w1_elems}),
                                   {cfg.vocab_size, cfg.dspark_markov_rank});
        mx::eval(emb_off, w1_off);
        check(emb_off.flags().row_contiguous && emb_off.offset() == 4u &&
                  w1_off.flags().row_contiguous && w1_off.offset() == 4u,
              "offset4u: expected row_contiguous bf16 views with offset()==4u");

        auto dspark_off = f.dspark;
        dspark_off.markov_w1_t = w1_off;
        std::vector<DsparkProposeLane> off_lanes;
        for (int i = 0; i < 4; ++i) {
            DsparkProposeOptions opts;
            opts.gamma = 3;
            opts.exact_lanes = true;
            opts.eval_confidence = false;
            off_lanes.push_back({&states[static_cast<size_t>(i)],
                                 static_cast<uint32_t>(5 + i * 7), opts});
        }
        ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_BATCH_PROPOSE", "1");
        const uint64_t bp0 = dspark_batch_propose_hit_count();
        auto got_off = propose_dspark_block_batch(
            cfg, dspark_off, emb_off, f.lm_head, &f.multimax, off_lanes);
        check(dspark_batch_propose_hit_count() == bp0 + 1u,
              "offset4u: batch_propose_hits must increment on offset()==4u views");
        for (int i = 0; i < 4; ++i) {
            auto ref_i = propose_dspark_block(
                cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax,
                *off_lanes[static_cast<size_t>(i)].state,
                off_lanes[static_cast<size_t>(i)].anchor_token,
                off_lanes[static_cast<size_t>(i)].opts);
            check(got_off[static_cast<size_t>(i)].draft_tokens == ref_i.draft_tokens,
                  "offset4u: batched propose with offset()==4u views must match serial at 0-ULP");
        }
    }

    std::cout << "[PASS] test_batch_propose_0ulp_and_offset_4u_view\n";
}

// ---------------------------------------------------------------------------
// Test 14: Mixed Batch (HistoryCopy + DSpark + draft_limit=1/Stop) vs Greedy
// ---------------------------------------------------------------------------

void test_batch_propose_mixed_batch_and_stop_0ulp() {
    auto model = make_mini_e2e_dspark_model(8800u);
    const auto& cfg = model.config;

    // 4 lanes: prefill distinct prompts on both batch sessions and single-step reference sessions.
    std::vector<Ernie55Session> sess_bat, sess_ref;
    sess_bat.reserve(4);
    sess_ref.reserve(4);
    std::array<uint32_t, 4> anchors{};
    for (int i = 0; i < 4; ++i) {
        sess_bat.emplace_back(model);
        sess_ref.emplace_back(model);
        auto prompt = make_token_seq(20 + i * 5, cfg.vocab_size, 8810u + static_cast<uint32_t>(i));
        Array lb = forward_prefill(model, sess_bat[static_cast<size_t>(i)], prompt,
                                   vf::precision::exact, false, true, true);
        Array lr = forward_prefill(model, sess_ref[static_cast<size_t>(i)], prompt,
                                   vf::precision::exact, false, true, true);
        auto tb = read_verify_targets(lb);
        auto tr = read_verify_targets(lr);
        check(tb == tr, "mixed_batch: prefill anchor mismatch");
        anchors[static_cast<size_t>(i)] = tb[0];
    }

    // Obtain single-step ground-truth next 5 tokens for each lane.
    std::array<std::vector<uint32_t>, 4> gt;
    for (int i = 0; i < 4; ++i) {
        auto mark = sess_ref[static_cast<size_t>(i)].capture_mark();
        int32_t cur = static_cast<int32_t>(anchors[static_cast<size_t>(i)]);
        for (int step = 0; step < 5; ++step) {
            Ernie55Session* ptr = &sess_ref[static_cast<size_t>(i)];
            Array sc = forward_decode_batch(model, {&ptr, 1}, {&cur, 1}, vf::precision::exact, true);
            uint32_t nxt = read_verify_targets(sc)[0];
            gt[static_cast<size_t>(i)].push_back(nxt);
            cur = static_cast<int32_t>(nxt);
        }
        sess_ref[static_cast<size_t>(i)].restore_mark(mark);
    }

    // Lane 0: HistoryCopy drafts (2 tokens, 1 matching + 1 mismatching).
    std::vector<int32_t> tok0 = {
        static_cast<int32_t>(anchors[0]),
        static_cast<int32_t>(gt[0][0]),
        static_cast<int32_t>((gt[0][1] + 1u) % static_cast<uint32_t>(cfg.vocab_size))
    };

    // Lane 1, Lane 2, Lane 3: batched DSpark neural proposals (Lane 3 has draft_limit = 1).
    DsparkProposeOptions opt1, opt2, opt3;
    opt1.gamma = 4;
    opt1.exact_lanes = true;
    opt1.eval_confidence = false;
    opt2.gamma = 3;
    opt2.exact_lanes = true;
    opt2.eval_confidence = false;
    opt3.gamma = 1;
    opt3.exact_lanes = true;
    opt3.eval_confidence = false;

    std::array<DsparkProposeLane, 3> p_lanes = {
        DsparkProposeLane{&*sess_bat[1].dspark_state, anchors[1], opt1},
        DsparkProposeLane{&*sess_bat[2].dspark_state, anchors[2], opt2},
        DsparkProposeLane{&*sess_bat[3].dspark_state, anchors[3], opt3},
    };
    std::vector<DsparkProposal> drafts;
    {
        ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_BATCH_PROPOSE", "1");
        const uint64_t h0 = dspark_batch_propose_hit_count();
        drafts = propose_dspark_block_batch(
            cfg, *model.dspark, model.embed_tokens, model.lm_head, &model.multimax, p_lanes);
        check(dspark_batch_propose_hit_count() == h0 + 1u,
              "mixed_batch: batched DSpark propose must hit for lanes 1..3");
    }

    // Lane 3 stops on its first emitted ground-truth token (gt[3][0]).
    const std::vector<uint32_t> stop3 = {gt[3][0]};
    std::array<std::vector<int32_t>, 4> v_toks;
    v_toks[0] = tok0;
    for (int p = 0; p < 3; ++p) {
        const size_t i = static_cast<size_t>(p + 1);
        v_toks[i].push_back(static_cast<int32_t>(anchors[i]));
        for (uint32_t d : drafts[static_cast<size_t>(p)].draft_tokens) {
            if (i == 3 && d == stop3[0]) break;
            v_toks[i].push_back(static_cast<int32_t>(d));
        }
    }

    std::array<VerifyLane, 4> verify_lanes = {
        VerifyLane{&sess_bat[0], v_toks[0], {}},
        VerifyLane{&sess_bat[1], v_toks[1], {}},
        VerifyLane{&sess_bat[2], v_toks[2], {}},
        VerifyLane{&sess_bat[3], v_toks[3], stop3},
    };
    auto res = forward_dspark_verify(model, verify_lanes, vf::precision::exact, true);

    // Every emitted token across all 4 mixed lanes must match single-step greedy at 0-ULP.
    check(res[0].accepted_drafts == 1 && res[0].emitted_tokens.size() == 2,
          "mixed_batch: Lane 0 HistoryCopy expected 1 accepted draft + 1 correction");
    check(res[3].emitted_tokens.size() == 1 && res[3].emitted_tokens[0] == stop3[0],
          "mixed_batch: Lane 3 must truncate immediately at stop token");
    for (int i = 0; i < 4; ++i) {
        const auto& em = res[static_cast<size_t>(i)].emitted_tokens;
        check(!em.empty(), "mixed_batch: emitted tokens must be non-empty");
        for (size_t k = 0; k < em.size(); ++k) {
            check(em[k] == gt[static_cast<size_t>(i)][k],
                  "mixed_batch: emitted token mismatch vs single-step greedy");
        }
    }

    // Advance reference sessions by the exact same emitted tokens and verify next step is 0-ULP identical.
    for (int i = 0; i < 4; ++i) {
        const auto& em = res[static_cast<size_t>(i)].emitted_tokens;
        int32_t cur = static_cast<int32_t>(anchors[static_cast<size_t>(i)]);
        for (size_t k = 0; k < em.size(); ++k) {
            Ernie55Session* ptr = &sess_ref[static_cast<size_t>(i)];
            Array sc = forward_decode_batch(model, {&ptr, 1}, {&cur, 1}, vf::precision::exact, true);
            check(read_verify_targets(sc)[0] == em[k], "mixed_batch: ref step mismatch");
            cur = static_cast<int32_t>(em[k]);
        }
        Ernie55Session* pb = &sess_bat[static_cast<size_t>(i)];
        Ernie55Session* pr = &sess_ref[static_cast<size_t>(i)];
        int32_t next_in = static_cast<int32_t>(res[static_cast<size_t>(i)].next_anchor);
        Array sb = forward_decode_batch(model, {&pb, 1}, {&next_in, 1}, vf::precision::exact, true);
        Array sr = forward_decode_batch(model, {&pr, 1}, {&next_in, 1}, vf::precision::exact, true);
        check(read_verify_targets(sb)[0] == read_verify_targets(sr)[0],
              "mixed_batch: post-verify next token must match single-step greedy at 0-ULP");
    }

    std::cout << "[PASS] test_batch_propose_mixed_batch_and_stop_0ulp\n";
}

// ---------------------------------------------------------------------------
// Test 15: NaN/Inf Row Isolation & W=1 / ENV=0 / Empty / Sampled / CPU Guards
// ---------------------------------------------------------------------------

void test_batch_propose_nan_inf_isolation_and_guards() {
    auto f = make_fixture(8900u, true);
    f.dspark.finish_weights();
    const auto& cfg = f.cfg;
    const int cap_dim = static_cast<int>(cfg.dspark_target_layer_ids.size()) * cfg.hidden_size;

    auto make_row_bf16 = [&](uint16_t bits, int rows) {
        std::vector<uint16_t> buf(static_cast<size_t>(rows) * static_cast<size_t>(cap_dim), bits);
        return make_bf16_u16_dspark(buf, {rows, cap_dim});
    };

    // Lane 0: finite normal, Lane 1: qNaN poisoned context, Lane 2: +/-Inf poisoned context, Lane 3: finite normal.
    std::vector<Ernie55DsparkState> states;
    for (int i = 0; i < 4; ++i) states.emplace_back(cfg);
    commit_context(cfg, f.dspark, states[0], make_bf16({12, cap_dim}, 8901u, 0.3f), 0, true);
    commit_context(cfg, f.dspark, states[1], make_row_bf16(0x7fc0u, 8), 0, true);
    commit_context(cfg, f.dspark, states[2],
                   mx::concatenate({make_row_bf16(0x7f80u, 4), make_row_bf16(0xff80u, 4)}, 0), 0, true);
    commit_context(cfg, f.dspark, states[3], make_bf16({15, cap_dim}, 8902u, 0.3f), 0, true);

    DsparkProposeOptions opts;
    opts.gamma = 4;
    opts.exact_lanes = true;
    opts.eval_confidence = true;
    std::array<DsparkProposeLane, 4> lanes = {
        DsparkProposeLane{&states[0], 3u, opts},
        DsparkProposeLane{&states[1], 7u, opts},
        DsparkProposeLane{&states[2], 11u, opts},
        DsparkProposeLane{&states[3], 17u, opts},
    };

    auto ref0 = propose_dspark_block(cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax, states[0], 3u, opts);
    auto ref3 = propose_dspark_block(cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax, states[3], 17u, opts);

    {
        ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_BATCH_PROPOSE", "1");
        const uint64_t h0 = dspark_batch_propose_hit_count();
        auto got = propose_dspark_block_batch(cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax, lanes);
        check(dspark_batch_propose_hit_count() == h0 + 1u,
              "nan_isolation: expected batch_propose_hits +1");
        check(got[1].draft_tokens.empty() && got[2].draft_tokens.empty(),
              "nan_isolation: poisoned qNaN/+Inf/-Inf lanes must clear draft_tokens");
        check(got[0].draft_tokens == ref0.draft_tokens && !got[0].draft_tokens.empty() &&
                  got[3].draft_tokens == ref3.draft_tokens && !got[3].draft_tokens.empty(),
              "nan_isolation: finite neighbor lanes must match clean serial at 0-ULP");
    }

    // Guards: empty lanes, W=1, ENV=0, temperature > 0, and CPU device must keep batch_propose_hits +0.
    {
        ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_BATCH_PROPOSE", "1");
        const uint64_t h0 = dspark_batch_propose_hit_count();
        auto empty_res = propose_dspark_block_batch(
            cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax, {});
        check(empty_res.empty() && dspark_batch_propose_hit_count() == h0,
              "guards: empty lanes must return empty with +0 batch hits");

        auto w1_res = propose_dspark_block_batch(
            cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax, {&lanes[0], 1});
        check(w1_res.size() == 1 && w1_res[0].draft_tokens == ref0.draft_tokens &&
                  dspark_batch_propose_hit_count() == h0,
              "guards: W=1 must bypass batch path with +0 batch hits");

        DsparkProposeOptions samp_opts = opts;
        samp_opts.temperature = 0.7f;
        samp_opts.sample_seed = 42u;
        std::array<DsparkProposeLane, 2> samp_lanes = {
            DsparkProposeLane{&states[0], 3u, samp_opts},
            DsparkProposeLane{&states[3], 17u, samp_opts},
        };
        auto samp_res = propose_dspark_block_batch(
            cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax, samp_lanes);
        auto sref0 = propose_dspark_block(cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax, states[0], 3u, samp_opts);
        auto sref3 = propose_dspark_block(cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax, states[3], 17u, samp_opts);
        check(samp_res[0].draft_tokens == sref0.draft_tokens &&
                  samp_res[1].draft_tokens == sref3.draft_tokens &&
                  dspark_batch_propose_hit_count() == h0,
              "guards: temperature>0 must fall back with +0 batch hits");
    }
    {
        ScopedEnvVarDspark dis("VESPERFORGE_ERNIE55_BATCH_PROPOSE", "0");
        const uint64_t h0 = dspark_batch_propose_hit_count();
        std::array<DsparkProposeLane, 2> clean2 = {lanes[0], lanes[3]};
        auto env0_res = propose_dspark_block_batch(
            cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax, clean2);
        check(dspark_batch_propose_hit_count() == h0 &&
                  env0_res[0].draft_tokens == ref0.draft_tokens &&
                  env0_res[1].draft_tokens == ref3.draft_tokens,
              "guards: ENV=0 must fall back to serial with +0 batch hits");
    }
    // Non-exact guard (exact_lanes=false, W=4, gamma=7 -> total_rows=28) must fall back to serial at 0-ULP.
    {
        ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_BATCH_PROPOSE", "1");
        DsparkProposeOptions non_exact = opts;
        non_exact.gamma = cfg.dspark_block_size;
        non_exact.exact_lanes = false;
        non_exact.eval_confidence = false;
        std::array<DsparkProposeLane, 4> ne_lanes = {
            DsparkProposeLane{&states[0], 3u, non_exact},
            DsparkProposeLane{&states[3], 7u, non_exact},
            DsparkProposeLane{&states[0], 11u, non_exact},
            DsparkProposeLane{&states[3], 17u, non_exact},
        };
        const uint64_t h0 = dspark_batch_propose_hit_count();
        auto ne_got = propose_dspark_block_batch(
            cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax, ne_lanes);
        check(dspark_batch_propose_hit_count() == h0,
              "guards: exact_lanes=false must fall back to serial with +0 batch hits");
        for (size_t i = 0; i < ne_lanes.size(); ++i) {
            auto ne_ref = propose_dspark_block(
                cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax,
                *ne_lanes[i].state, ne_lanes[i].anchor_token, ne_lanes[i].opts);
            check(ne_got[i].draft_tokens == ne_ref.draft_tokens,
                  "guards: exact_lanes=false fallback must match serial at 0-ULP");
        }
    }
    // CPU device guard must fall back to serial with +0 batch hits.
    {
        ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_BATCH_PROPOSE", "1");
        ScopedDeviceDspark cpu(mx::Device::cpu);
        const uint64_t h0 = dspark_batch_propose_hit_count();
        std::array<DsparkProposeLane, 2> cpu_lanes = {lanes[0], lanes[3]};
        auto cpu_got = propose_dspark_block_batch(
            cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax, cpu_lanes);
        auto cpu_ref0 = propose_dspark_block(
            cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax, states[0], 3u, opts);
        auto cpu_ref3 = propose_dspark_block(
            cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax, states[3], 17u, opts);
        check(dspark_batch_propose_hit_count() == h0 &&
                  cpu_got[0].draft_tokens == cpu_ref0.draft_tokens &&
                  cpu_got[1].draft_tokens == cpu_ref3.draft_tokens,
              "guards: CPU device must fall back to serial with +0 batch hits");
    }

    std::cout << "[PASS] test_batch_propose_nan_inf_isolation_and_guards\n";
}

// ---------------------------------------------------------------------------
// Test 16: Full accepted in [0..gamma] Rollback Parity on W=4 Cohort
// ---------------------------------------------------------------------------

void test_batch_propose_accepted_0_to_gamma_rollback_0ulp() {
    auto model = make_mini_e2e_dspark_model(9000u);
    const auto& cfg = model.config;
    constexpr int gamma = 3;

    std::vector<Ernie55Session> sess_bat, sess_ref;
    sess_bat.reserve(4);
    sess_ref.reserve(4);
    std::array<int, 4> base_pos{};
    std::array<uint32_t, 4> anchors{};
    for (int i = 0; i < 4; ++i) {
        sess_bat.emplace_back(model);
        sess_ref.emplace_back(model);
        auto prompt = make_token_seq(18 + i * 4, cfg.vocab_size, 9010u + static_cast<uint32_t>(i));
        Array lb = forward_prefill(model, sess_bat[static_cast<size_t>(i)], prompt,
                                   vf::precision::exact, false, true, true);
        Array lr = forward_prefill(model, sess_ref[static_cast<size_t>(i)], prompt,
                                   vf::precision::exact, false, true, true);
        anchors[static_cast<size_t>(i)] = read_verify_targets(lb)[0];
        check(anchors[static_cast<size_t>(i)] == read_verify_targets(lr)[0],
              "rollback_0_gamma: prefill anchor mismatch");
        base_pos[static_cast<size_t>(i)] = sess_bat[static_cast<size_t>(i)].position();
    }

    // Collect ground-truth greedy sequence of length gamma + 1 for each lane.
    std::array<std::vector<uint32_t>, 4> gt;
    for (int i = 0; i < 4; ++i) {
        auto mark = sess_ref[static_cast<size_t>(i)].capture_mark();
        int32_t cur = static_cast<int32_t>(anchors[static_cast<size_t>(i)]);
        for (int step = 0; step < gamma + 1; ++step) {
            Ernie55Session* ptr = &sess_ref[static_cast<size_t>(i)];
            Array sc = forward_decode_batch(model, {&ptr, 1}, {&cur, 1}, vf::precision::exact, true);
            uint32_t nxt = read_verify_targets(sc)[0];
            gt[static_cast<size_t>(i)].push_back(nxt);
            cur = static_cast<int32_t>(nxt);
        }
        sess_ref[static_cast<size_t>(i)].restore_mark(mark);
    }

    // Run batched DSpark proposal across all 4 lanes, then construct verify lanes exercising
    // every accepted count in {0, 1, 2, 3} (= 0..gamma) simultaneously.
    DsparkProposeOptions opts;
    opts.gamma = gamma;
    opts.exact_lanes = true;
    opts.eval_confidence = false;
    std::array<DsparkProposeLane, 4> p_lanes = {
        DsparkProposeLane{&*sess_bat[0].dspark_state, anchors[0], opts},
        DsparkProposeLane{&*sess_bat[1].dspark_state, anchors[1], opts},
        DsparkProposeLane{&*sess_bat[2].dspark_state, anchors[2], opts},
        DsparkProposeLane{&*sess_bat[3].dspark_state, anchors[3], opts},
    };
    {
        ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_BATCH_PROPOSE", "1");
        const uint64_t h0 = dspark_batch_propose_hit_count();
        auto drafts = propose_dspark_block_batch(
            cfg, *model.dspark, model.embed_tokens, model.lm_head, &model.multimax, p_lanes);
        check(dspark_batch_propose_hit_count() == h0 + 1u && drafts.size() == 4,
              "rollback_0_gamma: expected batch propose hit");
    }

    std::array<std::vector<int32_t>, 4> v_toks;
    std::array<VerifyLane, 4> v_lanes;
    for (int i = 0; i < 4; ++i) {
        const size_t idx = static_cast<size_t>(i);
        v_toks[idx].push_back(static_cast<int32_t>(anchors[idx]));
        for (int j = 0; j < gamma; ++j) {
            // Lane i matches exactly i drafts (0, 1, 2, 3) and mismatches at j == i.
            uint32_t tok = (j < i)
                ? gt[idx][static_cast<size_t>(j)]
                : ((gt[idx][static_cast<size_t>(j)] + 1u) % static_cast<uint32_t>(cfg.vocab_size));
            v_toks[idx].push_back(static_cast<int32_t>(tok));
        }
        v_lanes[idx] = VerifyLane{&sess_bat[idx], v_toks[idx], {}};
    }

    auto vres = forward_dspark_verify(model, v_lanes, vf::precision::exact, true);
    for (int i = 0; i < 4; ++i) {
        const size_t idx = static_cast<size_t>(i);
        const int expected_kept = i + 1;
        check(vres[idx].accepted_drafts == i &&
                  vres[idx].kept_verify_rows == expected_kept &&
                  static_cast<int>(vres[idx].emitted_tokens.size()) == expected_kept,
              "rollback_0_gamma: accepted_drafts / kept_verify_rows mismatch");
        check(sess_bat[idx].position() == base_pos[idx] + expected_kept &&
                  sess_bat[idx].dspark_state->committed_length() == base_pos[idx] + expected_kept,
              "rollback_0_gamma: session cursor or DSpark ring committed_length mismatch");
        for (int k = 0; k < expected_kept; ++k) {
            check(vres[idx].emitted_tokens[static_cast<size_t>(k)] == gt[idx][static_cast<size_t>(k)],
                  "rollback_0_gamma: emitted token mismatch");
        }

        // Advance single-step reference by the exact same kept rows and compare SWA rings + next token.
        int32_t cur = static_cast<int32_t>(anchors[idx]);
        for (int k = 0; k < expected_kept; ++k) {
            Ernie55Session* ptr = &sess_ref[idx];
            Array sc = forward_decode_batch(model, {&ptr, 1}, {&cur, 1}, vf::precision::exact, true);
            check(read_verify_targets(sc)[0] == gt[idx][static_cast<size_t>(k)],
                  "rollback_0_gamma: ref greedy mismatch");
            cur = static_cast<int32_t>(gt[idx][static_cast<size_t>(k)]);
        }
        for (int s = 0; s < cfg.dspark_num_stages; ++s) {
            check(bytes_equal_dspark(
                      sess_bat[idx].dspark_state->stage_rings[static_cast<size_t>(s)]
                          .read_recent_chronological(cfg.sliding_window),
                      sess_ref[idx].dspark_state->stage_rings[static_cast<size_t>(s)]
                          .read_recent_chronological(cfg.sliding_window)),
                  "rollback_0_gamma: post-rollback DSpark SWA ring must match ref at 0-ULP");
        }
        // Verify follow-up batched proposal + decode matches reference at 0-ULP.
        Ernie55Session* pb = &sess_bat[idx];
        Ernie55Session* pr = &sess_ref[idx];
        int32_t nxt_in = static_cast<int32_t>(vres[idx].next_anchor);
        Array sb = forward_decode_batch(model, {&pb, 1}, {&nxt_in, 1}, vf::precision::exact, true);
        Array sr = forward_decode_batch(model, {&pr, 1}, {&nxt_in, 1}, vf::precision::exact, true);
        check(read_verify_targets(sb)[0] == read_verify_targets(sr)[0],
              "rollback_0_gamma: post-rollback next token must match ref at 0-ULP");
    }

    std::cout << "[PASS] test_batch_propose_accepted_0_to_gamma_rollback_0ulp\n";
}

// ---------------------------------------------------------------------------
// Test 17: Markov Top-256 Piecewise-Quadratic MultiMax Shortlist & Guards
// ---------------------------------------------------------------------------

void test_markov_top256_shortlist_multimax_0ulp_and_guards() {
    auto run_stock_step = [](const Array& base_logits,
                             const Array& embed_table,
                             const LinearWeight& markov_w2,
                             const MultiMaxWeights& multimax,
                             const Array& embed_idx,
                             const Array& row_idx) {
        Array e = mx::take(embed_table, embed_idx, 0);
        if (e.dtype() != mx::bfloat16) {
            e = mx::astype(e, mx::bfloat16);
        }
        Array bias = ernie55_linear(e, markov_w2, true, mx::float32);
        Array row_base = mx::take(base_logits, row_idx, 0);
        Array ro = dspark_add_multimax_readout(row_base, bias, multimax);
        mx::eval(ro);
        return ro;
    };

    const float r_real[4] = {15.625f, 15.9375f, 8.75f, 0.3671875f};
    const float t_real[4] = {-0.1337890625f, 0.279296875f, -0.09765625f, -0.0301513671875f};
    MultiMaxWeights mm_real;
    mm_real.ranges = mx::astype(Array(r_real, {4}, mx::float32), mx::bfloat16);
    mm_real.ts = mx::astype(Array(t_real, {4}, mx::float32), mx::bfloat16);

    // 1. Mechanical Check 1: 1D flat offset() == 4u views on base_logits, markov_w1_t,
    //    markov_w2, and multimax (ranges/ts), plus cache isolation across offsets.
    {
        constexpr int lanes = 4;
        constexpr int vocab = 1027;
        constexpr int rank = 256;

        Array flat_base = make_f32({lanes * vocab + 4}, 9101u, 6.0f);
        Array base_off = mx::reshape(mx::slice(flat_base, {1}, {1 + lanes * vocab}), {lanes, vocab});

        Array flat_w1 = make_bf16({vocab * rank + 8}, 9102u, 0.15f);
        Array w1_off = mx::reshape(mx::slice(flat_w1, {2}, {2 + vocab * rank}), {vocab, rank});

        Array flat_w2 = make_bf16({vocab * rank + 8}, 9103u, 0.15f);
        Array w2_off0 = mx::reshape(mx::slice(flat_w2, {0}, {vocab * rank}), {vocab, rank});
        Array w2_off4 = mx::reshape(mx::slice(flat_w2, {2}, {2 + vocab * rank}), {vocab, rank});

        Array flat_r = mx::concatenate({mx::zeros({2}, mx::bfloat16), mm_real.ranges, mx::zeros({2}, mx::bfloat16)}, 0);
        Array flat_t = mx::concatenate({mx::zeros({2}, mx::bfloat16), mm_real.ts, mx::zeros({2}, mx::bfloat16)}, 0);
        MultiMaxWeights mm_off;
        mm_off.ranges = mx::slice(flat_r, {2}, {6});
        mm_off.ts = mx::slice(flat_t, {2}, {6});

        mx::eval(base_off, w1_off, w2_off0, w2_off4, mm_off.ranges, mm_off.ts);
        check(base_off.flags().row_contiguous && base_off.offset() == 4u,
              "markov_top256: base_off must be row_contiguous with offset()==4u");
        check(w1_off.flags().row_contiguous && w1_off.offset() == 4u,
              "markov_top256: w1_off must be row_contiguous with offset()==4u");
        check(w2_off4.flags().row_contiguous && w2_off4.offset() == 4u,
              "markov_top256: w2_off4 must be row_contiguous with offset()==4u");
        check(mm_off.ranges.flags().row_contiguous && mm_off.ranges.offset() == 4u &&
                  mm_off.ts.flags().row_contiguous && mm_off.ts.offset() == 4u,
              "markov_top256: multimax views must be row_contiguous with offset()==4u");

        // Prime group norm cache on offset()==0u, then verify offset()==4u computes distinct norms.
        Array norms0 = ernie55_markov_group_row_norms(w2_off0);
        Array norms4 = ernie55_markov_group_row_norms(w2_off4);
        check(!bytes_equal_dspark(norms0, norms4),
              "markov_top256: group norm cache must distinguish offset()==0u vs offset()==4u");

        const int32_t e_idx_buf[4] = {13, 257, 619, 1026};
        const int32_t r_idx_buf[4] = {0, 1, 2, 3};
        Array e_idx = detail::make_int32_array(e_idx_buf, {4});
        Array r_idx = detail::make_int32_array(r_idx_buf, {4});

        ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_MARKOV_TOP256", "1");
        const uint64_t sh0 = dspark_markov_shortlist_hit_count();
        const uint64_t st0 = dspark_markov_step_hit_count();
        auto sl = ernie55_markov_shortlist_init(base_off, w2_off4, mm_off);
        check(sl.has_value() && dspark_markov_shortlist_hit_count() == sh0 + 1u,
              "markov_top256: expected shortlist hit on offset()==4u views");
        auto got = ernie55_markov_step_fused(*sl, w1_off, w2_off4, e_idx, r_idx);
        mx::eval(got.readout, got.next_tok);
        check(dspark_markov_step_hit_count() == st0 + 1u,
              "markov_top256: expected markov step hit on offset()==4u views");

        Array ref = run_stock_step(base_off, w1_off, LinearWeight::make_dense(w2_off4), mm_off, e_idx, r_idx);
        check(bytes_equal_dspark(got.readout, ref),
              "markov_top256: offset()==4u views must match stock at 0-ULP");
    }

    // 2. Mechanical Check 2: Extreme high logits crossing t3 < 0 concave peak (l* ~= 21.58).
    //    Includes both direct inversion (base=30 suppressed below base=21.5) and bias-induced
    //    overtake where an omitted logit at base=24.0 is pulled down by negative bias toward
    //    21.58 to beat the shortlist candidate.
    {
        constexpr int lanes = 4;
        constexpr int vocab = 1024;
        constexpr int rank = 256;
        std::vector<float> base_buf(static_cast<size_t>(lanes) * vocab, -2.0f);
        std::vector<float> w1_buf(static_cast<size_t>(vocab) * rank, 0.0f);
        std::vector<float> w2_buf(static_cast<size_t>(vocab) * rank, 0.0f);

        // Lane 0: base=30.0 (pushed down by t3<0) vs base=21.5 (near concave peak) in same group.
        base_buf[0 * vocab + 10] = 30.0f;
        base_buf[0 * vocab + 11] = 21.5f;
        base_buf[0 * vocab + 500] = 28.0f;

        // Lane 1: omitted token at base=24.5 gets negative bias -2.9 -> raw=21.6 beats candidate at 20.0.
        base_buf[1 * vocab + 40] = 20.0f;   // group 10 candidate (f(20.0) > f(24.5))
        base_buf[1 * vocab + 41] = 24.5f;   // omitted in group 10, pulled toward 21.58 by bias
        for (int k = 0; k < rank; ++k) {
            w1_buf[1 * rank + k] = 0.25f;
            w2_buf[41 * rank + k] = -0.045f;  // dot ~= 256 * 0.25 * -0.045 = -2.88 -> raw ~= 21.62
        }

        // Lane 2: extreme high logits [20..35] spread across many groups.
        for (int v = 0; v < vocab; ++v) {
            base_buf[2 * vocab + v] = 20.0f + 15.0f * static_cast<float>(v % 31) / 30.0f;
        }
        // Lane 3: all-equal vocabulary logits -> lowest-ID tie-break (id == 0).
        for (int v = 0; v < vocab; ++v) {
            base_buf[3 * vocab + v] = 21.5f;
        }

        Array base_arr(base_buf.data(), {lanes, vocab}, mx::float32);
        Array w1_arr = mx::astype(Array(w1_buf.data(), {vocab, rank}, mx::float32), mx::bfloat16);
        Array w2_arr = mx::astype(Array(w2_buf.data(), {vocab, rank}, mx::float32), mx::bfloat16);
        const int32_t e_idx_buf[4] = {0, 1, 2, 3};
        const int32_t r_idx_buf[4] = {0, 1, 2, 3};
        Array e_idx = detail::make_int32_array(e_idx_buf, {4});
        Array r_idx = detail::make_int32_array(r_idx_buf, {4});

        ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_MARKOV_TOP256", "1");
        auto sl = ernie55_markov_shortlist_init(base_arr, w2_arr, mm_real);
        check(sl.has_value(), "markov_top256: concave t3<0 shortlist init failed");
        auto got = ernie55_markov_step_fused(*sl, w1_arr, w2_arr, e_idx, r_idx);
        mx::eval(got.readout);
        Array ref = run_stock_step(base_arr, w1_arr, LinearWeight::make_dense(w2_arr), mm_real, e_idx, r_idx);
        check(bytes_equal_dspark(got.readout, ref),
              "markov_top256: concave t3<0 overtake & tie-break must match stock at 0-ULP");

        const uint32_t* gp = got.readout.data<uint32_t>();
        check(gp[0] == 1u && gp[1] == 11u, "markov_top256: lane 0 concave peak winner must be 11");
        check(gp[2] == 1u && gp[3] == 41u, "markov_top256: lane 1 bias-pulled concave winner must be 41");
        check(gp[6] == 1u && gp[7] == 0u, "markov_top256: lane 3 all-equal tie-break must pick 0");
    }

    // 3. Mechanical Check 3: Cross-lane qNaN / +-Inf / subnormal / -0.0f isolation,
    //    plus rank=16 and vocab=256 (1 element/group) boundary coverage.
    for (int rank : {16, 256}) {
        for (int vocab : {256, 1027}) {
            constexpr int lanes = 4;
            std::mt19937 rng(9200u + static_cast<uint32_t>(rank + vocab));
            std::uniform_real_distribution<float> bdist(-6.0f, 12.0f);
            std::vector<float> base_buf(static_cast<size_t>(lanes) * static_cast<size_t>(vocab));
            for (float& v : base_buf) v = bdist(rng);
            // Inject subnormal and -0.0f in clean lanes, qNaN and +-Inf in lane 1.
            uint32_t sub_bits = 0x00000001u;
            float sub_f32 = 0.0f;
            std::memcpy(&sub_f32, &sub_bits, sizeof(float));
            base_buf[0 * vocab + 3] = sub_f32;
            base_buf[2 * vocab + 7] = -0.0f;
            base_buf[1 * vocab + (vocab - 1)] = std::numeric_limits<float>::quiet_NaN();
            base_buf[1 * vocab + 5] = std::numeric_limits<float>::infinity();
            base_buf[1 * vocab + 9] = -std::numeric_limits<float>::infinity();

            Array base_arr(base_buf.data(), {lanes, vocab}, mx::float32);
            Array w1_arr = make_bf16({vocab, rank}, 9210u + static_cast<uint32_t>(rank), 0.12f);
            Array w2_arr = make_bf16({vocab, rank}, 9220u + static_cast<uint32_t>(vocab), 0.12f);
            const int32_t e_idx_buf[4] = {0, 1, 2, 3};
            const int32_t r_idx_buf[4] = {0, 1, 2, 3};
            Array e_idx = detail::make_int32_array(e_idx_buf, {4});
            Array r_idx = detail::make_int32_array(r_idx_buf, {4});

            ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_MARKOV_TOP256", "1");
            auto sl = ernie55_markov_shortlist_init(base_arr, w2_arr, mm_real);
            check(sl.has_value(), "markov_top256: rank/vocab boundary shortlist init failed");
            auto got = ernie55_markov_step_fused(*sl, w1_arr, w2_arr, e_idx, r_idx);
            mx::eval(got.readout);
            Array ref = run_stock_step(base_arr, w1_arr, LinearWeight::make_dense(w2_arr), mm_real, e_idx, r_idx);
            check(bytes_equal_dspark(got.readout, ref),
                  "markov_top256: cross-lane qNaN/Inf/subnormal isolation must match stock at 0-ULP");

            const uint32_t* gp = got.readout.data<uint32_t>();
            check(gp[0] == 1u && gp[2] == 0u && gp[4] == 1u && gp[6] == 1u,
                  "markov_top256: only poisoned lane 1 may fail finiteness");
        }
    }

    // 4. Mechanical Check 4: Production propose_dspark_block (W=1) and
    //    propose_dspark_block_batch (W=2..4, eval_confidence=true/false) + CPU / !apply_mm / keep_logits guards.
    {
        auto f = make_fixture(9300u, true);
        // Use vocab >= 256 so production propose_dspark_block/_batch activate the 256-group shortlist.
        f.cfg.vocab_size = 512;
        f.cfg.validate();
        f.embed_tokens = make_bf16({f.cfg.vocab_size, f.cfg.hidden_size}, 9301u, 0.4f);
        f.lm_head = make_dense_linear(f.cfg.vocab_size, f.cfg.hidden_size, 9302u, 0.25f);
        f.dspark.markov_w1 = make_bf16({f.cfg.dspark_markov_rank, f.cfg.vocab_size}, 9303u, 0.2f);
        f.dspark.markov_w1_t.reset();
        f.dspark.markov_w2 = make_dense_linear(f.cfg.vocab_size, f.cfg.dspark_markov_rank, 9304u, 0.2f);
        f.dspark.finish_weights();
        const auto& cfg = f.cfg;
        const int cap_dim = static_cast<int>(cfg.dspark_target_layer_ids.size()) * cfg.hidden_size;

        std::vector<Ernie55DsparkState> states;
        for (int i = 0; i < 4; ++i) {
            states.emplace_back(cfg);
            commit_context(cfg, f.dspark, states.back(),
                           make_bf16({10 + i * 2, cap_dim}, 9310u + static_cast<uint32_t>(i), 0.25f),
                           0, true);
        }

        for (bool eval_conf : {false, true}) {
            DsparkProposeOptions opts;
            opts.gamma = 3;
            opts.exact_lanes = true;
            opts.eval_confidence = eval_conf;

            DsparkProposal w1_fast, w1_ref;
            {
                ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_MARKOV_TOP256", "1");
                const uint64_t sh0 = dspark_markov_shortlist_hit_count();
                const uint64_t st0 = dspark_markov_step_hit_count();
                w1_fast = propose_dspark_block(
                    cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax, states[0], 17u, opts);
                check(dspark_markov_shortlist_hit_count() == sh0 + 1u &&
                          dspark_markov_step_hit_count() == st0 + 3u,
                      "markov_top256: W=1 propose_dspark_block must hit shortlist + 3 steps");
            }
            {
                ScopedEnvVarDspark dis("VESPERFORGE_ERNIE55_MARKOV_TOP256", "0");
                w1_ref = propose_dspark_block(
                    cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax, states[0], 17u, opts);
            }
            check(w1_fast.draft_tokens == w1_ref.draft_tokens &&
                      w1_fast.confidence_logits == w1_ref.confidence_logits,
                  "markov_top256: W=1 propose_dspark_block must match ENV=0 at 0-ULP");

            std::array<DsparkProposeLane, 4> lanes = {
                DsparkProposeLane{&states[0], 17u, opts},
                DsparkProposeLane{&states[1], 31u, opts},
                DsparkProposeLane{&states[2], 63u, opts},
                DsparkProposeLane{&states[3], 127u, opts},
            };
            std::vector<DsparkProposal> w4_fast, w4_ref;
            {
                ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_MARKOV_TOP256", "1");
                const uint64_t sh0 = dspark_markov_shortlist_hit_count();
                const uint64_t st0 = dspark_markov_step_hit_count();
                w4_fast = propose_dspark_block_batch(
                    cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax, lanes);
                check(dspark_markov_shortlist_hit_count() == sh0 + 1u &&
                          dspark_markov_step_hit_count() == st0 + 3u,
                      "markov_top256: W=4 propose_dspark_block_batch must hit shortlist + 3 steps");
            }
            {
                ScopedEnvVarDspark dis("VESPERFORGE_ERNIE55_MARKOV_TOP256", "0");
                w4_ref = propose_dspark_block_batch(
                    cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax, lanes);
            }
            for (size_t i = 0; i < 4; ++i) {
                check(w4_fast[i].draft_tokens == w4_ref[i].draft_tokens &&
                          w4_fast[i].confidence_logits == w4_ref[i].confidence_logits,
                      "markov_top256: W=4 propose_dspark_block_batch must match ENV=0 at 0-ULP");
            }
        }

        // Guard: !apply_mm (multimax == nullptr) and keep_logits must not hit shortlist.
        {
            ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_MARKOV_TOP256", "1");
            const uint64_t sh0 = dspark_markov_shortlist_hit_count();
            DsparkProposeOptions opts;
            opts.gamma = 2;
            opts.exact_lanes = true;
            opts.eval_confidence = false;
            auto p_nomm = propose_dspark_block(
                cfg, f.dspark, f.embed_tokens, f.lm_head, nullptr, states[0], 17u, opts);
            check(dspark_markov_shortlist_hit_count() == sh0 && p_nomm.draft_tokens.size() == 2,
                  "markov_top256: multimax==nullptr must bypass shortlist");

            opts.return_step_logits = true;
            auto p_keep = propose_dspark_block(
                cfg, f.dspark, f.embed_tokens, f.lm_head, &f.multimax, states[0], 17u, opts);
            check(dspark_markov_shortlist_hit_count() == sh0 && p_keep.step_logits.has_value(),
                  "markov_top256: return_step_logits must bypass shortlist");
        }

        // Guard: CPU device must bypass shortlist cleanly.
        {
            const auto prev_dev = mx::default_device();
            mx::set_default_device(mx::Device::cpu);
            try {
                const uint64_t sh0 = dspark_markov_shortlist_hit_count();
                auto sl_cpu = ernie55_markov_shortlist_init(
                    make_f32({2, 256}, 9350u, 2.0f), f.dspark.markov_w2.weight, f.multimax);
                check(!sl_cpu.has_value() && dspark_markov_shortlist_hit_count() == sh0,
                      "markov_top256: CPU device must return nullopt without incrementing hit count");
                mx::set_default_device(prev_dev);
            } catch (...) {
                mx::set_default_device(prev_dev);
                throw;
            }
        }
    }

    std::cout << "[PASS] test_markov_top256_shortlist_multimax_0ulp_and_guards\n";
}

void test_c102_tail_trim_span_fold_concat_and_shared_fp8_0ulp() {
    // 1. finish_weights() prewarm must warm span-fold + concat-taps with zero counter leak.
    {
        const uint64_t fs0 = dspark_fold_mean_spans_hit_count();
        const uint64_t ct0 = dspark_concat_taps_hit_count();
        auto model = make_mini_e2e_dspark_model(4096);
        (void)model;
        check(dspark_fold_mean_spans_hit_count() == fs0 &&
                  dspark_concat_taps_hit_count() == ct0,
              "c102: finish_weights prewarm must not leak span-fold or concat-taps hit counters");
    }

    // 2. 1D true 4B-offset slice (offset() == 4u && offset() % 16 == 4u) for both
    //    fold_target_streams_mean_spans and concat_target_taps_bf16.
    {
        constexpr int n = 12;
        constexpr int hc = 4;
        constexpr int d = 64;
        const int total = n * hc * d;
        Array base = mx::random::normal({2 + total}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(9401));
        mx::eval(base);
        mx::synchronize();
        Array shifted = mx::reshape(mx::slice(base, {2}, {2 + total}), {n, hc, d});
        mx::eval(shifted);
        mx::synchronize();
        check(shifted.flags().row_contiguous && shifted.offset() == 4u && (shifted.offset() % 16u) == 4u,
              "c102: 1D 4B-offset slice for span-fold must have offset==4u && %16==4");

        const std::array<DsparkRowSpan, 3> spans{{{1, 2}, {5, 3}, {10, 2}}};
        Array got_fold(0.0f), ref_fold(0.0f);
        uint64_t hits_fold = 0;
        {
            ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_DSPARK_FUSED", "1");
            const uint64_t h0 = dspark_fold_mean_spans_hit_count();
            got_fold = fold_target_streams_mean_spans(shifted, spans);
            hits_fold = dspark_fold_mean_spans_hit_count() - h0;
        }
        {
            ScopedEnvVarDspark dis("VESPERFORGE_ERNIE55_DSPARK_FUSED", "0");
            const uint64_t h0 = dspark_fold_mean_spans_hit_count();
            ref_fold = fold_target_streams_mean_spans(shifted, spans);
            check(dspark_fold_mean_spans_hit_count() == h0,
                  "c102: span-fold ENV=0 must record 0 hits");
        }
        check(hits_fold == 1u && bytes_equal_dspark(got_fold, ref_fold),
              "c102: span-fold 4B-offset slice must hit GPU kernel at 0-ULP");

        // 1D true 4B-offset slice for concat_target_taps_bf16.
        constexpr int rows_c = 7;
        const int elem_c = rows_c * d;
        Array b0 = mx::random::normal({2 + elem_c}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(9402));
        Array b1 = mx::random::normal({2 + elem_c}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(9403));
        Array b2 = mx::random::normal({2 + elem_c}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(9404));
        mx::eval(b0, b1, b2);
        mx::synchronize();
        Array t0 = mx::reshape(mx::slice(b0, {2}, {2 + elem_c}), {rows_c, d});
        Array t1 = mx::reshape(mx::slice(b1, {2}, {2 + elem_c}), {rows_c, d});
        Array t2 = mx::reshape(mx::slice(b2, {2}, {2 + elem_c}), {rows_c, d});
        mx::eval(t0, t1, t2);
        mx::synchronize();
        check(t0.offset() == 4u && (t0.offset() % 16u) == 4u &&
                  t1.offset() == 4u && t2.offset() == 4u,
              "c102: 1D 4B-offset slices for concat-taps must have offset==4u && %16==4");
        Array got_cat(0.0f), ref_cat(0.0f);
        uint64_t hits_cat = 0;
        {
            ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_DSPARK_FUSED", "1");
            const uint64_t h0 = dspark_concat_taps_hit_count();
            got_cat = concat_target_taps_bf16(t0, t1, t2);
            hits_cat = dspark_concat_taps_hit_count() - h0;
        }
        {
            ScopedEnvVarDspark dis("VESPERFORGE_ERNIE55_DSPARK_FUSED", "0");
            const uint64_t h0 = dspark_concat_taps_hit_count();
            ref_cat = concat_target_taps_bf16(t0, t1, t2);
            check(dspark_concat_taps_hit_count() == h0,
                  "c102: concat-taps ENV=0 must record 0 hits");
        }
        check(hits_cat == 1u && bytes_equal_dspark(got_cat, ref_cat),
              "c102: concat-taps 4B-offset slice must hit GPU kernel at 0-ULP");
    }

    // 3. Discarded prefix qNaN / +/-Inf isolation with kept tail finite / -0.0f / subnormal.
    {
        constexpr int n = 16;
        constexpr int hc = 4;
        constexpr int d = 64;
        std::vector<float> buf(static_cast<size_t>(n * hc * d), 0.25f);
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float pinf = std::numeric_limits<float>::infinity();
        const float ninf = -std::numeric_limits<float>::infinity();
        for (int r = 0; r < n; ++r) {
            const bool discarded = (r < 4) || (r >= 6 && r < 11) || (r == 15);
            for (int s = 0; s < hc; ++s) {
                for (int c = 0; c < d; ++c) {
                    const size_t idx = (static_cast<size_t>(r) * hc + s) * d + c;
                    if (discarded) {
                        buf[idx] = (c % 3 == 0) ? qnan : ((c % 3 == 1) ? pinf : ninf);
                    } else if (c == 0) {
                        buf[idx] = -0.0f;
                    } else if (c == 1) {
                        buf[idx] = 1e-40f;  // subnormal in bf16
                    } else {
                        buf[idx] = 0.125f * static_cast<float>((r + s + c) % 11 - 5);
                    }
                }
            }
        }
        Array x = mx::astype(Array(buf.data(), {n, hc, d}, mx::float32), mx::bfloat16);
        mx::eval(x);
        mx::synchronize();
        const std::array<DsparkRowSpan, 2> spans{{{4, 2}, {11, 4}}};
        Array got(0.0f), ref(0.0f);
        {
            ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_DSPARK_FUSED", "1");
            const uint64_t h0 = dspark_fold_mean_spans_hit_count();
            got = fold_target_streams_mean_spans(x, spans);
            check(dspark_fold_mean_spans_hit_count() == h0 + 1u,
                  "c102: qNaN/Inf isolation test must hit GPU span-fold kernel");
        }
        {
            ScopedEnvVarDspark dis("VESPERFORGE_ERNIE55_DSPARK_FUSED", "0");
            ref = fold_target_streams_mean_spans(x, spans);
        }
        Array all_fin = mx::all(mx::isfinite(mx::astype(got, mx::float32)));
        mx::eval(all_fin);
        check(all_fin.item<bool>() && bytes_equal_dspark(got, ref),
              "c102: discarded prefix qNaN/±Inf must not contaminate kept tail spans (0-ULP)");
    }

    // 4. CPU device fallback for both fold_target_streams_mean_spans and concat_target_taps_bf16.
    {
        Array x = make_bf16({8, 4, 64}, 9410u);
        Array t0 = make_bf16({4, 64}, 9411u);
        Array t1 = make_bf16({4, 64}, 9412u);
        Array t2 = make_bf16({4, 64}, 9413u);
        mx::eval(x, t0, t1, t2);
        const std::array<DsparkRowSpan, 2> spans{{{1, 2}, {5, 2}}};
        Array ref_f(0.0f), ref_c(0.0f);
        {
            ScopedEnvVarDspark dis("VESPERFORGE_ERNIE55_DSPARK_FUSED", "0");
            ref_f = fold_target_streams_mean_spans(x, spans);
            ref_c = concat_target_taps_bf16(t0, t1, t2);
        }
        const auto prev_dev = mx::default_device();
        mx::set_default_device(mx::Device::cpu);
        try {
            const uint64_t fs0 = dspark_fold_mean_spans_hit_count();
            const uint64_t ct0 = dspark_concat_taps_hit_count();
            Array cpu_f = fold_target_streams_mean_spans(x, spans);
            Array cpu_c = concat_target_taps_bf16(t0, t1, t2);
            check(dspark_fold_mean_spans_hit_count() == fs0 &&
                      dspark_concat_taps_hit_count() == ct0 &&
                      bytes_equal_dspark(cpu_f, ref_f) &&
                      bytes_equal_dspark(cpu_c, ref_c),
                  "c102: CPU fallback must record 0 GPU hits and match at 0-ULP");
            mx::set_default_device(prev_dev);
        } catch (...) {
            mx::set_default_device(prev_dev);
            throw;
        }
    }

    // 5. Shared FP8 single-dequantization on heterogeneous {144, 8, 144, 15} crossing
    //    the 16-row threshold, plus <2 ge16 guard, ENV=0, and CPU fallback.
    {
        auto make_fp8_w = [](int out_d, int in_d, uint32_t seed) {
            std::mt19937 rng(seed);
            std::uniform_int_distribution<uint32_t> dist(0u, 110u);
            std::vector<uint8_t> w(static_cast<size_t>(out_d) * static_cast<size_t>(in_d));
            for (auto& b : w) b = static_cast<uint8_t>(dist(rng));
            const int sr = (out_d + 127) / 128;
            const int sc = (in_d + 127) / 128;
            std::vector<float> s(static_cast<size_t>(sr) * static_cast<size_t>(sc), 0.05f);
            Array wa(w.data(), {out_d, in_d}, mx::uint8);
            Array sa(s.data(), {sr, sc}, mx::float32);
            mx::eval(wa, sa);
            return LinearWeight::make_fp8_block(wa, sa);
        };
        Ernie55Config cfg;
        cfg.hidden_size = 256;
        cfg.hc_mult = 4;
        cfg.dspark_num_stages = 3;
        cfg.dspark_target_layer_ids = {1, 2, 3};
        cfg.sliding_window = 128;
        cfg.head_dim = 512;
        cfg.qk_nope_head_dim = 448;
        cfg.qk_rope_head_dim = 64;
        cfg.q_lora_rank = 128;
        cfg.rope_interleave = true;
        cfg.rms_norm_eps = 1e-6f;

        Ernie55DsparkWeights dw;
        dw.feature_projection = make_fp8_w(cfg.hidden_size, 3 * cfg.hidden_size, 9420u);
        dw.feature_norm = make_pos_bf16({cfg.hidden_size}, 9421u);
        dw.stages.resize(cfg.dspark_num_stages);
        for (int s = 0; s < cfg.dspark_num_stages; ++s) {
            auto q_w = make_fp8_w(cfg.q_lora_rank, cfg.hidden_size, 9430u + static_cast<uint32_t>(s) * 4u);
            auto kv_w = make_fp8_w(cfg.head_dim, cfg.hidden_size, 9431u + static_cast<uint32_t>(s) * 4u);
            dw.stages[s].attn.linear_q_down_proj = q_w;
            dw.stages[s].attn.linear_kv_proj = kv_w;
            vf::bailing::pack_fp8_parts(
                dw.stages[s].attn.packed_qkv,
                std::array{&dw.stages[s].attn.linear_q_down_proj, &dw.stages[s].attn.linear_kv_proj},
                false);
            dw.stages[s].attn.kv_layernorm = make_pos_bf16({cfg.head_dim}, 9432u + static_cast<uint32_t>(s) * 4u);
        }

        const std::array<int, 4> lens = {144, 8, 144, 15};
        std::array<Array, 4> caps = {
            make_bf16({lens[0], 3 * cfg.hidden_size}, 9440u),
            make_bf16({lens[1], 3 * cfg.hidden_size}, 9441u),
            make_bf16({lens[2], 3 * cfg.hidden_size}, 9442u),
            make_bf16({lens[3], 3 * cfg.hidden_size}, 9443u),
        };
        Array packed = mx::concatenate({caps[0], caps[1], caps[2], caps[3]}, 0);
        mx::eval(packed);

        std::vector<Ernie55DsparkState> st_coh, st_pack, st_ref;
        for (int i = 0; i < 4; ++i) {
            st_coh.emplace_back(cfg);
            st_pack.emplace_back(cfg);
            st_ref.emplace_back(cfg);
        }
        std::array<DsparkCommitLane, 4> cl_coh = {
            DsparkCommitLane{&st_coh[0], caps[0], 0},
            DsparkCommitLane{&st_coh[1], caps[1], 0},
            DsparkCommitLane{&st_coh[2], caps[2], 0},
            DsparkCommitLane{&st_coh[3], caps[3], 0},
        };
        std::array<DsparkCommitLane, 4> cl_ref = {
            DsparkCommitLane{&st_ref[0], caps[0], 0},
            DsparkCommitLane{&st_ref[1], caps[1], 0},
            DsparkCommitLane{&st_ref[2], caps[2], 0},
            DsparkCommitLane{&st_ref[3], caps[3], 0},
        };
        std::array<DsparkPackedCommitLane, 4> pl_pack = {
            DsparkPackedCommitLane{&st_pack[0], 0, lens[0]},
            DsparkPackedCommitLane{&st_pack[1], 0, lens[1]},
            DsparkPackedCommitLane{&st_pack[2], 0, lens[2]},
            DsparkPackedCommitLane{&st_pack[3], 0, lens[3]},
        };

        {
            ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_DSPARK_COHORT_COMMIT", "1");
            const uint64_t h0 = dspark_cohort_shared_fp8_hit_count();
            commit_context_cohort(cfg, dw, cl_coh, /*exact_lanes=*/false);
            commit_context_cohort_packed(cfg, dw, pl_pack, packed, /*exact_lanes=*/false);
            check(dspark_cohort_shared_fp8_hit_count() == h0 + 2u,
                  "c102: heterogeneous {144,8,144,15} FP8 commit must hit shared FP8 path twice");
        }
        {
            ScopedEnvVarDspark dis("VESPERFORGE_ERNIE55_DSPARK_COHORT_COMMIT", "0");
            const uint64_t h0 = dspark_cohort_shared_fp8_hit_count();
            commit_context_cohort(cfg, dw, cl_ref, /*exact_lanes=*/false);
            check(dspark_cohort_shared_fp8_hit_count() == h0,
                  "c102: COHORT_COMMIT=0 must not hit shared FP8 path");
        }
        for (int i = 0; i < 4; ++i) {
            check(st_coh[i].committed_length() == lens[i] &&
                      st_pack[i].committed_length() == lens[i] &&
                      st_ref[i].committed_length() == lens[i],
                  "c102: heterogeneous shared FP8 committed length mismatch");
            for (int s = 0; s < cfg.dspark_num_stages; ++s) {
                check(bytes_equal_dspark(st_coh[i].stage_rings[s].ring_array(),
                                         st_ref[i].stage_rings[s].ring_array()) &&
                          bytes_equal_dspark(st_pack[i].stage_rings[s].ring_array(),
                                             st_ref[i].stage_rings[s].ring_array()),
                      "c102: heterogeneous {144,8,144,15} shared FP8 rings must match stock at 0-ULP");
            }
        }

        // Guard: <2 lanes with keep >= 16 must bypass shared FP8 path.
        {
            ScopedEnvVarDspark en("VESPERFORGE_ERNIE55_DSPARK_COHORT_COMMIT", "1");
            std::vector<Ernie55DsparkState> st_g;
            for (int i = 0; i < 3; ++i) st_g.emplace_back(cfg);
            std::array<DsparkCommitLane, 3> cl_g = {
                DsparkCommitLane{&st_g[0], caps[0], 0},  // 144 (>=16)
                DsparkCommitLane{&st_g[1], caps[1], 0},  // 8 (<16)
                DsparkCommitLane{&st_g[2], caps[3], 0},  // 15 (<16)
            };
            const uint64_t h0 = dspark_cohort_shared_fp8_hit_count();
            commit_context_cohort(cfg, dw, cl_g, /*exact_lanes=*/false);
            check(dspark_cohort_shared_fp8_hit_count() == h0,
                  "c102: <2 lanes with keep>=16 must bypass shared FP8 path");
        }
    }

    // 6. Peak memory gate on 4x1024 D=4096 tail fold+concat: peak_on + 160 MiB <= peak_off.
    {
        constexpr int total_rows = 4096;
        constexpr int hc = 4;
        constexpr int d = 4096;
        constexpr int ring_cap = 144;
        std::array<Array, 3> taps = {
            mx::zeros({total_rows, hc, d}, mx::bfloat16),
            mx::zeros({total_rows, hc, d}, mx::bfloat16),
            mx::zeros({total_rows, hc, d}, mx::bfloat16),
        };
        mx::eval(taps[0], taps[1], taps[2]);
        mx::synchronize();

        std::array<DsparkRowSpan, 4> spans = {
            DsparkRowSpan{1024 - ring_cap, ring_cap},
            DsparkRowSpan{2048 - ring_cap, ring_cap},
            DsparkRowSpan{3072 - ring_cap, ring_cap},
            DsparkRowSpan{4096 - ring_cap, ring_cap},
        };

        auto measure_peak = [&](bool compact) -> size_t {
            mx::synchronize();
            mx::clear_cache();
            mx::reset_peak_memory();
            const size_t base = mx::get_active_memory();
            if (compact) {
                Array f0 = fold_target_streams_mean_spans(taps[0], spans);
                Array f1 = fold_target_streams_mean_spans(taps[1], spans);
                Array f2 = fold_target_streams_mean_spans(taps[2], spans);
                Array cat = concat_target_taps_bf16(f0, f1, f2);
                mx::eval(cat);
            } else {
                Array f0 = fold_target_streams_mean(taps[0]);
                Array f1 = fold_target_streams_mean(taps[1]);
                Array f2 = fold_target_streams_mean(taps[2]);
                Array cat = mx::concatenate({f0, f1, f2}, 1);
                mx::eval(cat);
            }
            mx::synchronize();
            const size_t pk = mx::get_peak_memory();
            return pk > base ? pk - base : 0u;
        };

        const size_t peak_off = measure_peak(false);
        const size_t peak_on = measure_peak(true);
        constexpr size_t kMinSavings = 160ull * 1024ull * 1024ull;
        check(peak_on + kMinSavings <= peak_off,
              "c102: compact span-fold + concat-taps must save at least 160 MiB peak on 4x1024 D=4096");
    }

    std::cout << "[PASS] test_c102_tail_trim_span_fold_concat_and_shared_fp8_0ulp\n";
}

}  // namespace

int main() {
    try {
        test_3stage_swa_bidirectional_parity();
        test_markov_multimax_confidence_parity();
        test_ring_isolation_and_rollback();
        test_greedy_and_sampled_verify();
        test_finish_weights_parity();
        test_fused_ops_dspark_e2e_parity();
        test_dspark_fused_fold_and_readout_0ulp_and_guards();
        test_prefill_tail_trim_and_capture_targets_0ulp();
        test_cohort_commit_verify_0ulp_and_guards();
        test_cohort_commit_fp8_hd512_non_exact_0ulp();
        test_cohort_commit_row_isolated_special_values();
        test_markov_w1_t_0ulp_and_zero_vram();
        test_batch_propose_0ulp_and_offset_4u_view();
        test_batch_propose_mixed_batch_and_stop_0ulp();
        test_batch_propose_nan_inf_isolation_and_guards();
        test_batch_propose_accepted_0_to_gamma_rollback_0ulp();
        test_markov_top256_shortlist_multimax_0ulp_and_guards();
        test_c102_tail_trim_span_fold_concat_and_shared_fp8_0ulp();
        std::cout << "ALL ERNIE 5.5 DSPARK TESTS PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
