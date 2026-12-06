#pragma once

// Independent scalar reference oracle for DeepSeek-V4.1-Flash operators and
// standalone 3-layer mini DSpark draft contract.
//
// Adapts the upstream DeepSeek-V4.1-Flash reference algorithms (MIT) in plain
// CPU FP32/BF16 arithmetic, independent of the MLX GPU graph in native/deepseek41*.hpp.

#include <mlx/mlx.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vf::dsv41::ref {

namespace mx = mlx::core;

inline float bf16_round(float v) {
    return static_cast<float>(mx::bfloat16_t(v));
}

inline uint16_t bf16_bits(float v) {
    mx::bfloat16_t b(v);
    uint16_t out = 0;
    std::memcpy(&out, &b, sizeof(out));
    return out;
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float softplus_f32(float x) {
    return (x > 20.0f) ? x : std::log1p(std::exp(x));
}

inline std::vector<float> rms_norm_ref(const std::vector<float>& x,
                                       const std::vector<float>& weight,
                                       float eps) {
    const size_t d = x.size();
    float sq = 0.0f;
    for (size_t i = 0; i < d; ++i) {
        const float xf = bf16_round(x[i]);
        sq += xf * xf;
    }
    const float inv = 1.0f / std::sqrt(sq / static_cast<float>(d) + eps);
    std::vector<float> out(d);
    for (size_t i = 0; i < d; ++i) {
        out[i] = bf16_round(bf16_round(x[i]) * inv * weight[i]);
    }
    return out;
}

// Reference mHC split + Sinkhorn (official model.py:953-961 and kernel.py:426-460).
struct HcMixRef {
    std::vector<float> pre;   // [hc]
    std::vector<float> post;  // [hc]
    std::vector<float> comb;  // [hc * hc]
};

inline HcMixRef hc_mixes_ref(const std::vector<float>& x_bf16_flat,  // [hc * dim]
                             const std::vector<float>& hc_fn,        // [mix_hc * hc * dim]
                             const std::vector<float>& hc_scale,     // [3]
                             const std::vector<float>& hc_base,      // [mix_hc]
                             int hc,
                             int dim,
                             int sinkhorn_iters,
                             float norm_eps,
                             float hc_eps) {
    const int hc_dim = hc * dim;
    const int mix_hc = (2 + hc) * hc;
    float sq = 0.0f;
    for (int i = 0; i < hc_dim; ++i) {
        sq += x_bf16_flat[static_cast<size_t>(i)] * x_bf16_flat[static_cast<size_t>(i)];
    }
    const float rsqrt_v = 1.0f / std::sqrt(sq / static_cast<float>(hc_dim) + norm_eps);

    // Official order: linear(x) * rsqrt
    std::vector<float> mixes(static_cast<size_t>(mix_hc), 0.0f);
    for (int o = 0; o < mix_hc; ++o) {
        float acc = 0.0f;
        for (int i = 0; i < hc_dim; ++i) {
            acc += x_bf16_flat[static_cast<size_t>(i)] *
                   hc_fn[static_cast<size_t>(o) * hc_dim + i];
        }
        mixes[static_cast<size_t>(o)] = acc * rsqrt_v;
    }

    HcMixRef out;
    out.pre.resize(static_cast<size_t>(hc));
    out.post.resize(static_cast<size_t>(hc));
    out.comb.resize(static_cast<size_t>(hc) * hc);

    for (int j = 0; j < hc; ++j) {
        out.pre[static_cast<size_t>(j)] = sigmoid_f32(mixes[static_cast<size_t>(j)] * hc_scale[0] +
                                                      hc_base[static_cast<size_t>(j)]) + hc_eps;
        out.post[static_cast<size_t>(j)] = 2.0f * sigmoid_f32(mixes[static_cast<size_t>(j + hc)] * hc_scale[1] +
                                                              hc_base[static_cast<size_t>(j + hc)]);
    }
    for (int j = 0; j < hc; ++j) {
        for (int k = 0; k < hc; ++k) {
            const int idx = j * hc + k + 2 * hc;
            out.comb[static_cast<size_t>(j) * hc + k] = mixes[static_cast<size_t>(idx)] * hc_scale[2] +
                                                        hc_base[static_cast<size_t>(idx)];
        }
    }

    // Row softmax + eps
    for (int j = 0; j < hc; ++j) {
        float rmax = out.comb[static_cast<size_t>(j) * hc];
        for (int k = 1; k < hc; ++k) {
            rmax = std::max(rmax, out.comb[static_cast<size_t>(j) * hc + k]);
        }
        float sum = 0.0f;
        for (int k = 0; k < hc; ++k) {
            float e = std::exp(out.comb[static_cast<size_t>(j) * hc + k] - rmax);
            out.comb[static_cast<size_t>(j) * hc + k] = e;
            sum += e;
        }
        for (int k = 0; k < hc; ++k) {
            out.comb[static_cast<size_t>(j) * hc + k] = out.comb[static_cast<size_t>(j) * hc + k] / sum + hc_eps;
        }
    }
    // 1 column normalize
    for (int k = 0; k < hc; ++k) {
        float s = 0.0f;
        for (int j = 0; j < hc; ++j) {
            s += out.comb[static_cast<size_t>(j) * hc + k];
        }
        for (int j = 0; j < hc; ++j) {
            out.comb[static_cast<size_t>(j) * hc + k] /= (s + hc_eps);
        }
    }
    // (sinkhorn_iters - 1) x (row normalize, col normalize)
    for (int it = 0; it < sinkhorn_iters - 1; ++it) {
        for (int j = 0; j < hc; ++j) {
            float s = 0.0f;
            for (int k = 0; k < hc; ++k) {
                s += out.comb[static_cast<size_t>(j) * hc + k];
            }
            for (int k = 0; k < hc; ++k) {
                out.comb[static_cast<size_t>(j) * hc + k] /= (s + hc_eps);
            }
        }
        for (int k = 0; k < hc; ++k) {
            float s = 0.0f;
            for (int j = 0; j < hc; ++j) {
                s += out.comb[static_cast<size_t>(j) * hc + k];
            }
            for (int j = 0; j < hc; ++j) {
                out.comb[static_cast<size_t>(j) * hc + k] /= (s + hc_eps);
            }
        }
    }
    return out;
}

inline std::vector<float> hc_pre_ref(const std::vector<float>& h_streams,  // [hc * dim]
                                     const std::vector<float>& pre_mix,    // [hc]
                                     int hc,
                                     int dim) {
    std::vector<float> out(static_cast<size_t>(dim), 0.0f);
    for (int d = 0; d < dim; ++d) {
        float acc = 0.0f;
        for (int c = 0; c < hc; ++c) {
            acc += pre_mix[static_cast<size_t>(c)] * h_streams[static_cast<size_t>(c) * dim + d];
        }
        out[static_cast<size_t>(d)] = bf16_round(acc);
    }
    return out;
}

inline std::vector<float> hc_post_ref(const std::vector<float>& x,          // [dim]
                                      const std::vector<float>& residual,   // [hc * dim]
                                      const std::vector<float>& post,       // [hc]
                                      const std::vector<float>& comb,       // [hc * hc]
                                      int hc,
                                      int dim) {
    std::vector<float> out(static_cast<size_t>(hc) * dim, 0.0f);
    for (int k = 0; k < hc; ++k) {
        for (int d = 0; d < dim; ++d) {
            float acc = post[static_cast<size_t>(k)] * x[static_cast<size_t>(d)];
            for (int j = 0; j < hc; ++j) {
                acc += comb[static_cast<size_t>(j) * hc + k] * residual[static_cast<size_t>(j) * dim + d];
            }
            out[static_cast<size_t>(k) * dim + d] = bf16_round(acc);
        }
    }
    return out;
}

// Reference Engram gated residual (official model.py:350-365).
inline std::vector<float> engram_ref(const std::vector<float>& h_streams,  // [hc * dim]
                                     const std::vector<float>& key_streams,// [hc * dim]
                                     const std::vector<float>& value,      // [dim]
                                     const std::vector<float>& q_weight,   // [hc * dim]
                                     const std::vector<float>& k_weight,   // [hc * dim]
                                     int hc,
                                     int dim,
                                     float eps,
                                     bool token_mask) {
    std::vector<float> out(static_cast<size_t>(hc) * dim, 0.0f);
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(dim));
    for (int c = 0; c < hc; ++c) {
        float h_sq = 0.0f;
        float k_sq = 0.0f;
        float num = 0.0f;
        for (int d = 0; d < dim; ++d) {
            const size_t idx = static_cast<size_t>(c) * dim + d;
            const float hv = h_streams[idx];
            const float kv = key_streams[idx];
            const float wv = q_weight[idx] * k_weight[idx];
            h_sq += hv * hv;
            k_sq += kv * kv;
            num += hv * wv * kv;
        }
        const float rstd = (1.0f / std::sqrt(h_sq / static_cast<float>(dim) + eps)) *
                           (1.0f / std::sqrt(k_sq / static_cast<float>(dim) + eps));
        const float dot = num * rstd * inv_sqrt_d;
        const float mag = std::sqrt(std::max(std::fabs(dot), 1e-6f));
        const float signed_sq = std::copysign(mag, dot);
        const float gate = token_mask ? sigmoid_f32(signed_sq) : 0.0f;
        for (int d = 0; d < dim; ++d) {
            const size_t idx = static_cast<size_t>(c) * dim + d;
            out[idx] = bf16_round(h_streams[idx] + gate * value[static_cast<size_t>(d)]);
        }
    }
    return out;
}

// Reference asymmetric clamped SwiGLU (official model.py:843-853).
inline float swiglu_scalar_ref(float g, float u, float limit) {
    if (limit > 0.0f) {
        u = std::clamp(u, -limit, limit);
        g = std::min(g, limit);
    }
    return (g * sigmoid_f32(g)) * u;
}

// Reference MoE forward matching official Expert.forward and MoE.forward (model.py:850-853, 897-906).
// Sorts routed experts by ascending expert id, multiplies FP32 routing weight before BF16 cast and w2,
// accumulates routed outputs sequentially in FP32, then adds shared_experts last before casting to BF16.
inline std::vector<float> moe_forward_routed_ref(
    const std::vector<float>& x_bf16,
    const std::vector<uint32_t>& expert_ids,
    const std::vector<float>& expert_weights,
    const std::vector<float>& e_w1,
    const std::vector<float>& e_w3,
    const std::vector<float>& e_w2,
    const std::vector<float>& sh_w1,
    const std::vector<float>& sh_w3,
    const std::vector<float>& sh_w2,
    int dim,
    int inter_dim,
    float swiglu_limit) {
    auto linear_bf16 = [](const std::vector<float>& in, const float* w, int out_d, int in_d) {
        std::vector<float> out(static_cast<size_t>(out_d), 0.0f);
        for (int o = 0; o < out_d; ++o) {
            float acc = 0.0f;
            const float* row = w + static_cast<size_t>(o) * in_d;
            for (int i = 0; i < in_d; ++i) {
                acc += in[static_cast<size_t>(i)] * row[i];
            }
            out[static_cast<size_t>(o)] = bf16_round(acc);
        }
        return out;
    };

    std::vector<std::pair<uint32_t, float>> routed;
    routed.reserve(expert_ids.size());
    for (size_t k = 0; k < expert_ids.size(); ++k) {
        routed.emplace_back(expert_ids[k], expert_weights[k]);
    }
    std::sort(routed.begin(), routed.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    std::vector<float> y(static_cast<size_t>(dim), 0.0f);
    const size_t w13_stride = static_cast<size_t>(inter_dim) * dim;
    const size_t w2_stride = static_cast<size_t>(dim) * inter_dim;
    for (const auto& [eid, rw] : routed) {
        auto g = linear_bf16(x_bf16, e_w1.data() + static_cast<size_t>(eid) * w13_stride, inter_dim, dim);
        auto u = linear_bf16(x_bf16, e_w3.data() + static_cast<size_t>(eid) * w13_stride, inter_dim, dim);
        std::vector<float> wact(static_cast<size_t>(inter_dim), 0.0f);
        for (int j = 0; j < inter_dim; ++j) {
            const float act = swiglu_scalar_ref(g[static_cast<size_t>(j)], u[static_cast<size_t>(j)], swiglu_limit);
            wact[static_cast<size_t>(j)] = bf16_round(rw * act);
        }
        auto down = linear_bf16(wact, e_w2.data() + static_cast<size_t>(eid) * w2_stride, dim, inter_dim);
        for (int d = 0; d < dim; ++d) {
            y[static_cast<size_t>(d)] += down[static_cast<size_t>(d)];
        }
    }

    auto sh_g = linear_bf16(x_bf16, sh_w1.data(), inter_dim, dim);
    auto sh_u = linear_bf16(x_bf16, sh_w3.data(), inter_dim, dim);
    std::vector<float> sh_act(static_cast<size_t>(inter_dim), 0.0f);
    for (int j = 0; j < inter_dim; ++j) {
        sh_act[static_cast<size_t>(j)] = bf16_round(
            swiglu_scalar_ref(sh_g[static_cast<size_t>(j)], sh_u[static_cast<size_t>(j)], swiglu_limit));
    }
    auto sh_out = linear_bf16(sh_act, sh_w2.data(), dim, inter_dim);
    for (int d = 0; d < dim; ++d) {
        y[static_cast<size_t>(d)] = bf16_round(y[static_cast<size_t>(d)] + sh_out[static_cast<size_t>(d)]);
    }
    return y;
}

// Reference 64-position blocked sparse attention matching official model.py:418-426, 779
// and kernel.py:324, 339, 368-385: concatenates logical SWA slots (with -1 placeholders)
// and global topk indices into one unified sequence before 64-slot blocking.
inline std::vector<float> sparse_attn_blocked64_ref(
    const std::vector<float>& q_bf16,
    const std::vector<std::vector<float>>& swa_kv_bf16,
    const std::vector<int32_t>& swa_logical_idxs,
    const std::vector<std::vector<float>>& global_kv_bf16,
    const std::vector<int32_t>& topk_idxs,
    float attn_sink) {
    const int head_dim = static_cast<int>(q_bf16.size());
    const float sm_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    float scores_max = -1e30f;
    float sum_exp = 0.0f;
    std::vector<float> acc_o(static_cast<size_t>(head_dim), 0.0f);

    std::vector<const float*> unified;
    unified.reserve(swa_logical_idxs.size() + topk_idxs.size());
    for (int32_t idx : swa_logical_idxs) {
        unified.push_back((idx >= 0) ? swa_kv_bf16[static_cast<size_t>(idx)].data() : nullptr);
    }
    for (int32_t g : topk_idxs) {
        unified.push_back((g >= 0) ? global_kv_bf16[static_cast<size_t>(g)].data() : nullptr);
    }

    auto run_block = [&](const std::array<const float*, 64>& ptrs) {
        std::array<float, 64> scores{};
        float block_max = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < 64; ++j) {
            if (ptrs[static_cast<size_t>(j)] == nullptr) {
                scores[static_cast<size_t>(j)] = -std::numeric_limits<float>::infinity();
                continue;
            }
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                dot += q_bf16[static_cast<size_t>(d)] * ptrs[static_cast<size_t>(j)][d];
            }
            const float s = dot * sm_scale;
            scores[static_cast<size_t>(j)] = s;
            block_max = std::max(block_max, s);
        }
        const float scores_max_prev = scores_max;
        scores_max = std::max(scores_max_prev, block_max);
        const float scores_scale = std::exp(scores_max_prev - scores_max);

        float blk_sum_p = 0.0f;
        std::array<float, 64> p_bf16{};
        for (int j = 0; j < 64; ++j) {
            const float pf = std::exp(scores[static_cast<size_t>(j)] - scores_max);
            blk_sum_p += pf;
            p_bf16[static_cast<size_t>(j)] = bf16_round(pf);
        }
        sum_exp = sum_exp * scores_scale + blk_sum_p;
        for (int d = 0; d < head_dim; ++d) {
            acc_o[static_cast<size_t>(d)] *= scores_scale;
        }
        for (int j = 0; j < 64; ++j) {
            if (ptrs[static_cast<size_t>(j)] == nullptr) continue;
            const float pb = p_bf16[static_cast<size_t>(j)];
            for (int d = 0; d < head_dim; ++d) {
                acc_o[static_cast<size_t>(d)] += pb * ptrs[static_cast<size_t>(j)][d];
            }
        }
    };

    const int total = static_cast<int>(unified.size());
    for (int blk = 0; blk < total; blk += 64) {
        std::array<const float*, 64> ptrs{};
        ptrs.fill(nullptr);
        for (int j = 0; j < 64 && blk + j < total; ++j) {
            ptrs[static_cast<size_t>(j)] = unified[static_cast<size_t>(blk + j)];
        }
        run_block(ptrs);
    }

    sum_exp += std::exp(attn_sink - scores_max);
    std::vector<float> out(static_cast<size_t>(head_dim), 0.0f);
    for (int d = 0; d < head_dim; ++d) {
        out[static_cast<size_t>(d)] = bf16_round(acc_o[static_cast<size_t>(d)] / sum_exp);
    }
    return out;
}

// Standalone 3-layer mini DSpark contract oracle.
// Covers:
//   - [37, 38, 39]-analog 4-stream mean tap concatenation -> main_proj -> main_norm
//   - noise token id 128799 (configurable) in draft input block [anchor, noise, ...]
//   - DR = 256 context KV ring per stage (zero-copy eager ingest + reject rollback)
//   - non-causal W x W bidirectional draft block attention mask over [dring | kv_blk] + attn_sink
//   - Stage 2 learned pre_mix collapse -> norm -> target lm_head
//   - sequential rank-256 Markov chain + confidence head + early-stop / reject rollback.
struct MiniDsparkConfig {
    int num_stages = 3;
    int block_size = 5;
    int noise_token_id = 128799;
    int vocab_size = 64;       // small synthetic vocab (noise_token_id mapped via mod for table lookup)
    int dim = 32;
    int head_dim = 16;
    int num_heads = 2;
    int hc_mult = 4;
    int window_size = 8;
    int dring_size = 256;      // DR = 256
    int markov_rank = 256;     // rank-256 Markov head
    float norm_eps = 1e-20f;
};

struct MiniDsparkOracle {
    MiniDsparkConfig cfg;
    // Deterministic synthetic weights.
    std::vector<float> embed_w;          // [vocab_size, dim]
    std::vector<float> head_w;           // [vocab_size, dim]
    std::vector<float> main_proj_w;      // [dim, 3 * dim]
    std::vector<float> main_norm_w;      // [dim]
    std::vector<std::vector<float>> stage_wkv;   // [3][head_dim * dim]
    std::vector<std::vector<float>> stage_wq;    // [3][num_heads * head_dim * dim]
    std::vector<std::vector<float>> stage_wo;    // [3][dim * num_heads * head_dim]
    std::vector<std::vector<float>> stage_sink;  // [3][num_heads]
    std::vector<float> stage2_pre_mix;   // [hc_mult] learned Stage 2 pre_mix
    std::vector<float> final_norm_w;     // [dim]
    std::vector<float> markov_embed_w;   // [vocab_size, markov_rank]
    std::vector<float> markov_head_w;    // [vocab_size, markov_rank]
    std::vector<float> conf_proj_w;      // [dim + markov_rank]

    // Per-stage DR = 256 eager context KV rings: [3][dring_size * head_dim].
    std::vector<std::vector<float>> dring;
    int committed_len = 0;

    explicit MiniDsparkOracle(MiniDsparkConfig c = {}) : cfg(c) {
        auto gen = [](size_t n, uint32_t seed, float scale) {
            std::vector<float> v(n);
            uint32_t x = seed;
            for (size_t i = 0; i < n; ++i) {
                x = x * 1664525u + 1013904223u;
                float u = static_cast<float>(static_cast<int32_t>(x)) * (1.0f / 2147483648.0f);
                v[i] = bf16_round(u * scale);
            }
            return v;
        };
        embed_w = gen(static_cast<size_t>(cfg.vocab_size) * cfg.dim, 101u, 0.2f);
        head_w = gen(static_cast<size_t>(cfg.vocab_size) * cfg.dim, 202u, 0.2f);
        main_proj_w = gen(static_cast<size_t>(cfg.dim) * (3 * cfg.dim), 303u, 0.1f);
        main_norm_w.assign(static_cast<size_t>(cfg.dim), 1.0f);
        final_norm_w.assign(static_cast<size_t>(cfg.dim), 1.0f);
        stage2_pre_mix = {0.15f, 0.35f, 0.30f, 0.20f};
        markov_embed_w = gen(static_cast<size_t>(cfg.vocab_size) * cfg.markov_rank, 404u, 0.15f);
        markov_head_w = gen(static_cast<size_t>(cfg.vocab_size) * cfg.markov_rank, 505u, 0.15f);
        conf_proj_w = gen(static_cast<size_t>(cfg.dim + cfg.markov_rank), 606u, 0.1f);

        stage_wkv.resize(static_cast<size_t>(cfg.num_stages));
        stage_wq.resize(static_cast<size_t>(cfg.num_stages));
        stage_wo.resize(static_cast<size_t>(cfg.num_stages));
        stage_sink.resize(static_cast<size_t>(cfg.num_stages));
        dring.resize(static_cast<size_t>(cfg.num_stages));
        for (int s = 0; s < cfg.num_stages; ++s) {
            stage_wkv[static_cast<size_t>(s)] = gen(static_cast<size_t>(cfg.head_dim) * cfg.dim, 700u + s, 0.15f);
            stage_wq[static_cast<size_t>(s)] = gen(static_cast<size_t>(cfg.num_heads) * cfg.head_dim * cfg.dim, 800u + s, 0.15f);
            stage_wo[static_cast<size_t>(s)] = gen(static_cast<size_t>(cfg.dim) * cfg.num_heads * cfg.head_dim, 900u + s, 0.15f);
            stage_sink[static_cast<size_t>(s)].assign(static_cast<size_t>(cfg.num_heads), -0.5f + 0.1f * s);
            dring[static_cast<size_t>(s)].assign(static_cast<size_t>(cfg.dring_size) * cfg.head_dim, 0.0f);
        }
    }

    static std::vector<float> matvec(const std::vector<float>& x, const std::vector<float>& w, int out_d, int in_d) {
        std::vector<float> y(static_cast<size_t>(out_d), 0.0f);
        for (int o = 0; o < out_d; ++o) {
            float acc = 0.0f;
            for (int i = 0; i < in_d; ++i) {
                acc += x[static_cast<size_t>(i)] * w[static_cast<size_t>(o) * in_d + i];
            }
            y[static_cast<size_t>(o)] = bf16_round(acc);
        }
        return y;
    }

    // Compute 4-stream mean tap from 3 target layers ([37, 38, 39] analog), concatenate,
    // project main_x = main_norm(main_proj(taps)), and eagerly write into DR=256 ring at pos % 256.
    void ingest_target_tap(int abs_pos, const std::array<std::vector<float>, 3>& h4_taps) {
        std::vector<float> concat(static_cast<size_t>(3 * cfg.dim), 0.0f);
        for (int l = 0; l < 3; ++l) {
            for (int d = 0; d < cfg.dim; ++d) {
                float sum = 0.0f;
                for (int c = 0; c < cfg.hc_mult; ++c) {
                    sum += h4_taps[static_cast<size_t>(l)][static_cast<size_t>(c) * cfg.dim + d];
                }
                concat[static_cast<size_t>(l * cfg.dim + d)] = bf16_round(0.25f * sum);
            }
        }
        auto proj = matvec(concat, main_proj_w, cfg.dim, 3 * cfg.dim);
        auto main_x = rms_norm_ref(proj, main_norm_w, cfg.norm_eps);
        const int slot = abs_pos % cfg.dring_size;
        for (int s = 0; s < cfg.num_stages; ++s) {
            auto kv = matvec(main_x, stage_wkv[static_cast<size_t>(s)], cfg.head_dim, cfg.dim);
            std::memcpy(dring[static_cast<size_t>(s)].data() + static_cast<size_t>(slot) * cfg.head_dim,
                        kv.data(), static_cast<size_t>(cfg.head_dim) * sizeof(float));
        }
        if (abs_pos + 1 > committed_len) {
            committed_len = abs_pos + 1;
        }
    }

    // Zero-copy reject rollback: because DR=256 > window_size + block_size, lowering
    // committed_len alone leaves all [new_len - window_size .. new_len - 1] slots intact.
    void rollback_to(int new_committed_len) {
        if (new_committed_len < 0 || new_committed_len > committed_len) {
            throw std::logic_error("dspark rollback out of range");
        }
        committed_len = new_committed_len;
    }

    struct DraftResult {
        std::vector<int32_t> draft_tokens;  // length <= block_size (after early stop)
        std::vector<float> confidence;      // length block_size
        std::vector<std::vector<float>> logits;  // [block_size][vocab_size]
    };

    // Propose W = block_size draft tokens from anchor_tok using non-causal W x W block mask,
    // Stage 2 pre_mix collapse, and sequential rank-256 Markov chain.
    DraftResult propose(int32_t anchor_tok,
                        bool bidirectional_block_mask = true,
                        float early_stop_conf_threshold = -1e9f) const {
        const int W = cfg.block_size;
        std::vector<int32_t> in_ids(static_cast<size_t>(W), cfg.noise_token_id);
        in_ids[0] = anchor_tok;

        // Embed [anchor_tok, 128799, 128799, ...] and expand to 4 HC streams.
        std::vector<std::vector<float>> h(static_cast<size_t>(W),
                                          std::vector<float>(static_cast<size_t>(cfg.hc_mult) * cfg.dim, 0.0f));
        for (int i = 0; i < W; ++i) {
            const int row = (in_ids[static_cast<size_t>(i)] % cfg.vocab_size + cfg.vocab_size) % cfg.vocab_size;
            for (int c = 0; c < cfg.hc_mult; ++c) {
                std::memcpy(h[static_cast<size_t>(i)].data() + static_cast<size_t>(c) * cfg.dim,
                            embed_w.data() + static_cast<size_t>(row) * cfg.dim,
                            static_cast<size_t>(cfg.dim) * sizeof(float));
            }
        }

        const int ctx_len = std::min(cfg.window_size, committed_len);
        const int ctx_start = committed_len - ctx_len;
        const float sm_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));

        for (int s = 0; s < cfg.num_stages; ++s) {
            // Collapse stream 0 as stage input, compute block-local KV (never written to dring).
            std::vector<std::vector<float>> x_in(static_cast<size_t>(W));
            std::vector<std::vector<float>> kv_blk(static_cast<size_t>(W));
            for (int i = 0; i < W; ++i) {
                x_in[static_cast<size_t>(i)].assign(
                    h[static_cast<size_t>(i)].begin(),
                    h[static_cast<size_t>(i)].begin() + cfg.dim);
                kv_blk[static_cast<size_t>(i)] = matvec(x_in[static_cast<size_t>(i)],
                                                        stage_wkv[static_cast<size_t>(s)],
                                                        cfg.head_dim, cfg.dim);
            }
            // Attend over committed dring[ctx_start..committed_len-1] + block kv_blk[0..W-1].
            for (int i = 0; i < W; ++i) {
                auto q = matvec(x_in[static_cast<size_t>(i)], stage_wq[static_cast<size_t>(s)],
                                cfg.num_heads * cfg.head_dim, cfg.dim);
                std::vector<float> o_concat(static_cast<size_t>(cfg.num_heads) * cfg.head_dim, 0.0f);
                const int blk_end = bidirectional_block_mask ? W : (i + 1);

                for (int hd = 0; hd < cfg.num_heads; ++hd) {
                    const float* qh = q.data() + static_cast<size_t>(hd) * cfg.head_dim;
                    float m = stage_sink[static_cast<size_t>(s)][static_cast<size_t>(hd)];
                    std::vector<float> sc;
                    std::vector<const float*> ks;
                    for (int p = ctx_start; p < committed_len; ++p) {
                        const float* k = dring[static_cast<size_t>(s)].data() +
                                         static_cast<size_t>(p % cfg.dring_size) * cfg.head_dim;
                        float dot = 0.0f;
                        for (int d = 0; d < cfg.head_dim; ++d) dot += qh[d] * k[d];
                        const float l = dot * sm_scale;
                        m = std::max(m, l);
                        sc.push_back(l);
                        ks.push_back(k);
                    }
                    for (int j = 0; j < blk_end; ++j) {
                        const float* k = kv_blk[static_cast<size_t>(j)].data();
                        float dot = 0.0f;
                        for (int d = 0; d < cfg.head_dim; ++d) dot += qh[d] * k[d];
                        const float l = dot * sm_scale;
                        m = std::max(m, l);
                        sc.push_back(l);
                        ks.push_back(k);
                    }
                    float denom = std::exp(stage_sink[static_cast<size_t>(s)][static_cast<size_t>(hd)] - m);
                    std::vector<float> acc(static_cast<size_t>(cfg.head_dim), 0.0f);
                    for (size_t idx = 0; idx < sc.size(); ++idx) {
                        const float pval = std::exp(sc[idx] - m);
                        denom += pval;
                        for (int d = 0; d < cfg.head_dim; ++d) {
                            acc[static_cast<size_t>(d)] += pval * ks[idx][d];
                        }
                    }
                    for (int d = 0; d < cfg.head_dim; ++d) {
                        o_concat[static_cast<size_t>(hd) * cfg.head_dim + d] = bf16_round(acc[static_cast<size_t>(d)] / denom);
                    }
                }
                auto proj = matvec(o_concat, stage_wo[static_cast<size_t>(s)], cfg.dim,
                                   cfg.num_heads * cfg.head_dim);
                for (int c = 0; c < cfg.hc_mult; ++c) {
                    for (int d = 0; d < cfg.dim; ++d) {
                        const size_t idx = static_cast<size_t>(c) * cfg.dim + d;
                        h[static_cast<size_t>(i)][idx] = bf16_round(h[static_cast<size_t>(i)][idx] +
                                                                    (0.25f * (c + 1)) * proj[static_cast<size_t>(d)]);
                    }
                }
            }
        }

        // Stage 2 collapse via learned stage2_pre_mix (NOT [1, 0, 0, 0]) -> final_norm -> base logits.
        DraftResult res;
        res.logits.resize(static_cast<size_t>(W), std::vector<float>(static_cast<size_t>(cfg.vocab_size), 0.0f));
        res.confidence.resize(static_cast<size_t>(W), 0.0f);

        int32_t prev = anchor_tok;
        for (int i = 0; i < W; ++i) {
            auto collapsed = hc_pre_ref(h[static_cast<size_t>(i)], stage2_pre_mix, cfg.hc_mult, cfg.dim);
            auto normed = rms_norm_ref(collapsed, final_norm_w, cfg.norm_eps);

            // Base logits = normed @ head_w^T in FP32.
            auto& lg = res.logits[static_cast<size_t>(i)];
            for (int v = 0; v < cfg.vocab_size; ++v) {
                float acc = 0.0f;
                for (int d = 0; d < cfg.dim; ++d) {
                    acc += normed[static_cast<size_t>(d)] * head_w[static_cast<size_t>(v) * cfg.dim + d];
                }
                lg[static_cast<size_t>(v)] = acc;
            }

            // Sequential rank-256 Markov head conditioned on prev token.
            const int prev_row = (prev % cfg.vocab_size + cfg.vocab_size) % cfg.vocab_size;
            const float* m_emb = markov_embed_w.data() + static_cast<size_t>(prev_row) * cfg.markov_rank;
            for (int v = 0; v < cfg.vocab_size; ++v) {
                float bias = 0.0f;
                const float* mh = markov_head_w.data() + static_cast<size_t>(v) * cfg.markov_rank;
                for (int r = 0; r < cfg.markov_rank; ++r) {
                    bias += m_emb[r] * mh[r];
                }
                lg[static_cast<size_t>(v)] += bias;
            }

            // Confidence head over [collapsed (dim) | markov_embed (markov_rank)].
            float conf = 0.0f;
            for (int d = 0; d < cfg.dim; ++d) {
                conf += collapsed[static_cast<size_t>(d)] * conf_proj_w[static_cast<size_t>(d)];
            }
            for (int r = 0; r < cfg.markov_rank; ++r) {
                conf += m_emb[r] * conf_proj_w[static_cast<size_t>(cfg.dim + r)];
            }
            res.confidence[static_cast<size_t>(i)] = conf;

            // Greedy argmax with tie-break to lowest token id.
            int32_t best_tok = 0;
            float best_val = lg[0];
            for (int v = 1; v < cfg.vocab_size; ++v) {
                if (lg[static_cast<size_t>(v)] > best_val) {
                    best_val = lg[static_cast<size_t>(v)];
                    best_tok = v;
                }
            }
            if (conf < early_stop_conf_threshold) {
                break;
            }
            res.draft_tokens.push_back(best_tok);
            prev = best_tok;
        }
        return res;
    }
};

}  // namespace vf::dsv41::ref
