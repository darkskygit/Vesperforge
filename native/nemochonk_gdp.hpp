#pragma once

// Gated Delta Product (GDP) 3-Householder recurrent attention operator.
// Fuses separate depthwise causal K=4 conv1d, SiLU, L2 norm, scalar u=0 decay,
// 3-step Householder state transition on FP32 S_h [64, 128], and reverse-order
// Mamba-2 gated RMSNorm with per-channel o_norm [H * 64].

#include "metal_kernel.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vf::nemochonk::gdp {

namespace mx = mlx::core;
using Array = mx::array;

enum class HouseholderAxisOrder : uint8_t {
    HeadMajor = 0,
    StepMajor = 1,
};

struct GdpConfig {
    int num_heads = 24;
    int head_dim_k = 128;
    int head_dim_v = 64;
    int num_householder = 3;
    int conv_kernel = 4;
    float q_scale = 0.08838834764831845f;
    float l2_eps = 1e-6f;
    float norm_eps = 1e-5f;
    float beta_scale = 1.0f;
    std::optional<float> decay_lower_bound = std::nullopt;
    HouseholderAxisOrder axis_order = HouseholderAxisOrder::HeadMajor;
};

struct GdpPreworkOutput {
    Array q_hat;      // [B, T, H, 128] FP32
    Array k_hat;      // [B, T, H, 3, 128] FP32
    Array v_act;      // [B, T, H, 3, 64] FP32
    Array alpha;      // [B, T, H] FP32
    Array beta;       // [B, T, H, 3] FP32
    Array conv_q_out; // [B, H * 128, 3] BF16
    Array conv_k_out; // [B, 3 * H * 128, 3] BF16
    Array conv_v_out; // [B, 3 * H * 64, 3] BF16
};

struct GdpOutput {
    Array out;        // [B, T, H * 64] BF16
    Array state_out;  // [B, H, 64, 128] FP32
    Array conv_q_out; // [B, H * 128, 3] BF16
    Array conv_k_out; // [B, 3 * H * 128, 3] BF16
    Array conv_v_out; // [B, 3 * H * 64, 3] BF16
};

inline constexpr const char* kGdpMetalHeader = R"metal(
inline float nc_gdp_sigmoid(float z) {
    #pragma clang fp reassociate(off) contract(off)
    const float tail = 1.0f / (1.0f + metal::precise::exp(metal::abs(z)));
    return (z < 0.0f) ? tail : (1.0f - tail);
}

inline float nc_gdp_silu(float z) {
    #pragma clang fp reassociate(off) contract(off)
    return z * nc_gdp_sigmoid(z);
}

inline float nc_gdp_softplus(float z) {
    #pragma clang fp reassociate(off) contract(off)
    return (z > 20.0f) ? z : metal::precise::log(1.0f + metal::precise::exp(z));
}

// Broadcast uses scratch[4] so back-to-back calls never collide with scratch[0..3].
inline float nc_gdp_sum_128(float v, uint lane, uint sg, threadgroup float* scratch) {
    #pragma clang fp reassociate(off) contract(off)
    const float sg_sum = simd_sum(v);
    if (lane == 0u) {
        scratch[sg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = (lane < 4u) ? scratch[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0u) {
            scratch[4] = t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return scratch[4];
}
)metal";

inline GdpPreworkOutput vf_nemochonk_gdp_prework_metal(
    const Array& q_raw,
    const Array& k_raw,
    const Array& v_raw,
    const Array& w_decay,
    const Array& w_beta,
    const Array& conv_q_in,
    const Array& conv_k_in,
    const Array& conv_v_in,
    const Array& q_conv_w,
    const Array& k_conv_w,
    const Array& v_conv_w,
    const Array& a_log,
    const Array& dt_bias,
    const GdpConfig& cfg) {
    if (cfg.num_heads <= 0 || cfg.head_dim_k != 128 || cfg.head_dim_v != 64 ||
        cfg.num_householder != 3 || cfg.conv_kernel != 4) {
        throw std::invalid_argument("vf_nemochonk_gdp_prework_metal requires H>0, dk=128, dv=64, U=3, K=4");
    }
    if (q_raw.ndim() != 3 || k_raw.ndim() != 3 || v_raw.ndim() != 3 ||
        w_decay.ndim() != 3 || w_beta.ndim() != 3) {
        throw std::invalid_argument("vf_nemochonk_gdp_prework_metal expects 3D [B, T, C] inputs");
    }
    const int B = q_raw.shape(0);
    const int T = q_raw.shape(1);
    const int H = cfg.num_heads;
    const int q_dim = H * 128;
    const int k_dim = 3 * H * 128;
    const int v_dim = 3 * H * 64;
    if (B <= 0 || T <= 0 ||
        q_raw.shape(2) != q_dim || k_raw.shape() != mx::Shape{B, T, k_dim} ||
        v_raw.shape() != mx::Shape{B, T, v_dim} ||
        w_decay.shape() != mx::Shape{B, T, H} || w_beta.shape() != mx::Shape{B, T, 3 * H} ||
        conv_q_in.shape() != mx::Shape{B, q_dim, 3} ||
        conv_k_in.shape() != mx::Shape{B, k_dim, 3} ||
        conv_v_in.shape() != mx::Shape{B, v_dim, 3} ||
        q_conv_w.shape() != mx::Shape{q_dim, 4} ||
        k_conv_w.shape() != mx::Shape{k_dim, 4} ||
        v_conv_w.shape() != mx::Shape{v_dim, 4} ||
        a_log.size() != static_cast<size_t>(H) || dt_bias.size() != static_cast<size_t>(H)) {
        throw std::invalid_argument("vf_nemochonk_gdp_prework_metal input shape mismatch");
    }

    static const auto kernel = vf::metal_kernel(
        "vf_nemochonk_gdp_prework_metal",
        {"q_raw", "k_raw", "v_raw", "w_decay", "w_beta",
         "conv_q_in", "conv_k_in", "conv_v_in",
         "q_conv_w", "k_conv_w", "v_conv_w",
         "a_log", "dt_bias", "dims", "params"},
        {"q_hat", "k_hat", "v_act", "alpha", "beta",
         "conv_q_out", "conv_k_out", "conv_v_out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint h = threadgroup_position_in_grid.x;
        const uint bt = threadgroup_position_in_grid.y;
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;

        const uint B = uint(dims[0]);
        const uint T = uint(dims[1]);
        const uint H = uint(dims[2]);
        const uint step_major = uint(dims[3]);
        if (h >= H || bt >= B * T) return;
        const uint b = bt / T;
        const uint t = bt % T;

        const float q_scale = params[0];
        const float l2_eps = params[1];
        const float beta_scale = params[2];
        const float has_lb = params[3];
        const float lower_bound = params[4];

        const uint q_dim = H * 128u;
        const uint k_dim = 3u * H * 128u;
        const uint v_dim = 3u * H * 64u;
        const uint beta_dim = 3u * H;

        threadgroup float scratch[5];

        // 1. Q depthwise causal conv1d (K=4) + SiLU + L2 norm scaled by 1/sqrt(128).
        {
            const uint c = h * 128u + tid;
            float z = 0.0f;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int pos = int(t) - 3 + m;
                const float xval = (pos < 0)
                    ? float(conv_q_in[(size_t(b) * q_dim + c) * 3u + uint(pos + 3)])
                    : float(q_raw[(size_t(b) * T + uint(pos)) * q_dim + c]);
                const float wval = float(q_conv_w[size_t(c) * 4u + uint(m)]);
                z = z + wval * xval;
            }
            const float qs = nc_gdp_silu(z);
            const float sum_sq = nc_gdp_sum_128(qs * qs, lane, sg, scratch);
            const float inv = metal::precise::rsqrt(sum_sq + l2_eps);
            q_hat[((size_t(b) * T + t) * H + h) * 128u + tid] = (qs * inv) * q_scale;

            if (t + 1u == T) {
                #pragma unroll
                for (int s = 0; s < 3; ++s) {
                    const int pos = int(T) - 3 + s;
                    const bfloat16_t raw_v = (pos < 0)
                        ? conv_q_in[(size_t(b) * q_dim + c) * 3u + uint(pos + 3)]
                        : q_raw[(size_t(b) * T + uint(pos)) * q_dim + c];
                    conv_q_out[(size_t(b) * q_dim + c) * 3u + uint(s)] = raw_v;
                }
            }
        }

        // 2. K depthwise causal conv1d (K=4) + SiLU + unit L2 norm for u = 0, 1, 2.
        #pragma unroll
        for (uint u = 0u; u < 3u; ++u) {
            const uint hu = (step_major != 0u) ? (u * H + h) : (h * 3u + u);
            const uint c = hu * 128u + tid;
            float z = 0.0f;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int pos = int(t) - 3 + m;
                const float xval = (pos < 0)
                    ? float(conv_k_in[(size_t(b) * k_dim + c) * 3u + uint(pos + 3)])
                    : float(k_raw[(size_t(b) * T + uint(pos)) * k_dim + c]);
                const float wval = float(k_conv_w[size_t(c) * 4u + uint(m)]);
                z = z + wval * xval;
            }
            const float ks = nc_gdp_silu(z);
            const float sum_sq = nc_gdp_sum_128(ks * ks, lane, sg, scratch);
            const float inv = metal::precise::rsqrt(sum_sq + l2_eps);
            k_hat[(((size_t(b) * T + t) * H + h) * 3u + u) * 128u + tid] = ks * inv;

            if (t + 1u == T) {
                #pragma unroll
                for (int s = 0; s < 3; ++s) {
                    const int pos = int(T) - 3 + s;
                    const bfloat16_t raw_v = (pos < 0)
                        ? conv_k_in[(size_t(b) * k_dim + c) * 3u + uint(pos + 3)]
                        : k_raw[(size_t(b) * T + uint(pos)) * k_dim + c];
                    conv_k_out[(size_t(b) * k_dim + c) * 3u + uint(s)] = raw_v;
                }
            }
        }

        // 3. V depthwise causal conv1d (K=4) + SiLU for u = 0, 1, 2 (dv = 64).
        if (tid < 64u) {
            #pragma unroll
            for (uint u = 0u; u < 3u; ++u) {
                const uint hu = (step_major != 0u) ? (u * H + h) : (h * 3u + u);
                const uint c = hu * 64u + tid;
                float z = 0.0f;
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const int pos = int(t) - 3 + m;
                    const float xval = (pos < 0)
                        ? float(conv_v_in[(size_t(b) * v_dim + c) * 3u + uint(pos + 3)])
                        : float(v_raw[(size_t(b) * T + uint(pos)) * v_dim + c]);
                    const float wval = float(v_conv_w[size_t(c) * 4u + uint(m)]);
                    z = z + wval * xval;
                }
                v_act[(((size_t(b) * T + t) * H + h) * 3u + u) * 64u + tid] = nc_gdp_silu(z);

                if (t + 1u == T) {
                    #pragma unroll
                    for (int s = 0; s < 3; ++s) {
                        const int pos = int(T) - 3 + s;
                        const bfloat16_t raw_v = (pos < 0)
                            ? conv_v_in[(size_t(b) * v_dim + c) * 3u + uint(pos + 3)]
                            : v_raw[(size_t(b) * T + uint(pos)) * v_dim + c];
                        conv_v_out[(size_t(b) * v_dim + c) * 3u + uint(s)] = raw_v;
                    }
                }
            }
        }

        // 4. Scalar decay alpha (u = 0 only) and Householder step sizes beta (u = 0, 1, 2).
        if (tid == 0u) {
            const float d_raw = float(w_decay[(size_t(b) * T + t) * H + h]);
            const float a_val = metal::precise::exp(float(a_log[h]));
            const float sp = nc_gdp_softplus(d_raw + float(dt_bias[h]));
            float g_h = -a_val * sp;
            if (has_lb > 0.5f) {
                g_h = max(g_h, lower_bound);
            }
            alpha[(size_t(b) * T + t) * H + h] = metal::precise::exp(g_h);

            #pragma unroll
            for (uint u = 0u; u < 3u; ++u) {
                const uint hu = (step_major != 0u) ? (u * H + h) : (h * 3u + u);
                const float b_raw = float(w_beta[(size_t(b) * T + t) * beta_dim + hu]);
                beta[((size_t(b) * T + t) * H + h) * 3u + u] = beta_scale * nc_gdp_sigmoid(b_raw);
            }
        }
        )metal",
        kGdpMetalHeader);

    auto as_bf16 = [](const Array& a) {
        return mx::contiguous(a.dtype() == mx::bfloat16 ? a : mx::astype(a, mx::bfloat16));
    };
    auto as_f32 = [](const Array& a) {
        return mx::contiguous(a.dtype() == mx::float32 ? a : mx::astype(a, mx::float32));
    };

    const std::array<int32_t, 4> dims_host = {
        B, T, H, cfg.axis_order == HouseholderAxisOrder::StepMajor ? 1 : 0};
    const std::array<float, 5> params_host = {
        cfg.q_scale,
        cfg.l2_eps,
        cfg.beta_scale,
        cfg.decay_lower_bound.has_value() ? 1.0f : 0.0f,
        cfg.decay_lower_bound.value_or(0.0f),
    };
    Array dims(dims_host.data(), {4}, mx::int32);
    Array params(params_host.data(), {5}, mx::float32);

    auto outs = kernel(
        {as_bf16(q_raw), as_bf16(k_raw), as_bf16(v_raw), as_bf16(w_decay), as_bf16(w_beta),
         as_bf16(conv_q_in), as_bf16(conv_k_in), as_bf16(conv_v_in),
         as_bf16(q_conv_w), as_bf16(k_conv_w), as_bf16(v_conv_w),
         as_f32(a_log), as_f32(dt_bias), dims, params},
        {{B, T, H, 128}, {B, T, H, 3, 128}, {B, T, H, 3, 64},
         {B, T, H}, {B, T, H, 3},
         {B, q_dim, 3}, {B, k_dim, 3}, {B, v_dim, 3}},
        {mx::float32, mx::float32, mx::float32,
         mx::float32, mx::float32,
         mx::bfloat16, mx::bfloat16, mx::bfloat16},
        {H * 128, B * T, 1}, {128, 1, 1},
        {}, std::nullopt, false, {});

    return {outs[0], outs[1], outs[2], outs[3], outs[4], outs[5], outs[6], outs[7]};
}

// Fused 3-Householder state transition plus reverse-order Mamba-2 gated RMSNorm.
// TG = 256 (8 simdgroups x 32 lanes). Each thread holds float4 s[8] = 32 FP32 regs.
// Zero threadgroup barriers inside the 3-Householder update loop.
inline std::pair<Array, Array> vf_nemochonk_gdp_recurrence_gated_metal(
    const Array& q_hat,
    const Array& k_hat,
    const Array& v_act,
    const Array& alpha,
    const Array& beta,
    const Array& gate,
    const Array& o_norm,
    const Array& state_in,
    const GdpConfig& cfg) {
    if (cfg.num_heads <= 0 || cfg.head_dim_k != 128 || cfg.head_dim_v != 64 ||
        cfg.num_householder != 3) {
        throw std::invalid_argument("vf_nemochonk_gdp_recurrence_gated_metal requires H>0, dk=128, dv=64, U=3");
    }
    if (q_hat.ndim() != 4 || q_hat.shape(0) <= 0 || q_hat.shape(1) <= 0) {
        throw std::invalid_argument("vf_nemochonk_gdp_recurrence_gated_metal invalid q_hat shape");
    }
    const int B = q_hat.shape(0);
    const int T = q_hat.shape(1);
    const int H = cfg.num_heads;
    if (q_hat.shape() != mx::Shape{B, T, H, 128} ||
        k_hat.shape() != mx::Shape{B, T, H, 3, 128} ||
        v_act.shape() != mx::Shape{B, T, H, 3, 64} ||
        alpha.shape() != mx::Shape{B, T, H} ||
        beta.shape() != mx::Shape{B, T, H, 3} ||
        gate.shape() != mx::Shape{B, T, H * 64} ||
        o_norm.size() != static_cast<size_t>(H * 64) ||
        state_in.shape() != mx::Shape{B, H, 64, 128}) {
        throw std::invalid_argument("vf_nemochonk_gdp_recurrence_gated_metal input shape mismatch");
    }

    static const auto kernel = vf::metal_kernel(
        "vf_nemochonk_gdp_recurrence_gated_metal",
        {"q_hat", "k_hat", "v_act", "alpha", "beta", "gate", "o_norm", "state_in", "dims", "eps_buf"},
        {"out", "state_out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint h = threadgroup_position_in_grid.x;
        const uint b = threadgroup_position_in_grid.y;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;

        const uint B = uint(dims[0]);
        const uint T = uint(dims[1]);
        const uint H = uint(dims[2]);
        if (h >= H || b >= B) return;

        const float norm_eps = eps_buf[0];
        const uint r_base = sg * 8u;
        const uint c_base = lane * 4u;

        // Load FP32 state S_h [64, 128] once into 32 scalar registers per thread.
        const size_t state_head = (size_t(b) * H + h) * (64u * 128u);
        float4 s[8];
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const size_t off = state_head + size_t(r_base + i) * 128u + c_base;
            s[i] = *(const device float4*)(state_in + off);
        }

        threadgroup float tg_yg[64];

        for (uint t = 0u; t < T; ++t) {
            const size_t bth = (size_t(b) * T + t) * H + h;
            const float a_t = alpha[bth];
            const size_t k_step = bth * 3u * 128u;
            const size_t v_step = bth * 3u * 64u;
            const size_t b_step = bth * 3u;
            const size_t gate_head = (size_t(b) * T + t) * (size_t(H) * 64u) + size_t(h) * 64u;

            // u = 0: decay S_h once then apply first Householder update.
            {
                const float4 k0 = *(const device float4*)(k_hat + k_step + c_base);
                const float b0 = beta[b_step + 0u];
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    s[i] = s[i] * a_t;
                    const float4 p = s[i] * k0;
                    const float dot = ((p.x + p.y) + p.z) + p.w;
                    const float sk = simd_sum(dot);
                    const float r0 = v_act[v_step + r_base + i] - sk;
                    s[i] = s[i] + (b0 * r0) * k0;
                }
            }

            // u = 1: second Householder update with no decay.
            {
                const float4 k1 = *(const device float4*)(k_hat + k_step + 128u + c_base);
                const float b1 = beta[b_step + 1u];
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    const float4 p = s[i] * k1;
                    const float dot = ((p.x + p.y) + p.z) + p.w;
                    const float sk = simd_sum(dot);
                    const float r1 = v_act[v_step + 64u + r_base + i] - sk;
                    s[i] = s[i] + (b1 * r1) * k1;
                }
            }

            // u = 2: third Householder update and query readout.
            {
                const float4 k2 = *(const device float4*)(k_hat + k_step + 256u + c_base);
                const float b2 = beta[b_step + 2u];
                const float4 qv = *(const device float4*)(q_hat + bth * 128u + c_base);
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    const float4 p = s[i] * k2;
                    const float dot = ((p.x + p.y) + p.z) + p.w;
                    const float sk = simd_sum(dot);
                    const float r2 = v_act[v_step + 128u + r_base + i] - sk;
                    s[i] = s[i] + (b2 * r2) * k2;

                    const float4 qp = s[i] * qv;
                    const float qdot = ((qp.x + qp.y) + qp.z) + qp.w;
                    const float y_i = simd_sum(qdot);
                    if (lane == 0u) {
                        const float g_val = float(gate[gate_head + r_base + i]);
                        tg_yg[r_base + i] = y_i * nc_gdp_silu(g_val);
                    }
                }
            }

            // Fused reverse-order Mamba-2 RMSNorm_64 over y * SiLU(gate) with per-channel o_norm.
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                const float v0 = tg_yg[lane];
                const float v1 = tg_yg[lane + 32u];
                const float sum_sq = simd_sum(v0 * v0 + v1 * v1);
                const float rrms = metal::precise::rsqrt(sum_sq * (1.0f / 64.0f) + norm_eps);
                const size_t w_head = size_t(h) * 64u;
                out[gate_head + lane] = bfloat16_t((v0 * rrms) * float(o_norm[w_head + lane]));
                out[gate_head + lane + 32u] = bfloat16_t((v1 * rrms) * float(o_norm[w_head + lane + 32u]));
            }
            if (t + 1u < T) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // Write updated FP32 state S_h [64, 128] once at chunk exit.
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const size_t off = state_head + size_t(r_base + i) * 128u + c_base;
            *(device float4*)(state_out + off) = s[i];
        }
        )metal",
        kGdpMetalHeader);

    auto as_f32 = [](const Array& a) {
        return mx::contiguous(a.dtype() == mx::float32 ? a : mx::astype(a, mx::float32));
    };
    auto as_bf16 = [](const Array& a) {
        return mx::contiguous(a.dtype() == mx::bfloat16 ? a : mx::astype(a, mx::bfloat16));
    };

    const std::array<int32_t, 3> dims_host = {B, T, H};
    Array dims(dims_host.data(), {3}, mx::int32);
    Array eps_buf(&cfg.norm_eps, {1}, mx::float32);

    auto outs = kernel(
        {as_f32(q_hat), as_f32(k_hat), as_f32(v_act), as_f32(alpha), as_f32(beta),
         as_bf16(gate), as_bf16(o_norm), as_f32(state_in), dims, eps_buf},
        {{B, T, H * 64}, {B, H, 64, 128}},
        {mx::bfloat16, mx::float32},
        {H * 256, B, 1}, {256, 1, 1},
        {}, std::nullopt, false, {});
    return {outs[0], outs[1]};
}

// Set VESPERFORGE_NEMOCHONK_GDP_PREFILL_SPLIT=0 to use the single-TG recurrence path.
inline bool gdp_prefill_split_enabled() {
    const char* v = std::getenv("VESPERFORGE_NEMOCHONK_GDP_PREFILL_SPLIT");
    return !(v && v[0] == '0' && v[1] == '\0');
}

// Split-TG 0-ULP 3-Householder recurrence for prefill chunks (T >= 16).
// Splits the 64 value rows across G = 4 threadgroups per head (128 threads,
// 4 rows per simdgroup) with zero threadgroup barriers and zero threadgroup
// SRAM while preserving the exact FP32 reduction order.
inline std::pair<Array, Array> vf_nemochonk_gdp_recurrence_split_metal(
    const Array& q_hat,
    const Array& k_hat,
    const Array& v_act,
    const Array& alpha,
    const Array& beta,
    const Array& state_in,
    const GdpConfig& cfg) {
    if (cfg.num_heads <= 0 || cfg.head_dim_k != 128 || cfg.head_dim_v != 64 ||
        cfg.num_householder != 3) {
        throw std::invalid_argument("vf_nemochonk_gdp_recurrence_split_metal requires H>0, dk=128, dv=64, U=3");
    }
    if (q_hat.ndim() != 4 || q_hat.shape(0) <= 0 || q_hat.shape(1) <= 0) {
        throw std::invalid_argument("vf_nemochonk_gdp_recurrence_split_metal invalid q_hat shape");
    }
    const int B = q_hat.shape(0);
    const int T = q_hat.shape(1);
    const int H = cfg.num_heads;
    if (q_hat.shape() != mx::Shape{B, T, H, 128} ||
        k_hat.shape() != mx::Shape{B, T, H, 3, 128} ||
        v_act.shape() != mx::Shape{B, T, H, 3, 64} ||
        alpha.shape() != mx::Shape{B, T, H} ||
        beta.shape() != mx::Shape{B, T, H, 3} ||
        state_in.shape() != mx::Shape{B, H, 64, 128}) {
        throw std::invalid_argument("vf_nemochonk_gdp_recurrence_split_metal input shape mismatch");
    }

    static const auto kernel = vf::metal_kernel(
        "vf_nemochonk_gdp_recurrence_split_metal",
        {"q_hat", "k_hat", "v_act", "alpha", "beta", "state_in", "dims"},
        {"y_raw", "state_out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        constexpr uint G = 4u;
        constexpr uint ROWS_PER_TG = 16u;
        constexpr uint ROWS_PER_SG = 4u;

        const uint tg_x = threadgroup_position_in_grid.x;
        const uint b = threadgroup_position_in_grid.y;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;

        const uint B = uint(dims[0]);
        const uint T = uint(dims[1]);
        const uint H = uint(dims[2]);
        const uint h = tg_x / G;
        const uint g = tg_x % G;
        if (h >= H || b >= B) return;

        const uint r_base = g * ROWS_PER_TG + sg * ROWS_PER_SG;
        const uint c_base = lane * 4u;

        const size_t state_head = (size_t(b) * H + h) * (64u * 128u);
        float4 s0 = *(const device float4*)(state_in + state_head + size_t(r_base + 0u) * 128u + c_base);
        float4 s1 = *(const device float4*)(state_in + state_head + size_t(r_base + 1u) * 128u + c_base);
        float4 s2 = *(const device float4*)(state_in + state_head + size_t(r_base + 2u) * 128u + c_base);
        float4 s3 = *(const device float4*)(state_in + state_head + size_t(r_base + 3u) * 128u + c_base);

        const size_t stride_q4 = size_t(H) * 32u;
        const size_t stride_k4 = size_t(H) * 96u;
        const size_t stride_v = size_t(H) * 192u;
        const size_t stride_a = size_t(H);
        const size_t stride_b = size_t(H) * 3u;
        const size_t stride_y = size_t(H) * 64u;

        const size_t head_base = size_t(b) * T * H + h;
        const device float4* q_ptr = (const device float4*)(q_hat + head_base * 128u + c_base);
        const device float4* k_ptr = (const device float4*)(k_hat + head_base * 384u + c_base);
        const device float* v_ptr = v_act + head_base * 192u + r_base;
        const device float* a_ptr = alpha + head_base;
        const device float* b_ptr = beta + head_base * 3u;
        device float* y_ptr = y_raw + head_base * 64u + r_base;

        for (uint t = 0u; t < T; ++t) {
            const float a_t = *a_ptr;
            const float b0 = b_ptr[0];
            const float b1 = b_ptr[1];
            const float b2 = b_ptr[2];

            // u = 0: decay S_h once then apply first Householder update.
            {
                const float4 k0 = k_ptr[0];
                const float4 v0 = *(const device float4*)(v_ptr);
                s0 = s0 * a_t;
                const float4 p0 = s0 * k0;
                const float d0 = ((p0.x + p0.y) + p0.z) + p0.w;
                s1 = s1 * a_t;
                const float4 p1 = s1 * k0;
                const float d1 = ((p1.x + p1.y) + p1.z) + p1.w;
                s2 = s2 * a_t;
                const float4 p2 = s2 * k0;
                const float d2 = ((p2.x + p2.y) + p2.z) + p2.w;
                s3 = s3 * a_t;
                const float4 p3 = s3 * k0;
                const float d3 = ((p3.x + p3.y) + p3.z) + p3.w;
                s0 = s0 + (b0 * (v0.x - simd_sum(d0))) * k0;
                s1 = s1 + (b0 * (v0.y - simd_sum(d1))) * k0;
                s2 = s2 + (b0 * (v0.z - simd_sum(d2))) * k0;
                s3 = s3 + (b0 * (v0.w - simd_sum(d3))) * k0;
            }

            // u = 1: second Householder update with no decay.
            {
                const float4 k1 = k_ptr[32];
                const float4 v1 = *(const device float4*)(v_ptr + 64u);
                const float4 p0 = s0 * k1;
                const float d0 = ((p0.x + p0.y) + p0.z) + p0.w;
                const float4 p1 = s1 * k1;
                const float d1 = ((p1.x + p1.y) + p1.z) + p1.w;
                const float4 p2 = s2 * k1;
                const float d2 = ((p2.x + p2.y) + p2.z) + p2.w;
                const float4 p3 = s3 * k1;
                const float d3 = ((p3.x + p3.y) + p3.z) + p3.w;
                s0 = s0 + (b1 * (v1.x - simd_sum(d0))) * k1;
                s1 = s1 + (b1 * (v1.y - simd_sum(d1))) * k1;
                s2 = s2 + (b1 * (v1.z - simd_sum(d2))) * k1;
                s3 = s3 + (b1 * (v1.w - simd_sum(d3))) * k1;
            }

            // u = 2: third Householder update and raw query readout.
            {
                const float4 k2 = k_ptr[64];
                const float4 qv = q_ptr[0];
                const float4 v2 = *(const device float4*)(v_ptr + 128u);
                const float4 p0 = s0 * k2;
                const float d0 = ((p0.x + p0.y) + p0.z) + p0.w;
                const float4 p1 = s1 * k2;
                const float d1 = ((p1.x + p1.y) + p1.z) + p1.w;
                const float4 p2 = s2 * k2;
                const float d2 = ((p2.x + p2.y) + p2.z) + p2.w;
                const float4 p3 = s3 * k2;
                const float d3 = ((p3.x + p3.y) + p3.z) + p3.w;

                s0 = s0 + (b2 * (v2.x - simd_sum(d0))) * k2;
                const float4 qp0 = s0 * qv;
                const float qd0 = ((qp0.x + qp0.y) + qp0.z) + qp0.w;

                s1 = s1 + (b2 * (v2.y - simd_sum(d1))) * k2;
                const float4 qp1 = s1 * qv;
                const float qd1 = ((qp1.x + qp1.y) + qp1.z) + qp1.w;

                s2 = s2 + (b2 * (v2.z - simd_sum(d2))) * k2;
                const float4 qp2 = s2 * qv;
                const float qd2 = ((qp2.x + qp2.y) + qp2.z) + qp2.w;

                s3 = s3 + (b2 * (v2.w - simd_sum(d3))) * k2;
                const float4 qp3 = s3 * qv;
                const float qd3 = ((qp3.x + qp3.y) + qp3.z) + qp3.w;

                const float y0 = simd_sum(qd0);
                const float y1 = simd_sum(qd1);
                const float y2 = simd_sum(qd2);
                const float y3 = simd_sum(qd3);
                if (lane == 0u) {
                    *(device float4*)(y_ptr) = float4(y0, y1, y2, y3);
                }
            }

            q_ptr += stride_q4;
            k_ptr += stride_k4;
            v_ptr += stride_v;
            a_ptr += stride_a;
            b_ptr += stride_b;
            y_ptr += stride_y;
        }

        *(device float4*)(state_out + state_head + size_t(r_base + 0u) * 128u + c_base) = s0;
        *(device float4*)(state_out + state_head + size_t(r_base + 1u) * 128u + c_base) = s1;
        *(device float4*)(state_out + state_head + size_t(r_base + 2u) * 128u + c_base) = s2;
        *(device float4*)(state_out + state_head + size_t(r_base + 3u) * 128u + c_base) = s3;
        )metal",
        kGdpMetalHeader);

    auto as_f32 = [](const Array& a) {
        return mx::contiguous(a.dtype() == mx::float32 ? a : mx::astype(a, mx::float32));
    };

    const std::array<int32_t, 3> dims_host = {B, T, H};
    Array dims(dims_host.data(), {3}, mx::int32);

    auto outs = kernel(
        {as_f32(q_hat), as_f32(k_hat), as_f32(v_act), as_f32(alpha), as_f32(beta),
         as_f32(state_in), dims},
        {{B, T, H, 64}, {B, H, 64, 128}},
        {mx::float32, mx::float32},
        {H * 4 * 128, B, 1}, {128, 1, 1},
        {}, std::nullopt, false, {});
    return {std::move(outs[0]), std::move(outs[1])};
}

// Standalone 0-barrier reverse-order Mamba-2 gated RMSNorm over [B, T, H, 64] FP32 y_raw.
inline Array vf_nemochonk_gdp_gated_rmsnorm_metal(
    const Array& y_raw,
    const Array& gate,
    const Array& o_norm,
    const GdpConfig& cfg) {
    if (cfg.num_heads <= 0 || cfg.head_dim_v != 64) {
        throw std::invalid_argument("vf_nemochonk_gdp_gated_rmsnorm_metal requires H>0, dv=64");
    }
    if (y_raw.ndim() != 4 || y_raw.shape(0) <= 0 || y_raw.shape(1) <= 0) {
        throw std::invalid_argument("vf_nemochonk_gdp_gated_rmsnorm_metal invalid y_raw shape");
    }
    const int B = y_raw.shape(0);
    const int T = y_raw.shape(1);
    const int H = cfg.num_heads;
    if (y_raw.shape() != mx::Shape{B, T, H, 64} ||
        gate.shape() != mx::Shape{B, T, H * 64} ||
        o_norm.size() != static_cast<size_t>(H * 64)) {
        throw std::invalid_argument("vf_nemochonk_gdp_gated_rmsnorm_metal input shape mismatch");
    }

    static const auto kernel = vf::metal_kernel(
        "vf_nemochonk_gdp_gated_rmsnorm_metal",
        {"y_raw", "gate", "o_norm", "dims", "eps_buf"},
        {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint h = threadgroup_position_in_grid.x;
        const uint bt = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;

        const uint B = uint(dims[0]);
        const uint T = uint(dims[1]);
        const uint H = uint(dims[2]);
        if (h >= H || bt >= B * T) return;

        const float norm_eps = eps_buf[0];
        const size_t head_off = (size_t(bt) * H + h) * 64u;
        const size_t w_head = size_t(h) * 64u;

        const float v0 = y_raw[head_off + lane] * nc_gdp_silu(float(gate[head_off + lane]));
        const float v1 = y_raw[head_off + lane + 32u] * nc_gdp_silu(float(gate[head_off + lane + 32u]));
        const float sum_sq = simd_sum(v0 * v0 + v1 * v1);
        const float rrms = metal::precise::rsqrt(sum_sq * (1.0f / 64.0f) + norm_eps);

        out[head_off + lane] = bfloat16_t((v0 * rrms) * float(o_norm[w_head + lane]));
        out[head_off + lane + 32u] = bfloat16_t((v1 * rrms) * float(o_norm[w_head + lane + 32u]));
        )metal",
        kGdpMetalHeader);

    auto as_f32 = [](const Array& a) {
        return mx::contiguous(a.dtype() == mx::float32 ? a : mx::astype(a, mx::float32));
    };
    auto as_bf16 = [](const Array& a) {
        return mx::contiguous(a.dtype() == mx::bfloat16 ? a : mx::astype(a, mx::bfloat16));
    };

    const std::array<int32_t, 3> dims_host = {B, T, H};
    Array dims(dims_host.data(), {3}, mx::int32);
    Array eps_buf(&cfg.norm_eps, {1}, mx::float32);

    auto outs = kernel(
        {as_f32(y_raw), as_bf16(gate), as_bf16(o_norm), dims, eps_buf},
        {{B, T, H * 64}},
        {mx::bfloat16},
        {H * 32, B * T, 1}, {32, 1, 1},
        {}, std::nullopt, false, {});
    return std::move(outs[0]);
}

// Single-kernel T=1 fused GDP decode reading packed [1, N_total] input buffer directly.
inline GdpOutput vf_nemochonk_gdp_decode_fused_t1_metal(
    const Array& fused_in,
    const Array& conv_q_in,
    const Array& conv_k_in,
    const Array& conv_v_in,
    const Array& state_in,
    const Array& q_conv_w,
    const Array& k_conv_w,
    const Array& v_conv_w,
    const Array& a_log,
    const Array& dt_bias,
    const Array& o_norm,
    const GdpConfig& cfg) {
    if (cfg.num_heads <= 0 || cfg.head_dim_k != 128 || cfg.head_dim_v != 64 ||
        cfg.num_householder != 3 || cfg.conv_kernel != 4) {
        throw std::invalid_argument("vf_nemochonk_gdp_decode_fused_t1_metal requires H>0, dk=128, dv=64, U=3, K=4");
    }
    const int H = cfg.num_heads;
    const int q_dim = H * 128;
    const int k_dim = 3 * H * 128;
    const int v_dim = 3 * H * 64;
    const int total_in = q_dim + k_dim + v_dim + H + 3 * H + H * 64;
    if (fused_in.ndim() != 2 || fused_in.shape(0) != 1 || fused_in.shape(1) != total_in ||
        conv_q_in.shape() != mx::Shape{1, q_dim, 3} ||
        conv_k_in.shape() != mx::Shape{1, k_dim, 3} ||
        conv_v_in.shape() != mx::Shape{1, v_dim, 3} ||
        state_in.shape() != mx::Shape{1, H, 64, 128} ||
        q_conv_w.shape() != mx::Shape{q_dim, 4} ||
        k_conv_w.shape() != mx::Shape{k_dim, 4} ||
        v_conv_w.shape() != mx::Shape{v_dim, 4} ||
        a_log.size() != static_cast<size_t>(H) ||
        dt_bias.size() != static_cast<size_t>(H) ||
        o_norm.size() != static_cast<size_t>(H * 64)) {
        throw std::invalid_argument("vf_nemochonk_gdp_decode_fused_t1_metal input shape mismatch");
    }

    static const auto kernel = vf::metal_kernel(
        "vf_nemochonk_gdp_decode_fused_t1_packed_metal",
        {"fused_in", "cq_in", "ck_in", "cv_in", "state_in",
         "q_conv_w", "k_conv_w", "v_conv_w", "a_log", "dt_bias", "o_norm", "dims", "params"},
        {"out", "state_out", "cq_out", "ck_out", "cv_out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint h = threadgroup_position_in_grid.x;
        const uint tid = thread_index_in_threadgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint H = uint(dims[0]);
        const uint step_major = uint(dims[1]);
        if (h >= H) return;

        const float q_scale = params[0];
        const float l2_eps = params[1];
        const float beta_scale = params[2];
        const float has_lb = params[3];
        const float lower_bound = params[4];
        const float norm_eps = params[5];

        const uint q_dim = H * 128u;
        const uint k_dim = 3u * H * 128u;
        const uint v_dim = 3u * H * 64u;
        const uint off_k = q_dim;
        const uint off_v = off_k + k_dim;
        const uint off_decay = off_v + v_dim;
        const uint off_beta = off_decay + H;
        const uint off_gate = off_beta + 3u * H;

        threadgroup float scratch[5];
        threadgroup float tg_q[128];
        threadgroup float tg_k[384];
        threadgroup float tg_v[192];
        threadgroup float tg_ab[4];
        threadgroup float tg_yg[64];

        {
            float qs = 0.0f;
            if (tid < 128u) {
                const uint c = h * 128u + tid;
                const bfloat16_t h0 = cq_in[size_t(c) * 3u + 0u];
                const bfloat16_t h1 = cq_in[size_t(c) * 3u + 1u];
                const bfloat16_t h2 = cq_in[size_t(c) * 3u + 2u];
                const bfloat16_t x3 = fused_in[c];
                float z = 0.0f;
                z = z + float(q_conv_w[size_t(c) * 4u + 0u]) * float(h0);
                z = z + float(q_conv_w[size_t(c) * 4u + 1u]) * float(h1);
                z = z + float(q_conv_w[size_t(c) * 4u + 2u]) * float(h2);
                z = z + float(q_conv_w[size_t(c) * 4u + 3u]) * float(x3);
                qs = nc_gdp_silu(z);
                cq_out[size_t(c) * 3u + 0u] = h1;
                cq_out[size_t(c) * 3u + 1u] = h2;
                cq_out[size_t(c) * 3u + 2u] = x3;
            }
            const float sg_sum = simd_sum(qs * qs);
            if (tid < 128u && lane == 0u) scratch[sg] = sg_sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float t = (lane < 4u) ? scratch[lane] : 0.0f;
                t = simd_sum(t);
                if (lane == 0u) scratch[4] = t;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 128u) {
                const float inv = metal::precise::rsqrt(scratch[4] + l2_eps);
                tg_q[tid] = (qs * inv) * q_scale;
            }
        }

        #pragma unroll
        for (uint u = 0u; u < 3u; ++u) {
            float ks = 0.0f;
            if (tid < 128u) {
                const uint hu = (step_major != 0u) ? (u * H + h) : (h * 3u + u);
                const uint c = hu * 128u + tid;
                const bfloat16_t h0 = ck_in[size_t(c) * 3u + 0u];
                const bfloat16_t h1 = ck_in[size_t(c) * 3u + 1u];
                const bfloat16_t h2 = ck_in[size_t(c) * 3u + 2u];
                const bfloat16_t x3 = fused_in[off_k + c];
                float z = 0.0f;
                z = z + float(k_conv_w[size_t(c) * 4u + 0u]) * float(h0);
                z = z + float(k_conv_w[size_t(c) * 4u + 1u]) * float(h1);
                z = z + float(k_conv_w[size_t(c) * 4u + 2u]) * float(h2);
                z = z + float(k_conv_w[size_t(c) * 4u + 3u]) * float(x3);
                ks = nc_gdp_silu(z);
                ck_out[size_t(c) * 3u + 0u] = h1;
                ck_out[size_t(c) * 3u + 1u] = h2;
                ck_out[size_t(c) * 3u + 2u] = x3;
            }
            const float sg_sum = simd_sum(ks * ks);
            if (tid < 128u && lane == 0u) scratch[sg] = sg_sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float t = (lane < 4u) ? scratch[lane] : 0.0f;
                t = simd_sum(t);
                if (lane == 0u) scratch[4] = t;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 128u) {
                const float inv = metal::precise::rsqrt(scratch[4] + l2_eps);
                tg_k[u * 128u + tid] = ks * inv;
            }
        }

        if (tid >= 128u && tid < 192u) {
            const uint vi = tid - 128u;
            #pragma unroll
            for (uint u = 0u; u < 3u; ++u) {
                const uint hu = (step_major != 0u) ? (u * H + h) : (h * 3u + u);
                const uint c = hu * 64u + vi;
                const bfloat16_t h0 = cv_in[size_t(c) * 3u + 0u];
                const bfloat16_t h1 = cv_in[size_t(c) * 3u + 1u];
                const bfloat16_t h2 = cv_in[size_t(c) * 3u + 2u];
                const bfloat16_t x3 = fused_in[off_v + c];
                float z = 0.0f;
                z = z + float(v_conv_w[size_t(c) * 4u + 0u]) * float(h0);
                z = z + float(v_conv_w[size_t(c) * 4u + 1u]) * float(h1);
                z = z + float(v_conv_w[size_t(c) * 4u + 2u]) * float(h2);
                z = z + float(v_conv_w[size_t(c) * 4u + 3u]) * float(x3);
                tg_v[u * 64u + vi] = nc_gdp_silu(z);
                cv_out[size_t(c) * 3u + 0u] = h1;
                cv_out[size_t(c) * 3u + 1u] = h2;
                cv_out[size_t(c) * 3u + 2u] = x3;
            }
        }
        if (tid == 192u) {
            const float d_raw = float(fused_in[off_decay + h]);
            const float a_val = metal::precise::exp(float(a_log[h]));
            const float sp = nc_gdp_softplus(d_raw + float(dt_bias[h]));
            float g_h = -a_val * sp;
            if (has_lb > 0.5f) {
                g_h = max(g_h, lower_bound);
            }
            tg_ab[0] = metal::precise::exp(g_h);
            #pragma unroll
            for (uint u = 0u; u < 3u; ++u) {
                const uint hu = (step_major != 0u) ? (u * H + h) : (h * 3u + u);
                const float b_raw = float(fused_in[off_beta + hu]);
                tg_ab[1u + u] = beta_scale * nc_gdp_sigmoid(b_raw);
            }
        }

        const uint r_base = sg * 8u;
        const uint c_base = lane * 4u;
        const size_t state_head = size_t(h) * (64u * 128u);
        float4 s[8];
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            s[i] = *(const device float4*)(state_in + state_head + size_t(r_base + i) * 128u + c_base);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float a_t = tg_ab[0];
        const float b0 = tg_ab[1];
        const float b1 = tg_ab[2];
        const float b2 = tg_ab[3];

        {
            const float4 k0 = float4(tg_k[c_base], tg_k[c_base + 1u], tg_k[c_base + 2u], tg_k[c_base + 3u]);
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                s[i] = s[i] * a_t;
                const float4 p = s[i] * k0;
                const float sk = simd_sum(((p.x + p.y) + p.z) + p.w);
                s[i] = s[i] + (b0 * (tg_v[r_base + i] - sk)) * k0;
            }
        }
        {
            const float4 k1 = float4(tg_k[128u + c_base], tg_k[128u + c_base + 1u],
                                     tg_k[128u + c_base + 2u], tg_k[128u + c_base + 3u]);
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const float4 p = s[i] * k1;
                const float sk = simd_sum(((p.x + p.y) + p.z) + p.w);
                s[i] = s[i] + (b1 * (tg_v[64u + r_base + i] - sk)) * k1;
            }
        }
        {
            const float4 k2 = float4(tg_k[256u + c_base], tg_k[256u + c_base + 1u],
                                     tg_k[256u + c_base + 2u], tg_k[256u + c_base + 3u]);
            const float4 qv = float4(tg_q[c_base], tg_q[c_base + 1u], tg_q[c_base + 2u], tg_q[c_base + 3u]);
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const float4 p = s[i] * k2;
                const float sk = simd_sum(((p.x + p.y) + p.z) + p.w);
                s[i] = s[i] + (b2 * (tg_v[128u + r_base + i] - sk)) * k2;
                const float4 qp = s[i] * qv;
                const float y_i = simd_sum(((qp.x + qp.y) + qp.z) + qp.w);
                if (lane == 0u) {
                    const float g_val = float(fused_in[off_gate + size_t(h) * 64u + r_base + i]);
                    tg_yg[r_base + i] = y_i * nc_gdp_silu(g_val);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float v0 = tg_yg[lane];
            const float v1 = tg_yg[lane + 32u];
            const float sum_sq = simd_sum(v0 * v0 + v1 * v1);
            const float rrms = metal::precise::rsqrt(sum_sq * (1.0f / 64.0f) + norm_eps);
            const size_t w_head = size_t(h) * 64u;
            out[w_head + lane] = bfloat16_t((v0 * rrms) * float(o_norm[w_head + lane]));
            out[w_head + lane + 32u] = bfloat16_t((v1 * rrms) * float(o_norm[w_head + lane + 32u]));
        }

        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            *(device float4*)(state_out + state_head + size_t(r_base + i) * 128u + c_base) = s[i];
        }
        )metal",
        kGdpMetalHeader);

    auto as_bf16 = [](const Array& a) {
        return mx::contiguous(a.dtype() == mx::bfloat16 ? a : mx::astype(a, mx::bfloat16));
    };
    auto as_f32 = [](const Array& a) {
        return mx::contiguous(a.dtype() == mx::float32 ? a : mx::astype(a, mx::float32));
    };
    const std::array<int32_t, 2> dims_host = {
        H, cfg.axis_order == HouseholderAxisOrder::StepMajor ? 1 : 0};
    const std::array<float, 6> params_host = {
        cfg.q_scale, cfg.l2_eps, cfg.beta_scale,
        cfg.decay_lower_bound.has_value() ? 1.0f : 0.0f,
        cfg.decay_lower_bound.value_or(0.0f), cfg.norm_eps};
    auto outs = kernel(
        {as_bf16(fused_in), as_bf16(conv_q_in), as_bf16(conv_k_in), as_bf16(conv_v_in), as_f32(state_in),
         as_bf16(q_conv_w), as_bf16(k_conv_w), as_bf16(v_conv_w),
         as_f32(a_log), as_f32(dt_bias), as_bf16(o_norm),
         Array(dims_host.data(), {2}, mx::int32), Array(params_host.data(), {6}, mx::float32)},
        {{1, 1, H * 64}, {1, H, 64, 128}, {1, q_dim, 3}, {1, k_dim, 3}, {1, v_dim, 3}},
        {mx::bfloat16, mx::float32, mx::bfloat16, mx::bfloat16, mx::bfloat16},
        {H * 256, 1, 1}, {256, 1, 1}, {}, std::nullopt, false, {});
    return {std::move(outs[0]), std::move(outs[1]),
            std::move(outs[2]), std::move(outs[3]), std::move(outs[4])};
}

// Single-kernel T=1 fused GDP decode reading six separate [1, 1, C] input tensors.
inline GdpOutput vf_nemochonk_gdp_decode_fused_t1_metal(
    const Array& q_raw,
    const Array& k_raw,
    const Array& v_raw,
    const Array& w_decay,
    const Array& w_beta,
    const Array& gate,
    const Array& conv_q_in,
    const Array& conv_k_in,
    const Array& conv_v_in,
    const Array& state_in,
    const Array& q_conv_w,
    const Array& k_conv_w,
    const Array& v_conv_w,
    const Array& a_log,
    const Array& dt_bias,
    const Array& o_norm,
    const GdpConfig& cfg) {
    if (cfg.num_heads <= 0 || cfg.head_dim_k != 128 || cfg.head_dim_v != 64 ||
        cfg.num_householder != 3 || cfg.conv_kernel != 4) {
        throw std::invalid_argument("vf_nemochonk_gdp_decode_fused_t1_metal requires H>0, dk=128, dv=64, U=3, K=4");
    }
    const int H = cfg.num_heads;
    const int q_dim = H * 128;
    const int k_dim = 3 * H * 128;
    const int v_dim = 3 * H * 64;
    if (q_raw.shape() != mx::Shape{1, 1, q_dim} ||
        k_raw.shape() != mx::Shape{1, 1, k_dim} ||
        v_raw.shape() != mx::Shape{1, 1, v_dim} ||
        w_decay.shape() != mx::Shape{1, 1, H} ||
        w_beta.shape() != mx::Shape{1, 1, 3 * H} ||
        gate.shape() != mx::Shape{1, 1, H * 64} ||
        conv_q_in.shape() != mx::Shape{1, q_dim, 3} ||
        conv_k_in.shape() != mx::Shape{1, k_dim, 3} ||
        conv_v_in.shape() != mx::Shape{1, v_dim, 3} ||
        state_in.shape() != mx::Shape{1, H, 64, 128} ||
        q_conv_w.shape() != mx::Shape{q_dim, 4} ||
        k_conv_w.shape() != mx::Shape{k_dim, 4} ||
        v_conv_w.shape() != mx::Shape{v_dim, 4} ||
        a_log.size() != static_cast<size_t>(H) ||
        dt_bias.size() != static_cast<size_t>(H) ||
        o_norm.size() != static_cast<size_t>(H * 64)) {
        throw std::invalid_argument("vf_nemochonk_gdp_decode_fused_t1_metal input shape mismatch");
    }

    static const auto kernel = vf::metal_kernel(
        "vf_nemochonk_gdp_decode_fused_t1_split_metal",
        {"q_raw", "k_raw", "v_raw", "w_decay", "w_beta", "gate",
         "cq_in", "ck_in", "cv_in", "state_in",
         "q_conv_w", "k_conv_w", "v_conv_w", "a_log", "dt_bias", "o_norm", "dims", "params"},
        {"out", "state_out", "cq_out", "ck_out", "cv_out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint h = threadgroup_position_in_grid.x;
        const uint tid = thread_index_in_threadgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint H = uint(dims[0]);
        const uint step_major = uint(dims[1]);
        if (h >= H) return;

        const float q_scale = params[0];
        const float l2_eps = params[1];
        const float beta_scale = params[2];
        const float has_lb = params[3];
        const float lower_bound = params[4];
        const float norm_eps = params[5];

        threadgroup float scratch[5];
        threadgroup float tg_q[128];
        threadgroup float tg_k[384];
        threadgroup float tg_v[192];
        threadgroup float tg_ab[4];
        threadgroup float tg_yg[64];

        {
            float qs = 0.0f;
            if (tid < 128u) {
                const uint c = h * 128u + tid;
                const bfloat16_t h0 = cq_in[size_t(c) * 3u + 0u];
                const bfloat16_t h1 = cq_in[size_t(c) * 3u + 1u];
                const bfloat16_t h2 = cq_in[size_t(c) * 3u + 2u];
                const bfloat16_t x3 = q_raw[c];
                float z = 0.0f;
                z = z + float(q_conv_w[size_t(c) * 4u + 0u]) * float(h0);
                z = z + float(q_conv_w[size_t(c) * 4u + 1u]) * float(h1);
                z = z + float(q_conv_w[size_t(c) * 4u + 2u]) * float(h2);
                z = z + float(q_conv_w[size_t(c) * 4u + 3u]) * float(x3);
                qs = nc_gdp_silu(z);
                cq_out[size_t(c) * 3u + 0u] = h1;
                cq_out[size_t(c) * 3u + 1u] = h2;
                cq_out[size_t(c) * 3u + 2u] = x3;
            }
            const float sg_sum = simd_sum(qs * qs);
            if (tid < 128u && lane == 0u) scratch[sg] = sg_sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float t = (lane < 4u) ? scratch[lane] : 0.0f;
                t = simd_sum(t);
                if (lane == 0u) scratch[4] = t;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 128u) {
                const float inv = metal::precise::rsqrt(scratch[4] + l2_eps);
                tg_q[tid] = (qs * inv) * q_scale;
            }
        }

        #pragma unroll
        for (uint u = 0u; u < 3u; ++u) {
            float ks = 0.0f;
            if (tid < 128u) {
                const uint hu = (step_major != 0u) ? (u * H + h) : (h * 3u + u);
                const uint c = hu * 128u + tid;
                const bfloat16_t h0 = ck_in[size_t(c) * 3u + 0u];
                const bfloat16_t h1 = ck_in[size_t(c) * 3u + 1u];
                const bfloat16_t h2 = ck_in[size_t(c) * 3u + 2u];
                const bfloat16_t x3 = k_raw[c];
                float z = 0.0f;
                z = z + float(k_conv_w[size_t(c) * 4u + 0u]) * float(h0);
                z = z + float(k_conv_w[size_t(c) * 4u + 1u]) * float(h1);
                z = z + float(k_conv_w[size_t(c) * 4u + 2u]) * float(h2);
                z = z + float(k_conv_w[size_t(c) * 4u + 3u]) * float(x3);
                ks = nc_gdp_silu(z);
                ck_out[size_t(c) * 3u + 0u] = h1;
                ck_out[size_t(c) * 3u + 1u] = h2;
                ck_out[size_t(c) * 3u + 2u] = x3;
            }
            const float sg_sum = simd_sum(ks * ks);
            if (tid < 128u && lane == 0u) scratch[sg] = sg_sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float t = (lane < 4u) ? scratch[lane] : 0.0f;
                t = simd_sum(t);
                if (lane == 0u) scratch[4] = t;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 128u) {
                const float inv = metal::precise::rsqrt(scratch[4] + l2_eps);
                tg_k[u * 128u + tid] = ks * inv;
            }
        }

        if (tid >= 128u && tid < 192u) {
            const uint vi = tid - 128u;
            #pragma unroll
            for (uint u = 0u; u < 3u; ++u) {
                const uint hu = (step_major != 0u) ? (u * H + h) : (h * 3u + u);
                const uint c = hu * 64u + vi;
                const bfloat16_t h0 = cv_in[size_t(c) * 3u + 0u];
                const bfloat16_t h1 = cv_in[size_t(c) * 3u + 1u];
                const bfloat16_t h2 = cv_in[size_t(c) * 3u + 2u];
                const bfloat16_t x3 = v_raw[c];
                float z = 0.0f;
                z = z + float(v_conv_w[size_t(c) * 4u + 0u]) * float(h0);
                z = z + float(v_conv_w[size_t(c) * 4u + 1u]) * float(h1);
                z = z + float(v_conv_w[size_t(c) * 4u + 2u]) * float(h2);
                z = z + float(v_conv_w[size_t(c) * 4u + 3u]) * float(x3);
                tg_v[u * 64u + vi] = nc_gdp_silu(z);
                cv_out[size_t(c) * 3u + 0u] = h1;
                cv_out[size_t(c) * 3u + 1u] = h2;
                cv_out[size_t(c) * 3u + 2u] = x3;
            }
        }
        if (tid == 192u) {
            const float d_raw = float(w_decay[h]);
            const float a_val = metal::precise::exp(float(a_log[h]));
            const float sp = nc_gdp_softplus(d_raw + float(dt_bias[h]));
            float g_h = -a_val * sp;
            if (has_lb > 0.5f) {
                g_h = max(g_h, lower_bound);
            }
            tg_ab[0] = metal::precise::exp(g_h);
            #pragma unroll
            for (uint u = 0u; u < 3u; ++u) {
                const uint hu = (step_major != 0u) ? (u * H + h) : (h * 3u + u);
                const float b_raw = float(w_beta[hu]);
                tg_ab[1u + u] = beta_scale * nc_gdp_sigmoid(b_raw);
            }
        }

        const uint r_base = sg * 8u;
        const uint c_base = lane * 4u;
        const size_t state_head = size_t(h) * (64u * 128u);
        float4 s[8];
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            s[i] = *(const device float4*)(state_in + state_head + size_t(r_base + i) * 128u + c_base);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float a_t = tg_ab[0];
        const float b0 = tg_ab[1];
        const float b1 = tg_ab[2];
        const float b2 = tg_ab[3];

        {
            const float4 k0 = float4(tg_k[c_base], tg_k[c_base + 1u], tg_k[c_base + 2u], tg_k[c_base + 3u]);
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                s[i] = s[i] * a_t;
                const float4 p = s[i] * k0;
                const float sk = simd_sum(((p.x + p.y) + p.z) + p.w);
                s[i] = s[i] + (b0 * (tg_v[r_base + i] - sk)) * k0;
            }
        }
        {
            const float4 k1 = float4(tg_k[128u + c_base], tg_k[128u + c_base + 1u],
                                     tg_k[128u + c_base + 2u], tg_k[128u + c_base + 3u]);
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const float4 p = s[i] * k1;
                const float sk = simd_sum(((p.x + p.y) + p.z) + p.w);
                s[i] = s[i] + (b1 * (tg_v[64u + r_base + i] - sk)) * k1;
            }
        }
        {
            const float4 k2 = float4(tg_k[256u + c_base], tg_k[256u + c_base + 1u],
                                     tg_k[256u + c_base + 2u], tg_k[256u + c_base + 3u]);
            const float4 qv = float4(tg_q[c_base], tg_q[c_base + 1u], tg_q[c_base + 2u], tg_q[c_base + 3u]);
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const float4 p = s[i] * k2;
                const float sk = simd_sum(((p.x + p.y) + p.z) + p.w);
                s[i] = s[i] + (b2 * (tg_v[128u + r_base + i] - sk)) * k2;
                const float4 qp = s[i] * qv;
                const float y_i = simd_sum(((qp.x + qp.y) + qp.z) + qp.w);
                if (lane == 0u) {
                    const float g_val = float(gate[size_t(h) * 64u + r_base + i]);
                    tg_yg[r_base + i] = y_i * nc_gdp_silu(g_val);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float v0 = tg_yg[lane];
            const float v1 = tg_yg[lane + 32u];
            const float sum_sq = simd_sum(v0 * v0 + v1 * v1);
            const float rrms = metal::precise::rsqrt(sum_sq * (1.0f / 64.0f) + norm_eps);
            const size_t w_head = size_t(h) * 64u;
            out[w_head + lane] = bfloat16_t((v0 * rrms) * float(o_norm[w_head + lane]));
            out[w_head + lane + 32u] = bfloat16_t((v1 * rrms) * float(o_norm[w_head + lane + 32u]));
        }

        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            *(device float4*)(state_out + state_head + size_t(r_base + i) * 128u + c_base) = s[i];
        }
        )metal",
        kGdpMetalHeader);

    auto as_bf16 = [](const Array& a) {
        return mx::contiguous(a.dtype() == mx::bfloat16 ? a : mx::astype(a, mx::bfloat16));
    };
    auto as_f32 = [](const Array& a) {
        return mx::contiguous(a.dtype() == mx::float32 ? a : mx::astype(a, mx::float32));
    };
    const std::array<int32_t, 2> dims_host = {
        H, cfg.axis_order == HouseholderAxisOrder::StepMajor ? 1 : 0};
    const std::array<float, 6> params_host = {
        cfg.q_scale, cfg.l2_eps, cfg.beta_scale,
        cfg.decay_lower_bound.has_value() ? 1.0f : 0.0f,
        cfg.decay_lower_bound.value_or(0.0f), cfg.norm_eps};
    auto outs = kernel(
        {as_bf16(q_raw), as_bf16(k_raw), as_bf16(v_raw), as_bf16(w_decay), as_bf16(w_beta), as_bf16(gate),
         as_bf16(conv_q_in), as_bf16(conv_k_in), as_bf16(conv_v_in), as_f32(state_in),
         as_bf16(q_conv_w), as_bf16(k_conv_w), as_bf16(v_conv_w),
         as_f32(a_log), as_f32(dt_bias), as_bf16(o_norm),
         Array(dims_host.data(), {2}, mx::int32), Array(params_host.data(), {6}, mx::float32)},
        {{1, 1, H * 64}, {1, H, 64, 128}, {1, q_dim, 3}, {1, k_dim, 3}, {1, v_dim, 3}},
        {mx::bfloat16, mx::float32, mx::bfloat16, mx::bfloat16, mx::bfloat16},
        {H * 256, 1, 1}, {256, 1, 1}, {}, std::nullopt, false, {});
    return {std::move(outs[0]), std::move(outs[1]),
            std::move(outs[2]), std::move(outs[3]), std::move(outs[4])};
}

inline GdpOutput gdp_reference_fp32(
    const Array& q_raw,
    const Array& k_raw,
    const Array& v_raw,
    const Array& w_decay,
    const Array& w_beta,
    const Array& gate,
    const Array& conv_q_in,
    const Array& conv_k_in,
    const Array& conv_v_in,
    const Array& state_in,
    const Array& q_conv_w,
    const Array& k_conv_w,
    const Array& v_conv_w,
    const Array& a_log,
    const Array& dt_bias,
    const Array& o_norm,
    const GdpConfig& cfg,
    bool reverse_gate = true);

inline GdpOutput gdp_fused_metal(
    const Array& q_raw,
    const Array& k_raw,
    const Array& v_raw,
    const Array& w_decay,
    const Array& w_beta,
    const Array& gate,
    const Array& conv_q_in,
    const Array& conv_k_in,
    const Array& conv_v_in,
    const Array& state_in,
    const Array& q_conv_w,
    const Array& k_conv_w,
    const Array& v_conv_w,
    const Array& a_log,
    const Array& dt_bias,
    const Array& o_norm,
    const GdpConfig& cfg) {
    if (mx::default_device() != mx::Device::gpu) {
        return gdp_reference_fp32(
            q_raw, k_raw, v_raw, w_decay, w_beta, gate,
            conv_q_in, conv_k_in, conv_v_in, state_in,
            q_conv_w, k_conv_w, v_conv_w,
            a_log, dt_bias, o_norm, cfg, true);
    }
    if (q_raw.ndim() == 3 && q_raw.shape(0) == 1 && q_raw.shape(1) == 1) {
        return vf_nemochonk_gdp_decode_fused_t1_metal(
            q_raw, k_raw, v_raw, w_decay, w_beta, gate,
            conv_q_in, conv_k_in, conv_v_in, state_in,
            q_conv_w, k_conv_w, v_conv_w,
            a_log, dt_bias, o_norm, cfg);
    }
    auto pre = vf_nemochonk_gdp_prework_metal(
        q_raw, k_raw, v_raw, w_decay, w_beta,
        conv_q_in, conv_k_in, conv_v_in,
        q_conv_w, k_conv_w, v_conv_w,
        a_log, dt_bias, cfg);
    if (q_raw.shape(1) >= 16 && gdp_prefill_split_enabled()) {
        auto [y_raw, state_out] = vf_nemochonk_gdp_recurrence_split_metal(
            pre.q_hat, pre.k_hat, pre.v_act, pre.alpha, pre.beta,
            state_in, cfg);
        Array out = vf_nemochonk_gdp_gated_rmsnorm_metal(y_raw, gate, o_norm, cfg);
        return {std::move(out), std::move(state_out),
                std::move(pre.conv_q_out), std::move(pre.conv_k_out), std::move(pre.conv_v_out)};
    }
    auto [out, state_out] = vf_nemochonk_gdp_recurrence_gated_metal(
        pre.q_hat, pre.k_hat, pre.v_act, pre.alpha, pre.beta,
        gate, o_norm, state_in, cfg);
    return {std::move(out), std::move(state_out),
            std::move(pre.conv_q_out), std::move(pre.conv_k_out), std::move(pre.conv_v_out)};
}

struct GdpLaneStatePtrs {
    const Array* conv_q = nullptr; // [1, H * 128, 3] BF16
    const Array* conv_k = nullptr; // [1, 3 * H * 128, 3] BF16
    const Array* conv_v = nullptr; // [1, 3 * H * 64, 3] BF16
    const Array* state = nullptr;  // [1, H, 64, 128] FP32
};

struct GdpBatchDecodeOutput {
    Array out;                     // [W, 1, H * 64] BF16
    std::vector<Array> state_out;  // W standalone [1, H, 64, 128] FP32 arrays
    std::vector<Array> conv_q_out; // W standalone [1, H * 128, 3] BF16 arrays
    std::vector<Array> conv_k_out; // W standalone [1, 3 * H * 128, 3] BF16 arrays
    std::vector<Array> conv_v_out; // W standalone [1, 3 * H * 64, 3] BF16 arrays
};

// Direct per-lane W=2..4 T=1 GDP batch decode without state concat or slice copies.
// Keeps every kernel at <= 24 Metal buffer bindings (well under the 31-buffer limit)
// and emits standalone [1, ...] state arrays per lane at 0 ULP vs W=1 gdp_fused_metal.
inline GdpBatchDecodeOutput gdp_decode_batch_metal(
    const Array& q_raw,   // [W, 1, H * 128] BF16
    const Array& k_raw,   // [W, 1, 3 * H * 128] BF16
    const Array& v_raw,   // [W, 1, 3 * H * 64] BF16
    const Array& w_decay, // [W, 1, H] BF16
    const Array& w_beta,  // [W, 1, 3 * H] BF16
    const Array& gate,    // [W, 1, H * 64] BF16
    std::span<const GdpLaneStatePtrs> lanes,
    const Array& q_conv_w,
    const Array& k_conv_w,
    const Array& v_conv_w,
    const Array& a_log,
    const Array& dt_bias,
    const Array& o_norm,
    const GdpConfig& cfg) {
    const int W = static_cast<int>(lanes.size());
    if (W < 2 || W > 4) {
        throw std::invalid_argument("gdp_decode_batch_metal requires W in 2..4");
    }
    if (cfg.num_heads <= 0 || cfg.head_dim_k != 128 || cfg.head_dim_v != 64 ||
        cfg.num_householder != 3 || cfg.conv_kernel != 4) {
        throw std::invalid_argument("gdp_decode_batch_metal requires H>0, dk=128, dv=64, U=3, K=4");
    }
    const int H = cfg.num_heads;
    const int q_dim = H * 128;
    const int k_dim = 3 * H * 128;
    const int v_dim = 3 * H * 64;
    if (q_raw.shape() != mx::Shape{W, 1, q_dim} ||
        k_raw.shape() != mx::Shape{W, 1, k_dim} ||
        v_raw.shape() != mx::Shape{W, 1, v_dim} ||
        w_decay.shape() != mx::Shape{W, 1, H} ||
        w_beta.shape() != mx::Shape{W, 1, 3 * H} ||
        gate.shape() != mx::Shape{W, 1, H * 64} ||
        q_conv_w.shape() != mx::Shape{q_dim, 4} ||
        k_conv_w.shape() != mx::Shape{k_dim, 4} ||
        v_conv_w.shape() != mx::Shape{v_dim, 4} ||
        a_log.size() != static_cast<size_t>(H) ||
        dt_bias.size() != static_cast<size_t>(H) ||
        o_norm.size() != static_cast<size_t>(H * 64)) {
        throw std::invalid_argument("gdp_decode_batch_metal input shape mismatch");
    }

    auto as_bf16 = [](const Array& a) {
        return mx::contiguous(a.dtype() == mx::bfloat16 ? a : mx::astype(a, mx::bfloat16));
    };
    auto as_f32 = [](const Array& a) {
        return mx::contiguous(a.dtype() == mx::float32 ? a : mx::astype(a, mx::float32));
    };

    std::array<Array, 4> cq_in = {Array(0), Array(0), Array(0), Array(0)};
    std::array<Array, 4> ck_in = {Array(0), Array(0), Array(0), Array(0)};
    std::array<Array, 4> cv_in = {Array(0), Array(0), Array(0), Array(0)};
    std::array<Array, 4> st_in = {Array(0), Array(0), Array(0), Array(0)};
    for (int b = 0; b < W; ++b) {
        const auto& ln = lanes[static_cast<size_t>(b)];
        if (!ln.conv_q || !ln.conv_k || !ln.conv_v || !ln.state) {
            throw std::invalid_argument("gdp_decode_batch_metal null lane state pointer");
        }
        if (ln.conv_q->shape() != mx::Shape{1, q_dim, 3} ||
            ln.conv_k->shape() != mx::Shape{1, k_dim, 3} ||
            ln.conv_v->shape() != mx::Shape{1, v_dim, 3} ||
            ln.state->shape() != mx::Shape{1, H, 64, 128}) {
            throw std::invalid_argument("gdp_decode_batch_metal lane state shape mismatch");
        }
        cq_in[static_cast<size_t>(b)] = as_bf16(*ln.conv_q);
        ck_in[static_cast<size_t>(b)] = as_bf16(*ln.conv_k);
        cv_in[static_cast<size_t>(b)] = as_bf16(*ln.conv_v);
        st_in[static_cast<size_t>(b)] = as_f32(*ln.state);
    }
    for (int b = W; b < 4; ++b) {
        cq_in[static_cast<size_t>(b)] = cq_in[0];
        ck_in[static_cast<size_t>(b)] = ck_in[0];
        cv_in[static_cast<size_t>(b)] = cv_in[0];
        st_in[static_cast<size_t>(b)] = st_in[0];
    }

    if (mx::default_device() != mx::Device::gpu) {
        GdpBatchDecodeOutput res{Array(0.0f), {}, {}, {}, {}};
        std::vector<Array> out_rows;
        out_rows.reserve(static_cast<size_t>(W));
        res.state_out.reserve(static_cast<size_t>(W));
        res.conv_q_out.reserve(static_cast<size_t>(W));
        res.conv_k_out.reserve(static_cast<size_t>(W));
        res.conv_v_out.reserve(static_cast<size_t>(W));
        for (int b = 0; b < W; ++b) {
            auto single = gdp_reference_fp32(
                mx::slice(q_raw, {b, 0, 0}, {b + 1, 1, q_dim}),
                mx::slice(k_raw, {b, 0, 0}, {b + 1, 1, k_dim}),
                mx::slice(v_raw, {b, 0, 0}, {b + 1, 1, v_dim}),
                mx::slice(w_decay, {b, 0, 0}, {b + 1, 1, H}),
                mx::slice(w_beta, {b, 0, 0}, {b + 1, 1, 3 * H}),
                mx::slice(gate, {b, 0, 0}, {b + 1, 1, H * 64}),
                cq_in[static_cast<size_t>(b)],
                ck_in[static_cast<size_t>(b)],
                cv_in[static_cast<size_t>(b)],
                st_in[static_cast<size_t>(b)],
                q_conv_w, k_conv_w, v_conv_w,
                a_log, dt_bias, o_norm, cfg, true);
            out_rows.push_back(std::move(single.out));
            res.state_out.push_back(std::move(single.state_out));
            res.conv_q_out.push_back(std::move(single.conv_q_out));
            res.conv_k_out.push_back(std::move(single.conv_k_out));
            res.conv_v_out.push_back(std::move(single.conv_v_out));
        }
        res.out = mx::concatenate(std::move(out_rows), 0);
        return res;
    }

    // Kernel 1 (14 inputs + 10 outputs = 24 buffers): Q and K conv1d + SiLU + L2 norm.
    static const auto prework_qk_kernel = vf::metal_kernel(
        "vf_nemochonk_gdp_prework_qk_decode_batch_metal",
        {"q_raw", "k_raw",
         "cq0", "cq1", "cq2", "cq3",
         "ck0", "ck1", "ck2", "ck3",
         "q_conv_w", "k_conv_w", "dims", "params"},
        {"q_hat", "k_hat",
         "cq_out0", "cq_out1", "cq_out2", "cq_out3",
         "ck_out0", "ck_out1", "ck_out2", "ck_out3"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint h = threadgroup_position_in_grid.x;
        const uint b = threadgroup_position_in_grid.y;
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;

        const uint W = uint(dims[0]);
        const uint H = uint(dims[1]);
        const uint step_major = uint(dims[2]);
        if (h >= H || b >= W) return;

        const float q_scale = params[0];
        const float l2_eps = params[1];
        const uint q_dim = H * 128u;
        const uint k_dim = 3u * H * 128u;

        const device bfloat16_t* cq_in = (b == 0u) ? cq0 : ((b == 1u) ? cq1 : ((b == 2u) ? cq2 : cq3));
        const device bfloat16_t* ck_in = (b == 0u) ? ck0 : ((b == 1u) ? ck1 : ((b == 2u) ? ck2 : ck3));
        device bfloat16_t* cq_out = (b == 0u) ? cq_out0 : ((b == 1u) ? cq_out1 : ((b == 2u) ? cq_out2 : cq_out3));
        device bfloat16_t* ck_out = (b == 0u) ? ck_out0 : ((b == 1u) ? ck_out1 : ((b == 2u) ? ck_out2 : ck_out3));

        threadgroup float scratch[5];

        {
            const uint c = h * 128u + tid;
            const bfloat16_t h0 = cq_in[size_t(c) * 3u + 0u];
            const bfloat16_t h1 = cq_in[size_t(c) * 3u + 1u];
            const bfloat16_t h2 = cq_in[size_t(c) * 3u + 2u];
            const bfloat16_t x3 = q_raw[size_t(b) * q_dim + c];
            float z = 0.0f;
            z = z + float(q_conv_w[size_t(c) * 4u + 0u]) * float(h0);
            z = z + float(q_conv_w[size_t(c) * 4u + 1u]) * float(h1);
            z = z + float(q_conv_w[size_t(c) * 4u + 2u]) * float(h2);
            z = z + float(q_conv_w[size_t(c) * 4u + 3u]) * float(x3);
            const float qs = nc_gdp_silu(z);
            const float sum_sq = nc_gdp_sum_128(qs * qs, lane, sg, scratch);
            const float inv = metal::precise::rsqrt(sum_sq + l2_eps);
            q_hat[(size_t(b) * H + h) * 128u + tid] = (qs * inv) * q_scale;

            cq_out[size_t(c) * 3u + 0u] = h1;
            cq_out[size_t(c) * 3u + 1u] = h2;
            cq_out[size_t(c) * 3u + 2u] = x3;
        }

        #pragma unroll
        for (uint u = 0u; u < 3u; ++u) {
            const uint hu = (step_major != 0u) ? (u * H + h) : (h * 3u + u);
            const uint c = hu * 128u + tid;
            const bfloat16_t h0 = ck_in[size_t(c) * 3u + 0u];
            const bfloat16_t h1 = ck_in[size_t(c) * 3u + 1u];
            const bfloat16_t h2 = ck_in[size_t(c) * 3u + 2u];
            const bfloat16_t x3 = k_raw[size_t(b) * k_dim + c];
            float z = 0.0f;
            z = z + float(k_conv_w[size_t(c) * 4u + 0u]) * float(h0);
            z = z + float(k_conv_w[size_t(c) * 4u + 1u]) * float(h1);
            z = z + float(k_conv_w[size_t(c) * 4u + 2u]) * float(h2);
            z = z + float(k_conv_w[size_t(c) * 4u + 3u]) * float(x3);
            const float ks = nc_gdp_silu(z);
            const float sum_sq = nc_gdp_sum_128(ks * ks, lane, sg, scratch);
            const float inv = metal::precise::rsqrt(sum_sq + l2_eps);
            k_hat[((size_t(b) * H + h) * 3u + u) * 128u + tid] = ks * inv;

            ck_out[size_t(c) * 3u + 0u] = h1;
            ck_out[size_t(c) * 3u + 1u] = h2;
            ck_out[size_t(c) * 3u + 2u] = x3;
        }
        )metal",
        kGdpMetalHeader);

    // Kernel 2 (12 inputs + 7 outputs = 19 buffers): V conv1d + SiLU + alpha + beta (64-thread TG).
    static const auto prework_v_ab_kernel = vf::metal_kernel(
        "vf_nemochonk_gdp_prework_v_ab_decode_batch_metal",
        {"v_raw", "w_decay", "w_beta",
         "cv0", "cv1", "cv2", "cv3",
         "v_conv_w", "a_log", "dt_bias", "dims", "params"},
        {"v_act", "alpha", "beta",
         "cv_out0", "cv_out1", "cv_out2", "cv_out3"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint h = threadgroup_position_in_grid.x;
        const uint b = threadgroup_position_in_grid.y;
        const uint tid = thread_index_in_threadgroup;

        const uint W = uint(dims[0]);
        const uint H = uint(dims[1]);
        const uint step_major = uint(dims[2]);
        if (h >= H || b >= W || tid >= 64u) return;

        const float beta_scale = params[0];
        const float has_lb = params[1];
        const float lower_bound = params[2];
        const uint v_dim = 3u * H * 64u;
        const uint beta_dim = 3u * H;

        const device bfloat16_t* cv_in = (b == 0u) ? cv0 : ((b == 1u) ? cv1 : ((b == 2u) ? cv2 : cv3));
        device bfloat16_t* cv_out = (b == 0u) ? cv_out0 : ((b == 1u) ? cv_out1 : ((b == 2u) ? cv_out2 : cv_out3));

        #pragma unroll
        for (uint u = 0u; u < 3u; ++u) {
            const uint hu = (step_major != 0u) ? (u * H + h) : (h * 3u + u);
            const uint c = hu * 64u + tid;
            const bfloat16_t h0 = cv_in[size_t(c) * 3u + 0u];
            const bfloat16_t h1 = cv_in[size_t(c) * 3u + 1u];
            const bfloat16_t h2 = cv_in[size_t(c) * 3u + 2u];
            const bfloat16_t x3 = v_raw[size_t(b) * v_dim + c];
            float z = 0.0f;
            z = z + float(v_conv_w[size_t(c) * 4u + 0u]) * float(h0);
            z = z + float(v_conv_w[size_t(c) * 4u + 1u]) * float(h1);
            z = z + float(v_conv_w[size_t(c) * 4u + 2u]) * float(h2);
            z = z + float(v_conv_w[size_t(c) * 4u + 3u]) * float(x3);
            v_act[((size_t(b) * H + h) * 3u + u) * 64u + tid] = nc_gdp_silu(z);

            cv_out[size_t(c) * 3u + 0u] = h1;
            cv_out[size_t(c) * 3u + 1u] = h2;
            cv_out[size_t(c) * 3u + 2u] = x3;
        }

        if (tid == 0u) {
            const float d_raw = float(w_decay[size_t(b) * H + h]);
            const float a_val = metal::precise::exp(float(a_log[h]));
            const float sp = nc_gdp_softplus(d_raw + float(dt_bias[h]));
            float g_h = -a_val * sp;
            if (has_lb > 0.5f) {
                g_h = max(g_h, lower_bound);
            }
            alpha[size_t(b) * H + h] = metal::precise::exp(g_h);

            #pragma unroll
            for (uint u = 0u; u < 3u; ++u) {
                const uint hu = (step_major != 0u) ? (u * H + h) : (h * 3u + u);
                const float b_raw = float(w_beta[size_t(b) * beta_dim + hu]);
                beta[(size_t(b) * H + h) * 3u + u] = beta_scale * nc_gdp_sigmoid(b_raw);
            }
        }
        )metal",
        kGdpMetalHeader);

    // Kernel 3 (13 inputs + 5 outputs = 18 buffers): T=1 3-Householder update + reverse gated RMSNorm.
    static const auto recurrence_batch_kernel = vf::metal_kernel(
        "vf_nemochonk_gdp_recurrence_decode_batch_metal",
        {"q_hat", "k_hat", "v_act", "alpha", "beta", "gate", "o_norm",
         "s_in0", "s_in1", "s_in2", "s_in3", "dims", "eps_buf"},
        {"out", "s_out0", "s_out1", "s_out2", "s_out3"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint h = threadgroup_position_in_grid.x;
        const uint b = threadgroup_position_in_grid.y;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;

        const uint W = uint(dims[0]);
        const uint H = uint(dims[1]);
        if (h >= H || b >= W) return;

        const float norm_eps = eps_buf[0];
        const uint r_base = sg * 8u;
        const uint c_base = lane * 4u;

        const device float* state_in = (b == 0u) ? s_in0 : ((b == 1u) ? s_in1 : ((b == 2u) ? s_in2 : s_in3));
        device float* state_out = (b == 0u) ? s_out0 : ((b == 1u) ? s_out1 : ((b == 2u) ? s_out2 : s_out3));
        const size_t state_head = size_t(h) * (64u * 128u);

        float4 s[8];
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            s[i] = *(const device float4*)(state_in + state_head + size_t(r_base + i) * 128u + c_base);
        }

        threadgroup float tg_yg[64];
        const size_t bh = size_t(b) * H + h;
        const float a_t = alpha[bh];
        const size_t k_step = bh * 3u * 128u;
        const size_t v_step = bh * 3u * 64u;
        const size_t b_step = bh * 3u;
        const size_t gate_head = size_t(b) * (size_t(H) * 64u) + size_t(h) * 64u;

        {
            const float4 k0 = *(const device float4*)(k_hat + k_step + c_base);
            const float b0 = beta[b_step + 0u];
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                s[i] = s[i] * a_t;
                const float4 p = s[i] * k0;
                const float dot = ((p.x + p.y) + p.z) + p.w;
                const float sk = simd_sum(dot);
                const float r0 = v_act[v_step + r_base + i] - sk;
                s[i] = s[i] + (b0 * r0) * k0;
            }
        }
        {
            const float4 k1 = *(const device float4*)(k_hat + k_step + 128u + c_base);
            const float b1 = beta[b_step + 1u];
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const float4 p = s[i] * k1;
                const float dot = ((p.x + p.y) + p.z) + p.w;
                const float sk = simd_sum(dot);
                const float r1 = v_act[v_step + 64u + r_base + i] - sk;
                s[i] = s[i] + (b1 * r1) * k1;
            }
        }
        {
            const float4 k2 = *(const device float4*)(k_hat + k_step + 256u + c_base);
            const float b2 = beta[b_step + 2u];
            const float4 qv = *(const device float4*)(q_hat + bh * 128u + c_base);
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const float4 p = s[i] * k2;
                const float dot = ((p.x + p.y) + p.z) + p.w;
                const float sk = simd_sum(dot);
                const float r2 = v_act[v_step + 128u + r_base + i] - sk;
                s[i] = s[i] + (b2 * r2) * k2;

                const float4 qp = s[i] * qv;
                const float qdot = ((qp.x + qp.y) + qp.z) + qp.w;
                const float y_i = simd_sum(qdot);
                if (lane == 0u) {
                    const float g_val = float(gate[gate_head + r_base + i]);
                    tg_yg[r_base + i] = y_i * nc_gdp_silu(g_val);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float v0 = tg_yg[lane];
            const float v1 = tg_yg[lane + 32u];
            const float sum_sq = simd_sum(v0 * v0 + v1 * v1);
            const float rrms = metal::precise::rsqrt(sum_sq * (1.0f / 64.0f) + norm_eps);
            const size_t w_head = size_t(h) * 64u;
            out[gate_head + lane] = bfloat16_t((v0 * rrms) * float(o_norm[w_head + lane]));
            out[gate_head + lane + 32u] = bfloat16_t((v1 * rrms) * float(o_norm[w_head + lane + 32u]));
        }

        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            *(device float4*)(state_out + state_head + size_t(r_base + i) * 128u + c_base) = s[i];
        }
        )metal",
        kGdpMetalHeader);

    const std::array<int32_t, 3> dims3_host = {
        W, H, cfg.axis_order == HouseholderAxisOrder::StepMajor ? 1 : 0};
    const std::array<float, 2> qk_params_host = {cfg.q_scale, cfg.l2_eps};
    const std::array<float, 3> v_params_host = {
        cfg.beta_scale,
        cfg.decay_lower_bound.has_value() ? 1.0f : 0.0f,
        cfg.decay_lower_bound.value_or(0.0f),
    };
    const std::array<int32_t, 2> rdims_host = {W, H};
    Array dims3(dims3_host.data(), {3}, mx::int32);
    Array qk_params(qk_params_host.data(), {2}, mx::float32);
    Array v_params(v_params_host.data(), {3}, mx::float32);
    Array rdims(rdims_host.data(), {2}, mx::int32);
    Array eps_buf(&cfg.norm_eps, {1}, mx::float32);

    auto cq_shape = [&](int b) { return b < W ? mx::Shape{1, q_dim, 3} : mx::Shape{1}; };
    auto ck_shape = [&](int b) { return b < W ? mx::Shape{1, k_dim, 3} : mx::Shape{1}; };
    auto cv_shape = [&](int b) { return b < W ? mx::Shape{1, v_dim, 3} : mx::Shape{1}; };
    auto st_shape = [&](int b) { return b < W ? mx::Shape{1, H, 64, 128} : mx::Shape{1}; };

    auto qk_outs = prework_qk_kernel(
        {as_bf16(q_raw), as_bf16(k_raw),
         cq_in[0], cq_in[1], cq_in[2], cq_in[3],
         ck_in[0], ck_in[1], ck_in[2], ck_in[3],
         as_bf16(q_conv_w), as_bf16(k_conv_w), dims3, qk_params},
        {{W, 1, H, 128}, {W, 1, H, 3, 128},
         cq_shape(0), cq_shape(1), cq_shape(2), cq_shape(3),
         ck_shape(0), ck_shape(1), ck_shape(2), ck_shape(3)},
        {mx::float32, mx::float32,
         mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::bfloat16,
         mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::bfloat16},
        {H * 128, W, 1}, {128, 1, 1}, {}, std::nullopt, false, {});

    auto v_outs = prework_v_ab_kernel(
        {as_bf16(v_raw), as_bf16(w_decay), as_bf16(w_beta),
         cv_in[0], cv_in[1], cv_in[2], cv_in[3],
         as_bf16(v_conv_w), as_f32(a_log), as_f32(dt_bias), dims3, v_params},
        {{W, 1, H, 3, 64}, {W, 1, H}, {W, 1, H, 3},
         cv_shape(0), cv_shape(1), cv_shape(2), cv_shape(3)},
        {mx::float32, mx::float32, mx::float32,
         mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::bfloat16},
        {H * 64, W, 1}, {64, 1, 1}, {}, std::nullopt, false, {});

    auto rec_outs = recurrence_batch_kernel(
        {qk_outs[0], qk_outs[1], v_outs[0], v_outs[1], v_outs[2],
         as_bf16(gate), as_bf16(o_norm),
         st_in[0], st_in[1], st_in[2], st_in[3], rdims, eps_buf},
        {{W, 1, H * 64}, st_shape(0), st_shape(1), st_shape(2), st_shape(3)},
        {mx::bfloat16, mx::float32, mx::float32, mx::float32, mx::float32},
        {H * 256, W, 1}, {256, 1, 1}, {}, std::nullopt, false, {});

    GdpBatchDecodeOutput res{
        std::move(rec_outs[0]),
        {},
        {},
        {},
        {},
    };
    res.state_out.reserve(static_cast<size_t>(W));
    res.conv_q_out.reserve(static_cast<size_t>(W));
    res.conv_k_out.reserve(static_cast<size_t>(W));
    res.conv_v_out.reserve(static_cast<size_t>(W));
    for (int b = 0; b < W; ++b) {
        res.state_out.push_back(std::move(rec_outs[static_cast<size_t>(1 + b)]));
        res.conv_q_out.push_back(std::move(qk_outs[static_cast<size_t>(2 + b)]));
        res.conv_k_out.push_back(std::move(qk_outs[static_cast<size_t>(6 + b)]));
        res.conv_v_out.push_back(std::move(v_outs[static_cast<size_t>(3 + b)]));
    }
    return res;
}

// Single-kernel pair dispatch for W=2..4 T=1 GDP batch decode from packed [W_total, N_total] input.
// Uses 26 buffers per pair launch, avoids global prework intermediates, and emits standalone lane states.
inline GdpBatchDecodeOutput vf_nemochonk_gdp_decode_batch_fused_t1_metal(
    const Array& fused_in,
    int row_offset,
    std::span<const GdpLaneStatePtrs> lanes,
    const Array& q_conv_w,
    const Array& k_conv_w,
    const Array& v_conv_w,
    const Array& a_log,
    const Array& dt_bias,
    const Array& o_norm,
    const GdpConfig& cfg) {
    const int W = static_cast<int>(lanes.size());
    if (W < 2 || W > 4) {
        throw std::invalid_argument("vf_nemochonk_gdp_decode_batch_fused_t1_metal requires W in 2..4");
    }
    if (cfg.num_heads <= 0 || cfg.head_dim_k != 128 || cfg.head_dim_v != 64 ||
        cfg.num_householder != 3 || cfg.conv_kernel != 4) {
        throw std::invalid_argument("vf_nemochonk_gdp_decode_batch_fused_t1_metal requires H>0, dk=128, dv=64, U=3, K=4");
    }
    const int H = cfg.num_heads;
    const int q_dim = H * 128;
    const int k_dim = 3 * H * 128;
    const int v_dim = 3 * H * 64;
    const int total_in = q_dim + k_dim + v_dim + H + 3 * H + H * 64;
    if (fused_in.ndim() != 2 || row_offset < 0 || row_offset + W > fused_in.shape(0) ||
        fused_in.shape(1) != total_in ||
        q_conv_w.shape() != mx::Shape{q_dim, 4} ||
        k_conv_w.shape() != mx::Shape{k_dim, 4} ||
        v_conv_w.shape() != mx::Shape{v_dim, 4} ||
        a_log.size() != static_cast<size_t>(H) ||
        dt_bias.size() != static_cast<size_t>(H) ||
        o_norm.size() != static_cast<size_t>(H * 64)) {
        throw std::invalid_argument("vf_nemochonk_gdp_decode_batch_fused_t1_metal input shape mismatch");
    }

    auto as_bf16 = [](const Array& a) {
        return mx::contiguous(a.dtype() == mx::bfloat16 ? a : mx::astype(a, mx::bfloat16));
    };
    auto as_f32 = [](const Array& a) {
        return mx::contiguous(a.dtype() == mx::float32 ? a : mx::astype(a, mx::float32));
    };

    for (int b = 0; b < W; ++b) {
        const auto& ln = lanes[static_cast<size_t>(b)];
        if (!ln.conv_q || !ln.conv_k || !ln.conv_v || !ln.state) {
            throw std::invalid_argument("vf_nemochonk_gdp_decode_batch_fused_t1_metal null lane state pointer");
        }
        if (ln.conv_q->shape() != mx::Shape{1, q_dim, 3} ||
            ln.conv_k->shape() != mx::Shape{1, k_dim, 3} ||
            ln.conv_v->shape() != mx::Shape{1, v_dim, 3} ||
            ln.state->shape() != mx::Shape{1, H, 64, 128}) {
            throw std::invalid_argument("vf_nemochonk_gdp_decode_batch_fused_t1_metal lane state shape mismatch");
        }
    }

    static const auto pair_kernel = vf::metal_kernel(
        "vf_nemochonk_gdp_decode_pair_fused_t1_metal",
        {"fused_in", "cq0", "cq1", "ck0", "ck1", "cv0", "cv1", "s0", "s1",
         "q_conv_w", "k_conv_w", "v_conv_w", "a_log", "dt_bias", "o_norm", "dims", "params"},
        {"out", "so0", "so1", "cqo0", "cqo1", "cko0", "cko1", "cvo0", "cvo1"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint h = threadgroup_position_in_grid.x;
        const uint b = threadgroup_position_in_grid.y;
        const uint tid = thread_index_in_threadgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint H = uint(dims[0]);
        const uint step_major = uint(dims[1]);
        const uint row_offset = uint(dims[2]);
        const uint n_total = uint(dims[3]);
        if (h >= H || b >= 2u) return;

        const float q_scale = params[0];
        const float l2_eps = params[1];
        const float beta_scale = params[2];
        const float has_lb = params[3];
        const float lower_bound = params[4];
        const float norm_eps = params[5];

        const uint q_dim = H * 128u;
        const uint k_dim = 3u * H * 128u;
        const uint v_dim = 3u * H * 64u;
        const uint off_k = q_dim;
        const uint off_v = off_k + k_dim;
        const uint off_decay = off_v + v_dim;
        const uint off_beta = off_decay + H;
        const uint off_gate = off_beta + 3u * H;

        const device bfloat16_t* row_in = fused_in + size_t(row_offset + b) * size_t(n_total);
        const device bfloat16_t* cq_in = (b == 0u) ? cq0 : cq1;
        const device bfloat16_t* ck_in = (b == 0u) ? ck0 : ck1;
        const device bfloat16_t* cv_in = (b == 0u) ? cv0 : cv1;
        const device float* state_in = (b == 0u) ? s0 : s1;
        device bfloat16_t* cq_out = (b == 0u) ? cqo0 : cqo1;
        device bfloat16_t* ck_out = (b == 0u) ? cko0 : cko1;
        device bfloat16_t* cv_out = (b == 0u) ? cvo0 : cvo1;
        device float* state_out = (b == 0u) ? so0 : so1;

        threadgroup float scratch[5];
        threadgroup float tg_q[128];
        threadgroup float tg_k[384];
        threadgroup float tg_v[192];
        threadgroup float tg_ab[4];
        threadgroup float tg_yg[64];

        {
            float qs = 0.0f;
            if (tid < 128u) {
                const uint c = h * 128u + tid;
                const bfloat16_t h0 = cq_in[size_t(c) * 3u + 0u];
                const bfloat16_t h1 = cq_in[size_t(c) * 3u + 1u];
                const bfloat16_t h2 = cq_in[size_t(c) * 3u + 2u];
                const bfloat16_t x3 = row_in[c];
                float z = 0.0f;
                z = z + float(q_conv_w[size_t(c) * 4u + 0u]) * float(h0);
                z = z + float(q_conv_w[size_t(c) * 4u + 1u]) * float(h1);
                z = z + float(q_conv_w[size_t(c) * 4u + 2u]) * float(h2);
                z = z + float(q_conv_w[size_t(c) * 4u + 3u]) * float(x3);
                qs = nc_gdp_silu(z);
                cq_out[size_t(c) * 3u + 0u] = h1;
                cq_out[size_t(c) * 3u + 1u] = h2;
                cq_out[size_t(c) * 3u + 2u] = x3;
            }
            const float sg_sum = simd_sum(qs * qs);
            if (tid < 128u && lane == 0u) scratch[sg] = sg_sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float t = (lane < 4u) ? scratch[lane] : 0.0f;
                t = simd_sum(t);
                if (lane == 0u) scratch[4] = t;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 128u) {
                tg_q[tid] = (qs * metal::precise::rsqrt(scratch[4] + l2_eps)) * q_scale;
            }
        }
        #pragma unroll
        for (uint u = 0u; u < 3u; ++u) {
            float ks = 0.0f;
            if (tid < 128u) {
                const uint hu = (step_major != 0u) ? (u * H + h) : (h * 3u + u);
                const uint c = hu * 128u + tid;
                const bfloat16_t h0 = ck_in[size_t(c) * 3u + 0u];
                const bfloat16_t h1 = ck_in[size_t(c) * 3u + 1u];
                const bfloat16_t h2 = ck_in[size_t(c) * 3u + 2u];
                const bfloat16_t x3 = row_in[off_k + c];
                float z = 0.0f;
                z = z + float(k_conv_w[size_t(c) * 4u + 0u]) * float(h0);
                z = z + float(k_conv_w[size_t(c) * 4u + 1u]) * float(h1);
                z = z + float(k_conv_w[size_t(c) * 4u + 2u]) * float(h2);
                z = z + float(k_conv_w[size_t(c) * 4u + 3u]) * float(x3);
                ks = nc_gdp_silu(z);
                ck_out[size_t(c) * 3u + 0u] = h1;
                ck_out[size_t(c) * 3u + 1u] = h2;
                ck_out[size_t(c) * 3u + 2u] = x3;
            }
            const float sg_sum = simd_sum(ks * ks);
            if (tid < 128u && lane == 0u) scratch[sg] = sg_sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float t = (lane < 4u) ? scratch[lane] : 0.0f;
                t = simd_sum(t);
                if (lane == 0u) scratch[4] = t;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 128u) {
                tg_k[u * 128u + tid] = ks * metal::precise::rsqrt(scratch[4] + l2_eps);
            }
        }
        if (tid >= 128u && tid < 192u) {
            const uint vi = tid - 128u;
            #pragma unroll
            for (uint u = 0u; u < 3u; ++u) {
                const uint hu = (step_major != 0u) ? (u * H + h) : (h * 3u + u);
                const uint c = hu * 64u + vi;
                const bfloat16_t h0 = cv_in[size_t(c) * 3u + 0u];
                const bfloat16_t h1 = cv_in[size_t(c) * 3u + 1u];
                const bfloat16_t h2 = cv_in[size_t(c) * 3u + 2u];
                const bfloat16_t x3 = row_in[off_v + c];
                float z = 0.0f;
                z = z + float(v_conv_w[size_t(c) * 4u + 0u]) * float(h0);
                z = z + float(v_conv_w[size_t(c) * 4u + 1u]) * float(h1);
                z = z + float(v_conv_w[size_t(c) * 4u + 2u]) * float(h2);
                z = z + float(v_conv_w[size_t(c) * 4u + 3u]) * float(x3);
                tg_v[u * 64u + vi] = nc_gdp_silu(z);
                cv_out[size_t(c) * 3u + 0u] = h1;
                cv_out[size_t(c) * 3u + 1u] = h2;
                cv_out[size_t(c) * 3u + 2u] = x3;
            }
        }
        if (tid == 192u) {
            const float d_raw = float(row_in[off_decay + h]);
            const float a_val = metal::precise::exp(float(a_log[h]));
            const float sp = nc_gdp_softplus(d_raw + float(dt_bias[h]));
            float g_h = -a_val * sp;
            if (has_lb > 0.5f) {
                g_h = max(g_h, lower_bound);
            }
            tg_ab[0] = metal::precise::exp(g_h);
            #pragma unroll
            for (uint u = 0u; u < 3u; ++u) {
                const uint hu = (step_major != 0u) ? (u * H + h) : (h * 3u + u);
                tg_ab[1u + u] = beta_scale * nc_gdp_sigmoid(float(row_in[off_beta + hu]));
            }
        }

        const uint r_base = sg * 8u;
        const uint c_base = lane * 4u;
        const size_t state_head = size_t(h) * (64u * 128u);
        float4 s[8];
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            s[i] = *(const device float4*)(state_in + state_head + size_t(r_base + i) * 128u + c_base);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float a_t = tg_ab[0];
        const float b0 = tg_ab[1];
        const float b1 = tg_ab[2];
        const float b2 = tg_ab[3];
        {
            const float4 k0 = float4(tg_k[c_base], tg_k[c_base + 1u], tg_k[c_base + 2u], tg_k[c_base + 3u]);
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                s[i] = s[i] * a_t;
                const float4 p = s[i] * k0;
                const float sk = simd_sum(((p.x + p.y) + p.z) + p.w);
                s[i] = s[i] + (b0 * (tg_v[r_base + i] - sk)) * k0;
            }
        }
        {
            const float4 k1 = float4(tg_k[128u + c_base], tg_k[128u + c_base + 1u],
                                     tg_k[128u + c_base + 2u], tg_k[128u + c_base + 3u]);
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const float4 p = s[i] * k1;
                const float sk = simd_sum(((p.x + p.y) + p.z) + p.w);
                s[i] = s[i] + (b1 * (tg_v[64u + r_base + i] - sk)) * k1;
            }
        }
        {
            const float4 k2 = float4(tg_k[256u + c_base], tg_k[256u + c_base + 1u],
                                     tg_k[256u + c_base + 2u], tg_k[256u + c_base + 3u]);
            const float4 qv = float4(tg_q[c_base], tg_q[c_base + 1u], tg_q[c_base + 2u], tg_q[c_base + 3u]);
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const float4 p = s[i] * k2;
                const float sk = simd_sum(((p.x + p.y) + p.z) + p.w);
                s[i] = s[i] + (b2 * (tg_v[128u + r_base + i] - sk)) * k2;
                const float4 qp = s[i] * qv;
                const float y_i = simd_sum(((qp.x + qp.y) + qp.z) + qp.w);
                if (lane == 0u) {
                    const float g_val = float(row_in[off_gate + size_t(h) * 64u + r_base + i]);
                    tg_yg[r_base + i] = y_i * nc_gdp_silu(g_val);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float v0 = tg_yg[lane];
            const float v1 = tg_yg[lane + 32u];
            const float sum_sq = simd_sum(v0 * v0 + v1 * v1);
            const float rrms = metal::precise::rsqrt(sum_sq * (1.0f / 64.0f) + norm_eps);
            const size_t w_head = size_t(h) * 64u;
            const size_t out_head = size_t(b) * (size_t(H) * 64u) + w_head;
            out[out_head + lane] = bfloat16_t((v0 * rrms) * float(o_norm[w_head + lane]));
            out[out_head + lane + 32u] = bfloat16_t((v1 * rrms) * float(o_norm[w_head + lane + 32u]));
        }
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            *(device float4*)(state_out + state_head + size_t(r_base + i) * 128u + c_base) = s[i];
        }
        )metal",
        kGdpMetalHeader);

    Array fused_c = as_bf16(fused_in);
    Array qcw_c = as_bf16(q_conv_w);
    Array kcw_c = as_bf16(k_conv_w);
    Array vcw_c = as_bf16(v_conv_w);
    Array alog_c = as_f32(a_log);
    Array dtb_c = as_f32(dt_bias);
    Array onw_c = as_bf16(o_norm);
    const std::array<float, 6> params_host = {
        cfg.q_scale, cfg.l2_eps, cfg.beta_scale,
        cfg.decay_lower_bound.has_value() ? 1.0f : 0.0f,
        cfg.decay_lower_bound.value_or(0.0f), cfg.norm_eps};
    Array params_arr(params_host.data(), {6}, mx::float32);

    auto launch_pair = [&](int local_off) {
        const auto& l0 = lanes[static_cast<size_t>(local_off)];
        const auto& l1 = lanes[static_cast<size_t>(local_off + 1)];
        const std::array<int32_t, 4> dims_host = {
            H, cfg.axis_order == HouseholderAxisOrder::StepMajor ? 1 : 0,
            row_offset + local_off, total_in};
        return pair_kernel(
            {fused_c,
             as_bf16(*l0.conv_q), as_bf16(*l1.conv_q),
             as_bf16(*l0.conv_k), as_bf16(*l1.conv_k),
             as_bf16(*l0.conv_v), as_bf16(*l1.conv_v),
             as_f32(*l0.state), as_f32(*l1.state),
             qcw_c, kcw_c, vcw_c, alog_c, dtb_c, onw_c,
             Array(dims_host.data(), {4}, mx::int32), params_arr},
            {{2, 1, H * 64},
             {1, H, 64, 128}, {1, H, 64, 128},
             {1, q_dim, 3}, {1, q_dim, 3},
             {1, k_dim, 3}, {1, k_dim, 3},
             {1, v_dim, 3}, {1, v_dim, 3}},
            {mx::bfloat16,
             mx::float32, mx::float32,
             mx::bfloat16, mx::bfloat16,
             mx::bfloat16, mx::bfloat16,
             mx::bfloat16, mx::bfloat16},
            {H * 256, 2, 1}, {256, 1, 1}, {}, std::nullopt, false, {});
    };

    GdpBatchDecodeOutput res{Array(0.0f), {}, {}, {}, {}};
    res.state_out.reserve(static_cast<size_t>(W));
    res.conv_q_out.reserve(static_cast<size_t>(W));
    res.conv_k_out.reserve(static_cast<size_t>(W));
    res.conv_v_out.reserve(static_cast<size_t>(W));

    auto p0 = launch_pair(0);
    res.state_out.push_back(std::move(p0[1]));
    res.state_out.push_back(std::move(p0[2]));
    res.conv_q_out.push_back(std::move(p0[3]));
    res.conv_q_out.push_back(std::move(p0[4]));
    res.conv_k_out.push_back(std::move(p0[5]));
    res.conv_k_out.push_back(std::move(p0[6]));
    res.conv_v_out.push_back(std::move(p0[7]));
    res.conv_v_out.push_back(std::move(p0[8]));

    if (W == 2) {
        res.out = std::move(p0[0]);
        return res;
    }
    if (W == 3) {
        const auto& l2 = lanes[2];
        Array row2 = mx::contiguous(mx::slice(fused_c, {row_offset + 2, 0}, {row_offset + 3, total_in}));
        auto s2 = vf_nemochonk_gdp_decode_fused_t1_metal(
            row2, *l2.conv_q, *l2.conv_k, *l2.conv_v, *l2.state,
            qcw_c, kcw_c, vcw_c, alog_c, dtb_c, onw_c, cfg);
        res.out = mx::concatenate({std::move(p0[0]), std::move(s2.out)}, 0);
        res.state_out.push_back(std::move(s2.state_out));
        res.conv_q_out.push_back(std::move(s2.conv_q_out));
        res.conv_k_out.push_back(std::move(s2.conv_k_out));
        res.conv_v_out.push_back(std::move(s2.conv_v_out));
        return res;
    }

    auto p1 = launch_pair(2);
    res.out = mx::concatenate({std::move(p0[0]), std::move(p1[0])}, 0);
    res.state_out.push_back(std::move(p1[1]));
    res.state_out.push_back(std::move(p1[2]));
    res.conv_q_out.push_back(std::move(p1[3]));
    res.conv_q_out.push_back(std::move(p1[4]));
    res.conv_k_out.push_back(std::move(p1[5]));
    res.conv_k_out.push_back(std::move(p1[6]));
    res.conv_v_out.push_back(std::move(p1[7]));
    res.conv_v_out.push_back(std::move(p1[8]));
    return res;
}

inline float host_sigmoid(float z) {
    const float tail = 1.0f / (1.0f + std::exp(std::fabs(z)));
    return (z < 0.0f) ? tail : (1.0f - tail);
}

inline float host_silu(float z) {
    return z * host_sigmoid(z);
}

inline float host_softplus(float z) {
    return (z > 20.0f) ? z : std::log(1.0f + std::exp(z));
}

// Standalone reverse-order Mamba-2 gated RMSNorm_64 GPU reference kernel.
inline Array gdp_reverse_gate_rmsnorm_gpu_ref(
    const Array& y,      // [B, T, H, 64] FP32
    const Array& gate,   // [B, T, H * 64] BF16
    const Array& o_norm, // [H * 64] BF16
    float norm_eps) {
    const int B = y.shape(0);
    const int T = y.shape(1);
    const int H = y.shape(2);

    static const auto kernel = vf::metal_kernel(
        "vf_nemochonk_gdp_reverse_gate_rmsnorm_ref",
        {"y", "gate", "o_norm", "dims", "eps_buf"},
        {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint h = threadgroup_position_in_grid.x;
        const uint bt = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        const uint B = uint(dims[0]);
        const uint T = uint(dims[1]);
        const uint H = uint(dims[2]);
        if (h >= H || bt >= B * T) return;

        const size_t y_head = (size_t(bt) * H + h) * 64u;
        const size_t g_head = size_t(bt) * (size_t(H) * 64u) + size_t(h) * 64u;
        const size_t w_head = size_t(h) * 64u;

        const float v0 = y[y_head + lane] * nc_gdp_silu(float(gate[g_head + lane]));
        const float v1 = y[y_head + lane + 32u] * nc_gdp_silu(float(gate[g_head + lane + 32u]));
        const float sum_sq = simd_sum(v0 * v0 + v1 * v1);
        const float rrms = metal::precise::rsqrt(sum_sq * (1.0f / 64.0f) + eps_buf[0]);
        out[g_head + lane] = bfloat16_t((v0 * rrms) * float(o_norm[w_head + lane]));
        out[g_head + lane + 32u] = bfloat16_t((v1 * rrms) * float(o_norm[w_head + lane + 32u]));
        )metal",
        kGdpMetalHeader);

    const std::array<int32_t, 3> dims_host = {B, T, H};
    Array dims(dims_host.data(), {3}, mx::int32);
    Array eps_buf(&norm_eps, {1}, mx::float32);
    return kernel(
        {mx::contiguous(mx::astype(y, mx::float32)),
         mx::contiguous(gate.dtype() == mx::bfloat16 ? gate : mx::astype(gate, mx::bfloat16)),
         mx::contiguous(o_norm.dtype() == mx::bfloat16 ? o_norm : mx::astype(o_norm, mx::bfloat16)),
         dims, eps_buf},
        {{B, T, H * 64}}, {mx::bfloat16},
        {H * 32, B * T, 1}, {32, 1, 1}, {}, std::nullopt, false, {})[0];
}

// Unfused step-by-step GPU reference (1 token per dispatch + separate gated RMSNorm)
// to verify 0-ULP fusion parity across multi-step chunks.
inline GdpOutput gdp_unfused_step_gpu_ref(
    const Array& q_raw,
    const Array& k_raw,
    const Array& v_raw,
    const Array& w_decay,
    const Array& w_beta,
    const Array& gate,
    const Array& conv_q_in,
    const Array& conv_k_in,
    const Array& conv_v_in,
    const Array& state_in,
    const Array& q_conv_w,
    const Array& k_conv_w,
    const Array& v_conv_w,
    const Array& a_log,
    const Array& dt_bias,
    const Array& o_norm,
    const GdpConfig& cfg) {
    const int B = q_raw.shape(0);
    const int T = q_raw.shape(1);
    const int H = cfg.num_heads;

    static const auto step_kernel = vf::metal_kernel(
        "vf_nemochonk_gdp_single_step_ref",
        {"q_hat", "k_hat", "v_act", "alpha", "beta", "state_in", "dims"},
        {"y_out", "state_out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint h = threadgroup_position_in_grid.x;
        const uint b = threadgroup_position_in_grid.y;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint B = uint(dims[0]);
        const uint H = uint(dims[1]);
        if (h >= H || b >= B) return;

        const uint r_base = sg * 8u;
        const uint c_base = lane * 4u;
        const size_t state_head = (size_t(b) * H + h) * (64u * 128u);
        const size_t bh = size_t(b) * H + h;
        const float a_t = alpha[bh];

        float4 s[8];
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            s[i] = *(const device float4*)(state_in + state_head + size_t(r_base + i) * 128u + c_base);
        }

        const float4 k0 = *(const device float4*)(k_hat + bh * 3u * 128u + c_base);
        const float b0 = beta[bh * 3u + 0u];
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            s[i] = s[i] * a_t;
            const float4 p = s[i] * k0;
            const float sk = simd_sum(((p.x + p.y) + p.z) + p.w);
            s[i] = s[i] + (b0 * (v_act[bh * 3u * 64u + r_base + i] - sk)) * k0;
        }

        const float4 k1 = *(const device float4*)(k_hat + bh * 3u * 128u + 128u + c_base);
        const float b1 = beta[bh * 3u + 1u];
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const float4 p = s[i] * k1;
            const float sk = simd_sum(((p.x + p.y) + p.z) + p.w);
            s[i] = s[i] + (b1 * (v_act[bh * 3u * 64u + 64u + r_base + i] - sk)) * k1;
        }

        const float4 k2 = *(const device float4*)(k_hat + bh * 3u * 128u + 256u + c_base);
        const float b2 = beta[bh * 3u + 2u];
        const float4 qv = *(const device float4*)(q_hat + bh * 128u + c_base);
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const float4 p = s[i] * k2;
            const float sk = simd_sum(((p.x + p.y) + p.z) + p.w);
            s[i] = s[i] + (b2 * (v_act[bh * 3u * 64u + 128u + r_base + i] - sk)) * k2;
            const float4 qp = s[i] * qv;
            const float yi = simd_sum(((qp.x + qp.y) + qp.z) + qp.w);
            if (lane == 0u) y_out[bh * 64u + r_base + i] = yi;
            *(device float4*)(state_out + state_head + size_t(r_base + i) * 128u + c_base) = s[i];
        }
        )metal");

    auto slice_t = [](const Array& a, int t) {
        return mx::contiguous(mx::slice(a, {0, t, 0}, {a.shape(0), t + 1, a.shape(2)}));
    };

    Array st = mx::contiguous(mx::astype(state_in, mx::float32));
    Array cq = conv_q_in;
    Array ck = conv_k_in;
    Array cv = conv_v_in;
    std::vector<Array> ys;
    ys.reserve(static_cast<size_t>(T));
    const std::array<int32_t, 2> dims_host = {B, H};
    Array dims(dims_host.data(), {2}, mx::int32);

    for (int t = 0; t < T; ++t) {
        auto pre = vf_nemochonk_gdp_prework_metal(
            slice_t(q_raw, t), slice_t(k_raw, t), slice_t(v_raw, t),
            slice_t(w_decay, t), slice_t(w_beta, t),
            cq, ck, cv, q_conv_w, k_conv_w, v_conv_w, a_log, dt_bias, cfg);
        auto step = step_kernel(
            {mx::reshape(pre.q_hat, {B, H, 128}),
             mx::reshape(pre.k_hat, {B, H, 3, 128}),
             mx::reshape(pre.v_act, {B, H, 3, 64}),
             mx::reshape(pre.alpha, {B, H}),
             mx::reshape(pre.beta, {B, H, 3}),
             st, dims},
            {{B, 1, H, 64}, {B, H, 64, 128}},
            {mx::float32, mx::float32},
            {H * 256, B, 1}, {256, 1, 1}, {}, std::nullopt, false, {});
        ys.push_back(step[0]);
        st = step[1];
        cq = pre.conv_q_out;
        ck = pre.conv_k_out;
        cv = pre.conv_v_out;
    }

    Array y_all = (ys.size() == 1) ? std::move(ys[0]) : mx::concatenate(std::move(ys), 1);
    Array out = gdp_reverse_gate_rmsnorm_gpu_ref(y_all, gate, o_norm, cfg.norm_eps);
    return {std::move(out), std::move(st), std::move(cq), std::move(ck), std::move(cv)};
}

// Explicit step-by-step FP32 reference for GDP (supports both reverse Mamba-2 gating
// and standard forward gating for counter-proof tests).
inline GdpOutput gdp_reference_fp32(
    const Array& q_raw,
    const Array& k_raw,
    const Array& v_raw,
    const Array& w_decay,
    const Array& w_beta,
    const Array& gate,
    const Array& conv_q_in,
    const Array& conv_k_in,
    const Array& conv_v_in,
    const Array& state_in,
    const Array& q_conv_w,
    const Array& k_conv_w,
    const Array& v_conv_w,
    const Array& a_log,
    const Array& dt_bias,
    const Array& o_norm,
    const GdpConfig& cfg,
    bool reverse_gate) {
    auto eval_bf16 = [](const Array& a) {
        Array c = mx::contiguous(a.dtype() == mx::bfloat16 ? a : mx::astype(a, mx::bfloat16));
        mx::eval(c);
        return c;
    };
    auto eval_f32 = [](const Array& a) {
        Array c = mx::contiguous(a.dtype() == mx::float32 ? a : mx::astype(a, mx::float32));
        mx::eval(c);
        return c;
    };

    Array qr = eval_bf16(q_raw);
    Array kr = eval_bf16(k_raw);
    Array vr = eval_bf16(v_raw);
    Array wd = eval_bf16(w_decay);
    Array wb = eval_bf16(w_beta);
    Array gt = eval_bf16(gate);
    Array cqi = eval_bf16(conv_q_in);
    Array cki = eval_bf16(conv_k_in);
    Array cvi = eval_bf16(conv_v_in);
    Array si = eval_f32(state_in);
    Array qcw = eval_bf16(q_conv_w);
    Array kcw = eval_bf16(k_conv_w);
    Array vcw = eval_bf16(v_conv_w);
    Array al = eval_f32(a_log);
    Array dtb = eval_f32(dt_bias);
    Array onw = eval_bf16(o_norm);

    const int B = qr.shape(0);
    const int T = qr.shape(1);
    const int H = cfg.num_heads;
    const int dk = cfg.head_dim_k;
    const int dv = cfg.head_dim_v;
    const int q_dim = H * dk;
    const int k_dim = 3 * H * dk;
    const int v_dim = 3 * H * dv;
    const int beta_dim = 3 * H;
    const bool step_major = (cfg.axis_order == HouseholderAxisOrder::StepMajor);

    const auto* qr_p = qr.data<mx::bfloat16_t>();
    const auto* kr_p = kr.data<mx::bfloat16_t>();
    const auto* vr_p = vr.data<mx::bfloat16_t>();
    const auto* wd_p = wd.data<mx::bfloat16_t>();
    const auto* wb_p = wb.data<mx::bfloat16_t>();
    const auto* gt_p = gt.data<mx::bfloat16_t>();
    const auto* cqi_p = cqi.data<mx::bfloat16_t>();
    const auto* cki_p = cki.data<mx::bfloat16_t>();
    const auto* cvi_p = cvi.data<mx::bfloat16_t>();
    const float* si_p = si.data<float>();
    const auto* qcw_p = qcw.data<mx::bfloat16_t>();
    const auto* kcw_p = kcw.data<mx::bfloat16_t>();
    const auto* vcw_p = vcw.data<mx::bfloat16_t>();
    const float* al_p = al.data<float>();
    const float* dtb_p = dtb.data<float>();
    const auto* onw_p = onw.data<mx::bfloat16_t>();

    std::vector<mx::bfloat16_t> out_h(static_cast<size_t>(B) * T * H * dv);
    std::vector<float> state_h(si_p, si_p + static_cast<size_t>(B) * H * dv * dk);
    std::vector<mx::bfloat16_t> cq_out(static_cast<size_t>(B) * q_dim * 3u);
    std::vector<mx::bfloat16_t> ck_out(static_cast<size_t>(B) * k_dim * 3u);
    std::vector<mx::bfloat16_t> cv_out(static_cast<size_t>(B) * v_dim * 3u);

    auto tree_sum_32 = [](const float vals[32]) -> float {
        float tmp[32];
        for (int i = 0; i < 32; ++i) tmp[i] = vals[i];
        for (int step = 1; step < 32; step <<= 1) {
            for (int i = 0; i < 32; i += step * 2) {
                tmp[i] = tmp[i] + tmp[i + step];
            }
        }
        return tmp[0];
    };

    auto dot128 = [&](const float* a, const float* b) -> float {
        float lane_sums[32];
        for (int lane = 0; lane < 32; ++lane) {
            const int c = lane * 4;
            const float p0 = a[c + 0] * b[c + 0];
            const float p1 = a[c + 1] * b[c + 1];
            const float p2 = a[c + 2] * b[c + 2];
            const float p3 = a[c + 3] * b[c + 3];
            lane_sums[lane] = ((p0 + p1) + p2) + p3;
        }
        return tree_sum_32(lane_sums);
    };

    std::vector<float> q_vec(static_cast<size_t>(dk));
    std::vector<float> k_vec(static_cast<size_t>(3 * dk));
    std::vector<float> v_vec(static_cast<size_t>(3 * dv));
    std::vector<float> y_vec(static_cast<size_t>(dv));
    std::vector<float> yg_vec(static_cast<size_t>(dv));

    for (int b = 0; b < B; ++b) {
        // Update rolling conv states.
        for (int c = 0; c < q_dim; ++c) {
            for (int s = 0; s < 3; ++s) {
                const int pos = T - 3 + s;
                cq_out[(static_cast<size_t>(b) * q_dim + c) * 3u + s] = (pos < 0)
                    ? cqi_p[(static_cast<size_t>(b) * q_dim + c) * 3u + (pos + 3)]
                    : qr_p[(static_cast<size_t>(b) * T + pos) * q_dim + c];
            }
        }
        for (int c = 0; c < k_dim; ++c) {
            for (int s = 0; s < 3; ++s) {
                const int pos = T - 3 + s;
                ck_out[(static_cast<size_t>(b) * k_dim + c) * 3u + s] = (pos < 0)
                    ? cki_p[(static_cast<size_t>(b) * k_dim + c) * 3u + (pos + 3)]
                    : kr_p[(static_cast<size_t>(b) * T + pos) * k_dim + c];
            }
        }
        for (int c = 0; c < v_dim; ++c) {
            for (int s = 0; s < 3; ++s) {
                const int pos = T - 3 + s;
                cv_out[(static_cast<size_t>(b) * v_dim + c) * 3u + s] = (pos < 0)
                    ? cvi_p[(static_cast<size_t>(b) * v_dim + c) * 3u + (pos + 3)]
                    : vr_p[(static_cast<size_t>(b) * T + pos) * v_dim + c];
            }
        }

        for (int h = 0; h < H; ++h) {
            float* s_head = state_h.data() + (static_cast<size_t>(b) * H + h) * (dv * dk);
            for (int t = 0; t < T; ++t) {
                // Q conv1d + SiLU + L2 norm.
                float q_sg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int sg = 0; sg < 4; ++sg) {
                    float lanes[32];
                    for (int lane = 0; lane < 32; ++lane) {
                        const int j = sg * 32 + lane;
                        const int c = h * dk + j;
                        float z = 0.0f;
                        for (int m = 0; m < 4; ++m) {
                            const int pos = t - 3 + m;
                            const float xv = (pos < 0)
                                ? static_cast<float>(cqi_p[(static_cast<size_t>(b) * q_dim + c) * 3u + (pos + 3)])
                                : static_cast<float>(qr_p[(static_cast<size_t>(b) * T + pos) * q_dim + c]);
                            z = z + static_cast<float>(qcw_p[static_cast<size_t>(c) * 4u + m]) * xv;
                        }
                        const float qs = host_silu(z);
                        q_vec[static_cast<size_t>(j)] = qs;
                        lanes[lane] = qs * qs;
                    }
                    q_sg[sg] = tree_sum_32(lanes);
                }
                const float q_sum_sq = (q_sg[0] + q_sg[1]) + (q_sg[2] + q_sg[3]);
                const float q_inv = 1.0f / std::sqrt(q_sum_sq + cfg.l2_eps);
                for (int j = 0; j < dk; ++j) {
                    q_vec[static_cast<size_t>(j)] = (q_vec[static_cast<size_t>(j)] * q_inv) * cfg.q_scale;
                }

                // K conv1d + SiLU + unit L2 norm for u = 0..2.
                for (int u = 0; u < 3; ++u) {
                    const int hu = step_major ? (u * H + h) : (h * 3 + u);
                    float k_sg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int sg = 0; sg < 4; ++sg) {
                        float lanes[32];
                        for (int lane = 0; lane < 32; ++lane) {
                            const int j = sg * 32 + lane;
                            const int c = hu * dk + j;
                            float z = 0.0f;
                            for (int m = 0; m < 4; ++m) {
                                const int pos = t - 3 + m;
                                const float xv = (pos < 0)
                                    ? static_cast<float>(cki_p[(static_cast<size_t>(b) * k_dim + c) * 3u + (pos + 3)])
                                    : static_cast<float>(kr_p[(static_cast<size_t>(b) * T + pos) * k_dim + c]);
                                z = z + static_cast<float>(kcw_p[static_cast<size_t>(c) * 4u + m]) * xv;
                            }
                            const float ks = host_silu(z);
                            k_vec[static_cast<size_t>(u * dk + j)] = ks;
                            lanes[lane] = ks * ks;
                        }
                        k_sg[sg] = tree_sum_32(lanes);
                    }
                    const float k_sum_sq = (k_sg[0] + k_sg[1]) + (k_sg[2] + k_sg[3]);
                    const float k_inv = 1.0f / std::sqrt(k_sum_sq + cfg.l2_eps);
                    for (int j = 0; j < dk; ++j) {
                        k_vec[static_cast<size_t>(u * dk + j)] *= k_inv;
                    }
                }

                // V conv1d + SiLU for u = 0..2.
                for (int u = 0; u < 3; ++u) {
                    const int hu = step_major ? (u * H + h) : (h * 3 + u);
                    for (int i = 0; i < dv; ++i) {
                        const int c = hu * dv + i;
                        float z = 0.0f;
                        for (int m = 0; m < 4; ++m) {
                            const int pos = t - 3 + m;
                            const float xv = (pos < 0)
                                ? static_cast<float>(cvi_p[(static_cast<size_t>(b) * v_dim + c) * 3u + (pos + 3)])
                                : static_cast<float>(vr_p[(static_cast<size_t>(b) * T + pos) * v_dim + c]);
                            z = z + static_cast<float>(vcw_p[static_cast<size_t>(c) * 4u + m]) * xv;
                        }
                        v_vec[static_cast<size_t>(u * dv + i)] = host_silu(z);
                    }
                }

                // Decay alpha (u = 0 only) and beta (u = 0..2).
                const float d_raw = static_cast<float>(wd_p[(static_cast<size_t>(b) * T + t) * H + h]);
                float g_h = -std::exp(al_p[h]) * host_softplus(d_raw + dtb_p[h]);
                if (cfg.decay_lower_bound.has_value()) {
                    g_h = std::max(g_h, *cfg.decay_lower_bound);
                }
                const float alpha_h = std::exp(g_h);

                float beta_h[3];
                for (int u = 0; u < 3; ++u) {
                    const int hu = step_major ? (u * H + h) : (h * 3 + u);
                    const float b_raw = static_cast<float>(wb_p[(static_cast<size_t>(b) * T + t) * beta_dim + hu]);
                    beta_h[u] = cfg.beta_scale * host_sigmoid(b_raw);
                }

                // 3-Householder state transition.
                for (int u = 0; u < 3; ++u) {
                    const float* ku = k_vec.data() + u * dk;
                    const float* vu = v_vec.data() + u * dv;
                    const float bu = beta_h[u];
                    for (int i = 0; i < dv; ++i) {
                        float* row = s_head + i * dk;
                        if (u == 0) {
                            for (int j = 0; j < dk; ++j) row[j] *= alpha_h;
                        }
                        const float sk = dot128(row, ku);
                        const float ru = vu[i] - sk;
                        const float scale = bu * ru;
                        for (int j = 0; j < dk; ++j) {
                            row[j] = row[j] + scale * ku[j];
                        }
                    }
                }

                // Query readout after u = 2.
                for (int i = 0; i < dv; ++i) {
                    y_vec[static_cast<size_t>(i)] = dot128(s_head + i * dk, q_vec.data());
                }

                const size_t gate_head = (static_cast<size_t>(b) * T + t) * (static_cast<size_t>(H) * dv) +
                                         static_cast<size_t>(h) * dv;
                const size_t w_head = static_cast<size_t>(h) * dv;

                if (reverse_gate) {
                    // Reverse Mamba-2 order: RMSNorm_64(y * SiLU(gate)) * o_norm.
                    float sq_lanes[32];
                    for (int i = 0; i < dv; ++i) {
                        const float g_val = static_cast<float>(gt_p[gate_head + i]);
                        yg_vec[static_cast<size_t>(i)] = y_vec[static_cast<size_t>(i)] * host_silu(g_val);
                    }
                    for (int lane = 0; lane < 32; ++lane) {
                        const float v0 = yg_vec[static_cast<size_t>(lane)];
                        const float v1 = yg_vec[static_cast<size_t>(lane + 32)];
                        sq_lanes[lane] = v0 * v0 + v1 * v1;
                    }
                    const float sum_sq = tree_sum_32(sq_lanes);
                    const float rrms = 1.0f / std::sqrt(sum_sq * (1.0f / 64.0f) + cfg.norm_eps);
                    for (int i = 0; i < dv; ++i) {
                        const float w = static_cast<float>(onw_p[w_head + i]);
                        out_h[gate_head + i] = mx::bfloat16_t((yg_vec[static_cast<size_t>(i)] * rrms) * w);
                    }
                } else {
                    // Standard forward order: RMSNorm_64(y) * o_norm * SiLU(gate).
                    float sq_lanes[32];
                    for (int lane = 0; lane < 32; ++lane) {
                        const float v0 = y_vec[static_cast<size_t>(lane)];
                        const float v1 = y_vec[static_cast<size_t>(lane + 32)];
                        sq_lanes[lane] = v0 * v0 + v1 * v1;
                    }
                    const float sum_sq = tree_sum_32(sq_lanes);
                    const float rrms = 1.0f / std::sqrt(sum_sq * (1.0f / 64.0f) + cfg.norm_eps);
                    for (int i = 0; i < dv; ++i) {
                        const float w = static_cast<float>(onw_p[w_head + i]);
                        const float g_val = static_cast<float>(gt_p[gate_head + i]);
                        out_h[gate_head + i] = mx::bfloat16_t(((y_vec[static_cast<size_t>(i)] * rrms) * w) * host_silu(g_val));
                    }
                }
            }
        }
    }

    return {
        Array(out_h.data(), {B, T, H * dv}, mx::bfloat16),
        Array(state_h.data(), {B, H, dv, dk}, mx::float32),
        Array(cq_out.data(), {B, q_dim, 3}, mx::bfloat16),
        Array(ck_out.data(), {B, k_dim, 3}, mx::bfloat16),
        Array(cv_out.data(), {B, v_dim, 3}, mx::bfloat16),
    };
}

}  // namespace vf::nemochonk::gdp
