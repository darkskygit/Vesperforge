#pragma once

// Bit-exact fused routed MoE decode projection for DeepSeek-V4.1.
//
// Fuses w1, w3 and clamped weighted SwiGLU into one direct [N_blocks, 1, W * topk]
// dispatch with no pre-pass, sort or deduplication barrier, matching stock MLX affine
// gather_qmm and BF16 rounding bit for bit. Enabled by default for W = 1..6 decode.
// Set VESPERFORGE_DSV41_MOE_FUSED_BATCH=0 to restrict to W = 1.

#include "metal_kernel.hpp"

#include "deepseek41_linear.hpp"
#include "deepseek41_profile.hpp"
#include "text_weights.hpp"

#include <mlx/mlx.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>

namespace vf::dsv41::moe_fused {

namespace mx = mlx::core;
using Array = mx::array;

inline thread_local uint64_t calls = 0;

// Set VESPERFORGE_DSV41_MOE_FUSED=0 to fall back to stock MLX gather_qmm.
inline bool enabled() {
    const char* env = std::getenv("VESPERFORGE_DSV41_MOE_FUSED");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

// Set VESPERFORGE_DSV41_MOE_FUSED_BATCH=0 to disable direct W=2..4 fused w1+w3+SwiGLU.
inline bool batch_enabled() {
    const char* env = std::getenv("VESPERFORGE_DSV41_MOE_FUSED_BATCH");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

// Metal 3.1 and 3.2 portable helpers matching MLX affine qmv_fast and qmv.
inline constexpr const char* kMoeQuantHeader = R"metal(
inline float dsv41_load_vec_b2_v16(const device bfloat* x, thread float* xt) {
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; i += 4) {
        sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
        xt[i]     = float(x[i]);
        xt[i + 1] = float(x[i + 1]) / 4.0f;
        xt[i + 2] = float(x[i + 2]) / 16.0f;
        xt[i + 3] = float(x[i + 3]) / 64.0f;
    }
    return sum;
}

inline float dsv41_qdot_b2_v16_reg(uchar4 wb, const thread float* xt, float s, float b, float sum,
                                 const threadgroup float4* lut, bool use_lut) {
    if (use_lut) {
        float accum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 q = lut[wb[i]];
            const thread float* xv = xt + 4 * i;
            accum += xv[0] * q.x + xv[1] * q.y + xv[2] * q.z + xv[3] * q.w;
        }
        return s * accum + sum * b;
    }
    float accum = 0.0f;
    accum += (xt[0]  * (wb[0] & 0x03) + xt[1]  * (wb[0] & 0x0c) +
              xt[2]  * (wb[0] & 0x30) + xt[3]  * (wb[0] & 0xc0));
    accum += (xt[4]  * (wb[1] & 0x03) + xt[5]  * (wb[1] & 0x0c) +
              xt[6]  * (wb[1] & 0x30) + xt[7]  * (wb[1] & 0xc0));
    accum += (xt[8]  * (wb[2] & 0x03) + xt[9]  * (wb[2] & 0x0c) +
              xt[10] * (wb[2] & 0x30) + xt[11] * (wb[2] & 0xc0));
    accum += (xt[12] * (wb[3] & 0x03) + xt[13] * (wb[3] & 0x0c) +
              xt[14] * (wb[3] & 0x30) + xt[15] * (wb[3] & 0xc0));
    return s * accum + sum * b;
}

inline float dsv41_load_vec_b3_v16(const device bfloat* x, thread float* xt) {
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; i += 8) {
        sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) +
               float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
        xt[i]     = float(x[i]);
        xt[i + 1] = float(x[i + 1]) / 8.0f;
        xt[i + 2] = float(x[i + 2]) / 64.0f;
        xt[i + 3] = float(x[i + 3]) / 2.0f;
        xt[i + 4] = float(x[i + 4]) / 16.0f;
        xt[i + 5] = float(x[i + 5]) / 128.0f;
        xt[i + 6] = float(x[i + 6]) / 4.0f;
        xt[i + 7] = float(x[i + 7]) / 32.0f;
    }
    return sum;
}

inline float dsv41_qdot_b3_v16_reg(const thread uint8_t* w, const thread float* xt, float s, float b,
                                 float sum, const threadgroup float2* lut, bool use_lut) {
    float accum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const thread float* xv = xt + 8 * i;
        const thread uint8_t* wb = w + 3 * i;
        // Keep both contributions of a code that crosses a byte boundary.
        const float2 q01 = use_lut ? lut[wb[0] & 63] : float2(wb[0] & 7, wb[0] & 56);
        const float2 q34 = use_lut ? lut[(wb[1] >> 1) & 63] : float2((wb[1] >> 1) & 7, (wb[1] >> 1) & 56);
        const float2 q67 = use_lut ? lut[wb[2] >> 2] : float2((wb[2] >> 2) & 7, (wb[2] >> 2) & 56);
        accum += q01.x * xv[0];
        accum += q01.y * xv[1];
        accum += (wb[0] & 0xc0) * xv[2];
        accum += (wb[1] & 0x01) * (xv[2] * 256.0f);
        accum += (q34.x * 2.0f) * xv[3];
        accum += (q34.y * 2.0f) * xv[4];
        accum += (wb[1] & 0x80) * xv[5];
        accum += (wb[2] & 0x03) * (xv[5] * 256.0f);
        accum += (q67.x * 4.0f) * xv[6];
        accum += (q67.y * 4.0f) * xv[7];
    }
    return s * accum + sum * b;
}

inline bfloat dsv41_swiglu_clamped_weighted_bf16(float g_sum, float u_sum, float rw, float lim) {
    float g = float(bfloat(g_sum));
    float u = float(bfloat(u_sum));
    if (lim > 0.0f) {
        u = clamp(u, -lim, lim);
        g = min(g, lim);
    }
    const float y = 1.0f / (1.0f + metal::precise::exp(fabs(g)));
    const float sig = (g < 0.0f) ? y : (1.0f - y);
    const float act = (g * sig) * u;
    return bfloat(act * rw);
}
)metal";

// Kernel body is a named constant so standalone Metal 3.1/3.2 JIT checks can compile it verbatim.
inline constexpr const char* kW13SwigluSingleBody = R"metal(
const int route = int(threadgroup_position_in_grid.z);
const int lane = route / TOPK;
const int sg = int(simdgroup_index_in_threadgroup);
const int lid = int(thread_index_in_simdgroup);
const int out_row = int(threadgroup_position_in_grid.x) * (SG * RPS) + sg * RPS;
threadgroup float4 byte_lut[(USE_LUT && BITS == 2) ? 256 : 1];
threadgroup float2 lut6[(USE_LUT && BITS == 3) ? 64 : 1];
if (USE_LUT) {
    const uint tid = thread_index_in_threadgroup;
    if (BITS == 2) {
        for (uint code = tid; code < 256u; code += SG * 32u) {
            byte_lut[code] = float4(code & 3u, code & 12u, code & 48u, code & 192u);
        }
    } else if (tid < 64u) {
        lut6[tid] = float2(tid & 7u, tid & 56u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (out_row >= N_OUT) return;

const uint exp_id = sidx[route];
const float rw = sw[route];
const float lim = limit_arr;

constexpr int PACK_BYTES = (BITS == 2) ? 4 : 6;
constexpr int ROW_WBYTES = (K_IN / 16) * PACK_BYTES;
constexpr int ROW_GROUPS = K_IN / 64;
const size_t exp_w_off = (size_t(exp_id) * size_t(N_OUT) + size_t(out_row)) * size_t(ROW_WBYTES);
const size_t exp_g_off = (size_t(exp_id) * size_t(N_OUT) + size_t(out_row)) * size_t(ROW_GROUPS);

const device uint8_t* w1p = (const device uint8_t*)w1_w + exp_w_off + size_t(lid * PACK_BYTES);
const device bfloat* s1p = (const device bfloat*)w1_s + exp_g_off + size_t(lid >> 2);
const device bfloat* b1p = (const device bfloat*)w1_b + exp_g_off + size_t(lid >> 2);
const device uint8_t* w3p = (const device uint8_t*)w3_w + exp_w_off + size_t(lid * PACK_BYTES);
const device bfloat* s3p = (const device bfloat*)w3_s + exp_g_off + size_t(lid >> 2);
const device bfloat* b3p = (const device bfloat*)w3_b + exp_g_off + size_t(lid >> 2);
const device bfloat* xp = (const device bfloat*)x + size_t(lane) * size_t(K_IN) + size_t(lid * 16);

float acc1[RPS];
float acc3[RPS];
#pragma unroll
for (int r = 0; r < RPS; ++r) {
    acc1[r] = 0.0f;
    acc3[r] = 0.0f;
}

const int valid = min(RPS, N_OUT - out_row);
for (int k = 0; k < K_IN; k += 512) {
    float xt[16];
    const float sum = (BITS == 2) ? dsv41_load_vec_b2_v16(xp, xt)
                                  : dsv41_load_vec_b3_v16(xp, xt);
    #pragma unroll
    for (int r = 0; r < RPS; ++r) {
        if (r < valid) {
            const size_t rw_off = size_t(r) * size_t(ROW_WBYTES);
            const size_t rg_off = size_t(r) * size_t(ROW_GROUPS);
            if (BITS == 2) {
                const uchar4 w1b = as_type<uchar4>(*(const device uint32_t*)(w1p + rw_off));
                const uchar4 w3b = as_type<uchar4>(*(const device uint32_t*)(w3p + rw_off));
                acc1[r] += dsv41_qdot_b2_v16_reg(w1b, xt, float(s1p[rg_off]), float(b1p[rg_off]), sum, byte_lut, USE_LUT);
                acc3[r] += dsv41_qdot_b2_v16_reg(w3b, xt, float(s3p[rg_off]), float(b3p[rg_off]), sum, byte_lut, USE_LUT);
            } else {
                uint8_t w1b[6];
                uint8_t w3b[6];
                const device uint8_t* p1 = w1p + rw_off;
                const device uint8_t* p3 = w3p + rw_off;
                #pragma unroll
                for (int b = 0; b < 6; ++b) {
                    w1b[b] = p1[b];
                    w3b[b] = p3[b];
                }
                acc1[r] += dsv41_qdot_b3_v16_reg(w1b, xt, float(s1p[rg_off]), float(b1p[rg_off]), sum, lut6, USE_LUT);
                acc3[r] += dsv41_qdot_b3_v16_reg(w3b, xt, float(s3p[rg_off]), float(b3p[rg_off]), sum, lut6, USE_LUT);
            }
        }
    }
    w1p += 32 * PACK_BYTES;
    s1p += 8;
    b1p += 8;
    w3p += 32 * PACK_BYTES;
    s3p += 8;
    b3p += 8;
    xp += 512;
}

#pragma unroll
for (int r = 0; r < RPS; ++r) {
    if (r < valid) {
        const float g_sum = simd_sum(acc1[r]);
        const float u_sum = simd_sum(acc3[r]);
        if (lid == 0) {
            out[size_t(route) * size_t(N_OUT) + size_t(out_row + r)] =
                dsv41_swiglu_clamped_weighted_bf16(g_sum, u_sum, rw, lim);
        }
    }
}
)metal";

inline Array project_w13_swiglu_single(const Array& x,
                                       const Array& w1_w,
                                       const Array& w1_s,
                                       const Array& w1_b,
                                       const Array& w3_w,
                                       const Array& w3_s,
                                       const Array& w3_b,
                                       const Array& sorted_idx,
                                       const Array& sorted_w,
                                       int bits,
                                       float swiglu_limit,
                                       bool use_lut) {
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_moe_w13_swiglu",
        {"x", "w1_w", "w1_s", "w1_b", "w3_w", "w3_s", "w3_b", "sidx", "sw", "limit_arr"},
        {"out"},
        kW13SwigluSingleBody,
        kMoeQuantHeader,
        true);
    const int w = x.shape(0);
    const int k = x.shape(1);
    const int topk = sorted_idx.shape(1);
    const int n = w1_w.shape(1);
    constexpr int sg = 4;
    constexpr int rps = 2;
    const int tg_x = (n + sg * rps - 1) / (sg * rps);
    const Array x_c = x.flags().row_contiguous ? x : mx::contiguous(x);
    return kernel(
        {x_c, w1_w, w1_s, w1_b, w3_w, w3_s, w3_b,
         mx::contiguous(mx::reshape(sorted_idx, {w * topk})),
         mx::contiguous(mx::reshape(sorted_w, {w * topk})),
         Array(swiglu_limit, mx::float32)},
        {{w, topk, 1, n}},
        {mx::bfloat16},
        {static_cast<uint32_t>(tg_x * 32 * sg), 1u, static_cast<uint32_t>(w * topk)},
        {static_cast<uint32_t>(32 * sg), 1u, 1u},
        {{"BITS", bits}, {"SG", sg}, {"RPS", rps}, {"TOPK", topk}, {"K_IN", k}, {"N_OUT", n}, {"USE_LUT", use_lut}},
        std::nullopt,
        false,
        {})[0];
}


inline std::optional<int> check_layout(const Array& x,
                                       const Array& sorted_idx,
                                       const Array& sorted_w,
                                       const Weights& weights,
                                       const std::string& ep) {
    if (!enabled() || mx::default_device() != mx::Device::gpu) {
        return std::nullopt;
    }
    if (x.ndim() != 2 || x.dtype() != mx::bfloat16 ||
        sorted_idx.ndim() != 2 || sorted_idx.dtype() != mx::uint32 ||
        sorted_w.ndim() != 2 || sorted_w.dtype() != mx::float32) {
        return std::nullopt;
    }
    const int w = x.shape(0);
    const int k_in = x.shape(1);
    const int topk = sorted_idx.shape(1);
    const bool width_ok = (w == 1) || (w >= 2 && w <= 6 && batch_enabled());
    if (!width_ok || topk < 1 || topk > 16 ||
        sorted_idx.shape(0) != w || sorted_w.shape(0) != w || sorted_w.shape(1) != topk) {
        return std::nullopt;
    }
    if (k_in < 512 || (k_in % 512) != 0) {
        return std::nullopt;
    }

    const std::string k1 = ep + ".w1";
    const std::string k3 = ep + ".w3";
    for (const auto* key : {&k1, &k3}) {
        if (weights.is_iq4_nl(*key) || !weights.affine(*key) || weights.global_scale(*key).has_value() ||
            !weights.has(*key + ".weight") || !weights.has(*key + ".scales") ||
            !weights.has(*key + ".biases")) {
            return std::nullopt;
        }
    }

    const auto q1 = weights.quant(k1);
    const auto q3 = weights.quant(k3);
    if (q1.group_size != 64 || q3.group_size != 64) {
        return std::nullopt;
    }
    if (q1.bits != q3.bits || (q1.bits != 2 && q1.bits != 3)) {
        return std::nullopt;
    }

    const auto& w1_w = weights.get(k1 + ".weight");
    const auto& w1_s = weights.get(k1 + ".scales");
    const auto& w1_b = weights.get(k1 + ".biases");
    const auto& w3_w = weights.get(k3 + ".weight");
    const auto& w3_s = weights.get(k3 + ".scales");
    const auto& w3_b = weights.get(k3 + ".biases");
    if (w1_w.ndim() != 3 || w3_w.ndim() != 3) {
        return std::nullopt;
    }
    const int num_experts = w1_w.shape(0);
    const int inter = w1_w.shape(1);
    if (num_experts <= 0 || inter < 256 || (inter % 256) != 0) {
        return std::nullopt;
    }

    const mx::Shape w13_w_shape{num_experts, inter, (k_in * q1.bits) / 32};
    const mx::Shape w13_g_shape{num_experts, inter, k_in / 64};
    auto valid_packed = [](const Array& a, const mx::Shape& expected) {
        return a.dtype() == mx::uint32 && a.shape() == expected && a.flags().row_contiguous;
    };
    auto valid_bf16 = [](const Array& a, const mx::Shape& expected) {
        return a.dtype() == mx::bfloat16 && a.shape() == expected && a.flags().row_contiguous;
    };

    if (!valid_packed(w1_w, w13_w_shape) || !valid_bf16(w1_s, w13_g_shape) || !valid_bf16(w1_b, w13_g_shape) ||
        !valid_packed(w3_w, w13_w_shape) || !valid_bf16(w3_s, w13_g_shape) || !valid_bf16(w3_b, w13_g_shape)) {
        return std::nullopt;
    }
    return q1.bits;
}

inline bool moe_lut_enabled() {
    const char* env = std::getenv("VESPERFORGE_DSV41_MOE_LUT");
    return !env || std::strcmp(env, "0") != 0;
}

// Compute routed expert down outputs [W, topk, hidden] in BF16 for W = 1..6 by default
// (set VESPERFORGE_DSV41_MOE_FUSED_BATCH=0 to restrict to W = 1), matching stock
// gather_qmm + swiglu_clamped * sorted_w + gather_qmm bit for bit. `x` feeds both w1 and w3
// (rotated when the bank is), and `down` rotates the weighted activations before w2.
inline std::optional<Array> project_routed(const Array& x,
                                           const Array& sorted_idx,
                                           const Array& sorted_w,
                                           const Weights& weights,
                                           const std::string& ep,
                                           float swiglu_limit,
                                           const oqh::Mask* down = nullptr) {
    const auto w13_bits = check_layout(x, sorted_idx, sorted_w, weights, ep);
    if (!w13_bits) {
        return std::nullopt;
    }
    const std::string k1 = ep + ".w1";
    const std::string k3 = ep + ".w3";
    const std::string k2 = ep + ".w2";
    const auto& w1_w = weights.get(k1 + ".weight");
    const auto& w1_s = weights.get(k1 + ".scales");
    const auto& w1_b = weights.get(k1 + ".biases");
    const auto& w3_w = weights.get(k3 + ".weight");
    const auto& w3_s = weights.get(k3 + ".scales");
    const auto& w3_b = weights.get(k3 + ".biases");

    ++calls;
    profile_eval(ProfilePhase::moe_take, x, sorted_idx, sorted_w);
    auto wact = project_w13_swiglu_single(x, w1_w, w1_s, w1_b, w3_w, w3_s, w3_b,
                                          sorted_idx, sorted_w, *w13_bits, swiglu_limit,
                                          moe_lut_enabled());
    if (down) {
        wact = oqh::fwht(wact, *down);
    }
    profile_eval(ProfilePhase::moe_w13, wact);
    auto output = mx::squeeze(weights.expert(wact, sorted_idx, k2), 2);
    profile_eval(ProfilePhase::moe_w2, output);
    return output;
}

}  // namespace vf::dsv41::moe_fused
