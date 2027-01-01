#pragma once

// Bit-exact fused routed MoE decode projection for DeepSeek-V4.1.
//
// Fuses w1, w3 and clamped weighted SwiGLU for affine and MXFP4 expert banks.
// Multirow batches share the expert
// weights for both projections while keeping each route's MLX reduction.
// Affine unpacking, MXFP4 E2M1/E8M0 decoding and qdot reduction order adapt
// Apple MLX 0.32.5 (quantized.h, fp4.h, fp8.h, fp_quantized.h, MIT license,
// listed in THIRD_PARTY.md).
// Set VESPERFORGE_DSV41_MOE_FUSED_BATCH=0 to restrict to one row.

#include "metal_kernel.hpp"

#include "deepseek41_linear.hpp"
#include "deepseek41_profile.hpp"
#include "text_weights.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>

namespace vf::dsv41::moe_fused {

namespace mx = mlx::core;
using Array = mx::array;

inline thread_local uint64_t calls = 0;
inline thread_local uint64_t w2_union_calls = 0;
inline thread_local uint64_t w2_compact_calls = 0;

// Set VESPERFORGE_DSV41_MOE_FUSED=0 to fall back to stock MLX gather_qmm.
inline bool enabled() {
    const char* env = std::getenv("VESPERFORGE_DSV41_MOE_FUSED");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

// Set VESPERFORGE_DSV41_MOE_FUSED_BATCH=0 to disable the multirow fused path.
inline bool batch_enabled() {
    const char* env = std::getenv("VESPERFORGE_DSV41_MOE_FUSED_BATCH");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

// Set VESPERFORGE_MOE_HEAVY_FIRST=0 to keep original slot order instead of placing heavy experts first.
inline bool heavy_first_enabled() {
    const char* env = std::getenv("VESPERFORGE_MOE_HEAVY_FIRST");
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

inline float dsv41_qdot_b2_v16_reg(uchar4 wb, const thread float* xt, float s, float b, float sum) {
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

template <int V>
inline float dsv41_load_vec_b3(const device bfloat* x, thread float* xt) {
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < V; i += 8) {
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

template <int V>
inline float dsv41_qdot_b3_reg(const thread uint8_t* w, const thread float* xt, float s, float b,
                                 float sum, const threadgroup float2* lut, bool use_lut) {
    float accum = 0.0f;
    #pragma unroll
    for (int i = 0; i < V / 8; ++i) {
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

template <int V>
inline float dsv41_load_vec_b4(const device bfloat* x, thread float* xt) {
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < V; i += 4) {
        sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
        xt[i]     = float(x[i]);
        xt[i + 1] = float(x[i + 1]) / 16.0f;
        xt[i + 2] = float(x[i + 2]) / 256.0f;
        xt[i + 3] = float(x[i + 3]) / 4096.0f;
    }
    return sum;
}

template <int V>
inline float dsv41_qdot_b4_reg(const thread uint8_t* w, const thread float* xt,
                               float s, float b, float sum) {
    float accum = 0.0f;
    #pragma unroll
    for (int i = 0; i < V / 4; ++i) {
        const ushort w16 = ushort(w[2 * i]) | (ushort(w[2 * i + 1]) << 8);
        accum += (xt[4 * i]     * (w16 & 0x000fu) +
                  xt[4 * i + 1] * (w16 & 0x00f0u) +
                  xt[4 * i + 2] * (w16 & 0x0f00u) +
                  xt[4 * i + 3] * (w16 & 0xf000u));
    }
    return s * accum + sum * b;
}

template <int V>
inline float dsv41_load_vec_b5(const device bfloat* x, thread float* xt) {
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < V; i += 8) {
        sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) +
               float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
        xt[i]     = float(x[i]);
        xt[i + 1] = float(x[i + 1]) / 32.0f;
        xt[i + 2] = float(x[i + 2]) / 4.0f;
        xt[i + 3] = float(x[i + 3]) / 128.0f;
        xt[i + 4] = float(x[i + 4]) / 16.0f;
        xt[i + 5] = float(x[i + 5]) / 2.0f;
        xt[i + 6] = float(x[i + 6]) / 64.0f;
        xt[i + 7] = float(x[i + 7]) / 8.0f;
    }
    return sum;
}

template <int V>
inline float dsv41_qdot_b5_reg(const thread uint8_t* w, const thread float* xt,
                               float s, float b, float sum) {
    float accum = 0.0f;
    #pragma unroll
    for (int i = 0; i < V / 8; ++i) {
        const thread float* xv = xt + 8 * i;
        const thread uint8_t* wb = w + 5 * i;
        accum += (wb[0] & 0x1fu) * xv[0];
        accum += (wb[0] & 0xe0u) * xv[1];
        accum += (wb[1] & 0x03u) * (xv[1] * 256.0f);
        accum += (wb[1] & 0x7cu) * xv[2];
        accum += (wb[1] & 0x80u) * xv[3];
        accum += (wb[2] & 0x0fu) * (xv[3] * 256.0f);
        accum += (wb[2] & 0xf0u) * xv[4];
        accum += (wb[3] & 0x01u) * (xv[4] * 256.0f);
        accum += (wb[3] & 0x3eu) * xv[5];
        accum += (wb[3] & 0xc0u) * xv[6];
        accum += (wb[4] & 0x07u) * (xv[6] * 256.0f);
        accum += (wb[4] & 0xf8u) * xv[7];
    }
    return s * accum + sum * b;
}

template <int V>
inline float dsv41_load_vec_b6(const device bfloat* x, thread float* xt) {
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < V; i += 4) {
        sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
        xt[i]     = float(x[i]);
        xt[i + 1] = float(x[i + 1]) / 64.0f;
        xt[i + 2] = float(x[i + 2]) / 16.0f;
        xt[i + 3] = float(x[i + 3]) / 4.0f;
    }
    return sum;
}

template <int V>
inline float dsv41_qdot_b6_reg(const thread uint8_t* w, const thread float* xt,
                               float s, float b, float sum) {
    float accum = 0.0f;
    #pragma unroll
    for (int i = 0; i < V / 4; ++i) {
        const thread float* xv = xt + 4 * i;
        const thread uint8_t* wb = w + 3 * i;
        accum += (wb[0] & 0x3fu) * xv[0];
        accum += (wb[0] & 0xc0u) * xv[1];
        accum += (wb[1] & 0x0fu) * (xv[1] * 256.0f);
        accum += (wb[1] & 0xf0u) * xv[2];
        accum += (wb[2] & 0x03u) * (xv[2] * 256.0f);
        accum += (wb[2] & 0xfcu) * xv[3];
    }
    return s * accum + sum * b;
}

template <int V>
inline float dsv41_load_vec_b8(const device bfloat* x, thread float* xt) {
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < V; ++i) {
        sum += float(x[i]);
        xt[i] = float(x[i]);
    }
    return sum;
}

template <int V>
inline float dsv41_qdot_b8_reg(const thread uint8_t* w, const thread float* xt,
                               float s, float b, float sum) {
    float accum = 0.0f;
    #pragma unroll
    for (int i = 0; i < V; ++i) {
        accum += xt[i] * w[i];
    }
    return s * accum + sum * b;
}

inline float dsv41_decode_fp4_e2m1(uint8_t bits) {
    half converted = as_type<half>(ushort((bits & 7u) << 9));
    converted *= 16384.0h;
    return float((bits & 8u) ? -converted : converted);
}

inline float dsv41_decode_e8m0(uint8_t bits) {
    const uint32_t out = (bits == 0u)
        ? 0x400000u
        : (bits == 0xFFu ? 0x7FC00000u : (uint32_t(bits) << 23));
    return as_type<float>(out);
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

// Store packed bytes in registers. The dot helpers keep the original lane
// reduction and the split contributions of codes that cross byte boundaries.
inline constexpr const char* kPackedQuantHeader = R"metal(
template <int BITS, int V>
inline float dsv41_load_vec(const device bfloat* x, thread float* values) {
    if constexpr (BITS == 2) return dsv41_load_vec_b2_v16(x, values);
    else if constexpr (BITS == 3) return dsv41_load_vec_b3<V>(x, values);
    else if constexpr (BITS == 4) return dsv41_load_vec_b4<V>(x, values);
    else if constexpr (BITS == 5) return dsv41_load_vec_b5<V>(x, values);
    else if constexpr (BITS == 6) return dsv41_load_vec_b6<V>(x, values);
    else return dsv41_load_vec_b8<V>(x, values);
}

template <int BITS, int V>
struct Dsv41Packed {
    uchar bytes[V * BITS / 8];

    void load(const device uint8_t* w) thread {
        if constexpr (BITS == 2) {
            const uchar4 packed = as_type<uchar4>(*(const device uint32_t*)w);
            #pragma unroll
            for (int i = 0; i < 4; ++i) bytes[i] = packed[i];
        } else if constexpr ((BITS == 4 && V == 16) || (BITS == 8 && V == 8)) {
            const uint2 packed = uint2(*(const device packed_uint2*)w);
            const uchar4 lo = as_type<uchar4>(packed.x);
            const uchar4 hi = as_type<uchar4>(packed.y);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                bytes[i] = lo[i];
                bytes[i + 4] = hi[i];
            }
        } else if constexpr ((BITS == 4 && V == 8) || (BITS == 8 && V == 4)) {
            const uchar4 packed = as_type<uchar4>(*(const device uint32_t*)w);
            #pragma unroll
            for (int i = 0; i < 4; ++i) bytes[i] = packed[i];
        } else {
            #pragma unroll
            for (int i = 0; i < V * BITS / 8; ++i) bytes[i] = w[i];
        }
    }

    float dot(const thread float* values, float s, float b, float sum,
              const threadgroup float2* lut6, bool use_lut) const thread {
        if constexpr (BITS == 2) {
            return dsv41_qdot_b2_v16_reg(uchar4(bytes[0], bytes[1], bytes[2], bytes[3]),
                                         values, s, b, sum);
        } else if constexpr (BITS == 3) {
            return dsv41_qdot_b3_reg<V>(bytes, values, s, b, sum, lut6, use_lut);
        } else if constexpr (BITS == 4) {
            return dsv41_qdot_b4_reg<V>(bytes, values, s, b, sum);
        } else if constexpr (BITS == 5) {
            return dsv41_qdot_b5_reg<V>(bytes, values, s, b, sum);
        } else if constexpr (BITS == 6) {
            return dsv41_qdot_b6_reg<V>(bytes, values, s, b, sum);
        } else {
            return dsv41_qdot_b8_reg<V>(bytes, values, s, b, sum);
        }
    }
};
)metal";

inline constexpr int affine_values_per_thread(int bits, int group_size, int k) {
    if (bits == 2) {
        return 16;
    }
    const int pack = (bits == 3 || bits == 5) ? 8 : (bits == 6 ? 4 : 32 / bits);
    const int fast_v = pack * 2;
    return (k % (32 * fast_v) == 0 && group_size % fast_v == 0) ? fast_v : pack;
}

// Kernel body is a named constant so standalone Metal 3.1/3.2 JIT checks can compile it verbatim.
inline constexpr const char* kW13SwigluSingleBody = R"metal(
const int route = int(threadgroup_position_in_grid.z);
const int lane = route / TOPK;
const int sg = int(simdgroup_index_in_threadgroup);
const int lid = int(thread_index_in_simdgroup);
const int out_row = int(threadgroup_position_in_grid.x) * (SG * RPS) + sg * RPS;
threadgroup float2 lut6[(USE_LUT && BITS == 3) ? 64 : 1];
if constexpr (USE_LUT && BITS == 3) {
    const uint tid = thread_index_in_threadgroup;
    if (tid < 64u) {
        lut6[tid] = float2(tid & 7u, tid & 56u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (out_row >= N_OUT) return;

const uint exp_id = sidx[route];
const float rw = sw[route];
const float lim = limit_arr;

constexpr int PACK_BYTES = V * BITS / 8;
constexpr int STEP = 32 * V;
constexpr int SCALE_STEP = GS / V;
constexpr int STEP_GROUPS = STEP / GS;
constexpr size_t ROW_WBYTES = size_t(K_IN) * size_t(BITS) / 8;
constexpr size_t ROW_GROUPS = size_t(K_IN) / size_t(GS);
const size_t exp_w_off = (size_t(exp_id) * size_t(N_OUT) + size_t(out_row)) * ROW_WBYTES;
const size_t exp_g_off = (size_t(exp_id) * size_t(N_OUT) + size_t(out_row)) * ROW_GROUPS;

const device uint8_t* w1p = (const device uint8_t*)w1_w + exp_w_off + size_t(lid) * size_t(PACK_BYTES);
const device bfloat* s1p = (const device bfloat*)w1_s + exp_g_off + size_t(lid / SCALE_STEP);
const device bfloat* b1p = (const device bfloat*)w1_b + exp_g_off + size_t(lid / SCALE_STEP);
const device uint8_t* w3p = (const device uint8_t*)w3_w + exp_w_off + size_t(lid) * size_t(PACK_BYTES);
const device bfloat* s3p = (const device bfloat*)w3_s + exp_g_off + size_t(lid / SCALE_STEP);
const device bfloat* b3p = (const device bfloat*)w3_b + exp_g_off + size_t(lid / SCALE_STEP);
const device bfloat* xp = (const device bfloat*)x + size_t(lane) * size_t(K_IN) + size_t(lid) * size_t(V);

float acc1[RPS];
float acc3[RPS];
#pragma unroll
for (int r = 0; r < RPS; ++r) {
    acc1[r] = 0.0f;
    acc3[r] = 0.0f;
}

const int valid = min(RPS, N_OUT - out_row);
for (int k = 0; k < K_IN; k += STEP) {
    float xt[V];
    const float sum = dsv41_load_vec<BITS, V>(xp, xt);
    #pragma unroll
    for (int r = 0; r < RPS; ++r) {
        if (r < valid) {
            const size_t rw_off = size_t(r) * ROW_WBYTES;
            const size_t rg_off = size_t(r) * ROW_GROUPS;
            Dsv41Packed<BITS, V> w1b;
            Dsv41Packed<BITS, V> w3b;
            w1b.load(w1p + rw_off);
            w3b.load(w3p + rw_off);
            acc1[r] += w1b.dot(xt, float(s1p[rg_off]), float(b1p[rg_off]), sum, lut6, USE_LUT);
            acc3[r] += w3b.dot(xt, float(s3p[rg_off]), float(b3p[rg_off]), sum, lut6, USE_LUT);
        }
    }
    w1p += size_t(32) * size_t(PACK_BYTES);
    s1p += STEP_GROUPS;
    b1p += STEP_GROUPS;
    w3p += size_t(32) * size_t(PACK_BYTES);
    s3p += STEP_GROUPS;
    b3p += STEP_GROUPS;
    xp += STEP;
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
                                       bool use_lut,
                                       int group_size) {
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_moe_w13_swiglu",
        {"x", "w1_w", "w1_s", "w1_b", "w3_w", "w3_s", "w3_b", "sidx", "sw", "limit_arr"},
        {"out"},
        kW13SwigluSingleBody,
        std::string(kMoeQuantHeader) + kPackedQuantHeader,
        true);
    const int w = x.shape(0);
    const int k = x.shape(1);
    const int topk = sorted_idx.shape(1);
    const int n = w1_w.shape(1);
    constexpr int sg = 4;
    constexpr int rps = 2;
    const int v = affine_values_per_thread(bits, group_size, k);
    const bool w13_lut = use_lut && bits == 3;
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
        {{"BITS", bits}, {"GS", group_size}, {"V", v}, {"SG", sg}, {"RPS", rps},
         {"TOPK", topk}, {"K_IN", k}, {"N_OUT", n}, {"USE_LUT", w13_lut}},
        std::nullopt,
        false,
        {})[0];
}


inline Array project_w13_swiglu_mxfp4_single(const Array& x,
                                             const Array& w1_w,
                                             const Array& w1_s,
                                             const Array& w3_w,
                                             const Array& w3_s,
                                             const Array& sorted_idx,
                                             const Array& sorted_w,
                                             float swiglu_limit) {
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_moe_w13_swiglu_mxfp4",
        {"x", "w1_w", "w1_s", "w3_w", "w3_s", "sidx", "sw", "limit_arr"},
        {"out"},
        R"metal(
const int route = int(threadgroup_position_in_grid.z);
const int lane = route / TOPK;
const int sg = int(simdgroup_index_in_threadgroup);
const int lid = int(thread_index_in_simdgroup);
const int out_row = int(threadgroup_position_in_grid.x) * (SG * RPS) + sg * RPS;
if (out_row >= N_OUT) return;

const uint exp_id = sidx[route];
const float rw = sw[route];
const float lim = limit_arr;

constexpr int ROW_WBYTES = K_IN / 2;
constexpr int ROW_GROUPS = K_IN / 32;
const size_t exp_w_off = (size_t(exp_id) * size_t(N_OUT) + size_t(out_row)) * size_t(ROW_WBYTES);
const size_t exp_g_off = (size_t(exp_id) * size_t(N_OUT) + size_t(out_row)) * size_t(ROW_GROUPS);

const device uint8_t* w1p = (const device uint8_t*)w1_w + exp_w_off + size_t(lid * 8);
const device uint8_t* s1p = (const device uint8_t*)w1_s + exp_g_off + size_t(lid >> 1);
const device uint8_t* w3p = (const device uint8_t*)w3_w + exp_w_off + size_t(lid * 8);
const device uint8_t* s3p = (const device uint8_t*)w3_s + exp_g_off + size_t(lid >> 1);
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
    const device packed_bfloat4* x4 = (const device packed_bfloat4*)xp;
    const float4 xv0 = float4(x4[0]);
    const float4 xv1 = float4(x4[1]);
    const float4 xv2 = float4(x4[2]);
    const float4 xv3 = float4(x4[3]);
    #pragma unroll
    for (int r = 0; r < RPS; ++r) {
        if (r < valid) {
            const size_t rw_off = size_t(r) * size_t(ROW_WBYTES);
            const size_t rg_off = size_t(r) * size_t(ROW_GROUPS);
            const ushort4 gw = as_type<ushort4>(*(const device packed_uint2*)(w1p + rw_off));
            const ushort4 uw = as_type<ushort4>(*(const device packed_uint2*)(w3p + rw_off));
            const float gs = dsv41_decode_e8m0(s1p[rg_off]);
            const float us = dsv41_decode_e8m0(s3p[rg_off]);
            float g_dot = 0.0f;
            float u_dot = 0.0f;
            const float4 xarr[4] = {xv0, xv1, xv2, xv3};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const ushort gq = gw[i];
                const ushort uq = uw[i];
                const float4 xf = xarr[i];
                g_dot += (xf.x * dsv41_decode_fp4_e2m1(uint8_t(gq)) +
                          xf.y * dsv41_decode_fp4_e2m1(uint8_t(gq >> 4)) +
                          xf.z * dsv41_decode_fp4_e2m1(uint8_t(gq >> 8)) +
                          xf.w * dsv41_decode_fp4_e2m1(uint8_t(gq >> 12)));
                u_dot += (xf.x * dsv41_decode_fp4_e2m1(uint8_t(uq)) +
                          xf.y * dsv41_decode_fp4_e2m1(uint8_t(uq >> 4)) +
                          xf.z * dsv41_decode_fp4_e2m1(uint8_t(uq >> 8)) +
                          xf.w * dsv41_decode_fp4_e2m1(uint8_t(uq >> 12)));
            }
            acc1[r] += gs * g_dot;
            acc3[r] += us * u_dot;
        }
    }
    w1p += 256;
    s1p += 16;
    w3p += 256;
    s3p += 16;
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
)metal",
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
        {x_c, w1_w, w1_s, w3_w, w3_s,
         mx::contiguous(mx::reshape(sorted_idx, {w * topk})),
         mx::contiguous(mx::reshape(sorted_w, {w * topk})),
         Array(swiglu_limit, mx::float32)},
        {{w, topk, 1, n}},
        {mx::bfloat16},
        {static_cast<uint32_t>(tg_x * 32 * sg), 1u, static_cast<uint32_t>(w * topk)},
        {static_cast<uint32_t>(32 * sg), 1u, 1u},
        {{"SG", sg}, {"RPS", rps}, {"TOPK", topk}, {"K_IN", k}, {"N_OUT", n}},
        std::nullopt,
        false,
        {})[0];
}

inline constexpr int kSmallMaxRows = 16;
inline constexpr int kMaxRows = 128;
inline constexpr int kMaxPrefillRows = 255;
inline constexpr int kMaxTopK = 16;
inline constexpr int kSmallMaxRoutes = kSmallMaxRows * kMaxTopK;
inline constexpr int kMaxTableStride = kSmallMaxRoutes + 2;
inline constexpr int kCompactMaxExperts = 4096;

struct CompactRouteTable {
    Array meta;  // [max_active, 3] uint32: [count, expert, hit_offset]
    Array hits;  // [max(routes, 8)] uint32: compacted original flat route ids
};

inline constexpr int compact_expert_cap(int experts) {
    if (experts <= 512) return 512;
    if (experts <= 1024) return 1024;
    if (experts <= 2048) return 2048;
    return kCompactMaxExperts;
}

inline CompactRouteTable expert_union_compact(const Array& sorted_idx, int experts) {
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_moe_expert_union_compact", {"sidx", "dims"}, {"meta", "route_hits"}, R"metal(
// Count expert hits, prefix-sum offsets and active slots, and scatter original route ids.
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lid = thread_index_in_simdgroup;
constexpr uint T = 256u;
constexpr uint GROUPS = T / 32u;
const uint routes = dims[0];
const uint experts = dims[1];
const uint max_active = dims[2];

threadgroup atomic_uint tg_buf[E_CAP];
threadgroup uint sg_hits[GROUPS];
threadgroup uint sg_acts[GROUPS];
threadgroup uint sg_light[GROUPS];

for (uint e = tid; e < experts; e += T) {
    atomic_store_explicit(&tg_buf[e], 0u, memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint r = tid; r < routes; r += T) {
    const uint e = sidx[r];
    if (e < experts) {
        atomic_fetch_add_explicit(&tg_buf[e], 1u, memory_order_relaxed);
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

uint total_heavy = 0u;
if constexpr (HEAVY_FIRST) {
    for (uint base = 0u; base < experts; base += T) {
        const uint e = base + tid;
        const uint c = (e < experts) ? atomic_load_explicit(&tg_buf[e], memory_order_relaxed) : 0u;
        const uint heavy_sg = simd_sum(uint(c >= 3u));
        if (lid == 0u) sg_acts[sg] = heavy_sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0u; i < GROUPS; ++i) total_heavy += sg_acts[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

uint running_hits = 0u;
uint running_active = 0u;
uint running_light = 0u;
for (uint base = 0u; base < experts; base += T) {
    const uint e = base + tid;
    const uint c = (e < experts) ? atomic_load_explicit(&tg_buf[e], memory_order_relaxed) : 0u;
    const uint act = HEAVY_FIRST ? ((c >= 3u) ? 1u : 0u) : ((c > 0u) ? 1u : 0u);
    const uint light = HEAVY_FIRST ? ((c > 0u && c < 3u) ? 1u : 0u) : 0u;
    const uint hit_local = simd_prefix_exclusive_sum(c);
    const uint act_local = simd_prefix_exclusive_sum(act);
    const uint light_local = HEAVY_FIRST ? simd_prefix_exclusive_sum(light) : 0u;
    const uint hit_sg_sum = simd_sum(c);
    const uint act_sg_sum = simd_sum(act);
    const uint light_sg_sum = HEAVY_FIRST ? simd_sum(light) : 0u;
    if (lid == 0u) {
        sg_hits[sg] = hit_sg_sum;
        sg_acts[sg] = act_sg_sum;
        if constexpr (HEAVY_FIRST) sg_light[sg] = light_sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_hit_prefix = 0u;
    uint sg_act_prefix = 0u;
    uint sg_light_prefix = 0u;
    uint chunk_hits = 0u;
    uint chunk_acts = 0u;
    uint chunk_light = 0u;
    #pragma unroll
    for (uint i = 0u; i < GROUPS; ++i) {
        if (i < sg) {
            sg_hit_prefix += sg_hits[i];
            sg_act_prefix += sg_acts[i];
            if constexpr (HEAVY_FIRST) sg_light_prefix += sg_light[i];
        }
        chunk_hits += sg_hits[i];
        chunk_acts += sg_acts[i];
        if constexpr (HEAVY_FIRST) chunk_light += sg_light[i];
    }
    if (e < experts && c > 0u) {
        const uint hit_off = running_hits + sg_hit_prefix + hit_local;
        const uint act_rank = (!HEAVY_FIRST || c >= 3u)
            ? (running_active + sg_act_prefix + act_local)
            : (total_heavy + running_light + sg_light_prefix + light_local);
        atomic_store_explicit(&tg_buf[e], hit_off, memory_order_relaxed);
        meta[act_rank * 3u + 0u] = c;
        meta[act_rank * 3u + 1u] = e;
        meta[act_rank * 3u + 2u] = hit_off;
    }
    running_hits += chunk_hits;
    running_active += chunk_acts;
    if constexpr (HEAVY_FIRST) running_light += chunk_light;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

const uint total_active = HEAVY_FIRST ? (running_active + running_light) : running_active;
for (uint slot = total_active + tid; slot < max_active; slot += T) {
    meta[slot * 3u] = 0u;
}

for (uint r = tid; r < routes; r += T) {
    const uint e = sidx[r];
    if (e < experts) {
        const uint pos = atomic_fetch_add_explicit(&tg_buf[e], 1u, memory_order_relaxed);
        route_hits[pos] = r;
    }
}
)metal");
    const int routes = static_cast<int>(sorted_idx.size());
    const int max_active = std::min(routes, experts);
    const int hits_len = std::max(routes, 8);
    const uint32_t dims_host[3] = {
        static_cast<uint32_t>(routes),
        static_cast<uint32_t>(experts),
        static_cast<uint32_t>(max_active),
    };
    Array dims(dims_host, {3}, mx::uint32);
    auto out = kernel({sorted_idx, dims}, {{max_active, 3}, {hits_len}}, {mx::uint32, mx::uint32},
                      {256, 1, 1}, {256, 1, 1},
                      {{"E_CAP", compact_expert_cap(experts)}, {"HEAVY_FIRST", heavy_first_enabled()}},
                      std::nullopt, false, {});
    return {std::move(out[0]), std::move(out[1])};
}

inline Array expert_union(const Array& sorted_idx) {
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_moe_expert_union", {"sidx"}, {"table"}, R"metal(
// Compact the first occurrence of each expert into [hit count, expert id, hits...].
// Each entry can hold every route, including repeated expert IDs within a row.
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lid = thread_index_in_simdgroup;
threadgroup uint ids[ROUTES];
threadgroup uint counts[GROUPS];
threadgroup uint light_counts[GROUPS];
if (tid < ROUTES) ids[tid] = sidx[tid];
threadgroup_barrier(mem_flags::mem_threadgroup);

bool first = tid < ROUTES;
const uint expert = first ? ids[tid] : 0u;
for (uint i = 0; i < tid && first; ++i) first = ids[i] != expert;

uint hits = 0u;
if (first) {
    for (uint i = tid; i < ROUTES; ++i) {
        if (ids[i] == expert) ++hits;
    }
}

uint rank = 0u;
uint total = 0u;
if constexpr (HEAVY_FIRST) {
    const uint is_heavy = uint(first && hits >= 3u);
    const uint is_light = uint(first && hits < 3u);
    const uint heavy_local = simd_prefix_exclusive_sum(is_heavy);
    const uint light_local = simd_prefix_exclusive_sum(is_light);
    const uint heavy_sg = simd_sum(is_heavy);
    const uint light_sg = simd_sum(is_light);
    if (lid == 0u) {
        counts[sg] = heavy_sg;
        light_counts[sg] = light_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint heavy_prefix = 0u;
    uint light_prefix = 0u;
    uint total_heavy = 0u;
    uint total_light = 0u;
    for (uint i = 0u; i < GROUPS; ++i) {
        if (i < sg) {
            heavy_prefix += counts[i];
            light_prefix += light_counts[i];
        }
        total_heavy += counts[i];
        total_light += light_counts[i];
    }
    total = total_heavy + total_light;
    rank = is_heavy ? (heavy_prefix + heavy_local) : (total_heavy + light_prefix + light_local);
} else {
    const uint local_rank = simd_prefix_exclusive_sum(uint(first));
    const uint count = simd_sum(uint(first));
    if (lid == 0u) counts[sg] = count;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    rank = local_rank;
    for (uint i = 0u; i < sg; ++i) rank += counts[i];
    for (uint i = 0u; i < GROUPS; ++i) total += counts[i];
}

if (first) {
    device uint* entry = table + rank * TABLE_STRIDE;
    entry[0] = hits;
    entry[1] = expert;
    uint w = 0u;
    for (uint i = tid; i < ROUTES; ++i) {
        if (ids[i] == expert) entry[2u + w++] = i;
    }
}
if (tid >= total && tid < ROUTES) table[tid * TABLE_STRIDE] = 0u;
)metal");
    const int routes = sorted_idx.size();
    const int groups = (routes + 31) / 32;
    return kernel({sorted_idx}, {{routes, kMaxTableStride}}, {mx::uint32},
                  {32 * groups, 1, 1}, {32 * groups, 1, 1},
                  {{"TABLE_STRIDE", kMaxTableStride}, {"ROUTES", routes}, {"GROUPS", groups},
                   {"HEAVY_FIRST", heavy_first_enabled()}},
                  std::nullopt, false, {})[0];
}

// Keep at most two activations per SIMD lane live. More hits traverse the
// same output tile again while its packed weights are cache-resident.
inline constexpr const char* kW13UnionHeader = R"metal(
template <int BITS, int GS, int V, int K, int N, int TOPK, int RPS, int H, bool USE_LUT>
inline void dsv41_w13_tile(const device bfloat* x, const device uint32_t* w1,
                          const device bfloat* s1, const device bfloat* b1,
                          const device uint32_t* w3, const device bfloat* s3,
                          const device bfloat* b3, float2 route_weights,
                          const device uint* hits, uint expert, uint col, uint lane,
                          float limit, device bfloat* out,
                          const threadgroup float2* lut6) {
    constexpr uint STEP = 32 * V;
    constexpr size_t W_STRIDE = size_t(K) * size_t(BITS) / 8;
    constexpr size_t G_STRIDE = size_t(K) / size_t(GS);
    const size_t row = size_t(expert) * size_t(N) + size_t(col);
    const size_t word = row * W_STRIDE + size_t(lane) * size_t(V * BITS / 8);
    const size_t group = row * G_STRIDE + size_t(lane / (GS / V));
    uint routes[H];
    size_t inputs[H];
    float gate[H][RPS] = {};
    float up[H][RPS] = {};
    #pragma unroll
    for (uint h = 0; h < H; ++h) {
        routes[h] = hits[h];
        inputs[h] = size_t(routes[h] / TOPK) * size_t(K) + size_t(lane * V);
    }

    for (uint k = 0; k < K; k += STEP) {
        float values[H][V];
        float sums[H];
        #pragma unroll
        for (uint h = 0; h < H; ++h) {
            sums[h] = dsv41_load_vec<BITS, V>(x + inputs[h] + k, values[h]);
        }
        #pragma unroll
        for (uint r = 0; r < RPS; ++r) {
            const size_t offset = word + size_t(k) * size_t(BITS) / 8 + size_t(r) * W_STRIDE;
            const size_t affine = group + size_t(k / GS) + size_t(r) * G_STRIDE;
            const float gs = float(s1[affine]);
            const float gb = float(b1[affine]);
            const float us = float(s3[affine]);
            const float ub = float(b3[affine]);
            Dsv41Packed<BITS, V> g;
            Dsv41Packed<BITS, V> u;
            g.load((const device uint8_t*)w1 + offset);
            u.load((const device uint8_t*)w3 + offset);
            #pragma unroll
            for (uint h = 0; h < H; ++h) {
                gate[h][r] += g.dot(values[h], gs, gb, sums[h], lut6, USE_LUT);
                up[h][r] += u.dot(values[h], us, ub, sums[h], lut6, USE_LUT);
            }
        }
    }
    #pragma unroll
    for (uint h = 0; h < H; ++h) {
        #pragma unroll
        for (uint r = 0; r < RPS; ++r) {
            const float g = simd_sum(gate[h][r]);
            const float u = simd_sum(up[h][r]);
            if (lane == 0) out[size_t(routes[h]) * size_t(N) + size_t(col + r)] =
                dsv41_swiglu_clamped_weighted_bf16(g, u, route_weights[h], limit);
        }
    }
}
)metal";

inline Array project_w13_swiglu_union(const Array& x,
                                      const Array& w1, const Array& s1, const Array& b1,
                                      const Array& w3, const Array& s3, const Array& b3,
                                      const Array& sorted_w, const Array& table,
                                      int bits, float limit, bool use_lut,
                                      int group_size) {
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_moe_w13_union",
        {"x", "w1", "s1", "b1", "w3", "s3", "b3", "sw", "table", "limit_arr"},
        {"out"}, R"metal(
const device uint* entry = table + threadgroup_position_in_grid.z * TABLE_STRIDE;
const uint count = entry[0];
if (count == 0) return;
threadgroup float2 lut6[(USE_LUT && BITS == 3) ? 64 : 1];
if constexpr (USE_LUT && BITS == 3) {
    const uint tid = thread_index_in_threadgroup;
    if (tid < 64) {
        lut6[tid] = float2(tid & 7, tid & 56);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
const uint col = (threadgroup_position_in_grid.x * SG + simdgroup_index_in_threadgroup) * RPS;
const uint lane = thread_index_in_simdgroup;
const uint expert = entry[1];
const device uint* hits = entry + 2;
// MLX binds small routing-weight arrays in the constant address space.
uint h = 0;
for (; h + 1 < count; h += 2) {
    const float2 route_weights(sw[hits[h]], sw[hits[h + 1]]);
    dsv41_w13_tile<BITS, GS, V, K_IN, N_OUT, TOPK, RPS, 2, USE_LUT>(
        x, w1, s1, b1, w3, s3, b3, route_weights, hits + h, expert, col, lane,
        limit_arr, out, lut6);
}
if (h < count) {
    const float2 route_weights(sw[hits[h]], 0.0f);
    dsv41_w13_tile<BITS, GS, V, K_IN, N_OUT, TOPK, RPS, 1, USE_LUT>(
        x, w1, s1, b1, w3, s3, b3, route_weights, hits + h, expert, col, lane,
        limit_arr, out, lut6);
}
)metal", std::string(kMoeQuantHeader) + kPackedQuantHeader + kW13UnionHeader);
    const int rows = sorted_w.shape(0);
    const int topk = sorted_w.shape(1);
    const int k = x.shape(1);
    const int n = w1.shape(1);
    constexpr int sg = 4;
    constexpr int rps = 2;
    const int v = affine_values_per_thread(bits, group_size, k);
    const bool w13_lut = use_lut && bits == 3;
    return kernel({x, w1, s1, b1, w3, s3, b3, sorted_w, table, Array(limit, mx::float32)},
                  {{rows, topk, 1, n}}, {mx::bfloat16},
                  {n / (sg * rps) * sg * 32, 1, std::min(rows * topk, w1.shape(0))},
                  {sg * 32, 1, 1},
                  {{"BITS", bits}, {"GS", group_size}, {"V", v}, {"K_IN", k}, {"N_OUT", n},
                   {"TOPK", topk}, {"TABLE_STRIDE", kMaxTableStride},
                   {"SG", sg}, {"RPS", rps}, {"USE_LUT", w13_lut}},
                  std::nullopt, false, {})[0];
}

inline Array project_w13_swiglu_union_compact(const Array& x,
                                              const Array& w1, const Array& s1, const Array& b1,
                                              const Array& w3, const Array& s3, const Array& b3,
                                              const Array& sorted_w, const CompactRouteTable& table,
                                              int bits, float limit, bool use_lut,
                                              int group_size) {
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_moe_w13_union_compact",
        {"x", "w1", "s1", "b1", "w3", "s3", "b3", "sw", "meta", "route_hits", "limit_arr"},
        {"out"}, R"metal(
const uint base = threadgroup_position_in_grid.z * 3u;
const uint count = meta[base];
if (count == 0) return;
threadgroup float2 lut6[(USE_LUT && BITS == 3) ? 64 : 1];
if constexpr (USE_LUT && BITS == 3) {
    const uint tid = thread_index_in_threadgroup;
    if (tid < 64) {
        lut6[tid] = float2(tid & 7, tid & 56);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
const uint col = (threadgroup_position_in_grid.x * SG + simdgroup_index_in_threadgroup) * RPS;
const uint lane = thread_index_in_simdgroup;
const uint expert = meta[base + 1u];
const device uint* hits = route_hits + meta[base + 2u];
uint h = 0;
for (; h + 1 < count; h += 2) {
    const float2 route_weights(sw[hits[h]], sw[hits[h + 1]]);
    dsv41_w13_tile<BITS, GS, V, K_IN, N_OUT, TOPK, RPS, 2, USE_LUT>(
        x, w1, s1, b1, w3, s3, b3, route_weights, hits + h, expert, col, lane,
        limit_arr, out, lut6);
}
if (h < count) {
    const float2 route_weights(sw[hits[h]], 0.0f);
    dsv41_w13_tile<BITS, GS, V, K_IN, N_OUT, TOPK, RPS, 1, USE_LUT>(
        x, w1, s1, b1, w3, s3, b3, route_weights, hits + h, expert, col, lane,
        limit_arr, out, lut6);
}
)metal", std::string(kMoeQuantHeader) + kPackedQuantHeader + kW13UnionHeader);
    const int rows = sorted_w.shape(0);
    const int topk = sorted_w.shape(1);
    const int k = x.shape(1);
    const int n = w1.shape(1);
    constexpr int sg = 4;
    constexpr int rps = 2;
    const int v = affine_values_per_thread(bits, group_size, k);
    const bool w13_lut = use_lut && bits == 3;
    return kernel({x, w1, s1, b1, w3, s3, b3, sorted_w, table.meta, table.hits, Array(limit, mx::float32)},
                  {{rows, topk, 1, n}}, {mx::bfloat16},
                  {n / (sg * rps) * sg * 32, 1, table.meta.shape(0)},
                  {sg * 32, 1, 1},
                  {{"BITS", bits}, {"GS", group_size}, {"V", v}, {"K_IN", k}, {"N_OUT", n}, {"TOPK", topk},
                   {"SG", sg}, {"RPS", rps}, {"USE_LUT", w13_lut}},
                  std::nullopt, false, {})[0];
}

inline constexpr const char* kW13Mxfp4UnionHeader = R"metal(
template <int K, int N, int TOPK, int RPS, int H>
inline void dsv41_w13_mxfp4_tile(const device bfloat* x,
                                 const device uint32_t* w1, const device uint8_t* s1,
                                 const device uint32_t* w3, const device uint8_t* s3,
                                 float4 route_weights, const device uint* hits,
                                 uint expert, uint col, uint lane, float limit,
                                 device bfloat* out) {
    constexpr uint V = 16;
    constexpr uint STEP = 32 * V;
    constexpr uint W_STRIDE = K / 2;
    constexpr uint G_STRIDE = K / 32;
    const size_t row = size_t(expert) * N + col;
    const size_t word = row * W_STRIDE + lane * 8u;
    const size_t group = row * G_STRIDE + (lane >> 1);
    uint routes[H];
    uint inputs[H];
    float gate[H][RPS] = {};
    float up[H][RPS] = {};
    #pragma unroll
    for (uint h = 0; h < H; ++h) {
        routes[h] = hits[h];
        inputs[h] = (routes[h] / TOPK) * K + lane * V;
    }

    for (uint k = 0; k < K; k += STEP) {
        bfloat4 xv[H][4];
        #pragma unroll
        for (uint h = 0; h < H; ++h) {
            const device packed_bfloat4* x4 = (const device packed_bfloat4*)(x + inputs[h] + k);
            xv[h][0] = bfloat4(x4[0]);
            xv[h][1] = bfloat4(x4[1]);
            xv[h][2] = bfloat4(x4[2]);
            xv[h][3] = bfloat4(x4[3]);
        }
        #pragma unroll
        for (uint r = 0; r < RPS; ++r) {
            const size_t offset = word + (k >> 1) + r * W_STRIDE;
            const size_t g_off = group + (k >> 5) + r * G_STRIDE;
            const float gs = dsv41_decode_e8m0(s1[g_off]);
            const float us = dsv41_decode_e8m0(s3[g_off]);
            const ushort4 gw = as_type<ushort4>(*(const device packed_uint2*)((const device uint8_t*)w1 + offset));
            const ushort4 uw = as_type<ushort4>(*(const device packed_uint2*)((const device uint8_t*)w3 + offset));
            float g_dot[H] = {};
            float u_dot[H] = {};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const ushort gq = gw[i];
                const float gd0 = dsv41_decode_fp4_e2m1(uint8_t(gq));
                const float gd1 = dsv41_decode_fp4_e2m1(uint8_t(gq >> 4));
                const float gd2 = dsv41_decode_fp4_e2m1(uint8_t(gq >> 8));
                const float gd3 = dsv41_decode_fp4_e2m1(uint8_t(gq >> 12));
                const ushort uq = uw[i];
                const float ud0 = dsv41_decode_fp4_e2m1(uint8_t(uq));
                const float ud1 = dsv41_decode_fp4_e2m1(uint8_t(uq >> 4));
                const float ud2 = dsv41_decode_fp4_e2m1(uint8_t(uq >> 8));
                const float ud3 = dsv41_decode_fp4_e2m1(uint8_t(uq >> 12));
                #pragma unroll
                for (uint h = 0; h < H; ++h) {
                    const float4 xf = float4(xv[h][i]);
                    g_dot[h] += (xf.x * gd0 + xf.y * gd1 + xf.z * gd2 + xf.w * gd3);
                    u_dot[h] += (xf.x * ud0 + xf.y * ud1 + xf.z * ud2 + xf.w * ud3);
                }
            }
            #pragma unroll
            for (uint h = 0; h < H; ++h) {
                gate[h][r] += gs * g_dot[h];
                up[h][r] += us * u_dot[h];
            }
        }
    }
    #pragma unroll
    for (uint h = 0; h < H; ++h) {
        #pragma unroll
        for (uint r = 0; r < RPS; ++r) {
            const float g = simd_sum(gate[h][r]);
            const float u = simd_sum(up[h][r]);
            if (lane == 0) out[size_t(routes[h]) * N + col + r] =
                dsv41_swiglu_clamped_weighted_bf16(g, u, route_weights[h], limit);
        }
    }
}
)metal";

inline Array project_w13_swiglu_mxfp4_union(const Array& x,
                                            const Array& w1, const Array& s1,
                                            const Array& w3, const Array& s3,
                                            const Array& sorted_w, const Array& table,
                                            float limit) {
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_moe_w13_mxfp4_union",
        {"x", "w1", "s1", "w3", "s3", "sw", "table", "limit_arr"},
        {"out"}, R"metal(
const device uint* entry = table + threadgroup_position_in_grid.z * TABLE_STRIDE;
const uint count = entry[0];
if (count == 0) return;
const uint col = (threadgroup_position_in_grid.x * SG + simdgroup_index_in_threadgroup) * RPS;
const uint lane = thread_index_in_simdgroup;
const uint expert = entry[1];
const device uint* hits = entry + 2;
uint h = 0;
for (; h + 3 < count; h += 4) {
    const float4 route_weights(sw[hits[h]], sw[hits[h + 1]], sw[hits[h + 2]], sw[hits[h + 3]]);
    dsv41_w13_mxfp4_tile<K_IN, N_OUT, TOPK, RPS, 4>(
        x, w1, s1, w3, s3, route_weights, hits + h, expert, col, lane, limit_arr, out);
}
for (; h + 1 < count; h += 2) {
    const float4 route_weights(sw[hits[h]], sw[hits[h + 1]], 0.0f, 0.0f);
    dsv41_w13_mxfp4_tile<K_IN, N_OUT, TOPK, RPS, 2>(
        x, w1, s1, w3, s3, route_weights, hits + h, expert, col, lane, limit_arr, out);
}
if (h < count) {
    const float4 route_weights(sw[hits[h]], 0.0f, 0.0f, 0.0f);
    dsv41_w13_mxfp4_tile<K_IN, N_OUT, TOPK, RPS, 1>(
        x, w1, s1, w3, s3, route_weights, hits + h, expert, col, lane, limit_arr, out);
}
)metal", std::string(kMoeQuantHeader) + kW13Mxfp4UnionHeader);
    const int rows = sorted_w.shape(0);
    const int topk = sorted_w.shape(1);
    const int k = x.shape(1);
    const int n = w1.shape(1);
    constexpr int sg = 4;
    constexpr int rps = 2;
    return kernel({x, w1, s1, w3, s3, sorted_w, table, Array(limit, mx::float32)},
                  {{rows, topk, 1, n}}, {mx::bfloat16},
                  {n / (sg * rps) * sg * 32, 1, std::min(rows * topk, w1.shape(0))},
                  {sg * 32, 1, 1},
                  {{"K_IN", k}, {"N_OUT", n}, {"TOPK", topk}, {"TABLE_STRIDE", kMaxTableStride},
                   {"SG", sg}, {"RPS", rps}},
                  std::nullopt, false, {})[0];
}

inline Array project_w13_swiglu_mxfp4_union_compact(const Array& x,
                                                    const Array& w1, const Array& s1,
                                                    const Array& w3, const Array& s3,
                                                    const Array& sorted_w, const CompactRouteTable& table,
                                                    float limit) {
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_moe_w13_mxfp4_union_compact",
        {"x", "w1", "s1", "w3", "s3", "sw", "meta", "route_hits", "limit_arr"},
        {"out"}, R"metal(
const uint base = threadgroup_position_in_grid.z * 3u;
const uint count = meta[base];
if (count == 0) return;
const uint col = (threadgroup_position_in_grid.x * SG + simdgroup_index_in_threadgroup) * RPS;
const uint lane = thread_index_in_simdgroup;
const uint expert = meta[base + 1u];
const device uint* hits = route_hits + meta[base + 2u];
uint h = 0;
for (; h + 3 < count; h += 4) {
    const float4 route_weights(sw[hits[h]], sw[hits[h + 1]], sw[hits[h + 2]], sw[hits[h + 3]]);
    dsv41_w13_mxfp4_tile<K_IN, N_OUT, TOPK, RPS, 4>(
        x, w1, s1, w3, s3, route_weights, hits + h, expert, col, lane, limit_arr, out);
}
for (; h + 1 < count; h += 2) {
    const float4 route_weights(sw[hits[h]], sw[hits[h + 1]], 0.0f, 0.0f);
    dsv41_w13_mxfp4_tile<K_IN, N_OUT, TOPK, RPS, 2>(
        x, w1, s1, w3, s3, route_weights, hits + h, expert, col, lane, limit_arr, out);
}
if (h < count) {
    const float4 route_weights(sw[hits[h]], 0.0f, 0.0f, 0.0f);
    dsv41_w13_mxfp4_tile<K_IN, N_OUT, TOPK, RPS, 1>(
        x, w1, s1, w3, s3, route_weights, hits + h, expert, col, lane, limit_arr, out);
}
)metal", std::string(kMoeQuantHeader) + kW13Mxfp4UnionHeader);
    const int rows = sorted_w.shape(0);
    const int topk = sorted_w.shape(1);
    const int k = x.shape(1);
    const int n = w1.shape(1);
    constexpr int sg = 4;
    constexpr int rps = 2;
    return kernel({x, w1, s1, w3, s3, sorted_w, table.meta, table.hits, Array(limit, mx::float32)},
                  {{rows, topk, 1, n}}, {mx::bfloat16},
                  {n / (sg * rps) * sg * 32, 1, table.meta.shape(0)},
                  {sg * 32, 1, 1},
                  {{"K_IN", k}, {"N_OUT", n}, {"TOPK", topk}, {"SG", sg}, {"RPS", rps}},
                  std::nullopt, false, {})[0];
}

inline constexpr const char* kW2UnionHeader = R"metal(
template <int BITS, int GS, int V, int K, int RPS, int H, bool USE_LUT>
inline void dsv41_w2_block(const device bfloat* x, const device uint8_t* w,
                           const device bfloat* s, const device bfloat* b,
                           const thread size_t (&inputs)[H], uint k, thread float (&acc)[H][RPS],
                           const threadgroup float2* lut6) {
    constexpr size_t W_STRIDE = size_t(K) * size_t(BITS) / 8;
    constexpr size_t G_STRIDE = size_t(K) / size_t(GS);
    float values[H][V];
    float sums[H];
    #pragma unroll
    for (uint h = 0; h < H; ++h) {
        sums[h] = dsv41_load_vec<BITS, V>(x + inputs[h] + k, values[h]);
    }
    #pragma unroll
    for (uint r = 0; r < RPS; ++r) {
        Dsv41Packed<BITS, V> packed;
        packed.load(w + size_t(r) * W_STRIDE);
        const float scale = float(s[size_t(r) * G_STRIDE]);
        const float bias = float(b[size_t(r) * G_STRIDE]);
        #pragma unroll
        for (uint h = 0; h < H; ++h) {
            acc[h][r] += packed.dot(values[h], scale, bias, sums[h], lut6, USE_LUT);
        }
    }
}

template <int BITS, int GS, int V, int K, int N, int RPS, int H, bool USE_LUT>
inline void dsv41_w2_tile(const device bfloat* x, const device uint32_t* w,
                          const device bfloat* s, const device bfloat* b,
                          const device uint* hits, uint expert, uint col, uint lane,
                          device bfloat* out, const threadgroup float2* lut6) {
    constexpr uint STEP = 32 * V;
    constexpr uint K_ALIGNED = K / STEP * STEP;
    constexpr size_t W_STRIDE = size_t(K) * size_t(BITS) / 8;
    constexpr size_t G_STRIDE = size_t(K) / size_t(GS);
    const size_t row = size_t(expert) * size_t(N) + size_t(col);
    const device uint8_t* wl = (const device uint8_t*)w + row * W_STRIDE + size_t(lane) * size_t(V * BITS / 8);
    const size_t group = row * G_STRIDE + size_t(lane / (GS / V));
    uint routes[H];
    size_t inputs[H];
    float acc[H][RPS] = {};
    #pragma unroll
    for (uint h = 0; h < H; ++h) {
        routes[h] = hits[h];
        inputs[h] = size_t(routes[h]) * size_t(K) + size_t(lane * V);
    }
    for (uint k = 0; k < K_ALIGNED; k += STEP) {
        dsv41_w2_block<BITS, GS, V, K, RPS, H, USE_LUT>(
            x, wl + size_t(k) * size_t(BITS) / 8, s + group + size_t(k / GS),
            b + group + size_t(k / GS), inputs, k, acc, lut6);
    }
    if constexpr (K_ALIGNED < K) {
        if (lane * V < K - K_ALIGNED) {
            dsv41_w2_block<BITS, GS, V, K, RPS, H, USE_LUT>(
                x, wl + size_t(K_ALIGNED) * size_t(BITS) / 8, s + group + size_t(K_ALIGNED / GS),
                b + group + size_t(K_ALIGNED / GS), inputs, K_ALIGNED, acc, lut6);
        }
    }
    #pragma unroll
    for (uint h = 0; h < H; ++h) {
        #pragma unroll
        for (uint r = 0; r < RPS; ++r) {
            const float value = simd_sum(acc[h][r]);
            if (lane == 0) out[size_t(routes[h]) * size_t(N) + size_t(col + r)] = bfloat(value);
        }
    }
}
)metal";

inline Array project_w2_union(const Array& wact, const Array& w, const Array& s,
                              const Array& b, const Array& table, int bits, bool use_lut,
                              int group_size) {
    ++w2_union_calls;
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_moe_w2_union", {"x", "w", "s", "b", "table"}, {"out"}, R"metal(
const device uint* entry = table + threadgroup_position_in_grid.z * TABLE_STRIDE;
const uint count = entry[0];
if (count == 0) return;
threadgroup float2 lut6[(USE_LUT && BITS == 3) ? 64 : 1];
if constexpr (USE_LUT && BITS == 3) {
    const uint tid = thread_index_in_threadgroup;
    if (tid < 64) {
        lut6[tid] = float2(tid & 7, tid & 56);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
const uint col = (threadgroup_position_in_grid.x * SG + simdgroup_index_in_threadgroup) * RPS;
const uint lane = thread_index_in_simdgroup;
const uint expert = entry[1];
const device uint* hits = entry + 2;
uint h = 0;
for (; h + 1 < count; h += 2) {
    dsv41_w2_tile<BITS, GS, V, K_IN, N_OUT, RPS, 2, USE_LUT>(
        x, w, s, b, hits + h, expert, col, lane, out, lut6);
}
if (h < count) {
    dsv41_w2_tile<BITS, GS, V, K_IN, N_OUT, RPS, 1, USE_LUT>(
        x, w, s, b, hits + h, expert, col, lane, out, lut6);
}
)metal", std::string(kMoeQuantHeader) + kPackedQuantHeader + kW2UnionHeader);
    const int rows = wact.shape(0);
    const int topk = wact.shape(1);
    const int k = wact.shape(-1);
    const int n = w.shape(1);
    const int v = affine_values_per_thread(bits, group_size, k);
    const bool w2_lut = use_lut && bits == 3 && v == 16;
    constexpr int rps = 4;
    const int sg = w2_lut ? 4 : ((n % (8 * rps) == 0) ? 8 : 4);
    return kernel({wact, w, s, b, table}, {{rows, topk, n}}, {mx::bfloat16},
                  {n / (sg * rps) * sg * 32, 1, std::min(rows * topk, w.shape(0))},
                  {sg * 32, 1, 1},
                  {{"BITS", bits}, {"GS", group_size}, {"V", v}, {"K_IN", k}, {"N_OUT", n},
                   {"TABLE_STRIDE", kMaxTableStride}, {"SG", sg}, {"RPS", rps}, {"USE_LUT", w2_lut}},
                  std::nullopt, false, {})[0];
}

inline Array project_w2_union_compact(const Array& wact, const Array& w, const Array& s,
                                      const Array& b, const CompactRouteTable& table, int bits,
                                      bool use_lut, int group_size) {
    ++w2_compact_calls;
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_moe_w2_union_compact", {"x", "w", "s", "b", "meta", "route_hits"}, {"out"}, R"metal(
const uint base = threadgroup_position_in_grid.z * 3u;
const uint count = meta[base];
if (count == 0) return;
threadgroup float2 lut6[(USE_LUT && BITS == 3) ? 64 : 1];
if constexpr (USE_LUT && BITS == 3) {
    const uint tid = thread_index_in_threadgroup;
    if (tid < 64) {
        lut6[tid] = float2(tid & 7, tid & 56);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
const uint col = (threadgroup_position_in_grid.x * SG + simdgroup_index_in_threadgroup) * RPS;
const uint lane = thread_index_in_simdgroup;
const uint expert = meta[base + 1u];
const device uint* hits = route_hits + meta[base + 2u];
uint h = 0;
for (; h + 1 < count; h += 2) {
    dsv41_w2_tile<BITS, GS, V, K_IN, N_OUT, RPS, 2, USE_LUT>(
        x, w, s, b, hits + h, expert, col, lane, out, lut6);
}
if (h < count) {
    dsv41_w2_tile<BITS, GS, V, K_IN, N_OUT, RPS, 1, USE_LUT>(
        x, w, s, b, hits + h, expert, col, lane, out, lut6);
}
)metal", std::string(kMoeQuantHeader) + kPackedQuantHeader + kW2UnionHeader);
    const int rows = wact.shape(0);
    const int topk = wact.shape(1);
    const int k = wact.shape(-1);
    const int n = w.shape(1);
    const int v = affine_values_per_thread(bits, group_size, k);
    const bool w2_lut = use_lut && bits == 3 && v == 16;
    constexpr int rps = 4;
    const int sg = w2_lut ? 4 : ((n % (8 * rps) == 0) ? 8 : 4);
    return kernel({wact, w, s, b, table.meta, table.hits}, {{rows, topk, n}}, {mx::bfloat16},
                  {n / (sg * rps) * sg * 32, 1, table.meta.shape(0)},
                  {sg * 32, 1, 1},
                  {{"BITS", bits}, {"GS", group_size}, {"V", v}, {"K_IN", k}, {"N_OUT", n},
                   {"SG", sg}, {"RPS", rps}, {"USE_LUT", w2_lut}},
                  std::nullopt, false, {})[0];
}

inline constexpr const char* kW2Mxfp4UnionHeader = R"metal(
template <int V, int K, int RPS, int H>
inline void dsv41_w2_mxfp4_block(const device bfloat* x, const device uint8_t* w,
                                 const device uint8_t* s,
                                 const thread uint (&inputs)[H], uint k,
                                 thread float (&acc)[H][RPS]) {
    constexpr uint W_STRIDE = K / 2;
    constexpr uint G_STRIDE = K / 32;
    constexpr int Q_COUNT = V / 4;
    bfloat4 xv[H][Q_COUNT];
    #pragma unroll
    for (uint h = 0; h < H; ++h) {
        const device packed_bfloat4* x4 = (const device packed_bfloat4*)(x + inputs[h] + k);
        #pragma unroll
        for (int i = 0; i < Q_COUNT; ++i) {
            xv[h][i] = bfloat4(x4[i]);
        }
    }
    #pragma unroll
    for (uint r = 0; r < RPS; ++r) {
        const float scale = dsv41_decode_e8m0(s[r * G_STRIDE]);
        ushort q[Q_COUNT];
        if constexpr (V == 16) {
            const ushort4 qw = as_type<ushort4>(*(const device packed_uint2*)(w + r * W_STRIDE));
            q[0] = qw[0]; q[1] = qw[1]; q[2] = qw[2]; q[3] = qw[3];
        } else {
            const ushort2 qw = as_type<ushort2>(*(const device uint32_t*)(w + r * W_STRIDE));
            q[0] = qw[0]; q[1] = qw[1];
        }
        float dot[H] = {};
        #pragma unroll
        for (int i = 0; i < Q_COUNT; ++i) {
            const ushort qi = q[i];
            const float d0 = dsv41_decode_fp4_e2m1(uint8_t(qi));
            const float d1 = dsv41_decode_fp4_e2m1(uint8_t(qi >> 4));
            const float d2 = dsv41_decode_fp4_e2m1(uint8_t(qi >> 8));
            const float d3 = dsv41_decode_fp4_e2m1(uint8_t(qi >> 12));
            #pragma unroll
            for (uint h = 0; h < H; ++h) {
                const float4 xf = float4(xv[h][i]);
                dot[h] += (xf.x * d0 + xf.y * d1 + xf.z * d2 + xf.w * d3);
            }
        }
        #pragma unroll
        for (uint h = 0; h < H; ++h) {
            acc[h][r] += scale * dot[h];
        }
    }
}

template <int V, int K, int N, int RPS, int H>
inline void dsv41_w2_mxfp4_tile(const device bfloat* x, const device uint32_t* w,
                                const device uint8_t* s, const device uint* hits,
                                uint expert, uint col, uint lane, device bfloat* out) {
    constexpr uint STEP = 32 * V;
    constexpr uint K_ALIGNED = K / STEP * STEP;
    const size_t row = size_t(expert) * N + col;
    const device uint8_t* wl = (const device uint8_t*)w + row * (K / 2) + lane * (V / 2);
    const size_t group = row * (K / 32) + lane / (32 / V);
    uint routes[H];
    uint inputs[H];
    float acc[H][RPS] = {};
    #pragma unroll
    for (uint h = 0; h < H; ++h) {
        routes[h] = hits[h];
        inputs[h] = routes[h] * K + lane * V;
    }
    for (uint k = 0; k < K_ALIGNED; k += STEP) {
        dsv41_w2_mxfp4_block<V, K, RPS, H>(x, wl + (k >> 1), s + group + (k >> 5), inputs, k, acc);
    }
    if constexpr (K_ALIGNED < K) {
        if (lane * V < K - K_ALIGNED) {
            dsv41_w2_mxfp4_block<V, K, RPS, H>(
                x, wl + (K_ALIGNED >> 1), s + group + (K_ALIGNED >> 5), inputs, K_ALIGNED, acc);
        }
    }
    #pragma unroll
    for (uint h = 0; h < H; ++h) {
        #pragma unroll
        for (uint r = 0; r < RPS; ++r) {
            const float value = simd_sum(acc[h][r]);
            if (lane == 0) out[size_t(routes[h]) * N + col + r] = bfloat(value);
        }
    }
}
)metal";

inline Array project_w2_mxfp4_union(const Array& wact, const Array& w, const Array& s,
                                    const Array& table) {
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_moe_w2_mxfp4_union", {"x", "w", "s", "table"}, {"out"}, R"metal(
const device uint* entry = table + threadgroup_position_in_grid.z * TABLE_STRIDE;
const uint count = entry[0];
if (count == 0) return;
const uint col = (threadgroup_position_in_grid.x * SG + simdgroup_index_in_threadgroup) * RPS;
const uint lane = thread_index_in_simdgroup;
const uint expert = entry[1];
const device uint* hits = entry + 2;
uint h = 0;
for (; h + 3 < count; h += 4) {
    dsv41_w2_mxfp4_tile<V, K_IN, N_OUT, RPS, 4>(x, w, s, hits + h, expert, col, lane, out);
}
for (; h + 1 < count; h += 2) {
    dsv41_w2_mxfp4_tile<V, K_IN, N_OUT, RPS, 2>(x, w, s, hits + h, expert, col, lane, out);
}
if (h < count) {
    dsv41_w2_mxfp4_tile<V, K_IN, N_OUT, RPS, 1>(x, w, s, hits + h, expert, col, lane, out);
}
)metal", std::string(kMoeQuantHeader) + kW2Mxfp4UnionHeader);
    const int rows = wact.shape(0);
    const int topk = wact.shape(1);
    const int k = wact.shape(-1);
    const int n = w.shape(1);
    const int v = (k % 512 == 0) ? 16 : 8;
    constexpr int rps = 4;
    const int sg = (n % (8 * rps) == 0) ? 8 : 4;
    return kernel({wact, w, s, table}, {{rows, topk, n}}, {mx::bfloat16},
                  {n / (sg * rps) * sg * 32, 1, std::min(rows * topk, w.shape(0))},
                  {sg * 32, 1, 1},
                  {{"V", v}, {"K_IN", k}, {"N_OUT", n},
                   {"TABLE_STRIDE", kMaxTableStride}, {"SG", sg}, {"RPS", rps}},
                  std::nullopt, false, {})[0];
}

inline Array project_w2_mxfp4_union_compact(const Array& wact, const Array& w, const Array& s,
                                            const CompactRouteTable& table) {
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_moe_w2_mxfp4_union_compact", {"x", "w", "s", "meta", "route_hits"}, {"out"}, R"metal(
const uint base = threadgroup_position_in_grid.z * 3u;
const uint count = meta[base];
if (count == 0) return;
const uint col = (threadgroup_position_in_grid.x * SG + simdgroup_index_in_threadgroup) * RPS;
const uint lane = thread_index_in_simdgroup;
const uint expert = meta[base + 1u];
const device uint* hits = route_hits + meta[base + 2u];
uint h = 0;
for (; h + 3 < count; h += 4) {
    dsv41_w2_mxfp4_tile<V, K_IN, N_OUT, RPS, 4>(x, w, s, hits + h, expert, col, lane, out);
}
for (; h + 1 < count; h += 2) {
    dsv41_w2_mxfp4_tile<V, K_IN, N_OUT, RPS, 2>(x, w, s, hits + h, expert, col, lane, out);
}
if (h < count) {
    dsv41_w2_mxfp4_tile<V, K_IN, N_OUT, RPS, 1>(x, w, s, hits + h, expert, col, lane, out);
}
)metal", std::string(kMoeQuantHeader) + kW2Mxfp4UnionHeader);
    const int rows = wact.shape(0);
    const int topk = wact.shape(1);
    const int k = wact.shape(-1);
    const int n = w.shape(1);
    const int v = (k % 512 == 0) ? 16 : 8;
    constexpr int rps = 4;
    const int sg = (n % (8 * rps) == 0) ? 8 : 4;
    return kernel({wact, w, s, table.meta, table.hits}, {{rows, topk, n}}, {mx::bfloat16},
                  {n / (sg * rps) * sg * 32, 1, table.meta.shape(0)},
                  {sg * 32, 1, 1},
                  {{"V", v}, {"K_IN", k}, {"N_OUT", n}, {"SG", sg}, {"RPS", rps}},
                  std::nullopt, false, {})[0];
}

inline bool has_packed_affine(const Weights& weights, const std::string& key) {
    return !weights.is_iq4_nl(key) && weights.affine(key) && !weights.global_scale(key) &&
           weights.has(key + ".weight") && weights.has(key + ".scales") && weights.has(key + ".biases");
}

inline bool has_packed_mxfp4(const Weights& weights, const std::string& key) {
    return !weights.is_iq4_nl(key) && weights.mode(key) == QuantMode::mxfp4 && !weights.global_scale(key) &&
           !weights.has(key + ".biases") && weights.has(key + ".weight") && weights.has(key + ".scales");
}

inline constexpr bool supported_affine_group(int group_size) {
    return group_size == 32 || group_size == 64 || group_size == 128;
}

inline constexpr bool supported_affine_spec(int bits, int group_size, int rows) {
    if (bits == 2 || bits == 3) {
        return supported_affine_group(group_size);
    }
    if (!supported_affine_group(group_size)) {
        return false;
    }
    if (rows == 1) {
        return bits == 5 || bits == 6;
    }
    return bits == 4 || bits == 5 || bits == 6 || bits == 8;
}

inline bool packed_affine_layout(const Weights& weights, const std::string& key,
                                 int experts, int n, int k, int bits, int group_size) {
    if (experts <= 0 || n <= 0 || k <= 0 || group_size <= 0 ||
        (k % group_size) != 0 || (static_cast<int64_t>(k) * bits) % 32 != 0) {
        return false;
    }
    const int64_t packed_cols = (static_cast<int64_t>(k) * bits) / 32;
    if (packed_cols > INT32_MAX) {
        return false;
    }
    const mx::Shape packed_shape{experts, n, static_cast<int>(packed_cols)};
    const mx::Shape affine_shape{experts, n, k / group_size};
    const auto valid = [](const Array& a, mx::Dtype dtype, const mx::Shape& shape) {
        return a.dtype() == dtype && a.shape() == shape && a.flags().row_contiguous;
    };
    return valid(weights.get(key + ".weight"), mx::uint32, packed_shape) &&
           valid(weights.get(key + ".scales"), mx::bfloat16, affine_shape) &&
           valid(weights.get(key + ".biases"), mx::bfloat16, affine_shape);
}

inline bool packed_mxfp4_layout(const Weights& weights, const std::string& key,
                                int experts, int n, int k) {
    if (k <= 0 || (k % 32) != 0) {
        return false;
    }
    const mx::Shape packed_shape{experts, n, k / 8};
    const mx::Shape scale_shape{experts, n, k / 32};
    const auto valid = [](const Array& a, mx::Dtype dtype, const mx::Shape& shape) {
        return a.dtype() == dtype && a.shape() == shape && a.flags().row_contiguous;
    };
    return valid(weights.get(key + ".weight"), mx::uint32, packed_shape) &&
           valid(weights.get(key + ".scales"), mx::uint8, scale_shape);
}

struct W13Layout {
    QuantMode mode;
    int bits;
    int group_size;
};

inline std::optional<W13Layout> check_layout(const Array& x,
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
    const bool width_ok = (w == 1) || (w >= 2 && w <= kMaxPrefillRows && batch_enabled());
    if (!width_ok || topk < 1 || topk > kMaxTopK ||
        sorted_idx.shape(0) != w || sorted_w.shape(0) != w || sorted_w.shape(1) != topk) {
        return std::nullopt;
    }
    if (k_in < 512 || (k_in % 512) != 0) {
        return std::nullopt;
    }

    const std::string k1 = ep + ".w1";
    const std::string k3 = ep + ".w3";
    const bool is_affine = has_packed_affine(weights, k1) && has_packed_affine(weights, k3);
    const bool is_mxfp4 = !is_affine && has_packed_mxfp4(weights, k1) && has_packed_mxfp4(weights, k3);
    if (!is_affine && !is_mxfp4) {
        return std::nullopt;
    }

    const auto q1 = weights.quant(k1);
    const auto q3 = weights.quant(k3);
    if (is_affine) {
        if (q1.group_size != q3.group_size || q1.bits != q3.bits ||
            !supported_affine_spec(q1.bits, q1.group_size, w)) {
            return std::nullopt;
        }
    } else {
        if (q1.group_size != 32 || q3.group_size != 32 || q1.bits != 4 || q3.bits != 4) {
            return std::nullopt;
        }
    }

    const auto& w1_w = weights.get(k1 + ".weight");
    if (w1_w.ndim() != 3) {
        return std::nullopt;
    }
    const int experts = w1_w.shape(0);
    const int inter = w1_w.shape(1);
    if (experts <= 0 || (w > kSmallMaxRows && experts > kCompactMaxExperts) ||
        inter < 256 || inter % 256 != 0) {
        return std::nullopt;
    }
    if (is_affine) {
        if (!packed_affine_layout(weights, k1, experts, inter, k_in, q1.bits, q1.group_size) ||
            !packed_affine_layout(weights, k3, experts, inter, k_in, q3.bits, q3.group_size)) {
            return std::nullopt;
        }
        return W13Layout{QuantMode::affine, q1.bits, q1.group_size};
    }
    if (!packed_mxfp4_layout(weights, k1, experts, inter, k_in) ||
        !packed_mxfp4_layout(weights, k3, experts, inter, k_in)) {
        return std::nullopt;
    }
    return W13Layout{QuantMode::mxfp4, 4, 32};
}

// Set VESPERFORGE_DSV41_MOE_LUT=0 to disable the 3-bit decode lookup table.
inline bool moe_lut_enabled() {
    const char* env = std::getenv("VESPERFORGE_DSV41_MOE_LUT");
    return !env || std::strcmp(env, "0") != 0;
}

// Production shapes measured against the unsorted gather_qmm path.
inline constexpr bool measured_extension(int rows, W13Layout w13, Quant w2, bool rotated) {
    const bool wide = rows == 129 || rows == 160 || rows == 192 || rows == 224 || rows == kMaxPrefillRows;
    const bool compact_tail = rows >= 129 && rows <= kMaxPrefillRows;
    if (w13.group_size != w2.group_size) {
        return false;
    }
    if (w13.mode == QuantMode::mxfp4) {
        return compact_tail && !rotated && w2.bits == 4;
    }
    if (compact_tail && w13.mode == QuantMode::affine && w13.group_size == 128 && rotated &&
        ((w13.bits == 2 && (w2.bits == 2 || w2.bits == 3 || w2.bits == 4)) ||
         (w13.bits == 3 && (w2.bits == 3 || w2.bits == 4 || (w2.bits == 6 && rows <= 192))))) {
        return true;
    }
    if (compact_tail && w13.mode == QuantMode::affine && w13.group_size == 128 && rotated &&
        ((w13.bits == 3 && w2.bits == 6 && rows >= 193) ||
         (w13.bits == 4 && w2.bits == 4) ||
         (w13.bits == 4 && w2.bits == 6) ||
         (w13.bits == 5 && w2.bits == 5) ||
         (w13.bits == 5 && w2.bits == 6))) {
        return true;
    }
    if (compact_tail && w13.mode == QuantMode::affine && w13.group_size == 128 && rotated &&
        w13.bits == 6 && w2.bits == 6) {
        return true;
    }
    if (compact_tail && w13.mode == QuantMode::affine && w13.group_size == 128 && rotated &&
        w13.bits == 8 && w2.bits == 8) {
        return true;
    }
    // Compact union bands measured at both routing distributions.
    if (w13.mode == QuantMode::affine && rows > kSmallMaxRows && rows <= kMaxRows &&
        (w13.group_size == 32 || w13.group_size == 128)) {
        if (w13.bits == 2 && w2.bits == 2) {
            if (w13.group_size == 32) {
                if (rows == 17 || (rotated ? rows == 96 || rows == 128 : rows == 33 || rows >= 65)) {
                    return true;
                }
            } else if (rotated ? rows == 24 || rows >= 32 :
                       rows <= 33 || rows == 48 || rows == 65 || rows == 96) {
                return true;
            }
        }
        if ((rows == 96 || rows == 128) &&
            ((w13.bits == 2 && (w2.bits == 3 || w2.bits == 4)) ||
             (rotated && w13.bits == 3 && (w2.bits == 3 || w2.bits == 4 || w2.bits == 6)))) {
            return true;
        }
        if (rows == 17 && rotated && w13.group_size == 32 && w13.bits == 3 && w2.bits == 3) {
            return true;
        }
    }
    // Short-row bands keep single, union, and compact union measurements separate.
    if (w13.mode == QuantMode::affine) {
        if (w13.group_size == 32 && !rotated) {
            if (w13.bits == 2 && w2.bits == 2 &&
                (rows == 1 ||
                 rows == 3 ||
                 (rows >= 5 && rows <= 7) ||
                 (rows >= 9 && rows <= 15))) {
                return true;
            }
            if (w13.bits == 2 && w2.bits == 3 && rows == 3) {
                return true;
            }
            if (w13.bits == 2 && w2.bits == 4 && rows == 9) {
                return true;
            }
            if (w13.bits == 3 && w2.bits == 4 &&
                (rows == 1 ||
                 rows == 2)) {
                return true;
            }
            if (w13.bits == 3 && w2.bits == 6 && rows == 1) {
                return true;
            }
        }
        if (w13.group_size == 32 && rotated) {
            if (w13.bits == 2 && w2.bits == 2 &&
                ((rows >= 2 && rows <= 14) ||
                 rows == 16)) {
                return true;
            }
            if (w13.bits == 2 && w2.bits == 3 && rows == 1) {
                return true;
            }
            if (w13.bits == 2 && w2.bits == 4 &&
                (rows == 1 ||
                 rows == 2)) {
                return true;
            }
            if (w13.bits == 3 && w2.bits == 3 &&
                (rows == 1 ||
                 rows == 2)) {
                return true;
            }
            if (w13.bits == 3 && w2.bits == 4 &&
                (rows == 1 ||
                 (rows >= 2 && rows <= 3) ||
                 rows == 13)) {
                return true;
            }
            if (w13.bits == 3 && w2.bits == 6 && rows == 3) {
                return true;
            }
        }
        if (w13.group_size == 128 && !rotated) {
            if (w13.bits == 2 && w2.bits == 2 && rows == 3) {
                return true;
            }
        }
        if (w13.group_size == 128 && rotated) {
            if (w13.bits == 2 && w2.bits == 2 &&
                ((rows >= 2 && rows <= 5) ||
                 (rows >= 7 && rows <= 8) ||
                 (rows >= 11 && rows <= 16))) {
                return true;
            }
            if (w13.bits == 2 && w2.bits == 3 &&
                (rows == 1 ||
                 rows == 12)) {
                return true;
            }
            if (w13.bits == 2 && w2.bits == 4 &&
                (rows == 1 ||
                 (rows >= 2 && rows <= 3))) {
                return true;
            }
            if (w13.bits == 3 && w2.bits == 3 && rows == 3) {
                return true;
            }
            if (w13.bits == 3 && w2.bits == 4 && rows == 5) {
                return true;
            }
            if (w13.bits == 3 && w2.bits == 6 && rows == 3) {
                return true;
            }
        }
    }
    if (w13.group_size == 64) {
        const bool same_bits = w13.bits == w2.bits;
        const bool mixed_2_3 = w13.bits == 2 && w2.bits == 3;
        const bool mixed_2_4 = w13.bits == 2 && w2.bits == 4;
        if (compact_tail) {
            if ((w13.bits == 3 && (w2.bits == 4 || w2.bits == 6)) ||
                (w2.bits == 6 && (w13.bits == 4 || w13.bits == 5 || (rotated && same_bits))) ||
                (!rotated && same_bits && (w2.bits == 5 || w2.bits == 6 || w2.bits == 8))) {
                return true;
            }
            if (mixed_2_4) {
                return !rotated || rows >= 160;
            }
            if (rotated) {
                if (mixed_2_3 || (same_bits &&
                    (w2.bits == 2 || w2.bits == 4 ||
                     (w2.bits == 3 && rows <= 224) ||
                     (w2.bits == 5 && rows <= 192)))) {
                    return true;
                }
            } else if (mixed_2_3 ||
                       (same_bits && (w2.bits == 2 || w2.bits == 3 || w2.bits == 4))) {
                return true;
            }
        }
        return wide && (mixed_2_3 || (same_bits &&
            (w2.bits == 2 || w2.bits == 3 || w2.bits == 4)));
    }
    if (rotated) {
        return compact_tail && w13.group_size == 32 &&
            ((w13.bits == w2.bits && (w2.bits == 2 || w2.bits == 3 || w2.bits == 4)) ||
             (w13.bits == 2 && (w2.bits == 3 || w2.bits == 4)) ||
             (w13.bits == 3 && (w2.bits == 4 || (w2.bits == 6 && (rows <= 160 || rows >= 193)))) ||
             (w13.bits == 4 && w2.bits == 6) ||
             (w13.bits == 5 && w2.bits == 5) ||
             (w2.bits == 6 && ((w13.bits == 5 && rows >= 193) ||
                               (w13.bits == 6 && rows >= 225))) ||
             (w13.bits == 8 && w2.bits == 8 && rows >= 225));
    }
    if (w13.group_size == 32 && w13.bits == 4 && w2.bits == 6) {
        return compact_tail;
    }
    const bool shared_rows = rows == 4 || rows == 16 || rows == 32 || rows == 64 || rows == 128;
    if (w13.group_size == 32 && w13.bits == 3 && w2.bits == 4) {
        return shared_rows || compact_tail;
    }
    if (w13.bits != w2.bits) {
        return false;
    }
    const bool grouped_wide = w13.group_size == 32 ? wide : rows == kMaxPrefillRows;
    if (w13.bits == 2) {
        return shared_rows || rows == 2 || rows == 8 || grouped_wide;
    }
    return w13.bits == 3 &&
        (shared_rows || rows == 8 || grouped_wide ||
         (w13.group_size == 32 && (rows == 1 || rows == 2)));
}

// Compute routed expert down outputs [R, topk, hidden] in BF16 up to R=255
// for measured DeepSeek-V4.1 banks (up to R=128 for the existing route).
// (set VESPERFORGE_DSV41_MOE_FUSED_BATCH=0 to restrict to one row), matching stock
// gather_qmm + swiglu_clamped * sorted_w + gather_qmm bit for bit. `x` feeds both w1 and w3
// (rotated when the bank is), and `down` rotates the weighted activations before w2.
inline std::optional<Array> project_routed(const Array& x,
                                           const Array& sorted_idx,
                                           const Array& sorted_w,
                                           const Weights& weights,
                                           const std::string& ep,
                                           float swiglu_limit,
                                           const oqh::Mask* down = nullptr) {
    const auto w13 = check_layout(x, sorted_idx, sorted_w, weights, ep);
    if (!w13) {
        return std::nullopt;
    }
    const std::string k1 = ep + ".w1";
    const std::string k3 = ep + ".w3";
    const std::string k2 = ep + ".w2";
    const auto& w1_w = weights.get(k1 + ".weight");
    const int rows = x.shape(0);
    const bool extended = rows > kMaxRows ||
        (w13->mode == QuantMode::affine && w13->bits <= 3 && w13->group_size != 64);
    if (extended) {
        if (x.shape(1) != 5120 || w1_w.shape(1) != 2304 ||
            w1_w.shape(0) != 384 || sorted_idx.shape(1) != 6) {
            return std::nullopt;
        }
        const auto q2 = weights.quant(k2);
        if (!measured_extension(rows, *w13, q2, down != nullptr)) {
            return std::nullopt;
        }
        const bool down_valid = w13->mode == QuantMode::affine
            ? has_packed_affine(weights, k2) &&
                packed_affine_layout(weights, k2, 384, 5120, 2304, q2.bits, q2.group_size)
            : has_packed_mxfp4(weights, k2) && packed_mxfp4_layout(weights, k2, 384, 5120, 2304);
        if (!down_valid) {
            return std::nullopt;
        }
    }
    const auto& w1_s = weights.get(k1 + ".scales");
    const auto& w3_w = weights.get(k3 + ".weight");
    const auto& w3_s = weights.get(k3 + ".scales");

    ++calls;
    const bool use_lut = moe_lut_enabled();
    std::optional<Array> table;
    std::optional<CompactRouteTable> compact_table;
    auto wact = [&] {
        if (w13->mode == QuantMode::mxfp4) {
            if (x.shape(0) == 1) {
                profile_eval(ProfilePhase::moe_take, x, sorted_idx, sorted_w);
                return project_w13_swiglu_mxfp4_single(
                    x, w1_w, w1_s, w3_w, w3_s, sorted_idx, sorted_w, swiglu_limit);
            }
            if (x.shape(0) <= kSmallMaxRows) {
                table = expert_union(sorted_idx);
                profile_eval(ProfilePhase::moe_take, x, sorted_idx, sorted_w, *table);
                return project_w13_swiglu_mxfp4_union(
                    x, w1_w, w1_s, w3_w, w3_s, sorted_w, *table, swiglu_limit);
            }
            compact_table = expert_union_compact(sorted_idx, w1_w.shape(0));
            profile_eval(ProfilePhase::moe_take, x, sorted_idx, sorted_w, compact_table->meta, compact_table->hits);
            return project_w13_swiglu_mxfp4_union_compact(
                x, w1_w, w1_s, w3_w, w3_s, sorted_w, *compact_table, swiglu_limit);
        }
        const auto& w1_b = weights.get(k1 + ".biases");
        const auto& w3_b = weights.get(k3 + ".biases");
        if (x.shape(0) == 1) {
            profile_eval(ProfilePhase::moe_take, x, sorted_idx, sorted_w);
            return project_w13_swiglu_single(x, w1_w, w1_s, w1_b, w3_w, w3_s, w3_b,
                                             sorted_idx, sorted_w, w13->bits, swiglu_limit, use_lut,
                                             w13->group_size);
        }
        if (x.shape(0) <= kSmallMaxRows) {
            table = expert_union(sorted_idx);
            profile_eval(ProfilePhase::moe_take, x, sorted_idx, sorted_w, *table);
            return project_w13_swiglu_union(x, w1_w, w1_s, w1_b, w3_w, w3_s, w3_b, sorted_w, *table,
                                            w13->bits, swiglu_limit, use_lut, w13->group_size);
        }
        compact_table = expert_union_compact(sorted_idx, w1_w.shape(0));
        profile_eval(ProfilePhase::moe_take, x, sorted_idx, sorted_w, compact_table->meta, compact_table->hits);
        return project_w13_swiglu_union_compact(x, w1_w, w1_s, w1_b, w3_w, w3_s, w3_b, sorted_w, *compact_table,
                                                w13->bits, swiglu_limit, use_lut, w13->group_size);
    }();
    if (down) {
        wact = oqh::fwht(wact, *down);
    }
    profile_eval(ProfilePhase::moe_w13, wact);
    auto output = [&] {
        if (table || compact_table) {
            if (has_packed_affine(weights, k2)) {
                const auto q = weights.quant(k2);
                const int w2_k = wact.shape(-1);
                const bool grouped_low_bit = q.bits <= 3 && q.group_size != 64;
                if ((extended || !grouped_low_bit) && supported_affine_spec(q.bits, q.group_size, rows)) {
                    const int w2_v = affine_values_per_thread(q.bits, q.group_size, w2_k);
                    if (w2_k % w2_v == 0 && q.group_size % w2_v == 0 &&
                        packed_affine_layout(weights, k2, w1_w.shape(0), x.shape(1), w2_k, q.bits, q.group_size)) {
                        const auto& w2_w = weights.get(k2 + ".weight");
                        const auto& w2_s = weights.get(k2 + ".scales");
                        const auto& w2_b = weights.get(k2 + ".biases");
                        if (table) {
                            return project_w2_union(wact, w2_w, w2_s, w2_b, *table, q.bits, use_lut, q.group_size);
                        }
                        return project_w2_union_compact(wact, w2_w, w2_s, w2_b, *compact_table, q.bits, use_lut, q.group_size);
                    }
                }
            } else if (has_packed_mxfp4(weights, k2)) {
                const auto q = weights.quant(k2);
                if (q.group_size == 32 && q.bits == 4 &&
                    packed_mxfp4_layout(weights, k2, w1_w.shape(0), x.shape(1), wact.shape(-1))) {
                    const auto& w2_w = weights.get(k2 + ".weight");
                    const auto& w2_s = weights.get(k2 + ".scales");
                    if (table) {
                        return project_w2_mxfp4_union(wact, w2_w, w2_s, *table);
                    }
                    return project_w2_mxfp4_union_compact(wact, w2_w, w2_s, *compact_table);
                }
            }
        }
        return mx::squeeze(weights.expert(wact, sorted_idx, k2), 2);
    }();
    profile_eval(ProfilePhase::moe_w2, output);
    return output;
}

}  // namespace vf::dsv41::moe_fused
