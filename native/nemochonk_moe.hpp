#pragma once

// Latent-bottleneck 2-matrix Clamped ReLU^2 MoE operators supporting three
// unified quantization backends (MXFP4, 3-bit affine oQ3e, 3-bit Hadamard + Trellis oQ3h)
// plus dense Clamped ReLU^2 FFN (BF16 and MXFP8).

#include "dsv41_moe_fused.hpp"
#include "dsv41_mxfp8_gemv.hpp"
#include "metal_kernel.hpp"
#include "trellis_moe.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vf::nemochonk::moe {

namespace mx = mlx::core;
using Array = mx::array;

inline constexpr float kDefaultClampScale = 16.0f;
inline constexpr float kDefaultNormEps = 1e-5f;

inline float clamped_relu2_f32(float x, float clamp_scale = kDefaultClampScale) {
    if (!(x > 0.0f)) return std::isnan(x) ? x : 0.0f;
    const float z = x * (1.0f / clamp_scale);
    if (z >= 16.0f) return clamp_scale * clamp_scale;
    const float t = clamp_scale * std::tanh(z);
    return t * t;
}

inline constexpr const char* kClampedRelu2Header = R"metal(
inline float nemochonk_clamped_relu2(float x, float clamp_scale) {
    #pragma clang fp reassociate(off) contract(off)
    if (!(x > 0.0f)) return isnan(x) ? x : 0.0f;
    const float inv = 1.0f / clamp_scale;
    const float z = x * inv;
    if (z >= 16.0f) return clamp_scale * clamp_scale;
    const float t = clamp_scale * metal::precise::tanh(z);
    return t * t;
}
)metal";

// Standalone elementwise Clamped ReLU^2 Metal kernel for dense FFN and boundary tests.
inline Array vf_nemochonk_clamped_relu2_metal(
    const Array& x,
    float clamp_scale = kDefaultClampScale,
    mx::Dtype out_dtype = mx::float32) {
    static const auto kernel = vf::metal_kernel(
        "vf_nemochonk_clamped_relu2",
        {"x", "scale_buf"},
        {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint gid = thread_position_in_grid.x;
        if (gid >= uint(N_ELEMS)) return;
        const float v = nemochonk_clamped_relu2(float(x[gid]), scale_buf[0]);
        out[gid] = OUT_T(v);
        )metal",
        kClampedRelu2Header);

    const int n = static_cast<int>(x.size());
    if (n == 0) {
        return mx::zeros(x.shape(), out_dtype);
    }
    Array xc = mx::contiguous(x);
    Array sc(&clamp_scale, {1}, mx::float32);
    const int grid = ((n + 255) / 256) * 256;
    return kernel({xc, sc}, {xc.shape()}, {out_dtype},
                  {grid, 1, 1}, {256, 1, 1},
                  {{"N_ELEMS", n}, {"OUT_T", out_dtype}},
                  std::nullopt, false, {})[0];
}

// Fused FP32 weighted sum over top-k routes: [rows, topk, dim] -> [rows, dim] BF16.
inline Array vf_nemochonk_moe_weighted_reduce(
    const Array& route_outputs, // [rows, topk, dim] BF16 or FP32
    const Array& route_weights, // [rows, topk] FP32
    bool already_weighted = false) {
    if (route_outputs.ndim() != 3 || route_weights.ndim() != 2) {
        throw std::invalid_argument("vf_nemochonk_moe_weighted_reduce invalid ranks");
    }
    const int rows = route_outputs.shape(0);
    const int topk = route_outputs.shape(1);
    const int dim = route_outputs.shape(2);
    if (topk <= 0 || dim <= 0 ||
        route_weights.shape(0) != rows || route_weights.shape(1) != topk) {
        throw std::invalid_argument("vf_nemochonk_moe_weighted_reduce shape mismatch");
    }
    if (rows == 0) {
        return mx::zeros({0, dim}, mx::bfloat16);
    }

    static const auto kernel = vf::metal_kernel(
        "vf_nemochonk_moe_weighted_reduce",
        {"y", "rw", "dims"},
        {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint col = thread_position_in_grid.x;
        const uint row = thread_position_in_grid.y;
        const uint rows = uint(dims[0]);
        const uint topk = uint(dims[1]);
        const uint dim = uint(dims[2]);
        if (row >= rows || col >= dim) return;

        float acc = 0.0f;
        const size_t row_base = size_t(row) * size_t(topk);
        for (uint k = 0u; k < topk; ++k) {
            const float val = float(y[(row_base + k) * size_t(dim) + col]);
            if constexpr (ALREADY_WEIGHTED) {
                acc = acc + val;
            } else {
                acc = acc + val * rw[row_base + k];
            }
        }
        out[size_t(row) * size_t(dim) + col] = bfloat16_t(acc);
        )metal");

    const std::array<int32_t, 3> dims_host = {rows, topk, dim};
    Array dims(dims_host.data(), {3}, mx::int32);
    Array yc = mx::contiguous(route_outputs);
    Array rwc = mx::contiguous(route_weights.dtype() == mx::float32
                                   ? route_weights
                                   : mx::astype(route_weights, mx::float32));
    const int grid_x = ((dim + 255) / 256) * 256;
    return kernel({yc, rwc, dims}, {{rows, dim}}, {mx::bfloat16},
                  {grid_x, rows, 1}, {256, 1, 1},
                  {{"ALREADY_WEIGHTED", already_weighted}},
                  std::nullopt, false, {})[0];
}

// Single-kernel GPU RMSNorm in FP32 with BF16 output.
inline Array vf_nemochonk_rms_norm_bf16(
    const Array& x,
    const Array& weight,
    float eps = kDefaultNormEps) {
    if (x.ndim() != 2 || weight.size() != static_cast<size_t>(x.shape(1))) {
        throw std::invalid_argument("vf_nemochonk_rms_norm_bf16 shape mismatch");
    }
    const int rows = x.shape(0);
    const int dim = x.shape(1);
    if (rows == 0) {
        return mx::zeros({0, dim}, mx::bfloat16);
    }
    if (mx::default_device() != mx::Device::gpu || dim <= 0 || dim > 4096) {
        Array xf = mx::astype(x, mx::float32);
        Array wf = mx::astype(weight, mx::float32);
        Array inv = mx::rsqrt(mx::mean(mx::square(xf), -1, true) + Array(eps));
        return mx::astype((xf * inv) * wf, mx::bfloat16);
    }

    const int max_iters = (dim + 255) / 256;
    static const auto kernel = vf::metal_kernel(
        "vf_nemochonk_rms_norm_bf16",
        {"x", "nw", "dims", "eps_buf"},
        {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint row = threadgroup_position_in_grid.x;
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint rows = uint(dims[0]);
        const uint dim = uint(dims[1]);
        if (row >= rows) return;

        const size_t row_base = size_t(row) * size_t(dim);
        float vals[MAX_ITERS];
        float sq_acc = 0.0f;
        #pragma unroll
        for (uint it = 0u; it < uint(MAX_ITERS); ++it) {
            const uint col = tid + it * 256u;
            if (col < dim) {
                const float v = float(x[row_base + col]);
                vals[it] = v;
                sq_acc = sq_acc + v * v;
            }
        }

        sq_acc = simd_sum(sq_acc);
        threadgroup float scratch[9];
        if (lane == 0u) {
            scratch[sg] = sq_acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float s = (lane < 8u) ? scratch[lane] : 0.0f;
            s = simd_sum(s);
            if (lane == 0u) {
                scratch[8] = metal::precise::rsqrt(s * (1.0f / float(dim)) + eps_buf[0]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = scratch[8];

        #pragma unroll
        for (uint it = 0u; it < uint(MAX_ITERS); ++it) {
            const uint col = tid + it * 256u;
            if (col < dim) {
                out[row_base + col] = bfloat16_t((vals[it] * inv) * float(nw[col]));
            }
        }
        )metal");

    const std::array<int32_t, 2> dims_host = {rows, dim};
    Array dims(dims_host.data(), {2}, mx::int32);
    Array xc = mx::contiguous(x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16));
    Array wc = mx::contiguous(weight.dtype() == mx::bfloat16 ? weight : mx::astype(weight, mx::bfloat16));
    Array eps_buf(&eps, {1}, mx::float32);
    return kernel(
        {xc, wc, dims, eps_buf},
        {{rows, dim}}, {mx::bfloat16},
        {rows * 256, 1, 1}, {256, 1, 1},
        {{"MAX_ITERS", max_iters}},
        std::nullopt, false, {})[0];
}

// Latent RMSNorm for routed_expert_norm (K_lat = 768 or 1536).
inline Array nemochonk_rms_norm_bf16(
    const Array& x,
    const Array& weight,
    float eps = kDefaultNormEps) {
    if (mx::default_device() == mx::Device::gpu && x.ndim() == 2 &&
        x.shape(1) > 0 && x.shape(1) <= 4096) {
        return vf_nemochonk_rms_norm_bf16(x, weight, eps);
    }
    Array xf = mx::astype(x, mx::float32);
    Array wf = mx::astype(weight, mx::float32);
    Array inv = mx::rsqrt(mx::mean(mx::square(xf), -1, true) + Array(eps));
    return mx::astype((xf * inv) * wf, mx::bfloat16);
}

// Fused FP32 weighted sum over top-k routes plus latent RMSNorm in one kernel.
inline Array vf_nemochonk_moe_weighted_reduce_norm(
    const Array& route_outputs,
    const Array& route_weights,
    const Array& norm_weight,
    float eps = kDefaultNormEps,
    bool already_weighted = false) {
    if (route_outputs.ndim() != 3 || route_weights.ndim() != 2) {
        throw std::invalid_argument("vf_nemochonk_moe_weighted_reduce_norm invalid ranks");
    }
    const int rows = route_outputs.shape(0);
    const int topk = route_outputs.shape(1);
    const int dim = route_outputs.shape(2);
    if (topk <= 0 || dim <= 0 ||
        route_weights.shape(0) != rows || route_weights.shape(1) != topk ||
        norm_weight.size() != static_cast<size_t>(dim)) {
        throw std::invalid_argument("vf_nemochonk_moe_weighted_reduce_norm shape mismatch");
    }
    if (rows == 0) {
        return mx::zeros({0, dim}, mx::bfloat16);
    }
    if (mx::default_device() != mx::Device::gpu || dim > 4096) {
        Array reduced = vf_nemochonk_moe_weighted_reduce(route_outputs, route_weights, already_weighted);
        return nemochonk_rms_norm_bf16(reduced, norm_weight, eps);
    }

    const int max_iters = (dim + 255) / 256;
    static const auto kernel = vf::metal_kernel(
        "vf_nemochonk_moe_weighted_reduce_norm",
        {"y", "rw", "nw", "dims", "eps_buf"},
        {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint row = threadgroup_position_in_grid.x;
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint rows = uint(dims[0]);
        const uint topk = uint(dims[1]);
        const uint dim = uint(dims[2]);
        if (row >= rows) return;

        const size_t row_base = size_t(row) * size_t(topk);
        float vals[MAX_ITERS];
        float sq_acc = 0.0f;
        #pragma unroll
        for (uint it = 0u; it < uint(MAX_ITERS); ++it) {
            const uint col = tid + it * 256u;
            if (col < dim) {
                float acc = 0.0f;
                for (uint k = 0u; k < topk; ++k) {
                    const float val = float(y[(row_base + k) * size_t(dim) + col]);
                    if constexpr (ALREADY_WEIGHTED) {
                        acc = acc + val;
                    } else {
                        acc = acc + val * rw[row_base + k];
                    }
                }
                const float yb = float(bfloat16_t(acc));
                vals[it] = yb;
                sq_acc = sq_acc + yb * yb;
            }
        }

        sq_acc = simd_sum(sq_acc);
        threadgroup float scratch[9];
        if (lane == 0u) {
            scratch[sg] = sq_acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float s = (lane < 8u) ? scratch[lane] : 0.0f;
            s = simd_sum(s);
            if (lane == 0u) {
                scratch[8] = metal::precise::rsqrt(s * (1.0f / float(dim)) + eps_buf[0]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = scratch[8];

        #pragma unroll
        for (uint it = 0u; it < uint(MAX_ITERS); ++it) {
            const uint col = tid + it * 256u;
            if (col < dim) {
                out[size_t(row) * size_t(dim) + col] = bfloat16_t((vals[it] * inv) * float(nw[col]));
            }
        }
        )metal");

    const std::array<int32_t, 3> dims_host = {rows, topk, dim};
    Array dims(dims_host.data(), {3}, mx::int32);
    Array yc = mx::contiguous(route_outputs);
    Array rwc = mx::contiguous(route_weights.dtype() == mx::float32
                                   ? route_weights
                                   : mx::astype(route_weights, mx::float32));
    Array wc = mx::contiguous(norm_weight.dtype() == mx::bfloat16
                                  ? norm_weight
                                  : mx::astype(norm_weight, mx::bfloat16));
    Array eps_buf(&eps, {1}, mx::float32);
    return kernel(
        {yc, rwc, wc, dims, eps_buf},
        {{rows, dim}}, {mx::bfloat16},
        {rows * 256, 1, 1}, {256, 1, 1},
        {{"ALREADY_WEIGHTED", already_weighted}, {"MAX_ITERS", max_iters}},
        std::nullopt, false, {})[0];
}

// Backend A: Native MXFP4 (group_size = 32) 2-Matrix Clamped ReLU^2 MoE

inline constexpr const char* kW1Mxfp4Header = R"metal(
template <int V, int K, int N, int TOPK, int RPS, int H>
inline void nc_w1_mxfp4_tile(const device bfloat* x,
                             const device uint32_t* w1, const device uint8_t* s1,
                             const device uint* hits, uint expert, uint col, uint lane,
                             float clamp_scale, device bfloat* out) {
    #pragma clang fp reassociate(off) contract(off)
    constexpr uint STEP = 32 * V;
    constexpr uint W_STRIDE = K / 2;
    constexpr uint G_STRIDE = K / 32;
    constexpr int Q_COUNT = V / 4;
    const size_t row = size_t(expert) * size_t(N) + size_t(col);
    const size_t word = row * W_STRIDE + size_t(lane) * (V / 2);
    const size_t group = row * G_STRIDE + size_t(lane / (32 / V));

    uint routes[H];
    uint inputs[H];
    float acc[H][RPS] = {};
    #pragma unroll
    for (uint h = 0; h < H; ++h) {
        routes[h] = hits[h];
        inputs[h] = (routes[h] / TOPK) * K + lane * V;
    }

    for (uint k = 0; k < K; k += STEP) {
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
            const size_t offset = word + (k >> 1) + size_t(r) * W_STRIDE;
            const size_t g_off = group + (k >> 5) + size_t(r) * G_STRIDE;
            const float sc = dsv41_decode_e8m0(s1[g_off]);
            ushort q[Q_COUNT];
            if constexpr (V == 16) {
                const ushort4 gw = as_type<ushort4>(
                    *(const device packed_uint2*)((const device uint8_t*)w1 + offset));
                q[0] = gw[0]; q[1] = gw[1]; q[2] = gw[2]; q[3] = gw[3];
            } else {
                const ushort2 gw = as_type<ushort2>(
                    *(const device uint32_t*)((const device uint8_t*)w1 + offset));
                q[0] = gw[0]; q[1] = gw[1];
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
                acc[h][r] += sc * dot[h];
            }
        }
    }

    #pragma unroll
    for (uint h = 0; h < H; ++h) {
        #pragma unroll
        for (uint r = 0; r < RPS; ++r) {
            const float v = simd_sum(acc[h][r]);
            if (lane == 0u) {
                out[size_t(routes[h]) * N + col + r] =
                    bfloat(nemochonk_clamped_relu2(float(bfloat(v)), clamp_scale));
            }
        }
    }
}
)metal";

inline Array vf_nemochonk_moe_w1_clamped_relu2_mxfp4_union_compact(
    const Array& x,
    const Array& w1,
    const Array& s1,
    const vf::dsv41::moe_fused::CompactRouteTable& table,
    int rows,
    int topk,
    float clamp_scale = kDefaultClampScale) {
    if (x.ndim() != 2 || w1.ndim() != 3 || s1.ndim() != 3 || rows <= 0 || topk <= 0) {
        throw std::invalid_argument("vf_nemochonk_moe_w1_clamped_relu2_mxfp4_union_compact invalid shapes");
    }
    const int k = x.shape(1);
    const int n = w1.shape(1);
    const int v = (k % 512 == 0) ? 16 : 8;
    constexpr int rps = 4;
    const int sg = (n % (8 * rps) == 0) ? 8 : 4;
    if (x.shape(0) != rows || k <= 0 || n <= 0 || (k % (32 * v)) != 0 ||
        (n % (sg * rps)) != 0 || w1.shape(2) != k / 8 ||
        s1.shape(0) != w1.shape(0) || s1.shape(1) != n || s1.shape(2) != k / 32) {
        throw std::invalid_argument("vf_nemochonk_moe_w1_clamped_relu2_mxfp4_union_compact alignment mismatch");
    }

    static const auto kernel = vf::metal_kernel(
        "vf_nemochonk_moe_w1_clamped_relu2_mxfp4_union_compact",
        {"x", "w1", "s1", "meta", "route_hits", "clamp_buf"},
        {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint base = threadgroup_position_in_grid.z * 3u;
        const uint count = meta[base];
        if (count == 0u) return;
        const uint col = (threadgroup_position_in_grid.x * SG + simdgroup_index_in_threadgroup) * RPS;
        const uint lane = thread_index_in_simdgroup;
        const uint expert = meta[base + 1u];
        const device uint* hits = route_hits + meta[base + 2u];
        const float cs = clamp_buf[0];
        uint h = 0u;
        for (; h + 3u < count; h += 4u) {
            nc_w1_mxfp4_tile<V, K_IN, N_OUT, TOPK, RPS, 4>(
                x, w1, s1, hits + h, expert, col, lane, cs, out);
        }
        for (; h + 1u < count; h += 2u) {
            nc_w1_mxfp4_tile<V, K_IN, N_OUT, TOPK, RPS, 2>(
                x, w1, s1, hits + h, expert, col, lane, cs, out);
        }
        if (h < count) {
            nc_w1_mxfp4_tile<V, K_IN, N_OUT, TOPK, RPS, 1>(
                x, w1, s1, hits + h, expert, col, lane, cs, out);
        }
        )metal",
        std::string(vf::dsv41::moe_fused::kMoeQuantHeader) + kClampedRelu2Header + kW1Mxfp4Header);

    Array xc = mx::contiguous(x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16));
    Array cs_buf(&clamp_scale, {1}, mx::float32);
    return kernel(
        {xc, mx::contiguous(w1), mx::contiguous(s1), table.meta, table.hits, cs_buf},
        {{rows, topk, n}}, {mx::bfloat16},
        {n / (sg * rps) * sg * 32, 1, table.meta.shape(0)},
        {sg * 32, 1, 1},
        {{"V", v}, {"K_IN", k}, {"N_OUT", n}, {"TOPK", topk}, {"SG", sg}, {"RPS", rps}},
        std::nullopt, false, {})[0];
}

inline Array vf_nemochonk_moe_w1_clamped_relu2_mxfp4_single_row(
    const Array& x,
    const Array& w1,
    const Array& s1,
    const Array& flat_ids,
    int topk,
    float clamp_scale = kDefaultClampScale) {
    if (x.ndim() != 2 || x.shape(0) != 1 || w1.ndim() != 3 || s1.ndim() != 3 || topk <= 0) {
        throw std::invalid_argument("vf_nemochonk_moe_w1_clamped_relu2_mxfp4_single_row invalid shapes");
    }
    const int k = x.shape(1);
    const int n = w1.shape(1);
    const int v = (k % 512 == 0) ? 16 : 8;
    constexpr int rps = 4;
    const int sg = (n % (8 * rps) == 0) ? 8 : 4;
    if (k <= 0 || n <= 0 || (k % (32 * v)) != 0 || (n % (sg * rps)) != 0 ||
        w1.shape(2) != k / 8 || s1.shape(0) != w1.shape(0) ||
        s1.shape(1) != n || s1.shape(2) != k / 32) {
        throw std::invalid_argument("vf_nemochonk_moe_w1_clamped_relu2_mxfp4_single_row alignment mismatch");
    }

    static const auto kernel = vf::metal_kernel(
        "vf_nemochonk_moe_w1_clamped_relu2_mxfp4_single_row",
        {"x", "w1", "s1", "flat_ids", "clamp_buf"},
        {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint route = threadgroup_position_in_grid.z;
        const uint col = (threadgroup_position_in_grid.x * SG + simdgroup_index_in_threadgroup) * RPS;
        const uint lane = thread_index_in_simdgroup;
        const uint expert = flat_ids[route];
        const float cs = clamp_buf[0];

        constexpr uint STEP = 32 * V;
        constexpr uint W_STRIDE = K_IN / 2;
        constexpr uint G_STRIDE = K_IN / 32;
        constexpr int Q_COUNT = V / 4;
        const size_t row = size_t(expert) * size_t(N_OUT) + size_t(col);
        const size_t word = row * W_STRIDE + size_t(lane) * (V / 2);
        const size_t group = row * G_STRIDE + size_t(lane / (32 / V));
        const uint x_in = lane * V;

        float acc[RPS] = {};
        for (uint k = 0; k < K_IN; k += STEP) {
            bfloat4 xv[Q_COUNT];
            const device packed_bfloat4* x4 = (const device packed_bfloat4*)(x + x_in + k);
            #pragma unroll
            for (int i = 0; i < Q_COUNT; ++i) {
                xv[i] = bfloat4(x4[i]);
            }
            #pragma unroll
            for (uint r = 0; r < RPS; ++r) {
                const size_t offset = word + (k >> 1) + size_t(r) * W_STRIDE;
                const size_t g_off = group + (k >> 5) + size_t(r) * G_STRIDE;
                const float sc = dsv41_decode_e8m0(s1[g_off]);
                ushort q[Q_COUNT];
                if constexpr (V == 16) {
                    const ushort4 gw = as_type<ushort4>(
                        *(const device packed_uint2*)((const device uint8_t*)w1 + offset));
                    q[0] = gw[0]; q[1] = gw[1]; q[2] = gw[2]; q[3] = gw[3];
                } else {
                    const ushort2 gw = as_type<ushort2>(
                        *(const device uint32_t*)((const device uint8_t*)w1 + offset));
                    q[0] = gw[0]; q[1] = gw[1];
                }
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < Q_COUNT; ++i) {
                    const ushort qi = q[i];
                    const float d0 = dsv41_decode_fp4_e2m1(uint8_t(qi));
                    const float d1 = dsv41_decode_fp4_e2m1(uint8_t(qi >> 4));
                    const float d2 = dsv41_decode_fp4_e2m1(uint8_t(qi >> 8));
                    const float d3 = dsv41_decode_fp4_e2m1(uint8_t(qi >> 12));
                    const float4 xf = float4(xv[i]);
                    dot += (xf.x * d0 + xf.y * d1 + xf.z * d2 + xf.w * d3);
                }
                acc[r] += sc * dot;
            }
        }

        #pragma unroll
        for (uint r = 0; r < RPS; ++r) {
            const float val = simd_sum(acc[r]);
            if (lane == 0u) {
                out[size_t(route) * N_OUT + col + r] =
                    bfloat(nemochonk_clamped_relu2(float(bfloat(val)), cs));
            }
        }
        )metal",
        std::string(vf::dsv41::moe_fused::kMoeQuantHeader) + kClampedRelu2Header);

    Array xc = mx::contiguous(x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16));
    Array cs_buf(&clamp_scale, {1}, mx::float32);
    return kernel(
        {xc, mx::contiguous(w1), mx::contiguous(s1), mx::contiguous(flat_ids), cs_buf},
        {{1, topk, n}}, {mx::bfloat16},
        {n / (sg * rps) * sg * 32, 1, topk},
        {sg * 32, 1, 1},
        {{"V", v}, {"K_IN", k}, {"N_OUT", n}, {"SG", sg}, {"RPS", rps}},
        std::nullopt, false, {})[0];
}

inline Array vf_nemochonk_moe_w2_mxfp4_single_row_raw(
    const Array& act,
    const Array& w2,
    const Array& s2,
    const Array& flat_ids,
    int topk) {
    if (act.ndim() != 3 || act.shape(0) != 1 || w2.ndim() != 3 || s2.ndim() != 3 || topk <= 0) {
        throw std::invalid_argument("vf_nemochonk_moe_w2_mxfp4_single_row_raw invalid ranks");
    }
    const int k = act.shape(2);
    const int n = w2.shape(1);
    const int v = (k % 512 == 0) ? 16 : 8;
    constexpr int rps = 4;
    const int sg = (n % (8 * rps) == 0) ? 8 : 4;
    if (k <= 0 || n <= 0 || (k % 32) != 0 || (n % (sg * rps)) != 0 ||
        w2.shape(2) != k / 8 || s2.shape(0) != w2.shape(0) ||
        s2.shape(1) != n || s2.shape(2) != k / 32 || (v != 8 && v != 16)) {
        throw std::invalid_argument("vf_nemochonk_moe_w2_mxfp4_single_row_raw alignment mismatch");
    }

    static const auto kernel = vf::metal_kernel(
        "vf_nemochonk_moe_w2_mxfp4_single_row_raw",
        {"x", "w", "s", "flat_ids"},
        {"out"},
        R"metal(
        const uint route = threadgroup_position_in_grid.z;
        const uint col = (threadgroup_position_in_grid.x * SG + simdgroup_index_in_threadgroup) * RPS;
        const uint lane = thread_index_in_simdgroup;
        const uint expert = flat_ids[route];
        constexpr uint STEP = 32 * V;
        constexpr uint K_ALIGNED = K_IN / STEP * STEP;
        const size_t row = size_t(expert) * N_OUT + col;
        const device uint8_t* wl = (const device uint8_t*)w + row * (K_IN / 2) + lane * (V / 2);
        const size_t group = row * (K_IN / 32) + lane / (32 / V);
        uint inputs[1] = { route * K_IN + lane * V };
        float acc[1][RPS] = {};
        for (uint k = 0; k < K_ALIGNED; k += STEP) {
            dsv41_w2_mxfp4_block<V, K_IN, RPS, 1>(x, wl + (k >> 1), s + group + (k >> 5), inputs, k, acc);
        }
        if constexpr (K_ALIGNED < K_IN) {
            if (lane * V < K_IN - K_ALIGNED) {
                dsv41_w2_mxfp4_block<V, K_IN, RPS, 1>(
                    x, wl + (K_ALIGNED >> 1), s + group + (K_ALIGNED >> 5), inputs, K_ALIGNED, acc);
            }
        }
        #pragma unroll
        for (uint r = 0; r < RPS; ++r) {
            const float value = simd_sum(acc[0][r]);
            if (lane == 0u) out[size_t(route) * N_OUT + col + r] = bfloat(value);
        }
        )metal",
        std::string(vf::dsv41::moe_fused::kMoeQuantHeader) + vf::dsv41::moe_fused::kW2Mxfp4UnionHeader);

    return kernel(
        {mx::contiguous(act), mx::contiguous(w2), mx::contiguous(s2), mx::contiguous(flat_ids)},
        {{1, topk, n}}, {mx::bfloat16},
        {n / (sg * rps) * sg * 32, 1, topk},
        {sg * 32, 1, 1},
        {{"V", v}, {"K_IN", k}, {"N_OUT", n}, {"SG", sg}, {"RPS", rps}},
        std::nullopt, false, {})[0];
}

inline Array vf_nemochonk_moe_w2_mxfp4_union_compact(
    const Array& act,
    const Array& w2,
    const Array& s2,
    const Array& route_weights,
    const vf::dsv41::moe_fused::CompactRouteTable& table,
    const Array* routed_norm_w = nullptr,
    float norm_eps = kDefaultNormEps) {
    if (act.ndim() != 3 || w2.ndim() != 3 || s2.ndim() != 3) {
        throw std::invalid_argument("vf_nemochonk_moe_w2_mxfp4_union_compact invalid ranks");
    }
    const int k = act.shape(2);
    const int n = w2.shape(1);
    const int v = (k % 512 == 0) ? 16 : 8;
    constexpr int rps = 4;
    const int sg = (n % (8 * rps) == 0) ? 8 : 4;
    if (k <= 0 || n <= 0 || (k % 32) != 0 || (n % (sg * rps)) != 0 ||
        w2.shape(2) != k / 8 || s2.shape(0) != w2.shape(0) ||
        s2.shape(1) != n || s2.shape(2) != k / 32 || (v != 8 && v != 16)) {
        throw std::invalid_argument("vf_nemochonk_moe_w2_mxfp4_union_compact alignment mismatch");
    }
    Array y_routes = vf::dsv41::moe_fused::project_w2_mxfp4_union_compact(
        act, mx::contiguous(w2), mx::contiguous(s2), table);
    if (routed_norm_w != nullptr) {
        return vf_nemochonk_moe_weighted_reduce_norm(y_routes, route_weights, *routed_norm_w, norm_eps, false);
    }
    return vf_nemochonk_moe_weighted_reduce(y_routes, route_weights, false);
}

inline Array nemochonk_moe_mxfp4(
    const Array& z_lat,
    const Array& w1, const Array& s1,
    const Array& w2, const Array& s2,
    const Array& route_ids,
    const Array& route_weights,
    float clamp_scale = kDefaultClampScale,
    const Array* routed_norm_w = nullptr,
    float norm_eps = kDefaultNormEps) {
    if (z_lat.ndim() != 2 || route_ids.ndim() != 2 || route_weights.ndim() != 2 ||
        w1.ndim() != 3 || w2.ndim() != 3) {
        throw std::invalid_argument("nemochonk_moe_mxfp4 invalid ranks");
    }
    const int rows = z_lat.shape(0);
    const int k_lat = z_lat.shape(1);
    const int topk = route_ids.shape(1);
    const int num_experts = w1.shape(0);
    if (topk <= 0 || num_experts <= 0 || w2.shape(0) != num_experts ||
        route_ids.shape(0) != rows || route_weights.shape() != route_ids.shape()) {
        throw std::invalid_argument("nemochonk_moe_mxfp4 shape mismatch");
    }
    if (rows == 0) {
        return mx::zeros({0, k_lat}, mx::bfloat16);
    }
    Array flat_ids = mx::contiguous(mx::reshape(
        route_ids.dtype() == mx::uint32 ? route_ids : mx::astype(route_ids, mx::uint32), {-1}));
    if (rows == 1) {
        Array act = vf_nemochonk_moe_w1_clamped_relu2_mxfp4_single_row(
            z_lat, w1, s1, flat_ids, topk, clamp_scale);
        Array y_routes = vf_nemochonk_moe_w2_mxfp4_single_row_raw(act, w2, s2, flat_ids, topk);
        if (routed_norm_w != nullptr) {
            return vf_nemochonk_moe_weighted_reduce_norm(y_routes, route_weights, *routed_norm_w, norm_eps, false);
        }
        return vf_nemochonk_moe_weighted_reduce(y_routes, route_weights, false);
    }
    auto table = vf::dsv41::moe_fused::expert_union_compact(flat_ids, num_experts);
    Array act = vf_nemochonk_moe_w1_clamped_relu2_mxfp4_union_compact(
        z_lat, w1, s1, table, rows, topk, clamp_scale);
    return vf_nemochonk_moe_w2_mxfp4_union_compact(
        act, w2, s2, route_weights, table, routed_norm_w, norm_eps);
}

// Backend B: oQ3e 3-bit Affine (bits = 3, group_size = 64) 2-Matrix Clamped ReLU^2 MoE

inline constexpr const char* kAffineW1Header = R"metal(
template <int BITS, int GS, int V, int K, int N, int TOPK, int RPS, int H, bool USE_LUT>
inline void nc_affine_w1_tile(const device bfloat* x,
                              const device uint32_t* w, const device bfloat* sc,
                              const device bfloat* bi, const device uint* hits,
                              uint expert, uint col, uint lane, float clamp_scale,
                              device bfloat* out, const threadgroup float2* lut6) {
    #pragma clang fp reassociate(off) contract(off)
    constexpr uint STEP = 32 * V;
    constexpr size_t W_STRIDE = size_t(K) * size_t(BITS) / 8;
    constexpr size_t G_STRIDE = size_t(K) / size_t(GS);
    const size_t row = size_t(expert) * size_t(N) + size_t(col);
    const size_t word = row * W_STRIDE + size_t(lane) * size_t(V * BITS / 8);
    const size_t group = row * G_STRIDE + size_t(lane / (GS / V));

    uint routes[H];
    size_t inputs[H];
    float acc[H][RPS] = {};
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
            const float s = float(sc[affine]);
            const float b = float(bi[affine]);
            Dsv41Packed<BITS, V> pw;
            pw.load((const device uint8_t*)w + offset);
            #pragma unroll
            for (uint h = 0; h < H; ++h) {
                acc[h][r] += pw.dot(values[h], s, b, sums[h], lut6, USE_LUT);
            }
        }
    }

    #pragma unroll
    for (uint h = 0; h < H; ++h) {
        #pragma unroll
        for (uint r = 0; r < RPS; ++r) {
            const float v = simd_sum(acc[h][r]);
            if (lane == 0u) {
                out[size_t(routes[h]) * size_t(N) + size_t(col + r)] =
                    bfloat(nemochonk_clamped_relu2(float(bfloat(v)), clamp_scale));
            }
        }
    }
}
)metal";

inline Array vf_nemochonk_moe_w1_clamped_relu2_affine_union_compact(
    const Array& x,
    const Array& w1, const Array& s1, const Array& b1,
    const vf::dsv41::moe_fused::CompactRouteTable& table,
    int rows,
    int topk,
    int bits = 3,
    int group_size = 64,
    float clamp_scale = kDefaultClampScale) {
    if (x.ndim() != 2 || w1.ndim() != 3 || s1.ndim() != 3 || b1.ndim() != 3 ||
        rows <= 0 || topk <= 0 || group_size <= 0) {
        throw std::invalid_argument("vf_nemochonk_moe_w1_clamped_relu2_affine_union_compact invalid shapes");
    }
    const int k = x.shape(1);
    const int n = w1.shape(1);
    constexpr int sg = 4;
    constexpr int rps = 2;
    const int v = vf::dsv41::moe_fused::affine_values_per_thread(bits, group_size, k);
    if (x.shape(0) != rows || k <= 0 || n <= 0 || (k % (32 * v)) != 0 ||
        (k % group_size) != 0 || (group_size % v) != 0 || (n % (sg * rps)) != 0 ||
        w1.shape(2) != (k * bits) / 32 || s1.shape(0) != w1.shape(0) ||
        s1.shape(1) != n || s1.shape(2) != k / group_size || b1.shape() != s1.shape()) {
        throw std::invalid_argument("vf_nemochonk_moe_w1_clamped_relu2_affine_union_compact alignment mismatch");
    }

    static const auto kernel = vf::metal_kernel(
        "vf_nemochonk_moe_w1_clamped_relu2_affine_union_compact",
        {"x", "w1", "s1", "b1", "meta", "route_hits", "clamp_buf"},
        {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint base = threadgroup_position_in_grid.z * 3u;
        const uint count = meta[base];
        if (count == 0u) return;
        threadgroup float2 lut6[(USE_LUT && BITS == 3) ? 64 : 1];
        if constexpr (USE_LUT && BITS == 3) {
            const uint tid = thread_index_in_threadgroup;
            if (tid < 64u) lut6[tid] = float2(tid & 7u, tid & 56u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint col = (threadgroup_position_in_grid.x * SG + simdgroup_index_in_threadgroup) * RPS;
        const uint lane = thread_index_in_simdgroup;
        const uint expert = meta[base + 1u];
        const device uint* hits = route_hits + meta[base + 2u];
        const float cs = clamp_buf[0];
        uint h = 0u;
        for (; h + 1u < count; h += 2u) {
            nc_affine_w1_tile<BITS, GS, V, K_IN, N_OUT, TOPK, RPS, 2, USE_LUT>(
                x, w1, s1, b1, hits + h, expert, col, lane, cs, out, lut6);
        }
        if (h < count) {
            nc_affine_w1_tile<BITS, GS, V, K_IN, N_OUT, TOPK, RPS, 1, USE_LUT>(
                x, w1, s1, b1, hits + h, expert, col, lane, cs, out, lut6);
        }
        )metal",
        std::string(vf::dsv41::moe_fused::kMoeQuantHeader) +
            vf::dsv41::moe_fused::kPackedQuantHeader + kClampedRelu2Header + kAffineW1Header);

    const bool use_lut = (bits == 3);
    Array xc = mx::contiguous(x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16));
    Array cs_buf(&clamp_scale, {1}, mx::float32);
    return kernel(
        {xc, mx::contiguous(w1), mx::contiguous(s1), mx::contiguous(b1),
         table.meta, table.hits, cs_buf},
        {{rows, topk, n}}, {mx::bfloat16},
        {n / (sg * rps) * sg * 32, 1, table.meta.shape(0)},
        {sg * 32, 1, 1},
        {{"BITS", bits}, {"GS", group_size}, {"V", v}, {"K_IN", k}, {"N_OUT", n},
         {"TOPK", topk}, {"SG", sg}, {"RPS", rps}, {"USE_LUT", use_lut}},
        std::nullopt, false, {})[0];
}

inline Array vf_nemochonk_moe_w1_clamped_relu2_affine_single_row(
    const Array& x,
    const Array& w1, const Array& s1, const Array& b1,
    const Array& flat_ids,
    int topk,
    int bits = 3,
    int group_size = 64,
    float clamp_scale = kDefaultClampScale) {
    if (x.ndim() != 2 || x.shape(0) != 1 || w1.ndim() != 3 || s1.ndim() != 3 || b1.ndim() != 3 ||
        topk <= 0 || group_size <= 0) {
        throw std::invalid_argument("vf_nemochonk_moe_w1_clamped_relu2_affine_single_row invalid shapes");
    }
    const int k = x.shape(1);
    const int n = w1.shape(1);
    constexpr int sg = 4;
    constexpr int rps = 2;
    const int v = vf::dsv41::moe_fused::affine_values_per_thread(bits, group_size, k);
    if (k <= 0 || n <= 0 || (k % (32 * v)) != 0 || (k % group_size) != 0 ||
        (group_size % v) != 0 || (n % (sg * rps)) != 0 ||
        w1.shape(2) != (k * bits) / 32 || s1.shape(0) != w1.shape(0) ||
        s1.shape(1) != n || s1.shape(2) != k / group_size || b1.shape() != s1.shape()) {
        throw std::invalid_argument("vf_nemochonk_moe_w1_clamped_relu2_affine_single_row alignment mismatch");
    }

    static const auto kernel = vf::metal_kernel(
        "vf_nemochonk_moe_w1_clamped_relu2_affine_single_row",
        {"x", "w1", "s1", "b1", "flat_ids", "clamp_buf"},
        {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint route = threadgroup_position_in_grid.z;
        threadgroup float2 lut6[(USE_LUT && BITS == 3) ? 64 : 1];
        if constexpr (USE_LUT && BITS == 3) {
            const uint tid = thread_index_in_threadgroup;
            if (tid < 64u) lut6[tid] = float2(tid & 7u, tid & 56u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint col = (threadgroup_position_in_grid.x * SG + simdgroup_index_in_threadgroup) * RPS;
        const uint lane = thread_index_in_simdgroup;
        const uint expert = flat_ids[route];
        const float cs = clamp_buf[0];

        constexpr uint STEP = 32 * V;
        constexpr size_t W_STRIDE = size_t(K_IN) * size_t(BITS) / 8;
        constexpr size_t G_STRIDE = size_t(K_IN) / size_t(GS);
        const size_t row = size_t(expert) * size_t(N_OUT) + size_t(col);
        const size_t word = row * W_STRIDE + size_t(lane) * size_t(V * BITS / 8);
        const size_t group = row * G_STRIDE + size_t(lane / (GS / V));
        const size_t x_in = size_t(lane * V);

        float acc[RPS] = {};
        for (uint k = 0; k < K_IN; k += STEP) {
            float values[V];
            const float sum = dsv41_load_vec<BITS, V>(x + x_in + k, values);
            #pragma unroll
            for (uint r = 0; r < RPS; ++r) {
                const size_t offset = word + size_t(k) * size_t(BITS) / 8 + size_t(r) * W_STRIDE;
                const size_t affine = group + size_t(k / GS) + size_t(r) * G_STRIDE;
                const float s = float(s1[affine]);
                const float b = float(b1[affine]);
                Dsv41Packed<BITS, V> pw;
                pw.load((const device uint8_t*)w1 + offset);
                acc[r] += pw.dot(values, s, b, sum, lut6, USE_LUT);
            }
        }
        #pragma unroll
        for (uint r = 0; r < RPS; ++r) {
            const float val = simd_sum(acc[r]);
            if (lane == 0u) {
                out[size_t(route) * size_t(N_OUT) + size_t(col + r)] =
                    bfloat(nemochonk_clamped_relu2(float(bfloat(val)), cs));
            }
        }
        )metal",
        std::string(vf::dsv41::moe_fused::kMoeQuantHeader) +
            vf::dsv41::moe_fused::kPackedQuantHeader + kClampedRelu2Header);

    const bool use_lut = (bits == 3);
    Array xc = mx::contiguous(x.dtype() == mx::bfloat16 ? x : mx::astype(x, mx::bfloat16));
    Array cs_buf(&clamp_scale, {1}, mx::float32);
    return kernel(
        {xc, mx::contiguous(w1), mx::contiguous(s1), mx::contiguous(b1),
         mx::contiguous(flat_ids), cs_buf},
        {{1, topk, n}}, {mx::bfloat16},
        {n / (sg * rps) * sg * 32, 1, topk},
        {sg * 32, 1, 1},
        {{"BITS", bits}, {"GS", group_size}, {"V", v}, {"K_IN", k}, {"N_OUT", n},
         {"SG", sg}, {"RPS", rps}, {"USE_LUT", use_lut}},
        std::nullopt, false, {})[0];
}

inline Array vf_nemochonk_moe_w2_affine_single_row_raw(
    const Array& act,
    const Array& w2, const Array& s2, const Array& b2,
    const Array& flat_ids,
    int topk,
    int bits = 3,
    int group_size = 64) {
    if (act.ndim() != 3 || act.shape(0) != 1 || w2.ndim() != 3 ||
        s2.ndim() != 3 || b2.ndim() != 3 || topk <= 0 || group_size <= 0) {
        throw std::invalid_argument("vf_nemochonk_moe_w2_affine_single_row_raw invalid ranks");
    }
    const int k = act.shape(2);
    const int n = w2.shape(1);
    const int v = vf::dsv41::moe_fused::affine_values_per_thread(bits, group_size, k);
    const bool use_lut = (bits == 3);
    const bool w2_lut = use_lut && bits == 3 && v == 16;
    constexpr int rps = 4;
    const int sg = w2_lut ? 4 : ((n % (8 * rps) == 0) ? 8 : 4);
    if (k <= 0 || n <= 0 || (k % (32 * v)) != 0 || (k % group_size) != 0 ||
        (group_size % v) != 0 || (n % (sg * rps)) != 0 ||
        w2.shape(2) != (k * bits) / 32 || s2.shape(0) != w2.shape(0) ||
        s2.shape(1) != n || s2.shape(2) != k / group_size || b2.shape() != s2.shape()) {
        throw std::invalid_argument("vf_nemochonk_moe_w2_affine_single_row_raw alignment mismatch");
    }

    static const auto kernel = vf::metal_kernel(
        "vf_nemochonk_moe_w2_affine_single_row_raw",
        {"x", "w", "s", "b", "flat_ids"},
        {"out"},
        R"metal(
        const uint route = threadgroup_position_in_grid.z;
        threadgroup float2 lut6[(USE_LUT && BITS == 3) ? 64 : 1];
        if constexpr (USE_LUT && BITS == 3) {
            const uint tid = thread_index_in_threadgroup;
            if (tid < 64u) lut6[tid] = float2(tid & 7u, tid & 56u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint col = (threadgroup_position_in_grid.x * SG + simdgroup_index_in_threadgroup) * RPS;
        const uint lane = thread_index_in_simdgroup;
        const uint expert = flat_ids[route];
        constexpr uint STEP = 32 * V;
        constexpr uint K_ALIGNED = K_IN / STEP * STEP;
        constexpr size_t W_STRIDE = size_t(K_IN) * size_t(BITS) / 8;
        constexpr size_t G_STRIDE = size_t(K_IN) / size_t(GS);
        const size_t row = size_t(expert) * size_t(N_OUT) + size_t(col);
        const device uint8_t* wl = (const device uint8_t*)w + row * W_STRIDE + size_t(lane) * size_t(V * BITS / 8);
        const size_t group = row * G_STRIDE + size_t(lane / (GS / V));
        size_t inputs[1] = { size_t(route) * size_t(K_IN) + size_t(lane * V) };
        float acc[1][RPS] = {};
        for (uint k = 0; k < K_ALIGNED; k += STEP) {
            dsv41_w2_block<BITS, GS, V, K_IN, RPS, 1, USE_LUT>(
                x, wl + size_t(k) * size_t(BITS) / 8, s + group + size_t(k / GS),
                b + group + size_t(k / GS), inputs, k, acc, lut6);
        }
        if constexpr (K_ALIGNED < K_IN) {
            if (lane * V < K_IN - K_ALIGNED) {
                dsv41_w2_block<BITS, GS, V, K_IN, RPS, 1, USE_LUT>(
                    x, wl + size_t(K_ALIGNED) * size_t(BITS) / 8, s + group + size_t(K_ALIGNED / GS),
                    b + group + size_t(K_ALIGNED / GS), inputs, K_ALIGNED, acc, lut6);
            }
        }
        #pragma unroll
        for (uint r = 0; r < RPS; ++r) {
            const float value = simd_sum(acc[0][r]);
            if (lane == 0u) out[size_t(route) * size_t(N_OUT) + size_t(col + r)] = bfloat(value);
        }
        )metal",
        std::string(vf::dsv41::moe_fused::kMoeQuantHeader) +
            vf::dsv41::moe_fused::kPackedQuantHeader + vf::dsv41::moe_fused::kW2UnionHeader);

    return kernel(
        {mx::contiguous(act), mx::contiguous(w2), mx::contiguous(s2), mx::contiguous(b2),
         mx::contiguous(flat_ids)},
        {{1, topk, n}}, {mx::bfloat16},
        {n / (sg * rps) * sg * 32, 1, topk},
        {sg * 32, 1, 1},
        {{"BITS", bits}, {"GS", group_size}, {"V", v}, {"K_IN", k}, {"N_OUT", n},
         {"SG", sg}, {"RPS", rps}, {"USE_LUT", w2_lut}},
        std::nullopt, false, {})[0];
}

// Reuses dsv41::moe_fused::project_w2_union_compact directly for affine w2 projection.
inline Array vf_nemochonk_moe_w2_affine_union_compact(
    const Array& act,
    const Array& w2, const Array& s2, const Array& b2,
    const Array& route_weights,
    const vf::dsv41::moe_fused::CompactRouteTable& table,
    int bits = 3,
    int group_size = 64,
    const Array* routed_norm_w = nullptr,
    float norm_eps = kDefaultNormEps) {
    if (act.ndim() != 3 || w2.ndim() != 3 || s2.ndim() != 3 || b2.ndim() != 3 || group_size <= 0) {
        throw std::invalid_argument("vf_nemochonk_moe_w2_affine_union_compact invalid ranks");
    }
    const int k = act.shape(2);
    const int n = w2.shape(1);
    const int v = vf::dsv41::moe_fused::affine_values_per_thread(bits, group_size, k);
    const bool use_lut = (bits == 3);
    const bool w2_lut = use_lut && bits == 3 && v == 16;
    constexpr int rps = 4;
    const int sg = w2_lut ? 4 : ((n % (8 * rps) == 0) ? 8 : 4);
    if (k <= 0 || n <= 0 || (k % (32 * v)) != 0 || (k % group_size) != 0 ||
        (group_size % v) != 0 || (n % (sg * rps)) != 0 ||
        w2.shape(2) != (k * bits) / 32 || s2.shape(0) != w2.shape(0) ||
        s2.shape(1) != n || s2.shape(2) != k / group_size || b2.shape() != s2.shape()) {
        throw std::invalid_argument("vf_nemochonk_moe_w2_affine_union_compact alignment mismatch");
    }
    Array y_routes = vf::dsv41::moe_fused::project_w2_union_compact(
        mx::contiguous(act), mx::contiguous(w2), mx::contiguous(s2), mx::contiguous(b2),
        table, bits, use_lut, group_size);
    if (routed_norm_w != nullptr) {
        return vf_nemochonk_moe_weighted_reduce_norm(y_routes, route_weights, *routed_norm_w, norm_eps, false);
    }
    return vf_nemochonk_moe_weighted_reduce(y_routes, route_weights, false);
}

inline Array nemochonk_moe_affine(
    const Array& z_lat,
    const Array& w1, const Array& s1, const Array& b1,
    const Array& w2, const Array& s2, const Array& b2,
    const Array& route_ids,
    const Array& route_weights,
    int bits = 3,
    int group_size = 64,
    float clamp_scale = kDefaultClampScale,
    const Array* routed_norm_w = nullptr,
    float norm_eps = kDefaultNormEps) {
    if (z_lat.ndim() != 2 || route_ids.ndim() != 2 || route_weights.ndim() != 2 ||
        w1.ndim() != 3 || w2.ndim() != 3) {
        throw std::invalid_argument("nemochonk_moe_affine invalid ranks");
    }
    const int rows = z_lat.shape(0);
    const int k_lat = z_lat.shape(1);
    const int topk = route_ids.shape(1);
    const int num_experts = w1.shape(0);
    if (topk <= 0 || num_experts <= 0 || w2.shape(0) != num_experts ||
        route_ids.shape(0) != rows || route_weights.shape() != route_ids.shape()) {
        throw std::invalid_argument("nemochonk_moe_affine shape mismatch");
    }
    if (rows == 0) {
        return mx::zeros({0, k_lat}, mx::bfloat16);
    }
    Array flat_ids = mx::contiguous(mx::reshape(
        route_ids.dtype() == mx::uint32 ? route_ids : mx::astype(route_ids, mx::uint32), {-1}));
    if (rows == 1) {
        Array act = vf_nemochonk_moe_w1_clamped_relu2_affine_single_row(
            z_lat, w1, s1, b1, flat_ids, topk, bits, group_size, clamp_scale);
        Array y_routes = vf_nemochonk_moe_w2_affine_single_row_raw(
            act, w2, s2, b2, flat_ids, topk, bits, group_size);
        if (routed_norm_w != nullptr) {
            return vf_nemochonk_moe_weighted_reduce_norm(y_routes, route_weights, *routed_norm_w, norm_eps, false);
        }
        return vf_nemochonk_moe_weighted_reduce(y_routes, route_weights, false);
    }
    auto table = vf::dsv41::moe_fused::expert_union_compact(flat_ids, num_experts);
    Array act = vf_nemochonk_moe_w1_clamped_relu2_affine_union_compact(
        z_lat, w1, s1, b1, table, rows, topk, bits, group_size, clamp_scale);
    return vf_nemochonk_moe_w2_affine_union_compact(
        act, w2, s2, b2, route_weights, table, bits, group_size, routed_norm_w, norm_eps);
}

// Backend C: oQ3h 3-bit Hadamard + Trellis (TrellisCode::T3, rot_in = 256)

struct TrellisMoe2MatBank {
    vf::TrellisLinearEntry w1; // K = K_lat (768), N = N_hid (4096), rot_in = 256, T3
    vf::TrellisLinearEntry w2; // K = N_hid (4096), N = K_lat (768), rot_in = 256, T3
    int num_experts = 512;
    bool shared_w1_isign = true;
};

// Dedicated 1-SIMD FWHT-256 kernel fusing Clamped ReLU^2 + isign + FWHT-256 in registers
// with 0 threadgroup barriers, matching native/trellis_linear.hpp ROT=256 bit-for-bit.
inline std::vector<Array> vf_nemochonk_trellis_rotate_clamped_relu2_256(
    const Array& x,           // [total_routes, K] FP32 or BF16 (K % 256 == 0)
    const Array& isign,       // [E, K / 32] uint32
    const Array& experts,     // [total_routes] uint32
    int sign_stride,
    float clamp_scale = kDefaultClampScale) {
    if (x.ndim() != 2 || experts.ndim() != 1 || experts.shape(0) != x.shape(0) || sign_stride < 0) {
        throw std::invalid_argument("vf_nemochonk_trellis_rotate_clamped_relu2_256 invalid shapes");
    }
    if (sign_stride > 0 && (isign.ndim() != 2 || isign.shape(1) < sign_stride)) {
        throw std::invalid_argument("vf_nemochonk_trellis_rotate_clamped_relu2_256 requires 2D per-expert isign");
    }
    const int total_routes = x.shape(0);
    const int k = x.shape(1);
    if (k <= 0 || (k % 256) != 0) {
        throw std::invalid_argument("vf_nemochonk_trellis_rotate_clamped_relu2_256 requires K > 0 and K % 256 == 0");
    }
    const int nb = k / 256;
    if (total_routes == 0) {
        return {mx::zeros({0, k}, mx::float16), mx::zeros({0, nb}, mx::float32)};
    }

    static const auto kernel = vf::metal_kernel(
        "vf_nemochonk_trellis_rotate_clamped_relu2_256",
        {"x", "signs", "experts", "rows", "clamp_buf"},
        {"xh", "xsum"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        constexpr int ROT = 256;
        constexpr int VPL = 8;
        constexpr int NB = K / ROT;
        const uint lane = thread_index_in_simdgroup;
        const int sg = int(simdgroup_index_in_threadgroup);
        const size_t tg_idx = size_t(threadgroup_position_in_grid.y) * 32768u +
                              size_t(threadgroup_position_in_grid.x);
        const size_t blk = tg_idx * 8u + size_t(sg);
        if (blk >= size_t(rows) * size_t(NB)) return;

        const size_t m = blk / size_t(NB);
        const int b = int(blk % size_t(NB));
        const int first = b * ROT;
        device half* out = xh + m * size_t(K) + size_t(first);
        device float* sums = xsum + m * size_t(NB) + size_t(b);

        const device X* in = x + m * size_t(K) + size_t(first);
        const auto mask = signs + size_t(experts[m]) * size_t(SIGN_STRIDE);
        const float cs = clamp_buf[0];

        const int base = int(lane) * VPL;
        const uint s_word = mask[(first + base) >> 5];
        const uint bit0 = uint((first + base) & 31);

        float u[VPL];
        #pragma unroll
        for (int r = 0; r < VPL; r += 4) {
            const vec<X, 4> x4 = vec<X, 4>(*(const device packed_vec<X, 4>*)(in + base + r));
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float act = float(bfloat(nemochonk_clamped_relu2(float(bfloat(float(x4[c]))), cs)));
                u[r + c] = as_type<float>(
                    as_type<uint>(act) ^ (((s_word >> (bit0 + uint(r + c))) & 1u) << 31));
            }
        }
        if (lane == 0u) sums[0] = float(ROT) * u[0];

        #pragma unroll
        for (int h = 1; h < VPL; h <<= 1) {
            #pragma unroll
            for (int r = 0; r < VPL; ++r) {
                if ((r & h) == 0) {
                    const float a = u[r];
                    const float b2 = u[r + h];
                    u[r] = a + b2;
                    u[r + h] = a - b2;
                }
            }
        }
        #pragma unroll
        for (uint dl = 1u; dl < 32u; dl <<= 1) {
            const bool up = (lane & dl) != 0u;
            #pragma unroll
            for (int r = 0; r < VPL; ++r) {
                const float peer = simd_shuffle_xor(u[r], dl);
                u[r] = up ? (peer - u[r]) : (u[r] + peer);
            }
        }
        #pragma unroll
        for (int r = 0; r < VPL; r += 4) {
            *(device packed_half4*)(out + base + r) = packed_half4(
                half(u[r] / 64.0f), half(u[r + 1] / 64.0f),
                half(u[r + 2] / 64.0f), half(u[r + 3] / 64.0f));
        }
        )metal",
        std::string(vf::trellis::signs_header) + kClampedRelu2Header);

    const size_t total_blks = static_cast<size_t>(total_routes) * static_cast<size_t>(nb);
    const size_t tgs = (total_blks + 7u) / 8u;
    const int gx = static_cast<int>(std::min<size_t>(tgs, 32768u)) * 256;
    const int gy = static_cast<int>((tgs + 32767u) / 32768u);
    Array xc = mx::contiguous(x);
    Array cs_buf(&clamp_scale, {1}, mx::float32);
    return kernel(
        {xc, mx::contiguous(isign), mx::contiguous(experts), Array(total_routes), cs_buf},
        {{total_routes, k}, {total_routes, nb}}, {mx::float16, mx::float32},
        {gx, gy, 1}, {256, 1, 1},
        {{"X", xc.dtype()}, {"K", k}, {"SIGN_STRIDE", sign_stride}},
        std::nullopt, false, mx::Device::gpu);
}

inline Array nemochonk_moe_trellis(
    const TrellisMoe2MatBank& bank,
    const Array& z_lat,
    const Array& route_ids,
    const Array& route_weights,
    float clamp_scale = kDefaultClampScale,
    const Array* routed_norm_w = nullptr,
    float norm_eps = kDefaultNormEps) {
    if (z_lat.ndim() != 2 || route_ids.ndim() != 2 || route_weights.ndim() != 2) {
        throw std::invalid_argument("nemochonk_moe_trellis invalid ranks");
    }
    const int rows = z_lat.shape(0);
    const int topk = route_ids.shape(1);
    if (topk <= 0 || bank.num_experts <= 0 ||
        route_ids.shape(0) != rows || route_weights.shape() != route_ids.shape() ||
        bank.w1.rot_in != 256 || bank.w2.rot_in != 256 ||
        bank.w1.k <= 0 || bank.w1.n <= 0 || bank.w2.k <= 0 || bank.w2.n <= 0 ||
        z_lat.shape(1) != bank.w1.k || bank.w2.k != bank.w1.n ||
        (bank.w1.k % 256) != 0 || (bank.w2.k % 256) != 0 ||
        (bank.w1.n % 128) != 0 || (bank.w2.n % 128) != 0) {
        throw std::invalid_argument("nemochonk_moe_trellis invalid bank or route shapes");
    }
    if (rows == 0) {
        return mx::zeros({0, bank.w2.n}, mx::bfloat16);
    }
    const int total_routes = rows * topk;
    Array x_in = mx::contiguous(z_lat.dtype() == mx::bfloat16 ? z_lat : mx::astype(z_lat, mx::bfloat16));
    Array flat_ids = mx::contiguous(mx::reshape(
        route_ids.dtype() == mx::uint32 ? route_ids : mx::astype(route_ids, mx::uint32), {-1}));
    Array flat_weights = mx::contiguous(mx::reshape(
        route_weights.dtype() == mx::float32 ? route_weights : mx::astype(route_weights, mx::float32), {-1}));
    const vf::trellis_moe::Routes routes{flat_ids, flat_ids, flat_weights, topk};

    const bool use_union = mx::default_device() == mx::Device::gpu &&
                           mx::metal::is_nax_available() &&
                           vf::trellis::prefill_tile_aligned(bank.w1) &&
                           vf::trellis::prefill_tile_aligned(bank.w2);

    if (!use_union) {
        Array h1 = vf::trellis_moe::decode(
            bank.w1, x_in, routes, false, bank.shared_w1_isign ? 0 : bank.w1.k / 32, 0.0f);
        auto xh2 = vf_nemochonk_trellis_rotate_clamped_relu2_256(
            h1, bank.w2.isign, flat_ids, bank.w2.k / 32, clamp_scale);
        const int xg = vf::trellis::rotation_group(bank.w2.rot_in);
        const int splits = bank.w2.k / xg;
        const auto spec = vf::trellis::parameters(bank.w2.code);
        static const auto dec_k = vf::metal_kernel(
            "vf_nc_trellis_moe_decode_w2",
            {"w", "xh", "xsum", "rows", "centre", "experts"}, {"partial"},
            vf::trellis::decode_source,
            std::string(vf::trellis_moe::moe_header) + vf::trellis::codes_header);
        Array partial = dec_k(
            {bank.w2.words, xh2[0], xh2[1], Array(total_routes), Array(spec.centre), flat_ids},
            {{total_routes, splits, bank.w2.n}}, {mx::float32},
            {bank.w2.n, total_routes, splits}, {vf::trellis::threads, 1, 1},
            {{"K", bank.w2.k}, {"N", bank.w2.n}, {"XG", xg}, {"MT", 1},
             {"W", static_cast<int>(bank.w2.code)}, {"STEP", spec.step},
             {"FINE", spec.fine}, {"GROUPED", bank.w2.grouped_words}},
            std::nullopt, false, mx::Device::gpu)[0];
        Array y_routes = vf::trellis_moe::finish(bank.w2, partial, routes, true);
        if (routed_norm_w != nullptr) {
            return vf_nemochonk_moe_weighted_reduce_norm(
                mx::reshape(y_routes, {rows, topk, bank.w2.n}), route_weights, *routed_norm_w, norm_eps, true);
        }
        return vf_nemochonk_moe_weighted_reduce(
            mx::reshape(y_routes, {rows, topk, bank.w2.n}), route_weights, true);
    }

    const bool single_row = (rows == 1);
    const bool use_compact = !single_row;
    Array table(0.0f);
    Array route_hits(0.0f);
    if (single_row) {
        table = flat_ids;
        route_hits = flat_ids;
    } else {
        auto compact_table = vf::dsv41::moe_fused::expert_union_compact(flat_ids, bank.num_experts);
        table = std::move(compact_table.meta);
        route_hits = std::move(compact_table.hits);
    }
    const int u_cap = single_row ? total_routes : table.shape(0);

    // w1: shared rotate once on z_lat [rows, K_lat], then trellis_moe_decode_union (FP32 out).
    auto xh_w1 = bank.shared_w1_isign
        ? vf::trellis_moe::rotate_shared_prefill(bank.w1, x_in)
        : vf::trellis_moe::rotate(bank.w1, x_in, routes, false, false, bank.w1.k / 32, 0.0f);
    Array h1 = vf::trellis_moe::decode_union(
        bank.w1, xh_w1, routes, bank.shared_w1_isign, false,
        u_cap, table, route_hits, use_compact, single_row);

    // w2: fused Clamped ReLU^2 + isign + FWHT-256, then weighted decode_union -> FP32 reduce.
    auto xh_w2 = vf_nemochonk_trellis_rotate_clamped_relu2_256(
        h1, bank.w2.isign, flat_ids, bank.w2.k / 32, clamp_scale);
    Array y_routes = vf::trellis_moe::decode_union(
        bank.w2, xh_w2, routes, false, true,
        u_cap, table, route_hits, use_compact, single_row);
    if (routed_norm_w != nullptr) {
        return vf_nemochonk_moe_weighted_reduce_norm(
            mx::reshape(y_routes, {rows, topk, bank.w2.n}), route_weights, *routed_norm_w, norm_eps, true);
    }
    return vf_nemochonk_moe_weighted_reduce(
        mx::reshape(y_routes, {rows, topk, bank.w2.n}), route_weights, true);
}

// Dense Clamped ReLU^2 FFN (Shared Experts & Dense '-' Layers, BF16 or MXFP8)

inline Array nemochonk_dense_clamped_relu2_ffn(
    const Array& x,
    const Array& w1,
    const Array& w2,
    float clamp_scale = kDefaultClampScale,
    const Array* w1_scales = nullptr,
    const Array* w2_scales = nullptr) {
    auto proj = [](const Array& in, const Array& w, const Array* sc) -> Array {
        if (sc != nullptr) {
            if (auto fast = vf::dsv41::mxfp8_gemv::project(
                    in, w, *sc, vf::Quant{32, 8}, vf::QuantMode::mxfp8, false)) {
                return *fast;
            }
            return mx::quantized_matmul(in, w, *sc, std::nullopt, true, 32, 8, "mxfp8");
        }
        Array ic = in.dtype() == mx::bfloat16 ? in : mx::astype(in, mx::bfloat16);
        Array wc = w.dtype() == mx::bfloat16 ? w : mx::astype(w, mx::bfloat16);
        return mx::matmul(ic, mx::transpose(wc));
    };
    Array h = proj(x, w1, w1_scales);
    Array act = vf_nemochonk_clamped_relu2_metal(h, clamp_scale, mx::bfloat16);
    return proj(act, w2, w2_scales);
}

// Sequential Stock References for 0-ULP Verification

inline Array nemochonk_moe_mxfp4_ref(
    const Array& z_lat,
    const Array& w1, const Array& s1,
    const Array& w2, const Array& s2,
    const Array& route_ids,
    const Array& route_weights,
    float clamp_scale = kDefaultClampScale) {
    const int rows = z_lat.shape(0);
    const int topk = route_ids.shape(1);
    const int k_lat = z_lat.shape(1);
    Array ids_c = mx::contiguous(mx::astype(route_ids, mx::uint32));
    Array rw_c = mx::contiguous(mx::astype(route_weights, mx::float32));
    mx::eval({ids_c, rw_c});
    const uint32_t* idp = ids_c.data<uint32_t>();
    const float* rwp = rw_c.data<float>();

    std::vector<Array> out_rows;
    out_rows.reserve(static_cast<size_t>(rows));
    for (int r = 0; r < rows; ++r) {
        Array xr = mx::slice(z_lat, {r, 0}, {r + 1, k_lat});
        Array acc = mx::zeros({1, k_lat}, mx::float32);
        for (int k = 0; k < topk; ++k) {
            const int e = static_cast<int>(idp[static_cast<size_t>(r) * topk + k]);
            const float rw = rwp[static_cast<size_t>(r) * topk + k];
            Array w1e = mx::squeeze(mx::slice(w1, {e, 0, 0}, {e + 1, w1.shape(1), w1.shape(2)}), 0);
            Array s1e = mx::squeeze(mx::slice(s1, {e, 0, 0}, {e + 1, s1.shape(1), s1.shape(2)}), 0);
            Array w2e = mx::squeeze(mx::slice(w2, {e, 0, 0}, {e + 1, w2.shape(1), w2.shape(2)}), 0);
            Array s2e = mx::squeeze(mx::slice(s2, {e, 0, 0}, {e + 1, s2.shape(1), s2.shape(2)}), 0);
            Array h1 = mx::quantized_matmul(xr, w1e, s1e, std::nullopt, true, 32, 4, "mxfp4");
            Array act = vf_nemochonk_clamped_relu2_metal(h1, clamp_scale, mx::bfloat16);
            Array y = mx::quantized_matmul(act, w2e, s2e, std::nullopt, true, 32, 4, "mxfp4");
            acc = acc + mx::astype(y, mx::float32) * Array(rw);
        }
        out_rows.push_back(mx::astype(acc, mx::bfloat16));
    }
    return out_rows.size() == 1 ? std::move(out_rows[0]) : mx::concatenate(std::move(out_rows), 0);
}

inline Array nemochonk_moe_affine_ref(
    const Array& z_lat,
    const Array& w1, const Array& s1, const Array& b1,
    const Array& w2, const Array& s2, const Array& b2,
    const Array& route_ids,
    const Array& route_weights,
    int bits = 3,
    int group_size = 64,
    float clamp_scale = kDefaultClampScale) {
    const int rows = z_lat.shape(0);
    const int topk = route_ids.shape(1);
    const int k_lat = z_lat.shape(1);
    Array ids_c = mx::contiguous(mx::astype(route_ids, mx::uint32));
    Array rw_c = mx::contiguous(mx::astype(route_weights, mx::float32));
    mx::eval({ids_c, rw_c});
    const uint32_t* idp = ids_c.data<uint32_t>();
    const float* rwp = rw_c.data<float>();

    std::vector<Array> out_rows;
    out_rows.reserve(static_cast<size_t>(rows));
    for (int r = 0; r < rows; ++r) {
        Array xr = mx::slice(z_lat, {r, 0}, {r + 1, k_lat});
        Array acc = mx::zeros({1, k_lat}, mx::float32);
        for (int k = 0; k < topk; ++k) {
            const int e = static_cast<int>(idp[static_cast<size_t>(r) * topk + k]);
            const float rw = rwp[static_cast<size_t>(r) * topk + k];
            Array w1e = mx::squeeze(mx::slice(w1, {e, 0, 0}, {e + 1, w1.shape(1), w1.shape(2)}), 0);
            Array s1e = mx::squeeze(mx::slice(s1, {e, 0, 0}, {e + 1, s1.shape(1), s1.shape(2)}), 0);
            Array b1e = mx::squeeze(mx::slice(b1, {e, 0, 0}, {e + 1, b1.shape(1), b1.shape(2)}), 0);
            Array w2e = mx::squeeze(mx::slice(w2, {e, 0, 0}, {e + 1, w2.shape(1), w2.shape(2)}), 0);
            Array s2e = mx::squeeze(mx::slice(s2, {e, 0, 0}, {e + 1, s2.shape(1), s2.shape(2)}), 0);
            Array b2e = mx::squeeze(mx::slice(b2, {e, 0, 0}, {e + 1, b2.shape(1), b2.shape(2)}), 0);
            Array h1 = mx::quantized_matmul(xr, w1e, s1e, b1e, true, group_size, bits, "affine");
            Array act = vf_nemochonk_clamped_relu2_metal(h1, clamp_scale, mx::bfloat16);
            Array y = mx::quantized_matmul(act, w2e, s2e, b2e, true, group_size, bits, "affine");
            acc = acc + mx::astype(y, mx::float32) * Array(rw);
        }
        out_rows.push_back(mx::astype(acc, mx::bfloat16));
    }
    return out_rows.size() == 1 ? std::move(out_rows[0]) : mx::concatenate(std::move(out_rows), 0);
}

// Sequential per-route trellis reference using non-union trellis::decode + host Clamped ReLU^2.
inline Array nemochonk_moe_trellis_ref(
    const TrellisMoe2MatBank& bank,
    const Array& z_lat,
    const Array& route_ids,
    const Array& route_weights,
    float clamp_scale = kDefaultClampScale) {
    const int rows = z_lat.shape(0);
    const int topk = route_ids.shape(1);
    const int total_routes = rows * topk;
    Array x_in = mx::contiguous(z_lat.dtype() == mx::bfloat16 ? z_lat : mx::astype(z_lat, mx::bfloat16));
    Array flat_ids = mx::contiguous(mx::reshape(
        route_ids.dtype() == mx::uint32 ? route_ids : mx::astype(route_ids, mx::uint32), {-1}));
    Array flat_weights = mx::contiguous(mx::reshape(
        route_weights.dtype() == mx::float32 ? route_weights : mx::astype(route_weights, mx::float32), {-1}));
    const vf::trellis_moe::Routes routes{flat_ids, flat_ids, flat_weights, topk};

    Array h1 = vf::trellis_moe::decode(
        bank.w1, x_in, routes, false, bank.shared_w1_isign ? 0 : bank.w1.k / 32, 0.0f);
    Array act = vf_nemochonk_clamped_relu2_metal(mx::astype(h1, mx::bfloat16), clamp_scale, mx::bfloat16);

    // Rotate each activated route with its expert isign and decode w2 without union batching.
    const vf::trellis_moe::Routes routes_w2{flat_ids, flat_ids, flat_weights, 1};
    auto xh2 = vf::trellis_moe::rotate(bank.w2, act, routes_w2, false, false, bank.w2.k / 32, 0.0f);
    const int xg = vf::trellis::rotation_group(bank.w2.rot_in);
    const int splits = bank.w2.k / xg;
    const auto spec = vf::trellis::parameters(bank.w2.code);
    static const auto dec_k = vf::metal_kernel(
        "vf_nc_trellis_moe_ref_decode_w2",
        {"w", "xh", "xsum", "rows", "centre", "experts"}, {"partial"},
        vf::trellis::decode_source,
        std::string(vf::trellis_moe::moe_header) + vf::trellis::codes_header);
    Array partial = dec_k(
        {bank.w2.words, xh2[0], xh2[1], Array(total_routes), Array(spec.centre), flat_ids},
        {{total_routes, splits, bank.w2.n}}, {mx::float32},
        {bank.w2.n, total_routes, splits}, {vf::trellis::threads, 1, 1},
        {{"K", bank.w2.k}, {"N", bank.w2.n}, {"XG", xg}, {"MT", 1},
         {"W", static_cast<int>(bank.w2.code)}, {"STEP", spec.step},
         {"FINE", spec.fine}, {"GROUPED", bank.w2.grouped_words}},
        std::nullopt, false, mx::Device::gpu)[0];
    Array y_routes = vf::trellis_moe::finish(bank.w2, partial, routes, true);
    return vf_nemochonk_moe_weighted_reduce(
        mx::reshape(y_routes, {rows, topk, bank.w2.n}), route_weights, true);
}

}  // namespace vf::nemochonk::moe
