#pragma once

// Latent-bottleneck 2-matrix Clamped ReLU^2 MoE operators supporting three
// unified quantization backends (MXFP4, 3-bit affine oQ3e, 3-bit Hadamard + Trellis oQ3h)
// plus dense Clamped ReLU^2 FFN (BF16 and MXFP8).

#include "dsv41_moe_fused.hpp"
#include "dsv41_mxfp8_gemv.hpp"
#include "metal_kernel.hpp"
#include "row_contiguous.hpp"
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

// Five-wave single-encoder folded MoE for 2-matrix Trellis routed experts plus MXFP8 shared FFN.

inline thread_local uint64_t trellis_folded_calls = 0;

// Set VESPERFORGE_NEMOCHONK_TRELLIS_FOLD=0 to fall back to separate routed Trellis MoE and shared FFN.
inline bool trellis_fold_enabled() {
    const char* env = std::getenv("VESPERFORGE_NEMOCHONK_TRELLIS_FOLD");
    return env == nullptr || std::strcmp(env, "0") != 0;
}

struct NemoChonkTrellisFoldedSpec {
    int dim;
    int k_lat;
    int n_exp;
    int sh_hid;
    int num_experts;
    int topk;
    vf::TrellisCode w1_code;
    vf::TrellisCode w2_code;
    int parts_w1;
    int parts_w2;
    bool grouped_w1;
    bool grouped_w2;
    bool shared_w1_isign;
    bool has_norm;

    bool operator==(const NemoChonkTrellisFoldedSpec&) const = default;
};

class NemoChonkTrellisFoldedMoEPrimitive : public mx::Primitive {
public:
    NemoChonkTrellisFoldedMoEPrimitive(
        mx::Stream stream,
        NemoChonkTrellisFoldedSpec spec,
        int rows,
        int route_mode,
        float clamp_scale,
        float norm_eps)
        : Primitive(stream),
          spec_(spec),
          rows_(rows),
          route_mode_(route_mode),
          clamp_scale_(clamp_scale),
          norm_eps_(norm_eps) {}

    void eval_cpu(const std::vector<Array>&, std::vector<Array>&) override {
        throw std::runtime_error("NemoChonkTrellisFoldedMoE requires Metal");
    }

    void eval_gpu(const std::vector<Array>& inputs, std::vector<Array>& outputs) override {
        auto& d = mx::metal::device(stream().device);
        auto& encoder = mx::metal::get_command_encoder(stream());

        auto* core_lib = build_core_library(d, spec_);
        auto* w1_lib = build_routed_library(
            d, false, spec_.n_exp, spec_.k_lat, spec_.topk,
            spec_.w1_code, spec_.parts_w1, spec_.grouped_w1, spec_.shared_w1_isign);
        auto* w2_lib = build_routed_library(
            d, true, spec_.k_lat, spec_.n_exp, spec_.topk,
            spec_.w2_code, spec_.parts_w2, spec_.grouped_w2, false);
        auto* shared_lib = build_shared_library(d, spec_.dim, spec_.sh_hid, rows_);

        outputs[0].set_data(mx::allocator::malloc(outputs[0].nbytes()));
        outputs[1].set_data(mx::allocator::malloc(outputs[1].nbytes()));

        auto alloc_temp = [&](mx::Shape shape, mx::Dtype dtype) {
            Array arr(std::move(shape), dtype, nullptr, {});
            arr.set_data(mx::allocator::malloc(arr.nbytes()));
            encoder.add_temporary(arr);
            return arr;
        };

        auto check_pso = [](MTL::ComputePipelineState* pso, size_t req_threads, const char* label) {
            if (pso->maxTotalThreadsPerThreadgroup() < req_threads) {
                throw std::runtime_error(
                    std::string(label) + ": pipeline maxTotalThreadsPerThreadgroup is too small");
            }
        };

        const int total_routes = rows_ * spec_.topk;
        const int s_w1 = spec_.k_lat / 256;
        const int s_w2 = spec_.n_exp / 256;
        const int w1_x_rows = spec_.shared_w1_isign ? rows_ : total_routes;
        const int u_cap = (route_mode_ == 0)
            ? total_routes
            : std::min(total_routes, spec_.num_experts);

        Array xh_w1 = alloc_temp({w1_x_rows, spec_.k_lat}, mx::float16);
        Array xs_w1 = alloc_temp({w1_x_rows, s_w1}, mx::float32);
        Array table(0.0f);
        Array route_hits(0.0f);
        if (route_mode_ == 1) {
            table = alloc_temp({u_cap, 3}, mx::uint32);
            route_hits = alloc_temp({std::max(total_routes, 8)}, mx::uint32);
        }
        const Array& route_table_in = (route_mode_ == 0) ? inputs[2] : table;
        const Array& route_hits_in = (route_mode_ == 0) ? inputs[2] : route_hits;

        Array w1_partial = (spec_.parts_w1 == 1)
            ? alloc_temp({total_routes, spec_.n_exp}, mx::bfloat16)
            : alloc_temp({total_routes * s_w1, spec_.n_exp}, mx::float32);
        Array sh_h = alloc_temp({rows_, spec_.sh_hid}, mx::bfloat16);

        Array xh_w2 = alloc_temp({total_routes, spec_.n_exp}, mx::float16);
        Array xs_w2 = alloc_temp({total_routes, s_w2}, mx::float32);
        Array sh_act = alloc_temp({rows_, spec_.sh_hid}, mx::bfloat16);

        Array w2_partial = (spec_.parts_w2 == 1)
            ? alloc_temp({total_routes, spec_.k_lat}, mx::bfloat16)
            : alloc_temp({total_routes * s_w2, spec_.k_lat}, mx::float32);
        Array w2_routes_bf16(0.0f);
        if (spec_.parts_w2 > 1) {
            w2_routes_bf16 = alloc_temp({total_routes, spec_.k_lat}, mx::bfloat16);
        }

        // Wave 1: optional compact expert union plus w1 input rotation.
        {
            auto* pso = d.get_kernel("nc_fold_wave1_prep", core_lib);
            check_pso(pso, 256, "nc_fold_wave1_prep");
            encoder.set_compute_pipeline_state(pso);
            int idx = 0;
            encoder.set_input_array(inputs[1], idx++);
            encoder.set_input_array(inputs[2], idx++);
            encoder.set_input_array(inputs[6], idx++);
            encoder.set_bytes(rows_, idx++);
            encoder.set_bytes(route_mode_, idx++);
            encoder.set_output_array(xh_w1, idx++);
            encoder.set_output_array(xs_w1, idx++);
            if (route_mode_ == 0) {
                encoder.set_input_array(inputs[2], idx++);
                encoder.set_input_array(inputs[2], idx++);
            } else {
                encoder.set_output_array(table, idx++);
                encoder.set_output_array(route_hits, idx++);
            }
            const int n_union_tgs = (route_mode_ == 1) ? 1 : 0;
            const int w1_blocks = w1_x_rows * s_w1;
            const int n_rot_tgs = (w1_blocks + 7) / 8;
            encoder.dispatch_threadgroups(
                MTL::Size(static_cast<size_t>(n_union_tgs + n_rot_tgs), 1, 1),
                MTL::Size(256, 1, 1));
        }

        const auto [sg1, rps1] = shared_gemv_schedule(rows_, spec_.sh_hid);
        const auto [sg2, rps2] = shared_gemv_schedule(rows_, spec_.dim);

        // Wave 2: routed w1 union concurrent with shared w1 MXFP8 GEMV.
        {
            auto concurrent = encoder.start_concurrent();
            {
                auto* pso_w1 = d.get_kernel("nc_fold_wave2_w1", w1_lib);
                check_pso(pso_w1, 128, "nc_fold_wave2_w1");
                encoder.set_compute_pipeline_state(pso_w1);
                int idx = 0;
                encoder.set_input_array(inputs[4], idx++);
                encoder.set_input_array(xh_w1, idx++);
                encoder.set_input_array(xs_w1, idx++);
                encoder.set_input_array(inputs[5], idx++);
                encoder.set_input_array(inputs[7], idx++);
                encoder.set_input_array(route_table_in, idx++);
                encoder.set_input_array(route_hits_in, idx++);
                encoder.set_bytes(route_mode_, idx++);
                encoder.set_output_array(w1_partial, idx++);
                encoder.dispatch_threadgroups(
                    MTL::Size(static_cast<size_t>(spec_.n_exp / 128),
                              static_cast<size_t>(spec_.parts_w1),
                              static_cast<size_t>(u_cap)),
                    MTL::Size(128, 1, 1));
            }
            {
                auto* pso_sh1 = d.get_kernel("nc_fold_shared_w1_mxfp8", shared_lib);
                check_pso(pso_sh1, static_cast<size_t>(32 * sg1), "nc_fold_shared_w1_mxfp8");
                encoder.set_compute_pipeline_state(pso_sh1);
                int idx = 0;
                encoder.set_input_array(inputs[0], idx++);
                encoder.set_input_array(inputs[12], idx++);
                encoder.set_input_array(inputs[13], idx++);
                encoder.set_output_array(sh_h, idx++);
                const int tg_y1 = (spec_.sh_hid + sg1 * rps1 - 1) / (sg1 * rps1);
                encoder.dispatch_threadgroups(
                    MTL::Size(1, static_cast<size_t>(tg_y1), 1),
                    MTL::Size(32, static_cast<size_t>(sg1), 1));
            }
        }

        // Wave 3: routed w1 finish + clamped ReLU^2 + w2 FWHT-256 plus shared clamped ReLU^2.
        {
            auto* pso = d.get_kernel("nc_fold_wave3_mid", core_lib);
            check_pso(pso, 256, "nc_fold_wave3_mid");
            encoder.set_compute_pipeline_state(pso);
            int idx = 0;
            encoder.set_input_array(w1_partial, idx++);
            encoder.set_input_array(inputs[5], idx++);
            encoder.set_input_array(inputs[7], idx++);
            encoder.set_input_array(inputs[10], idx++);
            encoder.set_input_array(inputs[2], idx++);
            encoder.set_input_array(sh_h, idx++);
            encoder.set_bytes(rows_, idx++);
            encoder.set_bytes(clamp_scale_, idx++);
            encoder.set_output_array(xh_w2, idx++);
            encoder.set_output_array(xs_w2, idx++);
            encoder.set_output_array(sh_act, idx++);
            const int w2_blocks = total_routes * s_w2;
            const int n_routed_tgs = (spec_.parts_w1 == 1)
                ? ((w2_blocks + 7) / 8)
                : ((w2_blocks + 3) / 4);
            const int n_sh_tgs = (rows_ * spec_.sh_hid + 255) / 256;
            encoder.dispatch_threadgroups(
                MTL::Size(static_cast<size_t>(n_routed_tgs + n_sh_tgs), 1, 1),
                MTL::Size(256, 1, 1));
        }

        // Wave 4: routed w2 union concurrent with shared w2 MXFP8 GEMV into outputs[1].
        {
            auto concurrent = encoder.start_concurrent();
            {
                auto* pso_w2 = d.get_kernel("nc_fold_wave4_w2", w2_lib);
                check_pso(pso_w2, 128, "nc_fold_wave4_w2");
                encoder.set_compute_pipeline_state(pso_w2);
                int idx = 0;
                encoder.set_input_array(inputs[8], idx++);
                encoder.set_input_array(xh_w2, idx++);
                encoder.set_input_array(xs_w2, idx++);
                encoder.set_input_array(inputs[9], idx++);
                encoder.set_input_array(inputs[11], idx++);
                encoder.set_input_array(inputs[3], idx++);
                encoder.set_input_array(route_table_in, idx++);
                encoder.set_input_array(route_hits_in, idx++);
                encoder.set_bytes(route_mode_, idx++);
                encoder.set_output_array(w2_partial, idx++);
                encoder.dispatch_threadgroups(
                    MTL::Size(static_cast<size_t>(spec_.k_lat / 128),
                              static_cast<size_t>(spec_.parts_w2),
                              static_cast<size_t>(u_cap)),
                    MTL::Size(128, 1, 1));
            }
            {
                auto* pso_sh2 = d.get_kernel("nc_fold_shared_w2_mxfp8", shared_lib);
                check_pso(pso_sh2, static_cast<size_t>(32 * sg2), "nc_fold_shared_w2_mxfp8");
                encoder.set_compute_pipeline_state(pso_sh2);
                int idx = 0;
                encoder.set_input_array(sh_act, idx++);
                encoder.set_input_array(inputs[14], idx++);
                encoder.set_input_array(inputs[15], idx++);
                encoder.set_output_array(outputs[1], idx++);
                const int tg_y2 = (spec_.dim + sg2 * rps2 - 1) / (sg2 * rps2);
                encoder.dispatch_threadgroups(
                    MTL::Size(1, static_cast<size_t>(tg_y2), 1),
                    MTL::Size(32, static_cast<size_t>(sg2), 1));
            }
        }

        // Wave 5: routed w2 finish + top-k FP32 reduce + optional latent RMSNorm into outputs[0].
        if (spec_.parts_w2 > 1) {
            auto* pso_fin = d.get_kernel("nc_fold_wave5a_w2_finish", core_lib);
            check_pso(pso_fin, 128, "nc_fold_wave5a_w2_finish");
            encoder.set_compute_pipeline_state(pso_fin);
            int idx = 0;
            encoder.set_input_array(w2_partial, idx++);
            encoder.set_input_array(inputs[9], idx++);
            encoder.set_input_array(inputs[11], idx++);
            encoder.set_input_array(inputs[2], idx++);
            encoder.set_input_array(inputs[3], idx++);
            encoder.set_output_array(w2_routes_bf16, idx++);
            encoder.dispatch_threadgroups(
                MTL::Size(static_cast<size_t>(spec_.k_lat / 128),
                          static_cast<size_t>(total_routes), 1),
                MTL::Size(128, 1, 1));
        }
        {
            auto* pso = d.get_kernel("nc_fold_wave5_epilogue", core_lib);
            check_pso(pso, 256, "nc_fold_wave5_epilogue");
            encoder.set_compute_pipeline_state(pso);
            int idx = 0;
            encoder.set_input_array((spec_.parts_w2 > 1) ? w2_routes_bf16 : w2_partial, idx++);
            encoder.set_bytes(rows_, idx++);
            encoder.set_bytes(norm_eps_, idx++);
            if (spec_.has_norm) {
                encoder.set_input_array(inputs[16], idx++);
            }
            encoder.set_output_array(outputs[0], idx++);
            encoder.dispatch_threadgroups(
                MTL::Size(static_cast<size_t>(rows_), 1, 1),
                MTL::Size(256, 1, 1));
        }
    }

    DEFINE_NAME(NemoChonkTrellisFoldedMoE)

    std::vector<mx::Shape> output_shapes(const std::vector<Array>&) override {
        return {{rows_, spec_.k_lat}, {rows_, spec_.dim}};
    }

    bool is_equivalent(const Primitive& other) const override {
        const auto& rhs = static_cast<const NemoChonkTrellisFoldedMoEPrimitive&>(other);
        return spec_ == rhs.spec_ && rows_ == rhs.rows_ && route_mode_ == rhs.route_mode_ &&
               std::bit_cast<uint32_t>(clamp_scale_) == std::bit_cast<uint32_t>(rhs.clamp_scale_) &&
               std::bit_cast<uint32_t>(norm_eps_) == std::bit_cast<uint32_t>(rhs.norm_eps_);
    }

private:
    static std::pair<int, int> shared_gemv_schedule(int lanes, int n) {
        const int sg = n < 128 ? 1 : (n >= 2048 ? 8 : 4);
        const int rps = ((lanes == 4 && n >= 5120) || ((lanes == 5 || lanes == 6) && n >= 512)) ? 2 : 1;
        const int launch_sg = (lanes >= 5 || (lanes == 4 && n >= 5120)) ? sg : 1;
        return {launch_sg, rps};
    }

    static inline constexpr auto nc_fwht128_helper_metal = R"metal(
inline uint4 nc_load_half8_bits(const device half* p) { return *(const device uint4*)p; }

inline void nc_store_bf16_quad_exact(device bfloat* dst, const thread float* zz) {
    device uint* o = (device uint*)dst;
    o[0] = f2bf(zz[0]) | (f2bf(zz[1]) << 16);
    o[1] = f2bf(zz[2]) | (f2bf(zz[3]) << 16);
}

template <typename Scale, typename Signs>
inline void nc_exact_fwht128_row(const threadgroup float* smem_row,
                                 Scale rs, float rs_scale,
                                 Signs osign, int col, uint lane,
                                 thread float* zz) {
    #pragma clang fp reassociate(off) contract(off)
    const int rb = 4 * int(lane);
    const int col_n = col + rb;
    const float4 v = *(const threadgroup float4*)(smem_row + rb);
    zz[0] = v.x * (float(rs[col_n]) * rs_scale);
    zz[1] = v.y * (float(rs[col_n + 1]) * rs_scale);
    zz[2] = v.z * (float(rs[col_n + 2]) * rs_scale);
    zz[3] = v.w * (float(rs[col_n + 3]) * rs_scale);
    fwht128_simd(zz, lane);
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        zz[q] = with_sign(zz[q], osign, col_n + q);
    }
}
)metal";

    static inline constexpr auto nc_routed_body_metal = R"metal(
struct NcFoldedUnionSmem {
    union {
        struct {
            half a[16 * 64];
            uchar b[128 * 64];
        };
        float epilogue[16 * 128];
    };
    float row_xsum[16];
    uint row_hits[16];
};

template <int N_DIM, int K_DIM, int W_CODE, int STEP_CODE, int FINE_CODE,
          int PARTS_DIM, int CENTRE_BITS_C, int RS_BITS_C,
          bool GROUPED_CODE, bool SHARED_X_C, bool IS_W2>
inline void nc_t3_union_partial_body(
    const device uint* w,
    const device half* xh,
    const device float* xsum,
    const device float* rs,
    const device uint* osign,
    const device float* route_w,
    const device uint* table,
    const device uint* route_hits,
    int route_mode,
    int tg_x,
    uint u,
    int part,
    int tid,
    uint lane,
    int sg,
    device void* y_out,
    threadgroup NcFoldedUnionSmem& smem) {
    #pragma clang fp reassociate(off) contract(off)
    static_assert(PARTS_DIM >= 1);
    constexpr int BM = 16;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int SN = 32;
    constexpr int XG_DIM = 256;
    constexpr int S = K_DIM / XG_DIM;
    constexpr float centre = as_type<float>(uint(CENTRE_BITS_C));
    constexpr float rs_scale = as_type<float>(uint(RS_BITS_C));
    (void)rs;
    (void)osign;
    (void)route_w;

    const int split_lo = (part * S) / PARTS_DIM;
    const int split_hi = ((part + 1) * S) / PARTS_DIM;
    const int k_end = split_hi * XG_DIM;
    uint count = 0u;
    uint expert = 0u;
    size_t hits_base = 0u;
    if (route_mode == 0) {
        count = 1u;
        expert = route_hits[u];
        hits_base = size_t(u);
    } else {
        const size_t base = size_t(u) * 3u;
        count = table[base];
        if (count == 0u) return;
        expert = table[base + 1u];
        hits_base = size_t(table[base + 2u]);
    }
    auto get_hit = [&](uint h) -> uint {
        return (route_mode == 0) ? uint(hits_base) : route_hits[hits_base + h];
    };

    const int col = tg_x * BN;
    const device uint* bank = w + size_t(expert) * (size_t(N_DIM / 16) * (K_DIM / 16) * W_CODE);
    const device float* expert_rs = rs + size_t(expert) * N_DIM;
    const device uint* expert_osign = osign + size_t(expert) * (N_DIM / 32);
    const int kc_tile = tid & 3;
    const int group = (tid >> 2) & 3;
    const int nr_tile = tid >> 4;
    const device uint4* wrow = (const device uint4*)bank + size_t(col / 16 + nr_tile) * (K_DIM / 16) * (W_CODE / 4);
    const int n_local_base = nr_tile * 16 + group * 4;
    const int k_local_base = kc_tile * 16;
    const int rb = 4 * int(lane);
    const int a_kvec = tid & 7;
    const int a_m = tid >> 3;

    using Extents = metal::dextents<int32_t, 2>;
    using Strides = metal::array<int32_t, 2>;
    using InputA = metal::tensor<threadgroup half, Extents, metal::tensor_inline>;
    using InputB = metal::tensor<threadgroup uchar, Extents, metal::tensor_inline>;
    InputA ta(smem.a, Extents(BK, BM), Strides{1, BK});
    InputB tb(smem.b, Extents(BK, BN), Strides{1, BK});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, SN, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    using SliceA = decltype(ta.template slice<32, BM>(0, 0));
    using SliceB = decltype(tb.template slice<32, SN>(0, 0));
    auto acc = op.template get_destination_cooperative_tensor<SliceA, SliceB, float>();
    auto make_pair0 = [&]() {
        if constexpr (PARTS_DIM == 1) {
            return op.template get_destination_cooperative_tensor<SliceA, SliceB, float>();
        } else {
            return 0;
        }
    };
    auto pair0 = make_pair0();
    (void)pair0;

    for (uint h0 = 0u; h0 < count; h0 += uint(BM)) {
        if (h0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        const int n_hits = int(min(count - h0, uint(BM)));
        if (tid < BM) {
            smem.row_hits[tid] = (tid < n_hits) ? get_hit(h0 + uint(tid)) : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint a_hit = (a_m < n_hits) ? smem.row_hits[a_m] : 0u;
        const uint a_xrow = SHARED_X_C ? (a_hit / uint(TOPK)) : a_hit;
        const device half* a_row_ptr = xh + size_t(a_xrow) * K_DIM + a_kvec * 8;
        const uint xs_hit = (tid < n_hits) ? smem.row_hits[tid] : 0u;
        const uint xs_xrow = SHARED_X_C ? (xs_hit / uint(TOPK)) : xs_hit;

        if constexpr (PARTS_DIM == 1) {
            #pragma unroll
            for (uint16_t i = 0; i < pair0.get_capacity(); ++i) pair0[i] = 0.0f;
        }

        auto words = trellis_load_union_words<K_DIM, W_CODE, STEP_CODE, FINE_CODE, GROUPED_CODE>(
            wrow, split_lo * (XG_DIM / 16) + kc_tile, lane);
        for (int split = split_lo; split < split_hi; ++split) {
            #pragma unroll
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
            if (tid < BM) {
                smem.row_xsum[tid] = (tid < n_hits) ? xsum[size_t(xs_xrow) * S + split] : 0.0f;
            }
            const int first = split * XG_DIM;
            for (int k = first; k < first + XG_DIM; k += BK) {
                #pragma unroll
                for (int rl = 0; rl < 4; ++rl) {
                    threadgroup uchar4* dst =
                        (threadgroup uchar4*)(smem.b + (n_local_base + rl) * BK + k_local_base);
                    #pragma unroll
                    for (int kq = 0; kq < 4; ++kq) {
                        dst[kq] = decode_quad<STEP_CODE, FINE_CODE>(words, rl * 4 + kq);
                    }
                }
                const int next_k = k + BK;
                if (next_k < k_end) {
                    words = trellis_load_union_words<K_DIM, W_CODE, STEP_CODE, FINE_CODE, GROUPED_CODE>(
                        wrow, next_k / 16 + kc_tile, lane);
                }
                uint4 aval = uint4(0u);
                if (a_m < n_hits) {
                    aval = nc_load_half8_bits(a_row_ptr + k);
                }
                *(threadgroup uint4*)(smem.a + a_m * BK + a_kvec * 8) = aval;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                auto a0 = ta.template slice<32, BM>(0, 0);
                auto b0 = tb.template slice<32, SN>(0, sg * SN);
                op.run(a0, b0, acc);
                auto a1 = ta.template slice<32, BM>(32, 0);
                auto b1 = tb.template slice<32, SN>(32, sg * SN);
                op.run(a1, b1, acc);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            #pragma unroll
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                const auto idx = acc.get_multidimensional_index(i);
                const int m_loc = int(idx[1]);
                if (m_loc < n_hits) {
                    const float partial_s = (acc[i] * 64.0f) - (centre * smem.row_xsum[m_loc]);
                    if constexpr (PARTS_DIM == 1) {
                        pair0[i] = pair0[i] + partial_s;
                    } else {
                        ((device float*)y_out)[(size_t(smem.row_hits[m_loc]) * size_t(S) + size_t(split)) * N_DIM + col + sg * SN + int(idx[0])] =
                            partial_s;
                    }
                }
            }
            if (split + 1 < split_hi) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if constexpr (PARTS_DIM == 1) {
            using Output = metal::tensor<threadgroup float, Extents, metal::tensor_inline>;
            Output out_t(smem.epilogue, Extents(BN, BM), Strides{1, BN});
            pair0.store(out_t.template slice<SN, BM>(sg * SN, 0));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int r = sg; r < n_hits; r += 4) {
                float zz[4];
                nc_exact_fwht128_row(
                    smem.epilogue + r * BN, expert_rs, rs_scale, expert_osign, col, lane, zz);
                const uint hit = smem.row_hits[r];
                if constexpr (IS_W2) {
                    const float rw = route_w[hit];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) zz[q] *= rw;
                    nc_store_bf16_quad_exact((device bfloat*)y_out + size_t(hit) * N_DIM + col + rb, zz);
                } else {
                    *(device bfloat4*)((device bfloat*)y_out + size_t(hit) * N_DIM + col + rb) =
                        bfloat4(bfloat(zz[0]), bfloat(zz[1]), bfloat(zz[2]), bfloat(zz[3]));
                }
            }
        }
    }
}
)metal";

    static MTL::Library* build_core_library(mx::metal::Device& device, const NemoChonkTrellisFoldedSpec& s) {
        const bool split_w1 = (s.parts_w1 > 1);
        const bool split_w2 = (s.parts_w2 > 1);
        const std::string name =
            "vf_nc_trellis_fold_core_d" + std::to_string(s.dim) +
            "_kl" + std::to_string(s.k_lat) +
            "_ne" + std::to_string(s.n_exp) +
            "_sh" + std::to_string(s.sh_hid) +
            "_e" + std::to_string(s.num_experts) +
            "_k" + std::to_string(s.topk) +
            "_sw1_" + (split_w1 ? "1" : "0") +
            "_sw2_" + (split_w2 ? "1" : "0") +
            "_sx" + (s.shared_w1_isign ? "1" : "0") +
            "_nm" + (s.has_norm ? "1" : "0");

        return device.get_library(name, [&] {
            const float rs_scale_256 = vf::trellis::rscale_normalizer(256);
            const int s_w1 = s.k_lat / 256;
            const int s_w2 = s.n_exp / 256;
            const int max_iters = (s.k_lat + 255) / 256;

            std::string src = "#include <metal_stdlib>\nusing namespace metal;\n";
            src += vf::trellis::signs_header;
            src += vf::trellis::nax_rows_header;
            src += kClampedRelu2Header;
            src += nc_fwht128_helper_metal;
            src += "constexpr constant int K_LAT = " + std::to_string(s.k_lat) + ";\n";
            src += "constexpr constant int N_EXP = " + std::to_string(s.n_exp) + ";\n";
            src += "constexpr constant int SH_HID = " + std::to_string(s.sh_hid) + ";\n";
            src += "constexpr constant int EXPERTS = " + std::to_string(s.num_experts) + ";\n";
            src += "constexpr constant int TOPK = " + std::to_string(s.topk) + ";\n";
            src += "constexpr constant int S_W1 = " + std::to_string(s_w1) + ";\n";
            src += "constexpr constant int S_W2 = " + std::to_string(s_w2) + ";\n";
            src += "constexpr constant int MAX_ITERS = " + std::to_string(max_iters) + ";\n";
            src += "constexpr constant bool SHARED_W1_ISIGN = " + std::string(s.shared_w1_isign ? "true" : "false") + ";\n";
            src += "constexpr constant int RS_SCALE_BITS = " + std::to_string(std::bit_cast<int>(rs_scale_256)) + ";\n";
            src += "#define SPLIT_W1_M " + std::to_string(split_w1 ? 1 : 0) + "\n";
            src += "#define SPLIT_W2_M " + std::to_string(split_w2 ? 1 : 0) + "\n";
            src += "#define HAS_NORM_M " + std::to_string(s.has_norm ? 1 : 0) + "\n";

            // Wave 1: optional expert_union_compact + w1 input rotation (ROT = 256).
            src += R"metal(
[[kernel]] void nc_fold_wave1_prep(
    const device bfloat* z_lat [[buffer(0)]],
    const device uint* flat_ids [[buffer(1)]],
    const device uint* w1_isign [[buffer(2)]],
    constant int& rows [[buffer(3)]],
    constant int& route_mode [[buffer(4)]],
    device half* xh_w1 [[buffer(5)]],
    device float* xs_w1 [[buffer(6)]],
    device uint* table [[buffer(7)]],
    device uint* route_hits [[buffer(8)]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp reassociate(off) contract(off)
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int tg = int(threadgroup_position_in_grid.x);

    threadgroup atomic_uint tg_hist[EXPERTS];
    threadgroup uint sg_hits[8];
    threadgroup uint sg_acts[8];

    const int n_union_tgs = (route_mode == 1) ? 1 : 0;
    if (route_mode == 1 && tg == 0) {
        constexpr uint T = 256u;
        const uint routes = uint(rows * TOPK);
        const uint experts = uint(EXPERTS);
        const uint max_active = min(routes, experts);
        for (uint e = tid; e < experts; e += T) {
            atomic_store_explicit(&tg_hist[e], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = tid; r < routes; r += T) {
            const uint e = flat_ids[r];
            if (e < experts) atomic_fetch_add_explicit(&tg_hist[e], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint running_hits = 0u;
        uint running_active = 0u;
        for (uint base = 0u; base < experts; base += T) {
            const uint e = base + tid;
            const uint c = (e < experts) ? atomic_load_explicit(&tg_hist[e], memory_order_relaxed) : 0u;
            const uint act = (c > 0u) ? 1u : 0u;
            const uint hit_local = simd_prefix_exclusive_sum(c);
            const uint act_local = simd_prefix_exclusive_sum(act);
            const uint hit_sg_sum = simd_sum(c);
            const uint act_sg_sum = simd_sum(act);
            if (lane == 0u) {
                sg_hits[sg] = hit_sg_sum;
                sg_acts[sg] = act_sg_sum;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint sg_hit_prefix = 0u;
            uint sg_act_prefix = 0u;
            uint chunk_hits = 0u;
            uint chunk_acts = 0u;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                if (i < sg) {
                    sg_hit_prefix += sg_hits[i];
                    sg_act_prefix += sg_acts[i];
                }
                chunk_hits += sg_hits[i];
                chunk_acts += sg_acts[i];
            }
            if (e < experts && c > 0u) {
                const uint hit_off = running_hits + sg_hit_prefix + hit_local;
                const uint act_rank = running_active + sg_act_prefix + act_local;
                atomic_store_explicit(&tg_hist[e], hit_off, memory_order_relaxed);
                table[act_rank * 3u + 0u] = c;
                table[act_rank * 3u + 1u] = e;
                table[act_rank * 3u + 2u] = hit_off;
            }
            running_hits += chunk_hits;
            running_active += chunk_acts;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint slot = running_active + tid; slot < max_active; slot += T) {
            table[slot * 3u] = 0u;
        }
        for (uint r = tid; r < routes; r += T) {
            const uint e = flat_ids[r];
            if (e < experts) {
                const uint pos = atomic_fetch_add_explicit(&tg_hist[e], 1u, memory_order_relaxed);
                route_hits[pos] = r;
            }
        }
        return;
    }

    const int w1_rows = SHARED_W1_ISIGN ? rows : (rows * TOPK);
    const int blk = (tg - n_union_tgs) * 8 + int(sg);
    if (blk >= w1_rows * S_W1) return;

    const int m = blk / S_W1;
    const int b = blk % S_W1;
    const int first = b * 256;
    const int src_row = SHARED_W1_ISIGN ? m : (m / TOPK);
    const device bfloat* in = z_lat + size_t(src_row) * size_t(K_LAT) + size_t(first);
    const device uint* mask = SHARED_W1_ISIGN
        ? w1_isign
        : (w1_isign + size_t(flat_ids[m]) * size_t(K_LAT / 32));

    const int base = int(lane) * 8;
    const uint s_word = mask[(first + base) >> 5];
    const uint bit0 = uint((first + base) & 31);
    float u[8];
    #pragma unroll
    for (int r = 0; r < 8; r += 4) {
        const vec<bfloat, 4> g4 = *(const device vec<bfloat, 4>*)(in + base + r);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float val = float(g4[c]);
            u[r + c] = as_type<float>(as_type<uint>(val) ^ (((s_word >> (bit0 + uint(r + c))) & 1u) << 31));
        }
    }
    if (lane == 0u) xs_w1[size_t(m) * size_t(S_W1) + size_t(b)] = 256.0f * u[0];

    #pragma unroll
    for (int h = 1; h < 8; h <<= 1) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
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
        for (int r = 0; r < 8; ++r) {
            const float peer = simd_shuffle_xor(u[r], dl);
            u[r] = up ? (peer - u[r]) : (u[r] + peer);
        }
    }
    device half* out = xh_w1 + size_t(m) * size_t(K_LAT) + size_t(first);
    #pragma unroll
    for (int r = 0; r < 8; r += 4) {
        *(device half4*)(out + base + r) = half4(
            half(u[r] / 64.0f), half(u[r + 1] / 64.0f),
            half(u[r + 2] / 64.0f), half(u[r + 3] / 64.0f));
    }
}
)metal";

            // Wave 3: routed w1 finish + clamped ReLU^2 + w2 FWHT-256 plus shared clamped ReLU^2.
            const std::string w1_p_t = split_w1 ? "const device float*" : "const device bfloat*";
            src += "[[kernel]] void nc_fold_wave3_mid(\n    " + w1_p_t + " w1_partial [[buffer(0)]],\n";
            src += R"metal(
    const device float* w1_rs [[buffer(1)]],
    const device uint* w1_osign [[buffer(2)]],
    const device uint* w2_isign [[buffer(3)]],
    const device uint* flat_ids [[buffer(4)]],
    const device bfloat* sh_h [[buffer(5)]],
    constant int& rows [[buffer(6)]],
    constant float& clamp_scale [[buffer(7)]],
    device half* xh_w2 [[buffer(8)]],
    device float* xs_w2 [[buffer(9)]],
    device bfloat* sh_act [[buffer(10)]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp reassociate(off) contract(off)
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const int sg = int(simdgroup_index_in_threadgroup);
    const int tg = int(threadgroup_position_in_grid.x);
    const int total_routes = rows * TOPK;
    const int w2_blocks = total_routes * S_W2;
#if SPLIT_W1_M
    const int n_routed_tgs = (w2_blocks + 3) / 4;
#else
    const int n_routed_tgs = (w2_blocks + 7) / 8;
#endif

    if (tg >= n_routed_tgs) {
        const uint gid = uint(tg - n_routed_tgs) * 256u + tid;
        if (gid < uint(rows * SH_HID)) {
            sh_act[gid] = bfloat(nemochonk_clamped_relu2(float(sh_h[gid]), clamp_scale));
        }
        return;
    }

#if !SPLIT_W1_M
    (void)w1_rs;
    (void)w1_osign;
    const int blk = tg * 8 + sg;
    if (blk >= w2_blocks) return;
    const int hit = blk / S_W2;
    const int b = blk % S_W2;
    const int first = b * 256;
    const uint expert = flat_ids[hit];
    const device bfloat* in = w1_partial + size_t(hit) * size_t(N_EXP) + size_t(first);
    const device uint* mask = w2_isign + size_t(expert) * size_t(N_EXP / 32);
    const int base = int(lane) * 8;
    const uint s_word = mask[(first + base) >> 5];
    const uint bit0 = uint((first + base) & 31);
    float u[8];
    #pragma unroll
    for (int r = 0; r < 8; r += 4) {
        const vec<bfloat, 4> x4 = vec<bfloat, 4>(*(const device packed_vec<bfloat, 4>*)(in + base + r));
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float act = float(bfloat(nemochonk_clamped_relu2(float(x4[c]), clamp_scale)));
            u[r + c] = as_type<float>(as_type<uint>(act) ^ (((s_word >> (bit0 + uint(r + c))) & 1u) << 31));
        }
    }
    if (lane == 0u) xs_w2[size_t(hit) * size_t(S_W2) + size_t(b)] = 256.0f * u[0];
    #pragma unroll
    for (int h = 1; h < 8; h <<= 1) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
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
        for (int r = 0; r < 8; ++r) {
            const float peer = simd_shuffle_xor(u[r], dl);
            u[r] = up ? (peer - u[r]) : (u[r] + peer);
        }
    }
    device half* out = xh_w2 + size_t(hit) * size_t(N_EXP) + size_t(first);
    #pragma unroll
    for (int r = 0; r < 8; r += 4) {
        *(device packed_half4*)(out + base + r) = packed_half4(
            half(u[r] / 64.0f), half(u[r + 1] / 64.0f),
            half(u[r + 2] / 64.0f), half(u[r + 3] / 64.0f));
    }
#else
    constexpr float rs_scale = as_type<float>(uint(RS_SCALE_BITS));
    alignas(16) threadgroup float rot_tmp[4][256];
    const int blk_in_tg = sg >> 1;
    const int sub_sg = sg & 1;
    const int blk = tg * 4 + blk_in_tg;
    const bool active = (blk < w2_blocks);
    int hit = 0;
    int b = 0;
    int first = 0;
    if (active) {
        hit = blk / S_W2;
        b = blk % S_W2;
        first = b * 256;
        const uint expert = flat_ids[hit];
        const int col_n = first + sub_sg * 128 + int(lane) * 4;
        const device float* p = w1_partial + size_t(hit) * size_t(S_W1) * size_t(N_EXP) + size_t(col_n);
        float4 acc_p = float4(0.0f);
        for (int s = 0; s < S_W1; ++s) {
            acc_p = acc_p + *(const device float4*)(p + size_t(s) * size_t(N_EXP));
        }
        const device float* e_rs = w1_rs + size_t(expert) * size_t(N_EXP);
        const device uint* e_osign = w1_osign + size_t(expert) * size_t(N_EXP / 32);
        float zz[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            zz[q] = acc_p[q] * (e_rs[col_n + q] * rs_scale);
        }
        fwht128_simd(zz, lane);
        const device uint* d_mask = w2_isign + size_t(expert) * size_t(N_EXP / 32);
        const uint s_word = d_mask[col_n >> 5];
        const uint bit0 = uint(col_n & 31);
        float u[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float val = with_sign(zz[q], e_osign, col_n + q);
            const float act = float(bfloat(nemochonk_clamped_relu2(float(bfloat(val)), clamp_scale)));
            u[q] = as_type<float>(as_type<uint>(act) ^ (((s_word >> (bit0 + uint(q))) & 1u) << 31));
        }
        if (sub_sg == 0 && lane == 0u) {
            xs_w2[size_t(hit) * size_t(S_W2) + size_t(b)] = 256.0f * u[0];
        }
        #pragma unroll
        for (int h = 1; h < 4; h <<= 1) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if ((r & h) == 0) {
                    const float a2 = u[r];
                    const float b2 = u[r + h];
                    u[r] = a2 + b2;
                    u[r + h] = a2 - b2;
                }
            }
        }
        #pragma unroll
        for (uint dl = 1u; dl < 32u; dl <<= 1) {
            const bool up = (lane & dl) != 0u;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float peer = simd_shuffle_xor(u[r], dl);
                u[r] = up ? (peer - u[r]) : (u[r] + peer);
            }
        }
        *(threadgroup float4*)(rot_tmp[blk_in_tg] + sub_sg * 128 + int(lane) * 4) =
            float4(u[0], u[1], u[2], u[3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (active) {
        device half* out = xh_w2 + size_t(hit) * size_t(N_EXP) + size_t(first);
        const int sub_tid = sub_sg * 32 + int(lane);
        const float o0a = rot_tmp[blk_in_tg][sub_tid];
        const float o1a = rot_tmp[blk_in_tg][sub_tid + 128];
        out[sub_tid]       = half((o0a + o1a) / 64.0f);
        out[sub_tid + 128] = half((o0a - o1a) / 64.0f);
        const float o0b = rot_tmp[blk_in_tg][sub_tid + 64];
        const float o1b = rot_tmp[blk_in_tg][sub_tid + 192];
        out[sub_tid + 64]  = half((o0b + o1b) / 64.0f);
        out[sub_tid + 192] = half((o0b - o1b) / 64.0f);
    }
#endif
}
)metal";

            // Wave 5a (split-K w2 only): parallel per-(route, 128-col) finish to BF16.
            if (split_w2) {
                src += R"metal(
[[kernel]] void nc_fold_wave5a_w2_finish(
    const device float* w2_partial [[buffer(0)]],
    const device float* w2_rs [[buffer(1)]],
    const device uint* w2_osign [[buffer(2)]],
    const device uint* flat_ids [[buffer(3)]],
    const device float* route_w [[buffer(4)]],
    device bfloat* w2_routes [[buffer(5)]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp reassociate(off) contract(off)
    constexpr int BN = 128;
    constexpr float rs_scale = as_type<float>(uint(RS_SCALE_BITS));
    const uint hit = threadgroup_position_in_grid.y;
    const int col = int(threadgroup_position_in_grid.x) * BN;
    const int tid = int(thread_position_in_threadgroup.x);
    const uint lane = thread_index_in_simdgroup;
    threadgroup float4 row4[BN / 4];
    threadgroup float* row = (threadgroup float*)row4;
    const device float* p = w2_partial + size_t(hit) * size_t(S_W2) * size_t(K_LAT) + size_t(col + tid);
    float total = 0.0f;
    for (int s = 0; s < S_W2; ++s) total = total + p[size_t(s) * size_t(K_LAT)];
    row[tid] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup_index_in_threadgroup != 0u) return;
    const uint expert = flat_ids[hit];
    float zz[4];
    nc_exact_fwht128_row(
        row, w2_rs + size_t(expert) * size_t(K_LAT), rs_scale,
        w2_osign + size_t(expert) * size_t(K_LAT / 32), col, lane, zz);
    const float rw = route_w[hit];
    #pragma unroll
    for (int q = 0; q < 4; ++q) zz[q] *= rw;
    nc_store_bf16_quad_exact(w2_routes + size_t(hit) * size_t(K_LAT) + size_t(col + 4 * int(lane)), zz);
}
)metal";
            }

            // Wave 5: top-k FP32 reduce + optional latent RMSNorm from BF16 w2 routes.
            src += R"metal(
[[kernel]] void nc_fold_wave5_epilogue(
    const device bfloat* w2_routes [[buffer(0)]],
    constant int& rows [[buffer(1)]],
    constant float& norm_eps [[buffer(2)]],
)metal";
            int b5 = 3;
            if (s.has_norm) {
                src += "    const device bfloat* norm_w [[buffer(" + std::to_string(b5++) + ")]],\n";
            }
            src += "    device bfloat* out_routed [[buffer(" + std::to_string(b5++) + ")]],\n";
            src += R"metal(
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp reassociate(off) contract(off)
    const uint row = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    if (row >= uint(rows)) return;

    const size_t row_base = size_t(row) * size_t(TOPK);
#if HAS_NORM_M
    float vals[MAX_ITERS];
    float sq_acc = 0.0f;
    #pragma unroll
    for (uint it = 0u; it < uint(MAX_ITERS); ++it) {
        const uint col = tid + it * 256u;
        if (col < uint(K_LAT)) {
            float acc = 0.0f;
            for (uint k = 0u; k < uint(TOPK); ++k) {
                acc = acc + float(w2_routes[(row_base + k) * size_t(K_LAT) + col]);
            }
            const float yb = float(bfloat(acc));
            vals[it] = yb;
            sq_acc = sq_acc + yb * yb;
        }
    }
    sq_acc = simd_sum(sq_acc);
    threadgroup float scratch[9];
    if (lane == 0u) scratch[sg] = sq_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float s = (lane < 8u) ? scratch[lane] : 0.0f;
        s = simd_sum(s);
        if (lane == 0u) {
            scratch[8] = metal::precise::rsqrt(s * (1.0f / float(K_LAT)) + norm_eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = scratch[8];
    #pragma unroll
    for (uint it = 0u; it < uint(MAX_ITERS); ++it) {
        const uint col = tid + it * 256u;
        if (col < uint(K_LAT)) {
            out_routed[size_t(row) * size_t(K_LAT) + col] =
                bfloat((vals[it] * inv) * float(norm_w[col]));
        }
    }
#else
    (void)lane;
    (void)sg;
    (void)norm_eps;
    #pragma unroll
    for (uint it = 0u; it < uint(MAX_ITERS); ++it) {
        const uint col = tid + it * 256u;
        if (col < uint(K_LAT)) {
            float acc = 0.0f;
            for (uint k = 0u; k < uint(TOPK); ++k) {
                acc = acc + float(w2_routes[(row_base + k) * size_t(K_LAT) + col]);
            }
            out_routed[size_t(row) * size_t(K_LAT) + col] = bfloat(acc);
        }
    }
#endif
}
)metal";
            return src;
        });
    }

    static MTL::Library* build_routed_library(
        mx::metal::Device& device,
        bool is_w2,
        int n_dim,
        int k_dim,
        int topk,
        vf::TrellisCode code,
        int parts,
        bool grouped,
        bool shared_x) {
        const std::string name =
            std::string("vf_nc_trellis_fold_") + (is_w2 ? "w2" : "w1") +
            "_n" + std::to_string(n_dim) +
            "_k" + std::to_string(k_dim) +
            "_tk" + std::to_string(topk) +
            "_c" + std::to_string(static_cast<int>(code)) +
            "_p" + std::to_string(parts) +
            (grouped ? "_g1" : "_g0") +
            (shared_x ? "_sx1" : "_sx0");

        return device.get_library(name, [&] {
            const auto p = vf::trellis::parameters(code);
            std::string src =
                "#include <metal_stdlib>\n"
                "#include <metal_tensor>\n"
                "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
                "using namespace metal;\n";
            src += vf::trellis::signs_header;
            src += vf::trellis::codes_header;
            src += vf::trellis::nax_rows_header;
            src += vf::trellis_moe::decode_union_words;
            src += nc_fwht128_helper_metal;
            src += "constexpr constant int N_P = " + std::to_string(n_dim) + ";\n";
            src += "constexpr constant int K_P = " + std::to_string(k_dim) + ";\n";
            src += "constexpr constant int TOPK = " + std::to_string(topk) + ";\n";
            src += "constexpr constant int W_P = " + std::to_string(static_cast<int>(code)) + ";\n";
            src += "constexpr constant int STEP_P = " + std::to_string(p.step) + ";\n";
            src += "constexpr constant int FINE_P = " + std::to_string(p.fine) + ";\n";
            src += "constexpr constant int PARTS_P = " + std::to_string(parts) + ";\n";
            src += "constexpr constant int CENTRE_P_BITS = " + std::to_string(std::bit_cast<int>(p.centre)) + ";\n";
            src += "constexpr constant int RS_P_BITS = " + std::to_string(std::bit_cast<int>(vf::trellis::rscale_normalizer(256))) + ";\n";
            src += "constexpr constant bool GROUPED_P = " + std::string(grouped ? "true" : "false") + ";\n";
            src += "constexpr constant bool SHARED_X_P = " + std::string(shared_x ? "true" : "false") + ";\n";
            src += nc_routed_body_metal;

            const std::string out_t = (parts == 1) ? "device bfloat*" : "device float*";
            if (!is_w2) {
                src +=
                    "[[kernel]] void nc_fold_wave2_w1(\n"
                    "    const device uint* w1_w [[buffer(0)]],\n"
                    "    const device half* xh_w1 [[buffer(1)]],\n"
                    "    const device float* xs_w1 [[buffer(2)]],\n"
                    "    const device float* w1_rs [[buffer(3)]],\n"
                    "    const device uint* w1_osign [[buffer(4)]],\n"
                    "    const device uint* table [[buffer(5)]],\n"
                    "    const device uint* route_hits [[buffer(6)]],\n"
                    "    constant int& route_mode [[buffer(7)]],\n"
                    "    " + out_t + " w1_partial [[buffer(8)]],\n" + R"metal(
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
    alignas(16) threadgroup NcFoldedUnionSmem smem;
    nc_t3_union_partial_body<N_P, K_P, W_P, STEP_P, FINE_P, PARTS_P,
                             CENTRE_P_BITS, RS_P_BITS, GROUPED_P, SHARED_X_P, false>(
        w1_w, xh_w1, xs_w1, w1_rs, w1_osign, nullptr, table, route_hits, route_mode,
        int(threadgroup_position_in_grid.x), threadgroup_position_in_grid.z,
        int(threadgroup_position_in_grid.y), int(thread_position_in_threadgroup.x),
        thread_index_in_simdgroup, int(simdgroup_index_in_threadgroup), w1_partial, smem);
}
)metal";
            } else {
                src +=
                    "[[kernel]] void nc_fold_wave4_w2(\n"
                    "    const device uint* w2_w [[buffer(0)]],\n"
                    "    const device half* xh_w2 [[buffer(1)]],\n"
                    "    const device float* xs_w2 [[buffer(2)]],\n"
                    "    const device float* w2_rs [[buffer(3)]],\n"
                    "    const device uint* w2_osign [[buffer(4)]],\n"
                    "    const device float* route_w [[buffer(5)]],\n"
                    "    const device uint* table [[buffer(6)]],\n"
                    "    const device uint* route_hits [[buffer(7)]],\n"
                    "    constant int& route_mode [[buffer(8)]],\n"
                    "    " + out_t + " w2_partial [[buffer(9)]],\n" + R"metal(
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]) {
    alignas(16) threadgroup NcFoldedUnionSmem smem;
    nc_t3_union_partial_body<N_P, K_P, W_P, STEP_P, FINE_P, PARTS_P,
                             CENTRE_P_BITS, RS_P_BITS, GROUPED_P, false, true>(
        w2_w, xh_w2, xs_w2, w2_rs, w2_osign, route_w, table, route_hits, route_mode,
        int(threadgroup_position_in_grid.x), threadgroup_position_in_grid.z,
        int(threadgroup_position_in_grid.y), int(thread_position_in_threadgroup.x),
        thread_index_in_simdgroup, int(simdgroup_index_in_threadgroup), w2_partial, smem);
}
)metal";
            }
            return src;
        });
    }

    static MTL::Library* build_shared_library(
        mx::metal::Device& device,
        int dim,
        int sh_hid,
        int rows) {
        const auto [sg1, rps1] = shared_gemv_schedule(rows, sh_hid);
        const auto [sg2, rps2] = shared_gemv_schedule(rows, dim);
        const std::string name =
            "vf_nc_trellis_fold_shared_d" + std::to_string(dim) +
            "_sh" + std::to_string(sh_hid) +
            "_r" + std::to_string(rows);

        return device.get_library(name, [&] {
            std::string src = R"metal(
#include <metal_stdlib>
using namespace metal;

inline float4 nc_decode_e4m3x4_f(uint32_t word) {
    const uchar4 b = as_type<uchar4>(word);
    const ushort4 v = ushort4(b & uchar4(0x7Fu));
    const ushort4 sign_bit = ushort4(b & uchar4(0x80u)) << 8;
    const ushort4 u = (v << 7) | (((v + ushort4(1)) >> 7) << 14) | sign_bit;
    return float4(as_type<half4>(u) * half4(256.0h));
}

inline float nc_decode_e8m0_f(uint8_t bits) {
    const uint32_t out = (bits == 0)
        ? 0x400000u
        : (bits == 0xFFu ? 0x7FC00000u : (uint32_t(bits) << 23));
    return as_type<float>(out);
}

template <int SG, int RPS, int W_LANES, int K_IN, int N_OUT>
inline void nc_mxfp8_gemv_body(
    const device bfloat* x,
    const device uint32_t* w,
    const device uint8_t* sc,
    device bfloat* y,
    threadgroup bfloat4* x_tg_flat,
    uint3 threadgroup_position_in_grid,
    uint simdgroup_index_in_threadgroup,
    uint thread_index_in_simdgroup) {
    #pragma clang fp reassociate(off)
    const int sg = int(simdgroup_index_in_threadgroup);
    const int lid = int(thread_index_in_simdgroup);
    const int base_row = int(threadgroup_position_in_grid.y) * (SG * RPS) + sg * RPS;

    const int k_u2 = K_IN / 8;
    const int k_g = K_IN / 32;
    const int k4 = K_IN / 4;
    const device packed_bfloat4* x4 = (const device packed_bfloat4*)x + lid * 2;

    float res[RPS][W_LANES];
    #pragma unroll
    for (int r = 0; r < RPS; ++r) {
        #pragma unroll
        for (int l = 0; l < W_LANES; ++l) {
            res[r][l] = 0.0f;
        }
    }

    const int valid_rows = max(0, min(RPS, N_OUT - base_row));
    if (RPS == 1 && W_LANES > 4 && SG >= 2) {
        const int safe_row = min(base_row, N_OUT - 1);
        const device packed_uint2* w2 = (const device packed_uint2*)w + size_t(safe_row) * k_u2 + lid;
        const device uint8_t* scs = sc + size_t(safe_row) * k_g + (lid >> 2);
        for (int k = 0; k < K_IN; k += 256) {
            const uint2 words = uint2(w2[0]);
            const float s = nc_decode_e8m0_f(scs[0]);
            const float4 wa = nc_decode_e4m3x4_f(words.x);
            const float4 wb = nc_decode_e4m3x4_f(words.y);
            #pragma unroll
            for (int lb = 0; lb < W_LANES; lb += SG) {
                const int load_l = lb + sg;
                if (load_l < W_LANES) {
                    const device packed_bfloat4* xl = x4 + size_t(load_l) * k4;
                    x_tg_flat[sg * 64 + lid * 2] = bfloat4(xl[0]);
                    x_tg_flat[sg * 64 + lid * 2 + 1] = bfloat4(xl[1]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (int dl = 0; dl < SG; ++dl) {
                    if (lb + dl < W_LANES) {
                        const float4 xa = float4(x_tg_flat[dl * 64 + lid * 2]);
                        const float4 xb = float4(x_tg_flat[dl * 64 + lid * 2 + 1]);
                        float acc = 0.0f;
                        acc += xa.x * wa.x;
                        acc += xa.y * wa.y;
                        acc += xa.z * wa.z;
                        acc += xa.w * wa.w;
                        acc += xb.x * wb.x;
                        acc += xb.y * wb.y;
                        acc += xb.z * wb.z;
                        acc += xb.w * wb.w;
                        res[0][lb + dl] += s * acc;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            w2 += 32;
            scs += 8;
            x4 += 64;
        }
    } else if (base_row >= N_OUT) {
        return;
    } else if (valid_rows == RPS) {
        const device packed_uint2* w2 = (const device packed_uint2*)w + size_t(base_row) * k_u2 + lid;
        const device uint8_t* scs = sc + size_t(base_row) * k_g + (lid >> 2);
        for (int k = 0; k < K_IN; k += 256) {
            float4 xa[W_LANES];
            float4 xb[W_LANES];
            #pragma unroll
            for (int l = 0; l < W_LANES; ++l) {
                const device packed_bfloat4* xl = x4 + size_t(l) * k4;
                xa[l] = float4(xl[0]);
                xb[l] = float4(xl[1]);
            }
            #pragma unroll
            for (int r = 0; r < RPS; ++r) {
                const uint2 words = uint2(w2[size_t(r) * k_u2]);
                const float s = nc_decode_e8m0_f(scs[size_t(r) * k_g]);
                const float4 wa = nc_decode_e4m3x4_f(words.x);
                const float4 wb = nc_decode_e4m3x4_f(words.y);
                #pragma unroll
                for (int l = 0; l < W_LANES; ++l) {
                    float acc = 0.0f;
                    acc += xa[l].x * wa.x;
                    acc += xa[l].y * wa.y;
                    acc += xa[l].z * wa.z;
                    acc += xa[l].w * wa.w;
                    acc += xb[l].x * wb.x;
                    acc += xb[l].y * wb.y;
                    acc += xb[l].z * wb.z;
                    acc += xb[l].w * wb.w;
                    res[r][l] += s * acc;
                }
            }
            w2 += 32;
            scs += 8;
            x4 += 64;
        }
    } else {
        const device packed_uint2* w2 = (const device packed_uint2*)w + size_t(base_row) * k_u2 + lid;
        const device uint8_t* scs = sc + size_t(base_row) * k_g + (lid >> 2);
        for (int k = 0; k < K_IN; k += 256) {
            float4 xa[W_LANES];
            float4 xb[W_LANES];
            #pragma unroll
            for (int l = 0; l < W_LANES; ++l) {
                const device packed_bfloat4* xl = x4 + size_t(l) * k4;
                xa[l] = float4(xl[0]);
                xb[l] = float4(xl[1]);
            }
            for (int r = 0; r < valid_rows; ++r) {
                const uint2 words = uint2(w2[size_t(r) * k_u2]);
                const float s = nc_decode_e8m0_f(scs[size_t(r) * k_g]);
                const float4 wa = nc_decode_e4m3x4_f(words.x);
                const float4 wb = nc_decode_e4m3x4_f(words.y);
                #pragma unroll
                for (int l = 0; l < W_LANES; ++l) {
                    float acc = 0.0f;
                    acc += xa[l].x * wa.x;
                    acc += xa[l].y * wa.y;
                    acc += xa[l].z * wa.z;
                    acc += xa[l].w * wa.w;
                    acc += xb[l].x * wb.x;
                    acc += xb[l].y * wb.y;
                    acc += xb[l].z * wb.z;
                    acc += xb[l].w * wb.w;
                    res[r][l] += s * acc;
                }
            }
            w2 += 32;
            scs += 8;
            x4 += 64;
        }
    }

    #pragma unroll
    for (int r = 0; r < RPS; ++r) {
        #pragma unroll
        for (int l = 0; l < W_LANES; ++l) {
            const float v = simd_sum(res[r][l]);
            if (lid == 0 && r < valid_rows) {
                y[size_t(l) * N_OUT + (base_row + r)] = static_cast<bfloat>(v);
            }
        }
    }
}
)metal";
            const int tg1_elems = (rps1 == 1 && rows > 4 && sg1 >= 2) ? (sg1 * 64) : 1;
            const int tg2_elems = (rps2 == 1 && rows > 4 && sg2 >= 2) ? (sg2 * 64) : 1;
            src += "[[kernel]] void nc_fold_shared_w1_mxfp8(\n"
                   "    const device bfloat* x [[buffer(0)]],\n"
                   "    const device uint32_t* w [[buffer(1)]],\n"
                   "    const device uint8_t* sc [[buffer(2)]],\n"
                   "    device bfloat* y [[buffer(3)]],\n"
                   "    uint3 tgid [[threadgroup_position_in_grid]],\n"
                   "    uint sg [[simdgroup_index_in_threadgroup]],\n"
                   "    uint lid [[thread_index_in_simdgroup]]) {\n"
                   "    threadgroup bfloat4 x_tg[" + std::to_string(tg1_elems) + "];\n"
                   "    nc_mxfp8_gemv_body<" + std::to_string(sg1) + ", " + std::to_string(rps1) + ", " +
                   std::to_string(rows) + ", " + std::to_string(dim) + ", " + std::to_string(sh_hid) +
                   ">(x, w, sc, y, x_tg, tgid, sg, lid);\n"
                   "}\n";
            src += "[[kernel]] void nc_fold_shared_w2_mxfp8(\n"
                   "    const device bfloat* x [[buffer(0)]],\n"
                   "    const device uint32_t* w [[buffer(1)]],\n"
                   "    const device uint8_t* sc [[buffer(2)]],\n"
                   "    device bfloat* y [[buffer(3)]],\n"
                   "    uint3 tgid [[threadgroup_position_in_grid]],\n"
                   "    uint sg [[simdgroup_index_in_threadgroup]],\n"
                   "    uint lid [[thread_index_in_simdgroup]]) {\n"
                   "    threadgroup bfloat4 x_tg[" + std::to_string(tg2_elems) + "];\n"
                   "    nc_mxfp8_gemv_body<" + std::to_string(sg2) + ", " + std::to_string(rps2) + ", " +
                   std::to_string(rows) + ", " + std::to_string(sh_hid) + ", " + std::to_string(dim) +
                   ">(x, w, sc, y, x_tg, tgid, sg, lid);\n"
                   "}\n";
            return src;
        });
    }

    NemoChonkTrellisFoldedSpec spec_;
    int rows_;
    int route_mode_;
    float clamp_scale_;
    float norm_eps_;
};

// Returns {y_routed_lat, y_shared} when the five-wave folded path is eligible, or nullopt to fall back.
inline std::optional<std::vector<Array>> try_forward_nemochonk_trellis_folded(
    const TrellisMoe2MatBank& bank,
    const Array& sh_w1_w,
    const Array& sh_w1_sc,
    const Array& sh_w2_w,
    const Array& sh_w2_sc,
    const Array& x_ffn,
    const Array& z_lat,
    const Array& route_ids,
    const Array& route_weights,
    float clamp_scale = kDefaultClampScale,
    const Array* routed_norm_w = nullptr,
    float norm_eps = kDefaultNormEps) {
    if (!trellis_fold_enabled() ||
        !vf::dsv41::mxfp8_gemv::enabled() ||
        mx::default_device() != mx::Device::gpu ||
        !mx::metal::is_nax_available()) {
        return std::nullopt;
    }
    if (x_ffn.ndim() != 2 || z_lat.ndim() != 2 ||
        route_ids.ndim() != 2 || route_weights.ndim() != 2 ||
        sh_w1_w.ndim() != 2 || sh_w1_sc.ndim() != 2 ||
        sh_w2_w.ndim() != 2 || sh_w2_sc.ndim() != 2) {
        return std::nullopt;
    }
    const int rows = x_ffn.shape(0);
    const int dim = x_ffn.shape(1);
    const int k_lat = z_lat.shape(1);
    const int topk = route_ids.shape(1);
    const int sh_hid = sh_w1_w.shape(0);
    const int n_exp = bank.w1.n;
    if (rows < 1 || rows > vf::trellis_moe::union_split_max_rows ||
        z_lat.shape(0) != rows ||
        route_ids.shape(0) != rows || route_weights.shape() != route_ids.shape() ||
        topk < 1 || bank.num_experts < 1 ||
        bank.num_experts > vf::dsv41::moe_fused::kCompactMaxExperts) {
        return std::nullopt;
    }
    if (bank.w1.rot_in != 256 || bank.w2.rot_in != 256 ||
        !vf::trellis::prefill_tile_aligned(bank.w1) ||
        !vf::trellis::prefill_tile_aligned(bank.w2) ||
        bank.w1.k != k_lat || bank.w2.k != n_exp || bank.w2.n != k_lat ||
        k_lat <= 0 || k_lat > 4096 || (k_lat % 256) != 0 ||
        n_exp <= 0 || (n_exp % 256) != 0) {
        return std::nullopt;
    }
    if (dim <= 0 || sh_hid <= 0 || (dim % 256) != 0 || (sh_hid % 256) != 0 ||
        sh_w1_w.dtype() != mx::uint32 || sh_w1_sc.dtype() != mx::uint8 ||
        sh_w2_w.dtype() != mx::uint32 || sh_w2_sc.dtype() != mx::uint8 ||
        !sh_w1_w.flags().row_contiguous || !sh_w1_sc.flags().row_contiguous ||
        !sh_w2_w.flags().row_contiguous || !sh_w2_sc.flags().row_contiguous ||
        sh_w1_w.shape(1) != dim / 4 || sh_w1_sc.shape(0) != sh_hid || sh_w1_sc.shape(1) != dim / 32 ||
        sh_w2_w.shape(0) != dim || sh_w2_w.shape(1) != sh_hid / 4 ||
        sh_w2_sc.shape(0) != dim || sh_w2_sc.shape(1) != sh_hid / 32) {
        return std::nullopt;
    }
    if (routed_norm_w != nullptr && routed_norm_w->size() != static_cast<size_t>(k_lat)) {
        return std::nullopt;
    }

    auto ensure_bf16_contig = [](const Array& a) {
        Array b = (a.dtype() == mx::bfloat16) ? a : mx::astype(a, mx::bfloat16);
        return vf::is_known_row_contiguous(b) ? b : mx::contiguous(b);
    };
    Array x_ffn_c = ensure_bf16_contig(x_ffn);
    Array z_lat_c = ensure_bf16_contig(z_lat);
    Array flat_ids = mx::reshape(
        route_ids.dtype() == mx::uint32 ? route_ids : mx::astype(route_ids, mx::uint32), {-1});
    if (!vf::is_known_row_contiguous(flat_ids)) {
        flat_ids = mx::contiguous(flat_ids);
    }
    Array flat_weights = mx::reshape(
        route_weights.dtype() == mx::float32 ? route_weights : mx::astype(route_weights, mx::float32), {-1});
    if (!vf::is_known_row_contiguous(flat_weights)) {
        flat_weights = mx::contiguous(flat_weights);
    }

    const int total_routes = rows * topk;
    const int route_mode = (rows == 1) ? 0 : 1;
    const int u_cap = (route_mode == 0) ? total_routes : std::min(total_routes, bank.num_experts);
    const int parts_w1 = vf::trellis_moe::decode_union_parts(bank.w1, rows, u_cap);
    const int parts_w2 = vf::trellis_moe::decode_union_parts(bank.w2, rows, u_cap);

    const NemoChonkTrellisFoldedSpec spec{
        dim,
        k_lat,
        n_exp,
        sh_hid,
        bank.num_experts,
        topk,
        bank.w1.code,
        bank.w2.code,
        parts_w1,
        parts_w2,
        bank.w1.grouped_words,
        bank.w2.grouped_words,
        bank.shared_w1_isign,
        routed_norm_w != nullptr,
    };

    std::vector<Array> inputs = {
        std::move(x_ffn_c),
        std::move(z_lat_c),
        std::move(flat_ids),
        std::move(flat_weights),
        bank.w1.words, bank.w1.rscale, bank.w1.isign, bank.w1.osign,
        bank.w2.words, bank.w2.rscale, bank.w2.isign, bank.w2.osign,
        sh_w1_w, sh_w1_sc,
        sh_w2_w, sh_w2_sc,
    };
    if (routed_norm_w != nullptr) {
        inputs.push_back(ensure_bf16_contig(*routed_norm_w));
    }

    ++trellis_folded_calls;
    return Array::make_arrays(
        {{rows, k_lat}, {rows, dim}},
        {mx::bfloat16, mx::bfloat16},
        std::make_shared<NemoChonkTrellisFoldedMoEPrimitive>(
            mx::to_stream(mx::Device::gpu), spec, rows, route_mode, clamp_scale, norm_eps),
        std::move(inputs));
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
