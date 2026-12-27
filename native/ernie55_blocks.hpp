#pragma once

// Core native operators for ERNIE 5.5 Flash Preview:
// - Four-stream mHC (eps outside sqrt, Sinkhorn-20, pre-mix, post-combine)
// - Terminal mhc_contract with dual eps placement switch (outside vs inside sqrt)
// - SiTU-GLU activation and Layer-0 dense MLP
// - Dual-gate Latent MoE with native 3D MXFP4 expert banks and pre-gathered gather_qmm
// - Grouped WO-A projection for HCA
// - Dynamically loaded MultiMax piecewise logit calibration

#include "bailing_quant.hpp"
#include "dsv41_moe_fused.hpp"
#include "ernie55_types.hpp"
#include "metal_kernel.hpp"
#include "text_readout.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace vf::ernie55 {

struct MhcMixes {
    Array pre;   // [N, hc_mult] float32
    Array post;  // [N, hc_mult] float32
    Array comb;  // [N, hc_mult, hc_mult] float32
};

// Replicate single-stream hidden state [N, D] into [N, hc_mult, D].
inline Array mhc_expand_streams(const Array& h, int hc_mult) {
    if (h.ndim() != 2 || hc_mult <= 0) {
        throw std::invalid_argument("mhc_expand_streams: expected 2D [N, D] and hc_mult > 0");
    }
    return mx::broadcast_to(mx::expand_dims(h, 1), {h.shape(0), hc_mult, h.shape(1)});
}

inline constexpr char kMhcSinkhornBody[] = R"metal(
        for (int j = 0; j < HC; ++j) {
            const float va = (m[j] * r) * ap + bias[j];
            pre_t[j] = (1.0f / (1.0f + exp(-va))) + eps;
            const float vb = (m[j + HC] * r) * aq + bias[j + HC];
            post_t[j] = 2.0f * (1.0f / (1.0f + exp(-vb)));
        }

        float mat[HC * HC];
        for (int i = 0; i < HC; ++i) {
            for (int j = 0; j < HC; ++j) {
                const int idx = 2 * HC + i * HC + j;
                mat[i * HC + j] = (m[idx] * r) * ar + bias[idx];
            }
        }

        // Row softmax + eps.
        for (int i = 0; i < HC; ++i) {
            float rmax = mat[i * HC];
            for (int j = 1; j < HC; ++j) {
                rmax = max(rmax, mat[i * HC + j]);
            }
            float sum = 0.0f;
            for (int j = 0; j < HC; ++j) {
                const float e = exp(mat[i * HC + j] - rmax);
                mat[i * HC + j] = e;
                sum += e;
            }
            for (int j = 0; j < HC; ++j) {
                mat[i * HC + j] = mat[i * HC + j] / sum + eps;
            }
        }

        // First Sinkhorn step: column normalization.
        float csum[HC];
        for (int j = 0; j < HC; ++j) {
            float s = 0.0f;
            for (int i = 0; i < HC; ++i) s += mat[i * HC + j];
            csum[j] = s;
        }
        for (int i = 0; i < HC; ++i) {
            for (int j = 0; j < HC; ++j) {
                mat[i * HC + j] /= (csum[j] + eps);
            }
        }

        // Remaining (ITERS - 1) steps: row normalization then column normalization.
        float rsum[HC];
        for (int it = 0; it < ITERS - 1; ++it) {
            for (int i = 0; i < HC; ++i) {
                float s = 0.0f;
                for (int j = 0; j < HC; ++j) s += mat[i * HC + j];
                rsum[i] = s;
            }
            for (int i = 0; i < HC; ++i) {
                for (int j = 0; j < HC; ++j) {
                    mat[i * HC + j] /= (rsum[i] + eps);
                }
            }
            for (int j = 0; j < HC; ++j) {
                float s = 0.0f;
                for (int i = 0; i < HC; ++i) s += mat[i * HC + j];
                csum[j] = s;
            }
            for (int i = 0; i < HC; ++i) {
                for (int j = 0; j < HC; ++j) {
                    mat[i * HC + j] /= (csum[j] + eps);
                }
            }
        }

        for (int idx = 0; idx < HC * HC; ++idx) {
            comb_t[idx] = mat[idx];
        }
        )metal";

// One SIMD group evaluates the 24 routing terms of one row, one term per lane. Lanes 0 to 3
// hold `pre`, 4 to 7 hold `post` and 8 to 23 hold the Sinkhorn matrix, so each step divides
// in one instruction. Sums keep the index order of kMhcSinkhornBody at 0 ULP.
// Expects m, r, eps, ap, aq, ar, bias, lane, post_t and comb_t and defines `term`.
inline constexpr char kMhcSinkhornSimdBody[] = R"metal(
        const uint slot = min(lane, 23u);
        const float term = (m[slot] * r) * (slot < 4u ? ap : slot < 8u ? aq : ar) + bias[slot];
        if (lane >= 4u && lane < 8u) post_t[lane - 4u] = 2.0f * (1.0f / (1.0f + exp(-term)));

        const uint cell = slot < 8u ? 0u : slot - 8u;
        const uint row_lane = 8u + (cell & ~3u), col_lane = 8u + (cell & 3u);
        const float row_max = max(max(max(simd_shuffle(term, row_lane), simd_shuffle(term, row_lane + 1u)),
                                      simd_shuffle(term, row_lane + 2u)), simd_shuffle(term, row_lane + 3u));
        float a = exp(term - row_max);
        a = a / (((simd_shuffle(a, row_lane) + simd_shuffle(a, row_lane + 1u)) +
                  simd_shuffle(a, row_lane + 2u)) + simd_shuffle(a, row_lane + 3u)) + eps;
        for (int it = 0; it < ITERS; ++it) {
            if (it != 0) {
                a /= (((simd_shuffle(a, row_lane) + simd_shuffle(a, row_lane + 1u)) +
                       simd_shuffle(a, row_lane + 2u)) + simd_shuffle(a, row_lane + 3u)) + eps;
            }
            a /= (((simd_shuffle(a, col_lane) + simd_shuffle(a, col_lane + 4u)) +
                   simd_shuffle(a, col_lane + 8u)) + simd_shuffle(a, col_lane + 12u)) + eps;
        }
        if (lane >= 8u && lane < 24u) comb_t[cell] = a;
        )metal";

inline constexpr char kMhcPreWrite[] = R"metal(
        if (lane < 4u) pre_t[lane] = (1.0f / (1.0f + exp(-term))) + eps;
        )metal";

inline Array mhc_alpha_f32(const std::optional<Array>& cached, const Array& raw) {
    if (cached && cached->dtype() == mx::float32 && cached->ndim() == 1 &&
        cached->shape(0) == 1 && cached->flags().row_contiguous) {
        return *cached;
    }
    return mx::contiguous(mx::reshape(mx::astype(raw, mx::float32), {1}));
}

inline Array mhc_bias_f32(const std::optional<Array>& cached, const Array& raw, int mix_hc) {
    if (cached && cached->dtype() == mx::float32 && cached->ndim() == 1 &&
        cached->shape(0) >= mix_hc && cached->flags().row_contiguous) {
        return *cached;
    }
    return mx::contiguous(mx::reshape(mx::astype(raw, mx::float32), {mix_hc}));
}

// GPU Metal kernel for ERNIE 5.5 mHC split + Sinkhorn-20.
// Input proj is [N, (2 + HC) * HC] FP32 and r_inv is 1 / (sqrt(mean(v^2)) + hc_eps).
inline MhcMixes mhc_split_sinkhorn(const Array& proj,
                                   const Array& r_inv,
                                   const MhcWeights& w,
                                   int n,
                                   const Ernie55Config& cfg) {
    const int hc = cfg.hc_mult;
    const int mix_hc = cfg.mhc_proj_dim();
    if (n == 0) {
        return {mx::zeros({0, hc}, mx::float32),
                mx::zeros({0, hc}, mx::float32),
                mx::zeros({0, hc, hc}, mx::float32)};
    }
    auto proj_c = (proj.dtype() == mx::float32 && proj.flags().row_contiguous)
        ? proj
        : mx::contiguous(proj.dtype() == mx::float32 ? proj : mx::astype(proj, mx::float32));
    auto r_c = mx::contiguous(mx::reshape(
        r_inv.dtype() == mx::float32 ? r_inv : mx::astype(r_inv, mx::float32), {n}));
    auto a_pre = mhc_alpha_f32(w.alpha_pre_f32, w.alpha_pre);
    auto a_post = mhc_alpha_f32(w.alpha_post_f32, w.alpha_post);
    auto a_res = mhc_alpha_f32(w.alpha_res_f32, w.alpha_res);
    auto bias_c = mhc_bias_f32(w.bias_f32, w.bias, mix_hc);

    if (mx::default_device() != mx::Device::gpu) {
        const auto normalized = mx::multiply(proj_c, mx::reshape(r_c, {n, 1}));
        const auto scale_and_bias = [&](int start, int end, const Array& alpha) {
            return mx::add(mx::multiply(mx::slice(normalized, {0, start}, {n, end}), alpha),
                           mx::slice(bias_c, {start}, {end}));
        };
        const Array eps(cfg.hc_eps, mx::float32);
        auto pre = mx::add(mx::sigmoid(scale_and_bias(0, hc, a_pre)), eps);
        auto post = mx::multiply(Array(2.0f), mx::sigmoid(scale_and_bias(hc, 2 * hc, a_post)));
        auto comb = mx::add(
            mx::softmax(mx::reshape(scale_and_bias(2 * hc, mix_hc, a_res), {n, hc, hc}), -1, true), eps);
        const auto normalize = [&](const Array& mat, int axis) {
            return mx::divide(mat, mx::add(mx::sum(mat, axis, true), eps));
        };
        comb = normalize(comb, -2);
        for (int i = 1; i < cfg.hc_sinkhorn_iters; ++i) {
            comb = normalize(normalize(comb, -1), -2);
        }
        return {pre, post, comb};
    }

    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_mhc_split_sinkhorn",
        {"proj", "r_inv", "alpha_pre", "alpha_post", "alpha_res", "bias", "n_tokens", "eps_arr"},
        {"pre_out", "post_out", "comb_out"},
        std::string(R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint t = thread_position_in_grid.x;
        if (t >= uint(n_tokens)) return;
        const float eps = eps_arr;
        const float r = r_inv[t];
        const float ap = alpha_pre[0];
        const float aq = alpha_post[0];
        const float ar = alpha_res[0];
        const device float* m = proj + size_t(t) * MIX_HC;
        device float* pre_t = pre_out + size_t(t) * HC;
        device float* post_t = post_out + size_t(t) * HC;
        device float* comb_t = comb_out + size_t(t) * (HC * HC);

        )metal") + kMhcSinkhornBody);

    const uint32_t gx = ((static_cast<uint32_t>(n) + 63u) / 64u) * 64u;
    auto res = kernel(
        {proj_c, r_c, a_pre, a_post, a_res, bias_c,
         Array(n, mx::int32), Array(cfg.hc_eps, mx::float32)},
        {{n, hc}, {n, hc}, {n, hc, hc}},
        {mx::float32, mx::float32, mx::float32},
        {gx, 1u, 1u},
        {64u, 1u, 1u},
        {{"HC", hc}, {"MIX_HC", mix_hc}, {"ITERS", cfg.hc_sinkhorn_iters}},
        std::nullopt, false, {});
    return {res[0], res[1], res[2]};
}

inline constexpr char kErnieQuadIoHeader[] = R"metal(
template <typename T>
inline float4 vf_ernie_read_quad(device const T* p) {
    if constexpr (metal::is_same_v<T, bfloat16_t>) {
        const ushort4 w = ushort4(*reinterpret_cast<device const packed_ushort4*>(p));
        return as_type<float4>(uint4(w) << 16);
    } else {
        return float4(*reinterpret_cast<device const packed_float4*>(p));
    }
}

template <typename T>
inline void vf_ernie_write_quad(device T* p, float4 v) {
    if constexpr (metal::is_same_v<T, bfloat16_t>) {
        const ushort4 w(
            as_type<ushort>(static_cast<bfloat16_t>(v.x)),
            as_type<ushort>(static_cast<bfloat16_t>(v.y)),
            as_type<ushort>(static_cast<bfloat16_t>(v.z)),
            as_type<ushort>(static_cast<bfloat16_t>(v.w)));
        *reinterpret_cast<device packed_ushort4*>(p) = w;
    } else {
        *reinterpret_cast<device packed_float4*>(p) = v;
    }
}

template <typename T>
inline void vf_ernie_write_t4(device T* p, T a, T b, T c, T d) {
    if constexpr (metal::is_same_v<T, bfloat16_t>) {
        *reinterpret_cast<device packed_ushort4*>(p) = ushort4(
            as_type<ushort>(a), as_type<ushort>(b), as_type<ushort>(c), as_type<ushort>(d));
    } else {
        *reinterpret_cast<device packed_float4*>(p) = float4(a, b, c, d);
    }
}
)metal";

// Compute 4-stream mHC routing coefficients from x [N, hc_mult, hidden_size].
// Uses r = 1 / (sqrt(mean(v^2)) + hc_eps) with epsilon outside the square root.
inline Array mhc_project(const Array& rows, const Array& weight, bool exact_lanes,
                         bool pretransposed = false) {
    if (exact_lanes && mx::default_device() == mx::Device::gpu) {
        return vf::bailing::dense_linear_exact_metal(
            rows, pretransposed ? weight : mx::transpose(weight), mx::float32);
    }
    return mx::matmul(rows, pretransposed ? mx::transpose(weight) : weight);
}

// Fuse the cast into the square while preserving the MLX FP32 mean reduction.
inline Array mhc_bf16_square_f32(const Array& x) {
    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_mhc_bf16_square", {"x"}, {"out"},
        R"metal(
        const uint i = thread_position_in_grid.x;
        if (i * 4 >= uint(x_shape[0]) * uint(x_shape[1])) return;
        const float4 v = vf_ernie_read_quad(x + i * 4);
        *reinterpret_cast<device packed_float4*>(out + i * 4) = v * v;
        )metal", kErnieQuadIoHeader);
    const int quads = static_cast<int>(x.size() / 4);
    return kernel({x}, {x.shape()}, {mx::float32}, {((quads + 255) / 256) * 256, 1, 1},
                  {256, 1, 1}, {}, std::nullopt, false, {})[0];
}

inline thread_local uint64_t mhc_bf16_rinv_dispatches = 0;

// Fuse BF16 square, MLX row_reduce_simple mean (1024 threads, 4 reads, 4 blocks)
// and inverse norm for width 16384 into one Metal pass without FP32 temporaries.
inline Array mhc_bf16_rinv_16384_kernel(const Array& x, float eps) {
    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_mhc_bf16_rinv_16384", {"x", "eps_arr"}, {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const size_t row = size_t(threadgroup_position_in_grid.x);
        const size_t lid = size_t(thread_position_in_threadgroup.x);
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const device bfloat16_t* xr = x + row * 16384u + lid * 4u;
        float total = 0.0f;
        for (uint b = 0; b < 4u; ++b) {
            const ushort4 w = ushort4(
                *reinterpret_cast<device const packed_ushort4*>(xr + size_t(b) * 4096u));
            const float4 vf = as_type<float4>(uint4(w) << 16);
            total += vf.x * vf.x;
            total += vf.y * vf.y;
            total += vf.z * vf.z;
            total += vf.w * vf.w;
        }
        total = simd_sum(total);
        threadgroup float shared_vals[32];
        if (lane == 0) {
            shared_vals[sg] = total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            const float sum = simd_sum(shared_vals[lane]);
            if (lane == 0) {
                const float mean_sq = sum * (1.0f / 16384.0f);
                const float denom = metal::precise::sqrt(mean_sq) + eps_arr[0];
                out[row] = 1.0f / denom;
            }
        }
        )metal", "", true);
    const int n = x.shape(0);
    return kernel({x, mx::reshape(Array(eps, mx::float32), {1})},
                  {{n}}, {mx::float32},
                  {n * 1024, 1, 1}, {1024, 1, 1},
                  {}, std::nullopt, false, {})[0];
}

inline bool mhc_bf16_rinv_launches() {
    static const bool launched = vf::launches("ERNIE 5.5 mHC norm inverse", [] {
        auto probe = mhc_bf16_rinv_16384_kernel(mx::zeros({1, 16384}, mx::bfloat16), 1e-6f);
        mx::eval(probe);
    });
    return launched;
}

inline Array mhc_bf16_rinv(const Array& v, float eps) {
    if (mx::default_device() == mx::Device::gpu &&
        v.dtype() == mx::bfloat16 &&
        v.ndim() == 2 &&
        v.shape(0) > 0 &&
        v.shape(0) <= INT32_MAX / 1024 &&
        v.shape(1) == 16384 &&
        mhc_bf16_rinv_launches()) {
        Array out = mhc_bf16_rinv_16384_kernel(v, eps);
        ++mhc_bf16_rinv_dispatches;
        return out;
    }
    Array squares = (v.dtype() == mx::bfloat16 && mx::default_device() == mx::Device::gpu &&
                     v.size() >= 8 && static_cast<uint64_t>(v.size()) <= UINT32_MAX)
        ? mhc_bf16_square_f32(v)
        : mx::square(v.dtype() == mx::float32 ? v : mx::astype(v, mx::float32));
    Array mean_sq = mx::mean(squares, -1, true);
    Array denom = mx::add(mx::sqrt(mean_sq), Array(eps, mx::float32));
    return mx::reshape(mx::divide(Array(1.0f, mx::float32), denom), {v.shape(0)});
}

// Each threadgroup owns one row. Eight SIMD groups cover its 24 projections.
inline MhcMixes mhc_compute_mixes_prefill(const Array& x, const MhcWeights& w,
                                          const Ernie55Config& cfg) {
    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_mhc_prefill", {"x", "weight", "alpha_pre", "alpha_post", "alpha_res", "bias", "eps_arr"},
        {"pre_out", "post_out", "comb_out"},
        std::string(R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint row = threadgroup_position_in_grid.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const int width = x_shape[1];
        const device bfloat16_t* input = x + size_t(row) * width;
        threadgroup float proj[MIX_HC];
        threadgroup float sum_sq;
        float acc[3] = {};
        float sq = 0.0f;
        for (int k = int(lane) * 4; k < width; k += 128) {
            const float4 v = vf_ernie_read_quad(input + k);
            if (sg == 0) {
                sq += v.x * v.x;
                sq += v.y * v.y;
                sq += v.z * v.z;
                sq += v.w * v.w;
            }
            #pragma unroll
            for (uint j = 0; j < 3; ++j) {
                const device float* w_row = weight + size_t(sg + j * 8) * width;
                const float4 wv = vf_ernie_read_quad(w_row + k);
                acc[j] += v.x * wv.x;
                acc[j] += v.y * wv.y;
                acc[j] += v.z * wv.z;
                acc[j] += v.w * wv.w;
            }
        }
        #pragma unroll
        for (uint j = 0; j < 3; ++j) {
            const float total = simd_sum(acc[j]);
            if (lane == 0) proj[sg + j * 8] = total;
        }
        if (sg == 0) {
            const float total = simd_sum(sq);
            if (lane == 0) sum_sq = total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg != 0) return;

        const float eps = eps_arr;
        const float r = 1.0f / (sqrt(sum_sq / float(width)) + eps);
        const float ap = alpha_pre[0];
        const float aq = alpha_post[0];
        const float ar = alpha_res[0];
        const threadgroup float* m = proj;
        device float* pre_t = pre_out + size_t(row) * HC;
        device float* post_t = post_out + size_t(row) * HC;
        device float* comb_t = comb_out + size_t(row) * (HC * HC);
        )metal") + kMhcSinkhornSimdBody + kMhcPreWrite, kErnieQuadIoHeader);
    const int n = x.shape(0);
    auto res = kernel(
        {x, *w.mapping_proj_t,
         mhc_alpha_f32(w.alpha_pre_f32, w.alpha_pre),
         mhc_alpha_f32(w.alpha_post_f32, w.alpha_post),
         mhc_alpha_f32(w.alpha_res_f32, w.alpha_res),
         mhc_bias_f32(w.bias_f32, w.bias, 24), Array(cfg.hc_eps, mx::float32)},
        {{n, 4}, {n, 4}, {n, 4, 4}}, {mx::float32, mx::float32, mx::float32},
        {n * 256, 1, 1}, {256, 1, 1}, {{"HC", 4}, {"MIX_HC", 24}, {"ITERS", cfg.hc_sinkhorn_iters}},
        std::nullopt, false, {});
    return {res[0], res[1], res[2]};
}

inline thread_local uint64_t mhc_prefill_bm8_dispatches = 0;

// Each threadgroup processes 8 rows while reusing the 24 projection weights.
// Preserves the per-row accumulation order of mhc_compute_mixes_prefill at 0 ULP.
inline MhcMixes mhc_compute_mixes_prefill_bm8(const Array& x, const MhcWeights& w,
                                              const Ernie55Config& cfg) {
    constexpr int kBm = 8;
    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_mhc_prefill_bm8",
        {"x", "weight", "alpha_pre", "alpha_post", "alpha_res", "bias", "eps_arr"},
        {"pre_out", "post_out", "comb_out"},
        std::string(R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint row0 = threadgroup_position_in_grid.x * BM;
        const uint n_rows = uint(x_shape[0]);
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const size_t width = size_t(x_shape[1]);
        const uint active_rows = (row0 < n_rows) ? min(uint(BM), n_rows - row0) : 0u;
        if (active_rows == 0u) return;

        threadgroup float proj[BM][MIX_HC];
        threadgroup float sum_sq[BM];
        float acc[BM][3];
        float sq[BM];
        #pragma unroll
        for (uint m = 0u; m < BM; ++m) {
            sq[m] = 0.0f;
            acc[m][0] = 0.0f;
            acc[m][1] = 0.0f;
            acc[m][2] = 0.0f;
        }

        const device bfloat16_t* inputs[BM];
        #pragma unroll
        for (uint m = 0u; m < BM; ++m) {
            inputs[m] = x + size_t(min(row0 + m, n_rows - 1u)) * width;
        }
        const device float* w0 = weight + size_t(sg + 0u) * width;
        const device float* w1 = weight + size_t(sg + 8u) * width;
        const device float* w2 = weight + size_t(sg + 16u) * width;

        for (size_t k = size_t(lane) * 4u; k < width; k += 128u) {
            const float4 wv0 = vf_ernie_read_quad(w0 + k);
            const float4 wv1 = vf_ernie_read_quad(w1 + k);
            const float4 wv2 = vf_ernie_read_quad(w2 + k);
            #pragma unroll
            for (uint m = 0u; m < BM; ++m) {
                const float4 v = vf_ernie_read_quad(inputs[m] + k);
                if (sg == 0u) {
                    sq[m] += v.x * v.x;
                    sq[m] += v.y * v.y;
                    sq[m] += v.z * v.z;
                    sq[m] += v.w * v.w;
                }
                acc[m][0] += v.x * wv0.x;
                acc[m][0] += v.y * wv0.y;
                acc[m][0] += v.z * wv0.z;
                acc[m][0] += v.w * wv0.w;

                acc[m][1] += v.x * wv1.x;
                acc[m][1] += v.y * wv1.y;
                acc[m][1] += v.z * wv1.z;
                acc[m][1] += v.w * wv1.w;

                acc[m][2] += v.x * wv2.x;
                acc[m][2] += v.y * wv2.y;
                acc[m][2] += v.z * wv2.z;
                acc[m][2] += v.w * wv2.w;
            }
        }
        #pragma unroll
        for (uint m = 0u; m < BM; ++m) {
            if (m < active_rows) {
                #pragma unroll
                for (uint j = 0u; j < 3u; ++j) {
                    const float total = simd_sum(acc[m][j]);
                    if (lane == 0u) proj[m][sg + j * 8u] = total;
                }
                if (sg == 0u) {
                    const float total = simd_sum(sq[m]);
                    if (lane == 0u) sum_sq[m] = total;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg >= active_rows) return;
        const uint row = row0 + sg;
        const float eps = eps_arr;
        const float r = 1.0f / (sqrt(sum_sq[sg] / float(width)) + eps);
        const float ap = alpha_pre[0];
        const float aq = alpha_post[0];
        const float ar = alpha_res[0];
        const threadgroup float* m = proj[sg];
        device float* pre_t = pre_out + size_t(row) * HC;
        device float* post_t = post_out + size_t(row) * HC;
        device float* comb_t = comb_out + size_t(row) * (HC * HC);
        )metal") + kMhcSinkhornSimdBody + kMhcPreWrite, kErnieQuadIoHeader, true);
    const int n = x.shape(0);
    const int n_tgs = (n + kBm - 1) / kBm;
    auto res = kernel(
        {mx::contiguous(x), mx::contiguous(*w.mapping_proj_t),
         mhc_alpha_f32(w.alpha_pre_f32, w.alpha_pre),
         mhc_alpha_f32(w.alpha_post_f32, w.alpha_post),
         mhc_alpha_f32(w.alpha_res_f32, w.alpha_res),
         mhc_bias_f32(w.bias_f32, w.bias, 24), Array(cfg.hc_eps, mx::float32)},
        {{n, 4}, {n, 4}, {n, 4, 4}}, {mx::float32, mx::float32, mx::float32},
        {n_tgs * 256, 1, 1}, {256, 1, 1},
        {{"HC", 4}, {"MIX_HC", 24}, {"ITERS", cfg.hc_sinkhorn_iters}, {"BM", kBm}},
        std::nullopt, false, {});
    ++mhc_prefill_bm8_dispatches;
    return {res[0], res[1], res[2]};
}

inline thread_local uint64_t mhc_proj_exact_dispatches = 0;
inline thread_local uint64_t mhc_rinv_sinkhorn_dispatches = 0;

// Row-exact mHC projection [n, K] -> [n, mix_hc] (n <= 32) without host dims allocation.
// Register-only KU=4 unrolling over tiles of up to 8 rows (SG=2) avoids register spill and
// preserves the exact lid*4 stride-128 reduction order of dense_linear_exact_metal at 0 ULP.
inline Array mhc_proj_exact_metal(const Array& x, const Array& w) {
    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_mhc_proj_exact", {"x", "w"}, {"y"},
        R"metal(
        const int n_out = w_shape[0];
        const int k_in = x_shape[1];
        const int m_rows = x_shape[0];
        const int lid = int(thread_index_in_simdgroup);
        const int first = int(threadgroup_position_in_grid.x) * ROWS;
        const int row = int(threadgroup_position_in_grid.y) * SG +
                        int(simdgroup_index_in_threadgroup);
        if (row >= n_out) return;
        const size_t k_in_sz = size_t(k_in);
        const auto w_row = w + size_t(row) * k_in_sz;
        float acc[ROWS];
        #pragma unroll
        for (int m = 0; m < ROWS; ++m) acc[m] = 0.0f;

        size_t k = size_t(lid) * 4u;
        for (; k + 384u < k_in_sz; k += 512u) {
            const float4 wt0 = read_quad(w_row + k);
            const float4 wt1 = read_quad(w_row + k + 128u);
            const float4 wt2 = read_quad(w_row + k + 256u);
            const float4 wt3 = read_quad(w_row + k + 384u);
            #pragma unroll
            for (int m = 0; m < ROWS; ++m) {
                const int rm = FULL_ROWS ? first + m : min(first + m, m_rows - 1);
                const auto xm = x + size_t(rm) * k_in_sz + k;
                acc[m] = accumulate_quad(acc[m], read_quad(xm), wt0);
                acc[m] = accumulate_quad(acc[m], read_quad(xm + 128u), wt1);
                acc[m] = accumulate_quad(acc[m], read_quad(xm + 256u), wt2);
                acc[m] = accumulate_quad(acc[m], read_quad(xm + 384u), wt3);
            }
        }
        for (; k < k_in_sz; k += 128u) {
            const float4 wt0 = read_quad(w_row + k);
            #pragma unroll
            for (int m = 0; m < ROWS; ++m) {
                const int rm = FULL_ROWS ? first + m : min(first + m, m_rows - 1);
                acc[m] = accumulate_quad(acc[m], read_quad(x + size_t(rm) * k_in_sz + k), wt0);
            }
        }
        #pragma unroll
        for (int m = 0; m < ROWS; ++m) {
            if (FULL_ROWS || first + m < m_rows) {
                const float total = simd_sum(acc[m]);
                if (lid == 0) y[size_t(first + m) * size_t(n_out) + size_t(row)] = total;
            }
        }
        )metal",
        vf::bailing::dense_rows_header, true);

    const Array xc = x.flags().row_contiguous ? x : mx::contiguous(x);
    const Array wc = w.flags().row_contiguous ? w : mx::contiguous(w);
    const int m_rows = xc.shape(0);
    const int n_out = wc.shape(0);
    if (m_rows == 0) {
        return mx::zeros({0, n_out}, mx::float32);
    }
    constexpr int sg = 2;
    const int64_t grid_y = ((static_cast<int64_t>(n_out) + sg - 1) / sg) * sg;
    const int tile = m_rows <= 1 ? 1 : m_rows <= 2 ? 2 : m_rows <= 4 ? 4 : m_rows <= 6 ? 6 : 8;
    const int grid_x = 32 * ((m_rows + tile - 1) / tile);
    Array out = kernel({xc, wc}, {{m_rows, n_out}}, {mx::float32},
                       {grid_x, static_cast<int>(grid_y), 1}, {32, sg, 1},
                       {{"T", xc.dtype()}, {"WT", wc.dtype()}, {"OUT_T", mx::float32},
                        {"SG", sg}, {"ROWS", tile}, {"FULL_ROWS", m_rows % tile == 0}},
                       std::nullopt, false, {})[0];
    ++mhc_proj_exact_dispatches;
    return out;
}

// Fuse BF16 width-16384 inverse norm reduction and Sinkhorn-20 into one 128-thread
// Metal pass using a 2D grid {128, n, 1}. Preserves the exact 32-virtual-SG 4-block
// reduction tree of mhc_bf16_rinv_16384_kernel at 0 ULP without 1024-thread TG occupancy loss.
inline MhcMixes mhc_rinv_sinkhorn_16384_kernel(const Array& x,
                                               const Array& proj,
                                               const MhcWeights& w,
                                               int n,
                                               const Ernie55Config& cfg) {
    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_mhc_rinv_sinkhorn_16384",
        {"x", "proj", "alpha_pre", "alpha_post", "alpha_res", "bias", "eps_arr"},
        {"pre_out", "post_out", "comb_out"},
        std::string(R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const size_t row = size_t(threadgroup_position_in_grid.y);
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const device bfloat16_t* x_row = x + row * 16384u;
        threadgroup float shared_vals[32];
        for (uint sg_v = sg; sg_v < 32u; sg_v += 4u) {
            const size_t lid = size_t(sg_v) * 32u + size_t(lane);
            const device bfloat16_t* xr = x_row + lid * 4u;
            float total = 0.0f;
            for (uint b = 0; b < 4u; ++b) {
                const ushort4 wv = ushort4(
                    *reinterpret_cast<device const packed_ushort4*>(xr + size_t(b) * 4096u));
                const float4 vf = as_type<float4>(uint4(wv) << 16);
                total += vf.x * vf.x;
                total += vf.y * vf.y;
                total += vf.z * vf.z;
                total += vf.w * vf.w;
            }
            total = simd_sum(total);
            if (lane == 0) {
                shared_vals[sg_v] = total;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg != 0) return;
        const float sum = simd_sum(shared_vals[lane]);
        const float eps = eps_arr;
        const float mean_sq = sum * (1.0f / 16384.0f);
        const float denom = metal::precise::sqrt(mean_sq) + eps;
        const float r = 1.0f / denom;
        const float ap = alpha_pre[0];
        const float aq = alpha_post[0];
        const float ar = alpha_res[0];
        const device float* m = proj + row * MIX_HC;
        device float* pre_t = pre_out + row * HC;
        device float* post_t = post_out + row * HC;
        device float* comb_t = comb_out + row * (HC * HC);
        )metal") + kMhcSinkhornSimdBody + kMhcPreWrite, "", true);

    const int hc = cfg.hc_mult;
    const int mix_hc = cfg.mhc_proj_dim();
    const Array xc = x.flags().row_contiguous ? x : mx::contiguous(x);
    const Array proj_c = (proj.dtype() == mx::float32 && proj.flags().row_contiguous)
        ? proj
        : mx::contiguous(proj.dtype() == mx::float32 ? proj : mx::astype(proj, mx::float32));
    const Array a_pre = mhc_alpha_f32(w.alpha_pre_f32, w.alpha_pre);
    const Array a_post = mhc_alpha_f32(w.alpha_post_f32, w.alpha_post);
    const Array a_res = mhc_alpha_f32(w.alpha_res_f32, w.alpha_res);
    const Array bias_c = mhc_bias_f32(w.bias_f32, w.bias, mix_hc);
    auto res = kernel(
        {xc, proj_c, a_pre, a_post, a_res, bias_c, Array(cfg.hc_eps, mx::float32)},
        {{n, hc}, {n, hc}, {n, hc, hc}},
        {mx::float32, mx::float32, mx::float32},
        {128, n, 1}, {128, 1, 1},
        {{"HC", hc}, {"MIX_HC", mix_hc}, {"ITERS", cfg.hc_sinkhorn_iters}},
        std::nullopt, false, {});
    return {res[0], res[1], res[2]};
}

inline bool mhc_rinv_sinkhorn_16384_launches() {
    static const bool launched = vf::launches("ERNIE 5.5 mHC rinv+sinkhorn", [] {
        Ernie55Config probe_cfg;
        probe_cfg.hidden_size = 4096;
        probe_cfg.hc_mult = 4;
        probe_cfg.hc_sinkhorn_iters = 20;
        probe_cfg.hc_eps = 1e-6f;
        MhcWeights pw;
        pw.alpha_pre = mx::zeros({1}, mx::float32);
        pw.alpha_post = mx::zeros({1}, mx::float32);
        pw.alpha_res = mx::zeros({1}, mx::float32);
        pw.bias = mx::zeros({24}, mx::float32);
        auto res = mhc_rinv_sinkhorn_16384_kernel(
            mx::zeros({1, 16384}, mx::bfloat16),
            mx::zeros({1, 24}, mx::float32),
            pw, 1, probe_cfg);
        mx::eval(res.pre, res.post, res.comb);
    });
    return launched;
}

inline MhcMixes mhc_compute_mixes(const Array& x,
                                  const MhcWeights& w,
                                  const Ernie55Config& cfg,
                                  bool exact_lanes = true,
                                  bool use_fused = true) {
    if (x.ndim() != 3 || x.shape(1) != cfg.hc_mult || x.shape(2) != cfg.hidden_size) {
        throw std::invalid_argument("mhc_compute_mixes: expected [N, hc_mult, hidden_size]");
    }
    const int n = x.shape(0);
    const int k_dim = cfg.mhc_flat_dim();
    const int mix_hc = cfg.mhc_proj_dim();
    if (w.mapping_proj_t) {
        if (w.mapping_proj_t->ndim() != 2 ||
            w.mapping_proj_t->shape(0) != mix_hc || w.mapping_proj_t->shape(1) != k_dim) {
            throw std::invalid_argument("mhc_compute_mixes: mapping_proj_t shape mismatch");
        }
    } else if (w.mapping_proj.ndim() != 2 ||
               w.mapping_proj.shape(0) != k_dim || w.mapping_proj.shape(1) != mix_hc) {
        throw std::invalid_argument("mhc_compute_mixes: mapping_proj shape mismatch");
    }

    if (n == 0) {
        return {mx::zeros({0, cfg.hc_mult}, mx::float32),
                mx::zeros({0, cfg.hc_mult}, mx::float32),
                mx::zeros({0, cfg.hc_mult, cfg.hc_mult}, mx::float32)};
    }

    const bool bf16_fused = use_fused && n > 0 && w.mapping_proj_t &&
        w.mapping_proj_t->dtype() == mx::float32 && cfg.hc_mult == 4 &&
        x.dtype() == mx::bfloat16 && mx::default_device() == mx::Device::gpu;
    if (bf16_fused && !exact_lanes && n >= 16) {
        if (ernie55_fused_ops_enabled() && (k_dim % 4) == 0 && k_dim >= 8 &&
            n <= (INT32_MAX / 256) * 8) {
            return mhc_compute_mixes_prefill_bm8(mx::reshape(x, {n, k_dim}), w, cfg);
        }
        return mhc_compute_mixes_prefill(mx::reshape(x, {n, k_dim}), w, cfg);
    }

    const bool decode_bf16 = bf16_fused && (exact_lanes || n <= 8);
    Array v = mx::reshape(decode_bf16 ? x : mx::astype(x, mx::float32), {n, k_dim});
    if (decode_bf16 && ernie55_fused_ops_enabled()) {
        const Array vc = v.flags().row_contiguous ? v : mx::contiguous(v);
        Array proj = (n <= 32 && (k_dim % 4) == 0 && k_dim > 0)
            ? mhc_proj_exact_metal(vc, *w.mapping_proj_t)
            : mhc_project(vc, *w.mapping_proj_t, true, true);
        if (k_dim == 16384 && mix_hc == 24 && mhc_rinv_sinkhorn_16384_launches()) {
            MhcMixes out = mhc_rinv_sinkhorn_16384_kernel(vc, proj, w, n, cfg);
            ++mhc_rinv_sinkhorn_dispatches;
            return out;
        }
        Array r_inv = mhc_bf16_rinv(vc, cfg.hc_eps);
        return mhc_split_sinkhorn(proj, r_inv, w, n, cfg);
    }
    Array r_inv = decode_bf16
        ? mhc_bf16_rinv(v, cfg.hc_eps)
        : mx::reshape(mx::divide(Array(1.0f, mx::float32),
                                 mx::add(mx::sqrt(mx::mean(mx::square(v), -1, true)),
                                         Array(cfg.hc_eps, mx::float32))),
                      {n});

    Array proj = w.mapping_proj_t
        ? mhc_project(v, *w.mapping_proj_t, exact_lanes || decode_bf16, true)
        : mhc_project(v, w.mapping_proj.dtype() == mx::float32
                             ? w.mapping_proj
                             : mx::astype(w.mapping_proj, mx::float32),
                      exact_lanes);
    return mhc_split_sinkhorn(proj, r_inv, w, n, cfg);
}

inline MhcMixes mhc_compute_mixes_stock(const Array& x, const MhcWeights& w,
                                        const Ernie55Config& cfg, bool exact_lanes = true) {
    return mhc_compute_mixes(x, w, cfg, exact_lanes, false);
}

// Pre-mix across streams: u = sum_i pre_i * X_i, computed in FP32 and cast to x.dtype().
inline Array mhc_pre_mix(const Array& x, const Array& pre) {
    Array xf = mx::astype(x, mx::float32);
    Array pf = pre.dtype() == mx::float32 ? pre : mx::astype(pre, mx::float32);
    Array u = mx::sum(mx::multiply(mx::expand_dims(pf, -1), xf), 1);
    return u.dtype() == x.dtype() ? u : mx::astype(u, x.dtype());
}

// Stock MLX pre-mix followed by branch RMSNorm (epsilon inside square root).
inline Array mhc_pre_norm_stock(const Array& x,
                                const Array& pre,
                                const Array& norm_weight,
                                float rms_norm_eps) {
    Array u = mhc_pre_mix(x, pre);
    return mx::fast::rms_norm(u, norm_weight, rms_norm_eps);
}

// Fused 1R+1W Metal pre-mix and RMSNorm matching mhc_pre_norm_stock at 0 ULP.
inline Array mhc_pre_norm(const Array& x,
                          const Array& pre,
                          const Array& norm_weight,
                          float rms_norm_eps) {
    if (mx::default_device() != mx::Device::gpu || x.ndim() != 3 || pre.ndim() != 2 ||
        norm_weight.ndim() != 1) {
        return mhc_pre_norm_stock(x, pre, norm_weight, rms_norm_eps);
    }
    const int n = x.shape(0);
    const int hc = x.shape(1);
    const int d = x.shape(2);
    if (n <= 0 || hc <= 0 || hc > 8 || d <= 0 || d > 4096 || (d % 4) != 0 ||
        x.dtype() != norm_weight.dtype() ||
        (x.dtype() != mx::bfloat16 && x.dtype() != mx::float32) ||
        pre.shape(0) != n || pre.shape(1) != hc || norm_weight.shape(0) != d) {
        return mhc_pre_norm_stock(x, pre, norm_weight, rms_norm_eps);
    }

    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_mhc_pre_norm", {"x", "pre", "nw", "eps_arr", "dims"}, {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint row = threadgroup_position_in_grid.x;
        const uint tid = thread_position_in_threadgroup.x;
        const uint n_threads = threads_per_threadgroup.x;
        const uint d = uint(dims[0]);
        const uint hc = uint(dims[1]);
        const float eps = eps_arr;
        const uint idx = tid * 4u;

        float4 u_cached = float4(0.0f);
        float sum_sq = 0.0f;
        if (idx < d) {
            const size_t x_base = size_t(row) * hc * d + idx;
            const size_t p_base = size_t(row) * hc;
            float4 acc = float4(0.0f);
            for (uint i = 0; i < hc; ++i) {
                acc += pre[p_base + i] * vf_ernie_read_quad(x + x_base + size_t(i) * d);
            }
            u_cached = float4(
                float(static_cast<T>(acc.x)), float(static_cast<T>(acc.y)),
                float(static_cast<T>(acc.z)), float(static_cast<T>(acc.w)));
            sum_sq = metal::fma(u_cached.x, u_cached.x, sum_sq);
            sum_sq = metal::fma(u_cached.y, u_cached.y, sum_sq);
            sum_sq = metal::fma(u_cached.z, u_cached.z, sum_sq);
            sum_sq = metal::fma(u_cached.w, u_cached.w, sum_sq);
        }

        sum_sq = simd_sum(sum_sq);
        threadgroup float sg_sums[32];
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint n_sgs = (n_threads + 31u) / 32u;
        if (lane == 0u) sg_sums[sg] = sum_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float total_sq = simd_sum((lane < n_sgs) ? sg_sums[lane] : 0.0f);
            if (lane == 0u) sg_sums[0] = metal::precise::rsqrt(total_sq / float(d) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = sg_sums[0];

        if (idx < d) {
            vf_ernie_write_t4(
                out + size_t(row) * d + idx,
                static_cast<T>(u_cached.x * inv) * nw[idx + 0u],
                static_cast<T>(u_cached.y * inv) * nw[idx + 1u],
                static_cast<T>(u_cached.z * inv) * nw[idx + 2u],
                static_cast<T>(u_cached.w * inv) * nw[idx + 3u]);
        }
        )metal",
        kErnieQuadIoHeader, true);

    Array pf = pre.dtype() == mx::float32 ? pre : mx::astype(pre, mx::float32);
    const uint32_t needed = static_cast<uint32_t>(d / 4);
    const uint32_t tg = std::min(1024u, ((needed + 31u) / 32u) * 32u);
    const int32_t dims_buf[8] = {d, hc};
    return kernel(
        {x, pf, norm_weight, Array(rms_norm_eps, mx::float32), Array(dims_buf, {8}, mx::int32)},
        {{n, d}}, {x.dtype()}, {static_cast<uint32_t>(n) * tg, 1u, 1u}, {tg, 1u, 1u},
        {{"T", x.dtype()}}, std::nullopt, false, {})[0];
}

// Branch input and routing weights of one mHC site. The fused kernel keeps `MhcMixes::pre` in
// registers and allocates two `post` rows for N = 1, so later kernels always bind `device`.
struct MhcBranch {
    Array input;  // [N, hidden_size]
    Array post;   // [N, hc_mult] float32
    Array comb;   // [N, hc_mult, hc_mult] float32
};

// Bias followed by the three alphas, padded to 32 FP32 values.
inline constexpr int kMhcCoefficients = 32;

inline Array mhc_coefficients(const MhcWeights& w) {
    if (w.bias_f32 && w.bias_f32->dtype() == mx::float32 &&
        w.bias_f32->shape() == mx::Shape{kMhcCoefficients} && w.bias_f32->flags().row_contiguous) {
        return *w.bias_f32;
    }
    return mx::contiguous(mx::concatenate(
        {mhc_bias_f32(w.bias_f32, w.bias, 24), mhc_alpha_f32(w.alpha_pre_f32, w.alpha_pre),
         mhc_alpha_f32(w.alpha_post_f32, w.alpha_post), mhc_alpha_f32(w.alpha_res_f32, w.alpha_res),
         mx::zeros({kMhcCoefficients - 27}, mx::float32)}, 0));
}

inline thread_local uint64_t mhc_branch_dispatches = 0;

// Kernel text shared by the branch and terminal kernels. A 256-thread group owns one BF16 row
// of [4, 4096] and reads x once. Four passes per SIMD group rebuild the 32 SIMD group
// reduction trees of mhc_bf16_rinv_16384_kernel and mhc_pre_norm. Defines `mean_sq`.
inline constexpr char kMhcRowMeanSquare[] = R"metal(
        #pragma clang fp reassociate(off) contract(off)
        constexpr uint HC = 4u, D = 4096u;
        const size_t row = size_t(threadgroup_position_in_grid.y);
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const device bfloat16_t* xr = x + row * (HC * D);
        threadgroup float sums[32];
        ushort4 xv[4][HC];
        #pragma unroll
        for (uint v = 0u; v < 4u; ++v) {
            const uint col = ((sg + v * 8u) * 32u + lane) * 4u;
            float total = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < HC; ++i) {
                xv[v][i] = ushort4(*reinterpret_cast<device const packed_ushort4*>(xr + i * D + col));
                const float4 q = as_type<float4>(uint4(xv[v][i]) << 16);
                total += q.x * q.x;
                total += q.y * q.y;
                total += q.z * q.z;
                total += q.w * q.w;
            }
            total = simd_sum(total);
            if (lane == 0u) sums[sg + v * 8u] = total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float mean_sq = simd_sum(sums[lane]) * (1.0f / 16384.0f);
        const uint stream = lane & 3u;
        )metal";

// Mix the streams by `gate` (stream `lane & 3` in each lane), then apply RMSNorm.
inline constexpr char kMhcRowMixNorm[] = R"metal(
        const float pre[HC] = {simd_shuffle(gate, 0u), simd_shuffle(gate, 1u),
                               simd_shuffle(gate, 2u), simd_shuffle(gate, 3u)};
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint v = 0u; v < 4u; ++v) {
            float4 acc = float4(0.0f);
            #pragma unroll
            for (uint i = 0u; i < HC; ++i) {
                acc += pre[i] * as_type<float4>(uint4(xv[v][i]) << 16);
            }
            xv[v][0] = ushort4(
                as_type<ushort>(static_cast<bfloat16_t>(acc.x)), as_type<ushort>(static_cast<bfloat16_t>(acc.y)),
                as_type<ushort>(static_cast<bfloat16_t>(acc.z)), as_type<ushort>(static_cast<bfloat16_t>(acc.w)));
            const float4 u = as_type<float4>(uint4(xv[v][0]) << 16);
            float sq = metal::fma(u.x, u.x, 0.0f);
            sq = metal::fma(u.y, u.y, sq);
            sq = metal::fma(u.z, u.z, sq);
            sq = metal::fma(u.w, u.w, sq);
            sq = simd_sum(sq);
            if (lane == 0u) sums[sg + v * 8u] = sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = metal::precise::rsqrt(simd_sum(sums[lane]) / float(D) + params[1]);
        #pragma unroll
        for (uint v = 0u; v < 4u; ++v) {
            const uint col = ((sg + v * 8u) * 32u + lane) * 4u;
            const float4 u = as_type<float4>(uint4(xv[v][0]) << 16) * inv;
            vf_ernie_write_t4(out + row * D + col,
                static_cast<bfloat16_t>(u.x) * nw[col], static_cast<bfloat16_t>(u.y) * nw[col + 1u],
                static_cast<bfloat16_t>(u.z) * nw[col + 2u], static_cast<bfloat16_t>(u.w) * nw[col + 3u]);
        }
        )metal";

inline Array mhc_row_params(const Ernie55Config& cfg) {
    const float params[8] = {cfg.hc_eps, cfg.rms_norm_eps};
    return Array(params, {8}, mx::float32);
}

// Fuse the inverse norm, Sinkhorn-20, pre-mix and branch RMSNorm at 0 ULP.
inline MhcBranch mhc_branch_kernel(const Array& x, const Array& proj, const Array& norm_weight,
                                   const Array& coefficients, const Ernie55Config& cfg) {
    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_mhc_rinv_sinkhorn_pre_norm", {"x", "proj", "nw", "coef", "params"},
        {"out", "post_out", "comb_out"},
        std::string(kMhcRowMeanSquare) + R"metal(
        const device float* m = proj + row * 24u;
        const float eps = params[0];
        const float r = 1.0f / (metal::precise::sqrt(mean_sq) + eps);
        const float ap = coef[24], aq = coef[25], ar = coef[26];
        const float gate = (1.0f / (1.0f + exp(-((m[stream] * r) * ap + coef[stream])))) + eps;
        )metal" + kMhcRowMixNorm + R"metal(
        if (sg != 0u) return;
        const device float* bias = coef;
        device float* post_t = post_out + row * HC;
        device float* comb_t = comb_out + row * (HC * HC);
        )metal" + kMhcSinkhornSimdBody, kErnieQuadIoHeader, true);
    const int n = x.shape(0);
    auto res = kernel({x, proj, norm_weight, coefficients, mhc_row_params(cfg)},
                      {{n, 4096}, {std::max(n, 2), 4}, {n, 4, 4}}, {mx::bfloat16, mx::float32, mx::float32},
                      {256, n, 1}, {256, 1, 1}, {{"ITERS", cfg.hc_sinkhorn_iters}},
                      std::nullopt, false, {});
    ++mhc_branch_dispatches;
    return {res[0], res[1], res[2]};
}

// True for a BF16 row batch of [4, 4096] streams that the single-row kernels accept.
inline bool mhc_row_kernels_supported(const Array& x, const Array& norm_weight, const Ernie55Config& cfg) {
    return ernie55_fused_ops_enabled() && mx::default_device() == mx::Device::gpu &&
           cfg.hc_mult == 4 && cfg.hidden_size == 4096 && x.dtype() == mx::bfloat16 &&
           x.ndim() == 3 && x.shape(0) > 0 && x.shape(1) == 4 && x.shape(2) == 4096 &&
           norm_weight.dtype() == mx::bfloat16 && norm_weight.shape() == mx::Shape{4096};
}

inline Array mhc_row_projection(const Array& rows, const Array& weight_t) {
    return rows.shape(0) <= 32 ? mhc_proj_exact_metal(rows, weight_t)
                               : mhc_project(rows, weight_t, true, true);
}

// Routing weights and normalized branch input of one mHC site.
inline MhcBranch mhc_branch(const Array& x, const MhcWeights& w, const Array& norm_weight,
                            const Ernie55Config& cfg, bool exact_lanes = true) {
    if (mhc_row_kernels_supported(x, norm_weight, cfg) && (exact_lanes || x.shape(0) <= 8) &&
        w.mapping_proj_t && w.mapping_proj_t->dtype() == mx::float32 &&
        w.mapping_proj_t->shape() == mx::Shape{24, 16384}) {
        const Array rows = mx::contiguous(mx::reshape(x, {x.shape(0), 16384}));
        return mhc_branch_kernel(rows, mhc_row_projection(rows, *w.mapping_proj_t), norm_weight,
                                 mhc_coefficients(w), cfg);
    }
    const auto mix = mhc_compute_mixes(x, w, cfg, exact_lanes);
    return {mhc_pre_norm(x, mix.pre, norm_weight, cfg.rms_norm_eps), mix.post, mix.comb};
}

// Stock MLX post-combine residual update: X'_j = sum_i A_{i, j} * X_i + post_j * y.
// comb has shape [N, hc_mult (src i), hc_mult (dst j)].
inline Array mhc_post_combine_stock(const Array& x_streams,
                                    const Array& branch_y,
                                    const Array& post,
                                    const Array& comb) {
    Array xf = mx::astype(x_streams, mx::float32);
    Array yf = mx::astype(branch_y, mx::float32);
    Array pf = mx::slice(post, {0, 0}, {x_streams.shape(0), post.shape(1)});
    if (pf.dtype() != mx::float32) pf = mx::astype(pf, mx::float32);
    Array cf = comb.dtype() == mx::float32 ? comb : mx::astype(comb, mx::float32);

    // term_res[t, j, d] = sum_i comb[t, i, j] * xf[t, i, d].
    Array term_res = mx::sum(mx::multiply(mx::expand_dims(cf, -1), mx::expand_dims(xf, 2)), 1);
    Array term_branch = mx::multiply(mx::expand_dims(pf, -1), mx::expand_dims(yf, 1));
    Array out = mx::add(term_res, term_branch);
    return out.dtype() == x_streams.dtype() ? out : mx::astype(out, x_streams.dtype());
}

// Fused 1R+1W Metal post-combine residual update avoiding 4D intermediate allocation.
inline Array mhc_post_combine(const Array& x_streams,
                              const Array& branch_y,
                              const Array& post,
                              const Array& comb) {
    if (mx::default_device() != mx::Device::gpu || x_streams.ndim() != 3 ||
        branch_y.ndim() != 2 || post.ndim() != 2 || comb.ndim() != 3) {
        return mhc_post_combine_stock(x_streams, branch_y, post, comb);
    }
    const int n = x_streams.shape(0);
    const int hc = x_streams.shape(1);
    const int d = x_streams.shape(2);
    if (n <= 0 || hc <= 0 || hc > 8 || d <= 0 || (d % 4) != 0 ||
        (x_streams.dtype() != mx::bfloat16 && x_streams.dtype() != mx::float32) ||
        (branch_y.dtype() != mx::bfloat16 && branch_y.dtype() != mx::float32) ||
        branch_y.shape(0) != n || branch_y.shape(1) != d ||
        post.shape(0) < n || post.shape(1) != hc ||
        comb.shape(0) != n || comb.shape(1) != hc || comb.shape(2) != hc) {
        return mhc_post_combine_stock(x_streams, branch_y, post, comb);
    }

    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_mhc_post_combine", {"x", "y", "post", "comb", "dims"}, {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint row = thread_position_in_grid.y;
        const uint col = thread_position_in_grid.x * 4u;
        const uint d = uint(dims[0]);
        const uint hc = uint(dims[1]);
        if (col >= d) return;

        float4 xv[8];
        const size_t x_base = size_t(row) * hc * d + col;
        for (uint i = 0; i < hc; ++i) {
            xv[i] = vf_ernie_read_quad(x + x_base + size_t(i) * d);
        }
        const float4 yv = vf_ernie_read_quad(y + size_t(row) * d + col);
        const size_t c_base = size_t(row) * hc * hc;
        const size_t p_base = size_t(row) * hc;
        for (uint j = 0; j < hc; ++j) {
            float4 res = float4(0.0f);
            for (uint i = 0; i < hc; ++i) {
                res += comb[c_base + size_t(i) * hc + j] * xv[i];
            }
            const float pv = post[p_base + j];
            vf_ernie_write_quad(out + x_base + size_t(j) * d, res + pv * yv);
        }
        )metal",
        kErnieQuadIoHeader, true);

    Array pf = post.dtype() == mx::float32 ? post : mx::astype(post, mx::float32);
    Array cf = comb.dtype() == mx::float32 ? comb : mx::astype(comb, mx::float32);
    const uint32_t quads = static_cast<uint32_t>(d / 4);
    const uint32_t tg_x = std::min(128u, ((quads + 31u) / 32u) * 32u);
    const uint32_t gx = ((quads + tg_x - 1u) / tg_x) * tg_x;
    const int32_t dims_buf[8] = {d, hc};
    return kernel(
        {x_streams, branch_y, pf, cf, Array(dims_buf, {8}, mx::int32)},
        {{n, hc, d}}, {x_streams.dtype()}, {gx, static_cast<uint32_t>(n), 1u}, {tg_x, 1u, 1u},
        {{"X_T", x_streams.dtype()}, {"Y_T", branch_y.dtype()}}, std::nullopt, false, {})[0];
}

inline thread_local uint64_t mhc_post_combine_add2_dispatches = 0;

// Fuse routed and shared MoE BF16 sum into mhc_post_combine at 0 ULP.
inline Array mhc_post_combine_add2(const Array& x_streams,
                                   const Array& y0,
                                   const Array& y1,
                                   const Array& post,
                                   const Array& comb) {
    auto fallback = [&]() -> Array {
        Array total = mx::add(mx::astype(y0, mx::float32), mx::astype(y1, mx::float32));
        Array branch_y = total.dtype() == x_streams.dtype()
            ? total
            : mx::astype(total, x_streams.dtype());
        return mhc_post_combine(x_streams, branch_y, post, comb);
    };
    if (!ernie55_fused_ops_enabled() || mx::default_device() != mx::Device::gpu ||
        x_streams.ndim() != 3 || y0.ndim() != 2 || y1.ndim() != 2 ||
        post.ndim() != 2 || comb.ndim() != 3) {
        return fallback();
    }
    const int n = x_streams.shape(0);
    const int hc = x_streams.shape(1);
    const int d = x_streams.shape(2);
    if (n <= 0 || hc <= 0 || hc > 8 || d < 8 || (d % 4) != 0 ||
        x_streams.dtype() != mx::bfloat16 ||
        y0.dtype() != mx::bfloat16 || y1.dtype() != mx::bfloat16 ||
        y0.shape(0) != n || y0.shape(1) != d ||
        y1.shape(0) != n || y1.shape(1) != d ||
        post.shape(0) < n || post.shape(1) != hc ||
        comb.shape(0) != n || comb.shape(1) != hc || comb.shape(2) != hc) {
        return fallback();
    }

    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_mhc_post_combine_add2",
        {"x", "y0", "y1", "post", "comb", "dims"},
        {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const size_t row = size_t(thread_position_in_grid.y);
        const size_t col = size_t(thread_position_in_grid.x) * 4u;
        const size_t d = size_t(dims[0]);
        const uint hc = uint(dims[1]);
        if (col >= d) return;

        float4 xv[8];
        const size_t x_base = row * size_t(hc) * d + col;
        for (uint i = 0u; i < hc; ++i) {
            xv[i] = vf_ernie_read_quad(x + x_base + size_t(i) * d);
        }
        const size_t y_base = row * d + col;
        const float4 r0 = vf_ernie_read_quad(y0 + y_base);
        const float4 r1 = vf_ernie_read_quad(y1 + y_base);
        const float4 sum = r0 + r1;
        const float4 yv(
            float(static_cast<bfloat16_t>(sum.x)),
            float(static_cast<bfloat16_t>(sum.y)),
            float(static_cast<bfloat16_t>(sum.z)),
            float(static_cast<bfloat16_t>(sum.w)));

        const size_t c_base = row * size_t(hc) * size_t(hc);
        const size_t p_base = row * size_t(hc);
        for (uint j = 0u; j < hc; ++j) {
            float4 res = float4(0.0f);
            for (uint i = 0u; i < hc; ++i) {
                res += comb[c_base + size_t(i) * size_t(hc) + size_t(j)] * xv[i];
            }
            const float pv = post[p_base + size_t(j)];
            vf_ernie_write_quad(out + x_base + size_t(j) * d, res + pv * yv);
        }
        )metal",
        kErnieQuadIoHeader, true);

    Array pf = mx::contiguous(post.dtype() == mx::float32 ? post : mx::astype(post, mx::float32));
    Array cf = mx::contiguous(comb.dtype() == mx::float32 ? comb : mx::astype(comb, mx::float32));
    const uint32_t quads = static_cast<uint32_t>(d / 4);
    const uint32_t tg_x = std::min(128u, ((quads + 31u) / 32u) * 32u);
    const uint32_t gx = ((quads + tg_x - 1u) / tg_x) * tg_x;
    const int32_t dims_buf[8] = {d, hc};
    Array out = kernel(
        {mx::contiguous(x_streams), mx::contiguous(y0), mx::contiguous(y1),
         pf, cf, Array(dims_buf, {8}, mx::int32)},
        {{n, hc, d}}, {mx::bfloat16}, {gx, static_cast<uint32_t>(n), 1u}, {tg_x, 1u, 1u},
        {}, std::nullopt, false, {})[0];
    ++mhc_post_combine_add2_dispatches;
    return out;
}

// Default enabled; set VESPERFORGE_ERNIE55_MHC_CHAIN=0 to disable chained prefill mHC.
inline bool ernie55_mhc_chain_enabled() {
    const char* env = std::getenv("VESPERFORGE_ERNIE55_MHC_CHAIN");
    return (env == nullptr || std::string_view(env) != "0") && ernie55_fused_ops_enabled();
}

inline thread_local uint64_t mhc_post_branch_prefill_bm8_dispatches = 0;

// Output of a chained post-combine and next mHC branch site.
struct MhcPostBranch {
    Array x;          // [N, hc_mult, hidden_size]
    MhcBranch branch; // next site's {input [N, D], post [N, hc_mult], comb [N, hc_mult, hc_mult]}
};

inline bool mhc_post_branch_prefill_supported(const Array& x_streams,
                                              const Array& y0,
                                              const std::optional<Array>& y1,
                                              const Array& post_in,
                                              const Array& comb_in,
                                              const MhcWeights& next_w,
                                              const Array& next_norm_weight,
                                              const Ernie55Config& cfg,
                                              bool exact_lanes) {
    if (exact_lanes || !ernie55_mhc_chain_enabled() || mx::default_device() != mx::Device::gpu) {
        return false;
    }
    if (cfg.hc_mult != 4 || cfg.hidden_size < 8 || cfg.hidden_size > 4096 ||
        (cfg.hidden_size % 4) != 0) {
        return false;
    }
    const int n = x_streams.ndim() == 3 ? x_streams.shape(0) : 0;
    const int d = cfg.hidden_size;
    const int k_dim = cfg.mhc_flat_dim();
    if (n < 16 || n > (INT32_MAX / 256) * 8) return false;
    if (x_streams.dtype() != mx::bfloat16 || x_streams.shape(1) != 4 || x_streams.shape(2) != d) {
        return false;
    }
    if (y0.ndim() != 2 || y0.dtype() != mx::bfloat16 || y0.shape(0) != n || y0.shape(1) != d) {
        return false;
    }
    if (y1) {
        if (y1->ndim() != 2 || y1->dtype() != mx::bfloat16 ||
            y1->shape(0) != n || y1->shape(1) != d) {
            return false;
        }
    }
    if (post_in.ndim() != 2 || post_in.shape(0) < n || post_in.shape(1) != 4) return false;
    if (comb_in.ndim() != 3 || comb_in.shape(0) != n || comb_in.shape(1) != 4 ||
        comb_in.shape(2) != 4) {
        return false;
    }
    if (!next_w.mapping_proj_t || next_w.mapping_proj_t->ndim() != 2 ||
        next_w.mapping_proj_t->dtype() != mx::float32 ||
        next_w.mapping_proj_t->shape(0) != 24 || next_w.mapping_proj_t->shape(1) != k_dim) {
        return false;
    }
    if (next_norm_weight.ndim() != 1 || next_norm_weight.dtype() != mx::bfloat16 ||
        next_norm_weight.shape(0) != d) {
        return false;
    }
    return true;
}

// Fuse mhc_post_combine[_add2], mhc_compute_mixes_prefill_bm8 and mhc_pre_norm into one
// 256-thread Metal pass over BM=8 rows, preserving exact 0-ULP parity with the 3-kernel path.
inline MhcPostBranch mhc_post_branch_prefill_bm8(const Array& x_streams,
                                                 const Array& y0,
                                                 const std::optional<Array>& y1,
                                                 const Array& post_in,
                                                 const Array& comb_in,
                                                 const MhcWeights& next_w,
                                                 const Array& next_norm_weight,
                                                 const Ernie55Config& cfg) {
    constexpr int kBm = 8;
    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_mhc_post_branch_prefill_bm8",
        {"x", "y0", "y1", "post_in", "comb_in", "weight", "nw", "coef", "params"},
        {"x_out", "branch_out", "post_out", "comb_out"},
        std::string(R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint row0 = threadgroup_position_in_grid.x * BM;
        const uint n_rows = uint(x_shape[0]);
        const size_t d = size_t(x_shape[2]);
        const size_t width = size_t(HC) * d;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint active_rows = (row0 < n_rows) ? min(uint(BM), n_rows - row0) : 0u;
        if (active_rows == 0u) return;

        // Stage 1: 256T cooperative post_combine[_add2] for BM=8 rows (1 SG per row).
        if (sg < active_rows) {
            const size_t row = size_t(row0 + sg);
            const size_t c_base = row * size_t(HC) * size_t(HC);
            const size_t p_base = row * size_t(HC);
            float cm[HC * HC];
            float pv[HC];
            #pragma unroll
            for (uint j = 0u; j < HC; ++j) {
                pv[j] = post_in[p_base + size_t(j)];
                #pragma unroll
                for (uint i = 0u; i < HC; ++i) {
                    cm[i * HC + j] = comb_in[c_base + size_t(i) * size_t(HC) + size_t(j)];
                }
            }
            const size_t x_row_base = row * width;
            const size_t y_row_base = row * d;
            for (size_t col = size_t(lane) * 4u; col < d; col += 128u) {
                const size_t x_base = x_row_base + col;
                float4 xv[HC];
                #pragma unroll
                for (uint i = 0u; i < HC; ++i) {
                    xv[i] = vf_ernie_read_quad(x + x_base + size_t(i) * d);
                }
                float4 yv;
                if constexpr (HAS_Y1 != 0) {
                    const float4 r0 = vf_ernie_read_quad(y0 + y_row_base + col);
                    const float4 r1 = vf_ernie_read_quad(y1 + y_row_base + col);
                    const float4 sum = r0 + r1;
                    yv = float4(
                        float(static_cast<bfloat16_t>(sum.x)),
                        float(static_cast<bfloat16_t>(sum.y)),
                        float(static_cast<bfloat16_t>(sum.z)),
                        float(static_cast<bfloat16_t>(sum.w)));
                } else {
                    yv = vf_ernie_read_quad(y0 + y_row_base + col);
                }
                #pragma unroll
                for (uint j = 0u; j < HC; ++j) {
                    float4 res = float4(0.0f);
                    #pragma unroll
                    for (uint i = 0u; i < HC; ++i) {
                        res += cm[i * HC + j] * xv[i];
                    }
                    vf_ernie_write_quad(x_out + x_base + size_t(j) * d, res + pv[j] * yv);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_device);

        // Stage 2: bm8 projection, sum_sq and SIMD Sinkhorn.
        threadgroup float proj[BM][MIX_HC];
        threadgroup float sum_sq[BM];
        threadgroup float pre_s[BM][HC];
        float acc[BM][3];
        float sq[BM];
        #pragma unroll
        for (uint m = 0u; m < BM; ++m) {
            sq[m] = 0.0f;
            acc[m][0] = 0.0f;
            acc[m][1] = 0.0f;
            acc[m][2] = 0.0f;
        }

        const device bfloat16_t* inputs[BM];
        #pragma unroll
        for (uint m = 0u; m < BM; ++m) {
            inputs[m] = x_out + size_t(min(row0 + m, n_rows - 1u)) * width;
        }
        const device float* w0 = weight + size_t(sg + 0u) * width;
        const device float* w1 = weight + size_t(sg + 8u) * width;
        const device float* w2 = weight + size_t(sg + 16u) * width;

        for (size_t k = size_t(lane) * 4u; k < width; k += 128u) {
            const float4 wv0 = vf_ernie_read_quad(w0 + k);
            const float4 wv1 = vf_ernie_read_quad(w1 + k);
            const float4 wv2 = vf_ernie_read_quad(w2 + k);
            #pragma unroll
            for (uint m = 0u; m < BM; ++m) {
                const float4 v = vf_ernie_read_quad(inputs[m] + k);
                if (sg == 0u) {
                    sq[m] += v.x * v.x;
                    sq[m] += v.y * v.y;
                    sq[m] += v.z * v.z;
                    sq[m] += v.w * v.w;
                }
                acc[m][0] += v.x * wv0.x;
                acc[m][0] += v.y * wv0.y;
                acc[m][0] += v.z * wv0.z;
                acc[m][0] += v.w * wv0.w;

                acc[m][1] += v.x * wv1.x;
                acc[m][1] += v.y * wv1.y;
                acc[m][1] += v.z * wv1.z;
                acc[m][1] += v.w * wv1.w;

                acc[m][2] += v.x * wv2.x;
                acc[m][2] += v.y * wv2.y;
                acc[m][2] += v.z * wv2.z;
                acc[m][2] += v.w * wv2.w;
            }
        }
        #pragma unroll
        for (uint m = 0u; m < BM; ++m) {
            if (m < active_rows) {
                #pragma unroll
                for (uint j = 0u; j < 3u; ++j) {
                    const float total = simd_sum(acc[m][j]);
                    if (lane == 0u) proj[m][sg + j * 8u] = total;
                }
                if (sg == 0u) {
                    const float total = simd_sum(sq[m]);
                    if (lane == 0u) sum_sq[m] = total;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < active_rows) {
            const size_t row = size_t(row0 + sg);
            const float eps = params[0];
            const float r = 1.0f / (sqrt(sum_sq[sg] / float(width)) + eps);
            const float ap = coef[24];
            const float aq = coef[25];
            const float ar = coef[26];
            const device float* bias = coef;
            const threadgroup float* m = proj[sg];
            device float* post_t = post_out + row * HC;
            device float* comb_t = comb_out + row * (HC * HC);
        )metal") + kMhcSinkhornSimdBody + R"metal(
            if (lane < 4u) pre_s[sg][lane] = (1.0f / (1.0f + exp(-term))) + eps;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stage 3: mhc_pre_norm reduction tree using pre_s from threadgroup memory.
        threadgroup float sg_sums[2][32];
        const float rms_eps = params[1];
        const uint needed = uint(d / 4u);
        const uint n_sgs = (needed + 31u) / 32u;
        for (uint m = 0u; m < active_rows; ++m) {
            const uint buf = m & 1u;
            const size_t row = size_t(row0 + m);
            const size_t x_row_base = row * width;
            const float p0 = pre_s[m][0];
            const float p1 = pre_s[m][1];
            const float p2 = pre_s[m][2];
            const float p3 = pre_s[m][3];
            ushort4 u_bf16[4];
            #pragma unroll
            for (uint v = 0u; v < 4u; ++v) {
                const uint vsg = sg + v * 8u;
                if (vsg < n_sgs) {
                    const size_t col = size_t(vsg * 32u + lane) * 4u;
                    float sq_v = 0.0f;
                    if (col < d) {
                        const size_t x_base = x_row_base + col;
                        float4 acc_u = float4(0.0f);
                        acc_u += p0 * vf_ernie_read_quad(x_out + x_base + 0u * d);
                        acc_u += p1 * vf_ernie_read_quad(x_out + x_base + 1u * d);
                        acc_u += p2 * vf_ernie_read_quad(x_out + x_base + 2u * d);
                        acc_u += p3 * vf_ernie_read_quad(x_out + x_base + 3u * d);
                        u_bf16[v] = ushort4(
                            as_type<ushort>(static_cast<bfloat16_t>(acc_u.x)),
                            as_type<ushort>(static_cast<bfloat16_t>(acc_u.y)),
                            as_type<ushort>(static_cast<bfloat16_t>(acc_u.z)),
                            as_type<ushort>(static_cast<bfloat16_t>(acc_u.w)));
                        const float4 uc = as_type<float4>(uint4(u_bf16[v]) << 16);
                        sq_v = metal::fma(uc.x, uc.x, sq_v);
                        sq_v = metal::fma(uc.y, uc.y, sq_v);
                        sq_v = metal::fma(uc.z, uc.z, sq_v);
                        sq_v = metal::fma(uc.w, uc.w, sq_v);
                    }
                    sq_v = simd_sum(sq_v);
                    if (lane == 0u) sg_sums[buf][vsg] = sq_v;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                const float total_sq = simd_sum((lane < n_sgs) ? sg_sums[buf][lane] : 0.0f);
                if (lane == 0u) sg_sums[buf][0] = metal::precise::rsqrt(total_sq / float(d) + rms_eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv = sg_sums[buf][0];
            const size_t out_row_base = row * d;
            #pragma unroll
            for (uint v = 0u; v < 4u; ++v) {
                const uint vsg = sg + v * 8u;
                if (vsg < n_sgs) {
                    const size_t col = size_t(vsg * 32u + lane) * 4u;
                    if (col < d) {
                        const float4 uc = as_type<float4>(uint4(u_bf16[v]) << 16);
                        vf_ernie_write_t4(
                            branch_out + out_row_base + col,
                            static_cast<bfloat16_t>(uc.x * inv) * nw[col + 0u],
                            static_cast<bfloat16_t>(uc.y * inv) * nw[col + 1u],
                            static_cast<bfloat16_t>(uc.z * inv) * nw[col + 2u],
                            static_cast<bfloat16_t>(uc.w * inv) * nw[col + 3u]);
                    }
                }
            }
        }
        )metal",
        kErnieQuadIoHeader, true);

    const auto ensure_rc = [](const Array& a) -> Array {
        return a.flags().row_contiguous ? a : mx::contiguous(a);
    };
    const int n = x_streams.shape(0);
    const int d = x_streams.shape(2);
    const int n_tgs = (n + kBm - 1) / kBm;
    const Array xc = ensure_rc(x_streams);
    const Array y0c = ensure_rc(y0);
    const Array y1c = y1 ? ensure_rc(*y1) : y0c;
    const Array pf = ensure_rc(post_in.dtype() == mx::float32 ? post_in : mx::astype(post_in, mx::float32));
    const Array cf = ensure_rc(comb_in.dtype() == mx::float32 ? comb_in : mx::astype(comb_in, mx::float32));
    const Array wc = ensure_rc(*next_w.mapping_proj_t);
    const Array nwc = ensure_rc(next_norm_weight);
    auto res = kernel(
        {xc, y0c, y1c, pf, cf, wc, nwc, mhc_coefficients(next_w), mhc_row_params(cfg)},
        {{n, 4, d}, {n, d}, {n, 4}, {n, 4, 4}},
        {mx::bfloat16, mx::bfloat16, mx::float32, mx::float32},
        {n_tgs * 256, 1, 1}, {256, 1, 1},
        {{"HC", 4}, {"MIX_HC", 24}, {"ITERS", cfg.hc_sinkhorn_iters}, {"BM", kBm},
         {"HAS_Y1", y1.has_value() ? 1 : 0}},
        std::nullopt, false, {});
    ++mhc_post_branch_prefill_bm8_dispatches;
    return {res[0], {res[1], res[2], res[3]}};
}

// Chained post-combine and next mHC branch with stock fallback.
inline MhcPostBranch mhc_post_branch(const Array& x_streams,
                                     const Array& y0,
                                     const std::optional<Array>& y1,
                                     const Array& post_in,
                                     const Array& comb_in,
                                     const MhcWeights& next_w,
                                     const Array& next_norm_weight,
                                     const Ernie55Config& cfg,
                                     bool exact_lanes = true) {
    if (mhc_post_branch_prefill_supported(
            x_streams, y0, y1, post_in, comb_in, next_w, next_norm_weight, cfg, exact_lanes)) {
        return mhc_post_branch_prefill_bm8(
            x_streams, y0, y1, post_in, comb_in, next_w, next_norm_weight, cfg);
    }
    Array x_next = y1
        ? mhc_post_combine_add2(x_streams, y0, *y1, post_in, comb_in)
        : mhc_post_combine(x_streams, y0, post_in, comb_in);
    MhcBranch next_branch = mhc_branch(x_next, next_w, next_norm_weight, cfg, exact_lanes);
    return {std::move(x_next), std::move(next_branch)};
}

// Terminal mhc_contract stream weights:
//   s = sigmoid(scale * (flatten(X) @ fn) / denom + base) + hc_eps
// Supports eps_outside_sqrt = true (denom = sqrt(mean(v^2)) + rms_norm_eps)
// and eps_outside_sqrt = false (denom = sqrt(mean(v^2) + rms_norm_eps)).
inline Array mhc_contract_scores(const Array& x,
                                 const MhcContractWeights& w,
                                 const Ernie55Config& cfg,
                                 std::optional<bool> eps_outside_sqrt_override = std::nullopt,
                                 bool exact_lanes = true) {
    if (x.ndim() != 3 || x.shape(1) != cfg.hc_mult || x.shape(2) != cfg.hidden_size) {
        throw std::invalid_argument("mhc_contract_scores: expected [N, hc_mult, hidden_size]");
    }
    const int n = x.shape(0);
    const int hc = cfg.hc_mult;
    const int k_dim = cfg.mhc_flat_dim();
    if (w.hc_head_fn_t) {
        if (w.hc_head_fn_t->ndim() != 2 ||
            w.hc_head_fn_t->shape(0) != hc || w.hc_head_fn_t->shape(1) != k_dim) {
            throw std::invalid_argument("mhc_contract_scores: hc_head_fn_t shape mismatch");
        }
    } else if (w.hc_head_fn.ndim() != 2 ||
               w.hc_head_fn.shape(0) != k_dim || w.hc_head_fn.shape(1) != hc) {
        throw std::invalid_argument("mhc_contract_scores: hc_head_fn shape mismatch");
    }

    const bool eps_outside = eps_outside_sqrt_override.value_or(cfg.mhc_contract_eps_outside_sqrt);
    Array v = mx::reshape(mx::astype(x, mx::float32), {n, k_dim});
    Array mean_sq = mx::mean(mx::square(v), -1, true);
    Array denom = eps_outside
        ? mx::add(mx::sqrt(mean_sq), Array(cfg.rms_norm_eps, mx::float32))
        : mx::sqrt(mx::add(mean_sq, Array(cfg.rms_norm_eps, mx::float32)));

    Array proj = w.hc_head_fn_t
        ? mhc_project(v, *w.hc_head_fn_t, exact_lanes, true)
        : mhc_project(v, w.hc_head_fn.dtype() == mx::float32
                             ? w.hc_head_fn
                             : mx::astype(w.hc_head_fn, mx::float32),
                      exact_lanes);
    Array scale = mx::reshape(mx::astype(w.hc_head_scale, mx::float32), {1, 1});
    Array base = mx::reshape(mx::slice(mx::astype(mx::flatten(w.hc_head_base), mx::float32), {0}, {hc}), {1, hc});

    Array logits = mx::add(mx::divide(mx::multiply(scale, proj), denom), base);
    return mx::add(mx::sigmoid(logits), Array(cfg.hc_eps, mx::float32));
}

// Collapse 4 streams into single hidden vector [N, D] before final RMSNorm.
inline Array mhc_contract_collapse(const Array& x,
                                   const MhcContractWeights& w,
                                   const Ernie55Config& cfg,
                                   std::optional<bool> eps_outside_sqrt_override = std::nullopt,
                                   bool exact_lanes = true) {
    Array s = mhc_contract_scores(x, w, cfg, eps_outside_sqrt_override, exact_lanes);
    return mhc_pre_mix(x, s);
}

// Base of the four streams followed by the scale, padded to 8 FP32 values.
inline Array mhc_contract_coefficients(const MhcContractWeights& w) {
    if (w.hc_head_base.dtype() == mx::float32 && w.hc_head_base.shape() == mx::Shape{8} &&
        w.hc_head_base.flags().row_contiguous) {
        return w.hc_head_base;
    }
    return mx::contiguous(mx::concatenate(
        {mx::astype(mx::flatten(w.hc_head_base), mx::float32),
         mx::reshape(mx::astype(w.hc_head_scale, mx::float32), {1}), mx::zeros({3}, mx::float32)}, 0));
}

inline thread_local uint64_t mhc_contract_norm_dispatches = 0;

// Fuse the contract scores, stream collapse and final RMSNorm at 0 ULP without FP32 copies of x.
inline Array mhc_contract_norm_kernel(const Array& x, const Array& proj, const Array& norm_weight,
                                      const Array& coefficients, const Ernie55Config& cfg, bool eps_outside) {
    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_mhc_contract_norm", {"x", "proj", "nw", "coef", "params"}, {"out"},
        std::string(kMhcRowMeanSquare) + R"metal(
        const float denom = EPS_OUTSIDE ? metal::precise::sqrt(mean_sq) + params[1]
                                        : metal::precise::sqrt(mean_sq + params[1]);
        const float logit = (coef[4] * proj[row * HC + stream]) / denom + coef[stream];
        // Match mx::sigmoid.
        const float tail = 1.0f / (1.0f + metal::precise::exp(metal::abs(logit)));
        const float gate = ((logit < 0.0f) ? tail : 1.0f - tail) + params[0];
        )metal" + kMhcRowMixNorm, kErnieQuadIoHeader, true);
    const int n = x.shape(0);
    Array out = kernel({x, proj, norm_weight, coefficients, mhc_row_params(cfg)}, {{n, 4096}}, {mx::bfloat16},
                       {256, n, 1}, {256, 1, 1}, {{"EPS_OUTSIDE", eps_outside}}, std::nullopt, false, {})[0];
    ++mhc_contract_norm_dispatches;
    return out;
}

// Collapse 4 streams and apply final RMSNorm (model.norm.weight).
inline Array mhc_contract_norm(const Array& x,
                               const MhcContractWeights& w,
                               const Array& final_norm_weight,
                               const Ernie55Config& cfg,
                               std::optional<bool> eps_outside_sqrt_override = std::nullopt,
                               bool exact_lanes = true) {
    if (exact_lanes && mhc_row_kernels_supported(x, final_norm_weight, cfg) && w.hc_head_fn_t &&
        w.hc_head_fn_t->dtype() == mx::float32 && w.hc_head_fn_t->shape() == mx::Shape{4, 16384}) {
        const Array rows = mx::contiguous(mx::reshape(x, {x.shape(0), 16384}));
        return mhc_contract_norm_kernel(rows, mhc_row_projection(rows, *w.hc_head_fn_t), final_norm_weight,
                                        mhc_contract_coefficients(w), cfg,
                                        eps_outside_sqrt_override.value_or(cfg.mhc_contract_eps_outside_sqrt));
    }
    Array h_raw = mhc_contract_collapse(x, w, cfg, eps_outside_sqrt_override, exact_lanes);
    return mx::fast::rms_norm(h_raw, final_norm_weight, cfg.rms_norm_eps);
}

// Restore the mHC dispatch counters after a prewarm.
struct KeepMhcDispatchCounters {
    const uint64_t projection = mhc_proj_exact_dispatches;
    const uint64_t branch = mhc_branch_dispatches;
    const uint64_t contract = mhc_contract_norm_dispatches;
    const uint64_t add2 = mhc_post_combine_add2_dispatches;
    const uint64_t rinv = mhc_bf16_rinv_dispatches;
    const uint64_t sinkhorn = mhc_rinv_sinkhorn_dispatches;
    const uint64_t prefill_bm8 = mhc_prefill_bm8_dispatches;
    const uint64_t post_branch_bm8 = mhc_post_branch_prefill_bm8_dispatches;
    ~KeepMhcDispatchCounters() {
        mhc_proj_exact_dispatches = projection;
        mhc_branch_dispatches = branch;
        mhc_contract_norm_dispatches = contract;
        mhc_post_combine_add2_dispatches = add2;
        mhc_bf16_rinv_dispatches = rinv;
        mhc_rinv_sinkhorn_dispatches = sinkhorn;
        mhc_prefill_bm8_dispatches = prefill_bm8;
        mhc_post_branch_prefill_bm8_dispatches = post_branch_bm8;
    }
};

// Compile the decode and verify pipelines of the trunk mHC sites and the terminal readout.
// Rows 1 to 8 cover every projection tile.
inline void prewarm_mhc_rows(const MhcWeights& mix, const Array& norm_weight, const MhcContractWeights& contract,
                             const Array& final_norm_weight, const Ernie55Config& cfg) {
    if (!ernie55_fused_ops_enabled() || mx::default_device() != mx::Device::gpu) return;
    const KeepMhcDispatchCounters keep;
    for (int n = 1; n <= 8; ++n) {
        const Array x = mx::zeros({n, cfg.hc_mult, cfg.hidden_size}, mx::bfloat16);
        const auto branch = mhc_branch(x, mix, norm_weight, cfg);
        const Array next = mhc_post_combine(x, branch.input, branch.post, branch.comb);
        mx::eval(next, mhc_post_combine_add2(next, branch.input, branch.input, branch.post, branch.comb),
                 mhc_contract_norm(next, contract, final_norm_weight, cfg));
    }
    if (ernie55_mhc_chain_enabled() && cfg.hc_mult == 4 && cfg.hidden_size >= 8 &&
        cfg.hidden_size <= 4096 && (cfg.hidden_size % 4) == 0 && mix.mapping_proj_t) {
        const Array x16 = mx::zeros({16, cfg.hc_mult, cfg.hidden_size}, mx::bfloat16);
        const Array y16 = mx::zeros({16, cfg.hidden_size}, mx::bfloat16);
        const Array p16 = mx::zeros({16, cfg.hc_mult}, mx::float32);
        const Array c16 = mx::zeros({16, cfg.hc_mult, cfg.hc_mult}, mx::float32);
        const auto pb0 = mhc_post_branch(x16, y16, std::nullopt, p16, c16, mix, norm_weight, cfg, false);
        const auto pb1 = mhc_post_branch(x16, y16, y16, p16, c16, mix, norm_weight, cfg, false);
        mx::eval(pb0.x, pb0.branch.input, pb0.branch.post, pb0.branch.comb,
                 pb1.x, pb1.branch.input, pb1.branch.post, pb1.branch.comb);
    }
}

// Stock MLX SiTU-GLU reference computed in FP32 and returned in input dtype (or explicit out_dtype):
//   SiTU_GLU(g, u) = beta * tanh(g / beta) * sigmoid(g) * linear_beta * tanh(u / linear_beta)
inline Array situ_glu_stock(const Array& g,
                            const Array& u,
                            float beta = 4.0f,
                            float linear_beta = 25.0f,
                            std::optional<mx::Dtype> out_dtype = std::nullopt) {
    Array gf = mx::astype(g, mx::float32);
    Array uf = mx::astype(u, mx::float32);
    Array inv_beta = Array(1.0f / beta, mx::float32);
    Array inv_lbeta = Array(1.0f / linear_beta, mx::float32);
    Array gate_act = mx::multiply(
        mx::multiply(Array(beta, mx::float32), mx::tanh(mx::multiply(gf, inv_beta))),
        mx::sigmoid(gf));
    Array up_act = mx::multiply(
        Array(linear_beta, mx::float32), mx::tanh(mx::multiply(uf, inv_lbeta)));
    Array y = mx::multiply(gate_act, up_act);
    const mx::Dtype target = out_dtype.value_or(g.dtype());
    return y.dtype() == target ? y : mx::astype(y, target);
}

// Fused Metal SiTU-GLU matching situ_glu_stock at 0 ULP.
inline Array situ_glu(const Array& g,
                      const Array& u,
                      float beta = 4.0f,
                      float linear_beta = 25.0f,
                      std::optional<mx::Dtype> out_dtype = std::nullopt) {
    const mx::Dtype target = out_dtype.value_or(g.dtype());
    const int64_t total = static_cast<int64_t>(g.size());
    if (mx::default_device() != mx::Device::gpu || total <= 0 || total > INT32_MAX ||
        g.shape() != u.shape() || g.dtype() != u.dtype() ||
        (g.dtype() != mx::bfloat16 && g.dtype() != mx::float32) ||
        (target != mx::bfloat16 && target != mx::float32)) {
        return situ_glu_stock(g, u, beta, linear_beta, out_dtype);
    }

    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_situ_glu", {"g", "u", "params", "n_elems"}, {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint idx = thread_position_in_grid.x * 4u;
        const uint n = uint(n_elems[0]);
        if (idx >= n) return;
        const float beta = params[0];
        const float inv_beta = params[1];
        const float lbeta = params[2];
        const float inv_lbeta = params[3];
        const auto eval_one = [&](float gf, float uf) {
            const float gate_act = (beta * metal::precise::tanh(gf * inv_beta)) * vf_bailing_sigmoid_f32(gf);
            return gate_act * (lbeta * metal::precise::tanh(uf * inv_lbeta));
        };
        if (idx + 4u <= n) {
            const float4 gf = vf_ernie_read_quad(g + idx);
            const float4 uf = vf_ernie_read_quad(u + idx);
            vf_ernie_write_quad(
                out + idx,
                float4(eval_one(gf.x, uf.x), eval_one(gf.y, uf.y),
                       eval_one(gf.z, uf.z), eval_one(gf.w, uf.w)));
        } else {
            for (uint k = idx; k < n; ++k) {
                out[k] = static_cast<OUT_T>(eval_one(float(g[k]), float(u[k])));
            }
        }
        )metal",
        std::string(vf::bailing::bailing_sigmoid_source) + kErnieQuadIoHeader, true);

    const int32_t n_elems = static_cast<int32_t>(total);
    const float params[4] = {beta, 1.0f / beta, linear_beta, 1.0f / linear_beta};
    const uint32_t n_quads = (static_cast<uint32_t>(n_elems) + 3u) / 4u;
    const uint32_t gx = ((n_quads + 255u) / 256u) * 256u;
    Array flat = kernel(
        {g, u, Array(params, {4}, mx::float32), Array(&n_elems, {1}, mx::int32)},
        {{n_elems}}, {target}, {gx, 1u, 1u}, {256u, 1u, 1u},
        {{"IN_T", g.dtype()}, {"OUT_T", target}}, std::nullopt, false, {})[0];
    return mx::reshape(flat, g.shape());
}

// Layer-0 dense SiTU-GLU MLP: down(SiTU_GLU(gate(x), up(x))).
inline Array dense_situ_mlp_forward(const Array& x,
                                    const DenseSituMlpWeights& w,
                                    const Ernie55Config& cfg,
                                    bool exact_lanes = true) {
    auto [g, u] = w.packed_gate_up.out_dim != 0
        ? vf::bailing::project_fp8_parts(
              x, w.packed_gate_up, std::array{&w.gate_proj, &w.up_proj}, exact_lanes, x.dtype())
        : std::array{ernie55_linear(x, w.gate_proj, exact_lanes, x.dtype()),
                     ernie55_linear(x, w.up_proj, exact_lanes, x.dtype())};
    Array h = situ_glu(g, u, cfg.activation_situ_beta, cfg.activation_situ_linear_beta, x.dtype());
    return ernie55_linear(h, w.down_proj, exact_lanes, x.dtype());
}

struct MoeRouteOutput {
    Array expert_ids;  // [M, top_k] uint32
    Array weights;     // [M, top_k] float32
    Array raw_scores;  // [M, E] float32 (unbiased dual-sigmoid sum)
};

// Map FP32 scores [M, E] to unique ascending uint64 keys so smaller key means
// higher score and ties break deterministically to the smaller expert index.
inline Array scores_to_desc_keys_gpu(const Array& scores) {
    const int rows = scores.shape(0);
    const int cols = scores.shape(1);
    const int total = rows * cols;
    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_scores_to_desc_keys",
        {"scores", "dims"},
        {"keys"},
        R"metal(
        const uint gid = thread_position_in_grid.x;
        const uint total = uint(dims[0]);
        const uint cols = uint(dims[1]);
        if (gid >= total) return;
        const float v = scores[gid];
        uint desc_ord = 0xFFFFFFFFu;
        if (!metal::isnan(v)) {
            const uint bits = as_type<uint>(v);
            const uint asc_ord = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
            desc_ord = ~asc_ord;
        }
        const uint col = gid % cols;
        keys[gid] = (uint64_t(desc_ord) << 32) | uint64_t(col);
        )metal");
    const int32_t dims_buf[8] = {total, cols};
    const uint32_t gx = ((static_cast<uint32_t>(total) + 127u) / 128u) * 128u;
    return kernel({mx::contiguous(scores), Array(dims_buf, {8}, mx::int32)},
                  {{rows, cols}},
                  {mx::uint64},
                  {gx, 1u, 1u},
                  {128u, 1u, 1u},
                  {},
                  std::nullopt, false, {})[0];
}

// Dual-gate sigmoid router for ERNIE 5.5 Latent MoE:
//   s_i = sigmoid(W_gate x)_i + sigmoid(W_gate_1 x)_i
//   rank by s_i + e_score_correction_bias_i (bias used for ranking only)
//   a_i = (s_i / max(sum_selected(s), 1e-20)) * routed_scaling_factor_param_i
inline MoeRouteOutput ernie55_moe_route_from_logits_stock(const Array& logits_0,
                                                        const Array& logits_1,
                                                        const LatentMoeWeights& w,
                                                        const Ernie55Config& cfg) {
    const int m = logits_0.shape(0);
    const int num_experts = cfg.n_routed_experts;
    const int top_k = cfg.num_experts_per_tok;

    Array s = mx::add(mx::sigmoid(logits_0), mx::sigmoid(logits_1));

    Array bias_f = mx::reshape(mx::astype(w.e_score_correction_bias, mx::float32), {1, num_experts});
    Array biased = mx::add(s, bias_f);
    Array keys = scores_to_desc_keys_gpu(biased);

    Array top_unsorted = (top_k < num_experts)
        ? mx::slice(mx::argpartition(keys, top_k, -1), {0, 0}, {m, top_k})
        : mx::argsort(keys, -1);
    Array top_keys = mx::take_along_axis(keys, top_unsorted, -1);
    Array within = mx::argsort(top_keys, -1);
    Array expert_ids = mx::astype(mx::take_along_axis(top_unsorted, within, -1), mx::uint32);

    Array s_sel = mx::take_along_axis(s, expert_ids, -1);
    Array s_norm = s_sel;
    if (cfg.norm_topk_prob) {
        Array denom = mx::maximum(mx::sum(s_sel, -1, true), Array(1e-20f, mx::float32));
        s_norm = mx::divide(s_sel, denom);
    }

    Array weights = s_norm;
    if (cfg.routed_scaling_factor_learnable) {
        Array scale_p = mx::reshape(
            mx::astype(w.routed_scaling_factor_param, mx::float32), {num_experts});
        Array sel_scale = mx::take(scale_p, expert_ids, 0);
        weights = mx::multiply(s_norm, sel_scale);
    } else {
        weights = mx::multiply(s_norm, Array(cfg.routed_scaling_factor, mx::float32));
    }
    return {expert_ids, weights, s};
}

inline MoeRouteOutput ernie55_moe_route_stock(const Array& x,
                                              const LatentMoeWeights& w,
                                              const Ernie55Config& cfg,
                                              bool exact_lanes = true) {
    Array logits_0 = ernie55_linear(x, w.gate, exact_lanes, mx::float32);
    Array logits_1 = ernie55_linear(x, w.gate_1, exact_lanes, mx::float32);
    return ernie55_moe_route_from_logits_stock(logits_0, logits_1, w, cfg);
}

// Set VESPERFORGE_ERNIE55_FAST_ROUTE_SORT=0 to emit unused router raw_scores
// and select the stock double-argsort route table path.
inline bool ernie55_fast_route_sort_enabled() noexcept {
    const char* env = std::getenv("VESPERFORGE_ERNIE55_FAST_ROUTE_SORT");
    return !(env && env[0] == '0' && env[1] == '\0');
}

inline std::atomic<uint64_t> ernie55_moe_packed_gate_calls{0};
inline std::atomic<uint64_t> ernie55_moe_route_no_raw_scores_calls{0};
inline std::atomic<uint64_t> ernie55_fast_route_sort_calls{0};

inline auto make_ernie55_moe_route_kernel(bool emit_raw_scores) {
    const std::string write_raw = emit_raw_scores ? "            raw_scores[base + e] = sv;\n" : "";
    const std::string body =
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const int row = int(threadgroup_position_in_grid.y);
        const uint lane = thread_index_in_simdgroup;
        threadgroup float s_buf[E_MAX];
        threadgroup uint ord_buf[E_MAX];
        threadgroup uint sel_ids[TOP_K];
        threadgroup float sel_s[TOP_K];
        const size_t base = size_t(row) * E_MAX;

        for (uint e = lane; e < E_MAX; e += 32u) {
            const size_t logit_base = PACKED_LOGITS ? 2u * base : base;
            const float v0 = logits0[logit_base + e];
            const float v1 = PACKED_LOGITS ? logits0[logit_base + E_MAX + e]
                                           : logits1[base + e];
            const float sv = vf_bailing_sigmoid_f32(v0) + vf_bailing_sigmoid_f32(v1);
)metal" +
        write_raw +
        R"metal(            s_buf[e] = sv;
            const float bv = sv + float(bias[e]);
            uint desc_ord = 0xFFFFFFFFu;
            if (!metal::isnan(bv)) {
                const uint bits = as_type<uint>(bv);
                const uint asc_ord = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
                desc_ord = ~asc_ord;
            }
            ord_buf[e] = desc_ord;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint used = 0u;
        for (uint k = 0u; k < TOP_K; ++k) {
            uint best_id = E_MAX;
            uint best_ord = 0xFFFFFFFFu;
            for (uint e = lane; e < E_MAX; e += 32u) {
                if ((used & (1u << (e >> 5))) != 0u) continue;
                const uint ord = ord_buf[e];
                if (ord < best_ord || (ord == best_ord && e < best_id)) {
                    best_ord = ord;
                    best_id = e;
                }
            }
            const uint best = simd_min(best_ord);
            const uint winner = simd_min((best_ord == best && best_id < E_MAX) ? best_id : uint(E_MAX));
            if (best_id == winner && winner < E_MAX) {
                used |= 1u << (winner >> 5);
                sel_ids[k] = winner;
                sel_s[k] = s_buf[winner];
                ids[size_t(row) * TOP_K + k] = winner;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = lane; k < TOP_K; k += 32u) {
            float s_norm = sel_s[k];
            if constexpr (NORM_TOPK) {
                float sum = 0.0f;
                for (uint j = 0u; j < TOP_K; ++j) sum += sel_s[j];
                const float denom = (sum < 1e-20f) ? 1e-20f : sum;
                s_norm = s_norm / denom;
            }
            const float sc = LEARNABLE_SCALE ? float(scale_param[sel_ids[k]]) : fixed_scale;
            weights[size_t(row) * TOP_K + k] = s_norm * sc;
        }
        )metal";
    if (emit_raw_scores) {
        return vf::metal_kernel(
            "vf_ernie55_moe_route",
            {"logits0", "logits1", "bias", "scale_param", "fixed_scale"},
            {"ids", "weights", "raw_scores"},
            body, vf::bailing::bailing_sigmoid_source);
    }
    return vf::metal_kernel(
        "vf_ernie55_moe_route_2out",
        {"logits0", "logits1", "bias", "scale_param", "fixed_scale"},
        {"ids", "weights"},
        body, vf::bailing::bailing_sigmoid_source);
}

inline MoeRouteOutput ernie55_moe_route_from_logits(const Array& logits_0,
                                                    const Array& logits_1,
                                                    const LatentMoeWeights& w,
                                                    const Ernie55Config& cfg,
                                                    bool emit_raw_scores = true,
                                                    bool packed_logits = false) {
    const int m = logits_0.shape(0);
    const int num_experts = cfg.n_routed_experts;
    const int top_k = cfg.num_experts_per_tok;

    if (m == 0) {
        return {mx::zeros({0, top_k}, mx::uint32),
                mx::zeros({0, top_k}, mx::float32),
                emit_raw_scores ? mx::zeros({0, num_experts}, mx::float32) : Array(0.0f)};
    }

    if (mx::default_device() != mx::Device::gpu || m < 0 || num_experts <= 0 ||
        num_experts > 1024 || top_k <= 0 || top_k > num_experts) {
        MoeRouteOutput out = ernie55_moe_route_from_logits_stock(logits_0, logits_1, w, cfg);
        if (!emit_raw_scores) {
            out.raw_scores = Array(0.0f);
        }
        return out;
    }

    Array bias_f = mx::reshape(mx::astype(w.e_score_correction_bias, mx::float32), {num_experts});
    Array scale_p = cfg.routed_scaling_factor_learnable
        ? mx::reshape(mx::astype(w.routed_scaling_factor_param, mx::float32), {num_experts})
        : Array(&cfg.routed_scaling_factor, {1}, mx::float32);
    const std::vector<std::pair<std::string, mx::fast::TemplateArg>> tpl = {
        {"E_MAX", num_experts},
        {"PACKED_LOGITS", packed_logits},
        {"TOP_K", top_k},
        {"NORM_TOPK", cfg.norm_topk_prob ? 1 : 0},
        {"LEARNABLE_SCALE", cfg.routed_scaling_factor_learnable ? 1 : 0},
    };
    if (!emit_raw_scores) {
        static const auto kernel_2out = make_ernie55_moe_route_kernel(false);
        ernie55_moe_route_no_raw_scores_calls.fetch_add(1, std::memory_order_relaxed);
        auto out = kernel_2out(
            {logits_0, logits_1, bias_f, scale_p, Array(cfg.routed_scaling_factor, mx::float32)},
            {{m, top_k}, {m, top_k}},
            {mx::uint32, mx::float32},
            {32u, static_cast<uint32_t>(m), 1u},
            {32u, 1u, 1u},
            tpl,
            std::nullopt, false, {});
        return {out[0], out[1], Array(0.0f)};
    }
    static const auto kernel = make_ernie55_moe_route_kernel(true);
    auto out = kernel(
        {logits_0, logits_1, bias_f, scale_p, Array(cfg.routed_scaling_factor, mx::float32)},
        {{m, top_k}, {m, top_k}, {m, num_experts}},
        {mx::uint32, mx::float32, mx::float32},
        {32u, static_cast<uint32_t>(m), 1u},
        {32u, 1u, 1u},
        tpl,
        std::nullopt, false, {});
    return {out[0], out[1], out[2]};
}

inline MoeRouteOutput ernie55_moe_route(const Array& x,
                                        const LatentMoeWeights& w,
                                        const Ernie55Config& cfg,
                                        bool exact_lanes = true,
                                        bool emit_raw_scores = true) {
    // From 1024 rows, the NAX split-K decision uses the row count for both
    // [512, 4096] projections and the packed projection.
    if (!exact_lanes && x.shape(0) >= 1024 && w.packed_gate.out_dim != 0 &&
        mx::default_device() == mx::Device::gpu && mx::metal::is_nax_available() &&
        mx::config::get("MLX_ENABLE_TF32", 1) &&
        w.packed_gate.out_dim / 2 == cfg.n_routed_experts &&
        cfg.num_experts_per_tok > 0 && cfg.num_experts_per_tok <= cfg.n_routed_experts) {
        ernie55_moe_packed_gate_calls.fetch_add(1, std::memory_order_relaxed);
        Array logits = ernie55_linear(x, w.packed_gate, exact_lanes, mx::float32);
        return ernie55_moe_route_from_logits(logits, logits, w, cfg, emit_raw_scores, true);
    }
    Array logits_0 = ernie55_linear(x, w.gate, exact_lanes, mx::float32);
    Array logits_1 = ernie55_linear(x, w.gate_1, exact_lanes, mx::float32);
    return ernie55_moe_route_from_logits(logits_0, logits_1, w, cfg, emit_raw_scores);
}

struct Ernie55SortedRoutes {
    Array sorted_e;  // [n_routes] uint32
    Array tok_idx;   // [n_routes] uint32
    Array inverse;   // [n_routes] uint32
};

inline Ernie55SortedRoutes ernie55_sort_routes_stock(const Array& e_flat, int top_k) {
    const int n_routes = e_flat.shape(0);
    if (n_routes == 0) {
        Array empty = mx::zeros({0}, mx::uint32);
        return {empty, empty, empty};
    }
    Array order = mx::argsort(e_flat);
    Array sorted_e = mx::take(e_flat, order, 0);
    Array tok_idx = mx::floor_divide(
        mx::astype(order, mx::uint32), Array(static_cast<uint32_t>(top_k), mx::uint32));
    Array inverse = mx::astype(mx::argsort(order), mx::uint32);
    return {std::move(sorted_e), std::move(tok_idx), std::move(inverse)};
}

// Single-TG 256-thread deterministic stable counting sort for ERNIE 5.5 MoE route tables.
// Produces {sorted_e, tok_idx, inverse} bit-identical to stock double argsort + take + floor_divide
// for num_experts <= 512 and 0 < n_routes <= 65535 (TG SRAM = 8,228 B <= 10.0 KiB).
// Falls back to stock when disabled, on CPU, on oversized inputs, or when eid >= num_experts.
inline Ernie55SortedRoutes ernie55_sort_routes_metal(const Array& e_flat,
                                                     int num_experts,
                                                     int top_k,
                                                     bool trusted_bounds = false) {
    if (e_flat.ndim() != 1 || e_flat.dtype() != mx::uint32 || top_k <= 0) {
        return ernie55_sort_routes_stock(e_flat, std::max(top_k, 1));
    }
    const int n_routes = e_flat.shape(0);
    if (n_routes == 0) {
        Array empty = mx::zeros({0}, mx::uint32);
        return {empty, empty, empty};
    }
    if (!ernie55_fast_route_sort_enabled() || mx::default_device() != mx::Device::gpu ||
        num_experts <= 0 || num_experts > 512 || n_routes > 65535 ||
        (n_routes % top_k) != 0) {
        return ernie55_sort_routes_stock(e_flat, top_k);
    }

    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_moe_sort_routes", {"e_flat", "params"},
        {"sorted_e", "tok_idx", "inverse", "bad_flag"},
        R"metal(
        const uint n_routes = params[0];
        const uint num_experts = params[1];
        const uint top_k = params[2];

        const uint lid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;

        threadgroup atomic_uint counts[512];
        threadgroup uint offsets[512];
        threadgroup uchar sg_counts[8][512];
        threadgroup uint simd_totals[8];
        threadgroup atomic_uint bad_tg;

        if (lid == 0u) {
            atomic_store_explicit(&bad_tg, 0u, memory_order_relaxed);
        }
        for (uint ex = lid; ex < num_experts; ex += 256u) {
            atomic_store_explicit(&counts[ex], 0u, memory_order_relaxed);
            for (uint s = 0u; s < 8u; ++s) {
                sg_counts[s][ex] = 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = lid; i < n_routes; i += 256u) {
            const uint e = e_flat[i];
            if (e < num_experts) {
                atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
            } else {
                atomic_store_explicit(&bad_tg, 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint is_bad = atomic_load_explicit(&bad_tg, memory_order_relaxed);
        if (lid == 0u) {
            bad_flag[0] = is_bad;
        }
        if (is_bad != 0u) {
            return;
        }

        const uint e0 = lid * 2u;
        const uint e1 = e0 + 1u;
        const uint c0 = (e0 < num_experts) ? atomic_load_explicit(&counts[e0], memory_order_relaxed) : 0u;
        const uint c1 = (e1 < num_experts) ? atomic_load_explicit(&counts[e1], memory_order_relaxed) : 0u;
        const uint pair_sum = c0 + c1;
        uint prefix = simd_prefix_exclusive_sum(pair_sum);
        if (lane == 31u) {
            simd_totals[sg] = prefix + pair_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 0u; s < sg; ++s) {
            prefix += simd_totals[s];
        }
        if (e0 < num_experts) offsets[e0] = prefix;
        if (e1 < num_experts) offsets[e1] = prefix + c0;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint base = 0u; base < n_routes; base += 256u) {
            const uint i = base + lid;
            const bool valid = (i < n_routes);
            const uint e = valid ? e_flat[i] : 0xFFFFFFFFu;

            uint intra_rank = 0u;
            uint intra_total = 0u;
            for (uint l = 0u; l < 32u; ++l) {
                const uint other = simd_shuffle(e, ushort(l));
                const uint eq = uint(other == e);
                intra_total += eq;
                intra_rank += (l < lane) ? eq : 0u;
            }
            if (valid && intra_rank == 0u) {
                sg_counts[sg][e] = uchar(intra_total);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (valid) {
                uint prior_sgs = 0u;
                for (uint s = 0u; s < sg; ++s) {
                    prior_sgs += uint(sg_counts[s][e]);
                }
                const uint pos = offsets[e] + prior_sgs + intra_rank;
                sorted_e[pos] = e;
                tok_idx[pos] = (top_k == 10u) ? (i / 10u) : (i / top_k);
                inverse[i] = pos;
            }

            if (base + 256u < n_routes) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint ex = lid; ex < num_experts; ex += 256u) {
                    uint tile_sum = 0u;
                    for (uint s = 0u; s < 8u; ++s) {
                        tile_sum += uint(sg_counts[s][ex]);
                        sg_counts[s][ex] = 0u;
                    }
                    offsets[ex] += tile_sum;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        )metal",
        "", true);

    const uint32_t params_buf[] = {
        static_cast<uint32_t>(n_routes),
        static_cast<uint32_t>(num_experts),
        static_cast<uint32_t>(top_k),
    };
    Array params(params_buf, {3}, mx::uint32);
    auto outs = kernel(
        {e_flat, params},
        {{n_routes}, {n_routes}, {n_routes}, {1}},
        {mx::uint32, mx::uint32, mx::uint32, mx::uint32},
        {256, 1, 1}, {256, 1, 1},
        {}, std::nullopt, false, {});
    if (!trusted_bounds) {
        Array bad_out = outs[3];
        mx::eval(bad_out);
        if (bad_out.item<uint32_t>() != 0u) {
            return ernie55_sort_routes_stock(e_flat, top_k);
        }
    }
    ernie55_fast_route_sort_calls.fetch_add(1, std::memory_order_relaxed);
    return {std::move(outs[0]), std::move(outs[1]), std::move(outs[2])};
}

// Project x through a native 3D MXFP4 expert bank for selected expert_ids [M, top_k].
// Always pre-gathers x in sorted expert order and passes lhs_indices = std::nullopt
// with sorted_indices = true so MLX stays on the batched RHS gather_qmm kernel.
inline Array mxfp4_expert_bank_project(const Array& x,
                                       const Mxfp4ExpertBank3D& bank,
                                       const Array& expert_ids,
                                       std::optional<mx::Dtype> out_dtype = std::nullopt) {
    if (expert_ids.ndim() != 2) {
        throw std::invalid_argument("mxfp4_expert_bank_project: expert_ids must be 2D [M, top_k]");
    }
    const int m = expert_ids.shape(0);
    const int top_k = expert_ids.shape(1);
    const int n_routes = m * top_k;
    if (x.ndim() != 2 && x.ndim() != 3) {
        throw std::invalid_argument("mxfp4_expert_bank_project: x must be [M, D] or [M, top_k, D]");
    }
    if (x.shape(0) != m || x.shape(-1) != bank.in_dim) {
        throw std::invalid_argument("mxfp4_expert_bank_project: x shape does not match bank");
    }
    if (x.ndim() == 3 && x.shape(1) != top_k) {
        throw std::invalid_argument("mxfp4_expert_bank_project: x top_k mismatch");
    }

    if (m == 0 || top_k == 0) {
        return mx::zeros({m, top_k, bank.out_dim}, out_dtype.value_or(x.dtype()));
    }

    Array e_flat = mx::reshape(mx::astype(expert_ids, mx::uint32), {n_routes});
    Array sorted_e(0.0f);
    Array x_sorted(0.0f);
    Array inv_order(0.0f);
    if (x.ndim() == 2) {
        Ernie55SortedRoutes sr = ernie55_sort_routes_metal(
            e_flat, bank.num_experts, top_k, /*trusted_bounds=*/false);
        sorted_e = std::move(sr.sorted_e);
        x_sorted = mx::reshape(mx::take(x, sr.tok_idx, 0), {n_routes, 1, bank.in_dim});
        inv_order = std::move(sr.inverse);
    } else {
        Array order = mx::argsort(e_flat);
        sorted_e = mx::take(e_flat, order, 0);
        x_sorted = mx::reshape(
            mx::take(mx::reshape(x, {n_routes, bank.in_dim}), order, 0),
            {n_routes, 1, bank.in_dim});
        inv_order = mx::argsort(order);
    }

    Array y_sorted = mx::gather_qmm(
        x_sorted,
        bank.packed,
        bank.scales,
        std::nullopt,
        std::nullopt,
        sorted_e,
        true,
        bank.group_size,
        bank.bits,
        "mxfp4",
        std::nullopt,
        true);

    Array y_flat = mx::take(mx::squeeze(y_sorted, 1), inv_order, 0);
    Array y = mx::reshape(y_flat, {m, top_k, bank.out_dim});
    const mx::Dtype target = out_dtype.value_or(x.dtype());
    return y.dtype() == target ? y : mx::astype(y, target);
}

inline bool ernie55_sort_routes_enabled() {
    // VESPERFORGE_ERNIE55_SORT_ROUTES=0 disables sorting for exact decode batches.
    const char* value = std::getenv("VESPERFORGE_ERNIE55_SORT_ROUTES");
    return value == nullptr || std::string_view(value) != "0";
}

inline bool ernie55_latent_moe_fused_enabled() {
    // Set VESPERFORGE_ERNIE55_LATENT_MOE_FUSED=0 to select the stock FP32 weighted sum and rms_norm path.
    const char* value = std::getenv("VESPERFORGE_ERNIE55_LATENT_MOE_FUSED");
    return value == nullptr || std::string_view(value) != "0";
}

inline thread_local uint64_t latent_moe_weighted_sum_dispatches = 0;
inline thread_local uint64_t latent_moe_wsum_bf16_dispatches = 0;
inline thread_local uint64_t latent_moe_wsum_rms_norm_dispatches = 0;

// Apply the inverse route permutation while reading the sorted expert output.
// The MLX Metal column sum for K=10 reduces eight partials. Preserve that order
// so the cast, weight multiply and reduction match the FP32 reference bitwise.
inline Array latent_moe_weighted_sum(Array e_flat_out, const Array& weights,
                                     const mx::Shape& shape, const std::optional<Array>& order,
                                     const std::optional<Array>& precomputed_inverse = std::nullopt) {
    const int rows = shape[0], experts = shape[1], width = shape[2];
    const bool sorted = precomputed_inverse.has_value() || order.has_value();
    if (mx::default_device() == mx::Device::gpu &&
        rows > 0 && rows <= INT32_MAX / 10 && experts == 10 && width >= 2 &&
        e_flat_out.dtype() == mx::bfloat16 && e_flat_out.ndim() == 2 &&
        e_flat_out.shape(0) == rows * experts && e_flat_out.shape(1) == width &&
        weights.dtype() == mx::float32 && weights.ndim() == 2 &&
        weights.shape(0) == rows && weights.shape(1) == experts &&
        (!precomputed_inverse || (precomputed_inverse->ndim() == 1 &&
                                  precomputed_inverse->shape(0) == rows * experts &&
                                  precomputed_inverse->dtype() == mx::uint32)) &&
        (!order || (order->ndim() == 1 && order->shape(0) == rows * experts &&
                    order->dtype() == mx::uint32))) {
        static const auto kernel = vf::metal_kernel(
            "vf_ernie55_latent_moe_weighted_sum", {"expert_out", "weights", "inverse"}, {"out"},
            R"metal(
            #pragma clang fp reassociate(off) contract(off)
            const size_t width = size_t(expert_out_shape[1]);
            const size_t row = size_t(thread_position_in_grid.y);
            const size_t col = size_t(thread_position_in_grid.x) * 4;
            if (col >= width) return;

            const size_t first_route = row * 10;
            float4 acc = 0.0f;
            for (uint lane = 0; lane < 8; ++lane) {
                float4 part = 0.0f;
                for (uint k = lane; k < 10; k += 8) {
                    const size_t route = first_route + k;
                    const size_t slot = SORTED ? size_t(inverse[route]) : route;
                    const size_t start = slot * width + col;
                    float4 values = 0.0f;
                    if (FULL_QUADS || col + 3 < width) {
                        values = float4(float(expert_out[start]), float(expert_out[start + 1]),
                                        float(expert_out[start + 2]), float(expert_out[start + 3]));
                    } else {
                        for (uint j = 0; col + j < width; ++j) {
                            values[j] = float(expert_out[start + j]);
                        }
                    }
                    const float4 prod = values * weights[route];
                    part = prod + part;
                }
                acc = lane == 0 ? part : part + acc;
            }

            const size_t start = row * width + col;
            if (FULL_QUADS || col + 3 < width) {
                out[start] = acc.x;
                out[start + 1] = acc.y;
                out[start + 2] = acc.z;
                out[start + 3] = acc.w;
            } else {
                for (uint j = 0; col + j < width; ++j) out[start + j] = acc[j];
            }
            )metal", "", true);
        const int quads = (width - 1) / 4 + 1;
        // No inverse index is read in the unsorted instantiation.
        const Array inverse = precomputed_inverse
            ? *precomputed_inverse
            : (order ? mx::argsort(*order) : weights);
        auto output = kernel({e_flat_out, weights, inverse}, {{rows, width}}, {mx::float32},
                             {quads, rows, 1}, {std::min(128, quads), 1, 1},
                             {{"SORTED", sorted}, {"FULL_QUADS", width % 4 == 0}},
                             std::nullopt, false, {});
        ++latent_moe_weighted_sum_dispatches;
        return output[0];
    }

    if (precomputed_inverse) {
        e_flat_out = mx::take(e_flat_out, *precomputed_inverse, 0);
    } else if (order) {
        e_flat_out = mx::take(e_flat_out, mx::argsort(*order), 0);
    }
    Array e_out = mx::reshape(e_flat_out, shape);
    return mx::sum(mx::multiply(mx::astype(e_out, mx::float32), mx::expand_dims(weights, -1)), 1);
}

// Fuse expert route weighted reduction and BF16 cast into one pass at 0 ULP.
inline Array latent_moe_weighted_sum_bf16(Array e_flat_out, const Array& weights,
                                          const mx::Shape& shape, const std::optional<Array>& order,
                                          const std::optional<Array>& precomputed_inverse = std::nullopt) {
    const int rows = shape[0], experts = shape[1], width = shape[2];
    const bool sorted = precomputed_inverse.has_value() || order.has_value();
    if (ernie55_latent_moe_fused_enabled() &&
        mx::default_device() == mx::Device::gpu &&
        rows > 0 && rows <= INT32_MAX / 10 && experts == 10 && width >= 8 &&
        e_flat_out.dtype() == mx::bfloat16 && e_flat_out.ndim() == 2 &&
        e_flat_out.shape(0) == rows * experts && e_flat_out.shape(1) == width &&
        weights.dtype() == mx::float32 && weights.ndim() == 2 &&
        weights.shape(0) == rows && weights.shape(1) == experts &&
        (!precomputed_inverse || (precomputed_inverse->ndim() == 1 &&
                                  precomputed_inverse->shape(0) == rows * experts &&
                                  precomputed_inverse->dtype() == mx::uint32)) &&
        (!order || (order->ndim() == 1 && order->shape(0) == rows * experts &&
                    order->dtype() == mx::uint32))) {
        static const auto kernel = vf::metal_kernel(
            "vf_ernie55_latent_moe_wsum_bf16", {"expert_out", "weights", "inverse"}, {"out"},
            R"metal(
            #pragma clang fp reassociate(off) contract(off)
            const size_t width = size_t(expert_out_shape[1]);
            const size_t row = size_t(thread_position_in_grid.y);
            const size_t col = size_t(thread_position_in_grid.x) * 4u;
            if (col >= width) return;

            const size_t first_route = row * 10u;
            float4 acc = float4(0.0f);
            for (uint lane = 0u; lane < 8u; ++lane) {
                float4 part = float4(0.0f);
                for (uint k = lane; k < 10u; k += 8u) {
                    const size_t route = first_route + k;
                    const size_t slot = SORTED ? size_t(inverse[route]) : route;
                    const size_t start = slot * width + col;
                    float4 values = float4(0.0f);
                    if (FULL_QUADS || col + 3u < width) {
                        values = float4(*(const device packed_bfloat4*)(expert_out + start));
                    } else {
                        for (uint j = 0u; col + j < width; ++j) {
                            values[j] = float(expert_out[start + j]);
                        }
                    }
                    const float4 prod = values * weights[route];
                    part = prod + part;
                }
                acc = (lane == 0u) ? part : (part + acc);
            }

            const size_t start = row * width + col;
            if (FULL_QUADS || col + 3u < width) {
                *(device packed_bfloat4*)(out + start) = packed_bfloat4(
                    static_cast<bfloat16_t>(acc.x), static_cast<bfloat16_t>(acc.y),
                    static_cast<bfloat16_t>(acc.z), static_cast<bfloat16_t>(acc.w));
            } else {
                for (uint j = 0u; col + j < width; ++j) {
                    out[start + j] = static_cast<bfloat16_t>(acc[j]);
                }
            }
            )metal", "", true);
        const int quads = (width - 1) / 4 + 1;
        const Array inverse = precomputed_inverse
            ? *precomputed_inverse
            : (order ? mx::argsort(*order) : weights);
        auto output = kernel({e_flat_out, weights, inverse}, {{rows, width}}, {mx::bfloat16},
                             {quads, rows, 1}, {std::min(128, quads), 1, 1},
                             {{"SORTED", sorted}, {"FULL_QUADS", (width % 4) == 0}},
                             std::nullopt, false, {});
        ++latent_moe_weighted_sum_dispatches;
        ++latent_moe_wsum_bf16_dispatches;
        return output[0];
    }
    return mx::astype(latent_moe_weighted_sum(
        std::move(e_flat_out), weights, shape, order, precomputed_inverse),
                      mx::bfloat16);
}

inline Array latent_moe_weighted_sum_rms_norm_kernel(const Array& e_flat_out,
                                                     const Array& weights,
                                                     const Array& inverse,
                                                     const Array& norm_weight,
                                                     float eps,
                                                     int rows,
                                                     int width,
                                                     bool sorted) {
    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_latent_moe_wsum_rms_norm",
        {"expert_out", "weights", "inverse", "nw", "eps_arr"},
        {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const size_t width = size_t(expert_out_shape[1]);
        const size_t row = size_t(threadgroup_position_in_grid.x);
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane_id = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint n_sgs = (threads_per_threadgroup.x + 31u) / 32u;
        const size_t col = size_t(tid) * 4u;

        float4 u_f = float4(0.0f);
        float sum_sq = 0.0f;
        if (col < width) {
            const size_t first_route = row * 10u;
            float4 acc = float4(0.0f);
            for (uint lane = 0u; lane < 8u; ++lane) {
                float4 part = float4(0.0f);
                for (uint k = lane; k < 10u; k += 8u) {
                    const size_t route = first_route + k;
                    const size_t slot = SORTED ? size_t(inverse[route]) : route;
                    const float4 values = float4(
                        *(const device packed_bfloat4*)(expert_out + slot * width + col));
                    part = (values * weights[route]) + part;
                }
                acc = (lane == 0u) ? part : (part + acc);
            }
            u_f = float4(float(static_cast<bfloat16_t>(acc.x)),
                         float(static_cast<bfloat16_t>(acc.y)),
                         float(static_cast<bfloat16_t>(acc.z)),
                         float(static_cast<bfloat16_t>(acc.w)));
            sum_sq = metal::fma(u_f.x, u_f.x, sum_sq);
            sum_sq = metal::fma(u_f.y, u_f.y, sum_sq);
            sum_sq = metal::fma(u_f.z, u_f.z, sum_sq);
            sum_sq = metal::fma(u_f.w, u_f.w, sum_sq);
        }
        sum_sq = simd_sum(sum_sq);
        threadgroup float sg_sums[32];
        if (lane_id == 0u) sg_sums[sg] = sum_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float total = simd_sum((lane_id < n_sgs) ? sg_sums[lane_id] : 0.0f);
            if (lane_id == 0u) {
                sg_sums[0] = metal::precise::rsqrt(total / float(width) + eps_arr[0]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = sg_sums[0];

        if (col < width) {
            const packed_bfloat4 wv = *(const device packed_bfloat4*)(nw + col);
            *(device packed_bfloat4*)(out + row * width + col) = packed_bfloat4(
                wv[0] * static_cast<bfloat16_t>(u_f.x * inv),
                wv[1] * static_cast<bfloat16_t>(u_f.y * inv),
                wv[2] * static_cast<bfloat16_t>(u_f.z * inv),
                wv[3] * static_cast<bfloat16_t>(u_f.w * inv));
        }
        )metal", "", true);
    const uint32_t needed = static_cast<uint32_t>(width / 4);
    const uint32_t tg = std::min(1024u, ((needed + 31u) / 32u) * 32u);
    return kernel({e_flat_out, weights, inverse, norm_weight,
                   mx::reshape(Array(eps, mx::float32), {1})},
                  {{rows, width}}, {mx::bfloat16},
                  {static_cast<uint32_t>(rows) * tg, 1u, 1u}, {tg, 1u, 1u},
                  {{"SORTED", sorted}}, std::nullopt, false, {})[0];
}

template <bool Sorted>
inline bool latent_moe_wsum_rms_norm_1024_launches() {
    static const bool launched = vf::launches(
        Sorted ? "ERNIE 5.5 latent MoE weighted sum RMSNorm 1024 sorted"
               : "ERNIE 5.5 latent MoE weighted sum RMSNorm 1024",
        [] {
            auto eo = mx::zeros({10, 4096}, mx::bfloat16);
            auto w = mx::zeros({1, 10}, mx::float32);
            auto inv = Sorted ? mx::arange(0, 10, mx::uint32) : w;
            auto nw = mx::ones({4096}, mx::bfloat16);
            auto probe = latent_moe_weighted_sum_rms_norm_kernel(
                eo, w, inv, nw, 1e-6f, 1, 4096, Sorted);
            mx::eval(probe);
        });
    return launched;
}

// Fuse expert route weighted reduction, BF16 cast, and latent RMSNorm into one pass at 0 ULP.
inline Array latent_moe_weighted_sum_rms_norm(Array e_flat_out, const Array& weights,
                                              const mx::Shape& shape,
                                              const std::optional<Array>& order,
                                              const Array& norm_weight, float eps,
                                              const std::optional<Array>& precomputed_inverse = std::nullopt) {
    const int rows = shape[0], experts = shape[1], width = shape[2];
    const bool sorted = precomputed_inverse.has_value() || order.has_value();
    const uint32_t needed = width > 0 ? static_cast<uint32_t>(width / 4) : 0u;
    const uint32_t tg = std::min(1024u, ((needed + 31u) / 32u) * 32u);
    if (ernie55_latent_moe_fused_enabled() &&
        mx::default_device() == mx::Device::gpu &&
        rows > 0 && rows <= INT32_MAX / 1024 && experts == 10 &&
        width >= 8 && width <= 4096 && (width % 4) == 0 &&
        e_flat_out.dtype() == mx::bfloat16 && e_flat_out.ndim() == 2 &&
        e_flat_out.shape(0) == rows * experts && e_flat_out.shape(1) == width &&
        weights.dtype() == mx::float32 && weights.ndim() == 2 &&
        weights.shape(0) == rows && weights.shape(1) == experts &&
        norm_weight.dtype() == mx::bfloat16 && norm_weight.ndim() == 1 &&
        norm_weight.shape(0) == width &&
        (!precomputed_inverse || (precomputed_inverse->ndim() == 1 &&
                                  precomputed_inverse->shape(0) == rows * experts &&
                                  precomputed_inverse->dtype() == mx::uint32)) &&
        (!order || (order->ndim() == 1 && order->shape(0) == rows * experts &&
                    order->dtype() == mx::uint32)) &&
        (tg <= 512u || (sorted ? latent_moe_wsum_rms_norm_1024_launches<true>()
                               : latent_moe_wsum_rms_norm_1024_launches<false>()))) {
        const Array inverse = precomputed_inverse
            ? *precomputed_inverse
            : (order ? mx::argsort(*order) : weights);
        const Array nw_c = mx::contiguous(norm_weight);
        Array out = latent_moe_weighted_sum_rms_norm_kernel(
            e_flat_out, weights, inverse, nw_c, eps, rows, width, sorted);
        ++latent_moe_weighted_sum_dispatches;
        ++latent_moe_wsum_rms_norm_dispatches;
        return out;
    }
    Array routed = latent_moe_weighted_sum_bf16(
        std::move(e_flat_out), weights, shape, order, precomputed_inverse);
    return mx::fast::rms_norm(routed, norm_weight, eps);
}

namespace moe_fused = vf::dsv41::moe_fused;

inline constexpr char kSituMxfp4Header[] = R"metal(
inline bfloat ernie55_situ_mxfp4(float gate, float up, const device float* params) {
    #pragma clang fp reassociate(off) contract(off)
    const float gf = float(bfloat(gate));
    const float uf = float(bfloat(up));
    const float gate_act = (params[0] * metal::precise::tanh(gf * params[1])) * vf_bailing_sigmoid_f32(gf);
    return bfloat(gate_act * (params[2] * metal::precise::tanh(uf * params[3])));
}
)metal";

inline thread_local uint64_t latent_moe_mxfp4_single_dispatches = 0;

inline Array project_w13_situ_mxfp4_single(const Array& x,
                                             const Array& w1_w,
                                             const Array& w1_s,
                                             const Array& w3_w,
                                             const Array& w3_s,
                                             const Array& sorted_idx,
                                             const Array& params) {
    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_moe_w13_situ_mxfp4_single",
        {"x", "w1_w", "w1_s", "w3_w", "w3_s", "sidx", "params"},
        {"out"},
        R"metal(
const int route = int(threadgroup_position_in_grid.z);
const int lane = route / TOPK;
const int sg = int(simdgroup_index_in_threadgroup);
const int lid = int(thread_index_in_simdgroup);
const int out_row = int(threadgroup_position_in_grid.x) * (SG * RPS) + sg * RPS;
if (out_row >= N_OUT) return;

const uint exp_id = sidx[route];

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
                ernie55_situ_mxfp4(g_sum, u_sum, params);
        }
    }
}
)metal",
        std::string(moe_fused::kMoeQuantHeader) + vf::bailing::bailing_sigmoid_source + kSituMxfp4Header,
        true);
    const int w = x.shape(0);
    const int k = x.shape(1);
    const int topk = sorted_idx.shape(1);
    const int n = w1_w.shape(1);
    constexpr int sg = 4;
    constexpr int rps = 2;
    const int tg_x = (n + sg * rps - 1) / (sg * rps);
    const Array x_c = x.flags().row_contiguous ? x : mx::contiguous(x);
    auto output = kernel(
        {x_c, w1_w, w1_s, w3_w, w3_s,
         sorted_idx, params},
        {{w, topk, 1, n}},
        {mx::bfloat16},
        {static_cast<uint32_t>(tg_x * 32 * sg), 1u, static_cast<uint32_t>(w * topk)},
        {static_cast<uint32_t>(32 * sg), 1u, 1u},
        {{"SG", sg}, {"RPS", rps}, {"TOPK", topk}, {"K_IN", k}, {"N_OUT", n}},
        std::nullopt,
        false,
        {});
    ++latent_moe_mxfp4_single_dispatches;
    return output[0];
}

inline constexpr const char* kW13SituMxfp4UnionHeader = R"metal(
template <int K, int N, int TOPK, int RPS, int H>
inline void ernie55_w13_mxfp4_tile(const device bfloat* x,
                                 const device uint32_t* w1, const device uint8_t* s1,
                                 const device uint32_t* w3, const device uint8_t* s3,
                                 const device uint* hits,
                                 uint expert, uint col, uint lane, const device float* params,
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
                ernie55_situ_mxfp4(g, u, params);
        }
    }
}
)metal";

inline Array project_w13_situ_mxfp4_union(const Array& x,
                                            const Array& w1, const Array& s1,
                                            const Array& w3, const Array& s3,
                                            const Array& ids, const Array& table,
                                            const Array& params) {
    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_moe_w13_mxfp4_union",
        {"x", "w1", "s1", "w3", "s3", "table", "params"},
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
    ernie55_w13_mxfp4_tile<K_IN, N_OUT, TOPK, RPS, 4>(
        x, w1, s1, w3, s3, hits + h, expert, col, lane, params, out);
}
for (; h + 1 < count; h += 2) {
    ernie55_w13_mxfp4_tile<K_IN, N_OUT, TOPK, RPS, 2>(
        x, w1, s1, w3, s3, hits + h, expert, col, lane, params, out);
}
if (h < count) {
    ernie55_w13_mxfp4_tile<K_IN, N_OUT, TOPK, RPS, 1>(
        x, w1, s1, w3, s3, hits + h, expert, col, lane, params, out);
}
)metal", std::string(moe_fused::kMoeQuantHeader) + vf::bailing::bailing_sigmoid_source + kSituMxfp4Header + kW13SituMxfp4UnionHeader);
    const int rows = ids.shape(0);
    const int topk = ids.shape(1);
    const int k = x.shape(1);
    const int n = w1.shape(1);
    constexpr int sg = 4;
    constexpr int rps = 2;
    return kernel({x, w1, s1, w3, s3, table, params},
                  {{rows, topk, 1, n}}, {mx::bfloat16},
                  {n / (sg * rps) * sg * 32, 1, std::min(rows * topk, w1.shape(0))},
                  {sg * 32, 1, 1},
                  {{"K_IN", k}, {"N_OUT", n}, {"TOPK", topk}, {"TABLE_STRIDE", moe_fused::kMaxTableStride},
                   {"SG", sg}, {"RPS", rps}},
                  std::nullopt, false, {})[0];
}

inline Array project_w13_situ_mxfp4_union_compact(const Array& x,
                                                    const Array& w1, const Array& s1,
                                                    const Array& w3, const Array& s3,
                                                    const Array& ids, const moe_fused::CompactRouteTable& table,
                                                    const Array& params) {
    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_moe_w13_mxfp4_union_compact",
        {"x", "w1", "s1", "w3", "s3", "meta", "route_hits", "params"},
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
    ernie55_w13_mxfp4_tile<K_IN, N_OUT, TOPK, RPS, 4>(
        x, w1, s1, w3, s3, hits + h, expert, col, lane, params, out);
}
for (; h + 1 < count; h += 2) {
    ernie55_w13_mxfp4_tile<K_IN, N_OUT, TOPK, RPS, 2>(
        x, w1, s1, w3, s3, hits + h, expert, col, lane, params, out);
}
if (h < count) {
    ernie55_w13_mxfp4_tile<K_IN, N_OUT, TOPK, RPS, 1>(
        x, w1, s1, w3, s3, hits + h, expert, col, lane, params, out);
}
)metal", std::string(moe_fused::kMoeQuantHeader) + vf::bailing::bailing_sigmoid_source + kSituMxfp4Header + kW13SituMxfp4UnionHeader);
    const int rows = ids.shape(0);
    const int topk = ids.shape(1);
    const int k = x.shape(1);
    const int n = w1.shape(1);
    constexpr int sg = 4;
    constexpr int rps = 2;
    return kernel({x, w1, s1, w3, s3, table.meta, table.hits, params},
                  {{rows, topk, 1, n}}, {mx::bfloat16},
                  {n / (sg * rps) * sg * 32, 1, table.meta.shape(0)},
                  {sg * 32, 1, 1},
                  {{"K_IN", k}, {"N_OUT", n}, {"TOPK", topk}, {"SG", sg}, {"RPS", rps}},
                  std::nullopt, false, {})[0];
}


inline Array latent_moe_situ_params(const Ernie55Config& cfg) {
    const float beta = cfg.activation_situ_beta;
    const float linear_beta = cfg.activation_situ_linear_beta;
    // MLX binds a 1D input with fewer than eight elements in constant address space.
    const float params[8] = {beta, 1.0f / beta, linear_beta, 1.0f / linear_beta};
    return Array(params, {8}, mx::float32);
}

inline Array project_latent_moe_mxfp4(const Array& z, const Array& ids,
                                      const LatentMoeWeights& w, const Ernie55Config& cfg) {
    const auto params = latent_moe_situ_params(cfg);
    const Array input = mx::contiguous(z);
    const Array experts = mx::contiguous(ids);
    const auto& g = w.w1_bank;
    const auto& u = w.w3_bank;
    const auto& d = w.w2_bank;
    const int rows = experts.shape(0);
    const int top_k = experts.shape(1);
    if (rows == 1) {
        auto act = project_w13_situ_mxfp4_single(input, g.packed, g.scales, u.packed, u.scales, experts, params);
        return mx::squeeze(mx::gather_qmm(mx::reshape(act, {top_k, 1, g.out_dim}),
            d.packed, d.scales, std::nullopt, std::nullopt, mx::reshape(experts, {top_k}),
            true, d.group_size, d.bits, "mxfp4"), 1);
    }
    auto out = [&] {
        if (rows <= moe_fused::kSmallMaxRows) {
            auto table = moe_fused::expert_union(experts);
            auto act = project_w13_situ_mxfp4_union(input, g.packed, g.scales, u.packed, u.scales, experts, table, params);
            return moe_fused::project_w2_mxfp4_union(act, d.packed, d.scales, table);
        }
        auto table = moe_fused::expert_union_compact(experts, g.num_experts);
        auto act = project_w13_situ_mxfp4_union_compact(input, g.packed, g.scales, u.packed, u.scales, experts, table, params);
        return moe_fused::project_w2_mxfp4_union_compact(act, d.packed, d.scales, table);
    }();
    return mx::reshape(out, {rows * top_k, d.out_dim});
}

inline Array project_latent_moe_stock(const Array& z, const Array& expert_ids,
                                      const LatentMoeWeights& w, const Ernie55Config& cfg,
                                      bool exact_lanes, std::optional<Array>& inverse_order) {
    const int m = z.shape(0);
    const int top_k = cfg.num_experts_per_tok;
    const int n_routes = m * top_k;
    // Keep the row-vector reduction in exact mode. The sorted matrix route may
    // select a different reduction order when an expert receives more rows.
    const bool sorted_matrix = !exact_lanes;
    // Skip route sorting for small exact-row batches where argsort overhead exceeds cache reuse.
    const bool sort_routes = m > 1 && (sorted_matrix || (m >= 4 && ernie55_sort_routes_enabled()));

    Array e_flat = mx::reshape(expert_ids, {n_routes});
    Array route_e = e_flat;
    Array z_routes(0.0f);
    if (sort_routes) {
        Ernie55SortedRoutes sr = ernie55_sort_routes_metal(
            e_flat, cfg.n_routed_experts, top_k, /*trusted_bounds=*/true);
        route_e = std::move(sr.sorted_e);
        inverse_order = std::move(sr.inverse);
        z_routes = mx::reshape(mx::take(z, sr.tok_idx, 0), {n_routes, 1, cfg.moe_latent_size});
    } else {
        z_routes = mx::reshape(
            mx::broadcast_to(mx::expand_dims(z, 1), {m, top_k, cfg.moe_latent_size}),
            {n_routes, 1, cfg.moe_latent_size});
    }

    Array g_routes = mx::gather_qmm(
        z_routes, w.w1_bank.packed, w.w1_bank.scales, std::nullopt, std::nullopt,
        route_e, true, w.w1_bank.group_size, w.w1_bank.bits, "mxfp4",
        std::nullopt, sorted_matrix && sort_routes);
    Array u_routes = mx::gather_qmm(
        z_routes, w.w3_bank.packed, w.w3_bank.scales, std::nullopt, std::nullopt,
        route_e, true, w.w3_bank.group_size, w.w3_bank.bits, "mxfp4",
        std::nullopt, sorted_matrix && sort_routes);
    Array act_routes = situ_glu(
        g_routes, u_routes, cfg.activation_situ_beta, cfg.activation_situ_linear_beta, z.dtype());
    return mx::squeeze( mx::gather_qmm(
        act_routes, w.w2_bank.packed, w.w2_bank.scales, std::nullopt, std::nullopt,
        route_e, true, w.w2_bank.group_size, w.w2_bank.bits, "mxfp4",
        std::nullopt, sorted_matrix && sort_routes), 1);
}

inline bool latent_moe_mxfp4_banks_supported(const LatentMoeWeights& w) {
    const auto supported = [](const Mxfp4ExpertBank3D& bank) {
        return bank.num_experts == 512 && bank.in_dim == 2048 && bank.out_dim == 2048 &&
               bank.group_size == 32 && bank.bits == 4 &&
               bank.packed.flags().row_contiguous && bank.scales.flags().row_contiguous;
    };
    return supported(w.w1_bank) && supported(w.w2_bank) && supported(w.w3_bank);
}

inline bool latent_moe_mxfp4_decode_supported(const Array& z, const Array& ids,
                                               const LatentMoeWeights& w, bool exact_lanes) {
    // VESPERFORGE_ERNIE55_MXFP4_DECODE=0 selects the stock projection.
    const auto* env = std::getenv("VESPERFORGE_ERNIE55_MXFP4_DECODE");
    if ((env && std::string_view(env) == "0") || mx::default_device() != mx::Device::gpu ||
        z.ndim() != 2 || z.shape(1) != 2048 || z.dtype() != mx::bfloat16 ||
        ids.dtype() != mx::uint32 || ids.ndim() != 2 || ids.shape(1) != 10 ||
        ids.shape(0) != z.shape(0)) {
        return false;
    }

    // At 205 rows the non-exact stock path can use sorted matrix NAX.
    // Below that boundary, keep the measured row-vector wins.
    const int rows = z.shape(0);
    // The fused single-row gate and up projections match the stock row-vector path.
    if (rows < 1 || (!exact_lanes && rows == 8)) {
        return false;
    }
    // Wide exact lanes keep the row-vector reduction. The 224-row union
    // exceeded the stock peak memory.
    if (rows > 204 && (!exact_lanes || rows == 224 || rows > 512)) {
        return false;
    }
    return latent_moe_mxfp4_banks_supported(w);
}

inline Array project_latent_moe_routes(const Array& z, const Array& ids, const LatentMoeWeights& w,
                                       const Ernie55Config& cfg, bool exact_lanes,
                                       std::optional<Array>& inverse_order) {
    return latent_moe_mxfp4_decode_supported(z, ids, w, exact_lanes)
        ? project_latent_moe_mxfp4(z, ids, w, cfg)
        : project_latent_moe_stock(z, ids, w, cfg, exact_lanes, inverse_order);
}

inline Array latent_moe_reduce_bf16(Array routes, const Array& weights,
                                    const LatentMoeWeights& w, const Ernie55Config& cfg,
                                    const std::optional<Array>& inverse_order = std::nullopt) {
    const mx::Shape shape{weights.shape(0), cfg.num_experts_per_tok, cfg.moe_latent_size};
    return cfg.latent_moe_use_norm
        ? latent_moe_weighted_sum_rms_norm(std::move(routes), weights, shape,
              std::nullopt, w.latent_norm, cfg.rms_norm_eps, inverse_order)
        : latent_moe_weighted_sum_bf16(std::move(routes), weights, shape,
              std::nullopt, inverse_order);
}

// All qualified banks share one geometry. Warm the single-row path, each
// small table specialization and one representative of the compact table.
inline bool prewarm_latent_moe_mxfp4(const LatentMoeWeights& w, const Ernie55Config& cfg) {
    if (mx::default_device() != mx::Device::gpu || !latent_moe_mxfp4_banks_supported(w)) {
        return false;
    }
    const auto z = mx::zeros({1, cfg.moe_latent_size}, mx::bfloat16);
    const auto ids = mx::zeros({1, cfg.num_experts_per_tok}, mx::uint32);
    if (!latent_moe_mxfp4_decode_supported(z, ids, w, false)) {
        return false;
    }

    struct RestoreCounters {
        const uint64_t weighted_sum = latent_moe_weighted_sum_dispatches;
        const uint64_t bf16 = latent_moe_wsum_bf16_dispatches;
        const uint64_t rms_norm = latent_moe_wsum_rms_norm_dispatches;
        const uint64_t single = latent_moe_mxfp4_single_dispatches;
        ~RestoreCounters() {
            latent_moe_mxfp4_single_dispatches = single;
            latent_moe_weighted_sum_dispatches = weighted_sum;
            latent_moe_wsum_bf16_dispatches = bf16;
            latent_moe_wsum_rms_norm_dispatches = rms_norm;
        }
    } restore;

    for (int rows = 1; rows <= moe_fused::kSmallMaxRows + 1; ++rows) {
        const auto input = mx::zeros({rows, cfg.moe_latent_size}, mx::bfloat16);
        const auto experts = mx::zeros({rows, cfg.num_experts_per_tok}, mx::uint32);
        const auto weights = mx::ones({rows, cfg.num_experts_per_tok}, mx::float32);
        auto routes = project_latent_moe_mxfp4(input, experts, w, cfg);
        mx::eval(latent_moe_reduce_bf16(std::move(routes), weights, w, cfg));
    }
    mx::synchronize();
    return true;
}

// Full ERNIE 5.5 Latent MoE forward pass returning routed and shared outputs separately
// so callers can fuse the sum into mhc_post_combine_add2.
inline std::pair<Array, Array> latent_moe_forward_split(const Array& x,
                                                        const LatentMoeWeights& w,
                                                        const Ernie55Config& cfg,
                                                        bool exact_lanes = true) {
    const int m = x.shape(0);
    const int top_k = cfg.num_experts_per_tok;
    if (m == 0) {
        Array empty = mx::zeros({0, cfg.hidden_size}, x.dtype());
        return {empty, empty};
    }

    const bool fast_route = ernie55_fast_route_sort_enabled();
    MoeRouteOutput route = ernie55_moe_route(x, w, cfg, exact_lanes, /*emit_raw_scores=*/!fast_route);
    auto [z, sg, su] = w.packed_latent_shared.out_dim != 0
        ? vf::bailing::project_fp8_parts(x, w.packed_latent_shared,
              std::array{&w.fc1_latent_proj, &w.shared_w1, &w.shared_w3}, exact_lanes, x.dtype())
        : std::array{ernie55_linear(x, w.fc1_latent_proj, exact_lanes, x.dtype()),
                     ernie55_linear(x, w.shared_w1, exact_lanes, x.dtype()),
                     ernie55_linear(x, w.shared_w3, exact_lanes, x.dtype())};

    std::optional<Array> inverse_order;
    Array e_routes = project_latent_moe_routes(z, route.expert_ids, w, cfg, exact_lanes, inverse_order);

    Array routed_latent_t(0.0f);
    if (x.dtype() == mx::bfloat16) {
        routed_latent_t = latent_moe_reduce_bf16(e_routes, route.weights, w, cfg, inverse_order);
    } else {
        Array routed_latent = latent_moe_weighted_sum(
            e_routes, route.weights, {m, top_k, cfg.moe_latent_size},
            std::nullopt, inverse_order);
        routed_latent_t = mx::astype(routed_latent, x.dtype());
        if (cfg.latent_moe_use_norm) {
            routed_latent_t = mx::fast::rms_norm(routed_latent_t, w.latent_norm, cfg.rms_norm_eps);
        }
    }
    Array routed_y = ernie55_linear(
        routed_latent_t, w.fc2_latent_proj, exact_lanes, x.dtype());

    // Shared expert runs on original 4096-d hidden input without latent norm.
    Array sh = situ_glu(sg, su, cfg.activation_situ_beta, cfg.activation_situ_linear_beta, x.dtype());
    Array shared_y = ernie55_linear(sh, w.shared_w2, exact_lanes, x.dtype());
    return {routed_y, shared_y};
}

// Full ERNIE 5.5 Latent MoE forward pass:
//   z = W_fc1 x
//   E_i(z) = w2_i(SiTU_GLU(w1_i(z), w3_i(z)))
//   y = W_fc2(RMSNorm(sum_i a_i E_i(z))) + E_shared(x)
inline Array latent_moe_forward(const Array& x,
                                const LatentMoeWeights& w,
                                const Ernie55Config& cfg,
                                bool exact_lanes = true) {
    auto [routed_y, shared_y] = latent_moe_forward_split(x, w, cfg, exact_lanes);
    Array total = mx::add(mx::astype(routed_y, mx::float32), mx::astype(shared_y, mx::float32));
    return total.dtype() == x.dtype() ? total : mx::astype(total, x.dtype());
}

// Control for A/B stock per-group FP8 dequantization + mx::stack in HCA grouped_o_proj_3d.
// Default enabled; set VESPERFORGE_ERNIE55_STACKED_O_DEQUANT=0 to restore stock path.
inline bool ernie55_stacked_o_dequant_enabled() noexcept {
    const char* env = std::getenv("VESPERFORGE_ERNIE55_STACKED_O_DEQUANT");
    return !env || std::string_view(env) != "0";
}

// Control for A/B readout pruning in ERNIE 5.5 prefill run_chunk.
// Default enabled; set VESPERFORGE_ERNIE55_PRUNE_PREFILL_READOUT=0 to restore stock path.
inline bool ernie55_prune_prefill_readout_enabled() noexcept {
    const char* env = std::getenv("VESPERFORGE_ERNIE55_PRUNE_PREFILL_READOUT");
    return !env || std::string_view(env) != "0";
}

namespace detail {

inline std::atomic<uint64_t> stacked_o_dequant_dispatches{0};
inline std::atomic<int> stacked_o_dequant_counter_paused{0};
inline std::atomic<uint64_t> prefill_readout_pruned_rows{0};
inline std::atomic<uint64_t> prefill_lm_head_dispatches{0};

}  // namespace detail

struct PauseStackedODequantDispatchCounter {
    PauseStackedODequantDispatchCounter() noexcept {
        detail::stacked_o_dequant_counter_paused.fetch_add(1, std::memory_order_relaxed);
    }
    ~PauseStackedODequantDispatchCounter() noexcept {
        detail::stacked_o_dequant_counter_paused.fetch_sub(1, std::memory_order_relaxed);
    }
    PauseStackedODequantDispatchCounter(const PauseStackedODequantDispatchCounter&) = delete;
    PauseStackedODequantDispatchCounter& operator=(const PauseStackedODequantDispatchCounter&) = delete;
};

inline uint64_t ernie55_stacked_o_dequant_dispatches() noexcept {
    return detail::stacked_o_dequant_dispatches.load(std::memory_order_relaxed);
}

inline uint64_t ernie55_prefill_readout_pruned_rows() noexcept {
    return detail::prefill_readout_pruned_rows.load(std::memory_order_relaxed);
}

inline uint64_t ernie55_prefill_lm_head_dispatches() noexcept {
    return detail::prefill_lm_head_dispatches.load(std::memory_order_relaxed);
}

namespace detail {

// Single-launch grid.z=o_groups FP8 projection from contiguous checkpoint buffers.
inline Array grouped_o_proj_3d(const Array& o_mixed,
                               const LinearWeight& stacked,
                               const std::vector<LinearWeight>& groups,
                               int o_groups,
                               int g_out,
                               int g_in,
                               bool exact_lanes) {
    const int seq = o_mixed.shape(0);
    const int64_t total_out_64 = static_cast<int64_t>(o_groups) * static_cast<int64_t>(g_out);
    if (seq == 0 || o_groups <= 0 || g_out <= 0 || g_in <= 0 || total_out_64 > INT32_MAX ||
        static_cast<int>(groups.size()) != o_groups ||
        stacked.format != WeightFormat::fp8_block_128 ||
        stacked.out_dim != total_out_64 || stacked.in_dim != g_in ||
        mx::default_device() != mx::Device::gpu || g_out % kFp8BlockSize != 0) {
        return Array(0.0f);
    }
    const int total_out = static_cast<int>(total_out_64);
    Array xc = mx::contiguous(o_mixed);
    if (!exact_lanes && seq >= 16 &&
        size_t(o_groups) * size_t(g_out) * size_t(g_in) * sizeof(uint16_t) <= vf::bailing::fp8_prefill_budget) {
        Array w3(0.0f);
        const int expected_kb = (g_in + kFp8BlockSize - 1) / kFp8BlockSize;
        if (ernie55_stacked_o_dequant_enabled() &&
            stacked.weight.ndim() == 2 && stacked.weight.shape(0) == total_out &&
            stacked.weight.shape(1) == g_in && stacked.scales.ndim() == 2 &&
            stacked.scales.shape(0) == total_out / kFp8BlockSize &&
            stacked.scales.shape(1) == expected_kb) {
            if (stacked_o_dequant_counter_paused.load(std::memory_order_relaxed) == 0) {
                stacked_o_dequant_dispatches.fetch_add(1, std::memory_order_relaxed);
            }
            Array w_flat = vf::bailing::dequantize_fp8_block_128_bf16_metal(
                stacked.weight, stacked.scales);
            w3 = mx::transpose(mx::reshape(w_flat, {o_groups, g_out, g_in}), {0, 2, 1});
        } else {
            std::vector<Array> w_deq;
            w_deq.reserve(static_cast<size_t>(o_groups));
            for (int g = 0; g < o_groups; ++g) {
                w_deq.push_back(vf::bailing::dequantize_fp8_block_128_bf16_metal(
                    groups[static_cast<size_t>(g)].weight, groups[static_cast<size_t>(g)].scales));
            }
            w3 = mx::transpose(mx::stack(w_deq, 0), {0, 2, 1});
        }
        Array x3 = mx::transpose(mx::reshape(mx::astype(xc, mx::bfloat16), {seq, o_groups, g_in}), {1, 0, 2});
        return mx::reshape(mx::transpose(mx::matmul(x3, w3), {1, 0, 2}), {seq, total_out});
    }

    static const auto fp8_3d = vf::metal_kernel(
        "vf_ernie55_ogroup_fp8_3d",
        {"x", "w", "scales", "dims"},
        {"y"},
        R"metal(
        const int m_rows = dims[0], g_out = dims[1], g_in = dims[2], kb = dims[3], o_groups = dims[4];
        const int lid = int(thread_index_in_simdgroup);
        const int first = int(threadgroup_position_in_grid.x) * W_LANES;
        const int row = int(threadgroup_position_in_grid.y) * SG + int(simdgroup_index_in_threadgroup);
        const int grp = int(threadgroup_position_in_grid.z);
        const bool valid_row = row < g_out && grp < o_groups;
        constexpr bool staged = W_LANES >= 4 && metal::is_same_v<T, bfloat16_t>;
        if (!staged && !valid_row) return;
        const int count = FULL_ROWS ? W_LANES : min(W_LANES, m_rows - first);
        const int safe_row = min(row, g_out - 1);
        const size_t weight_row = size_t(grp) * size_t(g_out) + size_t(safe_row);
        device const uint8_t* w_row = w + weight_row * size_t(g_in);
        const size_t s_base = (weight_row / 128) * size_t(kb);
        threadgroup ushort4 tile[staged ? 2 * W_LANES * 32 : 1];

        float acc[W_LANES] = {};
        const size_t g_in_sz = size_t(g_in);
        for (size_t b = 0; b < size_t(kb); ++b) {
            const size_t block = b * size_t(128);
            const size_t end = min(block + size_t(128), g_in_sz);
            const float s256 = scales[s_base + b] * 256.0f;
            const size_t k = block + size_t(lid) * 4;
            const int slot = int(b & 1) * W_LANES * 32 + lid;
            if constexpr (staged) {
                for (int m = int(simdgroup_index_in_threadgroup); m < W_LANES; m += SG) {
                    if (FULL_BLOCKS || k < end) {
                        const int rm = FULL_ROWS ? (first + m) : min(first + m, m_rows - 1);
                        const auto src = x + (size_t(rm) * size_t(o_groups) + size_t(grp)) * g_in_sz + k;
                        tile[slot + m * 32] = ushort4(*reinterpret_cast<device const packed_ushort4*>(src));
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (valid_row && (FULL_BLOCKS || k < end)) {
                const float4 weight = fp8_quad(w_row + k);
                #pragma unroll
                for (int m = 0; m < W_LANES; ++m) {
                    const int rm = FULL_ROWS ? (first + m) : min(first + m, m_rows - 1);
                    const float4 input = staged
                        ? as_type<float4>(uint4(tile[slot + m * 32]) << 16)
                        : read_quad(x + (size_t(rm) * size_t(o_groups) + size_t(grp)) * g_in_sz + k);
                    acc[m] += accumulate_quad(0.0f, input, weight) * s256;
                }
            }
        }
        if (!valid_row) return;
        const size_t total_out = size_t(o_groups) * size_t(g_out);
        #pragma unroll
        for (int m = 0; m < W_LANES; ++m) {
            if (m < count) {
                const float total = simd_sum(acc[m]);
                if (lid == 0) {
                    y[size_t(first + m) * total_out + size_t(grp) * size_t(g_out) + size_t(row)] =
                        static_cast<bfloat16_t>(total);
                }
            }
        }
        )metal", vf::bailing::fp8_projection_header, true);

    if ((g_in % 4) != 0) return Array(0.0f);
    const int lanes = std::clamp(seq, 1, 16);
    const int sg = lanes >= 4 && xc.dtype() == mx::bfloat16 && g_out >= 8 * vf::bailing::kFp8BlockSize ? 8 : 4;
    const int64_t grid_x = 32LL * ((static_cast<int64_t>(seq) + lanes - 1) / lanes);
    const int64_t grid_y = ((static_cast<int64_t>(g_out) + sg - 1) / sg) * sg;
    if (grid_x > INT32_MAX || grid_y > INT32_MAX) {
        throw std::invalid_argument("grouped FP8 output grid exceeds int32 range");
    }
    const int32_t dims[] = {seq, g_out, g_in, stacked.scales.shape(1), o_groups};
    return fp8_3d({xc, stacked.weight, stacked.scales, Array(dims, {5}, mx::int32)}, {{seq, total_out}}, {mx::bfloat16},
                  {static_cast<int>(grid_x), static_cast<int>(grid_y), o_groups},
                  {32, sg, 1},
                  {{"T", xc.dtype()}, {"SG", sg}, {"W_LANES", lanes},
                   {"FULL_BLOCKS", (g_in % 128) == 0}, {"FULL_ROWS", (seq % lanes) == 0}},
                  std::nullopt, false, {})[0];
}

}  // namespace detail

// Grouped WO-A projection for HCA: splits [N, 64, 512] or [N, 8, 4096] into
// o_groups contiguous slices of group_in_dim, projects each with its own block,
// and concatenates to [N, o_groups * group_out_dim].
inline Array grouped_wo_a_project(const Array& x,
                                  const GroupedLinearWeight& w,
                                  bool exact_lanes = true,
                                  std::optional<mx::Dtype> out_dtype = std::nullopt) {
    if (w.num_groups <= 0 || static_cast<int>(w.groups.size()) != w.num_groups) {
        throw std::invalid_argument("grouped_wo_a_project: invalid GroupedLinearWeight");
    }
    const int n = x.shape(0);
    const int total_in = w.num_groups * w.group_in_dim;
    int flat_in = 1;
    for (int d = 1; d < static_cast<int>(x.ndim()); ++d) {
        flat_in *= x.shape(d);
    }
    if (flat_in != total_in) {
        throw std::invalid_argument("grouped_wo_a_project: input width mismatch");
    }

    const mx::Dtype target = out_dtype.value_or(x.dtype());
    if (target == mx::bfloat16) {
        auto out = detail::grouped_o_proj_3d(x, w.stacked, w.groups, w.num_groups,
                                             w.group_out_dim, w.group_in_dim, exact_lanes);
        if (out.ndim() == 2) return out;
    }
    Array x_grouped = mx::reshape(x, {n, w.num_groups, w.group_in_dim});
    std::vector<Array> parts;
    parts.reserve(static_cast<size_t>(w.num_groups));
    for (int g = 0; g < w.num_groups; ++g) {
        Array x_g = mx::squeeze(
            mx::slice(x_grouped, {0, g, 0}, {n, g + 1, w.group_in_dim}), 1);
        parts.push_back(ernie55_linear(x_g, w.groups[static_cast<size_t>(g)],
                                                    exact_lanes, target));
    }
    return mx::concatenate(parts, -1);
}

// Stock MLX MultiMax reference:
//   out = l + t0*relu(r0 - l) + t1*relu(l - r1) + t2*relu(r2 - l)^2 + t3*relu(l - r3)^2
// Every term uses the original logits l in FP32.
inline Array multimax_apply_stock(const Array& logits, const MultiMaxWeights& w) {
    Array lf = mx::astype(logits, mx::float32);
    Array rf = mx::reshape(mx::astype(w.ranges, mx::float32), {4});
    Array tf = mx::reshape(mx::astype(w.ts, mx::float32), {4});
    Array zero(0.0f, mx::float32);

    Array r0 = mx::slice(rf, {0}, {1});
    Array r1 = mx::slice(rf, {1}, {2});
    Array r2 = mx::slice(rf, {2}, {3});
    Array r3 = mx::slice(rf, {3}, {4});
    Array t0 = mx::slice(tf, {0}, {1});
    Array t1 = mx::slice(tf, {1}, {2});
    Array t2 = mx::slice(tf, {2}, {3});
    Array t3 = mx::slice(tf, {3}, {4});

    Array d0 = mx::maximum(mx::subtract(r0, lf), zero);
    Array d1 = mx::maximum(mx::subtract(lf, r1), zero);
    Array d2 = mx::maximum(mx::subtract(r2, lf), zero);
    Array d3 = mx::maximum(mx::subtract(lf, r3), zero);

    Array out = mx::add(lf, mx::multiply(t0, d0));
    out = mx::add(out, mx::multiply(t1, d1));
    out = mx::add(out, mx::multiply(t2, mx::multiply(d2, d2)));
    out = mx::add(out, mx::multiply(t3, mx::multiply(d3, d3)));
    return out.dtype() == logits.dtype() ? out : mx::astype(out, logits.dtype());
}

inline const std::string kMultiMaxHeader = std::string(kErnieQuadIoHeader) + R"metal(
inline float4 vf_multimax(float4 l, device const float* p) {
    #pragma clang fp reassociate(off) contract(off)
    const float4 d0 = max(p[0] - l, 0.0f);
    const float4 d1 = max(l - p[1], 0.0f);
    const float4 d2 = max(p[2] - l, 0.0f);
    const float4 d3 = max(l - p[3], 0.0f);
    float4 y = l + p[4] * d0;
    y = y + p[5] * d1;
    y = y + p[6] * (d2 * d2);
    return y + p[7] * (d3 * d3);
}
)metal";

inline Array multimax_apply(const Array& logits, const MultiMaxWeights& w) {
    if (w.ranges.size() != 4 || w.ts.size() != 4) {
        throw std::invalid_argument("multimax_apply: ranges and ts must have 4 elements");
    }
    if (logits.size() == 0) {
        return logits;
    }
    if (logits.dtype() != mx::float32 && logits.dtype() != mx::bfloat16) {
        return multimax_apply_stock(logits, w);
    }

    static const auto kernel = vf::metal_kernel(
        "vf_ernie55_multimax",
        {"logits", "ranges", "ts", "n_elems"},
        {"out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint gid = thread_position_in_grid.x;
        if (gid >= uint(n_elems)) return;
        const float l = float(logits[gid]);
        const float d0 = max(ranges[0] - l, 0.0f);
        const float d1 = max(l - ranges[1], 0.0f);
        const float d2 = max(ranges[2] - l, 0.0f);
        const float d3 = max(l - ranges[3], 0.0f);
        float y = l + ts[0] * d0;
        y = y + ts[1] * d1;
        y = y + ts[2] * (d2 * d2);
        y = y + ts[3] * (d3 * d3);
        out[gid] = static_cast<T>(y);
        )metal");

    Array lc = mx::contiguous(logits);
    Array rf = mx::contiguous(mx::reshape(mx::astype(w.ranges, mx::float32), {4}));
    Array tf = mx::contiguous(mx::reshape(mx::astype(w.ts, mx::float32), {4}));
    const int64_t total = static_cast<int64_t>(lc.size());
    if (total > INT32_MAX) {
        return multimax_apply_stock(logits, w);
    }
    const int32_t n_elems = static_cast<int32_t>(total);
    const uint32_t gx = ((static_cast<uint32_t>(n_elems) + 255u) / 256u) * 256u;
    Array flat_out = kernel(
        {lc, rf, tf, Array(n_elems, mx::int32)},
        {{n_elems}},
        {lc.dtype()},
        {gx, 1u, 1u},
        {256u, 1u, 1u},
        {{"T", lc.dtype()}},
        std::nullopt, false, {})[0];
    return mx::reshape(flat_out, logits.shape());
}

inline Array multimax_verify_readout(const Array& logits, const MultiMaxWeights& w) {
    if (!ernie55_fused_ops_enabled() || mx::default_device() != mx::Device::gpu) {
        return vf::verify_readout(multimax_apply_stock(logits, w));
    }
    if (logits.dtype() != mx::float32 || logits.ndim() != 2 || logits.size() < 8 ||
        logits.shape(1) % 4 != 0 ||
        w.ranges.size() != 4 || w.ts.size() != 4) {
        return vf::verify_readout(multimax_apply(logits, w));
    }

    static const auto tiles = vf::metal_kernel(
        "vf_ernie55_multimax_verify_tiles", {"logits", "params", "dims"},
        {"maxima", "indices", "finite"},
        R"metal(
        const uint width = uint(dims[0]);
        const uint tile = threadgroup_position_in_grid.x;
        const uint row = threadgroup_position_in_grid.y;
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint simd = simdgroup_index_in_threadgroup;
        const uint begin = tile * 4096u;
        const uint end = min(begin + 4096u, width);
        const size_t row_base = size_t(row) * width;
        float best = -INFINITY;
        uint id = 0xffffffffu;
        uint ok = 1u;
        for (uint col = begin + 4u * tid; col < end; col += 1024u) {
            const float4 values = vf_multimax(vf_ernie_read_quad(logits + row_base + col), params);
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                const float v = values[j];
                const bool valid = (as_type<uint>(v) & 0x7f800000u) != 0x7f800000u;
                ok &= uint(valid);
                if (valid && v > best) {
                    best = v;
                    id = col + j;
                }
            }
        }
        const float simd_best = simd_max(best);
        const uint simd_id = simd_min(best == simd_best ? id : 0xffffffffu);
        const uint simd_ok = simd_min(ok);
        threadgroup float shared_max[8];
        threadgroup uint shared_id[8];
        threadgroup uint shared_ok[8];
        if (lane == 0) {
            shared_max[simd] = simd_best;
            shared_id[simd] = simd_id;
            shared_ok[simd] = simd_ok;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0) {
            const float v = lane < 8 ? shared_max[lane] : -INFINITY;
            const float tile_best = simd_max(v);
            const uint tile_id = simd_min(lane < 8 && v == tile_best ? shared_id[lane] : 0xffffffffu);
            const uint tile_ok = simd_min(lane < 8 ? shared_ok[lane] : 1u);
            if (lane == 0) {
                const size_t idx = size_t(row) * uint(dims[2]) + tile;
                maxima[idx] = tile_best;
                indices[idx] = tile_id;
                finite[idx] = tile_ok;
            }
        }
        )metal", kMultiMaxHeader);
    static const auto finish = vf::metal_kernel(
        "vf_ernie55_multimax_verify_finish", {"maxima", "indices", "finite", "dims"}, {"out"},
        R"metal(
        const uint row = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        const uint count = uint(dims[1]);
        const size_t base = size_t(row) * uint(dims[2]);
        float best = -INFINITY;
        uint id = 0xffffffffu;
        uint ok = 1u;
        for (uint tile = lane; tile < count; tile += 32u) {
            const size_t idx = base + tile;
            const float v = maxima[idx];
            if (v > best) {
                best = v;
                id = indices[idx];
            }
            ok &= finite[idx];
        }
        const float row_best = simd_max(best);
        const uint row_id = simd_min(best == row_best ? id : 0xffffffffu);
        const uint row_ok = simd_min(ok);
        if (lane == 0) {
            out[size_t(row) * 2u] = row_ok;
            out[size_t(row) * 2u + 1u] = row_id == 0xffffffffu ? 0u : row_id;
        }
        )metal");
    const int rows = logits.shape(0);
    const int width = logits.shape(1);
    const int count = (width - 1) / 4096 + 1;
    // Keep the tile summaries in device address space, even for one short row.
    const int stride = std::max(count, 8);
    const int dims[8] = {width, count, stride};
    const Array shape(dims, {8}, mx::int32);
    const auto parts = tiles(
        {logits, w.metal_params(), shape}, {{rows, stride}, {rows, stride}, {rows, stride}},
        {mx::float32, mx::uint32, mx::uint32}, {256 * count, rows, 1}, {256, 1, 1},
        {}, std::nullopt, false, {});
    return finish(
        {parts[0], parts[1], parts[2], shape}, {{rows, 2}}, {mx::uint32},
        {32, rows, 1}, {32, 1, 1}, {}, std::nullopt, false, {})[0];
}

}  // namespace vf::ernie55
