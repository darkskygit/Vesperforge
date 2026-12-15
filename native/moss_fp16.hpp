#pragma once

#include "stream_sync.hpp"
#include "metal_kernel.hpp"
#include "text_weights.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <vector>

namespace vf::moss::fp16_nax {

inline constexpr auto scalar_kernel_header = R"metal(
#include <metal_stdlib>
using namespace metal;

inline void vf_moss_accum_val(
    float v,
    thread float& r_max,
    thread uint& sg_nf,
    thread int64_t& sg_sum_log2,
    thread int64_t& sg_nz_count) {
    const uint bits = as_type<uint>(v);
    const uint abs_bits = bits & 0x7FFFFFFFu;
    if ((abs_bits & 0x7F800000u) == 0x7F800000u) {
        sg_nf = 1u;
        return;
    }
    if (abs_bits != 0u) {
        const uint exp_bits = abs_bits >> 23;
        const int ilog2 = (exp_bits == 0u) ? -127 : (int(exp_bits) - 127);
        sg_sum_log2 += int64_t(ilog2);
        sg_nz_count += 1;
        if (exp_bits != 0u) {
            r_max = fmax(r_max, as_type<float>(abs_bits));
        }
    }
}
)metal";

inline constexpr auto nax_kernel_header = R"metal(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
)metal";

// Fast zero-atomic, zero-per-row-barrier reduction:
// Each simdgroup processes whole rows using coalesced 4-element vector loads (when C % 4 == 0).
// Outputs per-threadgroup partials:
//   partial_f[tg, 0] = amax (bits)
//   partial_f[tg, 1] = min nonzero row amax (bits, 0 if none)
//   partial_u[tg, 0] = has_nonfinite (0 or 1)
//   partial_i64[tg, 0] = sum of floor(log2(|v|)) over nonzero finite elements
//   partial_i64[tg, 1] = count of nonzero finite elements
inline constexpr auto reduce_stats_source = R"metal(
#ifdef VF_MOSS_SITU
    #pragma clang fp reassociate(off)
#endif
    const int R = params[0];
    const int C = params[1];
    const int num_tgs = params[2];
    const auto row_stride = src_strides[0];
    const auto col_stride = src_strides[1];
    const int tg = int(threadgroup_position_in_grid.x);
    const int tid = int(thread_position_in_threadgroup.x);
    const int lane = int(thread_index_in_simdgroup);
    const int sg = int(simdgroup_index_in_threadgroup);
    constexpr int NUM_SG = 8;

    float sg_amax = 0.0f;
    float sg_min_row = INFINITY;
    uint sg_nf = 0u;
    int64_t sg_sum_log2 = 0;
    int64_t sg_nz_count = 0;

    const int vec_c = col_stride == 1 && ((C | row_stride) & 3) == 0 ? (C >> 2) : 0;
    const int total_sgs = num_tgs * NUM_SG;
    const int global_sg = tg * NUM_SG + sg;

    for (int r = global_sg; r < R; r += total_sgs) {
        const device T* row_ptr = src + int64_t(r) * row_stride;
        float r_max = 0.0f;
        if (vec_c > 0) {
            const device packed_vec<T, 4>* row_v4 = reinterpret_cast<const device packed_vec<T, 4>*>(row_ptr);
            for (int c4 = lane; c4 < vec_c; c4 += 32) {
                float4 v = float4(row_v4[c4]);
#ifdef VF_MOSS_SITU
                const device packed_float4* packed_gate =
                    reinterpret_cast<const device packed_float4*>(row_ptr + C);
                const float4 gate = float4(packed_gate[c4]);
                const float4 tail = 1.0f / (1.0f + metal::precise::exp(metal::abs(gate)));
                const float4 sigmoid = select(1.0f - tail, tail, gate < 0.0f);
                const float4 bounded_gate = 4.0f * metal::precise::tanh(gate * 0.25f);
                const float4 bounded_x = 25.0f * metal::precise::tanh(v / 25.0f);
                v = (bounded_gate * sigmoid) * bounded_x;
                device packed_float4* dst = reinterpret_cast<device packed_float4*>(activated);
                dst[int64_t(r) * vec_c + c4] = packed_float4(v);
#endif
                vf_moss_accum_val(v.x, r_max, sg_nf, sg_sum_log2, sg_nz_count);
                vf_moss_accum_val(v.y, r_max, sg_nf, sg_sum_log2, sg_nz_count);
                vf_moss_accum_val(v.z, r_max, sg_nf, sg_sum_log2, sg_nz_count);
                vf_moss_accum_val(v.w, r_max, sg_nf, sg_sum_log2, sg_nz_count);
            }
        } else {
            for (int c = lane; c < C; c += 32) {
                vf_moss_accum_val(float(row_ptr[c * col_stride]), r_max, sg_nf, sg_sum_log2, sg_nz_count);
            }
        }
        r_max = simd_max(r_max);
        if (lane == 0) {
            sg_amax = fmax(sg_amax, r_max);
            if (r_max > 0.0f) {
                sg_min_row = fmin(sg_min_row, r_max);
            }
        }
    }

    sg_nf = simd_max(sg_nf);
    threadgroup float tg_amax_arr[NUM_SG];
    threadgroup float tg_minrow_arr[NUM_SG];
    threadgroup uint tg_nf_arr[NUM_SG];
    threadgroup int64_t tg_log2_arr[256];
    threadgroup int64_t tg_nz_arr[256];

    tg_log2_arr[tid] = sg_sum_log2;
    tg_nz_arr[tid] = sg_nz_count;
    if (lane == 0) {
        tg_amax_arr[sg] = sg_amax;
        tg_minrow_arr[sg] = sg_min_row;
        tg_nf_arr[sg] = sg_nf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float amax = 0.0f;
        float min_row = INFINITY;
        uint nf = 0u;
        for (int s = 0; s < NUM_SG; ++s) {
            amax = fmax(amax, tg_amax_arr[s]);
            if (tg_minrow_arr[s] > 0.0f && isfinite(tg_minrow_arr[s])) {
                min_row = fmin(min_row, tg_minrow_arr[s]);
            }
            nf |= tg_nf_arr[s];
        }
        int64_t total_log2 = 0;
        int64_t total_nz = 0;
        for (int i = 0; i < 256; ++i) {
            total_log2 += tg_log2_arr[i];
            total_nz += tg_nz_arr[i];
        }
        partial_scalars[tg * 3 + 0] = as_type<uint>(amax);
        partial_scalars[tg * 3 + 1] = as_type<uint>(isfinite(min_row) ? min_row : 0.0f);
        partial_scalars[tg * 3 + 2] = nf;
        partial_i64[tg * 2 + 0] = total_log2;
        partial_i64[tg * 2 + 1] = total_nz;
    }
)metal";

inline constexpr auto finalize_meta_source = R"metal(
    const int num_tgs = params[0];
    float amax = 0.0f;
    float min_row = INFINITY;
    uint nf = 0u;
    int64_t sum_log2 = 0;
    int64_t total_nz = 0;
    const uint lane = thread_index_in_simdgroup;
    for (int tg = int(lane); tg < num_tgs; tg += 32) {
        const float a = as_type<float>(partial_scalars[tg * 3 + 0]);
        const float mr = as_type<float>(partial_scalars[tg * 3 + 1]);
        nf |= partial_scalars[tg * 3 + 2];
        amax = fmax(amax, a);
        if (mr > 0.0f) {
            min_row = fmin(min_row, mr);
        }
        sum_log2 += partial_i64[tg * 2 + 0];
        total_nz += partial_i64[tg * 2 + 1];
    }
    amax = simd_max(amax);
    min_row = simd_min(min_row);
    nf = simd_max(nf);
    threadgroup int64_t logs[32];
    threadgroup int64_t counts[32];
    logs[lane] = sum_log2;
    counts[lane] = total_nz;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane != 0u) {
        return;
    }
    for (uint i = 1; i < 32u; ++i) {
        sum_log2 += logs[i];
        total_nz += counts[i];
    }
    if (nf != 0u || !isfinite(amax)) {
        meta[0] = 0;
        meta[1] = 0;
        meta[2] = 0;
        meta[3] = -1;
        return;
    }
    if (amax == 0.0f) {
        if (total_nz > 0) {
            meta[0] = 0;
            meta[1] = 0;
            meta[2] = 0;
            meta[3] = -1;
            return;
        }
        meta[0] = 0;
        meta[1] = 1;
        meta[2] = -110;
        meta[3] = 110;
        return;
    }
    int e_frexp = 0;
    (void)metal::frexp(amax, e_frexp);
    const int max_ilog2 = e_frexp - 1;
    const int opt_exp = max_ilog2 - 14;
    const int a_min = max(-110, opt_exp);

    int row_a_max = 110;
    if (isfinite(min_row) && min_row > 0.0f) {
        int er = 0;
        (void)metal::frexp(min_row, er);
        row_a_max = min(row_a_max, (er - 1) + 10);
    }
    // Average log2 exponent across all nonzero elements guards against single extreme outlier spikes
    // crushing the bulk of elements into FP16 subnormals/zeros.
    const int mean_ilog2 = int(sum_log2 / total_nz);
    const int bulk_a_max = mean_ilog2 + 12;
    const int a_max = min(110, min(row_a_max, bulk_a_max));

    const bool ok = (opt_exp >= -110) && (opt_exp <= 110) && (a_min <= a_max);
    meta[0] = ok ? opt_exp : 0;
    meta[1] = ok ? 1 : 0;
    meta[2] = a_min;
    meta[3] = a_max;
)metal";

inline constexpr auto apply_prescale_vec4_source = R"metal(
    const int n4 = params[0];
    const int idx = int(thread_position_in_grid.x);
    if (idx >= n4) return;
    device half4* dst4 = reinterpret_cast<device half4*>(dst);
    if (meta[1] == 0) {
        dst4[idx] = half4(0.0h);
        return;
    }
    const device vec<T, 4>* src4 = reinterpret_cast<const device vec<T, 4>*>(src);
    const float scale = metal::ldexp(1.0f, -meta[0]);
    dst4[idx] = half4(float4(src4[idx]) * scale);
)metal";

inline constexpr auto apply_prescale_scalar_source = R"metal(
    const int n = params[0];
    const int idx = int(thread_position_in_grid.x);
    if (idx >= n) return;
    if (meta[1] == 0) {
        dst[idx] = half(0.0f);
        return;
    }
    const float scale = metal::ldexp(1.0f, -meta[0]);
    dst[idx] = half(float(src[idx]) * scale);
)metal";

// Balance Q and K prescale exponents so a_q + a_k == 0 (exact pre-softmax QK^T).
// Outputs meta_qk[3] = {a_q, a_k, ok}.
inline constexpr auto balance_qk_source = R"metal(
    const bool q_ok = meta_q[1] != 0;
    const bool k_ok = meta_k[1] != 0;
    const bool v_ok = meta_v[1] != 0;
    if (!q_ok || !k_ok || !v_ok) {
        meta_qk[0] = 0;
        meta_qk[1] = 0;
        meta_qk[2] = 0;
        return;
    }
    const int lo = max(meta_q[2], -meta_k[3]);
    const int hi = min(meta_q[3], -meta_k[2]);
    if (lo > hi) {
        meta_qk[0] = 0;
        meta_qk[1] = 0;
        meta_qk[2] = 0;
        return;
    }
    int aq = 0;
    if (0 < lo) aq = lo;
    else if (0 > hi) aq = hi;
    meta_qk[0] = aq;
    meta_qk[1] = -aq;
    meta_qk[2] = 1;
)metal";

// Fused prescale for Q, K, V [N, H*D] (when width % 4 == 0) in 1 2D dispatch with no division.
inline constexpr auto sdpa_prescale_qkv_vec4_source = R"metal(
    const int row_width4 = params[0];
    const int rows = params[1];
    const int col4 = int(thread_position_in_grid.x);
    const int row = int(thread_position_in_grid.y);
    if (col4 >= row_width4 || row >= rows) return;
    const int64_t idx = int64_t(row) * row_width4 + col4;
    device half4* q16_4 = reinterpret_cast<device half4*>(q16);
    device half4* k16_4 = reinterpret_cast<device half4*>(k16);
    device half4* v16_4 = reinterpret_cast<device half4*>(v16);
    if (meta_qk[2] == 0) {
        q16_4[idx] = half4(0.0h);
        k16_4[idx] = half4(0.0h);
        v16_4[idx] = half4(0.0h);
        return;
    }
    const device packed_float4* q32_4 = reinterpret_cast<const device packed_float4*>(q32);
    const device packed_float4* k32_4 = reinterpret_cast<const device packed_float4*>(k32);
    const auto v_row_stride = v32_strides[0];
    const auto v_col_stride = v32_strides[1];
    const int64_t v_idx = int64_t(row) * v_row_stride + int64_t(col4) * 4 * v_col_stride;
    const float4 v_value = v_col_stride == 1
        ? float4(*(const device packed_float4*)(v32 + v_idx))
        : float4(v32[v_idx], v32[v_idx + v_col_stride],
                 v32[v_idx + 2 * v_col_stride], v32[v_idx + 3 * v_col_stride]);
    const float sq = metal::ldexp(1.0f, -meta_qk[0]);
    const float sk = metal::ldexp(1.0f, -meta_qk[1]);
    const float sv = metal::ldexp(1.0f, -meta_v[0]);
    q16_4[idx] = half4(float4(q32_4[idx]) * sq);
    k16_4[idx] = half4(float4(k32_4[idx]) * sk);
    v16_4[idx] = half4(v_value * sv);
)metal";

// Fused transpose [1, H, N, D] -> [N, H*D] + FP16->FP32 + 2^(meta_v[0]) post-scaling.
inline constexpr auto sdpa_postscale_source = R"metal(
    const int N = params[0];
    const int H = params[1];
    const int D4 = params[2] >> 2;
    const int total4 = N * H * D4;
    const int idx = int(thread_position_in_grid.x);
    if (idx >= total4) return;
    const int d4 = idx % D4;
    const int tmp = idx / D4;
    const int h = tmp % H;
    const int n = tmp / H;
    const int64_t src_idx = (int64_t(h) * N + n) * D4 + d4;
    const device half4* src4 = reinterpret_cast<const device half4*>(src);
    device float4* out4 = reinterpret_cast<device float4*>(out);
    const float scale = metal::ldexp(1.0f, meta_v[0]);
    out4[idx] = float4(src4[src_idx]) * scale;
)metal";

// FP16 NAX matmul: [M, K] (half) x [N, K]^T (half) -> [M, N] (float32),
// with a GPU-only FP32 fallback when the dynamic range is out of bounds. The fallback reads the weight from
// w_src: the source tensor when W_PRESCALED is false, or the prescaled FP16 copy scaled back by 2^meta_w[0]
// when W_PRESCALED is true, so a cached weight needs no second resident copy.
inline constexpr auto nax_fp16_matmul_source = R"metal(
    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    using f16_tensor_t = metal::tensor<device half, extents_t, metal::tensor_inline>;
    using f32_tensor_t = metal::tensor<device float, extents_t, metal::tensor_inline>;

    const int M = params[0];
    const int N = params[1];
    const int K = params[2];
    const int tiles_m = params[3];
    const int tiles_n = params[4];
    const int swizzle_log = params[5];

    const int tile_m = (int(threadgroup_position_in_grid.y) << swizzle_log)
        + (int(threadgroup_position_in_grid.x) & ((1 << swizzle_log) - 1));
    const int tile_n = int(threadgroup_position_in_grid.x) >> swizzle_log;
    if (tile_m >= tiles_m || tile_n >= tiles_n) {
        return;
    }

    const int a_exp = meta_x[0];
    const int b_exp = meta_w[0];
    const int exp_sum = a_exp + b_exp;
    const bool use_fp16 = (meta_x[1] != 0) && (meta_w[1] != 0) && (exp_sum >= -120) && (exp_sum <= 120);

    constexpr int TSM = 32;
    constexpr int TSN = 32;
    constexpr int SM = 2;
    constexpr int SN = 2;
    constexpr int BK = 64;

    const int sg = int(simdgroup_index_in_threadgroup);
    int m_off = (tile_m * SM + (sg % SM)) * TSM;
    int n_off = (tile_n * SN + (sg / SM)) * TSN;

    const bool active = (m_off < M) && (n_off < N);
    if (active && m_off + TSM > M && M >= TSM) {
        m_off = M - TSM;
    }
    if (active && n_off + TSN > N && N >= TSN) {
        n_off = N - TSN;
    }
    const bool inside = active && (m_off + TSM <= M) && (n_off + TSN <= N);
    const int rows = active ? (M - m_off) : 0;
    const int cols = active ? (N - n_off) : 0;

    if (!use_fp16) {
        if (!active) return;
        const uint lane = thread_index_in_simdgroup;
        const device auto* x_row_base = x_orig + int64_t(m_off) * K;
        const device auto* w_row_base = w_src + int64_t(n_off) * K;
        const float w_unscale = W_PRESCALED ? metal::ldexp(1.0f, meta_w[0]) : 1.0f;
        device float* d_base = out + int64_t(m_off) * N + n_off;
        const int r_lim = min(TSM, rows);
        const int c_lim = min(TSN, cols);
        for (int r = 0; r < r_lim; ++r) {
            const device auto* xr = x_row_base + int64_t(r) * K;
            for (int c = 0; c < c_lim; ++c) {
                const device auto* wr = w_row_base + int64_t(c) * K;
                float acc = 0.0f;
                for (int k = int(lane); k < K; k += 32) {
                    const float wv = W_PRESCALED ? float(wr[k]) * w_unscale : float(wr[k]);
                    acc += float(xr[k]) * wv;
                }
                acc = simd_sum(acc);
                if (lane == 0) {
                    d_base[int64_t(r) * N + c] = acc;
                }
            }
        }
        return;
    }

    const device half* A = (const device half*)a + (active ? int64_t(m_off) * K : 0);
    const device half* B = (const device half*)b + (active ? int64_t(n_off) * K : 0);
    device float* D = out + (active ? int64_t(m_off) * N + n_off : 0);

    f16_tensor_t tA((device half*)A, extents_t(K, rows), strides_t{1, K});
    f16_tensor_t tB((device half*)B, extents_t(K, cols), strides_t{1, K});

    auto a_chunk = [&](int k) { return tA.template slice<BK, TSM>(k, 0); };
    auto b_chunk = [&](int k) { return tB.template slice<BK, TSN>(k, 0); };
    using a_chunk_t = decltype(a_chunk(0));
    using b_chunk_t = decltype(b_chunk(0));

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        TSM, TSN, BK, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;

    auto Dacc = op.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < Dacc.get_capacity(); ++i) {
        Dacc[i] = 0.0f;
    }
    auto Areg = op.template get_left_input_cooperative_tensor<half, half, float>();

    const int k_iters = (K + BK - 1) / BK;
    for (int it = 0; it < k_iters; ++it) {
        if ((it & 3) == 0) {
            threadgroup_barrier(mem_flags::mem_none);
        }
        if (!active) {
            continue;
        }
        const int k = it * BK;
        if (inside && k + BK <= K) {
            auto a_tile = a_chunk(k);
            Areg.load(a_tile);
            auto b_tile = b_chunk(k);
            op.run(Areg, b_tile, Dacc);
        } else if (inside) {
            auto a_tile = tA.template slice<metal::dynamic_extent, TSM>(k, 0);
            auto b_tile = tB.template slice<metal::dynamic_extent, TSN>(k, 0);
            op.run(a_tile, b_tile, Dacc);
        } else {
            const int kk = min(BK, K - k);
            f16_tensor_t vA((device half*)A + k, extents_t(kk, rows), strides_t{1, K});
            f16_tensor_t vB((device half*)B + k, extents_t(kk, cols), strides_t{1, K});
            op.run(vA, vB, Dacc);
        }
    }

    if (!active) {
        return;
    }

    const float scale = metal::ldexp(1.0f, exp_sum);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < Dacc.get_capacity(); ++i) {
        Dacc[i] *= scale;
    }

    f32_tensor_t tD(D, extents_t(cols, rows), strides_t{1, N});
    if (inside) {
        auto d_tile = tD.template slice<TSN, TSM>(0, 0);
        Dacc.store(d_tile);
    } else {
        Dacc.store(tD);
    }
)metal";

inline constexpr auto nax_fp16_matmul_sg4_source = R"metal(
    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    using f16_tensor_t = metal::tensor<device half, extents_t, metal::tensor_inline>;
    using f32_tensor_t = metal::tensor<device float, extents_t, metal::tensor_inline>;

    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int BK = 64;
    const int M = params[0];
    const int N = params[1];
    const int K = params[2];
    const int swizzle_log = params[5];
    const int tile_m = (int(threadgroup_position_in_grid.y) << swizzle_log)
        + (int(threadgroup_position_in_grid.x) & ((1 << swizzle_log) - 1));
    const int tile_n = int(threadgroup_position_in_grid.x) >> swizzle_log;
    if (tile_m >= params[3] || tile_n >= params[4]) {
        return;
    }

    const int m0 = tile_m * BM;
    const int n0 = tile_n * BN;
    const int exp_sum = meta_x[0] + meta_w[0];
    if (!meta_x[1] || !meta_w[1] || exp_sum < -120 || exp_sum > 120) {
        const int lane = int(thread_index_in_simdgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const float w_unscale = W_PRESCALED ? metal::ldexp(1.0f, meta_w[0]) : 1.0f;
        for (int m = m0 + sg; m < min(m0 + BM, M); m += 4) {
            const device auto* xr = x_orig + int64_t(m) * K;
            for (int n = n0; n < min(n0 + BN, N); ++n) {
                const device auto* wr = w_src + int64_t(n) * K;
                float acc = 0.0f;
                for (int k = lane; k < K; k += 32) {
                    const float wv = W_PRESCALED ? float(wr[k]) * w_unscale : float(wr[k]);
                    acc += float(xr[k]) * wv;
                }
                acc = simd_sum(acc);
                if (lane == 0) {
                    out[int64_t(m) * N + n] = acc;
                }
            }
        }
        return;
    }

    const int m_load = min(m0, M - BM);
    const int n_load = min(n0, N - BN);
    f16_tensor_t tA((device half*)a, extents_t(K, M), strides_t{1, K});
    f16_tensor_t tB((device half*)b, extents_t(K, N), strides_t{1, K});
    auto a_tile = [&](int k) { return tA.template slice<BK, BM>(k, m_load); };
    auto b_tile = [&](int k) { return tB.template slice<BK, BN>(k, n_load); };

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<
        decltype(a_tile(0)), decltype(b_tile(0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        acc[i] = 0.0f;
    }
    for (int k = 0; k < K; k += BK) {
        auto a_block = a_tile(k);
        auto b_block = b_tile(k);
        op.run(a_block, b_block, acc);
    }

    const float scale = metal::ldexp(1.0f, exp_sum);
    if (m_load == m0 && n_load == n0) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            acc[i] *= scale;
        }
        f32_tensor_t tD(out, extents_t(N, M), strides_t{1, N});
        auto d_tile = tD.template slice<BN, BM>(n0, m0);
        acc.store(d_tile);
    } else {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                const auto idx = acc.get_multidimensional_index(i);
                const int m = m_load + int(idx[1]);
                const int n = n_load + int(idx[0]);
                if (m >= m0 && n >= n0) {
                    out[int64_t(m) * N + n] = acc[i] * scale;
                }
            }
        }
    }
)metal";

inline bool use_cooperative_tile(int rows, int cols, int inner) {
    if (rows < 128 || cols < 64 || inner % 64 != 0 || !mx::metal::is_nax_available()) {
        return false;
    }
    // Select the 64x64 control with VESPERFORGE_MOSS_FP16_TILE=64.
    const char* override = std::getenv("VESPERFORGE_MOSS_FP16_TILE");
    if (override && std::string_view(override) == "64") {
        return false;
    }
    static const int cores = [] {
        int count = 0;
        if (auto* pipe = popen("/usr/sbin/ioreg -r -c AGXAccelerator -d 1", "r")) {
            constexpr std::string_view key = "\"gpu-core-count\" = ";
            char line[4096];
            while (std::fgets(line, sizeof(line), pipe)) {
                const auto offset = std::string_view(line).find(key);
                if (offset != std::string_view::npos) {
                    count = std::atoi(line + offset + key.size());
                    break;
                }
            }
            pclose(pipe);
        }
        return count;
    }();
    return cores > 0 && cores < 64;
}

inline constexpr auto proj_status_source = R"metal(
    const int exp_sum = meta_x[0] + meta_w[0];
    const bool ok = (meta_x[1] != 0) && (meta_w[1] != 0) && (exp_sum >= -120) && (exp_sum <= 120);
    status_out[0] = ok ? 1 : 0;
)metal";

struct PrescaledTensor {
    Array fp16;
    Array meta;
};

inline Array ensure_row_contiguous(const Array& arr, mx::StreamOrDevice stream) {
    return arr.flags().row_contiguous ? arr : mx::contiguous(arr, false, stream);
}

inline Array finalize_prescale_meta(const Array& scalars, const Array& exponents, int num_tgs,
                                    mx::StreamOrDevice stream = {}) {
    static const auto k_finalize = vf::metal_kernel(
        "vf_moss_fp16_finalize_v2",
        {"partial_scalars", "partial_i64", "params"},
        {"meta"},
        finalize_meta_source,
        scalar_kernel_header,
        true);

    const Array f_params({num_tgs}, mx::int32);
    return k_finalize(
        {scalars, exponents, f_params},
        {{4}},
        {mx::int32},
        {32, 1, 1},
        {32, 1, 1},
        {},
        std::nullopt,
        false,
        stream)[0];
}

inline Array compute_prescale_meta(const Array& src_rc, mx::StreamOrDevice stream = {}) {
    if (src_rc.ndim() != 2) {
        throw std::invalid_argument("FP16 prescale expects 2D tensor");
    }
    const int R = src_rc.shape(0);
    const int C = src_rc.shape(1);
    if (R == 0 || C == 0) {
        return Array({0, 1, -110, 110}, {4}, mx::int32);
    }
    const int num_tgs = std::min(128, std::max(1, (R + 7) / 8));
    constexpr int block = 256;

    static const auto k_reduce = vf::metal_kernel(
        "vf_moss_fp16_reduce_v2",
        {"src", "params"},
        {"partial_scalars", "partial_i64"},
        reduce_stats_source,
        scalar_kernel_header,
        false);
    const Array r_params({R, C, num_tgs}, mx::int32);
    auto partials = k_reduce(
        {src_rc, r_params},
        {{num_tgs, 3}, {num_tgs, 2}},
        {mx::uint32, mx::int64},
        {num_tgs * block, 1, 1},
        {block, 1, 1},
        {{"T", src_rc.dtype()}},
        std::nullopt,
        false,
        stream);
    return finalize_prescale_meta(partials[0], partials[1], num_tgs, stream);
}

inline Array apply_prescale_with_meta(const Array& src_rc, const Array& meta,
                                      mx::StreamOrDevice stream = {}) {
    const int64_t n = static_cast<int64_t>(src_rc.size());
    if (n == 0) {
        return mx::astype(src_rc, mx::float16, stream);
    }
    if ((n & 3) == 0 && n >= 4096) {
        static const auto k_apply4 = vf::metal_kernel(
            "vf_moss_fp16_apply_vec4",
            {"src", "meta", "params"},
            {"dst"},
            apply_prescale_vec4_source,
            scalar_kernel_header,
            true);
        const int n4 = static_cast<int>(n >> 2);
        const Array params({n4}, mx::int32);
        constexpr int threads = 256;
        const int grid_x = ((n4 + threads - 1) / threads) * threads;
        const auto flat = k_apply4(
            {mx::reshape(src_rc, {n4, 4}, stream), meta, params},
            {{n4, 4}},
            {mx::float16},
            {grid_x, 1, 1},
            {threads, 1, 1},
            {{"T", src_rc.dtype()}},
            std::nullopt,
            false,
            stream)[0];
        return mx::reshape(flat, src_rc.shape(), stream);
    }

    static const auto k_apply_s = vf::metal_kernel(
        "vf_moss_fp16_apply_scalar",
        {"src", "meta", "params"},
        {"dst"},
        apply_prescale_scalar_source,
        scalar_kernel_header,
        true);
    const int n_i32 = static_cast<int>(n);
    const Array params({n_i32}, mx::int32);
    constexpr int threads = 256;
    const int grid_x = ((n_i32 + threads - 1) / threads) * threads;
    const auto flat = k_apply_s(
        {mx::reshape(src_rc, {n_i32}, stream), meta, params},
        {{n_i32}},
        {mx::float16},
        {grid_x, 1, 1},
        {threads, 1, 1},
        {},
        std::nullopt,
        false,
        stream)[0];
    return mx::reshape(flat, src_rc.shape(), stream);
}

inline PrescaledTensor prescale_2d(const Array& src, mx::StreamOrDevice stream = {}) {
    if (src.dtype() != mx::float32 && src.dtype() != mx::bfloat16) {
        throw std::invalid_argument("FP16 prescale expects float32 or bfloat16 2D tensor");
    }
    const auto src_rc = ensure_row_contiguous(src, stream);
    auto meta = compute_prescale_meta(src_rc, stream);
    auto fp16 = apply_prescale_with_meta(src_rc, meta, stream);
    return {std::move(fp16), std::move(meta)};
}

struct PrescaledActivation {
    Array original;
    PrescaledTensor scaled;
};

inline PrescaledActivation prescale_packed_situ(const Array& packed, mx::StreamOrDevice stream = {}) {
    if (packed.ndim() != 2 || packed.dtype() != mx::float32 || (packed.shape(1) & 7) != 0) {
        throw std::invalid_argument("prescale_packed_situ expects 2D FP32 packed [rows, 2*width] with width % 4 == 0");
    }
    const int rows = packed.shape(0);
    const int width = packed.shape(1) / 2;
    const int num_tgs = std::min(128, std::max(1, (rows + 7) / 8));
    constexpr int block = 256;
    static const auto kernel = vf::metal_kernel(
        "vf_moss_situ_reduce_fp16_stats",
        {"src", "params"},
        {"partial_scalars", "partial_i64", "activated"},
        reduce_stats_source,
        std::string(scalar_kernel_header) + "\n#define VF_MOSS_SITU 1\n",
        true);
    auto out = kernel(
        {packed, Array({rows, width, num_tgs}, mx::int32)},
        {{num_tgs, 3}, {num_tgs, 2}, {rows, width}},
        {mx::uint32, mx::int64, mx::float32},
        {num_tgs * block, 1, 1},
        {block, 1, 1},
        {{"T", mx::float32}},
        std::nullopt,
        false,
        stream);
    auto meta = finalize_prescale_meta(out[0], out[1], num_tgs, stream);
    auto scaled = apply_prescale_with_meta(out[2], meta, stream);
    return {std::move(out[2]), {std::move(scaled), std::move(meta)}};
}

// Scale an FP16 prescaled tensor back to FP32. The factor 2^meta[0] is built from its exponent bits, so the
// product is exact for every meta[0] in [-110, 110].
inline Array dequantize_prescaled(const PrescaledTensor& t, mx::StreamOrDevice stream = {}) {
    const auto exp = mx::slice(t.meta, {0}, {1}, stream);
    const auto bits = mx::left_shift(exp + Array(127, mx::int32), Array(23, mx::int32), stream);
    const auto factor = mx::view(bits, mx::float32, stream);
    return mx::astype(t.fp16, mx::float32, stream) * factor;
}

// The weight operand of an FP16 projection. `source` is the FP32 or BF16 weight when the projection
// prescales it on each call. It is null when `prescaled` is a resident cached copy, and the fallback paths
// then read that copy.
struct ProjectionWeight {
    const PrescaledTensor& prescaled;
    const Array* source = nullptr;
};

inline Array matmul_prescaled_fp16_to_f32(
    const Array& a_f16,
    const Array& x_orig,
    const Array& meta_x,
    const ProjectionWeight& weight,
    std::vector<Array>* status_flags = nullptr,
    mx::StreamOrDevice stream = {}) {
    const auto& b_f16 = weight.prescaled.fp16;
    const auto& meta_w = weight.prescaled.meta;
    if (a_f16.ndim() != 2 || b_f16.ndim() != 2 || a_f16.shape(1) != b_f16.shape(1)
        || a_f16.dtype() != mx::float16 || b_f16.dtype() != mx::float16) {
        throw std::invalid_argument("FP16 NAX projection expects 2D FP16 [M, K] and [N, K]");
    }
    const int M = a_f16.shape(0);
    const int K = a_f16.shape(1);
    const int N = b_f16.shape(0);
    const auto x_rc = ensure_row_contiguous(x_orig, stream);
    const bool w_prescaled = weight.source == nullptr;
    const auto w_rc = w_prescaled ? b_f16 : ensure_row_contiguous(*weight.source, stream);

    if (status_flags) {
        static const auto k_status = vf::metal_kernel(
            "vf_moss_fp16_proj_status",
            {"meta_x", "meta_w"},
            {"status_out"},
            proj_status_source,
            scalar_kernel_header,
            true);
        status_flags->push_back(k_status(
            {meta_x, meta_w}, {{1}}, {mx::int32}, {1, 1, 1}, {1, 1, 1}, {}, std::nullopt, false, stream)[0]);
    }

    if (a_f16.size() < 4096 || b_f16.size() < 4096) {
        const auto a32 = mx::astype(x_rc, mx::float32, stream);
        const auto b32 = w_prescaled ? dequantize_prescaled(weight.prescaled, stream)
                                     : mx::astype(w_rc, mx::float32, stream);
        return mx::matmul(a32, mx::transpose(b32, stream), stream);
    }

    const bool cooperative = use_cooperative_tile(M, N, K);
    const int bm = cooperative ? 128 : 64;
    constexpr int bn = 64;
    constexpr int threads = 128;
    const int tiles_m = (M + bm - 1) / bm;
    const int tiles_n = (N + bn - 1) / bn;
    const int swizzle_log = cooperative && tiles_m >= 8 ? 3 : (tiles_m >= 4 ? 2 : 0);
    const int grid_y = (tiles_m + (1 << swizzle_log) - 1) >> swizzle_log;
    const int grid_x = (tiles_n << swizzle_log) * threads;

    static const auto k_matmul = vf::metal_kernel(
        "vf_moss_nax_proj_fp16_v3",
        {"a", "b", "x_orig", "w_src", "meta_x", "meta_w", "params"},
        {"out"},
        nax_fp16_matmul_source,
        nax_kernel_header,
        true);

    static const auto k_cooperative = vf::metal_kernel(
        "vf_moss_nax_proj_fp16_sg4",
        {"a", "b", "x_orig", "w_src", "meta_x", "meta_w", "params"},
        {"out"},
        nax_fp16_matmul_sg4_source,
        nax_kernel_header,
        true);
    const Array params({M, N, K, tiles_m, tiles_n, swizzle_log}, mx::int32);
    const auto& kernel = cooperative ? k_cooperative : k_matmul;
    return kernel(
        {a_f16, b_f16, x_rc, w_rc, meta_x, meta_w, params},
        {{M, N}},
        {mx::float32},
        {grid_x, grid_y, 1},
        {threads, 1, 1},
        {{"W_PRESCALED", w_prescaled}},
        std::nullopt,
        false,
        stream)[0];
}

// Project with a resident prescaled weight. The weight source is not needed.
inline Array project_fp16_nax(
    const Array& x,
    const PrescaledTensor& cached_weight,
    std::vector<Array>* status_flags = nullptr,
    mx::StreamOrDevice stream = {}) {
    if (x.dtype() != mx::float32) {
        throw std::runtime_error("FP16 NAX MOSS projection expects FP32 activations");
    }
    const auto x_scaled = prescale_2d(x, stream);
    return matmul_prescaled_fp16_to_f32(
        x_scaled.fp16, x, x_scaled.meta, ProjectionWeight{cached_weight}, status_flags, stream);
}

// Project with a weight that is prescaled on this call.
inline Array project_fp16_nax(
    const Array& x,
    const Array& weight,
    std::vector<Array>* status_flags = nullptr,
    mx::StreamOrDevice stream = {}) {
    if (x.dtype() != mx::float32) {
        throw std::runtime_error("FP16 NAX MOSS projection expects FP32 activations");
    }
    const auto x_scaled = prescale_2d(x, stream);
    const auto w_scaled = prescale_2d(weight, stream);
    return matmul_prescaled_fp16_to_f32(
        x_scaled.fp16, x, x_scaled.meta, ProjectionWeight{w_scaled, &weight}, status_flags, stream);
}

inline Array sdpa_prescaled_f16(
    const Array& q,
    const Array& k,
    const Array& v,
    float scale,
    std::vector<Array>* ok_flags = nullptr,
    mx::StreamOrDevice stream = {}) {
    if (q.ndim() != 3 || k.shape() != q.shape() || v.shape() != q.shape()
        || q.dtype() != mx::float32 || k.dtype() != mx::float32 || v.dtype() != mx::float32) {
        throw std::invalid_argument("FP16 prescaled SDPA expects 3D FP32 [N, H, D] tensors");
    }
    const int N = q.shape(0);
    const int H = q.shape(1);
    const int D = q.shape(2);

    const auto q_2d = mx::contiguous(mx::reshape(q, {N, H * D}, stream), false, stream);
    const auto k_2d = mx::contiguous(mx::reshape(k, {N, H * D}, stream), false, stream);
    const int width = H * D;
    const int total = N * width;
    const bool vectorized = (width & 3) == 0 && total >= 4096;
    const auto v_view = mx::reshape(v, {N, width}, stream);
    const auto v_2d = vectorized ? v_view : ensure_row_contiguous(v_view, stream);

    const auto meta_q = compute_prescale_meta(q_2d, stream);
    const auto meta_k = compute_prescale_meta(k_2d, stream);
    const auto meta_v = compute_prescale_meta(v_2d, stream);

    static const auto k_balance_qk = vf::metal_kernel(
        "vf_moss_fp16_sdpa_balance_qk",
        {"meta_q", "meta_k", "meta_v"},
        {"meta_qk"},
        balance_qk_source,
        scalar_kernel_header,
        true);
    const auto meta_qk = k_balance_qk(
        {meta_q, meta_k, meta_v}, {{3}}, {mx::int32}, {1, 1, 1}, {1, 1, 1}, {}, std::nullopt, false, stream)[0];
    const auto ok_meta = mx::slice(meta_qk, {2}, {3}, stream);

    if (!ok_flags) {
        mx::eval(ok_meta);
        if (ok_meta.item<int32_t>() == 0) {
            const auto pack = [&](const Array& a) {
                return mx::transpose(mx::expand_dims(a, 0, stream), {0, 2, 1, 3}, stream);
            };
            const auto y_stock = mx::fast::scaled_dot_product_attention(
                pack(q), pack(k), pack(v), scale, -1, "", std::nullopt, std::nullopt, false, stream);
            return mx::reshape(mx::transpose(y_stock, {0, 2, 1, 3}, stream), {N, H * D}, stream);
        }
    } else {
        ok_flags->push_back(ok_meta);
    }

    Array q16_2d(0.0f), k16_2d(0.0f), v16_2d(0.0f);
    if (vectorized) {
        static const auto k_prescale_qkv = vf::metal_kernel(
            "vf_moss_fp16_sdpa_prescale_qkv_v5",
            {"q32", "k32", "v32", "meta_qk", "meta_v", "params"},
            {"q16", "k16", "v16"},
            sdpa_prescale_qkv_vec4_source,
            scalar_kernel_header,
            false);
        const int n4 = total >> 2;
        const int row_width4 = width >> 2;
        const Array params({row_width4, N}, mx::int32);
        constexpr int threads_x = 64;
        const int grid_x = ((row_width4 + threads_x - 1) / threads_x) * threads_x;
        auto outs = k_prescale_qkv(
            {mx::reshape(q_2d, {n4, 4}, stream), mx::reshape(k_2d, {n4, 4}, stream),
             v_2d, meta_qk, meta_v, params},
            {{n4, 4}, {n4, 4}, {n4, 4}},
            {mx::float16, mx::float16, mx::float16},
            {grid_x, N, 1},
            {threads_x, 1, 1},
            {},
            std::nullopt,
            false,
            stream);
        q16_2d = mx::reshape(outs[0], {N, H * D}, stream);
        k16_2d = mx::reshape(outs[1], {N, H * D}, stream);
        v16_2d = mx::reshape(outs[2], {N, H * D}, stream);
    } else {
        const auto q_apply_meta = mx::concatenate({mx::slice(meta_qk, {0}, {1}, stream), ok_meta}, 0, stream);
        const auto k_apply_meta = mx::concatenate({mx::slice(meta_qk, {1}, {2}, stream), ok_meta}, 0, stream);
        const auto v_apply_meta = mx::concatenate({mx::slice(meta_v, {0}, {1}, stream), ok_meta}, 0, stream);
        q16_2d = apply_prescale_with_meta(q_2d, q_apply_meta, stream);
        k16_2d = apply_prescale_with_meta(k_2d, k_apply_meta, stream);
        v16_2d = apply_prescale_with_meta(v_2d, v_apply_meta, stream);
    }

    const auto pack_3d_to_4d = [&](const Array& a2d) {
        return mx::transpose(mx::expand_dims(mx::reshape(a2d, {N, H, D}, stream), 0, stream), {0, 2, 1, 3}, stream);
    };
    const auto y16 = mx::fast::scaled_dot_product_attention(
        pack_3d_to_4d(q16_2d), pack_3d_to_4d(k16_2d), pack_3d_to_4d(v16_2d),
        scale, -1, "", std::nullopt, std::nullopt, false, stream);

    if ((D & 3) == 0 && total >= 4096) {
        static const auto k_postscale = vf::metal_kernel(
            "vf_moss_fp16_sdpa_postscale_v4",
            {"src", "meta_v", "params"},
            {"out"},
            sdpa_postscale_source,
            scalar_kernel_header,
            true);
        const int total4 = total >> 2;
        const int threads = 256;
        const int grid_x = ((total4 + threads - 1) / threads) * threads;
        const Array params({N, H, D}, mx::int32);
        const auto y16_rc = ensure_row_contiguous(y16, stream);
        const auto flat = k_postscale(
            {mx::reshape(y16_rc, {total4, 4}, stream), meta_v, params},
            {{total4, 4}},
            {mx::float32},
            {grid_x, 1, 1},
            {threads, 1, 1},
            {},
            std::nullopt,
            false,
            stream)[0];
        return mx::reshape(flat, {N, H * D}, stream);
    }

    const auto y32 = mx::astype(mx::reshape(mx::transpose(y16, {0, 2, 1, 3}, stream), {N, H * D}, stream),
                                mx::float32, stream);
    const auto exp_v = mx::astype(mx::slice(meta_v, {0}, {1}, stream), mx::float32, stream);
    return y32 * mx::power(Array(2.0f, mx::float32), exp_v, stream);
}

inline bool probe_proj(mx::Device device) {
    try {
        const auto stream = vf::new_stream(device);
        const auto x = mx::random::normal({67, 64}, mx::float32, mx::random::key(12061), stream) * 1e4f;
        const auto w = mx::random::normal({64, 64}, mx::float32, mx::random::key(12062), stream) * 1e-4f;
        const auto out = project_fp16_nax(x, w, nullptr, stream);
        const auto ref = mx::matmul(x, mx::transpose(w, stream), stream);
        mx::eval(out, ref);
        if (out.dtype() != mx::float32 || out.shape() != mx::Shape{67, 64}) {
            return false;
        }
        const auto rel = mx::sqrt(mx::sum(mx::square(out - ref, stream), stream), stream)
            / mx::maximum(mx::sqrt(mx::sum(mx::square(ref, stream), stream), stream), Array(1e-12f, mx::float32), stream);
        mx::eval(rel);
        return rel.item<float>() < 5e-3f;
    } catch (const std::exception& err) {
        std::fprintf(stderr, "moss_fp16 probe_proj failed: %s\n", err.what());
        return false;
    }
}

inline bool available(mx::Device device) {
    if (device != mx::Device::gpu || !mx::metal::is_nax_available()) {
        return false;
    }
    static std::mutex mutex;
    static std::map<mx::Device, bool> cache;
    std::lock_guard lock(mutex);
    auto [it, inserted] = cache.try_emplace(device, false);
    if (inserted) {
        it->second = probe_proj(device);
    }
    return it->second;
}

inline bool sdpa_available(mx::Device device) {
    if (device != mx::Device::gpu) {
        return false;
    }
    static std::mutex mutex;
    static std::map<mx::Device, bool> cache;
    std::lock_guard lock(mutex);
    auto [it, inserted] = cache.try_emplace(device, false);
    if (inserted) {
        try {
            const auto stream = vf::new_stream(device);
            const auto q = mx::random::normal({16, 4, 128}, mx::float32, mx::random::key(12063), stream);
            const auto k = mx::random::normal({16, 4, 128}, mx::float32, mx::random::key(12064), stream);
            const auto v = mx::random::normal({16, 4, 128}, mx::float32, mx::random::key(12065), stream) * 1e4f;
            const auto out = sdpa_prescaled_f16(q, k, v, 1.0f / std::sqrt(128.0f), nullptr, stream);
            mx::eval(out);
            it->second = out.dtype() == mx::float32 && out.shape() == mx::Shape{16, 512}
                && mx::all(mx::isfinite(out, stream), stream).item<bool>();
        } catch (const std::exception& err) {
            std::fprintf(stderr, "moss_fp16 sdpa_available failed: %s\n", err.what());
            it->second = false;
        }
    }
    return it->second;
}

} // namespace vf::moss::fp16_nax
