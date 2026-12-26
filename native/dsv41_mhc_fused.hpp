#pragma once

// Tiled multi-TG mHC projection and register-fused post-pre-norm kernels for DeepSeek-V4.1.

#include "metal_kernel.hpp"
#include "text_weights.hpp"

#include <mlx/mlx.h>

#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <utility>

namespace vf::dsv41 {

struct HcPostPreNormRms {
    Array h_mid;
    Array x_out;
    Array rsqrt_val;
};

namespace detail {

inline constexpr int hc_decode_rows = 16;

inline constexpr char hc_mhc_rsq_header[] = R"metal(
inline void accum_sq4(thread float& acc, bfloat4 v) {
    #pragma clang fp reassociate(off) contract(off)
    const float4 fv = float4(v);
    acc += fv.x * fv.x;
    acc += fv.y * fv.y;
    acc += fv.z * fv.z;
    acc += fv.w * fv.w;
}

inline float sinkhorn_sum4_mhc(float v, ushort first, ushort stride) {
    #pragma clang fp reassociate(off) contract(off)
    float sum = 0.0f;
    sum += simd_shuffle(v, first);
    sum += simd_shuffle(v, first + stride);
    sum += simd_shuffle(v, first + 2 * stride);
    sum += simd_shuffle(v, first + 3 * stride);
    return sum;
}
)metal";

// Exact 1024-thread strided RMS reciprocal matching MLX stock mean(square) at 0 ULP.
inline Array hc_rms_rsqrt_gpu(const Array& x_bf, int n, int k_dim, float norm_eps) {
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_hc_rms_rsqrt",
        {"x", "norm_eps"},
        {"rsqrt_out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint lid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const size_t row = threadgroup_position_in_grid.y;
        constexpr uint k4 = uint(K_DIM) >> 2;
        const device packed_bfloat4* xr4 = (const device packed_bfloat4*)x + row * k4;

        float acc = 0.0f;
        for (uint r = 0u; r < k4; r += 1024u) {
            const float4 xv = float4(xr4[r + lid]);
            acc += xv.x * xv.x;
            acc += xv.y * xv.y;
            acc += xv.z * xv.z;
            acc += xv.w * xv.w;
        }
        acc = simd_sum(acc);
        threadgroup float sums[32];
        if (lane == 0u) sums[group] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0u) {
            const float total = simd_sum(sums[lane]);
            if (lane == 0u) {
                rsqrt_out[row] = metal::precise::rsqrt(total * (1.0f / float(K_DIM)) + norm_eps);
            }
        }
        )metal");
    return kernel({x_bf, Array(norm_eps, mx::float32)},
                  {{n}}, {mx::float32},
                  {1024u, static_cast<uint32_t>(n), 1u}, {1024u, 1u, 1u},
                  {{"K_DIM", k_dim}}, std::nullopt, false, {})[0];
}

// Multi-TG tiled mHC projection for all N >= 1 matching MLX stock M=1 GEMV at 0 ULP.
// Decode (1 <= N <= 16) launches 24 parallel TGs (BM=N, BN=1, COL_GROUPS=1) so hc_fn is read once.
// Prefill (N > 16) uses 4 col-groups of 256 threads per TG (BM=4, BN=6, col_tgs=1) so the large
// activation tensor x is read once from DRAM across all 24 output columns without register spill.
inline Array hc_proj_tiled_gpu(const Array& x_bf, const Array& fn_f32, int n, int k_dim) {
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_hc_proj_tiled",
        {"x", "hc_fn", "n_tokens"},
        {"proj"},
        R"metal(
        #pragma clang fp reassociate(off)
        const uint tid = thread_position_in_threadgroup.x;
        const uint simd_lid = thread_index_in_simdgroup;
        const uint cg = tid >> 8;
        const uint sub_lid = tid & 255u;
        const uint sub_sg = sub_lid >> 5;
        const uint col_tg = threadgroup_position_in_grid.x;
        const uint row_tg = threadgroup_position_in_grid.y;

        const uint n = uint(n_tokens);
        const uint t0 = row_tg * uint(BM);
        if (t0 >= n) return;
        const uint rows = min(uint(BM), n - t0);
        const uint tg_c0 = col_tg * uint(COL_GROUPS) * uint(BN);
        const uint local_c0 = cg * uint(BN);
        const uint c0 = tg_c0 + local_c0;

        constexpr uint k4 = uint(K_DIM) >> 2;
        const device packed_bfloat4* x4 = (const device packed_bfloat4*)x + size_t(t0) * k4;
        const device packed_float4* fn4 = (const device packed_float4*)hc_fn + size_t(c0) * k4;

        float acc[BM][BN];
        #pragma unroll
        for (uint r_i = 0u; r_i < uint(BM); ++r_i) {
            #pragma unroll
            for (uint c_i = 0u; c_i < uint(BN); ++c_i) {
                acc[r_i][c_i] = 0.0f;
            }
        }

        if (rows == uint(BM)) {
            for (uint k = sub_lid; k < k4; k += 256u) {
                float4 w[BN];
                #pragma unroll
                for (uint c_i = 0u; c_i < uint(BN); ++c_i) {
                    w[c_i] = float4(fn4[size_t(c_i) * k4 + k]);
                }
                #pragma unroll
                for (uint r_i = 0u; r_i < uint(BM); ++r_i) {
                    const float4 xv = float4(x4[size_t(r_i) * k4 + k]);
                    #pragma unroll
                    for (uint c_i = 0u; c_i < uint(BN); ++c_i) {
                        acc[r_i][c_i] += w[c_i].x * xv.x;
                        acc[r_i][c_i] += w[c_i].y * xv.y;
                        acc[r_i][c_i] += w[c_i].z * xv.z;
                        acc[r_i][c_i] += w[c_i].w * xv.w;
                    }
                }
            }
        } else {
            for (uint k = sub_lid; k < k4; k += 256u) {
                float4 w[BN];
                #pragma unroll
                for (uint c_i = 0u; c_i < uint(BN); ++c_i) {
                    w[c_i] = float4(fn4[size_t(c_i) * k4 + k]);
                }
                for (uint r_i = 0u; r_i < rows; ++r_i) {
                    const float4 xv = float4(x4[size_t(r_i) * k4 + k]);
                    #pragma unroll
                    for (uint c_i = 0u; c_i < uint(BN); ++c_i) {
                        acc[r_i][c_i] += w[c_i].x * xv.x;
                        acc[r_i][c_i] += w[c_i].y * xv.y;
                        acc[r_i][c_i] += w[c_i].z * xv.z;
                        acc[r_i][c_i] += w[c_i].w * xv.w;
                    }
                }
            }
        }

        constexpr uint TG_COLS = uint(COL_GROUPS) * uint(BN);
        threadgroup float partial[BM][COL_GROUPS * BN][8];
        for (uint r_i = 0u; r_i < rows; ++r_i) {
            #pragma unroll
            for (uint c_i = 0u; c_i < uint(BN); ++c_i) {
                float rr = acc[r_i][c_i];
                for (ushort sn = 16; sn >= 1; sn >>= 1) {
                    rr += simd_shuffle_down(rr, sn);
                }
                if (simd_lid == 0u) partial[r_i][local_c0 + c_i][sub_sg] = rr;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint total_out = rows * TG_COLS;
        if (tid < total_out) {
            const uint r_i = tid / TG_COLS;
            const uint lc = tid % TG_COLS;
            float tot = partial[r_i][lc][0];
            for (uint s = 1u; s < 8u; ++s) tot += partial[r_i][lc][s];
            proj[size_t(t0 + r_i) * 24u + (tg_c0 + lc)] = tot;
        }
        )metal");

    const bool decode_bucket = n <= hc_decode_rows;
    const int col_groups = decode_bucket ? 1 : 4;
    const int bm = decode_bucket ? n : 4;
    const int bn = decode_bucket ? 1 : 6;
    const uint32_t tg_x = static_cast<uint32_t>(256 * col_groups);
    const uint32_t col_tgs = static_cast<uint32_t>(24 / (col_groups * bn));
    const uint32_t row_tgs = static_cast<uint32_t>((n + bm - 1) / bm);
    return kernel({x_bf, fn_f32, Array(n, mx::int32)},
                  {{n, 24}}, {mx::float32},
                  {tg_x * col_tgs, row_tgs, 1u}, {tg_x, 1u, 1u},
                  {{"K_DIM", k_dim}, {"COL_GROUPS", col_groups}, {"BM", bm}, {"BN", bn}},
                  std::nullopt, false, {})[0];
}

// Single-pass layer entry kernel: reads h once to emit x_out (hc_pre_norm) and rsqrt_val (0 ULP).
inline std::pair<Array, Array> hc_pre_norm_rms_gpu(const Array& h_bf,
                                                   const Array& pre_c,
                                                   const Array& weight_c,
                                                   int n,
                                                   float eps) {
    const bool bf16_w = weight_c.dtype() == mx::bfloat16;
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_hc_pre_norm_rms",
        {"h", "pre", "weight", "eps"},
        {"x_out", "rsqrt_out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const size_t row = threadgroup_position_in_grid.y;
        constexpr uint DIM = 5120u;
        constexpr uint DIM4 = 1280u;
        constexpr uint K_DIM = 20480u;
        const bool has_tail = tid < 256u;

        const device packed_bfloat4* h4 = (const device packed_bfloat4*)h + row * 4u * DIM4;
        const bfloat4 b0 = bfloat4(h4[0u * DIM4 + tid]);
        const bfloat4 b1 = bfloat4(h4[1u * DIM4 + tid]);
        const bfloat4 b2 = bfloat4(h4[2u * DIM4 + tid]);
        const bfloat4 b3 = bfloat4(h4[3u * DIM4 + tid]);
        bfloat4 tb0 = bfloat4(bfloat(0.0f));
        bfloat4 tb1 = bfloat4(bfloat(0.0f));
        bfloat4 tb2 = bfloat4(bfloat(0.0f));
        bfloat4 tb3 = bfloat4(bfloat(0.0f));
        if (has_tail) {
            const uint tcol4 = tid + 1024u;
            tb0 = bfloat4(h4[0u * DIM4 + tcol4]);
            tb1 = bfloat4(h4[1u * DIM4 + tcol4]);
            tb2 = bfloat4(h4[2u * DIM4 + tcol4]);
            tb3 = bfloat4(h4[3u * DIM4 + tcol4]);
        }

        threadgroup float pn_sums[32];
        threadgroup float pn_inv_rms;
        {
            #pragma clang fp reassociate(off) contract(off)
            const float p0 = float(pre[row * 4u + 0u]);
            const float p1 = float(pre[row * 4u + 1u]);
            const float p2 = float(pre[row * 4u + 2u]);
            const float p3 = float(pre[row * 4u + 3u]);

            float4 m = float4(0.0f);
            m += p0 * float4(b0);
            m += p1 * float4(b1);
            m += p2 * float4(b2);
            m += p3 * float4(b3);
            const float4 val = float4(bfloat4(m));

            float sum = 0.0f;
            sum += val.x * val.x;
            sum += val.y * val.y;
            sum += val.z * val.z;
            sum += val.w * val.w;

            float4 tval = float4(0.0f);
            if (has_tail) {
                float4 mt = float4(0.0f);
                mt += p0 * float4(tb0);
                mt += p1 * float4(tb1);
                mt += p2 * float4(tb2);
                mt += p3 * float4(tb3);
                tval = float4(bfloat4(mt));
                sum += tval.x * tval.x;
                sum += tval.y * tval.y;
                sum += tval.z * tval.z;
                sum += tval.w * tval.w;
            }

            const float gsum = simd_sum(sum);
            if (lane == 0u) pn_sums[group] = gsum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (group == 0u) {
                const float rsum = simd_sum(pn_sums[lane]);
                if (lane == 0u) {
                    pn_inv_rms = metal::precise::rsqrt(rsum * (1.0f / float(DIM)) + eps);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            device packed_bfloat4* out4 = (device packed_bfloat4*)x_out + row * DIM4;
            float4 w0, wt;
            if (BF16_W) {
                const device packed_bfloat4* w4 = (const device packed_bfloat4*)weight;
                w0 = float4(w4[tid]);
                if (has_tail) wt = float4(w4[tid + 1024u]);
            } else {
                const uint col = tid * 4u;
                w0 = float4(float(weight[col + 0u]), float(weight[col + 1u]),
                            float(weight[col + 2u]), float(weight[col + 3u]));
                if (has_tail) {
                    const uint tcol = (tid + 1024u) * 4u;
                    wt = float4(float(weight[tcol + 0u]), float(weight[tcol + 1u]),
                                float(weight[tcol + 2u]), float(weight[tcol + 3u]));
                }
            }
            out4[tid] = packed_bfloat4(bfloat4((val * pn_inv_rms) * w0));
            if (has_tail) {
                out4[tid + 1024u] = packed_bfloat4(bfloat4((tval * pn_inv_rms) * wt));
            }
        }

        // Accumulate ||h||^2 in exact 1024-stride order without rereading h from DRAM.
        threadgroup bfloat4 stg[1280];
        float rsq_acc = 0.0f;
        accum_sq4(rsq_acc, b0);
        if (has_tail) accum_sq4(rsq_acc, tb0);

        stg[tid] = b1;
        if (has_tail) stg[tid + 1024u] = tb1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid >= 256u) accum_sq4(rsq_acc, stg[tid - 256u]);
        if (tid < 512u) accum_sq4(rsq_acc, stg[tid + 768u]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        stg[tid] = b2;
        if (has_tail) stg[tid + 1024u] = tb2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid >= 512u) accum_sq4(rsq_acc, stg[tid - 512u]);
        if (tid < 768u) accum_sq4(rsq_acc, stg[tid + 512u]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        stg[tid] = b3;
        if (has_tail) stg[tid + 1024u] = tb3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid >= 768u) accum_sq4(rsq_acc, stg[tid - 768u]);
        accum_sq4(rsq_acc, stg[tid + 256u]);

        threadgroup float rsq_sums[32];
        rsq_acc = simd_sum(rsq_acc);
        if (lane == 0u) rsq_sums[group] = rsq_acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0u) {
            const float total = simd_sum(rsq_sums[lane]);
            if (lane == 0u) {
                rsqrt_out[row] = metal::precise::rsqrt(total * (1.0f / float(K_DIM)) + eps);
            }
        }
        )metal",
        hc_mhc_rsq_header);

    auto res = kernel({h_bf, pre_c, weight_c, Array(eps, mx::float32)},
                      {{n, 5120}, {n}}, {mx::bfloat16, mx::float32},
                      {1024u, static_cast<uint32_t>(n), 1u}, {1024u, 1u, 1u},
                      {{"BF16_W", bf16_w}}, std::nullopt, false, {});
    return {res[0], res[1]};
}

// Single-pass attention-to-FFN boundary kernel:
// fuses hc_post (writes h_mid) + hc_pre_norm (writes x_ffn) + exact RMS rsqrt in registers.
inline HcPostPreNormRms hc_post_pre_norm_rms_gpu(const Array& x_bf,
                                                 const Array& residual_bf,
                                                 const Array& post_f32,
                                                 const Array& comb_f32,
                                                 const Array& pre_c,
                                                 const Array& weight_c,
                                                 int n,
                                                 float eps) {
    const bool bf16_w = weight_c.dtype() == mx::bfloat16;
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_hc_post_pre_norm_rms",
        {"x", "residual", "post", "comb", "pre", "weight", "eps"},
        {"h_mid", "x_out", "rsqrt_out"},
        R"metal(
        #pragma clang fp reassociate(off) contract(off)
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const size_t row = threadgroup_position_in_grid.y;
        constexpr uint DIM = 5120u;
        constexpr uint DIM4 = 1280u;
        constexpr uint K_DIM = 20480u;
        const bool has_tail = tid < 256u;

        bfloat4 b0, b1, b2, b3;
        bfloat4 tb0 = bfloat4(bfloat(0.0f));
        bfloat4 tb1 = bfloat4(bfloat(0.0f));
        bfloat4 tb2 = bfloat4(bfloat(0.0f));
        bfloat4 tb3 = bfloat4(bfloat(0.0f));

        threadgroup float pn_sums[32];
        threadgroup float pn_inv_rms;
        {
            #pragma clang fp reassociate(off) contract(off)
            const device packed_bfloat4* x4 = (const device packed_bfloat4*)x + row * DIM4;
            const device packed_bfloat4* r4 = (const device packed_bfloat4*)residual + row * 4u * DIM4;
            device packed_bfloat4* mid4 = (device packed_bfloat4*)h_mid + row * 4u * DIM4;

            const float post0 = post[row * 4u + 0u];
            const float post1 = post[row * 4u + 1u];
            const float post2 = post[row * 4u + 2u];
            const float post3 = post[row * 4u + 3u];
            const size_t cb = row * 16u;

            {
                const float4 xv = float4(x4[tid]);
                const float4 r0 = float4(r4[0u * DIM4 + tid]);
                const float4 r1 = float4(r4[1u * DIM4 + tid]);
                const float4 r2 = float4(r4[2u * DIM4 + tid]);
                const float4 r3 = float4(r4[3u * DIM4 + tid]);

                float4 a0 = 0.0f;
                a0 += comb[cb + 0u] * r0;
                a0 += comb[cb + 4u] * r1;
                a0 += comb[cb + 8u] * r2;
                a0 += comb[cb + 12u] * r3;
                b0 = bfloat4(post0 * xv + a0);

                float4 a1 = 0.0f;
                a1 += comb[cb + 1u] * r0;
                a1 += comb[cb + 5u] * r1;
                a1 += comb[cb + 9u] * r2;
                a1 += comb[cb + 13u] * r3;
                b1 = bfloat4(post1 * xv + a1);

                float4 a2 = 0.0f;
                a2 += comb[cb + 2u] * r0;
                a2 += comb[cb + 6u] * r1;
                a2 += comb[cb + 10u] * r2;
                a2 += comb[cb + 14u] * r3;
                b2 = bfloat4(post2 * xv + a2);

                float4 a3 = 0.0f;
                a3 += comb[cb + 3u] * r0;
                a3 += comb[cb + 7u] * r1;
                a3 += comb[cb + 11u] * r2;
                a3 += comb[cb + 15u] * r3;
                b3 = bfloat4(post3 * xv + a3);

                mid4[0u * DIM4 + tid] = packed_bfloat4(b0);
                mid4[1u * DIM4 + tid] = packed_bfloat4(b1);
                mid4[2u * DIM4 + tid] = packed_bfloat4(b2);
                mid4[3u * DIM4 + tid] = packed_bfloat4(b3);
            }

            if (has_tail) {
                const uint tcol4 = tid + 1024u;
                const float4 xv = float4(x4[tcol4]);
                const float4 r0 = float4(r4[0u * DIM4 + tcol4]);
                const float4 r1 = float4(r4[1u * DIM4 + tcol4]);
                const float4 r2 = float4(r4[2u * DIM4 + tcol4]);
                const float4 r3 = float4(r4[3u * DIM4 + tcol4]);

                float4 a0 = 0.0f;
                a0 += comb[cb + 0u] * r0;
                a0 += comb[cb + 4u] * r1;
                a0 += comb[cb + 8u] * r2;
                a0 += comb[cb + 12u] * r3;
                tb0 = bfloat4(post0 * xv + a0);

                float4 a1 = 0.0f;
                a1 += comb[cb + 1u] * r0;
                a1 += comb[cb + 5u] * r1;
                a1 += comb[cb + 9u] * r2;
                a1 += comb[cb + 13u] * r3;
                tb1 = bfloat4(post1 * xv + a1);

                float4 a2 = 0.0f;
                a2 += comb[cb + 2u] * r0;
                a2 += comb[cb + 6u] * r1;
                a2 += comb[cb + 10u] * r2;
                a2 += comb[cb + 14u] * r3;
                tb2 = bfloat4(post2 * xv + a2);

                float4 a3 = 0.0f;
                a3 += comb[cb + 3u] * r0;
                a3 += comb[cb + 7u] * r1;
                a3 += comb[cb + 11u] * r2;
                a3 += comb[cb + 15u] * r3;
                tb3 = bfloat4(post3 * xv + a3);

                mid4[0u * DIM4 + tcol4] = packed_bfloat4(tb0);
                mid4[1u * DIM4 + tcol4] = packed_bfloat4(tb1);
                mid4[2u * DIM4 + tcol4] = packed_bfloat4(tb2);
                mid4[3u * DIM4 + tcol4] = packed_bfloat4(tb3);
            }

            const float p0 = float(pre[row * 4u + 0u]);
            const float p1 = float(pre[row * 4u + 1u]);
            const float p2 = float(pre[row * 4u + 2u]);
            const float p3 = float(pre[row * 4u + 3u]);

            float4 m = float4(0.0f);
            m += p0 * float4(b0);
            m += p1 * float4(b1);
            m += p2 * float4(b2);
            m += p3 * float4(b3);
            const float4 val = float4(bfloat4(m));

            float sum = 0.0f;
            sum += val.x * val.x;
            sum += val.y * val.y;
            sum += val.z * val.z;
            sum += val.w * val.w;

            float4 tval = float4(0.0f);
            if (has_tail) {
                float4 mt = float4(0.0f);
                mt += p0 * float4(tb0);
                mt += p1 * float4(tb1);
                mt += p2 * float4(tb2);
                mt += p3 * float4(tb3);
                tval = float4(bfloat4(mt));
                sum += tval.x * tval.x;
                sum += tval.y * tval.y;
                sum += tval.z * tval.z;
                sum += tval.w * tval.w;
            }

            const float gsum = simd_sum(sum);
            if (lane == 0u) pn_sums[group] = gsum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (group == 0u) {
                const float rsum = simd_sum(pn_sums[lane]);
                if (lane == 0u) {
                    pn_inv_rms = metal::precise::rsqrt(rsum * (1.0f / float(DIM)) + eps);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            device packed_bfloat4* out4 = (device packed_bfloat4*)x_out + row * DIM4;
            float4 w0, wt;
            if (BF16_W) {
                const device packed_bfloat4* w4 = (const device packed_bfloat4*)weight;
                w0 = float4(w4[tid]);
                if (has_tail) wt = float4(w4[tid + 1024u]);
            } else {
                const uint col = tid * 4u;
                w0 = float4(float(weight[col + 0u]), float(weight[col + 1u]),
                            float(weight[col + 2u]), float(weight[col + 3u]));
                if (has_tail) {
                    const uint tcol = (tid + 1024u) * 4u;
                    wt = float4(float(weight[tcol + 0u]), float(weight[tcol + 1u]),
                                float(weight[tcol + 2u]), float(weight[tcol + 3u]));
                }
            }
            out4[tid] = packed_bfloat4(bfloat4((val * pn_inv_rms) * w0));
            if (has_tail) {
                out4[tid + 1024u] = packed_bfloat4(bfloat4((tval * pn_inv_rms) * wt));
            }
        }

        // Accumulate ||h_mid||^2 in exact 1024-stride order from registers without rereading DRAM.
        threadgroup bfloat4 stg[1280];
        float rsq_acc = 0.0f;
        accum_sq4(rsq_acc, b0);
        if (has_tail) accum_sq4(rsq_acc, tb0);

        stg[tid] = b1;
        if (has_tail) stg[tid + 1024u] = tb1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid >= 256u) accum_sq4(rsq_acc, stg[tid - 256u]);
        if (tid < 512u) accum_sq4(rsq_acc, stg[tid + 768u]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        stg[tid] = b2;
        if (has_tail) stg[tid + 1024u] = tb2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid >= 512u) accum_sq4(rsq_acc, stg[tid - 512u]);
        if (tid < 768u) accum_sq4(rsq_acc, stg[tid + 512u]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        stg[tid] = b3;
        if (has_tail) stg[tid + 1024u] = tb3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid >= 768u) accum_sq4(rsq_acc, stg[tid - 768u]);
        accum_sq4(rsq_acc, stg[tid + 256u]);

        threadgroup float rsq_sums[32];
        rsq_acc = simd_sum(rsq_acc);
        if (lane == 0u) rsq_sums[group] = rsq_acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (group == 0u) {
            const float total = simd_sum(rsq_sums[lane]);
            if (lane == 0u) {
                rsqrt_out[row] = metal::precise::rsqrt(total * (1.0f / float(K_DIM)) + eps);
            }
        }
        )metal",
        hc_mhc_rsq_header);

    auto res = kernel({x_bf, residual_bf, post_f32, comb_f32, pre_c, weight_c, Array(eps, mx::float32)},
                      {{n, 4, 5120}, {n, 5120}, {n}},
                      {mx::bfloat16, mx::bfloat16, mx::float32},
                      {1024u, static_cast<uint32_t>(n), 1u}, {1024u, 1u, 1u},
                      {{"BF16_W", bf16_w}}, std::nullopt, false, {});
    return {res[0], res[1], res[2]};
}

// Prefill (N > 16) single-dispatch fused layer-entry kernel:
// fuses hc_pre_norm + exact register RMS + 4x6 tiled projection + Sinkhorn so h stays hot in L1/L2.
inline std::vector<Array> hc_pre_mixes_prefill_gpu(const Array& h_bf,
                                                   const Array& fn_f32,
                                                   const Array& sc_f32,
                                                   const Array& bs_f32,
                                                   const Array& pre_c,
                                                   const Array& weight_c,
                                                   int n,
                                                   float norm_eps,
                                                   float hc_eps,
                                                   int sinkhorn_iters) {
    const bool bf16_w = weight_c.dtype() == mx::bfloat16;
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_hc_pre_mixes_prefill",
        {"h", "hc_fn", "hc_scale", "hc_base", "pre_in", "weight", "n_tokens", "norm_eps", "hc_eps"},
        {"pre_out", "post_out", "comb_out", "x_out"},
        R"metal(
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const uint rt = threadgroup_position_in_grid.y;

        const uint n = uint(n_tokens);
        const uint t0 = rt * 4u;
        if (t0 >= n) return;
        const uint rows = min(4u, n - t0);

        constexpr uint DIM = 5120u;
        constexpr uint DIM4 = 1280u;
        constexpr uint K_DIM = 20480u;
        constexpr uint k4 = 5120u;
        const bool has_tail = tid < 256u;

        const device packed_bfloat4* x4 = (const device packed_bfloat4*)h + size_t(t0) * k4;
        const device packed_float4* fn4 = (const device packed_float4*)hc_fn;

        threadgroup bfloat4 stg[1280];
        threadgroup float pn_sums[32];
        threadgroup float pn_inv_rms;
        threadgroup float rsq_sums[4][32];
        threadgroup float rsqrt_tg[4];
        threadgroup float proj_tg[4][24];
        threadgroup float partial[4][24][8];

        {
            #pragma clang fp reassociate(off) contract(off)
            float4 w0, wt;
            if (BF16_W) {
                const device packed_bfloat4* w4 = (const device packed_bfloat4*)weight;
                w0 = float4(w4[tid]);
                if (has_tail) wt = float4(w4[tid + 1024u]);
            } else {
                const uint col = tid * 4u;
                w0 = float4(float(weight[col + 0u]), float(weight[col + 1u]),
                            float(weight[col + 2u]), float(weight[col + 3u]));
                if (has_tail) {
                    const uint tcol = (tid + 1024u) * 4u;
                    wt = float4(float(weight[tcol + 0u]), float(weight[tcol + 1u]),
                                float(weight[tcol + 2u]), float(weight[tcol + 3u]));
                }
            }

            for (uint r_i = 0u; r_i < rows; ++r_i) {
                const size_t row = size_t(t0 + r_i);
                const device packed_bfloat4* h4 = x4 + size_t(r_i) * k4;
                const bfloat4 b0 = bfloat4(h4[0u * DIM4 + tid]);
                const bfloat4 b1 = bfloat4(h4[1u * DIM4 + tid]);
                const bfloat4 b2 = bfloat4(h4[2u * DIM4 + tid]);
                const bfloat4 b3 = bfloat4(h4[3u * DIM4 + tid]);
                bfloat4 tb0 = bfloat4(bfloat(0.0f));
                bfloat4 tb1 = bfloat4(bfloat(0.0f));
                bfloat4 tb2 = bfloat4(bfloat(0.0f));
                bfloat4 tb3 = bfloat4(bfloat(0.0f));
                if (has_tail) {
                    const uint tcol4 = tid + 1024u;
                    tb0 = bfloat4(h4[0u * DIM4 + tcol4]);
                    tb1 = bfloat4(h4[1u * DIM4 + tcol4]);
                    tb2 = bfloat4(h4[2u * DIM4 + tcol4]);
                    tb3 = bfloat4(h4[3u * DIM4 + tcol4]);
                }

                const float p0 = float(pre_in[row * 4u + 0u]);
                const float p1 = float(pre_in[row * 4u + 1u]);
                const float p2 = float(pre_in[row * 4u + 2u]);
                const float p3 = float(pre_in[row * 4u + 3u]);

                float4 m = float4(0.0f);
                m += p0 * float4(b0);
                m += p1 * float4(b1);
                m += p2 * float4(b2);
                m += p3 * float4(b3);
                const float4 val = float4(bfloat4(m));

                float sum = 0.0f;
                sum += val.x * val.x;
                sum += val.y * val.y;
                sum += val.z * val.z;
                sum += val.w * val.w;

                float4 tval = float4(0.0f);
                if (has_tail) {
                    float4 mt = float4(0.0f);
                    mt += p0 * float4(tb0);
                    mt += p1 * float4(tb1);
                    mt += p2 * float4(tb2);
                    mt += p3 * float4(tb3);
                    tval = float4(bfloat4(mt));
                    sum += tval.x * tval.x;
                    sum += tval.y * tval.y;
                    sum += tval.z * tval.z;
                    sum += tval.w * tval.w;
                }

                const float gsum = simd_sum(sum);
                if (lane == 0u) pn_sums[group] = gsum;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (group == 0u) {
                    const float rsum = simd_sum(pn_sums[lane]);
                    if (lane == 0u) {
                        pn_inv_rms = metal::precise::rsqrt(rsum * (1.0f / float(DIM)) + norm_eps);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                device packed_bfloat4* out4 = (device packed_bfloat4*)x_out + row * DIM4;
                out4[tid] = packed_bfloat4(bfloat4((val * pn_inv_rms) * w0));
                if (has_tail) {
                    out4[tid + 1024u] = packed_bfloat4(bfloat4((tval * pn_inv_rms) * wt));
                }

                float rsq_acc = 0.0f;
                accum_sq4(rsq_acc, b0);
                if (has_tail) accum_sq4(rsq_acc, tb0);

                stg[tid] = b1;
                if (has_tail) stg[tid + 1024u] = tb1;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid >= 256u) accum_sq4(rsq_acc, stg[tid - 256u]);
                if (tid < 512u) accum_sq4(rsq_acc, stg[tid + 768u]);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                stg[tid] = b2;
                if (has_tail) stg[tid + 1024u] = tb2;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid >= 512u) accum_sq4(rsq_acc, stg[tid - 512u]);
                if (tid < 768u) accum_sq4(rsq_acc, stg[tid + 512u]);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                stg[tid] = b3;
                if (has_tail) stg[tid + 1024u] = tb3;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid >= 768u) accum_sq4(rsq_acc, stg[tid - 768u]);
                accum_sq4(rsq_acc, stg[tid + 256u]);

                rsq_acc = simd_sum(rsq_acc);
                if (lane == 0u) rsq_sums[r_i][group] = rsq_acc;
            }
        }

        {
            #pragma clang fp reassociate(off)
            const uint cg = tid >> 8;
            const uint sub_lid = tid & 255u;
            const uint sub_sg = sub_lid >> 5;
            const uint c0 = cg * 6u;

            float acc[4][6];
            #pragma unroll
            for (uint r_i = 0u; r_i < 4u; ++r_i) {
                #pragma unroll
                for (uint c_i = 0u; c_i < 6u; ++c_i) acc[r_i][c_i] = 0.0f;
            }

            if (rows == 4u) {
                for (uint k = sub_lid; k < k4; k += 256u) {
                    float4 w[6];
                    #pragma unroll
                    for (uint c_i = 0u; c_i < 6u; ++c_i) w[c_i] = float4(fn4[size_t(c0 + c_i) * k4 + k]);
                    #pragma unroll
                    for (uint r_i = 0u; r_i < 4u; ++r_i) {
                        const float4 xv = float4(x4[size_t(r_i) * k4 + k]);
                        #pragma unroll
                        for (uint c_i = 0u; c_i < 6u; ++c_i) {
                            acc[r_i][c_i] += w[c_i].x * xv.x;
                            acc[r_i][c_i] += w[c_i].y * xv.y;
                            acc[r_i][c_i] += w[c_i].z * xv.z;
                            acc[r_i][c_i] += w[c_i].w * xv.w;
                        }
                    }
                }
            } else {
                for (uint k = sub_lid; k < k4; k += 256u) {
                    float4 w[6];
                    #pragma unroll
                    for (uint c_i = 0u; c_i < 6u; ++c_i) w[c_i] = float4(fn4[size_t(c0 + c_i) * k4 + k]);
                    for (uint r_i = 0u; r_i < rows; ++r_i) {
                        const float4 xv = float4(x4[size_t(r_i) * k4 + k]);
                        #pragma unroll
                        for (uint c_i = 0u; c_i < 6u; ++c_i) {
                            acc[r_i][c_i] += w[c_i].x * xv.x;
                            acc[r_i][c_i] += w[c_i].y * xv.y;
                            acc[r_i][c_i] += w[c_i].z * xv.z;
                            acc[r_i][c_i] += w[c_i].w * xv.w;
                        }
                    }
                }
            }

            for (uint r_i = 0u; r_i < rows; ++r_i) {
                #pragma unroll
                for (uint c_i = 0u; c_i < 6u; ++c_i) {
                    float rr = acc[r_i][c_i];
                    for (ushort sn = 16; sn >= 1; sn >>= 1) rr += simd_shuffle_down(rr, sn);
                    if (lane == 0u) partial[r_i][c0 + c_i][sub_sg] = rr;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (group < rows) {
                #pragma clang fp reassociate(off) contract(off)
                const float total = simd_sum(rsq_sums[group][lane]);
                if (lane == 0u) {
                    rsqrt_tg[group] = metal::precise::rsqrt(total * (1.0f / float(K_DIM)) + norm_eps);
                }
                if (lane < 24u) {
                    float tot = partial[group][lane][0];
                    for (uint s = 1u; s < 8u; ++s) tot += partial[group][lane][s];
                    proj_tg[group][lane] = tot;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (group < rows && lane < 16u) {
            #pragma clang fp reassociate(off) contract(off)
            const uint t = t0 + group;
            const ushort l = lane;
            const threadgroup float* m = proj_tg[group];
            const float rs = rsqrt_tg[group];
            const float eps = hc_eps;
            const ushort row = l / 4u;
            const ushort col = l % 4u;
            const ushort row_start = row * 4u;

            if (l < 4u) {
                const float vp = (m[l] * rs) * hc_scale[0] + hc_base[l];
                pre_out[size_t(t) * 4u + l] = (1.0f / (1.0f + exp(-vp))) + eps;
                const float vq = (m[l + 4u] * rs) * hc_scale[1] + hc_base[l + 4u];
                post_out[size_t(t) * 4u + l] = 2.0f * (1.0f / (1.0f + exp(-vq)));
            }

            const ushort idx = l + 8u;
            float v = (m[idx] * rs) * hc_scale[2] + hc_base[idx];
            float rmax = simd_shuffle(v, row_start);
            rmax = max(rmax, simd_shuffle(v, row_start + 1u));
            rmax = max(rmax, simd_shuffle(v, row_start + 2u));
            rmax = max(rmax, simd_shuffle(v, row_start + 3u));
            v = exp(v - rmax);
            v = v / sinkhorn_sum4_mhc(v, row_start, 1u) + eps;
            v /= sinkhorn_sum4_mhc(v, col, 4u) + eps;
            for (int it = 1; it < ITERS; ++it) {
                v /= sinkhorn_sum4_mhc(v, row_start, 1u) + eps;
                v /= sinkhorn_sum4_mhc(v, col, 4u) + eps;
            }
            comb_out[size_t(t) * 16u + l] = v;
        }
        )metal",
        hc_mhc_rsq_header);

    const uint32_t num_rt = static_cast<uint32_t>((n + 3) / 4);
    return kernel({h_bf, fn_f32, sc_f32, bs_f32, pre_c, weight_c,
                   Array(n, mx::int32), Array(norm_eps, mx::float32), Array(hc_eps, mx::float32)},
                  {{n, 4}, {n, 4}, {n, 4, 4}, {n, 5120}},
                  {mx::float32, mx::float32, mx::float32, mx::bfloat16},
                  {1024u, num_rt, 1u}, {1024u, 1u, 1u},
                  {{"ITERS", sinkhorn_iters}, {"BF16_W", bf16_w}},
                  std::nullopt, false, {});
}

// Prefill (N > 16) single-dispatch fused attention-to-FFN boundary kernel:
// fuses hc_post (writes h_mid) + hc_pre_norm + exact register RMS + L1/L2-hot 4x6 projection + Sinkhorn.
inline std::vector<Array> hc_post_pre_mixes_prefill_gpu(const Array& x_bf,
                                                        const Array& residual_bf,
                                                        const Array& post_f32,
                                                        const Array& comb_f32,
                                                        const Array& fn_f32,
                                                        const Array& sc_f32,
                                                        const Array& bs_f32,
                                                        const Array& pre_c,
                                                        const Array& weight_c,
                                                        int n,
                                                        float norm_eps,
                                                        float hc_eps,
                                                        int sinkhorn_iters) {
    const bool bf16_w = weight_c.dtype() == mx::bfloat16;
    static const auto kernel = vf::metal_kernel(
        "vf_dsv41_hc_post_pre_mixes_prefill",
        {"x", "residual", "post", "comb", "hc_fn", "hc_scale", "hc_base", "pre_in", "weight",
         "n_tokens", "norm_eps", "hc_eps"},
        {"h_mid", "pre_out", "post_out", "comb_out", "x_out"},
        R"metal(
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint group = simdgroup_index_in_threadgroup;
        const uint rt = threadgroup_position_in_grid.y;

        const uint n = uint(n_tokens);
        const uint t0 = rt * 4u;
        if (t0 >= n) return;
        const uint rows = min(4u, n - t0);

        constexpr uint DIM = 5120u;
        constexpr uint DIM4 = 1280u;
        constexpr uint K_DIM = 20480u;
        constexpr uint k4 = 5120u;
        const bool has_tail = tid < 256u;

        const device packed_float4* fn4 = (const device packed_float4*)hc_fn;
        device packed_bfloat4* mid_base = (device packed_bfloat4*)h_mid + size_t(t0) * k4;

        threadgroup bfloat4 stg[1280];
        threadgroup float pn_sums[32];
        threadgroup float pn_inv_rms;
        threadgroup float rsq_sums[4][32];
        threadgroup float rsqrt_tg[4];
        threadgroup float proj_tg[4][24];
        threadgroup float partial[4][24][8];

        {
            #pragma clang fp reassociate(off) contract(off)
            float4 w0, wt;
            if (BF16_W) {
                const device packed_bfloat4* w4 = (const device packed_bfloat4*)weight;
                w0 = float4(w4[tid]);
                if (has_tail) wt = float4(w4[tid + 1024u]);
            } else {
                const uint col = tid * 4u;
                w0 = float4(float(weight[col + 0u]), float(weight[col + 1u]),
                            float(weight[col + 2u]), float(weight[col + 3u]));
                if (has_tail) {
                    const uint tcol = (tid + 1024u) * 4u;
                    wt = float4(float(weight[tcol + 0u]), float(weight[tcol + 1u]),
                                float(weight[tcol + 2u]), float(weight[tcol + 3u]));
                }
            }

            for (uint r_i = 0u; r_i < rows; ++r_i) {
                const size_t row = size_t(t0 + r_i);
                const device packed_bfloat4* x4 = (const device packed_bfloat4*)x + row * DIM4;
                const device packed_bfloat4* r4 = (const device packed_bfloat4*)residual + row * 4u * DIM4;
                device packed_bfloat4* mid4 = mid_base + size_t(r_i) * k4;

                const float post0 = post[row * 4u + 0u];
                const float post1 = post[row * 4u + 1u];
                const float post2 = post[row * 4u + 2u];
                const float post3 = post[row * 4u + 3u];
                const size_t cb = row * 16u;

                bfloat4 b0, b1, b2, b3;
                bfloat4 tb0 = bfloat4(bfloat(0.0f));
                bfloat4 tb1 = bfloat4(bfloat(0.0f));
                bfloat4 tb2 = bfloat4(bfloat(0.0f));
                bfloat4 tb3 = bfloat4(bfloat(0.0f));

                {
                    const float4 xv = float4(x4[tid]);
                    const float4 r0 = float4(r4[0u * DIM4 + tid]);
                    const float4 r1 = float4(r4[1u * DIM4 + tid]);
                    const float4 r2 = float4(r4[2u * DIM4 + tid]);
                    const float4 r3 = float4(r4[3u * DIM4 + tid]);

                    float4 a0 = 0.0f;
                    a0 += comb[cb + 0u] * r0;
                    a0 += comb[cb + 4u] * r1;
                    a0 += comb[cb + 8u] * r2;
                    a0 += comb[cb + 12u] * r3;
                    b0 = bfloat4(post0 * xv + a0);

                    float4 a1 = 0.0f;
                    a1 += comb[cb + 1u] * r0;
                    a1 += comb[cb + 5u] * r1;
                    a1 += comb[cb + 9u] * r2;
                    a1 += comb[cb + 13u] * r3;
                    b1 = bfloat4(post1 * xv + a1);

                    float4 a2 = 0.0f;
                    a2 += comb[cb + 2u] * r0;
                    a2 += comb[cb + 6u] * r1;
                    a2 += comb[cb + 10u] * r2;
                    a2 += comb[cb + 14u] * r3;
                    b2 = bfloat4(post2 * xv + a2);

                    float4 a3 = 0.0f;
                    a3 += comb[cb + 3u] * r0;
                    a3 += comb[cb + 7u] * r1;
                    a3 += comb[cb + 11u] * r2;
                    a3 += comb[cb + 15u] * r3;
                    b3 = bfloat4(post3 * xv + a3);

                    mid4[0u * DIM4 + tid] = packed_bfloat4(b0);
                    mid4[1u * DIM4 + tid] = packed_bfloat4(b1);
                    mid4[2u * DIM4 + tid] = packed_bfloat4(b2);
                    mid4[3u * DIM4 + tid] = packed_bfloat4(b3);
                }

                if (has_tail) {
                    const uint tcol4 = tid + 1024u;
                    const float4 xv = float4(x4[tcol4]);
                    const float4 r0 = float4(r4[0u * DIM4 + tcol4]);
                    const float4 r1 = float4(r4[1u * DIM4 + tcol4]);
                    const float4 r2 = float4(r4[2u * DIM4 + tcol4]);
                    const float4 r3 = float4(r4[3u * DIM4 + tcol4]);

                    float4 a0 = 0.0f;
                    a0 += comb[cb + 0u] * r0;
                    a0 += comb[cb + 4u] * r1;
                    a0 += comb[cb + 8u] * r2;
                    a0 += comb[cb + 12u] * r3;
                    tb0 = bfloat4(post0 * xv + a0);

                    float4 a1 = 0.0f;
                    a1 += comb[cb + 1u] * r0;
                    a1 += comb[cb + 5u] * r1;
                    a1 += comb[cb + 9u] * r2;
                    a1 += comb[cb + 13u] * r3;
                    tb1 = bfloat4(post1 * xv + a1);

                    float4 a2 = 0.0f;
                    a2 += comb[cb + 2u] * r0;
                    a2 += comb[cb + 6u] * r1;
                    a2 += comb[cb + 10u] * r2;
                    a2 += comb[cb + 14u] * r3;
                    tb2 = bfloat4(post2 * xv + a2);

                    float4 a3 = 0.0f;
                    a3 += comb[cb + 3u] * r0;
                    a3 += comb[cb + 7u] * r1;
                    a3 += comb[cb + 11u] * r2;
                    a3 += comb[cb + 15u] * r3;
                    tb3 = bfloat4(post3 * xv + a3);

                    mid4[0u * DIM4 + tcol4] = packed_bfloat4(tb0);
                    mid4[1u * DIM4 + tcol4] = packed_bfloat4(tb1);
                    mid4[2u * DIM4 + tcol4] = packed_bfloat4(tb2);
                    mid4[3u * DIM4 + tcol4] = packed_bfloat4(tb3);
                }

                const float p0 = float(pre_in[row * 4u + 0u]);
                const float p1 = float(pre_in[row * 4u + 1u]);
                const float p2 = float(pre_in[row * 4u + 2u]);
                const float p3 = float(pre_in[row * 4u + 3u]);

                float4 m = float4(0.0f);
                m += p0 * float4(b0);
                m += p1 * float4(b1);
                m += p2 * float4(b2);
                m += p3 * float4(b3);
                const float4 val = float4(bfloat4(m));

                float sum = 0.0f;
                sum += val.x * val.x;
                sum += val.y * val.y;
                sum += val.z * val.z;
                sum += val.w * val.w;

                float4 tval = float4(0.0f);
                if (has_tail) {
                    float4 mt = float4(0.0f);
                    mt += p0 * float4(tb0);
                    mt += p1 * float4(tb1);
                    mt += p2 * float4(tb2);
                    mt += p3 * float4(tb3);
                    tval = float4(bfloat4(mt));
                    sum += tval.x * tval.x;
                    sum += tval.y * tval.y;
                    sum += tval.z * tval.z;
                    sum += tval.w * tval.w;
                }

                const float gsum = simd_sum(sum);
                if (lane == 0u) pn_sums[group] = gsum;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (group == 0u) {
                    const float rsum = simd_sum(pn_sums[lane]);
                    if (lane == 0u) {
                        pn_inv_rms = metal::precise::rsqrt(rsum * (1.0f / float(DIM)) + norm_eps);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                device packed_bfloat4* out4 = (device packed_bfloat4*)x_out + row * DIM4;
                out4[tid] = packed_bfloat4(bfloat4((val * pn_inv_rms) * w0));
                if (has_tail) {
                    out4[tid + 1024u] = packed_bfloat4(bfloat4((tval * pn_inv_rms) * wt));
                }

                float rsq_acc = 0.0f;
                accum_sq4(rsq_acc, b0);
                if (has_tail) accum_sq4(rsq_acc, tb0);

                stg[tid] = b1;
                if (has_tail) stg[tid + 1024u] = tb1;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid >= 256u) accum_sq4(rsq_acc, stg[tid - 256u]);
                if (tid < 512u) accum_sq4(rsq_acc, stg[tid + 768u]);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                stg[tid] = b2;
                if (has_tail) stg[tid + 1024u] = tb2;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid >= 512u) accum_sq4(rsq_acc, stg[tid - 512u]);
                if (tid < 768u) accum_sq4(rsq_acc, stg[tid + 512u]);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                stg[tid] = b3;
                if (has_tail) stg[tid + 1024u] = tb3;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid >= 768u) accum_sq4(rsq_acc, stg[tid - 768u]);
                accum_sq4(rsq_acc, stg[tid + 256u]);

                rsq_acc = simd_sum(rsq_acc);
                if (lane == 0u) rsq_sums[r_i][group] = rsq_acc;
            }
        }

        // Ensure h_mid stores from all threads in this TG are visible before L1/L2-hot projection reads.
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        {
            #pragma clang fp reassociate(off)
            const uint cg = tid >> 8;
            const uint sub_lid = tid & 255u;
            const uint sub_sg = sub_lid >> 5;
            const uint c0 = cg * 6u;

            float acc[4][6];
            #pragma unroll
            for (uint r_i = 0u; r_i < 4u; ++r_i) {
                #pragma unroll
                for (uint c_i = 0u; c_i < 6u; ++c_i) acc[r_i][c_i] = 0.0f;
            }

            if (rows == 4u) {
                for (uint k = sub_lid; k < k4; k += 256u) {
                    float4 w[6];
                    #pragma unroll
                    for (uint c_i = 0u; c_i < 6u; ++c_i) w[c_i] = float4(fn4[size_t(c0 + c_i) * k4 + k]);
                    #pragma unroll
                    for (uint r_i = 0u; r_i < 4u; ++r_i) {
                        const float4 xv = float4(mid_base[size_t(r_i) * k4 + k]);
                        #pragma unroll
                        for (uint c_i = 0u; c_i < 6u; ++c_i) {
                            acc[r_i][c_i] += w[c_i].x * xv.x;
                            acc[r_i][c_i] += w[c_i].y * xv.y;
                            acc[r_i][c_i] += w[c_i].z * xv.z;
                            acc[r_i][c_i] += w[c_i].w * xv.w;
                        }
                    }
                }
            } else {
                for (uint k = sub_lid; k < k4; k += 256u) {
                    float4 w[6];
                    #pragma unroll
                    for (uint c_i = 0u; c_i < 6u; ++c_i) w[c_i] = float4(fn4[size_t(c0 + c_i) * k4 + k]);
                    for (uint r_i = 0u; r_i < rows; ++r_i) {
                        const float4 xv = float4(mid_base[size_t(r_i) * k4 + k]);
                        #pragma unroll
                        for (uint c_i = 0u; c_i < 6u; ++c_i) {
                            acc[r_i][c_i] += w[c_i].x * xv.x;
                            acc[r_i][c_i] += w[c_i].y * xv.y;
                            acc[r_i][c_i] += w[c_i].z * xv.z;
                            acc[r_i][c_i] += w[c_i].w * xv.w;
                        }
                    }
                }
            }

            for (uint r_i = 0u; r_i < rows; ++r_i) {
                #pragma unroll
                for (uint c_i = 0u; c_i < 6u; ++c_i) {
                    float rr = acc[r_i][c_i];
                    for (ushort sn = 16; sn >= 1; sn >>= 1) rr += simd_shuffle_down(rr, sn);
                    if (lane == 0u) partial[r_i][c0 + c_i][sub_sg] = rr;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (group < rows) {
                #pragma clang fp reassociate(off) contract(off)
                const float total = simd_sum(rsq_sums[group][lane]);
                if (lane == 0u) {
                    rsqrt_tg[group] = metal::precise::rsqrt(total * (1.0f / float(K_DIM)) + norm_eps);
                }
                if (lane < 24u) {
                    float tot = partial[group][lane][0];
                    for (uint s = 1u; s < 8u; ++s) tot += partial[group][lane][s];
                    proj_tg[group][lane] = tot;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (group < rows && lane < 16u) {
            #pragma clang fp reassociate(off) contract(off)
            const uint t = t0 + group;
            const ushort l = lane;
            const threadgroup float* m = proj_tg[group];
            const float rs = rsqrt_tg[group];
            const float eps = hc_eps;
            const ushort row = l / 4u;
            const ushort col = l % 4u;
            const ushort row_start = row * 4u;

            if (l < 4u) {
                const float vp = (m[l] * rs) * hc_scale[0] + hc_base[l];
                pre_out[size_t(t) * 4u + l] = (1.0f / (1.0f + exp(-vp))) + eps;
                const float vq = (m[l + 4u] * rs) * hc_scale[1] + hc_base[l + 4u];
                post_out[size_t(t) * 4u + l] = 2.0f * (1.0f / (1.0f + exp(-vq)));
            }

            const ushort idx = l + 8u;
            float v = (m[idx] * rs) * hc_scale[2] + hc_base[idx];
            float rmax = simd_shuffle(v, row_start);
            rmax = max(rmax, simd_shuffle(v, row_start + 1u));
            rmax = max(rmax, simd_shuffle(v, row_start + 2u));
            rmax = max(rmax, simd_shuffle(v, row_start + 3u));
            v = exp(v - rmax);
            v = v / sinkhorn_sum4_mhc(v, row_start, 1u) + eps;
            v /= sinkhorn_sum4_mhc(v, col, 4u) + eps;
            for (int it = 1; it < ITERS; ++it) {
                v /= sinkhorn_sum4_mhc(v, row_start, 1u) + eps;
                v /= sinkhorn_sum4_mhc(v, col, 4u) + eps;
            }
            comb_out[size_t(t) * 16u + l] = v;
        }
        )metal",
        hc_mhc_rsq_header);

    const uint32_t num_rt = static_cast<uint32_t>((n + 3) / 4);
    return kernel({x_bf, residual_bf, post_f32, comb_f32, fn_f32, sc_f32, bs_f32, pre_c, weight_c,
                   Array(n, mx::int32), Array(norm_eps, mx::float32), Array(hc_eps, mx::float32)},
                  {{n, 4, 5120}, {n, 4}, {n, 4}, {n, 4, 4}, {n, 5120}},
                  {mx::bfloat16, mx::float32, mx::float32, mx::float32, mx::bfloat16},
                  {1024u, num_rt, 1u}, {1024u, 1u, 1u},
                  {{"ITERS", sinkhorn_iters}, {"BF16_W", bf16_w}},
                  std::nullopt, false, {});
}

inline thread_local uint64_t hc_chain_calls = 0;

// Set VESPERFORGE_DSV41_HC_CHAIN=0 to disable cross-layer FFN-to-attention mHC prefill chaining.
inline bool hc_chain_requested() {
    const auto* setting = std::getenv("VESPERFORGE_DSV41_HC_CHAIN");
    return !setting || std::string_view(setting) != "0";
}

}  // namespace detail

}  // namespace vf::dsv41
