// SPDX-License-Identifier: Apache-2.0
// Adapted from oMLX v0.8.4 (bc55984ab090682c2ea90876f5e64afe5cfd67a4)
// qwen4_exp/qsa_nax.py (SHA-256 a9329b45bcff249297c902b83c919488aeda4a820125ce983bae99d1373b8857)
// for non-NAX simdgroup_matrix<float, 8, 8>.
// Reduction order differs from upstream: four 64-dim simdgroups accumulate
// partial QK scores in fixed 0..3 order before the FP32 online softmax and PV pass.
#pragma once

namespace vf::omlx_qsa {
inline constexpr auto simdgroup_header = R"metal(
#include <metal_simdgroup_matrix>
using namespace metal;
)metal";
inline constexpr auto simdgroup_source = R"metal(
    // Pure simdgroup_matrix<float, 8, 8> indexed sparse GQA kernel for Apple GPUs without NAX.
    // Each threadgroup computes one query token and up to 8 query heads of one K/V head
    // using 4 simdgroups (128 threads, each owning 64 head dims) and 32-key steps.
    constexpr int D = 256;
    constexpr int SG = 4;
    constexpr int D_SG = D / SG;
    constexpr int D_TILES = D_SG / 8;
    constexpr int SB = 8;
    constexpr int BK = SB * 4;
    constexpr int N_TILES = BK / 8;
    constexpr int KV_PAD = D_SG + 8;

    const int tq = int(threadgroup_position_in_grid.x);
    const int kvh = int(threadgroup_position_in_grid.y);
    const int h_tile = int(threadgroup_position_in_grid.z) * 8;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int fr = int(((lane >> 2) & 4) + ((lane >> 1) & 3));
    const int fc = int((((lane >> 2) & 2) | (lane & 1)) * 2);

    const int q_offset = params[0];
    const int kL = params[1];
    const float scale2 = scale[0] * 1.44269504089f;
    const int p = q_offset + tq;
    const int max_kv_row = min(p, kL - 1);
    const int complete = (p + 1) >> 2;
    const int nsel = min(TOPK, complete);
    const int ntail = p + 1 - (complete << 2);
    const int U = nsel + (ntail > 0 ? 1 : 0);
    const int nsteps = (U + SB - 1) / SB;

    const int d_base = int(sg) * D_SG;
    const int64_t sq_head = q_strides[1];
    const int64_t sq_row = q_strides[2];
    const int64_t sk_row = k_strides[2];
    const int64_t sv_row = v_strides[2];
    const device T* k_head = (const device T*)k + kvh * k_strides[1] + d_base;
    const device T* v_head = (const device T*)v + kvh * v_strides[1] + d_base;
    const device int* blk = sel + size_t(tq) * (TOPK + PAGED);

    alignas(16) threadgroup T q_smem[SG][8][KV_PAD];
    alignas(16) threadgroup T kv_smem[SG][BK][KV_PAD];
    threadgroup float s_xchg[SG][8][BK];

    constexpr int VEC_PER_ROW = D_SG / 8;
    for (int idx = int(lane); idx < 8 * VEC_PER_ROW; idx += 32) {
        const int r = idx / VEC_PER_ROW;
        const int vcol = (idx % VEC_PER_ROW) * 8;
        const int h_local = h_tile + r;
        if (h_local < GQA) {
            const int h_idx = kvh * GQA + h_local;
            const device uint4* src = reinterpret_cast<const device uint4*>(
                (const device T*)q + int64_t(h_idx) * sq_head + int64_t(tq) * sq_row + d_base + vcol);
            *reinterpret_cast<threadgroup uint4*>(&q_smem[sg][r][vcol]) = *src;
        } else {
            *reinterpret_cast<threadgroup uint4*>(&q_smem[sg][r][vcol]) = uint4(0);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<float, 8, 8> O[D_TILES];
    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) O[dt] = simdgroup_matrix<float, 8, 8>(0.0f);
    float max_s = -INFINITY;
    float sum_s = 0.0f;

    auto blk_at = [&](int u) -> int { return u < nsel ? blk[u] : (PAGED ? blk[TOPK] : complete); };

    for (int step = 0; step < nsteps; ++step) {
        const int u0 = step * SB;
        int b_ids[SB];
        int vis_toks = 0;
        #pragma unroll
        for (int b = 0; b < SB; ++b) {
            const int u = u0 + b;
            b_ids[b] = u < U ? blk_at(u) : (PAGED ? blk[nsel ? 0 : TOPK] : 0);
            vis_toks += (u < nsel ? 4 : (u < U ? ntail : 0));
        }

        auto kv_row = [&](int tok) -> int {
            const int offset = tok & 3;
            const int within = PAGED && u0 + (tok >> 2) >= nsel
                ? (u0 + (tok >> 2) == nsel && ntail > 0 ? min(offset, ntail - 1) : 0) : offset;
            return clamp(b_ids[tok >> 2] * 4 + within, 0, PAGED ? kL - 1 : max_kv_row);
        };

        constexpr int TOTAL_VECS = BK * VEC_PER_ROW;
        for (int idx = int(lane); idx < TOTAL_VECS; idx += 32) {
            const int tok = idx / VEC_PER_ROW;
            const int vcol = (idx % VEC_PER_ROW) * 8;
            const int krow = kv_row(tok);
            const device uint4* src = reinterpret_cast<const device uint4*>(k_head + int64_t(krow) * sk_row + vcol);
            *reinterpret_cast<threadgroup uint4*>(&kv_smem[sg][tok][vcol]) = *src;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> Sm[N_TILES];
        #pragma unroll
        for (int n = 0; n < N_TILES; ++n) Sm[n] = simdgroup_matrix<float, 8, 8>(0.0f);

        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            simdgroup_matrix<float, 8, 8> qm;
            const vec<T, 2> qv = *reinterpret_cast<const threadgroup vec<T, 2>*>(&q_smem[sg][fr][dt * 8 + fc]);
            reinterpret_cast<thread float2&>(qm.thread_elements()) = float2(float(qv[0]), float(qv[1]));
            #pragma unroll
            for (int n = 0; n < N_TILES; ++n) {
                simdgroup_matrix<float, 8, 8> kt;
                const float k0 = float(kv_smem[sg][n * 8 + fc][dt * 8 + fr]);
                const float k1 = float(kv_smem[sg][n * 8 + fc + 1][dt * 8 + fr]);
                reinterpret_cast<thread float2&>(kt.thread_elements()) = float2(k0, k1);
                simdgroup_multiply_accumulate(Sm[n], qm, kt, Sm[n]);
            }
        }
        #pragma unroll
        for (int n = 0; n < N_TILES; ++n) {
            const float2 v = reinterpret_cast<thread float2&>(Sm[n].thread_elements());
            s_xchg[sg][fr][n * 8 + fc] = v[0];
            s_xchg[sg][fr][n * 8 + fc + 1] = v[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float2 sv[N_TILES];
        float m_cur = max_s;
        #pragma unroll
        for (int n = 0; n < N_TILES; ++n) {
            float acc0 = s_xchg[0][fr][n * 8 + fc];
            float acc1 = s_xchg[0][fr][n * 8 + fc + 1];
            #pragma unroll
            for (int g = 1; g < SG; ++g) {
                acc0 += s_xchg[g][fr][n * 8 + fc];
                acc1 += s_xchg[g][fr][n * 8 + fc + 1];
            }
            const int c0 = n * 8 + fc;
            const int c1 = c0 + 1;
            sv[n] = float2(c0 < vis_toks ? acc0 * scale2 : -INFINITY,
                           c1 < vis_toks ? acc1 * scale2 : -INFINITY);
            m_cur = max(m_cur, max(sv[n][0], sv[n][1]));
        }
        m_cur = max(m_cur, simd_shuffle_xor(m_cur, 1));
        m_cur = max(m_cur, simd_shuffle_xor(m_cur, 8));
        const float alpha = (max_s == -INFINITY) ? 0.0f : metal::precise::exp2(max_s - m_cur);
        max_s = m_cur;

        simdgroup_matrix<float, 8, 8> P[N_TILES];
        float l_step = 0.0f;
        #pragma unroll
        for (int n = 0; n < N_TILES; ++n) {
            const float p0 = metal::precise::exp2(sv[n][0] - m_cur);
            const float p1 = metal::precise::exp2(sv[n][1] - m_cur);
            reinterpret_cast<thread float2&>(P[n].thread_elements()) = float2(p0, p1);
            l_step += p0 + p1;
        }
        l_step += simd_shuffle_xor(l_step, 1);
        l_step += simd_shuffle_xor(l_step, 8);
        sum_s = sum_s * alpha + l_step;

        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            reinterpret_cast<thread float2&>(O[dt].thread_elements()) *= alpha;
        }

        for (int idx = int(lane); idx < TOTAL_VECS; idx += 32) {
            const int tok = idx / VEC_PER_ROW;
            const int vcol = (idx % VEC_PER_ROW) * 8;
            const int vrow = kv_row(tok);
            const device uint4* src = reinterpret_cast<const device uint4*>(v_head + int64_t(vrow) * sv_row + vcol);
            *reinterpret_cast<threadgroup uint4*>(&kv_smem[sg][tok][vcol]) = *src;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int n = 0; n < N_TILES; ++n) {
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                const vec<T, 2> vv = *reinterpret_cast<const threadgroup vec<T, 2>*>(&kv_smem[sg][n * 8 + fr][dt * 8 + fc]);
                simdgroup_matrix<float, 8, 8> vm;
                reinterpret_cast<thread float2&>(vm.thread_elements()) = float2(float(vv[0]), float(vv[1]));
                simdgroup_multiply_accumulate(O[dt], P[n], vm, O[dt]);
            }
        }
        if (step + 1 < nsteps) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const int h_local = h_tile + fr;
    if (h_local < GQA) {
        const int h_idx = kvh * GQA + h_local;
        const float inv_l = 1.0f / sum_s;
        device T* op = (device T*)out + (int64_t(tq) * HEADS + h_idx) * D + d_base;
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            const float2 ov = reinterpret_cast<thread float2&>(O[dt].thread_elements()) * inv_l;
            op[dt * 8 + fc] = T(ov[0]);
            op[dt * 8 + fc + 1] = T(ov[1]);
        }
    }
)metal";
} // namespace vf::omlx_qsa
