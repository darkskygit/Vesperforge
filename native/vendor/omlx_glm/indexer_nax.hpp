// SPDX-License-Identifier: Apache-2.0
#pragma once

// From the installed oMLX glm_moe_dsa/indexer_nax.py.
// Keep GLM's FP32 dot and head accumulation. Store FP32 negative scores for top-k selection.
// Upstream source SHA-256: 5b5a45321b509485a4ccd00632eabb5fc73e2eb7cc57bca6001829d09f4698b6
// Adaptation: both kernels write FP32 negative scores instead of truncating the FP32 accumulator
// to BF16, and `indexer_nax_score_staged` stages each 64x128 BF16 pool-key tile once in padded
// threadgroup memory across all 32 heads while keeping upstream coordinate mapping, cooperative
// matmul and reduction order bit for bit.

namespace vf::omlx_glm {
inline constexpr auto indexer_nax_header = R"metal(
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
)metal";
inline constexpr auto indexer_nax_score = R"metal(
    constexpr int D = 128;
    const int S = params[0];
    const int P = params[1];
    const int before = params[2];
    const int pool_len = params[3];
    const int ratio = params[4];
    const int H = params[5];
    const int q_row_stride = H * D;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int sm = int(threadgroup_position_in_grid.y) * (32 * WM) + int(sg / WN) * 32;
    const int sn = int(threadgroup_position_in_grid.x) * (32 * WN) + int(sg % WN) * 32;

    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);

    // Every score of the block is masked when its first pooled key is not
    // yet complete for the block's last query row.
    const int s_last = min(sm + 31, S - 1);
    const bool live = sm < S && sn < P && sn < pool_len &&
        (sn + 1) * ratio - 1 <= before + s_last;

    float acc[2][16];
    for (short a = 0; a < 2; ++a) {
        for (short e = 0; e < 16; ++e) {
            acc[a][e] = 0.0f;
        }
    }

    int qrow[2][2];
    for (short tm = 0; tm < 2; ++tm) {
        for (short i = 0; i < 2; ++i) {
            qrow[tm][i] = min(sm + tm * 16 + fm + i * 8, S - 1);
        }
    }

    if (live) {
        constexpr auto desc = matmul2d_descriptor(
            16, 32, 16, false, true, true,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> op;

        int krow[2][2];
        for (short tn = 0; tn < 2; ++tn) {
            for (short i = 0; i < 2; ++i) {
                krow[tn][i] = min(sn + tn * 16 + fm + i * 8, P - 1);
            }
        }
        const device T* kbase[2][2];
        for (short tn = 0; tn < 2; ++tn) {
            for (short i = 0; i < 2; ++i) {
                kbase[tn][i] = k + ulong(krow[tn][i]) * D + fn;
            }
        }

        for (int h = 0; h < H; ++h) {
            auto ct_a0 = op.template get_left_input_cooperative_tensor<T, T, float>();
            auto ct_a1 = op.template get_left_input_cooperative_tensor<T, T, float>();
            auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>();
            auto c0 = op.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(ct_a0)>,
                metal::remove_addrspace_t<decltype(ct_b)>, float>();
            auto c1 = op.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(ct_a0)>,
                metal::remove_addrspace_t<decltype(ct_b)>, float>();
            for (short e = 0; e < 16; ++e) {
                c0[e] = 0.0f;
                c1[e] = 0.0f;
            }
            const device T* a00 = q + ulong(qrow[0][0]) * q_row_stride + h * D + fn;
            const device T* a01 = q + ulong(qrow[0][1]) * q_row_stride + h * D + fn;
            const device T* a10 = q + ulong(qrow[1][0]) * q_row_stride + h * D + fn;
            const device T* a11 = q + ulong(qrow[1][1]) * q_row_stride + h * D + fn;
            for (short kk = 0; kk < D; kk += 16) {
                for (short j = 0; j < 4; ++j) {
                    ct_a0[j] = a00[kk + j];
                    ct_a0[4 + j] = a01[kk + j];
                    ct_a1[j] = a10[kk + j];
                    ct_a1[4 + j] = a11[kk + j];
                }
                for (short tn = 0; tn < 2; ++tn) {
                    for (short i = 0; i < 2; ++i) {
                        for (short j = 0; j < 4; ++j) {
                            ct_b[tn * 8 + i * 4 + j] = kbase[tn][i][kk + j];
                        }
                    }
                }
                op.run(ct_a0, ct_b, c0);
                op.run(ct_a1, ct_b, c1);
            }
            // relu * head weight in fp32, heads accumulated in order.
            for (short i = 0; i < 2; ++i) {
                const float w0 = float(w[ulong(qrow[0][i]) * H + h]);
                const float w1 = float(w[ulong(qrow[1][i]) * H + h]);
                for (short tn = 0; tn < 2; ++tn) {
                    for (short j = 0; j < 4; ++j) {
                        const short e = tn * 8 + i * 4 + j;
                        const float s0 = float(c0[e]);
                        const float s1 = float(c1[e]);
                        const float p0 = max(s0, 0.0f) * w0;
                        const float p1 = max(s1, 0.0f) * w1;
                        acc[0][e] += p0;
                        acc[1][e] += p1;
                    }
                }
            }
        }
    }

    const float masked = INFINITY;
    for (short tm = 0; tm < 2; ++tm) {
        for (short i = 0; i < 2; ++i) {
            const int s = sm + tm * 16 + fm + i * 8;
            if (s >= S) {
                continue;
            }
            for (short tn = 0; tn < 2; ++tn) {
                for (short j = 0; j < 4; ++j) {
                    const int p = sn + tn * 16 + fn + j;
                    if (p >= P) {
                        continue;
                    }
                    const bool valid = p < pool_len && (p + 1) * ratio - 1 <= before + s;
                    const float value = acc[tm][tn * 8 + i * 4 + j];
                    // MLX argpartition takes the lowest ranks. Store the negated FP32 score once.
                    out[ulong(s) * P + p] = valid ? -value : masked;
                }
            }
        }
    }
)metal";

inline constexpr auto indexer_nax_score_staged = R"metal(
    constexpr int D = 128;
    constexpr int KPAD = 136;
    const int S = params[0];
    const int P = params[1];
    const int before = params[2];
    const int pool_len = params[3];
    const int ratio = params[4];
    const int H = params[5];
    const int q_row_stride = H * D;
    const uint tid = thread_position_in_threadgroup.x;
    const uint threads = threads_per_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int sm0 = int(threadgroup_position_in_grid.y) * (32 * WM);
    const int sn0 = int(threadgroup_position_in_grid.x) * (32 * WN);
    const int sm = sm0 + int(sg / WN) * 32;
    const int sn = sn0 + int(sg % WN) * 32;

    // Stage the pool-key tile once per threadgroup across all 32 heads.
    threadgroup T k_shared[32 * WN * KPAD];
    for (uint idx = tid; idx < uint(32 * WN * (D / 4)); idx += threads) {
        const int lp = int(idx / (D / 4));
        const int kd = int(idx % (D / 4)) * 4;
        const int gp = min(sn0 + lp, P - 1);
        *(threadgroup vec<T, 4>*)(&k_shared[lp * KPAD + kd]) =
            *(const device vec<T, 4>*)(k + ulong(gp) * D + kd);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    const int s_last = min(sm + 31, S - 1);
    const bool live = sm < S && sn < P && sn < pool_len &&
        (sn + 1) * ratio - 1 <= before + s_last;

    float acc[2][16];
    for (short a = 0; a < 2; ++a) {
        for (short e = 0; e < 16; ++e) {
            acc[a][e] = 0.0f;
        }
    }

    int qrow[2][2];
    for (short tm = 0; tm < 2; ++tm) {
        for (short i = 0; i < 2; ++i) {
            qrow[tm][i] = min(sm + tm * 16 + fm + i * 8, S - 1);
        }
    }

    if (live) {
        constexpr auto desc = matmul2d_descriptor(
            16, 32, 16, false, true, true,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> op;
        const threadgroup T* kbase[2][2];
        const int k_local = int(sg % WN) * 32;
        for (short tn = 0; tn < 2; ++tn) {
            for (short i = 0; i < 2; ++i) {
                kbase[tn][i] = &k_shared[(k_local + tn * 16 + fm + i * 8) * KPAD + fn];
            }
        }

        for (int h = 0; h < H; ++h) {
            auto ct_a0 = op.template get_left_input_cooperative_tensor<T, T, float>();
            auto ct_a1 = op.template get_left_input_cooperative_tensor<T, T, float>();
            auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>();
            auto c0 = op.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(ct_a0)>,
                metal::remove_addrspace_t<decltype(ct_b)>, float>();
            auto c1 = op.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(ct_a0)>,
                metal::remove_addrspace_t<decltype(ct_b)>, float>();
            for (short e = 0; e < 16; ++e) {
                c0[e] = 0.0f;
                c1[e] = 0.0f;
            }
            const device T* a00 = q + ulong(qrow[0][0]) * q_row_stride + h * D + fn;
            const device T* a01 = q + ulong(qrow[0][1]) * q_row_stride + h * D + fn;
            const device T* a10 = q + ulong(qrow[1][0]) * q_row_stride + h * D + fn;
            const device T* a11 = q + ulong(qrow[1][1]) * q_row_stride + h * D + fn;
            for (short kk = 0; kk < D; kk += 16) {
                const vec<T, 4> va00 = *(const device vec<T, 4>*)(a00 + kk);
                const vec<T, 4> va01 = *(const device vec<T, 4>*)(a01 + kk);
                const vec<T, 4> va10 = *(const device vec<T, 4>*)(a10 + kk);
                const vec<T, 4> va11 = *(const device vec<T, 4>*)(a11 + kk);
                for (short j = 0; j < 4; ++j) {
                    ct_a0[j] = va00[j];
                    ct_a0[4 + j] = va01[j];
                    ct_a1[j] = va10[j];
                    ct_a1[4 + j] = va11[j];
                }
                for (short tn = 0; tn < 2; ++tn) {
                    for (short i = 0; i < 2; ++i) {
                        const vec<T, 4> vb = *(const threadgroup vec<T, 4>*)(kbase[tn][i] + kk);
                        for (short j = 0; j < 4; ++j) {
                            ct_b[tn * 8 + i * 4 + j] = vb[j];
                        }
                    }
                }
                op.run(ct_a0, ct_b, c0);
                op.run(ct_a1, ct_b, c1);
            }
            for (short i = 0; i < 2; ++i) {
                const float w0 = float(w[ulong(qrow[0][i]) * H + h]);
                const float w1 = float(w[ulong(qrow[1][i]) * H + h]);
                for (short tn = 0; tn < 2; ++tn) {
                    for (short j = 0; j < 4; ++j) {
                        const short e = tn * 8 + i * 4 + j;
                        const float s0 = float(c0[e]);
                        const float s1 = float(c1[e]);
                        const float p0 = max(s0, 0.0f) * w0;
                        const float p1 = max(s1, 0.0f) * w1;
                        acc[0][e] += p0;
                        acc[1][e] += p1;
                    }
                }
            }
        }
    }

    const float masked = INFINITY;
    for (short tm = 0; tm < 2; ++tm) {
        for (short i = 0; i < 2; ++i) {
            const int s = sm + tm * 16 + fm + i * 8;
            if (s >= S) {
                continue;
            }
            for (short tn = 0; tn < 2; ++tn) {
                const int p0 = sn + tn * 16 + fn;
                if ((P & 3) == 0 && p0 + 3 < P && p0 + 3 < pool_len &&
                    (p0 + 4) * ratio - 1 <= before + s) {
                    float4 vals;
                    for (short j = 0; j < 4; ++j) {
                        vals[j] = -acc[tm][tn * 8 + i * 4 + j];
                    }
                    *(device float4*)(out + ulong(s) * P + p0) = vals;
                } else {
                    for (short j = 0; j < 4; ++j) {
                        const int p = p0 + j;
                        if (p >= P) {
                            continue;
                        }
                        const bool valid = p < pool_len && (p + 1) * ratio - 1 <= before + s;
                        out[ulong(s) * P + p] = valid ? -acc[tm][tn * 8 + i * 4 + j] : masked;
                    }
                }
            }
        }
    }
)metal";
}  // namespace vf::omlx_glm
