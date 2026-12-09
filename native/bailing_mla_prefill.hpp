#pragma once

// Fused paged Flash-MLA prefill for Ling-3.2 (air H=32 and flash H=64).
// Expands each KV sub-page with a single GEMM into native [sub_rows, H, 256]
// BF16 storage capped at 64 MiB, shares k_pe across all heads inside the
// Metal kernel without broadcast copies, and runs strict FP32 online softmax
// with zero score materialization in DRAM.

#include "bailing_state.hpp"
#include "metal_kernel.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vf::bailing {

inline bool mla_prefill_flash_supported(int nope_dim, int rope_dim, int v_dim) {
    return nope_dim == 128 && rope_dim == 64 && v_dim == 128 &&
           mx::default_device() == mx::Device::gpu;
}

namespace mla_prefill_detail {

inline constexpr int kBlockQ = 64;
inline constexpr int kBlockK = 32;
inline constexpr int kNumSimdgroups = 4;
inline constexpr int kThreadsPerTg = kNumSimdgroups * 32;

inline constexpr auto kFlashMlaHeaderNax = R"metal(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
)metal";

inline constexpr auto kFlashMlaHeaderSimd = R"metal(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
)metal";

// Single-kernel fused Flash-MLA page step on Metal 4 NAX GPUs.
// Threadgroup scratch stays at 12.25 KiB (<= 16 KiB) for 2 TG/core occupancy.
inline constexpr auto kFlashMlaStepNaxSource = R"metal(
    constexpr int BQ = 64;
    constexpr int BK = 32;
    constexpr int D_NOPE = 128;
    constexpr int D_ROPE = 64;
    constexpr int D_V = 128;
    constexpr int KV_STRIDE = 256;

    const int H = params[0];
    const int seq_q = params[1];
    const int sub_rows = params[2];
    const int sub_start = params[3];
    const int start_pos = params[4];
    const int first_page = params[5];
    const float scale = scale_buf[0];

    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int q_block = int(threadgroup_position_in_grid.x);
    const int head = int(threadgroup_position_in_grid.y);

    const int q_tg_start = q_block * BQ;
    const int q_tg_end = min(q_tg_start + BQ, seq_q) - 1;
    const int q_max_pos = start_pos + q_tg_end;
    const int q_sg = q_tg_start + int(sg) * 16;
    const bool sg_active = (q_sg < seq_q);
    const int q_valid = sg_active ? min(16, seq_q - q_sg) : 0;

    // 12,288 B union + 256 B alpha = 12,544 B total TG SRAM.
    union SharedScratch {
        struct {
            bfloat k_nope[BK][D_NOPE];
            bfloat k_pe[BK][D_ROPE];
        } k;
        struct {
            float s_buf[BQ][BK];
            bfloat p_buf[BQ][BK];
        } sp;
        struct {
            bfloat v_buf[BK][D_V];
            bfloat p_buf[BQ][BK];
        } pv;
    };
    threadgroup SharedScratch scratch;
    threadgroup float tg_alpha[BQ];

    using Extents = metal::dextents<int32_t, 2>;
    using Strides = metal::array<int32_t, 2>;
    using DevBf = metal::tensor<device bfloat, Extents, metal::tensor_inline>;
    using ShBf = metal::tensor<threadgroup bfloat, Extents, metal::tensor_inline>;
    using ShF32 = metal::tensor<threadgroup float, Extents, metal::tensor_inline>;

    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, BK, 64, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;

    constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, BK, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;

    ShBf k_nope_sh(&scratch.k.k_nope[0][0], Extents(D_NOPE, BK), Strides{1, D_NOPE});
    ShBf k_pe_sh(&scratch.k.k_pe[0][0], Extents(D_ROPE, BK), Strides{1, D_ROPE});
    ShBf v_sh(&scratch.pv.v_buf[0][0], Extents(D_V, BK), Strides{1, D_V});
    ShBf p_sh(&scratch.pv.p_buf[sg * 16][0], Extents(BK, 16), Strides{1, BK});
    ShF32 s_sh(&scratch.sp.s_buf[sg * 16][0], Extents(BK, 16), Strides{1, BK});

    using KSlice = decltype(k_nope_sh.template slice<64, BK>(0, 0));
    using PSlice = decltype(p_sh.template slice<BK, 16>(0, 0));
    using VSlice = decltype(v_sh.template slice<32, BK>(0, 0));

    auto o0 = pv_op.template get_destination_cooperative_tensor<PSlice, VSlice, float>();
    auto o1 = pv_op.template get_destination_cooperative_tensor<PSlice, VSlice, float>();
    auto o2 = pv_op.template get_destination_cooperative_tensor<PSlice, VSlice, float>();
    auto o3 = pv_op.template get_destination_cooperative_tensor<PSlice, VSlice, float>();

    float m_lane = -INFINITY;
    float l_lane = 0.0f;

    if (first_page != 0 || !sg_active) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
            o0[i] = 0.0f;
            o1[i] = 0.0f;
            o2[i] = 0.0f;
            o3[i] = 0.0f;
        }
    } else {
        if (lane < 16u && q_sg + int(lane) < seq_q) {
            const size_t ml_idx = size_t(head) * size_t(seq_q) + size_t(q_sg + int(lane));
            m_lane = in_m[ml_idx];
            l_lane = in_l[ml_idx];
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
            if (o0.is_valid_element(i)) {
                const auto idx = o0.get_multidimensional_index(i);
                const int r = int(idx[1]);
                const int c = int(idx[0]);
                if (r < q_valid) {
                    const size_t base = (size_t(head) * size_t(seq_q) + size_t(q_sg + r)) * D_V;
                    o0[i] = in_o[base + c];
                    o1[i] = in_o[base + 32 + c];
                    o2[i] = in_o[base + 64 + c];
                    o3[i] = in_o[base + 96 + c];
                } else {
                    o0[i] = 0.0f;
                    o1[i] = 0.0f;
                    o2[i] = 0.0f;
                    o3[i] = 0.0f;
                }
            }
        }
    }

    const int k_limit = min(sub_rows, max(0, q_max_pos - sub_start + 1));
    const float scale_log2 = scale * 1.4426950408889634f;
    const device bfloat* qn_ptr =
        sg_active ? (q_nope + (size_t(head) * size_t(seq_q) + size_t(q_sg)) * D_NOPE) : q_nope;
    const device bfloat* qp_ptr =
        sg_active ? (q_pe + (size_t(head) * size_t(seq_q) + size_t(q_sg)) * D_ROPE) : q_pe;
    DevBf qn_dev((device bfloat*)qn_ptr, Extents(D_NOPE, max(q_valid, 1)), Strides{1, D_NOPE});
    DevBf qp_dev((device bfloat*)qp_ptr, Extents(D_ROPE, max(q_valid, 1)), Strides{1, D_ROPE});

    // Preload Q into cooperative tensor registers once per threadgroup for full 16-row tiles.
    auto qn_lo_reg = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto qn_hi_reg = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto qp_reg = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    if (sg_active && q_valid == 16) {
        qn_lo_reg.load(qn_dev.template slice<64, 16>(0, 0));
        qn_hi_reg.load(qn_dev.template slice<64, 16>(64, 0));
        qp_reg.load(qp_dev.template slice<64, 16>(0, 0));
    }

    for (int k_off = 0; k_off < k_limit; k_off += BK) {
        // Load K_nope [32, 128] for this head and shared K_pe [32, 64] into TG SRAM.
        for (uint idx = tid; idx < uint(BK * (D_NOPE / 4)); idx += 128u) {
            const uint r = idx >> 5;
            const uint c4 = idx & 31u;
            const int k_row = k_off + int(r);
            const bfloat4 v = (k_row < k_limit)
                ? *reinterpret_cast<const device bfloat4*>(
                      kv_exp + (size_t(k_row) * size_t(H) + size_t(head)) * KV_STRIDE + c4 * 4u)
                : bfloat4(bfloat(0.0f));
            *reinterpret_cast<threadgroup bfloat4*>(&scratch.k.k_nope[r][c4 * 4u]) = v;
        }
        for (uint idx = tid; idx < uint(BK * (D_ROPE / 4)); idx += 128u) {
            const uint r = idx >> 4;
            const uint c4 = idx & 15u;
            const int k_row = k_off + int(r);
            const bfloat4 v = (k_row < k_limit)
                ? *reinterpret_cast<const device bfloat4*>(
                      k_pe + size_t(k_row) * D_ROPE + c4 * 4u)
                : bfloat4(bfloat(0.0f));
            *reinterpret_cast<threadgroup bfloat4*>(&scratch.k.k_pe[r][c4 * 4u]) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compute S = Q_nope @ K_nope^T + Q_pe @ K_pe^T in FP32 registers.
        auto s_acc = qk_op.template get_destination_cooperative_tensor<KSlice, KSlice, float>();
        if (sg_active) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
                s_acc[i] = 0.0f;
            }
            auto kn_lo = k_nope_sh.template slice<64, BK>(0, 0);
            auto kn_hi = k_nope_sh.template slice<64, BK>(64, 0);
            auto kp_sl = k_pe_sh.template slice<64, BK>(0, 0);
            if (q_valid == 16) {
                qk_op.run(qn_lo_reg, kn_lo, s_acc);
                qk_op.run(qn_hi_reg, kn_hi, s_acc);
                qk_op.run(qp_reg, kp_sl, s_acc);
            } else {
                DevBf qn_lo((device bfloat*)qn_ptr, Extents(64, q_valid), Strides{1, D_NOPE});
                DevBf qn_hi((device bfloat*)qn_ptr + 64, Extents(64, q_valid), Strides{1, D_NOPE});
                DevBf qp_sl((device bfloat*)qp_ptr, Extents(64, q_valid), Strides{1, D_ROPE});
                qk_op.run(qn_lo, kn_lo, s_acc);
                qk_op.run(qn_hi, kn_hi, s_acc);
                qk_op.run(qp_sl, kp_sl, s_acc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Store S to TG SRAM and run strict FP32 online softmax into p_buf.
        if (sg_active) {
            auto s_dst = s_sh.template slice<BK, 16>(0, 0);
            s_acc.store(s_dst);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const int k_global = sub_start + k_off + int(lane);
            const bool k_in_range = (k_off + int(lane) < k_limit);
            for (int r = 0; r < 16; ++r) {
                const int q_pos = start_pos + q_sg + r;
                float s = (r < q_valid && k_in_range && k_global <= q_pos)
                    ? (scratch.sp.s_buf[sg * 16 + r][lane] * scale_log2)
                    : -INFINITY;
                const float m_tile = simd_max(s);
                const float m_old = simd_broadcast(m_lane, uint(r));
                const float l_old = simd_broadcast(l_lane, uint(r));
                const float m_new = max(m_old, m_tile);
                const float safe_m = isfinite(m_new) ? m_new : 0.0f;
                const float alpha = isfinite(m_old) ? exp2(m_old - safe_m) : 0.0f;
                const float p = isfinite(s) ? exp2(s - safe_m) : 0.0f;
                const float l_tile = simd_sum(p);
                if (lane == uint(r)) {
                    m_lane = m_new;
                    l_lane = l_old * alpha + l_tile;
                    tg_alpha[sg * 16 + r] = alpha;
                }
                scratch.sp.p_buf[sg * 16 + r][lane] = bfloat(p);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
                if (o0.is_valid_element(i)) {
                    const auto idx = o0.get_multidimensional_index(i);
                    const float a = tg_alpha[sg * 16 + int(idx[1])];
                    o0[i] *= a;
                    o1[i] *= a;
                    o2[i] *= a;
                    o3[i] *= a;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load V [32, 128] into scratch.pv.v_buf without touching p_buf.
        for (uint idx = tid; idx < uint(BK * (D_V / 4)); idx += 128u) {
            const uint r = idx >> 5;
            const uint c4 = idx & 31u;
            const int k_row = k_off + int(r);
            const bfloat4 v = (k_row < k_limit)
                ? *reinterpret_cast<const device bfloat4*>(
                      kv_exp + (size_t(k_row) * size_t(H) + size_t(head)) * KV_STRIDE + D_NOPE + c4 * 4u)
                : bfloat4(bfloat(0.0f));
            *reinterpret_cast<threadgroup bfloat4*>(&scratch.pv.v_buf[r][c4 * 4u]) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Accumulate O += P_bf16 @ V_bf16 into FP32 cooperative tensors.
        if (sg_active) {
            auto p_sl = p_sh.template slice<BK, 16>(0, 0);
            auto v0 = v_sh.template slice<32, BK>(0, 0);
            auto v1 = v_sh.template slice<32, BK>(32, 0);
            auto v2 = v_sh.template slice<32, BK>(64, 0);
            auto v3 = v_sh.template slice<32, BK>(96, 0);
            pv_op.run(p_sl, v0, o0);
            pv_op.run(p_sl, v1, o1);
            pv_op.run(p_sl, v2, o2);
            pv_op.run(p_sl, v3, o3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_active) {
        if (lane < 16u && q_sg + int(lane) < seq_q) {
            const size_t ml_idx = size_t(head) * size_t(seq_q) + size_t(q_sg + int(lane));
            out_m[ml_idx] = m_lane;
            out_l[ml_idx] = l_lane;
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
            if (o0.is_valid_element(i)) {
                const auto idx = o0.get_multidimensional_index(i);
                const int r = int(idx[1]);
                const int c = int(idx[0]);
                if (r < q_valid) {
                    device float* row_ptr =
                        out_o + (size_t(head) * size_t(seq_q) + size_t(q_sg + r)) * D_V;
                    row_ptr[c] = o0[i];
                    row_ptr[32 + c] = o1[i];
                    row_ptr[64 + c] = o2[i];
                    row_ptr[96 + c] = o3[i];
                }
            }
        }
    }
)metal";

// Single-kernel fused Flash-MLA page step on non-NAX Apple GPUs (simdgroup_matrix).
// Uses the same 12 KiB SharedScratch layout for 2 TG/core occupancy.
inline constexpr auto kFlashMlaStepSimdSource = R"metal(
    constexpr int BQ = 64;
    constexpr int BK = 32;
    constexpr int D_NOPE = 128;
    constexpr int D_ROPE = 64;
    constexpr int D_V = 128;
    constexpr int KV_STRIDE = 256;

    const int H = params[0];
    const int seq_q = params[1];
    const int sub_rows = params[2];
    const int sub_start = params[3];
    const int start_pos = params[4];
    const int first_page = params[5];
    const float scale = scale_buf[0];

    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int q_block = int(threadgroup_position_in_grid.x);
    const int head = int(threadgroup_position_in_grid.y);

    // simdgroup_matrix<T, 8, 8> element coordinates for this lane.
    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn = ((qid & 2u) << 1) + ((lane & 1u) << 1);

    const int q_tg_start = q_block * BQ;
    const int q_tg_end = min(q_tg_start + BQ, seq_q) - 1;
    const int q_max_pos = start_pos + q_tg_end;
    const int q_sg = q_tg_start + int(sg) * 16;
    const bool sg_active = (q_sg < seq_q);
    const int q_valid = sg_active ? min(16, seq_q - q_sg) : 0;

    union SharedScratch {
        struct {
            bfloat k_nope[BK][D_NOPE];
            bfloat k_pe[BK][D_ROPE];
        } k;
        struct {
            float s_buf[BQ][BK];
            bfloat p_buf[BQ][BK];
        } sp;
        struct {
            bfloat v_buf[BK][D_V];
            bfloat p_buf[BQ][BK];
        } pv;
    };
    threadgroup SharedScratch scratch;

    simdgroup_float8x8 o_acc[2][16];
    float m_lane = -INFINITY;
    float l_lane = 0.0f;

    if (first_page != 0 || !sg_active) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                o_acc[i][j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }
        }
    } else {
        if (lane < 16u && q_sg + int(lane) < seq_q) {
            const size_t ml_idx = size_t(head) * size_t(seq_q) + size_t(q_sg + int(lane));
            m_lane = in_m[ml_idx];
            l_lane = in_l[ml_idx];
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = i * 8 + int(fm);
            if (r < q_valid) {
                const size_t base = (size_t(head) * size_t(seq_q) + size_t(q_sg + r)) * D_V;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const uint c = uint(j) * 8u + fn;
                    reinterpret_cast<thread float2&>(o_acc[i][j].thread_elements()) =
                        float2(in_o[base + c], in_o[base + c + 1u]);
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    o_acc[i][j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
                }
            }
        }
    }

    const int k_limit = min(sub_rows, max(0, q_max_pos - sub_start + 1));
    const float scale_log2 = scale * 1.4426950408889634f;
    const device bfloat* qn_ptr =
        sg_active ? (q_nope + (size_t(head) * size_t(seq_q) + size_t(q_sg)) * D_NOPE) : q_nope;
    const device bfloat* qp_ptr =
        sg_active ? (q_pe + (size_t(head) * size_t(seq_q) + size_t(q_sg)) * D_ROPE) : q_pe;

    for (int k_off = 0; k_off < k_limit; k_off += BK) {
        for (uint idx = tid; idx < uint(BK * (D_NOPE / 4)); idx += 128u) {
            const uint r = idx >> 5;
            const uint c4 = idx & 31u;
            const int k_row = k_off + int(r);
            const bfloat4 v = (k_row < k_limit)
                ? *reinterpret_cast<const device bfloat4*>(
                      kv_exp + (size_t(k_row) * size_t(H) + size_t(head)) * KV_STRIDE + c4 * 4u)
                : bfloat4(bfloat(0.0f));
            *reinterpret_cast<threadgroup bfloat4*>(&scratch.k.k_nope[r][c4 * 4u]) = v;
        }
        for (uint idx = tid; idx < uint(BK * (D_ROPE / 4)); idx += 128u) {
            const uint r = idx >> 4;
            const uint c4 = idx & 15u;
            const int k_row = k_off + int(r);
            const bfloat4 v = (k_row < k_limit)
                ? *reinterpret_cast<const device bfloat4*>(
                      k_pe + size_t(k_row) * D_ROPE + c4 * 4u)
                : bfloat4(bfloat(0.0f));
            *reinterpret_cast<threadgroup bfloat4*>(&scratch.k.k_pe[r][c4 * 4u]) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s_acc[2][4];
        if (sg_active) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    s_acc[i][j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
                }
            }
            // Q_nope @ K_nope^T (16 x 128 @ 32 x 128^T)
            for (int d = 0; d < D_NOPE; d += 8) {
                simdgroup_matrix<bfloat, 8, 8> qa[2];
                if (q_valid == 16) {
                    simdgroup_load(qa[0], qn_ptr + d, D_NOPE);
                    simdgroup_load(qa[1], qn_ptr + 8 * D_NOPE + d, D_NOPE);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int r = i * 8 + int(fm);
                        bfloat2 vals = bfloat2(bfloat(0.0f));
                        if (r < q_valid) {
                            const device bfloat* p = qn_ptr + r * D_NOPE + d + int(fn);
                            vals = bfloat2(p[0], p[1]);
                        }
                        reinterpret_cast<thread bfloat2&>(qa[i].thread_elements()) = vals;
                    }
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    simdgroup_matrix<bfloat, 8, 8> kb;
                    simdgroup_load(kb, &scratch.k.k_nope[j * 8][d], D_NOPE, ulong2(0), true);
                    simdgroup_multiply_accumulate(s_acc[0][j], qa[0], kb, s_acc[0][j]);
                    simdgroup_multiply_accumulate(s_acc[1][j], qa[1], kb, s_acc[1][j]);
                }
            }
            // Q_pe @ K_pe^T (16 x 64 @ 32 x 64^T)
            for (int d = 0; d < D_ROPE; d += 8) {
                simdgroup_matrix<bfloat, 8, 8> qa[2];
                if (q_valid == 16) {
                    simdgroup_load(qa[0], qp_ptr + d, D_ROPE);
                    simdgroup_load(qa[1], qp_ptr + 8 * D_ROPE + d, D_ROPE);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int r = i * 8 + int(fm);
                        bfloat2 vals = bfloat2(bfloat(0.0f));
                        if (r < q_valid) {
                            const device bfloat* p = qp_ptr + r * D_ROPE + d + int(fn);
                            vals = bfloat2(p[0], p[1]);
                        }
                        reinterpret_cast<thread bfloat2&>(qa[i].thread_elements()) = vals;
                    }
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    simdgroup_matrix<bfloat, 8, 8> kb;
                    simdgroup_load(kb, &scratch.k.k_pe[j * 8][d], D_ROPE, ulong2(0), true);
                    simdgroup_multiply_accumulate(s_acc[0][j], qa[0], kb, s_acc[0][j]);
                    simdgroup_multiply_accumulate(s_acc[1][j], qa[1], kb, s_acc[1][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    simdgroup_store(s_acc[i][j], &scratch.sp.s_buf[sg * 16 + i * 8][j * 8], BK);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float alpha_lane = 1.0f;
            const int k_global = sub_start + k_off + int(lane);
            const bool k_in_range = (k_off + int(lane) < k_limit);
            for (int r = 0; r < 16; ++r) {
                const int q_pos = start_pos + q_sg + r;
                float s = (r < q_valid && k_in_range && k_global <= q_pos)
                    ? (scratch.sp.s_buf[sg * 16 + r][lane] * scale_log2)
                    : -INFINITY;
                const float m_tile = simd_max(s);
                const float m_old = simd_broadcast(m_lane, uint(r));
                const float l_old = simd_broadcast(l_lane, uint(r));
                const float m_new = max(m_old, m_tile);
                const float safe_m = isfinite(m_new) ? m_new : 0.0f;
                const float alpha = isfinite(m_old) ? exp2(m_old - safe_m) : 0.0f;
                const float p = isfinite(s) ? exp2(s - safe_m) : 0.0f;
                const float l_tile = simd_sum(p);
                if (lane == uint(r)) {
                    m_lane = m_new;
                    l_lane = l_old * alpha + l_tile;
                    alpha_lane = alpha;
                }
                scratch.sp.p_buf[sg * 16 + r][lane] = bfloat(p);
            }
            const float alpha0 = simd_shuffle(alpha_lane, fm);
            const float alpha1 = simd_shuffle(alpha_lane, 8u + fm);
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                reinterpret_cast<thread float2&>(o_acc[0][j].thread_elements()) *= alpha0;
                reinterpret_cast<thread float2&>(o_acc[1][j].thread_elements()) *= alpha1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load V [32, 128] into scratch.pv.v_buf without touching p_buf.
        for (uint idx = tid; idx < uint(BK * (D_V / 4)); idx += 128u) {
            const uint r = idx >> 5;
            const uint c4 = idx & 31u;
            const int k_row = k_off + int(r);
            const bfloat4 v = (k_row < k_limit)
                ? *reinterpret_cast<const device bfloat4*>(
                      kv_exp + (size_t(k_row) * size_t(H) + size_t(head)) * KV_STRIDE + D_NOPE + c4 * 4u)
                : bfloat4(bfloat(0.0f));
            *reinterpret_cast<threadgroup bfloat4*>(&scratch.pv.v_buf[r][c4 * 4u]) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            for (int k = 0; k < BK; k += 8) {
                simdgroup_matrix<bfloat, 8, 8> pa[2];
                simdgroup_load(pa[0], &scratch.pv.p_buf[sg * 16][k], BK);
                simdgroup_load(pa[1], &scratch.pv.p_buf[sg * 16 + 8][k], BK);
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    simdgroup_matrix<bfloat, 8, 8> vb;
                    simdgroup_load(vb, &scratch.pv.v_buf[k][j * 8], D_V);
                    simdgroup_multiply_accumulate(o_acc[0][j], pa[0], vb, o_acc[0][j]);
                    simdgroup_multiply_accumulate(o_acc[1][j], pa[1], vb, o_acc[1][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_active) {
        if (lane < 16u && q_sg + int(lane) < seq_q) {
            const size_t ml_idx = size_t(head) * size_t(seq_q) + size_t(q_sg + int(lane));
            out_m[ml_idx] = m_lane;
            out_l[ml_idx] = l_lane;
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = i * 8 + int(fm);
            if (r < q_valid) {
                device float* row_ptr =
                    out_o + (size_t(head) * size_t(seq_q) + size_t(q_sg + r)) * D_V;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const uint c = uint(j) * 8u + fn;
                    const float2 val = reinterpret_cast<thread float2&>(o_acc[i][j].thread_elements());
                    row_ptr[c] = val.x;
                    row_ptr[c + 1u] = val.y;
                }
            }
        }
    }
)metal";

inline std::vector<Array> flash_mla_page_step(const Array& q_nope_h, const Array& q_pe_h,
                                              const Array& kv_exp, const Array& k_pe_sub,
                                              const Array& in_o, const Array& in_m,
                                              const Array& in_l, int num_heads, int seq_q,
                                              int sub_rows, int sub_start, int start_pos,
                                              float scale, int first_page) {
    static const auto nax_kernel = vf::metal_kernel(
        "vf_bailing_flash_mla_step_nax",
        {"q_nope", "q_pe", "kv_exp", "k_pe", "in_o", "in_m", "in_l", "params", "scale_buf"},
        {"out_o", "out_m", "out_l"},
        kFlashMlaStepNaxSource, kFlashMlaHeaderNax, true, false);
    static const auto simd_kernel = vf::metal_kernel(
        "vf_bailing_flash_mla_step_simd",
        {"q_nope", "q_pe", "kv_exp", "k_pe", "in_o", "in_m", "in_l", "params", "scale_buf"},
        {"out_o", "out_m", "out_l"},
        kFlashMlaStepSimdSource, kFlashMlaHeaderSimd, true, false);

    const std::array<int32_t, 6> pvals{
        num_heads, seq_q, sub_rows, sub_start, start_pos, first_page};
    Array params(pvals.data(), {6}, mx::int32);
    Array scale_buf(&scale, {1}, mx::float32);

    const int n_qblocks = (seq_q + kBlockQ - 1) / kBlockQ;
    const auto grid = std::tuple<int, int, int>{n_qblocks * kThreadsPerTg, num_heads, 1};
    const auto tg = std::tuple<int, int, int>{kThreadsPerTg, 1, 1};

    const auto& kernel = mx::metal::is_nax_available() ? nax_kernel : simd_kernel;
    return kernel(
        {q_nope_h, q_pe_h, kv_exp, k_pe_sub, in_o, in_m, in_l, params, scale_buf},
        {{num_heads, seq_q, 128}, {num_heads, seq_q}, {num_heads, seq_q}},
        {mx::float32, mx::float32, mx::float32},
        grid, tg, {}, std::nullopt, false, {});
}

}  // namespace mla_prefill_detail

// Fused paged Flash-MLA prefill for Ling-3.2 (nope=128, rope=64, v=128).
// Inputs:
//   q_nope:    [seq_q, H, 128] BF16
//   q_pe:      [seq_q, H, 64]  BF16
//   kv_pool:   PagedLatentKvPool (BF16 or Q8_0)
//   g_gate:    [seq_q, H]      FP32
//   kv_b_bf16: [H * 256, r_kv] BF16 (native [H, nope + v, r_kv] layout)
// Output:
//   [seq_q, H * 128] BF16 with FP32 (o / l) * g_gate applied.
inline Array mla_prefill_flash_paged(const Array& q_nope, const Array& q_pe,
                                     const PagedLatentKvPool& kv_pool, const Array& g_gate,
                                     const Array& kv_b_bf16, int start_pos, float scale,
                                     int nope_dim, int v_dim) {
    const int seq_q = q_nope.shape(0);
    const int num_heads = q_nope.shape(1);
    const int rope_dim = q_pe.shape(2);
    if (!mla_prefill_flash_supported(nope_dim, rope_dim, v_dim)) {
        throw std::invalid_argument(
            "mla_prefill_flash_paged requires GPU and nope_dim=128, rope_dim=64, v_dim=128");
    }
    if (seq_q <= 0) {
        return mx::zeros({0, num_heads * v_dim}, mx::bfloat16);
    }
    const int total_k = kv_pool.length();
    const int r_kv = kv_pool.kv_lora_rank();
    const int page_rows = kv_pool.page_rows();
    if (total_k <= 0) {
        return mx::zeros({seq_q, num_heads * v_dim}, mx::bfloat16);
    }

    Array qn_h = mx::contiguous(mx::transpose(
        q_nope.dtype() == mx::bfloat16 ? q_nope : mx::astype(q_nope, mx::bfloat16), {1, 0, 2}));
    Array qp_h = mx::contiguous(mx::transpose(
        q_pe.dtype() == mx::bfloat16 ? q_pe : mx::astype(q_pe, mx::bfloat16), {1, 0, 2}));
    Array kv_b = kv_b_bf16.dtype() == mx::bfloat16 ? kv_b_bf16 : mx::astype(kv_b_bf16, mx::bfloat16);
    Array kv_b_t = mx::transpose(kv_b);

    // Cap single expanded KV sub-page buffer at <= 64 MiB:
    // H <= 32 (air): 4096 rows = 64 MiB, H == 64 (flash): 2048 rows = 64 MiB.
    const int bytes_per_row = num_heads * (nope_dim + v_dim) * 2;
    const int max_sub_rows = (num_heads <= 32)
        ? 4096
        : std::max(256, ((64 * 1024 * 1024) / bytes_per_row) & ~63);

    Array dummy_o = mx::zeros({1, 1, 128}, mx::float32);
    Array dummy_ml = mx::zeros({1, 16}, mx::float32);
    Array o_run = dummy_o;
    Array m_run = dummy_ml;
    Array l_run = dummy_ml;
    std::optional<Array> prev_async_o;
    bool has_state = false;

    const int seq_max_pos = start_pos + seq_q - 1;
    for (size_t p = 0; p < kv_pool.page_count(); ++p) {
        const int rows = kv_pool.page_valid_rows(p, total_k);
        if (rows <= 0) {
            break;
        }
        const int page_start = static_cast<int>(p) * page_rows;
        if (page_start > seq_max_pos) {
            break;
        }
        const int active_rows = std::min(rows, seq_max_pos - page_start + 1);
        if (active_rows <= 0) {
            break;
        }

        auto [c_page, k_pe_page] = kv_pool.read_page(p, active_rows);

        for (int off = 0; off < active_rows; off += max_sub_rows) {
            const int sub_rows = std::min(max_sub_rows, active_rows - off);
            const int sub_start = page_start + off;

            Array c_sub = (off == 0 && sub_rows == active_rows)
                ? c_page
                : mx::slice(c_page, {off, 0}, {off + sub_rows, r_kv});
            Array k_pe_sub = (off == 0 && sub_rows == active_rows)
                ? k_pe_page
                : mx::slice(k_pe_page, {off, 0}, {off + sub_rows, rope_dim});

            // Serialize sub-page expansion against prior Flash-MLA step so MLX reuses
            // one <= 64 MiB kv_exp buffer instead of hoarding pages across BFS stages.
            if (has_state) {
                c_sub = mx::depends({c_sub}, {o_run})[0];
            }

            // Single GEMM expansion into native [sub_rows, H * 256] BF16 without transpose.
            Array kv_exp = mx::matmul(c_sub, kv_b_t);

            auto step_out = mla_prefill_detail::flash_mla_page_step(
                qn_h, qp_h, kv_exp, k_pe_sub,
                has_state ? o_run : dummy_o,
                has_state ? m_run : dummy_ml,
                has_state ? l_run : dummy_ml,
                num_heads, seq_q, sub_rows, sub_start, start_pos, scale,
                has_state ? 0 : 1);

            o_run = std::move(step_out[0]);
            m_run = std::move(step_out[1]);
            l_run = std::move(step_out[2]);
            has_state = true;
            // Double-buffered async_eval per sub-page: enqueue the current sub-page
            // before waiting on the previous one so the GPU stays saturated while
            // capping peak transient memory at <= 256 MiB for 200K and 1M.
            auto wait_o = std::exchange(prev_async_o, o_run);
            mx::async_eval({o_run, m_run, l_run});
            if (wait_o.has_value()) {
                mx::eval(*wait_o);
            }
        }
    }

    if (!has_state) {
        return mx::zeros({seq_q, num_heads * v_dim}, mx::bfloat16);
    }

    Array inv_l = mx::where(mx::greater(l_run, Array(0.0f)), mx::reciprocal(l_run), Array(0.0f));
    Array g_h = mx::transpose(
        g_gate.dtype() == mx::float32 ? g_gate : mx::astype(g_gate, mx::float32), {1, 0});
    Array scale_h = mx::expand_dims(inv_l * g_h, -1);
    Array y_h = o_run * scale_h;
    Array y = mx::transpose(y_h, {1, 0, 2});
    return mx::astype(mx::reshape(y, {seq_q, num_heads * v_dim}), mx::bfloat16);
}

}  // namespace vf::bailing
