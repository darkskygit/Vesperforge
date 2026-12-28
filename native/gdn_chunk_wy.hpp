#pragma once

// Opt-in chunked WY (C = 64) GDN prefill kernel on Metal 4.1 NAX GPUs.
//
// Recurrence per value head hv (with key head hk = hv / (Hv / Hk)):
//   S_t = g_t * S_{t-1} + u_t^T @ k_t
//   u_t = beta_t * (v_t - g_t * k_t @ S_{t-1}^T)
//   y_t = q_t @ S_t^T
//
// Within each 64-token chunk c:
//   G[i, j] = prod_{m=j+1..i} g_m  (computed by recurrence without log(0) or 0/0)
//   gamma_in[i] = prod_{m=0..i} g_m, gamma_out[j] = G[63, j], gamma_total = gamma_in[63]
//   A[i, j] = beta_i * G[i, j] * (k_i . k_j) for j < i, else 0
//   T = (I + A)^{-1}  (unit lower triangular, block 16->32->64 NAX inversion in TG SRAM)
//   M[i, j] = G[i, j] * (q_i . k_j) for j <= i, else 0
//   T_k[i, j] = T[i, j] * beta_j * gamma_in[j], T_v[i, j] = T[i, j] * beta_j
//   W = T_k @ K_c (fused into prep), U0 = T_v @ V_c (fused into state)
//
// Resident-state recurrence over chunks c = 0..N_c-1 (S_tile in FP32 registers):
//   U_c = T_v @ V_c - W_c @ S^T
//   Y_c = diag(gamma_in) @ (Q_c @ S^T) + M_c @ U_c
//   S   = gamma_total * S + (diag(gamma_out) @ U_c)^T @ K_c

#include "gdn_native.hpp"
#include "metal_kernel.hpp"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <vector>

namespace vf::gdn {

inline thread_local uint64_t chunk_wy_calls = 0;

// Set VESPERFORGE_GDN_PREFILL_WY=1 to opt into the chunked WY NAX GDN prefill kernel (default 0).
inline bool chunk_wy_enabled() {
    const auto* value = std::getenv("VESPERFORGE_GDN_PREFILL_WY");
    return value && std::string_view(value) == "1";
}

inline bool chunk_wy_eligible(const Array& q, const Array& k, const Array& v,
                              const Array& decay, const Array& beta, const Array& initial) {
    return mx::default_device() == mx::Device::gpu &&
           mx::metal::is_nax_available() &&
           tb12_eligible(q, k, v, decay, beta, initial);
}

namespace chunk_wy_detail {

inline constexpr auto kNaxHeader = R"metal(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
)metal";

// Fused Step 1 (F16-SCALED): pads tail rows, repacks q/k into contiguous [Hk, N_c, 64, 128] half,
// and computes shared Hk=16 KK = K @ K^T and QK = Q @ K^T via NAX matmul2d in one pass.
inline constexpr auto kGramNaxF16Source = R"metal(
    const int c = int(threadgroup_position_in_grid.x);
    const int hk = int(threadgroup_position_in_grid.y);
    const int lid = int(thread_position_in_threadgroup.x);
    const int sg = int(simdgroup_index_in_threadgroup);
    const int rows = params[0];
    const int num_chunks = params[1];
    const int r_base = sg * 16;

    threadgroup half K_smem[64 * 128];

    const size_t hk_c = size_t(hk) * size_t(num_chunks) + size_t(c);
    const size_t qk_dst = hk_c * (64u * 128u);
    for (int r = 0; r < 64; ++r) {
        const int tr = c * 64 + r;
        const size_t dst = size_t(r) * 128u + size_t(lid);
        if (tr < rows) {
            const size_t src = (size_t(tr) * size_t(KeyHeads) + size_t(hk)) * 128u + size_t(lid);
            const half kv = half(k[src]);
            const half qv = half(q[src]);
            K_smem[dst] = kv;
            k_h[qk_dst + dst] = kv;
            q_h[qk_dst + dst] = qv;
        } else {
            K_smem[dst] = half(0.0f);
            k_h[qk_dst + dst] = half(0.0f);
            q_h[qk_dst + dst] = half(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    using Extents = metal::dextents<int32_t, 2>;
    using Strides = metal::array<int32_t, 2>;
    using DevH = metal::tensor<device half, Extents, metal::tensor_inline>;
    using ShH = metal::tensor<threadgroup half, Extents, metal::tensor_inline>;

    constexpr auto acc_mode = mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 64, 64, false, true, true, acc_mode);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;

    ShH k_all_lo(&K_smem[0], Extents(64, 64), Strides{1, 128});
    ShH k_all_hi(&K_smem[64], Extents(64, 64), Strides{1, 128});
    ShH k_sg_lo(&K_smem[r_base * 128], Extents(64, 16), Strides{1, 128});
    ShH k_sg_hi(&K_smem[r_base * 128 + 64], Extents(64, 16), Strides{1, 128});

    auto kk_acc = op.template get_destination_cooperative_tensor<ShH, ShH, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < kk_acc.get_capacity(); ++i) kk_acc[i] = 0.0f;
    op.run(k_sg_lo, k_all_lo, kk_acc);
    op.run(k_sg_hi, k_all_hi, kk_acc);

    const device half* q_sg_ptr = q_h + qk_dst + size_t(r_base) * 128u;
    DevH q_sg_lo((device half*)q_sg_ptr, Extents(64, 16), Strides{1, 128});
    DevH q_sg_hi((device half*)q_sg_ptr + 64, Extents(64, 16), Strides{1, 128});
    auto qk_acc = op.template get_destination_cooperative_tensor<DevH, ShH, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < qk_acc.get_capacity(); ++i) qk_acc[i] = 0.0f;
    op.run(q_sg_lo, k_all_lo, qk_acc);
    op.run(q_sg_hi, k_all_hi, qk_acc);

    const size_t gram_base = hk_c * 4096u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < kk_acc.get_capacity(); ++i) {
        if (kk_acc.is_valid_element(i)) {
            const auto idx = kk_acc.get_multidimensional_index(i);
            const size_t pos = gram_base + size_t(r_base + int(idx[1])) * 64u + size_t(idx[0]);
            kk[pos] = half(kk_acc[i]);
            qk[pos] = half(qk_acc[i]);
        }
    }
)metal";

// Fused Step 2 + Step 3 (W = T_k @ K_h): per-(hv, c) decay products, block 16->32->64 NAX inversion,
// writes M_out, T_v, gamma_in, gamma_out, gamma_total, and W directly from T_k in TG SRAM.
inline constexpr auto kPrepNaxSource = R"metal(
    const int c = int(threadgroup_position_in_grid.x);
    const int hv = int(threadgroup_position_in_grid.y);
    const int lid = int(thread_position_in_threadgroup.x);
    const int sg = int(simdgroup_index_in_threadgroup);
    const int lane = int(thread_index_in_simdgroup);
    const int hk = hv / (ValueHeads / KeyHeads);
    const int rows = params[0];
    const int num_chunks = params[1];

    threadgroup half T_smem[64 * 64];
    threadgroup half Tmp_smem[32 * 32];
    threadgroup float D_smem[4][16][17];
    threadgroup float g_smem[64];
    threadgroup float beta_smem[64];
    threadgroup float gamma_in_smem[64];

    if (lid < 64) {
        const int t_idx = c * 64 + lid;
        g_smem[lid] = (t_idx < rows) ? decay[size_t(t_idx) * size_t(ValueHeads) + size_t(hv)] : 1.0f;
        beta_smem[lid] = (t_idx < rows) ? float(beta[size_t(t_idx) * size_t(ValueHeads) + size_t(hv)]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const size_t hk_c = size_t(hk) * size_t(num_chunks) + size_t(c);
    const size_t kk_base = hk_c * 4096u;
    const size_t hv_c = size_t(hv) * size_t(num_chunks) + size_t(c);
    const size_t m_base = hv_c * 4096u;

    // Coalesced column-j recurrence for G[i, j] = prod_{m=j+1..i} g_m (first 64 threads).
    if (lid < 64) {
        const int j = lid;
        const int blk_j = j >> 4;
        const int lj = j & 15;
        float g_col = 0.0f;
        for (int i = 0; i < 64; ++i) {
            const size_t off = size_t(i) * 64u + size_t(j);
            const int blk_i = i >> 4;
            const int li = i & 15;
            if (i < j) {
                m_out[m_base + off] = half(0.0f);
                T_smem[off] = half(0.0f);
                if (blk_i == blk_j) {
                    D_smem[blk_i][li][lj] = 0.0f;
                }
            } else if (i == j) {
                g_col = 1.0f;
                m_out[m_base + off] = half(float(qk[kk_base + off]));
                T_smem[off] = half(1.0f);
                D_smem[blk_i][li][lj] = 1.0f;
            } else {
                g_col *= g_smem[i];
                m_out[m_base + off] = half(g_col * float(qk[kk_base + off]));
                const float a_ij = beta_smem[i] * g_col * float(kk[kk_base + off]);
                T_smem[off] = half(a_ij);
                if (blk_i == blk_j) {
                    D_smem[blk_i][li][lj] = a_ij;
                }
            }
            if (j == 0) {
                const float gin = g_smem[0] * g_col;
                gamma_in_smem[i] = gin;
                gamma_in[hv_c * 64u + size_t(i)] = gin;
            }
        }
        gamma_out[hv_c * 64u + size_t(j)] = g_col;
        if (j == 0) {
            gamma_total[hv_c] = g_smem[0] * g_col;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage A: Invert all four 16x16 diagonal blocks in parallel in FP32 (zero TG barriers).
    for (int r = 1; r < 16; ++r) {
        const float a_rl = (lane < 16) ? D_smem[sg][r][lane] : 0.0f;
        float acc = -a_rl;
        for (int m = 1; m < r; ++m) {
            const float a_rm = simd_shuffle(a_rl, ushort(m));
            if (lane < m) {
                acc -= a_rm * D_smem[sg][m][lane];
            }
        }
        if (lane < r) {
            D_smem[sg][r][lane] = acc;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int idx = lane; idx < 256; idx += 32) {
        const int r = idx >> 4;
        const int col = idx & 15;
        T_smem[(sg * 16 + r) * 64 + (sg * 16 + col)] = half(D_smem[sg][r][col]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    using Extents = metal::dextents<int32_t, 2>;
    using Strides = metal::array<int32_t, 2>;
    using DevT = metal::tensor<device half, Extents, metal::tensor_inline>;
    using ShT = metal::tensor<threadgroup half, Extents, metal::tensor_inline>;
    constexpr auto acc_mode = mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate;

    // Stage B: Merge 16x16 -> 32x32.
    if (sg < 2) {
        constexpr auto d16 = mpp::tensor_ops::matmul2d_descriptor(16, 16, 16, false, false, true, acc_mode);
        mpp::tensor_ops::matmul2d<d16, metal::execution_simdgroup> op16;
        const int b0 = sg * 32;
        const int b1 = b0 + 16;
        ShT a10(&T_smem[b1 * 64 + b0], Extents(16, 16), Strides{1, 64});
        ShT t00(&T_smem[b0 * 64 + b0], Extents(16, 16), Strides{1, 64});
        ShT t11(&T_smem[b1 * 64 + b1], Extents(16, 16), Strides{1, 64});
        auto tmp = op16.template get_destination_cooperative_tensor<ShT, ShT, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < tmp.get_capacity(); ++i) tmp[i] = 0.0f;
        op16.run(a10, t00, tmp);

        threadgroup half* tmp_ptr = &Tmp_smem[sg * 256];
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < tmp.get_capacity(); ++i) {
            if (tmp.is_valid_element(i)) {
                const auto idx = tmp.get_multidimensional_index(i);
                tmp_ptr[int(idx[1]) * 16 + int(idx[0])] = half(tmp[i]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        ShT tmp_t(tmp_ptr, Extents(16, 16), Strides{1, 16});
        auto t10 = op16.template get_destination_cooperative_tensor<ShT, ShT, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < t10.get_capacity(); ++i) t10[i] = 0.0f;
        op16.run(t11, tmp_t, t10);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < t10.get_capacity(); ++i) {
            if (t10.is_valid_element(i)) {
                const auto idx = t10.get_multidimensional_index(i);
                T_smem[(b1 + int(idx[1])) * 64 + (b0 + int(idx[0]))] = half(-t10[i]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage C: Merge 32x32 -> 64x64 using all 4 simdgroups (16x16 quadrants).
    {
        constexpr auto d32 = mpp::tensor_ops::matmul2d_descriptor(16, 16, 32, false, false, true, acc_mode);
        mpp::tensor_ops::matmul2d<d32, metal::execution_simdgroup> op32;
        const int qr = (sg >> 1) * 16;
        const int qc = (sg & 1) * 16;
        ShT abl(&T_smem[(32 + qr) * 64 + 0], Extents(32, 16), Strides{1, 64});
        ShT ttop(&T_smem[qc], Extents(16, 32), Strides{1, 64});
        auto tmp = op32.template get_destination_cooperative_tensor<ShT, ShT, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < tmp.get_capacity(); ++i) tmp[i] = 0.0f;
        op32.run(abl, ttop, tmp);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < tmp.get_capacity(); ++i) {
            if (tmp.is_valid_element(i)) {
                const auto idx = tmp.get_multidimensional_index(i);
                Tmp_smem[(qr + int(idx[1])) * 32 + (qc + int(idx[0]))] = half(tmp[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ShT tbot(&T_smem[(32 + qr) * 64 + 32], Extents(32, 16), Strides{1, 64});
        ShT tmp_t(&Tmp_smem[qc], Extents(16, 32), Strides{1, 32});
        auto tbl = op32.template get_destination_cooperative_tensor<ShT, ShT, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < tbl.get_capacity(); ++i) tbl[i] = 0.0f;
        op32.run(tbot, tmp_t, tbl);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < tbl.get_capacity(); ++i) {
            if (tbl.is_valid_element(i)) {
                const auto idx = tbl.get_multidimensional_index(i);
                T_smem[(32 + qr + int(idx[1])) * 64 + (qc + int(idx[0]))] = half(-tbl[i]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Write T_v and transform T_smem in-place into T_k = T @ diag(beta * gamma_in).
    for (int idx = lid; idx < 4096; idx += 128) {
        const int col = idx & 63;
        const float t_val = float(T_smem[idx]);
        const float b_j = beta_smem[col];
        t_v[m_base + size_t(idx)] = bfloat(t_val * b_j);
        T_smem[idx] = half(t_val * b_j * gamma_in_smem[col]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Fused W = T_k @ K_h directly from T_smem (eliminates T_k DRAM buffer and Step 3 launch!).
    constexpr auto w_desc = mpp::tensor_ops::matmul2d_descriptor(16, 64, 64, false, false, true, acc_mode);
    mpp::tensor_ops::matmul2d<w_desc, metal::execution_simdgroup> w_op;
    const int r_base = sg * 16;
    const size_t kh_off = hk_c * (64u * 128u);
    const size_t w_off = hv_c * (64u * 128u);
    ShT tk_sg(&T_smem[r_base * 64], Extents(64, 16), Strides{1, 64});
    DevT kh_lo((device half*)k_h + kh_off, Extents(64, 64), Strides{1, 128});
    DevT kh_hi((device half*)k_h + kh_off + 64, Extents(64, 64), Strides{1, 128});
    auto w0 = w_op.template get_destination_cooperative_tensor<ShT, DevT, float>();
    auto w1 = w_op.template get_destination_cooperative_tensor<ShT, DevT, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < w0.get_capacity(); ++i) { w0[i] = 0.0f; w1[i] = 0.0f; }
    w_op.run(tk_sg, kh_lo, w0);
    w_op.run(tk_sg, kh_hi, w1);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < w0.get_capacity(); ++i) {
        if (w0.is_valid_element(i)) {
            const auto idx = w0.get_multidimensional_index(i);
            const size_t row_off = w_off + size_t(r_base + int(idx[1])) * 128u + size_t(idx[0]);
            w_out[row_off] = half(w0[i]);
            w_out[row_off + 64u] = half(w1[i]);
        }
    }
)metal";

inline constexpr auto kStateNaxF16ScaledSource = R"metal(
    const int dv_block = int(threadgroup_position_in_grid.x);
    const int hv = int(threadgroup_position_in_grid.y);
    const int hk = hv / (ValueHeads / KeyHeads);
    const int lid = int(thread_position_in_threadgroup.x);
    const int sg = int(simdgroup_index_in_threadgroup);
    const int lane = int(thread_index_in_simdgroup);
    const int rows = params[0];
    const int num_chunks = params[1];
    const int dv0 = dv_block * 32;
    const int r_base = sg * 16;
    const int dk_base = sg * 32;

    // FP32 state S_tile lives in register cooperative tensor s_reg.
    // S_h (8 KiB) and (U_h 4 KiB + Ug_h 4 KiB) alias shared_buf; V_smem (4 KiB) caches strided v once per TG.
    // Total TG SRAM: 8 + 4 + 0.5 = 12.5 KiB (<= 16 KiB -> 2+ TGs/core).
    threadgroup half shared_buf[32 * 128];
    threadgroup half* const S_h_smem = &shared_buf[0];
    threadgroup half* const U_h_smem = &shared_buf[0];
    threadgroup half* const Ug_h_smem = &shared_buf[64 * 32];
    threadgroup bfloat V_smem[64 * 32];
    threadgroup float g_in_smem[64];
    threadgroup float g_out_smem[64];
    threadgroup float reduce_smem[4];

    using Extents = metal::dextents<int32_t, 2>;
    using Strides = metal::array<int32_t, 2>;
    using DevH = metal::tensor<device half, Extents, metal::tensor_inline>;
    using DevBf = metal::tensor<device bfloat, Extents, metal::tensor_inline>;
    using ShH = metal::tensor<threadgroup half, Extents, metal::tensor_inline>;
    using ShBf = metal::tensor<threadgroup bfloat, Extents, metal::tensor_inline>;

    constexpr auto acc_mode = mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate;
    constexpr auto ws_desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 64, false, true, true, acc_mode);
    constexpr auto mu_desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 64, false, false, true, acc_mode);
    constexpr auto uk_desc = mpp::tensor_ops::matmul2d_descriptor(32, 32, 64, true, false, true, acc_mode);

    mpp::tensor_ops::matmul2d<ws_desc, metal::execution_simdgroup> ws_op;
    mpp::tensor_ops::matmul2d<mu_desc, metal::execution_simdgroup> mu_op;
    mpp::tensor_ops::matmul2d<uk_desc, metal::execution_simdgroup> uk_op;

    ShH s_lo(&S_h_smem[0], Extents(64, 32), Strides{1, 128});
    ShH s_hi(&S_h_smem[64], Extents(64, 32), Strides{1, 128});
    ShH u_sh(&U_h_smem[0], Extents(32, 64), Strides{1, 32});
    ShH ug_sh(&Ug_h_smem[0], Extents(32, 64), Strides{1, 32});
    ShBf v_sh(&V_smem[0], Extents(32, 64), Strides{1, 32});

    const size_t state_base = (size_t(hv) * 128u + size_t(dv0)) * 128u;
    auto s_reg = uk_op.template get_destination_cooperative_tensor<ShH, DevH, float>();
    float local_s_max = 0.0f;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < s_reg.get_capacity(); ++i) {
        if (s_reg.is_valid_element(i)) {
            const auto idx = s_reg.get_multidimensional_index(i);
            const float val = initial[state_base + size_t(idx[1]) * 128u + size_t(dk_base + int(idx[0]))];
            s_reg[i] = val;
            local_s_max = max(local_s_max, fabs(val));
        } else {
            s_reg[i] = 0.0f;
        }
    }
    local_s_max = simd_max(local_s_max);
    if (lane == 0) reduce_smem[sg] = local_s_max;
    // Prefetch chunk 0 V_smem [64, 32] cooperatively (32 threads per row x 4 rows per step = 16 rows/thread).
    for (int idx = lid; idx < 64 * 32; idx += 128) {
        const int r = idx >> 5;
        const int d = idx & 31;
        V_smem[idx] = (r < rows)
            ? v_pad[(size_t(r) * size_t(ValueHeads) + size_t(hv)) * 128u + size_t(dv0 + d)]
            : bfloat(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s_max = max(max(reduce_smem[0], reduce_smem[1]), max(reduce_smem[2], reduce_smem[3]));
    float s_scale = (s_max > 1e-30f) ? (s_max / 4096.0f) : 1.0f;
    float inv_s_scale = 1.0f / s_scale;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < s_reg.get_capacity(); ++i) {
        if (s_reg.is_valid_element(i)) {
            const auto idx = s_reg.get_multidimensional_index(i);
            S_h_smem[int(idx[1]) * 128 + dk_base + int(idx[0])] = half(s_reg[i] * inv_s_scale);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const size_t hv_chunks = size_t(hv) * size_t(num_chunks);
    const size_t hk_chunks = size_t(hk) * size_t(num_chunks);
    for (int c = 0; c < num_chunks; ++c) {
        const size_t hv_c = hv_chunks + size_t(c);
        const size_t hk_c = hk_chunks + size_t(c);
        const size_t d_off = hv_c * (64u * 128u);
        const size_t qk_off = hk_c * (64u * 128u);
        const size_t m_off = hv_c * 4096u;
        if (lid < 64) {
            g_in_smem[lid] = gamma_in[hv_c * 64u + size_t(lid)];
            g_out_smem[lid] = gamma_out[hv_c * 64u + size_t(lid)];
        }

        const device half* w_sg = w + d_off + size_t(r_base) * 128u;
        const device bfloat* tv_sg = t_v + m_off + size_t(r_base) * 64u;
        const device half* q_sg = q_h + qk_off + size_t(r_base) * 128u;
        const device half* k_sg = k_h + qk_off + size_t(dk_base);
        const device half* m_sg = m_out + m_off + size_t(r_base) * 64u;

        // 1a. U0_c = T_v @ V_smem (cached once per TG, zero 4x strided DRAM reads!)
        auto u0_acc = mu_op.template get_destination_cooperative_tensor<DevBf, ShBf, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < u0_acc.get_capacity(); ++i) u0_acc[i] = 0.0f;
        DevBf tv_t((device bfloat*)tv_sg, Extents(64, 16), Strides{1, 64});
        mu_op.run(tv_t, v_sh, u0_acc);

        // 1b. W_c @ S_h^T
        auto u_acc = ws_op.template get_destination_cooperative_tensor<DevH, ShH, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < u_acc.get_capacity(); ++i) u_acc[i] = 0.0f;
        DevH w_lo((device half*)w_sg, Extents(64, 16), Strides{1, 128});
        DevH w_hi((device half*)w_sg + 64, Extents(64, 16), Strides{1, 128});
        ws_op.run(w_lo, s_lo, u_acc);
        ws_op.run(w_hi, s_hi, u_acc);

        // 2. Y_inter = (Q_c @ S_h^T) * s_scale
        auto y_acc = ws_op.template get_destination_cooperative_tensor<DevH, ShH, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < y_acc.get_capacity(); ++i) y_acc[i] = 0.0f;
        DevH q_lo((device half*)q_sg, Extents(64, 16), Strides{1, 128});
        DevH q_hi((device half*)q_sg + 64, Extents(64, 16), Strides{1, 128});
        ws_op.run(q_lo, s_lo, y_acc);
        ws_op.run(q_hi, s_hi, y_acc);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < u_acc.get_capacity(); ++i) {
            if (u_acc.is_valid_element(i)) {
                const auto idx = u_acc.get_multidimensional_index(i);
                const int r = int(idx[1]);
                const int d = int(idx[0]);
                const float u_val = u0_acc[i] - u_acc[i] * s_scale;
                const int pos = (r_base + r) * 32 + d;
                U_h_smem[pos] = half(u_val);
                Ug_h_smem[pos] = half(u_val * g_out_smem[r_base + r]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Y_c = diag(gamma_in) @ Y_inter + M_c @ U_h
        auto m_acc = mu_op.template get_destination_cooperative_tensor<DevH, ShH, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < m_acc.get_capacity(); ++i) m_acc[i] = 0.0f;
        DevH m_t((device half*)m_sg, Extents(64, 16), Strides{1, 64});
        mu_op.run(m_t, u_sh, m_acc);

        const int t_base = c * 64 + r_base;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < y_acc.get_capacity(); ++i) {
            if (y_acc.is_valid_element(i)) {
                const auto idx = y_acc.get_multidimensional_index(i);
                const int r = int(idx[1]);
                const int d = int(idx[0]);
                const int tr = t_base + r;
                if (tr < rows) {
                    const float y_val = (y_acc[i] * s_scale) * g_in_smem[r_base + r] + m_acc[i];
                    output[(size_t(tr) * size_t(ValueHeads) + size_t(hv)) * 128u + size_t(dv0 + d)] =
                        bfloat(y_val);
                }
            }
        }

        // 4. S_reg = gamma_total * S_reg + Ug_h^T @ K_c (strict FP32 in registers!)
        const float g_tot = gamma_total[hv_c];
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s_reg.get_capacity(); ++i) {
            s_reg[i] *= g_tot;
        }
        DevH k_t((device half*)k_sg, Extents(32, 64), Strides{1, 128});
        uk_op.run(ug_sh, k_t, s_reg);

        if (c + 1 < num_chunks) {
            float next_s_max = 0.0f;
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < s_reg.get_capacity(); ++i) {
                if (s_reg.is_valid_element(i)) {
                    next_s_max = max(next_s_max, fabs(s_reg[i]));
                }
            }
            next_s_max = simd_max(next_s_max);
            if (lane == 0) reduce_smem[sg] = next_s_max;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            s_max = max(max(reduce_smem[0], reduce_smem[1]), max(reduce_smem[2], reduce_smem[3]));
            s_scale = (s_max > 1e-30f) ? (s_max / 4096.0f) : 1.0f;
            inv_s_scale = 1.0f / s_scale;
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < s_reg.get_capacity(); ++i) {
                if (s_reg.is_valid_element(i)) {
                    const auto idx = s_reg.get_multidimensional_index(i);
                    S_h_smem[int(idx[1]) * 128 + dk_base + int(idx[0])] = half(s_reg[i] * inv_s_scale);
                }
            }
            // Prefetch next chunk's V_smem [64, 32] cooperatively before barrier 4.
            const int next_t0 = (c + 1) * 64;
            for (int idx = lid; idx < 64 * 32; idx += 128) {
                const int tr = next_t0 + (idx >> 5);
                const int d = idx & 31;
                V_smem[idx] = (tr < rows)
                    ? v_pad[(size_t(tr) * size_t(ValueHeads) + size_t(hv)) * 128u + size_t(dv0 + d)]
                    : bfloat(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < s_reg.get_capacity(); ++i) {
        if (s_reg.is_valid_element(i)) {
            const auto idx = s_reg.get_multidimensional_index(i);
            next[state_base + size_t(idx[1]) * 128u + size_t(dk_base + int(idx[0]))] = s_reg[i];
        }
    }
)metal";

inline std::vector<Array> run_chunk_wy(const Array& q, const Array& k, const Array& v,
                                       const Array& decay, const Array& beta, const Array& initial) {
    static const auto gram_f16_kernel = vf::metal_kernel(
        "vf_gdn_wy_gram_nax_f16",
        {"q", "k", "params"},
        {"q_h", "k_h", "kk", "qk"},
        kGramNaxF16Source, kNaxHeader);
    static const auto prep_kernel = vf::metal_kernel(
        "vf_gdn_wy_prep_nax_f16",
        {"kk", "qk", "k_h", "decay", "beta", "params"},
        {"w_out", "t_v", "m_out", "gamma_in", "gamma_out", "gamma_total"},
        kPrepNaxSource, kNaxHeader);
    static const auto state_kernel = vf::metal_kernel(
        "vf_gdn_wy_state_nax_f16",
        {"w", "t_v", "v_pad", "q_h", "k_h", "m_out", "gamma_in", "gamma_out", "gamma_total", "initial", "params"},
        {"output", "next"},
        kStateNaxF16ScaledSource, kNaxHeader);

    const int rows = q.shape(1);
    const int hv = v.shape(2);
    const int num_chunks = (rows + 63) / 64;
    const std::array<int32_t, 8> p{rows, num_chunks, 0, 0, 0, 0, 0, 0};
    const Array params(p.data(), {8}, mx::int32);

    auto gram = gram_f16_kernel(
        {q, k, params},
        {{key_heads, num_chunks, 64, dim}, {key_heads, num_chunks, 64, dim},
         {key_heads, num_chunks, 64, 64}, {key_heads, num_chunks, 64, 64}},
        {mx::float16, mx::float16, mx::float16, mx::float16},
        {128 * num_chunks, key_heads, 1}, {128, 1, 1},
        {{"KeyHeads", key_heads}},
        std::nullopt, false, {});

    auto prep = prep_kernel(
        {gram[2], gram[3], gram[1], decay, beta, params},
        {{hv, num_chunks, 64, dim}, {hv, num_chunks, 64, 64}, {hv, num_chunks, 64, 64},
         {hv, num_chunks, 64}, {hv, num_chunks, 64}, {hv, num_chunks}},
        {mx::float16, mx::bfloat16, mx::float16, mx::float32, mx::float32, mx::float32},
        {128 * num_chunks, hv, 1}, {128, 1, 1},
        {{"KeyHeads", key_heads}, {"ValueHeads", hv}},
        std::nullopt, false, {});

    return state_kernel(
        {prep[0], prep[1], v, gram[0], gram[1], prep[2], prep[3], prep[4], prep[5], initial, params},
        {v.shape(), initial.shape()},
        {q.dtype(), mx::float32},
        {128 * (dim / 32), hv, 1}, {128, 1, 1},
        {{"KeyHeads", key_heads}, {"ValueHeads", hv}},
        std::nullopt, false, {});
}

}  // namespace chunk_wy_detail

inline std::vector<Array> chunk_wy(const Array& q, const Array& k, const Array& v,
                                   const Array& decay, const Array& beta, const Array& initial) {
    ++chunk_wy_calls;
    return chunk_wy_detail::run_chunk_wy(q, k, v, decay, beta, initial);
}

}  // namespace vf::gdn
