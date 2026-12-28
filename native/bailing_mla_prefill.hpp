#pragma once

// Fused paged Flash-MLA prefill for Ling-3.2 (air H=32 and flash H=64).
// Expands each KV sub-page with a single batched GEMM into head-contiguous
// [H, sub_rows, 256] BF16 storage capped at 64 MiB, shares k_pe across all
// heads inside the Metal kernel without broadcast copies, and runs strict FP32
// online softmax with zero score materialization in DRAM.

#include "stream_sync.hpp"
#include "bailing_kda.hpp"
#include "bailing_state.hpp"
#include "metal_kernel.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vf::bailing {

inline std::atomic<uint64_t>& bailing_mla_flash_post_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t bailing_mla_flash_post_dispatch_count() {
    return bailing_mla_flash_post_dispatch_counter().load(std::memory_order_relaxed);
}

inline std::atomic<uint64_t>& bailing_mla_flash_post_lanes_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t bailing_mla_flash_post_lanes_dispatch_count() {
    return bailing_mla_flash_post_lanes_dispatch_counter().load(std::memory_order_relaxed);
}

inline bool mla_prefill_flash_supported(int nope_dim, int rope_dim, int v_dim) {
    return nope_dim == 128 && rope_dim == 64 && v_dim == 128 &&
           mx::default_device() == mx::Device::gpu &&
           vf::bfloat_simdgroup_matrix_supported();
}

namespace mla_prefill_detail {

inline constexpr int kBlockQ = 64;
inline constexpr int kNumSimdgroups = 4;
inline constexpr int kThreadsPerTg = kNumSimdgroups * 32;

// VESPERFORGE_BAILING_MLA_PREFILL_UNMASKED=0 disables the pure-past unmasked
// score fast path and unit-alpha rescale skip for A/B control runs.
inline bool bailing_mla_prefill_unmasked_enabled() {
    if (const char* env = std::getenv("VESPERFORGE_BAILING_MLA_PREFILL_UNMASKED");
        env != nullptr && env[0] != '\0') {
        return std::atoi(env) != 0;
    }
    return true;
}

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
// Reads head-contiguous [H, sub_rows, 256] KV directly into NAX matmul2d with
// BK=64, register-level FP32 online softmax, zero TG SRAM, and execution-only
// mem_none barriers to keep all 4 simdgroups lockstep in L1 cache.
inline constexpr auto kFlashMlaStepNaxSource = R"metal(
    constexpr int BQ = 64;
    constexpr int BK = 64;
    constexpr int D_NOPE = 128;
    constexpr int D_ROPE = 64;
    constexpr int D_V = 128;
    constexpr int KV_STRIDE = 256;

    const int seq_q = params[1];
    const int sub_rows = params[2];
    const int sub_start = params[3];
    const int start_pos = params[4];
    const int first_page = params[5];
    const float scale = scale_buf[0];

    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int head = int(threadgroup_position_in_grid.x);
    const int q_block = int(threadgroup_position_in_grid.y);

    const int q_tg_start = q_block * BQ;
    const int q_tg_end = min(q_tg_start + BQ, seq_q) - 1;
    const int q_sg = q_tg_start + int(sg) * 16;
    const bool sg_active = (q_sg < seq_q);
    const int q_valid = sg_active ? min(16, seq_q - q_sg) : 0;

    // NAX 16xN cooperative tensor lane-to-row mapping: each lane owns two rows
    // (r0 in 0..7 and r1 = r0 + 8) and reduces across the 4 lanes differing in
    // lane bits 0 and 3 (xor masks 1 and 8).
    const int r0 = int(((lane >> 2) & 4u) | ((lane >> 1) & 3u));
    const int r1 = r0 + 8;
    const bool valid0 = (r0 < q_valid);
    const bool valid1 = (r1 < q_valid);

    using Extents = metal::dextents<int32_t, 2>;
    using Strides = metal::array<int32_t, 2>;
    using DevBf = metal::tensor<device bfloat, Extents, metal::tensor_inline>;

    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, BK, 64, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;

    constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 64, BK, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;

    // Dedicated K=32 descriptors for partial tails with k_tile_valid <= 32 so
    // the second K=32 hardware sub-tile of BK=64 cannot read unmasked tail memory
    // beyond k_tile_valid (guards against 0 * NaN = NaN on recycled Metal buffers).
    constexpr auto qk32_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 64, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<qk32_desc, metal::execution_simdgroup> qk32_op;

    constexpr auto pv32_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 64, 32, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<pv32_desc, metal::execution_simdgroup> pv32_op;

    const device bfloat* qn_ptr =
        sg_active ? (q_nope + (size_t(head) * size_t(seq_q) + size_t(q_sg)) * D_NOPE) : q_nope;
    const device bfloat* qp_ptr =
        sg_active ? (q_pe + (size_t(head) * size_t(seq_q) + size_t(q_sg)) * D_ROPE) : q_pe;
    const device bfloat* kv_head =
        kv_exp + size_t(head) * size_t(sub_rows) * KV_STRIDE;

    DevBf kv_proto((device bfloat*)kv_head, Extents(KV_STRIDE, max(sub_rows, 1)), Strides{1, KV_STRIDE});

    using VSlice = decltype(kv_proto.template slice<64, BK>(0, 0));

    auto p_reg = pv_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto p32_reg = pv32_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    using PReg = metal::remove_addrspace_t<decltype(p_reg)>;
    auto o0 = pv_op.template get_destination_cooperative_tensor<PReg, VSlice, float>();
    auto o1 = pv_op.template get_destination_cooperative_tensor<PReg, VSlice, float>();

    float m_row[2] = {-INFINITY, -INFINITY};
    float l_row[2] = {0.0f, 0.0f};
    const size_t ml_base = size_t(head) * size_t(seq_q) + size_t(q_sg);

    if (first_page != 0 || !sg_active) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
            o0[i] = 0.0f;
            o1[i] = 0.0f;
        }
    } else {
        if (valid0) {
            m_row[0] = in_m[ml_base + size_t(r0)];
            l_row[0] = in_l[ml_base + size_t(r0)];
        }
        if (valid1) {
            m_row[1] = in_m[ml_base + size_t(r1)];
            l_row[1] = in_l[ml_base + size_t(r1)];
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
            if (o0.is_valid_element(i)) {
                const auto idx = o0.get_multidimensional_index(i);
                const int r = int(idx[1]);
                const int c = int(idx[0]);
                if (r < q_valid) {
                    const size_t base = (ml_base + size_t(r)) * D_V;
                    o0[i] = in_o[base + c];
                    o1[i] = in_o[base + 64 + c];
                } else {
                    o0[i] = 0.0f;
                    o1[i] = 0.0f;
                }
            }
        }
    }

    // Uniform TG-wide K limit so mem_none barriers never diverge across simdgroups.
    const int k_limit = UNMASKED
        ? sub_rows
        : min(sub_rows, max(0, start_pos + q_tg_end - sub_start + 1));
    const int sg_q_max_pos = start_pos + q_sg + q_valid - 1;
    const float scale_log2 = scale * 1.4426950408889634f;
    const int q_pos0 = start_pos + q_sg + r0;
    const int q_pos1 = start_pos + q_sg + r1;

    for (int k_off = 0; k_off < k_limit; k_off += BK) {
        // Keep all 4 simdgroups lockstep on the same 32 KiB KV tile in L1 cache.
        threadgroup_barrier(mem_flags::mem_none);

        const int k_tile_valid = min(BK, k_limit - k_off);
        const bool sg_work = UNMASKED
            ? sg_active
            : (sg_active && (sub_start + k_off <= sg_q_max_pos));
        const device bfloat* kv_tile_ptr = kv_head + size_t(k_off) * KV_STRIDE;

        auto run_tile = [&](auto& cur_qk, auto& cur_pv, auto& cur_p) {
            if (sg_work) {
                const device bfloat* kp_tile_ptr = k_pe + size_t(k_off) * D_ROPE;

                // Compute S = Q_nope @ K_nope^T + Q_pe @ K_pe^T directly from L1/L2 device tensors.
                auto s_acc = cur_qk.template get_destination_cooperative_tensor<DevBf, DevBf, float>();
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
                    s_acc[i] = 0.0f;
                }

                DevBf kn_lo((device bfloat*)kv_tile_ptr, Extents(64, k_tile_valid), Strides{1, KV_STRIDE});
                DevBf kn_hi((device bfloat*)kv_tile_ptr + 64, Extents(64, k_tile_valid), Strides{1, KV_STRIDE});
                DevBf kp_sl((device bfloat*)kp_tile_ptr, Extents(64, k_tile_valid), Strides{1, D_ROPE});
                DevBf qn_lo((device bfloat*)qn_ptr, Extents(64, q_valid), Strides{1, D_NOPE});
                DevBf qn_hi((device bfloat*)qn_ptr + 64, Extents(64, q_valid), Strides{1, D_NOPE});
                DevBf qp_sl((device bfloat*)qp_ptr, Extents(64, q_valid), Strides{1, D_ROPE});
                cur_qk.run(qn_lo, kn_lo, s_acc);
                cur_qk.run(qn_hi, kn_hi, s_acc);
                cur_qk.run(qp_sl, kp_sl, s_acc);

                // Register-level FP32 online softmax directly from s_acc into cur_p.
                float m_tile[2] = {-INFINITY, -INFINITY};
                if constexpr (UNMASKED) {
                    if (q_valid == 16 && k_tile_valid == BK) {
                        #pragma clang loop unroll(full)
                        for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
                            const auto idx = s_acc.get_multidimensional_index(i);
                            const int slot = (int(idx[1]) >= 8) ? 1 : 0;
                            const float val = s_acc[i] * scale_log2;
                            s_acc[i] = val;
                            m_tile[slot] = max(m_tile[slot], val);
                        }
                    } else {
                        #pragma clang loop unroll(full)
                        for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
                            const auto idx = s_acc.get_multidimensional_index(i);
                            const int r = int(idx[1]);
                            const int c = int(idx[0]);
                            const int slot = (r >= 8) ? 1 : 0;
                            const bool rv = (slot == 0) ? valid0 : valid1;
                            const float val = (rv && c < k_tile_valid)
                                ? (s_acc[i] * scale_log2)
                                : -INFINITY;
                            s_acc[i] = val;
                            m_tile[slot] = max(m_tile[slot], val);
                        }
                    }
                } else {
                    #pragma clang loop unroll(full)
                    for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
                        const auto idx = s_acc.get_multidimensional_index(i);
                        const int r = int(idx[1]);
                        const int c = int(idx[0]);
                        const int slot = (r >= 8) ? 1 : 0;
                        const bool rv = (slot == 0) ? valid0 : valid1;
                        const int q_pos = (slot == 0) ? q_pos0 : q_pos1;
                        const int k_global = sub_start + k_off + c;
                        const float val = (rv && c < k_tile_valid && k_global <= q_pos)
                            ? (s_acc[i] * scale_log2)
                            : -INFINITY;
                        s_acc[i] = val;
                        m_tile[slot] = max(m_tile[slot], val);
                    }
                }

                float safe_m[2];
                float alpha[2];
                #pragma clang loop unroll(full)
                for (int s = 0; s < 2; ++s) {
                    float mt = m_tile[s];
                    mt = max(mt, simd_shuffle_xor(mt, ushort(1)));
                    mt = max(mt, simd_shuffle_xor(mt, ushort(8)));
                    const float m_old = m_row[s];
                    const float m_new = max(m_old, mt);
                    const float sm = isfinite(m_new) ? m_new : 0.0f;
                    const float al = isfinite(m_old) ? fast::exp2(m_old - sm) : 0.0f;
                    m_row[s] = m_new;
                    l_row[s] *= al;
                    safe_m[s] = sm;
                    alpha[s] = al;
                }

                float l_tile[2] = {0.0f, 0.0f};
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
                    const auto idx = s_acc.get_multidimensional_index(i);
                    const int slot = (int(idx[1]) >= 8) ? 1 : 0;
                    const float val = s_acc[i];
                    const float p = isfinite(val) ? fast::exp2(val - safe_m[slot]) : 0.0f;
                    l_tile[slot] += p;
                    cur_p[i] = bfloat(p);
                }

                #pragma clang loop unroll(full)
                for (int s = 0; s < 2; ++s) {
                    float lt = l_tile[s];
                    lt += simd_shuffle_xor(lt, ushort(1));
                    lt += simd_shuffle_xor(lt, ushort(8));
                    l_row[s] += lt;
                }

                if (!ALPHA_SKIP || !simd_all(alpha[0] == 1.0f && alpha[1] == 1.0f)) {
                    #pragma clang loop unroll(full)
                    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
                        const auto idx = o0.get_multidimensional_index(i);
                        const int slot = (int(idx[1]) >= 8) ? 1 : 0;
                        const float a = alpha[slot];
                        o0[i] *= a;
                        o1[i] *= a;
                    }
                }
            }

            // Align all 4 simdgroups on the same 16 KiB V tile in L1 before PV.
            threadgroup_barrier(mem_flags::mem_none);

            if (sg_work) {
                DevBf v0((device bfloat*)kv_tile_ptr + D_NOPE, Extents(64, k_tile_valid), Strides{1, KV_STRIDE});
                DevBf v1((device bfloat*)kv_tile_ptr + D_NOPE + 64, Extents(64, k_tile_valid), Strides{1, KV_STRIDE});
                cur_pv.run(cur_p, v0, o0);
                cur_pv.run(cur_p, v1, o1);
            }
        };

        if (k_tile_valid <= 32) {
            run_tile(qk32_op, pv32_op, p32_reg);
        } else {
            run_tile(qk_op, pv_op, p_reg);
        }
    }

    if (sg_active) {
        if ((lane & 9u) == 0u) {
            if (valid0) {
                out_m[ml_base + size_t(r0)] = m_row[0];
                out_l[ml_base + size_t(r0)] = l_row[0];
            }
            if (valid1) {
                out_m[ml_base + size_t(r1)] = m_row[1];
                out_l[ml_base + size_t(r1)] = l_row[1];
            }
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
            if (o0.is_valid_element(i)) {
                const auto idx = o0.get_multidimensional_index(i);
                const int r = int(idx[1]);
                const int c = int(idx[0]);
                if (r < q_valid) {
                    device float* row_ptr = out_o + (ml_base + size_t(r)) * D_V;
                    row_ptr[c] = o0[i];
                    row_ptr[64 + c] = o1[i];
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

    const int seq_q = params[1];
    const int sub_rows = params[2];
    const int sub_start = params[3];
    const int start_pos = params[4];
    const int first_page = params[5];
    const float scale = scale_buf[0];

    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int head = int(threadgroup_position_in_grid.x);
    const int q_block = int(threadgroup_position_in_grid.y);
    const device bfloat* kv_head = kv_exp + size_t(head) * size_t(sub_rows) * KV_STRIDE;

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
                      kv_head + size_t(k_row) * KV_STRIDE + c4 * 4u)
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
                      kv_head + size_t(k_row) * KV_STRIDE + D_NOPE + c4 * 4u)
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
                                              float scale, int first_page,
                                              bool unmasked = false, bool alpha_skip = false) {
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
    const auto grid = std::tuple<int, int, int>{num_heads * kThreadsPerTg, n_qblocks, 1};
    const auto tg = std::tuple<int, int, int>{kThreadsPerTg, 1, 1};

    if (mx::metal::is_nax_available()) {
        return nax_kernel(
            {q_nope_h, q_pe_h, kv_exp, k_pe_sub, in_o, in_m, in_l, params, scale_buf},
            {{num_heads, seq_q, 128}, {num_heads, seq_q}, {num_heads, seq_q}},
            {mx::float32, mx::float32, mx::float32},
            grid, tg, {{"UNMASKED", unmasked}, {"ALPHA_SKIP", alpha_skip}},
            std::nullopt, false, {});
    }
    return simd_kernel(
        {q_nope_h, q_pe_h, kv_exp, k_pe_sub, in_o, in_m, in_l, params, scale_buf},
        {{num_heads, seq_q, 128}, {num_heads, seq_q}, {num_heads, seq_q}},
        {mx::float32, mx::float32, mx::float32},
        grid, tg, {}, std::nullopt, false, {});
}

}  // namespace mla_prefill_detail

// Fuses inverse-l scaling, head-wise sigmoid gate, [H, M, D] to [M, H*D]
// transpose, and BF16 cast into a single pass over memory.
inline Array mla_flash_post_metal(const Array& o_run, const Array& l_run,
                                  const Array& g_gate) {
    static const auto kernel = vf::metal_kernel(
        "vf_bailing_mla_flash_post_bf16",
        {"o_in", "l_in", "g_in"},
        {"out"},
        R"metal(
        #pragma clang fp contract(off)
        const uint d_vec = thread_position_in_threadgroup.x;
        const uint m = threadgroup_position_in_grid.x;
        const uint h = threadgroup_position_in_grid.y;
        const uint H = uint(o_in_shape[0]);
        const uint M = uint(o_in_shape[1]);
        const uint D = uint(o_in_shape[2]);
        const uint col = d_vec * 4u;
        if (m >= M || h >= H || col >= D) return;

        const float l = l_in[size_t(h) * size_t(M) + size_t(m)];
        const float inv_l = (l > 0.0f) ? metal::precise::divide(1.0f, l) : 0.0f;
        const float g = g_in[size_t(m) * size_t(H) + size_t(h)];
        const float sc = inv_l * g;

        const size_t src = (size_t(h) * size_t(M) + size_t(m)) * size_t(D) + size_t(col);
        const size_t dst = (size_t(m) * size_t(H) + size_t(h)) * size_t(D) + size_t(col);
        const float4 ov = *(const device packed_float4*)(o_in + src);
        const float4 y = ov * sc;
        *(device packed_bfloat4*)(out + dst) =
            packed_bfloat4(bfloat16_t(y.x), bfloat16_t(y.y), bfloat16_t(y.z), bfloat16_t(y.w));
        )metal");

    const int num_heads = o_run.shape(0);
    const int seq_q = o_run.shape(1);
    const int v_dim = o_run.shape(2);
    const int d_vecs = v_dim / 4;
    Array o_c = mx::contiguous(o_run);
    Array l_c = mx::contiguous(l_run);
    Array g_c = mx::contiguous(g_gate.dtype() == mx::float32 ? g_gate : mx::astype(g_gate, mx::float32));
    bailing_mla_flash_post_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
    return kernel({o_c, l_c, g_c}, {{seq_q, num_heads * v_dim}}, {mx::bfloat16},
                  {seq_q * d_vecs, num_heads, 1}, {d_vecs, 1, 1},
                  {}, std::nullopt, false, {})[0];
}

inline Array mla_flash_post(const Array& o_run, const Array& l_run,
                            const Array& g_gate) {
    const int num_heads = o_run.ndim() == 3 ? o_run.shape(0) : 0;
    const int seq_q = o_run.ndim() == 3 ? o_run.shape(1) : 0;
    const int v_dim = o_run.ndim() == 3 ? o_run.shape(2) : 0;
    if (bailing_fused_ops_enabled() &&
        mx::default_device() == mx::Device::gpu &&
        o_run.ndim() == 3 && l_run.ndim() == 2 && g_gate.ndim() == 2 &&
        l_run.shape(0) == num_heads && l_run.shape(1) == seq_q &&
        g_gate.shape(0) == seq_q && g_gate.shape(1) == num_heads &&
        o_run.dtype() == mx::float32 && l_run.dtype() == mx::float32 &&
        num_heads > 0 && seq_q > 0 &&
        static_cast<size_t>(num_heads) * static_cast<size_t>(seq_q) >= 8 &&
        v_dim >= 8 && (v_dim % 4) == 0 && (v_dim / 4) <= 256 &&
        static_cast<size_t>(seq_q) * static_cast<size_t>(v_dim / 4) <=
            static_cast<size_t>(std::numeric_limits<int>::max())) {
        return mla_flash_post_metal(o_run, l_run, g_gate);
    }
    Array inv_l = mx::where(mx::greater(l_run, Array(0.0f)), mx::reciprocal(l_run), Array(0.0f));
    Array g_h = mx::transpose(
        g_gate.dtype() == mx::float32 ? g_gate : mx::astype(g_gate, mx::float32), {1, 0});
    Array scale_h = mx::expand_dims(inv_l * g_h, -1);
    Array y_h = o_run * scale_h;
    Array y = mx::transpose(y_h, {1, 0, 2});
    return mx::astype(mx::reshape(y, {seq_q, num_heads * v_dim}), mx::bfloat16);
}

struct MlaFlashRawResult {
    Array o_run;
    Array l_run;
    bool has_state = false;
};

struct MlaFlashPostLane {
    Array o_run = Array(0.0f);
    Array l_run = Array(0.0f);
    int lane_rows = 0;
    int skip_rows = 0;
    int valid_rows = 0;
};

// Fuses multi-lane (1..4) inverse-l scaling, head-wise sigmoid gate, [H, M_w, D] to
// [total_rows, H*D] transpose, leading skip zero-fill, and cohort concat into one pass.
// Matches per-lane mla_flash_post + zero-prefix + mx::concatenate at 0 ULP.
inline Array mla_flash_post_lanes_metal(std::span<const MlaFlashPostLane> lanes,
                                        const Array& g_all, int total_rows,
                                        int num_heads, int v_dim) {
    static const auto kernel = vf::metal_kernel(
        "vf_bailing_mla_flash_post_lanes_bf16",
        {"o0", "o1", "o2", "o3", "l0", "l1", "l2", "l3", "g_all", "lane_meta"},
        {"out"},
        R"metal(
        #pragma clang fp contract(off)
        const uint d_idx = thread_position_in_threadgroup.x;
        const uint tg_x = threads_per_threadgroup.x;
        const uint h = threadgroup_position_in_grid.x;
        const uint m = thread_position_in_grid.y;
        const uint num_lanes = uint(lane_meta[0]);
        const uint total_rows = uint(lane_meta[1]);
        const uint H = uint(lane_meta[2]);
        const uint D = uint(lane_meta[3]);
        const uint d_vecs = D >> 2u;
        if (m >= total_rows || h >= H || d_idx >= d_vecs) return;

        uint lane = 0u;
        uint start_row = 0u;
        if (num_lanes > 1u && m >= uint(lane_meta[4])) {
            lane = 1u;
            start_row = uint(lane_meta[4]);
            if (num_lanes > 2u && m >= uint(lane_meta[5])) {
                lane = 2u;
                start_row = uint(lane_meta[5]);
                if (num_lanes > 3u && m >= uint(lane_meta[6])) {
                    lane = 3u;
                    start_row = uint(lane_meta[6]);
                }
            }
        }

        const uint local_m = m - start_row;
        const uint skip = uint(lane_meta[8u + lane]);
        const uint valid = uint(lane_meta[12u + lane]);
        const size_t dst_row = (size_t(m) * size_t(H) + size_t(h)) * size_t(D);
        if (local_m < skip || valid == 0u || (local_m - skip) >= valid) {
            const packed_bfloat4 zero_v(
                bfloat16_t(0), bfloat16_t(0), bfloat16_t(0), bfloat16_t(0));
            for (uint v = d_idx; v < d_vecs; v += tg_x) {
                *(device packed_bfloat4*)(out + dst_row + size_t(v) * 4u) = zero_v;
            }
            return;
        }

        const uint t = local_m - skip;
        const device float* o_ptr =
            (lane == 0u) ? o0 : ((lane == 1u) ? o1 : ((lane == 2u) ? o2 : o3));
        const device float* l_ptr =
            (lane == 0u) ? l0 : ((lane == 1u) ? l1 : ((lane == 2u) ? l2 : l3));

        const size_t ml_idx = size_t(h) * size_t(valid) + size_t(t);
        const float l = l_ptr[ml_idx];
        const float inv_l = (l > 0.0f) ? metal::precise::divide(1.0f, l) : 0.0f;
        const float g = g_all[size_t(m) * size_t(H) + size_t(h)];
        const float sc = inv_l * g;

        const size_t src_row = ml_idx * size_t(D);
        for (uint v = d_idx; v < d_vecs; v += tg_x) {
            const size_t col = size_t(v) * 4u;
            const float4 ov = *(const device packed_float4*)(o_ptr + src_row + col);
            const float4 y = ov * sc;
            *(device packed_bfloat4*)(out + dst_row + col) =
                packed_bfloat4(bfloat16_t(y.x), bfloat16_t(y.y), bfloat16_t(y.z), bfloat16_t(y.w));
        }
        )metal");

    std::array<int32_t, 16> meta{};
    meta[0] = static_cast<int32_t>(lanes.size());
    meta[1] = static_cast<int32_t>(total_rows);
    meta[2] = static_cast<int32_t>(num_heads);
    meta[3] = static_cast<int32_t>(v_dim);

    int first_valid = -1;
    int end_acc = 0;
    for (size_t i = 0; i < lanes.size(); ++i) {
        end_acc += lanes[i].lane_rows;
        meta[4 + i] = static_cast<int32_t>(end_acc);
        meta[8 + i] = static_cast<int32_t>(lanes[i].skip_rows);
        meta[12 + i] = static_cast<int32_t>(lanes[i].valid_rows);
        if (first_valid < 0 && lanes[i].valid_rows > 0) {
            first_valid = static_cast<int>(i);
        }
    }
    for (size_t i = lanes.size(); i < 4; ++i) {
        meta[4 + i] = static_cast<int32_t>(end_acc);
    }
    if (first_valid < 0) {
        return mx::zeros({total_rows, num_heads * v_dim}, mx::bfloat16);
    }

    Array o_fallback = mx::contiguous(lanes[static_cast<size_t>(first_valid)].o_run);
    Array l_fallback = mx::contiguous(lanes[static_cast<size_t>(first_valid)].l_run);
    std::array<Array, 4> o_arr{o_fallback, o_fallback, o_fallback, o_fallback};
    std::array<Array, 4> l_arr{l_fallback, l_fallback, l_fallback, l_fallback};
    for (size_t i = 0; i < lanes.size(); ++i) {
        if (lanes[i].valid_rows > 0) {
            o_arr[i] = static_cast<int>(i) == first_valid ? o_fallback : mx::contiguous(lanes[i].o_run);
            l_arr[i] = static_cast<int>(i) == first_valid ? l_fallback : mx::contiguous(lanes[i].l_run);
        }
    }
    Array g_c = mx::contiguous(g_all.dtype() == mx::float32 ? g_all : mx::astype(g_all, mx::float32));
    Array lane_meta(meta.data(), {16}, mx::int32);

    const int d_vecs = v_dim / 4;
    const int tg_x = std::min(16, d_vecs);
    const int tg_y = std::min(total_rows, std::max(1, 256 / tg_x));
    const int grid_y = ((total_rows + tg_y - 1) / tg_y) * tg_y;
    bailing_mla_flash_post_lanes_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
    return kernel(
        {o_arr[0], o_arr[1], o_arr[2], o_arr[3],
         l_arr[0], l_arr[1], l_arr[2], l_arr[3],
         g_c, lane_meta},
        {{total_rows, num_heads * v_dim}}, {mx::bfloat16},
        {num_heads * tg_x, grid_y, 1}, {tg_x, tg_y, 1},
        {}, std::nullopt, false, {})[0];
}

inline Array mla_flash_post_lanes(std::span<const MlaFlashPostLane> lanes,
                                  const Array& g_all, int num_heads, int v_dim) {
    if (lanes.empty() || lanes.size() > 4) {
        throw std::invalid_argument("mla_flash_post_lanes supports 1..4 lanes");
    }
    int total_rows = 0;
    for (const auto& lane : lanes) {
        if (lane.lane_rows < 0 || lane.skip_rows < 0 || lane.valid_rows < 0 ||
            lane.skip_rows > lane.lane_rows ||
            lane.skip_rows + lane.valid_rows > lane.lane_rows) {
            throw std::invalid_argument("invalid mla_flash_post_lanes row bounds");
        }
        total_rows += lane.lane_rows;
    }
    if (total_rows == 0) {
        return mx::zeros({0, num_heads * v_dim}, mx::bfloat16);
    }

    bool gpu_eligible = bailing_fused_ops_enabled() &&
                        mx::default_device() == mx::Device::gpu &&
                        g_all.ndim() == 2 &&
                        g_all.shape(0) == total_rows &&
                        g_all.shape(1) == num_heads &&
                        num_heads > 0 && v_dim >= 8 &&
                        (v_dim % 4) == 0 && (v_dim / 4) <= 256 &&
                        static_cast<size_t>(total_rows) * static_cast<size_t>(num_heads) >= 8 &&
                        static_cast<size_t>(total_rows) * static_cast<size_t>(v_dim / 4) <=
                            static_cast<size_t>(std::numeric_limits<int>::max());
    if (gpu_eligible) {
        for (const auto& lane : lanes) {
            if (lane.valid_rows == 0) continue;
            if (lane.o_run.ndim() != 3 || lane.l_run.ndim() != 2 ||
                lane.o_run.shape(0) != num_heads || lane.o_run.shape(1) != lane.valid_rows ||
                lane.o_run.shape(2) != v_dim ||
                lane.l_run.shape(0) != num_heads || lane.l_run.shape(1) != lane.valid_rows ||
                lane.o_run.dtype() != mx::float32 || lane.l_run.dtype() != mx::float32 ||
                static_cast<size_t>(num_heads) * static_cast<size_t>(lane.valid_rows) < 8) {
                gpu_eligible = false;
                break;
            }
        }
    }
    if (gpu_eligible) {
        return mla_flash_post_lanes_metal(lanes, g_all, total_rows, num_heads, v_dim);
    }

    std::vector<Array> parts;
    parts.reserve(lanes.size());
    int row_off = 0;
    for (const auto& lane : lanes) {
        if (lane.lane_rows == 0) continue;
        if (lane.valid_rows == 0) {
            parts.push_back(mx::zeros({lane.lane_rows, num_heads * v_dim}, mx::bfloat16));
        } else {
            const int v_start = row_off + lane.skip_rows;
            const int v_end = v_start + lane.valid_rows;
            Array g_lane = (v_start == 0 && v_end == total_rows)
                ? g_all
                : mx::slice(g_all, {v_start, 0}, {v_end, num_heads});
            Array tail = mla_flash_post(lane.o_run, lane.l_run, g_lane);
            const int suffix_rows = lane.lane_rows - lane.skip_rows - lane.valid_rows;
            if (lane.skip_rows == 0 && suffix_rows == 0) {
                parts.push_back(std::move(tail));
            } else {
                std::vector<Array> segs;
                segs.reserve(3);
                if (lane.skip_rows > 0) {
                    segs.push_back(mx::zeros({lane.skip_rows, num_heads * v_dim}, mx::bfloat16));
                }
                segs.push_back(std::move(tail));
                if (suffix_rows > 0) {
                    segs.push_back(mx::zeros({suffix_rows, num_heads * v_dim}, mx::bfloat16));
                }
                parts.push_back(mx::concatenate(segs, 0));
            }
        }
        row_off += lane.lane_rows;
    }
    return parts.size() == 1 ? std::move(parts[0]) : mx::concatenate(parts, 0);
}

// Prewarms the multi-lane Flash-MLA post-scaling pipeline with numel >= 8 device buffers,
// restoring its dispatch counter so load-time prewarm leaves telemetry untouched.
inline void prewarm_mla_flash_post_lanes(int num_heads, int nope_dim, int rope_dim, int v_dim) {
    if (num_heads <= 0 || !mla_prefill_flash_supported(nope_dim, rope_dim, v_dim)) {
        return;
    }
    const uint64_t saved =
        bailing_mla_flash_post_lanes_dispatch_counter().load(std::memory_order_relaxed);
    struct CounterRestore {
        uint64_t saved;
        ~CounterRestore() {
            bailing_mla_flash_post_lanes_dispatch_counter().store(
                saved, std::memory_order_relaxed);
        }
    } restore{saved};

    const int prewarm_rows = std::max(1, (8 + num_heads - 1) / num_heads);
    Array o_p = mx::zeros({num_heads, prewarm_rows, v_dim}, mx::float32);
    Array l_p = mx::ones({num_heads, prewarm_rows}, mx::float32);
    Array g_p = mx::ones({2 * prewarm_rows, num_heads}, mx::float32);
    mx::eval(o_p, l_p, g_p);
    std::array<MlaFlashPostLane, 2> post_lanes = {
        MlaFlashPostLane{o_p, l_p, prewarm_rows, 0, prewarm_rows},
        MlaFlashPostLane{o_p, l_p, prewarm_rows, 0, prewarm_rows},
    };
    mx::eval(mla_flash_post_lanes(post_lanes, g_p, num_heads, v_dim));
}

// Raw paged Flash-MLA prefill returning FP32 unnormalized [H, seq_q, v_dim] o_run
// and [H, seq_q] l_run so cohort callers can fuse multi-lane post-scaling and concat.
inline MlaFlashRawResult mla_prefill_flash_paged_raw(const Array& q_nope, const Array& q_pe,
                                                     const PagedLatentKvPool& kv_pool,
                                                     const Array& kv_b_bf16, int start_pos,
                                                     float scale, int nope_dim, int v_dim,
                                                     bool q_pe_pretransposed = false) {
    const int seq_q = q_nope.shape(0);
    const int num_heads = q_nope.shape(1);
    const int rope_dim = q_pe.shape(2);
    if (!mla_prefill_flash_supported(nope_dim, rope_dim, v_dim)) {
        throw std::invalid_argument(
            "mla_prefill_flash_paged requires GPU and nope_dim=128, rope_dim=64, v_dim=128");
    }
    Array dummy_o = mx::zeros({1, 1, 128}, mx::float32);
    Array dummy_ml = mx::zeros({1, 16}, mx::float32);
    if (seq_q <= 0) {
        return {std::move(dummy_o), std::move(dummy_ml), false};
    }
    const int total_k = kv_pool.length();
    const int r_kv = kv_pool.kv_lora_rank();
    const int page_rows = kv_pool.page_rows();
    if (total_k <= 0) {
        return {std::move(dummy_o), std::move(dummy_ml), false};
    }

    Array qn_h = mx::contiguous(mx::transpose(
        q_nope.dtype() == mx::bfloat16 ? q_nope : mx::astype(q_nope, mx::bfloat16), {1, 0, 2}));
    Array qp_bf16 = q_pe.dtype() == mx::bfloat16 ? q_pe : mx::astype(q_pe, mx::bfloat16);
    Array qp_h = q_pe_pretransposed ? mx::contiguous(qp_bf16)
                                    : mx::contiguous(mx::transpose(qp_bf16, {1, 0, 2}));
    Array kv_b = kv_b_bf16.dtype() == mx::bfloat16 ? kv_b_bf16 : mx::astype(kv_b_bf16, mx::bfloat16);
    Array kv_b_t_h = mx::transpose(
        mx::reshape(kv_b, {num_heads, nope_dim + v_dim, r_kv}), {0, 2, 1});

    // Cap single expanded KV sub-page buffer at <= 64 MiB:
    // H <= 32 (air): 4096 rows = 64 MiB, H == 64 (flash): 2048 rows = 64 MiB.
    const int bytes_per_row = num_heads * (nope_dim + v_dim) * 2;
    const int max_sub_rows = (num_heads <= 32)
        ? 4096
        : std::max(256, ((64 * 1024 * 1024) / bytes_per_row) & ~63);

    Array o_run = dummy_o;
    Array m_run = dummy_ml;
    Array l_run = dummy_ml;
    std::optional<Array> prev_async_o;
    bool has_state = false;

    const int seq_max_pos = start_pos + seq_q - 1;
    const bool unmasked_enabled = mla_prefill_detail::bailing_mla_prefill_unmasked_enabled();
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

            // Single batched GEMM expansion into head-contiguous [H, sub_rows, 256] BF16.
            Array kv_exp = mx::matmul(mx::expand_dims(c_sub, 0), kv_b_t_h);

            const bool step_unmasked = unmasked_enabled && (sub_start + sub_rows <= start_pos);
            auto step_out = mla_prefill_detail::flash_mla_page_step(
                qn_h, qp_h, kv_exp, k_pe_sub,
                has_state ? o_run : dummy_o,
                has_state ? m_run : dummy_ml,
                has_state ? l_run : dummy_ml,
                num_heads, seq_q, sub_rows, sub_start, start_pos, scale,
                has_state ? 0 : 1, step_unmasked, unmasked_enabled);

            o_run = std::move(step_out[0]);
            m_run = std::move(step_out[1]);
            l_run = std::move(step_out[2]);
            has_state = true;
            // Double-buffered async_eval per sub-page: enqueue the current sub-page
            // before waiting on the previous one so the GPU stays saturated while
            // capping peak transient memory at <= 256 MiB for 200K and 1M.
            auto wait_o = std::exchange(prev_async_o, o_run);
            vf::async_eval({o_run, m_run, l_run});
            if (wait_o.has_value()) {
                mx::eval(*wait_o);
            }
        }
    }

    return {std::move(o_run), std::move(l_run), has_state};
}

// Fused paged Flash-MLA prefill for Ling-3.2 (nope=128, rope=64, v=128).
// Inputs:
//   q_nope:    [seq_q, H, 128] BF16
//   q_pe:      [seq_q, H, 64]  BF16 (or [H, seq_q, 64] BF16 when q_pe_pretransposed is true)
//   kv_pool:   PagedLatentKvPool (BF16 or Q8_0)
//   g_gate:    [seq_q, H]      FP32
//   kv_b_bf16: [H * 256, r_kv] BF16 (native [H, nope + v, r_kv] layout)
// Output:
//   [seq_q, H * 128] BF16 with FP32 (o / l) * g_gate applied.
inline Array mla_prefill_flash_paged(const Array& q_nope, const Array& q_pe,
                                     const PagedLatentKvPool& kv_pool, const Array& g_gate,
                                     const Array& kv_b_bf16, int start_pos, float scale,
                                     int nope_dim, int v_dim,
                                     bool q_pe_pretransposed = false) {
    const int seq_q = q_nope.shape(0);
    const int num_heads = q_nope.shape(1);
    auto raw = mla_prefill_flash_paged_raw(
        q_nope, q_pe, kv_pool, kv_b_bf16, start_pos, scale, nope_dim, v_dim, q_pe_pretransposed);
    if (!raw.has_state) {
        return mx::zeros({seq_q, num_heads * v_dim}, mx::bfloat16);
    }
    return mla_flash_post(raw.o_run, raw.l_run, g_gate);
}

}  // namespace vf::bailing
