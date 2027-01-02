#pragma once

// Inkling-2 tiled FlashAttention prefill kernels for HEAD_DIM = 128, q_len > 8:
// - Metal 4 NAX (M5): BQ=16 x BK=64 mpp::tensor_ops::matmul2d with GQA_RATIO
//   simdgroups sharing each 16 KiB KV tile in L1 via mem_none barriers
// - Metal 3 fallback (M4): BQ=8 x BK=32 simdgroup_matrix MMA with 8 KiB shared
//   KV tile in TG SRAM
// - Supports both SWA-1040 ring wraparound (zero-copy sub-tiling at ring end)
//   and Global-4096 paged KV (remote pages skip rel_logits completely)
// - Inline D_REL dot product (zero [T, H, 1024] DRAM materialization) and
//   per-token sink initialization (m_row = sink * log2(e), l_row = 1.0f)

#include "stream_sync.hpp"
#include "inkling2_state.hpp"
#include "metal_kernel.hpp"

#include <mlx/mlx.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace vf::inkling2 {

inline bool inkling2_prefill_flash_supported(int head_dim, int d_rel) {
    return head_dim == 128 && d_rel <= 32 &&
           mx::default_device() == mx::Device::gpu &&
           vf::bfloat_simdgroup_matrix_supported();
}

namespace attn_prefill_detail {

inline thread_local uint64_t global_prefill_pipe_submissions = 0;
inline thread_local uint64_t global_prefill_pipe_fences = 0;

// Set VESPERFORGE_INKLING2_GLOBAL_PREFILL_PIPE=0 to disable per-layer prefill
// eval fences or =1 to force stride-1 pipelined fences. Unset or "auto" selects
// the fence stride from the GPU working set budget.
inline int global_prefill_pipe_mode() {
    const char* setting = std::getenv("VESPERFORGE_INKLING2_GLOBAL_PREFILL_PIPE");
    if (!setting || setting[0] == '\0') return -1;
    const std::string_view view(setting);
    if (view == "0") return 0;
    if (view == "1") return 1;
    return -1;
}

inline uint64_t global_prefill_pipe_working_set_bytes() {
    return vf::gpu_working_set_bytes();
}

inline constexpr uint64_t global_prefill_pipe_budget_bytes(uint64_t ws_bytes) {
    constexpr uint64_t kLowWorkingSetBytes = 36ULL << 30;
    constexpr uint64_t kHighWorkingSetBytes = 64ULL << 30;
    if (ws_bytes < kLowWorkingSetBytes) return 48ULL << 20;
    if (ws_bytes < kHighWorkingSetBytes) return 128ULL << 20;
    return 256ULL << 20;
}

inline int global_prefill_pipe_stride(
    int t_len, int num_q_heads, int active_pages, int mode, uint64_t ws_bytes) {
    if (mode == 0 || t_len < 256 || num_q_heads <= 0 || active_pages <= 2) return 0;
    if (mode == 1) return 1;
    const uint64_t state_bytes =
        static_cast<uint64_t>(t_len) * static_cast<uint64_t>(num_q_heads) * 130ULL * sizeof(float);
    const uint64_t budget = global_prefill_pipe_budget_bytes(ws_bytes);
    const uint64_t raw_stride = budget / std::max<uint64_t>(state_bytes, 1ULL);
    return static_cast<int>(std::clamp<uint64_t>(raw_stride, 1ULL, 32ULL));
}

// Set VESPERFORGE_INKLING2_PREFILL_ALPHA_SKIP=0 to disable the SIMD-uniform
// alpha==1 accumulator rescale skip in NAX prefill kernels.
inline bool prefill_alpha_skip_enabled() {
    const char* setting = std::getenv("VESPERFORGE_INKLING2_PREFILL_ALPHA_SKIP");
    return !setting || std::string_view(setting) != "0";
}

inline constexpr auto kPrefillHeaderNax = R"metal(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
)metal";

inline constexpr auto kPrefillHeaderSimd = R"metal(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
)metal";

// Metal 4 NAX tiled FlashAttention step (BQ=16, BK=64, HEAD_DIM=128).
// Each TG handles one 16-query block and one KV head across GQA_RATIO simdgroups.
inline constexpr auto kPrefillNaxSource = R"metal(
    constexpr int BQ = 16;
    constexpr int BK = 64;
    constexpr int HD = 128;
    constexpr float LOG2E = 1.4426950408889634f;

    const int seq_q = params[0];
    const int num_q_heads = params[1];
    const int num_kv_heads = params[2];
    const int start_pos = params[3];
    const int page_start = params[4];
    const int valid_rows = params[5];
    const int ring_cap = params[6];
    const int window_size = params[7];
    const int rel_extent = params[8];

    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int q_block = int(threadgroup_position_in_grid.x);
    const int kv_h = int(threadgroup_position_in_grid.y);
    const int h_q = kv_h * GQA_RATIO + int(sg);

    const int q_base = q_block * BQ;
    if (q_base >= seq_q || kv_h >= num_kv_heads) return;
    const int q_valid = min(BQ, seq_q - q_base);

    // NAX 16xN cooperative tensor lane-to-row mapping:
    // each lane owns rows r0 in 0..7 and r1 = r0 + 8, reduced via xor 1 and 8.
    const int r0 = int(((lane >> 2) & 4u) | ((lane >> 1) & 3u));
    const int r1 = r0 + 8;
    const bool valid0 = (r0 < q_valid);
    const bool valid1 = (r1 < q_valid);
    const int q_pos0 = start_pos + q_base + r0;
    const int q_pos1 = start_pos + q_base + r1;

    using Extents = metal::dextents<int32_t, 2>;
    using Strides = metal::array<int32_t, 2>;
    using DevBf = metal::tensor<device bfloat, Extents, metal::tensor_inline>;

    constexpr auto qk64_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, BK, 64, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<qk64_desc, metal::execution_simdgroup> qk64_op;

    constexpr auto pv64_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 64, BK, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<pv64_desc, metal::execution_simdgroup> pv64_op;

    // Dedicated K=32 tile ops for step <= 32: avoids an Apple Metal 4 MPP
    // matmul2d(16, 64, 64) bounds-check bug at K-extent == 32 (where the second
    // K=32 sub-tile reads past row 32 and computes 0 * NaN on recycled buffers)
    // while halving QK/PV FLOPs on partial tiles.
    constexpr auto qk32_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 64, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<qk32_desc, metal::execution_simdgroup> qk32_op;

    constexpr auto pv32_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 64, 32, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<pv32_desc, metal::execution_simdgroup> pv32_op;

    const int q_row_stride = num_q_heads * HD;
    const int kv_row_stride = num_kv_heads * HD;
    const device bfloat* q_ptr =
        reinterpret_cast<const device bfloat*>(q) + (size_t(q_base) * num_q_heads + h_q) * HD;
    const device bfloat* k_base =
        reinterpret_cast<const device bfloat*>(k_buf) + size_t(kv_h) * HD;
    const device bfloat* v_base =
        reinterpret_cast<const device bfloat*>(v_buf) + size_t(kv_h) * HD;

    DevBf q_lo_dev((device bfloat*)q_ptr, Extents(64, q_valid), Strides{1, q_row_stride});
    DevBf q_hi_dev((device bfloat*)(q_ptr + 64), Extents(64, q_valid), Strides{1, q_row_stride});
    DevBf kv_proto((device bfloat*)k_base, Extents(64, BK), Strides{1, kv_row_stride});

    using QSlice = DevBf;
    using KSlice = DevBf;

    auto p64_reg = pv64_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto p32_reg = pv32_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    using PReg = metal::remove_addrspace_t<decltype(p64_reg)>;
    auto o0 = pv64_op.template get_destination_cooperative_tensor<PReg, KSlice, float>();
    auto o1 = pv64_op.template get_destination_cooperative_tensor<PReg, KSlice, float>();

    float m_row[2];
    float l_row[2];
    if constexpr (FIRST_PAGE) {
        m_row[0] = valid0 ? (float(sink[size_t(q_base + r0) * num_q_heads + h_q]) * LOG2E) : -INFINITY;
        m_row[1] = valid1 ? (float(sink[size_t(q_base + r1) * num_q_heads + h_q]) * LOG2E) : -INFINITY;
        l_row[0] = valid0 ? 1.0f : 0.0f;
        l_row[1] = valid1 ? 1.0f : 0.0f;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
            o0[i] = 0.0f;
            o1[i] = 0.0f;
        }
    } else {
        m_row[0] = valid0 ? m_in[size_t(q_base + r0) * num_q_heads + h_q] : -INFINITY;
        m_row[1] = valid1 ? m_in[size_t(q_base + r1) * num_q_heads + h_q] : -INFINITY;
        l_row[0] = valid0 ? l_in[size_t(q_base + r0) * num_q_heads + h_q] : 0.0f;
        l_row[1] = valid1 ? l_in[size_t(q_base + r1) * num_q_heads + h_q] : 0.0f;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
            if (o0.is_valid_element(i)) {
                const auto idx = o0.get_multidimensional_index(i);
                const int rr = int(idx[1]);
                const int cc = int(idx[0]);
                if (rr < q_valid) {
                    const size_t base = (size_t(q_base + rr) * num_q_heads + h_q) * HD;
                    o0[i] = acc_in[base + cc];
                    o1[i] = acc_in[base + 64 + cc];
                } else {
                    o0[i] = 0.0f;
                    o1[i] = 0.0f;
                }
            }
        }
    }

    float r_vec0[D_REL];
    float r_vec1[D_REL];
    if constexpr (HAS_REL_BIAS) {
        const device bfloat16_t* rp0 = r + (size_t(q_base + r0) * num_q_heads + h_q) * D_REL;
        const device bfloat16_t* rp1 = r + (size_t(q_base + r1) * num_q_heads + h_q) * D_REL;
        #pragma clang loop unroll(full)
        for (int m = 0; m < D_REL; ++m) {
            r_vec0[m] = valid0 ? float(rp0[m]) : 0.0f;
            r_vec1[m] = valid1 ? float(rp1[m]) : 0.0f;
        }
    }

    const float scale_log2 = rsqrt(float(HD)) * LOG2E;
    const int q_max_pos = start_pos + q_base + q_valid - 1;
    const int win_lo = HAS_WINDOW ? max(0, start_pos + q_base - window_size + 1) : 0;
    int k_pos = IS_RING ? win_lo : max(page_start, win_lo);
    const int k_limit = IS_RING ? (q_max_pos + 1) : min(page_start + valid_rows, q_max_pos + 1);

    while (k_pos < k_limit) {
        threadgroup_barrier(mem_flags::mem_none);
        const int phys_start = IS_RING ? (k_pos % ring_cap) : (k_pos - page_start);
        int step = min(BK, k_limit - k_pos);
        if constexpr (IS_RING) {
            step = min(step, ring_cap - phys_start);
        }

        const device bfloat* kt_ptr = k_base + size_t(phys_start) * kv_row_stride;
        const device bfloat* vt_ptr = v_base + size_t(phys_start) * kv_row_stride;

        auto run_kv_tile = [&](auto& qk_op, auto& pv_op, auto& p_reg, bool can_unmask) {
            auto s_acc = qk_op.template get_destination_cooperative_tensor<QSlice, KSlice, float>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
                s_acc[i] = 0.0f;
            }

            DevBf k_lo((device bfloat*)kt_ptr, Extents(64, step), Strides{1, kv_row_stride});
            DevBf k_hi((device bfloat*)(kt_ptr + 64), Extents(64, step), Strides{1, kv_row_stride});
            qk_op.run(q_lo_dev, k_lo, s_acc);
            qk_op.run(q_hi_dev, k_hi, s_acc);

            float m_tile[2] = {-INFINITY, -INFINITY};
            // The earliest query and last key bound the tile's minimum relative distance.
            const bool full_unmasked =
                can_unmask && (!IS_RING) && (!HAS_WINDOW) &&
                (!HAS_REL_BIAS || ((start_pos + q_base) - (k_pos + step - 1) >= rel_extent)) &&
                (q_valid == BQ) && (step == BK) &&
                (k_pos + step - 1 <= start_pos + q_base);

            if (full_unmasked) {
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
                    const int rr = int(idx[1]);
                    const int cc = int(idx[0]);
                    const int slot = (rr >= 8) ? 1 : 0;
                    const bool rv = (slot == 0) ? valid0 : valid1;
                    const int qp = (slot == 0) ? q_pos0 : q_pos1;
                    const int kp = k_pos + cc;
                    const int dist = qp - kp;
                    const bool ok = rv && (cc < step) && (dist >= 0) &&
                                    (!HAS_WINDOW || dist < window_size);
                    float val = -INFINITY;
                    if (ok) {
                        val = s_acc[i] * scale_log2;
                        if constexpr (HAS_REL_BIAS) {
                            if (dist < rel_extent) {
                                const device bfloat16_t* rp = rel_proj_t + size_t(dist) * D_REL;
                                float bias = 0.0f;
                                #pragma clang loop unroll(full)
                                for (int m = 0; m < D_REL; ++m) {
                                    bias += ((slot == 0) ? r_vec0[m] : r_vec1[m]) * float(rp[m]);
                                }
                                val += bias * LOG2E;
                            }
                        }
                    }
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
                const float pw = isfinite(val) ? fast::exp2(val - safe_m[slot]) : 0.0f;
                l_tile[slot] += pw;
                p_reg[i] = bfloat(pw);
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

            threadgroup_barrier(mem_flags::mem_none);
            DevBf v_lo((device bfloat*)vt_ptr, Extents(64, step), Strides{1, kv_row_stride});
            DevBf v_hi((device bfloat*)(vt_ptr + 64), Extents(64, step), Strides{1, kv_row_stride});
            pv_op.run(p_reg, v_lo, o0);
            pv_op.run(p_reg, v_hi, o1);
        };

        if (step <= 32) {
            run_kv_tile(qk32_op, pv32_op, p32_reg, false);
        } else {
            run_kv_tile(qk64_op, pv64_op, p64_reg, true);
        }

        k_pos += step;
    }

    if constexpr (FINALIZE) {
        const float inv0 = (valid0 && l_row[0] > 0.0f) ? (1.0f / l_row[0]) : 0.0f;
        const float inv1 = (valid1 && l_row[1] > 0.0f) ? (1.0f / l_row[1]) : 0.0f;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
            if (o0.is_valid_element(i)) {
                const auto idx = o0.get_multidimensional_index(i);
                const int rr = int(idx[1]);
                const int cc = int(idx[0]);
                if (rr < q_valid) {
                    const float inv_l = (rr >= 8) ? inv1 : inv0;
                    device bfloat16_t* out_ptr =
                        out_bf16 + (size_t(q_base + rr) * num_q_heads + h_q) * HD;
                    out_ptr[cc] = bfloat16_t(o0[i] * inv_l);
                    out_ptr[64 + cc] = bfloat16_t(o1[i] * inv_l);
                }
            }
        }
    } else {
        if ((lane & 9u) == 0u) {
            if (valid0) {
                m_out[size_t(q_base + r0) * num_q_heads + h_q] = m_row[0];
                l_out[size_t(q_base + r0) * num_q_heads + h_q] = l_row[0];
            }
            if (valid1) {
                m_out[size_t(q_base + r1) * num_q_heads + h_q] = m_row[1];
                l_out[size_t(q_base + r1) * num_q_heads + h_q] = l_row[1];
            }
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
            if (o0.is_valid_element(i)) {
                const auto idx = o0.get_multidimensional_index(i);
                const int rr = int(idx[1]);
                const int cc = int(idx[0]);
                if (rr < q_valid) {
                    device float* acc_ptr =
                        acc_out + (size_t(q_base + rr) * num_q_heads + h_q) * HD;
                    acc_ptr[cc] = o0[i];
                    acc_ptr[64 + cc] = o1[i];
                }
            }
        }
    }
)metal";

// Metal 3 simdgroup_matrix fallback (BQ=8, BK=32, HEAD_DIM=128) for non-NAX Apple GPUs.
// Shares one 8 KiB KV tile buffer in TG SRAM across all GQA_RATIO simdgroups.
inline constexpr auto kPrefillSimdSource = R"metal(
    constexpr int BQ = 8;
    constexpr int BK = 32;
    constexpr int HD = 128;
    constexpr float LOG2E = 1.4426950408889634f;

    const int seq_q = params[0];
    const int num_q_heads = params[1];
    const int num_kv_heads = params[2];
    const int start_pos = params[3];
    const int page_start = params[4];
    const int valid_rows = params[5];
    const int ring_cap = params[6];
    const int window_size = params[7];
    const int rel_extent = params[8];

    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = sg * 32u + lane;
    const uint n_threads = GQA_RATIO * 32u;
    const int q_block = int(threadgroup_position_in_grid.x);
    const int kv_h = int(threadgroup_position_in_grid.y);
    const int h_q = kv_h * GQA_RATIO + int(sg);

    const int q_base = q_block * BQ;
    if (q_base >= seq_q || kv_h >= num_kv_heads) return;
    const int q_valid = min(BQ, seq_q - q_base);

    threadgroup bfloat tg_kv[BK * HD];
    threadgroup float tg_s[GQA_RATIO * BQ * BK];
    threadgroup bfloat tg_p[GQA_RATIO * BQ * BK];
    threadgroup float tg_o[GQA_RATIO * BQ * HD];

    const int q_row_stride = num_q_heads * HD;
    const int kv_row_stride = num_kv_heads * HD;
    const device bfloat* q_ptr =
        reinterpret_cast<const device bfloat*>(q) + (size_t(q_base) * num_q_heads + h_q) * HD;
    const device bfloat* k_base =
        reinterpret_cast<const device bfloat*>(k_buf) + size_t(kv_h) * HD;
    const device bfloat* v_base =
        reinterpret_cast<const device bfloat*>(v_buf) + size_t(kv_h) * HD;

    threadgroup float* my_s = tg_s + sg * (BQ * BK);
    threadgroup bfloat* my_p = tg_p + sg * (BQ * BK);
    threadgroup float* my_o = tg_o + sg * (BQ * HD);

    float m_row[BQ];
    float l_row[BQ];
    for (int rr = 0; rr < BQ; ++rr) {
        if constexpr (FIRST_PAGE) {
            m_row[rr] = (rr < q_valid)
                ? (float(sink[size_t(q_base + rr) * num_q_heads + h_q]) * LOG2E) : -INFINITY;
            l_row[rr] = (rr < q_valid) ? 1.0f : 0.0f;
            for (int c = int(lane); c < HD; c += 32) {
                my_o[rr * HD + c] = 0.0f;
            }
        } else {
            m_row[rr] = (rr < q_valid) ? m_in[size_t(q_base + rr) * num_q_heads + h_q] : -INFINITY;
            l_row[rr] = (rr < q_valid) ? l_in[size_t(q_base + rr) * num_q_heads + h_q] : 0.0f;
            const size_t base = (size_t(q_base + rr) * num_q_heads + h_q) * HD;
            for (int c = int(lane); c < HD; c += 32) {
                my_o[rr * HD + c] = (rr < q_valid) ? acc_in[base + c] : 0.0f;
            }
        }
    }

    const float scale_log2 = rsqrt(float(HD)) * LOG2E;
    const int q_max_pos = start_pos + q_base + q_valid - 1;
    const int win_lo = (window_size > 0) ? max(0, start_pos + q_base - window_size + 1) : 0;
    int k_pos = IS_RING ? win_lo : max(page_start, win_lo);
    const int k_limit = IS_RING ? (q_max_pos + 1) : min(page_start + valid_rows, q_max_pos + 1);

    while (k_pos < k_limit) {
        const int phys_start = IS_RING ? (k_pos % ring_cap) : (k_pos - page_start);
        int step = min(BK, k_limit - k_pos);
        if constexpr (IS_RING) {
            step = min(step, ring_cap - phys_start);
        }

        // Load K tile [step, HD] into tg_kv (zero-pad rows >= step).
        for (int idx = int(tid); idx < BK * HD; idx += int(n_threads)) {
            const int kr = idx / HD;
            const int kc = idx % HD;
            tg_kv[idx] = (kr < step)
                ? k_base[size_t(phys_start + kr) * kv_row_stride + kc]
                : bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S[8 x 32] = Q[8 x 128] @ K[32 x 128]^T using 4 8x8 simdgroup_matrix tiles.
        simdgroup_matrix<float, 8, 8> s_mat[4];
        #pragma unroll
        for (int jb = 0; jb < 4; ++jb) {
            s_mat[jb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (int kd = 0; kd < HD; kd += 8) {
            simdgroup_matrix<bfloat, 8, 8> mq;
            if (q_valid == BQ) {
                simdgroup_load(mq, q_ptr + kd, q_row_stride);
            } else {
                // Safe masked load into my_p scratch when q_valid < 8.
                for (int idx = int(lane); idx < 64; idx += 32) {
                    const int rr = idx / 8;
                    const int cc = idx % 8;
                    my_p[idx] = (rr < q_valid) ? q_ptr[size_t(rr) * q_row_stride + kd + cc] : bfloat(0.0f);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_load(mq, my_p, 8);
            }
            #pragma unroll
            for (int jb = 0; jb < 4; ++jb) {
                simdgroup_matrix<bfloat, 8, 8> mk;
                simdgroup_load(mk, tg_kv + (jb * 8) * HD + kd, HD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_mat[jb], mq, mk, s_mat[jb]);
            }
        }
        #pragma unroll
        for (int jb = 0; jb < 4; ++jb) {
            simdgroup_store(s_mat[jb], my_s + jb * 8, BK);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax across the 32 columns per query row (lane == column c).
        float alpha_row[BQ];
        for (int rr = 0; rr < q_valid; ++rr) {
            const int qp = start_pos + q_base + rr;
            const int kp = k_pos + int(lane);
            const int dist = qp - kp;
            const bool ok = (int(lane) < step) && (dist >= 0) &&
                            (window_size <= 0 || dist < window_size);
            float val = -INFINITY;
            if (ok) {
                val = my_s[rr * BK + int(lane)] * scale_log2;
                if constexpr (HAS_REL_BIAS) {
                    if (dist < rel_extent) {
                        const device bfloat16_t* rq = r + (size_t(q_base + rr) * num_q_heads + h_q) * D_REL;
                        const device bfloat16_t* rp = rel_proj_t + size_t(dist) * D_REL;
                        float bias = 0.0f;
                        for (int m = 0; m < D_REL; ++m) {
                            bias += float(rq[m]) * float(rp[m]);
                        }
                        val += bias * LOG2E;
                    }
                }
            }
            const float m_tile = simd_max(val);
            const float m_old = m_row[rr];
            const float m_new = max(m_old, m_tile);
            const float sm = isfinite(m_new) ? m_new : 0.0f;
            const float al = isfinite(m_old) ? fast::exp2(m_old - sm) : 0.0f;
            const float pw = isfinite(val) ? fast::exp2(val - sm) : 0.0f;
            const float l_tile = simd_sum(pw);
            m_row[rr] = m_new;
            l_row[rr] = l_row[rr] * al + l_tile;
            alpha_row[rr] = al;
            my_p[rr * BK + int(lane)] = bfloat(pw);
        }
        for (int rr = q_valid; rr < BQ; ++rr) {
            alpha_row[rr] = 1.0f;
            my_p[rr * BK + int(lane)] = bfloat(0.0f);
        }
        for (int rr = 0; rr < q_valid; ++rr) {
            const float al = alpha_row[rr];
            for (int c = int(lane); c < HD; c += 32) {
                my_o[rr * HD + c] *= al;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load V tile [step, HD] into tg_kv (reusing the same 8 KiB buffer).
        for (int idx = int(tid); idx < BK * HD; idx += int(n_threads)) {
            const int kr = idx / HD;
            const int kc = idx % HD;
            tg_kv[idx] = (kr < step)
                ? v_base[size_t(phys_start + kr) * kv_row_stride + kc]
                : bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O[8 x 128] += P[8 x 32] @ V[32 x 128] in 4 groups of 4 8x8 tiles.
        for (int db = 0; db < HD; db += 32) {
            simdgroup_matrix<float, 8, 8> o_mat[4];
            #pragma unroll
            for (int jb = 0; jb < 4; ++jb) {
                simdgroup_load(o_mat[jb], my_o + db + jb * 8, HD);
            }
            for (int kb = 0; kb < BK; kb += 8) {
                simdgroup_matrix<bfloat, 8, 8> mp;
                simdgroup_load(mp, my_p + kb, BK);
                #pragma unroll
                for (int jb = 0; jb < 4; ++jb) {
                    simdgroup_matrix<bfloat, 8, 8> mv;
                    simdgroup_load(mv, tg_kv + kb * HD + db + jb * 8, HD);
                    simdgroup_multiply_accumulate(o_mat[jb], mp, mv, o_mat[jb]);
                }
            }
            #pragma unroll
            for (int jb = 0; jb < 4; ++jb) {
                simdgroup_store(o_mat[jb], my_o + db + jb * 8, HD);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        k_pos += step;
    }

    if constexpr (FINALIZE) {
        for (int rr = 0; rr < q_valid; ++rr) {
            const float inv_l = (l_row[rr] > 0.0f) ? (1.0f / l_row[rr]) : 0.0f;
            device bfloat16_t* out_ptr = out_bf16 + (size_t(q_base + rr) * num_q_heads + h_q) * HD;
            for (int c = int(lane); c < HD; c += 32) {
                out_ptr[c] = bfloat16_t(my_o[rr * HD + c] * inv_l);
            }
        }
    } else {
        for (int rr = 0; rr < q_valid; ++rr) {
            if (lane == 0u) {
                m_out[size_t(q_base + rr) * num_q_heads + h_q] = m_row[rr];
                l_out[size_t(q_base + rr) * num_q_heads + h_q] = l_row[rr];
            }
            device float* acc_ptr = acc_out + (size_t(q_base + rr) * num_q_heads + h_q) * HD;
            for (int c = int(lane); c < HD; c += 32) {
                acc_ptr[c] = my_o[rr * HD + c];
            }
        }
    }
)metal";

inline std::vector<Array> prefill_flash_step_metal(
    const Array& q, const Array& r, const Array& sink, const Array& rel_proj_t,
    const Array& k_buf, const Array& v_buf,
    const Array& m_in, const Array& l_in, const Array& acc_in,
    int start_pos, int page_start, int valid_rows, int ring_cap,
    int window_size, int rel_extent, int d_rel, int gqa_ratio,
    bool is_ring, bool first_page, bool has_rel_bias, bool finalize,
    bool use_nax = mx::metal::is_nax_available()) {
    const int seq_q = q.shape(0);
    const int num_q_heads = q.shape(1);
    const int num_kv_heads = k_buf.shape(1);
    const int bq = use_nax ? 16 : 8;
    const int q_blocks = (seq_q + bq - 1) / bq;

    const int32_t params_buf[] = {
        seq_q, num_q_heads, num_kv_heads, start_pos, page_start,
        valid_rows, ring_cap, window_size, rel_extent
    };
    Array params(params_buf, {9}, mx::int32);
    const mx::Shape ml_sh = finalize ? mx::Shape{1} : mx::Shape{seq_q, num_q_heads};
    const mx::Shape acc_sh = finalize ? mx::Shape{1} : mx::Shape{seq_q, num_q_heads, 128};
    const mx::Shape out_sh = finalize ? mx::Shape{seq_q, num_q_heads, 128} : mx::Shape{1};

    if (use_nax) {
        static const auto kernel = vf::metal_kernel(
            "vf_inkling2_prefill_nax",
            {"q", "r", "sink", "rel_proj_t", "k_buf", "v_buf", "m_in", "l_in", "acc_in", "params"},
            {"m_out", "l_out", "acc_out", "out_bf16"},
            kPrefillNaxSource, kPrefillHeaderNax, true);
        return kernel(
            {q, r, sink, rel_proj_t, k_buf, v_buf, m_in, l_in, acc_in, params},
            {ml_sh, ml_sh, acc_sh, out_sh},
            {mx::float32, mx::float32, mx::float32, mx::bfloat16},
            {32 * q_blocks, gqa_ratio * num_kv_heads, 1}, {32, gqa_ratio, 1},
            {{"D_REL", d_rel}, {"GQA_RATIO", gqa_ratio}, {"IS_RING", is_ring},
             {"FIRST_PAGE", first_page}, {"HAS_REL_BIAS", has_rel_bias}, {"FINALIZE", finalize},
             {"HAS_WINDOW", window_size > 0}, {"ALPHA_SKIP", prefill_alpha_skip_enabled()}},
            std::nullopt, false, {});
    }

    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_prefill_simd",
        {"q", "r", "sink", "rel_proj_t", "k_buf", "v_buf", "m_in", "l_in", "acc_in", "params"},
        {"m_out", "l_out", "acc_out", "out_bf16"},
        kPrefillSimdSource, kPrefillHeaderSimd, true);
    return kernel(
        {q, r, sink, rel_proj_t, k_buf, v_buf, m_in, l_in, acc_in, params},
        {ml_sh, ml_sh, acc_sh, out_sh},
        {mx::float32, mx::float32, mx::float32, mx::bfloat16},
        {32 * q_blocks, gqa_ratio * num_kv_heads, 1}, {32, gqa_ratio, 1},
        {{"D_REL", d_rel}, {"GQA_RATIO", gqa_ratio}, {"IS_RING", is_ring},
         {"FIRST_PAGE", first_page}, {"HAS_REL_BIAS", has_rel_bias}, {"FINALIZE", finalize}},
        std::nullopt, false, {});
}

inline constexpr int kMaxPrefillRemoteBatchPages = 2;

// Metal 4 NAX 2-page remote FlashAttention prefill (BQ=16, BK=64, HEAD_DIM=128).
// Keeps m_row, l_row, o0 and o1 resident in registers across two consecutive remote
// pages (32 MiB KV working set, fitting in SLC) while preserving exact online softmax order.
inline constexpr auto kPrefillNaxRemote2pSource = R"metal(
    constexpr int BQ = 16;
    constexpr int BK = 64;
    constexpr int HD = 128;
    constexpr float LOG2E = 1.4426950408889634f;

    const int seq_q = params[0];
    const int num_q_heads = params[1];
    const int num_kv_heads = params[2];
    const int page_rows = params[3];
    const int batch_valid_rows = params[4];

    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int q_block = int(threadgroup_position_in_grid.x);
    const int kv_h = int(threadgroup_position_in_grid.y);
    const int h_q = kv_h * GQA_RATIO + int(sg);

    const int q_base = q_block * BQ;
    if (q_base >= seq_q || kv_h >= num_kv_heads) return;
    const int q_valid = min(BQ, seq_q - q_base);

    const int r0 = int(((lane >> 2) & 4u) | ((lane >> 1) & 3u));
    const int r1 = r0 + 8;
    const bool valid0 = (r0 < q_valid);
    const bool valid1 = (r1 < q_valid);

    using Extents = metal::dextents<int32_t, 2>;
    using Strides = metal::array<int32_t, 2>;
    using DevBf = metal::tensor<device bfloat, Extents, metal::tensor_inline>;

    constexpr auto qk64_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, BK, 64, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<qk64_desc, metal::execution_simdgroup> qk64_op;

    constexpr auto pv64_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 64, BK, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<pv64_desc, metal::execution_simdgroup> pv64_op;

    constexpr auto qk32_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 64, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<qk32_desc, metal::execution_simdgroup> qk32_op;

    constexpr auto pv32_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 64, 32, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<pv32_desc, metal::execution_simdgroup> pv32_op;

    const int q_row_stride = num_q_heads * HD;
    const int kv_row_stride = num_kv_heads * HD;
    const device bfloat* q_ptr =
        reinterpret_cast<const device bfloat*>(q) + (size_t(q_base) * num_q_heads + h_q) * HD;

    DevBf q_lo_dev((device bfloat*)q_ptr, Extents(64, q_valid), Strides{1, q_row_stride});
    DevBf q_hi_dev((device bfloat*)(q_ptr + 64), Extents(64, q_valid), Strides{1, q_row_stride});

    using QSlice = DevBf;
    using KSlice = DevBf;

    auto p64_reg = pv64_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto p32_reg = pv32_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    using PReg = metal::remove_addrspace_t<decltype(p64_reg)>;
    auto o0 = pv64_op.template get_destination_cooperative_tensor<PReg, KSlice, float>();
    auto o1 = pv64_op.template get_destination_cooperative_tensor<PReg, KSlice, float>();

    float m_row[2];
    float l_row[2];
    if constexpr (FIRST_PAGE) {
        m_row[0] = valid0 ? (float(sink[size_t(q_base + r0) * num_q_heads + h_q]) * LOG2E) : -INFINITY;
        m_row[1] = valid1 ? (float(sink[size_t(q_base + r1) * num_q_heads + h_q]) * LOG2E) : -INFINITY;
        l_row[0] = valid0 ? 1.0f : 0.0f;
        l_row[1] = valid1 ? 1.0f : 0.0f;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
            o0[i] = 0.0f;
            o1[i] = 0.0f;
        }
    } else {
        m_row[0] = valid0 ? m_in[size_t(q_base + r0) * num_q_heads + h_q] : -INFINITY;
        m_row[1] = valid1 ? m_in[size_t(q_base + r1) * num_q_heads + h_q] : -INFINITY;
        l_row[0] = valid0 ? l_in[size_t(q_base + r0) * num_q_heads + h_q] : 0.0f;
        l_row[1] = valid1 ? l_in[size_t(q_base + r1) * num_q_heads + h_q] : 0.0f;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
            if (o0.is_valid_element(i)) {
                const auto idx = o0.get_multidimensional_index(i);
                const int rr = int(idx[1]);
                const int cc = int(idx[0]);
                if (rr < q_valid) {
                    const size_t base = (size_t(q_base + rr) * num_q_heads + h_q) * HD;
                    o0[i] = acc_in[base + cc];
                    o1[i] = acc_in[base + 64 + cc];
                } else {
                    o0[i] = 0.0f;
                    o1[i] = 0.0f;
                }
            }
        }
    }

    const float scale_log2 = rsqrt(float(HD)) * LOG2E;

    for (int pg = 0; pg < 2; ++pg) {
        const int pg_valid = min(page_rows, max(0, batch_valid_rows - pg * page_rows));
        if (pg_valid <= 0) continue;
        const device bfloat* k_base =
            reinterpret_cast<const device bfloat*>(pg == 0 ? k0 : k1) + size_t(kv_h) * HD;
        const device bfloat* v_base =
            reinterpret_cast<const device bfloat*>(pg == 0 ? v0 : v1) + size_t(kv_h) * HD;

        int phys_start = 0;
        while (phys_start < pg_valid) {
            threadgroup_barrier(mem_flags::mem_none);
            const int step = min(BK, pg_valid - phys_start);
            const device bfloat* kt_ptr = k_base + size_t(phys_start) * kv_row_stride;
            const device bfloat* vt_ptr = v_base + size_t(phys_start) * kv_row_stride;

            auto run_kv_tile = [&](auto& qk_op, auto& pv_op, auto& p_reg, bool can_unmask) {
                auto s_acc = qk_op.template get_destination_cooperative_tensor<QSlice, KSlice, float>();
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
                    s_acc[i] = 0.0f;
                }

                DevBf k_lo((device bfloat*)kt_ptr, Extents(64, step), Strides{1, kv_row_stride});
                DevBf k_hi((device bfloat*)(kt_ptr + 64), Extents(64, step), Strides{1, kv_row_stride});
                qk_op.run(q_lo_dev, k_lo, s_acc);
                qk_op.run(q_hi_dev, k_hi, s_acc);

                float m_tile[2] = {-INFINITY, -INFINITY};
                const bool full_unmasked = can_unmask && (q_valid == BQ) && (step == BK);

                if (full_unmasked) {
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
                        const int rr = int(idx[1]);
                        const int cc = int(idx[0]);
                        const int slot = (rr >= 8) ? 1 : 0;
                        const bool rv = (slot == 0) ? valid0 : valid1;
                        const bool ok = rv && (cc < step);
                        const float val = ok ? (s_acc[i] * scale_log2) : -INFINITY;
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
                    const float pw = isfinite(val) ? fast::exp2(val - safe_m[slot]) : 0.0f;
                    l_tile[slot] += pw;
                    p_reg[i] = bfloat(pw);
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

                threadgroup_barrier(mem_flags::mem_none);
                DevBf v_lo((device bfloat*)vt_ptr, Extents(64, step), Strides{1, kv_row_stride});
                DevBf v_hi((device bfloat*)(vt_ptr + 64), Extents(64, step), Strides{1, kv_row_stride});
                pv_op.run(p_reg, v_lo, o0);
                pv_op.run(p_reg, v_hi, o1);
            };

            if (step <= 32) {
                run_kv_tile(qk32_op, pv32_op, p32_reg, false);
            } else {
                run_kv_tile(qk64_op, pv64_op, p64_reg, true);
            }

            phys_start += step;
        }
    }

    if constexpr (FINALIZE) {
        const float inv0 = (valid0 && l_row[0] > 0.0f) ? (1.0f / l_row[0]) : 0.0f;
        const float inv1 = (valid1 && l_row[1] > 0.0f) ? (1.0f / l_row[1]) : 0.0f;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
            if (o0.is_valid_element(i)) {
                const auto idx = o0.get_multidimensional_index(i);
                const int rr = int(idx[1]);
                const int cc = int(idx[0]);
                if (rr < q_valid) {
                    const float inv_l = (rr >= 8) ? inv1 : inv0;
                    device bfloat16_t* out_ptr =
                        out_bf16 + (size_t(q_base + rr) * num_q_heads + h_q) * HD;
                    out_ptr[cc] = bfloat16_t(o0[i] * inv_l);
                    out_ptr[64 + cc] = bfloat16_t(o1[i] * inv_l);
                }
            }
        }
    } else {
        if ((lane & 9u) == 0u) {
            if (valid0) {
                m_out[size_t(q_base + r0) * num_q_heads + h_q] = m_row[0];
                l_out[size_t(q_base + r0) * num_q_heads + h_q] = l_row[0];
            }
            if (valid1) {
                m_out[size_t(q_base + r1) * num_q_heads + h_q] = m_row[1];
                l_out[size_t(q_base + r1) * num_q_heads + h_q] = l_row[1];
            }
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
            if (o0.is_valid_element(i)) {
                const auto idx = o0.get_multidimensional_index(i);
                const int rr = int(idx[1]);
                const int cc = int(idx[0]);
                if (rr < q_valid) {
                    device float* acc_ptr =
                        acc_out + (size_t(q_base + rr) * num_q_heads + h_q) * HD;
                    acc_ptr[cc] = o0[i];
                    acc_ptr[64 + cc] = o1[i];
                }
            }
        }
    }
)metal";

// Metal 3 fallback for 2-page remote FlashAttention prefill (BQ=8, BK=32, HEAD_DIM=128).
inline constexpr auto kPrefillSimdRemote2pSource = R"metal(
    constexpr int BQ = 8;
    constexpr int BK = 32;
    constexpr int HD = 128;
    constexpr float LOG2E = 1.4426950408889634f;

    const int seq_q = params[0];
    const int num_q_heads = params[1];
    const int num_kv_heads = params[2];
    const int page_rows = params[3];
    const int batch_valid_rows = params[4];

    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = sg * 32u + lane;
    const uint n_threads = GQA_RATIO * 32u;
    const int q_block = int(threadgroup_position_in_grid.x);
    const int kv_h = int(threadgroup_position_in_grid.y);
    const int h_q = kv_h * GQA_RATIO + int(sg);

    const int q_base = q_block * BQ;
    if (q_base >= seq_q || kv_h >= num_kv_heads) return;
    const int q_valid = min(BQ, seq_q - q_base);

    threadgroup bfloat tg_kv[BK * HD];
    threadgroup float tg_s[GQA_RATIO * BQ * BK];
    threadgroup bfloat tg_p[GQA_RATIO * BQ * BK];
    threadgroup float tg_o[GQA_RATIO * BQ * HD];

    const int q_row_stride = num_q_heads * HD;
    const int kv_row_stride = num_kv_heads * HD;
    const device bfloat* q_ptr =
        reinterpret_cast<const device bfloat*>(q) + (size_t(q_base) * num_q_heads + h_q) * HD;

    threadgroup float* my_s = tg_s + sg * (BQ * BK);
    threadgroup bfloat* my_p = tg_p + sg * (BQ * BK);
    threadgroup float* my_o = tg_o + sg * (BQ * HD);

    float m_row[BQ];
    float l_row[BQ];
    for (int rr = 0; rr < BQ; ++rr) {
        if constexpr (FIRST_PAGE) {
            m_row[rr] = (rr < q_valid)
                ? (float(sink[size_t(q_base + rr) * num_q_heads + h_q]) * LOG2E) : -INFINITY;
            l_row[rr] = (rr < q_valid) ? 1.0f : 0.0f;
            for (int c = int(lane); c < HD; c += 32) {
                my_o[rr * HD + c] = 0.0f;
            }
        } else {
            m_row[rr] = (rr < q_valid) ? m_in[size_t(q_base + rr) * num_q_heads + h_q] : -INFINITY;
            l_row[rr] = (rr < q_valid) ? l_in[size_t(q_base + rr) * num_q_heads + h_q] : 0.0f;
            const size_t base = (size_t(q_base + rr) * num_q_heads + h_q) * HD;
            for (int c = int(lane); c < HD; c += 32) {
                my_o[rr * HD + c] = (rr < q_valid) ? acc_in[base + c] : 0.0f;
            }
        }
    }

    const float scale_log2 = rsqrt(float(HD)) * LOG2E;

    for (int pg = 0; pg < 2; ++pg) {
        const int pg_valid = min(page_rows, max(0, batch_valid_rows - pg * page_rows));
        if (pg_valid <= 0) continue;
        const device bfloat* k_base =
            reinterpret_cast<const device bfloat*>(pg == 0 ? k0 : k1) + size_t(kv_h) * HD;
        const device bfloat* v_base =
            reinterpret_cast<const device bfloat*>(pg == 0 ? v0 : v1) + size_t(kv_h) * HD;

        int phys_start = 0;
        while (phys_start < pg_valid) {
            const int step = min(BK, pg_valid - phys_start);

            for (int idx = int(tid); idx < BK * HD; idx += int(n_threads)) {
                const int kr = idx / HD;
                const int kc = idx % HD;
                tg_kv[idx] = (kr < step)
                    ? k_base[size_t(phys_start + kr) * kv_row_stride + kc]
                    : bfloat(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_matrix<float, 8, 8> s_mat[4];
            #pragma unroll
            for (int jb = 0; jb < 4; ++jb) {
                s_mat[jb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
            for (int kd = 0; kd < HD; kd += 8) {
                simdgroup_matrix<bfloat, 8, 8> mq;
                if (q_valid == BQ) {
                    simdgroup_load(mq, q_ptr + kd, q_row_stride);
                } else {
                    for (int idx = int(lane); idx < 64; idx += 32) {
                        const int rr = idx / 8;
                        const int cc = idx % 8;
                        my_p[idx] = (rr < q_valid) ? q_ptr[size_t(rr) * q_row_stride + kd + cc] : bfloat(0.0f);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    simdgroup_load(mq, my_p, 8);
                }
                #pragma unroll
                for (int jb = 0; jb < 4; ++jb) {
                    simdgroup_matrix<bfloat, 8, 8> mk;
                    simdgroup_load(mk, tg_kv + (jb * 8) * HD + kd, HD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s_mat[jb], mq, mk, s_mat[jb]);
                }
            }
            #pragma unroll
            for (int jb = 0; jb < 4; ++jb) {
                simdgroup_store(s_mat[jb], my_s + jb * 8, BK);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float alpha_row[BQ];
            for (int rr = 0; rr < q_valid; ++rr) {
                const bool ok = (int(lane) < step);
                const float val = ok ? (my_s[rr * BK + int(lane)] * scale_log2) : -INFINITY;
                const float m_tile = simd_max(val);
                const float m_old = m_row[rr];
                const float m_new = max(m_old, m_tile);
                const float sm = isfinite(m_new) ? m_new : 0.0f;
                const float al = isfinite(m_old) ? fast::exp2(m_old - sm) : 0.0f;
                const float pw = isfinite(val) ? fast::exp2(val - sm) : 0.0f;
                const float l_tile = simd_sum(pw);
                m_row[rr] = m_new;
                l_row[rr] = l_row[rr] * al + l_tile;
                alpha_row[rr] = al;
                my_p[rr * BK + int(lane)] = bfloat(pw);
            }
            for (int rr = q_valid; rr < BQ; ++rr) {
                alpha_row[rr] = 1.0f;
                my_p[rr * BK + int(lane)] = bfloat(0.0f);
            }
            for (int rr = 0; rr < q_valid; ++rr) {
                const float al = alpha_row[rr];
                for (int c = int(lane); c < HD; c += 32) {
                    my_o[rr * HD + c] *= al;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int idx = int(tid); idx < BK * HD; idx += int(n_threads)) {
                const int kr = idx / HD;
                const int kc = idx % HD;
                tg_kv[idx] = (kr < step)
                    ? v_base[size_t(phys_start + kr) * kv_row_stride + kc]
                    : bfloat(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int db = 0; db < HD; db += 32) {
                simdgroup_matrix<float, 8, 8> o_mat[4];
                #pragma unroll
                for (int jb = 0; jb < 4; ++jb) {
                    simdgroup_load(o_mat[jb], my_o + db + jb * 8, HD);
                }
                for (int kb = 0; kb < BK; kb += 8) {
                    simdgroup_matrix<bfloat, 8, 8> mp;
                    simdgroup_load(mp, my_p + kb, BK);
                    #pragma unroll
                    for (int jb = 0; jb < 4; ++jb) {
                        simdgroup_matrix<bfloat, 8, 8> mv;
                        simdgroup_load(mv, tg_kv + kb * HD + db + jb * 8, HD);
                        simdgroup_multiply_accumulate(o_mat[jb], mp, mv, o_mat[jb]);
                    }
                }
                #pragma unroll
                for (int jb = 0; jb < 4; ++jb) {
                    simdgroup_store(o_mat[jb], my_o + db + jb * 8, HD);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            phys_start += step;
        }
    }

    if constexpr (FINALIZE) {
        for (int rr = 0; rr < q_valid; ++rr) {
            const float inv_l = (l_row[rr] > 0.0f) ? (1.0f / l_row[rr]) : 0.0f;
            device bfloat16_t* out_ptr = out_bf16 + (size_t(q_base + rr) * num_q_heads + h_q) * HD;
            for (int c = int(lane); c < HD; c += 32) {
                out_ptr[c] = bfloat16_t(my_o[rr * HD + c] * inv_l);
            }
        }
    } else {
        for (int rr = 0; rr < q_valid; ++rr) {
            if (lane == 0u) {
                m_out[size_t(q_base + rr) * num_q_heads + h_q] = m_row[rr];
                l_out[size_t(q_base + rr) * num_q_heads + h_q] = l_row[rr];
            }
            device float* acc_ptr = acc_out + (size_t(q_base + rr) * num_q_heads + h_q) * HD;
            for (int c = int(lane); c < HD; c += 32) {
                acc_ptr[c] = my_o[rr * HD + c];
            }
        }
    }
)metal";

inline std::vector<Array> prefill_flash_remote_pair_metal(
    const Array& q, const Array& sink,
    const Array& k0, const Array& v0, const Array& k1, const Array& v1,
    const Array& m_in, const Array& l_in, const Array& acc_in,
    int page_rows, int batch_valid_rows, int gqa_ratio,
    bool first_page, bool finalize,
    bool use_nax = mx::metal::is_nax_available()) {
    const int seq_q = q.shape(0);
    const int num_q_heads = q.shape(1);
    const int num_kv_heads = k0.shape(1);
    const int bq = use_nax ? 16 : 8;
    const int q_blocks = (seq_q + bq - 1) / bq;

    const int32_t params_buf[] = {
        seq_q, num_q_heads, num_kv_heads, page_rows, batch_valid_rows
    };
    Array params(params_buf, {5}, mx::int32);
    const mx::Shape ml_sh = finalize ? mx::Shape{1} : mx::Shape{seq_q, num_q_heads};
    const mx::Shape acc_sh = finalize ? mx::Shape{1} : mx::Shape{seq_q, num_q_heads, 128};
    const mx::Shape out_sh = finalize ? mx::Shape{seq_q, num_q_heads, 128} : mx::Shape{1};

    if (use_nax) {
        static const auto kernel = vf::metal_kernel(
            "vf_inkling2_prefill_nax_remote_2p",
            {"q", "sink", "k0", "v0", "k1", "v1", "m_in", "l_in", "acc_in", "params"},
            {"m_out", "l_out", "acc_out", "out_bf16"},
            kPrefillNaxRemote2pSource, kPrefillHeaderNax, true);
        return kernel(
            {q, sink, k0, v0, k1, v1, m_in, l_in, acc_in, params},
            {ml_sh, ml_sh, acc_sh, out_sh},
            {mx::float32, mx::float32, mx::float32, mx::bfloat16},
            {32 * q_blocks, gqa_ratio * num_kv_heads, 1}, {32, gqa_ratio, 1},
            {{"GQA_RATIO", gqa_ratio}, {"FIRST_PAGE", first_page}, {"FINALIZE", finalize},
             {"ALPHA_SKIP", prefill_alpha_skip_enabled()}},
            std::nullopt, false, {});
    }

    static const auto kernel = vf::metal_kernel(
        "vf_inkling2_prefill_simd_remote_2p",
        {"q", "sink", "k0", "v0", "k1", "v1", "m_in", "l_in", "acc_in", "params"},
        {"m_out", "l_out", "acc_out", "out_bf16"},
        kPrefillSimdRemote2pSource, kPrefillHeaderSimd, true);
    return kernel(
        {q, sink, k0, v0, k1, v1, m_in, l_in, acc_in, params},
        {ml_sh, ml_sh, acc_sh, out_sh},
        {mx::float32, mx::float32, mx::float32, mx::bfloat16},
        {32 * q_blocks, gqa_ratio * num_kv_heads, 1}, {32, gqa_ratio, 1},
        {{"GQA_RATIO", gqa_ratio}, {"FIRST_PAGE", first_page}, {"FINALIZE", finalize}},
        std::nullopt, false, {});
}

}  // namespace attn_prefill_detail

// SWA-1040 ring tiled FlashAttention prefill (HEAD_DIM = 128, q_len <= slack).
inline Array inkling2_swa_attention_prefill(const Array& q, const Array& r, const Array& sink,
                                            const Array& rel_proj_t, const SwaRingKvCache& ring,
                                            int start_pos, int window_size, int rel_extent,
                                            int d_rel) {
    const int num_q_heads = q.shape(1);
    const int gqa_ratio = num_q_heads / ring.num_kv_heads();
    Array dummy_f32 = mx::zeros({1}, mx::float32);
    return attn_prefill_detail::prefill_flash_step_metal(
        q, r, sink, rel_proj_t, ring.raw_k(), ring.raw_v(),
        dummy_f32, dummy_f32, dummy_f32,
        start_pos, 0, ring.length(), ring.ring_capacity(),
        window_size, rel_extent, d_rel, gqa_ratio,
        true, true, true, true)[3];
}

// Linear SWA tiled FlashAttention prefill over a contiguous [hist + chunk, num_kv, 128]
// buffer starting at lin_base_pos (used when chunk length > ring slack so the 1040-slot
// ring is never overwritten before chunk queries finish reading prior window keys).
inline Array inkling2_swa_attention_linear_prefill(const Array& q, const Array& r,
                                                   const Array& sink, const Array& rel_proj_t,
                                                   const Array& k_lin, const Array& v_lin,
                                                   int start_pos, int lin_base_pos,
                                                   int window_size, int rel_extent,
                                                   int d_rel) {
    const int num_q_heads = q.shape(1);
    const int gqa_ratio = num_q_heads / k_lin.shape(1);
    Array dummy_f32 = mx::zeros({1}, mx::float32);
    return attn_prefill_detail::prefill_flash_step_metal(
        q, r, sink, rel_proj_t, k_lin, v_lin,
        dummy_f32, dummy_f32, dummy_f32,
        start_pos, lin_base_pos, k_lin.shape(0), 0,
        window_size, rel_extent, d_rel, gqa_ratio,
        false, true, true, true)[3];
}

// Global-4096 tiled FlashAttention prefill (HEAD_DIM = 128, q_len > 8).
// Remote pages run pure BF16 FlashAttention (HAS_REL_BIAS=false) and batch up to
// max_remote_batch consecutive pages per launch to keep FP32 accumulators in registers.
inline Array inkling2_global_attention_prefill(
    const Array& q, const Array& r, const Array& sink,
    const Array& rel_proj_t, const PagedKvPool& pool,
    int start_pos, int total_len, int rel_extent,
    int d_rel, int max_remote_batch = attn_prefill_detail::kMaxPrefillRemoteBatchPages,
    bool use_nax = mx::metal::is_nax_available()) {
    const int t_len = q.shape(0);
    const int num_q_heads = q.shape(1);
    const int gqa_ratio = num_q_heads / pool.num_kv_heads();
    const int max_q_pos = start_pos + t_len - 1;
    const int page_rows = pool.page_rows();
    const int clamped_len = std::min(total_len, max_q_pos + 1);
    const int active_pages = (clamped_len + page_rows - 1) / page_rows;
    const int batch_cap = std::clamp(max_remote_batch, 1, attn_prefill_detail::kMaxPrefillRemoteBatchPages);

    Array dummy_f32 = mx::zeros({1}, mx::float32);
    Array m_cur = dummy_f32;
    Array l_cur = dummy_f32;
    Array acc_cur = dummy_f32;
    std::vector<Array> prev_eval;

    const bool has_rot4 = pool.has_rot4_pages();
    int pipe_stride = attn_prefill_detail::global_prefill_pipe_stride(
        t_len, num_q_heads, active_pages,
        attn_prefill_detail::global_prefill_pipe_mode(),
        attn_prefill_detail::global_prefill_pipe_working_set_bytes());
    if (has_rot4) {
        pipe_stride = pipe_stride > 0 ? std::min(pipe_stride, 2) : 2;
    }
    int steps_since_eval = 0;
    auto maybe_fence = [&]() {
        if (pipe_stride <= 0) return;
        if (++steps_since_eval < pipe_stride) return;
        steps_since_eval = 0;
        std::vector<Array> cur_eval = {m_cur, l_cur, acc_cur};
        vf::async_eval(cur_eval);
        ++attn_prefill_detail::global_prefill_pipe_submissions;
        if (!prev_eval.empty()) {
            mx::eval(prev_eval);
            ++attn_prefill_detail::global_prefill_pipe_fences;
        }
        prev_eval = std::move(cur_eval);
    };

    auto resolve_page_kv = [&](const KvPage& raw) -> std::pair<Array, Array> {
        if (!raw.is_rot4()) {
            return {raw.k, raw.v};
        }
        const auto& chunk = pool.rot4_chunks().at(static_cast<size_t>(raw.rot4_chunk_idx));
        ++rot4_prefill_dequant_pages;
        return dequant_page_rot4_to_bf16_metal(
            chunk.blob, chunk.cap_rows, raw.rot4_page_offset,
            raw.capacity_rows, pool.num_kv_heads(), pool.head_dim());
    };

    int p = 0;
    while (p < active_pages) {
        const int page_start = p * page_rows;
        const int valid_rows = pool.page_valid_rows(static_cast<size_t>(p), clamped_len);
        const int page_end = page_start + valid_rows - 1;
        const bool is_remote = (page_end <= start_pos - rel_extent);

        if (is_remote && batch_cap >= 2 && p + 1 < active_pages) {
            const int np = p + 1;
            const int np_start = np * page_rows;
            const int np_valid = pool.page_valid_rows(static_cast<size_t>(np), clamped_len);
            const int np_end = np_start + np_valid - 1;
            if (np_end <= start_pos - rel_extent) {
                const bool first_page = (p == 0);
                const bool last_page = (p + 2 == active_pages);
                const auto& raw0 = pool.raw_page(static_cast<size_t>(p));
                const auto& raw1 = pool.raw_page(static_cast<size_t>(np));
                auto [k0, v0] = resolve_page_kv(raw0);
                auto [k1, v1] = resolve_page_kv(raw1);
                auto outs = attn_prefill_detail::prefill_flash_remote_pair_metal(
                    q, sink, k0, v0, k1, v1, m_cur, l_cur, acc_cur,
                    page_rows, valid_rows + np_valid, gqa_ratio, first_page, last_page, use_nax);
                if (last_page) {
                    if (!prev_eval.empty()) {
                        vf::async_eval(outs[3]);
                        mx::eval(prev_eval);
                        ++attn_prefill_detail::global_prefill_pipe_fences;
                    }
                    return outs[3];
                }
                m_cur = outs[0];
                l_cur = outs[1];
                acc_cur = outs[2];
                maybe_fence();
                p += 2;
                continue;
            }
        }

        const bool first_page = (p == 0);
        const bool last_page = (p + 1 == active_pages);
        const auto& raw = pool.raw_page(static_cast<size_t>(p));
        auto [kp, vp] = resolve_page_kv(raw);

        auto outs = attn_prefill_detail::prefill_flash_step_metal(
            q, r, sink, rel_proj_t, kp, vp,
            m_cur, l_cur, acc_cur,
            start_pos, page_start, valid_rows, 0, 0, rel_extent,
            d_rel, gqa_ratio, false, first_page, !is_remote, last_page, use_nax);

        if (last_page) {
            if (!prev_eval.empty()) {
                vf::async_eval(outs[3]);
                mx::eval(prev_eval);
                ++attn_prefill_detail::global_prefill_pipe_fences;
            }
            return outs[3];
        }
        m_cur = outs[0];
        l_cur = outs[1];
        acc_cur = outs[2];
        maybe_fence();
        ++p;
    }
    return mx::zeros({t_len, num_q_heads, 128}, mx::bfloat16);
}

}  // namespace vf::inkling2
