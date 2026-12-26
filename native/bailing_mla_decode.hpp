#pragma once

#include "bailing_state.hpp"
#include "metal_kernel.hpp"
#include "row_contiguous.hpp"
#include "stream_sync.hpp"

#include <array>
#include <atomic>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <span>
#include <string_view>

namespace vf::bailing {

inline bool mla_decode_paged_supported(int r_kv, int rope_dim, int page_rows) {
    return r_kv == 512 && rope_dim == 64 && page_rows > 0 &&
        mx::default_device() == mx::Device::gpu;
}

inline std::atomic<uint64_t>& bailing_mla_decode_batch_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t bailing_mla_decode_batch_dispatch_count() {
    return bailing_mla_decode_batch_dispatch_counter().load(std::memory_order_relaxed);
}

inline bool& bailing_mla_decode_batch_dispatch_counter_paused() {
    thread_local bool paused = false;
    return paused;
}

struct PauseMlaDecodeBatchDispatchCounter {
    bool saved = bailing_mla_decode_batch_dispatch_counter_paused();
    PauseMlaDecodeBatchDispatchCounter() noexcept {
        bailing_mla_decode_batch_dispatch_counter_paused() = true;
    }
    ~PauseMlaDecodeBatchDispatchCounter() noexcept {
        bailing_mla_decode_batch_dispatch_counter_paused() = saved;
    }
};

// Set VESPERFORGE_BAILING_MLA_DECODE_BATCH=0 to select per-lane paged MLA decode.
inline bool bailing_mla_decode_batch_enabled() {
    const char* env = std::getenv("VESPERFORGE_BAILING_MLA_DECODE_BATCH");
    return !(env && std::string_view(env) == "0");
}

// Set VESPERFORGE_BAILING_MLA_ABSORB_ROWS=0 to keep stock row_exact_matmul for
// multi-row (R in 2..8) FP32 MLA w_uk and w_uv_t absorption.
inline bool bailing_mla_absorb_rows_enabled() {
    const char* env = std::getenv("VESPERFORGE_BAILING_MLA_ABSORB_ROWS");
    return !(env && std::string_view(env) == "0");
}

// Set VESPERFORGE_BAILING_MLA_COHORT_HOIST=0 to disable Verify-Cohort w_uk/w_uv_t hoisting.
inline bool bailing_mla_cohort_hoist_enabled() {
    const char* env = std::getenv("VESPERFORGE_BAILING_MLA_COHORT_HOIST");
    return !(env && std::string_view(env) == "0");
}

inline std::atomic<uint64_t>& bailing_mla_absorb_rows_uk_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline std::atomic<uint64_t>& bailing_mla_absorb_rows_uv_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t bailing_mla_absorb_rows_uk_dispatch_count() {
    return bailing_mla_absorb_rows_uk_dispatch_counter().load(std::memory_order_relaxed);
}

inline uint64_t bailing_mla_absorb_rows_uv_dispatch_count() {
    return bailing_mla_absorb_rows_uv_dispatch_counter().load(std::memory_order_relaxed);
}

inline uint64_t bailing_mla_absorb_rows_dispatch_count() {
    return bailing_mla_absorb_rows_uk_dispatch_count() +
        bailing_mla_absorb_rows_uv_dispatch_count();
}

inline bool& bailing_mla_absorb_rows_dispatch_counter_paused() {
    thread_local bool paused = false;
    return paused;
}

struct PauseMlaAbsorbRowsDispatchCounter {
    bool saved = bailing_mla_absorb_rows_dispatch_counter_paused();
    PauseMlaAbsorbRowsDispatchCounter() noexcept {
        bailing_mla_absorb_rows_dispatch_counter_paused() = true;
    }
    ~PauseMlaAbsorbRowsDispatchCounter() noexcept {
        bailing_mla_absorb_rows_dispatch_counter_paused() = saved;
    }
};

namespace mla_decode_detail {

inline constexpr int batch_pages = 22;
static_assert(batch_pages + 4 + 3 < 31);
inline constexpr int multi_lane_max_lanes = 4;
inline constexpr int multi_lane_pages_per_lane = 6;
static_assert(multi_lane_max_lanes * multi_lane_pages_per_lane + 3 + 3 < 31);

inline constexpr auto register_geometry = R"metal(
    const int block = int(threadgroup_position_in_grid.z);
    const int head = int(thread_position_in_grid.y);
    const int query = int(threadgroup_position_in_grid.x);
)metal";

inline constexpr auto shared_geometry = R"metal(
    constexpr int tile_rows = 8;
    const int block = int(threadgroup_position_in_grid.y);
    const int head_groups = (dims[0] + 7) / 8;
    const int group = int(threadgroup_position_in_grid.x);
    const int head = (group % head_groups) * 8 + int(simdgroup_index_in_threadgroup);
    const int tid = int(thread_index_in_threadgroup);
    const int query = group / head_groups;
    threadgroup vec<bfloat16_t, 4> c_tile[tile_rows][128];
    threadgroup vec<bfloat16_t, 4> pe_tile[tile_rows][16];
)metal";

inline constexpr auto partial_begin = R"metal(
    const int lane = int(thread_index_in_simdgroup);
    constexpr int lane_stride = Q8 ? 4 : 1;
    constexpr int vector_stride = Q8 ? 1 : 32;
    constexpr int rope_stride = Q8 ? 2 : 1;
    constexpr int rope_gap = Q8 ? 1 : 32;
    const int heads = dims[0];
    const int queries = dims[1];
    const int block_rows = dims[2];
    const int page_rows = dims[3];
    const int start = dims[4];
    const int total = dims[5];
    const int batch_start = dims[6];
    const int local_start = block * block_rows;
    const int page = local_start / page_rows;
    const int row_start = local_start % page_rows;
    const int count = min(block_rows, min(total, start + query + 1) - batch_start - local_start);
    const size_t partial = (size_t(block) * heads + head) * queries + query;
    float m = -INFINITY;
    float l = 0.0f;
    float4 accum[4] = {};

    if (count > 0) {
        const size_t q = size_t(min(head, heads - 1)) * queries + query;
        float4 qc[4];
        const auto qv = reinterpret_cast<const device packed_float4*>(q_abs) + q * 128 + lane * lane_stride;
        for (int j = 0; j < 4; ++j) {
            qc[j] = float4(qv[j * vector_stride]);
        }
        const float qp0 = q_pe[q * 64 + lane * rope_stride];
        const float qp1 = q_pe[q * 64 + lane * rope_stride + rope_gap];
)metal";

inline constexpr auto register_loop = R"metal(
        // Pair rows inside the causal prefix, including an odd final row.
        for (int i = 0; i < count; i += 2) {
            const int r0 = row_start + i;
            const bool paired = i + 1 < count;
            const int r1 = r0 + int(paired);
            float4 c0[4];
            float4 c1[4];
            float d0 = 0.0f;
            float d1 = 0.0f;
            for (int j = 0; j < 4; ++j) {
                const int col = (lane * lane_stride + j * vector_stride) * 4;
                c0[j] = read_c(r0, col);
                c1[j] = read_c(r1, col);
                d0 += dot(qc[j], c0[j]);
                d1 += dot(qc[j], c1[j]);
            }
            d0 = fma(qp0, read_pe(r0, lane), d0);
            d1 = fma(qp0, read_pe(r1, lane), d1);
            d0 = fma(qp1, read_pe(r0, lane + 32), d0);
            d1 = fma(qp1, read_pe(r1, lane + 32), d1);
            const float s0 = simd_sum(d0) * scale;
            const float s1 = simd_sum(d1) * scale;
            const float next = max(m, max(s0, s1));
            const float keep = (m == -INFINITY) ? 0.0f : fast::exp(m - next);
            const float w0 = fast::exp(s0 - next);
            const float w1 = paired ? fast::exp(s1 - next) : 0.0f;
            m = next;
            l = fma(l, keep, w0) + w1;
            for (int j = 0; j < 4; ++j) {
                accum[j] = fma(w1, c1[j], fma(w0, c0[j], accum[j] * keep));
            }
        }
    }

)metal";

inline constexpr auto shared_loop = R"metal(
        // All eight simdgroups have the same query and the same causal extent.
        for (int base = 0; base < count; base += tile_rows) {
            const int tile_count = min(tile_rows, count - base);
            for (int idx = tid; idx < (tile_count << 7); idx += 256) {
                const int row = idx >> 7;
                const int col = idx & 127;
                c_tile[row][col] = read_c(row_start + base + row, col * 4);
            }
            for (int idx = tid; idx < (tile_count << 4); idx += 256) {
                const int row = idx >> 4;
                const int col = idx & 15;
                pe_tile[row][col] = read_pe4(row_start + base + row, col * 4);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = 0; i < tile_count; i += 2) {
                const bool paired = i + 1 < tile_count;
                const int second = i + int(paired);
                float d0 = 0.0f;
                float d1 = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    const int col = lane * 4 + j;
                    d0 += dot(qc[j], float4(c_tile[i][col]));
                    d1 += dot(qc[j], float4(c_tile[second][col]));
                }
                const int pe_vec = lane / 2;
                const int pe_lane = (lane % 2) * 2;
                d0 = fma(qp0, float(pe_tile[i][pe_vec][pe_lane]), d0);
                d1 = fma(qp0, float(pe_tile[second][pe_vec][pe_lane]), d1);
                d0 = fma(qp1, float(pe_tile[i][pe_vec][pe_lane + 1]), d0);
                d1 = fma(qp1, float(pe_tile[second][pe_vec][pe_lane + 1]), d1);
                const float s0 = simd_sum(d0) * scale;
                const float s1 = simd_sum(d1) * scale;
                const float next = max(m, paired ? max(s0, s1) : s0);
                const float keep = (m == -INFINITY) ? 0.0f : fast::exp(m - next);
                const float w0 = fast::exp(s0 - next);
                const float w1 = paired ? fast::exp(s1 - next) : 0.0f;
                m = next;
                l = fma(l, keep, w0) + w1;
                for (int j = 0; j < 4; ++j) {
                    const int col = lane * 4 + j;
                    accum[j] = fma(w0, float4(c_tile[i][col]), accum[j] * keep);
                    if (paired) {
                        accum[j] = fma(w1, float4(c_tile[second][col]), accum[j]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

)metal";

inline constexpr auto partial_end = R"metal(
    if (head >= heads) return;
    if (lane == 0) {
        part_m[partial] = m;
        part_l[partial] = l;
    }
    auto dest = reinterpret_cast<device float4*>(part_o) + partial * 128 + lane * lane_stride;
    for (int j = 0; j < 4; ++j) {
        dest[j * vector_stride] = accum[j];
    }
)metal";

inline constexpr auto nax_header = R"metal(
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
)metal";

// 8-SG (256-thread) H=32 geometry: shares each KV block across 32 heads in one TG.
// KV blocks run along grid.x and (head group, query) pairs along grid.y. This order
// measured faster than the transposed grid for two or more queries at 32K to 1M
// contexts and matched it for one query.
inline constexpr auto nax_geometry = R"metal(
    const int block = int(threadgroup_position_in_grid.x);
    const int head_groups = dims[0] / 32;
    const int group = int(threadgroup_position_in_grid.y);
    const int head_base = (group % head_groups) * 32;
    const int query = group / head_groups;
    const int heads = dims[0];
    const int queries = dims[1];
    const int block_rows = dims[2];
    const int page_rows = dims[3];
    const int start = dims[4];
    const int total = dims[5];
    const int batch_start = dims[6];
    const int local_start = block * block_rows;
    const int page = local_start / page_rows;
    const int row_start = local_start % page_rows;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint hg = sg >> 2;
    const uint sg_col = sg & 3u;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = thread_index_in_threadgroup;
    const int head = head_base + int(hg) * 16;
    const int col_base = int(sg_col) * 128;
    const int count = min(block_rows, min(total, start + query + 1) - batch_start - local_start);
    const size_t partial = (size_t(block) * heads + head) * queries + query;
)metal";

inline constexpr auto nax_bf16_loop = R"metal(
    constexpr int H = 16;
    constexpr int BK = 32;
    constexpr int D = 512;
    constexpr int kv_stride = 576;

    // 18.125 KiB TG SRAM (scores 16 KiB + prob_hi 2 KiB + keep 128 B).
    threadgroup float scores[2][4][H][BK];
    threadgroup bfloat prob_hi[2][H][BK];
    threadgroup float keep[2][H];

    using Extents = metal::dextents<int32_t, 2>;
    using Strides = metal::array<int32_t, 2>;
    using DevBf = metal::tensor<device bfloat, Extents, metal::tensor_inline>;
    using ShBf = metal::tensor<threadgroup bfloat, Extents, metal::tensor_inline>;
    using ShF = metal::tensor<threadgroup float, Extents, metal::tensor_inline>;
    constexpr auto accumulate = mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate;
    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(H, BK, 64, false, true, true, accumulate);
    constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(H, 64, BK, false, false, true, accumulate);
    mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;

    const auto load_q = [&](auto& dst, const device float* q, int stride, int col) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < dst.get_capacity(); ++i) {
            if (dst.is_valid_element(i)) {
                const auto idx = dst.get_multidimensional_index(i);
                dst[i] = bfloat(q[(size_t(idx[1]) * queries + query) * stride + col + idx[0]]);
            }
        }
    };
    using Q = decltype(qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>());
    Q q0, q1, qp;
    if (count > 0) {
        const auto qa_head = q_abs + size_t(head) * queries * D;
        const auto qp_head = q_pe + size_t(head) * queries * 64;
        load_q(q0, qa_head, D, col_base);
        load_q(q1, qa_head, D, col_base + 64);
        if (sg_col == 0) {
            load_q(qp, qp_head, 64, 0);
        }
    }

    ShF s_sh(&scores[hg][sg_col][0][0], Extents(BK, H), Strides{1, BK});
    ShBf hi_sh(&prob_hi[hg][0][0], Extents(BK, H), Strides{1, BK});
    using P = decltype(hi_sh.template slice<BK, H>(0, 0));
    auto s_acc = qk_op.template get_destination_cooperative_tensor<DevBf, DevBf, float>();
    auto o0 = pv_op.template get_destination_cooperative_tensor<P, DevBf, float>();
    decltype(o0) o1;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        o0[i] = 0.0f;
        o1[i] = 0.0f;
    }
    float m_val = -INFINITY;
    float l_val = 0.0f;

    for (int base = 0; base < count; base += BK) {
        const int tc = min(BK, count - base);
        const int row = row_start + base;
        const auto ptr = (device bfloat*)kv + size_t(row) * kv_stride + col_base;
        DevBf k0(ptr, Extents(64, tc), Strides{1, kv_stride});
        DevBf k1(ptr + 64, Extents(64, tc), Strides{1, kv_stride});
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
            s_acc[i] = 0.0f;
        }
        qk_op.run(q0, k0, s_acc);
        qk_op.run(q1, k1, s_acc);
        if (sg_col == 0) {
            const auto pe_ptr = (device bfloat*)kv + size_t(row) * kv_stride + D;
            DevBf pe(pe_ptr, Extents(64, tc), Strides{1, kv_stride});
            qk_op.run(qp, pe, s_acc);
        }
        s_acc.store(s_sh.template slice<BK, H>(0, 0));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) {
            const uint h = sg_col * 4 + r;
            const float s = int(lane) < tc
                ? ((scores[hg][0][h][lane] + scores[hg][1][h][lane]) +
                   (scores[hg][2][h][lane] + scores[hg][3][h][lane])) * scale
                : -INFINITY;
            const float old_m = simd_broadcast(m_val, r);
            const float old_l = simd_broadcast(l_val, r);
            const float next_m = max(old_m, simd_max(s));
            const float alpha = (old_m == -INFINITY) ? 0.0f : fast::exp(old_m - next_m);
            const float p = (s == -INFINITY) ? 0.0f : fast::exp(s - next_m);
            const float next_l = fma(old_l, alpha, simd_sum(p));
            if (lane == r) {
                m_val = next_m;
                l_val = next_l;
                keep[hg][h] = alpha;
            }
            prob_hi[hg][h][lane] = bfloat(p);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
            if (o0.is_valid_element(i)) {
                const float alpha = keep[hg][o0.get_multidimensional_index(i)[1]];
                o0[i] *= alpha;
                o1[i] *= alpha;
            }
        }
        auto p_hi = hi_sh.template slice<BK, H>(0, 0);
        pv_op.run(p_hi, k0, o0);
        pv_op.run(p_hi, k1, o1);
        // Barrier 1 of next tile protects prob_hi and keep before overwrite.
    }

    if (lane < 4) {
        const size_t p = partial + (sg_col * 4 + lane) * queries;
        part_m[p] = m_val;
        part_l[p] = l_val;
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        if (o0.is_valid_element(i)) {
            const auto idx = o0.get_multidimensional_index(i);
            const size_t dst = (partial + size_t(idx[1]) * queries) * D + col_base + idx[0];
            part_o[dst] = o0[i];
            part_o[dst + 64] = o1[i];
        }
    }
)metal";

inline constexpr auto nax_q8_loop = R"metal(
    constexpr int H = 16;
    constexpr int BK = 16;
    constexpr int D = 512;
    constexpr int D_PAD = 520;
    constexpr int q8_row_bytes = 672;
    constexpr int pe_stride_bf = 336;

    // Padded 16.25 KiB c_q8 + 8 KiB scores + 1 KiB prob_hi = 25.4 KiB (<= 32 KiB).
    threadgroup float scores[2][4][H][BK];
    threadgroup bfloat prob_hi[2][H][BK];
    threadgroup float keep[2][H];
    alignas(16) threadgroup bfloat c_q8[BK * D_PAD];

    using Extents = metal::dextents<int32_t, 2>;
    using Strides = metal::array<int32_t, 2>;
    using DevBf = metal::tensor<device bfloat, Extents, metal::tensor_inline>;
    using ShBf = metal::tensor<threadgroup bfloat, Extents, metal::tensor_inline>;
    using ShF = metal::tensor<threadgroup float, Extents, metal::tensor_inline>;
    constexpr auto accumulate = mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate;
    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(H, BK, 64, false, true, true, accumulate);
    constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(H, 64, BK, false, false, true, accumulate);
    mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;

    const auto load_q = [&](auto& dst, const device float* q, int stride, int col) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < dst.get_capacity(); ++i) {
            if (dst.is_valid_element(i)) {
                const auto idx = dst.get_multidimensional_index(i);
                dst[i] = bfloat(q[(size_t(idx[1]) * queries + query) * stride + col + idx[0]]);
            }
        }
    };
    using Q = decltype(qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>());
    Q q0, q1, qp;
    if (count > 0) {
        const auto qa_head = q_abs + size_t(head) * queries * D;
        const auto qp_head = q_pe + size_t(head) * queries * 64;
        load_q(q0, qa_head, D, col_base);
        load_q(q1, qa_head, D, col_base + 64);
        if (sg_col == 0) {
            load_q(qp, qp_head, 64, 0);
        }
    }

    ShF s_sh(&scores[hg][sg_col][0][0], Extents(BK, H), Strides{1, BK});
    ShBf hi_sh(&prob_hi[hg][0][0], Extents(BK, H), Strides{1, BK});
    using P = decltype(hi_sh.template slice<BK, H>(0, 0));
    auto s_acc = qk_op.template get_destination_cooperative_tensor<ShBf, ShBf, float>();
    auto o0 = pv_op.template get_destination_cooperative_tensor<P, ShBf, float>();
    decltype(o0) o1;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        o0[i] = 0.0f;
        o1[i] = 0.0f;
    }
    float m_val = -INFINITY;
    float l_val = 0.0f;

    // 256 threads unpack 16 rows x 32 chunks of 16 bytes in 2 iterations per thread.
    const uint u_row0 = tid >> 5;
    const uint u_c16 = tid & 31;
    const uint u_col = u_c16 * 16;
    const uint u_scale_idx = u_c16 >> 1;

    for (int base = 0; base < count; base += BK) {
        const int tc = min(BK, count - base);
        const int row = row_start + base;

        #pragma clang loop unroll(full)
        for (uint r = u_row0; r < BK; r += 8) {
            threadgroup bfloat4* dst = reinterpret_cast<threadgroup bfloat4*>(&c_q8[r * D_PAD + u_col]);
            if (int(r) < tc) {
                const device uint8_t* rp = kv + size_t(row + int(r)) * q8_row_bytes;
                const float s = float(reinterpret_cast<const device bfloat*>(rp + 512)[u_scale_idx]);
                const device char4* qp4 = reinterpret_cast<const device char4*>(rp + u_col);
                dst[0] = bfloat4(float4(qp4[0]) * s);
                dst[1] = bfloat4(float4(qp4[1]) * s);
                dst[2] = bfloat4(float4(qp4[2]) * s);
                dst[3] = bfloat4(float4(qp4[3]) * s);
            } else {
                dst[0] = bfloat4(bfloat(0.0f));
                dst[1] = bfloat4(bfloat(0.0f));
                dst[2] = bfloat4(bfloat(0.0f));
                dst[3] = bfloat4(bfloat(0.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ShBf k0(&c_q8[col_base], Extents(64, tc), Strides{1, D_PAD});
        ShBf k1(&c_q8[col_base + 64], Extents(64, tc), Strides{1, D_PAD});
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
            s_acc[i] = 0.0f;
        }
        qk_op.run(q0, k0, s_acc);
        qk_op.run(q1, k1, s_acc);
        if (sg_col == 0) {
            const auto pe_ptr = (device bfloat*)(kv + size_t(row) * q8_row_bytes + 544);
            DevBf pe(pe_ptr, Extents(64, tc), Strides{1, pe_stride_bf});
            qk_op.run(qp, pe, s_acc);
        }
        s_acc.store(s_sh.template slice<BK, H>(0, 0));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) {
            const uint h = sg_col * 4 + r;
            const float s = int(lane) < tc
                ? ((scores[hg][0][h][lane] + scores[hg][1][h][lane]) +
                   (scores[hg][2][h][lane] + scores[hg][3][h][lane])) * scale
                : -INFINITY;
            const float old_m = simd_broadcast(m_val, r);
            const float old_l = simd_broadcast(l_val, r);
            const float next_m = max(old_m, simd_max(s));
            const float alpha = (old_m == -INFINITY) ? 0.0f : fast::exp(old_m - next_m);
            const float p = (s == -INFINITY) ? 0.0f : fast::exp(s - next_m);
            const float next_l = fma(old_l, alpha, simd_sum(p));
            if (lane == r) {
                m_val = next_m;
                l_val = next_l;
                keep[hg][h] = alpha;
            }
            if (lane < BK) {
                prob_hi[hg][h][lane] = bfloat(p);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
            if (o0.is_valid_element(i)) {
                const float alpha = keep[hg][o0.get_multidimensional_index(i)[1]];
                o0[i] *= alpha;
                o1[i] *= alpha;
            }
        }
        auto p_hi = hi_sh.template slice<BK, H>(0, 0);
        pv_op.run(p_hi, k0, o0);
        pv_op.run(p_hi, k1, o1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane < 4) {
        const size_t p = partial + (sg_col * 4 + lane) * queries;
        part_m[p] = m_val;
        part_l[p] = l_val;
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        if (o0.is_valid_element(i)) {
            const auto idx = o0.get_multidimensional_index(i);
            const size_t dst = (partial + size_t(idx[1]) * queries) * D + col_base + idx[0];
            part_o[dst] = o0[i];
            part_o[dst + 64] = o1[i];
        }
    }
)metal";

inline mx::fast::CustomKernelFunction make_partial_kernel(bool q8, bool nax) {
    std::vector<std::string> inputs{"q_abs", "q_pe", "dims", "scale"};
    std::string source = q8 ? "    constexpr bool Q8 = true;\n" : "    constexpr bool Q8 = false;\n";
    source += nax ? nax_geometry : q8 ? shared_geometry : register_geometry;
    if (!nax) {
        source += partial_begin;
    }
    source += q8 ? "        const device uint8_t* kv;\n"
                 : "        const device bfloat16_t* kv;\n";

    // Select the bound page once per simdgroup before reading its block.
    source += "        switch (page) {\n";
    for (int p = 0; p < batch_pages; ++p) {
        const auto suffix = std::to_string(p);
        const auto kv = "kv" + suffix;
        inputs.push_back(kv);
        source += p == 0 ? "        default: " : "        case " + suffix + ": ";
        source += "kv = " + kv + "; break;\n";
    }
    source += "        }\n";
    if (nax) {
        source += q8 ? nax_q8_loop : nax_bf16_loop;
        return vf::metal_kernel(q8 ? "vf_bailing_mla_nax_q8" : "vf_bailing_mla_nax_bf16",
                               inputs, {"part_o", "part_m", "part_l"}, source, nax_header);
    }
    if (q8) {
        source += R"metal(
        auto read_c = [&](int row, int col) {
            // Match the pool's BF16 dequantization before FP32 attention.
            const device uint8_t* rp = kv + size_t(row) * 672;
            const char4 q = *reinterpret_cast<const device char4*>(rp + col);
            const float s = float(reinterpret_cast<const device bfloat16_t*>(rp + 512)[col / 32]);
            return vec<bfloat16_t, 4>(float4(q) * s);
        };
        auto read_pe4 = [&](int row, int col) {
            const device uint8_t* rp = kv + size_t(row) * 672;
            return *reinterpret_cast<const device vec<bfloat16_t, 4>*>(rp + 544 + col * 2);
        };
)metal";
    } else {
        source += R"metal(
        auto read_c = [&](int row, int col) {
            const auto packed = reinterpret_cast<const device vec<bfloat16_t, 4>*>(kv);
            return float4(packed[size_t(row) * 144 + col / 4]);
        };
        auto read_pe = [&](int row, int col) { return float(kv[size_t(row) * 576 + 512 + col]); };
)metal";
    }
    source += q8 ? shared_loop : register_loop;
    source += partial_end;
    return vf::metal_kernel(q8 ? "vf_bailing_mla_partial_q8" : "vf_bailing_mla_partial_bf16",
                           inputs, {"part_o", "part_m", "part_l"}, source);
}

inline constexpr auto reduce_stage1_source = R"metal(
    const size_t col = thread_index_in_threadgroup;
    const size_t q = threadgroup_position_in_grid.y;
    const size_t queries = dims[0];
    const int blocks = dims[1];
    float m = -INFINITY;
    int valid_count = 0;
    int only_b = 0;
    for (int b = 0; b < blocks; ++b) {
        const size_t p = size_t(b) * queries + q;
        if (part_l[p] != 0.0f) {
            m = max(m, part_m[p]);
            only_b = b;
            ++valid_count;
        }
    }

    const auto parts = reinterpret_cast<const device float4*>(part_o);
    float l = 0.0f;
    float4 accum = 0.0f;
    if (valid_count == 1) {
        const size_t p = size_t(only_b) * queries + q;
        m = part_m[p];
        l = part_l[p];
        accum = parts[p * 128 + col];
    } else {
        for (int b = 0; b < blocks; ++b) {
            const size_t p = size_t(b) * queries + q;
            if (part_l[p] == 0.0f) {
                continue;
            }
            const float w = fast::exp(part_m[p] - m);
            l = fma(w, part_l[p], l);
            accum = fma(w, parts[p * 128 + col], accum);
        }
    }
    if (col == 0) {
        out_m[q] = m;
        out_l[q] = l;
    }
    auto dest = reinterpret_cast<device float4*>(out_o);
    dest[q * 128 + col] = accum;
)metal";

inline constexpr auto reduce_source = R"metal(
    const size_t col = thread_index_in_threadgroup;
    const size_t q = threadgroup_position_in_grid.y;
    const size_t queries = dims[0];
    const int blocks = dims[1];
    float m = -INFINITY;
    int valid_count = 0;
    int only_b = 0;
    for (int b = 0; b < blocks; ++b) {
        const size_t p = size_t(b) * queries + q;
        if (part_l[p] != 0.0f) {
            m = max(m, part_m[p]);
            only_b = b;
            ++valid_count;
        }
    }

    const auto parts = reinterpret_cast<const device float4*>(part_o);
    float l = 0.0f;
    float4 accum = 0.0f;
    if (valid_count == 1) {
        const size_t p = size_t(only_b) * queries + q;
        l = part_l[p];
        accum = parts[p * 128 + col];
    } else {
        for (int b = 0; b < blocks; ++b) {
            const size_t p = size_t(b) * queries + q;
            if (part_l[p] == 0.0f) {
                continue;
            }
            const float w = fast::exp(part_m[p] - m);
            l = fma(w, part_l[p], l);
            accum = fma(w, parts[p * 128 + col], accum);
        }
    }
    auto dest = reinterpret_cast<device float4*>(out);
    dest[q * 128 + col] = accum / l;
)metal";

inline Array run(const Array& q_abs, const Array& q_pe, const PagedLatentKvPool& kv_pool,
                 int start_pos, float scale, bool nax) {
    const int page_rows = kv_pool.page_rows();
    const int length = kv_pool.length();
    if (!mla_decode_paged_supported(kv_pool.kv_lora_rank(), kv_pool.qk_rope_dim(), page_rows) ||
        q_abs.ndim() != 3 || q_pe.ndim() != 3 ||
        q_abs.dtype() != mx::float32 || q_pe.dtype() != mx::float32 ||
        q_abs.shape(0) <= 0 || q_abs.shape(0) != q_pe.shape(0) ||
        q_abs.shape(1) < 1 || q_abs.shape(1) > 8 || q_abs.shape(1) != q_pe.shape(1) ||
        q_abs.shape(2) != 512 || q_pe.shape(2) != 64 ||
        start_pos < 0 || start_pos > length - q_abs.shape(1)) {
        throw std::invalid_argument("invalid paged MLA decode input");
    }

    const int heads = q_abs.shape(0);
    const int queries = q_abs.shape(1);
    const int total = start_pos + queries;
    const int pages = (total - 1) / page_rows + 1;
    const bool q8 = kv_pool.mode() == LatentKvMode::q8_0;
    const bool use_nax = nax && (heads % 32 == 0);
    int block_rows = std::min(page_rows, 1024);
    while (page_rows % block_rows != 0) {
        --block_rows;
    }

    static const auto reduce = vf::metal_kernel(
        "vf_bailing_mla_reduce", {"part_o", "part_m", "part_l", "dims"}, {"out"}, reduce_source);
    static const auto reduce_stage1 = vf::metal_kernel(
        "vf_bailing_mla_reduce_stage1", {"part_o", "part_m", "part_l", "dims"},
        {"out_o", "out_m", "out_l"}, reduce_stage1_source);

    const auto& partial = [&]() -> const mx::fast::CustomKernelFunction& {
        if (use_nax) {
            static const auto nax_bf16 = make_partial_kernel(false, true);
            static const auto nax_q8 = make_partial_kernel(true, true);
            return q8 ? nax_q8 : nax_bf16;
        }
        static const auto scalar_bf16 = make_partial_kernel(false, false);
        static const auto shared_q8 = make_partial_kernel(true, false);
        return q8 ? shared_q8 : scalar_bf16;
    }();

    const Array qa = mx::contiguous(q_abs);
    const Array qp = mx::contiguous(q_pe);
    const Array softmax_scale(scale);
    const bool multi_batch = pages > batch_pages;
    std::vector<Array> all_o, all_m, all_l;

    for (int first = 0; first < pages;) {
        const int real_pages = std::min(batch_pages, pages - first);
        const int batch_start = first * page_rows;
        const int blocks = (std::min<int64_t>(total - batch_start, real_pages * int64_t(page_rows)) - 1) /
            block_rows + 1;
        const mx::Shape stats{blocks, heads, queries};
        std::vector<Array> inputs{
            qa, qp, Array({heads, queries, block_rows, page_rows, start_pos, total, batch_start}),
            softmax_scale};
        for (int p = 0; p < real_pages; ++p) {
            const int page = first + p;
            const int rows = kv_pool.page_valid_rows(page, total);
            if (q8) {
                inputs.push_back(kv_pool.read_page_q8_packed(page, rows));
            } else {
                inputs.push_back(kv_pool.read_page_packed_bf16(page, rows));
            }
        }
        for (int p = real_pages; p < batch_pages; ++p) {
            inputs.push_back(inputs[4]);
        }
        const auto grid = use_nax ? std::tuple{256 * blocks, (heads / 32) * queries, 1} :
            q8 ? std::tuple{256 * ((heads + 7) / 8) * queries, blocks, 1} :
            std::tuple{32 * queries, heads, blocks};
        const auto group = use_nax ? std::tuple{256, 1, 1} : q8 ? std::tuple{256, 1, 1} : std::tuple{32, 4, 1};
        auto parts = partial(inputs, {{blocks, heads, queries, 512}, stats, stats},
                             {mx::float32, mx::float32, mx::float32},
                             grid, group,
                             {}, std::nullopt, false, {});
        if (multi_batch) {
            auto batch_red = reduce_stage1(
                {parts[0], parts[1], parts[2], Array({heads * queries, blocks})},
                {{1, heads, queries, 512}, {1, heads, queries}, {1, heads, queries}},
                {mx::float32, mx::float32, mx::float32},
                {128, heads * queries, 1}, {128, 1, 1}, {}, std::nullopt, false, {});
            all_o.push_back(std::move(batch_red[0]));
            all_m.push_back(std::move(batch_red[1]));
            all_l.push_back(std::move(batch_red[2]));
        } else {
            all_o.push_back(std::move(parts[0]));
            all_m.push_back(std::move(parts[1]));
            all_l.push_back(std::move(parts[2]));
        }
        first += real_pages;
    }

    const auto join = [](const std::vector<Array>& parts) {
        return parts.size() == 1 ? parts.front() : mx::concatenate(parts, 0);
    };
    auto o = join(all_o);
    auto out = reduce({o, join(all_m), join(all_l), Array({heads * queries, o.shape(0)})},
                      {q_abs.shape()}, {mx::float32}, {128, heads * queries, 1},
                      {128, 1, 1}, {}, std::nullopt, false, {});
    return out[0];
}

inline constexpr auto batch_nax_geometry = R"metal(
    const int block = int(threadgroup_position_in_grid.x);
    const int head_base = int(threadgroup_position_in_grid.y) * 32;
    const int query = int(threadgroup_position_in_grid.z);
    const int heads = dims[0];
    const int queries = dims[1];
    const int block_rows = dims[2];
    const int page_rows = dims[3];
    const int batch_start = dims[4];
    const int start = dims[5 + query];
    const int total = dims[9 + query];
    const float scale = as_type<float>(dims[13]);
    const int local_start = block * block_rows;
    const int page = local_start / page_rows;
    const int row_start = local_start % page_rows;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint hg = sg >> 2;
    const uint sg_col = sg & 3u;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = thread_index_in_threadgroup;
    const int head = head_base + int(hg) * 16;
    const int col_base = int(sg_col) * 128;
    const int count = min(block_rows, min(total, start + 1) - batch_start - local_start);
    const size_t partial = (size_t(block) * heads + head) * queries + query;
)metal";

inline constexpr auto batch_shared_geometry = R"metal(
    constexpr int tile_rows = 8;
    const int head = int(threadgroup_position_in_grid.x) * 8 + int(simdgroup_index_in_threadgroup);
    const int block = int(threadgroup_position_in_grid.y);
    const int query = int(threadgroup_position_in_grid.z);
    const int tid = int(thread_index_in_threadgroup);
    threadgroup vec<bfloat16_t, 4> c_tile[tile_rows][128];
    threadgroup vec<bfloat16_t, 4> pe_tile[tile_rows][16];
)metal";

inline constexpr auto batch_register_geometry = R"metal(
    const int block = int(threadgroup_position_in_grid.x);
    const int head = int(thread_position_in_grid.y);
    const int query = int(threadgroup_position_in_grid.z);
)metal";

inline constexpr auto batch_partial_begin = R"metal(
    const int lane = int(thread_index_in_simdgroup);
    constexpr int lane_stride = Q8 ? 4 : 1;
    constexpr int vector_stride = Q8 ? 1 : 32;
    constexpr int rope_stride = Q8 ? 2 : 1;
    constexpr int rope_gap = Q8 ? 1 : 32;
    const int heads = dims[0];
    const int queries = dims[1];
    const int block_rows = dims[2];
    const int page_rows = dims[3];
    const int batch_start = dims[4];
    const int start = dims[5 + query];
    const int total = dims[9 + query];
    const float scale = as_type<float>(dims[13]);
    const int local_start = block * block_rows;
    const int page = local_start / page_rows;
    const int row_start = local_start % page_rows;
    const int count = min(block_rows, min(total, start + 1) - batch_start - local_start);
    const size_t partial = (size_t(block) * heads + head) * queries + query;
    float m = -INFINITY;
    float l = 0.0f;
    float4 accum[4] = {};

    if (count > 0) {
        const size_t q = size_t(min(head, heads - 1)) * queries + query;
        float4 qc[4];
        const auto qv = reinterpret_cast<const device packed_float4*>(q_abs) + q * 128 + lane * lane_stride;
        for (int j = 0; j < 4; ++j) {
            qc[j] = float4(qv[j * vector_stride]);
        }
        const float qp0 = q_pe[q * 64 + lane * rope_stride];
        const float qp1 = q_pe[q * 64 + lane * rope_stride + rope_gap];
)metal";

inline mx::fast::CustomKernelFunction make_batch_partial_kernel(bool q8, bool nax) {
    std::vector<std::string> inputs{"q_abs", "q_pe", "dims"};
    std::string source = q8 ? "    constexpr bool Q8 = true;\n" : "    constexpr bool Q8 = false;\n";
    source += nax ? batch_nax_geometry : q8 ? batch_shared_geometry : batch_register_geometry;
    if (!nax) {
        source += batch_partial_begin;
    }
    source += q8 ? "        const device uint8_t* kv;\n"
                 : "        const device bfloat16_t* kv;\n";

    source += "        const int kv_slot = query * " + std::to_string(multi_lane_pages_per_lane) + " + page;\n";
    source += "        switch (kv_slot) {\n";
    for (int l = 0; l < multi_lane_max_lanes; ++l) {
        for (int p = 0; p < multi_lane_pages_per_lane; ++p) {
            const int slot = l * multi_lane_pages_per_lane + p;
            const auto name = "kv_" + std::to_string(l) + "_" + std::to_string(p);
            inputs.push_back(name);
            source += slot == 0 ? "        default: " : "        case " + std::to_string(slot) + ": ";
            source += "kv = " + name + "; break;\n";
        }
    }
    source += "        }\n";
    if (nax) {
        source += q8 ? nax_q8_loop : nax_bf16_loop;
        return vf::metal_kernel(q8 ? "vf_bailing_mla_nax_q8_batch" : "vf_bailing_mla_nax_bf16_batch",
                               inputs, {"part_o", "part_m", "part_l"}, source, nax_header);
    }
    if (q8) {
        source += R"metal(
        auto read_c = [&](int row, int col) {
            const device uint8_t* rp = kv + size_t(row) * 672;
            const char4 q = *reinterpret_cast<const device char4*>(rp + col);
            const float s = float(reinterpret_cast<const device bfloat16_t*>(rp + 512)[col / 32]);
            return vec<bfloat16_t, 4>(float4(q) * s);
        };
        auto read_pe4 = [&](int row, int col) {
            const device uint8_t* rp = kv + size_t(row) * 672;
            return *reinterpret_cast<const device vec<bfloat16_t, 4>*>(rp + 544 + col * 2);
        };
)metal";
    } else {
        source += R"metal(
        auto read_c = [&](int row, int col) {
            const auto packed = reinterpret_cast<const device vec<bfloat16_t, 4>*>(kv);
            return float4(packed[size_t(row) * 144 + col / 4]);
        };
        auto read_pe = [&](int row, int col) { return float(kv[size_t(row) * 576 + 512 + col]); };
)metal";
    }
    source += q8 ? shared_loop : register_loop;
    source += partial_end;
    return vf::metal_kernel(q8 ? "vf_bailing_mla_partial_q8_batch" : "vf_bailing_mla_partial_bf16_batch",
                           inputs, {"part_o", "part_m", "part_l"}, source);
}

inline Array run_batch(const Array& q_abs, const Array& q_pe,
                       std::span<const PagedLatentKvPool* const> kv_pools,
                       std::span<const int> start_positions, float scale, bool nax) {
    const int width = static_cast<int>(kv_pools.size());
    if (width == 0) {
        const int heads = q_abs.ndim() == 3 ? q_abs.shape(0) : 0;
        return mx::zeros({heads, 0, 512}, mx::float32);
    }
    if (width < 2 || width > multi_lane_max_lanes ||
        static_cast<int>(start_positions.size()) != width ||
        q_abs.ndim() != 3 || q_pe.ndim() != 3 ||
        q_abs.dtype() != mx::float32 || q_pe.dtype() != mx::float32 ||
        q_abs.shape(0) <= 0 || q_abs.shape(0) != q_pe.shape(0) ||
        q_abs.shape(1) != width || q_pe.shape(1) != width ||
        q_abs.shape(2) != 512 || q_pe.shape(2) != 64) {
        throw std::invalid_argument("invalid batched paged MLA decode input");
    }

    const int page_rows = kv_pools[0]->page_rows();
    const LatentKvMode mode0 = kv_pools[0]->mode();
    if (!mla_decode_paged_supported(kv_pools[0]->kv_lora_rank(), kv_pools[0]->qk_rope_dim(), page_rows)) {
        throw std::invalid_argument("invalid batched paged MLA decode pool");
    }

    int max_total = 0;
    std::array<int, multi_lane_max_lanes> starts{0, 0, 0, 0};
    std::array<int, multi_lane_max_lanes> totals{0, 0, 0, 0};
    std::array<int, multi_lane_max_lanes> lane_pages{0, 0, 0, 0};
    for (int l = 0; l < width; ++l) {
        if (!kv_pools[l] || kv_pools[l]->mode() != mode0 || kv_pools[l]->page_rows() != page_rows ||
            kv_pools[l]->kv_lora_rank() != 512 || kv_pools[l]->qk_rope_dim() != 64 ||
            start_positions[l] < 0 || start_positions[l] > kv_pools[l]->length() - 1) {
            throw std::invalid_argument("invalid batched paged MLA decode lane");
        }
        starts[static_cast<size_t>(l)] = start_positions[l];
        totals[static_cast<size_t>(l)] = start_positions[l] + 1;
        lane_pages[static_cast<size_t>(l)] = (totals[static_cast<size_t>(l)] - 1) / page_rows + 1;
        max_total = std::max(max_total, totals[static_cast<size_t>(l)]);
    }

    const int heads = q_abs.shape(0);
    const int max_pages = (max_total - 1) / page_rows + 1;
    const bool q8 = mode0 == LatentKvMode::q8_0;
    const bool use_nax = nax && (heads % 32 == 0);
    int block_rows = std::min(page_rows, 1024);
    while (page_rows % block_rows != 0) {
        --block_rows;
    }

    static const auto reduce = vf::metal_kernel(
        "vf_bailing_mla_reduce", {"part_o", "part_m", "part_l", "dims"}, {"out"}, reduce_source);
    static const auto reduce_stage1 = vf::metal_kernel(
        "vf_bailing_mla_reduce_stage1", {"part_o", "part_m", "part_l", "dims"},
        {"out_o", "out_m", "out_l"}, reduce_stage1_source);

    const auto& partial = [&]() -> const mx::fast::CustomKernelFunction& {
        if (use_nax) {
            static const auto nax_bf16 = make_batch_partial_kernel(false, true);
            static const auto nax_q8 = make_batch_partial_kernel(true, true);
            return q8 ? nax_q8 : nax_bf16;
        }
        static const auto scalar_bf16 = make_batch_partial_kernel(false, false);
        static const auto shared_q8 = make_batch_partial_kernel(true, false);
        return q8 ? shared_q8 : scalar_bf16;
    }();

    if (!bailing_mla_decode_batch_dispatch_counter_paused()) {
        bailing_mla_decode_batch_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
    }

    const Array qa = mx::contiguous(q_abs);
    const Array qp = mx::contiguous(q_pe);
    const int32_t scale_bits = std::bit_cast<int32_t>(scale);
    const bool multi_super = max_pages > batch_pages;

    std::vector<Array> super_o, super_m, super_l;

    // Group rounds into 22-page super-batches matching single-lane reduce_stage1 boundaries
    // so every lane preserves 0-ULP parity across arbitrary heterogeneous lengths up to 1M.
    for (int super_first = 0; super_first < max_pages; super_first += batch_pages) {
        const int super_end = std::min(max_pages, super_first + batch_pages);
        std::vector<Array> round_o, round_m, round_l;

        for (int first = super_first; first < super_end;) {
            const int real_pages = std::min(multi_lane_pages_per_lane, super_end - first);
            const int batch_start = first * page_rows;
            const int blocks = (std::min<int64_t>(max_total - batch_start,
                                                  real_pages * int64_t(page_rows)) - 1) /
                block_rows + 1;
            const mx::Shape stats{blocks, heads, width};

            const std::array<int32_t, 14> dims_arr{
                heads, width, block_rows, page_rows, batch_start,
                starts[0], starts[1], starts[2], starts[3],
                totals[0], totals[1], totals[2], totals[3],
                scale_bits,
            };
            std::vector<Array> inputs;
            inputs.reserve(3 + multi_lane_max_lanes * multi_lane_pages_per_lane);
            inputs.push_back(qa);
            inputs.push_back(qp);
            inputs.push_back(Array(dims_arr.data(), {14}, mx::int32));

            // Lane 0 page 0 serves as a valid dummy binding for out-of-range lanes/pages.
            const auto read_page = [&](int lane_idx, int page_idx) -> Array {
                const int rows = kv_pools[lane_idx]->page_valid_rows(
                    static_cast<size_t>(page_idx), totals[static_cast<size_t>(lane_idx)]);
                return q8 ? kv_pools[lane_idx]->read_page_q8_packed(static_cast<size_t>(page_idx), rows)
                          : kv_pools[lane_idx]->read_page_packed_bf16(static_cast<size_t>(page_idx), rows);
            };
            const Array fallback_page = read_page(0, 0);

            for (int l = 0; l < multi_lane_max_lanes; ++l) {
                if (l >= width) {
                    for (int p = 0; p < multi_lane_pages_per_lane; ++p) {
                        inputs.push_back(fallback_page);
                    }
                    continue;
                }
                const int lp = lane_pages[static_cast<size_t>(l)];
                for (int p = 0; p < multi_lane_pages_per_lane; ++p) {
                    const int page = first + p;
                    if (p < real_pages && page < lp) {
                        inputs.push_back(read_page(l, page));
                    } else {
                        inputs.push_back(fallback_page);
                    }
                }
            }

            const auto grid = use_nax ? std::tuple{256 * blocks, heads / 32, width} :
                q8 ? std::tuple{256 * ((heads + 7) / 8), blocks, width} :
                std::tuple{32 * blocks, heads, width};
            const auto group = use_nax ? std::tuple{256, 1, 1} :
                q8 ? std::tuple{256, 1, 1} : std::tuple{32, 4, 1};
            auto parts = partial(inputs, {{blocks, heads, width, 512}, stats, stats},
                                 {mx::float32, mx::float32, mx::float32},
                                 grid, group,
                                 {}, std::nullopt, false, {});
            round_o.push_back(std::move(parts[0]));
            round_m.push_back(std::move(parts[1]));
            round_l.push_back(std::move(parts[2]));
            first += real_pages;
        }

        const auto join = [](const std::vector<Array>& parts) {
            return parts.size() == 1 ? parts.front() : mx::concatenate(parts, 0);
        };
        Array ro = join(round_o);
        Array rm = join(round_m);
        Array rl = join(round_l);
        if (multi_super) {
            auto batch_red = reduce_stage1(
                {ro, rm, rl, Array({heads * width, ro.shape(0)})},
                {{1, heads, width, 512}, {1, heads, width}, {1, heads, width}},
                {mx::float32, mx::float32, mx::float32},
                {128, heads * width, 1}, {128, 1, 1}, {}, std::nullopt, false, {});
            super_o.push_back(std::move(batch_red[0]));
            super_m.push_back(std::move(batch_red[1]));
            super_l.push_back(std::move(batch_red[2]));
        } else {
            super_o.push_back(std::move(ro));
            super_m.push_back(std::move(rm));
            super_l.push_back(std::move(rl));
        }
    }

    const auto join = [](const std::vector<Array>& parts) {
        return parts.size() == 1 ? parts.front() : mx::concatenate(parts, 0);
    };
    auto o = join(super_o);
    auto out = reduce({o, join(super_m), join(super_l), Array({heads * width, o.shape(0)})},
                      {q_abs.shape()}, {mx::float32}, {128, heads * width, 1},
                      {128, 1, 1}, {}, std::nullopt, false, {});
    return out[0];
}

}  // namespace mla_decode_detail

// Queries and output are head-major FP32. Each query attends through its own
// absolute position inclusive, even when the pool holds a longer prefix.
inline Array mla_decode_paged_2pass(const Array& q_abs, const Array& q_pe,
                                   const PagedLatentKvPool& kv_pool, int start_pos, float scale) {
    const bool nax = q_abs.ndim() == 3 && q_abs.shape(0) % 32 == 0 && mx::metal::is_nax_available();
    return mla_decode_detail::run(q_abs, q_pe, kv_pool, start_pos, scale, nax);
}

// Multi-lane (W = 2..4) z-grid paged MLA decode over homogeneous KV pools.
inline Array mla_decode_paged_2pass_batch(const Array& q_abs, const Array& q_pe,
                                          std::span<const PagedLatentKvPool* const> kv_pools,
                                          std::span<const int> start_positions, float scale) {
    const bool nax = q_abs.ndim() == 3 && q_abs.shape(0) % 32 == 0 && mx::metal::is_nax_available();
    return mla_decode_detail::run_batch(q_abs, q_pe, kv_pools, start_positions, scale, nax);
}

namespace mla_absorb_detail {

inline Array launch_uk(const Array& x, const Array& w) {
    static const auto kernel = vf::metal_kernel(
        "vf_bailing_mla_absorb_uk_rows", {"x", "w"}, {"out"}, R"metal(
        const uint h = threadgroup_position_in_grid.y;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint n_lane = lane & 3u;
        const uint k_lane = lane >> 2u;
        const uint n4 = threadgroup_position_in_grid.x * 16u + sg * 4u + n_lane;
        const device packed_float4* wp =
            (const device packed_float4*)(w + size_t(h) * 65536ul);
        float4 acc[R];
        for (uint r = 0; r < R; ++r) {
            acc[r] = float4(0.0f);
        }
        for (uint step = 0; step < 4u; ++step) {
            const uint kb = step * 32u + k_lane * 4u;
            for (uint dk = 0; dk < 4u; ++dk) {
                const uint k = kb + dk;
                const float4 wv = float4(wp[size_t(k) * 128ul + size_t(n4)]);
                for (uint r = 0; r < R; ++r) {
                    const float xv = x[(size_t(h) * size_t(R) + size_t(r)) * 128ul + size_t(k)];
                    acc[r] = metal::fma(wv, float4(xv), acc[r]);
                }
            }
        }
        for (uint r = 0; r < R; ++r) {
            float4 v = acc[r];
            v += simd_shuffle_down(v, 16);
            v += simd_shuffle_down(v, 8);
            v += simd_shuffle_down(v, 4);
            if (k_lane == 0u) {
                device packed_float4* op =
                    (device packed_float4*)(out + (size_t(h) * size_t(R) + size_t(r)) * 512ul);
                op[n4] = packed_float4(v[0], v[1], v[2], v[3]);
            }
        }
        )metal",
        "", /*ensure_row_contiguous=*/false);
    const int heads = x.shape(0);
    const int rows = x.shape(1);
    const Array xc = vf::is_known_row_contiguous(x) ? x : mx::contiguous(x);
    const Array wc = vf::is_known_row_contiguous(w) ? w : mx::contiguous(w);
    return kernel({xc, wc}, {{heads, rows, 512}}, {mx::float32},
                  {1024, heads, 1}, {128, 1, 1}, {{"R", rows}},
                  std::nullopt, false, {})[0];
}

inline Array launch_uv(const Array& x, const Array& w) {
    static const auto kernel = vf::metal_kernel(
        "vf_bailing_mla_absorb_uv_rows", {"x", "w"}, {"out"}, R"metal(
        const uint h = threadgroup_position_in_grid.y;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint n_lane = lane & 3u;
        const uint k_lane = lane >> 2u;
        const uint n4 = threadgroup_position_in_grid.x * 16u + sg * 4u + n_lane;
        const device packed_float4* wp =
            (const device packed_float4*)(w + size_t(h) * 65536ul);
        float4 acc[R];
        for (uint r = 0; r < R; ++r) {
            acc[r] = float4(0.0f);
        }
        for (uint step = 0; step < 16u; ++step) {
            const uint kb = step * 32u + k_lane * 4u;
            for (uint dk = 0; dk < 4u; ++dk) {
                const uint k = kb + dk;
                const float4 wv = float4(wp[size_t(k) * 32ul + size_t(n4)]);
                for (uint r = 0; r < R; ++r) {
                    const float xv = x[(size_t(h) * size_t(R) + size_t(r)) * 512ul + size_t(k)];
                    acc[r] = metal::fma(wv, float4(xv), acc[r]);
                }
            }
        }
        for (uint r = 0; r < R; ++r) {
            float4 v = acc[r];
            v += simd_shuffle_down(v, 16);
            v += simd_shuffle_down(v, 8);
            v += simd_shuffle_down(v, 4);
            if (k_lane == 0u) {
                device packed_float4* op =
                    (device packed_float4*)(out + (size_t(h) * size_t(R) + size_t(r)) * 128ul);
                op[n4] = packed_float4(v[0], v[1], v[2], v[3]);
            }
        }
        )metal",
        "", /*ensure_row_contiguous=*/false);
    const int heads = x.shape(0);
    const int rows = x.shape(1);
    const Array xc = vf::is_known_row_contiguous(x) ? x : mx::contiguous(x);
    const Array wc = vf::is_known_row_contiguous(w) ? w : mx::contiguous(w);
    return kernel({xc, wc}, {{heads, rows, 128}}, {mx::float32},
                  {256, heads, 1}, {128, 1, 1}, {{"R", rows}},
                  std::nullopt, false, {})[0];
}

inline bool qualified(bool is_uv, int rows) {
    if (rows < 2 || rows > 8) {
        return false;
    }
    static thread_local std::array<std::array<std::optional<bool>, 7>, 2> cache{};
    auto& slot = cache[is_uv ? 1 : 0][static_cast<size_t>(rows - 2)];
    if (slot.has_value()) {
        return *slot;
    }
    struct StreamDrainGuard {
        mx::Stream s;
        ~StreamDrainGuard() noexcept {
            try {
                mx::synchronize(s);
            } catch (...) {
            }
        }
    };
    bool ok = false;
    try {
        static thread_local const auto stream = vf::new_stream(mx::Device::gpu);
        const StreamDrainGuard drain{stream};
        const mx::StreamContext scope(stream);
        const PauseMlaAbsorbRowsDispatchCounter pause_probe;
        constexpr int probe_heads = 16;
        const int k = is_uv ? 512 : 128;
        const int n = is_uv ? 128 : 512;
        const uint32_t seed = 0x62613634u + static_cast<uint32_t>(is_uv ? 32 : 0) +
            static_cast<uint32_t>(rows);
        Array x = mx::random::normal({probe_heads, rows, k}, mx::float32, 0.0f, 0.5f,
                                     mx::random::key(seed));
        Array w = mx::random::normal({probe_heads, k, n}, mx::float32, 0.0f, 0.125f,
                                     mx::random::key(seed + 100u));
        Array ref = mx::squeeze(mx::matmul(mx::expand_dims(x, -2), mx::expand_dims(w, -3)), -2);
        Array got = is_uv ? launch_uv(x, w) : launch_uk(x, w);
        Array ref_c = mx::contiguous(ref);
        Array got_c = mx::contiguous(got);
        mx::eval(ref_c, got_c);
        mx::synchronize(stream);
        ok = ref_c.shape() == got_c.shape() && ref_c.nbytes() == got_c.nbytes() &&
            std::memcmp(ref_c.data<uint8_t>(), got_c.data<uint8_t>(), ref_c.nbytes()) == 0;
    } catch (...) {
        ok = false;
    }
    slot = ok;
    return ok;
}

}  // namespace mla_absorb_detail

// Multi-row (R in 2..8) single-read FP32 MLA key absorption:
// x [H, R, 128] @ w_uk [H, 128, 512] -> [H, R, 512] at exact 0-ULP parity with M=1 GEMV.
inline std::optional<Array> mla_absorb_uk_rows(const Array& x, const Array& w) {
    if (!bailing_mla_absorb_rows_enabled() ||
        mx::default_device() != mx::Device::gpu ||
        x.dtype() != mx::float32 || w.dtype() != mx::float32 ||
        x.ndim() != 3 || w.ndim() != 3 ||
        x.shape(0) < 16 || x.shape(0) != w.shape(0) ||
        x.shape(1) < 2 || x.shape(1) > 8 ||
        x.shape(2) != 128 || w.shape(1) != 128 || w.shape(2) != 512) {
        return std::nullopt;
    }
    if (!mla_absorb_detail::qualified(false, x.shape(1))) {
        return std::nullopt;
    }
    Array out = mla_absorb_detail::launch_uk(x, w);
    if (!bailing_mla_absorb_rows_dispatch_counter_paused()) {
        bailing_mla_absorb_rows_uk_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
    }
    return out;
}

// Multi-row (R in 2..8) single-read FP32 MLA value unembedding:
// x [H, R, 512] @ w_uv_t [H, 512, 128] -> [H, R, 128] at exact 0-ULP parity with M=1 GEMV.
inline std::optional<Array> mla_absorb_uv_rows(const Array& x, const Array& w) {
    if (!bailing_mla_absorb_rows_enabled() ||
        mx::default_device() != mx::Device::gpu ||
        x.dtype() != mx::float32 || w.dtype() != mx::float32 ||
        x.ndim() != 3 || w.ndim() != 3 ||
        x.shape(0) < 16 || x.shape(0) != w.shape(0) ||
        x.shape(1) < 2 || x.shape(1) > 8 ||
        x.shape(2) != 512 || w.shape(1) != 512 || w.shape(2) != 128) {
        return std::nullopt;
    }
    if (!mla_absorb_detail::qualified(true, x.shape(1))) {
        return std::nullopt;
    }
    Array out = mla_absorb_detail::launch_uv(x, w);
    if (!bailing_mla_absorb_rows_dispatch_counter_paused()) {
        bailing_mla_absorb_rows_uv_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
    }
    return out;
}

}  // namespace vf::bailing
