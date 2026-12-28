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
#include <variant>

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

// Set VESPERFORGE_BAILING_MLA_ABSORB_LANES=0 to join cohort lanes before w_uk/w_uv_t absorption.
inline bool bailing_mla_absorb_lanes_enabled() {
    const char* env = std::getenv("VESPERFORGE_BAILING_MLA_ABSORB_LANES");
    return !(env && std::string_view(env) == "0");
}

inline std::atomic<uint64_t>& bailing_mla_absorb_lanes_dispatch_counter() {
    static std::atomic<uint64_t> count{0};
    return count;
}

inline uint64_t bailing_mla_absorb_lanes_dispatch_count() {
    return bailing_mla_absorb_lanes_dispatch_counter().load(std::memory_order_relaxed);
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

// Bind each round directly. Visit blocks in the same order as a concatenate
// followed by the original reducer. The outer reduction needs the global max
// before its first FMA, so a super-batch stores its numerator and two stats.
inline auto make_bound_reduce(int slots, bool packed, bool normalize) {
    std::vector<std::string> inputs{"dims"};
    std::string source = R"metal(
    const size_t col = thread_index_in_threadgroup;
    const size_t q = threadgroup_position_in_grid.y;
    const size_t queries = dims[0];
    const int count = dims[1];
    auto read = [&](int slot, int b, bool payload, float& m, float& l, float4& o) {
        const size_t p = size_t(b) * queries + q;
        switch (slot) {
)metal";
    for (int slot = 0; slot < slots; ++slot) {
        const auto i = std::to_string(slot);
        source += "case " + i + ": ";
        if (packed) {
            inputs.push_back("state" + i);
            source += "m = state" + i + "[p * 516 + 512]; l = state" + i +
                "[p * 516 + 513]; if (payload) o = float4(reinterpret_cast<const device packed_float4*>(state" +
                i + ")[p * 129 + col]); break;\n";
        } else {
            inputs.push_back("o" + i);
            inputs.push_back("m" + i);
            inputs.push_back("l" + i);
            source += "m = m" + i + "[p]; l = l" + i +
                "[p]; if (payload) o = float4(reinterpret_cast<const device packed_float4*>(o" +
                i + ")[p * 128 + col]); break;\n";
        }
    }

    source += R"metal(
        }
    };
    float m = -INFINITY;
    int only_slot = 0, only_block = 0;
    int valid_count = 0;
    for (int slot = 0; slot < count; ++slot) {
        for (int b = 0; b < dims[slot + 2]; ++b) {
            float pm = 0.0f, pl = 0.0f;
            float4 po = 0.0f;
            read(slot, b, false, pm, pl, po);
            if (pl != 0.0f) {
                m = max(m, pm);
                only_slot = slot;
                only_block = b;
                ++valid_count;
            }
        }
    }

    float l = 0.0f;
    float4 accum = 0.0f;
    if (valid_count == 1) {
        read(only_slot, only_block, true, m, l, accum);
    } else {
        for (int slot = 0; slot < count; ++slot) {
            for (int b = 0; b < dims[slot + 2]; ++b) {
                float pm = 0.0f, pl = 0.0f;
                float4 po = 0.0f;
                read(slot, b, true, pm, pl, po);
                if (pl == 0.0f) continue;
                const float w = fast::exp(pm - m);
                l = fma(w, pl, l);
                accum = fma(w, po, accum);
            }
        }
    }
    auto dest = reinterpret_cast<device packed_float4*>(out);
)metal";

    if (normalize) {
        source += "dest[q * 128 + col] = packed_float4(accum / l);\n";
    } else {
        source += R"metal(
    dest[q * 129 + col] = packed_float4(accum);
    if (col == 0) {
        out[q * 516 + 512] = m;
        out[q * 516 + 513] = l;
    }
)metal";
    }
    return vf::metal_kernel(
        "vf_bailing_mla_bound_reduce_" + std::to_string(slots) +
            (packed ? "_packed" : normalize ? "_final" : "_stage1"),
        inputs, {"out"}, source);
}

inline constexpr int bound_rounds = 4;
inline constexpr int bound_supers = 24;

inline Array bound_reduce(const std::vector<std::vector<Array>>& rounds, const mx::Shape& shape,
                          bool normalize) {
    static const auto stage1 = make_bound_reduce(bound_rounds, false, false);
    static const auto final = make_bound_reduce(bound_rounds, false, true);
    const int rows = shape[0] * shape[1];
    std::vector<int> dims{rows, static_cast<int>(rounds.size())};
    for (const auto& round : rounds) dims.push_back(round[0].shape(0));
    std::vector<Array> in{Array(dims.data(), {static_cast<int>(dims.size())}, mx::int32)};
    for (int i = 0; i < bound_rounds; ++i) {
        const auto& round = i < static_cast<int>(rounds.size()) ? rounds[i] : rounds[0];
        in.insert(in.end(), round.begin(), round.end());
    }
    return (normalize ? final : stage1)(
        in, {normalize ? shape : mx::Shape{rows, 516}}, {mx::float32},
        {128, rows, 1}, {128, 1, 1}, {}, std::nullopt, false, {})[0];
}

inline thread_local uint64_t bailing_mla_decode_pipe_fences = 0;

// Set VESPERFORGE_BAILING_MLA_DECODE_PIPE=0 to disable decode pipe chaining
// or =1 to force the 48 MiB threshold for A/B runs. Unset or "auto" uses the
// working-set default.
inline int bailing_mla_decode_pipe_mode() {
    const char* setting = std::getenv("VESPERFORGE_BAILING_MLA_DECODE_PIPE");
    if (!setting || setting[0] == '\0') return -1;
    const std::string_view view(setting);
    if (view == "0") return 0;
    if (view == "1") return 1;
    return -1;
}

inline size_t bailing_mla_decode_working_set_bytes() {
    static const size_t cached = []() -> size_t {
        try {
            if (!mx::metal::is_available()) return 0;
            const auto& info = mx::device_info(mx::Device::gpu);
            const auto it = info.find("max_recommended_working_set_size");
            if (it == info.end() || !std::holds_alternative<size_t>(it->second)) return 0;
            return std::get<size_t>(it->second);
        } catch (...) {
            return 0;
        }
    }();
    return cached;
}

inline constexpr size_t bailing_mla_decode_pipe_min_bytes(int mode, size_t working_set_bytes) {
    constexpr size_t kLowBytes = 48ull * 1024 * 1024;
    constexpr size_t kHighBytes = 384ull * 1024 * 1024;
    constexpr size_t kTightWorkingSetBytes = 36ull * 1024 * 1024 * 1024;
    if (mode == 1) return kLowBytes;
    if (mode < 0 && working_set_bytes > 0 && working_set_bytes < kTightWorkingSetBytes) {
        return kLowBytes;
    }
    return kHighBytes;
}

inline size_t pipe_group_size(
    const Array& query, int pages, int total, int block_rows, int lanes,
    size_t working_set_bytes = bailing_mla_decode_working_set_bytes(),
    bool fence_free_single_group = false) {
    const int mode = bailing_mla_decode_pipe_mode();
    if (mode == 0 || pages <= batch_pages) return 0;
    const size_t group = lanes > 1 ? 2 : 3;
    // Apply the threshold per lane so short multi-lane decodes stay lazy.
    const auto blocks = (total - 1) / block_rows + 1;
    const auto bytes = size_t(blocks) * query.size() / lanes * sizeof(float);
    const size_t supers = static_cast<size_t>((pages - 1) / batch_pages + 1);
    if (fence_free_single_group && supers <= group && bytes >= (48ull * 1024 * 1024)) {
        return group;
    }
    const size_t min_bytes = bailing_mla_decode_pipe_min_bytes(mode, working_set_bytes);
    const bool wide_multi_lane = lanes > 1 && min_bytes > (48ull * 1024 * 1024);
    const size_t effective_bytes = wide_multi_lane
        ? size_t(blocks) * query.size() * sizeof(float)
        : bytes;
    const size_t effective_min = wide_multi_lane ? (256ull * 1024 * 1024) : min_bytes;
    if (effective_bytes < effective_min) return 0;
    return group;
}

// Keep two groups in flight. Leave the final group lazy unless the next lane
// can consume its in-flight tail.
class BoundDecode {
public:
    BoundDecode(const Array& query, int pages, int total, int block_rows, int lanes,
                std::vector<Array>* lane_tail = nullptr, bool defer_tail = false)
        : query_(query), lane_tail_(lane_tail), defer_tail_(defer_tail),
          group_size_(pipe_group_size(
              query, pages, total, block_rows, lanes,
              bailing_mla_decode_working_set_bytes(),
              !defer_tail && (!lane_tail || lane_tail->empty()))) {}

    const Array& query() {
        if (group_size_ && states_.size() - submitted_ == group_size_) {
            submit();
        }
        return query_;
    }

    void push(Array state) { states_.push_back(std::move(state)); }

    Array finish(const mx::Shape& shape) {
        if (group_size_) {
            submit();
            if (defer_tail_ && lane_tail_) *lane_tail_ = std::move(in_flight_);
        }
        static const auto reduce = make_bound_reduce(bound_supers, true, true);
        const int rows = shape[0] * shape[1];
        std::vector<int> dims{rows, static_cast<int>(states_.size())};
        dims.resize(dims.size() + states_.size(), 1);
        std::vector<Array> in{Array(dims.data(), {static_cast<int>(dims.size())}, mx::int32)};
        in.insert(in.end(), states_.begin(), states_.end());
        in.resize(1 + bound_supers, states_.front());
        return reduce(in, {shape}, {mx::float32}, {128, rows, 1}, {128, 1, 1},
                      {}, std::nullopt, false, {})[0];
    }

private:
    void submit() {
        std::vector<Array> group(states_.begin() + submitted_, states_.end());
        vf::async_eval(group);
        if (!in_flight_.empty()) {
            mx::eval(in_flight_);
            ++bailing_mla_decode_pipe_fences;
        }
        if (lane_tail_ && !lane_tail_->empty()) {
            mx::eval(*lane_tail_);
            lane_tail_->clear();
            ++bailing_mla_decode_pipe_fences;
        }
        query_ = mx::depends({query_}, group)[0];
        submitted_ = states_.size();
        in_flight_ = std::move(group);
    }

    Array query_;
    std::vector<Array>* lane_tail_;
    bool defer_tail_;
    size_t group_size_;
    size_t submitted_ = 0;
    std::vector<Array> states_;
    std::vector<Array> in_flight_;
};

inline Array run(const Array& q_abs, const Array& q_pe, const PagedLatentKvPool& kv_pool,
                 int start_pos, float scale, bool nax,
                 std::vector<Array>* lane_tail = nullptr, bool defer_tail = false) {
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

    // A packed slice of a larger buffer binds directly. mx::contiguous would copy it.
    const Array qa = vf::is_known_row_contiguous(q_abs) ? q_abs : mx::contiguous(q_abs);
    const Array qp = vf::is_known_row_contiguous(q_pe) ? q_pe : mx::contiguous(q_pe);
    const Array softmax_scale(scale);
    const bool multi_batch = pages > batch_pages;
    const bool direct = multi_batch && heads * queries >= 8 && pages <= bound_supers * batch_pages &&
        (queries > 1 || lane_tail != nullptr);
    BoundDecode bound(qa, pages, total, block_rows, 1, lane_tail, defer_tail);
    std::vector<Array> all_o, all_m, all_l;

    for (int first = 0; first < pages;) {
        const int real_pages = std::min(batch_pages, pages - first);
        const int batch_start = first * page_rows;
        const int blocks = (std::min<int64_t>(total - batch_start, real_pages * int64_t(page_rows)) - 1) /
            block_rows + 1;
        const mx::Shape stats{blocks, heads, queries};
        std::vector<Array> inputs{
            direct ? bound.query() : qa, qp,
            Array({heads, queries, block_rows, page_rows, start_pos, total, batch_start}),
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
        if (direct) {
            bound.push(bound_reduce({std::move(parts)}, q_abs.shape(), false));
        } else if (multi_batch) {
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

    if (direct) return bound.finish(q_abs.shape());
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

    const bool direct = heads * width >= 8 && max_pages <= bound_supers * batch_pages;
    BoundDecode bound(qa, max_pages, max_total, block_rows, width);
    std::vector<Array> super_o, super_m, super_l;

    // Group rounds into 22-page super-batches matching single-lane reduce_stage1 boundaries
    // so every lane preserves 0-ULP parity across arbitrary heterogeneous lengths up to 1M.
    for (int super_first = 0; super_first < max_pages; super_first += batch_pages) {
        const int super_end = std::min(max_pages, super_first + batch_pages);
        std::vector<Array> round_o, round_m, round_l;
        std::vector<std::vector<Array>> rounds;
        const Array& batch_query = direct ? bound.query() : qa;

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
            inputs.push_back(batch_query);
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
            if (direct) {
                rounds.push_back(std::move(parts));
            } else {
                round_o.push_back(std::move(parts[0]));
                round_m.push_back(std::move(parts[1]));
                round_l.push_back(std::move(parts[2]));
            }
            first += real_pages;
        }
        if (direct) {
            auto state = bound_reduce(rounds, q_abs.shape(), !multi_super);
            if (!multi_super) return state;
            bound.push(std::move(state));
            continue;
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

    if (direct) return bound.finish(q_abs.shape());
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
                                   const PagedLatentKvPool& kv_pool, int start_pos, float scale,
                                   std::vector<Array>* lane_tail = nullptr, bool defer_tail = false) {
    const bool nax = q_abs.ndim() == 3 && q_abs.shape(0) % 32 == 0 && mx::metal::is_nax_available();
    return mla_decode_detail::run(q_abs, q_pe, kv_pool, start_pos, scale, nax, lane_tail, defer_tail);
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

// Maps the rows of a kernel tile to cohort lanes. `lane_meta` holds the four lane ends, then
// the row count and the head count. Unused lanes repeat the last end. The last tile repeats
// the final row to fill itself, which keeps every row loop unrolled.
inline constexpr auto lane_rows = R"metal(
        const uint h = threadgroup_position_in_grid.y;
        const uint r_base = threadgroup_position_in_grid.z * uint(RT);
        const uint R = uint(lane_meta[4]);
        const uint H = uint(lane_meta[5]);
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint n_lane = lane & 3u;
        const uint k_lane = lane >> 2u;
        const uint n4 = threadgroup_position_in_grid.x * 16u + sg * 4u + n_lane;
        const device packed_float4* wp =
            (const device packed_float4*)(w + size_t(h) * 65536ul);
        size_t row_of[RT];
        uint owner[RT];
        size_t lane_row[RT];
        size_t lane_start[RT];
        for (uint r = 0; r < uint(RT); ++r) {
            const uint row = min(r_base + r, R - 1u);
            uint i = 0u;
            uint start = 0u;
            while (i < 3u && row >= uint(lane_meta[i])) {
                start = uint(lane_meta[i]);
                ++i;
            }
            row_of[r] = size_t(row);
            owner[r] = i;
            lane_start[r] = start;
            lane_row[r] = size_t(h) * size_t(uint(lane_meta[i]) - start) + size_t(row - start);
        }
        float4 acc[RT];
        for (uint r = 0; r < uint(RT); ++r) {
            acc[r] = float4(0.0f);
        }
)metal";

inline Array lane_meta(std::span<const int> ends, int heads) {
    std::array<int32_t, 16> meta{};
    const int width = static_cast<int>(ends.size()) - 1;
    for (int i = 0; i < 4; ++i) {
        meta[static_cast<size_t>(i)] = ends[static_cast<size_t>(std::min(i + 1, width))];
    }
    meta[4] = ends.back();
    meta[5] = heads;
    return Array(meta.data(), {16}, mx::int32);
}

// Splits the rows into the fewest even tiles of up to 8 rows. Each tile reads the weight once.
struct LaneTiles {
    int blocks;
    int tile_rows;
    explicit LaneTiles(int rows) : blocks((rows + 7) / 8), tile_rows((rows + blocks - 1) / blocks) {}
};

// Absorbs w_uk and widens the rotated keys in one pass. Both outputs are FP32 and stack the
// lanes along the first axis, so lane rows [H * start, H * end) are a packed [H, rows, dim].
inline std::pair<Array, Array> launch_uk_lanes(const Array& q, const Array& q_pe, const Array& w,
                                               std::span<const int> ends) {
    static const auto kernel = vf::metal_kernel(
        "vf_bailing_mla_absorb_uk_rows_lanes", {"q", "q_pe", "w", "lane_meta"},
        {"q_abs", "q_rope"}, std::string(lane_rows) + R"metal(
        const size_t q_dim = size_t(q_shape[2]);
        for (uint step = 0; step < 4u; ++step) {
            const uint kb = step * 32u + k_lane * 4u;
            for (uint dk = 0; dk < 4u; ++dk) {
                const uint k = kb + dk;
                const float4 wv = float4(wp[size_t(k) * 128ul + size_t(n4)]);
                for (uint r = 0; r < uint(RT); ++r) {
                    const float xv = float(q[(row_of[r] * H + h) * q_dim + size_t(k)]);
                    acc[r] = metal::fma(wv, float4(xv), acc[r]);
                }
            }
        }
        const uint tid = thread_index_in_threadgroup;
        const bool copies_rope = threadgroup_position_in_grid.x == 0u && tid < 64u;
        for (uint r = 0; r < uint(RT); ++r) {
            float4 v = acc[r];
            v += simd_shuffle_down(v, 16);
            v += simd_shuffle_down(v, 8);
            v += simd_shuffle_down(v, 4);
            const size_t dst = lane_start[r] * H + lane_row[r];
            if (k_lane == 0u) {
                ((device packed_float4*)(q_abs + dst * 512ul))[n4] = packed_float4(v);
            }
            if (copies_rope) {
                q_rope[dst * 64ul + tid] = float(q_pe[(row_of[r] * H + h) * 64ul + tid]);
            }
        }
        )metal",
        "", /*ensure_row_contiguous=*/false);
    const int rows = q.shape(0);
    const int heads = q.shape(1);
    const LaneTiles tiles(rows);
    const Array qc = vf::is_known_row_contiguous(q) ? q : mx::contiguous(q);
    const Array pc = vf::is_known_row_contiguous(q_pe) ? q_pe : mx::contiguous(q_pe);
    const Array wc = vf::is_known_row_contiguous(w) ? w : mx::contiguous(w);
    auto out = kernel({qc, pc, wc, lane_meta(ends, heads)},
                      {{rows * heads, 512}, {rows * heads, 64}}, {mx::float32, mx::float32},
                      {1024, heads, tiles.blocks}, {128, 1, 1},
                      {{"RT", tiles.tile_rows}},
                      std::nullopt, false, {});
    return {std::move(out[0]), std::move(out[1])};
}

// Gates and unembeds the [H, rows, 512] FP32 latents of up to four lanes into
// [total rows, H * 128] BF16.
inline Array launch_uv_lanes(std::span<const Array> latents, const Array& gate, const Array& w,
                             std::span<const int> ends) {
    static const auto kernel = vf::metal_kernel(
        "vf_bailing_mla_absorb_uv_rows_lanes",
        {"x0", "x1", "x2", "x3", "gate", "w", "lane_meta"}, {"out"},
        std::string("        #pragma clang fp reassociate(off)\n"
                    "        #pragma clang fp contract(off)\n") + lane_rows + R"metal(
        const device float* xr[RT];
        float gr[RT];
        for (uint r = 0; r < uint(RT); ++r) {
            const device float* base = owner[r] == 0u ? x0 : owner[r] == 1u ? x1
                                     : owner[r] == 2u ? x2 : x3;
            xr[r] = base + lane_row[r] * 512ul;
            gr[r] = gate[row_of[r] * H + h];
        }
        for (uint step = 0; step < 16u; ++step) {
            const uint kb = step * 32u + k_lane * 4u;
            for (uint dk = 0; dk < 4u; ++dk) {
                const uint k = kb + dk;
                const float4 wv = float4(wp[size_t(k) * 32ul + size_t(n4)]);
                for (uint r = 0; r < uint(RT); ++r) {
                    const float xv = xr[r][k] * gr[r];
                    acc[r] = metal::fma(wv, float4(xv), acc[r]);
                }
            }
        }
        for (uint r = 0; r < uint(RT); ++r) {
            float4 v = acc[r];
            v += simd_shuffle_down(v, 16);
            v += simd_shuffle_down(v, 8);
            v += simd_shuffle_down(v, 4);
            if (k_lane == 0u) {
                ((device packed_bfloat4*)(out + (row_of[r] * H + h) * 128ul))[n4] =
                    packed_bfloat4(bfloat4(v));
            }
        }
        )metal",
        "", /*ensure_row_contiguous=*/false);
    const int rows = ends.back();
    const int heads = w.shape(0);
    const LaneTiles tiles(rows);
    std::vector<Array> inputs;
    inputs.reserve(7);
    for (size_t i = 0; i < 4; ++i) {
        const Array& x = latents[std::min(i, latents.size() - 1)];
        inputs.push_back(vf::is_known_row_contiguous(x) ? x : mx::contiguous(x));
    }
    inputs.push_back(vf::is_known_row_contiguous(gate) ? gate : mx::contiguous(gate));
    inputs.push_back(vf::is_known_row_contiguous(w) ? w : mx::contiguous(w));
    inputs.push_back(lane_meta(ends, heads));
    return kernel(inputs, {{rows, heads * 128}}, {mx::bfloat16},
                  {256, heads, tiles.blocks}, {128, 1, 1},
                  {{"RT", tiles.tile_rows}},
                  std::nullopt, false, {})[0];
}

// Compares both lane kernels with the stock single-row products once per thread and pipeline.
inline bool qualified_lanes(int rows) {
    static thread_local std::array<std::optional<bool>, 7> cache{};
    const int probe_rows = LaneTiles(rows).tile_rows;
    auto& slot = cache[static_cast<size_t>(probe_rows - 2)];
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
        constexpr int heads = 16;
        const std::array<int, 3> ends{0, 1, probe_rows};
        const auto normal = [&](mx::Shape shape, float scale, uint32_t key) {
            return mx::random::normal(std::move(shape), mx::float32, 0.0f, scale,
                                      mx::random::key(0x6c616e65u + key));
        };
        Array q = mx::astype(normal({probe_rows, heads, 192}, 0.5f, 0), mx::bfloat16);
        Array pe = mx::astype(normal({probe_rows, heads, 64}, 0.5f, 1), mx::bfloat16);
        Array gate = mx::sigmoid(normal({probe_rows, heads}, 1.0f, 2));
        Array lat = normal({heads, probe_rows, 512}, 0.5f, 3);
        Array w_uk = normal({heads, 128, 512}, 0.125f, 4);
        Array w_uv_t = normal({heads, 512, 128}, 0.125f, 5);
        const auto rows_product = [](const Array& x, const Array& w) {
            return mx::squeeze(mx::matmul(mx::expand_dims(mx::contiguous(x), -2),
                                          mx::expand_dims(w, -3)), -2);
        };
        const auto head_major = [](const Array& x) {
            return mx::transpose(mx::astype(x, mx::float32), {1, 0, 2});
        };
        Array ref_abs = rows_product(head_major(mx::slice(q, {0, 0, 0}, {probe_rows, heads, 128})), w_uk);
        Array ref_rope = head_major(pe);
        Array ref_out = mx::astype(
            mx::reshape(mx::transpose(rows_product(lat * mx::expand_dims(mx::transpose(gate), -1), w_uv_t),
                                      {1, 0, 2}),
                        {probe_rows, heads * 128}),
            mx::bfloat16);
        auto [got_abs, got_rope] = launch_uk_lanes(q, pe, w_uk, ends);
        const std::array<Array, 2> latents{mx::contiguous(mx::slice(lat, {0, 0, 0}, {heads, 1, 512})),
                                           mx::contiguous(mx::slice(lat, {0, 1, 0}, {heads, probe_rows, 512}))};
        Array got_out = launch_uv_lanes(latents, gate, w_uv_t, ends);
        const auto stack = [&](const Array& x) {
            const int dim = x.shape(2);
            return mx::concatenate({mx::reshape(mx::slice(x, {0, 0, 0}, {heads, 1, dim}), {heads, dim}),
                                    mx::reshape(mx::slice(x, {0, 1, 0}, {heads, probe_rows, dim}),
                                                {heads * (probe_rows - 1), dim})}, 0);
        };
        const std::array<std::pair<Array, Array>, 3> pairs{{
            {mx::contiguous(stack(ref_abs)), got_abs},
            {mx::contiguous(stack(ref_rope)), got_rope},
            {mx::contiguous(ref_out), got_out},
        }};
        ok = true;
        for (const auto& [ref, got] : pairs) {
            mx::eval(ref, got);
            mx::synchronize(stream);
            ok = ok && ref.shape() == got.shape() && ref.nbytes() == got.nbytes() &&
                std::memcmp(ref.data<uint8_t>(), got.data<uint8_t>(), ref.nbytes()) == 0;
        }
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

// True when a cohort of 2..4 lanes with up to 8 rows each can absorb w_uk and w_uv_t with one
// weight read per 8-row tile. `ends` starts with 0 and holds the cumulative lane ends.
inline bool mla_absorb_lanes_supported(const Array& q, const Array& q_pe, const Array& gate,
                                       const Array& w_uk, const Array& w_uv_t,
                                       std::span<const int> ends) {
    if (!bailing_mla_absorb_rows_enabled() || !bailing_mla_absorb_lanes_enabled() ||
        mx::default_device() != mx::Device::gpu || ends.size() < 3 || ends.size() > 5 || ends[0] != 0 ||
        q.dtype() != mx::bfloat16 || q_pe.dtype() != mx::bfloat16 || gate.dtype() != mx::float32 ||
        w_uk.dtype() != mx::float32 || w_uv_t.dtype() != mx::float32) {
        return false;
    }
    for (size_t i = 1; i < ends.size(); ++i) {
        const int rows = ends[i] - ends[i - 1];
        if (rows < 1 || rows > 8) {
            return false;
        }
    }
    const int rows = ends.back();
    const int heads = q.ndim() == 3 ? q.shape(1) : 0;
    return heads >= 16 && q.shape(0) == rows && q.shape(2) >= 128 &&
        q_pe.shape() == mx::Shape{rows, heads, 64} && gate.shape() == mx::Shape{rows, heads} &&
        w_uk.shape() == mx::Shape{heads, 128, 512} && w_uv_t.shape() == mx::Shape{heads, 512, 128} &&
        mla_absorb_detail::qualified_lanes(rows);
}

inline void count_mla_absorb_lanes_dispatch() {
    if (!bailing_mla_absorb_rows_dispatch_counter_paused()) {
        bailing_mla_absorb_lanes_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
    }
}

// Absorbs the leading 128 columns of q [rows, H, >= 128] BF16 with w_uk and widens
// q_pe [rows, H, 64] BF16. Returns one packed FP32 [H, lane rows, 512] and
// [H, lane rows, 64] pair per lane at 0 ULP against the single-row products.
// Call only when mla_absorb_lanes_supported holds.
inline std::vector<std::pair<Array, Array>> mla_absorb_uk_rows_lanes(
    const Array& q, const Array& q_pe, const Array& w_uk, std::span<const int> ends) {
    count_mla_absorb_lanes_dispatch();
    const auto [q_abs, q_rope] = mla_absorb_detail::launch_uk_lanes(q, q_pe, w_uk, ends);
    const int heads = q.shape(1);
    const auto lane = [&](const Array& x, int start, int end) {
        const int dim = x.shape(1);
        return mx::reshape(mx::slice(x, {start * heads, 0}, {end * heads, dim}),
                           {heads, end - start, dim});
    };
    std::vector<std::pair<Array, Array>> out;
    out.reserve(ends.size() - 1);
    for (size_t i = 1; i < ends.size(); ++i) {
        out.emplace_back(lane(q_abs, ends[i - 1], ends[i]), lane(q_rope, ends[i - 1], ends[i]));
    }
    return out;
}

// Gates the FP32 [H, lane rows, 512] latents, unembeds them with w_uv_t and returns
// [rows, H * 128] BF16 at 0 ULP against the single-row products.
// Call only when mla_absorb_lanes_supported holds.
inline Array mla_absorb_uv_rows_lanes(std::span<const Array> latents, const Array& gate,
                                      const Array& w_uv_t, std::span<const int> ends) {
    count_mla_absorb_lanes_dispatch();
    return mla_absorb_detail::launch_uv_lanes(latents, gate, w_uv_t, ends);
}

}  // namespace vf::bailing
